#!/usr/bin/env python3
"""DynamisNPU N0.4-R2B per-slot numerical validator. Python 3.11+ standard library only; offline.

It never runs the harness, the comparator or Core AI. It reads one slot's output directory
(harness-report.json, <output>.first.bin, <output>.final.bin and, for R2B-2, y.bin/top.bin),
the fixture directory and the frozen budgets, and emits deterministic JSON (no timestamps,
no absolute paths).

    python3 -I -B r2b_numeric.py slot --budgets config/r2b-numeric-budgets.json --fixture <fixture-dir>
                                      --outputs <slot-out-dir> --arm A|B [--slot-id ID]
                                      [--exit-status N] [--json OUT] [--scratch DIR]

Exit status: 0 every gating check passes; 1 a gating check fails (including missing, truncated or
inconsistent slot evidence); 2 unusable input (arguments, budgets, a fixture that is not the
frozen one, a pinned evaluator or constants whose digest differs, or an existing --json path:
the output is never overwritten).

R2B-2 (tiny-mlp-v1) is judged by the pinned N0.4 evaluator (tools/n0_evaluate.py, imported after
its SHA-256 is verified) on the first-call and the final-call outputs, with the original
constants; byte drift against the R2A outputs of the same arm is reported separately and never
gates. R2B-3..R2B-6 are judged by the frozen per-variant budgets.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import struct
import sys
import tempfile
from fractions import Fraction

REPORT_SCHEMA = "dynamisnpu-r2b-harness-report/1"
OUT_SCHEMA = "dynamisnpu-r2b-numeric-slot/1"
BUDGET_SCHEMA = "dynamisnpu-r2b-numeric-budgets/1"
ELEM = {"float16": ("e", 2), "float32": ("f", 4), "int32": ("i", 4), "float64": ("d", 8)}
ARM_POLICY = {"A": ("cpu-only", ["cpu"], None), "B": ("prefer-neural-engine", None, "neuralEngine")}
CLASS_ORDER = ["load-or-run failure", "identity mismatch", "invalid output", "report inconsistency",
               "protocol incomplete", "repeatability mismatch", "graph inconsistency", "score-budget failure",
               "decision mismatch"]
NUMERIC_CLASSES = {"invalid output", "repeatability mismatch", "graph inconsistency", "score-budget failure",
                   "decision mismatch"}


class Invalid(Exception):
    """Unusable validator input (exit 2)."""


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    with open(p, "rb") as fh:
        return sha256_bytes(fh.read())


def read_bytes(p):
    with open(p, "rb") as fh:
        return fh.read()


def check(cid, ok, cls, detail=None, evaluated=True):
    return dict(id=cid, status=("pass" if ok else "fail") if evaluated else "not evaluated", failure_class=cls,
                detail=detail)


def unpack(raw, dtype):
    fmt, size = ELEM[dtype]
    return list(struct.unpack("<%d%s" % (len(raw) // size, fmt), raw[: len(raw) // size * size]))


# ----------------------------------------------------------------------------------------- inputs


def load_budgets(path):
    try:
        raw = read_bytes(path)
        b = json.loads(raw)
    except (OSError, ValueError) as e:
        raise Invalid("budgets unreadable: %s" % e)
    if b.get("schema") != BUDGET_SCHEMA:
        raise Invalid("budgets: unexpected schema %r" % b.get("schema"))
    return b, sha256_bytes(raw)


def load_fixture(fixture_dir, budgets):
    p = os.path.join(fixture_dir, "fixture.json")
    try:
        raw = read_bytes(p)
        man = json.loads(raw)
        proto_raw = read_bytes(os.path.join(fixture_dir, "protocol.json"))
        proto = json.loads(proto_raw)
    except (OSError, ValueError) as e:
        raise Invalid("fixture unreadable: %s" % e)
    hits = [(vid, v) for vid, v in budgets["variants"].items() if v["fixture"] == man.get("fixture")]
    if len(hits) != 1:
        raise Invalid("fixture %r has no frozen budget" % man.get("fixture"))
    vid, var = hits[0]
    if sha256_bytes(raw) != var["fixture_json_sha256"]:
        raise Invalid("fixture.json sha256 %s differs from the frozen %s" % (sha256_bytes(raw), var["fixture_json_sha256"]))
    return vid, var, man, sha256_bytes(raw), proto, sha256_bytes(proto_raw)


# ----------------------------------------------------------------------------------------- report consistency


def expected_labels(proto):
    labels = ["first"]
    for k, n in enumerate(proto["bursts"]):
        labels += ["burst-%d" % (k + 1)] * n
    return labels


def report_consistency(rep, man, proto, files, out_names):
    """V-REPORT problems: the report must describe exactly the calls whose outputs are on disk."""
    prob = []
    calls = rep.get("calls")
    if not isinstance(calls, list):
        return ["calls is not a list"]
    n = rep.get("calls_done")
    if not isinstance(n, int) or n != len(calls):
        prob.append("calls_done %r but %d call entries" % (n, len(calls)))
    if rep.get("calls_planned") != proto["max_calls"]:
        prob.append("calls_planned %r, protocol max_calls %r" % (rep.get("calls_planned"), proto["max_calls"]))
    if len(calls) > proto["max_calls"]:
        prob.append("%d calls exceed max_calls %d" % (len(calls), proto["max_calls"]))
    echo = rep.get("protocol") or {}
    for key in ("first_gap_s", "bursts", "burst_gap_s", "max_calls", "self_deadline_s"):
        if echo.get(key) != proto.get(key):
            prob.append("protocol echo %s %r, fixture protocol %r" % (key, echo.get(key), proto.get(key)))
    if rep.get("clock") != "CLOCK_UPTIME_RAW ns":
        prob.append("clock %r" % rep.get("clock"))
    if not isinstance(rep.get("pid"), int) or rep.get("pid") <= 0:
        prob.append("pid %r" % rep.get("pid"))
    labels = expected_labels(proto)
    base, dl = rep.get("deadline_base_ns"), rep.get("deadline_ns")
    if not (isinstance(base, int) and isinstance(dl, int) and dl - base == round(proto["self_deadline_s"] * 1e9)):
        prob.append("deadline_ns %r is not deadline_base_ns %r + self_deadline_s" % (dl, base))
    prev_end = None
    first_sha = None
    for i, c in enumerate(calls):
        if c.get("index") != i:
            prob.append("call %d has index %r" % (i, c.get("index")))
            break
        if i < len(labels) and c.get("burst") != labels[i]:
            prob.append("call %d burst %r, expected %r" % (i, c.get("burst"), labels[i]))
        b, r, e = c.get("begin_ns"), c.get("returned_ns"), c.get("end_ns")
        if not all(isinstance(t, int) for t in (b, r, e)) or not (b < r <= e):
            prob.append("call %d times not begin < returned <= end: %r %r %r" % (i, b, r, e))
            break
        if prev_end is not None and b < prev_end:
            prob.append("call %d begins before call %d ended (no completion fence)" % (i, i - 1))
        if isinstance(dl, int) and b >= dl:
            prob.append("call %d began at or after the self deadline" % i)
        digests = c.get("sha256") or {}
        if sorted(digests) != sorted(out_names) or not all(isinstance(v, str) and len(v) == 64 for v in digests.values()):
            prob.append("call %d digests %r" % (i, sorted(digests)))
            break
        if i == 0:
            first_sha = digests
        if c.get("equal_to_first") is not (digests == first_sha):
            prob.append("call %d equal_to_first %r contradicts its digests" % (i, c.get("equal_to_first")))
        prev_end = e
    if prob:
        return prob
    # gaps
    if len(calls) >= 2:
        g = calls[1]["begin_ns"] - calls[0]["end_ns"]
        if g < round(proto["first_gap_s"] * 1e9):
            prob.append("first gap %d ns < first_gap_s" % g)
    for i in range(2, len(calls)):
        if calls[i]["burst"] != calls[i - 1]["burst"]:
            g = calls[i]["begin_ns"] - calls[i - 1]["end_ns"]
            if g < round(proto["burst_gap_s"] * 1e9):
                prob.append("gap before call %d (%s) %d ns < burst_gap_s" % (i, calls[i]["burst"], g))
    mism = sum(1 for c in calls if not c["equal_to_first"])
    if rep.get("mismatches") != mism:
        prob.append("mismatches %r, calls disagreeing with the first %d" % (rep.get("mismatches"), mism))
    # bursts table
    bt = {b.get("name"): b for b in rep.get("bursts") or []}
    for k, size in enumerate(proto["bursts"]):
        name = "burst-%d" % (k + 1)
        mine = [c for c in calls if c["burst"] == name]
        b = bt.get(name)
        if b is None:
            prob.append("bursts table lacks %s" % name)
            continue
        if b.get("size") != size or b.get("calls_done") != len(mine):
            prob.append("bursts %s size/calls_done %r/%r, expected %d/%d" % (name, b.get("size"), b.get("calls_done"), size, len(mine)))
        if mine and (b.get("begin_ns") != mine[0]["begin_ns"] or b.get("end_ns") != mine[-1]["end_ns"]):
            prob.append("bursts %s times do not bracket its calls" % name)
    # status
    st, hit = rep.get("status"), rep.get("deadline_hit")
    if st == "ok" and (len(calls) != proto["max_calls"] or hit):
        prob.append("status ok with %d calls, deadline_hit %r" % (len(calls), hit))
    if st == "deadline" and (not hit or len(calls) >= proto["max_calls"]):
        prob.append("status deadline with %d calls, deadline_hit %r" % (len(calls), hit))
    if st not in ("ok", "deadline", "error"):
        prob.append("status %r" % st)
    # phases
    ph = rep.get("phases") or {}
    order = ["create", "load_function", "prepare_inputs", "first_prediction", "bursts", "write_outputs", "teardown"]
    need = ["create", "load_function", "prepare_inputs", "teardown"] + (["first_prediction", "write_outputs"] if calls else []) + (
        ["bursts"] if len(calls) >= 2 else [])
    for name in need:
        v = ph.get(name)
        if not (isinstance(v, list) and len(v) == 2 and all(isinstance(t, int) for t in v) and v[0] <= v[1]):
            prob.append("phase %s %r" % (name, v))
    if not prob:
        seq = [ph[nm] for nm in order if nm in ph and nm in need]
        for a, b in zip(seq, seq[1:]):
            if b[0] < a[1]:
                prob.append("phases out of order")
                break
        if calls:
            fp = ph["first_prediction"]
            if not (fp[0] <= calls[0]["begin_ns"] and calls[0]["end_ns"] <= fp[1]):
                prob.append("first call outside the first_prediction phase")
        if len(calls) >= 2:
            bp = ph["bursts"]
            if not (bp[0] <= calls[1]["begin_ns"] and calls[-1]["end_ns"] <= bp[1]):
                prob.append("burst calls outside the bursts phase")
    # call digests reproduce the files on disk
    if calls:
        for name in out_names:
            f, fin = files.get((name, "first")), files.get((name, "final"))
            if f is not None and calls[0]["sha256"][name] != sha256_bytes(f):
                prob.append("call 0 digest of %s does not match %s.first.bin" % (name, name))
            if fin is not None and calls[-1]["sha256"][name] != sha256_bytes(fin):
                prob.append("last call digest of %s does not match %s.final.bin" % (name, name))
    listed = rep.get("output_files") or {}
    for fname, want in sorted(listed.items()):
        if os.path.basename(fname) != fname:
            prob.append("output_files entry %r is not a bare file name" % fname)
    return prob


# ----------------------------------------------------------------------------------------- FP16 numerics


def element_budget_check(obs, ref, atol, rtol):
    over, worst, min_slack, sq, eq = [], None, None, 0.0, 0
    fa, fr = float(atol), float(rtol)
    for i, (o, r) in enumerate(zip(obs, ref)):
        err = abs(o - r)
        bud = fa + fr * abs(r)
        sq += err * err
        if abs(err - bud) <= 1e-12 * max(bud, 1e-300):  # exact rational decision at the boundary
            ef = abs(Fraction(o) - Fraction(r))
            bf = atol + rtol * abs(Fraction(r))
            exceeded = ef > bf
            eq += ef == bf
        else:
            exceeded = err > bud
        if exceeded:
            over.append(i)
        slack = bud - err
        if min_slack is None or slack < min_slack[0]:
            min_slack = (slack, i)
        if worst is None or err > worst[0]:
            worst = (err, i)
    rms = math.sqrt(sq / len(obs)) if obs else float("nan")
    return dict(over=over, worst=worst, min_slack=min_slack, rms=rms, at_equality=eq)


def argmax_set(row):
    m = max(row)
    return [k for k, v in enumerate(row) if v == m]


def decision_rows(ref, width, atol, rtol):
    fa, fr = float(atol), float(rtol)
    rows = []
    for r in range(len(ref) // width):
        row = ref[r * width:(r + 1) * width]
        w = max(range(width), key=lambda k: (row[k], -k))
        bw = fa + fr * abs(row[w])
        riv = [k for k in range(width) if k != w and row[w] - row[k] <= 2 * max(bw, fa + fr * abs(row[k]))]
        rows.append(dict(row=r, winner=w, rivals=riv))
    return rows


def fp16_numerics(var, arm, man, fixture_dir, files, out_names):
    checks, diag = [], {}
    armc = var["arms"][arm]
    atol, rtol = Fraction(armc["atol"]), Fraction(armc["rtol"])
    rms_limit = float(armc["rms_limit"])
    ospec = {o["name"]: o for o in man["outputs"]}
    y_shape = ospec["y"]["shape"]
    width = y_shape[-1]
    ref = unpack(read_bytes(os.path.join(fixture_dir, ospec["y"]["reference"])), "float64")
    ys = {which: unpack(files[("y", which)], "float16") for which in ("first", "final") if files.get(("y", which))}
    if set(ys) != {"first", "final"}:
        for cid, cls in (("V-FINITE", "invalid output"), ("V-BUDGET", "score-budget failure"),
                         ("V-RMS", "score-budget failure")):
            checks.append(check(cid, False, cls, "blocked by invalid or missing output", evaluated=False))
        if "top" in ospec:
            checks.append(check("V-TOP", False, "decision mismatch", "blocked by invalid or missing output", evaluated=False))
        return checks, diag
    nonfinite = {w: [i for i, v in enumerate(y) if not math.isfinite(v)] for w, y in ys.items()}
    fin_ok = not any(nonfinite.values())
    checks.append(check("V-FINITE", fin_ok, "invalid output",
                        None if fin_ok else {w: dict(count=len(v), first=v[:10]) for w, v in nonfinite.items() if v}))
    if not fin_ok:
        for cid, cls in (("V-BUDGET", "score-budget failure"), ("V-RMS", "score-budget failure")):
            checks.append(check(cid, False, cls, "blocked by non-finite output", evaluated=False))
        if "top" in ospec:
            checks.append(check("V-TOP", False, "decision mismatch", "blocked by non-finite output", evaluated=False))
        return checks, diag
    res = {w: element_budget_check(y, ref, atol, rtol) for w, y in ys.items()}
    over = {w: r["over"] for w, r in res.items()}
    checks.append(check("V-BUDGET", not any(over.values()), "score-budget failure",
                        dict(atol=armc["atol"], rtol=armc["rtol"],
                             elements_over={w: len(v) for w, v in over.items()},
                             first_over={w: [dict(index=i, row=i // width, col=i % width, obs=ys[w][i], ref=ref[i])
                                             for i in v[:10]] for w, v in over.items()},
                             elements_at_equality={w: r["at_equality"] for w, r in res.items()})))
    rms_ok = all(r["rms"] <= rms_limit for r in res.values())
    checks.append(check("V-RMS", rms_ok, "score-budget failure",
                        dict(rms_limit=armc["rms_limit"], rms={w: r["rms"] for w, r in res.items()})))
    diag["precision"] = {w: dict(max_abs_error=r["worst"][0], worst=dict(row=r["worst"][1] // width, col=r["worst"][1] % width),
                                 rms_error=r["rms"], min_slack=r["min_slack"][0],
                                 min_slack_at=dict(row=r["min_slack"][1] // width, col=r["min_slack"][1] % width))
                         for w, r in res.items()}
    sims = {}
    for key, fname in sorted((ospec["y"].get("simulations") or {}).items()):
        p = os.path.join(fixture_dir, fname)
        if os.path.isfile(p):
            sraw = read_bytes(p)
            sv = unpack(sraw, "float16")
            sims[key] = dict(bitwise_equal_elements=sum(1 for a, b in zip(ys["first"], sv) if a == b or (a != a and b != b)),
                             max_abs_difference=max(abs(a - b) for a, b in zip(ys["first"], sv)),
                             identical_file=files[("y", "first")] == sraw)
    diag["first_vs_simulations"] = dict(elements=len(ref), per_simulation=sims,
                                        note="diagnostic only; simulations never gate and are not device evidence")
    if "top" in ospec and any(files.get(("top", w)) is None for w in ("first", "final")):
        checks.append(check("V-TOP", False, "decision mismatch", "blocked by invalid or missing top output",
                            evaluated=False))
    elif "top" in ospec:
        prob, ties_report = [], []
        rows = decision_rows(ref, width, atol, rtol)
        pre = (var.get("decision_rule") or {}).get("precomputed") or {}
        dec = sum(1 for r in rows if not r["rivals"])
        diag["decision_rows"] = dict(rows=len(rows), decidable=dec, ties=len(rows) - dec,
                                     agrees_with_frozen=(pre.get("decidable_rows") == dec and pre.get("rows") == len(rows)))
        cls_fail = set()
        for which in ("first", "final"):
            traw = files.get(("top", which))
            top = unpack(traw, "int32")
            y = ys[which]
            for r in rows:
                t = top[r["row"]]
                if not 0 <= t < width:
                    prob.append("%s row %d top %d out of range" % (which, r["row"], t))
                    cls_fail.add("invalid output")
                    continue
                s = argmax_set(y[r["row"] * width:(r["row"] + 1) * width])
                if t not in s:
                    prob.append("%s row %d top %d is not an argmax of the observed y %r" % (which, r["row"], t, s))
                    cls_fail.add("graph inconsistency")
                if not r["rivals"]:
                    if t != r["winner"]:
                        prob.append("%s decidable row %d top %d, reference winner %d" % (which, r["row"], t, r["winner"]))
                        cls_fail.add("decision mismatch")
                else:
                    allowed = [r["winner"]] + r["rivals"]
                    if which == "first":
                        ties_report.append(dict(row=r["row"], reference=r["winner"], rivals=r["rivals"], observed=t,
                                                observed_is_reference=t == r["winner"]))
                    if t not in allowed:
                        prob.append("%s tie row %d top %d outside %r" % (which, r["row"], t, allowed))
                        cls_fail.add("decision mismatch")
        cls = sorted(cls_fail, key=CLASS_ORDER.index)[0] if cls_fail else "decision mismatch"
        c = check("V-TOP", not prob, cls, dict(problems=prob[:20], problem_count=len(prob), tie_rows=ties_report[:64],
                                                tie_rows_with_alternate_winner=sum(1 for t in ties_report if not t["observed_is_reference"])))
        c["failure_classes"] = sorted(cls_fail, key=CLASS_ORDER.index)
        checks.append(c)
        diag["exact_reference_winners_first"] = sum(
            1 for r in rows if unpack(files[("top", "first")], "int32")[r["row"]] == r["winner"])
    return checks, diag


# ----------------------------------------------------------------------------------------- R2B-2 (pinned evaluator)


def load_evaluator(root, var):
    ev = var["evaluator"]
    p = os.path.join(root, ev["path"])
    if not os.path.isfile(p) or sha256_file(p) != ev["sha256"]:
        raise Invalid("pinned evaluator missing or digest differs")
    cp = os.path.join(root, var["constants"]["path"])
    if not os.path.isfile(cp) or sha256_file(cp) != var["constants"]["sha256"]:
        raise Invalid("constants missing or digest differs")
    spec = importlib.util.spec_from_file_location("n0_evaluate_pinned", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    c, chash = mod.load_constants(cp)
    return mod, c, chash


def r2b2_numerics(root, var, arm, man, fixture_dir, rep, files, slot_id, scratch):
    checks, diag = [], {}
    mod, c, chash = load_evaluator(root, var)
    if any(files.get((n, w)) is None for n in ("y", "top") for w in ("first", "final")):
        checks.append(check("V-EVAL", False, "invalid output", "blocked by invalid or missing output", evaluated=False))
        return checks, diag
    view = dict(fixture=rep.get("fixture"), function=rep.get("function"), policy=rep.get("policy"),
                requested_allowed_kinds=rep.get("requested_allowed_kinds"),
                requested_preferred_kind=rep.get("requested_preferred_kind"), runtime=rep.get("runtime"),
                inputs=[dict(name=i.get("name"), shape=i.get("shape"), strides_elements=i.get("strides_elements"),
                             bytes_in=i.get("bytes_in")) for i in rep.get("inputs") or []],
                outputs=[dict(name=o.get("name"), scalar_type=o.get("scalar_type"), shape=o.get("shape"),
                              strides_elements=o.get("strides_elements"), bytes_out=o.get("bytes_out"))
                         for o in rep.get("outputs") or []])
    results = {}
    for which in ("first", "final"):
        tmp = tempfile.mkdtemp(prefix="r2b-eval-", dir=scratch)
        try:
            for n in ("y", "top"):
                with open(os.path.join(tmp, n + ".bin"), "xb") as fh:
                    fh.write(files[(n, which)])
            with open(os.path.join(tmp, "native-report.json"), "x") as fh:
                fh.write(json.dumps(view))
            r = mod.evaluate_process(c, chash, fixture_dir, arm, tmp, run_id="%s/%s" % (slot_id, which))
        finally:
            shutil.rmtree(tmp)
        results[which] = r
    ok = all(r["verdict"] == "pass" for r in results.values())
    classes = sorted({cl for r in results.values() for cl in r["failure_classes"]},
                     key=lambda x: CLASS_ORDER.index(x) if x in CLASS_ORDER else 99)
    def exact_winners(r):
        for x in r["checks"]:
            if x["id"] == "FA-12" and isinstance(x["detail"], dict):
                return x["detail"].get("exact")
        return None
    c0 = check("V-EVAL", ok, classes[0] if classes else "score-budget failure",
               {w: dict(verdict=r["verdict"], caught_by=r["caught_by"], failure_classes=r["failure_classes"],
                        exact_winners=exact_winners(r)) for w, r in results.items()})
    c0["failure_classes"] = classes
    checks.append(c0)
    diag["evaluator"] = {w: dict(checks=r["checks"], diagnostics=r["diagnostics"], output_sha256=r.get("output_sha256"),
                                 evaluator_sha256=r["evaluator_sha256"], constants_sha256=r["constants_sha256"])
                         for w, r in results.items()}
    # R2A drift (never gates)
    drift = {}
    rdir = os.path.join(root, var["r2a_reference"]["dir"])
    for ref_arm in ("A", "B"):
        ry, rt = read_bytes(os.path.join(rdir, ref_arm, "y.bin")), read_bytes(os.path.join(rdir, ref_arm, "top.bin"))
        if sha256_bytes(ry) != var["r2a_reference"][ref_arm]["y.bin"] or sha256_bytes(rt) != var["r2a_reference"][ref_arm]["top.bin"]:
            raise Invalid("R2A reference files differ from their frozen digests")
        yv, rv = unpack(files[("y", "first")], "float32"), unpack(ry, "float32")
        diffs = [abs(a - b) for a, b in zip(yv, rv)]
        drift["vs_R2A_" + ref_arm] = dict(
            y_identical=files[("y", "first")] == ry, top_identical=files[("top", "first")] == rt,
            y_elements_differing=sum(1 for d in diffs if d != 0.0), y_max_abs_difference=max(diffs),
            final_y_identical=files[("y", "final")] == ry, final_top_identical=files[("top", "final")] == rt)
    drift["same_arm"] = "vs_R2A_" + arm
    drift["byte_drift_same_arm"] = not (drift["vs_R2A_" + arm]["y_identical"] and drift["vs_R2A_" + arm]["top_identical"])
    drift["note"] = "byte drift from R2A is reported separately; it never gates and is not device evidence"
    diag["r2a_comparison"] = drift
    return checks, diag


# ----------------------------------------------------------------------------------------- slot


def evaluate_slot(budgets_path, fixture_dir, outdir, arm, slot_id=None, exit_status=None, scratch=None):
    budgets, bhash = load_budgets(budgets_path)
    root = os.path.dirname(os.path.dirname(os.path.abspath(budgets_path)))
    if not os.path.isdir(outdir):
        raise Invalid("slot output directory does not exist")
    vid, var, man, fhash, proto, phash = load_fixture(fixture_dir, budgets)
    if arm not in ("A", "B"):
        raise Invalid("arm %r" % arm)
    slot_id = slot_id or os.path.basename(os.path.normpath(outdir))
    ospec = {o["name"]: o for o in man["outputs"]}
    out_names = [o["name"] for o in man["outputs"]]
    checks = []
    res = dict(schema=OUT_SCHEMA, slot_id=slot_id, variant=vid, fixture=man["fixture"], arm=arm,
               policy=ARM_POLICY[arm][0], validator_sha256=sha256_file(os.path.abspath(__file__)),
               budgets_sha256=bhash, fixture_json_sha256=fhash, protocol_sha256=phash, exit_status=exit_status)

    # report
    rep, rep_problem = None, None
    rp = os.path.join(outdir, "harness-report.json")
    if os.path.isfile(rp):
        try:
            rep = json.loads(read_bytes(rp))
            if not isinstance(rep, dict) or rep.get("schema") != REPORT_SCHEMA:
                rep_problem = "harness-report.json schema %r" % (rep.get("schema") if isinstance(rep, dict) else None)
                rep = None
        except ValueError as e:
            rep_problem = "harness-report.json does not parse: %s" % e
    else:
        rep_problem = "harness-report.json missing"

    # V-EXEC
    det = dict(exit_status=exit_status, report=rep_problem, status=rep.get("status") if rep else None,
               calls_done=rep.get("calls_done") if rep else None, deadline_hit=rep.get("deadline_hit") if rep else None,
               error=rep.get("error") if rep else None)
    if rep is None or (exit_status is not None and exit_status not in (0, 3)) or rep.get("status") == "error":
        checks.append(check("V-EXEC", False, "load-or-run failure", det))
    elif (exit_status is not None and exit_status != 0) or rep.get("status") != "ok" or rep.get("deadline_hit") or \
            rep.get("calls_done") != proto["max_calls"]:
        checks.append(check("V-EXEC", False, "protocol incomplete", det))
    else:
        checks.append(check("V-EXEC", True, "load-or-run failure", det))

    # V-ID
    if rep is not None:
        prob = []
        pol, allowed, pref = ARM_POLICY[arm]
        if rep.get("fixture") != man["fixture"]:
            prob.append("report fixture %r" % rep.get("fixture"))
        if rep.get("function") != man["function"]:
            prob.append("report function %r" % rep.get("function"))
        if rep.get("fixture_json_sha256") != fhash:
            prob.append("report fixture_json_sha256 %r" % rep.get("fixture_json_sha256"))
        if rep.get("protocol_sha256") != phash:
            prob.append("report protocol_sha256 %r" % rep.get("protocol_sha256"))
        if rep.get("asset_files_sha256") != man["asset_files_sha256"]:
            prob.append("report asset digests differ from fixture.json")
        if rep.get("policy") != pol:
            prob.append("report policy %r, arm %s expects %r" % (rep.get("policy"), arm, pol))
        if rep.get("requested_preferred_kind") != pref:
            prob.append("requested_preferred_kind %r, expected %r" % (rep.get("requested_preferred_kind"), pref))
        if allowed is not None and rep.get("requested_allowed_kinds") != allowed:
            prob.append("requested_allowed_kinds %r, expected %r" % (rep.get("requested_allowed_kinds"), allowed))
        ins = [(i.get("name"), i.get("shape"), i.get("bytes_in")) for i in rep.get("inputs") or []]
        want_ins = [(i["name"], i["shape"], math.prod(i["shape"]) * ELEM[i["dtype"]][1]) for i in man["inputs"]]
        if ins != want_ins:
            prob.append("report inputs %r, expected %r" % (ins, want_ins))
        checks.append(check("V-ID", not prob, "identity mismatch", prob or dict(
            observed_options=dict(policy=rep.get("policy"), requested_allowed_kinds=rep.get("requested_allowed_kinds"),
                                  requested_preferred_kind=rep.get("requested_preferred_kind")))))
    else:
        checks.append(check("V-ID", False, "identity mismatch", "no usable report", evaluated=False))

    # V-FILES
    files, prob = {}, []
    for name in out_names:
        s = ospec[name]
        want = math.prod(s["shape"]) * ELEM[s["dtype"]][1]
        for which in ("first", "final"):
            p = os.path.join(outdir, "%s.%s.bin" % (name, which))
            if not os.path.isfile(p):
                prob.append("%s.%s.bin missing" % (name, which))
                continue
            b = read_bytes(p)
            if len(b) != want:
                prob.append("%s.%s.bin is %d bytes, expected %d" % (name, which, len(b), want))
                continue
            files[(name, which)] = b
    if vid == "R2B-2":
        for name in out_names:
            p = os.path.join(outdir, name + ".bin")
            if not os.path.isfile(p):
                prob.append("%s.bin missing (R2B-2 writes the unsuffixed first-call output)" % name)
            elif files.get((name, "first")) is not None and read_bytes(p) != files[(name, "first")]:
                prob.append("%s.bin differs from %s.first.bin" % (name, name))
    if rep is not None:
        outs = {o.get("name"): o for o in rep.get("outputs") or []}
        if sorted(outs) != sorted(out_names):
            prob.append("report outputs %r, expected %r" % (sorted(outs), sorted(out_names)))
        for name in out_names:
            o = outs.get(name) or {}
            s = ospec[name]
            if o.get("shape") != s["shape"] or o.get("scalar_type") != s["dtype"] or \
                    o.get("bytes_out") != math.prod(s["shape"]) * ELEM[s["dtype"]][1]:
                prob.append("report output %s shape/scalar_type/bytes_out %r/%r/%r, fixture %r/%r" % (
                    name, o.get("shape"), o.get("scalar_type"), o.get("bytes_out"), s["shape"], s["dtype"]))
            for which in ("first", "final"):
                if files.get((name, which)) is not None and o.get(which + "_sha256") != sha256_bytes(files[(name, which)]):
                    prob.append("report %s %s_sha256 does not match the file" % (name, which))
        for fname, want in sorted((rep.get("output_files") or {}).items()):
            p = os.path.join(outdir, os.path.basename(fname))
            if not os.path.isfile(p) or sha256_file(p) != want:
                prob.append("output_files %s digest does not match" % fname)
    checks.append(check("V-FILES", not prob, "invalid output", prob or None))

    # V-REPORT
    if rep is not None:
        prob = report_consistency(rep, man, proto, files, out_names)
        checks.append(check("V-REPORT", not prob, "report inconsistency", prob or None))
        # V-REPEAT
        same = [files.get((n, "first")) is not None and files.get((n, "first")) == files.get((n, "final")) for n in out_names]
        mism = rep.get("mismatches")
        calls = rep.get("calls") if isinstance(rep.get("calls"), list) else []
        first_d = calls[0].get("sha256") if calls and isinstance(calls[0], dict) else None
        recount = sum(1 for c in calls if not isinstance(c, dict) or c.get("sha256") != first_d or c.get("equal_to_first") is not True)
        rep_ok = all(same) and mism == 0 and recount == 0
        checks.append(check("V-REPEAT", rep_ok, "repeatability mismatch",
                            dict(final_equals_first={n: s for n, s in zip(out_names, same)}, mismatches_reported=mism,
                                 calls_differing_from_first=recount, calls_done=rep.get("calls_done"))))
    else:
        checks.append(check("V-REPORT", False, "report inconsistency", rep_problem))
        checks.append(check("V-REPEAT", False, "repeatability mismatch", "no usable report", evaluated=False))

    # numerics
    if vid == "R2B-2":
        nchecks, diag = r2b2_numerics(root, var, arm, man, fixture_dir, rep or {}, files, slot_id, scratch)
    else:
        nchecks, diag = fp16_numerics(var, arm, man, fixture_dir, files, out_names)
    checks += nchecks

    res["digests"] = {"%s.%s.bin" % k: sha256_bytes(v) for k, v in sorted(files.items())}
    res["checks"] = checks
    res["diagnostics"] = diag
    failed = [c for c in checks if c["status"] != "pass"]
    classes = set()
    for c in failed:
        classes.update(c.get("failure_classes") or [c["failure_class"]])
    classes = sorted(classes, key=lambda x: CLASS_ORDER.index(x) if x in CLASS_ORDER else 99)
    res["caught_by"] = [c["id"] for c in failed]
    res["failure_classes"] = classes
    res["numeric_verdict"] = "fail" if any(c in NUMERIC_CLASSES for c in classes) or any(
        c["id"] in ("V-EVAL", "V-BUDGET", "V-RMS", "V-TOP", "V-FINITE") for c in failed) else "pass"
    res["protocol_verdict"] = "complete" if not any(c["id"] in ("V-EXEC", "V-ID", "V-FILES", "V-REPORT") for c in failed) \
        else "incomplete or inconsistent"
    res["verdict"] = "pass" if not failed else "fail"
    res["primary_class"] = classes[0] if classes else None
    res["note"] = "numerical correctness only; placement is judged from trace evidence, never from these numbers"
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("slot")
    s.add_argument("--budgets", required=True)
    s.add_argument("--fixture", required=True)
    s.add_argument("--outputs", required=True)
    s.add_argument("--arm", required=True, choices=["A", "B"])
    s.add_argument("--slot-id")
    s.add_argument("--exit-status", type=int)
    s.add_argument("--json")
    s.add_argument("--scratch", help="directory for the R2B-2 evaluator view (default: system temporary directory)")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code not in (0, None) else 0
    if a.json and os.path.lexists(a.json):
        sys.stderr.write("refusing to overwrite %s\n" % a.json)
        return 2
    try:
        out = evaluate_slot(a.budgets, a.fixture, a.outputs, a.arm, a.slot_id, a.exit_status, a.scratch)
    except Invalid as e:
        sys.stderr.write("invalid input: %s\n" % e)
        return 2
    text = json.dumps(out, indent=1, sort_keys=True, allow_nan=True) + "\n"
    if a.json:
        with open(a.json, "x") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)
    return 0 if out["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
