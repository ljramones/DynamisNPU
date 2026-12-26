#!/usr/bin/env python3
"""DynamisNPU N0.4 offline evaluator (review candidate). Python 3.11+ standard library only.

Applies the frozen fixture-acceptance rules to outputs the native comparator wrote. It never runs the comparator,
loads Core AI or touches a device. Results are deterministic JSON without timestamps or absolute paths.

    python3 -I n0_evaluate.py process --constants C --fixture F --arm A|B --outputs DIR [--run-id ID]
                              [--exit-status N] [--binary-sha256 HEX] [--json OUT]
    python3 -I n0_evaluate.py window  --constants C --fixture F --manifest M [--json OUT]
    python3 -I n0_evaluate.py repeat  --constants C --fixture F --arm A|B --outputs DIR [DIR ...] [--json OUT]

Exit status: 0 when the evaluation ran (whatever the verdict), 2 on usage or unreadable constants.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
from fractions import Fraction

T_, K_ = 16, 32
CLASS_ORDER = ["load-or-run failure", "identity mismatch", "invalid output", "graph inconsistency",
               "score-budget failure", "decision mismatch"]
CHECK_CLASS = {"EXEC": "load-or-run failure", "FA-1": "identity mismatch", "FA-2": "invalid output",
               "FA-3": "invalid output", "FA-4": "invalid output", "FA-5": "graph inconsistency",
               "FA-6": "score-budget failure", "FA-12": "decision mismatch"}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def self_identity():
    return sha256_file(os.path.abspath(__file__))


def load_constants(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    c = json.loads(raw)
    if c.get("schema") != "dynamisnpu-n04-acceptance/1":
        raise SystemExit("constants: unexpected schema")
    return c, hashlib.sha256(raw).hexdigest()


def load_reference(fixture):
    with open(os.path.join(fixture, "y.reference.f64"), "rb") as fh:
        y = struct.unpack("<%dd" % (T_ * K_), fh.read())
    with open(os.path.join(fixture, "top.reference.i32"), "rb") as fh:
        top = struct.unpack("<%di" % T_, fh.read())
    return [list(y[t * K_:(t + 1) * K_]) for t in range(T_)], list(top)


def argmax_set(row):
    m = max(row)
    return [k for k, v in enumerate(row) if v == m]


def check(cid, ok, detail=None, evaluated=True):
    return dict(id=cid, status=("pass" if ok else "fail") if evaluated else "not evaluated", detail=detail)


# --------------------------------------------------------------------------------------------- one process


def evaluate_process(c, chash, fixture, arm, outdir, run_id=None, exit_status=None, binary_sha256=None):
    armc = c["arms"][arm]
    atol, rtol = Fraction(armc["atol"]), Fraction(armc["rtol"])
    checks = []
    res = dict(run_id=run_id or os.path.basename(os.path.normpath(outdir)), arm=arm, policy=armc["policy"],
               evaluator_sha256=self_identity(), constants_sha256=chash, constants_status=c.get("status"))

    # EXEC: process exit and presence of the three files the comparator writes
    files = {n: os.path.join(outdir, n) for n in ("y.bin", "top.bin", "native-report.json")}
    present = {n: os.path.isfile(p) for n, p in files.items()}
    if exit_status is not None and exit_status != 0:
        checks.append(check("EXEC", False, dict(exit_status=exit_status, files_present=present)))
    else:
        checks.append(check("EXEC", True, dict(exit_status=exit_status, files_present=present)))

    # FA-1: fixture (and binary, when the manifest supplies it) identity
    mism = {}
    for rel, want in sorted(c["fixture_files_sha256"].items()):
        p = os.path.join(fixture, rel)
        got = sha256_file(p) if os.path.isfile(p) else None
        if got != want:
            mism[rel] = dict(expected=want, observed=got)
    bin_detail = "not supplied (evaluated from the window manifest only)"
    bin_ok = True
    if binary_sha256 is not None:
        frozen = c.get("binary_sha256")
        bin_detail = dict(observed=binary_sha256, frozen=frozen)
        bin_ok = frozen is not None and binary_sha256 == frozen
    checks.append(check("FA-1", not mism and bin_ok, dict(fixture_mismatches=mism, binary=bin_detail)))

    # FA-2: files, sizes, report identity, types, shapes, policy and requested options
    prob = []
    y = top = report = None
    spec = c["outputs"]
    if present["y.bin"]:
        b = open(files["y.bin"], "rb").read()
        if len(b) != spec["y"]["bytes"]:
            prob.append("y.bin is %d bytes, expected %d" % (len(b), spec["y"]["bytes"]))
        else:
            v = struct.unpack("<%df" % (T_ * K_), b)
            y = [list(v[t * K_:(t + 1) * K_]) for t in range(T_)]
    else:
        prob.append("y.bin missing")
    if present["top.bin"]:
        b = open(files["top.bin"], "rb").read()
        if len(b) != spec["top"]["bytes"]:
            prob.append("top.bin is %d bytes, expected %d" % (len(b), spec["top"]["bytes"]))
        else:
            top = list(struct.unpack("<%di" % T_, b))
    else:
        prob.append("top.bin missing")
    if present["native-report.json"]:
        try:
            report = json.load(open(files["native-report.json"], "rb"))
        except ValueError as e:
            prob.append("native-report.json does not parse: %s" % e)
    else:
        prob.append("native-report.json missing")
    observed_options = None
    if report is not None:
        if report.get("fixture") != c["fixture_id"]:
            prob.append("report fixture %r" % report.get("fixture"))
        if report.get("function") != c["function"]:
            prob.append("report function %r" % report.get("function"))
        outs = report.get("outputs") or []
        names = sorted(o.get("name") for o in outs)
        if names != sorted(spec):
            prob.append("report outputs %r, expected exactly %r" % (names, sorted(spec)))
        for o in outs:
            s = spec.get(o.get("name"))
            if not s:
                continue
            for key, want in (("scalar_type", s["scalar_type"]), ("shape", s["shape"]), ("bytes_out", s["bytes"]),
                              ("strides_elements", s["strides_elements"])):
                if o.get(key) != want:
                    prob.append("report %s.%s = %r, expected %r" % (o.get("name"), key, o.get(key), want))
        ins = report.get("inputs") or []
        if [(i.get("name"), i.get("shape"), i.get("bytes_in")) for i in ins] != [tuple(x) for x in c["inputs"]]:
            prob.append("report inputs %r" % [(i.get("name"), i.get("shape"), i.get("bytes_in")) for i in ins])
        if report.get("policy") != armc["policy"]:
            prob.append("report policy %r, arm %s expects %r" % (report.get("policy"), arm, armc["policy"]))
        if report.get("requested_preferred_kind") != armc["expected_requested_preferred_kind"]:
            prob.append("requested_preferred_kind %r, expected %r" % (report.get("requested_preferred_kind"),
                                                                      armc["expected_requested_preferred_kind"]))
        exp_allowed = armc.get("expected_requested_allowed_kinds")
        if exp_allowed is not None and report.get("requested_allowed_kinds") != exp_allowed:
            prob.append("requested_allowed_kinds %r, expected %r" % (report.get("requested_allowed_kinds"), exp_allowed))
        observed_options = dict(policy=report.get("policy"), requested_allowed_kinds=report.get("requested_allowed_kinds"),
                                requested_preferred_kind=report.get("requested_preferred_kind"), runtime=report.get("runtime"))
    res["observed_options"] = observed_options  # EM-01 to EM-03; allowed kinds for arm B are recorded, not judged
    checks.append(check("FA-2", not prob, prob or None))
    shape_ok = y is not None and top is not None

    # FA-3 finite, FA-4 range
    nonfinite = [(t, k) for t in range(T_) for k in range(K_) if shape_ok and not math.isfinite(y[t][k])]
    checks.append(check("FA-3", not nonfinite, dict(nonfinite=nonfinite[:20], count=len(nonfinite)) if nonfinite else None, shape_ok))
    bad_top = [(t, v) for t, v in enumerate(top or []) if not 0 <= v < K_]
    checks.append(check("FA-4", not bad_top, dict(out_of_range=bad_top) if bad_top else None, top is not None))
    numeric_ok = shape_ok and not nonfinite and not bad_top

    yref, topref = load_reference(fixture)
    diag = {}
    if numeric_ok:
        # FA-5 graph consistency
        incons, ties = [], []
        for t in range(T_):
            s = argmax_set(y[t])
            if len(s) > 1:
                ties.append(dict(row=t, indices=s))
            if top[t] not in s:
                incons.append(dict(row=t, top=top[t], argmax=s))
        checks.append(check("FA-5", not incons, dict(inconsistent=incons, ties=ties) if (incons or ties) else None))
        # FA-6 per-element budget, exact rational comparison
        over, eq, worst, min_slack = [], 0, None, None
        sq = 0.0
        for t in range(T_):
            for k in range(K_):
                err = abs(Fraction(y[t][k]) - Fraction(yref[t][k]))
                bud = atol + rtol * abs(Fraction(yref[t][k]))
                sq += float(err) ** 2
                slack = bud - err
                if min_slack is None or slack < min_slack[0]:
                    min_slack = (slack, t, k)
                if err == bud:
                    eq += 1
                if err > bud:
                    over.append(dict(row=t, col=k, obs=y[t][k], ref=yref[t][k], err=float(err), budget=float(bud)))
                if worst is None or err > worst[0]:
                    worst = (err, t, k)
        checks.append(check("FA-6", not over, dict(atol=armc["atol"], rtol=armc["rtol"], elements_over=len(over),
                                                   first_over=over[:10], elements_at_equality=eq)))
        # FA-12 exact reference winners (graph output), counted for every row
        mism = [dict(row=t, reference=topref[t], observed=top[t]) for t in range(T_) if top[t] != topref[t]]
        need = c["decision_rule"]["exact_reference_winners_required"]
        decision_ok = (T_ - len(mism)) >= need
        checks.append(check("FA-12", decision_ok, dict(exact=T_ - len(mism), required=need, mode=c["decision_rule"]["mode"],
                                                        mismatches=mism)))
        # FA-7 sensitivity diagnostic (never gates): rows decidable under this arm's budgets
        fa7 = []
        for t in range(T_):
            w = topref[t]
            bw = atol + rtol * abs(Fraction(yref[t][w]))
            tol = [k for k in range(K_) if k != w and
                   Fraction(yref[t][w]) - Fraction(yref[t][k]) <= bw + atol + rtol * abs(Fraction(yref[t][k]))]
            fa7.append(dict(row=t, classification="tie-tolerant" if tol else "decidable", tolerated_rivals=tol,
                            observed=top[t], observed_permitted=top[t] == w or top[t] in tol))
        fa7_fail = [r["row"] for r in fa7 if not r["observed_permitted"]]
        diag["FA-7"] = dict(tie_tolerant_rows=[r["row"] for r in fa7 if r["classification"] == "tie-tolerant"],
                            rows_outside_tolerance=fa7_fail, per_row=fa7)
        fa5_ok = not incons
        if fa5_ok and not over and fa7_fail:
            raise AssertionError("FA-7 failed while FA-5 and FA-6 passed: evaluator defect")
        # Precision characterisation (never gates)
        mx = float(worst[0])
        env = c.get("diagnostic_envelopes_empirical", {})
        band = "beyond the emulated envelopes"
        for name in ("FP32", "S16A32_family", "S16A16"):
            if name in env and mx <= float(env[name]):
                band = "within the %s emulation envelope" % name
                break
        diag["precision"] = dict(max_abs_error=mx, worst=dict(row=worst[1], col=worst[2]), rms_error=math.sqrt(sq / (T_ * K_)),
                                 min_slack=float(min_slack[0]), min_slack_at=dict(row=min_slack[1], col=min_slack[2]),
                                 envelope=band, note="empirical envelopes from the offline calibration; diagnostic only")
    else:
        for cid in ("FA-5", "FA-6", "FA-12"):
            checks.append(check(cid, False, "blocked by invalid or missing output", evaluated=False))

    failed = [x["id"] for x in checks if x["status"] == "fail"]
    classes = sorted({CHECK_CLASS[f] for f in failed}, key=CLASS_ORDER.index)
    decision_only = classes == ["decision mismatch"]
    if decision_only and c["decision_rule"]["mode"] == "report-only":
        verdict = "pass (score-only; decision mismatch recorded)"
        primary = None
    else:
        verdict = "pass" if not classes else "fail"
        primary = classes[0] if classes else None
    res.update(checks=checks, caught_by=failed, failure_classes=classes, primary_class=primary, verdict=verdict,
               diagnostics=diag, note="placement (R2) is not evaluated here")
    if shape_ok:
        res["output_sha256"] = dict(y=hashlib.sha256(struct.pack("<%df" % (T_ * K_), *[v for r in y for v in r])).hexdigest(),
                                    top=hashlib.sha256(struct.pack("<%di" % T_, *top)).hexdigest())
    return res


# --------------------------------------------------------------------------------------------- repeatability


def repeatability(c, chash, fixture, arm, dirs):
    groups, vals = {}, {}
    for dpath in dirs:
        rid = os.path.basename(os.path.normpath(dpath))
        try:
            yb = open(os.path.join(dpath, "y.bin"), "rb").read()
            tb = open(os.path.join(dpath, "top.bin"), "rb").read()
        except OSError:
            groups.setdefault("missing", []).append(rid)
            continue
        key = hashlib.sha256(yb).hexdigest() + ":" + hashlib.sha256(tb).hexdigest()
        groups.setdefault(key, []).append(rid)
        if len(yb) == T_ * K_ * 4:
            vals[rid] = struct.unpack("<%df" % (T_ * K_), yb)
    ids = sorted(vals)
    maxdiff = 0.0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            maxdiff = max(maxdiff, max(abs(a - b) for a, b in zip(vals[ids[i]], vals[ids[j]])))
    per = [evaluate_process(c, chash, fixture, arm, dpath) for dpath in dirs]
    if "missing" in groups:
        cls = "incomplete"
    elif len(groups) == 1:
        cls = "bitwise identical"
    elif all(p["checks"][[x["id"] for x in p["checks"]].index("FA-6")]["status"] == "pass" for p in per):
        cls = "within budget"
    else:
        cls = "outside budget"
    out = dict(arm=arm, processes=len(dirs), distinct_outputs=len(groups), groups=sorted(groups.values()),
               max_pairwise_abs_difference=maxdiff, classification=cls, evaluator_sha256=self_identity(), constants_sha256=chash)
    if arm == "A":
        ret = c.get("retained_cpu_control_sha256", {})
        want = ret.get("y.bin", "") + ":" + ret.get("top.bin", "")
        out["matches_retained_cpu_control"] = sorted(r for k, rs in groups.items() if k == want for r in rs)
        out["retained_note"] = "a difference from the retained digests is environment drift, not an acceptance failure"
    return out


# --------------------------------------------------------------------------------------------- window


def evaluate_window(c, chash, fixture, manifest_path):
    m = json.load(open(manifest_path, "rb"))
    base = os.path.dirname(os.path.abspath(manifest_path))
    planned = m["planned_sequence"]
    procs, seen = [], set()
    for p in m["processes"]:
        r = evaluate_process(c, chash, fixture, p["arm"], os.path.join(base, p["outputs"]), run_id=p["run_id"],
                             exit_status=p.get("exit_status"), binary_sha256=p.get("binary_sha256"))
        r["slot"] = p["slot"]
        procs.append(r)
        seen.add(p["slot"])
    missing = [s for s in planned if s not in seen]
    inval = list(m.get("host_invalidations") or [])
    id_fail = [r["run_id"] for r in procs if "FA-1" in r["caught_by"]]
    a_fail = [r["run_id"] for r in procs if r["arm"] == "A" and r["verdict"] != "pass"]
    b_fail = [dict(run_id=r["run_id"], slot=r["slot"], primary_class=r["primary_class"], caught_by=r["caught_by"])
              for r in procs if r["arm"] == "B" and r["verdict"] == "fail"]
    if inval or id_fail or a_fail:
        r1, outcome = "no result: invalid window", "O-8"
        reasons = inval + ["identity mismatch: %s" % x for x in id_fail] + ["arm-A control failed: %s" % x for x in a_fail]
    elif b_fail:
        r1, outcome, reasons = "fail", "O-1", ["arm-B process failed: %s (%s)" % (x["run_id"], x["primary_class"]) for x in b_fail]
    elif missing:
        r1, outcome, reasons = "incomplete: no arm-B failure observed", "R1 incomplete", ["not run: %s" % ", ".join(missing)]
    else:
        r1, outcome, reasons = "pass", "R1 pass", []
    summary = [dict(slot=r["slot"], run_id=r["run_id"], arm=r["arm"], verdict=r["verdict"], primary_class=r["primary_class"],
                    caught_by=r["caught_by"],
                    exact_winners=next(((x["detail"] or {}).get("exact") for x in r["checks"] if x["id"] == "FA-12"
                                        and isinstance(x["detail"], dict)), None))
               for r in procs]
    return dict(window_id=m.get("window_id"), r1=r1, outcome=outcome, reasons=reasons, planned=planned, missing=missing,
                stop_reason=m.get("stop_reason"), b_failures_observed=b_fail, processes=summary,
                r2="not evaluated by this tool; trace exports are judged under the run sheet's attribution rules",
                evaluator_sha256=self_identity(), constants_sha256=chash, detail=procs)


# --------------------------------------------------------------------------------------------- CLI


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("process", "window", "repeat"):
        s = sub.add_parser(name)
        s.add_argument("--constants", required=True)
        s.add_argument("--fixture", required=True)
        s.add_argument("--json")
        if name == "process":
            s.add_argument("--arm", required=True, choices=["A", "B"])
            s.add_argument("--outputs", required=True)
            s.add_argument("--run-id")
            s.add_argument("--exit-status", type=int)
            s.add_argument("--binary-sha256")
        elif name == "window":
            s.add_argument("--manifest", required=True)
        else:
            s.add_argument("--arm", required=True, choices=["A", "B"])
            s.add_argument("--outputs", required=True, nargs="+")
    a = ap.parse_args(argv)
    c, chash = load_constants(a.constants)
    if a.cmd == "process":
        out = evaluate_process(c, chash, a.fixture, a.arm, a.outputs, a.run_id, a.exit_status, a.binary_sha256)
    elif a.cmd == "window":
        out = evaluate_window(c, chash, a.fixture, a.manifest)
    else:
        out = repeatability(c, chash, a.fixture, a.arm, a.outputs)
    text = json.dumps(out, indent=1, sort_keys=True) + "\n"
    if a.json:
        with open(a.json, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
