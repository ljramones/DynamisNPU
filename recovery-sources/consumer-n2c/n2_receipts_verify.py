#!/usr/bin/env python3
"""Independent check of the N2 outside-consumer receipts. Python 3.11+ standard library only.

    python3 -I n2_receipts_verify.py offline DIR --jar-sha256 H --not-before EPOCH
    python3 -I n2_receipts_verify.py live DIR --jar-sha256 H --library-sha256 L --not-before EPOCH

Re-reads n2_consumer_run.py's receipts without trusting its verdicts. Every expected process record must exist
exactly once, in order, with stdout and stderr hashing to the recorded digests and the recorded exit code 0. The
semantic facts are re-derived from the observation lines: every typed refusal of the `views` scenario; in `live`,
also bit-identical y, intact canaries, ledger counts (including the corrections round's bridge, partial and
interrupted fields), the packaged library identity, observed placement `unknown`, and the malformed and undeclared
binding names refused on every route with sentinels intact, nothing moved and the same y afterwards (N2
corrections, finding A). Prints one JSON verdict; exit 0 PASS, 1 FAIL.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

REFUSALS = {"negative-stride": "INVALID_ARGUMENT", "misaligned-offset": "INVALID_ARGUMENT",
            "misaligned-stride": "INVALID_ARGUMENT", "beyond-memory": "INVALID_ARGUMENT",
            "stride-count": "INVALID_ARGUMENT", "overflow": "INVALID_ARGUMENT", "rank-9": "SHAPE_MISMATCH",
            "negative-dimension": "SHAPE_MISMATCH", "untransferable-type": "UNSUPPORTED",
            "overlapping-destination": "INVALID_ARGUMENT", "read-only-destination": "INVALID_ARGUMENT",
            "empty-destination": "SHAPE_MISMATCH", "closed-memory": "INVALID_ARGUMENT"}
# N2 corrections, finding A: the live transport scenario's binding-name refusals.
NAME_REFUSALS = {"name.setInput-tensor.nul-middle": "INVALID_ARGUMENT", "name.setInput-tensor.nul-end": "INVALID_ARGUMENT",
                 "name.setInput-view.nul-start": "INVALID_ARGUMENT",
                 "name.setInput-tensor.lone-surrogate": "INVALID_ARGUMENT", "name.setInput-tensor.case": "NOT_FOUND",
                 "name.setInput-view.suffix": "NOT_FOUND", "name.output.nul-middle": "INVALID_ARGUMENT",
                 "name.output.other-direction": "NOT_FOUND", "name.readOutput.nul-end": "INVALID_ARGUMENT",
                 "name.readOutput.case": "NOT_FOUND", "name.run.nul-middle": "INVALID_ARGUMENT"}
REFUSED_NAMES = ["x\\0evil", "x\\0", "\\0x", "x\\uD800", "X", "xevil", "y\\0evil", "y\\0", "Y", "x"]


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def kv(text):
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)=(.*)$", line)
        if m:
            out.setdefault(m.group(1), []).append(m.group(2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("offline", "live"))
    ap.add_argument("dir")
    ap.add_argument("--jar-sha256", required=True)
    ap.add_argument("--library-sha256")
    ap.add_argument("--not-before", type=float, required=True)
    a = ap.parse_args()
    fails, facts = [], {}

    def need(cond, msg):
        if not cond:
            fails.append(msg)
        return cond

    d = os.path.abspath(a.dir)
    summary = json.load(open(os.path.join(d, "summary.json")))
    need(summary.get("ok") is True and summary.get("exit") == 0, "runner summary is not ok")
    need(summary.get("jar_sha256") == a.jar_sha256, "receipts are for another jar")
    need(summary.get("started_epoch", 0) >= a.not_before, "receipts are older than --not-before")
    want = ["java-version", "javac", "views"] + (["transport"] if a.mode == "live" else [])
    recs = sorted(glob.glob(os.path.join(d, "process-*.json")))
    names = [json.load(open(r))["name"] for r in recs]
    need(names == want, "process records %r, expected %r" % (names, want))
    out = {}
    for r in recs:
        rec = json.load(open(r))
        n = rec["name"]
        so, se = os.path.join(d, n + ".stdout"), os.path.join(d, n + ".stderr")
        need(rec.get("rc") == 0 and rec.get("expected_rc") == 0 and rec.get("ok") is True, "%s: exit %r" % (n, rec.get("rc")))
        need(os.path.isfile(so) and sha(so) == rec.get("stdout_sha256"), "%s: stdout digest differs" % n)
        need(os.path.isfile(se) and sha(se) == rec.get("stderr_sha256"), "%s: stderr digest differs" % n)
        need(rec.get("start_epoch", 0) >= a.not_before, "%s: started before --not-before" % n)
        out[n] = open(so, errors="replace").read() if os.path.isfile(so) else ""
    for n in ("views", "transport"):
        if n not in want:
            continue
        lines = [l for l in out.get(n, "").splitlines() if l.strip()]
        need(lines and lines[-1] == "VERDICT PASS " + n and sum(l.startswith("VERDICT ") for l in lines) == 1,
             "%s: final verdict line" % n)
        o = kv(out.get(n, ""))
        need(o.get("module") == ["external.n2consumer"] and o.get("runtime-module") == ["org.dynamisengine.npu"],
             "%s: not run as named modules" % n)
    v = kv(out.get("views", ""))
    got = {k[len("refusal."):]: vals[0] for k, vals in v.items() if k.startswith("refusal.")}
    need(got == REFUSALS, "views refusals differ: %r" % {k: (got.get(k), REFUSALS.get(k))
                                                          for k in set(got) | set(REFUSALS) if got.get(k) != REFUSALS.get(k)})
    need(v.get("dense.byteStrides") == ["[12, 4]"] and v.get("padded.extent") == ["36"], "views: strides or extent")
    facts["views_refusals"] = len(got)
    if a.mode == "live":
        t = kv(out.get("transport", ""))
        need(t.get("identity.source") == ["resource"], "transport: library not from the packaged resource")
        need(a.library_sha256 and t.get("identity.sha256") == [a.library_sha256], "transport: library digest")
        need(t.get("placement.requested") == ["cpu-only"] or t.get("placement.requested") == ["CPU_ONLY"],
             "transport: requested policy %r" % t.get("placement.requested"))
        need(t.get("placement.observed") == ["unknown"], "transport: observed placement is not unknown")
        need(t.get("y.bitwise-equal") == ["true"], "transport: y through views differs from the dense run")
        c = (t.get("y.canaries") or ["?"])[0].split("/")
        need(len(c) == 2 and c[0] == c[1] and c[0] != "0", "transport: canaries %r" % t.get("y.canaries"))
        ledger = t.get("ledger", [])
        entries = {}
        for line in ledger:
            m = re.fullmatch(r"Entry\[(.*)\]", line.strip())
            fields = dict(kv.split("=", 1) for kv in m.group(1).split(", ")) if m else {}
            entries[(fields.get("binding"), fields.get("direction"), fields.get("route"))] = fields
        extent = {k: (t.get(k + ".extent") or [None])[0] for k in ("x", "y")}
        for key, binding, payload in ((("x", "INPUT", "VIEW"), "x", "4096"), (("y", "OUTPUT", "VIEW"), "y", "2048")):
            e = entries.get(key, {})
            need(e.get("refused") == "0" and e.get("attempts") == "1" and e.get("completed") == "1"
                 and e.get("logicalBytes") == payload and e.get("stagingBytesAllocated") == payload
                 and e.get("javaBytesCopied") == payload and e.get("heapBytesAllocated") == "0"
                 and e.get("accessibleExtentBytes") == extent[binding]
                 and int(e.get("temporaryBytesAllocated") or "0") > 0
                 and e.get("bridgeBytesCopied") == payload and e.get("partialBytesCopied") == "0"
                 and e.get("interruptedCopies") == "0",
                 "transport: %s view ledger entry %r" % (binding, e))
        rep = json.loads((t.get("report") or ["{}"])[0])
        need(rep.get("input_bytes_copied") == 4096 + 4096 and rep.get("input_writes") == 2,
             "transport: bridge input accounting %r/%r" % (rep.get("input_writes"), rep.get("input_bytes_copied")))
        need(rep.get("input_storage_allocations") == 2 and rep.get("input_storage_allocations_discarded") == 0,
             "transport: bridge input storage %r/%r" % (rep.get("input_storage_allocations"),
                                                        rep.get("input_storage_allocations_discarded")))
        names = {k[len("refusal."):]: vals[0] for k, vals in t.items() if k.startswith("refusal.")}
        need(names == NAME_REFUSALS, "transport: binding-name refusals differ: %r" % {
            k: (names.get(k), NAME_REFUSALS.get(k)) for k in set(names) | set(NAME_REFUSALS)
            if names.get(k) != NAME_REFUSALS.get(k)})
        need(t.get("names.sentinels") == ["2048/2048"], "transport: a refused readOutput wrote %r" % t.get("names.sentinels"))
        need(t.get("names.declared-entries-unchanged") == ["true"], "transport: refusals charged a declared binding")
        need(t.get("names.nothing-moved") == ["true"], "transport: something moved under a refused name")
        need(t.get("names.ledger-refusals") == ["10"], "transport: ledger refusals %r" % t.get("names.ledger-refusals"))
        need(t.get("names.refused-name") == REFUSED_NAMES, "transport: refused names %r" % t.get("names.refused-name"))
        need(t.get("names.recovery-y-equal") == ["true"], "transport: y after the refusals differs")
        facts["name_refusals"] = len(names)
        facts["transport"] = {"canaries": t.get("y.canaries"), "ledger_entries": len(ledger),
                              "placement_observed": t.get("placement.observed"),
                              "input_writes": rep.get("input_writes"), "output_reads": rep.get("output_reads")}
    print(json.dumps({"verdict": "FAIL" if fails else "PASS", "failures": fails, "facts": facts, "exports": {},
                      "jar_sha256": a.jar_sha256, "library_sha256": a.library_sha256}, sort_keys=True))
    return 1 if fails else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 - any internal error is a FAIL verdict
        print(json.dumps({"verdict": "FAIL", "failures": ["verifier error: %s: %s" % (type(e).__name__, e)],
                          "facts": {}, "exports": {}}, sort_keys=True))
        sys.exit(1)
