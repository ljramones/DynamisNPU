#!/usr/bin/env python3
"""Independent check of consumer receipts (N1 review finding R1). Python 3.11+ standard library only.

    python3 -I n1_receipts_verify.py offline DIR --jar-sha256 H --not-before EPOCH
    python3 -I n1_receipts_verify.py live-l2 DIR --jar-sha256 H --library-sha256 L --not-before EPOCH [--repeats 3]

Re-reads the runner's receipts without trusting its verdicts: every process record must exist once, in sequence,
with its stdout and stderr files hashing to the recorded digests and its recorded exit code equal to the expected
one. Each semantic fact is re-derived from the observation lines themselves. Receipts older than --not-before, from
another jar, or with missing, extra or duplicated processes are rejected. Prints one JSON verdict; exit 0 PASS,
1 FAIL.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

FEATURES = "[status-on-every-call, generation-handles, call-leases, policy-refusal, checked-layout, library-identity]"


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def kv(text):
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)=(.*)$", line)
        if m:
            if m.group(1) in out:
                out.setdefault("_duplicates", []).append(m.group(1))
            out[m.group(1)] = m.group(2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("offline", "live-l2"))
    ap.add_argument("dir")
    ap.add_argument("--jar-sha256", required=True)
    ap.add_argument("--library-sha256")
    ap.add_argument("--not-before", type=float, required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--asset-tree-sha256", help="live-l2: the frozen asset package digest the receipts must name")
    a = ap.parse_args()
    d = os.path.abspath(a.dir)
    fails = []

    def need(cond, msg):
        if not cond:
            fails.append(msg)
        return cond

    try:
        summary = json.load(open(os.path.join(d, "summary.json")))
        setup = json.load(open(os.path.join(d, "setup.json")))
    except (OSError, ValueError) as e:
        print(json.dumps({"verdict": "FAIL", "failures": ["summary or setup unreadable: %s" % e]}))
        return 1
    need(summary.get("mode") == a.mode, "summary mode %r" % summary.get("mode"))
    need(summary.get("ok") is True and summary.get("exit") == 0, "runner reported failure: %r" % summary.get("message"))
    need(summary.get("jar_sha256") == a.jar_sha256 and setup.get("jar_sha256") == a.jar_sha256,
         "receipts are for another jar (%s)" % setup.get("jar_sha256"))
    lib = setup.get("library_member_sha256")
    need(lib and setup.get("packaged_digest") == lib, "library member and packaged digest disagree")
    if a.library_sha256:
        need(lib == a.library_sha256, "library %s is not the L1 library %s" % (lib, a.library_sha256))
    if a.mode == "live-l2":
        need(setup.get("asset_tree_sha256") and (not a.asset_tree_sha256 or setup.get("asset_tree_sha256") == a.asset_tree_sha256),
             "asset package %s is not the frozen %s" % (setup.get("asset_tree_sha256"), a.asset_tree_sha256))
    need(summary.get("started_epoch", 0) >= a.not_before, "stale receipts: started %s before %s" % (
        summary.get("started_epoch"), a.not_before))

    expected = ["java-version", "javac"]
    if a.mode == "offline":
        expected += ["discover", "refusals", "tampered-jar", "missing-digest", "linux-portable-path", "macos26",
                     "access-to-consumer-only", "default-access-flags"]
    else:
        expected += ["discover"] + ["inspect-%d" % i for i in range(1, a.repeats + 1)]
    files = sorted(glob.glob(os.path.join(d, "process-*.json")))
    recs = []
    for f in files:
        try:
            recs.append(json.load(open(f)))
        except (OSError, ValueError) as e:
            fails.append("process record %s unreadable: %s" % (os.path.basename(f), e))
    names = [r.get("name") for r in recs]
    need(names == expected, "process records %r, expected %r" % (names, expected))
    need([r.get("seq") for r in recs] == list(range(1, len(recs) + 1)), "process sequence not contiguous")
    in_summary = [p.get("name") for p in summary.get("processes", [])]
    need(in_summary == names, "summary lists %r" % in_summary)
    texts = {}
    for r in recs:
        n = r.get("name")
        so, se = os.path.join(d, n + ".stdout"), os.path.join(d, n + ".stderr")
        if not (need(os.path.isfile(so) and os.path.isfile(se), "%s: output files missing" % n)):
            continue
        need(sha(so) == r.get("stdout_sha256") and sha(se) == r.get("stderr_sha256"), "%s: output changed after recording" % n)
        need(r.get("rc") == r.get("expected_rc") == 0, "%s: exit %r (expected 0)" % (n, r.get("rc")))
        need(r.get("start_epoch", 0) >= a.not_before, "%s: stale (started before the run)" % n)
        texts[n] = open(so, encoding="utf-8", errors="replace").read()
        if n not in ("java-version", "javac"):
            lines = [l for l in texts[n].splitlines() if l.strip()]
            need(bool(lines), "%s: empty output" % n)
            verdicts = [l for l in lines if l.startswith("VERDICT ")]
            need(len(verdicts) == 1 and lines and lines[-1] == verdicts[0] and verdicts[0].startswith("VERDICT PASS "),
                 "%s: verdict lines %r" % (n, verdicts))
    jv = open(os.path.join(d, "java-version.stderr"), errors="replace").read() if os.path.isfile(
        os.path.join(d, "java-version.stderr")) else ""
    need('version "25' in jv, "java is not JDK 25")

    def identity(n, k):
        need(k.get("abi") == "2" and k.get("identity.abi") == "2", "%s: ABI %r/%r" % (n, k.get("abi"), k.get("identity.abi")))
        need(k.get("identity.source") == "resource", "%s: source %r" % (n, k.get("identity.source")))
        need(k.get("identity.pinned") == "true", "%s: digest not pinned" % n)
        need(k.get("identity.sha256") == lib, "%s: library digest %r" % (n, k.get("identity.sha256")))
        need(k.get("identity.features") == FEATURES, "%s: features %r" % (n, k.get("identity.features")))
        need(k.get("identity.bits") == "0x3f", "%s: feature bits %r (test hooks or missing features)" % (n, k.get("identity.bits")))
        need(k.get("identity.path.private-temp") == "true", "%s: library not in a private temp dir" % n)
        need(k.get("runtime_info.keys") == "true", "%s: runtime info keys" % n)

    facts = {}
    for n, text in texts.items():
        k = kv(text)
        need("_duplicates" not in k, "%s: duplicated observation keys %r" % (n, k.get("_duplicates")))
        if n in ("java-version", "javac"):
            continue
        need(k.get("module") == "external.consumer" and k.get("runtime-module") == "org.dynamisengine.npu",
             "%s: not on the module path" % n)
        if n in ("discover", "default-access-flags"):
            identity(n, k)
        elif n == "refusals":
            for key, want in (("exclude-gpu", "POLICY_REFUSED"), ("require-neural-engine", "POLICY_REFUSED"),
                              ("missing-asset", "LOAD_FAILED"), ("non-model-file", "LOAD_FAILED"), ("still-available", "true")):
                need(k.get(key) == want, "refusals: %s=%r" % (key, k.get(key)))
        elif n in ("tampered-jar", "missing-digest", "linux-portable-path", "macos26", "access-to-consumer-only"):
            want = {"tampered-jar": "LIBRARY_REJECTED", "missing-digest": "LIBRARY_REJECTED",
                    "linux-portable-path": "UNSUPPORTED_PLATFORM", "macos26": "UNSUPPORTED_PLATFORM",
                    "access-to-consumer-only": "BRIDGE_UNAVAILABLE"}[n]
            need(k.get("available") == "false", "%s: available %r" % (n, k.get("available")))
            need((k.get("reason") or "").startswith(want + " "), "%s: reason %r" % (n, k.get("reason")))
            need(k.get("later-use") == want and k.get("jvm-usable") == "true", "%s: later use / JVM" % n)
        elif n.startswith("inspect-"):
            identity(n, k)
            want = {"functions": "[main]", "model-close-with-session": "BUSY", "model-open-after-busy": "true",
                    "parent-usable": "OPENED", "session-closes": "[NO-EXCEPTION, NO-EXCEPTION]", "session-closed": "true",
                    "model-close": "NO-EXCEPTION", "model-closed": "true", "model-close-again": "NO-EXCEPTION",
                    "model-use-after-close": "CLOSED", "runtime-available": "true OK"}
            for key, v in want.items():
                need(k.get(key) == v, "%s: %s=%r, expected %r" % (n, key, k.get(key), v))
            sig = k.get("signature.main") or ""
            for frag in ("TensorSpec[name=x, type=FLOAT32, shape=[1, 16, 64]]",
                         "TensorSpec[name=y, type=FLOAT32, shape=[1, 16, 32]]",
                         "TensorSpec[name=top, type=INT32, shape=[1, 16, 1]]"):
                need(frag in sig, "%s: signature lacks %s" % (n, frag))
            try:
                p = json.loads(k.get("placement") or "")
            except ValueError:
                p = {}
                fails.append("%s: placement not JSON" % n)
            facts[n] = {"pid": next((r.get("pid") for r in recs if r.get("name") == n), None), "placement": p}
            need(p.get("requested_policy") == "cpu-only", "%s: requested %r" % (n, p.get("requested_policy")))
            need(p.get("enforced_restriction") == "cpu-only", "%s: restriction %r" % (n, p.get("enforced_restriction")))
            need(p.get("fallback_permitted") is False, "%s: fallback %r" % (n, p.get("fallback_permitted")))
            need(p.get("permitted_units") == ["cpu"], "%s: permitted %r" % (n, p.get("permitted_units")))
            need(p.get("observed_placement") == "unknown", "%s: observed %r" % (n, p.get("observed_placement")))
    if a.mode == "live-l2":
        pids = [f["pid"] for f in facts.values()]
        need(len(pids) == a.repeats and len(set(pids)) == a.repeats and None not in pids,
             "inspect processes %r are not %d distinct processes" % (pids, a.repeats))
    if a.mode == "offline":
        warn = open(os.path.join(d, "default-access-flags.stderr"), errors="replace").read() if os.path.isfile(
            os.path.join(d, "default-access-flags.stderr")) else ""
        need("--enable-native-access=org.dynamisengine.npu" in warn, "default-access-flags: JDK warning missing")
    out = {"verdict": "FAIL" if fails else "PASS", "mode": a.mode, "dir": os.path.basename(d), "jar_sha256": a.jar_sha256,
           "library_sha256": lib, "processes": names, "failures": fails,
           "inspect": {n: {"pid": f["pid"]} for n, f in facts.items()}}
    print(json.dumps(out, sort_keys=True))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
