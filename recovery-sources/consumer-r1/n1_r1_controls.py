#!/usr/bin/env python3
"""R1 negative controls for the corrected consumer runner and receipt verifier. No model calls.

    python3 -I n1_r1_controls.py --jar JAR --jar-sha256 H --other-jar OTHER --out NEW_DIR

Each control runs the real runner (n1_consumer_run.py) and, where receipts exist, the real verifier
(n1_receipts_verify.py), and asserts the outcome: the successful controls must pass and every defect must be
rejected. Defects in the JVM outcome are produced by a stand-in `java` (a small script in a stand-in JDK home)
that passes discovery through to the real JDK and fabricates `inspect` output, so no model is ever loaded:
  C0  offline success control (real JVMs, real jar; every expected negative discovery case asserted)
  C1  live-l2 harness control: stand-in inspect output that is correct passes runner and verifier
  N1  failed compilation                N2  failed middle JVM (exit 17)    N3  exit 0 with incorrect BUSY
  N4  wrong signature                   N5  missing repeat                 N6  duplicated repeat
  N7  empty output                      N8  wrong jar                      N9  stale receipts (existing output dir,
  N10 receipts older than the run       N11 receipts from another jar          refused before any JVM)
  N12 the original runner's defect: a stand-in exit 17 in the inspect loop
  N13 asset is a plain file         N14 asset differs from the frozen digest   N15 receipts name another asset
Prints one line per control and writes controls.json. Exit 0 only if every control behaved as expected.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "n1_consumer_run.py")
VERIFY = os.path.join(HERE, "n1_receipts_verify.py")
REAL_JDK = "/Library/Java/JavaVirtualMachines/temurin-25.jdk/Contents/Home"

STANDIN_JAVA = r'''#!/usr/bin/python3 -I
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(os.path.join(here, "..", "standin.json")))
real = cfg["real_java"]
args = sys.argv[1:]
if args == ["-version"] or "inspect" not in args and not any(s in args for s in cfg.get("fail_scenarios", {})):
    os.execv(real, [real] + args)
for s, code in cfg.get("fail_scenarios", {}).items():
    if s in args and "inspect" not in args:
        print("scenario=" + s)
        sys.exit(code)
lib = args[-1]
mode = cfg["inspect"]
counter = os.path.join(here, "..", "inspect-count")
k = int(open(counter).read()) + 1 if os.path.exists(counter) else 1
open(counter, "w").write(str(k))
if mode == "empty":
    sys.exit(0)
if mode == "exit17-second" and k == 2:
    print("scenario=inspect")
    sys.exit(17)
busy = "NO-EXCEPTION" if mode == "bad-busy" else "BUSY"
x = "[1, 8, 128]" if mode == "wrong-signature" else "[1, 16, 64]"
lines = ["scenario=inspect", "java=25.0.4+7-LTS", "module=external.consumer", "runtime-module=org.dynamisengine.npu",
         "abi=2", "identity.abi=2", "identity.source=resource", "identity.pinned=true", "identity.sha256=" + lib,
         "identity.features=[status-on-every-call, generation-handles, call-leases, policy-refusal, checked-layout, library-identity]",
         "identity.bits=0x3f", "identity.path.private-temp=true", "runtime_info.keys=true", "functions=[main]",
         "signature.main=FunctionSignature[name=main, inputs=[TensorSpec[name=x, type=FLOAT32, shape=" + x + "]], "
         "outputs=[TensorSpec[name=y, type=FLOAT32, shape=[1, 16, 32]], TensorSpec[name=top, type=INT32, shape=[1, 16, 1]]], states=[]]",
         'placement={"requested_policy":"cpu-only","enforced_restriction":"cpu-only","fallback_permitted":false,'
         '"permitted_units":["cpu"],"planned_placement":"unknown","observed_placement":"unknown","evidence_source":"none"}',
         "model-close-with-session=" + busy, "model-open-after-busy=true", "parent-usable=OPENED",
         "session-closes=[NO-EXCEPTION, NO-EXCEPTION]", "session-closed=true", "model-close=NO-EXCEPTION",
         "model-closed=true", "model-close-again=NO-EXCEPTION", "model-use-after-close=CLOSED", "runtime-available=true OK",
         "VERDICT PASS inspect"]
print("\n".join(lines))
'''


def standin_jdk(root, cfg):
    home = os.path.join(root, "jdk")
    os.makedirs(os.path.join(home, "bin"))
    with open(os.path.join(home, "bin", "java"), "w") as fh:
        fh.write(STANDIN_JAVA)
    os.chmod(os.path.join(home, "bin", "java"), 0o700)
    os.symlink(os.path.join(REAL_JDK, "bin", "javac"), os.path.join(home, "bin", "javac"))
    cfg = dict(cfg, real_java=os.path.join(REAL_JDK, "bin", "java"))
    with open(os.path.join(home, "standin.json"), "w") as fh:
        json.dump(cfg, fh)
    return home


def run(argv, log):
    p = subprocess.run(argv, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    with open(log, "x") as fh:
        fh.write("argv: %r\nexit: %d\n--- stdout\n%s--- stderr\n%s" % (argv, p.returncode, p.stdout, p.stderr))
    return p.returncode, p.stdout, p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jar", required=True)
    ap.add_argument("--jar-sha256", required=True)
    ap.add_argument("--other-jar", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, mode=0o700)
    # A placeholder package directory, never opened: the stand-in fabricates inspect output.
    asset = os.path.join(out, "placeholder.aimodel")
    os.mkdir(asset, 0o700)
    with open(os.path.join(asset, "metadata.json"), "x") as fh:
        fh.write('{"stand-in": "never loaded"}\n')
    sys.path.insert(0, HERE)
    sys.dont_write_bytecode = True
    import n1_consumer_run  # noqa: E402 - the runner's own digest, so the control pins what the runner computes
    asset_sha = n1_consumer_run.asset_tree_sha256(asset)
    plain_asset = os.path.join(out, "plain-file.aimodel")
    with open(plain_asset, "x") as fh:
        fh.write("a plain file is not an .aimodel package\n")
    py = sys.executable
    results = []

    def control(cid, what, expect_runner, expect_verify, runner_args, verify_args=None, prep=None):
        d = os.path.join(out, cid)
        os.mkdir(d, 0o700)
        t0 = time.time()
        receipts = os.path.join(d, "receipts")
        if prep:
            prep(d, receipts)
        rc, so, se = run([py, "-I", RUNNER] + runner_args(d, receipts), os.path.join(d, "runner.log"))
        vrc = None
        if verify_args is not None:
            vrc, vso, _ = run([py, "-I", VERIFY] + verify_args(d, receipts, t0), os.path.join(d, "verify.log"))
        ok = (rc == expect_runner) and (expect_verify is None or vrc == expect_verify)
        rec = {"id": cid, "what": what, "runner_exit": rc, "expected_runner_exit": expect_runner,
               "verify_exit": vrc, "expected_verify_exit": expect_verify, "as_expected": ok}
        results.append(rec)
        print("%s %-4s %s: runner %s (want %s), verify %s (want %s)" % (
            "ok  " if ok else "FAIL", cid, what, rc, expect_runner, vrc, expect_verify), flush=True)

    jar, h = os.path.abspath(a.jar), a.jar_sha256
    base = lambda mode: (lambda d, r: [mode, "--jar", jar, "--jar-sha256", h, "--out", r])  # noqa: E731
    live = lambda home, rep=3, ast=asset, pin=asset_sha: (lambda d, r: [  # noqa: E731
        "live-l2", "--jar", jar, "--jar-sha256", h, "--out", r, "--asset", ast, "--asset-tree-sha256", pin,
        "--repeats", str(rep), "--java-home", home(d)])
    ver = lambda mode, rep=3: (lambda d, r, t0: [mode, r, "--jar-sha256", h, "--not-before", str(t0), "--repeats", str(rep)]  # noqa: E731
                               + (["--asset-tree-sha256", asset_sha] if mode == "live-l2" else []))

    def home_for(cfg):
        return lambda d: standin_jdk(d, cfg) if not os.path.isdir(os.path.join(d, "jdk")) else os.path.join(d, "jdk")

    control("C0", "offline success control, expected negative discovery cases asserted", 0, 0, base("offline"),
            ver("offline"))
    control("C1", "live-l2 harness control (correct stand-in inspect output)", 0, 0,
            live(home_for({"inspect": "good"})), ver("live-l2"))

    def broken_src(d, _r):
        shutil.copytree(os.path.join(HERE, "src"), os.path.join(d, "src"))
        with open(os.path.join(d, "src", "external", "consumer", "Main.java"), "a") as fh:
            fh.write("\nthis does not compile\n")
    control("N1", "failed compilation", 1, None, lambda d, r: base("offline")(d, r) + ["--src", os.path.join(d, "src")],
            prep=broken_src)
    control("N2", "failed middle JVM (refusals exits 17)", 1, 1,
            lambda d, r: base("offline")(d, r) + ["--java-home", home_for({"inspect": "good", "fail_scenarios": {"refusals": 17}})(d)],
            ver("offline"))
    control("N3", "exit 0 with incorrect BUSY", 0, 1, live(home_for({"inspect": "bad-busy"})), ver("live-l2"))
    control("N4", "wrong signature", 0, 1, live(home_for({"inspect": "wrong-signature"})), ver("live-l2"))
    control("N5", "missing repeat (two of three)", 0, 1, live(home_for({"inspect": "good"}), rep=2), ver("live-l2"))

    control("N6", "duplicated repeat", 0, 1, live(home_for({"inspect": "good"})),
            lambda d, r, t0: (_duplicate(r), ver("live-l2")(d, r + "-dup", t0))[1])
    control("N7", "empty output", 1, 1, live(home_for({"inspect": "empty"})), ver("live-l2"))
    control("N8", "wrong jar", 2, 1, lambda d, r: ["offline", "--jar", os.path.abspath(a.other_jar), "--jar-sha256", h,
                                                   "--out", r], ver("offline"))
    control("N9", "stale receipts: existing output dir refused", 2, None, base("offline"),
            prep=lambda d, r: os.mkdir(r, 0o700))
    control("N10", "receipts older than the run", 0, 1, live(home_for({"inspect": "good"})),
            lambda d, r, t0: [x if x != str(t0) else str(time.time() + 3600) for x in ver("live-l2")(d, r, t0)])
    control("N11", "receipts from another jar", 0, 1, live(home_for({"inspect": "good"})),
            lambda d, r, t0: ["live-l2", r, "--jar-sha256", "0" * 64, "--not-before", str(t0)])
    control("N12", "inspect loop: second JVM exits 17 (original runner returned 0)", 1, 1,
            live(home_for({"inspect": "exit17-second"})), ver("live-l2"))
    control("N13", "asset is a plain file, not an .aimodel package (refused before any JVM)", 2, None,
            live(home_for({"inspect": "good"}), ast=plain_asset))
    control("N14", "asset package differs from the frozen digest (refused before any JVM)", 2, None,
            live(home_for({"inspect": "good"}), pin="0" * 64))
    control("N15", "receipts name another asset package", 0, 1, live(home_for({"inspect": "good"})),
            lambda d, r, t0: [x if x != asset_sha else "f" * 64 for x in ver("live-l2")(d, r, t0)])
    with open(os.path.join(out, "controls.json"), "x") as fh:
        json.dump(results, fh, indent=1)
    bad = [r["id"] for r in results if not r["as_expected"]]
    print("R1 controls: %d run, %d as expected%s" % (len(results), len(results) - len(bad),
                                                      (", NOT AS EXPECTED: %s" % bad) if bad else ""))
    return 1 if bad else 0


def _duplicate(receipts):
    """Copy of passing receipts with one inspect process recorded twice (the copy, never the original)."""
    dup = receipts + "-dup"
    shutil.copytree(receipts, dup)
    recs = sorted(f for f in os.listdir(dup) if f.startswith("process-") and "inspect-3" in f)
    src = os.path.join(dup, recs[0])
    rec = json.load(open(src))
    rec["seq"] += 1
    rec["name"] = "inspect-3"
    with open(os.path.join(dup, "process-%02d-inspect-3.json" % rec["seq"]), "x") as fh:
        json.dump(rec, fh)


if __name__ == "__main__":
    sys.exit(main())
