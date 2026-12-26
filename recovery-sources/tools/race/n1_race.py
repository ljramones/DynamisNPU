#!/usr/bin/env python3
"""Private N1 race check driver (session corrections). No model calls: synthetic test-hook models only.

    python3 -I n1_race.py --build <checkout>/target --out <new evidence dir> --iterations N --seed S [--expect pass|fail]

Reads the gate (must be CLEAR), compiles RunCloseRace.java against the build's classes and test classes, and runs it
with flags 0 (one input) and 8 (two inputs) against the build's test-hook library. Every command's argv, stdout,
stderr and exit are kept. --expect fail records a pre-fix build, where loss is the expected outcome.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "p2"))
import n1_p2_config as C  # noqa: E402

GATE = os.path.join(HERE, "..", "gate.sh")


def run(out, n, label, argv, env=None):
    base = os.path.join(out, "%02d-%s" % (n, label))
    e = {k: os.environ[k] for k in ("HOME", "USER", "LANG", "TMPDIR") if k in os.environ}
    e["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
    e.update(env or {})
    t0 = time.time()
    with open(base + ".stdout", "xb") as o, open(base + ".stderr", "xb") as er:
        rc = subprocess.run(argv, stdout=o, stderr=er, stdin=subprocess.DEVNULL, env=e, timeout=900).returncode
    rec = {"label": label, "argv": argv, "exit": rc, "start_epoch": t0, "duration_s": round(time.time() - t0, 2)}
    with open(base + ".status.json", "x") as fh:
        json.dump(rec, fh, indent=1, sort_keys=True)
    print("%-24s exit %s %.1fs" % (label, rc, rec["duration_s"]), flush=True)
    return rc, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--expect", choices=("pass", "fail"), default="pass")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, mode=0o700)
    g = subprocess.run([GATE, "n1d-race"], capture_output=True, text=True, timeout=120)
    with open(os.path.join(out, "gate.json"), "x") as fh:
        fh.write(g.stdout)
    if g.returncode != 0:
        raise SystemExit("gate is not CLEAR: " + g.stdout[:300])
    build = os.path.abspath(a.build)
    cp = os.path.join(build, "classes") + ":" + os.path.join(build, "test-classes")
    lib = os.path.join(build, "native-tools", "libdynamis_npu_testhooks.dylib")
    classes = os.path.join(out, "race-classes")
    java = C.JDK + "/bin/java"
    rc, _ = run(out, 1, "javac", [C.JDK + "/bin/javac", "--release", "25", "-cp", cp, "-d", classes,
                                  os.path.join(HERE, "RunCloseRace.java")])
    if rc != 0:
        raise SystemExit("javac failed")
    results = {}
    for n, flags in ((2, 0), (3, 8)):
        rc, base = run(out, n, "race-flags-%d" % flags,
                       [java, "--enable-native-access=ALL-UNNAMED", "-Ddynamisnpu.native.library=" + lib,
                        "-Ddynamisnpu.native.library.production=" + os.path.join(build, "classes", "native", "macos-aarch64",
                                                                                 "libdynamis_npu.dylib"),
                        "-Ddynamisnpu.test-hooks.allowed=true", "-cp", classes + ":" + cp,
                        "org.dynamisengine.npu.RunCloseRace", str(a.iterations), str(a.seed), str(flags)])
        with open(base + ".stdout") as fh:
            lines = [l for l in fh.read().splitlines() if l.startswith("{")]
        results[flags] = {"exit": rc, "summary": json.loads(lines[-1]) if lines else None}
    summary = {"build": build, "expect": a.expect, "results": results,
               "matches_expectation": all((r["exit"] == 0) == (a.expect == "pass") for r in results.values())}
    with open(os.path.join(out, "race-summary.json"), "x") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0 if summary["matches_expectation"] else 1


if __name__ == "__main__":
    sys.exit(main())
