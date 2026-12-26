#!/usr/bin/env python3
"""N2 outside-consumer runner. Python 3.11+ standard library only.

    python3 -I n2_consumer_run.py offline --jar JAR --jar-sha256 H --out NEW_DIR [--java-home J]
    python3 -I n2_consumer_run.py live --jar JAR --jar-sha256 H --asset TINY_MLP --asset-tree-sha256 T --out NEW_DIR

offline  compiles the consumer (sources beside this file) against the jar on the module path and runs `views`
         (no model is loaded).
live     MODEL CALLS (live under P2 only): compiles, runs `views`, then `transport` once against the tiny-mlp asset
         (CPU-only), checking the asset tree digest before and after.

Process handling, receipts and refusal rules are the reviewed N1 runner's (consumer-r1/n1_consumer_run.py,
imported unchanged; its sha256 is recorded in every summary): a new owner-only output directory, the jar
copied and verified, a minimal environment, each status and verdict checked at once, the first deviation stops.
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
N1_RUNNER = os.path.join(os.path.dirname(HERE), "consumer-r1", "n1_consumer_run.py")
MAIN = ["-m", "external.n2consumer/external.n2consumer.Main"]


def load_n1():
    spec = importlib.util.spec_from_file_location("n1_consumer_run", N1_RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    n1 = load_n1()
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("offline", "live"))
    ap.add_argument("--jar", required=True)
    ap.add_argument("--jar-sha256", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--java-home", default="/Library/Java/JavaVirtualMachines/temurin-25.jdk/Contents/Home")
    ap.add_argument("--asset")
    ap.add_argument("--asset-tree-sha256")
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()
    a.src = os.path.join(HERE, "src")
    if a.mode == "live" and not (a.asset and a.asset_tree_sha256):
        ap.error("live needs --asset and --asset-tree-sha256")
    run = n1.Run(a)
    run.java = None
    if a.mode == "live":
        asset = os.path.abspath(a.asset)
        run.asset_sha = n1.asset_tree_sha256(asset)
        if run.asset_sha != a.asset_tree_sha256:
            run.out = None
            print("asset tree sha256 %s, expected %s" % (run.asset_sha, a.asset_tree_sha256), file=sys.stderr)
            sys.exit(2)
    run.setup()
    j = run.java
    run.proc("views", [j] + n1.SCOPED + run.mp(run.lib) + MAIN + ["views"], verdict="VERDICT PASS views")
    if a.mode == "live":
        run.proc("transport", [j] + n1.SCOPED + run.mp(run.lib) + MAIN + ["transport", asset, run.lib_sha],
                 verdict="VERDICT PASS transport", timeout=a.timeout)
        if n1.asset_tree_sha256(asset) != run.asset_sha:
            run.fail("the asset changed during the run")
    run.summary(True, "all steps as expected", 0)
    print("CONSUMER RUN OK: %s" % run.out)


if __name__ == "__main__":
    main()
