#!/usr/bin/env python3
"""Self-test of the L1 validator (n1_l1_validate.py) before the single live batch. No model calls.

    python3 -I n1_l1_validate_selftest.py --green-target DIR --inventory INV.json --header-functions FUNCS.txt --out NEW_DIR
        [--real-l1-target DIR --real-l1-log FILE]

Builds synthetic L1 outputs from an offline green run's target/ (real jar, real offline reports), adds fabricated
model-call reports and a fabricated fixture abi_check report with the exact lines a passing L1 prints, and asserts that
the validator passes that, and fails each defect it must catch. Every case uses its own new directory.

With --real-l1-target (the target/ of a real live L1, kept outside its checkout) and --real-l1-log (that run's Maven
log), the real-* cases use those real reports, jar and library unchanged as the control, and mutate them for the
negatives. The synthetic names below are the names Surefire really reports (a parameterized method carries its
parameter types), which the first self-test had wrong.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
VALIDATE = os.path.join(HERE, "n1_l1_validate.py")
PKG = "org.dynamisengine.npu."
TINY = ["describesTypedInputsAndOutputs", "javaRouteMatchesTheFloat64ReferenceWithinSanityBound",
        "javaRouteIsBitwiseIdenticalToTheNativeSwiftCaller(Path)", "reportsLayoutCopiesAndOwnership",
        "placementSeparatesRequestFromObservation", "secondLoadReusesTheCachedSpecialization"]
FIXTURE = ("# abi_check: offline section, then fixture (model calls)\nok - offline part\nok - y vs float64 reference: "
           "max abs 2.38419e-07\nok - 50 load/run/release iterations\n# abi_check: 40 passed, 0 failed\n")
LOG = "[INFO] Scanning for projects...\n[INFO] BUILD SUCCESS\n"
NEURAL_TEST = "preferNeuralEngineAgreesWithTheNativeCaller(Path)"


def report(cls, names, skipped=(), failed=(), suffix=""):
    cases = []
    for n in names:
        inner = "<skipped/>" if n in skipped else ("<failure message='x'/>" if n in failed else "")
        cases.append("<testcase name='%s' classname='%s' time='0.01'>%s</testcase>" % (n, cls, inner))
    return ("<?xml version='1.0' encoding='UTF-8'?><testsuite name='%s%s' tests='%d' failures='%d' errors='0' "
            "skipped='%d'>%s</testsuite>" % (cls, suffix, len(names), len(failed), len(skipped), "".join(cases)))


def make_real(case_dir, real_target, real_log, mutate):
    """A real live L1's outputs, copied unchanged (fresh mtimes) into a new clone/target and step directory."""
    clone = os.path.join(case_dir, "clone")
    step = os.path.join(case_dir, "step")
    os.makedirs(step)
    not_before = time.time() - 1
    t = os.path.join(clone, "target")
    os.makedirs(t)
    for sub in ("surefire-reports", "native-reports"):
        shutil.copytree(os.path.join(real_target, sub), os.path.join(t, sub), copy_function=shutil.copy)
    lib_rel = os.path.join("classes", "native", "macos-aarch64")
    os.makedirs(os.path.join(t, lib_rel))
    shutil.copy(os.path.join(real_target, lib_rel, "libdynamis_npu.dylib"), os.path.join(t, lib_rel))
    for j in os.listdir(real_target):
        if j.endswith(".jar"):
            shutil.copy(os.path.join(real_target, j), t)
    shutil.copy(real_log, os.path.join(step, "output.stdout"))
    mutate(t, step)
    return clone, step, not_before


def make(case_dir, green_target, mutate):
    clone = os.path.join(case_dir, "clone")
    step = os.path.join(case_dir, "step")
    os.makedirs(step)
    not_before = time.time() - 1
    t = os.path.join(clone, "target")
    os.makedirs(t)
    for sub in ("surefire-reports", "native-reports"):
        shutil.copytree(os.path.join(green_target, sub), os.path.join(t, sub), copy_function=shutil.copy)
    lib_rel = os.path.join("classes", "native", "macos-aarch64")
    os.makedirs(os.path.join(t, lib_rel))
    shutil.copy(os.path.join(green_target, lib_rel, "libdynamis_npu.dylib"), os.path.join(t, lib_rel))
    jars = [j for j in os.listdir(green_target) if j.endswith(".jar")]
    for j in jars:
        shutil.copy(os.path.join(green_target, j), t)
    sr = os.path.join(t, "surefire-reports")
    files = {
        "TEST-%sLifecycleTest.xml" % PKG: report(PKG + "LifecycleTest", ["l%d" % i for i in range(6)]),
        "TEST-%sSafeFailureTest.xml" % PKG: report(PKG + "SafeFailureTest", ["s%d" % i for i in range(5)]),
        "TEST-%sTinyMlpCpuTest.xml" % PKG: report(PKG + "TinyMlpCpuTest", TINY),
        "TEST-%sNeuralEngineTest.xml" % PKG: report(PKG + "NeuralEngineTest", [NEURAL_TEST], skipped=(NEURAL_TEST,)),
    }
    for name, text in files.items():
        with open(os.path.join(sr, name), "w") as fh:
            fh.write(text)
    with open(os.path.join(t, "native-reports", "abi_check-fixture.txt"), "w") as fh:
        fh.write(FIXTURE)
    with open(os.path.join(step, "output.stdout"), "w") as fh:
        fh.write(LOG)
    mutate(t, step)
    return clone, step, not_before


def run(a, name, mutate, expect_pass):
    d = os.path.join(a.out, name)
    if name.startswith("real-"):
        clone, step, not_before = make_real(d, os.path.abspath(a.real_l1_target), os.path.abspath(a.real_l1_log), mutate)
    else:
        clone, step, not_before = make(d, os.path.abspath(a.green_target), mutate)
    p = subprocess.run([sys.executable, "-I", VALIDATE, "--clone", clone, "--step-dir", step, "--not-before",
                        str(not_before), "--inventory", a.inventory, "--header-functions", a.header_functions],
                       capture_output=True, text=True, timeout=300)
    with open(os.path.join(d, "validate.stdout"), "x") as fh:
        fh.write(p.stdout)
    with open(os.path.join(d, "validate.stderr"), "x") as fh:
        fh.write(p.stderr)
    try:
        v = json.loads(p.stdout)
    except ValueError:
        v = {}
    passed = p.returncode == 0 and v.get("verdict") == "PASS"
    failed = p.returncode == 1 and v.get("verdict") == "FAIL"
    ok = passed if expect_pass else failed
    why = "; ".join(v.get("failures", []))[:200]
    print("%s %-28s rc %s verdict %s %s" % ("ok  " if ok else "BAD ", name, p.returncode, v.get("verdict"),
                                           "" if expect_pass else "(" + why + ")"), flush=True)
    return {"case": name, "expect_pass": expect_pass, "rc": p.returncode, "verdict": v.get("verdict"),
            "failures": v.get("failures"), "ok": ok}


def nothing(t, step):
    pass


def age(path):
    os.utime(path, (time.time() - 3600, time.time() - 3600))


def main():
    ap = argparse.ArgumentParser()
    for n in ("green-target", "inventory", "header-functions", "out"):
        ap.add_argument("--" + n, required=True)
    ap.add_argument("--real-l1-target")
    ap.add_argument("--real-l1-log")
    a = ap.parse_args()
    if bool(a.real_l1_target) != bool(a.real_l1_log):
        ap.error("--real-l1-target and --real-l1-log go together")
    a.inventory, a.header_functions = os.path.abspath(a.inventory), os.path.abspath(a.header_functions)
    os.mkdir(a.out, 0o700)
    sr = lambda t, c: os.path.join(t, "surefire-reports", "TEST-%s%s.xml" % (PKG, c))  # noqa: E731
    nr = lambda t, n: os.path.join(t, "native-reports", n)  # noqa: E731

    def rewrite(path, old, new):
        s = open(path).read()
        assert old in s, (path, old)
        with open(path, "w") as fh:
            fh.write(s.replace(old, new, 1))

    def tamper_digest(t, step):
        j = [x for x in os.listdir(t) if x.endswith(".jar")][0]
        src, dst = os.path.join(t, j), os.path.join(t, j + ".tmp")
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.endswith("libdynamis_npu.dylib.sha256"):
                    data = b"0" * 64 + b"\n"
                zout.writestr(item, data)
        os.replace(dst, src)

    cases = [
        ("pass-control", nothing, True),
        ("tiny-missing", lambda t, s: os.unlink(sr(t, "TinyMlpCpuTest")), False),
        ("tiny-skipped-comparator", lambda t, s: open(sr(t, "TinyMlpCpuTest"), "w").write(
            report(PKG + "TinyMlpCpuTest", TINY, skipped=("javaRouteIsBitwiseIdenticalToTheNativeSwiftCaller(Path)",))),
         False),
        ("tiny-comparator-renamed", lambda t, s: open(sr(t, "TinyMlpCpuTest"), "w").write(
            report(PKG + "TinyMlpCpuTest", [n if not n.startswith("javaRouteIsBitwise") else "somethingElse" for n in TINY])),
         False),
        ("lifecycle-failure", lambda t, s: open(sr(t, "LifecycleTest"), "w").write(
            report(PKG + "LifecycleTest", ["l%d" % i for i in range(6)], failed=("l3",))), False),
        ("safe-failure-short", lambda t, s: open(sr(t, "SafeFailureTest"), "w").write(
            report(PKG + "SafeFailureTest", ["s%d" % i for i in range(4)])), False),
        ("neural-executed", lambda t, s: open(sr(t, "NeuralEngineTest"), "w").write(
            report(PKG + "NeuralEngineTest", [NEURAL_TEST])), False),
        ("neural-absent", lambda t, s: os.unlink(sr(t, "NeuralEngineTest")), True),
        ("stale-report", lambda t, s: age(sr(t, "LifecycleTest")), False),
        ("stale-native-report", lambda t, s: age(nr(t, "lifecycle_check.txt")), False),
        ("fixture-no-50-cycles", lambda t, s: rewrite(nr(t, "abi_check-fixture.txt"),
                                                      "ok - 50 load/run/release iterations\n", ""), False),
        ("fixture-bound-exceeded", lambda t, s: rewrite(nr(t, "abi_check-fixture.txt"), "2.38419e-07", "0.5"), False),
        ("fixture-missing", lambda t, s: os.unlink(nr(t, "abi_check-fixture.txt")), False),
        ("lifecycle-not-ok-line", lambda t, s: open(nr(t, "lifecycle_check.txt"), "a").write("not ok 999 - x\n"), False),
        ("log-skipped-exec", lambda t, s: open(os.path.join(s, "output.stdout"), "a").write(
            "[INFO] skipping execute as per configuration\n"), False),
        ("log-no-success", lambda t, s: open(os.path.join(s, "output.stdout"), "w").write("[INFO] BUILD FAILURE\n"), False),
        ("extra-jar", lambda t, s: shutil.copy(os.path.join(t, [x for x in os.listdir(t) if x.endswith(".jar")][0]),
                                               os.path.join(t, "other.jar")), False),
        ("tampered-digest", tamper_digest, False),
        ("stale-jar", lambda t, s: age(os.path.join(t, [x for x in os.listdir(t) if x.endswith(".jar")][0])), False),
        ("extra-test-class", lambda t, s: open(sr(t, "SurpriseTest"), "w").write(report(PKG + "SurpriseTest", ["x"])), False),
        ("hooks-reports-missing", lambda t, s: [os.unlink(os.path.join(t, "surefire-reports", f))
                                               for f in os.listdir(os.path.join(t, "surefire-reports"))
                                               if f.endswith("-test-hooks.xml")][:1], False),
    ]
    if a.real_l1_target:
        tiny_cmp = "javaRouteIsBitwiseIdenticalToTheNativeSwiftCaller(Path)"

        import xml.etree.ElementTree as ET

        def edit(path, fn):
            tree = ET.parse(path)
            fn(tree.getroot())
            tree.write(path, encoding="UTF-8", xml_declaration=True)

        def real_tiny_skip(t, s):
            def fn(root):
                c = [c for c in root.findall("testcase") if c.get("name") == tiny_cmp][0]
                ET.SubElement(c, "skipped")
                root.set("skipped", str(int(root.get("skipped", "0")) + 1))
            edit(sr(t, "TinyMlpCpuTest"), fn)

        def real_tiny_drop(t, s):
            def fn(root):
                c = [c for c in root.findall("testcase") if c.get("name") == tiny_cmp][0]
                root.remove(c)
                root.set("tests", str(int(root.get("tests")) - 1))
            edit(sr(t, "TinyMlpCpuTest"), fn)

        def real_neural_run(t, s):
            def fn(root):
                n = 0
                for c in root.findall("testcase"):
                    for k in c.findall("skipped"):
                        c.remove(k)
                        n += 1
                assert n == 1
                root.set("skipped", "0")
            edit(sr(t, "NeuralEngineTest"), fn)

        cases += [
            ("real-l1-control", nothing, True),
            ("real-tiny-comparator-skipped", real_tiny_skip, False),
            ("real-tiny-comparator-dropped", real_tiny_drop, False),
            ("real-neural-executed", real_neural_run, False),
            ("real-fixture-no-50-cycles", lambda t, s: rewrite(nr(t, "abi_check-fixture.txt"),
                                                               "ok - 50 load/run/release iterations\n", ""), False),
            ("real-log-skipped-exec", lambda t, s: open(os.path.join(s, "output.stdout"), "a").write(
                "[INFO] skipping execute as per configuration\n"), False),
        ]
    results = [run(a, n, m, e) for n, m, e in cases]
    with open(os.path.join(a.out, "selftest.json"), "x") as fh:
        json.dump(results, fh, indent=1)
    bad = [r["case"] for r in results if not r["ok"]]
    print("validator self-test: %d cases, %d as expected%s" % (len(results), len(results) - len(bad),
                                                             "" if not bad else "; UNEXPECTED: %s" % bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
