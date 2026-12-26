#!/usr/bin/env python3
"""L1 verdict for the N2 tensor transport live batch (derived from the N1 validator by derive_from_n1.py). Python 3.11+ standard library only. Reads; runs only nm.

    python3 -I n1_l1_validate.py --clone DIR --step-dir DIR --not-before EPOCH --inventory INV.json \
        --header-functions FUNCS.txt

Passes only if the Maven run that just ended in --clone is complete and fresh, even though Maven exited 0:
  - BUILD SUCCESS in the step's log, and no BUILD FAILURE;
  - every surefire report written after --not-before, and the reported test identities (class and the exact name
    Surefire reports, per execution) equal to the frozen inventory: none missing, none extra, none reported twice;
    no failed or errored identity anywhere; no skipped identity except in NeuralEngineTest, which must have executed
    nothing; LifecycleTest, TinyMlpCpuTest and SafeFailureTest executed every frozen identity;
  - TinyMlpCpuTest's numerical, placement and session-correction tests present and passed (bitwise agreement with
    the native Swift comparator, the float64 sanity bound, cpu-only restriction and permitted kinds, no fallback,
    unknown placement, and the live finding-B regression);
  - native reports fresh with zero failures: bridge_selftest, lifecycle_check, abi_check offline, and abi_check on
    the fixture with "50 load/run/release iterations" passed and the float64 bound met;
  - exactly one main jar, fresh; saved byte-for-byte into the step directory; its embedded library hashes to the
    packaged digest resource and to the built library, and exports exactly the header's functions (no test hooks).
N2 additions: three Surefire executions (default, test-hooks, test-hooks-model-call) against the frozen
identity-v2 inventory; every N1 and N2 required class executed every frozen identity in its execution;
bridge_selftest read every N2 shared layout case; every N2 evidence file was written by this run.
Prints one JSON verdict with exports {jar, jar_sha256, library_sha256} for L2. Exit 0 PASS, 1 FAIL.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET

LIB = "native/macos-aarch64/libdynamis_npu.dylib"
# The exact testcase names Surefire reports: a test method with parameters is reported with its parameter types
# (the comparator takes a JUnit @TempDir Path), as seen in the first live L1's reports.
TINY_TESTS = {"describesTypedInputsAndOutputs", "javaRouteMatchesTheFloat64ReferenceWithinSanityBound",
              "javaRouteIsBitwiseIdenticalToTheNativeSwiftCaller(Path)", "reportsLayoutCopiesAndOwnership",
              "placementSeparatesRequestFromObservation", "secondLoadReusesTheCachedSpecialization",
              # N1 session corrections, finding B, live regression.
              "anIncompleteRequestIsRejectedWithoutSubmittingAndTheSessionRecovers"}
INVENTORY_FORMAT = "identity-v2"
REQUIRED = ("org.dynamisengine.npu.LifecycleTest", "org.dynamisengine.npu.TinyMlpCpuTest",
            "org.dynamisengine.npu.SafeFailureTest")
P = "org.dynamisengine.npu."
EXECUTIONS = ("default", "test-hooks", "test-hooks-model-call")
REQUIRED_BY_EXECUTION = {
    "default": REQUIRED + tuple(P + c for c in ("RealStorageTransportTest", "TensorViewTest",
                                                "LayoutRuleConsistencyTest",
                                                # N2 corrections: the JDK's shared-arena close, without the library.
                                                "ArenaCloseProbeTest")),
    "test-hooks": tuple(P + c for c in ("TransportProofTest", "RefusalMatrixTest", "BindingConsistencyTest",
                                        "LowLevelRebindTest", "LedgerLifetimeTest", "SessionOwnershipTest",
                                        "ConcurrentLifecycleTest", "SessionRunIntegrityTest",
                                        "TransferLimitTest",
                                        # N2 corrections: findings A and B, their reproductions and regressions.
                                        "FindingReproductionTest", "BindingIdentityTest", "InterruptedCopyTest")),
    "test-hooks-model-call": (P + "RealStorageObservationTest",),
}
N2_EVIDENCE = ("n2-1-transfer-limit.tsv",
               "n2-2-bindings.tsv", "n2-2-fault-controls.tsv", "n2-2-input-proof.tsv", "n2-2-output-proof.tsv",
               "n2-2-real-model-transport.tsv", "n2-2-real-storage-observation.tsv", "n2-2-round-trip.tsv",
               "n2-3-refusal-matrix.tsv", "n2-4-ledger-lifetimes.tsv", "n2-4-real-model-report.json",
               "n2-carryover1-binding-consistency.tsv", "n2-carryover2-rebind.tsv",
               "n2c-reproductions.tsv", "n2c-binding-identity.tsv", "n2c-interrupted-copies.tsv",
               "n2c-jdk-arena-close-probe.tsv")
# N2 corrections: lines the native self-test must pass (strict name decoding, no shortened declared names).
SELFTEST_NAME_CHECKS = ("ok - an invalid UTF-8 byte is INVALID_ARGUMENT, not U+FFFD",
                        "ok - an encoded surrogate (CESU) is INVALID_ARGUMENT",
                        "ok - a declared name containing U+0000 is UNSUPPORTED, never truncated")
# N2 corrections, finding B: the copy seam ships empty; test classes never enter the jar.
SEAM = "org/dynamisengine/npu/CopySeam.class"
TEST_ONLY_CLASSES = ("TestHooks", "FindingReproductionTest", "BindingIdentityTest", "InterruptedCopyTest",
                     "TransportFixtures", "Fixture", "StepGate")


def method_code(data, method, descriptor):
    """The bytecode of one method of a class file, or None (a minimal reader: constant pool, fields, methods)."""
    import struct
    pos = 10
    (count,) = struct.unpack_from(">H", data, 8)
    utf8 = {}
    i = 1
    sizes = {3: 4, 4: 4, 5: 8, 6: 8, 7: 2, 8: 2, 9: 4, 10: 4, 11: 4, 12: 4, 15: 3, 16: 2, 17: 4, 18: 4, 19: 2, 20: 2}
    while i < count:
        tag = data[pos]
        pos += 1
        if tag == 1:
            (n,) = struct.unpack_from(">H", data, pos)
            utf8[i] = data[pos + 2:pos + 2 + n].decode("utf-8", "replace")
            pos += 2 + n
        else:
            pos += sizes[tag]
        i += 2 if tag in (5, 6) else 1
    pos += 6
    (ni,) = struct.unpack_from(">H", data, pos)
    pos += 2 + 2 * ni

    def members(pos):
        (n,) = struct.unpack_from(">H", data, pos)
        pos += 2
        out = []
        for _ in range(n):
            _, name, desc, na = struct.unpack_from(">HHHH", data, pos)
            pos += 8
            attrs = {}
            for _ in range(na):
                an, ln = struct.unpack_from(">HI", data, pos)
                attrs[utf8.get(an)] = data[pos + 6:pos + 6 + ln]
                pos += 6 + ln
            out.append((utf8.get(name), utf8.get(desc), attrs))
        return pos, out
    pos, _ = members(pos)
    pos, methods = members(pos)
    for name, desc, attrs in methods:
        if name == method and desc == descriptor and "Code" in attrs:
            code = attrs["Code"]
            (length,) = struct.unpack_from(">I", code, 4)
            return code[8:8 + length]
    return None
SHARED_LAYOUT_CASES = 34
NEURAL = "org.dynamisengine.npu.NeuralEngineTest"


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for n in ("clone", "step-dir", "inventory", "header-functions"):
        ap.add_argument("--" + n, required=True)
    ap.add_argument("--not-before", type=float, required=True)
    a = ap.parse_args()
    fails, facts = [], {}

    def need(cond, msg):
        if not cond:
            fails.append(msg)
        return cond

    target = os.path.join(a.clone, "target")
    log = open(os.path.join(a.step_dir, "output.stdout"), errors="replace").read()
    need("[INFO] BUILD SUCCESS" in log and "BUILD FAILURE" not in log, "Maven log lacks BUILD SUCCESS or reports failure")
    need("skipping execute as per configuration" not in log, "an exec step was skipped by configuration")
    st = os.stat(target) if os.path.isdir(target) else None
    need(st is not None and getattr(st, "st_birthtime", st.st_mtime) >= a.not_before,
         "target/ was not created by this run (stale outputs)")

    # Surefire reports against the frozen inventory of test identities.
    inv = json.load(open(a.inventory))
    if not need(isinstance(inv, dict) and inv.get("format") == INVENTORY_FORMAT,
                "inventory format %r is not %s" % (inv.get("format") if isinstance(inv, dict) else None, INVENTORY_FORMAT)):
        print(json.dumps({"verdict": "FAIL", "failures": fails, "facts": facts, "exports": {}}, sort_keys=True))
        return 1
    reports = sorted(glob.glob(os.path.join(target, "surefire-reports", "TEST-*.xml")))
    seen = {e: {} for e in EXECUTIONS}
    skipped_cases, failed_cases, executed = [], [], {}
    for r in reports:
        need(os.stat(r).st_mtime >= a.not_before, "stale report %s" % os.path.basename(r))
        try:
            root = ET.parse(r).getroot()
        except ET.ParseError as e:
            fails.append("unparsable report %s: %s" % (os.path.basename(r), e))
            continue
        base = os.path.basename(r)[len("TEST-"):-len(".xml")]
        # The longest suffix first: "-test-hooks-model-call" also ends a name that ends in neither other one.
        execution = next((e for e in ("test-hooks-model-call", "test-hooks") if base.endswith("-" + e)), "default")
        cls = base[:-len("-" + execution)] if execution != "default" else base
        cases = root.findall("testcase")
        names = [c.get("name") for c in cases]
        for c in cases:
            if c.get("classname") not in (None, cls):
                fails.append("%s (%s): testcase %s reports class %s" % (cls, execution, c.get("name"), c.get("classname")))
            if c.find("failure") is not None or c.find("error") is not None:
                failed_cases.append((execution, cls, c.get("name")))
            if c.find("skipped") is not None:
                skipped_cases.append((execution, cls, c.get("name")))
        need(int(root.get("failures", "0")) == 0 and int(root.get("errors", "0")) == 0,
             "%s (%s): the report counts failures or errors" % (cls, execution))
        need(int(root.get("tests", "-1")) == len(cases), "%s (%s): test count disagrees with testcases" % (cls, execution))
        duplicated = sorted({n for n in names if names.count(n) > 1})
        need(not duplicated, "%s (%s): identities reported more than once: %r" % (cls, execution, duplicated))
        seen[execution][cls] = names
        executed[(execution, cls)] = [c.get("name") for c in cases if c.find("skipped") is None
                                      and c.find("failure") is None and c.find("error") is None]
    # NeuralEngineTest is disabled by its condition; JUnit may report it with skipped cases or not at all. Either way
    # it must execute nothing, so it is compared separately from the frozen inventory.
    facts["neural_engine_report"] = {"present": NEURAL in seen["default"], "cases": seen["default"].get(NEURAL)}
    for execution in EXECUTIONS:
        got = {(cls, n) for cls, names in seen[execution].items() if not (execution == "default" and cls == NEURAL)
               for n in names}
        want = {(cls, n) for cls, names in inv[execution].items() for n in names}
        need(got == want, "%s execution: identities missing %r, not in the frozen inventory %r" % (
            execution, sorted(want - got), sorted(got - want)))
    need(not failed_cases, "failed or errored identities: %r" % failed_cases)
    unexplained = [s for s in skipped_cases if not (s[0] == "default" and s[1] == NEURAL)]
    need(not unexplained, "unexplained skips: %r" % unexplained)
    need(not executed.get(("default", NEURAL)), "NeuralEngineTest executed %r" % executed.get(("default", NEURAL)))
    for execution, classes in REQUIRED_BY_EXECUTION.items():
        for cls in classes:
            ran = executed.get((execution, cls), [])
            frozen = inv[execution].get(cls) or []
            need(len(frozen) > 0 and sorted(ran) == sorted(frozen),
                 "%s (%s) executed %r of the frozen %r" % (cls, execution, sorted(ran), sorted(frozen)))
    tiny = set(executed.get(("default", "org.dynamisengine.npu.TinyMlpCpuTest"), []))
    need(tiny == TINY_TESTS, "TinyMlpCpuTest numerical/placement/regression tests: missing %r, unexpected %r" % (
        sorted(TINY_TESTS - tiny), sorted(tiny - TINY_TESTS)))
    facts["surefire"] = {e: {"classes": len(seen[e]), "listed": sum(len(v) for v in seen[e].values()),
                             "executed": sum(len(v) for (x, _), v in executed.items() if x == e)} for e in seen}
    facts["skipped"] = [list(s) for s in skipped_cases]
    facts["required_executed"] = {"%s (%s)" % (c, e): len(executed.get((e, c), []))
                                  for e, cs in REQUIRED_BY_EXECUTION.items() for c in cs}

    # Native reports.
    nr = os.path.join(target, "native-reports")
    def report(name):
        p = os.path.join(nr, name)
        if not need(os.path.isfile(p), "native report %s missing" % name):
            return ""
        need(os.stat(p).st_mtime >= a.not_before, "native report %s stale" % name)
        t = open(p, errors="replace").read()
        need(not [l for l in t.splitlines() if l.startswith(("FAIL", "not ok"))], "native report %s has failure lines" % name)
        return t
    t = report("bridge_selftest.txt")
    m = re.search(r"^# bridge_selftest: (\d+) passed, (\d+) failed$", t, re.M)
    need(m and int(m.group(1)) > 0 and m.group(2) == "0", "bridge_selftest summary")
    m = re.search(r"^ok - N2 shared layout cases: (\d+) rows read$", t, re.M)
    need(m and int(m.group(1)) == SHARED_LAYOUT_CASES, "bridge_selftest did not read the %d N2 shared layout cases"
         % SHARED_LAYOUT_CASES)
    for line in SELFTEST_NAME_CHECKS:
        need(re.search("^" + re.escape(line) + "$", t, re.M), "bridge_selftest lacks %r" % line)
    t = report("lifecycle_check.txt")
    m = re.search(r"^# (\d+) passed, (\d+) failed$", t, re.M)
    need(m and int(m.group(1)) > 0 and m.group(2) == "0", "lifecycle_check summary")
    t = report("abi_check-offline.txt")
    need("# abi_check: offline (no model is loaded)" in t and re.search(r"^# abi_check: \d+ passed, 0 failed$", t, re.M),
         "abi_check offline summary")
    t = report("abi_check-fixture.txt")
    need("# abi_check: offline section, then fixture (model calls)" in t, "abi_check fixture section header")
    need(re.search(r"^# abi_check: \d+ passed, 0 failed$", t, re.M), "abi_check fixture summary")
    need("ok - 50 load/run/release iterations" in t, "abi_check fixture: 50 load/run/release iterations not passed")
    m = re.search(r"^ok - y vs float64 reference: max abs (\S+)$", t, re.M)
    need(m and float(m.group(1)) < 1e-4, "abi_check fixture float64 bound")
    facts["abi_check_fixture_max_abs"] = float(m.group(1)) if m else None
    facts["native_summaries"] = {n: (re.findall(r"^#.*(?:passed|failed).*$", report(n), re.M) or [None])[-1]
                                 for n in ("bridge_selftest.txt", "lifecycle_check.txt", "abi_check-offline.txt", "abi_check-fixture.txt")}

    # N2 evidence written by this run's tests.
    ev = os.path.join(target, "n2-evidence")
    for f in N2_EVIDENCE:
        p = os.path.join(ev, f)
        if need(os.path.isfile(p), "N2 evidence %s missing" % f):
            need(os.stat(p).st_mtime >= a.not_before and os.path.getsize(p) > 0, "N2 evidence %s stale or empty" % f)
    facts["n2_evidence"] = sorted(os.listdir(ev)) if os.path.isdir(ev) else None
    # Proofs the tests recorded as UNVERIFIED (an observer that could not run) are reported, never hidden.
    unverified = []
    for f in N2_EVIDENCE:
        p = os.path.join(ev, f)
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as fh:
                unverified += ["%s: %s" % (f, l.rstrip("\n")) for l in fh if "\tUNVERIFIED\t" in l]
    facts["n2_unverified"] = unverified

    # The jar, saved exactly, and its embedded library.
    jars = [j for j in glob.glob(os.path.join(target, "*.jar"))
            if not re.search(r"-(sources|javadoc|tests)\.jar$", j)]
    exports = {}
    if need(len(jars) == 1, "expected one main jar, found %r" % [os.path.basename(j) for j in jars]):
        jar = jars[0]
        need(os.stat(jar).st_mtime >= a.not_before, "jar is stale")
        saved_dir = os.path.join(a.step_dir, "L1-jar")
        os.mkdir(saved_dir, 0o700)
        saved = os.path.join(saved_dir, os.path.basename(jar))
        shutil.copyfile(jar, saved)
        js = sha(jar)
        need(sha(saved) == js, "saved jar differs from the built jar")
        with zipfile.ZipFile(saved) as z:
            names = z.namelist()
            lib = z.read(LIB) if LIB in names else None
            dig = z.read(LIB + ".sha256").decode().split()[0] if LIB + ".sha256" in names else None
        need(lib is not None and dig is not None, "jar lacks the library or its digest resource")
        # The copy seam is the library's empty one: its afterElement is a lone `return`, byte-identical to the
        # main compilation, and differs from the test version the tests ran with.
        seam = z_seam = None
        with zipfile.ZipFile(saved) as z:
            z_seam = z.read(SEAM) if SEAM in names else None
        if need(z_seam is not None, "jar lacks CopySeam.class"):
            code = method_code(z_seam, "afterElement", "(ZJ)V")
            need(code == b"\xb1", "jar CopySeam.afterElement is not empty: %r" % (code.hex() if code else code))
            main_seam = os.path.join(target, "classes", SEAM)
            test_seam = os.path.join(target, "test-classes", SEAM)
            need(os.path.isfile(main_seam) and open(main_seam, "rb").read() == z_seam,
                 "jar CopySeam.class differs from the main compilation")
            need(os.path.isfile(test_seam) and open(test_seam, "rb").read() != z_seam,
                 "the tests did not run with the test version of CopySeam")
            seam = {"jar_after_element_bytecode": code.hex() if code else None}
        leaked = [n for n in names for c in TEST_ONLY_CLASSES
                  if re.search(r"(^|/)%s(\$[^/]*)?\.class$" % re.escape(c), n)]
        need(not leaked, "jar contains test classes: %r" % leaked)
        facts["copy_seam"] = seam
        if lib is not None:
            lib_path = os.path.join(saved_dir, "libdynamis_npu.dylib")
            with open(lib_path, "xb") as fh:
                fh.write(lib)
            ls = hashlib.sha256(lib).hexdigest()
            need(ls == dig, "embedded library %s does not match the packaged digest %s" % (ls, dig))
            built = os.path.join(target, "classes", LIB)
            need(os.path.isfile(built) and sha(built) == ls, "embedded library differs from the built library")
            nm = subprocess.run(["/usr/bin/nm", "-gU", lib_path], capture_output=True, text=True, timeout=60)
            syms = sorted(l.split()[-1][1:] for l in nm.stdout.splitlines() if l.split() and l.split()[-1].startswith("_dnpu_"))
            want = sorted(l.strip() for l in open(a.header_functions) if l.strip())
            need(nm.returncode == 0 and syms == want, "library exports differ from the header: %r" % sorted(set(syms) ^ set(want)))
            need(not [s for s in syms if s.startswith("dnpu_test_")], "library exports test controls")
            facts["exports"] = len(syms)
            exports = {"jar": saved, "jar_sha256": js, "library_sha256": ls}
            facts["jar"] = {"name": os.path.basename(jar), "sha256": js, "library_sha256": ls, "digest_resource": dig}
    out = {"verdict": "FAIL" if fails else "PASS", "failures": fails, "facts": facts,
           "exports": exports if not fails else {}}
    print(json.dumps(out, sort_keys=True))
    return 1 if fails else 0


def guarded_main():
    """Any internal error is a FAIL verdict, never a traceback without one."""
    try:
        return main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"verdict": "FAIL", "failures": ["validator error: %s: %s" % (type(e).__name__, e)],
                          "facts": {}, "exports": {}}, sort_keys=True))
        return 1


if __name__ == "__main__":
    sys.exit(guarded_main())
