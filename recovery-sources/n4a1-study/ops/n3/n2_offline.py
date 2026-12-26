#!/usr/bin/env python3
"""Offline verification and freeze for the N2 tensor transport candidate (derived from the N1 batches by
derive_from_n1.py). No model calls. Python 3.11+ stdlib only.

    python3 -I n1_offline.py <batch> --evidence DIR [options]

Batches (each reads the gate first and runs only when it is CLEAR; each command's stdout, stderr and exact exit
status are kept; the first unexpected status stops the batch with exit 1):
  red          tests-only commit in a detached worktree: offline Maven test with failures recorded, then
               bridge_selftest and lifecycle_check run directly. Expected to FAIL (pre-fix evidence).
  green        offline `mvn clean verify` (model calls disabled) on the candidate checkout; counts recorded.
  sanitizers   ThreadSanitizer and AddressSanitizer builds of the test-hook library, lifecycle_check and
               bridge_selftest from the candidate sources, then runs of each.
  clean-clone  fresh clone at the candidate head, the same offline verify, and artifact digests compared.
  payload      the pristine L1 checkout (a fresh clone at the head, nothing built in it).
  fixtures     N2 (F2/F7): a private Python 3.11 venv from the pinned local wheels (read only, no index, no cache),
               then fixtures/n2-transport/author.py into the checkout. Authors assets; loads and runs no model.
Maven always runs with the pinned environment shared with L1 (n1_p2_config.l1_env): one JDK, no ~/.mavenrc,
private Swift caches.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n2_p2_config as C  # noqa: E402

N1 = os.path.expanduser("~/DynamisNPU-N1")
REPO = N1 + "/repo"
GATE = N1 + "/tools/gate.sh"
OFFLINE = ["-o", "-B", "-Ddynamisnpu.model-calls=false"]


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class Batch:
    def __init__(self, name, evidence):
        self.name = name
        self.dir = os.path.join(os.path.abspath(evidence), name)
        os.makedirs(self.dir, mode=0o700)
        self.n = 0
        self.records = []

    def gate(self):
        r = subprocess.run([GATE, "n2-" + self.name], capture_output=True, text=True, timeout=120)
        with open(os.path.join(self.dir, "gate.json"), "a") as fh:
            fh.write(r.stdout)
        if r.returncode != 0:
            raise SystemExit("gate is not CLEAR (exit %d): %s" % (r.returncode, r.stdout.strip()[:300]))

    def run(self, label, argv, cwd=None, env=None, expect=(0,), timeout=1800):
        self.n += 1
        base = os.path.join(self.dir, "%02d-%s" % (self.n, label))
        full_env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "LANG", "TMPDIR", "SHELL") if k in os.environ}
        full_env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
        full_env.update(env or {})
        t0 = time.time()
        with open(base + ".stdout", "xb") as o, open(base + ".stderr", "xb") as e:
            try:
                p = subprocess.Popen(argv, cwd=cwd, env=full_env, stdin=subprocess.DEVNULL, stdout=o, stderr=e,
                                     start_new_session=True)
                rc = p.wait(timeout)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9)
                p.wait()
                rc = "timeout"
        rec = {"label": label, "argv": argv, "cwd": cwd, "env": env, "exit": rc, "expected": list(expect),
               "start_epoch": t0, "duration_s": round(time.time() - t0, 2)}
        with open(base + ".status.json", "x") as fh:
            json.dump(rec, fh, indent=1, sort_keys=True)
        self.records.append(rec)
        print("%s %-28s exit %s (expected %s) %.1fs" % ("ok  " if rc in expect else "STOP", label, rc, list(expect),
                                                       rec["duration_s"]), flush=True)
        if rc not in expect:
            self.finish(False)
            raise SystemExit("%s: unexpected exit %s" % (label, rc))
        return base

    def finish(self, ok):
        with open(os.path.join(self.dir, "batch.json"), "x") as fh:
            json.dump({"batch": self.name, "ok": ok, "commands": self.records}, fh, indent=1, sort_keys=True)


def keep_reports(b, checkout, required):
    """Copies surefire and native reports into the batch directory (never moves or deletes)."""
    for sub in ("surefire-reports", "native-reports", "n2-evidence"):
        src = os.path.join(checkout, "target", sub)
        if os.path.isdir(src) or (required and sub != "n2-evidence"):
            b.run("keep-" + sub, ["/bin/cp", "-Rp", src, os.path.join(b.dir, sub)])


MODEL_CALL = {"org.dynamisengine.npu.LifecycleTest": 6, "org.dynamisengine.npu.SafeFailureTest": 5,
              "org.dynamisengine.npu.TinyMlpCpuTest": 7, "org.dynamisengine.npu.RealStorageTransportTest": 2}
# Classes tagged test-hooks and model-call: the test-hooks-model-call execution, which the offline run skips.
MODEL_CALL_HOOKS = {"org.dynamisengine.npu.RealStorageObservationTest": 2}
NEURAL = "org.dynamisengine.npu.NeuralEngineTest"


def static_tests(checkout, cls):
    """@Test count and class-level tags from the source, for classes the offline run cannot execute."""
    import re
    path = os.path.join(checkout, "src", "test", "java", *cls.split(".")) + ".java"
    text = open(path, encoding="utf-8").read()
    head = text[:text.index("class " + cls.rsplit(".", 1)[1])]
    return (len(re.findall(r"@Test\b", text)), set(re.findall(r'@Tag\("([^"]+)"\)', head)),
            len(re.findall(r"@(?:ParameterizedTest|RepeatedTest|TestFactory|TestTemplate|Nested)\b", text)))


def static_identities(checkout, cls):
    """The names Surefire reports for the @Test methods of a class, from its source: the method name, followed by
    its parameter types' simple names in parentheses when it has parameters (as in the live reports, where the
    comparator test is javaRouteIsBitwiseIdenticalToTheNativeSwiftCaller(Path))."""
    import re
    path = os.path.join(checkout, "src", "test", "java", *cls.split(".")) + ".java"
    text = open(path, encoding="utf-8").read()
    names = []
    for m in re.finditer(r"@Test\b\s*(?:@\w+(?:\([^)]*\))?\s*)*(?:public\s+|protected\s+)?void\s+(\w+)\s*\(([^)]*)\)", text):
        params = [p.strip() for p in m.group(2).split(",") if p.strip()]
        types = []
        for p in params:
            words = [w for w in re.sub(r"@\w+(?:\([^)]*\))?", " ", p).split() if w != "final"]
            types.append(re.sub(r"<.*>", "", words[0]).rsplit(".", 1)[-1])
        names.append(m.group(1) + ("(%s)" % ", ".join(types) if types else ""))
    return names


def freeze(a):
    """Frozen L1 inputs from a green batch: the report inventory and the header's function list."""
    import glob
    import re
    import xml.etree.ElementTree as ET
    import n2_l1_validate as V
    b = Batch("18-freeze", a.evidence)
    green_dir = os.path.abspath(a.green)
    checkout = os.path.abspath(a.checkout)
    inv = {"format": V.INVENTORY_FORMAT, **{e: {} for e in V.EXECUTIONS}}
    for r in sorted(glob.glob(os.path.join(green_dir, "surefire-reports", "TEST-*.xml"))):
        root = ET.parse(r).getroot()
        base = os.path.basename(r)[len("TEST-"):-len(".xml")]
        execution = next((e for e in ("test-hooks-model-call", "test-hooks") if base.endswith("-" + e)), "default")
        cls = base[:-len("-" + execution)] if execution != "default" else base
        cases = root.findall("testcase")
        if any(c.find(t) is not None for c in cases for t in ("failure", "error", "skipped")):
            raise SystemExit("green report %s has a failure, error or skip" % base)
        names = [c.get("name") for c in cases]
        if len(set(names)) != len(names) or any(c.get("classname") != cls for c in cases):
            raise SystemExit("green report %s repeats an identity or names another class" % base)
        inv[execution][cls] = sorted(names)
    if not inv["default"] or not inv["test-hooks"]:
        raise SystemExit("green reports missing for an execution")
    sources = {}
    for cls, want in MODEL_CALL.items():
        n, tags, special = static_tests(checkout, cls)
        names = static_identities(checkout, cls)
        sources[cls] = {"tests": n, "tags": sorted(tags), "generated": special, "identities": names}
        if n != want or len(names) != n or len(set(names)) != n or tags != {"model-call"} or special \
                or cls in inv["default"]:
            raise SystemExit("model-call class %s: %d tests, identities %r, tags %r, generated %d" % (
                cls, n, names, tags, special))
        inv["default"][cls] = sorted(names)
    for cls, want in MODEL_CALL_HOOKS.items():
        n, tags, special = static_tests(checkout, cls)
        names = static_identities(checkout, cls)
        sources[cls] = {"tests": n, "tags": sorted(tags), "generated": special, "identities": names,
                        "execution": "test-hooks-model-call"}
        if n != want or len(names) != n or len(set(names)) != n or tags != {"test-hooks", "model-call"} or special \
                or cls in inv["test-hooks-model-call"]:
            raise SystemExit("test-hooks model-call class %s: %d tests, identities %r, tags %r, generated %d" % (
                cls, n, names, tags, special))
        inv["test-hooks-model-call"][cls] = sorted(names)
    if set(inv["default"]["org.dynamisengine.npu.TinyMlpCpuTest"]) != V.TINY_TESTS:
        raise SystemExit("TinyMlpCpuTest identities from source differ from the validator's required set")
    n, tags, special = static_tests(checkout, NEURAL)
    sources[NEURAL] = {"tests": n, "tags": sorted(tags), "generated": special, "identities": static_identities(checkout, NEURAL),
                       "excluded_from_inventory": True}
    out = os.path.join(b.dir, "l1-test-inventory.json")
    with open(out, "x") as fh:
        json.dump(inv, fh, indent=1, sort_keys=True)
    with open(os.path.join(b.dir, "l1-test-inventory-sources.json"), "x") as fh:
        json.dump(sources, fh, indent=1, sort_keys=True)
    # N2 corrections: this inventory against the reviewed round's frozen one (234 listed, 233 executed, 1 skip).
    prior_path = os.path.join(N1, "evidence-n2", "18-freeze", "l1-test-inventory.json")
    with open(prior_path, encoding="utf-8") as fh:
        prior = json.load(fh)
    lines = ["Inventory of this candidate against the reviewed round's frozen inventory (evidence-n2/18-freeze).",
             "Listed = executed identities + the intended NeuralEngineTest skip (%d test%s, excluded from the inventory)."
             % (n, "" if n == 1 else "s"), ""]
    totals = {}
    for e in V.EXECUTIONS:
        old_e, new_e = prior.get(e, {}), inv.get(e, {})
        o, w = sum(len(v) for v in old_e.values()), sum(len(v) for v in new_e.values())
        totals[e] = (o, w)
        lines.append("%-24s reviewed %4d   this %4d   difference %+d" % (e, o, w, w - o))
        for cls in sorted(set(old_e) | set(new_e)):
            a, c = set(old_e.get(cls, [])), set(new_e.get(cls, []))
            if a != c:
                lines.append("    %s: %+d (added %s; removed %s)" % (cls.rsplit(".", 1)[-1], len(c) - len(a),
                                                                      sorted(c - a) or "none", sorted(a - c) or "none"))
    o_all, w_all = sum(t[0] for t in totals.values()), sum(t[1] for t in totals.values())
    lines += ["", "executed: reviewed %d, this %d; listed: reviewed %d, this %d; intended skips: %d" % (
        o_all, w_all, o_all + n, w_all + n, n)]
    with open(os.path.join(b.dir, "inventory-vs-reviewed.txt"), "x", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    header = open(os.path.join(checkout, "native", "include", "dynamis_npu.h"), encoding="utf-8").read()
    derived = sorted(set(m[:-1] for m in re.findall(r"\bdnpu_[a-z_]+\(", header)))
    built = [l.strip() for l in open(os.path.join(checkout, "target", "native-tools", "header-functions.txt")) if l.strip()]
    if derived != built:
        raise SystemExit("header function list differs from the build's")
    with open(os.path.join(b.dir, "header-functions.txt"), "x") as fh:
        fh.write("\n".join(derived) + "\n")
    # The N2 tools are derived from the reviewed N1 tools: record each derivation diff and every tool's digest.
    for n1f, n2f in (("p2/n1_p2_driver.py", "p2-n2/n2_p2_driver.py"), ("p2/n1_p2_supervisor.py", "p2-n2/n2_p2_supervisor.py"),
                     ("p2/n1_l1_validate.py", "p2-n2/n2_l1_validate.py"), ("p2/n1_offline.py", "p2-n2/n2_offline.py")):
        b.run("derived-diff-" + os.path.basename(n2f)[:-3], ["/usr/bin/diff", "-u", "tools/" + n1f, "tools/" + n2f],
              cwd=N1, expect=(1,))
    # N2 corrections: this round's tools (p2-n2c) and consumer (consumer-n2c) against the reviewed round's copies.
    b.run("corrections-diff-tools", ["/usr/bin/diff", "-ru", "-x", "__pycache__", "tools/p2-n2", "tools/p2-n2c"],
          cwd=N1, expect=(0, 1))
    b.run("corrections-diff-consumer", ["/usr/bin/diff", "-ru", "-x", "__pycache__", "-x", "out", "consumer-n2",
                                        "consumer-n2c"], cwd=N1, expect=(0, 1))
    b.run("tool-hashes", ["/usr/bin/shasum", "-a", "256", "tools/gate.sh", "tools/p2/n1_hostprobe.py"]
          + sorted("tools/p2-n2/" + f for f in os.listdir(os.path.join(N1, "tools", "p2-n2")) if f.endswith(".py"))
          + sorted("tools/p2-n2c/" + f for f in os.listdir(os.path.join(N1, "tools", "p2-n2c")) if f.endswith(".py"))
          + sorted("tools/p2/" + f for f in os.listdir(os.path.join(N1, "tools", "p2")) if f.endswith(".py"))
          + sorted("consumer-r1/" + f for f in os.listdir(os.path.join(N1, "consumer-r1")) if f.endswith(".py"))
          + ["consumer-r1/src/module-info.java", "consumer-r1/src/external/consumer/Main.java"]
          + sorted("consumer-n2/" + f for f in os.listdir(os.path.join(N1, "consumer-n2")) if f.endswith(".py"))
          + ["consumer-n2/src/module-info.java", "consumer-n2/src/external/n2consumer/Main.java"]
          + sorted("consumer-n2c/" + f for f in os.listdir(os.path.join(N1, "consumer-n2c")) if f.endswith(".py"))
          + ["consumer-n2c/src/module-info.java", "consumer-n2c/src/external/n2consumer/Main.java"], cwd=N1)
    b.run("versions-java", [C.JDK + "/bin/java", "-version"])
    b.run("versions-mvn", [C.MVN, "-v"], env=maven_env(os.path.join(b.dir, "caches")))
    b.run("versions-swiftc", ["/usr/bin/xcrun", "swiftc", "--version"])
    b.run("versions-clang", ["/usr/bin/xcrun", "clang", "--version"])
    b.run("versions-sdk", ["/usr/bin/xcrun", "--show-sdk-version"])
    b.run("versions-sdk-path", ["/usr/bin/xcrun", "--show-sdk-path"])
    b.run("versions-os", ["/usr/bin/sw_vers"])
    b.finish(True)
    print(json.dumps({"inventory": out, **{e: {"classes": len(inv[e]), "identities": sum(len(v) for v in inv[e].values())}
                                         for e in ("default", "test-hooks")}}))


WHEELS = os.path.expanduser("~/ANE-1/run-20261223T132350-0500/private/wheels")
PY311 = "/opt/homebrew/opt/python@3.11/bin/python3.11"
FIXTURE_WHEELS = ("coreai_core-1.0.0-cp311-cp311-macosx_26_0_arm64.whl", "ml_dtypes-0.6.0-cp311-cp311-macosx_10_9_universal2.whl",
                  "numpy-2.4.6-cp311-cp311-macosx_14_0_arm64.whl", "pillow-13.0.0-cp311-cp311-macosx_11_0_arm64.whl",
                  "typing_extensions-4.16.0-py3-none-any.whl", "yuvio-1.6-py3-none-any.whl",
                  "psutil-7.2.2-cp36-abi3-macosx_11_0_arm64.whl")  # yuvio requires psutil


def fixtures(a):
    """N2 fixtures (F2/F7 real-asset follow-ups). The wheels belong to another project: only read."""
    b = Batch("12-fixtures-" + a.label, a.evidence)
    b.gate()
    venv = os.path.join(N1, "cache", "n2-venv-" + a.label)
    pip_env = {"PIP_CONFIG_FILE": "/dev/null", "PIP_NO_CACHE_DIR": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
    b.run("wheel-hashes", ["/usr/bin/shasum", "-a", "256"] + [os.path.join(WHEELS, w) for w in FIXTURE_WHEELS])
    b.run("venv", [PY311, "-m", "venv", venv])
    b.run("pip-install", [venv + "/bin/python", "-I", "-m", "pip", "install", "--no-index", "--only-binary", ":all:"]
          + [os.path.join(WHEELS, w) for w in FIXTURE_WHEELS], env=pip_env, timeout=600)
    b.run("pip-freeze", [venv + "/bin/python", "-I", "-m", "pip", "freeze"], env=pip_env)
    cwd = os.path.abspath(a.checkout)
    b.run("author", [venv + "/bin/python", "-I", "-B", "fixtures/n2-transport/author.py",
                     "fixtures/n2-transport/generated"], cwd=cwd, timeout=600)
    b.run("generated-hashes", ["/usr/bin/find", "fixtures/n2-transport/generated", "-type", "f", "-exec",
                               "/usr/bin/shasum", "-a", "256", "{}", "+"], cwd=cwd)
    b.finish(True)


def maven_env(cache_dir):
    os.makedirs(cache_dir, mode=0o700, exist_ok=True)
    return C.l1_env(cache_dir)


def git(*args, cwd=REPO):
    return subprocess.run(["/usr/bin/git", "-C", cwd] + list(args), capture_output=True, text=True, check=True).stdout.strip()


def red(a):
    b = Batch("10-red-" + a.commit[:7], a.evidence)
    b.gate()
    wt = os.path.join(N1, "cache", "red-" + a.commit[:12])
    b.run("worktree-add", ["/usr/bin/git", "-C", REPO, "worktree", "add", "--detach", wt, a.commit])
    # Pre-fix code may leave a test thread blocked; a bounded run that times out is itself red evidence.
    b.run("maven-offline-test", [C.MVN] + OFFLINE + ["-Dmaven.test.failure.ignore=true", "clean", "verify"], cwd=wt,
          env=maven_env(os.path.join(b.dir, "caches")), expect=(0, 1, "timeout"), timeout=600)
    keep_reports(b, wt, required=False)
    tools = os.path.join(wt, "target", "native-tools")
    # N2: the selftest reads the shared layout table, as the Maven build passes it.
    b.run("bridge_selftest", [os.path.join(tools, "bridge_selftest"),
                              os.path.join(wt, "src", "test", "resources", "n2", "layout-cases.tsv")],
          expect=(0, 1, "timeout"), timeout=300)
    b.run("lifecycle_check", [os.path.join(tools, "lifecycle_check"), "500"], expect=(0, 1, "timeout"), timeout=300)
    b.finish(True)


def green(a):
    b = Batch("11-green-" + a.label, a.evidence)
    b.gate()
    cwd = os.path.abspath(a.checkout)
    b.run("git-head", ["/usr/bin/git", "-C", cwd, "rev-parse", "HEAD", "HEAD^{tree}"])
    b.run("git-status", ["/usr/bin/git", "-C", cwd, "status", "--porcelain"])
    env = maven_env(os.path.join(b.dir, "caches"))
    # The working checkout may hold an older SwiftPM build in native/.build, which `mvn clean` keeps: build from a
    # fresh scratch path instead. The clean-clone batch uses the default path, exactly as L1 will.
    env["DNPU_SWIFT_SCRATCH"] = os.path.join(b.dir, "caches", "swift-scratch")
    b.run("maven-offline-verify", [C.MVN] + OFFLINE + ["clean", "verify"], cwd=cwd, env=env)
    keep_reports(b, cwd, required=True)
    b.run("jar-digests", ["/usr/bin/shasum", "-a", "256", "target/dynamis-npu-0.1.0-SNAPSHOT.jar",
                          "target/classes/native/macos-aarch64/libdynamis_npu.dylib",
                          "target/native-tools/libdynamis_npu_testhooks.dylib"], cwd=cwd)
    b.finish(True)


def sanitizers(a):
    b = Batch("15-sanitizers", a.evidence)
    b.gate()
    src = os.path.join(os.path.abspath(a.checkout), "native")
    S = "Sources/DynamisNPUBridge"
    mc = os.path.join(b.dir, "modules")
    env = {"CLANG_MODULE_CACHE_PATH": mc + "/clang"}
    for san in ("thread", "address"):
        w = os.path.join(b.dir, san)
        os.mkdir(w, 0o700)
        cflag = "-fsanitize=thread" if san == "thread" else "-fsanitize=address"
        swift = sorted(os.path.join(S, f) for f in os.listdir(os.path.join(src, S)) if f.endswith(".swift"))
        b.run("%s-testhooks-lib" % san, ["/usr/bin/xcrun", "swiftc", "-emit-library", "-Onone", "-g", "-sanitize=" + san,
                                         "-swift-version", "6", "-module-name", "DynamisNPUBridge", "-D", "DNPU_TEST_HOOKS",
                                         "-target", "arm64-apple-macosx27.0", "-module-cache-path", mc + "/swift"] + swift
              + ["-Xlinker", "-install_name", "-Xlinker", "@rpath/libdynamis_npu_testhooks.dylib",
                 "-o", os.path.join(w, "libdynamis_npu_testhooks.dylib")], cwd=src, env=env)
        b.run("%s-lifecycle_check" % san, ["/usr/bin/xcrun", "clang", "-std=c11", "-g", "-O1", cflag, "-I", "include", "-I",
                                           "tests", "tests/lifecycle_check.c", "-L", w, "-ldynamis_npu_testhooks",
                                           "-Wl,-rpath," + w, "-o", os.path.join(w, "lifecycle_check")], cwd=src, env=env)
        b.run("%s-bridge_selftest" % san, ["/usr/bin/xcrun", "swiftc", "-Onone", "-g", "-sanitize=" + san, "-swift-version", "6",
                                           "-target", "arm64-apple-macosx27.0", "-module-cache-path", mc + "/swift"]
              + [os.path.join(S, f) for f in ("Status.swift", "HandleTable.swift", "Layout.swift", "Policy.swift")]
              + ["tests/selftest/main.swift", "-o", os.path.join(w, "bridge_selftest")], cwd=src, env=env)
        b.run("%s-run-lifecycle_check" % san, [os.path.join(w, "lifecycle_check"), "500"], timeout=900,
              env={"TSAN_OPTIONS": "halt_on_error=1", "ASAN_OPTIONS": "halt_on_error=1:detect_leaks=0"})
        b.run("%s-run-bridge_selftest" % san, [os.path.join(w, "bridge_selftest"), os.path.join(
            os.path.abspath(a.checkout), "src", "test", "resources", "n2", "layout-cases.tsv")], timeout=600,
              env={"TSAN_OPTIONS": "halt_on_error=1", "ASAN_OPTIONS": "halt_on_error=1:detect_leaks=0"})
    b.finish(True)


def clean_clone(a):
    b = Batch("16-clean-clone", a.evidence)
    b.gate()
    dest = os.path.join(N1, "cache", "n2-clean-clone-" + a.head[:12])
    b.run("clone", ["/usr/bin/git", "clone", "--no-local", "--quiet", REPO, dest])
    b.run("checkout", ["/usr/bin/git", "-C", dest, "checkout", "--quiet", "--detach", a.head])
    b.run("git-head", ["/usr/bin/git", "-C", dest, "rev-parse", "HEAD", "HEAD^{tree}"])
    b.run("maven-offline-verify", [C.MVN] + OFFLINE + ["clean", "verify"], cwd=dest,
          env=maven_env(os.path.join(b.dir, "caches")))
    keep_reports(b, dest, required=True)
    b.run("jar-digests", ["/usr/bin/shasum", "-a", "256", "target/dynamis-npu-0.1.0-SNAPSHOT.jar",
                          "target/classes/native/macos-aarch64/libdynamis_npu.dylib",
                          "target/native-tools/libdynamis_npu_testhooks.dylib"], cwd=dest)
    b.finish(True)


def payload(a):
    b = Batch("17-payload-checkout", a.evidence)
    b.gate()
    dest = os.path.join(N1, "cache", "n2-l1-" + a.head[:12])
    b.run("clone", ["/usr/bin/git", "clone", "--no-local", "--quiet", REPO, dest])
    b.run("checkout", ["/usr/bin/git", "-C", dest, "checkout", "--quiet", "--detach", a.head])
    b.run("git-head", ["/usr/bin/git", "-C", dest, "rev-parse", "HEAD", "HEAD^{tree}"])
    b.run("git-status-ignored", ["/usr/bin/git", "-C", dest, "status", "--porcelain", "--ignored"])
    b.finish(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", choices=("red", "green", "sanitizers", "clean-clone", "payload", "freeze", "fixtures"))
    ap.add_argument("--green", help="freeze: the green batch directory")
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--commit")
    ap.add_argument("--checkout", default=REPO)
    ap.add_argument("--label", default="head")
    ap.add_argument("--head")
    a = ap.parse_args()
    {"red": red, "green": green, "sanitizers": sanitizers, "clean-clone": clean_clone, "payload": payload,
     "freeze": freeze, "fixtures": fixtures}[a.batch](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
