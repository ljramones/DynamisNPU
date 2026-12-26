#!/usr/bin/env python3
"""Corrected external-consumer runner (N1 review finding R1). Python 3.11+ standard library only.

    python3 -I n1_consumer_run.py offline --jar JAR --jar-sha256 H --out NEW_DIR [--java-home J] [--src DIR]
    python3 -I n1_consumer_run.py live-l2 --jar JAR --jar-sha256 H --asset ASSET --out NEW_DIR [--repeats 3] ...

offline  compiles the consumer and runs the non-model scenarios (discovery, refusals and the expected negative
         discovery cases: tampered library, missing digest, Linux, macOS 26, native access granted to the consumer
         only). No model is loaded.
live-l2  MODEL CALLS (live L2 under P2 only): compiles the consumer, runs discover once, then `inspect` in
         --repeats fresh JVMs (CPU-only load, listing, release ordering and release; no inference). The asset
         must be an .aimodel package directory; its tree digest is recorded and, with --asset-tree-sha256,
         must equal the frozen value before the first JVM and after every inspect.

Rules: the output directory must not exist; it is created owner-only and nothing is ever deleted. The jar is
copied into it and must hash to --jar-sha256 (the L1 jar), else nothing runs. The library digest every JVM must
report is taken from that jar's own member. Every compile, setup and JVM status is checked as soon as it ends; each
process's stdout, stderr and exact exit code are kept. The first unexpected outcome stops the run with a nonzero
exit. Each JVM gets a minimal environment (no JAVA_TOOL_OPTIONS, _JAVA_OPTIONS, JDK_JAVA_OPTIONS or library
override). Exit: 0 every step as expected; 1 a step deviated; 2 usage or setup refused before any JVM ran.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

LIB = "native/macos-aarch64/libdynamis_npu.dylib"
HERE = os.path.dirname(os.path.abspath(__file__))
SCOPED = ["--enable-native-access=org.dynamisengine.npu", "--illegal-native-access=deny"]
MAIN = ["-m", "external.consumer/external.consumer.Main"]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    with open(p, "rb") as fh:
        return sha256_bytes(fh.read())


def asset_tree_sha256(root):
    """Digest of an .aimodel package directory: sorted relative paths with each regular file's sha256. Links and
    special files are refused, so the digest names exactly the bytes Core AI can read."""
    lines = []
    for dp, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        for name in sorted(dirs + files):
            full = os.path.join(dp, name)
            if os.path.islink(full):
                raise ValueError("link in asset: %s" % os.path.relpath(full, root))
        for f in sorted(files):
            full = os.path.join(dp, f)
            if not os.path.isfile(full):
                raise ValueError("special file in asset: %s" % os.path.relpath(full, root))
            lines.append("%s\0%s\n" % (os.path.relpath(full, root), sha256_file(full)))
    if not lines:
        raise ValueError("empty asset")
    return sha256_bytes("".join(lines).encode())


class Run:
    def __init__(self, a):
        self.a = a
        self.out = os.path.abspath(a.out)
        self.t0 = time.time()
        self.steps = []
        self.seq = 0

    def fail(self, msg, code=1):
        self.summary(False, msg, code)
        print("CONSUMER RUN FAILED: " + msg, file=sys.stderr)
        sys.exit(code)

    def record(self, rec):
        self.seq += 1
        rec["seq"] = self.seq
        with open(os.path.join(self.out, "process-%02d-%s.json" % (self.seq, rec["name"])), "x") as fh:
            json.dump(rec, fh, indent=1, sort_keys=True)
        self.steps.append(rec)

    def summary(self, ok, msg, code):
        path = os.path.join(self.out, "summary.json")
        if os.path.isdir(self.out) and not os.path.exists(path):
            with open(path, "x") as fh:
                json.dump({"mode": self.a.mode, "ok": ok, "message": msg, "exit": code, "started_epoch": self.t0,
                           "finished_epoch": time.time(), "jar_sha256": self.a.jar_sha256,
                           "library_sha256": getattr(self, "lib_sha", None), "java": self.java,
                           "runner_sha256": sha256_file(os.path.abspath(__file__)),
                           "processes": [{"seq": s["seq"], "name": s["name"], "pid": s.get("pid"), "rc": s.get("rc"),
                                          "expected_rc": s.get("expected_rc"), "ok": s.get("ok")} for s in self.steps]},
                          fh, indent=1, sort_keys=True)

    def env(self):
        # Minimal, explicit environment: nothing that could add JVM options, agents or a library override.
        return {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": os.environ.get("HOME", "/tmp"), "LANG": "en_US.UTF-8",
                "TMPDIR": self.tmp, "JAVA_HOME": self.a.java_home}

    def proc(self, name, argv, expected_rc=0, verdict=None, timeout=180, cwd=None):
        """Runs one process to completion and checks it at once. Returns its stdout."""
        so = os.path.join(self.out, name + ".stdout")
        se = os.path.join(self.out, name + ".stderr")
        rec = {"name": name, "argv": argv, "expected_rc": expected_rc, "expected_verdict": verdict,
               "start_epoch": time.time()}
        with open(so, "xb") as o, open(se, "xb") as e:
            try:
                p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=o, stderr=e, env=self.env(), cwd=cwd,
                                     start_new_session=True)
            except OSError as ex:
                rec.update(rc=None, error=str(ex), ok=False, end_epoch=time.time())
                self.record(rec)
                self.fail("%s could not start: %s" % (name, ex))
            rec["pid"] = p.pid
            try:
                rc = p.wait(timeout)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9)
                p.wait()
                rec.update(rc=None, timeout_s=timeout, ok=False, end_epoch=time.time())
                self.record(rec)
                self.fail("%s timed out after %ss" % (name, timeout))
        rec.update(rc=rc, end_epoch=time.time(), stdout_sha256=sha256_file(so), stderr_sha256=sha256_file(se))
        text = open(so, encoding="utf-8", errors="replace").read()
        lines = [l for l in text.splitlines() if l.strip()]
        problems = []
        if rc != expected_rc:
            problems.append("exit %r, expected %r" % (rc, expected_rc))
        if verdict is not None:
            verdicts = [l for l in lines if l.startswith("VERDICT ")]
            if not lines:
                problems.append("empty output")
            elif verdicts != [verdict] or lines[-1] != verdict:
                problems.append("verdict lines %r, expected exactly %r as the last line" % (verdicts[-3:], verdict))
        rec["ok"] = not problems
        rec["problems"] = problems
        self.record(rec)
        if problems:
            self.fail("%s: %s" % (name, "; ".join(problems)))
        return text

    def setup(self):
        a = self.a
        if os.path.lexists(self.out):
            print("output %s exists: receipts are never reused or overwritten" % self.out, file=sys.stderr)
            sys.exit(2)
        os.makedirs(self.out, mode=0o700)
        self.tmp = os.path.join(self.out, "tmp")
        os.mkdir(self.tmp, 0o700)
        self.java = os.path.join(a.java_home, "bin", "java")
        work = os.path.join(self.out, "work")
        self.lib, self.tampered, self.nodigest, self.classes = (os.path.join(work, d) for d in
                                                                ("lib", "lib-tampered", "lib-nodigest", "classes"))
        for d in (work, self.lib, self.tampered, self.nodigest, self.classes):
            os.mkdir(d, 0o700)
        self.jar = os.path.join(self.lib, "dynamis-npu.jar")
        shutil.copyfile(a.jar, self.jar)
        got = sha256_file(self.jar)
        setup = {"jar_source": os.path.abspath(a.jar), "jar_sha256": got, "expected_jar_sha256": a.jar_sha256,
                 "asset": os.path.abspath(a.asset) if a.asset else None, "asset_tree_sha256": getattr(self, "asset_sha", None),
                 "expected_asset_tree_sha256": a.asset_tree_sha256}
        with zipfile.ZipFile(self.jar) as z:
            names = z.namelist()
            lib = z.read(LIB) if LIB in names else None
            digest = z.read(LIB + ".sha256").decode().split()[0] if (LIB + ".sha256") in names else None
        self.lib_sha = sha256_bytes(lib) if lib is not None else None
        setup.update(library_member_sha256=self.lib_sha, packaged_digest=digest)
        with open(os.path.join(self.out, "setup.json"), "x") as fh:
            json.dump(setup, fh, indent=1, sort_keys=True)
        if got != a.jar_sha256:
            self.fail("wrong jar: sha256 %s, expected %s" % (got, a.jar_sha256), 2)
        if lib is None or digest is None or digest != self.lib_sha:
            self.fail("jar library member and packaged digest disagree or are missing (%s vs %s)" % (self.lib_sha, digest), 2)
        if not os.access(self.java, os.X_OK):
            self.fail("no java at %s" % self.java, 2)
        v = self.proc("java-version", [self.java, "-version"])
        err = open(os.path.join(self.out, "java-version.stderr")).read()
        if "version \"25" not in err:
            self.fail("java -version is not JDK 25: %r" % err[:120])
        src = os.path.abspath(a.src)
        sources = sorted(os.path.join(dp, f) for dp, _d, fs in os.walk(src) for f in fs if f.endswith(".java"))
        if not sources:
            self.fail("no consumer sources under %s" % src, 2)
        javac = os.path.join(a.java_home, "bin", "javac")
        self.proc("javac", [javac, "--release", "25", "-Xlint:all", "-p", self.lib, "-d", self.classes] + sources)
        del v

    def mp(self, libdir):
        return ["-p", libdir + os.pathsep + self.classes]

    def offline(self):
        self.setup()
        # Variant jars for the negative discovery cases, built from the verified copy.
        with zipfile.ZipFile(self.jar) as z, \
                zipfile.ZipFile(os.path.join(self.tampered, "dynamis-npu.jar"), "x", zipfile.ZIP_DEFLATED) as t, \
                zipfile.ZipFile(os.path.join(self.nodigest, "dynamis-npu.jar"), "x", zipfile.ZIP_DEFLATED) as n:
            for info in z.infolist():
                data = z.read(info.filename)

                def fresh():
                    entry = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                    entry.compress_type = zipfile.ZIP_DEFLATED
                    entry.external_attr = info.external_attr
                    return entry
                if info.filename == LIB:
                    flipped = bytearray(data)
                    flipped[len(flipped) // 2] ^= 0x5A
                    t.writestr(fresh(), bytes(flipped))
                else:
                    t.writestr(fresh(), data)
                if info.filename != LIB + ".sha256":
                    n.writestr(fresh(), data)
        j = self.java
        self.proc("discover", [j] + SCOPED + self.mp(self.lib) + MAIN + ["discover", self.lib_sha],
                  verdict="VERDICT PASS discover")
        self.proc("refusals", [j] + SCOPED + self.mp(self.lib) + MAIN + ["refusals"], verdict="VERDICT PASS refusals")
        negatives = [
            ("tampered-jar", [], self.tampered, "LIBRARY_REJECTED", "the packaged digest is " + self.lib_sha),
            ("missing-digest", [], self.nodigest, "LIBRARY_REJECTED", "missing resource"),
            ("linux-portable-path", ["-Dos.name=Linux"], self.lib, "UNSUPPORTED_PLATFORM", "this is Linux"),
            ("macos26", ["-Dos.version=26.4"], self.lib, "UNSUPPORTED_PLATFORM", "macOS 27 or later; this is macOS 26.4"),
        ]
        for name, props, libdir, code, detail in negatives:
            self.proc(name, [j] + SCOPED + props + self.mp(libdir) + MAIN + ["unavailable", code, detail],
                      verdict="VERDICT PASS unavailable")
        self.proc("access-to-consumer-only",
                  [j, "--enable-native-access=external.consumer", "--illegal-native-access=deny"] + self.mp(self.lib)
                  + MAIN + ["unavailable", "BRIDGE_UNAVAILABLE", "Illegal native access from module org.dynamisengine.npu"],
                  verdict="VERDICT PASS unavailable")
        out = self.proc("default-access-flags", [j] + self.mp(self.lib) + MAIN + ["discover", self.lib_sha],
                        verdict="VERDICT PASS discover")
        del out
        warn = open(os.path.join(self.out, "default-access-flags.stderr")).read()
        if "--enable-native-access=org.dynamisengine.npu" not in warn:
            self.fail("default-access-flags: the JDK's restricted-method warning naming the module is missing")

    def live(self):
        a = self.a
        if a.repeats < 1:
            self.fail("--repeats must be positive", 2)
        asset = os.path.abspath(a.asset)
        if not (asset.endswith(".aimodel") and os.path.isdir(asset) and not os.path.islink(asset)):
            self.fail("asset %s is not an .aimodel package directory" % a.asset, 2)
        try:
            self.asset_sha = asset_tree_sha256(asset)
        except (OSError, ValueError) as e:
            self.fail("asset %s unreadable: %s" % (a.asset, e), 2)
        if a.asset_tree_sha256 and self.asset_sha != a.asset_tree_sha256:
            self.fail("asset tree sha256 %s, expected the frozen %s" % (self.asset_sha, a.asset_tree_sha256), 2)
        self.setup()
        j = self.java
        self.proc("discover", [j] + SCOPED + self.mp(self.lib) + MAIN + ["discover", self.lib_sha],
                  verdict="VERDICT PASS discover")
        for i in range(1, a.repeats + 1):
            self.proc("inspect-%d" % i, [j] + SCOPED + self.mp(self.lib) + MAIN
                      + ["inspect", os.path.abspath(a.asset), self.lib_sha], verdict="VERDICT PASS inspect", timeout=a.timeout)
            if asset_tree_sha256(os.path.abspath(a.asset)) != self.asset_sha:
                self.fail("the asset changed during the run (after inspect-%d)" % i)
        pids = [s["pid"] for s in self.steps if s["name"].startswith("inspect-")]
        if len(pids) != a.repeats or len(set(pids)) != a.repeats:
            self.fail("inspect processes not distinct: %r" % pids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("offline", "live-l2"))
    ap.add_argument("--jar", required=True)
    ap.add_argument("--jar-sha256", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--asset")
    ap.add_argument("--asset-tree-sha256", help="live-l2: the frozen digest the asset package must have")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--java-home", default="/Library/Java/JavaVirtualMachines/temurin-25.jdk/Contents/Home")
    ap.add_argument("--src", default=os.path.join(HERE, "src"))
    a = ap.parse_args()
    if a.mode == "live-l2" and not a.asset:
        ap.error("live-l2 needs --asset")
    r = Run(a)
    r.java = None
    (r.offline if a.mode == "offline" else r.live)()
    r.summary(True, "all steps as expected", 0)
    print("CONSUMER RUN OK: %d processes, receipts in %s" % (len(r.steps), r.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
