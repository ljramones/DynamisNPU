#!/usr/bin/env python3
"""Stage, sanitize, zip and check the N2 corrections review package (derived from package_review_n2.py by
p2-n2c/derive_packager_n2c.py).

    python3 -I package_review_n2c.py build --head SHA --out DIR    stage + sanitize + zip + sidecar into DIR (new, private)
    python3 -I package_review_n2c.py check --out DIR               clean extraction check of DIR's zip

Reads the private clone, review-n2c-src/, evidence-n2c/, tools/ (p2, p2-n2, p2-n2c, race, gate.sh),
consumer-r1/, consumer-n2/ and consumer-n2c/. Never writes to
the repository or anything shared. Text only: binaries (dylibs, jars, executables, class files) and model assets
are left out and listed with their sizes and digests in SKIPPED.txt; the fixture's omitted files are also listed in
FIXTURE-DIGESTS.txt with their git blob ids. Files named *.private (run tokens, process snapshots naming other
sessions' commands) and build caches are never staged. Entries under source/ carry their git file modes (so
fixtures/tiny-mlp/author.py is 0644, native/build.sh 0755); FILE-MODES.txt lists every mode at the candidate.
Patches: incremental against the reviewed N2 head 7614f88049f3 and cumulative against the accepted N1 head
ab54f855d0f9;
the check applies both to fresh clones and compares the resulting trees with the candidate tree.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import zipfile
from pathlib import Path

N1 = Path.home() / "DynamisNPU-N1"
REPO = N1 / "repo"
BASE = "ab54f855d0f9ba4a03244e4c922891c670d4d907"
PREVIOUS = "7614f88049f371b94684c141ab78aad43ec4de64"
NAME = "DynamisNPU-N2-corrections-review"
STAGE_ROOT = N1 / "cache" / "review-n2c-stage"
INCREMENTAL = "incremental-vs-7614f88049f3"
CUMULATIVE = "cumulative-vs-ab54f855d0f9"
FIXED_TIME = (2026, 12, 25, 0, 0, 0)
ALLOWED_EMAILS = {"noreply@anthropic.com"}
USERS_DIR = os.sep.join(["", "Users", ""])
CACHE_PARTS = {"__pycache__", "caches", "modules", "swift-cache", "module-cache", "swift-scratch", "clang", ".build",
               "target", "work", "lib", "lib-nodigest", "lib-tampered"}
MODEL_SUFFIXES = (".aimodel", ".mlpackage", ".mlmodel", ".mlmodelc", ".bin", ".weights")


def git(*args, cwd=REPO):
    return subprocess.run(["/usr/bin/git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def private_tokens():
    """Strings that must not appear in the package. Derived at run time, never written down."""
    home = str(Path.home())
    tokens = {home, USERS_DIR + Path.home().name, Path.home().name}
    for cmd in (["/usr/sbin/scutil", "--get", "ComputerName"], ["/usr/sbin/scutil", "--get", "LocalHostName"]):
        try:
            tokens.add(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip())
        except (OSError, subprocess.CalledProcessError):
            pass
    tokens.add(socket.gethostname())
    tokens.add(socket.gethostname().split(".")[0])
    for key in ("user.email", "user.name"):
        try:
            v = git("config", key)
        except subprocess.CalledProcessError:
            v = ""
        if v and key == "user.email":
            tokens.add(v)
            tokens.add(v.split("@")[0])
    return sorted((t for t in tokens if t and len(t) >= 4), key=len, reverse=True)


EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
TMPDIR = re.compile(r"(?:\\?/private)?\\?/var\\?/folders\\?/[^/\\\s\"']+\\?/[^/\\\s\"']+\\?/T\b")
SCRATCH = re.compile(r"/private/tmp/claude-\d+/[^\s\"']*")
SUREFIRE_PROPS = re.compile(r"\s*<properties>.*?</properties>", re.S)
GH_NOREPLY = re.compile(r"\d+\+[A-Za-z0-9-]+@users\.noreply\.github\.com")


def sanitize(text, tokens, name=""):
    if name.startswith("TEST-") and name.endswith(".xml"):
        text = SUREFIRE_PROPS.sub("", text)  # surefire records every JVM system property (user, home, paths)
    text = text.replace(str(Path.home()), "<home>")
    text = text.replace(str(Path.home()).replace("/", "\\/"), "<home>")
    text = TMPDIR.sub("<tmp>", text)
    text = SCRATCH.sub("<scratch>", text)
    text = GH_NOREPLY.sub("<author-noreply>", text)
    text = EMAIL.sub(lambda m: m.group(0) if m.group(0) in ALLOWED_EMAILS else "<email>", text)
    for t in tokens:
        text = text.replace(t, "<host>" if "." in t or "-" in t else "<user>")
    return text


def as_text(path):
    data = path.read_bytes()
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Stager:
    def __init__(self, stage, tokens):
        self.stage, self.tokens, self.skipped, self.modes = stage, tokens, [], {}

    def skip(self, rel, p, why):
        self.skipped.append("%s  (%d bytes, sha256 %s, %s)" % (rel, p.stat().st_size, sha256(p), why))

    def tree(self, src, dst_rel, exclude=CACHE_PARTS):
        src = Path(src)
        for p in sorted(src.rglob("*")):
            rel = p.relative_to(src)
            if any(part in exclude for part in rel.parts) or p.is_dir():
                continue
            out_rel = Path(dst_rel) / rel
            if p.is_symlink():
                self.skipped.append("%s  (symbolic link)" % out_rel)
                continue
            if p.name.endswith(".private") or ".private." in p.name:
                self.skipped.append("%s  (private: never packaged)" % out_rel)
                continue
            if p.suffix in MODEL_SUFFIXES or any(part.endswith((".aimodel", ".mlpackage")) for part in rel.parts):
                self.skip(out_rel, p, "model asset")
                continue
            text = as_text(p)
            if text is None:
                self.skip(out_rel, p, "binary")
                continue
            self.write(out_rel, sanitize(text, self.tokens, p.name), 0o755 if p.stat().st_mode & 0o111 else 0o644)

    def write(self, rel, text, mode=0o644):
        out = self.stage / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        self.modes[str(Path(rel))] = mode


def scan(root, tokens):
    hits = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace")
            for t in tokens + [USERS_DIR]:
                if t in text:
                    hits.append("%s: contains a private token" % p.relative_to(root))
            for m in EMAIL.finditer(text):
                if m.group(0) not in ALLOWED_EMAILS:
                    hits.append("%s: email-like string" % p.relative_to(root))
    return hits


# Fixture files git would otherwise diff as text: a model's main.hash is 32 raw bytes, often without a NUL byte, so
# git emits it verbatim and the patch is not UTF-8. Marking these binary makes both patch forms carry them as
# base85 "GIT binary patch" hunks; the tree they produce is unchanged (the check applies them and compares trees).
BINARY_ATTRIBUTES = "*.hash binary\n*.mlirb binary\n*.f32 binary\n*.bin binary\n"


def git_binary_attrs(st):
    path = st.stage.parent / (st.stage.name + ".gitattributes")
    if not path.exists():
        path.write_text(BINARY_ATTRIBUTES, encoding="utf-8")
    return ["-c", "core.attributesFile=" + str(path)]


def patch_set(st, head, base, name):
    d = st.stage / "patch" / name
    d.mkdir(parents=True)
    attrs = git_binary_attrs(st)
    subprocess.run(["/usr/bin/git", *attrs, "format-patch", "-q", "-o", str(d), "%s..%s" % (base, head)], cwd=REPO,
                   check=True)
    for p in sorted(d.glob("*.patch")):
        p.write_text(sanitize(p.read_text(encoding="utf-8"), st.tokens), encoding="utf-8")
    st.write(Path("patch") / name / "full.diff",
             sanitize(git(*attrs, "diff", "--binary", "--full-index", base, head) + "\n", st.tokens))
    st.write(Path("patch") / name / "diffstat.txt", git("diff", "--stat=120", base, head) + "\n")


def build(a):
    tokens = private_tokens()
    head = git("rev-parse", a.head)
    tree = git("rev-parse", head + "^{tree}")
    out = Path(a.out)
    if out.exists():
        sys.exit("output directory exists; use a new one")
    subprocess.run(["/usr/bin/git", "merge-base", "--is-ancestor", PREVIOUS, head], cwd=REPO, check=True)
    stage = STAGE_ROOT / ("%s-%s" % (NAME, head[:12]))
    if stage.exists():
        sys.exit("stage %s exists; remove it by hand after inspection" % stage)
    stage.mkdir(parents=True)
    st = Stager(stage, tokens)

    st.tree(N1 / "review-n2c-src", ".")
    patch_set(st, head, PREVIOUS, INCREMENTAL)
    patch_set(st, head, BASE, CUMULATIVE)
    st.write(Path("patch") / "identity.txt",
             "accepted         %s\naccepted tree    %s\nreviewed         %s\nreviewed tree    %s\n"
             "candidate        %s\ncandidate tree   %s\n\n%s\n" % (
                 BASE, git("rev-parse", BASE + "^{tree}"), PREVIOUS, git("rev-parse", PREVIOUS + "^{tree}"), head, tree,
                 git("log", "--format=%H %T %s", "%s..%s" % (PREVIOUS, head))))

    # File modes at the candidate, and the fixture files that are left out (model asset and binary references).
    ls = git("ls-tree", "-r", "--full-tree", head)
    git_modes = {}
    lines = []
    for l in ls.splitlines():
        meta, path = l.split("\t", 1)
        mode, kind, blob = meta.split()
        git_modes[path] = mode
        lines.append("%s %s  %s" % (mode, blob, path))
    st.write("FILE-MODES.txt", "git ls-tree -r %s (mode, blob, path); source/ entries in the zip carry these modes\n"
             % head + "\n".join(lines) + "\n")
    fx = []
    for path in sorted(p for p in git_modes if p.startswith(("fixtures/tiny-mlp/generated/",
                                                              "fixtures/n2-transport/generated/"))):
        blob = subprocess.run(["/usr/bin/git", "show", "%s:%s" % (head, path)], cwd=REPO, check=True,
                              capture_output=True).stdout
        fx.append("%s  %8d bytes  mode %s  %s" % (hashlib.sha256(blob).hexdigest(), len(blob), git_modes[path], path))
    st.write("FIXTURE-DIGESTS.txt",
             "Fixture files at the candidate (git), SHA-256, size and mode. Text files (fixture.json, attempts.json) are "
             "included under source/; model assets and binary vectors are left out of this package.\n"
             "The .aimodel package file-tree digest pinned for L1/L2 is recorded in evidence/40-live (live config,"
             " --asset-tree-sha256); this round's live config is under evidence/40-live.\n" + "\n".join(fx) + "\n")

    # Candidate source at the head, from git (text files; the fixture's model files are model assets).
    src = N1 / "cache" / ("review-n2c-source-%s" % head[:12])
    if src.exists():
        sys.exit("source export %s exists; remove it by hand after inspection" % src)
    src.mkdir(parents=True)
    archive = subprocess.run(["/usr/bin/git", "archive", "--format=tar", head], cwd=REPO, check=True, capture_output=True).stdout
    subprocess.run(["/usr/bin/tar", "-x", "-C", str(src)], input=archive, check=True)
    st.tree(src, "source", exclude={"__pycache__"})
    for rel in list(st.modes):
        if rel.startswith("source/"):
            st.modes[rel] = 0o755 if git_modes.get(rel[len("source/"):]) == "100755" else 0o644

    st.tree(N1 / "evidence-n2c", "evidence")
    st.tree(N1 / "tools" / "p2", "tools/p2")
    st.tree(N1 / "tools" / "p2-n2", "tools/p2-n2")
    st.tree(N1 / "tools" / "p2-n2c", "tools/p2-n2c")
    st.tree(N1 / "tools" / "race", "tools/race")
    st.tree(N1 / "tools" / "p2-n2-superseded", "tools/p2-n2-superseded")
    st.tree(N1 / "consumer-r1", "consumer-r1", exclude=CACHE_PARTS | {"out"})
    st.tree(N1 / "consumer-n2", "consumer-n2", exclude=CACHE_PARTS | {"out"})
    st.tree(N1 / "consumer-n2c", "consumer-n2c", exclude=CACHE_PARTS | {"out"})
    for f in ("gate.sh", "package_review_n2.py", "package_review_n2c.py"):
        st.write(Path("tools") / f, sanitize((N1 / "tools" / f).read_text(encoding="utf-8"), tokens), 0o755)
    st.write("SKIPPED.txt", "Left out of this package (binaries, model assets, private files, links):\n"
             + "\n".join(st.skipped) + "\n")

    hits = scan(stage, tokens)
    if hits:
        sys.exit("private material found after sanitizing:\n" + "\n".join(hits[:50]))
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    (stage / "MANIFEST.sha256").write_text("".join("%s  %s\n" % (sha256(p), p.relative_to(stage)) for p in files),
                                           encoding="utf-8")

    out.mkdir(mode=0o700, parents=False)
    zpath = out / ("%s-%s.zip" % (NAME, head[:12]))
    with zipfile.ZipFile(zpath, "x", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(p for p in stage.rglob("*") if p.is_file()):
            rel = str(p.relative_to(stage))
            info = zipfile.ZipInfo("%s/%s" % (NAME, rel), FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100000 | st.modes.get(rel, 0o644)) << 16
            z.writestr(info, p.read_bytes())
    digest = sha256(zpath)
    (out / (zpath.name + ".sha256")).write_text("%s  %s\n" % (digest, zpath.name), encoding="utf-8")
    print("zip      %s\nsha256   %s\nfiles    %d\nskipped  %d" % (zpath, digest, len(files) + 1, len(st.skipped)))


def consistency(root, head, tree):
    """Evidence agrees with the identity: the live config names this head and tree and the frozen inventory, L1's jar
    is L2's jar, and every live run used the same head."""
    notes, ok = [], True
    cfgs = sorted((root / "evidence").rglob("n2-live-config*.json"))
    frozen_inv = root / "evidence" / "18-freeze" / "l1-test-inventory.json"
    inv_digest = sha256(frozen_inv) if frozen_inv.is_file() else None
    for c in cfgs:
        d = json.loads(c.read_text())
        pr = d.get("payload_repo", {})
        good = pr.get("head") == head and pr.get("tree") == tree
        inv_pins = [v for k, v in (d.get("identities") or {}).items() if k.endswith("18-freeze/l1-test-inventory.json")]
        # Each identity is {"path": ..., "sha256": ...}; the package holds the frozen inventory unchanged by
        # sanitizing, so its digest must equal the one the live driver pinned.
        inv_good = bool(inv_pins) and all(isinstance(v, dict) and v.get("sha256") == inv_digest for v in inv_pins)
        ok &= good and inv_good
        notes.append("config   %s names %s/%s: %s; frozen inventory pinned: %s" % (
            c.relative_to(root), str(pr.get("head"))[:12], str(pr.get("tree"))[:12], "OK" if good else "MISMATCH",
            "OK" if inv_good else "MISMATCH"))
    # Only the live batches. The rehearsal sandboxes (evidence/E-R2) hold driver results of stand-in steps that
    # build no jar, so the L1-jar = L2-jar rule does not apply to them.
    results = sorted((root / "evidence" / "40-live").rglob("driver-result.json"))
    if not results:
        notes.append("run      no live driver result found")
        ok = False
    for r in results:
        d = json.loads(r.read_text())
        steps = {s.get("name"): s for s in d.get("steps", [])}
        l1 = (steps.get("L1") or {}).get("exports") or {}
        l2v = r.parent / "L2" / "validate.stdout"
        l2 = json.loads(l2v.read_text()) if l2v.is_file() else {}
        jar_l2 = l2.get("jar_sha256") if l2.get("verdict") == "PASS" else None
        l3v = r.parent / "L3" / "validate.stdout"
        l3 = json.loads(l3v.read_text()) if l3v.is_file() else {}
        jar_l3 = l3.get("jar_sha256") if l3.get("verdict") == "PASS" else None
        same = bool(l1.get("jar_sha256")) and l1.get("jar_sha256") == jar_l2 == jar_l3
        notes.append("run      %s outcome %r; L1 jar %s, L2 jar %s, L3 jar %s: %s" % (
            r.parent.name, d.get("outcome"), str(l1.get("jar_sha256"))[:12], str(jar_l2)[:12], str(jar_l3)[:12],
            "same" if same else "NOT THE SAME"))
        ok &= same or d.get("outcome") != "completed"
    if not cfgs:
        notes.append("config   none found")
        ok = False
    return ok, notes


def replay(root):
    """Recompute the evidence summaries the review documents quote, from the extracted files alone."""
    notes, ok = [], True
    live = root / "evidence" / "40-live"
    ev = live / "L1-clone-reports" / "n2-evidence"

    def rows(name):
        return [l.split("\t") for l in (ev / name).read_text().splitlines() if l and not l.startswith("#")]

    def note(label, good, detail):
        nonlocal ok
        ok &= good
        notes.append("replay   %-22s %s  %s" % (label, "OK" if good else "FAIL", detail))

    for name in ("n2-2-input-proof.tsv", "n2-2-output-proof.tsv"):
        r = rows(name)
        bad = [x[0] for x in r if x[1] not in ("EQUAL", "INTACT")]
        unverified = [x[0] for x in r if x[1] == "UNVERIFIED"]
        note(name[5:-4], not bad and len(r) == 33, "%d readings, %d not EQUAL/INTACT, %d UNVERIFIED" % (
            len(r), len(bad), len(unverified)))
    for name, n in (("n2-2-bindings.tsv", 6), ("n2-2-real-model-transport.tsv", 24)):
        r = rows(name)
        note(name[5:-4], len(r) == n and all(x[1] == "EQUAL" for x in r), "%d of %d rows EQUAL" % (
            sum(x[1] == "EQUAL" for x in r), len(r)))
    r = rows("n2-2-round-trip.tsv")
    note("round-trip", len(r) > 0 and all(x[1] == "EQUAL" for x in r), "%d rows EQUAL" % sum(x[1] == "EQUAL" for x in r))
    r = rows("n2-2-fault-controls.tsv")
    good = [x for x in r if x[1] == "control=EQUAL" and x[2] == "planted=MISMATCH (detected)"]
    note("fault-controls", len(r) == 12 and len(good) == 12, "%d of %d planted faults detected, controls EQUAL" % (
        len(good), len(r)))
    r = rows("n2-3-refusal-matrix.tsv")
    special = {"caller arena closed during the copy (200 trials)", "await timeout then completion"}
    mism = [x[0] for x in r if x[0] not in special and x[2] != x[3]]
    race = [x[3] for x in r if x[0] == "caller arena closed during the copy (200 trials)"]
    note("refusal-matrix", len(r) == 43 and not mism and len(race) == 1 and race[0].startswith("OK ")
         and "other []" in race[0], "%d rows, %d expected != actual; race row: %s" % (len(r), len(mism),
                                                                                   race[0] if race else None))
    r = rows("n2-1-transfer-limit.tsv")
    want = {("input", "uint8 [2147483640] broadcast"): "UNSUPPORTED", ("output", "uint8 [2147483638]"): "NOT_FOUND",
            ("output", "uint8 [2147483639]"): "NOT_FOUND", ("output", "uint8 [2147483640]"): "UNSUPPORTED"}
    got = {(x[0], x[1]): x[2] for x in r if x[0] in ("input", "output")}
    calls = {(x[0], x[1]): x[3] for x in r if x[0] in ("input", "output")}
    dec = [x for x in r if x[0] == "decision"]
    dec_ok = [x[-1] for x in dec] == ["within", "within", "UNSUPPORTED", "within", "UNSUPPORTED", "within"]
    pre = all(calls[k] == "downcalls [0, 0, 0]" for k in got if got[k] == "UNSUPPORTED")
    note("transfer-limit", got == want and dec_ok and pre and r[0][2] == "2147483639",
         "policy %s; %d decisions; UNSUPPORTED before any downcall: %s" % (r[0][2], len(dec), pre))
    r = rows("n2-2-real-storage-observation.tsv")
    closed = sorted(x[0] + " " + x[1] for x in r if len(x) > 2 and x[2] == "CLOSED (CPU-only)")
    unv = [x for x in r if len(x) > 1 and x[1] == "UNVERIFIED" or len(x) > 2 and x[2].startswith("UNVERIFIED")]
    eq = [x for x in r if len(x) > 1 and x[1] in ("EQUAL", "MISMATCH")]
    note("real-assets", len(closed) == 3 and not unv and all(x[1] == "EQUAL" for x in eq),
         "%d readings EQUAL; closed: %s" % (len(eq), "; ".join(closed)))
    ledger = [x for x in rows("n2-4-ledger-lifetimes.tsv") if x[0] == "ledger"]
    note("ledger", len(ledger) == 6, "%d reconciled ledger entries recorded" % len(ledger))
    # N2 corrections, finding A: every route x name case follows the rule (header row skipped).
    r = [x for x in rows("n2c-binding-identity.tsv") if x[0] != "route"]
    cases = [x for x in r if x[0] not in ("ledger attribution", "openSession(String)")]
    fn = [x for x in r if x[0] == "openSession(String)"]
    note("function-selection", len(fn) == 7 and all(x[4] == "NOT_FOUND" for x in fn), "%d function names, all "
         "NOT_FOUND: %s" % (len(fn), all(x[4] == "NOT_FOUND" for x in fn)))
    off = [x[0] + " " + x[1] for x in cases if x[3] != x[4] or "CHANGED" in x[7] or x[9] == "WRITTEN"
           or "CHARGED" in x[10] or "MISATTRIBUTED" in x[10] or (x[4] != "OK" and x[11] != "OK")
           or (x[4] != "OK" and (x[5] != "[0, 0, 0]" or x[6] != "[0, 0]"))]
    note("binding-identity", len(cases) == 5 * 24 and not off, "%d route x name rows, %d off the rule %s" % (
        len(cases), len(off), off[:3]))
    # N2 corrections, finding B: deterministic stops (header skipped) and the randomized race.
    r = [x for x in rows("n2c-interrupted-copies.tsv") if x[0] != "direction"]
    off = [x[0] + " " + x[1] + " k=" + x[2] for x in r if x[5] != "true" or x[7] != "true" or x[8] != "true"
           or x[13] != "OK"
           or "CLEARED" in x[12] or x[12] == "SET"]
    note("interrupted-copies", len(r) == 20 and not off, "%d stops and controls, %d off %s" % (len(r), len(off),
                                                                                          off[:3]))
    r = rows("n2c-reproductions.tsv")
    a = [x for x in r if x[0] == "A"]
    b = [x for x in r if x[0] == "B"]
    note("reproductions", len(a) == 5 and all(x[3] == "INVALID_ARGUMENT" for x in a) and len(b) == 1
         and "ledger mismatches 0" in b[0][6] and "other defects 0" in b[0][7],
         "A outcomes %s; B %s" % ([x[3] for x in a], b[0][2:8] if b else None))
    run = sorted(live.glob("*/driver-result.json"))
    for res in run:
        d = json.loads(res.read_text())
        verdicts = {}
        for s in ("L1", "L2", "L3"):
            v = res.parent / s / "validate.stdout"
            verdicts[s] = json.loads(v.read_text().strip().splitlines()[-1]).get("verdict") if v.is_file() else None
        steps = [(s.get("name"), s.get("outcome"), s.get("rc"), s.get("validate_rc")) for s in d.get("steps", [])]
        note("live " + res.parent.name[-13:], d.get("outcome") == "completed" and d.get("exit_code") == 0
             and set(verdicts.values()) == {"PASS"} and all(o == "passed" and rc == 0 and vr == 0 for _, o, rc, vr in steps),
             "outcome %s, steps %s, validators %s" % (d.get("outcome"), [(n, o) for n, o, _, _ in steps], verdicts))
    receipts = sorted(live.glob("RECOVERY-RECEIPT-*.json"))
    for rr in receipts:
        d = json.loads(rr.read_text())
        note("restoration", d.get("restored") is True and d.get("final_status") == "SUCCESS" and d.get("driver_rc") == 0,
             "%s restored %s, final %s" % (d.get("booking_id"), d.get("restored"), d.get("final_status")))
    notices = live / "N2c-live-notices.jsonl"
    if notices.is_file():
        ev_ = [json.loads(l) for l in notices.read_text().splitlines() if l.strip()]
        closed_ = [e for e in ev_ if e.get("event") == "booking-closed"]
        note("closure", len(closed_) == 1 and closed_[0].get("verified") is True and closed_[0].get("readback", "").endswith(
            "| CLOSED | SUCCESS"), "notices %s" % [e.get("event") for e in ev_])
    if not run or not receipts or not notices.is_file():
        notes.append("replay   live evidence missing")
        ok = False
    return ok, notes


def check(a):
    tokens = private_tokens()
    out = Path(a.out)
    zips = sorted(out.glob(NAME + "-*.zip"))
    if len(zips) != 1:
        sys.exit("expected exactly one package in %s" % out)
    zpath = zips[0]
    lines = ["package  " + zpath.name]
    expected = (out / (zpath.name + ".sha256")).read_text().split()[0]
    actual = sha256(zpath)
    lines.append("sidecar  %s  %s" % ("OK" if actual == expected else "MISMATCH", actual))
    dest = N1 / "cache" / ("review-n2c-extract-%s" % actual[:12])
    if dest.exists():
        sys.exit("extraction directory %s exists; remove it by hand after inspection" % dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(zpath) as z:
        bad = [n for n in z.namelist() if n.startswith("/") or ".." in Path(n).parts or not n.startswith(NAME + "/")]
        if bad:
            sys.exit("unsafe entries: %r" % bad)
        lines.append("zip test " + (z.testzip() or "OK"))
        z.extractall(dest)
    root = dest / NAME
    manifest = {}
    for line in (root / "MANIFEST.sha256").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        manifest[rel] = digest
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} - {"MANIFEST.sha256"}
    mismatched = [r for r, d in manifest.items() if not (root / r).is_file() or sha256(root / r) != d]
    lines.append("manifest %d entries, %d mismatched, %d unlisted, %d missing" % (
        len(manifest), len(mismatched), len(present - set(manifest)), len(set(manifest) - present)))
    hits = scan(root, tokens)
    lines.append("privacy  %d findings" % len(hits))
    binaries = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and as_text(p) is None]
    lines.append("binaries %d" % len(binaries))
    modes = {}
    for l in (root / "FILE-MODES.txt").read_text().splitlines()[1:]:
        meta, path = l.split("  ", 1)
        modes[path] = meta.split()[0]
    with zipfile.ZipFile(zpath) as z:
        zmodes = {i.filename[len(NAME) + 1:]: (i.external_attr >> 16) & 0o777 for i in z.infolist()}
    wrong_modes = [r for r, m in zmodes.items() if r.startswith("source/")
                   and m != (0o755 if modes.get(r[len("source/"):]) == "100755" else 0o644)]
    lines.append("modes    source entries match git modes: %s (fixtures/tiny-mlp/author.py %o, native/build.sh %o)" % (
        "OK" if not wrong_modes else "MISMATCH %r" % wrong_modes[:5], zmodes.get("source/fixtures/tiny-mlp/author.py", 0),
        zmodes.get("source/native/build.sh", 0)))

    ident = {}
    for l in (root / "patch" / "identity.txt").read_text().splitlines():
        m = re.match(r"^([a-z]+(?: tree)?)\s{2,}([0-9a-f]{40})$", l)
        if m:
            ident[m.group(1)] = m.group(2)
    if not {"candidate", "candidate tree"} <= set(ident):
        sys.exit("identity.txt lacks the candidate commit or tree")
    head, tree = ident["candidate"], ident["candidate tree"]
    trees_ok = True
    for name, base in ((INCREMENTAL, PREVIOUS), (CUMULATIVE, BASE)):
        clone = dest / ("apply-" + name)
        subprocess.run(["/usr/bin/git", "clone", "-q", "--no-checkout", str(REPO), str(clone)], check=True)
        subprocess.run(["/usr/bin/git", "checkout", "-q", base], cwd=clone, check=True)
        subprocess.run(["/usr/bin/git", "apply", "--index", str(root / "patch" / name / "full.diff")], cwd=clone, check=True)
        got = git("write-tree", cwd=clone)
        trees_ok &= got == tree
        lines.append("patch    %s applies to %s; tree %s %s candidate tree" % (
            name, base[:12], got[:12], "equals" if got == tree else "DIFFERS FROM"))
    src_ok = True
    for rel, digest in manifest.items():
        if rel.startswith("source/"):
            blob = subprocess.run(["/usr/bin/git", "show", "%s:%s" % (head, rel[len("source/"):])], cwd=REPO,
                                  capture_output=True).stdout
            text = blob.decode("utf-8", errors="strict") if b"\0" not in blob else None
            if text is None or hashlib.sha256(sanitize(text, tokens, Path(rel).name).encode()).hexdigest() != digest:
                src_ok = False
                lines.append("source   %s does not match the candidate" % rel)
    lines.append("source   %s" % ("matches the candidate (after sanitizing)" if src_ok else "MISMATCH"))
    cons_ok, notes = consistency(root, head, tree)
    lines += notes
    rep_ok, notes = replay(root)
    lines += notes
    ok = (actual == expected and not mismatched and present == set(manifest) and not hits and not binaries
          and trees_ok and src_ok and cons_ok and rep_ok and not wrong_modes)
    lines.append("RESULT   " + ("PASS" if ok else "FAIL"))
    receipt = out / (zpath.name + ".extraction-check.txt")
    with open(receipt, "x", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("build", "check"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--head")
    a = ap.parse_args()
    if a.action == "build" and not a.head:
        ap.error("build needs --head")
    {"build": build, "check": check}[a.action](a)


if __name__ == "__main__":
    main()
