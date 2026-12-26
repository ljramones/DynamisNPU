#!/usr/bin/env python3
"""Stage, sanitize, zip and check the N1 corrections review package.

    python3 -I package_review_c.py build --head SHA --out DIR    stage + sanitize + zip + sidecar into DIR (new, private)
    python3 -I package_review_c.py check --out DIR               clean extraction check of DIR's zip

Reads the private clone, review-c-src/, evidence-c/ (and the pre-correction evidence/ for the original gate and
consumer), tools/ and consumer-r1/. Never writes to the repository or anything shared. Text only: binaries
(dylibs, jars, executables, class files) and model assets are left out and listed with their sizes and digests
in SKIPPED.txt. Files named *.private (run tokens, process snapshots naming other sessions' commands) and build
caches are never staged.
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
BASE = "5ff7e027602c3a53aa8eba943ef1df09641df5cc"
REVIEWED = "ce6f1f2348f6f06f8b5bba08395c1bf6898e0d05"
NAME = "DynamisNPU-N1-corrections-review"
STAGE_ROOT = N1 / "cache" / "review-c-stage"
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
        self.stage, self.tokens, self.skipped = stage, tokens, []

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
            self.write(out_rel, sanitize(text, self.tokens, p.name))

    def write(self, rel, text):
        out = self.stage / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")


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


def patch_set(st, head, base, name):
    d = st.stage / "patch" / name
    d.mkdir(parents=True)
    subprocess.run(["/usr/bin/git", "format-patch", "-q", "-o", str(d), "%s..%s" % (base, head)], cwd=REPO, check=True)
    for p in sorted(d.glob("*.patch")):
        p.write_text(sanitize(p.read_text(encoding="utf-8"), st.tokens), encoding="utf-8")
    st.write(Path("patch") / name / "full.diff",
             sanitize(git("diff", "--binary", "--full-index", base, head) + "\n", st.tokens))
    st.write(Path("patch") / name / "diffstat.txt", git("diff", "--stat=120", base, head) + "\n")


def build(a):
    tokens = private_tokens()
    head = git("rev-parse", a.head)
    tree = git("rev-parse", head + "^{tree}")
    out = Path(a.out)
    if out.exists():
        sys.exit("output directory exists; use a new one")
    subprocess.run(["/usr/bin/git", "merge-base", "--is-ancestor", REVIEWED, head], cwd=REPO, check=True)
    stage = STAGE_ROOT / ("%s-%s" % (NAME, head[:12]))
    if stage.exists():
        sys.exit("stage %s exists; remove it by hand after inspection" % stage)
    stage.mkdir(parents=True)
    st = Stager(stage, tokens)

    st.tree(N1 / "review-c-src", ".")
    patch_set(st, head, REVIEWED, "incremental-vs-ce6f1f2348f6")
    patch_set(st, head, BASE, "cumulative-vs-5ff7e027602c")
    st.write(Path("patch") / "identity.txt",
             "base             %s\nbase tree        %s\nreviewed         %s\nreviewed tree    %s\n"
             "candidate        %s\ncandidate tree   %s\n\n%s\n" % (
                 BASE, git("rev-parse", BASE + "^{tree}"), REVIEWED, git("rev-parse", REVIEWED + "^{tree}"), head, tree,
                 git("log", "--format=%H %T %s", "%s..%s" % (REVIEWED, head))))

    # Candidate source at the head, from git (text files; the fixture's model files are model assets).
    src = N1 / "cache" / ("review-c-source-%s" % head[:12])
    if src.exists():
        sys.exit("source export %s exists; remove it by hand after inspection" % src)
    src.mkdir(parents=True)
    archive = subprocess.run(["/usr/bin/git", "archive", "--format=tar", head], cwd=REPO, check=True, capture_output=True).stdout
    subprocess.run(["/usr/bin/tar", "-x", "-C", str(src)], input=archive, check=True)
    st.tree(src, "source", exclude={"__pycache__"})

    st.tree(N1 / "evidence-c", "evidence")
    st.tree(N1 / "tools" / "p2", "tools/p2")
    st.tree(N1 / "consumer-r1", "consumer-r1", exclude=CACHE_PARTS | {"out"})
    for f in ("gate.sh",):
        st.write(Path("tools") / f, sanitize((N1 / "tools" / f).read_text(encoding="utf-8"), tokens))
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
            info = zipfile.ZipInfo("%s/%s" % (NAME, p.relative_to(stage)), FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 if p.suffix in (".sh", ".py") else 0o644) << 16
            z.writestr(info, p.read_bytes())
    digest = sha256(zpath)
    (out / (zpath.name + ".sha256")).write_text("%s  %s\n" % (digest, zpath.name), encoding="utf-8")
    print("zip      %s\nsha256   %s\nfiles    %d\nskipped  %d" % (zpath, digest, len(files) + 1, len(st.skipped)))


def consistency(root, head, tree):
    """Evidence agrees with the identity: the live config names this head and tree, L1's jar is L2's jar, the
    freeze inventory is the one L1 used, and every live run used the same head."""
    notes, ok = [], True
    cfgs = sorted((root / "evidence").rglob("n1-live-config*.json"))
    for c in cfgs:
        d = json.loads(c.read_text())
        pr = d.get("payload_repo", {})
        good = pr.get("head") == head and pr.get("tree") == tree
        ok &= good
        notes.append("config   %s names %s/%s: %s" % (c.relative_to(root), str(pr.get("head"))[:12],
                                                     str(pr.get("tree"))[:12], "OK" if good else "MISMATCH"))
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
        same = bool(l1.get("jar_sha256")) and l1.get("jar_sha256") == jar_l2
        notes.append("run      %s outcome %r; L1 jar %s, L2 jar %s: %s" % (
            r.parent.name, d.get("outcome"), str(l1.get("jar_sha256"))[:12], str(jar_l2)[:12],
            "same" if same else "NOT THE SAME"))
        ok &= same or d.get("outcome") != "completed"
    if not cfgs:
        notes.append("config   none found")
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
    dest = N1 / "cache" / ("review-c-extract-%s" % actual[:12])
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

    ident = {}
    for l in (root / "patch" / "identity.txt").read_text().splitlines():
        m = re.match(r"^([a-z]+(?: tree)?)\s{2,}([0-9a-f]{40})$", l)
        if m:
            ident[m.group(1)] = m.group(2)
    if not {"candidate", "candidate tree"} <= set(ident):
        sys.exit("identity.txt lacks the candidate commit or tree")
    head, tree = ident["candidate"], ident["candidate tree"]
    trees_ok = True
    for name, base in (("incremental-vs-ce6f1f2348f6", REVIEWED), ("cumulative-vs-5ff7e027602c", BASE)):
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
    ok = (actual == expected and not mismatched and present == set(manifest) and not hits and not binaries
          and trees_ok and src_ok and cons_ok)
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
