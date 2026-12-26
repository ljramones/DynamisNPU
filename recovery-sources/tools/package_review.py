#!/usr/bin/env python3
"""Stage, sanitize, zip and check the N1 review package.

    package_review.py build   stage + sanitize + zip + sidecar   (writes under review/ and cache/)
    package_review.py check   clean extraction check of the newest zip

Reads the private clone and the evidence directories. Never writes to the repository, the
original checkout or anything shared. Text files only: binaries (dylibs, jars, executables,
class files) are left out and listed in SKIPPED.txt.
"""
import hashlib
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
NAME = "DynamisNPU-N1-review"
STAGE = N1 / "cache" / "review-stage" / NAME
OUT = N1 / "review"
FIXED_TIME = (2026, 12, 25, 0, 0, 0)
ALLOWED_EMAILS = {"noreply@anthropic.com"}


def git(*args, cwd=REPO):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


USERS_DIR = os.sep.join(["", "Users", ""])


def private_tokens():
    """Strings that must not appear in the package. Derived at run time, never written down."""
    home = str(Path.home())
    tokens = {home, USERS_DIR + Path.home().name, Path.home().name}
    for cmd in (["scutil", "--get", "ComputerName"], ["scutil", "--get", "LocalHostName"]):
        try:
            tokens.add(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip())
        except (OSError, subprocess.CalledProcessError):
            pass
    tokens.add(socket.gethostname())
    tokens.add(socket.gethostname().split(".")[0])
    try:
        email = git("config", "user.email")
        if email:
            tokens.add(email)
            tokens.add(email.split("@")[0])
    except subprocess.CalledProcessError:
        pass
    return sorted((t for t in tokens if t and len(t) >= 4), key=len, reverse=True)


EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# Plain or JSON-escaped ("\/private\/var\/folders\/…\/T") per-user temporary directories.
TMPDIR = re.compile(r"(?:\\?/private)?\\?/var\\?/folders\\?/[^/\\\s\"']+\\?/[^/\\\s\"']+\\?/T\b")
SCRATCH = re.compile(r"/private/tmp/claude-\d+/[^\s\"']*")
SUREFIRE_PROPS = re.compile(r"\s*<properties>.*?</properties>", re.S)


def sanitize(text, tokens, name=""):
    if name.startswith("TEST-") and name.endswith(".xml"):
        # Surefire records every JVM system property (user, home, paths). Drop the block.
        text = SUREFIRE_PROPS.sub("", text)
    text = text.replace(str(Path.home()), "<home>")
    text = text.replace(str(Path.home()).replace("/", "\\/"), "<home>")
    text = TMPDIR.sub("<tmp>", text)
    text = SCRATCH.sub("<scratch>", text)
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


def copy_tree(src, dst, tokens, skipped, exclude=()):
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if any(part in exclude for part in rel.parts) or p.is_dir() or p.is_symlink():
            continue
        text = as_text(p)
        if text is None:
            skipped.append(f"{dst.relative_to(STAGE) / rel}  ({p.stat().st_size} bytes, binary)")
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(sanitize(text, tokens, p.name), encoding="utf-8")


def scan(root, tokens):
    hits = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace")
            for t in tokens + [USERS_DIR]:
                if t in text:
                    hits.append(f"{p.relative_to(root)}: contains a private token")
            for m in EMAIL.finditer(text):
                if m.group(0) not in ALLOWED_EMAILS:
                    hits.append(f"{p.relative_to(root)}: email-like string")
    return hits


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build():
    tokens = private_tokens()
    head = git("rev-parse", "HEAD")
    if git("status", "--porcelain"):
        sys.exit("repo has uncommitted changes; commit or stash before packaging")
    if STAGE.parent.exists():
        shutil.rmtree(STAGE.parent)
    STAGE.mkdir(parents=True)
    skipped = []

    copy_tree(N1 / "review-src", STAGE, tokens, skipped)
    patch = STAGE / "patch"
    patch.mkdir()
    subprocess.run(["git", "format-patch", "-q", "-o", str(patch), f"{BASE}..{head}"], cwd=REPO, check=True)
    for p in patch.glob("*.patch"):
        p.write_text(sanitize(p.read_text(encoding="utf-8"), tokens), encoding="utf-8")
    (patch / "full.diff").write_text(
        sanitize(git("diff", "--binary", "--full-index", BASE, head) + "\n", tokens), encoding="utf-8")
    (patch / "diffstat.txt").write_text(git("diff", "--stat=120", BASE, head) + "\n", encoding="utf-8")
    (patch / "identity.txt").write_text(
        f"base        {BASE}\nbase tree   {git('rev-parse', BASE + '^{tree}')}\n"
        f"head        {head}\nhead tree   {git('rev-parse', 'HEAD^{tree}')}\n"
        f"branch      {git('rev-parse', '--abbrev-ref', 'HEAD')}\n\n"
        + git("log", "--format=%H %s", f"{BASE}..{head}") + "\n", encoding="utf-8")

    copy_tree(N1 / "evidence", STAGE / "evidence", tokens, skipped)
    copy_tree(N1 / "tools", STAGE / "tools", tokens, skipped, exclude={"__pycache__", "build", "out"})
    copy_tree(N1 / "consumer", STAGE / "consumer", tokens, skipped, exclude={"lib", "lib-nodigest", "lib-tampered", "out", "work"})
    (STAGE / "SKIPPED.txt").write_text(
        "Binary files left out of this package (build products):\n" + "\n".join(skipped) + "\n", encoding="utf-8")

    hits = scan(STAGE, tokens)
    if hits:
        sys.exit("private material found after sanitizing:\n" + "\n".join(hits))

    files = sorted(p for p in STAGE.rglob("*") if p.is_file())
    (STAGE / "MANIFEST.sha256").write_text(
        "".join(f"{sha256(p)}  {p.relative_to(STAGE)}\n" for p in files), encoding="utf-8")

    OUT.mkdir(exist_ok=True)
    zpath = OUT / f"{NAME}-{head[:12]}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(p for p in STAGE.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(f"{NAME}/{p.relative_to(STAGE)}", FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 if p.suffix == ".sh" else 0o644) << 16
            z.writestr(info, p.read_bytes())
    digest = sha256(zpath)
    (OUT / (zpath.name + ".sha256")).write_text(f"{digest}  {zpath.name}\n", encoding="utf-8")
    print(f"zip      {zpath}\nsha256   {digest}\nfiles    {len(files) + 1}\nskipped  {len(skipped)} binaries")


def check():
    tokens = private_tokens()
    zips = sorted(OUT.glob(f"{NAME}-*.zip"), key=lambda p: p.stat().st_mtime)
    if not zips:
        sys.exit("no package")
    zpath = zips[-1]
    lines = [f"package  {zpath.name}"]
    expected = (OUT / (zpath.name + ".sha256")).read_text().split()[0]
    actual = sha256(zpath)
    lines.append(f"sidecar  {'OK' if actual == expected else 'MISMATCH'}  {actual}")
    dest = N1 / "cache" / "extract-check"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(zpath) as z:
        bad = [n for n in z.namelist() if n.startswith("/") or ".." in Path(n).parts or not n.startswith(NAME + "/")]
        if bad:
            sys.exit(f"unsafe entries: {bad}")
        lines.append(f"zip test {z.testzip() or 'OK'}")
        z.extractall(dest)
    root = dest / NAME
    manifest = {}
    for line in (root / "MANIFEST.sha256").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        manifest[rel] = digest
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} - {"MANIFEST.sha256"}
    mismatched = [r for r, d in manifest.items() if not (root / r).is_file() or sha256(root / r) != d]
    lines.append(f"manifest {len(manifest)} entries, {len(mismatched)} mismatched, "
                 f"{len(present - set(manifest))} unlisted, {len(set(manifest) - present)} missing")
    hits = scan(root, tokens)
    lines.append(f"privacy  {len(hits)} findings")
    binaries = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and as_text(p) is None]
    lines.append(f"binaries {len(binaries)}")

    # The patch must reproduce the candidate tree exactly on the base commit.
    clone = N1 / "cache" / "extract-check-clone"
    if clone.exists():
        shutil.rmtree(clone)
    subprocess.run(["git", "clone", "-q", "--no-checkout", str(REPO), str(clone)], check=True)
    subprocess.run(["git", "checkout", "-q", BASE], cwd=clone, check=True)
    subprocess.run(["git", "apply", "--index", str(root / "patch" / "full.diff")], cwd=clone, check=True)
    tree = git("write-tree", cwd=clone)
    want = [l.split()[-1] for l in (root / "patch" / "identity.txt").read_text().splitlines() if l.startswith("head tree")][0]
    lines.append(f"patch    applies to {BASE[:12]}; tree {tree} {'equals' if tree == want else 'DIFFERS FROM'} head tree")
    shutil.rmtree(clone)

    ok = (actual == expected and not mismatched and present == set(manifest) and not hits
          and not binaries and tree == want)
    lines.append("RESULT   " + ("PASS" if ok else "FAIL"))
    receipt = OUT / (zpath.name + ".extraction-check.txt")
    receipt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
