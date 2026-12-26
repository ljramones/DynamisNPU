#!/usr/bin/env python3
"""Explain the differences between two builds of the candidate jar. Reads only; runs otool.

    python3 -I n1_compare_jars.py A.jar B.jar [--a-root DIR --b-root DIR]

Lists members present in one jar only and members whose bytes differ. For the native library it also compares the
Mach-O LC_UUID, and the library bytes after masking the UUID and every occurrence of each build's checkout root
(--a-root, --b-root, padded to equal length where they differ), so a difference that is only the UUID or embedded
build paths is named as such. Prints JSON.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile

LIB = "native/macos-aarch64/libdynamis_npu.dylib"


def h(b):
    return hashlib.sha256(b).hexdigest()


def uuid(lib_bytes):
    with tempfile.NamedTemporaryFile(suffix=".dylib", delete=False) as fh:
        fh.write(lib_bytes)
        path = fh.name
    try:
        out = subprocess.run(["/usr/bin/otool", "-l", path], capture_output=True, text=True, timeout=60).stdout
    finally:
        os.unlink(path)
    m = re.search(r"cmd LC_UUID\s+cmdsize \d+\s+uuid ([0-9A-F-]+)", out)
    return m.group(1) if m else None


def masked(lib, roots):
    u = uuid(lib)
    if u:
        raw = bytes.fromhex(u.replace("-", ""))
        lib = lib.replace(raw, b"\0" * len(raw))
    for r in roots:
        if r:
            lib = re.sub(re.escape(r.encode()) + rb"[^\0]*", b"<root>", lib)
    return lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--a-root")
    ap.add_argument("--b-root")
    a = ap.parse_args()
    za, zb = zipfile.ZipFile(a.a), zipfile.ZipFile(a.b)
    na, nb = set(za.namelist()), set(zb.namelist())
    out = {"a": {"path": os.path.basename(a.a), "sha256": h(open(a.a, "rb").read())},
           "b": {"path": os.path.basename(a.b), "sha256": h(open(a.b, "rb").read())},
           "only_a": sorted(na - nb), "only_b": sorted(nb - na), "differ": [], "same": 0}
    for n in sorted(na & nb):
        ba, bb = za.read(n), zb.read(n)
        if ba == bb:
            out["same"] += 1
            continue
        d = {"member": n, "a_sha256": h(ba), "b_sha256": h(bb), "a_size": len(ba), "b_size": len(bb)}
        if n == LIB:
            d["a_uuid"], d["b_uuid"] = uuid(ba), uuid(bb)
            roots = [a.a_root, a.b_root]
            d["equal_after_masking_uuid_and_roots"] = masked(ba, roots) == masked(bb, roots)
        elif n.endswith(".class"):
            d["note"] = "class file"
        out["differ"].append(d)
    out["identical"] = not out["only_a"] and not out["only_b"] and not out["differ"]
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
