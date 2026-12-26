#!/usr/bin/env python3
"""Derives tools/package_review_n2.py from the reviewed N1 packager (tools/package_review_d.py) by exact, recorded
substitutions. Each must match exactly the stated number of times or nothing is written (O_EXCL).

    python3 -I derive_packager.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)

SUBS = [
    ('"""Stage, sanitize, zip and check the N1 session-corrections review package.',
     '"""Stage, sanitize, zip and check the N2 tensor transport review package (derived from package_review_d.py by\np2-n2/derive_packager.py).', 1),
    ("    python3 -I package_review_d.py build", "    python3 -I package_review_n2.py build", 1),
    ("    python3 -I package_review_d.py check", "    python3 -I package_review_n2.py check", 1),
    ("Reads the private clone, review-d-src/, evidence-d/, tools/ (p2, race, gate.sh) and consumer-r1/.",
     "Reads the private clone, review-n2-src/, evidence-n2/, tools/ (p2, p2-n2, race, gate.sh), consumer-r1/ and\nconsumer-n2/.", 1),
    ("Patches: incremental against the previous candidate 8f598e2b4273 and cumulative against the N1 base 5ff7e027602c;",
     "Patches: incremental against the accepted N1 head ab54f855d0f9 and cumulative against the N1 base 5ff7e027602c;", 1),
    ('PREVIOUS = "8f598e2b4273f532e33a8f0bd10bb79ab9ed9ae3"', 'PREVIOUS = "ab54f855d0f9ba4a03244e4c922891c670d4d907"', 1),
    ('NAME = "DynamisNPU-N1-session-corrections-review"', 'NAME = "DynamisNPU-N2-tensor-transport-review"', 1),
    ('STAGE_ROOT = N1 / "cache" / "review-d-stage"', 'STAGE_ROOT = N1 / "cache" / "review-n2-stage"', 1),
    ('INCREMENTAL = "incremental-vs-8f598e2b4273"', 'INCREMENTAL = "incremental-vs-ab54f855d0f9"', 1),
    ('"base             %s\\nbase tree        %s\\nprevious         %s\\nprevious tree    %s\\n"',
     '"base             %s\\nbase tree        %s\\naccepted         %s\\naccepted tree    %s\\n"', 1),
    ('for path in sorted(p for p in git_modes if p.startswith("fixtures/tiny-mlp/generated/")):',
     'for path in sorted(p for p in git_modes if p.startswith(("fixtures/tiny-mlp/generated/",\n'
     '                                                              "fixtures/n2-transport/generated/"))):', 1),
    ('"Fixture files at the candidate (git), SHA-256, size and mode. fixture.json is text and is included under "\n'
     '             "source/; the others are model assets or binary references and are left out of this package.\\n"',
     '"Fixture files at the candidate (git), SHA-256, size and mode. Text files (fixture.json, attempts.json) are "\n'
     '             "included under source/; model assets and binary vectors are left out of this package.\\n"', 1),
    ('src = N1 / "cache" / ("review-d-source-%s" % head[:12])', 'src = N1 / "cache" / ("review-n2-source-%s" % head[:12])', 1),
    ('    st.tree(N1 / "review-d-src", ".")', '    st.tree(N1 / "review-n2-src", ".")', 1),
    ('    st.tree(N1 / "evidence-d", "evidence")\n    st.tree(N1 / "tools" / "p2", "tools/p2")\n',
     '    st.tree(N1 / "evidence-n2", "evidence")\n    st.tree(N1 / "tools" / "p2", "tools/p2")\n'
     '    st.tree(N1 / "tools" / "p2-n2", "tools/p2-n2")\n', 1),
    ('    st.tree(N1 / "consumer-r1", "consumer-r1", exclude=CACHE_PARTS | {"out"})\n',
     '    st.tree(N1 / "consumer-r1", "consumer-r1", exclude=CACHE_PARTS | {"out"})\n'
     '    st.tree(N1 / "consumer-n2", "consumer-n2", exclude=CACHE_PARTS | {"out"})\n', 1),
    ('for f in ("gate.sh", "package_review_d.py"):', 'for f in ("gate.sh", "package_review_n2.py"):', 1),
    ('cfgs = sorted((root / "evidence").rglob("n1-live-config*.json"))',
     'cfgs = sorted((root / "evidence").rglob("n2-live-config*.json"))', 1),
    ('        same = bool(l1.get("jar_sha256")) and l1.get("jar_sha256") == jar_l2\n',
     '        l3v = r.parent / "L3" / "validate.stdout"\n'
     '        l3 = json.loads(l3v.read_text()) if l3v.is_file() else {}\n'
     '        jar_l3 = l3.get("jar_sha256") if l3.get("verdict") == "PASS" else None\n'
     '        same = bool(l1.get("jar_sha256")) and l1.get("jar_sha256") == jar_l2 == jar_l3\n', 1),
    ('        notes.append("run      %s outcome %r; L1 jar %s, L2 jar %s: %s" % (\n'
     '            r.parent.name, d.get("outcome"), str(l1.get("jar_sha256"))[:12], str(jar_l2)[:12],\n',
     '        notes.append("run      %s outcome %r; L1 jar %s, L2 jar %s, L3 jar %s: %s" % (\n'
     '            r.parent.name, d.get("outcome"), str(l1.get("jar_sha256"))[:12], str(jar_l2)[:12], str(jar_l3)[:12],\n', 1),
    ('dest = N1 / "cache" / ("review-d-extract-%s" % actual[:12])', 'dest = N1 / "cache" / ("review-n2-extract-%s" % actual[:12])', 1),
]


def main():
    text = open(os.path.join(TOOLS, "package_review_d.py"), encoding="utf-8").read()
    for old, new, count in SUBS:
        n = text.count(old)
        if n != count:
            sys.exit("%r occurs %d times, expected %d" % (old[:80], n, count))
        text = text.replace(old, new)
    fd = os.open(os.path.join(TOOLS, "package_review_n2.py"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o755)
    os.write(fd, text.encode())
    os.close(fd)
    print("wrote package_review_n2.py (%d substitutions)" % len(SUBS))


if __name__ == "__main__":
    main()
