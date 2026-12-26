#!/usr/bin/env python3
"""Derives tools/package_review_n2c.py (the N2 corrections review package) from the reviewed
tools/package_review_n2.py. Python 3.11+ standard library only.

    python3 -I derive_packager_n2c.py

Every change is an exact replacement that must match once; the result is written O_EXCL next to the source.
The package differs only in identity (name, patches against the reviewed N2 head and the accepted N1 head),
inputs (review-n2c-src, evidence-n2c, tools/p2-n2c and consumer-n2c beside the reviewed copies) and the replayed
evidence (the corrections' regressions added; the reviewed round's rows kept).
"""
import os
import sys

TOOLS = os.path.join(os.path.expanduser("~"), "DynamisNPU-N1", "tools")
SRC = os.path.join(TOOLS, "package_review_n2.py")
DST = os.path.join(TOOLS, "package_review_n2c.py")

EDITS = [
    ('"""Stage, sanitize, zip and check the N2 tensor transport review package (derived from package_review_d.py by\n'
     'p2-n2/derive_packager.py).',
     '"""Stage, sanitize, zip and check the N2 corrections review package (derived from package_review_n2.py by\n'
     'p2-n2c/derive_packager_n2c.py).', 1),
    ("    python3 -I package_review_n2.py build --head SHA --out DIR",
     "    python3 -I package_review_n2c.py build --head SHA --out DIR", 1),
    ("    python3 -I package_review_n2.py check --out DIR",
     "    python3 -I package_review_n2c.py check --out DIR", 1),
    ("Reads the private clone, review-n2-src/, evidence-n2/, tools/ (p2, p2-n2, race, gate.sh), consumer-r1/ and\n"
     "consumer-n2/.",
     "Reads the private clone, review-n2c-src/, evidence-n2c/, tools/ (p2, p2-n2, p2-n2c, race, gate.sh),\n"
     "consumer-r1/, consumer-n2/ and consumer-n2c/.", 1),
    ("Patches: incremental against the accepted N1 head ab54f855d0f9 and cumulative against the N1 base 5ff7e027602c;",
     "Patches: incremental against the reviewed N2 head 7614f88049f3 and cumulative against the accepted N1 head\n"
     "ab54f855d0f9;", 1),
    ('BASE = "5ff7e027602c3a53aa8eba943ef1df09641df5cc"\nPREVIOUS = "ab54f855d0f9ba4a03244e4c922891c670d4d907"\n'
     'NAME = "DynamisNPU-N2-tensor-transport-review"\nSTAGE_ROOT = N1 / "cache" / "review-n2-stage"\n'
     'INCREMENTAL = "incremental-vs-ab54f855d0f9"\nCUMULATIVE = "cumulative-vs-5ff7e027602c"',
     'BASE = "ab54f855d0f9ba4a03244e4c922891c670d4d907"\nPREVIOUS = "7614f88049f371b94684c141ab78aad43ec4de64"\n'
     'NAME = "DynamisNPU-N2-corrections-review"\nSTAGE_ROOT = N1 / "cache" / "review-n2c-stage"\n'
     'INCREMENTAL = "incremental-vs-7614f88049f3"\nCUMULATIVE = "cumulative-vs-ab54f855d0f9"', 1),
    ('             "base             %s\\nbase tree        %s\\naccepted         %s\\naccepted tree    %s\\n"',
     '             "accepted         %s\\naccepted tree    %s\\nreviewed         %s\\nreviewed tree    %s\\n"', 1),
    ('    st.tree(N1 / "review-n2-src", ".")', '    st.tree(N1 / "review-n2c-src", ".")', 1),
    ('" --asset-tree-sha256).\\n"', '" --asset-tree-sha256); this round\'s live config is under evidence/40-live.\\n"', 1),
    ('    src = N1 / "cache" / ("review-n2-source-%s" % head[:12])',
     '    src = N1 / "cache" / ("review-n2c-source-%s" % head[:12])', 1),
    ('    st.tree(N1 / "evidence-n2", "evidence")\n', '    st.tree(N1 / "evidence-n2c", "evidence")\n', 1),
    ('    st.tree(N1 / "tools" / "p2-n2", "tools/p2-n2")\n',
     '    st.tree(N1 / "tools" / "p2-n2", "tools/p2-n2")\n    st.tree(N1 / "tools" / "p2-n2c", "tools/p2-n2c")\n', 1),
    ('    st.tree(N1 / "consumer-n2", "consumer-n2", exclude=CACHE_PARTS | {"out"})\n',
     '    st.tree(N1 / "consumer-n2", "consumer-n2", exclude=CACHE_PARTS | {"out"})\n'
     '    st.tree(N1 / "consumer-n2c", "consumer-n2c", exclude=CACHE_PARTS | {"out"})\n', 1),
    ('    for f in ("gate.sh", "package_review_n2.py"):',
     '    for f in ("gate.sh", "package_review_n2.py", "package_review_n2c.py"):', 1),
    ('    dest = N1 / "cache" / ("review-n2-extract-%s" % actual[:12])',
     '    dest = N1 / "cache" / ("review-n2c-extract-%s" % actual[:12])', 1),
    # Replay: the corrections' regressions, from this candidate's L1.
    ('    ledger = [x for x in rows("n2-4-ledger-lifetimes.tsv") if x[0] == "ledger"]\n'
     '    note("ledger", len(ledger) == 6, "%d reconciled ledger entries recorded" % len(ledger))\n',
     '    ledger = [x for x in rows("n2-4-ledger-lifetimes.tsv") if x[0] == "ledger"]\n'
     '    note("ledger", len(ledger) == 6, "%d reconciled ledger entries recorded" % len(ledger))\n'
     '    # N2 corrections, finding A: every route x name case follows the rule (header row skipped).\n'
     '    r = [x for x in rows("n2c-binding-identity.tsv") if x[0] != "route"]\n'
     '    cases = [x for x in r if x[0] not in ("ledger attribution", "openSession(String)")]\n'
     '    fn = [x for x in r if x[0] == "openSession(String)"]\n'
     '    note("function-selection", len(fn) == 7 and all(x[4] == "NOT_FOUND" for x in fn), "%d function names, all "\n'
     '         "NOT_FOUND: %s" % (len(fn), all(x[4] == "NOT_FOUND" for x in fn)))\n'
     '    off = [x[0] + " " + x[1] for x in cases if x[3] != x[4] or "CHANGED" in x[7] or x[9] == "WRITTEN"\n'
     '           or "CHARGED" in x[10] or "MISATTRIBUTED" in x[10] or (x[4] != "OK" and x[11] != "OK")\n'
     '           or (x[4] != "OK" and (x[5] != "[0, 0, 0]" or x[6] != "[0, 0]"))]\n'
     '    note("binding-identity", len(cases) == 5 * 24 and not off, "%d route x name rows, %d off the rule %s" % (\n'
     '        len(cases), len(off), off[:3]))\n'
     '    # N2 corrections, finding B: deterministic stops (header skipped) and the randomized race.\n'
     '    r = [x for x in rows("n2c-interrupted-copies.tsv") if x[0] != "direction"]\n'
     '    off = [x[0] + " " + x[1] + " k=" + x[2] for x in r if x[5] != "true" or x[7] != "true" or x[8] != "true"\n'
     '           or x[13] != "OK"\n'
     '           or "CLEARED" in x[12] or x[12] == "SET"]\n'
     '    note("interrupted-copies", len(r) == 20 and not off, "%d stops and controls, %d off %s" % (len(r), len(off),\n'
     '                                                                                          off[:3]))\n'
     '    r = rows("n2c-reproductions.tsv")\n'
     '    a = [x for x in r if x[0] == "A"]\n'
     '    b = [x for x in r if x[0] == "B"]\n'
     '    note("reproductions", len(a) == 5 and all(x[3] == "INVALID_ARGUMENT" for x in a) and len(b) == 1\n'
     '         and "ledger mismatches 0" in b[0][6] and "other defects 0" in b[0][7],\n'
     '         "A outcomes %s; B %s" % ([x[3] for x in a], b[0][2:8] if b else None))\n', 1),
    ('    notices = live / "N2-live-notices.jsonl"', '    notices = live / "N2c-live-notices.jsonl"', 1),
]


def main():
    src = open(SRC, encoding="utf-8").read()
    out = src
    for old, new, count in EDITS:
        n = out.count(old)
        if n != count:
            sys.exit("edit expected %d match(es), found %d: %r" % (count, n, old[:90]))
        out = out.replace(old, new)
    fd = os.open(DST, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o755)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(out)
    print("wrote %s (%d edits)" % (DST, len(EDITS)))


if __name__ == "__main__":
    main()
