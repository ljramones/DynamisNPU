#!/usr/bin/env python3
"""DynamisNPU N0.4-R2C (study N04-R2C-1): offline analysis of the 180 s all-process Core AI recordings.

    python3 -I -B r2c_trace_analyze.py analyze --run RUN_DIR --plan PLAN --out NEW.json [--numeric NUMERIC.json]
                                               [--tables NEW_DIR]
    python3 -I -B r2c_trace_analyze.py r2b-compat --run R2B_RUN_DIR --plan R2B_PLAN --out NEW.json [--tables NEW_DIR]

R2C derivation: this file is the R2B analyzer (tools/r2b_trace_analyze.py of N0.4-R2B-1) with counted exact edits
made by private/make_analyzer_r2c.py (record: offline/analyzer-derivation.json) and an appended R2C block. R2C
additions:
* r2c_specs: the 14-recording plan with per-profile control rule ('whole' = the R2B shifted-control rule, D <= 7 s;
  'compact' = R2C-3 packed matched controls of the active sub-windows, separated by compact_separation_s, D <= 14 s,
  packed span <= compact_max_span_s).
* Harness reports of both schemas (R2C-1 runs the original r2b-harness); R2C segments are the prediction
  sub-windows and a second function load (phase load_function_2) is a load sub-window.
* ANE label classes (plan analysis.ane_labels): exactly 'Neural Engine Prediction' = prediction, 'Neural Engine
  Compile*' = compile, 'Neural Engine Load*' = load, any other label = other (label text never written).
* Per-call layer: the PID's Function Execute pairs mapped one-to-one to the harness calls by order when the counts
  agree (a failed call may add one trailing pair) and every FE begin lies within map_tolerance_ms of the call's
  mapped begin after removing the process's median offset (the per-recording clock alignment carries a residual of
  a few ms, so the gate is on the relative timing); per call: contained and partial prediction rows, compile, load
  and other ANE overlaps, own-PID Metal rows (joined by PID), MPS rows (joined by time), class ANE-only / GPU-only /
  both / neither (unmapped calls are missing evidence; a missing device table gives 'unavailable'), and the call's
  FE window translated by its sub-window's C- and C+ shift (chance hits; null when that control is invalid).
* Summaries: bins for 86-call profiles, R2C-2 epochs, R2C-3 gaps, R2C-4 sizes; per-process records only (no test
  treats calls as independent replications); O-codes only for a profile with four preferred processes (R2C-1).
* r2b-compat replays the R2B run and must reproduce its per-call facts (335/344, the nine calls without a
  contained prediction, the bins).

The R2B description follows.


Adapted from the R2A analyzer r2a_trace_analyze.py (sha256 a4839eb9d252cfef9027f75180cef5b1ef80e3da5fb11eff36781b68f3ccdc05):
the stream parser (scan_table, id/ref de-duplication, backtrace columns skipped), the cell helpers, scan_toc,
scan_processes, item_failed, the critical-export assessment, the seal-manifest check and the T-2/T-3 marker alignment
are carried over; everything else is new or generalized. Protocol diff: offline/r2b-analyzer-protocol-diff.md.

Per recording N (runs/<RUN>/block-N, its own t0 and its own trace clock; clocks are never combined):
* Usability: recording started with t0, recorder exit 0, no save hard stop, no early exit; TOC readable with run 1, data
  tables and end reason 'Time limit reached'; every critical export of the plan complete and schema-valid (zero rows is
  observed absence, a missing/partial/failed export is not evidence); markers MA/MB ran; T-2 alignment on time-profile
  (offset c = mean of the four marker edges, residual <= delta) and T-3 (own samples inside the once-padded windows).
* Process mapping: every slot PID listed in processes.xml (an unlisted PID invalidates that slot's window only).
* Per slot (trace-native, no delta): the PID's own Core AI DefaultProfiler signposts; Function Execute (FE) and
  Inference Function Load (IFL) Begin/End pairs by (identifier, name); counts, unpaired and late rows. Device rows:
  ANE intervals (ane-hw-intervals, no process column), MPSGraph hardware intervals (mps-hw-intervals rows without a PID
  or with the slot PID), process-attributed Metal GPU rows (metal-gpu-intervals rows whose process column is the slot
  PID). Each device relation: 'full containment' (every FE-overlapping row lies inside an FE pair), 'partial overlap',
  'load-only' (only inside the IFL pairs or the load/create phases), 'process window only', 'none'.
* Harness/control report windows (CLOCK_UPTIME_RAW ns) are mapped to the trace clock with the recording's own offset
  (trace = uptime - t0 - c) and padded once by delta; delta is applied only to such mapped windows.
* Principal shifted controls (plan principal_timing.controls): for every sub-window (load, first prediction, each
  burst) C- = shifted by -(guard_lead_s + control_margin_s + D) and C+ = shifted by +(D + control_margin_s), D = the
  observed launch-to-exit duration; a control is invalid when D > process_window_budget_s or when the padded control
  positively overlaps any padded process window, marker, guard exclusion [at - guard_lead_s, at] (and the actual guard
  window), padded idle window or another process's control, or leaves the continuous recording.
* Idle windows padded once by delta; invalid when a padded process or marker window overlaps them; background rate =
  ANE intervals overlapping / padded idle seconds. Startup [0, first idle start] and trailing [MB end, end] reported only.
* Control recordings (1 and 8): per CTL-B burst the expected window, detected (an ANE interval overlapping it), misses,
  interval lengths; unrelated hits split into CPU-matched CTL-A burst windows, idle windows, load phases, other process
  time and elsewhere; background rate; sensitivity by burst size across both recordings (bracketing).
Verdicts (separate, plan 'verdicts'): numerical correctness (carried from --numeric, never evaluated here), trace
completeness, detector sensitivity, GPU participation, temporal ANE association, direct attribution. Fixtures with two
preferred processes reach at most an exploratory replicated association; a fixture with four preferred processes gets
an R2A-equivalent O-code (O-8 > O-2 > O-4 > O-5 > O-9 > O-3; O-6/O-7 in parallel) only when every validity and control
rule holds, else a descriptive verdict. Never infers device share from durations, never uses numerical differences as
device evidence, never assumes GPU and ANE are mutually exclusive; O-6 needs a documented invocation-to-device link.

Hygiene: only rows of our own PIDs are kept from process-bearing tables; other processes' names, labels and arguments
are never written; a final scrub removes any home-directory path; NEW.json is written with O_EXCL; standard library only.
Exit codes: 0 normal; 2 --out exists; 3 unreadable inputs; 4 analyzer defect.
"""
import argparse
import bisect
import glob
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

TOOL = "r2c_trace_analyze"
OUT_SCHEMA = "dynamisnpu-r2c-analysis/1"
DERIVED_FROM_R2B_SHA256 = "91fa1cfea7303bd0cd5246b616aa10cf2e3d90ffd3dda6177de905a02c1818b3"
DERIVED_FROM_SHA256 = "a4839eb9d252cfef9027f75180cef5b1ef80e3da5fb11eff36781b68f3ccdc05"
HEAVY_TYPES = {"tagged-backtrace", "kperf-bt", "text-backtrace", "backtrace", "return-location", "callstack",
               "user-callstack", "kernel-callstack"}
SAMPLER_SCHEMAS = ("time-profile", "time-sample")
GPU_SCHEMAS = ("metal-gpu-intervals", "mps-hw-intervals")
NEVER_SCHEMAS = {"ProcessCPUUsage", "ThreadCPUUsage"}
CORE_SUBSYSTEM = "com.apple.coreai"
CORE_CATEGORY = "DefaultProfiler"
FE_EVENT = "Function Execute"
IFL_EVENT = "Inference Function Load"
END_REASON_OK = "Time limit reached"
HARNESS_SCHEMA = "dynamisnpu-r2b-harness-report/1"
HARNESS_SCHEMA_R2C = "dynamisnpu-r2c-harness-report/1"
HARNESS_SCHEMAS = (HARNESS_SCHEMA, HARNESS_SCHEMA_R2C)
CONTROL_SCHEMA = "dynamisnpu-r2b-control-report/1"
CONTROL_POLICY = {"CTL-B": "core-ai-dispatch-npu", "CTL-A": "litert-cpu"}
MAX_DETAIL = 5000
REQUIRED_COLUMNS = {"ane-hw-intervals": [("start",), ("duration",), ("event-label",)],
                    "os-signpost": [("time",), ("process", "thread"), ("event-type",), ("identifier",), ("name",),
                                    ("subsystem",), ("category",), ("message",)],
                    "time-profile": [("time",), ("process", "thread")],
                    "metal-gpu-intervals": [("start",), ("duration",), ("channel-name",), ("process",)],
                    "mps-hw-intervals": [("start",), ("duration",)]}
S = 10 ** 9


# ----------------------------------------------------------------------------------------------- parsing (from R2A)
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def scan_table(path, choose, max_pre_schema=4000):
    """Stream one xctrace export. choose(schema, mnemonics, types) returns a row callback or None (schema only).

    Each cell is resolved to a compact tuple (tag, text, fmt, pid) where pid is the first pid found in the cell's
    subtree (a ref reuses the earlier element with that id). Cells in backtrace columns are not resolved."""
    info = {"schema": None, "columns": [], "rows": 0, "ref_misses": 0, "parse_error": None, "complete": False,
            "parsed": "none"}
    ids, infos = {}, {}
    depth, row_depth, col, skip = 0, None, -1, False
    node, cb, heavy = None, None, set()
    seen = 0
    with open(path, "rb") as f:
        try:
            for ev, el in ET.iterparse(f, events=("start", "end")):
                if ev == "start":
                    depth += 1
                    seen += 1
                    if row_depth is None:
                        if el.tag == "row":
                            if cb is None:
                                info["parsed"] = "no-schema" if info["schema"] is None else "schema-only"
                                return info
                            row_depth = depth
                            col = -1
                        elif el.tag == "node" and node is None:
                            node = el
                        elif info["schema"] is None and seen > max_pre_schema:
                            info["parsed"] = "no-schema"
                            return info
                    elif depth == row_depth + 1:
                        col += 1
                        skip = col in heavy
                    continue
                tag = el.tag
                if row_depth is not None:
                    if depth == row_depth:
                        cells = [infos.pop(id(c), None) for c in el]
                        info["rows"] += 1
                        cb(cells)
                        el.clear()
                        if node is not None:
                            node.clear()
                        row_depth = None
                    elif not skip:
                        ref = el.get("ref")
                        if ref is not None:
                            v = ids.get(ref)
                            if v is None:
                                info["ref_misses"] += 1
                                v = (tag, None, None, None)
                        else:
                            kids = [infos.pop(id(c), None) for c in el]
                            text = (el.text or "").strip() if len(el) == 0 else None
                            pid = None
                            if tag == "pid":
                                try:
                                    pid = int(text)
                                except (TypeError, ValueError):
                                    pid = None
                            else:
                                for k in kids:
                                    if k is not None and k[3] is not None:
                                        pid = k[3]
                                        break
                            v = (tag, text, el.get("fmt"), pid)
                            i = el.get("id")
                            if i is not None:
                                ids[i] = v
                        infos[id(el)] = v
                    depth -= 1
                    continue
                if tag == "schema" and info["schema"] is None:
                    info["schema"] = el.get("name")
                    cols = el.findall("col")
                    mn = [c.findtext("mnemonic") or "" for c in cols]
                    ty = [c.findtext("engineering-type") or "" for c in cols]
                    info["columns"] = mn
                    heavy = {i for i, t in enumerate(ty) if t in HEAVY_TYPES}
                    cb = choose(info["schema"], mn, ty)
                    if cb is None:
                        info["parsed"] = "schema-only"
                        return info
                depth -= 1
            info["complete"] = True
            info["parsed"] = "full" if cb is not None else ("no-schema" if info["schema"] is None else "schema-only")
        except ET.ParseError as e:
            info["parse_error"] = str(e)[:200]
            info["parsed"] = "partial" if cb is not None else "error"
    return info


def colidx(mn, name):
    try:
        return mn.index(name)
    except ValueError:
        return None


def cell_int(cells, i):
    if i is None or i >= len(cells) or cells[i] is None or cells[i][1] is None:
        return None
    try:
        return int(cells[i][1])
    except ValueError:
        return None


def cell_str(cells, i):
    if i is None or i >= len(cells) or cells[i] is None:
        return ""
    v = cells[i]
    return (v[2] if v[2] is not None else (v[1] or "")) or ""


def row_pid(cells, i_proc, i_thread):
    for i in (i_proc, i_thread):
        if i is not None and i < len(cells) and cells[i] is not None and cells[i][3] is not None:
            return cells[i][3]
    return None


# ------------------------------------------------------------------------------------------------- interval helpers
def ov(a0, a1, b0, b1):
    """Closed-interval intersection length (>= 0) or None when disjoint."""
    lo, hi = max(a0, b0), min(a1, b1)
    return hi - lo if hi >= lo else None


def pos_ov(a0, a1, b0, b1):
    """Positive-length overlap (touching at an instant is not an overlap)."""
    return min(a1, b1) - max(a0, b0) > 0


def ns_s(x):
    return None if x is None else round(x / 1e9, 9)


def iv_s(iv):
    return None if iv is None else [ns_s(iv[0]), ns_s(iv[1])]


def s_ns(x):
    return int(round(float(x) * 1e9))


class IvIndex:
    """Closed intervals sorted by start with a prefix maximum of ends: hits(s, e) returns every overlapping one."""

    def __init__(self, ivs):
        self.ivs = sorted((int(a), int(b)) for a, b in ivs)
        self.begins = [a for a, _ in self.ivs]
        self.pmax = []
        m = None
        for _, b in self.ivs:
            m = b if (m is None or b > m) else m
            self.pmax.append(m)

    def hits(self, s, e):
        i = bisect.bisect_right(self.begins, e) - 1
        out = []
        while i >= 0 and self.pmax[i] >= s:
            a, b = self.ivs[i]
            if b >= s:
                out.append((a, b))
            i -= 1
        return out


def len_stats(durs_ns):
    if not durs_ns:
        return {"n": 0}
    d = sorted(durs_ns)
    n = len(d)
    med = d[n // 2] if n % 2 else (d[n // 2 - 1] + d[n // 2]) / 2
    return {"n": n, "min_ms": d[0] / 1e6, "median_ms": med / 1e6, "max_ms": d[-1] / 1e6, "sum_ms": sum(d) / 1e6}


# --------------------------------------------------------------------------------------------------------- inputs
def load_json(p):
    with open(p) as f:
        return json.load(f)


def clocks_rel(cl, t0):
    if not isinstance(cl, dict) or cl.get("uptime_raw_ns") is None or t0 is None:
        return None
    return int(cl["uptime_raw_ns"]) - int(t0)


def phase_iv(v):
    """[begin_ns, end_ns] or {"begin_ns", "end_ns"} -> (b, e) ints, or None."""
    try:
        if isinstance(v, (list, tuple)) and len(v) == 2 and v[0] is not None and v[1] is not None:
            return int(v[0]), int(v[1])
        if isinstance(v, dict) and v.get("begin_ns") is not None and v.get("end_ns") is not None:
            return int(v["begin_ns"]), int(v["end_ns"])
    except (TypeError, ValueError):
        return None
    return None


def export_items_by_file(dr):
    out = {}
    for it in ((dr.get("exports") or {}).get("items") or []):
        if not isinstance(it, dict):
            continue
        f = it.get("file")
        if f:
            out[os.path.basename(str(f))] = it
    return out


def scan_toc(path):
    """TOC: readable, run 1 present, data tables listed. Writes only table schema names and counts."""
    res = {"present": os.path.exists(path), "readable": False, "run_numbers": [], "run1": False, "data_tables": 0,
           "schemas": {}, "end_reason": None, "duration_s": None, "parse_error": None, "status": "missing",
           "table_index": {}}
    if not res["present"]:
        return res
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as e:
        res["parse_error"] = str(e)[:200]
        res["status"] = "unreadable"
        return res
    if root.tag != "trace-toc":
        res["status"] = "schema-invalid"
        return res
    res["readable"] = True
    for run in root.findall("run"):
        res["run_numbers"].append(run.get("number"))
        if run.get("number") != "1":
            continue
        res["run1"] = True
        tabs = run.findall("data/table")
        res["data_tables"] = len(tabs)
        for i, t in enumerate(tabs, 1):
            k = t.get("schema") or "?"
            if k == "os-signpost" and t.get("category"):
                k = "os-signpost-" + t.get("category")
            res["schemas"][k] = res["schemas"].get(k, 0) + 1
            res["table_index"][str(i)] = k
        res["end_reason"] = run.findtext("info/summary/end-reason")
        d = run.findtext("info/summary/duration")
        try:
            res["duration_s"] = float(d) if d else None
        except ValueError:
            res["duration_s"] = None
    res["status"] = "ok" if (res["run1"] and res["data_tables"] > 0) else "no run 1 with data tables"
    return res


def scan_processes(path, want):
    """Processes export: complete XML with a <processes> element; which of our pids it lists (never names)."""
    res = {"present": os.path.exists(path), "complete": False, "processes_element": False, "process_rows": 0,
           "parse_error": None, "listed": {}}
    if not res["present"]:
        return res
    found = set()
    try:
        with open(path, "rb") as f:
            for ev, el in ET.iterparse(f, events=("end",)):
                if el.tag == "process":
                    res["process_rows"] += 1
                    try:
                        pid = int(el.get("pid"))
                    except (TypeError, ValueError):
                        pid = None
                    if pid in want:
                        found.add(pid)
                    el.clear()
                elif el.tag == "processes":
                    res["processes_element"] = True
                    el.clear()
        res["complete"] = True
    except ET.ParseError as e:
        res["parse_error"] = str(e)[:200]
    except OSError as e:
        res["parse_error"] = "unreadable: " + str(e)[:160]
    res["listed"] = {str(p): (p in found) for p in sorted(want)}
    return res


def item_failed(it):
    if not it:
        return None
    why = []
    if it.get("rc") not in (0, None):
        why.append("rc %s" % it.get("rc"))
    if it.get("exported") is False:
        why.append("not exported")
    if it.get("timed_out"):
        why.append("timed out")
    if it.get("complete") is False:
        why.append("driver: incomplete")
    if it.get("schema_ok") is False:
        why.append("driver: schema not ok")
    return ("; ".join(why) + ((" (" + str(it.get("reason"))[:120] + ")") if it.get("reason") else "")) if why else None


def is_dp_file(fname, it):
    attrs = (it or {}).get("attrs") if isinstance((it or {}).get("attrs"), dict) else {}
    return CORE_CATEGORY in fname or (attrs or {}).get("category") == CORE_CATEGORY or \
        CORE_CATEGORY in str((it or {}).get("name") or "")


def assess_critical(base, dr, infos, proc_scan, toc, keys):
    """Status of each critical export: complete (rows, zero allowed) / missing / partial / unreadable /
    schema-invalid / export-failed. Only 'complete' is evidence."""
    items = [it for it in ((dr.get("exports") or {}).get("items") or []) if isinstance(it, dict)]
    exp = os.path.join(base, "export")
    res = {}

    def item_match(key, it):
        sch, name, f = it.get("schema"), str(it.get("name") or ""), os.path.basename(str(it.get("file") or ""))
        cat = (it.get("attrs") or {}).get("category") if isinstance(it.get("attrs"), dict) else None
        if key == "processes":
            return name == "processes" or f == "processes.xml"
        if key == "toc":
            return name == "toc" or f == "toc.xml"
        if key == "os-signpost-DefaultProfiler":
            return sch == "os-signpost" and (cat == CORE_CATEGORY or CORE_CATEGORY in name or CORE_CATEGORY in f)
        return sch == key or name == key

    for key in keys:
        its = [it for it in items if item_match(key, it)]
        e = {"files": [], "driver_items": len(its), "status": None, "rows": None, "reasons": []}
        for it in its:
            fw = item_failed(it)
            if fw:
                e["reasons"].append("driver export item %s: %s" % (it.get("name") or it.get("file"), fw))
            if str(it.get("reason") or "").startswith("not listed"):
                e["reasons"].append("not listed in the TOC (driver)")
        if key == "toc":
            e["files"] = ["toc.xml"]
            e["status"] = {"ok": "complete", "missing": "missing", "unreadable": "unreadable"}.get(
                toc["status"], "schema-invalid")
            if e["status"] != "complete":
                e["reasons"].append("TOC %s" % toc["status"])
        elif key == "processes":
            e["files"] = ["processes.xml"]
            if not proc_scan.get("present"):
                e["status"] = "missing"
                e["reasons"].append("no export file")
            elif not proc_scan.get("complete"):
                e["status"] = "partial" if proc_scan.get("processes_element") or proc_scan.get("process_rows") else \
                    "unreadable"
                e["reasons"].append("processes XML not complete: %s" % proc_scan.get("parse_error"))
            elif not proc_scan.get("processes_element"):
                e["status"] = "schema-invalid"
                e["reasons"].append("no <processes> element")
            else:
                e["status"] = "complete"
                e["rows"] = proc_scan.get("process_rows")
        else:
            files = set(os.path.basename(str(it["file"])) for it in its if it.get("file"))
            for fn, info in infos.items():
                if key == "os-signpost-DefaultProfiler":
                    if "os-signpost" in fn and CORE_CATEGORY in fn:
                        files.add(fn)
                elif info.get("schema") == key or re.search(r"-%s(-|\.xml$)" % re.escape(key), fn):
                    files.add(fn)
            e["files"] = sorted(files)
            present = [f for f in sorted(files) if os.path.exists(os.path.join(exp, f))]
            sts, rows = [], 0
            want_schema = "os-signpost" if key == "os-signpost-DefaultProfiler" else key
            for f in present:
                info = infos.get(f)
                if info is None:
                    sts.append("unreadable")
                    e["reasons"].append("%s not scanned" % f)
                    continue
                if info.get("parse_error"):
                    sts.append("partial" if info.get("schema") else "unreadable")
                    e["reasons"].append("%s: %s" % (f, info["parse_error"][:120]))
                    continue
                if info.get("schema") != want_schema:
                    sts.append("schema-invalid")
                    e["reasons"].append("%s: schema %s, expected %s" % (f, info.get("schema"), want_schema))
                    continue
                cols = info.get("columns") or []
                miss = [alt[0] for alt in REQUIRED_COLUMNS.get(want_schema, []) if not any(a in cols for a in alt)]
                if miss:
                    sts.append("schema-invalid")
                    e["reasons"].append("%s: required column(s) missing: %s" % (f, ",".join(miss)))
                    continue
                if not info.get("complete") or info.get("ref_misses"):
                    sts.append("partial")
                    e["reasons"].append("%s: not parsed completely (ref misses %s)" % (f, info.get("ref_misses")))
                    continue
                sts.append("complete")
                rows += info.get("rows") or 0
            order = ["unreadable", "partial", "schema-invalid", "complete"]
            e["status"] = min(sts, key=order.index) if sts else "missing"
            if e["status"] == "missing":
                e["reasons"].append("no export file")
            if e["status"] == "complete":
                e["rows"] = rows
        if e["status"] == "complete" and any(item_failed(it) for it in its):
            e["status"] = "export-failed"
        e["evidence"] = e["status"] == "complete"
        res[key] = e
    return res


def verify_manifest(base):
    """Seal manifest (block-manifest.json): compare sha256 of the files the analyzer reads. Reported, never gating."""
    p = os.path.join(base, "block-manifest.json")
    res = {"present": os.path.exists(p), "checked": 0, "mismatches": [], "not_listed": []}
    if not res["present"]:
        return res
    try:
        m = load_json(p)
    except (OSError, ValueError) as e:
        res["format"] = "unreadable: %s" % str(e)[:80]
        return res
    entries = {}
    src = m.get("files") if isinstance(m, dict) and "files" in m else m
    if isinstance(src, list):
        for x in src:
            if isinstance(x, dict):
                k = x.get("path") or x.get("file") or x.get("name") or x.get("rel")
                if k:
                    entries[os.path.normpath(str(k).lstrip("./"))] = x.get("sha256")
    elif isinstance(src, dict):
        for k, v in src.items():
            entries[os.path.normpath(str(k).lstrip("./"))] = v.get("sha256") if isinstance(v, dict) else v
    reads = sorted(glob.glob(os.path.join(base, "export", "*.xml")) +
                   glob.glob(os.path.join(base, "slots", "*", "record.json")) +
                   glob.glob(os.path.join(base, "slots", "*", "out", "*-report.json")))
    for fp in reads:
        rel = os.path.relpath(fp, base)
        if not entries.get(rel):
            res["not_listed"].append(rel)
            continue
        res["checked"] += 1
        if sha256_file(fp) != entries[rel]:
            res["mismatches"].append(rel)
    return res


# -------------------------------------------------------------------------------------------------------- signposts
def pair_events(rows, event):
    """Begin/End pairs of one Core AI event for one PID (rows sorted by time). A Begin whose message starts with
    'eventId: <event>' opens (identifier, name); the next End with the same key closes it. A second Begin on an open
    key leaves the earlier one unpaired; an End naming the event with no open Begin is unpaired."""
    pref = "eventId: " + event
    open_, pairs = {}, []
    res = {"begins": 0, "ends_naming_event": 0, "pairs": 0, "unpaired_begins": 0, "unpaired_ends": 0,
           "ends_closed_by_identifier_only": 0, "bad_order": 0}
    for r in rows:
        key = (r["ident"], r["name"])
        if r["type"] == "Begin" and r["msg"].startswith(pref):
            res["begins"] += 1
            if key in open_:
                res["unpaired_begins"] += 1
            open_[key] = r
        elif r["type"] == "End":
            names = r["msg"].startswith(pref)
            if names:
                res["ends_naming_event"] += 1
            if key in open_:
                b = open_.pop(key)
                if not names:
                    res["ends_closed_by_identifier_only"] += 1
                if b["t"] is None or r["t"] is None or r["t"] < b["t"]:
                    res["bad_order"] += 1
                    continue
                pairs.append((b["t"], r["t"]))
            elif names:
                res["unpaired_ends"] += 1
    res["unpaired_begins"] += len(open_)
    pairs.sort()
    res["pairs"] = len(pairs)
    return res, pairs


# ---------------------------------------------------------------------------------------------- device relations
def relate_rows(rows, fe_idx, load_ivs, win):
    """rows: dicts with s, e (trace ns). Trace-native relation to the FE pairs (no delta); load = IFL pairs or the
    mapped padded load phase; win = the padded process window (mapped)."""
    c = {"rows": len(rows), "overlap_fe": 0, "contained_fe": 0, "partial_fe": 0, "spanning_several_fe": 0,
         "load": 0, "other_in_window": 0, "in_process_window": 0}
    for r in rows:
        inw = win is not None and ov(r["s"], r["e"], win[0], win[1]) is not None
        if inw:
            c["in_process_window"] += 1
        h = fe_idx.hits(r["s"], r["e"]) if fe_idx is not None else []
        if h:
            c["overlap_fe"] += 1
            if any(a <= r["s"] and r["e"] <= b for a, b in h):
                c["contained_fe"] += 1
            else:
                c["partial_fe"] += 1
            if len(h) > 1:
                c["spanning_several_fe"] += 1
            r.setdefault("rel", "fe")
            continue
        if not inw:
            continue
        if any(ov(r["s"], r["e"], a, b) is not None for a, b in load_ivs):
            c["load"] += 1
        else:
            c["other_in_window"] += 1
    if c["overlap_fe"]:
        c["relation"] = "full containment" if c["partial_fe"] == 0 else "partial overlap"
    elif c["load"] and not c["other_in_window"]:
        c["relation"] = "load-only"
    elif c["other_in_window"]:
        c["relation"] = "process window only"
    else:
        c["relation"] = "none"
    return c


def in_ivs(rows, ivs):
    return sum(1 for r in rows if any(ov(r["s"], r["e"], a, b) is not None for a, b in ivs))


# ---------------------------------------------------------------------------------------------- recording specs
def r2b_specs(plan):
    rec = plan["recording"]
    pt, ct = plan["principal_timing"], plan["control_timing"]
    arms = plan.get("arms") or {}
    P = {"mode": "r2b", "delta_ns": int(round(float(plan["delta_ms"]) * 1e6)), "delta_ms": plan["delta_ms"],
         "guard_lead_s": float(rec["guard_lead_s"]), "margin_s": float(pt["control_margin_s"]),
         "jitter_s": float(rec.get("jitter_allow_s", 0.25)), "time_limit_s": float(rec["time_limit_s"]),
         "critical": list(plan["critical_exports"]), "end_reason_gating": True,
         "fixture_bursts": list((plan.get("fixture_process_protocol") or {}).get("bursts") or []),
         "control_bursts": [b[0] for b in (plan.get("control_process_protocol") or {}).get("bursts") or []],
         "map_tol_ns": int(round(float((plan.get("analysis") or {}).get("map_tolerance_ms", 5)) * 1e6)),
         "compact_max_span_s": 1.0, "bracket": ("1", "8")}
    specs, idx = [], 0
    for r in plan["recordings"]:
        kind = r["kind"]
        tim = pt if kind == "principal" else ct
        slots = []
        for sid, fx, arm, at in r["slots"]:
            idx += 1
            if kind == "principal":
                pol = (arms.get(arm) or {}).get("policy")
            else:
                pol = CONTROL_POLICY.get(fx)
            slots.append({"slot": sid, "fixture": fx, "arm": arm, "at_s": float(at), "index": idx, "policy": pol,
                          "kind": kind, "rule": "whole", "design": "R2B",
                          "budget_s": float(pt["process_window_budget_s"]) if kind == "principal" else None,
                          "calls_planned": (plan.get("fixture_process_protocol") or {}).get("max_calls")
                          if kind == "principal" else None})
        idle = [(n, float(a), float(b)) for n, a, b in tim["idle_windows"]]
        specs.append({"rec": int(r["rec"]), "kind": kind, "dir": "block-%d" % int(r["rec"]), "slots": slots,
                      "idle": idle, "startup_end_s": min(a for _, a, _ in idle),
                      "markers": [(n, float(a)) for n, a in rec["markers"]],
                      "marker_len_s": float(rec["marker_length_s"]),
                      "report": "harness" if kind == "principal" else "control",
                      "budget_s": float(pt["process_window_budget_s"] if kind == "principal"
                                        else ct["process_deadline_s"]),
                      "shifted_controls": kind == "principal", "slot_at_s": list(tim["slot_at_s"])})
    return specs, P


def r2a_specs(plan):
    P = {"mode": "r2a-compat", "delta_ns": int(round(float(plan["delta_ms"]) * 1e6)), "delta_ms": plan["delta_ms"],
         "guard_lead_s": float(plan["guard_lead_s"]), "margin_s": 0.25,
         "jitter_s": float(plan.get("launch_jitter_allow_s", 0.25)), "time_limit_s": float(plan["T_rec_s"]),
         "critical": list(plan["critical_exports"]), "end_reason_gating": True, "fixture_bursts": [],
         "control_bursts": []}
    idle = [(x["name"], float(x["rel_s"][0]), float(x["rel_s"][1])) for x in plan["idle_windows"] if x.get("scored")]
    specs = []
    for blk in plan["blocks"]:
        slots = [{"slot": s["slot"], "fixture": "R2A", "arm": s["arm"], "at_s": float(s["at_s"]), "index": s["index"],
                  "policy": s.get("policy"), "kind": "principal"} for s in sorted(blk["slots"], key=lambda x: x["index"])]
        specs.append({"rec": int(blk["block"]), "kind": "r2a", "dir": "block-%d" % int(blk["block"]), "slots": slots,
                      "idle": idle, "startup_end_s": float(plan["startup_s"][1]),
                      "markers": [(m["name"], float(m["at_s"])) for m in plan["markers"]],
                      "marker_len_s": float(plan["marker_s"]), "report": None, "budget_s": 7.0,
                      "shifted_controls": True, "slot_at_s": [s["at_s"] for s in slots]})
    return specs, P


# --------------------------------------------------------------------------------------------------- slot inputs
def load_slot_records(bdir, spec, notes):
    recs = {}
    for rp in sorted(glob.glob(os.path.join(bdir, "slots", "*", "record.json"))):
        d = os.path.basename(os.path.dirname(rp))
        try:
            r = load_json(rp)
            if not isinstance(r, dict):
                raise ValueError("not an object")
        except (OSError, ValueError) as e:
            notes.append("unreadable slot record %s: %s" % (os.path.relpath(rp, bdir), str(e)[:80]))
            continue
        name = r.get("slot") or d.split("-", 1)[-1]
        if name in recs:
            notes.append("duplicate slot record for %s" % name)
        recs[name] = (r, d)
    planned = {s["slot"] for s in spec["slots"]}
    extra = sorted(set(recs) - planned)
    if extra:
        notes.append("slot records not in this recording's plan ignored: %s" % ", ".join(map(str, extra)))
    return recs


def load_report(bdir, slot_dir, rec, kind, pid, notes):
    """Harness or control report of one slot; returns (report or None, status dict)."""
    fname = "harness-report.json" if kind == "harness" else "control-report.json"
    want = HARNESS_SCHEMAS if kind == "harness" else (CONTROL_SCHEMA,)
    p = os.path.join(bdir, "slots", slot_dir, "out", fname)
    st = {"file": fname, "present": os.path.exists(p), "usable": False, "reasons": []}
    if not st["present"]:
        st["reasons"].append("report absent")
        return None, st
    try:
        rep = load_json(p)
        if not isinstance(rep, dict):
            raise ValueError("not an object")
    except (OSError, ValueError) as e:
        st["reasons"].append("unreadable: %s" % str(e)[:80])
        return None, st
    st["sha256"] = sha256_file(p)
    fe = ((rec or {}).get("files") or {}).get(fname)
    if isinstance(fe, dict) and fe.get("sha256"):
        st["record_sha256_matches"] = fe["sha256"] == st["sha256"]
        if not st["record_sha256_matches"]:
            notes.append("%s %s differs from the digest in record.json" % (slot_dir, fname))
    st["schema"] = rep.get("schema")
    st["status"] = rep.get("status")
    if rep.get("schema") not in want:
        st["reasons"].append("schema %r, expected one of %s" % (rep.get("schema"), ", ".join(want)))
    if pid is not None and rep.get("pid") is not None and int(rep["pid"]) != int(pid):
        st["reasons"].append("report pid %s differs from record pid %s" % (rep.get("pid"), pid))
    st["usable"] = not st["reasons"]
    return (rep if st["usable"] else None), st


def report_subwindows(rep, kind):
    """Sub-windows on the uptime clock: [{name, kind, b, e, ...}] plus phases and call list."""
    subs, phases, calls = [], {}, []
    if rep is None:
        return subs, phases, calls
    for k, v in (rep.get("phases") or {}).items():
        iv = phase_iv(v)
        if iv:
            phases[k] = iv
    if kind == "harness":
        ld = [phases[k] for k in ("create", "load_function") if k in phases]
        if ld:
            subs.append({"name": "load", "kind": "load", "b": min(a for a, _ in ld), "e": max(b for _, b in ld)})
        r2c = rep.get("schema") == HARNESS_SCHEMA_R2C
        for c in rep.get("calls") or []:
            iv = phase_iv(c) if isinstance(c, dict) else None
            if iv:
                calls.append({"index": c.get("index"), "burst": c.get("burst"),
                              "segment": c.get("segment") or c.get("burst"), "function": c.get("function") or "F1",
                              "call_in_segment": c.get("call_in_segment"), "call_on_function": c.get("call_on_function"),
                              "b": iv[0], "e": iv[1]})
        calls.sort(key=lambda c: (c["index"] if isinstance(c["index"], int) else 10 ** 9, c["b"]))
        seen_seg, seen_fn = {}, {}
        for c in calls:
            if c["call_in_segment"] is None:
                c["call_in_segment"] = seen_seg.get(c["segment"], 0)
            seen_seg[c["segment"]] = seen_seg.get(c["segment"], 0) + 1
            if c["call_on_function"] is None:
                c["call_on_function"] = seen_fn.get(c["function"], 0)
            seen_fn[c["function"]] = seen_fn.get(c["function"], 0) + 1
        fp = phases.get("first_prediction") if not r2c else None
        if fp is None and not r2c:
            fc = [c for c in calls if c["burst"] == "first"]
            if fc:
                fp = (min(c["b"] for c in fc), max(c["e"] for c in fc))
        if fp:
            subs.append({"name": "first", "kind": "prediction", "b": fp[0], "e": fp[1], "size": 1,
                         "calls_listed": sum(1 for c in calls if c["burst"] == "first")})
        for bu in rep.get("bursts") or []:
            iv = phase_iv(bu) if isinstance(bu, dict) else None
            if not iv:
                continue
            subs.append({"name": bu.get("name"), "kind": "prediction", "b": iv[0], "e": iv[1], "size": bu.get("size"),
                         "calls_done": bu.get("calls_done"),
                         "calls_listed": sum(1 for c in calls if c["burst"] == bu.get("name"))})
        if r2c and "load_function_2" in phases:
            a2, b2 = phases["load_function_2"]
            subs.append({"name": "load-2", "kind": "load", "b": a2, "e": b2})
    else:
        ld = [phases[k] for k in ("import", "engine_create") if k in phases]
        if ld:
            subs.append({"name": "load", "kind": "load", "b": min(a for a, _ in ld), "e": max(b for _, b in ld)})
        for bu in rep.get("bursts") or []:
            if not isinstance(bu, dict):
                continue
            if bu.get("skipped"):
                subs.append({"name": bu.get("name"), "kind": "burst-skipped", "skipped": str(bu.get("skipped"))})
                continue
            iv = phase_iv(bu)
            if not iv:
                subs.append({"name": bu.get("name"), "kind": "burst-skipped", "skipped": "no clocks"})
                continue
            subs.append({"name": bu.get("name"), "kind": "burst", "b": iv[0], "e": iv[1], "ok": bool(bu.get("ok")),
                         "prefill_tokens": bu.get("prefill_tokens"), "decode_tokens": bu.get("decode_tokens"),
                         "prompt_words": bu.get("prompt_words")})
    return subs, phases, calls


# ---------------------------------------------------------------------------------------------- one recording
def analyze_recording(bdir, dr, spec, P):
    delta = P["delta_ns"]
    J = s_ns(P["jitter_s"])
    rec = dr.get("recording") or {}
    t0 = (rec.get("start_clocks") or {}).get("uptime_raw_ns")
    out = {"rec": spec["rec"], "kind": spec["kind"], "dir": spec["dir"], "run_id": dr.get("run_id"),
           "block_id": dr.get("block_id"), "limitations": [], "warnings": []}
    lim, warn = out["limitations"], out["warnings"]
    if dr.get("block") not in (None, spec["rec"]):
        warn.append("block-result.json says block %s, directory is %s" % (dr.get("block"), spec["dir"]))
    if dr.get("kind") not in (None, spec["kind"]) and spec["kind"] != "r2a":
        warn.append("block-result.json kind %s differs from the plan (%s)" % (dr.get("kind"), spec["kind"]))
    sch = dr.get("schedule") if isinstance(dr.get("schedule"), dict) else None
    if sch and sch.get("slot_at_s") is not None and \
            [float(x) for x in sch["slot_at_s"]] != [float(x) for x in spec["slot_at_s"]]:
        warn.append("block-result schedule slot_at_s %s differs from the plan %s" % (sch.get("slot_at_s"),
                                                                                    spec["slot_at_s"]))
    notes = []
    recs = load_slot_records(bdir, spec, notes)
    warn.extend(notes)
    summ = {s.get("slot"): s for s in (dr.get("slots") or []) if isinstance(s, dict)}

    # ---- slots (plan order), records, reports
    procs = []
    for ps in spec["slots"]:
        name = ps["slot"]
        if name in recs:
            r, sdir = recs[name]
            src = "record.json"
            try:
                nn = int(sdir.split("-", 1)[0])
                if nn != ps["index"]:
                    warn.append("slot %s directory index %02d, plan index %02d" % (name, nn, ps["index"]))
            except ValueError:
                pass
        elif name in summ:
            r, sdir, src = summ[name], None, "block-result slots (record.json missing)"
        else:
            procs.append({"spec": ps, "missing": True})
            continue
        p = {"spec": ps, "missing": False, "rec": r, "sdir": sdir, "source": src, "pid": r.get("pid"),
             "L": clocks_rel(r.get("launch"), t0), "E": clocks_rel(r.get("exit"), t0)}
        if p["L"] is None and r.get("rel_launch_s") is not None:
            p["L"] = s_ns(r["rel_launch_s"])
        if p["E"] is None and r.get("rel_exit_s") is not None:
            p["E"] = s_ns(r["rel_exit_s"])
        rep, rst = (None, None)
        if spec["report"] and sdir:
            rep, rst = load_report(bdir, sdir, r, spec["report"], p["pid"], warn)
        elif spec["report"]:
            rst = {"present": False, "usable": False, "reasons": ["slot directory absent"]}
        p["report"], p["report_status"] = rep, rst
        p["subs"], p["phases"], p["calls"] = report_subwindows(rep, spec["report"])
        procs.append(p)
    ran = [p for p in procs if not p["missing"]]
    slot_pids = {int(p["pid"]): p["spec"]["slot"] for p in ran if p["pid"] is not None}

    # ---- markers and guards
    markers = {m.get("name"): m for m in (dr.get("markers") or []) if isinstance(m, dict)}
    MN = [n for n, _ in spec["markers"]]
    mk = {}
    for n in MN:
        m = markers.get(n) or {}
        mk[n] = {"pid": m.get("pid"), "L": clocks_rel(m.get("launch"), t0), "E": clocks_rel(m.get("exit"), t0),
                 "rc": m.get("rc")}
    guards = []
    for g in (dr.get("guards") or []):
        w = g.get("window_rel_s") if isinstance(g, dict) else None
        if isinstance(w, (list, tuple)) and len(w) == 2 and w[0] is not None and w[1] is not None:
            guards.append((str(g.get("name")), s_ns(w[0]), s_ns(w[1])))
    G = s_ns(P["guard_lead_s"])
    for ps in spec["slots"]:
        guards.append(("planned-G-" + ps["slot"], s_ns(ps["at_s"]) - G, s_ns(ps["at_s"])))

    t_rec = P["time_limit_s"]
    early = bool(rec.get("early_exit"))
    save = rec.get("save") if isinstance(rec.get("save"), dict) else {}
    out["recording"] = {"started": rec.get("started"), "trace_exists": rec.get("trace_exists"),
                        "exit_status": rec.get("exit_status"), "early_exit": early,
                        "early_exit_rel_s": rec.get("early_exit_rel_s"), "time_limit_s": t_rec,
                        "t0_present": t0 is not None, "save_hard_stop": save.get("hard_stop"),
                        "save_hard_stop_reason": save.get("hard_stop_reason"),
                        "finalize_s_after_time_limit": rec.get("finalize_s_after_time_limit")}
    out["driver_view"] = {"usable": dr.get("usable"), "usable_reasons": dr.get("usable_reasons"),
                          "recording_ok": dr.get("recording_ok"), "recording_reasons": dr.get("recording_reasons")}

    # ---- phase 1: non-GPU exports
    exp_dir = os.path.join(bdir, "export")
    items = export_items_by_file(dr)
    files = sorted(p for p in glob.glob(os.path.join(exp_dir, "*.xml"))
                   if os.path.basename(p) not in ("toc.xml", "processes.xml"))
    interest = {}
    for n in MN:
        if mk[n]["pid"] is not None:
            interest[int(mk[n]["pid"])] = "marker-" + n
    for pid, s in slot_pids.items():
        interest[pid] = "slot-" + s
    sampler, signposts, sp_counts, ane_rows, coreai_profile = {}, [], {}, [], {}
    gpu_files, ane_cols = [], []

    def mk_choose(fname):
        def choose(schema, mn, ty):
            if schema in NEVER_SCHEMAS:
                return None
            if schema in GPU_SCHEMAS:
                gpu_files.append(fname)
                return None
            if schema in SAMPLER_SCHEMAS:
                it, ip, ith = colidx(mn, "time"), colidx(mn, "process"), colidx(mn, "thread")
                st = sampler.setdefault(fname, {"schema": schema, "pids": {}, "range": [None, None]})

                def cb(cells):
                    t = cell_int(cells, it)
                    if t is None:
                        return
                    r = st["range"]
                    if r[0] is None or t < r[0]:
                        r[0] = t
                    if r[1] is None or t > r[1]:
                        r[1] = t
                    pid = row_pid(cells, ip, ith)
                    if pid in interest:
                        d = st["pids"].get(pid)
                        if d is None:
                            st["pids"][pid] = [1, t, t]
                        else:
                            d[0] += 1
                            if t < d[1]:
                                d[1] = t
                            if t > d[2]:
                                d[2] = t
                return cb
            if schema == "os-signpost":
                if not is_dp_file(fname, items.get(fname)):
                    return None
                ix = {k: colidx(mn, k) for k in ("time", "process", "thread", "event-type", "identifier", "name",
                                                 "subsystem", "category", "message")}
                cnt = sp_counts.setdefault(fname, {"rows": 0, "coreai_default_rows": 0, "own_rows": 0,
                                                   "own_rows_by_slot": {}})

                def cb(cells):
                    cnt["rows"] += 1
                    sub, cat = cell_str(cells, ix["subsystem"]), cell_str(cells, ix["category"])
                    if sub == CORE_SUBSYSTEM and cat == CORE_CATEGORY:
                        cnt["coreai_default_rows"] += 1
                    pid = row_pid(cells, ix["process"], ix["thread"])
                    if pid not in slot_pids:
                        return
                    cnt["own_rows"] += 1
                    k = slot_pids[pid]
                    cnt["own_rows_by_slot"][k] = cnt["own_rows_by_slot"].get(k, 0) + 1
                    i_id = ix["identifier"]
                    ident = cells[i_id][1] if (i_id is not None and i_id < len(cells) and cells[i_id]) else None
                    signposts.append({"pid": pid, "t": cell_int(cells, ix["time"]),
                                      "type": cell_str(cells, ix["event-type"]), "ident": ident or None,
                                      "name": cell_str(cells, ix["name"]), "subsystem": sub, "category": cat,
                                      "msg": cell_str(cells, ix["message"])})
                return cb
            if schema == "ane-hw-intervals":
                i_s, i_d, i_l = colidx(mn, "start"), colidx(mn, "duration"), colidx(mn, "event-label")
                i_p = colidx(mn, "process")
                ane_cols.append(mn)

                def cb(cells):
                    s, d = cell_int(cells, i_s), cell_int(cells, i_d)
                    lab = cell_str(cells, i_l)
                    kind = "load" if "Load" in lab else ("prediction" if "Prediction" in lab else "other")
                    pid = cells[i_p][3] if (i_p is not None and i_p < len(cells) and cells[i_p]) else None
                    ane_rows.append({"s": s, "e": (s + d) if (s is not None and d is not None) else None, "d": d,
                                     "kind": kind, "pid": pid, "lclass": ane_label_class(lab)})
                return cb
            if schema == "CoreAIProfile":
                ip, ith = colidx(mn, "process"), colidx(mn, "thread")
                st = coreai_profile.setdefault(fname, {"rows": 0, "own_rows_by_slot": {}})

                def cb(cells):
                    st["rows"] += 1
                    pid = row_pid(cells, ip, ith)
                    if pid in slot_pids:
                        k = slot_pids[pid]
                        st["own_rows_by_slot"][k] = st["own_rows_by_slot"].get(k, 0) + 1
                return cb
            return None
        return choose

    infos, digests = {}, {}
    for fp in files:
        fname = os.path.basename(fp)
        try:
            info = scan_table(fp, mk_choose(fname))
        except OSError as e:
            info = {"schema": None, "columns": [], "rows": 0, "ref_misses": 0, "complete": False,
                    "parse_error": "unreadable: %s" % str(e)[:160], "parsed": "error"}
        infos[fname] = info
        m = re.match(r"x-(\d+)-", fname)
        digests[fname] = {"file": "export/" + fname, "bytes": os.path.getsize(fp), "sha256": sha256_file(fp),
                          "schema": info["schema"], "toc_index": int(m.group(1)) if m else None}

    # ---- T-2 alignment (R2A)
    al = {"delta_ms": P["delta_ms"], "markers": list(MN), "tables": {}, "pass": False, "reasons": []}
    for fname, st in sorted(sampler.items()):
        e = {}
        for n in MN:
            pid, lr, er = mk[n]["pid"], mk[n]["L"], mk[n]["E"]
            s = st["pids"].get(int(pid)) if pid is not None else None
            if s is None or lr is None or er is None:
                e[n] = None
                continue
            e[n] = {"pid": pid, "samples": s[0], "first_sample_s": ns_s(s[1]), "last_sample_s": ns_s(s[2]),
                    "c_start_ns": lr - s[1], "c_end_ns": er - s[2]}
        r = {"schema": st["schema"], "complete": infos[fname]["complete"] and infos[fname]["ref_misses"] == 0,
             "edges": e}
        if len(MN) == 2 and e.get(MN[0]) and e.get(MN[1]):
            a0, a1 = e[MN[0]], e[MN[1]]
            r["residual_start_ms"] = abs(a0["c_start_ns"] - a1["c_start_ns"]) / 1e6
            r["residual_end_ms"] = abs(a0["c_end_ns"] - a1["c_end_ns"]) / 1e6
            r["residual_ms"] = max(r["residual_start_ms"], r["residual_end_ms"])
            four = [a0["c_start_ns"], a0["c_end_ns"], a1["c_start_ns"], a1["c_end_ns"]]
            r["c_mean_ns"] = sum(four) / 4.0
        al["tables"][fname] = r
    prim = [f for f, v in sorted(al["tables"].items()) if v["schema"] == "time-profile"]
    c = None
    if prim:
        al["primary"] = prim[0]
        if len(prim) > 1:
            warn.append("several time-profile tables; the first by file name is primary")
        Pt = al["tables"][prim[0]]
        if t0 is None:
            al["reasons"].append("no recording-start clock (t0)")
        elif "residual_ms" not in Pt:
            miss = [n for n in MN if not Pt["edges"].get(n)]
            al["reasons"].append("marker(s) not found in %s: %s" % (prim[0], ",".join(miss)))
        else:
            c = Pt["c_mean_ns"]
            al.update({"c_mean_ms": c / 1e6, "trace_minus_launcher_s": -c / 1e9,
                       "residual_start_ms": Pt["residual_start_ms"], "residual_end_ms": Pt["residual_end_ms"],
                       "residual_ms": Pt["residual_ms"]})
            if Pt["residual_ms"] * 1e6 > delta:
                al["reasons"].append("residual %.6f ms > delta %s ms" % (Pt["residual_ms"], P["delta_ms"]))
            if not Pt["complete"]:
                al["reasons"].append("alignment table not parsed completely")
        xs = [f for f, v in sorted(al["tables"].items()) if v["schema"] == "time-sample"]
        if xs and c is not None and "c_mean_ns" in al["tables"][xs[0]]:
            X = al["tables"][xs[0]]
            al["cross_check"] = {"table": xs[0], "c_mean_difference_ms": (X["c_mean_ns"] - c) / 1e6,
                                 "residual_ms": X["residual_ms"], "gating": False,
                                 "agrees": abs(X["c_mean_ns"] - c) <= delta and X["residual_ms"] * 1e6 <= delta}
    else:
        al["primary"] = None
        al["reasons"].append("no time-profile table exported (time-sample is a cross-check only)")
    if c is not None and not al["reasons"]:
        al["pass"] = True
    cshift = c if c is not None else 0.0

    def tr(x):
        return None if x is None else x - cshift

    # ---- continuity
    rec_why = []
    if not rec.get("started") or t0 is None:
        rec_why.append("recording not started or no recording-start clock (t0)")
    if rec.get("trace_exists") is False:
        rec_why.append("trace bundle missing")
    if rec.get("exit_status") != 0:
        rec_why.append("recorder exit status %s (exit 0 inside the save bound required)" % rec.get("exit_status"))
    if save.get("hard_stop"):
        rec_why.append("save hard stop (%s)" % save.get("hard_stop_reason"))
    if early:
        rec_why.append("recorder exited early (%s s)" % rec.get("early_exit_rel_s"))
    rec_end = t_rec * 1e9
    if early and rec.get("early_exit_rel_s") is not None:
        rec_end = min(rec_end, float(rec["early_exit_rel_s"]) * 1e9 - cshift)
    elif early:
        rec_end = 0.0
    cont_ok = not rec_why

    def inside(iv):
        return bool(cont_ok and iv[0] >= 0 and iv[1] <= rec_end)

    # ---- windows (driver clock rel ns; trace = rel - c; padded once by delta)
    W = {}
    for p in procs:
        ps = p["spec"]
        w = {"slot": ps["slot"], "fixture": ps["fixture"], "arm": ps["arm"], "kind": ps["kind"], "index": ps["index"],
             "planned_at_s": ps["at_s"], "valid": True, "invalid_reasons": [], "notes": [],
             "rule": ps.get("rule") or "whole", "design": ps.get("design"), "calls_planned": ps.get("calls_planned"),
             "budget_s": ps.get("budget_s") if ps.get("budget_s") is not None else spec["budget_s"]}
        W[ps["slot"]] = w
        if p["missing"]:
            w["valid"] = False
            w["present"] = False
            w["invalid_reasons"].append("slot did not run or has no record (empty slot)")
            continue
        r = p["rec"]
        w.update({"present": True, "pid": p["pid"], "source": p["source"], "exit_status": r.get("exit_status"),
                  "timed_out": r.get("timed_out"), "record_arm": r.get("arm"), "record_policy": r.get("policy"),
                  "record_fixture": r.get("fixture"), "record_kind": r.get("kind"), "expected_policy": ps["policy"]})
        if r.get("arm") != ps["arm"]:
            w["valid"] = False
            w["invalid_reasons"].append("arm %s differs from plan arm %s" % (r.get("arm"), ps["arm"]))
        if ps["policy"] is not None and r.get("policy") != ps["policy"]:
            w["valid"] = False
            w["invalid_reasons"].append("policy %s differs from the expected %s" % (r.get("policy"), ps["policy"]))
        if spec["kind"] != "r2a":
            if r.get("fixture") is not None and r.get("fixture") != ps["fixture"]:
                w["valid"] = False
                w["invalid_reasons"].append("fixture %s differs from plan %s" % (r.get("fixture"), ps["fixture"]))
            if r.get("kind") is not None and r.get("kind") != ps["kind"]:
                w["valid"] = False
                w["invalid_reasons"].append("kind %s differs from plan %s" % (r.get("kind"), ps["kind"]))
        if r.get("timed_out"):
            w["notes"].append("slot timed out (stopped by the driver); evidence preserved")
        if r.get("exit_status") not in (0, None):
            w["notes"].append("exit status %s" % r.get("exit_status"))
        if p["pid"] is None or p["L"] is None or p["E"] is None:
            w["valid"] = False
            w["invalid_reasons"].append("pid or launch/exit clocks missing")
            continue
        L, E = p["L"], p["E"]
        D = E - L
        w.update({"rel_s": [ns_s(L), ns_s(E)], "duration_s": ns_s(D), "L": L, "E": E,
                  "raw": (tr(L), tr(E)), "padded": (tr(L) - delta, tr(E) + delta),
                  "padded_rel": (L - delta, E + delta)})
        w["raw_trace_s"], w["padded_trace_s"] = iv_s(w["raw"]), iv_s(w["padded"])
        w["within_continuous_recording"] = inside(w["padded"])
        if not w["within_continuous_recording"]:
            w["valid"] = False
            w["invalid_reasons"].append("padded window not inside the continuous recording")
        if r.get("traced") is False:
            w["valid"] = False
            w["invalid_reasons"].append("driver marks the slot as untraced")
        off = L - s_ns(ps["at_s"])
        w["launch_offset_s"] = ns_s(off)
        if abs(off) > J:
            warn.append("slot %s launched %.3f s from its planned time (allowance %s s)" % (ps["slot"], off / 1e9,
                                                                                         P["jitter_s"]))
        w["overrun"] = D > s_ns(w["budget_s"])
        if w["overrun"]:
            w["notes"].append("duration %.3f s exceeds the %s s %s; evidence preserved, its controls and any window "
                              "it overlaps are invalid" % (D / 1e9, w["budget_s"],
                                                           "budget" if spec["kind"] != "control" else "deadline"))
        rst = p["report_status"]
        w["report"] = None if rst is None else {k: v for k, v in rst.items()}
        if spec["report"] and not (rst or {}).get("usable"):
            w["notes"].append("%s report unusable: %s" % (spec["report"], "; ".join((rst or {}).get("reasons") or [])))
        rep = p["report"]
        if rep is not None and spec["report"] == "harness":
            w["report"].update({"calls_done": rep.get("calls_done"), "deadline_hit": rep.get("deadline_hit"),
                                "calls_listed": len(p["calls"])})
            if rep.get("deadline_hit") or rep.get("status") not in ("ok", None):
                w["notes"].append("harness status %s, deadline_hit %s: bursts after the deadline are missing" % (
                    rep.get("status"), rep.get("deadline_hit")))
            for bu in rep.get("bursts") or []:
                if isinstance(bu, dict) and bu.get("size") is not None and bu.get("calls_done") is not None and \
                        bu["calls_done"] != bu["size"]:
                    w["notes"].append("%s: %s of %s calls done" % (bu.get("name"), bu["calls_done"], bu["size"]))
        if rep is not None and spec["report"] == "control" and rep.get("status") not in ("ok", None):
            w["notes"].append("control worker status %s" % rep.get("status"))
        w["phases"] = {k: {"rel_s": [ns_s(a - t0), ns_s(b - t0)],
                           "padded_trace_s": iv_s((a - t0 - cshift - delta, b - t0 - cshift + delta))}
                       for k, (a, b) in p["phases"].items()} if t0 is not None else {}
        subs = []
        for sw in p["subs"]:
            d = {k: v for k, v in sw.items() if k not in ("b", "e")}
            if "b" in sw and t0 is not None:
                a, b = sw["b"] - t0, sw["e"] - t0
                d.update({"rel": (a, b), "rel_s": [ns_s(a), ns_s(b)], "padded": (a - cshift - delta, b - cshift + delta)})
                d["padded_trace_s"] = iv_s(d["padded"])
                if a < L - delta or b > E + delta:
                    w["notes"].append("sub-window %s lies outside the process window" % sw.get("name"))
            subs.append(d)
        w["sub_windows"] = subs
        w["_calls"] = p["calls"]
        w["_failed"] = bool((p["report"] or {}).get("failed_call"))
    out["process_overlap"] = []
    ranw = sorted([w for w in W.values() if "padded" in w], key=lambda w: w["padded"][0])
    for a, b in zip(ranw, ranw[1:]):
        if a["padded"][1] > b["padded"][0]:
            out["process_overlap"].append([a["slot"], b["slot"]])
            warn.append("padded process windows %s and %s overlap" % (a["slot"], b["slot"]))
            for x in (a, b):
                if not (x["overrun"]):
                    x["valid"] = False
                    x["invalid_reasons"].append("overlapped by another process window")

    # T-3 corroboration: own samples inside the padded windows
    if al.get("primary") and c is not None:
        st = sampler[al["primary"]]["pids"]
        bad = []
        for s, w in W.items():
            if "padded" not in w:
                continue
            smp = st.get(int(w["pid"]))
            if smp is None:
                w["samples"] = {"count": 0, "note": "no samples (T-9): window kept from the launcher"}
                continue
            okk = smp[1] >= w["padded"][0] and smp[2] <= w["padded"][1]
            w["samples"] = {"count": smp[0], "first_s": ns_s(smp[1]), "last_s": ns_s(smp[2]),
                            "inside_padded_window": okk}
            if not okk:
                bad.append(s)
        if bad:
            al["pass"] = False
            al["reasons"].append("samples outside the padded window (T-3): %s" % ",".join(bad))
        for n in MN:
            pid = mk[n]["pid"]
            smp = st.get(int(pid)) if pid is not None else None
            if smp and mk[n]["L"] is not None and mk[n]["E"] is not None:
                if not (smp[1] >= tr(mk[n]["L"]) - delta and smp[2] <= tr(mk[n]["E"]) + delta):
                    al["pass"] = False
                    al["reasons"].append("marker %s samples outside its padded window" % n)
    out["alignment"] = {k: v for k, v in al.items() if k != "tables"}
    out["alignment"]["tables"] = {f: {k: v for k, v in t.items() if k != "edges"} for f, t in al["tables"].items()}
    out["alignment"]["edges"] = (al["tables"].get(al.get("primary")) or {}).get("edges")

    # ---- phase 2: GPU tables (own-PID Metal rows, MPS rows), with the windows known
    metal_own, mps_rows = [], []
    foreign = {s: {"metal_other_pid_rows_in_window": 0, "metal_no_pid_rows_in_window": 0,
                   "mps_other_pid_rows_in_window": 0} for s in W}
    winlist = [(s, w["padded"]) for s, w in W.items() if "padded" in w]
    gpu_tables = {}
    for fname in sorted(set(gpu_files)):
        fp = os.path.join(exp_dir, fname)
        gst = {"file": "export/" + fname, "rows": 0, "own_rows": 0}

        def choose(schema, mn, ty, gst=gst, fname=fname):
            gst["schema"] = schema
            i_s, i_d, i_p = colidx(mn, "start"), colidx(mn, "duration"), colidx(mn, "process")
            i_c, i_l = colidx(mn, "channel-name"), colidx(mn, "event-label")
            gst["has_process_column"] = i_p is not None

            def cb(cells):
                gst["rows"] += 1
                s0, d = cell_int(cells, i_s), cell_int(cells, i_d)
                pid = cells[i_p][3] if (i_p is not None and i_p < len(cells) and cells[i_p]) else None
                if s0 is None or d is None:
                    return
                s1 = s0 + d
                if schema == "metal-gpu-intervals":
                    if pid in slot_pids:
                        gst["own_rows"] += 1
                        metal_own.append({"s": s0, "e": s1, "d": d, "pid": pid, "slot": slot_pids[pid],
                                          "channel": cell_str(cells, i_c), "label": cell_str(cells, i_l)})
                        return
                    for s, (a, b) in winlist:
                        if ov(s0, s1, a, b) is not None:
                            foreign[s]["metal_no_pid_rows_in_window" if pid is None else
                                       "metal_other_pid_rows_in_window"] += 1
                else:
                    if pid is None or pid in slot_pids:
                        mps_rows.append({"s": s0, "e": s1, "d": d, "pid": pid,
                                         "channel": cell_str(cells, i_c), "label": cell_str(cells, i_l)})
                        if pid is not None:
                            gst["own_rows"] += 1
                    else:
                        for s, (a, b) in winlist:
                            if ov(s0, s1, a, b) is not None:
                                foreign[s]["mps_other_pid_rows_in_window"] += 1
            return cb
        try:
            info = scan_table(fp, choose)
        except OSError as e:
            info = {"schema": None, "columns": [], "rows": 0, "ref_misses": 0, "complete": False,
                    "parse_error": "unreadable: %s" % str(e)[:160], "parsed": "error"}
        infos[fname] = info
        digests[fname]["schema"] = info["schema"]
        gst["complete"] = info["complete"] and info["ref_misses"] == 0
        gpu_tables[fname] = gst
    for fname, d in digests.items():
        info = infos[fname]
        d.update({"parsed": info["parsed"],
                  "complete": (info["complete"] and not info["ref_misses"]) if info["parsed"] in ("full", "partial")
                  else None,
                  "rows_parsed": info["rows"] if info["parsed"] in ("full", "partial") else None,
                  "ref_misses": info["ref_misses"], "parse_error": info["parse_error"]})
        it = items.get(fname)
        if it:
            d["driver_item"] = {"rc": it.get("rc"), "rows": it.get("rows"), "timed_out": it.get("timed_out"),
                                "complete": it.get("complete"), "tier": it.get("tier"),
                                "sha256_matches": (it.get("sha256") == d["sha256"]) if it.get("sha256") else None}
            if it.get("sha256") and it.get("sha256") != d["sha256"]:
                warn.append("export %s digest differs from the block result" % fname)
    out["exports"] = {"files": [digests[k] for k in sorted(digests)], "gpu_tables": gpu_tables,
                      "signpost_tables": sp_counts, "coreai_profile": coreai_profile}

    # ---- TOC, processes, critical exports, seal
    toc = scan_toc(os.path.join(exp_dir, "toc.xml"))
    toc["end_reason_is_time_limit"] = (toc.get("end_reason") == END_REASON_OK) if toc.get("readable") else None
    for fname, d in digests.items():
        if d.get("toc_index") is not None and toc.get("readable"):
            k = toc["table_index"].get(str(d["toc_index"]))
            want = d.get("schema")
            if want == "os-signpost" and is_dp_file(fname, items.get(fname)):
                want = "os-signpost-" + CORE_CATEGORY
            d["toc_schema"] = k
            d["toc_schema_matches"] = (k == want) if (k and want) else None
            if d["toc_schema_matches"] is False:
                warn.append("export %s: TOC table %s is %s" % (fname, d["toc_index"], k))
    out["toc"] = {k: v for k, v in toc.items() if k != "table_index"}
    want = set(slot_pids) | {int(mk[n]["pid"]) for n in MN if mk[n]["pid"] is not None}
    proc_scan = scan_processes(os.path.join(exp_dir, "processes.xml"), want)
    out["processes_export"] = proc_scan
    crit = assess_critical(bdir, dr, infos, proc_scan, toc, P["critical"])
    out["critical_exports"] = crit
    out["seal_manifest"] = verify_manifest(bdir)
    if out["seal_manifest"]["mismatches"]:
        warn.append("files differ from the seal manifest (reported, not gating): %s" %
                    ",".join(out["seal_manifest"]["mismatches"]))
    sc = os.path.join(bdir, "seal-check.json")
    if os.path.exists(sc):
        try:
            scj = load_json(sc)
            out["seal_check"] = {k: scj.get(k) for k in ("manifest_ok", "usable", "verdict", "reasons")
                                 if isinstance(scj, dict) and k in scj}
        except (OSError, ValueError) as e:
            out["seal_check"] = {"unreadable": str(e)[:80]}
    else:
        out["seal_check"] = None
    lst = proc_scan.get("listed") or {}
    for s, w in W.items():
        if w.get("pid") is None:
            continue
        w["pid_in_processes_export"] = bool(lst.get(str(int(w["pid"]))))
        if crit.get("processes", {}).get("evidence") and not w["pid_in_processes_export"]:
            w["valid"] = False
            w["invalid_reasons"].append("PID not listed in the processes export (process mapping failed)")

    # ---- usability
    why = list(rec_why)
    if toc["status"] != "ok":
        why.append("TOC %s" % toc["status"])
    elif toc.get("end_reason") != END_REASON_OK:
        (why if P["end_reason_gating"] else warn).append("TOC end reason %r is not %r" % (toc.get("end_reason"),
                                                                                         END_REASON_OK))
    for k, v in crit.items():
        if not v["evidence"]:
            why.append("critical export %s %s (%s)" % (k, v["status"], "; ".join(v["reasons"])[:200]))
    miss_mk = [n for n in MN if mk[n]["pid"] is None or mk[n]["L"] is None or mk[n]["E"] is None]
    if miss_mk:
        why.append("marker(s) did not run or lack clocks: %s" % ",".join(miss_mk))
    elif crit.get("processes", {}).get("evidence"):
        nl = [n for n in MN if not lst.get(str(int(mk[n]["pid"])))]
        if nl:
            why.append("processes export does not list marker pid(s) %s" % ",".join(nl))
    if not al["pass"]:
        why.append("alignment failed: " + "; ".join(al["reasons"] or ["unknown"]))
    hi = [str(x) for x in (dr.get("host_invalidations") or [])]
    stop = dr.get("stop") if isinstance(dr.get("stop"), dict) else {}
    if stop.get("rule") == "S-3" and not hi:
        hi = ["stop rule S-3: %s" % stop.get("reason")]
    out["host_invalidations"] = hi
    out["stop"] = {k: stop.get(k) for k in ("rule", "reason", "after_slot")}
    out["usable"] = not why
    out["usable_reasons"] = why
    if dr.get("usable") is not None and bool(dr.get("usable")) != out["usable"]:
        warn.append("driver usable=%s, analyzer usable=%s" % (dr.get("usable"), out["usable"]))
    ev_ok = out["usable"]

    # ---- signposts per slot (trace-native)
    by_pid = {}
    for r in signposts:
        by_pid.setdefault(r["pid"], []).append(r)
    for s, w in W.items():
        if w.get("pid") is None:
            continue
        rows = sorted(by_pid.get(int(w["pid"]), []), key=lambda r: (r["t"] is None, r["t"] or 0))
        core = [r for r in rows if r["subsystem"] == CORE_SUBSYSTEM]
        ts = [r["t"] for r in rows if r["t"] is not None]
        fe_res, fe_pairs = pair_events(rows, FE_EVENT)
        ifl_res, ifl_pairs = pair_events(rows, IFL_EVENT)
        spn = {"own_rows": len(rows), "coreai_rows": len(core), "span_trace_s": [ns_s(min(ts)), ns_s(max(ts))] if ts
               else None, "function_execute": fe_res, "inference_function_load": ifl_res}
        if "padded" in w:
            spn["late_rows"] = sum(1 for t in ts if t > w["padded"][1])
            spn["early_rows"] = sum(1 for t in ts if t < w["padded"][0])
        if fe_res["unpaired_begins"] or fe_res["unpaired_ends"]:
            w["notes"].append("dropped/unpaired Function Execute signposts: %d Begin, %d End" % (
                fe_res["unpaired_begins"], fe_res["unpaired_ends"]))
        if spn.get("late_rows"):
            w["notes"].append("%d own signpost rows after the padded exit (late events)" % spn["late_rows"])
        w["signposts"] = spn
        w["_fe"], w["_ifl"], w["_span"] = fe_pairs, ifl_pairs, ((min(ts), max(ts)) if ts else None)

    # ---- per-slot device relations
    ane_ok = [r for r in ane_rows if r["s"] is not None and r["e"] is not None]
    if len(ane_ok) != len(ane_rows):
        warn.append("%d ANE rows without start or duration" % (len(ane_rows) - len(ane_ok)))
    for s, w in W.items():
        if w.get("pid") is None or "_fe" not in w:
            continue
        pid = int(w["pid"])
        fe = w["_fe"]
        fe_idx = IvIndex(fe)
        load_ivs = list(w["_ifl"])
        for sw in w.get("sub_windows") or []:
            if sw.get("kind") == "load" and "padded" in sw:
                load_ivs.append(sw["padded"])
        win = w.get("padded")
        span = w["_span"]
        ane_l = [dict(r) for r in ane_ok]
        w["ane"] = relate_rows(ane_l, fe_idx, load_ivs, win)
        w["ane"]["in_signpost_span"] = sum(1 for r in ane_l if span and ov(r["s"], r["e"], span[0], span[1]) is not None)
        w["ane"]["by_label_kind_in_window"] = {k: sum(1 for r in ane_l if r["kind"] == k and win and
                                                      ov(r["s"], r["e"], win[0], win[1]) is not None)
                                               for k in ("prediction", "load", "other")}
        mps_l = [dict(r) for r in mps_rows if r["pid"] in (None, pid)]
        w["mps"] = relate_rows(mps_l, fe_idx, load_ivs, win)
        w["mps"]["in_signpost_span"] = sum(1 for r in mps_l if span and ov(r["s"], r["e"], span[0], span[1]) is not None)
        own = [dict(r) for r in metal_own if r["pid"] == pid]
        comp = [r for r in own if r["channel"] == "Compute"]
        w["metal"] = {"own_rows": len(own), "own_by_channel": {}, "all": relate_rows(own, fe_idx, load_ivs, win),
                      "compute": relate_rows(comp, fe_idx, load_ivs, win)}
        for r in own:
            w["metal"]["own_by_channel"][r["channel"]] = w["metal"]["own_by_channel"].get(r["channel"], 0) + 1
        w["metal"]["in_signpost_span"] = sum(1 for r in own if span and ov(r["s"], r["e"], span[0], span[1]) is not None)
        if win:
            w["metal"]["late_rows"] = sum(1 for r in own if r["s"] > win[1])
            w["metal"]["early_rows"] = sum(1 for r in own if r["e"] < win[0])
            if w["metal"]["late_rows"] or w["metal"]["early_rows"]:
                w["notes"].append("own-PID Metal rows outside the padded process window: %d late, %d early (late "
                                  "events: possible PID reuse or clock issue; not attributed)" % (
                                      w["metal"]["late_rows"], w["metal"]["early_rows"]))
        w["metal"].update(foreign.get(s, {}))
        w["metal"]["rows_detail"] = [{"start_trace_s": ns_s(r["s"]), "duration_us": r["d"] / 1e3,
                                      "channel": r["channel"], "relation": r.get("rel", "outside FE"),
                                      "within_signpost_span": bool(span and ov(r["s"], r["e"], span[0], span[1])
                                                                   is not None)}
                                     for r in own[:200]]
        w["mps"]["rows_detail"] = [{"start_trace_s": ns_s(r["s"]), "duration_us": r["d"] / 1e3, "pid": r["pid"],
                                    "relation": r.get("rel")} for r in mps_l if r.get("rel") == "fe"][:200]
        # FE pairs to sub-windows (cross-clock assignment of trace-native pairs) and per sub-window relations
        pred_subs = [sw for sw in w.get("sub_windows") or [] if sw.get("kind") in ("prediction", "burst")
                     and "padded" in sw]
        assigned = {sw["name"]: [] for sw in pred_subs}
        unassigned = 0
        for a, b in fe:
            hit = [sw["name"] for sw in pred_subs if sw["padded"][0] <= a <= sw["padded"][1]]
            if len(hit) == 1:
                assigned[hit[0]].append((a, b))
            else:
                unassigned += 1
        calls = w.get("_calls") or []
        jn = {"method": "FE begin inside the delta-padded mapped sub-window", "unassigned_fe_pairs": unassigned}
        if calls and len(calls) == len(fe) and t0 is not None:
            offs = [abs((fe[i][0]) - (calls[i]["b"] - t0 - cshift)) for i in range(len(fe))]
            jn["call_order"] = {"fe_pairs_equal_calls": True, "max_begin_offset_ms": max(offs) / 1e6,
                                "labels_agree": all(calls[i]["burst"] in assigned and fe[i] in assigned[calls[i]["burst"]]
                                                    for i in range(len(fe)))}
        else:
            jn["call_order"] = {"fe_pairs_equal_calls": False, "fe_pairs": len(fe), "calls_listed": len(calls)}
        w["fe_join"] = jn
        for sw in w.get("sub_windows") or []:
            if "padded" not in sw:
                continue
            pad = sw["padded"]
            sw["ane_overlapping_mapped_window"] = sum(1 for r in ane_l if ov(r["s"], r["e"], pad[0], pad[1]) is not None)
            sw["mps_overlapping_mapped_window"] = sum(1 for r in mps_l if ov(r["s"], r["e"], pad[0], pad[1]) is not None)
            sw["metal_own_overlapping_mapped_window"] = sum(1 for r in own if ov(r["s"], r["e"], pad[0], pad[1])
                                                            is not None)
            sw["metal_own_compute_overlapping_mapped_window"] = sum(1 for r in comp if ov(r["s"], r["e"], pad[0], pad[1])
                                                                    is not None)
            if sw["name"] in assigned:
                fp = assigned[sw["name"]]
                sw["fe_pairs"] = len(fp)
                exp_calls = sw.get("calls_done") if sw.get("calls_done") is not None else sw.get("calls_listed")
                sw["fe_pairs_match_calls"] = (len(fp) == exp_calls) if exp_calls is not None else None
                if fp:
                    sw["fe_span_trace_s"] = [ns_s(min(a for a, _ in fp)), ns_s(max(b for _, b in fp))]
                    ix = IvIndex(fp)
                    for key, rows_ in (("ane", ane_l), ("mps", mps_l), ("metal_own", own), ("metal_own_compute", comp)):
                        c2 = relate_rows([dict(r) for r in rows_], ix, [], None)
                        sw[key + "_fe"] = {k: c2[k] for k in ("overlap_fe", "contained_fe", "partial_fe")}
                    sw["mixed_device"] = bool(sw["ane_fe"]["overlap_fe"] and
                                              (sw["metal_own_fe"]["overlap_fe"] or sw["mps_fe"]["overlap_fe"]))
        if not fe and pred_subs:
            pads = [sw["padded"] for sw in pred_subs]
            w["ane"]["prediction_windows_mapped_fallback"] = in_ivs(ane_l, pads)
            w["notes"].append("no paired Function Execute signposts: prediction relation falls back to the mapped "
                              "harness windows (cross-clock, delta-padded)")

    # ---- principal shifted controls
    controls = []
    idle_def = spec["idle"]
    idle_pad_rel = [(s_ns(a) - delta, s_ns(b) + delta) for _, a, b in idle_def]
    mk_pad_rel = [(n, mk[n]["L"] - delta, mk[n]["E"] + delta) for n in MN if mk[n]["L"] is not None and
                  mk[n]["E"] is not None]
    if spec["shifted_controls"]:
        m_ns = s_ns(P["margin_s"])
        for s, w in W.items():
            if "L" not in w:
                continue
            D = w["E"] - w["L"]
            subs = [sw for sw in w.get("sub_windows") or [] if "rel" in sw]
            if not subs:
                subs = [{"name": "process", "rel": (w["L"], w["E"]), "fallback": True}]
                w["notes"].append("controls built from the whole process window (no report sub-windows)")
            rule = w.get("rule") or "whole"
            sh_m, sh_p, span = control_shifts(subs, rule, w["L"], w["E"], s_ns(w["planned_at_s"]), G, m_ns,
                                              s_ns(P.get("compact_sep_s", P["margin_s"])))
            span_bad = rule == "compact" and span > s_ns(P["compact_max_span_s"])
            if rule == "compact":
                w["compact_packed_span_s"] = ns_s(span)
            for k_sub, sw in enumerate(subs):
                for side, sh in (("C-", sh_m[k_sub]), ("C+", sh_p[k_sub])):
                    a, b = sw["rel"][0] + sh, sw["rel"][1] + sh
                    controls.append({"of": s, "fixture": w["fixture"], "arm": w["arm"], "side": side,
                                     "sub": sw["name"], "rel": (a, b), "padded_rel": (a - delta, b + delta),
                                     "fallback": bool(sw.get("fallback")), "valid": True,
                                     "invalid_reasons": (["packed span %.3f s > %s s" % (span / 1e9, P["compact_max_span_s"])]
                                                         if span_bad else []),
                                     "D_s": ns_s(D), "rule": rule, "shift_ns": sh})
                    if span_bad:
                        controls[-1]["valid"] = False
        for x in controls:
            w = W[x["of"]]
            pa, pb = x["padded_rel"]
            if w.get("overrun"):
                x["valid"] = False
                x["invalid_reasons"].append("process duration %s s > budget %s s" % (w["duration_s"], w["budget_s"]))
            for s2, w2 in W.items():
                if "padded_rel" in w2 and pos_ov(pa, pb, *w2["padded_rel"]):
                    x["valid"] = False
                    x["invalid_reasons"].append("overlaps process window %s" % s2)
            for n, a, b in mk_pad_rel:
                if pos_ov(pa, pb, a, b):
                    x["valid"] = False
                    x["invalid_reasons"].append("overlaps marker %s" % n)
            for n, a, b in guards:
                if pos_ov(pa, pb, a, b):
                    x["valid"] = False
                    x["invalid_reasons"].append("overlaps guard %s" % n)
            for (n, _, _), (a, b) in zip(idle_def, idle_pad_rel):
                if pos_ov(pa, pb, a, b):
                    x["valid"] = False
                    x["invalid_reasons"].append("overlaps idle window %s" % n)
            for y in controls:
                if y is x or (y["of"] == x["of"] and y["side"] == x["side"]):
                    continue
                if pos_ov(pa, pb, *y["padded_rel"]):
                    x["valid"] = False
                    x["invalid_reasons"].append("overlaps control %s %s %s" % (y["of"], y["side"], y["sub"]))
            x["padded"] = (pa - cshift, pb - cshift)
            if not inside(x["padded"]):
                x["valid"] = False
                x["invalid_reasons"].append("outside the continuous recording")
            x["rel_s"] = iv_s(x["rel"])
            x["padded_trace_s"] = iv_s(x["padded"])
            x["invalid_reasons"] = sorted(set(x["invalid_reasons"]))
            x["ane"] = sum(1 for r in ane_ok if ov(r["s"], r["e"], x["padded"][0], x["padded"][1]) is not None)
            x["mps"] = sum(1 for r in mps_rows if ov(r["s"], r["e"], x["padded"][0], x["padded"][1]) is not None)
        if spec["kind"] == "r2a":
            lim.append("r2a-compat: controls follow the R2B shifted-control rule on R2A geometry (R2A itself used T-6 "
                       "gap controls); informational")

    # ---- R2C per-call layer (trace-native FE windows; per-call shifted controls)
    out["per_call_tables"] = percall_layer(W, ane_ok, mps_rows, metal_own, controls, t0, cshift, P, out)

    # ---- idle windows, regions
    proc_pad_rel = [(s, w["padded_rel"]) for s, w in W.items() if "padded_rel" in w]
    idle = []
    for (name, a, b), (pa, pb) in zip(idle_def, idle_pad_rel):
        tr_iv = (pa - cshift, pb - cshift)
        d = {"name": name, "rel_s": [a, b], "padded_trace_s": iv_s(tr_iv), "padded_s": ns_s(pb - pa), "valid": True,
             "invalid_reasons": [], "_iv": tr_iv}
        for s, (x0, x1) in proc_pad_rel:
            if pos_ov(pa, pb, x0, x1):
                d["valid"] = False
                d["invalid_reasons"].append("overlapped by process window %s" % s)
        for n, x0, x1 in mk_pad_rel:
            if pos_ov(pa, pb, x0, x1):
                d["valid"] = False
                d["invalid_reasons"].append("overlapped by marker %s" % n)
        if not inside(tr_iv):
            d["valid"] = False
            d["invalid_reasons"].append("not inside the continuous recording")
        d["ane"] = sum(1 for r in ane_ok if ov(r["s"], r["e"], tr_iv[0], tr_iv[1]) is not None)
        d["mps"] = sum(1 for r in mps_rows if ov(r["s"], r["e"], tr_iv[0], tr_iv[1]) is not None)
        d["ane_rate_per_s"] = d["ane"] / ((pb - pa) / 1e9)
        idle.append(d)
    mb_end = mk[MN[-1]]["E"] if mk.get(MN[-1], {}).get("E") is not None else s_ns(spec["markers"][-1][1] +
                                                                                    spec["marker_len_s"])
    ma_start = mk[MN[0]]["L"] if mk.get(MN[0], {}).get("L") is not None else s_ns(spec["markers"][0][1])
    regions = {"startup": (-1e30, s_ns(spec["startup_end_s"]) - cshift + delta),
               "before_MA": (-1e30, ma_start - cshift - delta),
               "trailing": (mb_end - cshift - delta, 1e30)}
    out["reported_regions"] = {
        "startup": {"rel_s": [0.0, spec["startup_end_s"]], "ane": sum(1 for r in ane_ok if r["s"] <= regions["startup"][1]),
                    "note": "recording start to the first idle window (includes MA); reported only, enters no verdict"},
        "before_MA": {"ane": sum(1 for r in ane_ok if r["s"] <= regions["before_MA"][1]),
                      "note": "recording start to the MA launch (startup contamination); reported only"},
        "trailing": {"rel_s": [ns_s(mb_end), t_rec], "ane": sum(1 for r in ane_ok if r["e"] >= regions["trailing"][0]),
                     "note": "MB end to the recording end; reported only"}}

    # ---- control recordings: bursts, detection, unrelated hits
    if spec["kind"] == "control":
        out["control"] = control_recording(W, ane_ok, mps_rows, metal_own, idle, regions, mk_pad_rel, guards,
                                           cshift, ev_ok)

    # ---- every ANE row: where it falls (counts only)
    cls = []
    for s, w in W.items():
        if "padded" in w:
            cls.append(("window", s, w["padded"]))
    for x in controls:
        cls.append(("control", "%s:%s:%s" % (x["of"], x["side"], x["sub"]), x["padded"]))
    for d in idle:
        cls.append(("idle", d["name"], d["_iv"]))
    unclassified = 0
    ane_detail = []
    for r in ane_ok:
        hits = [k for kind, k, iv in cls if ov(r["s"], r["e"], iv[0], iv[1]) is not None]
        if not hits:
            unclassified += 1
        if len(ane_detail) < MAX_DETAIL:
            reg = [k for k, (a, b) in regions.items() if ov(r["s"], r["e"], a, b) is not None]
            ane_detail.append({"start_trace_s": ns_s(r["s"]), "duration_ms": r["d"] / 1e6, "label_kind": r["kind"],
                               "hits": hits, "regions": reg})
    ane_files = [f for f, i in infos.items() if i.get("schema") == "ane-hw-intervals"]
    cols0 = ane_cols[0] if ane_cols else []
    out["ane"] = {"files": ["export/" + f for f in ane_files], "rows": len(ane_rows),
                  "by_label_kind": {k: sum(1 for r in ane_rows if r["kind"] == k) for k in ("prediction", "load", "other")},
                  "by_label_class": {k: sum(1 for r in ane_rows if r.get("lclass") == k)
                                     for k in ("prediction", "compile", "load", "other")},
                  "columns": cols0, "has_process_column": any(x in cols0 for x in ("process", "pid", "thread")),
                  "rows_with_slot_pid": sum(1 for r in ane_rows if r.get("pid") in slot_pids),
                  "rows_outside_scored_windows": unclassified, "intervals": ane_detail}
    if len(ane_ok) > MAX_DETAIL:
        lim.append("ANE interval detail truncated to %d rows (counts complete)" % MAX_DETAIL)
    out["mps"] = {"rows_kept": len(mps_rows), "rows_matched_to_slots": sorted(
        {w["slot"] for w in W.values() if (w.get("mps") or {}).get("overlap_fe")})}
    out["metal"] = {"own_pid_rows": len(metal_own)}
    out["controls"] = [{k: v for k, v in x.items() if k not in ("rel", "padded_rel", "padded")} for x in controls]
    out["idle_windows"] = [{k: v for k, v in d.items() if not k.startswith("_")} for d in idle]
    out["markers"] = {n: {"pid": mk[n]["pid"], "rc": mk[n]["rc"], "rel_s": [ns_s(mk[n]["L"]), ns_s(mk[n]["E"])]}
                      for n in MN}
    out["evidence_ok"] = ev_ok
    lim.append("process windows, sub-windows, controls and idle windows are mapped from the driver clock and padded "
               "once by delta; Function Execute joins and device rows are compared on the trace clock directly")
    out["slots"] = {}
    for s, w in W.items():
        out["slots"][s] = {k: v for k, v in w.items() if not k.startswith("_") and
                           k not in ("raw", "padded", "padded_rel", "L", "E")}
        for sw in out["slots"][s].get("sub_windows") or []:
            sw.pop("rel", None)
            sw.pop("padded", None)
    return out


def control_recording(W, ane, mps_rows, metal_own, idle, regions, mk_pad_rel, guards, cshift, ev_ok):
    """Control recording: CTL-B expected burst windows, detection, CTL-A matched windows, unrelated hits."""
    res = {"evidence_ok": ev_ok, "bursts": {}, "unrelated": {}, "notes": []}
    ctl = {w["fixture"]: w for w in W.values()}
    wb, wa = ctl.get("CTL-B"), ctl.get("CTL-A")
    exp_w, ctla_w, ldb = [], [], []
    for fx, w in (("CTL-B", wb), ("CTL-A", wa)):
        if w is None or not w.get("present"):
            res["notes"].append("%s slot absent" % fx)
            continue
        for sw in w.get("sub_windows") or []:
            if sw.get("kind") == "load" and "padded" in sw and fx == "CTL-B":
                ldb.append(sw["padded"])
            if sw.get("kind") not in ("burst", "burst-skipped"):
                continue
            name = sw.get("name")
            e = res["bursts"].setdefault(name, {})
            if sw["kind"] == "burst-skipped":
                e[fx] = {"skipped": sw.get("skipped"), "expected": False}
                continue
            pad = sw["padded"]
            hits = [r for r in ane if ov(r["s"], r["e"], pad[0], pad[1]) is not None]
            d = {"ok": sw.get("ok"), "prefill_tokens": sw.get("prefill_tokens"), "decode_tokens": sw.get("decode_tokens"),
                 "prompt_words": sw.get("prompt_words"), "rel_s": sw.get("rel_s"), "padded_trace_s": sw.get("padded_trace_s"),
                 "ane_rows": len(hits), "ane_lengths": len_stats([r["d"] for r in hits]),
                 "mps_rows": sum(1 for r in mps_rows if ov(r["s"], r["e"], pad[0], pad[1]) is not None),
                 "metal_own_rows": sum(1 for r in metal_own if r["pid"] == w.get("pid") and
                                       ov(r["s"], r["e"], pad[0], pad[1]) is not None),
                 "window_valid": bool(w["valid"] and ev_ok)}
            if fx == "CTL-B":
                d["expected"] = bool(sw.get("ok")) and d["window_valid"]
                d["detected"] = d["expected"] and len(hits) > 0
                d["missed"] = d["expected"] and not hits
                if d["expected"]:
                    exp_w.append(pad)
                if not sw.get("ok"):
                    d["note"] = "burst not ok (no prefill): not an expected window"
            else:
                d["matched_cpu_window"] = d["window_valid"]
                d["unrelated_hits"] = len(hits) if d["window_valid"] else None
                ctla_w.append(pad)
            e[fx] = d
    wpad = {fx: w["padded"] for fx, w in (("CTL-B", wb), ("CTL-A", wa)) if w is not None and "padded" in w}
    cats = {"ctl_a_burst_window": 0, "idle": 0, "ctl_b_load_phase": 0, "ctl_b_process_other": 0,
            "ctl_a_process_other": 0, "startup": 0, "trailing": 0, "marker_or_guard": 0, "elsewhere": 0}
    idle_iv = [d["_iv"] for d in idle if d["valid"]]
    for r in ane:
        if any(ov(r["s"], r["e"], a, b) is not None for a, b in exp_w):
            continue

        def hit(ivs):
            return any(ov(r["s"], r["e"], a, b) is not None for a, b in ivs)
        if hit(ctla_w):
            cats["ctl_a_burst_window"] += 1
        elif hit(idle_iv):
            cats["idle"] += 1
        elif hit(ldb):
            cats["ctl_b_load_phase"] += 1
        elif "CTL-B" in wpad and hit([wpad["CTL-B"]]):
            cats["ctl_b_process_other"] += 1
        elif "CTL-A" in wpad and hit([wpad["CTL-A"]]):
            cats["ctl_a_process_other"] += 1
        elif r["s"] <= regions["startup"][1]:
            cats["startup"] += 1
        elif r["e"] >= regions["trailing"][0]:
            cats["trailing"] += 1
        elif hit([(a - cshift, b - cshift) for _, a, b in mk_pad_rel] + [(a - cshift, b - cshift) for _, a, b in guards]):
            cats["marker_or_guard"] += 1
        else:
            cats["elsewhere"] += 1
    res["unrelated"] = cats
    res["unrelated"]["note"] = ("ANE rows overlapping no expected CTL-B burst window, each counted once in the first "
                                "matching category; ctl_b_load_phase is CTL-B import/engine creation (model load), "
                                "not an unrelated hit in the strict sense")
    tot = sum(d["ane"] for d in idle if d["valid"])
    secs = sum(d["padded_s"] for d in idle if d["valid"])
    res["background"] = {"idle_ane_rows": tot, "idle_seconds": secs,
                         "rate_per_s": (tot / secs) if secs else None,
                         "by_window": {d["name"]: {"ane": d["ane"], "valid": d["valid"], "rate_per_s": d["ane_rate_per_s"]}
                                       for d in idle}}
    return res


# ----------------------------------------------------------------------------------------------- run-level results
def b_class(s):
    """Temporal ANE class of a preferred (B) process. R2C: 'prediction' needs every call mapped and at least one
    call with a fully contained prediction-label row; otherwise the R2B trace-native FE relation."""
    a = s.get("ane") or {}
    m = s.get("per_call_mapping") or {}
    if m.get("mapped") and m.get("calls_with_contained_prediction"):
        return "prediction"
    if m.get("mapped") and a.get("overlap_fe"):
        return "FE overlap without a contained prediction row"
    if a.get("overlap_fe") and not m.get("mapped"):
        return "FE overlap (calls not mapped)"
    if a.get("overlap_fe"):
        return "prediction"
    if a.get("prediction_windows_mapped_fallback"):
        return "prediction (mapped fallback)"
    if a.get("relation") == "load-only":
        return "load_only"
    if a.get("relation") == "process window only":
        return "other_in_window"
    return "absence"


def sensitivity(recs, P):
    """Detector sensitivity across the control recordings (1 opening, 8 closing)."""
    ctl = {k: v for k, v in recs.items() if v.get("kind") == "control"}
    names = P["control_bursts"] or sorted({n for v in ctl.values() for n in ((v.get("control") or {}).get("bursts") or {})})
    res = {"recordings": {}, "by_burst": {}, "notes": []}
    usable = []
    for k, v in sorted(ctl.items(), key=lambda kv: int(kv[0])):
        if not v.get("present"):
            res["recordings"][k] = {"present": False}
            continue
        res["recordings"][k] = {"present": True, "usable": v.get("usable"), "usable_reasons": v.get("usable_reasons"),
                                "background": (v.get("control") or {}).get("background"),
                                "unrelated": (v.get("control") or {}).get("unrelated")}
        if v.get("usable"):
            usable.append(k)
    for n in names:
        e = {"recordings": {}, "expected": 0, "detected": 0, "missed": 0, "ctl_a_matched_windows": 0,
             "ctl_a_matched_hits": 0, "ane_rows_in_expected": 0}
        lens = []
        for k in usable:
            b = (((recs[k].get("control") or {}).get("bursts") or {}).get(n)) or {}
            cb, ca = b.get("CTL-B") or {}, b.get("CTL-A") or {}
            e["recordings"][k] = {"CTL-B": {x: cb.get(x) for x in ("expected", "detected", "missed", "ane_rows",
                                                                   "prefill_tokens", "ane_lengths", "skipped", "ok",
                                                                   "metal_own_rows", "mps_rows")},
                                  "CTL-A": {x: ca.get(x) for x in ("matched_cpu_window", "unrelated_hits",
                                                                   "prefill_tokens", "skipped", "ok")}}
            if cb.get("expected"):
                e["expected"] += 1
                e["detected"] += 1 if cb.get("detected") else 0
                e["missed"] += 1 if cb.get("missed") else 0
                e["ane_rows_in_expected"] += cb.get("ane_rows") or 0
                if (cb.get("ane_lengths") or {}).get("n"):
                    lens.append(cb["ane_lengths"])
            if ca.get("matched_cpu_window"):
                e["ctl_a_matched_windows"] += 1
                e["ctl_a_matched_hits"] += ca.get("unrelated_hits") or 0
        e["detection"] = ("not evaluable" if not e["expected"] else
                          ("all expected windows detected" if e["detected"] == e["expected"] else
                           ("not detected" if not e["detected"] else "partial")))
        e["ane_lengths_per_recording"] = lens
        res["by_burst"][n] = e
    bracket = all(k in usable for k in (P.get("bracket") or ("1", "8")))
    res["bracketed"] = bracket
    res["usable_control_recordings"] = usable
    det = [n for n, e in res["by_burst"].items() if e["detection"] == "all expected windows detected"]
    part = [n for n, e in res["by_burst"].items() if e["detection"] == "partial"]
    nd = [n for n, e in res["by_burst"].items() if e["detection"] == "not detected"]
    ne = [n for n, e in res["by_burst"].items() if e["detection"] == "not evaluable"]
    fa = sum(e["ctl_a_matched_hits"] for e in res["by_burst"].values())
    bg = [res["recordings"][k].get("background") or {} for k in usable]
    idle_rows = sum(b.get("idle_ane_rows") or 0 for b in bg)
    idle_s = sum(b.get("idle_seconds") or 0 for b in bg)
    if not usable:
        status = "not evaluable"
    elif det and not (part or nd or ne):
        status = "established for every burst size" + ("" if bracket else " (not bracketed)")
    elif det or part:
        status = "partial"
    else:
        status = "not established"
    res["verdict"] = {"status": status, "detected_all_windows": det, "partial": part, "not_detected": nd,
                      "not_evaluable": ne, "ctl_a_matched_hits": fa, "idle_ane_rows": idle_rows,
                      "idle_seconds": idle_s, "idle_rate_per_s": (idle_rows / idle_s) if idle_s else None,
                      "bracketed": bracket,
                      "g6_open_for": sorted(set(part + nd + ne)) + ["principal single invocations and short bursts "
                                                                   "(different workload; never validated by the "
                                                                   "LLM control)"],
                      "evidence_level": "temporal association with an independently supported workload (ANE-1 "
                                        "energy pass, provenance only); not direct attribution",
                      "notes": ["a positive burst result cannot prove isolated calls would be visible",
                                "an empty table cannot establish non-use",
                                "CTL-A hits in matched CPU windows and idle hits are unrelated (background) hits"]}
    return res


def fixture_verdicts(specs, recs, run_hi, P):
    """Temporal ANE association per fixture; GPU participation per fixture and arm."""
    fx = {}
    for sp in specs:
        if sp["kind"] == "control":
            continue
        for ps in sp["slots"]:
            fx.setdefault(ps["fixture"], []).append((str(sp["rec"]), ps))
    tav, gpu = {}, {}
    for f, lst in sorted(fx.items()):
        recs_f = sorted({k for k, _ in lst}, key=int)
        nB = sum(1 for _, ps in lst if ps["arm"] == "B")
        fails, B, A, ctl_hits, ctl_invalid, lims = [], {}, {}, [], [], []
        hi = list(run_hi)
        for k in recs_f:
            r = recs.get(k) or {}
            if not r.get("present"):
                fails.append("recording %s absent" % k)
                continue
            hi += ["recording %s: %s" % (k, x) for x in r.get("host_invalidations") or []]
            if not r.get("usable"):
                fails.append("recording %s not usable: %s" % (k, "; ".join(r.get("usable_reasons") or [])[:300]))
        idle = {}
        for k in recs_f:
            r = recs.get(k) or {}
            for d in r.get("idle_windows") or []:
                idle["%s:%s" % (k, d["name"])] = {"ane": d["ane"], "valid": d["valid"], "reasons": d["invalid_reasons"]}
                if not d["valid"]:
                    fails.append("idle window %s of recording %s invalid: %s" % (d["name"], k,
                                                                               "; ".join(d["invalid_reasons"])))
            if r.get("reported_regions", {}).get("before_MA", {}).get("ane"):
                lims.append("recording %s: %d ANE rows before MA (startup; reported only)" % (
                    k, r["reported_regions"]["before_MA"]["ane"]))
        gp = {}
        for k, ps in lst:
            r = recs.get(k) or {}
            s = (r.get("slots") or {}).get(ps["slot"]) if r.get("present") else None
            if s is None:
                fails.append("%s (recording %s): no evidence" % (ps["slot"], k))
                continue
            if not s.get("valid"):
                fails.append("%s invalid: %s" % (ps["slot"], "; ".join(s.get("invalid_reasons") or [])))
            if s.get("overrun"):
                fails.append("%s overran its budget" % ps["slot"])
            rp = s.get("report")
            if P["mode"] in ("r2b", "r2c") and not (rp or {}).get("usable"):
                fails.append("%s: harness report unusable (sub-window controls cannot be applied as frozen)" % ps["slot"])
            fe = (s.get("signposts") or {}).get("function_execute") or {}
            if fe.get("unpaired_begins") or fe.get("unpaired_ends"):
                lims.append("%s: unpaired Function Execute signposts (%d Begin, %d End)" % (
                    ps["slot"], fe.get("unpaired_begins", 0), fe.get("unpaired_ends", 0)))
            for x in (r.get("controls") or []):
                if x["of"] != ps["slot"]:
                    continue
                if not x["valid"]:
                    ctl_invalid.append("%s %s %s: %s" % (x["of"], x["side"], x["sub"], "; ".join(x["invalid_reasons"])))
                elif x["ane"]:
                    ctl_hits.append("%s %s %s: %d ANE" % (x["of"], x["side"], x["sub"], x["ane"]))
            a = s.get("ane") or {}
            if ps["arm"] == "B":
                B[ps["slot"]] = {"recording": int(k), "class": b_class(s), "relation": a.get("relation"),
                                 "contained_fe": a.get("contained_fe"), "partial_fe": a.get("partial_fe"),
                                 "load": a.get("load"), "other_in_window": a.get("other_in_window"),
                                 "in_process_window": a.get("in_process_window"),
                                 "fe_pairs": fe.get("pairs"),
                                 "calls_mapped": (s.get("per_call_mapping") or {}).get("mapped"),
                                 "calls_with_contained_prediction":
                                     (s.get("per_call_mapping") or {}).get("calls_with_contained_prediction"),
                                 "calls": (s.get("per_call_mapping") or {}).get("calls")}
            else:
                A[ps["slot"]] = {"recording": int(k), "ane_in_process_window": a.get("in_process_window"),
                                 "ane_overlap_fe": a.get("overlap_fe"), "fe_pairs": fe.get("pairs")}
            m = s.get("metal") or {}
            mp = s.get("mps") or {}
            gk = "%s/%s" % (f, ps["arm"])
            g = gp.setdefault(gk, {"processes": [], "with_metal_compute_in_fe": [], "with_metal_any_in_fe": [],
                                   "with_mps_in_fe": [], "metal_own_rows": 0, "metal_own_compute_rows": 0,
                                   "metal_late_or_early_rows": 0, "mixed_with_ane_in_fe": []})
            g["processes"].append(ps["slot"])
            g["metal_own_rows"] += m.get("own_rows") or 0
            g["metal_own_compute_rows"] += (m.get("compute") or {}).get("rows") or 0
            g["metal_late_or_early_rows"] += (m.get("late_rows") or 0) + (m.get("early_rows") or 0)
            if (m.get("compute") or {}).get("overlap_fe"):
                g["with_metal_compute_in_fe"].append(ps["slot"])
            if (m.get("all") or {}).get("overlap_fe"):
                g["with_metal_any_in_fe"].append(ps["slot"])
            if mp.get("overlap_fe"):
                g["with_mps_in_fe"].append(ps["slot"])
            if a.get("overlap_fe") and ((m.get("all") or {}).get("overlap_fe") or mp.get("overlap_fe")):
                g["mixed_with_ane_in_fe"].append(ps["slot"])
            g.setdefault("per_process", {})[ps["slot"]] = {
                "recording": int(k), "usable_recording": bool(r.get("usable")), "valid": s.get("valid"),
                "metal_own_rows": m.get("own_rows"), "metal_compute_relation": (m.get("compute") or {}).get("relation"),
                "metal_compute_contained_fe": (m.get("compute") or {}).get("contained_fe"),
                "mps_relation": mp.get("relation"), "mps_contained_fe": mp.get("contained_fe"),
                "ane_relation": a.get("relation")}
        for gk, g in gp.items():
            n = len(g["processes"])
            ev = [p for p in g["processes"] if g["per_process"][p]["usable_recording"]]
            k1, k2 = len(set(g["with_metal_any_in_fe"])), len(set(g["with_mps_in_fe"]))
            g["metal_attributed_in_fe"] = "%d of %d" % (k1, n)
            g["mps_time_matched_in_fe"] = "%d of %d" % (k2, n)
            if not ev:
                g["status"] = "not evaluable (no usable recording)"
            elif k1:
                g["status"] = ("process-attributed Metal GPU work inside Function Execute in %d of %d processes; "
                               "MPSGraph rows (time-matched, no process column) in %d of %d" % (k1, n, k2, n))
            elif k2:
                g["status"] = ("no process-attributed Metal rows inside Function Execute; MPSGraph rows (time-matched "
                               "only) in %d of %d processes" % (k2, n))
            else:
                g["status"] = "no GPU rows inside Function Execute in %d processes" % len(ev)
            g["usable_processes"] = len(ev)
            gpu[gk] = g
        cont = []
        for s, a in A.items():
            if a["ane_in_process_window"]:
                cont.append("A window %s: %d ANE rows" % (s, a["ane_in_process_window"]))
        cont += ["control " + x for x in ctl_hits]
        cont += ["idle %s: %d ANE rows" % (k, v["ane"]) for k, v in idle.items() if v["ane"] and v["valid"]]
        if ctl_invalid:
            fails.append("invalid controls: " + "; ".join(ctl_invalid)[:400])
        classes = [v["class"] for v in B.values()]
        e = {"fixture": f, "recordings": [int(x) for x in recs_f], "preferred_processes": nB,
             "B": B, "A": A, "contamination": cont, "control_hits": ctl_hits, "invalid_controls": ctl_invalid,
             "idle": idle, "host_invalidations": hi, "validity_failures": sorted(set(fails)), "limitations": lims}
        unm = [x for x, v in B.items() if not v.get("calls_mapped")]
        if P["mode"] == "r2c" and unm:
            fails.append("preferred process(es) with unmapped calls: %s" % ", ".join(sorted(unm)))
            e["validity_failures"] = sorted(set(fails))
        valid = not fails and not hi and len(B) == nB
        e["valid"] = valid
        four = nB >= 4
        if four:
            e["level_rule"] = "four preferred processes: R2A-equivalent O-code only if every validity and control rule holds"
            if hi:
                e["classification"] = "descriptive"
                e["o_code"] = None
                e["verdict"] = "descriptive: host invalidation (R2A would report O-8): " + "; ".join(hi)
            elif not valid:
                e["classification"] = "descriptive"
                e["o_code"] = None
                e["verdict"] = "descriptive: validity or control rule not met; B classes %s" % (
                    ", ".join("%s=%s" % kv for kv in sorted((s, v["class"]) for s, v in B.items())) or "none")
            else:
                e["classification"] = "R2A-equivalent"
                if cont:
                    e["o_code"], e["verdict"] = "O-4", "contamination: " + "; ".join(cont)
                elif all(c == "prediction" for c in classes) and len(classes) == nB:
                    e["o_code"], e["verdict"] = "O-5", ("ANE intervals overlap Function Execute in all %d preferred "
                                                        "processes; A windows, controls and idle windows clean "
                                                        "(temporal association only)" % nB)
                elif all(c == "absence" for c in classes) and len(classes) == nB:
                    e["o_code"], e["verdict"] = "O-3", ("observed absence in all %d preferred processes with clean A "
                                                        "windows, controls and idle windows; sensitivity caveat (G-6)"
                                                        % nB)
                else:
                    e["o_code"], e["verdict"] = "O-9", "mixed or inconclusive: " + ", ".join(
                        "%s=%s" % kv for kv in sorted((s, v["class"]) for s, v in B.items()))
            e["O-6"] = "see direct attribution"
            e["O-7"] = "see GPU participation"
        else:
            e["level_rule"] = ("%d preferred process(es): a clean association is exploratory only (never pooled "
                               "across profiles to reach four)" % nB)
            e["o_code"] = None
            if hi:
                e["classification"] = "descriptive"
                e["verdict"] = "descriptive: host invalidation: " + "; ".join(hi)
            elif not valid:
                e["classification"] = "descriptive"
                e["verdict"] = "descriptive: not evaluable as a replicated comparison; B classes %s" % (
                    ", ".join("%s=%s" % kv for kv in sorted((s, v["class"]) for s, v in B.items())) or "none")
            elif cont:
                e["classification"] = "descriptive"
                e["verdict"] = "descriptive: contaminated (" + "; ".join(cont) + ")"
            elif classes and all(c == "prediction" for c in classes):
                e["classification"] = "exploratory"
                e["verdict"] = "exploratory association (%d of %d preferred processes; temporal only)" % (
                    len(classes), nB)
            elif classes and all(c == "absence" for c in classes):
                e["classification"] = "exploratory"
                e["verdict"] = "exploratory replicated absence (sensitivity caveat G-6)"
            else:
                e["classification"] = "descriptive"
                e["verdict"] = "descriptive: mixed (" + ", ".join(
                    "%s=%s" % kv for kv in sorted((s, v["class"]) for s, v in B.items())) + ")"
        tav[f] = e
    return tav, gpu


def completeness(specs, recs, present_dirs):
    res = {"recordings": {}, "missing_recordings": [], "not_usable": [], "empty_slots": [], "unmapped_slots": [],
           "signpost_gaps": [], "late_events": []}
    for sp in specs:
        k = str(sp["rec"])
        r = recs.get(k) or {}
        if not r.get("present"):
            res["missing_recordings"].append(sp["rec"])
            res["recordings"][k] = {"present": False}
            continue
        res["recordings"][k] = {"present": True, "kind": sp["kind"], "usable": r.get("usable"),
                                "reasons": r.get("usable_reasons"),
                                "critical": {n: v.get("status") for n, v in (r.get("critical_exports") or {}).items()},
                                "alignment_residual_ms": (r.get("alignment") or {}).get("residual_ms"),
                                "end_reason": (r.get("toc") or {}).get("end_reason")}
        if not r.get("usable"):
            res["not_usable"].append(sp["rec"])
        for s, w in (r.get("slots") or {}).items():
            if not w.get("present"):
                res["empty_slots"].append(s)
            elif w.get("pid_in_processes_export") is False:
                res["unmapped_slots"].append(s)
            fe = (w.get("signposts") or {}).get("function_execute") or {}
            if fe.get("unpaired_begins") or fe.get("unpaired_ends"):
                res["signpost_gaps"].append("%s: %d unpaired Begin, %d unpaired End" % (
                    s, fe["unpaired_begins"], fe["unpaired_ends"]))
            jn = (w.get("fe_join") or {}).get("call_order") or {}
            if w.get("kind") == "principal" and jn and not jn.get("fe_pairs_equal_calls") and w.get("report") and \
                    (w.get("report") or {}).get("usable"):
                res["signpost_gaps"].append("%s: %s FE pairs vs %s harness calls" % (s, jn.get("fe_pairs"),
                                                                                    jn.get("calls_listed")))
            lr = ((w.get("signposts") or {}).get("late_rows") or 0) + ((w.get("metal") or {}).get("late_rows") or 0)
            if lr:
                res["late_events"].append("%s: %d own rows after the padded exit" % (s, lr))
    n = len(specs)
    ok = [sp["rec"] for sp in specs if (recs.get(str(sp["rec"])) or {}).get("usable")]
    res["usable_recordings"] = ok
    if len(ok) == n and not res["empty_slots"] and not res["unmapped_slots"]:
        res["status"] = "complete" + (" (with signpost gaps)" if res["signpost_gaps"] else "")
    elif ok:
        res["status"] = "partial"
    else:
        res["status"] = "unavailable"
    extra = sorted(set(present_dirs) - {sp["dir"] for sp in specs})
    if extra:
        res["unplanned_directories"] = extra
    return res


def direct_attribution(recs):
    cols, pidrows = set(), 0
    for r in recs.values():
        a = r.get("ane") or {}
        cols.update(a.get("columns") or [])
        pidrows += a.get("rows_with_slot_pid") or 0
    st = {"O-6": "not available", "ane_columns_seen": sorted(cols), "ane_rows_carrying_a_slot_pid": pidrows,
          "reason": "no exported table carries a documented invocation-to-device link (request id or explicit runtime "
                    "mapping); ANE intervals are system-wide; never inferred from timing, numerical signatures or the "
                    "preference flag"}
    if pidrows:
        st["note"] = "some ANE rows carry a slot PID: process-level attribution only, not an invocation-to-device link"
    st["metal"] = "process-attributed Metal rows (process column) are reported under GPU participation (O-7); they " \
                  "attribute GPU work to a process, not an invocation"
    return st


def carry_numeric(path):
    if not path:
        return {"supplied": False, "status": "not supplied; numerical correctness is evaluated outside this tool"}
    try:
        d = load_json(path)
        return {"supplied": True, "file": os.path.basename(path), "sha256": sha256_file(path), "content": d,
                "status": "carried as supplied; not evaluated here"}
    except (OSError, ValueError) as e:
        return {"supplied": True, "file": os.path.basename(path), "status": "unreadable: %s" % str(e)[:120]}


# ---------------------------------------------------------------------------------------------- R2C additions
ANE_PRED_LABEL = "Neural Engine Prediction"
BINS_86 = (("first", 0, 0), ("early", 1, 15), ("late", 16, 85), ("final", 85, 85))
PER_CALL_COLUMNS = ["rec", "slot", "profile", "arm", "pid", "call_index", "segment", "function", "call_in_segment",
                    "call_on_function", "mapped", "fe_begin_ns", "fe_end_ns", "ane_pred_contained", "ane_pred_partial",
                    "ane_compile_overlap", "ane_load_overlap", "ane_other_overlap", "metal_own_overlap", "mps_overlap",
                    "class", "ctl_minus_pred_contained", "ctl_plus_pred_contained", "offset_from_median_ms"]


def ane_label_class(lab):
    """Plan analysis.ane_labels on the formatted event-label text."""
    lab = lab or ""
    if lab == ANE_PRED_LABEL:
        return "prediction"
    if lab.startswith("Neural Engine Compile"):
        return "compile"
    if lab.startswith("Neural Engine Load"):
        return "load"
    return "other"


def control_shifts(subs, rule, L, E, at, G, m, sep):
    """Per sub-window shifts (relative ns) for C- and C+, and the packed span (compact rule only).
    whole: every sub-window by -(G + m + D) and +(D + m), D = E - L (the R2B rule).
    compact: the active sub-windows keep their own durations and order and are packed with separation sep; C+ starts
    at E + m, C- ends at at - G - m (m = control_margin_s)."""
    D = E - L
    n = len(subs)
    if rule != "compact":
        return [-(G + m + D)] * n, [D + m] * n, None
    order = sorted(range(n), key=lambda i: subs[i]["rel"][0])
    span = sum(subs[i]["rel"][1] - subs[i]["rel"][0] for i in order) + max(0, n - 1) * sep
    minus, plus = [0] * n, [0] * n
    cur_p, cur_m = E + m, at - G - m - span
    for i in order:
        d = subs[i]["rel"][1] - subs[i]["rel"][0]
        plus[i] = cur_p - subs[i]["rel"][0]
        minus[i] = cur_m - subs[i]["rel"][0]
        cur_p += d + sep
        cur_m += d + sep
    return minus, plus, span


def r2c_specs(plan):
    rec = plan["recording"]
    pt, ct = plan["principal_timing"], plan["control_timing"]
    arms = plan.get("arms") or {}
    prof = plan["profiles"]
    bud = pt["process_window_budget_s"]
    ctl_recs = [str(r["rec"]) for r in plan["recordings"] if r["kind"] == "control"]
    P = {"mode": "r2c", "delta_ns": int(round(float(plan["delta_ms"]) * 1e6)), "delta_ms": plan["delta_ms"],
         "guard_lead_s": float(rec["guard_lead_s"]), "margin_s": float(pt["control_margin_s"]),
         "jitter_s": float(rec.get("jitter_allow_s", 0.25)), "time_limit_s": float(rec["time_limit_s"]),
         "critical": list(plan["critical_exports"]), "end_reason_gating": True, "fixture_bursts": [],
         "control_bursts": [b[0] for b in (plan.get("control_process_protocol") or {}).get("bursts") or []],
         "map_tol_ns": int(round(float((plan.get("analysis") or {}).get("map_tolerance_ms", 5)) * 1e6)),
         "compact_max_span_s": float(pt["compact_max_span_s"]), "compact_sep_s": float(pt["compact_separation_s"]),
         "bracket": (ctl_recs[0], ctl_recs[-1]) if ctl_recs else ("1", "14")}
    specs, idx = [], 0
    for r in plan["recordings"]:
        kind = r["kind"]
        tim = pt if kind == "principal" else ct
        slots = []
        for sid, fx, arm, at in r["slots"]:
            idx += 1
            if kind == "principal":
                pr = prof[fx]
                rule = pr["control_rule"]
                slots.append({"slot": sid, "fixture": fx, "arm": arm, "at_s": float(at), "index": idx,
                              "policy": (arms.get(arm) or {}).get("policy"), "kind": kind, "rule": rule,
                              "design": pr["design"], "budget_s": float(bud[rule]), "calls_planned": int(pr["calls"])})
            else:
                slots.append({"slot": sid, "fixture": fx, "arm": arm, "at_s": float(at), "index": idx,
                              "policy": CONTROL_POLICY.get(fx), "kind": kind, "rule": None, "design": "control",
                              "budget_s": float(ct["process_deadline_s"]), "calls_planned": None})
        idle = [(n, float(a), float(b)) for n, a, b in tim["idle_windows"]]
        specs.append({"rec": int(r["rec"]), "kind": kind, "dir": "block-%d" % int(r["rec"]), "slots": slots,
                      "idle": idle, "startup_end_s": min(a for _, a, _ in idle),
                      "markers": [(n, float(a)) for n, a in rec["markers"]],
                      "marker_len_s": float(rec["marker_length_s"]),
                      "report": "harness" if kind == "principal" else "control",
                      "budget_s": float(bud["whole"] if kind == "principal" else ct["process_deadline_s"]),
                      "shifted_controls": kind == "principal", "slot_at_s": list(tim["slot_at_s"])})
    return specs, P


def percall_layer(W, ane_ok, mps_rows, metal_own, controls, t0, cshift, P, out):
    """Per-call joins for every principal slot (trace-native). Sets w['per_call'], w['per_call_mapping'] and
    w['per_segment']; returns totals."""
    tol = P["map_tol_ns"]
    crit = out.get("critical_exports") or {}

    def have(name):
        return bool((crit.get(name) or {}).get("evidence"))
    h_ane, h_metal, h_mps = have("ane-hw-intervals"), have("metal-gpu-intervals"), have("mps-hw-intervals")
    h_fe = have("os-signpost-DefaultProfiler")  # the Function Execute source: incomplete -> no per-call mapping
    by = {k: IvIndex([(r["s"], r["e"]) for r in ane_ok if r.get("lclass") == k])
          for k in ("prediction", "compile", "load", "other")}
    ctl_by = {(x["of"], x["side"], x["sub"]): x for x in controls}
    tot = {"slots": 0, "calls": 0, "mapped_calls": 0, "tables": {"ane-hw-intervals": h_ane, "metal-gpu-intervals": h_metal,
                                                                  "mps-hw-intervals": h_mps, "os-signpost-DefaultProfiler": h_fe}}
    for s, w in W.items():
        if w.get("kind") != "principal" or w.get("pid") is None or "_fe" not in w:
            continue
        calls = w.get("_calls") or []
        fe = w["_fe"]
        n = len(calls)
        m = {"calls": n, "fe_pairs": len(fe), "mapped": False, "reason": None, "tolerance_ms": tol / 1e6,
             "calls_planned": w.get("calls_planned"), "rule": "order, equal counts, |FE begin offset - median| <= tolerance"}
        offs = None
        if not n:
            m["reason"] = "no harness calls listed (report absent or unusable)"
        elif not h_fe:
            m["reason"] = "Function Execute table (os-signpost DefaultProfiler) missing or incomplete"
        elif t0 is None:
            m["reason"] = "no recording-start clock"
        elif len(fe) == n or (w.get("_failed") and len(fe) == n + 1):
            offs = [fe[i][0] - (calls[i]["b"] - t0 - cshift) for i in range(n)]
            med = sorted(offs)[(n - 1) // 2]
            dev = max(abs(o - med) for o in offs)
            m.update(median_offset_ms=med / 1e6, max_abs_offset_ms=max(abs(o) for o in offs) / 1e6,
                     max_dev_from_median_ms=dev / 1e6)
            if len(fe) == n + 1:
                m["trailing_fe_pair"] = "one more Function Execute pair than listed calls (the report's failed call)"
            if dev <= tol:
                m["mapped"] = True
            else:
                m["reason"] = "FE begins deviate up to %.3f ms from the median offset (> %s ms)" % (dev / 1e6, tol / 1e6)
            offs = [o - med for o in offs]
        else:
            m["reason"] = "%d Function Execute pairs for %d listed calls" % (len(fe), n)
        if w.get("calls_planned") is not None and n != w["calls_planned"]:
            m["note"] = "%d of %d planned calls listed" % (n, w["calls_planned"])
        pid = int(w["pid"])
        mps_i = IvIndex([(r["s"], r["e"]) for r in mps_rows if r["pid"] in (None, pid)])
        own_i = IvIndex([(r["s"], r["e"]) for r in metal_own if r["pid"] == pid])
        rows = []
        for i, c in enumerate(calls):
            r = {"call_index": c["index"], "segment": c["segment"], "function": c["function"],
                 "call_in_segment": c["call_in_segment"], "call_on_function": c["call_on_function"], "mapped": m["mapped"]}
            if not m["mapped"]:
                r["class"] = "unmapped"
                rows.append(r)
                continue
            a, b = fe[i]
            r.update(fe_begin_ns=a, fe_end_ns=b, offset_from_median_ms=round(offs[i] / 1e6, 6))
            if h_ane:
                hp = by["prediction"].hits(a, b)
                kc = sum(1 for x0, x1 in hp if a <= x0 and x1 <= b)
                r.update(ane_pred_contained=kc, ane_pred_partial=len(hp) - kc,
                         ane_compile_overlap=len(by["compile"].hits(a, b)), ane_load_overlap=len(by["load"].hits(a, b)),
                         ane_other_overlap=len(by["other"].hits(a, b)))
            else:
                r.update(ane_pred_contained=None, ane_pred_partial=None, ane_compile_overlap=None,
                         ane_load_overlap=None, ane_other_overlap=None)
            r["metal_own_overlap"] = len(own_i.hits(a, b)) if h_metal else None
            r["mps_overlap"] = len(mps_i.hits(a, b)) if h_mps else None
            if not (h_ane and h_metal and h_mps):
                r["class"] = "unavailable"
            else:
                an = r["ane_pred_contained"] > 0
                gp = r["metal_own_overlap"] > 0 or r["mps_overlap"] > 0
                r["class"] = "both" if an and gp else ("ANE-only" if an else ("GPU-only" if gp else "neither"))
            for side, key in (("C-", "ctl_minus_pred_contained"), ("C+", "ctl_plus_pred_contained")):
                x = ctl_by.get((s, side, c["segment"]))
                if x is None or not x.get("valid") or not h_ane:
                    r[key] = None
                else:
                    a2, b2 = a + x["shift_ns"], b + x["shift_ns"]
                    r[key] = sum(1 for x0, x1 in by["prediction"].hits(a2, b2) if a2 <= x0 and x1 <= b2)
            rows.append(r)
        ok_ane = m["mapped"] and h_ane
        m["calls_with_contained_prediction"] = (sum(1 for r in rows if r["ane_pred_contained"] > 0) if ok_ane else None)
        m["calls_with_partial_only"] = (sum(1 for r in rows if r["ane_pred_contained"] == 0 and r["ane_pred_partial"] > 0)
                                        if ok_ane else None)
        m["calls_without_contained_prediction"] = ([r["call_index"] for r in rows if r["ane_pred_contained"] == 0]
                                                   if ok_ane else None)
        cc = {}
        for r in rows:
            cc[r["class"]] = cc.get(r["class"], 0) + 1
        m["class_counts"] = cc
        m["chance_hits"] = {side: {"calls_with_valid_control": sum(1 for r in rows if r.get(key) is not None),
                                   "calls_with_contained_prediction": sum(1 for r in rows if (r.get(key) or 0) > 0)}
                            for side, key in (("C-", "ctl_minus_pred_contained"), ("C+", "ctl_plus_pred_contained"))}
        segs, order = {}, []
        for i, (r, c) in enumerate(zip(rows, calls)):
            if c["segment"] not in segs:
                order.append(c["segment"])
                prev = calls[i - 1]["e"] if i else None
                segs[c["segment"]] = {"segment": c["segment"], "function": c["function"], "rows": [],
                                      "actual_gap_ms": round((c["b"] - prev) / 1e6, 6) if prev is not None else None}
            segs[c["segment"]]["rows"].append(r)
        per_seg = []
        for name in order:
            d = segs[name]
            rs = d.pop("rows")
            d.update(calls=len(rs), mapped=m["mapped"])
            if ok_ane:
                hits = [r["ane_pred_contained"] > 0 for r in rs]
                d.update(contained=sum(hits), first_call_hit=hits[0], rest_contained=sum(hits[1:]),
                         first_hit_at=next((k for k, h in enumerate(hits) if h), None),
                         first4_contained=sum(hits[:4]), partial_only=sum(1 for r in rs if r["ane_pred_contained"] == 0
                                                                          and r["ane_pred_partial"] > 0))
            else:
                d.update(contained=None, first_call_hit=None, rest_contained=None, first_hit_at=None,
                         first4_contained=None, partial_only=None)
            per_seg.append(d)
        w["per_call"] = rows
        w["per_call_mapping"] = m
        w["per_segment"] = per_seg
        tot["slots"] += 1
        tot["calls"] += n
        tot["mapped_calls"] += n if m["mapped"] else 0
    return tot


def _acc(dst, rows):
    """Add calls / mapped / contained (primary hit) counts of per-call rows to dst; contained is null when any mapped
    call lacks the ANE table."""
    dst["calls"] = dst.get("calls", 0) + len(rows)
    mp = [r for r in rows if r.get("mapped")]
    dst["mapped"] = dst.get("mapped", 0) + len(mp)
    if any(r.get("ane_pred_contained") is None for r in mp):
        dst["contained"] = None
        dst["incomplete"] = True
    elif dst.get("contained", 0) is not None:
        dst["contained"] = dst.get("contained", 0) + sum(1 for r in mp if r["ane_pred_contained"] > 0)
    dst["partial_only"] = dst.get("partial_only", 0) + sum(1 for r in mp if r.get("ane_pred_contained") == 0
                                                            and (r.get("ane_pred_partial") or 0) > 0)
    for r in rows:
        dst.setdefault("classes", {})
        dst["classes"][r.get("class")] = dst["classes"].get(r.get("class"), 0) + 1
    for key, side in (("ctl_minus_pred_contained", "C-"), ("ctl_plus_pred_contained", "C+")):
        c = dst.setdefault("chance_" + side, {"calls_with_valid_control": 0, "calls_with_contained_prediction": 0})
        c["calls_with_valid_control"] += sum(1 for r in mp if r.get(key) is not None)
        c["calls_with_contained_prediction"] += sum(1 for r in mp if (r.get(key) or 0) > 0)
    dst["complete"] = dst.get("complete", True) and len(mp) == len(rows)
    return dst


def _bins(rows):
    out = {}
    for name, lo, hi in BINS_86:
        d = _acc({}, [r for r in rows if lo <= (r.get("call_index") if r.get("call_index") is not None else -1) <= hi])
        if d["calls"] and not d["mapped"]:
            d["contained"] = d["partial_only"] = None  # no mapped call: missing evidence, never a zero
        out[name] = d
    return out


def r2c_summaries(specs, recs, P):
    """Per-process records and per-condition counts. Counts only: calls are nested in processes and recordings."""
    procs, groups, bins, r2c2, r2c3, r2c4 = [], {}, {}, {}, {}, {}
    for sp in specs:
        if sp["kind"] == "control":
            continue
        r = recs.get(str(sp["rec"])) or {}
        for ps in sp["slots"]:
            w = (r.get("slots") or {}).get(ps["slot"]) if r.get("present") else None
            rows = (w or {}).get("per_call") or []
            m = (w or {}).get("per_call_mapping") or {}
            pr = {"rec": sp["rec"], "slot": ps["slot"], "profile": ps["fixture"], "design": ps.get("design"),
                  "arm": ps["arm"], "pid": (w or {}).get("pid"), "present": bool(w and w.get("present")),
                  "valid": (w or {}).get("valid"), "recording_usable": bool(r.get("usable")),
                  "duration_s": (w or {}).get("duration_s"), "calls_planned": ps.get("calls_planned"),
                  "process_mapped": m.get("mapped"), "mapping_reason": m.get("reason"),
                  "max_dev_from_median_ms": m.get("max_dev_from_median_ms"), "max_abs_offset_ms": m.get("max_abs_offset_ms"),
                  "calls_without_contained_prediction": m.get("calls_without_contained_prediction"),
                  "compact_packed_span_s": (w or {}).get("compact_packed_span_s")}
            _acc(pr, rows)
            if not m.get("mapped"):
                pr["contained"] = pr["partial_only"] = None  # unmapped process: missing evidence, never a zero
            pr["segments"] = (w or {}).get("per_segment") or []
            if ps.get("calls_planned") == 86:
                pr["bins"] = _bins(rows)
                gb = bins.setdefault("%s/%s" % (ps["fixture"], ps["arm"]), {})
                for name, _lo, _hi in BINS_86:
                    _acc(gb.setdefault(name, {}), [x for x in rows if _lo <= (x.get("call_index") if x.get("call_index")
                                                                               is not None else -1) <= _hi])
            procs.append(pr)
            _acc(groups.setdefault("%s/%s" % (ps["fixture"], ps["arm"]), {}), rows)
            seg = {d["segment"]: d for d in pr["segments"]}
            if ps.get("design") == "R2C-2":
                e = {"slot": ps["slot"], "rec": sp["rec"], "profile": ps["fixture"], "arm": ps["arm"], "mapped": m.get("mapped"),
                     "process_first_hit": (seg.get("warm") or {}).get("first_call_hit"),
                     "function_first_hit": (seg.get("fresh") or {}).get("first_call_hit"),
                     "epochs": {k: {x: (seg.get(k) or {}).get(x) for x in ("first_call_hit", "first4_contained", "contained",
                                                                            "calls", "actual_gap_ms", "first_hit_at",
                                                                            "partial_only")}
                                for k in ("warm", "continue", "fresh")}}
                r2c2.setdefault(ps["arm"], []).append(e)
            if ps.get("design") == "R2C-3":
                gaps = {}
                for d in pr["segments"]:
                    if d["segment"].startswith("after-"):
                        gaps[d["segment"]] = {x: d.get(x) for x in ("actual_gap_ms", "first_call_hit", "rest_contained",
                                                                     "first_hit_at", "calls", "contained", "partial_only")}
                r2c3.setdefault(ps["arm"], []).append({"slot": ps["slot"], "rec": sp["rec"], "profile": ps["fixture"],
                                                       "mapped": m.get("mapped"), "warm": {x: (seg.get("warm") or {}).get(x)
                                                       for x in ("first_call_hit", "contained", "calls", "first_hit_at")},
                                                       "gaps": gaps,
                                                       "order": [d["segment"] for d in pr["segments"]][1:]})
            if ps.get("design") == "R2C-4":
                r2c4.setdefault(ps["fixture"], {}).setdefault(ps["arm"], []).append(
                    {"slot": ps["slot"], "rec": sp["rec"], "mapped": m.get("mapped"), "bins": pr.get("bins")})
    # per-condition aggregates (sums over processes; never tests)
    r2c2_agg = {}
    for arm, lst in r2c2.items():
        a = {"processes": len(lst), "mapped_processes": sum(1 for e in lst if e["mapped"])}
        for k in ("warm", "continue", "fresh"):
            ok = [e for e in lst if e["mapped"] and e["epochs"][k]["first_call_hit"] is not None]
            a[k] = {"processes": len(ok), "first_call_hits": sum(1 for e in ok if e["epochs"][k]["first_call_hit"]),
                    "first4_contained": sum(e["epochs"][k]["first4_contained"] for e in ok),
                    "contained": sum(e["epochs"][k]["contained"] for e in ok), "calls": sum(e["epochs"][k]["calls"] for e in ok)}
        a["paired_fresh_minus_continue_first4"] = [(e["slot"], e["epochs"]["fresh"]["first4_contained"] -
                                                    e["epochs"]["continue"]["first4_contained"]) for e in lst
                                                   if e["mapped"] and e["epochs"]["fresh"]["first4_contained"] is not None
                                                   and e["epochs"]["continue"]["first4_contained"] is not None]
        r2c2_agg[arm] = a
    r2c3_agg = {}
    for arm, lst in r2c3.items():
        a = {}
        for e in lst:
            if not e["mapped"]:
                continue
            for g, d in e["gaps"].items():
                x = a.setdefault(g, {"processes": 0, "first_call_hits": 0, "rest_contained": 0, "rest_calls": 0,
                                     "actual_gap_ms": []})
                x["processes"] += 1
                x["first_call_hits"] += 1 if d["first_call_hit"] else 0
                x["rest_contained"] += d["rest_contained"] or 0
                x["rest_calls"] += (d["calls"] or 1) - 1
                x["actual_gap_ms"].append(d["actual_gap_ms"])
        r2c3_agg[arm] = a
    return {"processes": procs, "groups": groups, "bins_86": bins, "r2c2": {"per_process": r2c2, "by_arm": r2c2_agg},
            "r2c3": {"per_process": r2c3, "by_arm_gap": r2c3_agg}, "r2c4": r2c4,
            "definitions": {"contained": "calls with at least one prediction-label ANE row fully inside the call's "
                                         "Function Execute window (primary hit)",
                            "partial_only": "calls with no contained prediction row but a partially overlapping one",
                            "bins": [list(b) for b in BINS_86],
                            "chance": "the call's FE window translated by its sub-window's C- / C+ control shift; "
                                      "counted only where that control is valid",
                            "statistics": "counts and paired per-process contrasts only; no test treats calls as "
                                          "independent replications; no threshold; no call removed"}}


R2B_EXPECTED = {"missing": {"R6S2": [0, 3], "R6S3": [0, 3, 5, 11, 15], "R7S1": [0], "R7S4": [0]},
                "contained": 335, "calls": 344, "bins": {"first": [0, 4], "early": [55, 60], "late": [280, 280],
                                                         "final": [4, 4]}, "A_contained": 0}


def r2b_facts(summ):
    """The R2B per-call facts the replay must reproduce (R2B-6, arms B and A)."""
    got = {"missing": {}, "B": summ["groups"].get("R2B-6/B"), "A": summ["groups"].get("R2B-6/A")}
    for p in summ["processes"]:
        if p["profile"] == "R2B-6" and p["arm"] == "B":
            got["missing"][p["slot"]] = p.get("calls_without_contained_prediction")
    bb = summ["bins_86"].get("R2B-6/B") or {}
    got["bins"] = {k: [(bb.get(k) or {}).get("contained"), (bb.get(k) or {}).get("mapped")] for k in R2B_EXPECTED["bins"]}
    ok = {"missing": got["missing"] == R2B_EXPECTED["missing"],
          "contained": (got["B"] or {}).get("contained") == 335 and (got["B"] or {}).get("calls") == 344
          and (got["B"] or {}).get("mapped") == 344,
          "bins": got["bins"] == R2B_EXPECTED["bins"], "A_contained": (got["A"] or {}).get("contained") == 0}
    return {"expected": R2B_EXPECTED, "got": got, "match": ok, "all_match": all(ok.values())}


def write_tables(out, d):
    import csv
    os.mkdir(d, 0o700)
    with open(os.path.join(d, "per-call.csv"), "x", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(PER_CALL_COLUMNS)
        for k in sorted(out["recordings"], key=int):
            r = out["recordings"][k]
            for s, w in sorted((r.get("slots") or {}).items(), key=lambda kv: kv[1].get("index") or 0):
                for c in w.get("per_call") or []:
                    row = dict(c, rec=int(k), slot=s, profile=w.get("fixture"), arm=w.get("arm"), pid=w.get("pid"))
                    cw.writerow(["" if row.get(x) is None else (str(row[x]).lower() if isinstance(row.get(x), bool) else row[x])
                                 for x in PER_CALL_COLUMNS])
    cols = ["rec", "slot", "profile", "design", "arm", "pid", "present", "valid", "recording_usable", "duration_s",
            "calls_planned", "calls", "process_mapped", "mapped", "contained", "partial_only", "mapping_reason", "max_dev_from_median_ms",
            "max_abs_offset_ms", "compact_packed_span_s"]
    with open(os.path.join(d, "per-process.csv"), "x", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(cols + ["chance_C-", "chance_C+"])
        for p in (out.get("r2c") or {}).get("processes") or []:
            cw.writerow(["" if p.get(x) is None else p.get(x) for x in cols] +
                        [(p.get("chance_C-") or {}).get("calls_with_contained_prediction"),
                         (p.get("chance_C+") or {}).get("calls_with_contained_prediction")])
    scols = ["segment", "function", "calls", "mapped", "actual_gap_ms", "contained", "first_call_hit", "rest_contained",
             "first_hit_at", "first4_contained", "partial_only"]
    with open(os.path.join(d, "per-segment.csv"), "x", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["rec", "slot", "profile", "arm"] + scols)
        for p in (out.get("r2c") or {}).get("processes") or []:
            for sg in p.get("segments") or []:
                cw.writerow([p["rec"], p["slot"], p["profile"], p["arm"]] + ["" if sg.get(x) is None else sg.get(x) for x in scols])
    for fn in os.listdir(d):
        os.chmod(os.path.join(d, fn), 0o444)


# ---------------------------------------------------------------------------------------------------------- run
def analyze_run(run, plan_path, mode, numeric=None):
    plan = load_json(plan_path)
    specs, P = (r2c_specs(plan) if mode == "r2c" else r2b_specs(plan))
    out = {"tool": TOOL, "schema": OUT_SCHEMA, "mode": "analyze" if mode == "r2c" else "r2b-compat",
           "tool_sha256": sha256_file(os.path.abspath(__file__)), "derived_from_r2b_analyzer_sha256": DERIVED_FROM_R2B_SHA256,
           "r2b_derived_from_r2a_analyzer_sha256": DERIVED_FROM_SHA256, "map_tolerance_ms": P["map_tol_ns"] / 1e6,
           "plan_file": os.path.basename(plan_path), "plan_sha256": sha256_file(plan_path),
           "run_dir": os.path.basename(os.path.normpath(run)), "delta_ms": P["delta_ms"], "warnings": [],
           "limitations": [], "recordings": {}}
    if not os.path.isdir(run):
        raise OSError("run directory not found: %s" % os.path.basename(os.path.normpath(run)))
    run_dr = None
    p = os.path.join(run, "driver-result.json")
    if os.path.exists(p):
        try:
            run_dr = load_json(p)
            out["run_driver_result"] = {"sha256": sha256_file(p), "run_id": run_dr.get("run_id"),
                                        "outcome": run_dr.get("outcome"), "exit_code": run_dr.get("exit_code"),
                                        "host_invalidations": run_dr.get("host_invalidations"),
                                        "stop": run_dr.get("stop")}
        except (OSError, ValueError) as e:
            out["warnings"].append("run-level driver-result.json unreadable: %s" % str(e)[:120])
    else:
        out["warnings"].append("run-level driver-result.json absent")
    run_hi = []
    if isinstance(run_dr, dict):
        run_hi = ["run: %s" % x for x in (run_dr.get("host_invalidations") or [])]
        st = run_dr.get("stop") if isinstance(run_dr.get("stop"), dict) else {}
        if st.get("rule") == "S-3" and not run_hi:
            run_hi.append("run: stop rule S-3: %s" % st.get("reason"))
    present_dirs = [os.path.basename(d) for d in glob.glob(os.path.join(run, "block-*")) if os.path.isdir(d)]
    errors, readable = [], 0
    for sp in specs:
        k = str(sp["rec"])
        bdir = os.path.join(run, sp["dir"])
        if not os.path.isdir(bdir):
            out["recordings"][k] = {"present": False, "kind": sp["kind"], "usable": False,
                                    "usable_reasons": ["recording directory absent"]}
            continue
        brp = os.path.join(bdir, "block-result.json")
        try:
            dr = load_json(brp)
            if not isinstance(dr, dict):
                raise ValueError("block-result.json is not an object")
        except (OSError, ValueError) as e:
            out["recordings"][k] = {"present": True, "kind": sp["kind"], "usable": False,
                                    "usable_reasons": ["block-result.json unreadable: %s" % str(e)[:160]]}
            continue
        readable += 1
        try:
            res = analyze_recording(bdir, dr, sp, P)
            res["present"] = True
            res["block_result_sha256"] = sha256_file(brp)
            out["recordings"][k] = res
        except (OSError, ValueError, KeyError) as e:
            out["recordings"][k] = {"present": True, "kind": sp["kind"], "usable": False,
                                    "usable_reasons": ["inputs unreadable: %s: %s" % (type(e).__name__, str(e)[:200])]}
        except Exception as e:  # a tool defect is not evidence
            import traceback
            errors.append("recording %s: %s: %s" % (k, type(e).__name__, str(e)[:300]))
            out["recordings"][k] = {"present": True, "kind": sp["kind"], "usable": False, "analysis_error": errors[-1],
                                    "traceback": traceback.format_exc().splitlines()[-8:],
                                    "usable_reasons": ["analyzer defect"]}
    recs = out["recordings"]
    tav, gpu = fixture_verdicts(specs, recs, run_hi, P)
    sens = sensitivity(recs, P) if any(sp["kind"] == "control" for sp in specs) else None
    comp = completeness(specs, recs, present_dirs)
    v = {"numerical correctness": carry_numeric(numeric),
         "trace completeness": comp,
         "detector sensitivity": (sens or {}).get("verdict") if sens else
         {"status": "not part of this run (no control recordings)"},
         "GPU participation": {"by_fixture_arm": gpu, "O-7": "reported separately per process",
                               "note": "process attribution only through the Metal process column; MPS rows carry no "
                                       "process and are matched only by trace-native time to the process's own Function "
                                       "Execute pairs; GPU and ANE participation are not mutually exclusive; durations "
                                       "never estimate device share"},
         "temporal ANE association": {"by_fixture": tav,
                                      "note": "trace-native: ANE intervals vs the PID's own Function Execute pairs; "
                                              "numerical differences are never device evidence"},
         "direct attribution": direct_attribution(recs)}
    out["verdicts"] = v
    out["sensitivity"] = sens
    out["host_invalidations"] = run_hi
    if errors:
        out["analysis_errors"] = errors
    out["r2c"] = r2c_summaries(specs, recs, P)
    if mode == "r2b":
        out["r2b_replay_check"] = r2b_facts(out["r2c"])
    rc = 4 if errors else (3 if not readable else 0)
    return out, rc


def r2a_facts(recs, specs):
    """The sealed R2A facts that the replay must reproduce."""
    exp = {"ane_rows": {"1": 0, "2": 0}, "B": ["B1S2", "B1S3", "B2S1", "B2S4"], "A": ["B1S1", "B1S4", "B2S2", "B2S3"]}
    got, ok = {"ane_rows": {}, "slots": {}}, {}
    for k in ("1", "2"):
        got["ane_rows"][k] = (recs.get(k) or {}).get("ane", {}).get("rows")
        ok["ane_rows_" + k] = got["ane_rows"][k] == 0
    for k in ("1", "2"):
        for s, w in ((recs.get(k) or {}).get("slots") or {}).items():
            m, mp = w.get("metal") or {}, w.get("mps") or {}
            g = {"arm": w.get("arm"), "fe_pairs": ((w.get("signposts") or {}).get("function_execute") or {}).get("pairs"),
                 "own_signpost_rows": (w.get("signposts") or {}).get("own_rows"),
                 "metal_own_rows": m.get("own_rows"), "metal_own_compute_rows": (m.get("compute") or {}).get("rows"),
                 "metal_own_in_signpost_span": m.get("in_signpost_span"),
                 "metal_compute_contained_fe": (m.get("compute") or {}).get("contained_fe"),
                 "mps_in_signpost_span": mp.get("in_signpost_span"), "mps_contained_fe": mp.get("contained_fe"),
                 "ane_relation": (w.get("ane") or {}).get("relation")}
            got["slots"][s] = g
            if s in exp["B"]:
                ok[s] = (g["metal_own_rows"] == 1 and g["metal_own_compute_rows"] == 1 and
                         g["metal_own_in_signpost_span"] == 1 and g["metal_compute_contained_fe"] == 1 and
                         g["mps_in_signpost_span"] == 1 and g["mps_contained_fe"] == 1 and g["fe_pairs"] == 1)
            elif s in exp["A"]:
                ok[s] = (g["metal_own_rows"] == 0 and g["mps_in_signpost_span"] == 0 and g["fe_pairs"] == 1)
    for s in exp["B"] + exp["A"]:
        ok.setdefault(s, False)
    return {"expected": "0 ANE rows in both recordings; each B slot exactly one own-PID Metal Compute row and one MPS "
                        "row inside its signpost span (and its Function Execute pair); A slots none",
            "got": got, "match": ok, "all_match": all(ok.values())}


# ---------------------------------------------------------------------------------------------------- output hygiene
def scrub(obj, pats, cnt):
    if isinstance(obj, dict):
        return {scrub(k, pats, cnt): scrub(v, pats, cnt) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(x, pats, cnt) for x in obj]
    if isinstance(obj, str):
        s = obj
        for p, rep in pats:
            s2 = p.sub(rep, s)
            if s2 != s:
                cnt[0] += 1
                s = s2
        return s
    return obj


def scrub_patterns():
    home = os.path.expanduser("~")
    pats = [(re.compile(r"/Users/[^\s\"',;)]*"), "<private-path>")]
    if home and home not in ("/", "~"):
        pats.insert(0, (re.compile(re.escape(home) + r"[^\s\"',;)]*"), "<private-path>"))
        u = os.path.basename(home.rstrip("/"))
        if len(u) >= 4:
            pats.append((re.compile(re.escape(u)), "<user>"))
    return pats


def _jsonable(x):
    if isinstance(x, tuple):
        return list(x)
    return str(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("analyze")
    a1.add_argument("--run", required=True)
    a1.add_argument("--plan", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--numeric")
    a2 = sub.add_parser("r2b-compat")
    a2.add_argument("--run", required=True)
    a2.add_argument("--plan", required=True)
    a2.add_argument("--out", required=True)
    for x in (a1, a2):
        x.add_argument("--tables", help="new directory for per-call.csv, per-process.csv, per-segment.csv")
    a = ap.parse_args()
    if os.path.lexists(a.out) or (a.tables and os.path.lexists(a.tables)):
        print("out exists: %s" % os.path.basename(a.out), file=sys.stderr)
        return 2
    mode = "r2c" if a.cmd == "analyze" else "r2b"
    try:
        out, rc = analyze_run(a.run, a.plan, mode, getattr(a, "numeric", None))
    except (OSError, ValueError, KeyError) as e:
        out = {"tool": TOOL, "schema": OUT_SCHEMA, "mode": a.cmd, "fatal": "%s: %s" % (type(e).__name__, str(e)[:300]),
               "verdicts": {"trace completeness": {"status": "unavailable", "reason": "inputs unreadable"}}}
        rc = 3
    except Exception as e:  # a tool defect is not evidence
        import traceback
        out = {"tool": TOOL, "schema": OUT_SCHEMA, "mode": a.cmd, "fatal": "%s: %s" % (type(e).__name__, str(e)[:300]),
               "traceback": traceback.format_exc().splitlines()[-8:], "verdicts": "ANALYSIS-ERROR"}
        rc = 4
    cnt = [0]
    out = scrub(json.loads(json.dumps(out, default=_jsonable)), scrub_patterns(), cnt)
    out["scrubbed_strings"] = cnt[0]
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    if a.tables and isinstance(out.get("recordings"), dict):
        write_tables(out, a.tables)
    v = out.get("verdicts") if isinstance(out.get("verdicts"), dict) else {}
    summary = {"mode": out.get("mode"), "fatal": out.get("fatal"),
               "trace_completeness": (v.get("trace completeness") or {}).get("status"),
               "usable_recordings": (v.get("trace completeness") or {}).get("usable_recordings"),
               "detector_sensitivity": (v.get("detector sensitivity") or {}).get("status"),
               "temporal": {k: (e.get("o_code") or e.get("classification"), e.get("verdict"))
                            for k, e in ((v.get("temporal ANE association") or {}).get("by_fixture") or {}).items()},
               "gpu": {k: g.get("status") for k, g in ((v.get("GPU participation") or {}).get("by_fixture_arm")
                                                       or {}).items()}}
    if out.get("r2b_replay_check"):
        summary["r2b_replay_all_match"] = out["r2b_replay_check"]["all_match"]
    pp = (out.get("r2c") or {}).get("groups") or {}
    summary["per_call_groups"] = {k: {"calls": g.get("calls"), "mapped": g.get("mapped"), "contained": g.get("contained")}
                                  for k, g in pp.items()}
    print(json.dumps(summary, indent=1, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
