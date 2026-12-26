#!/usr/bin/env python3
"""Derives the N2 live driver, supervisor, L1 validator and offline batches from the reviewed N1 tools by exact,
recorded substitutions.

    python3 -I derive_from_n1.py   (writes n2_p2_driver.py, n2_p2_supervisor.py, n2_l1_validate.py, n2_offline.py
                                    and n2_p2_rehearsal.py beside this file, O_EXCL)

Every substitution must match exactly the stated number of times or nothing is written. The N1 originals are
read, never changed; the reviewed n1_hostprobe.py is reused unchanged (the N2 driver imports it from tools/p2).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
N1P2 = os.path.join(os.path.dirname(HERE), "p2")

DRIVER = [
    ('"""N1 corrections live batch driver: L1 then L2 under P2.',
     '"""N2 tensor transport live batch driver: L1, L2 and L3 under P2 (derived from the N1 driver by\nderive_from_n1.py).', 1),
    ("the exact N1 booking", "the exact N2 booking", 1),
    ("P5  steps in order (L1, then L2).", "P5  steps in order (L1, L2, then L3).", 1),
    ('VERSION = "n1-p2-driver/1"', 'VERSION = "n2-p2-driver/1"', 1),
    ('self.token = "n1p2-"', 'self.token = "n2p2-"', 1),
    ('"N1P2_TOKEN"', '"N2P2_TOKEN"', 1),
    ('("N1P2_TOKEN=" + self.token)', '("N2P2_TOKEN=" + self.token)', 1),
    ("differs from the configured N1 booking", "differs from the configured N2 booking", 1),
    ('"booking owner is not N1"', '"booking owner is not N2"', 1),
    ("sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n        import n1_hostprobe",
     "sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), \"p2\"))\n        import n1_hostprobe", 1),
    ('chk("N1 booking"', 'chk("N2 booking"', 1),
    ('"owner DynamisNPU N1 corrections P2 (%s) | purpose: N1 live validation L1 then L2, CPU-only | start %s | "',
     '"owner DynamisNPU N2 tensor transport P2 (%s) | purpose: N2 live validation L1, L2 and L3, CPU-only | start %s | "', 1),
]

SUPERVISOR = [
    ('"""N1 corrections live batch: independent recovery supervisor.',
     '"""N2 tensor transport live batch: independent recovery supervisor (derived from the N1 supervisor by\nderive_from_n1.py; adds the operator notices below).', 1),
    ('("N1P2_TOKEN=" + token)', '("N2P2_TOKEN=" + token)', 1),
    ("It never opens the lock, starts a payload, or touches another owner's marker, booking or process.\n",
     "It never opens the lock, starts a payload, or touches another owner's marker, booking or process.\n"
     "Operator notices (N2): the supervisor itself appends one JSON line, fsynced, to the configured notice file when\n"
     "it starts, when it launches the driver (before the driver can change anything), when the driver exits, after\n"
     "its independent restoration check, and after the booking closure readback; and posts the same events as a\n"
     "macOS user notification (best effort, bounded, never fatal). Other sessions watch the file; nothing is sent\n"
     "over another session's channel.\n", 1),
    ("    def log(self, event, **kw):\n",
     "    def notice(self, event, **kw):\n"
     "        \"\"\"Operator notice, written by this process itself (N2). Never raises.\"\"\"\n"
     "        rec = {\"event\": event, \"run_id\": self.run_id, \"booking_id\": self.cfg[\"booking\"][\"id\"],\n"
     "               \"epoch\": round(time.time(), 3), \"local\": time.strftime(\"%Y-%m-%d %H:%M:%S %Z\")}\n"
     "        rec.update(kw)\n"
     "        line = json.dumps(rec, sort_keys=True, default=str)\n"
     "        try:\n"
     "            fd = os.open(self.cfg[\"notice_path\"], os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o644)\n"
     "            os.write(fd, (line + \"\\n\").encode())\n"
     "            os.fsync(fd)\n"
     "            os.close(fd)\n"
     "            written = True\n"
     "        except OSError as e:\n"
     "            written = \"failed: %s\" % e\n"
     "        posted = None\n"
     "        if self.cfg.get(\"notify_cmd\"):\n"
     "            text = \"%s %s: %s\" % (self.cfg[\"booking\"][\"id\"], event, \" \".join(\"%s=%s\" % kv for kv in kw.items()))[:200]\n"
     "            script = 'display notification \"%s\" with title \"DynamisNPU N2 P2\"' % text.replace('\"', \"'\").replace(\"\\\\\", \"/\")\n"
     "            try:\n"
     "                posted = subprocess.run(self.cfg[\"notify_cmd\"] + [script], capture_output=True, timeout=10).returncode\n"
     "            except (OSError, subprocess.TimeoutExpired) as e:\n"
     "                posted = \"failed: %s\" % e\n"
     "        self.log(\"notice\", notice=event, written=written, posted=posted)\n"
     "\n"
     "    def log(self, event, **kw):\n", 1),
    ('        self.log("driver-launched", pid=p.pid, argv=argv)\n',
     '        self.log("driver-launched", pid=p.pid, argv=argv)\n'
     '        self.notice("driver-launched", driver_pid=p.pid, booking_end=self.cfg["booking"]["end_text"],\n'
     '                    steps=[s["name"] for s in self.cfg["steps"]], scope="CPU-only; P2 lock, marker, runner services")\n', 1),
    ('        self.log("driver-exited", rc=rc)\n',
     '        self.log("driver-exited", rc=rc)\n        self.notice("driver-exited", rc=rc)\n', 1),
    ("        self.st.update(independent_check=chk, restored=restored, fixes=fixes, notes=notes)\n",
     "        self.st.update(independent_check=chk, restored=restored, fixes=fixes, notes=notes)\n"
     "        self.notice(\"restoration\", restored=restored, lock_holders=chk.get(\"lock_holders\"),\n"
     "                    marker_ours=chk.get(\"marker_ours\"), runners_not_running=chk.get(\"runners_not_running\"))\n", 1),
    ('        self.log("booking-closed", rc=rc, verified=ok, readback=lines[-1] if lines else None)\n',
     '        self.log("booking-closed", rc=rc, verified=ok, readback=lines[-1] if lines else None)\n'
     '        self.notice("booking-closed", verified=ok, readback=lines[-1] if lines else None)\n', 1),
    ('        self.log("start", pid=os.getpid(), config_sha256=self.cfg_sha, mode=self.cfg["mode"])\n',
     '        self.log("start", pid=os.getpid(), config_sha256=self.cfg_sha, mode=self.cfg["mode"])\n'
     '        self.notice("supervisor-started", pid=os.getpid(), booking_start=self.cfg["booking"]["start_text"],\n'
     '                    booking_end=self.cfg["booking"]["end_text"])\n', 1),
]


VALIDATOR = [
    ('"""L1 verdict for the N1 corrections live batch.',
     '"""L1 verdict for the N2 tensor transport live batch (derived from the N1 validator by derive_from_n1.py).', 1),
    ("Prints one JSON verdict with exports",
     "N2 additions: three Surefire executions (default, test-hooks, test-hooks-model-call) against the frozen\n"
     "identity-v2 inventory; every N1 and N2 required class executed every frozen identity in its execution;\n"
     "bridge_selftest read every N2 shared layout case; every N2 evidence file was written by this run.\n"
     "Prints one JSON verdict with exports", 1),
    ('INVENTORY_FORMAT = "identity-v1"', 'INVENTORY_FORMAT = "identity-v2"', 1),
    ('REQUIRED = ("org.dynamisengine.npu.LifecycleTest", "org.dynamisengine.npu.TinyMlpCpuTest",\n'
     '            "org.dynamisengine.npu.SafeFailureTest")\n',
     'REQUIRED = ("org.dynamisengine.npu.LifecycleTest", "org.dynamisengine.npu.TinyMlpCpuTest",\n'
     '            "org.dynamisengine.npu.SafeFailureTest")\n'
     'P = "org.dynamisengine.npu."\n'
     'EXECUTIONS = ("default", "test-hooks", "test-hooks-model-call")\n'
     'REQUIRED_BY_EXECUTION = {\n'
     '    "default": REQUIRED + tuple(P + c for c in ("RealStorageTransportTest", "TensorViewTest",\n'
     '                                                "LayoutRuleConsistencyTest")),\n'
     '    "test-hooks": tuple(P + c for c in ("TransportProofTest", "RefusalMatrixTest", "BindingConsistencyTest",\n'
     '                                        "LowLevelRebindTest", "LedgerLifetimeTest", "SessionOwnershipTest",\n'
     '                                        "ConcurrentLifecycleTest", "SessionRunIntegrityTest",\n'
     '                                        "TransferLimitTest")),\n'
     '    "test-hooks-model-call": (P + "RealStorageObservationTest",),\n'
     '}\n'
     'N2_EVIDENCE = ("n2-1-transfer-limit.tsv",\n'
     '               "n2-2-bindings.tsv", "n2-2-fault-controls.tsv", "n2-2-input-proof.tsv", "n2-2-output-proof.tsv",\n'
     '               "n2-2-real-model-transport.tsv", "n2-2-real-storage-observation.tsv", "n2-2-round-trip.tsv",\n'
     '               "n2-3-refusal-matrix.tsv", "n2-4-ledger-lifetimes.tsv", "n2-4-real-model-report.json",\n'
     '               "n2-carryover1-binding-consistency.tsv", "n2-carryover2-rebind.tsv")\n'
     'SHARED_LAYOUT_CASES = 34\n', 1),
    ('    seen = {"default": {}, "test-hooks": {}}', '    seen = {e: {} for e in EXECUTIONS}', 1),
    ('        execution = "test-hooks" if base.endswith("-test-hooks") else "default"\n'
     '        cls = base[:-len("-test-hooks")] if execution == "test-hooks" else base\n',
     '        # The longest suffix first: "-test-hooks-model-call" also ends a name that ends in neither other one.\n'
     '        execution = next((e for e in ("test-hooks-model-call", "test-hooks") if base.endswith("-" + e)), "default")\n'
     '        cls = base[:-len("-" + execution)] if execution != "default" else base\n', 1),
    ('    for execution in ("default", "test-hooks"):', '    for execution in EXECUTIONS:', 1),
    ('    for cls in REQUIRED:\n'
     '        ran = executed.get(("default", cls), [])\n'
     '        frozen = inv["default"].get(cls) or []\n'
     '        need(len(frozen) > 0 and sorted(ran) == sorted(frozen),\n'
     '             "%s executed %r of the frozen %r" % (cls, sorted(ran), sorted(frozen)))\n',
     '    for execution, classes in REQUIRED_BY_EXECUTION.items():\n'
     '        for cls in classes:\n'
     '            ran = executed.get((execution, cls), [])\n'
     '            frozen = inv[execution].get(cls) or []\n'
     '            need(len(frozen) > 0 and sorted(ran) == sorted(frozen),\n'
     '                 "%s (%s) executed %r of the frozen %r" % (cls, execution, sorted(ran), sorted(frozen)))\n', 1),
    ('    facts["required_executed"] = {c: len(executed.get(("default", c), [])) for c in REQUIRED}',
     '    facts["required_executed"] = {"%s (%s)" % (c, e): len(executed.get((e, c), []))\n'
     '                                  for e, cs in REQUIRED_BY_EXECUTION.items() for c in cs}', 1),
    ('    need(m and int(m.group(1)) > 0 and m.group(2) == "0", "bridge_selftest summary")\n',
     '    need(m and int(m.group(1)) > 0 and m.group(2) == "0", "bridge_selftest summary")\n'
     '    m = re.search(r"^ok - N2 shared layout cases: (\\d+) rows read$", t, re.M)\n'
     '    need(m and int(m.group(1)) == SHARED_LAYOUT_CASES, "bridge_selftest did not read the %d N2 shared layout cases"\n'
     '         % SHARED_LAYOUT_CASES)\n', 1),
    ('    # The jar, saved exactly, and its embedded library.\n',
     '    # N2 evidence written by this run\'s tests.\n'
     '    ev = os.path.join(target, "n2-evidence")\n'
     '    for f in N2_EVIDENCE:\n'
     '        p = os.path.join(ev, f)\n'
     '        if need(os.path.isfile(p), "N2 evidence %s missing" % f):\n'
     '            need(os.stat(p).st_mtime >= a.not_before and os.path.getsize(p) > 0, "N2 evidence %s stale or empty" % f)\n'
     '    facts["n2_evidence"] = sorted(os.listdir(ev)) if os.path.isdir(ev) else None\n'
     '    # Proofs the tests recorded as UNVERIFIED (an observer that could not run) are reported, never hidden.\n'
     '    unverified = []\n'
     '    for f in N2_EVIDENCE:\n'
     '        p = os.path.join(ev, f)\n'
     '        if os.path.isfile(p):\n'
     '            with open(p, encoding="utf-8", errors="replace") as fh:\n'
     '                unverified += ["%s: %s" % (f, l.rstrip("\\n")) for l in fh if "\\tUNVERIFIED\\t" in l]\n'
     '    facts["n2_unverified"] = unverified\n'
     '\n'
     '    # The jar, saved exactly, and its embedded library.\n', 1),
]


OFFLINE = [
    ('"""Offline verification and freeze for the N1 corrections candidate. No model calls.',
     '"""Offline verification and freeze for the N2 tensor transport candidate (derived from the N1 batches by\nderive_from_n1.py). No model calls.', 1),
    ("  payload      the pristine L1 checkout (a fresh clone at the head, nothing built in it).\n",
     "  payload      the pristine L1 checkout (a fresh clone at the head, nothing built in it).\n"
     "  fixtures     N2 (F2/F7): a private Python 3.11 venv from the pinned local wheels (read only, no index, no cache),\n"
     "               then fixtures/n2-transport/author.py into the checkout. Authors assets; loads and runs no model.\n", 1),
    ("import n1_p2_config as C  # noqa: E402", "import n2_p2_config as C  # noqa: E402", 1),
    ('[GATE, "n1c-" + self.name]', '[GATE, "n2-" + self.name]', 1),
    ('              "org.dynamisengine.npu.TinyMlpCpuTest": 7}\n',
     '              "org.dynamisengine.npu.TinyMlpCpuTest": 7, "org.dynamisengine.npu.RealStorageTransportTest": 2}\n'
     '# Classes tagged test-hooks and model-call: the test-hooks-model-call execution, which the offline run skips.\n'
     'MODEL_CALL_HOOKS = {"org.dynamisengine.npu.RealStorageObservationTest": 2}\n', 1),
    ("    import n1_l1_validate as V\n", "    import n2_l1_validate as V\n", 1),
    ('    inv = {"format": V.INVENTORY_FORMAT, "default": {}, "test-hooks": {}}',
     '    inv = {"format": V.INVENTORY_FORMAT, **{e: {} for e in V.EXECUTIONS}}', 1),
    ('        execution = "test-hooks" if base.endswith("-test-hooks") else "default"\n'
     '        cls = base[:-len("-test-hooks")] if execution == "test-hooks" else base\n',
     '        execution = next((e for e in ("test-hooks-model-call", "test-hooks") if base.endswith("-" + e)), "default")\n'
     '        cls = base[:-len("-" + execution)] if execution != "default" else base\n', 1),
    ('    if set(inv["default"]["org.dynamisengine.npu.TinyMlpCpuTest"]) != V.TINY_TESTS:\n',
     '    for cls, want in MODEL_CALL_HOOKS.items():\n'
     '        n, tags, special = static_tests(checkout, cls)\n'
     '        names = static_identities(checkout, cls)\n'
     '        sources[cls] = {"tests": n, "tags": sorted(tags), "generated": special, "identities": names,\n'
     '                        "execution": "test-hooks-model-call"}\n'
     '        if n != want or len(names) != n or len(set(names)) != n or tags != {"test-hooks", "model-call"} or special \\\n'
     '                or cls in inv["test-hooks-model-call"]:\n'
     '            raise SystemExit("test-hooks model-call class %s: %d tests, identities %r, tags %r, generated %d" % (\n'
     '                cls, n, names, tags, special))\n'
     '        inv["test-hooks-model-call"][cls] = sorted(names)\n'
     '    if set(inv["default"]["org.dynamisengine.npu.TinyMlpCpuTest"]) != V.TINY_TESTS:\n', 1),
    ('        b.run("%s-run-bridge_selftest" % san, [os.path.join(w, "bridge_selftest")], timeout=600,',
     '        b.run("%s-run-bridge_selftest" % san, [os.path.join(w, "bridge_selftest"), os.path.join(\n'
     '            os.path.abspath(a.checkout), "src", "test", "resources", "n2", "layout-cases.tsv")], timeout=600,', 1),
    ('"clean-clone-" + a.head[:12]', '"n2-clean-clone-" + a.head[:12]', 1),
    ('"l1-" + a.head[:12]', '"n2-l1-" + a.head[:12]', 1),
    ('choices=("red", "green", "sanitizers", "clean-clone", "payload", "freeze")',
     'choices=("red", "green", "sanitizers", "clean-clone", "payload", "freeze", "fixtures")', 1),
    ('     "freeze": freeze}[a.batch](a)', '     "freeze": freeze, "fixtures": fixtures}[a.batch](a)', 1),
    ("\n\ndef maven_env(cache_dir):",
     '\n\nWHEELS = os.path.expanduser("~/ANE-1/run-20261223T132350-0500/private/wheels")\n'
     'PY311 = "/opt/homebrew/opt/python@3.11/bin/python3.11"\n'
     'FIXTURE_WHEELS = ("coreai_core-1.0.0-cp311-cp311-macosx_26_0_arm64.whl", "ml_dtypes-0.6.0-cp311-cp311-macosx_10_9_universal2.whl",\n'
     '                  "numpy-2.4.6-cp311-cp311-macosx_14_0_arm64.whl", "pillow-13.0.0-cp311-cp311-macosx_11_0_arm64.whl",\n'
     '                  "typing_extensions-4.16.0-py3-none-any.whl", "yuvio-1.6-py3-none-any.whl",\n'
     '                  "psutil-7.2.2-cp36-abi3-macosx_11_0_arm64.whl")  # yuvio requires psutil\n'
     '\n\n'
     'def fixtures(a):\n'
     '    """N2 fixtures (F2/F7 real-asset follow-ups). The wheels belong to another project: only read."""\n'
     '    b = Batch("12-fixtures-" + a.label, a.evidence)\n'
     '    b.gate()\n'
     '    venv = os.path.join(N1, "cache", "n2-venv-" + a.label)\n'
     '    pip_env = {"PIP_CONFIG_FILE": "/dev/null", "PIP_NO_CACHE_DIR": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}\n'
     '    b.run("wheel-hashes", ["/usr/bin/shasum", "-a", "256"] + [os.path.join(WHEELS, w) for w in FIXTURE_WHEELS])\n'
     '    b.run("venv", [PY311, "-m", "venv", venv])\n'
     '    b.run("pip-install", [venv + "/bin/python", "-I", "-m", "pip", "install", "--no-index", "--only-binary", ":all:"]\n'
     '          + [os.path.join(WHEELS, w) for w in FIXTURE_WHEELS], env=pip_env, timeout=600)\n'
     '    b.run("pip-freeze", [venv + "/bin/python", "-I", "-m", "pip", "freeze"], env=pip_env)\n'
     '    cwd = os.path.abspath(a.checkout)\n'
     '    b.run("author", [venv + "/bin/python", "-I", "-B", "fixtures/n2-transport/author.py",\n'
     '                     "fixtures/n2-transport/generated"], cwd=cwd, timeout=600)\n'
     '    b.run("generated-hashes", ["/usr/bin/find", "fixtures/n2-transport/generated", "-type", "f", "-exec",\n'
     '                               "/usr/bin/shasum", "-a", "256", "{}", "+"], cwd=cwd)\n'
     '    b.finish(True)\n'
     '\n\ndef maven_env(cache_dir):', 1),
]

# The N1 freeze recorded the R1/R2 wrapper diffs; the N2 freeze records the derivation diffs and every tool digest.
OFFLINE_BETWEEN = (
    "    # R1 and R2: the originals are preserved; record the wrapper diffs and every file's digest.\n",
    '    b.run("versions-java"',
    "    # The N2 tools are derived from the reviewed N1 tools: record each derivation diff and every tool's digest.\n"
    "    for n1f, n2f in ((\"p2/n1_p2_driver.py\", \"p2-n2/n2_p2_driver.py\"), (\"p2/n1_p2_supervisor.py\", \"p2-n2/n2_p2_supervisor.py\"),\n"
    "                     (\"p2/n1_l1_validate.py\", \"p2-n2/n2_l1_validate.py\"), (\"p2/n1_offline.py\", \"p2-n2/n2_offline.py\")):\n"
    "        b.run(\"derived-diff-\" + os.path.basename(n2f)[:-3], [\"/usr/bin/diff\", \"-u\", \"tools/\" + n1f, \"tools/\" + n2f],\n"
    "              cwd=N1, expect=(1,))\n"
    "    b.run(\"tool-hashes\", [\"/usr/bin/shasum\", \"-a\", \"256\", \"tools/gate.sh\", \"tools/p2/n1_hostprobe.py\"]\n"
    "          + sorted(\"tools/p2-n2/\" + f for f in os.listdir(os.path.join(N1, \"tools\", \"p2-n2\")) if f.endswith(\".py\"))\n"
    "          + sorted(\"tools/p2/\" + f for f in os.listdir(os.path.join(N1, \"tools\", \"p2\")) if f.endswith(\".py\"))\n"
    "          + sorted(\"consumer-r1/\" + f for f in os.listdir(os.path.join(N1, \"consumer-r1\")) if f.endswith(\".py\"))\n"
    "          + [\"consumer-r1/src/module-info.java\", \"consumer-r1/src/external/consumer/Main.java\"]\n"
    "          + sorted(\"consumer-n2/\" + f for f in os.listdir(os.path.join(N1, \"consumer-n2\")) if f.endswith(\".py\"))\n"
    "          + [\"consumer-n2/src/module-info.java\", \"consumer-n2/src/external/n2consumer/Main.java\"], cwd=N1)\n",
)


REHEARSAL = [
    ('"""Rehearsal of the corrected gate and the N1 live procedure with isolated stand-ins (review finding R2).',
     '"""Rehearsal of the gate and the N2 live procedure with isolated stand-ins (derived from the N1 rehearsal by\n'
     'derive_from_n1.py: three steps by default, and the supervisor\'s operator notices checked in S1, S24-S26).', 1),
    ("    python3 -I n1_p2_rehearsal.py --out NEW_DIR", "    python3 -I n2_p2_rehearsal.py --out NEW_DIR", 1),
    ("import n1_p2_config  # noqa: E402", "import n2_p2_config  # noqa: E402", 1),
    ("n1_p2_config.own_identities()", "n2_p2_config.own_identities()", 1),
    ("cfg = n1_p2_config.build(", "cfg = n2_p2_config.build(", 1),
    ('owner="DynamisNPU N1 corrections L1/L2 (P2 rehearsal)"', 'owner="DynamisNPU N2 tensor transport (P2 rehearsal)"', 1),
    ('"N1C-REH-%s"', '"N2-REH-%s"', 1),
    ('os.path.join(HERE, "n1_p2_supervisor.py")', 'os.path.join(HERE, "n2_p2_supervisor.py")', 1),
    ('os.path.join(HERE, "n1_p2_driver.py")', 'os.path.join(HERE, "n2_p2_driver.py")', 1),
    ('os.path.join(HERE, "n1_hostprobe.py")', 'os.path.join(os.path.dirname(HERE), "p2", "n1_hostprobe.py")', 1),
    ('("N1P2_TOKEN=" + token)', '("N2P2_TOKEN=" + token)', 1),
    ('def scenario(sid, what, sc, steps=("ok", "ok"), ', 'def scenario(sid, what, sc, steps=("ok", "ok", "ok"), ', 1),
    ("step_timeouts=(8, 8), booking=None", "step_timeouts=(8, 8, 8), booking=None", 1),
    ('zip(("L1", "L2"), steps)', 'zip(("L1", "L2", "L3"), steps)', 1),
    ('    # ---- the driver and supervisor\n',
     '    def notices(sb, path=None):\n'
     '        try:\n'
     '            return [json.loads(l)["event"] for l in open(path or os.path.join(sb.root, "notices.jsonl")) if l.strip()]\n'
     '        except OSError:\n'
     '            return []\n'
     '\n'
     '    NOTICES = ["supervisor-started", "driver-launched", "driver-exited", "restoration", "booking-closed"]\n'
     '\n'
     '    # ---- the driver and supervisor\n', 1),
    ('e.get("event") == "ownership" and e.get("ok")) == 4)',
     'e.get("event") == "ownership" and e.get("ok")) == 6\n'
     '             and notices(sb) == NOTICES)', 1),
    ('             extra_check=lambda sb, ev, sup, d: has(ev, "runner-left-alone", label="actions.runner.standin.beta"))\n',
     '             extra_check=lambda sb, ev, sup, d: has(ev, "runner-left-alone", label="actions.runner.standin.beta"))\n'
     '\n'
     '    # ---- N2 operator notices: written by the supervisor itself, on every path, and never fatal\n'
     '    scenario("S24", "notices: an unwritable notice file never stops or alters the run", {},\n'
     '             cfg_overrides={"notice_path": "/nonexistent-n2-rehearsal/notices.jsonl"},\n'
     '             extra_check=lambda sb, ev, sup, d: sum(1 for e in sup if e.get("event") == "notice"\n'
     '                                                    and str(e.get("written")).startswith("failed")) == 5)\n'
     '    scenario("S25", "notices on a failing run: launch, exit, restoration and closure announced", {},\n'
     '             steps=("fail", "ok", "ok"), expect_driver=4, expect_sup=4, closure="INCOMPLETE",\n'
     '             extra_check=lambda sb, ev, sup, d: notices(sb) == NOTICES)\n'
     '    scenario("S26", "notices on a run skipped before any host change", {}, expect_driver=3, expect_sup=4,\n'
     '             closure="INCOMPLETE", prep=foreign, extra_check=lambda sb, ev, sup, d: notices(sb) == NOTICES\n'
     '             and not has(ev, "lock-acquired"))\n'
     '    scenario("S27", "three steps: L3 runs after L1 and L2, each validated", {},\n'
     '             extra_check=lambda sb, ev, sup, d: [e.get("role") for e in ev if e.get("event") == "spawn"\n'
     '                                                 and e.get("role") in ("L1", "L2", "L3")] == ["L1", "L2", "L3"])\n', 1),
    ('print("R2 rehearsal: ', 'print("N2 rehearsal: ', 1),
]


def derive(src, dst, subs, between=None):
    text = open(os.path.join(N1P2, src), encoding="utf-8").read()
    if between:
        start, end, new = between
        i = text.find(start)
        if i < 0 or text.count(start) != 1:
            sys.exit("%s: block start %r not found exactly once" % (src, start[:70]))
        j = text.find(end, i)
        if j < 0:
            sys.exit("%s: block end %r not found after its start" % (src, end[:70]))
        text = text[:i] + new + text[j:]
    for old, new, count in subs:
        n = text.count(old)
        if n != count:
            sys.exit("%s: %r occurs %d times, expected %d" % (src, old[:70], n, count))
        text = text.replace(old, new)
    fd = os.open(os.path.join(HERE, dst), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.write(fd, text.encode())
    os.close(fd)
    print("wrote %s from %s (%d substitutions)" % (dst, src, len(subs)))


if __name__ == "__main__":
    derive("n1_p2_driver.py", "n2_p2_driver.py", DRIVER)
    derive("n1_p2_supervisor.py", "n2_p2_supervisor.py", SUPERVISOR)
    derive("n1_l1_validate.py", "n2_l1_validate.py", VALIDATOR)
    derive("n1_offline.py", "n2_offline.py", OFFLINE, OFFLINE_BETWEEN)
    derive("n1_p2_rehearsal.py", "n2_p2_rehearsal.py", REHEARSAL)
