#!/usr/bin/env python3
"""Rehearsal of the gate and the N2 live procedure with isolated stand-ins (derived from the N1 rehearsal by
derive_from_n1.py: three steps by default, and the supervisor's operator notices checked in S1, S24-S26). The N2
corrections round adds S28-S34 (a step whose payload exits 0 is still not success when its validator rejects it,
prints PASS with a nonzero exit, exits 0 with FAIL, prints no JSON or hangs; an L3 payload timeout) and V1-V9:
the real L2 and L3 verifiers, run on tampered copies of the reviewed round's real live receipts, must each reject
false success on their own (stale, missing, skipped or forged receipts, another jar or library).

    python3 -I n2_p2_rehearsal.py --out NEW_DIR [--only S1,S2,...]

Never uses the live register, lock, marker, runner services or wake assertion. Each scenario builds its own
sandbox: a stand-in register (bookings written by the established register tool), a stand-in lock file, marker
path, runner directories with stand-in svc.sh, a launchd listing, and stand-in ps/pgrep/lsof/caffeinate/pmset
commands whose behaviour the scenario sets. The real driver and supervisor run unmodified against a rehearsal
config, which the driver refuses if it names any live path. Payload steps are small stand-in scripts; nothing
loads a model or runs Maven. Prints one line per scenario and writes results.json. Exit 0 only if every
scenario behaved as expected.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n2_p2_config  # noqa: E402

TZ = ZoneInfo("America/Toronto")
PY = "/usr/bin/python3"
LAB_BOOK = os.path.expanduser("~/DynamisNPU-N0-Review/PF-C-lab/tools/pfc_book.py")

PS = r'''#!/usr/bin/python3 -I
import json, os, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sc = json.load(open(os.path.join(root, "scenario.json")))
if sys.argv[1:] == ["-axo", "pid=,ppid=,command="]:
    if sc.get("ps") == "error":
        print("ps: stand-in failure", file=sys.stderr); sys.exit(1)
    print("    1     0 /sbin/launchd")
    for i, d in enumerate(sc["runners"]):
        st = open(os.path.join(root, "launchd", os.path.basename(d))).read().strip()
        if st == "running":
            print("%5d     1 %s/bin/Runner.Listener run" % (90001 + i, d))
    for row in sc.get("foreign", []):
        print(row)
    sys.exit(0)
os.execv("/bin/ps", ["/bin/ps"] + sys.argv[1:])
'''
PGREP = r'''#!/usr/bin/python3 -I
import json, os, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sc = json.load(open(os.path.join(root, "scenario.json")))
pat = sys.argv[-1]
if pat == "bin/Runner[.]Worker":
    mode = sc.get("ci", "none")
    if mode == "active":
        print("777"); sys.exit(0)
    if mode == "error":
        print("pgrep: stand-in fatal error", file=sys.stderr); sys.exit(3)
sys.exit(1)
'''
LSOF = r'''#!/usr/bin/python3 -I
import json, os, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sc = json.load(open(os.path.join(root, "scenario.json")))
mode = sc.get("lsof", "real")
if mode == "error":
    print("lsof: stand-in status error", file=sys.stderr); sys.exit(1)
if mode == "none":
    sys.exit(1)
os.execv("/usr/sbin/lsof", ["/usr/sbin/lsof"] + sys.argv[1:])
'''
LAUNCHCTL = r'''#!/usr/bin/python3 -I
import json, os, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sc = json.load(open(os.path.join(root, "scenario.json")))
print("PID\tStatus\tLabel")
for i, d in enumerate(sc["runners"]):
    st = open(os.path.join(root, "launchd", os.path.basename(d))).read().strip()
    print("%s\t0\tactions.runner.standin.%s" % ("8800%d" % i if st == "running" else "-", os.path.basename(d)))
'''
SVC = '''#!/bin/sh
SVC_NAME="actions.runner.standin.%(name)s"
case "$1" in
  stop) echo stopped > "%(state)s" ;;
  start) echo running > "%(state)s" ;;
  *) exit 2 ;;
esac
'''
CAFF = r'''#!/usr/bin/python3 -I
import os, sys, time
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pid = int(sys.argv[sys.argv.index("-w") + 1])
state = os.path.join(root, "assertions", str(os.getpid()))
open(state, "w").write(str(pid))
try:
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.2)
finally:
    os.unlink(state)
'''
ASSERT = r'''#!/usr/bin/python3 -I
import os, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = os.path.join(root, "assertions")
live = []
for n in os.listdir(d):
    try:
        os.kill(int(n), 0); live.append(int(n))
    except (ProcessLookupError, ValueError):
        pass
print("Assertion status system-wide:")
for p in live:
    print("   pid %d(caffeinate): [0x0] 00:00:01 PreventUserIdleSystemSleep named: \"stand-in\"" % p)
mode = sys.argv[1] if len(sys.argv) > 1 else "list"
if mode == "check":
    sys.exit(0 if live else 1)
'''
SIMPLE = {"timemachine": "#!/bin/sh\necho 'TIME MACHINE: idle (stand-in)'\n",
          "power": "#!/bin/sh\necho \"Now drawing from 'AC Power'\"\n"}
PAYLOAD = r'''#!/usr/bin/python3 -I
import os, signal, subprocess, sys, time
mode = sys.argv[1]
print("stand-in payload", mode, flush=True)
if mode == "ok":
    sys.exit(0)
if mode == "fail":
    sys.exit(3)
if mode == "hang":
    time.sleep(3600)
if mode == "selfint":
    os.kill(os.getpid(), signal.SIGINT); time.sleep(5)
if mode == "escape":
    # A grandchild in a new session, outside the step's process group. It is the interpreter (like java or the
    # native tools, its environment is visible to ps -E; a SIP-protected platform binary's would not be).
    subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(3600)"], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sys.exit(0)
if mode == "marker-steal":
    m = sys.argv[2]
    os.unlink(m)
    open(m, "w").write("owner SomeoneElse (other-run) | purpose: another window\n")
    sys.exit(0)
sys.exit(9)
'''
VALIDATE = r'''#!/usr/bin/python3 -I
import json, sys, time
mode = sys.argv[1] if len(sys.argv) > 1 else "pass"
if mode == "pass":
    print(json.dumps({"verdict": "PASS", "exports": {"jar": "/stand-in/jar", "jar_sha256": "0" * 64, "library_sha256": "1" * 64}}))
elif mode == "reject":
    # What the real validators print for a stale, missing or foreign receipt: a FAIL verdict and exit 1.
    print(json.dumps({"verdict": "FAIL", "failures": ["stand-in: receipts are older than --not-before"], "exports": {}}))
    sys.exit(1)
elif mode == "pass-rc1":
    print(json.dumps({"verdict": "PASS", "exports": {}}))
    sys.exit(1)
elif mode == "fail-rc0":
    print(json.dumps({"verdict": "FAIL", "failures": ["stand-in: an unexpected skip"], "exports": {}}))
elif mode == "garbage":
    print("VERDICT PASS (not a JSON verdict)")
elif mode == "hang":
    time.sleep(3600)
else:
    sys.exit(9)
'''
# The reviewed round's live run (a copy kept with its evidence): real receipts for the V scenarios, never modified.
PRIOR_RUN = os.path.expanduser("~/DynamisNPU-N1/evidence-n2/40-live/n2p2-20261225T1604")
N1 = os.path.expanduser("~/DynamisNPU-N1")


def write_exec(path, text):
    with open(path, "x") as fh:
        fh.write(text)
    os.chmod(path, 0o700)


class Sandbox:
    def __init__(self, root, sc):
        self.root = root
        os.makedirs(root, mode=0o700)
        for d in ("bin", "register", "launchd", "assertions", "runs", "LaunchAgents", "phase3", "runners", "logs", "studies"):
            os.mkdir(os.path.join(root, d), 0o700)
        self.runners = [os.path.join(root, "runners", n) for n in ("alpha", "beta")]
        for d in self.runners:
            os.mkdir(d, 0o700)
            name = os.path.basename(d)
            state = os.path.join(root, "launchd", name)
            open(state, "w").write(sc.get("runner_state", {}).get(name, "running") + "\n")
            write_exec(os.path.join(d, "svc.sh"), SVC % {"name": name, "state": state})
            open(os.path.join(root, "LaunchAgents", "actions.runner.standin.%s.plist" % name), "w").write("<plist/>\n")
        sc = dict(sc, runners=self.runners)
        json.dump(sc, open(os.path.join(root, "scenario.json"), "w"))
        self.sc = sc
        b = os.path.join(root, "bin")
        for n, t in (("ps", PS), ("pgrep", PGREP), ("lsof", LSOF), ("launchctl-list", LAUNCHCTL), ("caffeinate", CAFF),
                     ("pmset-assertions", ASSERT), ("payload", PAYLOAD), ("validate", VALIDATE)):
            write_exec(os.path.join(b, n), t)
        for n, t in SIMPLE.items():
            write_exec(os.path.join(b, n), t)
        self.lock = os.path.join(root, "benchmark.lock")
        if not sc.get("no_lock"):
            open(self.lock, "w").close()
        self.marker = os.path.join(root, "phase3", "timing-window-active")
        if sc.get("marker_text"):
            open(self.marker, "w").write(sc["marker_text"])
        self.register = os.path.join(root, "register")

    def book(self, minutes=20, owner="DynamisNPU N4a1 stateless preview (P2 rehearsal)", booking_id=None, start=None):
        now = dt.datetime.now(TZ).replace(second=0, microsecond=0)
        start = start or now
        bid = booking_id or "N2-REH-%s" % start.strftime("%Y%m%dT%H%M")
        meta = os.path.join(self.root, "booking-meta.json")
        p = subprocess.run([PY, "-I", LAB_BOOK, "book", "--register", self.register, "--id", bid, "--owner", owner,
                            "--start", start.strftime("%Y-%m-%d %H:%M"), "--minutes", str(minutes), "--meta-out", meta],
                           capture_output=True, text=True, timeout=30)
        if p.returncode != 0:
            raise SystemExit("stand-in booking failed: %s" % p.stderr)
        return json.load(open(meta))

    def config(self, meta, steps, mode="rehearsal", overrides=None):
        b = os.path.join(self.root, "bin")
        commands = {"ps": [b + "/ps"], "pgrep": [b + "/pgrep"], "lsof": [b + "/lsof"],
                    "managername": ["/bin/launchctl", "managername"],
                    "console_owner": ["/usr/bin/stat", "-f", "%Su", "/dev/console"],
                    "launchctl_list": [b + "/launchctl-list"], "svc_stop": ["./svc.sh", "stop"],
                    "svc_start": ["./svc.sh", "start"], "power": [b + "/power"], "assertions": [b + "/pmset-assertions"],
                    "caffeinate": [b + "/caffeinate", "-i", "-s", "-w", "{driver_pid}"],
                    "timemachine": [b + "/timemachine"], "wake_check": [b + "/pmset-assertions", "check"]}
        lock_ino = os.stat(self.lock).st_ino if os.path.exists(self.lock) else 1
        paths = {"register_dir": self.register, "lock_path": self.lock, "lock_expected_ino": lock_ino,
                 "marker_path": self.marker, "launch_agents_dir": os.path.join(self.root, "LaunchAgents"),
                 "runners": self.runners}
        booking = {k: meta[k] for k in ("id", "owner", "start_text", "end_text", "start_epoch", "end_epoch")}
        booking["file"] = os.path.join(self.register, meta["id"] + ".txt")
        limits = {"min_free_bytes": 1, "runner_stop_wait_s": 5, "runner_start_wait_s": 5, "restore_reserve_s": 20,
                  "term_grace_s": 1, "supervisor_grace_s": 30, "owned_grace_s": 3, "supervisor_settle_s": 1}
        ids = n2_p2_config.own_identities()
        cfg = n2_p2_config.build(mode, booking, os.path.join(self.root, "runs"), steps, ids, commands, paths, limits,
                                 sandbox_root=self.root)
        for k, v in (overrides or {}).items():
            cfg[k] = v
        path = os.path.join(self.root, "config.json")
        json.dump(cfg, open(path, "x"), indent=1, sort_keys=True)
        return path

    def step(self, name, mode, timeout=8, extra=(), validate_mode="pass"):
        b = os.path.join(self.root, "bin")
        return {"name": name, "argv": [b + "/payload", mode] + list(extra), "cwd": self.root, "env": {}, "timeout_s": timeout,
                "validate": {"argv": [b + "/validate", validate_mode], "timeout_s": 5}}

    def state(self):
        rs = {os.path.basename(d): open(os.path.join(self.root, "launchd", os.path.basename(d))).read().strip()
              for d in self.runners}
        try:
            lines = [l for l in open(os.path.join(self.register, os.listdir(self.register)[0])).read().splitlines() if l]
        except (OSError, IndexError):
            lines = []
        alive_caff = []
        for n in os.listdir(os.path.join(self.root, "assertions")):
            try:
                os.kill(int(n), 0)
                alive_caff.append(int(n))
            except (ProcessLookupError, ValueError):
                pass
        holders = subprocess.run(["/usr/sbin/lsof", "-F", "p", self.lock], capture_output=True, text=True).stdout \
            if os.path.exists(self.lock) else ""
        return {"runners": rs, "marker_present": os.path.lexists(self.marker), "lock_exists": os.path.exists(self.lock),
                "lock_holders": [l for l in holders.splitlines() if l.startswith("p")], "caffeinate_alive": alive_caff}


def run_supervisor(sb, cfg, run_id, during=None, timeout=240):
    log = open(os.path.join(sb.root, "supervisor.out"), "w")
    p = subprocess.Popen([PY, "-I", os.path.join(HERE, "n2_p2_supervisor.py"), "--config", cfg, "--run-id", run_id],
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    if during:
        during(sb, run_id)
    rc = p.wait(timeout)
    events = []
    ep = os.path.join(sb.root, "runs", run_id, "events.jsonl")
    if os.path.exists(ep):
        events = [json.loads(l) for l in open(ep) if l.strip()]
    sup = [json.loads(l) for l in open(os.path.join(sb.root, "runs", "supervisor-%s.jsonl" % run_id)) if l.strip()]
    drc = next((e["rc"] for e in sup if e["event"] == "driver-exited"), None)
    return rc, drc, events, sup


def wait_event(sb, run_id, name, timeout=60):
    ep = os.path.join(sb.root, "runs", run_id, "events.jsonl")
    end = time.time() + timeout
    while time.time() < end:
        if os.path.exists(ep):
            for l in open(ep):
                if l.strip() and json.loads(l).get("event") == name:
                    return json.loads(l)
        time.sleep(0.2)
    raise SystemExit("event %s not seen" % name)


def driver_pid(sb, run_id):
    for l in open(os.path.join(sb.root, "runs", "supervisor-%s.jsonl" % run_id)):
        e = json.loads(l)
        if e["event"] == "driver-launched":
            return e["pid"]
    raise SystemExit("driver pid unknown")


def token_alive(sb, run_id):
    try:
        token = open(os.path.join(sb.root, "runs", run_id, "token.private")).read().strip()
    except OSError:
        return []
    out = subprocess.run(["/bin/ps", "-axE", "-o", "pid=,command="], capture_output=True, text=True).stdout
    return [l.split()[0] for l in out.splitlines() if ("N4aP2_TOKEN=" + token) in l]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, mode=0o700)
    only = set(a.only.split(",")) if a.only else None
    results = []

    def record(sid, what, ok, detail):
        results.append({"id": sid, "what": what, "as_expected": ok, "detail": detail})
        print("%s %-4s %s %s" % ("ok  " if ok else "FAIL", sid, what, "" if ok else json.dumps(detail, default=str)[:600]),
              flush=True)

    def restored(st, runners=("running", "running")):
        return (tuple(st["runners"].values()) == runners and not st["marker_present"] and st["lock_exists"]
                and not st["lock_holders"] and not st["caffeinate_alive"])

    def scenario(sid, what, sc, steps=("ok", "ok", "ok"), expect_driver=0, expect_sup=0, closure="SUCCESS", during=None,
                 extra_check=None, prep=None, step_timeouts=(8, 8, 8), booking=None, cfg_overrides=None,
                 expect_restored=True, runners_after=("running", "running"), validators=("pass", "pass", "pass")):
        if only and sid not in only:
            return
        sb = Sandbox(os.path.join(out, sid), sc)
        meta = sb.book(**(booking or {}))
        if prep:
            prep(sb)
        st_steps = []
        for i, (name, m) in enumerate(zip(("L1", "L2", "L3", "N3"), steps)):
            extra = (sb.marker,) if m == "marker-steal" else ()
            st_steps.append(sb.step(name, m, timeout=step_timeouts[i], extra=extra, validate_mode=validators[i]))
        cfg = sb.config(meta, st_steps, overrides=cfg_overrides)
        run_id = "reh-%s" % sid.lower()
        try:
            rc, drc, events, sup = run_supervisor(sb, cfg, run_id, during)
        except Exception as e:  # noqa: BLE001
            record(sid, what, False, {"error": str(e)})
            return
        st = sb.state()
        lines = [l for l in open(meta["file"]).read().splitlines() if l]
        closed = [l for l in lines[1:] if "| CLOSED |" in l]
        detail = {"driver_rc": drc, "supervisor_rc": rc, "closure": closed, "state": st,
                  "events": [e["event"] for e in events][-12:], "owned_alive": token_alive(sb, run_id)}
        ok = drc == expect_driver and rc == expect_sup and len(closed) == 1 and closed[0].split("| CLOSED | ")[1].startswith(closure)
        ok = ok and (restored(st, runners_after) if expect_restored else True) and not detail["owned_alive"]
        if extra_check:
            ok = ok and extra_check(sb, events, sup, detail)
        record(sid, what, ok, detail)

    def has(events, name, **kw):
        return any(e.get("event") == name and all(e.get(k) == v for k, v in kw.items()) for e in events)

    def notices(sb, path=None):
        try:
            return [json.loads(l)["event"] for l in open(path or os.path.join(sb.root, "notices.jsonl")) if l.strip()]
        except OSError:
            return []

    NOTICES = ["supervisor-started", "driver-launched", "driver-exited", "restoration", "booking-closed"]

    # ---- the driver and supervisor
    scenario("S1", "owner booking, all clear: L1 and L2 run, host restored, booking SUCCESS", {},
             extra_check=lambda sb, ev, sup, d: has(ev, "runner-stop") and has(ev, "marker-created")
             and has(ev, "wake-assertion", ok=True) and has(ev, "lock-released", verified=True)
             and sum(1 for e in ev if e.get("event") == "ownership" and e.get("ok")) == 6
             and notices(sb) == NOTICES)

    scenario("N3-full", "full four-stage stand-in", {}, steps=("ok",)*4,
             validators=("pass",)*4, step_timeouts=(8,)*4,
             extra_check=lambda sb, ev, sup, d: sum(e.get("event") == "ownership" and e.get("ok",False) for e in ev) == 8)
    scenario("N3-pressure", "unsafe host refused", {}, cfg_overrides={"simulate_unsafe_host": True},
             expect_driver=3, expect_sup=4, closure="INCOMPLETE")

    # The live launch path: the supervisor is started before the window and waits for it.
    scenario("S23", "supervisor started before the window waits for it, then runs and restores", {},
             booking={"start": dt.datetime.now(TZ).replace(second=0, microsecond=0) + dt.timedelta(minutes=1)},
             extra_check=lambda sb, ev, sup, d: has(sup, "wait-for-window") and has(ev, "lock-released", verified=True))

    def foreign(sb):
        open(os.path.join(sb.register, "R2X-FOREIGN.txt"), "w").write(
            "R2X-FOREIGN | owner Another study (P2) | %s to %s | exclusive CPU/GPU/ANE | manually coordinated by Larry\n" % (
                dt.datetime.now(TZ).strftime("%Y-%m-%d %H:%M %Z"),
                (dt.datetime.now(TZ) + dt.timedelta(minutes=30)).strftime("%Y-%m-%d %H:%M %Z")))
    scenario("S2", "foreign booking overlaps: skipped before any host change", {}, expect_driver=3, expect_sup=4,
             closure="INCOMPLETE", prep=foreign, extra_check=lambda sb, ev, sup, d: not has(ev, "runner-stop")
             and not has(ev, "lock-acquired"))
    scenario("S3", "wrong owner on the booking: skipped", {}, expect_driver=3, expect_sup=4, closure="INCOMPLETE",
             booking={"owner": "Someone else (P2)"}, extra_check=lambda sb, ev, sup, d: not has(ev, "lock-acquired"))
    holder = {}

    def hold_lock(sb):
        holder["p"] = subprocess.Popen([PY, "-I", "-c", "import fcntl,os,sys,time; fd=os.open(sys.argv[1], os.O_RDONLY); "
                                        "fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); time.sleep(600)", sb.lock],
                                       stdout=subprocess.PIPE, text=True)
        holder["p"].stdout.readline()

    def release_lock_after(check):
        # The host state was captured while the scenario's own stand-in still held the lock, so "restored" here
        # means: every restoration fact holds, and the only lock holder is that stand-in. Then the stand-in ends.
        def f(sb, ev, sup, d):
            st = d["state"]
            only_standin = st["lock_holders"] == ["p%d" % holder["p"].pid]
            rest = (tuple(st["runners"].values()) == ("running", "running") and not st["marker_present"]
                    and st["lock_exists"] and not st["caffeinate_alive"])
            holder["p"].kill()
            holder["p"].wait()
            return only_standin and rest and check(sb, ev, sup, d)
        return f
    scenario("S4", "busy lock (another process holds it, lsof sees it): skipped", {}, expect_driver=3, expect_sup=4,
             closure="INCOMPLETE", prep=hold_lock, expect_restored=False,
             extra_check=release_lock_after(lambda sb, ev, sup, d: not has(ev, "lock-acquired") and not has(ev, "runner-stop")))
    scenario("S5", "busy flock that lsof cannot see: P2 nonblocking flock refuses", {"lsof": "none"}, expect_driver=3,
             expect_sup=4, closure="INCOMPLETE", prep=hold_lock, expect_restored=False,
             extra_check=release_lock_after(lambda sb, ev, sup, d: has(ev, "skipped", phase="P2") and not has(ev, "runner-stop")))
    scenario("S6", "a timing marker from another owner: skipped, marker untouched",
             {"marker_text": "owner Another window | other\n"}, expect_driver=3, expect_sup=4, closure="INCOMPLETE",
             expect_restored=False, extra_check=lambda sb, ev, sup, d: open(sb.marker).read() == "owner Another window | other\n"
             and not has(ev, "lock-acquired"))
    scenario("S7", "active CI worker: skipped", {"ci": "active"}, expect_driver=3, expect_sup=4, closure="INCOMPLETE",
             extra_check=lambda sb, ev, sup, d: not has(ev, "lock-acquired"))
    scenario("S8", "missing lock: skipped, never created", {"no_lock": True}, expect_driver=3, expect_sup=4,
             closure="INCOMPLETE", expect_restored=False,
             extra_check=lambda sb, ev, sup, d: not os.path.exists(sb.lock) and not has(ev, "lock-acquired"))
    scenario("S9", "failed inspection: lsof error is not 'no holder'", {"lsof": "error"}, expect_driver=3, expect_sup=4,
             closure="INCOMPLETE", extra_check=lambda sb, ev, sup, d: not has(ev, "lock-acquired"))
    scenario("S10", "failed inspection: pgrep error is not 'no CI'", {"ci": "error"}, expect_driver=3, expect_sup=4,
             closure="INCOMPLETE", extra_check=lambda sb, ev, sup, d: not has(ev, "lock-acquired"))
    scenario("S11", "failed inspection: process table unavailable", {"ps": "error"}, expect_driver=3, expect_sup=4,
             closure="INCOMPLETE", extra_check=lambda sb, ev, sup, d: not has(ev, "lock-acquired"))
    scenario("S12", "foreign workload present: skipped", {"foreign": ["4242     1 /usr/bin/java -jar other.jar"]},
             expect_driver=3, expect_sup=4, closure="INCOMPLETE", extra_check=lambda sb, ev, sup, d: not has(ev, "lock-acquired"))
    scenario("S13", "interrupted child (L1 interrupts itself): stop, L2 not run, restored", {}, steps=("selfint", "ok"),
             expect_driver=4, expect_sup=4, closure="INCOMPLETE",
             extra_check=lambda sb, ev, sup, d: not any(e.get("role") == "L2" for e in ev if e.get("event") == "spawn"))
    scenario("S14", "L1 fails: first divergence kept, L2 not run, restored", {}, steps=("fail", "ok"), expect_driver=4,
             expect_sup=4, closure="INCOMPLETE",
             extra_check=lambda sb, ev, sup, d: not any(e.get("role") == "L2" for e in ev if e.get("event") == "spawn"))
    scenario("S15", "hard bound: a hanging step's whole group is ended", {}, steps=("hang", "ok"), step_timeouts=(3, 8),
             expect_driver=4, expect_sup=4, closure="INCOMPLETE",
             extra_check=lambda sb, ev, sup, d: has(ev, "step-ending") and has(ev, "signal-sent"))
    scenario("S16", "escaped grandchild (new session) is found by token and ended", {}, steps=("escape", "ok"),
             extra_check=lambda sb, ev, sup, d: has(ev, "token-sweep"))

    def sigterm_driver(sb, run_id):
        wait_event(sb, run_id, "step-start")
        os.kill(driver_pid(sb, run_id), signal.SIGTERM)
    scenario("S17", "driver interrupted (SIGTERM) during L1: stops, restores", {}, steps=("hang", "ok"), step_timeouts=(30, 8),
             expect_driver=4, expect_sup=4, closure="INCOMPLETE", during=sigterm_driver,
             extra_check=lambda sb, ev, sup, d: has(ev, "step-ending"))

    def sigkill_driver(sb, run_id):
        wait_event(sb, run_id, "step-start")
        os.kill(driver_pid(sb, run_id), signal.SIGKILL)
    scenario("S18", "recovery: driver killed during L1; supervisor ends owned work, removes its marker, restarts runners",
             {}, steps=("hang", "ok"), step_timeouts=(4, 8), expect_driver=-9, expect_sup=4, closure="INCOMPLETE",
             during=sigkill_driver, extra_check=lambda sb, ev, sup, d: any(
                 e["event"] == "independent-check" and e.get("attempt") == 2 for e in sup) or any(
                 "removed the driver's own marker" in str(e) for e in sup))
    scenario("S19", "ownership lost mid-run (marker replaced): stop; foreign marker left untouched",
             {}, steps=("marker-steal", "ok"), expect_driver=5, expect_sup=4, closure="INCOMPLETE", expect_restored=False,
             extra_check=lambda sb, ev, sup, d: "SomeoneElse" in open(sb.marker).read()
             and d["state"]["runners"] == {"alpha": "running", "beta": "running"} and not d["state"]["lock_holders"])
    scenario("S20", "a runner initially stopped stays stopped", {"runner_state": {"beta": "stopped"}},
             runners_after=("running", "stopped"),
             extra_check=lambda sb, ev, sup, d: has(ev, "runner-left-alone", label="actions.runner.standin.beta"))

    # ---- N2 operator notices: written by the supervisor itself, on every path, and never fatal
    scenario("S24", "notices: an unwritable notice file never stops or alters the run", {},
             cfg_overrides={"notice_path": "/nonexistent-n2-rehearsal/notices.jsonl"},
             extra_check=lambda sb, ev, sup, d: sum(1 for e in sup if e.get("event") == "notice"
                                                    and str(e.get("written")).startswith("failed")) == 5)
    scenario("S25", "notices on a failing run: launch, exit, restoration and closure announced", {},
             steps=("fail", "ok", "ok"), expect_driver=4, expect_sup=4, closure="INCOMPLETE",
             extra_check=lambda sb, ev, sup, d: notices(sb) == NOTICES)
    scenario("S26", "notices on a run skipped before any host change", {}, expect_driver=3, expect_sup=4,
             closure="INCOMPLETE", prep=foreign, extra_check=lambda sb, ev, sup, d: notices(sb) == NOTICES
             and not has(ev, "lock-acquired"))
    scenario("S27", "three steps: L3 runs after L1 and L2, each validated", {},
             extra_check=lambda sb, ev, sup, d: [e.get("role") for e in ev if e.get("event") == "spawn"
                                                 and e.get("role") in ("L1", "L2", "L3")] == ["L1", "L2", "L3"])

    # ---- N2 corrections: a step is success only when its own validator says so (false success is refused)
    def spawned(ev):
        return [e.get("role") for e in ev if e.get("event") == "spawn"]

    def stopped_at(step):
        later = {"L1": ("L2", "L3"), "L2": ("L3",), "L3": ()}[step]
        return lambda sb, ev, sup, d: not [r for r in spawned(ev) if r in later]

    scenario("S28", "L2 exits 0 but its validator rejects (a stale or missing receipt): stop, L3 never runs, restored",
             {}, validators=("pass", "reject", "pass"), expect_driver=4, expect_sup=4, closure="INCOMPLETE",
             extra_check=stopped_at("L2"))
    scenario("S29", "L3 exits 0 but its validator rejects (an incorrect artifact): stop, restored", {},
             validators=("pass", "pass", "reject"), expect_driver=4, expect_sup=4, closure="INCOMPLETE",
             extra_check=stopped_at("L3"))
    scenario("S30", "L2 validator prints PASS but exits 1: not success, L3 never runs", {},
             validators=("pass", "pass-rc1", "pass"), expect_driver=4, expect_sup=4, closure="INCOMPLETE",
             extra_check=stopped_at("L2"))
    scenario("S31", "L3 validator exits 0 with a FAIL verdict (an unexpected skip): not success", {},
             validators=("pass", "pass", "fail-rc0"), expect_driver=4, expect_sup=4, closure="INCOMPLETE",
             extra_check=stopped_at("L3"))
    scenario("S32", "L1 validator prints no JSON verdict: not success, L2 and L3 never run", {},
             validators=("garbage", "pass", "pass"), expect_driver=4, expect_sup=4, closure="INCOMPLETE",
             extra_check=stopped_at("L1"))
    scenario("S33", "L3 payload hangs: its bound ends the group, restored", {}, steps=("ok", "ok", "hang"),
             step_timeouts=(8, 8, 3), expect_driver=4, expect_sup=4, closure="INCOMPLETE")
    scenario("S34", "L2 validator hangs: its bound ends it, not success, L3 never runs", {},
             validators=("pass", "hang", "pass"), expect_driver=4, expect_sup=4, closure="INCOMPLETE",
             extra_check=stopped_at("L2"))

    # ---- N2 corrections: the real L2 and L3 verifiers reject false success independently. Each case copies the
    # reviewed round's real receipts (read only), changes one thing, and runs the verifier with the reviewed run's own
    # arguments. Controls: the untampered copies pass the verifier that accepted them live.
    def real_validators():
        events = [json.loads(l) for l in open(os.path.join(PRIOR_RUN, "events.jsonl")) if l.strip()]
        live = {e["role"]: e["argv"] for e in events if e.get("event") == "spawn"
                and e.get("role") in ("L2-validate", "L3-validate")}
        verifiers = {"L2": [("n1", os.path.join(N1, "consumer-r1", "n1_receipts_verify.py"))],
                     "L3": [("n2", os.path.join(N1, "consumer-n2", "n2_receipts_verify.py")),
                            ("n2c", os.path.join(N1, "consumer-n2c", "n2_receipts_verify.py"))]}

        def run_case(cid, what, step, tamper, expect, which=None, arg_edit=None):
            if only and cid.split("-")[0] not in only and cid not in only:
                return
            for tag, verifier in verifiers[step]:
                if which and tag not in which:
                    continue
                d = os.path.join(out, "V", "%s-%s" % (cid, tag))
                os.makedirs(d, mode=0o700)
                receipts = os.path.join(d, "receipts")
                shutil.copytree(os.path.join(PRIOR_RUN, step, "receipts"), receipts, symlinks=True)
                if tamper:
                    tamper(receipts)
                argv = list(live[step + "-validate"])
                argv[2] = verifier
                argv[4] = receipts
                if arg_edit:
                    argv = arg_edit(argv)
                p = subprocess.run(argv, capture_output=True, text=True, timeout=60)
                try:
                    v = json.loads(p.stdout)
                except ValueError:
                    v = {}
                want = expect[tag] if isinstance(expect, dict) else expect
                ok = (p.returncode, v.get("verdict")) == ((0, "PASS") if want == "PASS" else (1, "FAIL"))
                record("%s-%s" % (cid, tag), what + " (" + os.path.basename(os.path.dirname(verifier)) + ")", ok,
                       {"rc": p.returncode, "verdict": v.get("verdict"), "failures": (v.get("failures") or [])[:4]})

        def last_process(receipts):
            return sorted(f for f in os.listdir(receipts) if f.startswith("process-"))[-1]

        def drop_last(receipts):
            rec = json.load(open(os.path.join(receipts, last_process(receipts))))
            for f in (last_process(receipts), rec["name"] + ".stdout", rec["name"] + ".stderr"):
                os.unlink(os.path.join(receipts, f))

        def append_stdout(receipts):
            rec = json.load(open(os.path.join(receipts, last_process(receipts))))
            with open(os.path.join(receipts, rec["name"] + ".stdout"), "a") as fh:
                fh.write("tampered=1\n")

        def forge(receipts):
            # A process that claims success and nothing else, with digests made consistent: only the facts can tell.
            import hashlib
            name = last_process(receipts)
            rec = json.load(open(os.path.join(receipts, name)))
            so = os.path.join(receipts, rec["name"] + ".stdout")
            open(so, "w").write("scenario=%s\nmodule=external.n2consumer\nruntime-module=org.dynamisengine.npu\n"
                                "VERDICT PASS %s\n" % (rec["name"], rec["name"]))
            rec["stdout_sha256"] = hashlib.sha256(open(so, "rb").read()).hexdigest()
            os.unlink(os.path.join(receipts, name))
            json.dump(rec, open(os.path.join(receipts, name), "x"))

        def set_arg(flag, value):
            def edit(argv):
                argv = list(argv)
                argv[argv.index(flag) + 1] = value
                return argv
            return edit

        def later(argv):
            argv = list(argv)
            i = argv.index("--not-before")
            argv[i + 1] = str(float(argv[i + 1]) + 3600)
            return argv

        run_case("V1", "control: the untampered L2 receipts pass", "L2", None, "PASS")
        run_case("V1", "control: the untampered L3 receipts pass the reviewed verifier; the corrections' verifier"
                 " rejects them (they carry no binding-name checks)", "L3", None, {"n2": "PASS", "n2c": "FAIL"})
        for step in ("L2", "L3"):
            run_case("V2", "stale receipts (--not-before after they were made)", step, None, "FAIL", arg_edit=later)
            run_case("V3", "missing receipt (the last process's recorded output removed)", step,
                     lambda r: os.unlink(os.path.join(r, json.load(open(os.path.join(r, last_process(r))))["name"]
                                                      + ".stdout")), "FAIL")
            run_case("V4", "no receipts at all (an empty directory)", step,
                     lambda r: [shutil.rmtree(r), os.mkdir(r, 0o700)], "FAIL")
            run_case("V5", "incorrect artifact: another jar digest", step, None, "FAIL",
                     arg_edit=set_arg("--jar-sha256", "0" * 64))
            run_case("V6", "incorrect artifact: another library digest", step, None, "FAIL",
                     arg_edit=set_arg("--library-sha256", "1" * 64))
            run_case("V7", "a process output altered after its digest was recorded", step, append_stdout, "FAIL")
            run_case("V8", "forged success: the last process says only VERDICT PASS, digests consistent", step, forge,
                     "FAIL")
        run_case("V9", "unexpected skip: the transport scenario never ran (its record and outputs absent, summary still ok)",
                 "L3", drop_last, "FAIL")
        run_case("V9", "unexpected skip: the last inspection never ran (its record and outputs absent, summary still ok)",
                 "L2", drop_last, "FAIL")

    real_validators()

    # ---- mode safety: the driver refuses a rehearsal config that names a live path, and a live config with stand-ins
    for sid, what, ov in (("S21", "rehearsal config naming the live lock is refused", {"lock_path": "/tmp/dynamis-gpu-benchmark.lock"}),
                          ("S22", "live-mode config with stand-in paths is refused", {"mode": "live"})):
        if only and sid not in only:
            continue
        sb = Sandbox(os.path.join(out, sid), {})
        meta = sb.book()
        cfg = sb.config(meta, [sb.step("L1", "ok"), sb.step("L2", "ok")], overrides=ov)
        p = subprocess.run([PY, "-I", os.path.join(HERE, "n2_p2_driver.py"), "--config", cfg, "--run-id", "reh-" + sid.lower()],
                           capture_output=True, text=True, timeout=60)
        res = json.load(open(os.path.join(sb.root, "runs", "reh-" + sid.lower(), "driver-result.json")))
        ok = p.returncode == 2 and res["outcome"] == "error" and sb.state()["runners"] == {"alpha": "running", "beta": "running"}
        record(sid, what, ok, {"rc": p.returncode, "reasons": res.get("reasons")})

    # ---- the corrected passive gate
    def gate(gid, what, sc, expect, prep=None, booking_offset_min=None):
        if only and gid not in only:
            return
        sb = Sandbox(os.path.join(out, gid), sc)
        if booking_offset_min is not None:
            sb.book(start=dt.datetime.now(TZ).replace(second=0, microsecond=0) + dt.timedelta(minutes=booking_offset_min))
        if prep:
            prep(sb)
        b = os.path.join(sb.root, "bin")
        gcfg = {"register_dir": sb.register, "lock_path": sb.lock, "marker_path": sb.marker,
                "log_path": os.path.join(sb.root, "logs", "gate.jsonl"), "r2_status_base": os.path.join(sb.root, "studies"),
                "commands": {"lsof": [b + "/lsof"], "pgrep": [b + "/pgrep"]}}
        cp = os.path.join(sb.root, "gate-standin.json")
        json.dump(gcfg, open(cp, "w"))
        p = subprocess.run([PY, "-I", os.path.join(os.path.dirname(HERE), "p2", "n1_hostprobe.py"), "gate", gid, "--standin", cp],
                           capture_output=True, text=True, timeout=60)
        try:
            v = json.loads(p.stdout)
        except ValueError:
            v = {}
        if holder.get("p"):
            holder["p"].kill()
            holder["p"].wait()
            holder["p"] = None
        ok = p.returncode == {"CLEAR": 0, "PROTECTED": 3, "UNKNOWN": 4}[expect] and v.get("verdict") == expect
        record(gid, what, ok, {"rc": p.returncode, "verdict": v.get("verdict"), "reasons": v.get("reasons"),
                               "unknown": v.get("unknown")})

    gate("G1", "gate: everything clear", {}, "CLEAR")
    gate("G2", "gate: a detected CI worker blocks (reviewed defect)", {"ci": "active"}, "PROTECTED")
    gate("G3", "gate: pgrep error is UNKNOWN", {"ci": "error"}, "UNKNOWN")
    gate("G4", "gate: lsof error is UNKNOWN", {"lsof": "error"}, "UNKNOWN")
    gate("G5", "gate: missing lock is UNKNOWN", {"no_lock": True}, "UNKNOWN")
    gate("G6", "gate: marker present is PROTECTED", {"marker_text": "owner x\n"}, "PROTECTED")
    gate("G7", "gate: lock open by a process is PROTECTED", {}, "PROTECTED", prep=hold_lock)
    gate("G8", "gate: booking starting within the margin is PROTECTED", {}, "PROTECTED", booking_offset_min=30)
    gate("G9", "gate: booking beyond the margin is CLEAR", {}, "CLEAR", booking_offset_min=90)

    def bad_booking(sb):
        open(os.path.join(sb.register, "BROKEN.txt"), "w").write("BROKEN | owner x | sometime | exclusive\n")
    gate("G10", "gate: an unparsable open booking is UNKNOWN", {}, "UNKNOWN", prep=bad_booking)

    with open(os.path.join(out, "results.json"), "x") as fh:
        json.dump(results, fh, indent=1, default=str)
    bad = [r["id"] for r in results if not r["as_expected"]]
    print("N2 rehearsal: %d scenarios, %d as expected%s" % (len(results), len(results) - len(bad),
                                                           (", NOT AS EXPECTED: %s" % bad) if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
