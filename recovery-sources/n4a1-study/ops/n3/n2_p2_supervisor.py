#!/usr/bin/env python3
"""N2 tensor transport live batch: independent recovery supervisor (derived from the N1 supervisor by
derive_from_n1.py; adds the operator notices below). Python 3.11+ standard library only.

    python3 -I n1_p2_supervisor.py --config CONFIG.json --run-id RUN_ID

Shares no code with the driver. Launches the pinned driver once (never again), as its own child, and bounds it: if
the driver is still alive after the booking's end plus a grace period it is sent SIGTERM, then SIGKILL. After the
driver exits, for whatever reason, the supervisor:
  1. waits, bounded by the last step's recorded hard deadline, for processes carrying the run's token to end, then
     ends any that remain (they are this run's by the random token and their start time);
  2. checks restoration independently: lock holders and inode, the timing marker, the runner services the driver
     stopped and their listeners, the driver's wake assertion, owned processes;
  3. if the lock has no holder, undoes only what the driver's own event log shows it changed (its own marker, the
     runner services it stopped), then checks again;
  4. closes the booking with the established register tool, with the truthful status, and reads the closure back;
  5. writes a durable recovery receipt (O_EXCL) next to the run.
It never opens the lock, starts a payload, or touches another owner's marker, booking or process.
Operator notices (N2): the supervisor itself appends one JSON line, fsynced, to the configured notice file when
it starts, when it launches the driver (before the driver can change anything), when the driver exits, after
its independent restoration check, and after the booking closure readback; and posts the same events as a
macOS user notification (best effort, bounded, never fatal). Other sessions watch the file; nothing is sent
over another session's channel.
Exit: 0 driver completed and restoration verified; 4 incomplete but restored; 5 restoration not verified.
"""
import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class Sup:
    def __init__(self, cfg_path, run_id):
        raw = open(cfg_path, "rb").read()
        self.cfg_path, self.cfg, self.run_id = cfg_path, json.loads(raw), run_id
        self.cfg_sha = hashlib.sha256(raw).hexdigest()
        self.runs = self.cfg["runs_dir"]
        self.run_dir = os.path.join(self.runs, run_id)
        self.log_path = os.path.join(self.runs, "supervisor-%s.jsonl" % run_id)
        self.st = {"run_id": run_id, "config_sha256": self.cfg_sha, "supervisor_sha256": sha(os.path.abspath(__file__))}
        self.stopping = None
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, self._sig)

    def _sig(self, signum, _f):
        self.stopping = signal.Signals(signum).name

    def notice(self, event, **kw):
        """Operator notice, written by this process itself (N2). Never raises."""
        rec = {"event": event, "run_id": self.run_id, "booking_id": self.cfg["booking"]["id"],
               "epoch": round(time.time(), 3), "local": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
        rec.update(kw)
        line = json.dumps(rec, sort_keys=True, default=str)
        try:
            fd = os.open(self.cfg["notice_path"], os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o644)
            os.write(fd, (line + "\n").encode())
            os.fsync(fd)
            os.close(fd)
            if self.cfg.get("independent_status"):
                with open(self.cfg["independent_status"], "a") as status:
                    status.write(line + "\n")
                    status.flush()
                    os.fsync(status.fileno())
            written = True
        except OSError as e:
            written = "failed: %s" % e
        posted = None
        if self.cfg.get("notify_cmd"):
            text = "%s %s: %s" % (self.cfg["booking"]["id"], event, " ".join("%s=%s" % kv for kv in kw.items()))[:200]
            script = 'display notification "%s" with title "DynamisNPU N4a P2"' % text.replace('"', "'").replace("\\", "/")
            try:
                posted = subprocess.run(self.cfg["notify_cmd"] + [script], capture_output=True, timeout=10).returncode
            except (OSError, subprocess.TimeoutExpired) as e:
                posted = "failed: %s" % e
        self.log("notice", notice=event, written=written, posted=posted)

    def log(self, event, **kw):
        rec = {"event": event, "epoch": round(time.time(), 3), "local": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
        rec.update(kw)
        fd = os.open(self.log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        os.write(fd, (json.dumps(rec, sort_keys=True, default=str) + "\n").encode())
        os.fsync(fd)
        os.close(fd)
        print("[sup %s] %s %s" % (time.strftime("%H:%M:%S"), event,
                                  " ".join("%s=%s" % (k, v) for k, v in kw.items() if len(str(v)) < 100)), flush=True)

    def cmd(self, argv, timeout=60, cwd=None):
        try:
            p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=cwd, stdin=subprocess.DEVNULL)
            return p.returncode, p.stdout, p.stderr
        except (subprocess.TimeoutExpired, OSError) as e:
            return None, "", str(e)

    # ---------------------------------------------------------------- probes (independent of the driver's code)

    def holders(self):
        rc, out, err = self.cmd(self.cfg["commands"]["lsof"] + ["-F", "p", self.cfg["lock_path"]], timeout=30)
        pids = [int(l[1:]) for l in out.splitlines() if l.startswith("p") and l[1:].isdigit()]
        if rc == 0 and pids:
            return pids, None
        if rc == 1 and not out.strip() and not err.strip():
            return [], None
        return None, "lsof rc %r %s" % (rc, err.strip()[:120])

    def token_pids(self, token):
        rc, out, err = self.cmd(self.cfg["commands"]["ps"] + ["-axE", "-o", "pid=,command="], timeout=30)
        if rc != 0:
            return None
        return [int(l.split()[0]) for l in out.splitlines() if ("N4aP2_TOKEN=" + token) in l and l.split()[0].isdigit()
                and int(l.split()[0]) != os.getpid()]

    def services(self):
        rc, out, _ = self.cmd(self.cfg["commands"]["launchctl_list"], timeout=30)
        if rc != 0:
            return None
        running = {}
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                running[parts[2].strip()] = parts[0].strip().isdigit()
        return running

    def listeners(self):
        rc, out, _ = self.cmd(self.cfg["commands"]["ps"] + ["-axo", "pid=,ppid=,command="], timeout=30)
        if rc != 0:
            return None
        return sum(1 for l in out.splitlines() if "/bin/Runner.Listener" in l)

    @staticmethod
    def svc_label(d):
        try:
            m = re.search(r'^SVC_NAME="([^"]+)"', open(os.path.join(d, "svc.sh")).read(), re.M)
            return m.group(1) if m else None
        except OSError:
            return None

    # ---------------------------------------------------------------- flow

    def launch(self):
        argv = [sys.executable, "-I", self.cfg["driver_path"], "--config", self.cfg_path, "--run-id", self.run_id]
        out = open(os.path.join(self.runs, "driver-%s.stdout" % self.run_id), "xb")
        err = open(os.path.join(self.runs, "driver-%s.stderr" % self.run_id), "xb")
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
        self.st["driver_pid"] = p.pid
        self.log("driver-launched", pid=p.pid, argv=argv)
        self.notice("driver-launched", driver_pid=p.pid, booking_end=self.cfg["booking"]["end_text"],
                    steps=[s["name"] for s in self.cfg["steps"]], scope="CPU and preferred; P2 lock, marker, runner services")
        bound = self.cfg["booking"]["end_epoch"] + self.cfg["limits"]["supervisor_grace_s"]
        forwarded = False
        while True:
            try:
                rc = p.wait(0.5)
                break
            except subprocess.TimeoutExpired:
                pass
            if self.stopping and not forwarded:
                forwarded = True
                self.log("forward-signal", to=p.pid, signal="SIGTERM", because=self.stopping)
                p.send_signal(signal.SIGTERM)
            if time.time() > bound:
                self.log("driver-overran", bound_epoch=bound)
                p.send_signal(signal.SIGTERM)
                try:
                    rc = p.wait(30)
                except subprocess.TimeoutExpired:
                    p.kill()
                    rc = p.wait()
                break
        self.st["driver_rc"] = rc
        self.log("driver-exited", rc=rc)
        self.notice("driver-exited", rc=rc)
        return rc

    def post_run(self, rc):
        c = self.cfg
        events, res = [], {}
        try:
            events = [json.loads(l) for l in open(os.path.join(self.run_dir, "events.jsonl")) if l.strip()]
        except (OSError, ValueError):
            pass
        try:
            res = json.load(open(os.path.join(self.run_dir, "driver-result.json")))
        except (OSError, ValueError):
            res = {}
        try:
            token = open(os.path.join(self.run_dir, "token.private")).read().strip()
        except OSError:
            token = None
        stopped = [e.get("label") for e in events if e.get("event") == "runner-stop"]
        marker_created = next((e for e in events if e.get("event") == "marker-created"), None)
        caff = next((e.get("pid") for e in events if e.get("event") == "spawn" and e.get("role") == "caffeinate"), None)
        deadlines = [e.get("deadline_epoch") for e in events if e.get("event") == "step-start" and e.get("deadline_epoch")]
        changed = any(e.get("event") in ("lock-acquired", "runner-stop", "marker-created") for e in events) or caff is not None
        dpid = self.st.get("driver_pid")
        fixes, notes = [], []
        # 1. owned processes: wait to the last hard deadline (plus grace), then end them
        left = []
        if token:
            until = max(deadlines + [time.time()]) + c["limits"]["owned_grace_s"]
            while True:
                left = self.token_pids(token)
                if left is None or not left or time.time() > until:
                    break
                self.log("owned-wait", alive=left)
                time.sleep(2)
            if left:
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    for pid in left:
                        try:
                            os.kill(pid, sig)
                        except ProcessLookupError:
                            pass
                    time.sleep(c["limits"]["term_grace_s"])
                    left = self.token_pids(token)
                    if not left:
                        break
                fixes.append("ended owned processes by token")
        else:
            notes.append("no run token: the driver did not reach its setup")
        # 2-3. independent check, then undo only the driver's own changes if the lock is free
        for attempt in (1, 2):
            holders, herr = self.holders()
            try:
                lst = os.lstat(c["lock_path"])
                lock_ok = lst.st_ino == c["lock_expected_ino"] and (lst.st_mode & 0o170000) == 0o100000
            except OSError:
                lock_ok = False
            try:
                text = open(c["marker_path"]).read()
                marker_present, marker_ours = True, ("(%s)" % self.run_id) in text
            except FileNotFoundError:
                marker_present, marker_ours = False, False
            except OSError:
                marker_present, marker_ours = True, False
            running = self.services()
            missing = None if running is None else [l for l in stopped if not running.get(l)]
            n_listen = self.listeners()
            init = (res.get("runners_seen_p1") or {}).get("runners", [])
            init_listen = sum(len(r.get("listener_pids") or []) for r in init) if init else None
            rc_a, asserts, _ = self.cmd(c["commands"]["assertions"], timeout=30)
            wake_left = caff is not None and (rc_a != 0 or ("pid %d(caffeinate)" % caff) in asserts)
            owned = self.token_pids(token) if token else []
            ours = None if holders is None else [h for h in holders if h == dpid or h in (owned or [])]
            chk = {"host_changed_by_driver": changed, "lock_holders": holders, "lock_holders_owned": ours,
                   "lock_holder_error": herr, "lock_identity_ok": lock_ok,
                   "marker_present": marker_present, "marker_ours": marker_ours, "runners_stopped_by_driver": stopped,
                   "runners_not_running": missing, "listeners_now": n_listen, "listeners_initial": init_listen,
                   "driver_wake_assertion_alive": wake_left, "owned_processes_alive": owned}
            self.log("independent-check", attempt=attempt, **chk)
            if not changed:
                # The driver changed nothing on the host: only its own processes could remain.
                restored = owned == []
            else:
                restored = (ours == [] and lock_ok and not (marker_present and marker_ours) and missing == []
                            and not wake_left and owned == []
                            and (init_listen is None or (n_listen is not None and n_listen >= init_listen)))
            if marker_present and not marker_ours:
                notes.append("a marker that is not this run's is present; left untouched")
            if holders and holders != ours:
                notes.append("lock open by processes that are not this run's: %s" % [h for h in holders if h not in (ours or [])])
            if restored or attempt == 2 or ours != []:
                break
            if marker_present and marker_ours and marker_created:
                try:
                    st = os.lstat(c["marker_path"])
                    if st.st_ino == marker_created.get("ino"):
                        os.unlink(c["marker_path"])
                        fixes.append("removed the driver's own marker")
                except OSError as e:
                    notes.append("marker removal failed: %s" % e)
            for label in missing or []:
                d = next((x for x in c["runners"] if self.svc_label(x) == label), None)
                if d:
                    r = self.cmd(c["commands"]["svc_start"], timeout=90, cwd=d)
                    fixes.append("started %s (rc %r)" % (label, r[0]))
            if not fixes:
                break
            time.sleep(c["limits"].get("supervisor_settle_s", 5))
        self.st.update(independent_check=chk, restored=restored, fixes=fixes, notes=notes)
        self.notice("restoration", restored=restored, lock_holders=chk.get("lock_holders"),
                    marker_ours=chk.get("marker_ours"), runners_not_running=chk.get("runners_not_running"))
        outcome = res.get("outcome") or "driver result missing"
        if not restored:
            status = "INCOMPLETE restoration not verified; driver %s (exit %s)" % (outcome, rc)
        elif rc == 0 and outcome == "completed":
            status = "SUCCESS"
        else:
            status = "INCOMPLETE %s (driver exit %s); host restored" % (outcome, rc)
        return status, restored

    def close_booking(self, status):
        b = self.cfg["booking"]
        rc, out, err = self.cmd(self.cfg["close_cmd"] + ["--status", status], timeout=60)
        try:
            lines = [l for l in open(b["file"]).read().splitlines() if l.strip()]
        except OSError:
            lines = []
        want = "%s | CLOSED | %s" % (b["id"], status)
        ok = lines[-1:] == [want] and sum("| CLOSED |" in l for l in lines[1:]) == 1
        self.st["booking_closure"] = {"rc": rc, "status": status, "readback": lines[-1] if lines else None, "verified": ok,
                                      "stderr": err.strip()[:200]}
        self.log("booking-closed", rc=rc, verified=ok, readback=lines[-1] if lines else None)
        self.notice("booking-closed", verified=ok, readback=lines[-1] if lines else None)
        return ok

    def receipt(self):
        path = os.path.join(self.runs, "RECOVERY-RECEIPT-%s.json" % self.run_id)
        rec = dict(self.st, booking_id=self.cfg["booking"]["id"], written=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                   written_epoch=time.time())
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
        os.write(fd, (json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n").encode())
        os.fsync(fd)
        os.close(fd)
        self.log("receipt", path=os.path.basename(path))

    def main(self):
        if self.cfg.get("supervisor_sha256") != self.st["supervisor_sha256"]:
            raise SystemExit("config pins another supervisor; refusing")
        if sha(self.cfg["driver_path"]) != self.cfg["driver_sha256"]:
            raise SystemExit("driver differs from the pinned digest; refusing")
        self.log("start", pid=os.getpid(), config_sha256=self.cfg_sha, mode=self.cfg["mode"])
        self.notice("supervisor-started", pid=os.getpid(), booking_start=self.cfg["booking"]["start_text"],
                    booking_end=self.cfg["booking"]["end_text"])
        # Started a little early, the driver would refuse ("booking has not started") and the booking would be spent:
        # wait for the window, but refuse a start more than 15 minutes ahead. Nothing on the host changes meanwhile.
        wait = self.cfg["booking"]["start_epoch"] + 2 - time.time()
        if wait > 900:
            self.log("refused-early", seconds_to_start=round(wait, 1))
            raise SystemExit("booking starts in %ds; start the supervisor closer to it" % wait)
        if wait > 0:
            self.log("wait-for-window", seconds=round(wait, 1))
            time.sleep(wait)
        rc = self.launch()
        status, restored = self.post_run(rc)
        closed = self.close_booking(status)
        self.st["final_status"] = status
        self.receipt()
        if not closed:
            print("BOOKING CLOSURE NOT VERIFIED: close %s by hand" % self.cfg["booking"]["id"], file=sys.stderr)
        if status == "SUCCESS" and closed:
            return 0
        return 4 if restored and closed else 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    sys.exit(Sup(os.path.abspath(a.config), a.run_id).main())


if __name__ == "__main__":
    main()
