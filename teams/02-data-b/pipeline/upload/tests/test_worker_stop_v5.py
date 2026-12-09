"""V5-LD-001: the wrapper stops and drains the worker it started before it releases the lease or writes a terminal state."""
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

UP = Path(__file__).resolve().parents[1]
SCRIPT = UP / "second_pack_cleanup.sh"
START = UP.parent / "start_workers.sh"
LAUNCH = UP.parent / "worker_launch.sh"


def sh(cwd, body, env=None, timeout=90):
    pre = "set -euo pipefail\nlog() { :; }\nsource \"$1\"\n"
    return subprocess.run(["bash", "-c", pre + body, "probe", str(SCRIPT)], cwd=cwd, capture_output=True, text=True, timeout=timeout,
                          env=dict(os.environ, START_WORKERS=str(START), WORK_ROOT="out/w", **(env or {})))


WORKER = '''
start_worker() {  # start_worker NAME [ignore-term]: a heartbeat process, its pid and start time recorded like start_workers.sh does
  local name=$1 term=${2:-}
  bash -c "${term:+trap '' TERM;} while :; do echo x >> $LOGD/$name.hb; sleep 0.1; done" &
  echo $! > "$LOGD/$name.pid"; ps -o lstart= -p "$!" | tr -s ' ' > "$LOGD/$name.pid.start"
}
beats() { wc -l < "$LOGD/$1.hb" | tr -d ' '; }
'''


class WorkerStop(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        (self.root / "out" / "w" / "logs").mkdir(parents=True)
        self.logd = self.root / "out" / "w" / "logs"

    def tearDown(self):
        subprocess.run(["pkill", "-f", str(self.logd)], capture_output=True)
        self._td.cleanup()

    def test_a_running_worker_is_stopped_and_stops_writing(self):
        r = sh(self.root, WORKER + f'LOGD={self.logd}\nstart_worker w1\nsleep 0.5\nstop_owned_workers "$LOGD" && echo STOPPED\nb=$(beats w1); sleep 0.6; [ "$b" = "$(beats w1)" ] && echo QUIET\n',
               env={"STOP_GRACE": "3"})
        self.assertIn("STOPPED", r.stdout, r.stdout + r.stderr)
        self.assertIn("QUIET", r.stdout, r.stdout + r.stderr)

    def test_a_worker_that_ignores_term_is_killed_after_the_grace_time(self):
        r = sh(self.root, WORKER + f'LOGD={self.logd}\nstart_worker w1 ignore\nsleep 0.5\nstop_owned_workers "$LOGD" && echo STOPPED\nb=$(beats w1); sleep 0.6; [ "$b" = "$(beats w1)" ] && echo QUIET\n',
               env={"STOP_GRACE": "1"})
        self.assertIn("STOPPED", r.stdout, r.stdout + r.stderr)
        self.assertIn("QUIET", r.stdout, r.stdout + r.stderr)

    def test_a_reused_pid_with_another_start_time_is_not_signalled(self):
        other = subprocess.Popen(["sleep", "60"])
        try:
            (self.logd / "w1.pid").write_text(f"{other.pid}\n")
            (self.logd / "w1.pid.start").write_text("Mon Jan 1 00:00:00 2001\n")
            r = sh(self.root, f'LOGD={self.logd}\nstop_owned_workers "$LOGD" || true\n', env={"STOP_GRACE": "1"})
            self.assertIsNone(other.poll(), "an unrelated process with the recorded pid was killed: " + r.stdout + r.stderr)
        finally:
            other.kill()
            other.wait()

    def test_the_exit_trap_stops_the_worker_before_the_lease_goes_and_before_the_terminal_state(self):
        body = WORKER + f'''LOGD={self.logd}
RUN=$PWD/out/run; mkdir -p "$RUN"
acquire_run_lease "$RUN" || exit 5
export WORKER_LOG_DIR=$LOGD
start_worker w1 ignore
sleep 0.5
_lease_exit_trap 143
b=$(beats w1); sleep 0.6
[ "$b" = "$(beats w1)" ] && echo QUIET
[ ! -f "$RUN/LEASE" ] && echo LEASE_GONE
cat "$RUN/STATE" 2>/dev/null | head -1 || true
'''
        r = sh(self.root, body, env={"STOP_GRACE": "1"})
        self.assertIn("QUIET", r.stdout, r.stdout + r.stderr)
        self.assertIn("LEASE_GONE", r.stdout, r.stdout + r.stderr)
        self.assertIn("failed", r.stdout, r.stdout + r.stderr)

    def test_a_worker_that_cannot_be_stopped_keeps_the_lease(self):
        body = WORKER + f'''LOGD={self.logd}
RUN=$PWD/out/run; mkdir -p "$RUN"
acquire_run_lease "$RUN" || exit 5
export WORKER_LOG_DIR=$LOGD
stop_owned_workers() {{ return 1; }}
_lease_exit_trap 143
[ -f "$RUN/LEASE" ] && echo LEASE_KEPT
[ -z "$(cat "$RUN/STATE" 2>/dev/null)" ] && echo NO_TERMINAL_STATE
'''
        r = sh(self.root, body)
        self.assertIn("LEASE_KEPT", r.stdout, r.stdout + r.stderr)
        self.assertIn("NO_TERMINAL_STATE", r.stdout, r.stdout + r.stderr)


GATED = '''
source "{launch}"
HB={hb}
'''


class LaunchBarrier(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.logd = self.root / "logs"
        self.logd.mkdir()
        self.hb = self.root / "hb.txt"

    def tearDown(self):
        subprocess.run(["pkill", "-f", str(self.hb)], capture_output=True)
        self._td.cleanup()

    def run_launch(self, pre=""):
        body = (GATED.format(launch=LAUNCH, hb=self.hb) + pre +
                f'launch_gated {self.logd} w1 {self.logd}/w1.log bash -c "while :; do echo x >> $HB; sleep 0.1; done" && echo LAUNCHED || echo REFUSED_$?\n'
                'sleep 0.8\n')
        return subprocess.run(["bash", "-c", "set -uo pipefail\n" + body], capture_output=True, text=True, timeout=60)

    def beats(self):
        return len(self.hb.read_text().splitlines()) if self.hb.exists() else 0

    def test_a_normal_launch_records_the_pid_and_the_start_identity_and_the_worker_runs(self):
        r = self.run_launch()
        self.assertIn("LAUNCHED", r.stdout, r.stdout + r.stderr)
        self.assertTrue((self.logd / "w1.pid").is_file() and (self.logd / "w1.pid.start").read_text().strip())
        self.assertGreater(self.beats(), 0)

    def test_a_failed_start_identity_write_stops_the_gated_worker_before_it_does_any_work(self):
        r = self.run_launch("ps() { return 1; }\n")                     # the start identity cannot be read
        self.assertIn("REFUSED_3", r.stdout, r.stdout + r.stderr)
        self.assertEqual(self.beats(), 0, "the worker ran although its identity was never recorded")
        self.assertFalse((self.logd / "w1.pid").exists() or (self.logd / "w1.pid.start").exists())

    def test_a_failed_pid_write_stops_the_gated_worker_before_it_does_any_work(self):
        (self.logd / "w1.pid.tmp").mkdir()                               # the pid file cannot be written
        r = self.run_launch()
        self.assertIn("REFUSED_3", r.stdout, r.stdout + r.stderr)
        self.assertEqual(self.beats(), 0)

    def test_a_missing_or_empty_start_identity_is_never_signalled_and_keeps_the_lease(self):
        other = subprocess.Popen(["sleep", "60"])
        try:
            (self.logd / "w1.pid").write_text(f"{other.pid}\n")             # a legacy pid file: no start identity
            work = self.root / "out" / "w" / "logs"
            work.mkdir(parents=True)
            body = (f'log() {{ :; }}\nsource "{SCRIPT}"\nstop_owned_workers "{self.logd}" && echo STOPPED || echo KEPT\n')
            r = subprocess.run(["bash", "-c", "set -uo pipefail\n" + body], cwd=self.root, capture_output=True, text=True,
                               env=dict(os.environ, START_WORKERS=str(START), WORK_ROOT="out/w", LOG_DIR=str(self.logd), STOP_GRACE="1"))
            self.assertIn("KEPT", r.stdout, r.stdout + r.stderr)
            self.assertIsNone(other.poll(), "a process with no recorded identity was signalled")
        finally:
            other.kill()
            other.wait()


if __name__ == "__main__":
    unittest.main()
