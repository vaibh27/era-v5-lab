"""V4-PK-003: stale-lease recovery is one critical section, and a losing owner can delete or write nothing."""
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "second_pack_cleanup.sh"


def sh(body, *args, env=None, timeout=60):
    return subprocess.run(["bash", "-c", "set -euo pipefail\nlog() { :; }\nsource \"$1\"\n" + body, "probe", str(SCRIPT), *args],
                          capture_output=True, text=True, env=dict(os.environ, **(env or {})), timeout=timeout)


class TwoRecoverers(unittest.TestCase):
    def test_exactly_one_acquirer_after_a_stale_lease_with_the_reviewers_interleaving(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = root / "run"
            run.mkdir()
            (run / "LEASE").write_text(f"99999999 {os.uname().nodename} 1 stale-owner\n")
            body = '''
if [ "$WHO" = B ]; then
  mv() {
    if [ "$1" = "$RUN/LEASE" ]; then
      touch "$SYNC/B_checked_stale"
      for i in $(seq 1 1000); do [ -f "$SYNC/release_B" ] && break; sleep .01; done
      [ -f "$SYNC/release_B" ] || exit 9
    fi
    command mv "$@"
  }
fi
if acquire_run_lease "$RUN"; then printf '%s\\n' "$RUN_LEASE_TOKEN" > "$SYNC/$WHO.acquired"; else touch "$SYNC/$WHO.refused"; fi
for i in $(seq 1 1000); do [ -f "$SYNC/finish" ] && break; sleep .01; done
'''
            procs = []

            def start(who):
                p = subprocess.Popen(["bash", "-c", "set -uo pipefail\nlog() { :; }\nsource \"$1\"\n" + body, "probe", str(SCRIPT)],
                                     env=dict(os.environ, WHO=who, RUN=str(run), SYNC=str(root), RUN_LOCK_TRIES="2000"),
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                procs.append(p)

            def wait(name):
                end = time.monotonic() + 10
                while not (root / name).exists() and time.monotonic() < end:
                    time.sleep(0.01)
                self.assertTrue((root / name).exists(), name)
            try:
                start("B")
                wait("B_checked_stale")          # B has seen the stale lease and holds the run lock
                start("A")
                time.sleep(0.5)                  # A is waiting for the lock, it cannot have taken the lease
                self.assertFalse((root / "A.acquired").exists())
                (root / "release_B").touch()
                wait("B.acquired")
                wait("A.refused")                # A sees B's live lease and is refused
                self.assertFalse((root / "A.acquired").exists())
                lease = (run / "LEASE").read_text()
                self.assertEqual(lease.split()[3], (root / "B.acquired").read_text().strip())
            finally:
                (root / "finish").touch()
                for p in procs:
                    try:
                        p.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        p.kill()


class LosingOwner(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.d = Path(self.td.name) / "run"
        (self.d / "work").mkdir(parents=True)
        (self.d / "work/keep").write_text("recoverable-input")
        (self.d / "queue.all").write_text("queue")
        self.lease = f"{os.getpid()} {os.uname().nodename} 1 new-owner\n"
        (self.d / "LEASE").write_text(self.lease)

    def survives(self):
        self.assertEqual((self.d / "work/keep").read_text(), "recoverable-input")
        self.assertTrue((self.d / "queue.all").exists())
        self.assertEqual((self.d / "LEASE").read_text(), self.lease)
        self.assertFalse((self.d / "STATE").exists())

    def test_cleanup_run_with_an_old_token_deletes_nothing_for_success_and_failure(self):
        for rc in (0, 7):
            r = sh(f'RUN_LEASE_DIR="$2"; RUN_LEASE_TOKEN=old-owner\ncleanup_run {rc} "$2/work" "$2/queue.all" "$2"', str(self.d))
            self.assertNotEqual(r.returncode, 0, r.stderr)
            self.survives()

    def test_the_exit_trap_of_a_losing_owner_writes_no_state_and_keeps_the_lease(self):
        r = sh('RUN_LEASE_DIR="$2"; RUN_LEASE_TOKEN=old-owner\n_lease_exit_trap 9', str(self.d))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.survives()

    def test_a_caller_with_no_lease_cannot_clean_a_live_runs_folder(self):
        r = sh('cleanup_run 0 "$2/work" "$2/queue.all" "$2"', str(self.d))
        self.assertNotEqual(r.returncode, 0)
        self.survives()

    def test_the_owner_still_cleans_and_records_state(self):
        for rc, word in ((0, "done"), (5, "failed")):
            d = Path(self.td.name) / f"own{rc}"
            (d / "work").mkdir(parents=True)
            (d / "queue.all").write_text("q")
            r = sh(f'acquire_run_lease "$2"\ncleanup_run {rc} "$2/work" "$2/queue.all" "$2"', str(d))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((d / "STATE").read_text().split()[0], word)
            self.assertFalse((d / "LEASE").exists())
            self.assertEqual((d / "work").exists(), rc != 0)          # a failed run keeps its recovery inputs

    def test_the_wrapper_uses_the_owner_fenced_trap(self):
        text = (SCRIPT.parent / "run_second_pack.sh").read_text()
        self.assertIn('_lease_exit_trap "$rc"', text)
        self.assertNotIn('rm -f "$OUT_BASE/LEASE"', text)



OWNER_SHAPE = r'''
set -uo pipefail
log() { :; }
source "$1"
acquire_run_lease "$2" || exit 3
FINISHED=
on_exit() { local rc=$?; if [ -z "$FINISHED" ]; then _lease_exit_trap "$rc"; fi; }
trap on_exit EXIT
trap 'exit 143' TERM
touch "$2.up"
while :; do sleep 0.05; done
'''


class WrapperShape(unittest.TestCase):
    """The wrapper's own trap shape (acquire, then on_exit calling _lease_exit_trap), with a competing restart."""
    def test_term_of_the_owner_records_failed_and_a_competing_restart_cannot_touch_it_meanwhile(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "run"
            p = subprocess.Popen(["bash", "-c", OWNER_SHAPE, "w", str(SCRIPT), str(d)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                end = time.monotonic() + 10
                while not Path(str(d) + ".up").exists() and time.monotonic() < end:
                    time.sleep(0.02)
                lease = (d / "LEASE").read_text()
                r = sh('acquire_run_lease "$2"', str(d))                      # the competing restart is refused and changes nothing
                self.assertNotEqual(r.returncode, 0)
                self.assertEqual((d / "LEASE").read_text(), lease)
                self.assertFalse((d / "STATE").exists())
                p.terminate()
                p.communicate(timeout=10)
            finally:
                if p.poll() is None:
                    p.kill()
            self.assertEqual((d / "STATE").read_text().split()[0], "failed")
            self.assertFalse((d / "LEASE").exists())
            r = sh('acquire_run_lease "$2"', str(d))                          # now the restart may take it
            self.assertEqual(r.returncode, 0, r.stderr)



class LockRecovery(unittest.TestCase):
    def test_a_lock_with_no_pid_that_is_old_is_reaped(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "run"
            (d / ".runlock").mkdir(parents=True)                         # its creator died between mkdir and the pid write
            old = time.time() - 60
            os.utime(d / ".runlock", (old, old))
            r = sh('RUN_LOCK_TRIES=40\nacquire_run_lease "$2"', str(d))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse((d / ".runlock").exists())                  # acquired, then released by the exit trap of that short shell

    def test_a_young_pid_less_lock_is_a_holder_still_starting_and_is_waited_for(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "run"
            (d / ".runlock").mkdir(parents=True)
            r = sh('RUN_LOCK_TRIES=10\nacquire_run_lease "$2"', str(d))
            self.assertNotEqual(r.returncode, 0)
            self.assertTrue((d / ".runlock").exists())                   # not removed

    def test_many_waiters_on_one_dead_lock_and_one_stale_lease_give_exactly_one_owner(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "run"
            d.mkdir()
            (d / ".runlock").mkdir()
            (d / ".runlock" / "pid").write_text("99999998\n")           # a dead holder
            (d / "LEASE").write_text(f"99999999 {os.uname().nodename} 1 stale\n")
            body = 'RUN_LOCK_TRIES=2000\nif acquire_run_lease "$2"; then echo "$RUN_LEASE_TOKEN" > "$2/won.$$"; sleep 1.5; fi'
            procs = [subprocess.Popen(["bash", "-c", "set -uo pipefail\nlog() { :; }\nsource \"$1\"\n" + body, "p", str(SCRIPT), str(d)],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(8)]
            for p in procs:
                p.communicate(timeout=60)
            self.assertEqual(len(list(d.glob("won.*"))), 1, sorted(x.name for x in d.iterdir()))
            self.assertFalse((d / ".runlock").exists() or (d / ".runlock.reap").exists())


if __name__ == "__main__":
    unittest.main()


class CleanupRace(unittest.TestCase):
    def test_v5_pk007_a_tokenless_cleanup_cannot_delete_the_work_of_a_run_that_acquires_between_its_check_and_its_delete(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "run"
            (run / "work").mkdir(parents=True)
            (run / "work" / "old.txt").write_text("old run\n")
            body = f'''
RUN={run}
# the old caller took no lease token (the compatibility path); a second process acquires right after the ownership check passes
_orig=$(declare -f _may_mutate)
eval "${{_orig/_may_mutate/_may_mutate_orig}}"
_may_mutate() {{
  _may_mutate_orig "$@" || return 1
  ( acquire_run_lease "$RUN" && mkdir -p "$RUN/work" && echo new > "$RUN/work/new.txt" && touch "$RUN/B_done" ) >/dev/null 2>&1 &
  sleep 0.5
  return 0
}}
cleanup_run 0 "$RUN/work" "$RUN/queue.jsonl.all" "$RUN"
for i in $(seq 1 200); do [ -f "$RUN/B_done" ] && break; sleep 0.05; done
[ -f "$RUN/work/new.txt" ] && echo NEW_WORK_SURVIVED
[ ! -e "$RUN/work/old.txt" ] && echo OLD_WORK_GONE
'''
            r = sh(body)
            self.assertIn("NEW_WORK_SURVIVED", r.stdout, r.stdout + r.stderr)
            self.assertIn("OLD_WORK_GONE", r.stdout, r.stdout + r.stderr)
