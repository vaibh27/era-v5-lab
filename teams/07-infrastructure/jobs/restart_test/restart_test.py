"""Restart test: a trainer killed with SIGKILL is restarted by the supervisor and gives the same losses.

In simple words:
- Run A trains Team 05's tiny MoE from step 0 to step 200 without a stop. It saves a checkpoint every 25 steps.
- Run B is the same command under ckpt/supervisor.py. Once run B is past step 140 (and has a COMPLETE
  checkpoint), we kill it with SIGKILL: no warning, no chance to save, like a lost node or the OOM killer.
  The supervisor sees a crash and starts the same command again; the trainer restores the newest COMPLETE
  checkpoint (latest.json, MANIFEST written) and trains on to step 200.
- For every step 1..200 the training losses (next-token and t+2) of run B must be bit-equal to run A, and
  the batch data ID (global batch position + sha256 of the batch tokens) must be the same. For the steps run
  B did twice (between the checkpoint and the kill), the value after the restart is compared.
- The supervisor log must show exactly one restart (exit -9, SIGKILL) and then a normal finish, and the
  restart must start at the step after the checkpoint it named.

As a TSAI job (queue rules v1, docs/queue_rules_v1.md): run from teams/07-infrastructure/ with --run-id. Everything
goes to ./out/<run_id>/:

    logs/job.log             everything the job prints, each line "<UTC time> r0 ..." (R3)
    logs/events.jsonl        checkpoint.* / restore.* / supervisor.* events (R3)
    logs/supervisor.jsonl    one line per run B attempt
    ckpt/a/, ckpt/b/         ckpt.py layout per arm: latest.json, commits.jsonl, <branch>/step_<N>-e<E>/ (R4)
    rows/a.jsonl, b.jsonl    one row per step: losses, loss bits, batch data ID, attempt
    detail.json              every row of both runs and the supervisor log
    result.json              the R8 result, written last

The job stops itself before its time limit (--max-time-min, minus 5 minutes): it stops the trainer, writes
result.json with status stopped_at_limit and exits 75 (R1). Exit 0 and one PASS line when every check holds;
1 at the first difference; 78 if a run crashed.

    python jobs/restart_test/restart_test.py --run-id g7-restart-test-20261104-01 --device cpu    # the CPU test
    python jobs/restart_test/restart_test.py --run-id g7-restart-test-20261104-01 --device cuda   # the GPU job
    python jobs/restart_test/restart_test.py --report results/restart_cpu.txt   # local: jobs/restart_test/out/
    python jobs/restart_test/restart_test.py --hang --kill-seed 1 --watchdog-s 20   # hang test (below)
    python jobs/restart_test/restart_test.py --hang-stop --kill-seed 1 --heartbeat-s 10   # SIGSTOP, outside heartbeat
    PYTHONPATH=<team 6> G6_MIXTURE_CONFIG=<yaml> python jobs/restart_test/restart_test.py --kill-seed 1 \
        --loader-factory dataio.mixture:contract_factory     # another team's loader, as in restore_test.py
    PYTHONPATH=<teams/04-ke2/handoff/kas_v2_restart> python jobs/restart_test/restart_test.py --optim muon \
        --steps 60 --save-every 10 --kill-at 35 --model-factory kas_v2_model:factory   # another team's model (make_model)

--hang (TSAI, 30 Nov): in place of the SIGKILL, run B's first attempt stops making progress at the drawn step (it
blocks forever in Python code, like a data wait). Team 05's step watchdog (week2/watchdog.py, the one
train_week2.py arms with --watchdog-s) sees no step for --watchdog-s seconds, dumps the stacks, writes the exit
note (cause hang_watchdog) and exits 75; the supervisor restarts the job and the same checks follow, plus: the
exit note names the hang step, and the train.watchdog event's idle_s (time with no step) is at least --watchdog-s.
Not tested by --hang: a stopped process (SIGSTOP) or native code holding the GIL, which freeze the watchdog thread
too (that needs the outside heartbeat: --hang-stop tests it); a hang during the startup restore, before the first arm(); and the final
ck.wait(), which runs after disarm().
"""
import argparse
import importlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[1]                                   # teams/07-infrastructure
sys.path[:0] = [str(TEAM), str(TEAM / "jobs" / "restore_test")]
# Team 05's model, config, loss and data stream exactly as the restore test uses them (imported, never copied)
import restore_test as rt  # noqa: E402
from ckpt.supervisor import Supervisor, last_complete  # noqa: E402
from common.heartbeat import beat  # noqa: E402

FIELDS = rt.FIELDS
EXIT_RETRY, EXIT_FATAL = 75, 78
RESULT_SCHEMA = "g7-job-result/1"                        # queue rules R8
RUN_ID_RE = re.compile(r"^g7-[a-z0-9]+(?:-[a-z0-9]+)*-\d{8}-\d{2}$")   # queue rules R5
MAX_OUT_BYTES = 50 * 1024 * 1024                         # JOB_REQUEST.md: 50 MB or less
PRUNE_TO_BYTES = 45 * 1024 * 1024                        # aim lower, so logs and result.json still fit
MARGIN_S = 300                                           # R1: stop 5 min before the limit (half of a shorter one)
RECEIPTS = ("latest.json", "commits.jsonl", "MANIFEST.json")


def utc(t: float = None) -> str:
    return datetime.fromtimestamp(time.time() if t is None else t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------ the trainer (one process, any attempt)
def trainer(a) -> int:
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    dev = torch.device("cuda", 0) if a.device == "cuda" else torch.device("cpu")
    cfg = rt.load_cfg(a.config, a.tiny, a.steps)
    seed = int(cfg["run.seed"])
    torch.manual_seed(seed)
    spec = make_model(a, cfg, dev, seed)                    # Team 05's tiny MoE, or --model-factory
    model, optims, losses, probe = spec.model, spec.optims, spec.losses, spec.probe
    optim = optims[0] if len(optims) == 1 else optims
    loader = rt.make_loader(cfg, seed, 0, 1, a.loader_factory)
    clip = float(cfg["run.grad_clip"])

    # R4: Checkpointer(run_id=<arm>, remote_root=./out/<run_id>/ckpt) writes ckpt/<arm>/...
    ck = rt.Checkpointer(a.arm, str(a.root / "scratch"), str(a.root / "ckpt"), config_path=str(a.tiny), seed=seed,
                         code_paths=rt.CODE_PATHS + (str(HERE / "restart_test.py"),) + tuple(spec.code_paths),
                         frozen_keys=tuple(spec.frozen_keys))
    info = ck.restore(model, optim, loader, probe)          # newest COMPLETE checkpoint, or None: step 0
    step = info["step"] if info else 0
    attempt = int(os.environ.get("V5_RESTART_COUNT", "0"))
    watchdog = None
    if a.watchdog_s:
        sys.path.insert(0, str(rt.HARNESS))
        from week2.watchdog import StepWatchdog      # Team 05's production step watchdog (imported, never copied)
        watchdog = StepWatchdog(a.watchdog_s)
    (a.root / "rows").mkdir(exist_ok=True)
    with open(a.root / "rows" / f"{a.arm}.jsonl", "a") as f:
        while step < a.steps:
            if watchdog is not None:
                watchdog.arm(step)
            # the fault: only the first attempt hangs (the command is the same for every attempt)
            if a.hang_at and attempt == 0 and step == a.hang_at:
                ck.wait()                            # a COMPLETE checkpoint exists, as before the SIGKILL
                if a.hang_stop:                      # every thread stops, the watchdog's too
                    print(f"hang: SIGSTOP after step {step}; only the outside heartbeat can end this", flush=True)
                    os.kill(os.getpid(), signal.SIGSTOP)
                print(f"hang: no progress after step {step}; only the watchdog can end this", flush=True)
                threading.Event().wait()
            batch_id = loader.next_batch_id()
            tokens = loader.next().to(dev)
            for o in optims:
                o.zero_grad(set_to_none=True)
            ntp, mtp = losses(model, tokens)
            (ntp + mtp).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            for o in optims:
                o.step()
            step += 1
            beat()                                   # outside heartbeat: a no-op unless the supervisor asks
            n, m = float(ntp.detach()), float(mtp.detach())
            f.write(json.dumps({"attempt": attempt, "step": step, "loss_ntp": n, "loss_mtp": m,
                                "loss_ntp_bits": rt.float_bits(n), "loss_mtp_bits": rt.float_bits(m),
                                "batch_id": batch_id}) + "\n")
            f.flush()
            if step % a.save_every == 0 or step == a.steps:
                if not ck.save(step, model, optim, loader, probe, reason="restart_test"):
                    return EXIT_FATAL
    if watchdog is not None:
        watchdog.disarm()
    beat(final=True)                                 # the final wait() is not a hang
    return 0 if ck.wait() else EXIT_FATAL


def make_model(a, cfg: dict, dev, seed: int):
    """What the trainer trains: Team 05's tiny MoE with its loss and probe (the default), or --model-factory
    module:function, another team's model behind the same stream, kill and checks. The factory gets
    (cfg, device, optim, muon_lr) and returns an object with model, optims (a tuple of torch optimizers),
    losses(model, tokens) -> (ntp, mtp), probe(model) -> float, code_paths and frozen_keys for the Checkpointer
    (Team 04's KAS v2 head: teams/04-ke2/handoff/kas_v2_restart/kas_v2_model.py)."""
    import torch
    if a.model_factory:
        mod, fn = a.model_factory.split(":")
        return getattr(importlib.import_module(mod), fn)(cfg, dev, a.optim, a.muon_lr)
    model = rt.TinyMoE(cfg).to(dev)
    optims = rt.make_optim(model, cfg, a.optim, a.muon_lr)     # adamw, or Muon (2D) + AdamW (1D) by shape
    probe_batch = rt.stream_for(cfg, seed + 1)[:int(cfg["tiny.batch"])].to(dev)

    def probe(m) -> float:
        m.eval()
        with torch.no_grad():
            ntp, _ = rt.losses(m, probe_batch)
        m.train()
        return ntp.item()

    return SimpleNamespace(model=model, optims=optims, losses=rt.losses, probe=probe, code_paths=(), frozen_keys=())


# ------------------------------------------------------------------ helpers
def trainer_cmd(a, arm: str) -> list:
    return [sys.executable, str(Path(__file__).resolve()), "--trainer", "--arm", arm, "--root", str(a.root),
            "--device", a.device, "--steps", str(a.steps), "--save-every", str(a.save_every),
            "--config", str(a.config), "--tiny", str(a.tiny), "--optim", a.optim, "--muon-lr", str(a.muon_lr)] \
        + (["--loader-factory", a.loader_factory] if a.loader_factory else []) \
        + (["--model-factory", a.model_factory] if a.model_factory else []) \
        + (["--watchdog-s", str(a.watchdog_s)] if a.hang else []) \
        + (["--hang-stop"] if a.hang_stop else []) \
        + (["--hang-at", str(a.kill_at)] if (a.hang or a.hang_stop) and arm == "b" else [])


def read_rows(path: Path) -> list:
    """Every complete row. A SIGKILL can land in the middle of a write, so a last line that does not parse is
    skipped: that step counts as not finished (the restarted trainer does it again)."""
    rows = []
    lines = [x for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except ValueError:
            if i != len(lines) - 1:
                raise                      # only the line being written at the kill may be cut
    return rows


def last_step(path: Path) -> int:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4096))
            lines = [x for x in f.read().decode().splitlines() if x.strip()]
        return json.loads(lines[-1])["step"] if lines else 0
    except (OSError, ValueError, IndexError):
        return 0


def check(a, run_a: list, run_b: list, sup_rows: list, kill: dict) -> tuple:
    """(first problem or None, number of steps 1..N that are bit-equal in every field)."""
    by_a = {r["step"]: r for r in run_a}
    final_b = {}
    for r in run_b:                    # later attempts overwrite: the value after the restart counts
        final_b[r["step"]] = r
    equal = sum(1 for s in range(1, a.steps + 1)
                if s in by_a and s in final_b and all(by_a[s][k] == final_b[s][k] for k in FIELDS))
    for step in range(1, a.steps + 1):
        if step not in by_a or step not in final_b:
            return {"step": step, "field": "missing", "a": step in by_a, "b": step in final_b}, equal
        for k in FIELDS:
            if by_a[step][k] != final_b[step][k]:
                return {"step": step, "field": k, "a": by_a[step][k], "b": final_b[step][k]}, equal
    restarts = [r for r in sup_rows if r["action"] == "restart"]
    want_rc = EXIT_RETRY if a.hang else -signal.SIGKILL
    want_cause = "heartbeat_stale" if a.hang_stop else restarts[0].get("cause") if restarts else None
    if (len(restarts) != 1 or restarts[0]["rc"] != want_rc or restarts[0].get("cause") != want_cause
            or sup_rows[-1].get("exit") != 0):
        return {"field": "supervisor log", "want": f"one restart after exit {want_rc}, then exit 0",
                "got": sup_rows}, equal
    from_step = restarts[0]["pointer_step"]
    second = [r["step"] for r in run_b if r["attempt"] == 1]
    # the trainer must have restored exactly the checkpoint latest.json pointed to (no silent fallback)
    if not (0 < from_step <= kill["step"] and from_step % a.save_every == 0 and second and second[0] == from_step + 1):
        return {"field": "restart step", "pointer_step": from_step, "killed_at": kill["step"],
                "first_step_after_restart": second[0] if second else None}, equal
    if a.hang:
        note = kill.get("exit_note") or {}
        if (note.get("code"), note.get("cause"), note.get("step")) != (EXIT_RETRY, "hang_watchdog", kill["step"]):
            return {"field": "exit note", "want": f"code 75, cause hang_watchdog, step {kill['step']}",
                    "got": note}, equal
        ev = kill.get("watchdog_event") or {}
        if ev.get("step") != kill["step"] or not ev.get("idle_s", 0) >= a.watchdog_s:
            return {"field": "watchdog event", "want": f"one train.watchdog at step {kill['step']}, idle_s >= "
                    f"{a.watchdog_s}", "got": ev}, equal
    return None, equal


class Tee:
    """Job mode (R3): everything this process and its children print also goes to logs/job.log, each line
    starting with the UTC time and the rank. Works at the file-descriptor level, so the trainers' output and
    torch's own warnings are caught too."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(path, "a", encoding="utf-8")
        sys.stdout.flush()
        sys.stderr.flush()
        self.saved = (os.dup(1), os.dup(2))
        r, w = os.pipe()
        os.dup2(w, 1)
        os.dup2(w, 2)
        os.close(w)
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
        self.thread = threading.Thread(target=self._pump, args=(r,), daemon=True)
        self.thread.start()

    def _pump(self, r):
        with os.fdopen(r, "rb") as src:
            for raw in src:
                text = raw.decode("utf-8", "replace").rstrip("\n")
                self.log.write(f"{utc()} r0 {text}\n")
                self.log.flush()
                os.write(self.saved[0], raw)

    def close(self):
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self.saved[0], 1)          # closes the pipe's write end: the pump sees the end and stops
        os.dup2(self.saved[1], 2)
        self.thread.join(timeout=10)
        self.log.close()


def merge_events(root: Path) -> None:
    """common/events.py writes one file per process; R3 wants one logs/events.jsonl, in time order."""
    src = root / "logs" / "events.d"
    lines = []
    for p in sorted(src.glob("*.jsonl")) if src.exists() else []:
        lines += [x for x in p.read_text().splitlines() if x.strip()]
    lines.sort(key=lambda x: json.loads(x).get("time", ""))
    (root / "logs" / "events.jsonl").write_text("".join(x + "\n" for x in lines))
    shutil.rmtree(src, ignore_errors=True)


def folder_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def prune_to_limit(root: Path, limit: int = PRUNE_TO_BYTES) -> list:
    """R4: keep the receipts (latest.json, commits.jsonl, MANIFEST.json, sums_rank<r>.json) and delete shard
    files over the limit, oldest step first, newest step last. Returns the step folders that lost shards.
    The size is measured once and counted down, so this stays fast with hundreds of step folders."""
    pruned, size = [], folder_bytes(root)
    steps = sorted((p for p in (root / "ckpt").glob("*/*/step_*") if p.is_dir()),
                   key=lambda p: int(re.match(r"step_(\d+)", p.name).group(1)))
    for d in steps:
        if size <= limit:
            break
        for f in d.rglob("*"):
            if f.is_file() and f.name not in RECEIPTS and not f.name.startswith("sums_rank"):
                size -= f.stat().st_size
                f.unlink()
        pruned.append(str(d.relative_to(root)))
    return pruned


# ------------------------------------------------------------------ the test
def run_test(a) -> int:
    import torch
    root = a.root
    if root.exists():
        shutil.rmtree(root)
    (root / "logs").mkdir(parents=True)
    tee = Tee(root / "logs" / "job.log") if a.run_id else None
    started = time.time()
    limit_s = a.max_time_min * 60
    margin_s = min(MARGIN_S, limit_s / 2)                # time left for the stop, the clean-up and result.json
    deadline = started + limit_s - margin_s
    os.environ.update(V5_EVENTS_DIR=str(root / "logs" / "events.d"), RUN_ID=a.run_id or root.name,
                      V5_RUNS_DIR=str(root / "logs" / "runs"))     # the watchdog's exit note lands here
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # R7: deterministic cuBLAS
    timed_out = threading.Event()
    sup = None
    running = {}

    def at_deadline():
        timed_out.set()
        print(f"time limit: {a.max_time_min} min minus {int(margin_s)} s reached, stopping", flush=True)
        if running.get("a") is not None and running["a"].poll() is None:
            running["a"].terminate()
        if sup is not None:
            sup._forward(signal.SIGTERM, None)           # no restart after this, the child gets SIGTERM
    timer = threading.Timer(max(0.0, deadline - time.time()), at_deadline)
    timer.daemon = True
    timer.start()

    status, code, diff, equal, numbers = "fail", EXIT_FATAL, None, 0, {}
    sup_rows, run_a, run_b, kill = [], [], [], {}
    try:
        print(f"restart_test: run {os.environ['RUN_ID']}, device {a.device}, steps {a.steps}, "
              f"save every {a.save_every}, {'hang' if a.hang else 'kill'} after step {a.kill_at}, optim {a.optim}, torch {torch.__version__}"
              + (f", model {a.model_factory}" if a.model_factory else ""), flush=True)
        t0 = time.time()
        running["a"] = subprocess.Popen(trainer_cmd(a, "a"))
        rc_a = running["a"].wait()
        t_a = time.time() - t0
        if timed_out.is_set():
            raise TimeoutError
        if rc_a != 0:
            raise RuntimeError(f"run A crashed (exit {rc_a})")

        run_url = str(root / "ckpt" / "b")
        rows_b = root / "rows" / "b.jsonl"

        def killer(proc, attempt):
            if attempt != 0 or a.hang or a.hang_stop:   # the trainer stops itself; watchdog / heartbeat end it
                return

            def watch():
                while proc.poll() is None:
                    s = last_step(rows_b)
                    ck = last_complete(run_url) if s >= a.kill_at else None
                    if ck and ck.get("step"):
                        proc.send_signal(signal.SIGKILL)
                        kill.update(step=s, last_complete_seen=ck["step"], time=time.time())
                        return
                    time.sleep(0.005)
            threading.Thread(target=watch, daemon=True).start()

        t1 = time.time()
        sup = Supervisor(trainer_cmd(a, "b"), run_url=run_url, log_path=str(root / "logs" / "supervisor.jsonl"),
                         max_restarts=3, backoff_s=0, on_start=killer,
                         heartbeat_s=a.heartbeat_s if a.hang_stop else 0,
                         heartbeat_file=str(root / "logs" / "heartbeat"))
        rc_b = sup.run()
        t_b = time.time() - t1
        sup_rows = read_rows(root / "logs" / "supervisor.jsonl")
        if timed_out.is_set():
            raise TimeoutError
        if rc_b != 0 or not (kill or a.hang or a.hang_stop):
            raise RuntimeError(f"run B exit {rc_b}, killed: {bool(kill)}")
        if a.hang:
            notes = sorted((root / "logs" / "runs").glob("*/exit-*.json"))
            kill["exit_note"] = json.loads(notes[0].read_text()) if notes else None
            wd = [json.loads(x) for f in sorted((root / "logs" / "events.d").glob("*.jsonl"))
                  for x in f.read_text().splitlines() if '"train.watchdog"' in x]
            kill["watchdog_event"] = wd[0] if len(wd) == 1 else {"count": len(wd)}

        run_a, run_b = read_rows(root / "rows" / "a.jsonl"), read_rows(rows_b)
        kill["step"] = max(r["step"] for r in run_b if r["attempt"] == 0)   # last step the killed child finished
        diff, equal = check(a, run_a, run_b, sup_rows, kill)
        restart = next(r for r in sup_rows if r["action"] == "restart")
        after = [r["step"] for r in run_b if r["attempt"] == 1]
        restored = after[0] - 1 if after else None      # what the trainer really loaded (its first step - 1)
        numbers = {"bit_equal_steps": equal, "compared_steps": a.steps, "killed_after_step": kill["step"],
                   "restarted_from_step": restored, "pointer_step": restart["pointer_step"],
                   "redone_steps": kill["step"] - restored if restored is not None else None,
                   "restarts": len([r for r in sup_rows if r["action"] == "restart"]),
                   **({"fault": "hang", "watchdog_s": a.watchdog_s, "watchdog_idle_s": kill["watchdog_event"].get("idle_s"),
                       "exit_note": kill.get("exit_note")} if a.hang else
                      {"fault": "sigstop", "heartbeat_s": a.heartbeat_s} if a.hang_stop else {"fault": "sigkill"}),
                   "run_a_s": round(t_a, 1), "run_b_s": round(t_b, 1), "torch": torch.__version__}
        status, code = ("pass", 0) if diff is None else ("fail", 1)
        where = (f"{a.device} {a.optim}" + (f" loader={a.loader_factory}" if a.loader_factory else "")
                 + (f" model={a.model_factory}" if a.model_factory else "")
                 + (f": hang after step {kill['step']}, watchdog exit 75 after {kill['watchdog_event'].get('idle_s')} s with no step"
                    if a.hang else f": SIGSTOP after step {kill['step']}, heartbeat SIGKILL after {a.heartbeat_s} s"
                    if a.hang_stop else f": SIGKILL after step {kill['step']}")
                 + f", restarted from COMPLETE checkpoint step "
                 f"{restored}, steps 1-{a.steps}")
        line = (f"PASS restart_test {where}: loss_ntp and loss_mtp bit-equal, data ids equal" if diff is None
                else f"FAIL restart_test {where}: {json.dumps(diff)[:600]}")
    except TimeoutError:
        status, code = "stopped_at_limit", EXIT_RETRY
        line = f"STOPPED restart_test: time limit ({a.max_time_min} min minus {int(margin_s)} s)"
    except Exception as e:  # noqa: BLE001 - a crash is a failed test with a clear line, not a traceback
        line = f"FAIL restart_test: {type(e).__name__}: {e}"
    finally:
        timer.cancel()
        if sup is None and running.get("a") is not None and running["a"].poll() is None:
            running["a"].kill()

    print(line, flush=True)
    numbers.setdefault("first_diff", diff)
    detail = {"pass": status == "pass", "first_diff": diff, "device": a.device, "nproc": 1, "steps": a.steps,
              "save_every": a.save_every, "kill_at": a.kill_at, "kill_seed": a.kill_seed, "optim": a.optim, "loader": a.loader_factory or "stream",
              "model": a.model_factory or "tiny_moe", **numbers, "fields": FIELDS,
              "supervisor": sup_rows, "run_a": run_a, "run_b": run_b}
    (root / "detail.json").write_text(json.dumps(detail, indent=1) + "\n")
    if a.report and status == "pass":
        write_report(a, detail, line)
    if tee:
        tee.close()
    merge_events(root)
    shutil.rmtree(root / "scratch", ignore_errors=True)    # node-local copies; the store copies stay (R4)
    numbers["pruned_step_folders"] = [] if a.keep_shards else prune_to_limit(root)
    ended = time.time()
    result = {"schema": RESULT_SCHEMA, "run_id": a.run_id or root.name, "status": status, "exit_code": code,
              "device_kind": "gpu" if a.device == "cuda" else "cpu", "device_count": 1 if a.device == "cuda" else 0,
              "max_time_min": a.max_time_min, "elapsed_s": round(ended - started, 1),
              "started_utc": utc(started), "ended_utc": utc(ended), "numbers": numbers}
    (root / "result.json").write_text(json.dumps(result, indent=1) + "\n")     # R8: written last
    return code


def proof_table(r: dict, before: int = 2, after: int = 3) -> str:
    """The resume proof, step by step around the kill: the batch data ID and the loss bits of run A and of run B
    (for steps run B did twice, both attempts)."""
    by_a = {x["step"]: x for x in r["run_a"]}
    lo, hi = max(1, r["restarted_from_step"] - before + 1), min(r["steps"], r["killed_after_step"] + after)
    out = ["  step  batch pos  batch sha256 (first 16)  run A loss_ntp bits  run B attempt: loss_ntp bits  equal"]
    for s in range(lo, hi + 1):
        bs = [x for x in r["run_b"] if x["step"] == s]
        final = bs[-1]
        ok = all(final[k] == by_a[s][k] for k in FIELDS)
        b = ", ".join(f"{x['attempt']}: {x['loss_ntp_bits']}" for x in bs)
        out.append(f"  {s:>4}  {by_a[s]['batch_id']['position']:>9}  {by_a[s]['batch_id']['sha256'][:16]}"
                   f"         {by_a[s]['loss_ntp_bits']}           {b:<30} {'yes' if ok else 'NO'}")
    return "\n".join(out)


def write_report(a, r: dict, line: str) -> None:
    import numpy
    import torch
    rel = os.path.relpath(Path(__file__).resolve(), TEAM)
    other = ""
    if getattr(a, "other_kills", None):
        other = "\nOther kill points (same command with --kill-at N):\n" + "\n".join(f"  {x}" for x in a.other_kills) + "\n"
    sup = "\n".join(f"  attempt {s['attempt']}: exit {s['rc']} ({s['meaning']}) -> {s['action']}"
                    + (f" (latest.json at step {s['pointer_step']})" if s["action"] == "restart" else f", supervisor exit {s['exit']}")
                    for s in r["supervisor"])
    drawn = (f" --kill-seed {a.kill_seed}" if a.kill_seed is not None else "") \
        + (f" --model-factory {a.model_factory}" if a.model_factory else "") \
        + (f" --hang --watchdog-s {a.watchdog_s:g}" if a.hang else "") \
        + (f" --hang-stop --heartbeat-s {a.heartbeat_s:g}" if a.hang_stop else "")
    when = f"step {a.kill_at}" + (f" (drawn with --kill-seed {a.kill_seed})" if a.kill_seed is not None else "")
    run_b = (f"Stops making progress after {when}, once a COMPLETE checkpoint exists;\n         the step watchdog "
             f"({a.watchdog_s} s) ends it with exit 75 (cause hang_watchdog)." if a.hang else
             f"Stops itself with SIGSTOP after {when}, once a COMPLETE checkpoint\n         exists; the supervisor's "
             f"outside heartbeat ({a.heartbeat_s} s) ends it with SIGKILL." if a.hang_stop else
             f"Killed with SIGKILL once past {when} and a COMPLETE\n         checkpoint exists.")
    what = f"model {a.model_factory}" if a.model_factory else "Team 05 tiny MoE"
    text = f"""Restart test on CPU, {what}, ckpt/supervisor.py, optimizer {a.optim}
Date: {time.strftime('%d %b %Y')}

Commands (from teams/07-infrastructure/; CUDA_VISIBLE_DEVICES="" hides any GPU so it runs on CPU only):

  CUDA_VISIBLE_DEVICES="" python {rel} --optim {a.optim}{drawn} --report {a.report}
      (output in jobs/restart_test/out/, git-ignored)
  CUDA_VISIBLE_DEVICES="" python {rel} --run-id g7-restart-test-20261104-01 --device cpu
      (the job form, queue rules v1: output in ./out/g7-restart-test-20261104-01/, checked with
       python queue/queue_rules.py check-out ./out --run-id g7-restart-test-20261104-01)

Environment:
  Python   {platform.python_version()}
  torch    {torch.__version__} (CPU only)
  numpy    {numpy.__version__}
  OS       {platform.platform()}
  Team 05 config: teams/05-architecture/configs/config_v0.yaml + teams/05-architecture/configs/small/tiny_moe.yaml
  seed {rt.load_cfg(a.config, a.tiny, a.steps)['run.seed']} (run.seed in config_v0.yaml)

What it does:
  Run A: steps 1-{a.steps}, no stop, checkpoint every {a.save_every} steps.
  Run B: the same command under ckpt/supervisor.py. {run_b}
         The supervisor restarts the same command; the trainer restores latest.json.
  Compared: loss_ntp and loss_mtp bits and the batch data ID for every step 1-{a.steps} (for steps run B did
            twice, the value after the restart).

Bit equality is between run A and run B on the same machine; the numbers are not expected to match other
OSes (the restore test results are from Ubuntu and Windows).

Result: {'PASS' if r['pass'] else 'FAIL'}

  {'hung after step  ' if a.hang or a.hang_stop else 'killed after step'}          {r['killed_after_step']}
{f"  watchdog exit note         {json.dumps({k: v for k, v in r['exit_note'].items() if k != 'time'})}, watchdog idle_s {r['watchdog_idle_s']}" + chr(10) if a.hang else ""}  restarted from step        {r['restarted_from_step']} (first step of the restarted trainer, minus 1)
  latest.json at the restart {r['pointer_step']} (the last COMPLETE checkpoint: MANIFEST.json written, latest.json moved)
  steps done twice           {r['redone_steps']} (step {r['restarted_from_step'] + 1} to {r['killed_after_step']})
  bit-equal steps            {r['bit_equal_steps']} of {r['compared_steps']}, fields {', '.join(FIELDS)}
  wall time                  run A {r['run_a_s']} s, run B {r['run_b_s']} s

Supervisor log (logs/supervisor.jsonl):
{sup}

Resume proof around the kill (rows/a.jsonl, rows/b.jsonl; all steps are in detail.json):
{proof_table(r)}

Last line:
  {line}
{other}"""
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default=None,
                    help="job run ID g7-<name>-<YYYYMMDD>-<NN> (queue rules R5): output goes to ./out/<run_id>/")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="cpu, or cuda (1 GPU)")
    ap.add_argument("--max-time-min", type=int, default=30,
                    help="the request's Max time; the job stops itself 5 min before it (R1, default 30)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=25, help="checkpoint every N steps")
    ap.add_argument("--kill-at", type=int, default=140, help="SIGKILL run B once it is past this step")
    ap.add_argument("--kill-seed", type=int, default=None,
                    help="draw the kill step at random (seeded, printed) between --save-every and --steps - 1")
    ap.add_argument("--optim", default="adamw", choices=["adamw", "muon"],
                    help="muon: Muon on every 2D weight, AdamW on the 1D rest (TSAI, 28 Nov)")
    ap.add_argument("--muon-lr", type=float, default=0.006, help="Muon rate (config_v1.yaml optim.muon_lr)")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="output folder without --run-id")
    ap.add_argument("--report", default=None, help="also write a plain-text result file here")
    ap.add_argument("--also-kill-at", default="", help="comma list: also run with these kill points and add "
                    "their result lines to --report (e.g. 31,99,164); not with --run-id")
    ap.add_argument("--config", type=Path, default=rt.CONFIGS / "config_v0.yaml")
    ap.add_argument("--tiny", type=Path, default=rt.CONFIGS / "small" / "tiny_moe.yaml")
    ap.add_argument("--loader-factory", default=None, metavar="MODULE:FUNCTION",
                    help="factory(rank, world) of a loader that passes loader_contract.py, in place of Team 05's "
                         "stream (see restore_test.py)")
    ap.add_argument("--model-factory", default=None, metavar="MODULE:FUNCTION",
                    help="factory(cfg, device, optim, muon_lr) of the model to train in place of Team 05's tiny MoE: "
                         "returns model, optims, losses(model, tokens) -> (ntp, mtp), probe(model), code_paths, "
                         "frozen_keys (see make_model); the stream, the kill and every check stay the same "
                         "(module on PYTHONPATH; Team 04's KAS v2 head: teams/04-ke2/handoff/kas_v2_restart/); "
                         "local runs only, not with --run-id (the 45 MB prune is per job, not per model)")
    ap.add_argument("--keep-shards", action="store_true",
                    help="local runs only: keep every checkpoint's shard files (skip the 45 MB prune, which with a "
                         "model whose checkpoint is larger than that deletes even the newest step), so the final "
                         "checkpoints of run A and run B can be loaded after the test; not with --run-id")
    ap.add_argument("--hang", action="store_true",
                    help="hang test: run B stops making progress at the --kill-at step (no SIGKILL); the step "
                         "watchdog must end it with exit 75 and the supervisor restart it")
    ap.add_argument("--watchdog-s", type=float, default=None,
                    help="with --hang: the step watchdog's limit (WATCHDOG_S, default 20), armed in both runs")
    ap.add_argument("--hang-stop", action="store_true",
                    help="like --hang, but run B stops itself with SIGSTOP (the in-process watchdog is stopped too); "
                         "the supervisor's outside heartbeat (--heartbeat-s) must end it and restart it")
    ap.add_argument("--heartbeat-s", type=float, default=10.0, help="with --hang-stop: the heartbeat limit (default 10)")
    ap.add_argument("--hang-at", type=int, default=0, help=argparse.SUPPRESS)   # trainer: the step to hang at
    ap.add_argument("--trainer", action="store_true", help=argparse.SUPPRESS)   # one attempt of the trainer
    ap.add_argument("--arm", default="a", help=argparse.SUPPRESS)
    ap.add_argument("--root", type=Path, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.trainer:
        return trainer(a)
    if a.hang and a.watchdog_s is None:
        a.watchdog_s = 20.0
    if a.hang and not a.watchdog_s > 0:
        ap.error("--hang needs --watchdog-s > 0")
    if a.hang and a.hang_stop:
        ap.error("choose one of --hang and --hang-stop")
    if a.hang_stop and (os.name != "posix" or not a.heartbeat_s > 0):
        ap.error("--hang-stop needs POSIX signals and --heartbeat-s > 0")
    if a.model_factory and a.model_factory.count(":") != 1:
        ap.error("--model-factory must be module:function")
    if (a.hang or a.hang_stop) and a.also_kill_at:
        ap.error("--also-kill-at is for the SIGKILL test")
    if a.kill_seed is not None:
        import random
        a.kill_at = random.Random(a.kill_seed).randint(a.save_every, a.steps - 1)
        print(f"kill step drawn with --kill-seed {a.kill_seed}: {a.kill_at}", flush=True)
    if not (0 < a.save_every <= a.kill_at < a.steps):
        ap.error("need 0 < --save-every <= --kill-at < --steps")
    if a.run_id is not None and not RUN_ID_RE.match(a.run_id):
        ap.error(f"--run-id {a.run_id!r} must look like g7-<short-name>-<YYYYMMDD>-<NN> (queue rules R5)")
    if a.run_id and a.also_kill_at:
        ap.error("--also-kill-at is for local runs: one job request runs one kill point")
    if a.run_id and a.keep_shards:
        ap.error("--keep-shards is for local runs: a job's output folder stays within its size limit (R4)")
    if a.run_id and a.model_factory:
        ap.error("--model-factory is for local runs until the checkpoint size limit is per model: a job's 45 MB "
                 "prune (R4) would delete a larger model's checkpoints")
    if a.max_time_min < 1:
        ap.error("--max-time-min must be at least 1")
    import torch
    # torch.__version__ is a TorchVersion: it compares as a version ("2.9.0" < "2.14.1"; "2.15.0a0+git" passes),
    # the same check as restore_test.py
    if torch.__version__ < rt.MIN_TORCH:
        ap.error(f"needs torch >= {rt.MIN_TORCH} (the restore test's pin), found {torch.__version__}")
    if a.device == "cuda" and not torch.cuda.is_available():
        ap.error("--device cuda but no GPU is visible")
    a.root = (Path("out") / a.run_id).resolve() if a.run_id else a.out.resolve()
    a.config, a.tiny = a.config.resolve(), a.tiny.resolve()
    a.other_kills = []
    for k in [int(x) for x in a.also_kill_at.split(",") if x.strip()]:
        b = argparse.Namespace(**vars(a))
        b.kill_at, b.report, b.root = k, None, a.root.parent / f"{a.root.name}_kill{k}"
        if not (0 < b.save_every <= k < b.steps):
            ap.error(f"--also-kill-at {k}: need --save-every <= N < --steps")
        rc, lines = run_captured(b)
        a.other_kills.append(lines[-1] if lines else f"--kill-at {k}: no result line (exit {rc})")
        if rc != 0:
            print(a.other_kills[-1], file=sys.stderr)
            return rc
    return run_test(a)


def run_captured(a) -> tuple:
    """run_test() for one extra kill point; returns (exit code, PASS/FAIL lines it printed)."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = run_test(a)
    return rc, [x for x in buf.getvalue().splitlines() if x.startswith(("PASS", "FAIL", "STOPPED"))]


if __name__ == "__main__":
    sys.exit(main())
