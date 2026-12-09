"""Team 9's evaluation job for Team 10's rollout check (Lab 5 design 6).

Team 10's trainer (teams/10-post-training/rl-loop/rollout_check.py) exports the learner and the rollout copy every N RL
updates and waits for score files. This job writes them: for every step folder with a request.json it checks each weights
file against the sha256 in the request, scores it with minibench_lab.py --weights-safetensors (the command in
teams/10-post-training/results/lab5_rollout_check.md) and so writes <role>.score.json beside it. The trainer, or
`rollout_check.py judge`, then compares the two files.

    python teams/09-evaluation/harness_lab/rollout_scorer.py --check-dir <run>/checks \\
        [--check-dir <bf16 control run>/checks] --watch --profile quick --device cuda \\
        --tokenizer <tokenizer.json> --tokenizer-sha256 <sha256> --byte-table <raw table .npz> --cache <eval cache> \\
        --max-batch-tokens <tokens, at least the model's block_size>

    The final dictionary (#1510) is a plain byte table folder: --byte-table <folder> --duplicate-rows <tsv>
    --pos-dim <the model's ke_max_pos>; both flags go on to minibench_lab.py as given.

- One job scores every file with the same device, dtype and hardware, so a run and its bf16 control run belong to one
  job (repeat --check-dir). rollout_check.py refuses two score files that differ in any of them.
- Oldest step first, across all check folders: the trainer exports no more steps while max_pending of them still hold
  weights, and it removes a weights file once its score is used.
- Each file is scored by eval_watcher.py's run_scorer: its own process (own process group on Linux), --timeout, output
  in <check dir>/team9_scorer_logs/. Every score waits for the GPU slot lock that eval_watcher.py takes, so a rollout
  score and a checkpoint score never load two models on one eval GPU.
- Restartable. minibench_lab.py writes its score file atomically, and a file counts as done when its model_revision, rule and
  step match the request, so a restart skips it. A failed file is retried up to --max-attempts times per weights
  sha256; a redone step has new weights and starts again. One job per check folder (OS lock, released when the
  process dies, also on SIGKILL).
- Every file gets one row in <check dir>/team9_scorer.jsonl: status, seconds, slot wait and the queue left. Statuses:
  scored, refused (sha256 differs from the request), failed, gave_up, no_weights (removed before it was scored).
- Exit codes: 0 every file scored or skipped, 1 a file failed, was refused or was given up, 2 another job holds a
  folder, 75 stopped (SIGINT or SIGTERM).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_watcher as ew  # noqa: E402  stdlib only
import table_args  # noqa: E402  stdlib only

MINIBENCH = HERE / "minibench_lab.py"
LOG = "team9_scorer.jsonl"
LOGS = "team9_scorer_logs"
LOCK = "team9_scorer.lock"
ROLE_ORDER = {"learner": 0, "rollout": 1}
EXIT_OK, EXIT_FAILED, EXIT_BUSY, EXIT_STOPPED = 0, 1, 2, 75


@dataclass(frozen=True)
class Job:
    check_dir: Path
    order: int
    step: int
    role: str
    step_dir: Path
    model_config: Path
    weights: Path
    sha256: str
    out: Path

    def key(self):
        return str(self.check_dir), self.step, self.role, self.sha256


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scores(path: Path, sha256: str, step: int, rule: str) -> bool:
    """True when the score file exists and scores these weights at this step under this rule (a file without `rule` is lab)."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return doc.get("model_revision") == sha256 and doc.get("step") == step and doc.get("rule", "lab") == rule


def find_jobs(check_dirs: list[Path], rule: str) -> tuple[list[Job], list[Job]]:
    """(files to score, files whose weights are gone without a score), oldest step first across folders."""
    todo, gone = [], []
    for order, root in enumerate(check_dirs):
        for step_dir in sorted(p for p in root.glob("step_*") if p.is_dir()):
            try:
                request = json.loads((step_dir / "request.json").read_text(encoding="utf-8"))
                jobs = [Job(root, order, request["step"], role, step_dir, step_dir / request["model_config"],
                            step_dir / entry["file"], entry["sha256"], step_dir / request["scores"][role])
                        for role, entry in request["weights"].items()]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue   # not exported yet, being redone, or not a request rollout_check.py wrote
            for job in jobs:
                if not scores(job.out, job.sha256, job.step, rule):
                    (todo if job.weights.is_file() else gone).append(job)
    rank = lambda j: (j.step, j.order, ROLE_ORDER.get(j.role, 2), j.role)  # noqa: E731
    return sorted(todo, key=rank), sorted(gone, key=rank)


def minibench_argv(job: Job, a) -> list[str]:
    """Team 10's documented command for one exported file."""
    argv = [sys.executable, str(a.minibench), "--profile", a.profile, "--rule", a.rule, "--device", a.device,
            "--model-config", str(job.model_config), "--weights-safetensors", str(job.weights),
            "--weights-sha256", job.sha256, "--step", str(job.step), "--out", str(job.out),
            "--tokenizer", str(a.tokenizer), "--tokenizer-sha256", a.tokenizer_sha256, "--byte-table", str(a.byte_table),
            "--max-batch-tokens", str(a.max_batch_tokens), *table_args.table_argv(a)]
    for cache in a.cache:
        argv += ["--cache", str(cache)]
    if a.heldout_root:
        argv += ["--heldout-root", str(a.heldout_root)]
    return argv


class Scorer:
    def __init__(self, a, stop: threading.Event, run=ew.run_scorer):
        self.a, self.stop, self.run = a, stop, run
        self.dirs = [Path(d) for d in a.check_dir]
        self.slot = ew.FileLock(a.slot_lock)
        self.attempts = {}
        for root in self.dirs:
            log = root / LOG
            if not log.is_file():
                continue
            for line in log.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    k = (str(root), row["step"], row["role"], row["sha256"])
                    status = row["status"]
                except (ValueError, KeyError, TypeError):
                    continue   # half a line from a crash during a write
                if status in ("failed", "refused"):
                    self.attempts[k] = self.attempts.get(k, 0) + 1
                elif status in ("gave_up", "no_weights"):
                    self.attempts[k] = a.max_attempts + 1   # reported already

    def log(self, job: Job, status: str, queue: int, **fields) -> None:
        row = {"time": ew.now_utc(), "step": job.step, "role": job.role, "sha256": job.sha256, "status": status,
               "queue": queue, "profile": self.a.profile, "rule": self.a.rule, "device": self.a.device, **fields}
        path = job.check_dir / LOG
        torn = path.is_file() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
        with path.open("a", encoding="utf-8") as stream:   # after half a line, start a new one
            stream.write(("\n" if torn else "") + json.dumps(row, sort_keys=True) + "\n")
        extra = "".join(f" {k} {v}" for k, v in fields.items())
        print(f"{job.check_dir.name} step {job.step} {job.role}: {status}{extra}", flush=True)

    def take_slot(self) -> float:
        t0 = time.monotonic()
        while not self.slot.try_acquire():
            if self.stop.wait(1.0):
                raise ew.Stopped()
        return round(time.monotonic() - t0, 2)

    def score(self, job: Job) -> tuple[float, float]:
        """(seconds, slot wait). Raises when no score file for these weights came out."""
        logs = job.check_dir / LOGS
        logs.mkdir(exist_ok=True)
        waited = self.take_slot()
        try:
            t0 = time.monotonic()
            code = self.run(minibench_argv(job, self.a), logs / f"step_{job.step:06d}.{job.role}.log",
                            self.a.timeout, self.stop)
            seconds = round(time.monotonic() - t0, 2)
        finally:
            self.slot.release()
        if code != 0:
            raise RuntimeError(f"minibench_lab.py exit {code}" + (" (timeout)" if code == ew.TIMEOUT_CODE else ""))
        if not scores(job.out, job.sha256, job.step, self.a.rule):
            raise ValueError("the score file does not name these weights, this step and this rule")
        return seconds, waited

    def pass_once(self) -> bool:
        """Score every file waiting now. False when a file failed, was refused or was given up."""
        ok = True
        todo, gone = find_jobs(self.dirs, self.a.rule)
        for job in gone:
            if job.key() not in self.attempts:
                self.attempts[job.key()] = self.a.max_attempts + 1
                self.log(job, "no_weights", len(todo))
        for i, job in enumerate(todo):
            queue = len(todo) - i - 1
            tried = self.attempts.get(job.key(), 0)
            if tried >= self.a.max_attempts:
                ok = False
                if tried == self.a.max_attempts:
                    self.attempts[job.key()] = tried + 1
                    self.log(job, "gave_up", queue, attempts=tried)
                continue
            try:
                if file_sha256(job.weights) != job.sha256:
                    raise ValueError("weights sha256 differs from request.json")
            except FileNotFoundError:
                continue   # removed or redone while queued; the next pass reads the new request
            except ValueError as e:
                self.attempts[job.key()] = tried + 1
                self.log(job, "refused", queue, error=str(e))
                ok = False
                continue
            try:
                seconds, waited = self.score(job)
            except ew.Stopped:
                raise
            except Exception as e:  # noqa: BLE001  (one bad file must not stop the job)
                self.attempts[job.key()] = tried + 1
                self.log(job, "failed", queue, error=f"{type(e).__name__}: {e}"[:300])
                ok = False
                continue
            self.log(job, "scored", queue, seconds=seconds, slot_wait_s=waited)
        return ok


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check-dir", type=Path, action="append", required=True,
                   help="a run's train.rollout_check.dir, repeatable (a run and its bf16 control run)")
    p.add_argument("--watch", action="store_true", help="keep polling until stopped (default: one pass)")
    p.add_argument("--interval", type=float, default=30.0, help="seconds between polls with --watch")
    p.add_argument("--max-attempts", type=int, default=2, help="tries per weights file")
    p.add_argument("--timeout", type=float, default=1800.0, help="seconds per file before its scorer is stopped")
    p.add_argument("--slot-lock", type=Path, default=HERE / "out" / "watcher" / "gpu_slot.lock",
                   help="the GPU slot lock eval_watcher.py takes (default: its default)")
    p.add_argument("--minibench", type=Path, default=MINIBENCH, help=argparse.SUPPRESS)
    p.add_argument("--profile", choices=("quick", "full"), default="quick")
    p.add_argument("--rule", choices=("production", "lab"), default="production",
                   help="minibench_lab.py --rule (default production; a score file counts as done only under the same rule)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--tokenizer-sha256", required=True)
    p.add_argument("--byte-table", type=Path, required=True, help=table_args.BYTE_TABLE_HELP)
    table_args.add_table_args(p)
    p.add_argument("--cache", type=Path, action="append", required=True)
    p.add_argument("--heldout-root", type=Path)
    p.add_argument("--max-batch-tokens", type=int, required=True,
                   help="minibench_lab.py --max-batch-tokens (no default: a stage value; it must hold one block_size window)")
    return p


def main(argv: list[str] | None = None, run=ew.run_scorer, stop: threading.Event | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if a.max_attempts < 1 or a.interval <= 0 or a.timeout <= 0:
        ap.error("--max-attempts must be at least 1, --interval and --timeout above 0")
    for d in a.check_dir:
        if not d.is_dir():
            ap.error(f"{d} is not a folder")
    a.slot_lock = a.slot_lock.resolve()
    a.slot_lock.parent.mkdir(parents=True, exist_ok=True)
    if stop is None:
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
    locks = []
    try:
        for d in a.check_dir:
            lock = ew.FileLock(d / LOCK)
            if not lock.try_acquire():
                print(f"another scorer holds {d / LOCK}", file=sys.stderr)
                return EXIT_BUSY
            locks.append(lock)
        job = Scorer(a, stop, run)
        ok = job.pass_once()
        while a.watch and not stop.wait(a.interval):
            ok = job.pass_once() and ok
        if stop.is_set():
            return EXIT_STOPPED
        return EXIT_OK if ok else EXIT_FAILED
    except ew.Stopped:
        return EXIT_STOPPED
    finally:
        for lock in locks:
            lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
