"""Free-GPU screen of design task 4 at 49M: a queue of arm:seed runs on one or two GPUs.

The screen of #1098 for this 49M model: 30M tokens per run (3,663 steps of 8 x 1,024),
heldout_v1 bits per byte at 10M, 20M and 30M (steps 1,221 / 2,442 / 3,663), and a run stops at 20M if it is more than
0.004 bpb behind base at the same seed. Here:

* the default queue is every arm at seed 1234, then every arm at seed 1235 (two seeds); a
  seed-1235 run of an arm killed at seed 1234 is skipped;
* base and the dropout arms keep their final checkpoints (for later use) and are exempt from the
  kill rule, so those checkpoints exist;
* one process per run (``run_arch.py`` patches module globals); each GPU in ``--gpus`` takes the next queued run;
* ``screen.json`` and ``screen.md`` are rewritten after every change, so an interrupted session (Kaggle stops at 12 h)
  loses nothing: start it again with the same ``--out`` and finished runs are skipped.

Two sessions (Kaggle and Colab) each run a slice (``--queue``); ``--merge DIR ...`` combines their screen.json files.

    python teams/04-ke2/src/arch49m/screen_arch.py --out /kaggle/working/arch49m --gpus 0,1 \
        --train-data train_public.jsonl --tokenizer teams/03-tokenizer/release/tokenizer.json [--queue base:1234,...]
    python teams/04-ke2/src/arch49m/screen_arch.py --timing-steps 30 --queue base:1234 ...   # measure s/step first
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arch49m.arms import ARMS  # noqa: E402

TEAMS = SRC.parents[1]
TEAM5 = TEAMS / "05-architecture"
RUN_ARCH = SRC / "arch49m" / "run_arch.py"
CONFIG = TEAM5 / "configs" / "arms" / "ke2_arch49m" / "base.yaml"
BYTE_TABLE = TEAMS / "04-ke2" / "results" / "tables" / "p1536-s0" / "raw_table_P32.npz"
HELDOUT = TEAM5 / "heldout_v1" / "data" / "heldout_v1.jsonl"
HELDOUT_SOURCES = TEAM5 / "heldout_v1" / "data" / "heldout_v1_sources.jsonl"

STEPS = 3663                    # 3,663 x 8 x 1,024 = 30.0M p1536 tokens (#1098)
POINTS = 3
EVAL = [1221, 2442, 3663]       # 10M, 20M, 30M
KILL = 0.004
SEEDS = (1234, 1235)
ORDER = ["base", "drop00", "drop10", "drop20", "ngram3", "layerattn", "mtp", "ngram2", "ngram4"]
KEEP = ("base", "drop00", "drop10", "drop20")
DONE = ("complete", "killed_20M", "claimed_elsewhere", "not_run_no_time")


def eval_steps(steps: int) -> list:
    return [steps // POINTS * (k + 1) for k in range(POINTS)]


def default_queue() -> list:
    return [(arm, seed) for seed in SEEDS for arm in ORDER]


def parse_queue(text: str) -> list:
    runs = []
    for item in text.split(","):
        arm, seed = item.strip().split(":")
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; arms: {sorted(ARMS)}")
        runs.append((arm, int(seed)))
    return runs


def kill_at_20m(arm_bpb: float, base_bpb: float, kill: float = KILL) -> bool:
    """More than `kill` bpb behind base (rounded to 1e-9, so exactly 0.004 behind is kept)."""
    return round(arm_bpb - base_bpb, 9) > kill


def next_runs(queue: list, status: dict) -> list:
    return [(arm, seed) for arm, seed in queue
            if status.get((arm, seed)) not in DONE
            and not (seed != SEEDS[0] and status.get((arm, SEEDS[0])) == "killed_20M")]


def arm_ready(arm: str) -> bool:
    """True when this checkout builds the arm (a later commit adds the n-gram, depth-attention and MTP arms). Checked in
    a fresh process, so code pulled since this driver started counts."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from arch49m.arms import ARMS; "
            "from arch49m.install import arch_model_class; arch_model_class(ARMS[sys.argv[2]])")
    return subprocess.run([sys.executable, "-c", code, str(SRC), arm], capture_output=True).returncode == 0


def pick_next(todo: list, ready) -> tuple | None:
    """The first queued run whose arm is built; runs of arms not built yet keep their place in the queue."""
    return next((run for run in todo if ready(run[0])), None)


def git_pull():
    subprocess.run(["git", "-C", str(TEAMS.parent), "pull", "--ff-only", "-q"], check=False)


ELSEWHERE = SRC / "arch49m" / "elsewhere.txt"


def claimed_elsewhere(path: Path = ELSEWHERE) -> set:
    """arm:seed runs another session has taken (one per line, # comments). Read after every git pull."""
    if not Path(path).is_file():
        return set()
    runs = set()
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            arm, seed = line.split(":")
            runs.add((arm, int(seed)))
    return runs


def drop_claimed(todo: list, claimed: set, explicit_queue: bool) -> list:
    """The default queue skips runs claimed elsewhere; an explicit --queue runs exactly what it lists."""
    return list(todo) if explicit_queue else [t for t in todo if t not in claimed]


def key(run) -> str:
    return f"{run[0]}:{run[1]}"


def read_jsonl(path: Path) -> list:
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    break       # a line still being written
    return rows


def evals(run_dir: Path) -> list:
    return [r for r in read_jsonl(Path(run_dir) / "metrics.jsonl") if "val/bpb" in r and r.get("step", 0) > 0]


def run_summary(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    rows = read_jsonl(run_dir / "metrics.jsonl")
    train = [r for r in rows if "perf/step_ms" in r and r["step"] > 20]
    optim = {r["step"]: r["optim_ms"] for r in read_jsonl(run_dir / "optim_time.jsonl")}
    ms = sum(r["perf/step_ms"] for r in train)
    timed = [r for r in train if r["step"] in optim]
    share = (sum(optim[r["step"]] for r in timed) / sum(r["perf/step_ms"] for r in timed)) if timed else None
    ev = evals(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").is_file() else {}
    groups = ("val/three_group_bpb", "val/groups/english_bpb", "val/groups/code_bpb", "val/groups/indic_mean_bpb")
    return {
        "steps_done": max((r["step"] for r in rows if "perf/step_ms" in r), default=0),
        "bpb": {f"{(k + 1) * 10}M": e["val/bpb"] for k, e in enumerate(ev[:POINTS])},
        "groups": {f"{(k + 1) * 10}M": {g: e[g] for g in groups if g in e} for k, e in enumerate(ev[:POINTS])},
        "eval_steps": [e["step"] for e in ev[:POINTS]],
        "s_per_step_median": statistics.median(r["perf/step_ms"] for r in train) / 1e3 if train else None,
        "tokens_per_second_median": statistics.median(r["tokens_per_second"] for r in train) if train else None,
        "bytes_per_second": sum(r.get("train/utf8_bytes", 0) for r in train) / (ms / 1e3) if ms else None,
        "gpu_peak_gb": max((r["gpu_peak_gb"] for r in rows if "gpu_peak_gb" in r), default=None),
        "optimizer_share": share,
        "final_model_sha256": summary.get("final_model_sha256"),
        "trainer_status": summary.get("status"),
    }


def progress_line(name: str, run_dir: Path, steps: int) -> str:
    """One line for the log: step, s/step, time left, latest held-out bpb."""
    s = run_summary(run_dir)
    step, sps = s["steps_done"], s["s_per_step_median"]
    eta = f"{(steps - step) * sps / 3600:.1f} h left" if sps else "rate not yet measured"
    bpb = " ".join(f"bpb@{k} {v:.4f}" for k, v in s["bpb"].items())
    sps_text = f"{sps:.2f}" if sps else "-"
    return f"progress {name} step {step}/{steps} s/step {sps_text} {eta} {bpb}".rstrip()


def merge_screens(dirs) -> dict:
    merged = {"runs": {}, "sessions": []}
    for d in dirs:
        s = json.loads((Path(d) / "screen.json").read_text())
        merged["runs"].update(s["runs"])
        merged["sessions"].append(str(d))
    return merged


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def runtime_file(out: Path, steps: int, timing: bool = False) -> Path:
    import yaml

    spec = yaml.safe_load((TEAM5 / "configs" / "runtime.yaml").read_text(encoding="utf8"))
    spec["run"]["eval_every_steps"] = steps if timing else max(1, steps // POINTS)
    # Team 5's load_runtime() takes the team folder from the runtime file's location (runtime_path.parents[1]), so the
    # generated file sits in teams/05-architecture/configs/, as #1098's screen.py does. Generated, never committed.
    path = TEAM5 / "configs" / f"ke2_arch_runtime_eval_{spec['run']['eval_every_steps']}.yaml"
    path.write_text("# Written by teams/04-ke2/src/arch49m/screen_arch.py: held-out evaluation every N steps.\n"
                    + yaml.safe_dump(spec, sort_keys=False), encoding="utf8")
    return path


def command(run, a, out: Path, runtime: Path, steps: int) -> list:
    arm, seed = run
    keep = arm in a.keep_checkpoints_for and not a.timing_steps
    return [sys.executable, RUN_ARCH, "--arm", arm, "--head", a.head, "--",
            "--config", CONFIG, "--runtime", runtime, "--tokenizer-release", "frozen-p1536",
            "--tokenizer", a.tokenizer, "--byte-table", a.byte_table,
            "--train-data", a.train_data, "--heldout-data", a.heldout_data,
            *(["--heldout-sources", a.heldout_sources] if str(a.heldout_sources) else []),
            "--eval-batch-tokens", str(a.eval_batch_tokens),
            "--device", a.device, "--seed", seed, "--smoke", "--smoke-steps", steps,
            *([] if keep else ["--no-checkpoint"]), *a.trainer_arg, "--out", out / f"{arm}-{seed}"]


class Screen:
    def __init__(self, a, out: Path, queue: list, steps: int):
        self.a, self.out, self.queue, self.steps = a, out, queue, steps
        self.path = out / "screen.json"
        old = json.loads(self.path.read_text()) if self.path.is_file() else {}
        self.runs = old.get("runs", {})
        for r in self.runs.values():            # an interrupted run starts again from step 0
            if r.get("status") not in DONE:
                r["status"] = "not_run"
        self.base_metrics = Path(a.base_metrics) if a.base_metrics else None

    def status(self) -> dict:
        return {tuple([k.split(":")[0], int(k.split(":")[1])]): r.get("status") for k, r in self.runs.items()}

    def base_20m(self, seed):
        if self.base_metrics is not None:
            ev = [r for r in read_jsonl(self.base_metrics) if "val/bpb" in r and r.get("step", 0) > 0]
        else:
            ev = evals(self.out / f"base-{seed}")
        return ev[1]["val/bpb"] if len(ev) >= 2 else None

    def save(self, extra=None):
        record = {"steps": self.steps, "eval_steps": eval_steps(self.steps), "kill": KILL, "head": self.a.head,
                  "inputs": self.inputs, "runs": self.runs, **(extra or {})}
        self.path.write_text(json.dumps(record, indent=2) + "\n")
        lines = ["| run | status | bpb 10M | bpb 20M | bpb 30M | s/step | tokens/s | peak GB | optimizer share |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for k, r in self.runs.items():
            s = r.get("summary", {})
            b = s.get("bpb", {})

            def f(x, d=4):
                return "" if x is None else f"{x:.{d}f}"

            lines.append(f"| {k} | {r.get('status')} | {f(b.get('10M'))} | {f(b.get('20M'))} | {f(b.get('30M'))} | "
                         f"{f(s.get('s_per_step_median'), 2)} | {f(s.get('tokens_per_second_median'), 0)} | "
                         f"{f(s.get('gpu_peak_gb'), 2)} | {f(s.get('optimizer_share'), 3)} |")
        (self.out / "screen.md").write_text("\n".join(lines) + "\n")

    def run(self):
        a = self.a
        runtime = runtime_file(self.out, self.steps, timing=bool(a.timing_steps))
        self.inputs = {name: {"file": str(p), "sha256": sha256(Path(p))} for name, p in (
            ("config", CONFIG), ("config_parent", CONFIG.parent.parent / "ke2_units" / "u49m_screen.yaml"),
            ("tokenizer", a.tokenizer), ("byte_table", a.byte_table), ("train_data", a.train_data),
            ("heldout_data", a.heldout_data), ("runtime", runtime))}
        self.inputs["src"] = {p.name: sha256(p) for p in sorted((SRC / "arch49m").glob("*.py"))}
        gpus = [g.strip() for g in a.gpus.split(",") if g.strip()] or [""]
        self.idle_since = time.time()
        self.last_progress = time.time()
        free, running = list(gpus), {}
        todo = next_runs(self.queue, self.status())
        self.save()
        while todo or running:
            if todo and free and a.git_pull:
                git_pull()
            todo = drop_claimed(todo, claimed_elsewhere(), explicit_queue=bool(a.queue))
            while todo and free:
                run = pick_next(todo, arm_ready)
                if run is None:
                    if not running and time.time() - self.idle_since > a.wait_for_arms_min * 60:
                        for t in todo:
                            self.runs[key(t)] = {"status": "not_run", "reason": "arm not built in time"}
                        todo = []
                    break
                todo.remove(run)
                gpu = free.pop(0)
                cmd = [str(c) for c in command(run, a, self.out, runtime, self.steps)]
                run_dir = self.out / f"{run[0]}-{run[1]}"
                if run_dir.exists():          # the trainer wants a fresh --out
                    run_dir.rename(self.out / f"{run_dir.name}.interrupted-{int(time.time())}")
                env = dict(os.environ)
                if a.queue:
                    env["ARCH_SCREEN_EXPLICIT"] = "1"   # run_arch.py: run it even if elsewhere.txt lists it
                if a.device == "cuda" and gpu:
                    env["CUDA_VISIBLE_DEVICES"] = gpu
                log = open(self.out / f"{run[0]}-{run[1]}.log", "w", encoding="utf8")  # noqa: SIM115
                log.write("$ " + " ".join(cmd) + "\n")
                log.flush()
                running[run] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), gpu, log,
                                time.time())
                self.runs[key(run)] = {"status": "running", "gpu": gpu, "command": " ".join(cmd)}
                self.save()
                print(f"started {key(run)} on GPU {gpu or 'default'}", flush=True)
            time.sleep(a.poll_s)
            if running and time.time() - self.last_progress >= a.progress_min * 60:
                self.last_progress = time.time()
                for run in running:
                    print(progress_line(key(run), self.out / f"{run[0]}-{run[1]}", self.steps), flush=True)
            for run, (proc, gpu, log, started) in list(running.items()):
                r = self.runs[key(run)]
                run_dir = self.out / f"{run[0]}-{run[1]}"
                if proc.poll() is None and run[0] not in a.keep_checkpoints_for and run[0] != "base":
                    ev, base = evals(run_dir), self.base_20m(run[1])
                    if len(ev) >= 2 and base is not None and kill_at_20m(ev[1]["val/bpb"], base):
                        proc.terminate()
                        proc.wait()
                        r["status"] = "killed_20M"
                        r["base_20M"] = base
                if proc.poll() is not None:
                    log.close()
                    if r["status"] != "killed_20M":
                        r["status"] = ("complete" if proc.returncode == 0 else
                                       "claimed_elsewhere" if proc.returncode == 3 else
                                       "not_run_no_time" if proc.returncode == 4 else "failed")
                    r["exit_code"] = proc.returncode
                    r["wall_s"] = round(time.time() - started)
                    free.append(gpu)
                    del running[run]
                    self.idle_since = time.time()
                    print(f"{key(run)}: {r['status']}", flush=True)
                if run_dir.exists():
                    r["summary"] = run_summary(run_dir)
                    if run_dir.joinpath("arch_arm.json").is_file():
                        r["arch_arm"] = json.loads(run_dir.joinpath("arch_arm.json").read_text())
            self.save()
            todo = [t for t in todo if self.status().get(t) not in DONE]
        if a.timing_steps:
            for k, r in self.runs.items():
                s = r.get("summary", {}).get("s_per_step_median")
                if s:
                    print(f"TIMING {k} ({a.head} head): {s:.2f} s/step -> {s * STEPS / 3600:.1f} h per 30M-token run",
                          flush=True)
        return 0 if all(r.get("status") in DONE for r in self.runs.values()) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-data", type=Path, required=False)
    p.add_argument("--tokenizer", type=Path, default=TEAMS / "03-tokenizer" / "release" / "tokenizer.json")
    p.add_argument("--byte-table", type=Path, default=BYTE_TABLE)
    p.add_argument("--heldout-data", type=Path, default=HELDOUT)
    p.add_argument("--heldout-sources", default=str(HELDOUT_SOURCES), help="'' to leave it out")
    p.add_argument("--eval-batch-tokens", type=int,
                   help="token budget for train_week2 held-out scoring (no default; required unless --merge)")
    p.add_argument("--queue", type=parse_queue, help="arm:seed,...; default: every arm at 1234, then at 1235")
    p.add_argument("--gpus", default="0", help="comma list; each GPU runs one process at a time")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--head", default="fold", choices=("fold", "gather"))
    p.add_argument("--keep-checkpoints-for", type=lambda s: [x for x in s.split(",") if x], default=list(KEEP),
                   help="arms that keep their final checkpoint and are exempt from the kill rule")
    p.add_argument("--base-metrics", help="base's metrics.jsonl from another session, for the kill rule")
    p.add_argument("--timing-steps", type=int, help="run only this many steps per run and print s/step")
    p.add_argument("--poll-s", type=float, default=30.0)
    p.add_argument("--progress-min", type=float, default=10.0, help="print a progress line per run this often")
    p.add_argument("--git-pull", action="store_true", help="git pull --ff-only before launching runs (new arms land)")
    p.add_argument("--wait-for-arms-min", type=float, default=240.0,
                   help="with no run going, give up on arms not built after this many minutes")
    p.add_argument("--trainer-arg", action="append", default=[], help="extra train_week2.py argument (testing)")
    p.add_argument("--merge", type=Path, nargs="+", help="combine these sessions' screen.json into --out")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        (a.out / "screen.json").write_text(json.dumps(merge_screens(a.merge), indent=2) + "\n")
        return 0
    if a.train_data is None:
        p.error("--train-data is required")
    if a.eval_batch_tokens is None or a.eval_batch_tokens < 1:  # --merge starts no trainer, so it needs no budget
        p.error("--eval-batch-tokens is required and must be at least 1; there is no default")
    queue = a.queue or default_queue()
    steps = a.timing_steps or STEPS
    if a.dry_run:
        runtime = TEAM5 / "configs" / "ke2_arch_runtime_eval_N.yaml"
        for run in next_runs(queue, {}):
            prefix = "ARCH_SCREEN_EXPLICIT=1 " if a.queue else ""
            print(prefix + " ".join(str(c) for c in command(run, a, a.out, runtime, steps))
                  .replace(str(RUN_ARCH), "run_arch.py"))
        return 0
    return Screen(a, a.out, queue, steps).run()


if __name__ == "__main__":
    sys.exit(main())
