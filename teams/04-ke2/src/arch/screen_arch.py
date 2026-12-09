"""Free-GPU screen for the design task 4 arms: the same tokenizer (p1536), one model change per arm, one seed.

    python teams/04-ke2/src/arch/screen_arch.py --p1536 tokenizer.json --train-data train_public.jsonl \\
        --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \\
        --heldout-sources teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl \\
        --arms base,drop0,drop10,ngram2,ngram3,ngram4,dwa,mtp_shared --steps 2442 \\
        --out /kaggle/working/arch_screen --gpus 0,1

1. builds the p1536 byte table once (units/unitvocab.py with units = base);
2. writes one runtime file per arm with heldout_v1 evaluation at 1/3, 2/3 and 3/3 of the steps;
3. trains each arm with Team 5's train_week2.py, fp32, smoke mode (the only mode that runs without the lab's
   approvals), one process per arm, as many at a time as there are GPUs, the base first;
4. kill rule (TSAI's rule on #1098): an arm whose bits per byte at the 2/3 point is more than --kill (0.004) above the
   base's is stopped and reported as negative; the base always runs to the end;
5. writes screen.json and screen.md: bits per byte per point, median tokens/s over the last 90% of steps, peak GPU
   memory (the trainer's gpu_peak_gb), steps completed, the sha256 of every input and config, and the git head.

--steps must be a multiple of 3. 2,442 steps of 8 x 1,024 positions = 20.0M tokens; the #1098 screen's A0 (mukund-23) reached 20M in about
1.9 h on one T4 (2,914 tokens/s), so the eight arms take about 15 GPU hours, about 8 h on two T4s, less when arms are
killed. --dry-run prints every command and writes the runtime files without training (for checking on a laptop).
With the default --no-checkpoint the trainer installs no SIGTERM handler, so a killed arm stops at once and its last
few metric rows (up to the trainer's run.flush_every_steps) may be missing; the kill point itself was already read.
The exit code is 1 when any arm that was not killed exited non-zero (a killed arm exits -15 or -9 by design).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from units.screen import eval_rows, fmt, git_head, run, sha256  # noqa: E402

TEAMS = SRC.parents[1]
TEAM5 = TEAMS / "05-architecture"
TRAINER = TEAM5 / "harness/train_week2.py"
ARM_DIR = TEAM5 / "configs/arms/ke2_arch"
UNITVOCAB = SRC / "units/unitvocab.py"
POINTS = 3
POSITIONS_PER_STEP = 8 * 1024  # u49m.yaml: batch 8 x context 1,024
ARMS = ["base", "drop0", "drop10", "ngram2", "ngram3", "ngram4", "dwa", "mtp_shared"]
RESULT_COMPLETE, RESULT_KILLED, RESULT_EARLY = "complete", "killed at the kill point", "stopped early"


def arm_summary(run_dir, steps):
    """What one arm's metrics.jsonl says so far: bpb per evaluation step, median tokens/s, peak memory, steps done."""
    rows, evals = eval_rows(run_dir)
    train = [r for r in rows if "tokens_per_second" in r and r.get("step", 0) > 0]
    last_step = max((int(r["step"]) for r in train), default=0)
    late = [r["tokens_per_second"] for r in train if r["step"] > 0.1 * last_step]
    peaks = [r["gpu_peak_gb"] for r in train if r.get("gpu_peak_gb") is not None]
    return {
        "bpb": {int(e["step"]): float(e["val/bpb"]) for e in evals},
        "tokens_per_second": statistics.median(late) if late else None,
        "peak_gb": max(peaks) if peaks else None,
        "last_step": last_step,
        "steps": steps,
    }


def kill_decision(base, arm, point, margin):
    """TSAI's rule on #1098 at one point: 'wait' until both have it, 'kill' if arm - base > margin, else 'continue'."""
    if point not in base["bpb"] or point not in arm["bpb"]:
        return "wait"
    return "kill" if arm["bpb"][point] - base["bpb"][point] > margin else "continue"


def exit_code(summaries):
    """0 when every arm that was not killed exited 0 (or has no exit code yet), else 1. Killed arms are ignored."""
    failed = [arm for arm, s in summaries.items()
              if not s.get("killed") and s.get("exit_code") not in (0, None)]
    return 1 if failed else 0


def result_label(s, points):
    if s.get("killed"):
        return RESULT_KILLED
    return RESULT_COMPLETE if s["last_step"] >= points[-1] else RESULT_EARLY


def report_table(rows, points, base):
    """One markdown row per arm; the comparison column is the arm's bpb minus the base's at the kill point."""
    kill_point = points[1] if len(points) > 1 else points[-1]
    head = ["Arm", *[f"bpb at step {p:,}" for p in points], f"vs {base} at {kill_point:,}", "tokens/s", "peak GB",
            "steps", "result"]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(points) + 4) + "---|"]
    base_bpb = rows.get(base, {}).get("bpb", {})
    for arm, s in rows.items():
        diff = "-"
        if arm != base and kill_point in s["bpb"] and kill_point in base_bpb:
            diff = f"{s['bpb'][kill_point] - base_bpb[kill_point]:+.4f}"
        cells = [arm, *[fmt(s["bpb"].get(p)) for p in points], diff, fmt(s["tokens_per_second"], 0),
                 fmt(s["peak_gb"], 2), f"{s['last_step']:,}", result_label(s, points)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def runtime_for(arm, steps, out_dir):
    """Team 5's runtime.yaml with evaluation every steps // 3; the trainer reads runtime files only from its folder."""
    spec = yaml.safe_load((TEAM5 / "configs/runtime.yaml").read_text(encoding="utf8"))
    spec["run"]["eval_every_steps"] = steps // POINTS
    path = TEAM5 / "configs" / f"ke2_arch_runtime_{arm}.yaml"
    path.write_text(
        f"# Written by teams/04-ke2/src/arch/screen_arch.py for the {arm} arm (output {out_dir.name}): evaluation at\n"
        "# 1/3, 2/3 and 3/3 of the steps. Not committed.\n" + yaml.safe_dump(spec, sort_keys=False),
        encoding="utf8",
    )
    return path


def trainer_command(py, arm, runtime, a, table, steps, out_dir):
    return [
        py,
        TRAINER,
        "--config",
        ARM_DIR / f"{arm}.yaml",
        "--runtime",
        runtime,
        "--tokenizer",
        a.p1536,
        "--tokenizer-release",
        "frozen-p1536",
        "--byte-table",
        table,
        "--train-data",
        a.train_data,
        "--heldout-data",
        a.heldout_data,
        *(["--heldout-sources", a.heldout_sources] if a.heldout_sources else []),
        "--device",
        a.device,
        "--seed",
        a.seed,
        "--smoke",
        "--smoke-steps",
        steps,
        "--eval-batch-tokens",
        str(a.eval_batch_tokens),
        *([] if a.keep_checkpoints else ["--no-checkpoint"]),
        "--out",
        out_dir / arm,
        *a.trainer_arg,
    ]


def parse_arms(text):
    arms = [x.strip() for x in text.split(",") if x.strip()]
    unknown = [x for x in arms if x not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; the arms are {', '.join(ARMS)}")
    if "base" in arms:
        arms.remove("base")
    return ["base", *arms]


def file_record(path):
    path = Path(path)
    return {"file": path.name, "sha256": sha256(path) if path.is_file() else None}


def provenance(a, arms, runtimes, table):
    files = {
        "config_base": ARM_DIR / "base.yaml",
        "config_screen": TEAM5 / "configs/arms/ke2_units/u49m_screen.yaml",
        "config_u49m": TEAM5 / "configs/arms/ke2_units/u49m.yaml",
        "tokenizer": a.p1536,
        "byte_table": table,
        "train_data": a.train_data,
        "heldout_data": a.heldout_data,
    }
    if a.heldout_sources:
        files["heldout_sources"] = a.heldout_sources
    record = {"git_head": git_head(), "shared": {k: file_record(v) for k, v in files.items()}, "arms": {}}
    for arm in arms:
        record["arms"][arm] = {"config": file_record(ARM_DIR / f"{arm}.yaml"), "runtime": file_record(runtimes[arm])}
    return record


def provenance_lines(pr):
    lines = [f"- repository commit: {pr['git_head'] or 'unknown'}"]
    for name, v in pr["shared"].items():
        lines.append(f"- {name}: {v['file']} {(v['sha256'] or 'missing')[:16]}")
    for arm, v in pr["arms"].items():
        lines.append(
            f"- {arm}: config {v['config']['file']} {(v['config']['sha256'] or 'missing')[:16]}; "
            f"runtime {v['runtime']['file']} {(v['runtime']['sha256'] or 'missing')[:16]}"
        )
    return lines


def report(r):
    s = r["settings"]
    lines = [
        "# Design task 4 arm screen: one model change per arm against the base, same tokenizer",
        "",
        f"SMOKE run of Team 5's train_week2.py on the ke2_arch arms (u49m screen model, fp32): {s['steps']:,} steps of "
        f"{POSITIONS_PER_STEP:,} positions = {s['steps'] * POSITIONS_PER_STEP / 1e6:.1f}M p1536 tokens per arm, seed "
        f"{s['seed']}, heldout_v1 at steps {', '.join(f'{p:,}' for p in s['points'])}. Kill rule (TSAI, #1098): an arm "
        f"more than {s['kill']} bits per byte above the base at step {s['kill_point']:,} is stopped and reported as "
        f"negative. GPUs {s['gpus']}; wall time {r['wall_seconds'] / 3600:.2f} h.",
        "",
        report_table(r["arms"], s["points"], "base"),
        "",
        "Inputs and configs (sha256, first 16 hex):",
        "",
        *provenance_lines(r["provenance"]),
        "",
        "Commands:",
        "",
        *[f"- {arm}: `{c}`" for arm, c in r["commands"].items()],
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--p1536", type=Path, required=True, help="p1536 tokenizer.json")
    p.add_argument("--train-data", type=Path, required=True)
    p.add_argument("--heldout-data", type=Path, required=True)
    p.add_argument("--heldout-sources", type=Path, help="heldout_v1_sources.jsonl, for per-slice bits per byte")
    p.add_argument("--arms", default=",".join(ARMS), help="comma list; base is always run, and first")
    p.add_argument("--steps", type=int, default=2442, help="2,442 x 8,192 positions = 20.0M tokens")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--eval-batch-tokens", type=int, required=True, help="Token budget of each held-out scoring batch, passed to train_week2.py (no default)")
    p.add_argument("--kill", type=float, default=0.004, help="bits per byte above the base at the 2/3 point")
    p.add_argument("--gpus", default="0", help="comma list; one arm per GPU at a time")
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--poll-seconds", type=float, default=60)
    p.add_argument("--keep-checkpoints", action="store_true", help="let the trainer write each arm's checkpoint.pt")
    p.add_argument("--trainer-arg", action="append", default=[], help="extra train_week2.py argument (testing)")
    p.add_argument("--dry-run", action="store_true", help="print the commands and write the runtime files only")
    a = p.parse_args(argv)
    if a.steps % POINTS or a.steps <= 0:
        raise SystemExit(f"--steps must be a positive multiple of {POINTS}")
    if a.eval_batch_tokens < 1:
        raise SystemExit("--eval-batch-tokens must be at least 1; there is no default")
    arms = parse_arms(a.arms)
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()] or ["0"]
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    started = time.time()
    points = [a.steps // POINTS * k for k in range(1, POINTS + 1)]
    kill_point = points[1]

    # 1. the p1536 table (units = base gives the plain table), 2. one runtime file per arm, and the commands
    table = out / "p1536_P32.npz"
    if not a.dry_run:
        run([py, UNITVOCAB, "--units", a.p1536, "--base", a.p1536, "--out", table], out / "table.log")
    runtimes = {arm: runtime_for(arm, a.steps, out) for arm in arms}
    commands = {arm: trainer_command(py, arm, runtimes[arm], a, table, a.steps, out) for arm in arms}
    for arm in arms:
        print(f"[{arm}] $ " + " ".join(str(c) for c in commands[arm]), flush=True)
    if a.dry_run:
        print(f"dry run: {len(arms)} commands; runtime files in {TEAM5 / 'configs'} (delete them, not committed)")
        return 0

    # 3-4. one process per arm, as many at a time as there are GPUs, base first; kill rule once the base has
    # the 2/3 point
    pending = list(arms)
    running, gpu_of, logs, exit_codes = {}, {}, {}, {}
    free = list(gpus)
    killed, notes = set(), {}
    while pending or running:
        while pending and free:
            arm, gpu = pending.pop(0), free.pop(0)
            env = dict(os.environ)
            if a.device == "cuda":
                env["CUDA_VISIBLE_DEVICES"] = gpu
            logs[arm] = open(out / f"{arm}.log", "w", encoding="utf8")  # noqa: SIM115 (open while the run lasts)
            logs[arm].write(f"$ CUDA_VISIBLE_DEVICES={gpu} " + " ".join(str(c) for c in commands[arm]) + "\n")
            logs[arm].flush()
            cmd = [str(c) for c in commands[arm]]
            running[arm] = subprocess.Popen(cmd, stdout=logs[arm], stderr=subprocess.STDOUT, env=env)
            gpu_of[arm] = gpu
            print(f"[{arm}] started on GPU {gpu} (pid {running[arm].pid})", flush=True)
        time.sleep(a.poll_seconds)
        base_now = arm_summary(out / "base", a.steps)
        for arm, proc in list(running.items()):
            if proc.poll() is None and arm != "base" and arm not in killed:
                arm_now = arm_summary(out / arm, a.steps)
                if kill_decision(base_now, arm_now, kill_point, a.kill) == "kill":
                    killed.add(arm)
                    notes[arm] = (
                        f"# killed by screen_arch.py at step {arm_now['last_step']:,}: {arm} bpb "
                        f"{arm_now['bpb'][kill_point]:.4f} at step {kill_point:,}, base {base_now['bpb'][kill_point]:.4f}; "
                        f"{arm_now['bpb'][kill_point] - base_now['bpb'][kill_point]:+.4f} > {a.kill}"
                    )
                    print(f"[{arm}] {notes[arm][2:]}", flush=True)
                    proc.terminate()
                    try:
                        proc.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            if proc.poll() is not None:
                exit_codes[arm] = proc.returncode
                if arm in notes:
                    logs[arm].write(notes[arm] + "\n")
                logs[arm].write(f"# exit code {proc.returncode}\n")
                logs[arm].close()
                free.append(gpu_of.pop(arm))
                del running[arm]
                state = "killed" if arm in killed else f"exit code {proc.returncode}"
                print(f"[{arm}] finished ({state}) after {(time.time() - started) / 60:.0f} min", flush=True)

    # 5. report
    summaries = {}
    for arm in arms:
        s = arm_summary(out / arm, a.steps)
        s["killed"] = arm in killed
        s["decision"] = "base" if arm == "base" else kill_decision(summaries["base"], s, kill_point, a.kill)
        s["exit_code"] = exit_codes.get(arm)
        s["result"] = result_label(s, points)
        summaries[arm] = s
    result = {
        "question": "Design task 4 (Lab 5): which single model change beats the 49M base on heldout_v1 bits per byte?",
        "settings": {
            "steps": a.steps,
            "tokens": a.steps * POSITIONS_PER_STEP,
            "points": points,
            "kill_point": kill_point,
            "kill": a.kill,
            "seed": a.seed,
            "gpus": ",".join(gpus),
            "device": a.device,
            "tokenizer_release": "frozen-p1536",
            "smoke": True,
        },
        "arms": summaries,
        "commands": {arm: " ".join(str(c) for c in commands[arm]) for arm in arms},
        "wall_seconds": time.time() - started,
        "provenance": provenance(a, arms, runtimes, table),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
    }
    (out / "screen.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    text = report(result)
    if not text.isascii():
        text = text.encode("ascii", "replace").decode("ascii")
    (out / "screen.md").write_text(text, encoding="utf8")
    print(text)
    failed = [arm for arm, s in summaries.items() if not s["killed"] and s["exit_code"] not in (0, None)]
    if failed:
        print(f"ERROR: {', '.join(failed)} did not exit cleanly; see the arm logs in {out}", flush=True)
    return exit_code(summaries)


if __name__ == "__main__":
    sys.exit(main())
