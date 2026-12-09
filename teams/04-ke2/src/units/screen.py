"""Free-GPU screen: p1536 (A0) against Team 3's 262k list (A1), one seed, 30M tokens (TSAI ruling on #1098, 1 Dec).

One command does the whole screen, so it can run unattended in a Kaggle or Colab session:

1. builds both raw tables and counts the training text with each tokenizer;
2. sets A1's steps so that both arms train on the same text bytes (A0: 3,663 steps of 8 x 1,024 = 30.0M p1536
   tokens; A1: the same bytes in fewer units);
3. writes one runtime file per arm that evaluates heldout_v1 at 1/3, 2/3 and 3/3 of the steps (10M, 20M and 30M
   p1536-token equivalents);
4. trains both arms (in parallel on two GPUs, or one after the other on one), one process per arm;
5. applies the kill rule at the 20M point: if A1's bits per byte is more than --kill (0.004) above A0's, both runs
   stop and the screen is reported as a negative result;
6. runs bench_head.py on both tables, and writes screen.json and screen.md, with the sha256 of every input, config
   and (with --keep-checkpoints) each arm's final checkpoint.pt, so later scoring can reuse the arms without training.

The arms use run_units.py on teams/05-architecture/configs/arms/ke2_units/u49m_screen.yaml (fp32; smoke mode, the
only mode that runs without the lab's approvals). A1 holds no units out (the screen asks only whether 262k wins).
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

import yaml

UNITS = Path(__file__).resolve().parent
TEAMS = UNITS.parents[2]
TEAM5 = TEAMS / "05-architecture"
CONFIG = TEAM5 / "configs/arms/ke2_units/u49m_screen.yaml"
POINTS = 3
POSITIONS_PER_STEP = 8 * 1024  # u49m.yaml: batch 8 x context 1,024


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_head():
    try:
        cmd = ["git", "-C", str(TEAMS), "rev-parse", "HEAD"]
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance(a, toks, tables, counts, runtimes, out):
    """sha256 of everything an arm depends on, and of its checkpoint if one was written."""
    files = {
        "config": CONFIG,
        "config_base": CONFIG.parent / "u49m.yaml",
        "train_data": a.train_data,
        "heldout_data": a.heldout_data,
    }
    if a.heldout_sources:
        files["heldout_sources"] = a.heldout_sources
    record = {
        "git_head": git_head(),
        "shared": {k: {"file": Path(v).name, "sha256": sha256(v)} for k, v in files.items()},
    }
    for arm in ("A0", "A1"):
        arm_files = {"tokenizer": toks[arm], "byte_table": tables[arm], "counts": counts[arm], "runtime": runtimes[arm]}
        entry = {k: {"file": Path(v).name, "sha256": sha256(v)} for k, v in arm_files.items()}
        ckpt = out / arm / "checkpoint.pt"
        if ckpt.exists():
            entry["checkpoint"] = {"file": f"{arm}/checkpoint.pt", "sha256": sha256(ckpt), "bytes": ckpt.stat().st_size}
        record[arm] = entry
    return record


def run(cmd, log, env=None):
    with open(log, "w", encoding="utf8") as f:
        f.write("$ " + " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        subprocess.run([str(c) for c in cmd], check=True, stdout=f, stderr=subprocess.STDOUT, env=env)


def eval_rows(run_dir):
    path = Path(run_dir) / "metrics.jsonl"
    if not path.is_file():
        return [], []
    rows = []
    for line in path.read_text(encoding="utf8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break  # a line still being written
    evals = [r for r in rows if "val/bpb" in r and r.get("step", 0) > 0]
    return rows, evals


def runtime_file(arm, steps):
    spec = yaml.safe_load((TEAM5 / "configs/runtime.yaml").read_text(encoding="utf8"))
    spec["run"]["eval_every_steps"] = steps // POINTS
    path = TEAM5 / "configs" / f"ke2_screen_runtime_{arm}.yaml"
    path.write_text(
        "# Written by teams/04-ke2/src/units/screen.py: evaluation at 1/3, 2/3 and 3/3 of the steps.\n"
        + yaml.safe_dump(spec, sort_keys=False),
        encoding="utf8",
    )
    return path


def peak_gb(run_dir):
    """torch.cuda.max_memory_allocated of the arm's process (run_units.py --memory-out); None on CPU."""
    path = run_dir / "peak_memory.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf8")).get("max_allocated_gb")


def summary(rows, evals, steps, bytes_per_token, run_dir):
    train = [r for r in rows if "perf/step_ms" in r]
    late = train[len(train) // 10 :] or train
    ms = sum(r["perf/step_ms"] for r in late)
    return {
        "steps_planned": steps,
        "steps_done": max((r["step"] for r in train), default=0),
        "bpb": {f"{(k + 1) * 10}M": e["val/bpb"] for k, e in enumerate(evals[:POINTS])},
        "eval_steps": [e["step"] for e in evals[:POINTS]],
        "tokens_per_second_median": statistics.median(r["tokens_per_second"] for r in late) if late else None,
        "bytes_per_second": (sum(r["train/utf8_bytes"] for r in late) / (ms / 1000)) if late and ms else None,
        "gpu_peak_gb": peak_gb(run_dir),
        "train_bytes_per_token": bytes_per_token,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--p1536", type=Path, required=True, help="p1536 tokenizer.json")
    p.add_argument("--units", type=Path, required=True, help="262k stage-2 tokenizer.json (Team 3 #924)")
    p.add_argument("--train-data", type=Path, required=True)
    p.add_argument("--heldout-data", type=Path, required=True)
    p.add_argument("--heldout-sources", type=Path, help="heldout_v1_sources.jsonl, for per-slice bits per byte")
    p.add_argument("--eval-batch-tokens", type=int, required=True,
                   help="token budget for train_week2 held-out scoring (no default)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--a0-steps", type=int, default=3663, help="3,663 x 8,192 positions = 30.0M p1536 tokens")
    p.add_argument("--kill", type=float, default=0.004)
    p.add_argument("--gpus", default="0", help="comma list; two GPUs run the arms in parallel")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--bench-tokens", type=int, default=1024)
    p.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="write each arm's final checkpoint.pt (model, optimizer, data position) for later scoring",
    )
    p.add_argument("--trainer-arg", action="append", default=[], help="extra train_week2.py argument (testing)")
    a = p.parse_args(argv)
    if a.eval_batch_tokens < 1:
        p.error("--eval-batch-tokens must be at least 1; there is no default")
    if a.a0_steps % POINTS:
        raise SystemExit(f"--a0-steps must be a multiple of {POINTS}")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    started = time.time()

    # 1. tables and counts
    tables = {"A0": out / "p1536_P32.npz", "A1": out / "u262k_P32.npz"}
    toks = {"A0": a.p1536, "A1": a.units}
    counts = {"A0": out / "counts_p1536.json", "A1": out / "counts_262k.json"}
    for arm in ("A0", "A1"):
        run(
            [py, UNITS / "unitvocab.py", "--units", toks[arm], "--base", a.p1536, "--out", tables[arm]],
            out / f"table_{arm}.log",
        )
        run(
            [
                py,
                UNITS / "counts.py",
                "--tokenizer",
                toks[arm],
                "--table",
                tables[arm],
                "--base",
                a.p1536,
                "--train-data",
                a.train_data,
                "--out",
                counts[arm],
            ],
            out / f"counts_{arm}.log",
        )
    summ = {arm: json.loads(counts[arm].read_text(encoding="utf8"))["summary"] for arm in counts}
    src = {arm: next(iter(json.loads(counts[arm].read_text(encoding="utf8"))["sources"].values())) for arm in counts}

    # 2. steps: same text bytes for both arms
    ratio = summ["A1"]["tokens"] / summ["A0"]["tokens"]
    steps = {"A0": a.a0_steps, "A1": POINTS * max(1, round(a.a0_steps * ratio / POINTS))}
    passes = a.a0_steps * POSITIONS_PER_STEP / max(1, summ["A0"]["tokens"])
    if passes > 1:
        print(f"WARNING: A0 reads the training text {passes:.2f} times; a screen wants under one pass", flush=True)

    # 3-4. one process per arm
    procs, logs = {}, {}
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    commands, runtimes = {}, {}
    for k, arm in enumerate(("A0", "A1")):
        runtime = runtime_file(arm, steps[arm])
        runtimes[arm] = runtime
        cmd = [
            py,
            UNITS / "run_units.py",
            "--units-tokenizer",
            toks[arm],
            "--base-tokenizer",
            a.p1536,
            "--counts",
            counts[arm],
            "--method",
            "plain",
            "--memory-out",
            out / arm / "peak_memory.json",
            "--",
            "--config",
            CONFIG,
            "--runtime",
            runtime,
            "--tokenizer",
            toks[arm],
            "--byte-table",
            tables[arm],
            "--train-data",
            a.train_data,
            "--heldout-data",
            a.heldout_data,
            *(["--heldout-sources", a.heldout_sources] if a.heldout_sources else []),
            "--eval-batch-tokens",
            a.eval_batch_tokens,
            "--device",
            a.device,
            "--seed",
            a.seed,
            "--smoke",
            "--smoke-steps",
            steps[arm],
            *([] if a.keep_checkpoints else ["--no-checkpoint"]),
            "--out",
            out / arm,
            *a.trainer_arg,
        ]
        commands[arm] = " ".join(str(c) for c in cmd)
        env = dict(os.environ)
        if a.device == "cuda" and gpus:
            env["CUDA_VISIBLE_DEVICES"] = gpus[k % len(gpus)]
        logs[arm] = open(out / f"train_{arm}.log", "w", encoding="utf8")  # noqa: SIM115 (held open while the run lasts)
        logs[arm].write("$ " + commands[arm] + "\n")
        logs[arm].flush()

        def launch(cmd=cmd, env=env, arm=arm):
            return subprocess.Popen([str(c) for c in cmd], stdout=logs[arm], stderr=subprocess.STDOUT, env=env)

        procs[arm] = launch
    parallel = a.device == "cuda" and len(gpus) >= 2
    running = {}
    if parallel:
        running = {arm: procs[arm]() for arm in ("A0", "A1")}
    else:
        running["A0"] = procs["A0"]()
        running["A0"].wait()
        running["A1"] = procs["A1"]()

    # 5. kill rule at the 20M point
    killed, diff20 = False, None
    while any(pr.poll() is None for pr in running.values()):
        time.sleep(30)
        e0, e1 = eval_rows(out / "A0")[1], eval_rows(out / "A1")[1]
        if diff20 is None and len(e0) >= 2 and len(e1) >= 2:
            diff20 = e1[1]["val/bpb"] - e0[1]["val/bpb"]
            if diff20 > a.kill:
                killed = True
                for pr in running.values():
                    if pr.poll() is None:
                        pr.terminate()
    for arm, pr in running.items():
        pr.wait()
        logs[arm].close()
    if not killed:
        for arm, pr in running.items():
            if pr.returncode != 0:
                raise SystemExit(f"{arm} failed with exit code {pr.returncode}; see {out / f'train_{arm}.log'}")

    # 6. head cost and report
    bench = None
    if a.device == "cuda":
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[0] if gpus else "0")
        run(
            [
                py,
                UNITS / "bench_head.py",
                "--table",
                tables["A0"],
                "--table",
                tables["A1"],
                "--width",
                384,
                "--tokens",
                a.bench_tokens,
                "--out",
                out / "bench_head.json",
            ],
            out / "bench_head.log",
            env=env,
        )
        bench = json.loads((out / "bench_head.json").read_text(encoding="utf8"))
    result = {
        "question": "Does Team 3's 262k list (#924) beat p1536 at 49M on the same text bytes? (TSAI screen, #1098)",
        "kill_rule": f"stop if A1 bpb - A0 bpb > {a.kill} at the 20M point",
        "killed": killed,
        "a1_minus_a0_bpb_at_20M": diff20,
        "parallel": parallel,
        "train_text": {
            "file": a.train_data.name,
            **{k: src["A0"][k] for k in ("sha256", "bytes", "docs")},
            "p1536_tokens": summ["A0"]["tokens"],
            "u262k_tokens": summ["A1"]["tokens"],
            "p1536_tokens_per_262k_token": 1 / ratio,
            "passes": passes,
        },
        "arms": {},
        "commands": commands,
        "bench_head": bench,
        "wall_seconds": time.time() - started,
        "provenance": provenance(a, toks, tables, counts, runtimes, out),
    }
    for arm in ("A0", "A1"):
        rows, evals = eval_rows(out / arm)
        result["arms"][arm] = summary(
            rows, evals, steps[arm], src[arm]["bytes"] / max(1, src[arm]["tokens"]), out / arm
        )
    (out / "screen.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    (out / "screen.md").write_text(report(result), encoding="utf8")
    print(report(result))


def fmt(x, digits=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{digits}f}" if abs(x) < 1000 else f"{x:,.0f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def provenance_lines(pr):
    lines = [f"- repository commit: {pr['git_head'] or 'unknown'}"]
    for name, v in pr["shared"].items():
        lines.append(f"- {name}: {v['file']} {v['sha256'][:16]}")
    for arm in ("A0", "A1"):
        parts = [f"{k} {v['file']} {v['sha256'][:16]}" for k, v in pr[arm].items() if k != "checkpoint"]
        lines.append(f"- {arm}: " + "; ".join(parts))
        if "checkpoint" in pr[arm]:
            c = pr[arm]["checkpoint"]
            lines.append(f"- {arm} checkpoint: {c['file']} {c['sha256'][:16]} ({c['bytes'] / 1024**2:,.0f} MB)")
    return lines


def report(r):
    lines = [
        "# Unit-list screen: p1536 (A0) against 262k (A1)",
        "",
        f"Training text {r['train_text']['file']} (sha256 {r['train_text']['sha256'][:12]}…, "
        f"{r['train_text']['bytes']:,} bytes): p1536 needs {r['train_text']['p1536_tokens_per_262k_token']:.3f} "
        "times the 262k list's tokens. Both arms train on the same text bytes; A0 reads it "
        f"{r['train_text']['passes']:.2f} times.",
        "",
        "| Arm | Steps | bpb at 10M | bpb at 20M | bpb at 30M | tokens/s | bytes/s | peak GB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, s in r["arms"].items():
        b = s["bpb"]
        lines.append(
            f"| {arm} | {s['steps_done']:,} / {s['steps_planned']:,} | {fmt(b.get('10M'))} | "
            f"{fmt(b.get('20M'))} | {fmt(b.get('30M'))} | {fmt(s['tokens_per_second_median'], 0)} | "
            f"{fmt(s['bytes_per_second'], 0)} | {fmt(s['gpu_peak_gb'], 2)} |"
        )
    d = r["a1_minus_a0_bpb_at_20M"]
    lines += [
        "",
        f"A1 - A0 at 20M: {fmt(d)} bpb. Kill rule: {r['kill_rule']}. "
        + ("**Stopped: negative result.**" if r["killed"] else "Not triggered."),
    ]
    if r["bench_head"]:
        h0, h1 = r["bench_head"]
        lines += [
            "",
            "| KAS head | ids | ms (fwd + CE + bwd) | extra peak MB |",
            "|---|---:|---:|---:|",
            f"| p1536 | {h0['vocab']:,} | {h0['ms_median']:.1f} | {fmt(h0['peak_extra_mb'], 0)} |",
            f"| 262k | {h1['vocab']:,} | {h1['ms_median']:.1f} | {fmt(h1['peak_extra_mb'], 0)} |",
            "",
            f"Head at {h0['tokens']:,} positions on {h0['gpu']}: 262k/p1536 = "
            f"{h1['ms_median'] / h0['ms_median']:.2f}x time per position.",
        ]
    lines += (
        [
            "",
            f"Wall time {r['wall_seconds'] / 3600:.2f} h; arms {'in parallel' if r['parallel'] else 'in turn'}.",
            "",
            "Inputs and outputs (sha256, first 16 hex):",
            "",
        ]
        + provenance_lines(r["provenance"])
        + [
            "",
            "Commands:",
            "",
        ]
        + [f"- {arm}: `{c}`" for arm, c in r["commands"].items()]
        + [""]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
