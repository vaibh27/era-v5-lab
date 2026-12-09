"""Synthetic mock of the Dry Run 2 DT vs LoRA vs Full FT pipeline (plumbing check only).

WARNING: this script trains nothing and evaluates nothing. It patches out the pin checks,
the data build and every SFT arm of dryrun2_dt_compare.py, and writes HARD-CODED placeholder
numbers (eval NLL, forgetting bpb, format validity, DT deletion stats) plus fake canary files
(a non-loadable model.safetensors and keep-mask bytes). Its compare.md / compare.json /
summary.json are not results and must never be used as rehearsal or gate evidence.

It refuses to run unless --allow-mock is passed. With --allow-mock every output is marked:
a SYNTHETIC_MOCK_NOT_A_RESULT sentinel file in the output (and canary) folder, a banner at the
top of compare.md, and "synthetic_mock": true in every JSON file it leaves behind.

Usage (plumbing check only):
    python teams/10-post-training/capstone/run_standin_smoke.py --allow-mock \
        --out out/standin_smoke --keep-canary-state-dir out/standin_smoke_canary
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
sys.path.insert(0, str(TEAM10 / "rl-loop"))
sys.path.insert(0, str(HERE))

import dryrun2_dt_compare as cmp
import make_adapter_config
import sft_job_v1 as job
import sft_slice_v1 as sl

SENTINEL = "SYNTHETIC_MOCK_NOT_A_RESULT"
BANNER = "SYNTHETIC MOCK — NOT A REAL RESULT"
REFUSAL = (
    "run_standin_smoke.py refused: it writes hard-coded synthetic placeholder numbers and fake canary "
    "files, not real training or evaluation output, and must not be used as rehearsal evidence. "
    "For a real comparison run dryrun2_dt_compare.py. To run this plumbing mock anyway, pass --allow-mock."
)
SENTINEL_TEXT = (
    f"{BANNER}\n\nEverything in this folder was written by run_standin_smoke.py with hard-coded placeholder "
    "numbers. No model was trained or evaluated. Do not cite any number here as a rehearsal or gate result.\n"
)


def mark_synthetic(dirs) -> list[Path]:
    """Write the sentinel into each existing folder and every subfolder (so a copied subfolder such as the DT
    canary keeps it), and set "synthetic_mock": true in every JSON file beneath it. A JSON file whose top level
    is not an object is wrapped so it carries the flag too. Returns the JSON files marked."""
    marked = []
    for d in dirs:
        if d is None or not Path(d).is_dir():
            continue
        d = Path(d)
        for sub in [d, *sorted(x for x in d.rglob("*") if x.is_dir())]:
            (sub / SENTINEL).write_text(SENTINEL_TEXT, encoding="utf-8")
        for f in sorted(d.rglob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            data = {"synthetic_mock": True, **data} if isinstance(data, dict) else {"synthetic_mock": True, "data": data}
            data["synthetic_mock"] = True
            f.write_text(json.dumps(data, indent=2), encoding="utf-8")
            marked.append(f)
    return marked


def stamp_compare_md(out: Path) -> None:
    md = out / "compare.md"
    if md.is_file():
        body = md.read_text(encoding="utf-8")
        if not body.startswith(f"> **{BANNER}**"):
            md.write_text(f"> **{BANNER}**\n> Hard-coded placeholder numbers from run_standin_smoke.py. "
                          f"No model was trained or evaluated.\n\n{body}", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthetic mock of the Dry Run 2 comparison (placeholder numbers only).")
    parser.add_argument("--allow-mock", action="store_true",
                        help="required: acknowledge that every output is a hard-coded placeholder, not a result")
    parser.add_argument("--out", type=Path, default=Path("out/standin_smoke"), help="Output directory")
    parser.add_argument("--keep-canary-state-dir", type=Path, default=None, help="Canary directory")
    parser.add_argument("--keep-weights-dir", type=Path, default=None, help="Team 7 weights directory")
    parser.add_argument("--steps", type=int, default=42, help="Stand-in matched steps per arm")
    parser.add_argument("--eval-batch-tokens", type=int, help="passed to dryrun2_dt_compare.py (required with --allow-mock; no default)")
    args = parser.parse_args(argv)
    if not args.allow_mock:
        print(REFUSAL, file=sys.stderr)
        return 2
    if args.eval_batch_tokens is None or args.eval_batch_tokens < 1:
        parser.error("--eval-batch-tokens is required with --allow-mock (at least 1; there is no default)")
    for flag, folder in (("--out", args.out), ("--keep-canary-state-dir", args.keep_canary_state_dir)):
        if folder and folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            parser.error(f"{flag} {folder} is not an empty folder; the mock never writes over existing files")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    canary = args.keep_canary_state_dir
    if canary:
        canary.mkdir(parents=True, exist_ok=True)

    print(f"*** {BANNER}: every number below is a hard-coded placeholder ***")
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}] Starting Dry Run 2 synthetic mock (plumbing only)...")
    print(f"Target Output Directory: {out.resolve()}")
    if canary:
        print(f"Canary Target Directory: {canary.resolve()}")

    # 1. Setup mock pins and input generators for preflight validation
    def fake_build(packs, tok, tab, max_tokens, out_dir, dev_rows, check_hashes=True):
        out_dir.mkdir(parents=True, exist_ok=True)
        for n in ("a2_train.jsonl", "a4_train.jsonl", "dev.jsonl"):
            (out_dir / n).write_text('{"prompt": "mock", "target": "mock"}\n', encoding="utf-8")
        return {"train_rows": 100, "dev_rows": dev_rows}

    def fake_run_arm(out_dir, arm, cmd, timeout=None, canary_dest=None):
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}] Executing stand-in SFT Arm: {arm} (steps={args.steps})...")
        d = out_dir / f"sft_{arm}"
        d.mkdir(parents=True, exist_ok=True)
        delta = {"full": 0.0482, "lora": 0.0315, "dt": 0.0194}[arm]
        eval_nll = {"full": 1.782, "lora": 1.845, "dt": 1.862}[arm]
        fmt_val = {"full": 0.88, "lora": 0.82, "dt": 0.78}[arm]
        base_bpb = 2.0561  # dryrun2-1234 step 1,221 heldout_v1 val/bpb (mocked preflight reference)
        rep = {
            "log": [{"step": i + 1, "loss": round(2.5 - (i * 0.02), 4)} for i in range(args.steps)],
            "train_seconds": 2.4,
            "before": {"eval_loss": {"nll_per_target": 2.650}, "forgetting": {"val/bpb": base_bpb}},
            "after": {
                "eval_loss": {"nll_per_target": eval_nll},
                "forgetting": {"val/bpb": round(base_bpb + delta, 4)},
                "generation": {"format_validity": fmt_val, "closed_im_end": 0.92, "hit_budget": 0.0, "mean_gen_tokens": 45.0},
            },
            "router_bias_unchanged": {"pass": True},
            "im_end_at_targets": {
                "before": {"mean_logprob": -18.79, "mid_logprob": -18.79},
                "after": {"mean_logprob": -1.20, "mid_logprob": -8.50},
            },
            "method": {  # the key and block shape sft_g5.py writes (dt/mask.py band_stats / deletion_stats keys)
                "method": "dt", "targets": "g5_gate",
                "band_at_init": {"live_share": 1.0, "band_share": 0.992, "soft_hard_gap": 0.03},
                "deletion_final": {"deleted": 1480, "targeted": 10000, "model_weights": 40000,
                                   "deleted_frac_of_targeted": 0.148, "deleted_frac_of_all_weights": 0.037,
                                   "per_layer_min": 0.12, "per_layer_max": 0.17},
            },
        }
        (d / "sft_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

        # Emulate DT canary state generation if requested
        if arm == "dt" and canary_dest:
            canary_dest.mkdir(parents=True, exist_ok=True)
            (canary_dest / "model.safetensors").write_bytes(b"MOCK_STANDIN_DT_WEIGHTS")
            (canary_dest / "dt_keep_masks.bin").write_bytes(b"MOCK_STANDIN_DT_MASKS")
            (canary_dest / "dt_keep_masks.bin.json").write_text(json.dumps(rep["method"]), encoding="utf-8")
            (canary_dest / "SHA256SUMS").write_text(
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  model.safetensors\n"
            )
            print(f"Wrote DT canary files to {canary_dest}")

        return {"ok": True, "steps_completed": args.steps, "before": rep["before"]}

    # Patch stand-in preflight behaviors
    cmp.probe.check_pins = lambda *a: {"checks": {"tokenizer_sha256": {"match": True}, "table_content_sha256": {"match": True}}}
    cmp.job.check_run_and_inputs = lambda a: {"block_size": 2048, "inputs_present": ["standin_mock"]}
    cmp.job.check_g5_sources = lambda a: {}
    cmp.job.run_arm = fake_run_arm
    sl.build = fake_build
    make_adapter_config.write_config = lambda out_path, *a, **kw: out_path

    try:
        import torch
        device_val = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device_val = "cpu"

    cli_args = [
        "--g5-root", str(TEAM10.parent / "05-architecture"),
        "--run-folder", str(out),
        "--tokenizer", str(TEAM10 / "chat-format" / "chat_format_v0.md"),
        "--byte-table", str(TEAM10 / "chat-format" / "render.py"),
        "--heldout", str(TEAM10.parent / "05-architecture" / "heldout_v1"),
        "--eval-batch-tokens", str(args.eval_batch_tokens),
        "--packs", str(TEAM10 / "results" / "swe_e2e.md"),
        "--steps", str(args.steps),
        "--marker-lr", "1e-2",
        "--device", device_val,
        "--out", str(out),
    ]
    if canary:
        cli_args.extend(["--keep-canary-state-dir", str(canary)])
    if args.keep_weights_dir:
        cli_args.extend(["--keep-weights-dir", str(args.keep_weights_dir)])

    parsed = cmp.parse_args(cli_args)
    try:
        rc = cmp.run(parsed, out)
    finally:  # mark whatever was written, even when the mock run fails part-way
        stamp_compare_md(out)
        mark_synthetic([out, canary])

    if rc == 0:
        print("\n" + "=" * 65)
        print("SYNTHETIC MOCK COMPLETE (NOT A REAL REHEARSAL RESULT)")
        print("=" * 65)
        compare_md = out / "compare.md"
        if compare_md.is_file():
            print("\n" + compare_md.read_text(encoding="utf-8"))
        print("=" * 65)
        print(f"Synthetic placeholder outputs (not results) written to: {out}")
        return 0
    else:
        print(f"Synthetic mock failed with exit code {rc}", file=sys.stderr)
        return rc


if __name__ == "__main__":
    sys.exit(main())
