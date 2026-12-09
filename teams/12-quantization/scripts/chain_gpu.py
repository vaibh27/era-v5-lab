#!/usr/bin/env python3
"""G12 production readiness: the full GGUF quantization chain on our checkpoint, on one GPU, as one command.

    python teams/12-quantization/scripts/chain_gpu.py --checkpoint ./inputs/dryrun2-1234/model.safetensors \\
        --tokenizer ./inputs/tokenizer.json --work ./work --out ./out --ctx <tokens> [--dry-run] \\
        --fold-texts ./inputs/texts --gap-python <python with llama-cpp-python> \\
        --mini-checkout <era-v5-lab main checkout> --mini-python <python> --mini-cache <hf hub cache> \\
        --qe-args --llama-bin <llama.cpp>/build/bin --drop-router-bias

The dry run 2 checkpoint has a router bias that Granite MoE Shared cannot hold (--drop-router-bias) and a head bias (head.unigram) that no
runtime holds: --fold-texts keeps it by folding it into lm_head.weight (export_hf.py --fold-head-bias, fitted on those texts). Without
--fold-texts add --drop-head-bias after --qe-args: the head bias is dropped and the export is 0.7 bits per byte from the native model.
Pin one GPU with CUDA_VISIBLE_DEVICES=0.

Stages (quantize_eval.py does the work; nothing is reimplemented):
  1. quantize_eval.py: export (test A1), bf16 GGUF, test A3, every format (default: the 7 of quantize_eval.py), score on the question
     set and generation tokens per second per format (llama-server, every layer on the GPU)
  2. with --gap-python: measure_gguf_gap.py: the native model against every GGUF on held-out ids of --fold-texts, bits per byte, top-1 and
     KL, against the native model and against the bf16 GGUF (the fold's fit uses other documents of the same files; --fold-tokens is the
     same value for the export and the measurement, so the two splits agree)
  3. with --mini-checkout: Team 9's minibench_gguf.py (minibench_v1) on each format it accepts (bf16, Q8_0, Q6_K, Q5_K_M, Q4_K_M)
then writes <out>/chain_summary.md next to quantize_eval.py's scores.json and runs.csv.
Quality of stage 1 comes from quantize_eval.py's question sets, not from eval_mini_v1.json (that file holds scores of other models, not
questions). Default (no --eval): the stand-in set, 100 MMLU + 100 GSM8K test items (public, no gated data).
W8A16 (vLLM) is not part of this script: it needs a CUDA GPU and its own run, and the summary lists it as "needs GPU run".

Hardware is reported by type only ("1 GPU, 15 GB"); the machine column of runs.csv and scores.json is rewritten the same way.
Without a GPU the script stops with exit code 3 ("needs GPU run"); --dry-run prints the commands and checks the inputs on any machine.
The numbers depend on the production model size and sequence length: --ctx (required, no default) and --eval are inputs, nothing
is fixed here (TSAI's rule: every stage value is passed in at run time).
"""
from __future__ import annotations

import argparse, csv, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FORMATS = ["bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]     # quantize_eval.py's DEFAULT_FORMATS
MINI_FORMATS = ("bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")                    # the formats minibench_gguf.py accepts
MINIBENCH = "teams/09-evaluation/harness_lab/minibench_gguf.py"
BYTE_TABLE = "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
NEEDS_GPU = 3


def gpu_type(run=subprocess.run, which=shutil.which, env=None) -> str | None:
    """'1 GPU, 15 GB' (count and memory only, no model name), or None when there is no NVIDIA GPU.
    CUDA_VISIBLE_DEVICES is honoured (nvidia-smi ignores it): only the devices the run can use are counted."""
    if not which("nvidia-smi"):
        return None
    out = run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    mem = [int(x) for x in out.split() if x.isdigit()]
    vis = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES")
    if vis is not None:
        ids = [int(i) for i in vis.split(",") if i.strip().isdigit()]
        mem = [mem[i] for i in ids if i < len(mem)]
    return f"{len(mem)} GPU, {round(max(mem) / 1024)} GB" if mem else None


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def commands(a: argparse.Namespace) -> list[list[str]]:
    """Stage 1: quantize_eval.py. The later stages need its GGUF files, so they are built after it ran (gap_command, mini_commands)."""
    out = Path(a.out)
    qe = [sys.executable, str(HERE / "quantize_eval.py"), "--checkpoint", a.checkpoint, "--tokenizer", a.tokenizer,
          "--formats", ",".join(a.formats), "--work", a.work, "--runs-csv", str(out / "runs.csv"),
          "--scores-out", str(out / "scores.json"), "--ngl", "99", "--ctx", str(a.ctx)]
    if a.eval:
        qe += ["--eval", a.eval]
    if a.tokenizer_sha256:
        qe += ["--tokenizer-sha256", a.tokenizer_sha256]
    if getattr(a, "fold_texts", None):
        qe += ["--fold-head-bias", "--fold-texts", a.fold_texts, "--fold-tokens", str(a.fold_tokens), "--fold-device", getattr(a, "fold_device", "cpu")]
    return [qe + list(a.qe_args)]


def find_ggufs(work, formats) -> dict:
    """quantize_eval.py's files in --work: exactly one <name>-bf16.gguf, then <name>-<format>.gguf."""
    work = Path(work)
    bf16 = sorted(work.glob("*-bf16.gguf"))
    if len(bf16) != 1:
        raise SystemExit(f"expected one *-bf16.gguf in {work}, found {len(bf16)}")
    stem = bf16[0].name[: -len("-bf16.gguf")]
    found = {f: (bf16[0] if f == "bf16" else work / f"{stem}-{f}.gguf") for f in formats}
    missing = [f for f, p in found.items() if not p.exists()]
    if missing:
        raise SystemExit(f"no GGUF file for {', '.join(missing)} in {work} (was quantize_eval.py run with --cleanup?)")
    return found


def gap_command(a: argparse.Namespace, ggufs: dict) -> list[str]:
    """Stage 2: the native model against every GGUF, on the ids the fold's fit did not use (the first GGUF named is the baseline)."""
    cmd = [a.gap_python, str(HERE / "measure_gguf_gap.py"), "--checkpoint", a.checkpoint, "--tokenizer", a.tokenizer,
           "--texts", a.fold_texts, "--tokens", str(a.fold_tokens), "--device", a.gap_device, "--out", str(Path(a.out) / "gap.json")]
    for f in a.formats:
        cmd += ["--gguf", f"{f}={ggufs[f]}"]
    return cmd


def mini_commands(a: argparse.Namespace, ggufs: dict) -> list[list[str]]:
    """Stage 3: Team 9's minibench_gguf.py on every format it accepts, with the arguments Team 9's own D2 run used."""
    root = Path(a.mini_checkout)
    cfg = a.mini_config or str(Path(a.checkpoint).parent / "manifest.json")
    tok_sha = a.tokenizer_sha256 or file_sha256(a.tokenizer)
    cmds = []
    for f in a.formats:
        if f not in MINI_FORMATS:
            continue
        cmds.append([a.mini_python, str(root / MINIBENCH), "--gguf", str(ggufs[f]), "--gguf-sha256", file_sha256(ggufs[f]), "--format", f,
                     "--out", str(Path(a.out) / "mini" / f / "minibench.continuous.json"), "--n-gpu-layers", str(a.mini_ngl),
                     "--profile", a.mini_profile, "--model-config", cfg, "--tokenizer", a.tokenizer, "--tokenizer-sha256", tok_sha,
                     "--byte-table", str(root / BYTE_TABLE), *[x for c in a.mini_cache for x in ("--cache", c)]])
    return cmds


def sanitize(out: Path, hardware: str) -> None:
    """Replace the machine column / field (written by quantize_eval.py) with the hardware type."""
    rows_path, scores_path = out / "runs.csv", out / "scores.json"
    if rows_path.exists():
        rows = list(csv.DictReader(open(rows_path, newline="", encoding="utf-8")))
        for r in rows:
            r["machine"] = hardware
        with open(rows_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["machine"])
            w.writeheader(); w.writerows(rows)
    if scores_path.exists():
        s = json.load(open(scores_path, encoding="utf-8"))
        s["machine"] = hardware
        s["checkpoint"] = Path(s.get("checkpoint") or "").name       # no local paths in what is published
        for f in s.get("formats", []):
            f["machine"] = hardware
            f["file"] = Path(f.get("file") or "").name
        json.dump(s, open(scores_path, "w", encoding="utf-8"), indent=1)


def summarize(out: Path, hardware: str, formats: list) -> str:
    s = json.load(open(out / "scores.json", encoding="utf-8"))
    lines = [f"# Quantization chain, one GPU ({hardware})", "",
             f"Checkpoint tokenizer sha256 `{s.get('tokenizer_sha256')}`; eval `{s.get('eval_set')}`, {s.get('n_items')} items; context {s.get('context')}.", "",
             "| Format | File | Size (GB) | Score | Generation tokens/s | GGUF sha256 |", "|---|---|---|---|---|---|"]
    by = {f["format"]: f for f in s.get("formats", [])}
    for fmt in formats:
        f = by.get(fmt)
        if not f:
            lines.append(f"| {fmt} | not produced | | | | |"); continue
        lines.append(f"| {fmt} | {f.get('file')} | {f.get('size_gb')} | {f.get('score')} | {f.get('gen_tok_s')} | `{f.get('sha256')}` |")
    gap_path = out / "gap.json"
    if gap_path.exists():
        g = json.load(open(gap_path, encoding="utf-8")); p = g["pooled"]
        lines += ["", f"Native model against each GGUF, held-out ids ({p['tokens']:,} tokens, {p['bytes']:,} bytes); native {p['native_bpb']} bits per byte.", "",
                  f"| Format | bits per byte | Gap to native | Gap to {g['baseline']} GGUF | Top-1 vs native | Mean KL (nats) |", "|---|---|---|---|---|---|"]
        for fmt in formats:
            if fmt in p:
                q = p[fmt]
                lines.append(f"| {fmt} | {q['bpb']} | {q['gap_to_native']:+.4f} | {q['gap_to_baseline']:+.4f} | {q['top1_vs_native']} | {q['mean_kl_nats']} |")
    minis = sorted((out / "mini").glob("*/minibench.continuous.json")) if (out / "mini").exists() else []
    if minis:
        lines += ["", "minibench_v1 (Team 9, `minibench_gguf.py`), one file per format: " + ", ".join(f"`mini/{m.parent.name}/{m.name}`" for m in minis)]
    lines += ["", "| Format | Status |", "|---|---|", "| W8A16 (vLLM) | needs GPU run (CUDA, separate run) |", ""]
    return "\n".join(lines)


def main(argv=None, runner=subprocess.run, gpu=gpu_type) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tokenizer-sha256")
    ap.add_argument("--eval", help="items JSON (question/choices/answer); default: quantize_eval.py's stand-in set, 100 MMLU + 100 GSM8K")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--formats", type=lambda s: s.split(","), default=FORMATS)
    ap.add_argument("--ctx", type=int, required=True, help="sequence length in tokens (no default): the run's value, passed to quantize_eval.py")
    ap.add_argument("--fold-texts", help="folder of <lang>.txt files: keep the head bias by folding it into lm_head.weight (fitted on these texts)")
    ap.add_argument("--fold-tokens", type=int, default=8000, help="ids per language; the same value is used for the fit and for the measurement")
    ap.add_argument("--fold-device", choices=("cpu", "cuda"), default="cpu", help="device of the forward passes that fit the fold (cuda is much faster)")
    ap.add_argument("--gap-python", help="python with llama-cpp-python: run measure_gguf_gap.py (needs --fold-texts)")
    ap.add_argument("--gap-device", choices=("cpu", "cuda"), default="cpu", help="device of the native model in measure_gguf_gap.py")
    ap.add_argument("--mini-checkout", help="era-v5-lab main checkout with Team 9's minibench_gguf.py and Team 4's byte table: run minibench_v1")
    ap.add_argument("--mini-python", default=sys.executable)
    ap.add_argument("--mini-profile", choices=("full", "quick", "smoke"), default="quick")
    ap.add_argument("--mini-config", help="model config (default: manifest.json next to --checkpoint)")
    ap.add_argument("--mini-cache", action="append", default=[], help="Hugging Face / minibench cache folder (repeat)")
    ap.add_argument("--mini-ngl", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print the commands and check the inputs; run nothing")
    ap.add_argument("--qe-args", nargs=argparse.REMAINDER, default=[], help="the rest of the line goes to quantize_eval.py")
    a = ap.parse_args(argv)
    if a.formats[0] != "bf16":
        print("--formats must start with bf16 (the baseline)", file=sys.stderr); return 2
    if a.gap_python and not a.fold_texts:
        print("--gap-python needs --fold-texts (the texts to score)", file=sys.stderr); return 2
    if a.mini_checkout and not a.mini_cache:
        print("--mini-checkout needs at least one --mini-cache", file=sys.stderr); return 2
    paths = [a.checkpoint, a.tokenizer, a.eval, a.fold_texts, a.mini_checkout]
    missing = [p for p in paths if p and not Path(p).exists()]
    for c in commands(a):
        print("$", " ".join(c), flush=True)
    if missing:
        print("missing inputs:", ", ".join(missing), file=sys.stderr); return 2
    if a.dry_run:
        print("dry run: inputs found, nothing executed"); return 0
    hw = gpu()
    if hw is None:
        print("no GPU found: needs GPU run", file=sys.stderr); return NEEDS_GPU
    Path(a.out).mkdir(parents=True, exist_ok=True)

    def run(cmd) -> int:
        code = runner(cmd).returncode
        if code:
            print(f"stopped: exit code {code} from {Path(cmd[1]).name}", file=sys.stderr)
        return code

    for c in commands(a):
        code = run(c)
        if code:
            return code
    sanitize(Path(a.out), hw)
    if a.gap_python or a.mini_checkout:
        ggufs = find_ggufs(a.work, a.formats)
        later = ([gap_command(a, ggufs)] if a.gap_python else []) + (mini_commands(a, ggufs) if a.mini_checkout else [])
        for c in later:
            print("$", " ".join(c), flush=True)
            code = run(c)
            if code:
                return code
    md = summarize(Path(a.out), hw, a.formats)
    (Path(a.out) / "chain_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
