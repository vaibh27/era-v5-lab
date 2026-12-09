#!/usr/bin/env python3
"""Layer attention per block, forward and backward, with the mix unchunked or in sequence chunks (#1627), for R1.

    python -B teams/04-ke2/src/timing/bench_lattn_chunked.py time --review <review checkout> --device cuda --dtype bf16 \
        --d-model <W> --n-layer <L> --batch <B> --seq <T> --n-heads <H> --per-slice-norm off --seed <S> \
        --arm chunked --chunk-size <C> --all-blocks --warmup <N> --steps <M> --json <file>
    python -B teams/04-ke2/src/timing/bench_lattn_chunked.py parity <the same shape values> --chunk-size <C> --block <k> --json <file>

Arms (--arm):
  unchunked     the pinned LayerAttention as it is. Inputs are made as in kegram_gate/bench_lattn_step.py (#1321): the
                same seed order (x, y, r, then the deltas) and the same step, so this arm repeats #1321's timer.
  chunked       the same module, with its lattn_mix called on sequence chunks by #1627's chunked_lattn_mix, no recompute.
  chunked_ckpt  as chunked, with each chunk checkpointed, so the backward recomputes it.
Only the mix changes. alpha, the RMS norm of the mix and the residual add are the pinned module's own code: the chunked arms
point the loaded module's lattn_mix at a wrapper, in this process only. lattn.py is not copied or edited.

`time` times every block (--all-blocks: blocks 1..L-1, as #1321) or one (--block k): warm-up steps, then the median of
the timed steps. It records each block's peak allocated memory and the largest of them.

`parity` runs one forward and backward of one block on the same inputs, for: the chunked arm, the chunked arm again (to see
whether a rerun repeats its bits), the chunked arm with checkpointing, and the unchunked arm, in that order. For the
output and every input gradient it reports whether two arms are bit-equal and their largest absolute difference. If the
unchunked arm runs out of memory, the report says so, and the chunked arms are still compared with each other.

Every stage value and setting is required, with no default in this code (TSAI, 6 Dec).
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent  # teams/04-ke2/src/timing
TEAM = HERE.parents[1]
for p in (TEAM / "kegram_gate", HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from kegram_gate import PIN_INFO, sha256_file  # noqa: E402
from lattn_gate import load_lattn  # noqa: E402

from timing.chunked_lattn import chunked_lattn_mix  # noqa: E402

ARMS = ("unchunked", "chunked", "chunked_ckpt")
ADAPTER = HERE / "chunked_lattn.py"


def parse(argv=None) -> argparse.Namespace:
    shape = argparse.ArgumentParser(add_help=False)
    shape.add_argument("--review", type=Path, required=True, help="checkout holding v5/model/lattn.py (the review repo)")
    shape.add_argument("--device", required=True, choices=["cuda", "cpu"])
    shape.add_argument("--dtype", required=True, choices=["fp32", "bf16"])
    shape.add_argument("--d-model", type=int, required=True, help="width")
    shape.add_argument("--n-layer", type=int, required=True, help="layers; block k reads k earlier deltas")
    shape.add_argument("--batch", type=int, required=True, help="rows")
    shape.add_argument("--seq", type=int, required=True, help="sequence length")
    shape.add_argument("--n-heads", type=int, required=True, help="layer attention heads")
    shape.add_argument("--per-slice-norm", required=True, choices=["on", "off"])
    shape.add_argument("--seed", type=int, required=True, help="seed of the random inputs")
    shape.add_argument("--chunk-size", type=int, help="sequence positions per chunk: required by the chunked arms and parity")
    shape.add_argument("--json", type=Path, required=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("time", parents=[shape], help="time the blocks of one arm")
    t.add_argument("--arm", required=True, choices=ARMS)
    blocks = t.add_mutually_exclusive_group(required=True)
    blocks.add_argument("--all-blocks", action="store_true", help="blocks 1..L-1, and their sum")
    blocks.add_argument("--block", type=int, help="one block k, 1 <= k <= L-1")
    t.add_argument("--warmup", type=int, required=True)
    t.add_argument("--steps", type=int, required=True)
    p = sub.add_parser("parity", parents=[shape], help="compare the arms' outputs and gradients on one block")
    p.add_argument("--block", type=int, required=True, help="block k, 1 <= k <= L-1")
    a = ap.parse_args(argv)
    for name in ("d_model", "n_layer", "batch", "seq", "n_heads"):
        if getattr(a, name) < (2 if name == "n_layer" else 1):
            ap.error(f"--{name.replace('_', '-')} {getattr(a, name)} is too small")
    if a.d_model % a.n_heads:
        ap.error(f"--d-model {a.d_model} is not divisible by --n-heads {a.n_heads}")
    chunked = a.mode == "parity" or a.arm != "unchunked"
    if chunked and a.chunk_size is None:
        ap.error(f"{'parity' if a.mode == 'parity' else '--arm ' + a.arm} needs --chunk-size")
    if not chunked and a.chunk_size is not None:
        ap.error("--arm unchunked takes no --chunk-size")
    if a.chunk_size is not None and a.chunk_size < 1:
        ap.error(f"--chunk-size {a.chunk_size} must be at least 1")
    if a.block is not None and not 1 <= a.block <= a.n_layer - 1:
        ap.error(f"--block {a.block}: the blocks with earlier deltas are 1..{a.n_layer - 1}")
    if a.mode == "time" and (a.warmup < 0 or a.steps < 1):
        ap.error(f"--warmup {a.warmup} --steps {a.steps}: need warmup >= 0 and steps >= 1")
    return a


class Bench:
    """The pinned module, the inputs and the step, as in bench_lattn_step.py; the arm decides which mix the module calls."""

    def __init__(self, a: argparse.Namespace):
        if a.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("needs GPU run: CUDA is not available here")
        self.a, self.dev = a, torch.device(a.device)
        self.root = a.review.expanduser().resolve()
        self.lattn, _ = load_lattn(self.root)
        self.pinned_mix = self.lattn.lattn_mix
        self.mod = self.lattn.LayerAttention(a.n_layer, a.n_heads, a.per_slice_norm == "on")
        dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
        g = torch.Generator().manual_seed(a.seed)
        B, T, d = a.batch, a.seq, a.d_model
        self.x = torch.randn(B, T, d, generator=g).to(self.dev, dt)
        self.y = torch.randn(B, T, d, generator=g).to(self.dev, dt)
        self.r = torch.randn(B, T, d, generator=g).to(self.dev, dt)
        self.deltas = [(torch.randn(B, T, d, generator=g) * 0.3).to(self.dev, dt) for _ in range(a.n_layer - 1)]

    def use(self, arm: str) -> None:
        """Point the loaded module's lattn_mix at the arm's mix."""
        if arm == "unchunked":
            self.lattn.lattn_mix = self.pinned_mix
            return
        pinned, size, recompute = self.pinned_mix, self.a.chunk_size, arm == "chunked_ckpt"

        def mix(x, deltas, n_heads, per_slice_norm):
            return chunked_lattn_mix(x, deltas, reference_mix=pinned, chunk_size=size, n_heads=n_heads,
                                     per_slice_norm=per_slice_norm, recompute=recompute)

        self.lattn.lattn_mix = mix

    def step(self, k: int, keep: bool = False):
        xs, ys = self.x.clone().requires_grad_(True), self.y.clone().requires_grad_(True)
        ds = [t.clone().requires_grad_(True) for t in self.deltas[:k]]
        out = self.mod(ys, xs, ds)
        (out.float() * self.r.float()).sum().backward()
        if keep:
            return {"output": out.detach(), "grad_y": ys.grad, "grad_x": xs.grad,
                    **{f"grad_delta_{j}": t.grad for j, t in enumerate(ds)}}
        return None

    def sync(self) -> None:
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def hardware(self) -> str:
        if self.dev.type == "cuda":
            return f"cuda gpu, {torch.cuda.get_device_properties(self.dev).total_memory / 2**30:.0f} GiB"
        return f"cpu, {torch.get_num_threads()} threads"

    def record(self) -> dict:
        a, sha = self.a, sha256_file(self.root / "v5" / "model" / "lattn.py")
        return {"hardware_type": self.hardware(), "torch": torch.__version__, "dtype": a.dtype, "device": a.device,
                "lattn_sha256": sha, "matches_pin": sha == PIN_INFO["files"].get("v5/model/lattn.py"),
                "chunked_lattn_sha256": sha256_file(ADAPTER),
                "config": {"d_model": a.d_model, "n_layer": a.n_layer, "n_heads": a.n_heads,
                           "per_slice_norm": a.per_slice_norm == "on", "batch": a.batch, "seq": a.seq,
                           "tokens": a.batch * a.seq, "chunk_size": a.chunk_size, "seed": a.seed}}


def time_arm(b: Bench) -> dict:
    a = b.a
    b.use(a.arm)
    blocks = list(range(1, a.n_layer)) if a.all_blocks else [a.block]
    ms, peak = {}, {}
    for k in blocks:
        if b.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(b.dev)
        for _ in range(a.warmup):
            b.step(k)
        ts = []
        for _ in range(a.steps):
            b.sync()
            t0 = time.perf_counter()
            b.step(k)
            b.sync()
            ts.append((time.perf_counter() - t0) * 1000)
        ms[k] = statistics.median(ts)
        if b.dev.type == "cuda":
            peak[k] = torch.cuda.max_memory_allocated(b.dev) / 2**20
    rep = {**b.record(), "mode": "time", "arm": a.arm, "recompute": a.arm == "chunked_ckpt",
           "ms_per_block_median": ms, "ms_per_step_sum_over_timed_blocks": sum(ms.values()), "blocks_timed": blocks,
           "scope": "layer attention only (forward and backward); the block's own compute is not included",
           "warmup": a.warmup, "steps": a.steps}
    if peak:
        rep["peak_memory_mib_per_block"] = peak
        rep["peak_memory_mib"] = max(peak.values())
    return rep


def compare(ref: dict, got: dict) -> dict:
    """Bit-equality and the largest absolute difference, per tensor, of got against ref (both on the CPU)."""
    out = {}
    for name, r in ref.items():
        g = got[name]
        same = r.dtype == g.dtype and r.shape == g.shape and torch.equal(r.contiguous().view(torch.uint8),
                                                                        g.contiguous().view(torch.uint8))
        out[name] = {"bit_equal": bool(same), "max_abs_diff": float((r.double() - g.double()).abs().max()),
                     "ref_max_abs": float(r.double().abs().max())}
    grads = [v for n, v in out.items() if n.startswith("grad_delta_")]
    return {"bit_equal_all": all(v["bit_equal"] for v in out.values()),
            "output": out["output"], "grad_x": out["grad_x"], "grad_y": out["grad_y"],
            "grad_deltas": {"count": len(grads), "bit_equal": sum(v["bit_equal"] for v in grads),
                            "max_abs_diff": max(v["max_abs_diff"] for v in grads),
                            "ref_max_abs": max(v["ref_max_abs"] for v in grads)}}


def parity(b: Bench) -> dict:
    k, runs, notes = b.a.block, {}, {}
    for name, arm in (("chunked", "chunked"), ("chunked_rerun", "chunked"), ("chunked_ckpt", "chunked_ckpt"),
                      ("unchunked", "unchunked")):
        b.use(arm)
        try:
            runs[name] = {n: t.cpu() for n, t in b.step(k, keep=True).items()}
        except torch.OutOfMemoryError:
            runs[name], notes[name] = None, "out of memory (this arm does not fit at this shape)"
        gc.collect()
        if b.dev.type == "cuda":
            torch.cuda.empty_cache()
    pairs = [("chunked", "chunked_rerun"), ("chunked", "chunked_ckpt"), ("unchunked", "chunked"),
             ("unchunked", "chunked_ckpt")]
    comparisons = {f"{x} vs {y}": compare(runs[x], runs[y]) for x, y in pairs if runs[x] is not None and runs[y] is not None}
    return {**b.record(), "mode": "parity", "block": k, "deltas_read": k, "arms_run": [n for n in runs if runs[n] is not None],
            "not_run": notes, "comparisons": comparisons,
            "scope": "one forward and backward of one block's layer attention; output and every input gradient"}


def main(argv=None) -> int:
    a = parse(argv)
    b = Bench(a)
    rep = time_arm(b) if a.mode == "time" else parity(b)
    text = json.dumps(rep, indent=1, default=str)
    print(text)
    a.json.write_text(text + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
