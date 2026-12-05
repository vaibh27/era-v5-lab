"""T04 R1 follow-up: where layer attention's extra memory goes. Bytes the production lattn mix keeps for the backward pass, per block.

TSAI's status (Sat 5 Dec): at d 1536, 12 layers, bf16, 4 heads, 8,192 tokens the saved deltas are 0.28 GiB but layer attention costs
+2.65 GiB per step; "the rest is temporary work inside the mix. It can run per head slice if memory matters." This script counts, with
torch.autograd.graph.saved_tensors_hooks, the bytes a block's layer attention keeps for backward BEYOND its inputs (x, y, the k deltas),
for three ways of computing the same output:

  production      v5/model/lattn.py as pinned (or a review checkout): torch.stack of the k deltas, an fp32 copy of the stack that
                  F.rms_norm keeps for its backward, and the fp32 normalised stack the score einsum keeps: three k-deep copies.
  per_head_slice  TSAI's suggestion: the same maths one head slice at a time (full-width RMS scale, per-slice copies).
  recompute       the production mix under torch.utils.checkpoint: nothing beyond the inputs is kept; the mix is recomputed in backward.

It also checks each alternative against production (max abs diff of the block output, bit-identical or not). This is an exact count of
retained bytes on any device, not a peak measurement: the GPU peak also holds transient temporaries, which bench_lattn_step.py records
(peak_memory_mib). Block k reads k deltas, so "deepest" is the worst block; "sum" over blocks is what a stored (non-reversible) stack
keeps at once, while a reversible stack keeps one block's at a time.

--allocator-check (with --device cuda) checks the count against the GPU allocator: for each arm it runs every measured block's forward
with the graphs kept and compares the growth of the allocator's requested bytes (less the block outputs held) with the summed count.
Equal to the byte means the count is what the GPU keeps.

    python teams/04-ke2/kegram_gate/lattn_saved_bytes.py --d-model 1536 --n-layer 12 --n-heads 4 --seq 8192 --dtype bf16 --all-blocks --json out.json
    python teams/04-ke2/kegram_gate/lattn_saved_bytes.py --device cuda --allocator-check --d-model 1536 --n-layer 12 --n-heads 4 --seq 8192 --dtype bf16 --all-blocks --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.utils.checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kegram_gate import PIN_INFO, resolve_source, sha256_file
from lattn_gate import load_lattn

MIB = 2**20


class SavedCounter:
    """Counts storage bytes of tensors packed for backward, once per storage, skipping the storages in `exclude`."""

    def __init__(self, exclude):
        self.exclude = {t.untyped_storage().data_ptr() for t in exclude}
        self.seen: dict[int, int] = {}

    def pack(self, t):
        ptr = t.untyped_storage().data_ptr()
        if ptr not in self.exclude and ptr not in self.seen:
            self.seen[ptr] = t.untyped_storage().nbytes()
        # detach(): returning t itself, when t is the output of the op that saves it (softmax, rms_norm), makes a reference cycle
        # through autograd's C++ graph that Python's gc cannot free, so every measured graph stayed in memory (out of memory on a
        # 16 GiB GPU at TSAI's proxy with --all-blocks). Same storage, so the count is unchanged.
        return t.detach()

    @staticmethod
    def unpack(t):
        return t

    @property
    def bytes(self) -> int:
        return sum(self.seen.values())


def rms_eps(lattn) -> float:
    eps = lattn.RN_EPS[0]
    return float(torch.finfo(torch.float32).eps) if eps is None else float(eps)


def mix_per_head_slice(x, deltas, n_heads, eps):
    """Same maths as lattn_mix with full-width RMS normalisation, computed one head slice at a time: per head one slice stack in the
    input dtype (reused as the value), its fp32 copy and the fp32 normalised copy, so the transient working set is about 1/n_heads of
    production's while the bytes kept for backward stay the same three k-deep stacks."""
    d = x.shape[-1]
    dh = d // n_heads

    def inv_rms(
        t,
    ):  # [B,T,1] full-width scale; checkpointed so the fp32 copy pow() would keep is recomputed, not retained
        return torch.utils.checkpoint.checkpoint(
            lambda u: torch.rsqrt(u.float().pow(2).mean(-1, keepdim=True) + eps), t, use_reentrant=False
        )

    inv_x = inv_rms(x)
    inv_k = torch.stack([inv_rms(t) for t in deltas], dim=2)  # [B,T,k,1]
    outs = []
    for h in range(n_heads):
        s = slice(h * dh, (h + 1) * dh)
        q = x[..., s].float() * inv_x
        ks = torch.stack([t[..., s] for t in deltas], dim=2)  # [B,T,k,dh] in the input dtype
        kn = ks.float() * inv_k
        w = torch.softmax(torch.einsum("btd,btkd->btk", q, kn) / math.sqrt(dh), dim=-1)
        outs.append(torch.einsum("btk,btkd->btd", w.to(ks.dtype), ks))
    return torch.cat(outs, dim=-1)


def block_outputs(lattn, mod, y, x, deltas, n_heads, eps):
    """The three arms as callables returning the block output y + alpha * rn(mix)."""
    alpha = mod.alpha

    def production():
        return mod(y, x, deltas)

    def per_head_slice():
        return y + alpha * lattn.rn(mix_per_head_slice(x, deltas, n_heads, eps))

    def recompute():
        mix = torch.utils.checkpoint.checkpoint(
            lambda xx, *ds: lattn.lattn_mix(xx, list(ds), n_heads), x, *deltas, use_reentrant=False
        )
        return y + alpha * lattn.rn(mix)

    return {"production": production, "per_head_slice": per_head_slice, "recompute": recompute}


def measure_block(lattn, mod, k, x, y, all_deltas, n_heads, eps) -> dict:
    deltas = all_deltas[:k]
    leaves = [x, y, *deltas]
    arms = block_outputs(lattn, mod, y, x, deltas, n_heads, eps)
    out: dict = {"k": k}
    ref = None
    for name, fn in arms.items():
        counter = SavedCounter(leaves)
        with torch.autograd.graph.saved_tensors_hooks(counter.pack, counter.unpack):
            o = fn()
        rec = {"saved_mib": counter.bytes / MIB}
        if ref is None:
            ref = o.detach().float()
        else:
            diff = (o.detach().float() - ref).abs().max().item()
            rec.update({"max_abs_diff_vs_production": diff, "bit_identical": diff == 0.0})
        out[name] = rec
        del o, counter
    B, T, d = x.shape
    # three k-deep copies: the stacked deltas (input dtype), the fp32 copy F.rms_norm keeps for its backward, the fp32 normalised stack
    out["analytic_three_k_stacks_mib"] = k * B * T * d * (x.element_size() + 4 + 4) / MIB
    return out


ARMS = ("production", "per_head_slice", "recompute")


def allocator_check(lattn, mod, x, y, all_deltas, blocks, n_heads, eps, per_block) -> dict:
    """CUDA only. Per arm: run every measured block's forward with the graphs kept, then compare the growth of the allocator's
    requested bytes (`requested_bytes.all.current`, the sizes asked for, before the allocator rounds them up), less the block outputs
    held, with the count summed over the same blocks."""
    dev = x.device

    def requested() -> int:
        return torch.cuda.memory_stats(dev)["requested_bytes.all.current"]

    out: dict = {}
    for name in ARMS:
        block_outputs(lattn, mod, y, x, all_deltas, n_heads, eps)[name]().float().sum().backward()  # first-use allocations
        for t in (x, y, *all_deltas):  # (the cuBLAS workspace) happen before the baseline
            t.grad = None
        torch.cuda.synchronize(dev)
        base = requested()
        outs = [block_outputs(lattn, mod, y, x, all_deltas[:k], n_heads, eps)[name]() for k in blocks]
        torch.cuda.synchronize(dev)
        out_bytes = sum(o.untyped_storage().nbytes() for o in outs)
        measured = requested() - base - out_bytes
        del outs
        counted = round(sum(b[name]["saved_mib"] for b in per_block) * MIB)
        out[name] = {"counted_bytes": counted, "allocator_bytes": measured, "block_outputs_bytes": out_bytes,
                     "equal": measured == counted}
    out["pass"] = all(out[name]["equal"] for name in ARMS)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", default=None)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16"])
    ap.add_argument("--d-model", type=int, default=1536)
    ap.add_argument("--n-layer", type=int, default=12)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--block", type=int, default=-1, help="block index k; -1 = deepest (n_layer - 1)")
    ap.add_argument("--all-blocks", action="store_true", help="measure blocks 1..n_layer-1; report deepest and sum")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allocator-check", action="store_true", help="CUDA only: check the count against the GPU allocator")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if a.allocator_check and a.device != "cuda":
        raise SystemExit("--allocator-check needs --device cuda")
    if a.device == "cuda" and not torch.cuda.is_available():
        print("needs GPU run: CUDA is not available here")
        return 2
    dev = torch.device(a.device)
    root, kind = resolve_source(a.review)
    lattn, _ = load_lattn(root)
    eps = rms_eps(lattn)
    mod = lattn.LayerAttention(a.n_layer, a.n_heads)
    dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    g = torch.Generator().manual_seed(a.seed)
    B, T, d = a.batch, a.seq, a.d_model
    x = torch.randn(B, T, d, generator=g).to(dev, dt).requires_grad_(True)
    y = torch.randn(B, T, d, generator=g).to(dev, dt).requires_grad_(True)
    all_deltas = [
        (torch.randn(B, T, d, generator=g) * 0.3).to(dev, dt).requires_grad_(True) for _ in range(a.n_layer - 1)
    ]
    blocks = list(range(1, a.n_layer)) if a.all_blocks else [a.n_layer - 1 if a.block < 0 else a.block]
    per_block = [measure_block(lattn, mod, k, x, y, all_deltas, a.n_heads, eps) for k in blocks]
    arms = ARMS
    deepest = per_block[-1]
    sha = sha256_file(root / "v5" / "model" / "lattn.py")
    hardware = (
        f"cuda gpu, {torch.cuda.get_device_properties(dev).total_memory / 2**30:.0f} GiB"
        if dev.type == "cuda"
        else f"cpu, {torch.get_num_threads()} threads"
    )
    rep = {
        "hardware_type": hardware,
        "torch": torch.__version__,
        "dtype": a.dtype,
        "source": kind,
        "lattn_sha256": sha,
        "matches_pin": sha == PIN_INFO["files"].get("v5/model/lattn.py"),
        "config": {
            "d_model": d,
            "n_layer": a.n_layer,
            "n_heads": a.n_heads,
            "batch": B,
            "seq": T,
            "tokens": B * T,
            "rms_eps": eps,
        },
        "inputs_mib": {
            "one_delta": B * T * d * x.element_size() / MIB,
            "all_deltas": (a.n_layer - 1) * B * T * d * x.element_size() / MIB,
        },
        "deepest_block": {
            "k": deepest["k"],
            **{arm: deepest[arm]["saved_mib"] for arm in arms},
            "analytic_three_k_stacks_mib": deepest["analytic_three_k_stacks_mib"],
        },
        "sum_over_blocks": {arm: sum(b[arm]["saved_mib"] for b in per_block) for arm in arms},
        "parity_vs_production": {
            arm: {
                "max_abs_diff": max(b[arm]["max_abs_diff_vs_production"] for b in per_block),
                "bit_identical_all_blocks": all(b[arm]["bit_identical"] for b in per_block),
            }
            for arm in arms[1:]
        },
        "blocks_measured": blocks,
        "per_block": per_block,
        "scope": "bytes kept for backward beyond the block inputs (saved_tensors_hooks); not a peak measurement; forward only",
        "reading": "stored stack keeps the sum at once; a reversible stack keeps one block's (deepest is the worst) during its backward",
    }
    if a.allocator_check:
        rep["allocator_check"] = allocator_check(lattn, mod, x, y, all_deltas, blocks, a.n_heads, eps, per_block)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_block"}, indent=1, default=str))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return 0 if rep.get("allocator_check", {}).get("pass", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
