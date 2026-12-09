"""T04 R1: KE-gram time per step on one device (GPU when available; CPU for a dry check).

One "step" is what KE-gram adds to a training step with kegram_layers=(1,): memory(ids) + gate(h, memory), forward and
backward, at the production config (n=3, pre_spread, hash off, onehot8192), on B x T tokens. It is not a full model step.
The cell-table build (cells(): G, Phi, W -> [n*256*L, d]) is timed on its own as well, because it is paid once per step
whatever the token count.

    python teams/04-ke2/kegram_gate/bench_kegram_step.py --device cuda --dtype bf16 --d-model <width> --n-layer <depth> --kegram-n <n> --hash-slots <slots> --batch <rows> --seq <length> --table <raw byte table .npz> --warmup <w> --steps <s>
    python teams/04-ke2/kegram_gate/bench_kegram_step.py --device cpu --dtype fp32 --d-model 256 --n-layer 8 --kegram-n 3 --hash-slots 0 --batch 1 --seq 128 --table synthetic --vocab 300 --warmup 1 --steps 2   # dry check

Every stage value and timer setting is a required flag, with no default in the code (TSAI's rule, 6 Dec); the report lists the
values used. --vocab sizes the synthetic table and is refused with a real one, whose rows give the vocabulary.
Without CUDA, --device cuda exits with "needs GPU run". The report names the hardware type only (GPU memory class; --device-name adds the product name).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kegram_gate import (
    GateConfig,
    block_input,
    build,
    load_kegram,
    load_table,
    resolve_source,
    source_info,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dtype", required=True, choices=["fp32", "bf16", "autocast"],
                    help="fp32: all fp32; bf16: model.to(bf16) and bf16 hidden; autocast: fp32 parameters under autocast bf16")
    ap.add_argument("--d-model", type=int, required=True)
    ap.add_argument("--n-layer", type=int, required=True)
    ap.add_argument("--kegram-n", type=int, required=True)
    ap.add_argument("--hash-slots", type=int, required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--table", required=True, help="raw byte table .npz, or 'synthetic' (then --vocab sets its rows)")
    ap.add_argument("--vocab", type=int, default=None, help="rows of the synthetic table; only with --table synthetic")
    ap.add_argument("--warmup", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device-name", action="store_true", help="also print the GPU product name (off by default: hardware type only)")
    ap.add_argument("--json", default=None)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    synthetic = a.table == "synthetic"
    if synthetic and a.vocab is None:
        ap.error("--table synthetic needs --vocab (the synthetic table's rows)")
    if not synthetic and a.vocab is not None:
        ap.error("--vocab is only for --table synthetic; a byte table's rows give the vocabulary")

    want = "cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)
    if want == "cuda" and not torch.cuda.is_available():
        print("needs GPU run: CUDA is not available here")
        return 2
    dev = torch.device(want)
    cfg = GateConfig(d_model=a.d_model, n_layer=a.n_layer, kegram_n=a.kegram_n, hash_slots=a.hash_slots, batch=a.batch, seq=a.seq,
                     seed=a.seed, table=None if synthetic else a.table, **({"vocab": a.vocab} if synthetic else {}))
    root, kind = resolve_source(a.review)
    kg_mod, _ = load_kegram(root)
    g = torch.Generator().manual_seed(a.seed)
    rows, lengths, table_info = load_table(cfg, g)
    kegram, tables = build(cfg, kg_mod, rows, lengths)
    kegram.to(dev)
    tables.to(dev)
    hdtype = torch.float32
    if a.dtype == "bf16":
        kegram.to(torch.bfloat16)
        hdtype = torch.bfloat16
    V = rows.shape[0]
    ids = torch.randint(0, V, (a.batch, a.seq), generator=g).to(dev)
    doc_ids = torch.zeros_like(ids)
    doc_ids[:, a.seq // 2:] = 1
    h = torch.randn(a.batch, a.seq, a.d_model, generator=g).to(dev, hdtype)
    r = torch.randn_like(h)
    ac = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(a.dtype == "autocast"))

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def step():
        kegram.zero_grad(set_to_none=True)
        hh = h.clone().requires_grad_(True)
        with ac:
            out = block_input(hh, 1, ids, kegram, tables, doc_ids, cfg)
        (out.float() * r.float()).sum().backward()

    def timed(fn, k):
        ts = []
        for _ in range(k):
            sync()
            t0 = time.perf_counter()
            fn()
            sync()
            ts.append((time.perf_counter() - t0) * 1000)
        return ts

    for _ in range(a.warmup):
        step()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    ts = timed(step, a.steps)
    with torch.no_grad():
        tc = timed(kegram.cells, a.steps)
    if dev.type == "cuda":                                              # hardware type only (TSAI rule): memory class, no product or machine name
        hardware = f"cuda gpu, {torch.cuda.get_device_properties(dev).total_memory / 2**30:.0f} GiB"
        if a.device_name:
            hardware += f" ({torch.cuda.get_device_name(dev)})"
    else:
        hardware = f"cpu, {torch.get_num_threads()} threads"
    rep = {"hardware_type": hardware, "torch": torch.__version__, "dtype_mode": a.dtype, **source_info(root, kind), **table_info,
           "config": {"d_model": a.d_model, "n_layer": a.n_layer, "kegram_n": a.kegram_n, "kegram_layers": [1], "join": "pre_spread",
                      "hash_slots": a.hash_slots, "L": cfg.L, "batch": a.batch, "seq": a.seq, "tokens_per_step": a.batch * a.seq,
                      "seed": a.seed},
           "ms_per_step_median": statistics.median(ts), "ms_per_step_min": min(ts), "ms_per_step_all": ts,
           "cells_build_ms_median": statistics.median(tc),
           "scope": "KE-gram memory + gate at one block, forward and backward; not a full model or optimizer step",
           "warmup": a.warmup, "steps": a.steps}
    if dev.type == "cuda":
        rep["peak_memory_mib"] = torch.cuda.max_memory_allocated(dev) / 2**20
    print(json.dumps(rep, indent=1, default=str))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
