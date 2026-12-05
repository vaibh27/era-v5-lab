"""T04 R1: KE-gram (g2, g3) gate at the production config, CPU.

Checks the production KE-gram code (`v5/model/kegram.py` in theschoolofai/era-v5-review-team-04) at the production
settings TSAI gave on 3 Dec: kegram_n=3, kegram_layers=(1,), kegram_join="pre_spread", hash_slots=0, codec onehot8192
(G = I(256), Phi = I(32), so a token's code has D = 8192 cells). Model width and depth are inputs (set at the 5 Dec briefing).

What is checked (each one is a named entry in the JSON report):
  shapes      tables, cell table, memory, gate increment, block input: the documented shapes
  dtypes      fp32 model, bf16 model (model.to(bf16)) and CPU autocast bf16: the documented dtypes (memory fp32, 1/sqrt(len) fp32)
  grads       every trainable tensor of KEGram gets a finite, non-zero gradient; the hidden state gets one; in fp32 and bf16
  parity      memory, gate increment and every gradient against an independent float64 implementation of the docstring formula
  doc_reset   a packed row [doc A | doc B] equals the two documents run separately
  placement   pre_spread join: only the blocks in kegram_layers change their input, by exactly the gate increment
  determinism two identical forward calls are bitwise equal
  edges       T=1, T<n, B=1, the largest id; T=0 is reported, not gated (it raises at f4af28c, fixed in review PR #1)
  speed_cpu   ms per KE-gram step (memory + gate, forward and backward) on CPU; informational, the GPU number is bench_kegram_step.py

Source: a review checkout (KE2_V5_REVIEW or --review) or, without one, the pinned copy in v5_pin/ (sha256 recorded in PIN.json).

    python teams/04-ke2/kegram_gate/kegram_gate.py --d-model 1024 --n-layer 16 --json out.json
    KE2_V5_REVIEW=/path/to/era-v5-review-team-04 python teams/04-ke2/kegram_gate/kegram_gate.py --table synthetic --vocab 300
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PIN = HERE / "v5_pin"
PIN_INFO = json.loads((PIN / "PIN.json").read_text(encoding="utf-8"))
LAB_ROOT = HERE.parents[2]
DEFAULT_TABLE = LAB_ROOT / "teams" / "04-ke2" / "results" / "tables" / "p1536-s0" / "raw_table_P32.npz"
PARITY_TOL = 1e-4        # fp32 production vs float64 reference, relative to the largest reference value
GATED = ("source", "config", "shapes", "dtype_fp32", "dtype_bf16_model", "dtype_autocast", "grads_fp32", "grads_bf16_model",
         "parity_memory", "parity_gate", "parity_grads", "doc_reset", "placement", "determinism", "edges")


@dataclass
class GateConfig:
    d_model: int = 1024          # PLACEHOLDER until the 5 Dec briefing: pass --d-model
    n_layer: int = 16            # PLACEHOLDER until the 5 Dec briefing: pass --n-layer
    kegram_n: int = 3            # production (TSAI, 3 Dec)
    kegram_layers: tuple[int, ...] = (1,)
    kegram_join: str = "pre_spread"
    hash_slots: int = 0          # hash bigram/trigram terms off
    L: int = 32                  # byte positions per token (pos_dim, decided 8f)
    batch: int = 2
    seq: int = 256
    seed: int = 0
    table: str | None = str(DEFAULT_TABLE)   # None: synthetic byte table of `vocab` rows
    vocab: int = 300
    speed_steps: int = 5


# ----------------------------------------------------------------------------------------------------------------------
# production source
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_source(review: str | None) -> tuple[Path, str]:
    cand = review or os.environ.get("KE2_V5_REVIEW")
    if cand:
        return Path(cand).expanduser().resolve(), "review checkout"
    return PIN, "pinned copy (v5_pin)"


def load_kegram(root: Path):
    """Import v5.model.kegram (and norms) from `root`, replacing any v5 package imported earlier."""
    for name in [n for n in sys.modules if n == "v5" or n.startswith("v5.")]:
        del sys.modules[name]
    sys.path.insert(0, str(root))
    try:
        kegram = importlib.import_module("v5.model.kegram")
        norms = importlib.import_module("v5.model.norms")
    finally:
        sys.path.remove(str(root))
    return kegram, norms


def source_info(root: Path, kind: str) -> dict:
    sha = sha256_file(root / "v5" / "model" / "kegram.py")
    return {"source": kind, "kegram_sha256": sha, "pin_commit": PIN_INFO["commit"][:7],
            "matches_pin": sha == PIN_INFO["files"]["v5/model/kegram.py"]}


# ----------------------------------------------------------------------------------------------------------------------
# byte table
def load_table(cfg: GateConfig, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if cfg.table:
        path = Path(cfg.table)
        t = np.load(path, allow_pickle=False)
        rows = torch.from_numpy(t["bytes"].copy())
        lengths = torch.from_numpy(t["lengths"].astype(np.int64, copy=True))
        info = {"table": path.name, "sha256": sha256_file(path), "V": int(rows.shape[0]), "P": int(rows.shape[1])}
    else:
        V, P = cfg.vocab, cfg.L
        lengths = torch.randint(1, P + 1, (V,), generator=g)
        rows = torch.zeros(V, P, dtype=torch.uint8)
        for i in range(V):
            rows[i, : lengths[i]] = torch.randint(0, 256, (int(lengths[i]),), generator=g, dtype=torch.uint8)
        info = {"table": "synthetic", "V": V, "P": P}
    return rows, lengths, info


# ----------------------------------------------------------------------------------------------------------------------
# build at the production config, and the pre_spread join
def build(cfg: GateConfig, kg_mod, rows: torch.Tensor, lengths: torch.Tensor):
    G0 = torch.eye(256, dtype=torch.float64)          # onehot8192 codec, as KASCodec.onehot8192()
    Phi0 = torch.eye(cfg.L, dtype=torch.float64)
    kegram = kg_mod.KEGram(G0, Phi0, cfg.d_model, cfg.n_layer, cfg.kegram_n, hash_slots=cfg.hash_slots)
    tables = kg_mod.KEGramTables(rows, lengths, L=cfg.L)
    return kegram, tables


def block_input(h: torch.Tensor, layer: int, ids: torch.Tensor, kegram, tables, doc_ids, cfg: GateConfig) -> torch.Tensor:
    """The `pre_spread` join, the interface model.py needs: for a block listed in kegram_layers, the collapsed sublayer
    input becomes h + gate(h, memory(ids)); every other block takes h unchanged. The spread into the block's sublayers
    happens after this call and is model.py's."""
    if cfg.kegram_join != "pre_spread":
        raise ValueError(f"unknown kegram_join {cfg.kegram_join!r}; production is 'pre_spread'")
    if layer not in cfg.kegram_layers:
        return h
    e = kegram.memory(ids, tables, doc_ids)
    return h + kegram.gate(h, e)


# ----------------------------------------------------------------------------------------------------------------------
# independent float64 reference, straight from the kegram.py docstring (advanced indexing, no embedding_bag)
def ref_params(kegram) -> dict[str, torch.Tensor]:
    return {n: p.detach().double().clone().requires_grad_(True) for n, p in kegram.named_parameters()}


def ref_memory(P: dict, n: int, L: int, C: int, rows, lengths, ids, doc_ids) -> torch.Tensor:
    G, Phi, W = P["G"], P["Phi"], P["W"].view(C, L, -1)
    B, T = ids.shape
    e = torch.zeros(B, T, W.shape[-1], dtype=torch.float64)
    t_idx = torch.arange(T)
    Pb = rows.shape[1]
    p_idx = torch.arange(Pb).view(1, 1, Pb)
    for o in range(n):
        PW = torch.einsum("pq,cqm->cpm", Phi[o], W)                       # Phi_o rotates the position axis of W
        A = torch.einsum("bc,cpm->bpm", G[o], PW)                         # A_o[b, p] = sum_{c,q} G_o[b,c] Phi_o[p,q] W[c,q]
        s_idx = (t_idx - o).clamp(min=0)
        ok = (t_idx - o >= 0).view(1, T).expand(B, T)
        if doc_ids is not None:
            ok = ok & (doc_ids[:, s_idx] == doc_ids)                       # the source token must lie in the same document
        src = ids[:, s_idx]                                               # x_{t-o}
        tok_rows, ln = rows[src].long(), lengths[src]                     # (B, T, P), (B, T)
        valid = (p_idx < ln.unsqueeze(-1)) & ok.unsqueeze(-1)
        gathered = A[tok_rows, p_idx.expand_as(tok_rows)]                 # (B, T, P, d)
        e = e + (gathered * valid.unsqueeze(-1).double()).sum(2) / ln.double().sqrt().unsqueeze(-1)
    return e


def ref_memory_loops(P: dict, n: int, L: int, C: int, rows, lengths, ids, doc_ids, b: int, t: int) -> torch.Tensor:
    """One position, with plain Python loops: a second, slower reading of the same formula."""
    G, Phi, W = P["G"].detach(), P["Phi"].detach(), P["W"].detach().view(C, L, -1)
    e = torch.zeros(W.shape[-1], dtype=torch.float64)
    for o in range(n):
        s = t - o
        if s < 0 or (doc_ids is not None and doc_ids[b, s] != doc_ids[b, t]):
            continue
        tok = int(ids[b, s])
        ln = int(lengths[tok])
        for p in range(ln):
            byte = int(rows[tok, p])
            for c in range(C):
                if G[o, byte, c] == 0:
                    continue
                for q in range(L):
                    if Phi[o, p, q] == 0:
                        continue
                    e += G[o, byte, c] * Phi[o, p, q] * W[c, q] / math.sqrt(ln)
    return e


def ref_gate(P: dict, scale: float, h: torch.Tensor, e: torch.Tensor, eps: float) -> torch.Tensor:
    def rn(x):
        return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)

    k = e @ P["Wk.weight"].t()
    a = torch.sigmoid((rn(h) * rn(k)).sum(-1, keepdim=True) / math.sqrt(h.shape[-1]))
    return scale * P["s"] * a * rn(e)


def rn_eps(norms) -> float:
    eps = norms.RN_EPS[0]
    return float(torch.finfo(torch.float32).eps) if eps is None else float(eps)   # F.rms_norm(eps=None) on a fp32 input


# ----------------------------------------------------------------------------------------------------------------------
def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).abs().max() / (b.abs().max() + 1e-30))


def grad_report(module) -> dict:
    out = {}
    for n, p in module.named_parameters():
        g = p.grad
        out[n] = {"dtype": str(p.dtype), "grad": None if g is None else str(g.dtype),
                  "finite": bool(g is not None and torch.isfinite(g).all()),
                  "nonzero": bool(g is not None and bool((g != 0).any()))}
    return out


def run(cfg: GateConfig, review: str | None = None, threads: int | None = None) -> dict:
    if threads:
        torch.set_num_threads(threads)
    root, kind = resolve_source(review)
    kg_mod, norms = load_kegram(root)
    g = torch.Generator().manual_seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rows, lengths, table_info = load_table(cfg, g)
    V = rows.shape[0]
    B, T, d, n, L = cfg.batch, cfg.seq, cfg.d_model, cfg.kegram_n, cfg.L
    R: dict[str, dict] = {}

    def rec(name, ok, **detail):
        R[name] = {"pass": ok, **detail}

    # source and config -------------------------------------------------------------------------------------------
    rec("source", True, **source_info(root, kind), **table_info)
    kegram, tables = build(cfg, kg_mod, rows, lengths)
    has_hash = hasattr(kegram, "U") or hasattr(kegram, "Cproj")
    shown = asdict(cfg)
    shown["table"] = None if cfg.table is None else Path(cfg.table).name          # no local paths in the report
    rec("config", (kegram.n == n) and (kegram.L == L) and (kegram.C == 256) and (has_hash == (cfg.hash_slots > 0))
        and math.isclose(kegram.scale, 1 / math.sqrt(2 * cfg.n_layer)),
        **shown, D=kegram.C * kegram.L, has_hash_params=has_hash, scale=kegram.scale,
        parameters={k: list(v.shape) for k, v in kegram.named_parameters()})

    ids = torch.randint(0, V, (B, T), generator=g)
    ids[0, -1] = V - 1                                                   # the largest id is always present
    doc_ids = torch.zeros(B, T, dtype=torch.long)
    doc_ids[:, T // 2:] = 1                                              # two packed documents per row
    h = torch.randn(B, T, d, generator=g)

    # shapes -------------------------------------------------------------------------------------------------------
    e = kegram.memory(ids, tables, doc_ids)
    inc = kegram.gate(h, e)
    cells = kegram.cells()
    out = block_input(h, cfg.kegram_layers[0], ids, kegram, tables, doc_ids, cfg)
    shapes = {"tables.cell": list(tables.cell.shape), "tables.w": list(tables.w.shape), "cells": list(cells.shape),
              "memory": list(e.shape), "increment": list(inc.shape), "block_input": list(out.shape)}
    rec("shapes", shapes["tables.cell"] == [V, L] and shapes["tables.w"] == [V, L] and shapes["cells"] == [n * 256 * L, d]
        and shapes["memory"] == [B, T, d] and shapes["increment"] == [B, T, d] and shapes["block_input"] == [B, T, d]
        and bool(torch.isfinite(e).all()) and bool(torch.isfinite(inc).all()), **shapes)

    # dtypes: fp32 model ---------------------------------------------------------------------------------------------
    dt = {"tables.cell": str(tables.cell.dtype), "tables.w": str(tables.w.dtype), "cells": str(cells.dtype),
          "memory": str(e.dtype), "increment": str(inc.dtype), "params": sorted({str(p.dtype) for p in kegram.parameters()})}
    rec("dtype_fp32", dt["tables.cell"] == "torch.int64" and dt["tables.w"] == "torch.float32" and dt["cells"] == "torch.float32"
        and dt["memory"] == "torch.float32" and dt["increment"] == "torch.float32" and dt["params"] == ["torch.float32"], **dt)

    # grads: fp32 ------------------------------------------------------------------------------------------------------
    kegram.zero_grad(set_to_none=True)
    h32 = h.clone().requires_grad_(True)
    r = torch.randn(B, T, d, generator=g)                                # a fixed random direction: every output entry matters
    out32 = block_input(h32, cfg.kegram_layers[0], ids, kegram, tables, doc_ids, cfg)
    (out32 * r).sum().backward()
    gr = grad_report(kegram)
    rec("grads_fp32", all(v["finite"] and v["nonzero"] for v in gr.values()) and h32.grad is not None
        and bool(torch.isfinite(h32.grad).all()) and bool((h32.grad != 0).any()), params=gr,
        h_grad=None if h32.grad is None else str(h32.grad.dtype))
    prod_grads = {n_: p.grad.detach().clone() for n_, p in kegram.named_parameters()}
    prod_h_grad = h32.grad.detach().clone()

    # parity vs the float64 reference ------------------------------------------------------------------------------------
    P = ref_params(kegram)
    e_ref = ref_memory(P, n, L, kegram.C, rows, lengths, ids, doc_ids)
    pm = rel_err(e, e_ref)
    spots = [(0, 0), (0, 1), (B - 1, T - 1), (0, T // 2), (0, T // 2 + 1)]
    loop_err = max(float((ref_memory_loops(P, n, L, kegram.C, rows, lengths, ids, doc_ids, b, t) - e_ref[b, t].detach()).abs().max())
                   for b, t in spots)
    rec("parity_memory", pm < PARITY_TOL and loop_err < 1e-9, rel_err=pm, loop_vs_vectorised_abs=loop_err,
        positions_checked_by_loops=spots, tol=PARITY_TOL)
    eps = rn_eps(norms)
    hd = h.double().requires_grad_(True)                                 # the gate reads h too: differentiate through it
    inc_ref = ref_gate(P, kegram.scale, hd, e_ref, eps)
    pg = rel_err(inc, inc_ref)
    rec("parity_gate", pg < PARITY_TOL, rel_err=pg, rn_eps=eps, tol=PARITY_TOL)
    ((hd + inc_ref) * r.double()).sum().backward()
    gp = {k: rel_err(prod_grads[k], P[k].grad) for k in prod_grads}
    gp["hidden"] = rel_err(prod_h_grad, hd.grad)
    rec("parity_grads", max(gp.values()) < PARITY_TOL, rel_err=gp, tol=PARITY_TOL)

    # document reset ----------------------------------------------------------------------------------------------------
    with torch.no_grad():
        half = T // 2
        packed = kegram.memory(ids, tables, doc_ids)
        separate = torch.cat([kegram.memory(ids[:, :half], tables), kegram.memory(ids[:, half:], tables)], 1)
        no_docs = kegram.memory(ids, tables)
    rec("doc_reset", bool(torch.equal(packed, separate)) and not bool(torch.equal(no_docs, packed)),
        packed_equals_separate_bitwise=bool(torch.equal(packed, separate)), max_abs=float((packed - separate).abs().max()),
        without_doc_ids_differs=not bool(torch.equal(no_docs, packed)),
        first_token_of_doc_B_reads_only_itself=bool(torch.equal(packed[:, half], kegram.memory(ids[:, half:half + 1], tables)[:, 0])))

    # placement -----------------------------------------------------------------------------------------------------------
    with torch.no_grad():
        changed = [layer for layer in range(cfg.n_layer)
                   if not torch.equal(block_input(h, layer, ids, kegram, tables, doc_ids, cfg), h)]
        at = block_input(h, cfg.kegram_layers[0], ids, kegram, tables, doc_ids, cfg)
    rec("placement", changed == list(cfg.kegram_layers) and bool(torch.equal(at, h + kegram.gate(h, kegram.memory(ids, tables, doc_ids))))
        and at.dtype == h.dtype, blocks_changed=changed, kegram_layers=list(cfg.kegram_layers), join=cfg.kegram_join)

    # determinism ------------------------------------------------------------------------------------------------------------
    with torch.no_grad():
        e2 = kegram.memory(ids, tables, doc_ids)
        inc2 = kegram.gate(h, e2)
    rec("determinism", bool(torch.equal(e, e2)) and bool(torch.equal(inc, inc2)), memory_bitwise=bool(torch.equal(e, e2)),
        increment_bitwise=bool(torch.equal(inc, inc2)))

    # dtypes and grads: bf16 model (model.to(bf16)) --------------------------------------------------------------------------
    kb, tb = build(cfg, kg_mod, rows, lengths)
    kb.load_state_dict(kegram.state_dict())
    kb.to(torch.bfloat16)
    tb.to(torch.bfloat16)
    hb = h.to(torch.bfloat16).requires_grad_(True)
    eb = kb.memory(ids, tb, doc_ids)
    incb = kb.gate(hb, eb)
    dtb = {"params": sorted({str(p.dtype) for p in kb.parameters()}), "tables.w": str(tb.w.dtype), "cells": str(kb.cells().dtype),
           "memory": str(eb.dtype), "increment": str(incb.dtype)}
    rec("dtype_bf16_model", dtb["params"] == ["torch.bfloat16"] and dtb["tables.w"] == "torch.float32" and dtb["cells"] == "torch.float32"
        and dtb["memory"] == "torch.float32" and dtb["increment"] == "torch.bfloat16", **dtb,
        memory_rel_err_vs_fp32=rel_err(eb, e), increment_rel_err_vs_fp32=rel_err(incb, inc))
    (incb.float() * r).sum().backward()
    grb = grad_report(kb)
    rec("grads_bf16_model", all(v["finite"] and v["nonzero"] for v in grb.values()) and hb.grad is not None
        and bool(torch.isfinite(hb.grad).all()), params=grb, h_grad=str(hb.grad.dtype))

    # dtypes: CPU autocast bf16 with fp32 parameters ------------------------------------------------------------------------------
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ea = kegram.memory(ids, tables, doc_ids)
        inca32 = kegram.gate(h, ea)
        inca16 = kegram.gate(h.to(torch.bfloat16), ea)
    rec("dtype_autocast", ea.dtype == torch.float32 and inca32.dtype == torch.float32 and inca16.dtype == torch.bfloat16,
        memory=str(ea.dtype), increment_for_fp32_hidden=str(inca32.dtype), increment_for_bf16_hidden=str(inca16.dtype),
        memory_rel_err_vs_no_autocast=rel_err(ea, e))

    # edges -------------------------------------------------------------------------------------------------------------------------
    edges = {}
    with torch.no_grad():
        for name, i_ in (("T=1", ids[:, :1]), ("T<n", ids[:, : max(1, n - 1)]), ("B=1", ids[:1]),
                         ("largest_id", torch.full((1, 3), V - 1, dtype=torch.long))):
            o_ = kegram.memory(i_, tables)
            ref_ = ref_memory(P, n, L, kegram.C, rows, lengths, i_, None)
            edges[name] = {"shape": list(o_.shape), "finite": bool(torch.isfinite(o_).all()), "rel_err": rel_err(o_, ref_)}
        try:
            o0 = kegram.memory(ids[:, :0], tables)
            edges["T=0"] = {"shape": list(o0.shape), "raises": None}
        except Exception as exc:  # reported, not gated: raises at f4af28c, fixed in review PR #1
            edges["T=0"] = {"raises": f"{type(exc).__name__}: {str(exc)[:60]}"}
    rec("edges", all(v["finite"] and v["rel_err"] < PARITY_TOL and v["shape"][-1] == d for k, v in edges.items() if k != "T=0"),
        **edges, note="T=0 is informational")

    # speed on CPU (informational) ---------------------------------------------------------------------------------------------------
    def step():
        kegram.zero_grad(set_to_none=True)
        hh = h.clone().requires_grad_(True)
        (block_input(hh, cfg.kegram_layers[0], ids, kegram, tables, doc_ids, cfg) * r).sum().backward()

    step()
    times = []
    for _ in range(cfg.speed_steps):
        t0 = time.perf_counter()
        step()
        times.append((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    for _ in range(cfg.speed_steps):
        kegram.cells()
    cells_ms = (time.perf_counter() - t0) * 1000 / cfg.speed_steps
    R["speed_cpu"] = {"pass": None, "hardware": f"cpu, {torch.get_num_threads()} threads", "torch": torch.__version__,
                      "tokens_per_step": B * T, "ms_per_step_median": statistics.median(times), "ms_per_step_all": times,
                      "cells_build_ms_forward_only": cells_ms, "scope": "KE-gram memory + gate, forward and backward, fp32; not a full model step"}
    R["overall"] = {"pass": all(R[k]["pass"] for k in GATED), "gated": list(GATED)}
    return R


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", default=None, help="era-v5-review-team-04 checkout (default: $KE2_V5_REVIEW, else the pinned copy)")
    ap.add_argument("--d-model", type=int, default=GateConfig.d_model)
    ap.add_argument("--n-layer", type=int, default=GateConfig.n_layer)
    ap.add_argument("--kegram-n", type=int, default=GateConfig.kegram_n)
    ap.add_argument("--kegram-layers", default="1", help="comma list of block indices, production: 1")
    ap.add_argument("--join", default=GateConfig.kegram_join)
    ap.add_argument("--hash-slots", type=int, default=GateConfig.hash_slots)
    ap.add_argument("--L", type=int, default=GateConfig.L)
    ap.add_argument("--batch", type=int, default=GateConfig.batch)
    ap.add_argument("--seq", type=int, default=GateConfig.seq)
    ap.add_argument("--seed", type=int, default=GateConfig.seed)
    ap.add_argument("--table", default=str(DEFAULT_TABLE), help="raw byte table .npz, or 'synthetic'")
    ap.add_argument("--vocab", type=int, default=GateConfig.vocab, help="rows of the synthetic table")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--json", default=None, help="write the full report here")
    a = ap.parse_args(argv)
    cfg = GateConfig(d_model=a.d_model, n_layer=a.n_layer, kegram_n=a.kegram_n,
                     kegram_layers=tuple(int(x) for x in a.kegram_layers.split(",")), kegram_join=a.join, hash_slots=a.hash_slots,
                     L=a.L, batch=a.batch, seq=a.seq, seed=a.seed, table=None if a.table == "synthetic" else a.table, vocab=a.vocab)
    R = run(cfg, a.review, a.threads)
    for name, r in R.items():
        if name == "overall":
            continue
        tag = {True: "PASS", False: "FAIL", None: "INFO"}[r["pass"]]
        detail = {k: v for k, v in r.items() if k not in ("pass", "params", "parameters", "ms_per_step_all")}
        print(f"{tag:4s} {name:17s} {json.dumps(detail, default=str)[:400]}")
    print("KEGRAM_GATE_PASS" if R["overall"]["pass"] else "KEGRAM_GATE_FAIL")
    if a.json:
        Path(a.json).write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
    return 0 if R["overall"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
