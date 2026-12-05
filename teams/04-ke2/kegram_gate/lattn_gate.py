"""T04 R1: layer-attention (lattn) gate at the production config, CPU.

Checks the production layer attention (`v5/model/lattn.py`, theschoolofai/era-v5-review-team-04@402885f) against an independent
float64 implementation of its docstring formula. Layer attention is parameter-free: block k reads the earlier blocks' deltas
(delta_j = block_j(x_j) - x_j), weights them by softmax_j(rn(x_k) . rn(delta_j) / sqrt(d)) (per head slice for n_heads > 1) and
adds alpha * rn(mix) to the block output, alpha = 1 / sqrt(2 L). Width, depth, heads and the block index are inputs.

Checks (named entries in the report): source, config (alpha, no parameters), shapes, identity (no deltas -> y), one_delta
(k = 1 -> mix == delta_0 bitwise), parity (output, mix and every gradient vs float64 for H = 1, H > 1 full-width norm, H > 1
per-slice norm), head_independence (per-slice norm: head h ignores the other slices; full-width norm: it does not, as documented),
dtypes (fp32 and bf16 inputs), grads (x, every delta, y), determinism; eps_seam is reported, not gated (lattn.py keeps its own
RN_EPS list, separate from v5/model/norms.py); speed_cpu is informational.

    python teams/04-ke2/kegram_gate/lattn_gate.py --d-model 1024 --n-layer 16 --n-heads 1 --block 15 --json out.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kegram_gate import PIN_INFO, rel_err, resolve_source, sha256_file

PARITY_TOL = 1e-4
GATED = ("source", "config", "shapes", "identity", "one_delta", "parity_h1", "parity_hH_full_norm", "parity_hH_slice_norm",
         "head_independence", "dtypes", "grads", "determinism")


@dataclass
class LattnConfig:
    d_model: int = 1024          # PLACEHOLDER until the 5 Dec briefing
    n_layer: int = 16            # PLACEHOLDER
    n_heads: int = 1             # production default in lattn.py; H > 1 is X35
    block: int = -1              # block index k whose input attends over k earlier deltas; -1 = the deepest block (n_layer - 1)
    batch: int = 2
    seq: int = 256
    seed: int = 0
    speed_steps: int = 5

    def k(self) -> int:
        return self.n_layer - 1 if self.block < 0 else self.block


def load_lattn(root: Path):
    for name in [n for n in sys.modules if n == "v5" or n.startswith("v5.")]:
        del sys.modules[name]
    sys.path.insert(0, str(root))
    try:
        lattn = importlib.import_module("v5.model.lattn")
        try:
            norms = importlib.import_module("v5.model.norms")
        except ImportError:
            norms = None
    finally:
        sys.path.remove(str(root))
    return lattn, norms


# ----------------------------------------------------------------------------------------------------------------------
# float64 reference: loops over deltas and heads, no einsum strings shared with lattn.py
def ref_forward(y, x, deltas, n_layers, n_heads, per_slice_norm, eps):
    B, T, d = x.shape
    H, dh = n_heads, x.shape[-1] // n_heads

    def rn_full(t):
        return t / torch.sqrt(t.pow(2).mean(-1, keepdim=True) + eps)

    def rn_slice(t):
        return rn_full(t.reshape(*t.shape[:-1], H, dh)).reshape(t.shape)

    nrm = rn_slice if per_slice_norm else rn_full
    q = nrm(x).reshape(B, T, H, dh)
    logits = torch.stack([(q * nrm(dj).reshape(B, T, H, dh)).sum(-1) for dj in deltas], -1) / math.sqrt(dh)   # (B, T, H, k)
    w = torch.softmax(logits, -1)
    mix = sum(w[..., j, None] * dj.reshape(B, T, H, dh) for j, dj in enumerate(deltas)).reshape(B, T, d)
    alpha = 1.0 / math.sqrt(2 * n_layers)
    return y + alpha * (rn_slice(mix) if per_slice_norm else rn_full(mix)), mix


def rn_eps(lattn) -> float:
    eps = lattn.RN_EPS[0]
    return float(torch.finfo(torch.float32).eps) if eps is None else float(eps)


def run(cfg: LattnConfig, review: str | None = None, threads: int | None = None) -> dict:
    if threads:
        torch.set_num_threads(threads)
    root, kind = resolve_source(review)
    lattn, norms = load_lattn(root)
    sha = sha256_file(root / "v5" / "model" / "lattn.py")
    g = torch.Generator().manual_seed(cfg.seed)
    B, T, d, k = cfg.batch, cfg.seq, cfg.d_model, cfg.k()
    R: dict[str, dict] = {}

    def rec(name, ok, **detail):
        R[name] = {"pass": ok, **detail}

    rec("source", True, source=kind, lattn_sha256=sha, matches_pin=sha == PIN_INFO["files"].get("v5/model/lattn.py"))
    mod = lattn.LayerAttention(cfg.n_layer, cfg.n_heads)
    rec("config", math.isclose(mod.alpha, 1 / math.sqrt(2 * cfg.n_layer)) and list(mod.parameters()) == [] and 1 <= k < cfg.n_layer,
        **asdict(cfg), k_deltas=k, alpha=mod.alpha, n_parameters=len(list(mod.parameters())))

    x = torch.randn(B, T, d, generator=g)
    y = torch.randn(B, T, d, generator=g)
    deltas = [torch.randn(B, T, d, generator=g) * 0.3 for _ in range(k)]
    r = torch.randn(B, T, d, generator=g)
    eps = rn_eps(lattn)

    out = mod(y, x, deltas)
    mix = lattn.lattn_mix(x, deltas, cfg.n_heads)
    rec("shapes", tuple(out.shape) == (B, T, d) and tuple(mix.shape) == (B, T, d) and bool(torch.isfinite(out).all()),
        out=list(out.shape), mix=list(mix.shape))
    rec("identity", bool(torch.equal(mod(y, x, []), y)), no_deltas_returns_y=True)
    m1 = lattn.lattn_mix(x, deltas[:1], cfg.n_heads)
    rec("one_delta", bool(torch.equal(m1, deltas[0])), mix_equals_delta0_bitwise=bool(torch.equal(m1, deltas[0])))

    # parity, with gradients, for the three head settings --------------------------------------------------------------
    def parity(name, H, per_slice):
        if d % H:
            rec(name, True, skipped=f"d_model {d} not divisible by H {H}")
            return
        m = lattn.LayerAttention(cfg.n_layer, H, per_slice)
        xs, ys, ds = x.clone().requires_grad_(True), y.clone().requires_grad_(True), [t.clone().requires_grad_(True) for t in deltas]
        o = m(ys, xs, ds)
        (o * r).sum().backward()
        mx = lattn.lattn_mix(x, deltas, H, per_slice)
        xd, yd, dd = x.double().requires_grad_(True), y.double().requires_grad_(True), [t.double().requires_grad_(True) for t in deltas]
        o_ref, mx_ref = ref_forward(yd, xd, dd, cfg.n_layer, H, per_slice, eps)
        (o_ref * r.double()).sum().backward()
        errs = {"out": rel_err(o, o_ref), "mix": rel_err(mx, mx_ref), "grad_x": rel_err(xs.grad, xd.grad), "grad_y": rel_err(ys.grad, yd.grad),
                "grad_deltas_max": max(rel_err(a.grad, b.grad) for a, b in zip(ds, dd, strict=True))}
        rec(name, max(errs.values()) < PARITY_TOL, n_heads=H, per_slice_norm=per_slice, rel_err=errs, tol=PARITY_TOL)

    parity("parity_h1", 1, False)
    H = max(cfg.n_heads, 4) if cfg.n_heads == 1 else cfg.n_heads
    parity("parity_hH_full_norm", H, False)
    parity("parity_hH_slice_norm", H, True)

    # head independence -------------------------------------------------------------------------------------------------
    if d % H == 0:
        dh = d // H
        with torch.no_grad():
            x2, d2 = x.clone(), [t.clone() for t in deltas]
            x2[..., dh:] += 1.0                                              # perturb every slice but head 0
            for t in d2:
                t[..., dh:] += 1.0
            a_s, b_s = lattn.lattn_mix(x, deltas, H, True)[..., :dh], lattn.lattn_mix(x2, d2, H, True)[..., :dh]
            a_f, b_f = lattn.lattn_mix(x, deltas, H, False)[..., :dh], lattn.lattn_mix(x2, d2, H, False)[..., :dh]
        rec("head_independence", bool(torch.equal(a_s, b_s)) and not bool(torch.equal(a_f, b_f)), n_heads=H,
            per_slice_norm_head0_unchanged_bitwise=bool(torch.equal(a_s, b_s)), full_width_norm_head0_changes=not bool(torch.equal(a_f, b_f)))
    else:
        rec("head_independence", True, skipped=f"d_model {d} not divisible by {H}")

    # dtypes ---------------------------------------------------------------------------------------------------------------
    with torch.no_grad():
        ob = mod(y.bfloat16(), x.bfloat16(), [t.bfloat16() for t in deltas])
        mb = lattn.lattn_mix(x.bfloat16(), [t.bfloat16() for t in deltas], cfg.n_heads)
        o_ref, _ = ref_forward(y.double(), x.double(), [t.double() for t in deltas], cfg.n_layer, cfg.n_heads, False, eps)
    rec("dtypes", out.dtype == torch.float32 and ob.dtype == torch.bfloat16 and mb.dtype == torch.bfloat16 and rel_err(ob, o_ref) < 2e-2,
        fp32_in=str(out.dtype), bf16_in=str(ob.dtype), bf16_mix=str(mb.dtype), bf16_out_rel_err_vs_float64=rel_err(ob, o_ref),
        note="softmax logits are fp32 in both; the weights are cast to the delta dtype before the weighted sum")

    # grads ----------------------------------------------------------------------------------------------------------------
    xs, ys, ds = x.clone().requires_grad_(True), y.clone().requires_grad_(True), [t.clone().requires_grad_(True) for t in deltas]
    (mod(ys, xs, ds) * r).sum().backward()
    fin = lambda t: t.grad is not None and bool(torch.isfinite(t.grad).all()) and bool((t.grad != 0).any())  # noqa: E731
    rec("grads", fin(xs) and fin(ys) and all(fin(t) for t in ds), x=fin(xs), y=fin(ys), deltas_all=all(fin(t) for t in ds), n_deltas=k)

    # determinism -------------------------------------------------------------------------------------------------------------
    with torch.no_grad():
        rec("determinism", bool(torch.equal(out, mod(y, x, deltas))), bitwise=True)

    # eps seam (informational) -----------------------------------------------------------------------------------------------------
    with torch.no_grad():
        old = lattn.RN_EPS[0]
        lattn.RN_EPS[0] = 1e-2
        changed_by_own = not torch.equal(mod(y, x, deltas), out)
        lattn.RN_EPS[0] = old
        changed_by_norms = None
        if norms is not None:
            old_n = norms.RN_EPS[0]
            norms.RN_EPS[0] = 1e-2
            changed_by_norms = not torch.equal(mod(y, x, deltas), out)
            norms.RN_EPS[0] = old_n
    R["eps_seam"] = {"pass": None, "lattn_RN_EPS_is_norms_RN_EPS": (norms is not None and lattn.RN_EPS is norms.RN_EPS),
                     "own_list_changes_output": changed_by_own, "norms_list_changes_output": changed_by_norms,
                     "note": "lattn.py keeps its own RN_EPS; set_rn_eps() in norms.py does not reach it unless model.py wires it (review PR #5)"}

    # speed (informational) ----------------------------------------------------------------------------------------------------------
    def step():
        xs, ys, ds = x.clone().requires_grad_(True), y.clone().requires_grad_(True), [t.clone().requires_grad_(True) for t in deltas]
        (mod(ys, xs, ds) * r).sum().backward()

    step()
    ts = []
    for _ in range(cfg.speed_steps):
        t0 = time.perf_counter()
        step()
        ts.append((time.perf_counter() - t0) * 1000)
    R["speed_cpu"] = {"pass": None, "hardware": f"cpu, {torch.get_num_threads()} threads", "torch": torch.__version__, "tokens": B * T,
                      "k_deltas": k, "ms_per_block_call_median": statistics.median(ts),
                      "scope": "one block's layer attention over k deltas, forward and backward; a model step sums this over blocks 1..L-1"}
    R["overall"] = {"pass": all(R[n]["pass"] for n in GATED), "gated": list(GATED)}
    return R


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", default=None)
    ap.add_argument("--d-model", type=int, default=LattnConfig.d_model)
    ap.add_argument("--n-layer", type=int, default=LattnConfig.n_layer)
    ap.add_argument("--n-heads", type=int, default=LattnConfig.n_heads)
    ap.add_argument("--block", type=int, default=LattnConfig.block, help="block index k (reads k earlier deltas); -1 = deepest")
    ap.add_argument("--batch", type=int, default=LattnConfig.batch)
    ap.add_argument("--seq", type=int, default=LattnConfig.seq)
    ap.add_argument("--seed", type=int, default=LattnConfig.seed)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cfg = LattnConfig(d_model=a.d_model, n_layer=a.n_layer, n_heads=a.n_heads, block=a.block, batch=a.batch, seq=a.seq, seed=a.seed)
    R = run(cfg, a.review, a.threads)
    for name, rr in R.items():
        if name == "overall":
            continue
        tag = {True: "PASS", False: "FAIL", None: "INFO"}[rr["pass"]]
        print(f"{tag:4s} {name:21s} {json.dumps({k: v for k, v in rr.items() if k != 'pass'}, default=str)[:400]}")
    print("LATTN_GATE_PASS" if R["overall"]["pass"] else "LATTN_GATE_FAIL")
    if a.json:
        Path(a.json).write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
    return 0 if R["overall"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
