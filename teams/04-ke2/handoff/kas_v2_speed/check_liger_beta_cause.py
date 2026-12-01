"""Why fold_liger misses TSAI's gradient gate: a test of the cause, not a timing (Team 4, 1 Dec 2026).

check_team6_arms.py finds fold_liger's beta gradient 4.0e-2 (d 768) and 3.2e-2 (d 4096) off KASHead float64, over
TSAI's 3e-2, while fold_cached on the same fold is 6.2e-3 / 5.5e-3. Team 6's vendored Liger
(teams/06-performance/kernels/triton_liger.py) allocates grad_weight = torch.zeros_like(weight), so with a bf16 weight
the weight gradient is stored in bf16, and each token chunk's addmm adds into it in place.

This script isolates that step. It computes the exact float64 dL/dW_fold of the mean CE on the fold (TSAI's shape,
the referee's init-scale parameters), then pushes three versions of it back through the fold to the head parameters:
  exact                                 float64 (the reference)
  rounded to bf16 once                  the cost of bf16 storage alone
  accumulated in bf16 over the chunks   storage in bf16 after every chunk's add, as an addmm into a bf16 grad_weight
and prints each parameter's max |diff| / max |exact|. If the third matches fold_liger's row and the second does not,
the gap comes from accumulating dW in bf16, and an fp32 grad_weight would remove it.

  python -I teams/04-ke2/handoff/kas_v2_speed/check_liger_beta_cause.py --d 768 [--chunks 8] [--out results/x.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lab", type=Path, default=REPO)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--chunks", type=int, default=8, help="token chunks the weight gradient is accumulated over")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    ref = load_module(HERE / "check_determinism.py", "check_determinism")
    ctx = ref.CHECK.load_context(a.lab.resolve(), a.device)
    spec = ref.make_spec(ctx, True, a.d, a.tokens, 2, init_scale=True)
    head = ref._head(spec, ref.FOLD.folded_class(spec["t6"].KASHead), torch.float64)
    head.tok_dropout = 0.0
    h, y = spec["h"].to(ctx.dev), spec["y"].to(ctx.dev)
    n = h.shape[0]
    with torch.no_grad():
        W, b = ref.FOLD.fold_kas_head(head)
        exact = torch.zeros_like(W)
        acc = torch.zeros_like(W, dtype=torch.bfloat16)
        for hc, yc in zip(h.chunk(a.chunks), y.chunk(a.chunks), strict=True):
            g = torch.softmax(hc @ W.T + b, -1)
            g[torch.arange(len(yc), device=g.device), yc] -= 1
            part = (g / n).T @ hc
            exact += part
            acc = (acc.double() + part.to(torch.bfloat16).double()).to(torch.bfloat16)
        del W, b

    def back(dw):
        head.zero_grad(set_to_none=True)
        W2, _ = ref.FOLD.fold_kas_head(head)
        W2.backward(dw)
        return {k: getattr(head, k).grad.clone() for k in ("W_out", "beta", "tok_u", "tok_c")}

    g_exact = back(exact)
    rows = {}
    for name, dw in (
        ("rounded_to_bf16_once", exact.to(torch.bfloat16).double()),
        (f"accumulated_in_bf16_over_{a.chunks}_chunks", acc.double()),
    ):
        g = back(dw)
        rows[name] = {k: float((g[k] - g_exact[k]).abs().max() / g_exact[k].abs().max()) for k in g_exact}
        print(f"d {a.d}, dW {name.replace('_', ' ')}: " + ", ".join(f"{k} {v:.1e}" for k, v in rows[name].items()))
    rep = {
        "what": "fold_liger's beta-gradient gap: exact float64 dW_fold vs bf16 storage once vs bf16 accumulation per chunk",
        "shape": {"V": 131072, "d": a.d, "N": a.tokens, "chunks": a.chunks},
        "parameters": "KASHead init scales (the referee's --init-scale), seed 2",
        "relative_error_of_parameter_gradients": rows,
        "command": f"python -I teams/04-ke2/handoff/kas_v2_speed/check_liger_beta_cause.py --d {a.d} --chunks {a.chunks}",
        "torch": torch.__version__,
    }
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
