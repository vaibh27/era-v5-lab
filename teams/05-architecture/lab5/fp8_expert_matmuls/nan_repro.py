"""Non-finite dW from torchao's tensorwise Float8Linear under torch.compile, when freed GPU memory holds NaN/inf.

Each case runs in a fresh process: optionally fill PyTorch's caching allocator with NaN (or inf) and free it,
then build torchao's tensorwise Float8Linear (fp8_bench.build_linear), run forward + backward at M = 128 and
2,048, and count non-finite entries of y, dx and dW. It also runs the per-tensor weight-gradient GEMM
(e5m2 dY^T x e4m3 x, torch._scaled_mm) on its own.

  python nan_repro.py                 # on one cloud GPU with FP8 support; prints one JSON line per case
  python run_fp8_bench.py --nan-repro --prefix class-c   # writes raw/nan-repro-<prefix>-<stamp>.jsonl

On one cloud GPU (class C, torch 2.14.1+cu130, torchao 0.18.0) one scratch run of this test on 28 Nov gave
24,576 of 393,216 non-finite dW entries for the static compile of the 512 -> 768 linear at M = 128 (NaN and inf
poison alike; eager clean); two runs of this script on 29 Nov gave none in 36 cases (18 each). So it is not
deterministic.
"""

import json
import subprocess
import sys
from pathlib import Path

from fp8_diagnostics import public_diagnostic

CASE = r'''
import sys, json, torch
sys.path.insert(0, sys.argv[5])
import fp8_bench as fb
mode, d_in, d_out, poison = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
torch.backends.cuda.matmul.allow_tf32 = False
torch._dynamo.config.cache_size_limit = 512
dev = torch.device("cuda")
out = {"mode": mode, "d_in": d_in, "d_out": d_out, "poison": poison,
       "gpu": "one cloud GPU", "torch": torch.__version__}
if poison != "none":
    val = float("nan") if poison == "nan" else float("inf")
    junk = [torch.full((n,), val, device=dev) for n in [1 << 20, 1 << 22, 1 << 24, 1 << 26, 1 << 27] for _ in range(3)]
    torch.cuda.synchronize()
    del junk  # the blocks stay in PyTorch's caching allocator, still holding NaN / inf
_, w0, _ = fb.make_inputs(128, d_in, d_out, "gauss", seed=1234, device=dev)
mod, _ = fb.build_linear("fp8_tensor", w0, mode)
for m in (128, 2048):
    x, w, g = fb.make_inputs(m, d_in, d_out, "gauss", seed=1234, device=dev)
    with torch.no_grad():
        next(mod.parameters()).copy_(w)
    step, st = fb.linear_step(mod, x, g)
    step()
    torch.cuda.synchronize()
    out[f"M{m}_nonfinite"] = {k: int((~torch.isfinite(st[k])).sum()) for k in ("y", "dx", "dw")}
    out[f"M{m}_numel_dw"] = st["dw"].numel()
a, bt = fb.gemm_operands("wgrad", x, w, g)
for fa in (False, True):
    y = fb.gemm_calls("fp8_tensor", "wgrad", a, bt, fa)()
    torch.cuda.synchronize()
    out[f"wgrad_gemm_fast_accum_{fa}_nonfinite"] = int((~torch.isfinite(y)).sum())
print("RESULT " + json.dumps(out))
'''

CASES = [(poison, d_in, d_out, mode) for poison in ("none", "nan", "inf")
         for d_in, d_out in ((512, 768), (1536, 3072)) for mode in ("none", "dynamic", "static")]


def main() -> int:
    here = Path(__file__).resolve().parent
    case = here / "_nan_case.py"
    case.write_text(CASE)
    try:
        for poison, d_in, d_out, mode in CASES:
            r = subprocess.run([sys.executable, str(case), mode, str(d_in), str(d_out), poison, str(here)],
                               capture_output=True, text=True)
            res = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
            print(res[0][7:] if res else json.dumps({"mode": mode, "d_in": d_in, "d_out": d_out, "poison": poison,
                                                     "rc": r.returncode, "stderr": public_diagnostic(r.stderr)[-600:]}), flush=True)
    finally:
        case.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
