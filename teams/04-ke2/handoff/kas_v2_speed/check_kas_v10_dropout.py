"""kas_v10 with vocabulary dropout on, as the V4 training step runs it, against KASHead in float64 (Team 4, 3 Dec).

check_team6_arms.py runs every arm with tok_dropout 0, as Team 6's timed loop does (its NOT_COVERED list says so).
Training does not. In the 1(b) pin's V4 step with ce_impl kas_v10 (#1219, models/v4_kas.py _kas_v10_loss) the head is
in training mode with tok_dropout 0.05, and kas_head_ce_multi draws one tok_u row mask per step (effective_tok_u),
shared by the NTP head and the MTP head (weights 1 and 0.3). This script checks that path with the referee's float64
reference and gates, at TSAI's shape:

  mask     one [V, 1] row mask K, drawn as correction_row_dropout draws it: torch.rand < 0.95 on the CUDA generator
           after torch.cuda.manual_seed(--mask-seed); about 5% of the 131,072 rows are dropped. The reference is
           Team 6's KASHead.forward(h, keep=K) in float64, training mode: a dropped row loses its tok_u term and the
           kept rows are scaled by 1 / 0.95
  arms     kas_v10_keep           the bench's kas_v10 setting (#1167): bf16 cells, fp32 accumulation, softcap 15, one
                                  head, K passed as keep
           v4_kas_v10_keep        #1219's V4 step: Config(softcap=None, cell_dtype=bf16), NTP + 0.3 * MTP in one
                                  kas_head_ce_multi call, K passed as keep
           v4_kas_v10_fp32_keep   the same with fp32 cells (#1219's kas_v10_fp32)
           v4_kas_v10_drawn       the call _kas_v10_loss makes: keep=None, so the kernel draws the mask itself after
                                  torch.cuda.manual_seed(--mask-seed); it must give v4_kas_v10_keep's bits exactly,
                                  which shows the drawn mask is K and that both heads share it
           v4_kas_v10_nomask      control: the same call and inputs with tok_dropout 0, against the reference without
                                  a mask, so an error the mask adds shows as a difference from this row
  gates   the referee's: TSAI's loss 1e-4 (per head, each head's own mean CE) and gradients 3e-2 relative (the five
           head parameters and every dL/dh); bit-equal twice under default and deterministic algorithms; the pinned
           kas_v2.py. Here a row also needs zero gradient on every dropped row of tok_u
  effect   how far K moves the float64 reference (NTP head, no softcap: masked vs no mask), so a kernel that ignored
           keep would miss the gate instead of passing it

Two parameter scales: KASHead's init scales (tok_u std 0.0025, where the mask moves the loss by little) and
check_fold.py's stress scale (tok_u std 0.125). The h, y and parameter values are the referee's (--seed 2), so the
no-mask kas_v10 rows of check_team6_arms.py are the same inputs without K; the MTP head's (h, y) come from --seed + 1.

  python teams/04-ke2/handoff/kas_v2_speed/check_kas_v10_dropout.py --widths 768,4096 --tokens 8192 \
         --out teams/04-ke2/handoff/kas_v2_speed/results/kas_v10_dropout_n8192.json

Exit 0 when the dropout checks pass. Rows outside TSAI's gate are listed either way, each beside its no-mask control,
so a miss the control also makes (the kernel's arithmetic at that setting) is not read as a dropout fault.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before CUDA starts: cuBLAS needs it to be deterministic

import argparse
import importlib
import importlib.util
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
P_DROP = 0.05  # KASHead.tok_dropout (teams/06-performance/models/kas_v2.py)
MTP_WEIGHT = 0.3  # V4's MTP weight (teams/06-performance/models/v4_kas.py)
T6 = "teams/06-performance"
FILES = {  # the files under test and the ones that define the setting, hashed into the report
    "kas_v2_py": f"{T6}/models/kas_v2.py",
    "v10_py": f"{T6}/kernels/kas_head/v10.py",
    "common_py": f"{T6}/kernels/kas_head/_common.py",
    "v4_kas_py": f"{T6}/models/v4_kas.py",
}


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ARMS = load_module(HERE / "check_team6_arms.py", "check_team6_arms")
REF, CHECK, PARAMS, GATE = ARMS.REF, ARMS.CHECK, ARMS.PARAMS, ARMS.TSAI_GATE
REPO = ARMS.REPO


def draw_mask(V: int, seed: int) -> torch.Tensor:
    """K: the [V, 1] bool row mask correction_row_dropout draws (torch.rand < 1 - p) on the CUDA generator after
    torch.cuda.manual_seed(seed), the draw kas_head_ce_multi makes with keep=None in training."""
    torch.cuda.manual_seed(seed)
    return torch.rand((V, 1), device="cuda") < 1.0 - P_DROP


# ------------------------------------------------------------------ the float64 reference


def reference_fp64(spec, cap, chunk, keep):
    """Team 6's KASHead in float64, training mode, tok_dropout P_DROP with the row mask keep (None: no mask, the
    referee's reference), (softcapped) mean CE accumulated over token chunks."""
    if keep is None:
        return ARMS.reference_fp64(spec, cap, chunk)
    head = REF._head(spec, spec["t6"].KASHead, torch.float64)  # train() mode
    head.tok_dropout = P_DROP
    dev = spec["device"]
    k = keep.to(dev)
    h = spec["h"].to(device=dev, dtype=torch.float64).clone().requires_grad_(True)
    y = spec["y"].to(dev)
    n = h.shape[0]
    total = torch.zeros((), dtype=torch.float64, device=dev)
    for s in range(0, n, chunk):
        z = ARMS.softcap(head(h[s : s + chunk], keep=k), cap)
        part = F.cross_entropy(z, y[s : s + chunk], reduction="sum") / n
        part.backward()
        total += part.detach()
    grads = {name: getattr(head, name).grad.detach().cpu().double().numpy() for name in PARAMS}
    grads["h"] = h.grad.detach().cpu().double().numpy()
    del head, h
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return float(total), grads


def reference_pairs(spec, pairs, cap, chunk, keep):
    """sum_k w_k * CE_k in float64 over [(h_k, y_k, w_k)]: the weighted loss, its gradients (parameters summed,
    dL/dh_k = w_k * the head's own), each head's own mean CE, and the first head's unweighted gradients."""
    heads, grads, first = [], {}, None
    for i, (h, y, w) in enumerate(pairs):
        loss, g = reference_fp64(dict(spec, h=h, y=y), cap, chunk, keep)
        heads.append(loss)
        for name in PARAMS:
            grads[name] = grads.get(name, 0) + w * g[name]
        grads["h" if i == 0 else f"h_mtp{i}"] = w * g["h"]
        first = g if i == 0 else first
    return sum(w * x for x, (_, _, w) in zip(heads, pairs, strict=True)), grads, heads, first


def masked_chunking_check(spec, keep, chunk, n=256):
    """R1 for the masked reference: chunked equals one piece (same function, chunk = n) at a small n."""
    small = dict(spec, h=spec["h"][:n], y=spec["y"][:n])
    l1, g1 = reference_fp64(small, None, n, keep)
    l2, g2 = reference_fp64(small, None, min(chunk, n // 4), keep)
    worst = max(CHECK.rel_tensor_max(g2[k], g1[k]) for k in g1)
    return {"n": n, "loss_abs": abs(l1 - l2), "grad_rel_max": worst, "pass": abs(l1 - l2) <= 1e-12 and worst <= 1e-10}


# ------------------------------------------------------------------ the kernel


def arm_head(spec, p_drop=P_DROP):
    """Team 6's KASHead in fp32 with the referee's values, on CUDA, training mode, tok_dropout p_drop."""
    head = REF._head(spec, spec["t6"].KASHead, torch.float32)
    head.tok_dropout = p_drop
    return head


def arm_once(v10, head, pairs, cfg, keep, mask_seed):
    """One forward + backward of kas_head_ce_multi: the loss, every gradient, and each head's own mean CE."""
    hs = [h.to(device="cuda", dtype=torch.float32).clone().requires_grad_(True) for h, _, _ in pairs]
    for name in PARAMS:
        getattr(head, name).grad = None
    per = []
    torch.cuda.manual_seed(mask_seed)  # the drawn arm's mask; the keep arms draw nothing
    loss = v10.kas_head_ce_multi(
        head,
        [(hk, y.to("cuda"), w) for hk, (_, y, w) in zip(hs, pairs, strict=True)],
        keep=keep,
        cfg=cfg,
        head_losses=per,
    )
    loss.backward()
    out = {"loss": loss.detach().cpu()}
    out.update({name: getattr(head, name).grad.detach().cpu() for name in PARAMS})
    for i, hk in enumerate(hs):
        out["h" if i == 0 else f"h_mtp{i}"] = hk.grad.detach().cpu()
    return out, [v / w for v, (_, _, w) in zip(per, pairs, strict=True)]


def twice(v10, head, pairs, cfg, keep, mask_seed, deterministic):
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r1, heads = arm_once(v10, head, pairs, cfg, keep, mask_seed)
            r2, _ = arm_once(v10, head, pairs, cfg, keep, mask_seed)
    finally:
        torch.use_deterministic_algorithms(prev)
    differ = sorted(k for k in r1 if not torch.equal(r1[k], r2[k]))
    return r1, heads, differ


def check_arm(v10, spec, arm, pairs, cfg, keep, mask_seed, ref, dropped, same_as=None, p_drop=P_DROP):
    """One arm against its float64 reference. p_drop 0 is the no-mask control: the same call and inputs with
    tok_dropout 0, against the reference without a mask; it has no dropped rows."""
    head = arm_head(spec, p_drop)
    dropped = dropped if p_drop > 0 else None
    r1, heads, differ_default = twice(v10, head, pairs, cfg, keep, mask_seed, False)
    _, _, differ_determ = twice(v10, head, pairs, cfg, keep, mask_seed, True)
    ref_loss, ref_g, ref_heads, _ = ref
    per = [abs(a - b) for a, b in zip(heads, ref_heads, strict=True)]
    tensors = list(PARAMS) + ["h"] + [f"h_mtp{i}" for i in range(1, len(pairs))]
    grad_rel = {k: CHECK.rel_tensor_max(r1[k].double().numpy(), ref_g[k]) for k in tensors}
    worst = max(grad_rel.values())
    drop_arm = None if dropped is None else float(r1["tok_u"][dropped].abs().max())
    drop_ref = None if dropped is None else float(abs(ref_g["tok_u"][dropped.numpy()]).max())
    if keep is not None:
        mask = "K passed as keep"
    elif p_drop > 0:
        mask = "kernel draws it (keep=None, training)"
    else:
        mask = "none: control, tok_dropout 0"
    row = {
        "arm": arm,
        "d": spec["width"],
        "scale": spec["scale"],
        "softcap": cfg.softcap,
        "cell_dtype": str(cfg.cell_dtype).replace("torch.", ""),
        "heads": len(pairs),
        "weights": [w for _, _, w in pairs],
        "mask": mask,
        "loss": float(r1["loss"]),
        "loss_sum_abs_vs_fp64_info": abs(float(r1["loss"]) - ref_loss),
        "head_loss_abs_vs_fp64": per,
        "loss_gate_value": max(per),
        "loss_gate_pass": max(per) <= GATE["loss_abs"],
        "grad_rel_vs_fp64": grad_rel,
        "grad_rel_max": worst,
        "tsai_gate_pass": max(per) <= GATE["loss_abs"] and worst <= GATE["grad_rel"],
        "dropped_rows_tok_u_grad_max_abs": drop_arm,
        "dropped_rows_tok_u_grad_max_abs_fp64": drop_ref,
        "dropped_rows_zero": None if dropped is None else drop_arm == 0.0,
        "bit_equal_default": not differ_default,
        "bit_equal_deterministic": not differ_determ,
        "tensors_that_differ": {"default": differ_default, "deterministic": differ_determ},
    }
    ok = row["tsai_gate_pass"] and row["dropped_rows_zero"] is not False and not differ_default and not differ_determ
    if same_as is not None:
        row["bitwise_equal_to"] = {
            "arm": same_as[0],
            "equal": all(torch.equal(r1[k], same_as[1][k]) for k in r1),
        }
        ok = ok and row["bitwise_equal_to"]["equal"]
    row["counts_in_table"] = bool(ok)
    del head
    torch.cuda.empty_cache()
    return row, r1


# ------------------------------------------------------------------ report


def dropout_verdict(rows, r1, pin_matches):
    """The dropout checks over all rows, and TSAI's gate misses, each beside its no-mask control (same scale and d):
    a miss the control also makes is the kernel's arithmetic at that setting, not the mask."""
    masked = [r for r in rows if r["dropped_rows_zero"] is not None]
    control = {(r["scale"], r["d"]): r for r in rows if r["dropped_rows_zero"] is None}
    misses = []
    for r in rows:
        if not r["tsai_gate_pass"]:
            c = control[(r["scale"], r["d"])]
            misses.append(
                {
                    "row": f"{r['arm']} {r['scale']} d{r['d']}",
                    "head_loss_abs_vs_fp64": r["head_loss_abs_vs_fp64"],
                    "grad_rel_max": r["grad_rel_max"],
                    "no_mask_control": {
                        "head_loss_abs_vs_fp64": c["head_loss_abs_vs_fp64"],
                        "grad_rel_max": c["grad_rel_max"],
                        "within_gate": c["tsai_gate_pass"],
                    },
                    "is_the_control": r is c,
                    "caused_by_the_mask": r is not c and c["tsai_gate_pass"],
                }
            )
    checks = {
        "dropped_rows_get_zero_gradient": all(r["dropped_rows_zero"] for r in masked),
        "reference_dropped_rows_zero": all(r["dropped_rows_tok_u_grad_max_abs_fp64"] == 0.0 for r in masked),
        "kernel_draw_is_K_shared_by_both_heads": all(
            r["bitwise_equal_to"]["equal"] for r in rows if "bitwise_equal_to" in r
        ),
        "bit_equal_twice_default_and_deterministic": all(
            r["bit_equal_default"] and r["bit_equal_deterministic"] for r in rows
        ),
        "no_gate_miss_caused_by_the_mask": not any(m["caused_by_the_mask"] for m in misses),
        "masked_reference_chunking": all(v["pass"] for v in r1.values()),
        "pinned_kas_v2": pin_matches,
    }
    return {**checks, "pass": all(checks.values())}, misses


def mtp_pair(spec, seed):
    """The MTP head's (h, y): drawn as make_spec draws the NTP head's, from seed + 1."""
    g = torch.Generator().manual_seed(seed + 1)
    h = torch.randn(spec["h"].shape, generator=g, dtype=torch.float64)
    y = torch.randint(0, spec["shape"]["V"], spec["y"].shape, generator=g)
    return h, y


def row_line(r) -> str:
    heads = " / ".join(f"{x:.1e}" for x in r["head_loss_abs_vs_fp64"])
    verdict = "PASS" if r["tsai_gate_pass"] else "FAIL"
    extra = ""
    if "bitwise_equal_to" in r:
        same = r["bitwise_equal_to"]
        extra = f"; = {same['arm']} bitwise: {'yes' if same['equal'] else 'NO'}"
    drop = r["dropped_rows_tok_u_grad_max_abs"]
    drop = "-" if drop is None else f"{drop:.1e}"
    return (
        f"{r['arm']:<22} {r['scale']:<6} {r['d']:<5} {heads:<17} {r['grad_rel_max']:.2e}  "
        f"{drop:<8} {'Y' if r['bit_equal_default'] else 'N'}  "
        f"{'Y' if r['bit_equal_deterministic'] else 'N'}  {verdict}{extra}; counts: "
        f"{'yes' if r['counts_in_table'] else 'no'}"
    )


HEADER = (
    f"{'arm':<22} {'scale':<6} {'d':<5} {'loss abs (heads)':<17} {'grad rel':<10}"
    f"{'drop grad':<9} {'bit-eq':<3} {'det':<3} TSAI gate"
)


def run(a) -> dict:
    t0 = time.time()
    lab = a.lab.resolve()
    sys.path.insert(0, str(lab / T6))
    v10 = importlib.import_module("kernels.kas_head.v10")
    ctx = CHECK.load_context(lab, "cuda")
    widths = [int(w) for w in a.widths.split(",")]
    scales = [s for s in a.scales.split(",") if s]
    rows, effects, r1, mask_info, log = [], {}, {}, {}, []
    for scale in scales:
        for d in widths:
            spec = REF.make_spec(ctx, True, d, a.tokens, a.seed, init_scale=(scale == "init"))
            spec["scale"] = scale
            V = spec["shape"]["V"]
            keep = draw_mask(V, a.mask_seed)
            dropped = ~keep.reshape(-1).cpu()
            h2, y2 = mtp_pair(spec, a.seed)
            one = [(spec["h"], spec["y"], 1.0)]
            v4 = [*one, (h2, y2, MTP_WEIGHT)]
            mask_info.update(
                seed=a.mask_seed,
                V=V,
                rows_dropped=int(dropped.sum()),
                p=P_DROP,
                drawn_as="torch.cuda.manual_seed(seed); torch.rand((V, 1), device='cuda') < 1 - p, as "
                "correction_row_dropout draws it",
            )
            mask_info.setdefault("targets_on_dropped_rows_ntp_mtp", {})[f"{scale}_d{d}"] = [
                int(dropped[y].sum()) for y in (spec["y"], y2)
            ]
            t = time.time()
            ref_cap = reference_pairs(spec, one, a.softcap, a.ref_chunk, keep)
            ref_v4 = reference_pairs(spec, v4, None, a.ref_chunk, keep)
            ref_v4_nomask = reference_pairs(spec, v4, None, a.ref_chunk, None)
            r1[f"{scale}_d{d}"] = masked_chunking_check(spec, keep, a.ref_chunk)
            log.append(
                f"{scale} d={d} float64 references with K: softcap {a.softcap} {ref_cap[0]:.12f}; V4 NTP + "
                f"{MTP_WEIGHT} MTP {ref_v4[0]:.12f} (heads {ref_v4[2][0]:.12f}, {ref_v4[2][1]:.12f}); the same "
                f"without K {ref_v4_nomask[0]:.12f} ({time.time() - t:.1f} s)"
            )
            print(log[-1], flush=True)
            masked_g, nomask_g = ref_v4[3], ref_v4_nomask[3]
            effects[f"{scale}_d{d}"] = {
                "loss_abs": abs(ref_v4[2][0] - ref_v4_nomask[2][0]),
                "grad_rel": {k: CHECK.rel_tensor_max(nomask_g[k], masked_g[k]) for k in masked_g},
                "what": "NTP head, no softcap, float64: K vs no mask; the size of the error a kernel that ignored "
                "keep would make",
            }
            bf16 = v10.Config(softcap=None, cell_dtype=torch.bfloat16)  # models/v4_kas.py _kas_v10_loss, kas_v10
            fp32 = v10.Config(softcap=None, cell_dtype=torch.float32)  # ... and kas_v10_fp32
            plan = [  # arm, (h, y, w) pairs, Config, keep, reference, bitwise-equal-to arm, tok_dropout
                ("kas_v10_keep", one, v10.Config(softcap=a.softcap), keep, ref_cap, None, P_DROP),
                ("v4_kas_v10_keep", v4, bf16, keep, ref_v4, None, P_DROP),
                ("v4_kas_v10_fp32_keep", v4, fp32, keep, ref_v4, None, P_DROP),
                ("v4_kas_v10_drawn", v4, bf16, None, ref_v4, "v4_kas_v10_keep", P_DROP),
                ("v4_kas_v10_nomask", v4, bf16, None, ref_v4_nomask, None, 0.0),
            ]
            outs = {}
            for arm, pairs, cfg, k, ref, same, p in plan:
                t = time.time()
                same_as = (same, outs[same]) if same else None
                row, out = check_arm(v10, spec, arm, pairs, cfg, k, a.mask_seed, ref, dropped, same_as, p)
                outs[arm] = out
                row["seconds"] = round(time.time() - t, 1)
                rows.append(row)
                print(row_line(row), flush=True)
            del outs, ref_cap, ref_v4, ref_v4_nomask, masked_g, nomask_g
            torch.cuda.empty_cache()
    pin = CHECK.PINNED_TEAM6_SHA256
    shas = {k: ARMS.sha256_lf(lab / p) for k, p in FILES.items()}
    ARMS.apply_pin(rows, shas["kas_v2_py"] == pin)
    verdict, misses = dropout_verdict(rows, r1, shas["kas_v2_py"] == pin)
    rep = {
        "what": "kas_v10 with vocabulary dropout on (training mode, one tok_u row mask per step shared by NTP and MTP, "
        "as #1219's V4 step), against Team 6's KASHead in float64 with the same mask",
        "provenance": {
            "lab_commit": a.lab_commit or CHECK.git_head(lab),
            "files_sha256_lf": {p: shas[k] for k, p in FILES.items()},
            "team4_pinned_kas_v2_sha256": pin,
            "pin_matches": shas["kas_v2_py"] == pin,
            "check_kas_v10_dropout_py_sha256_lf": ARMS.sha256_lf(Path(__file__)),
            "check_team6_arms_py_sha256_lf": ARMS.sha256_lf(HERE / "check_team6_arms.py"),
            "check_determinism_py_sha256_lf": ARMS.sha256_lf(HERE / "check_determinism.py"),
            "command": "python teams/04-ke2/handoff/kas_v2_speed/check_kas_v10_dropout.py "
            f"--widths {a.widths} --tokens {a.tokens} --scales {a.scales} --seed {a.seed} --mask-seed {a.mask_seed}",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": ARMS._triton_version(),
            "device": "one CUDA GPU",
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
        "shape": {"V": 131072, "d": widths, "N": a.tokens, "mtp": f"NTP + {MTP_WEIGHT} x MTP (V4)"},
        "parameters": {"init": "KASHead init scales", "stress": "check_fold.py stress scale"},
        "mask": mask_info,
        "reference": "Team 6's KASHead.forward(h, keep=K) in float64, training mode, tok_dropout 0.05, mean CE over "
        f"token chunks of {a.ref_chunk}; softcap {a.softcap} for kas_v10_keep, none for the V4 arms",
        "gates": {
            "tsai": GATE,
            "loss": "per head: each head's own mean CE within 1e-4 (TSAI, 1 Dec); the weighted sum is information",
            "dropped_rows": "every dropped row of tok_u has gradient exactly 0 in the arm",
            "drawn": "v4_kas_v10_drawn gives v4_kas_v10_keep's loss and gradients bit for bit",
        },
        "R1_masked_reference_chunked_equals_one_piece": r1,
        "mask_effect_on_reference": effects,
        "rows": rows,
        "counting_rule": "a row counts if it is within TSAI's gate, gives zero gradient on every dropped tok_u row, is "
        "bit-equal twice under default and deterministic algorithms, ran on the pinned kas_v2.py, and (drawn) equals "
        "the keep arm bit for bit",
        "not_covered": [
            "parameters at two synthetic scales (init and stress), not trained values",
            "one mask (--mask-seed); the kernel's draw is checked against it, not other seeds",
            "the head and loss only: the V4 body and the optimizer step are not run (V4 needs fla)",
            "nothing timed: ms and peak memory are Team 6's measurements",
        ],
        "count": sorted({f"{r['arm']} {r['scale']} d{r['d']}" for r in rows if r["counts_in_table"]}),
        "dropout_verdict": verdict,
        "tsai_gate_every_row": not misses,
        "tsai_gate_misses": misses,
        "pass": verdict["pass"],
        "pass_means": "the dropout checks (dropout_verdict); tsai_gate_every_row says whether every row, the no-mask "
        "control included, is within TSAI's gate",
        "seconds": round(time.time() - t0, 1),
    }
    rep["log"] = log
    return rep


def markdown(rep) -> str:
    out = [
        "# kas_v10 with vocabulary dropout on, against KASHead in float64",
        "",
        f"Lab commit `{rep['provenance']['lab_commit']}`; V {rep['shape']['V']}, N {rep['shape']['N']}, "
        f"d {rep['shape']['d']}; {rep['shape']['mtp']}; mask seed {rep['mask']['seed']}, "
        f"{rep['mask']['rows_dropped']} of {rep['mask']['V']} rows dropped (p {rep['mask']['p']}); "
        f"torch {rep['environment']['torch']}, triton {rep['environment']['triton']}, one CUDA GPU.",
        "",
        "| arm | scale | d | cells | softcap | loss abs vs fp64 (per head) | grad rel (max) | dropped-row tok_u grad "
        "| bit-equal (default, det.) | TSAI gate | counts |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rep["rows"]:
        heads = " / ".join(f"{x:.1e}" for x in r["head_loss_abs_vs_fp64"])
        gate = "PASS" if r["tsai_gate_pass"] else "**FAIL**"
        if "bitwise_equal_to" in r:
            same = r["bitwise_equal_to"]
            gate += f"; = `{same['arm']}` bit for bit: {'yes' if same['equal'] else 'no'}"
        drop = r["dropped_rows_tok_u_grad_max_abs"]
        drop = "- (no mask)" if drop is None else f"{drop:.1e}"
        out.append(
            f"| `{r['arm']}` | {r['scale']} | {r['d']} | {r['cell_dtype']} | {r['softcap'] or '-'} | {heads} | "
            f"{r['grad_rel_max']:.2e} | {drop} | "
            f"{'yes' if r['bit_equal_default'] else 'no'}, {'yes' if r['bit_equal_deterministic'] else 'no'} | "
            f"{gate} | {'yes' if r['counts_in_table'] else 'no'} |"
        )
    out += ["", "How far the mask moves the float64 reference (NTP head, no softcap, K vs no mask):", ""]
    out += ["| scale, d | loss abs | tok_u grad rel | tok_c grad rel | dL/dh rel |", "|---|---|---|---|---|"]
    for k, e in rep["mask_effect_on_reference"].items():
        g = e["grad_rel"]
        out.append(f"| {k} | {e['loss_abs']:.2e} | {g['tok_u']:.2e} | {g['tok_c']:.2e} | {g['h']:.2e} |")
    out += ["", *(f"- {x}" for x in verdict_lines(rep))]
    return "\n".join(out) + "\n"


def verdict_lines(rep) -> list[str]:
    v = rep["dropout_verdict"]
    failed = [k for k, ok in v.items() if k != "pass" and not ok]
    lines = [
        f"Dropout checks: {'PASS' if v['pass'] else 'FAIL'} (dropped rows get zero gradient, the kernel's own draw is "
        "K and both heads share it, bit-equal twice, no gate miss the no-mask control does not also make)"
        + (f"; failed: {', '.join(failed)}" if failed else ""),
        f"TSAI's gate: {len(rep['rows']) - len(rep['tsai_gate_misses'])} of {len(rep['rows'])} rows within; "
        f"{len(rep['count'])} rows count",
    ]
    for m in rep["tsai_gate_misses"]:
        heads = " / ".join(f"{x:.1e}" for x in m["head_loss_abs_vs_fp64"])
        if m["is_the_control"]:
            lines.append(f"  miss: {m['row']} (the no-mask control), loss per head {heads}: no mask in this row")
            continue
        c = m["no_mask_control"]
        cheads = " / ".join(f"{x:.1e}" for x in c["head_loss_abs_vs_fp64"])
        cause = "the mask" if m["caused_by_the_mask"] else "not the mask"
        lines.append(
            f"  miss: {m['row']}, loss per head {heads} (no-mask control {cheads}, "
            f"{'within' if c['within_gate'] else 'also misses'}): {cause}"
        )
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lab", type=Path, default=REPO)
    ap.add_argument("--lab-commit", default=None, help="for a copy without .git")
    ap.add_argument("--widths", default="768,4096")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--scales", default="init,stress", help="init (KASHead's init scales) and/or stress")
    ap.add_argument("--softcap", type=float, default=15.0, help="for kas_v10_keep, as Team 6's bench")
    ap.add_argument("--ref-chunk", type=int, default=512, help="tokens per chunk of the float64 reference")
    ap.add_argument("--seed", type=int, default=2, help="the referee's h, y and parameter values")
    ap.add_argument("--mask-seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required (kas_v10 is a Triton kernel)")
    rep = run(a)
    lines = [HEADER, *(row_line(r) for r in rep["rows"]), *verdict_lines(rep), f"({rep['seconds']} s)"]
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
        a.out.with_suffix(".md").write_text(markdown(rep), encoding="utf-8", newline="\n")
        a.out.with_suffix(".log").write_text("\n".join(rep["log"] + lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
