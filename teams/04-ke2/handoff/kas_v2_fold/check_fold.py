"""Check that the folded KAS v2 head (kas_fold.py) is exact: Lab 5 design task 5, step 1 (#856).

The fold must give the same logits, gradients and loss as Team 6's KASHead (teams/06-performance/models/kas_v2.py),
and so as the #765 contract, under the same vocabulary-dropout mask.

  P0 pinned hash    Team 6's kas_v2.py equals the pin in ../kas_v2_team6/check_team6_kas_head.py; if not, STALE
  A1 logits         the folded head (eval) on the #765 fixture vs logits            float64 1e-10, float32 1e-5 of row max
  A2 dropout        the folded head (train, the fixture's keep) vs logits_dropped   same tolerances
  A3 mask draws     one torch.rand of shape (V, 1) per training forward, none in eval
  A4 dropped rows   a derived mask that drops 10 of the 48 rows, vs the README equations                  [derived]
  A5 passed keep    the fixture's keep passed in, fold(keep=...), vs logits_dropped                     float64 1e-10
  A6 both paths     the A4 mask passed in vs the same mask drawn: logits and gradients equal, no draw when a mask
                    is passed, and the mask ignored in eval        float64 1e-10, float32 1e-5 (Team 5's ask, 30 Nov)
  D1 gradients      the five parameter gradients and dL/dh vs autograd of the README equations, eval and train
                    (train uses the A4 mask)                    float64 1e-10, float32 1e-5 of each tensor's max [derived]
  B1 logits         vs Team 6's KASHead with the same parameters and mask, eval and train
  B2 gradients      vs Team 6's KASHead, train
  B3 state_dict     each head's state_dict loads into the other with strict=True (into heads that start from other
                    values); every tensor is then equal, and the logits agree, so checkpoints load either way
  S1 after steps    two SGD steps on KASHead and the folded head from the same parameters, loss and mask: after
                    each, parameters and logits (eval and train) agree in float64, and the folded logits moved with
                    the step, so the fold keeps nothing between steps
  M1 shared fold    inside head.shared_fold(): the main-head and MTP-head forwards vs two separate folds of the same
                    mask, eval and train                                            float64 1e-10, float32 1e-5 of row max
  M2 gradients      CE(main) + 0.3 CE(MTP) through the shared fold vs two separate folds, and vs Team 6's KASHead
                    called twice with the same mask: the five parameter gradients and both dL/dh      float64 1e-10, float32 1e-5
  M3 mask draws     one torch.rand for the two forwards inside the block (two outside); none in eval
  M4 fold builds    one fold_kas_head call for the two forwards inside the block (two outside)
  M5 guards         a different keep inside the block raises; a train/eval change inside raises; blocks do not nest;
                    state_dict keys and tensors are the same before, inside and after the block
  M6 fused loss     Team 6's fused CE on the shared (weight, bias) for main and MTP vs KASHead's two losses, float32,
                    at the fused-CE tolerances; one mask draw
  C1 fused loss     Team 6's fused CE (models/linear_ce.py, linear_cross_entropy_fused, 4 chunks) on the fold vs
                    cross-entropy of KASHead's logits: loss and gradients, float32, at the tolerances of Team 6's own
                    correctness/test_ce.py fused pair (1e-5 loss, 1e-4 gradients); 256 tokens, some targets ignored
  C2 mask draws     per forward: the fold with the fused CE draws 1 mask; KASHead under 4-chunk chunked CE draws 4
  T  all ids        with --table: Team 4's p1536 table, d = 256, seeded random parameters, the A4 rule (every id
                    divisible by 5 dropped) on all 131,072 ids: T1 logits and T2 gradients vs KASHead (the float32
                    rows against KASHead's float64 result, with KASHead's own float32 error beside them; T2 float32
                    at 1e-4, the sum over all ids being environment dependent); T3 logits vs the README equations
                    [derived]; T4 the fused loss as in C1
  I  information    values gathered per forward (fold: sum(L) x d; KASHead: sum(L) x N) and W_fold's size

Usage, from the repository root:
  python -I teams/04-ke2/handoff/kas_v2_fold/check_fold.py [--device cpu|cuda] [--table] [--out report.json]

The run ends OVERALL PASS (exit 0), FAIL (exit 1) or STALE (exit 2), as ../kas_v2_team6/check_team6_kas_head.py does.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
T6 = "teams/06-performance/models/kas_v2.py"
LINEAR_CE = "teams/06-performance/models/linear_ce.py"
GRAD_TOL = {"float64": 1e-10, "float32": 1e-5}
# T2, gradients summed over all 131,072 ids in float32, depends on the environment's summation order: 2.9e-6 on torch
# 2.14.1 (the committed records), 1.3e-5 on torch 2.6.0, over 1e-5 on torch 2.9.1 as well (TSAI, #1130). The all-ids
# float32 rows therefore use Team 6's fused-CE gradient tolerance (1e-4, correctness/test_ce.py), the fp32 class of
# TSAI's head-speed task; the fixture rows keep 1e-5. KASHead's own float32 error is recorded beside T2 for scale.
GRAD_TOL_ALL_IDS = {"float64": 1e-10, "float32": 1e-4}
CE_TOL = {
    "loss": 1e-5,
    "gradients": 1e-4,
}  # Team 6 correctness/test_ce.py: @pair("ce.fused", tol=1e-5, grad_tol=1e-4)
CE_CHUNKS, CE_TOKENS, TABLE_D, TABLE_V = 4, 256, 256, 131072
REFERENCES = (
    ("P0_", "pin: PINNED_TEAM6_SHA256 in ../kas_v2_team6/check_team6_kas_head.py"),
    (
        "A4_",
        "derived: the README equations in float64, with a mask that drops 10 of the 48 rows",
    ),
    (
        "D1_",
        "derived: autograd of the README equations in float64 (the fixture has no reference gradients)",
    ),
    ("T3_", "derived: the README equations in float64, on all 131,072 ids"),
    (
        "A6_",
        "the folded head with the same mask drawn by correction_row_dropout (the no-mask path)",
    ),
    ("A", "fixture: the arrays in kas_v2_fixture.npz"),
    ("B", "Team 6's KASHead with the same parameters and mask"),
    (
        "C",
        "cross-entropy of Team 6's KASHead logits, with the same parameters and mask",
    ),
    (
        "T",
        "Team 6's KASHead on all 131,072 ids, with the same parameters and mask (float32 rows: its float64 result)",
    ),
    (
        "S",
        "Team 6's KASHead after the same SGD steps from the same parameters, loss and mask",
    ),
    (
        "M",
        "the folded head with two separate folds of the same mask (one per head call), and Team 6's KASHead called twice",
    ),
    ("I", "information"),
)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CHECK = load_module(
    REPO / "teams/04-ke2/handoff/kas_v2_team6/check_team6_kas_head.py",
    "check_team6_kas_head",
)
FOLD = load_module(HERE / "kas_fold.py", "kas_fold")
PARAMS = CHECK.PARAMS


def reference_of(name: str) -> str:
    return next(label for prefix, label in REFERENCES if name.startswith(prefix))


def make_pair(
    ctx, dtype, rows=None, lengths=None, values=None, width=None, folded_cls=None
):
    """Team 6's KASHead and the folded head, with the same parameters (the fixture's, or ``values``) and buffers.

    folded_cls replaces folded_class(KASHead), for the tests' negative controls."""
    rows = torch.from_numpy(ctx.z["bytes"].copy()) if rows is None else rows
    lengths = torch.from_numpy(ctx.z["lengths"].copy()) if lengths is None else lengths
    width = ctx.z["h"].shape[1] if width is None else width
    pair = []
    for cls in (ctx.t6.KASHead, folded_cls or FOLD.folded_class(ctx.t6.KASHead)):
        head = cls(rows, lengths, width, ctx.codec)
        if dtype == torch.float64:
            head = head.to(torch.float64)
        with torch.no_grad():
            for name in PARAMS:
                getattr(head, name).copy_(
                    torch.as_tensor((values or {}).get(name, ctx.z.get(name)))
                )
        pair.append(head.to(ctx.dev))
    return pair


def state_dict_round_trip(ctx, folded_cls=None) -> dict:
    """B3: load each head's state_dict into the other with strict=True, then compare every tensor and the logits.

    The heads loaded into start from other parameter values, so a load that did nothing would show."""
    z = ctx.z
    source_head, source_fold = make_pair(ctx, torch.float64, folded_cls=folded_cls)
    other = {n: z[n] * 1.5 + 0.1 for n in PARAMS}
    target_head, target_fold = make_pair(
        ctx, torch.float64, values=other, folded_cls=folded_cls
    )
    out = {"keys": list(source_fold.state_dict())}
    for name, target, source in (
        ("fold_loads_kashead", target_fold, source_head),
        ("kashead_loads_fold", target_head, source_fold),
    ):
        try:
            target.load_state_dict(source.state_dict(), strict=True)
            loaded, expected = target.state_dict(), source.state_dict()
            out[name] = list(loaded) == list(expected) and all(
                torch.equal(loaded[k], expected[k]) for k in expected
            )
        except RuntimeError as err:  # strict=True: a missing or unexpected key
            out[name] = False
            out[f"{name}_error"] = str(err).splitlines()[0][:200]
    h = torch.from_numpy(z["h"]).to(ctx.dev)
    for m in (source_head, target_fold, source_fold, target_head):
        m.eval()
    with torch.no_grad():
        out["logits_after_load_float64_abs"] = max(
            float(np.abs(as_np(target_fold(h)) - as_np(source_head(h))).max()),
            float(np.abs(as_np(target_head(h)) - as_np(source_fold(h))).max()),
        )
    return out


def after_optimizer_steps(ctx, keep, steps=2, lr=0.5, folded_cls=None) -> dict:
    """S1: the same SGD steps on KASHead and on the folded head (same parameters, loss and mask), float64.

    After each step: the parameters and the logits (eval, and train with the mask) of the two heads agree, and the
    folded head's logits moved with the step. A fold kept from an earlier step would fail these."""
    z, dev = ctx.z, ctx.dev
    head, folded = make_pair(ctx, torch.float64, folded_cls=folded_cls)
    h = torch.from_numpy(z["h"]).to(dev)
    targets = torch.tensor([(7 * n + 3) % len(z["lengths"]) for n in range(len(h))]).to(
        dev
    )
    opts = [torch.optim.SGD(m.parameters(), lr=lr) for m in (head, folded)]
    worst = {"parameters_rel": 0.0, "logits_eval_abs": 0.0, "logits_train_abs": 0.0}
    moved = float("inf")
    for _ in range(steps):
        folded.eval()
        with torch.no_grad():
            before = as_np(folded(h))
        for m, opt in zip((head, folded), opts):
            m.train()
            opt.zero_grad()
            with CHECK.FixedKeep(keep):
                F.cross_entropy(m(h), targets).backward()
            opt.step()
        params = max(
            CHECK.rel_tensor_max(as_np(getattr(folded, n)), as_np(getattr(head, n)))
            for n in PARAMS
        )
        with torch.no_grad():
            head.eval()
            folded.eval()
            a, b = as_np(head(h)), as_np(folded(h))
            head.train()
            folded.train()
            with CHECK.FixedKeep(keep):
                at, bt = as_np(head(h)), as_np(folded(h))
        worst["parameters_rel"] = max(worst["parameters_rel"], params)
        worst["logits_eval_abs"] = max(
            worst["logits_eval_abs"], float(np.abs(b - a).max())
        )
        worst["logits_train_abs"] = max(
            worst["logits_train_abs"], float(np.abs(bt - at).max())
        )
        moved = min(moved, float(np.abs(b - before).max()))
    worst["fold_logits_moved_by_each_step_abs"] = moved
    return worst


def as_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().double().numpy()


def grads(head, h) -> dict:
    out = {n: as_np(getattr(head, n).grad) for n in PARAMS}
    out["h"] = as_np(h.grad)
    return out


def compare_grads(a: dict, ref: dict) -> dict:
    return {n: CHECK.rel_tensor_max(a[n], ref[n]) for n in ref}


class CountFolds:
    """Counts fold_kas_head calls (the folded class looks the function up in its module at call time)."""

    def __init__(self):
        self.calls = 0

    def __enter__(self):
        self.real = FOLD.fold_kas_head

        def counting(head, keep=None):
            self.calls += 1
            return self.real(head, keep)

        FOLD.fold_kas_head = counting
        return self

    def __exit__(self, *exc):
        FOLD.fold_kas_head = self.real


MTP_WEIGHT = 0.3  # Team 6's v4_kas.py: loss = CE(main) + 0.3 CE(MTP), the same head for both


def shared_fold_vs_separate(ctx, dtype, keep, h_main, h_mtp, y_main, y_mtp):
    """M1 to M4: the two head calls of one step through one shared fold vs two separate folds and vs KASHead.

    Returns logits of both paths, gradients of all three paths, mask draws and fold builds."""
    head, folded = make_pair(ctx, dtype)
    out = {}
    for mode in ("eval", "train"):
        train = mode == "train"
        head.train(train)
        folded.train(train)
        hs = {k: h.to(device=ctx.dev, dtype=dtype).clone().requires_grad_(True) for k, h in
              (("sep_main", h_main), ("sep_mtp", h_mtp), ("shr_main", h_main), ("shr_mtp", h_mtp),
               ("ref_main", h_main), ("ref_mtp", h_mtp))}
        with CHECK.FixedKeep(keep) as sep, CountFolds() as sep_builds:
            a1, a2 = folded(hs["sep_main"]), folded(hs["sep_mtp"])
        with CHECK.FixedKeep(keep) as shr, CountFolds() as shr_builds, folded.shared_fold():
            b1, b2 = folded(hs["shr_main"]), folded(hs["shr_mtp"])
        with CHECK.FixedKeep(keep):
            r1 = head(hs["ref_main"])
        with CHECK.FixedKeep(keep):
            r2 = head(hs["ref_mtp"])
        res = {
            "logits_main": (as_np(a1), as_np(b1)),
            "logits_mtp": (as_np(a2), as_np(b2)),
            "draws": {"separate": [list(c) for c in sep.calls], "shared": [list(c) for c in shr.calls]},
            "builds": {"separate": sep_builds.calls, "shared": shr_builds.calls},
        }
        if train:
            def step_loss(l1, l2):
                return F.cross_entropy(l1, y_main.to(ctx.dev)) + MTP_WEIGHT * F.cross_entropy(l2, y_mtp.to(ctx.dev))

            folded.zero_grad()
            step_loss(a1, a2).backward()
            g_sep = grads(folded, hs["sep_main"])
            g_sep["h_mtp"] = as_np(hs["sep_mtp"].grad)
            folded.zero_grad()
            step_loss(b1, b2).backward()
            g_shr = grads(folded, hs["shr_main"])
            g_shr["h_mtp"] = as_np(hs["shr_mtp"].grad)
            head.zero_grad()
            step_loss(r1, r2).backward()
            g_ref = grads(head, hs["ref_main"])
            g_ref["h_mtp"] = as_np(hs["ref_mtp"].grad)
            res["grads_shared_vs_separate"] = compare_grads(g_shr, g_sep)
            res["grads_shared_vs_kashead"] = compare_grads(g_shr, g_ref)
        out[mode] = res
    return out


def shared_fold_guards(ctx, keep) -> dict:
    """M5: the shared fold refuses a different mask, a mode change and nesting, and leaves the state_dict alone."""
    _, folded = make_pair(ctx, torch.float64)
    folded.train()
    h = torch.from_numpy(ctx.z["h"]).to(ctx.dev)
    keep_t = torch.from_numpy(np.asarray(keep)).to(ctx.dev)
    before = {k: v.clone() for k, v in folded.state_dict().items()}
    out = {}

    def raises(fn):
        try:
            fn()
        except RuntimeError:
            return True
        return False

    with folded.shared_fold(keep_t):
        inside = folded.state_dict()
        out["state_dict_same_inside"] = list(inside) == list(before) and all(
            torch.equal(inside[k], before[k]) for k in before
        )
        out["same_keep_inside_ok"] = not raises(lambda: folded(h, keep=keep_t))
        out["different_keep_inside_raises"] = raises(lambda: folded(h, keep=torch.roll(keep_t, 1)))
        out["nesting_raises"] = raises(lambda: folded.shared_fold().__enter__())
        folded.eval()
        out["mode_change_inside_raises"] = raises(lambda: folded(h))
        folded.train()
    out["shared_state_removed_after"] = "_shared_fold" not in folded.__dict__
    after = folded.state_dict()
    out["state_dict_same_after"] = list(after) == list(before) and all(
        torch.equal(after[k], before[k]) for k in before
    )
    out["pass"] = all(v for k, v in out.items() if k != "pass")
    return out


def shared_fused_vs_kashead(lce, head, folded, h_main, h_mtp, y_main, y_mtp, keep, chunks):
    """M6: Team 6's fused CE for main and MTP on one shared (weight, bias) vs KASHead's two losses; mask draws."""
    h1, h2 = (h.detach().clone().requires_grad_(True) for h in (h_main, h_mtp))
    h3, h4 = (h.detach().clone().requires_grad_(True) for h in (h_main, h_mtp))
    with CHECK.FixedKeep(keep):
        l1 = F.cross_entropy(head(h1), y_main, ignore_index=-100)
    with CHECK.FixedKeep(keep):
        l2 = F.cross_entropy(head(h2), y_mtp, ignore_index=-100)
    loss_ref = l1 + MTP_WEIGHT * l2
    with CHECK.FixedKeep(keep) as drawn, CountFolds() as builds, folded.shared_fold() as (weight, bias):
        loss = lce.linear_cross_entropy_fused(h3, weight, y_main, bias=bias, chunks=chunks, ignore_index=-100)
        loss = loss + MTP_WEIGHT * lce.linear_cross_entropy_fused(
            h4, weight, y_mtp, bias=bias, chunks=chunks, ignore_index=-100
        )
    head.zero_grad()
    folded.zero_grad()
    loss_ref.backward()
    loss.backward()
    g_ref = grads(head, h1)
    g_ref["h_mtp"] = as_np(h2.grad)
    g = grads(folded, h3)
    g["h_mtp"] = as_np(h4.grad)
    rel_loss = abs(float(loss.detach()) - float(loss_ref.detach())) / abs(float(loss_ref.detach()))
    return rel_loss, compare_grads(g, g_ref), len(drawn.calls), builds.calls


def fused_vs_kashead(lce, head, folded, h0, y, keep, chunks):
    """Loss and gradients: Team 6's fused CE on the fold vs F.cross_entropy of KASHead's logits; mask draws."""
    h1, h2 = (h0.detach().clone().requires_grad_(True) for _ in range(2))
    with CHECK.FixedKeep(keep):
        loss_ref = F.cross_entropy(head(h1), y, ignore_index=-100)
    with CHECK.FixedKeep(keep) as drawn:
        weight, bias = folded.fold()
        loss = lce.linear_cross_entropy_fused(
            h2, weight, y, bias=bias, chunks=chunks, ignore_index=-100
        )
    loss_ref.backward()
    loss.backward()
    with (
        CHECK.FixedKeep(keep) as chunked,
        torch.no_grad(),
    ):  # Team 6's chunked CE calls the head once per chunk
        for hc in h1.detach().chunk(chunks):
            head(hc)
    loss, loss_ref = float(loss.detach()), float(loss_ref.detach())
    rel_loss = abs(loss - loss_ref) / abs(loss_ref)
    return (
        rel_loss,
        compare_grads(grads(folded, h2), grads(head, h1)),
        len(drawn.calls),
        len(chunked.calls),
    )


def run(
    lab: Path, device: str = "cpu", table: bool = False, lab_commit: str = ""
) -> dict:
    t0 = time.time()
    torch.manual_seed(0)
    ctx = CHECK.load_context(lab, device)
    z, meta, dev = ctx.z, ctx.meta, ctx.dev
    tol64 = meta["tolerances"]["float64_abs"]
    tol32 = meta["tolerances"]["float32_rel_to_row_max"]
    V, N = len(z["lengths"]), z["h"].shape[0]
    lce = load_module(ctx.lab / LINEAR_CE, "team6_linear_ce")
    command = (
        "python -I teams/04-ke2/handoff/kas_v2_fold/check_fold.py --device %s%s"
        % (
            device,
            " --table" if table else "",
        )
    )
    rep = {
        "what": "the folded KAS v2 head (kas_fold.py) against Team 6's KASHead and Team 4's KAS V2 fixture (#765)",
        "provenance": {
            "lab_commit": lab_commit or CHECK.git_head(ctx.lab),
            "kas_fold_py_sha256_lf": CHECK.sha256_text(HERE / "kas_fold.py"),
            "team6_kas_v2_py_sha256_lf": CHECK.sha256_text(ctx.lab / T6),
            "team6_kas_v2_py_pinned_sha256": CHECK.PINNED_TEAM6_SHA256,
            "team6_linear_ce_py_sha256_lf": CHECK.sha256_text(ctx.lab / LINEAR_CE),
            "fixture_npz_sha256": meta["npz_sha256"],
            "command": command,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": device,
        },
        "tolerances": {
            "float64_abs": tol64,
            "float32_rel_to_row_max": tol32,
            "gradients_rel_to_tensor_max": GRAD_TOL,
            "fused_ce": CE_TOL,
        },
        "checks": {},
    }
    C = {}

    def record(name, value, limit, ok=None):
        C[name] = {
            "value": value,
            "limit": limit,
            "pass": bool(value <= limit if ok is None else ok),
        }

    def hidden(dtype, grad=False):
        h = torch.from_numpy(z["h"]).to(device=dev, dtype=dtype)
        return h.requires_grad_(True) if grad else h

    dtypes = ((torch.float64, "float64"), (torch.float32, "float32"))
    keep_d = CHECK.derived_keep(V)
    keep_t = torch.from_numpy(keep_d.astype(np.float64))
    M, L = torch.from_numpy(z["M_pos"]), torch.from_numpy(z["lengths"])
    fixture_params = [torch.from_numpy(z[n]) for n in PARAMS]

    # A the folded head on the fixture
    ref_a4 = as_np(
        CHECK.contract_logits(
            torch.from_numpy(z["h"]), M, L, *fixture_params, keep=keep_t
        )
    )
    for dtype, tag in dtypes:
        _, folded = make_pair(ctx, dtype)
        with torch.no_grad():
            folded.eval()
            with CHECK.FixedKeep(np.ones(V)) as in_eval:
                out = as_np(folded(hidden(dtype)))
            folded.train()
            with CHECK.FixedKeep(z["keep"]) as in_train:
                dropped = as_np(folded(hidden(dtype)))
            with CHECK.FixedKeep(keep_d):
                derived = as_np(folded(hidden(dtype)))
        if tag == "float64":
            record(
                "A1_logits_float64_abs", float(np.abs(out - z["logits"]).max()), tol64
            )
            record(
                "A2_logits_dropped_float64_abs",
                float(np.abs(dropped - z["logits_dropped"]).max()),
                tol64,
            )
            C["A3_mask_draws"] = {
                "value": {
                    "train": [list(c) for c in in_train.calls],
                    "eval": [list(c) for c in in_eval.calls],
                },
                "limit": {"train": [[V, 1]], "eval": []},
                "pass": in_train.calls == [(V, 1)] and in_eval.calls == [],
            }
            record(
                "A4_derived_mask_float64_abs",
                float(np.abs(derived - ref_a4).max()),
                tol64,
            )
        else:
            record(
                "A1_logits_float32_rel_to_row_max",
                CHECK.rel_row_max(out, z["logits"]),
                tol32,
            )
            record(
                "A2_logits_dropped_float32_rel_to_row_max",
                CHECK.rel_row_max(dropped, z["logits_dropped"]),
                tol32,
            )
            record(
                "A4_derived_mask_float32_rel_to_row_max",
                CHECK.rel_row_max(derived, ref_a4),
                tol32,
            )

    # A5, A6 a mask passed in, fold(keep=...), vs the mask the fold draws itself: both paths, as Team 5 asked for
    # Team 6's planned keep argument. A passed mask must give the same logits and gradients and draw nothing.
    targets = torch.tensor([(7 * n + 3) % V for n in range(N)])
    keep_pass = torch.from_numpy(keep_d).to(dev)
    for dtype, tag in dtypes:
        _, folded = make_pair(ctx, dtype)
        folded.train()
        h_drawn, h_passed = hidden(dtype, grad=True), hidden(dtype, grad=True)
        with CHECK.FixedKeep(keep_d):
            drawn = folded(h_drawn)
        F.cross_entropy(drawn, targets.to(dev)).backward()
        g_drawn = grads(folded, h_drawn)
        folded.zero_grad()
        with CHECK.FixedKeep(np.ones(V)) as passing:  # records any draw
            passed = folded(h_passed, keep=keep_pass)
        F.cross_entropy(passed, targets.to(dev)).backward()
        worst = compare_grads(grads(folded, h_passed), g_drawn)
        a, b = as_np(drawn), as_np(passed)
        with torch.no_grad():
            folded.eval()
            plain = as_np(folded(hidden(dtype)))
            eval_passed = as_np(folded(hidden(dtype), keep=keep_pass))
            folded.train()
            fixture_keep = as_np(
                folded(hidden(dtype), keep=torch.from_numpy(z["keep"]).to(dev))
            )
        if tag == "float64":
            record(
                "A5_passed_keep_vs_logits_dropped_float64_abs",
                float(np.abs(fixture_keep - z["logits_dropped"]).max()),
                tol64,
            )
            record(
                "A6_passed_mask_vs_drawn_float64_abs", float(np.abs(b - a).max()), tol64
            )
            C["A6_passed_mask_draws"] = {
                "value": [list(c) for c in passing.calls],
                "limit": [],
                "pass": passing.calls == [],
            }
            record(
                "A6_passed_mask_ignored_in_eval_float64_abs",
                float(np.abs(eval_passed - plain).max()),
                tol64,
            )
        else:
            record(
                "A6_passed_mask_vs_drawn_float32_rel_to_row_max",
                CHECK.rel_row_max(b, a),
                tol32,
            )
        C[f"A6_passed_mask_gradients_vs_drawn_{tag}"] = {
            "value": worst,
            "limit": GRAD_TOL[tag],
            "pass": max(worst.values()) <= GRAD_TOL[tag],
        }

    # D1 gradients vs autograd of the README equations
    ref_t = {n: torch.from_numpy(z[n]).clone().requires_grad_(True) for n in PARAMS}
    for mode in ("eval", "train"):
        h_ref = torch.from_numpy(z["h"]).clone().requires_grad_(True)
        for t in ref_t.values():
            t.grad = None
        logits = CHECK.contract_logits(
            h_ref,
            M,
            L,
            *(ref_t[n] for n in PARAMS),
            keep=keep_t if mode == "train" else None,
        )
        F.cross_entropy(logits, targets).backward()
        ref_g = {n: ref_t[n].grad.numpy().copy() for n in PARAMS}
        ref_g["h"] = h_ref.grad.numpy().copy()
        for dtype, tag in dtypes:
            _, folded = make_pair(ctx, dtype)
            folded.train(mode == "train")
            h = hidden(dtype, grad=True)
            with CHECK.FixedKeep(keep_d):
                F.cross_entropy(folded(h), targets.to(dev)).backward()
            worst = compare_grads(grads(folded, h), ref_g)
            C[f"D1_gradients_{mode}_{tag}"] = {
                "value": worst,
                "limit": GRAD_TOL[tag],
                "pass": max(worst.values()) <= GRAD_TOL[tag],
            }

    # B against Team 6's KASHead, same parameters and mask
    for dtype, tag in dtypes:
        head, folded = make_pair(ctx, dtype)
        for mode in ("eval", "train"):
            head.train(mode == "train")
            folded.train(mode == "train")
            h1, h2 = hidden(dtype, grad=True), hidden(dtype, grad=True)
            with CHECK.FixedKeep(keep_d):
                out_head = head(h1)
            with CHECK.FixedKeep(keep_d):
                out_fold = folded(h2)
            a, b = as_np(out_head), as_np(out_fold)
            if tag == "float64":
                record(
                    f"B1_logits_{mode}_float64_abs", float(np.abs(b - a).max()), tol64
                )
            else:
                record(
                    f"B1_logits_{mode}_float32_rel_to_row_max",
                    CHECK.rel_row_max(b, a),
                    tol32,
                )
            if mode == "train":
                F.cross_entropy(out_head, targets.to(dev)).backward()
                F.cross_entropy(out_fold, targets.to(dev)).backward()
                worst = compare_grads(grads(folded, h2), grads(head, h1))
                C[f"B2_gradients_train_{tag}"] = {
                    "value": worst,
                    "limit": GRAD_TOL[tag],
                    "pass": max(worst.values()) <= GRAD_TOL[tag],
                }
    trip = state_dict_round_trip(ctx)
    C["B3_state_dict_round_trip"] = {
        "value": trip,
        "limit": "strict=True both ways, every tensor equal, logits within float64 1e-10",
        "pass": trip["fold_loads_kashead"]
        and trip["kashead_loads_fold"]
        and trip["logits_after_load_float64_abs"] <= tol64,
    }

    # S the fold follows the parameters through optimizer steps: nothing is kept between steps
    step = after_optimizer_steps(ctx, keep_d)
    record(
        "S1_parameters_after_each_step_float64_rel",
        step["parameters_rel"],
        GRAD_TOL["float64"],
    )
    record("S1_logits_after_each_step_eval_float64_abs", step["logits_eval_abs"], tol64)
    record(
        "S1_logits_after_each_step_train_float64_abs", step["logits_train_abs"], tol64
    )
    moved = step["fold_logits_moved_by_each_step_abs"]
    C["S1_fold_logits_moved_by_each_step_abs"] = {
        "value": moved,
        "limit": f"> {1e3 * tol64:g}",
        "pass": moved > 1e3 * tol64,
    }

    # M one fold per step, shared by the main head and the MTP head (TSAI, 30 Nov: fold once, reuse for every depth)
    h_main_t = torch.from_numpy(z["h"])
    h_mtp_t = torch.from_numpy(np.roll(z["h"], 1, axis=0) * 0.5 + 0.1)
    y_mtp = (targets + 5) % V
    for dtype, tag in dtypes:
        m = shared_fold_vs_separate(ctx, dtype, keep_d, h_main_t, h_mtp_t, targets, y_mtp)
        for mode in ("eval", "train"):
            for which in ("main", "mtp"):
                a, b = m[mode][f"logits_{which}"]
                if tag == "float64":
                    record(f"M1_shared_fold_{which}_{mode}_float64_abs", float(np.abs(b - a).max()), tol64)
                else:
                    record(f"M1_shared_fold_{which}_{mode}_float32_rel_to_row_max", CHECK.rel_row_max(b, a), tol32)
            if tag == "float64":
                V1 = [[V, 1]]
                C[f"M3_mask_draws_{mode}"] = {
                    "value": m[mode]["draws"],
                    "limit": {"separate": V1 * 2, "shared": V1} if mode == "train" else {"separate": [], "shared": []},
                    "pass": m[mode]["draws"] == ({"separate": V1 * 2, "shared": V1} if mode == "train"
                                                 else {"separate": [], "shared": []}),
                }
                C[f"M4_fold_builds_{mode}"] = {
                    "value": m[mode]["builds"],
                    "limit": {"separate": 2, "shared": 1},
                    "pass": m[mode]["builds"] == {"separate": 2, "shared": 1},
                }
        for against in ("separate", "kashead"):
            worst = m["train"][f"grads_shared_vs_{against}"]
            C[f"M2_gradients_shared_vs_{against}_{tag}"] = {
                "value": worst,
                "limit": GRAD_TOL[tag],
                "pass": max(worst.values()) <= GRAD_TOL[tag],
            }
    guards = shared_fold_guards(ctx, keep_d)
    C["M5_shared_fold_guards"] = {
        "value": guards,
        "limit": "different keep, mode change and nesting raise; state_dict unchanged before, inside and after",
        "pass": guards["pass"],
    }

    # C the fused loss on the fold vs cross-entropy of KASHead's logits (float32, as Team 6's fused CE accumulates)
    g = torch.Generator().manual_seed(1)
    h0 = torch.randn(CE_TOKENS, z["h"].shape[1], generator=g).to(dev)
    y = torch.randint(0, V, (CE_TOKENS,), generator=g)
    y[::17] = -100
    head, folded = make_pair(ctx, torch.float32)
    head.train()
    folded.train()
    rel_loss, worst, fold_draws, chunk_draws = fused_vs_kashead(
        lce, head, folded, h0, y.to(dev), keep_d, CE_CHUNKS
    )
    record("C1_fused_ce_loss_rel", rel_loss, CE_TOL["loss"])
    record(
        "C1_fused_ce_gradients_rel_to_tensor_max",
        max(worst.values()),
        CE_TOL["gradients"],
    )
    C["C1_fused_ce_gradients_rel_to_tensor_max"]["detail"] = worst
    C["C2_mask_draws_per_forward"] = {
        "value": {
            "fold_with_fused_ce": fold_draws,
            "kashead_with_chunked_ce": chunk_draws,
        },
        "limit": {"fold_with_fused_ce": 1},
        "pass": fold_draws == 1,
    }

    # M6 the fused loss on one shared fold for main and MTP vs KASHead's two losses
    h_mtp0 = torch.randn(CE_TOKENS, z["h"].shape[1], generator=g).to(dev)
    y2 = torch.randint(0, V, (CE_TOKENS,), generator=g)
    y2[::23] = -100
    head, folded = make_pair(ctx, torch.float32)
    head.train()
    folded.train()
    rel_loss, worst, m6_draws, m6_builds = shared_fused_vs_kashead(
        lce, head, folded, h0, h_mtp0, y.to(dev), y2.to(dev), keep_d, CE_CHUNKS
    )
    record("M6_shared_fused_ce_loss_rel", rel_loss, CE_TOL["loss"])
    record("M6_shared_fused_ce_gradients_rel_to_tensor_max", max(worst.values()), CE_TOL["gradients"])
    C["M6_shared_fused_ce_gradients_rel_to_tensor_max"]["detail"] = worst
    C["M6_shared_fused_ce_draws_and_builds"] = {
        "value": {"mask_draws": m6_draws, "fold_builds": m6_builds},
        "limit": {"mask_draws": 1, "fold_builds": 1},
        "pass": m6_draws == 1 and m6_builds == 1,
    }

    # T all 131,072 ids of Team 4's p1536 table
    rows_t, lengths_t = ctx.t6.load_kas_table(TABLE_V)
    sum_l = int(lengths_t.sum())
    if table:
        g = torch.Generator().manual_seed(2)
        d = TABLE_D
        values = {
            "W_out": torch.randn(d, 2048, generator=g, dtype=torch.float64)
            * 2048**-0.5,
            "beta": 1 + 0.25 * torch.randn(33, generator=g, dtype=torch.float64),
            "unigram": torch.randn(TABLE_V, generator=g, dtype=torch.float64),
            "tok_u": torch.randn(TABLE_V, 64, generator=g, dtype=torch.float64)
            * 64**-0.5,
            "tok_c": torch.randn(64, d, generator=g, dtype=torch.float64) * d**-0.5,
        }
        h_t = torch.randn(N, d, generator=g, dtype=torch.float64)
        y_t = torch.randint(0, TABLE_V, (N,), generator=g)
        keep_all = CHECK.derived_keep(TABLE_V)
        out64 = None
        for dtype, tag in dtypes:
            head, folded = make_pair(ctx, dtype, rows_t, lengths_t, values, width=d)
            head.train()
            folded.train()
            h1, h2 = (
                h_t.clone().to(device=dev, dtype=dtype).requires_grad_(True)
                for _ in range(2)
            )
            with CHECK.FixedKeep(keep_all):
                out_head = head(h1)
            with CHECK.FixedKeep(keep_all):
                out_fold = folded(h2)
            a, b = as_np(out_head), as_np(out_fold)
            F.cross_entropy(out_head, y_t.to(dev)).backward()
            F.cross_entropy(out_fold, y_t.to(dev)).backward()
            g_head, g_fold = grads(head, h1), grads(folded, h2)
            if tag == "float64":
                # KASHead in float64 is the reference for the float32 rows: each float32 error is then the fold's own,
                # not the sum of two float32 errors (the sums over 131,072 ids in beta and W_out are the largest)
                out64, head64, g_head64 = b, a, g_head
                record(
                    "T1_logits_all_ids_float64_abs", float(np.abs(b - a).max()), tol64
                )
                worst = compare_grads(g_fold, g_head)
            else:
                record(
                    "T1_logits_all_ids_float32_rel_to_row_max",
                    CHECK.rel_row_max(b, head64),
                    tol32,
                )
                worst = compare_grads(g_fold, g_head64)
                C["T2_kashead_float32_gradients_all_ids"] = {
                    "value": compare_grads(g_head, g_head64),
                    "info": "Team 6's KASHead in float32 against its float64 result, for scale",
                }
            C[f"T2_gradients_all_ids_{tag}"] = {
                "value": worst,
                "limit": GRAD_TOL_ALL_IDS[tag],
                "pass": max(worst.values()) <= GRAD_TOL_ALL_IDS[tag],
            }
            del head, folded, out_head, out_fold
        # T3 the README equations, float64, in blocks of 4,096 ids
        tbytes, tlens = rows_t.numpy(), lengths_t.numpy()
        hv = h_t.numpy()
        S = (hv @ values["W_out"].numpy()).reshape(N, 64, 32)
        beta, uni = values["beta"].numpy(), values["unigram"].numpy()
        U = values["tok_u"].numpy() * keep_all[:, None] / 0.95
        tok = hv @ values["tok_c"].numpy().T
        worst64 = 0.0
        for lo in range(0, TABLE_V, 4096):
            hi = min(lo + 4096, TABLE_V)
            byte_rows = [tbytes[i, : tlens[i]].tobytes() for i in range(lo, hi)]
            byte_score = np.einsum(
                "vcp,ncp->nv", ctx.checker.reference_positions(z["G"], byte_rows), S
            )
            ref = (
                beta[tlens[lo:hi]][None, :] * byte_score
                + uni[None, lo:hi]
                + tok @ U[lo:hi].T
            )
            worst64 = max(worst64, float(np.abs(out64[:, lo:hi] - ref).max()))
        record("T3_logits_all_ids_float64_abs", worst64, tol64)
        # T4 the fused loss on all ids
        g = torch.Generator().manual_seed(3)
        h0 = torch.randn(CE_TOKENS, d, generator=g).to(dev)
        y = torch.randint(0, TABLE_V, (CE_TOKENS,), generator=g)
        y[::17] = -100
        head, folded = make_pair(ctx, torch.float32, rows_t, lengths_t, values, width=d)
        head.train()
        folded.train()
        rel_loss, worst, fold_draws, chunk_draws = fused_vs_kashead(
            lce, head, folded, h0, y.to(dev), keep_all, CE_CHUNKS
        )
        record("T4_fused_ce_all_ids_loss_rel", rel_loss, CE_TOL["loss"])
        record(
            "T4_fused_ce_all_ids_gradients_rel_to_tensor_max",
            max(worst.values()),
            CE_TOL["gradients"],
        )
        C["T4_fused_ce_all_ids_gradients_rel_to_tensor_max"]["detail"] = worst
        C["T4_mask_draws_per_forward"] = {
            "value": {
                "fold_with_fused_ce": fold_draws,
                "kashead_with_chunked_ce": chunk_draws,
            },
            "limit": {"fold_with_fused_ce": 1},
            "pass": fold_draws == 1,
        }

    # I information
    C["I1_values_gathered_per_forward"] = {
        "value": {
            "sum_L_p1536": sum_l,
            "fold": "sum_L x d, once",
            "kashead": "sum_L x N",
            "fold_gathers_fewer_when": "N > d",
        }
    }
    C["I2_fold_weight_fp32_MiB"] = {
        "value": {f"d{d}": TABLE_V * d * 4 / 2**20 for d in (512, 1024, 4096)}
    }

    # P0 the pin of Team 6's kas_v2.py (the fold subclasses its KASHead and draws with its correction_row_dropout)
    sha = rep["provenance"]["team6_kas_v2_py_sha256_lf"]
    stale = sha != CHECK.PINNED_TEAM6_SHA256
    p0 = {
        "value": sha,
        "pinned": CHECK.PINNED_TEAM6_SHA256,
        "stale": stale,
        "info": "kas_v2.py is not the pinned file, so results/ is stale: rerun (README)"
        if stale
        else "kas_v2.py is the pinned file",
    }
    checks_pass = all(v["pass"] for v in C.values() if "pass" in v)
    checks = {"P0_team6_kas_v2_py_matches_pinned": p0, **C}
    rep["checks"] = {
        name: {"reference": reference_of(name), **v} for name, v in checks.items()
    }
    rep["status"] = "FAIL" if not checks_pass else "STALE" if stale else "PASS"
    rep["pass"] = rep["status"] == "PASS"
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def summary_lines(rep: dict) -> list[str]:
    lines = []
    for name, v in rep["checks"].items():
        val = v["value"]
        if "stale" in v:
            status = "STALE" if v["stale"] else "PASS"
            shown = (
                f"{val[:12]}... (pinned {v['pinned'][:12]}...)" if v["stale"] else ""
            )
        elif "pass" not in v:
            status = "INFO"
            if (
                isinstance(val, dict)
                and val
                and all(isinstance(x, float) for x in val.values())
            ):
                shown = json.dumps(
                    {
                        k: x if x.is_integer() else float(f"{x:.3g}")
                        for k, x in val.items()
                    }
                )
            else:
                shown = json.dumps(val)
        else:
            status = "PASS" if v["pass"] else "FAIL"
            if isinstance(val, float):
                shown = f"{val:.3g}"
            elif (
                isinstance(val, dict)
                and val
                and all(isinstance(x, float) for x in val.values())
            ):
                shown = f"{max(val.values()):.3g}"
            else:
                shown = json.dumps(val)
        tag = "  [derived]" if v.get("reference", "").startswith("derived") else ""
        lines.append(f"{status}  {name}  {shown}{tag}".rstrip())
    status = rep["status"]
    if status == "FAIL" and rep["checks"]["P0_team6_kas_v2_py_matches_pinned"]["stale"]:
        status += " (and STALE: kas_v2.py is not the pinned file)"
    lines.append(
        f"OVERALL {status} ({rep['seconds']} s, device {rep['environment']['device']})"
    )
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--lab",
        type=Path,
        default=REPO,
        help="directory that holds teams/ (default: this repository)",
    )
    ap.add_argument(
        "--lab-commit",
        default="",
        help="commit of the lab files (default: git HEAD of --lab)",
    )
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument(
        "--table", action="store_true", help="also run T1-T4 on all 131,072 p1536 ids"
    )
    ap.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    a = ap.parse_args(argv)
    rep = run(a.lab, a.device, a.table, a.lab_commit)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    print("\n".join(summary_lines(rep)))
    return CHECK.EXIT_CODES[rep["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
