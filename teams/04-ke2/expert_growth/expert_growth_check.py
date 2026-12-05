"""T04 C16 CPU proof: prime a production optimizer, grow 96 -> 384 experts with the state carried, verify, bind Team 5's gate,
run 200 carried updates.

Sizes, step counts and the optimizer source are inputs (flags). The toy model (toy_moe.py) stands in for the production model,
whose code is not public; the optimizer IS the production code (pinned or a review checkout). The step-0 loss change and the
recovery trace are recorded, not gated: TSAI sets the proxy config, the evaluation pin and the tolerance. Prints
EXPERT_GROWTH_PASS or EXPERT_GROWTH_FAIL.

--perturb-eps E (follow-up to #1423) applies perturb.perturb_children at the start of the recovery window: the exact-copy
step-0 parity is measured first (unchanged), then noise goes on the new experts' router rows only, the loss is measured
again and gated against --perturb-atol/--perturb-rtol when given, and the routing metrics after the carried updates show
whether the copy symmetry broke. eps is an input; the default 0 keeps exact copies and reproduces #1423's numbers.

CPU-only by design: the model and batches are built on CPU; a GPU rerun at the proxy size needs a --device flag and
.to(device) on model and batches, which is out of this proof's scope.

  python -B teams/04-ke2/expert_growth/expert_growth_check.py --json teams/04-ke2/expert_growth/results/expert_growth_cpu.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import expand_experts as eg  # noqa: E402
import perturb  # noqa: E402
import source  # noqa: E402
from toy_moe import ToyConfig, ToyMoE, loss_sum, make_batches, optimizer_config, train_step  # noqa: E402

TEAMS = HERE.parents[1]
PARITY = TEAMS / "05-architecture" / "harness" / "week2" / "growth_loss_parity.py"  # #1299's checker, on main
CLOSURE_DEFAULT = (
    TEAMS / "05-architecture" / "lab5" / "readiness_r2" / "expert_closure.py"
)  # Team 5's gate (#1396), when merged
GATED = (
    "source",
    "primed",
    "expansion",
    "team5_gate",
    "perturbation",
    "parent_unchanged",
    "continuation",
    "state_after_training",
)


@dataclass(frozen=True)
class CheckConfig:
    old: int = 96
    new: int = 384
    d_model: int = 16
    hidden: int = 8
    n_blocks: int = 2
    vocab: int = 64
    seq: int = 8
    batch: int = 4
    top_k: int = 2
    prime_steps: int = 30
    steps: int = 200
    train_batches: int = 256  # > steps, so the 200 carried updates stay under one epoch of the training set
    eval_batches: int = 2
    seed: int = 1234
    review: str | None = None
    closure: str | None = None  # path to Team 5's expert_closure.py; default: the lab location if present
    perturb_eps: float = (
        0.0  # perturb.py noise on the new experts' router rows, as a fraction of the parent row's RMS; 0 = off
    )
    perturb_seed_offset: int = (
        3  # perturbation seed = seed + offset (its own generator; the training stream is untouched)
    )
    perturb_atol: float | None = (
        None  # tolerance on the step-0 loss change the perturbation causes; None = recorded only
    )
    perturb_rtol: float | None = None


def load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tensor_bytes(v: torch.Tensor) -> bytes:
    return v.detach().cpu().contiguous().numpy().tobytes()


def state_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(_tensor_bytes(v))
    return h.hexdigest()


def _hash_value(h, v) -> None:
    if isinstance(v, torch.Tensor):
        h.update(_tensor_bytes(v))
    elif isinstance(v, dict):  # ZeRO-1 `bufs`: {expert: tensor}
        for key in sorted(v, key=repr):
            h.update(repr(key).encode())
            _hash_value(h, v[key])
    else:
        h.update(repr(v).encode())


def optimizer_sha256(optimizers) -> str:
    """Hash of every optimizer state entry (not the hyperparameters): sorted by optimizer name, parameter index, state key."""
    h = hashlib.sha256()
    for name, opt in sorted(optimizers.named, key=lambda t: t[0]):
        h.update(name.encode())
        state = opt.state_dict()["state"]
        for idx in sorted(state):
            h.update(str(idx).encode())
            for key in sorted(state[idx]):
                h.update(key.encode())
                _hash_value(h, state[idx][key])
    return h.hexdigest()


def hardware_type() -> str:
    return f"cpu, {torch.get_num_threads()} threads"


def mean_eval_loss(model, batches) -> float:
    was = model.training
    model.eval()
    with torch.no_grad():
        total = sum(float(loss_sum(model, b)) for b in batches)
        tokens = sum(int((b["y"] != -100).sum()) for b in batches)
    model.train(was)
    return total / tokens


def expert_state_presence(model, optimizers, layers) -> dict:
    experts, _ = eg.carry_records(model, optimizers, layers)
    missing = [
        k
        for k, rec in experts.items()
        if "buf" not in rec["state"]
        or rec["state"]["buf"].shape != rec["weight"].shape
        or not torch.isfinite(rec["state"]["buf"]).all()
    ]
    return {
        "pass": not missing,
        "missing": [list(map(str, k)) for k in missing[:8]],
        "nonempty_experts": len(experts) - len(missing),
        "n": len(experts),
    }


def routing_stats(model, layers, batches, *, old: int, top_k: int) -> dict:
    """Routing diagnostics on the eval batches, via forward hooks on each block's router gate (the module behind
    `<moe>.router.gate.weight`); no model code is touched.

    fraction_topk_within_one_parent: fraction of (token, MoE block) decisions whose top-k expert ids are all copies of one
    parent (congruent mod old). groups_with_distinct_routing_among_copies: per block and parent group, every eval token
    that selected n of the group's copies contributes the subset it selected; the group counts when, for some n, those
    subsets are not all identical. Subsets are compared per (block, parent, number of copies selected), so a group
    reached by tokens that selected different numbers of its copies is not compared across those counts (negligible at
    the proof size, where every token's top-k lies inside one group). Under exact copies torch.topk breaks the tie the
    same way for every token (the lowest slots), so the count is 0; it rises once copies hold different router rows.
    groups_routed: (block, parent group) pairs touched by at least one eval token.
    """
    counts = [0, 0]
    subsets: dict[tuple[str, int, int], set[tuple[int, ...]]] = {}

    def make_hook(prefix):
        def hook(_mod, _inp, logits):
            ids = logits.detach().reshape(-1, logits.shape[-1]).topk(top_k, dim=-1).indices
            parents = ids % old
            counts[0] += int((parents == parents[:, :1]).all(-1).sum())
            counts[1] += ids.shape[0]
            for row, par in zip(ids.tolist(), parents.tolist(), strict=True):
                for p in set(par):
                    chosen = tuple(sorted(i for i, q in zip(row, par, strict=True) if q == p))
                    subsets.setdefault((prefix, p, len(chosen)), set()).add(chosen)

        return hook

    handles = [
        model.get_submodule(lay.router[: -len(".weight")]).register_forward_hook(make_hook(lay.prefix))
        for lay in layers
    ]
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            for b in batches:
                model(b["x"])
    finally:
        for hd in handles:
            hd.remove()
        model.train(was)
    distinct = {(prefix, p) for (prefix, p, _n), s in subsets.items() if len(s) > 1}
    return {
        "fraction_topk_within_one_parent": counts[0] / max(counts[1], 1),
        "groups_with_distinct_routing_among_copies": len(distinct),
        "groups_routed": len({(prefix, p) for prefix, p, _n in subsets}),
    }


def distinct_expert_matrices(model, layers) -> int:
    """Summed over blocks: how many distinct W_gate expert matrices exist (old * blocks if the copy symmetry never broke).

    W_gate only: W_up and W_down of an expert get gradient exactly when its W_gate does, so one stack tells the story."""
    params = dict(model.named_parameters())
    return sum(int(torch.unique(params[lay.experts["gate"]].detach().flatten(1), dim=0).shape[0]) for lay in layers)


def muon_buf_witness(model, optimizers, layers) -> tuple[dict[str, int], tuple[str, torch.Tensor] | None]:
    """data_ptr of every grown expert stack's Muon `buf` plus a clone of the first one: the buffers must stay in place
    (the CUDA-graph capture needs fixed addresses) while their values move with training."""
    muon = dict(optimizers.named)["muon"]
    params = dict(model.named_parameters())
    addresses, sample = {}, None
    for lay in layers:
        for role in eg.ROLES:
            k = lay.experts[role]
            buf = muon.state.get(params[k], {}).get("buf")
            if isinstance(buf, torch.Tensor):
                addresses[k] = buf.data_ptr()
                if sample is None:
                    sample = (k, buf.detach().clone())
    return addresses, sample


def run(cfg: CheckConfig) -> dict:
    perturb._check_eps(cfg.perturb_eps)  # a negative or NaN eps must fail loudly, not read as "off"
    config = asdict(cfg)
    config["review"] = Path(cfg.review).name if cfg.review else None  # basenames only: no absolute path in the record
    config["closure"] = Path(cfg.closure).name if cfg.closure else None
    report: dict = {"config": config, "torch": torch.__version__, "hardware_type": hardware_type()}
    root, kind = source.resolve_source(cfg.review)
    info = source.source_info(root, kind)
    groups_mod, optim_mod = source.load_optim(root)
    report["source"] = {"pass": True, **info}

    torch.manual_seed(cfg.seed)
    tcfg = ToyConfig(
        vocab=cfg.vocab,
        d_model=cfg.d_model,
        hidden=cfg.hidden,
        n_blocks=cfg.n_blocks,
        n_experts=cfg.old,
        top_k=cfg.top_k,
        seq=cfg.seq,
        batch=cfg.batch,
    )
    parent = ToyMoE(tcfg)
    opt_cfg = optimizer_config()
    parent_opt = optim_mod.build_optimizers(groups_mod.build_groups(parent), opt_cfg)
    train = make_batches(tcfg, cfg.train_batches, cfg.seed + 1)
    evals = make_batches(tcfg, cfg.eval_batches, cfg.seed + 2)
    t0 = time.perf_counter()
    for i in range(cfg.prime_steps):
        train_step(parent, parent_opt, train[i % len(train)])
    muon = dict(parent_opt.named)["muon"]
    unprimed = [n for n, p in parent.named_parameters() if p.ndim == 3 and "buf" not in muon.state.get(p, {})]
    report["primed"] = {
        "pass": cfg.prime_steps > 0 and not unprimed,
        "steps": cfg.prime_steps,
        "unprimed_stacks": unprimed,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    if not report["primed"]["pass"]:
        report["overall"] = {"pass": False, "failed": ["primed"]}
        return report
    parent_model_sha, parent_optim_sha = state_sha256(parent), optimizer_sha256(parent_opt)

    t0 = time.perf_counter()
    grown = eg.grow(
        parent,
        parent_opt,
        lambda n: ToyMoE(replace(tcfg, n_experts=n)),
        opt_cfg,
        new=cfg.new,
        groups_mod=groups_mod,
        optim_mod=optim_mod,
    )
    report["expansion"] = {
        **grown.report,
        "seconds": round(time.perf_counter() - t0, 3),
        "layers": [{"prefix": lay.prefix, "extra": list(lay.extra)} for lay in grown.plan.layers],
        "parent_rule": "child c copies parent c % old; experts 0..old-1 stay themselves",
    }
    layers = grown.plan.layers
    buf_addresses, buf_sample = muon_buf_witness(grown.model, grown.optimizers, layers)

    closure_path = Path(cfg.closure) if cfg.closure else CLOSURE_DEFAULT
    if closure_path.exists():
        src_e, src_r = eg.carry_records(parent, parent_opt, layers)
        dst_e, dst_r = eg.carry_records(grown.model, grown.optimizers, layers)
        maps = {lay.prefix: list(grown.plan.parent) for lay in layers}
        try:
            closure = load_by_path("expert_closure", closure_path)
            res = closure.verify_expert_carry(
                src_e, dst_e, src_r, dst_r, maps, source_count=cfg.old, target_count=cfg.new
            )
            report["team5_gate"] = {
                "pass": bool(res.get("interface_contract_verified")),
                "file": closure_path.name,
                **{k: v for k, v in res.items() if k != "scope"},
            }
        except ImportError as exc:
            report["team5_gate"] = {
                "pass": False,
                "file": closure_path.name,
                "error": f"could not import the gate ({exc.__class__.__name__}: {exc.msg}); Team 5's expert_closure.py "
                "imports its siblings relative to its own location; it must sit inside its Team 5 tree "
                "(teams/05-architecture/lab5/readiness_r2/)",
            }
        except ValueError as exc:
            report["team5_gate"] = {"pass": False, "file": closure_path.name, "error": str(exc)}
    elif cfg.closure:
        report["team5_gate"] = {
            "pass": False,
            "file": closure_path.name,
            "error": "the --closure path does not exist (the gate was asked for and could not run)",
        }
    else:
        report["team5_gate"] = {
            "pass": None,
            "info": "not run: Team 5's expert_closure.py (#1396) is not in this checkout; pass --closure PATH",
        }

    if not PARITY.exists():
        raise FileNotFoundError(
            "teams/05-architecture/harness/week2/growth_loss_parity.py (#1299) is needed; run from a full lab checkout"
        )
    parity = load_by_path("growth_loss_parity", PARITY)
    step0 = parity.measure_step0_parity(parent, grown.model, evals, loss_sum, atol=0.0, rtol=0.0)
    growth_factor = cfg.new // cfg.old
    if growth_factor >= cfg.top_k:
        structure = (
            f"growth factor {growth_factor} >= top_k {cfg.top_k}, so every token's top-{cfg.top_k} are copies of one "
            "parent: the grown model routes top-1 on the parent's best expert at step 0 and the loss change is "
            "structural to exact copies"
        )
    else:
        structure = (
            f"growth factor {growth_factor} < top_k {cfg.top_k}, so a token's top-{cfg.top_k} can mix a parent's "
            "copies with other parents; the step-0 change comes from ties between identical router rows"
        )
    report["step0"] = {
        "info": f"recorded, not gated. {structure} (exact copies at the grow step, per #1396; see `perturbation` for "
        "the recovery-window noise). Tolerance is TSAI's",
        "growth_factor": growth_factor,
        "top_k": cfg.top_k,
        "parent_loss": step0["parent_loss"],
        "grown_loss": step0["grown_loss"],
        "change": step0["grown_loss"] - step0["parent_loss"],
        "relative_change": step0["relative_difference"],
        "scored_tokens": step0["scored_tokens"],
    }
    stats_step0 = routing_stats(grown.model, layers, evals, old=cfg.old, top_k=cfg.top_k)  # exact copies, before noise
    distinct_step0 = distinct_expert_matrices(grown.model, layers)

    if cfg.perturb_eps > 0:
        perturb_seed = cfg.seed + cfg.perturb_seed_offset
        prec = perturb.perturb_children(grown.model, grown.plan, eps=cfg.perturb_eps, seed=perturb_seed)
        after = parity.measure_step0_parity(parent, grown.model, evals, loss_sum, atol=0.0, rtol=0.0)
        stats_after = routing_stats(grown.model, layers, evals, old=cfg.old, top_k=cfg.top_k)
        if cfg.perturb_atol is None and cfg.perturb_rtol is None:
            tolerance = within = None
            verdict = "no tolerance supplied (--perturb-atol/--perturb-rtol), so the change is recorded, not gated; TSAI sets it"
        else:
            tolerance = {
                "atol": cfg.perturb_atol if cfg.perturb_atol is not None else 0.0,
                "rtol": cfg.perturb_rtol if cfg.perturb_rtol is not None else 0.0,
            }
            within = bool(
                parity.compare_losses(step0["grown_loss"], after["grown_loss"], **tolerance)["within_tolerance"]
            )
            verdict = (
                f"gated: |loss after perturbation - exact-copy loss| <= {tolerance['atol']} + {tolerance['rtol']} * "
                "|exact-copy loss| (#1299 compare_losses)"
            )
        report["perturbation"] = {
            "pass": within,
            "eps": cfg.perturb_eps,
            "seed": perturb_seed,
            "rule": prec["rule"],
            "rows_perturbed": prec["rows_perturbed"],
            "noise_rms": {k: v["noise_rms"] for k, v in prec["layers"].items()},
            "parent_row_rms": {k: v["parent_row_rms"] for k, v in prec["layers"].items()},
            "loss_exact_copy": step0["grown_loss"],
            "loss_after_perturbation": after["grown_loss"],
            "change_vs_exact_copy": after["grown_loss"] - step0["grown_loss"],
            "change_vs_parent": after["grown_loss"] - step0["parent_loss"],
            "tolerance": tolerance,
            "fraction_topk_within_one_parent_after_perturbation": stats_after["fraction_topk_within_one_parent"],
            "groups_with_distinct_routing_among_copies_after_perturbation": stats_after[
                "groups_with_distinct_routing_among_copies"
            ],
            "info": "applied at the start of the recovery window: after the exact-copy step-0 parity above, before any "
            f"carried update, on the new experts' router rows only. {verdict}",
        }
        if stats_after["fraction_topk_within_one_parent"] == 1.0 and growth_factor >= cfg.top_k:
            report["perturbation"]["info"] += (
                ". every top-k still lands on identical copies of one parent, so the step-0 loss can only move by "
                "rounding at this eps; the tolerance is not binding here"
            )
    else:
        report["perturbation"] = {
            "pass": None,
            "eps": 0.0,
            "info": "not applied (exact copies kept, as in #1423); pass --perturb-eps to break the symmetry at the start "
            "of the recovery window",
        }

    t0 = time.perf_counter()
    observations = [(0, mean_eval_loss(grown.model, evals))]
    for step in range(1, cfg.steps + 1):
        train_step(grown.model, grown.optimizers, train[(step - 1) % len(train)])
        observations.append((step, mean_eval_loss(grown.model, evals)))
    elapsed = time.perf_counter() - t0

    adam = dict(grown.optimizers.named)["adamw"]
    grown_params = dict(grown.model.named_parameters())
    router_state = {lay.router: adam.state.get(grown_params[lay.router], {}) for lay in layers}
    routers_without_state = sorted(k for k, st in router_state.items() if "step" not in st)
    router_steps = sorted({int(st["step"]) for st in router_state.values() if "step" in st})
    counter_ok = not routers_without_state and router_steps == [cfg.prime_steps + cfg.steps]
    addresses_after, _ = muon_buf_witness(grown.model, grown.optimizers, layers)
    addresses_stable = bool(buf_addresses) and addresses_after == buf_addresses
    values_changed = buf_sample is not None and not torch.equal(
        buf_sample[1], dict(grown.optimizers.named)["muon"].state[grown_params[buf_sample[0]]]["buf"]
    )
    report["continuation"] = {
        "pass": cfg.steps > 0 and counter_ok and addresses_stable and values_changed,
        "completed_updates": cfg.steps,
        "router_adamw_step_counter": router_steps,
        "expected_counter": cfg.prime_steps + cfg.steps,
        "routers_without_state": routers_without_state,
        "muon_buf_addresses_stable": addresses_stable,
        "muon_buf_stacks_witnessed": len(buf_addresses),
        "muon_buf_values_changed": values_changed,
        "muon_buf_sampled": buf_sample[0] if buf_sample else None,
        "seconds": round(elapsed, 3),
        "ms_per_update": round(1000 * elapsed / max(cfg.steps, 1), 2),
    }
    model_unchanged = state_sha256(parent) == parent_model_sha
    optimizer_unchanged = optimizer_sha256(parent_opt) == parent_optim_sha
    report["parent_unchanged"] = {
        "pass": model_unchanged and optimizer_unchanged,
        "model_unchanged": model_unchanged,
        "optimizer_unchanged": optimizer_unchanged,
    }
    report["state_after_training"] = expert_state_presence(grown.model, grown.optimizers, layers)
    stats_end = routing_stats(grown.model, layers, evals, old=cfg.old, top_k=cfg.top_k)
    report["routing"] = {
        "info": "diagnostics on the eval batches via router hooks; recorded, not gated. step0 is measured on the exact "
        "copies (before any perturbation). distinct_expert_matrices_* count distinct W_gate expert matrices per block, "
        "summed over blocks (W_up and W_down move with their W_gate). groups_with_distinct_routing_among_copies counts "
        "(block, parent) groups whose eval tokens selected different subsets of the parent's copies (0 under exact "
        "copies: torch.topk breaks every tie the same way). symmetry_broken: after training, some parent's copies were "
        "routed apart, or (only when growth factor >= top_k, where exact copies force every top-k inside one parent) "
        "top-k left one parent",
        "fraction_topk_within_one_parent": {
            "step0": stats_step0["fraction_topk_within_one_parent"],
            "after_training": stats_end["fraction_topk_within_one_parent"],
        },
        "groups_with_distinct_routing_among_copies": {
            "step0": stats_step0["groups_with_distinct_routing_among_copies"],
            "after_training": stats_end["groups_with_distinct_routing_among_copies"],
        },
        "groups_routed": {"step0": stats_step0["groups_routed"], "after_training": stats_end["groups_routed"]},
        "groups_total": cfg.old * len(layers),
        "distinct_expert_matrices_at_step0": distinct_step0,
        "distinct_expert_matrices_after_training": distinct_expert_matrices(grown.model, layers),
        "expected_if_symmetry_held": cfg.old * len(layers),
        "max_distinct": cfg.new * len(layers),
        "symmetry_broken": stats_end["groups_with_distinct_routing_among_copies"] > 0
        or (growth_factor >= cfg.top_k and stats_end["fraction_topk_within_one_parent"] < 1.0),
    }

    parent_loss = step0["parent_loss"]
    rec = parity.check_recovery(parent_loss, observations, max_steps=min(cfg.steps, 200) or 1, atol=0.0, rtol=0.0)
    min_step, min_loss = min(observations, key=lambda t: t[1])
    above = [s for s, loss in observations[1:] if loss > parent_loss]
    report["recovery"] = {
        "info": "zero-slack reference (#1299 check_recovery). A return at step 0 follows from the step-0 change, not from "
        "training; the accepted tolerance and criterion are TSAI's",
        "recovered_at_step": rec["recovered_at_step"],
        "min_loss": min_loss,
        "min_step": min_step,
        "steps_above_parent": len(above),
        "first_above_parent_step": above[0] if above else None,
        "loss_at_end": observations[-1][1],
        "end_change": observations[-1][1] - parent_loss,
        "observations": [[s, round(loss, 6)] for s, loss in observations],
    }

    failed = [k for k in GATED if report[k]["pass"] is False]
    report["overall"] = {"pass": not failed, "failed": failed}
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in (
        "old",
        "new",
        "d_model",
        "hidden",
        "n_blocks",
        "vocab",
        "seq",
        "batch",
        "top_k",
        "prime_steps",
        "steps",
        "train_batches",
        "eval_batches",
        "seed",
    ):
        ap.add_argument("--" + f.replace("_", "-"), type=int, default=getattr(CheckConfig, f))
    ap.add_argument("--review", help=f"Team 5 review checkout (default: ${source.ENV_VAR} or the pinned copy)")
    ap.add_argument(
        "--closure",
        help="path to Team 5's expert_closure.py (#1396); default: its lab location if present. The file imports its "
        "siblings relative to its own location, so it must sit inside its Team 5 tree "
        "(teams/05-architecture/lab5/readiness_r2/)",
    )
    ap.add_argument(
        "--perturb-eps",
        type=float,
        default=CheckConfig.perturb_eps,
        help="perturb.py: noise on the new experts' router rows at the start of the recovery window, as a fraction of "
        "the parent row's RMS (default 0: exact copies kept, as in #1423). TSAI sets the production value",
    )
    ap.add_argument(
        "--perturb-seed-offset",
        type=int,
        default=CheckConfig.perturb_seed_offset,
        help="perturbation seed = --seed + this offset",
    )
    ap.add_argument(
        "--perturb-atol",
        type=float,
        default=None,
        help="gate |loss after perturbation - exact-copy loss| <= atol + rtol * |exact-copy loss|; without both flags "
        "the change is recorded, not gated (a missing one counts as 0)",
    )
    ap.add_argument("--perturb-rtol", type=float, default=None)
    ap.add_argument("--json", type=Path, help="write the report here")
    a = ap.parse_args(argv)
    cfg = CheckConfig(
        **{f: getattr(a, f) for f in CheckConfig.__dataclass_fields__ if f not in ("review", "closure")},
        review=a.review,
        closure=a.closure,
    )
    try:
        report = run(cfg)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    for k in GATED:
        if k not in report:
            print(f"SKIP {k}: not run")
            continue
        r = report[k]
        tag = "PASS" if r.get("pass") else ("INFO" if r.get("pass") is None else "FAIL")
        shown = ("info", "error", "failed", "n", "seconds", "matches_pin", "completed_updates", "nonempty_experts")
        extra = {kk: vv for kk, vv in r.items() if kk in shown}
        print(f"{tag:4s} {k}: {extra}")
    if "step0" in report:
        s0, rc, rt = report["step0"], report["recovery"], report["routing"]
        print(
            f"INFO step0: parent {s0['parent_loss']:.6f} grown {s0['grown_loss']:.6f} "
            f"change {s0['change']:+.6f} (recorded, not gated; see step0.info)"
        )
        print(
            f"INFO recovery: zero-slack return at step {rc['recovered_at_step']}; min {rc['min_loss']:.6f} at step "
            f"{rc['min_step']}; {rc['steps_above_parent']}/{report['continuation']['completed_updates']} updates above "
            f"the parent loss; loss at end {rc['loss_at_end']:.6f} (change {rc['end_change']:+.6f})"
        )
        pt = report["perturbation"]
        if pt["eps"] > 0:
            tol = pt["tolerance"]
            verdict = (
                "no tolerance supplied (recorded, not gated)"
                if tol is None
                else f"within atol {tol['atol']} rtol {tol['rtol']}: {'yes' if pt['pass'] else 'NO'}"
            )
            rms = ", ".join(f"{k} {v:.4g}" for k, v in pt["noise_rms"].items())
            print(
                f"INFO perturbation: eps {pt['eps']} seed {pt['seed']}; {pt['rows_perturbed']} router rows (new experts "
                f"only); noise rms {rms}; loss exact copy {pt['loss_exact_copy']:.6f} -> after perturbation "
                f"{pt['loss_after_perturbation']:.6f} (change {pt['change_vs_exact_copy']:+.6f} vs exact copy, "
                f"{pt['change_vs_parent']:+.6f} vs parent); {verdict}; before any update: top-k within one parent "
                f"{pt['fraction_topk_within_one_parent_after_perturbation']:.3f}, groups with distinct routing among "
                f"copies {pt['groups_with_distinct_routing_among_copies_after_perturbation']}"
            )
        w, gd, gr = (
            rt["fraction_topk_within_one_parent"],
            rt["groups_with_distinct_routing_among_copies"],
            rt["groups_routed"],
        )
        print(
            f"INFO routing: top-k within one parent {w['step0']:.3f} at step 0 -> {w['after_training']:.3f} after "
            f"training; distinct W_gate matrices {rt['distinct_expert_matrices_after_training']} "
            f"(expected {rt['expected_if_symmetry_held']} if the copy symmetry held, max {rt['max_distinct']}); "
            f"distinct routing among copies {gd['after_training']}/{gr['after_training']} routed groups after training "
            f"({gd['step0']}/{gr['step0']} at step 0, {rt['groups_total']} groups in all); symmetry broken: "
            f"{'yes' if rt['symmetry_broken'] else 'no'}"
        )
        print(
            f"INFO hardware: {report['hardware_type']}; "
            f"{report['continuation']['ms_per_update']} ms per carried update at the toy size"
        )
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(
        "EXPERT_GROWTH_PASS" if report["overall"]["pass"] else "EXPERT_GROWTH_FAIL " + str(report["overall"]["failed"])
    )
    return 0 if report["overall"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
