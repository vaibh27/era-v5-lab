"""T04 C16 routing diagnostics: what happens to a parent's exact copies during the carried updates.

Rebuilds the proof run of expert_growth_check.py (same flags, same seed, same batches: prime the parent, grow, run the
carried updates) and then inspects the grown model against a snapshot taken right after grow():

  * per block, how many parent groups had 0 / 2 / other copies move, which slots moved (slot j is expert e + j * old),
    whether a moved pair is bit-identical (lockstep) and whether the unmoved copies are bit-identical to the snapshot in
    weights AND Muon momentum;
  * how many groups were never routed to during training (router hooks record every selected expert id);
  * router rows that moved per block, and whether copies of a parent still share one row;
  * the router's max |grad| on the first training batch for the grown model and for the parent;
  * distinct W_gate matrices, summed over blocks.

Recorded, not gated. Sizes are inputs; the defaults are the proof's. No model code is touched (hooks only).

--perturb-eps E applies perturb.perturb_children right after grow() (same seed rule as the proof: --seed + --perturb-seed-offset)
and takes the snapshot AFTER it, so "moved" still measures the carried updates only; the perturbation record is in the report.

  python -B teams/04-ke2/expert_growth/routing_diagnostics.py --json teams/04-ke2/expert_growth/results/routing_diagnostics_cpu.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import expand_experts as eg  # noqa: E402
import perturb  # noqa: E402
import source  # noqa: E402
from expert_growth_check import CheckConfig, distinct_expert_matrices, hardware_type  # noqa: E402
from toy_moe import ToyConfig, ToyMoE, loss_sum, make_batches, optimizer_config, train_step  # noqa: E402

SIZE_FIELDS = (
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
)


def router_grad_max(model, layers, batch) -> dict[str, float]:
    """max |d loss / d router weight| per block on one batch, without touching .grad."""
    params = dict(model.named_parameters())
    routers = [params[lay.router] for lay in layers]
    loss = loss_sum(model, batch) / int((batch["y"] != -100).sum())
    grads = torch.autograd.grad(loss, routers)
    return {lay.prefix: float(g.abs().max()) for lay, g in zip(layers, grads, strict=True)}


def record_routing(model, layers, top_k: int):
    """Forward hooks on each router gate: accumulate the set of selected expert ids per block. Returns (sets, remove)."""
    seen: dict[str, set[int]] = {lay.prefix: set() for lay in layers}

    def make_hook(prefix):
        def hook(_mod, _inp, logits):
            ids = logits.detach().reshape(-1, logits.shape[-1]).topk(top_k, dim=-1).indices
            seen[prefix].update(ids.flatten().tolist())

        return hook

    handles = [
        model.get_submodule(lay.router[: -len(".weight")]).register_forward_hook(make_hook(lay.prefix))
        for lay in layers
    ]
    return seen, lambda: [h.remove() for h in handles]


def run(cfg: CheckConfig) -> dict:
    perturb._check_eps(cfg.perturb_eps)  # a negative or NaN eps must fail loudly, not read as "off"
    config = {f: getattr(cfg, f) for f in (*SIZE_FIELDS, "perturb_eps", "perturb_seed_offset")}
    config["review"] = Path(cfg.review).name if cfg.review else None
    report: dict = {"config": config, "torch": torch.__version__, "hardware_type": hardware_type()}
    root, kind = source.resolve_source(cfg.review)
    report["source"] = source.source_info(root, kind)
    groups_mod, optim_mod = source.load_optim(root)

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
    for i in range(cfg.prime_steps):
        train_step(parent, parent_opt, train[i % len(train)])
    grown = eg.grow(
        parent,
        parent_opt,
        lambda n: ToyMoE(replace(tcfg, n_experts=n)),
        opt_cfg,
        new=cfg.new,
        groups_mod=groups_mod,
        optim_mod=optim_mod,
    )
    model, optimizers, layers = grown.model, grown.optimizers, grown.plan.layers
    muon = dict(optimizers.named)["muon"]
    params = dict(model.named_parameters())
    factor = cfg.new // cfg.old

    if cfg.perturb_eps > 0:
        prec = perturb.perturb_children(model, grown.plan, eps=cfg.perturb_eps, seed=cfg.seed + cfg.perturb_seed_offset)
        report["perturbation"] = {
            **prec,
            "info": "applied right after grow() and before the snapshot, so 'moved' below counts the carried updates only",
        }
    else:
        report["perturbation"] = {
            "eps": 0.0,
            "info": "not applied (exact copies kept, as in #1423); pass --perturb-eps",
        }

    snap_w = {k: v.detach().clone() for k, v in model.state_dict().items()}
    snap_buf = {k: muon.state[params[k]]["buf"].detach().clone() for lay in layers for k in lay.experts.values()}
    report["router_grad_max_first_batch"] = {
        "info": "max |d loss / d router.gate.weight| on training batch 0, before any carried update",
        "grown": router_grad_max(model, layers, train[0]),
        "parent": router_grad_max(
            parent, layers, train[0]
        ),  # same keys: the plan's layers name the parent's tensors too
    }

    seen, remove = record_routing(model, layers, cfg.top_k)
    t0 = time.perf_counter()
    try:
        for step in range(1, cfg.steps + 1):
            train_step(model, optimizers, train[(step - 1) % len(train)])
    finally:
        remove()
    elapsed = time.perf_counter() - t0

    blocks = {}
    totals = Counter()
    for lay in layers:
        stacks = list(lay.experts.values())
        patterns: Counter = Counter()
        lockstep_pairs = unmoved_identical = unmoved_total = never_routed = 0
        moved_but_unrouted = routed_but_unmoved = 0
        routed_parents = {e % cfg.old for e in seen[lay.prefix]}
        for e in range(cfg.old):
            slots = [e + j * cfg.old for j in range(factor)]
            moved = []
            for s in slots:
                w_moved = any(not torch.equal(params[k][s], snap_w[k][s]) for k in stacks)
                b_moved = any(not torch.equal(muon.state[params[k]]["buf"][s], snap_buf[k][s]) for k in stacks)
                moved.append(w_moved or b_moved)
            pat = tuple(j for j, m in enumerate(moved) if m)
            patterns[pat] += 1
            routed = e in routed_parents
            never_routed += not routed
            moved_but_unrouted += bool(pat) and not routed
            routed_but_unmoved += routed and not pat
            if pat:
                unmoved_total += factor - len(pat)
                unmoved_identical += sum(
                    1
                    for j, m in enumerate(moved)
                    if not m
                    and all(torch.equal(params[k][slots[j]], snap_w[k][slots[j]]) for k in stacks)
                    and all(torch.equal(muon.state[params[k]]["buf"][slots[j]], snap_buf[k][slots[j]]) for k in stacks)
                )
            if len(pat) == 2:
                a, b = (slots[j] for j in pat)
                if all(torch.equal(params[k][a], params[k][b]) for k in stacks) and all(
                    torch.equal(muon.state[params[k]]["buf"][a], muon.state[params[k]]["buf"][b]) for k in stacks
                ):
                    lockstep_pairs += 1
        r = params[lay.router].detach()
        rows_moved = int((r != snap_w[lay.router]).any(1).sum())
        copies_share_row = all(torch.equal(r[e], r[e + j * cfg.old]) for e in range(cfg.old) for j in range(1, factor))
        groups = {
            "zero_copies_moved": patterns[()],
            "two_copies_moved": sum(v for k, v in patterns.items() if len(k) == 2),
            "other": sum(v for k, v in patterns.items() if len(k) not in (0, 2)),
        }
        three_or_four = sum(v for k, v in patterns.items() if len(k) >= 3)
        blocks[lay.prefix] = {
            "groups": groups,
            "groups_with_three_or_four_copies_moved": three_or_four,
            "moved_slot_patterns": {" ".join(map(str, k)) or "none": v for k, v in sorted(patterns.items())},
            "moved_pairs_bit_identical": lockstep_pairs,
            "moved_pairs": groups["two_copies_moved"],
            "unmoved_copies_of_moved_groups_identical_to_snapshot": unmoved_identical,
            "unmoved_copies_of_moved_groups": unmoved_total,
            "groups_never_routed_to": never_routed,
            "moved_but_never_routed": moved_but_unrouted,
            "routed_but_never_moved": routed_but_unmoved,
            "router_rows_moved": rows_moved,
            "router_rows": int(r.shape[0]),
            "copies_of_a_parent_share_one_router_row": copies_share_row,
        }
        totals.update(
            {
                "groups": cfg.old,
                "zero_copies_moved": groups["zero_copies_moved"],
                "two_copies_moved": groups["two_copies_moved"],
                "other": groups["other"],
                "three_or_four": three_or_four,
                "moved_pairs_bit_identical": lockstep_pairs,
                "unmoved_identical": unmoved_identical,
                "unmoved_total": unmoved_total,
                "never_routed": never_routed,
            }
        )
    report["blocks"] = blocks
    report["totals"] = {
        "groups": totals["groups"],
        "zero_copies_moved": totals["zero_copies_moved"],
        "two_copies_moved": totals["two_copies_moved"],
        "other": totals["other"],
        "groups_with_three_or_four_copies_moved": totals["three_or_four"],
        "moved_pairs_bit_identical": totals["moved_pairs_bit_identical"],
        "unmoved_copies_identical_to_snapshot": f"{totals['unmoved_identical']} of {totals['unmoved_total']}",
        "groups_never_routed_to": totals["never_routed"],
        "distinct_w_gate_matrices": distinct_expert_matrices(model, layers),
        "expected_if_symmetry_held": cfg.old * len(layers),
        "max_distinct": cfg.new * len(layers),
        "growth_factor": factor,
        "carried_updates": cfg.steps,
        "seconds": round(elapsed, 3),
    }
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in SIZE_FIELDS:
        ap.add_argument("--" + f.replace("_", "-"), type=int, default=getattr(CheckConfig, f))
    ap.add_argument("--review", help=f"Team 5 review checkout (default: ${source.ENV_VAR} or the pinned copy)")
    ap.add_argument(
        "--perturb-eps",
        type=float,
        default=CheckConfig.perturb_eps,
        help="perturb.py noise on the new experts' router rows right after grow(), as a fraction of the parent row's RMS "
        "(default 0: exact copies, as in #1423)",
    )
    ap.add_argument("--perturb-seed-offset", type=int, default=CheckConfig.perturb_seed_offset)
    ap.add_argument("--json", type=Path, help="write the report here")
    a = ap.parse_args(argv)
    cfg = CheckConfig(
        **{f: getattr(a, f) for f in SIZE_FIELDS},
        review=a.review,
        perturb_eps=a.perturb_eps,
        perturb_seed_offset=a.perturb_seed_offset,
    )
    try:
        report = run(cfg)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    t = report["totals"]
    pt = report["perturbation"]
    if pt["eps"] > 0:
        rms = ", ".join(f"{k} {v['noise_rms']:.4g}" for k, v in pt["layers"].items())
        print(f"perturbation: eps {pt['eps']} seed {pt['seed']}; {pt['rows_perturbed']} router rows; noise rms {rms}")
    else:
        print("perturbation: none (exact copies)")
    for prefix, b in report["blocks"].items():
        g = b["groups"]
        print(
            f"{prefix}: groups with 0/2/other copies moved {g['zero_copies_moved']}/{g['two_copies_moved']}/{g['other']} "
            f"(3 or 4 copies: {b['groups_with_three_or_four_copies_moved']}); "
            f"moved slots {b['moved_slot_patterns']}; moved pairs bit-identical {b['moved_pairs_bit_identical']}/"
            f"{b['moved_pairs']}; unmoved copies identical to the snapshot (weights and buf) "
            f"{b['unmoved_copies_of_moved_groups_identical_to_snapshot']}/{b['unmoved_copies_of_moved_groups']}; "
            f"never routed to {b['groups_never_routed_to']}; router rows moved {b['router_rows_moved']}/"
            f"{b['router_rows']}, copies share one row {b['copies_of_a_parent_share_one_router_row']}"
        )
    rg = report["router_grad_max_first_batch"]
    print(f"router max |grad| on training batch 0: grown {rg['grown']}; parent {rg['parent']}")
    print(
        f"totals: {t['two_copies_moved']} of {t['groups']} groups moved exactly two copies ({t['moved_pairs_bit_identical']} "
        f"pairs bit-identical), {t['zero_copies_moved']} unmoved ({t['groups_never_routed_to']} never routed to), "
        f"{t['other']} other ({t['groups_with_three_or_four_copies_moved']} with 3 or 4 copies moved); unmoved copies "
        f"identical to snapshot {t['unmoved_copies_identical_to_snapshot']}; "
        f"distinct W_gate matrices {t['distinct_w_gate_matrices']} (expected {t['expected_if_symmetry_held']} if the "
        f"symmetry held, max {t['max_distinct']}); {report['hardware_type']}, {t['seconds']} s for {t['carried_updates']} "
        "carried updates"
    )
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
