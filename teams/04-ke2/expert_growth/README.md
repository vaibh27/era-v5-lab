# T04 C16: 96 to 384 expert expansion with optimizer carry

**What it does.** Grows a V5 mixture-of-experts model from 96 to 384 experts per block without resetting the optimizer.
Every new expert is an exact copy of a parent: child `c` copies parent `c % 96`, so experts 0..95 stay themselves and
experts 96..383 are the second, third and fourth copies of 0..95. The child's router row is the parent's row. The child's
optimizer state is the parent's: the Muon momentum slice (`buf[c] = buf[parent]`; under ZeRO-1, `bufs[c] = bufs[parent]`)
and the router's AdamW moments (`exp_avg` and `exp_avg_sq` rows copied, the `step` counter kept). Nothing is reset. A fresh
production optimizer, built with the pinned Team 5 `build_groups` + `build_optimizers`, loads the expanded state after a
parameter-order check, and refuses to load if the optimizer config differs from the parent's. The grow step is an
exact copy; the separate, opt-in `perturb_children` (section "Symmetry breaking") adds seeded noise to the new
experts' router rows at the start of the recovery window, with `eps` as an input.

**Why state dicts.** The production model code is not public. The production optimizer is (the team-05 review repo), and
its state is keyed by parameter position, so the expansion is written against the production layouts and discovers them
by name: `<moe>.experts.W_gate` and `W_up` are `[E, d, h]`, `W_down` is `[E, h, d]`, `<moe>.router.gate.weight` is
`[E, d]`. The module never sees a model class; it sees `state_dict()` keys, tensors and the optimizer's `param_groups`.

**Why a toy.** The proof needs a model to grow. `toy_moe.py` is a small MoE whose parameters classify exactly like
production under the pinned `groups.classify`: the three expert stacks land in `muon_experts` (batched Muon), the router
weight in `adamw_gates`, the 2-D embed and head in `muon`, the 1-D norm gains in `adamw_nodecay`. The test
`test_toy_moe_matches_production_groups` checks that partition. Sizes are inputs, never a production scale.

## Files

| File | What it is |
|---|---|
| `source.py` | Where the production optimizer comes from: a Team 5 review checkout (`KE2_V5_REVIEW_T05` or `--review`) or the pinned copy. Reports the sha256 of each pinned file against `PIN.json`. |
| `v5_pin/PIN.json` | Pin record: repo `theschoolofai/era-v5-review-team-05`, commit `a1591b66f1d06ecfa16bc6d9563c2de55a5876bd`, sha256 per file. |
| `v5_pin/v5/optim/groups.py`, `optim.py`, `ns_fast.py` | Byte-for-byte copies of the production optimizer at that commit (`__init__.py` files empty, as upstream). Read-only: never edited, never linted. |
| `toy_moe.py` | `ToyConfig`, `ToyMoE` in the production parameter layout, `loss_sum`, `make_batches`, `optimizer_config`, `train_step`. |
| `expand_experts.py` | The module: `Plan`, `MoELayer`, `parent_map`, `discover`, `make_plan`, `expand_model_state`, `optimizer_param_names`, `expand_optimizer_state`, `grow`, `verify_expansion`, `carry_records`. |
| `perturb.py` | `perturb_children` / `perturb_children_state`: seeded Gaussian noise on the router rows of the new experts only, scaled by the parent row's RMS, optimizer state untouched. The opt-in symmetry breaker for the recovery window (TSAI's follow-up to #1423). |
| `expert_growth_check.py` | The CPU proof. Primes a production optimizer, grows 96 to 384, verifies, binds Team 5's gate, measures the exact-copy step-0 parity, optionally perturbs the children's router rows (`--perturb-eps`, tolerance-gated by `--perturb-atol/--perturb-rtol`), runs 200 carried updates, writes `--json`. Prints `EXPERT_GROWTH_PASS` or `EXPERT_GROWTH_FAIL`. |
| `results/expert_growth_cpu.json` | The committed output of the default proof run below (eps 0, exact copies). |
| `results/expert_growth_cpu_perturbed.json` | The committed output of the proof with `--perturb-eps 0.01 --perturb-atol 0.05 --perturb-rtol 0.0`. |
| `routing_diagnostics.py` | Rebuilds the proof run and inspects what happened to each parent's copies: which slots moved, lockstep pairs, unmoved copies against the grow-time snapshot, groups never routed to, router rows moved, router gradient on the first batch, distinct `W_gate` matrices. The command behind the finding below. `--perturb-eps` applies `perturb_children` right after `grow()` and takes the snapshot after it, so "moved" counts the carried updates only. |
| `results/routing_diagnostics_cpu.json` | The committed output of that script at the proof config (eps 0). |
| `results/routing_diagnostics_cpu_perturbed.json` | The committed output of that script with `--perturb-eps 0.01`. |
| `../tests/test_expert_growth.py` | 35 tests: pin integrity, toy partition, plan and discovery, state-dict surgery (including the ZeRO-1 layout), `grow` refusals, Team 5 gate (skipped until #1396 is on main), end-to-end proof at a small step count, routing diagnostics at a tiny size, the perturbed proof (symmetry breaks, step-0 change within tolerance, exact-copy parity unchanged), the perturbed diagnostics snapshot order, a negative or NaN eps rejected by both CLIs (exit 2), and `symmetry_broken` not claimed when the growth factor is below top-k. |
| `../tests/test_perturb.py` | 7 tests: only the children's router rows change (original rows, expert stacks and every other tensor untouched), the noise RMS tracks the parent row's RMS, the same seed gives the same rows and another seed does not, eps 0 is a no-op, negative, NaN and infinite eps raise `ValueError`, and on a grown model the carried AdamW moments and the gradient are untouched. |

`muon_zero.py` and `muon_overlap.py` are deliberately not pinned, so `zero1=True` or `overlap=True` against the pin is
not runnable here. The ZeRO-1 `bufs` layout (a dict keyed by expert id, one `[d, h]` or `[h, d]` tensor per owned expert)
was read from `muon_zero.py` at the pinned commit and is covered by unit tests on the state dict only
(`test_expand_optimizer_state_handles_zero1_bufs_layout`). No ZeRO run happens on CPU.

## Interface

```python
grown = expand_experts.grow(
    parent_model,            # nn.Module with the production parameter layout; left untouched
    parent_optimizers,       # production Optimizers, primed (at least one real step() so Muon has `buf`)
    build_grown_model,       # callable new -> nn.Module: same architecture with `new` experts per block
    opt_cfg,                 # the parent's optimizer config dict (build_optimizers cfg); a changed config is refused
    *,                       # everything below is keyword-only
    new=384,                 # required keyword: target expert count; a multiple of the old count, larger than it
    parent_of=None,          # optional c -> parent; default c % old
    groups_mod=groups,       # required keyword: the production v5.optim.groups module (from source.load_optim)
    optim_mod=optim,         # required keyword: the production v5.optim.optim module
)
grown.model        # the grown nn.Module, state loaded with strict=True
grown.optimizers   # a fresh production Optimizers that loaded the expanded state
grown.plan         # Plan(old, new, parent, layers): what was grown and from where
grown.names        # per optimizer, parameter names in flat param_groups order (the state_dict index space)
grown.report       # verify_expansion(...) output: {"checks": {...}, "pass": bool, "counts": {...}}
```

`grow` snapshots the parent's `state_dict()` and a deep copy of the optimizer `state_dict()`, discovers the MoE blocks,
checks the grown model's parameters sit on the parent's device and dtype, expands the optimizer state, loads the model
state, builds the fresh optimizer, checks its parameter order matches the parent's, loads the expanded optimizer state,
checks every `param_group` hyperparameter still equals what a fresh optimizer would have (so the saved state did not
smuggle in a different config), then runs `verify_expansion` and returns. Peak memory is one extra copy of the parent model
state, a deep copy of the parent optimizer state, and, transiently, the expanded grown tensors (weights and momentum at
the new expert count), on top of the parent and the grown model.

**Team 5 record shape.** `carry_records(model, optimizers, plan.layers)` returns `(experts, routers)` in the shape
#1396's `verify_expert_carry` consumes. `experts[(prefix, e, role)]` is `{"weight": <view of expert e's matrix>,
"state": {"buf": <view of its Muon momentum slice>}}` with `role` in `gate`, `up`, `down` and `prefix` the MoE module path
(`blocks.0.moe`). `routers[prefix]` is `{"weight": <the [E, d] router parameter>, "state": <its AdamW state dict: step,
exp_avg, exp_avg_sq>}`. Everything is a view into the live tensors, so the gate's storage-overlap checks see the real
buffers. The parent map for the gate is `{prefix: list(plan.parent)}`.

**A checkpoint on disk, no live model.** `make_plan(model_state, old, new)` builds the plan from a state dict;
`expand_model_state(model_state, plan)` returns the expanded model state (grown keys are new row-copied tensors, every
other entry is the same object); `optimizer_param_names(model, optimizers)` records the per-optimizer flat parameter
order; `expand_optimizer_state(optim_state, names, plan)` returns the expanded `Optimizers.state_dict()`. Untouched
entries in the optimizer state are the same objects as in the input, so deep-copy first if the parent optimizer stays
in use.

**Parent map rule.** `parent_map(old, new, parent_of)` requires `new` to be a larger multiple of `old`, every parent to
be an existing expert id, and `parent_of(c) == c` for `c < old`, so the original experts keep their slots. The default is
`c % old`, the lab convention Team 5's gate audits.

**Discovery.** A MoE block is three 3-D stacks named `.W_gate`, `.W_up`, `.W_down` under one module, with `old` experts,
plus `router.gate.weight` under the nearest enclosing module. Any other tensor under that module with `old` rows (a
router bias buffer, say) is row-copied the same way and listed in the plan as `extra`, so a per-expert buffer is never
left at the old size.

**What raises `ValueError`.** An unprimed optimizer (a grown parameter with empty or missing state). Wrong counts (`new`
not a larger multiple of `old`; a stack with a different expert count; a state tensor with a row count other than `old`).
A missing router under the MoE module. A `W_down` that is not `[E, h, d]` when `W_gate` is `[E, d, h]`, or a router not
`[E, d]`. A grown model whose optimizer orders parameters differently from the parent's. A changed optimizer config. A
grown parameter on another device or dtype than the parent's. A ZeRO-1 rank whose `bufs` lacks a parent (gather before
expanding). A state entry with an unsupported layout (anything that is not a tensor, a 0-dim counter or the `bufs` dict).

`build_grown_model(new)` must return the same architecture with `new` experts, same parameter names and registration
order, on the parent's device and dtype.

**Symmetry breaker (separate, opt-in).** `perturb.py` is not called by `grow`; the caller applies it at the start of
the recovery window.

```python
rec = perturb.perturb_children(grown.model, grown.plan, eps=0.01, seed=1237)   # live model, in place, under no_grad
rec = perturb.perturb_children_state(model_state, plan, eps=0.01, seed=1237)   # a grown state dict, in place
rec == {
    "eps": 0.01,
    "seed": 1237,
    "rule": "row[c] += eps * rms(row[parent[c]]) * N(0,1), children only; optimizer state untouched",
    "rows_perturbed": 576,                          # (new - old) per MoE block, summed over blocks
    "layers": {"blocks.0.moe": {"rows": 288, "noise_rms": <float>, "parent_row_rms": <float>}, ...},
}
```

For every child `c >= plan.old` in every MoE block, `row[c] += eps * rms(row[parent[c]]) * N(0, 1)` on the router
weight, from one `torch.Generator` seeded with `seed`. Original rows, the three expert stacks, every other tensor,
the optimizer state and the gradients are untouched. `eps` is dimensionless (a fraction of the parent row's RMS). `eps
== 0` is a no-op that still validates the inputs (the router must have `plan.new` rows); a negative, NaN or infinite
`eps` raises `ValueError`. `perturb_children_state` does the same on the output of `expand_model_state`.

## Proof (CPU)

Command (Team 5's `expert_closure.py` from #1396, head `9bb7b1d4`, was placed at
`teams/05-architecture/lab5/readiness_r2/expert_closure.py` for the run and removed again afterwards; the proof binds
the gate from that path when the file exists):

```bash
uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python -B \
  teams/04-ke2/expert_growth/expert_growth_check.py --json teams/04-ke2/expert_growth/results/expert_growth_cpu.json
```

Console output:

```text
PASS source: {'matches_pin': True}
PASS primed: {'seconds': 0.238}
PASS expansion: {'seconds': 0.019}
PASS team5_gate: {'nonempty_experts': 768}
INFO perturbation: {'info': 'not applied (exact copies kept, as in #1423); pass --perturb-eps to break the symmetry at the start of the recovery window'}
PASS parent_unchanged: {}
PASS continuation: {'completed_updates': 200, 'seconds': 4.858}
PASS state_after_training: {'nonempty_experts': 2304, 'n': 2304}
INFO step0: parent 3.306640 grown 3.053172 change -0.253468 (recorded, not gated; see step0.info)
INFO recovery: zero-slack return at step 0; min 1.301973 at step 173; 0/200 updates above the parent loss; loss at end 1.498018 (change -1.808622)
INFO routing: top-k within one parent 1.000 at step 0 -> 1.000 after training; distinct W_gate matrices 254 (expected 192 if the copy symmetry held, max 768); distinct routing among copies 0/37 routed groups after training (0/39 at step 0, 192 groups in all); symmetry broken: no
INFO hardware: cpu, 6 threads; 24.29 ms per carried update at the toy size
EXPERT_GROWTH_PASS
```

On a checkout without #1396 the same command prints `INFO team5_gate: {'info': 'not run: ...'}` in place of the PASS line
and still ends in `EXPERT_GROWTH_PASS`, because an absent default gate file is INFO, not a failure; a `--closure` path
that points at a missing file is a FAIL.

Toy sizes: 2 blocks, d_model 16, hidden 8, vocab 64, seq 8, batch 4, top-2 routing, 96 experts grown to 384. The parent
is trained for 30 priming updates with the production optimizer before growing, then the grown model runs 200 carried
updates over 256 training batches (under one epoch); eval loss is the mean next-token NLL over 2 held-out batches (56
scored tokens). Training data is a learnable process (`make_batches`), so the loss floor is well below ln 64. Seed 1234,
fp32, torch 2.14.1, hardware type `cpu, 6 threads`.

Numbers from `results/expert_growth_cpu.json`:

| Quantity | Value |
|---|---|
| MoE blocks found | 2 (`blocks.0.moe`, `blocks.1.moe`), no `extra` tensors |
| Grown tensors / expert matrices / router rows | 8 / 2304 (384 x 3 x 2) / 768 (384 x 2) |
| Expansion checks | expert_copies 6 stacks, router_copies 2, untouched_weights 4, expert_momentum 2304 slices (none wrong, empty, aliased or non-contiguous), router_state, untouched_state 4: all pass |
| Team 5 gate (#1396 `verify_expert_carry`) | `interface_contract_verified` true; `copied_expert_muon_states` 2304; `copied_router_rows` 768; `independent_per_expert_momentum` true; 768 non-empty source experts |
| Step-0 loss: parent / grown / change | 3.306640 / 3.053172 / -0.253468 (relative 0.0767) |
| Recovery at zero slack (#1299 `check_recovery`) | returned at step 0; 0 of 200 updates above the parent loss |
| Minimum eval loss | 1.301973 at update 173 |
| Eval loss at update 200 | 1.498018 (change -1.808622 vs the parent) |
| Top-k within one parent (eval tokens) | 1.000 at step 0, 1.000 after 200 updates |
| Groups with distinct routing among copies (routed groups) | 0 of 39 at step 0, 0 of 37 after 200 updates; `symmetry_broken` false |
| Distinct `W_gate` matrices, summed over blocks | 192 at step 0 (= 96 x 2, symmetry intact), 254 after 200 updates, max 768 |
| Router AdamW `step` counter after training | 230 = 30 priming + 200 carried (both routers) |
| Muon `buf` of the 6 grown stacks | addresses unchanged across 200 updates, values changed (witness `blocks.0.moe.experts.W_gate`) |
| Parent model and parent optimizer after everything | sha256 unchanged (both) |
| Expert momentum present after training | 2304 of 2304 slices, finite, shaped like the weight |
| Time | priming 0.238 s; grow 0.019 s; 200 carried updates 4.858 s, 24.29 ms per update |

`test_team5_gate_accepts_the_carry` in the test file skips while `expert_closure.py` is absent from its lab path and
re-binds automatically once #1396 is merged to main. The proof's `--closure PATH` flag does the same for a copy placed
anywhere inside Team 5's `readiness_r2/` tree (the file imports its siblings relative to its own location).

## Recorded, not gated

1. **The step-0 change** (-0.253468 here) is structural, not numerical. With growth factor 4 >= top-k 2, every token's
   top-2 are two identical copies of one parent (the proof measures 1.000 of eval routing decisions), so the grown
   model effectively routes top-1 on the parent's best expert at step 0. The grow step stays an exact copy, per #1396;
   the perturbation is a separate, opt-in step (`--perturb-eps`, measured after this parity, see "Symmetry
   breaking"). The tolerance on this change is TSAI's; the JSON records `growth_factor`, `top_k`, both losses and the
   change.
2. **The recovery trace at zero slack** (returned at step 0, minimum 1.301973 at update 173, 1.498018 at update 200) is
   the toy's. It shows the carried optimizer trains the grown model without a restart; it says nothing about the proxy.

## Finding for TSAI

Under exact copies with identical momentum and no perturbation, the copy symmetry did not break in 200 updates. The
numbers below come from `results/expert_growth_cpu.json` (routing fractions, distinct counts) and from
`routing_diagnostics.py`, which rebuilds the proof run and compares every copy against a snapshot taken right after
`grow()`; its output is `results/routing_diagnostics_cpu.json` and its console block is in the Reproduce section.

- Top-k stayed 100% within one parent on the eval tokens after 200 updates (`routing.fraction_topk_within_one_parent`
  1.000 at step 0 and after training).
- Distinct `W_gate` matrices went from 192 to 254, that is 62 of the 192 (parent, block) pairs moved at all (30 in block
  0, 32 in block 1). In each of those 62 pairs exactly two of the four copies moved, slots `e` and `e+96`, and those two
  stayed bit-identical to each other in weights and momentum (62 of 62 pairs: same tokens, 0.5/0.5 routing weights,
  same gradient, same carried momentum). The other two copies, `e+192` and `e+288`, stayed bit-identical to the
  grow-time snapshot in weights and Muon `buf` (124 of 124), because the production Muon's idle-expert guard gives a
  zero-gradient slice no momentum, Newton-Schulz or decay update. The remaining 130 pairs did not move, consistent with
  never being routed to in these 200 batches (the script records every selected expert id during training: 130 groups
  never routed to, none moved without being routed, none routed without moving).
- The router received exactly zero gradient on the grown model (max |grad| 0.0 in both blocks on the first training
  batch, against 0.112 and 0.049 for the parent's two blocks on the same batch). With two identical copies selected,
  the softmax over the two equal logits is 0.5/0.5 and both experts return the same output, so the gradient through the
  selected logits cancels. Router rows still moved (344 of 384 per block), but only through the carried AdamW moments
  (zero gradient, moments decaying), and identically for all copies of a parent, so every top-2 decision is still a tie
  between copies after 200 updates.

Observation. On this toy the step-0 change is a routing collapse to top-1 within a parent's copies, not numerical
noise; TSAI may want the tolerance to reflect that. With growth factor >= top_k and no symmetry breaker, exact-copy
growth kept the model equivalent to the 96-expert parent routed top-1 for all 200 updates: two of each parent's four
copies moved in lockstep, two never moved, and the router received no gradient. Whether and how to break the tie is
TSAI's call; the grow step applies nothing; `perturb_children` is the opt-in symmetry breaker for the recovery window
(next section).

Caveats. This is the toy: d_model 16, softmax over the selected logits only, no router noise, no load-balance or
auxiliary loss, no router bias, no capacity factor. `torch.topk` tie-breaking is a fixed pattern on CPU (lowest indices
first here) and may differ on CUDA. The production router's own symmetry breakers, if any, change this picture. What
breaks the symmetry in production is TSAI's decision; the grow step applies none, and the `eps` of `perturb_children`
is an input.

## Symmetry breaking at the start of the recovery window (follow-up to #1423)

TSAI's instruction on #1423: "a separate function perturb_children(eps, seed) applied at the start of the recovery
window: small noise on the router rows of the children (new experts only) and a test that the copy symmetry breaks
(distinct routing among a parent's copies after N updates) while the step-0 loss change stays inside a stated
tolerance. Default eps stays an input; TSAI sets the production value later."

**The rule.** For every child `c >= old` in every MoE block, `perturb.py` adds `eps * rms(row[parent[c]]) * N(0, 1)` to
router row `c`, from one `torch.Generator` seeded with `seed` (in the proof `--seed` + `--perturb-seed-offset`, 1234 + 3
= 1237). The original experts' rows, the expert stacks and the optimizer state (carried Muon momentum, AdamW moments and
`step`) are untouched, so Team 5's gate and the parent-unchanged check see the same tensors as before. The scale is
relative: `eps` is a dimensionless fraction of the parent row's RMS, so one value means the same thing in a block whose
router rows are large and in one whose rows are small, and it does not have to be re-tuned when the router's scale
changes. A parent row that is exactly zero would give its children zero noise; that row does not occur after training
(the proof records a parent-row RMS of about 1.2e-2 in both blocks). `eps` is an input: `--perturb-eps`, default 0, in
which case nothing is applied and the run reproduces #1423's numbers. TSAI sets the production value.

**What the proof measures, in order.** (1) The exact-copy step-0 parity exactly as in #1423 (parent 3.306640, grown
3.053172, change -0.253468) and the exact-copy routing metrics; nothing up to this point changed. (2) The perturbation
on the grown model. (3) The grown loss again on the same eval batches, recorded as `perturbation.loss_after_perturbation`
with `change_vs_exact_copy` and `change_vs_parent`, plus the routing metrics before any update. When `--perturb-atol` or
`--perturb-rtol` is given, the change is gated with #1299's `compare_losses` (`|after - exact copy| <= atol + rtol *
|exact copy|`, a missing flag counting as 0) and `perturbation` is PASS or FAIL; with neither flag it is INFO (recorded,
not gated; TSAI sets it). (4) 200 carried updates with the carried optimizer. (5) The routing metrics after training:
`fraction_topk_within_one_parent`; `groups_with_distinct_routing_among_copies` (per block and parent group, whether the
eval tokens that reached the group selected different subsets of its copies); `distinct_expert_matrices_after_training`;
and `symmetry_broken`, true when some group routed its copies apart, or (only when the growth factor >= top-k, where
exact copies force every top-k inside one parent) when top-k left one parent in some decision. Under exact copies the
distinct-routing count is 0 because CPU `torch.topk` resolves every tie to the lowest slots, so every token selects the
same pair.

Command (Team 5's `expert_closure.py` placed as for the default proof, then removed):

```bash
uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python -B \
  teams/04-ke2/expert_growth/expert_growth_check.py --perturb-eps 0.01 --perturb-atol 0.05 --perturb-rtol 0.0 \
  --json teams/04-ke2/expert_growth/results/expert_growth_cpu_perturbed.json
```

Console output:

```text
PASS source: {'matches_pin': True}
PASS primed: {'seconds': 0.207}
PASS expansion: {'seconds': 0.016}
PASS team5_gate: {'nonempty_experts': 768}
PASS perturbation: {'info': "applied at the start of the recovery window: after the exact-copy step-0 parity above, before any carried update, on the new experts' router rows only. gated: |loss after perturbation - exact-copy loss| <= 0.05 + 0.0 * |exact-copy loss| (#1299 compare_losses). every top-k still lands on identical copies of one parent, so the step-0 loss can only move by rounding at this eps; the tolerance is not binding here"}
PASS parent_unchanged: {}
PASS continuation: {'completed_updates': 200, 'seconds': 5.037}
PASS state_after_training: {'nonempty_experts': 2304, 'n': 2304}
INFO step0: parent 3.306640 grown 3.053172 change -0.253468 (recorded, not gated; see step0.info)
INFO recovery: zero-slack return at step 0; min 1.277517 at step 171; 0/200 updates above the parent loss; loss at end 1.611669 (change -1.694971)
INFO perturbation: eps 0.01 seed 1237; 576 router rows (new experts only); noise rms blocks.0.moe 0.0001313, blocks.1.moe 0.00013; loss exact copy 3.053172 -> after perturbation 3.053172 (change +0.000000 vs exact copy, -0.253468 vs parent); within atol 0.05 rtol 0.0: yes; before any update: top-k within one parent 1.000, groups with distinct routing among copies 17
INFO routing: top-k within one parent 1.000 at step 0 -> 0.484 after training; distinct W_gate matrices 359 (expected 192 if the copy symmetry held, max 768); distinct routing among copies 14/40 routed groups after training (0/39 at step 0, 192 groups in all); symmetry broken: yes
INFO hardware: cpu, 6 threads; 25.18 ms per carried update at the toy size
EXPERT_GROWTH_PASS
```

**Exact copies against eps 0.01.** Proof rows from `results/expert_growth_cpu.json` and
`results/expert_growth_cpu_perturbed.json`; diagnostics rows from `results/routing_diagnostics_cpu.json` and
`results/routing_diagnostics_cpu_perturbed.json` (same size, seeds and 200 carried updates).

| Quantity | Exact copies (eps 0) | eps 0.01, seed 1237 |
|---|---|---|
| Step-0 loss on exact copies (parent 3.306640) | 3.053172 | 3.053172 (measured before the perturbation, unchanged) |
| Loss after the perturbation / change vs exact copy / change vs parent | not applied | 3.053172 / +1.4e-7 / -0.253468; within atol 0.05, rtol 0.0 |
| Router rows perturbed / noise RMS / parent row RMS | 0 | 576 (288 per block) / 1.3e-4 (both blocks) / 1.2e-2 (both blocks) |
| Top-k within one parent (eval decisions) | 1.000 at step 0, 1.000 after training | 1.000 at step 0, 1.000 right after the perturbation, 0.484 after training |
| Groups with distinct routing among copies | 0 of 39 routed at step 0, 0 of 37 after training | 0 of 39 at step 0, 17 right after the perturbation, 14 of 40 after training |
| Distinct `W_gate` matrices after training (192 if the symmetry held, max 768) | 254 | 359 |
| Groups with 3 or 4 copies moved (diagnostics, both blocks) | 0 | 50 (26 in block 0, 24 in block 1) |
| Groups that moved exactly two copies / of them bit-identical pairs (diagnostics) | 62 / 62 | 8 / 0 |
| Unmoved copies of moved groups identical to the snapshot (diagnostics) | 124 of 124 | 23 of 23 |
| Copies of a parent share one router row after training (diagnostics) | True | False |
| Router max abs. gradient on training batch 0, grown (parent 0.112 / 0.049) | 0.0 / 0.0 | 6.8e-9 / 7.2e-9 |
| Eval loss at update 200 / minimum | 1.498018 / 1.301973 at update 173 | 1.611669 / 1.277517 at update 171 |
| Updates above the parent loss | 0 of 200 | 0 of 200 |
| `symmetry_broken` | false | true |
| Team 5 gate / parent unchanged / router AdamW `step` counter | PASS / PASS / 230 | PASS / PASS / 230 |

**eps sweep.** The proof command above with `--perturb-eps E` and no tolerance flags, 200 carried updates, same seeds.
The eps 0.01 run is the committed perturbed proof above; the 0.03 and 0.1 runs are committed as
`results/sweep/expert_growth_cpu_eps0.03.json` and `results/sweep/expert_growth_cpu_eps0.1.json` (run without Team 5's gate file,
so their `team5_gate` is INFO). The 0.03 change vs the exact copy is 1.4e-7 nats, the same rounding as 0.01.

| eps | change vs exact copy (nats) | top-k within one parent after training | groups with distinct routing after training | distinct `W_gate` after training | loss at update 200 | symmetry broken |
|---|---|---|---|---|---|---|
| 0 (exact copies, committed) | not applied | 1.000 | 0 | 254 | 1.498018 | no |
| 0.01 (committed) | +1.4e-7 | 0.484 | 14 | 359 | 1.611669 | yes |
| 0.03 | +1.4e-7 | 0.438 | 14 | 356 | 1.687336 | yes |
| 0.1 | +0.003570 | 0.445 | 12 | 364 | 1.537819 | yes |

Every swept eps breaks the symmetry and every step-0 change is far below 0.05 nats. The committed proof uses eps 0.01,
the smallest swept value that breaks the symmetry. The loss at update 200 moves with eps in no single direction at this
toy size (1.611669, 1.687336, 1.537819 against 1.498018 under exact copies) and is recorded, not gated.

**Why the tolerance is not binding at this eps, and how the symmetry breaks.** After the perturbation (eps 0.01, seed
1237, 576 children's router rows, noise RMS about 1.3e-4 against a parent-row RMS of 1.2e-2) and 200 carried updates,
14 of the 40 parent groups the eval tokens reached routed their copies to different subsets (0 under exact copies, where
CPU top-k resolves every tie to the lowest slots), top-k left one parent in 52% of decisions (0% under exact copies),
and 359 of 768 expert matrices are distinct (254 exact-copy, 192 if the symmetry held). The step-0 change versus the
exact-copy loss is +1.4e-7 nats, inside the stated atol 0.05, but this eps does not test that tolerance: with growth
factor 4 >= top-k 2, both picks still land on identical copies of one parent after the perturbation (the proof records
top-k within one parent 1.000 before any update), and two identical experts under a softmax renormalised over the
selected logits give the same output whatever their router weights, so the step-0 loss can only move by rounding until
eps is large enough to push a pick into another parent's group (at eps 0.1 the change is +0.003570). The symmetry then
breaks through training, not at step 0: the perturbed logits give the two selected copies unequal softmax weights, so
they receive unequal gradients and diverge, the router starts receiving gradient (max abs. gradient about 7e-9 on the
first training batch against exactly 0.0 under exact copies), and after 200 updates the copies of a parent hold
different router rows and 50 of 192 groups moved three or four copies (0 under exact copies). The proof's
`perturbation.info` records the non-binding case in words. TSAI sets both eps and the tolerance.

**Diagnostics under the perturbation.** Same command as the default diagnostics with `--perturb-eps 0.01`; the
perturbation is applied right after `grow()` and the snapshot is taken after it, so "moved" counts the carried updates
only (`perturbation.info` in the JSON says so).

```bash
uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python -B \
  teams/04-ke2/expert_growth/routing_diagnostics.py --perturb-eps 0.01 \
  --json teams/04-ke2/expert_growth/results/routing_diagnostics_cpu_perturbed.json
```

```text
perturbation: eps 0.01 seed 1237; 576 router rows; noise rms blocks.0.moe 0.0001313, blocks.1.moe 0.00013
blocks.0.moe: groups with 0/2/other copies moved 67/3/26 (3 or 4 copies: 26); moved slots {'none': 67, '0 1': 2, '0 1 2': 1, '0 1 2 3': 24, '0 2 3': 1, '2 3': 1}; moved pairs bit-identical 0/3; unmoved copies identical to the snapshot (weights and buf) 8/8; never routed to 67; router rows moved 344/384, copies share one row False
blocks.1.moe: groups with 0/2/other copies moved 66/5/25 (3 or 4 copies: 24); moved slots {'none': 66, '0 1': 1, '0 1 2': 1, '0 1 2 3': 22, '0 1 3': 1, '0 2': 2, '1 3': 1, '2': 1, '2 3': 1}; moved pairs bit-identical 0/5; unmoved copies identical to the snapshot (weights and buf) 15/15; never routed to 66; router rows moved 344/384, copies share one row False
router max |grad| on training batch 0: grown {'blocks.0.moe': 6.8438481548582786e-09, 'blocks.1.moe': 7.2462871258949235e-09}; parent {'blocks.0.moe': 0.11191146820783615, 'blocks.1.moe': 0.048878420144319534}
totals: 8 of 192 groups moved exactly two copies (0 pairs bit-identical), 133 unmoved (133 never routed to), 51 other (50 with 3 or 4 copies moved); unmoved copies identical to snapshot 23 of 23; distinct W_gate matrices 359 (expected 192 if the symmetry held, max 768); cpu, 6 threads, 4.972 s for 200 carried updates
```

Against the exact-copy block in the Reproduce section: the slot patterns are no longer only `0 1`; most moved groups
moved all four copies (`0 1 2 3`: 24 and 22), no moved pair is bit-identical (0 of 3 and 0 of 5), the copies of a
parent no longer share one router row, and the router gradient on the first batch is small but non-zero. The number of
router rows that moved (344 of 384 per block) and the never-routed groups (67 and 66) are about the exact-copy run's
(344 of 384; 66 and 64): the carried AdamW moments still move the rows of unrouted experts, with or without noise.

**What stays TSAI's.** The production eps (`--perturb-eps` has no production default); the tolerance on the step-0
change the perturbation causes (`--perturb-atol/--perturb-rtol`, which at this eps and geometry the proof shows is not
exercised); and the proxy run on GPU, which this CPU-only proof does not cover.

## What TSAI supplies for the proxy run

- The proxy config or checkpoint (model code or a state dict in the production layout, plus the optimizer config the
  run used).
- The evaluation pin (which batches score the parent and the grown model).
- The recovery tolerance (`atol`/`rtol`) and criterion: `first_return` or `at_200` in #1396's
  `evaluate_recovery_trace`.
- The production `eps` for `perturb_children` and the tolerance on the step-0 change it causes
  (`--perturb-atol/--perturb-rtol`).

Needs GPU run. This proof is CPU-only by design: there is no `--device` flag, and the model and batches are built on
CPU. A GPU rerun at the proxy size needs `.to(device)` on the model and the batches, which is outside this proof's
scope. The state-dict surgery itself is device-agnostic (`index_select` on the tensor's own device).

## Reproduce

Tests (42 collected, 7 of them in `test_perturb.py`; the Team 5 gate test skips until #1396's file is on main):

```bash
uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python -B \
  -m pytest teams/04-ke2/tests/test_expert_growth.py teams/04-ke2/tests/test_perturb.py -q -p no:cacheprovider
# 41 passed, 1 skipped
```

The proof (writes the JSON, prints the console block above):

```bash
uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python -B \
  teams/04-ke2/expert_growth/expert_growth_check.py --json teams/04-ke2/expert_growth/results/expert_growth_cpu.json
```

Proof flags: `--old --new --d-model --hidden --n-blocks --vocab --seq --batch --top-k --prime-steps --steps
--train-batches --eval-batches --seed` (defaults are the values above), `--review PATH` to run against a Team 5 review
checkout instead of the pin (also `KE2_V5_REVIEW_T05`), `--closure PATH` to bind Team 5's gate from a file that sits inside
its `teams/05-architecture/lab5/readiness_r2/` tree. The report records basenames only for both paths.
Perturbation flags: `--perturb-eps E` (default 0: exact copies kept), `--perturb-seed-offset N` (default 3; the
perturbation seed is `--seed` + N), `--perturb-atol A --perturb-rtol R` (gate `|loss after perturbation - exact-copy
loss| <= A + R * |exact-copy loss|` with #1299's `compare_losses`; a missing one counts as 0; with neither the change
is INFO). A negative or NaN eps is an error on both CLIs (`error: eps must be a finite, non-negative number ...`,
exit 2), not read as off. The perturbed proof:

```bash
uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python -B \
  teams/04-ke2/expert_growth/expert_growth_check.py --perturb-eps 0.01 --perturb-atol 0.05 --perturb-rtol 0.0 \
  --json teams/04-ke2/expert_growth/results/expert_growth_cpu_perturbed.json
```

Routing diagnostics (same size and seed flags as the proof, plus `--perturb-eps` and `--perturb-seed-offset`, minus
`--closure` and the tolerance flags, because the diagnostics measure no loss; writes the JSON and prints the block
below):

```bash
uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python -B \
  teams/04-ke2/expert_growth/routing_diagnostics.py --json teams/04-ke2/expert_growth/results/routing_diagnostics_cpu.json
```

```text
perturbation: none (exact copies)
blocks.0.moe: groups with 0/2/other copies moved 66/30/0 (3 or 4 copies: 0); moved slots {'none': 66, '0 1': 30}; moved pairs bit-identical 30/30; unmoved copies identical to the snapshot (weights and buf) 60/60; never routed to 66; router rows moved 344/384, copies share one row True
blocks.1.moe: groups with 0/2/other copies moved 64/32/0 (3 or 4 copies: 0); moved slots {'none': 64, '0 1': 32}; moved pairs bit-identical 32/32; unmoved copies identical to the snapshot (weights and buf) 64/64; never routed to 64; router rows moved 344/384, copies share one row True
router max |grad| on training batch 0: grown {'blocks.0.moe': 0.0, 'blocks.1.moe': 0.0}; parent {'blocks.0.moe': 0.11191146820783615, 'blocks.1.moe': 0.048878420144319534}
totals: 62 of 192 groups moved exactly two copies (62 pairs bit-identical), 130 unmoved (130 never routed to), 0 other (0 with 3 or 4 copies moved); unmoved copies identical to snapshot 124 of 124; distinct W_gate matrices 254 (expected 192 if the symmetry held, max 768); cpu, 6 threads, 4.716 s for 200 carried updates
```

Slot `j` in the patterns means expert `e + j * 96`, so `0 1` is the parent itself and its first copy. The perturbed
diagnostics (`--perturb-eps 0.01`, writing `results/routing_diagnostics_cpu_perturbed.json`) and their console block
are in the "Symmetry breaking" section.

Test knobs (environment): `KE2_GROWTH_OLD`, `KE2_GROWTH_NEW` (defaults 96, 384), `KE2_GROWTH_D_MODEL`,
`KE2_GROWTH_HIDDEN`, `KE2_GROWTH_BLOCKS`, `KE2_GROWTH_STEPS` (carried updates in the end-to-end test, default 5),
`KE2_V5_REVIEW_T05` (review checkout instead of the pin).

Lint and format, our files only (never `v5_pin/`), with the lab config:

```bash
uvx ruff@0.14.2 check --config teams/04-ke2/src/ruff.toml teams/04-ke2/expert_growth/*.py teams/04-ke2/tests/test_expert_growth.py teams/04-ke2/tests/test_perturb.py
uvx ruff@0.14.2 format --check --config teams/04-ke2/src/ruff.toml teams/04-ke2/expert_growth/*.py teams/04-ke2/tests/test_expert_growth.py teams/04-ke2/tests/test_perturb.py
```

Pin integrity: `shasum -a 256 teams/04-ke2/expert_growth/v5_pin/v5/optim/*.py` must match `v5_pin/PIN.json`
(`test_pinned_source_matches_pin_json` checks the same thing).
