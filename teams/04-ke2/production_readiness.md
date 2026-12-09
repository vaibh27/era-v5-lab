# KE-gram and production layer-attention readiness checks

The CPU tests load KE-gram from the public Team 4 review checkout and load
production layer attention from `v5/model/lattn.py`. The latter is the
parameter-free `LayerAttention` module documented in
`docs/LATTN_INTERFACE.md`; it adds normalized attention over prior block deltas
to the residual. The older lab `DepthAttention` prototype is not used by these
checks or the timing script.

The review-repository revision used when this PR was updated is
`402885f` (production `lattn.py`). KE-gram configuration currently supplied by
TSAI is order 3, layer `(1,)`, join `pre_spread`, and `hash_slots=0`. The CPU
tests also exercise order 2. The provisional timing config uses width 4096,
sequence length 4096, batch size 1, 24 layers, and float32 activations.
Float32 is a provisional compatibility choice because the offered GPU's
compute capability is unspecified; it is not a production-precision claim.
The config measures KE-gram g2/g3 and production layer attention separately.
This is a component benchmark, not a full model or optimizer-step timing.
Rerun only this shape if Saturday's production settings differ.

## CPU checks

Set `T4_REVIEW_REPO` to a checkout of the public Team 4 review repository at a
revision containing both `v5/model/kegram.py` and `v5/model/lattn.py`, then run
from the lab repository root:

```sh
export T4_REVIEW_REPO=/path/to/era-v5-review-team-04
python -B -m pytest -p no:cacheprovider teams/04-ke2/tests/test_production_readiness.py -q
```

Validated against review-repo `402885f`:

```text
...........                                                              [100%]
11 passed in 1.45s
```

The suite checks KE-gram g2/g3 shapes, dtypes, finite outputs, document resets,
and gradients. For production layer attention it checks both activation dtypes,
output shape, residual result, gradients, parameter-free behavior, the empty
and single-delta cases, and per-slice independence for multi-head mode. The
dropout checks cover saved-generator-state replay and equal masks from two
rank-local generators. The separate `torchrun` script checks two actual CPU
processes when an approved Gloo runtime is available. Model-level restrictions
on stack modes are outside `lattn.py` and are not asserted here.

## Provisional timing commands

The script reports a generic hardware type and VRAM size, never the device
model. It measures synchronized component forward plus backward time. The
measured shape is controlled by the supplied JSON. It does not measure a whole
training step or optimizer. From the lab repository root, run all three
components at the provisional 4096-token shape:

```sh
export T4_REVIEW_REPO=/path/to/era-v5-review-team-04
python -B teams/04-ke2/src/bench_arch_step.py \
  --review-root "$T4_REVIEW_REPO" \
  --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz \
  --config-json teams/04-ke2/results/timing/provisional/w4096_s4096_b1.json \
  --components kegram layer_attention --warmup 40 --repeats 20
```

The GPU run is pending. Record the returned per-component medians, exact
commands, torch version, and generic hardware type in the PR. Do not claim GPU
results until the command completes. Rerun only this shape after the final
settings are issued.
