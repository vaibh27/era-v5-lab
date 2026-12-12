# #1327's R6 tests on the production-shaped stack (KE2)

TSAI merged #1327 (Team 5, R6: layer attention with the reversible stack) with the note that KE2 runs the same tests on
the production stack. The admin (Team 4 channel, 6 Dec): the production block, rope and gsa files are not released yet;
keep the stand-ins marked temporary, as Team 5 does in #1291.

The 41 tests in `teams/05-architecture/tests/test_r6_lattn_reversible.py` reach the stack only through `make_stack()` and
`MidpointStack.forward`. `production_stack.py` provides those names with the same signatures, and
`run_r6_production.py` registers it in place of Team 5's `r6_reference_stack` before the test file is imported. The test
file is not edited: the runner refuses it if its sha256 differs from #1327's (`661d5d9e`, at 8408b9ca, where #1780 cut one IST time).

## What is production and what is a stand-in

| Part | Source | Status |
|---|---|---|
| Layer attention | `v5/model/lattn.py`, era-v5-review-team-04 402885f, sha256 `7d32fb36` | production; loaded and hash-checked by the test file itself |
| Block norms | `v5/model/norms.py` `RMSNorm`, sha256 `b4a0ee3d` (the same file in review-team-04 402885f and review-team-12 298fc84) | production |
| Block attention | `v5/model/mtp.py` `SlidingWindowGQA`, review-team-12 298fc84, sha256 `dff59bba` (Team 5's pin from #1291) | production; the only production attention that is public, since `gsa.py` is not released |
| `block.py` `SwiGLUMLP`, `rope.py` `RotaryEmbedding`, `gsa.py` `use_sdpa` | `teams/05-architecture/tests/r3_pin/standins.py` (#1291), sha256 `512fbc3e` | **TEMPORARY** stand-ins until the release; when the real files are found beside `mtp.py`, they are used instead |
| Midpoint machinery (`MidpointBlock.forward` and `forward_stored`, `MidpointStack`) | Team 5's `r6_reference_stack.py` (#1327), sha256 `d6ca6447` | **TEMPORARY**: the production `MidpointBlock` is not public |
| Block layout | KE2's choice, flagged | pre-norm attention then SwiGLU: `block(x) = x + a + m`, with `a = attn(norm1(x))` and `m = ffn(norm2(x + a))`; the force is `f(x) = a + m` |

A delta is `f(p_cur)`, which is both #1327's definition and `lattn.py`'s (`delta_j = block_j(x_j) - x_j`). What a delta is
in the 4-stream mHC stack is still TSAI's to say. Dropout (`cfg.dropout`) is applied to `a` and `m`, so gate 7's RNG test
has dropout inside the force. The attention shape comes from the width: 4 query heads and 2 kv heads (2 and 1 below width
32), with `head_dim = width / heads` and a 3-token window. The tests use 4 and 16 tokens, so the window is crossed in both.

**float64.** `lattn.py`, `norms.py` and `mtp.py` each compute some steps in fp32 by design (`.float()`). For gate 2 the
test file builds a float64 `lattn` by raising those casts to float64, and counts them. A float64 stack here does the same
for `norms.py` (2 casts) and `mtp.py` (3 casts). Without it, gate 2's finite differences would measure fp32 rounding, not
the backward; `tests/test_r6_production_stack.py` shows that control. Other dtypes use the files as they are.

**Attention paths.** `mtp.py` asks `gsa.use_sdpa(x)` which path to take. The stand-in answers from `R6_USE_SDPA`, and the
runner runs the whole file once per path: einsum, then `F.scaled_dot_product_attention`.

## Result

The results are in `teams/04-ke2/results/r6_production/`, rerun from a clean commit that each log names.

**39 of the 41 tests pass on both attention paths (einsum and SDPA).** Gates 1 and 3 to 8, the bf16 test, and gate 2's
input gradcheck all pass. Two fail: `test_g2_finite_differences_every_weight[1-False]` and `[2-True]`, with worst relative
gaps of 6.7e-6 and 2.6e-5 against the test's 1e-6.

The cause is the finite difference's resolution on this block, not the backward. `g2_finite_difference_check.py` measures
it on the test's own stacks (`g2_finite_difference_check.json`):

| check | heads 1 | heads 2, per-slice norm |
|---|---:|---:|
| C1: reversible backward vs ordinary autograd, every weight (max abs) | 4.3e-14 | 4.3e-14 |
| C2: 2-point difference at eps 1e-6, as the test steps it | 6.7e-6 | 2.6e-5 |
| C2: the same, with each weight restored exactly before the next | 4.6e-6 | 1.5e-5 |
| C2: eps 1e-5 / 1e-4 (weights restored) | 1.5e-5 / 1.5e-3 | 3.7e-6 / 3.7e-4 |
| C3: 4-point difference at h 1e-4 | 2.6e-7 | 2.4e-6 |

- The memory-saving backward equals ordinary autograd to 4e-14 on every weight (C1). That exactness is what gate 2 is
  there to show.
- At eps 1e-6, the worst weights are the attention's q/k projections and a norm gain, whose directional derivatives are
  about 2e-5. There, the float64 rounding of the loss divided by 2 eps is already a relative error of 1e-5. Moving the
  weights by one rounding step changes the test's 6.7e-6 to 4.6e-6 (C2).
- A larger eps removes the rounding error but adds truncation error on the attention's v projection, which grows as eps
  squared (C2). No single eps gets every weight under 1e-6.
- Why this block and not Team 5's: at init, the production-shaped block's deltas are small (RMS 0.0016 at the test's width
  8, against 0.076 for Team 5's block, C4), because `mtp.py` and the stand-in MLP use std 0.02 for every projection. Layer
  attention reads `rn(delta)`, whose derivatives scale as 1 / RMS(delta), so the loss is far more curved in the weights.

Whether gate 2's every-weight tolerance should allow for this is Team 5's and TSAI's call. The test file is not edited, and
nothing in the stand-ins was tuned to make it pass.

## Run

```
python -B teams/04-ke2/r6_production/run_r6_production.py --out teams/04-ke2/results/r6_production
python -B teams/04-ke2/r6_production/g2_finite_difference_check.py --out teams/04-ke2/results/r6_production/g2_finite_difference_check.json
python -m pytest teams/04-ke2/tests/test_r6_production_stack.py -q
```

Set `V5_REVIEW04` or `V5_REVIEW12` to use a review checkout instead of the pinned copies. Every source is hash-checked
whichever way it is found.

## When the release lands

When `block.py`, `rope.py` and `gsa.py` appear beside `mtp.py`, the adapter loads them in place of the stand-ins, as
#1291 does, and the run says so. That path has not been exercised yet, because there is no release to test against. Once
the production `MidpointBlock` is public, `make_stack()` should build it directly. The block layout above and Team 5's
midpoint machinery then drop out, and the 41 tests run again unchanged.
