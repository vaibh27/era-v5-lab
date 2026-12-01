# The folded KAS v2 head (Lab 5 design task 5, #856)

Design task 5 in the Lab 5 brief: profile the head's share of the step, and compare fused with chunked loss at batch 1
and 2. Team 6's stack (#967) refuses a fused loss for `kas_v2`, because the fused kernels read a `[V, d]` `head.weight`.
Team 6's profile in #967 (marked not final) shows the KAS head is memory-bound. This folder folds the KAS head into a
`[V, d]` weight and a `[V]` bias once per forward, so a fused loss can run on it.

**Step 1, the fold is exact: PASS on CPU and CUDA.** Step 2, the timing, was measured by Team 6 in #1123 (bring-up
numbers, see "Step 2"): fold + fused CE gives 1.21x the scored tokens/s at batch 2 and 1.12x at batch 1.

## The fold

Team 6's `KASHead` (`teams/06-performance/models/kas_v2.py`, a copy of Team 5's #717 head) computes, for N hidden
states `h`, the #765 contract:

```
logits = beta[L] * <M_pos, (h W_out).reshape(64, 32)> + unigram + (h tok_c^T) (tok_u * keep / 0.95)^T
```

Every term is linear in `h`, so the head is a linear layer whose weight depends only on the parameters and the mask:

```
Q[p*256 + b] = sum_c G[b, c] W_out[:, c*32 + p]                                                 [8192, d]
W_fold[v]    = beta[L_v] / sqrt(L_v) * sum_{p < L_v} Q[p*256 + b_vp]  +  (tok_u[v] * keep_v / 0.95) tok_c
logits       = h W_fold^T + unigram
```

`kas_fold.fold_kas_head(head)` builds `W_fold` with one `embedding_bag` over the head's own byte indices and returns
`(W_fold, unigram)`. `kas_fold.folded_class(KASHead)` is a subclass with the same parameters, buffers and `state_dict`
whose `forward()` folds and then applies one linear layer.

| | `KASHead` | Folded head |
|---|---|---|
| Values gathered per forward | ΣL × N (every byte, for every position) | ΣL × d, once (ΣL = 1,033,989 on p1536) |
| Logits | byte scores, `embedding_bag`, then fp32 passes over `[N, V]` | one matrix multiply plus a bias |
| Fused CE | refused: there is no `[V, d]` weight | runs, with weight `W_fold` and bias `unigram` |
| Dropout masks per forward | one per `head()` call: 8 under 8-chunk CE, 16 with MTP (#856) | one, shared by every CE chunk |
| Extra memory | none | `W_fold`, V × d, for one step: 512 MiB in fp32 at d = 1024, 2 GiB at d = 4096 |

The fold gathers fewer values whenever there are more positions per forward than the model width (N > d): 2× at
d = 1024 with 2,048 positions, 8× at 8,192. At 128 positions it gathers more. These ratios are computed, not measured.

Three choices in `kas_fold.py`, each covered by the check:

- `beta[L] / sqrt(L)` enters the `embedding_bag` as its per-byte weight, so no second `[V, d]` copy is kept for
  `beta`'s gradient. The weight is formed in float64, so `beta`'s gradient, a sum over all 1,033,989 bytes, also
  accumulates in float64.
- The low-rank term is one `addmm` into the byte weight.
- The mask is drawn by the head module's own `correction_row_dropout`, one `torch.rand` of shape (V, 1), so from the same
  random state the fold and `KASHead` drop the same rows. `fold(keep=...)` takes a mask passed in, as Sunil plans for
  Team 6's head.

## Result

`check_fold.py` compares the folded head with the #765 fixture, with the README equations, and with Team 6's `KASHead`
under the same parameters and mask. It also compares Team 6's fused CE on the fold with cross-entropy on `KASHead`.

| Check | Tolerance | Largest difference, CPU / CUDA |
|---|---|---|
| A1, A2: logits and `logits_dropped` vs the fixture, float64 | 1e-10 | 2.4e-16 / 2.8e-16 |
| A1, A2: the same in float32, of each row's largest logit | 1e-5 | 9.1e-8 / 9.0e-8 |
| A3: mask draws | one (V, 1) per training forward, none in eval | as required |
| A4: a derived mask that drops 10 of the 48 rows, float64 / float32 | 1e-10 / 1e-5 | 2.3e-16, 6.6e-8 / 2.2e-16, 6.6e-8 |
| A5: the fixture's `keep` passed in, `fold(keep=...)`, vs `logits_dropped`, float64 | 1e-10 | 2.4e-16 / 2.4e-16 |
| A6: the A4 mask passed in vs the same mask drawn: logits and gradients, float64 and float32; mask ignored in eval | 1e-10 / 1e-5 | 0 / 0 |
| A6: draws with a mask passed in | none | none |
| D1: gradients of the five parameters and `h` vs autograd of the README equations, float64 / float32 | 1e-10 / 1e-5 | 8.1e-16, 3.0e-7 / 8.1e-16, 2.4e-7 |
| B1, B2: logits and gradients vs Team 6's `KASHead`, float64 / float32 | 1e-10 / 1e-5 | 6.6e-16, 3.3e-7 / 2.1e-15, 2.2e-7 |
| B3: each head's `state_dict` loaded into the other with `strict=True` (into heads that start from other values), then every tensor and the logits compared | equal; 1e-10 | equal; 2.2e-16 / 2.2e-16 |
| S1: two SGD steps on both heads from the same parameters, loss and mask; after each, parameters / logits (eval and train), float64 | 1e-10 | 6.0e-16, 3.6e-15 / 4.8e-16, 3.6e-15 |
| S1: the folded logits move with each step (so nothing is kept between steps) | more than 1e-7 | 2.7 / 2.7 |
| C1: Team 6's fused CE (`linear_cross_entropy_fused`, 4 chunks) on the fold vs CE on `KASHead`, float32: loss / gradients | 1e-5 / 1e-4 | 0, 5.6e-7 / 0, 4.5e-7 |
| C2: masks drawn per forward, fold with fused CE vs `KASHead` with 4-chunk CE | fold: 1 | 1 vs 4 |
| T1: logits on all 131,072 ids vs `KASHead`, float64 / float32 | 1e-10 / 1e-5 | 5.8e-15, 5.0e-7 / 9.8e-15, 2.5e-7 |
| T2: gradients on all ids vs `KASHead`, float64 / float32 | 1e-10 / 1e-4 (float32 was 1e-5; the sum over 131,072 ids depends on the environment: 2.9e-6 on torch 2.14.1, 1.3e-5 on torch 2.6.0 and over 1e-5 on 2.9.1, so the all-ids row uses Team 6's fused-CE gradient tolerance; TSAI review of #1130) | 1.1e-14, 2.9e-6 / 4.7e-15, 1.3e-6 |
| T3: logits on all ids vs the README equations, float64 | 1e-10 | 5.8e-15 / 8.0e-15 |
| T4: the fused CE as in C1, on all ids: loss / gradients | 1e-5 / 1e-4 | 0, 2.8e-6 / 7.4e-8, 4.5e-6 |
| M1 to M6: one fold shared by the main and MTP head calls of a step (`shared_fold()`), vs two separate folds and vs `KASHead` called twice; draws, builds, guards, fused CE | as A, D, C | logits 0 / 0; gradients vs `KASHead` float64 6.6e-16 / 2.1e-15, float32 2.9e-7 / 2.2e-7; fused CE 6.0e-7 / 4.5e-7; one draw and one build (more in `../kas_v2_speed/README.md`) |

What each row compares with:
- A1 to A3 compare with the fixture's arrays, at the fixture's tolerances.
- A4, D1 and T3 are derived checks: they compare with the fixture README's equations in float64. The JSON labels them
  `derived`, and the logs mark them `[derived]`.
- The C rows use the tolerances of Team 6's own `correctness/test_ce.py` fused pair (1e-5 for the loss, 1e-4 for
  gradients).
- The T rows use Team 4's p1536 table with d = 256, seeded random parameters, and every id divisible by 5 dropped. The
  float32 T1 and T2 rows compare with `KASHead`'s float64 result, so each shows the fold's own float32 error.
  `KASHead`'s own float32 error is recorded beside them for scale. On CPU it is 2.4e-6 for `W_out`; for `beta` it is
  6.6e-7 in the committed run and up to 4.5e-6 in other runs. The fold's `beta` error is 1.7e-7 on every run.

The fault tests in `teams/04-ke2/tests/test_kas_v2_fold.py` show these references catch a wrong fold. These faults each
fail: channels and positions swapped in `W_out`, the 1/sqrt(L) scale left out, `beta` left out, and the mask ignored.

B3 and S1 were added after TSAI's review of #1069, each with a negative control in the tests:
- A fold built once and kept fails S1 after the first step.
- A folded class with one more persistent buffer fails B3's strict load in both directions.

A5 and A6 cover both mask paths, as Team 5 asked when it agreed to Team 6's planned `keep` argument (30 Nov): the mask
the fold draws itself, and a mask passed in with `fold(keep=...)`.
- The tests pass the mask in all four forms, `[V]` or `[V, 1]`, bool or float.
- In a negative control, a shifted mask changes the logits, so A6 would catch a fold that ignored the passed mask.

## Use in Team 6's stack

Wiring the fold into Team 6's stack is Team 6's call, and this folder changes no Team 6 file. One way to do it:

```python
from kas_fold import folded_class              # teams/04-ke2/handoff/kas_v2_fold/kas_fold.py

FoldedKASHead = folded_class(KASHead)          # same parameters, buffers and state_dict as KASHead
head = FoldedKASHead(rows, lengths, d, codec)

W, b = head.fold()                             # once per forward: one mask
loss = linear_cross_entropy_fused(x, W, y, bias=b, chunks=ce_chunks, ignore_index=-100)

with head.shared_fold() as (W, b):             # one fold and one mask for the whole step (main head + MTP heads)
    loss = linear_cross_entropy_fused(x_ntp, W, y_ntp, bias=b, chunks=ce_chunks, ignore_index=-100)
    loss = loss + 0.3 * linear_cross_entropy_fused(x_mtp, W, y_mtp, bias=b, chunks=ce_chunks, ignore_index=-100)
```

Team 6 wired it in #1123:
- `models/config.py` now allows `ce_impl: fused` for `kas_v2`, and `models/gpt.py` and `models/v4_kas.py` then fold the
  head once per forward and share the fold, and so one mask, between NTP and MTP.
- The fold comes from `models/kas_fold.py`, a byte-identical copy of this folder's `kas_fold.py` at `9a3cfbab` (#1069).
  Team 6's `correctness/test_kas_fold.py` checks the copy.
- The copy predates `shared_fold()` (#1130); a resync picks it up.

## Step 2: timing (Team 6, #1123)

Team 6 measured step 2 in its own runner, on the 1(b) pin: `teams/06-performance/results/v4_1c/README.md` (#1123,
merged 1 Dec 2026). That README labels them bring-up numbers:
- reduced shape (hidden 1024, 8 layers), a synthetic batch repeated every step, one 16 GB card, 2 seeds;
- the official numbers need TSAI's production shape and a lab GPU.

Each arm changes one thing from the one before, and every arm runs the head and the loss in fp32:
- A: the pin, 16 masks per step.
- A1: one mask per step.
- B: the fold plus the chunked CE.
- C: the fold plus the fused CE.

| Mean of the 2 seeds | Batch 2 | Batch 1 |
|---|---|---|
| Scored tokens/s vs the pin: A1 / B / C | 0.99x / 1.06x / **1.21x** | 1.00x / 1.01x / **1.12x** |
| Head's share of the step: A, then C | 0.79, then 0.74 | 0.78, then 0.75 |
| Peak memory: A, then C | 6.75, then 8.02 GiB | 4.84, then 6.48 GiB |

- **Only the fused CE gives a real speed-up.** The fold alone (B) gives 1.06x and 1.01x, and one mask instead of 16
  (A1) gives none.
- **The fold itself** takes 7.6 ms of the step's forward, and 28.8 ms forward + backward when timed alone.
- **The extra memory**, +1.27 GiB at batch 2 and +1.64 GiB at batch 1, is `W_fold`, its gradient and the CE's
  cached-gradient buffer. This is TSAI's open memory item.
- **The head is still 74-79% of the step** in every arm.

These are Team 6's numbers, quoted from their README. Team 4 times nothing. The head-alone speed task that followed
(TSAI, 30 Nov and 1 Dec) is in `../kas_v2_speed/`.

## Scope

This folder covers numerical agreement only and times nothing. In float32, the CPU values vary slightly between runs
because of multithreaded sums, and `KASHead`'s do too. Every run stays within the tolerances.

## Run

From the repository root:

```bash
python -I teams/04-ke2/handoff/kas_v2_fold/check_fold.py --device cpu --table --out teams/04-ke2/handoff/kas_v2_fold/results/fold_exactness_cpu.json
python -I teams/04-ke2/handoff/kas_v2_fold/check_fold.py --device cuda --table --out teams/04-ke2/handoff/kas_v2_fold/results/fold_exactness_cuda.json
python -m pytest teams/04-ke2/tests/test_kas_v2_fold.py -q          # add KE2_KAS_FOLD_FULL=1 for the all-ids rows
```

Each run takes about 7 to 15 s. Without `--table`, the run skips T1 to T4 and takes about 2 s. The run ends `OVERALL
PASS` (exit code 0), `FAIL` (1) or `STALE` (2). `STALE` means Team 6's `kas_v2.py` is no longer the file pinned in
`../kas_v2_team6/check_team6_kas_head.py`. The fold subclasses that file's `KASHead` and draws its mask with that file's
function, so a change there needs a rerun.

## Provenance

| Item | Value |
|---|---|
| Lab commit | `e5f2997b` (main, 1 Dec 2026, after #1123) |
| `teams/06-performance/models/kas_v2.py` | sha256 `6a3b1f6c…` (LF), the pin of `../kas_v2_team6/` (#1123 added `keep`; it was `4d1ad1ef…` until 1 Dec) |
| `teams/06-performance/models/linear_ce.py` | sha256 `f7295771…` (LF) |
| `kas_v2_fixture.npz` | sha256 `1d77a48e…`, as in dry run 2's manifest |
| Environment | Python 3.13.5, torch 2.14.1+cu130 (the pin in `teams/04-ke2/src/requirements.txt`), numpy 2.5.4; one CUDA GPU. `results/fold_exactness_cpu_shared_fold.json`: torch 2.6.0, CPU |

Each JSON report records these hashes, plus the sha256 of `kas_fold.py`.

## Files

| File | What it is |
|---|---|
| `kas_fold.py` | `fold_kas_head()`, `folded_class()` and its `shared_fold()` (one fold per step) |
| `check_fold.py` | the exactness check; writes a JSON report |
| `results/fold_exactness_cpu.json`, `.log` | the CPU run, with `--table` |
| `results/fold_exactness_cuda.json`, `.log` | the CUDA run, with `--table` |
| `results/fold_exactness_cpu_shared_fold.json` | the CPU run with the M checks (`shared_fold()`), without `--table`; see `../kas_v2_speed/README.md` |
| `../../tests/test_kas_v2_fold.py` | the check in the test suite, plus the mask (both paths), optimizer-step, `state_dict` and fault tests |
