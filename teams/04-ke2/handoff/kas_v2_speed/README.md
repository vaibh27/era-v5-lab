# KAS v2 head speed: Team 4's exactness side (TSAI task, 30 Nov and 1 Dec 2026)

TSAI's joint task for Team 4 and Team 6: a KAS v2 head below TSAI's fused Triton kernel's 79 ms at d 768 and 100 ms
at d 4096 (N 8,192 tokens, V 131,072, forward + backward, bf16, 1.43 GiB), at loss 1e-4 and gradients 3e-2 relative
to the fp32 head. Team 6 owns the kernel and the timing. Team 4 owns exactness. **Nothing in this folder is timed and
no speed claim is made here**: whether one fold per step or any variant saves time is Team 6's measurement. TSAI's open
targets, and what this folder gives for each:

| TSAI's target | Here |
|---|---|
| Fold once per forward, reuse W_fold for every MTP depth | `kas_fold.shared_fold()` (in `../kas_v2_fold/`): one fold and one dropout mask for the main head and the MTP heads of a step. Exact: checks M1 to M6 of `check_fold.py`, PASS |
| A deterministic backward, no atomics: production needs bit-exact resume | `check_determinism.py`, the referee: runs any candidate head twice and compares the loss bits and every gradient with `torch.equal`, under torch's default and deterministic algorithms, and checks loss and gradients against Team 6's `KASHead` in float64. Timing rows count only for candidates that pass it |
| W_fold in bf16 with fp32 accumulation, or a fold chunked over V | `fold_variants.py`: both in plain torch, checked by the referee. The chunked fold is exact. The bf16 W_fold meets TSAI's loss tolerance at d 768 with init-scale parameters and misses it at d 256 or with stress-scale parameters (below) |
| TSAI's kernel arithmetic | `fold_variants.kernel_numerics_logits`: the kernel's design (bf16 cell table, fp32 sums) in plain torch, so a Triton version has a reference to match to summation-order noise, and the bit-equal test to pass |

The plain words: the old head writes every score on paper and reads it back; TSAI's kernel never writes the big table,
but adds the gradient up in a race (fp32 atomics), so the bits can differ between two identical runs. Production
resumes from checkpoints and must reproduce the same bits, so a backward that adds in a fixed order is required. The
referee is the scale that tells whether a candidate does.

## The shared fold

`folded_class(KASHead)` now has `shared_fold(keep=None)`:

```python
head = folded_class(KASHead)(rows, lengths, d, codec)
with head.shared_fold() as (W, b):                       # one fold, one mask, for the whole step
    loss = linear_cross_entropy_fused(h_ntp, W, y_ntp, bias=b, chunks=c)
    loss = loss + 0.3 * linear_cross_entropy_fused(h_mtp, W, y_mtp, bias=b, chunks=c)
    # or head(h_ntp), head(h_mtp): both reuse W and b
```

Inside the block every `forward()` and `fold()` reuses the one `(W, b)`; autograd sums the uses, so the gradients
equal those of separate folds with the same mask. A different `keep` inside, a train/eval change inside, or a nested
block raises. Nothing stays on the module after the block, so `state_dict`, the strict round trip (B3) and the
optimizer-step rule (S1) are unchanged. Team 6's model calls the head twice per step (next token and MTP, `v4_kas.py`);
with the shared fold that is one fold build per step instead of two (a count, not a timing; the time it saves, if any,
is Team 6's measurement).

New checks in `../kas_v2_fold/check_fold.py` (CPU, torch 2.6.0, `results/fold_exactness_cpu_shared_fold.json`):

| Check | Tolerance | Largest difference |
|---|---|---|
| M1: main-head and MTP-head logits through the shared fold vs two separate folds, eval and train, float64 / float32 | 1e-10 / 1e-5 | 0 / 0 |
| M2: gradients of CE(main) + 0.3 CE(MTP) through the shared fold vs two separate folds, and vs `KASHead` called twice, float64 / float32 | 1e-10 / 1e-5 | 5.5e-16, 2.2e-15 / 3.8e-7, 2.2e-6 |
| M3: mask draws for the two forwards, inside vs outside the block | train 1 vs 2, eval 0 vs 0 | as required |
| M4: fold builds for the two forwards, inside vs outside the block | 1 vs 2 | as required |
| M5: a different keep, a mode change and nesting raise; `state_dict` the same before, inside and after | all | all |
| M6: Team 6's fused CE for main and MTP on one shared (W, b) vs `KASHead`'s two losses, float32: loss / gradients; draws and builds | 1e-5 / 1e-4; 1 and 1 | 0, 1.8e-6; 1 and 1 |

The committed all-ids record `results/fold_exactness_cpu.json` is `yasirreshi`'s torch 2.14.1 run and is unchanged.
The all-ids float32 gradient row (T2) is environment dependent (2.9e-6 on torch 2.14.1, 1.3e-5 on torch 2.6.0, over 1e-5
on 2.9.1; TSAI, #1130), so it now uses Team 6's fused-CE gradient tolerance, 1e-4; with that the full `--table` run
passes on torch 2.6.0 too. The fixture rows keep 1e-5.

## The referee

```bash
python -I teams/04-ke2/handoff/kas_v2_speed/check_determinism.py --threads 6                       # 48-token fixture
python -I teams/04-ke2/handoff/kas_v2_speed/check_determinism.py --table --d 768 --n 64 --threads 6  # all p1536 ids, stress-scale parameters
python -I teams/04-ke2/handoff/kas_v2_speed/check_determinism.py --table --d 768 --n 64 --init-scale --threads 6  # KASHead init scales
python -I teams/04-ke2/handoff/kas_v2_speed/check_determinism.py --device cuda --table --d 768 --n 8192 --init-scale \
       --candidate triton=teams/06-performance/<path>.py:factory --out report.json                  # Team 6's kernel
python teams/04-ke2/handoff/kas_v2_speed/check_team6_arms.py --widths 768,4096 --tokens 8192 \
       --out report.json                  # every arm Team 6 times (their bench on main; --lab for another tree)
```

A candidate is `factory(spec) -> (module, loss_fn, "fp32" | "bf16")`; `loss_fn(h, y, keep)` returns the mean
cross-entropy and the module exposes `W_out`, `beta`, `unigram`, `tok_u`, `tok_c`. Tolerance classes: fp32 is Team 6's
fused-CE pair (loss 1e-5, gradients 1e-4); bf16 is TSAI's (loss 1e-4, gradients 3e-2). The loss tolerance is applied to
the absolute difference, as TSAI quoted it ("within 4.2e-5"); the relative value is reported beside it. With `--table`
the parameters are `check_fold.py`'s stress values (unit-scale unigram, beta 1 +- 0.25, tok_u about 50 times its init),
chosen there so a wrong term shows; `--init-scale` uses `KASHead`'s init scales, the scale a fresh head trains from.

Results on CPU, 6 threads, torch 2.6.0, every id divisible by 5 dropped, training mode, N 64 (`results/referee_*.json`):

| impl | class | bit-equal twice, default | bit-equal twice, deterministic | loss abs, d 768, init scale | loss abs, d 768, stress scale | grad rel (worst of both) | result |
|---|---|---|---|---|---|---|---|
| `kashead_fp32` (the gather head) | fp32 | **no** (yes on the 48-token fixture) | yes | 3.1e-7 | 1.1e-6 | 7.5e-6 | PASS |
| `fold_fp32` | fp32 | yes | yes | 3.1e-7 | 1.1e-6 | 2.5e-5 | PASS |
| `fold_fused_ce_fp32` (fold + Team 6 cached-gradient CE) | fp32 | yes | yes | 6.5e-7 | 1.4e-7 | 2.5e-5 | PASS |
| `fold_chunked_over_V` (fold 4,096 rows at a time, recompute in backward) | fp32 | yes | yes | 3.1e-7 | 8.2e-7 | 4.2e-6 | PASS |
| `fold_bf16_inputs_fp32_acc` (W_fold and h in bf16, fp32 accumulation) | bf16 | yes | yes | **5.0e-5** | 4.6e-4 | 5.3e-3 | PASS at init scale, FAIL at stress scale and at d 256 (2.5e-4 init, 1.5e-4 stress) |
| `kernel_numerics_bf16_fp32_acc` (TSAI's kernel arithmetic in torch) | bf16 | yes | yes | **2.4e-5** | 4.3e-4 | 4.2e-3 | PASS at init scale, FAIL at stress scale and at d 256 (2.1e-4 init, 2.1e-4 stress) |

Three things this says:
1. On a multi-threaded CPU the gather head is not bit-repeatable with torch's default algorithms (its `embedding_bag`
   backward sums in thread order); it is under `torch.use_deterministic_algorithms(True)`, which Team 5's trainer
   sets. Every fold path is bit-repeatable either way: its backward is GEMMs plus one `embedding_bag` over the fold.
2. The bf16 rows pass the gradient tolerance everywhere and pass the absolute loss tolerance at d 768 with init-scale
   parameters (5.0e-5 and 2.4e-5; TSAI's kernel is quoted at 4.2e-5), but miss it at d 256 or with the stress-scale
   parameters, by 2 to 5 times. The bf16 loss error is a bias of the rounded weights (it did not shrink from N 64 to
   N 256), so it depends on the width and the parameter scale, not on the token count. The rows that count are Team 6's
   GPU rows at N 8,192 with the parameter scale of the real head; the referee's `--init-scale` is the setting to use.
3. The fold is 2.5e-5 off `KASHead` in float32 gradients at d 768 on this CPU, over the 1e-5 bar `check_fold.py` uses
   and under Team 6's 1e-4 fused-CE bar; `check_fold.py`'s committed CUDA run has 1.3e-6 for the same row.

What the referee does not do: time anything (Team 6's runner), apply a softcap (the reference `KASHead` has none; add
it to the reference and the candidate together when Team 6's kernel has it), or run TSAI's shapes on CPU (N 8,192 is a
GPU run; `--n 64` here).

## Team 6's timed arms at TSAI's shape (1 Dec)

`check_team6_arms.py` runs every arm that Team 6's `bench_kas_head.py` registers through the referee. It uses Team 6's
own arm builders, with the same autocast setting as their timed loop. Its default is Team 6's bench on main
(`teams/06-performance/jobs/bench_kas_head.py`, merged with #1167); the full run on main is in "The referee on main's
bench" below.

The rows in this section were run on Team 6's bench at `626d078e`, from a byte-identical copy that sat in `vendor/`
(sha256 pinned, TSAI's review of #1139) until the bench reached main. The copy is now removed; to rerun these rows
exactly, check out `vaibh27/era-v5-lab@626d078e` and pass that tree with `--lab`. The shape is TSAI's (N 8,192,
V 131,072, d 768 and 4096), with the `--init-scale` parameters and no vocabulary dropout, as Team 6's timed loop runs.
Two additions make the referee run at this shape:

- The float64 reference is computed in token chunks of 512, because the one-piece float64 logits alone are 8 GiB. A
  mean cross-entropy is the sum of the chunks' sums divided by N, so chunking changes nothing. Row R1 checks the chunked
  reference against the one-piece one: at most 3.1e-15.
- Arms with the softcap are compared with the softcapped reference, 15 * tanh(z / 15). These are `gather_cap` now, and
  Team 6's fused `kas_*` kernels once their bench registers them.
- Team 6's MTP arms (vaibh27/era-v5-lab#113, merged into their `g6/dev`) take the sum of the main head's and 3 MTP
  heads' losses. They are compared head by head in float64, with each head's dL/dh, and the report records the fold
  (or table) builds per forward. **The loss gate is per head** (TSAI's ruling, 1 Dec):
  - Each head's loss must be within 1e-4. The referee reads each head's loss from the arm's `head_losses`.
  - The sum is reported as information only and never fails an arm, because a sum can hide errors of opposite sign.
  - A bench that does not record each head's loss cannot pass an MTP arm.
  - These arms were not in the bench at `626d078e`. Their rows are below ("Team 6's new arms").

Results (bench `626d078e`) are in `results/team6_arms_n8192_init.{json,md,log}`: torch 2.14.1, triton 3.8.0, one CUDA
GPU. Nothing is timed here. A dense arm's weight is a copy of the fold, so only its loss and dL/dh are compared.

Each row names its dtype: fp32 throughout; bf16 matmuls under autocast; or bf16 inputs cast by the arm. All three
accumulate in fp32. **An arm counts only if it is within TSAI's gate, gives the same bits twice under both
settings, and ran on the pinned `kas_v2.py`**:
- Same bits twice, because production resumes bit-exact (TSAI's review of #1139).
- The pinned `kas_v2.py`, because the arm and the float64 reference both use Team 6's `KASHead` from the tree under
  test (TSAI's review of #1163).

The fp32 rows are also held to the referee's fp32 class.

| arm | dtype (maths) | loss diff vs fp64, d 768 / 4096 | grad rel vs fp64 (worst tensor), d 768 / 4096 | bit-equal twice: default / deterministic | TSAI's gate | counts |
|---|---|---|---|---|---|---|
| `gather` | fp32 throughout | 4.9e-7 / 2.3e-8 | 1.8e-6 / 2.3e-6 | Y / Y | PASS, and the fp32 class | yes |
| `gather_cap` (softcap 15) | fp32 throughout | 2.4e-7 / 1.0e-7 | 2.3e-6 / 2.4e-6 | Y / Y | PASS, and the fp32 class | yes |
| `fold_cached` | bf16 matmuls (autocast) | 3.3e-6 / 2.7e-5 | 1.2e-2 / 1.5e-2 (dL/dh) | Y / Y | PASS | **yes** |
| `fold_liger` | bf16 inputs (cast by the arm) | 3.3e-6 / 2.7e-5 | **4.0e-2 / 3.2e-2 (`beta`)** | Y / Y | **FAIL** | no |
| `fold_cce` | bf16 inputs (cast by the arm) | 3.3e-6 / 2.7e-5 | 1.7e-2 / 1.0e-2 (`beta`) | **N / N** | PASS | **no**: not bit-repeatable |
| `dense_cached` | bf16 matmuls (autocast) | 3.3e-6 / 2.7e-5 | 1.2e-2 / 1.5e-2 (dL/dh only) | Y / Y | PASS | yes |
| `dense_liger` | bf16 inputs (cast by the arm) | 3.3e-6 / 2.7e-5 | 6.5e-3 / 8.6e-3 (dL/dh only) | Y / Y | PASS | yes |
| `dense_cce` | bf16 inputs (cast by the arm) | 3.3e-6 / 2.7e-5 | 5.0e-3 / 4.6e-3 (dL/dh only) | **N / N** | PASS | **no**: not bit-repeatable |

What the rows say:

1. **`fold_cached` is the only fold arm that counts**: it passes the gate and gives the same bits twice under both
   settings. It is the deterministic row to beat on time: 1.33× and 1.37× the dense floor on Team 6's GPU, where the
   floor `dense_cached` does the same maths (bf16 matmuls under autocast).
2. **`fold_liger` misses the gradient gate at both widths, on `beta`**, with `W_out` at 2.0e-2. The cause was tested with
   `check_liger_beta_cause.py`:
   - Team 6's vendored Liger allocates `grad_weight = torch.zeros_like(weight)`, which is bf16 here. Each of its 16 token
     chunks adds into it with an in-place `addmm`, so dL/dW_fold is accumulated in bf16.
   - Take the exact float64 dL/dW_fold, accumulate it in bf16 over 16 chunks, and push it back through the fold: `beta`
     is off by 3.9e-2 and `W_out` by 2.0e-2. The measured `fold_liger` values are 4.0e-2 and 2.0e-2.
   - Rounding the exact dL/dW_fold to bf16 once gives only 1.5e-4 on `beta`. So the gap comes from accumulating in bf16,
     not from storing in bf16. `beta`'s gradient is a sum over all 1,033,989 bytes with heavy cancellation, so it shows
     the error first.
   - `check_liger_fp32_grad.py` tests the fix. It runs the same arm with only that accumulator in fp32: one
     `torch.addmm(..., out_dtype=torch.float32, out=grad_weight)` into an fp32 buffer.
     - It **passes at both widths**. `beta` is 1.7e-2 / 1.0e-2 and `W_out` 7.2e-3 / 5.2e-3, and it still gives the
       same bits twice under both settings (`results/liger_fp32_grad_n8192_init.json`).
     - The buffer costs 1 GiB more than bf16 at d 4096 (192 MiB at d 768).
     - Whether to change Team 6's file, and its timing, are Team 6's.
   - `dense_liger` passes only because a dense arm is checked on dL/dh alone. Its weight gradient is accumulated the
     same way.
3. **The CCE arms are within the gate but do not count: no two identical runs give the same gradients, under either
   setting.**
   torch's deterministic mode flags no op, because the order-dependent sums are inside the Triton kernel. The same holds
   for any kernel with float atomics, TSAI's included. Only the bit-equal test catches it, not the deterministic flag.
4. The loss difference is the same, to 9 digits, for every bf16 arm at a given width. It comes from rounding h and
   W_fold to bf16, which every bf16 arm does the same way.

**Team 4's sign-off sheet for Team 6's K1 rows** (`results/signoff_k1_a100.md`, made by `make_table.py`) puts Team 6's
GPU timing beside these rows, in TSAI's table form. The table itself is Team 6's (K5); this sheet is its exactness
side:

- The timing JSON is Team 6's `results/kas_head/a100.json`, on `jssunil:g6/w5-kas-k1-rows` at `a8283421`, with sha256
  `3119c8ff…`. It was made by bench `626d078e`.
- Team 6 timed its own parameter values, and the exactness above uses the init scale. Time does not depend on the
  values.
- Each row names its dtype. × dense divides by `dense_cached`, which runs bf16 matmuls under autocast, so for the fp32
  rows (`gather`, `gather_cap`) the ratio compares different maths.
- A row counts ("in table": yes) only if it passes the gate, gives the same bits twice under both settings, and
  ran on the pinned `kas_v2.py`. A FAIL, a non-repeatable row or a row off the pin is "no".

### Team 6's new arms, 1 Dec evening: `kas_v10`, MTP, the fold resync, `kas_stream`

Team 6 sent three commits for Team 4's referee before their upstream PR. Each one was run with Team 6's own bench and
`teams/06-performance` at that commit (`--bench`, `--lab`), our float64 reference, and the per-head MTP gate.

The commits:
- `vaibh27/era-v5-lab@2939fa28` (`g6/dev`, vaibh27/era-v5-lab#119 merged): the fused Triton kernel `kas_v10` and its MTP arms, plus the
  fold MTP arms of vaibh27/era-v5-lab#113.
- `jssunil/era-v5-lab@5fc55c6b` (tip PR vaibh27/era-v5-lab#120): `fold_chunked`, which is this folder's `chunked_fold_ce`, and
  `fold_mtp3_shared` through `shared_fold()`. Their copy of `kas_fold.py` matches ours apart from its attribution
  header.
- `jssunil/era-v5-lab@80d038ce` (tip PR vaibh27/era-v5-lab#115): `kas_stream`. Its `kas_v2.py` is `4d1ad1ef…`, from before the `keep`
  argument, not the pinned `6a3b1f6c…`. So its rows do not count there. They count at #1167's head `e2e6b6be`,
  which has the pinned file (below).

Reports: `results/team6_{2939fa28_kas_v10,5fc55c6b_fold_resync,80d038ce_kas_stream}_n8192_init.{json,md,log}`. Same
shape and parameters as above (N 8,192, `--init-scale`), one CUDA GPU; nothing is timed here.

| arm (commit) | dtype (maths) | loss vs fp64, d 768 / 4096 (MTP: worst head; sum as info) | grad rel vs fp64 (worst tensor), d 768 / 4096 | builds per forward | bit-equal twice | gate | counts |
|---|---|---|---|---|---|---|---|
| `kas_v10` (`2939fa28`), softcap 15 | bf16 inputs cast by the arm (fused Triton kernel) | 2.1e-5 / 4.9e-5 | 9.0e-3 / 7.0e-3 | – | Y / Y | PASS | **yes** |
| `kas_v10_mtp3_shared` (`2939fa28`) | bf16 inputs cast by the arm (fused Triton kernel) | per head ≤ 2.2e-5 / 5.9e-5; sum 3.0e-6 / 1.3e-4 | 7.1e-3 / 9.2e-3 | **1** table build | Y / Y | PASS | **yes** |
| `kas_v10_mtp3_perhead` (`2939fa28`) | bf16 inputs cast by the arm (fused Triton kernel) | per head ≤ 2.1e-5 / 5.9e-5; sum 3.0e-6 / 1.3e-4 | 9.0e-3 / 7.1e-3 | 4 | Y / Y | PASS | yes |
| `fold_mtp3_shared` (`2939fa28`, and `5fc55c6b` through `shared_fold()`) | bf16 matmuls (autocast) | per head ≤ 8.5e-6 / 4.0e-5; sum 1.4e-6 / 5.9e-5 | 1.2e-2 / 1.5e-2 | 1 fold | Y / Y | PASS | yes |
| `fold_mtp3_perhead` (`2939fa28`) | bf16 matmuls (autocast) | per head ≤ 8.5e-6 / 4.0e-5; sum 1.4e-6 / 5.9e-5 | 1.2e-2 / 1.5e-2 | 4 | Y / Y | PASS | yes |
| `dense_mtp3` (`2939fa28`) | bf16 matmuls (autocast) | per head ≤ 8.5e-6 / 4.0e-5; sum 1.4e-6 / 5.9e-5 | dL/dh only: 1.2e-2 / 1.5e-2 | – | Y / Y | PASS | yes |
| `fold_chunked` (`5fc55c6b`) | fp32 throughout | 4.9e-7 / 2.3e-8 | 2.6e-6 / 6.4e-6 | – | Y / Y | PASS, and the fp32 class | yes |
| `kas_stream` (`80d038ce`), softcap 15 | bf16 inputs cast by the arm (bf16 GEMMs) | 3.6e-6 / 2.7e-5 | 2.3e-2 (`beta`) / 5.2e-3 | – | Y / Y | PASS | **no** at `80d038ce` (not the pinned `kas_v2.py`); **yes** at `e2e6b6be` (below) |

What the rows say:
1. **`kas_v10` passes and counts** at both widths: within TSAI's gate, the same bits twice under both settings, and
   no atomics. It is the fastest row Team 6 has timed (their GPU: 0.415× / 0.199× dense, peak 0.95 GiB at d 4096; Team
   6's numbers, not measured here).
2. **The MTP arms pass under TSAI's per-head gate.**
   - At d 4096, `kas_v10_mtp3_shared` has every head within 5.9e-5 (4.9e-5, 3.8e-5, 5.9e-5, 5.7e-5).
   - Its sum is 1.3e-4: over 1e-4, but information only by the ruling. Gated on the sum, it would have failed, as in
     Team 6's run.
   - The shared arms build the table or fold once per forward (1 against 4 per head), which confirms Team 6's
     `mtp_table_share=Y`.
3. **`fold_mtp3_shared` gives the same values** through Team 4's `shared_fold()` (`5fc55c6b`) as through vaibh27/era-v5-lab#113's own
   fold-once (`2939fa28`). So the resync changes nothing.
4. **`fold_chunked` is exact to fp32**, as `chunked_fold_ce` is on the referee's CPU rows above.
5. **`kas_stream` passes the gate, and counts at #1167's head.** At `80d038ce` its tree's `kas_v2.py` is `4d1ad1ef…`,
   not the pinned `6a3b1f6c…` (TSAI's review of #1163), so those rows do not count. At `e2e6b6be` the file is the
   pinned one, and the rerun gives the same values (next section).
   - Its closest margin is `beta` at d 768: 2.3e-2 against 3e-2.
   - `beta`'s gradient sums over all 1,033,989 bytes, so it is the most sensitive tensor, as with Liger. This is an
     observation; no cause is claimed.

### Team 6's upstream PR #1167 at `e2e6b6be`: the rerun at the squashed head

TSAI's review of #1167 (item 6) asks Team 4 to rerun the referee at the squashed head. The nine arms above were run on
`teams/06-performance` at `vaibh27/era-v5-lab@e2e6b6be` (#1167's head), with Team 6's bench at that commit and this
referee from main. Same shape, parameters and GPU as the rows above. Report:
`results/team6_e2e6b6be_pr1167_n8192_init.{json,md,log}`.

- **All 18 rows pass and count** (9 arms, d 768 and 4096). Each one is within TSAI's gate, gives the same bits twice
  under both settings, and ran on the pinned `kas_v2.py` (`6a3b1f6c…`).
- **Every value is the same as in the signed-off rows above.** Loss, gradient and per-head errors, the bit-equal
  columns and the builds per forward were compared field by field at full float precision.
- **The only change is `kas_stream`'s count**, now yes, because this tree has the pinned `kas_v2.py`.

What changed since the signed-off commits, as #1167 lists it, checked file by file:
- `kernels/kas_head/v10.py`: one line moves. `ctx.uni_dtype` is now recorded before the forward casts the unigram to
  fp32, which changes only the dtype of a bf16 unigram's gradient.
- `jobs/bench_kas_head.py`: `5fc55c6b`'s version plus 3 lines. MTP arms are built only for versions whose
  `kas_head_ce_multi` takes `on_table_build`, so `kas_stream` has no MTP arm.
- `correctness/test_kas_v10.py`: one new test.
- Byte-identical to the signed-off commits: `stream.py` (`80d038ce`), `kas_fold.py` (`5fc55c6b`), `_common.py`,
  `__init__.py` and `kas_v2.py` (`2939fa28`).

sha256 (LF) of the files under test at `e2e6b6be`:

| file (`teams/06-performance/`) | sha256 |
|---|---|
| `kernels/kas_head/v10.py` | `126031bc725d6bd4f12ce1b6751ddf886054dc9a638436bc2bf174851924a994` |
| `kernels/kas_head/stream.py` | `e6c123f12303782e800d22b2beb88e0b5dd1de9fbc8987c8056f74083351d754` |
| `kernels/kas_head/_common.py` | `4bccc2daaa1449d1f6a16ec59cd354adc84a34fe4a968183a977613cde6b08c0` |
| `jobs/bench_kas_head.py` | `7bcfdb1cfd8b183e6d7c3b2cfe1effad7a46ff7bdf721c627b9f7b2659b17d88` |
| `models/kas_v2.py` | `6a3b1f6cffbc64eb8fb5fb9926ca747102c9244c4cda814c38f2a7f56e128115` |
| `models/kas_fold.py` | `8dc27a0c6338a3a8073521aff3240be54374c14059ec15194e7c42182ae67888` |

The report's provenance records the commit, the bench's and `kas_v2.py`'s sha256, and the referee's own sha256.

### #1167 at `7a524a36`: the rerun after TSAI's kernel checklist

Team 6 changed the kernels for TSAI's kernel checklist, and #1167's head moved to `vaibh27/era-v5-lab@7a524a36`. TSAI's
comment of 1 Dec, 17:24 UTC lists Team 4's referee at this head first among the items left before approval. The same
nine arms were run with the same settings, Team 6's bench at this commit, and this referee from main (sha256 `4b0af3b5…`,
unchanged). Report: `results/team6_7a524a36_pr1167_n8192_init.{json,md,log}`.

- **All 18 rows pass and count**: within TSAI's gate, the same bits twice under both settings, on the pinned
  `kas_v2.py`.
- **No value differs from `e2e6b6be`**, and so none differs from the signed-off rows. Every field was compared at full
  float precision. At this shape, the checklist changes leave the bf16 and fp32 results of these arms unchanged, as
  Team 6 states.
- **Rerun at `f4394697`**, #1167's head after TSAI's follow-up (`1dbf4933`) and Team 6's CUDA checklist log: all 18
  rows pass and count, and no value differs from `7a524a36`. Report:
  `results/team6_f4394697_pr1167_n8192_init.{json,md,log}`.
  - From `7a524a36` to `f4394697`, only these change: `correctness/test_kas_stream.py`,
    `correctness/test_kas_v10_checklist.py`, `jobs/kas_head_checklist.py`, `PROOF.md`, and Team 6's
    `results/kas_head/cuda_checklist_a100_v10.{log,json}`.
  - Every file under test has the sha256 in the table below at both heads.

What changed from `e2e6b6be` in the files under test (from the diff; the descriptions are #1167's):
- `kernels/kas_head/v10.py` (+120 / −64): an fp64 path for gradcheck, int64 row offsets, masked token columns zeroed
  in the backward, N = 0, and a target guard (a device assert, or a ValueError with `check_targets=True`).
- `kernels/kas_head/stream.py` (+25 / −15): bad targets raise, and an fp64 path.
- `kernels/kas_head/_common.py` (+13 / −5): cached metadata is rebuilt when the byte table is replaced or written in
  place (TSAI's F7). `segment_dbeta` uses an exact 1/sqrt(L) on the fp64 path only.
- `jobs/bench_kas_head.py` (+6 / −17): the report's TSAI ratio column is removed; no arm changes.
- Unchanged: `kas_v2.py` (pinned `6a3b1f6c…`), `kas_fold.py`, `__init__.py`.

sha256 (LF) of the files under test at `7a524a36` and `f4394697`:

| file (`teams/06-performance/`) | sha256 |
|---|---|
| `kernels/kas_head/v10.py` | `40ef9c709ed6f63450c9155947fcdf19ae15f53c1ef58e9261608e9b33325db9` |
| `kernels/kas_head/stream.py` | `b7958b7a644fb8664a96bbdfe6847c086f36477265e392ea23b3a4a327f0c899` |
| `kernels/kas_head/_common.py` | `bf0a325aae7a9f028571ecad1fc98329d9adc1fc0317ad1a479031c7c65e2860` |
| `jobs/bench_kas_head.py` | `0f75a36ad20326b1f6a301af7a65094d24cd4c851587fae265aa1cb90ff47b9a` |
| `models/kas_v2.py` | `6a3b1f6cffbc64eb8fb5fb9926ca747102c9244c4cda814c38f2a7f56e128115` |
| `models/kas_fold.py` | `8dc27a0c6338a3a8073521aff3240be54374c14059ec15194e7c42182ae67888` |

### The referee on main's bench (`d5aaaf07`, after #1167)

TSAI merged #1167 on 2 Dec and adopts `kas_v10` as the production head. Main's `teams/06-performance` at `d5aaaf07`
is #1167's head `f4394697`, file for file. The referee's default is now Team 6's bench on main, and `vendor/` is gone.
One run covers every arm the bench registers (16 arms, d 768 and 4096, the settings above):
`results/team6_d5aaaf07_main_n8192_init.{json,md,log}`.

- **26 of 32 rows count.** The 6 that do not are the known ones: `fold_liger` fails the gradient gate (`beta`, 4.0e-2 /
  3.2e-2; the fp32-accumulation fix is tested above), and `fold_cce` and `dense_cce` are not bit-repeatable. The
  report's overall result is FAIL because of `fold_liger`, as the `626d078e` report's was.
- **Every value equals the earlier report for the same arm**, compared field by field at full float precision: the
  seven arms of the `626d078e` bench (`results/team6_arms_n8192_init.*`) and the nine of `f4394697`. The one exception
  is `fold_cce`'s gradient error, which moves in the last digits (1.72769e-2 to 1.72737e-2 at d 768) because that arm
  is not bit-repeatable.
- The bench's sha256 is `0f75a36a…`, as at `f4394697`; `kas_v2.py` is the pinned `6a3b1f6c…`. Team 6's Liger file
  (`kernels/triton_liger.py`, `7bff3194…`) is the one `check_liger_fp32_grad.py` patched, so that result still applies.
- The sign-off sheet (`results/signoff_k1_a100.md`) stays as it is: it pairs Team 6's GPU timing from bench
  `626d078e` with the referee's rows from the same bench.

### `kas_v10` with vocabulary dropout on (3 Dec)

The rows above run with no token mask, as Team 6's timed loop does. Training does not. In the 1(b) pin's V4 step with
`ce_impl: kas_v10` (#1219, `models/v4_kas.py` `_kas_v10_loss`), the head is in training mode with `tok_dropout` 0.05,
and `kas_head_ce_multi` draws one `tok_u` row mask per step and shares it between the NTP head and the MTP head (weights
1 and 0.3). `check_kas_v10_dropout.py` runs that path against Team 6's `KASHead.forward(h, keep)` in float64 with the
same mask, at N 8,192, V 131,072, d 768 and 4096, at KASHead's init scales and at `check_fold.py`'s stress scale:
`results/kas_v10_dropout_n8192.{json,md,log}` (main `02cc27c7`; `kas_v2.py` is the pinned `6a3b1f6c…`, `v10.py` is
`40ef9c70…` as at `f4394697`, `_common.py` is `cbc831da…` after #1216, `v4_kas.py` is `62211be9…` after #1219; the
report has the full hashes).

- **The mask:** one [V, 1] row mask K, drawn as `correction_row_dropout` draws it (seed 1234): 6,551 of 131,072 rows
  dropped, and about 400 of each head's 8,192 targets fall on a dropped row.
- **A dropped row gets no gradient.** In all 16 masked rows the largest `tok_u` gradient over the dropped rows is
  exactly 0, as in the float64 reference.
- **The kernel's own draw is K, and both heads share it.** `v4_kas_v10_drawn` makes the call `_kas_v10_loss` makes
  (`keep=None`, training) after seeding the CUDA generator. Its loss and every gradient equal those of
  `v4_kas_v10_keep` (K passed to the call for both heads) bit for bit, at all four settings.
- **The mask adds no error.** Each setting has a no-mask control (the same call with `tok_dropout` 0, against the
  reference without a mask), and the masked errors are the control's size. Every row is bit-equal twice under default
  and deterministic algorithms.
- **Init scale: all 10 rows pass and count.**
- **Stress scale, d 4096: the bf16 V4 rows miss the loss gate on the MTP head** (1.1e-4 against 1e-4), and the no-mask
  control misses it by more (1.3e-4). The softcap-15 arm and the fp32 cells pass. This is bf16 cell arithmetic without
  a softcap at stress-scale parameters, the pattern `kernel_numerics_bf16_fp32_acc` shows above (PASS at init scale,
  FAIL at stress), not the mask. At stress scale, d 768, every row passes.
- **The check would see a mask that is ignored.** At init scale K moves the float64 loss by only 4.0e-6 / 5.0e-5
  (d 768 / 4096), under the 1e-4 gate, but it moves the `tok_u` gradient by 0.89 / 0.71 and the `tok_c` gradient by
  0.22 / 0.24 relative, against a gate of 3e-2. At stress scale it moves the loss by 3.3e-2 / 3.0e-2.

Loss abs vs float64 per head (NTP / MTP); largest gradient error, relative:

| scale, d | `kas_v10_keep` (softcap 15, one head) | `v4_kas_v10_keep` = `v4_kas_v10_drawn` (bf16 cells) | `v4_kas_v10_fp32_keep` | no-mask control (bf16 cells) |
|---|---|---|---|---|
| init, 768 | 2.2e-5; 9.1e-3 | 2.2e-5 / 5.2e-6; 8.0e-3 | 6.4e-7 / 4.7e-7; 3.4e-6 | 2.1e-5 / 7.2e-6; 8.1e-3 |
| init, 4096 | 5.0e-5; 7.0e-3 | 5.3e-5 / 5.4e-6; 9.0e-3 | 6.3e-8 / 6.6e-7; 3.7e-6 | 5.3e-5 / 4.3e-6; 9.1e-3 |
| stress, 768 | 7.1e-5; 6.8e-3 | 7.2e-5 / 3.5e-5; 8.2e-3 | 9.0e-8 / 1.0e-6; 3.2e-6 | 3.2e-5 / 4.4e-5; 7.6e-3 |
| stress, 4096 | 1.4e-6; 6.0e-3 | 4.4e-6 / **1.1e-4**; 9.5e-3 | 4.1e-7 / 1.3e-6; 3.6e-6 | 5.0e-6 / **1.3e-4**; 9.0e-3 |

Not covered: trained parameter values, other mask seeds, the V4 body and the optimizer step (V4 needs fla), timing.

### What these rows do not cover

Every report lists these under `not_covered` (TSAI's review of #1163):
- **Parameters:** KASHead's init scales only (`--init-scale`), not trained values.
- **No token mask:** vocabulary dropout is off, as in Team 6's timed loop. `check_fold.py` covers the fold's mask
  paths, and `check_kas_v10_dropout.py` (above) covers `kas_v10` with the mask on.
- **One shape:** N 8,192 tokens, V 131,072 (p1536), d 768 and 4096.
- **One GPU class per report:** the CUDA device it ran on.
- **Nothing timed:** ms and peak memory are Team 6's measurements.

### For the fused kernel's deterministic backward (computed, not measured)

`count_scatter_writes.py` counts, on the p1536 table, how many cell-gradient writes a fused backward needs per token
(`results/scatter_writes_p1536.json`):

- TSAI's kernel adds one fp32 atomic per (row, byte position): sum(L) = 1,033,989 per token.
- With TSAI's sort (length, then bytes), summing the rows of a tile that hit the same cell first leaves 113,021
  writes with 128-row tiles (9.15× fewer), 164,871 with 64 (6.27×), and 231,516 with 32 (4.47×).
- Summing only neighbouring rows gives about 2.6–2.7×.
- Only 3,036 of the 8,192 cells are used at all.
- The merged partial sums can then be added per cell in a fixed order. The result has the same bits on every run, and
  no atomics are needed, which is TSAI's open target.

## Team 6's harness, and how this fits beside it

Team 6's `teams/06-performance/jobs/bench_kas_head.py` (on main since #1167) is the timing table in TSAI's form, and it
carries a `det` column (two identical fwd + bwd bit-equal) and TSAI's gates. The referee adds what a timing harness
should not have to: the deterministic-algorithms mode, the init-scale vs stress-scale parameters, a CPU run for
exactness without a GPU, and the `--candidate` hook, so a kernel can be checked before it earns a timing row. Team 6's
copy `models/kas_fold.py` was refreshed to #1130's version (with `shared_fold()`) by vaibh27/era-v5-lab#120, which
reached main in #1167. From Team 6's first GPU rows, two exactness notes for the table: `fold_liger` fails the
gradient gate at d 768 (3.5e-2 against 3e-2, a Liger bf16 effect that `dense_liger` shares), and `fold_cce` is not
bit-repeatable (`det` N), so as it stands it fails the bit-exact-resume ask.

## Files

| File | What it is |
|---|---|
| `check_determinism.py` | the referee; writes a JSON report; `--candidate` adds an implementation |
| `fold_variants.py` | bf16 W_fold, chunked-over-V fold with recompute, TSAI's kernel arithmetic in torch |
| `results/referee_fixture_cpu.json` | the 48-token fixture, d 32, N 8 |
| `results/referee_p1536_d256_n64_cpu.json`, `referee_p1536_d768_n64_cpu.json` | all 131,072 ids, stress-scale parameters |
| `results/referee_p1536_d256_n64_init_cpu.json`, `referee_p1536_d768_n64_init_cpu.json` | all 131,072 ids, `--init-scale` |
| `../kas_v2_fold/kas_fold.py` | `shared_fold()` lives with the fold |
| `../kas_v2_fold/results/fold_exactness_cpu_shared_fold.json` | `check_fold.py` with the M checks, CPU, no `--table` |
| `../../tests/test_kas_v2_speed.py` | shared fold, chunked fold, kernel numerics, the referee and its negative control |
| `check_team6_arms.py` | the referee on every arm Team 6's `bench_kas_head.py` registers, at TSAI's shape; chunked float64 reference, softcap |
| `results/team6_2939fa28_kas_v10_n8192_init.*`, `results/team6_5fc55c6b_fold_resync_n8192_init.*`, `results/team6_80d038ce_kas_stream_n8192_init.*` | the referee on Team 6's 1 Dec commits: `kas_v10` and the MTP arms, the fold resync, `kas_stream` |
| `results/team6_e2e6b6be_pr1167_n8192_init.*` | the same nine arms at #1167's squashed head `e2e6b6be`: all pass and count |
| `results/team6_7a524a36_pr1167_n8192_init.*` | the same nine arms at #1167's head after TSAI's kernel checklist, `7a524a36`: all pass and count, no value differs |
| `results/team6_f4394697_pr1167_n8192_init.*` | the same nine arms at #1167's head `f4394697`: all pass and count, no value differs from `7a524a36` |
| `results/team6_d5aaaf07_main_n8192_init.*` | every arm of Team 6's bench on main after #1167 (16 arms): 26 of 32 rows count, values equal to the earlier reports |
| `results/team6_arms_n8192_init.json`, `.md`, `.log` | bench `626d078e` (the former vendored copy): N 8,192, d 768 and 4096, `--init-scale`, one CUDA GPU; the exactness side of the K1 sign-off sheet |
| `make_table.py`, `results/signoff_k1_a100.md` | the sign-off sheet: Team 6's GPU timing beside the referee's rows |
| `check_liger_beta_cause.py`, `results/liger_beta_cause_d768.json` | the test of why `fold_liger` misses the gate |
| `check_liger_fp32_grad.py`, `results/liger_fp32_grad_n8192_init.json` | `fold_liger` with its weight gradient accumulated in fp32, through the referee (passes) |
| `count_scatter_writes.py`, `results/scatter_writes_p1536.json` | writes per token for a fused backward's scatter (computed) |
| `check_kas_v10_dropout.py`, `results/kas_v10_dropout_n8192.*` | `kas_v10` with vocabulary dropout on (#1219's V4 step: one mask per step, NTP + 0.3 MTP) against KASHead in float64 with the same mask; the kernel's own draw; a no-mask control |
| `../../tests/test_kas_v2_team6_arms.py` | the chunked and softcapped reference, the table's gate column, Team 6's arms on CUDA |
| `../../tests/test_kas_v10_dropout.py` | the masked float64 reference (chunking, the head's masked CE, zero gradient on dropped rows, MTP weighting) and the dropout check on CUDA |
