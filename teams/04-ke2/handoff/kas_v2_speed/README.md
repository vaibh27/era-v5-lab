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
       --out report.json                  # every arm Team 6 times (vendored bench; --bench for Team 6's own file)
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
own arm builders, with the same autocast setting as their timed loop. Team 6's file is not on main, so a byte-identical
copy at `626d078e` sits in `vendor/`, with its sha256 pinned in the script and the tests (TSAI's review of #1139). The
rows below can therefore be rerun from main; see `vendor/README.md`. The shape is TSAI's (N 8,192, V 131,072, d 768
and 4096), with the `--init-scale` parameters and no vocabulary dropout, as Team 6's timed loop runs. Two additions make
the referee run at this shape:

- The float64 reference is computed in token chunks of 512, because the one-piece float64 logits alone are 8 GiB. A
  mean cross-entropy is the sum of the chunks' sums divided by N, so chunking changes nothing. Row R1 checks the chunked
  reference against the one-piece one: at most 3.1e-15.
- Arms with the softcap are compared with the softcapped reference, 15 * tanh(z / 15). These are `gather_cap` now, and
  Team 6's fused `kas_*` kernels once their bench registers them.
- Team 6's MTP arms (tip PR vaibh27/era-v5-lab#113, open), whose loss is the sum over the main head and 3 MTP heads, are compared with the
  same sum in float64, with each head's dL/dh, and the report records the fold builds per forward. They are not in
  the tree checked here (`626d078e`); they get rows once they are on Team 6's branch.

Results are in `results/team6_arms_n8192_init.{json,md,log}`: torch 2.14.1, triton 3.8.0, one CUDA GPU. Nothing is
timed here. A dense arm's weight is a copy of the fold, so only its loss and dL/dh are compared.

Each row names its dtype: fp32 throughout; bf16 matmuls under autocast; or bf16 inputs cast by the arm. All three
accumulate in fp32. **An arm counts only if it is within TSAI's gate and gives the same bits twice under both
settings**, because production resumes bit-exact (TSAI's review of #1139). The fp32 rows are also held to the
referee's fp32 class.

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
   settings. It is the deterministic row to beat on time: 1.33× and 1.37× the dense floor on Team 6's A100, where the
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
A100 timing beside these rows, in TSAI's table form. The table itself is Team 6's (K5); this sheet is its exactness
side:

- The timing JSON is Team 6's `results/kas_head/a100.json`, on `jssunil:g6/w5-kas-k1-rows` at `a8283421`, with sha256
  `3119c8ff…`. It was made by bench `626d078e`.
- Team 6 timed its own parameter values, and the exactness above uses the init scale. Time does not depend on the
  values.
- Each row names its dtype. × dense divides by `dense_cached`, which runs bf16 matmuls under autocast, so for the fp32
  rows (`gather`, `gather_cap`) the ratio compares different maths.
- A row counts ("in table": yes) only if it passes the gate and gives the same bits twice under both settings; a
  FAIL or a non-repeatable row is "no".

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

Team 6's `teams/06-performance/jobs/bench_kas_head.py` (branches `vaibh27:g6/w5-kas-head-speed` and
`jssunil:g6/w5-kas-k1-rows`, first A100 and RTX 5070 Ti rows under `results/kas_head/`) is the timing table in TSAI's
form, and it already carries a `det` column (two identical fwd + bwd bit-equal) and TSAI's gates. The referee adds what a
timing harness should not have to: the deterministic-algorithms mode, the init-scale vs stress-scale parameters, a CPU
run for exactness without a GPU, and the `--candidate` hook, so a kernel can be checked before it earns a timing row.
Team 6's harness imports Team 4's fold folder directly, so `shared_fold()` is available to it once #1130 is on main;
the byte-identical copy `models/kas_fold.py` in Team 6's #1123 is pinned at `9a3cfbab` and needs a resync, or an
import of this folder, to pick it up. From Team 6's first A100 rows, two exactness notes for the table: `fold_liger`
fails the gradient gate at d 768 (3.5e-2 against 3e-2, a Liger bf16 effect that `dense_liger` shares), and `fold_cce`
is not bit-repeatable (`det` N), so as it stands it fails the bit-exact-resume ask.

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
| `vendor/bench_kas_head.py`, `vendor/README.md` | Team 6's bench at `626d078e`, byte-identical (sha256 pinned), until Team 6 lands it on main |
| `results/team6_arms_n8192_init.json`, `.md`, `.log` | N 8,192, d 768 and 4096, `--init-scale`, one CUDA GPU |
| `make_table.py`, `results/signoff_k1_a100.md` | the sign-off sheet: Team 6's A100 timing beside the referee's rows |
| `check_liger_beta_cause.py`, `results/liger_beta_cause_d768.json` | the test of why `fold_liger` misses the gate |
| `check_liger_fp32_grad.py`, `results/liger_fp32_grad_n8192_init.json` | `fold_liger` with its weight gradient accumulated in fp32, through the referee (passes) |
| `count_scatter_writes.py`, `results/scatter_writes_p1536.json` | writes per token for a fused backward's scatter (computed) |
| `../../tests/test_kas_v2_team6_arms.py` | the chunked and softcapped reference, the table's gate column, Team 6's arms on CUDA |
