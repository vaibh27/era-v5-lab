# Step-0 evaluation of dry run 2 (`dryrun2-1234`)

Team 9, Lab 5. Closes TSAI's open item for Team 9 (2 Dec): "step-0 scores on dry run 2".

**Result: step 0 passes the step-0 rule D2** ([`../../eval_schedule.md`](../../eval_schedule.md) section 5.2; D2 is still
marked a proposal there and in `gates_v1.yaml`). Every Tier A score is inside its chance band. Team 5's gate checker, run
with `--eval tierA.json`, gives `| Evaluation pass at step 0 (Team 9) | PASS |` (without `--eval` the row is PENDING;
[`logs/check_gates.md`](logs/check_gates.md)). The checker's overall result stays NO-GO because of Team 5's other gates.

## Tier A (freeze set, decides the gate)

| Task | Score | Items | Chance band (5.2) | One-letter range | |
|---|---:|---:|---|---|---|
| `mmlu` | 25.79 | 570 | 21.4 to 28.6 | 24.2 to 26.1 | in band |
| `milu_Hindi` | 21.0 | 100 | 16.3 to 33.7 | 20 to 29 | in band |
| `milu_Telugu` | 26.0 | 100 | 16.3 to 33.7 | 20 to 30 | in band |
| `milu_Tamil` | 23.0 | 100 | 16.3 to 33.7 | 18 to 34 | in band |
| `milu_Bengali` | 24.0 | 100 | 16.3 to 33.7 | 18 to 31 | in band |
| Pooled | 24.85 | 970 | 22.2 to 27.8 | 23.2 to 26.5 | in band |

`run_lab_ckpt.py` output checks: 7 of 7 ok; `GUARD pooled freeze-set accuracy 24.85 on 970 items, complete True`.
File: [`tierA.json`](tierA.json), log: [`logs/tierA.log`](logs/tierA.log).

## Tier B (diagnostic, not cleared for contamination)

Reported with its label; it does not pick or block (decision 4 on #357).

| Task | Metric | Score | Items | Chance |
|---|---|---:|---:|---:|
| `arc_challenge` | acc_norm | 25.2 | 500 | 25 |
| `hellaswag` | acc_norm | 27.25 | 400 | 25 |
| `leaderboard_mmlu_pro` | acc | 9.0 | 300 | 10 (10 options) |
| `belebele_hin_Deva` | acc | 17.0 | 100 | 25 |
| `belebele_tel_Telu` | acc | 16.0 | 100 | 25 |
| `belebele_tam_Taml` | acc | 20.0 | 100 | 25 |

No score is above chance by more than 2 standard errors, so none points to a trained model or a scorer bug (5.2). The three
Belebele scores are 5 to 9 points below 25, that is 1.2 to 2.5 standard errors (one standard error is about 4 points at 100 items); an untrained model prefers one kind of
option, as 5.2 notes for MILU. 7 of 7 output checks ok, 11 records. File: [`tierB.json`](tierB.json), log:
[`logs/tierB.log`](logs/tierB.log).

## Where step 0 comes from

TSAI shared only the step-1,221 weights of dry run 2 (G10 and G12, 2 Dec), not `main/step_00000000-e1`. TSAI's update to
Team 9 on 30 Nov allows scoring a checkpoint we train ourselves. Instead of a stand-in, this rebuilds **dry run 2's own
step 0** and checks it against the run's record ([`../../../05-architecture/results/dryrun2-1234`](../../../05-architecture/results/dryrun2-1234), #869):

- Code: commit `85b4f529`, whose Team 5 files match every source hash in dry run 2's manifest
  (`run_lab_ckpt.py` checks this again: "run manifest check ok", [`logs/tierA.log`](logs/tierA.log)).
- Config `configs/arms/dryrun2.yaml`, seed 1234, tokenizer p1536 (`e6b93a93…`), byte table `p1536-s0/raw_table_P32.npz`,
  `kas_v2` head with its unigram prior, held-out `heldout_v1.jsonl` (`21c6e4b2…`) and its sources file (`95585a25…`).
- `train_week2.py` seeds, then builds the model on the CPU, then moves it to the device. Between the seed and the model
  it reads the tokenizer, the byte table and the data files; none of them draws a random number (the batch shuffler has
  its own generator, made after the model). `--checkpoint-at-start` (added in #608; the dry run 2 job #720 passes it)
  commits step 0 before the first update.
- On a CPU, `train_week2.py` runs only with `--smoke` (fp32). The training file does not reach the step-0 weights; this
  run used rahulni's synthetic file (`f216bad1…`, 64 docs, from the gist
  [rahulni/0c51d98d10bda3b9985a790ab7978426](https://gist.github.com/rahulni/0c51d98d10bda3b9985a790ab7978426)).

### Checks

1. **Manifest, field by field** ([`trainer/manifest.json`](trainer/manifest.json) vs dry run 2's `manifest.json`):
   `artifacts`, `sources`, `kas_v2`, `parameters` (176,398,881), `optimizer`, `bpb_policy`, the held-out hashes and the
   whole `config` are equal, except fields that describe this run and not the model: `config.run.steps` 1 (smoke),
   `config.run.dtype` fp32, `config.approval.*` and `config.evaluation.approved`, plus `run_id`, `smoke`, `status`,
   `device`, `gpu`, `torch`, `identity_sha256`, `data_load_seconds`, `expert_load_every` (router logging), the
   training-file fields, `heldout_provenance` (no `--heldout-report` passed), and the checkpoint interval, store and
   `team7_checkpoint.run_id`. 19 fields in all.
2. **Held-out bits per byte at step 0**, rebuild (CPU, fp32) vs the logged step-0 row (GPU, bf16). Limits: the #951
   reference check's ±0.001 pooled and ±0.002 groups; the same ±0.002 applied to each slice is this PR's addition.
   Script [`compare_step0_bpb.py`](compare_step0_bpb.py), output [`logs/compare_step0_bpb.md`](logs/compare_step0_bpb.md):

   | bpb | rebuild | dry run 2 log | difference | limit |
   |---|---:|---:|---:|---:|
   | pooled | 2.160658 | 2.160741 | −0.000082 | ±0.001 |
   | three-group | 2.984851 | 2.984932 | −0.000081 | ±0.002 |
   | English | 3.187853 | 3.187987 | −0.000134 | ±0.002 |
   | code | 4.142497 | 4.142554 | −0.000057 | ±0.002 |
   | Indic mean | 1.624202 | 1.624254 | −0.000053 | ±0.002 |

   All 15 slices within ±0.002 (largest 0.000274). Scored tokens 549,042 and UTF-8 bytes 3,775,551 equal, and 32 of 32
   pooled and per-slice counts equal. **RESULT PASS.**
3. **Same weights twice:** a second rebuild with a one-document held-out file instead of `heldout_v1.jsonl` wrote
   byte-identical weights (`__0_0.distcp` `231ff6e4…`), so the step-0 weights do not depend on the held-out file either
   ([`logs/rebuild_twice.md`](logs/rebuild_twice.md)).
4. **Controls:**
   - **Different seed (1235)**, everything else the same: pooled bpb 2.172198, **+0.011457** from the logged step 0, and
     all 20 rows outside the tolerance (largest slice +0.088; [`logs/control_seed1235_compare.md`](logs/control_seed1235_compare.md),
     row in [`trainer/control_seed1235_metrics.jsonl`](trainer/control_seed1235_metrics.jsonl)). Another initialisation
     is easy to tell apart, so the −0.000082 match identifies the seed-1234 model, not just "some untrained model".
   - **Torch 2.14.1** (dry run 2 ran `2.14.1+cu130`; this is the CPU wheel of 2.14.1) instead of 2.15.0, everything else
     the same: step-0 weights **byte-identical to the 2.15.0 rebuild** (`__0_0.distcp` `231ff6e4…` both times), so the torch version does not change step 0. Its step-0 bpb also
     passes (−0.000082); its nats differ from the 2.15.0 row by at most 0.2 of 5,654,469 (summation order in the eval,
     not the weights). [`logs/control_torch2141.md`](logs/control_torch2141.md), row in
     [`trainer/control_torch2141_metrics.jsonl`](trainer/control_torch2141_metrics.jsonl).

## Commands

From a worktree at `85b4f529` with `teams/09-evaluation/harness_lab` taken from `main` (last change `ba63ff07`; the
scorer needs the Team 5 files of the run, and `run_lab_ckpt.py` refuses others). `$S` is a work folder holding the inputs:

- `heldout_v1.jsonl` and `heldout_v1_sources.jsonl`: `teams/05-architecture/heldout_v1/data/` in the repo (same hashes).
- `tokenizer_p1536.json`: Team 3's frozen `tokenizer.json`, not in the repo (size limit); download as in
  [`../../../03-tokenizer/release/README.md`](../../../03-tokenizer/release/README.md) and check `e6b93a93…`.
- `synthetic_train.jsonl`: any training file works for step 0; this run used rahulni's gist file (`f216bad1…`).

```bash
# 1. rebuild step 0 (CPU, about 20 min to the step-0 commit: 13 min step-0 held-out eval, then the 1.46 GB commit).
#    Stop it once <store>/step0-rebuild/main/step_00000000-e1 is committed (commits.jsonl gets the step-0 line); the
#    one smoke training step after it is not used. This run was stopped there (exit 137).
PYTHONPATH=teams/07-infrastructure python teams/05-architecture/harness/train_week2.py \
  --config teams/05-architecture/configs/arms/dryrun2.yaml --runtime teams/05-architecture/configs/runtime.yaml \
  --tokenizer-release frozen-p1536 --tokenizer $S/inputs/tokenizer_p1536.json \
  --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz \
  --train-data $S/synthetic_train.jsonl --heldout-data $S/inputs/heldout_v1.jsonl \
  --heldout-sources $S/inputs/heldout_v1_sources.jsonl --heldout-sha256 teams/05-architecture/results/heldout_v1.sha256 \
  --device cpu --seed 1234 --run-id step0-rebuild --checkpoint-store $S/ckpt_store --checkpoint-interval-s 86400 \
  --checkpoint-at-start --smoke --smoke-steps 1 --out $S/out

# 2. Tier A, then Tier B (CPU: 10 min and 27 min)
PYTHONPATH=teams/07-infrastructure python teams/09-evaluation/harness_lab/run_lab_ckpt.py \
  --run-dir $S/ckpt_store/step0-rebuild --step 0 --scorer lm_eval_lab:team5 --device cpu --out $S/tierA.json \
  --model-config $S/out/manifest.json --tokenizer $S/inputs/tokenizer_p1536.json \
  --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
  --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --tier A --hf-home $S/hf
#    same with --tier B --out $S/tierB.json

# 3. checks (from main)
python3 teams/09-evaluation/results/step0_dryrun2/compare_step0_bpb.py \
  teams/09-evaluation/results/step0_dryrun2/trainer/metrics.jsonl teams/05-architecture/results/dryrun2-1234/metrics.jsonl
python3 teams/05-architecture/lab5/go_no_go/check_gates.py --run teams/05-architecture/results/dryrun2-1234 \
  --eval teams/09-evaluation/results/step0_dryrun2/tierA.json --eval-model lab:step0-rebuild
```

Environment: macOS arm64, CPU, Python 3.14.5, torch 2.15.0, lm-eval 0.4.13 (the version `eval_lab_v1.yaml` pins).

## Hashes

| What | sha256 |
|---|---|
| step-0 weights `main/step_00000000-e1/__0_0.distcp` | `231ff6e4fe7ce9b61c3a5a315f7d19f04282c9dbdea25a2f69d47af6df222c76` |
| checkpoint `MANIFEST.json` (= `model_revision` in the records) | `7b5f4ae3f8d03b65ac70730ad5bf3ea20d6bef16c102a878e0260d9d9325b83f` |
| tokenizer p1536 | `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` |
| `heldout_v1.jsonl` | `21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb` |
| `heldout_v1_sources.jsonl` | `95585a25bdccb077130432d49b6427c5ff5f756d5b43b9c7033803326f65e0d6` |
| training file (rahulni's synthetic file) | `f216bad100db485b8271fe69f72c30bc9d952072d89e6ec6b0ced9722ce3e6b0` |

### Step-0 `model_hash` on two machines

TSAI asked on #1249 for both step-0 hashes and the reason they differ. Both are Team 5's `model_hash`
(`train_week2.py`) of a fresh seed-1234 build, made on the CPU before any step.

| Build | Machine and CPU kernels | torch | Commit | `model_hash` |
|---|---|---|---|---|
| This rebuild (raghavTayal) | macOS arm64 | 2.15.0 | `85b4f529` | `25b401e0618c4b21e0aaac6939dcf4a9c5edae878a3b543ceb9febbac94a6b6a` |
| Second reproducer (rahulni) | Windows x86, AVX2 | 2.14.1+cpu | `a685a439` and `85b4f529` | `9764d691ae7dc850ca56948c061973c1c55317fb2b99abd67de7217015941829` |
| Same laptop, plain kernels | Windows x86, `ATEN_CPU_CAPABILITY=default` | 2.14.1+cpu | `85b4f529` | `2859a0de316ae4b7386b81e1ce8b0525fab76b2cb847f21b1e29e6fdf5069cc8` |

**Why they differ: the CPU kernels.**

- The commit is not the cause. On one laptop, `85b4f529` and `a685a439` give the same hash.
- The torch version is not the cause. On the Mac, 2.14.1 and 2.15.0 write byte-identical weights (control above).
- The CPU kernels are the cause. On one laptop, with the same commit, torch and seed, the plain kernels give
  `2859a0de…` and the AVX2 kernels give `9764d691…`.
- Only 4 of 483 tensors differ: `embedding.projection.weight`, `head.W_out`, `head.tok_c` and `head.tok_u`. That is
  2.11% of the elements. The largest difference is 7.5e-08, where values reach 0.18. It is a last-bit float32
  rounding. Every other tensor is bit-identical.
- An arm64 Mac uses its own kernels, so it gets a third hash. This step is inferred from the x86 test. It was not
  tested on a Mac.
- This is also why the scores match. rahulni's CPU fp32 Tier A on that build equals the Tier A table above on every task.
- The `.distcp` hash in the table above is from the Mac build. A build on another CPU type has other last bits, so
  its file hash differs too.
- Dry run 2 logged no step-0 `model_hash`, and the CPU type of its build is not recorded. So neither hash is "the"
  dry run 2 hash. The link to the run is the bpb match (check 2).

Script: [`step0_model_hash.py`](step0_model_hash.py). Log: [`logs/step0_model_hash.log`](logs/step0_model_hash.log).

```bash
# from a checkout of 85b4f529; set ATEN_CPU_CAPABILITY=default for the plain kernels
python teams/09-evaluation/results/step0_dryrun2/step0_model_hash.py --repo . \
  --manifest teams/05-architecture/results/dryrun2-1234/manifest.json --tokenizer $S/inputs/tokenizer_p1536.json \
  --save $S/avx2.pt
python teams/09-evaluation/results/step0_dryrun2/step0_model_hash.py --compare $S/avx2.pt $S/default.pt
```

## Files

- `tierA.json`, `tierB.json`: eval_mini_v1 records, model `lab:step0-rebuild`. Local checkpoint paths are replaced by
  `<checkpoint store>` (as in dry run 2's manifest), so the files' hashes differ from the ones the logs print; nothing else changed.
- `trainer/manifest.json`, `trainer/metrics.jsonl`: the rebuild's own record (store path replaced the same way).
- `logs/`: scorer logs (progress bars removed; local paths replaced by `<work>` and `<checkpoint store>`, so the
  "wrote … sha256" lines give the hashes of the uncleaned files), the bpb comparison, the gate checker output, the
  controls and the second rebuild.
- `step0_model_hash.py`, `logs/step0_model_hash.log`: the step-0 `model_hash` with two CPU kernel sets (section
  Hashes).
- The weights are not committed (1.46 GB `__0_0.distcp`); the hashes above identify them, and the command rebuilds them.

## Limits

- This is a rebuild of step 0, not the file from the GPU run; dry run 2 logged no step-0 weights hash, so the link is the
  matching code, config and seed, the bpb match and the controls above.
- Scored in fp32 on a CPU. The run's own step-0 eval was bf16 on a GPU; the bpb difference above is the size of that gap.
