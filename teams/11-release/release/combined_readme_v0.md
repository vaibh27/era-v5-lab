# ERA V5 Lab: README of the combined repository (draft v0)

**Date:** 3 Dec 2026
**Owner of this file:** Release

This is the draft of the README for the combined repository. The combined repository holds the final code of every
stage, from the data to the quantized files. This README runs each stage on a small sample. The plan behind it, and the
list of what each team contributed, are in `combined_repository.md`.

Each stage below gives four things:

- what the stage does;
- the command that runs it on a small sample;
- the check that its output passes;
- where its output goes next.

A stage marked **Run by Release** ran on main on 28 Nov or 1 Dec 2026, on the CPU of one laptop. Each part names the commit. Its wall time is a
rough guide from that laptop, not a target. The other stages wait for the owner team's command on the small sample. TSAI decides the licence of the code and where the repository
is published.

## Before you start

Get the code with the line endings of the repository. On Windows, Git can change them, and then the hash check of the
tokenizer files fails.

```
git clone -c core.autocrlf=false https://github.com/theschoolofai/era-v5-lab
cd era-v5-lab
```

Make one Python environment for every stage. Install the packages into the environment itself. Data A's pipeline runs
its steps with `python -I`, which does not see packages in the user folder.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r teams/04-ke2/src/requirements.txt   # pins torch 2.14.1, the version that works: the restore test and the scorer refuse an older torch
pip install safetensors pyarrow pyyaml
```

The KE2 requirements file pins torch 2.14.1 and the `kronecker-embeddings` codec. The restore test and the checkpoint
scorer refuse an older torch. Release tested these two lines in a new, empty environment with Python 3.12 on 28 Nov 2026. Every package loads, also
with `python -I`. For Data A's stage, add `pip install -r teams/01-data-a/spec_v1/requirements.txt`.

Every command below runs in this environment. Two stages need it in particular. KE2's check in stage 5 ran with torch
2.14.1, and Architecture's tiny smoke test in stage 6 needs the `kronecker-embeddings` package.

The frozen tokenizer p1536 is `teams/03-tokenizer/release/tokenizer.json`
([#1292](https://github.com/theschoolofai/era-v5-lab/pull/1292)). Its sha256 is
`e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`.

The small sample is `sample-1pct`, Data A's slice of TSAI's tokenizer sample v0
([#1226](https://github.com/theschoolofai/era-v5-lab/pull/1226), merged on 2 Dec 2026). It is tokenised with p1536 and
checked for leaks. Its commands and hashes are in `teams/01-data-a/jobs/2026-12-02-sample-1pct-p1536/README.md`. The
shards are not in the repository. TSAI publishes them as one download, `sample-1pct-p1536-v1.zip`: 12,920,044 bytes,
sha256 `59fa869f4faade1ada4f6e119d62fb08cf53bc6a871e8f6127ec69385666b928`. Stage 1 says what it holds. [text: waiting
for TSAI, the public link]

## 1. Clean, remove duplicates and write shards (Data A)

The pipeline cleans the text, removes duplicates, and writes tokenised training shards with a shard-v1 manifest. It
checks the text against Evaluation's benchmark fingerprints before tokenisation.

The commands below are from Data A's README, `teams/01-data-a/pipeline/local_trial/README.md`. The first line checks
the config and prints the command of each step, and writes nothing.

Release has not run the pipeline. The local trial reads six parts of TSAI's tokenizer sample v0, which is not in the
repository. Release ran the check of the download below.

```
python -I teams/01-data-a/pipeline/run_pipeline.py --config teams/01-data-a/pipeline/local_trial/configs/1-full.json --plan
python -I teams/01-data-a/pipeline/run_pipeline.py --config teams/01-data-a/pipeline/local_trial/configs/1-full.json
```

The local trial needs the sample folder of tokenizer sample v0. Its output on the small sample is `sample-1pct`
([#1226](https://github.com/theschoolofai/era-v5-lab/pull/1226)). The public download holds 80 shards from 36 packs, tokenised with p1536:

| Split | Shards | Documents | Tokens |
|---|---:|---:|---:|
| train | 44 | 11,086 | 10,216,600 |
| validation | 36 | 114 | 105,752 |

#1226 wrote 86 shards. The download leaves out the 6 shards of the two Nemotron-CC packs, `en-nemotroncc` and
`en-nemotroncc-synth`, because NVIDIA-gated data stays TSAI-only. Each shard comes as its `.bin`, `.idx.npy` and
`.json`, with `shards_manifest.json` and `SHA256SUMS`.

**Check:** in the unzipped download,

```
sha256sum -c SHA256SUMS
```

All 240 files print `OK`. On macOS, the command is `shasum -a 256 -c SHA256SUMS`.

`verify_shards.py` also needs the run's `pipeline_manifest.json` and `cleaning_pipeline.json`, and each shard's
`.docs.parquet`, quality report and dump. The download has none of them, so it is checked with `SHA256SUMS`. Data A ran
the checker of main `2c58c890` on the run folder that the 80 shards come from
([#1378](https://github.com/theschoolofai/era-v5-lab/pull/1378)):

```
python -I teams/01-data-a/shards/verify_shards.py --out <run>/shards --manifest <run>/pipeline_manifest.json \
  --tokenizer teams/03-tokenizer/release/tokenizer.json --vocab-size 131072 --eos-id 130822 \
  --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --allow-no-header-sha
```

```
verify_shards: 0 problem(s) in out/pipeline/sample-1pct-p1536/shards
```

It checks all 86 shards in 1.94 s on one laptop. The download's `SHA256SUMS` passes on that folder too, 240 of 240, so
the 80 public shards are the same files.

`--allow-no-header-sha` is needed because `sample-1pct` was written on 2 Dec, before R5 ([#1349](https://github.com/theschoolofai/era-v5-lab/pull/1349)) put the
tokenizer's sha256 in header slots 3 to 10. Without it the checker names each of the 86 shards. Shards written after #1349
are checked without the flag.

**Run by Release:** on 4 Dec 2026, `sha256sum -c SHA256SUMS` in the unzipped download. All 240 files are `OK`, in under
1 s. The zip has the sha256 above, and it holds 44 train and 36 validation shards from 36 packs.

**Output goes to:** the loader (stage 7).

## 2. Indian-language rules, share and romanised cap (Data B). Run by Release

Data B's rules for the Indian-language and code-adjacent text run inside Data A's cleaner. Data B then sets the share of
each language in a batch, and caps the romanised text.

The test of Data B's rules, from `teams/02-data-b/indic_rules/README.md`:

```
cd teams/02-data-b/indic_rules
python -I test_indic_rules.py
cd ../../..
```

**Check:** the last line is `RESULT: ALL CHECKS PASS`.

**Run by Release:** on main `493e8da3`, all checks pass for the 260 rules, in 1 s.

The test of the share step, from `teams/02-data-b/mix/indic_share_v2.md`:

```
cd teams/02-data-b/mix
python -I test_share_split_v2.py
cd ../../..
```

**Check:** it runs 6 tests and ends with `OK`.

**Run by Release:** on main `0f4cf34f`, 6 tests OK, in under 1 s.

On the shards of stage 1, the share step is the command in `indic_share_v2.md`. It reads shards with the p1536 token
ids, so it waits for stage 1 on the small sample:

```
cd teams/02-data-b/mix
python -I share_split_v2.py --shards-dir <shards> --staged staged_corpus_v1_indic.txt     --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --total 8 --floor 0.3     --compare indic_share_v1.csv --out indic_share_v2.csv
cd ../../..
```

**Code on main:** `teams/02-data-b/mix/share_split_v2.py`, which stops if the tokenizer sha256 does not match, and
`teams/02-data-b/romanised/token_share.py`.

**Output goes to:** the mix of the training batches.

## 3. Benchmark check of the training text (Evaluation). Run by Release

The check cuts each document into runs of words and looks up each run in the fingerprints of the benchmarks. It flags
a document that shares a run with a benchmark item, or that holds a benchmark canary line.

```
python teams/09-evaluation/decontam/decontam_check.py docs.jsonl --id-field id --text-field text > flagged.jsonl
python teams/09-evaluation/decontam/canary_scan.py docs.jsonl --id-field id --text-field text
```

Run these two tools with plain `python`, not `python -I`. They import files from their own folder, and `-I` leaves that
folder off the import path.

`docs.jsonl` holds one document per line, with the fields `id` and `text`. Parquet shards with the columns `doc_id` and
`text` also work, with no field options.

**Check:** the first line of the output names fingerprint set v2,
`2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a`. It is the set of the check of the first 41 shards
([#641](https://github.com/theschoolofai/era-v5-lab/pull/641)). Plain text gives no flag.

**Run by Release:** on main `317b31f3`, two test documents, one of them with the lab canary line. Both tools flagged that document, and
not the other. 13 s and 1 s.

**Output goes to:** the data teams, who remove the flagged documents.

## 4. Tokenizer (Tokenizer). Run by Release

The frozen tokenizer p1536 splits text into tokens. Its release files and their hashes are in
`teams/03-tokenizer/release/`.

```
cd teams/03-tokenizer
sha256sum -c release/SHA256SUMS          # macOS: shasum -a 256 -c release/SHA256SUMS
python release/verify_release.py release/tokenizer.json
cd ../..
```

**Check:** every file matches its hash, and `verify_release.py` ends with `RESULT: PASS`. Tokenizer confirmed this
command ([comment on #879](https://github.com/theschoolofai/era-v5-lab/pull/879#issuecomment-7237393184)).

**Run by Release:** on main `317b31f3`, PASS, in 53 s.

Also on main: `teams/03-tokenizer/harness/roundtrip_shards.py`, which checks that shards decode back to their text, and
`teams/03-tokenizer/harness/determinism_shards.py`, which checks that shards are the same on every run
([#874](https://github.com/theschoolofai/era-v5-lab/pull/874)).

**Output goes to:** every stage that reads tokens.

## 5. Output head (KE2). Run by Release

The byte table of the tokenizer, which the KE2 code reads. The command is the one in `teams/04-ke2/src/build_tables.py`:

```
python teams/04-ke2/src/build_tables.py --tokenizer teams/03-tokenizer/release/tokenizer.json --out tables --pos-dims 32
```

**Check:** the raw table has one row for each of the 131,072 ids, with no truncated row. Its content sha256 starts
`21072027`, the same as the table in the manifest of the first dry run
(`teams/05-architecture/jobs/evidence/2026-11-15-dryrun1-full/manifest.json`).

**Run by Release:** on main `493e8da3`, the same sha256, in 5 s.

The check of the output head code, from `teams/04-ke2/handoff/kas_v2_fold/README.md`. It runs on KE2's own test
fixture, so it needs no data:

```
python -I teams/04-ke2/handoff/kas_v2_fold/check_fold.py --device cpu --table --out fold_cpu.json
```

Run it with torch 2.14.1, the version in `teams/04-ke2/src/requirements.txt`.

**Check:** the last line starts with `OVERALL PASS`. `OVERALL STALE` (exit code 2) means that every check passed, but
Performance's `teams/06-performance/models/kas_v2.py` is no longer the file that KE2 pinned. KE2 then reruns the check
and updates the pin.

**Run by Release:** on main `0f4cf34f`, `OVERALL PASS` with torch 2.14.1, in 31 s, and also with torch 2.11.0. On main
`ab26bf89`, every check passed, but the run ended `OVERALL STALE`: [#1123](https://github.com/theschoolofai/era-v5-lab/pull/1123) changed `kas_v2.py` after the pin.

**Code on main:** `teams/04-ke2/src/ke2/`. Tests: `teams/04-ke2/tests/`.

**Output goes to:** the model code (stage 6).

## 6. Model and training (Architecture). Run by Release

The unit tests of the training code, from the test log of the first dry run
(`teams/05-architecture/jobs/evidence/2026-11-15-dryrun1/smoke.md`):

```
python -m unittest discover -s teams/05-architecture/tests -p "test_week2*.py"
```

**Check:** the last line is `OK`.

**Run by Release:** on main `493e8da3`, 292 tests OK and 9 skipped, in 145 s.

Architecture's tiny smoke test, from `teams/05-architecture/harness/train.py`, is a check of the code. It trains a
tiny model for 40 steps on a seeded stream of token ids, not on the small sample. It needs the `kronecker-embeddings`
package, from `teams/04-ke2/src/requirements.txt`. Without it, it stops with `ModuleNotFoundError`:

```
python teams/05-architecture/harness/train.py --config teams/05-architecture/configs/config_v0.yaml     --tiny teams/05-architecture/configs/small/tiny_moe.yaml --out tiny_run --device cpu
```

**Check:** run it twice. The two `losses.txt` files are the same, the loss falls, and no value is NaN.

**Run by Release:** on main `0f4cf34f`, in the environment above, twice. Both gave the same `losses.txt`, the loss
fell from 4.31 to 0.44, and no value was NaN, in 7 s each.

Architecture confirmed this wording ([comment on #1129](https://github.com/theschoolofai/era-v5-lab/pull/1129#issuecomment-7290890794)).

The trainer of the main run, `train_week2.py`, has a `--smoke` mode too. It builds the full-size model, so it does not
finish on a laptop CPU. Release stopped it after 25 minutes, before its first training step ended. Architecture has no
smaller arm of it. [text: waiting for Data A's public small sample, and then Architecture's command that trains on it]

**Code on main:** `teams/05-architecture/harness/train_week2.py`, with the configuration
`teams/05-architecture/configs/config_v1.yaml`. The restore test in stage 8 trains the tiny model in
`teams/05-architecture/harness/train.py`, so it runs a small part of this stage.

**Output goes to:** checkpoints, which stages 8 and 10 read.

## 7. Loader (Performance). Run by Release

The correctness tests of Performance, from `teams/06-performance/README.md`. They run from `teams/06-performance/`:

```
cd teams/06-performance
pip install -r perfkit/requirements.txt
python -m pytest correctness -q -rs
cd ../..
```

**Check:** no test fails. The tests that need CUDA or Triton skip on a CPU.

**Run by Release:** on main `493e8da3`, 564 passed, 406 skipped and 12 expected failures, in 455 s.

The smoke test of Performance, from the same README. It trains a tiny model for a few steps on the CPU. It needs
Performance's own small FineWeb sample first, about 8 MB. That sample uses Performance's benchmark tokenizer, not
p1536, so the smoke test proves that the code runs, and its numbers mean nothing:

```
cd teams/06-performance
python -m dataio.prepare_fineweb
python -m perfkit.smoke --config configs/tiny_cpu.yaml
cd ../..
```

**Check:** the loss falls from about 11.8 at the first step, and the last line is `all weights finite: True`.

**Run by Release:** on main `0f4cf34f`, the loss fell from 11.816 to 10.574 and every weight stayed finite, in 22 s,
with the sample already prepared.

**Code on main:** `teams/06-performance/dataio/loader.py`.

**Check:** Infrastructure's loader contract, `teams/07-infrastructure/ckpt/loader_contract.py --factory <module>:<function>`.

**Output goes to:** the training step (stage 6).

## 8. Checkpoints and restart (Infrastructure). Run by Release

The restore test trains a tiny model, saves a checkpoint and stops. New processes restore the checkpoint and train on.
The test compares every step after the restore with a run that never stopped.

```
python teams/07-infrastructure/jobs/restore_test/restore_test.py
```

**Check:** the last line starts with `PASS restore_test`. Steps 101 to 200 give bit-equal losses and the same batch ids.

**Run by Release:** on main `317b31f3`, PASS with one process on the CPU, in 36 s. After [#899](https://github.com/theschoolofai/era-v5-lab/pull/899)
merged, it ran again on main `725fa613` with the same result. #899 adds `--optim muon` and `--resume-nproc`, which
restores at another world size.

**Output goes to:** the checkpoint store, which stage 10 reads.

## 9. Dashboard and alarms (Monitoring). Run by Release

The alarms, replayed on the metrics file of a short test run that Architecture keeps as evidence. The command is from
`teams/08-monitoring/alarms/README.md`:

```
python -I teams/08-monitoring/alarms/alarms.py --jsonl teams/05-architecture/experiments/evidence/run_a/metrics.jsonl
```

**Check:** it reads every step and reports the alarms.

**Run by Release:** on main `493e8da3`, it read 40 steps and raised no alarm, in under 1 s.

The dashboard itself needs the ClickHouse store. Its replay commands are in `teams/08-monitoring/alarms_dryrun1.md`.

**Output goes to:** the public dashboard.

## 10. Evaluation of checkpoints (Evaluation). Run by Release

The scorer reads a checkpoint from the store and checks the sha256 of every file. It scores the checkpoint and writes
one eval-mini v1 file.

```
python teams/09-evaluation/harness_lab/run_lab_ckpt.py --run-dir teams/07-infrastructure/jobs/restore_test/out/ckpt_store/b
```

Since [#1002](https://github.com/theschoolofai/era-v5-lab/pull/1002), the restore test names this folder `b`. Release's runs below came before #1002 and used `restore-b`.

**Check:** all seven checks of the output file print `ok`.

**Run by Release:** on main `317b31f3`, on the checkpoint of stage 8, one record, in 6 s. It ran again on main `725fa613` with the same result. The default scorer tests the pipeline. It is not an
evaluation score.

**Output goes to:** the evaluation tables.

## 11. Post-training (Post-training). Run by Release

The tests of the chat format, which the chat model uses, from `teams/10-post-training/chat-format/README.md`:

```
python -m pytest teams/10-post-training/tests/test_chat_template.py teams/10-post-training/tests/test_render.py -q
```

**Check:** every test passes.

**Run by Release:** on main `493e8da3`, 15 passed, in 32 s.

Post-training's tuning study, from `teams/10-post-training/results/lab5_dt_study.md`. It tunes a small CPU stand-in of
the model on a synthetic task, with full fine-tuning, low-rank adaptation (LoRA) and Deletion Tuning. It runs from
`teams/10-post-training/`:

```
cd teams/10-post-training
OMP_NUM_THREADS=4 python dt/run_lab5_dt_study.py --seeds 1 2 --out results/lab5_dt_study.json
cd ../..
```

**Check:** compare the output with the table in `lab5_dt_study.md`.

**Run by Post-training:** 885 s on a laptop CPU with 4 threads, as `lab5_dt_study.md` records. Release could not run
it on Windows: `sft/bench/train.py` imports `resource`, a Python module that exists only on Linux and macOS. On
Windows, run it in WSL.

**Plan:** `teams/10-post-training/docs/post_training_plan_v1.md` ([#882](https://github.com/theschoolofai/era-v5-lab/pull/882)).
**Code on main:** `teams/10-post-training/sft/` and `teams/10-post-training/rl-loop/`.

**Output goes to:** the chat model.

## 12. Quantization and export (Quantization). Run by Release

The tests of the tokenizer files for serving:

```
python -m pytest teams/12-quantization/tokenizer -q
```

**Check:** every test passes. Two tests need a llama.cpp checkout and skip without one.

**Run by Release:** on main `493e8da3`, 4 passed and 2 skipped, in 13 s.

The export of a checkpoint to the Hugging Face format, on a small random checkpoint, with Quantization's two scripts.
The weights are random, so the run tests only the flow:

```
python teams/12-quantization/scripts/make_random_checkpoint.py --tokenizer teams/03-tokenizer/release/tokenizer.json     --out random_run
python teams/12-quantization/scripts/export_hf.py --checkpoint random_run --out random_hf     --tokenizer teams/03-tokenizer/release/tokenizer.json --verify 64
```

The export needs transformers 4.57.6, the version that Quantization's `quantize_eval.py` installs for its converter.
With transformers 5.x, its check of the weight names stops the export.

**Check:** the line of test A1 ends with `PASS`: the same top token at every position, and a logit difference below
the limit.

**Run by Release:** on main `0f4cf34f`, A1 passed: the largest logit difference was 1.67e-06, with the same top token
on 4,096 of 4,096 positions. The two scripts took 4 s and 30 s.

[text: waiting for Quantization, the llama.cpp step that quantizes the exported folder]

**Code on main:** `teams/12-quantization/scripts/` and `teams/12-quantization/ollama/package_ollama.py`. The files on
Hugging Face carry the model card that TSAI approves (`publish_plan.md`, "One model card for Hugging Face and Ollama", proposed in [#921](https://github.com/theschoolofai/era-v5-lab/pull/921)).

**Output goes to:** the downloads and the laptop run.

## 13. Checks of public text (Release). Run by Release

```
python teams/11-release/style/check_style.py <file> --numbers
```

**Check:** 0 errors.

**Run by Release:** on every Release file of Capstone Lab 5.

**Output goes to:** TSAI's review of the public text.

## What each team contributed

The table is in `combined_repository.md`. Each owner team confirms its row.
