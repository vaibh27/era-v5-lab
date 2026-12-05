# Team 9 evaluation data plan v1

TSAI closure item 1 for 09 Evaluation (G9, Fri 4 Dec 19:20 IST): "Mini-benchmark data plan as a PR: each dataset,
revision, licence, size, and the shard layout (separate shard sets per lane: pretrain checks, post-training, RL prompts,
mini benchmarks)."

This is a plan. No production shards are built yet. It lists every dataset Team 9's evaluation reads, where each one
goes, and how the four shard sets are laid out. It uses the same physical format as Team 10's plan
([#1394](https://github.com/theschoolofai/era-v5-lab/pull/1394), `teams/10-post-training/docs/post_training_shard_plan.md`):
Team 1's shard contract, one manifest per set.

| File | What |
|---|---|
| `eval_data_plan_v1.json` | The plan as data: four lanes, 23 sources, each with repo, revision, licence, items used and status |
| `eval_data_plan.py` | `check` compares the plan with the repo's own pins; `measure` writes the sizes; `table` prints the tables below |
| `measured_v1.json` | The sizes: Hub file bytes at the pinned revision, GitHub file bytes (sha256 checked), repo files, p1536 token counts |
| `tests/test_eval_data_plan.py` | 24 CPU tests (no download, no GPU) |
| `logs/` | The output of the commands below |

## Summary

- **Four shard sets, one per lane**, each under its own private prefix with its own `manifest.json`:
  `corpus/private/eval/{pretrain_checks,mini_benchmarks,post_training,rl_prompts}/<release>/`. A job opens the manifests
  it is given by name. It never scans a shared folder. Training workers get no read access to any of the four
  (TSAI sets the store permissions; a prefix name alone does not enforce them). `corpus/private/eval/` is the evaluation
  copy: read by evaluation jobs and the trainer's in-run evaluation, never a training input. The lane names
  `rl_prompts` and `mini_benchmarks` also exist under `corpus/*/post_training/` (Team 10's sets,
  [#1407](https://github.com/theschoolofai/era-v5-lab/pull/1407)); those are different sets with their own manifests.
- **One physical format:** Team 1's `shard_format_v1.md`: `.bin` (1,024-byte header with the tokenizer sha256 in slots
  3–10, uint32 IDs), `.idx.npy`, `.docs.parquet`, and the per-shard JSON manifest. p1536 tokenizer (`e6b93a93…`), one EOS
  (130,822) after each document.
- **One source, one lane.** A source used in two lanes is listed in each lane with its own items, or it is a declared
  copy (`rl_rollout_check` = the rows and held-out input of the profile the rollout job runs), or derived from a
  source in its own lane (`heldout_v1_quick`). `check` refuses anything else.
- **Every revision and licence below is checked against what the repo already pins**: the fingerprint registry
  (`decontam/benchmarks.toml`), `minibench_v1.yaml`, the eval-mini spec and `eval_lab_v1.yaml`. Item counts are
  recomputed from those files, not typed in.
- **Sizes:** pretrain checks 42,077 documents (38.0 M tokens; 33 of the shards are Data A's own); mini benchmarks 6,084
  rows and 312,018 tokens (200 rows and 45,632 tokens of them IndicGenBench); post-training 2,470 lm-eval items plus 13
  prompts; RL prompts 16 prompts plus the rollout-check copy. Each new pack fits in one shard (Team 1's cap is 2^26
  tokens per shard).

## The four lanes

<!-- tables:start -->
### pretrain_checks

| Source | Revision | Licence | Source size | Items used | Shard docs / tokens (full) | Status |
|---|---|---|---:|---|---|---|
| `corpus-v1 validation split` | corpus-v1 (33 shard manifests; files checked against them by val_bpb/get_corpus_v1.py) | Per pack, in each shard manifest (license, license_source) | 177.35 MB (33 shards) | - | 40,958 docs, 37,438,072 tokens | on main |
| `Team 5 heldout_v1 (15 slices)` | sha256 21c6e4b2 | ODC-By-1.0 or MIT, per slice (teams/05-architecture/heldout_v1/README.md) | 4.29 MB (2 files) | - | 1,059 docs, 550,101 tokens | on main |
| `heldout_v1 quick prefixes` | minibench_lab.py heldout_inputs(profile quick): 4 documents per slice by sha256 of the id, each cut at 1,024 UTF-8 bytes | As heldout_v1 | 56.3 KB | quick 60 | 60 docs, 7,763 tokens | on main |

### mini_benchmarks

| Source | Revision | Licence | Source size | Items used | Shard docs / tokens (full) | Status |
|---|---|---|---:|---|---|---|
| `allenai/ai2_arc` | 210d026f | CC-BY-SA-4.0 | 0.55 MB (2 files) | full 200, quick 64 | 800 rows, 28,835 tokens | on main |
| `Rowan/hellaswag` | 218ec52e | MIT per the dataset card, but disputed (wikiHow DMCA, 2026-09-14) | 6.32 MB (1 file) | full 100, quick 32 | 400 rows, 17,734 tokens | on main |
| `cais/mmlu` | c30699e8 | MIT | 3.67 MB (57 files) | full 171, quick 57 | 684 rows, 38,073 tokens | on main |
| `ai4bharat/MILU` | 846d7016 | CC-BY-4.0 (gated) | 6.48 MB (4 files) | full 200, quick 80 | 800 rows, 33,767 tokens | on main |
| `openai/openai_humaneval` | 7dce6050 | MIT | 83.9 KB (1 file) | full 50, quick 16 | 50 rows, 7,082 tokens | on main |
| `google-research-datasets/mbpp` | 4bb6404f | CC-BY-4.0 | 0.12 MB (1 file) | full 50, quick 16 | 50 rows, 5,737 tokens | on main |
| `arithmetic` | seed 20261128, kinds add2 sub2 add3 mul2x1 add2_deva | Generated by Team 9 (no third-party text) | - | full 250, quick 100 | 1,000 rows, 8,639 tokens | on main |
| `TIGER-Lab/MMLU-Pro` | b189ec76 | MIT | 4.14 MB (1 file) | full 150, quick 24 | 1,500 rows, 114,471 tokens | on main (revision 2) |
| `indic-gen-bench XQuAD-IN (hi bn ta te)` | c96a10d9 | CC-BY-SA-4.0 | 13.62 MB (4 files) | full 100, quick 32 | 100 rows, 19,249 tokens | on main (revision 2); items from minibench_indic_gen.py |
| `indic-gen-bench CrossSum-IN (hi bn ta te)` | c96a10d9 | CC-BY-NC-SA-4.0 | 5.64 MB (4 files) | full 100, quick 32 | 100 rows, 26,383 tokens | on main (revision 2); items from minibench_indic_gen.py |
| `latex` | seed 20261128, kinds frac power env | Generated by Team 9 (no third-party text) | - | full 150, quick 60 | 600 rows, 12,048 tokens | on main (revision 2) |

### post_training

| Source | Revision | Licence | Source size | Items used | Shard docs / tokens (full) | Status |
|---|---|---|---:|---|---|---|
| `cais/mmlu` | c30699e8 | MIT | 3.67 MB (57 files) | full 570 | at build | on main |
| `allenai/ai2_arc` | 210d026f | CC-BY-SA-4.0 | 0.20 MB (1 file) | full 500 | at build | on main |
| `Rowan/hellaswag` | 218ec52e | MIT per the dataset card, but disputed (wikiHow DMCA, 2026-09-14) | 6.32 MB (1 file) | full 400 | at build | on main |
| `ai4bharat/MILU` | 846d7016 | CC-BY-4.0 (gated) | 7.15 MB (8 files) | full 400 | at build | on main |
| `TIGER-Lab/MMLU-Pro` | b189ec76 | MIT | 4.19 MB (2 files) | full 300 | at build | on main |
| `facebook/belebele` | 7899cdfa | CC-BY-SA-4.0 | 10.35 MB (3 files) | full 300 | at build | on main |
| `prompts_heldout/instr_v1.jsonl` | sha256 d858272e | Written by Team 9 (no third-party text) | 6.6 KB (1 file) | full 13 | 13 prompts, 362 content tokens + template | on main |

### rl_prompts

| Source | Revision | Licence | Source size | Items used | Shard docs / tokens (full) | Status |
|---|---|---|---:|---|---|---|
| `prompts_heldout/math_v1.jsonl` | sha256 c3375c8c | Written by Team 9 (no third-party text) | 7.8 KB (1 file) | full 16 | 16 prompts, 498 content tokens + template | on main |
| `rollout-check items` | - | As each mini_benchmarks source | - | - | copy: the quick rows of mini_benchmarks and their held-out pack (default profile) | on main (revision 2) |
<!-- tables:end -->

"Source size" is the bytes of the files the loader reads, at the pinned revision (`measure --hub`; the GitHub files
from the eval cache, with their registry sha256 checked). "Shard docs / tokens" is p1536 tokens with one EOS per
document. For mini-benchmark rows the prompt and the continuation are encoded on their own. That is exactly how code and
gold-text tasks are scored. Choice tasks go through the lm-eval-style split, so their stored count can differ by about
one token per row. "at build" means the count needs the renderer that is not run here (lm-eval 0.4.13 requests).

The held-out slices of `heldout_v1` (per-document dataset, revision and licence are in its sources file):

| Slices | Source | Revision | Licence |
|---|---|---|---|
| as bn gu hi kn ml mr or pa ta te | `HuggingFaceFW/fineweb-2` | af9c1333 | ODC-By-1.0 |
| en | `allenai/c4` | 1588ec45 | ODC-By-1.0 |
| code | `Fsoft-AIC/the-vault-function` | 505c6790 | per file: Apache-2.0, BSD-2/3-Clause, CC0-1.0, ISC+MIT, MIT, Unlicense |
| math | `EleutherAI/proof-pile-2` | 901a9273 | ODC-By-1.0 |
| sci | `allenai/peS2o` | 636a503e | ODC-By-1.0 |

## What each lane is for

| Lane | Read by | One shard document is | Extra `docs.parquet` columns | Private sidecar |
|---|---|---|---|---|
| `pretrain_checks` | `in_run_eval.py` (R1), `val_bpb.py`, the held-out part of `minibench_lab.py` | one held-out document | `slice`, `source_dataset`, `source_revision`, `licence` | none |
| `mini_benchmarks` | `minibench_lab.py`, `minibench_gguf.py`, Team 12's `run_loop.py` | one scored row: prompt, then one option (or the gold continuation) | `task`, `item_id`, `option`, `gold`, `prompt_tokens`, `cont_bytes`, `quick`, `smoke` | none (the gold flag is not model input, and the set is eval-only) |
| `post_training` | `run_lab_ckpt.py --tier AB` (base vs SFT vs RL, Team 10's `forgetting.py`) | one lm-eval request (few-shot context + continuation); a chat prompt up to the open assistant turn | `task`, `doc_id`, `request_idx`, `ctx_tokens`, `gold`, `num_fewshot`; prompts: `prompt_id`, `kind` | `expect` of each prompt, keyed by `prompt_id` |
| `rl_prompts` | `rollout_scorer.py` (Team 10's rollout check), Team 10's RL evaluation | a math prompt up to the open assistant turn; rollout-check rows and held-out documents as in `mini_benchmarks` and `pretrain_checks` | as `mini_benchmarks`; prompts: `prompt_id`, `kind` | the answer of each prompt, keyed by `prompt_id` |

Rules that hold in every lane:

- **The stored IDs are the IDs the scorer feeds the model today**, not a fresh encode of the joined text. Code and
  gold-text rows are encoded in two parts, so a joint encode could merge tokens across the boundary. `prompt_tokens` /
  `ctx_tokens` mark the boundary. The reader drops the storage EOS, as #1394 does for RL and benchmark prompts.
- **Bits per byte divide by the stored text's UTF-8 bytes**: `n_raw_bytes` for documents (Team 1's rule),
  `cont_bytes` for a mini-benchmark row (what `minibench_lab.py` divides by today).
- **quick and smoke items are row selections, not more shards.** Every quick and smoke item is one of the full items of
  its task (checked by rendering all three profiles), so a quick run reads the same shard files. The one exception is
  the **quick held-out input**: 4 documents per slice, each cut at 1,024 UTF-8 bytes. A token prefix is not the
  encoding of a byte prefix, so these 60 documents are their own pack, `pc-heldout-v1-quick`, made by the scorer's own
  `heldout_inputs()` and checked against its sha256 (`08f366c1…`, the `heldout_sha256` of every quick run).
- **corpus-v1 validation is not rewritten.** It is already in this format. The `pretrain_checks` manifest lists its 33
  per-shard manifests by sha256, and `in_run_eval.py` keeps reading Data A's files.

## Layout of one release

```
corpus/private/eval/mini_benchmarks/<release>/
  manifest.json                         the release manifest (below)
  mb-arc-full-000000.bin                one pack per source, one split per shard (Team 1's rule)
  mb-arc-full-000000.idx.npy
  mb-arc-full-000000.docs.parquet
  mb-arc-full-000000.json               Team 1's per-shard manifest
  mb-hellaswag-full-000000.*  ...  mb-latex-full-000000.*
```

`check` prints the pack ids of every lane (`logs/check.log`): `pc-heldout-v1`, `pc-heldout-v1-quick`; `mb-arc` … `mb-latex` (11);
`pt-mmlu` … `pt-instr-v1` (7); `rl-math-v1`, `rl-rollout-check`. The lane prefix keeps every pack id unique across
the four sets.

**Release manifest** (`manifest.json`, one per lane): `lane`, `release`, the sha256 of `eval_data_plan_v1.json` it was
built from, the build commit, `tokenizer_sha256`, `eos_token_id`, the allowed consumers, and for each source its repo,
revision, licence and file sha256. For each shard: path, per-shard manifest sha256, payload and index sha256, split,
docs and tokens. Sidecars: name, sha256, key. `mini_benchmarks` and `rl_prompts` also carry the suite revision and
`items_sha256` (revision 2 with IndicGenBench: `5d833ac9…`, the full ITEM_PINS of `minibench_lab.py`).
`pretrain_checks` carries the 33 corpus-v1 manifest sha256s. In each per-shard manifest, `dataset_version` is `eval-<lane>-v1` and `license` / `license_source` are the
source's row in this plan.

## Build and accept a release (next PR, not in this one)

1. `eval_data_plan.py check` passes, and every input file is staged and sha256-checked (`minibench_stage.py` from #1413
   for the revision-2 files; Hub snapshots at the pinned revision).
2. Render with the scorer's own code: `minibench_items.load_items`, lm-eval 0.4.13 with the spec's doc ids and seeds,
   Team 10's chat template for the prompts. Write the IDs with G6's `write_shard()` and Team 1's header sha256, as
   `shard_writer.py` does after it encodes. The IDs come from the scorer, so the writer must not encode again.
3. Accept only when: Team 1's `verify_shards.py` passes on each lane; reading a lane back gives the same token IDs and
   `items_sha256` as the live scorer (the ITEM_PINS of `minibench_lab.py`); the held-out documents give the same text
   sha256 and byte totals; the training loader refuses an eval manifest (negative test); the canary scan and v3.2
   fingerprint check of the training shards still find none of these items.
4. Publish the four manifest sha256s and the counts in this folder. The payloads stay in the private store. A changed
   source, item set or template is a new release.

## Licence notes

- **HellaSwag**: the card says MIT, but wikiHow filed a DMCA takedown (2026-09-14). The registry status is `skip`:
  scored as an internal diagnostic only, never redistributed or fingerprinted. TSAI decides public tables (#909).
- **CrossSum-IN**: CC-BY-NC-SA-4.0. NC is allowed for data under the 28 Nov rule, and this set is evaluation only.
  Not redistributed.
- **MILU** is gated (CC-BY-4.0): the build needs a Hub token that has accepted its terms.
- **CC-BY-SA** sets (ARC, Belebele, XQuAD-IN): attribution travels in each shard manifest (`license`,
  `license_source`). Nothing here is published outside the private store.
- **Not in any lane**: FLORES-200, IN22-Gen, IN22-Conv and GSM8K are decontamination only (fingerprinted, never scored).
  Team 10's SFT, RL prompt pools and post-training benchmarks are Team 10's own sets (#1394); Team 9 checks them with
  the v3.2 fingerprints and does not copy them. The safety test list (#1308) joins `post_training` as a new release once
  it merges.

## Open points for TSAI

1. Store prefix: `corpus/private/eval/<lane>/`, the TSAI-only side of `teams/02-data-b/pipeline/stream_v1.md`, as
   #1394 uses for its private sets. Is that the prefix you want?
2. May the IndicGenBench rows (XQuAD-IN, CrossSum-IN) run as label-only diagnostics on lab checkpoints, as you
   approved ARC-Easy, HumanEval and MBPP on #929? (MMLU-Pro is already allowed by Decision 7.)
3. Team 10's #1394 also has a `mini_benchmarks` set: their post-training generation benchmarks. Ours is the
   per-checkpoint likelihood suite. We keep two separate sets with their own manifests. Is that what you want, or one set?

## How to run

From the repo root (CPU; `check` and the tests need no download):

```bash
python teams/09-evaluation/data_plan/eval_data_plan.py check
python -m pytest -p no:cacheprovider -q teams/09-evaluation/data_plan/tests
python teams/09-evaluation/data_plan/eval_data_plan.py table
# sizes (needs the Hub, the eval cache with the revision-2 files from minibench_stage.py, and the p1536 tokenizer):
python teams/09-evaluation/data_plan/eval_data_plan.py measure --hub --cache <hf hub cache> --cache <eval cache> \
    --tokenizer <tokenizer.json> --minibench-code teams/09-evaluation/harness_lab \
    --out teams/09-evaluation/data_plan/measured_v1.json
```

Outputs are in `logs/`: `check.log`, `check_rev2.log` (the check against #1413's `minibench_v1.yaml`), `pytest.log`,
`measure.log`.
