# T10 R1: post-training benchmark beyond the effort suite (3 Dec 2026)

**Open stand-in, not the capstone model.** Qwen/Qwen2.5-1.5B-Instruct @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
(Apache-2.0), its own chat template, greedy (temperature 0), one 16 GB CUDA GPU, batch 1. The numbers show that the
harness, the new slots and Stage C run end to end and what they measure; they say nothing about the G5 model.

TSAI's R1 ask: run the benchmark beyond the effort suite, meaning the tool, Indic and general slots, and Stage C. The review
repository holds no evaluation file, so the interface is a standalone module, `eval/r1_benchmark.py` (described in
`eval/README.md`, section R1), for TSAI to port.

## What changed

| Item | Before | Now |
|---|---|---|
| Slots resolved | v1 55 of 100; v2 proposal 85 (no run) | v3 proposal 100 of 100 (`eval/effort_manifest_v3_proposed.json`, `manifest_sha256` `b7c85f5051dc5ea3af2579c2c7628d90134dc1da7e4389c743b9b8107a43bfc5`) |
| Indic slots | 15 unavailable (no source) | 15 items from Team 10 `eval`-only templates, answers re-derived at run time, none stored. First build 14 Marathi and 1 Hindi; after the TSAI review 7 Marathi, 5 Kannada, 2 Telugu, 1 Hindi (section below) |
| Tool (20) and general (10) slots | never run | Stage B and Stage C run |
| Stage C | never run | run on all 14 preregistered slots (4 code, 4 math, 2 tool, 2 general, 2 Indic) |
| Model config | none | every plan and run takes `{name, context}`; the tests take it as an input (`R1_CONFIG`) |

Two bugs found and fixed on the way, each with a test in `eval/test_r1_benchmark.py`:
1. `HFBackend.prompt_ids` returned the key names `['input_ids', 'attention_mask']` with transformers 5, where
   `apply_chat_template(tokenize=True)` returns a `BatchEncoding`; it now reads `input_ids` (both return types tested).
2. The first `r1_benchmark.run` draft did not apply the suite's fixed `api_call` / `answer_key` format lines, and its
   prompt resolver did not pass the math answer reader. Runs from that draft were deleted, not reported. In the code
   that is committed, the defaults are the ones `effort_suite.py run` uses (instruction sha256 `728cb5c0…` for
   `api_call`, `00708ac0…` for `answer_key` in every record).

## Stage B: the 45 new slots, every label, common cap 1024

`results/r1_benchmark_20261203/stageB/` (180 cells, 180 ran; `effort_stageB.jsonl` sha256 `5f96ce47ec37e58f123fb0cb0d6c218f3fe6732b933851e70390c65eb9d77ee7`).

| category | 1k | 4k | 16k | 64k | median tokens | censored at cap |
|---|---:|---:|---:|---:|---:|---:|
| tool_agentic (20) | 11 | 12 | 12 | 11 | 32.5 | 0 of 80 |
| general (10) | 6 | 6 | 6 | 6 | 2 | 0 of 40 |
| indic (15) | 1 | 0 | 0 | 1 | 181 to 218 | 3 of 60 |

- The label changes nothing at a fixed cap: against 1k, 43 of 45 prompts score the same at each higher label (1 gained,
  1 lost; `summary.json` `matched_vs_1k`), and the median length change is 0 tokens.
- **General:** 6 of 10 is one above the best constant letter (always E scores 5 of 10, `eval/README.md` v2 section). Ten
  QASC slots cannot separate this model from a constant answer.
- **Indic:** 54 of the 58 misses are `no answer tag` (3 `wrong answer`, 1 `answer is not an integer`). Every template prompt asks, in its own language, for the final
  answer inside `<answer>...</answer>` (the template lint in `rl/indic/generate.py` enforces it); the stand-in answers in
  Marathi prose without the tag. This is a format result for the stand-in, not a checker gap.
- **Tool:** one API-Bank slot (`tool_agentic-16`) is correct at 4k and 16k only; the other 19 give the same result at every label.

## Stage C: label budget + 1024 reply allowance, bounded by the context (32,768 here)

`results/r1_benchmark_20261203/stageC/` (new categories, sha256 `eae08dfb003fc4cbdcaae2e9bd900eca0cecc283341b0c5982c2d15de3f22e4a`) and
`results/r1_benchmark_20261203/stageC_code_math/` (code and math, sha256 `8d5f0f308f7c2d590cc659f4225b30e08e51e7e48b1d94dd7081ae16d6e5d491`).
Code was scored by `rl-data/stdio_check.py` in its Docker sandbox (no network, read-only, all capabilities dropped).

| category (slots) | 1k (cap 2048) | 4k (cap 5120) | 16k (cap 17408) | 64k | median tokens 1k / 4k / 16k |
|---|---:|---:|---:|---|---|
| code (4) | 0 of 4 | 0 of 4 | 0 of 4 | unsupported | 608 / 644 / 635 |
| math (4) | 3 of 4 | 3 of 4 | 3 of 4 | unsupported | 497 / 448 / 506 |
| tool_agentic (2) | 1 of 2 | 1 of 2 | 1 of 2 | unsupported | 31 / 31 / 31 |
| general (2) | 1 of 2 | 1 of 2 | 1 of 2 | unsupported | 2 / 2 / 2 |
| indic (2) | 0 of 2 | 0 of 2 | 0 of 2 | unsupported | 470 / 331 / 8831 |

- 42 cells ran, 14 unsupported: at context 32,768 the 64k budget (65,536) cannot fit next to any prompt, so every 64k
  cell is recorded `unsupported` with the reason and never run at a smaller cap.
- With room to think, the stand-in still writes the same length at every label (code medians within 6%, math within 13%).
  The 16k Indic median (8,831) is one reply of 253 tokens and one that repeats a phrase until the 17,408 cap, not reasoning.
- Code misses: 11 `wrong answer on a test`, 1 `error on a test`. Math misses: 3 `wrong answer`.

## The same plan at the dry-run-2 config

`r1_config_dryrun2.json` is `dryrun2-1234`, context 2048 (its checkpoint manifest `block_size`). Only 1k is testable:

```
$ python teams/10-post-training/eval/r1_benchmark.py ceilings --prompt-tokens 400
{"config": "dryrun2-1234", "context": 2048, "labels": {"1k": {"budget": 1024, "cap": 1648, "testable": true, "note": "bounded by context 2048 to 1648"}, "4k": {"budget": 4096, "cap": 1648, "testable": false, "note": "context 2048 cannot hold prompt 400 + budget 4096"}, "16k": {"budget": 16384, "cap": 1648, "testable": false, "note": "context 2048 cannot hold prompt 400 + budget 16384"}, "64k": {"budget": 65536, "cap": 1648, "testable": false, "note": "context 2048 cannot hold prompt 400 + budget 65536"}}}
```

At the production context TSAI sets on 5 Dec, the same command and `R1_CONFIG=PROD.json` on the tests give the table for
that config.

## Cost

| run | cells ran | generated tokens | generation wall s | tok/s (batch 1) | process wall | peak device memory |
|---|---:|---:|---:|---:|---|---|
| Stage B, new categories | 180 | 19,557 | 305.3 | 64.1 | 5:03 | 5,024 MiB |
| Stage C, new categories | 18 | 19,457 | 286.3 | 68.0 | 4:41 | 5,024 MiB |
| Stage C, code and math | 24 | 14,297 | 218.3 | 65.5 | 3:42 | 4,359 MiB |

Peak device memory is the largest reading of the device counter, sampled every 5 s (idle reading 472 MiB), so it
includes the CUDA context. Idle time between cells is not resolved: the summed per-cell generation time (305.3 s for
Stage B) and the process wall time (5:03, including the model load) agree to about 1%, so it is small but not measured.

## Commands

```bash
# CPU tests (no model, no network); the R1 tests at any config with R1_CONFIG=FILE
python -m pytest teams/10-post-training/eval -q -p no:cacheprovider
# 119 passed, 2 skipped (the 2 v2 tests that need EFFORT_V2_DATA)

# manifest (deterministic; test_the_builder_is_deterministic rebuilds it)
python teams/10-post-training/eval/effort_suite.py build-v3-manifest --out teams/10-post-training/eval/effort_manifest_v3_proposed.json \
    --indic-files templates/indic_templates.yaml templates/drafts/kn_templates_draft.yaml templates/drafts/te_templates_draft.yaml
# {"manifest_sha256": "7eebc0857cb81309972e3b723231191cbf63435a553d7c64c50e4ea2883568c9", "resolved": 100}   (first build: b7c85f50…)
python teams/10-post-training/eval/effort_suite.py verify --manifest teams/10-post-training/eval/effort_manifest_v3_proposed.json \
    --categories tool_agentic,general,indic --source-dir qasc=DIR/qasc --source-dir api_bank=DIR/api-bank
# "prompts_verified": 45

# runs (CFG.json = {"name": "qwen2.5-1.5b-instruct-standin", "context": 32768}; HF_HUB_OFFLINE=1)
python teams/10-post-training/eval/r1_benchmark.py run --stage B --backend hf --model Qwen/Qwen2.5-1.5B-Instruct \
    --config CFG.json --out teams/10-post-training/results/r1_benchmark_20261203/stageB \
    --source-dir qasc=DIR/qasc --source-dir api_bank=DIR/api-bank
# {"stage": "B", ..., "cells_ran": 180, "cells_unsupported": 0}
python teams/10-post-training/eval/r1_benchmark.py run --stage C ... --out .../stageC          # same sources
# {"stage": "C", ..., "cells_ran": 18, "cells_unsupported": 6}
python teams/10-post-training/eval/r1_benchmark.py run --stage C ... --out .../stageC_code_math --categories code,math \
    --execute-code --source-dir code_contests=DIR/code_contests/data --source-dir hendrycks_math=DIR/hendrycks_math
# {"stage": "C", ..., "cells_ran": 24, "cells_unsupported": 8}
python teams/10-post-training/eval/r1_report.py teams/10-post-training/results/r1_benchmark_20261203/*/effort_stage*.jsonl
```

`DIR` holds the pinned files (QASC and API-Bank at the v2 revisions; `deepmind/code_contests` @ `802411c3`, the 4
Stage C shards only; `EleutherAI/hendrycks_math` @ `21a56338`, algebra and geometry train). Every prompt is re-read and
its sha256 checked against the manifest before anything runs. The math run needs `math-verify`.

## After the TSAI review on #1290: Indic slots spread over languages (3 Dec)

TSAI approved #1290 with two notes: R1 stays open until it runs on our checkpoint, and the 15 Indic slots (14 Marathi,
1 Hindi) should be spread over our Indic languages.

- **Spread:** the builder now draws round-robin over every language that has `eval` templates, from the main template
  file and `rl/indic/templates/drafts/*.yaml`. The result is 7 Marathi, 5 Kannada, 2 Telugu and 1 Hindi. Kannada,
  Telugu and Hindi have only 8 `eval` templates between them, so Marathi fills the remaining 7. Tamil (Team 2's drafts,
  #1202, open) joins on the next rebuild. Bengali, Gujarati, Malayalam, Odia and Punjabi have no template yet.
- **Manifest:** `manifest_sha256` `7eebc0857cb81309972e3b723231191cbf63435a553d7c64c50e4ea2883568c9`, replacing
  `b7c85f50…`. Only the 15 Indic slots and their exclusion hashes changed; the 85 other slots are equal objects (tested).
  Stage C's two Indic slots are now `hi_f4_compare_choice` and `kn_f4_add`.
- **Provenance:** each slot pins its own template file and that file's sha256. Draft slots carry the file header as
  `provenance`. The two Telugu templates are AI-drafted (open-weight DeepSeek, MIT licence, team reviewed), and their
  `licence` says so; they are `eval` only, as the rule for AI-written tasks requires.

Rerun on the stand-in, Indic slots only, same settings as above (`--categories indic`):

| run | cells ran | 1k | 4k | 16k | 64k | censored at cap | records |
|---|---:|---:|---:|---:|---:|---:|---|
| Stage B, cap 1024 | 60 | 1 of 15 | 0 of 15 | 0 of 15 | 1 of 15 | 20 | `indic_spread_stageB/` (sha256 `27731177dc60ee9a507b59c8fcfb25602353b30951a1b69ccb4da496f5fafa66`) |
| Stage C, label budget + 1024 | 6 | 1 of 2 | 0 of 2 | 0 of 2 | unsupported | 1 | `indic_spread_stageC/` (sha256 `576e5a7356bae927d88ad07789265bb178c2a25c31235366289f3cefbb5d0b7a`) |

- By language, Stage B: Hindi 1 of 4 cells, Marathi 1 of 28, Kannada 0 of 20, Telugu 0 of 8.
- 57 of the 58 Stage B misses are `no answer tag` and 1 is `wrong answer`: the same format failure as before, now in
  four scripts. The indic checker scores the accepted answer 1 and a reply with no tag 0 for every slot
  (`test_indic_checker_scores_the_key_one_and_a_wrong_answer_zero_in_every_language`).
- Cost: Stage B 30,427 generated tokens in 461.5 s of generation (65.9 tok/s), process 7:26; Stage C 17,805 tokens in
  277.0 s (64.3 tok/s), process 4:29.
- The Indic rows in the Stage B and Stage C tables above come from the first manifest (`b7c85f50…`). They are kept as
  run, and their records cite that sha.

## R1 on our checkpoint: `dryrun2-1234` (TSAI note 1)

The G5 model with the G10 chat template (`--backend team5`), loaded through `rl-loop/team5_adapter.py` as a READY
`g5_delivery` bundle: weights `8d1600b2…` (176,398,881 parameters), `block_size` 2048, so the run uses
`eval/r1_config_dryrun2.json` (context 2048). `dryrun2-1234` is the pretrained checkpoint only (1,221 steps, no SFT).

How the bundle was built (every input checked by hash):

| Input | Where | sha256 |
|---|---|---|
| tokenizer | `teams/03-tokenizer/release/tokenizer.json` (on main since #1292) | `e6b93a93…` = the run manifest's `artifacts.tokenizer_sha256` |
| KE2 table | `teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz` | `e19a6cae…` = `artifacts.table_file_sha256` |
| Team 5 code | lab commit `85b4f529` (G5 packing plan, 26 Nov) | all 16 `manifest.sources` hashes match; current main does not (`train_week2.py` changed in #847), and the adapter refuses it |
| probe | `capstone/make_probe_file.py` (Team 5's loader and loss, no adapter code) | mean NLL 6.610155 on 32 targets; the adapter reproduces it within `atol` 1e-4 before it builds |

```bash
# G5 = a checkout of lab commit 85b4f529; RUN = the dryrun2-1234 run folder (checkpoint.pt, manifest.json, summary.json)
python teams/10-post-training/capstone/make_probe_file.py --g5-root G5 --run RUN --tokenizer teams/03-tokenizer/release/tokenizer.json \
    --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --out probe.json --device cuda
python teams/10-post-training/capstone/make_adapter_config.py --g5-root G5 --run-folder RUN --tokenizer teams/03-tokenizer/release/tokenizer.json \
    --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --origin g5_delivery --probe-file probe.json --out adapter.yaml
python teams/10-post-training/eval/r1_benchmark.py run --stage B --backend team5 --adapter-config adapter.yaml --device cuda \
    --config teams/10-post-training/eval/r1_config_dryrun2.json --out teams/10-post-training/results/r1_benchmark_20261203/dryrun2/stageB \
    --source-dir qasc=DIR/qasc --source-dir api_bank=DIR/api-bank
python teams/10-post-training/eval/r1_benchmark.py run --stage C ... --out .../dryrun2/stageC \
    --categories code,math,tool_agentic,general,indic --execute-code (all four source dirs)
```

Results (manifest `7eebc085…`, `model_id` `g5:85b4f529c9f0d0ea8deb0d326622769eff8e3612`, template `g10`, greedy):

| run | cells | ran | unsupported | correct | censored at cap | records |
|---|---:|---:|---:|---:|---:|---|
| Stage B, 45 new slots x 4 labels, cap 1024 | 180 | 180 | 0 | 0 | 180 | `dryrun2/stageB/` (sha256 `821c6cb11cd14678b7e9d3ec49ebc21f222e8da40d73412d15f66fa55e8cb087`) |
| Stage C, all 14 preregistered slots x 4 labels | 56 | 14 | 42 | 0 | 14 | `dryrun2/stageC/` (sha256 `6d62dcd50a335c1f9b4a17ca09704f7099f911f57ca212b58a7d6d1c76031cfd`) |

- **0 of 194 cells correct, and every cell ran to its cap.** The checkpoint is pretrained only: it never emits
  `<|im_end|>` and repeats a phrase until the cap. That matches the `base` row of Study 12
  (`results/dryrun2_real_dt_mlp_pareto_study12_20261202.md`: 0 of 32 turns closed, 100% repetition loops). This is the
  floor that the SFT and RL arms on the production checkpoint are measured against, not a harness failure; the same
  harness scores the stand-in above (Stage B tool 11 to 12 of 20, Stage C math 3 of 4).
- **Stage C at context 2048 tests only the 1k label.** All 42 cells at 4k, 16k and 64k are recorded unsupported with
  the reason (`context 2048 cannot hold prompt N + 4k budget 4096`); prompts are 47 to 993 p1536 tokens, and the 1k
  ceilings are 1,055 to 2,001 (budget + 1024, bounded by the context; the 993-token prompt leaves 1,055, still above the 1k budget).
- Miss reasons: Stage C code `no code block` 4, math `wrong answer` 4, tool `no single well-formed API call found` 2,
  Indic `no answer tag` 2, general `no answer found` 2.
- **Cost:** Stage B 184,320 generated tokens in 5,406 s of generation (34.1 tok/s, batch 1, no KV cache), process
  1:25:47; Stage C 25,136 tokens in 1,103 s (22.8 tok/s), process 17:42. Peak device memory 8,609 MiB in Stage B and
  11,934 MiB in Stage C (sequences near 2,048 tokens), from the device counter sampled every 5 s.
- The adapter's KV-cache path (`bundle.kv_cache`, `rl-loop/g5_decode.py`) gave byte-identical completions on 4 Stage B
  cells but no speed-up (37 to 46 s against 35 s per cell), so the time is per-step overhead; it is not used here.
- **Not yet:** the same run on the SFT arms and on the production checkpoint at its config (`R1_CONFIG`), which is
  where Stage C's 4k and 16k labels become testable.

## Second TSAI review on #1305: no AI-drafted or unsigned templates (3 Dec)

TSAI held the manifest freeze for three fixes:
1. "the two Telugu slots come from AI-drafted templates; the 3 Nov rule says RL text is written by people, so replace
   them with human-written Telugu items or drop them";
2. "slot indic-11 (kn_f5_passage_who) is marked 'fix' by the Kannada reader in #1306; swap it until fixed";
3. "rename capstone/kaggle_t4.py to a name without a GPU model".
Also: "every Kannada and Telugu template used needs a team2_reviewer".

Done:
- **Rule in the builder** (`effort_suite._slot_usable`): a draft template fills a slot only when its file is not
  marked AI-drafted and it carries a `team2_reviewer`. A template its reader marked "fix" has none, so it is left out.
  Tested in `test_effort_suite_v3.py`.
- **Kannada:** the Team 2 Kannada reader's OK in #1306 is recorded as `team2_reviewer: keshavamurali` on
  `kn_f1_change`, `kn_f6_minutes`, `kn_f4_compare_choice` and `kn_f4_add` (still `eval`). `kn_f5_passage_who` has
  no reviewer until its fix is read again, so it is out.
- **Telugu:** the two AI-drafted templates are dropped. Three new Telugu templates, `te_templates_v2_draft.yaml`
  (prompt wording by the Team 10 lead), wait for the Team 2 Telugu reader. They fill no slot until signed.
- **Manifest:** `manifest_sha256` `e75f05fd47e875a9e2cb5f0cde349579b3a1ca85c2ffdb59f14d5e0db3cd4fb1`: 10 Marathi,
  4 Kannada, 1 Hindi. Every slot is `team-written`; the Kannada slots carry their reader's handle. The
  `provenance` field and the source-level licence mismatch of the previous build are gone with the Telugu slots.
  Stage C's two Indic slots are `hi_f4_compare_choice` and `kn_f4_add`.
- **Rename:** `capstone/kaggle_t4.py` is now `capstone/kaggle_notebook.py`, with its references and the GPU wording
  around them.
- **Open question for TSAI:** `hi_f4_compare_choice` (Hindi, main template file) has no `team2_reviewer` either. The
  review named Kannada and Telugu, so it stays; Team 10 asks the Hindi reader, or swaps it if TSAI prefers.

Rerun on the new manifest, Indic slots only (`--categories indic`), same settings as above:

| run | cells ran | 1k | 4k | 16k | 64k | records |
|---|---:|---:|---:|---:|---:|---|
| stand-in, Stage B | 60 | 1 of 15 | 0 of 15 | 0 of 15 | 1 of 15 | `indic_spread_stageB/` (sha256 `dd0481ec320d3b13c86921a95c5afc469b111dd682553e6ac9edd9bd46c252e4`) |
| stand-in, Stage C | 6 | 1 of 2 | 0 of 2 | 0 of 2 | unsupported | `indic_spread_stageC/` (sha256 `9bd9590bc204963f7432e486aa754370c6abed124c255d44c00209381e94b70a`) |
| `dryrun2-1234`, Stage B | 60 | 0 of 15 | 0 of 15 | 0 of 15 | 0 of 15 | `dryrun2/indic_stageB/` (sha256 `662d57891a24da577f94fedf958e8d656232bc0613fd9d1bc90314d86d00fe5e`) |
| `dryrun2-1234`, Stage C | 2 | 0 of 2 | unsupported | unsupported | unsupported | `dryrun2/indic_stageC/` (sha256 `9291688284bcfe2e61419ed13b6104c118cfd9973d53675d48ae19b11866fd79`) |

- By language, stand-in Stage B: Hindi 1 of 4 cells, Marathi 1 of 40, Kannada 0 of 16. 57 of the 58 misses are
  `no answer tag`.
- `dryrun2-1234`: every cell runs to its cap with no answer tag, as on the other slots (pretrained only). Its Stage
  B rows for the other 30 new slots (`dryrun2/stageB/`) were run on the previous build; those slots are unchanged.
- The other 85 slots are equal objects in all three builds (tested), so their records from the runs above stand.
  The Indic rows of the earlier tables cite `b7c85f50…` or `7eebc085…` and are kept as run.

## Follow-up after TSAI's approval of #1305 (4 Dec)

TSAI's re-check: "Hindi slot indic-00 needs a team2_reviewer. Marathi templates: record the reviewer from the sheet in the field."

- **Marathi:** `team2_reviewer: patilvijay23` on all 37 templates (the second read on #226: 174 OK, 11 FIX, fixes applied),
  still `eval`; the sign-off row in `rl/indic_prompts_v0.md` names both reads. The reader's native status is asked.
- **Kannada:** `kn_f5_passage_who` carries the reader's joined forms (#1326); it has no reviewer until the reader's
  second read, so it is still not a slot.
- **Hindi:** `hi_f4_compare_choice` (indic-00) waits for the Hindi reader's read; it stays the slot meanwhile.
- **Manifest:** `527dea02f9c06f31e702bd3be47079bf7c611ea4578ed7dc1e9a8e799672f4ee`. Against #1326's `88bcc768…` only
  the reviewer fields and the main template file's sha256 change: the same 15 templates, prompt hashes and Stage C, so
  every record above stands and no rerun is needed.

## Not done, and why

- **R1 on the production checkpoint.** Done on `dryrun2-1234` (section above). The production checkpoint and its
  config come from the 5 Dec briefing; the same commands with `--config PROD.json` run it. **Needs GPU run** then.
- **Stage C at 64k.** No context here holds a 65,536-token budget; recorded unsupported, as the rule says.
- **One seed, greedy.** Stage A/B on OLMoE and Qwen3.6 used two samples at T 0.7; this run is one greedy sample per cell.
- **v3 is a proposal.** `effort_manifest.json` (v1) and `effort_manifest_v2_proposed.json` are unchanged. v3 becomes
  the suite only on the lead's sign-off; the Indic slots switch to reader-approved templates once Team 2 signs them.
- **Human read of the 45 new prompts:** not done (QASC distractors can be valid; Indic items are template fills).
- Every output record carries `do_not_train: true`; the 15 Indic task ids and prompt hashes are in the manifest's
  `training_exclusion`, and `effort_suite.py guard` checks training files against them.
