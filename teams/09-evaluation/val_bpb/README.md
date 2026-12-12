# Task 2: bits per byte on the validation shards, per pack and lane

Team 9, Lab 5 (design 4, metric_v1, [#971](https://github.com/theschoolofai/era-v5-lab/pull/971)).
Status: ready for review. Review round 1 (30 Nov: group rows with PASS/FAIL, NFC count, lane check on every shard,
corpus-v1 validation shards checked and scored) and the short-run proof (1 Dec) are done: on a trained checkpoint the
scorer gives the trainer's numbers exactly (Verdict PASS).

## What it measures

metric_v1 (#971), as the Team 9 lead set it for task 2 in G9 on 28 Nov:

- **Bits** = the sum of −log2 p over the scored tokens; no context crosses documents, and long documents use Team 5's
  token windows of `block_size` tokens (`bpb@tokwin`). Document start and end, `--rule`: **production** (the default,
  TSAI 3 Dec): one EOS starts each document and the final EOS is scored with 0 bytes; **lab** (as first written, and
  the trainer's held-out log): BOS starts each document and the EOS is not scored. The reference check uses the lab
  rule. On `heldout_v1` at step 1,221 the production rule reads +0.0263 higher (`results/2026-12-04_rules_step1221/`).
- **Bytes** = the UTF-8 bytes of the text as stored, before the tokenizer's normalizer. In Team 1's B4 shards that is
  `n_raw_bytes`, not `n_bytes`.
- **Pack score** = pooled bits ÷ pooled bytes. **Lane score** = pooled over the lane's packs (main), with the
  unweighted mean of its pack scores beside it.
- Every score is reported with its bits, bytes, scored tokens and the hashes of the files it came from.

The scoring itself is Team 5's own code: `week2/data.py` `DocumentWindows` and `week2/evaluation.py` `evaluate`, the
path that gave dry run 2's `val/bpb` 2.0561. `val_bpb.py` only feeds it text or shard tokens and adds the totals.

## Files

| File | What it does |
|---|---|
| `val_bpb.py` | The scorer. `--packs` scores the held-out parquet parts of the sample packs and counts the documents that are not NFC; `--shards` scores B4 / corpus-v1 shards of one `--split` (default `validation`), their own tokens over `n_raw_bytes`, and checks that every shard has a lane and that it is the pack table's; `--jsonl` + `--sources` scores `heldout_v1` per slice and, with `--reference-metrics`, compares the total, the three-group mean, the three groups and every slice with a run's `metrics.jsonl`, with PASS/FAIL. Writes `val_bpb.json` and `val_bpb.md` |
| `compare_runs.py` | Compares two runs pack by pack and lane by lane: docs, bytes, tokens, bits per byte and the differences |
| `verify_heldout.py` | Checks the 38 held-out parts against the sample-v0 manifest: file size, sha256, rows, UTF-8 bytes of `text` |
| `check_test_pack.py` | Checks shard files: manifest and file hashes, `.bin` header, index, `docs.parquet` columns, EOS, and (with the tokenizer) that decoded tokens give `n_bytes` |
| `get_corpus_v1.py` | Downloads one split of corpus-v1 from TSAI's link table (default: the 33 validation shards) and checks every file against the sha256 in its manifest. Resumes; exit code 0 only when all match |
| `nfc_effect.py` | For the documents that are not NFC: the stored bytes, the bytes after NFC, the difference per pack and lane, and which characters NFC changes |
| `tests/test_val_bpb.py` | 23 tests, no download or GPU needed: text and shard paths give identical bits (under both rules), shard mode divides by `n_raw_bytes`, a wrong `n_bytes` is refused, lane arithmetic, input discovery, the NFC count, the lane check on every shard (a wrong or missing lane stops the run), the split filter, the reference PASS/FAIL limits, outputs that hold no local folder names, and the two rules (production: EOS start, one EOS target per document with 0 bytes, also when it opens its own window; lab: BOS start, no EOS; the reference check refuses the production rule), and the stage values (`--reference-step` and `--max-batch-tokens` are required; a batch of one window and a batch of 4096 give the same bits at `block_size` 16, 24 and 32; a batch below the window stops) |
| `tests/test_val_bpb_vocab1m.py` | 13 tests at TSAI's final dictionary size (indic3, 1,287,967 ids) with a synthetic dictionary in its layout (1M learned units, TSAI's 12 forced rows, 156,883 extra Indic rows), CPU only (about 30 s, 3 GiB); `VAL_BPB_TEST_VOCAB`, `VAL_BPB_TEST_EXTRA` and `VAL_BPB_TEST_INDIC` give #1503's and #1445's layouts: Team 5's own loader checks every row, dictionary, forced and Indic ids are scored over `n_raw_bytes`, both rules, the batch size does not change the bits, and the stops below. `python tests/test_val_bpb_vocab1m.py <folder>` writes the inputs for a run by hand |
| `tests/test_val_bpb_plain_folder.py` | 10 tests of the final dictionary's file format (a plain byte table folder, #1510, read by Team 5's Artifacts, #1528), CPU, about 15 s: p1536 written as a folder gives the npz's rows, content hash and the same numbers (shard and text mode); a small dictionary in #1510's form (four forced rows repeat an earlier row, as in indic3) scores its repeated forced ids; the header names the table and `duplicate_rows.tsv` by sha256; a folder without `--duplicate-rows` or `--pos-dim`, an npz with either, a `--pos-dim` that is not the model's `ke_max_pos`, and a `duplicate_rows.tsv` that misses a row stop the run |
| `tests/plain_table_fixture.py` | Writes that small dictionary by the rule of #1510's export scripts (in a test's temporary folder; nothing committed), and a stand-in for the production encoder |
| `results/`, `logs/` | The runs below |

## How to run

Inputs: a lab checkout (Team 5's harness, the byte table, the pack table), the frozen p1536 `tokenizer.json`
(`e6b93a93…`, download line in `teams/03-tokenizer/release/README.md`), and the run's `manifest.json`
(dry run 2: `teams/05-architecture/results/dryrun2-1234/` in [#869](https://github.com/theschoolofai/era-v5-lab/pull/869)).
From the repo root:

```bash
S=teams/09-evaluation/val_bpb
# --rule production is the default (TSAI, 3 Dec). Every result in results/ before 2026-12-04 (and #1296's T2) used
# the lab rule: add --rule lab to reproduce one. The reference check (--reference-metrics) always uses the lab rule.
# held-out parts of the 38 sample packs: check, score, and measure the NFC effect
python $S/verify_heldout.py heldout_v0 --manifest teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json
python $S/val_bpb.py --packs heldout_v0 --model-config manifest.json --tokenizer tokenizer.json \
  --checkpoint <checkpoint.pt> --weights-sha256 <final_model_sha256> --device cuda --max-batch-tokens <tokens> --out out_packs
python $S/nfc_effect.py --packs heldout_v0 --out out_nfc

# corpus-v1 validation shards: download and check against the manifests, check the shard files, score.
# These shards (30 Nov) carry no .bin header stamp, and --eval-profile and --legacy-eval-profile refuse an unstamped
# shard (#1795). They score only with --allow-flat-shards, which the result records as selection flat, profile fixture.
python $S/get_corpus_v1.py --tsv corpus_v1_links.tsv --out corpus_v1_validation
python $S/check_test_pack.py corpus_v1_validation --tokenizer tokenizer.json
python $S/val_bpb.py --shards corpus_v1_validation --allow-flat-shards --model-config manifest.json --tokenizer tokenizer.json \
  --checkpoint <checkpoint.pt> --weights-sha256 <final_model_sha256> --device cuda --max-batch-tokens <tokens> --out out_shards

# a run's shards (stamped by Team 1's shard_writer.py): pin an eval profile for the checkpoint once, then score with it.
# The profile's vocabulary (byte table rows) and EOS must equal the loaded artifacts' (p1536: 131072, 130822). A synced store
# (with done/) needs no --manifest-list. A historical checkpoint without a profile: --legacy-eval-profile instead.
python $S/shard_contract.py make-profile --checkpoint <checkpoint.pt> --run-id <run id> --tokenizer-sha <tokenizer.json sha256> \
  --valid-vocab 131072 --eos-id 130822 --out eval_profile.json
python $S/val_bpb.py --shards <run shards> --manifest-list <manifest_list.json> --eval-profile eval_profile.json --model-config manifest.json \
  --tokenizer tokenizer.json --checkpoint <checkpoint.pt> --weights-sha256 <final_model_sha256> --device cuda --max-batch-tokens <tokens> --out out_run_shards

# reference check: heldout_v1 against a run's metrics.jsonl, with PASS/FAIL (ALL ±0.001, groups ±0.002, counts equal)
python $S/val_bpb.py --jsonl teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
  --sources teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl \
  --reference-metrics metrics.jsonl --reference-step <step> \
  --model-config manifest.json --tokenizer tokenizer.json --checkpoint <checkpoint.pt> \
  --weights-sha256 <final_model_sha256> --device <the trainer's device> --max-batch-tokens <tokens> --out out_reference
```

Stage values (TSAI's rule, 6 Dec): no window, batch or step is fixed in the code. The window is the model config's
`block_size`. `--reference-step` has no default, and `--reference-metrics` needs it. `--max-batch-tokens` (tokens per
scoring batch) is required too, and is used as given: it must hold one full window, or Team 5's `evaluate()` stops
("Evaluation window exceeds token budget"). Any value that holds a window gives the same bits. The run prints both
values, and the header records them (`segmentation`, `max_batch_tokens`, and the command).

Add `--repo <lab checkout>` when the scripts run from outside the repo. `--random-init` (instead of `--checkpoint`)
and `--max-docs-per-pack N` are for plumbing tests only; their bits per byte mean nothing and the outputs say so.
On CUDA the scorer runs under bf16 autocast, as `train_week2.py` does; on CPU in float32. The link table holds signed
download links, so it stays outside the repo. The outputs record a path inside the lab checkout repo-relative and any
other path by its file or folder name only, next to its sha256, so committed results hold no local folder names (the
result files from before this rule were cleaned the same way on 1 Dec; their numbers are unchanged).

## Production vocabulary (Lab 6, final dictionary indic3, 1,287,967 ids)

TSAI froze the final dictionary on 6 Dec (G3, 13:42): indic3, V = 1,287,967 (the head pads it to 1,288,064), EOS 130,822.
Ids 0-131,071 are p1536, 131,072-1,131,071 the 1,000,000 learned units, 1,131,072-1,131,083 the 12 forced rows (`<EMAIL>`,
`<PHONE>`, `<ADDRESS>`, `<NAME>`, `<ID>`, `<SECRET>`, then the same six with one leading space), 1,131,084-1,287,966 the
156,883 extra Indic rows. The dictionary files are not public yet, so this was checked with a synthetic dictionary in that
layout (`tests/test_val_bpb_vocab1m.py`, `logs/vocab_indic3_cpu.log`; #1503's runs at 1,131,084 ids are in
`logs/vocab1m_cpu.log`):

- The bits per byte do not depend on decoding ids. The denominator is `n_raw_bytes` (shards) or the stored text (text
  modes). The byte table's lengths are only a cross-check against `n_bytes`, and Team 5's loader compares every table
  row with the `tokenizer.json`. A wrong dictionary row stops the run; it is never scored.
- On the same shards and model, `val_bpb.py --shards` equals the review repo's `metric_v1.py` (the in-run eval's metric)
  with dictionary and forced ids scored: largest difference 2.2e-16.
- A forced row's bytes are its text (`" <EMAIL>"` is 8 bytes). Team 5's row check accepts a leading-space row when the
  `tokenizer.json` stores it as an added token or as a ByteLevel piece (`Ġ<EMAIL>`). It stops the run when the row is a
  vocab piece with a literal space ("non-ByteLevel character").
- Score the production vocabulary with `--shards` on production-encoded shards. Text modes (`--packs`, `--jsonl`)
  encode with the `tokenizer.json`, not the production encoder; at any vocabulary above p1536's `131,072` ids, both text
  modes refuse `tokenizer.json` ids outright and point to `--shards` (the same rule as `verify_bpb_scorer.py`, #1563),
  even when a whole pre-token (`ignore_merges`) produces a learned piece above p1536.
- For the Gate A check on a vocabulary above p1536, `harness_lab/verify_bpb_scorer.py` accepts `--shards <folder>`
  (Team 1's shard format, same as `val_bpb.py --shards`) or `--ids <jsonl>` (`{"id": ..., "ids": [...]}` per line) to
  score production-encoded ids against the trainer's `heldout_v1` metrics. Its `--shards` takes the same profile flags
  as `val_bpb.py` (#1795): `--eval-profile` made by `shard_contract.py make-profile` for the run's `checkpoint.pt`, or
  `--legacy-eval-profile` for a historical checkpoint, or `--allow-flat-shards` for a test pack.
- A KAS model of another size needs its own unigram counts: `model.kas_prior` (path, sha256, tokenizer_sha256) in the
  model config. Without it the scorer stops and says so (Team 5's default is p1536's 131,072-id file).
- Memory: Team 5 scores the exact head 512 tokens at a time. At 1,287,967 ids that peaks at 9.9 GiB on CPU in float32
  (2.7 GiB with `--max-batch-tokens 64`; at 1,131,084 ids it was 9.2 and 2.2). The bits do not change with the batch size
  (to 3e-9 relative, float summation order).
- The tokenizer.json form of the forced rows matters in indic3's layout. The HF tokenizer numbers an added token that is
  not in its vocab from the vocab's size, not from its id, so a forced row that is only an added token gets the id of a
  later row (an Indic row). And Team 5's loader and Team 4's table builder read an added token's text literally, before
  any vocab piece with the same id: an added token `Ġ<EMAIL>` is 10 bytes, not the 8-byte `" <EMAIL>"`. The synthetic
  file stores every forced row as a vocab piece at its id (`Ġ<EMAIL>` for the leading-space rows), the six without a space
  also as added tokens. If the real file stores the leading-space rows as added tokens `Ġ<EMAIL>`, the run stops (Team 5's
  row check, or `val_bpb.py`'s `n_bytes` check if the table was built the same way); check it when it is published
  (`logs/vocab_indic3_cpu.log` section 3).
- The outputs record `vocab_size` and the number of scored ids above p1536 (`ids_above_p1536`), per pack and in total.
- The independent scorer agrees at this size. `harness_lab/verify_bpb_scorer.py` (`independent_bpb(encode=...)`) and
  `val_bpb.py --shards --rule lab` score the same checkpoint and the same production-encoded ids: tokens, bytes and ids
  above p1536 equal, bits within 1.3e-09 relative (`harness_lab/tests/test_bpb_scorer_vocab1m.py`, 4 tests, CPU, 4.0 GiB,
  log `harness_lab/logs/bpb_scorer_vocab1m_cpu.log`). Before this the independent scorer scored `tokenizer.json` ids
  against a 1,131,084-id model without stopping; it now stops by the same rule as the text modes above, and names an id
  outside the vocabulary. It still computes a full window of logits at once: at 2,048 tokens and 1,131,084 ids that is
  8.6 GiB of float32 logits before the log-softmax copy (arithmetic, not measured), so a real production checkpoint
  needs a GPU or a shorter window there.
- Duplicate ids: the final `tokenizer.json` holds 1,202,479 distinct strings for 1,287,967 ids, because 85,488 ids repeat
  the bytes of a lower id and have no entry (`docs/duplicate_rows.tsv` of #1510, counted there; the 37 MB file itself is
  not in the repo, so its entry count is the difference, not a count of the file). Four of them are forced rows: the
  string `<EMAIL>` is the learned vocab piece 915,243, not an added token, and the forced row 1,131,072 that the production
  encoder writes has no entry. So the file cannot give a text's production ids, and `verify_bpb_scorer.py` no longer scores
  its ids at a vocabulary above p1536 at all (`independent_bpb(encode=...)` is required). #1514's rule, any id above
  p1536 that is not an added token, was not enough in this form: p1536's file sets `ignore_merges`, so a learned piece
  that is a whole pre-token (` monsoon` in the test) does come out, next to placeholders split into p1536 pieces
  (`harness_lab/tests/test_scorers_plain_folder.py`, 4 tests on a small made-up dictionary in #1510's form).

### The final dictionary's files: a plain byte table folder (#1510, read through #1528)

indic3 has 85,488 ids whose bytes repeat an earlier id's, so its `tokenizer.json` holds 1,202,479 strings and cannot give
every id its bytes (TSAI, G3 6 Dec). The table comes as a folder instead (`byte_table_lengths.u8`, `byte_table_bytes.bin`,
`byte_table_offsets.u32`, with `byte_table.sha256`), and the repeated ids are listed in `docs/duplicate_rows.tsv`. Team 5's
Artifacts reads that folder since #1528. Every Team 9 scorer passes it on:

```bash
# the run's eval profile, pinned once (native: indic3 has 1287967 rows, EOS 130822)
python $S/shard_contract.py make-profile --checkpoint <checkpoint.pt> --run-id <run id> --tokenizer-sha <dictionary tokenizer.json sha256> \
  --valid-vocab 1287967 --eos-id 130822 --dictionary-sha <dictionary sha256> --encoder-sha <encoder sha256> \
  --shard-tokenizer-sha <sha256 of the dictionary's tokenizer_p1536.json> --out eval_profile.json
python $S/val_bpb.py --shards <production-encoded shards> --manifest-list <manifest_list.json> --eval-profile eval_profile.json \
  --model-config manifest.json --tokenizer <dictionary tokenizer.json> --tokenizer-sha256 <its sha256> \
  --dictionary-sha256 <dictionary sha256> --encoder-sha256 <encoder sha256> \
  --byte-table <dictionary>/byte_table --duplicate-rows <dictionary>/docs/duplicate_rows.tsv --pos-dim <ke_max_pos> \
  --checkpoint <checkpoint.pt> --weights-sha256 <final_model_sha256> --device cuda --max-batch-tokens <tokens> --out out_dictionary
```

Checked on the real files (10 Dec, `logs/vocab_indic3_real_cpu.log`, `tests/test_val_bpb_indic3_real.py`): TSAI's indic3
package and plain byte table, the dictionary's `tokenizer.json` and `duplicate_rows.tsv` as #1510's
`package/export_tokenizer_json.py` writes them (sha256 `6d1970ef…` and `adf36a81…`, #1510's pins), and validation shards
written by Team 1's `shard_writer.py` with encoder v2 from held-out text. Team 5's loader takes the real files, and
`val_bpb.py` scores every block of the dictionary with the stored bytes. #1512's open question is closed: no forced row is
an added token. Eight are vocab pieces at their own ids (four with the leading space, such as `Ġ<PHONE>`); `<EMAIL>`,
`<NAME>` and their leading-space forms repeat learned rows, so they are duplicate rows. One fix was needed: Team 1's
writer records the dictionary's own `tokenizer_p1536.json` as the shards' `tokenizer_sha256` (`e6b93a93…`), not the
`tokenizer.json` the scorers load, so both readers refused every real shard. `--shard-tokenizer-sha256` (also in
`harness_lab/verify_bpb_scorer.py`) names it. It is accepted only for dictionary shards and has no default; without it a
refusal names the flag. An eval profile pins it too (`shard_contract.py make-profile ... --shard-tokenizer-sha <sha256>`,
field `shard_tokenizer_sha256`; optional, so older profiles stay valid). With `--eval-profile` the profile's value is used:
leave `--shard-tokenizer-sha256` out or give the same sha256; another one is refused. The command above leaves it out.
`--dictionary-sha256` and `--encoder-sha256` stay: a native profile refuses a run whose pins are missing or differ from it.

- The folder gives every id its bytes (the bits per byte). It does not give the ids. Only `--shards`
  (production-encoded ids) takes the ids without tokenizer.json. Text mode (`--jsonl`, `--packs`) encodes with
  tokenizer.json, and so do `minibench_lab.py`, `lm_eval_lab.py`, `rollout_scorer.py` and `verify_bpb_scorer.py` (unless
  a caller passes its own `encode`). Every mode still loads tokenizer.json and checks its sha256 (Team 5's Artifacts).
- `--duplicate-rows` and `--pos-dim` have no default (TSAI's rule of 6 Dec). A folder needs both; an `.npz` takes neither
  (Team 5's Artifacts stops the run and says which). `--pos-dim` must equal the model config's `ke_max_pos`.
- The same flags in `harness_lab/`: `minibench_lab.py` (and `minibench_gguf.py`), `lm_eval_lab.py` (through
  `run_lab_ckpt.py` and `eval_watcher.py`), `rollout_scorer.py` (passes them to `minibench_lab.py`), `verify_bpb_scorer.py`;
  `results/step0_dryrun2/step0_model_hash.py`; and `in_run_eval/lab_factory.py` from the environment (`BYTE_TABLE`,
  `DUPLICATE_ROWS`, `POS_DIM`, `TOKENIZER_SHA256`).
- The header names a folder by Team 5's `table_file_sha256`: the sha256 of its `byte_table.sha256` text (it lists the row
  count and the three files' sha256). It adds `byte_table_format: plain`, `duplicate_rows`, `duplicate_rows_sha256` and
  `pos_dim`. An `.npz` run writes the same header as before.
- No number changes. p1536 written as a folder scores bit for bit what the npz scores: in the tests above, and by hand on
  CPU at dry run 2's model size (30 held-out documents, 2 per slice: 1.791418502444404 bpb from the npz on main, the npz
  on this branch, and the folder; mini-benchmark smoke profile: the same result file but for the two names of the folder).
  Log: `logs/scorers_plain_folder_cpu.log`.

## Checks done (29 Nov to 1 Dec)

Random weights check everything except the bits: the counts depend only on the text, the tokenizer and the windows.
The short-run row (last) uses trained weights, so it checks the bits too.

| Check | Compared with | Result | Evidence |
|---|---|---|---|
| The 38 held-out parts of sample v0 are the right files | sample-v0 manifest (`7fd647c8…`) | All 38 match on size, sha256, rows and text bytes: 14,459 docs, 58,423,619 bytes | `logs/verify_heldout.log` |
| All 38 packs scored, every doc and byte counted | sample-v0 manifest | Docs and bytes match on every pack: 14,459 docs, 58,423,619 bytes, 12,504,547 scored tokens | `results/2026-11-30_packs_random_gpu/`, `logs/packs_random_gpu_2026-11-30.log` |
| The rerun after merging main of 30 Nov (Team 5's model code changed) gives the same result | the 29 Nov run | Identical on all 38 packs and 6 lanes: docs, bytes, tokens and bits per byte to 4 decimals. The 29 Nov folder was removed as a duplicate | `compare_runs.py` on the two runs |
| `heldout_v1` is tokenized and windowed as in dry run 2 | dry run 2 `metrics.jsonl`, step 1,221 (#869, `2b764501…`) | Scored tokens and bytes match on all 15 slices and in total: 549,042 tokens, 3,775,551 bytes | `results/2026-11-29_heldout_v1_counts/` |
| corpus-v1 validation download | the sha256 in each shard manifest (TSAI's link table, G1, 30 Nov) | 33 of 33 shards, 165 shard files plus `cleaning_pipeline.json` and `shards_summary.json`, all match (151.5 MB) | `logs/get_corpus_v1_validation.log` |
| corpus-v1 validation shard files | their manifests and the p1536 tokenizer | All checks pass on all 33 shards: 40,958 docs, 37,438,072 tokens (TSAI's total), decoded tokens = `n_bytes` on every doc | `logs/check_corpus_v1_validation.log` |
| corpus-v1 validation scored, every doc and byte counted | `check_test_pack.py` on the same shards | Docs, bytes and scored tokens match the checker on every shard: 40,958 docs, 177,345,810 bytes (`n_raw_bytes`), 37,397,114 scored tokens (`n_tokens` − 1) | `results/2026-11-30_corpus_v1_validation_random_gpu/`, `logs/corpus_v1_validation_random_gpu_2026-11-30.log` |
| Lane of every shard | the pack table | All 33 shards carry their pack's lane (also printed per shard in the checker log); a missing or wrong lane on any shard stops the run and names it | the run above, `tests/test_val_bpb.py` |
| Shard mode uses `n_raw_bytes` | `check_test_pack.py` on B4 test pack 2 | bn 633,270 bytes and 73,957 tokens, hi 61,020 bytes and 7,038 tokens (`n_raw_bytes`, `n_tokens` − 1) | `results/2026-11-29_shards_testpack2_random_gpu/` |
| Text path and shard path agree; reference PASS/FAIL works both ways | the same tokens both ways; a shifted reference row | Identical bits per pack; a 0.0015 shift fails ALL (±0.001) and passes a group (±0.002) | `tests/test_val_bpb.py`, `logs/pytest.log` (11 passed) |
| The scorer gives the trainer's numbers on a trained checkpoint (short run, CPU, float32) | Team 5's trainer, its own step-40 held-out eval | Equal to 6 decimals on the total, the three-group mean, the three groups and all 15 slices; tokens and bytes equal. Verdict PASS | `results/2026-11-30_shortrun_reference/`, `logs/shortrun_reference.log` |

## Documents not in NFC (checked, not assumed)

metric_v1 divides by the bytes as stored, which the lab's NFC-only cleaning rule should make NFC already. In the 38
held-out parts, 203 of 14,459 docs (1.4%) are not NFC. `nfc_effect.py` measures what that does to the denominator:

| Lane | Docs | Not NFC | Stored bytes | Bytes after NFC | Change |
|---|---:|---:|---:|---:|---:|
| code | 4,896 | 1 | 21,795,178 | 21,795,178 | +0.0000% |
| code-adjacent | 1,404 | 1 | 4,301,684 | 4,301,674 | −0.0002% |
| english | 4,269 | 0 | 13,966,348 | 13,966,348 | +0.0000% |
| indic | 3,346 | 198 | 14,885,155 | 14,885,476 | +0.0022% |
| math | 481 | 2 | 2,623,284 | 2,623,282 | −0.0001% |
| science | 63 | 1 | 851,970 | 851,967 | −0.0004% |
| **ALL** | 14,459 | 203 | 58,423,619 | 58,423,925 | **+0.0005%** |

The largest pack effect is `ind-hi-indiccorp`, +0.12% (143 of 1,094 docs), then `ind-mr-sangraha-v`, −0.08% (53 of
127 docs); every other pack is under 0.01%. At `ind-hi-indiccorp`'s bits per byte that is about 0.0015, below the
±0.002 group limit, so whether the text is stored as NFC or not changes no decision. Two Devanagari patterns cause it,
in opposite directions: `ind-hi-indiccorp` stores the nukta letters ढ़ ड़ ज़ फ़ (U+095B–U+095E) as single characters,
which NFC splits into letter + nukta (3 → 6 bytes); `ind-mr-sangraha-v` stores ऱ as र + nukta, which NFC joins
(6 → 3 bytes: 582 bytes = 194 joins). Details: `results/2026-11-30_nfc_effect/`, `logs/nfc_effect_2026-11-30.log`.

Shards hold tokens, not text, so `--shards` cannot run this check. Their `docs.parquet` does give both byte counts:
in corpus-v1 validation, `n_bytes` (after the tokenizer's normalizer) is +0.12% over `n_raw_bytes` in
`ind-hi-indiccorp` (598 of 4,341 docs), close to the NFC effect above. Open observation: corpus-v1's
`ind-mr-sangraha-v` shard shows no difference in any of its 508 docs, while 53 of 127 sample-v0 docs of that pack are
not NFC.

## Short-run proof: the scorer against the trainer (1 Dec)

Point 2 of the Team 9 lead's review: one checkpoint scored two ways on `heldout_v1`, by Team 5's trainer in its own
held-out eval and by `val_bpb.py` from the saved checkpoint, on the trainer's device and precision.

- **Training:** `train_week2.py` on main `7e24a34e` with the short-run config (`g9_shortrun.yaml`, `ee47b7e7…`:
  `kas_v2_smoke` with a 120-minute limit) and its training text (`synthetic_train.jsonl`, 64 lines, `f216bad1…`), both
  shared by the Team 9 lead and not committed. `--device cpu --seed 1234 --smoke --smoke-steps 40
  --smoke-seq-len 2048`, run id `g9-shortrun-scorer-proof-03`, 19.1 min on a Windows 11 PC (torch 2.13.0, Python
  3.14.4). The trainer's `manifest.json`, `metrics.jsonl` and `summary.json` are in
  `results/2026-11-30_shortrun_reference/trainer/`; the 75.6 MB `checkpoint.pt` is not committed.
- **Scoring:** `val_bpb.py --jsonl heldout_v1.jsonl --sources … --reference-metrics trainer/metrics.jsonl
  --reference-step 40 --checkpoint checkpoint.pt --weights-sha256 56a600f6… --device cpu` (float32), 8.2 min. After
  loading, the scorer recomputed the weights hash (`56a600f67f1fb2f9…`, the trainer's `final_model_sha256`) before
  scoring.

| Row | Trainer, step 40 | `val_bpb.py` | Difference | Limit | Result |
|---|---:|---:|---:|---:|---|
| ALL (pooled) | 4.241562 | 4.241562 | 0.000000 | ±0.001 | PASS |
| three-group mean | 5.179626 | 5.179626 | 0.000000 | ±0.002 | PASS |
| english | 4.828014 | 4.828014 | 0.000000 | ±0.002 | PASS |
| code | 7.039942 | 7.039942 | 0.000000 | ±0.002 | PASS |
| indic mean | 3.670922 | 3.670922 | 0.000000 | ±0.002 | PASS |

Scored tokens and bytes are equal in total (549,042 and 3,775,551) and on all 15 slices, and the largest slice
difference is 0.000000. **Verdict: PASS.** All 1,059 `heldout_v1` documents are NFC.

**Not the same weights as the lead's run of 30 Nov.** That run (torch 2.14.1, Python 3.12, main `f8e71dd5`) gave
weights `0fc9f949…` and a trainer step-40 bits per byte of 4.254999. This rerun, with the same config, training text,
seed and steps, gives `56a600f6…` and 4.241562. With the same inputs, the difference comes from the software and the
machine: the torch version and its CPU kernels, and possibly trainer changes on main between `f8e71dd5` and `7e24a34e`; 40 optimizer steps
carry small floating-point differences into different weights. The proof does not depend on it: each run's scorer
result is compared with the same run's trainer, and both runs pass with a difference of 0 (the lead's run: his comment
on this PR).

## Cost per checkpoint

| Hardware | Scored tokens/s | 38 sample packs (12.5M tokens) | corpus-v1 validation (37.4M tokens) | `heldout_v1` (549,042 tokens) |
|---|---:|---:|---:|---:|
| 16 GB GPU, bf16 autocast | 11,765–12,175 | 17.7 min (measured) | 51.2 min (measured) | 45 s (measured) |
| CPU, float32 (Windows PC) | 612 | about 5.7 h (from the rate) | about 17 h (from the rate) | about 15 min (from the rate) |

Model: dry run 2's T2 (8 layers, width 512, 16 experts + 1 shared, top-2, KAS v2 head), `block_size` 2048.
The CPU rate is from the 2-docs-per-pack run (`results/2026-11-29_packs_random_cpu_2docs/`).

## Findings

1. **The byte field matters, in both directions.** `n_bytes` (after the tokenizer's normalizer) and `n_raw_bytes`
   (stored) differ in every Bengali doc: −2.3% on B4 test pack 2 (633,270 → 618,411 bytes), −2.25% and −2.21% on
   corpus-v1's `ind-bn-fw2` and `ind-bn-sangraha-v`. Dividing by `n_bytes` would make Bengali's bits per byte about
   2.4% higher (633,270 / 618,411 = 1.024). In the other direction, `ind-hi-indiccorp` grows by 0.12%. The first B4
   README named `n_bytes` as the denominator; the repo docs say `n_raw_bytes` since #952. This scorer reads
   `n_raw_bytes` and checks that the tokens add up to `n_bytes`.
2. **Coverage: cleaning drops documents.** `ind-kn-sangraha-v` has 89 docs in the raw held-out part and 87 in B4 test
   pack 1 (its quality report: 87 after cleaning).
3. **Random weights are not uniform.** With random weights the KAS v2 head gives 11.4 to 16.8 bits per token on the
   full GPU run (`ind-hi-sangraha-s` 11.36, `code-java` 16.77), not log2(131,072) = 17. A plumbing test should expect
   that range, not 17. (The 2-docs-per-pack CPU run gave 11.5 to 16.5.)
4. **Corpus-v1 validation has 33 of the 38 sample-v0 packs.** `en-dclm`, `en-nemotroncc`, `en-nemotroncc-synth`,
   `ind-hi-hplt` and `math-finemath` have no validation shard, so corpus-v1's English lane is `en-fineweb-edu` alone
   and its math lane is `math-megamath` alone. Lane scores from the two sets are not directly comparable.
5. **NFC:** see the section above. 1.4% of the held-out docs are not NFC; the effect on the denominator is +0.0005%
   overall and at most 0.12% for one pack.

## Still needed

Nothing for this PR. Next, outside it: the lab's real checkpoints (the step 1,221 weights are no longer awaited). The
scorer is ready for them: one command per checkpoint, about 51 min on the corpus-v1 validation set on one 16 GB GPU.

For the production vocabulary: the real indic3 dictionary, its plain byte table folder, `duplicate_rows.tsv` and its
unigram counts (after TSAI's licence check), to repeat the 1,287,967-id tests with them (the scorers read the folder since
#1528, see "The final dictionary's files" above). A checkpoint of the production model also needs a loader for its model class: `val_bpb.py` builds Team
5's lab model.
