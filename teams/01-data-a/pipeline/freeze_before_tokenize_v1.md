# Freeze before tokenizing (D3, Lab 5)

TSAI's design task 3 for Team 1 (28 Nov): *Do not tokenize before the unit list is frozen. Say what has to be fixed
before the full tokenizing run (dictionary, pack table rows, mix, licence rows, tokenizer hash) and how you prove each
on a sample so that nothing is redone.*

**Mix weights are outside this freeze.** Shards do not depend on the lane weights or repeats: the loader applies them
at read time from the manifests, and the loader config that holds them gets its own pinned sha256 before training
starts (TSAI, #1029). What this freeze fixes is what the shards themselves record.

**Answer in one line:** five inputs are fixed before the shard stage, one command (`pipeline/freeze_check.py`) checks
that every team pins the same value for each and names the frozen set with one hash (`freeze_sha256`), and the same
command, pointed at the manifests of a sample shard run, proves those values reach every shard. The gate takes the tokenizer and
the pack table from the job's own `run.json`, so it cannot pass on other files than the ones the job uses.

## What is fixed, where it is pinned, and what a change costs

| Item | Frozen value (corpus-v1 job, 29 Nov) | Pinned in (all must agree) | A change after tokenizing means |
|---|---|---|---|
| **1. Tokenizer hash** | p1536, `tokenizer.json` sha256 `e6b93a93…a64b` | `shards/shard_writer.py` and `pipeline/prepare_run.py` (`TOKENIZER_SHA256`); G3 `release/SHA256SUMS` and `special_slots.json`; KE2 `src/ke2/config.py` (`FROZEN_TOKENIZER_SHA256`) and each of KE2's four byte tables | every shard redone (every id), and KE2's tables rebuilt |
| **2. Dictionary** (the unit list) | 131,072 ids (0..131,071, no gap), 130,460 merges, 356 added tokens, eos `<\|endoftext\|>` 130,822; `unit_list_sha256` `57fa7e9b…` | shard writer (`VOCAB`, `EOS_ID`); G3 `special_slots.json` (ids and strings, `vocab_size`, `special_count`, `roles.eos`), `generation_config.json`; KE2 byte-table manifest (`vocab_size`, `special_ids`, a row per id) | every shard redone; KE2's per-id byte rows rebuilt |
| **3. Pack table rows** | per pack: language, script, domain, lane (one of the six lanes) | the job's pack table (`prepare_run.py` builds it from `approved_inputs.json`) | that pack's manifests rewritten (a manifest never changes after it is written, so in practice that pack's shards redone) |
| **4. Licence rows** | per pack: `license`, `license_source`, `licence_usable` true; one licence source, `licence_table.md@ecb9a27d… (Stage 0)` | `approved_inputs.json`, the job's pack table and `shards/pack_table.json` (the same licence-table commit; TSAI, 30 Nov) | that pack's manifests rewritten (as row 3) |
| **5. Mix** | what a mix *reads*: each pack's lane (row 3), the split map (train → train, heldout → validation), the validation slice (fraction 1.0, seed 20261101), a real tokenizer and a named `dataset_version` in the job's shard stage | `shard_writer.SHARD_SPLIT`; `approved_inputs.json` `split_policy`; the job's `run.json` | only if a lane, the split map or the slice changes. **Lane weights and repeats are not frozen:** they are applied at read time from the manifests (`pack_id`, `capability_lane`, `split`, `token_count`), so a new mix needs no new shards |

"Dictionary" is read here as the tokenizer's unit list. KE2's per-id byte tables are built from that list, so the same
check covers both: their tokenizer hash (row 1) and their size and special ids (row 2) must match the file.

## The check (`pipeline/freeze_check.py`)

```
python -I teams/01-data-a/pipeline/freeze_check.py --run-config <job>/run.json --out out/freeze/freeze_report.json
python -I teams/01-data-a/pipeline/freeze_check.py --run-config <job>/run.json --manifests <run>/shards --out out/freeze/manifests.json
```

- **The job's own inputs.** `--run-config` is required. The tokenizer and the pack table are the files its shard stage
  names (`prepare_run.py` writes both paths into `run.json`); `--tokenizer` and `--pack-table`, if given, must be the
  same files (same sha256). A run config that names no pack table fails item 3; one whose tokenizer is missing stops
  the check.
- **The production split policy.** The shard stage must say `split: all` (train and validation from one job) and write
  out `validation_fraction` and `validation_seed`, equal to `approved_inputs.json`'s `split_policy` (1.0 and 20261101);
  nothing is defaulted.

- Reads no document and needs only the standard library and `tokenizers` (no torch), so it runs in a second on any
  machine before the job starts. It reads the pins from the files themselves (constants from the source, without
  importing the shard writer).
- Exit 0 only when every check passes; the report lists every check either way, with the value found when one fails.
- `freeze_sha256` is the sha256 of the frozen values (canonical JSON, no paths or times). Two runs over the same inputs
  give the same value; any change to a frozen input changes it. A job request can name it, and the job checks it again
  on the host.
- `--manifests <shard folder>` adds the proof step. The folder's `shards_summary.json` is the inventory: its settings
  must be the frozen run's (dataset_version, tokenizer sha256, split, fraction, seed); every part must have finished
  (written, empty or all_left_out: a failed, skipped or truncated part fails); every pack of the frozen pack table must
  have a written or empty part; and the manifests must be exactly the shards it lists as written. A listed shard without its manifest, a manifest it does not list, and a manifest file
  that does not parse, is not `shard-v1` or names another `shard_id` all fail. Each manifest must then carry the frozen
  tokenizer hash, eos id, the pack's language, script, domain and lane, its licence and licence source, a split of
  train or validation, and **the run's `dataset_version`**.

## Proof on a sample, so nothing is redone

Evidence files are in `jobs/logs/2026-11-29-d3-freeze/` (its README says which run made which file).

| Step | Evidence | Result |
|---|---|---|
| The gate on the corpus-v1-shaped job config (`job/run.json`, which names the job's pack table `job/pack_metadata.json`) | `job_freeze_report.json` (full report); every other run below in `runs_summary.json` | **PASS**, every item, on main `f7a893b1`. Three runs give byte-identical reports with `freeze_sha256` `2f1831ba…`; with the inputs also given as flags, the same |
| G3's own check of the tokenizer file (`release/verify_release.py`) | `g3_verify_release_linux.log` | **PASS**: sha256 and 20 pinned files, BPE structure, roles, round trip in 11 Indic languages, English and code (its 5th check, `transformers`' AutoTokenizer, skipped: not installed where it ran; `proof.sh` runs it again in the `.venv`) |
| The gate catches what it should (50 tests, `pipeline/tests/test_freeze_check.py`) | made-up repository with a tiny tokenizer | each of 10 single changes to a pin fails its item; the run config off the production policy (split, fraction or seed other or missing; any_tokenizer; dataset_version "test") fails; a `--tokenizer` or `--pack-table` that is not the run's, or a run config without a pack table, fails; a manifest with another `dataset_version` fails; a shard folder with a missing, unexpected or malformed manifest, without its summary, whose summary has other settings, a part that did not finish (failed, skipped, truncated) or a pack without a written or empty part, fails; `freeze_sha256` changes with a frozen value. Twelve deliberate breaks of the check itself each made tests fail |
| A config that is not production is refused | the 1% trial config (`jobs/2026-11-28-clean-fix-1pct/run.json`) | **refused**, as it should: its shard stage names a tokenizer that is not in the repository (`inputs/sample_1pct/…`), and it uses `any_tokenizer` with no `dataset_version` |
| A shard written before the freeze is caught | the committed example shard `shards/sample/code-go-train-000000.json` | **FAIL**: no `shards_summary.json` beside it, tokenizer `15468e66…` (C3) against the frozen `e6b93a93…`, and no licence. Under this freeze it would be redone |
| Sharding the same inputs twice gives the same bytes | B4's evidence (`jobs/logs/2026-11-28-b4-validation-shards/`) | 229 of 229 files byte-identical; every manifest with p1536; `verify_shards.py` and G3's round trip pass |
| **The 1% slice through the whole pipeline with the frozen inputs, sharded twice, every manifest checked** | `proof/`: `proof.sh`, `proof.log`, `g3_verify_release_windows.log` (29 Nov, Windows 11, the `.venv`); the hardened gate on both shard folders: `proof/freeze_manifests.json` (full report) and `runs_summary.json` | **PASS, every step.** The gate before tokenizing: `freeze_sha256` `1b8128ff…` (it differs from the job's only in `dataset_version` "sample"). Pipeline: 14,450 raw docs → 14,106 cleaned → 0 removed by dedup → 14 dropped by F2 → 14,092; 86 shards (48 train, 38 validation); reconcile: 14,057 in shards and 35 left out as `secret`, every doc accounted for. The shard stage again into another folder: **517 of 517 files byte-identical**. `freeze_check --manifests` (the hardened gate, on main `f7a893b1`): **93 of 93 checks** in both folders: the summary's settings are the frozen run's, all 86 parts finished, all 38 packs have a written part, all 86 listed shards have their manifest, none is extra or malformed, and every one carries the frozen values, with the same `freeze_sha256`. `verify_shards.py`: 0 problems. G3's check: sums match in LF form; structure, roles, 13 round trips and `transformers`' AutoTokenizer pass |

So the order for corpus-v1 is: the gate on the job's config passes and its `freeze_sha256` goes into the job request;
the shard stage runs; `freeze_check --manifests` on the written manifests passes with the same `freeze_sha256`. A
failure at the first step costs a second; a failure found only after the full run costs the run.

## Findings

- **The repository's default pack table and `approved_inputs.json` cited different commits of the licence table**
  (found by this gate): `shards/pack_table.json` (#966) gave every pack `licence_table.md@1ee65d5c… (Stage 0)`,
  `approved_inputs.json` and the job's pack table `@ecb9a27d…`; the licence values were the same in all 38 packs.
  **TSAI's ruling (30 Nov):** corpus-v1 keeps `@ecb9a27d`, because that is what its run used and its manifests must not
  change; from corpus-v2 on, `approved_inputs.json` and `pack_table.json` both pin the same commit, the latest
  `licence_table.md` on main when the v2 job request is written; `freeze_check.py` fails if the two pins differ. Done
  in the follow-up PR: item 4 fails when `shards/pack_table.json` cites another licence-table commit than
  `approved_inputs.json`, and `shards/pack_table.json` is back on `@ecb9a27d`.
- **The committed example shard is from before the freeze** (C3, no licence), as above. It is an example of the format,
  not training data, but a reader should not take its manifest as current.

- **Hash pins on text files break on a Windows checkout.** Git there writes text files with CRLF, so a check of a
  file's raw bytes fails although its content is the pinned one: `clean_job.py`'s cleaner pin (`clean.py` hashes to
  `fde64455…` with CRLF, `b9e78f73…` as committed) and G3's `verify_release.py` (its 20 repository files). The proof
  above ran with `clean.py` written in LF (its blob is the committed one) and checks G3's sums in LF form.
  `freeze_check.py` hashes text files in their LF form, so it gives the same values on any checkout. The corpus-v1 job
  runs on Linux, so it is not affected; a Windows rerun is, unless those two checks also compare the LF form.

## Not covered here

- How the loader applies weights at read time (design task 4, mixing): this note relies on the manifests carrying
  `pack_id`, `capability_lane`, `split` and `token_count`, which they do.
- Corpus-v1's own shards: checked on 30 Nov from TSAI's upload (`jobs/logs/2026-11-30-d3-corpus-v1/`): PASS, 110 of 110
  manifest checks over the 33 staged packs (66 of 66 parts written, all 103 manifests on the freeze).
