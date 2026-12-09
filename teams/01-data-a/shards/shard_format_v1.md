# Shard format v1 (draft)

How the cleaned packs become token shards for training. Agreed with G3 (tokenizer, answers below); open with G7
(infrastructure). The manifest template is `shard_manifest_v1.template.json`. `shard_writer.py` writes one shard from one
part of the pipeline's final folder (clean, dedup, then F2: `pipeline/README.md`) and checks it; `provenance.py` checks that
part's chain back to the raw sample first; `run_shards.py` runs the writer on every part of a final folder, with each pack's
language, script, domain and lane, and its licence and licence source, from `pack_table.json` (or a job's own table);
`tests/` tests all of them.

**Sample:** `sample/` holds `code-go-train-000000` (271 docs, 262,032 tokens), written with the C3 tokenizer from the CAP-1
tokenizer sample, with every file below except the `.bin` and `.docs.parquet`, which pr-guard refuses in a PR.
`sample/README.md` gives the inputs, the commands that make them, and the sha256 of every file. The sample predates the
pipeline hand-off below: it was made from `run_clean.py --f2` output (F2 before dedup), so its `cleaning_pipeline.json`
has `"dedup": null` and its `inputs_sha256` uses the older line format. It is regenerated from a pipeline run for the release.

## Files of one shard

| File | What | Format |
|---|---|---|
| `<shard_id>.bin` | the token IDs | a 1,024-byte header (256 little-endian int32: magic `20261025`, version `2`, token count, the tokenizer's sha256 in slots 3–10, then zeros), then the tokens as little-endian uint32. Byte-compatible with G6's shards |
| `<shard_id>.idx.npy` | where each document starts | `np.save` of int64, `doc_count + 1` entries: the start offset of each document, then `token_count` |
| `<shard_id>.docs.parquet` | sample metadata, one row per document in shard order | `doc_id`, `input_part`, `input_row`, `n_tokens` (EOS included), `n_chars` (characters of the stored text), `n_bytes` (UTF-8 bytes of the tokenizer-normalized text, the bytes the doc's tokens decode to), `n_raw_bytes` (UTF-8 bytes of the stored, cleaned text, before the tokenizer's normalizer: **G9's bits-per-byte denominator**), `lang_label`. IDs and counts only, no text. Shards written before the byte columns were added have neither |
| `<shard_id>.json` | the manifest | `shard_manifest_v1.template.json` |

- **The `.bin` layout is Data's format,** byte-compatible with G6's (`teams/06-performance/dataio/loader.py` opens it), so
  the perf loader reads our shards with no change. A header change is agreed with G6; one that readers must parse gets a new
  version. R5's sha256 in the free slots 3–10 kept version 2, as G6 asked (below).
- **The tokenizer's sha256 in the header (R5):** slots 3–10 (bytes 12–43) hold the 32 bytes of the manifest's
  `tokenizer_sha256`, written by `shard_writer.py` after G6's `write_shard()` and before the payload's sha256 is taken
  (`verify_shards.SHA_SLOTS`, `header_sha()`). Slots 11–255 stay zero. The version stays `2`, as G6 asked: their loader
  reads slots 0–2 and the size only, and `write_shard()` is not changed. A shard written before R5 has zeros there;
  `verify_shards.py` and `audit/check_shard.py` name it unless given `--allow-no-header-sha`. `verify_shards.py` names
  zeros even with that flag in a folder whose summary was written with R5 (`header_sha256_slots` in its settings), since
  `run_shards.py` never mixes the two headers in one folder, and there a written part without `tokenizer_sha256` is named
  too.
- **Zeros in slots 3–10: two readers, two rules (TSAI's decision on #1349).** G5's `lab5/packed_rows/piece_check.py`
  (#1346) accepts zeros there as well as the manifest's sha256, so shards written before R5 (corpus-v1, the samples) still
  read in it. Team 1's `verify_shards.py` and `audit/check_shard.py` do not: they name zeros unless given
  `--allow-no-header-sha`, so a shard written now cannot pass them without its sha256. Both rules stay. Both refuse a
  sha256 other than the manifest's, and a non-zero slot 11–255.
- **uint32:** the vocab is 131,072 (max id 131,071), above the uint16 limit of 65,535.
- **Documents, not packed sequences:** each document is its tokens followed by one EOS. A shard is not cut into
  fixed-length samples, so the sequence length is a training setting (8k now, 16k later, same shards). The `.idx.npy`
  gives the document boundaries for document masking.
- **A document is never split across shards.** A shard is filled up to 2^26 tokens (256 MiB); a document longer than that
  gets a shard of its own. The header's int32 count caps a shard at 2^31 − 1 tokens.
- **One pack and one split per shard,** so mixture weights can be set per pack and language by choosing shards.
- **`payload_bytes = 1,024 + 4 × token_count`**, which the loader checks.
- **Bits per byte (G9):** divide by `n_raw_bytes`, the bytes of the text as stored after cleaning. `n_bytes` is the same
  count after the tokenizer's normalizer (NFC, chillu, nukta), i.e. of the decoded tokens; the two differ only where the
  normalizer changes the text (214 of 3,266 held-out docs of the smoke run, evidence in
  `jobs/logs/2026-11-28-b4-validation-shards/`).
- **`docs.parquet` columns are added, not versioned.** `n_bytes` and `n_raw_bytes` came in with no version bump (TSAI,
  28 Nov 2026), and later columns may too. A reader that asserts the exact column set (`column_names == [...]`) breaks on these
  shards: read the columns you need by name, as the readers here do. Checked on the 38 validation shards of the smoke run:
  G9's `teams/09-evaluation/decontam/decode_shard.py` (needs `doc_id` and `n_tokens`) decoded all 38, and every one of the
  3,266 docs decodes to as many UTF-8 bytes as its `n_bytes`; G3's `teams/03-tokenizer/harness/roundtrip_shards.py`
  (reads `doc_id`, `input_part`, `input_row`) passes on 2,498 docs with `--clean` on the run's `final/`. Data A's own
  `verify_shards.py`, `reconcile_shards.py` and `audit/check_shard.py` also read only the columns they name.

## Tokenizing (G3's answers)

- **Tokenizer:** p1536, frozen at Gate 3 in place of C3 (C3 was `15468e66…`, #340), `tokenizer.json` sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`
  (G3 `train/p1536_s0_manifest.json`, Kaggle `sohiyiy/p1536-sample-v0`). The writer refuses any other file. The file is not in the repo: it comes
  from G3's Kaggle dataset and is checked against that sha256.
  It is loaded with `tokenizers.Tokenizer.from_file`, not G6's `BrahmicTokenizer` (that pins the baseline).
- **EOS:** `<|endoftext|>`, id 130,822, after every document: G10's end-of-document marker, the same id in C3, so pretraining
  and G10's `render.py` end documents the same way. Not id 36. The id is an argument (`--eos-id`); its name is not: the writer
  refuses a tokenizer whose token at that id is not named `<|endoftext|>` (`verify_shards.EOS_NAME`), except with `--any-tokenizer`.
- **No BOS and no language tag** for now (the `lang_slot` ids are not named).
- **Normalizer:** inside `tokenizer.json` (NFC, Malayalam chillu, Bengali/Punjabi nukta). No normalizer of our own, and no
  NFKC in cleaning (`clean.py` uses NFC; NFKC only folds the Latin ligatures U+FB00–FB06 in English packs).
- **Encoding:** `encode_batch_fast(texts, add_special_tokens=False)`, 256 documents per batch, one process per pack part.
  It skips character offsets, which the writer does not use (it reads only the IDs); the IDs are the same as `encode_batch`.

A document is left out, counted, and listed by doc_id in the shard's quality report when:

| Reason | Why |
|---|---|
| a special id inside it | `tokenizers` turns a literal special string in the text (`<\|im_start\|>` in code) into its special id, even with `add_special_tokens=False`. Special ids: every added token marked special, and 130,725–131,071. The only special id in a shard is the EOS that ends each document |
| `decode(ids)` is not the normalized text | the tokens must give back the text, as the tokenizer's normalizer changes it |
| it encodes to no tokens | nothing to train on |

## Where a shard's input comes from

A shard is made from one part of the pipeline's final folder, in the order TSAI set: clean, dedup, then F2.

```
<run>/pipeline_manifest.json                       run_pipeline.py's record of the run
<run>/cleaning_pipeline.json                       the processing behind the run's shards (the pipeline's shard stage writes it)
<run>/final/<split>/<pack>/<part>.parquet          what F2 kept (the shard writer's --input)
<run>/final/<split>/<pack>/<part>.parquet.f2.json  F2's report for the part
<run>/deduped/apply_dedup_summary.json             what apply removed, with the sha256 of every part it read and wrote
```

The writer's `--input` is a part under `final/`, and `--manifest` is the run's `pipeline_manifest.json`. The folder layout
is the pipeline's, not the writer's: apply, dedup and F2 all name a part by its split and its path under the split
(`<pack>/<part>.parquet`), so the writer finds the part's records by the same two names. The `<split>` folder gives the
shard's split: `train/` gives `train` shards, `heldout/` gives `validation` shards (`<pack>-validation-<number>`).

`provenance.py` checks the chain before anything is written, one sha256 per link, and stops naming the link that broke:

| Link | Must match |
|---|---|
| the part, as it is now | `output_sha256` in its `.f2.json` |
| the `.f2.json` | `input_sha256` = what apply wrote for that part; no errors; the fingerprint set of the manifest |
| apply | the `remove_list.csv` on disk (its sha256), and the rows it removed from the part |
| dedup | every removed doc has a removed member in `dedup_groups.csv` (group and rule) |
| the clean job | `job_summary.json` in clean's output folder: the cleaned part's `output_sha256`, then the raw part's `input_sha256` and the `clean_sha256` |

A clean output folder with no `job_summary.json` stops the writer: the raw part's sha256 is recorded nowhere else.

What the writer records from it:

| Where | What |
|---|---|
| `cleaning_pipeline.json` | written by the pipeline's shard stage next to the manifest (`provenance.py --write-record` does the same by hand); the writer checks it against the manifest and the stage outputs and copies it into `--out`, byte for byte, so the sha256 in the manifest is the run's. It holds `clean_py_sha256`, `f2_set_sha256` and `dedup`: the remove list (`remove_list_sha256`, `remove_list_rows`), the overlap run it used (`overlap`: the sha256 of `overlap_matches.csv` and `overlap_docs.parquet`, `k`, `floor`, the script's `code_sha256`; for a hash-only overlap, `dedup/hash_overlap.py`, `method: "exact_hash"`, `normalize_id` and `key` in place of `k` and `floor`, and the clean job must record the `text_hash` it wrote with that `normalize_id`), dedup's `settings` (`cross_pack`, `pack_order`, `licence_usable`, `default_licence_usable`) and dedup's own `code_sha256`. The two code hashes are null while overlap or dedup was adopted instead of run by the pipeline; paths, timings and `gold_dirs` are left out. It describes the processing, not the run log (no link to `pipeline_manifest.json`, which is rewritten after every stage), so every shard made from the same processing has the same file; an `--out` holding one from other processing (another `clean.py`, F2 set, remove list, overlap run or dedup setting) is refused |
| `inputs_sha256` | the sha256 of the line `<raw part sha256> <split>/<pack>/<part>.parquet` |
| `<shard_id>.quality_report.json`, `upstream` | the pipeline `run_id`; the part's counts (cleaned, removed by dedup, dropped by F2, final); the doc_ids dedup removed, with their group and rule; the doc_ids F2 dropped, with benchmark item IDs and offsets. The whole input part, whether or not all its rows fit in the shard. Never text |

`domain` is `--domain`, else clean.py's family of the pack (code, english, math, sci, indic); a pack clean.py does not list needs `--domain`.

**Held-out parts become validation shards** (Lab 5, B4). The pipeline keeps `heldout/` apart (dedup never removes from it, and
removes every train copy of a held-out document), and this format has `train` and `validation` only, so a held-out part is
written as `validation`. Which parts a run shards is `run_shards.py --split` (next section); by default only train, as before.

**Validation slice** (B4: a fixed-seed slice per pack). `--validation-fraction F` (default 1: every held-out doc) and
`--validation-seed N` (default 20261101, the seed of the week-2 sample's held-out split) make a pack's validation shards hold
a slice of its held-out part: a doc is in it when the first 8 bytes of `sha256("<seed>:<pack_id>:<doc_id>")`, as a fraction
of 2^64, are below F. Each doc is decided alone, so the slice is the same whatever the row order, parts or workers, and a
larger F keeps every doc of a smaller one (`validation_slice.py`, shared by the writer and reconcile). The docs outside it
are left out as `not_in_slice` and counted in the quality report (which records `validation_slice`: fraction, seed, rule),
not listed: at scale that would be most of every held-out part. Reconcile recomputes them from the fraction and seed in the
summary's settings, accounts for every held-out doc, and fails if a shard holds a doc outside the slice or a part's count is
not the recomputed one. They are not lost
to the leak check: dedup protects the whole held-out part, so no train copy of any held-out doc survives. The manifest
format does not change.

**Production policy** (TSAI's review of PR #952, 28 Nov 2026): every held-out doc becomes a validation shard (fraction 1,
the default; G9 chooses its evaluation slice later), and the validation shards are written in the same job as the train
shards (`--split all`, `stages.shards.split: "all"`), so both come from one data state. The slice options stay for other
runs.

## Sharding a whole run

`run_pipeline.py` runs this as its last stage when `stages.shards` is in its config (`pipeline/README.md`): it writes
`<run>/cleaning_pipeline.json`, runs `run_shards.py` on `final/`, records the stage in `pipeline_manifest.json` and rewrites
the manifest, like every stage; a part that failed or was skipped stops the run. By hand:

`run_shards.py --input <run>/final --manifest <run>/pipeline_manifest.json --tokenizer <tokenizer.json> --out <dir> [--split S]`
hands the `<split>/<pack>/<part>.parquet` parts of the final folder that `--split` names to the writer: `train` (the default)
the train parts, `validation` the heldout parts, `all` both (`stages.shards.split` in a pipeline run). The other parts, and
any `validation` or `val` folder, are reported as `not_sharded`, which is not an error.

- **Validation shards of a run already sharded:** `--split validation` into a new `--out` writes them from the same `final/`,
  without touching the train shards. The split is in the summary's settings, so a rerun into the same `--out` with another
  `--split` is refused: one folder per choice (`all` puts both in one folder from the start). The same holds for the
  validation fraction and seed.

- **Pack metadata:** `pack_table.json` has a `language`, `script`, `domain`, `lane`, `license` and `license_source` for each
  of the 38 week-2 packs. A pack that is not in it, or has a null field, is skipped, not guessed: a manifest never changes.
  `license` is the pack's cell in the Stage 0 table of Team 10's `licences/licence_table.md` and `license_source` that
  file's path and revision. The corpus-v1 job passes its own table instead (`pack_metadata.json`, built from
  `jobs/2026-11-19-first-training/approved_inputs.json`), with the same fields. `language` is the programming
  language for `code-*` packs and the pack's `lang_label` otherwise; `lane` is one of the six capability lanes (next item), in every pack table (`pack_table.py` refuses any other value).
- **Capability lanes** (`capability_lane`; names accepted by TSAI, 16 Nov 2026, job request PR #47): `code` (6 packs: the `code-*` packs), `code-adjacent` (3: `cadj-*`), `english` (4: `en-*`), `indic` (22: `ind-*`), `math` (2: `math-*`) and `science` (1: `sci-finepdfs`). A pack has exactly one lane. The values are `LANES` in `pack_table.py`.
- **Rollover and shard id:** `<pack>-<split>-<number>`. The writer fills a shard up to `--tokens` (default 2^26), then
  writes it and opens the next number with the doc that did not fit, until every row of the part is read. A doc is never
  split; one that alone is longer than `--tokens` is left out as `oversize`. Numbers run on across a pack's parts in part
  order, so without a rollover `part-00001.parquet` is still `<pack>-train-000001`. The files are written flat in `--out`.
- **No document to write:** a part with no rows (dedup or F2 removed them all) is `empty`; one whose every row the writer
  left out is `all_left_out`, with the doc_ids per reason in its summary entry (`left_out_docs`). Neither gets a shard, so
  there is never a zero-token shard. The key backstop reports credential and private-key matches as `secret`.
  Historical writer reports may also use `secret` for email matches.
- **Restart:** each shard's manifest is written last (to `.tmp`, then renamed) and the summary is saved before the first shard and after every part.
  The same command run again into the same `--out` keeps every part already done whose shards have the sha256 their
  manifests give, removes what a stopped run left of the next one (its pack's files from that number on, and `.tmp`), and
  writes the rest. Other settings (`--tokens`, `--dataset-version`, tokenizer) are refused, as is an `--out` holding shards
  but no summary, and one whose summary was written before R5 (no `header_sha256_slots` in its settings), so one folder
  never mixes headers with and without the tokenizer's sha256. A part that fails is recorded and the run goes on; the exit code is 1 unless every part was written,
  `empty`, `all_left_out` or `not_sharded`.
- **`shards_summary.json`:** per part, `status` (written, empty, all_left_out, failed, skipped, not_sharded); for a written part
  `tokenizer_sha256` (its shards' tokenizer, R5; an entry written before R5 has none), `shards`, the
  part-to-shards map (each `shard_id` with its docs, tokens and the rows `first_row`..`rows_read`-1 of the part it holds), the
  docs and tokens summed, `rows_read` of `rows_in_part`, `truncated` (rows never read: a writer fault, which reconcile fails
  as `not_reached`) and the docs left out per reason. Each shard's quality report lists the docs left out in its rows. A second run into the same `--out` (with `--pack`) adds to the
  summary; one made for another `run_id` is refused. The summary also records the `run_id` and the sha256 of `cleaning_pipeline.json`.
- **Verification:** when the parts are done, `run_shards.py` checks the shards in `--out` against their files with
  `verify_shards.py`, not only what it just wrote: the five files and `cleaning_pipeline.json` exist with the manifest's sha256;
  the `.bin` header (with the tokenizer's sha256) and size, the index, the special ids and the metadata agree with the manifest,
  and each written part's `tokenizer_sha256` is its shards'; `language`, `script`, `domain`
  and `capability_lane` are the pack's row in `pack_table.json`; the tokenizer and F2 set are the run's; and the first and last
  document of each shard, read from the final part, encode to the tokens in the `.bin` and decode to their normalized text. A shard
  that fails makes its part `failed` (with the reason); a problem that belongs to no part goes to `problems`; the summary's
  `verified` is true, false, or null when there was no shard. `python teams/01-data-a/shards/verify_shards.py --out <dir> --manifest
  <run>/pipeline_manifest.json --tokenizer <tokenizer.json> --vocab-size N --eos-id ID --tokenizer-sha256 SHA [--special-start ID]` runs
  the same checks by hand (the production values are p1536's, below).

## Leak check (train against validation)

B4's third part: no validation document may also be in a train shard. Dedup's rule 0 already removes every train copy of a
held-out doc within one run (exact and near duplicates, across packs), and reconcile checks that the shards hold what the
ledger kept; `leak_check.py` checks the result on the shards alone, so it also runs on any copy of them and on shard sets
from two runs (a D4 mix). Near duplicates (dedup's H2 and H3) are not redone: dedup owns them. Design:
`leak_check_design.md`.

`python -I teams/01-data-a/shards/leak_check.py --train <dir> ... --validation <dir> ... --tokenizer <tokenizer.json> --out <dir> [--workers N]`
reads each shard's manifest, `.bin`, `.idx.npy` and `docs.parquet` (a folder given to both sets, as a `split: all` run's,
gives each shard to the set of its split). A validation doc and a train doc leak when they share, without the final EOS:

| Level | Key |
|---|---|
| `doc_id` | the `docs.parquet` doc_id (a hash of the original text) |
| `tokens` | blake2b-128 of the token ids; a match is confirmed on the two token arrays |
| `h1` | blake2b-128 of dedup's H1 key (`dedup/h1_sha256.py`) of the decoded tokens: dedup's exact level, on the text the model sees; a doc with an empty H1 key has none |

It refuses (exit code 2, nothing written) a shard of the other split in a folder given to one set only, shards of more
than one tokenizer or a `--tokenizer` that is not theirs, a shard id twice, a `.bin` without a manifest, and a shard whose
`.bin`, `.idx.npy` or `docs.parquet` is not its manifest's (sha256, header, size, index, rows, EOS). It writes
`leaks.csv` (one row per leaking pair: levels, then shard_id, doc_index, doc_id and pack_id of each; IDs only) and
`leak_summary.json` (`passed`, counts per level, each set's shard-list hash: sha256 of its `<payload_sha256>  <shard_id>`
lines in shard_id order), and exits 1 on a leak. The outputs are the same for any `--workers`. In a pipeline run,
`stages.leak` runs it after reconcile on the run's shards (needs `stages.shards.split: "all"`); a leak stops the run.

## Manifest fields

| Field | Meaning |
|---|---|
| `schema_version` | the manifest layout, `shard-v1` |
| `dataset_version` | the corpus release this shard belongs to: `shard_writer.py --dataset-version` (e.g. `sample`, `corpus-v1`), required; `test` only for `--any-tokenizer` runs |
| `shard_id` | `<pack_id>-<split>-<6 digits>`, unique within the release |
| `format`, `token_dtype` | how to read the `.bin` |
| `payload_uri`, `payload_sha256`, `payload_bytes` | the `.bin`: where, its hash, its size |
| `index_uri`, `index_sha256` | the `.idx.npy`: hashed separately, so a broken index is caught too |
| `doc_count`, `token_count` | documents and tokens in the shard, EOS included |
| `eos_token_id` | 130,822 |
| `tokenizer_sha256` | sha256 of the `tokenizer.json` bytes that made the IDs (p1536: `e6b93a93…`); the same 32 bytes are in the `.bin` header, slots 3–10 (R5) |
| `pack_id`, `language`, `script`, `domain`, `capability_lane`, `split` | what is in the shard. `split` is `train` or `validation` only: test and benchmark data are never sharded (eval firewall, G9 #269). It is taken from the input's folder: `train/` gives `train`, `heldout/` gives `validation` |
| `programming_language`, `translation_provenance` | `programming_language`: the pack's programming language (`python`, `go`, ...) for a code pack, else `null` (a code pack that mixes languages has none). `translation_provenance`: `translated` for a pack of translated text (a pack id with `translated`, a `-sangraha-s` pack, or a source-list status with `translated`), else `native`. Placed after `split`; check DATA-06 reads them |
| `license`, `license_source` | the pack's licence and where that licence is recorded, placed after `capability_lane`. Both come from the pack table the run is given (`run_shards.py --pack-table`, a job's `pack_metadata.json`), together or not at all: a table without them gives a manifest without them, and a pack whose licence is null there is not sharded |
| `inputs_sha256` | sha256 of the line `<raw part sha256> <split>/<pack>/<part>.parquet`: the raw sample part the shard's documents came from (from the clean job's `job_summary.json`) |
| `cleaning_pipeline_sha256` | sha256 of `cleaning_pipeline.json`: the `clean.py` sha256, the F2 fingerprint set, the dedup remove list and the pipeline run |
| `decontam_set_sha256` | the G9 fingerprint set F2 checked against (v2 today). A new set means rechecking every shard with an older one |
| `sample_metadata_*`, `quality_report_*` | links to what is kept outside the manifest, with hashes |
| `created_by` | the git commit of the shard writer |

A manifest never changes after it is written.

## Dataset level

```
corpus-v1/
  SHA256SUMS                 every .json, .bin and .idx.npy of the release, sorted by path
  admission.jsonl            append-only: {"shard_id", "payload_sha256", "license_status", "admission_status", "reason", "date"}
  cleaning_pipeline.json
  <pack_id>/<split>/<shard_id>.{bin,idx.npy,docs.parquet,json}
  <pack_id>/<split>/<shard_id>.quality_report.json
```

- **The manifest records the licence a shard was written with** (`license`, and in `license_source` the revision of
  Team 10's table it came from); like the rest of the manifest it never changes. **Admission, and any later change to
  a licence, live in `admission.jsonl`**: they can change (a licence revoked or re-pinned, a leak found); the manifest
  and the shard do not. The latest row for a shard wins. So when Team 10's table changes, shards already written keep
  their manifest and get an `admission.jsonl` row, and shards written afterwards come from a table with the new
  revision. A change in Team 10's table moves the job's table (`approved_inputs.json`, from which `prepare_run.py`
  builds `pack_metadata.json`) in the same step as `pack_table.json`, so the two agree on every pack's licence (today they cite
  Team 10's table at different revisions, `ecb9a27d` in the job's table and `1ee65d5c` here, whose Stage 0 rows
  are the same). `verify_shards.py` checks a manifest's licence fields against the table it is given, so an older shard is
  verified against the revision in its own `license_source`. (`admission.jsonl` is not built yet: see the last
  section.)
- **A run pins its shard list:** the admitted shards at the start of a run, as `<payload_sha256>  <shard_id>` lines. Its
  sha256 is the `manifest` in the loader state (G7's loader contract), so a resume on another list is refused.

## Mix (D4)

The shard manifests carry what a mix selects on (`split`, `capability_lane`, `pack_id`, `language`, `token_count`,
`payload_sha256`, `tokenizer_sha256`) and are never changed for a mix. The loader applies the weights at read time: the
main run's is Team 6's `dataio.mixture` (#991), which reads `split: train`, takes the lane weights and the always-on
Indic share from a weights file, caps the repeats per source, and keeps `manifest` = the shard-list hash above (the B4
leak check's train hash for the same shards) and `config_sha256` for the weights in its state. A new mix is a new
weights file; D6 (#1046) chooses them. Field by field: `mix/mix_design.md`; evidence: `jobs/logs/2026-11-30-d4-mix/`.

## Kept outside the manifest

| What | Where |
|---|---|
| Document IDs, source IDs, per-document language and provenance | `<shard_id>.docs.parquet` |
| Docs left out by the writer, dedup, contamination and held-out overlap results | quality report |
| Licence changes after a shard is written, and admission status (the licence at write time is in the manifest) | `admission.jsonl` |
| Mixture weights, repeat caps, sequence length, seed, packing, curriculum | the loader's config and weights file (`dataio.mixture`, #991; `mix/mix_design.md`) |
| OPUS accept/reject decisions | OPUS records |
| Samples consumed per step, resume position | training ledger and checkpoint (G7) |
| Cache location, scheduling | runtime |

## Open with G7 (infrastructure)

1. **Where shards live.** Shared file system or the S3-compatible store (the same two `ckpt/store.py` supports); the path or
   bucket and prefix, who may write, and whether training nodes read it directly or through a local cache.
2. **Shard size.** About 256 MiB (2^26 tokens) proposed: their object-size limits, upload part size, and whether
   `V5_VERIFY_MODE=head` (the store's checksum at upload) is enough for data too, or a full sha256 at load.
3. **The loader contract.** The loader state is one global offset, the skip list and `manifest` = the sha256 of the run's
   shard list. Teams 01/02 own the loader and run `ckpt/loader_contract.py` on it. Agree that the shard list format above is
   what `manifest` hashes. Team 6's `dataio.mixture` (#991) hashes this format (and adds `config_sha256` for the
   weights); Team 7 accepted its resume at `d2f9b4e9`.
4. **A shard revoked mid-run.** Removing it changes the shard list, so a resume is refused (`DataManifestError`). Is
   the answer a new branch on the new list, or the skip list?
5. **The global sampler.** How a global offset maps to (shard, document, window) at any world size, so a resharded resume gives
   the same global batch (`_reshard_check`). Who owns the sampler: Data or G7? It is Team 6's `dataio.mixture` (#991).
6. **The ledger.** Whether the training ledger logs `(shard_id, document range)` per step, or only the offset (the sampler then replays it).

## Not done yet

- The release's `SHA256SUMS` and `admission.jsonl`, and the release folder layout (`<pack>/<split>/`; shards are written flat for now).
- The loader and its run of `ckpt/loader_contract.py`: Team 6's `dataio.mixture` (#991, merged 30 Nov).

**Source identity (PA-005).** `<shard_id>.docs.parquet` also has `source_file` (string: the file in the source dataset, from the part's `meta._part`; a row-group sub-part adds `#rg<first>-<last>`) and `source_row` (int64: the doc's row in that file as the converter read it, so the row within the piece for a sub-part; null when the part has no `_row`). No text is copied. For a streamed part the part manifest (`parts/<split>/<part>.json`) also carries `source` (`hub_id`, `revision`), `extraction_settings`, `extraction_settings_sha256` and `filter_counters` (`source_rows`, `rows`, `filtered_rows`, `repeated_rows`, `too_long_rows`), taken from the converter's claim, so a kept doc traces back after the scratch folder is deleted.
