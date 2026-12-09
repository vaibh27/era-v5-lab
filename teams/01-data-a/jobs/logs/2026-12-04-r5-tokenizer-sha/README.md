# R5: the tokenizer's sha256 in every shard header and part record

R5 puts the tokenizer's sha256 into every shard's `.bin` header and into each part's entry in `shards_summary.json`, and
the checkers hold both to the manifest. It runs on main `28f73b5d`, which has R1 (#1300) and its follow-up (#1314).

## What changed

**1. The header.** G6's `write_shard()` writes magic, version `2`, the token count, then zeros. `shard_writer.py` now
writes the 32 bytes of the tokenizer file's sha256 into slots 3–10 (bytes 12–43) right after that call, before the
payload's sha256 is taken. That sha256 is the manifest's `tokenizer_sha256`, the file's own hash, so `--any-tokenizer`
test shards carry it too. Slots 11–255 stay zero.
- **The version stays `2`,** as G6 asked. G6's loader (`open_shard`) reads slots 0–2 and the size only, and
  `write_shard()` is not changed.
- **One definition:** `verify_shards.SHA_SLOTS = slice(3, 11)` and `header_sha(header)`, which reads the slots back as 64
  hex digits (`None` for zeros). The writer and `verify_shards.py` use it. `audit/check_shard.py` imports nothing from
  `shards/`, so it reads the same slots itself.
- **The writer's own check** after each shard asserts that the header holds the sha256 and zeros after it. The dump
  names it.

**2. The part record.** `run_shards.entry_of` adds `tokenizer_sha256` to each written part's entry in
`shards_summary.json`: the one value its shards' manifests carry. The shard manifest already had `tokenizer_sha256`, and
its template is unchanged. The summary's settings also record `header_sha256_slots` (`[3, 10]`). A rerun into an `--out`
whose summary lacks it (written before R5) is refused before anything is written, so one folder never mixes headers
with and without the sha256. Without this, the end-of-run verify would fail the old parts instead.

**3. The checkers.**
- **`verify_shards.check_shard`** names:
  - a header whose slots 3–10 aren't the manifest's `tokenizer_sha256`;
  - a non-zero slot 11–255;
  - zeros in slots 3–10, which is what every shard written before R5 has. `--allow-no-header-sha` (or
    `verify(..., allow_no_header_sha=True)`) accepts those.
- **With a summary,** a written part's `tokenizer_sha256` must equal its shards' manifests' and the summary settings'.
  An entry from before R5 has no such field and passes, as an older summary without the R1 settings does.
- **`audit/check_shard.py`:** "header rest is zeros" becomes two checks:
  - "slots 3-10 = tokenizer_sha256" (FAIL for zeros; NOT CHECKED with `--allow-no-header-sha`);
  - "slots 11-255 are zeros".

**4. Docs.** `shards/shard_format_v1.md` covers:
- the header row and the header-change rule (a change readers must parse gets a new version; R5's sha256 in the free
  slots kept version 2);
- the R5 header note, the summary's part entry, and the rerun refusal;
- what is verified, and the `tokenizer_sha256` field.

**5. Tests (10 new).**
- `test_shard_writer.py` (3):
  - the header holds the sha256 in slots 3–10, the rest is zero, `open_shard` reads the shard, and `payload_sha256` is
    the stamped file's;
  - an `--any-tokenizer` shard carries its file's own sha256;
  - `header_sha` round trip.
- `test_verify_shards.py` (4):
  - a header with another sha256;
  - zeros, both refused and allowed;
  - a non-zero slot 11;
  - part entries: present, an old summary passes, another sha256 is named.
- `test_run_shards.py` (1): a rerun into an `--out` whose summary was written before R5 is refused, and the folder is left
  byte for byte as it was.
- `tests/audit/test_check_shard.py` (2):
  - another sha256 and a non-zero slot 11;
  - zeros FAIL unless allowed, through `run_checks` and `main`.
- The audit fixture's made-up shard now carries the sha256.

## Commands

Run from the repository root. `out/pipeline/sample-1pct-p1536` is the 1% p1536 run of
`jobs/2026-12-02-sample-1pct-p1536/` (86 parts). `<scratch>` is an empty folder outside the repository. Main's numbers
come from a checkout of `28f73b5d`, R5's from the same commit plus this change.

```
python3 -B -m pytest -q -p no:cacheprovider teams/01-data-a/shards/tests teams/01-data-a/pipeline/tests teams/01-data-a/tests/audit/test_check_shard.py

/usr/bin/time -l python3 -I teams/01-data-a/shards/run_shards.py --input out/pipeline/sample-1pct-p1536/final \
  --manifest out/pipeline/sample-1pct-p1536/pipeline_manifest.json --tokenizer teams/03-tokenizer/release/tokenizer.json \
  --vocab-size 131072 --eos-id 130822 --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
  --special-start 130725 --dataset-version sample-1pct --split all --workers 4 --out <scratch>/r5

python3 -I teams/01-data-a/shards/verify_shards.py --out <scratch>/r5 --manifest out/pipeline/sample-1pct-p1536/pipeline_manifest.json \
  --tokenizer teams/03-tokenizer/release/tokenizer.json --vocab-size 131072 --eos-id 130822 \
  --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --special-start 130725
python3 -I teams/01-data-a/audit/check_shard.py <scratch>/r5 --expect-tokenizer p1536 --expect-dataset-version sample-1pct \
  --specials-from teams/03-tokenizer/release/tokenizer.json
```

## Results

One laptop, CPU only, macOS, Python 3.12.10. Each shard run started from an empty `--out`.

### Tests (`tests.txt`)

| Checkout | Passed | Skipped | Failed |
|---|---:|---:|---:|
| main `28f73b5d` | 1,251 | 4 | 0 |
| R5 | 1,261 | 4 | 0 |

The 10 more are R5's new tests; both checkouts skip 4. R5's run took 1,290.6 s.

### The shard stage, main against R5 (`run.txt` sections 1 to 3)

| Run | Wall (s) | User (s) | Sys (s) | Max RSS (MiB) | Shards | Exit |
|---|---:|---:|---:|---:|---:|---:|
| R5, run 2 (09:56 IST) | 63.75 | 228.51 | 25.67 | 512.5 | 86 | 0 |
| main `28f73b5d`, run 2 (09:57 IST) | 76.97 | 252.38 | 32.67 | 522.8 | 86 | 0 |
| main `28f73b5d`, run 1 (08:48 IST) | 73.81 | 256.03 | 34.31 | 523.1 | 86 | 0 |
| R5, run 1 (08:49 IST) | 73.02 | 255.18 | 31.46 | 527.8 | 86 | 0 |

R5 adds one 32-byte write and one 1,024-byte read per shard. There is no measurable cost. The wall times vary by up to
13 s between runs of the same code on this laptop, so the pairs show noise, not a speed-up.
- **R5's run 1** was made before the review fix to `run_shards.py` (the `header_sha256_slots` setting and the rerun
  refusal). Its shard files are byte-identical to run 2's.
- **Both main runs** give identical shards.
- **Every run** verified its folder with `verify_shards` (`"verified": true`, no problems).

### The outputs (`run.txt` sections 4 to 7)

- **Header:** R5's `en-dclm-train-000000.bin` holds `e6b93a93…a64b` (p1536) at bytes 12–43; main's holds zeros.
- **Byte comparison:** all 86 `.bin` files differ only in bytes 13–44 (as `cmp` counts, from 1). The 258 `.idx.npy`,
  `.docs.parquet` and quality-report files are identical.
- **Summary:** R5's `shards_summary.json` has `tokenizer_sha256` in all 86 written parts and the settings, and
  `header_sha256_slots: [3, 10]` in the settings. Main's has neither.
- **Rerun refusal:** R5 run into main's `--out` exits 1 at once with "…was written before R5… Nothing was written; use a
  new --out", and the folder is unchanged.
- **`verify_shards.py`:**

  | Code | Shards | Problems |
  |---|---|---:|
  | R5 | R5 | 0 (2.0 s) |
  | main | R5 | 0: main's checker accepts the new header |
  | R5 | main | 86, one per shard: "no tokenizer sha256 in header slots 3-10" |
  | R5 | main, with `--allow-no-header-sha` | 0 |

- **`audit/check_shard.py`:**

  | Code | Shards | FAIL | Of which, header checks |
  |---|---|---:|---:|
  | main | main | 124 | 0 |
  | R5 | R5 | 124 | 0 |
  | main | R5 | 210 | 86 (main's "header rest is zeros") |
  | R5 | main | 210 | 86 |
  | R5 | main, with `--allow-no-header-sha` | 124 | 0, and 86 NOT CHECKED |

  The 124 failures are the same in every run and come from main:
  - 86 "cleaning_pipeline clean.py is a clean.py in this checkout": the 1% run used cleaner `b9e78f73` (28 Nov), and
    #1154 replaced `spec_v1_1/clean.py` on main on 4 Dec;
  - 38 "heldout/<pack>: shards numbered from 000000": the map check expects the heldout parts' shards under
    `heldout`, while they are named `-validation-`.

## Speed rule

- **No Python loops over tokens or documents are added.** The new loops run over a part's shard manifests
  (`entry_of`) and over the summary's parts in `verify()`, one step per part or shard.
- **No GPU code, so there is no CUDA sync check.**
- **The `grep` audit** of the four changed code files finds no `.item()`, `.cpu()`, `.tolist()`, `.numpy()`,
  `nonzero`, `torch.unique`, `masked_select`, `synchronize` or `empty_cache` in the added lines.

## Not changed

- **G6's `write_shard()` and `open_shard`.**
- **G5's `teams/05-architecture/lab5/packed_rows/piece_check.py`.** Since #1346, its `check_header()` reads both kinds
  of shard: slots 3 to 10 hold zeros (shards written before R5) or the tokenizer sha256, equal to the manifest's
  `tokenizer_sha256` (R5 shards). Slots 11 to 255 must be zero. `shard_format_v1.md` records this rule next to
  `verify_shards.py`'s, which names zeros unless given `--allow-no-header-sha`.
- **Two audit records** (`audit/shard_decode_*/reproduce.py`) require zeros. They replay past audits and are left
  as they are.
- **Shards already written** (corpus-v1, the samples) are not rewritten. Their headers have zeros in slots 3–10; check
  them with `--allow-no-header-sha`. That includes the committed sample `shards/sample/code-go-train-000000.*`, whose dump
  still describes the header as zeros after the count.
