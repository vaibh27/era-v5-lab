# R4: F2 callable per part, batched, with fingerprint set v3.2

Two new files:
- `teams/01-data-a/pipeline/f2_part.py`, sha256 `c361cd9306693e6b053daf7f2cd2133a684983b8ae0f4162e3c4b14c46439da5`;
- `teams/01-data-a/pipeline/tests/test_f2_part.py`.

No file on main changes. `spec_v1/run_f2.py` and `f2_rule.py` keep their v2 pin, the production pin.

- **The tests:** run on main `6419e51b`.
- **The gold check and the F2 runs:** on main `8bfb3945`. Between the two commits, nothing changed in the files F2 uses:
  `spec_v1/`, `pipeline/f2_pool.py`, `tools/validate_f2_set.py`, `harmtest/`, both gold folders, G9's `decontam/` and
  the fingerprint sets.

## What f2_part.py is

F2, G9's benchmark-overlap check, on one part at a time:
- **In memory:** `check_part(table, fp)` returns the rows F2 keeps and the report. `fp = fingerprints()` loads the pinned
  set once per process.
- **On one Parquet part:** `run_file(src, dst, fp, code_sha)`.
- **As the pipeline's F2 script:** `"f2": {"script": "teams/01-data-a/pipeline/f2_part.py"}` in a pipeline config.
  `run_pipeline.py` then runs `f2_pool.py ... --script <it>` (with `"pool": true`) or `<it> --inputs ... --out ...`. The
  tests run both command lines.
- **Alone:** `f2_part.py --inputs <parts> --out <out> [--workers N]`. These are the arguments `run_f2_v3.py` takes, so
  the per-part F2 stage of Data B's `stream_v1` template (`teams/02-data-b/pipeline/stages_team1_template.json`, #1297)
  can call `f2_part.py` in its place.

The set is pinned to **v3.2**: `teams/09-evaluation/fingerprints/v32`, set_sha256
`6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`, from G9's #1194. Another set is refused before
anything loads, and every file of the set is checked against `SHA256SUMS`.

**Pinned with Team 9.** On 3 Dec, in G1, Team 9's lead confirmed three points:
- v3.2, `6d579bdf…`, is the set for production training, and it is frozen from now;
- no v3.3 lands before training starts, and later sets do not move this pin;
- Team 9's checks of the production shards will use v3.2, so both teams check against the same hash. Their R3 PR does
  this, and adds a frozen note and a sha test.

Its answers are G9's `fpset.Fingerprints.check`, doc for doc. Its outputs are `run_f2.py`'s, byte for byte, apart from
`seconds` and the code's sha256. What changes is the lookup:
- the set is held as sorted uint64 arrays, one per run length, with a 2^29-bit filter, not as Python dicts;
- a batch's grams are looked up together, by the filter and then `searchsorted` on its candidates;
- canaries use pyarrow's `match_substring` over the batch's text column;
- G9's normalizer runs with each raw token's words cached;
- only flagged docs get G9's hit list.

## Commands

Run from the repository root. `<diagnosis packs>` is #1136's input: the 38 Week-1 diagnosis pack Parquets, of which
`validate_f2.py` reads 31. `../Cap1-packs` is all of tokenizer sample v0, uncleaned, as in `2026-12-02-f2-v3-pipeline`.

```
python3 -B -m pytest -p no:cacheprovider teams/01-data-a/pipeline/tests/test_f2_part.py -q
python3 -B -m pytest -p no:cacheprovider teams/01-data-a/pipeline/tests -q

/usr/bin/time -l python3 -I -B teams/01-data-a/tools/validate_f2_set.py --set v32 \
  --set-sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c --packs <diagnosis packs> --out v32_validation.json

/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/f2_pool.py --inputs <diagnosis packs> --out <g9> --workers 1 \
  --script teams/01-data-a/jobs/logs/2026-12-03-r4-f2-per-part/ref_run_f2_v32.py
/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/f2_part.py --inputs <diagnosis packs> --out <f2_part>

/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/f2_pool.py --inputs ../Cap1-packs --out <g9> --workers 6 \
  --script teams/01-data-a/jobs/logs/2026-12-03-r4-f2-per-part/ref_run_f2_v32.py
/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/f2_part.py --inputs ../Cap1-packs --out <f2_part> --workers 6
```

The v3 and v3.1 gold checks use the same command with `--set v3` (`db85c9a0…`) and `--set v31` (`454e129c…`).
`ref_run_f2_v32.py` is the reference: `spec_v1/run_f2.py` unchanged, with its pin set to v3.2 in memory, as `run_f2_v3.py`
does for v3.

## Results

One laptop, CPU only, macOS, Python 3.12.10, numpy 2.4.3, pyarrow 23.0.1. Each run started cold.

### 1. Gold check of v3.2 (#1136's method)

| | v3 `db85c9a0` | v3.1 `454e129c` | v3.2 `6d579bdf` |
|---|---|---|---|
| Packs that pass, F2 alone | 31 / 31 | 31 / 31 | **31 / 31** |
| Packs that pass, clean then F2 | 31 / 31 | 31 / 31 | **31 / 31** |
| Gold documents | 4,137 | 4,137 | 4,137 |
| Wall time | 42.4 s | 43.2 s | 45.2 s |
| Maximum resident set size | 1,189.2 MiB | 1,354.5 MiB | 1,420.3 MiB |

v3.2's per-pack lines are the same as v3's. It drops the same two gold documents as v3, and IndicQA and IndicGenBench add
none. The check measures false positives only, not recall.

### 2. The 38 diagnosis packs (19,000 docs), one process

| | G9's check (reference) | f2_part, run 1 | f2_part, run 2 |
|---|---:|---:|---:|
| Dropped / errors | 30 / 0 | 30 / 0 | 30 / 0 |
| Set load | 14.3 s | 6.9 s | 6.7 s |
| Wall time | 140.0 s | 105.6 s | 110.5 s |
| Maximum resident set size | 1,498.6 MiB | 1,300.1 MiB | 1,164.5 MiB |

All 38 output parts of both f2_part runs are byte-identical to the reference's. Every `.f2.json` is equal to the
reference's apart from `seconds` and `run_f2_py_sha256`, and the two runs give the same `output_sha256` for every part.

### 3. All of tokenizer sample v0 (86 parts, 1,444,766 docs), 6 workers

| | G9's check (reference) | G9's check, earlier run | f2_part |
|---|---:|---:|---:|
| Dropped / errors | 2,632 / 0 | 2,632 / 0 | 2,632 / 0 |
| Wall time | 1,727.6 s | 1,669.0 s | **1,443.4 s** |
| Docs per second | 836.6 | 865.8 | **1,001.2** |
| User CPU time | 8,403.0 s | 8,220.4 s | 7,115.7 s |
| Maximum resident set size (largest process) | 1,324.3 MiB | 1,134.0 MiB | **852.1 MiB** |

- **Parity:** all 86 output parts are byte-identical to both reference runs, and all 86 `.f2.json` are equal apart from
  `seconds` and `run_f2_py_sha256`.
- **The two reference runs:** the reference column is the command above (`cap1_g9.log`). The earlier run used the same
  code from outside the repository. Wall time and peak memory vary between runs on this laptop.
- **Against the two reference runs:** f2_part is 13.5% to 16.4% faster, and its peak is 24.9% to 35.7% lower.
- **Memory measured:** the workers start by spawn here, so each loads the set. The maximum resident set size is the
  largest process, not the job's total.

### 4. The set alone, loaded in one process

| | G9's `fpset.Fingerprints` | f2_part |
|---|---:|---:|
| Load time | 12.2 s | 7.0 s |
| Resident after load | 1,370 MiB | 746 MiB |
| Arrays (hashes, items, filter) | | 312 MiB |

### Where the time goes

Profiled with cProfile on the largest pack: `sci-finepdfs`, 500 docs, 3.6M raw tokens, one doc of 2.9M characters.
f2_part takes 28.2 s in all:

| Step | Seconds | Share |
|---|---:|---:|
| blake2b of each gram | 15.3 | 54% |
| G9's normalizer, with the token cache | 8.7 | 31% |
| The lookup (filter, then `searchsorted` on its candidates) | under 1 | |

- 97% of the raw tokens come from the cache (116,594 of 3,616,227 are normalized).
- Without the cache, the normalizer took 28.5 s.
- Without the filter, `searchsorted` on every gram took 9.0 s.
- The normalizer and the hash define the set, so both stay.

## Speed rule

- **Hardware:** one laptop, CPU only. No GPU code, so no sync check.
- **No Python loops over rows, documents or tokens in the lookup:** yes. The loops left:
  - G9's normalizer, one call per document, with a per-token cache;
  - blake2b per gram, through `map()`, so the loop runs in C;
  - one pass per canary string over the whole batch;
  - flagged documents only, to build their hit lists;
  - one line per item while the set loads.
- **Static audit:** the three greps find 7 lines, all numpy calls on the CPU: `.tolist()` and `np.flatnonzero`.

## Not done

- **Linux:** a run where the workers fork and share the set. The job's total memory (PSS of main and the workers) is
  TODO on Linux.
- **Adoption:** the production pin and the pipeline's F2 script are TSAI's to change.
- **Shard audit:** `audit/check_shard.py` accepts only v2's `decontam_set_sha256`, so shards checked with v3.2 fail it.
  That file belongs to its owners.
- **MATH in code packs:** the ruling on v3's MATH matches in code packs (coverage, not the boolean) is TSAI's.
- **Team 9's shard checks on v3.2:** their R3 PR, not merged yet.

## Files

- `tests.txt`: both test commands and their output.
- `gold_v3.log`, `gold_v31.log`, `gold_v32.log`: the validator's output with `/usr/bin/time -l`.
- `v32_validation.json`: the validator's report for v3.2 (ids, item ids, coverage and offsets, no text).
- `diagnosis_g9.log`, `diagnosis_f2_part_1.log`, `diagnosis_f2_part_2.log`: section 2.
- `cap1_g9.log`, `cap1_f2_part.log`: section 3.
- `ref_run_f2_v32.py`: the reference script.
