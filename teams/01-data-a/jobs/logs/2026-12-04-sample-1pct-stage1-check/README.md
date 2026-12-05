# sample-1pct: the stage 1 check on the public download

Release asked for `verify_shards.py` on the published `sample-1pct` for stage 1 of
`teams/11-release/release/combined_readme_v0.md`: the command, its result and the sample's details, with the check
line updated since #1300. This folder holds the run and the text for Release to add. `combined_readme_v0.md` is not
changed here.

## The sample

The public download of `sample-1pct` (#1226, approved on #1239) holds 80 shards from 36 packs, tokenised with p1536.

| Split | Shards | Documents | Tokens |
|---|---:|---:|---:|
| train | 44 | 11,086 | 10,216,600 |
| validation | 36 | 114 | 105,752 |

- #1226 wrote 86 shards. The download leaves out the 6 shards of the two Nemotron-CC packs, `en-nemotroncc` and
  `en-nemotroncc-synth`, because NVIDIA-gated data stays TSAI-only.
- The download is `sample-1pct-p1536-v1.zip`: 12,920,044 bytes, sha256
  `59fa869f4faade1ada4f6e119d62fb08cf53bc6a871e8f6127ec69385666b928`.
- It holds each shard's `.bin`, `.idx.npy` and `.json`, with `shards_manifest.json`, `SHA256SUMS`, `README.md` and
  `ATTRIBUTION_code.md`. It has no `pipeline_manifest.json`, `cleaning_pipeline.json` or `shards_summary.json`.

## Commands

Run from the repository root at main `2c58c890`:
- `out/sample-1pct-p1536-v1/` is the unzipped download.
- `out/pipeline/sample-1pct-p1536/` is the run of `jobs/2026-12-02-sample-1pct-p1536/` that the 80 shards come from.

```
(cd out/sample-1pct-p1536-v1 && shasum -a 256 -c SHA256SUMS)                                  # 1_download_sha256sums.txt
(cd out/pipeline/sample-1pct-p1536 && shasum -a 256 -c -) < out/sample-1pct-p1536-v1/SHA256SUMS   # 2_run_folder_sha256sums.txt
python3 -B -I teams/01-data-a/shards/verify_shards.py --out out/pipeline/sample-1pct-p1536/shards \
  --manifest out/pipeline/sample-1pct-p1536/pipeline_manifest.json \
  --tokenizer teams/03-tokenizer/release/tokenizer.json --vocab-size 131072 --eos-id 130822 \
  --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b [--allow-no-header-sha]  # 3a, 3b
python3 -B -I teams/01-data-a/shards/verify_shards.py --out out/sample-1pct-p1536-v1/shards \
  --manifest out/pipeline/sample-1pct-p1536/pipeline_manifest.json \
  --tokenizer teams/03-tokenizer/release/tokenizer.json --vocab-size 131072 --eos-id 130822 \
  --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --allow-no-header-sha  # 4
```

## Results

One laptop, CPU only, macOS, Python 3.12.10. Each log ends with its wall time.

| Check | Result | Time |
|---|---|---:|
| 1. `SHA256SUMS` on the download | 240 of 240 OK | 0.18 s |
| 2. The download's `SHA256SUMS` on the run folder | 240 of 240 OK: the 80 public shards are the run's files | 0.18 s |
| 3a. `verify_shards.py` on the run folder | 86 problems, one per shard: "no tokenizer sha256 in header slots 3-10 (a shard written before R5; --allow-no-header-sha accepts it)" | 2.66 s |
| 3b. The same, `--allow-no-header-sha` | **0 problems** (86 shards) | 1.94 s |
| 4. `verify_shards.py` on the download, given the run's manifest | 241 problems, all missing files: 80 `.docs.parquet`, 80 `.quality_report.json`, 80 `.dump.md` and `cleaning_pipeline.json` | 0.69 s |

- **The download is checked with `SHA256SUMS`.** `verify_shards.py` needs the run's `pipeline_manifest.json`, which
  the download does not have. Given it, the checker still names the files the download leaves out (4).
- **`--allow-no-header-sha` is needed.** `sample-1pct` was written on 2 Dec, before R5 (#1349) put the tokenizer's
  sha256 in header slots 3–10, so those slots are zeros (3a). Shards written after #1349 are checked without the flag.

## Text for stage 1 of `combined_readme_v0.md`

For Release to add. Block A replaces the line "The local trial needs the sample folder of tokenizer sample v0. [text:
waiting for Data A, the command on the public small sample]". Block B replaces the **Check:** line.

**A.**

````
The local trial needs the sample folder of tokenizer sample v0. Its output on the small sample is `sample-1pct`
(#1226). The public download holds 80 shards from 36 packs, tokenised with p1536:

| Split | Shards | Documents | Tokens |
|---|---:|---:|---:|
| train | 44 | 11,086 | 10,216,600 |
| validation | 36 | 114 | 105,752 |

#1226 wrote 86 shards. The download leaves out the 6 shards of the two Nemotron-CC packs, `en-nemotroncc` and
`en-nemotroncc-synth`, because NVIDIA-gated data stays TSAI-only. Each shard comes as its `.bin`, `.idx.npy` and
`.json`, with `shards_manifest.json` and `SHA256SUMS`.
````

**B.**

````
**Check:** in the unzipped download,

```
shasum -a 256 -c SHA256SUMS
```

All 240 files print `OK` (Data A, 4 Dec 2026, 0.18 s on one laptop).

`verify_shards.py` also needs the run's `pipeline_manifest.json` and `cleaning_pipeline.json`, and each shard's
`.docs.parquet`, quality report and dump. The download has none of them, so it is checked with `SHA256SUMS`. Data A ran
the checker of main `2c58c890` on the run folder that the 80 shards come from:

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

`--allow-no-header-sha` is needed because `sample-1pct` was written on 2 Dec, before R5 (#1349) put the tokenizer's
sha256 in header slots 3–10. Without it the checker names each of the 86 shards. Shards written after #1349 are
checked without the flag.
````
