# T01 R7 follow-up: a no-F2 mode for the streaming shards stage (4 Dec 2026)

TSAI's decision: the production data run has no benchmark check (F2) for now. Its steps are clean, tokenize, shard and
upload. The streaming provenance of #1373 required each part's `.f2.json` and the pinned F2 set, so this adds a "no F2"
mode.

| TSAI's point | Change |
|---|---|
| 1. `--no-f2` in `shard_writer.py` and `run_shards.py`; `--input` is the clean job's output | Both take `--no-f2`. `run_shards.py --input <clean out>` shards `<clean out>/<split>/<pack>/<part>.parquet`, with the clean job's `job_summary.json` in `<clean out>`. |
| 2. Provenance records F2 as "not run by decision", with an empty set sha and no F2 report; the part must equal the clean output; streaming only; a folder never mixes the modes | `provenance.load(..., no_f2=True)`. **Part manifest** `f2`: `{"status": "not run by decision", "set_sha256": "", "report_sha256": null, "dropped_by_f2": null}`. **`cleaning_pipeline.json`**: `f2_set_sha256: ""` and `f2: "not run by decision"`. **The part must equal the clean output**: its sha256 must be the clean job's `output_sha256`, with the same rows. **No F2 report** may sit next to the part. **Under `<run>/final`** (full chain), `--no-f2` is refused. **The mode** is in `shards_summary.json` settings as `"f2": "not run by decision"` or `"run"`; a summary written before this is read as `"run"`. A rerun into the same `--out` in the other mode is refused. |
| 3. Verify reads the mode from the settings; a no-F2 shard names an empty decontam set | `verify_shards.py` reads `settings.f2`. In a no-F2 folder every shard's `decontam_set_sha256` must be `""`. In an F2 folder it must be the pinned set, so an empty one is also refused. `run_shards.py`'s own check passes the same. |
| 4. Tests | 9 new tests in `shards/tests/test_streaming_provenance.py` (below); 59 in that file in all. |

The F2 path is unchanged, apart from shared helpers (`_clean_job`, `_clean_record`) that both paths now call. All 50
earlier R7 tests pass unchanged.

The 8 new tests:
- the no-F2 part is sharded from the clean output, with F2 recorded as not run;
- **the old path with F2 still passes** and records `"f2": "run"`;
- the part must be the clean job's output;
- an F2 report next to the part is refused;
- **no-F2 outside streaming is refused**, both in `provenance.load` and in `run_shards`, where nothing is written;
- **a folder never mixes the two modes**, in both orders;
- verify needs an empty decontam set and reads the mode from the settings;
- an F2 folder refuses a shard with an empty decontam set;
- a part cleaned with `--claim` (#1385) and sharded with `--no-f2` records its claim, and a claim that does not match is refused.

**Real part, fresh on main** (`64e4cfd3`, after #1390's `part_signature/3`), cleaner v1.3 `5136c82d` with MinHash
on. The part is `train/code-go/part-00000` of the local sample v0 subset. The exact commands and the last lines of their
output are in [`run.txt`](run.txt); the R7 test run is in [`tests.txt`](tests.txt). Windows laptop, CPU.

| Step | Wall time | Result |
|---|---:|---|
| `clean_job.py --config <run>/cfg/clean.json --only <part>` | 5.8 s | 300 rows in, 276 out, 0 errors; 8 signature files |
| `run_shards.py --input <clean out> --manifest <run>/pipeline_manifest.json --no-f2 …` | 12.2 s (6.4 s for the part's writer) | 1 shard, 276 docs, 246,491 tokens; `verified: true`; settings `"f2": "not run by decision"`; part sha256 = the clean job's `output_sha256`; `decontam_set_sha256: ""`; 8 signature files kept |
| `verify_shards.py --out <shards> --final <clean out> …` (mode read from the settings) | 2.1 s | 0 problems |

**KE2** said it has a working version and will post its diff. This is Team 1's own implementation. If KE2's diff
differs, the two will be reconciled on this PR.
