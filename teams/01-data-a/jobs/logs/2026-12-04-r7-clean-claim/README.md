# T01 R7: clean_job.py --claim, speed and test logs (4 Dec)

One laptop, CPU, Python 3.12.10, pyarrow 23.0.1, ftfy 6.3.1, tree-sitter 0.26.0, tree-sitter-language-pack 1.22.1.

| File | What |
|---|---|
| `tests.txt` | the two test commands and their last lines |
| `claim_timing.py` | the timing run: one sample-1pct part through cleaner v1.3 with `pipeline/clean.json`, three ways |
| `claim_timing.json` | its output |
| `claim_chain.py` | the rest of the streamed chain on run C's part: F2, the shards stage in streaming mode, `verify_shards.py --final` |
| `claim_chain.json` | its output |

Command, from the repository root (it writes below `out/r7-claim-timing/`):

```
python3 teams/01-data-a/jobs/logs/2026-12-04-r7-clean-claim/claim_timing.py <sample_1pct folder> train/en-dclm/part-00000.parquet
```

It times three runs:
- A: `--only train/en-dclm/part-00000.parquet`, from the manifest;
- B: `--claim` for the same part;
- C: `--claim` for the same bytes under `train/en-dclm/part-99999.parquet`, a name that is not in the manifest, alone in a download folder.

| Run | scope | Job wall | Rows in → out | Cleaned sha256 | Signature files |
|---|---|---|---|---|---|
| A | partial (--only) | 2.455 s | 462 → 452 | `e3b74cb5bc79…` | 6 |
| B | streaming (claim) | 2.332 s | 462 → 452 | `e3b74cb5bc79…` | 6 |
| C | streaming (claim) | 2.292 s | 462 → 452 | `e3b74cb5bc79…` | 6 |

All three clean to the same bytes, and every job summary's `config_sha256` is the config file's. The file is the same in both modes and unchanged after the runs. The claim mode reads no manifest, so it does no more work than a `--only` run.

Then `python3 teams/01-data-a/jobs/logs/2026-12-04-r7-clean-claim/claim_chain.py` takes run C's part (`part-99999`, not in the manifest) through the rest of the chain. The run folder's `pipeline_manifest.json` records the clean stage only, and the tokenizer is `teams/03-tokenizer/release/tokenizer.json` (p1536).

| Stage | Result | Wall |
|---|---|---|
| `f2_part.py` (set `6d579bdf…`) | 452 rows, 0 errors | 10.8 s |
| `run_shards.py`, provenance `streaming` | 1 shard written, `verified: true` | 5.9 s |
| `verify_shards.py --final` | 0 problems | 1.0 s |

The part manifest records:
- `clean.scope` "streaming (claim)", with the claim;
- `config_sha256` = the config file's;
- the raw sha256 = the claim's;
- the 7 signature files;
- the drop list, deferred.

Sync check: not applicable on CPU. `clean_job.py` and `provenance.py` import no torch. TODO on CUDA.
