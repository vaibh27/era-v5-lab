# Top-1M worker bundle (KE2, 4 Dec 2026)

What this folder tree is: the code a streaming worker runs for the top-1M tokenizer, a trimmed copy of the lab repository (teams/01-data-a, teams/02-data-b/pipeline, teams/06-performance/dataio, teams/09-evaluation/decontam and fingerprints v3.2) plus Team 1's run of record
(`teams/01-data-a/jobs/2026-12-04-corpus-v1-stream-v13/run_of_record`). Every command runs from the root of the unpacked tree (the folder that holds `teams/`).

## Worker host
- Linux x86-64, glibc 2.34 or newer (Ubuntu 22.04+, Amazon Linux 2023). The encoder binary does not run on macOS.
- Python 3.12 with the pinned packages of `teams/01-data-a/pipeline/requirements_worker_top1m.txt` (`python3 -m pip install -r` that file; torch is the CPU wheel): numpy, pyarrow, scipy, pandas, pygments, ftfy, tree-sitter, tree-sitter-language-pack, torch, tokenizers, zstandard.
  (`shard_writer` imports torch through dataio; the cleaner v1.3 needs ftfy and the two tree-sitter packages, its MinHash stage needs pandas and pygments, the global dedup and the reconcile step need scipy. A clean install on 4 Dec found pandas, pygments and scipy missing from the first list.)
- The worker folders must be below `./out/` of this tree: `clean_job.py` refuses any other output folder.
- Store size: it depends on the run of record's `"minhash"`. Measured on one Hindi piece with MinHash on: 86.8 MB for 2.64M tokens, about 33 bytes per token (the shard .bin 4 bytes, the MinHash signature files about 27, the docs table and index the rest). With MinHash off, as in the v1.4 run (#1582: no signature files), plan about 6 bytes per token: the same measurement without the signature files, not a separate run. With MinHash on, the signature files stay in the store with their part: the sharded global dedup (gate 22) reads them, and they are deleted only after the global dedup has run and been verified.
- Calling `stream_v1.py run` from an unpacked bundle: it needs `--worker-class shared`, a store path under `corpus/shared/`, and `--script-commit <40 hex>` (the bundle has no .git).

## Files that are fetched, not in this bundle (sha256 pinned in `teams/01-data-a/pipeline/worker_bootstrap_top1m.sh`)
- the dictionary archive `top1m-v5p-top1m-indic3-forced6-2026-12-06.tar.gz`: 6a97af187e332ba5f6a24a97c372bf62fc88524001cac106c6ee3d6a0de00714 (dictionary_sha256 12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584)
- the encoder `supertok_enc` (v2, decode round-trip check): f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44

- the plain byte table folder of the dictionary (`byte_table_lengths.u8`, `byte_table_bytes.bin`, `byte_table_offsets.u32`, `byte_table.sha256`; #1510), as a `.tar.gz` at `BYTE_TABLE_URI`. Its pin is the sha256 of its `byte_table.sha256` (`BYTE_TABLE_SHA256`; the pair for the dictionary is in `teams/06-performance/configs/mixture/byte_table_pins.json`, for indic3 `5e8ba010…`). `worker_bootstrap_top1m.sh` unpacks it to `$DEST/byte_table` and checks the pin and the three files; the shards stage gets `--byte-table <folder> --byte-table-sha256 <pin>` (both required, no defaults).

## Start
1. `teams/01-data-a/pipeline/worker_bootstrap_top1m.sh` (fetch, verify, golden check, index warm-up; needs DICT_URI and ENC_URI).
2. `teams/02-data-b/pipeline/start_workers.sh` (env: QUEUE STORE WORK_ROOT STAGES_TEMPLATE VERIFY_SAMPLE DICT_DIR ENCODER DATASET_VERSION BYTE_TABLE_DIR BYTE_TABLE_SHA256; RUN and DICTIONARY_SHA256 default to the run of record and the frozen dictionary; WORK_ROOT must be below out/).
3. The stage template is `teams/02-data-b/pipeline/stages_top1m.json`: clean (`--claim {claim}`), shards (`--no-f2 --rt-check`; no F2 by decision). Its last stage, keep_sample, keeps one cleaned part per pack (the first part by id) for verify_shards.py --final after the stream (TSAI on #1546): make the sample once from the queue before starting, `python3 -I teams/01-data-a/pipeline/verify_sample.py plan --queue $QUEUE --out FILE`, and pass it as VERIFY_SAMPLE. The queue must come from this `stream_v1.py` (entries carry pack, split and claim_file) and have ONE file per part (`--part-bytes 0`, the default).
