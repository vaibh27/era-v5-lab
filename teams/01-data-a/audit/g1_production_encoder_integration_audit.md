# G1 production encoder integration audit

**Integration status · GAP.** The checked-in streaming path still generates p1536 IDs. The shard runner rejects the dictionary-mode arguments described in the streaming handoff. **Production verification · BLOCKED.** The top-1M release artifacts and stage configuration were unavailable.

The CPU evidence was collected at upstream `3890f4fd`. This review refreshed the branch to upstream `1b91cfde`. The only intervening merge adds a post-training report. The code, configuration and tests covered by this audit are identical at both refs. The line references below apply to both. [Evidence base](https://github.com/theschoolofai/era-v5-lab/commit/3890f4fd1b052fd9cda0febce30831726970817f) · [Ref comparison](https://github.com/theschoolofai/era-v5-lab/compare/3890f4fd...1b91cfde) · [#1437](https://github.com/theschoolofai/era-v5-lab/pull/1437)

## Requirements

| Requirement | p1536 evidence | Production dictionary and encoder |
| --- | --- | --- |
| Cleaner v1.3 and run of record | **PASS.** The cleaner matches `5136c82d`. Both run-of-record files rehash to their recorded values. The synthetic worker used the pinned cleaner config with MinHash and a checksum-bound claim. | Reuse the pinned cleaner and config in the production fixture. [Config](../jobs/2026-12-04-corpus-v1-stream-v13/run_of_record/cfg/clean.json#L4) · [#1382](https://github.com/theschoolofai/era-v5-lab/pull/1382) · [#1385](https://github.com/theschoolofai/era-v5-lab/pull/1385) |
| Tokenizer and encoder artifacts | **PASS.** The tracked tokenizer JSON matches `e6b93a93`. Its release tests check the contiguous ID range and EOS. | **BLOCKED.** The requested dictionary `457fea39` and encoder v2 `f88045b1` are expected hash prefixes. Full digests, artifact bytes, release manifest and approved stage configuration were unavailable. The executable and decoder contracts also need confirmation. [p1536 release test](../../03-tokenizer/release/test_tokenizer_sha.py#L22) · [R7 handoff](../jobs/logs/2026-12-04-r7-streaming-provenance/README.md#L121) |
| Worker and writer invocation | **PASS.** The checked-in no-F2 stage passes p1536 to the runner. The writer calls `Tokenizer.encode_batch_fast`. | **GAP.** The runner requires `--tokenizer`. A CLI probe exited 2 and reported `--dictionary`, `--encoder`, `--threads` and `--special-end` as unrecognised. [No-F2 stage](../../02-data-b/pipeline/stages_fw2_part_nof2.json#L8) · [Runner CLI](../shards/run_shards.py#L343) · [Writer](../shards/shard_writer.py#L245) |
| Vocabulary and special IDs | **PASS.** The verifier scans all stored IDs against the p1536 bound of 131,072. Its contiguous reserved block starts at 130,725. | **GAP, narrowed by #1445.** #1445 adds `--special-end`, an explicit end for the reserved range. The writer now bounds IDs by `--vocab-size`, not by G6's 131,072, and the writer and verifier are tested with a 1,131,072-ID dictionary. A follow-up adds `--forced-rows`: the 12 forced rows at the end of the 1,131,084-ID layout must be ordinary IDs that encode back to themselves. Without the check, masked documents would be silently left out if the release marked those rows special. The production vocabulary and reserved bounds still come from the release. [Current spec](../shards/verify_shards.py#L99) · [Reserved IDs](../shards/verify_shards.py#L122) · [Payload scan](../shards/verify_shards.py#L256) |
| EOS and round trip | **PASS.** The writer appends one EOS (130,822) per kept document and rejects interior special IDs. It compares decoded text to normalised text. Strict verification re-encodes the first and last documents of each shard. | **BLOCKED.** Confirm the production EOS policy, normalisation, decoder parity and deterministic output with the released artifacts. [Document contract](../shards/shard_format_v1.md#L63) · [Writer checks](../shards/shard_writer.py#L248) · [Verifier](../shards/verify_shards.py#L264) |
| Header and shard manifests | **PASS.** The writer stamps the p1536 digest in v2 header slots 3 to 10 before hashing the whole binary. Strict verification checks the header, index and manifest. | **GAP.** Agree which digest identifies the token IDs in the existing header slot. Record the executable digest in provenance. [Shard format](../shards/shard_format_v1.md#L20) · [Writer](../shards/shard_writer.py#L382) · [Verifier](../shards/verify_shards.py#L202) · [#1349](https://github.com/theschoolofai/era-v5-lab/pull/1349) |
| Part and completion provenance | **PASS.** The synthetic worker recorded the raw claim, cleaner and config, p1536 identity, no-F2 mode, counts and script commit. | **GAP.** The worker aggregates existing manifest pins. It has no independent dictionary or executable pin and skips a part when a done marker exists. Reusing a store could skip an old p1536 completion. [Part manifest](../shards/provenance.py#L524) · [Done pins](../../02-data-b/pipeline/stream_v1.py#L782) · [Resume](../../02-data-b/pipeline/stream_v1.py#L1098) |
| G6 loader and trainer | **PASS.** G6's full shard reader accepted the synthetic p1536 shard. Existing coverage proves support for gapped six-digit shard IDs. | **BLOCKED.** A production fixture must carry the approved identity and special IDs. G6 needs the matching G4 byte table and trainer vocabulary. [G6 reader](../../06-performance/dataio/mixture/shards.py#L146) · [Byte-table check](../../06-performance/dataio/mixture/config.py#L300) · [#1411](https://github.com/theschoolofai/era-v5-lab/pull/1411) |
| Storage read-back | **PASS.** The synthetic worker verified local object sizes and checksums. The G2 suite exercised a stubbed S3 client. | **BLOCKED.** Live S3 read-back with the released production stage still needs evidence. The worker checks the returned checksum and size before it writes done. #1445 adds `s3_readback.py --store`, which reads back every object on each done marker's upload list and the marker itself. `part_invariants.py --store` checks each part's pins against its manifests and the approved run (tested through boto3 against moto). [S3 path](../../02-data-b/pipeline/stream_v1.py#L225) · [Publish ordering](../../02-data-b/pipeline/stream_v1.py#L1158) |

## Tested execution path

1. The G2 worker runs the configured stages and publishes the last stage's output. The current no-F2 path cleans a claimed part and passes the clean output and pinned p1536 JSON to `run_shards.py`. [Stage dispatch](../../02-data-b/pipeline/stream_v1.py#L674) · [Stages](../../02-data-b/pipeline/stages_fw2_part_nof2.json#L5) · [#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392)
2. The runner passes the tokenizer JSON and shard spec to the writer. The writer validates the clean result, config and claim before encoding. It retains MinHash signatures and writes a part manifest even for accepted parts that yield zero shards. [Runner dispatch](../shards/run_shards.py#L257) · [Writer provenance](../shards/shard_writer.py#L193) · [No-F2 checks](../shards/provenance.py#L450)
3. The writer emits little-endian `uint32` IDs, an `int64` document index and the shard manifest. The runner invokes strict verification using the same tokenizer contract and local input. The small test dictionary in the R7 tests is a Hugging Face JSON fixture passed through `--tokenizer`. [Shard format](../shards/shard_format_v1.md#L20) · [Verifier call](../shards/run_shards.py#L315) · [R7 fixture](../shards/tests/test_streaming_provenance.py#L55)
4. The worker reads back the uploads before publishing the done marker. The local dump remains available for strict verification and stays off the store. Global dedup and drop-list reconciliation follow publication. A manifest stamped in place then has a different hash from the one recorded at upload. [Worker flow](../../02-data-b/pipeline/stream_v1.py#L1158) · [Stamping](../shards/reconcile_drop_list.py#L139) · [#1383](https://github.com/theschoolofai/era-v5-lab/pull/1383) · [#1434](https://github.com/theschoolofai/era-v5-lab/pull/1434)

## Separate queue-validation follow-up

**GAP · G2, with G1 coverage.** Merged #1422 allocates adaptive blocks and forwards the queue fields to the shard stage. With `first_shard=32`, a missing `max_shards` forwarded `64` in a local argument probe. Explicit zero forwarded `0`, which disables the runner's cap. Require both fields and a positive `max_shards` before dispatching a block-aware worker stage. Keep this fix separate from encoder integration. [Queue allocation](../../02-data-b/pipeline/stream_v1.py#L437) · [Worker substitution](../../02-data-b/pipeline/stream_v1.py#L674) · [Runner CLI](../shards/run_shards.py#L352) · [#1422](https://github.com/theschoolofai/era-v5-lab/pull/1422)

The older duplicate-ID collision in #1405 predates #1422. Open #1427 has post-merge adaptive-block tests on `3890f4fd`. Open #1434 records a duplicate control and local read-back from an earlier #1422 head. These are separate pieces of numbering evidence. [#1405](https://github.com/theschoolofai/era-v5-lab/pull/1405) · [#1427](https://github.com/theschoolofai/era-v5-lab/pull/1427) · [#1434](https://github.com/theschoolofai/era-v5-lab/pull/1434)

## Proposed ownership

| Team | Handoff |
| --- | --- |
| **G1 Data A** | Connect the released backend to the writer and strict verifier. Carry verified artifact identities through shard and part provenance. Check ID bounds, EOS, round trip, row counts, rollover and zero-shard parts. [R7 handoff](../jobs/logs/2026-12-04-r7-streaming-provenance/README.md#L121) |
| **G2 Data B** | Integrate the approved stage configuration and bind upload and resume to the expected release identity. Verify authorised S3 read-back and track queue-validation separately. [Worker completion](../../02-data-b/pipeline/stream_v1.py#L782) |
| **G3 Tokenizer** | Check special IDs, normalisation, determinism and round trip independently. Provide expected token IDs and decoded bytes for a synthetic fixture. [Base release](https://github.com/theschoolofai/era-v5-lab/pull/1292) |
| **G4 KE2** | Provide the approved dictionary, encoder, full digests and stage contract. Confirm dictionary identity, vocabulary and special IDs. Supply matching model and byte tables. [R7 interface](../jobs/logs/2026-12-04-r7-streaming-provenance/README.md#L121) · [Table identity](../../04-ke2/src/ke2/tables.py#L82) |
| **G6 Performance** | Exercise the production fixture with the matching table and trainer vocabulary. Verify boundary IDs, document-start and EOS scoring, drop-list application and checkpoint resume. [Loader setup](../../06-performance/dataio/mixture/loader.py#L245) · [Batch targets](../../06-performance/dataio/mixture/loader.py#L785) · [#1435](https://github.com/theschoolofai/era-v5-lab/pull/1435) |

## CPU evidence

**786 passed and 1 skipped** across the existing test suites at `3890f4fd`. The skip was a CUDA-only loader test.

| Suite | Passed | Skipped |
| --- | ---: | ---: |
| G1 shard runner | 62 | 0 |
| G1 provenance, writer and verifier plus G3 tokenizer SHA | 200 | 0 |
| G1 clean claim and global dedup | 175 | 0 |
| G2 stream worker | 186 | 0 |
| G6 loader and mixture | 163 | 1 |

The synthetic smoke used a generated Parquet part and a checksum-bound claim. Strict verification and G6's full shard read passed. The local-store objects matched their read-back hashes and sizes. The header and done marker carried the p1536 digest.

Run from the repository root in Bash with the test dependencies installed. The evidence used Python 3.12.12, CPU Torch 2.13.0, NumPy 2.5.5, PyArrow 26.0.1 and tokenizers 0.23.3. The shard fixtures expect the pinned G6 baseline tokenizer in the local cache. Permit local loopback for the G2 HTTP fixtures and G6 distributed CPU tests.

```bash
export HF_HUB_OFFLINE=1
python -m pytest -q -rs -p no:cacheprovider \
  teams/01-data-a/shards/tests/test_run_shards.py
python -m pytest -q -rs -p no:cacheprovider \
  teams/01-data-a/shards/tests/test_{streaming_provenance,shard_provenance,shard_writer,verify_shards}.py \
  teams/03-tokenizer/release/test_tokenizer_sha.py
python -m pytest -q -rs -p no:cacheprovider \
  teams/01-data-a/pipeline/tests/test_clean_job.py \
  teams/01-data-a/dedup/tests/test_global_dedup.py
python -m pytest -q -rs -p no:cacheprovider \
  teams/02-data-b/pipeline/test_stream_v1.py
python -m pytest -q -rs -p no:cacheprovider \
  teams/06-performance/correctness/test_loader.py \
  teams/06-performance/correctness/test_mixture_*.py
python teams/03-tokenizer/release/verify_release.py teams/03-tokenizer/release/tokenizer.json
```

The standalone p1536 release verifier also passed. Its optional Transformers check was skipped separately from the pytest count.

| Rehashed file | SHA-256 |
| --- | --- |
| `teams/01-data-a/spec_v1_3/clean.py` | `5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a` |
| `teams/03-tokenizer/release/tokenizer.json` | `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` |
| Run-of-record `cfg/clean.json` | `fe9534f145f5ea4584459fa3dbfce8ec08c68dec2dae966666b4607a32d0b32d` |
| Run-of-record `pipeline_manifest.json` | `1fc6f5304065dd2423eeb94f5c03a3403ceb2741cb0e7990a03021c7e766ec8c` |
