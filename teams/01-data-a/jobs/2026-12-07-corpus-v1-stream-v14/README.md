# Corpus v1, streamed parts under cleaner v1.4: the run of record (7 Dec 2026)

`run_of_record/` is what a v1.4 stream run names as `<RUN>` (`teams/02-data-b/pipeline/stages_top1m_v14.json`, `start_workers.sh` default):

- `cfg/clean.json`: the clean stage's settings, the v1.3 run of record's (`2026-12-04-corpus-v1-stream-v13`) with the cleaner moved to `teams/01-data-a/spec_v1_4/clean.py`, sha256 `5589d8f43a147443217f4fc0eb866cbafa01f2ca23fe3fd38747c7ec13fd68d9` (the pin of `pins_v1.json`). MinHash stays on.
- `pipeline_manifest.json`: the record `run_shards.py --no-f2` reads for streamed parts (`provenance.load_streamed`: the tool, no failed check, no overlap, dedup or apply stage). It is not a run of documents: `stages` and `checks` are empty and nothing was cleaned to make it. It names the pins of the run: cleaner `5589d8f4`, tokenizer (p1536) `e6b93a93`, dictionary `12940dda`, encoder `f88045b1`.

The shards stage reads `teams/01-data-a/shards/pack_table.json` (76 packs), not the v1.3 inputs' 38. A store holds one pinned configuration: a v1.4 run needs a new store (v1.3 parts are another store). `test_pack_stages.py` checks that the cleaner pin, `cfg/clean.json`, the manifest and `pins_v1.json` agree and that `provenance.streaming_record` accepts the config.
