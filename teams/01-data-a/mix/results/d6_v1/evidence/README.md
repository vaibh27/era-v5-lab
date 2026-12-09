# Leak and contamination checks of the D6 proxy shard set

These checks answer point 3 of the review on #1046. They cover the exact shards the 16 proxy runs trained and were evaluated on: run `d6-sample33-noh3`, 73 shards (40 train, 33 validation), `shards_summary.json` sha256 `3fdc822a…`, tokenizer p1536 `e6b93a93…`.

- **Tools:** Team 1's and Team 9's tools at main `b270a4f2`, run unchanged on a local machine on 30 Nov 2026.
- **Outputs:** ids, counts and hashes only, never text.

**Same shards as the 16 runs.** The 40 train shards give `e4dc2639…`: the sha256 of the sorted `<shard_id> <manifest sha256>` lines, as `train_proxy.py` computes it. That is the `train_shard_set_sha256` of all 16 `runs/*/s*/run_manifest.json`. The D6 eval did not record hashes of the validation shards. The 33 here match every run's `h2_summary.json` in packs, docs and tokens (H2 counts tokens without the EOS).

| check | tool (sha256) | checked | result |
|---|---|---|---|
| B4 leak, validation vs train | `teams/01-data-a/shards/leak_check.py` (`d7168d62…`) | 10,219 validation docs against 1,012,619 train docs | **passed:** 0 leaking pairs at every level (doc_id, tokens, H1 key); 0 hash collisions |
| shard integrity | `teams/01-data-a/shards/verify_shards.py` (`f3ad0571…`) | 73 shards | 0 problems |
| F2, Team 9 fingerprints v2 (`2826a3b8…`, full set) | `teams/09-evaluation/decontam/check_shards.py` (`8eff72aa…`), which decodes each shard (`decode_shard.py`) and runs `decontam_check.py` (`62a269a2…`) unchanged | all 1,022,838 docs, 896,460,321 tokens, decoded from the shards (the text the model sees) | **0 flagged** in train and in validation |
| canaries | `canary_scan.py` (`93855897…`), same run | 1,022,838 docs, 4 canaries | **0 hits** |
| H1 eval set (`heldout_v1`) | `heldout_v1_exact_check.py` (this folder) | 1,059 `heldout_v1` docs against all 1,022,838 decoded docs | **0 exact matches** in train and validation |

**Notes**
- **The H1 set is covered by F2 too.** Fingerprints v2 include `heldout_g5_v1`, built from `heldout_v1.jsonl` (sha256 `21c6e4b2…`, the file in every run's `h1_summary.json`).
  - Run on that file, `decontam_check.py` flags all 1,059 docs, each by its own item, so those fingerprints are live.
  - The 0 above therefore also means no shard document shares a 13-word n-gram with a `heldout_v1` item. `heldout_g5_v1` fingerprints every item as prose, code included, so n is 13 for all.
  - The match is on Team 9's normalised words. N-grams that are at least half licence text or other listed boilerplate are not stored. The 7 items shorter than 13 words are matched as whole texts.
- **F2 had already run once, before sharding.** The pipeline applied F2 to the cleaned text with the same set and left out 1,174 docs (`pipeline_manifest.json`). This second check runs on the shards themselves.
- **Exact-match key:** sha256 of the NFC text with whitespace collapsed.

**Files**
- `evidence_summary.json`: all of the above in one file.
- `b4_leak_summary.json`: leak_check's own summary. Its `leaks.csv` has no rows.
- `f2_canary_by_shard.md`: per shard: payload sha256, docs, tokens, flags, canary hits.
- `heldout_v1_exact_check.json`, `heldout_v1_exact_check.py`: the exact check.

**Commands**, from the repo root at `b270a4f2`, with `S` the shard folder and `T` the p1536 `tokenizer.json`:

```
python -I teams/01-data-a/shards/leak_check.py --train $S --validation $S --tokenizer $T --out <out>/b4 --workers 8
python -I teams/01-data-a/shards/verify_shards.py --out $S --manifest <run>/pipeline_manifest.json --tokenizer $T --pack-table <run inputs>/pack_metadata.json
python -s teams/09-evaluation/decontam/check_shards.py $S --tokenizer $T --work <work> --jobs 10 --keep-text
python -s teams/09-evaluation/decontam/decontam_check.py teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --id-field id --max-items 1 > <out>/positive_control_flags.jsonl
python -I teams/01-data-a/mix/results/d6_v1/evidence/heldout_v1_exact_check.py teams/05-architecture/heldout_v1/data/heldout_v1.jsonl <work>/text <out>/heldout_v1_exact_check.json
```

The last script is this folder's copy, byte-identical to the one that ran (its docstring still uses its working name).

## H3 was skipped in this build

H3 is the cross-language level of Team 1's dedup (`teams/01-data-a/dedup/h3.py`):
- **What it compares:** LaBSE retrieval on the first 4 sentences of each document, then sentence alignment. A pair counts when aligned sentences / sentences of the shorter doc ≥ 0.6, at cosine ≥ 0.7.
- **Packs:** `ind-hi-fw2`, `ind-sa-fw2` and `en-fineweb-edu`.
- **What it removes:** only a train document that is a translation of a held-out document. In production that is hi-en only, by TSAI's ruling; sa-en and sa-hi are report-only.

**Why this build has no H3 stage.**
- The first build (`d6-sample33`) ran H3 on a local GPU and stopped at its 180-minute limit while still encoding the English train documents: 69,994 heads encoded, 71,402 English train rows read. It had not reached the English held-out part or the Hindi and Sanskrit packs, so it compared nothing, and `h3.py` marks such a run as not to be used.
- The rebuild `d6-sample33-noh3` skips it: its run config lists the stages clean, overlap, dedup, f2, ledger, shards and reconcile, with no h3. The first build's config, which follows production, has an h3 stage between overlap and dedup with hi-en removal on.

**What this means.** The shards may keep a train document of `ind-hi-fw2` or `en-fineweb-edu` that translates a held-out document of the other pack. That covers 13,773 Hindi and 71,190 English train docs (8.99M and 70.68M train tokens).

H3 removes only train docs that translate Team 1's held-out docs, which are the validation shards here (131 of `ind-hi-fw2`, 725 of `en-fineweb-edu`). So a kept pair could affect only the H2 scores of these two packs, not H1.

The count H3 would remove is unknown without running LaBSE. Earlier H3 runs on earlier cleanings of the same sample found no qualifying pair with a held-out document:
- E5b (the H3 stage of TSAI's 38-pack rehearsal, 19 Nov): all 91,559 docs of these three packs, on CUDA, 0 qualifying pairs.
- E5c (23 Nov, 10 packs): 417,176 docs, 5 qualifying pairs, all train ↔ train, none with a held-out document.

So the number is likely 0, but it is not shown for this build.

H3 compares languages; it does not check benchmarks. The F2 and B4 results above do not depend on it.
