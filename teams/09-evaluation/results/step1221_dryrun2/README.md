# Gate A recheck on dry run 2, step 1,221 (`dryrun2-1234`)

Team 9 (Evaluation), 3 Dec 2026.

TSAI shared the step-1,221 checkpoint with Team 9 on 3 Dec to recheck Gate A (#1171). This is the check that
[`../go_no_go_holds.md`](../go_no_go_holds.md) names under "What turns a go into a hold".

The same recheck with `val_bpb.py`, and the Tier A/B scores, are in [`../dryrun2_step1221`](../dryrun2_step1221)
(#1280, merged on 3 Dec). This folder adds the second scorer, `verify_bpb_scorer.py`, run separately on another
machine. The two scorers give the same pooled, group and slice numbers to six decimals.

**Result: PASS. Gate A stays go.** Team 9's independent scorer and the trainer agree on the step-1,221 weights:
pooled difference 0.000081 (limit ±0.001), largest group difference 0.000101 (limit ±0.002), scored tokens and UTF-8
bytes equal.

| bpb | Team 9 (CPU, fp32) | Trainer (GPU, bf16) | Difference | Limit | |
|---|---:|---:|---:|---:|---|
| pooled | 2.056005 | 2.056087 | −0.000081 | ±0.001 | ok |
| three-group | 2.377746 | 2.377783 | −0.000037 | ±0.002 | ok |
| English | 1.768646 | 1.768698 | −0.000052 | ±0.002 | ok |
| code | 3.407382 | 3.407342 | +0.000041 | ±0.002 | ok |
| Indic mean | 1.957210 | 1.957311 | −0.000101 | ±0.002 | ok |

All 15 slices are within ±0.002 (largest 0.000205, `or`). Scored tokens 549,042 and UTF-8 bytes 3,775,551 are equal.
All 1,059 documents are NFC. Full table: [`logs/compare_step1221_bpb.md`](logs/compare_step1221_bpb.md).

## Checks on the file before scoring

| Check | Result | Where |
|---|---|---|
| sha256 of `checkpoint.pt`, `manifest.json`, `summary.json` against TSAI's `sha256.txt` | 3 of 3 OK (`checkpoint.pt` `03378a4e11c21182…`) | [`logs/sha256_check.txt`](logs/sha256_check.txt) |
| Weights hash (Team 5's `model_hash` of the state dict) against `summary.json` `final_model_sha256` | equal, `8d1600b2…eb47` | [`logs/load_check.txt`](logs/load_check.txt), `bpb_proof.json` |
| Step in the file | 1221, run id `dryrun2-1234` | same |
| Team 5 source files against the run's manifest | 16 of 16 hashes equal at commit `85b4f529` | manifest `sources` |
| Resolved `dryrun2.yaml` model config against manifest `config.model` | equal | [`logs/load_check.txt`](logs/load_check.txt) |
| Tokenizer, byte table, held-out file | `e6b93a93…`, `e19a6cae…`, `21c6e4b2…`, as in the manifest | `bpb_proof.json` `provenance` |
| `torch.load(weights_only=True)` | loads once NumPy array types are allowed (the file also holds random-generator states) | [`load_check.py`](load_check.py) |

## How it was scored

- Scorer: [`../../harness_lab/verify_bpb_scorer.py`](../../harness_lab/verify_bpb_scorer.py) from main `8d8c6683`
  (#1078, #1148). It recomputes bpb from the definition in `metric_v1.md` and imports nothing from Team 5's
  `evaluation.py`.
- Team 5 code: commit `85b4f529`, the commit whose files match the run's manifest. Main's `model.py` has changed since.
- Device: a laptop CPU, float32, torch 2.13.0. 609 s, peak memory 12.3 GB.

```bash
# a tree with Team 5's code of the run and Team 9's scorer from main
git archive 85b4f529 teams/03-tokenizer teams/04-ke2 teams/05-architecture | tar -x -C $T
cp -R teams/09-evaluation/harness_lab $T/teams/09-evaluation/
# $RUN holds TSAI's checkpoint.pt and summary.json, and metrics.jsonl from teams/05-architecture/results/dryrun2-1234
python teams/09-evaluation/results/step1221_dryrun2/load_check.py $RUN $T
python $T/teams/09-evaluation/harness_lab/verify_bpb_scorer.py --run $RUN \
  --config $T/teams/05-architecture/configs/arms/dryrun2.yaml --tokenizer tokenizer.json \
  --table $T/teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --out bpb_proof.json
python3 teams/09-evaluation/results/step1221_dryrun2/compare_step1221_bpb.py \
  teams/09-evaluation/results/step1221_dryrun2/bpb_proof.json teams/05-architecture/results/dryrun2-1234/metrics.jsonl
python -m pytest teams/09-evaluation/results/step1221_dryrun2/test_compare_step1221_bpb.py -q   # 5 passed
```

## Differences from the reference check, and limits

- **`verify_bpb_scorer.py` itself exits 1.** Besides the Gate A limits it applies its own 1e-6 relative check, meant for
  a trainer and a scorer on the same device. Here the relative difference is 3.9e-05, so `bpb_proof.json` has
  `"match": false` while `groups_match`, `step_match` and `weights_match` are true. The Gate A limits are the rule in
  `go_no_go_holds.md`; `compare_step1221_bpb.py` applies them and passes.
- **Different device and precision.** The trainer scored on a GPU in bf16; this score is CPU float32. The difference
  (−0.000081 pooled) is the same size as the step-0 rebuild's (−0.000082, #1249), also CPU fp32 against GPU bf16.
- **Two scorers of three.** The short-run proof used `rollout_scorer.py`, `val_bpb.py` and the independent check.
  Only the independent check ran here; the `val_bpb.py` run is #1280's. `rollout_scorer.py` has not been run on these
  weights (row D6): it needs MILU in the mini-benchmark cache, a gated dataset this laptop does not have.
- **Per-slice counts.** The proof file holds pooled counts only, so per-slice token and byte counts are not compared
  here. #1280's `val_bpb.py` run compares them: equal on all 15 slices.

## Open rows this does not fill

Rows in `lab5_evidence.md` that still need the step-1,221 weights and a GPU or a staged eval cache: T2 (bpb on the
corpus-v1 validation shards, 37.4M tokens), D2 (the loop with Team 12), D6 (one `rollout_scorer.py` run) and the
#1016 job. #1280 has the Tier A/B scores for L7 (our row in the peer table).

## Files

| File | What |
|---|---|
| `bpb_proof.json` | Output of `verify_bpb_scorer.py` (local paths removed, devices added) |
| `compare_step1221_bpb.py`, `test_compare_step1221_bpb.py` | Gate A limits applied to the proof file and the trainer's row; 5 tests |
| `load_check.py` | Safe load of `checkpoint.pt`, weights hash, config against the manifest |
| `logs/` | sha256 check, load check, scorer output, comparison table |

The checkpoint (1.46 GB) is not committed; its hashes above identify it.
