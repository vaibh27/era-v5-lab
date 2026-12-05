# G10-14: held-out token loss per pack on the sample-1pct validation shards, `dryrun2-1234` (4 Dec 2026)

The GPU run that #1336 (G10-14) marks as "needs GPU run". Code: `eval/sample1pct_heldout_loss.py` at #1336 head
`39d6cacb`; its 6 CPU tests pass on that head. Hardware: one 16 GB CUDA GPU. No result here depends on code outside #1336
and `rl-loop/team5_adapter.py`.

## Inputs

| Input | Check |
|---|---|
| sample-1pct (p1536) | zip sha256 `59fa869f…` (TSAI, 3 Dec); 240 of 240 entries of its `SHA256SUMS` OK; the 36 validation shards |
| `dryrun2-1234` | READY `g5_delivery` bundle, built as in `results/r1_benchmark_20261203.md` ("R1 on our checkpoint"): Team 5 code at `85b4f529`, tokenizer `e6b93a93…`, KE2 table `e19a6cae…`, probe NLL 6.610155 on 32 targets, weights `8d1600b2…` |

## Command and output

```bash
python teams/10-post-training/eval/sample1pct_heldout_loss.py --sample-dir <unzipped sample-1pct-p1536-v1> \
    --adapter-config adapter.yaml --device cuda --model-label dryrun2-1234 --out <dir>
# {"packs": 36, "docs": 114, "scored_tokens": 105638, "token_weighted_mean_nll": 8.191734303420422, "pack_averaged_mean_nll": 10.285691785504286}
```

Wall time 5:09 including the bundle build; peak host memory 3.1 GB. Per pack: `heldout_loss.md` and `heldout_loss.json`.

## Readout

| domain | scored tokens | token-weighted mean NLL (nats per token) |
|---|---:|---:|
| english | 18,636 | 5.874 |
| math | 8,029 | 5.949 |
| code-adjacent | 11,431 | 7.586 |
| code | 47,259 | 9.244 |
| indic (22 packs) | 12,917 | 11.877 |

- **Indic is at or above a uniform guess.** A uniform guess over the 131,072-token vocabulary scores ln(131072) = 11.78
  nats per token. The Indic token-weighted mean is 11.88, and 11 of the 22 Indic packs are above 11.78: the model puts
  confident probability on wrong tokens there. English and math are near 5.9.
- 19 of the 22 Indic packs hold under 1,000 scored tokens (flagged as small samples in `heldout_loss.md`), so a
  per-language reading is noisy; the Indic total is 12,917 tokens.
- Open question (not answered here): is this the expected state of a 1,221-step pretrained-only checkpoint with a small
  Indic share, or does the main-head loss (`Bundle.token_nll`) differ from the head the model scores Indic with? Team 5
  and Team 4 can say.

## Not done

- The production checkpoint: **needs GPU run** after the 5 Dec briefing, with the same command and its adapter config.
