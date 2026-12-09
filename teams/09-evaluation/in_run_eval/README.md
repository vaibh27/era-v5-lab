# In-run evaluation (production readiness R1)

`in_run_eval.py`: the trainer calls it every N steps on a checkpoint; it scores bits per byte in under 10 minutes and appends one row to the
run's metrics stream (`metrics.jsonl`). It uses the review repo's own functions without change
([era-v5-review-team-09](https://github.com/theschoolofai/era-v5-review-team-09)): `v5/eval/metric_v1.py::metric_v1` for the number (#971: pooled
bits over pooled raw bytes on the corpus-v1 validation split, per lane) and `v5/eval/eval_hooks.py::model_score_fn` for the `score_fn`.

```python
from in_run_eval import maybe_run
from v5.eval.eval_hooks import model_score_fn

# in the training loop, after each optimizer step (model size, window and lanes are inputs, not constants).
# window = the run's sequence length, batch = windows per score_fn call: both required, no default (TSAI's rule, 6 Dec)
maybe_run(step, every_n=500, score_fn=model_score_fn(model, device, autocast=torch.bfloat16), stream=run_dir / "metrics.jsonl",
          window=seq_len, batch=eval_batch)
```

One checkpoint from the command line (`factory(checkpoint, device)` returns the `score_fn`):

```bash
python teams/09-evaluation/in_run_eval/in_run_eval.py --stream <run>/metrics.jsonl --step 1221 --checkpoint <checkpoint.pt> \
    --factory <module>:<function> --device cuda --window <sequence length> --batch <windows per call>
```

| Point | How |
|---|---|
| Under 10 minutes | `--budget-s` (default 540 s). The cap on documents per validation shard is set once from a timed probe of 4 documents per shard (it fills 70% of the budget left) and kept in `in_run_eval_state.json` next to the stream. Every evaluation scores the same first documents, so the steps compare. `--max-docs-per-shard` fixes the cap. |
| Out of time | The pass stops between two score batches and writes a failed row (`inrun/timeout` 1). A probed cap is halved for the next evaluation; a fixed cap is left alone. |
| Never stops the trainer | An error, a timeout or a non-finite number writes a row with `inrun/ok` 0 and a line on stderr, then returns. NaN is never written: Team 8's `alarms.py` stops the run on a non-finite metric. |
| Restarts | A step that already has a scored row (`inrun/ok` 1, read from the last 4 MB of the stream) is skipped, so a replayed step does not add a row. A half-written last line gets its newline first, so the new row is a line of its own. |
| Row | `step`, `wall_time`, `validation_bpb` (pooled; the key Team 8's val_regression alarm reads), `inrun/bpb/<lane>`, `inrun/ok`, `inrun/seconds`, `inrun/docs`, `inrun/tokens`, `inrun/bytes`, `inrun/docs_per_shard_cap`, `inrun/window`, `inrun/batch`; a failed row has `inrun/ok` 0 and `inrun/timeout`. All values are numbers. |
| Stage values | `window` (the run's sequence length) and `batch` (windows per `score_fn` call) have no default (TSAI's rule, 6 Dec). `maybe_run` checks them on every call, before its step test, so a trainer that leaves one out stops at its first call. Every row records the two values it used. |

Test (CPU, no model, no benchmark data; the stand-in model is uniform over the vocabulary, so the expected bits per byte is computed by hand):

```bash
python -m pytest -q teams/09-evaluation/in_run_eval/tests
# also against the review repo's real metric_v1.py:
V5_REVIEW_REPO=<checkout of era-v5-review-team-09> python -m pytest -q -rs teams/09-evaluation/in_run_eval/tests
```

**Needs GPU run:** the end-to-end run with the V5 model (`model_score_fn` on a real checkpoint) and its time against the 10-minute limit. The V5 model
code is not in this repository.

## `lab_factory.py`: the dry run 2 model as the `--factory` (from a comment on #1370)

`eval_hooks.model_score_fn` needs the V5 production model, which is not in this repository. `lab_factory.py` is the stand-in for the
dry run 2 checkpoint (Team 5's week2 `LanguageModel`): it loads the model with `val_bpb.py`'s own loader (#1051, rule switch #1379), checks the
weights hash when `WEIGHTS_SHA256` is set, and scores the way Team 5's `evaluate()` does (bf16 autocast on CUDA, float32 on CPU). It needs
`MODEL_CONFIG` (the run's `manifest.json`) and `TOKENIZER` (the frozen p1536 `tokenizer.json`) in the environment. The checkpoint name
`random-init` builds the model untrained, for a CPU check.

```bash
MODEL_CONFIG=<manifest.json> TOKENIZER=<tokenizer.json> WEIGHTS_SHA256=<sha256 of checkpoint.pt> \
python teams/09-evaluation/in_run_eval/in_run_eval.py --stream <metrics.jsonl> --step 1221 --checkpoint <checkpoint.pt> \
    --factory lab_factory:score_fn_for --device cuda --window 2048 --batch 16
```

`--window 2048 --batch 16` are dry run 2's values (its `block_size` is 2048); the measurement below used them.

Another dictionary comes from the environment too (unset: p1536 and its table in this repo, as above): `TOKENIZER_SHA256`
(its `tokenizer.json`'s sha256) and `BYTE_TABLE` (Team 4's `.npz`, or the final dictionary's plain byte table folder, #1510).
A folder also needs `DUPLICATE_ROWS` (its `duplicate_rows.tsv`) and `POS_DIM` (the model's `ke_max_pos`); Team 5's Artifacts
reads it (#1528). Test: `harness_lab/tests/test_scorers_plain_folder.py::test_lab_factory_reads_the_dictionary_from_the_environment`.

On the dry run 2 checkpoint (step 1,221) a Team 9 member measured 272.7 s of the 540 s budget on one consumer GPU, and `validation_bpb` equal to
`val_bpb.py --rule production` on the same 1,782 documents (largest difference 2.2e-5): see the comment on #1370.
