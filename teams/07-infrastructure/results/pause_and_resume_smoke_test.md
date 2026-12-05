## Summary
Validates shard pause/resume checkpointing and loss/batch continuity on `cadj-commits-train-000000.bin` using `test_shard_pause_resume.py`.

## Test Setup
- **Dataset / Shard:** `cadj-commits-train-000000.bin` (`uint32` binary shard)
- **Model & Optimizers:** 36.44M parameters (36,438,272 total/trainable) split across Muon (28 tensors, 2.88M) and AdamW (10 tensors, 33.56M)
- **Schedule:** 40 total steps with rolling checkpoints saved every 20 steps (`--save-interval 20`)

## Verification Results
- **Baseline (0 → 40 steps):** Completed 80 batches; step 20 and step 40 checkpoints saved with all four verification proofs passing (`state_digest_ok`, `probe_loss_bits_ok`, `next_batch_hash_ok`, `frozen_fingerprints_ok`).
- **Pause/Resume (0 → 20 interrupted, resumed 20 → 40):**
  - Run 1 ran steps 1–20, saved the step-20 rolling checkpoint (`40` batches) with all proofs passing, and was interrupted prior to completion.
  - Run 2 restored from the step-20 rolling checkpoint without `--fresh`, passed restore proofs with exact probe bits (`404e016d00000000`), and completed steps 21–40 (`80` total batches) with step-40 proofs passing.
- **Continuity Check:** Logged `loss` and `batch_hash` values across steps 1–40 matched the uninterrupted baseline (`step 21: loss=64.9219, batches=42, hash=ccd82ce28411`; `step 40: loss=41.5012, batches=80, hash=385617767f1b`).

## Log Alignment Verification (`baseline.jsonl` vs. `resumed.jsonl`)
Comparing all logged steps between the uninterrupted baseline run (`0 -> 40`) and the interrupted/resumed run (`0 -> 20` stopped, resumed `20 -> 40`) confirms exact continuity with zero drift:

```text
Matched steps: 40 -> [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40]
ALL MATCHED STEPS ALIGNED (loss, batch count, and batch hash).