# T07 R2: Pause and resume test

Follow-up to #1357, with the review points from the Team 7 status of Sat 5 Dec addressed:

| Review point | Where it is now |
|---|---|
| The script and the exact command are not in the repo | `pause_resume.py` (drill + one training attempt), `test_pause_resume.py` (CPU test); commands below |
| The stop method is not stated | `--signal KILL`: SIGKILL, a node loss with no notice (no last save). `--signal TERM`: SIGTERM, the 2-minute notice (save, exit 75). Both were run |
| Losses (about 249 to 41) look summed | Loss is now cross-entropy averaged over the real target tokens (padding -100 ignored), computed in fp32. Step 1 is 11.93, close to ln(131072) = 11.78 for an untrained model |

## What the drill does

1. **Baseline:** one run, steps 1 to N, never stopped.
2. **Drill:** the same command. Once step K is logged, the drill sends the signal. Then it starts the same command
   again, as the relaunch after a node loss does. The second attempt restores the newest committed checkpoint and trains to step N.
3. **Compare:** for every step 1..N, the drill's loss bits (fp32, hex), batch sha256, loader position and token count
   must equal the baseline's. Steps between the restored checkpoint and the kill are trained twice, and both copies must
   be equal too. PASS also needs exactly two attempts (no more, no fewer), and the second must exit 0 with the final checkpoint committed.

The parts are the production ones. The model is small and takes its sizes as input.

- **Data:** Team 6's mixture loader (`teams/06-performance/dataio/mixture`) on the sample-1pct (p1536) shards. The
  loader state is one global ledger offset, and the batch hash is `batch_sha256` of the loader's batch.
- **Checkpoint:** Team 7's `ckpt/ckpt.py` `Checkpointer`. At restore it checks the state digest, the probe-loss bits,
  the next-batch hash and the frozen fingerprints.
- **Optimizer:** Muon on matrices and AdamW on 1D parameters (Team 5, via `trainer/train.py` `build_optim`).
- **Model:** sizes come from `--vocab` (default 131072, above every p1536 token id) and `--dim`. The batch shape
  (`seq_len`, `rows`) comes from the mixture config, so the same test runs at the production config once it is set.

## Commands

```bash
# 1. sample-1pct shards: unzip sample-1pct-p1536-v1.zip (sha256 59fa869f...b928) to $DATA
# 2. a mixture config for this shape (Team 6's CLI)
cd $V5_LAB/teams/06-performance
PYTHONPATH=$PWD python -m dataio.mixture --data $DATA/shards --weights equal --allow-missing \
    --seq-len 128 --rows 4 --work $WORK/mix
# 3. the drill, SIGKILL (node loss with no notice) and SIGTERM (2-minute notice)
cd $V5_LAB/teams/07-infrastructure
python pause_resume/pause_resume.py drill --mixture-config $WORK/mix/config.yaml --work $WORK/run_kill \
    --steps 40 --save-every 10 --kill-at 27 --signal KILL
python pause_resume/pause_resume.py drill --mixture-config $WORK/mix/config.yaml --work $WORK/run_term \
    --steps 40 --save-every 10 --kill-at 27 --signal TERM
# 4. CPU test (Team 6's synthetic shards, no download; about 50 s)
python -m pytest pause_resume/test_pause_resume.py -q
```

Each run leaves `$WORK/run_*/result.json` and `{baseline,drill}/steps.jsonl` (one line per step). Copies are in
`results/kill/` and `results/term/`.

## Results (CPU, one thread, torch 2.14.1, deterministic algorithms)

Settings: sample-1pct shards, 4 rows x 128 tokens per step, vocab 131072, dim 64, Muon + AdamW, 40 steps, a checkpoint
every 10 steps, signal after step 27.

### SIGKILL (node loss with no notice)

```
attempt 1: sent SIGKILL after step 27, exit -9
attempt 2: exit 0
restored_step 20, loader_position_after_restore 20
steps_trained_twice [21..27], all with the same bits as the baseline
40 of 40 steps match the baseline: loss bits, batch hash, position, tokens
PASS
```

| step | baseline loss | bits | position | batch sha256 | drill, attempt 1 | drill, attempt 2 |
|---|---|---|---|---|---|---|
| 1 | 11.927206 | 413ed5d6 | 0 | b02b492d3a55e35f | same | n/a |
| 20 | 11.108004 | 4131ba62 | 19 | 0b7444f56d375002 | same (checkpoint) | n/a |
| 21 | 10.668658 | 412ab2d3 | 20 | 15eda1e914d6ab88 | same | same |
| 27 | 10.560773 | 4128f8ed | 26 | 2f1604b0d5dfa313 | same (killed) | same |
| 28 | 10.711392 | 412b61dd | 27 | b58d5e3a2d0422e9 | n/a | same |
| 40 | 8.846868 | 410d8cc5 | 39 | 9fa055af44a75a86 | n/a | same |

Data position: the restore put the loader at ledger offset 20, which is the batch the baseline trained at step 21. A
SIGKILL loses the steps after the last commit (here 7 steps, 21 to 27). They are trained again on the same batches
and give the same bits.

### SIGTERM (2-minute notice)

```
attempt 1: sent SIGTERM after step 27, exit 75 (saved and stopped: the step in flight, 28, finished and was committed)
attempt 2: exit 0
restored_step 28, loader_position_after_restore 28
steps_trained_twice [] (nothing lost)
40 of 40 steps match the baseline: loss bits, batch hash, position, tokens
PASS
```

With the notice, no step is lost: the step in flight finishes, a checkpoint is committed, and the relaunch starts at
the next batch.

### CPU test

```
$ python -m pytest pause_resume/test_pause_resume.py -q
....                                                                     [100%]
4 passed in 59.95s
```

The test runs both signals on Team 6's synthetic shards: 12 steps, a commit every 4, AdamW, dim 16. Two more tests
show that the compare step fails when one loss bit differs, when the save after SIGTERM is not committed, and
when there is a third attempt.

## Limits

- CPU only, one process. The multi-GPU kill and resume (NCCL, 2 ranks) is in #1401. Needs a GPU run at the production
  model size.
- Each run takes about 9 minutes on this CPU, mostly Muon's Newton-Schulz on the 131072 x 64 matrices on one thread.
- The signal comes from the drill process. After a real node loss the relaunch is done by R1's launch scripts, which
  run the same restore. Later: run the drill through R1's `node_agent.py` (SIGTERM, then SIGKILL after the deadline).
- The CPU test uses AdamW only (to stay under a minute); Muon + AdamW is covered by the manual runs above.
- If the save after SIGTERM is not committed, the attempt still exits 75 (run again), but it prints
  `NOT COMMITTED` on stderr and logs `committed: false`, and the drill reports FAIL: the relaunch would go back to the
  older checkpoint.
- The SIGTERM handler is installed first thing in `train()`, before the torch and loader imports, so a notice during
  start-up is not lost. A notice that arrives before that line still ends the process (Python's default for SIGTERM).
