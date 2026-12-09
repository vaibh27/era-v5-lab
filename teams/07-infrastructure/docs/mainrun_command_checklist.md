# Main-run command checklist: Team 5 review and Team 7 launch gate

Status: **For Team 5 review. No Team 5 approval is claimed.** Rows dated 2026-12-04 in the table after “No-go today” were rechecked on 4 Dec 2026 against lab main at `7642bf91` (4 Dec, 10:51 UTC; #820, #950, #956, #826, #1260, #847 and #1272 are merged). Rows with an earlier date were not rechecked. That table also gives the source of each status.

This checklist decides whether `teams/07-infrastructure/slurm/mainrun.sbatch` can start Team 5's
`teams/05-architecture/harness/train_week2.py` safely. Since #820 (28 Nov), main launches Team 5's one-GPU trainer by default and keeps the simulation trainer
opt-in. #950 added the time-cap warning signal and #956 the `sacct` check for a claim with no commit. #826 (2 Dec)
lets the trainer start over such a claim with `--checkpoint-at-start`, and #1272 (4 Dec) makes the launcher use it when
`sacct` shows that the earlier job ended; any other answer still holds (D3, C12). #847 (3 Dec) adds `--from-step` to the
trainer only (D4, C13). The launcher still refuses `--from-step`, so there is no automated rollback yet.

## Team 5: decisions and inputs requested

Please review every row in this table. Reply with **accept**, a replacement decision, or an owner and due date.
The main run remains **no-go** until Team 5 answers D1, D2, D5 and D6, the D4 launcher route and Team 8's monitoring
items are done (or a manual rollback alternative is agreed by both teams), and the command passes the drill below.

| Decision | Team 5 needs to review or provide | Why Team 7 cannot decide it |
|---|---|---|
| **D1: exact main-run inputs** | Provide the reviewed `mainrun.args` values for `--config`, `--runtime`, `--resolution`, `--tokenizer-release`, `--tokenizer`, `--byte-table`, `--train-data`, `--heldout-data`, `--heldout-sources`, `--heldout-sha256`, `--heldout-report`, `--eval-batch-tokens`, and `--seed`. Confirm the config has `approval.status: agreed`, a reference, `evaluation.approved`, and bf16. State whether the reviewed file also needs any allowed optional flag: `--lr`, `--logger-factory`, or `--expert-load-every` with a value, or the bare switch `--consolidate-step-checks` / `--no-consolidate-step-checks`. | These select Team 5's model, data, tokenizer, evaluation contract and reproducibility seed. The sbatch checks that each required value is explicit but must not choose it. If any listed option should not be mandatory or allowed, Team 5 must say which one and why. |
| **D2: one-GPU trainer on an exclusive node** | Confirm that the first main run is intentionally one process bound to one GPU while the `gpu` partition reserves the whole eight-GPU node. Accept the temporary seven-GPU idle cost, request a suitable shareable/one-GPU node class, or provide the distributed-training plan and date. | `train_week2.py` has no process-group initialization, rank-aware loader or distributed model wrapper. Several Slurm tasks would start independent writers on one run ID. The existing partition is `OverSubscribe=EXCLUSIVE`, so requesting one nominal GPU does not make the other seven schedulable. A distributed version also needs the runbook's 10-minute collective timeout and rank-aware checkpoint behavior. |
| **D3: claim before first commit** | Trainer side: done in #826 (merged 2 Dec; the G5 lead approved it on 30 Nov, per Team 5's D3 note). **Team 5's response (@udisinghania, 4 Dec):** G5's one-GPU trainer-side D3 work is complete in #826. He reviewed the launcher routing in #1272 and confirmed the interface: a claim-only run may restart with `--checkpoint-at-start` without an operator release once the previous attempt is confirmed ended, and active or uncertain owners stay held with exit 78. The rank-0 classification plus broadcast in `claim_for_start`, which #826 itself requires before a multi-GPU run, is Team 5's #1343 (draft, open; Gloo startup only, not NCCL). It does not block the one-GPU run. Launcher side: done in #1272 (merged 4 Dec; C12). Nothing else is asked of Team 5. | With `--checkpoint-at-start` over a claim, `train_week2.py` reads `checkpointer.candidates()` (read-only), calls the public `checkpointer.claim()`, and reads `candidates()` again. No candidates: it commits step 0 and waits for it before the first optimizer update (exit 75 if the save fails or is unconfirmed). Candidates at either read: exit 78 with "use `--resume-committed`"; the first read refuses without changing `latest.json`, so a refused start cannot fence a live attempt. The read after `claim()` closes the race with an old attempt that commits in between: `claim()` bumps the epoch with a conditional write, so that attempt is fenced at its commit (ADR 0001 §3). The trainer cannot prove that the earlier process is dead, so the caller must: on Slurm, Team 7's launcher checks with `sacct` that the earlier job for this run ID has ended (queue rule R1; #956, merged 30 Nov) and passes `--checkpoint-at-start` only then (#1272, merged 4 Dec); any other answer holds with exit 78; on the shared GPU box the operator checks that no trainer for the run ID still runs (runbook §4). Team 7's `start-mode` check uses the same shared rule as `Checkpointer.candidates()`, so the launcher and the trainer cannot disagree. S3 reads now fail closed (#1260, 3 Dec), so an access error is no longer read as "no checkpoints". A draft must not start a second fresh run over a live claim. |
| **D4: rollback** | Trainer side: decided. #847 merged on 3 Dec (`9b6d1829`; TSAI approved it). **Team 5's response (@udisinghania, 4 Dec):** #847 is approved and merged, so the trainer-side D4 decision is closed; G7 activation and G8 monitoring remain separate follow-ups, and G5 lead confirmed that launcher activation and monitoring are outside that PR. It implements `--from-step` only, as Team 7 recommended: `--resume-committed --from-step N` with the same run ID and store and a fresh `--out`. `--skip`, `--branch` and `--allow-env-change` are not added, and the trainer rejects them. The trainer refuses `--from-step` together with `--checkpoint-at-start`, `--resume-allow-change` and `--logger-factory`. Nothing further is asked of Team 5 on the trainer. Still open: the launcher route (Team 7, C13) and the monitoring items (Team 8, C13). If the launcher route is not built before the main run, the manual alternative must be written down and agreed by both teams. Team 7 does not remove the rollback procedure from its runbook until the launcher route or that alternative exists. | Today a loss spike holds the run (exit 78) and there is no automated way back. `mainrun.sbatch` keeps `--from-step`, `--skip`, `--branch` and `--allow-env-change` in its unsupported list and holds when they are supplied, so a rollback never crash-loops. Team 7 owns the launcher side (C13). With #847 merged, the route can now be built; it is not started, and `--from-step` stays out of the allowlist until Team 7 and the Team 7 lead agree the route. #847 also added `teams/05-architecture/docs/D4_ROLLBACK_INTEGRATION_DRAFT.md`. Rollback lineage is stamped `DRAFT_ROLLBACK_NOT_A_QUALITY_RESULT` and excluded from quality comparisons (TSAI's ruling on #847). |
| **D5: local checkpoint cache** | Preferred: add a Team 5 option that places the cache on the node-local checkpoint disk (suggestion below). Otherwise confirm that `<out>/checkpoint-cache` may live under `V5_OUT_ROOT` and state who removes the caches of earlier attempts and when. Tell Team 8 whether its log shipper must exclude this directory. Each attempt also writes its own `<run>/<job>.<restart>/train/metrics.jsonl` (new `--out` per attempt), so Team 8's ingestion must read all of them. | `train_week2.py` fixes the cache below `--out`, and every attempt gets a new `--out`. `keep_local=2` prunes only inside one attempt, and restore staging (`restore/`) is not pruned at all. One attempt can hold up to 3 saved checkpoints during an upload plus 1 restore copy, and nothing removes the caches of earlier attempts: a restore always downloads from the shared store, so those caches are never reused. `V5_OUT_ROOT` (default set in `slurm/mainrun.sbatch`) is the disk that also holds job logs and events. Team 7 can move all of `V5_OUT_ROOT`, but cannot independently move only the checkpoint cache. |
| **D6: deployed paths and optional metrics** | Provide the node path to `train_week2.py` and its `week2/` package (the node path and the logger stay with TSAI; the dry run 2 paths are in the job on main). Confirm whether the main command must include `--logger-factory g5_adapter:make_writer` and the Team 8 package on `PYTHONPATH`. | Team 7 validates the trainer path and supplies its own `ckpt/` and `common/` packages, but Team 5 and TSAI own the harness installation and the metrics adapter decision. |

Suggested Team 5 response:

```text
D1: accept / changes: ... ; mainrun.args owner/path: ...
D2: accept one GPU / distributed plan: ...
D3: trainer side closed (#826) / rank-0 broadcast owner and date before multi-GPU (#1343): ...
D4: trainer side closed (#847, --from-step only) / launcher and monitoring owners and dates / manual alternative: ...
D5: capacity and log-shipping decision: ...
D6: trainer path and logger decision: ...
Reviewer and date: ...
```

## Command checklist

The “implementation” column describes what `mainrun.sbatch` and the Team 7 code on main do (#820, #950, #956). It is not
evidence that the command has run on a cloud node.

| # | The production command must contain | Owner | Implementation or open result |
|---|---|---|---|
| C1 | Team 5's actual `train_week2.py`, not the simulation trainer | Team 7 path check; Team 5 supplies path | `V5_TRAINER=week2` is the default and is explicit in the production submission. `V5_TRAIN_SCRIPT` must exist and have basename `train_week2.py`. Simulation requires both `V5_TRAINER=sim` and `V5_SIMULATION=1` and clears any inherited production trainer path. |
| C2 | The complete D1 argument set, with no simulation-only flags | Team 5 | One full argument per line in `V5_TRAIN_ARGS_FILE`: value-taking options use `--option=value`; boolean switches are bare. Missing values, abbreviations, unknown options and wrong arity hold before training starts. Team 5 must provide and review the file. |
| C3 | `--device cuda`, an approved bf16 config, and the reviewed seed | Team 7 device; Team 5 config/seed | Sbatch supplies `--device`; D1 remains open. The trainer itself rejects non-CUDA/non-bf16 quality runs. |
| C4 | One validated identity and store: `--run-id "$RUN_ID" --checkpoint-store "$V5_REMOTE_ROOT"` | Team 7 | Sbatch validates the run ID, owns both flags and exports `V5_REMOTE_ROOT`, so paths cannot escape the run folder and the trainer and crash-loop ledger use the same store. Caller arguments cannot override them. |
| C5 | Exactly one automatic start mode: fresh gets `--checkpoint-at-start`; a committed run gets `--resume-committed` | Team 7 | `job_queue.py start-mode` validates and reads `latest.json` and every `commits.jsonl` candidate. Missing, unreadable or malformed stores hold rather than guessing fresh or fencing the run; S3 read errors hold too (#1260, 3 Dec). A claim with no commit (`claimed_only`) is handled by C12. |
| C6 | A new absolute `--out` for every attempt | Team 7 | `<V5_OUT_ROOT>/<run_id>/<job_id>.<restart>/train`; relative `V5_OUT_ROOT` is refused. |
| C7 | `--checkpoint-interval-s 600 --watchdog-s 600` | Team 7; Team 5 confirms performance suitability | Sbatch pins both to 600 seconds in production; inherited simulation values are ignored. A different approved value requires a reviewed code/checklist change. Retention (`--keep 9`, C15) is sized for 600 s in `checkpoint_interval.md` §5, which is still provisional, so changing one means editing both. A comment at the pin says so. For an outside time cap the script also asks Slurm for `--signal=B:USR1@300` (#950): the wrapper passes SIGUSR1 to the trainer, which saves, waits for the commit and exits 75 so Slurm requeues. Our own cluster sets no cap, so the line has no effect there. |
| C8 | `PYTHONPATH` containing Team 7, plus `OMP_NUM_THREADS=1`, `RUN_ID`, `V5_EVENTS_DIR`, and `V5_RUNS_DIR` | Team 7 | Set explicitly. Team 5 answers the optional metrics path in D6. |
| C9 | `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, trace buffer `2000`, dump-on-timeout `1`, and an absolute `TORCH_NCCL_DEBUG_INFO_TEMP_FILE` whose directory exists outside `--out` | Team 7 | Trace prefix is `<attempt>/nccl_trace/rank_`; trainer output is `<attempt>/train`. Dumps cannot make `--out` non-empty and cannot mix between attempts. This closes the command-side runbook §14 item. |
| C10 | None of `--steps`, `--interval-s`, `--remote-root`, `--local-root`, `--step-sleep`, or `--drill-dir`; no test crash hooks | Team 7 | Simulation flags remain only in explicit simulation mode. `V5_DRILL_DIR` and `V5_TEST_CRASH_BEFORE_SEAL` are unset before Team 5 starts. |
| C11 | One node and one task bound to one GPU; the exclusive partition reserves all eight node GPUs | Team 5 accepts D2 cost/scope; Team 7 allocation/guard | Sbatch requests 1 node × 1 task × 8 allocated GPUs and passes `srun --gpus-per-task=1`, so Team 5 sees one GPU without starting multiple writers. It validates `SLURM_JOB_NUM_NODES=1`, `SLURM_NTASKS=1`, and `SLURM_GPUS_ON_NODE=8`. D2 remains open. |
| C12 | A defined recovery rule for a claim with no commit | Team 5 (trainer, #826, merged); Team 7 (launcher: #956 and #1272, merged) | The helper reports `claimed_only`. #956 (merged 30 Nov): sbatch asks `job_queue.py claim-owner` whether the job named in `latest.json` has ended, using `sacct`. Only an ended state counts; the job's own earlier restart counts as ended; a running or pending job, no record, an `sacct` error or a claim naming no job is "not confirmed". #826 (merged 2 Dec): the trainer accepts `--checkpoint-at-start` over a claim with no commit and refuses it (exit 78, "use `--resume-committed`") when a commit exists. **Launcher, merged 4 Dec in #1272** (TSAI approved it on code; Team 5 confirmed the interface on 4 Dec, see D3): (1) a job confirmed ended, including this job's own earlier restart after a requeue, gets `--checkpoint-at-start` in a new `--out`; (2) a running, pending, requeued or uncertain job (no `sacct` record, `sacct` down, a claim naming no job) keeps the exit 78 hold, and a release asks again; (3) the stale message "the trainer cannot start over a claim yet" is replaced by "confirm in `sacct`, then release"; (4) tests: `support/tests/test_queue.py` covers the ended route, each uncertain state and a run with a commit, which resumes and never takes this route (the trainer also refuses); `support/tests/test_joint_claim_checkpointer.py` (TSAI's five cases; a fake `sacct`, then the merged `claim_for_start` on the real `Checkpointer`, no CUDA) covers an ended claim that restarts and commits step 0, RUNNING, PENDING and REQUEUED holds with the store unchanged, and a commit that lands after the launcher's check, which is refused with "use `--resume-committed`" and leaves `latest.json` and `commits.jsonl` unchanged; (5) the `job_queue.py` docstring and the runbook (§4, §7, §14) are updated; (6) shared GPU box (`queue_runner.sh`, no `sacct`): the operator confirms that the previous trainer process is gone before starting again (runbook §4). **Still open:** none of this has run on real Slurm (TSAI asks for a run on first use with the log posted), and the drill below has not passed. Multi-GPU is not covered (rank-0 broadcast, Team 5, #1343, draft). |
| C13 | A rollback procedure accepted by both teams | Team 5 trainer (#847, merged 3 Dec); Team 7 launcher and operations; Team 8 monitoring | Unsupported rollback flags hold rather than crash-loop. #847 added `--from-step` to the trainer, but the launcher still refuses it, so a loss spike holds the run with no automated way back. The launcher route and the Team 8 items below are open, and nothing below is switched on until they are agreed. **Team 7 confirms** against `ckpt.py`: `restore(from_step=N)` claims the run first (new epoch), then takes the newest journal entry at exactly step N across branches, and never falls back to another step; later saves continue on the restored branch under the new epoch. **Authorization:** roll back only when the previous attempt is confirmed stopped (`sacct`, as in C12; uncertain means hold, exit 78) and the Team 7 lead has approved it in the job request. #956's claim-only check alone does not authorize a rollback over committed progress. **Launcher route (Team 7; unblocked by #847, not started):** the step comes from an explicit operator input, never from `V5_TRAIN_ARGS_FILE` or `TRAIN_EXTRA`. The launcher will write `<run>/rollback.json` once, before it submits, with step N, the epoch E in `latest.json` at that time, the job ID and the approver. It will pass `--resume-committed --from-step N` until `commits.jsonl` has a commit with an epoch above E, then drop the flag. Without that rule a requeue before the first new commit either rolls back again or returns to the old head: `restore()` bumps the epoch but `latest.json` still names the old head until then. `pick_candidates` will skip commits with epoch at most E and step above N, so a later fallback cannot return to the abandoned commits. The record keeps one entry per rollback, so a second rollback does not lose the first one's skip rule (proposed; to be agreed with the Team 7 lead). Before submitting, the launcher will check read-only that step N is listed and its `MANIFEST.json` exists, so a wrong step never reaches `claim()`. `ckpt.py` will raise `CheckpointError` (exit 78) for a missing manifest when `from_step` is set, as when retention removed the step; today that is a `FileNotFoundError`, so the run exits 1 and is retried as a crash. A `StoreReadError` still retries. **Operator guidance:** `--keep` counts commits in the order written, not time. Steps sure to exist are pinned steps, every 10th commit (`--protect-every 10`), the newest 9 commits, and what `latest.json` names (C15). A pin by step number also protects an abandoned copy at that step, and a rollback takes the newest entry at step N, so check the epoch and path in `ckpt.py list`. **Team 8:** make the lag alarm account for a rollback, so old higher-step scores cannot hide a stopped evaluator; ingest each attempt's `metrics.jsonl` with attempt IDs mapped to the logical run (see C14); agree the validation needed before #847's `--logger-factory` hold is removed. Team 9's watcher changes are merged (#896). |
| C14 | Sufficient local checkpoint-cache space, a cleanup owner for earlier attempts' caches, and a log-shipping rule | Team 5 (cache option), Team 8 (shipping), Team 7 (placement and interim cleanup) | **Space risk: nobody cleans earlier attempts' caches today.** Each attempt keeps up to 3 saved checkpoints during an upload plus 1 restore copy (`restore/` is never pruned), in a new `--out` folder. A restore always downloads from the shared store, so earlier caches are never reused. Repeated restarts therefore fill the `V5_OUT_ROOT` disk, which also holds job logs and events. D5 remains open. Interim, until Team 5 provides the cache option: the Team 7 operator removes `checkpoint-cache` under finished attempts of this run (never the running job's) after each restart or release, and checks free space on `V5_OUT_ROOT` before releasing a held job. Everything else in the attempt folder stays. |

## Run operations (outside the command)

| # | Operation | Owner | Implementation or open result |
|---|---|---|---|
| C15 | Pin step 0 after the first commit, and run retention with `--keep 9 --protect-every 10` | Team 7 operator | Open until the drill evidence includes it. (1) After the first commit (step 0, reason `start`, written by `--checkpoint-at-start`) appears in `python teams/07-infrastructure/ckpt/ckpt.py list --run "$V5_REMOTE_ROOT/$RUN_ID"`, run `python teams/07-infrastructure/ckpt/ckpt.py pin --run "$V5_REMOTE_ROOT/$RUN_ID" --step 0` and check that `pins.json` contains 0. `--run` needs the full store path; the run ID alone fails (#743), and `pin` does not check that the step exists. (2) Run retention as its own job (the training job never deletes, ADR 0002 §7) with `--keep 9 --protect-every 10`, dry run first, and check that step 0 is listed under `protected`. `--keep` counts commits in the order written, not time. At the 600 s interval (C7), `checkpoint_interval.md` §5 sets `--keep 9` for a 90-minute reach (at dry run 2's spacing of about 671 s, #900, the newest 9 reach back about 100 minutes); `--protect-every 10` is Team 9's cadence (#739). `--protect-every` counts commit position, and step 0 is commit 1, so without the pin retention deletes step 0 once it is older than the newest 9 commits. |

## Suggestion for Team 5 on D5: cache on the node-local checkpoint disk

Add a `--checkpoint-cache-dir` option (a path, default `<out>/checkpoint-cache`) and pass it to
`Checkpointer(run_id, str(cache_dir), ...)` at `train_week2.py:897` (today `str(args.out / "checkpoint-cache")`). Team 7 would then pass the node-local checkpoint
root, `V5_CKPT_CACHE_ROOT`. That name is a proposal: the sbatch does not define it yet, and it would default to the
root the node already uses for checkpoints. Give the root, not a run subfolder, because `Checkpointer` appends the
run ID. The cache lives at `<root>/<run>/`, shared across attempts. The existing `keep_local=2` then covers the
whole run on that node, and `slurm/epilog.sh` already removes the `restore/` folders under that root. `--out` stays empty at start, as the check at `train_week2.py:474` requires. Once the
option exists, `mainrun.sbatch` adds it to its owned flags. Team 7 does not implement this change.

## Protected command ownership

Team 5's argument file may not override `--out`, `--run-id`, `--checkpoint-store`,
`--checkpoint-interval-s`, start/resume flags, `--watchdog-s`, `--device`, `--smoke`, or `--no-checkpoint`.
Each required D1 input must occur exactly once with a non-empty value. Optional flags may occur at most once,
and the two consolidate switches are mutually exclusive. The file accepts only the required D1 names and the
optional names listed in D1; every option must use its full argparse name and correct value/bare-switch form.
Production rejects `TRAIN_EXTRA` entirely, along with smoke/stop controls and unsupported rollback flags. Any
additional Team 5 option therefore needs an explicit checklist and allowlist review, so inherited operator or
simulation settings cannot change or truncate the run.

## Go / no-go rule

**Go** only when all of the following are true:

1. Team 5 records decisions D1–D6, including the exact reviewed argument file and trainer path.
2. C1–C15 are satisfied, or both teams record a named, time-bounded exception for an open row.
3. The exact production command runs once on the target environment.
4. That run commits a checkpoint, receives one SIGKILL, requeues automatically, passes `--resume-committed`, and
   restores the committed step with the same checks as `jobs/2026-11-23-dryrun2-kill-drill.md`.
5. The evidence records the command, environment names without secrets, job/restart IDs, committed and restored
   steps, exit codes, `--out`, and NCCL trace path.
6. The evidence also records `pins.json` (containing step 0) and the retention dry-run output from C15.

**No-go today (rechecked 2026-12-04).** D1, D2, D5 and D6 have no recorded Team 5 answers. D3 is merged on both sides (trainer #826, launcher #1272) and Team 5 confirmed the one-GPU interface on 4 Dec, but it has not run on the target cluster. D4 is merged on the trainer side (#847, 3 Dec); the launcher route (Team 7) and the monitoring items (Team 8) are open. C12–C15 are open, and the exact command has not
completed the required kill-and-restore drill. On 26 Nov Team 5's lead said the main run stays no-go and did not approve this
checklist; since then #826 (2 Dec), #847 (3 Dec) and #1272 (4 Dec) merged, and no Team 5 answer to D1, D2, D5 or D6 has been
recorded. Team 5's position on each item: D1 open (no model size, context length or reviewed `mainrun.args`); D2
open, and an exclusive eight-GPU node is not a decision for this week (7 of 8 GPUs sit idle for the whole run until it
is decided); D3 closed on the trainer side for one GPU (4 Dec), with the rank-0 follow-up in #1343; D4 closed on the trainer side
(#847 approved and merged), with G7 activation and G8 monitoring as separate follow-ups, so a loss spike still holds the run
with no automated way back; D5 and D6 open, with the node path and the logger staying with TSAI.

To re-verify “No-go today” without reading the threads, use this table. Update the date whenever a row is rechecked.

| Row | Status | Last checked | Source |
|---|---|---|---|
| D1 | Open: no model size or context length in config v1, no reviewed `mainrun.args`. On main, `configs/runtime.yaml` (last changed 3 Nov) still has `approval.status: pending` and `evaluation.approved: false`, and no `mainrun.args` exists | 2026-12-04 | Team 5 lead review of #819 (26 Nov); main at `7642bf91` |
| D2 | Open: an exclusive eight-GPU node is not a decision for this week; `train_week2.py` has no `init_process_group` or `DistributedDataParallel` | 2026-12-04 | same; `train_week2.py` at `7642bf91` (last changed by #847) |
| D3 | Merged on both sides for one GPU: trainer #826 (merged 2 Dec), launcher #1272 (merged 4 Dec). Team 5 confirmed the one-GPU interface on 4 Dec. Open: a run on the target cluster; rank-0 broadcast before multi-GPU is Team 5's #1343 (draft) | 2026-12-04 | #826; #1272; Team 5's comments of 4 Dec (@udisinghania); `mainrun.sbatch` at `7642bf91` |
| D4 | Trainer side closed: #847 merged 3 Dec (`9b6d1829`), approved; the trainer on main takes `--from-step` only. Open: the launcher still refuses it, and Team 7's route (C13) and Team 8's monitoring items are not started | 2026-12-04 | #847; Team 5's comment of 4 Dec (@udisinghania); `train_week2.py` and `mainrun.sbatch` at `7642bf91` |
| D5 | Open: the cache is still fixed below `--out` (`train_week2.py:897`); no cleanup owner recorded | 2026-12-04 | `train_week2.py` at `7642bf91` |
| D6 | Open: dry run 2 paths are in the job on main; node path and logger stay with TSAI. Not rechecked | 2026-11-28 | Team 5 lead review of #819 (26 Nov) |
| C12 | Trainer and launcher merged (#826, #1272). Open: no run on real Slurm yet, and the drill has not passed | 2026-12-04 | #1272 (merged 4 Dec; TSAI's approval and Team 5's confirmation); `mainrun.sbatch` and `test_joint_claim_checkpointer.py` at `7642bf91` |
| C13 | Open: #847 is merged (trainer only); launcher route not started; Team 7 and Team 8 items listed in the row. `ckpt.py` still has no handler for a missing `MANIFEST.json` on an explicit step | 2026-12-04 | this file; #847; `ckpt.py` `restore()` at `7642bf91` |
| C14 | Open (follows D5): the cache is still below `--out` (`train_week2.py:897`) | 2026-12-04 | `train_week2.py` at `7642bf91` |
| C15 | Open until the drill evidence includes the pin and the retention dry run. `--keep 9 --protect-every 10` confirmed by the Team 7 lead | 2026-12-03 | this file; Team 7 lead's review of #819 (3 Dec) |
| C1–C11 | Read against `mainrun.sbatch` at `7642bf91`. `slurm/` last changed in #1272 (4 Dec), which edited only the `claimed_only` branch (C12) and two comments; earlier rows still match the script. Not run on a cloud node | 2026-12-04 | `mainrun.sbatch` on main; diff of #1272 (`5eddffd0`) |

## Proposed submission after Team 5 supplies D1 and D6

```bash
sbatch --export=ALL,RUN_ID=v5main,V5_TRAINER=week2,\
V5_TRAIN_SCRIPT=/approved/path/train_week2.py,\
V5_TRAIN_ARGS_FILE=/approved/path/mainrun.args \
  teams/07-infrastructure/slurm/mainrun.sbatch
```

The sbatch defaults to one node and one task, reserves all eight GPUs required by the exclusive `gpu` partition,
and binds the task to one GPU. It selects fresh or committed resume from the shared store; an operator must not
add a resume flag manually.

## Related docs not yet updated

These Team 7 files still show the `TRAIN_EXTRA` rollback or `--allow-env-change`, which `mainrun.sbatch` rejects
for Team 5's trainer: `USER_GUIDE.md` (lines 183, 380, 411, 425), `ckpt/README.md` (lines 64, 266),
`queue/README.md` (line 207), `metrics/README.md` (lines 86, 169, 177), `adr/0002-job-queue-slurm.md` (lines 195,
324) and the `ROLLBACK` text in `common/reasons.py` (line 23). `queue/README.md` (lines 160, 234) describes the earlier two-node, always-resume script, and `USER_GUIDE.md`
(line 68) shows the submit command without the new required variables. The correct text depends on the D4 launcher route, so Team 7 updates them once it or a manual alternative is decided (line numbers are as of 3 Dec and were not rechecked). The comment at the top of `slurm/mainrun.sbatch` (“train_week2.py does not support the documented rollback flags … yet”) is also out of date, since #847: the trainer takes `--from-step` and the launcher refuses it. Team 7 corrects it in the launcher route change. The
runbook (`docs/runbook.md`, §5 and §6) was updated in #820. Separately, these examples use `--keep 3`, which is
`run_retention`'s default and not the main run's `--keep 9` (C15): `USER_GUIDE.md` (line 422), `ckpt/README.md` (line 312)
and the "Today:" line of `checkpoint_interval.md` §5 (line 155). Team 7 aligns or labels them.
