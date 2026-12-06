# G5 attempt lineage proposal for G8 monitoring

Local proposal based on main `74ed0638`; not a deployment approval. This is a
follow-up to #847 and C13 in #819. The rollback external-logger hold stays in place.

## Interface

After restoring state, before replaying metrics or training, the trainer writes
`attempt` in the output `manifest.json`:

```json
{"attempt": {"id": "<UUID4 hex>", "parent_id": "<producer ID or null>", "reason": "resume", "start_step": 500}}
```

- `id`: a new full UUID4 hex string per invocation. Independent of run ID, output
  path and Slurm. It uses OS randomness, not training RNG. If a process group is
  initialized, rank 0 generates and broadcasts the ID.
- `parent_id`: the `attempt_id` in the last restored metrics row. This identifies
  the producer of that history, even if the latest checkpoint writer resumed
  without further updates. If there are no rows, use the restored checkpoint's
  `attempt.id`. If the last row has no ID, leave the parent null instead of guessing.
- `reason`: `fresh` without a restored checkpoint, `rollback` for explicit
  `--from-step`, otherwise `resume`. An ordinary resume of rollback lineage says
  `resume`; its existing rollback records and permanent quality exclusion remain.
  Opt-in `--growth-initial` / `--puzzle-initial` invocations start a new stage:
  they retain the attempt block, IDs and lineage, but omit only the `reason` key.
  No null, fallback `resume` or new stage label is emitted. A later ordinary
  checkpoint resume within that stage records `resume` normally.
- `start_step`: restored step, or 0 for fresh startup.

Every newly created row, including initial evaluation at step 0, receives
`attempt_id` before `rows.append(row)`. Replayed rows are not tagged or relabelled.
The resulting file contains historical rows with their original producers followed
by new rows with the current ID. Rows from legacy checkpoints may have no ID.

The attempt block is also saved in G5's native checkpoint and in the G7 loader
history (`extra_rank*.json` -> `loader.history.attempt`). This supplies lineage
for a step-zero checkpoint with no metrics. It does not change G7's MANIFEST or
pointer schema. A no-update restore can have a new manifest/checkpoint attempt
ID while retaining the previous producer IDs in all rows.

The initial setup manifest is still written before committed restore. The attempt
block is finalized only after successful restore, before any metrics writer opens.
An earlier setup/restore failure may leave a manifest without an attempt block;
it must not be ingested as a successful training attempt.

## Restore checks and compatibility

`CheckpointProgress.load_state_dict` checks G5 identity and run ID and restores the
sampler/history. The trainer checks trace lengths and that row steps do not exceed
the restored committed step. It does not require an exact metrics-row field set.
G7 serializes and checksums the loader/history payload without a dedicated schema
for metrics-row fields. The new optional fields therefore need no G7 file change.

Old-format history without attempt metadata is accepted without adding IDs to old
rows. This is metadata-format compatibility, not a relaxation of source identity:
current code/config/artifact/data/device/software checks still apply. Adding this
code changes source hashes. An existing production checkpoint from older code does
not automatically become resumable with the new code; any rollout across that
boundary requires the normal reviewed identity policy. No new bypass is added.

## Unchanged safety boundaries

The proposal changes monitoring metadata only. It leaves model updates, RNG and
sampler restoration, explicit-step selection, checkpoint ownership/fencing,
rollback provenance, permanent quality exclusion and the external-logger hold
unchanged. G8 must implement attempt ingestion and rollback-aware lag handling,
and both sides need joint validation before a separate change lifts that hold.

## Local validation

PyTorch 2.14.1+cpu: six new tests passed. Real native/G7 filesystem fixtures cover
fresh -> committed resume -> rollback, inherited lineage, a no-update restore,
legacy history without IDs and step-zero history without rows. Checks include
unchanged restored row ownership, metadata persistence in the real loader payload,
matching training results after rollback, UUID uniqueness and training RNG state.
The nonzero-rank UUID path is mocked; no GPU/NCCL, S3 or cluster acceptance is claimed.

Broad regression run (full G5 suite, G8 adapter and both G7 T33 cases):
**777 passed, 21 skipped, 202 subtests passed**, with four optimizer-pin hash
failures. The same four fail on untouched main because Windows CRLF conversion
changes the pinned bytes. All four passed when rerun against a separate exact
Git-blob/LF copy using the existing `KE2_V5_REVIEW_T05` override. Pinned files and
hash checks were not modified. This is split-run evidence, not a single green
full-suite run. `git diff --check` passed.

G8 must use each row's producer `attempt_id`, not overwrite replayed rows with
the current manifest attempt ID. This proposal supplies metadata only; it does
not change the existing G8 adapter or validate the pending G8 implementation.

G8 confirmed the missing-reason contract in #1480 `5ed623b8`: its lines omit
reason and its watcher stores the empty string without guessing. The joint test
below validates that implementation. G7 has also confirmed the checkpoint-history contract, including the step-zero
fallback and rank-consistent IDs, as reproduced on #1479. Contract agreement is
complete; strict source-identity rollout remains separate.

## Initializer reason correction and joint test (5 Dec 2026)

The initializer exception is limited to the opt-in flags, not all growth runs.
Growth enablement, model initialization and scientific validation are unchanged.
The metadata test exercises initializer policy in the real trainer; it does not
construct a full scientific initializer. It verifies IDs in the manifest, native
checkpoint and actual G7 loader history, reason absence, and a later ordinary
resume with the correct parent and `resume` reason.

The optional real-trainer/G8 test is in `test_week2_attempt.py`. It skips when
G8's lineage adapter is absent. It verifies writer ordering and per-row producer
IDs for fresh start, committed resume, explicit rollback and native resume.
It suppresses only the two existing rollback logger errors in a test mock;
production guards are unchanged. Initializer integration with G8's third commit is covered by the additional test below.


Current correction validation on PyTorch 2.14.1+cpu: with G8 #1480 `d852a3c7`,
G5 attempt tests, G8 adapter tests and G5 rollback tests passed with **42 passed,
2 CUDA-only skips, 14 subtests passed**. The initializer metadata fixture retains
IDs and parent/start-step fields and omits only reason; its subsequent ordinary
resume preserves the producer and records resume. The four-case joint adapter
test covers fresh, committed resume, explicit rollback and native resume, with
real trainer rows and writer-order assertions. It does not claim G8 acceptance
of a reason-less initializer block while that adapter validation is pending.


## Reproducible initializer/G8 joint regression

`test_initializer_with_g8_missing_reason_adapter_and_watcher` is now in the G5
test file. With G8 #1480 `5ed623b8`, G5 attempt tests plus G8 adapter tests passed
**41 tests, zero failures**, on PyTorch 2.14.1+cpu. This latest run is distinct
from the earlier 42-test run, which also included rollback regressions.

The test runs the real trainer and adapter, injects only initializer metadata
policy, and loads emitted rows through the actual watcher using G8's existing
fake ClickHouse fixture. It checks that reason is absent from initializer lines
and stored as empty in the attempt record; writer and producer IDs, parent and
start step survive; replayed rows keep their IDs; the writer opens after the
manifest; and a later ordinary resume names the correct parent. This new test
needs no rollback-hold suppression. It skips explicitly without the G8 lineage
adapter. No scientific initializer construction, live database, GPU or deployment
acceptance is claimed. Production code and logger holds are unchanged.


## Current-main rebase and completed agreement (6 Dec 2026)

Rebased cleanly onto main `5039f123`, which includes merged G8 #1480 (`20f47d42`).
The final local tree matched the isolated tested tree. Selected G5 attempt,
precommit, checkpoint/restore, watchdog and rollback tests, G8 adapter and both
G7 T33 cases passed: **72 passed, 2 CUDA-only skips, 45 subtests passed** on
PyTorch 2.14.1+cpu. Linux G8 watcher, eval-lag and private-panel regressions passed
**86 tests with 5 skips**. No production logic changed during this rebase.

G5/G7/G8 contract agreement is complete and recorded on #1479. G7 confirms
optional history is stored, checksummed and returned unchanged without a schema
change. Rank-0 broadcast IDs and strict source identity remain required. This
supports moving the PR to code review, not deployment or logger activation.

Follow-ups remain: the G8/G7 killed-before-first-commit joint case (streamed IDs
need not become parents of later committed attempts), and the non-blocking final
history-row/payload estimate against the agreed main-run plan. The production
rollback logger hold remains unchanged; its removal requires separate review.
