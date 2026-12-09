# G5 rollback recovery integration

Current status (9 December 2026): rebased onto main `90a51169` with #1744 and #1755 merged. The focused rerun passes; the ready-for-review conditions requested by TSAI are met. Historical findings and intermediate dependency states below are retained for traceability. The logger hold and pending G5/G8 reviews remain.

Checked on 9 December 2026 with local main `bbf49f7c` (includes merged #1694), combined in an isolated checkout with #1744 head `8fee2f2a5ac889f2d361b675e9aecd78260885ca`. Runtime: Windows, Python 3.10, PyTorch 2.14.1+cpu, one CPU process. No GPU, distributed, Slurm, live ClickHouse or production validation is claimed.

## Reproduction

The new `test_week2_rollback_recovery.py` uses the existing tiny G5 smoke fixture and real G7 filesystem checkpoint save/restore. It commits steps 0, 1 and 3, rolls back to 1, and terminates a child process with `os._exit(91)` after writing step 2. This bypasses trainer exception handling, final saves and cleanup; it is not a graceful stop. The test verifies that no rollback checkpoint was committed before resuming. Production inputs, training scale and checkpoint intervals are not changed.

## Results

- Ordinary resume restores step 1 and the `rollback-<attempt ID>` branch, retains committed row producers and reproduces the baseline loss trace: passed.
- A corrupted rollback target falls back to step 0 on the destination branch, reproducing the baseline loss trace: passed.
- If steps 0 and 1 are both corrupted, resume exits 78 before an optimizer update and never restores the intact abandoned step 3: passed.
- The resumed invocation retains G5's rollback quality-exclusion status and history: failed. The manifest instead says `SMOKE_NOT_A_QUALITY_RESULT`, with no restored rollback events. This smoke test does not produce a quality result, but it demonstrates the loss of the permanent rollback marker.
- The resumed invocation retains the rollback external-logger hold before opening a writer: failed. It opens the test writer and completes instead of refusing it.

New joint regression result: **3 passed, 2 failed**. On main without #1744, the crash-recovery control fails earlier: `latest.json` remains at step 3 rather than step 1. This confirms the recovery test detects the original bug.

Existing focused regression files (`test_week2_team7_checkpoints.py`, `test_week2_attempt.py`, `test_week2_rollback.py`, `test_week2_rollback_branches.py`, and G7's `test_monitoring.py`) on the combined checkout: **33 passed, 2 CUDA-only skips, 32 subtests passed**, with no failures. This is the full set of those five selected files, not the complete G5/G7/G8 suites.

## Why the G5 failures occur

The selected source checkpoint predates the rollback. Its G5 `history.rollback_events` is empty. `train_week2.py` restores that history and appends an event only when the current invocation has `--from-step`. An ordinary resume has no such flag, so its quality-exclusion and logger guards, which depend on a nonempty event list, are lost. Its native checkpoint and the next committed loader history can also retain the empty event list.

#1744 persists the authoritative rollback record in `latest.json` and carries it forward in G7, but currently adds `info["rollback"]` to the public restore result only for an explicit `from_step`, not for the ordinary resume or fallback that needs it here.

## Proposed G5 fix and required G7 interface

- **G7 dependency:** agree a public restore-result contract exposing the active persisted rollback record as `info["rollback"]` on ordinary resume and fallback, consistently on every rank. Required source facts are `source_path`, `from_step` and `branch`. G5 does not read private `_rollback` state or independently reread a mutable pointer to guess the selected restore's provenance. The draft depends on #1744 and this interface addition; current #1744 does not provide it on these paths.
- **G5 implementation:** recover a missing event from those authoritative source facts before finalizing the attempt block or opening writers. Preserve existing histories without duplicating an event already identified by its unique rollback branch. The existing quality-exclusion and logger guards then remain effective, and the event is carried into native checkpoints and committed loader history. Ordinary recovery is still an attempt with reason `resume`, with its own ID and a parent from committed history; no new rollback attempt or parent for the killed invocation is invented.
- **G8:** validate the recovered lineage against attempt/rollback ingestion once the G5/G7 interface is agreed. This does not lift the logger hold or close the separate late-eval filtering work.

G7's record does not contain the source token count. Recovered events therefore omit `tokens` rather than incorrectly use the token count of an older fallback checkpoint. Explicit rollback events retain their existing token field. The current G8 adapter reads the event count and step; the optional-token boundary needs G5/G8 review.

If a rollback-named branch has no matching committed event and lacks the required public metadata, the trainer holds with exit 78 before writer opening or training, rather than guessing provenance or dropping protections. Existing matching histories (including the established reshard suffix) and ordinary non-rollback restores remain supported. Invalid records also hold. The branch prefix is used only to refuse unsafe recovery, never to manufacture an event.

The draft changes only G5 code, tests and documentation. G7 owns pointer fencing, shared launcher/restore candidate rules, fallback restrictions, and naming. This PR does not change those rules or activate production rollback logging. Explicit rollback branch naming and invocation identity reuse remain as agreed in #1694.

## Validation boundary for the draft fix

The results above describe the original integration gap, before the G5 fix. Test results for the draft fix are recorded separately below. A local G7 prototype can expose the proposed public record for testing, but is not part of this PR and must never be described as the current #1744 implementation or as an approved cross-rank contract.

Any subsequent trainer fix changes the source identity and needs the agreed pre-production checkpoint rollout boundary; no compatibility bypass is proposed.

## Draft fix test results

- Before the fix, real G5 + #1744: **3 passed, 2 failed**; recovery itself worked, but quality exclusion and the logger hold were lost.
- With this G5 fix + unchanged #1744 head `8fee2f2a`: **5 passed, 4 failed** across the helper and recovery tests. Missing public metadata now causes exit 78; the recovery dependency is intentionally unresolved, not presented as green.
- With this G5 fix + #1744 + an **isolated, uncommitted G7 interface prototype** returning the active record on resume/fallback: **74 passed, 2 skipped, 40 warnings, 36 subtests passed in 219.23s (0:03:39)**. This run includes the new helper/recovery tests, four existing G5 checkpoint/attempt/rollback files, G7 monitoring tests and G8 adapter tests.
- The G7 prototype is not in this PR, not merged, and not an approved distributed contract. Repeat joint validation against the actual G7 revision before marking ready.

## Actual published interface validation: 9 December 2026

Current main `2d06ead74c6aed06d53de978e9199d5500dceaea`, G5 code `13543c01dd6bfa3a33c3399c092db61196720df4`, and actual G7 #1755 `88ca7a3d5e8969475a0cf19c95b10575cf4f1ac0` combined cleanly in a fresh isolated checkout. No prototype was applied. Result: **74 passed, 2 skipped, 40 warnings, 36 subtests passed in 135.09s (0:02:15)**, no failures; the two skips are CUDA-only. Coverage is the nine new helper/recovery tests, four existing G5 checkpoint/attempt/rollback test files, G7 monitoring tests and G8 adapter tests. The existing real G5/G7/G9/G8 metadata-handoff test is included. This is focused validation, not the complete team suites.

All five recovery cases now pass with the published interface, including the subsequent committed/native resume checks and refusal to open the external writer. This supersedes the prototype for joint-interface evidence. #1755 was open, not merged at this update; keep this PR draft pending the actual dependency landing and remaining G5/G8 reviews. The logger hold remains.

Explicit rollback step/token values are equivalent to the previous code: immediately after restore, `completed = info["step"]` and `tokens = info["tokens"]`, before the event is created. Existing AdamW/Muon rollback integration tests compare the source path and event token count to restored history. No extra trainer change was required for this review point.

Runtime remains Windows, one CPU process, PyTorch 2.14.1+cpu. GPU/distributed/S3/Slurm/live ClickHouse paths and production acceptance were not tested. G7's separate multi-rank tests are reported on #1755, not claimed as our local result. No compatibility bypass or change to the agreed rollout boundary is introduced.

## Rebased merged-main validation: 9 December 2026

Rebased code `6b0f20eece8af4acad8061f9948b73ad6ec74e92` on merged main `90a51169723f6ba3ef0f992d453798145929cce5`: **74 passed, 2 skipped, 40 warnings, 36 subtests passed in 114.96s (0:01:54)**, no failures. Both skips are CUDA-only. Same focused helper/recovery, existing G5 checkpoint/attempt/rollback, G7 monitoring and G8 adapter files as the actual-interface run above, including the G9 metadata handoff. All five recovery cases pass. No separately applied G7 changes or prototype is present.

This supersedes the pre-merge dependency state: #1755 is now in main. Following TSAI's request on #1750, the dependency and rerun conditions for ready-for-review are met. Permanent quality exclusion, the logger hold, the strict source-hash rollout boundary and the remaining G5/G8 review requests are unchanged. This one-CPU-process validation does not establish GPU, distributed or production acceptance.
