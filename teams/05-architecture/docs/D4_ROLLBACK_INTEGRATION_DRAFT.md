# D4 draft: explicit committed-step restore

Updated against main `d8b31175` on 2 Dec 2026. #847 remains draft. The proposed
trainer option is `--from-step` only; no skip, branch-creation or environment
change flags are added. This document supersedes the old four-flag proposal.

## Review decisions

G7 recommended starting with the existing `Checkpointer.restore(from_step=...)`
interface. The G5 lead has reviewed the narrowed revision but has not approved
it. [TSAI's ruling](https://github.com/theschoolofai/era-v5-lab/pull/847#pullrequestreview-6096785236)
requires rollback lineage to remain excluded from quality comparisons, retaining
`DRAFT_ROLLBACK_NOT_A_QUALITY_RESULT`. The launcher job-status check requested by
that ruling has merged in #956. That does not constitute G5 approval of D4 or
enable a rollback route in the launcher.

## Trainer contract

Use `--resume-committed --from-step N`, the same run ID/store, and a fresh output
directory. N is nonnegative, including zero. Fresh/native resume and
`--checkpoint-at-start` cannot be combined with this option.

G7 claims ownership and selects the newest journal entry at exactly N, across
branches. A missing, corrupt or incompatible explicit selection fails without
falling back to another step. Subsequent saves continue on the restored branch
under the new epoch; there is no source-branch selector or destination branch.
The source/continuation contract still needs G7/G5 agreement. Ordinary committed
resume without the option retains its latest-good/fallback behavior.

Integrity, tensor/optimizer, RNG, probe, sampler and exact G5 training identity
checks remain in force. This refresh preserves main's growth metadata, protected
routing-window and router-optimizer compatibility checks; it does not bypass them.

Main now offers `--resume-allow-change` for ordinary smoke committed resumes.
D4 does not adopt that override: reject it with explicit `--from-step`, and stop
later rollback-lineage resumes using it before training or external logging.
Ordinary non-rollback smoke resumes retain main's existing behavior. This keeps
the narrowed proposal's strict-identity policy without changing G7 or the loader
adapter. There is no automatic migration of older checkpoints.

## State, history and quality

Loss/metric history, elapsed training time and token counts come from the selected
checkpoint. Trace lengths and metric steps must agree with its committed step.
Rollback provenance records source path, step, tokens and restored branch, with
`replay_guaranteed: false`. It persists in later committed and native resumes.
Rollback lineage is never eligible for quality comparison and retains the TSAI
manifest stamp. Prior checkpoint files and attempt outputs are preserved.

A zero-update restore reports the selected checkpoint path without publishing a
duplicate. Subsequent updates use normal saves, fencing and watchdog behavior.
Pinning and retention are G7 operations responsibilities; no procedure is removed.

## Monitoring status

[G9's review](https://github.com/theschoolofai/era-v5-lab/pull/847#issuecomment-7236199643)
confirms its checkpoint watcher needs no additional trainer metadata for this
scope. #896 merged fixes for recommitted steps and an old final checkpoint after
rollback. Scores are keyed by checkpoint path/epoch, preserving earlier scores.

G8 still needs to agree attempt-history ingestion and rollback lag accounting.
At this pinned main, eval_lag uses the run's newest scored step and returns zero
while training is below it, which can delay detecting a stopped watcher after
rollback. Each new attempt also needs its own watch_jsonl ingestion identity
mapped to the logical eval run. Those monitoring fixes belong to G8 coordination,
not a new checkpoint identity invented by G5.

Until agreement, explicit rollback with `--logger-factory` is refused before input
loading. Subsequent rollback-lineage resumes stop before opening the external
writer. Local metrics remain available. The hold is not removed by #896 alone.

## Launcher and D3 boundary

Current main still rejects `--from-step` in the production launcher. G7 must review
and enable an explicit committed-resume allowlist/route and operations procedure
once trainer support is accepted. #956's claim-only owner check does not by
itself authorize rollback over committed progress. The previous attempt must be
confirmed stopped; uncertain status remains a hold.

#826 is a separate initialization change: candidates/precheck, claim, candidates
again, then a step-zero commit barrier. D4 uses committed restore and must not call
that initialization adapter. Test each PR independently and the pair together.
The new-run-ID workaround for an uncommitted claim is not a rollback procedure.

## Validation and remaining work

Use PyTorch 2.14.1+cpu for local regression evidence. CUDA 2.14, real Slurm,
object-store and target-filesystem validation are not claimed. Earlier counts
against old main/#820 are historical, not validation of this refresh.

Current-refresh results are recorded below. Pending: G5 lead agreement
on narrowed behavior, G7 checkpoint/launcher/operations review, G8 monitoring
agreement, confirmed store and target-environment acceptance. Do not mark D4/C13
closed or infer deployment approval from local tests.

## Current-main validation (2 Dec 2026)

Pinned main: `d8b31175`. Functional merge revision: `4aef51e2`.
PyTorch 2.14.1+cpu: standalone rollback and checkpoint tests passed with
**8 passed, 3 skipped, 22 subtests passed**. Standalone skips include the
joint-D3 case and two CUDA-only cases. The strengthened invalid-option
regression, using otherwise valid store/run options, passed independently
with **1 passed, 10 subtests passed**.

Combined with refreshed D3, full G5/G8 tests plus both G7 T33 cases passed:
**646 passed, 20 skipped, 160 subtests passed**. Focused combined recovery,
rollback, checkpoint, watchdog, G8 and T33 tests passed with **36 passed,
2 skipped, 36 subtests passed**. Includes ordinary smoke override compatibility
and refusal of that override for explicit or inherited rollback lineage.

Current Linux launcher/queue tests passed with **58 passed**. A separate
CUDA 2.5.1 fixture bridge verified the --from-step production hold, alongside
fresh/resume and claim-only holds. No enabled rollback route, CUDA 2.14, S3 or
target-cluster acceptance is claimed. Scoped diff checks against main passed.
