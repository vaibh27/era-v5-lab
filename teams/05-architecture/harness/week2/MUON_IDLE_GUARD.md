# Native Muon idle guard: review verification

The exact-zero predicate leaves idle weights and populated momentum unchanged and
retains absent state for never-used parameters. The first-idle regression now
serializes and reloads the optimizer before checking first activation. The native
update reference documents its maintenance requirement.

## Selection timing

Run from the repository root:

```
python teams/05-architecture/tests/benchmark_muon_idle_guard.py --device cpu
python teams/05-architecture/tests/benchmark_muon_idle_guard.py --device cuda
```

The benchmark runs the actual fused MoE forward/backward first: 16 experts,
width 32, hidden 48, top-k 2, one shared expert, 64 tokens, FP32, seed 0. Expert
3 is excluded by the selection bias. All 52 parameter gradients exist, with
three exact-zero expert matrices. It compares the original None-only selection
with the PR's exact predicate, using 10 warmups and the median of five repeats
of 50 selections. Repeat order alternates. CPU uses one Torch thread; CUDA is
synchronized before and after each timed repeat. The zero checks in the timed
CUDA loop retain their inherent host synchronization.

| Environment | None-only selection | Guard selection | Incremental time |
| --- | ---: | ---: | ---: |
| Windows CPU, Torch 2.14.1+cpu | 0.0102 ms | 0.4788 ms | 0.4685 ms |
| Windows, an 8 GB laptop GPU, Torch 2.5.1 | 0.0229 ms | 6.3600 ms | 6.3371 ms |

These are host wall-clock timings per mask/selection pass, not device-event
kernel times. The CUDA number includes synchronization overhead. Backward,
state updates, Newton-Schulz and full training are excluded. This small workload
shows material guard overhead, especially on this GPU; no negligible-overhead or
training-throughput claim is made. GPU timing uses the existing CUDA environment;
CPU correctness uses the project's pinned Torch 2.14.1 in a separate environment.
A current-version training-GPU performance run remains outside this measurement.

## Checkpoint dependency

Combined verification uses #945 at 8a7783ca and #955 at a09c78de with this guard.
The older Torch 2.5.1 restore failures do not reproduce on pinned Torch 2.14.1.
#945 must land before this guard; its review conditions still apply. The focused
combined run covers all 15 guard tests, both G5 resume cases and Team 7 T32-T34.
This does not claim GPU/FSDP checkpoint validation.

Latest combined verification after the serialization test changes:

```
python -m pytest teams/05-architecture/tests/test_week2_team7_checkpoints.py teams/05-architecture/tests/test_week2_muon_idle.py teams/07-infrastructure/support/tests/test_ckpt.py -k "Team7CheckpointTests or test_week2_muon_idle or t32 or t33 or t34" -q --tb=short
# 30 passed, 40 deselected, 10 subtests passed in 47.21s
```

Environment: Windows CPU, Torch 2.14.1+cpu, one thread. Both previously failing
G5 resume cases pass. This is focused verification, not the full repository suite.

## Full Team 5 verification after current-main integration

Current main `d3fb672bc4c5ffdea4678571683f53397ab6f6f3` includes #945. Applied
this guard and corrected the stale `test_week2_kas_terms` ownership expectation:
2D head matrices use Muon, 1D bias/unigram use AdamW (#913). No optimizer behavior
was changed for that correction. The old expectation failed identically on
unmodified main and main plus this guard.

Windows CPU, Torch 2.14.1+cpu, one OMP/MKL thread, bytecode disabled:

```
python -m pytest teams/05-architecture/tests -q --tb=short
# 324 passed, 12 skipped, 88 subtests passed in 101.86s
```
