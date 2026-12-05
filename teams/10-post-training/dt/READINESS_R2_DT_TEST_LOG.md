# T10 R2 Deletion Tuning test log

Author: `f20201351h-maker`. Tested upstream main at `0a98dcbd7f713557b9cec76e8495267d40f186ce` with the test launcher change in this PR.

Upstream #1250 already changed `tiny_g5()` to import `week2.model` as a package, resolving the relative `.arch_arms` import. The original eleven import errors are absent on this base. The remaining local failures came from the dry-run job-chain fixture putting a Python executable path containing spaces in a shebang. A shell wrapper now invokes that exact interpreter with quoted arguments. Missing fixture logs also report the shell error directly.

## Fixture

The routing test requires a checkpoint built with the exact Team 5 source. An older checkpoint was rejected by the source hash check before model load. The replacement used the current Team 5 trainer, two optimizer steps on synthetic text, four experts with top-2 routing, two layers, hidden width 32, 64-token context, batch size 1, seed 1234, and FP32. It uses the frozen p1536 tokenizer (SHA-256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`) and the tracked P32 byte table. No benchmark or private training rows were used.

From the repository root, set `RUN_ROOT` to a fresh scratch directory and `TOKENIZER` to the matching local tokenizer file. Use Python 3.12 with PyTorch 2.14.1, pytest 9.2.0, Transformers 5.22.1, tokenizers, NumPy, PyYAML, Jinja2, safetensors 0.8.0, zstandard 0.25.0, gguf 0.19.0 and kronecker-embeddings 0.1.1.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
T5=teams/05-architecture
T10=teams/10-post-training
TABLE=teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz
mkdir -p "$RUN_ROOT/staging/experiments"
cp -R "$T5/configs" "$RUN_ROOT/staging/"
cp "$T5/experiments/plan_v1.md" "$RUN_ROOT/staging/experiments/"
cp "$TOKENIZER" "$RUN_ROOT/tokenizer_p1536.json"
cat > "$RUN_ROOT/staging/configs/arms/r2_standin.yaml" <<'YAML'
inherit: kas_v2_smoke.yaml
intended:
  arm: r2-standin
model:
  block_size: 64
  moe:
    dispatch: loop
    bias_gamma: 0.01
YAML
python - "$RUN_ROOT" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
(root / "train.txt").write_text("The amber prism rotates clockwise. " * 128)
(root / "validation.txt").write_text("A blue cube rolls across the floor. " * 32)
PY
python "$T5/harness/train_week2.py" \
  --config "$RUN_ROOT/staging/configs/arms/r2_standin.yaml" \
  --runtime "$RUN_ROOT/staging/configs/runtime.yaml" \
  --tokenizer-release frozen-p1536 --tokenizer "$RUN_ROOT/tokenizer_p1536.json" \
  --byte-table "$TABLE" --train-data "$RUN_ROOT/train.txt" \
  --heldout-data "$RUN_ROOT/validation.txt" --device cpu --smoke \
  --smoke-steps 2 --smoke-batch-size 1 --seed 1234 --run-id t10-r2-fixture --out "$RUN_ROOT/run"
python "$T10/capstone/make_adapter_config.py" --g5-root "$PWD" \
  --run-folder "$RUN_ROOT/run" --tokenizer "$RUN_ROOT/tokenizer_p1536.json" \
  --byte-table "$TABLE" --out "$RUN_ROOT/adapter.yaml"
export G10_STANDIN_RUN_FOLDER="$RUN_ROOT/run"
export G10_STANDIN_ARTIFACTS="$RUN_ROOT"
export G10_STANDIN_ADAPTER="$RUN_ROOT/adapter.yaml"
```

## CPU

Executed both commands from the checkout root with `CUDA_VISIBLE_DEVICES=""`. The second command includes the first suite. Wall time and maximum process RSS came from `/usr/bin/time -l`.

```bash
/usr/bin/time -l python -m pytest -q -rs --tb=short teams/10-post-training/dt
```

```text
83 passed, 1 warning in 8.58s
9.22 real
1136099328 maximum resident set size
```

The DT directory includes 11 test files:

- Under `dt/tests/` the routing stand-in, ladder, mask, mask anatomy, paper size table, and regulariser backward tests.
- At the `dt/` root the optimizer and recompute benchmark smoke, gradient coverage, Lab 5 DT compatibility, Lab 5 DT study, and Lab 5 GRPO and cache tests.

The entire DT directory ran with zero failures and zero skips. This includes the perturbation-based comparison of calibration routing against Team 5's eval forward, with the trained bias enabled and with bias disabled.

The broader command includes the capstone SFT, restart, router and checkpoint tests, the dry-run comparison and job chain, and the RL mask and DT-then-RL tests.

```bash
cat > "$RUN_ROOT/run_tests.sh" <<'BASH'
t10=teams/10-post-training
python -m pytest -q -rs --tb=short --disable-warnings \
 "$t10/dt" \
 "$t10/capstone"/test_{dryrun2_dt_compare,dryrun2_job_chain,forget_bpb_kept,mismatch_g5_routing,sft_g5_recompute_and_unseen,sft_g5_resume,sft_g5_resume_team7,sft_job_dt,sft_router_freeze,keep_weights,keep_weights_adapters,keep_weights_check,keep_weights_real_model,keep_weights_wiring,router_bias_kas}.py \
 "$t10/capstone/rehearsal_20261130/test_rehearsal.py" \
 "$t10/rl-loop"/test_{dr2_template_config,dt_rl,dt_then_rl_analysis,logprob_gate,task11_kas_mask}.py \
 "$t10/rl-loop/pilots/grpo_dt_compare_20261129/test_compare.py"
BASH
/usr/bin/time -l bash "$RUN_ROOT/run_tests.sh"
```

```text
=========================== short test summary info ============================
SKIPPED [5] teams/10-post-training/capstone/test_sft_g5_resume.py:153: needs a CUDA GPU
SKIPPED [4] teams/10-post-training/capstone/test_sft_g5_resume.py:209: needs a CUDA GPU
SKIPPED [4] teams/10-post-training/capstone/test_sft_g5_resume_team7.py:117: needs a CUDA GPU
SKIPPED [5] teams/10-post-training/capstone/test_sft_g5_resume_team7.py:582: needs a CUDA GPU
SKIPPED [1] teams/10-post-training/capstone/test_sft_router_freeze.py:417: stand-in uses the loss-free balancer; forward's topk then reads biased scores
348 passed, 19 skipped, 190 warnings in 250.55s (0:04:10)
251.31 real       199.33 user        49.44 sys
1247576064  maximum resident set size
```

The CPU run skipped 18 CUDA cases. The remaining skip requires an unbiased stand-in; the run above used the biased stand-in required by the other routing checks.

A second fixture with `bias_gamma: 0.0` and otherwise identical settings ran the untested case separately.

```bash
G10_STANDIN_ADAPTER="$UNBIASED_RUN_ROOT/adapter.yaml" python -m pytest -q -rs --tb=short --disable-warnings \
  teams/10-post-training/capstone/test_sft_router_freeze.py::test_real_standin_prehook_matches_its_moe_forward
```

```text
1 passed in 2.71s
```

Across both CPU runs, 349 distinct tests passed, 0 failed, and 18 require CUDA.

## Linux CPU preflight in the CUDA image

Used the same checkout, Python 3.12 and PyTorch 2.14.1 with the CUDA 13.0 build. The image built the same synthetic stand-in once on CPU. The preflight validated the stand-in, the mask suite, the patched shell fixture, and interruption and resume through Team 7.

```bash
python -m pytest -q -x -rs --tb=short --disable-warnings --durations=5 \
  teams/10-post-training/dt/tests/test_g5_eval_routing_standin.py \
  teams/10-post-training/dt/tests/test_mask.py \
  teams/10-post-training/capstone/test_dryrun2_job_chain.py \
  teams/10-post-training/capstone/test_sft_g5_resume_team7.py::test_crash_and_resume_through_team7_equals_uninterrupted
```

```text
44 passed, 12 warnings in 66.18s (0:01:06)
wall_seconds=68.42 child_max_rss_kib=3560476
```

## Cloud CUDA GPU (24 GB class, 22.08 GiB visible)

Executed in the same Linux Python 3.12 / PyTorch 2.14.1+cu130 image with `CUDA_VISIBLE_DEVICES` active (`22.08 GiB` device memory) against the same synthetic stand-in fixture (`G10_STANDIN_RUN_FOLDER`, `G10_STANDIN_ARTIFACTS`, `G10_STANDIN_ADAPTER`).

### 1. Entire `teams/10-post-training/dt` directory on CUDA GPU

```bash
python -m pytest -vv -x -rs --tb=short --disable-warnings --durations=5 teams/10-post-training/dt
```

```text
83 passed, 1 warning in 21.43s
sampled_device_used_mib=193 samples=44
wall_seconds=23.15 child_max_rss_kib=3946356
```

### 2. All 18 CUDA-gated Deletion Tuning, SFT, and Team 7 crash/resume parity tests

```bash
python -m pytest -vv -x -rs --tb=short --disable-warnings --durations=5 \
  teams/10-post-training/capstone/test_sft_g5_resume.py \
  teams/10-post-training/capstone/test_sft_g5_resume_team7.py \
  -k cuda
```

```text
teams/10-post-training/capstone/test_sft_g5_resume.py::test_crash_and_resume_equals_uninterrupted_on_cuda[full] PASSED
teams/10-post-training/capstone/test_sft_g5_resume.py::test_crash_and_resume_equals_uninterrupted_on_cuda[full-muon] PASSED
teams/10-post-training/capstone/test_sft_g5_resume.py::test_crash_and_resume_equals_uninterrupted_on_cuda[lora] PASSED
teams/10-post-training/capstone/test_sft_g5_resume.py::test_crash_and_resume_equals_uninterrupted_on_cuda[dt] PASSED
teams/10-post-training/capstone/test_sft_g5_resume.py::test_crash_and_resume_equals_uninterrupted_on_cuda[dt-muon] PASSED
teams/10-post-training/capstone/test_sft_g5_resume.py::test_crash_and_resume_with_dropout_on_cuda[full] PASSED
teams/10-post-training/capstone/test_sft_g5_resume.py::test_crash_and_resume_with_dropout_on_cuda[full-muon] PASSED
teams/10-post-training/capstone/test_sft_g5_resume.py::test_crash_and_resume_with_dropout_on_cuda[lora] PASSED
teams/10-post-training/capstone/test_sft_g5_resume.py::test_crash_and_resume_with_dropout_on_cuda[dt] PASSED
teams/10-post-training/capstone/test_sft_g5_resume_team7.py::test_crash_and_resume_through_team7_with_dropout_on_cuda[full] PASSED
teams/10-post-training/capstone/test_sft_g5_resume_team7.py::test_crash_and_resume_through_team7_with_dropout_on_cuda[full-muon] PASSED
teams/10-post-training/capstone/test_sft_g5_resume_team7.py::test_crash_and_resume_through_team7_with_dropout_on_cuda[lora] PASSED
teams/10-post-training/capstone/test_sft_g5_resume_team7.py::test_crash_and_resume_through_team7_with_dropout_on_cuda[dt] PASSED
teams/10-post-training/capstone/test_sft_g5_resume_team7.py::test_real_standin_killed_and_resumed_through_team7_equals_unbroken[cuda-full] PASSED
teams/10-post-training/capstone/test_sft_g5_resume_team7.py::test_real_standin_killed_and_resumed_through_team7_equals_unbroken[cuda-full-muon] PASSED
teams/10-post-training/capstone/test_sft_g5_resume_team7.py::test_real_standin_killed_and_resumed_through_team7_equals_unbroken[cuda-lora-markers] PASSED
teams/10-post-training/capstone/test_sft_g5_resume_team7.py::test_real_standin_killed_and_resumed_through_team7_equals_unbroken[cuda-dt-muon-recompute] PASSED
teams/10-post-training/capstone/test_sft_g5_resume_team7.py::test_real_standin_killed_and_resumed_through_team7_equals_unbroken[cuda-markers] PASSED
18 passed, 82 deselected, 6 warnings in 158.75s (0:02:38)
sampled_device_used_mib=1405 samples=305
wall_seconds=160.19 child_max_rss_kib=4979276
```

## Overall Summary

| Suite | Hardware | Passed | Failed | Skipped | Elapsed | Peak Memory |
|---|---|---:|---:|---:|---:|---|
| `teams/10-post-training/dt` (11 test files) | CPU | 83 | 0 | 0 | 8.58 s | 1.06 GiB RSS |
| Extended DT + capstone SFT/resume/router + RL mask (biased + unbiased stand-in) | CPU | 349 | 0 | 18 (CUDA-only) | 253.26 s | 1.16 GiB RSS |
| `teams/10-post-training/dt` (11 test files) | 24 GB cloud CUDA GPU (`22.08 GiB`) | 83 | 0 | 0 | 21.43 s | 193 MiB GPU / 3.76 GiB RSS |
| All 18 CUDA-gated DT/SFT/Team-7 crash-resume parity tests | 24 GB cloud CUDA GPU (`22.08 GiB`) | 18 | 0 | 0 | 158.75 s | 1,405 MiB GPU / 4.75 GiB RSS |
| **Combined distinct coverage** | **CPU + 24 GB cloud CUDA GPU** | **367** | **0** | **0** | | |

