# Results

| File | What | GPU | Commit |
|---|---|---|---|
| `baseline_v0.md` | Gate 1 baseline: two runs within 5%, normal and MTP pairs | A100-SXM4-40GB | `f1ed7f2` |
| `slowest5_v0.md` | The five slowest parts of the step, each with a trace and a week-2 idea | A100-SXM4-40GB | `f1ed7f2` |
| `repeat_check_v1.md` | The 5% repeat check on hosts other than Colab (week 2) | several, named per section | named per section |
| `speed_v1.md` | Gate 2 evidence: baseline, CE A/B, MoE dispatch | named per row | named per row |
| `gate2_proposal.md` | Gate 2 Week-2 handout: Sat-14 ask + evidence pointers | n/a (points at pack rows) | tip `g6/dev` after #68 |
| `headloss_fwd_t4.md` | Part 6 (`fwd:head+loss`) profile, torch vs chunked CE | Tesla T4 | `7bc8bee` |
| `profile_dryrun1.md` | Week-3 Gate 3: full-width dry run 1 profiler + Nsight | _awaiting TSAI_ | stub on `g6/dev` |
| `speed_dryrun1.md` | Week-3: MoE dispatch / a2a / ckpt + per-rank / slow ranks | _awaiting TSAI_ | stub on `g6/dev` |
| `kernels_dryrun2.md` | Week-3: proposed dry-run-2 kernels, each with a test | n/a until pairs PASS | stub on `g6/dev` |
| `checkpoint_dryrun1.md` | Week-3: dry run 1 checkpoint save timing (TSAI job; §3 of `speed_dryrun1.md` cites it) | TSAI job GPU (not named) | TSAI job [#485](https://github.com/theschoolofai/era-v5-lab/pull/485) (no SHA posted) |
| `speed_model_compile_gate2_t4.md` | Gate 2: opt-in full-model `torch.compile`, preliminary Kaggle evidence (not TSAI-validated) | Kaggle Tesla T4 | prototype source `4a1fd315` (needs a rerun on the PR code) |
| `b5_performance_validation_report.md` | B5 loader primitives: correctness validated, prefetch gain not demonstrated (2026-11-11) | Colab CUDA runner (named in the report) | primitives at `df2b9e098e` / `0968eb8f11`; bench run `commit: null` (Colab ZIP, no Git checkout) |
| `speed_dryrun2.md` | W4 dry run 2 switch A/Bs (SDPA, caches, compile, micro-batch, fused, grouped_mm) + W5 fills: #805 TSAI A/B, #869 wall split, Muon NS cost | named per row (Modal A100-80GB; TSAI #805 GPU not reported) | named per row |
| `design3_packing.md` | W5 Design 3 bring-up: window vs packed rows (mask / no mask), scored tokens/s and provisional bpb | Colab Tesla T4 (fp16) | run `9d25e2d`, merged `203a6ad` ([#940](https://github.com/theschoolofai/era-v5-lab/pull/940)) |
| `design6_waste.md` | W5 Design 6 bring-up: GPU idle / loader stalls within steps; #869 outside-step wall split | Colab Tesla T4 (+ the #869 TSAI record) | run base `081b6ef` (dirty: only `waste.py` + `test_waste.py` added), merged `228bf52` ([#920](https://github.com/theschoolofai/era-v5-lab/pull/920)) |
| `v4_1b/README.md` | Lab 5 1(b): V4 body + KAS v2 head baseline pin — three rates, peak mem, rule 6; bpb pending (synthetic ids), not the official 1(b) | RTX 5070 Ti 16 GB | pin `4c65fc06`, merged `c7f241e3` ([#995](https://github.com/theschoolofai/era-v5-lab/pull/995)) |
| `v4_1c/README.md` | Lab 5 1(c): fold + fused CE on the 1(b) pin, batch 1 and 2 | RTX 5070 Ti 16 GB | runs `73ba0c4e`, merged `a6a8cc08` ([#1123](https://github.com/theschoolofai/era-v5-lab/pull/1123)) |
| `v4_1c_kas_v10/README.md` | Lab 5 1(c): fused KAS head kernel (kas_v10) in the V4 step, 3.66x the pin's scored tokens/s | one 16 GB CUDA GPU | runs `3ea41863`, merged via [#1219](https://github.com/theschoolofai/era-v5-lab/pull/1219) |
| `kas_head/v10.md` | Lab 5 TSAI head-speed task: fused KAS v2 head + softcapped CE (`kas_v10`) alone vs dense/fold/gather arms, d 768 / 4096 | Modal A100-SXM4-80GB | rows run at `779e9c5f` (clean tree), merged via class [#1167](https://github.com/theschoolofai/era-v5-lab/pull/1167) |
| `prefetch_wait_v1.md` | Mixture loader wait with `runtime.prefetch` 0 vs 1 on corpus-v1, split into next / split / copy (#1265 follow-up) | one cloud GPU | `1e0e03ed` |

The v0 pairs are `baseline_v0` + `baseline_v0-run2` and `mtp_v0` + `mtp_v0-run2` (`model.mtp=true`). Their run JSONs,
JSONL sidecars, part traces and logs are in the gist https://gist.github.com/vaibh27/574990425455e4a9cb64822f14e3d85b.

## `runs/`

Where bench writes each run: `<tag>.json` + `<tag>.md`, the live `<tag>.jsonl` sidecar (`gpu_sample` and
`step_timing` events, for G8; `docs/METRICS.md`) and `<tag>_parts/`, one small Chrome trace per slowest part (open it
in https://ui.perfetto.dev or `chrome://tracing`).

Do not commit `runs/` by default; share run files as a gist. The exception is the run files a result page links to
(today the `t4_headloss*` files for `headloss_fwd_t4.md`). Each must be plain JSON or Markdown under 5 MB (pr-guard
refuses `.gz` files and files over 5 MB).

Full profiler traces go to `~/.cache/era-perf/traces/`, outside the repo. Never write them under `results/`.

Every result names its GPU and commit. A number without both does not count.
