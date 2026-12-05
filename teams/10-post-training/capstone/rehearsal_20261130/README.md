# TSAI rehearsal, 30 Nov 2026 (Lab 5, Team 10)

The SFT comparison and the DT-then-RL rehearsal on small public models with short runs, plus the router-freeze proof
on Team 5's MoE class. Surrogate models only; nothing here is a capstone setting. Results:
`results/tsai_rehearsal_20261130.md`, evidence in `results/tsai_rehearsal_20261130_evidence/`.

Needs `g10-week5-gate` / `main` at or after #1022 (`rl-loop/train.py` `stop_id`, `rl-loop/policy.py`
`neutral_generate_kwargs`, `capstone/kaggle_e2e/stage.py`). On legacy `g10-week5-post-training` alone the tests skip
with that reason.

| File | What it does |
|---|---|
| `reh_common.py` (named `common.py` until 1 Dec; renamed, contents unchanged, because `common` is Team 7's package name and the two clashed in one test session) | pins, the arm table and RL settings (the values that ran), hashing, the resume verdict, dev-only rate selection, the leak scan |
| `prep_public.py` | pinned downloads, Team 9 decontamination, hash splits, convert + retok at 1,024 tokens, leak checks L1 to L5, gates G0-1 to G0-4 |
| `run_sft_arm.py` | one arm through `sft/bench/train.py`; optional kill after a saved state (`os._exit(86)`) and resume; fresh-process restore check |
| `eval_arm.py` | `sft/bench/evaluate.py` for test, format and dev in their own processes; per-row NLL and the `<\|im_end\|>` closure probe |
| `canary.py` | export of the four keep-canary files from an HF bench DT arm, fresh-process verify, vectorised regrowth count |
| `run_rl.py` | RL input folder (G10 template, neutral decoding config, prompt parity), RL calls with a weight-hash check before each, kill and resume, final model, the swap test |
| `moe_chain.py` | Part C: Team 5 stand-in, adapter config, three `sft_g5.py` arms, canary, toy RL with one resume, router and bias proof |
| `bench_reh.py` | matched before/after timing harness for `eval_arm.py`, `canary.py`, and `moe_chain.py` |
| `collect.py` | every check of the registration from raw files; evidence, `checks.json`, results file, `SHA256SUMS`; leak scan |
| `test_rehearsal.py` | offline CPU tests; each checker has a failing case |

## Repeat the CPU half (Mac or any CPU box; FP32, one thread)

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 G10_SURROGATE_PROFILE=smollm2
cd teams/10-post-training/capstone/rehearsal_20261130
python -m pytest -q test_rehearsal.py
python prep_public.py --work W --model smollm2
python run_sft_arm.py train --prep W/prep --model-dir W/src/model --arm A2 --out W/sft/A2 --device cpu --steps 6 --batch-target-tokens 400
python run_sft_arm.py train --prep W/prep --model-dir W/src/model --arm A2 --out W/sft/K_full --device cpu --steps 6 --batch-target-tokens 400 --save-every 2 --kill-after-state-step 4
python run_sft_arm.py train --prep W/prep --model-dir W/src/model --arm A5 --out W/sft/A5 --device cpu --steps 6 --batch-target-tokens 400
python canary.py export --arm-dir W/sft/A5 --out W/keep_canary/dt
python canary.py verify --canary W/keep_canary/dt --report W/sft/A5/train_report.json --out W/keep_canary/verify.json
python run_rl.py rl-input --arm-dir W/sft/A5 --canary W/keep_canary/dt --prep W/prep --out W/rl_in/dt
python run_rl.py run --name B1 --toy --rl-in W/rl_in/dt --canary W/keep_canary/dt --prep W/prep --out W/rl/B1 --device cpu \
  --train '{"steps":4,"prompts_per_step":4,"k":4,"max_new":32,"screen":null,"state_every":2,"eval_every":2,"eval_k":1,"sampler_max_rows":16,"micro_rows":4}' --kill-after-step 3
```

Part C on CPU (private inputs named in an `inputs.json`: tokenizer, byte table, pre-training rows, held-out, overlay, SFT rows):
`moe_chain.py standin`, `adapter`, `sft --arm full|lora|dt`, `canary`, `rl`, `prove`, each with `--device cpu`.

## The GPU half

Run on a 24 GB Colab GPU with `G10_SURROGATE_PROFILE=qwen3`, the same scripts without `--steps`/`--batch-target-tokens`
(the arm table in `reh_common.py` is the full size) and `--device cuda`. The stage order was: prep and Team 10's tests;
a smoke of every method; A0 and A1 to A6; dev selection, A7 to A9, the killed-and-resumed full FT and LoRA arms; the
canary and RL input folders; B1 (killed after the step-7 row, resumed), B4, B2, B3; the final model's regrowth count and
evaluation; Part C on the GPU. The exact commands of every run are in each output folder (`arm_run.json`,
`rl_run.json`, `config.yaml`) and in the evidence folder.

## Defects this found in the existing harness (reported, not fixed here)

B1 the HF bench's DT mask files are not the pair `keep_zero` reads; B2 `--save-every` is refused for DT; B3
`capstone/sft_g5.py` has no mid-run resume; B4 `model.init_state` cannot load a tied-head model; B5 a resumed HF run
is bound to a path, not to the weights' hash; B6 the bench saves the base chat template; B7 the bench evaluator does
not neutralise `repetition_penalty`; B8 `capstone/run_standin_smoke.py` wrote hard-coded numbers on `f8e71dd5` (fixed on
`g10-week5-gate` by PR #210; never imported or called here). Details and reproductions are in the results file.
