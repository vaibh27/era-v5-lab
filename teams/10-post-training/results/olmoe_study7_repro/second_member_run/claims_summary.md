# Study 7 reproduction

> #1072 public-model method study. allenai/OLMoE-1B-7B-0125-Instruct@b89a7c4b, MBPP full@4bb6404f official train-only RL pool and test-only held-out. No MBPP item enters capstone data pools, templates or SFT/RL sets. Results apply to this public checkpoint and run setting.

## Run

| Field | Value |
|---|---|
| mode | "public-model reproduction measurements" |
| command | "python teams/10-post-training/results/olmoe_study7_repro/reproduce_study7_claims.py --tier L --claims 1,2,3,4 --seed 1234" |
| git_commit | "0b06fbfb538ea6d22982c8fa44bad48e7d049fd4" |
| source_dirty | false |
| seed | 1234 |
| hardware | {"compute_capability": "8.9", "cuda": "12.8", "device": "CUDA", "memory_gib": 47.51, "multiprocessors": 142, "peak_allocated_gib": 17.949, "peak_reserved_gib": 18.383} |
| versions | {"torch": "2.10.0+cu128", "transformers": "5.22.1"} |
| configuration | {"chunk_rows": 16, "diagnostic_prompts": 24, "eval_k": 2, "k": 8, "max_new": 192, "micro_rows": 4, "prompts_per_step": 16, "steps": 8, "temperature": 1.0, "tier": "L", "trainable": "\\.self_attn\\.(q_proj&#124;v_proj)\\."} |
| model_revision | "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e" |
| verified_weight_shards | 3 |
| dataset_revision | "4bb6404fdc6cacfda99d4ac4205087b89d32030c" |

## Claim 1 - Stage 0d gradient rotation

```json
{
  "cos_D_tis_D_none": 0.9802157693134073,
  "cos_V_mask_V_all": 0.9002452101942585,
  "masked_fraction": 0.012230171833914267,
  "masked_tokens": 200,
  "mixed_groups": 11,
  "rESS": 0.9976288501620486,
  "tis_clip": 2.0,
  "tokens": 16353
}
```

## Claim 2 - Stage 0c decode and teacher-forced routing

```json
{
  "decode_vs_teacher_forced": {
    "k3": 0.0012744259189405955,
    "max_abs_logprob_gap": 1.4977881908416748,
    "mean_abs_logprob_gap": 0.014607249666430096,
    "outside_band_share": 0.012613410046470458,
    "tokens": 36152,
    "top1_flip_share_by_layer": [
      0.004425757911042266,
      0.006140739101571144,
      0.006832263775171498,
      0.00962602345651693,
      0.00962602345651693,
      0.010068599247621155,
      0.013692188537287011,
      0.012973002876742643,
      0.014273069263111308,
      0.018228590396105332,
      0.014660323080327506,
      0.014328391236999336,
      0.017149811905288782,
      0.015739101571144058,
      0.017454082761672936,
      0.019086080991369773
    ],
    "topk_set_flip_share_by_layer": [
      0.02951427306926311,
      0.048240761230360696,
      0.05026001327727373,
      0.055045364018588186,
      0.05402190750165966,
      0.0511728258464262,
      0.048157778269528655,
      0.04931953972117725,
      0.050730250055321974,
      0.0541048904624917,
      0.0552666519141403,
      0.05501770303164417,
      0.06597145386147378,
      0.08016154016375304,
      0.09211108652356716,
      0.09963487497233901
    ]
  },
  "experts_per_token": 8,
  "gap_fraction_defined": true,
  "identical_repeat": {
    "k3": 0.0,
    "max_abs_logprob_gap": 0.0,
    "mean_abs_logprob_gap": 0.0,
    "outside_band_share": 0.0,
    "tokens": 36152,
    "top1_flip_share_by_layer": [
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0
    ],
    "topk_set_flip_share_by_layer": [
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0
    ]
  },
  "reversed_half_micro": {
    "k3": 0.0012147895658066814,
    "max_abs_logprob_gap": 1.396977961063385,
    "mean_abs_logprob_gap": 0.014441510934748223,
    "outside_band_share": 0.013111307811462712,
    "tokens": 36152,
    "top1_flip_share_by_layer": [
      0.003208674485505643,
      0.005393892454082762,
      0.006500331931843328,
      0.00896215976986059,
      0.009460057534852843,
      0.009432396547908829,
      0.012834697942022572,
      0.013360256693958841,
      0.014411374197831379,
      0.018117946448329276,
      0.013692188537287011,
      0.014300730250055321,
      0.01728811684000885,
      0.014715645054215534,
      0.017786014605001108,
      0.019888249612746184
    ],
    "topk_set_flip_share_by_layer": [
      0.019666961717194068,
      0.04093826067714096,
      0.04597256030095154,
      0.051117503872538175,
      0.05153241867669838,
      0.04981743748616951,
      0.04810245629564063,
      0.04865567603452091,
      0.05186435052002655,
      0.052306926311130784,
      0.05847532639964594,
      0.05551560079663642,
      0.06801836689533082,
      0.08104669174596149,
      0.09307922106660765,
      0.10007745076344324
    ]
  },
  "reversed_half_micro_share_of_gap": 0.9886536661269801,
  "rollouts": 192
}
```

## Claim 3 - Arm S at 5e-6

```json
{
  "clip_eps": 0.0004,
  "epoch1_engine_outside_share": 0.9056122448979592,
  "epoch1_mean_grad_norm": 1.1160229668021202,
  "epoch2_mean_grad_norm": 0.22627594508230686,
  "epoch2_sign_aware_binding_share": 0.7346938775510204,
  "g2_over_g1": 0.20275205064164903,
  "lr": 5e-06,
  "mixed_groups": 49,
  "ppo_epochs": 2,
  "sequences": 392,
  "updated_steps": 8
}
```

## Claim 4 - RS2 held-out truncation at 5e-5

```json
{
  "arms": {
    "D": {
      "algo": "dr_grpo",
      "draws": 512,
      "failure_buckets": {
        "error": 103,
        "fail_assert": 227,
        "no_function": 48,
        "pass2_fail3": 7,
        "pass3": 125,
        "timeout": 2
      },
      "mean_tok": 192.0,
      "mixed_groups": 49,
      "pass_at_1": 0.244140625,
      "problems": 256,
      "truncated": 512,
      "truncation_share": 1.0
    },
    "S": {
      "algo": "gspo",
      "draws": 512,
      "failure_buckets": {
        "error": 118,
        "fail_assert": 226,
        "no_function": 63,
        "pass2_fail3": 4,
        "pass3": 99,
        "timeout": 2
      },
      "mean_tok": 191.984375,
      "mixed_groups": 36,
      "pass_at_1": 0.193359375,
      "problems": 256,
      "truncated": 511,
      "truncation_share": 0.998046875
    },
    "V": {
      "algo": "objective_v1",
      "draws": 512,
      "failure_buckets": {
        "error": 141,
        "fail_assert": 245,
        "no_function": 21,
        "pass2_fail3": 6,
        "pass3": 92,
        "timeout": 7
      },
      "mean_tok": 164.8203125,
      "mixed_groups": 32,
      "pass_at_1": 0.1796875,
      "problems": 256,
      "truncated": 256,
      "truncation_share": 0.5
    }
  },
  "base": {
    "draws": 512,
    "failure_buckets": {
      "error": 103,
      "fail_assert": 209,
      "no_function": 65,
      "pass2_fail3": 13,
      "pass3": 118,
      "timeout": 4
    },
    "mean_tok": 188.580078125,
    "pass_at_1": 0.23046875,
    "problems": 256,
    "truncated": 471,
    "truncation_share": 0.919921875
  },
  "lr": 5e-05,
  "ppo_epochs": 2
}
```
