# Study 7 reproduction

> #1072 public-model method study. allenai/OLMoE-1B-7B-0125-Instruct@b89a7c4b, MBPP full@4bb6404f official train-only RL pool and test-only held-out. No MBPP item enters capstone data pools, templates or SFT/RL sets. Results apply to this public checkpoint and run setting.

## Run

| Field | Value |
|---|---|
| mode | "public-model reproduction measurements" |
| command | "python teams/10-post-training/results/olmoe_study7_repro/reproduce_study7_claims.py --tier L --claims 4 --seed 1234" |
| git_commit | "34011768d9b10e51536785b3f64c49036eed8421" |
| source_dirty | false |
| seed | 1234 |
| hardware | {"compute_capability": "8.9", "cuda": "12.8", "device": "CUDA", "memory_gib": 47.51, "multiprocessors": 142, "peak_allocated_gib": 17.949, "peak_reserved_gib": 18.357} |
| versions | {"torch": "2.10.0+cu128", "transformers": "5.22.1"} |
| configuration | {"chunk_rows": 16, "diagnostic_prompts": 24, "eval_k": 2, "k": 8, "max_new": 192, "micro_rows": 4, "prompts_per_step": 16, "steps": 8, "temperature": 1.0, "tier": "L", "trainable": "\\.self_attn\\.(q_proj&#124;v_proj)\\."} |
| model_revision | "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e" |
| verified_weight_shards | 3 |
| dataset_revision | "4bb6404fdc6cacfda99d4ac4205087b89d32030c" |

## Claim 4 - RS2 held-out truncation at 5e-5

```json
{
  "arms": {
    "D": {
      "algo": "dr_grpo",
      "draws": 512,
      "failure_buckets": {
        "error": 148,
        "fail_assert": 241,
        "no_function": 14,
        "pass2_fail3": 3,
        "pass3": 105,
        "timeout": 1
      },
      "mean_tok": 179.443359375,
      "mixed_groups": 33,
      "pass_at_1": 0.205078125,
      "problems": 256,
      "truncated": 400,
      "truncation_share": 0.78125
    },
    "S": {
      "algo": "gspo",
      "draws": 512,
      "failure_buckets": {
        "error": 123,
        "fail_assert": 253,
        "no_function": 27,
        "pass2_fail3": 9,
        "pass3": 97,
        "timeout": 3
      },
      "mean_tok": 192.0,
      "mixed_groups": 33,
      "pass_at_1": 0.189453125,
      "problems": 256,
      "truncated": 512,
      "truncation_share": 1.0
    },
    "V": {
      "algo": "objective_v1",
      "draws": 512,
      "failure_buckets": {
        "error": 112,
        "fail_assert": 288,
        "no_function": 13,
        "pass2_fail3": 9,
        "pass3": 88,
        "timeout": 2
      },
      "mean_tok": 169.837890625,
      "mixed_groups": 34,
      "pass_at_1": 0.171875,
      "problems": 256,
      "truncated": 314,
      "truncation_share": 0.61328125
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
