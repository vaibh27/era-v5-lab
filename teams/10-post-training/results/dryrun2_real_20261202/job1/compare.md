# Dry Run 2 SFT Comparison: Full FT vs LoRA vs Deletion Tuning

Steps matched: `True` | Forgetting limit: `+0.05` bpb (at-limit margin `±0.01`)

| Arm | Steps | Eval NLL ↓ | Forgetting Δbpb ↓ | Verdict | Format Valid ↑ | Closed Turns ↑ | RL Mixed / Pass |
|---|---:|---:|---:|---|---:|---:|---|
| base | 0 | 5.7321 | +0.0000 | base | 0.000 | 0.000 | 0 / 0.000 |
| full | 243 | 5.1166 | +0.1068 | FORGET | 0.875 | 0.875 | 0 / 0.000 |
| lora | 243 | 5.4596 | +0.0132 | ok | 1.000 | 1.000 | 0 / 0.000 |
| dt | 243 | 5.3500 | -0.0039 | ok | 0.000 | 0.000 | 0 / 0.000 |

DT calibration unseen experts: policy=`keep`, `layers_without_scores=1`
Deleted fraction at init: uncalibrated layers 0.00138 (1 layers), calibrated layers 0.00183 (135 layers)
Deleted fraction final: uncalibrated layers 0.00001 (1 layers), calibrated layers 0.04902 (135 layers)
