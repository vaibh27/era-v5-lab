# Study 32: Direct Mechanism Test of Base Self-Replay (`#1766`), `deepseek_v4` Pinning NS, and Headwise Attention+MLP Muon on Real `dryrun2-1234`

## Summary
This study answers three open Muon-only SFT questions on real `dryrun2-1234` (`step=1221`, `243` steps, `seed=1234`, `0` MBPP rows, `100%` Muon-only on all adapted 2D matrices):
1. **Direct mechanism test following `#1766` review (H1):** In Study 29 (`#1766`), `20%` `T=1.0` Base Self-Replay lowered `math` forgetting `6.65x` and Eval NLL `-0.0888` nats while `||ΔW||_F` stayed similar (`95.47` vs `95.91`). Here we directly measure (a) global, routed, and shared cosine alignment `cos(ΔW_replay20, ΔW_0pct)`, (b) empirical base-Fisher curvature energy `E_i[(g_base_i · ΔW)^2]` across `16` disjoint `T=1.0` base-continuation gradient batches, and (c) out-of-sample forward KL `KL(p_base || p_theta)` on a disjoint `64x512` `T=1.0` base continuation probe (`seed=32999`, unseen during training).
2. **`deepseek_v4` singular-value-pinning Newton-Schulz vs Keller-Jordan NS5 (H2):** Compares `8` fast steps `(3.4445, -4.7750, 2.0315)` + `2` pinning steps `(2.0, -1.5, 0.5)` against standard `5`-step Keller-Jordan NS at matched `20%` `T=1.0` replay and zero extra optimizer state.
3. **Unfreezing Attention (`32` `q,k,v,o` matrices at `0.1x` LR `4e-4`) + Headwise-Partitioned Muon vs Unpartitioned Attention Muon vs MLP-Only (H3):** Compares freezing attention (`408` MLP matrices) against unfreezing all `32` attention matrices (`440` matrices total, `n_head=8`, `n_kv_head=2`, `head_dim=64`) under standard unpartitioned NS5 vs per-head partitioned NS5 (`q`: `8x[64,512]`, `k/v`: `2x[64,512]`, `o`: `8x[512,64]`).

## Provenance and Experimental Setup
- **Base checkpoint:** Team 5 `dryrun2-1234` (`step=1221`, bit-identical `model_state_sha256` `39dfcf3b4c583abc5337eb47e152fcd2077beaee71d6db4a7bd39c965301b720`, reused `Base.json` SHA-256 `3650d9017042103db2e135c1b3aa2fc4609e75eae659cf0151364a39c5276a1c`).
- **Pinned harness commit:** `724dbd8d862091c0874e9c4d68a8a149b83fe85c` (`a4_train.jsonl`: `3,903` rows, `0` MBPP rows; `dev.jsonl`: `147` rows; `heldout_v1.jsonl`: `1,059` documents across `15` slices; `32` greedy closure prompts).
- **Replay and disjoint mechanism probe (`0` chat-marker hits each):**
  - Training replay buffer (`T=1.0`, `seed=29000`, `980x512`): `mean_unique_ratio=0.6536`, SHA-256 `062cc480aaf53d98d60369883b5092506c298c747c35716ace93ba0cd816f426`.
  - Disjoint base-KL and empirical Fisher probe (`T=1.0`, `seed=32999`, `64x512`): `base_probe_nll=5.573631`, SHA-256 recorded in `out/summary.json`.
- **Hardware and bundle note:** Executed on one cloud GPU (native BF16). Committed `out/Base.json`, `out/mechanism.json`, and all five trained-arm JSONs are byte-identical to the run outputs; `out/summary.json` uses the generic hardware label `"one cloud GPU"` and `out/SHA256SUMS.txt` seals all 8 committed JSON files.

## Main Results (`step=243`, `seed=1234`)

| Arm | Scope (`mats`) | NS / Partition | Replay | Eval NLL | Margin/Spread | Closed | Rep | ΔBPB All | Max Slice | `> 0.05` | `math` | `en` | `sci` | `te` | Base Probe KL | `||ΔW||_F` | Optim Time |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (`0`) | - | - | - | `5.7321` | `-1.2518` | `0/32` | `100.0%` | `+0.0000` | `+0.0000` | `0/15` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `0.0000` | `0.00` | `0.0 s` |
| `Muon_diff_0pct_s1234` | `MLP` (`408`) | Keller NS5 | `0%` | `5.2068` | `-1.1884` | `21/32` | `43.8%` | `-0.0403` | `+0.1171` (`math`) | `4/15` | `+0.1171` | `+0.0734` | `+0.0653` | `+0.0603` | `+0.2962` | `95.91` | `42.0 s` |
| `Muon_diff_replay20_s1234` | `MLP` (`408`) | Keller NS5 | `20%` `T=1.0` | `5.1193` | `-1.0685` | `25/32` | `21.9%` | `-0.0166` | `+0.0667` (`te`) | `1/15` | `+0.0182` | `+0.0151` | `+0.0167` | `+0.0667` | `+0.0736` | `95.51` | `42.0 s` |
| `Muon_diff_dsv4_ns_replay20_s1234` | `MLP` (`408`) | `deepseek_v4` (`8+2`) | `20%` `T=1.0` | `5.1094` | `-1.0647` | `27/32` | `15.6%` | `-0.0132` | `+0.0709` (`te`) | `1/15` | `+0.0198` | `+0.0169` | `+0.0189` | `+0.0709` | `+0.0809` | `109.40` | `72.2 s` |
| `Muon_attn_unpart_mlp_replay20_s1234` | `Attn+MLP` (`440`) | Keller NS5 (unpart) | `20%` `T=1.0` | `5.1107` | `-1.0656` | `27/32` | `15.6%` | `-0.0193` | `+0.0711` (`te`) | `1/15` | `+0.0172` | `+0.0152` | `+0.0170` | `+0.0711` | `+0.0752` | `94.71` | `43.0 s` |
| `Muon_attn_headwise_mlp_replay20_s1234` | `Attn+MLP` (`440`) | Keller NS5 (headwise) | `20%` `T=1.0` | `5.1100` | `-1.0697` | `28/32` | `18.8%` | `-0.0220` | `+0.0726` (`te`) | `1/15` | `+0.0181` | `+0.0156` | `+0.0174` | `+0.0726` | `+0.0768` | `94.67` | `43.7 s` |

## Mechanism Diagnostics (`out/mechanism.json`, `408` MLP Matrices)

| Contrast | `||ΔW_a||_F` | `||ΔW_b||_F` | `norm_ratio` | `cos_global` | `cos_routed` | `cos_shared` | `rel_l2_diff` | Empirical Base-Fisher Energy | Fisher Ratio (`b / a`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `replay20` vs `0pct` | `95.9143` | `95.5140` | `0.9958` | `0.4223` (`65.0 deg`) | `0.4221` | `0.6546` | `1.0727` | `9.5e-05 -> 4.2e-05` | `0.4421` (`2.26x` lower) |
| `dsv4_replay20` vs `0pct` | `95.9143` | `109.3962` | `1.1406` | `0.3982` | `0.3980` | `0.6377` | `1.1801` | `9.5e-05 -> 5.1e-05` | `0.5368` (`1.86x` lower) |
| `dsv4_replay20` vs `keller_replay20` | `95.5140` | `109.3962` | `1.1453` | `0.9548` | `0.9548` | `0.9811` | `0.3530` | `4.2e-05 -> 5.1e-05` | `1.2143` |

## Key Findings
1. **Direct evidence of subspace redirection under Base Self-Replay (H1):** At nearly identical displacement norm (`norm_ratio=0.9958`), `20%` `T=1.0` Base Self-Replay rotated the `408`-matrix Muon update by `65.0 deg` (`cos_global=0.4223`, `rel_l2_diff=1.0727`), lowered empirical base-Fisher energy `2.26x` (`ratio=0.4421` across `16` disjoint base-continuation batches), and lowered out-of-sample forward KL `KL(p_base || p_theta)` `4.02x` (`+0.2962 -> +0.0736` nats on the disjoint `64x512` probe).
2. **`deepseek_v4` (`8+2`) pinning NS improves NLL and closure on 1 seed with larger displacement norm (H2):** Lowered Eval NLL by `-0.0099` nats (`5.1094` vs `5.1193`), reached `-1.0647` `eval_margin_to_spread`, and lifted closure to `27/32` (`15.6%` rep vs `25/32`, `21.9%`). Because `dsv4_vs_keller` has `cos=0.9548` and `norm_ratio=1.1453` (`||ΔW||_F` `109.40` vs `95.51`) at `+72%` optimizer time (`72.2 s` vs `42.0 s`), part of the gain may reflect effective step-size scaling; hold pending a 2-seed LR-matched check.
3. **Unfreezing attention (`4e-4`) under `20%` replay improves over MLP-only; Headwise vs Unpartitioned is mixed on 1 seed (H3):** Both `Attn+MLP` arms beat MLP-only on Eval NLL (`5.1100-5.1107` vs `5.1193`), closure (`27-28/32` vs `25/32`), and overall ΔBPB (`-0.0193` to `-0.0220` vs `-0.0166`) with slightly smaller `||ΔW||_F` (`94.67-94.71` vs `95.51`), `< +0.02` `math`/`en`/`sci`, and `+1.0-1.7 s` optimizer time. Headwise vs Unpartitioned differences were small and mixed on this single-seed run (`Headwise` led NLL `5.1100` vs `5.1107`, closure `28/32` vs `27/32`, and ΔBPB `-0.0220` vs `-0.0193`; `Unpartitioned` led rep `15.6%` vs `18.8%` and `te` `+0.0711` vs `+0.0726`), so no decisive Headwise-over-Unpartitioned advantage is claimed at this scale.
4. **Scope limits:** Single training seed (`1234`), `243` steps on `dryrun2-1234` (`32` greedy prompts, `0` MBPP); multi-seed confirmation and transfer to checkpoints at the production scale TSAI sets remain to be verified.

## Reproduction and Verification Commands
```bash
python3 -m pytest -q teams/10-post-training/results/study32_headwise_muon_dsv4_mechanism_dr2/test_s32.py
python3 teams/10-post-training/results/study32_headwise_muon_dsv4_mechanism_dr2/verify_study32.py
```
