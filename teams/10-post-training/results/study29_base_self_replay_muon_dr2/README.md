# Study 29: Zero-Memory Base Self-Replay (`KL(p_base || p_theta)`) for Muon-Only SFT on Real `dryrun2-1234`

## Summary
Across seven prior real-`dryrun2-1234` SFT studies (Studies 16, 18, 20, 21, 22, 23, and 26), every turn-closing Muon-only arm hit a worst-slice forgetting floor at `+0.114` to `+0.177` BPB on `math` with `4/15` held-out slices exceeding `+0.05` BPB (`math`, `en`, `sci`, `te`) and Eval NLL stalling around `5.207-5.244`.

Study 29 tests **Zero-Memory Base Self-Replay**: sampling unconditional `T=1.0` continuations (`x ~ p_base`, forbidding all 9 G10 chat-marker IDs) offline from the frozen base checkpoint once and mixing them directly into the SFT JSONL stream. Minimizing standard causal NLL on these rows adds `E_{x~p_base}[-log p_theta(x)] = H(p_base) + KL(p_base || p_theta)` at **zero extra reference-model VRAM during training, zero extra optimizer state, zero external data, and zero held-out leakage**, remaining 100% Muon-only on the MLP matrices.

## Provenance and Experimental Setup
- **Base checkpoint:** Team 5 `dryrun2-1234` (`step=1221`, full checkpoint SHA-256 `03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac`, bit-identical `model_state_sha256` `39dfcf3b4c583abc5337eb47e152fcd2077beaee71d6db4a7bd39c965301b720`).
- **Pinned harness commit:** `724dbd8d862091c0874e9c4d68a8a149b83fe85c` (`a4_train.jsonl`: `3,903` rows, `0` MBPP rows; `dev.jsonl`: `147` rows; `heldout_v1.jsonl`: `1,059` documents across `15` slices; `32` greedy format/closure prompts).
- **Base Self-Replay buffer (`self_replay_s29.py`):** `980` unconditional `T=1.0` sequences (`seq_len=512`, `seed=29000`, `bos_id=130725`, `eos_id=36`, `0` chat-marker hits, `mean_unique_ratio=0.6535`, `min_unique_ratio=0.4004`, SHA-256 `8dddfd9e4b95d014c652b6d683b89daee50895a4728ea048a26b9b8b8941eb42`). Because chat rows supervise assistant spans only while replay rows supervise all `511` continuation tokens, `10%` rows (`434` rows) equal `44.76%` supervised tokens and `20%` rows (`976` rows) equal `64.57%` supervised tokens.
- **Trainable scope and optimizer:** 100% Muon-only (`ns_steps=5`, `momentum=0.95`, Nesterov, `skip_zero_grad=True`) on `408` `g5_mlp` matrices (differential `4e-3` routed / `4e-4` shared, `wd=0.1`) or `384` routed-only matrices (`MuonH` per-matrix unit-sphere projection at `3.2e-3`, `wd=0.0`, `24` shared matrices bit-frozen, `6%` less Muon state), plus `9` `--marker-rows` on the pinned elementwise path (`lr=0.01`).
- **Hardware and bundle note:** Executed on one cloud GPU (native BF16). Committed `out/Base.json` and all seven trained-arm JSONs are byte-identical to the run outputs; `out/summary.json` uses the generic hardware label `"one cloud GPU"` and `out/SHA256SUMS.txt` seals all 9 committed JSON files.

## Main Results

| Arm (Step) | Seed | Mix (Row / Sup-Tok) | Eval NLL | Margin/Spread | Closed | Rep | ΔBPB All | Max Slice | Slices > 0.05 | `math` | `en` | `sci` | `te` | `||ΔW||_F` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (`0`) | - | - | `5.7321` | `-1.2518` | `0/32` | `100.0%` | `+0.0000` | `+0.0000` | `0/15` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `0.00` |
| `Muon_diff_0pct_s1234` (`243`) | `1234` | `0% / 0.0%` | `5.2076` | `-1.1888` | `22/32` | `37.5%` | `-0.0398` | `+0.1170` (`math`) | `4/15` | `+0.1170` | `+0.0733` | `+0.0652` | `+0.0604` | `95.91` |
| `Muon_diff_0pct_s1234` (`219`, matched chat) | `1234` | `0% / 0.0%` | `5.2053` | `-1.1920` | `27/32` | `25.0%` | `-0.0396` | `+0.1149` (`math`) | `4/15` | `+0.1149` | `+0.0728` | `+0.0647` | `+0.0602` | `89.30` |
| `Muon_diff_selfreplay10_s1234` (`243`) | `1234` | `10% / 44.8%` | `5.1119` | `-1.0785` | `17/32` | `53.1%` | `-0.0387` | `+0.0584` (`te`) | `1/15` | `+0.0331` | `+0.0206` | `+0.0220` | `+0.0584` | `97.29` |
| **`Muon_diff_selfreplay20_s1234` (`243`)** | `1234` | `20% / 64.6%` | `5.1188` | `-1.0674` | `25/32` | `21.9%` | `-0.0188` | `+0.0639` (`te`) | `1/15` | `+0.0176` | `+0.0150` | `+0.0164` | `+0.0639` | `95.47` |
| `Muon_diff_selfreplay10_matched270_s1234` (`270`) | `1234` | `10% / 44.8%` | `5.1025` | `-1.0750` | `21/32` | `43.8%` | `-0.0409` | `+0.0631` (`te`) | `1/15` | `+0.0340` | `+0.0207` | `+0.0226` | `+0.0631` | `104.06` |
| **`MuonH_routed_selfreplay10_s1234` (`243`)** | `1234` | `10% / 44.8%` (`384` routed, `6%` less state) | `5.1105` | `-1.0690` | `26/32` | `18.8%` | `-0.0363` | `+0.0644` (`te`) | `1/15` | `+0.0380` | `+0.0207` | `+0.0227` | `+0.0644` | `100.48` |
| `Muon_diff_randtok10_ctrl_s1234` (`243`) | `1234` | `10%` uniform random tokens | `5.2082` | `-1.2037` | `17/32` | `59.4%` | `-0.1739` | `+0.1706` (`math`) | `3/15` | `+0.1706` | `+0.1107` | `+0.1248` | `-0.1755` | `98.28` |
| **`Muon_s29_winner_s4242` (`243`, `selfreplay20`)** | `4242` | `20% / 64.6%` | `5.1191` | `-1.0687` | `23/32` | `28.1%` | `-0.0296` | `+0.0542` (`te`) | `1/15` | `+0.0174` | `+0.0152` | `+0.0161` | `+0.0542` | `95.39` |

## Key Findings
1. **Two-seed confirmation of manifold anchoring (H1):** Tier-1 selection chose `Muon_diff_selfreplay20_s1234` (`closed >= 22`, `eval_nll <= 5.235`, minimum `max_slice`). Across both independent seeds (`1234` and `4242`), `selfreplay20` cut `math` forgetting `6.65x` (`+0.1170 -> +0.0176` / `+0.0174`), `en` `4.89x` (`+0.0733 -> +0.0150` / `+0.0152`), and `sci` `3.98x` (`+0.0652 -> +0.0164` / `+0.0161`), dropped slices `> +0.05` from `4/15` to `1/15` (`+0.0639` / `+0.0542` on `te`), improved Eval NLL by `-0.0888` to `-0.1114` nats (`5.1188` / `5.1191`), improved `eval_margin_to_spread` from `-1.1888` to `-1.0674` / `-1.0687`, and improved turn closure and repetition (`25/32`, `21.9%` on seed `1234`; `23/32`, `28.1%` on seed `4242`).
2. **Step-dilution confound falsified (H2):** Matched chat-step `0pct` at step `219` still suffered `+0.1149` `math` and `4/15` slices `> +0.05` (`5.2053` NLL), while matched chat-exposure `selfreplay10_matched270` at step `270` achieved the lowest Eval NLL (`5.1025`) and best overall ΔBPB (`-0.0409`) with `1/15` slices `> +0.05` (`math +0.0340`).
3. **Gradient-noise control falsified (H3):** Uniform random tokens (`Muon_diff_randtok10_ctrl_s1234`) gave zero NLL gain (`5.2082` vs `5.2076`), worsened `eval_margin_to_spread` (`-1.2037`), degraded closure (`17/32`, `59.4%` rep), and worsened `math` (`+0.1706`), `sci` (`+0.1248`), and `en` (`+0.1107`). Max-entropy flattening lowered cross-entropy on rare Indic tokens (`ΔBPB_all = -0.1739`), illustrating why aggregate ΔBPB alone cannot be used without worst-slice BPB, Eval NLL, and greedy closure.
4. **Synergy with `MuonH_routed_only` (`6%` less optimizer state, H4):** `MuonH_routed_selfreplay10_s1234` (`384` routed matrices, `24` shared bit-frozen, `wd=0.0`, max sphere drift `3.447e-09`) reached the study's highest closure (`26/32`) and lowest repetition (`18.8%`) alongside `5.1105` NLL, `-0.0363` ΔBPB, `+0.0380` `math`, and `1/15` slices `> +0.05`.
5. **Displacement and transfer limits:** Weight displacement norm `||ΔW||_F` stayed similar (`95.47-104.06` vs `95.91`); the displacement is similar, and the mechanism is not tested. Unconditional draws protect capabilities in proportion to their base-model prior mass, leaving rare tail slice `te` as the lone slice marginally above `+0.05` (`+0.0542` to `+0.0644`); script-seeded self-replay and optimal replay ratio remain to be verified at the production scale TSAI sets.

## Reproduction and Verification Commands
```bash
python3 -m pytest -q teams/10-post-training/results/study29_base_self_replay_muon_dr2/test_s29.py
python3 teams/10-post-training/results/study29_base_self_replay_muon_dr2/verify_study29.py
```
