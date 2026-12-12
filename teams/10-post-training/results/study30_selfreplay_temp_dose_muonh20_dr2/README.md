# Study 30: Base Self-Replay Temperature (`T=0.8` vs `T=1.0`), Low-Overhead `5%` Dose, and 2-Seed `MuonH_routed_only + 20%` on Real `dryrun2-1234`

## Summary
Study 29 (`#1766`, `teams/10-post-training/results/study29_base_self_replay_muon_dr2/`) showed that mixing `10%-20%` unconditional `T=1.0` Base Self-Replay rows into real-`dryrun2-1234` Muon-only SFT cut `math` forgetting `6.65x`, reduced slices `> +0.05` BPB from `4/15` to `1/15`, and lowered Eval NLL by `-0.0888` to `-0.1114` nats at zero extra VRAM and zero extra optimizer state.

Before spending GPU compute on Indic script-seeding, a local CPU continuation probe on `dryrun2-1234` (`step=1221`, English-dominant pretraining) confirmed that seeding Telugu or Devanagari prefixes yielded `0` Indic continuation characters before reverting to English; script-seeded Indic self-replay is therefore deferred to later multilingual checkpoints. Study 30 tests the three remaining high-value questions measurable on real `dryrun2-1234`:
1. **Temperature ablation (`T=0.8` vs `T=1.0`):** Does sharpening replay sampling to `T=0.8` (departing from exact `E_{x~p_base}[-log p_theta(x)] = H(p_base) + KL(p_base || p_theta)`) help or hurt retention and NLL at matched `20%` row budget?
2. **Low-overhead `5%` dose:** How much of Study 29's NLL and retention improvement survives at only `5%` replay rows (`205` rows, `27.7%` supervised tokens)?
3. **2-seed `MuonH_routed_only + 20%` confirmation:** Does freezing the `24` shared-expert matrices (`384` routed matrices only, `6%` less Muon state, `wd=0.0`, per-matrix sphere locking) + `20%` `T=1.0` Base Self-Replay replicate strong closure and retention across two independent training seeds (`1234` and `4242`)?

## Provenance and Experimental Setup
- **Base checkpoint:** Team 5 `dryrun2-1234` (`step=1221`, bit-identical `model_state_sha256` `39dfcf3b4c583abc5337eb47e152fcd2077beaee71d6db4a7bd39c965301b720`, reused `Base.json` SHA-256 `3650d9017042103db2e135c1b3aa2fc4609e75eae659cf0151364a39c5276a1c`).
- **Pinned harness commit:** `724dbd8d862091c0874e9c4d68a8a149b83fe85c` (`a4_train.jsonl`: `3,903` rows, `0` MBPP rows; `dev.jsonl`: `147` rows; `heldout_v1.jsonl`: `1,059` documents across `15` slices; `32` greedy closure prompts).
- **Replay buffers (`980` rows x `512` tokens, `0` chat-marker hits each):**
  - `T=1.0` (`seed=29000`, `226.31 s` on one cloud GPU): `mean_unique_ratio=0.6536`, `min_unique_ratio=0.4355`, SHA-256 `062cc480aaf53d98d60369883b5092506c298c747c35716ace93ba0cd816f426`.
  - `T=0.8` (`seed=30080`, `222.11 s` on one cloud GPU): `mean_unique_ratio=0.4139`, `min_unique_ratio=0.1113`, SHA-256 `1d20af271a5585a887a50953a00fd17b50305eeebecf151d3e56be2ddda8864d`.
- **Trainable scope and optimizer:** 100% Muon-only (`ns_steps=5`, `momentum=0.95`, Nesterov, `skip_zero_grad=True`) on `408` `g5_mlp` matrices (differential `4e-3` routed / `4e-4` shared, `wd=0.1`) or `384` routed-only matrices (`MuonH` per-matrix sphere projection at `3.2e-3`, `wd=0.0`, `24` shared matrices bit-frozen, `6%` less Muon state), plus `9` `--marker-rows` on the pinned elementwise path (`lr=0.01`).
- **Hardware and bundle note:** Executed on one cloud GPU (native BF16). Committed `out/Base.json` and all four trained-arm JSONs are byte-identical to the run outputs; `out/summary.json` uses the generic hardware label `"one cloud GPU"` and `out/SHA256SUMS.txt` seals all 6 committed JSON files.

## Main Results (`243` steps; Study 29 `0%` and `20% T=1.0` comparators from `#1766` shown for reference)

| Arm (Step) | Seed | Mix (Row / Sup-Tok / Temp) | Eval NLL | Margin/Spread | Closed | Rep | ΔBPB All | Max Slice | Slices > 0.05 | `math` | `en` | `sci` | `te` | `||ΔW||_F` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base` (`0`) | - | - | `5.7321` | `-1.2518` | `0/32` | `100.0%` | `+0.0000` | `+0.0000` | `0/15` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `0.00` |
| *S29 `#1766` `Muon_diff_0pct` (`243`)* | `1234` | `0% / 0.0% / -` | `5.2076` | `-1.1888` | `22/32` | `37.5%` | `-0.0398` | `+0.1170` (`math`) | `4/15` | `+0.1170` | `+0.0733` | `+0.0652` | `+0.0604` | `95.91` |
| *S29 `#1766` `Muon_diff_selfreplay20` (`243`)* | `1234` | `20% / 64.6% / T=1.0` | `5.1188` | `-1.0674` | `25/32` | `21.9%` | `-0.0188` | `+0.0639` (`te`) | `1/15` | `+0.0176` | `+0.0150` | `+0.0164` | `+0.0639` | `95.47` |
| *S29 `#1766` `Muon_diff_selfreplay20` (`243`)* | `4242` | `20% / 64.6% / T=1.0` | `5.1191` | `-1.0687` | `23/32` | `28.1%` | `-0.0296` | `+0.0542` (`te`) | `1/15` | `+0.0174` | `+0.0152` | `+0.0161` | `+0.0542` | `95.39` |
| `Muon_diff_selfreplay5_s1234` (`243`) | `1234` | `5% / 27.7% / T=1.0` | `5.1206` | `-1.0979` | `23/32` (`25/32` @183) | `31.2%` (`25.0%` @183) | `-0.0280` | `+0.0737` (`te`) | `1/15` | `+0.0467` | `+0.0263` | `+0.0273` | `+0.0737` | `96.96` |
| `Muon_diff_selfreplay20_T08_s1234` (`243`) | `1234` | `20% / 64.6% / T=0.8` | `5.1704` | `-1.2091` | `24/32` (`14/32` @183) | `25.0%` (`56.2%` @183) | `-0.0283` | `+0.0610` (`te`) | `3/15` | `+0.0562` | `+0.0525` | `+0.0441` | `+0.0610` | `95.67` |
| `MuonH_routed_selfreplay20_s1234` (`243`) | `1234` | `20% / 64.6% / T=1.0` (`384` routed, `6%` less state) | `5.1233` | `-1.0660` | `27/32` | `15.6%` | `-0.0166` | `+0.0689` (`te`) | `1/15` | `+0.0225` | `+0.0151` | `+0.0169` | `+0.0689` | `96.10` |
| `MuonH_routed_selfreplay20_s4242` (`243`) | `4242` | `20% / 64.6% / T=1.0` (`384` routed, `6%` less state) | `5.1272` | `-1.0680` | `19/32` (`20/32` @183) | `40.6%` (`37.5%` @183) | `-0.0170` | `+0.0576` (`te`) | `1/15` | `+0.0230` | `+0.0147` | `+0.0168` | `+0.0576` | `96.35` |

## Key Findings
1. **Temperature ablation favors exact `T=1.0` over `T=0.8` (H1):** Lowering sampling temperature from `T=1.0` to `T=0.8` reduced replay-buffer token diversity (`mean_unique_ratio` `0.6536 -> 0.4139`, `min_unique_ratio` `0.4355 -> 0.1113`). At identical `20%` row budget (`976` rows) and similar weight displacement (`95.67` vs `95.47`), `T=0.8` degraded vs Study 29 `T=1.0` `20%` on Eval NLL (`5.1704` vs `5.1188`), `eval_margin_to_spread` (`-1.2091` vs `-1.0674`), `math` (`+0.0562` vs `+0.0176`), `en` (`+0.0525` vs `+0.0150`), `sci` (`+0.0441` vs `+0.0164`), and slices `> +0.05` (`3/15` vs `1/15`). Even `5%` rows at `T=1.0` (`205` rows, `4.76x` fewer replay rows) outperformed `20%` at `T=0.8` on Eval NLL, `eval_margin_to_spread`, `math`, `en`, `sci`, and slices `> +0.05`.
2. **Low-overhead `5%` `T=1.0` dose retains most of the gain (H2):** Mixing `5%` `T=1.0` rows (`205` rows, `27.7%` supervised tokens) achieved `5.1206` Eval NLL (`-0.0870` nats vs `0%`), brought `math` (`+0.0467`), `en` (`+0.0263`), and `sci` (`+0.0273`) all below `+0.05` (`1/15` slices `> +0.05`, `te +0.0737`), and closed `23/32` turns (`25/32`, `25.0%` rep at step `183`).
3. **2-seed `MuonH_routed_only + 20%` shows consistent retention and NLL with seed variance on greedy closure (H3):** Freezing the `24` shared matrices (`384` routed matrices, `6%` less Muon state, `wd=0.0`, max sphere drift `3.27e-09` and `3.99e-09`) replicated NLL (`5.1233` / `5.1272`), `eval_margin_to_spread` (`-1.0660` / `-1.0680`), and `math`/`en`/`sci` retention (`+0.0225` / `+0.0230` `math`, `1/15` slices `> +0.05`) across both seeds (`1234` and `4242`). Greedy turn closure reached `27/32` (`15.6%` rep) on seed `1234` but dropped to `19/32` (`40.6%` rep) on seed `4242`, missing the preregistered 2-seed closure gate (`>= 25/32` on both seeds).
4. **Recommendation and scope limits:** Keep `Muon_diff` (`4e-3/4e-4`, `wd=0.1`) + exact `T=1.0` Base Self-Replay (`5%-20%` rows) as the primary Muon-only SFT comparator in this regime, and avoid `T < 1.0` self-replay sampling. `MuonH_routed_only + 20%` remains an opt-in lower-memory variant noting its closure seed variance. Transfer to checkpoints at the production scale TSAI sets remains to be verified.

## Reproduction and Verification Commands
```bash
python3 -m pytest -q teams/10-post-training/results/study30_selfreplay_temp_dose_muonh20_dr2/test_s30.py
python3 teams/10-post-training/results/study30_selfreplay_temp_dose_muonh20_dr2/verify_study30.py
```
