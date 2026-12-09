# Study 26: Hyperball Sphere-Projected Muon (`MuonH`, Per-Matrix and `all_experts`) and Polar Express 5-Step NS on Real `dryrun2-1234` SFT

## Summary

Study 26 evaluates two zero-extra-optimizer-state Muon variants on real Muon-pretrained `dryrun2-1234` (`408` `g5_mlp` matrices = `384` routed + `24` shared, pinned `9` `--marker-rows` head path unchanged, `243` steps, `seed=1234`, `0` MBPP training rows, `one cloud GPU`, exact byte-identical Study 20 `Base.json` reuse):

1. **Hyperball sphere projection (`MuonH`, `wd=0.0`, exact `||W_t||_F == ||W_0||_F` to `<= 1.00e-08`) vs decoupled `wd=0.1`:**
   - `MuonH_routed_only_3p2e3_s1234` (`384` routed experts, `24` shared experts bit-frozen, `6%` less Muon state, `max_rel_matrix_norm_drift=3.68e-09`) closed **`28/32` turns at `18.8%` repetition** (`5.2354` Eval NLL, `+0.1469` worst-slice `math` BPB, `te +0.0671`), lifting routed-only generative closure above Study 22 (`22/32`) and Study 23 (`22-24/32`) and winning Phase-1 Tier-1 selection (`closed >= 26, nll <= 5.24`).
   - However, all three sphere-locked `MuonH` (`wd=0.0`) arms stayed at `+0.1468` to `+0.1489` worst-slice (`math`) BPB, whereas `Muon_PolarExpress_diff_3p47e3_wd01_s1234` (`wd=0.1`, `4.13%` radial weight contraction) reached **`+0.1153` worst-slice BPB (`te +0.0522`, `5.2133` NLL, `-0.0417` overall ΔBPB)** at `19/32` closed (`46.9%` rep). Together with Study 23's Keller-Jordan `Diff 4e-3/4e-4 wd=0.1` (`5.2109` NLL, `+0.1188` worst slice, `25/32` closed), this shows decoupled `wd=0.1`'s gentle `~4%` radial contraction drives `~0.03 bpb` of cross-domain retention beyond sphere locking, while strict sphere locking favors turn closure.
2. **Bank-level `all_experts` sphere projection hurts minority-domain (`te`) retention (`1` seed):**
   - `MuonH_diff_all_experts_3p2e3_s1234` preserved all `24` `[16, m, n]` routed-expert bank spheres (`max_rel_bank_norm_drift=1.78e-09`) while individual experts redistributed up to `2.25%` relative norm. Compared to matched `MuonH_diff_per_mat_3p2e3_s1234`, `all_experts` worsened Telugu `te` regression by `+0.0225 bpb` (`+0.0694 -> +0.0919`), worsened overall ΔBPB (`-0.0350 -> -0.0266`), and raised repetition (`21.9% -> 34.4%`). We do not adopt `all_experts` bank pooling for MoE SFT.
3. **5-step Polar Express NS vs Keller-Jordan NS5 at matched step-1 norm (`1` seed):**
   - Calibrating LR by the measured `1.154x` `||U||_F` ratio (`3.466e-3 / 3.466e-4`, `wd=0.1`), `Muon_PolarExpress_diff_3p47e3_wd01_s1234` achieved `+0.1153` worst slice (`+0.1092` at step `183`) and `5.2133` NLL (`5.2095` at step `183`) with `19/32` closed (`fro=94.70`, `srank=125.2`), lying along the same retention/closure frontier as Keller-Jordan NS5 rather than dominating it.

## Scope and Limitations

- **Forgetting threshold flag:** Every turn-closing arm still exceeds `sft/tests/forgetting.py`'s `0.05` bpb threshold on `4/15` slices (`math`, `en`, `sci`, `te`).
- **Single complete seed (`1234`) + partial seed `4242`:** All `4` Phase-1 arms completed `243` steps on `seed=1234`. Phase-2 `Muon_s26_winner_s4242` (`MuonH_routed_only_3p2e3`) completed checkpoints `61` and `122` (`5.3615` NLL, `19/32` closed, `+0.1364` worst slice, `2.82e-09` drift) before reaching the run wall limit. Re-verify at the production scale TSAI sets.

## Verified Step-243 Results (`seed=1234`, Real `dryrun2-1234`, `0` MBPP)

| Arm (`243` steps, `100%` Muon MLP) | Mode / NS | Routed / Shared LR | `wd` | Eval NLL | Margin | Closed | Rep | ΔBPB | Max Slice (`math`) | `te` ΔBPB | `>0.05` | `||ΔW||_F` | Matrix / Bank Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Base` (step `0`, reused verbatim) | - | `0` | `0` | `5.7321` | `-1.2518` | `0/32` | `100.0%` | `+0.0000` | `+0.0000` | `+0.0000` | `0/15` | `0.00` | `0 / 0` |
| `MuonH_diff_per_mat_3p2e3_s1234` | `MuonH` per-mat / Keller | `3.2e-3 / 3.2e-4` | `0.0` | `5.2327` | `-1.1998` | `25/32` | `21.9%` | `-0.0350` | `+0.1468` | `+0.0694` | `4/15` | `110.01` | `1.00e-08 / -` |
| `MuonH_diff_all_experts_3p2e3_s1234` | `MuonH` `all_experts` / Keller | `3.2e-3 / 3.2e-4` | `0.0` | `5.2280` | `-1.1946` | `25/32` | `34.4%` | `-0.0266` | `+0.1489` | `+0.0919` | `4/15` | `110.36` | `2.25e-02 / 1.78e-09` |
| `MuonH_routed_only_3p2e3_s1234` | `MuonH` per-mat / Keller (`384`) | `3.2e-3 / frozen` | `0.0` | `5.2354` | `-1.1979` | `28/32` | `18.8%` | `-0.0312` | `+0.1469` | `+0.0671` | `4/15` | `111.92` | `3.68e-09 / -` |
| `Muon_PolarExpress_diff_3p47e3_wd01_s1234` | Standard / Polar Express | `3.466e-3 / 3.466e-4` | `0.1` | `5.2133` | `-1.1906` | `19/32` | `46.9%` | `-0.0417` | `+0.1153` | `+0.0522` | `4/15` | `94.70` | `4.13e-02 / -` |

## Files and Verification

- `muonh_s26.py`: Standalone zero-extra-state hyperball sphere-projected Muon (`per_matrix` and `all_experts`) and 5-step Polar Express NS implementation.
- `out/*.json` & `SHA256SUMS.txt`: `7` checksum-verified aggregate JSON reports (`0` MBPP rows, no `generations.jsonl`, no weights).
- `verify_study26.py`: Re-verifies `7/7` SHA-256 digests, `Base.json` parity, frozen/router/router-bias checksums, and exact FP64 sphere-drift gates (`<= 1e-4`).

```bash
python teams/10-post-training/results/study26_muonh_polar_express_dr2/verify_study26.py
```
