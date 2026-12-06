# D6 v1: results of the 16 proxy runs

Write-up: `teams/01-data-a/mix/d6_mix_v1.md`. Code that produced the runs: `teams/01-data-a/mix/proxy/`. Mixes: `teams/01-data-a/mix/weights/`.
8 mixes (B0, Cup, Mup, Sup, Aup, Eup, Cdn, E30C42) x seeds 1234 and 1235 = 16 runs, 92M-parameter proxy, about 100M tokens each. Plus the 6 check runs of 1 Dec (W1 x seeds 1234, 1235, 1236; B0 seed 1236; Sswap x seeds 1234, 1235): their manifests and summaries are in `runs/` too, and their results in `analysis/check/` (section "Check runs" below).

**Setup of every run and every table here** (TSAI accepted it for D6 and D5, G1, 30 Nov): 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.

## What is in the repo

```
runs/<arm>/s<seed>/          22 folders; the files as the Modal runs wrote them (the manifests with `device_name` scrubbed, see below)
  run_manifest.json            arm, seed, lane weights, code hashes, tokenizer and shard hashes, optimizer, timings
  sampler_summary.json         tokens delivered per lane and pack, epochs, share of each lane against its weight
  h1_summary.json              H1 (heldout_v1) scores: slices, lanes, pooled
  h2_summary.json              H2 (our validation shards) scores: packs, lanes, pooled
analysis/                    outputs of analyze.py and of the scripts below, for all 16 runs
  analysis.json                analyze.py, baseline B0, 10,000 bootstraps, default weights/caps.yaml (objective: 6 lanes incl. Indic)
  analysis_summary.csv         the same run: every comparison (level, kind, name, arm) with delta, CI, pass/fail
  noindic/analysis.json        analyze.py with weights/caps_noindic.yaml (objective: 5 lanes, no Indic; gives the mix W1).
                               Its analysis_summary.csv is byte-identical to the one above (the caps only change the objective), so it is not kept.
  fit_table.csv                OLS bpb = alpha + sum_l beta_l ln(w_l): alpha, beta, SE (residual and pure-error), lack-of-fit F and p, 22 targets
  fit_seed_fixed_effect.csv    the same fit with a seed fixed effect; SD of the seed effect; predicted change of W1 and of the default mix with its SE
  loo_by_arm.csv               leave-one-mix-out: predicted and observed value per left-out mix and target
  loo_summary.csv              per target: leave-one-mix-out RMS, largest miss, seed SD of a 2-seed mean, ratio
  loo_objective_by_arm.csv     leave-one-mix-out error of the objective itself (6-lane and 5-lane)
  supply/supply_alternative.json   d6_v1_supply.py: W1, B0 and the supply-constrained mixes against #959's merged supply (S0/S1/S2), reads and gaps (write-up section 13)
  observed_objective_by_run.csv   observed lane bpb and the two objectives for each of the 16 runs
  fitted_vs_observed_gain_by_arm.csv   fitted against observed objective gain over B0, per mix
  paired_noise_by_target.csv   SE of a 2-seed mean delta from the seed-paired differences, and the t of each arm
  best_mix_uncertainty.json    parameter bootstrap (20,000 draws) of the predicted best mixes (default / no-Indic objective, MAIN / EXTRAPOLATED):
                               lane changes with 95% intervals, objective interval, re-optimised weights, distance to the tried mixes
  parts/*.md                   the markdown tables behind d6_mix_v1.md (lane tables, fit, leave-one-out, best mix, science / math / Indic checks)
  logs/*.txt                   stdout of the commands below (d6_v1_s3.py prints parts/s3_bestmix.md)
scripts/                     d6_v1.py, d6_v1_tables.py, d6_v1_extra.py, d6_v1_s3.py (see below)
evidence/                    B4 leak, F2 and canary checks of the 73 proxy shards, and the skipped H3 (evidence/README.md)
```

`caps_noindic.yaml` (the objective of W1, with a comment on why Indic is left out) is in `teams/01-data-a/mix/weights/` next to `caps.yaml` (the place `analyze.py --caps` reads by default).

## The evidence files (7 files, not in the repo tree)

The per-document scores, training curves, composition file, check-run scores, D5 and D7 run files and the table of D6 train document ids are 7 files that are not in the repo (the repo guard refuses archives, data files and files over 5 MB). They are to be published as assets of a release of this repo (tag `d6-v1-evidence`; a maintainer creates it); until it exists they can be read from commit `7b0a7b6d3b4642d07ff81cd3ebe0961c40f954be` of PR #1046. `teams/01-data-a/mix/evidence/README.md` lists each with its size and sha256, has the download steps for both sources, a `SHA256SUMS` block that the check writes itself (so the check does not depend on a downloaded checksum file) and the unpack steps. They were on the release `d6-v1` of the author's fork before. Five of the seven files have the same sha256 as the assets of that release; the two run archives, `d5_runs_v2.tar.gz` and `d7_runs_v1.tar.gz`, were re-packed for this PR, so their sha256 differs from the ones on that release (old and new values are in that README). The commands below need `d6_v1_docs.tar.gz` (steps 1 to 3) and `d6_v1_check_docs.tar.gz` (check runs); get them first with steps 1 and 2 of "Download" in that README, into `teams/01-data-a/mix/evidence/`.

The `run_manifest.json` files under `runs/` were scrubbed of the device name only (`device_name` is `one 80 GB GPU`; no other field changed); the old and new sha256 of each are in the same README.

The 16 checkpoints (`model.pt`, 370 MB each) are not published.

## Regenerate `analysis/` from `runs/`

Needs Python 3 with numpy, pandas, scipy and pyyaml. The outputs were produced with Python 3.13, numpy 2.4, pandas 2.3, scipy 1.15, pyyaml 6.0; all random draws are seeded in the code, so a rerun gives the same numbers. Run from the repo root.

```bash
R=teams/01-data-a/mix/results/d6_v1
P=teams/01-data-a/mix/proxy
W=teams/01-data-a/mix/weights
T=$HOME/d6_v1_scratch

# 1. per-document files: get d6_v1_docs.tar.gz into teams/01-data-a/mix/evidence/ (Download, steps 1 and 2, in evidence/README.md), check it, unpack it next to the run manifests
#    (analyze.py needs them; the unpacked files are not committed)
E=teams/01-data-a/mix/evidence
mkdir -p "$T"
(cd $E && if command -v sha256sum >/dev/null; then sha256sum -c --ignore-missing SHA256SUMS; else shasum -a 256 -c --ignore-missing SHA256SUMS; fi)    # SHA256SUMS is the file written in step 2 of evidence/README.md; every file present must say OK
tar -xzf $E/d6_v1_docs.tar.gz -C $R/runs

# 2. analyze.py: default objective, and the objective without Indic (W1)
python $P/analyze.py --runs-dir $R/runs --baseline B0 --bootstrap 10000 --out $R/analysis
python $P/analyze.py --runs-dir $R/runs --baseline B0 --bootstrap 10000 --caps $W/caps_noindic.yaml --out $R/analysis/noindic

# 3. the extra tables (the scripts import analyze.py read-only; --state is a scratch pickle between 1 and 2, not a result)
python $R/scripts/d6_v1.py        --analysis $R/analysis --runs $R/runs --weights-dir $W --proxy-dir $P --state "$T/state.pkl"
python $R/scripts/d6_v1_tables.py --analysis $R/analysis --runs $R/runs --weights-dir $W --state "$T/state.pkl"
python $R/scripts/d6_v1_extra.py  --analysis $R/analysis --weights-dir $W --state "$T/state.pkl"
python $R/scripts/d6_v1_s3.py     --analysis $R/analysis --weights-dir $W
```

Step 2 writes `analysis.json` and `analysis_summary.csv` (and `noindic/*`); the scripts of step 3 read them and write the other files of `analysis/`, in this order.

| script | reads | writes |
|---|---|---|
| `d6_v1.py` | `analysis.json`, `analysis_summary.csv`, run summaries, mix files | `fit_table.csv`, `loo_by_arm.csv`, `loo_summary.csv`, `loo_objective_by_arm.csv`, `observed_objective_by_run.csv`, `best_mix_uncertainty.json`, the `--state` pickle |
| `d6_v1_tables.py` | `analysis_summary.csv`, the pickle, per-document files | `parts/s1_*.md`, `parts/s2_*.md`, `parts/s4_*.md`, `fitted_vs_observed_gain_by_arm.csv` |
| `d6_v1_extra.py` | the pickle, `best_mix_uncertainty.json` | `fit_seed_fixed_effect.csv`, `paired_noise_by_target.csv` |
| `d6_v1_s3.py` | `best_mix_uncertainty.json`, `loo_summary.csv` | `parts/s3_bestmix.md` |

Notes. The scripts find the run files either directly in `<arm>/s<seed>/` or in an `eval/` subfolder. `analyze.py` of `proxy/` (commit C2) writes one key, `excluded_from_fit`, that the copy used when the runs were scored did not; nothing else in `analysis.json` differs.

## Check runs: W1 x 3 seeds, B0 seed 1236, Sswap x 2 seeds

Analysis frozen in `teams/01-data-a/mix/d6_check_plan_v1.md`; it reuses `proxy/analyze.py` unchanged (same bootstrap, per-document files and RNG seeds as the 16 runs) and adds the outcome tables. The six new runs go in the same layout as the 16 (`<arm>/s<seed>/{run_manifest.json, eval/}`), next to them. The per-document check files (`<arm>/s<seed>/eval/h1_docs.csv` and `h2_docs.csv.gz` of the six runs) are in `d6_v1_check_docs.tar.gz`, an evidence file (see "The evidence files" above and `teams/01-data-a/mix/evidence/README.md`), so the check can be rerun from the repo. `d6_v1_check.py` reads `<arm>/s<seed>/{run_manifest.json, eval/{h1,h2}_summary.json, eval/h1_docs.csv, eval/h2_docs.csv.gz}` of all 22 runs (the 16 runs are used for the pooled paired noise), so it needs a folder of that layout. Run from the repo root.

```bash
R=teams/01-data-a/mix/results/d6_v1
E=teams/01-data-a/mix/evidence
T=$HOME/d6_v1_scratch
RUNS=$T/d6-runs      # the 16 runs plus the six new ones, in the layout above

# 1. build $RUNS from the repo. Needs d6_v1_docs.tar.gz unpacked into $R/runs (step 1 above; B0 seeds 1234 and 1235 and the other 14 runs) and
#    d6_v1_check_docs.tar.gz (get it as in evidence/README.md) unpacked into its own folder, not into $R/runs (analyze.py would take the six check runs into the fit)
mkdir -p $T/check_docs && tar -xzf $E/d6_v1_check_docs.tar.gz -C $T/check_docs
for d in $R/runs/*/s*; do r=${d#$R/runs/}; mkdir -p $RUNS/$r/eval; cp $d/run_manifest.json $RUNS/$r/; cp $d/h1_summary.json $d/h2_summary.json $RUNS/$r/eval/
  for f in h1_docs.csv h2_docs.csv.gz; do if [ -e $d/$f ]; then cp $d/$f $RUNS/$r/eval/; else cp $T/check_docs/$r/eval/$f $RUNS/$r/eval/; fi; done; done
#    (alternative with the Modal Volume g1-d6-proxy, not needed with the files above: `bash $R/scripts/fetch_check_runs.sh [--dry-run]` copies only the six runs, into ~/Workspace/era-v5-data/d6-runs by default)

# 2. the analysis: writes $R/analysis/check/{check_report.md, check.json, check.log}
python $R/scripts/d6_v1_check.py --runs-dir $RUNS --out $R/analysis/check

# tests of the outcome logic (and a dry run on existing arms when the 16 runs are on disk)
python -m pytest -p no:cacheprovider $R/scripts/test_d6_v1_check.py -q
```

Dry test on existing arms (Aup as W1 with its two seeds, Sup as Sswap; every output is labelled a stand-in): add `--standin --w1-arm Aup --w1-seeds 1234,1235 --b0-seeds 1234,1235 --sswap-arm Sup --sswap-seeds 1234,1235 --existing-summary $R/analysis/analysis_summary.csv --out <a scratch folder>`. `--existing-summary` recomputes the stored 16-run intervals as a check (max gap 1e-16).
