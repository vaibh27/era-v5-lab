# D6 independent bootstrap check

AditeyaAItronics · Team 1 (Data A) · Lab 5, task D6 (evaluation and bootstrap side) · 30 Nov 2026

**Dependency on #1046.** The comparisons read two files of PR theschoolofai/era-v5-lab#1046, which is still open: `teams/01-data-a/mix/d6_mix_v1.md` (for the 16-run check, which also parses W1's weights and −0.0208 from it) and `teams/01-data-a/mix/results/d6_v1/analysis/check/check.json` (for the check-run follow-up). The versions used are at #1046's head **`fe602aeb`** (`sourav-dhar/era-v5-lab`). Until #1046 merges, fetch them from that commit (see Reproduce); once it merges, they are at the same paths in this repo. The checks themselves run without them; only the comparison needs them.

An independent recomputation of the error bars and the best mix of D6's 16 proxy runs (PR theschoolofai/era-v5-lab#1046, `teams/01-data-a/mix/d6_mix_v1.md` at `fe4fc01a`). It reads only the per-document scores of the release `d6-v1` and the mix weights; it does not import or read D6's analysis code (`proxy/analyze.py`, `results/d6_v1/scripts/`), so every number here is a second, separate computation.

*Setup of the runs checked: 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0. 8 mixes × 2 seeds = 16 runs.*

## Result

All **656** numbers compared with `d6_mix_v1.md` agree within tolerance, and **all 98 decision-rule flags agree** (62 `*`, 28 `†`, 8 none). Compared:

- H1 and H2 mean bpb and seed range of every lane, arm and pooled score (sections 4).
- Every seed-paired delta vs B0, both ends of its 95% interval, and its flag (section 4).
- alpha, the five betas and their SEs, and the lack-of-fit F of all 11 fit targets (section 5).
- The best mix of the 5-lane objective and W1's predicted change vs B0 (section 6).

Tolerances: 0.00006 for numbers printed to 4 decimals; 0.0006 for interval ends, because my 10,000 resamples are a different random draw (seed 20261130) from D6's; 0.02 for F.

**Best mix.** My own search (exact KKT solution of the log-weight objective with the same bounds: range of weights tried, floor 0.02, caps math 0.20 and english 0.70, Indic fixed at 0.08) gives english 0.335, code 0.292, code-adjacent 0.100, math 0.148, science 0.045: **W1**. Predicted change of the objective vs B0: **−0.0208** (D6: −0.0208).

**Uncertainty of the best mix, by a different method.** D6 uses a parametric bootstrap of the fit (t, 10 df). Here the uncertainty comes from resampling the data and refitting and re-optimising each time (2,000 resamples):

| method | W1's predicted change vs B0, 95% | english | code | math | code-adjacent, science |
|---|---|---|---|---|---|
| D6, parametric (fit residuals) | −0.0208 [−0.0270, −0.0147] | 0.300 / 0.336 / 0.385 | 0.264 / 0.294 / 0.325 | 0.103 / 0.149 / 0.160 | 0.100, 0.045 in all draws |
| this check, documents resampled | [−0.0237, −0.0176] | 0.300 / 0.335 / 0.367 | 0.273 / 0.293 / 0.317 | 0.123 / 0.147 / 0.160 | 0.100, 0.045 in all draws |
| this check, documents and seeds resampled | [−0.0252, −0.0163] | 0.300 / 0.338 / 0.379 | 0.266 / 0.293 / 0.327 | 0.112 / 0.146 / 0.160 | 0.100, 0.045 in all draws |

Weights are 2.5 / 50 / 97.5 percentiles of the re-optimised mix. P(W1's predicted change < 0) is 1.000 under both resampling schemes.

What this adds:

- **The same answer by a second method.** Both resampling schemes put the optimum at W1, with code-adjacent at its upper bound (0.100) and science at its lower bound (0.045) in every resample, so the boundary solution is not an artefact of the parametric bootstrap.
- **My intervals are narrower than D6's, and that is expected, not a disagreement.** Document resampling measures document sampling (and, in the second row, seed choice); it does not include the fit's lack of fit. D6's parametric interval uses the residual variance, which does. D6's wider interval is the more honest one for the prediction, and D6's frozen W1 rule ([−0.033, −0.009], widened again by the objective's leave-one-out error) is wider still.
- **English reaches its lower bound (0.300) at the 2.5th percentile** in both schemes, as in D6: the data say "less English", not how much less.

**One claim checked directly.** D6 says B0's H1 math seed range (0.0288) is "mostly one document". It is: `owm-test-000056` (8.0% of the math bytes) contributes 0.0189 of the 0.0288; without it the range is 0.0099. This is why most H1 math deltas get `†` and not `*`.

**Data integrity.** The 16 runs score the identical documents in the identical order with identical byte counts (checked on load; H1 1,059 documents, doc-list sha256 `7098a790…`; H2 10,219 documents, `a1f710b6…`). The release archive matches its published sha256 (`ade712ca…`). The mix weights in `mixes_d6_v1.json` match `weights/*.yaml` of #1046 exactly.

## Follow-up: the 6 check runs, against the frozen plan (2 Dec 2026)

Asked for in TSAI's review of #1085. `d6_check_plan_runs.py` applies the rules of `d6_check_plan_v1.md` (frozen before the runs) as written in the plan, with this check's own loader and bootstrap; it does not use D6's analysis code (`proxy/analyze.py`, `results/d6_v1/scripts/d6_v1_check.py`). Runs: W1 seeds 1234, 1235, 1236; B0 seed 1236; Sswap seeds 1234, 1235 (`d6_v1_check_docs.tar.gz`, sha256 `c3829e32…`, matched), each paired with B0 at the same seed; the other 7 arms of the 16 runs give the pooled paired noise for the Indic t. Same documents and bytes as the 16 runs (checked on load).

*Setup of the runs checked: as above (92M dense, 99,991,552 tokens per run, Muon 0.006 and AdamW 0.001, WSD); seeds W1 1234/1235/1236, B0 1234/1235/1236, Sswap 1234/1235.*

**W1: confirmed** (the plan's outcome table, first row that applies). Objective delta vs B0 by seed −0.0095, −0.0096, −0.0080; mean **−0.0090 [−0.0117, −0.0063]**, inside the widened interval [−0.033, −0.009] and all three seeds below 0; H2 code-adjacent −0.0541, better than Aup's −0.0419. The gain is less than half the predicted −0.0208 [−0.0270, −0.0147]: it sits at the edge of the widened interval.
- Expected rises: English +0.0386 and science +0.0361 (H1), both inside their widened intervals [+0.0266, +0.0451] and [+0.0224, +0.0465].
- Flags (beside the decision, not changing it): H2 english and H2 science regress (the H2 counterparts of the expected rises); Indic pooled and indic_mean have |t| ≥ 3 (+3.7, +3.6; the 3-seed mean rises by about +0.008); mr |t| = 4.3; pa regresses by the rule (+0.071).

**Sswap: science tokens help.** H1 sci −0.0044 and −0.0056, H2 science −0.0036 and −0.0077 by seed, all below 0 (fit predicted −0.005 and −0.008). The side check holds: H1 code +0.0549 (fit +0.049).

**Against D6's `check.json`:** **902 values compared, 1 outside tolerance**: every per-seed and mean delta, every threshold and seed range, every flag, regression and Indic SE and t, both outcome tables and the flag list agree; interval ends agree within 0.001 except one. The one is the lower end of the Sswap H1 math interval for seed 1235 (−0.0614 here, −0.0602 in D6), from 5,000 resamples on the 55 math documents with one heavy document: with three other RNG seeds this end is −0.0616, −0.0630 and −0.0612, so the difference is resampling noise.

**On the one difference in the check in #1046** (`check/d6_check_runs.py`, built on this script): it flags Sswap H2 english `*` where D6 gives `†`, because it takes the B0 range over seeds 1234 and 1235 only (0.0012); D6, and this follow-up, take B0's range over its 3 seeds (0.0039). The plan fixes the 3-seed B0 range for W1's lanes and has no lane rule for Sswap, so this is a choice of definition, not an error in either; with the 3-seed range the flag is `†`, as in D6.

Outputs: `results/d6_v1_check_plan/` (`plan_check_report.md`, `plan_check_deltas.csv`, `plan_check.json`).

```
python teams/01-data-a/mix/check/d6_check_plan_runs.py --runs <8 runs: B0 s1234-6, W1 s1234-6, Sswap s1234-5> \
    --runs16 <the 16 runs> --out teams/01-data-a/mix/check/results/d6_v1_check_plan \
    --reference teams/01-data-a/mix/results/d6_v1/analysis/check/check.json
```

**Changes from TSAI's review of #1085:** `check_report.md` now prints the number of flags compared (98) next to the flags that differ (0); W1's weights and −0.0208 are read from `d6_mix_v1.md` (the W1 row of the section 3 table and the objective row of section 6) instead of being typed in. Rerun against the note at `fe602aeb`: 656 of 656 within tolerance, all 98 flags match, `best_mix.json` unchanged.

## Method

- **bpb** of any group = sum bits / sum bytes; `indic_mean` = mean of the 11 Indic slice bpbs.
- **Paired delta** = arm minus B0 at the same seed, mean over the 2 seeds (equal to averaging per-document bits over seeds first, because the bytes are the same in every run).
- **Bootstrap**: 10,000 resamples of documents within each stratum (H1: slice; H2: pack), the same resampled documents for every run; percentile 95% interval.
- **Decision rule** (d6_mix_v1.md section 2): `*` if |delta| > max(arm seed range, B0 seed range) and the interval excludes 0; `†` if only the interval excludes 0.
- **Fit**: per target, OLS of bpb on [1, ln w] for the five free lanes over the 16 runs (10 residual df); lack-of-fit F from the 8 seed pairs (pure error, 8 df; lack of fit, 2 df).
- **Best mix**: minimise the equal-weight mean of the five objective targets (H1 en, code, math, sci; H2 code-adjacent) over the five free lanes, by the exact KKT solution (tested against SciPy's SLSQP).

## Files

- `d6_bootstrap_check.py`: the check. `mixes_d6_v1.json`: the mix weights and the objective.
- `d6_check_plan_runs.py`: the follow-up on the 6 check runs (above). `tests/test_d6_check_plan_runs.py`: 13 tests of the plan's rules (the W1 outcome table and its boundaries, the Sswap outcome, Indic targets, the flags, flag names matched to D6's).
- `tests/test_d6_bootstrap_check.py`: 9 tests on synthetic runs with known answers: bpb definition, a planted effect is found, null coverage about 95% across data sets, a shared seed shift cancels in paired deltas, coverage of the ratio interval, the flag rule, the best-mix solver against SLSQP, the lack-of-fit F, and refusal of runs with different documents.
- `results/d6_v1/`: `bpb_by_run.csv`, `paired_deltas.csv`, `fit.csv`, `best_mix.json`, `check_report.md`.

## Reproduce

From the repo root (Python 3.12, numpy, pandas, scipy). It runs on a CPU machine; no GPU is needed.

**1. Download the two archives of the release `d6-v1` and check them.** Both checksums are those published on the release (its `SHA256SUMS` and the asset digests); stop if either line does not say `OK`.

```
mkdir -p /tmp/d6 && cd /tmp/d6
curl -LO https://github.com/sourav-dhar/era-v5-lab/releases/download/d6-v1/d6_v1_docs.tar.gz
curl -LO https://github.com/sourav-dhar/era-v5-lab/releases/download/d6-v1/d6_v1_check_docs.tar.gz
cat > d6.sha256 <<'EOF'
ade712ca8357588245effcd95808b90b2248f864b33bf935ab7bf662ef615b39  d6_v1_docs.tar.gz
c3829e323b10ba79e0a75bbe6c6bd775e6105e03590181aa02cc735c7d14c6e1  d6_v1_check_docs.tar.gz
EOF
sha256sum -c d6.sha256           # macOS: shasum -a 256 -c d6.sha256
```

Expected output: `d6_v1_docs.tar.gz: OK` and `d6_v1_check_docs.tar.gz: OK`.

**2. Unpack.** The 16 runs go to `runs16/<arm>/s<seed>/`. The check-run archive keeps its files under `<arm>/s<seed>/eval/`, so they are copied, with B0 seeds 1234 and 1235 from the 16 runs, into one folder of 8 runs:

```
mkdir -p runs16 check runs8
tar -xzf d6_v1_docs.tar.gz -C runs16
tar -xzf d6_v1_check_docs.tar.gz -C check
for r in B0/s1234 B0/s1235; do mkdir -p runs8/$r && cp runs16/$r/h1_docs.csv runs16/$r/h2_docs.csv.gz runs8/$r/; done
for r in W1/s1234 W1/s1235 W1/s1236 B0/s1236 Sswap/s1234 Sswap/s1235; do
    mkdir -p runs8/$r && cp check/$r/eval/h1_docs.csv check/$r/eval/h2_docs.csv.gz runs8/$r/; done
cd -
```

**3. Get the reference files of #1046 at `fe602aeb`** (skip once #1046 is merged; they are then at the same paths in the repo):

```
R=https://raw.githubusercontent.com/sourav-dhar/era-v5-lab/fe602aebe6ad3eca47b45e5d7d4f171010f07425/teams/01-data-a/mix
curl -L -o /tmp/d6/d6_mix_v1.md $R/d6_mix_v1.md
curl -L -o /tmp/d6/check.json   $R/results/d6_v1/analysis/check/check.json
```

**4. Run both checks and the tests.**

```
python teams/01-data-a/mix/check/d6_bootstrap_check.py --runs /tmp/d6/runs16 \
    --out teams/01-data-a/mix/check/results/d6_v1 \
    --reference /tmp/d6/d6_mix_v1.md --resamples 10000 --fit-resamples 2000 --seed 20261130
python teams/01-data-a/mix/check/d6_check_plan_runs.py --runs /tmp/d6/runs8 --runs16 /tmp/d6/runs16 \
    --out teams/01-data-a/mix/check/results/d6_v1_check_plan --reference /tmp/d6/check.json --seed 20261130
python -m pytest -p no:cacheprovider teams/01-data-a/mix/check/tests -q
```

Both reports print the RNG seed they were run with; with `--seed 20261130` they reproduce the files in `results/` exactly.

## Limits

- This checks the analysis of the 16 runs, not the runs themselves: it takes the per-document bits as given.
- With 2 seeds per arm, the "documents and seeds" scheme can only draw from two seeds; it shows the seed effect only roughly.
- Like D6's intervals, these do not cover whether the ranking holds at full model size or a longer run.
- The check runs are covered by the follow-up above. Like the 16-run check, it checks the analysis of the runs, not the runs themselves.
