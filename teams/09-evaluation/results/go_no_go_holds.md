# Team 9 verdict for the #951 go/no-go gate (Gate A and watcher lag)

**Owner:** Team 9 (Evaluation). **Date:** Tue 1 Dec 2026, step 1,221 recheck added Thu 3 Dec.
**File the gate reads:** [`go_no_go_holds.json`](go_no_go_holds.json), passed to Team 5's checker as `--team9`.

**Scope.** TSAI's ruling for #951 (05 Architecture, 30 Nov 11:42 IST, written into `gates_v1.yaml` by #1066): this
verdict covers only Gate A and watcher lag. Gate B is "not measured" until the scaling-law fit and a matched baseline
exist. A go here does not pass Gate B.

## Verdict

| Check | Verdict | Rule | What we measured |
|---|---|---|---|
| `early_quality` (Gate A) | **go** | Team 9's held-out bpb matches the trainer on the same short-run checkpoint: pooled ±0.001, each group ±0.002, token and byte counts exact (Team 5, G5 30 Nov 00:26; TSAI 30 Nov 11:42) | Difference **0** on pooled, three-group mean, English, code, Indic mean and all 15 slices |
| `watcher` (integrity and lag) | **go** | Each commit is scored once, also after kills and a rollback. Tier A scores land within **1,800 s** of their commit (`eval_schedule.md` section 3) | Restart test PASS. Largest Tier A lag **940 s** |
| Gate B | **not measured** | Larger of 2 × the fit's held-out error and 2 × the eval spread near 1B tokens, per group | No fit and no matched baseline yet |

**What Gate A go means (TSAI, #1171 approval):** Team 9's scorer and the trainer give the same number on a CPU smoke
checkpoint (bpb 4.25). Rechecked on the dry run 2 step 1,221 weights on 3 Dec: PASS (section below).

## Gate A: evidence

**1. The scorer on main matches the trainer.** Team 5's trainer (`train_week2.py`, `kas_v2_smoke.yaml`, seed 1234,
40 CPU steps) logged its step-40 held-out numbers. Team 9's scorer then scored the same checkpoint on the same
`heldout_v1`.

| Metric | Trainer, step 40 | `rollout_scorer.py` (#1008) | `val_bpb.py` (#1051) | Limit |
|---|---:|---:|---:|---:|
| pooled bpb | 4.254999 | 4.254999 | 4.254999 | ±0.001 |
| three-group mean | 5.177321 | 5.177321 | 5.177321 | ±0.002 |
| English | 4.825202 | 4.825202 | 4.825202 | ±0.002 |
| code | 7.013604 | 7.013604 | 7.013604 | ±0.002 |
| Indic mean | 3.693155 | 3.693155 | 3.693155 | ±0.002 |
| scored tokens | 549,042 | 549,042 | 549,042 | exact |
| UTF-8 bytes | 3,775,551 | 3,775,551 | 3,775,551 | exact |
| largest of 15 slice differences | | 0 | 0 | |

- `rollout_scorer.py` is the merged scorer. The copy that was proved (#1008 at `dd5c6f3f`) is byte-identical to main's
  (git blob `adfb283d`; merged as `4e9aa524`).
- Posted on [#1008](https://github.com/theschoolofai/era-v5-lab/pull/1008#issuecomment-7271941770) and
  [#1051](https://github.com/theschoolofai/era-v5-lab/pull/1051#issuecomment-7271941000) (30 Nov, with the commands).
- Team 5's model code changed after the proof (main `f8e71dd5`, 30 Nov). So on 1 Dec the same checkpoint export was
  scored again with main `a9989ee0`'s `rollout_scorer.py` and Team 5 code: the same numbers, difference 0 on every
  row above (1,212 s on CPU).
- `val_bpb.py` (#1051, still open) was proved at its older head `eb19c459`. A second Team 9 rerun at head `7fd0532b`
  (1 Dec) is an independent proof. It trained the same config, training text and held-out set separately.
  Its torch (2.13.0) differs from ours (2.14.1), so its weights differ: `final_model_sha256` `56a600f6…`.
  Its trainer's step-40 pooled bpb is 4.241562, and `val_bpb.py` gives 4.241562. The difference is 0 on pooled,
  every group and all 15 slices, with tokens and bytes exact
  (`val_bpb/results/2026-11-30_shortrun_reference/` in #1051).

**Inputs (for a rerun):** weights `final_model_sha256` `0fc9f949828edb84c87adba46021727dafa981f9189e7cd3b90e68fb5a7a3adc`;
`checkpoint.pt` `8003bc3c…`; `heldout_v1.jsonl` `21c6e4b2…` (same as `teams/05-architecture/results/heldout_v1.sha256`);
p1536 tokenizer `e6b93a93…`; config `ee47b7e7…` (inherits `kas_v2_smoke.yaml`, only sets `run.max_time_min: 120`);
training text `f216bad1…` (64 synthetic lines). The config and the training text were shared for the #1051 rerun.

**2. An independent check.** Team 9's [#1078](https://github.com/theschoolofai/era-v5-lab/pull/1078) (merged,
`1481668e`) re-implements the metric without calling the trainer's `evaluate()`. On a separate step-10 checkpoint
(`t1.yaml`), from [`scorer_proof.json`](scorer_proof.json): pooled difference 4.75e-09, groups 1.35e-08 (three-group),
1.90e-08 (code), 2.84e-09 (Indic mean); tokens and bytes exact.

## Watcher: evidence

- **Integrity.** [`harness_lab/logs/watcher_restart_test.log`](../harness_lab/logs/watcher_restart_test.log)
  ([#902](https://github.com/theschoolofai/era-v5-lab/pull/902), merged `4de5eed5`). It replays the 9 dry run 2
  commits with planned kills, 12 random kills, a restore and ClickHouse load kills. Every run with the fix ends
  `RESULT PASS`: each commit scored once, no two scorers at once, no scorer left running. The 2 FAIL runs are the
  base code without the fix, as intended. Rollback handling: [#896](https://github.com/theschoolofai/era-v5-lab/pull/896)
  (merged `f28c13b4`).
- **Lag.** Largest Tier A lag across the PASS runs: **940 s** of replayed run time (the replay runs faster than real
  time). Laptop rehearsal of dry run 2 in real time, CPU:
  **476.5 s** ([`watcher_dry_run_2_rehearsal.log`](../harness_lab/logs/watcher_dry_run_2_rehearsal.log)). Both are under
  1,800 s.

## What this verdict does not cover

- **Gate B.** Not measured, per TSAI's ruling.
- **Lag at main-run size.** Not measured yet on the eval slot (the "Open" item in `eval_schedule.md` section 3).
- **The watcher beside a real run.** Our watcher did not run beside dry run 2 (TSAI, G9 28 Nov 07:47). The separate
  eval device is the firewall rule and #917's design, not yet a measured setup.
- **The dry run 2 checkpoint, until 3 Dec.** Gate A was proved on short-run checkpoints. TSAI shared the step 1,221
  weights on 3 Dec and the recheck passes (next section).

## Recheck on dry run 2, step 1,221 (3 Dec)

Two Team 9 scorers, run separately, give the same numbers to six decimals: `val_bpb.py` (#1280,
[`dryrun2_step1221`](dryrun2_step1221/README.md)) and the independent scorer (`verify_bpb_scorer.py`, CPU, float32) on TSAI's `checkpoint.pt` (`03378a4e…`, weights
`final_model_sha256` `8d1600b2…`), against the trainer's logged row (GPU, bf16). **PASS, so `early_quality` stays go.**

| Metric | Trainer, step 1,221 | Team 9 | Difference | Limit |
|---|---:|---:|---:|---:|
| pooled bpb | 2.056087 | 2.056005 | −0.000081 | ±0.001 |
| three-group mean | 2.377783 | 2.377746 | −0.000037 | ±0.002 |
| English | 1.768698 | 1.768646 | −0.000052 | ±0.002 |
| code | 3.407342 | 3.407382 | +0.000041 | ±0.002 |
| Indic mean | 1.957311 | 1.957210 | −0.000101 | ±0.002 |
| scored tokens | 549,042 | 549,042 | equal | exact |
| UTF-8 bytes | 3,775,551 | 3,775,551 | equal | exact |
| largest of 15 slice differences | | | 0.000205 | |

The differences are not 0 because the devices differ (GPU bf16 against CPU float32), as in the step-0 rebuild (#1249).
Two scorers ran, not three (`rollout_scorer.py` did not). Commands, checks and limits: [`step1221_dryrun2/README.md`](step1221_dryrun2/README.md) and #1280's folder.

## What turns a go into a hold

- `early_quality` → **hold** if Team 9's score of dry run 2 step 1,221 misses the trainer's 2.0561 (pooled ±0.001) or
  its groups (three-group 2.3778, code 3.4073, Indic mean 1.9573; ±0.002). Checked on 3 Dec: no miss (above). A change to the
  scoring code, or to Team 5's model code that the scorer imports, needs the short-run proof again.
- `watcher` → **hold** if a Tier A score lands more than 1,800 s after its commit during the run, or if a commit is
  scored twice or not at all.
- Team 9 changes the JSON file by PR and says so in G5 and on #951.

## Checker output

```
python teams/05-architecture/lab5/go_no_go/check_gates.py --run teams/05-architecture/results/dryrun2-1234 \
    --team9 teams/09-evaluation/results/go_no_go_holds.json
```

Output on main `99f7b172`, 1 Dec 2026:

Gates for `teams/05-architecture/results/dryrun2-1234`: **NO-GO**

| Gate | Result | Detail |
|---|---|---|
| Run health | PASS | 1221 training steps, all finite |
| Loss vs scaling-law prediction at 1B tokens | PENDING | no scaling-law fit yet (lead addition 9); the run has seen 8,365,665 real tokens |
| Resume test (Team 7) | PENDING | no Team 7 restart or restore result on the main-run config yet |
| Router evenness | FAIL | worst busiest expert 8.00x the even share (step 50, layer 5); passes only under 5x = 31.25% at 16 experts in every layer (exactly 5x fails); over the line at 24 layer-steps, steps 50 to 300; an expert with zero tokens after step 200 at 33 layer-steps (first: step 250, layer 7) |
| Evaluation pass at step 0 (Team 9) | PENDING | no eval_mini_v1 scores for the main run's step-0 checkpoint yet |
| Tokens per second | PENDING | measured 2,299 real tokens/s (row fill 41.8%); measured idle share 24% (allowance 24%); rows not packed (fill under 90%), so this is not the main-run rate: measure the gate on a run with packed rows (#890); the token budget and the time budget are not set, so there is no floor yet |
| Team 9 holds: early quality, watcher lag (#931) | PASS | Team 9: go on early_quality, watcher. Gate B is not measured; early_quality is Gate A only (evidence: Gate A: Team 9 scorer = trainer on the short-run checkpoint, difference 0 (#1008 scorer, #1051), independent check #1078; watcher: #902 RESULT PASS, Tier A lag max 940 s (limit 1,800 s); see teams/09-evaluation/results/go_no_go_holds.md) |

The other gates are Team 5's and are unchanged by this file. The overall result stays NO-GO because of them.
