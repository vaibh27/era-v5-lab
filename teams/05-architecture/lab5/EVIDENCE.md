# Team 5, Lab 5: evidence list

**Owner of this list:** @asraj (the brief asks each team to name one person; claimed in 05 Architecture, 28 Nov).
**Due:** Wed 2 Dec 2026, 07:00 IST, with 70% by Mon 30 Nov (three-day rule).
**State as of:** Mon 7 Dec, lab main `9e90289`. PR states and current open heads re-checked against GitHub on 7 Dec (#946 and #1003 merged, #1048 closed). Every hash is a merge commit on main or the current head of the named open PR. Historical deadline findings remain labelled separately below.

How to read it: one row per brief item. **Evidence** names the command or the file behind each number. **Kind** says
whether the numbers are *measured* (a run or a count), *computed* (exact arithmetic from configs), *estimated* (a
formula with assumptions) or *not yet* (approach only, with the date and the commit it was checked at). An item is
done when a reviewer can reproduce it from the command, it passes its named check, and every difference from the
reference is written down (brief, "What counts as done").

The model size is not named here. A1 and B3 below are **design examples, not the production scale**; TSAI sets the
production scale, and `config_v1.yaml` stays empty until then.

Owners are named by GitHub handle. Rows use the owners' evidence on #968, checked against current PR descriptions and statuses on 2 Dec. A hash marked "draft" is the head of an open draft PR; merged items cite the merge commit on main.

## Tasks (evidence: a PR with the packed format and the config)

| Item | Owner | PR (head read) | State | Evidence | Kind | Open |
|---|---|---|---|---|---|---|
| Packed-row format with document mask, and how the trainer reads it; match Team 6's loader | @deepjyotisaha | #890 (merged `bcef047a`); #1006 (merged `7ecd9ecd`) | merged | `lab5/packed_rows/` (`measure_fill.py`, `measure_attention.py`, `piece_check.py`); `tests/test_mixture_source.py`. Team 6's loader matches the format (PASS, 0 differences); Team 6's mixture loader (#991) is the trainer's batch source (#1006) | measured | |
| Fill `data.seq_len` | @revantg; @deepjyotisaha | #825 (merged `aec02c3b`); #891 (merged `0b24f3b8`) | input only | #825: 2,048 to start, 4,096 as the first extension. #891 (30 Nov): proposed, to be tested, 4,096 from the start now that packing removes the padding | measured (Kaggle free GPU, fp32, early screens) | stays empty until TSAI accepts a value; it does not wait on the corpus-v1 count |
| Fill the model size | @shivman | #1048 (closed 4 Dec, not merged) | closed | the proposal (`docs/model_size_proposal.md`, one shape from `sizing.py --corpus-tokens 3.61e9`, #821) was in #1048 only, which was closed on 4 Dec without merging; it is not on main | computed | TSAI's decision; config v1 unchanged |
| Sequence-length strategy, and review of pre-training speed-ups (TST first) | @deepjyotisaha | #891 (merged `0b24f3b8`) | merged | `lab5/sequence_length/` (`seq_numbers.py`, `speed_check.py`, `distant_fact.py`): rate at 2,048 1,163 to 1,279 real tokens/s on free GPU; a 4,096 row of dry run 2's model does not fit a 15 GB free GPU in fp32 | measured (free GPU) | |
| TST in the paper's form, a small screen (follow-up to #891) | @deepjyotisaha | #1089 (draft, head `92f4344b`) | plan | the code and notebooks are built; the screen has not been run | not yet (1 Dec, draft #1089 head `92f4344b`) | not run by the Lab 5 deadline |

## Design tasks from TSAI

| Item | Owner | PR (head read) | State | Evidence | Kind | Open |
|---|---|---|---|---|---|---|
| 1. Study table (Qwen3/3.5, Kolibri-1, DeepSeek-V3/V4, GLM-4.5, MiniMax M2) | @tanmays369 | #906 (squash-merged as `8e45f2ab`) | merged | `docs/model_study_table.md`, `scripts/model_study_table.py` (counts from each `config.json`) | computed | |
| 2. Two sparse designs (30B at 8-10% active, 100B at 2-3% active) | @tanmays369 | #906 (squash-merged on main as `8e45f2ab`) | merged | `docs/model_designs_v1.md`, `scripts/model_design_search.py`. Design examples, not the production scale: A1 29,729,754,145 / 2,550,664,225 (8.6%), B3 98,382,319,649 / 4,010,479,649 (4.1%); equal to `sizing.py` to the parameter | counts computed; memory estimated (sharding formula, 20 GB activation reserve assumed) | **B3's 4.1% is outside the brief's 2-3%.** B3 does not fit 8 x 80 GB with FP32 weights and gradients (167.6 GB resident, 118.4 GB offloaded) |
| 3. Growth strategy: dense to MoE, depth growth, expert growth | @udisinghania | #897 (merged `597f7f51`, evidence); #1137 (merged `606ae9e9`, implementation) | both merged | `lab5/growth/GROWTH_STUDY.md`, `RESULTS.md`, `DT3_DELIVERY.md`, `REVIEW_AND_REPRODUCTION.md`, `RECOVERY_EVIDENCE.md`; target paths and eight-GPU estimates linked from the delivery checklist. Run 2: 20 continuations over two seeds, 55,030,260 aggregate targets, models 52.63M to 92.46M. Tiny recovery qualification: 132 reported checks across eight stage/seed cases with SIGKILL receipts on free GPUs. The 94-file evidence layout preserves individual records in indexed collections; `audit_review_evidence.py` checks the records. | measured short screens and recovery checks; computed parameter counts; estimated eight-GPU memory | below TSAI's 100M-500M tokens per growth-step protocol; no decisive overall winner; routing health fails in the screens; interior-ending head repair proposed, untested; eight-GPU placement estimated, not executed |
| 4. Router balance | @deepjyotisaha | #892 (merged `0250c4f0`); #1093 (merged `1ca1c22f`) | both merged | `lab5/router_balance/`; `lab5/router_adamw/README.md`; `jobs/evidence/2026-12-01-router-adamw/` and `jobs/evidence/2026-12-02-router-adamw-seed1235/`; `jobs/evidence/2026-12-01-router-adamw/measures.py` recomputes the reported measures. | measured (two seeds, early screen; seed 1234 A4b+A7 is the separate #892 run) | A4b+A7 is recommended over A4b+A7x by the two-seed screen; A8 is not proposed. Held-out bpb for A7 vs A7x: 2.031 vs 2.080 (seed 1234), 2.064 vs 2.126 (seed 1235, side by side). A7 still does not fully pass the router gate: last over-threshold check at step 450 and five dead experts from step 300 at seed 1235. A7 has higher Muon-step time and memory costs; no production-default or growth-lineage validation is inferred. |
| 5. Residual stream | @shivman | #946 (merged `540d8a99`, 6 Dec) | merged | `lab5/design_5_6/residual_stream.py`, `residual_stream_result.json`, `test_residual_stream.py`: width 64, 8 layers, seeds 1234, 1235, 1236; held-out cross-entropy on a two-token-sum task, not held-out bits per byte | measured (small, synthetic) | not at 49M-100M; not bits per byte |
| 5b. When to introduce DroPE | @shivman | #946 (merged `540d8a99`, 6 Dec) | plan | `lab5/design_5_6/README.md` | not measured (#946 merged `540d8a99` as a plan, 6 Dec) | |
| 6. Architecture discovery at 49M-100M (four comparisons) | @shivman | #946 (merged `540d8a99`, 6 Dec) | plan | `lab5/design_5_6/README.md` | not measured (#946 merged `540d8a99` as a plan, 6 Dec) | |
| 7. Speed profile of one step, test two fusions or overlaps | @vedang-patel-10 | #1056 (merged as `b1f36ef8`, 1 Dec) | merged | `lab5/task7_profile/` (`profile_step.py`, `profile_qkv.py`, `profile_interleaved.py`, `trace_summary.py`, evidence reports): one free GPU, fp32, 50.37M model with the KAS v2 head; optimizer 66.29% of summed GPU activity in the eager trace; two candidates tested (combined QKV, combined expert gate/up) plus SDPA, two seeds, interleaved blocks; gradient-coverage and resume checks passed | measured (free GPU, fp32, 128-token rows) | the effect on step time is inconclusive (small favourable paired differences, blocks favour both sides); a 68.63 ms gap in captured GPU activity is unexplained |
| 7, support. Shared gradient-coverage check for speed and kernel claims | @vpw | #953 (draft, head `2e738e6a`) | draft | `lab5/gradient_coverage/grad_coverage.py`, `tests/test_lab5_grad_coverage.py` | code + tests | |
| 8. bf16 vs fp8 (per-tensor, block) for the expert matmuls | @Anusha-raju (trainer side); @sourav-dhar (kernel level) | #1030 (merged `1d73f716`); #1015 (open, head `89ffa339`) | #1030 merged; #1015 open | #1030: `lab5/precision/`: why fp8 cannot run in the current trainer, the small-GPU crossover and eager control, the small-GPU ablation running both scripts side by side, the simulated scale-granularity error. #1015: `lab5/fp8_expert_matmuls/` (`fp8_bench.py`, raw large-GPU log and jsonl): per-tensor, rowwise and block scaling for 8 expert shapes | measured (small GPU: #1030; large GPU: #1015, open) | measured on the large GPU (#1015, open): bf16 was faster than every fp8 arm for 768-wide experts (the #906 design examples) up to 16,384 tokens per expert; fp8 wins only for experts at least 1,536 wide at at least 4,096 tokens per expert. The current trainer cannot use fp8 |
| Optimizer rule: Muon on every 2D matrix, AdamW on 1D, no weight decay on Muon | @udisinghania | #913 (merged `08fc4db8`) | merged | `harness/week2/optim.py`: grouping by tensor shape | code | |
| Optimizer rule: idle experts (exact-zero gradients) | @udisinghania; @tanmays369 | #919 (merged as `9fc2fb0d`) fix; #875 (merged as `ddc36a66`; the xfail markers are removed in that merge) tests | merged | `tests/test_week2_muon_idle.py`; `harness/week2/test_muon_zero_grad.py`: 4 passed on main `99f7b172` (re-run for this list); router tests updated after #919 (on main as `16c5768a`) | code + tests | |
| Optimizer rule: save and restore Muon momentum | Team 7 | #899 (merged `725fa613`), #945 (merged `d9745be9`) | merged | Team 7 `support/tests/test_ckpt.py` T32-T34 | tests | |

## Lead additions

| Item | Owner | PR (head read) | State | Evidence | Kind | Open |
|---|---|---|---|---|---|---|
| 9. Scaling-law fit (3 sizes x 3 token budgets, one held back) | @shivman | #946 (merged `540d8a99`, 6 Dec) | plan | `lab5/design_5_6/README.md` | not measured (#946 merged `540d8a99` as a plan, 6 Dec) | the 9 runs; Gate B and the loss gate in `lab5/go_no_go/` need the fit |
| 10. Training recipe (schedule, batch, reset after growth, spike guards, checkpoint averaging; two tests at 100M) | @deepjyotisaha | #893 (merged `cb16a382`) | merged | `lab5/recipe_and_gates/` (`recipe_evidence.py`, `average_weights.py`): read from dry run 2 and #892's runs; split posted on #893 (LR reset: @udisinghania, #897; gate sheet: #951; tokens/s and router values: @deepjyotisaha, given on #893 on 30 Nov) | measured (early screens, from existing runs) | the two tests at 100M |
| 10, contribution. Learning-rate reset and warm-up after growth | @udisinghania | #897 (merged `597f7f51`) | merged | `lab5/growth/RUN3_LR_RESULTS.md`, `LR_RESET_HANDOFF.md`, `evidence/lr-length-v1/`: six matched continuations, 0%, 1% and 5% warm-up x two seeds, 16,507,212 aggregate targets | measured (early screen) | seed rankings disagree, no proven optimal warm-up; all optimizer groups were reset; to be tested to TSAI's protocol |
| 11. Context plan (which stage at which length; recalibration and/or a longer stage) | @vpw | #1003 (merged `52ae8151`, 5 Dec) | merged; approach note and toy results | `lab5/long_context/README.md` and `results/needle_toy_posfree_seed1234.json`, `seed1235.json`: a toy position-free needle baseline (a mechanism check) | measured (toy, two seeds) | TSAI requested wording fixes on this head at 4:47 PM IST on 2 Dec. The context plan note is not design task 5b, and it does not choose a fraction, a recalibration length, a sequence length or a learning rate |
| 12. Go / no-go gates for the main run | @asraj | #951 (merged `d593af8a`), #1032 (merged `ce3ef64b`), #1066 (merged `22687a1f`), #1128 (merged `4ef50397`), #1132 (merged `ab26bf89`) | merged | `lab5/go_no_go/check_gates.py`, `gates_v1.yaml`. Dry run 2: health PASS, router FAIL, five PENDING. #1032: TSAI's review points on #951, the measured idle share (24%) and the packed-rows check. #1066 (lead): TSAI accepted the Team 9 Gate B rule on 30 Nov. #1128: #891's same-window rule. #1132: the router values from #893 are an early screen, and the speed reference gives its dtype and profile | measured (dry run 2) | Gate B not measured until the fit and a matched baseline exist; the token budget (corpus-v1 count times passes) and the time budget; Team 7's main-config restart test; Team 9's step-0 scores. Every gate except Gate B's rule is a proposal. Team 9's verdict (#1171, merged as `3aac223d`): go on Gate A and watcher lag; with its `go_no_go_holds.json` the Team 9 row is PASS (re-run for this list), and the run stays NO-GO on the other gates |
| 12, automation. Gates on every run report; a failed or pending gate blocks the next stage's job request | @deepjyotisaha | #1118 (merged `a5da1f75`, 1 Dec) | merged | `lab5/go_no_go/gate_record.py`, `check_request.py` (a request without a `Follows:` line is refused; the check re-runs the checker instead of trusting `gates.json`); `harness/run_report.py`. `go_no_go`: 51 tests pass on main `99f7b172` (re-run for this list) | code + tests | |

## Follow-ups to TSAI's reviews

| Item | Owner | PR | State | Evidence |
|---|---|---|---|---|
| TSAI's small points on #891 and #893 (GitHub handles; attention-score tracking is a screen-only switch) | @deepjyotisaha | #1114 (merged `d1c02c7e`) | merged | tests in the PR |
| The held-out guard covers the file the run scores (follow-up to #1006) | @deepjyotisaha | #1116 (merged `d0d6a574`) | merged | the scored file is keyed and its sha256 required; tests |
| Head chunking with dropout and bf16; the chunk size from the memory budget (follow-up to #891) | @deepjyotisaha | #1117 (merged `35fcaeae`) | merged | `tests/test_head_chunk.py`: chunked loss and gradients match the unchunked ones |
| The mixture loader on several processes; a 2 to 1 resume (follow-up to #1006) | @deepjyotisaha | #1119 (merged `02907fdf`) | merged | tests |

## Tasks for every team

| Item | State | Evidence |
|---|---|---|
| Reply in the team channel within 2 hours | done | 05 Architecture, 28 Nov |
| Every number in a PR comes with a command or a file | checked per row above | |
| Name one person who owns the evidence list | done | this file |
| TSAI status: fix the stale comment in `dryrun2.yaml` | done | #871 (merged `37059c37`) |

## Checks run for this list

1. **#906's parameter counts against `harness/sizing.py`** (exact against the real model, #821), with the shapes in
   #906 and no shared expert:

   ```
   python3 -c "import sys; sys.path.insert(0, 'teams/05-architecture/harness'); import sizing as s
   for n, a in [('A1', (3072, 32, 24, 4, 768, 128, 8)), ('B3', (4096, 40, 32, 8, 768, 256, 6))]:
       c = s.count(s.spec(*a[:5], num_experts=a[5], num_shared=0, top_k=a[6]))
       print(n, c['total'], c['active'], round(c['active'] / c['total'], 3))"
   ```

   The published figures are exact to the parameter: A1 29,729,754,145 / 2,550,664,225 (8.6%), B3 98,382,319,649 /
   4,010,479,649 (4.1%). (The first version of #906 differed by 0.02B to 0.05B; #906 traced it to four omitted terms
   in its script and fixed them before #906 merged as `8e45f2ab`.) These are design examples, not the production scale. With one
   shared expert (the Gate 2 setting), the active ratio rises to A1 9.3% and B3 4.4%. **B3 is outside the brief's 2-3%
   active band** either way.

2. **The router result on dry run 2, two ways.** `run_report.py` (#892) and `check_gates.py` (#951) on #869's
   `metrics.jsonl` agree: 8 x the even share at step 50, over the 5 x line until step 300, zero-token experts late in
   the run; 2,299 real tokens/s at 41.8% row fill.

3. **Re-run on main `99f7b172` for this list:** `harness/week2/test_muon_zero_grad.py` 4 passed (#875 after #919);
   `lab5/go_no_go/` 51 passed (#951, #1128, #1132, #1118); #1048's shape through `sizing.py` gives the same two integers.

4. **#875 to #919, a finding-to-fix chain.** #875's tests caught a real bug (an idle expert's all-zero gradient was
   not skipped by Muon), #919 landed the guard (merged as `9fc2fb0d`), #875 merged as `ddc36a66` with the two `xfail(strict=True)`
   markers removed, and the test passes on main.

## Corrections since the first draft

- Design task 5: the first draft gave the earlier run (width 32, 4 layers, 2 seeds). The held-out run in #946 is width
  64, 8 layers, seeds 1234 to 1236, scored as held-out cross-entropy on a two-token sum, not bits per byte.
- #875: the first draft marked it merged when it was open (it read a commit that mentions #875 as its merge). It
  merged later, after #919, in the lead's order.
- #906's counts are now exact against `sizing.py`; the "within 0.02B" note is removed.
- `data.seq_len` does not wait on the corpus-v1 count; it stays empty until TSAI accepts a value (lead, 30 Nov). The
  model size is the line that waits on the count.
- The gate row said #893 "confirmed" the router values; they come from an early screen (lead, 1 Dec; fixed in #1132).
- Design task 7: merged as #1056 on 1 Dec, after the first final read.
- Design task 4: the A4b+A7 change is on hold until seed 1235 (#1093); the proposal stays A4b+A7x (lead, 1 Dec).
- Lead addition 11: the list said no PR; #1003 then merged as `52ae8151` on 5 Dec.
- Design task 3: the 30 Nov row said "not yet"; #897 and #1137 now carry measured screens (owner's row, 1 Dec).
- TSAI's evidence-hash checks (1 Dec): heads of open drafts #1089 and #946 name their PR; only merge commits on main and
  current heads of named open PRs are cited (the #906 file blob, #875's branch commit and #906's branch commits removed;
  #897 subsequently merged as `597f7f51`); owners are GitHub handles.

## Not delivered by the deadline

- Lead addition 11 (context plan): #1003 merged as `52ae8151` (5 Dec), an approach note with a toy mechanism check; it chooses no
  fraction, recalibration length, sequence length or learning rate.
- Design tasks 5b and 6 and lead addition 9 (scaling-law fit): plans only; Gate B and the loss gate depend on lead addition 9.
- TST in the paper's form (#1089): built, not run.
- Open PRs (7 Dec): #1015. Drafts: #953, #1089. Merged since the deadline: #946 (6 Dec), #1003 (5 Dec). Closed without merging: #1048 (4 Dec).
- `config_v1.yaml` stays empty: #1048 was closed on 4 Dec, and TSAI sets the production size; `data.seq_len` waits on TSAI accepting a value.
