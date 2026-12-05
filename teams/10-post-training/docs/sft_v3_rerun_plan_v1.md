# SFT decontamination rerun with fingerprints v3: scope decision (v1, 30 Nov 2026)

Team 10 (Post-training) lead decision on Team 9's question in `#1017` (`teams/09-evaluation/results/g10_sft_v3_delta.md` §3, "the 34-set rerun scope"). Public text names teams only.

## Decision

**One pass, 19 sets, with the v3 set exactly as it merges in `#909`.** At this decision #909 is approved by TSAI, not yet merged, and its README gives `set_sha256` `db85c9a0…` (35 benchmarks). The scope widens Team 9's 29 Nov list in two places:

1. **The 3 low-priority sets join the same pass** instead of a second one. They add about 0.77M rows to 13.3M, and the runner and command are the same.
2. **The 5 Indic sets are added.** Team 9's "no rerun" list was written before v3 gained Indic benchmarks: INCLUDE `ta/ml/te` (`e788e51f`) and IndicSentiment and IndicXParaphrase (`b2033519`). Team 10's Indic SFT sets were never checked against them.

| Group | Sets | Why (from `g10_sft_v3_delta.md` §3 unless noted) |
|---|---|---|
| Math (must) | `sft-math-nemotron-math-v2`, `sft-rl-math-openmathreasoning`, `sft-math-nemotron-proofs`, `sft-math-nemotron-sft-math-v4`, `sft-stem-code-openthoughts3`, `sft-math-openr1-math-raw`, `sft-math-openr1-math` | v2 has no MATH; v2 flagged these only through other benchmarks |
| Code, SWE (should) | `sft-code-swe-zero-openhands`, `sft-code-nemotron-cascade-swe`, `sft-code-nemotron-terminal`, `sft-code-swe-rebench-openhands` | v3 adds HumanEval, MBPP and their `+` variants |
| Code (low priority, same pass) | `sft-code-nemotron-opencode`, `sft-code-nemotron-cuda`, `sft-code-commitpackft` | low v2 exposure (0.09 to 0.14%); cheap to include |
| Indic (added here) | `sft-indic-aya-dataset`, `sft-indic-aya-collection`, `sft-indic-indic-align-dolly-t`, `sft-indic-indic-align-oasst-t`, `sft-safety-indicguard` | v3 adds INCLUDE (ta, ml, te), IndicSentiment and IndicXParaphrase. `indic-align-dolly-t` is also Team 9's clean-sheet control (0 flags on v2) |

The other sets in `sft/decontam_report.md` stay on v2. The v3 section of the report lists them as "not rerun on v3" with the benchmarks v2 cannot see (`blind_list_patch.md` in `#1017`).

## `sft-code-opencodereasoning-2`: its 69,690 held rows

These are OCR-2 rows built from `open-r1/codeforces` **train** problems that the pack job could not join to their source (`joined.malformed_or_unresolved` in `sft/mix_inventory.py`), because the producer's revision was not established. Team 9 gives it as `fbe3f6e903ee854eec2e69e9d96d0306cde59baf`.

Releasing the rows needs two steps:
1. Join them at that revision. The OCR-2 job stages only the Codeforces `test` split today, so `sft/run_ocr2.py` needs a join from the staged `train` split.
2. Run the protected-family check against the `test` split. Team 9's access list allows that read only for **Team 10's OCR-2 pack job, run by TSAI** (`jobs/2026-11-17-ocr2-pack-v1-p1536.md`, `#565`).

So the rows are released through an amended run of that TSAI job: Team 10 adds the join and the staging of the `train` split, then files the amendment. They are not part of Team 10's local pass. The same run rebuilds the set's coverage columns (`0* / 40* / 9113*`) in a clean pass. Until then the 69,690 rows stay out of the SFT mix.

## How it runs

- **Who:** Team 10 runs the 19-set pass on its own machine, on the same inputs as the v2 run in `sft/decontam_report.md` (same rows and `doc_id`s), so the v2 and v3 removals can be compared row for row. Only ids and counts are committed.
- **When (updated 3 Dec): ruled, and the pass may run now.** TSAI's ruling on TSAI-6 (#1148, 3 Dec 13:15 IST), in TSAI's words:
  > for the 19-set v3.2 SFT rerun (set_sha256 6d579bdf...): use the COVERAGE GATE, not --min-hits 1.
  > 1. Gate: a document is flagged when max_coverage is 0.10 or higher. The threshold is fixed now, before the run, and may not be changed after seeing the counts. Any canary hit always flags, whatever the coverage.
  > 2. Reason: every measured v3 false positive sits at 0.4 to 7.8 percent coverage (shared LaTeX, C for-loops, a Miller-Rabin loop), and removing [asy] changed no flag. On the v2 SFT report min-hits 1 flags 201,492 documents and the gate flags 9,044 (4.5 percent), math sets alone 144,954 against 3,536.
  > 3. Guard: the run also logs the id and max_coverage of every document that min-hits 1 would flag and the gate does not. Team 10 reads 100 of them at random and reports how many are real copies. If more than 3 of 100 are real copies, tell TSAI and I lower the threshold before the data is used.
  > 4. Not verified (to be stated in the Team 10 evidence): the '11 oasst2' and '0 flags' for the 108,638 RL math rows; no true copy under 10 percent coverage has been measured.
  > Team 10: you may run now. Put this ruling in docs/sft_v3_rerun_plan_v1.md.

  The pass runs **once** on v3.2 (`6d579bdf…`, a superset of v3.1, so it covers the math and the Indic sets). Until its records exist, the SFT sets stay on v2. The pass does not wait for Team 1's F2 pin. OCR-2's #565 amendment is code only and runs on v3 (`jobs/2026-12-01-ocr2-pack-v1-p1536-cf-v3.md`).
- **Code (done):** `sft/decontam_run.py` pins v2, v3, v3.1 and v3.2 by name (`--fingerprint-version`). `--gate coverage` applies the ruling: `COVERAGE_GATE = 0.10` is a constant, not an option; a flagged document without a coverage value is removed (fail closed); canary hits are always removed. The run writes `<set>.below_gate.jsonl` (ids, coverage and benchmark names only) for the guard. `--fingerprint-version v32` is refused without `--gate coverage`, and `--reuse-clean` is refused with it. `sft/decontam_report.py` refuses records that mix gates. `sft/below_gate_sample.py` draws the 100 documents to read (seed `20261203`, fixed before the run).
- **Command, per set** (inputs kept outside Git):
  ```bash
  python sft/decontam_run.py --set <set-id> --input <files...> --out-dir <outside-git>/v32 --fingerprint-version v32 --gate coverage
  python sft/decontam_report.py --records <outside-git>/v32 --out <report.md> --fingerprint-version v32 --full-sets <the 19 sets>
  python sft/below_gate_sample.py --records <outside-git>/v32 --out <outside-git>/below_gate_sample.jsonl \
      --text <set-id>=<input.jsonl> ... --reading <outside-git>/below_gate_reading.jsonl
  ```
  `--tools` stays at Team 9's `teams/09-evaluation/decontam` on `main`. Without the v3.2 pin and the coverage gate, the run is refused, which is the guard working.
- **Guard (TSAI's point 3):** a person reads the 100 drawn documents in the reading file (document text around each match; no benchmark item text is read on the Team 10 side) and marks each a real copy or not. The count, the sample file's sha256 and the 100 ids with verdicts are posted on #1148. If more than 3 are real copies, the clean files are not used until TSAI lowers the threshold and the pass runs again.
- **Output:** a v3 section in `sft/decontam_report.md` with the set sha, the rows removed per set and per benchmark, and the not-rerun list. Removed rows leave the SFT mix, and `sft/sft_mix_proposal.md` shares are recomputed from what is left.
- **Check:** every rerun set's second pass over its clean file finds only its logged below-gate documents, all under 0.10 coverage, and no canary. As Team 9 expects, `sft-indic-indic-align-dolly-t` is reported either way, with whatever it finds.

## Not verified (TSAI's point 4)

- Team 1's "11 oasst2" and "0 flags for the 108,638 RL math rows" are Team 1's measurements (#914, #1204), not rerun by Team 10.
- No true copy under 10 percent coverage has been measured; the guard reading is the first check of that.

## What this does not decide

- Whether a removed row can come back: no, benchmark data never trains.
- Team 1's F2 pin move: that is Team 1's decision, after `v3_harm_test.md`.
- The SFT mix shares: TSAI decides them from the recomputed counts.
