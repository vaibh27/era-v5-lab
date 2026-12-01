# Gates run on every run report, and block the next stage (Team 5, follow-up to #893)

**Status, 1 Dec: built and tested; TSAI's two review points fixed; ready for review.** TSAI's review of #893 (approved, 30 Nov):

> run the gate checker automatically on every run report, and make a failed gate block the next stage's job request.

## Today

`lab5/go_no_go/check_gates.py` (#951, @asraj) reads a run record and prints PASS, FAIL or PENDING for each gate in `gates_v1.yaml`, with exit codes 0, 1 and 2. It runs only when someone calls it. `harness/run_report.py` writes the run report separately.

## The change

1. **Every run report runs the gates.**
   - `run_report.py` calls the checker on the run's folder and writes its result next to the report: `gates.json`, with each gate's status and its inputs' sha256.
   - The report shows a gates section.
   - Any inputs the report already knows (restart test, eval, fit, Team 9 holds) are passed through.
2. **A failed gate blocks the next stage.**
   - A job request for the next stage names the run it follows (a "Follows:" line in the job template).
   - A check (`lab5/go_no_go/check_request.py`, also usable in CI) reads that run's `gates.json` and refuses the request when any gate is FAIL. PENDING blocks too, as the sheet already says ("PENDING is a no-go").
   - An explicit override needs the lead's and TSAI's names in the request.
3. **Tests:**
   - a report gets its `gates.json`;
   - a FAIL or PENDING blocks the request;
   - all PASS lets it through;
   - an override needs both names.

## What is built (30 Nov)

| Part | Where |
|---|---|
| The record | `lab5/go_no_go/gate_record.py`: `write_gates(run, ...)` runs the checker unchanged and writes `<run>/gates.json` (each gate's status and detail, the verdict, the worst status, and the sha256 of `metrics.jsonl`, `gates_v1.yaml`, the checker and every input) |
| Every report | `harness/run_report.py` runs it by default and adds a "Gates" section; `--restart`, `--eval`, `--eval-model`, `--fit`, `--team9`, `--token-budget`, `--wall-hours` pass through; `--no-gates` skips it |
| The request check | `lab5/go_no_go/check_request.py <request.md> [--root <repo>]`. Exit 0 go, 1 refused. Refused when: the request has **no `Follows:` line**; the run has no `gates.json`; **the checker, run again now** with the inputs `gates.json` names, does not give the record's result; or any gate of that fresh run is FAIL or PENDING without `Gate override: lead <who>; TSAI <where>`. The verdict always comes from the fresh run, never from the file |
| Tests | `lab5/go_no_go/test_gate_record.py`, 9: the record equals the checker's results and binds its inputs; run_report writes it by default and not with `--no-gates`; no `Follows:` line refused (with or without an override); no record refused; a hand-written or edited record refused (forged PASS results with the right metrics hash, a changed verdict, a changed checker or sheet hash), and an override does not rescue it; FAIL or PENDING blocks and all PASS goes; a changed metrics file makes the record stale; the override needs both the lead and TSAI; the command line. The checker's own tests and run_report's still pass |

**TSAI's review of this PR (30 Nov, 20:20), both fixed (1 Dec):**

| Point | Fix |
|---|---|
| A request with no `Follows:` line exited 2, so it could skip the gate | It is now refused (exit 1). Exit code 2 is gone |
| The check trusted `gates.json` and re-checked only the metrics hash, so a hand-written record with the right hash passed | The check runs the checker again on the run, with the inputs and budgets the record names, and decides from that result. The record must match it in every gate, the verdict, and the hashes of the metrics, sheet, checker and inputs; otherwise the request is refused |
| On dry run 2's record | `gates.json`: NO-GO, router evenness FAIL (8x the even share at step 50), five gates PENDING; a request following it is refused |

## With others

- The checker and sheet are @asraj's (#951). This wraps them; it doesn't change them.
- The job template and queue rules are Team 7's. The "Follows:" line is proposed to them.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan | Mon 30 Nov |
| 2 | Gates in every run report; `gates.json` | Mon 30 Nov, done |
| 3 | The request check, tests; PR ready | Mon 30 Nov, done. The "Follows:" template line is proposed to Team 7 |
