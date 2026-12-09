# D6 check runs: pre-launch checks and launch record (1 Dec 2026, IST)

The plan (`teams/01-data-a/mix/d6_check_plan_v1.md`) was committed in `446112a3` and pushed on 30 Nov 2026 at 13:18 IST, before any launch. It asks for this record.

## Pre-launch checks (05:50 to 06:21 IST)

- Launch copy: `~/Workspace/wt-g1-d6-frozen` at `18007c38`, the code of the 16 runs. All 13 files in `code_files_sha256` (ours, Team 5's optimiser, Team 6's loader) equal the values in `runs/B0/s1234/run_manifest.json`.
- Mix files (sha256): `W1.yaml` `75758bec…`, `Sswap.yaml` `e4a2b236…`, `B0.yaml` `e87f7a28…`, the same as in this PR.
- Local torch 2.15.0, as recorded by the 16 runs (2.15.0+cu132 in the image).
- Volume `g1-d6-proxy`: no `runs/W1` and no `runs/Sswap` folder; `runs/B0` held only `s1234` and `s1235`. So none of the six runs could be reused.
- A dry run of the W1 call passed the cost guard: 3 jobs × 100,000,000 tokens at the probe's 146,320 tokens/s.

## Launches

Exactly the plan's three calls, from the launch copy's `teams/01-data-a/mix/proxy`, each with `--tokens 100000000 --timeout-min 23` and the cost guard's two limits (the launch copy had the hourly rate built in):

```
modal run --detach modal_app.py::main --arms W1 --seeds 1234,1235,1236 ...
modal run --detach modal_app.py::main --arms B0 --seeds 1236 ...
modal run --detach modal_app.py::main --arms Sswap --seeds 1234,1235 ...
```

1. **First launch, 06:21 IST: lost.** The local machine running the launcher went to sleep at 06:22 (system log: "Entering Sleep state due to 'Maintenance Sleep'"). The local client stopped, and Modal cancelled all six calls at 06:25 ("Function call was cancelled by user or a failure"), at steps 1,500 to 1,900 of 6,103. Nothing was written to the Volume (a run writes its manifest last, only when it finishes).
2. **Relaunch, 06:43 to 06:47 IST**, as the plan allows ("a run that fails is rerun once at the same seed and settings"), the same three calls run under `caffeinate` so the local machine stays awake. The W1 and B0 calls started at once. The Sswap call was refused by Modal's app-creation rate limit before it started anything, and was started again a minute later.
3. All six runs finished: W1 3 of 3, B0 1 of 1, Sswap 2 of 2, none failed. The fetched manifests' final losses and H1 bpb match the last lines of the relaunch logs.

## After the runs

- The eval files and manifests were copied with `results/d6_v1/scripts/fetch_check_runs.sh`. The run checks in `d6_v1_check.py` pass (184 of 184): the same 13 code hashes, shard set `e4dc2639…`, tokenizer, torch, 6,103 steps, 99,991,552 tokens, mix files, and the H1 totals (549,042 tokens, 3,775,551 bytes) in every run.
- The 16 old manifests record git `d3fb672b` and the 6 new ones `18007c38`; their code hashes are identical (the 16 runs' code was uncommitted when they ran, and `18007c38` is that code committed unchanged).
