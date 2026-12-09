# Native RL route on a 24 GB device: PT-002 closure run and PT-010 profile

What this is: the first run of the native RL handoff (V3-PT-002) and the smallest matched throughput profile (V3-PT-010) on one 24 GB device, with the **real** final dictionary (12940dda, 1,287,967 rows), encoder (f88045b1) and plain byte table, and a **randomly initialised small model** at the final padded head width (1,288,064 columns; 97 padded-only). Files: `native_gpu/` (scripts, raw results).

## Honest limits (read first)
- The model is a fixture: random weights (167.6M parameters: 2 layers, n_embd 128, 4 MoE experts, head 1,288,064 x 128), not a trained checkpoint. Its run folder carries a delivery label (`AGREED_BASELINE_RUN`, smoke false), as `test_rl_job_v1.py::_delivery` does, because origin `g5_delivery` is what the native route requires. Nothing here says anything about quality.
- The `tokenizer.json` is **derived** from the real byte table by the #1510 form-A rule (p1536's entries plus one byte-level piece per new distinct row; 85,488 duplicate rows listed in `duplicate_rows.tsv`), because the delivered one is not on the box. The dictionary, encoder and byte table are the real files.
- The reward in the training steps is a **stand-in coin** (`--stand-in-reward 0.5`): it hashes (seed, prompt ids, completion ids), so identical samples (also within one group) get identical rewards, and a resumed run sees the same rewards for the same samples. The docker verifier runner is real (guard known-answer and secret-read attack, no-skill programs) but no task code is scored for reward. The 16 tasks are made up. The verifier phase in the profile is therefore about 0.1 s and says nothing about the real verifier cost.
- A random model never emits a stop token, so every sample runs to `max_new` (truncated share 1.0; `--max-truncated 1.0` lets the job continue). Action lengths are the cap, not a natural length.
- The docker daemon on the box refuses `--memory-swap` equal to `--memory` once a host wrapper has raised `--memory`; `native_gpu/docker_wrapper.sh` (first on PATH) passes `-1` for it. Nothing else of the runner changed.
- Sampler parity (distribution, gradient, stop) between `policy` and `g5_batch` is **not established**: their sampled ids differ (0 of 10 steps identical) because they consume the random stream differently.
- One device, shared host; otherwise idle (about 2.4 GB display memory).

## PT-002: what ran and what it showed
Commands (from `native_gpu/`): `mkassets.py` (derived tokenizer.json and duplicate_rows.tsv from the real byte table), `build_run_folder.py --out run` (model construction at the padded width, checkpoint, manifest, summary), `checks1.py`, `run_rl.py` (drives `capstone/rl_job_v1.py main()` with `--native-config`), `resume_test.sh`, `compare_states.py`.

| check | result |
|---|---|
| adapter config written from the final assets, no manual repair | ke2.vocab_size 1,287,967, pos_dim 32, native.valid_vocab_size 1,287,967 (35.6 s: every row checked) |
| model construction at the padded width | head out_features 1,288,064, table rows 1,287,967, 167,593,600 parameters, 1.8 s on CPU |
| checkpoint probe | probe ids' mean NLL 14.0230 from the rehearsal-origin build; the `g5_delivery` build verifies against it (atol 1e-3): READY, 72 s, device peak 1.47 GiB. (A random model's NLL is about ln(1.29M) = 14.07, as expected.) |
| byte decode | 4 texts (Devanagari, Gujarati, code, markers) -> native ids -> exact bytes from the KE2 table -> identical text |
| valid-vocabulary restriction | a padded-only column with the largest logit loses after the native restriction (97 columns) |
| wrong valid sizes 1,287,966 / 1,287,968 / 1,288,064 | all refused before anything is written |
| prompt lengths | pool admission counted with the trainer's codec: budget 464 = 512 - 48, longest prompt 27 tokens |
| one bounded native RL group, update | `rl_job_v1.py` run to the end: guard, pins, pool, tricks, plan, logprob gate (max abs diff 0.0 over 192 tokens), screen, 2 updates with optimizer steps |

**Resume.** Uninterrupted run (A) versus a run killed with SIGKILL right after step 1's state was committed and then started again with the same command (B, "resumed_from state.step000001.pt"): the saved states at step 1 and at step 2 are **identical** (every tensor, optimizer state, python and torch random state, generators, cohort order; only `elapsed_s` differs), and the step records (sampled-ids hash, reward, loss, groups, tokens, optimizer_stepped) are equal at steps 1 and 2:

Raw output: `native_gpu/resume_compare.json`, recovered from the printed output of `compare_states.py` (the 2 GB state files were deleted afterwards, so it was not re-run; the file says so).

```
state.step000001: identical true  tensor-hash b4122ccd...   (A == B)
state.step000002: identical true  tensor-hash f9a19d58...   (A == B)
parts equal: identity step order cohort_ids evaluated trainable dt_steps opt py_random torch_rng gens
```
device decoding was repeatable run to run here (two uninterrupted policy runs: 10 of 10 steps with equal sampled-ids hash and equal loss), but that is not guaranteed on other hardware or kernels.

### Bugs this run found (each fixed with a failing test first; separate commits)
1. `rl_job_v1.py` could not take the plain byte table folder: no `--duplicate-rows`/`--pos-dim`, and the three adapter-config call sites did not pass them (the writer raised). One helper `write_adapter_config` now passes them.
2. `day_one_probe.check_pins` did `np.load` on the folder (`IsADirectoryError`), and then compared a missing content hash as a mismatch. A folder table is named by its listing hash; its content hash is left to the adapter load (which reads every row).
3. `make_adapter_config` put G5's harness at `sys.path[0]`; G5 has its own `train.py`, so the job's `import train` loaded it (`ModuleNotFoundError: kronecker_embeddings`). Appended instead.
4. The stand-in reward was one random stream that restarted from its seed in a resumed process, so the step after a resume got different rewards for identical samples. It is now a hash of seed, prompt and completion.

Not touched: `sft_job_v1.py` and `dryrun2_dt_compare.py` call `write_config` the old way (no duplicate rows), so they still cannot take a plain byte table folder.

## PT-010: smallest matched profile
Record fields per `native_profile.build_profile`: valid/head vocabulary 1,287,967 / 1,288,064; model above; compute dtype bf16 autocast over fp32 weights (fp32 master); context 512; prompt 22 to 27 tokens (mean 23); action cap 64; groups 4 prompts x k 4 per step; verifier stand-in; optimizer AdamW, objective_v1; 10 updates (the job's cap), `--time-sync` on (every phase second is device-synchronised). Raw records: `native_gpu/profile_*.json`.

| cell | decoder | step p50 | step p95 | first step | action tokens/s (steps) | trained targets/s (steps) | per paid second (action / targets) | peak torch / device used |
|---|---|---|---|---|---|---|---|---|
| P1 (first launch) | policy, micro_rows 1 | 9.51 s | 14.73 s | 14.73 s | 93.4 | 74.7 | 36.4 / 29.1 | 3.84 / 6.04 GiB |
| P2 (immediate repeat) | policy, micro_rows 1 | 9.97 s | 15.61 s | 15.61 s | 92.3 | 73.8 | 37.1 / 29.7 | 3.84 / 6.04 GiB |
| G1 | g5_batch, rows 32, micro_rows 4 | 2.54 s | 8.80 s | 8.80 s | 287.4 | 229.9 | 53.6 / 42.8 | 6.62 / 9.26 GiB |

"Action tokens" are the sampled non-padding completion tokens (all at the 64 cap); "trained targets" are the tokens in the groups that were updated (mixed groups only); "paid second" divides by the whole RL step total of the phases below, including the start and the state writes. p95 over 10 steps is the nearest rank, which is the slowest step, and the slowest step is always the first (kernel and allocator warm-up: 14.7 s against a median of 9.5 s).

Phase seconds (sum over the run): policy P1 warmup 139.0 (guard, pins, pool, tricks 63 s, then model load, logprob gate, screen, evaluation), sample 85.9, verify 0.1, rescore 7.9, update 15.7, restart 32.8 (state writes: 2 per run, 2.0 GB each, 14 to 20 s each); G1: warmup 126.7, sample 23.2, rescore 1.9, update 10.5, restart 28.9.

**Cold and warm start.** The first launch (P1) and an immediate repeat (P2) differ little: fixed start 63.4 s versus 69.0 s before the model, 218 s versus 207 s for the whole RL step. The OS page cache cannot be dropped without root, so "cold" here is only a first launch, not a cold disk. The first step costs about 5 s more than the later ones in every run.

**What it implies.** On this model and device the sampler is the cost: 86 of 110 step seconds under `policy` against 23 of 36 under `g5_batch` (3.7x faster sampling, 3.7x faster median step), with 2.8 GiB more peak memory. The head is not the limit at this size (peak 6.6 GiB of 24); the 4.9 GiB logits arithmetic for 1024 positions of the 1,288,064-column head is why `micro_rows` and `head_checkpoint` exist for a larger model. No extrapolation to the real model is made: its width, depth, natural action lengths, real verifier and stop behaviour are all different. The matrix of `native_profile.matrix()` has 12 cells; two were measured here.

## Reproduce
On a box with the final assets: `mkassets.py`, `build_run_folder.py --out run`, `mkfixture.py`, then `checks1.py`, `resume_test.sh`, and the profile cells by `run_rl.py OUT --max-truncated 1.0 --tricks-limit 2 --min-mixed 2 --updates 10 --prompts-per-step 4 --max-new 64 --state-every 5 --time-sync [--sampler g5_batch --sampler-max-rows 32 --micro-rows 4]` followed by `profile_report.py OUT LABEL DECODER`. Paths in the scripts are relative to the home folder (`gpu_native/`: a repo-shaped copy, `gpu_work/`: assets and outputs). Temporary files and checkpoints were deleted afterwards.

## V4-PT-008: the whole paid clock, and one matched comparison with the real assets
The collector (`native_gpu/profile_report.py`, now on `native_profile.counts_from_steps`, `phases_from_run`, `build_profile(outer_wall_s=...)`) changed in three ways. The job times the adapter-config build as its own step (`adapter_config.json`; it verifies every table row and the dictionary), `rl_job_v1.run` writes one monotonic `outer_wall_seconds` into `summary.json`, and the profile's phases (warmup, config, sample, verify, rescore, update, restart, overhead) must add up to it within 5 percent; a phase that is missing or counted twice is an error. A run with no optimizer update, no trained target token or no measured memory raises instead of becoming a profile (the old collector turned them into 1, 1 and 0.01). A device without an allocator record uses the process's measured peak resident set and the profile says which kind it is.

Matched comparison, final-width model (head 1,288,064 columns, valid 1,287,967), real dictionary, encoder and byte table, CPU only on a shared host (no accelerator), 3 updates, 4 prompts x k 4, action cap 32, stand-in reward, one control changed (the sampler), same seeds and fixture tasks. Raw records: `native_gpu/profile_cpu_P.json` and `profile_cpu_G.json`.

| cell | outer wall | of which config build | state writes | step p50 | useful action tokens | trained targets | trained targets per paid second | peak (process) |
|---|---|---|---|---|---|---|---|---|
| incumbent: `policy`, micro_rows 1 | 743.3 s | 27.3 s | 21.9 s | 145.5 s | 1536 | 1280 | 1.7 | 5.73 GiB |
| challenger: `g5_batch`, rows 32, micro_rows 1 | 518.5 s | 28.5 s | 23.5 s | 88.8 s | 1152 | 1024 | 2.0 | 5.69 GiB |

Phases (seconds) for the incumbent: warmup 245.3, config 27.3, sample 283.8, verify 0.0, rescore 44.4, update 120.5, restart 21.9, overhead 0.0. For the challenger: warmup 206.8, config 28.5, sample 126.6, verify 0.0, rescore 31.5, update 101.6, restart 23.5, overhead 0.0. Warmup is everything before the first step (guard, pins, pool, no-skill programs, model load, logprob gate, screen, evaluation); the residual against the outer clock is within rounding.

What it says: the configuration build is 4 to 5 percent of the outer clock here and was invisible before; the complete outer clock for the challenger is 1.43 times shorter, not the 3.7 times of its sampling phase alone, and it trains 1.2 times as many targets per paid second. The two cells did not train the same number of targets (the sampled ids differ, so some groups were not mixed): sampling, gradient and stop parity between the two decoders is still not established, so this is a measurement of the matched fixture, not a reason to promote the challenger. No global-fastest claim; the stand-in reward and random weights make quality and verifier cost unknowable here.
