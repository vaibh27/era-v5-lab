# SIGKILL restart proof for the KAS v2 head (Lab 5, T2)

Lab 5 task T2 of `teams/04-ke2/lab5_evidence.md`: "Support the restart test with Team 7". Team 7's restart test
(`teams/07-infrastructure/jobs/restart_test/restart_test.py`) proves that a trainer killed with SIGKILL and
restarted from the last COMPLETE checkpoint continues bit-equal, but it trained Team 5's week-1 tiny MoE, which has
no KAS head. This folder runs the same test on the KAS v2 head and adds the check Team 7's test does not make: the
head's state (parameters and optimizer state) restored bit-equal.

**Result: PASS, twice (first 1 Dec 2026, rerun 2 Dec 2026 with the KAS config in the checkpoint fingerprint; CPU).**
Both runs: 60 of 60 steps bit-equal in loss bits and batch id after a SIGKILL past step 35 and a restart from the
step-30 checkpoint; the final checkpoints of run A and run B hold 122 of 122 tensors bit-equal (14 of 14 KAS head
tensors), equal optimizer scalars and the same MANIFEST state_digest. "14 of 14" counts whole tensors: Team 7's
seeded stream uses token ids below 64, so most of the 131,072 KAS head rows get little or no gradient in 60 steps,
and the proof shows the whole tensors restored bit-equal, mostly untrained rows included, not every token row
trained and restored (see "What it does not cover"). Reports: `results/restart_kas_v2_cpu_run1.txt`,
`results/restart_kas_v2_cpu_run2.txt`, `results/restart_kas_v2_cpu_repeats.txt` (and a `.json` next to each).

## Design: Team 7's test with a model factory (design (a) of the T2 plan)

Two designs were on the table: (a) extend Team 7's `restart_test.py` so it can train Team 5's week-2 model with the
KAS head, or (b) a new script that runs Team 5's `train_week2.py` twice under Team 7's supervisor. (a) was chosen
because it needs the least new code and reuses the machinery that is already trusted:

- Team 7's test already has the seeded stream with a batch data ID per step, the step-based checkpoint (`--save-every`),
  the killer that waits for a COMPLETE checkpoint, the supervisor, the per-step comparison, the report and a result
  file. All of it runs unchanged on the KAS model.
- `train_week2.py` saves on a wall-clock interval (`--checkpoint-interval-s`), not on a step count, and logs no batch
  data ID, so (b) would have needed a patched clock and a reconstructed data ID, or changes to Team 5's trainer.
- The KAS model, its optimizer and its loss are still Team 5's own code (imported, never copied): `LanguageModel` from
  `configs/arms/kas_v2_smoke.yaml`, `build_optimizer` (Muon on every 2D matrix, AdamW on the 1D rest, chosen by shape),
  `train_week2.scored_ntp_loss`, and the `kas_v2.checkpoint_probe` that `train_week2.py` gives the Checkpointer.

Team 7's `restart_test.py` gained one generic option, `--model-factory module:function`, mirroring their
`--loader-factory`, plus `--keep-shards` (local runs only, keeps the checkpoint shards so the final checkpoints can
be loaded after the test). The default behaviour is unchanged: without the options the same calls run in the same
order (`make_model()` returns the tiny MoE, its optimizer and probe), and the default test still passes
(`PASS restart_test cpu muon: SIGKILL after step 25, restarted from COMPLETE checkpoint step 20, steps 1-40`, run
on 1 Dec 2026 after the change). Both options are for local runs: `restart_test.py` refuses them with `--run-id`,
because a job's 45 MB prune (queue rule R4) is per output folder, not per model, and one kas_v2 smoke checkpoint
is about 70 MB (Team 7's review, item 3, below).

Files here:

| File | What |
|---|---|
| `kas_v2_model.py` | the factory: `factory(cfg, device, optim, muon_lr)` builds the kas_v2 smoke model (vocab 131,072, n_embd 32, 2 layers, no MTP head) with the byte table and tokenizer Team 5 keeps under `jobs/evidence/2026-11-15-rotation-attn4-seed1239/inputs/`, Team 5's optimizer, loss and probe; `frozen_keys` as `train_week2.py` passes them; `code_paths` (the Checkpointer's `code_sha256`) holds this module, the KAS config and every YAML `load_runtime` merges for it (`kas_v2_smoke.yaml`, `t1.yaml`, `runtime.yaml`; `config_chain()`), `train_week2.py` and the `week2` modules |
| `restart_kas_v2.py` | the driver: runs Team 7's test with the factory, restores the FINAL checkpoint of run A and of run B through Team 7's `Checkpointer.restore` (strict keys, state digest, probe loss), compares every tensor (`torch.equal` and sha256 per tensor) and the optimizer scalars, writes the report; with several `--labels` it repeats the whole proof and checks the runs against each other |
| `results/` | the reports (below) |
| `../../tests/test_kas_v2_restart.py` | unit tests of the compare and report logic on small fakes; the full proof with `KE2_KAS_RESTART_FULL=1` |

## Commands

From the repository root (CPU only; `CUDA_VISIBLE_DEVICES=""` hides any GPU; the uv form of the lab is
`uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt python ...`):

```bash
CUDA_VISIBLE_DEVICES="" python teams/04-ke2/handoff/kas_v2_restart/restart_kas_v2.py --labels run1 run2
```

This is what it runs, twice (output under `teams/04-ke2/handoff/kas_v2_restart/out/<label>/`, git-ignored):

```bash
PYTHONPATH=teams/04-ke2/handoff/kas_v2_restart CUDA_VISIBLE_DEVICES="" \
  python teams/07-infrastructure/jobs/restart_test/restart_test.py --model-factory kas_v2_model:factory \
  --optim muon --steps 60 --save-every 10 --kill-at 35 --keep-shards --out <out>/run1
```

then the state check on `<out>/run1/ckpt/a` and `<out>/run1/ckpt/b` (`--state-only` redoes just that part). The
short form of the same proof, 20 steps: `KE2_KAS_RESTART_FULL=1 pytest teams/04-ke2/tests/test_kas_v2_restart.py`.
The quick tests of the compare logic run with the rest of `teams/04-ke2/tests` and need no `kronecker_embeddings`.
One kas_v2 smoke checkpoint is about 70 MB; after the state check the driver keeps the shards of the final step only
(the receipts of the other steps stay), `--keep-all` keeps everything.

Settings: fp32, `torch.use_deterministic_algorithms(True)`, one CPU thread, `OMP_NUM_THREADS=1`, seed 1234 (Team 7's
stream config), Team 7's seeded stream of batch 8 x 16 tokens (ids below 64, inside the 131,072 vocabulary), gradient
clip 1.0, Muon 0.006 and AdamW 0.001 from `kas_v2_smoke.yaml`.

## What it proves

| Check | run1 | run2 |
|---|---|---|
| Team 7 per-step check (loss_ntp bits, loss_mtp bits, batch id, steps 1-60) | PASS, 60 of 60 | PASS, 60 of 60 |
| Killed after step / restarted from step / steps done twice | 35 / 30 / 5 | 35 / 30 / 5 |
| Supervisor log | one restart after exit -9, then exit 0 | one restart after exit -9, then exit 0 |
| Final checkpoint (step 60) tensors bit-equal, run A against run B | 122 of 122 | 122 of 122 |
| KAS head tensors bit-equal (5 parameters, 9 optimizer tensors) | 14 of 14 | 14 of 14 |
| Optimizer scalars equal (lr, base_lr, betas, momentum, weight decay, groups) | yes | yes |
| MANIFEST state_digest of the two final checkpoints | equal | equal |
| run1 against run2: run A loss bits and batch ids step by step, KAS sha256, state_digest | equal | |

The KAS head rows of the table in the reports (sha256 of dtype, shape and bits; run A and run B equal in every row):
`model.head.W_out` (32, 2048), `model.head.beta` (33,), `model.head.tok_c` (64, 32), `model.head.tok_u`
(131072, 64), `model.head.unigram` (131072,), `optim.state.head.W_out.buf`, `optim.state.head.tok_c.buf`,
`optim.state.head.tok_u.buf` (Muon momentum), `optim.state.head.beta.exp_avg`, `.exp_avg_sq`, `.step`,
`optim.state.head.unigram.exp_avg`, `.exp_avg_sq`, `.step` (AdamW).

What "14 of 14 equal" covers: the whole tensors. Team 7's seeded stream uses token ids below 64, so most of the
131,072 rows of `head.tok_u` and `head.unigram` receive little or no gradient in 60 steps and stay at or near their
initial value. The proof shows that the full tensors, mostly untrained rows included, are restored bit-equal after
the restart. It does not show every token row trained and restored. A run on Team 6's mixture loader or on real
tokenized text would close that (Team 7's review, item 2).

- Team 7's check: `loss_ntp` bits and the batch data ID (stream position and sha256 of the batch) of run B equal run
  A's for every step 1-60; for the steps run B did twice (the checkpoint step + 1 to the kill), the value after the
  restart counts. `loss_mtp` is 0.0 in both arms (the smoke config has no MTP head). The supervisor log shows exactly
  one restart after exit -9 (SIGKILL) and the restarted trainer starts at the step after the checkpoint
  `latest.json` named.
- The state check: the final checkpoints (step 60) of run A and run B, restored through Team 7's `Checkpointer`
  (strict key, shape and dtype check; state digest; probe loss bits; next batch), hold bit-equal tensors: every KAS
  head parameter (`head.W_out`, `head.tok_u`, `head.tok_c` on Muon; `head.beta`, `head.unigram` on AdamW), every
  optimizer state tensor of the head (Muon `buf`; AdamW `exp_avg`, `exp_avg_sq`, `step`), the rest of the model
  (KAS input embedding, blocks, norm) and its optimizer state, and the optimizer scalars (learning rates, base_lr,
  betas, momentum, weight decay, group membership). The MANIFEST `state_digest` of the two final checkpoints is equal.
  Run B's final state was reached through a SIGKILL, a restore of the step-30 checkpoint (parameters, Muon buffers,
  AdamW moments and step counts, RNG state for the head's row dropout, stream position) and 30 more steps.
- Repeatable: the two runs give the same loss bits and batch ids step by step, the same final state_digest and the
  same sha256 per KAS tensor.

## What it does not cover

- A kill during a save: the kill lands only after a COMPLETE checkpoint exists (Team 7's rule). Team 7's checkpoint
  drills cover that case (`kill_during_save`, `kill_during_restore` in `support/docs/sim_results.md`, and T3/T4/T19 in
  `support/tests/test_ckpt.py`).
- GPU and bf16: CPU fp32 only. Bit equality is between run A and run B on the same machine; the numbers are not expected
  to match other OSes or torch builds.
- Scale: the kas_v2 smoke shape (n_embd 32, 2 layers, 8.7 M parameters, 8.4 M of them in `head.tok_u` and
  `head.unigram`), 60 steps, one process. No DDP or FSDP, no resharding.
- Team 5's training loop itself: the steps run in Team 7's loop (forward, backward, clip, Muon and AdamW step,
  Checkpointer save and restore) with Team 5's model, loss, optimizer and probe. Team 5's `train_week2.py` extras are
  not exercised here: the learning-rate schedule (`constant` in this config anyway), the router bias update
  (`bias_gamma` 0 in the runtime config), the TST and z-loss switches, `CheckpointProgress` history (rows, traces)
  and the step-0 `--checkpoint-at-start` path. A committed resume of the real KAS head through `train_week2.py` is
  Team 5's `tests/test_week2_kas_v2.py::test_team7_step_zero_and_committed_resume_with_real_kas_head`.
- Data: Team 7's synthetic seeded stream (token t+1 = token t + 1, ids below 64), not Team 6's mixture loader or
  Team 5's `BatchStream`. Because the ids stay below 64, most of the 131,072 KAS head rows receive little or no
  gradient in 60 steps: "14 of 14 equal" means the whole tensors are bit-equal after the restart, mostly untrained
  rows included, not that every token row was trained and restored. A run on Team 6's loader or on real tokenized
  text would close that gap. The unigram prior is initialised from `03-tokenizer/counts/p1536_counts.json` (the
  default of `kas_v2.initialize_prior`) while the byte table is the v0 tokenizer's: same vocabulary size, so the head
  is the real shape, but the prior does not belong to this tokenizer. Neither matters for a restart proof.
- Jobs: `--model-factory` and `--keep-shards` are local-only and refused with `--run-id` (above). The TSAI queue has
  not run this proof; the per-model checkpoint size limit is open.

## Differences from Team 7's reference check (`results/restart_cpu_muon.txt`)

| | Team 7's reference | This proof |
|---|---|---|
| Model | week-1 tiny MoE (`harness/train.py`), dense untied head, MTP head | week-2 `LanguageModel`, `head_mode kas_v2`, no MTP head |
| Config | `config_v0.yaml` + `small/tiny_moe.yaml` | model and optimizer from `arms/kas_v2_smoke.yaml`; stream, seed and clip from Team 7's config. The MANIFEST `config_sha256` is still the tiny MoE's YAML; the KAS config, `t1.yaml` and `runtime.yaml` are in `code_sha256` |
| Loss | `restore_test.losses` (NTP + MTP cross entropy) | `train_week2.scored_ntp_loss` over every position; `loss_mtp` 0.0 |
| Probe | NTP loss on a fixed probe batch | `kas_v2.checkpoint_probe` (seeded, does not consume training RNG), as `train_week2.py` |
| Optimizer | `restore_test.make_optim`: Team 5's `Muon` on 2D, `torch.optim.AdamW` on 1D | Team 5's `build_optimizer(model, cfg["optim"])`: the same rule by shape, with `base_lr` in every group |
| Frozen keys | none | `embedding.rows`, `embedding.lengths`, `codec.G`, `codec.Phi` (as `train_week2.py`) |
| Steps / save / kill | 200 / every 25 / drawn with `--kill-seed 20261128` (142) | 60 / every 10 / after step 35 (fixed) |
| Checked | loss bits and batch id per step, supervisor log, restart step | the same, plus every tensor and scalar of the final checkpoints (`torch.equal`, sha256 per tensor, MANIFEST digest), twice |
| Checkpoint size | about 1 MB per step | about 70 MB per step (`--keep-shards`; the driver prunes all but the final step afterwards) |
| Wall time | run A 3.7 s, run B 5.0 s | see the reports (about a minute per run on a laptop CPU) |

## Follow-ups (Team 7's post-merge review of #1197, `sureshmantha`, 2 Dec 2026)

Team 7's reviewer accepted the factory design ("it follows --loader-factory, the default path is unchanged, and
--keep-shards is refused for jobs") and asked for three follow-ups, none blocking:

| # | Review item | Done |
|---|---|---|
| 1 | The Checkpointer hashes the tiny MoE's YAML (`config_sha256`), so a change to the KAS config between kill and restart would not be caught; put `kas_v2_smoke.yaml` in the factory's `code_paths`. | `kas_v2_model.config_chain()`: `kas_v2_smoke.yaml`, `t1.yaml` and `runtime.yaml` (every YAML `load_runtime` merges; it stops before the G6 `base.yaml`) are in `code_paths`, so they are in the MANIFEST `code_sha256`. The reports list the inputs and the `code_sha256` of both final checkpoints. Test: `test_factory_code_paths_hold_the_config_and_its_inherit_chain`. Proof rerun 2 Dec 2026: PASS twice. |
| 2 | The stream uses ids below 64, so most of the 131,072 KAS rows get little or no gradient; say what "14 of 14 equal" covers. | Said above (results paragraph, "What it proves", "What it does not cover"). Open: a run on Team 6's loader or real tokens. |
| 3 | With `--run-id`, a model checkpoint over 45 MB is pruned down to nothing; refuse `--model-factory` with `--run-id` until the size limit is per model. | `restart_test.py` refuses `--model-factory` with `--run-id` (exit 2, next to the `--keep-shards` check); Team 7's README says so. Test: `test_restart_test_refuses_model_factory_with_run_id`. Open: a per-model size limit, Team 7's call. |

Handles: Team 7 (`jobs/restart_test`, the supervisor and the Checkpointer; review `sureshmantha`), Team 5 (`train_week2.py`, the KAS v2 head), Team 4 `swatibansal` (this folder; the task moved from `dattatreyamanjunath` on 1 Dec).
