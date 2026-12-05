# Plan: checkpoints for sharded state (T07 R3)

> **In simple words.** For the first run each GPU keeps its own share of the optimizer state (ZeRO-1) and its own
> experts (expert parallel, EP). Weights and gradients are full on every GPU. The checkpoint saves each share from
> the GPU that holds it (no gather), and a restart continues on the same loss curve, on the same number of GPUs
> or on fewer. FSDP / ZeRO-3 is not used in the first run.

**Decision (TSAI, 4 Dec):** the production layout for the first run is **EP + ZeRO-1 with sharded save
(`LogicalView`)**. FSDP2 and ZeRO-3 are not planned. Sharded state under ZeRO-3 stays an open item in
`ckpt/README.md` §13; no work on it now.

## 1. The production path (review repository code)

| Piece | File (era-v5-review-team-07) | What it does |
|---|---|---|
| Layout | `v5/dist/setup.py` `parallelize(model, opt_cfg, ep=True, zero1=True, ckpt=…)` | EP over the experts, ZeRO-1 optimizers, DDP over the rest; sets `ckpt.view` |
| Optimizers | `v5/optim/muon_zero.py` `ZeroMuon`, `ZeroAdamW` | each state tensor lives on one owner rank; Muon state per rank about 1/world |
| Checkpoint view | `v5/dist/ckpt_view.py` `LogicalView(model, ep, zero=True, zero_save="sharded")` | EP experts as `DTensor` `Shard(0)`; ZeRO-1 state saved by its owner under its own keys |
| Save / restore | `v5/ckpt/ckpt.py` `Checkpointer.save` / `restore` | `to_logical` before save, `from_logical` after load; union-aware key checks |

## 2. What is tested now (CPU, gloo, 2 ranks)

`ckpt/test_zero1_view.py` runs the review repository's own code (cloned at a pinned commit with our parallel-save patch, or `V5_REVIEW_REPO`): `build_optimizers(zero1=True)`
gives ZeroMuon + ZeroAdamW, DDP, and `LogicalView(zero=True)`, as `parallelize()` sets it.

| Test | What must happen | Result |
|---|---|---|
| kill at step 6, resume on 2 ranks (serial save; `V5_SAVE_THREADS=4`; 4 + async) | steps 7-12 bit-equal to a run that never stopped; parallel save writes 4 files per rank | PASS, folder and moto S3 (moto started by the test) |
| save on 2 ranks, restore on 1 (plain Muon/AdamW) | rank 0 holds less state than one rank alone (sharded); restore marked resharded; loss within 1e-5 of 2 ranks | PASS, folder and moto S3 (moto started by the test) |
| the same with the view removed (negative check, by hand) | the 2 → 1 restore fails: "Missing optimizer state" | fails as it should |

Log: `results/r3_checkpoints/zero1_logicalview.log`.

## 3. Gaps

| Gap | Closes it | Who |
|---|---|---|
| Expert parallel not tested: `v5/dist/ep.py` and the gate `tests/gates/test_x38_ckpt_gloo.py` are not in our review repository | run the gate on TSAI's side, or share the two files and we add EP to `test_zero1_view.py` | TSAI / Team 07 |
| The trainer's optimizer argument: the test passes `tuple(o for _, o in opt.named)` to `save`/`restore` (`get_state_dict` takes torch optimizers, not the `Optimizers` wrapper) | confirm the production trainer passes the same | TSAI |
| GPU (NCCL) run of the same test | the worker runs gloo on CPU; an NCCL variant (`init_process_group("nccl")`, model on CUDA) on 2 GPUs: **needs GPU run** | TSAI |
| Restore downloads one file at a time per rank | same thread pool as the upload, in `_restore_one` | Team 07, follow-up |
| ZeRO-3 / FSDP sharded state | open item, not planned for the first run | none now |

## 4. Size per save (the config is an input)

Production size is set at the 5 Dec briefing. Under ZeRO-1 with fp32 master weights:
- weights: `P × 4` bytes, written once (replicated: DCP writes one copy);
- optimizer: Muon `P_muon × 4` (one momentum), AdamW `P_adamw × 8` (two moments), split over the ranks: each
  rank writes about `1/W` of it;
- expert weights under EP: split over the EP ranks.

Each rank writes its share in `V5_SAVE_THREADS` files at once and uploads them in parallel; rank 0 verifies all
of them in parallel (`results/r3_checkpoints/parallel_save_bench.log`).

## 5. Dtypes

The checkpoint stores each tensor in the dtype training holds it in; there are no casts at save. The digest is
taken over the raw bits of each tensor in its own dtype (`_fingerprint_piece`), and the manifest records each
key's dtype (`keys`). So a silent cast at save or restore changes the digest and fails the restore check.
