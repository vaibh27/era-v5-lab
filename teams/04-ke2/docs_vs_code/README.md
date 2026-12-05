# T4 R2: KE2 docs checked against the production code

TSAI's production readiness task R2 (3 Dec): review the KE2 student-facing docs against the code and send fixes.
"The code" is the production code in `theschoolofai/era-v5-review-team-04` at `f4af28c` (3 Dec):
`v5/model/embedding_head.py` (KAS input and head) and `v5/model/head_ce.py` (loss wrapper).

## What was wrong

The docs a student follows to build or train the KAS input and head described the lab path of dry run 2 (#717, #765).
The production code differs on three points; following the first two would build a different model or a different
dropout schedule than production.

| Doc (before) | Production code | Fixed in |
|---|---|---|
| Codec: Hadamard `G` (256, 64), DFT `Phi` (32, 32), D = 2,048 | Default codec `onehot8192`: `G` = I(256), `Phi` = I(32), D = 8,192 (`embedding_head.py` docstring item 1, `onehot_codec`, `KAS.__init__`). The 2,048 codec stays as `lab2048` for parity. | `output_shape.md`, `trainer_adapter.md`, `fixtures/kas_v2/README.md`, `gate3.md` |
| Vocabulary dropout: a new mask on every forward call of the head, so each accumulation microbatch gets its own mask | **One mask per optimizer step**: `begin_step(generator)` draws it, every microbatch and loss chunk reuses it, `end_step()` clears it; a training forward without an open step raises (docstring item 3, `KASHead.forward`; `head_ce._keep`). The 27 Nov fused-CE bug (a mask drawn per loss chunk) is what this rule was added for. | the same four docs |
| Input projection and `W_out` (d_model, 2048), init std 2048^-1/2 | (d_model, D) with std D^-1/2, so (d_model, 8192) and 8192^-1/2 by default | `output_shape.md`, `trainer_adapter.md`, `fixtures/kas_v2/README.md` (production note) |

Also stated in the production notes, and checked: head maths in fp32 whatever the parameter dtype; `G`, `Phi` and the
head's 1/sqrt(L) scales stay float64 under `model.to(bf16)`; `fused_kas_ce` uses softcap 15 by default and skips
targets equal to -100.

The fixes keep the dry run 2 contract as history: each doc gets a short "Production V5 code" note, and the dropout
paragraphs now give the production rule with a dated "Superseded 3 Dec" line for the old one. The #765 fixture is
unchanged and still valid: production passes it with the `lab2048` codec (check C2: input to 3e-17, fp32 head logits to
1e-7 of each row's largest logit, inside the fixture's 1e-5).

Not changed: the V1 docs (proof, decoder, determinism, margins; historical and labelled so), the lab arm docs under
`handoff/arch_arms/` (the hashed n-gram memory there is a lab arm, not production KE-gram; KE-gram is task R1), and
the optimizer groups (not in the review repository, so not checked here).

## The check

`check_docs_vs_code.py` checks every statement above against the production files, and that the four docs state the
production rules and no longer give the per-forward mask as current. `tests/test_docs_vs_code.py` runs it in the test
suite (it skips without a review checkout).

| Check | What |
|---|---|
| C0 | the checked files are the published release: sha256 over the LF text equals the pins and the repo's `MANIFEST.json` |
| C1 | default codec `onehot8192`: `G` = I(256), `Phi` = I(32), D = 8,192, float64 |
| C2 | the #765 fixture (2,048 codec) through the production classes: input `E`, head logits (no `Phi` on the output side) and the fixture's dropped-row logits |
| C3 | shapes and init under `onehot8192`: projection and `W_out` (d_model, 8192), std 8192^-1/2 within 1% |
| C4 | dropout 0.05, inverted (mask values 0 and 1/0.95); training forward without `begin_step()` raises; two forwards in one step agree; a new step seed changes the logits; no mask in eval |
| C5 | bf16 parameters give float32 logits; `G`, `Phi`, scales stay float64 |
| C6 | `head_ce.py` (read as source, since its CUDA kernels are not in the review repository): softcap 15, `IGNORE_INDEX` -100, raises without an open step |
| C7 | the four corrected docs state `onehot8192`, "one mask per optimizer step" and `begin_step`, with none of the old per-forward sentences |

```bash
git clone https://github.com/theschoolofai/era-v5-review-team-04 /path/to/era-v5-review-team-04
python teams/04-ke2/docs_vs_code/check_docs_vs_code.py --review /path/to/era-v5-review-team-04
KE2_V5_REVIEW=/path/to/era-v5-review-team-04 python -m pytest teams/04-ke2/tests/test_docs_vs_code.py -q
```

Output (CPU, torch 2.5.1, one thread):

```text
PASS  C0 published release  {"v5/model/embedding_head.py": {"sha256": "b12c6a20ef0554d8", "equals_pin": true, "equals_manifest": true}, "v5/model/head_ce.py": {"sha256": "331295fa9fd9d80d", "equals_pin": true, "equals_manifest": true}}
PASS  C1 default codec onehot8192  {"G": [256, 256], "Phi": [32, 32], "D": 8192, "dtype": "torch.float64"}
PASS  C2 lab2048 fixture parity  {"codec_D": 2048, "E_max_abs": 2.7755575615628914e-17, "logits_row_rel": 8.675472245302254e-08, "dropped_row_rel": 9.688244755636715e-08, "tolerance_row_rel": 1e-05}
PASS  C3 shapes and init  {"projection": [128, 8192], "W_out": [128, 8192], "projection_std": 0.011051387526094913, "W_out_std": 0.011036278679966927, "target_std": 0.011048543456039806, "tok_u": [300, 64], "tok_c": [64, 128], "beta": [33]}
PASS  C4 one dropout mask per step  {"default_tok_dropout": 0.05, "train_without_begin_step_raises": true, "same_step_same_logits": true, "new_step_seed_changes_logits": true, "mask_values": [0.0, 1.052632], "eval_mask_is_none": true}
PASS  C5 dtypes  {"logits": "torch.float32", "W_out": "torch.bfloat16", "codec_G": "torch.float64", "codec_Phi": "torch.float64", "head_scales": "torch.float64"}
PASS  C6 loss wrapper  {"IGNORE_INDEX": -100, "fused_kas_ce_softcap": 15.0, "fused_kas_ce_multi_softcap": 15.0, "raises_without_open_step": true}
PASS  C7 docs  {"fixtures/kas_v2/README.md": {"states_production_rules": true, "stale_current_rules": []}, "trainer_adapter.md": {"states_production_rules": true, "stale_current_rules": []}, "output_shape.md": {"states_production_rules": true, "stale_current_rules": []}, "gate3.md": {"states_production_rules": true, "stale_current_rules": []}}
DOCS_VS_CODE_PASS
```

`pytest teams/04-ke2/tests/test_docs_vs_code.py teams/04-ke2/tests/test_kas_v2_fixture.py -q` with `KE2_V5_REVIEW` set:
4 passed. Before the doc fixes, C0 to C6 passed and C7 failed on all four docs, so the check catches the drift it is
for. No GPU is needed.
