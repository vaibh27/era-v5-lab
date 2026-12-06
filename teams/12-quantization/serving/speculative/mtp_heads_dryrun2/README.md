# Draft heads A, Bh and B on dry run 2 (dryrun2-1234): a proxy for Team 6's item 7a

> **Proxy.** Draft heads trained after the fact on a frozen dry run 2 checkpoint (dryrun2-1234, step 1,221, `final_model_sha256 8d1600b2...`, `mtp: false`; 1,221 steps on ~8.4M English tokens). Not the production MTP: production trains MTP jointly (NTP + 0.3 MTP), uses a 3-depth shared block with sliding-window attention (#1291 / review-repo `v5/model/mtp.py`), 96 experts top-8, EOS start token and softcap 15. Verifier = the checkpoint's own logits (ERNIE export, router bias and head bias kept, no softcap; greedy unaffected). Greedy, batch 1, one draft token, English held-out prompts. Tokens/s are specific to the runtime and hardware they were measured on.

This repeats #1076's three draft-head designs (A: Team 5's `mtp_head` as a vocab x d matrix on h_t, which follows Team 5's design but is **not a head Team 5 trained**; B: a DeepSeek-style module that also sees the embedding of token t+1; Bh: B without the next token) on TSAI's real dry run 2 checkpoint instead of a public Llama. The code imports #1076's `../mtp_heads/mtp_heads.py` unchanged (head B, `plain_greedy`, `spec_greedy`, the timed comparison, the report). Heads were trained after the fact: `mtp: false` only means there is no jointly trained MTP head.

Everything below was run on one local GPU (the CPU runs are marked CPU), transformers 4.57.6, torch 2.15.0, one draft token per checking forward. The weights are **not** in git (`.safetensors` are blocked by the PR guard); see "Weights".

## What differs from #1076, and why

| | #1076 (Llama-3.2-1B) | here (dry run 2) |
|---|---|---|
| base | public model, bf16 | dry run 2 as the Hugging Face ERNIE 4.5 MoE export, **router bias and head bias kept**; fp32 for acceptance, bf16 for timing |
| head A | no bias | a frozen copy of `lm_head.bias` (the KAS unigram prior, max abs 10.69): without it A would not start by re-drafting the base's own token |
| rows | documents joined with EOS, no BOS | one document per row, `[BOS 130725] + up to 1,023 tokens`, right-padded, padding not scored (how the base was trained: `harness/week2/data.py`) |
| prompts | mid-document slices | `BOS` + the first 127 tokens of 32 English held-out documents (33rd = untimed warm-up) |
| training data | DCLM F2 run B7 file | the raw `en-dclm` pack `Part_1/part-00000.parquet` (sha `67b305d6...`; CC-BY-4.0 per `teams/01-data-a/dedup/licence_status_before_scale_v1.md`; not benchmark-decontaminated, which does not matter for drafting) |
| held-out | KE2 round-2 English lane | `teams/05-architecture/heldout_v1`, English slice (C4 validation, 140 docs, ODC-By 1.0; sha `21c6e4b2...`) |
| head file | pickled `.pt` | `safetensors` + a JSON card |

Training: 700 steps x 4 rows x up to 1,024 tokens, cross-entropy on token t+2 (the true t+1 given to B), AdamW (0.9, 0.95), weight decay 0, 5% warm-up then cosine, clip 1.0; lr 1e-3 for B, Bh and A (A at #1076's default 1e-4 was under-trained there). The base is frozen and in fp32. Because documents are shorter than 1,024 tokens and padding is not scored, each run scores **1,955,261 tokens** (B seed 1235: 1,958,428; #1076: 2,867,200). Seeds 1234 (A, Bh, B) and 1235 (B). Rows are 1,024 tokens long, while the base was trained with `block_size` 2,048; and 1,837 of the 4,310 training rows (43%) are continuation windows of a long document, which start with one previous token instead of BOS (`data.npz` is reproduced bit for bit by `prepare`: npz sha256 `b45ea4ea...`). Data check: 0 of 140 held-out documents are in the 46,245-document training file (`results/data_check.json`).

## Is the export the model TSAI trained? (`results/export_check.json`, fp32, CPU)

| Check | Result |
|---|---|
| A1 (`export_hf.py --verify 16`, random ids, logits vs G5's `LanguageModel`) | max logit difference 6.1e-05 (limit 1e-3), same top-1 on 1,024 of 1,024 positions: PASS |
| H1, random ids (4 x 64): max abs hidden-state difference h_export vs G5 `hidden()` / logits | 3.8e-06 / 4.6e-05, top-1 256/256 |
| H1, 4 real held-out rows x 512 tokens | 5.5e-06 / 5.3e-05, top-1 2,048/2,048 |
| H1, one padded row (G5 with its `valid` mask, export without a mask, real positions) | 5.5e-06 / 6.1e-05, top-1 375/375 |

Head bias kept (`lm_head.bias` max abs 10.69), router bias kept (max abs 0.331). `model.safetensors` made from `checkpoint.pt` by `scripts/export_dryrun2_checkpoint.py` has sha256 `10e2f017...9e5cd9` and G5 model hash `8d1600b2...2eb47`, both as in `jobs/evidence/2026-12-02-dryrun2-real-checkpoint/`. Hashes of the downloaded inputs and both exports are in `results/base_info.json`.

## Results (`results/*.eval.json`; 32 held-out prompts, 128 new tokens each, one draft per checking forward)

Primary rows: fp32 base on a local GPU. "t+2 top-1" is teacher-forced on 48 held-out rows (16,557 positions): true t+2 / the base's own greedy t+2 after the true t+1. Acceptance = accepted drafts / drafts in greedy decoding.

| head | seed | base | trainable | t+2 top-1 (true / base greedy) | acceptance | tokens per forward | checking step / plain step | plain / spec tok/s | prompts with other text | train time |
|:--|--:|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| A, untrained start | 1234 | fp32 | 67.1M | 2.8% / 8.5% | 1.1% (43/4021) | 1.011 | 1.45 | 74 / 51 | 0/32 | - |
| A (lr 1e-3) | 1234 | fp32 | 67.1M | 8.4% / 25.7% | 24.6% (803/3268) | 1.244 | 1.71 | 65 / 47 | 0/32 | 515 s |
| Bh | 1234 | fp32 | 2.1M | 9.1% / 28.7% | 28.6% (906/3166) | 1.284 | 1.72 | 73 / 54 | 0/32 | 448 s |
| B | 1234 | fp32 | 2.1M | 12.8% / 46.3% | 53.3% (1417/2661) | 1.527 | 1.76 | 79 / 68 | 0/32 | 502 s |
| B | 1235 | fp32 | 2.1M | 12.9% / 46.6% | 49.3% (1347/2731) | 1.488 | 1.76 | 65 / 55 | 0/32 | 430 s |
| A (lr 1e-3) | 1234 | bf16 | 67.1M | 8.4% / 26.0% | 22.8% (755/3313) | 1.227 | 1.75 | 74 / 52 | 14/32 | |
| Bh | 1234 | bf16 | 2.1M | 9.0% / 29.0% | 28.7% (906/3162) | 1.285 | 1.69 | 71 / 54 | 12/32 | |
| B | 1234 | bf16 | 2.1M | 12.8% / 46.8% | 51.6% (1387/2688) | 1.512 | 1.76 | 66 / 57 | 12/32 | |

The base's own top-1 for the next token on the same rows is 17.9%. Speculative text equals plain greedy text on all 32 prompts in fp32 (`results/*-fp32-cpu.diverge.json`: 0 of 32 differ for B and for A, on the CPU); in bf16 12 to 14 of 32 differ, most likely by a rounding tie between the 2-token check and the 1-token step as in #1076 (that explanation was not measured here: no bf16 divergence run was made), which is why acceptance is read from the fp32 rows.

- **Order of the heads is the one in #1076** (B above Bh above A), and B beats Bh by about 25 points, so the next token matters on this base too. The numbers are not comparable with #1076's Llama numbers beyond that: a different, much weaker base (17.9% next-token top-1), fewer scored tokens, a different head-A learning rate.
- **Acceptance on generated text against the teacher-forced agreement with the base's greedy t+2** (fp32 rows): higher for B only (53.3% against 46.3%; seed 1235: 49.3% against 46.6%), lower for A (24.6% against 25.7%) and equal for Bh (28.6% against 28.7%). The base's greedy text is very repetitive: on the 32 prompts, 74% of the generated 4-grams had already occurred earlier in prompt plus text, and only 12% of the 128 new tokens are distinct (`results/greedy_repetition.json`). That B's acceptance is higher on this looping text is plausibly linked to the looping, but that link was not tested (no run on non-looping text). Acceptance on ordinary text from a better base will differ; read the teacher-forced column as the one that does not depend on looping.
- **Seed spread:** B seeds 1234 and 1235 differ by 4 points of acceptance (53.3 and 49.3%), by 0.37 points of teacher-forced agreement with the base's greedy t+2 (46.26 and 46.63%) and by 0.07 points of true-token top-1 (12.78 and 12.85%). A and Bh have one seed.
- **No speed-up on this runtime with any of these heads.** The checking step (draft plus a 2-token forward) costs 1.69 to 1.76 plain steps in the decode runs of the trained heads (B: 1.757), so even B (1.5 tokens per forward) is slower than plain decoding. The speed-ups of 0.73 to 0.87 quoted for the trained heads are the fp32 rows only; in bf16 they are 0.70 (A), 0.76 (Bh) and 0.86 (B). Break-even for one draft token is an acceptance equal to (cost ratio - 1), i.e. **69 to 76%** with the draft cost included (B's checking step is 1.757 plain steps; B reaches 49 to 53%), against 39% at the bare 1.39x GPU step. Even a perfect head (2 tokens per forward) would give only about 2 / 1.76 = 1.14x here. The bare 2-token step against a plain step, measured without a draft head (`results/time_check_*.json`, 4 prompts x 128 steps): GPU bf16 1.39x, GPU fp32 1.41x, CPU fp32 2.80x. **The timings were taken while the machine was shared and are noise-dominated** (load average 4 to 22): an independent recheck measured B's plain decoding at 46.7 tok/s against 78.6 here, and the checking step at 1.82 against 1.76 plain steps; a rerun of the bare 2-token timing for this README gave 1.39x (GPU bf16), 1.37x (GPU fp32) and 2.57x (CPU fp32). The acceptance counts reproduce exactly; the timing does not. **Acceptance transfers to another runtime; tokens/s does not.**
- The production MTP uses an EOS start token (`<|endoftext|>`, id 130822, named as such in the proxy label above); these heads do not.
- Softcap 15 is not applied (dry run 2 was trained without it). It is monotone, so greedy acceptance is unaffected; sampling acceptance (T > 0) is not measured.

## How Team 6 loads a head

```python
# transformers 4.57.6 (the export pin); the base folder is made by teams/12-quantization/scripts/export_hf.py, see below
import sys; sys.path.insert(0, "teams/12-quantization/serving/speculative/mtp_heads_dryrun2")
from load_head import load_base, load_head
base = load_base("ernie-fp32")                      # Ernie4_5_MoeForCausalLM, lm_head.bias and router bias present
head = load_head("dryrun2-1234-8d1600b2-headB-s1234", base)   # checks the sha256 in the card
h = base.model(input_ids=ids).last_hidden_state     # h_t: after the final norm; ids start with BOS 130725
draft = head(h[:, -1:], next_ids).argmax(-1)        # draft for token t+2 given h_t and token t+1 (Bh ignores next_ids)
verify = base.lm_head(h)                            # the base's own logits, bias included
```

`python -I load_head.py --model ernie-fp32 --head <path> --data data.npz` loads a head, checks the base file's sha256 against the card and prints acceptance on 4 prompts (output in `results/step7_load_head_check.log`). A card carries: arm, seed, steps, scored tokens, lr, tensor names and shapes (all float32), the safetensors sha256, the base hashes and export command, the evaluation above and the proxy label.

Base (not ours to forward; Team 6 gets `checkpoint.pt` from TSAI): `checkpoint.pt` sha256 `03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac`, then
`python -I teams/12-quantization/scripts/export_dryrun2_checkpoint.py --checkpoint checkpoint.pt --out model.safetensors --expect-sha 8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47` and
`python -I teams/12-quantization/scripts/export_hf.py --checkpoint model.safetensors --out ernie-fp32 --spec manifest.json --tokenizer teams/03-tokenizer/release/tokenizer.json --target ernie4_5_moe --dtype fp32 --verify 16` (no `--drop-head-bias`). The fp32 export's `model.safetensors` has sha256 `521caf61...50fa7`, the bf16 one `d1ac9634...89e21`. A GGUF, Granite or head-bias-dropped export is **not** this verifier: with the head bias dropped the base's own greedy token differs almost everywhere, so acceptance measured there is meaningless.

## Weights

Not in git. Files (outside the repository, with `SHA256SUMS` in `results/weights_SHA256SUMS`): `dryrun2-1234-8d1600b2-head{A-s1234-lr0.001, B-s1234, B-s1235, Bh-s1234}.safetensors` + `.card.json`. Sizes: A 268,959,904 bytes (67.1M fp32 matrix + the frozen bias), B and Bh 8,397,440 bytes. Each card and `results/base_info.json` carry a `provenance` block: sha256 of `mtp_heads_dryrun2.py` (`8172158a...`) and of #1076's `mtp_heads.py` (`d169f966...`), of G5's `model.safetensors` (`10e2f017...`) and of both ERNIE exports (`add_provenance.py` writes it after `package`; the heads' `.safetensors` are not touched). Head A starts from the checkpoint's own output head, so it is a derivative of weights that have not been released; sharing is for TSAI and Team 6 to decide.

## Reproduce

`run_all.sh export`, `check_base`, `train`, `eval`, `package`, `extras`, in this order (about 32 min of training and 25 min of evaluation on a local GPU; paths via environment variables, see the header): export = `checkpoint.pt` to the fp32 and bf16 ERNIE folders; check_base = `results/export_check.json`; train, eval = the heads and `results/*.eval.json`; package = the weights folder, provenance hashes and `results/SHA256SUMS`; extras = greedy repetition, the bare 2-token timing, the `load_head.py` check. `results/base_info.json` is assembled by hand from the hashes the export prints. Commands, versions and wall times of this run are in `results/step*.log`. `export`, `check_base`, `package` and `extras` were rerun for this README (export reproduces the three hashes `10e2f017...`, `521caf61...`, `d1ac9634...`; the weights folder is reproduced byte for byte); `train` and `eval` are the unchanged commands of the original run and were not rerun in full. `results/step6_eval_phase.log` was written by a run made before a later edit of `mtp_heads_dryrun2.py` (its closing traceback, a `KeyError: 'heldout_docs_used'` in `report`, cites lines 436 and 442, now 440 and 446); a bit-identical retrain and re-evaluation after the edit reproduced the same files (recheck: B seed 1234 retrained to sha256 `9044a970...`, max difference 0).

## Tests

```
python -I -m pytest -q test_mtp_heads_dryrun2.py        # transformers 4.57.6, CPU: 35 passed, none skipped
python -I mutants.py .                                  # 27 planted bugs, 27 killed (mutants.txt)
```

The tests build a tiny random ERNIE MoE (`use_bias=True`, a non-zero `lm_head.bias` and a non-zero router bias) in float64 and check, among others: speculative greedy equals plain greedy for A, B, Bh and for always-right and always-wrong drafts; A and B start by re-drafting the base's next token including the bias, and A without the bias does not; rows start with BOS and a later window with the previous token; padding is not scored and its ids do not change the loss; teacher-forced counts only real positions; the t+2 shift of `draft_batch` (the head is handed h_t and the true token t+1, the target is token t+2; a head that knows t+2 has loss 0; the training loss at step 0 is that cross-entropy) and BOS 130725 on every prompt and first window, with later windows starting with the previous token (`prepare` on a tiny tokenizer and parquet; needs `pyarrow` and `tokenizers`); train, save, load and package round trips; the card's sha256 matches the file. The tests were not run under transformers 5.23 (its fused-expert layout fails in float64); the export pin is 4.57.6.

## Limits

One checkpoint, one data file, 32 prompts, greedy, batch 1, one draft token, English only. The base is weak (1,221 steps, next-token top-1 17.9%, loops under greedy decoding); the production MTP differs in architecture and training (see the label above). 1.96M scored tokens per head. A and Bh have one seed. Speed numbers are from a shared local machine and a PyTorch eager MoE path. The 2-token check step is much cheaper in a runtime with fused or grouped expert kernels; that was not measured.
