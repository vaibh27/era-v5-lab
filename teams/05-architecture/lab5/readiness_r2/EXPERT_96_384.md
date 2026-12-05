# Expert growth closure: 96 to 384

**PARTIAL: both small-proxy arms pass TSAI's signed-increase and recovery gates.** The C16 carry gate passes. Attention, shared expert and production scale are not covered. With only 12 evaluation targets, recovery numbers are indicative. TSAI sets first-growth epsilon to 0.01 provisionally, to be revisited with the production-scale proxy. Due Sat 5 Dec 2026, 18:00 IST.

## Contract and implementation

Use KE2's merged [#1423](https://github.com/theschoolofai/era-v5-lab/pull/1423) `expand_experts.grow` and `carry_records`. Every child's expert matrices and router row copy parent `child % 96`; each expert's Muon `buf` and router AdamW moments/counter are copied, never reset. The new optimizer loads carried state; it is not a fresh-state restart.

Use [#1431](https://github.com/theschoolofai/era-v5-lab/pull/1431) `perturb_children(eps, seed)` only after checking exact copies and recording their loss. Only new router rows receive parent-RMS-scaled noise. Original rows, expert weights and optimizer state are unchanged. Do not reapply #1299's separate dense-to-MoE partitioning recipe to this transition.

`verify_expert_carry` checks actual production-layout views, including independent per-expert momentum. `run_proxy_gate` checks carry, records exact-copy loss, optionally perturbs, records arm step-zero loss, and performs all 200 carried updates against frozen evaluation batches. It reuses #1299's scoring and recovery checker. It never builds an optimizer. Parent model and optimizer remain unchanged.

## Frozen small proxy

The existing lab gate dimensions are width 8, one block, expert hidden 4, top-2, vocabulary 31, sequence 4, batch 2. A C16 layout-compatible `ToyMoE` adapter replaces the legacy reset backend. This is not the full lab attention/KAS/shared-expert model: it tests the production expert stacks/router/optimizer interface, with no attention or shared expert. No production model shape is chosen.

Seed 1234; FP32, no autocast or TF32; deterministic execution. Parent receives 30 optimizer updates. Both arms reproduce the same parent and use the same 200 continuation batches. Train seed 1235, evaluation seed 1236, perturbation seed 1237. Optimizer configuration and pinned source hashes are in the [machine-readable evidence](expert_96_384_cpu.json).

Data is the existing C16 learnable token generator: next token `(7*x+3)%31` with probability 0.8, otherwise seeded uniform. It is synthetic, not sample-1pct. There are 256 generated training batches and two separate fixed evaluation batches. Parent uses training batches 0..29; continuation uses 0..199. Evaluation scores 12 targets per measurement. This is a very small software/proxy check, not a language-quality study.

- Train batch-list SHA256: `0a28c9acfe533b9df8b8c84bcc6dc8f6e0939df24a36bb07498a12901ea6e6f4`.
- Evaluation batch-list SHA256: `adb9a1cba88ffe33056e2e781c9ad05ffe9cdaa31227429113d73cc8d8eb76c1`.
- PyTorch 2.5.1, CUDA build 12.1 for the GPU numbers below.

The data hashes cover ordered tensor values through the existing `tree_sha256` function. No data is re-uploaded.

## TSAI gates and measured results

TSAI's confirmed step-zero criterion is signed increase: `grown_loss - parent_loss <= 0.001` for eps 0 and `<= 0.01` for eps 0.01. A decrease passes. Absolute differences remain diagnostic only. Recovery uses #1299's upper-loss rule `loss <= parent_loss + 0.005`, first return within 200 updates, relative tolerance zero. Full traces 0..200 are retained.

| Arm | Parent NLL | Arm step-zero NLL | Signed change | Signed-increase bound | Step-zero gate | First recovery update | NLL at 200 | Combined |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| eps 0 | 3.223683993 | 3.220424493 | -0.003259500 | 0.001 | PASS | 0 | 0.783431530 | PASS |
| eps 0.01 | 3.223683993 | 3.220424493 | -0.003259500 | 0.01 | PASS | 0 | 0.797242681 | PASS |

Both arms retain 384 experts' nonempty independent state, 1,152 expert Muon buffers and 384 copied router rows. The parent remains untouched. Recovery at update zero means growth already yields loss below the parent threshold; it does not demonstrate recovery from an initial degradation.

Routing uses the unchanged #1431 measure on all 16 input positions (two batches, batch size two, sequence four, one MoE block), including four positions whose targets are ignored by NLL. NLL scores 12 targets. These are fixed-slice diagnostics, not coverage of all 384 experts. A routed group is a parent family reached by at least one evaluation input; distinct sibling routing means different subsets of that family were selected for comparable tokens.

| Arm | Top-k within one parent before perturbation | After 200 updates | Groups with distinct sibling routing after 200 |
| --- | ---: | ---: | ---: |
| eps 0 | 100% | 100% | 0 / 9 routed groups |
| eps 0.01 | 100% | 18.75% | 2 / 12 routed groups |

The -0.003259500 exact-copy change is a routing-function change, not capacity dropping or softmax over all 384 experts. `toy_moe.MoE.forward` selects top-2 logits first and normalizes only those selected logits. Before growth, two different parents contribute; afterward, four tied router-row copies allow both selected slots to come from one parent. Their identical outputs sum to that parent's top-1 output. The diagnostic compares the exact-copy grown model with a frozen parent forced to top-1; it reports the measured difference in the JSON.

With growth factor four and top-2, identical router rows select sibling copies of one parent. This changes the original top-2 function even with exact parameter copies. Perturbation breaks symmetry during training; it does not alter step-zero loss here because selected copies still compute identical functions. Both signed decreases pass TSAI's bounds. The control finishes with lower NLL on this tiny evaluation slice; this does not select production epsilon.

The earlier width-16, two-block C16 rehearsal is retained in the JSON: signed step-zero change -0.253468241. Its historical absolute-change verdicts are superseded by TSAI's signed-increase ruling. It used different dimensions and is not pooled with the frozen matched proxy. No failed result is removed or threshold loosened.

## CPU tests and reproduction

Use an LF checkout: KE2's optimizer byte pins match committed Git blobs. Windows CRLF conversion changes byte hashes; do not edit PIN.json to accept that difference.

```text
python -B -m pytest teams/05-architecture/tests/test_expert_growth_closure.py teams/05-architecture/tests/test_growth_step0_loss.py teams/04-ke2/tests/test_expert_growth.py teams/04-ke2/tests/test_perturb.py -q -p no:cacheprovider --disable-warnings
```

The tests cover invalid/missing carry, aliases, exact production bindings, recovery phase ordering, full 200-update continuation and applying the confirmed signed-increase rule and verifying the exact-copy top-1 explanation. Final CPU output: `82 passed, 2 warnings in 57.00s` (PyTorch 2.14.1+cpu).

Set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` before GPU reproduction. Both matched arm commands now exit zero under the confirmed signed-increase rule; a genuine failed gate still saves evidence before returning nonzero.

```text
python -B teams/05-architecture/lab5/readiness_r2/expert_closure.py --c16-device cuda --c16-eps 0 --out proxy-eps0.json
python -B teams/05-architecture/lab5/readiness_r2/expert_closure.py --c16-device cuda --c16-eps 0.01 --out proxy-eps001.json
```

Use `--c16-device cpu` for CPU reproduction. Numerical traces can differ between device/PyTorch versions; configuration, data order and threshold definitions stay fixed. Each report contains config, seed, dtype, source pins, carry, routing and every evaluation loss.

## Legacy evidence and limits

The original synthetic-gradient lab preflight remains under `legacy_lab_preflight` in the JSON as a negative control: the legacy migration resets expanded expert/router state and is rejected. It is not trained-proxy proof. The legacy CLI without `--c16-device` still reproduces it; write to a separate output, not the combined archive.

No production-scale acceptance or new training default is claimed. TSAI accepts the width-8 proxy for this gate; the small evaluation makes recovery indicative. The previous absolute-change control failure was an interpretation error, not a carry failure. First-growth eps 0.01 is provisional pending the production-scale proxy. Plans use the production scale TSAI sets.
