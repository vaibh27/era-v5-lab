# Router and gate precision after quantization (T12 R1, TSAI's closure list, 4 Dec 2026)

Author: SomaKorada07 (Team 12, Quantization). Hardware type: CPU only (a laptop). Checkpoint: dry run 2 (`dryrun2-1234`): 8 layers, 16 experts, top-2, d_model 512, loss-free balancer `bias_gamma` 0.001 (the selection bias is non-zero in every layer, largest absolute value 0.331).

TSAI asked for "router and gate precision after quantization: a test and a table". I read it as two kinds of tensor in llama.cpp's names: the **router** (`ffn_gate_inp`, selects the experts) and the experts' **gate** matrices (`ffn_gate_exps`, the SwiGLU gate projection), with the up and down matrices and the output layer for context. If TSAI meant another tensor, the type table below can be extended with it.

## 1. What each GGUF stores (the test: `check_router_f32`)
Read from the GGUF headers of the seven formats of this checkpoint (the folded bf16 GGUF of the local run and the six formats quantized from it with the same commands as the chain run). **The router is F32 in every format, bf16 included; `check_router_f32` finds no router tensor that is not F32 in any of the seven files.** The experts' gate, up and down matrices follow each format's quantization (K-quant formats mix two types in `down`, which is why some cells show one type); the output layer is Q8_0 in every quantized format.

| Format | router `ffn_gate_inp` | expert gate | expert up | expert down | shared expert gate | output |
|---|---|---|---|---|---|---|
| bf16 | F32 | BF16 | BF16 | BF16 | BF16 | BF16 |
| Q8_0 | F32 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 |
| Q6_K | F32 | Q6_K | Q6_K | Q6_K | Q6_K | Q8_0 |
| Q5_K_M | F32 | Q5_K | Q5_K | Q5_K/Q6_K | Q5_K | Q8_0 |
| Q4_K_M | F32 | Q4_K | Q4_K | Q4_K/Q6_K | Q4_K | Q8_0 |
| Q3_K_M | F32 | Q3_K | Q3_K | Q4_K | Q3_K | Q8_0 |
| Q2_K | F32 | Q2_K | Q2_K | Q3_K | Q2_K | Q8_0 |

The price of keeping the router in F32: all 8 routers together are 8 x 16 x 512 x 4 = 262,144 bytes, about 0.04% of the 600 MB bf16 file. Quantizing it to 4 bits would save about 0.23 MB.

## 2. What a lower router precision would do (the table)
G5's own model in fp32; the router inputs of every layer are the real inputs on 53,566 held-out tokens of 10 languages (the fold's held-out split, text never used to fit anything). For each precision the router weight (every layer) or the selection bias is stored at that precision and read back, and G5's routing rule is applied (softmax scores, the 2 best of scores + router_bias, gates = their unbiased scores renormalized). Agreement is against the fp32 router. The last column puts the same precision into the whole model and gives the change in held-out bits per byte (the fp32 router gives 1.9507); "not run" = only routing was measured.

| Router precision | Same top-2 experts | Worst layer | Same top-1 expert | Gate L1 change | Held-out bpb change |
|---|---|---|---|---|---|
| router weight BF16 | 99.89% | 99.8% | 99.96% | 0.00105 | +0.00002 |
| router weight F16 | 99.99% | 100.0% | 100.00% | 0.00014 | not run |
| router weight Q8_0 | 99.64% | 99.5% | 99.86% | 0.00315 | -0.00012 |
| router weight Q5_1 | 97.62% | 94.9% | 98.91% | 0.02275 | not run |
| router weight Q5_0 | 97.41% | 95.7% | 99.01% | 0.02245 | -0.00005 |
| router weight Q4_1 | 95.30% | 89.6% | 98.09% | 0.04192 | not run |
| router weight Q4_0 | 95.05% | 92.7% | 97.91% | 0.04507 | -0.00114 |
| selection bias BF16 (weight F32) | 99.21% | 95.7% | 100.00% | 0.00049 | -0.00001 |
| selection bias F16 (weight F32) | 99.93% | 99.9% | 100.00% | 0.00008 | not run |

How to read it:
- BF16 and F16 weights are close to lossless for routing (99.9% of tokens keep their experts); Q8_0 keeps 99.6%. At 5 and 4 bits, 2.4 to 5% of tokens get another pair of experts, mostly in the second place (the top-1 expert stays the same for 98 to 99%).
- The selection bias is more fragile than the weights: stored in bf16 it changes the chosen pair for 0.79% of tokens (worst layer 4.3%), always in the second place (top-1 unchanged), because its values (about 0.3) sit where bf16's step is about 0.002 and the bias differences between experts are smaller than that. In fp16 it is 99.93%. A review comment on an earlier PR reported 10 to 64% of tokens changed for top-8 on a synthetic test; this checkpoint has top-2 of 16 experts and a small real bias, so the numbers are not comparable, and the direction (keep the bias in fp32) is the same.
- **The cost in bits per byte is within noise for every precision tried** (all changes at most 0.0011; Q4_0 even comes out lower). That does not show that the router is safe to quantize: this checkpoint (1,221 steps) is early, its experts are not specialized, and a routing change that moves 5% of tokens does not move its loss. It is a measurement of this checkpoint, not of a trained production model.

## Recommendation, and what it rests on
Keep the router and its selection bias in fp32 at serving. This is what llama.cpp does for the router (it is never quantized), and the table gives the reason a bf16 bias should not replace it: the saving is 256 KB, and the first change in the routing already appears at bf16. The production checkpoint's router should be measured the same way (`router_precision.py` takes the checkpoint, the texts and the GGUFs as inputs).

## Limits
- The K-quants (Q6_K, Q5_K, Q4_K, ...) are not simulated for the router: `gguf-py` has no quantizer for them, and llama.cpp keeps the router out of them. The block formats simulated are those `gguf-py` quantizes in Python (BF16, F16, Q8_0, Q5_1, Q5_0, Q4_1, Q4_0).
- The routing agreement is measured on the router inputs of the fp32 model: in a model with a quantized router every later layer sees slightly different inputs; the held-out bits-per-byte column is the end-to-end version.
- One checkpoint, one text set, early training; no confidence intervals were computed.
- The GGUF type table is for the seven files of this checkpoint (the folded export); the type of the router does not depend on the fold.

## Commands
```bash
python teams/12-quantization/router_precision/router_precision.py --checkpoint <inputs>/model.safetensors --tokenizer <inputs>/tokenizer.json --texts <texts> \
    --gguf bf16=<bf16.gguf> --gguf Q8_0=<q8_0.gguf> --gguf Q6_K=<q6_k.gguf> --gguf Q5_K_M=<q5_k_m.gguf> --gguf Q4_K_M=<q4_k_m.gguf> --gguf Q3_K_M=<q3_k_m.gguf> --gguf Q2_K=<q2_k.gguf> \
    --tokens 8000 --out router_result.json
```
CPU tests: `python -m pytest teams/12-quantization/router_precision/test_router_precision.py -v` (`pytest.log`, 6 passed): the quantizers' error ordering, G5's routing rule (the bias selects, the gates are unbiased), the agreement metrics, a bf16 bias changing the chosen experts, and the type check on a tiny GGUF with a deliberately non-F32 router.

## Files
`router_result.json` is the output of the script (types per format, routing per layer and pooled per precision, the bits-per-byte cost). `pytest.log`, `SHA256SUMS`.
