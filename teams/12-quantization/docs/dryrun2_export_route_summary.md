# Dry run 2 export route: Granite or ERNIE, and what the dropped biases cost

One page for TSAI. Team 12, 2 Dec 2026. Checkpoint `dryrun2-1234` (step 1,221). Numbers are from #1220, #1227 and `jobs/evidence/2026-12-02-dryrun2-ollama-kv/`; one checkpoint, one seed, one machine.

**The route.** `checkpoint.pt` becomes `model.safetensors` (G5's model hash equals `summary.json`'s), then `scripts/export_hf.py` folds the Kronecker embedding and the KAS head exactly into a standard model, then llama.cpp converts it to GGUF (bf16, Q8_0, Q6_K, Q5_K_M, Q4_K_M). Two parts of the checkpoint have no place in a Granite MoE Shared model: the **router bias** (max abs 0.331) and the **head bias** (the KAS output bias, max abs 10.69). The Granite export drops both. The **ERNIE 4.5 MoE** export keeps the router bias (as a selection-only bias, as G5 uses it) and still drops the head bias.

| | Granite export | ERNIE export |
|---|---|---|
| Router bias | dropped | **kept** |
| Head bias | dropped | dropped |
| A1 (logits vs G5 as trained, head bias left out on both sides, limit 0.001) | **fail**: 6.34, same top-1 869/1024. With router_bias zeroed: pass, 5.7e-05 | **pass**: 5.3e-05, same top-1 1024/1024 |
| A3 (llama.cpp vs G5, limit 0.05) | **fail**: 0.108, top-1 16/16 | **pass**: 0.0119, top-1 16/16 |
| Greedy outputs equal to bf16 (Team 10's 55 slots): Q8_0, Q6_K, Q4_K_M | 37, 26, 17 | 32, 27, 14 |

**Router bias.** Granite cannot hold it, so its routing differs from the checkpoint's: that is the A1 failure, by design. The cost on real text is small: bits per byte changes by at most 0.0041 across 10 languages, and top-1 agreement stays 0.96 to 1.00. ERNIE keeps it and, apart from the head bias, matches the checkpoint (A1 and A3 leave the head bias out on both sides).

**Head bias.** Dropped in both exports, and this is where the quality goes: without it bits per byte rises by 0.49 to 0.96 in every language (English 1.709 to 2.598) and top-1 agreement with the checkpoint falls to 0.00-0.07. A fold variant measured by `measure_export_gaps.py` brings bits per byte back to within -0.004 to +0.009 of the checkpoint (top-1 0.90-1.00); **the packaging does not use it**, so the GGUF files in #1220 and the Ollama package carry the full head-bias loss.

**The A3 limit.** 0.05 was not calibrated on a trained checkpoint (the job said so). Granite's 0.108 exceeds it while its top-1 agrees on 16/16; ERNIE's 0.0119 is well inside. The top-1 count is the more useful number of the two.

**The Ollama path.** The packaged Granite GGUFs run in Ollama: same tokenization 14/14, same text 13/14 (the other pair is empty on both sides). ERNIE in Ollama was **not** tried.

**What TSAI may want to decide:** (1) whether to package the fold variant, which brings back most of the head-bias loss (both current GGUF exports drop the head bias: llama.cpp, Ollama and vLLM have no output bias for ERNIE either), and separately whether to use the ERNIE route where the runtime supports it, which keeps the router bias; (2) whether A3's limit should be set on a trained checkpoint. No quality claim is made about the model: the 20-item score is 0.0 for every format.
