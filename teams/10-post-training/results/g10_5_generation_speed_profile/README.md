# G10-5: where the time goes in one R1 generation cell on the G5 checkpoint

Author: SomaKorada07 (Team 12, helping Team 10 with G10-5). Hardware type: 1 GPU, 15 GB. Checkpoint: `dryrun2-1234` (weights `8d1600b2…`, 176,398,881 parameters, context 2048), loaded through `rl-loop/team5_adapter.py` as a READY `g5_delivery` bundle exactly as in #1305 (Team 5 code at lab commit `85b4f529`, tokenizer `e6b93a93…`, KE2 table `e19a6cae…`).

R1 on this checkpoint ran at 34.1 tok/s at batch 1 with no KV cache (#1305), and the adapter's KV-cache path gave no speed-up on 4 cells (37 to 46 s against 35 s per cell), which suggested per-step overhead. This folder profiles one cell, with the cache off and on, to show where the time goes. **It measures only: no sampler code changes.**

## Method
`profile_g5_cell.py` runs one Stage B-sized cell through the same `Bundle.sample` that `TeamFiveBackend` calls (batch 1, greedy, cap 1,024) for `kv_cache` off and on. Cell timing is measured without the profiler, after a warm-up call. A torch profiler trace of the **decode steps alone** follows (a run of 32 new tokens minus a run of 1 token, so the prefill cancels), per token. Device busy time is the sum of the CUDA kernel rows only, each kernel once. The prompt is a fixed public sentence repeated to the asked length and passed through the bundle's own chat template, so a cell has a real Stage B sequence length without the benchmark's sources. Two cells: a prompt of 305 tokens (like a Stage B cell, cap 1024) and a deep step with a prompt of 1008 tokens (cap 128).

## Result
| Prompt tokens | Path | tok/s | ms/token (no profiler) | Device busy ms/token | Busy share of the wall | Kernel launches/token | Stream syncs/token | `.item()` calls/token | Bound |
|---|---|---|---|---|---|---|---|---|---|
| 305 | no_cache | 9.26 | 107.96 | 38.721 | 36% | 940 | 9 | 14 | host-bound |
| 305 | kv_cache | 24.04 | 41.61 | 12.558 | 30% | 889 | 5 | 6 | host-bound |
| 1008 | no_cache | 6.19 | 161.64 | 156.014 | 96% | 940 | 9 | 14 | device-bound |
| 1008 | kv_cache | 23.85 | 41.93 | 9.684 | 23% | 889 | 5 | 6 | host-bound |

1. **The cached path costs about 42 ms per token whatever the length** (41.61 ms at a 305-token prompt, 41.93 ms at 1008), and the device is busy only 30% and 23% of that time: it is **host-bound**. It launches 889 kernels per token; the launch calls alone cost 8.419 ms of host time, `aten::mm` (67 calls) 6.686 ms, `aten::bmm` (51 calls) 5.218 ms, `aten::mul` (148 calls) 2.121 ms; and each token has 6 `.item()` calls and 5 stream syncs, which make the host wait for the device. These host times are upper bounds: the profiler adds overhead (the profiled decode step takes 58.66 ms against the 41.61 ms measured).
2. **Without the cache the cost grows with the sequence and ends device-bound**: 107.96 ms/token at 305 tokens (36% busy) and 161.64 ms at 1008 (96% busy). One matmul kernel family (`<arch>_sgemm_128x64_tn`, 68 calls per token) takes 116.617 ms of the 156.014 ms: the MoE runs every expert on every token of the whole sequence (the execution-only path of `MoE.forward`).
3. **This reconciles R1's "no speed-up".** R1's cached cells took 37 to 46 s per 1,024 tokens (#1305); the cached cell here took 42.604 s, in the same range, as expected of a host-bound path whose speed does not depend on the GPU. R1's uncached 34.1 tok/s is 3.7 times this GPU's 9.26; R1's report does not name its GPU, but the profile shows the uncached path is device-bound at long sequences and so scales with the device, while the cached path does not. On a GPU fast enough that the uncached device time falls to the host floor, the two paths meet and the cache saves nothing; on this GPU it is worth 2.6x at 305 tokens and 3.9x at 1008.
4. **One concrete cost, the same in every profile:** a single kernel family, `CatArrayBatchedCopy`, is called **24 times per token** in the cached path and 24 in the uncached one, and costs 4.98 and 5.099 ms (5.048 and 5.0 without the cache) at both lengths. 24 is 3 stacks times 8 layers: `MoE.forward` rebuilds `torch.stack([e.gate.weight ...])`, the same for `up` and `down`, on every call, copying all expert weights each time (`week2/model.py`). That is 40% and 53% of the cached path's kernel time. The call count and the code agree; I did not run an experiment that removes it.

## Options, in the order of what they would address (none applied here, none tested)
- Stack the expert weights once, outside the decode loop: removes the 24 copies per token (about 5 ms of device time and 1 ms of host time of 42, at most about 15% of the cached cell).
- Make the cached decode step a CUDA graph (needs a fixed-shape cache; the present cache grows by `torch.cat` each step): addresses the 889 launches and their host cost, the largest share of the 42 ms.
- Remove the per-step `.item()` calls and stream syncs (`check_batch`, the stop test), so the host can run ahead of the device.
- `torch.compile` of the decode step.

## What this does not show
- One GPU type (16 GB class) and one checkpoint (1,221 steps, fp32 matmul kernels). The device-bound figures depend on the GPU; the host-bound ones depend on the CPU and the PyTorch version. R1's own GPU was not profiled.
- The decode-only difference method assumes steps cost the same on average over the 32 tokens; the uncached path's cost grows with the sequence, so its per-token numbers are those near the start of the sequence.
- The annotated per-part ranges in the profiler table are inclusive of nested rows and not additive with the kernel rows (their device sum is above the kernel rows in the cached path); I use the kernel rows for device time. The host column of those ranges is 0.0 under CUDA profiling, so it is not available.
- A first run of this script counted each kernel twice and included the prefill; its numbers were replaced by this rerun and are not in the repo.
- The production checkpoint and config (set at the 5 Dec briefing) are not profiled: **needs GPU run** with the same two commands.

## Commands
```bash
python teams/10-post-training/capstone/make_probe_file.py --g5-root G5 --run RUN --tokenizer teams/03-tokenizer/release/tokenizer.json --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --out probe.json --device cuda
python teams/10-post-training/capstone/make_adapter_config.py --g5-root G5 --run-folder RUN --tokenizer teams/03-tokenizer/release/tokenizer.json --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --origin g5_delivery --probe-file probe.json --out adapter.yaml
CUDA_VISIBLE_DEVICES=0 python teams/10-post-training/rl-loop/profile_g5_cell.py --adapter-config adapter.yaml --device cuda --prompt-tokens 300 --cap 1024 --profile-steps 32 --out prof_cell.json
CUDA_VISIBLE_DEVICES=0 python teams/10-post-training/rl-loop/profile_g5_cell.py --adapter-config adapter.yaml --device cuda --prompt-tokens 1000 --cap 128 --profile-steps 32 --out prof_deep.json
```
(G5 = a checkout of lab commit `85b4f529`; RUN = the `dryrun2-1234` run folder.) CPU tests: `python -m pytest teams/10-post-training/rl-loop/test_profile_g5_cell.py -v -p no:cacheprovider` (`pytest.log`).

## Files
`prof_cell.json`/`.md` and `prof_deep.json`/`.md` are the files the run wrote, hardware by type only; the one change is that the GPU architecture prefix of the cuBLAS kernel names is replaced by `<arch>_` (`redactions.json` records it with the hash of each original). `pytest.log` is the CPU test output. `SHA256SUMS` lists the files (without itself).
