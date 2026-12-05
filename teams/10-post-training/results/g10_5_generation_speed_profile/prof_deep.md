# One R1 generation cell on the G5 model (1 GPU, 15 GB)

Batch 1, greedy, prompt 1008 tokens, cap 128. Cell timing is measured without the profiler. The profile is decode-only: a run of 32 new tokens minus a run of 1 token (the prefill cancels), per token; the profiler adds host overhead.

| Path | tokens | seconds | tok/s | ms/token (no profiler) | device busy ms/token | busy share of the cell wall | kernel launches/token | stream syncs/token | .item() calls/token | bound |
|---|---|---|---|---|---|---|---|---|---|---|
| no_cache | 128 | 20.689 | 6.19 | 161.64 | 156.014 | 0.965 | 940.0 | 9.0 | 14.0 | device-bound (the device is busy at least 85% of the time) |
| kv_cache | 128 | 5.367 | 23.85 | 41.93 | 9.684 | 0.231 | 889.0 | 5.0 | 6.0 | host-bound (the device is idle more than half of the time) |

## no_cache: time of one decoded token by part

| part | host ms/token | device ms/token | calls/token |
|---|---|---|---|
| moe | 0.0 | 127.384 | 8.0 |
| attention | 0.0 | 27.738 | 8.0 |
| embedding | 0.0 | 2.377 | 1.0 |
| norm | 0.0 | 1.304 | 17.0 |
| head | 0.0 | 1.18 | 1.0 |

no_cache: ten ops with the most device time (PyTorch ops, with the kernels they launched)

| op | calls/token | device ms/token | host ms/token |
|---|---|---|---|
| `aten::bmm` | 51.0 | 111.757 | 5.352 |
| `aten::mm` | 67.0 | 13.328 | 7.075 |
| `aten::mul` | 148.0 | 6.882 | 2.203 |
| `aten::cat` | 41.0 | 5.37 | 1.09 |
| `aten::silu` | 16.0 | 3.488 | 0.34 |
| `aten::copy_` | 87.0 | 3.293 | 1.017 |
| `aten::_softmax` | 16.0 | 2.963 | 0.28 |
| `aten::masked_fill_` | 8.0 | 2.55 | 0.148 |
| `aten::div` | 32.0 | 2.328 | 0.579 |
| `aten::_embedding_bag_forward_only` | 2.0 | 0.935 | 0.046 |

no_cache: ten kernels with the most device time

| kernel | calls/token | device ms/token |
|---|---|---|
| `<arch>_sgemm_128x64_tn` | 68.13 | 116.617 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, ` | 17.0 | 5.233 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::native::(anonym` | 24.0 | 5.0 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::silu_` | 16.0 | 3.488 |
| `<arch>_sgemm_64x64_nn` | 8.0 | 3.478 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native:` | 8.0 | 2.55 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<float, float, ` | 24.0 | 2.295 |
| `Memcpy DtoD (Device -> Device)` | 21.0 | 2.282 |
| `<arch>_sgemm_32x128_tn` | 24.0 | 1.862 |
| `void (anonymous namespace)::softmax_warp_forward<float, float, float, 10, false, false>(fl` | 4.13 | 1.493 |

no_cache: ten ops with the most host time

| op | calls/token | device ms/token | host ms/token |
|---|---|---|---|
| `cudaStreamSynchronize` | 9.0 | 0.0 | 100.052 |
| `cudaLaunchKernel` | 861.0 | 0.0 | 8.618 |
| `aten::mm` | 67.0 | 13.328 | 7.075 |
| `aten::bmm` | 51.0 | 111.757 | 5.352 |
| `aten::mul` | 148.0 | 6.882 | 2.203 |
| `aten::add` | 68.0 | 0.68 | 1.152 |
| `aten::cat` | 41.0 | 5.37 | 1.09 |
| `aten::einsum` | 35.0 | 0.0 | 1.051 |
| `aten::copy_` | 87.0 | 3.293 | 1.017 |
| `aten::pow` | 49.0 | 0.236 | 0.973 |

## kv_cache: time of one decoded token by part

| part | host ms/token | device ms/token | calls/token |
|---|---|---|---|
| moe | 0.0 | 16.908 | 8.0 |
| norm | 0.0 | 3.059 | 17.0 |
| embedding | 0.0 | 1.949 | 1.0 |
| head | 0.0 | 1.065 | 1.0 |

kv_cache: ten ops with the most device time (PyTorch ops, with the kernels they launched)

| op | calls/token | device ms/token | host ms/token |
|---|---|---|---|
| `aten::cat` | 57.0 | 5.226 | 1.33 |
| `aten::bmm` | 51.0 | 1.806 | 5.062 |
| `aten::copy_` | 79.0 | 0.555 | 0.842 |
| `aten::_embedding_bag_forward_only` | 2.0 | 0.404 | 0.043 |
| `aten::mm` | 67.0 | 0.403 | 6.518 |
| `aten::mul` | 148.0 | 0.313 | 2.084 |
| `aten::add` | 68.0 | 0.11 | 1.067 |
| `aten::topk` | 8.0 | 0.103 | 0.312 |
| `aten::mean` | 17.0 | 0.077 | 0.398 |
| `aten::pow` | 49.0 | 0.068 | 0.95 |

kv_cache: ten kernels with the most device time

| kernel | calls/token | device ms/token |
|---|---|---|
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::native::(anonym` | 24.0 | 5.099 |
| `void gemv2T_kernel_val<int, int, float, float, float, float, 128, 16, 4, 4, false, false, ` | 24.0 | 1.729 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float, float, float` | 8.0 | 0.79 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native:` | 51.0 | 0.463 |
| `void at::native::(anonymous namespace)::EmbeddingBag_updateOutputKernel_sum_mean<float, lo` | 2.0 | 0.404 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float, float, float` | 57.0 | 0.353 |
| `<arch>_sgemm_128x32_nn` | 2.0 | 0.22 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native:` | 97.0 | 0.168 |
| `void gemv2T_kernel_val<long, long, float, float, float, float, 128, 16, 2, 2, false, false` | 1.0 | 0.137 |
| `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::Tenso` | 37.0 | 0.117 |

kv_cache: ten ops with the most host time

| op | calls/token | device ms/token | host ms/token |
|---|---|---|---|
| `cudaLaunchKernel` | 862.0 | 0.0 | 8.327 |
| `aten::mm` | 67.0 | 0.403 | 6.518 |
| `aten::bmm` | 51.0 | 1.806 | 5.062 |
| `aten::mul` | 148.0 | 0.313 | 2.084 |
| `aten::cat` | 57.0 | 5.226 | 1.33 |
| `aten::add` | 68.0 | 0.11 | 1.067 |
| `aten::einsum` | 35.0 | 0.0 | 0.97 |
| `aten::pow` | 49.0 | 0.068 | 0.95 |
| `aten::copy_` | 79.0 | 0.555 | 0.842 |
| `aten::view` | 297.0 | 0.0 | 0.694 |
