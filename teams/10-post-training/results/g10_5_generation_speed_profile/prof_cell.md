# One R1 generation cell on the G5 model (1 GPU, 15 GB)

Batch 1, greedy, prompt 305 tokens, cap 1024. Cell timing is measured without the profiler. The profile is decode-only: a run of 32 new tokens minus a run of 1 token (the prefill cancels), per token; the profiler adds host overhead.

| Path | tokens | seconds | tok/s | ms/token (no profiler) | device busy ms/token | busy share of the cell wall | kernel launches/token | stream syncs/token | .item() calls/token | bound |
|---|---|---|---|---|---|---|---|---|---|---|
| no_cache | 1024 | 110.549 | 9.26 | 107.96 | 38.721 | 0.359 | 940.0 | 9.0 | 14.0 | host-bound (the device is idle more than half of the time) |
| kv_cache | 1024 | 42.604 | 24.04 | 41.61 | 12.558 | 0.302 | 889.0 | 5.0 | 6.0 | host-bound (the device is idle more than half of the time) |

## no_cache: time of one decoded token by part

| part | host ms/token | device ms/token | calls/token |
|---|---|---|---|
| moe | 0.0 | 37.528 | 8.0 |
| attention | 0.0 | 15.158 | 8.0 |
| embedding | 0.0 | 2.031 | 1.0 |
| norm | 0.0 | 1.891 | 17.0 |
| head | 0.0 | 0.772 | 1.0 |

no_cache: ten ops with the most device time (PyTorch ops, with the kernels they launched)

| op | calls/token | device ms/token | host ms/token |
|---|---|---|---|
| `aten::bmm` | 51.0 | 23.233 | 5.379 |
| `aten::cat` | 41.0 | 5.157 | 1.099 |
| `aten::mm` | 67.0 | 3.617 | 7.137 |
| `aten::mul` | 148.0 | 2.22 | 2.218 |
| `aten::silu` | 16.0 | 1.07 | 0.35 |
| `aten::copy_` | 87.0 | 0.819 | 0.966 |
| `aten::_embedding_bag_forward_only` | 2.0 | 0.534 | 0.043 |
| `aten::div` | 32.0 | 0.27 | 0.596 |
| `aten::add` | 68.0 | 0.241 | 1.156 |
| `aten::_softmax` | 16.0 | 0.201 | 0.279 |

no_cache: ten kernels with the most device time

| kernel | calls/token | device ms/token |
|---|---|---|
| `<arch>_sgemm_128x64_tn` | 68.13 | 24.623 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::native::(anonym` | 24.0 | 5.048 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, ` | 17.0 | 1.613 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::silu_` | 16.0 | 1.07 |
| `<arch>_sgemm_64x64_nn` | 8.0 | 0.552 |
| `void at::native::(anonymous namespace)::EmbeddingBag_updateOutputKernel_sum_mean<float, lo` | 2.0 | 0.534 |
| `<arch>_sgemm_32x128_tn` | 24.0 | 0.533 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native:` | 59.0 | 0.526 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native:` | 114.0 | 0.431 |
| `void gemv2N_kernel<int, int, float, float, float, float, 128, 1, 2, 4, 1, false, cublasGem` | 8.0 | 0.416 |

no_cache: ten ops with the most host time

| op | calls/token | device ms/token | host ms/token |
|---|---|---|---|
| `cudaLaunchKernel` | 861.0 | 0.0 | 8.496 |
| `aten::mm` | 67.0 | 3.617 | 7.137 |
| `aten::bmm` | 51.0 | 23.233 | 5.379 |
| `aten::mul` | 148.0 | 2.22 | 2.218 |
| `aten::add` | 68.0 | 0.241 | 1.156 |
| `aten::cat` | 41.0 | 5.157 | 1.099 |
| `aten::einsum` | 35.0 | 0.0 | 1.069 |
| `aten::pow` | 49.0 | 0.105 | 0.968 |
| `aten::copy_` | 87.0 | 0.819 | 0.966 |
| `cudaStreamSynchronize` | 9.0 | 0.0 | 0.92 |

## kv_cache: time of one decoded token by part

| part | host ms/token | device ms/token | calls/token |
|---|---|---|---|
| moe | 0.0 | 18.394 | 8.0 |
| norm | 0.0 | 2.998 | 17.0 |
| embedding | 0.0 | 1.992 | 1.0 |
| head | 0.0 | 1.461 | 1.0 |

kv_cache: ten ops with the most device time (PyTorch ops, with the kernels they launched)

| op | calls/token | device ms/token | host ms/token |
|---|---|---|---|
| `aten::cat` | 57.0 | 5.157 | 1.363 |
| `aten::bmm` | 51.0 | 3.028 | 5.218 |
| `aten::_embedding_bag_forward_only` | 2.0 | 0.739 | 0.046 |
| `aten::mm` | 67.0 | 0.697 | 6.686 |
| `aten::copy_` | 79.0 | 0.638 | 0.84 |
| `aten::mul` | 148.0 | 0.564 | 2.121 |
| `aten::topk` | 8.0 | 0.202 | 0.325 |
| `aten::add` | 68.0 | 0.193 | 1.083 |
| `aten::pow` | 49.0 | 0.129 | 0.967 |
| `aten::mean` | 17.0 | 0.12 | 0.4 |

kv_cache: ten kernels with the most device time

| kernel | calls/token | device ms/token |
|---|---|---|
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::native::(anonym` | 24.0 | 4.98 |
| `void gemv2T_kernel_val<int, int, float, float, float, float, 128, 16, 4, 4, false, false, ` | 24.0 | 1.79 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float, float, float` | 8.0 | 0.815 |
| `void at::native::(anonymous namespace)::EmbeddingBag_updateOutputKernel_sum_mean<float, lo` | 2.0 | 0.739 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native:` | 51.0 | 0.5 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float, float, float` | 57.0 | 0.466 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native:` | 97.0 | 0.319 |
| `<arch>_sgemm_128x32_nn` | 2.0 | 0.316 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std:` | 66.0 | 0.191 |
| `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::Tenso` | 37.0 | 0.185 |

kv_cache: ten ops with the most host time

| op | calls/token | device ms/token | host ms/token |
|---|---|---|---|
| `cudaLaunchKernel` | 862.0 | 0.0 | 8.419 |
| `aten::mm` | 67.0 | 0.697 | 6.686 |
| `aten::bmm` | 51.0 | 3.028 | 5.218 |
| `aten::mul` | 148.0 | 0.564 | 2.121 |
| `aten::cat` | 57.0 | 5.157 | 1.363 |
| `aten::add` | 68.0 | 0.193 | 1.083 |
| `aten::einsum` | 35.0 | 0.0 | 1.017 |
| `aten::pow` | 49.0 | 0.129 | 0.967 |
| `aten::copy_` | 79.0 | 0.638 | 0.84 |
| `aten::view` | 297.0 | 0.0 | 0.738 |
