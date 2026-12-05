# dtype audit: bench

```
{"target": "bench", "config": "configs/base.yaml", "overrides": ["data.source=synthetic", "run.device=cuda"], "run_dtype": "bf16", "device_type": "cuda", "notes": [], "torch": "2.14.1+cu130", "python": "3.12.16", "cuda": "13.0", "gpu_memory_GiB": 22, "git_sha": "5b6d7f77d2c9deeb9d1a13ad500bd56a052b3670", "git_dirty": true}
```

## fp32 islands per component

compute dtype: bfloat16

| phase | component | ops | fp32 ops | fp32 out elements | share of out elements |
|---|---|---|---|---|---|
| after_backward | <outside> | 527 | 202 | 280911282 | 0.167 |
| backward | <root> | 802 | 83 | 1333854208 | 0.301 |
| backward | blocks.*.attn | 198 | 12 | 100663296 | 0.152 |
| backward | head | 11 | 2 | 34603008 | 0.027 |
| backward | <outside> | 36 | 12 | 12582912 | 0.333 |
| backward | blocks.*.ln1 | 30 | 12 | 12582912 | 0.667 |
| backward | tok | 11 | 6 | 9437440 | 0.643 |
| backward | blocks.*.ffn.c_fc | 90 | 18 | 7870464 | 0.100 |
| backward | blocks.*.attn.c_attn | 90 | 18 | 7475712 | 0.117 |
| backward | blocks.*.ln2 | 18 | 6 | 6291456 | 1.000 |
| backward | blocks.*.ffn.c_proj | 84 | 12 | 1574400 | 0.022 |
| backward | ln_f | 3 | 1 | 1048576 | 1.000 |
| backward | blocks.*.attn.c_proj | 84 | 12 | 394752 | 0.014 |
| backward | pos | 2 | 1 | 65536 | 0.500 |
| backward | blocks.*.ffn | 6 | 0 | 0 | 0.000 |
| forward | <root> | 31 | 16 | 1087373313 | 0.500 |
| forward | blocks.*.attn | 186 | 12 | 100663296 | 0.170 |
| forward | blocks.*.ln1 | 6 | 6 | 6291456 | 1.000 |
| forward | blocks.*.ln2 | 6 | 6 | 6291456 | 1.000 |
| forward | tok | 14 | 9 | 3416353 | 0.510 |
| forward | ln_f | 1 | 1 | 1048576 | 1.000 |
| forward | pos | 1 | 1 | 65536 | 1.000 |
| forward | <outside> | 1 | 1 | 1 | 1.000 |
| forward | blocks.*.attn.c_attn | 42 | 0 | 0 | 0.000 |
| forward | blocks.*.attn.c_proj | 36 | 0 | 0 | 0.000 |
| forward | blocks.*.ffn.c_fc | 42 | 0 | 0 | 0.000 |
| forward | blocks.*.ffn | 6 | 0 | 0 | 0.000 |
| forward | blocks.*.ffn.c_proj | 36 | 0 | 0 | 0.000 |
| forward | head | 6 | 0 | 0 | 0.000 |

| phase | component | module | op | out | in | cast | count | out elements |
|---|---|---|---|---|---|---|---|---|
| after_backward | <outside> |  | aten.mul.Tensor | float32 | float32 |  | 43 | 81345335 |
| after_backward | <outside> |  | aten._to_copy.default | float32 | bfloat16 | up | 12 | 80871424 |
| after_backward | <outside> |  | aten.stack.default | float32 | float32 |  | 13 | 40593741 |
| after_backward | <outside> |  | aten.pow.Tensor_Scalar | float32 | float32 |  | 12 | 40593664 |
| after_backward | <outside> |  | aten._foreach_lerp.Scalar | float32 | float32 |  | 6 | 36438016 |
| after_backward | <outside> |  | aten.clamp_min.default | float32 | float32 |  | 24 | 303414 |
| after_backward | <outside> |  | aten.mean.dim | float32 | float32 |  | 6 | 157952 |
| after_backward | <outside> |  | aten.lerp_.Scalar | float32 | float32 |  | 6 | 157952 |
| after_backward | <outside> |  | aten.rsqrt.default | float32 | float32 |  | 6 | 157952 |
| after_backward | <outside> |  | aten.linalg_vector_norm.default | float32 | float32 |  | 19 | 145463 |
| after_backward | <outside> |  | aten.div.Tensor | float32 | float32 |  | 18 | 145462 |
| after_backward | <outside> |  | aten._foreach_div.Scalar | float32 | float32 |  | 2 | 512 |
| after_backward | <outside> |  | aten._foreach_mul.List | float32 | float32 |  | 1 | 256 |
| after_backward | <outside> |  | aten.sum.dim_IntList | float32 | float32 |  | 12 | 54 |
| after_backward | <outside> |  | aten.sqrt.default | float32 | float32 |  | 12 | 54 |
| after_backward | <outside> |  | aten.reciprocal.default | float32 | float32 |  | 7 | 28 |
| after_backward | <outside> |  | aten._foreach_norm.Scalar | float32 | float32 |  | 1 | 1 |
| after_backward | <outside> |  | aten.add.Tensor | float32 | float32 |  | 1 | 1 |
| after_backward | <outside> |  | aten.clamp.default | float32 | float32 |  | 1 | 1 |
| backward | <root> | GPT | aten.nll_loss_backward.default | float32 | float32 |  | 1 | 536870912 |
| backward | <root> | GPT | aten._log_softmax_backward_data.default | float32 | float32 |  | 1 | 536870912 |
| backward | <root> | GPT | aten._to_copy.default | float32 | bfloat16 | up | 12 | 100663296 |
| backward | <root> | GPT | aten._softmax.default | float32 | float32 |  | 12 | 100663296 |
| backward | <root> | GPT | aten.native_layer_norm.default | float32 | float32 |  | 24 | 25165824 |
| backward | <root> | GPT | aten.add.Tensor | float32 | bfloat16,float32 |  | 18 | 18874368 |
| backward | <root> | GPT | aten.add.Tensor | float32 | float32 |  | 7 | 7340032 |
| backward | <root> | GPT | aten.sub.Tensor | float32 | bfloat16,float32 |  | 6 | 6291456 |
| backward | <root> | GPT | aten.zeros_like.default | float32 | float32 |  | 1 | 1048576 |
| backward | <root> | GPT | aten.sum.dim_IntList | float32 | float32 |  | 1 | 65536 |
| backward | <outside> |  | aten.new_empty_strided.default | float32 | float32 |  | 6 | 6291456 |
| backward | <outside> |  | aten.copy_.default | float32 | float32 | same | 6 | 6291456 |
| backward | blocks.*.attn | GQAttention | aten._to_copy.default | float32 | bfloat16 | up | 6 | 50331648 |
| backward | blocks.*.attn | GQAttention | aten._softmax_backward_data.default | float32 | float32 |  | 6 | 50331648 |
| backward | blocks.*.attn.c_attn | Linear | aten._to_copy.default | float32 | bfloat16 | up | 18 | 7475712 |
| backward | blocks.*.attn.c_proj | Linear | aten._to_copy.default | float32 | bfloat16 | up | 12 | 394752 |
| backward | blocks.*.ffn.c_fc | Linear | aten._to_copy.default | float32 | bfloat16 | up | 18 | 7870464 |
| backward | blocks.*.ffn.c_proj | Linear | aten._to_copy.default | float32 | bfloat16 | up | 12 | 1574400 |
| backward | blocks.*.ln1 | LayerNorm | aten.native_layer_norm_backward.default | float32 | float32 |  | 6 | 6291456 |
| backward | blocks.*.ln1 | LayerNorm | aten.add.Tensor | float32 | float32 |  | 6 | 6291456 |
| backward | blocks.*.ln2 | LayerNorm | aten.native_layer_norm_backward.default | float32 | float32 |  | 6 | 6291456 |
| backward | head | Linear | aten._to_copy.default | float32 | bfloat16 | up | 2 | 34603008 |
| backward | ln_f | LayerNorm | aten.native_layer_norm_backward.default | float32 | float32 |  | 1 | 1048576 |
| backward | pos | Embedding | aten.embedding_dense_backward.default | float32 | float32 |  | 1 | 65536 |
| backward | tok | KE2Embedding | aten._embedding_bag_backward.default | float32 | float32 |  | 1 | 2097152 |
| backward | tok | KE2Embedding | aten.add.Tensor | float32 | float32 |  | 1 | 2097152 |
| backward | tok | KE2Embedding | aten.new_empty_strided.default | float32 | float32 |  | 1 | 2097152 |
| backward | tok | KE2Embedding | aten.copy_.default | float32 | float32 | same | 1 | 2097152 |
| backward | tok | KE2Embedding | aten.mul.Tensor | float32 | float32 |  | 1 | 1048576 |
| backward | tok | KE2Embedding | aten.sum.dim_IntList | float32 | float32 |  | 1 | 256 |
| forward | <root> | GPT | aten._to_copy.default | float32 | bfloat16 | up | 1 | 536870912 |
| forward | <root> | GPT | aten._log_softmax.default | float32 | float32 |  | 1 | 536870912 |
| forward | <root> | GPT | aten.add.Tensor | float32 | bfloat16,float32 |  | 12 | 12582912 |
| forward | <root> | GPT | aten.add.Tensor | float32 | float32 |  | 1 | 1048576 |
| forward | <root> | GPT | aten.nll_loss_forward.default | float32 | float32 |  | 1 | 1 |
| forward | <outside> |  | aten.ones_like.default | float32 | float32 |  | 1 | 1 |
| forward | blocks.*.attn | GQAttention | aten._to_copy.default | float32 | bfloat16 | up | 6 | 50331648 |
| forward | blocks.*.attn | GQAttention | aten._softmax.default | float32 | float32 |  | 6 | 50331648 |
| forward | blocks.*.ln1 | LayerNorm | aten.native_layer_norm.default | float32 | float32 |  | 6 | 6291456 |
| forward | blocks.*.ln2 | LayerNorm | aten.native_layer_norm.default | float32 | float32 |  | 6 | 6291456 |
| forward | ln_f | LayerNorm | aten.native_layer_norm.default | float32 | float32 |  | 1 | 1048576 |
| forward | pos | Embedding | aten.embedding.default | float32 | float32 |  | 1 | 65536 |
| forward | tok | KE2Embedding | aten.mul.Tensor | float32 | float32 |  | 2 | 1179648 |
| forward | tok | KE2Embedding | aten._embedding_bag.default | float32 | float32 |  | 1 | 1048576 |
| forward | tok | KE2Embedding | aten.add.Tensor | float32 | float32 |  | 1 | 1048576 |
| forward | tok | KE2Embedding | aten._to_copy.default | float32 |  |  | 1 | 131072 |
| forward | tok | KE2Embedding | aten.index_select.default | float32 | float32 |  | 2 | 8192 |
| forward | tok | KE2Embedding | aten.sum.dim_IntList | float32 | float32 |  | 1 | 256 |
| forward | tok | KE2Embedding | aten.sub.Tensor | float32 | float32 |  | 1 | 33 |

| param dtype | grad dtype | tensors | elements |
|---|---|---|---|
| float32 | float32 | 77 | 40456192 |

| optimizer | state | param dtype | state dtype | tensors | elements |
|---|---|---|---|---|---|
| 0:MuonAdamW | exp_avg | float32 | float32 | 50 | 20480 |
| 0:MuonAdamW | exp_avg_sq | float32 | float32 | 50 | 20480 |
| 0:MuonAdamW | momentum_buffer | float32 | float32 | 27 | 40435712 |
| 0:MuonAdamW | second_momentum_buffer | float32 | float32 | 27 | 157952 |

## profile per component (one step)

| phase | component | ms | share |
|---|---|---|---|
| backward | <root> | 67.356 | 0.391 |
| forward | <root> | 41.389 | 0.240 |
| after_backward | <outside> | 28.793 | 0.167 |
| backward | head | 10.539 | 0.061 |
| backward | blocks.*.attn | 8.444 | 0.049 |
| forward | head | 6.340 | 0.037 |
| forward | blocks.*.attn | 3.384 | 0.020 |
| backward | blocks.*.ffn.c_fc | 0.705 | 0.004 |
| backward | blocks.*.ffn.c_proj | 0.606 | 0.004 |
| backward | blocks.*.attn.c_attn | 0.601 | 0.003 |
| forward | tok | 0.471 | 0.003 |
| backward | blocks.*.ln1 | 0.404 | 0.002 |
| backward | tok | 0.363 | 0.002 |
| backward | blocks.*.ln2 | 0.312 | 0.002 |
| backward | blocks.*.attn.c_proj | 0.310 | 0.002 |
| backward | blocks.*.ffn | 0.305 | 0.002 |
| forward | blocks.*.ffn.c_fc | 0.304 | 0.002 |
| forward | blocks.*.ffn.c_proj | 0.302 | 0.002 |
| backward | <outside> | 0.266 | 0.002 |
| forward | blocks.*.attn.c_attn | 0.240 | 0.001 |
| forward | blocks.*.ffn | 0.202 | 0.001 |
| forward | blocks.*.attn.c_proj | 0.117 | 0.001 |
| forward | blocks.*.ln2 | 0.110 | 0.001 |
| forward | blocks.*.ln1 | 0.106 | 0.001 |
| backward | ln_f | 0.081 | 0.000 |
| forward | ln_f | 0.018 | 0.000 |
| forward | <outside> | 0.014 | 0.000 |
| backward | pos | 0.008 | 0.000 |
| forward | pos | 0.005 | 0.000 |
