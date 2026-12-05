# dtype audit: v4

```
{"target": "v4", "config": "configs/v4_baseline_1b.yaml", "overrides": ["model.ce_impl=kas_v10"], "ce_impl": "kas_v10", "head": "kas_v2", "shape": {"hidden_size": 1024, "num_layers": 8, "num_deltanet_layers": 6, "num_gsa_layers": 2, "delta_v_heads": 8, "delta_head_dim": 128, "delta_gate_dim": 96, "gsa_num_heads": 4, "gsa_head_dim": 256, "shared_expert_intermediate_size": 512}, "batch": 2, "seq": 2048, "device_type": "cuda", "provenance": {"v4_repo": "https://github.com/The-School-of-AI/LLM", "v4_commit": "2c18402e6394de37b7d6b1a1655c7ca878ad377f", "v4_model_file": "lightninglm/models/recurrence_model_1b_non_rev.py", "v4_model_sha256": "cfc4d841b01a356f75059ab8f5309a9ee13ea63b512c8bbe743a626549ed5581"}, "torch": "2.14.1+cu130", "python": "3.12.16", "cuda": "13.0", "gpu_memory_GiB": 22, "git_sha": "5b6d7f77d2c9deeb9d1a13ad500bd56a052b3670", "git_dirty": true}
```

## fp32 islands per component

compute dtype: bfloat16

| phase | component | ops | fp32 ops | fp32 out elements | share of out elements |
|---|---|---|---|---|---|
| after_backward | <outside> | 720 | 343 | 202758865 | 0.497 |
| backward | body.layers.*.attn_block.sublayer | 906 | 166 | 388072240 | 0.168 |
| backward | <root> | 99 | 32 | 89721029 | 0.034 |
| backward | body.mtp_block.attn | 18 | 5 | 16793600 | 0.235 |
| backward | body.layers.*.mlp_block.coeffs.rms | 56 | 16 | 1933312 | 0.005 |
| backward | body.layers.*.attn_block.coeffs.rms | 56 | 16 | 1933312 | 0.005 |
| backward | body.layers.*.mlp_block.coeffs | 320 | 8 | 524288 | 0.002 |
| backward | body.layers.*.attn_block.coeffs | 320 | 8 | 524288 | 0.002 |
| backward | body.layers.*.mlp_block.norm | 56 | 16 | 483328 | 0.005 |
| backward | body.layers.*.attn_block.norm | 56 | 16 | 483328 | 0.005 |
| backward | body.mtp_block.mlp_block.coeffs.rms | 7 | 2 | 241664 | 0.005 |
| backward | body.mtp_block.attn_block.coeffs.rms | 7 | 2 | 241664 | 0.005 |
| backward | body.norm | 14 | 4 | 120832 | 0.005 |
| backward | body.mtp_block.mlp_block.coeffs | 40 | 1 | 65536 | 0.002 |
| backward | body.mtp_block.attn_block.coeffs | 40 | 1 | 65536 | 0.002 |
| backward | body.mtp_block.mlp_block.norm | 7 | 2 | 60416 | 0.005 |
| backward | body.mtp_block.attn_block.norm | 7 | 2 | 60416 | 0.005 |
| backward | body.mtp_block | 15 | 0 | 0 | 0.000 |
| backward | body.mtp_block.mlp_block | 27 | 0 | 0 | 0.000 |
| backward | body.mtp_block.mlp.mlp.mlp.down_proj | 9 | 0 | 0 | 0.000 |
| backward | body.mtp_block.mlp.mlp.mlp | 3 | 0 | 0 | 0.000 |
| backward | body.mtp_block.mlp.mlp.mlp.up_proj | 9 | 0 | 0 | 0.000 |
| backward | body.mtp_block.mlp.mlp.mlp.gate_proj | 10 | 0 | 0 | 0.000 |
| backward | body.mtp_block.mlp_block.coeffs.phi_res | 9 | 0 | 0 | 0.000 |
| backward | body.mtp_block.mlp_block.coeffs.phi_post | 10 | 0 | 0 | 0.000 |
| backward | body.mtp_block.mlp_block.coeffs.phi_pre | 10 | 0 | 0 | 0.000 |
| backward | body.mtp_block.attn_block | 27 | 0 | 0 | 0.000 |
| backward | body.mtp_block.attn.o_proj | 9 | 0 | 0 | 0.000 |
| backward | body.mtp_block.attn.W_go | 9 | 0 | 0 | 0.000 |
| backward | body.mtp_block.attn.W_gv | 10 | 0 | 0 | 0.000 |
| backward | body.mtp_block.attn.W_v | 10 | 0 | 0 | 0.000 |
| backward | body.mtp_block.attn.W_k | 10 | 0 | 0 | 0.000 |
| backward | body.mtp_block.attn.W_q | 10 | 0 | 0 | 0.000 |
| backward | body.mtp_block.attn_block.coeffs.phi_res | 9 | 0 | 0 | 0.000 |
| backward | body.mtp_block.attn_block.coeffs.phi_post | 10 | 0 | 0 | 0.000 |
| backward | body.mtp_block.attn_block.coeffs.phi_pre | 10 | 0 | 0 | 0.000 |
| backward | body.mtp_block.fusion_proj | 9 | 0 | 0 | 0.000 |
| backward | body | 17 | 0 | 0 | 0.000 |
| backward | body.layers.*.mlp_block | 216 | 0 | 0 | 0.000 |
| backward | body.layers.*.mlp_block.sublayer.mlp.mlp.down_proj | 72 | 0 | 0 | 0.000 |
| backward | body.layers.*.mlp_block.sublayer.mlp.mlp | 24 | 0 | 0 | 0.000 |
| backward | body.layers.*.mlp_block.sublayer.mlp.mlp.up_proj | 72 | 0 | 0 | 0.000 |
| backward | body.layers.*.mlp_block.sublayer.mlp.mlp.gate_proj | 80 | 0 | 0 | 0.000 |
| backward | body.layers.*.mlp_block.coeffs.phi_res | 72 | 0 | 0 | 0.000 |
| backward | body.layers.*.mlp_block.coeffs.phi_post | 80 | 0 | 0 | 0.000 |
| backward | body.layers.*.mlp_block.coeffs.phi_pre | 80 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block | 216 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.o_proj | 72 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.W_go | 18 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.W_gv | 20 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.W_v | 20 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.W_k | 20 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.W_q | 20 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.coeffs.phi_res | 72 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.coeffs.phi_post | 80 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.coeffs.phi_pre | 80 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.v_conv1d.activation | 6 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.v_conv1d | 18 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.v_conv1d.conv | 18 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.k_conv1d.activation | 6 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.k_conv1d | 18 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.k_conv1d.conv | 18 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.q_conv1d.activation | 6 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.q_conv1d | 18 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.q_conv1d.conv | 18 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.g_proj | 54 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.v_proj | 66 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.k_proj | 66 | 0 | 0 | 0.000 |
| backward | body.layers.*.attn_block.sublayer.q_proj | 66 | 0 | 0 | 0.000 |
| backward | body.token_embed | 2 | 0 | 0 | 0.000 |
| forward | <root> | 76 | 46 | 97239053 | 0.391 |
| forward | body.layers.*.attn_block.sublayer | 594 | 38 | 46612480 | 0.038 |
| forward | body.mtp_block.attn | 36 | 10 | 16818176 | 0.167 |
| forward | body | 51 | 10 | 2756608 | 0.036 |
| forward | body.layers.*.attn_block.coeffs | 176 | 24 | 786432 | 0.006 |
| forward | body.layers.*.mlp_block.coeffs | 176 | 24 | 786432 | 0.006 |
| forward | body.mtp_block.attn_block.coeffs | 22 | 3 | 98304 | 0.006 |
| forward | body.mtp_block.mlp_block.coeffs | 22 | 3 | 98304 | 0.006 |
| forward | body.layers.*.attn_block.coeffs.rms | 32 | 8 | 32768 | 0.000 |
| forward | body.layers.*.attn_block.norm | 32 | 8 | 32768 | 0.000 |
| forward | body.layers.*.mlp_block.coeffs.rms | 32 | 8 | 32768 | 0.000 |
| forward | body.layers.*.mlp_block.norm | 32 | 8 | 32768 | 0.000 |
| forward | body.norm | 8 | 2 | 8192 | 0.000 |
| forward | body.mtp_block.attn_block.coeffs.rms | 4 | 1 | 4096 | 0.000 |
| forward | body.mtp_block.attn_block.norm | 4 | 1 | 4096 | 0.000 |
| forward | body.mtp_block.mlp_block.coeffs.rms | 4 | 1 | 4096 | 0.000 |
| forward | body.mtp_block.mlp_block.norm | 4 | 1 | 4096 | 0.000 |
| forward | <outside> | 1 | 1 | 1 | 1.000 |
| forward | body.token_embed | 1 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.coeffs.phi_pre | 32 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.coeffs.phi_post | 32 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.coeffs.phi_res | 32 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block | 80 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.q_proj | 24 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.k_proj | 24 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.v_proj | 24 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.g_proj | 24 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.q_conv1d | 18 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.q_conv1d.conv | 6 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.q_conv1d.activation | 6 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.k_conv1d | 18 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.k_conv1d.conv | 6 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.k_conv1d.activation | 6 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.v_conv1d | 18 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.v_conv1d.conv | 6 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.v_conv1d.activation | 6 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.o_proj | 32 | 0 | 0 | 0.000 |
| forward | body.layers.*.mlp_block.coeffs.phi_pre | 32 | 0 | 0 | 0.000 |
| forward | body.layers.*.mlp_block.coeffs.phi_post | 32 | 0 | 0 | 0.000 |
| forward | body.layers.*.mlp_block.coeffs.phi_res | 32 | 0 | 0 | 0.000 |
| forward | body.layers.*.mlp_block | 80 | 0 | 0 | 0.000 |
| forward | body.layers.*.mlp_block.sublayer.mlp.mlp.gate_proj | 32 | 0 | 0 | 0.000 |
| forward | body.layers.*.mlp_block.sublayer.mlp.mlp.up_proj | 32 | 0 | 0 | 0.000 |
| forward | body.layers.*.mlp_block.sublayer.mlp.mlp | 16 | 0 | 0 | 0.000 |
| forward | body.layers.*.mlp_block.sublayer.mlp.mlp.down_proj | 32 | 0 | 0 | 0.000 |
| forward | body.layers.*.mlp_block.sublayer | 8 | 0 | 0 | 0.000 |
| forward | body.layers.* | 8 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.W_Iq | 8 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.W_Ik | 8 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.W_Iw | 8 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.W_q | 8 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.W_k | 8 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.W_v | 8 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.W_gv | 8 | 0 | 0 | 0.000 |
| forward | body.layers.*.attn_block.sublayer.W_go | 8 | 0 | 0 | 0.000 |
| forward | body.mtp_block | 8 | 0 | 0 | 0.000 |
| forward | body.mtp_block.fusion_proj | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn_block.coeffs.phi_pre | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn_block.coeffs.phi_post | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn_block.coeffs.phi_res | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn_block | 10 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn.W_Iq | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn.W_Ik | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn.W_Iw | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn.W_q | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn.W_k | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn.W_v | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn.W_gv | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn.W_go | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.attn.o_proj | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.mlp_block.coeffs.phi_pre | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.mlp_block.coeffs.phi_post | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.mlp_block.coeffs.phi_res | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.mlp_block | 10 | 0 | 0 | 0.000 |
| forward | body.mtp_block.mlp.mlp.mlp.gate_proj | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.mlp.mlp.mlp.up_proj | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.mlp.mlp.mlp | 2 | 0 | 0 | 0.000 |
| forward | body.mtp_block.mlp.mlp.mlp.down_proj | 4 | 0 | 0 | 0.000 |
| forward | body.mtp_block.mlp | 1 | 0 | 0 | 0.000 |

| phase | component | module | op | out | in | cast | count | out elements |
|---|---|---|---|---|---|---|---|---|
| after_backward | <outside> |  | aten._to_copy.default | float32 | bfloat16 | up | 336 | 202758518 |
| after_backward | <outside> |  | aten.stack.default | float32 | float32 |  | 1 | 341 |
| after_backward | <outside> |  | aten._foreach_norm.Scalar | float32 | float32 |  | 1 | 1 |
| after_backward | <outside> |  | aten.linalg_vector_norm.default | float32 | float32 |  | 1 | 1 |
| after_backward | <outside> |  | aten.add.Tensor | float32 | float32 |  | 1 | 1 |
| after_backward | <outside> |  | aten.reciprocal.default | float32 | float32 |  | 1 | 1 |
| after_backward | <outside> |  | aten.mul.Tensor | float32 | float32 |  | 1 | 1 |
| after_backward | <outside> |  | aten.clamp.default | float32 | float32 |  | 1 | 1 |
| backward | <root> | V4KAS | aten._to_copy.default | float32 | bfloat16 | up | 3 | 16842752 |
| backward | <root> | V4KAS | aten.empty.memory_format | float32 |  |  | 4 | 15198208 |
| backward | <root> | V4KAS | aten.clone.default | float32 | float32 |  | 2 | 10485760 |
| backward | <root> | V4KAS | aten._unsafe_view.default | float32 | float32 |  | 2 | 10485760 |
| backward | <root> | V4KAS | aten.new_zeros.default | float32 | float32 |  | 2 | 8519680 |
| backward | <root> | V4KAS | aten.index_put.default | float32 | float32 |  | 2 | 8519680 |
| backward | <root> | V4KAS | aten.mul.Tensor | float32 | float32 |  | 2 | 8396800 |
| backward | <root> | V4KAS | aten.div.Tensor | float32 | float32 |  | 1 | 8388608 |
| backward | <root> | V4KAS | aten.bmm.default | float32 | float32 |  | 1 | 2097152 |
| backward | <root> | V4KAS | aten._to_copy.default | float64 | float32 | up | 2 | 262144 |
| backward | <root> | V4KAS | aten.index.Tensor | float64 | float64 |  | 3 | 131136 |
| backward | <root> | V4KAS | aten.cat.default | float64 | float64 |  | 1 | 131073 |
| backward | <root> | V4KAS | aten.mul.Tensor | float64 | float64 |  | 1 | 131072 |
| backward | <root> | V4KAS | aten.cumsum.default | float64 | float64 |  | 1 | 131072 |
| backward | <root> | V4KAS | aten.zeros.default | float64 |  |  | 1 | 33 |
| backward | <root> | V4KAS | aten.index_put_.default | float64 | float64 |  | 1 | 33 |
| backward | <root> | V4KAS | aten._to_copy.default | float32 | float64 | down | 1 | 33 |
| backward | <root> | V4KAS | aten.sub.Tensor | float64 | float64 |  | 1 | 32 |
| backward | <root> | V4KAS | aten.new_zeros.default | float64 | float64 |  | 1 | 1 |
| backward | body.layers.*.attn_block.coeffs | MHCCoeffs | aten.empty.memory_format | float32 |  |  | 8 | 524288 |
| backward | body.layers.*.attn_block.coeffs.rms | RMSNorm | aten.empty.memory_format | float32 |  |  | 8 | 1900544 |
| backward | body.layers.*.attn_block.coeffs.rms | RMSNorm | aten.sum.dim_IntList | float32 | float32 |  | 8 | 32768 |
| backward | body.layers.*.attn_block.norm | RMSNorm | aten.empty.memory_format | float32 |  |  | 8 | 475136 |
| backward | body.layers.*.attn_block.norm | RMSNorm | aten.sum.dim_IntList | float32 | float32 |  | 8 | 8192 |
| backward | body.layers.*.attn_block.sublayer | GatedDeltaNet | aten.mul.Tensor | float32 | bfloat16,float32 |  | 90 | 327548928 |
| backward | body.layers.*.attn_block.sublayer | GatedDeltaNet | aten.sub.Tensor | float32 | float32 |  | 6 | 25165824 |
| backward | body.layers.*.attn_block.sublayer | GatedSparseAttention | aten.zeros_like.default | float32 | bfloat16 |  | 4 | 16777216 |
| backward | body.layers.*.attn_block.sublayer | GatedSparseAttention | aten._to_copy.default | float32 | bfloat16 | up | 2 | 8388608 |
| backward | body.layers.*.attn_block.sublayer | GatedSparseAttention | aten.empty_like.default | float32 | bfloat16 |  | 2 | 8388608 |
| backward | body.layers.*.attn_block.sublayer | GatedDeltaNet | aten.sum.dim_IntList | float32 | float32 |  | 30 | 590640 |
| backward | body.layers.*.attn_block.sublayer | GatedDeltaNet | aten.empty.memory_format | float32 |  |  | 6 | 393216 |
| backward | body.layers.*.attn_block.sublayer | GatedDeltaNet | aten.empty_like.default | float32 | float32 |  | 12 | 393216 |
| backward | body.layers.*.attn_block.sublayer | GatedDeltaNet | aten.pow.Tensor_Scalar | float32 | float32 |  | 6 | 196608 |
| backward | body.layers.*.attn_block.sublayer | GatedDeltaNet | aten.add_.Tensor | float32 | float32 |  | 6 | 196608 |
| backward | body.layers.*.attn_block.sublayer | GatedSparseAttention | aten.empty.memory_format | float32 |  |  | 2 | 32768 |
| backward | body.layers.*.mlp_block.coeffs | MHCCoeffs | aten.empty.memory_format | float32 |  |  | 8 | 524288 |
| backward | body.layers.*.mlp_block.coeffs.rms | RMSNorm | aten.empty.memory_format | float32 |  |  | 8 | 1900544 |
| backward | body.layers.*.mlp_block.coeffs.rms | RMSNorm | aten.sum.dim_IntList | float32 | float32 |  | 8 | 32768 |
| backward | body.layers.*.mlp_block.norm | RMSNorm | aten.empty.memory_format | float32 |  |  | 8 | 475136 |
| backward | body.layers.*.mlp_block.norm | RMSNorm | aten.sum.dim_IntList | float32 | float32 |  | 8 | 8192 |
| backward | body.mtp_block.attn | GatedSparseAttention | aten.zeros_like.default | float32 | bfloat16 |  | 2 | 8388608 |
| backward | body.mtp_block.attn | GatedSparseAttention | aten._to_copy.default | float32 | bfloat16 | up | 1 | 4194304 |
| backward | body.mtp_block.attn | GatedSparseAttention | aten.empty_like.default | float32 | bfloat16 |  | 1 | 4194304 |
| backward | body.mtp_block.attn | GatedSparseAttention | aten.empty.memory_format | float32 |  |  | 1 | 16384 |
| backward | body.mtp_block.attn_block.coeffs | MHCCoeffs | aten.empty.memory_format | float32 |  |  | 1 | 65536 |
| backward | body.mtp_block.attn_block.coeffs.rms | RMSNorm | aten.empty.memory_format | float32 |  |  | 1 | 237568 |
| backward | body.mtp_block.attn_block.coeffs.rms | RMSNorm | aten.sum.dim_IntList | float32 | float32 |  | 1 | 4096 |
| backward | body.mtp_block.attn_block.norm | RMSNorm | aten.empty.memory_format | float32 |  |  | 1 | 59392 |
| backward | body.mtp_block.attn_block.norm | RMSNorm | aten.sum.dim_IntList | float32 | float32 |  | 1 | 1024 |
| backward | body.mtp_block.mlp_block.coeffs | MHCCoeffs | aten.empty.memory_format | float32 |  |  | 1 | 65536 |
| backward | body.mtp_block.mlp_block.coeffs.rms | RMSNorm | aten.empty.memory_format | float32 |  |  | 1 | 237568 |
| backward | body.mtp_block.mlp_block.coeffs.rms | RMSNorm | aten.sum.dim_IntList | float32 | float32 |  | 1 | 4096 |
| backward | body.mtp_block.mlp_block.norm | RMSNorm | aten.empty.memory_format | float32 |  |  | 1 | 59392 |
| backward | body.mtp_block.mlp_block.norm | RMSNorm | aten.sum.dim_IntList | float32 | float32 |  | 1 | 1024 |
| backward | body.norm | RMSNorm | aten.empty.memory_format | float32 |  |  | 2 | 118784 |
| backward | body.norm | RMSNorm | aten.sum.dim_IntList | float32 | float32 |  | 2 | 2048 |
| forward | <root> | V4KAS | aten.mul.Tensor | float32 | float32 |  | 8 | 16924674 |
| forward | <root> | V4KAS | aten.clone.default | float32 | float32 |  | 2 | 10485760 |
| forward | <root> | V4KAS | aten._unsafe_view.default | float32 | float32 |  | 2 | 10485760 |
| forward | <root> | V4KAS | aten.index.Tensor | float32 | float32 |  | 3 | 8650752 |
| forward | <root> | V4KAS | aten.sub.Tensor | float32 | float32 |  | 2 | 8396800 |
| forward | <root> | V4KAS | aten.bmm.default | float32 | float32 |  | 1 | 8388608 |
| forward | <root> | V4KAS | aten.div.Tensor | float32 | float32 |  | 1 | 8388608 |
| forward | <root> | V4KAS | aten.empty.memory_format | float32 |  |  | 1 | 8388608 |
| forward | <root> | V4KAS | aten.empty_like.default | float32 | float32 |  | 1 | 8388608 |
| forward | <root> | V4KAS | aten.exp.default | float32 | float32 |  | 1 | 8388608 |
| forward | <root> | V4KAS | aten._to_copy.default | float32 |  |  | 5 | 139266 |
| forward | <root> | V4KAS | aten.rand.generator | float32 |  |  | 1 | 131072 |
| forward | <root> | V4KAS | aten._to_copy.default | float32 | float64 | down | 1 | 16384 |
| forward | <root> | V4KAS | aten.where.self | float32 | float32 |  | 2 | 16384 |
| forward | <root> | V4KAS | aten.add.Tensor | float32 | float32 |  | 2 | 8193 |
| forward | <root> | V4KAS | aten.cat.default | float32 | float32 |  | 1 | 8192 |
| forward | <root> | V4KAS | aten.zeros.default | float32 |  |  | 1 | 8192 |
| forward | <root> | V4KAS | aten.max.dim | float32 | float32 |  | 1 | 8192 |
| forward | <root> | V4KAS | aten.sum.dim_IntList | float32 | float32 |  | 1 | 8192 |
| forward | <root> | V4KAS | aten.log.default | float32 | float32 |  | 1 | 8192 |
| forward | <root> | V4KAS | aten.sum.default | float32 | float32 |  | 3 | 3 |
| forward | <root> | V4KAS | aten.reciprocal.default | float32 | float32 |  | 2 | 2 |
| forward | <root> | V4KAS | aten.scalar_tensor.default | float32 |  |  | 2 | 2 |
| forward | <root> | V4KAS | aten._to_copy.default | float32 | bfloat16 | up | 1 | 1 |
| forward | <outside> |  | aten.ones_like.default | float32 | float32 |  | 1 | 1 |
| forward | body | Model1B | aten.clone.default | float32 | float32 |  | 2 | 786432 |
| forward | body | Model1B | aten.cos.default | float32 | float32 |  | 2 | 786432 |
| forward | body | Model1B | aten.sin.default | float32 | float32 |  | 2 | 786432 |
| forward | body | Model1B | aten.mul.Tensor | float32 | bfloat16,float32 |  | 2 | 393216 |
| forward | body | Model1B | aten._to_copy.default | float32 |  |  | 2 | 4096 |
| forward | body.layers.*.attn_block.coeffs | MHCCoeffs | aten.empty.memory_format | float32 |  |  | 24 | 786432 |
| forward | body.layers.*.attn_block.coeffs.rms | RMSNorm | aten.empty.memory_format | float32 |  |  | 8 | 32768 |
| forward | body.layers.*.attn_block.norm | RMSNorm | aten.empty.memory_format | float32 |  |  | 8 | 32768 |
| forward | body.layers.*.attn_block.sublayer | GatedSparseAttention | aten.empty.memory_format | float32 |  |  | 8 | 25206784 |
| forward | body.layers.*.attn_block.sublayer | GatedDeltaNet | aten.empty.memory_format | float32 |  |  | 12 | 12779520 |
| forward | body.layers.*.attn_block.sublayer | GatedSparseAttention | aten._to_copy.default | float32 | bfloat16 | up | 2 | 8388608 |
| forward | body.layers.*.attn_block.sublayer | GatedDeltaNet | aten.empty_like.default | float32 | bfloat16 |  | 6 | 196608 |
| forward | body.layers.*.attn_block.sublayer | GatedSparseAttention | aten.copy_.default | float32 | bfloat16,float32 | up | 2 | 8192 |
| forward | body.layers.*.attn_block.sublayer | GatedSparseAttention | aten.mul.Tensor | float32 | float32 |  | 2 | 8192 |
| forward | body.layers.*.attn_block.sublayer | GatedSparseAttention | aten.div.Tensor | float32 | bfloat16,float32 |  | 2 | 8192 |
| forward | body.layers.*.attn_block.sublayer | GatedSparseAttention | aten.floor.default | float32 | float32 |  | 2 | 8192 |
| forward | body.layers.*.attn_block.sublayer | GatedSparseAttention | aten.clamp.default | float32 | float32 |  | 2 | 8192 |
| forward | body.layers.*.mlp_block.coeffs | MHCCoeffs | aten.empty.memory_format | float32 |  |  | 24 | 786432 |
| forward | body.layers.*.mlp_block.coeffs.rms | RMSNorm | aten.empty.memory_format | float32 |  |  | 8 | 32768 |
| forward | body.layers.*.mlp_block.norm | RMSNorm | aten.empty.memory_format | float32 |  |  | 8 | 32768 |
| forward | body.mtp_block.attn | GatedSparseAttention | aten.empty.memory_format | float32 |  |  | 4 | 12603392 |
| forward | body.mtp_block.attn | GatedSparseAttention | aten._to_copy.default | float32 | bfloat16 | up | 1 | 4194304 |
| forward | body.mtp_block.attn | GatedSparseAttention | aten.copy_.default | float32 | bfloat16,float32 | up | 1 | 4096 |
| forward | body.mtp_block.attn | GatedSparseAttention | aten.mul.Tensor | float32 | float32 |  | 1 | 4096 |
| forward | body.mtp_block.attn | GatedSparseAttention | aten.div.Tensor | float32 | bfloat16,float32 |  | 1 | 4096 |
| forward | body.mtp_block.attn | GatedSparseAttention | aten.floor.default | float32 | float32 |  | 1 | 4096 |
| forward | body.mtp_block.attn | GatedSparseAttention | aten.clamp.default | float32 | float32 |  | 1 | 4096 |
| forward | body.mtp_block.attn_block.coeffs | MHCCoeffs | aten.empty.memory_format | float32 |  |  | 3 | 98304 |
| forward | body.mtp_block.attn_block.coeffs.rms | RMSNorm | aten.empty.memory_format | float32 |  |  | 1 | 4096 |
| forward | body.mtp_block.attn_block.norm | RMSNorm | aten.empty.memory_format | float32 |  |  | 1 | 4096 |
| forward | body.mtp_block.mlp_block.coeffs | MHCCoeffs | aten.empty.memory_format | float32 |  |  | 3 | 98304 |
| forward | body.mtp_block.mlp_block.coeffs.rms | RMSNorm | aten.empty.memory_format | float32 |  |  | 1 | 4096 |
| forward | body.mtp_block.mlp_block.norm | RMSNorm | aten.empty.memory_format | float32 |  |  | 1 | 4096 |
| forward | body.norm | RMSNorm | aten.empty.memory_format | float32 |  |  | 2 | 8192 |

| param dtype | grad dtype | tensors | elements |
|---|---|---|---|
| bfloat16 | bfloat16 | 336 | 202758518 |
| bfloat16 | none | 41 | 2079854 |
| float32 | float32 | 5 | 10682401 |

| optimizer | state | param dtype | state dtype | tensors | elements |
|---|---|---|---|---|---|
| 0:AdamW | exp_avg | float32 | float32 | 287 | 213440865 |
| 0:AdamW | exp_avg_sq | float32 | float32 | 287 | 213440865 |
| MasterAdamW | master_weight | bfloat16 | float32 | 377 | 204838372 |
| MasterAdamW | master_weight | float32 | float32 | 5 | 10682401 |

## profile per component (one step)

| phase | component | ms | share |
|---|---|---|---|
| backward | node:_KASCEBackward | 54.965 | 0.147 |
| after_backward | <outside> | 47.222 | 0.126 |
| backward | body.layers.*.attn_block.sublayer | 37.409 | 0.100 |
| backward | body.layers.*.mlp_block | 22.252 | 0.059 |
| backward | body.layers.*.attn_block | 22.093 | 0.059 |
| forward | body.layers.*.attn_block.sublayer | 18.501 | 0.049 |
| backward | <root> | 15.915 | 0.043 |
| forward | <root> | 13.160 | 0.035 |
| backward | node:TritonSparseAttnFnV2Backward | 9.662 | 0.026 |
| backward | node:LigerRMSNormFunctionBackward | 8.715 | 0.023 |
| backward | node:ChunkGatedDeltaRuleFunctionBackward | 7.678 | 0.021 |
| backward | body.mtp_block.attn | 7.223 | 0.019 |
| backward | body.layers.*.mlp_block.coeffs.phi_pre | 5.190 | 0.014 |
| backward | body.layers.*.attn_block.coeffs.phi_pre | 5.189 | 0.014 |
| backward | body.layers.*.attn_block.coeffs.phi_post | 5.132 | 0.014 |
| backward | body.layers.*.mlp_block.coeffs.phi_post | 5.105 | 0.014 |
| forward | body.mtp_block.attn | 4.374 | 0.012 |
| forward | body.layers.*.mlp_block | 3.717 | 0.010 |
| backward | body.layers.*.mlp_block.coeffs | 3.657 | 0.010 |
| backward | body.layers.*.attn_block.coeffs | 3.641 | 0.010 |
| forward | body.layers.*.attn_block | 3.546 | 0.009 |
| backward | body.mtp_block.attn_block | 3.162 | 0.008 |
| backward | body.mtp_block.mlp_block | 3.111 | 0.008 |
| backward | body.layers.*.attn_block.sublayer.v_proj | 2.298 | 0.006 |
| backward | body.layers.*.attn_block.sublayer.q_proj | 2.075 | 0.006 |
| backward | body.layers.*.attn_block.sublayer.k_proj | 2.069 | 0.006 |
| backward | body.layers.*.attn_block.sublayer.o_proj | 1.867 | 0.005 |
| backward | body.layers.*.mlp_block.coeffs.phi_res | 1.846 | 0.005 |
| backward | body.layers.*.attn_block.coeffs.phi_res | 1.832 | 0.005 |
| backward | body.layers.*.attn_block.sublayer.v_conv1d.conv | 1.745 | 0.005 |
| backward | body.layers.*.attn_block.sublayer.q_conv1d.conv | 1.741 | 0.005 |
| backward | body.layers.*.attn_block.sublayer.k_conv1d.conv | 1.736 | 0.005 |
| forward | body.layers.*.mlp_block.coeffs.rms | 1.505 | 0.004 |
| forward | body.layers.*.attn_block.sublayer.q_conv1d.conv | 1.481 | 0.004 |
| backward | body.layers.*.attn_block.sublayer.g_proj | 1.478 | 0.004 |
| forward | body.layers.*.attn_block.coeffs.rms | 1.467 | 0.004 |
| forward | body.layers.*.attn_block.sublayer.k_conv1d.conv | 1.453 | 0.004 |
| forward | body.layers.*.attn_block.sublayer.v_conv1d.conv | 1.449 | 0.004 |
| backward | body.layers.*.mlp_block.sublayer.mlp.mlp.gate_proj | 1.414 | 0.004 |
| backward | body.token_embed | 1.303 | 0.003 |
