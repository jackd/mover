# Phase 6A — Verbatim Production MAX GPU Kernel Opportunity Matrix

- **Target architecture:** `sm_80`
- **Mojo/MAX toolchain:** `Mojo 1.3.0 (421b1046)`
- **Kernel families scanned:** `5`
- **Total NVPTX `.nvptx.ll` kernels emitted:** `107`
- **Total `-O3` `.ptx` kernels scanned:** `107`
- **Total PTX instructions scanned:** `100,175`

## 1. Family-Level PTX Opportunity Summary

| Family | Harness | Kernels (PTX) | Total PTX Insns | `div/rem` (`s64`) | `b8` ld/st | `v4` ld/st | NaN Guards | Branches | Barriers | Shared Ops | Sidecar Suggests |
| :--- | :--- | :---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| Paged/Ragged KV-Cache & FlashAttention | `01_kv_cache_flash_attention.mojo` | 13 | 13,669 | 100 (31) | 264 | 49 | 5 | 408 | 33 | 115 | 0 |
| MoE Top-K Routing, Token Permutation & Gather | `02_moe_routing_gather.mojo` | 51 | 54,626 | 92 (20) | 0 | 317 | 285 | 3344 | 585 | 4845 | 7 |
| Quantized Dequantization & Group-Wise MatMul | `03_quant_dequant_matmul.mojo` | 11 | 20,003 | 30 (10) | 69 | 273 | 196 | 390 | 28 | 1136 | 10 |
| Production RMSNorm & Softmax | `04_rmsnorm_softmax.mojo` | 27 | 7,816 | 35 (9) | 0 | 171 | 12 | 279 | 64 | 104 | 5 |
| Production RoPE & Fused QK-Norm-RoPE | `05_rope.mojo` | 5 | 4,061 | 0 (0) | 768 | 2 | 0 | 84 | 0 | 0 | 1 |

## 2. Top Ranked Phase 6C Optimization & Verification Targets

| Rank | Family | Kernel | Score | `div/rem` (`s64`) | `b8` ld/st | `v4` ld/st | NaN Guards | Shared/Bar | Suggests | Rationale |
| :---: | :--- | :--- | ---: | :---: | :---: | :---: | ---: | :---: | :---: | :--- |
| 1 | Production RoPE & Fused QK-Norm-RoPE | `rope_r3_w8_b256_gs_True_c58ea312` | 965.2 | 0 (0) | 192 | 0 | 0 | 0/0 | 0 | 192 `b8` loads + 0 `b8` stores (alignment/vector-widening candidate) |
| 2 | Paged/Ragged KV-Cache & FlashAttention | `kv_cache_gather_rows_ragged_r3_w8_b256_gs_Tru...` | 837.2 | 20 (10) | 130 | 4 | 0 | 0/0 | 0 | 10 `div.s64` + 0 `rem.s64` (non-negative index contracts -> shift/udiv); 0 `b8` loads + 130 `b8` stores (alignment/vector-widening candidate) |
| 3 | Quantized Dequantization & Group-Wise MatMul | `scaled_fp8_quant_r2_w8_b256_gs_True_4134353d` | 415.0 | 10 (5) | 33 | 4 | 65 | 0/0 | 3 | 5 `div.s64` + 0 `rem.s64` (non-negative index contracts -> shift/udiv); 0 `b8` loads + 33 `b8` stores (alignment/vector-widening candidate); 65 NaN/inf-guard `setp`/`testp`/`min.NaN`/`max.NaN` ops (`requires_isfinite` -> `nnan`/`ninf`); 3 direct `mover suggest` contract recommendation(s) |
| 4 | MoE Top-K Routing, Token Permutation & Gather | `split_partial_topk_float32_c082d225` | 215.0 | 1 (0) | 0 | 15 | 61 | 540/24 | 0 | 1 integer div/rem ops (strength-reduction candidate); 61 NaN/inf-guard `setp`/`testp`/`min.NaN`/`max.NaN` ops (`requires_isfinite` -> `nnan`/`ninf`); 540 shared-mem ops + 24 barriers (bank-conflict/race-freedom surface) |
| 5 | Production RMSNorm & Softmax | `softmax_split_partial_bfloat16_float32_4_a82f...` | 66.8 | 6 (2) | 0 | 1 | 3 | 8/6 | 0 | 2 `div.s64` + 0 `rem.s64` (non-negative index contracts -> shift/udiv); 3 NaN/inf-guard `setp`/`testp`/`min.NaN`/`max.NaN` ops (`requires_isfinite` -> `nnan`/`ninf`); 8 shared-mem ops + 6 barriers (bank-conflict/race-freedom surface) |

## 3. Per-Family Top Kernels & `mover suggest` Findings

### Paged/Ragged KV-Cache & FlashAttention (`01_kv_cache_flash_attention.mojo`)
- **MAX modules:** `nn.attention.gpu.mha.flash_attention`, `nn.kv_cache_gather.kv_cache_gather_rows_ragged`, `kv_cache.types.PagedKVCacheCollection`
- **Serving shape:** bfloat16, nqh=32, nkvh=8/1, head_dim=128, page_size=128/16
- **Sidecars:** 13/13 verified `nvptx64-nvidia-cuda` `.nvptx.ll`, 13 `-O3` `.ptx`

| Kernel | PTX Insns | Score | `div/rem` | `b8` ld/st | `v4` ld/st | NaN | Shared/Bar | Suggests |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `kv_cache_gather_rows_ragged_r3_w8_b256_gs_True_8f7f4e9d` | 3,001 | 837.2 | 20 | 130 | 4 | 0 | 0/0 | 0 |
| `kv_cache_gather_rows_ragged_r3_w8_b256_gs_True_7533d3ff` | 2,874 | 712.2 | 10 | 130 | 4 | 0 | 0/0 | 0 |
| `kv_cache_gather_rows_ragged_r3_w8_b256_gs_False_964ccfea` | 658 | 179.2 | 20 | 2 | 4 | 0 | 0/0 | 0 |
| `softmax_split_partial_float32_float32_1_ba312ea2` | 304 | 96.5 | 10 | 0 | 0 | 2 | 8/6 | 0 |
| `softmax_split_combine_float32_float32_1_e213e543` | 308 | 94.8 | 10 | 0 | 0 | 1 | 8/6 | 0 |

### MoE Top-K Routing, Token Permutation & Gather (`02_moe_routing_gather.mojo`)
- **MAX modules:** `nn.moe.moe_create_indices`, `nn.moe.moe_finalize`, `nn.topk_per_row.topk_per_row_gpu`, `nn.gather_scatter.gather`
- **Serving shape:** bfloat16/float32, hidden=4096, top_k=2, num_experts=8
- **Sidecars:** 51/51 verified `nvptx64-nvidia-cuda` `.nvptx.ll`, 51 `-O3` `.ptx`

| Kernel | PTX Insns | Score | `div/rem` | `b8` ld/st | `v4` ld/st | NaN | Shared/Bar | Suggests |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `split_partial_topk_float32_c082d225` | 2,616 | 215.0 | 1 | 0 | 15 | 61 | 540/24 | 0 |
| `streaming_topk_float32_82be332a` | 2,598 | 210.0 | 0 | 0 | 12 | 61 | 539/24 | 0 |
| `histsel_resident_topk_float32_0a84e950` | 2,603 | 185.5 | 0 | 0 | 2 | 0 | 314/63 | 3 |
| `histsel_topk_float32_f0a6ab56` | 2,698 | 176.5 | 0 | 0 | 14 | 0 | 272/55 | 3 |
| `histsel_resident_topk_bounded_float32_51fc47c9` | 2,635 | 161.8 | 0 | 0 | 2 | 0 | 314/63 | 0 |

### Quantized Dequantization & Group-Wise MatMul (`03_quant_dequant_matmul.mojo`)
- **MAX modules:** `quantization.qmatmul_gpu.matmul_gpu_qint4`, `linalg.fp8_quantization.quantize_static_scaled_fp8`, `linalg.mxfp4_dequant.dequant_mxfp4`
- **Serving shape:** bfloat16/uint8/fp8/mxfp4, hidden=4096, group_size=128
- **Sidecars:** 11/11 verified `nvptx64-nvidia-cuda` `.nvptx.ll`, 11 `-O3` `.ptx`

| Kernel | PTX Insns | Score | `div/rem` | `b8` ld/st | `v4` ld/st | NaN | Shared/Bar | Suggests |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `scaled_fp8_quant_r2_w8_b256_gs_True_4134353d` | 4,248 | 415.0 | 10 | 33 | 4 | 65 | 0/0 | 3 |
| `scaled_fp8_quant_r2_w8_b256_gs_True_b013174c` | 4,183 | 352.5 | 5 | 33 | 4 | 65 | 0/0 | 3 |
| `scaled_fp8_quant_r2_w8_b256_gs_False_ffd11d98` | 1,997 | 164.8 | 10 | 1 | 4 | 33 | 0/0 | 3 |
| `scaled_fp8_quant_r2_w8_b256_gs_False_5a83b638` | 1,937 | 93.2 | 5 | 1 | 4 | 33 | 0/0 | 0 |
| `multistage_qgemm_bfloat16_uint8_bfloat16_g128_91c79e96` | 1,267 | 33.8 | 0 | 0 | 64 | 0 | 268/5 | 0 |

### Production RMSNorm & Softmax (`04_rmsnorm_softmax.mojo`)
- **MAX modules:** `nn.normalization.rms_norm_gpu`, `nn.softmax._softmax_gpu`
- **Serving shape:** bfloat16, rows=128, cols=4096
- **Sidecars:** 27/27 verified `nvptx64-nvidia-cuda` `.nvptx.ll`, 27 `-O3` `.ptx`

| Kernel | PTX Insns | Score | `div/rem` | `b8` ld/st | `v4` ld/st | NaN | Shared/Bar | Suggests |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `softmax_split_partial_bfloat16_float32_4_a82f4f38` | 318 | 66.8 | 6 | 0 | 1 | 3 | 8/6 | 0 |
| `softmax_split_partial_bfloat16_float32_1_39e344c2` | 255 | 63.5 | 6 | 0 | 0 | 2 | 8/6 | 0 |
| `softmax_split_combine_bfloat16_float32_4_7953e3b2` | 315 | 62.8 | 6 | 0 | 1 | 1 | 8/6 | 0 |
| `softmax_split_combine_bfloat16_float32_1_36ce9315` | 256 | 61.8 | 6 | 0 | 0 | 1 | 8/6 | 0 |
| `softmax_temperature_bfloat16_float32_1_f3c8f1c3` | 231 | 43.5 | 2 | 0 | 0 | 2 | 8/6 | 4 |

### Production RoPE & Fused QK-Norm-RoPE (`05_rope.mojo`)
- **MAX modules:** `nn.rope.rope_ragged`, `nn.head_rms_norm_rope.qk_norm_rope_store`
- **Serving shape:** bfloat16/float32, n_q=32, n_kv=8, head_dim=128/64, page_size=128
- **Sidecars:** 5/5 verified `nvptx64-nvidia-cuda` `.nvptx.ll`, 5 `-O3` `.ptx`

| Kernel | PTX Insns | Score | `div/rem` | `b8` ld/st | `v4` ld/st | NaN | Shared/Bar | Suggests |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `rope_r3_w8_b256_gs_True_c58ea312` | 995 | 965.2 | 0 | 192 | 0 | 0 | 0/0 | 0 |
| `rope_r3_w8_b256_gs_True_b4bb1008` | 925 | 965.2 | 0 | 192 | 0 | 0 | 0/0 | 0 |
| `rope_r3_w8_b256_gs_False_49f460a1` | 944 | 964.2 | 0 | 192 | 0 | 0 | 0/0 | 0 |
| `rope_r3_w8_b256_gs_False_d2368baa` | 874 | 964.2 | 0 | 192 | 0 | 0 | 0/0 | 0 |
| `qk_norm_rope_store_q32_kv8_p0_f71b0881` | 323 | 5.0 | 0 | 0 | 2 | 0 | 0/0 | 1 |

## 4. IR, Prover & `opt-22` Friction Recorded for Phase 6B

1. **`opt22_f0x_hex_float_literal`** (`01_kv_cache_flash_attention.mojo`): Mojo's bundled LLVM emits LLVM 23 `f0x<8-hex>` float literals rejected by `opt-22`/`llc-22`; examples: mha_bmm0_bfloat16_float32_True_8fdf3bb9 (1x f0x), mha_decoding_depth128_bfloat16_bfloat16_16x128x32_True_nqh32_nkv_78740244ecbb306c (17x f0x), mha_depth128_bfloat16_bfloat16_True_False_nqh32_nkvh8_89366704 (68x f0x), mha_splitk_reduce_bfloat16_bfloat16_29575348 (1x f0x)
2. **`opt22_bare_inf_literal`** (`01_kv_cache_flash_attention.mojo`): Modular LLVM emits bare `-inf`/`+inf` float literals rejected by `opt-22` until normalized; examples: mha_bmm0_bfloat16_float32_True_8fdf3bb9 (1x +/-inf), mha_decoding_depth128_bfloat16_bfloat16_16x128x32_True_nqh32_nkv_78740244ecbb306c (18x +/-inf), mha_depth128_bfloat16_bfloat16_True_False_nqh32_nkvh8_89366704 (72x +/-inf), mha_splitk_reduce_bfloat16_bfloat16_29575348 (1x +/-inf)
3. **`phase6b_ir_patterns_observed`** (`01_kv_cache_flash_attention.mojo`): Observed 2/13 kernels with bf16/fp16 bitcasts and 13/13 with `i128` vector/packed types.
4. **`sidecar_ir_exceeds_z3_size_budget`** (`01_kv_cache_flash_attention.mojo`): Skipped direct Z3 sidecar analysis for 2 kernel(s) exceeding 500,000 B unoptimized IR: mha_decoding_depth128_bfloat16_bfloat16_16x128x32_True_nqh32_nkvh8_5efe6205 (3,190,171 B), mha_depth128_bfloat16_bfloat16_True_False_nqh32_nkvh8_89366704 (6,029,967 B)
5. **`sidecar_z3_wall_timeout`** (`01_kv_cache_flash_attention.mojo` / `softmax_split_partial_float32_float32_1_ba312ea2`): Z3/suggest wall-clock timeout exceeded (8s)
6. **`sidecar_z3_wall_timeout`** (`01_kv_cache_flash_attention.mojo` / `softmax_split_combine_float32_float32_1_e213e543`): Z3/suggest wall-clock timeout exceeded (8s)
7. **`sidecar_z3_wall_timeout`** (`01_kv_cache_flash_attention.mojo` / `softmax_temperature_float32_float32_1_6a63d492`): Z3/suggest wall-clock timeout exceeded (8s)
8. **`cli_suggest_timeout`** (`01_kv_cache_flash_attention.mojo`): CLI `mover suggest` exceeded 25s on multi-kernel verbatim MAX harness.
9. **`cli_audit_timeout`** (`01_kv_cache_flash_attention.mojo`): CLI `mover audit` exceeded 25s on multi-kernel verbatim MAX harness.
10. **`opt22_bare_inf_literal`** (`02_moe_routing_gather.mojo`): Modular LLVM emits bare `-inf`/`+inf` float literals rejected by `opt-22` until normalized; examples: histsel_resident_topk_bounded_float32_2005c48b (2x +/-inf), histsel_resident_topk_bounded_float32_51fc47c9 (2x +/-inf), histsel_topk_bounded_float32_07660632 (2x +/-inf), histsel_topk_bounded_float32_9542dc11 (2x +/-inf)
11. **`phase6b_ir_patterns_observed`** (`02_moe_routing_gather.mojo`): Observed 0/51 kernels with bf16/fp16 bitcasts and 51/51 with `i128` vector/packed types.
12. **`sidecar_ir_exceeds_z3_size_budget`** (`02_moe_routing_gather.mojo`): Skipped direct Z3 sidecar analysis for 11 kernel(s) exceeding 500,000 B unoptimized IR: split_partial_topk_float32_c082d225 (571,111 B), streaming_topk_float32_82be332a (567,256 B), histsel_resident_topk_bounded_float32_51fc47c9 (502,128 B), histsel_topk_bounded_float32_9542dc11 (535,259 B)
13. **`cli_suggest_timeout`** (`02_moe_routing_gather.mojo`): CLI `mover suggest` exceeded 25s on multi-kernel verbatim MAX harness.
14. **`cli_audit_timeout`** (`02_moe_routing_gather.mojo`): CLI `mover audit` exceeded 25s on multi-kernel verbatim MAX harness.
15. **`phase6b_ir_patterns_observed`** (`03_quant_dequant_matmul.mojo`): Observed 6/11 kernels with bf16/fp16 bitcasts and 11/11 with `i128` vector/packed types.
16. **`sidecar_ir_exceeds_z3_size_budget`** (`03_quant_dequant_matmul.mojo`): Skipped direct Z3 sidecar analysis for 6 kernel(s) exceeding 500,000 B unoptimized IR: multistage_qgemm_bfloat16_uint8_bfloat16_g128_91c79e96 (1,587,569 B), multistage_qgemm_bfloat16_uint8_bfloat16_g128_133a86da (1,594,931 B), multistage_qgemm_bfloat16_uint8_bfloat16_g128_ba2a7e98 (1,581,761 B), multistage_qgemm_bfloat16_uint8_bfloat16_g128_fa4b2b4b (2,129,711 B)
17. **`cli_suggest_timeout`** (`03_quant_dequant_matmul.mojo`): CLI `mover suggest` exceeded 25s on multi-kernel verbatim MAX harness.
18. **`cli_audit_timeout`** (`03_quant_dequant_matmul.mojo`): CLI `mover audit` exceeded 25s on multi-kernel verbatim MAX harness.
19. **`opt22_f0x_hex_float_literal`** (`04_rmsnorm_softmax.mojo`): Mojo's bundled LLVM emits LLVM 23 `f0x<8-hex>` float literals rejected by `opt-22`/`llc-22`; examples: rms_norm_gpu_block_bfloat16_925353388_0_True_25fa2137 (1x f0x), rms_norm_gpu_block_bfloat16_925353388_0_True_c6b3916c (1x f0x), rms_norm_gpu_warp_per_row_bfloat16_False_1_925353388_0_True_aead_9e182d7e7c7df0dc (1x f0x), rms_norm_gpu_warp_per_row_bfloat16_True_1_925353388_0_True_99634_74d3cc1ee37d19e2 (1x f0x)
20. **`opt22_bare_inf_literal`** (`04_rmsnorm_softmax.mojo`): Modular LLVM emits bare `-inf`/`+inf` float literals rejected by `opt-22` until normalized; examples: softmax_split_combine_bfloat16_float32_1_36ce9315 (2x +/-inf), softmax_split_combine_bfloat16_float32_4_7953e3b2 (2x +/-inf), softmax_split_partial_bfloat16_float32_1_39e344c2 (4x +/-inf), softmax_split_partial_bfloat16_float32_4_a82f4f38 (4x +/-inf)
21. **`phase6b_ir_patterns_observed`** (`04_rmsnorm_softmax.mojo`): Observed 0/27 kernels with bf16/fp16 bitcasts and 27/27 with `i128` vector/packed types.
22. **`sidecar_ir_exceeds_z3_size_budget`** (`04_rmsnorm_softmax.mojo`): Skipped direct Z3 sidecar analysis for 1 kernel(s) exceeding 500,000 B unoptimized IR: softmax_temperature_bfloat16_float32_4_b8f8b9c8 (505,285 B)
23. **`sidecar_z3_wall_timeout`** (`04_rmsnorm_softmax.mojo` / `softmax_split_partial_bfloat16_float32_4_a82f4f38`): Z3/suggest wall-clock timeout exceeded (8s)
24. **`sidecar_z3_wall_timeout`** (`04_rmsnorm_softmax.mojo` / `softmax_split_combine_bfloat16_float32_4_7953e3b2`): Z3/suggest wall-clock timeout exceeded (8s)
25. **`cli_suggest_timeout`** (`04_rmsnorm_softmax.mojo`): CLI `mover suggest` exceeded 25s on multi-kernel verbatim MAX harness.
26. **`cli_audit_timeout`** (`04_rmsnorm_softmax.mojo`): CLI `mover audit` exceeded 25s on multi-kernel verbatim MAX harness.
27. **`phase6b_ir_patterns_observed`** (`05_rope.mojo`): Observed 1/5 kernels with bf16/fp16 bitcasts and 5/5 with `i128` vector/packed types.
28. **`cli_suggest_imported_gpu_kernels_filtered`** (`05_rope.mojo`): CLI `mover suggest` scanned 2 function(s) vs 5 emitted GPU PTX kernels because imported MAX `.nvptx.ll` sidecars have `!DIFile` pointing to `max/kernels/src/...` rather than the harness path; direct `.nvptx.ll` analysis with `target_source=None` is required.
