// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The vision encoder and multimodal prompts (vision.cu).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// Standard LayerNorm: y = (x - mean) * rsqrt(var + eps) * (w ? w : 1) + (b ? b : 0) per row.
// L: launched with its options (a programmatic dependent under pdl), else plainly on st.
void layernorm(const float* x, int ldx, const float* w, const float* b, float eps, float* y, int ldy, int rows, int n,
               cudaStream_t st, const Launch* L = nullptr);
// y[r, c] += b[c] for r < rows, c < cols.
void add_bias(float* y, int ldy, const float* b, int rows, int cols, cudaStream_t st);
// x[r, c] += scale ? y[r, c] * scale[c] : y[r, c] (plain residual or LayerScale).
void vision_residual_add(float* x, const float* y, const float* scale, int rows, int cols, cudaStream_t st);
// In-place activation (flyx_vact_kind: GELU_TANH, GELU, SILU, QUICK_GELU) on n elements.
void vact_apply(float* x, size_t n, int act, cudaStream_t st);
// Gated activation: out[i] = vact(gate[i], act) * up[i] on n elements.
void vact_gated(const float* gate, const float* up, float* out, size_t n, int act, cudaStream_t st);
// Zero columns [valid_cols, ld) in every row of x [rows, ld] (for padded quantized K dimensions).
void vision_zero_tail(float* x, int rows, int valid_cols, int ld, cudaStream_t st);
// Float32 GEMM: y[r, n] (=|+=) sum_k x[r, k] * W[n, k], arbitrary K (patch Conv2d/3d stem with F32 weights).
void gemm_f32(const float* x, int ldx, const float* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
              cudaStream_t st);
// Add fixed position embedding table pos [pos_rows, H] modulo pos_rows to x [rows, H].
void vision_pos_embed_add(float* x, const float* pos, int pos_rows, int H, int rows, cudaStream_t st);
// Add bilinearly interpolated 2D position embedding from [pos_h, pos_w, H] using per-row coords and grid dims
// (half-pixel centers: clamped to the table's border, or zero_pad: a tap outside it weighing 0).
void vision_pos_embed_bilinear_add(float* x, const float* pos, int pos_h, int pos_w, int H, const int32_t* coords_h,
                                   const int32_t* coords_w, const int32_t* row_gh, const int32_t* row_gw, int rows,
                                   cudaStream_t st, bool half_pixel = false, bool zero_pad = false);
// Rows in another order: dst's row i is src's row order[i] (gather), or with scatter src's row i goes to dst's row
// order[i]; cols floats a row (a windowed ViT attention's rows grouped by window, ops vision_window_order).
void vision_permute_rows(const float* src, int ld_src, const int32_t* order, int rows, int cols, float* dst, int ld_dst,
                         bool scatter, cudaStream_t st);
// merge_size^2 consecutive rows as one row of their channels interleaved: out[b, c * group + j] = x[b * group + j, c].
void vision_interleave_blocks(const float* x, int n_blocks, int group, int hidden, float* out, cudaStream_t st);
// 2D Vision RoPE (mode: a flyx_vrope_kind other than NONE) in-place on Q and K heads inside qkv [rows, ld] at offsets
// q_off, k_off.
void vision_rope_2d(float* qkv, int ld, int q_off, int k_off, int nh, int hd, double theta, const int32_t* coords_h,
                    const int32_t* coords_w, int rows, cudaStream_t st, int mode);
// Bidirectional block-diagonal vision attention (arbitrary hd <= 256, float32 online softmax) over cu_seqlens segments.
void vision_attention(const float* qkv, int ld, int q_off, int k_off, int v_off, int nh, int hd,
                      const int32_t* cu_seqlens, int n_segs, int rows, float scale, float* out, int ld_out,
                      cudaStream_t st);
// Average-pool contiguous groups of `group` rows: out[b, c] = mean_{g < group} x[b * group + g, c].
void vision_avg_pool_blocks(const float* x, int n_blocks, int group, int hidden, float* out, cudaStream_t st);
// Overwrite selected rows embed_rows[i] of x (float32) or x16 (bf16) with embeds[i * H .. (i + 1) * H).
void embed_scatter(float* x, bf16* x16, int H, const float* embeds, const int32_t* embed_rows, int n_embeds,
                   cudaStream_t st);

}  // namespace flyx::cuda
