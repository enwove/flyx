// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the layers and the drafters are made of: products with their inputs rounded as the weight says, adapters, norms,
// a head of q or k made ready, embeddings, and the capture of a block's activations.
#pragma once

#include <cstdint>

#include "backends/cpu_ref/model.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"

namespace flyx::backends::cpu_ref {

// x + y as the engine adds to the residual: in a pass of more than FLYX_MAX_ROWS rows of a res16 model, the sum
// (float32 in the engine) rounded to bf16.
inline double residual_add(const RefModel* M, int rows, double x, double y) {
  return rows > FLYX_MAX_ROWS && M->res16 ? ops::round_bf16(x + y) : x + y;
}

void lin(const RefModel* M, int wi, const double* x, int rows, int K, int N, double* y, int gemm_rows);

// Single-row linear against expert `e` of a 3D weight [E, N, K], with the same input rounding.
void lin_expert(const RefModel* M, int wi, int e, const double* x, int K, int N, double* y, int gemm_rows);

// A linear's adapter (ABI 43 / ABI 146 packed, flyx_lora; rank 0: none): y += scale b (a x) over the same rows, in
// float64.
void lora(const RefModel* M, const flyx_lora& l, const double* x, int rows, int K, int N, double* y);

void norm(const RefModel* M, const flyx_norm& n, const double* x, int len, double* y);

void vnorm(const RefModel* M, const flyx_vnorm& n, const double* x, int len, double* y);

// One head of an attention block's q or k as attention takes it (ops::prep_head): its norm, none where the block
// names none (weight -1), then the rotary at pos (or 3D MRoPE coordinates when pos_3d is given).
void prep_head(const RefModel* M, const flyx_attn_block& B, const flyx_norm& n, const double* x, int pos,
               double* y, const int32_t* pos_3d = nullptr);

// What an embedding multiplies each row by (flyx_embed_block.scale, 0: 1).
inline double embed_scale(const flyx_embed_block& e) { return e.scale > 0.f ? double(e.scale) : 1.0; }

// residual16: a target pass whose residual is bf16 (residual_add): its rows are stored so, an injected one too.
// raw: the table's rows without the block's norm (a DFlash drafter's of a target with a normed embedding, ABI 133).
void embed_rows(RefSeq* s, const flyx_embed_block& e, const int32_t* ids, int n, Vec* x, bool residual16 = false,
                bool raw = false);

// Every layer's input of its own (ABI 91, Gemma 4's E2B / E4B): pli[r] = (norm(proj(x[r]) * proj_scale)
// + table[token[r]] * table_scale) * mix, each layer's dim-wide slice normed alone (ops::per_layer_input_row).
void per_layer_inputs(RefSeq* s, const flyx_per_layer_input_block& B);

int capture_slot(const flyx_activation_capture* cap, int32_t abs_pos);

bool block_has_capture(const flyx_activation_capture* cap, int block_idx);

void capture_write(const flyx_activation_capture* cap, int block_idx, int proj, bool is_out, int slot,
                   const double* src, int dim);

// A weight's float64 elements, row-major (every weight is decoded to float64 at open).
inline const double* f64(const RefModel* M, int w) { return static_cast<const double*>(M->w(w)->data); }

}  // namespace flyx::backends::cpu_ref
