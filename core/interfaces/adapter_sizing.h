// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device elements a model's low-rank adapters (flyx_lora) take where a backend uploads them, as the models' trees
// count them: not at their stored size, while the load holds them padded.
//
// As uploaded (backends/cuda/loader/bind.cpp block_adapters / moe_adapters): each active linear's rank padded
// individually to a multiple of 8 (padded_rank, which that loader pads by), the a's rows past its stored rank and the
// b's columns zeros; linears with rank 0 are omitted (zero bytes); each non-empty piece on 128 bf16 elements
// (256 bytes).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::interfaces::adapter_sizing {

constexpr uint64_t kElementBytes = 2;  // bf16

// A rank as uploaded: the second GEMM's K is a multiple of 8 (0 stays 0).
constexpr int padded_rank(int rank) { return rank > 0 ? (rank + 7) / 8 * 8 : 0; }

// One piece's elements as carved: each piece starts on 256 bytes.
constexpr uint64_t piece_elems(uint64_t elems) { return (elems + 127) / 128 * 128; }

inline uint64_t numel(const flyx_model_desc& d, int w) {
  if (w < 0 || w >= d.n_weights || !d.weights[w].t) return 0;
  const flyx_tensor_view* t = d.weights[w].t;
  uint64_t n = 1;
  for (int i = 0; i < t->ndim; ++i) n *= uint64_t(t->shape[i] > 0 ? t->shape[i] : 0);
  return n;
}

// Whether any of a block's `n` linears carries an adapter.
inline bool has_adapters(const flyx_lora* l, int n) {
  for (int i = 0; i < n; ++i)
    if (l[i].rank > 0) return true;
  return false;
}

// An attention block's linears in upload order: q, [gate if FLYX_GATE_SEPARATE], k, v, o (the first n - 1 read the
// block's normed input and stack into a_in, matching w_in; the last is o).
inline int attn_loras(const flyx_attn_block& x, flyx_lora out_l[5], int in[5], int out[5]) {
  const int q = x.n_heads * x.head_dim, kv = x.n_kv * x.head_dim, H = x.hidden;
  if (x.gate == FLYX_GATE_SEPARATE) {
    out_l[0] = x.lora[FLYX_LIN_Q];
    out_l[1] = x.gate_lora;
    out_l[2] = x.lora[FLYX_LIN_K];
    out_l[3] = x.lora[FLYX_LIN_V];
    out_l[4] = x.lora[FLYX_LIN_O];
    const int ii[5] = {H, H, H, H, q}, oo[5] = {q, q, kv, kv, H};
    for (int i = 0; i < 5; ++i) in[i] = ii[i], out[i] = oo[i];
    return 5;
  }
  const int qg = x.gate != FLYX_GATE_NONE ? 2 * q : q;
  for (int i = 0; i < 4; ++i) out_l[i] = x.lora[i];
  const int ii[4] = {H, H, H, q}, oo[4] = {qg, kv, kv, H};
  for (int i = 0; i < 4; ++i) in[i] = ii[i], out[i] = oo[i];
  return 4;
}

// Sum of padded ranks across a block's `n_in` input-side linears.
inline int in_padded_rank(const flyx_lora* l, int n_in) {
  int sum = 0;
  for (int i = 0; i < n_in; ++i) sum += padded_rank(l[i].rank);
  return sum;
}

// Padded rank of a block's output-side linear.
inline int out_padded_rank(const flyx_lora& l) { return padded_rank(l.rank); }

// Maximum padded rank across all `n` linears of a block.
inline int max_padded_rank(const flyx_lora* l, int n) {
  int mx = 0;
  for (int i = 0; i < n; ++i) mx = std::max(mx, padded_rank(l[i].rank));
  return mx;
}

// The elements of each non-empty piece of a target block's own adapters (n linears, the last one's input its own):
// the active a's of the n - 1 linears that read the block's input stacked (omitted if all are rank 0), the last one's
// a (omitted if rank 0), then each active b (omitted if rank 0).
inline std::vector<uint64_t> linear_pieces(const flyx_model_desc& d, const flyx_lora* l, int n, const int* in,
                                           const int* out) {
  if (!has_adapters(l, n)) return {};
  auto part = [&](int i, bool a) -> uint64_t {
    if (l[i].rank <= 0) return 0;
    const uint64_t stored = uint64_t(l[i].rank);
    const uint64_t rank = uint64_t(padded_rank(l[i].rank)), more = rank - stored;
    if (!a) return rank * uint64_t(out[i]);
    return numel(d, l[i].a) + more * uint64_t(in[i]);
  };
  std::vector<uint64_t> pieces;
  uint64_t a_in = 0;
  for (int i = 0; i + 1 < n; ++i) a_in += part(i, true);
  if (a_in > 0) pieces.push_back(a_in);
  if (const uint64_t a_out = part(n - 1, true); a_out > 0) pieces.push_back(a_out);
  for (int i = 0; i < n; ++i)
    if (const uint64_t b = part(i, false); b > 0) pieces.push_back(b);
  return pieces;
}

// ... of a sparse MoE's routed experts': active gate/up a's stacked, down's a (each expert's rows widened), then
// active gate's, up's and down's b, widened with zero columns; any rank-0 linear is omitted.
inline std::vector<uint64_t> moe_pieces(const flyx_moe_block& b) {
  const uint64_t rg = uint64_t(padded_rank(b.lora[0].rank));
  const uint64_t ru = uint64_t(padded_rank(b.lora[1].rank));
  const uint64_t rd = uint64_t(padded_rank(b.lora[2].rank));
  if (rg == 0 && ru == 0 && rd == 0) return {};
  const uint64_t E = uint64_t(b.n_experts), I = uint64_t(b.inter), H = uint64_t(b.hidden);
  std::vector<uint64_t> pieces;
  if (rg + ru > 0) pieces.push_back((rg + ru) * H);
  if (rd > 0) pieces.push_back(E * rd * I);
  if (rg > 0) pieces.push_back(E * I * rg);
  if (ru > 0) pieces.push_back(E * I * ru);
  if (rd > 0) pieces.push_back(H * rd);
  return pieces;
}

// The elements of each piece a block's adapters are uploaded as (empty: the block has none).  A relative attention's
// linears in their upload order: q, gate and rel (which read the q input), then k, v and o.
inline std::vector<uint64_t> block_pieces(const flyx_model_desc& d, int block) {
  if (block < 0 || block >= d.n_blocks) return {};
  const flyx_block& b = d.blocks[block];
  switch (b.kind) {
    case FLYX_BLOCK_ATTN: {
      flyx_lora l[5];
      int in[5], out[5];
      const int n = attn_loras(b.attn, l, in, out);
      return linear_pieces(d, l, n, in, out);
    }
    case FLYX_BLOCK_MLP: {
      const auto& x = b.mlp;
      const int in[3] = {x.hidden, x.hidden, x.inter}, out[3] = {x.inter, x.inter, x.hidden};
      return linear_pieces(d, x.lora, 3, in, out);
    }
    case FLYX_BLOCK_GDN: {
      const auto& x = b.gdn;
      const int v = x.nv * x.dv, C = flyx_gdn_channels(&x);
      const int in[5] = {x.hidden, x.hidden, x.hidden, x.hidden, v}, out[5] = {C, v, x.nv, x.nv, x.hidden};
      return linear_pieces(d, x.lora, 5, in, out);
    }
    case FLYX_BLOCK_REL_ATTN: {
      const auto& x = b.rel_attn;
      const flyx_lora* l = x.lora;
      const flyx_lora order[6] = {l[FLYX_REL_LIN_Q], l[FLYX_REL_LIN_GATE], l[FLYX_REL_LIN_REL],
                                  l[FLYX_REL_LIN_K], l[FLYX_REL_LIN_V],    l[FLYX_REL_LIN_O]};
      const int q = x.n_heads * x.head_dim, kv = x.n_kv * x.head_dim, H = x.hidden;
      const int in[6] = {H, H, H, H, H, q}, out[6] = {q, q, x.n_heads * x.d_rel, kv, kv, H};
      return linear_pieces(d, order, 6, in, out);
    }
    case FLYX_BLOCK_MOE: return moe_pieces(b.moe);
    case FLYX_BLOCK_HEAD: {
      const int in[1] = {b.head.hidden}, out[1] = {b.head.vocab};
      return linear_pieces(d, &b.head.lora, 1, in, out);
    }
    default: return {};
  }
}

// A block's adapters' elements on their own (no de-duplication with another block's).
inline uint64_t block_elems(const flyx_model_desc& d, int block) {
  uint64_t n = 0;
  for (const uint64_t e : block_pieces(d, block)) n += piece_elems(e);
  return n;
}
inline uint64_t block_bytes(const flyx_model_desc& d, int block) { return block_elems(d, block) * kElementBytes; }

}  // namespace flyx::interfaces::adapter_sizing
