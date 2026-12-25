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

// Byte alignment of every carved adapter piece / plane (256 bytes).
constexpr uint64_t align256(uint64_t bytes) { return (bytes + 255) / 256 * 256; }

// Row stride alignment for LoRA intermediate activation buffer `u` (4 floats = 16 bytes).
constexpr int align4(int rank) { return rank > 0 ? (rank + 3) / 4 * 4 : 0; }

// A rank as uploaded for dense BF16 adapters: the second GEMM's K is a multiple of 8 (0 stays 0).
constexpr int padded_rank(int rank) { return rank > 0 ? (rank + 7) / 8 * 8 : 0; }

// One BF16 piece's elements as carved: each piece starts on 256 bytes.
constexpr uint64_t piece_elems(uint64_t elems) { return (elems + 127) / 128 * 128; }

inline uint64_t numel(const flyx_model_desc& d, int w) {
  if (w < 0 || w >= d.n_weights || !d.weights[w].t) return 0;
  const flyx_tensor_view* t = d.weights[w].t;
  uint64_t n = 1;
  for (int i = 0; i < t->ndim; ++i) n *= uint64_t(t->shape[i] > 0 ? t->shape[i] : 0);
  return n;
}

inline bool is_packed_lora(const flyx_model_desc& d, const flyx_lora& l) {
  if (l.rank <= 0 || l.a < 0 || l.a >= d.n_weights || !d.weights[l.a].t) return false;
  return flyx_dtype_is_lora_packed(d.weights[l.a].t->dtype) != 0;
}

inline bool block_is_packed(const flyx_model_desc& d, const flyx_lora* l, int n) {
  for (int i = 0; i < n; ++i)
    if (is_packed_lora(d, l[i])) return true;
  return false;
}

// Per-linear (4-bit, 8-bit) direction counts for a packed adapter (0, 0 for inactive or non-packed).
inline void packed_ranks(const flyx_model_desc& d, const flyx_lora& l, int* r4, int* r8) {
  *r4 = 0;
  *r8 = 0;
  if (l.rank <= 0 || l.a < 0 || l.a >= d.n_weights || !d.weights[l.a].t) return;
  const int32_t dt = d.weights[l.a].t->dtype;
  if (dt == FLYX_DT_LORA_Q8_64) {
    *r8 = l.rank;
  } else if (dt == FLYX_DT_LORA_Q4_64) {
    *r4 = l.rank;
    *r8 = l.rank8 > 0 ? l.rank8 : 0;
  }
}

// Uploaded rank of one linear: exact r4 + r8 for packed adapters, padded multiple of 8 for dense BF16.
inline int uploaded_rank(const flyx_model_desc& d, const flyx_lora& l) {
  if (l.rank <= 0) return 0;
  if (is_packed_lora(d, l)) return l.rank + (l.rank8 > 0 ? l.rank8 : 0);
  return padded_rank(l.rank);
}

// Whether any of a block's `n` linears carries an adapter.
inline bool has_adapters(const flyx_lora* l, int n) {
  for (int i = 0; i < n; ++i)
    if (l[i].rank > 0 || l[i].rank8 > 0) return true;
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

// Sum of padded ranks across a block's `n_in` input-side linears (BF16 / desc-free).
inline int in_padded_rank(const flyx_lora* l, int n_in) {
  int sum = 0;
  for (int i = 0; i < n_in; ++i) sum += padded_rank(l[i].rank + (l[i].rank8 > 0 ? l[i].rank8 : 0));
  return sum;
}

// Padded rank of a block's output-side linear (BF16 / desc-free).
inline int out_padded_rank(const flyx_lora& l) { return padded_rank(l.rank + (l.rank8 > 0 ? l.rank8 : 0)); }

// Maximum padded rank across all `n` linears of a block (BF16 / desc-free).
inline int max_padded_rank(const flyx_lora* l, int n) {
  int mx = 0;
  for (int i = 0; i < n; ++i) mx = std::max(mx, padded_rank(l[i].rank + (l[i].rank8 > 0 ? l[i].rank8 : 0)));
  return mx;
}

// Desc-aware uploaded ranks: exact unpadded r4 + r8 for packed adapters, padded-8 for dense BF16.
inline int in_rank(const flyx_model_desc& d, const flyx_lora* l, int n_in) {
  int sum = 0;
  for (int i = 0; i < n_in; ++i) sum += uploaded_rank(d, l[i]);
  return sum;
}
inline int out_rank(const flyx_model_desc& d, const flyx_lora& l) { return uploaded_rank(d, l); }
inline int max_rank(const flyx_model_desc& d, const flyx_lora* l, int n) {
  int mx = 0;
  for (int i = 0; i < n; ++i) mx = std::max(mx, uploaded_rank(d, l[i]));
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

// Raw byte size of each non-empty carved piece / split plane of a target block's adapters:
// - Dense BF16: linear_pieces() * 2 bytes.
// - Packed (FLYX_DT_LORA_Q4_64 / FLYX_DT_LORA_Q8_64): stacked a_in (q4, s4, q8, s8), a_out (q4, s4, q8, s8), and each
//   active b[i] (q4, s4, q8, s8) as separate 256B-aligned planes matching CUDA AdapterCarve byte-for-byte.
inline std::vector<uint64_t> linear_piece_bytes(const flyx_model_desc& d, const flyx_lora* l, int n, const int* in,
                                                const int* out) {
  if (!has_adapters(l, n)) return {};
  if (!block_is_packed(d, l, n)) {
    std::vector<uint64_t> bytes;
    for (const uint64_t e : linear_pieces(d, l, n, in, out)) bytes.push_back(e * kElementBytes);
    return bytes;
  }
  std::vector<uint64_t> bytes;
  auto push_planes = [&](int rows, int32_t dt, int cols) {
    if (rows <= 0 || cols <= 0) return;
    bytes.push_back(uint64_t(rows) * uint64_t(flyx_lora_packed_code_bytes(dt, cols)));
    bytes.push_back(uint64_t(rows) * 2 * uint64_t(flyx_lora_packed_scale_blocks(cols)));
  };
  int in_r4 = 0, in_r8 = 0;
  for (int i = 0; i + 1 < n; ++i) {
    int r4 = 0, r8 = 0;
    packed_ranks(d, l[i], &r4, &r8);
    in_r4 += r4;
    in_r8 += r8;
  }
  if (n > 1) {
    push_planes(in_r4, FLYX_DT_LORA_Q4_64, in[0]);
    push_planes(in_r8, FLYX_DT_LORA_Q8_64, in[0]);
  }
  {
    int r4 = 0, r8 = 0;
    packed_ranks(d, l[n - 1], &r4, &r8);
    push_planes(r4, FLYX_DT_LORA_Q4_64, in[n - 1]);
    push_planes(r8, FLYX_DT_LORA_Q8_64, in[n - 1]);
  }
  for (int i = 0; i < n; ++i) {
    int r4 = 0, r8 = 0;
    packed_ranks(d, l[i], &r4, &r8);
    push_planes(r4, FLYX_DT_LORA_Q4_64, out[i]);
    push_planes(r8, FLYX_DT_LORA_Q8_64, out[i]);
  }
  return bytes;
}

inline std::vector<uint64_t> block_piece_bytes(const flyx_model_desc& d, int block) {
  if (block < 0 || block >= d.n_blocks) return {};
  const flyx_block& b = d.blocks[block];
  switch (b.kind) {
    case FLYX_BLOCK_ATTN: {
      flyx_lora l[5];
      int in[5], out[5];
      const int n = attn_loras(b.attn, l, in, out);
      return linear_piece_bytes(d, l, n, in, out);
    }
    case FLYX_BLOCK_MLP: {
      const auto& x = b.mlp;
      const int in[3] = {x.hidden, x.hidden, x.inter}, out[3] = {x.inter, x.inter, x.hidden};
      return linear_piece_bytes(d, x.lora, 3, in, out);
    }
    case FLYX_BLOCK_GDN: {
      const auto& x = b.gdn;
      const int v = x.nv * x.dv, C = flyx_gdn_channels(&x);
      const int in[5] = {x.hidden, x.hidden, x.hidden, x.hidden, v}, out[5] = {C, v, x.nv, x.nv, x.hidden};
      return linear_piece_bytes(d, x.lora, 5, in, out);
    }
    case FLYX_BLOCK_REL_ATTN: {
      const auto& x = b.rel_attn;
      const flyx_lora* l = x.lora;
      const flyx_lora order[6] = {l[FLYX_REL_LIN_Q], l[FLYX_REL_LIN_GATE], l[FLYX_REL_LIN_REL],
                                  l[FLYX_REL_LIN_K], l[FLYX_REL_LIN_V],    l[FLYX_REL_LIN_O]};
      const int q = x.n_heads * x.head_dim, kv = x.n_kv * x.head_dim, H = x.hidden;
      const int in[6] = {H, H, H, H, H, q}, out[6] = {q, q, x.n_heads * x.d_rel, kv, kv, H};
      return linear_piece_bytes(d, order, 6, in, out);
    }
    case FLYX_BLOCK_MOE: {
      std::vector<uint64_t> bytes;
      for (const uint64_t e : moe_pieces(b.moe)) bytes.push_back(e * kElementBytes);
      return bytes;
    }
    case FLYX_BLOCK_HEAD: {
      const int in[1] = {b.head.hidden}, out[1] = {b.head.vocab};
      return linear_piece_bytes(d, &b.head.lora, 1, in, out);
    }
    default: return {};
  }
}

// A block's adapters' elements on their own (dense BF16; no de-duplication with another block's).
inline uint64_t block_elems(const flyx_model_desc& d, int block) {
  uint64_t n = 0;
  for (const uint64_t e : block_pieces(d, block)) n += piece_elems(e);
  return n;
}
// A block's adapters' device bytes as carved (256B-aligned per piece / split plane).
inline uint64_t block_bytes(const flyx_model_desc& d, int block) {
  uint64_t total = 0;
  for (const uint64_t b : block_piece_bytes(d, block)) total += align256(b);
  return total;
}

}  // namespace flyx::interfaces::adapter_sizing
