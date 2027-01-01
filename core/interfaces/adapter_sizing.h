// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device elements a model's low-rank adapters (flyx_lora) take where a backend uploads them, as the models' trees
// count them: not at their stored size, while the load holds them padded.
//
// As uploaded (backends/cuda/loader/adapters.h block_adapters / moe_adapters): each active linear's rank padded
// individually to a multiple of 8 (padded_rank, which that loader pads by), the a's rows past its stored rank and the
// b's columns zeros; linears with rank 0 are omitted (zero bytes); each non-empty piece on 128 bf16 elements
// (256 bytes).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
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

// Calls linear(name, adapter, in, out) for each linear of a target's block that an adapter may sit on, in the order
// they are uploaded: what an adapter's tensors call it ("attn.q" of "target.L3.attn.q.lora_a"), the block's own
// flyx_lora of it, and the widths of its input and output.  All but the last read the block's input, so their a's
// stack; the last reads its own.  None on a block of another kind.  `Block`: a flyx_block or the struct of one kind.
template <class Block, class Linear>
void each_linear(Block& b, Linear&& linear) {
  using B = std::remove_const_t<Block>;
  if constexpr (std::is_same_v<B, flyx_block>) {
    switch (b.kind) {
      case FLYX_BLOCK_ATTN: return each_linear(b.attn, linear);
      case FLYX_BLOCK_REL_ATTN: return each_linear(b.rel_attn, linear);
      case FLYX_BLOCK_GDN: return each_linear(b.gdn, linear);
      case FLYX_BLOCK_MLP: return each_linear(b.mlp, linear);
      case FLYX_BLOCK_MOE: return each_linear(b.moe, linear);
      case FLYX_BLOCK_HEAD: return each_linear(b.head, linear);
      default: return;
    }
  } else if constexpr (std::is_same_v<B, flyx_attn_block>) {
    // q holds its gate's rows too, except where the gate is a weight of its own
    const int q = b.n_heads * b.head_dim, kv = b.n_kv * b.head_dim;
    const bool apart = b.gate == FLYX_GATE_SEPARATE;
    linear("attn.q", b.lora[FLYX_LIN_Q], b.hidden, b.gate != FLYX_GATE_NONE && !apart ? 2 * q : q);
    linear("attn.k", b.lora[FLYX_LIN_K], b.hidden, kv);
    linear("attn.v", b.lora[FLYX_LIN_V], b.hidden, kv);
    if (apart) linear("attn.gate", b.gate_lora, b.hidden, q);
    linear("attn.o", b.lora[FLYX_LIN_O], q, b.hidden);
  } else if constexpr (std::is_same_v<B, flyx_rel_attn_block>) {
    const int q = b.n_heads * b.head_dim, kv = b.n_kv * b.head_dim;
    linear("rel.q", b.lora[FLYX_REL_LIN_Q], b.hidden, q);
    linear("rel.gate", b.lora[FLYX_REL_LIN_GATE], b.hidden, q);
    linear("rel.rel", b.lora[FLYX_REL_LIN_REL], b.hidden, b.n_heads * b.d_rel);
    linear("rel.k", b.lora[FLYX_REL_LIN_K], b.hidden, kv);
    linear("rel.v", b.lora[FLYX_REL_LIN_V], b.hidden, kv);
    linear("rel.o", b.lora[FLYX_REL_LIN_O], q, b.hidden);
  } else if constexpr (std::is_same_v<B, flyx_gdn_block>) {
    const int value = b.nv * b.dv;
    linear("gdn.qkv", b.lora[FLYX_GDN_LIN_QKV], b.hidden, flyx_gdn_channels(&b));
    linear("gdn.z", b.lora[FLYX_GDN_LIN_Z], b.hidden, value);
    linear("gdn.b", b.lora[FLYX_GDN_LIN_B], b.hidden, b.nv);
    linear("gdn.a", b.lora[FLYX_GDN_LIN_A], b.hidden, b.nv);
    linear("gdn.out", b.lora[FLYX_GDN_LIN_OUT], value, b.hidden);
  } else if constexpr (std::is_same_v<B, flyx_head_block>) {
    linear("head", b.lora, b.hidden, b.vocab);
  } else {  // a MoE's are a stack of its routed experts', which moe_pieces lays out
    constexpr bool moe = std::is_same_v<B, flyx_moe_block>;
    static_assert(moe || std::is_same_v<B, flyx_mlp_block>);
    linear(moe ? "moe.gate" : "mlp.gate", b.lora[0], b.hidden, b.inter);
    linear(moe ? "moe.up" : "mlp.up", b.lora[1], b.hidden, b.inter);
    linear(moe ? "moe.down" : "mlp.down", b.lora[2], b.inter, b.hidden);
  }
}

// A block's linears as a list.
struct BlockLinears {
  int n = 0;
  flyx_lora lora[6] = {};
  int in[6] = {}, out[6] = {};

  void add(const flyx_lora& l, int from, int to) {
    lora[n] = l;
    in[n] = from;
    out[n++] = to;
  }
  bool adapted() const { return has_adapters(lora, n); }
};
template <class Block>
BlockLinears linears(const Block& b) {
  BlockLinears l;
  each_linear(b, [&](const char*, const flyx_lora& adapter, int in, int out) { l.add(adapter, in, out); });
  return l;
}

// The ranks a block's adapters are uploaded with (uploaded_rank): of the linears that read the block's input together,
// of the last one, and the widest linear's.
struct UploadedRanks {
  int in = 0, out = 0, max = 0;
};
inline UploadedRanks uploaded_ranks(const flyx_model_desc& d, const BlockLinears& x) {
  UploadedRanks r;
  for (int i = 0; i < x.n; ++i) {
    const int rank = uploaded_rank(d, x.lora[i]);
    (i + 1 < x.n ? r.in : r.out) += rank;
    r.max = std::max(r.max, rank);
  }
  return r;
}

// The elements of each non-empty piece of a target block's own adapters: the active a's of the linears that read the
// block's input stacked (omitted if all are rank 0), the last one's a (omitted if rank 0), then each active b (omitted
// if rank 0).
inline std::vector<uint64_t> linear_pieces(const flyx_model_desc& d, const BlockLinears& x) {
  if (!x.adapted()) return {};
  auto part = [&](int i, bool a) -> uint64_t {
    const flyx_lora& l = x.lora[i];
    if (l.rank <= 0) return 0;
    const uint64_t rank = uint64_t(padded_rank(l.rank)), more = rank - uint64_t(l.rank);
    return a ? numel(d, l.a) + more * uint64_t(x.in[i]) : rank * uint64_t(x.out[i]);
  };
  std::vector<uint64_t> pieces;
  uint64_t a_in = 0;
  for (int i = 0; i + 1 < x.n; ++i) a_in += part(i, true);
  if (a_in > 0) pieces.push_back(a_in);
  if (const uint64_t a_out = part(x.n - 1, true); a_out > 0) pieces.push_back(a_out);
  for (int i = 0; i < x.n; ++i)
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

// The elements of each piece a block's adapters are uploaded as (empty: the block has none).
inline std::vector<uint64_t> block_pieces(const flyx_model_desc& d, int block) {
  if (block < 0 || block >= d.n_blocks) return {};
  const flyx_block& b = d.blocks[block];
  return b.kind == FLYX_BLOCK_MOE ? moe_pieces(b.moe) : linear_pieces(d, linears(b));
}

// Raw byte size of each non-empty carved piece / split plane of a target block's adapters:
// - Dense BF16: linear_pieces() * 2 bytes.
// - Packed (FLYX_DT_LORA_Q4_64 / FLYX_DT_LORA_Q8_64): stacked a_in (q4, s4, q8, s8), a_out (q4, s4, q8, s8), and each
//   active b[i] (q4, s4, q8, s8) as separate 256B-aligned planes matching CUDA AdapterCarve byte-for-byte.
inline std::vector<uint64_t> block_piece_bytes(const flyx_model_desc& d, int block) {
  if (block < 0 || block >= d.n_blocks) return {};
  const BlockLinears x = linears(d.blocks[block]);
  const auto& [n, l, in, out] = x;
  if (!x.adapted()) return {};
  if (!block_is_packed(d, l, n)) {
    std::vector<uint64_t> bytes;
    for (const uint64_t e : block_pieces(d, block)) bytes.push_back(e * kElementBytes);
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
