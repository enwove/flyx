// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A block's low-rank adapters (flyx_lora) as a backend holds them on its device: which matrices they are, of what rows
// and columns.  The models' trees count their bytes and the CUDA loader uploads them from this one list.
//
// A dense adapter is uploaded as bf16, its rank up to a multiple of 8: the a's rows past the stored ones and the b's
// columns are zeros, so that B(Ax) is the same.  A packed one's 4-bit and 8-bit directions stay as they are, their
// codes and scales in planes of their own.  Every plane starts on 256 bytes; a linear without an adapter takes none.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::interfaces::adapter_sizing {

constexpr uint64_t align256(uint64_t bytes) { return (bytes + 255) / 256 * 256; }

// A dense adapter's rank as uploaded: the second GEMM's K is a multiple of 8 (0 stays 0).
constexpr int padded_rank(int rank) { return rank > 0 ? (rank + 7) / 8 * 8 : 0; }

// An adapter's directions of one type: bf16 ones, or a packed adapter's 4-bit or 8-bit ones.  a's rows and b's columns
// (a packed b's rows), stored and as uploaded.
struct Directions {
  int32_t dtype = FLYX_DT_BF16;
  int a = -1, b = -1;
  int stored = 0, uploaded = 0;
};
inline std::vector<Directions> directions(const flyx_model_desc& d, const flyx_lora& l) {
  if (l.rank <= 0) return {};
  const flyx_tensor_view* a = l.a >= 0 && l.a < d.n_weights ? d.weights[l.a].t : nullptr;
  if (!a || !flyx_dtype_is_lora_packed(a->dtype)) return {{FLYX_DT_BF16, l.a, l.b, l.rank, padded_rank(l.rank)}};
  std::vector<Directions> all = {{a->dtype, l.a, l.b, l.rank, l.rank}};
  if (l.rank8 > 0) all.push_back({FLYX_DT_LORA_Q8_64, l.a8, l.b8, l.rank8, l.rank8});
  return all;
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
  } else {  // a MoE's are a stack of its routed experts' (BlockLinears::experts)
    constexpr bool moe = std::is_same_v<B, flyx_moe_block>;
    static_assert(moe || std::is_same_v<B, flyx_mlp_block>);
    linear(moe ? "moe.gate" : "mlp.gate", b.lora[0], b.hidden, b.inter);
    linear(moe ? "moe.up" : "mlp.up", b.lora[1], b.hidden, b.inter);
    linear(moe ? "moe.down" : "mlp.down", b.lora[2], b.inter, b.hidden);
  }
}

// A block's linears as a list.  `experts`: how many a MoE's stack holds (else 0), which share what lies on the hidden
// rows' side; gate's and up's b and down's a are one an expert.
struct BlockLinears {
  int n = 0, experts = 0;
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
  if constexpr (std::is_same_v<Block, flyx_moe_block>) l.experts = b.n_experts;
  if constexpr (std::is_same_v<Block, flyx_block>) l.experts = b.kind == FLYX_BLOCK_MOE ? b.moe.n_experts : 0;
  return l;
}

// One matrix of a block's adapters on the device, of one type and width: one tensor's rows, or several's stacked.
struct Piece {
  enum class At { kIn, kOut, kB };  // the a's of the linears that read the block's input; the last linear's; a b
  struct Part {
    int linear = 0, w = -1;
    uint64_t rows = 0;
  };
  At at = At::kIn;
  int32_t dtype = FLYX_DT_BF16;
  uint64_t cols = 0;
  std::vector<Part> parts;

  bool packed() const { return dtype != FLYX_DT_BF16; }
  uint64_t rows() const {
    uint64_t n = 0;
    for (const Part& p : parts) n += p.rows;
    return n;
  }
  // A packed piece's two planes, else its one (scales: 0).
  uint64_t codes() const {
    return rows() * (packed() ? uint64_t(flyx_lora_packed_code_bytes(dtype, int64_t(cols))) : 2 * cols);
  }
  uint64_t scales() const { return packed() ? rows() * 2 * uint64_t(flyx_lora_packed_scale_blocks(int64_t(cols))) : 0; }
  uint64_t bytes() const { return align256(codes()) + align256(scales()); }
};

// A block's pieces in the order they are uploaded: the a's of all linears but the last, the last one's, then each b.
inline std::vector<Piece> pieces(const flyx_model_desc& d, const BlockLinears& x) {
  std::vector<Piece> all;
  const auto add = [&](Piece::At at, int first, int end) {
    for (const int32_t dtype : {FLYX_DT_BF16, FLYX_DT_LORA_Q4_64, FLYX_DT_LORA_Q8_64}) {
      Piece piece;
      piece.at = at, piece.dtype = dtype;
      for (int i = first; i < end; ++i)
        for (const Directions& r : directions(d, x.lora[i])) {
          if (r.dtype != dtype) continue;
          const bool is_b = at == Piece::At::kB, own = x.experts && is_b == (i + 1 < x.n);  // one an expert
          const uint64_t rank = uint64_t(r.uploaded), width = uint64_t(is_b ? x.out[i] : x.in[i]);
          const bool outputs_first = is_b && !piece.packed();  // a dense b is [out, rank]
          piece.cols = outputs_first ? rank : width;
          piece.parts.push_back({i, is_b ? r.b : r.a, (outputs_first ? width : rank) * uint64_t(own ? x.experts : 1)});
        }
      if (!piece.parts.empty()) all.push_back(std::move(piece));
    }
  };
  add(Piece::At::kIn, 0, x.n - 1);
  add(Piece::At::kOut, std::max(x.n - 1, 0), x.n);
  for (int i = 0; i < x.n; ++i) add(Piece::At::kB, i, i + 1);
  return all;
}

// A block's adapters' bytes on the device, on their own: a piece that another block has too counts for each.
inline uint64_t block_bytes(const flyx_model_desc& d, int block) {
  uint64_t bytes = 0;
  if (block < 0 || block >= d.n_blocks) return bytes;
  for (const Piece& p : pieces(d, linears(d.blocks[block]))) bytes += p.bytes();
  return bytes;
}

}  // namespace flyx::interfaces::adapter_sizing
