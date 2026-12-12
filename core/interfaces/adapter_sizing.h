// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device elements a model's low-rank adapters (flyx_lora) take where a backend carves them into one allocation:
// one formula for the CUDA backend's carve (bind), its load estimate, the models' trees and the core's opening
// entries, so that none of them counts an adapter at its stored size while the load holds it padded.
//
// As uploaded (backends/cuda/loader/bind.cpp block_adapters / moe_adapters / dv_adapters, which check their own
// pieces against this at every load): a block's rank padded to a multiple of 8, the a's rows past the stored rank and
// the b's columns zeros; a linear of an adapted block with no adapter of its own as zeros of its shape; each piece on
// 128 bf16 elements (256 bytes).  A piece of the same weights (a looped layer's visits share their physical layer's
// adapters) is counted once.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::interfaces::adapter_sizing {

constexpr uint64_t kElementBytes = 2;  // bf16

// A rank as uploaded: the second GEMM's K is a multiple of 8.
constexpr int padded_rank(int rank) { return (rank + 7) / 8 * 8; }

// One piece's elements as carved: each piece starts on 256 bytes.
constexpr uint64_t piece_elems(uint64_t elems) { return (elems + 127) / 128 * 128; }

// One part of a piece: weight w (w < 0: zeros) of n elements; width / depth as the backend widens a b's columns or an
// expert stack's a's rows past the stored rank (0: as stored).  They name a piece's upload for the de-duplication.
struct Part {
  int w = -1;
  uint64_t n = 0;
  uint64_t width = 0;
  uint64_t depth = 0;
};
using Piece = std::vector<Part>;

inline uint64_t numel(const flyx_model_desc& d, int w) {
  if (w < 0 || w >= d.n_weights || !d.weights[w].t) return 0;
  const flyx_tensor_view* t = d.weights[w].t;
  uint64_t n = 1;
  for (int i = 0; i < t->ndim; ++i) n *= uint64_t(t->shape[i] > 0 ? t->shape[i] : 0);
  return n;
}

// A block's adapted rank: its first adapted linear's (0: none on any).  A block whose linears' ranks differ is refused
// by the backend at load; its size here is that first rank's.
inline int block_rank(const flyx_lora* l, int n) {
  for (int i = 0; i < n; ++i)
    if (l[i].rank > 0) return l[i].rank;
  return 0;
}

// A target block's own adapters (n linears, the last one's input its own): the a's of the n - 1 linears that read the
// block's input stacked, the last one's a, then each b.
inline std::vector<Piece> linear_pieces(const flyx_model_desc& d, const flyx_lora* l, int n, const int* in,
                                        const int* out) {
  const int stored = block_rank(l, n);
  if (!stored) return {};
  const uint64_t rank = uint64_t(padded_rank(stored)), more = rank - uint64_t(stored);
  auto part = [&](int i, bool a) -> Piece {
    // None on this linear: rank 0 (a block built zeroed leaves a and b at 0, weight 0, which is no adapter's).
    const int w = l[i].rank <= 0 ? -1 : a ? l[i].a : l[i].b;
    if (w < 0) return Piece{Part{-1, rank * uint64_t(a ? in[i] : out[i])}};
    if (a) {
      Piece p{Part{w, numel(d, w)}};
      if (more) p.push_back(Part{-1, more * uint64_t(in[i])});
      return p;
    }
    return Piece{Part{w, rank * uint64_t(out[i]), more ? rank : 0}};
  };
  std::vector<Piece> pieces(2);
  for (int i = 0; i + 1 < n; ++i)
    for (const Part& q : part(i, true)) pieces[0].push_back(q);
  pieces[1] = part(n - 1, true);
  for (int i = 0; i < n; ++i) pieces.push_back(part(i, false));
  return pieces;
}

// A sparse MoE's routed experts' adapters: gate's and up's a's stacked, down's a (each expert's rows widened), then
// gate's, up's and down's b, widened with zero columns.
inline std::vector<Piece> moe_pieces(const flyx_moe_block& b) {
  const flyx_lora* l = b.lora;
  const int stored = block_rank(l, 3);
  if (!stored) return {};
  const uint64_t rank = uint64_t(padded_rank(stored)), more = rank - uint64_t(stored);
  const uint64_t E = uint64_t(b.n_experts), I = uint64_t(b.inter), H = uint64_t(b.hidden);
  auto b_piece = [&](int i, uint64_t rows) -> Piece {
    if (l[i].rank <= 0) return Piece{Part{-1, rank * rows}};
    return Piece{Part{l[i].b, rank * rows, more ? rank : 0}};
  };
  std::vector<Piece> pieces(2);
  for (int i : {0, 1}) {
    if (l[i].rank <= 0) {
      pieces[0].push_back(Part{-1, rank * H});
      continue;
    }
    pieces[0].push_back(Part{l[i].a, uint64_t(stored) * H});
    if (more) pieces[0].push_back(Part{-1, more * H});
  }
  Part down_a{l[2].a, E * rank * I};
  if (l[2].rank > 0 && more) down_a.depth = rank;
  if (l[2].rank <= 0) down_a.w = -1;
  pieces[1] = {down_a};
  pieces.push_back(b_piece(0, E * I));
  pieces.push_back(b_piece(1, E * I));
  pieces.push_back(b_piece(2, H));
  return pieces;
}

// A DV layer's canvas adapters as stored: the a's that read one input stacked (q|k|v, gate|up), then each b.
inline std::vector<Piece> dv_pieces(const flyx_model_desc& d, const flyx_dv_layer_block& b) {
  const flyx_lora* a = b.lora;
  const std::vector<std::vector<int>> groups = {
      {a[FLYX_LIN_Q].a, a[FLYX_LIN_K].a, a[FLYX_LIN_V].a}, {a[FLYX_LIN_O].a}, {a[FLYX_LIN_GATE].a, a[FLYX_LIN_UP].a},
      {a[FLYX_LIN_DOWN].a}, {a[FLYX_LIN_Q].b}, {a[FLYX_LIN_K].b}, {a[FLYX_LIN_V].b}, {a[FLYX_LIN_O].b},
      {a[FLYX_LIN_GATE].b}, {a[FLYX_LIN_UP].b}, {a[FLYX_LIN_DOWN].b}};
  std::vector<Piece> pieces;
  for (const auto& ws : groups) {
    Piece p;
    for (int w : ws) p.push_back(Part{w, numel(d, w)});
    pieces.push_back(std::move(p));
  }
  return pieces;
}

// The pieces a block's adapters are carved as (empty: the block has none).  A relative attention's linears in their
// upload order: q, gate and rel (which read the q input), then k, v and o.
inline std::vector<Piece> block_pieces(const flyx_model_desc& d, int block) {
  if (block < 0 || block >= d.n_blocks) return {};
  const flyx_block& b = d.blocks[block];
  switch (b.kind) {
    case FLYX_BLOCK_DV_LAYER: return dv_pieces(d, b.dv_layer);
    case FLYX_BLOCK_ATTN: {
      const auto& x = b.attn;
      const int q = x.n_heads * x.head_dim, kv = x.n_kv * x.head_dim, qg = x.gate != FLYX_GATE_NONE ? 2 * q : q;
      const int in[4] = {x.hidden, x.hidden, x.hidden, q}, out[4] = {qg, kv, kv, x.hidden};
      return linear_pieces(d, x.lora, 4, in, out);
    }
    case FLYX_BLOCK_MLP: {
      const auto& x = b.mlp;
      const int in[3] = {x.hidden, x.hidden, x.inter}, out[3] = {x.inter, x.inter, x.hidden};
      return linear_pieces(d, x.lora, 3, in, out);
    }
    case FLYX_BLOCK_GDN: {
      const auto& x = b.gdn;
      const int v = x.nv * x.dv, C = 2 * x.nk * x.dk + v;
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

inline bool block_has_adapters(const flyx_model_desc& d, int block) { return !block_pieces(d, block).empty(); }

// A block's adapters' elements on their own (no de-duplication with another block's).
inline uint64_t block_elems(const flyx_model_desc& d, int block) {
  uint64_t n = 0;
  for (const Piece& p : block_pieces(d, block)) {
    uint64_t e = 0;
    for (const Part& part : p) e += part.n;
    n += piece_elems(e);
  }
  return n;
}
inline uint64_t block_bytes(const flyx_model_desc& d, int block) { return block_elems(d, block) * kElementBytes; }

// The carve's elements: every block's pieces, a piece of weights another block's piece already names counted once (a
// piece of zeros alone each time).  include_dv: a DV layer's canvas adapters too (the carve holds them; a load estimate
// that bills them as DV's leaves them out).
class Carve {
 public:
  using Key = std::vector<std::array<uint64_t, 4>>;
  static Key key(const Piece& parts) {
    Key k;
    bool weights = false;
    for (const Part& p : parts) {
      weights |= p.w >= 0;
      k.push_back({uint64_t(int64_t(p.w) + 1), p.n, p.width, p.depth});
    }
    return weights ? k : Key{};
  }
  void add(const Piece& parts) {
    const Key k = key(parts);
    if (!k.empty() && !sized_.insert(k).second) return;
    uint64_t e = 0;
    for (const Part& part : parts) e += part.n;
    elems_ += piece_elems(e);
  }
  uint64_t elems() const { return elems_; }

 private:
  std::set<Key> sized_;
  uint64_t elems_ = 0;
};

inline uint64_t carve_elems(const flyx_model_desc& d, bool include_dv = true) {
  Carve c;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (!include_dv && d.blocks[i].kind == FLYX_BLOCK_DV_LAYER) continue;
    for (const Piece& p : block_pieces(d, i)) c.add(p);
  }
  return c.elems();
}
inline uint64_t carve_bytes(const flyx_model_desc& d, bool include_dv = true) {
  return carve_elems(d, include_dv) * kElementBytes;
}

}  // namespace flyx::interfaces::adapter_sizing
