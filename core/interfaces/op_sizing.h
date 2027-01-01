// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared sizing contracts between core/, models/, and backends/ (plain C++, no vendor headers): alignment, element and
// dense tensor bytes, MoE expected touch share, K/V exact and 2..4-bit Strata draft layouts, sliding-window ring
// geometry, and the rows a prompt pass's MoE slices and drafter context take.  The buffers a step's kernels run in are
// not here: a step's workspace is the backend's to say (flyx_backend_api::prefill_step_workspaces).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"

namespace flyx::interfaces::op_sizing {

constexpr uint64_t kBufferAlignBytes = 256;

constexpr uint64_t align_up(uint64_t value, uint64_t align) {
  return align > 0 ? (value + align - 1) / align * align : value;
}

// ---- Element & dense tensor sizing from flyx_dtype ----------------------------------------------

// Logical bytes per element for a dense or block-quantized dtype.
inline double dtype_element_bytes(flyx_dtype dtype) {
  const int32_t values = flyx_block_values(int32_t(dtype));
  const int32_t bytes = flyx_block_bytes(int32_t(dtype));
  if (values > 0 && bytes > 0) return double(bytes) / double(values);
  switch (dtype) {
    case FLYX_DT_BF16:
    case FLYX_DT_F16: return 2.0;
    case FLYX_DT_F32:
    case FLYX_DT_I32:
    case FLYX_DT_U32: return 4.0;
    case FLYX_DT_F64:
    case FLYX_DT_I64: return 8.0;
    case FLYX_DT_U8:
    case FLYX_DT_F8E4M3: return 1.0;
    case FLYX_DT_NVFP4: return 0.5 + 1.0 / 16.0;       // 4-bit E2M1 codes + 1-byte E4M3 scale per 16 values
    case FLYX_DT_LORA_Q4_64: return 0.5 + 2.0 / 64.0;  // 4-bit signed codes + 2-byte BF16 scale per 64 values
    case FLYX_DT_LORA_Q8_64: return 1.0 + 2.0 / 64.0;  // 8-bit signed codes + 2-byte BF16 scale per 64 values
    default: return 0.0;
  }
}

// Exact integer byte count for a dense tensor of `elements` elements of `dtype`.
inline uint64_t dense_tensor_bytes(uint64_t elements, flyx_dtype dtype) {
  switch (dtype) {
    case FLYX_DT_U8:
    case FLYX_DT_F8E4M3: return elements;
    case FLYX_DT_BF16:
    case FLYX_DT_F16: return elements * 2ull;
    case FLYX_DT_F32:
    case FLYX_DT_I32:
    case FLYX_DT_U32: return elements * 4ull;
    case FLYX_DT_F64:
    case FLYX_DT_I64: return elements * 8ull;
    default: {
      const int32_t bv = flyx_block_values(int32_t(dtype));
      const int32_t bb = flyx_block_bytes(int32_t(dtype));
      if (bv > 0 && bb > 0) return ((elements + uint64_t(bv) - 1) / uint64_t(bv)) * uint64_t(bb);
      return uint64_t(std::ceil(double(elements) * dtype_element_bytes(dtype)));
    }
  }
}

// The bytes weight `w` of `d` holds as stored: its tensor and scales, unpadded; 0 for none.
inline uint64_t tensor_bytes(const flyx_model_desc& d, int w) {
  if (w < 0 || w >= d.n_weights) return 0;
  const flyx_weight& of = d.weights[w];
  return (of.t ? of.t->nbytes : 0) + (of.scale ? of.scale->nbytes : 0) + (of.scale2 ? of.scale2->nbytes : 0);
}

// The same of an MoE block's routed experts: gate and up, in one bank or apart, and down.
inline uint64_t expert_bank_bytes(const flyx_model_desc& d, const flyx_moe_block& e) {
  const uint64_t in = e.gate_up >= 0 ? tensor_bytes(d, e.gate_up) : tensor_bytes(d, e.gate) + tensor_bytes(d, e.up);
  return in + tensor_bytes(d, e.down);
}

// The chance that `rows` rows route to a given one of `experts` experts that take `share` of their layer's routes
// between them.  A row routes to top_k different experts, so to one that takes a part p of the routes with top_k * p;
// the rows count as independent.  A layer's whole (share 1): the part of its experts they are expected to touch.
inline double expert_touch(double share, int experts, int top_k, double rows) {
  const double one = std::clamp(double(top_k) * share / double(std::max(experts, 1)), 0.0, 1.0);
  return 1.0 - std::pow(1.0 - one, std::max(rows, 0.0));
}

// ... to any of them: a row's top_k different experts, of as many as the layer had if all were routed to like these.
inline double group_touch(double share, int experts, int top_k, double rows) {
  if (share <= 0.0 || rows <= 0.0) return 0.0;
  const double group = double(std::max(experts, 1)), all = group / share;
  double miss = 1.0;
  for (int i = 0; i < top_k && miss > 0.0; ++i) miss *= all - i > group ? 1.0 - group / (all - i) : 0.0;
  return 1.0 - std::pow(miss, rows);
}

// ---- K/V cache, Strata draft layout, & sliding-window ring geometry -----------------------------

// Default backend session rows_cap before plan lowering.
constexpr int64_t kDefaultRingSessionRowsCap = 256;

// Exact K/V bytes for one sequence position (K + V, plus per-head float32 scales when scaled).
inline uint64_t kv_exact_row_bytes(int n_kv, int head_dim, kv_storage::KvFormat fmt) {
  if (n_kv <= 0 || head_dim <= 0) return 0;
  return 2ull * (kv_storage::row_bytes(n_kv, head_dim, fmt) + kv_storage::scale_row_bytes(n_kv, fmt));
}

// Exact Strata 2..4-bit tile sizing (words per KV head per position).
inline int strata_words(int head_dim, int bits) {
  if (head_dim <= 0 || bits < 2 || bits > 4) return 0;
  const int cph = 16 / bits;
  const int kown = head_dim / 8 / cph;
  const int kleft = head_dim / 8 - kown * cph;
  const int kgpw = kleft ? cph / kleft : 1;
  const int ksh = kleft ? (4 + kgpw - 1) / kgpw : 0;
  const int kwords = 4 * kown + ksh;
  const int vown = head_dim / 16 / cph;
  const int vleft = head_dim / 16 - vown * cph;
  const int vgpw = vleft ? cph / vleft : 1;
  const int vsh = vleft ? (8 + vgpw - 1) / vgpw : 0;
  const int vwords = 8 * vown + vsh;
  return kwords > vwords ? kwords : vwords;
}

inline int64_t strata_positions(int64_t cap) {
  if (cap <= 0) return 0;
  return (cap + 31) / 32 * 32;
}

inline int64_t strata_span(int64_t pos) {
  if (pos <= 0) return 0;
  return (pos + 15) / 16 * 16;
}

// Exact packed byte layout of one visit's ObjectKind::kv_draft object:
//   [kq: q_span][vq: q_span][kqs: grid_span][vqs: grid_span], each sub-plane 256-byte aligned.
struct KvDraftLayout {
  int words = 0;
  int64_t q_positions = 0;
  uint64_t q_bytes = 0;
  uint64_t q_span = 0;
  uint64_t grid_bytes = 0;
  uint64_t grid_span = 0;
  uint64_t kq_off = 0;
  uint64_t vq_off = 0;
  uint64_t kqs_off = 0;
  uint64_t vqs_off = 0;
  uint64_t total_bytes = 0;
};

inline KvDraftLayout kv_draft_layout(int64_t cap, int n_kv, int head_dim, int bits = 2) {
  KvDraftLayout out;
  if (cap <= 0 || n_kv <= 0 || head_dim <= 0) return out;
  out.words = strata_words(head_dim, bits);
  out.q_positions = strata_positions(cap);
  out.q_bytes = uint64_t(out.q_positions) * uint64_t(n_kv) * uint64_t(out.words) * sizeof(uint32_t);
  out.q_span = align_up(out.q_bytes, kBufferAlignBytes);
  out.grid_bytes = uint64_t(cap) * uint64_t(n_kv) * sizeof(uint32_t);  // __half2 = 4 B per (pos, kv_head)
  out.grid_span = align_up(out.grid_bytes, kBufferAlignBytes);
  out.kq_off = 0;
  out.vq_off = out.q_span;
  out.kqs_off = 2 * out.q_span;
  out.vqs_off = 2 * out.q_span + out.grid_span;
  out.total_bytes = 2 * out.q_span + 2 * out.grid_span;
  return out;
}

// Expected fraction of global exact K/V positions read during sparse indexed decode.
inline double kv_indexer_sparse_read_ratio(int64_t ctx, int bits = 2, int denom = 0,
                                           int least = flyx::kv_storage::kStrataLeast,
                                           int most = flyx::kv_storage::kStrataMost) {
  if (ctx <= 0) return 1.0;
  const int eff_denom = denom > 0 ? denom : flyx::kv_storage::strata_default_denom(bits);
  const int total = int(std::min<int64_t>(ctx, INT32_MAX));
  const int pairs = std::max(total / 2 + (total & 1), 1);
  const int selected = flyx::kv_storage::strata_groups(total, eff_denom, least, /*recent_pairs=*/0, most);
  return std::clamp(double(selected) / double(pairs), 0.0, 1.0);
}

// 2-bit Strata draft K/V bytes for one position (approximate per-row helper).
inline uint64_t kv_draft_2bit_row_bytes(int n_kv, int head_dim) {
  if (n_kv <= 0 || head_dim <= 0) return 0;
  const uint64_t words = uint64_t(strata_words(head_dim, 2));
  const uint64_t codes = 2ull * uint64_t(n_kv) * words * sizeof(uint32_t);
  const uint64_t grids = 2ull * uint64_t(n_kv) * sizeof(uint32_t);
  return codes + grids;
}

// Ring slot count for a sliding-window K/V cache (0 when linear layout: slot == position).
inline int64_t window_ring_slots(int64_t window, int64_t sink, int64_t rows_cap, int64_t wide_rows, int64_t cap) {
  if (window <= 0 || cap <= 0) return 0;
  const int64_t span = std::max<int64_t>(int64_t(FLYX_ROUND_SLOTS) * FLYX_MAX_ROWS + wide_rows, rows_cap);
  const int64_t ring = (std::max<int64_t>(sink, 0) + window + span + 63) / 64 * 64;
  return ring < cap ? ring : 0;
}

// A pass of more rows than its sliding-window cache's ring holds past its sink and window (a wider pass would write
// over the window its first rows read) writes and reads the cache through a ring of its own for the pass (the
// backend's pass ring, in that plan's prefill buffers): the window before the pass and the pass's `rows` rows, in
// whole 64s.  It grows with the window and the pass, with no cap of its own, while the session's ring keeps
// window_ring_slots' size.
inline int64_t window_pass_ring_slots(int64_t window, int64_t rows) {
  if (window <= 0 || rows <= 0) return 0;
  return (window + rows + 63) / 64 * 64;
}

// A pass ring's planes: `slots` positions of K, then of V (n_kv x head_dim binary16 values, or e4m3 bytes with
// fp8), then with fp8 the K and V scales (a float per position and KV head), each plane from a 256-byte boundary.
struct WindowPassRingPlanes {
  uint64_t k = 0, v = 0, ks = 0, vs = 0;  // offsets (ks, vs: 0 without fp8)
  uint64_t bytes = 0;
};
inline WindowPassRingPlanes window_pass_ring_planes(int64_t slots, int n_kv, int head_dim, bool fp8) {
  WindowPassRingPlanes p;
  if (slots <= 0 || n_kv <= 0 || head_dim <= 0) return p;
  const uint64_t values = align_up(uint64_t(slots) * uint64_t(n_kv) * uint64_t(head_dim) * (fp8 ? 1u : 2u),
                                   kBufferAlignBytes);
  const uint64_t scales = fp8 ? align_up(uint64_t(slots) * uint64_t(n_kv) * sizeof(float), kBufferAlignBytes) : 0;
  p.v = values;
  p.ks = fp8 ? 2 * values : 0;
  p.vs = fp8 ? 2 * values + scales : 0;
  p.bytes = 2 * values + 2 * scales;
  return p;
}

// Physical slot index of sequence position `pos` in a ring K/V cache.
inline int64_t kv_ring_slot_of(int64_t pos, int64_t ring_slots, int64_t sink = 0, int64_t ring_pad = 0) {
  if (ring_slots <= 0 || pos < sink) return pos;
  const int64_t base = sink + ring_pad;
  const int64_t period = ring_slots - base;
  if (period <= 0) return base;
  return base + (pos - sink) % period;
}

// ---- Rows of a prompt pass ------------------------------------------------------------------------

constexpr int kMoePrefillSliceRows = 16384;
// The slices a prompt pass of `rows` rows runs its MoE in: kMoePrefillSliceRows rows each, but MXFP4 experts' passes
// and rounds in one (the backend's prefill_moe_rows).
constexpr int moe_prefill_slices(int rows, bool prefill, bool mxfp4) {
  return prefill && !mxfp4 && rows > kMoePrefillSliceRows ? (rows + kMoePrefillSliceRows - 1) / kMoePrefillSliceRows
                                                          : 1;
}

// The rows at the end of a prefill pass (a chunk of `pass_rows`) a sliding block drafter's context runs on, beside a
// context ring of `ring` slots (0: none, every row): of a pass past the ring its last `ring` rows alone.  Every earlier
// row's slot (position % ring) a later row of the same pass overwrites, and each row's context K and V come from its
// own taps alone, so the ring ends the pass with the same bits either way.  The one rule for the rows of the
// manifest's drafter_context steps (and of the feature taps it sizes), of the backend's step needs and of what its
// context kernels run, so the step quotes, the plan packs and the pass carves the same width for any pass.
constexpr int ring_context_rows(int pass_rows, int64_t ring) {
  return ring > 0 && pass_rows > ring ? int(ring) : pass_rows;
}

}  // namespace flyx::interfaces::op_sizing
