// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared sizing contracts between core/, models/, and backends/ (plain C++, no vendor headers).
//
//   1. Architecture and state geometry: alignment, element and dense tensor bytes, MoE expected touch share,
//      K/V exact & 2..4-bit Strata draft layouts, and sliding-window ring geometry.
//   2. Sizes of the buffers the CUDA backend's kernels stage their inputs and partial sums in, which its workspaces
//      are laid out from (backends/cuda/runtime/prefill_workspace_layout.h).  No manifest states them: a step's
//      workspace is the backend's to say (flyx_backend_api::prefill_step_workspaces).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"

namespace flyx::interfaces::op_sizing {

// =================================================================================================
// Part 1 — Pure architecture & state geometry
// =================================================================================================

constexpr uint64_t kBufferAlignBytes = 256;
constexpr uint64_t kFloatAlignElems = kBufferAlignBytes / sizeof(float);  // 64 floats = 256 bytes

constexpr uint64_t align_up(uint64_t value, uint64_t align) {
  return align > 0 ? (value + align - 1) / align * align : value;
}

constexpr int round_up_64(int k) { return k > 0 ? (k + 63) / 64 * 64 : 0; }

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

// Expected fraction of an expert group touched by `rows` uniformly routed rows (top_k of n_experts).
inline double expected_expert_touch_share(int rows, int top_k, int n_experts) {
  if (n_experts <= 0 || top_k <= 0 || rows <= 0) return 0.0;
  if (top_k >= n_experts) return 1.0;
  const double miss = 1.0 - double(top_k) / double(n_experts);
  return 1.0 - std::pow(miss, double(rows));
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

// =================================================================================================
// Part 2 — Staging buffers of the backend's kernels
// =================================================================================================

// Split-K partial sums for >16-row Q8 prefill GEMMs: 6 Mi floats = 24 MiB.
constexpr uint64_t kQ8PrefillPartsFloats = uint64_t(6) << 20;
// MoE staging & task invariants shared with backends/cuda/runtime/prefill_workspace_layout.h.
constexpr int kMoeA4Terms = 2;
constexpr uint64_t kMoeTaskBytes = 3 * sizeof(int32_t);  // struct MoeTask { int expert, p0, nb; }
constexpr int kMoeTaskClasses = 3;
constexpr int kMoeDefaultChunkRows = 256;
constexpr int kMoePrefillSliceRows = 16384;
// The slices a prompt pass of `rows` rows runs its MoE in: kMoePrefillSliceRows rows each, but MXFP4 experts' passes
// and rounds in one (the backend's prefill_moe_rows).
constexpr int moe_prefill_slices(int rows, bool prefill, bool mxfp4) {
  return prefill && !mxfp4 && rows > kMoePrefillSliceRows ? (rows + kMoePrefillSliceRows - 1) / kMoePrefillSliceRows
                                                          : 1;
}
// Max rows for LoRA split-K down-projection partial sums (matches CUDA kLoraEarlyRows).
constexpr int kLoraEarlyRows = 128;
// Loop control Q/K/V controller count.
constexpr int kLoopControlGates = 3;

namespace detail {
constexpr uint64_t kQ8PrefillTiles = 4096;
constexpr uint64_t kRoundPartsColumns = 36864;  // at least: a round's widest layer has its own
constexpr uint64_t kSideStreamColumns = 2048;
constexpr int kPrefillAttentionSplits = 8;
constexpr int kRoundAttentionSplits = 64;
constexpr int kQsaDecodeSplits = 32;
constexpr int kLoraSliceK = 256;

// Stride in bf16 elements between the 3 skinny-GEMM planes when placed first in scratch.
inline uint64_t gemm_plane_gap_elems(int k) {
  constexpr uint64_t kLeast = uint64_t(512) << 10;
  constexpr uint64_t kStep = uint64_t(256) << 10;
  const uint64_t rows16 = uint64_t(FLYX_MAX_ROWS) * uint64_t(std::max(k, 0)) * sizeof(uint16_t);
  return std::max(kLeast, align_up(rows16, kStep)) / sizeof(uint16_t);
}
}  // namespace detail

// ---- GEMM staging scratch -----------------------------------------------------------------------

// Exact 256-aligned size of GEMM staging scratch (handles both >16-row prefill and <=16-row decode).
// round_columns: a round's widest layer, its head aside (ScratchRoom::columns; 0: a prompt pass's scratch).
inline uint64_t gemm_scratch_bytes(int rows, int k_max, bool q8_parts = true, bool f32_rows = false,
                                   bool need_glu = false, bool need_q4 = false, bool planes_staged = true,
                                   uint64_t planes_at = 0, int round_columns = 0) {
  if (rows <= 0 || k_max <= 0) return 0;
  const uint64_t split_columns = std::max(detail::kRoundPartsColumns, align_up(uint64_t(round_columns), 8));
  const uint64_t km = uint64_t(std::max(64, round_up_64(k_max)));
  const uint64_t r = uint64_t(rows);
  const uint64_t planes_rows = std::min<uint64_t>(r, FLYX_MAX_ROWS);

  struct Cursor {
    uint64_t at = 0;
    void take(uint64_t count, uint64_t elem_bytes, uint64_t align) {
      at = align_up(at, align);
      at += count * elem_bytes;
    }
  };

  Cursor c{0};
  const bool first = !planes_staged;
  const uint64_t planes_gap = first ? 0 : planes_rows * km;
  const uint64_t planes_elems = 2 * (first ? detail::gemm_plane_gap_elems(int(km)) : planes_gap) + planes_rows * km;
  if (first) {
    c.at += planes_at;
    c.take(planes_elems, sizeof(uint16_t), kBufferAlignBytes);
  }
  c.take(align_up(std::max<uint64_t>(r, FLYX_MAX_ROWS), 4), sizeof(float), 16);
  c.take(split_columns / 8, sizeof(int32_t), 16);
  if (rows > FLYX_MAX_ROWS && q8_parts) c.take(detail::kQ8PrefillTiles, sizeof(int32_t), 16);
  if (q8_parts) c.take(detail::kSideStreamColumns / 8, sizeof(int32_t), 16);
  const uint64_t work = align_up(c.at, kBufferAlignBytes);

  // Branch 1: 8-bit block-weight staging + either >16-row q8_parts OR <=16-row round staging.
  Cursor cq{work};
  const uint64_t q8_elems = std::max<uint64_t>(r, FLYX_MAX_ROWS) * km;
  cq.take(q8_elems, sizeof(int8_t), kBufferAlignBytes);
  cq.take(q8_elems / 32, sizeof(float), 16);
  const uint64_t q_tail = align_up(cq.at, kBufferAlignBytes);

  Cursor cb{q_tail};
  if (rows > FLYX_MAX_ROWS && q8_parts) cb.take(kQ8PrefillPartsFloats, sizeof(float), kBufferAlignBytes);

  Cursor ca{q_tail};
  if (!first) ca.take(planes_elems, sizeof(uint16_t), kBufferAlignBytes);
  const uint64_t pairs_elems = uint64_t(rows < 8 ? 2 * rows : FLYX_MAX_ROWS) * km;
  ca.take(pairs_elems, sizeof(uint16_t), kBufferAlignBytes);
  ca.take(km, sizeof(float), 16);                                   // q8_sums
  ca.take(uint64_t(FLYX_MAX_ROWS) * km / 32, sizeof(float), 256);   // q8_glu_scale
  ca.take(km, sizeof(float), 256);                                  // q8_glu_sums
  ca.take(uint64_t(FLYX_MAX_ROWS) * km, sizeof(int8_t), 256);       // q8_glu
  if (q8_parts) {
    ca.take(uint64_t(4) * FLYX_MAX_ROWS * split_columns, sizeof(float), kBufferAlignBytes);
    ca.take(uint64_t(4) * FLYX_MAX_ROWS * detail::kSideStreamColumns, sizeof(float), kBufferAlignBytes);
  }
  uint64_t end = std::max(cb.at, ca.at);

  // Branch 2: >16-row bf16 / NVFP4 / non-Q8 block staging.
  if (rows > FLYX_MAX_ROWS) {
    const uint64_t abuf_elems = r * km;
    Cursor cc{work};
    cc.take(abuf_elems, sizeof(uint16_t), kBufferAlignBytes);
    const uint64_t c_tail = align_up(cc.at, kBufferAlignBytes);
    Cursor cblk{c_tail};
    cblk.take(abuf_elems / 16, sizeof(float), 16);  // run_sums
    Cursor cfp{c_tail};
    if (need_q4 || f32_rows) {
      cfp.take(abuf_elems / 2, sizeof(uint8_t), kBufferAlignBytes);
      cfp.take(abuf_elems / 16, sizeof(uint8_t), kBufferAlignBytes);
      cfp.take(r, sizeof(float), kBufferAlignBytes);
    }
    if (need_glu || f32_rows) cfp.take(abuf_elems, sizeof(uint16_t), kBufferAlignBytes);
    if (f32_rows) {
      cfp.take(abuf_elems, sizeof(float), kBufferAlignBytes);
      cfp.take(r, sizeof(float), kBufferAlignBytes);
    }
    end = std::max(end, std::max(cblk.at, cfp.at));
  }
  return align_up(end, kBufferAlignBytes);
}

// ---- Attention & loop control primitives -------------------------------------------------------

inline uint64_t attention_partial_floats(int rows, int n_heads, int head_dim, int splits) {
  if (rows <= 0 || n_heads <= 0 || head_dim <= 0 || splits <= 0) return 0;
  return uint64_t(rows) * uint64_t(n_heads) * uint64_t(splits) * uint64_t(head_dim + 2);
}

// LoRA down-projection split-K partial buffer floats.
inline int lora_down_part_floats(int n, int k, int rows = 1) {
  if (n <= 0 || k <= 0 || rows <= 0) return 0;
  return ((k + detail::kLoraSliceK - 1) / detail::kLoraSliceK) * n * rows;
}

inline uint64_t loop_control_row_floats(int loop_rank) {
  return loop_rank > 0 ? 2ull * uint64_t(loop_rank) + 2ull : 0;
}

// ---- MoE staging & task primitives --------------------------------------------------------------

// NVFP4 W4A4 two-term input plane staging.
inline uint64_t moe_a4_stage_bytes(int rows, int k) {
  if (rows <= 0 || k <= 0) return 0;
  const uint64_t codes = uint64_t(kMoeA4Terms) * uint64_t(rows) * uint64_t(k / 2);
  const uint64_t scales = uint64_t(kMoeA4Terms) * uint64_t(rows) * uint64_t(k / 16);
  return align_up(codes, kBufferAlignBytes) + align_up(scales, kBufferAlignBytes) + uint64_t(rows) * sizeof(float);
}

// Upper bound for compacted MoE tasks over `pairs` (row, expert) pairs and `n_experts` on any GPU.
inline uint64_t moe_task_room_bound(int pairs, int n_experts) {
  if (pairs <= 0) return 0;
  const int k_max = std::min(n_experts, pairs);
  const int tasks_of_32 = std::min(4 * k_max, pairs / 32 + k_max);
  const int tasks_of_128 = pairs / 128 + std::min(n_experts, pairs / 113);
  return uint64_t(std::max(pairs, tasks_of_32 + tasks_of_128));
}

// The float32 rows a routed pair writes to the buffer its experts' gate|up GEMM and their down GEMM take in turn
// (CUDA's RowBufs::moe_gu, MoeScratch::down_buf), the widest over a model's MoE blocks.
struct MoePairWidths {
  int out = 0;      // the experts' output: hidden, or a latent block's latent
  int up = 0;       // the raw gate|up rows: gate and up, or gateless experts' up alone
  int pass_up = 0;  // those of a prefill pass of more than FLYX_MAX_ROWS rows

  // One MoE block's.  stages_up: every such pass of its gate|up GEMM writes the activations in 8 bits to the
  // activations' buffer (CUDA's MoeRun::act8_pass), no raw row.
  void take(int hidden, int latent, int inter, bool gateless, bool stages_up) {
    const int cols = gateless ? inter : 2 * inter;
    out = std::max(out, latent > 0 ? latent : hidden);
    up = std::max(up, cols);
    if (!stages_up) pass_up = std::max(pass_up, cols);
  }
};

// The floats of that buffer for `rows` rows: what the backend carves for it.  A round
// writes raw gate|up rows at any width; a prefill pass counts them at up to FLYX_MAX_ROWS rows whatever pass_up is, as
// a pass or a last slice so narrow stages none.
inline uint64_t moe_pair_floats(int rows, int top_k, const MoePairWidths& w, bool prefill) {
  if (rows <= 0 || top_k <= 0) return 0;
  if (w.out <= 0 || w.up <= 0 || w.pass_up < 0 || w.pass_up > w.up)
    throw std::logic_error("moe_pair_floats: the widths of no MoE block");
  const uint64_t r = uint64_t(rows), narrow = uint64_t(std::min(rows, FLYX_MAX_ROWS));
  const uint64_t up = prefill ? std::max(r * uint64_t(w.pass_up), narrow * uint64_t(w.up)) : r * uint64_t(w.up);
  return uint64_t(top_k) * std::max(r * uint64_t(w.out), up);
}

// Where every up projection stages the down input, wide slices write one byte a value and one scale per 32
// values. Reserve the larger of Q8's float scales and MXFP8's byte scales with the down pass's 20-byte read
// margin. A final slice of up to FLYX_MAX_ROWS can still write float32 activations into the same buffer.
inline uint64_t moe_activation_bytes(int rows, int top_k, int inter, const MoePairWidths& w, bool prefill) {
  if (rows <= 0 || top_k <= 0 || inter <= 0) return 0;
  const uint64_t row = uint64_t(top_k) * uint64_t(inter);
  const uint64_t values = uint64_t(rows) * row;
  if (!prefill || w.pass_up || rows <= FLYX_MAX_ROWS) return values * sizeof(float);
  const uint64_t groups = (values + 31) / 32;
  const uint64_t staged = values + std::max(groups * sizeof(float), groups + 20);
  return std::max(staged, FLYX_MAX_ROWS * row * sizeof(float));
}

// ---- Rows of an indexer and of a drafter's context --------------------------------------------

// The scores an indexer's selection keeps for `tile` rows at once over `positions` positions in groups of `group` (a
// DSA indexer's: group 1): a float a group and row, every row `positions / group + 1` apart (the CUDA backend's
// stride, the groups a full cache holds and one).  A 64-row tile at 128K positions and group 1: 32 MiB.
inline uint64_t index_score_floats(int tile, int positions, int group) {
  if (tile <= 0 || positions < 0 || group <= 0) return 0;
  return uint64_t(tile) * (uint64_t(positions) / uint64_t(group) + 1);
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
