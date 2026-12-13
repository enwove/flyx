// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Model as a nested object tree (core/interfaces/model_tree.h): generic types for representing any model as a
// hierarchy of modules (model -> embed, sequences, loop nodes, layers -> attention, MoE -> per-expert leaves, MLP,
// drafter, head), with typed ports (classes whose capacity and step-valid sizes follow from types x dims x rows),
// producer-owned edges, leaf-owned weights and scratch (sized via core/interfaces/op_sizing.h), node-scoped placement
// rules that inherit down subtrees (including host_compute where compute follows location), and a compute-time hook
// interface per leaf.
//
// Traversing a ModelTree emits a flat ResourceManifest (core/interfaces/resource_manifest.h) plus per-object tree
// provenance and per-step GPU/CPU compute splits, so the walk (core/plan/resource_walk.h) and paged executor below it
// stay unchanged.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/interfaces/op_sizing.h"
#include "core/interfaces/resource_manifest.h"
#include "flyx/backend_abi.h"

namespace flyx::interfaces {

// ---- execution context for per-object valid_bytes(request, step) ----------------------------

// The point in a request's execution at which an object's valid byte range is queried.
struct StepContext {
  ManifestPhase phase = ManifestPhase::prefill;
  int chunk = 0;            // outer row chunk index (pass-by-pass pass)
  int slice = 0;            // sub-batch index inside the chunk
  int rows = 0;             // rows processed by this step
  int slice_row_begin = 0;  // first row offset of this slice inside its chunk
  int64_t pos_begin = 0;    // first sequence position processed by this step
  int64_t pos_end = 0;      // one past last sequence position processed by this step
  int visit = -1;           // logical layer visit index (0..V-1, -1 outside layers)
  int pass = 0;             // loop pass index (0 for prelude, first core pass, and coda)
  bool is_last_slice = true;
};

// One contiguous valid byte span inside an object for a given step (KV rings may wrap into up to two disjoint spans).
struct ValidSpan {
  int slice = 0;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  bool has_write = false;
  uint64_t write_offset = 0;
  uint64_t write_bytes = 0;
};

// ---- typed ports and object data classes ----------------------------------------------------
// Each class derives its full capacity and its step-valid byte ranges directly from type x dims x rows.

// Input or draft token identifiers: [rows] int32 values.
class TokenIds {
 public:
  int max_rows = 0;
  flyx_dtype dtype = FLYX_DT_I32;

  uint64_t row_bytes() const { return op_sizing::dense_tensor_bytes(1, dtype); }

  uint64_t capacity_bytes(const ManifestRequest& req) const {
    const int r = max_rows > 0 ? max_rows : (req.phase == ManifestPhase::prefill ? req.rows : req.round_rows);
    return uint64_t(std::max(r, 0)) * row_bytes();
  }

  uint64_t valid_bytes(const ManifestRequest&, const StepContext& step) const {
    return uint64_t(std::max(step.rows, 0)) * row_bytes();
  }

  std::vector<ValidSpan> valid_spans(const ManifestRequest& req, const StepContext& step, bool write) const {
    const uint64_t b = valid_bytes(req, step);
    const uint64_t off = uint64_t(std::max(step.slice_row_begin, 0)) * row_bytes();
    return {{step.slice, off, b, write, write ? off : 0, write ? b : 0}};
  }
};

// Per-row dense activation vector: [rows, dims] of `dtype` (hidden residual, bank entries, taps, loop messages).
class HiddenVector {
 public:
  int dims = 0;
  flyx_dtype dtype = FLYX_DT_F32;

  uint64_t row_bytes() const { return op_sizing::dense_tensor_bytes(uint64_t(std::max(dims, 0)), dtype); }

  uint64_t capacity_bytes(const ManifestRequest& req, int chunk_rows = 0) const {
    const int r = chunk_rows > 0
                      ? chunk_rows
                      : (req.phase == ManifestPhase::prefill
                             ? (req.pass_rows > 0 ? std::min(req.pass_rows, req.rows) : req.rows)
                             : req.round_rows);
    return uint64_t(std::max(r, 0)) * row_bytes();
  }

  uint64_t valid_bytes(const ManifestRequest&, const StepContext& step) const {
    return uint64_t(std::max(step.rows, 0)) * row_bytes();
  }

  std::vector<ValidSpan> valid_spans(const ManifestRequest& req, const StepContext& step, bool write) const {
    const uint64_t b = valid_bytes(req, step);
    const uint64_t off = uint64_t(std::max(step.slice_row_begin, 0)) * row_bytes();
    return {{step.slice, off, b, write, write ? off : 0, write ? b : 0}};
  }
};

#ifdef FLYX_KV_HOME_PAGED
static_assert(int(KvHome::paged) == FLYX_KV_HOME_PAGED && int(KvHome::arena) == FLYX_KV_HOME_ARENA &&
                  int(KvHome::hosted_qsa) == FLYX_KV_HOME_HOSTED_QSA && int(KvHome::tiered) == FLYX_KV_HOME_TIERED,
              "KvHome's values are FLYX_KV_HOME_*'s (0, unknown, is never written there)");
#endif

// The bound session's K/V geometry when the request carries one with a kv_cap; null: the static sizing (an unbound
// tree or a synthetic request).  A geometry without a kv_cap is never used to size: generators refuse it first
// (kv_geometry_refusal).
inline const SessionKvGeometry* bound_kv_geometry(const ManifestRequest& req) {
  return req.kv_geometry && req.kv_geometry->kv_cap > 0 ? req.kv_geometry.get() : nullptr;
}

// Per-visit K/V cache (exact K/V, linear for global layers or ring-buffered for sliding-window layers, with optional
// sink prefix and ring_pad matching KvRef::slot_of in backends/cuda/kernels/kernels.cuh:955-959).
//
// Sizes.  Bound (the request carries a SessionKvGeometry with a kv_cap): a linear cache and the packed 2-bit draft hold
// kv_cap positions, and a window cache's ring is the backend's swa_ring_slots, window_ring_slots(window, sink,
// rows_cap, wide_rows, kv_cap), linear (kv_cap slots) where that ring would not be fewer slots: one size, one plane
// split and one draft layout for every manifest of the session, whatever its phase, pass rows or round width.
// Unbound: the request's context plus a round's headroom, and a ring from ring_session_rows_cap and the request's
// round (the static sizing; it moves with round_rows).
class KvCache {
 public:
  int n_kv = 0;
  int head_dim = 0;
  int window = 0;   // 0: global full-context attention; > 0: sliding window
  int sink = 0;     // leading positions pinned before the ring wrap (KvRef::sink)
  int ring_pad = 0; // optional VMM granule gap between sink and ring start (KvRef::ring_pad)
  // The rows_cap the unbound sizing assumes for a ring (the backend session's default before plan lowering).  A bound
  // request ignores it: the session's own rows_cap and wide_rows size the ring.
  int64_t ring_session_rows_cap = op_sizing::kDefaultRingSessionRowsCap;
  // True when this attention block honors ManifestRequest::kv_fp8 (e.g., all FLYX_BLOCK_REL_ATTN visits,
  // both global and sliding-window: backends/cuda/loader/bind.cpp:132,3727,3743). Set false for caches whose
  // kernel requires binary16 (FLYX_BLOCK_ATTN sliding-window layers at bind.cpp:574,1992 and drafter caches).
  bool allow_fp8 = true;
  bool is_draft_2bit = false;  // true: KV indexer state (e.g. 2-bit strata draft kv_draft); false: exact K/V (kv_exact)
  // True when this KV indexer can be reconstructed on demand from kv_exact (e.g. Strata 2-bit FWHT+quant), so it may
  // stay completely unallocated (0 bytes VRAM/Host) while Exact mode is active; false for hidden-projected indexers
  // (e.g. QSA Lightning Indexer) that must be written to host during prefill even when GPU-empty.
  bool rebuildable_from_kv = true;
  int indexer_bits = 2;  // quantization width for Strata-family indexers (2..4)

  bool is_global() const { return window <= 0; }

  double sparse_read_ratio(int64_t ctx) const {
    return op_sizing::kv_indexer_sparse_read_ratio(ctx, indexer_bits);
  }

  op_sizing::KvDraftLayout draft_layout(const ManifestRequest& req) const {
    return op_sizing::kv_draft_layout(total_slots(req), n_kv, head_dim, indexer_bits);
  }

  // The unbound sizing's positions: the request's context and a round's headroom.
  static int64_t request_context_cap(const ManifestRequest& req) {
    return std::max<int64_t>(req.context, 1) + std::max(2 * FLYX_MAX_ROWS, req.round_rows);
  }

  // Positions of a linear cache and of the 2-bit draft: the bound session's kv_cap; unbound, request_context_cap.
  int64_t context_cap(const ManifestRequest& req) const {
    if (const SessionKvGeometry* g = bound_kv_geometry(req)) return g->kv_cap;
    return request_context_cap(req);
  }

  bool uses_fp8(const ManifestRequest& req) const { return !is_draft_2bit && allow_fp8 && req.kv_fp8; }

  uint64_t row_bytes(const ManifestRequest& req) const {
    if (is_draft_2bit) return op_sizing::kv_draft_2bit_row_bytes(n_kv, head_dim);
    return op_sizing::kv_exact_row_bytes(n_kv, head_dim, uses_fp8(req));
  }

  int64_t ring_slots(const ManifestRequest& req) const {
    if (is_global() || is_draft_2bit) return 0;
    if (const SessionKvGeometry* g = bound_kv_geometry(req))
      return op_sizing::window_ring_slots(window, sink, g->rows_cap, g->wide_rows, g->kv_cap);
    const int64_t cap = context_cap(req);
    const int64_t wide = std::max<int64_t>(req.round_rows, FLYX_MAX_ROWS);
    return op_sizing::window_ring_slots(window, sink, ring_session_rows_cap, wide, cap);
  }

  bool is_ring(const ManifestRequest& req) const { return ring_slots(req) > 0; }

  int64_t total_slots(const ManifestRequest& req) const {
    const int64_t r = ring_slots(req);
    return r > 0 ? r : context_cap(req);
  }

  int slice_count(const ManifestRequest& req) const {
    if (!is_ring(req)) return 1;
    // Sink prefix (if any) plus up to two disjoint wrapped ring intervals.
    return sink > 0 ? 3 : 2;
  }

  uint64_t capacity_bytes(const ManifestRequest& req) const {
    if (is_draft_2bit) return draft_layout(req).total_bytes;
    return uint64_t(std::max<int64_t>(total_slots(req), 0)) * row_bytes(req);
  }

  // Exact non-overlapping physical slot spans touched by `step` ([read_lo, pos_end) read, [pos_begin, pos_end) written),
  // honoring sink, ring_pad, and KvRef::slot_of wrapping without double-counting when the step spans >= ring period.
  std::vector<ValidSpan> valid_spans(const ManifestRequest& req, const StepContext& step) const {
    const int64_t slots = total_slots(req);
    if (slots <= 0 || step.pos_end <= 0) return {};

    const int64_t pos_begin = std::max<int64_t>(0, step.pos_begin);
    const int64_t pos_end = std::max<int64_t>(pos_begin, step.pos_end);

    if (is_draft_2bit) {
      const op_sizing::KvDraftLayout dl = draft_layout(req);
      if (dl.total_bytes == 0) return {};
      const int64_t seen = std::min<int64_t>(pos_end, slots);
      const int64_t q_end = std::min<int64_t>(op_sizing::strata_span(seen), dl.q_positions);
      const int64_t q_wb = std::min<int64_t>((pos_begin / 16) * 16, q_end);
      const uint64_t q_row = uint64_t(std::max(n_kv, 0)) * uint64_t(dl.words) * sizeof(uint32_t);
      const uint64_t g_row = uint64_t(std::max(n_kv, 0)) * sizeof(uint32_t);
      const int64_t w_begin = std::min<int64_t>(pos_begin, seen);
      const bool has_w = seen > w_begin;
      std::vector<ValidSpan> out;
      out.reserve(4);
      const uint64_t q_read_b = uint64_t(q_end) * q_row;
      const uint64_t q_write_off = uint64_t(q_wb) * q_row;
      const uint64_t q_write_b = uint64_t(std::max<int64_t>(0, q_end - q_wb)) * q_row;
      out.push_back({0, dl.kq_off, q_read_b, has_w, dl.kq_off + q_write_off, q_write_b});
      out.push_back({0, dl.vq_off, q_read_b, has_w, dl.vq_off + q_write_off, q_write_b});
      const uint64_t g_read_b = uint64_t(seen) * g_row;
      const uint64_t g_write_off = uint64_t(w_begin) * g_row;
      const uint64_t g_write_b = uint64_t(std::max<int64_t>(0, seen - w_begin)) * g_row;
      out.push_back({0, dl.kqs_off, g_read_b, has_w, dl.kqs_off + g_write_off, g_write_b});
      out.push_back({0, dl.vqs_off, g_read_b, has_w, dl.vqs_off + g_write_off, g_write_b});
      return out;
    }

    const uint64_t rb = row_bytes(req);
    if (rb == 0) return {};
    const int64_t read_lo = (!is_draft_2bit && window > 0) ? std::max<int64_t>(0, pos_begin - window + 1) : 0;

    if (!is_ring(req)) {
      const int64_t seen = std::min<int64_t>(pos_end, slots);
      const int64_t from = std::min<int64_t>(read_lo, seen);
      const int64_t w_begin = std::min<int64_t>(pos_begin, seen);
      const int64_t w_end = std::min<int64_t>(pos_end, seen);
      const int64_t w_len = std::max<int64_t>(0, w_end - std::max(w_begin, from));
      ValidSpan sp;
      sp.slice = 0;
      sp.offset = uint64_t(from) * rb;
      sp.bytes = uint64_t(std::max<int64_t>(0, seen - from)) * rb;
      sp.has_write = w_len > 0;
      sp.write_offset = uint64_t(w_begin) * rb;
      sp.write_bytes = uint64_t(w_len) * rb;
      return {sp};
    }

    // Ring layout (KvRef::slot_of):
    //   [0, sink) -> linear sink slots (if sink > 0)
    //   [base, slots) -> cyclic ring of period (slots - base), where base = sink + ring_pad.
    std::vector<ValidSpan> out;
    const int64_t base = int64_t(sink) + int64_t(ring_pad);
    const int64_t period = slots - base;

    // 1. Sink span (always read when sink > 0; written while pos_begin < sink).
    if (sink > 0) {
      const int64_t s_end = std::min<int64_t>(pos_end, sink);
      if (s_end > 0) {
        const int64_t wb = std::min<int64_t>(pos_begin, s_end);
        const int64_t wl = std::max<int64_t>(0, s_end - wb);
        out.push_back({int(out.size()), 0, uint64_t(s_end) * rb, wl > 0, uint64_t(wb) * rb, uint64_t(wl) * rb});
      }
    }

    // 2. Cyclic ring portion: positions in [max(read_lo, sink), pos_end).
    const int64_t r_lo = std::max<int64_t>(read_lo, sink);
    const int64_t r_hi = pos_end;
    if (r_hi > r_lo && period > 0) {
      const int64_t r_span = r_hi - r_lo;
      const int64_t w_lo = std::max<int64_t>(pos_begin, sink);
      const int64_t w_hi = pos_end;
      const int64_t w_span = std::max<int64_t>(0, w_hi - w_lo);

      // Compute disjoint physical intervals in [base, slots).
      // If r_span >= period, every slot in [base, slots) is live: emit ONE non-overlapping span [base, slots).
      if (r_span >= period) {
        ValidSpan sp;
        sp.slice = int(out.size());
        sp.offset = uint64_t(base) * rb;
        sp.bytes = uint64_t(period) * rb;
        if (w_span >= period) {
          sp.has_write = true;
          sp.write_offset = uint64_t(base) * rb;
          sp.write_bytes = uint64_t(period) * rb;
        } else if (w_span > 0) {
          // Write spans a subset (may wrap across the ring end; cover its bounding physical span inside [base, slots)).
          const int64_t ws = op_sizing::kv_ring_slot_of(w_lo, slots, sink, ring_pad);
          sp.has_write = true;
          if (ws + w_span <= slots) {
            sp.write_offset = uint64_t(ws) * rb;
            sp.write_bytes = uint64_t(w_span) * rb;
          } else {
            sp.write_offset = uint64_t(base) * rb;
            sp.write_bytes = uint64_t(period) * rb;
          }
        }
        out.push_back(sp);
      } else {
        // r_span < period: maps to either 1 contiguous interval [s0, s0 + r_span) or 2 strictly disjoint intervals
        // [s0, slots) and [base, base + tail).
        struct RawSeg {
          int64_t slot_begin, slot_end;
          int64_t w_begin, w_end;
        };
        std::vector<RawSeg> segs;
        int64_t at = r_lo;
        while (at < r_hi) {
          const int64_t slot = op_sizing::kv_ring_slot_of(at, slots, sink, ring_pad);
          const int64_t len = std::min<int64_t>(r_hi - at, slots - slot);
          const int64_t wb = std::max(at, w_lo);
          const int64_t we = std::min(at + len, w_hi);
          const int64_t ws = (we > wb) ? op_sizing::kv_ring_slot_of(wb, slots, sink, ring_pad) : slot;
          const int64_t wl = (we > wb) ? (we - wb) : 0;
          segs.push_back({slot, slot + len, ws, ws + wl});
          at += len;
        }
        for (const RawSeg& sg : segs) {
          const bool hw = sg.w_end > sg.w_begin;
          out.push_back({int(out.size()), uint64_t(sg.slot_begin) * rb, uint64_t(sg.slot_end - sg.slot_begin) * rb,
                         hw, hw ? uint64_t(sg.w_begin) * rb : 0, hw ? uint64_t(sg.w_end - sg.w_begin) * rb : 0});
        }
      }
    }
    return out;
  }

  uint64_t valid_bytes(const ManifestRequest& req, const StepContext& step) const {
    uint64_t sum = 0;
    for (const auto& sp : valid_spans(req, step)) sum += sp.bytes;
    return sum;
  }
};

// Why a request's bound K/V geometry cannot size its caches: "" when it can, and when the request carries none (an
// unbound tree keeps the static sizing).  `target_caches`: the target K/V caches the manifest declares objects for;
// cache_home may name more (a model may keep some of its session's caches out of its manifest), never fewer, and
// names none unknown.  The geometry holds at least the positions the request's own sizing asks (its context, a
// round's headroom and a prefill's last row), and no round wider than its wide_rows.
inline std::string kv_geometry_refusal(const ManifestRequest& req, size_t target_caches) {
  if (!req.kv_geometry) return "";
  const SessionKvGeometry& g = *req.kv_geometry;
  const std::string at = "bound K/V geometry: ";
  if (g.kv_cap <= 0) return at + "no kv_cap (the positions the session's caches hold)";
  if (g.rows_cap <= 0) return at + "no rows_cap (the rows a prefill pass writes at once)";
  if (g.wide_rows <= 0) return at + "no wide_rows (the rows of the session's widest round)";
  if (req.phase == ManifestPhase::decode && req.round_rows > g.wide_rows) {
    return at + "a round of " + std::to_string(req.round_rows) + " rows is wider than its wide_rows " +
           std::to_string(g.wide_rows);
  }
  int64_t need = KvCache::request_context_cap(req);
  if (req.phase == ManifestPhase::prefill) need = std::max<int64_t>(need, req.pos_begin + int64_t(req.rows));
  if (g.kv_cap < need) {
    return at + "kv_cap " + std::to_string(g.kv_cap) + " holds fewer positions than the request needs (" +
           std::to_string(need) + ": context " + std::to_string(req.context) + " and a round's headroom)";
  }
  if (g.cache_home.size() < target_caches) {
    return at + "cache_home names " + std::to_string(g.cache_home.size()) + " caches; the manifest declares " +
           std::to_string(target_caches);
  }
  for (size_t i = 0; i < g.cache_home.size(); ++i) {
    if (g.cache_home[i] == KvHome::unknown) return at + "cache " + std::to_string(i) + " has no home";
  }
  return "";
}

// Per-visit recurrent state (causal ShortConv history window: (conv_taps - 1) frames x channels x dtype).
class RecurrentState {
 public:
  int channels = 0;
  int conv_taps = 0;
  flyx_dtype dtype = FLYX_DT_F32;

  uint64_t capacity_bytes(const ManifestRequest&) const {
    if (channels <= 0 || conv_taps <= 1) return 0;
    // The backend's ShortConv window is FLYX_ROUND_SLOTS rounds of (conv-1) frames (ShortConvBuf::win,
    // backends/cuda/runtime/state.cpp), and paged binding requires the object to hold exactly that.
    const uint64_t elems = uint64_t(FLYX_ROUND_SLOTS) * uint64_t(conv_taps - 1) * uint64_t(channels);
    return op_sizing::dense_tensor_bytes(elems, dtype);
  }

  // On a fresh prompt (pos_begin == 0), no prior history exists before the step writes it; the step allocates and
  // writes the whole window.  When prior positions exist, the full window is valid before and after the step.
  uint64_t valid_bytes(const ManifestRequest& req, const StepContext&) const { return capacity_bytes(req); }

  std::vector<ValidSpan> valid_spans(const ManifestRequest& req, const StepContext&) const {
    const uint64_t b = capacity_bytes(req);
    return {{0, 0, b, true, 0, b}};
  }
};

// Output logits / probabilities produced by the LM head: [head_rows, vocab_out] of `dtype`.
class Probabilities {
 public:
  int vocab_out = 0;
  flyx_dtype dtype = FLYX_DT_F32;

  uint64_t row_bytes() const { return op_sizing::dense_tensor_bytes(uint64_t(std::max(vocab_out, 0)), dtype); }

  uint64_t capacity_bytes(const ManifestRequest& req) const {
    const int r = req.phase == ManifestPhase::prefill ? 1 : std::max(req.round_rows, 1);
    return uint64_t(r) * row_bytes();
  }

  uint64_t valid_bytes(const ManifestRequest& req, const StepContext& step) const {
    if (req.phase == ManifestPhase::prefill && !step.is_last_slice) return 0;
    const int r = req.phase == ManifestPhase::prefill ? 1 : std::max(step.rows, 0);
    return uint64_t(r) * row_bytes();
  }
};

// How a step other than the embedding's reads the model's one embedding table (its embed_weights object), beside the
// weights of its own block: never; the rows of the step's tokens (a drafter's token gather); or any row, the whole
// table mapped (a tied head's GEMM or draft pick, whose candidate rows depend on the data).
enum class EmbedRead : uint8_t { none = 0, token_rows = 1, whole_table = 2 };

// A weight object owned by a leaf module (dense projection bundle, individual MoE expert or packed group, embed, head,
// or drafter weights).  Expert leaves carry their packed VA range id and byte offset inside the layer's expert range
// so group_size = 1 never wastes 2 MiB VMM granule padding per expert.
class WeightBlock {
 public:
  std::string name;
  ObjectKind kind = ObjectKind::dense_weights;
  uint64_t bytes = 0;
  flyx_dtype dtype = FLYX_DT_BF16;
  int part = 0;
  // Packed VA layout for contiguous sibling weights (e.g. a layer's experts packed back to back in one VA range).
  int packed_group_id = -1;
  uint64_t packed_offset = 0;
  // Optional routing / lookup metadata for host_read in-place byte calculation:
  int n_experts = 0;      // > 0 on expert weight blocks: total experts in the owning MoE layer
  int top_k = 0;          // > 0 on expert weight blocks: routed experts per row
  int expert_index = -1;  // >= 0 on an individual expert leaf
  double prior_heat = 0.0;  // model-declared routing prior weight for this expert (0 = uniform/unknown)
  int vocab_rows = 0;     // > 0 on embed_weights: total padded rows in token_embd.weight
  // drafter_weights only: the drafter's prefill context step reads this part (false: only its draft round does, so
  // a prefill never pulls it).  Each drafter part is its own object (part = its index among the drafter's weights).
  bool read_by_context = true;
  // drafter_weights only: the drafter's prefill context step reads the target's head_weights object (head.norm in
  // plain non-HC MTP context and kv-shared MTP context), so StepKind::drafter_context adds a read of head_weights.
  bool context_reads_target_head = false;
  // The embedding table this block's steps read as well (EmbedRead), never a copy: the generator names the embed
  // object in that step, once a step, with no bytes of its own.  head_weights: the head step (a tied head);
  // drafter_weights: the draft round (embed_read) and, for a part read_by_context, the prefill context step
  // (context_embed_read).  none (the default): the step reads its own weights alone, as before.
  EmbedRead embed_read = EmbedRead::none;
  EmbedRead context_embed_read = EmbedRead::none;

  uint64_t capacity_bytes(const ManifestRequest&) const { return bytes; }
  uint64_t valid_bytes(const ManifestRequest&, const StepContext&) const { return bytes; }

  // Expected bytes read when this weight object stays in host memory and is read in place over PCIe (host_read).
  uint64_t read_in_place_bytes(const StepContext& step) const {
    if (kind == ObjectKind::expert_group && n_experts > 0 && top_k > 0) {
      const double share = op_sizing::expected_expert_touch_share(step.rows, top_k, n_experts);
      return uint64_t(std::ceil(double(bytes) * share));
    }
    if (kind == ObjectKind::embed_weights && vocab_rows > 0) {
      return (bytes / uint64_t(vocab_rows)) * uint64_t(std::max(step.rows, 0));
    }
    return 0;  // 0 in StepUse::read_in_place_bytes means full `bytes`
  }
};

using PortData = std::variant<TokenIds, HiddenVector, KvCache, RecurrentState, Probabilities, WeightBlock>;

inline uint64_t port_capacity_bytes(const PortData& data, const ManifestRequest& req) {
  return std::visit([&](const auto& d) { return d.capacity_bytes(req); }, data);
}

inline uint64_t port_valid_bytes(const PortData& data, const ManifestRequest& req, const StepContext& step) {
  return std::visit([&](const auto& d) { return d.valid_bytes(req, step); }, data);
}

// A typed port declaration on a module node (input, output, or persistent state).
struct PortDecl {
  std::string name;
  PortData data;
  ObjectKind object_kind = ObjectKind::row_result;
  bool persistent = false;
  int part = 0;
  ObjectScope scope = ObjectScope::pass;
};

// A directed data-flow edge referencing a producer module's output port (producer owns the data; readers reference it).
struct PortEdge {
  int producer_node = -1;
  std::string producer_port;
  int consumer_node = -1;
  std::string consumer_port;
};

// ---- compute-time hook interface (stub returns unknown; planner pricing is paused) ----------

// How a leaf's compute time was established (owner-confirmed name from names.md: TimeCountedBy).
enum class TimeCountedBy : uint8_t { measurement = 0, physics_estimate = 1, unknown = 2 };

struct LeafComputeShape {
  int rows = 0;
  int64_t context_pos = 0;
  bool prefill = true;
  int expert_group_size = 0;
  double touched_expert_share = 1.0;
};

struct LeafComputeTime {
  double ms = 0.0;
  TimeCountedBy counted_by = TimeCountedBy::unknown;
};

// Read-only view of hardware speed measurements (core/plan/speed_table.h adapts to this without leaking core/plan/
// into core/interfaces/ or models/).
class SpeedTableView {
 public:
  virtual ~SpeedTableView() = default;
  virtual LeafComputeTime lookup_compute(const std::string& kernel, const LayerDims& dims, int rows,
                                         int64_t context_pos, bool prefill) const = 0;
  virtual LeafComputeTime lookup_pcie_transfer(uint64_t bytes, bool host_to_device, bool pinned) const = 0;
};

using ComputeTimeFn = std::function<LeafComputeTime(const LeafComputeShape&, const SpeedTableView*)>;

// Default stub: returns unknown until the planner resumes pricing over the tree.
inline LeafComputeTime unknown_compute_time(const LeafComputeShape&, const SpeedTableView*) {
  return {0.0, TimeCountedBy::unknown};
}

// ---- scratch sizing hooks per leaf ----------------------------------------------------------

using ScratchSizingFn = std::function<std::vector<WorkspaceOp>(int rows, bool prefill)>;
using CarrySizingFn = std::function<uint64_t(int rows, bool prefill)>;

// ---- module tree nodes ----------------------------------------------------------------------

enum class ModuleKind : uint8_t {
  model = 0,
  sequence = 1,
  loop = 2,
  layer = 3,
  attention = 4,
  moe = 5,
  mlp = 6,
  expert = 7,
  embed = 8,
  head = 9,
  norm = 10,
  shortconv = 11,
  loop_control = 12,
  residual_mix = 13,
  drafter = 14,
  region = 15,
  gdn = 16,
  per_layer_input = 17,
};

inline const char* module_kind_name(ModuleKind kind) {
  switch (kind) {
    case ModuleKind::model: return "model";
    case ModuleKind::sequence: return "sequence";
    case ModuleKind::loop: return "loop";
    case ModuleKind::layer: return "layer";
    case ModuleKind::attention: return "attention";
    case ModuleKind::moe: return "moe";
    case ModuleKind::mlp: return "mlp";
    case ModuleKind::expert: return "expert";
    case ModuleKind::embed: return "embed";
    case ModuleKind::head: return "head";
    case ModuleKind::norm: return "norm";
    case ModuleKind::shortconv: return "shortconv";
    case ModuleKind::loop_control: return "loop_control";
    case ModuleKind::residual_mix: return "residual_mix";
    case ModuleKind::drafter: return "drafter";
    case ModuleKind::region: return "region";
    case ModuleKind::gdn: return "gdn";
    case ModuleKind::per_layer_input: return "per_layer_input";
  }
  return "?";
}

struct ModuleNode {
  int id = -1;
  std::string name;
  ModuleKind kind = ModuleKind::model;
  int physical_layer = -1;  // >= 0 for layer-scoped nodes and their descendants
  int expert_index = -1;    // >= 0 for ModuleKind::expert leaves
  int iterations = 1;       // > 1 for ModuleKind::loop nodes (same weights, fresh per-iteration state)

  // Weights owned by this node/leaf (shared across loop iterations).
  std::vector<WeightBlock> weights;
  // Per-visit persistent states owned by this leaf (KV cache, ShortConv state).
  std::vector<PortDecl> states;
  // Typed I/O ports declared on this module.
  std::vector<PortDecl> inputs;
  std::vector<PortDecl> outputs;
  // Internal scratch (workspace ops) and intra-layer carry, computed from shared op-sizing functions.
  ScratchSizingFn scratch_fn;
  CarrySizingFn carry_fn;
  // Optional geometry & compute-time hook (defaults to unknown_compute_time stub).
  LayerDims dims;
  ComputeTimeFn compute_time_fn = unknown_compute_time;

  // Nested children in execution order.
  std::vector<ModuleNode> children;

  bool is_leaf() const { return children.empty(); }

  LeafComputeTime estimate_compute_time(const LeafComputeShape& shape, const SpeedTableView* speed = nullptr) const {
    return compute_time_fn ? compute_time_fn(shape, speed) : LeafComputeTime{0.0, TimeCountedBy::unknown};
  }
};

// ---- per-object location & subtree-inherited node placement ---------------------------------

// Where an object lives and who computes with it.  Compute follows location mechanically:
//   resident / streamed / lent / host_read -> GPU computes
//   host_compute                           -> CPU computes in host RAM (never pulled to GPU, zero PCIe weight traffic)
enum class ObjectLocation : uint8_t {
  resident = 0,
  streamed = 1,
  lent = 2,
  host_read = 3,
  host_compute = 4,
};

inline const char* object_location_name(ObjectLocation loc) {
  switch (loc) {
    case ObjectLocation::resident: return "resident";
    case ObjectLocation::streamed: return "streamed";
    case ObjectLocation::lent: return "lent";
    case ObjectLocation::host_read: return "host_read";
    case ObjectLocation::host_compute: return "host_compute";
  }
  return "?";
}

// Per-object execution target derived from ObjectLocation (or set explicitly by the planner):
//   gpu           -> GPU reads object from device VRAM (resident / streamed / lent)
//   gpu_host_read -> GPU reads object directly from pinned host memory over PCIe
//   cpu           -> CPU computes with this object in host RAM (e.g. cold MoE experts or future CPU attention)
enum class ComputeTarget : uint8_t {
  gpu = 0,
  gpu_host_read = 1,
  cpu = 2,
};

inline ComputeTarget compute_target_of(ObjectLocation loc) {
  switch (loc) {
    case ObjectLocation::host_compute: return ComputeTarget::cpu;
    case ObjectLocation::host_read: return ComputeTarget::gpu_host_read;
    default: return ComputeTarget::gpu;
  }
}

inline const char* compute_target_name(ComputeTarget target) {
  switch (target) {
    case ComputeTarget::gpu: return "gpu";
    case ComputeTarget::gpu_host_read: return "gpu_host_read";
    case ComputeTarget::cpu: return "cpu";
  }
  return "?";
}

// A placement rule attached to a tree node (or node selector) that inherits down to its entire subtree by default.
// Later rules win per field they set, so descending below a node (e.g. a layer's hot experts resident while cold
// experts are host_compute, or pass p's KV without dragging pass p' != p) overrides only that subtree.
struct TreePlacementRule {
  int node_id = -1;  // >= 0: matches this node and every object in its subtree (provenance ancestor)
  std::optional<ModuleKind> module_kind;
  std::optional<ObjectKind> object_kind;
  std::vector<int> physical_layers;  // empty: any
  std::vector<int> visits;           // empty: any (visit-scoped objects match their visit; weights match if unvisited)
  std::vector<int> passes;           // empty: any (loop pass index 0..n_passes-1)
  std::vector<int> experts;          // empty: any (expert indices covered by an expert_group object)
  std::vector<int> parts;            // empty: any

  ObjectLocation location = ObjectLocation::streamed;
  std::optional<uint8_t> hold_between_uses;
};

struct TreePlacementSpec {
  ObjectLocation default_location = ObjectLocation::streamed;
  int pull_ahead = 1;
  std::vector<TreePlacementRule> rules;
};

// ---- manifest generation options & output with provenance + CPU/GPU compute splits ----------

enum class StepGranularity : uint8_t {
  layer_visit = 0,  // Mode A: one step per layer visit per sub-batch (attention + MoE grouped)
  leaf = 1,         // Mode B: one step per leaf (attention and MoE as separate steps)
};

struct ManifestGenOptions {
  StepGranularity granularity = StepGranularity::layer_visit;
  // Experts grouped into one manifest expert_group object (0: use ManifestRequest::expert_group; 1: per-expert leaf
  // objects packed back-to-back in the layer's expert VA range; 8: today's 8-expert grid).
  int expert_group_size = 0;
  // Mode B: split layer dense weights into attention dense (part 0) and MoE dense (part 1) so each leaf pulls only
  // the dense weights it reads.
  bool split_layer_dense_in_leaf_mode = true;
  // Mode B: carry only loop_msg[3] (1 x R x H) on the Attention -> MoE edge (what MoE actually reads at
  // backends/cuda/regions/layers.cpp:3146) rather than all 4 slices (4 x R x H).
  bool compact_loop_msg_in_leaf_mode = true;
  // When false (default, matching what the paged CUDA backend actually maps in backends/cuda/runtime/state.cpp:348-380,
  // 940 and backends/cuda/runtime/paged/pass_hooks.cpp:141-146), MoE input staging uses the model-global moe_stage_size
  // (396 MiB at 32K / 99 MiB at 8192 on Inkling-2-Mini-NVFP4, because L20-L23 use Q8 MMQ).  When true, sizes per-layer
  // (325 MiB on NVFP4 layers L0-L19, 396 MiB on Q8 layers L20-L23) for what-if projections.
  bool per_layer_moe_stage_dtype = false;
  // Emit prefill drafter_context steps before head steps (matches architectures whose prefill_program runs
  // add_contexts before HeadBlock, e.g. Qwen3.5/3.8; false = head before drafter_context for post-norm taps).
  bool drafter_context_before_head = false;
  // Backend quantized a drafter's float weights to Q8_0 (e.g. draft_weights=q8), enabling Q8 GEMM scratch buffers.
  bool force_q8_workspace = false;
  // The load's unbound target view. Emit the same shared weight objects as execution, one per expert,
  // plus layer visits. No session, steps, workspace, placement or assumed K/V home exists at this point.
  bool target_weights_only = false;
};

// Where each generated ResourceObject came from in the model tree (1:1 with ResourceManifest::objects).
struct ObjectProvenance {
  int object_id = -1;
  int node_id = -1;
  ModuleKind node_kind = ModuleKind::model;
  std::vector<int> ancestor_node_ids;  // root -> ... -> node_id (enables subtree rule inheritance)
  int physical_layer = -1;
  int visit = -1;
  int pass = -1;
  int expert_begin = -1;   // >= 0 for expert_group objects: first expert index covered
  int expert_count = 0;    // number of experts covered (1 for per-expert leaves, 8 for 8-expert groups)
  int packed_group_id = -1;
  uint64_t packed_offset = 0;
};

enum class ComputeDevice : uint8_t {
  gpu = 0,
  cpu = 1,
  split_gpu_cpu = 2,
};

inline const char* compute_device_name(ComputeDevice dev) {
  switch (dev) {
    case ComputeDevice::gpu: return "gpu";
    case ComputeDevice::cpu: return "cpu";
    case ComputeDevice::split_gpu_cpu: return "split_gpu_cpu";
  }
  return "?";
}

// Per-step compute split derived mechanically from object locations (1:1 with ResourceManifest::steps).
// Objects marked host_compute are listed in cpu_objects and omitted from ResourceStep::uses so the GPU walk never
// pulls them and never bills PCIe weight traffic for them.
struct StepComputeSplit {
  int step_index = -1;
  ComputeDevice device = ComputeDevice::gpu;
  std::vector<int> gpu_objects;
  std::vector<int> cpu_objects;
  uint64_t cpu_weight_bytes = 0;
  uint64_t cpu_expected_read_bytes = 0;
  uint64_t row_handoff_bytes = 0;  // GPU -> CPU + CPU -> GPU row transfer when CPU computes part of a step
};

struct ResolvedTreePlacement {
  std::vector<ObjectLocation> locations;   // per manifest object id
  std::vector<uint8_t> hold_between_uses;  // per manifest object id
  int pull_ahead = 1;
};

// Shape of one visit before a session is bound. Weight sizes and expert ranges live only on ResourceObject.
struct TargetWeightVisit {
  int physical_layer = -1;
  int experts = 0, top_k = 0;
  uint64_t kv_row_bytes = 0;
  int window = 0, index_budget = 0;
};

struct GeneratedManifest {
  ResourceManifest manifest;
  std::vector<ObjectProvenance> provenance;
  std::vector<StepComputeSplit> step_splits;
  ResolvedTreePlacement placement;  // populated when a TreePlacementSpec was supplied to generate_manifest
  std::vector<TargetWeightVisit> target_visits;  // populated only for target_weights_only
};

// Resolve a TreePlacementSpec against a generated manifest's tree provenance, inheriting rules down subtrees.
inline ResolvedTreePlacement resolve_tree_placement(const GeneratedManifest& gen, const TreePlacementSpec& spec) {
  const size_t n = gen.manifest.objects.size();
  ResolvedTreePlacement out;
  out.locations.assign(n, spec.default_location);
  out.hold_between_uses.assign(n, 0);
  out.pull_ahead = std::max(spec.pull_ahead, 1);

  const auto contains_int = [](const std::vector<int>& xs, int v) {
    return std::find(xs.begin(), xs.end(), v) != xs.end();
  };

  for (const TreePlacementRule& rule : spec.rules) {
    for (size_t i = 0; i < n; ++i) {
      const ResourceObject& obj = gen.manifest.objects[i];
      const ObjectProvenance& prov = gen.provenance[i];

      if (rule.node_id >= 0 && !contains_int(prov.ancestor_node_ids, rule.node_id)) continue;
      if (rule.module_kind.has_value() && prov.node_kind != *rule.module_kind) continue;
      if (rule.object_kind.has_value() && obj.kind != *rule.object_kind) continue;
      if (!rule.physical_layers.empty() &&
          (prov.physical_layer < 0 || !contains_int(rule.physical_layers, prov.physical_layer)))
        continue;
      if (!rule.visits.empty()) {
        // Visit selector matches visit-owned objects of those visits, OR shared physical weights of layers visited
        // by those visits only when no visit-specific object_kind excludes them: here match exact visit >= 0.
        if (prov.visit < 0 || !contains_int(rule.visits, prov.visit)) continue;
      }
      if (!rule.passes.empty()) {
        // Pass selector: matches visit-scoped objects (KV, state, outputs) of the named pass(es), plus shared
        // layer weights belonging to a targeted layer/node subtree (never non-layer model objects like embed/head).
        if (prov.pass >= 0) {
          if (!contains_int(rule.passes, prov.pass)) continue;
        } else {
          if (prov.physical_layer < 0) continue;
        }
      }
      if (!rule.experts.empty()) {
        if (prov.expert_begin < 0 || prov.expert_count <= 0) continue;
        bool overlaps = false;
        for (int e : rule.experts) {
          if (e >= prov.expert_begin && e < prov.expert_begin + prov.expert_count) {
            overlaps = true;
            break;
          }
        }
        if (!overlaps) continue;
      }
      if (!rule.parts.empty() && !contains_int(rule.parts, obj.part)) continue;

      out.locations[i] = rule.location;
      if (rule.hold_between_uses.has_value()) out.hold_between_uses[i] = *rule.hold_between_uses;
    }
  }
  return out;
}

// ---- zero-copy session binding (model_tree.bind(session)) -----------------------------------
// Separates the immutable model blueprint (ModelTree: weights, layer topology, state slots, ports) from per-session
// dynamic state (session_id, valid KV prefix, KV cap, KV format, speculation). Binding a session produces a uniform
// view where Shared weights, Session KV/2-bit draft/recurrent states, and Pass activations share one object model.

struct SessionBinding {
  uint64_t session_id = 0;  // 0: primary/default session; >0: distinct session key for multi-session KV
  int64_t pos_begin = 0;    // tokens already resident/valid in session KV before this step
  int64_t context_cap = 0;  // allocated max_ctx of this session
  bool kv_fp8 = true;
  bool kv_draft = false;    // 2-bit strata draft KV active
  bool speculation = false;
  int expert_group_size = 8;
  // The K/V geometry the backend gave this session (null: unbound, the static sizing); make_request passes it on.
  std::shared_ptr<const SessionKvGeometry> kv_geometry;
};

struct BoundModelTree {
  const ModuleNode* tree = nullptr;
  SessionBinding session;

  bool valid() const { return tree != nullptr; }

  uint64_t resolve_key(ObjectKind kind, ObjectOwner owner, int part) const {
    const ObjectScope sc = default_object_scope(kind);
    return scoped_object_key(kind, owner, part, sc, sc == ObjectScope::session ? session.session_id : 0);
  }

  ManifestRequest make_request(int rows, bool is_decode_round, ManifestOrder order = ManifestOrder::pass_by_pass,
                               int sub_rows = 0, int pass_rows = 0) const {
    ManifestRequest req;
    req.phase = is_decode_round ? ManifestPhase::decode : ManifestPhase::prefill;
    req.order = order;
    req.rows = std::max(rows, 1);
    req.pass_rows = pass_rows > 0 ? pass_rows : req.rows;
    req.sub_rows = sub_rows;
    req.pos_begin = std::max<int64_t>(session.pos_begin, 0);
    req.context = std::max<int64_t>(session.context_cap, req.pos_begin + req.rows);
    req.session_id = session.session_id;
    req.round_rows = is_decode_round ? std::max(rows, 1) : 1;
    req.speculation = session.speculation;
    req.kv_fp8 = session.kv_fp8;
    req.kv_draft = session.kv_draft;
    req.expert_group = session.expert_group_size > 0 ? session.expert_group_size : 8;
    req.kv_geometry = session.kv_geometry;
    return req;
  }
};

inline BoundModelTree bind_model_tree(const ModuleNode& tree, const SessionBinding& session) {
  return BoundModelTree{&tree, session};
}

}  // namespace flyx::interfaces
