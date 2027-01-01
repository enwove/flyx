// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Model as a nested object tree (core/interfaces/model_tree.h): generic types for representing any model as a
// hierarchy of modules (model -> embed, sequences, loop nodes, layers -> attention, MoE -> per-expert leaves, MLP,
// drafter, head), with typed ports (classes whose capacity and step-valid sizes follow from types x dims x rows),
// producer-owned edges, and leaf-owned weights and scratch (sized via core/interfaces/op_sizing.h).
//
// Traversing a ModelTree emits a flat ResourceManifest (core/interfaces/resource_manifest.h) and target visit
// summaries so the walk (core/plan/resource_walk.h) and paged executor below it stay unchanged.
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

// The span a step's rows take in an object that keeps `row_bytes` a row; written too with `write`.
inline ValidSpan step_rows_span(const StepContext& step, uint64_t row_bytes, bool write) {
  const uint64_t bytes = uint64_t(std::max(step.rows, 0)) * row_bytes;
  const uint64_t off = uint64_t(std::max(step.slice_row_begin, 0)) * row_bytes;
  return {step.slice, off, bytes, write, write ? off : 0, write ? bytes : 0};
}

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
    return step_rows_span(step, row_bytes(), false).bytes;
  }

  std::vector<ValidSpan> valid_spans(const ManifestRequest&, const StepContext& step, bool write) const {
    return {step_rows_span(step, row_bytes(), write)};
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
    return step_rows_span(step, row_bytes(), false).bytes;
  }

  std::vector<ValidSpan> valid_spans(const ManifestRequest&, const StepContext& step, bool write) const {
    return {step_rows_span(step, row_bytes(), write)};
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
// sink prefix and ring_pad matching KvRef::slot_of in backends/cuda/kernels/launchers/kv.cuh).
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
  int layers = 1;   // caches stacked in one plane, each total_slots positions (a DFlash2's or DSpine's drafter layers)
  // The rows_cap the unbound sizing assumes for a ring (the backend session's default before plan lowering).  A bound
  // request ignores it: the session's own rows_cap and wide_rows size the ring.
  int64_t ring_session_rows_cap = op_sizing::kDefaultRingSessionRowsCap;
  // True when this cache honors ManifestRequest::kv_format (e.g., global FLYX_BLOCK_ATTN visits, all
  // FLYX_BLOCK_REL_ATTN visits, and stacked DFlash2 / DSpine drafter caches: backends/cuda/loader/bind.cpp).
  // Set false for caches whose kernel requires binary16 (FLYX_BLOCK_ATTN sliding-window layers and DSpark caches).
  bool allow_scaled = true;
  bool is_draft_2bit = false;  // true: KV indexer state (e.g. 2-bit strata draft kv_draft); false: exact K/V (kv_exact)
  // True when this KV indexer can be reconstructed on demand from kv_exact (e.g. Strata 2-bit FWHT+quant), so it may
  // stay completely unallocated (0 bytes VRAM/Host) while Exact mode is active; false for hidden-projected indexers
  // (e.g. QSA Lightning Indexer) that must be written to host during prefill even when GPU-empty.
  bool rebuildable_from_kv = true;
  int indexer_bits = 2;  // quantization width for Strata-family indexers (2..4)

  // A FLYX_BLOCK_ATTN's cache: a sliding window's stays binary16 (its per-head kernel reads that), a global one
  // follows the request.
  static KvCache of_attention(int n_kv, int head_dim, int window) {
    KvCache kv;
    kv.n_kv = n_kv;
    kv.head_dim = head_dim;
    kv.window = window;
    kv.allow_scaled = window <= 0;
    return kv;
  }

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

  // The format it keeps, and one position's bytes, where the sessions ask for `asked`.
  kv_storage::KvFormat format(kv_storage::KvFormat asked) const {
    return (!is_draft_2bit && allow_scaled) ? asked : kv_storage::KvFormat::binary16;
  }
  uint64_t row_bytes(kv_storage::KvFormat asked) const {
    if (is_draft_2bit) return op_sizing::kv_draft_2bit_row_bytes(n_kv, head_dim);
    return op_sizing::kv_exact_row_bytes(n_kv, head_dim, format(asked));
  }
  kv_storage::KvFormat format(const ManifestRequest& req) const { return format(req.kv_format); }
  uint64_t row_bytes(const ManifestRequest& req) const { return row_bytes(req.kv_format); }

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

  uint64_t capacity_bytes(const ManifestRequest& req) const {
    if (is_draft_2bit) return draft_layout(req).total_bytes;
    return uint64_t(std::max(layers, 1)) * uint64_t(std::max<int64_t>(total_slots(req), 0)) * row_bytes(req);
  }

  // Exact non-overlapping physical slot spans touched by `step` ([read_lo, pos_end) read, [pos_begin, pos_end) written),
  // honoring sink, ring_pad, and KvRef::slot_of wrapping without double-counting when the step spans >= ring period.
  // A request whose prompt's passes share its bind (ManifestRequest::prompt_begin) reads from its prompt's first row.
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
    const int64_t first_read = req.prompt_begin >= 0 ? std::min(pos_begin, req.prompt_begin) : pos_begin;
    const int64_t read_lo = (!is_draft_2bit && window > 0) ? std::max<int64_t>(0, first_read - window + 1) : 0;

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
// round's headroom and a prefill's last row), no round wider than its wide_rows, and with a hosted cache no prefill
// step of more rows than rows_cap (its ring of device cells: the backend runs a wider pass in pieces).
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
  if (req.phase == ManifestPhase::prefill && g.has_hosted_cache()) {
    int rows = req.pass_rows > 0 ? std::min(req.rows, req.pass_rows) : req.rows;
    if (req.order == ManifestOrder::layer_by_layer && req.sub_rows > 0) rows = std::min(rows, req.sub_rows);
    if (rows > g.rows_cap) {
      return at + "a pass of " + std::to_string(rows) + " rows is wider than a hosted cache's ring (rows_cap " +
             std::to_string(g.rows_cap) + ")";
    }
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
    // backends/cuda/runtime/session_state.cpp), and paged binding requires the object to hold exactly that.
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
  // > 0 on sparse-lookup drafter_weights (e.g., DFlash2 selector codebooks): bytes read in place per draft step
  // (0: whole object read in place).
  uint64_t sparse_read_bytes_per_step = 0;
  // drafter_weights only: > 0 on a part of a drafter that drafts a step at a time (an MTP's), what one draft step reads
  // of it (ResourceObject::draft_step_bytes); 0: a block drafter's part, which its one pass a round reads.
  uint64_t draft_step_bytes = 0;
  // drafter_weights only: of draft_step_bytes, a head of the drafter's own that each step picks its draft through
  // whole, and its rows: the generator prices the step's pick as the backend binds it (ManifestGenOptions::
  // draft_pick_rows).
  uint64_t draft_head_bytes = 0;
  int draft_head_rows = 0;
  // drafter_weights only: the drafter's prefill context step reads this part (false: only its draft round does, so
  // a prefill never pulls it).  Each drafter part is its own object (part = its index among the drafter's weights).
  bool read_by_context = true;
  // drafter_weights only: a round's context step of this part may wait for a later round that drafts
  // (ResourceObject::context_may_wait).
  bool context_may_wait = false;
  // drafter_weights only: the drafter's prefill context step reads the target's head_weights object (head.norm in
  // plain non-HC MTP context and kv-shared MTP context), so StepKind::drafter_context adds a read of head_weights.
  bool context_reads_target_head = false;
  // drafter_weights only: the drafter picks its drafts through the target's head_weights object, so
  // StepKind::drafter_round reads what a pick reads of it (ManifestGenOptions::draft_pick_rows), once a draft step
  // where this part has draft_step_bytes.
  bool draft_reads_target_head = false;
  // The embedding table this block's steps read as well (EmbedRead), never a copy: the generator names the embed
  // object in that step, once a step, with no bytes of its own.  head_weights: the head step (a tied head);
  // drafter_weights: the draft round (embed_read) and, for a part read_by_context, the prefill context step
  // (context_embed_read).  none (the default): the step reads its own weights alone, as before.
  EmbedRead embed_read = EmbedRead::none;
  EmbedRead context_embed_read = EmbedRead::none;

  uint64_t capacity_bytes(const ManifestRequest&) const { return bytes; }
  uint64_t valid_bytes(const ManifestRequest&, const StepContext&) const { return bytes; }

  // Expected bytes read when this weight object stays in host memory and is read in place over PCIe (host_read).
  // A prompt pass's experts are read once a slice of its MoE rows (op_sizing::moe_prefill_slices): each slice's
  // GEMMs read, or copy to the device, the experts that slice routes to.
  uint64_t read_in_place_bytes(const StepContext& step) const {
    if (kind == ObjectKind::expert_group && n_experts > 0 && top_k > 0) {
      const bool prefill = step.phase == ManifestPhase::prefill;
      const int slices = op_sizing::moe_prefill_slices(step.rows, prefill, dtype == FLYX_DT_GGML_MXFP4);
      double share = 0.0;
      for (int k = 0; k < slices; ++k) {
        const int rows = slices > 1 ? std::min(op_sizing::kMoePrefillSliceRows,
                                               step.rows - k * op_sizing::kMoePrefillSliceRows)
                                    : step.rows;
        share += op_sizing::expected_expert_touch_share(rows, top_k, n_experts);
      }
      return uint64_t(std::ceil(double(bytes) * share));
    }
    if (kind == ObjectKind::embed_weights && vocab_rows > 0) {
      return (bytes / uint64_t(vocab_rows)) * uint64_t(std::max(step.rows, 0));
    }
    if (kind == ObjectKind::drafter_weights && sparse_read_bytes_per_step > 0 && bytes > 0) {
      const uint64_t steps = uint64_t(std::max(step.rows, 1));
      return sparse_read_bytes_per_step >= bytes / steps ? bytes : sparse_read_bytes_per_step * steps;
    }
    return 0;  // 0 in StepUse::read_in_place_bytes means full `bytes`
  }
};

using PortData = std::variant<TokenIds, HiddenVector, KvCache, RecurrentState, Probabilities, WeightBlock>;

// A typed port declaration on a module node (input, output, or persistent state).
struct PortDecl {
  std::string name;
  PortData data;
  ObjectKind object_kind = ObjectKind::row_result;
  bool persistent = false;
  int part = 0;
  ObjectScope scope = ObjectScope::pass;
};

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
  // drafter only: the K/V that each draft step of a drafter that drafts a step at a time attends over and that the
  // backend keeps in the sequence beside every object of the manifest (an MTP layer's own attention): the drafters'
  // round step reads it once a draft step (ResourceStep::draft_step_kv_bytes).
  std::vector<KvCache> draft_step_kv;
  // Typed I/O ports declared on this module.
  std::vector<PortDecl> inputs;
  std::vector<PortDecl> outputs;
  // Internal scratch (workspace ops) and intra-layer carry, computed from shared op-sizing functions.
  ScratchSizingFn scratch_fn;
  CarrySizingFn carry_fn;
  // Optional geometry metadata.
  LayerDims dims;
  // model only: what the workspace its steps share is sized from, for a generator that sizes steps from the tree alone.
  std::shared_ptr<const op_sizing::GenericWorkspaceDims> workspace;

  // Nested children in execution order.
  std::vector<ModuleNode> children;
};

// ---- per-object location --------------------------------------------------------------------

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

// ---- manifest generation options & output ---------------------------------------------------

struct ManifestGenOptions {
  // Experts grouped into one manifest expert_group object (0: use ManifestRequest::expert_group; 1: per-expert leaf
  // objects packed back-to-back in the layer's expert VA range; 8: today's 8-expert grid).
  int expert_group_size = 0;
  // Emit prefill drafter_context steps before head steps (matches architectures whose prefill_program runs
  // add_contexts before HeadBlock, e.g. Qwen3.5/3.8; false = head before drafter_context for post-norm taps).
  bool drafter_context_before_head = false;
  // Backend quantized a drafter's float weights to Q8_0 (e.g. draft_weights=q8), enabling Q8 GEMM scratch buffers.
  bool force_q8_workspace = false;
  // What a drafter's pick through a head reads of it (flyx_backend_abilities::draft_pick_rows): > 0, the backend scans
  // a 1-bit copy of the head that the drafter's parts' bound bytes hold and scores this many of its rows for each row
  // drafted; 0, the whole head, once a pass.
  int draft_pick_rows = 0;
  // The load's unbound target view. Emit the same shared weight objects as execution, one per expert,
  // plus layer visits. No session, steps, workspace, placement or assumed K/V home exists at this point.
  bool target_weights_only = false;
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
  std::vector<TargetWeightVisit> target_visits;  // populated only for target_weights_only
};

// ---- zero-copy session binding (model_tree.bind(session)) -----------------------------------
// Separates the immutable model blueprint (ModelTree: weights, layer topology, state slots, ports) from per-session
// dynamic state (session_id, valid KV prefix, KV cap, KV format, speculation). Binding a session produces a uniform
// view where Shared weights, Session KV/2-bit draft/recurrent states, and Pass activations share one object model.

struct SessionBinding {
  uint64_t session_id = 0;  // 0: primary/default session; >0: distinct session key for multi-session KV
  int64_t pos_begin = 0;    // tokens already resident/valid in session KV before this step
  int64_t context_cap = 0;  // allocated max_ctx of this session
  kv_storage::KvFormat kv_format = kv_storage::KvFormat::fp8;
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
    req.kv_format = session.kv_format;
    req.kv_draft = session.kv_draft;
    req.expert_group = session.expert_group_size > 0 ? session.expert_group_size : 8;
    req.kv_geometry = session.kv_geometry;
    return req;
  }
};

}  // namespace flyx::interfaces
