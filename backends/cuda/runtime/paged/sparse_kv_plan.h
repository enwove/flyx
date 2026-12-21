// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What SparseKvFetcher's two sparse KV homes share, in plain C++ (tested without a GPU:
// tests/backends/cuda/runtime/paged/paged_home_test.cpp).  The homes:
//   - Strata's exact K/V past a cache's device part in pageable host RAM (KvBuf::k_page): a VRAM tail ring the passes
//     write, a mapped bounce the round's selected pairs are gathered through, a mapped drain the rounds' rows leave by;
//   - a QSA layer's K/V in page-locked host memory (QsaCache::host_k): on the device its sink, its slot cache and a
//     ring, the groups a tile selects fetched into the slots (qsa_prepare), a wide prompt pass's whole home staged.
// Shared here: which tier a home sits in (home_tier); the runs of device cells a span of positions takes (KvRef's ring:
// for_each_cell_run), which every move between a home and its cells walks (SparseKvFetcher's move_home_rows: Strata's
// flush and reload, a QSA prompt pass's copies and resync); the bytes each side holds, one function for the dry sizing
// and the live allocation; and the order a staged prefetch issues in (the stage lane's calendar, copy_calendar.h).
// Each indexer keeps its own: Strata's pair selection, hot cache and in-graph host gather; QSA's group selection, slot
// cache and packed stores (q4_0 / k8v4 encode and decode), and the numerics of both.
#pragma once

#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/copy_calendar.h"
#include "core/interfaces/kv_indexer.h"
#include "flyx/kv_storage.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace flyx::cuda::paged {

// Every part below starts 256-byte aligned, as the buffers' parts always did.
constexpr size_t sparse_align(size_t n) { return (n + 255u) & ~size_t(255u); }

// ---- Tier -----------------------------------------------------------------------------------------
// The tier a cache's exact K/V sits in as the backend placed it: pageable RAM behind a tail ring and a mapped bounce
// (`pageable`: never read in place), page-locked memory a kernel reads in place (`host_in_place`: a QSA layer's home,
// Strata's positions past the device part in pinned memory, a host_read object), else the device.
constexpr interfaces::SparseKvTier home_tier(bool pageable, bool host_in_place) {
  if (pageable) return interfaces::SparseKvTier::pageable_staged;
  return host_in_place ? interfaces::SparseKvTier::pinned_zero_copy : interfaces::SparseKvTier::vram;
}

// ---- Runs of device cells (KvRef::slot_of) --------------------------------------------------------
// Positions [lo, hi) of a cache whose cells follow KvRef::slot_of (positions below `sink` in place, the others in turn
// in cells [sink + ring_pad, ring); ring 0: a cell a position), as runs of consecutive cells: f(first position, its
// cell, positions).  No run crosses `sink` or the ring's end, so each is one copy.  Cells: anything with ring, sink and
// slot_of(pos) (KvRef; a test's stand-in).
template <class Cells, class F>
void for_each_cell_run(const Cells& cells, int lo, int hi, F&& f) {
  for (int p = lo; p < hi;) {
    const int cell = cells.slot_of(p);
    const int end = cells.ring > 0 ? std::min(hi, p < cells.sink ? cells.sink : p + (cells.ring - cell)) : hi;
    f(p, cell, end - p);
    p = end;
  }
}

// ---- An indexer's traits ----------------------------------------------------------------------------
// Which indexer a home serves and what follows from it, beside the bytes it holds, as plain data the hot paths copy
// with the home:
//   - rebuildable: whether its index can be made again from the exact K/V alone.  Strata's low-bit codes are encoded
//     from the exact K (SparseKvFetcher::materialize_from_pageable, a restore's re-encode): a checkpoint or snapshot
//     may leave them out.  QSA's group keys are the model's own computation (StatePart::index, state_parts.h): every
//     checkpoint and snapshot keeps them.
//   - host_bytes: the exact rows the home keeps off the device, as allocated for it (a QSA home: qsa_home_bytes'
//     pinned parts; a Strata pageable home: its K's and V's planes from its origin to the capacity, and scales where
//     the home holds them).  0: not known (a view made without the capacity).
//   - device_bytes: the device cells the home moves its rows through that are its own (a Strata pageable home's tail
//     ring: tail_ring_bytes); 0 where they are the cache's own cells (a QSA layer's sink, slots and ring).
enum class KvIndexerKind : uint8_t { kNone = 0, kStrata = 1, kQsa = 2 };
constexpr bool indexer_rebuildable(KvIndexerKind kind) { return kind == KvIndexerKind::kStrata; }
struct KvIndexerTraits {
  KvIndexerKind kind = KvIndexerKind::kNone;
  bool rebuildable = false;
  size_t host_bytes = 0;
  size_t device_bytes = 0;
};
constexpr KvIndexerTraits indexer_traits(KvIndexerKind kind, size_t host_bytes, size_t device_bytes) {
  return {kind, indexer_rebuildable(kind), host_bytes, device_bytes};
}
static_assert(std::is_trivially_copyable_v<KvIndexerTraits>, "traits travel with the home by value");

// ---- A home --------------------------------------------------------------------------------------
// A sparse KV layer's exact rows off the device, as one view both homes give (SparseKvFetcher's strata_page_home,
// qsa_exact_home): positions from `origin` on, `row` bytes a position of K and of V, and for FP8 caches `nkv` scales a
// position beside them (ks, vs; null otherwise).  Strata's pageable layers start at their device part; a QSA layer's
// at 0 (its exact rows: a packed store's moves go through its own encode and decode).  Owns nothing.
struct SparseKvHome {
  uint8_t* k = nullptr;
  uint8_t* v = nullptr;
  float* ks = nullptr;
  float* vs = nullptr;
  size_t row = 0;
  int nkv = 0;
  int origin = 0;
  interfaces::SparseKvTier tier = interfaces::SparseKvTier::vram;
  KvIndexerTraits indexer;
  size_t at(int pos) const { return size_t(pos - origin) * row; }                 // a position's row, in bytes
  size_t scale_at(int pos) const { return size_t(pos - origin) * size_t(nkv); }  // its scales, in floats
};
static_assert(std::is_trivially_copyable_v<SparseKvHome>, "a home is a view the hot paths copy by value");

// The first position a move of [lo, hi) between a home and its cells touches: none before the home's origin (Strata's
// positions below the device part are never in the home).
inline int home_move_lo(const SparseKvHome& h, int lo) { return std::max(lo, h.origin); }

// ---- Bytes: one count for the dry sizing and the live allocation ---------------------------------
// Strata's mapped page gather (PageGatherCtx), the head of one mapped page-locked block: requests, the miss counter's
// word, bounce rows and bounce scales for `max_misses` missed pairs (K and V of two positions: 4 rows each); each
// pageable layer's round drain follows from `drains_at` on.
struct PageGatherLayout {
  size_t req = 0, cnt = 0, bounce_kv = 0, bounce_scale = 0;
  size_t drains_at = 0;  // the head's bytes
};
inline PageGatherLayout page_gather_layout_head(size_t max_misses, size_t head_bytes_most) {
  PageGatherLayout l;
  size_t off = 0;
  l.req = off;
  off += sparse_align(max_misses * sizeof(kv_storage::PageGatherReq));
  l.cnt = off;
  off += 256;
  l.bounce_kv = off;
  off += sparse_align(max_misses * 4 * head_bytes_most);
  l.bounce_scale = off;
  off += sparse_align(max_misses * 4 * sizeof(float));
  l.drains_at = off;
  return l;
}
inline PageGatherLayout page_gather_layout(size_t max_misses, int hd_most, int elem_most) {
  return page_gather_layout_head(max_misses, size_t(hd_most) * size_t(elem_most));
}

// A pageable layer's round drain (PageDrainLayer): `ring_entries` (kRing) entries of `wide_rows` rows, K's then V's,
// and for FP8 caches their scales.  Each part sparse_align'd.
struct PageDrainBytes {
  size_t kv = 0, scale = 0;  // one plane's (K's; V's the same)
  size_t total() const { return 2 * kv + 2 * scale; }
};
inline PageDrainBytes page_drain_bytes(int ring_entries, int wide_rows, size_t row, int nkv, bool fp8) {
  PageDrainBytes d;
  d.kv = sparse_align(size_t(ring_entries) * size_t(wide_rows) * row);
  d.scale = fp8 ? sparse_align(size_t(ring_entries) * size_t(wide_rows) * size_t(nkv) * sizeof(float)) : 0;
  return d;
}

// The VRAM tail ring SparseKvFetcher gives a pageable_staged layer: `slots` positions of K and of V (and scales).
struct TailRingBytes {
  size_t kv = 0, scale = 0;  // one plane's
  size_t total() const { return 2 * kv + 2 * scale; }
};
inline TailRingBytes tail_ring_bytes(int slots, size_t row, int nkv, bool fp8) {
  TailRingBytes t;
  t.kv = sparse_align(size_t(slots) * row);
  t.scale = fp8 ? sparse_align(size_t(slots) * size_t(nkv) * sizeof(float)) : 0;
  return t;
}

// The device staging SparseKvFetcher::materialize_from_pageable copies a pageable layer's exact rows through to encode
// its Strata codes: a chunk of positions at a time (16-aligned, Strata's tiles; at most kMaterializeChunk), K's and V's
// rows and an FP8 cache's scales.  A materialization spans no more than the session's capacity, so the chunk at the
// capacity bounds every chunk the session takes: the dry quote (quote_paged_draft: the capacity, the widest layer)
// and the fetcher's one reused buffer (the capacity, the layer's own dims) count it here.
constexpr int kMaterializeChunk = 4096;
constexpr int materialize_chunk_positions(int span) {
  return span <= 0 ? 0 : int(std::min<int64_t>(kMaterializeChunk, (int64_t(span) + 15) / 16 * 16));
}
struct MaterializeStagingBytes {
  size_t kv = 0, scale = 0;  // one plane's (K's; V's the same)
  size_t total() const { return size_add(size_mul(2, kv), size_mul(2, scale)); }
};
inline MaterializeStagingBytes materialize_staging_bytes(int positions, size_t row, int nkv, bool fp8) {
  MaterializeStagingBytes b;
  if (positions <= 0 || row == 0) return b;
  b.kv = sparse_align(size_mul(size_t(positions), row));
  b.scale = fp8 ? sparse_align(size_mul(size_mul(size_t(positions), size_t(std::max(nkv, 0))), sizeof(float))) : 0;
  return b;
}

// A QSA layer's home in page-locked memory: every position's K and V rows as its store keeps them (k_row, v_row:
// qsa_host_k_row / qsa_host_v_row) and a scaled (FP8/NVFP4) cache's scales, each part as flyx_seq::host_alloc takes it.
// alloc_state allocates these parts and the pinned budget's split counts pinned(): one count.
struct QsaHomeBytes {
  size_t k = 0, v = 0;
  size_t scale_floats = 0;  // each of K's and V's; 0 for a binary16 cache
  size_t pinned() const {
    size_t n = size_add(checkpoint_align(k), checkpoint_align(v));
    if (scale_floats) n = size_add(n, size_mul(2, checkpoint_align(size_mul(scale_floats, sizeof(float)))));
    return n;
  }
};
inline QsaHomeBytes qsa_home_bytes(int cap, int k_row, int v_row, int nkv, bool scaled) {
  QsaHomeBytes h;
  h.k = size_mul(size_t(std::max(cap, 0)), size_t(std::max(k_row, 0)));
  h.v = size_mul(size_t(std::max(cap, 0)), size_t(std::max(v_row, 0)));
  h.scale_floats = scaled ? size_mul(size_t(std::max(cap, 0)), size_t(std::max(nkv, 0))) : 0;
  return h;
}

// A Strata pageable home's bytes (KvIndexerTraits): K's and V's planes for positions [origin, cap) of `row` bytes
// (flyx_seq::tiered_alloc's pageable_alloc_raw, each plane its own allocation), their scales where the home holds them
// (`scales_in_home`: the paged runtime's objects hold them beside the rows; the legacy tiers keep them in ks_host), and
// its VRAM tail ring of `ring_slots` positions (tail_ring_bytes).
inline KvIndexerTraits strata_home_traits(int cap, int origin, size_t row, int nkv, bool scales_in_home,
                                          int ring_slots) {
  const size_t positions = size_t(std::max(cap - origin, 0));
  size_t host = size_mul(2, size_mul(positions, row));
  if (scales_in_home) host = size_add(host, size_mul(2, size_mul(size_mul(positions, size_t(std::max(nkv, 0))),
                                                                  sizeof(float))));
  const size_t device = ring_slots > 0 ? tail_ring_bytes(ring_slots, row, nkv, scales_in_home).total() : 0;
  return indexer_traits(KvIndexerKind::kStrata, cap > 0 ? host : 0, device);
}

// A QSA home's bytes (KvIndexerTraits): qsa_home_bytes' pinned parts at the capacity; its device cells are the cache's.
inline KvIndexerTraits qsa_home_traits(int cap, int host_k_row, int host_v_row, int nkv, bool scaled) {
  const size_t host = cap > 0 ? qsa_home_bytes(cap, host_k_row, host_v_row, nkv, scaled).pinned() : 0;
  return indexer_traits(KvIndexerKind::kQsa, host, 0);
}

// ---- Shadow accounting: what a home reports against what was allocated -------------------------------
// The bytes an allocation took for a home where they are known (kUnknownBytes: that side not measured).  A home
// matches where every measured side equals its traits; nothing is changed either way (the shadow step before the
// homes' own allocation moves here: the tiers' VMM and stage lane, QsaCache in alloc_state).
inline constexpr size_t kUnknownBytes = ~size_t(0);
struct HomeAllocated {
  size_t host = kUnknownBytes;
  size_t device = kUnknownBytes;
};
inline bool home_bytes_match(const KvIndexerTraits& t, const HomeAllocated& a) {
  return (a.host == kUnknownBytes || a.host == t.host_bytes) &&
         (a.device == kUnknownBytes || a.device == t.device_bytes);
}

// A session's sparse homes summed by indexer: the budget query both homes answer the same way.
struct SparseHomeBudget {
  size_t host[3] = {}, device[3] = {};  // by KvIndexerKind
  size_t homes[3] = {};
  void add(const KvIndexerTraits& t) {
    const size_t k = size_t(t.kind) % 3;
    host[k] = size_add(host[k], t.host_bytes);
    device[k] = size_add(device[k], t.device_bytes);
    ++homes[k];
  }
  size_t host_total() const { return size_add(size_add(host[0], host[1]), host[2]); }
  size_t device_total() const { return size_add(size_add(device[0], device[1]), device[2]); }
};

// A wide prefill pass's QSA staging (flyx_bmodel::qsa_stage_*): per slot K's and V's rows, an FP8 cache's scales, and a
// packed store's encoded chunks; then the stage map.  Offsets from the block's start (kNoPart: a part of 0 bytes, no
// pointer); qsa_stage_layout_bytes (the dry count) and ensure_qsa_stage (the allocation) both lay it out here.
struct QsaStageLayout {
  static constexpr size_t kNoPart = ~size_t(0);
  static constexpr int kSlots = 2;
  size_t k[kSlots] = {kNoPart, kNoPart}, v[kSlots] = {kNoPart, kNoPart};
  size_t ks[kSlots] = {kNoPart, kNoPart}, vs[kSlots] = {kNoPart, kNoPart};
  size_t enc_k[kSlots] = {kNoPart, kNoPart}, enc_v[kSlots] = {kNoPart, kNoPart};
  size_t map = kNoPart;
  size_t bytes = 0;
};
inline QsaStageLayout qsa_stage_layout(int slots, size_t kv_bytes, size_t scale_bytes, size_t enc_k_bytes,
                                       size_t enc_v_bytes, size_t map_bytes) {
  QsaStageLayout l;
  size_t off = 0;
  auto take = [&](size_t bytes) {
    const size_t at = bytes ? off : QsaStageLayout::kNoPart;
    off = size_add(off, sparse_align(bytes));
    return at;
  };
  for (int i = 0; i < std::min(slots, QsaStageLayout::kSlots); ++i) {
    l.k[i] = take(kv_bytes);
    l.v[i] = take(kv_bytes);
    if (scale_bytes) {
      l.ks[i] = take(scale_bytes);
      l.vs[i] = take(scale_bytes);
    }
    if (enc_k_bytes) l.enc_k[i] = take(enc_k_bytes);
    if (enc_v_bytes) l.enc_v[i] = take(enc_v_bytes);
  }
  l.map = take(map_bytes);
  l.bytes = off;
  return l;
}

// ---- A QSA layer's group and kept groups: the planner's spec -----------------------------------------
// The selection a QSA attention block makes, as the planner describes it: KvIndexerSpec::grouped_indexer_of_budget of
// the block's group and token budget (the model's manifest, models/qwen4exp/model_tree.cpp, and the step work model,
// core/plan/step_work.cpp, build it from the flyx_block fields bind copies into AttnBlock::group / budget).  The
// backend's sink (kv_storage::qsa_sink == the spec's sparse_from_tokens), a packed store's exact window and a
// checkpoint's window (keep * group == budget_tokens) and the staging's sizing read group and keep here, so they are
// the spec's.  A budget that is not whole groups (a load's bind refuses it; shape_blocks, the dry estimate's bind, does
// not check) is no selection here either ({0, 0}: the cache is not hosted), as the spec is invalid and the planner
// prices no saving: never floor(budget / group) groups the planner does not count.
struct QsaGroupKeep {
  int group = 0, keep = 0;
};
inline QsaGroupKeep qsa_group_keep(int group, int token_budget) {
  const interfaces::KvIndexerSpec s = interfaces::KvIndexerSpec::grouped_indexer_of_budget(group, token_budget);
  return s.valid() ? QsaGroupKeep{s.block_tokens, s.keep_blocks} : QsaGroupKeep{};
}

// ---- Which device positions a cache's placement reads ----------------------------------------------
// A target cache's own entry where the layout gives one a cache (flyx_seq::device_positions_per_cache, by target
// order), else the sequence's one (`scalar`); a drafter's cache (target_ord < 0) is whole on the device (`cap`).
// alloc_state places a cache by this and checkpoint_slot_bytes sizes its checkpoint copy by this: one rule, so a
// checkpoint holds the QSA window alloc_state's hosting gives it (the sequence's scalar, the least of the tiered
// caches' parts, says nothing of a QSA cache's own part).
inline int cache_device_positions(const std::vector<int>& per_cache, int target_ord, int scalar, int cap) {
  if (target_ord < 0) return cap;
  if (size_t(target_ord) < per_cache.size()) return per_cache[size_t(target_ord)];
  return scalar;
}

// ---- A staged prefetch's order ----------------------------------------------------------------------
// The items of a stage order that each take staging slot i % slots (QSA's wide-pass staging: a layer an item, two
// slots), as the stage lane's calendar encodes a staging (copy_calendar.h: space 1 + slot, [0, 1)), so calendar::waits
// says what each item's copy waits for (the item that last held its slot) and calendar::startable which items may start
// once earlier ones are given back: the rule Strata's stage lane runs.  `out` keeps its capacity across passes.
inline void staged_slot_uses(size_t items, int slots, std::vector<calendar::Use>* out) {
  out->clear();
  const size_t n_slots = size_t(std::max(slots, 1));
  for (size_t i = 0; i < items; ++i) out->push_back({1 + int(i % n_slots), 0, 1, 0});
}

}  // namespace flyx::cuda::paged
