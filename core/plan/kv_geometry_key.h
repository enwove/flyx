// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The bound session's K/V geometry (interfaces::SessionKvGeometry, ManifestRequest::kv_geometry) as part of a cache
// key.  Every runtime cache whose entries were sized under one geometry (UnifiedPlanner's decode layout and wide plans,
// PlanAllocator's compiled walks and its bound state) keys its entries apart by it, so a plan, a walk or a bound layout
// made for one session's caches (the paged slots' owner, a FLYX_PAGED_KV_OFF session in its own memory, another kv_cap,
// rows_cap or wide_rows) is never served to another session, whatever their session_id.
//
// Identity, not a hash a round: KvGeometryInterner resolves a geometry pointer by content once, the first time it sees
// that pointer (one content hash and a compare against the geometries it already holds), and from then on by pointer
// alone.  It holds every pointer it resolved, so no other geometry can take that address while the pointer is known
// (no ABA).  A key holds the canonical geometry of its content: equal keys <=> equal content, compared by pointer, and
// a cache entry's key keeps its geometry alive as long as the entry.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/interfaces/resource_manifest.h"

namespace flyx::plan {

// The same geometry: one object, or equal fields (null equals only null).  The physical layout only: the price the
// geometry carries (hosted_round_row_bytes, hosted_prompt_row_bytes) is left out, so a fresher quote of the same layout
// shares its canonical geometry and PlanAllocator's walks and bound state (no rebinding per quote).  A cache whose
// entries were priced under the quote keys it apart, KvGeometryPrice.
inline bool same_kv_geometry_content(const interfaces::SessionKvGeometry* a, const interfaces::SessionKvGeometry* b) {
  if (a == b) return true;
  if (!a || !b) return false;
  return a->kv_cap == b->kv_cap && a->rows_cap == b->rows_cap && a->wide_rows == b->wide_rows &&
         a->draft_ring_slots == b->draft_ring_slots && a->cache_home == b->cache_home &&
         a->draft_home == b->draft_home && a->paged_kv_mode == b->paged_kv_mode;
}

// The same manifest request: every field a manifest is built from, the K/V geometry by content.
inline bool same_manifest_request(const interfaces::ManifestRequest& a, const interfaces::ManifestRequest& b) {
  return a.phase == b.phase && a.order == b.order && a.rows == b.rows && a.pass_rows == b.pass_rows &&
         a.sub_rows == b.sub_rows && a.pos_begin == b.pos_begin && a.context == b.context &&
         a.session_id == b.session_id && a.round_rows == b.round_rows && a.speculation == b.speculation &&
         a.kv_format == b.kv_format && a.kv_draft == b.kv_draft && a.kv_indexed == b.kv_indexed &&
         a.expert_group == b.expert_group && a.graph_kernel_nodes == b.graph_kernel_nodes &&
         a.gather_rows == b.gather_rows && a.ring_slots == b.ring_slots && a.ring_slot_bytes == b.ring_slot_bytes &&
         a.prompt_begin == b.prompt_begin && same_kv_geometry_content(a.kv_geometry.get(), b.kv_geometry.get());
}

// Hash of every field same_kv_geometry_content compares; 0 only for null.
inline uint64_t kv_geometry_content_hash(const interfaces::SessionKvGeometry* g) {
  if (!g) return 0;
  auto mix = [](uint64_t h, uint64_t v) {
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    v ^= v >> 31;
    return (h ^ v) * 0x100000001b3ull + (h >> 29);
  };
  uint64_t h = mix(0x6b76676f6d657472ull, uint64_t(g->kv_cap));
  h = mix(h, uint64_t(uint32_t(g->rows_cap)) | (uint64_t(uint32_t(g->wide_rows)) << 32));
  h = mix(h, uint64_t(g->draft_ring_slots));
  h = mix(h, uint64_t(g->cache_home.size()));
  for (interfaces::KvHome home : g->cache_home) h = mix(h, uint64_t(home));
  h = mix(h, uint64_t(g->draft_home.size()));
  for (interfaces::KvHome home : g->draft_home) h = mix(h, uint64_t(home));
  h = mix(h, uint64_t(g->paged_kv_mode));
  return h | 1;
}

// The price a geometry carries for the planner: the hosted caches' fetch quote per row past the native dense prefix
// (SessionKvGeometry::hosted_*_row_bytes), zero where no cache is hosted_qsa (nothing then reads it).  Compared by
// value, never through the interner: the canonical geometry of a key may hold an older quote of the same layout, so a
// price is always read from the request's own geometry and keyed with this.
struct KvGeometryPrice {
  uint64_t hosted_round_row_bytes = 0;
  uint64_t hosted_prompt_row_bytes = 0;
  bool operator==(const KvGeometryPrice&) const = default;
};

inline KvGeometryPrice kv_geometry_price_of(const interfaces::SessionKvGeometry* g) {
  if (!g || !g->has_hosted_cache()) return {};
  return KvGeometryPrice{g->hosted_round_row_bytes, g->hosted_prompt_row_bytes};
}

// A cache key's geometry part: the canonical geometry of its content (null: the request carried none, the static
// sizing) and that content's hash.  Compared by pointer: an interner gives equal content one pointer.
struct KvGeometryKey {
  std::shared_ptr<const interfaces::SessionKvGeometry> geometry;
  uint64_t hash = 0;
  bool operator==(const KvGeometryKey& o) const noexcept { return geometry == o.geometry; }
};

// Resolves geometry pointers to KvGeometryKey.  A pointer it has resolved before costs a pointer compare per pointer
// it holds (a handful: one per live session geometry), never a hash or a walk over cache_home; a new pointer costs one
// content resolution (resolutions() counts them).  Not thread-safe: one per planner or allocator, like their caches.
class KvGeometryInterner {
 public:
  // The key of `g`, valid until the next call.
  const KvGeometryKey& key_of(const std::shared_ptr<const interfaces::SessionKvGeometry>& g) {
    if (!g) return null_key_;
    for (const Alias& a : aliases_)
      if (a.in == g) return a.key;
    ++resolutions_;
    KvGeometryKey key{g, kv_geometry_content_hash(g.get())};
    for (const Alias& a : aliases_) {
      if (a.key.hash == key.hash && same_kv_geometry_content(a.key.geometry.get(), g.get())) {
        key = a.key;  // the canonical geometry of this content
        break;
      }
    }
    // Bounded: the oldest pointer is forgotten (a later sight of it resolves again; the keys already made keep their
    // own canonical geometry alive, so none of them can be matched by a newcomer at its address).
    if (aliases_.size() >= kMaxAliases) aliases_.erase(aliases_.begin());
    aliases_.push_back(Alias{g, std::move(key)});
    return aliases_.back().key;
  }

  void clear() { aliases_.clear(); }

  uint64_t resolutions() const { return resolutions_; }

 private:
  static constexpr size_t kMaxAliases = 32;
  struct Alias {
    std::shared_ptr<const interfaces::SessionKvGeometry> in;  // held: its address is never another geometry's
    KvGeometryKey key;
  };
  std::vector<Alias> aliases_;
  KvGeometryKey null_key_;
  uint64_t resolutions_ = 0;
};

}  // namespace flyx::plan
