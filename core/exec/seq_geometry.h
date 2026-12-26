// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A session's K/V geometry (interfaces::SessionKvGeometry) as the backend's dry build gives it for one layout (ABI 113
// flyx_backend_api::seq_kv_geometry): the build's kv_cap, rows_cap and wide_rows, and each target cache's and each
// drafter cache's FLYX_KV_HOME_*.  It is read when a layout is settled, never per request or per token.
//
// The layout's paged_kv (FLYX_PAGED_KV_*) is always the caller's choice; nothing here rewrites it.  The load asks for
// its primary session under FLYX_PAGED_KV_OWNER: the slots that session will hold, whether or not a resource plan has
// made them yet, so no answer depends on which pages already exist.  A session that never takes the slots is asked under
// FLYX_PAGED_KV_OFF, and its requests carry that geometry themselves.  A successful OFF quote freezes
// PagedKvMode::off into the geometry (never inferred from all-arena homes or size.paged == 0, which other quotes
// also give); an OFF answer that nonetheless bound the slots (paged != 0) or paged a home is refused.
//
//   kv_home_from_abi, session_kv_geometry_from  the pure conversion of the backend's answer.  It refuses an answer it
//                                               cannot carry: no capacity, a home that is 0 or no FLYX_KV_HOME_*, or a
//                                               count of homes other than the answer's caches (the target's and the
//                                               drafters').  The answer's hosted-cache fetch
//                                               quote (qsa_round_bytes, qsa_prompt_bytes) is carried as the geometry's
//                                               price, and its own quote (unpaged_device, host) as what pays for the
//                                               fixed objects, both outside its identity (kv_geometry_key.h).
//                                               Its freshness is the
//                                               ask's: LoadKvGeometry asks again only on a new model or layout, so a
//                                               caller that wants the backend's later measurements of the same layout
//                                               asks query_seq_geometry itself (the connection point).
//   query_seq_geometry                          the backend call.  The entry's presence is checked (abi_version,
//                                               struct_size, the pointer); every refusal is an explicit error, and
//                                               nothing is written on failure.
//   seq_layouts_equal, OwnedSeqLayout           a layout compared and kept by value, its per-cache arrays included.
//   LoadKvGeometry                              the load's immutable snapshot.  It is asked again only when the backend
//                                               model or the layout changes.  A failed ask drops it, so a snapshot of
//                                               another layout is never used.
//   with_default_kv_geometry                    a request that names no geometry gets the snapshot.  A request that
//                                               names its own (an OFF session's included) keeps it.
//   load_capacity_round_rows                    the widest decode round a load's fixed VAs hold for a bound session.
//   prefill_pass_rows_cap                       the widest single prefill pass: a hosted QSA cache's ring bounds it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "flyx/backend_abi.h"

namespace flyx {

// FLYX_KV_HOME_* as interfaces::KvHome; false for 0 (never written: the backend placed that cache nowhere) and for any
// value that is no FLYX_KV_HOME_*.
inline bool kv_home_from_abi(int32_t abi_home, interfaces::KvHome* out) {
  switch (abi_home) {
    case FLYX_KV_HOME_PAGED: *out = interfaces::KvHome::paged; return true;
    case FLYX_KV_HOME_ARENA: *out = interfaces::KvHome::arena; return true;
    case FLYX_KV_HOME_HOSTED_QSA: *out = interfaces::KvHome::hosted_qsa; return true;
    case FLYX_KV_HOME_TIERED: *out = interfaces::KvHome::tiered; return true;
    default: return false;
  }
}

// The geometry the dry build `size` and its homes[0, n_homes) state.  `n_homes` must be size.n_kv_home +
// size.n_draft_kv_home: one home per target cache (the ABI 90 per-cache order), then one per drafter cache (by its
// drafter ordinal).  `paged_kv_mode` is the mode the quote was asked under: off only for a
// FLYX_PAGED_KV_OFF quote, whose answer must then have bound no slots (size.paged == 0) and paged no home.
// false: `*err` says what the answer lacks; `*out` is untouched.
inline bool session_kv_geometry_from(const flyx_seq_size& size, const int32_t* homes, size_t n_homes,
                                     interfaces::SessionKvGeometry* out, std::string* err,
                                     interfaces::PagedKvMode paged_kv_mode = interfaces::PagedKvMode::unknown) {
  const auto fail = [&](const std::string& why) {
    if (err) *err = "seq_kv_geometry: " + why;
    return false;
  };
  if (size.kv_cap <= 0) return fail("the dry build states no kv_cap (the positions a full cache holds)");
  if (size.rows_cap <= 0) return fail("the dry build states no rows_cap (the rows a prompt pass writes at once)");
  if (size.wide_rows <= 0) return fail("the dry build states no wide_rows (the rows of the widest round)");
  if (size.draft_ring_slots < 0 || size.draft_ring_slots >= size.kv_cap)
    return fail("draft_ring_slots must be zero or smaller than kv_cap");
  if (size.n_kv_home < 0 || size.n_draft_kv_home < 0)
    return fail("a negative cache count (n_kv_home " + std::to_string(size.n_kv_home) + ", n_draft_kv_home " +
                std::to_string(size.n_draft_kv_home) + ")");
  if (size_t(size.n_kv_home) + size_t(size.n_draft_kv_home) != n_homes) {
    return fail("the dry build counts " + std::to_string(size.n_kv_home) + " target and " +
                std::to_string(size.n_draft_kv_home) + " drafter caches, " + std::to_string(n_homes) +
                " homes were read");
  }
  if (n_homes > 0 && !homes) return fail("no homes for " + std::to_string(n_homes) + " caches");
  interfaces::SessionKvGeometry g;
  g.kv_cap = size.kv_cap;
  g.rows_cap = size.rows_cap;
  g.wide_rows = size.wide_rows;
  g.draft_ring_slots = size.draft_ring_slots;
  const size_t n_target = size_t(size.n_kv_home);
  g.cache_home.reserve(n_target);
  g.draft_home.reserve(n_homes - n_target);
  for (size_t i = 0; i < n_homes; ++i) {
    const bool target = i < n_target;
    interfaces::KvHome home = interfaces::KvHome::unknown;
    if (!kv_home_from_abi(homes[i], &home)) {
      return fail((target ? "cache " + std::to_string(i) : "drafter cache " + std::to_string(i - n_target)) +
                  " has home " + std::to_string(homes[i]) +
                  (homes[i] == 0 ? " (the build placed it nowhere)" : " (no FLYX_KV_HOME_*)"));
    }
    (target ? g.cache_home : g.draft_home).push_back(home);
  }
  if (paged_kv_mode == interfaces::PagedKvMode::off && size.paged != 0) {
    return fail("the dry build bound the paged slots (paged " + std::to_string(size.paged) +
                ") under FLYX_PAGED_KV_OFF, which never takes them");
  }
  g.paged_kv_mode = paged_kv_mode;
  if (std::string why = interfaces::paged_kv_off_refusal(g); !why.empty()) return fail(why);
  // The hosted caches' fetch quote rides along as a price (0 legal: nothing fetched).  It is no part of the geometry's
  // identity, so a fresher quote of the same layout rebinds nothing; the planner's caches key it apart.
  g.hosted_round_row_bytes = size.qsa_round_bytes;
  g.hosted_prompt_row_bytes = size.qsa_prompt_bytes;
  // The same build's own quote, outside identity and price: what pays for the manifest's fixed objects (the session's
  // GDN, indexer and PLE states, a hosted cache's cells and store), held to their floor by fixed_objects_quote_refusal.
  g.own_device_bytes = size.unpaged_device;
  g.own_host_bytes = size.host;
  *out = std::move(g);
  return true;
}

// The backend offers seq_kv_geometry (its table is of this ABI, whole, and the entry is set).
inline bool seq_kv_geometry_available(const flyx_backend_api* api) {
  return flyx_backend_abi_compatible(api) && api->seq_kv_geometry != nullptr;
}

// The geometry of a session of `layout` (its paged_kv as the caller set it), from the backend's dry build: *out its
// flyx_seq_size, *geometry the immutable conversion of it (either may be null).  false: the backend does not offer
// the query, refused it (its last_error carried), or answered something session_kv_geometry_from refuses, or a kv_cap
// short of the layout's max_ctx; *err says which, and neither *out nor *geometry is written.
inline bool query_seq_geometry(const flyx_backend_api* api, flyx_bmodel* bm, const flyx_seq_layout& layout,
                               flyx_seq_size* out, std::shared_ptr<const interfaces::SessionKvGeometry>* geometry,
                               std::string* err) {
  const auto fail = [&](const std::string& why) {
    if (err) *err = why;
    return false;
  };
  if (!seq_kv_geometry_available(api))
    return fail("the backend reports no session K/V geometry (flyx_backend_api::seq_kv_geometry, ABI 113)");
  if (!bm) return fail("seq_kv_geometry: no backend model");
  const auto refused = [&](int rc) {
    std::string why = "seq_kv_geometry refused the layout of " + std::to_string(layout.max_ctx) +
                      " positions (paged_kv " + std::to_string(layout.paged_kv) + ", rc " + std::to_string(rc) + ")";
    const char* le = api->last_error ? api->last_error() : nullptr;
    if (le && *le) why += ": " + std::string(le);
    return fail(why);
  };
  // One dry build for any model of up to this many caches (the target's and the drafters'); a larger one is asked again
  // with room for all.
  constexpr int32_t kFirstHomes = 256;
  std::vector<int32_t> homes(size_t(kFirstHomes), 0);  // 0: no home written (refused below)
  flyx_seq_size size{};
  if (const int rc = api->seq_kv_geometry(bm, &layout, &size, homes.data(), kFirstHomes); rc != 0) return refused(rc);
  if (size.n_kv_home < 0 || size.n_draft_kv_home < 0) {
    return fail("seq_kv_geometry: a negative cache count (n_kv_home " + std::to_string(size.n_kv_home) +
                ", n_draft_kv_home " + std::to_string(size.n_draft_kv_home) + ")");
  }
  const int64_t caches = int64_t(size.n_kv_home) + int64_t(size.n_draft_kv_home);
  if (caches > kFirstHomes) {
    homes.assign(size_t(caches), 0);
    flyx_seq_size again{};
    if (const int rc = api->seq_kv_geometry(bm, &layout, &again, homes.data(), int32_t(caches)); rc != 0)
      return refused(rc);
    if (again.n_kv_home != size.n_kv_home || again.n_draft_kv_home != size.n_draft_kv_home) {
      return fail("seq_kv_geometry: the same layout's dry build counted " + std::to_string(size.n_kv_home) + " and " +
                  std::to_string(size.n_draft_kv_home) + ", then " + std::to_string(again.n_kv_home) + " and " +
                  std::to_string(again.n_draft_kv_home) + " target and drafter caches");
    }
    size = again;
  }
  homes.resize(size_t(caches));
  interfaces::SessionKvGeometry g;
  std::string why;
  // A successful OFF quote freezes its mode into the geometry; any other quote leaves it unknown (compatible).
  const interfaces::PagedKvMode mode =
      layout.paged_kv == FLYX_PAGED_KV_OFF ? interfaces::PagedKvMode::off : interfaces::PagedKvMode::unknown;
  if (!session_kv_geometry_from(size, homes.data(), homes.size(), &g, &why, mode)) return fail(why);
  if (size.kv_cap < int64_t(layout.max_ctx)) {
    return fail("seq_kv_geometry: kv_cap " + std::to_string(size.kv_cap) + " holds fewer positions than the layout's " +
                std::to_string(layout.max_ctx));
  }
  if (out) *out = size;
  if (geometry) *geometry = std::make_shared<const interfaces::SessionKvGeometry>(std::move(g));
  return true;
}

// Two layouts ask the same of the backend: every scalar, and the per-cache arrays by their entries (a null or empty
// array is the scalar broadcast either way, ABI 90).
inline bool seq_layouts_equal(const flyx_seq_layout& a, const flyx_seq_layout& b) {
  const auto same_array = [](const int32_t* pa, int32_t na, const int32_t* pb, int32_t nb) {
    const int32_t ka = pa && na > 0 ? na : 0;
    const int32_t kb = pb && nb > 0 ? nb : 0;
    return ka == kb && (ka == 0 || std::equal(pa, pa + ka, pb));
  };
  return a.max_ctx == b.max_ctx && a.device_positions == b.device_positions && a.method == b.method &&
         a.method_arg == b.method_arg && a.copy_host == b.copy_host && a.strata_from == b.strata_from &&
         a.paged_kv == b.paged_kv &&
         same_array(a.device_positions_per_cache, a.n_device_positions, b.device_positions_per_cache,
                    b.n_device_positions) &&
         same_array(a.copy_host_per_cache, a.n_copy_host, b.copy_host_per_cache, b.n_copy_host);
}

// A flyx_seq_layout kept by value: its per-cache arrays copied, view() pointing into this object's own copies (a null
// or empty array stays null with a count of 0).
class OwnedSeqLayout {
 public:
  OwnedSeqLayout() = default;
  explicit OwnedSeqLayout(const flyx_seq_layout& l) { assign(l); }
  OwnedSeqLayout(const OwnedSeqLayout& o) { assign(o.view()); }
  OwnedSeqLayout& operator=(const OwnedSeqLayout& o) {
    if (this != &o) assign(o.view());
    return *this;
  }

  void assign(const flyx_seq_layout& l) {
    layout_ = l;
    const auto copy = [](const int32_t* p, int32_t n, std::vector<int32_t>* to) {
      if (p && n > 0) {
        to->assign(p, p + n);
      } else {
        to->clear();
      }
    };
    copy(l.device_positions_per_cache, l.n_device_positions, &device_positions_);
    copy(l.copy_host_per_cache, l.n_copy_host, &copy_host_);
    layout_.n_device_positions = int32_t(device_positions_.size());
    layout_.device_positions_per_cache = device_positions_.empty() ? nullptr : device_positions_.data();
    layout_.n_copy_host = int32_t(copy_host_.size());
    layout_.copy_host_per_cache = copy_host_.empty() ? nullptr : copy_host_.data();
  }

  const flyx_seq_layout& view() const { return layout_; }

 private:
  flyx_seq_layout layout_{};
  std::vector<int32_t> device_positions_;
  std::vector<int32_t> copy_host_;
};

// The load's K/V geometry: one immutable snapshot of a session's geometry (a shared SessionKvGeometry that is never
// changed once made), with the backend model and the layout it was asked for.  refresh() asks the backend only when
// either differs from the snapshot's, so the same layout costs no dry build.  A failed ask drops the snapshot.
// Readers (get) may run on other threads than refresh: a reader keeps the snapshot it got, even after a refresh
// replaces it.
class LoadKvGeometry {
 public:
  // The snapshot for (bm, layout), layout.paged_kv as given.  *asked: whether the backend was asked (false: the
  // snapshot already was this layout's).  false: *err says why; the snapshot is dropped (get() is null).
  bool refresh(const flyx_backend_api* api, flyx_bmodel* bm, const flyx_seq_layout& layout, std::string* err,
               bool* asked = nullptr) {
    if (asked) *asked = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (geometry_ && bm_ == bm && seq_layouts_equal(layout_.view(), layout)) return true;
    }
    flyx_seq_size size{};
    std::shared_ptr<const interfaces::SessionKvGeometry> geometry;
    const bool ok = query_seq_geometry(api, bm, layout, &size, &geometry, err);
    std::lock_guard<std::mutex> lock(mu_);
    if (!ok) {
      drop_locked();
      return false;
    }
    if (asked) *asked = true;
    bm_ = bm;
    layout_.assign(layout);
    size_ = size;
    geometry_ = std::move(geometry);
    return true;
  }

  // The snapshot (null: none, or the last ask failed).
  std::shared_ptr<const interfaces::SessionKvGeometry> get() const {
    std::lock_guard<std::mutex> lock(mu_);
    return geometry_;
  }

  // The dry build the snapshot came from (zeros: none).
  flyx_seq_size size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return size_;
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mu_);
    drop_locked();
  }

 private:
  void drop_locked() {
    bm_ = nullptr;
    layout_ = OwnedSeqLayout{};
    size_ = flyx_seq_size{};
    geometry_.reset();
  }

  mutable std::mutex mu_;
  flyx_bmodel* bm_ = nullptr;
  OwnedSeqLayout layout_;
  flyx_seq_size size_{};
  std::shared_ptr<const interfaces::SessionKvGeometry> geometry_;
};

// `req` with `fallback` as its K/V geometry where it names none.  A request that names its own geometry (an OFF
// session's, or any other explicit one) keeps it.  A null fallback leaves `req` as it is (the static sizing).
inline interfaces::ManifestRequest with_default_kv_geometry(
    interfaces::ManifestRequest req, std::shared_ptr<const interfaces::SessionKvGeometry> fallback) {
  if (!req.kv_geometry && fallback) req.kv_geometry = std::move(fallback);
  return req;
}

// The widest decode round a load's fixed VAs hold.  For a bound session it is its wide_rows, capped at
// FLYX_MAX_WIDE_ROWS: no round of the session is wider, and a model refuses a request wider than its geometry's
// wide_rows.  Unbound (null), or with no wide_rows (which the model refuses), it is FLYX_MAX_WIDE_ROWS, as before.
inline int load_capacity_round_rows(const interfaces::SessionKvGeometry* g) {
  if (!g || g->wide_rows <= 0) return FLYX_MAX_WIDE_ROWS;
  return std::clamp(g->wide_rows, 1, FLYX_MAX_WIDE_ROWS);
}

// The widest single prefill pass `limit` may take under geometry `g`.  A hosted QSA cache's ring is sized by
// rows_cap and a pass wider than the ring would write past its tail (the backend bounds such a cache's passes the
// same way), so where any cache is hosted_qsa the pass is at most rows_cap and a longer prompt runs in passes of
// that many rows; the context itself is the caller's and is never lowered here.  Without a hosted cache rows_cap
// is no pass bound (a window ring's sub-pass width) and `limit` stands, as does `limit` for a null geometry or a
// rows_cap the geometry does not state: conversion refuses the latter and a bound request refuses it again, so
// leaving the cap untouched loses no refusal.
inline int prefill_pass_rows_cap(int limit, const interfaces::SessionKvGeometry* g) {
  if (limit <= 0 || !g || g->rows_cap <= 0) return limit;
  for (const interfaces::KvHome home : g->cache_home)
    if (home == interfaces::KvHome::hosted_qsa) return std::min(limit, g->rows_cap);
  return limit;
}

}  // namespace flyx
