// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A visit's packed Strata copy (ObjectClass::kv_draft) against the cache a sequence sizes (bind_kv.h paged_kv_draft),
// checked before any kernel addresses it.  The object is [kq: q_span][vq: q_span][kqs: grid_span][vqs: grid_span]
// (op_sizing::kv_draft_layout): every plane but kq starts where the positions it is laid out for put it, so a copy is
// not fitted like an exact plane (kv_plane_fit.h): no slot count is read from its bytes and no offset is taken from the
// object.  The binding's offsets are kv_draft_layout(cap) of the sequence's own cap (ABI 113 kv_cap: the layout the
// session's bound manifests state); the object's logical bytes say which layout the last published manifest gave it.
//
// Bound:
//   * the same layout: its bytes are kv_draft_layout(cap)'s (caps that round to the same spans lay out the same planes);
//   * a layout for more positions: the record still states a larger cache's manifest (the load's phase-3 reservation,
//     a longer session's plan, or the load geometry a shortened session's requests are sized from:
//     core/exec/seq_geometry.h with_default_kv_geometry), its planes past the binding's.  Such a copy is only ever held
//     whole (prefill and exact decode lend it; indexed decode pins it resident or host_read over [0, its bytes)), and
//     each activation on a new backing rematerializes it from the exact K/V at the binding's offsets
//     (sync_paged_kv_pointers, kv_draft_epoch): the binding's bytes lie inside every hold of it, and nothing reads the
//     planes where that manifest put them.
// Refused:
//   * a shape with no layout (a head dim without code words at these bits), or one past size_t;
//   * VA short of the binding's bytes: a key's reservation never grows;
//   * bytes that are no layout of this shape at any cap (another head count, head dim, bit width or layout: not this
//     cache's copy), or none;
//   * a layout for fewer positions: a whole hold of it ends before the binding's planes do, however much VA the granule
//     rounding leaves mapped behind it.
// Plain C++: tested without a GPU (tests/backends/cuda/runtime/paged/kv_draft_fit_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "core/interfaces/op_sizing.h"

namespace flyx::cuda::paged {

// One kv_draft object as the check reads it (its ObjectRecord's sizes).
struct KvDraftObject {
  size_t logical_bytes = 0;  // what the last published manifest declared
  size_t va_bytes = 0;       // the VA its key reserved
};

namespace kv_draft_fit_detail {

constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();

inline uint64_t sat_mul(uint64_t a, uint64_t b) { return a != 0 && b > kMax / a ? kMax : a * b; }
inline uint64_t sat_add(uint64_t a, uint64_t b) { return b > kMax - a ? kMax : a + b; }
inline uint64_t sat_round(uint64_t v, uint64_t to) { return v > kMax - (to - 1) ? kMax : (v + to - 1) / to * to; }

// kv_draft_layout(cap, nkv, .., bits).total_bytes for `words` code words a head, saturated at kMax instead of wrapping:
// the search below walks caps far past any a sequence sizes.  Non-decreasing in cap, as each of its four planes is.
inline uint64_t packed_total(uint64_t cap, uint64_t nkv, uint64_t words) {
  using flyx::interfaces::op_sizing::kBufferAlignBytes;
  const uint64_t q_span = sat_round(sat_mul(sat_mul(sat_mul(sat_round(cap, 32), nkv), words), sizeof(uint32_t)),
                                    kBufferAlignBytes);
  const uint64_t grid_span = sat_round(sat_mul(sat_mul(cap, nkv), sizeof(uint32_t)), kBufferAlignBytes);
  return sat_add(sat_add(q_span, q_span), sat_add(grid_span, grid_span));
}

}  // namespace kv_draft_fit_detail

// The caps whose packed layout (nkv heads of `words` code words) is exactly `bytes`: [lo, hi], or lo = hi = 0 when no
// cap lays it out.  `above`: the fewest positions laid out in more than `bytes` (for the refusal's nearest layouts).
struct KvDraftCaps {
  int64_t lo = 0, hi = 0;
  int64_t above = 0;
};

inline KvDraftCaps kv_draft_caps_of(uint64_t bytes, int nkv, int words) {
  using kv_draft_fit_detail::packed_total;
  KvDraftCaps out;
  if (nkv <= 0 || words <= 0) return out;
  const uint64_t heads = uint64_t(nkv), w = uint64_t(words);
  // Every cap past `top` lays out more than `bytes`: its two scale planes alone hold 8 B a head a position.
  const uint64_t top_u = bytes / (8 * heads) + 1;
  const int64_t top = top_u > uint64_t(std::numeric_limits<int64_t>::max()) ? std::numeric_limits<int64_t>::max()
                                                                             : int64_t(top_u);
  // The fewest caps in [from, top] laid out in more than `bytes` (or, with `or_equal`, in at least `bytes`).
  auto first = [&](int64_t from, bool or_equal) {
    int64_t lo = from, hi = top;
    while (lo < hi) {
      const int64_t mid = lo + (hi - lo) / 2;
      const uint64_t t = packed_total(uint64_t(mid), heads, w);
      if (or_equal ? t >= bytes : t > bytes) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  };
  out.above = first(1, false);
  // Each of a layout's four spans is whole 256 B units: other byte counts are none.
  if (bytes == 0 || bytes % flyx::interfaces::op_sizing::kBufferAlignBytes != 0) return out;
  const int64_t lo = first(1, true);
  if (packed_total(uint64_t(lo), heads, w) != bytes) return out;
  out.lo = lo;
  out.hi = out.above - 1;
  return out;
}

struct KvDraftFit {
  bool bound = false;
  std::string need;  // "" when bound; else what the cache needs of the object (reads after "the cache needs "), and
                     // what it has
  flyx::interfaces::op_sizing::KvDraftLayout layout;  // the binding's: kv_draft_layout(cap) (zeros before it is known)
  KvDraftCaps declared;  // the caps the object's logical bytes lay out
  bool wider = false;    // bound to a layout of more positions than cap (held whole: see above)
};

// A visit's kv_draft object against a cache of `cap` positions, nkv K/V heads of head dim hd, `bits` bits a code.
inline KvDraftFit fit_kv_draft(const KvDraftObject& obj, int64_t cap, int nkv, int hd, int bits) {
  namespace os = flyx::interfaces::op_sizing;
  using kv_draft_fit_detail::packed_total;
  KvDraftFit out;
  const std::string copy = "a packed " + std::to_string(bits) + "-bit Strata copy of " + std::to_string(nkv) +
                           " K/V heads of head dim " + std::to_string(hd);
  if (cap <= 0 || nkv <= 0 || hd <= 0) {
    out.need = copy + " for " + std::to_string(cap) + " positions: at least one position, head and head dim";
    return out;
  }
  const int words = os::strata_words(hd, bits);
  if (words <= 0) {
    out.need = copy + ", which has no layout (no code words for head dim " + std::to_string(hd) + " at " +
               std::to_string(bits) + " bits)";
    return out;
  }
  // Saturated: more bytes than the 64-bit size_t of the backend's targets holds (kv_draft_layout would wrap).
  const uint64_t want = packed_total(uint64_t(cap), uint64_t(nkv), uint64_t(words));
  if (want == kv_draft_fit_detail::kMax) {
    out.need = copy + " for " + std::to_string(cap) + " positions, more bytes than size_t holds";
    return out;
  }
  out.layout = os::kv_draft_layout(cap, nkv, hd, bits);
  const std::string sized = std::to_string(want) + " B for " + copy + " of " + std::to_string(cap) +
                            " positions (kq and vq " + std::to_string(out.layout.q_span) + " B each, kqs and vqs " +
                            std::to_string(out.layout.grid_span) + " B each)";
  if (obj.va_bytes < want) {
    out.need = sized + ", " + std::to_string(want - obj.va_bytes) + " B more VA than its key reserved";
    return out;
  }
  out.declared = kv_draft_caps_of(obj.logical_bytes, nkv, words);
  if (obj.logical_bytes == 0) {
    out.need = sized + ", where the manifest declared none of it (0 B)";
    return out;
  }
  if (out.declared.lo == 0) {
    auto total = [&](int64_t c) {
      return std::to_string(packed_total(uint64_t(c), uint64_t(nkv), uint64_t(words))) + " B for " +
             std::to_string(c) + (c == 1 ? " position" : " positions");
    };
    const int64_t above = out.declared.above;
    const std::string nearest = above > 1 ? "between " + total(above - 1) + " and " + total(above)
                                          : "less than the " + total(above);
    out.need = sized + ", where the manifest declared " + std::to_string(obj.logical_bytes) +
               " B, no layout of that copy at any cap (" + nearest + "): the manifest's copy has another shape";
    return out;
  }
  if (out.declared.hi < cap) {
    out.need = sized + ", where the manifest laid it out for at most " + std::to_string(out.declared.hi) +
               " positions in " + std::to_string(obj.logical_bytes) + " B (" +
               std::to_string(want - obj.logical_bytes) + " B short)";
    return out;
  }
  out.wider = out.declared.lo > cap;
  out.bound = true;
  return out;
}

// ---- A session's own layout (ABI 113 FLYX_PAGED_KV_OWNER) ----
// An OWNER session's manifests lay its copy out for its own kv_cap (kv_plane_fit.h, the same section): the record's
// logical bytes when the session is built are another cache's (the load's phase-3 reservation, or the last plan
// published without a session), and one laid out for fewer positions refused a longer session the VA holds.  So the
// binding is the session's own kv_draft_layout(cap), bound when the shape has one and the VA its key reserved holds it;
// its activation waits for a manifest whose whole hold contains it (kv_draft_live).
inline KvDraftFit fit_kv_draft_own(const KvDraftObject& obj, int64_t cap, int nkv, int hd, int bits) {
  // fit_kv_draft's checks up to the VA's are the record-free ones: run it on a record laying out exactly cap's bytes.
  namespace os = flyx::interfaces::op_sizing;
  KvDraftObject own = obj;
  if (cap > 0 && nkv > 0 && hd > 0 && os::strata_words(hd, bits) > 0) {
    const uint64_t want = kv_draft_fit_detail::packed_total(uint64_t(cap), uint64_t(nkv),
                                                            uint64_t(os::strata_words(hd, bits)));
    if (want != kv_draft_fit_detail::kMax && want <= std::numeric_limits<size_t>::max()) own.logical_bytes = size_t(want);
  }
  KvDraftFit out = fit_kv_draft(own, cap, nkv, hd, bits);
  out.declared = KvDraftCaps{};
  out.wider = false;
  return out;
}

// Whether the live record holds a copy bound in its own layout of `own_bytes` (kv_draft_layout(cap).total_bytes) whole:
// the same bytes, or a layout of this shape for more positions (fit_kv_draft binds it: held whole, rematerialized at the
// binding's offsets).  The same bytes, the case of every manifest an OWNER session publishes, is one comparison; a
// longer record walks the layout search.
inline bool kv_draft_live(size_t logical_bytes, size_t own_bytes, int64_t cap, int nkv, int hd, int bits) {
  if (own_bytes == 0) return false;
  if (logical_bytes == own_bytes) return true;
  if (logical_bytes < own_bytes) return false;
  return fit_kv_draft(KvDraftObject{logical_bytes, std::numeric_limits<size_t>::max()}, cap, nkv, hd, bits).bound;
}

}  // namespace flyx::cuda::paged
