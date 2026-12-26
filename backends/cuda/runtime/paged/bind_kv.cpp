// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/bind_kv.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/kv_draft_fit.h"
#include "backends/cuda/runtime/paged/kv_plane_fit.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"
#include "core/interfaces/drafter_kv.h"
#include "core/interfaces/op_sizing.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {
namespace {

constexpr int kOwnerVisit = FLYX_RES_OWNER_VISIT;

// The table id of the (kind, owner, part) object, or -1 when the model published none for it.
int find_plane(const flyx_bmodel* m, ObjectClass kind, int visit, int part, uint64_t session_id = 0) {
  if (!m || !m->paged) return -1;
  const int base_id = m->paged->objects().find_by_owner(kind, kOwnerVisit, visit, part);
  return base_id < 0 ? -1 : m->paged->session_object(session_id, base_id);
}

// The table id of drafter cache `drafter`'s K (side 0) or V (side 1) plane, or -1 when the model published none.
int find_drafter_plane(const flyx_bmodel* m, int drafter, int side, uint64_t session_id) {
  const int base_id = m->paged->objects().find_by_owner(ObjectClass::kv_exact, FLYX_RES_OWNER_DRAFTER, drafter,
                                                        interfaces::drafter_kv_part(drafter, side));
  return base_id < 0 ? -1 : m->paged->session_object(session_id, base_id);
}

std::runtime_error mismatch(const ObjectRecord& rec, const std::string& need) {
  return std::runtime_error("paged K/V binding: object '" + rec.name + "' holds " +
                            std::to_string(rec.va_bytes) + " B of VA (" + std::to_string(rec.logical_bytes) +
                            " B logical), but the sequence's cache needs " + need +
                            "; the manifest and the backend cache layout disagree");
}

// An OWNER session's planes and copy are bound in its own layout (paged_kv_planes, paged_kv_draft own_layout); any
// other binding took the record's layout at the build and keeps the checks it was bound with.
bool own_layout_of(const flyx_seq* s) { return s && s->paged_kv_mode == FLYX_PAGED_KV_OWNER; }

// A use of kb's own-layout K/V planes (a pass step's, a round's) needs the live record to lay them out as the binding
// does (kv_plane_fit.h kv_plane_live): else the walk's ranges and the kernels' addresses name different bytes.
struct OwnPlanes {
  bool scaled, ring;
  size_t slots, srow;
};
OwnPlanes own_planes(const KvBuf& kb) {
  OwnPlanes o;
  o.scaled = kb.paged_k_scale_off > 0;
  // A stacked cache's layers start at multiples of its slots: like a ring's, its record must state exactly its own.
  o.ring = kb.ring > 0 || kb.layers > 1;
  o.slots = size_t(kb.layers) * size_t(std::max(kb.ring > 0 ? kb.ring : kb.cap, 0));
  o.srow = o.scaled ? size_t(std::max(kb.nkv, 0)) * sizeof(float) : 0;
  return o;
}
bool own_planes_live(const ObjectTable& table, const KvBuf& kb) {
  const OwnPlanes o = own_planes(kb);
  return kv_plane_live(table.get(kb.paged_k_id).logical_bytes, o.slots, kb.row, o.scaled, o.srow, o.ring) &&
         kv_plane_live(table.get(kb.paged_v_id).logical_bytes, o.slots, kb.row, o.scaled, o.srow, o.ring);
}
void require_own_planes(const ObjectTable& table, const KvBuf& kb) {
  const OwnPlanes o = own_planes(kb);
  for (const int id : {kb.paged_k_id, kb.paged_v_id}) {
    const ObjectRecord& rec = table.get(id);
    if (!kv_plane_live(rec.logical_bytes, o.slots, kb.row, o.scaled, o.srow, o.ring))
      throw mismatch(rec, kv_plane_live_need(rec.logical_bytes, o.slots, kb.row, o.scaled, o.srow, o.ring));
  }
}

// An activation of kb's own-layout copy needs a live record whose whole hold contains it (kv_draft_fit.h kv_draft_live).
// The binding's layout is [kq][vq][kqs][vqs], kqs and vqs one grid span each: its bytes end a grid span past vqs.
void require_own_draft(const ObjectTable& table, const KvBuf& kb) {
  const ObjectRecord& rec = table.get(kb.paged_draft_id);
  const size_t own = kb.paged_draft_vqs_off + (kb.paged_draft_vqs_off - kb.paged_draft_kqs_off);
  if (!kv_draft_live(rec.logical_bytes, own, kb.cap, kb.nkv, kb.paged_kv_hd, kb.bits))
    throw mismatch(rec, "a published manifest holding its own " + std::to_string(own) + " B packed copy of " +
                            std::to_string(kb.cap) + " positions (or a layout of more), where the live one declared " +
                            std::to_string(rec.logical_bytes) +
                            " B: a round of this session reads it only after its own manifest is published");
}

flyx_seq::PagedKvSyncState capture_paged_kv_sync(const flyx_seq* s) {
  flyx_seq::PagedKvSyncState snap;
  snap.valid = true;
  snap.kv.reserve(s->kv.size());
  for (const KvBuf& kb : s->kv) {
    flyx_seq::PagedKvSyncState::KvEntry e;
    e.k = kb.k;
    e.v = kb.v;
    e.ks = kb.ks;
    e.vs = kb.vs;
    e.paged_kv_host_read = kb.paged_kv_host_read;
    e.kq = kb.kq;
    e.vq = kb.vq;
    e.kqs = kb.kqs;
    e.vqs = kb.vqs;
    e.paged_draft_host_read = kb.paged_draft_host_read;
    e.pageable = kb.pageable;
    e.device_positions = kb.device_positions;
    e.page_ring_base = kb.page_ring_base;
    e.page_ring = kb.page_ring;
    e.page_safe = kb.page_safe;
    e.k_page = kb.k_page;
    e.v_page = kb.v_page;
    e.ks_page = kb.ks_page;
    e.vs_page = kb.vs_page;
    e.page_ctx = kb.page_ctx;
    if (kb.page_ctx) {
      e.page_req_host = kb.page_ctx->req_host;
      e.page_req_dev = kb.page_ctx->req_dev;
      e.page_miss_count_host = kb.page_ctx->miss_count_host;
      e.page_miss_count_dev = kb.page_ctx->miss_count_dev;
      e.page_miss_map = kb.page_ctx->miss_map;
      e.page_bounce_kv_host = kb.page_ctx->bounce_kv_host;
      e.page_bounce_kv_dev = kb.page_ctx->bounce_kv_dev;
      e.page_bounce_scale_host = kb.page_ctx->bounce_scale_host;
      e.page_bounce_scale_dev = kb.page_ctx->bounce_scale_dev;
      e.page_max_misses = kb.page_ctx->max_misses;
    }
    snap.kv.push_back(e);
  }
  snap.sconv_wins.reserve(s->sconv.size());
  for (const ShortConvBuf& sc : s->sconv) snap.sconv_wins.push_back(sc.win);
  snap.page_drain_dev = s->page_drain_dev;
  snap.page_layers = s->page_layers;
  snap.paged_strata_buf = s->paged_strata_buf;
  snap.paged_strata_buf_bytes = s->paged_strata_buf_bytes;
  snap.strata_rows = s->strata_rows;
  return snap;
}

}  // namespace

bool has_paged_kv_visit(const flyx_bmodel* m, int visit) {
  if (!m || !m->paged || visit < 0) return false;
  return find_plane(m, ObjectClass::kv_exact, visit, 0) >= 0 && find_plane(m, ObjectClass::kv_exact, visit, 1) >= 0;
}

int64_t paged_kv_slots(const flyx_bmodel* m, int visit, size_t plane_row, bool fp8, size_t scale_row) {
  if (!m || !m->paged || visit < 0) return -1;
  const int id = find_plane(m, ObjectClass::kv_exact, visit, 0);
  if (id < 0) return -1;
  const ObjectRecord& rec = m->paged->objects().get(id);
  const size_t row_all = plane_row + (fp8 ? scale_row : 0);
  if (row_all == 0 || rec.logical_bytes % row_all != 0)
    throw mismatch(rec, "a whole number of slots at " + std::to_string(row_all) + " B a slot");
  return int64_t(rec.logical_bytes / row_all);
}

namespace {

// The K plane `k_id` and the V plane `v_id` (-1: none) bound for a cache of `positions` slots (paged_kv_planes).
PagedKvPlanes bind_kv_planes(const flyx_bmodel* m, int k_id, int v_id, int64_t positions, size_t plane_row, bool fp8,
                             size_t scale_row, bool ring, bool own_layout) {
  PagedKvPlanes out;
  const ObjectTable& table = m->paged->objects();
  // Each object is [data plane: slots][scale plane: slots] (scales only when fp8): slots from its logical bytes, the
  // scale plane right after the data plane; each plane holds every position the cache writes (kv_plane_fit.h).
  auto sizes = [&](int id) {
    const ObjectRecord& rec = table.get(id);
    return KvPlaneObject{rec.logical_bytes, rec.va_bytes};
  };
  const KvPlaneObject k_obj = sizes(k_id);
  const KvPlaneObject v_obj = v_id >= 0 ? sizes(v_id) : KvPlaneObject{};
  // OWNER: the session's own slots (its manifests' layout), whatever the record states now (kv_plane_fit.h).
  const KvPlanesFit fit =
      own_layout ? fit_kv_planes_own(&k_obj, v_id >= 0 ? &v_obj : nullptr, positions, plane_row, fp8, scale_row)
                 : fit_kv_planes(&k_obj, v_id >= 0 ? &v_obj : nullptr, positions, plane_row, fp8, scale_row, ring);
  if (!fit.bound) throw mismatch(table.get(fit.part == 1 ? v_id : k_id), fit.need);
  out.k = table.current_device_base_ptr(k_id);
  out.v = table.current_device_base_ptr(v_id);
  out.k_id = k_id;
  out.v_id = v_id;
  if (fp8) {
    out.k_scale_off = fit.k.scale_off;
    out.v_scale_off = fit.v.scale_off;
    out.ks = reinterpret_cast<float*>(out.k + out.k_scale_off);
    out.vs = reinterpret_cast<float*>(out.v + out.v_scale_off);
  }
  out.bound = true;
  return out;
}

}  // namespace

PagedKvPlanes paged_kv_planes(const flyx_bmodel* m, int visit, int64_t positions, size_t plane_row, bool fp8,
                              size_t scale_row, bool ring, bool own_layout, uint64_t session_id) {
  if (!m || !m->paged || visit < 0 || positions <= 0) return {};
  const int k_id = find_plane(m, ObjectClass::kv_exact, visit, 0, session_id);
  if (k_id < 0) return {};  // not covered by the manifest: the cache keeps its own allocation
  return bind_kv_planes(m, k_id, find_plane(m, ObjectClass::kv_exact, visit, 1, session_id), positions, plane_row, fp8,
                        scale_row, ring, own_layout);
}

PagedKvPlanes paged_drafter_kv_planes(const flyx_bmodel* m, int drafter, int64_t slots, size_t plane_row, bool scaled,
                                      size_t scale_row, uint64_t session_id) {
  if (!m || !m->paged || slots <= 0) return {};
  const int k_id = find_drafter_plane(m, drafter, 0, session_id);
  if (k_id < 0) return {};
  return bind_kv_planes(m, k_id, find_drafter_plane(m, drafter, 1, session_id), slots, plane_row, scaled, scale_row,
                        /*ring=*/false, /*own_layout=*/true);
}

bool has_paged_kv_draft(const flyx_bmodel* m) {
  if (!m || !m->paged) return false;
  return m->paged->objects().has_backed_va_object(ObjectClass::kv_draft, kOwnerVisit);
}

PagedKvDraft paged_kv_draft(const flyx_bmodel* m, int visit, int64_t cap, int nkv, int hd, int bits, bool own_layout, uint64_t session_id) {
  PagedKvDraft out;
  if (!m || !m->paged || visit < 0 || cap <= 0 || nkv <= 0 || hd <= 0) return out;
  const int id = find_plane(m, ObjectClass::kv_draft, visit, 0, session_id);
  if (id < 0) return out;
  const ObjectRecord& rec = m->paged->objects().get(id);
  // The offsets are the sequence's own kv_draft_layout(cap), never the object's: the record may still state another
  // cache's layout, which binds only when a whole hold of it contains this one's (kv_draft_fit.h).
  // OWNER: bound when the VA holds it, its activation waiting for a manifest that holds it (kv_draft_fit.h).
  const KvDraftObject obj{rec.logical_bytes, rec.va_bytes};
  const KvDraftFit fit = own_layout ? fit_kv_draft_own(obj, cap, nkv, hd, bits) : fit_kv_draft(obj, cap, nkv, hd, bits);
  if (!fit.bound) throw mismatch(rec, fit.need);
  out.id = id;
  out.words = fit.layout.words;
  out.vq_off = size_t(fit.layout.vq_off);
  out.kqs_off = size_t(fit.layout.kqs_off);
  out.vqs_off = size_t(fit.layout.vqs_off);
  out.bound = true;
  return out;
}

uint8_t* paged_recurrent_win(const flyx_bmodel* m, int visit, size_t win_bytes, int* out_id, uint64_t session_id) {
  if (!m || !m->paged || visit < 0) return nullptr;
  const int id = find_plane(m, ObjectClass::recurrent_state, visit, 0, session_id);
  if (id < 0) return nullptr;
  const ObjectRecord& rec = m->paged->objects().get(id);
  if (rec.va_bytes < win_bytes || rec.logical_bytes != win_bytes)
    throw mismatch(rec, std::to_string(win_bytes) + " B of ShortConv window");
  if (out_id) *out_id = id;
  return m->paged->objects().current_device_base_ptr(id);
}

namespace {

// Rebinds the paged caches `binds` names to their objects' current addresses (rebind_step_kv_pointers').
template <class Binds>
void rebind_kv_pointers(const flyx_bmodel* m, flyx_seq* s, Binds&& binds) {
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& table = rt.objects();
  auto resolve_live = [&](int id) -> uint8_t* {
    if (rt.is_host_read_object(id)) return table.get(id).host_ptr();
    return table.current_device_base_ptr(id);
  };
  const bool own = own_layout_of(s);
  for (size_t ki = 0; ki < s->kv.size(); ++ki) {
    KvBuf& kb = s->kv[ki];
    if (kb.paged_k_id < 0 || kb.paged_v_id < 0 || !binds(kb)) continue;
    if (own) require_own_planes(table, kb);  // this step's kernels address them next
    if (s->sparse_kv_fetcher) s->sparse_kv_fetcher->unbind_layer(s, int(ki));
    uint8_t* k_base = resolve_live(kb.paged_k_id);
    uint8_t* v_base = resolve_live(kb.paged_v_id);
    kb.k = k_base;
    kb.v = v_base;
    kb.paged_kv_host_read = rt.is_host_read_object(kb.paged_k_id) || rt.is_host_read_object(kb.paged_v_id);
    if (kb.paged_k_scale_off > 0) kb.ks = reinterpret_cast<float*>(k_base + kb.paged_k_scale_off);
    if (kb.paged_v_scale_off > 0) kb.vs = reinterpret_cast<float*>(v_base + kb.paged_v_scale_off);
    if (kb.paged_draft_id >= 0) {
      const ObjectRecord& drec = table.get(kb.paged_draft_id);
      const bool d_host = rt.is_host_read_object(kb.paged_draft_id);
      const bool d_dev =
          drec.logical_bytes > 0 &&
          (rt.is_resident_object(kb.paged_draft_id) ||
           table.device_range_resident_or_bound(kb.paged_draft_id, 0, drec.logical_bytes));
      if (d_host || d_dev) {
        if (own) require_own_draft(table, kb);
        uint8_t* dbase = d_host ? drec.host_ptr() : table.current_device_base_ptr(kb.paged_draft_id);
        kb.kq = reinterpret_cast<uint32_t*>(dbase);
        kb.vq = reinterpret_cast<uint32_t*>(dbase + kb.paged_draft_vq_off);
        kb.kqs = reinterpret_cast<__half2*>(dbase + kb.paged_draft_kqs_off);
        kb.vqs = reinterpret_cast<__half2*>(dbase + kb.paged_draft_vqs_off);
        kb.paged_draft_host_read = d_host;
      } else {
        kb.kq = nullptr;
        kb.vq = nullptr;
        kb.kqs = nullptr;
        kb.vqs = nullptr;
        kb.paged_draft_host_read = false;
      }
    }
  }
}

}  // namespace

void rebind_step_kv_pointers(const flyx_bmodel* m, flyx_seq* s, int visit) {
  if (!m || !m->paged || !s || visit < 0) return;
  rebind_kv_pointers(m, s, [visit](const KvBuf& kb) {
    return kb.paged_visit == visit ||
           std::find(kb.paged_read_visits.begin(), kb.paged_read_visits.end(), visit) != kb.paged_read_visits.end();
  });
  const ObjectTable& table = m->paged->objects();
  for (ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || sc.paged_visit != visit || sc.paged_obj_id < 0) continue;
    sc.win = reinterpret_cast<float*>(table.current_device_base_ptr(sc.paged_obj_id));
  }
}

void rebind_step_drafter_kv_pointers(const flyx_bmodel* m, flyx_seq* s) {
  if (!m || !m->paged || !s) return;
  rebind_kv_pointers(m, s, [](const KvBuf& kb) { return kb.paged_drafter >= 0; });
}

void restore_fixed_kv_pointers(const flyx_bmodel* m, flyx_seq* s) {
  if (!m || !m->paged || !s) return;
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& table = rt.objects();
  auto resolve = [&](int id) -> uint8_t* {
    if (rt.is_host_read_object(id)) return table.get(id).host_ptr();
    if (uint8_t* dp = rt.decode_pool_ptr(id)) return dp;
    return table.current_device_base_ptr(id);
  };
  if (s->sparse_kv_fetcher) s->sparse_kv_fetcher->unbind_all(s);
  for (KvBuf& kb : s->kv) {
    if (kb.paged_k_id < 0 || kb.paged_v_id < 0) continue;
    uint8_t* k_base = resolve(kb.paged_k_id);
    uint8_t* v_base = resolve(kb.paged_v_id);
    kb.k = k_base;
    kb.v = v_base;
    kb.paged_kv_host_read = rt.is_host_read_object(kb.paged_k_id) || rt.is_host_read_object(kb.paged_v_id);
    if (kb.paged_k_scale_off > 0) kb.ks = reinterpret_cast<float*>(k_base + kb.paged_k_scale_off);
    if (kb.paged_v_scale_off > 0) kb.vs = reinterpret_cast<float*>(v_base + kb.paged_v_scale_off);
    if (kb.paged_draft_id >= 0) {
      const bool d_host = rt.is_host_read_object(kb.paged_draft_id);
      const bool d_res = rt.is_resident_object(kb.paged_draft_id);
      if (d_host || d_res) {
        uint8_t* dbase = resolve(kb.paged_draft_id);
        kb.kq = reinterpret_cast<uint32_t*>(dbase);
        kb.vq = reinterpret_cast<uint32_t*>(dbase + kb.paged_draft_vq_off);
        kb.kqs = reinterpret_cast<__half2*>(dbase + kb.paged_draft_kqs_off);
        kb.vqs = reinterpret_cast<__half2*>(dbase + kb.paged_draft_vqs_off);
        kb.paged_draft_host_read = d_host;
      } else {
        kb.kq = nullptr;
        kb.vq = nullptr;
        kb.kqs = nullptr;
        kb.vqs = nullptr;
        kb.paged_draft_host_read = false;
      }
    }
  }
  for (ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || sc.paged_obj_id < 0) continue;
    sc.win = reinterpret_cast<float*>(resolve(sc.paged_obj_id));
  }
}

void sync_paged_kv_pointers(const flyx_bmodel* m, flyx_seq* s, bool materialize_draft, int want_rows) {
  if (!m || !m->paged || !s || !s->binds_paged_slots()) return;
  PagedRuntime& rt = *m->paged;
  const ObjectTable& table = rt.objects();
  auto resolve_live = [&](int id) -> uint8_t* {
    if (rt.is_host_read_object(id)) return table.get(id).host_ptr();
    return table.current_device_base_ptr(id);
  };
  bool strata_reallocated = false;
  bool any_draft_active = false;
  bool any_pageable_staged = false;
  const bool own = own_layout_of(s);
  for (size_t ki = 0; ki < s->kv.size(); ++ki) {
    KvBuf& kb = s->kv[ki];
    if (kb.paged_k_id < 0 || kb.paged_v_id < 0) continue;
    // Own-layout planes the live plan activates (resident, pool-resident or host_read: the backing a round's kernels
    // read through these pointers) must be laid out as bound.  Planes it does not activate keep their fixed VAs, which
    // no kernel of this session addresses before a pass of its own manifest binds them step by step.  The layout's two
    // comparisons first: the residency lookups (a scan of the resident holds) run only on a mismatch.
    if (own && !own_planes_live(table, kb) &&
        (rt.is_resident_object(kb.paged_k_id) || rt.is_host_read_object(kb.paged_k_id) ||
         rt.is_resident_object(kb.paged_v_id) || rt.is_host_read_object(kb.paged_v_id)))
      require_own_planes(table, kb);

    if (kb.paged_draft_id >= 0) {
      const bool d_host = rt.is_host_read_object(kb.paged_draft_id);
      const bool d_res = rt.is_resident_object(kb.paged_draft_id);
      uint32_t* new_kq = nullptr;
      uint32_t* new_vq = nullptr;
      __half2* new_kqs = nullptr;
      __half2* new_vqs = nullptr;
      bool new_d_hr = false;
      if (d_host || d_res) {
        if (own) require_own_draft(table, kb);
        uint8_t* dbase = resolve_live(kb.paged_draft_id);
        if (dbase) {
          new_kq = reinterpret_cast<uint32_t*>(dbase);
          new_vq = reinterpret_cast<uint32_t*>(dbase + kb.paged_draft_vq_off);
          new_kqs = reinterpret_cast<__half2*>(dbase + kb.paged_draft_kqs_off);
          new_vqs = reinterpret_cast<__half2*>(dbase + kb.paged_draft_vqs_off);
          new_d_hr = d_host;
          any_draft_active = true;
          const uint64_t ep = rt.kv_draft_epoch(kb.paged_draft_id);
          if (kb.paged_draft_epoch != ep) {
            kb.paged_draft_valid_pos = 0;
            kb.paged_draft_epoch = ep;
          }
        }
      } else {
        kb.paged_draft_valid_pos = 0;
      }
      kb.kq = new_kq;
      kb.vq = new_vq;
      kb.kqs = new_kqs;
      kb.vqs = new_vqs;
      kb.paged_draft_host_read = new_d_hr;
    }

    const bool use_pageable_staged =
        (kb.paged_draft_id >= 0 && kb.kq != nullptr &&
         SparseKvFetcher::classify(rt, kb) == flyx::interfaces::SparseKvTier::pageable_staged);
    if (use_pageable_staged) {
      any_pageable_staged = true;
      continue;  // SparseKvFetcher::sync_bindings owns k/v/ks/vs tail ring + k_page/v_page + page_ctx
    }
    if (kb.paged_draft_id < 0 &&
        SparseKvFetcher::classify(rt, kb) == flyx::interfaces::SparseKvTier::pageable_staged) {
      throw std::logic_error("paged K/V binding: pageable host_read is not supported for exact/QSA layer " +
                             std::to_string(ki) + " without a paged kv_draft indexer");
    }
    if (s->sparse_kv_fetcher) {
      (void)s->sparse_kv_fetcher->unbind_layer(s, int(ki));
    }

    uint8_t* k_base = resolve_live(kb.paged_k_id);
    uint8_t* v_base = resolve_live(kb.paged_v_id);
    const bool kv_hr = rt.is_host_read_object(kb.paged_k_id) || rt.is_host_read_object(kb.paged_v_id);
    float* new_ks = kb.paged_k_scale_off > 0 ? reinterpret_cast<float*>(k_base + kb.paged_k_scale_off) : kb.ks;
    float* new_vs = kb.paged_v_scale_off > 0 ? reinterpret_cast<float*>(v_base + kb.paged_v_scale_off) : kb.vs;
    kb.k = k_base;
    kb.v = v_base;
    kb.ks = new_ks;
    kb.vs = new_vs;
    kb.paged_kv_host_read = kv_hr;
  }
  if (any_pageable_staged) {
    if (!s->sparse_kv_fetcher) {
      s->sparse_kv_fetcher.reset(new SparseKvFetcher());
    }
    (void)s->sparse_kv_fetcher->sync_bindings(m, s, want_rows);
  } else if (s->sparse_kv_fetcher) {
    (void)s->sparse_kv_fetcher->unbind_all(s);
  }
  for (ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || sc.paged_obj_id < 0) continue;
    sc.win = reinterpret_cast<float*>(resolve_live(sc.paged_obj_id));
  }
  if (s->sconv_layers && !s->sconv.empty()) {
    bool dirty = (s->sconv_layers_wins.size() != s->sconv.size());
    if (!dirty) {
      for (size_t i = 0; i < s->sconv.size(); ++i) {
        if (s->sconv[i].win != s->sconv_layers_wins[i]) {
          dirty = true;
          break;
        }
      }
    }
    if (dirty) {
      std::vector<ShortConvLayer> host;
      host.reserve(s->sconv.size());
      s->sconv_layers_wins.resize(s->sconv.size());
      for (size_t i = 0; i < s->sconv.size(); ++i) {
        host.push_back({s->sconv[i].win, s->sconv[i].replay});
        s->sconv_layers_wins[i] = s->sconv[i].win;
      }
      (void)m->paged->lanes().h2d(
          [&](cudaStream_t lane) {
            CK(cudaMemcpyAsync(s->sconv_layers, host.data(), host.size() * sizeof(ShortConvLayer),
                               cudaMemcpyHostToDevice, lane));
          },
          s->st);
      CK(cudaStreamSynchronize(s->st));  // s->st follows the lane's copy: the table landed
    }
  }
  if (materialize_draft && any_draft_active) {
    if (ensure_paged_strata_scratch(m, s, want_rows)) {
      strata_reallocated = true;
    }
  }
  // Compare against the last decode-synced snapshot (never updated by prefill rebind/restore) so any
  // residency, pool, pageable-fetcher, draft, ShortConv, or strata-scratch transition invalidates captured graphs
  // and tree KV tables even when prefill already rewrote the live fields.
  const flyx_seq::PagedKvSyncState cur_sync = capture_paged_kv_sync(s);
  const bool any_ptr_changed = strata_reallocated || !s->paged_kv_sync.valid || cur_sync != s->paged_kv_sync;
  if (any_ptr_changed) {
    s->paged_kv_sync = cur_sync;
    const_cast<flyx_bmodel*>(m)->opened_epoch.fetch_add(1, std::memory_order_relaxed);
    s->n_tree_kv = -1;  // a tree round's table holds these pointers (runner.cpp tree_kv_table): built again
  }
  if (materialize_draft && any_draft_active) {
    int mat_layers = 0;
    int mat_from = INT32_MAX;
    bool mat_from_pageable = false;
    const auto t0 = std::chrono::steady_clock::now();
    for (KvBuf& kb : s->kv) {
      if (kb.paged_draft_id < 0 || !kb.kq || kb.paged_kv_hd <= 0) continue;
      if (s->position < kb.paged_draft_valid_pos) {
        kb.paged_draft_valid_pos = s->position & ~15;
      }
      if (s->position > kb.paged_draft_valid_pos) {
        const int start_pos = kb.paged_draft_valid_pos & ~15;
        const size_t tile_bytes = size_t(16) * size_t(kb.nkv) * size_t(kb.words) * sizeof(uint32_t);
        const size_t off_bytes = size_t(start_pos / 16) * tile_bytes;
        const size_t end_bytes = size_t(strata_span(s->position) / 16) * tile_bytes;
        if (end_bytes > off_bytes) {
          CK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(kb.kq) + off_bytes, 0, end_bytes - off_bytes, s->st));
          CK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(kb.vq) + off_bytes, 0, end_bytes - off_bytes, s->st));
        }
        mat_from = std::min(mat_from, start_pos);
        // Materialization only writes kv_draft (kq/vq/kqs/vqs); only fence system memory when kv_draft itself is host_read.
        if (kb.pageable && kb.k_page && kb.v_page && s->sparse_kv_fetcher) {
          s->sparse_kv_fetcher->materialize_from_pageable(m, s, kb, start_pos, s->position);
          mat_from_pageable = true;
        } else {
          KvRef mat_ref = kb.ref();
          mat_ref.host_writes = kb.paged_draft_host_read;
          materialize_strata_from_kv(mat_ref, kb.nkv, kb.paged_kv_hd, start_pos, s->position, s->st);
        }
        kb.paged_draft_valid_pos = s->position;
        ++mat_layers;
      }
      const ObjectRecord& drec = table.get(kb.paged_draft_id);
      if (drec.is_pool_resident()) {
        rt.mark_pool_contents_valid(kb.paged_draft_id, drec.resident_pool_offset, drec.resident_pool_bytes);
      }
    }
    // Materializations from pageable K/V ran back to back on s->st (one staging reused in stream order); they finish
    // here, once, as each layer's own synchronize finished them before.
    if (mat_from_pageable) CK(cudaStreamSynchronize(s->st));
    if (m->verbose && mat_layers > 0) {
      CK(cudaStreamSynchronize(s->st));
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "flyx-cuda: materialized Strata kv_draft for %d layers [%d..%d) in %.2f ms\n", mat_layers,
                   mat_from, s->position, ms);
    }
  }
}

namespace {

// Replay any committed host_valid bytes intersecting [lo, hi) onto mapped device pages, on the critical lane ordered
// on `stream` (none: landed on return), then subtract the copied intervals from host_valid so VRAM becomes
// authoritative for [lo, hi) while leaving any still-unmapped tail ranges (such as FP8 scale planes or unmapped KV
// tails) intact.
void replay_host_valid_span(ObjectTable& table, HostTransferEngine& xfer, TransferLanes& lanes, int tid, size_t lo,
                            size_t hi, cudaStream_t stream) {
  if (tid < 0 || hi <= lo) return;
  const ObjectRecord& rec = table.get(tid);
  if (!rec.has_host_backing() || rec.host_valid.empty()) return;
  const uint8_t* host = rec.host_ptr();
  if (!host) return;
  std::vector<std::pair<size_t, size_t>> replayed;
  for (const auto& [b, e] : rec.host_valid) {
    const size_t rlo = std::max(b, lo);
    const size_t rhi = std::min(e, hi);
    if (rhi <= rlo) continue;
    uint8_t* dst = table.current_device_ptr(tid, rlo, rhi - rlo);
    (void)lanes.h2d(
        [&](cudaStream_t lane) { (void)copy_h2d_host_aware(xfer, dst, host + rlo, rec.host_tier, rhi - rlo, lane); },
        stream);
    replayed.emplace_back(rlo, rhi);
  }
  if (!stream && !replayed.empty()) lanes.sync(FenceStream::kH2DCritical);
  for (const auto& [rlo, rhi] : replayed) table.clear_host_valid_range(tid, rlo, rhi - rlo);
}

}  // namespace

size_t PagedRuntime::ensure_direct_range(int tid, size_t bytes, cudaStream_t stream, bool zero) {
  size_t& held = direct_held_end_[tid];
  if (bytes <= held) {
    replay_host_valid_span(table_, transfer_engine_, lanes_, tid, 0, bytes, stream);
    return held;
  }
  const ObjectRecord& rec = table_.get(tid);
  if (rec.is_pool_resident()) {
    if (bytes > rec.resident_pool_bytes) {
      throw std::out_of_range("paged K/V binding: direct range for '" + rec.name + "' exceeds its shared pool slot");
    }
    const size_t was = held;
    held = bytes;
    if (zero && was == 0 && stream)
      CK(cudaMemsetAsync(table_.current_device_base_ptr(tid), 0, bytes, stream));
    replay_host_valid_span(table_, transfer_engine_, lanes_, tid, 0, bytes, stream);
    return held;
  }
  if (bytes > rec.va_bytes)
    throw std::out_of_range("paged K/V binding: direct range for '" + rec.name + "' exceeds its VA");
  const StepPiece piece{tid, 0, bytes - held, held};
  table_.acquire_device_range(tid, piece.offset, piece.bytes);
  direct_holds_.push_back(piece);
  const size_t was = held;
  held = bytes;
  if (zero && was == 0 && stream)
    CK(cudaMemsetAsync(rec.device_ptr(), 0, bytes, stream));
  replay_host_valid_span(table_, transfer_engine_, lanes_, tid, 0, bytes, stream);
  return held;
}

size_t PagedRuntime::ensure_direct_span(int tid, size_t offset, size_t bytes, cudaStream_t stream, bool zero) {
  if (offset == 0) return ensure_direct_range(tid, bytes, stream, zero);
  if (bytes == 0) return offset;
  const size_t want_end = offset + bytes;
  const ObjectRecord& rec = table_.get(tid);
  if (rec.is_pool_resident()) {
    if (want_end > rec.resident_pool_bytes) {
      throw std::out_of_range("paged K/V binding: direct span for '" + rec.name + "' exceeds its shared pool slot");
    }
    size_t& held = direct_span_held_end_[{tid, offset}];
    if (held == 0) held = offset;
    if (want_end <= held) {
      replay_host_valid_span(table_, transfer_engine_, lanes_, tid, offset, want_end, stream);
      return held;
    }
    const size_t was = held;
    held = want_end;
    if (zero && was == offset && stream)
      CK(cudaMemsetAsync(table_.current_device_base_ptr(tid) + offset, 0, bytes, stream));
    replay_host_valid_span(table_, transfer_engine_, lanes_, tid, offset, want_end, stream);
    return held;
  }
  if (want_end > rec.va_bytes)
    throw std::out_of_range("paged K/V binding: direct span for '" + rec.name + "' exceeds its VA");
  size_t& held = direct_span_held_end_[{tid, offset}];
  if (held == 0) held = offset;
  if (want_end <= held) {
    replay_host_valid_span(table_, transfer_engine_, lanes_, tid, offset, want_end, stream);
    return held;
  }
  const StepPiece piece{tid, 0, want_end - held, held};
  table_.acquire_device_range(tid, piece.offset, piece.bytes);
  direct_holds_.push_back(piece);
  const size_t was = held;
  held = want_end;
  if (zero && was == offset && stream)
    CK(cudaMemsetAsync(rec.device_ptr() + offset, 0, bytes, stream));
  replay_host_valid_span(table_, transfer_engine_, lanes_, tid, offset, want_end, stream);
  return held;
}

void PagedRuntime::release_direct_kv_holds() {
  note_backing_change();
  if (direct_holds_.empty()) {
    direct_held_end_.clear();
    direct_span_held_end_.clear();
    direct_seq_ = nullptr;
    return;
  }
  executor_.drain();
  for (auto it = direct_holds_.rbegin(); it != direct_holds_.rend(); ++it) {
    try {
      table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
    } catch (...) {
    }
  }
  direct_holds_.clear();
  direct_held_end_.clear();
  direct_span_held_end_.clear();
  direct_seq_ = nullptr;
  // Again after the unmaps: seq_free's drain runs this without residency_mu, so a launch's check between the first
  // advance and the unmaps must not stay current.
  note_backing_change();
}

namespace {

// The table id whose pool slot or fixed VA range contains `ptr` (a scale plane sits inside its data plane's
// object), or -1 (an old-allocation pointer matches nothing). Also yields ptr's offset in the object.
int find_containing(const ObjectTable& table, const void* ptr, size_t* offset) {
  return table.find_device_address(ptr, offset);
}

}  // namespace

bool paged_range_mapped(const flyx_bmodel* m, const uint8_t* ptr, size_t bytes) {
  if (!m || !m->paged || !ptr || bytes == 0) return false;
  const ObjectTable& table = m->paged->objects();
  size_t off = 0;
  bool in_pool = false;
  const int id = table.find_device_address(ptr, &off, &in_pool);
  if (id < 0) return false;
  const ObjectRecord& rec = table.get(id);
  if (in_pool) return bytes <= rec.resident_pool_bytes - off;
  return rec.device_range_mapped(off, bytes);
}

bool paged_range_unmapped(const flyx_bmodel* m, const uint8_t* ptr, size_t bytes) {
  if (!m || !m->paged || !ptr || bytes == 0) return false;
  const ObjectTable& table = m->paged->objects();
  size_t off = 0;
  bool in_pool = false;
  const int id = table.find_device_address(ptr, &off, &in_pool);
  if (id < 0) return false;
  const ObjectRecord& rec = table.get(id);
  if (in_pool) return bytes > rec.resident_pool_bytes - off;
  return !rec.device_range_mapped(off, bytes);
}

namespace {

// The first `active_slots` slots of one of kb's planes (kv_plane_fit.h kv_plane_spans: each stacked cache's data and
// per-layer scale spans from scale_off).
void append_kv_active_spans(const KvBuf& kb, int64_t active_slots, size_t scale_off,
                            std::vector<std::pair<size_t, size_t>>& out) {
  kv_plane_spans(kb.layers, kb.layer_bytes(), size_t(std::max<int64_t>(active_slots, 0)), kb.row, scale_off,
                 size_t(std::max(kb.nkv, 0)) * sizeof(float), out, kb.scale_layer_bytes());
}

void append_draft_active_spans(const KvBuf& kb, int64_t active_slots, std::vector<std::pair<size_t, size_t>>& out) {
  out.clear();
  if (active_slots <= 0 || kb.nkv <= 0 || kb.words <= 0) return;
  const size_t q_bytes = size_t(strata_span(int(active_slots))) * size_t(kb.nkv) * size_t(kb.words) * sizeof(uint32_t);
  const size_t s_bytes = size_t(active_slots) * size_t(kb.nkv) * sizeof(__half2);
  if (q_bytes > 0) {
    out.push_back({0, q_bytes});
    out.push_back({kb.paged_draft_vq_off, q_bytes});
  }
  if (s_bytes > 0) {
    out.push_back({kb.paged_draft_kqs_off, s_bytes});
    out.push_back({kb.paged_draft_vqs_off, s_bytes});
  }
}

bool trim_host_outside_spans(ObjectTable& table, int tid, const std::vector<std::pair<size_t, size_t>>& keep_spans,
                             bool release_whole_if_unpinned, bool keep_pinned) {
  const ObjectRecord& rec = table.get(tid);
  if (!rec.has_host_backing() || rec.is_host_span_backed()) return false;
  if (release_whole_if_unpinned && !keep_pinned) {
    table.release_host_backing(tid);
    return true;
  }
  const size_t gran = rec.granule;
  if (gran == 0 || rec.va_bytes == 0) return false;
  const size_t total_g = rec.va_bytes / gran;
  std::vector<uint8_t> keep_g(total_g, 0);
  for (const auto& [off, bytes] : keep_spans) {
    if (bytes == 0 || off >= rec.va_bytes) continue;
    const size_t end = std::min(rec.va_bytes, off + bytes);
    const size_t first_g = off / gran;
    const size_t end_g = std::min(total_g, (end + gran - 1) / gran);
    for (size_t g = first_g; g < end_g; ++g) keep_g[g] = 1;
  }
  const auto is_backed = [&](size_t g) -> bool {
    if (rec.host_tier == HostTier::pageable) return g < rec.pageable_granules.size() && rec.pageable_granules[g] != 0;
    return g < rec.host_granules.size() && rec.host_granules[g] != 0;
  };
  bool any = false;
  size_t g = 0;
  while (g < total_g) {
    if (keep_g[g] || !is_backed(g)) {
      ++g;
      continue;
    }
    const size_t run_start = g;
    while (g < total_g && !keep_g[g] && is_backed(g)) ++g;
    table.release_host_granule_range(tid, run_start * gran, (g - run_start) * gran);
    any = true;
  }
  return any;
}

}  // namespace

bool paged_round_backed(const flyx_bmodel* m, flyx_seq* s, std::string* why, int rows) noexcept {
  if (!m || !m->paged || !s) return true;
  try {
    const PagedRuntime& rt = *m->paged;
    const uint64_t epoch = rt.backing_epoch();  // read first: a change during the check leaves it unremembered
    const int64_t active_end = std::min<int64_t>(
        std::max<int64_t>(s->cap, 1),
        std::max<int64_t>(int64_t(s->position) + int64_t(s->in_flight_rows()) + std::max(rows, 1), 1));
    if (s->paged_backed_epoch == epoch && active_end <= s->paged_backed_pos) return true;
    const ObjectTable& table = rt.objects();
    const bool own = own_layout_of(s);
    const auto mode = [&]() -> const char* {
      switch (s->paged_kv_mode) {
        case FLYX_PAGED_KV_OWNER: return "OWNER";
        case FLYX_PAGED_KV_OFF: return "OFF";
        default: return "LIVE";
      }
    };
    const auto phase = [&] { return rt.has_plan() ? "phase " + std::to_string(rt.plan_phase()) : std::string("none"); };
    const auto refuse = [&](const std::string& what) {
      if (why) *why = "paged K/V binding: a round of this " + std::string(mode()) + " sequence " + what;
      return false;
    };
    // What a kernel reads through the pointer sync_paged_kv_pointers gives: pinned host_read's host pages, else
    // mapped device pages (pageable host_read is only legal for Strata layers handled by SparseKvFetcher).
    const auto backed = [&](int id, size_t off, size_t bytes, bool allow_pageable) {
      if (bytes == 0) return true;
      if (rt.is_host_read_object(id)) {
        const ObjectRecord& rec = table.get(id);
        if (!allow_pageable && rec.host_tier == HostTier::pageable) return false;
        return rec.host_range_backed(off, bytes);
      }
      return table.device_range_resident_or_bound(id, off, bytes);
    };
    const auto unbacked = [&](int id, size_t off, size_t bytes) {
      return refuse("addresses '" + table.get(id).name + "' [" + std::to_string(off) + ", " +
                    std::to_string(off + bytes) + "), which the live plan (" + phase() +
                    ") neither maps on the device nor reads from host memory: refused before any of its work (an "
                    "OWNER's rounds wait for a plan stating its planes to be published)");
    };
    std::vector<std::pair<size_t, size_t>> spans;
    for (const KvBuf& kb : s->kv) {
      if (kb.paged_k_id < 0 || kb.paged_v_id < 0) continue;
      const auto active = [&](int id) { return rt.is_resident_object(id) || rt.is_host_read_object(id); };
      // sync_paged_kv_pointers' own-layout refusals, here before any member's side effects.
      try {
        if (own && !own_planes_live(table, kb) && (active(kb.paged_k_id) || active(kb.paged_v_id)))
          require_own_planes(table, kb);
        if (own && kb.paged_draft_id >= 0 && active(kb.paged_draft_id)) require_own_draft(table, kb);
      } catch (const std::exception& e) {
        return refuse(std::string("is laid out otherwise by the live plan: ") + e.what());
      }
      const int64_t active_slots =
          kb.ring > 0 ? int64_t(kb.ring)
                      : std::min<int64_t>(std::max<int64_t>(kb.cap, 1), active_end + int64_t(kb.lead_rows));
      bool pageable_staged = false;
      if (kb.paged_draft_id >= 0 && active(kb.paged_draft_id)) {
        append_draft_active_spans(kb, std::min<int64_t>(std::max<int64_t>(kb.cap, 1), active_end), spans);
        for (const auto& [off, len] : spans) {
          if (!backed(kb.paged_draft_id, off, len, /*allow_pageable=*/false))
            return unbacked(kb.paged_draft_id, off, len);
        }
        // A packed copy's pageable tiers: SparseKvFetcher binds k/v/ks/vs to its own staging (sync_bindings),
        // reading cold exact positions from pageable host backing.
        pageable_staged =
            SparseKvFetcher::classify(rt, kb) == flyx::interfaces::SparseKvTier::pageable_staged;
      }
      const struct {
        int id;
        size_t scale_off;
      } planes[] = {{kb.paged_k_id, kb.paged_k_scale_off}, {kb.paged_v_id, kb.paged_v_scale_off}};
      for (const auto& p : planes) {
        append_kv_active_spans(kb, active_slots, p.scale_off, spans);
        for (const auto& [off, len] : spans) {
          if (!backed(p.id, off, len, /*allow_pageable=*/pageable_staged)) return unbacked(p.id, off, len);
        }
      }
    }
    for (const ShortConvBuf& sc : s->sconv) {
      if (!sc.paged || sc.paged_obj_id < 0) continue;
      const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float);
      if (!backed(sc.paged_obj_id, 0, win_bytes, /*allow_pageable=*/false))
        return unbacked(sc.paged_obj_id, 0, win_bytes);
    }
    s->paged_backed_epoch = epoch;
    s->paged_backed_pos = active_end;
    return true;
  } catch (...) {
    try {
      if (why) *why = "paged K/V binding: the check of a round's planes failed";
    } catch (...) {
    }
    return false;
  }
}

bool ensure_active_paged_kv(const flyx_bmodel* m, flyx_seq* s, int64_t active_end, cudaStream_t stream,
                            bool lock_prefill) {
  if (!m || !m->paged || !s) return false;
  PagedRuntime& rt = *m->paged;
  const int64_t target_end = std::min<int64_t>(std::max<int64_t>(s->cap, 1), std::max<int64_t>(active_end, 1));
  if (s->paged_backed_epoch == rt.backing_epoch() && target_end <= s->paged_backed_pos) return false;
  std::unique_lock plock(const_cast<flyx_bmodel*>(m)->prefill_mu, std::defer_lock);
  if (lock_prefill) plock.lock();
  if (s->paged_backed_epoch == rt.backing_epoch() && target_end <= s->paged_backed_pos) return false;
  if (rt.executor().in_pass()) return false;
  ObjectTable& table = rt.objects();
  bool changed = false;
  auto ensure_span = [&](int tid, size_t off, size_t len, bool allow_pageable) {
    if (tid < 0 || len == 0) return;
    if (rt.is_host_read_object(tid)) {
      const ObjectRecord& rec = table.get(tid);
      if (!allow_pageable && rec.host_tier == HostTier::pageable) return;
      if (!rec.host_range_backed(off, len)) {
        table.ensure_host_backing_range(tid, off, len);
        table.add_host_valid_range(tid, off, len);
        changed = true;
      }
      return;
    }
    if (rt.is_resident_object(tid)) {
      if (!table.device_range_resident_or_bound(tid, off, len) && rt.grow_resident_span(tid, off, len)) {
        changed = true;
      }
      if (table.device_range_resident_or_bound(tid, off, len)) {
        replay_host_valid_span(table, rt.transfer_engine(), rt.lanes(), tid, off, off + len, stream);
      }
    }
  };
  std::vector<std::pair<size_t, size_t>> spans;
  for (const KvBuf& kb : s->kv) {
    if (kb.paged_k_id < 0 || kb.paged_v_id < 0) continue;
    const bool draft_active =
        kb.paged_draft_id >= 0 && (rt.is_resident_object(kb.paged_draft_id) || rt.is_host_read_object(kb.paged_draft_id));
    if (draft_active) {
      append_draft_active_spans(kb, std::min<int64_t>(std::max<int64_t>(kb.cap, 1), target_end), spans);
      for (const auto& [off, len] : spans) ensure_span(kb.paged_draft_id, off, len, /*allow_pageable=*/false);
    }
    const bool pageable_staged =
        draft_active && SparseKvFetcher::classify(rt, kb) == flyx::interfaces::SparseKvTier::pageable_staged;
    const int64_t active_slots =
        kb.ring > 0 ? int64_t(kb.ring)
                    : std::min<int64_t>(std::max<int64_t>(kb.cap, 1), target_end + int64_t(kb.lead_rows));
    append_kv_active_spans(kb, active_slots, kb.paged_k_scale_off, spans);
    for (const auto& [off, len] : spans) ensure_span(kb.paged_k_id, off, len, pageable_staged);
    append_kv_active_spans(kb, active_slots, kb.paged_v_scale_off, spans);
    for (const auto& [off, len] : spans) ensure_span(kb.paged_v_id, off, len, pageable_staged);
  }
  for (const ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || sc.paged_obj_id < 0) continue;
    const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float);
    ensure_span(sc.paged_obj_id, 0, win_bytes, /*allow_pageable=*/false);
  }
  return changed;
}

bool commit_paged_kv(const flyx_bmodel* m, const flyx_seq* s, int64_t positions, size_t granules) {
  if (!m || !m->paged || !s) return false;
  PagedRuntime& rt = *m->paged;
  std::lock_guard plock(const_cast<flyx_bmodel*>(m)->prefill_mu);
  if (rt.executor().in_pass()) throw std::logic_error("commit_paged_kv: a pass is running");
  const ObjectTable& table = rt.objects();
  const size_t granule = rt.device_pool().granule();
  size_t mapped = 0;
  std::vector<std::pair<size_t, size_t>> spans;
  for (const KvBuf& kb : s->kv) {
    if (kb.paged_k_id < 0 || kb.paged_v_id < 0) continue;
    const int64_t slots = std::min<int64_t>(kb.ring > 0 ? kb.ring : std::max(kb.cap, 1), positions);
    for (const auto& [tid, scale_off] : {std::pair{kb.paged_k_id, kb.paged_k_scale_off},
                                         std::pair{kb.paged_v_id, kb.paged_v_scale_off}}) {
      if (rt.is_host_read_object(tid)) continue;
      append_kv_active_spans(kb, slots, scale_off, spans);
      for (const auto& [off, len] : spans) {
        if (table.device_range_resident_or_bound(tid, off, len)) continue;
        if (mapped >= granules) return true;
        if (rt.grow_resident_span(tid, off, len)) mapped += (len + granule - 1) / granule;
      }
    }
  }
  return false;
}

bool trim_paged_kv_tail(const flyx_bmodel* m, flyx_seq* s, int64_t active_pos) {
  if (!m || !m->paged || !s) return false;
  PagedRuntime& rt = *m->paged;
  if (rt.executor().in_pass()) return false;
  ObjectTable& table = rt.objects();
  const int64_t keep_slots = std::max<int64_t>(active_pos, 1);
  const bool reset_zero = (active_pos <= 0);
  bool changed = false;
  std::vector<std::pair<size_t, size_t>> keep;
  for (const KvBuf& kb : s->kv) {
    if (kb.ring > 0 || kb.paged_k_id < 0 || kb.paged_v_id < 0) continue;
    const int64_t clamped_slots = std::min<int64_t>(std::max<int64_t>(kb.cap, 1), keep_slots);
    const struct {
      int id;
      size_t scale_off;
    } planes[] = {{kb.paged_k_id, kb.paged_k_scale_off}, {kb.paged_v_id, kb.paged_v_scale_off}};
    for (const auto& p : planes) {
      append_kv_active_spans(kb, clamped_slots, p.scale_off, keep);
      if (rt.is_resident_object(p.id)) {
        if (rt.trim_resident_object_spans(p.id, keep)) changed = true;
      }
      const bool is_hr = rt.is_host_read_object(p.id);
      if (reset_zero || is_hr) {
        if (trim_host_outside_spans(table, p.id, keep, /*release_whole_if_unpinned=*/reset_zero,
                                    /*keep_pinned=*/is_hr)) {
          changed = true;
        }
      }
    }
    if (kb.paged_draft_id >= 0) {
      append_draft_active_spans(kb, clamped_slots, keep);
      if (rt.is_resident_object(kb.paged_draft_id)) {
        if (rt.trim_resident_object_spans(kb.paged_draft_id, keep)) changed = true;
      }
      const bool is_hr = rt.is_host_read_object(kb.paged_draft_id);
      if (reset_zero || is_hr) {
        if (trim_host_outside_spans(table, kb.paged_draft_id, keep, /*release_whole_if_unpinned=*/reset_zero,
                                    /*keep_pinned=*/is_hr)) {
          changed = true;
        }
      }
    }
  }
  if (changed) {
    s->paged_backed_epoch = 0;
    s->paged_backed_pos = 0;
  }
  return changed;
}

PagedHome paged_range_home(const flyx_bmodel* m, int tid, size_t offset, size_t bytes) {
  if (!m || !m->paged || tid < 0) return PagedHome::none;
  const ObjectTable& objs = m->paged->objects();
  return paged_home(objs.device_range_resident_or_bound(tid, offset, bytes),
                    objs.get(tid).host_range_valid(offset, bytes));
}

void paged_move(const flyx_bmodel* m, int tid, size_t offset, void* host, size_t bytes, bool save, cudaStream_t stream) {
  if (bytes == 0) return;
  ObjectTable& objs = m->paged->objects();
  TransferLanes& lanes = m->paged->lanes();
  const ObjectRecord& rec = objs.get(tid);
  const bool dev_mapped = objs.device_range_resident_or_bound(tid, offset, bytes);
  // The copies go on the runtime's lanes (into host memory: kD2H; into the device: kH2DCritical), ordered on
  // `stream` as if issued there: after the state the stream computed, before what it computes from the restore.
  auto copy = [&](FenceStream lane, void* dst, const void* src, cudaMemcpyKind kind) {
    (void)lanes.issue(lane, [&](cudaStream_t on) { CK(cudaMemcpyAsync(dst, src, bytes, kind, on)); }, stream);
  };
  if (save) {
    switch (paged_home(dev_mapped, rec.host_range_valid(offset, bytes))) {
      case PagedHome::device:
        copy(FenceStream::kD2H, host, objs.current_device_ptr(tid, offset, bytes), cudaMemcpyDeviceToHost);
        return;
      case PagedHome::host:
        copy(FenceStream::kD2H, host, rec.host_ptr() + offset, cudaMemcpyHostToHost);
        return;
      case PagedHome::none:
        throw std::logic_error("paged checkpoint save: '" + rec.name + "' range [" + std::to_string(offset) + ", " +
                               std::to_string(offset + bytes) +
                               ") has neither mapped device pages nor valid host copy");
    }
    return;
  }
  const PagedLoadTargets to = paged_load_targets(dev_mapped, rec.has_host_copy());
  if (to.device)
    copy(FenceStream::kH2DCritical, objs.current_device_ptr(tid, offset, bytes), host, cudaMemcpyHostToDevice);
  if (to.host) {
    objs.ensure_host_backing_range(tid, offset, bytes);
    copy(FenceStream::kD2H, rec.host_ptr() + offset, host, cudaMemcpyHostToHost);
    objs.add_host_valid_range(tid, offset, bytes);
  }
}

void paged_ensure_host(const flyx_bmodel* m, int tid, size_t offset, size_t bytes) {
  if (bytes == 0) return;
  m->paged->objects().ensure_host_backing_range(tid, offset, bytes);
}

void paged_fill_host_window(const flyx_bmodel* m, int tid, size_t lo, size_t hi) {
  if (hi <= lo) return;
  ObjectTable& objs = m->paged->objects();
  objs.ensure_host_backing_range(tid, lo, hi - lo);
  const ObjectRecord& rec = objs.get(tid);
  for (const auto& [b, e] : paged_uncovered(rec.host_valid, lo, hi)) std::memset(rec.host_ptr() + b, 0, e - b);
  objs.add_host_valid_range(tid, lo, hi - lo);
}

void paged_zero_host_valid(const flyx_bmodel* m, int tid, size_t lo, size_t hi) {
  if (!m || !m->paged || tid < 0 || hi <= lo) return;
  const ObjectRecord& rec = m->paged->objects().get(tid);
  if (!rec.host_ptr()) return;
  for (const auto& [b, e] : rec.host_valid) {
    const size_t from = std::max(b, lo), to = std::min(e, hi);
    if (from < to) std::memset(rec.host_ptr() + from, 0, to - from);
  }
}

bool paged_window_host_foldable(const flyx_bmodel* m, int tid, const void* win, size_t win_bytes) {
  if (!m || !m->paged || tid < 0 || !win || win_bytes == 0) return false;
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& objs = rt.objects();
  if (size_t(tid) >= objs.size()) return false;
  const ObjectRecord& rec = objs.get(tid);
  if (rec.kind != ObjectClass::recurrent_state || rt.is_host_read_object(tid)) return false;
  if (rec.is_pool_resident() || rec.is_arena_bound() || static_cast<const uint8_t*>(win) != rec.fixed_device_ptr() ||
      win_bytes > rec.va_bytes || rec.granule == 0)
    return false;
  // Not one granule of it mapped (device_range_mapped asks the converse: all of them): a window partly on the device
  // has no single home a fold could take, and goes to the caller's reset.
  const size_t granules = (win_bytes + rec.granule - 1) / rec.granule;
  for (size_t g = 0; g < granules && g < rec.device_granules.size(); ++g)
    if (rec.device_granules[g] != 0) return false;
  return rec.host_range_valid(0, win_bytes);
}

void paged_fold_host_window(const flyx_bmodel* m, int tid, size_t slot_floats, int in_slot, int out_slot, int channels,
                            int conv, int rows, const float* replay, cudaStream_t stream) {
  const int hist = conv - 1;
  const ObjectRecord& rec = m->paged->objects().get(tid);
  const size_t slot_bytes = slot_floats * sizeof(float);
  if (hist < 1 || channels <= 0 || rows < 0 || in_slot < 0 || out_slot < 0 || in_slot == out_slot ||
      size_t(hist) * size_t(channels) > slot_floats ||
      (size_t(std::max(in_slot, out_slot)) + 1) * slot_bytes > rec.logical_bytes || !rec.host_ptr() ||
      (rows > 0 && !replay))
    throw std::logic_error("paged ShortConv fold: window '" + rec.name + "' cannot hold slot " +
                           std::to_string(in_slot) + " -> " + std::to_string(out_slot) + " of " +
                           std::to_string(hist) + " rows x " + std::to_string(channels) + " channels");
  const size_t row = size_t(channels) * sizeof(float);
  // As the kernel's src_r = rows - hist + k: k < hist - rows reads the input slot's row rows + k, the rest replay row
  // src_r.  The two destinations are disjoint, and out_slot is not in_slot (FLYX_ROUND_SLOTS > 1: round r + 1's slot).
  const int fresh = std::min(rows, hist), kept = hist - fresh;
  uint8_t* out = rec.host_ptr() + size_t(out_slot) * slot_bytes;
  const uint8_t* in = rec.host_ptr() + size_t(in_slot) * slot_bytes;
  if (kept <= 0 && fresh <= 0) return;
  // Both land in host memory: the D2H lane, ordered on `stream` as if issued there.
  (void)m->paged->lanes().d2h(
      [&](cudaStream_t lane) {
        if (kept > 0)
          CK(cudaMemcpyAsync(out, in + size_t(fresh) * row, size_t(kept) * row, cudaMemcpyHostToHost, lane));
        if (fresh > 0)
          CK(cudaMemcpyAsync(out + size_t(kept) * row, replay + size_t(rows - fresh) * size_t(channels),
                             size_t(fresh) * row, cudaMemcpyDeviceToHost, lane));
      },
      stream);
}

bool ensure_direct_kv_mapped(const flyx_bmodel* m, const flyx_seq* s, cudaStream_t stream, int64_t active_end) {
  if (!m || !m->paged || !s) return false;
  PagedRuntime& rt = *m->paged;
  const ObjectTable& table = rt.objects();
  // Holds outlive the sequence that acquired them (load calibration's scratch sequence frees its seq
  // while the holds persist until the next load_plan). A fresh sequence starting at position 0
  // (including one whose heap address reuses a freed sequence) must start with zero ShortConv history;
  // a sequence continuing past position 0 (e.g., a direct tail pass after plan-active passes on resident
  // recurrent_state objects) must preserve its already-backed ShortConv windows.
  const bool zero_sconv = (s->position == 0);
  const int64_t default_end =
      std::max<int64_t>(int64_t(s->position) + int64_t(s->in_flight_rows()) +
                            std::max<int64_t>(s->pass_cap, FLYX_MAX_WIDE_ROWS),
                        1);
  const int64_t want_end =
      std::min<int64_t>(std::max<int64_t>(s->cap, 1), active_end > 0 ? active_end : default_end);
  bool any = false;
  std::vector<std::pair<size_t, size_t>> spans;
  for (const KvBuf& kb : s->kv) {
    const int64_t positions =
        kb.ring > 0 ? int64_t(kb.ring)
                    : std::min<int64_t>(std::max<int64_t>(s->cap, 1), want_end + int64_t(kb.lead_rows));
    if (positions <= 0 || kb.row == 0) continue;
    const size_t scale_row = size_t(kb.nkv) * sizeof(float);
    // The data planes' spans (each stacked cache's) and the scales', each from where its pointer sits in its object.
    const struct {
      const void* ptr;
      int layers;
      size_t layer_bytes;
      size_t row;
    } planes[] = {{kb.k, kb.layers, kb.layer_bytes(), kb.row},
                  {kb.v, kb.layers, kb.layer_bytes(), kb.row},
                  {kb.ks, kb.layers, kb.scale_layer_bytes(), scale_row},
                  {kb.vs, kb.layers, kb.scale_layer_bytes(), scale_row}};
    for (const auto& plane : planes) {
      size_t off = 0;
      const int tid = find_containing(table, plane.ptr, &off);
      if (tid < 0) continue;
      kv_plane_spans(plane.layers, plane.layer_bytes, size_t(positions), plane.row, 0, 0, spans);
      if (spans.empty()) continue;
      for (const auto& [at, bytes] : spans) rt.ensure_direct_span(tid, off + at, bytes, stream, /*zero=*/false);
      any = true;
    }
  }
  for (const ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || !sc.win) continue;
    size_t off = 0;
    const int tid = find_containing(table, sc.win, &off);
    if (tid < 0) continue;
    const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float);
    const bool already_backed = table.device_range_resident_or_bound(tid, off, win_bytes);
    if (zero_sconv) rt.objects().clear_host_valid_range(tid, off, win_bytes);
    rt.ensure_direct_range(tid, off + win_bytes, stream, /*zero=*/!already_backed);
    if (zero_sconv && already_backed && stream) CK(cudaMemsetAsync(sc.win, 0, win_bytes, stream));
    any = true;
  }
  if (any) rt.set_direct_seq(s);
  return any;
}

void bind_paged_kv(const flyx_bmodel* m, bool* copies_pending) {
  if (copies_pending) *copies_pending = false;
  if (!m || !m->paged) return;
  PagedRuntime& rt = *m->paged;
  // Nothing of this class pinned (load/prefill publishes): the executor's lists own the mapping then.
  bool any = false;
  for (const StepPiece& piece : rt.fixed_resident_pieces()) {
    const ObjectClass kind = rt.objects().get(piece.object).kind;
    if (kind == ObjectClass::kv_exact || kind == ObjectClass::recurrent_state) any = true;
  }
  if (!any) return;

  // The reloads go on the runtime's critical lane (TransferLanes::h2d), where the executor's pulls go too.
  TransferLanes& lanes = rt.lanes();
  uint64_t copied = 0;
  bool any_async = false;
  const auto t0 = std::chrono::steady_clock::now();
  try {
    std::vector<std::pair<int, std::pair<size_t, size_t>>> reloaded_ranges;
    std::unordered_set<int> seen_tids;
    for (const StepPiece& piece : rt.fixed_resident_pieces()) {
      if (!seen_tids.insert(piece.object).second) continue;
      const ObjectRecord& rec = rt.objects().get(piece.object);
      if (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::recurrent_state) continue;
      if (!rec.has_host_backing() || rec.host_valid.empty()) continue;
      const uint8_t* host = rec.host_ptr();
      if (!host) continue;
      // Only the ranges a prefill write-back committed that intersect currently mapped device pages:
      // demand-paged decode plans map active spans only, so clipping each host_valid interval against
      // mapped device granule runs avoids touching unmapped tail granules while copying every live byte.
      if (rec.is_pool_resident()) {
        const size_t cap = rec.resident_pool_bytes;
        for (const auto& [begin, end] : rec.host_valid) {
          const size_t lo = begin, hi = end < cap ? end : cap;
          if (hi <= lo) continue;
          uint8_t* dst = rt.objects().current_device_ptr(piece.object, lo, hi - lo);
          (void)lanes.h2d([&](cudaStream_t lane) {
            if (!copy_h2d_host_aware(rt.transfer_engine(), dst, host + lo, rec.host_tier, hi - lo, lane)
                     .destination_ready)
              any_async = true;
          });
          copied += hi - lo;
          reloaded_ranges.push_back({piece.object, {lo, hi - lo}});
        }
      } else if (rec.granule > 0) {
        const size_t gran = rec.granule;
        const size_t cap = rec.va_bytes;
        for (const auto& [begin, end] : rec.host_valid) {
          const size_t r_lo = begin, r_hi = end < cap ? end : cap;
          if (r_hi <= r_lo) continue;
          const size_t first_g = r_lo / gran;
          const size_t end_g = std::min((r_hi + gran - 1) / gran, rec.device_granules.size());
          size_t g = first_g;
          while (g < end_g) {
            if (!rec.device_granules[g]) {
              ++g;
              continue;
            }
            const size_t run_start = g;
            while (g < end_g && rec.device_granules[g]) ++g;
            const size_t lo = std::max(r_lo, run_start * gran);
            const size_t hi = std::min(r_hi, g * gran);
            if (hi <= lo) continue;
            uint8_t* dst = rt.objects().current_device_ptr(piece.object, lo, hi - lo);
            (void)lanes.h2d([&](cudaStream_t lane) {
              if (!copy_h2d_host_aware(rt.transfer_engine(), dst, host + lo, rec.host_tier, hi - lo, lane)
                       .destination_ready)
                any_async = true;
            });
            copied += hi - lo;
            reloaded_ranges.push_back({piece.object, {lo, hi - lo}});
          }
        }
      }
    }
    // Once scheduled onto the lane (drained before any future load_plan or kernel), VRAM holds the authoritative
    // state for the copied spans; subtract only those spans from host_valid so later publishes never replay stale
    // bytes while preserving any still-unmapped tail spans for future growth.
    for (const auto& [tid, range] : reloaded_ranges) {
      rt.objects().clear_host_valid_range(tid, range.first, range.second);
    }
    if (copies_pending) {
      *copies_pending = any_async;
    } else if (any_async) {
      lanes.sync(FenceStream::kH2DCritical);
    }
  } catch (...) {
    try {
      lanes.sync(FenceStream::kH2DCritical);  // nothing queued outlives the failure's cleanup
    } catch (...) {
      (void)cudaGetLastError();
    }
    throw;
  }
  if (m->verbose && copied > 0 && !copies_pending) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "flyx-cuda: paged decode reload: %.1f MiB host-valid K/V and ShortConv copied in %.3f ms\n",
                 double(copied) / double(1 << 20), ms);
  }
}

}  // namespace flyx::cuda::paged
