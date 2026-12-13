// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/bind_kv.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/kv_draft_fit.h"
#include "backends/cuda/runtime/paged/kv_plane_fit.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"
#include "core/interfaces/op_sizing.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {
namespace {

constexpr int kOwnerVisit = FLYX_RES_OWNER_VISIT;

// The table id of the (kind, owner, part) object, or -1 when the model published none for it.
int find_plane(const flyx_bmodel* m, ObjectClass kind, int visit, int part) {
  if (!m || !m->paged) return -1;
  const ObjectTable& table = m->paged->objects();
  for (size_t i = 0; i < table.size(); ++i) {
    const ObjectRecord& rec = table.get(int(i));
    if (rec.kind == kind && rec.owner_kind == kOwnerVisit && rec.owner_index == visit && rec.part == part)
      return int(i);
  }
  return -1;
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
  bool fp8, ring;
  size_t slots, srow;
};
OwnPlanes own_planes(const KvBuf& kb) {
  OwnPlanes o;
  o.fp8 = kb.paged_k_scale_off > 0;
  o.ring = kb.ring > 0;
  o.slots = size_t(std::max(o.ring ? kb.ring : kb.cap, 0));
  o.srow = o.fp8 ? size_t(std::max(kb.nkv, 0)) * sizeof(float) : 0;
  return o;
}
bool own_planes_live(const ObjectTable& table, const KvBuf& kb) {
  const OwnPlanes o = own_planes(kb);
  return kv_plane_live(table.get(kb.paged_k_id).logical_bytes, o.slots, kb.row, o.fp8, o.srow, o.ring) &&
         kv_plane_live(table.get(kb.paged_v_id).logical_bytes, o.slots, kb.row, o.fp8, o.srow, o.ring);
}
void require_own_planes(const ObjectTable& table, const KvBuf& kb) {
  const OwnPlanes o = own_planes(kb);
  for (const int id : {kb.paged_k_id, kb.paged_v_id}) {
    const ObjectRecord& rec = table.get(id);
    if (!kv_plane_live(rec.logical_bytes, o.slots, kb.row, o.fp8, o.srow, o.ring))
      throw mismatch(rec, kv_plane_live_need(rec.logical_bytes, o.slots, kb.row, o.fp8, o.srow, o.ring));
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

}  // namespace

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

PagedKvPlanes paged_kv_planes(const flyx_bmodel* m, int visit, int64_t positions, size_t plane_row, bool fp8,
                              size_t scale_row, bool ring, bool own_layout) {
  PagedKvPlanes out;
  if (!m || !m->paged || visit < 0 || positions <= 0) return out;
  const ObjectTable& table = m->paged->objects();
  const int k_id = find_plane(m, ObjectClass::kv_exact, visit, 0);
  if (k_id < 0) return out;  // not covered by the manifest: the old allocation path serves this visit
  const int v_id = find_plane(m, ObjectClass::kv_exact, visit, 1);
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

bool has_paged_kv_draft(const flyx_bmodel* m) {
  if (!m || !m->paged) return false;
  const ObjectTable& table = m->paged->objects();
  for (size_t i = 0; i < table.size(); ++i) {
    const ObjectRecord& rec = table.get(int(i));
    if (rec.kind == ObjectClass::kv_draft && rec.owner_kind == kOwnerVisit && rec.va_bytes > 0) return true;
  }
  return false;
}

PagedKvDraft paged_kv_draft(const flyx_bmodel* m, int visit, int64_t cap, int nkv, int hd, int bits, bool own_layout) {
  PagedKvDraft out;
  if (!m || !m->paged || visit < 0 || cap <= 0 || nkv <= 0 || hd <= 0) return out;
  const int id = find_plane(m, ObjectClass::kv_draft, visit, 0);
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

uint8_t* paged_recurrent_win(const flyx_bmodel* m, int visit, size_t win_bytes, int* out_id) {
  if (!m || !m->paged || visit < 0) return nullptr;
  const int id = find_plane(m, ObjectClass::recurrent_state, visit, 0);
  if (id < 0) return nullptr;
  const ObjectRecord& rec = m->paged->objects().get(id);
  if (rec.va_bytes < win_bytes || rec.logical_bytes != win_bytes)
    throw mismatch(rec, std::to_string(win_bytes) + " B of ShortConv window");
  if (out_id) *out_id = id;
  return m->paged->objects().current_device_base_ptr(id);
}

void rebind_step_kv_pointers(const flyx_bmodel* m, flyx_seq* s, int visit) {
  if (!m || !m->paged || !s || visit < 0) return;
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& table = rt.objects();
  auto resolve_live = [&](int id) -> uint8_t* {
    if (rt.is_host_read_object(id)) return table.get(id).host_ptr();
    return table.current_device_base_ptr(id);
  };
  const bool own = own_layout_of(s);
  for (size_t ki = 0; ki < s->kv.size(); ++ki) {
    KvBuf& kb = s->kv[ki];
    if (kb.paged_visit != visit || kb.paged_k_id < 0 || kb.paged_v_id < 0) continue;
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
          drec.logical_bytes > 0 && table.device_range_resident_or_bound(kb.paged_draft_id, 0, drec.logical_bytes);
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
  for (ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || sc.paged_visit != visit || sc.paged_obj_id < 0) continue;
    sc.win = reinterpret_cast<float*>(table.current_device_base_ptr(sc.paged_obj_id));
  }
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
  if (!m || !m->paged || !s) return;
  PagedRuntime& rt = *m->paged;
  const ObjectTable& table = rt.objects();
  auto resolve_live = [&](int id) -> uint8_t* {
    if (rt.is_host_read_object(id)) return table.get(id).host_ptr();
    return table.current_device_base_ptr(id);
  };
  bool any_ptr_changed = false;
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
      if (kb.kq != new_kq || kb.vq != new_vq || kb.kqs != new_kqs || kb.vqs != new_vqs ||
          kb.paged_draft_host_read != new_d_hr) {
        any_ptr_changed = true;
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
    if (s->sparse_kv_fetcher && s->sparse_kv_fetcher->unbind_layer(s, int(ki))) {
      any_ptr_changed = true;
    }

    uint8_t* k_base = resolve_live(kb.paged_k_id);
    uint8_t* v_base = resolve_live(kb.paged_v_id);
    const bool kv_hr = rt.is_host_read_object(kb.paged_k_id) || rt.is_host_read_object(kb.paged_v_id);
    float* new_ks = kb.paged_k_scale_off > 0 ? reinterpret_cast<float*>(k_base + kb.paged_k_scale_off) : kb.ks;
    float* new_vs = kb.paged_v_scale_off > 0 ? reinterpret_cast<float*>(v_base + kb.paged_v_scale_off) : kb.vs;
    if (kb.k != k_base || kb.v != v_base || kb.ks != new_ks || kb.vs != new_vs || kb.paged_kv_host_read != kv_hr) {
      any_ptr_changed = true;
    }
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
    if (s->sparse_kv_fetcher->sync_bindings(m, s, want_rows)) {
      any_ptr_changed = true;
    }
  } else if (s->sparse_kv_fetcher) {
    if (s->sparse_kv_fetcher->unbind_all(s)) {
      any_ptr_changed = true;
    }
  }
  for (ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || sc.paged_obj_id < 0) continue;
    float* new_win = reinterpret_cast<float*>(resolve_live(sc.paged_obj_id));
    if (sc.win != new_win) any_ptr_changed = true;
    sc.win = new_win;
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
      CK(cudaMemcpyAsync(s->sconv_layers, host.data(), host.size() * sizeof(ShortConvLayer), cudaMemcpyHostToDevice,
                         s->st));
      CK(cudaStreamSynchronize(s->st));
    }
  }
  if (materialize_draft && any_draft_active) {
    if (ensure_paged_strata_scratch(m, s, want_rows)) {
      any_ptr_changed = true;
    }
    int mat_layers = 0;
    int mat_from = INT32_MAX;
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
    if (m->verbose && mat_layers > 0) {
      CK(cudaStreamSynchronize(s->st));
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "flyx-cuda: materialized Strata kv_draft for %d layers [%d..%d) in %.2f ms\n", mat_layers,
                   mat_from, s->position, ms);
    }
  }
  if (any_ptr_changed) {
    const_cast<flyx_bmodel*>(m)->opened_epoch.fetch_add(1, std::memory_order_relaxed);
  }
}

size_t PagedRuntime::ensure_direct_range(int tid, size_t bytes, cudaStream_t stream, bool zero) {
  size_t& held = direct_held_end_[tid];
  if (bytes <= held) return held;
  const ObjectRecord& rec = table_.get(tid);
  if (rec.is_pool_resident()) {
    if (bytes > rec.resident_pool_bytes) {
      throw std::out_of_range("paged K/V binding: direct range for '" + rec.name + "' exceeds its shared pool slot");
    }
    const size_t was = held;
    held = bytes;
    if (zero && was == 0 && stream)
      CK(cudaMemsetAsync(table_.current_device_base_ptr(tid), 0, bytes, stream));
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
    if (want_end <= held) return held;
    const size_t was = held;
    held = want_end;
    if (zero && was == offset && stream)
      CK(cudaMemsetAsync(table_.current_device_base_ptr(tid) + offset, 0, bytes, stream));
    return held;
  }
  if (want_end > rec.va_bytes)
    throw std::out_of_range("paged K/V binding: direct span for '" + rec.name + "' exceeds its VA");
  size_t& held = direct_span_held_end_[{tid, offset}];
  if (held == 0) held = offset;
  if (want_end <= held) return held;
  const StepPiece piece{tid, 0, want_end - held, held};
  table_.acquire_device_range(tid, piece.offset, piece.bytes);
  direct_holds_.push_back(piece);
  const size_t was = held;
  held = want_end;
  if (zero && was == offset && stream)
    CK(cudaMemsetAsync(rec.device_ptr() + offset, 0, bytes, stream));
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

// The table id whose fixed VA range contains `ptr` (a scale plane sits inside its data plane's
// object), or -1 (an old-allocation pointer matches nothing). Also yields ptr's offset in the object.
int find_containing(const ObjectTable& table, const void* ptr, size_t* offset) {
  if (!ptr) return -1;
  const auto addr = reinterpret_cast<uintptr_t>(ptr);
  const auto arena = reinterpret_cast<uintptr_t>(table.stream_arena_ptr());
  for (size_t i = 0; i < table.size(); ++i) {
    const ObjectRecord& rec = table.get(int(i));
    if (rec.is_pool_resident() && arena) {
      const uintptr_t pbase = arena + rec.resident_pool_offset;
      if (addr >= pbase && addr < pbase + rec.resident_pool_bytes) {
        *offset = size_t(addr - pbase);
        return int(i);
      }
    }
    const auto base = reinterpret_cast<uintptr_t>(rec.device_ptr());
    if (base && addr >= base && addr < base + rec.va_bytes) {
      *offset = size_t(addr - base);
      return int(i);
    }
  }
  return -1;
}

}  // namespace

bool paged_range_mapped(const flyx_bmodel* m, const uint8_t* ptr, size_t bytes) {
  if (!m || !m->paged || !ptr || bytes == 0) return false;
  const ObjectTable& table = m->paged->objects();
  const auto addr = reinterpret_cast<uintptr_t>(ptr);
  const auto arena = reinterpret_cast<uintptr_t>(table.stream_arena_ptr());
  for (size_t i = 0; i < table.size(); ++i) {
    const ObjectRecord& rec = table.get(int(i));
    if (rec.is_pool_resident() && arena) {
      const uintptr_t pbase = arena + rec.resident_pool_offset;
      if (addr >= pbase && addr < pbase + rec.resident_pool_bytes) {
        const size_t off = size_t(addr - pbase);
        return bytes <= rec.resident_pool_bytes - off;
      }
    }
    const auto base = reinterpret_cast<uintptr_t>(rec.fixed_device_ptr());
    if (base && addr >= base && addr < base + rec.va_bytes) {
      const size_t off = size_t(addr - base);
      return rec.device_range_mapped(off, bytes);
    }
  }
  return false;
}

bool paged_range_unmapped(const flyx_bmodel* m, const uint8_t* ptr, size_t bytes) {
  if (!m || !m->paged || !ptr || bytes == 0) return false;
  size_t off = 0;
  const int id = find_containing(m->paged->objects(), ptr, &off);
  // find_containing matched either the pool slot or the fixed VA; paged_range_mapped tells which pages back it.
  return id >= 0 && !paged_range_mapped(m, ptr, bytes);
}

bool paged_round_backed(const flyx_bmodel* m, flyx_seq* s, std::string* why) noexcept {
  if (!m || !m->paged || !s) return true;
  try {
    const PagedRuntime& rt = *m->paged;
    const uint64_t epoch = rt.backing_epoch();  // read first: a change during the check leaves it unremembered
    if (s->paged_backed_epoch == epoch) return true;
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
    // What a kernel reads through the pointer sync_paged_kv_pointers gives: host_read's host pages, else device pages.
    const auto backed = [&](int id, size_t off, size_t bytes) {
      return rt.is_host_read_object(id) || table.device_range_resident_or_bound(id, off, bytes);
    };
    const auto unbacked = [&](int id, size_t off, size_t bytes) {
      return refuse("addresses '" + table.get(id).name + "' [" + std::to_string(off) + ", " +
                    std::to_string(off + bytes) + "), which the live plan (" + phase() +
                    ") neither maps on the device nor reads from host memory: refused before any of its work (an "
                    "OWNER's rounds wait for a plan stating its planes to be published)");
    };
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
      // A packed copy's pageable tiers: SparseKvFetcher binds k/v/ks/vs to its own staging (sync_bindings).
      if (kb.paged_draft_id >= 0 && active(kb.paged_draft_id) &&
          SparseKvFetcher::classify(rt, kb) == flyx::interfaces::SparseKvTier::pageable_staged)
        continue;
      const size_t slots = size_t(std::max(kb.ring > 0 ? kb.ring : kb.cap, 0));
      const size_t plane = slots * kb.row, scales = slots * size_t(std::max(kb.nkv, 0)) * sizeof(float);
      const struct {
        int id;
        size_t scale_off;
      } planes[] = {{kb.paged_k_id, kb.paged_k_scale_off}, {kb.paged_v_id, kb.paged_v_scale_off}};
      for (const auto& p : planes) {
        if (!backed(p.id, 0, plane)) return unbacked(p.id, 0, plane);
        if (p.scale_off > 0 && !backed(p.id, p.scale_off, scales)) return unbacked(p.id, p.scale_off, scales);
      }
    }
    for (const ShortConvBuf& sc : s->sconv) {
      if (!sc.paged || sc.paged_obj_id < 0) continue;
      const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float);
      if (!backed(sc.paged_obj_id, 0, win_bytes)) return unbacked(sc.paged_obj_id, 0, win_bytes);
    }
    s->paged_backed_epoch = epoch;
    return true;
  } catch (...) {
    try {
      if (why) *why = "paged K/V binding: the check of a round's planes failed";
    } catch (...) {
    }
    return false;
  }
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
  const ObjectRecord& rec = objs.get(tid);
  const bool dev_mapped = objs.device_range_resident_or_bound(tid, offset, bytes);
  if (save) {
    switch (paged_home(dev_mapped, rec.host_range_valid(offset, bytes))) {
      case PagedHome::device:
        CK(cudaMemcpyAsync(host, objs.current_device_ptr(tid, offset, bytes), bytes, cudaMemcpyDeviceToHost, stream));
        return;
      case PagedHome::host:
        CK(cudaMemcpyAsync(host, rec.host_ptr() + offset, bytes, cudaMemcpyHostToHost, stream));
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
    CK(cudaMemcpyAsync(objs.current_device_ptr(tid, offset, bytes), host, bytes, cudaMemcpyHostToDevice, stream));
  if (to.host) {
    objs.ensure_host_backing_range(tid, offset, bytes);
    CK(cudaMemcpyAsync(rec.host_ptr() + offset, host, bytes, cudaMemcpyHostToHost, stream));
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
  if (kept > 0)
    CK(cudaMemcpyAsync(out, in + size_t(fresh) * row, size_t(kept) * row, cudaMemcpyHostToHost, stream));
  if (fresh > 0)
    CK(cudaMemcpyAsync(out + size_t(kept) * row, replay + size_t(rows - fresh) * size_t(channels), size_t(fresh) * row,
                       cudaMemcpyDeviceToHost, stream));
}

bool ensure_direct_kv_mapped(const flyx_bmodel* m, const flyx_seq* s, cudaStream_t stream) {
  if (!m || !m->paged || !s) return false;
  PagedRuntime& rt = *m->paged;
  const ObjectTable& table = rt.objects();
  // Holds outlive the sequence that acquired them (load calibration's scratch sequence frees its seq
  // while the holds persist until the next load_plan). A fresh sequence starting at position 0
  // (including one whose heap address reuses a freed sequence) must start with zero ShortConv history;
  // a sequence continuing past position 0 (e.g., a direct tail pass after plan-active passes on resident
  // recurrent_state objects) must preserve its already-backed ShortConv windows.
  const bool zero_sconv = (s->position == 0);
  bool any = false;
  for (const KvBuf& kb : s->kv) {
    const int64_t positions = kb.ring > 0 ? kb.ring : s->cap;
    if (positions <= 0 || kb.row == 0) continue;
    const size_t plane_need = size_t(positions) * kb.row;
    const size_t scale_need = size_t(positions) * size_t(kb.nkv) * sizeof(float);
    const struct {
      const void* ptr;
      size_t need;
    } planes[] = {{kb.k, plane_need}, {kb.v, plane_need}, {kb.ks, scale_need}, {kb.vs, scale_need}};
    for (const auto& plane : planes) {
      size_t off = 0;
      const int tid = find_containing(table, plane.ptr, &off);
      if (tid < 0 || plane.need == 0) continue;
      rt.ensure_direct_span(tid, off, plane.need, stream, /*zero=*/false);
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
    rt.ensure_direct_range(tid, off + win_bytes, stream, /*zero=*/!already_backed);
    if (zero_sconv && already_backed && stream) CK(cudaMemsetAsync(sc.win, 0, win_bytes, stream));
    any = true;
  }
  if (any) rt.set_direct_seq(s);
  return any;
}

void bind_paged_kv(const flyx_bmodel* m, cudaStream_t* async_stream) {
  if (!m || !m->paged) return;
  PagedRuntime& rt = *m->paged;
  // Nothing of this class pinned (load/prefill publishes): the executor's lists own the mapping then.
  bool any = false;
  for (const StepPiece& piece : rt.resident_pieces()) {
    const ObjectClass kind = rt.objects().get(piece.object).kind;
    if (kind == ObjectClass::kv_exact || kind == ObjectClass::recurrent_state) any = true;
  }
  if (!any) return;

  cudaStream_t stream = rt.executor().copy_stream();
  bool owns_stream = false;
  if (!stream) {
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    owns_stream = true;
  }
  uint64_t copied = 0;
  bool any_async = false;
  const auto t0 = std::chrono::steady_clock::now();
  try {
    std::vector<int> reloaded_tids;
    for (const StepPiece& piece : rt.resident_pieces()) {
      const ObjectRecord& rec = rt.objects().get(piece.object);
      if (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::recurrent_state) continue;
      if (!rec.has_host_backing() || rec.host_valid.empty()) continue;
      const uint8_t* host = rec.host_ptr();
      if (!host) continue;
      // Only the ranges a prefill write-back committed: positions the decode rounds since wrote (and
      // ranges never written) keep whatever the pinned pages already hold. The whole committed range
      // copies (clamped to the VA reservation, which the pin's granule rounding covers): a decode
      // plan's logical bytes can be smaller than the prefill layout's extent (its slots come from
      // the decode context), and truncating to them would cut the scale planes' tail.
      const size_t cap = rec.is_pool_resident() ? rec.resident_pool_bytes : rec.va_bytes;
      bool copied_any = false;
      for (const auto& [begin, end] : rec.host_valid) {
        const size_t lo = begin, hi = end < cap ? end : cap;
        if (hi <= lo) continue;
        uint8_t* dst = rt.objects().current_device_ptr(piece.object, lo, hi - lo);
        const bool synced = copy_h2d_host_aware(dst, host + lo, rec.host_tier, hi - lo, stream);
        if (!synced) any_async = true;
        copied += hi - lo;
        copied_any = true;
      }
      if (copied_any) reloaded_tids.push_back(piece.object);
    }
    // Once scheduled onto `stream` (drained before any future load_plan or kernel), VRAM holds the authoritative
    // state for these resident KV/ShortConv objects; clear host_valid so later publishes never replay stale bytes.
    for (int tid : reloaded_tids) {
      rt.objects().clear_host_valid(tid);
    }
    if (async_stream && !owns_stream) {
      *async_stream = any_async ? stream : nullptr;
    } else if (any_async) {
      CK(cudaStreamSynchronize(stream));
    }
  } catch (...) {
    if (owns_stream) (void)cudaStreamDestroy(stream);
    throw;
  }
  if (owns_stream) CK(cudaStreamDestroy(stream));
  if (m->verbose && copied > 0 && !(async_stream && !owns_stream)) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "flyx-cuda: paged decode reload: %.1f MiB host-valid K/V and ShortConv copied in %.3f ms\n",
                 double(copied) / double(1 << 20), ms);
  }
}

}  // namespace flyx::cuda::paged
