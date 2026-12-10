// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/bind_kv.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include <chrono>
#include <cstdio>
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
                              size_t scale_row, bool ring) {
  PagedKvPlanes out;
  if (!m || !m->paged || visit < 0 || positions <= 0) return out;
  const ObjectTable& table = m->paged->objects();
  const int k_id = find_plane(m, ObjectClass::kv_exact, visit, 0);
  if (k_id < 0) return out;  // not covered by the manifest: the old allocation path serves this visit
  const int v_id = find_plane(m, ObjectClass::kv_exact, visit, 1);
  if (v_id < 0) throw mismatch(table.get(k_id), "a V plane the manifest did not declare");
  // Each object is [data plane: slots][scale plane: slots] (scales only when fp8): slots from its
  // logical bytes, the scale plane right after the data plane.
  const size_t row_all = plane_row + (fp8 ? scale_row : 0);
  for (int id : {k_id, v_id}) {
    const ObjectRecord& rec = table.get(id);
    if (rec.logical_bytes % row_all != 0)
      throw mismatch(rec, "a whole number of slots at " + std::to_string(row_all) + " B a slot");
    const size_t slots = rec.logical_bytes / row_all;
    const size_t need_end = slots * plane_row + size_t(positions) * (fp8 ? scale_row : 0);
    if (rec.va_bytes < need_end || (ring && slots != size_t(positions)))
      throw mismatch(rec, std::to_string(need_end) + " B per plane object" +
                              (ring ? " (ring slots must match exactly)" : ""));
  }
  out.k = table.current_device_base_ptr(k_id);
  out.v = table.current_device_base_ptr(v_id);
  out.k_id = k_id;
  out.v_id = v_id;
  if (fp8) {
    const size_t slots_k = table.get(k_id).logical_bytes / row_all;
    const size_t slots_v = table.get(v_id).logical_bytes / row_all;
    out.k_scale_off = slots_k * plane_row;
    out.v_scale_off = slots_v * plane_row;
    out.ks = reinterpret_cast<float*>(out.k + out.k_scale_off);
    out.vs = reinterpret_cast<float*>(out.v + out.v_scale_off);
  }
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
  const ObjectTable& table = m->paged->objects();
  for (KvBuf& kb : s->kv) {
    if (kb.paged_visit != visit || kb.paged_k_id < 0 || kb.paged_v_id < 0) continue;
    uint8_t* k_base = table.current_device_base_ptr(kb.paged_k_id);
    uint8_t* v_base = table.current_device_base_ptr(kb.paged_v_id);
    kb.k = k_base;
    kb.v = v_base;
    if (kb.paged_k_scale_off > 0) kb.ks = reinterpret_cast<float*>(k_base + kb.paged_k_scale_off);
    if (kb.paged_v_scale_off > 0) kb.vs = reinterpret_cast<float*>(v_base + kb.paged_v_scale_off);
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
    if (uint8_t* dp = rt.decode_pool_ptr(id)) return dp;
    return table.current_device_base_ptr(id);
  };
  for (KvBuf& kb : s->kv) {
    if (kb.paged_k_id < 0 || kb.paged_v_id < 0) continue;
    uint8_t* k_base = resolve(kb.paged_k_id);
    uint8_t* v_base = resolve(kb.paged_v_id);
    kb.k = k_base;
    kb.v = v_base;
    if (kb.paged_k_scale_off > 0) kb.ks = reinterpret_cast<float*>(k_base + kb.paged_k_scale_off);
    if (kb.paged_v_scale_off > 0) kb.vs = reinterpret_cast<float*>(v_base + kb.paged_v_scale_off);
  }
  for (ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || sc.paged_obj_id < 0) continue;
    sc.win = reinterpret_cast<float*>(resolve(sc.paged_obj_id));
  }
}

void sync_paged_kv_pointers(const flyx_bmodel* m, flyx_seq* s) {
  if (!m || !m->paged || !s) return;
  const ObjectTable& table = m->paged->objects();
  for (KvBuf& kb : s->kv) {
    if (kb.paged_k_id < 0 || kb.paged_v_id < 0) continue;
    uint8_t* k_base = table.current_device_base_ptr(kb.paged_k_id);
    uint8_t* v_base = table.current_device_base_ptr(kb.paged_v_id);
    kb.k = k_base;
    kb.v = v_base;
    if (kb.paged_k_scale_off > 0) kb.ks = reinterpret_cast<float*>(k_base + kb.paged_k_scale_off);
    if (kb.paged_v_scale_off > 0) kb.vs = reinterpret_cast<float*>(v_base + kb.paged_v_scale_off);
  }
  for (ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || sc.paged_obj_id < 0) continue;
    sc.win = reinterpret_cast<float*>(table.current_device_base_ptr(sc.paged_obj_id));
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

void PagedRuntime::release_direct_kv_holds() {
  if (direct_holds_.empty()) {
    direct_held_end_.clear();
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
  direct_seq_ = nullptr;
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

bool ensure_direct_kv_mapped(const flyx_bmodel* m, const flyx_seq* s, cudaStream_t stream) {
  if (!m || !m->paged || !s) return false;
  PagedRuntime& rt = *m->paged;
  const ObjectTable& table = rt.objects();
  // Holds outlive the sequence that acquired them (load calibration's scratch sequence frees its seq
  // while the holds persist until the next load_plan). A different sequence — or any fresh sequence
  // starting at position 0 (including one whose heap address reuses a freed sequence) — must not
  // read the previous sequence's ShortConv history: zero the recurrent windows on a change or pos 0.
  const bool zero_sconv = (rt.direct_seq() != s) || (s->position == 0);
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
      rt.ensure_direct_range(tid, off + plane.need, stream, /*zero=*/false);
      any = true;
    }
  }
  for (const ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || !sc.win) continue;
    size_t off = 0;
    const int tid = find_containing(table, sc.win, &off);
    if (tid < 0) continue;
    const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float);
    rt.ensure_direct_range(tid, off + win_bytes, stream, /*zero=*/true);
    if (zero_sconv && stream) CK(cudaMemsetAsync(sc.win, 0, win_bytes, stream));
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
  const auto t0 = std::chrono::steady_clock::now();
  try {
    for (const StepPiece& piece : rt.resident_pieces()) {
      const ObjectRecord& rec = rt.objects().get(piece.object);
      if (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::recurrent_state) continue;
      const uint8_t* host = rec.host_ptr();
      if (!host) continue;
      // Only the ranges a prefill write-back committed: positions the decode rounds since wrote (and
      // ranges never written) keep whatever the pinned pages already hold. The whole committed range
      // copies (clamped to the VA reservation, which the pin's granule rounding covers): a decode
      // plan's logical bytes can be smaller than the prefill layout's extent (its slots come from
      // the decode context), and truncating to them would cut the scale planes' tail.
      const size_t cap = rec.is_pool_resident() ? rec.resident_pool_bytes : rec.va_bytes;
      for (const auto& [begin, end] : rec.host_valid) {
        const size_t lo = begin, hi = end < cap ? end : cap;
        if (hi <= lo) continue;
        uint8_t* dst = rt.objects().current_device_ptr(piece.object, lo, hi - lo);
        CK(cudaMemcpyAsync(dst, host + lo, hi - lo, cudaMemcpyHostToDevice, stream));
        copied += hi - lo;
      }
    }
    if (async_stream && !owns_stream) {
      *async_stream = copied > 0 ? stream : nullptr;
    } else {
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
