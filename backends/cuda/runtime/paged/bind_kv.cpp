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

PagedKvPlanes paged_kv_planes(const flyx_bmodel* m, int visit, int64_t positions, size_t plane_row, bool fp8,
                              size_t scale_row, bool ring) {
  PagedKvPlanes out;
  if (!m || !m->paged || visit < 0 || positions <= 0) return out;
  const ObjectTable& table = m->paged->objects();
  const int k_id = find_plane(m, ObjectClass::kv_exact, visit, 0);
  if (k_id < 0) return out;  // not covered by the manifest: the old allocation path serves this visit
  const int v_id = find_plane(m, ObjectClass::kv_exact, visit, 1);
  if (v_id < 0) throw mismatch(table.get(k_id), "a V plane the manifest did not declare");
  const size_t need = size_t(positions) * plane_row;
  for (int id : {k_id, v_id}) {
    const ObjectRecord& rec = table.get(id);
    if (rec.va_bytes < need || (ring && rec.logical_bytes != need))
      throw mismatch(rec, std::to_string(need) + " B per plane" + (ring ? " (ring slots must match exactly)" : ""));
  }
  out.k = table.get(k_id).device_ptr();
  out.v = table.get(v_id).device_ptr();
  if (fp8) {
    const int ks_id = find_plane(m, ObjectClass::kv_exact, visit, 2);
    const int vs_id = find_plane(m, ObjectClass::kv_exact, visit, 3);
    const size_t sneed = size_t(positions) * scale_row;
    for (int id : {ks_id, vs_id}) {
      if (id < 0) throw mismatch(table.get(k_id), "FP8 scale planes the manifest did not declare");
      const ObjectRecord& rec = table.get(id);
      if (rec.va_bytes < sneed || (ring && rec.logical_bytes != sneed))
        throw mismatch(rec, std::to_string(sneed) + " B of scales" + (ring ? " (ring slots must match exactly)" : ""));
    }
    out.ks = reinterpret_cast<float*>(table.get(ks_id).device_ptr());
    out.vs = reinterpret_cast<float*>(table.get(vs_id).device_ptr());
  }
  out.bound = true;
  return out;
}

uint8_t* paged_recurrent_win(const flyx_bmodel* m, int visit, size_t win_bytes) {
  if (!m || !m->paged || visit < 0) return nullptr;
  const int id = find_plane(m, ObjectClass::recurrent_state, visit, 0);
  if (id < 0) return nullptr;
  const ObjectRecord& rec = m->paged->objects().get(id);
  if (rec.va_bytes < win_bytes || rec.logical_bytes != win_bytes)
    throw mismatch(rec, std::to_string(win_bytes) + " B of ShortConv window");
  return rec.device_ptr();
}

void bind_paged_kv(const flyx_bmodel* m) {
  if (!m || !m->paged) return;
  PagedRuntime& rt = *m->paged;
  // Nothing of this class pinned (load/prefill publishes): the executor's lists own the mapping then.
  bool any = false;
  for (const StepPiece& piece : rt.resident_pieces()) {
    const ObjectClass kind = rt.objects().get(piece.object).kind;
    if (kind == ObjectClass::kv_exact || kind == ObjectClass::recurrent_state) any = true;
  }
  if (!any) return;

  cudaStream_t stream = nullptr;
  CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  uint64_t copied = 0;
  const auto t0 = std::chrono::steady_clock::now();
  try {
    for (const StepPiece& piece : rt.resident_pieces()) {
      const ObjectRecord& rec = rt.objects().get(piece.object);
      if (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::recurrent_state) continue;
      const uint8_t* host = rec.host_ptr();
      if (!host) continue;
      // Only the ranges a prefill write-back committed: positions the decode rounds since wrote (and
      // ranges never written) keep whatever the pinned pages already hold.
      for (const auto& [begin, end] : rec.host_valid) {
        const size_t lo = begin, hi = end < piece.bytes ? end : piece.bytes;
        if (hi <= lo) continue;
        CK(cudaMemcpyAsync(rec.device_ptr() + lo, host + lo, hi - lo, cudaMemcpyHostToDevice, stream));
        copied += hi - lo;
      }
    }
    CK(cudaStreamSynchronize(stream));
  } catch (...) {
    CK(cudaStreamDestroy(stream));
    throw;
  }
  CK(cudaStreamDestroy(stream));
  if (m->verbose && copied > 0) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "flyx-cuda: paged decode reload: %.1f MiB host-valid K/V and ShortConv copied in %.3f ms\n",
                 double(copied) / double(1 << 20), ms);
  }
}

}  // namespace flyx::cuda::paged
