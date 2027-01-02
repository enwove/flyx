// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt pass's own rings of the sliding-window caches: filled from the session's, written back after it.
#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/window_ring.h"

#include <algorithm>

namespace flyx::cuda {

namespace {
const PassRingCache* pass_ring_cache(const flyx_bmodel* m, int kv) {
  for (const PassRingCache& c : m->need.pass_rings)
    if (c.kv == kv) return &c;
  return nullptr;
}

// The copies take the pass's position from the host: a capture would replay them at the position it saw.
void refuse_pass_ring_capture(cudaStream_t st) {
  cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(st, &capturing));
  if (capturing != cudaStreamCaptureStatusNone)
    throw std::logic_error("cuda: a pass ring's copies in a graph capture");
}

// Positions [first, first + count) from a ring of `from_slots` slots to one of `to_slots`, `row` bytes a slot: one
// copy a run of slots both hold in order (pass_ring_runs).
void copy_ring_positions(const void* from, int64_t from_slots, void* to, int64_t to_slots, size_t row, int64_t first,
                         int64_t count, cudaStream_t st) {
  for (const PassRingRun& r : pass_ring_runs(first, count, from_slots, to_slots))
    CK(cudaMemcpyAsync(static_cast<uint8_t*>(to) + size_t(r.first % to_slots) * row,
                       static_cast<const uint8_t*>(from) + size_t(r.first % from_slots) * row, size_t(r.count) * row,
                       cudaMemcpyDefault, st));
}

void clear_ring_positions(void* ring, int64_t slots, size_t row, int64_t first, int64_t count, cudaStream_t st) {
  for (const PassRingRun& r : pass_ring_runs(first, count, slots, 0))
    CK(cudaMemsetAsync(static_cast<uint8_t*>(ring) + size_t(r.first % slots) * row, 0, size_t(r.count) * row, st));
}

// The copies of a pass of `rows` rows from s->position through `ring` (window_pass_copies), and the bytes a slot of
// the cache's K (and V) and of its scales.
struct PassRingCopies {
  WindowPassCopies at;
  size_t row = 0, scale_row = 0;
};
PassRingCopies pass_ring_copies(const flyx_seq* s, int kv, const KvRef& ring, int rows) {
  const PassRingCache* c = pass_ring_cache(s->m, kv);
  if (!c || !ring.k || ring.ring <= 0) throw std::logic_error("cuda: no pass ring for cache " + std::to_string(kv));
  PassRingCopies p;
  p.at = window_pass_copies(s->position, rows, c->window, s->kv[size_t(kv)].ring, ring.ring);
  p.row = size_t(c->nkv) * size_t(c->hd) * (c->fp8 ? 1 : sizeof(kv16));
  p.scale_row = c->fp8 ? size_t(c->nkv) * sizeof(float) : 0;
  return p;
}
}  // namespace

KvRef window_pass_ring(const flyx_seq* s, const RowBufs& b, int kv, int rows) {
  const KvBuf& kb = s->kv[size_t(kv)];
  const PassRingCache* c = pass_ring_cache(s->m, kv);
  if (!c || !kb.swa_ring || kb.ring <= 0) return {};
  const int64_t room = window_ring_room(kb.ring, kb.sink, c->window);
  if (rows <= room) return {};
  if (!b.pass_rings || rows > b.pass_ring_rows || kb.sink != 0 || kb.vk || kb.pageable || kb.qsa_host() || kb.kq)
    throw std::logic_error("cuda: a pass of " + std::to_string(rows) + " rows, more than the " + std::to_string(room) +
                           " cache " + std::to_string(kv) + "'s ring holds past its window, without a pass ring for it");
  const PassRingLayout layout = pass_ring_layout(s->m->need.pass_rings, int(s->m->states.kv.size()), b.pass_ring_rows);
  const PassRingPlace& p = layout.place[size_t(kv)];
  uint8_t* base = b.pass_rings + p.at;
  KvRef r;
  r.k = base + p.planes.k;
  r.v = base + p.planes.v;
  if (c->fp8) {
    r.ks = reinterpret_cast<float*>(base + p.planes.ks);
    r.vs = reinterpret_cast<float*>(base + p.planes.vs);
  }
  r.ring = int(p.slots);
  return r;
}

void window_pass_ring_begin(const flyx_seq* s, int kv, const KvRef& ring, int rows, cudaStream_t st) {
  refuse_pass_ring_capture(st);
  const PassRingCopies p = pass_ring_copies(s, kv, ring, rows);
  const KvRef cache = s->kv[size_t(kv)].ref();
  const int64_t slots = s->kv[size_t(kv)].ring;
  const WindowPassCopies& at = p.at;
  clear_ring_positions(ring.k, ring.ring, p.row, at.clear_first, at.clear_count, st);
  clear_ring_positions(ring.v, ring.ring, p.row, at.clear_first, at.clear_count, st);
  copy_ring_positions(cache.k, slots, ring.k, ring.ring, p.row, at.in_first, at.in_count, st);
  copy_ring_positions(cache.v, slots, ring.v, ring.ring, p.row, at.in_first, at.in_count, st);
  if (p.scale_row) {
    clear_ring_positions(ring.ks, ring.ring, p.scale_row, at.clear_first, at.clear_count, st);
    clear_ring_positions(ring.vs, ring.ring, p.scale_row, at.clear_first, at.clear_count, st);
    copy_ring_positions(cache.ks, slots, ring.ks, ring.ring, p.scale_row, at.in_first, at.in_count, st);
    copy_ring_positions(cache.vs, slots, ring.vs, ring.ring, p.scale_row, at.in_first, at.in_count, st);
  }
}

void window_pass_ring_end(const flyx_seq* s, int kv, const KvRef& ring, int rows, cudaStream_t st) {
  refuse_pass_ring_capture(st);
  const PassRingCopies p = pass_ring_copies(s, kv, ring, rows);
  const KvRef cache = s->kv[size_t(kv)].ref();
  const int64_t slots = s->kv[size_t(kv)].ring;
  const WindowPassCopies& at = p.at;
  copy_ring_positions(ring.k, ring.ring, cache.k, slots, p.row, at.back_first, at.back_count, st);
  copy_ring_positions(ring.v, ring.ring, cache.v, slots, p.row, at.back_first, at.back_count, st);
  if (p.scale_row) {
    copy_ring_positions(ring.ks, ring.ring, cache.ks, slots, p.scale_row, at.back_first, at.back_count, st);
    copy_ring_positions(ring.vs, ring.ring, cache.vs, slots, p.scale_row, at.back_first, at.back_count, st);
  }
}

}  // namespace flyx::cuda
