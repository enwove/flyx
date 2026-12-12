// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

inline size_t align256(size_t n) noexcept { return (n + 255u) & ~size_t(255u); }

}  // namespace

void SparseKvFetcherDeleter::operator()(SparseKvFetcher* p) const noexcept { delete p; }

SparseKvFetcher::~SparseKvFetcher() { release(); }

void SparseKvFetcher::release() noexcept {
  for (TailRing& tr : rings_) {
    if (tr.buf) {
      (void)cudaFree(tr.buf);
      tr.buf = tr.k = tr.v = nullptr;
      tr.ks = tr.vs = nullptr;
      tr.bytes = 0;
    }
  }
  rings_.clear();
  if (miss_map_dev_) {
    (void)cudaFree(miss_map_dev_);
    miss_map_dev_ = nullptr;
    miss_map_cap_ = 0;
  }
  if (drain_dev_) {
    (void)cudaFree(drain_dev_);
    drain_dev_ = nullptr;
    drain_dev_cap_ = 0;
  }
  if (pinned_host_) {
    (void)cudaFreeHost(pinned_host_);
    pinned_host_ = nullptr;
    pinned_dev_ = nullptr;
    pinned_bytes_ = 0;
  }
  dev_bytes_ = 0;
  max_misses_ = 0;
  bound_layers_.clear();
}

interfaces::SparseKvTier SparseKvFetcher::classify(const PagedRuntime& rt, const KvBuf& kb) {
  if (kb.paged_k_id < 0 || kb.paged_v_id < 0) return interfaces::SparseKvTier::vram;
  const bool k_hr = rt.is_host_read_object(kb.paged_k_id);
  const bool v_hr = rt.is_host_read_object(kb.paged_v_id);
  if (!k_hr && !v_hr) return interfaces::SparseKvTier::vram;
  const ObjectTable& tbl = rt.objects();
  const auto& krec = tbl.get(kb.paged_k_id);
  const auto& vrec = tbl.get(kb.paged_v_id);
  if (krec.host_tier == HostTier::pageable || vrec.host_tier == HostTier::pageable) {
    return interfaces::SparseKvTier::pageable_staged;
  }
  return interfaces::SparseKvTier::pinned_zero_copy;
}

size_t SparseKvFetcher::estimate_vram_bytes(int n_global_layers, int nkv_most, int hd_most, int elem_most, bool fp8,
                                            int max_rows, int sel_stride) {
  if (n_global_layers <= 0 || nkv_most <= 0 || hd_most <= 0 || elem_most <= 0) return 0;
  const size_t row = size_t(nkv_most) * size_t(hd_most) * size_t(elem_most);
  const size_t kv_plane = align256(size_t(kDefaultRingSlots) * row);
  const size_t sc_plane = fp8 ? align256(size_t(kDefaultRingSlots) * size_t(nkv_most) * sizeof(float)) : 0;
  const size_t per_layer = 2 * kv_plane + 2 * sc_plane;
  const size_t max_misses = size_t(std::max(max_rows, 1)) * size_t(nkv_most) * size_t(std::max(sel_stride, 1));
  const size_t miss_b = align256((max_misses + 1) * sizeof(int32_t));
  const size_t drain_b = align256(size_t(n_global_layers) * sizeof(PageDrainLayer));
  return size_t(n_global_layers) * per_layer + miss_b + drain_b;
}

size_t SparseKvFetcher::estimate_pinned_bytes(int n_global_layers, int nkv_most, int hd_most, int elem_most, bool fp8,
                                              int max_rows, int wide_rows, int sel_stride) {
  if (n_global_layers <= 0 || nkv_most <= 0 || hd_most <= 0 || elem_most <= 0) return 0;
  const size_t row = size_t(nkv_most) * size_t(hd_most) * size_t(elem_most);
  const size_t max_misses = size_t(std::max(max_rows, 1)) * size_t(nkv_most) * size_t(std::max(sel_stride, 1));
  size_t off = 0;
  off += align256(max_misses * sizeof(PageGatherReq));
  off += 256;
  off += align256(max_misses * 4 * size_t(hd_most) * size_t(elem_most));
  off += align256(max_misses * 4 * sizeof(float));
  const size_t drain_kv = align256(size_t(kRing) * size_t(std::max(wide_rows, 1)) * row);
  const size_t drain_sc =
      fp8 ? align256(size_t(kRing) * size_t(std::max(wide_rows, 1)) * size_t(nkv_most) * sizeof(float)) : 0;
  off += size_t(n_global_layers) * (2 * drain_kv + 2 * drain_sc);
  return off;
}

SparseKvFetcher::TailRing& SparseKvFetcher::ensure_tail_ring(int kv_idx, size_t row, int nkv, bool fp8) {
  if (size_t(kv_idx) >= rings_.size()) rings_.resize(size_t(kv_idx) + 1);
  TailRing& tr = rings_[size_t(kv_idx)];
  if (tr.buf && tr.row == row && tr.nkv == nkv && tr.fp8 == fp8 && tr.ring_slots == kDefaultRingSlots) {
    return tr;
  }
  if (tr.buf) {
    dev_bytes_ = dev_bytes_ >= tr.bytes ? (dev_bytes_ - tr.bytes) : 0;
    (void)cudaFree(tr.buf);
    tr = {};
  }
  const size_t kv_sz = align256(size_t(kDefaultRingSlots) * row);
  const size_t sc_sz = fp8 ? align256(size_t(kDefaultRingSlots) * size_t(nkv) * sizeof(float)) : 0;
  const size_t total = 2 * kv_sz + 2 * sc_sz;
  CK(cudaMalloc(&tr.buf, total));
  CK(cudaMemset(tr.buf, 0, total));
  auto* base = static_cast<uint8_t*>(tr.buf);
  tr.k = base;
  tr.v = base + kv_sz;
  if (fp8) {
    tr.ks = reinterpret_cast<float*>(base + 2 * kv_sz);
    tr.vs = reinterpret_cast<float*>(base + 2 * kv_sz + sc_sz);
  } else {
    tr.ks = tr.vs = nullptr;
  }
  tr.bytes = total;
  tr.row = row;
  tr.nkv = nkv;
  tr.ring_slots = kDefaultRingSlots;
  tr.fp8 = fp8;
  dev_bytes_ += total;
  return tr;
}

void SparseKvFetcher::ensure_gather_buffers(size_t max_misses, int hd_most, int elem_most, size_t n_layers,
                                            const std::vector<size_t>& drain_kv_sizes,
                                            const std::vector<size_t>& drain_sc_sizes) {
  if (max_misses + 1 > miss_map_cap_) {
    if (miss_map_dev_) {
      dev_bytes_ = dev_bytes_ >= miss_map_cap_ * sizeof(int32_t) ? (dev_bytes_ - miss_map_cap_ * sizeof(int32_t)) : 0;
      (void)cudaFree(miss_map_dev_);
      miss_map_dev_ = nullptr;
      miss_map_cap_ = 0;
    }
    const size_t cap = max_misses + 1;
    CK(cudaMalloc(&miss_map_dev_, cap * sizeof(int32_t)));
    CK(cudaMemset(miss_map_dev_, 0, cap * sizeof(int32_t)));
    miss_map_cap_ = cap;
    dev_bytes_ += cap * sizeof(int32_t);
  }
  if (n_layers > drain_dev_cap_) {
    if (drain_dev_) {
      dev_bytes_ =
          dev_bytes_ >= drain_dev_cap_ * sizeof(PageDrainLayer) ? (dev_bytes_ - drain_dev_cap_ * sizeof(PageDrainLayer)) : 0;
      (void)cudaFree(drain_dev_);
      drain_dev_ = nullptr;
      drain_dev_cap_ = 0;
    }
    CK(cudaMalloc(&drain_dev_, n_layers * sizeof(PageDrainLayer)));
    drain_dev_cap_ = n_layers;
    dev_bytes_ += n_layers * sizeof(PageDrainLayer);
  }

  size_t off = 0;
  const size_t req_off = off;
  off += align256(max_misses * sizeof(PageGatherReq));
  const size_t cnt_off = off;
  off += 256;
  const size_t bkv_off = off;
  off += align256(max_misses * 4 * size_t(hd_most) * size_t(elem_most));
  const size_t bsc_off = off;
  off += align256(max_misses * 4 * sizeof(float));

  std::vector<size_t> dk_offs(n_layers, 0), dv_offs(n_layers, 0), dks_offs(n_layers, 0), dvs_offs(n_layers, 0);
  for (size_t li = 0; li < n_layers; ++li) {
    dk_offs[li] = off;
    off += align256(drain_kv_sizes[li]);
    dv_offs[li] = off;
    off += align256(drain_kv_sizes[li]);
    if (drain_sc_sizes[li] > 0) {
      dks_offs[li] = off;
      off += align256(drain_sc_sizes[li]);
      dvs_offs[li] = off;
      off += align256(drain_sc_sizes[li]);
    }
  }

  if (off > pinned_bytes_) {
    if (pinned_host_) {
      (void)cudaFreeHost(pinned_host_);
      pinned_host_ = nullptr;
      pinned_dev_ = nullptr;
      pinned_bytes_ = 0;
    }
    CK(cudaHostAlloc(&pinned_host_, off, cudaHostAllocMapped));
    std::memset(pinned_host_, 0, off);
    CK(cudaHostGetDevicePointer(&pinned_dev_, pinned_host_, 0));
    pinned_bytes_ = off;
  }

  req_off_ = req_off;
  cnt_off_ = cnt_off;
  bkv_off_ = bkv_off;
  bsc_off_ = bsc_off;
  max_misses_ = max_misses;
  drain_k_offs_ = std::move(dk_offs);
  drain_v_offs_ = std::move(dv_offs);
  drain_ks_offs_ = std::move(dks_offs);
  drain_vs_offs_ = std::move(dvs_offs);
}

bool SparseKvFetcher::unbind_layer(flyx_seq* s, int kv_idx) {
  if (!s || kv_idx < 0 || size_t(kv_idx) >= s->kv.size()) return false;
  auto it = std::find(bound_layers_.begin(), bound_layers_.end(), kv_idx);
  if (it == bound_layers_.end()) return false;
  KvBuf& kb = s->kv[size_t(kv_idx)];
  kb.pageable = false;
  kb.page_ctx = nullptr;
  kb.page_ring = 0;
  kb.page_ring_base = 0;
  kb.page_safe = 0;
  kb.device_positions = s->cap;
  kb.k_page = nullptr;
  kb.v_page = nullptr;
  kb.ks_page = nullptr;
  kb.vs_page = nullptr;
  bound_layers_.erase(it);
  s->page_layers.erase(std::remove(s->page_layers.begin(), s->page_layers.end(), kv_idx), s->page_layers.end());
  if (bound_layers_.empty()) {
    s->page_ctxs.clear();
    s->page_drain_host.clear();
    if (s->page_drain_dev == drain_dev_) s->page_drain_dev = nullptr;
  }
  return true;
}

bool SparseKvFetcher::unbind_all(flyx_seq* s) {
  if (!s || bound_layers_.empty()) return false;
  for (int kv_idx : bound_layers_) {
    if (kv_idx < 0 || size_t(kv_idx) >= s->kv.size()) continue;
    KvBuf& kb = s->kv[size_t(kv_idx)];
    kb.pageable = false;
    kb.page_ctx = nullptr;
    kb.page_ring = 0;
    kb.page_ring_base = 0;
    kb.page_safe = 0;
    kb.device_positions = s->cap;
    kb.k_page = nullptr;
    kb.v_page = nullptr;
    kb.ks_page = nullptr;
    kb.vs_page = nullptr;
  }
  bound_layers_.clear();
  s->page_layers.clear();
  s->page_ctxs.clear();
  s->page_drain_host.clear();
  if (s->page_drain_dev == drain_dev_) s->page_drain_dev = nullptr;
  return true;
}

bool SparseKvFetcher::sync_bindings(const flyx_bmodel* m, flyx_seq* s, int want_rows) {
  if (!m || !m->paged || !s) return false;
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();

  std::vector<int> want_layers;
  int nkv_most = 0, hd_most = 0, elem_most = 0;
  for (size_t i = 0; i < s->kv.size(); ++i) {
    const KvBuf& kb = s->kv[i];
    if (kb.paged_k_id < 0 || kb.paged_v_id < 0 || kb.paged_draft_id < 0 || kb.kq == nullptr) continue;
    if (classify(rt, kb) != interfaces::SparseKvTier::pageable_staged) continue;
    want_layers.push_back(int(i));
    nkv_most = std::max(nkv_most, kb.nkv);
    const int hd = kb.paged_kv_hd > 0 ? kb.paged_kv_hd : int(m->states.kv[i].hd);
    hd_most = std::max(hd_most, hd);
    const int elem = (kb.paged_k_scale_off > 0) ? 1 : int(sizeof(kv16));
    elem_most = std::max(elem_most, elem);
  }

  if (want_layers.empty()) {
    return unbind_all(s);
  }

  // Ensure Strata scratch (specifically s->strata.sel_stride) is initialized before sizing PageGatherCtx.
  bool changed = ensure_paged_strata_scratch(m, s, want_rows);

  // Check if the set of layers and their host backing pointers are unchanged.
  bool same_binding = (want_layers == bound_layers_) && (s->page_layers == want_layers) &&
                      (s->page_drain_dev == drain_dev_) && (s->page_ctxs.size() == want_layers.size());
  if (same_binding) {
    for (size_t li = 0; li < want_layers.size(); ++li) {
      const KvBuf& kb = s->kv[size_t(want_layers[li])];
      const uint8_t* kh = tbl.get(kb.paged_k_id).host_ptr();
      const uint8_t* vh = tbl.get(kb.paged_v_id).host_ptr();
      if (!kb.pageable || kb.k_page != kh || kb.v_page != vh || !kb.page_ctx) {
        same_binding = false;
        break;
      }
    }
  }

  const int rows = std::clamp(std::max({want_rows, m->round_rows, 1}), 1, FLYX_MAX_ROWS);
  const size_t sel_stride = size_t(std::max(s->strata.sel_stride, 1));
  const size_t need_misses = size_t(rows) * size_t(std::max(nkv_most, 1)) * sel_stride;
  if (same_binding && need_misses <= max_misses_) {
    // Tail rings already hold live decode writes (including any pipelined in-flight rounds on s->st).
    // Never reload from pageable RAM on steady decode rounds: reload_page_ring(s->position) copies
    // [pos - 512, pos) and would overwrite ring slot (pos % 512) written by an in-flight round with
    // stale position (pos - 512). Rollback/rewind/snapshot_load reload the ring explicitly after idle.
    return changed;
  }

  // Unbind any previously bound layers that are no longer pageable_staged.
  for (int old_idx : bound_layers_) {
    if (std::find(want_layers.begin(), want_layers.end(), old_idx) == want_layers.end()) {
      KvBuf& kb = s->kv[size_t(old_idx)];
      kb.pageable = false;
      kb.page_ctx = nullptr;
      kb.page_ring = 0;
      kb.page_ring_base = 0;
      kb.page_safe = 0;
      kb.device_positions = s->cap;
      kb.k_page = kb.v_page = nullptr;
      kb.ks_page = kb.vs_page = nullptr;
      changed = true;
    }
  }

  // Wait for any in-flight stream work before replacing page_ctxs / drain table.
  CK(cudaStreamSynchronize(s->st));

  const size_t n_layers = want_layers.size();
  const int wide_rows = std::max(m->wide_rows, 1);
  std::vector<size_t> drain_kv_sizes(n_layers, 0), drain_sc_sizes(n_layers, 0);
  for (size_t li = 0; li < n_layers; ++li) {
    const KvBuf& kb = s->kv[size_t(want_layers[li])];
    drain_kv_sizes[li] = size_t(kRing) * size_t(wide_rows) * kb.row;
    if (kb.paged_k_scale_off > 0) {
      drain_sc_sizes[li] = size_t(kRing) * size_t(wide_rows) * size_t(kb.nkv) * sizeof(float);
    }
  }

  ensure_gather_buffers(std::max(need_misses, max_misses_), hd_most, elem_most, n_layers, drain_kv_sizes,
                        drain_sc_sizes);

  auto* hbase = static_cast<uint8_t*>(pinned_host_);
  auto* dbase = static_cast<uint8_t*>(pinned_dev_);
  auto* req_h = reinterpret_cast<PageGatherReq*>(hbase + req_off_);
  auto* req_d = reinterpret_cast<PageGatherReq*>(dbase + req_off_);
  auto* cnt_h = reinterpret_cast<int32_t*>(hbase + cnt_off_);
  uint8_t* bkv_h = hbase + bkv_off_;
  uint8_t* bkv_d = dbase + bkv_off_;
  auto* bsc_h = reinterpret_cast<float*>(hbase + bsc_off_);
  auto* bsc_d = reinterpret_cast<float*>(dbase + bsc_off_);

  s->page_layers = want_layers;
  s->page_ctxs.clear();
  s->page_drain_host.resize(n_layers);
  s->page_drain_dev = drain_dev_;

  for (size_t li = 0; li < n_layers; ++li) {
    const int idx = want_layers[li];
    KvBuf& kb = s->kv[size_t(idx)];
    const bool fp8 = (kb.paged_k_scale_off > 0);
    const int hd = kb.paged_kv_hd > 0 ? kb.paged_kv_hd : int(m->states.kv[size_t(idx)].hd);
    uint8_t* kh = tbl.get(kb.paged_k_id).host_ptr();
    uint8_t* vh = tbl.get(kb.paged_v_id).host_ptr();
    if (!kh || !vh) {
      throw std::runtime_error("SparseKvFetcher::sync_bindings: missing pageable host backing for K/V layer " +
                               std::to_string(idx));
    }
    TailRing& tr = ensure_tail_ring(idx, kb.row, kb.nkv, fp8);

    kb.pageable = true;
    kb.device_positions = 0;
    kb.page_ring_base = 0;
    kb.page_ring = tr.ring_slots;
    kb.page_safe = kDefaultRingSafe;
    kb.k = tr.k;
    kb.v = tr.v;
    kb.ks = tr.ks;
    kb.vs = tr.vs;
    kb.k_page = kh;
    kb.v_page = vh;
    kb.ks_page = fp8 ? reinterpret_cast<float*>(kh + kb.paged_k_scale_off) : nullptr;
    kb.vs_page = fp8 ? reinterpret_cast<float*>(vh + kb.paged_v_scale_off) : nullptr;
    kb.paged_kv_host_read = false;  // writes go to VRAM tail ring; drained via kv_drain_pageable -> drain_page_host

    PageGatherCtx ctx{};
    ctx.k_page = kb.k_page;
    ctx.v_page = kb.v_page;
    ctx.ks_page = kb.ks_page;
    ctx.vs_page = kb.vs_page;
    ctx.req_host = req_h;
    ctx.req_dev = req_d;
    ctx.miss_count_host = cnt_h;
    ctx.miss_count_dev = miss_map_dev_ + max_misses_;
    ctx.miss_map = miss_map_dev_;
    ctx.bounce_kv_host = bkv_h;
    ctx.bounce_kv_dev = bkv_d;
    ctx.bounce_scale_host = bsc_h;
    ctx.bounce_scale_dev = bsc_d;
    ctx.nkv = kb.nkv;
    ctx.hd = hd;
    ctx.elem = fp8 ? 1 : int(sizeof(kv16));
    ctx.max_misses = int(max_misses_);
    ctx.cap = s->cap;
    ctx.device_positions = 0;
    s->page_ctxs.push_back(ctx);
    kb.page_ctx = &s->page_ctxs.back();

    PageDrainLayer dl{};
    dl.k = static_cast<const uint8_t*>(kb.k);
    dl.v = static_cast<const uint8_t*>(kb.v);
    dl.ks = kb.ks;
    dl.vs = kb.vs;
    dl.drain_k = dbase + drain_k_offs_[li];
    dl.drain_v = dbase + drain_v_offs_[li];
    dl.drain_k_host = hbase + drain_k_offs_[li];
    dl.drain_v_host = hbase + drain_v_offs_[li];
    if (fp8) {
      dl.drain_ks = reinterpret_cast<float*>(dbase + drain_ks_offs_[li]);
      dl.drain_vs = reinterpret_cast<float*>(dbase + drain_vs_offs_[li]);
      dl.drain_ks_host = reinterpret_cast<float*>(hbase + drain_ks_offs_[li]);
      dl.drain_vs_host = reinterpret_cast<float*>(hbase + drain_vs_offs_[li]);
    }
    dl.row_bytes = kb.row;
    dl.nkv = kb.nkv;
    dl.device_positions = 0;
    dl.ring_base = kb.page_ring_base;
    dl.ring = kb.page_ring;
    s->page_drain_host[li] = dl;
  }

  CK(cudaMemcpyAsync(s->page_drain_dev, s->page_drain_host.data(), n_layers * sizeof(PageDrainLayer),
                     cudaMemcpyHostToDevice, s->st));
  if (!same_binding && s->position > 0) {
    s->reload_page_ring(s->position);
  }
  CK(cudaStreamSynchronize(s->st));

  bound_layers_ = std::move(want_layers);
  if (m->verbose) {
    std::fprintf(stderr,
                 "flyx-cuda: SparseKvFetcher bound %zu pageable_staged KV layers "
                 "(vram_rings=%.2f MiB, mapped_pinned=%.2f MiB, pos=%d)\n",
                 bound_layers_.size(), double(dev_bytes_) / double(1 << 20),
                 double(pinned_bytes_) / double(1 << 20), s->position);
  }
  return true;
}

void SparseKvFetcher::materialize_from_pageable(const flyx_bmodel* m, flyx_seq* s, const KvBuf& kb, int start_pos,
                                                int end_pos) {
  if (!m || !m->paged || !s || !kb.kq || !kb.k_page || !kb.v_page || end_pos <= start_pos) return;
  const bool fp8 = (kb.ks_page != nullptr && kb.vs_page != nullptr);
  const size_t row = kb.row;
  const size_t sc_row = fp8 ? size_t(kb.nkv) * sizeof(float) : 0;
  // 16-aligned chunk (matches Strata 16-position tiles); ~8.2 MiB temporary VRAM for Inkling-2 FP8.
  constexpr int kChunkPos = 4096;
  const int chunk_cap = std::min(kChunkPos, ((end_pos - start_pos + 15) / 16) * 16);
  const size_t kv_sz = align256(size_t(chunk_cap) * row);
  const size_t sc_sz = fp8 ? align256(size_t(chunk_cap) * sc_row) : 0;
  const size_t total = 2 * kv_sz + 2 * sc_sz;

  void* scratch = nullptr;
  CK(cudaMalloc(&scratch, total));
  try {
    auto* base = static_cast<uint8_t*>(scratch);
    uint8_t* dk = base;
    uint8_t* dv = base + kv_sz;
    float* dks = fp8 ? reinterpret_cast<float*>(base + 2 * kv_sz) : nullptr;
    float* dvs = fp8 ? reinterpret_cast<float*>(base + 2 * kv_sz + sc_sz) : nullptr;

    auto& xfer = m->paged->transfer_engine();
    KvRef mat_ref = kb.ref();
    mat_ref.k = dk;
    mat_ref.v = dv;
    mat_ref.ks = dks;
    mat_ref.vs = dvs;
    mat_ref.ks_far = nullptr;
    mat_ref.vs_far = nullptr;
    mat_ref.scale_split = INT32_MAX;
    mat_ref.ring = 0;
    mat_ref.sink = 0;
    mat_ref.ring_pad = 0;
    mat_ref.ring_safe = 0;
    mat_ref.page_ctx = nullptr;
    mat_ref.host_from = INT32_MAX;
    mat_ref.host_writes = kb.paged_draft_host_read;

    for (int p0 = start_pos; p0 < end_pos; p0 += chunk_cap) {
      const int p1 = std::min(end_pos, p0 + chunk_cap);
      const size_t n = size_t(p1 - p0);
      xfer.copy_pageable_h2d(dk, kb.k_page + size_t(p0) * row, n * row, s->st, /*parallel=*/true);
      xfer.copy_pageable_h2d(dv, kb.v_page + size_t(p0) * row, n * row, s->st, /*parallel=*/true);
      if (fp8) {
        xfer.copy_pageable_h2d(reinterpret_cast<uint8_t*>(dks),
                               reinterpret_cast<const uint8_t*>(kb.ks_page + size_t(p0) * size_t(kb.nkv)),
                               n * sc_row, s->st, /*parallel=*/false);
        xfer.copy_pageable_h2d(reinterpret_cast<uint8_t*>(dvs),
                               reinterpret_cast<const uint8_t*>(kb.vs_page + size_t(p0) * size_t(kb.nkv)),
                               n * sc_row, s->st, /*parallel=*/false);
      }
      materialize_strata_from_kv(mat_ref, kb.nkv, kb.paged_kv_hd, p0, p1, s->st, /*src_base=*/p0);
    }
    CK(cudaStreamSynchronize(s->st));
  } catch (...) {
    (void)cudaStreamSynchronize(s->st);
    (void)cudaFree(scratch);
    throw;
  }
  (void)cudaFree(scratch);
}

}  // namespace flyx::cuda::paged
