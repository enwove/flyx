// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

inline size_t align256(size_t n) noexcept { return sparse_align(n); }

// move_home_rows' calls by the home's tier (home_moves_for_test): relaxed counters, a call each, never per row.
std::atomic<uint64_t> g_home_moves[3]{};

}  // namespace

SparseKvHome strata_page_home(const KvBuf& b) {
  SparseKvHome h;
  h.k = b.k_page;
  h.v = b.v_page;
  h.ks = b.ks_page;
  h.vs = b.vs_page;
  h.row = b.row;
  h.nkv = b.nkv;
  h.origin = b.device_positions;  // k_page's first row is the device part's end
  h.tier = SparseKvFetcher::tier_of(b);
  h.indexer = strata_home_traits(b.cap, b.device_positions, b.row, b.nkv, b.ks_page != nullptr,
                                 b.pageable ? b.page_ring - b.page_ring_base : 0);
  return h;
}

SparseKvHome qsa_exact_home(const QsaCache& c, int cap) {
  SparseKvHome h;
  h.k = static_cast<uint8_t*>(c.host_k);
  h.v = static_cast<uint8_t*>(c.host_v);
  h.ks = c.host_ks;
  h.vs = c.host_vs;
  h.row = size_t(c.row);  // the device row: the exact store's rows (a packed store moves through qsa_encode)
  h.nkv = c.nkv;
  h.origin = 0;  // every position, the sink's included
  h.tier = home_tier(/*pageable=*/false, /*host_in_place=*/true);
  h.indexer = qsa_home_traits(cap, c.host_k_row, c.host_v_row, c.nkv, c.host_ks != nullptr);
  return h;
}

void reconcile_home_bytes(const SparseKvHome& home, const HomeAllocated& allocated, bool verbose,
                          const char* where) noexcept {
  if (!verbose || home_bytes_match(home.indexer, allocated)) return;
  auto side = [](size_t v) { return v == kUnknownBytes ? -1.0 : double(v); };
  std::fprintf(stderr,
               "flyx-cuda: sparse home accounting (%s, indexer %d): reports host %zu / device %zu bytes, allocated "
               "host %.0f / device %.0f (-1: not measured)\n",
               where ? where : "?", int(home.indexer.kind), home.indexer.host_bytes, home.indexer.device_bytes,
               side(allocated.host), side(allocated.device));
}

TransferLanes* paged_lanes(const flyx_bmodel* m) noexcept { return m && m->paged ? &m->paged->lanes() : nullptr; }

void move_home_rows(const SparseKvHome& home, const KvRef& cells, int lo, int hi, bool to_host, cudaStream_t st,
                    TransferLanes* lanes) {
  lo = home_move_lo(home, lo);
  if (lo >= hi || !home.k || !home.v) return;
  g_home_moves[size_t(home.tier) % 3].fetch_add(1, std::memory_order_relaxed);
  const cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
  const bool scales = home.ks && home.vs && cells.ks && cells.vs;
  const size_t scale_row = size_t(home.nkv) * sizeof(float);
  auto moves = [&](cudaStream_t on) {
    auto move = [&](void* dev, void* host, size_t bytes) {
      CK(cudaMemcpyAsync(to_host ? host : dev, to_host ? dev : host, bytes, kind, on));
    };
    for_each_cell_run(cells, lo, hi, [&](int p, int cell, int n) {
      const size_t dev_at = size_t(cell) * home.row, bytes = size_t(n) * home.row;
      move(static_cast<uint8_t*>(cells.k) + dev_at, home.k + home.at(p), bytes);
      move(static_cast<uint8_t*>(cells.v) + dev_at, home.v + home.at(p), bytes);
      if (scales) {
        move(cells.ks + size_t(cell) * size_t(home.nkv), home.ks + home.scale_at(p), size_t(n) * scale_row);
        move(cells.vs + size_t(cell) * size_t(home.nkv), home.vs + home.scale_at(p), size_t(n) * scale_row);
      }
    });
  };
  if (lanes) (void)lanes->issue(to_host ? FenceStream::kD2H : FenceStream::kH2DCritical, moves, st);
  else moves(st);
}

uint64_t home_moves_for_test(interfaces::SparseKvTier tier) {
  return g_home_moves[size_t(tier) % 3].load(std::memory_order_relaxed);
}

void SparseKvFetcherDeleter::operator()(SparseKvFetcher* p) const noexcept { delete p; }

void SparseKvFetcher::PoolBufDeleter::operator()(PoolVmmBuf* p) const noexcept { delete p; }

SparseKvFetcher::~SparseKvFetcher() { release(); }

void SparseKvFetcher::set_session_ext_bytes(std::atomic<size_t>* counter, size_t& slot, size_t next) noexcept {
  if (counter) {
    if (next >= slot) counter->fetch_add(next - slot, std::memory_order_relaxed);
    else counter->fetch_sub(slot - next, std::memory_order_relaxed);
  }
  slot = next;
}

void SparseKvFetcher::release() noexcept {
  if (fetcher_vmm_) fetcher_vmm_->release();
  set_session_ext_bytes(session_ext_bytes_, fetcher_ext_bytes_, 0);
  if (fetcher_raw_) {
    (void)cudaFree(fetcher_raw_);
    fetcher_raw_ = nullptr;
  }
  fetcher_bytes_ = 0;
  rings_total_bytes_ = 0;
  rings_.clear();
  miss_map_dev_ = nullptr;
  miss_map_cap_ = 0;
  drain_dev_ = nullptr;
  drain_dev_cap_ = 0;
  if (mat_vmm_) mat_vmm_->release();
  set_session_ext_bytes(session_ext_bytes_, mat_ext_bytes_, 0);
  if (mat_raw_) {
    (void)cudaFree(mat_raw_);
    mat_raw_ = nullptr;
  }
  mat_buf_ = nullptr;
  mat_bytes_ = 0;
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
  const bool pageable = krec.host_tier == HostTier::pageable || vrec.host_tier == HostTier::pageable;
  return home_tier(pageable, /*host_in_place=*/true);
}

interfaces::SparseKvTier SparseKvFetcher::tier_of(const KvBuf& kb) {
  return home_tier(kb.pageable,
                   kb.qsa_host() || kb.vk != nullptr || kb.ks_host != nullptr || kb.paged_kv_host_read);
}

size_t SparseKvFetcher::gather_misses(int rows, int nkv_most, int sel_stride) {
  return size_t(std::max(rows, 1)) * size_t(std::max(nkv_most, 1)) * size_t(std::max(sel_stride, 1));
}

size_t SparseKvFetcher::estimate_vram_bytes_row(int n_global_layers, int nkv_most, size_t row_most, bool scaled,
                                                int max_rows, int sel_stride) {
  if (n_global_layers <= 0 || nkv_most <= 0 || row_most == 0) return 0;
  const size_t per_layer = tail_ring_bytes(kDefaultRingSlots, row_most, nkv_most, scaled).total();
  const size_t max_misses = gather_misses(max_rows, nkv_most, sel_stride);
  const size_t miss_b = align256((max_misses + 1) * sizeof(int32_t));
  const size_t drain_b = align256(size_t(n_global_layers) * sizeof(PageDrainLayer));
  return size_t(n_global_layers) * per_layer + miss_b + drain_b;
}

size_t SparseKvFetcher::estimate_materialize_bytes_row(int cap, int nkv_most, size_t row_most, bool scaled) {
  if (cap <= 0 || nkv_most <= 0 || row_most == 0) return 0;
  return materialize_staging_bytes(materialize_chunk_positions(cap), row_most, nkv_most, scaled).total();
}

size_t SparseKvFetcher::estimate_pinned_bytes_row(int n_global_layers, int nkv_most, size_t row_most,
                                                  size_t head_bytes_most, bool scaled, int max_rows, int wide_rows,
                                                  int sel_stride) {
  if (n_global_layers <= 0 || nkv_most <= 0 || row_most == 0 || head_bytes_most == 0) return 0;
  const PageGatherLayout head = page_gather_layout_head(gather_misses(max_rows, nkv_most, sel_stride), head_bytes_most);
  const PageDrainBytes drain = page_drain_bytes(kRing, std::max(wide_rows, 1), row_most, nkv_most, scaled);
  return head.drains_at + size_t(n_global_layers) * drain.total();
}

size_t SparseKvFetcher::estimate_vram_bytes(int n_global_layers, int nkv_most, int hd_most, int elem_most, bool fp8,
                                            int max_rows, int sel_stride) {
  if (n_global_layers <= 0 || nkv_most <= 0 || hd_most <= 0 || elem_most <= 0) return 0;
  const size_t row = size_t(nkv_most) * size_t(hd_most) * size_t(elem_most);
  return estimate_vram_bytes_row(n_global_layers, nkv_most, row, fp8, max_rows, sel_stride);
}

size_t SparseKvFetcher::estimate_materialize_bytes(int cap, int nkv_most, int hd_most, int elem_most, bool fp8) {
  if (cap <= 0 || nkv_most <= 0 || hd_most <= 0 || elem_most <= 0) return 0;
  const size_t row = size_t(nkv_most) * size_t(hd_most) * size_t(elem_most);
  return estimate_materialize_bytes_row(cap, nkv_most, row, fp8);
}

size_t SparseKvFetcher::estimate_pinned_bytes(int n_global_layers, int nkv_most, int hd_most, int elem_most, bool fp8,
                                              int max_rows, int wide_rows, int sel_stride) {
  if (n_global_layers <= 0 || nkv_most <= 0 || hd_most <= 0 || elem_most <= 0) return 0;
  const size_t head_bytes = size_t(hd_most) * size_t(elem_most);
  const size_t row = size_t(nkv_most) * head_bytes;
  return estimate_pinned_bytes_row(n_global_layers, nkv_most, row, head_bytes, fp8, max_rows, wide_rows, sel_stride);
}

void SparseKvFetcher::ensure_gather_pinned(size_t max_misses, size_t head_bytes_most,
                                           const std::vector<PageDrainBytes>& drains) {
  const size_t n_layers = drains.size();
  // The estimate's layout (estimate_pinned_bytes_row): the gather's head, then each layer's drain.
  const PageGatherLayout head = page_gather_layout_head(max_misses, head_bytes_most);
  const size_t req_off = head.req;
  const size_t cnt_off = head.cnt;
  const size_t bkv_off = head.bounce_kv;
  const size_t bsc_off = head.bounce_scale;
  size_t off = head.drains_at;

  std::vector<size_t> dk_offs(n_layers, 0), dv_offs(n_layers, 0), dks_offs(n_layers, 0), dvs_offs(n_layers, 0);
  for (size_t li = 0; li < n_layers; ++li) {
    dk_offs[li] = off;
    off += drains[li].kv;
    dv_offs[li] = off;
    off += drains[li].kv;
    if (drains[li].scale > 0) {
      dks_offs[li] = off;
      off += drains[li].scale;
      dvs_offs[li] = off;
      off += drains[li].scale;
    }
  }

  if (off > pinned_bytes_) {
    if (pinned_host_) {
      (void)cudaFreeHost(pinned_host_);
      pinned_host_ = nullptr;
      pinned_dev_ = nullptr;
      pinned_bytes_ = 0;
    }
    CK(cuda_alloc_pinned(&pinned_host_, off, cudaHostAllocMapped));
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
  int nkv_most = 0;
  size_t head_bytes_most = 0;
  for (size_t i = 0; i < s->kv.size(); ++i) {
    const KvBuf& kb = s->kv[i];
    if (kb.paged_k_id < 0 || kb.paged_v_id < 0 || kb.paged_draft_id < 0 || kb.kq == nullptr) continue;
    if (classify(rt, kb) != interfaces::SparseKvTier::pageable_staged) continue;
    want_layers.push_back(int(i));
    nkv_most = std::max(nkv_most, kb.nkv);
    const int hd = kb.paged_kv_hd > 0 ? kb.paged_kv_hd : int(m->states.kv[i].hd);
    head_bytes_most = std::max(head_bytes_most, size_t(kv_storage::row_bytes(1, hd, kb.fmt)));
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
  const size_t need_misses = gather_misses(rows, nkv_most, s->strata.sel_stride);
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
  std::vector<PageDrainBytes> drains(n_layers);
  for (size_t li = 0; li < n_layers; ++li) {
    const KvBuf& kb = s->kv[size_t(want_layers[li])];
    drains[li] = page_drain_bytes(kRing, wide_rows, kb.row, kb.nkv, kb.paged_k_scale_off > 0);
  }

  session_ext_bytes_ = &m->paged_session_ext_dev_bytes;
  const size_t target_misses = std::max(need_misses, max_misses_);
  ensure_gather_pinned(target_misses, head_bytes_most, drains);

  // Pack all bound layers' tail rings at [0, rings_total) and growable gather/drain metadata at [rings_total,
  // total_dev) inside one DevicePool buffer (reserving generous VA so metadata growth extends in place without
  // moving or zeroing live tail rings when same_binding == true).
  const size_t miss_cap = target_misses + 1;
  const size_t miss_bytes = align256(miss_cap * sizeof(int32_t));
  const size_t drain_bytes = align256(n_layers * sizeof(PageDrainLayer));
  size_t rings_bytes = 0;
  std::vector<TailRingBytes> ring_layouts(n_layers);
  std::vector<size_t> ring_offs(n_layers, 0);
  for (size_t li = 0; li < n_layers; ++li) {
    const KvBuf& kb = s->kv[size_t(want_layers[li])];
    const bool fp8 = (kb.paged_k_scale_off > 0);
    ring_layouts[li] = tail_ring_bytes(kDefaultRingSlots, kb.row, kb.nkv, fp8);
    ring_offs[li] = rings_bytes;
    rings_bytes += ring_layouts[li].total();
  }
  const size_t total_dev = rings_bytes + drain_bytes + miss_bytes;
  const bool preserve_rings = same_binding && (rings_bytes == rings_total_bytes_);
  uint8_t* dev_base = nullptr;
  if (m->paged && vmm_supported()) {
    if (!fetcher_vmm_) fetcher_vmm_.reset(new PoolVmmBuf());
    if (total_dev > fetcher_vmm_->mapped_bytes()) {
      const size_t va_hint = std::max(total_dev, rings_bytes + (size_t(64) << 20));
      fetcher_vmm_->allocate(&m->paged->device_pool(), total_dev, /*check_wddm_room=*/true, va_hint);
      set_session_ext_bytes(session_ext_bytes_, fetcher_ext_bytes_, fetcher_vmm_->mapped_bytes());
    }
    dev_base = fetcher_vmm_->bytes_ptr();
    fetcher_bytes_ = fetcher_vmm_->mapped_bytes();
  } else {
    if (total_dev > fetcher_bytes_) {
      void* next_raw = nullptr;
      CK(cuda_alloc_device(&next_raw, total_dev));
      if (preserve_rings && fetcher_raw_ && rings_bytes > 0) {
        CK(cudaMemcpy(next_raw, fetcher_raw_, rings_bytes, cudaMemcpyDeviceToDevice));
      }
      if (fetcher_raw_) (void)cudaFree(fetcher_raw_);
      fetcher_raw_ = next_raw;
      fetcher_bytes_ = total_dev;
    }
    dev_base = static_cast<uint8_t*>(fetcher_raw_);
  }
  if (preserve_rings) {
    CK(cudaMemset(dev_base + rings_bytes, 0, drain_bytes + miss_bytes));
  } else {
    CK(cudaMemset(dev_base, 0, total_dev));
  }
  rings_total_bytes_ = rings_bytes;
  drain_dev_ = reinterpret_cast<PageDrainLayer*>(dev_base + rings_bytes);
  drain_dev_cap_ = n_layers;
  miss_map_dev_ = reinterpret_cast<int32_t*>(dev_base + rings_bytes + drain_bytes);
  miss_map_cap_ = miss_cap;
  rings_.assign(s->kv.size(), TailRing{});
  for (size_t li = 0; li < n_layers; ++li) {
    const int idx = want_layers[li];
    const KvBuf& kb = s->kv[size_t(idx)];
    const bool fp8 = (kb.paged_k_scale_off > 0);
    const TailRingBytes& rl = ring_layouts[li];
    uint8_t* rbase = dev_base + ring_offs[li];
    TailRing& tr = rings_[size_t(idx)];
    tr.k = rbase;
    tr.v = rbase + rl.kv;
    if (fp8) {
      tr.ks = reinterpret_cast<float*>(rbase + 2 * rl.kv);
      tr.vs = reinterpret_cast<float*>(rbase + 2 * rl.kv + rl.scale);
    } else {
      tr.ks = tr.vs = nullptr;
    }
    tr.bytes = rl.total();
    tr.row = kb.row;
    tr.nkv = kb.nkv;
    tr.ring_slots = kDefaultRingSlots;
    tr.fp8 = fp8;
  }
  dev_bytes_ = fetcher_bytes_ + mat_bytes_;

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
    const TailRing& tr = rings_[size_t(idx)];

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
    // Shadow accounting: the home's tail ring as its traits report it against the ring carved for it.
    reconcile_home_bytes(strata_page_home(kb), HomeAllocated{kUnknownBytes, tr.bytes}, m->verbose,
                         "paged Strata tail ring");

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
    ctx.fmt = kb.fmt;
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

  (void)m->paged->lanes().h2d(
      [&](cudaStream_t lane) {
        CK(cudaMemcpyAsync(s->page_drain_dev, s->page_drain_host.data(), n_layers * sizeof(PageDrainLayer),
                           cudaMemcpyHostToDevice, lane));
      },
      s->st);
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
  // 16-aligned chunks (Strata's 16-position tiles), as many positions as the span takes up to kMaterializeChunk.
  const int chunk_cap = materialize_chunk_positions(end_pos - start_pos);
  const MaterializeStagingBytes chunk = materialize_staging_bytes(chunk_cap, row, kb.nkv, fp8);
  // The buffer at the session's capacity (the quote's count at this layer's dims), so no later span or layer of the
  // same dims regrows it; a span past the capacity (none in a built session) still gets its own chunk's room.
  const size_t need = std::max(
      materialize_staging_bytes(materialize_chunk_positions(s->cap), row, kb.nkv, fp8).total(), chunk.total());
  session_ext_bytes_ = &m->paged_session_ext_dev_bytes;
  if (need > mat_bytes_) {
    if (mat_buf_) {
      CK(cudaStreamSynchronize(s->st));  // an earlier layer's copies may still read the old buffer
    }
    if (m->paged && vmm_supported()) {
      if (!mat_vmm_) mat_vmm_.reset(new PoolVmmBuf());
      mat_vmm_->allocate(&m->paged->device_pool(), need);
      set_session_ext_bytes(session_ext_bytes_, mat_ext_bytes_, mat_vmm_->mapped_bytes());
      mat_buf_ = mat_vmm_->data();
      mat_bytes_ = mat_vmm_->mapped_bytes();
    } else {
      if (mat_raw_) {
        (void)cudaFree(mat_raw_);
        mat_raw_ = nullptr;
      }
      CK(cuda_alloc_device(&mat_raw_, need));
      mat_buf_ = mat_raw_;
      mat_bytes_ = need;
    }
    dev_bytes_ = fetcher_bytes_ + mat_bytes_;
  }
  const size_t kv_sz = chunk.kv;
  const size_t sc_sz = chunk.scale;
  try {
    auto* base = static_cast<uint8_t*>(mat_buf_);
    uint8_t* dk = base;
    uint8_t* dv = base + kv_sz;
    float* dks = fp8 ? reinterpret_cast<float*>(base + 2 * kv_sz) : nullptr;
    float* dvs = fp8 ? reinterpret_cast<float*>(base + 2 * kv_sz + sc_sz) : nullptr;

    auto& xfer = m->paged->transfer_engine();
    TransferLanes& lanes = m->paged->lanes();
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
      // The chunk's copies on the critical lane, ordered on s->st as if issued there: after the previous chunk's
      // kernel read the staging, before this chunk's kernel (TransferLanes::issue: device events, no host sync).
      (void)lanes.h2d(
          [&](cudaStream_t lane) {
            xfer.copy_pageable_h2d(dk, kb.k_page + size_t(p0) * row, n * row, lane, /*parallel=*/true);
            xfer.copy_pageable_h2d(dv, kb.v_page + size_t(p0) * row, n * row, lane, /*parallel=*/true);
            if (fp8) {
              xfer.copy_pageable_h2d(reinterpret_cast<uint8_t*>(dks),
                                     reinterpret_cast<const uint8_t*>(kb.ks_page + size_t(p0) * size_t(kb.nkv)),
                                     n * sc_row, lane, /*parallel=*/false);
              xfer.copy_pageable_h2d(reinterpret_cast<uint8_t*>(dvs),
                                     reinterpret_cast<const uint8_t*>(kb.vs_page + size_t(p0) * size_t(kb.nkv)),
                                     n * sc_row, lane, /*parallel=*/false);
            }
          },
          s->st);
      materialize_strata_from_kv(mat_ref, kb.nkv, kb.paged_kv_hd, p0, p1, s->st, /*src_base=*/p0);
    }
    // No synchronize here: the copies consume their pageable source before returning, and the next layer's copies
    // into the same staging are ordered after this layer's kernels on s->st (the lane follows s->st). The caller
    // synchronizes once after its last layer (sync_paged_kv_pointers).
  } catch (...) {
    (void)cudaStreamSynchronize(s->st);
    throw;
  }
}

}  // namespace flyx::cuda::paged
