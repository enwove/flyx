// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Indexer-agnostic 3-tier sparse KV fetcher (Class 3): manages per-sequence VRAM tail rings,
// mapped pinned gather/drain buffers, and chunked pageable->GPU index materialization so any
// indexed global KV layer can reside in VRAM, Pinned zero-copy, or Pageable host RAM with
// bit-identical exact refine and full CUDA graph compatibility.
//
// Both sparse KV homes go through it where they share a mechanism (sparse_kv_plan.h): Strata's pageable layers (the
// legacy tiers' and the paged runtime's) and a QSA layer's page-locked home (QsaCache) move rows between home and
// device cells with move_home_rows, take their tier from home_tier, and count their bytes with sparse_kv_plan.h's
// layouts in the dry sizing and the allocation alike.  Selection, the in-kernel fetch (Strata's pair gather, QSA's
// qsa_prepare) and the packed QSA stores stay each indexer's own.
#pragma once

#include "backends/cuda/runtime/paged/sparse_kv_plan.h"
#include "core/interfaces/kv_indexer.h"

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct flyx_bmodel;
struct flyx_seq;

namespace flyx::cuda {
struct KvBuf;
struct KvRef;
struct PageDrainLayer;
struct QsaCache;
}  // namespace flyx::cuda

namespace flyx::cuda::paged {

class PagedRuntime;
class PoolVmmBuf;
struct TransferLanes;

// The paged runtime's transfer lanes (nullptr: no paged runtime), for a mover outside the paged layer.
TransferLanes* paged_lanes(const flyx_bmodel* m) noexcept;

// A Strata pageable layer's home (KvBuf::k_page ...: positions from its device part on, pageable_staged) and a QSA
// layer's exact home (QsaCache::host_k ...: every position, its device row a position, pinned_zero_copy).
// Each carries its KvIndexerTraits (strata_home_traits; qsa_home_traits at `cap`, the session's capacity: 0 leaves
// its bytes unknown).
SparseKvHome strata_page_home(const KvBuf& b);
SparseKvHome qsa_exact_home(const QsaCache& c, int cap = 0);
// Shadow accounting: `home`'s traits against what was allocated for it (home_bytes_match); a mismatch is reported on
// stderr when `verbose`.  Changes nothing.
void reconcile_home_bytes(const SparseKvHome& home, const HomeAllocated& allocated, bool verbose,
                          const char* where) noexcept;

// Positions [lo, hi) (none before the home's origin) between a home and the device cells `cells` (KvRef::slot_of's
// ring: KvBuf::ref()), run by run (for_each_cell_run): K, V, then the scales of an FP8 home, ordered on stream `st`.
// Strata's prefill flush and rollback reload, a QSA prompt pass's copies and its resync, a checkpoint's QSA window all
// move through here.  With `lanes` (paged_lanes: a paged runtime's) the rows go on its D2H lane (to the host) or its
// critical lane (to the device), ordered on `st` as if issued there (TransferLanes::issue); without, on `st` itself.
void move_home_rows(const SparseKvHome& home, const KvRef& cells, int lo, int hi, bool to_host, cudaStream_t st,
                    TransferLanes* lanes = nullptr);
// Tests: move_home_rows' calls with a span to move so far, by the home's tier (it is wired where it should be).
uint64_t home_moves_for_test(interfaces::SparseKvTier tier);

class SparseKvFetcher {
 public:
  static constexpr int kDefaultRingSlots = 512;
  static constexpr int kDefaultRingSafe = 256;

  SparseKvFetcher() = default;
  ~SparseKvFetcher();

  SparseKvFetcher(const SparseKvFetcher&) = delete;
  SparseKvFetcher& operator=(const SparseKvFetcher&) = delete;

  // Classify a paged KvBuf's exact-KV home tier from live PagedRuntime + ObjectTable state.
  static interfaces::SparseKvTier classify(const PagedRuntime& rt, const KvBuf& kb);
  // The tier a KvBuf's exact K/V sits in as bound now (home_tier): a pageable layer's, a QSA layer's home, positions
  // past the device part in page-locked memory or a host_read object, else the device.
  static interfaces::SparseKvTier tier_of(const KvBuf& kb);

  // Conservative dry-run memory estimates for seq_size() accounting (AGENTS.md): the layouts sync_bindings allocates
  // (tail_ring_bytes, page_gather_layout_head, page_drain_bytes) at the widest layer's dims.
  static size_t estimate_vram_bytes_row(int n_global_layers, int nkv_most, size_t row_most, bool scaled, int max_rows,
                                        int sel_stride);
  static size_t estimate_pinned_bytes_row(int n_global_layers, int nkv_most, size_t row_most, size_t head_bytes_most,
                                          bool scaled, int max_rows, int wide_rows, int sel_stride);
  static size_t estimate_materialize_bytes_row(int cap, int nkv_most, size_t row_most, bool scaled);
  static size_t estimate_vram_bytes(int n_global_layers, int nkv_most, int hd_most, int elem_most, bool fp8,
                                    int max_rows, int sel_stride);
  static size_t estimate_pinned_bytes(int n_global_layers, int nkv_most, int hd_most, int elem_most, bool fp8,
                                      int max_rows, int wide_rows, int sel_stride);
  // The missed pairs a gather of `rows` rows sizes for (dry: the round's rows; live: also the rows a bind asks for).
  static size_t gather_misses(int rows, int nkv_most, int sel_stride);
  // The device staging materialize_from_pageable reuses (materialize_staging_bytes at the session's capacity): the dry
  // quote's count at the widest layer's dims; the buffer takes the same count at each layer's own.
  static size_t estimate_materialize_bytes(int cap, int nkv_most, int hd_most, int elem_most, bool fp8);

  // Synchronize all paged global KvBuf bindings with the current PagedRuntime plan.
  // Allocates/reuses cached tail rings and mapped pinned gather/drain buffers for any
  // SparseKvTier::pageable_staged layer, populates flyx_seq::page_layers / page_ctxs /
  // page_drain_host / page_drain_dev, and reloads tail rings when s->position > 0.
  // Returns true if any KvBuf pointer or pageable binding changed.
  bool sync_bindings(const flyx_bmodel* m, flyx_seq* s, int want_rows);

  // Restore linear (non-pageable-ring) state on a single KvBuf or all KvBufs owned by this fetcher
  // (called when entering prefill rebind_step_kv_pointers or switching back to VRAM / Pinned KV).
  bool unbind_layer(flyx_seq* s, int kv_idx);
  bool unbind_all(flyx_seq* s);

  // Bit-identical chunked materialization of indexed draft codes (e.g. 2-bit Strata) from a
  // HostTier::pageable exact-KV layer via HostTransferEngine::copy_pageable_h2d through the fetcher's device staging
  // (materialize_staging_bytes): one buffer, sized at the session's capacity on first use, reused by every layer and
  // every later materialization (stream-ordered on s->st), counted in device_bytes() and quoted in seq_size
  // (estimate_materialize_bytes), freed with the fetcher.
  void materialize_from_pageable(const flyx_bmodel* m, flyx_seq* s, const KvBuf& kb, int start_pos, int end_pos);

  // Release all GPU and mapped-pinned allocations owned by this fetcher.
  void release() noexcept;

  size_t device_bytes() const noexcept { return dev_bytes_; }
  size_t pinned_bytes() const noexcept { return pinned_bytes_; }

 private:
  struct TailRing {
    void* k = nullptr;
    void* v = nullptr;
    float* ks = nullptr;
    float* vs = nullptr;
    size_t bytes = 0;
    size_t row = 0;
    int nkv = 0;
    int ring_slots = 0;
    bool fp8 = false;
  };

  void set_session_ext_bytes(std::atomic<size_t>* counter, size_t& slot, size_t next) noexcept;
  // The gather's head (page_gather_layout_head) and each bound layer's drain (page_drain_bytes), in one mapped block.
  void ensure_gather_pinned(size_t max_misses, size_t head_bytes_most, const std::vector<PageDrainBytes>& drains);

  struct PoolBufDeleter {
    void operator()(PoolVmmBuf* p) const noexcept;
  };
  std::atomic<size_t>* session_ext_bytes_ = nullptr;
  // Unified DevicePool backing for miss_map_dev_ + drain_dev_ + all active layer tail rings (one VMM granule rounding).
  std::unique_ptr<PoolVmmBuf, PoolBufDeleter> fetcher_vmm_;
  void* fetcher_raw_ = nullptr;
  size_t fetcher_bytes_ = 0;
  size_t fetcher_ext_bytes_ = 0;
  size_t rings_total_bytes_ = 0;
  std::vector<TailRing> rings_;  // indexed by s->kv index (carved from fetcher_vmm_ / fetcher_raw_)
  int32_t* miss_map_dev_ = nullptr;
  size_t miss_map_cap_ = 0;
  PageDrainLayer* drain_dev_ = nullptr;
  size_t drain_dev_cap_ = 0;

  std::unique_ptr<PoolVmmBuf, PoolBufDeleter> mat_vmm_;
  void* mat_raw_ = nullptr;
  void* mat_buf_ = nullptr;  // materialize_from_pageable's staging (materialize_staging_bytes at the capacity)
  size_t mat_bytes_ = 0;
  size_t mat_ext_bytes_ = 0;

  void* pinned_host_ = nullptr;
  void* pinned_dev_ = nullptr;
  size_t pinned_bytes_ = 0;
  size_t dev_bytes_ = 0;

  size_t req_off_ = 0;
  size_t cnt_off_ = 0;
  size_t bkv_off_ = 0;
  size_t bsc_off_ = 0;
  size_t max_misses_ = 0;
  std::vector<size_t> drain_k_offs_;
  std::vector<size_t> drain_v_offs_;
  std::vector<size_t> drain_ks_offs_;
  std::vector<size_t> drain_vs_offs_;

  std::vector<int> bound_layers_;  // s->kv indices currently bound as pageable_staged
};

}  // namespace flyx::cuda::paged
