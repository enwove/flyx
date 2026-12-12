// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Indexer-agnostic 3-tier sparse KV fetcher (Class 3): manages per-sequence VRAM tail rings,
// mapped pinned gather/drain buffers, and chunked pageable->GPU index materialization so any
// indexed global KV layer can reside in VRAM, Pinned zero-copy, or Pageable host RAM with
// bit-identical exact refine and full CUDA graph compatibility.
#pragma once

#include "core/interfaces/kv_indexer.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct flyx_bmodel;
struct flyx_seq;

namespace flyx::cuda {
struct KvBuf;
struct PageDrainLayer;
}  // namespace flyx::cuda

namespace flyx::cuda::paged {

class PagedRuntime;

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

  // Conservative dry-run memory estimates for seq_size() accounting (AGENTS.md).
  static size_t estimate_vram_bytes(int n_global_layers, int nkv_most, int hd_most, int elem_most, bool fp8,
                                    int max_rows, int sel_stride);
  static size_t estimate_pinned_bytes(int n_global_layers, int nkv_most, int hd_most, int elem_most, bool fp8,
                                      int max_rows, int wide_rows, int sel_stride);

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
  // HostTier::pageable exact-KV layer via HostTransferEngine::copy_pageable_h2d into a temporary
  // GPU staging buffer (freed immediately on exit so steady-state VRAM overhead is 0).
  void materialize_from_pageable(const flyx_bmodel* m, flyx_seq* s, const KvBuf& kb, int start_pos, int end_pos);

  // Release all GPU and mapped-pinned allocations owned by this fetcher.
  void release() noexcept;

  size_t device_bytes() const noexcept { return dev_bytes_; }
  size_t pinned_bytes() const noexcept { return pinned_bytes_; }

 private:
  struct TailRing {
    void* buf = nullptr;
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

  TailRing& ensure_tail_ring(int kv_idx, size_t row, int nkv, bool fp8);
  void ensure_gather_buffers(size_t max_misses, int hd_most, int elem_most, size_t n_layers,
                             const std::vector<size_t>& drain_kv_sizes, const std::vector<size_t>& drain_sc_sizes);

  std::vector<TailRing> rings_;  // indexed by s->kv index (lazily grown & cached across phase switches)
  int32_t* miss_map_dev_ = nullptr;
  size_t miss_map_cap_ = 0;
  PageDrainLayer* drain_dev_ = nullptr;
  size_t drain_dev_cap_ = 0;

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
