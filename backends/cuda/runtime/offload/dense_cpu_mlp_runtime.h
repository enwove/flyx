// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CUDA paged runtime bridge for CPU-executed dense Q4_K SwiGLU MLPs (offload/dense_cpu_mlp.h).
// Zero private CUDA streams; pinned handoff buffers go through runtime/cuda_alloc.h; zero overhead when 100% resident.
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "backends/cuda/blocks.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/dense_cpu_mlp.h"
#include "backends/cuda/runtime/paged/bind_weights.h"

struct flyx_bmodel;

namespace flyx::cuda::paged {

// Owns lazy ColdPool workers, the CPU-assigned layers' weights (host pointers read in place, or their repacked panels:
// dense_cpu_mlp_layout), reusable scratch, and mapped pinned host handoff buffers ([FLYX_MAX_ROWS, max_H] float32
// in/out) for dense Q4_K MLP layers during decode.
class DenseCpuMlpRuntime {
 public:
  DenseCpuMlpRuntime() = default;
  DenseCpuMlpRuntime(const DenseCpuMlpRuntime&) = delete;
  DenseCpuMlpRuntime& operator=(const DenseCpuMlpRuntime&) = delete;
  ~DenseCpuMlpRuntime();

  // Synchronizes any in-flight host callbacks on the last compute stream so layers/buffers can be mutated safely.
  void drain() noexcept;

  // Lazily allocates ColdPool, scratch, event, and pinned mapped handoff buffers for up to max_rows x max_hidden/inter.
  void ensure_ready(int threads, int spin_us, int simd_bits, int max_rows, int max_hidden, int max_inter);

  // Takes the raw Q4_K host pointers of `f` for physical layer `phys_layer` (no-op if pointers unchanged): the CPU
  // reads them in place, or repacks them into panels, by this ISA's dense_cpu_mlp_layout, until the layer is released
  // or bound again.
  void sync_layer(int phys_layer, const MlpBlock& f);

  // Forgets `phys_layer` (draining any in-flight work first).
  void release_layer(int phys_layer);

  // Forgets every layer (draining in-flight work first); keeps worker pool warm for future binds.
  void release_all();

  // Executes one CPU dense Q4_K MLP layer on stream `L.st` (GPU RMSNorm -> cudaLaunchHostFunc(dense_cpu_mlp_run) ->
  // GPU norm_add / vision_residual_add).  Fully overlaps with TransferEngine::background() decode_dense_ring DMA.
  void execute(const MlpBlock& f, float* x, int rows, float* h, const Launch& L);

  size_t repacked_bytes() const noexcept { return repacked_total_bytes_; }
  size_t layer_count() const noexcept { return layers_.size(); }
  int worker_threads() const noexcept { return pool_ ? pool_->threads() : 0; }
  Q4KPanelIsa isa() const noexcept { return isa_; }

 private:
  struct Task {
    DenseCpuMlpRuntime* rt = nullptr;
    int phys_layer = -1;
    int rows = 0;
    int hidden = 0;
  };
  static constexpr size_t kTaskRingSize = 2048;

  static void CUDART_CB host_callback(void* user_data) noexcept;

  std::unique_ptr<ColdPool> pool_;
  Q4KPanelIsa isa_ = Q4KPanelIsa::auto_best;
  std::unordered_map<int, DenseCpuMlpLayer> layers_;
  DenseCpuMlpScratch scratch_;
  size_t repacked_total_bytes_ = 0;

  float* in_host_ = nullptr;
  float* in_dev_ = nullptr;
  float* out_host_ = nullptr;
  float* out_dev_ = nullptr;
  size_t handoff_floats_ = 0;

  cudaEvent_t handoff_done_ = nullptr;
  cudaStream_t prev_stream_ = nullptr;
  bool has_prev_stream_ = false;

  // Strict lock ordering: enqueue_mu_ is held only on the host submission thread (never inside host_callback);
  // exec_mu_ is held inside host_callback and only on the host thread after drain() has synchronized handoff_done_.
  std::mutex enqueue_mu_;
  std::mutex exec_mu_;
  std::array<Task, kTaskRingSize> tasks_{};
  uint64_t enqueued_tasks_ = 0;
  std::atomic<uint64_t> completed_tasks_{0};
  std::atomic<bool> callback_error_{false};
};

}  // namespace flyx::cuda::paged
