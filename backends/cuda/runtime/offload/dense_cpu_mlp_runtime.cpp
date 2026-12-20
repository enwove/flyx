// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CUDA paged runtime bridge for CPU-executed dense Q4_K SwiGLU MLPs (dense_cpu_mlp_runtime.h).
#include "backends/cuda/runtime/offload/dense_cpu_mlp_runtime.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <thread>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/paged_weights_state.h"

namespace flyx::cuda::paged {

bool dense_mlp_cpu_fit(const MlpBlock& f, bool exact_situ, int act_group, int act_fp4, bool* out_exact) {
  if (out_exact) *out_exact = false;
  if (f.hidden <= 0 || f.inter <= 0 || (f.hidden % 256) != 0 || (f.inter % 256) != 0) return false;
  if (f.body_only || f.per_layer >= 0 || f.lora || f.act != FLYX_MOE_SWIGLU || !f.norm.w) return false;
  if (f.out_scale && !f.post_norm.w) return false;
  if (!f.w_gu.packed() || !f.w_gu.q8_inputs() || f.w_gu.round.f32 || f.w_gu.round.b16) return false;
  if (!f.w_down.packed() || !f.w_down.q8_inputs() || f.w_down.round.f32 || f.w_down.round.b16) return false;

  // Note: blk[i].data may be null during skeleton load before place_weights binds device/host pointers; pointer
  // presence is enforced when repacking in sync_layer().
  const bool gu_stacked =
      f.w_gu.blk.size() == 1 && f.w_gu.blk[0].dtype == FLYX_DT_GGML_Q4_K && f.w_gu.blk[0].q8 &&
      f.w_gu.blk[0].rows == 2 * f.inter;
  const bool gu_separate =
      f.w_gu.blk.size() == 2 && f.w_gu.blk[0].dtype == FLYX_DT_GGML_Q4_K && f.w_gu.blk[0].q8 &&
      f.w_gu.blk[0].rows == f.inter && f.w_gu.blk[1].dtype == FLYX_DT_GGML_Q4_K && f.w_gu.blk[1].q8 &&
      f.w_gu.blk[1].rows == f.inter;
  if (!gu_stacked && !gu_separate) return false;
  if (f.w_down.blk.size() != 1 || f.w_down.blk[0].dtype != FLYX_DT_GGML_Q4_K || !f.w_down.blk[0].q8 ||
      f.w_down.blk[0].rows != f.hidden) {
    return false;
  }
  if (out_exact) *out_exact = exact_situ && act_group <= 32 && act_fp4 == 0;
  return true;
}

DenseCpuMlpRuntime::~DenseCpuMlpRuntime() {
  drain();
  {
    std::lock_guard<std::mutex> lock(exec_mu_);
    layers_.clear();
    repacked_total_bytes_ = 0;
    scratch_.clear();
    pool_.reset();
  }
  if (handoff_done_) {
    (void)cudaEventDestroy(handoff_done_);
    handoff_done_ = nullptr;
  }
  if (in_host_) {
    (void)cudaFreeHost(in_host_);
    in_host_ = nullptr;
    in_dev_ = nullptr;
  }
  if (out_host_) {
    (void)cudaFreeHost(out_host_);
    out_host_ = nullptr;
    out_dev_ = nullptr;
  }
  handoff_floats_ = 0;
}

void DenseCpuMlpRuntime::drain() noexcept {
  std::lock_guard<std::mutex> lock(enqueue_mu_);
  if (has_prev_stream_ && handoff_done_) {
    if (cudaEventSynchronize(handoff_done_) != cudaSuccess) (void)cudaGetLastError();
  }
  has_prev_stream_ = false;
  prev_stream_ = nullptr;
}

void DenseCpuMlpRuntime::ensure_ready(int threads, int spin_us, int simd_bits, int max_rows, int max_hidden,
                                      int max_inter) {
  if (max_rows <= 0 || max_hidden <= 0 || max_inter <= 0) {
    throw std::invalid_argument("dense_cpu_mlp_runtime: invalid dimensions");
  }
  const int eff_threads = std::max(1, threads);
  const Q4KPanelIsa resolved_isa = q4k_panel_isa_limit(simd_bits);
  const size_t need_floats = size_t(max_rows) * size_t(max_hidden);

  if (!handoff_done_) {
    CK(cudaEventCreateWithFlags(&handoff_done_, cudaEventDisableTiming));
  }
  if (need_floats > handoff_floats_) {
    drain();
    float* new_in = nullptr;
    float* new_out = nullptr;
    const size_t bytes = need_floats * sizeof(float);
    CK(cuda_alloc_pinned(reinterpret_cast<void**>(&new_in), bytes, cudaHostAllocMapped));
    try {
      CK(cuda_alloc_pinned(reinterpret_cast<void**>(&new_out), bytes, cudaHostAllocMapped));
    } catch (...) {
      (void)cudaFreeHost(new_in);
      throw;
    }
    float* new_in_dev = nullptr;
    float* new_out_dev = nullptr;
    if (cudaHostGetDevicePointer(&new_in_dev, new_in, 0) != cudaSuccess ||
        cudaHostGetDevicePointer(&new_out_dev, new_out, 0) != cudaSuccess) {
      (void)cudaGetLastError();
      new_in_dev = nullptr;
      new_out_dev = nullptr;
    }
    if (in_host_) (void)cudaFreeHost(in_host_);
    if (out_host_) (void)cudaFreeHost(out_host_);
    in_host_ = new_in;
    in_dev_ = new_in_dev;
    out_host_ = new_out;
    out_dev_ = new_out_dev;
    handoff_floats_ = need_floats;
  }

  // Acquire exec_mu_ only after drain() if resizing scratch or replacing worker pool.
  const bool need_pool = !pool_ || pool_->threads() != eff_threads;
  const bool need_scratch = max_rows > scratch_.max_rows || max_hidden > scratch_.max_hidden ||
                            max_inter > scratch_.max_inter || !scratch_.in_q8 || !scratch_.act_q8;
  if (need_pool || need_scratch || isa_ != resolved_isa) {
    drain();
    std::lock_guard<std::mutex> lock(exec_mu_);
    isa_ = resolved_isa;
    if (need_pool) {
      pool_ = std::make_unique<ColdPool>(eff_threads, std::max(0, spin_us));
    }
    if (need_scratch) {
      scratch_.ensure(max_rows, max_hidden, max_inter);
    }
    callback_error_.store(false, std::memory_order_release);
  }
}

void DenseCpuMlpRuntime::sync_layer(int phys_layer, const MlpBlock& f) {
  if (phys_layer < 0) throw std::invalid_argument("dense_cpu_mlp_runtime: negative physical layer");
  const uint8_t* raw_gu = f.w_gu.blk[0].data;
  const uint8_t* raw_up = (f.w_gu.blk.size() == 2) ? f.w_gu.blk[1].data : nullptr;
  const uint8_t* raw_down = f.w_down.blk[0].data;

  {
    auto it = layers_.find(phys_layer);
    if (it != layers_.end() && it->second.hidden == f.hidden && it->second.inter == f.inter &&
        it->second.src_gu == raw_gu && it->second.src_up == raw_up && it->second.src_down == raw_down) {
      return;
    }
  }

  drain();
  std::lock_guard<std::mutex> lock(exec_mu_);
  DenseCpuMlpLayer repacked = repack_dense_cpu_mlp_layer(f.hidden, f.inter, raw_gu, raw_up, raw_down, pool_.get());
  auto it = layers_.find(phys_layer);
  if (it != layers_.end()) {
    repacked_total_bytes_ -= it->second.repacked_bytes();
    it->second = std::move(repacked);
    repacked_total_bytes_ += it->second.repacked_bytes();
  } else {
    repacked_total_bytes_ += repacked.repacked_bytes();
    layers_.emplace(phys_layer, std::move(repacked));
  }
}

void DenseCpuMlpRuntime::release_layer(int phys_layer) {
  if (layers_.find(phys_layer) == layers_.end()) return;
  drain();
  std::lock_guard<std::mutex> lock(exec_mu_);
  auto it = layers_.find(phys_layer);
  if (it != layers_.end()) {
    repacked_total_bytes_ -= it->second.repacked_bytes();
    layers_.erase(it);
  }
}

void DenseCpuMlpRuntime::release_all() {
  if (layers_.empty()) return;
  drain();
  std::lock_guard<std::mutex> lock(exec_mu_);
  layers_.clear();
  repacked_total_bytes_ = 0;
}

void CUDART_CB DenseCpuMlpRuntime::host_callback(void* user_data) noexcept {
  auto* t = static_cast<Task*>(user_data);
  DenseCpuMlpRuntime* rt = t->rt;
  try {
    std::lock_guard<std::mutex> lock(rt->exec_mu_);
    const auto it = rt->layers_.find(t->phys_layer);
    if (it == rt->layers_.end()) {
      rt->callback_error_.store(true, std::memory_order_release);
    } else {
      dense_cpu_mlp_run(it->second, rt->in_host_, t->hidden, t->rows, rt->out_host_, t->hidden, rt->scratch_,
                        rt->pool_.get(), rt->isa_);
    }
  } catch (...) {
    rt->callback_error_.store(true, std::memory_order_release);
  }
  rt->completed_tasks_.fetch_add(1, std::memory_order_release);
}

void DenseCpuMlpRuntime::execute(const MlpBlock& f, float* x, int rows, float* h, const Launch& L) {
  if (rows <= 0) return;
  std::lock_guard<std::mutex> lock(enqueue_mu_);
  if (callback_error_.load(std::memory_order_acquire)) {
    throw std::runtime_error("paged dense CPU MLP: previous host callback failed");
  }
  const int H = f.hidden;
  const size_t need_floats = size_t(rows) * size_t(H);
  if (need_floats > handoff_floats_ || !in_host_ || !out_host_ || !handoff_done_) {
    throw std::logic_error("paged dense CPU MLP: handoff buffers not sized for " + std::to_string(rows) + " x " +
                           std::to_string(H));
  }
  if (f.paged_cpu_mlp_layer < 0 || layers_.find(f.paged_cpu_mlp_layer) == layers_.end()) {
    throw std::logic_error("paged dense CPU MLP: layer " + std::to_string(f.paged_cpu_mlp_layer) +
                           " is not repacked");
  }
  // Ensure the fixed ring slot we are about to write has finished executing on any earlier round.
  while (enqueued_tasks_ - completed_tasks_.load(std::memory_order_acquire) >= kTaskRingSize) {
    std::this_thread::yield();
  }
  // Serialize access to the shared pinned handoff buffers across distinct sequence streams without blocking CPU.
  if (has_prev_stream_ && prev_stream_ != L.st) {
    CK(cudaStreamWaitEvent(L.st, handoff_done_, 0));
  }

  const size_t bytes = need_floats * sizeof(float);
  // 1. GPU RMSNorm -> mapped pinned in_host_ directly (zero D2H copy-engine traffic; fallback to D2H if unmapped).
  if (in_dev_) {
    rmsnorm(x, H, f.norm.w, f.norm.offset, f.norm.eps, in_dev_, H, rows, H, L.st);
  } else {
    rmsnorm(x, H, f.norm.w, f.norm.offset, f.norm.eps, h, H, rows, H, L.st);
    CK(cudaMemcpyAsync(in_host_, h, bytes, cudaMemcpyDeviceToHost, L.st));
  }

  // 2. Host callback: runs 16-row Q4_K panel gate|up + situ_exact SwiGLU + down on ColdPool out of DDR5,
  //    concurrently with TransferEngine::background() PCIe DMA into decode_dense_ring!
  Task& task = tasks_[enqueued_tasks_++ & (kTaskRingSize - 1)];
  task = {this, f.paged_cpu_mlp_layer, rows, H};
  CK(cudaLaunchHostFunc(L.st, &DenseCpuMlpRuntime::host_callback, &task));

  // 3. GPU post-norm + residual add (Muse Glimmer 1.5 / Gemma 4) or plain IEEE residual add reading mapped out_dev_
  //    directly on SMs (zero H2D copy-engine contention against decode_dense_ring DMA).
  const float* down_ptr = out_dev_;
  if (!down_ptr) {
    CK(cudaMemcpyAsync(h, out_host_, bytes, cudaMemcpyHostToDevice, L.st));
    down_ptr = h;
  }
  if (f.post_norm.w != nullptr) {
    norm_add(x, H, down_ptr, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, f.out_scale, rows, H, L.st);
  } else {
    vision_residual_add(x, down_ptr, nullptr, rows, H, L.st);
  }

  CK(cudaEventRecord(handoff_done_, L.st));
  prev_stream_ = L.st;
  has_prev_stream_ = true;

  // Flush WDDM user-mode command batching immediately so rmsnorm -> host_callback starts right away.
  const cudaError_t q = cudaStreamQuery(L.st);
  if (q != cudaSuccess && q != cudaErrorNotReady) CK(q);
}

void execute_dense_cpu_mlp(flyx_bmodel* m, const MlpBlock& f, float* x, int rows, float* h, const Launch& L) {
  if (!m || !m->paged_weights || !m->paged_weights->dense_cpu_mlp) {
    throw std::logic_error("paged dense CPU MLP: runtime not initialized");
  }
  m->paged_weights->dense_cpu_mlp->execute(f, x, rows, h, L);
}

}  // namespace flyx::cuda::paged
