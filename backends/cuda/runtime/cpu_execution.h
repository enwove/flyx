// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>

#include "backends/cuda/runtime/offload/cold_work_executor.h"

struct flyx_bmodel;
struct flyx_seq;

namespace flyx::cuda {

class HybridPool;

// One per model. Work types own their execution resources here, never the weight pages
// or the per-sequence buffers through which they communicate with the GPU.
class CpuExecution {
 public:
  CpuExecution();
  ~CpuExecution();
  ColdWorkExecutor dispatch;
  HybridPool* workers() const { return pool_.get(); }
  bool has_down() const { return down_; }
  int max_k() const { return k_; }
  int max_n() const { return n_; }
  void set_mailbox_shape(int k, int n) {
    k_ = k;
    n_ = n;
  }
  void attach(std::unique_ptr<HybridPool> ready, bool down, int k, int n);
  void stop();

 private:
  std::unique_ptr<HybridPool> pool_;
  bool down_ = false;
  int k_ = 0, n_ = 0;
};

void detach_cpu_session(flyx_bmodel* model, const flyx_seq* sequence);
}  // namespace flyx::cuda
