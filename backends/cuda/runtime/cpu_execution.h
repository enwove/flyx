// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>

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
  HybridPool* workers() const { return pool_.get(); }
  int max_k() const { return k_; }
  int max_n() const { return n_; }
  void set_mailbox_shape(int k, int n) {
    k_ = k;
    n_ = n;
  }
  void attach(std::unique_ptr<HybridPool> ready, int k, int n);
  void stop();

 private:
  std::unique_ptr<HybridPool> pool_;
  int k_ = 0, n_ = 0;
};

void detach_cpu_session(flyx_bmodel* model, const flyx_seq* sequence);
// At the end of a verbose request, wait for the sequence's rounds and report cache misses split with
// the CPU (ExpertCacheSplit), including how long the GPU waited for each kind of outcome.
void report_split_misses(flyx_seq* sequence);
}  // namespace flyx::cuda
