// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode rounds the execution loop times: a stride derived from the event overhead and an average round time,
// so timing a round costs at most a fixed fraction of decode.
#pragma once

#include <atomic>
#include <cstdint>

namespace flyx::exec {

// Derived decode sampling cadence controller: guarantees event timing overhead
// stays strictly <= max_overhead_fraction (default 1%) on RTX 5070 Ti and all GPUs.
class DecodeCadenceController {
 public:
  static constexpr double kDefaultMaxOverheadFraction = 0.01;  // 1% ceiling
  static constexpr double kTargetOverheadFraction = 0.005;     // 0.5% target (< 1%)

  // Computes sampling stride >= 1 such that event_overhead_ms / (stride * round_ms) <= 1%.
  static int derive_cadence(double measured_event_overhead_ms, double round_ms,
                            double max_overhead_fraction = kDefaultMaxOverheadFraction);

  void configure(double measured_event_overhead_ms, double initial_round_ms = 0.0);
  void observe_round_ms(double round_ms);
  bool should_sample(uint64_t round_index) const;
  int current_stride() const { return stride_.load(std::memory_order_relaxed); }
  double estimated_overhead_fraction() const;

 private:
  double event_overhead_ms_ = 0.0;
  double ewma_round_ms_ = 0.0;
  std::atomic<int> stride_{16};
};

}  // namespace flyx::exec
