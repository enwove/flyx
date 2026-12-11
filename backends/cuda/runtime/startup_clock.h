// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "flyx/backend_abi.h"

namespace flyx::cuda {

inline constexpr double kClockRampMinimumMs = 120;
inline constexpr double kClockPlateauMs = 40;
inline constexpr double kClockRampLimitMs = 2000;

flyx_startup_gpu_clocks device_working_clock_limits();

inline bool observed_clocks(flyx_startup_gpu_clocks clocks) {
  return clocks.sm_clock_mhz > 0 && clocks.mem_clock_mhz > 0;
}

// Allow normal boost-bin variation and require the working memory P-state.
inline bool at_working_clocks(flyx_startup_gpu_clocks reference, flyx_startup_gpu_clocks observed) {
  return observed_clocks(observed) &&
         int64_t(observed.sm_clock_mhz) * 100 >= int64_t(reference.sm_clock_mhz) * 90 &&
         int64_t(observed.mem_clock_mhz) * 100 >= int64_t(reference.mem_clock_mhz) * 95;
}

inline bool clock_sample_admitted(flyx_startup_gpu_clocks reference, flyx_startup_gpu_clocks before,
                                  flyx_startup_gpu_clocks after) {
  return !observed_clocks(reference) ||
         (at_working_clocks(reference, before) && at_working_clocks(reference, after));
}

class WorkingClockPlateau {
 public:
  explicit WorkingClockPlateau(flyx_startup_gpu_clocks limits) : limits_(limits) {}

  bool observe(flyx_startup_gpu_clocks current, double active_ms) {
    // An unchanged NVML reading can still be the idle P-state. Require the
    // working memory band and allow SM boost to settle below its advertised peak.
    const bool working = observed_clocks(current) &&
        int64_t(current.mem_clock_mhz) * 100 >= int64_t(limits_.mem_clock_mhz) * 95 &&
        int64_t(current.sm_clock_mhz) * 100 >= int64_t(limits_.sm_clock_mhz) * 80;
    if (!working) {
      candidate_ = {-1, -1};
      return false;
    }
    if (!at_working_clocks(candidate_, current) || !at_working_clocks(current, candidate_)) {
      candidate_ = current;
      started_ms_ = active_ms;
    }
    return active_ms >= kClockRampMinimumMs && active_ms - started_ms_ >= kClockPlateauMs;
  }

 private:
  flyx_startup_gpu_clocks limits_;
  flyx_startup_gpu_clocks candidate_{-1, -1};
  double started_ms_ = 0;
};

}  // namespace flyx::cuda
