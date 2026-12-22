// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/decode_cadence.h"

#include <algorithm>
#include <cmath>

namespace flyx::exec {

int DecodeCadenceController::derive_cadence(double measured_event_overhead_ms, double round_ms,
                                            double max_overhead_fraction) {
  if (!(measured_event_overhead_ms > 0.0) || !std::isfinite(measured_event_overhead_ms)) return 16;
  if (!(round_ms > 0.0) || !std::isfinite(round_ms)) return 16;
  const double target = std::clamp(std::min(kTargetOverheadFraction, max_overhead_fraction), 1e-4, 1.0);
  const double raw = std::ceil(measured_event_overhead_ms / (target * round_ms));
  if (!std::isfinite(raw) || raw < 1.0) return 1;
  return static_cast<int>(std::min<double>(raw, 10000.0));
}

void DecodeCadenceController::configure(double measured_event_overhead_ms, double initial_round_ms) {
  event_overhead_ms_ = measured_event_overhead_ms > 0.0 ? measured_event_overhead_ms : 0.0;
  if (initial_round_ms > 0.0) ewma_round_ms_ = initial_round_ms;
  stride_.store(derive_cadence(event_overhead_ms_, ewma_round_ms_), std::memory_order_relaxed);
}

void DecodeCadenceController::observe_round_ms(double round_ms) {
  if (!(round_ms > 0.0) || !std::isfinite(round_ms)) return;
  ewma_round_ms_ = (ewma_round_ms_ > 0.0) ? (0.8 * ewma_round_ms_ + 0.2 * round_ms) : round_ms;
  if (event_overhead_ms_ > 0.0) {
    stride_.store(derive_cadence(event_overhead_ms_, ewma_round_ms_), std::memory_order_relaxed);
  }
}

}  // namespace flyx::exec
