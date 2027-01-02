// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Preparing an unused tail while a round still reads the published prefix.
#pragma once

#include <algorithm>
#include <cstdint>

#include "core/plan/resource_walk.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

// Owned by the generation that got the quote. No backend reservation survives a publish:
// the prepared pages are idle and another user can take them even between two steps.
struct DecodeGrowth {
  uint64_t epoch = 0;
  uint64_t target = 0;
  uint64_t limit = 0;
  uint64_t initial = 0;
  uint64_t rollback_bytes = 0;
  uint64_t ready = 0;
  uint64_t prepared = 0;
  double ms_per_page = 0.0;
  bool check_on_show = false;  // the prompt saw room but the parser buffered its first token

  bool active() const { return target != 0; }
  bool complete() const { return active() && ready >= target; }

  // Mapping can span many rounds, cancellation cannot. Freeze a single round's allowance
  // before drawing any pages. The backend checks the entire target against this pool size,
  // counting existing idle pages as reusable. The joint create/release price covers release.
  void begin(uint64_t current, uint64_t pool, double slack_ms, const plan::VmmCostModel& cost) {
    epoch = current;
    initial = pool;
    const auto room = limit - std::min(limit, pool);
    const auto price = cost.unmap_ms_per_granule + cost.create_release_ms_per_granule;
    const auto pages = std::min(double(room / cost.granule_bytes), slack_ms / price);
    rollback_bytes = uint64_t(pages) * cost.granule_bytes;
  }

  uint64_t pool_limit(uint64_t live_limit) const {
    return std::min({limit, live_limit, initial + rollback_bytes});
  }

  // Use the device's calibration until a step took longer. The next step gets at most
  // the time still available on the oldest outstanding round, in whole pages.
  uint64_t step_bytes(double slack_ms, const plan::VmmCostModel& cost) const {
    const double price = std::max(ms_per_page, cost.map_ms_per_granule + cost.access_ms_per_granule +
                                                  cost.create_release_ms_per_granule);
    if (!(slack_ms >= price) || !(price > 0.0) || ready >= target) return 0;
    if (!ready) return cost.granule_bytes;  // measure a single page before sizing a batch
    const uint64_t left = (target - ready) / cost.granule_bytes;
    return uint64_t(std::min(double(left), slack_ms / price)) * cost.granule_bytes;
  }

  void advanced(uint64_t end, uint64_t step, uint64_t granule, double elapsed_ms) {
    if (end > ready) {
      if (ready) prepared += std::min(step, end - ready);
      const uint64_t pages = std::min(step, end - ready) / granule;
      if (pages) ms_per_page = std::max(ms_per_page, elapsed_ms / double(pages));
    }
    if (end < ready) prepared -= std::min(prepared, ready - end);
    ready = end;
  }

  // The scheduler can lend a held page between the last preparation and the round's read.
  bool still_ready(const flyx_backend_api& api, flyx_bmodel* model, uint64_t live_limit) const {
    uint64_t end = 0;
    return api.prepare_decode_growth(model, target, pool_limit(live_limit), 0, &end) == 0 && end >= target;
  }

  // A new publish owns the whole pool, including any idle pages it kept. Only the
  // original binding can give back idle growth against its original limit.
  int cancel(const flyx_backend_api& api, flyx_bmodel* model, uint64_t current) {
    const auto old = *this;
    *this = {};
    if (!old.ready || !old.rollback_bytes || current != old.epoch) return 0;
    uint64_t end = 0;
    return api.prepare_decode_growth(model, 0, old.initial, old.rollback_bytes, &end);
  }
};

}  // namespace flyx::exec
