// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the residency search knows of a candidate once it is quoted: its keys, its peaks, and how far each is from its
// budget.
#pragma once

#include <cstdint>

#include "core/plan/prefill_pricing.h"

namespace flyx::plan {

// What a candidate is compared and checked by: its quote over the work's passes, each pass against its own shape's
// budgets.  Peaks are the largest pass's, shortfalls the worst pass's, device room the tightest bounded pass's.
struct CandidateMeasure {
  bool walked = false;    // peaks are whole: every pass walked
  bool priced = false;    // keys hold a price: the quote is feasible
  PrefillQuoteKeys keys;  // better_keys order: time (move-in and return home once each), traffic, RAM, held, pinned
  bool device_fits = true;
  bool pinned_fits = true;
  bool ram_fits = true;
  bool device_bounded = false;  // some device budget applies
  uint64_t held_vram_bytes = 0;
  uint64_t pinned_peak_bytes = 0;
  uint64_t private_ram_bytes = 0;
  uint64_t stage_ring_bytes = 0;
  uint64_t pageable_bytes = 0;
  uint64_t device_spare_bytes = 0;  // 0 when no device budget applies
  // Need past each budget (0 when inside or unbounded).
  uint64_t device_deficit_bytes = 0;
  uint64_t pinned_deficit_bytes = 0;
  uint64_t ram_deficit_bytes = 0;
};

// a before b (better_keys): every comparison of candidates and ring depths.
bool better_measure(const CandidateMeasure& a, const CandidateMeasure& b);

CandidateMeasure measure_quote(const PrefillQuote& quote, const PrefillPricing& pricing);

}  // namespace flyx::plan
