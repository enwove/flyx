// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the residency search knows of a candidate once it is walked and priced: its keys, its peaks, and how far each
// is from its budget.
#pragma once

#include <cstdint>

#include "core/plan/hand_plan.h"
#include "core/plan/pass_timing.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

inline uint64_t private_ram_of(const WalkResult& walk) { return walk.host_peak_bytes + walk.private_pageable_bytes; }

// What a candidate is compared and checked by.  Without a prefill pricing: its one walk over the solved manifest
// against the input's budgets.  With one: its quote over the work's passes, each pass against its own shape's budgets:
// peaks are the largest pass's, shortfalls the worst pass's, device room the tightest bounded pass's.
struct CandidateMeasure {
  bool walked = false;    // peaks are whole: the walk is valid (one walk) / every pass walked (quote)
  bool priced = false;    // keys hold a price: the walk priced (one walk) / the quote feasible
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

CandidateMeasure measure_walk(const WalkResult& walk, const PassTiming& timing, const PrefillBudgets& budgets);
CandidateMeasure measure_quote(const PrefillQuote& quote, const PrefillPricing& pricing);

}  // namespace flyx::plan
