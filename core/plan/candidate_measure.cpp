// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/candidate_measure.h"

#include <algorithm>
#include <cstddef>

namespace flyx::plan {
namespace {

uint64_t above(uint64_t need, uint64_t limit) { return need > limit ? need - limit : 0; }

}  // namespace

CandidateMeasure measure_walk(const WalkResult& walk, const PassTiming& timing, const PrefillBudgets& budgets) {
  CandidateMeasure c;
  c.walked = walk.valid;
  c.priced = timing.valid;
  c.keys = keys_of(timing, walk);
  c.held_vram_bytes = walk_held_vram(walk);
  c.pinned_peak_bytes = walk.host_peak_bytes;
  c.private_ram_bytes = private_ram_of(walk);
  c.stage_ring_bytes = walk.stage_ring_bytes;
  c.pageable_bytes = walk.pageable_bytes;
  c.device_bounded = budgets.device_bytes > 0;
  if (c.device_bounded) {
    c.device_spare_bytes = above(budgets.device_bytes, c.held_vram_bytes);
    c.device_deficit_bytes = above(c.held_vram_bytes, budgets.device_bytes);
  }
  if (!budgets.pinned_cap().holds(c.pinned_peak_bytes)) {
    c.pinned_fits = false;
    c.pinned_deficit_bytes = c.pinned_peak_bytes - budgets.pinned_bytes;
  }
  if (budgets.ram_bytes > 0) c.ram_deficit_bytes = above(c.private_ram_bytes, budgets.ram_bytes);
  c.device_fits = c.device_deficit_bytes == 0;
  c.ram_fits = c.ram_deficit_bytes == 0;
  return c;
}

CandidateMeasure measure_quote(const PrefillQuote& quote, const PrefillPricing& pricing) {
  CandidateMeasure c;
  c.walked = quote.valid;
  c.priced = quote.feasible;
  c.keys = quote.keys;
  c.device_fits = quote.device_fits;
  c.pinned_fits = quote.pinned_fits;
  c.ram_fits = quote.ram_fits;
  c.held_vram_bytes = quote.held_vram_bytes;
  c.pinned_peak_bytes = quote.pinned_peak_bytes;
  c.private_ram_bytes = quote.private_ram_bytes;
  c.stage_ring_bytes = quote.stage_ring_bytes;
  c.pageable_bytes = quote.pageable_bytes;
  bool spare_known = false;
  for (int k = 0; k < pricing.passes(); ++k) {
    const PrefillBudgets& budgets = pricing.budgets(k);
    c.device_bounded = c.device_bounded || budgets.device_bytes > 0;
    if (size_t(k) >= quote.passes.size()) continue;  // a quote that stopped before this pass
    const PrefillPassPrice& pass = quote.passes[size_t(k)];
    if (budgets.device_bytes > 0) {
      const uint64_t spare = above(budgets.device_bytes, pass.held_vram_bytes);
      c.device_spare_bytes = spare_known ? std::min(c.device_spare_bytes, spare) : spare;
      spare_known = true;
      c.device_deficit_bytes = std::max(c.device_deficit_bytes, above(pass.held_vram_bytes, budgets.device_bytes));
    }
    if (!budgets.pinned_cap().holds(pass.pinned_peak_bytes)) {
      c.pinned_deficit_bytes = std::max(c.pinned_deficit_bytes, pass.pinned_peak_bytes - budgets.pinned_bytes);
    }
    if (budgets.ram_bytes > 0) {
      c.ram_deficit_bytes = std::max(c.ram_deficit_bytes, above(pass.private_ram_bytes, budgets.ram_bytes));
    }
  }
  return c;
}

bool better_measure(const CandidateMeasure& a, const CandidateMeasure& b) {
  if (!a.priced) return false;
  if (!b.priced) return true;
  return better_keys(a.keys, b.keys);
}

}  // namespace flyx::plan
