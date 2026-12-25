// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU unit tests for HostTierAllocator (Class 1) and DDR5 Bandwidth Conservation Roofline (Design B).
#include "core/interfaces/kv_indexer.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/host_tier_allocator.h"
#include "core/plan/residency_solver.h"
#include "core/plan/sort_value.h"
#include "core/plan/unified_planner.h"
#include "tests/common/check.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace flyx::plan;
using namespace flyx::interfaces;

void test_prefill_tier_priority_and_ring_selection() {
  PrefillTierRequest req;
  req.num_objects = 8;
  req.pull_ahead = 1;
  req.granule_bytes = 2ull << 20;
  req.base_pinned_bytes = 10ull << 20;
  // Total candidate bytes = 8 + 16 + 32 + 32 = 88 MiB; budget = 90 MiB -> base 10 + must_pin 8 + ring 32 (M=16)
  // leaves 40 MiB room: startup(16) + high-benefit 2(8) + 3(8) + one 8 MiB tie-breaker fit in Pinned, rest spill.
  req.pinned_budget = PinnedCap::of(84ull << 20);

  // 0: must_be_pinned (8 MiB)
  // 1: startup_critical (16 MiB)
  // 2..5: high pull_count / benefit density (8 MiB each, 32 MiB total)
  // 6..7: low pull_count (32 MiB each, 64 MiB total — should spill or cap ring cleanly)
  auto add = [&](int id, uint64_t mib, uint64_t mult, bool must, bool startup, int step) {
    HostTierCandidate c;
    c.id = id;
    c.logical_bytes = mib << 20;
    c.access_bytes_per_pass = c.logical_bytes * mult;
    c.pinned_benefit_ms = double(c.access_bytes_per_pass) / 20.0e6;
    c.must_be_pinned = must;
    c.startup_critical = startup;
    c.first_use_step = step;
    c.tie_key = id;
    req.candidates.push_back(c);
  };
  add(0, 8, 2, true, true, 0);
  add(1, 16, 1, false, true, 0);
  add(2, 8, 4, false, false, 4);
  add(3, 8, 4, false, false, 5);
  add(4, 8, 1, false, false, 6);
  add(5, 8, 1, false, false, 7);
  add(6, 16, 1, false, false, 8);
  add(7, 16, 1, false, false, 9);

  const PrefillTierResult res = HostTierAllocator::solve_prefill(req);
  CHECK(res.feasible);
  // Must-pin & startup-critical objects must stay in Pinned RAM!
  CHECK(res.is_pageable[0] == 0);
  CHECK(res.is_pageable[1] == 0);
  // High-benefit objects (2, 3: pull_count=4) must stay in Pinned before low-benefit objects (4, 5).
  CHECK(res.is_pageable[2] == 0);
  CHECK(res.is_pageable[3] == 0);
  // Total pinned (base + must_pin + ring + assigned_pinned) must stay <= budget.
  CHECK(req.base_pinned_bytes + (8ull << 20) + res.estimated_ring_bytes + res.pinned_assigned_bytes <=
        req.pinned_budget.bytes());
  CHECK(res.pageable_assigned_bytes > 0);
}

// A candidate no step pulls (an unread drafter part) gains nothing from pinned memory and is never staged: under a
// budget short of it it goes to pageable memory first, larger than every staged piece or not, and sizes no ring.
void test_unstaged_candidate_spills_first_without_a_ring() {
  PrefillTierRequest req;
  req.num_objects = 3;
  req.pull_ahead = 1;
  req.granule_bytes = 2ull << 20;
  req.base_pinned_bytes = 4ull << 20;
  auto cand = [](int id, uint64_t mib, bool staged) {
    HostTierCandidate c;
    c.id = id;
    c.logical_bytes = mib << 20;
    c.access_bytes_per_pass = staged ? c.logical_bytes : 0;
    c.pinned_benefit_ms = staged ? double(c.logical_bytes) / 20.0e6 : 0.0;
    c.first_use_step = staged ? id : INT_MAX;
    c.staged = staged;
    c.tie_key = id;
    return c;
  };
  req.candidates = {cand(0, 8, true), cand(1, 8, true), cand(2, 64, false)};
  req.pinned_budget = PinnedCap::of(20ull << 20);  // base 4 + both pulled weights 16: the unread 64 MiB does not fit
  const PrefillTierResult res = HostTierAllocator::solve_prefill(req);
  CHECK(res.feasible);
  CHECK(res.is_pageable[0] == 0 && res.is_pageable[1] == 0);
  CHECK(res.is_pageable[2] == 1);
  CHECK(res.estimated_ring_bytes == 0 && res.chosen_max_pageable_piece == 0);
  CHECK(res.pinned_assigned_bytes == (16ull << 20) && res.pageable_assigned_bytes == (64ull << 20));
  CHECK(!res.priority_order.empty() && res.priority_order.back() == 2);
}

// Densities are ms a byte, 1e-12 to 1e-8: far apart for the plan, close as numbers.  Neither split may spill an object
// while it pins a less dense one of the same size, nor depend on the order its candidates come in.
void test_close_densities_keep_the_densest_pinned() {
  constexpr int kObjects = 400;
  constexpr uint64_t kBytes = 4ull << 20;
  std::vector<HostTierCandidate> cands;
  for (int id = 0; id < kObjects; ++id) {
    HostTierCandidate c;
    c.id = id;
    c.logical_bytes = kBytes;
    c.access_bytes_per_pass = kBytes;
    c.pinned_benefit_ms = (1.0e-9 + 0.3e-12 * double((id * 149) % kObjects)) * double(kBytes);
    c.first_use_step = id % 7;
    c.tie_key = id;
    cands.push_back(c);
  }
  const auto density_of = [&](int id) { return (id * 149) % kObjects; };
  std::mt19937 rng(5);
  std::vector<uint8_t> decode_first, prefill_first;
  std::vector<int> order_first;
  for (int trial = 0; trial < 8; ++trial) {
    DecodeTierRequest dreq;
    dreq.num_objects = kObjects;
    dreq.candidates = cands;
    dreq.pinned_budget = PinnedCap::of(kBytes * kObjects / 2);
    const DecodeTierResult d = HostTierAllocator::solve_decode(dreq);
    CHECK(d.spilled_count == kObjects / 2);
    for (int id = 0; id < kObjects; ++id) CHECK((d.is_pageable[size_t(id)] == 0) == (density_of(id) >= kObjects / 2));

    PrefillTierRequest preq;
    preq.num_objects = kObjects;
    preq.candidates = cands;
    preq.pinned_budget = PinnedCap::of(kBytes * kObjects / 2);
    const PrefillTierResult p = HostTierAllocator::solve_prefill(preq);
    CHECK(p.feasible && p.priority_order.size() == size_t(kObjects));
    for (size_t i = 0; i < p.priority_order.size(); ++i)
      CHECK(density_of(p.priority_order[i]) == kObjects - 1 - int(i));

    if (trial == 0) {
      decode_first = d.is_pageable;
      prefill_first = p.is_pageable;
      order_first = p.priority_order;
    }
    CHECK(d.is_pageable == decode_first);
    CHECK(p.is_pageable == prefill_first && p.priority_order == order_first);
    for (size_t i = cands.size(); i > 1; --i) std::swap(cands[i - 1], cands[rng() % i]);
  }
}

// Objects one pass pulls equally often save the same a byte, whatever their size, but bytes x rate / bytes rounds
// differently for each: they still tie, and the larger goes first.
void test_rounding_does_not_break_a_density_tie() {
  PrefillTierRequest req;
  const double ms_per_byte = 1.0 / 12.1e6;
  double lowest = 1.0, highest = 0.0;
  for (int id = 0; id < 300; ++id) {
    HostTierCandidate c;
    c.id = id;
    c.logical_bytes = (1ull << 20) + uint64_t((id * 7919) % 300) * 4099;
    c.access_bytes_per_pass = c.logical_bytes;
    c.pinned_benefit_ms = double(c.access_bytes_per_pass) * ms_per_byte;
    c.first_use_step = id;
    c.tie_key = id;
    const double density = c.pinned_benefit_ms / double(c.logical_bytes);
    lowest = std::min(lowest, density);
    highest = std::max(highest, density);
    req.candidates.push_back(c);
  }
  CHECK(lowest < highest);  // the case is real: the quotients are not all one double
  req.num_objects = req.candidates.size();
  req.pinned_budget = PinnedCap::of(100ull << 20);
  const PrefillTierResult res = HostTierAllocator::solve_prefill(req);
  CHECK(res.feasible && res.priority_order.size() == req.candidates.size());
  for (size_t i = 1; i < res.priority_order.size(); ++i)
    CHECK(req.candidates[size_t(res.priority_order[i - 1])].logical_bytes >
          req.candidates[size_t(res.priority_order[i])].logical_bytes);
}

void test_sort_value() {
  const double inf = std::numeric_limits<double>::infinity();
  for (const double v : {1.0e-12, 3.7e-9, 0.004, 1.0, 5.0e8}) {
    CHECK(sort_value(v) == sort_value(std::nextafter(v, inf)));
    CHECK(sort_value(v) < sort_value(v * (1.0 + 1e-6)));
  }
  CHECK(sort_value(0.0) < sort_value(1.0e-12));
  CHECK(sort_value(std::numeric_limits<double>::quiet_NaN()) < sort_value(-1.0e30));
  CHECK(sort_value(1.0e30) < sort_value(inf));
}

void test_decode_granule_ledger_no_magic_ratios() {
  DecodeTierRequest req;
  req.num_objects = 32;
  req.granule_bytes = 2ull << 20;
  req.packed_boundary_granules_per_obj = 1;
  // 20 MiB non-candidate pinned KV + 100 MiB pinned budget = 80 MiB room for cold experts.
  req.non_candidate_pinned_bytes = 20ull << 20;
  req.pinned_budget = PinnedCap::of(100ull << 20);

  // 2 layers x 16 experts of 4.5 MiB each (72 MiB per layer, 144 MiB total > 80 MiB room).
  // With 2 MiB granule + 1 boundary granule: each isolated 4.5 MiB expert costs ceil(4.5/2)+1 = 4 granules = 8 MiB,
  // capped by each layer's total packed arena size (72 MiB).
  req.arena_group_max_bytes = {{0, 72ull << 20}, {1, 72ull << 20}};
  for (int layer = 0; layer < 2; ++layer) {
    for (int e = 0; e < 16; ++e) {
      HostTierCandidate c;
      c.id = layer * 16 + e;
      c.logical_bytes = (4ull << 20) + (512ull << 10);  // 4.5 MiB
      c.pinned_benefit_ms = double(32 - c.id);          // lower ids are hotter
      c.arena_group = layer;
      c.tie_key = e;
      req.candidates.push_back(c);
    }
  }

  const DecodeTierResult res = HostTierAllocator::solve_decode(req);
  CHECK(!res.all_fit_pinned);
  CHECK(res.accounted_pinned_bytes <= req.pinned_budget.bytes());
  CHECK(res.spilled_count > 0);
  // Layer 0 experts (hottest, ids 0..15) pack cleanly into 72 MiB (capped by arena_group_max_bytes!) and stay Pinned!
  for (int i = 0; i < 16; ++i) CHECK(res.is_pageable[size_t(i)] == 0);
  // Remaining 8 MiB accommodates exactly 1 expert of layer 1 (6 MiB aligned + 2 MiB boundary = 8 MiB), spilling 15!
  CHECK(res.is_pageable[16] == 0);
  for (int i = 17; i < 32; ++i) CHECK(res.is_pageable[size_t(i)] == 1);
  CHECK(res.accounted_pinned_bytes == req.pinned_budget.bytes());
}

// The decode layout takes the dense staging ring off its pinned limit before it places the cold copies.  A limit the
// ring fills is a limit with no room: every copy goes to pageable memory.  It never reads as no limit, which would keep
// every copy pinned past the budget.
void test_decode_ring_fills_the_pinned_limit() {
  const uint64_t ring = 2 * (280ull << 20);  // two slots of the largest streamed dense layer
  DecodeTierRequest req;
  req.num_objects = 8;
  for (int id = 0; id < 8; ++id) {
    HostTierCandidate c;
    c.id = id;
    c.logical_bytes = 64ull << 20;
    c.pinned_benefit_ms = double(8 - id);  // lower ids are hotter
    c.tie_key = id;
    req.candidates.push_back(c);
  }
  for (const uint64_t cap : {ring - uint64_t(2ull << 20), ring}) {
    req.pinned_budget = PinnedCap::of(cap).less(ring);
    CHECK(req.pinned_budget.capped() && req.pinned_budget.bytes() == 0);
    CHECK(req.pinned_budget.holds(0) && !req.pinned_budget.holds(1));
    const DecodeTierResult res = HostTierAllocator::solve_decode(req);
    CHECK(!res.all_fit_pinned && res.spilled_count == req.candidates.size() && res.accounted_pinned_bytes == 0);
  }
  // Room for two copies past the ring: the two hottest stay pinned.
  req.pinned_budget = PinnedCap::of(ring + (128ull << 20)).less(ring);
  const DecodeTierResult two = HostTierAllocator::solve_decode(req);
  CHECK(two.spilled_count == 6 && two.is_pageable[0] == 0 && two.is_pageable[1] == 0);
  // No limit stays no limit whatever the ring takes: every copy pinned.
  req.pinned_budget = PinnedCap::none().less(ring);
  CHECK(!req.pinned_budget.capped());
  const DecodeTierResult all = HostTierAllocator::solve_decode(req);
  CHECK(all.all_fit_pinned && all.spilled_count == 0);
}

void test_ddr5_conservation_roofline_in_price_walk_pass() {
  // Build a minimal 6-step streaming manifest (each step pulls a 64 MiB weight object).
  ResourceManifest m;
  for (int i = 0; i < 6; ++i) {
    ResourceObject o;
    o.name = "w" + std::to_string(i);
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, i};
    o.bytes = 64ull << 20;
    const int id = m.add_object(o);

    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "step" + std::to_string(i);
    st.visit = i;
    st.physical_layer = i;
    st.rows = 1024;
    StepUse u;
    u.object = id;
    u.slice = 0;
    u.bytes = o.bytes;
    u.access = Access::read;
    st.uses.push_back(u);
    m.steps.push_back(st);
  }

  HardwareSpeeds hs = HardwareSpeeds::conservative_defaults();
  hs.pcie_h2d_bytes_per_ms = 54.0e6;
  hs.pcie_d2h_bytes_per_ms = 54.0e6;
  hs.stage_bytes_per_ms = 24.0e6;
  hs.ddr_contention_curve = {
      {0, 30.0e6, 0.0},
      {2, 31.0e6, 45.0e6},  // sum = 76.0 GB/s
      {4, 17.0e6, 47.0e6},
  };
  CHECK(std::fabs(hs.effective_host_ddr_bytes_per_ms() - 76.0e6) < 1e3);

  PrefillStepSpeeds sp_noddr;
  sp_noddr.step_compute_ms.assign(6, 0.5);  // fast compute so H2D/stage overlap is exposed
  sp_noddr.pcie_h2d_bytes_per_ms = 54.0e6;
  sp_noddr.pcie_d2h_bytes_per_ms = 54.0e6;
  sp_noddr.stage_bytes_per_ms = 24.0e6;
  sp_noddr.host_ddr_bytes_per_ms = 0.0;

  PrefillStepSpeeds sp_ddr = sp_noddr;
  sp_ddr.host_ddr_bytes_per_ms = hs.effective_host_ddr_bytes_per_ms();

  WalkOptions wopt;
  wopt.held_granule_bytes = 2ull << 20;

  // Case 1: All pinned (p = 0) -> H2D alone (54 GB/s of DDR) stays under the 76 GB/s cap: pass_ms is unchanged.
  WalkPlan wp_pin;
  wp_pin.keep.assign(6, Keep::streamed);
  wp_pin.host_pageable.assign(6, 0);
  wp_pin.pull_ahead = 1;
  wp_pin.stage_ahead = 0;
  const WalkResult wr_pin = walk(m, wp_pin, wopt);
  CHECK(wr_pin.valid);
  const PassTiming pt_pin_0 = price_walk_pass(m, wp_pin, wr_pin, sp_noddr);
  const PassTiming pt_pin_1 = price_walk_pass(m, wp_pin, wr_pin, sp_ddr);
  CHECK(pt_pin_0.valid && pt_pin_1.valid);
  CHECK(std::fabs(pt_pin_0.pass_ms - pt_pin_1.pass_ms) < 1e-9);

  // Case 2: All pageable (p = 1) -> staging (2 x 24 = 48 GB/s of DDR) and H2D (54 GB/s) want 102 GB/s of the 76 GB/s
  // cap; max-min gives each lane 38 GB/s, so every pull that overlaps a stage runs at 38 GB/s instead of 54.
  WalkPlan wp_pg = wp_pin;
  wp_pg.host_pageable.assign(6, 1);
  wp_pg.stage_ahead = 1;
  const WalkResult wr_pg = walk(m, wp_pg, wopt);
  CHECK(wr_pg.valid);
  const PassTiming pt_pg_0 = price_walk_pass(m, wp_pg, wr_pg, sp_noddr);
  const PassTiming pt_pg_1 = price_walk_pass(m, wp_pg, wr_pg, sp_ddr);
  CHECK(pt_pg_0.valid && pt_pg_1.valid);
  CHECK(pt_pg_1.h2d_total_ms > pt_pg_0.h2d_total_ms * 1.3);
  CHECK(pt_pg_1.pass_ms >= pt_pg_0.pass_ms);

  // Derived estimate: maximum of one window's evidence, never a sum across windows.
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    HardwareSpeeds probe;  // all rates zero: no evidence
    CHECK(probe.effective_host_ddr_bytes_per_ms() == 0.0);

    // No curve: fast exclusive H2D (x1) beats the WC copies (stage x2 = 48, decode_copy x2 = 50).
    probe.pcie_h2d_bytes_per_ms = 90.0e6;
    probe.pcie_d2h_bytes_per_ms = 40.0e6;
    probe.stage_bytes_per_ms = 24.0e6;
    probe.decode_copy_bytes_per_ms = 25.0e6;
    CHECK(std::fabs(probe.effective_host_ddr_bytes_per_ms() - 90.0e6) < 1e3);
    // Weak curve (sum 30) must not mask the faster DMA evidence.
    probe.ddr_contention_curve = {{2, 10.0e6, 20.0e6}};
    CHECK(std::fabs(probe.effective_host_ddr_bytes_per_ms() - 90.0e6) < 1e3);
    // Reverse DMA direction: D2H alone at x1.
    probe.pcie_h2d_bytes_per_ms = 0.0;
    probe.pcie_d2h_bytes_per_ms = 95.0e6;
    CHECK(std::fabs(probe.effective_host_ddr_bytes_per_ms() - 95.0e6) < 1e3);
    // Reverse comparison: a stronger joint curve point (GPU+CPU within the point) beats both DMAs.
    probe.pcie_d2h_bytes_per_ms = 40.0e6;
    probe.ddr_contention_curve = {{2, 50.0e6, 50.0e6}, {4, 10.0e6, 10.0e6}};
    CHECK(std::fabs(probe.effective_host_ddr_bytes_per_ms() - 100.0e6) < 1e3);
    // WC payloads count x2 each, but stage and decode_copy windows are not summed (60, not 100+).
    probe.ddr_contention_curve.clear();
    probe.pcie_h2d_bytes_per_ms = 50.0e6;
    probe.pcie_d2h_bytes_per_ms = 0.0;
    probe.stage_bytes_per_ms = 30.0e6;
    probe.decode_copy_bytes_per_ms = 20.0e6;
    CHECK(std::fabs(probe.effective_host_ddr_bytes_per_ms() - 60.0e6) < 1e3);
    probe.stage_bytes_per_ms = 0.0;
    probe.decode_copy_bytes_per_ms = 45.0e6;
    CHECK(std::fabs(probe.effective_host_ddr_bytes_per_ms() - 90.0e6) < 1e3);
    // Invalid values (negative/NaN/inf, an overflowing curve point) are ignored; valid D2H wins.
    probe.stage_bytes_per_ms = nan;
    probe.decode_copy_bytes_per_ms = -5.0e6;
    probe.pcie_h2d_bytes_per_ms = inf;
    probe.pcie_d2h_bytes_per_ms = 33.0e6;
    probe.ddr_contention_curve = {{2, nan, 100.0e6}, {2, 20.0e6, -1.0}, {2, 1e308, 1e308}, {2, 15.0e6, 15.0e6}};
    CHECK(std::fabs(probe.effective_host_ddr_bytes_per_ms() - 33.0e6) < 1e3);
    // An overflowing WC candidate (stage x2) is ignored, not clamped into the estimate.
    probe.ddr_contention_curve.clear();
    probe.pcie_h2d_bytes_per_ms = 0.0;
    probe.stage_bytes_per_ms = 1e308;
    probe.decode_copy_bytes_per_ms = 0.0;
    CHECK(std::fabs(probe.effective_host_ddr_bytes_per_ms() - 33.0e6) < 1e3);
    // No valid evidence at all yields 0.
    probe.pcie_d2h_bytes_per_ms = -1.0;
    probe.stage_bytes_per_ms = inf;
    probe.decode_copy_bytes_per_ms = nan;
    CHECK(probe.effective_host_ddr_bytes_per_ms() == 0.0);
  }

  // Explicit-cap distinction: unlike the derived 76e6 above (which leaves the pinned-only lane unchanged),
  // a directly injected low cap strictly limits even that single lane and is never raised toward 54e6.
  {
    PrefillStepSpeeds sp_low = sp_noddr;
    sp_low.host_ddr_bytes_per_ms = 20.0e6;
    const PassTiming pt_low = price_walk_pass(m, wp_pin, wr_pin, sp_low);
    CHECK(pt_low.valid);
    CHECK(pt_low.h2d_total_ms > pt_pin_0.h2d_total_ms * 2.0);
    CHECK(pt_low.pass_ms > pt_pin_1.pass_ms);
  }
}

// The native grouped indexer (KvIndexerSpec::grouped_indexer: a fixed budget of whole groups, no low-bit copy) against
// the backend's own count for one row (CUDA indexed attention: min(visible / group, keep) * group + visible % group),
// its boundaries, invalid inputs (no saving claimed), overflow, the union and mean over rows against brute force, and
// the ratio family (pair_indexer, aggregate initialization) unchanged by the appended fields.
void test_native_grouped_indexer_spec() {
  auto cuda_count = [](int64_t visible, int64_t group, int64_t keep) {
    return std::min(visible / group, keep) * group + visible % group;
  };
  const KvIndexerSpec q = KvIndexerSpec::grouped_indexer(4, 2);
  CHECK(q.native && q.valid() && q.fixed_budget() && !q.has_low_bit_copy() && q.bits_per_elem == 0);
  CHECK(q.min_quality_ctx == 0 && q.block_tokens == 4 && q.keep_blocks == 2 && q.budget_tokens() == 8);
  for (int64_t ctx : {int64_t(-5), int64_t(0), int64_t(1), int64_t(7), int64_t(8), int64_t(9), int64_t(1) << 40})
    CHECK(q.expected_selected_tokens(ctx) == std::min<int64_t>(std::max<int64_t>(ctx, 0), 8));
  CHECK(q.sparse_from_tokens() == 12);  // (keep + 1) * group: CUDA kv_storage::qsa_sink
  for (int64_t v = 0; v <= 200; ++v) {
    CHECK(q.exact_read_tokens(v) == cuda_count(v, 4, 2));
    CHECK((q.exact_read_tokens(v) < v) == (v >= q.sparse_from_tokens()));
    CHECK(q.rows_read_tokens(v, 1) == q.exact_read_tokens(v));
  }
  CHECK(q.open_block_tokens(9) == 1 && q.open_block_tokens(12) == 0 && q.open_block_tokens(13) == 1 &&
        q.open_block_tokens(8) == 0);
  // The union of rows' reads: the last row's, plus at most budget + group - 1 a row before it, never past what it sees.
  CHECK(q.rows_read_tokens(200, 3) == 8 + 2 * 11);
  CHECK(q.rows_read_tokens(30, 16) == 30 && q.rows_read_tokens(12, 2) == 12);
  const int64_t huge = std::numeric_limits<int64_t>::max() / 2;
  CHECK(q.rows_read_tokens(huge, huge) == huge);  // saturates without overflow
  // The mean over consecutive rows, against brute force (rows below, across and past the dense prefix).
  for (int64_t first : {int64_t(0), int64_t(1), int64_t(7), int64_t(11), int64_t(12), int64_t(37), int64_t(100)}) {
    for (int64_t rows : {int64_t(1), int64_t(2), int64_t(5), int64_t(16), int64_t(37)}) {
      double sum = 0.0;
      for (int64_t r = 0; r < rows; ++r) sum += double(cuda_count(first + r, 4, 2));
      CHECK(std::abs(q.mean_read_tokens(first, rows) - sum / double(rows)) < 1e-9);
    }
  }
  CHECK(q.mean_read_tokens(5, 0) == 0.0);

  // Invalid inputs: no group or no kept group (or negative) make a spec that claims no saving.
  for (const KvIndexerSpec& bad : {KvIndexerSpec::grouped_indexer(0, 2), KvIndexerSpec::grouped_indexer(4, 0),
                                   KvIndexerSpec::grouped_indexer(-4, 2), KvIndexerSpec::grouped_indexer(4, -1)}) {
    CHECK(bad.native && !bad.valid() && bad.budget_tokens() == 0 && bad.sparse_from_tokens() == 0);
    for (int64_t v : {int64_t(-3), int64_t(0), int64_t(9), int64_t(4096)}) {
      CHECK(bad.expected_selected_tokens(v) == std::max<int64_t>(v, 0));
      CHECK(bad.exact_read_tokens(v) == std::max<int64_t>(v, 0) && bad.open_block_tokens(v) == 0);
      CHECK(bad.rows_read_tokens(v, 8) == std::max<int64_t>(v, 0));
    }
    CHECK(std::abs(bad.mean_read_tokens(10, 4) - 11.5) < 1e-12);  // the rows' own mean: every position
  }
  // From a description's group and token budget: whole groups only (as the backend binds it).
  CHECK(KvIndexerSpec::grouped_indexer_of_budget(4, 8).same_selection(q));
  for (const auto& [g, b] : {std::pair{4, 10}, std::pair{4, 2}, std::pair{0, 8}, std::pair{4, 0}, std::pair{-4, 8}})
    CHECK(!KvIndexerSpec::grouped_indexer_of_budget(g, b).valid());
  // Overflow: the largest ints multiply within int64 and every derived count stays in range.
  const int big = std::numeric_limits<int>::max();
  const KvIndexerSpec wide = KvIndexerSpec::grouped_indexer(big, big);
  CHECK(wide.valid() && wide.budget_tokens() == int64_t(big) * int64_t(big));
  CHECK(wide.expected_selected_tokens(std::numeric_limits<int64_t>::max()) == wide.budget_tokens());
  CHECK(wide.sparse_from_tokens() == wide.budget_tokens() + big);
  const int64_t most = std::numeric_limits<int64_t>::max();
  CHECK(wide.exact_read_tokens(most) == wide.budget_tokens() + most % big);  // kept groups + the open group
  CHECK(wide.rows_read_tokens(most, most) == most);
  // Same selection whatever the label; another keep or group is another selection.
  KvIndexerSpec renamed = q;
  renamed.name = "another label";
  CHECK(renamed.same_selection(q) && !KvIndexerSpec::grouped_indexer(4, 3).same_selection(q) &&
        !KvIndexerSpec::grouped_indexer(8, 1).same_selection(q));

  // The ratio family is untouched: pair_indexer and an aggregate of the fields before the appended ones.
  const KvIndexerSpec strata = KvIndexerSpec::pair_indexer("strata-2bit");
  CHECK(!strata.native && strata.keep_blocks == 0 && !strata.fixed_budget() && strata.has_low_bit_copy());
  CHECK(strata.valid() && strata.block_tokens == 2 && strata.select_denom == 16 && strata.select_least == 64 &&
        strata.select_most == 512 && strata.recent_tokens == 256 && strata.min_quality_ctx == 4096);
  CHECK(strata.expected_selected_tokens(4096) == 256);     // 2048 blocks / 16 = 128 -> 256 tokens
  CHECK(strata.expected_selected_tokens(100) == 100);      // 50 blocks: least 64, capped at the 50 there are
  CHECK(strata.expected_selected_tokens(1 << 20) == 1024);  // 524288 blocks / 16 = 32768, capped at 512 blocks
  CHECK(strata.open_block_tokens(4096) == 0 && strata.sparse_from_tokens() == 0);
  CHECK(strata.exact_read_tokens(4096) == 256 && strata.mean_read_tokens(4000, 97) == 256.0);
  const KvIndexerSpec agg{"quest", 2, 16, 8192, 16, 16, 64, 256, 0.08};
  CHECK(!agg.native && agg.keep_blocks == 0 && agg.valid() && agg.expected_selected_tokens(4096) == 256);
  CHECK(!agg.same_selection(strata) && !KvIndexerSpec{}.native && KvIndexerSpec{}.valid());
}

void test_m4_4_kv_indexer_spec_and_decode_host_spill_priority() {
  // Non-Strata mock indexer (Quest-like 16-token blocks, min_quality_ctx = 8192) proving core/plan/ has zero
  // Strata-specific assumptions and automatically spills indexed kv_exact to Pageable BEFORE any cold expert_group.
  KvIndexerSpec quest;
  quest.name = "quest-block16";
  quest.bits_per_elem = 2;
  quest.block_tokens = 16;
  quest.min_quality_ctx = 8192;
  quest.select_denom = 16;
  quest.select_least = 16;
  quest.select_most = 64;
  quest.recent_tokens = 256;
  quest.fixed_scan_overhead_ms = 0.08;

  // Verify generic expected_selected_tokens math on non-Strata block size.
  CHECK(quest.expected_selected_tokens(4096) == 16 * 16);   // 256 blocks / 16 = 16 -> 256 tokens
  CHECK(quest.expected_selected_tokens(65536) == 64 * 16);  // 4096 / 16 = 256 capped to 64 -> 1024 tokens

  // Build a synthetic 2-layer decode manifest with 2 global indexed visits (1024 MiB/plane = 4096 MiB KV total,
  // 256 MiB kv_draft each) and 16 expert_groups (64 MiB each = 1024 MiB total).
  auto build_mock_manifest = [](const ManifestRequest& mr) {
    ResourceManifest m;
    auto add_obj = [&](const char* name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part = 0,
                       uint32_t ef = 0, uint32_t ec = 0) {
      ResourceObject o;
      o.id = int(m.objects.size());
      o.name = name;
      o.kind = kind;
      o.owner = owner;
      o.part = part;
      o.bytes = bytes;
      o.persistent = (kind == ObjectKind::kv_exact || kind == ObjectKind::kv_draft);
      o.expert_first = ef;
      o.expert_count = ec;
      o.prior_heat = (kind == ObjectKind::expert_group) ? (1.0 / double(ef + 1)) : 0.0;
      m.objects.push_back(o);
      return o.id;
    };
    const uint64_t kv_plane = 1024ull << 20;
    const uint64_t draft_b = 256ull << 20;
    const uint64_t exp_b = 64ull << 20;
    for (int v = 0; v < 2; ++v) {
      const int kid = add_obj("kv_k", ObjectKind::kv_exact, {OwnerKind::visit, v}, kv_plane, 0);
      const int vid = add_obj("kv_v", ObjectKind::kv_exact, {OwnerKind::visit, v}, kv_plane, 1);
      const int did = mr.kv_draft ? add_obj("kv_idx", ObjectKind::kv_draft, {OwnerKind::visit, v}, draft_b, 0) : -1;
      ResourceStep st;
      st.name = "layer";
      st.rows = mr.rows;
      st.uses.push_back({kid, 0, kv_plane, Access::read_write, 1024, mr.kv_indexed ? (1ull << 20) : kv_plane, 0, 0});
      st.uses.push_back({vid, 0, kv_plane, Access::read_write, 1024, mr.kv_indexed ? (1ull << 20) : kv_plane, 0, 0});
      if (did >= 0 && mr.kv_indexed) st.uses.push_back({did, 0, draft_b, Access::read_write, 256, draft_b, 0, 0});
      for (uint32_t e = 0; e < 8; ++e) {
        const int eid = add_obj("exp", ObjectKind::expert_group, {OwnerKind::layer, v}, exp_b, int(e), e, 1);
        st.uses.push_back({eid, 0, exp_b, Access::read, 0, exp_b / 4, 0, 0});
      }
      m.steps.push_back(std::move(st));
    }
    return m;
  };

  HardwareSpeeds speeds = HardwareSpeeds::conservative_defaults();
  speeds.pcie_h2d_bytes_per_ms = 50.0e6;
  speeds.pcie_d2h_bytes_per_ms = 50.0e6;
  speeds.host_read_bytes_per_ms = 25.0e6;
  speeds.pcie_mapped_bytes_per_ms = 25.0e6;
  speeds.stage_bytes_per_ms = 18.0e6;
  speeds.decode_copy_bytes_per_ms = 22.0e6;
  speeds.gpu_hbm_bytes_per_ms = 800.0e6;
  speeds.gpu_compute_flops_per_ms = 200.0e9;

  UnifiedPlanner planner;
  PlanRequest preq;
  preq.speeds = &speeds;
  preq.build_manifest = build_mock_manifest;
  preq.work.rows = 1;
  preq.work.max_ctx = 1048576;
  preq.work.is_decode_round = true;
  preq.work.kv_format = flyx::kv_storage::KvFormat::fp8;
  preq.work.kv_draft = true;
  preq.work.kv_indexer = quest;
  preq.work.expert_group_size = 1;

  // Case A: Tight VRAM (1024 MiB) + Tight Pinned (1536 MiB) + Plenty RAM (8192 MiB) at active_ctx = 16384 >= 8192:
  // Exact (4096 MiB KV) cannot fit in 1024 MiB VRAM; Indexed (512 MiB draft + 512 MiB hot experts) fits VRAM cleanly,
  // and HostTierAllocator MUST spill 4096 MiB indexed kv_exact to HostTier::pageable FIRST while keeping 100% of
  // cold expert_groups (512 MiB) in Pinned RAM!
  preq.work.pos_begin = 16384;
  preq.state.budgets.device_bytes = 1024ull << 20;
  preq.state.budgets.pinned_bytes = 1536ull << 20;
  preq.state.budgets.ram_bytes = 8192ull << 20;
  const UnifiedPlan p_indexed = planner.plan(preq);
  CHECK(p_indexed.ok);
  CHECK(p_indexed.kv_indexed);

  ManifestRequest mreq_idx;
  mreq_idx.phase = ManifestPhase::decode;
  mreq_idx.order = ManifestOrder::pass_by_pass;
  mreq_idx.rows = 1;
  mreq_idx.pos_begin = 16384;
  mreq_idx.context = 1048576;
  mreq_idx.kv_draft = true;
  mreq_idx.kv_indexed = true;
  mreq_idx.kv_format = flyx::kv_storage::KvFormat::fp8;
  const ResourceManifest m_idx = build_mock_manifest(mreq_idx);
  int kv_vram = 0, kv_pageable = 0, cold_exp_pinned = 0, cold_exp_pageable = 0;
  for (const auto& o : m_idx.objects) {
    const size_t id = size_t(o.id);
    if (o.kind == ObjectKind::kv_exact) {
      if (p_indexed.walk_plan.keep[id] == Keep::resident) ++kv_vram;
      if (p_indexed.walk_plan.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE)) ++kv_pageable;
    } else if (o.kind == ObjectKind::expert_group && p_indexed.walk_plan.keep[id] == Keep::host_read) {
      if (p_indexed.walk_plan.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE)) ++cold_exp_pageable;
      else ++cold_exp_pinned;
    }
  }
  CHECK(kv_vram == 0);            // 0 VRAM wasted on kv_exact!
  CHECK(kv_pageable == 4);        // All 4 indexed K/V planes spilled to HostTier::pageable!
  CHECK(cold_exp_pinned > 0);     // Cold experts preserved in direct-PCIe Pinned RAM!
  CHECK(cold_exp_pageable == 0);  // ZERO cold experts spilled to Pageable!

  // Case B: Below quest.min_quality_ctx (pos=4096 < 8192) when Exact easily fits in VRAM (8192 MiB): Exact MUST win!
  preq.work.pos_begin = 4096;
  preq.state.budgets.device_bytes = 8192ull << 20;
  preq.state.budgets.pinned_bytes = 4096ull << 20;
  const UnifiedPlan p_exact = planner.plan(preq);
  CHECK(p_exact.ok);
  CHECK(!p_exact.kv_indexed);
}

// ---- In-place reads (Keep::host_read) on the host-to-device link and under the host DDR cap ----

constexpr double kMiB = double(1ull << 20);

bool near_ms(double a, double b, double tol = 1e-9) { return std::fabs(a - b) <= tol; }

bool same_timing(const PassTiming& a, const PassTiming& b) {
  bool same = a.valid == b.valid && a.total_ms == b.total_ms && a.pass_ms == b.pass_ms &&
              a.compute_total_ms == b.compute_total_ms && a.exposed_transfer_total_ms == b.exposed_transfer_total_ms &&
              a.startup_stall_ms == b.startup_stall_ms && a.h2d_total_ms == b.h2d_total_ms &&
              a.d2h_total_ms == b.d2h_total_ms && a.stage_total_ms == b.stage_total_ms &&
              a.stage_bytes_total == b.stage_bytes_total && a.steps.size() == b.steps.size();
  for (size_t s = 0; same && s < a.steps.size(); ++s) {
    const StepTiming& x = a.steps[s];
    const StepTiming& y = b.steps[s];
    same = x.compute_ms == y.compute_ms && x.comp_start_ms == y.comp_start_ms && x.comp_end_ms == y.comp_end_ms &&
           x.step_ms == y.step_ms && x.exposed_transfer_ms == y.exposed_transfer_ms && x.h2d_ms == y.h2d_ms &&
           x.d2h_ms == y.d2h_ms && x.stage_ms == y.stage_ms && x.pull_start_ms == y.pull_start_ms &&
           x.pull_end_ms == y.pull_end_ms && x.stage_start_ms == y.stage_start_ms && x.stage_end_ms == y.stage_end_ms &&
           x.wb_end_ms == y.wb_end_ms;
  }
  return same;
}

// One step per entry: `read` MiB of a pinned weight read in place (Keep::host_read), `pull` MiB of a pinned weight
// streamed in (pulled pull_ahead steps before), `kv` MiB of a persistent KV the step writes (D2H after it).
struct LinkStep {
  uint64_t read = 0;
  uint64_t pull = 0;
  uint64_t kv = 0;
};

struct LinkPass {
  ResourceManifest m;
  WalkPlan wp;
  WalkResult wr;
  PrefillStepSpeeds sp;
};

// H2D and D2H at `h2d` MiB/ms, in-place reads at `mapped` MiB/ms (0: the H2D rate), staging 3 MiB/ms, no DDR cap.
LinkPass link_pass(const std::vector<LinkStep>& steps, double kernel_ms, int pull_ahead, double h2d, double mapped) {
  LinkPass p;
  std::vector<Keep> keep;
  for (size_t s = 0; s < steps.size(); ++s) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L" + std::to_string(s);
    st.visit = int(s);
    st.physical_layer = int(s);
    st.rows = 512;
    auto add = [&](ObjectKind kind, uint64_t mib, int part, Keep how, bool written) {
      ResourceObject o;
      o.name = "o" + std::to_string(p.m.objects.size());
      o.kind = kind;
      o.owner = {kind == ObjectKind::kv_exact ? OwnerKind::visit : OwnerKind::layer, int(s)};  // K/V a plan pages
      o.part = part;
      o.bytes = mib << 20;
      o.persistent = written;
      const int id = p.m.add_object(o);
      keep.push_back(how);
      StepUse u;
      u.object = id;
      u.bytes = o.bytes;
      u.access = written ? Access::read_write : Access::read;
      if (written) u.write_bytes = o.bytes;
      st.uses.push_back(u);
    };
    if (steps[s].read) add(ObjectKind::dense_weights, steps[s].read, 0, Keep::host_read, false);
    if (steps[s].pull) add(ObjectKind::dense_weights, steps[s].pull, 1, Keep::streamed, false);
    if (steps[s].kv) add(ObjectKind::kv_exact, steps[s].kv, 0, Keep::streamed, true);
    p.m.steps.push_back(st);
  }
  p.wp = floor_plan(p.m);
  p.wp.keep = keep;
  p.wp.host_pageable.assign(p.m.objects.size(), 0);
  p.wp.pull_ahead = pull_ahead;
  p.wp.stage_ahead = 0;
  WalkOptions wo;
  wo.held_granule_bytes = 2ull << 20;
  p.wr = walk(p.m, p.wp, wo);
  p.sp.step_compute_ms.assign(steps.size(), kernel_ms);
  p.sp.pcie_h2d_bytes_per_ms = h2d * kMiB;
  p.sp.pcie_d2h_bytes_per_ms = h2d * kMiB;
  p.sp.stage_bytes_per_ms = 3.0 * kMiB;
  p.sp.pcie_mapped_bytes_per_ms = mapped * kMiB;
  return p;
}

PassTiming link_price(const LinkPass& p, double ddr_mib = 0.0, double mapped = -2.0) {
  PrefillStepSpeeds sp = p.sp;
  sp.host_ddr_bytes_per_ms = ddr_mib * kMiB;
  if (mapped != -2.0) sp.pcie_mapped_bytes_per_ms = mapped;
  return price_walk_pass(p.m, p.wp, p.wr, sp);
}

void test_host_read_shares_the_h2d_link_with_pulls() {
  // The reachable counterexample: step 0 reads 6 MiB in place while pull_for_next(0) pulls step 1's 6 MiB, over a
  // 6 MiB/ms link, 0.01 ms kernels. 12 MiB cross the link one way, so no pass beats 2 ms. The old price added the
  // read to compute at the full H2D rate beside the full-rate pull: 1.02 ms. Shared: 3 + 3 MiB/ms, both end at 2.0;
  // step 0's kernel follows its read (2.01), step 1 runs [2.01, 2.02].
  const LinkPass p = link_pass({{6, 0, 0}, {0, 6, 0}}, 0.01, 1, 6.0, 0.0);
  CHECK(p.wr.valid && p.wr.steps[0].host_read_bytes == (6ull << 20) && p.wr.steps[0].pull_for_next.size() == 1 &&
        p.wr.steps[0].pull_for_next[0].bytes == (6ull << 20));
  const PassTiming t = link_price(p);
  CHECK(t.valid);
  CHECK(t.pass_ms >= 12.0 / 6.0);
  CHECK(near_ms(t.pass_ms, 2.02) && near_ms(t.steps[0].pull_end_ms, 2.0) && near_ms(t.steps[0].compute_ms, 2.01) &&
        near_ms(t.steps[1].comp_start_ms, 2.01));
  CHECK(near_ms(t.h2d_total_ms, 2.0));  // the pull itself took 2 ms (not solo)
  const double old_price = 0.01 + 6.0 / 6.0 + 0.01;
  CHECK(t.pass_ms > old_price + 0.9);

  // A plan reading the object in place on the GPU prices the same; one handing it to the CPU is refused (the walk
  // counts its bytes in host_read_bytes, but the CPU reads host DDR, not the link).
  LinkPass gpu = p;
  gpu.wp.compute_target.assign(p.m.objects.size(), uint8_t(FLYX_RES_COMPUTE_GPU));
  gpu.wp.compute_target[0] = uint8_t(FLYX_RES_COMPUTE_GPU_HOST_READ);
  CHECK(same_timing(link_price(gpu), t));
  LinkPass cpu = gpu;
  cpu.wp.compute_target[0] = uint8_t(FLYX_RES_COMPUTE_CPU);
  const PassTiming refused = link_price(cpu);
  CHECK(!refused.valid && refused.error.find("CPU") != std::string::npos);
}

void test_host_read_uncontended_keeps_the_additive_price() {
  // Nothing else moves: compute + bytes / rate, bit-for-bit as before at the H2D rate, at the mapped rate when set.
  const LinkPass p = link_pass({{6, 0, 0}}, 0.5, 1, 6.0, 0.0);
  const PassTiming h2d = link_price(p);
  CHECK(h2d.valid && h2d.steps[0].compute_ms == 0.5 + double(6ull << 20) / (6.0 * kMiB) && h2d.pass_ms == 1.5);
  const PassTiming mapped = link_price(p, 0.0, 3.0 * kMiB);
  CHECK(mapped.valid && mapped.steps[0].compute_ms == 2.5 && mapped.pass_ms == 2.5);
  // A faster single-path mapped rate is used alone too (the link is the faster of the two rates).
  const PassTiming fast = link_price(p, 0.0, 12.0 * kMiB);
  CHECK(fast.valid && fast.pass_ms == 1.0);
  // Unmeasured, negative or non-finite mapped rates fall back to the H2D rate.
  for (const double bad : {0.0, -1.0, std::nan(""), HUGE_VAL}) CHECK(same_timing(link_price(p, 0.0, bad), h2d));
  // A cap above the read's own rate never binds.
  CHECK(same_timing(link_price(p, 7.0), h2d));
  CHECK(near_ms(link_price(p, 4.0).pass_ms, 0.5 + 1.5));  // a lone read under B=4 runs at 4 MiB/ms
}

void test_host_read_joins_a_running_pull() {
  // Crossing: step 0 (1 ms kernel) pulls step 2's 12 MiB at 6 MiB/ms (pull_ahead=2); step 1 reads 6 MiB in place at
  // its 2 MiB/ms single-path rate from 1.0 ms. The read keeps its own 2 MiB/ms and the pull takes the link's other
  // 4: it ends at 1 + 6/4 = 2.5; the read then has 3 MiB left at 2 MiB/ms and ends at 4.0, where step 1 ends and step 2
  // runs. Pass 4.0 >= 1 + 6/2 (the read alone) and >= 18 MiB / 6 (the link); the old price was 2.0.
  LinkPass p = link_pass({{0, 0, 0}, {6, 0, 0}, {0, 12, 0}}, 0.0, 2, 6.0, 2.0);
  p.sp.step_compute_ms[0] = 1.0;
  CHECK(p.wr.valid && p.wr.steps[0].pull_for_next.size() == 1 && p.wr.steps[1].host_read_bytes == (6ull << 20));
  const PassTiming t = link_price(p);
  CHECK(t.valid && near_ms(t.steps[0].pull_start_ms, 0.0) && near_ms(t.steps[0].pull_end_ms, 2.5) &&
        near_ms(t.steps[0].h2d_ms, 2.5));
  CHECK(near_ms(t.steps[1].comp_start_ms, 1.0) && near_ms(t.steps[1].compute_ms, 3.0) &&
        near_ms(t.steps[2].comp_start_ms, 4.0) && near_ms(t.pass_ms, 4.0));
  CHECK(t.pass_ms + 1e-9 >= 18.0 / 6.0);
}

void test_host_read_leaves_the_d2h_direction_alone() {
  // Step 0 writes a 6 MiB KV back (D2H [0.01, 1.01]); step 1 reads 6 MiB in place from 0.01. Opposite directions:
  // without a cap both keep 6 MiB/ms and the read is the additive price (step 1 ends 1.02). Under B=9 MiB/ms they
  // share DDR alone, 4.5 + 4.5 (on one link it would be 3 + 3): both end at 0.01 + 6/4.5.
  const LinkPass p = link_pass({{0, 0, 6}, {6, 0, 0}}, 0.01, 1, 6.0, 0.0);
  CHECK(p.wr.valid && p.wr.steps[0].d2h_after == (6ull << 20) && p.wr.steps[1].host_read_bytes == (6ull << 20));
  const PassTiming t = link_price(p);
  CHECK(t.valid && near_ms(t.steps[0].wb_end_ms, 1.01) && near_ms(t.steps[1].comp_start_ms, 0.01) &&
        t.steps[1].compute_ms == 0.01 + double(6ull << 20) / (6.0 * kMiB) && near_ms(t.pass_ms, 1.02));
  const PassTiming b9 = link_price(p, 9.0);
  const double end = 0.01 + 6.0 / 4.5;
  CHECK(b9.valid && near_ms(b9.steps[0].wb_end_ms, end) && near_ms(b9.steps[1].comp_end_ms, end + 0.01));
  CHECK(b9.pass_ms + 1e-9 >= (6.0 + 6.0) / 9.0);
}

void test_host_read_under_the_host_ddr_cap() {
  // The counterexample under B=4.8 MiB/ms: DDR binds before the link (2.4 + 2.4 < 6): both end at 2.5 -> 2.52.
  const LinkPass p = link_pass({{6, 0, 0}, {0, 6, 0}}, 0.01, 1, 6.0, 0.0);
  const PassTiming b48 = link_price(p, 4.8);
  CHECK(b48.valid && near_ms(b48.steps[0].pull_end_ms, 2.5) && near_ms(b48.pass_ms, 2.52));

  // Three flows at once (a hand-built walk: step 0 reads 6 MiB in place, pulls 6 MiB and stages 3 MiB; 0 ms kernels):
  //   B=10: the link fills first (read 3 + pull 3); the stage takes the 4 DDR MiB/ms left (2 MiB/ms payload) and ends
  //         at 1.5; read and pull end at 2.0 = 12 MiB / 6 (link bound), pass 2.0 >= (2 x 3 + 6 + 6) / 10.
  //   B=6:  DDR fills first, 2 each (stage 1 MiB/ms): everything ends at 3.0 = (2 x 3 + 6 + 6) / 6.
  ResourceManifest m;
  for (int i = 0; i < 3; ++i) {
    ResourceObject o;
    o.name = "w" + std::to_string(i);
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, i};
    o.bytes = 6ull << 20;
    m.add_object(o);
  }
  for (int s = 0; s < 2; ++s) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L" + std::to_string(s);
    st.visit = s;
    st.rows = 512;
    m.steps.push_back(st);
  }
  WalkPlan wp = floor_plan(m);
  wp.keep = {Keep::host_read, Keep::streamed, Keep::streamed};
  WalkResult wr;
  wr.valid = true;
  wr.steps.resize(2);
  wr.steps[0].host_read_bytes = 6ull << 20;
  wr.host_read_total = 6ull << 20;
  wr.steps[0].pull_for_next = {Piece{1, 0, 6ull << 20, 0}};
  wr.steps[0].stage = {Piece{2, 0, 3ull << 20, 0}};
  PrefillStepSpeeds sp;
  sp.step_compute_ms.assign(2, 0.0);
  sp.pcie_h2d_bytes_per_ms = 6.0 * kMiB;
  sp.pcie_d2h_bytes_per_ms = 6.0 * kMiB;
  sp.stage_bytes_per_ms = 3.0 * kMiB;
  sp.host_ddr_bytes_per_ms = 10.0 * kMiB;
  const PassTiming b10 = price_walk_pass(m, wp, wr, sp);
  CHECK(b10.valid && near_ms(b10.steps[0].stage_end_ms, 1.5) && near_ms(b10.steps[0].stage_ms, 1.5) &&
        near_ms(b10.steps[0].pull_end_ms, 2.0) && near_ms(b10.steps[0].compute_ms, 2.0) && near_ms(b10.pass_ms, 2.0));
  sp.host_ddr_bytes_per_ms = 6.0 * kMiB;
  const PassTiming b6 = price_walk_pass(m, wp, wr, sp);
  CHECK(b6.valid && near_ms(b6.steps[0].stage_end_ms, 3.0) && near_ms(b6.steps[0].pull_end_ms, 3.0) &&
        near_ms(b6.steps[0].compute_ms, 3.0) && near_ms(b6.pass_ms, 3.0));
  // Without a cap: the stage runs alone at 3 MiB/ms (1.0); the link still splits 3 + 3 (2.0).
  sp.host_ddr_bytes_per_ms = 0.0;
  const PassTiming off = price_walk_pass(m, wp, wr, sp);
  CHECK(off.valid && near_ms(off.steps[0].stage_end_ms, 1.0) && near_ms(off.pass_ms, 2.0));
}

void test_host_read_non_finite_and_causality() {
  // A non-finite kernel time propagates without stalling the lanes: the read and the pull still end at 2.0.
  LinkPass p = link_pass({{6, 0, 0}, {0, 6, 0}}, 0.01, 1, 6.0, 0.0);
  p.sp.step_compute_ms[0] = HUGE_VAL;
  const PassTiming inf0 = link_price(p);
  CHECK(inf0.valid && std::isinf(inf0.pass_ms) && near_ms(inf0.steps[0].pull_end_ms, 2.0));
  // ... and a read issued at an infinite compute start ends there.
  LinkPass q = link_pass({{0, 0, 0}, {6, 0, 0}}, 0.01, 1, 6.0, 0.0);
  q.sp.step_compute_ms[0] = HUGE_VAL;
  const PassTiming inf1 = link_price(q, 9.0);
  CHECK(inf1.valid && std::isinf(inf1.pass_ms) && std::isinf(inf1.steps[1].comp_end_ms));

  // Seeded random walks mixing in-place reads, pinned and pageable pulls and written KV, with and without a cap:
  // events stay causal, every read takes at least bytes / its own rate, and no pass beats the link or DDR bound.
  std::mt19937_64 rng(0x6d61707065642dULL);
  auto pick = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
  auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
  int priced = 0;
  int bad_causal = 0;
  int bad_read = 0;
  int bad_link = 0;
  int bad_ddr = 0;
  int with_reads = 0;
  for (int c = 0; c < 400; ++c) {
    ResourceManifest m;
    const int n_obj = pick(1, 16);
    const int n_steps = pick(1, 24);
    for (int i = 0; i < n_obj; ++i) {
      ResourceObject o;
      o.kind = pick(0, 4) == 0 ? ObjectKind::kv_exact : ObjectKind::dense_weights;
      o.name = "o" + std::to_string(i);
      o.owner = {OwnerKind::layer, i};
      o.bytes = uint64_t(pick(1, 16)) << 20;
      o.persistent = o.kind == ObjectKind::kv_exact;
      m.add_object(o);
    }
    for (int s = 0; s < n_steps; ++s) {
      ResourceStep st;
      st.kind = StepKind::layer;
      st.name = "s" + std::to_string(s);
      st.visit = s;
      st.rows = 512;
      std::vector<int> used;
      for (int u = pick(0, 3); u > 0; --u) {
        const int id = pick(0, n_obj - 1);
        if (std::find(used.begin(), used.end(), id) != used.end()) continue;
        used.push_back(id);
        StepUse use;
        use.object = id;
        use.bytes = m.objects[size_t(id)].bytes;
        const bool kv = m.objects[size_t(id)].kind == ObjectKind::kv_exact;
        use.access = kv ? Access::read_write : Access::read;
        if (kv) use.write_bytes = use.bytes;
        st.uses.push_back(use);
      }
      m.steps.push_back(st);
    }
    WalkPlan wp = floor_plan(m);
    wp.host_pageable.assign(m.objects.size(), 0);
    for (size_t i = 0; i < m.objects.size(); ++i) {
      const int r = pick(0, 9);
      const bool kv = m.objects[i].kind == ObjectKind::kv_exact;
      if (r == 0) {
        wp.keep[i] = Keep::resident;
      } else if (r <= 3 && !kv) {
        wp.keep[i] = Keep::host_read;
      } else {
        wp.host_pageable[i] = pick(0, 2) == 0 ? 1 : 0;
      }
    }
    wp.pull_ahead = pick(1, 3);
    wp.stage_ahead = pick(0, 3);
    const WalkResult wr = walk(m, wp, {});
    if (!wr.valid) continue;
    PrefillStepSpeeds sp;
    sp.step_compute_ms.resize(size_t(n_steps));
    for (double& ms : sp.step_compute_ms) ms = pick(0, 4) == 0 ? 0.0 : uni(0.0, 3.0);
    sp.pcie_h2d_bytes_per_ms = uni(1.0, 30.0) * kMiB;
    sp.pcie_d2h_bytes_per_ms = uni(1.0, 30.0) * kMiB;
    sp.stage_bytes_per_ms = uni(0.5, 20.0) * kMiB;
    sp.pcie_mapped_bytes_per_ms = pick(0, 2) == 0 ? 0.0 : uni(1.0, 30.0) * kMiB;
    const double r_h2d = sp.pcie_h2d_bytes_per_ms;
    const double r_map = sp.pcie_mapped_bytes_per_ms > 0.0 ? sp.pcie_mapped_bytes_per_ms : r_h2d;
    const double link = std::max(r_h2d, r_map);
    double stage_b = 0.0, h2d_b = 0.0, d2h_b = 0.0;
    for (const Piece& x : wr.stage_before_first) stage_b += double(x.bytes);
    for (const Piece& x : wr.pull_before_first) h2d_b += double(x.bytes);
    for (const StepWalk& sw : wr.steps) {
      for (const Piece& x : sw.stage) stage_b += double(x.bytes);
      for (const Piece& x : sw.pull_for_next) h2d_b += double(x.bytes);
      d2h_b += double(sw.d2h_after);
    }
    const double read_b = double(wr.host_read_total);
    if (read_b > 0.0) ++with_reads;
    for (const double f : {0.0, 0.3, 0.7, 1.5}) {
      const double cap = f * (2.0 * sp.stage_bytes_per_ms + std::max(link, sp.pcie_d2h_bytes_per_ms));
      sp.host_ddr_bytes_per_ms = cap;
      const PassTiming t = price_walk_pass(m, wp, wr, sp);
      if (!t.valid) continue;
      ++priced;
      const double eps = 1e-9 * std::max(1.0, t.pass_ms);
      double prev_end = 0.0;
      for (size_t s = 0; s < t.steps.size(); ++s) {
        const StepTiming& st = t.steps[s];
        if (st.comp_start_ms + eps < prev_end || st.comp_end_ms + eps < st.comp_start_ms ||
            st.pull_start_ms + eps < st.comp_start_ms || st.pull_end_ms + eps < st.pull_start_ms ||
            st.wb_end_ms + eps < st.comp_end_ms) {
          ++bad_causal;
        }
        prev_end = st.comp_end_ms;
        const double own = std::max(0.0, sp.step_compute_ms[s]) +
                           double(wr.steps[s].host_read_bytes) / (cap > 0.0 ? std::min(r_map, cap) : r_map);
        if (st.compute_ms + eps < own) ++bad_read;
      }
      if (t.pass_ms + eps < (h2d_b + read_b) / link) ++bad_link;
      if (cap > 0.0 && t.pass_ms + eps < (2.0 * stage_b + h2d_b + d2h_b + read_b) / cap) ++bad_ddr;
    }
  }
  CHECK(priced > 600 && with_reads > 100);
  CHECK(bad_causal == 0 && bad_read == 0 && bad_link == 0 && bad_ddr == 0);
  if (bad_causal || bad_read || bad_link || bad_ddr) {
    std::fprintf(stderr, "host_read bounds: priced=%d causal=%d read=%d link=%d ddr=%d\n", priced, bad_causal,
                 bad_read, bad_link, bad_ddr);
  }
}

void test_no_host_read_ignores_the_mapped_rate() {
  // R2 passes without in-place reads: the mapped rate (and the link it widens) changes nothing, capped or not.
  const LinkPass p = link_pass({{0, 3, 0}, {0, 6, 6}, {0, 0, 0}, {0, 6, 0}}, 0.01, 1, 6.0, 0.0);
  CHECK(p.wr.valid && p.wr.host_read_total == 0);
  for (const double cap : {0.0, 4.0, 9.0}) {
    const PassTiming base = link_price(p, cap);
    CHECK(base.valid);
    for (const double mapped : {1.0 * kMiB, 60.0 * kMiB, std::nan("")}) CHECK(same_timing(link_price(p, cap, mapped), base));
  }
}

void test_mapped_rate_has_one_source() {
  // price_host_read_ms, mapped_read_bytes_per_ms and build_step_speeds_from_hardware read one canonical rate:
  // host_read_bytes_per_ms, else pcie_mapped_bytes_per_ms, else 0.95 * pcie_h2d_bytes_per_ms (unmeasured fallback).
  HardwareSpeeds hs = HardwareSpeeds::conservative_defaults();
  hs.pcie_h2d_bytes_per_ms = 40.0e6;
  hs.pcie_mapped_bytes_per_ms = 0.0;
  hs.host_read_bytes_per_ms = 0.0;
  CHECK(hs.mapped_read_bytes_per_ms() == 38.0e6);
  hs.pcie_mapped_bytes_per_ms = 25.0e6;
  CHECK(hs.mapped_read_bytes_per_ms() == 25.0e6);
  CHECK(hs.price_host_read_ms(50'000'000) == 50'000'000.0 / 25.0e6);
  hs.host_read_bytes_per_ms = 30.0e6;
  CHECK(hs.mapped_read_bytes_per_ms() == 30.0e6);
  CHECK(hs.price_host_read_ms(60'000'000) == 60'000'000.0 / 30.0e6);

  ResourceManifest m;
  ResourceObject o;
  o.name = "w";
  o.kind = ObjectKind::dense_weights;
  o.owner = {OwnerKind::layer, 0};
  o.bytes = 1ull << 20;
  const int id = m.add_object(o);
  ResourceStep st;
  st.kind = StepKind::layer;
  st.name = "L0";
  st.rows = 16;
  StepUse u;
  u.object = id;
  u.bytes = o.bytes;
  st.uses.push_back(u);
  m.steps.push_back(st);
  PrefillStepSpeeds sp;
  CHECK(build_step_speeds_from_hardware(m, hs, {}, &sp));
  CHECK(sp.pcie_mapped_bytes_per_ms == 30.0e6 && sp.pcie_h2d_bytes_per_ms == 40.0e6);
  hs.pcie_mapped_bytes_per_ms = 0.0;
  hs.host_read_bytes_per_ms = 0.0;
  CHECK(build_step_speeds_from_hardware(m, hs, {}, &sp) && sp.pcie_mapped_bytes_per_ms == 38.0e6);
}

void test_stage_waits_for_prior_write_back_of_same_object() {
  // StepExecutor's staging path snapshots pageable host bytes only after sync_and_commit_wb_for has waited for
  // every already-enqueued write-back of the same object (object equality, not range intersection; the host
  // bounce commit after the D2H has no independent measured rate and stays unmodelled, so wb_end is a lower
  // bound for the stage start). Hand-built walks price that edge directly: a 12 MiB pull issued at step 0
  // ([0, 2] at 6 MiB/ms) queues step 0's 6 MiB write-back behind it ([2, 3]), while later stages issue at
  // 2.01 ms, before the write-back lands. Rates are 6 MiB/ms on every lane, kernels 0.01 ms, pull_ahead 1.
  struct HandPass {
    ResourceManifest m;
    WalkPlan wp;
    WalkResult wr;
    PrefillStepSpeeds sp;
  };
  auto hand_pass = [&](const std::vector<StepWalk>& steps_walk, double ddr_mib_per_ms) {
    HandPass p;
    for (int i = 0; i < 2; ++i) {
      ResourceObject o;
      o.name = "o" + std::to_string(i);
      o.kind = ObjectKind::dense_weights;
      o.owner = {OwnerKind::layer, i};
      o.bytes = 12ull << 20;
      p.m.add_object(o);
    }
    for (size_t s = 0; s < steps_walk.size(); ++s) {
      ResourceStep st;
      st.kind = StepKind::layer;
      st.name = "L" + std::to_string(s);
      st.visit = int(s);
      st.rows = 512;
      p.m.steps.push_back(st);
    }
    p.wp.keep.assign(2, Keep::streamed);
    p.wp.host_pageable.assign(2, 1);
    p.wp.pull_ahead = 1;
    p.wp.stage_ahead = 1;
    p.wr.valid = true;
    p.wr.steps = steps_walk;
    p.sp.step_compute_ms.assign(steps_walk.size(), 0.01);
    p.sp.pcie_h2d_bytes_per_ms = 6.0 * kMiB;
    p.sp.pcie_d2h_bytes_per_ms = 6.0 * kMiB;
    p.sp.stage_bytes_per_ms = 6.0 * kMiB;
    p.sp.host_ddr_bytes_per_ms = ddr_mib_per_ms * kMiB;
    return p;
  };
  auto price = [&](const HandPass& p) { return price_walk_pass(p.m, p.wp, p.wr, p.sp); };
  const uint64_t mib = 1ull << 20;
  auto piece = [&](int object, uint64_t bytes_mib, uint64_t offset_mib) {
    return Piece{object, 0, bytes_mib * mib, offset_mib * mib};
  };

  // Main case: stage(0) is issued at begin_step(0), before wb(0) exists, so it is not gated on wb(0) (no
  // cycle); stage(1) stages the other object and starts at 2.0 < wb_end(0) = 3.0; stage(2) re-stages object
  // 0 and must not start before wb(0) ends, although issued at 2.01 with the stage lane free from 2.5.
  auto main_steps = [&]() {
    std::vector<StepWalk> steps(3);
    steps[0].stage = {piece(0, 3, 0)};
    steps[0].pull_for_next = {piece(1, 12, 0)};
    steps[0].write_back = {piece(0, 6, 0)};
    steps[0].d2h_after = 6 * mib;
    steps[1].stage = {piece(1, 3, 0)};
    steps[2].stage = {piece(0, 6, 0)};
    return steps;
  };
  const HandPass main_pass = hand_pass(main_steps(), 0.0);
  const PassTiming t = price(main_pass);
  CHECK(t.valid && near_ms(t.steps[0].stage_start_ms, 0.0) && near_ms(t.steps[0].pull_end_ms, 2.0) &&
        near_ms(t.steps[0].wb_end_ms, 3.0));
  CHECK(near_ms(t.steps[1].stage_start_ms, 2.0) && t.steps[1].stage_start_ms < t.steps[0].wb_end_ms);
  CHECK(t.steps[2].stage_start_ms + 1e-9 >= t.steps[0].wb_end_ms && near_ms(t.steps[2].stage_start_ms, 3.0) &&
        near_ms(t.steps[2].stage_end_ms, 4.0));
  // Busy bytes/times are unchanged by the edge: only the snapshot start moves.
  CHECK(t.stage_bytes_total == 12 * mib && near_ms(t.stage_total_ms, 2.0) && near_ms(t.h2d_total_ms, 2.0) &&
        near_ms(t.d2h_total_ms, 1.0));

  // Partial ranges of the same object still wait (the backend commits per object, not per range): a stage
  // overlapping only part of the write-back, a stage disjoint from it, and a stage contained inside it.
  auto reload_steps = [&](const Piece& wb, const Piece& stage_piece) {
    std::vector<StepWalk> steps(3);
    steps[0].pull_for_next = {piece(1, 12, 0)};
    steps[0].write_back = {wb};
    steps[0].d2h_after = wb.bytes;
    steps[2].stage = {stage_piece};
    return steps;
  };
  const PassTiming overlap = price(hand_pass(reload_steps(piece(0, 6, 3), piece(0, 6, 0)), 0.0));
  CHECK(overlap.valid && near_ms(overlap.steps[0].wb_end_ms, 3.0) &&
        overlap.steps[2].stage_start_ms + 1e-9 >= overlap.steps[0].wb_end_ms &&
        near_ms(overlap.steps[2].stage_start_ms, 3.0) && near_ms(overlap.steps[2].stage_end_ms, 4.0));
  const PassTiming disjoint = price(hand_pass(reload_steps(piece(0, 6, 0), piece(0, 6, 6)), 0.0));
  CHECK(disjoint.valid && disjoint.steps[2].stage_start_ms + 1e-9 >= disjoint.steps[0].wb_end_ms &&
        near_ms(disjoint.steps[2].stage_start_ms, 3.0));
  const PassTiming contained = price(hand_pass(reload_steps(piece(0, 6, 0), piece(0, 2, 2)), 0.0));
  CHECK(contained.valid && contained.steps[2].stage_start_ms + 1e-9 >= contained.steps[0].wb_end_ms &&
        near_ms(contained.steps[2].stage_start_ms, 3.0) && near_ms(contained.steps[2].stage_end_ms, 3.0 + 2.0 / 6.0));

  // Two stage pieces of the same object in one step both wait on the one write-back job.
  std::vector<StepWalk> multi_steps(3);
  multi_steps[0].pull_for_next = {piece(1, 12, 0)};
  multi_steps[0].write_back = {piece(0, 6, 0)};
  multi_steps[0].d2h_after = 6 * mib;
  multi_steps[2].stage = {piece(0, 3, 0), piece(0, 3, 3)};
  const PassTiming multi = price(hand_pass(multi_steps, 0.0));
  CHECK(multi.valid && near_ms(multi.steps[2].stage_start_ms, 3.0) && near_ms(multi.steps[2].stage_end_ms, 4.0) &&
        near_ms(multi.steps[2].stage_ms, 1.0));

  // Zero controls: a zero-byte write-back records no dependency and a zero-byte stage snapshots nothing, so
  // both start at their issue time (2.01) instead of waiting for a write-back.
  const PassTiming zero_wb = price(hand_pass(reload_steps(piece(0, 0, 0), piece(0, 6, 0)), 0.0));
  CHECK(zero_wb.valid && near_ms(zero_wb.steps[2].stage_start_ms, 2.01) && zero_wb.steps[2].stage_start_ms < 3.0);
  const PassTiming zero_stage = price(hand_pass(reload_steps(piece(0, 6, 0), piece(0, 0, 0)), 0.0));
  CHECK(zero_stage.valid && near_ms(zero_stage.steps[2].stage_start_ms, 2.01) && zero_stage.steps[2].stage_ms == 0.0 &&
        zero_stage.stage_bytes_total == 0);

  // Under a DDR cap (9 MiB/ms) the edge still holds and no byte is created or lost: the same 12 MiB stages,
  // and the pass covers all 42 MiB of DDR traffic (2 x stage + H2D + D2H).
  const PassTiming capped = price(hand_pass(main_steps(), 9.0));
  CHECK(capped.valid && capped.stage_bytes_total == t.stage_bytes_total &&
        capped.steps[2].stage_start_ms + 1e-9 >= capped.steps[0].wb_end_ms);
  CHECK(capped.pass_ms + 1e-9 >= 42.0 / 9.0);
  CHECK(capped.stage_total_ms + 1e-9 >= 24.0 / 9.0);
}

// ---- A decode plan's pageable expert stage (core/plan/pageable_stage.h) ----

// Two MoE layers of `experts` groups of `group_mib` MiB each (layer 1's groups half the size) and a small resident
// K/V per layer, one decode row a round.
ResourceManifest stage_manifest(const ManifestRequest& mr, int experts = 8, uint64_t group_mib = 64) {
  ResourceManifest m;
  m.visits = 2;
  for (int l = 0; l < 2; ++l) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L" + std::to_string(l);
    st.visit = l;
    st.physical_layer = l;
    st.rows = std::max(mr.rows, 1);
    ResourceObject kv;
    kv.name = "kv";
    kv.kind = ObjectKind::kv_exact;
    kv.owner = {OwnerKind::visit, l};
    kv.bytes = 4ull << 20;
    kv.persistent = true;
    const int kid = m.add_object(kv);
    st.uses.push_back({kid, 0, kv.bytes, Access::read_write, 1024, kv.bytes, 0, 0});
    const uint64_t gb = (l == 0 ? group_mib : group_mib / 2) << 20;
    for (int e = 0; e < experts; ++e) {
      ResourceObject o;
      o.name = "exp";
      o.kind = ObjectKind::expert_group;
      o.owner = {OwnerKind::layer, l};
      o.part = e;
      o.bytes = gb;
      o.expert_first = uint32_t(e);
      o.expert_count = 1;
      o.prior_heat = 1.0 / double(e + 1);
      const int eid = m.add_object(o);
      st.uses.push_back({eid, 0, gb, Access::read, 0, gb / 4, 0, 0});
    }
    m.steps.push_back(std::move(st));
  }
  return m;
}

// What the stage holds for `wp`, counted here from its parts: per layer, the min(pairs, groups) largest pageable
// host_read groups, 256-aligned; the largest layer's.
uint64_t stage_by_hand(const ResourceManifest& m, const WalkPlan& wp, int64_t pairs, int* most_groups = nullptr) {
  uint64_t most = 0;
  int groups_most = 0;
  for (int l = 0; l < 2; ++l) {
    std::vector<uint64_t> slabs;
    for (const auto& o : m.objects) {
      const size_t id = size_t(o.id);
      if (o.kind != ObjectKind::expert_group || o.owner.index != l || wp.keep[id] != Keep::host_read) continue;
      const bool pg = id < wp.host_tier.size() ? wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE)
                                               : (id < wp.host_pageable.size() && wp.host_pageable[id] != 0);
      if (pg) slabs.push_back((o.bytes + 255) / 256 * 256);
    }
    groups_most = std::max(groups_most, int(slabs.size()));
    std::sort(slabs.begin(), slabs.end(), std::greater<uint64_t>());
    const size_t take = pairs < 0 ? slabs.size() : std::min(slabs.size(), size_t(pairs));
    uint64_t sum = 0;
    for (size_t i = 0; i < take; ++i) sum += slabs[i];
    most = std::max(most, sum);
  }
  if (most_groups) *most_groups = groups_most;
  return most;
}

void test_decode_pageable_expert_stage() {
  namespace ps = flyx::interfaces::pageable_stage;
  // The bound alone: the largest min(pairs, groups) slabs, each 256-aligned; unknown width takes every group; none
  // for no pairs.
  CHECK(ps::bound({100, 1000, 300}, 2) == 1024 + 512);
  CHECK(ps::bound({100, 1000, 300}, 9) == 1024 + 512 + 256);
  CHECK(ps::bound({100, 1000, 300}, -1) == 1024 + 512 + 256);
  CHECK(ps::bound({100, 1000, 300}, 0) == 0);
  CHECK(ps::bound({}, 4) == 0);
  CHECK(ps::round_pairs(4, 8) == 32 && ps::round_pairs(0, 8) == 0 && ps::round_pairs(4, 0) == 0);
  CHECK(ps::bound({UINT64_MAX - 10, UINT64_MAX - 10}, 2) == UINT64_MAX);  // saturates

  // A hand walk plan: layer 0's groups 0..5 pageable host_read (6 x 64 MiB), 6 pinned host_read, 7 resident; layer
  // 1's groups 0..1 pageable (2 x 32 MiB).  The stage is one layer's at a time: the largest, never the sum.
  ManifestRequest mr;
  mr.phase = ManifestPhase::decode;
  mr.rows = 1;
  const ResourceManifest m = stage_manifest(mr, 8, 64);
  WalkPlan wp = floor_plan(m);
  wp.host_pageable.assign(m.objects.size(), 0);
  for (const auto& o : m.objects) {
    if (o.kind != ObjectKind::expert_group) {
      wp.keep[size_t(o.id)] = Keep::resident;
      continue;
    }
    const int e = o.part;
    const bool pageable = o.owner.index == 0 ? e < 6 : e < 2;
    wp.keep[size_t(o.id)] = (o.owner.index == 0 && e == 7) ? Keep::resident : Keep::host_read;
    wp.host_pageable[size_t(o.id)] = pageable ? 1 : 0;
  }
  const uint64_t g64 = 64ull << 20, g32 = 32ull << 20;
  PageableStageRounds r;
  r.round_rows = 2;
  r.top_k_by_layer = {{0, 2}, {1, 2}};
  CHECK(decode_pageable_stage_bytes(m, wp, r) == 4 * g64);  // 2 rows x top_k 2: 4 of layer 0's 6
  r.round_rows = 1;
  CHECK(decode_pageable_stage_bytes(m, wp, r) == 2 * g64);
  r.round_rows = 16;
  CHECK(decode_pageable_stage_bytes(m, wp, r) == 6 * g64);  // every pageable group, not the pinned or resident ones
  r.round_rows = 2;
  r.top_k_by_layer = {{1, 2}};  // layer 0's top_k unknown: all its pageable groups
  CHECK(decode_pageable_stage_bytes(m, wp, r) == 6 * g64);
  r.round_rows = 0;
  CHECK(decode_pageable_stage_bytes(m, wp, r) == 0);  // no round priced
  r = PageableStageRounds{2, {{0, 2}, {1, 2}}};
  // host_tier wins over the host_pageable flag where the plan has one (flatten_resource_plan's rule).
  WalkPlan tiered = wp;
  tiered.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_PINNED));
  for (const auto& o : m.objects)
    if (o.kind == ObjectKind::expert_group && o.owner.index == 1 && o.part < 4)
      tiered.host_tier[size_t(o.id)] = int8_t(FLYX_RES_HOST_PAGEABLE);
  CHECK(decode_pageable_stage_bytes(m, tiered, r) == 4 * g32);  // layer 0 pinned by its tier, layer 1's 4 pageable

  // Admission: the walk's pool and the stage beside it, against the device budget, positive and negative.
  WalkOptions wo;
  wo.held_granule_bytes = 2ull << 20;
  WalkResult wr = walk(m, wp, wo);
  CHECK(wr.valid && wr.pageable_stage_bytes == 0);  // walk() never sets it
  const uint64_t pool = walk_device_need(wr);
  wr.pageable_stage_bytes = decode_pageable_stage_bytes(m, wp, r);
  CHECK(walk_device_need(wr) == pool + 4 * g64);
  std::string err;
  CHECK(check_hand_plan_fit(wr, m, PrefillBudgets{pool + 4 * g64, 0, 0}, &err));
  CHECK(!check_hand_plan_fit(wr, m, PrefillBudgets{pool + 4 * g64 - 1, 0, 0}, &err));
  CHECK(err.find("pageable expert stage") != std::string::npos && err.find("shortfall 1 bytes") != std::string::npos);
  PrefillBudgets b;
  b.device_bytes = pool + 4 * g64 - 1;
  CHECK(!check_hand_plan_fit(wr, m, b, nullptr));
  b.device_bytes = pool;  // the pool alone fits: the stage is what refuses it
  WalkResult no_stage = wr;
  no_stage.pageable_stage_bytes = 0;
  CHECK(check_hand_plan_fit(no_stage, m, b, nullptr) && !check_hand_plan_fit(wr, m, b, nullptr));

  // The planner, on 32 groups of 16 MiB (layer 1: 8 MiB): a device budget that holds some groups and a pinned budget
  // that holds fewer leaves cold groups pageable; the plan states its stage for the widest round (4 rows x top_k 2 =
  // 8 groups at most, not the layer's every pageable one), inside the budget beside its pool.
  HardwareSpeeds speeds = HardwareSpeeds::conservative_defaults();
  speeds.pcie_h2d_bytes_per_ms = 50.0e6;
  speeds.pcie_d2h_bytes_per_ms = 50.0e6;
  speeds.host_read_bytes_per_ms = 25.0e6;
  speeds.pcie_mapped_bytes_per_ms = 25.0e6;
  speeds.stage_bytes_per_ms = 18.0e6;
  speeds.decode_copy_bytes_per_ms = 22.0e6;
  speeds.gpu_hbm_bytes_per_ms = 800.0e6;
  speeds.gpu_compute_flops_per_ms = 200.0e9;
  int top_k_asked = 0;
  auto plan_with = [&](uint64_t device_mib, uint64_t pinned_mib, int widest_rows, bool knows_top_k) {
    UnifiedPlanner planner;
    PlanRequest q;
    q.speeds = &speeds;
    q.build_manifest = [](const ManifestRequest& x) { return stage_manifest(x, 32, 16); };
    q.work.rows = 1;
    q.work.max_ctx = 4096;
    q.work.pos_begin = 1024;
    q.work.is_decode_round = true;
    q.work.expert_group_size = 1;
    q.work.widest_round_rows = widest_rows;
    q.state.budgets.device_bytes = device_mib << 20;
    q.state.budgets.pinned_bytes = pinned_mib << 20;
    q.state.budgets.ram_bytes = 8192ull << 20;
    if (knows_top_k) {
      q.estimate_step_work = [&](const ResourceManifest&, int, int, int64_t) {
        ++top_k_asked;
        StepWorkEstimate w;
        w.moe_top_k = 2;
        return w;
      };
    }
    return planner.plan(q);
  };
  auto manifest_of = [](const UnifiedPlan& p) {
    if (p.manifest) return *p.manifest;
    ManifestRequest x;
    x.phase = ManifestPhase::decode;
    x.rows = 1;
    return stage_manifest(x, 32, 16);
  };

  const UnifiedPlan tight = plan_with(512, 64, 4, true);
  CHECK(tight.ok);
  if (tight.ok) {
    const ResourceManifest pm = manifest_of(tight);
    int groups = 0;
    const uint64_t expect = stage_by_hand(pm, tight.walk_plan, 4 * 2, &groups);
    std::fprintf(stderr, "stage tight: %llu MiB (pageable groups of a layer up to %d), pool %llu MiB, rows %d\n",
                 (unsigned long long)(tight.walk_result.pageable_stage_bytes >> 20), groups,
                 (unsigned long long)((walk_device_need(tight.walk_result) -
                                       tight.walk_result.pageable_stage_bytes) >> 20),
                 tight.pageable_stage_rounds.round_rows);
    CHECK(groups > 0 && expect > 0);                                  // cold groups went pageable
    CHECK(tight.walk_result.pageable_stage_bytes == expect);          // rows 4 x top_k 2, not every group
    CHECK(tight.pageable_stage_rounds.round_rows == 4 && top_k_asked > 0);
    CHECK(walk_device_need(tight.walk_result) <= (512ull << 20));     // pool + stage inside the device budget
    CHECK(check_hand_plan_fit(tight.walk_result, pm, PrefillBudgets{512ull << 20, 0, 0}, nullptr));
    CHECK(!check_hand_plan_fit(tight.walk_result, pm, PrefillBudgets{walk_device_need(tight.walk_result) - 1, 0, 0},
                               nullptr));
    CHECK(groups > 8 && expect < stage_by_hand(pm, tight.walk_plan, -1));
  }
  // Unknown top_k: the stage takes every pageable group of the largest layer.  With room for it the plan holds it
  // inside the budget; where a layer's groups (resident or staged, 512 MiB) cannot fit beside the pool, the plan is
  // refused rather than admitted past the budget.
  const UnifiedPlan blind = plan_with(704, 64, 4, false);
  CHECK(blind.ok);
  if (blind.ok) {
    const ResourceManifest pm = manifest_of(blind);
    CHECK(blind.walk_result.pageable_stage_bytes > 0);
    CHECK(blind.walk_result.pageable_stage_bytes == stage_by_hand(pm, blind.walk_plan, -1));
    CHECK(walk_device_need(blind.walk_result) <= (704ull << 20));
  }
  const UnifiedPlan blind_tight = plan_with(512, 64, 4, false);
  CHECK(!blind_tight.ok && blind_tight.error.find("pageable expert groups") != std::string::npos);
  // Pinned RAM holds every cold group: nothing pageable, no stage.
  const UnifiedPlan roomy = plan_with(512, 4096, 4, true);
  // Same planner, same ample host budget, same placement. Only the ownership inherited from load changes.
  {
    UnifiedPlanner planner;
    PlanRequest q;
    q.speeds = &speeds;
    q.build_manifest = [](const ManifestRequest& x) { return stage_manifest(x, 32, 16); };
    q.work.rows = 1;
    q.work.max_ctx = 4096;
    q.work.pos_begin = 1024;
    q.work.is_decode_round = true;
    q.work.expert_group_size = 1;
    q.state.budgets.device_bytes = 512ull << 20;
    q.state.budgets.pinned_bytes = 4096ull << 20;
    q.state.budgets.ram_bytes = 8192ull << 20;
    q.state.host_tiers_fixed = true;
    int resident = -1;
    for (bool direct : {false, true, false}) {
      q.state.single_copy_experts = direct;
      const UnifiedPlan p = planner.plan(q);
      CHECK(p.ok);
      if (!p.ok) continue;
      const auto m = manifest_of(p);
      int count = 0;
      for (const auto& o : m.objects) {
        const size_t id = size_t(o.id);
        if (o.kind != ObjectKind::expert_group || p.walk_plan.keep[id] != Keep::resident) continue;
        ++count;
        CHECK(p.walk_plan.ownership[id] == (direct ? OwnershipPolicy::single_copy
                                                   : OwnershipPolicy::keep_host_for_streaming));
      }
      CHECK(count > 0 && (resident < 0 || count == resident));
      resident = count;
    }
  }
  CHECK(roomy.ok && roomy.walk_result.pageable_stage_bytes == 0 && roomy.pageable_stage_rounds.round_rows == 0);
  // Wider rounds widen the stage (more groups a round may route to), still inside the budget.
  const UnifiedPlan wide = plan_with(512, 64, 6, true);
  CHECK(wide.ok && tight.ok);
  if (wide.ok && tight.ok) {
    CHECK(wide.pageable_stage_rounds.round_rows == 6);
    CHECK(wide.walk_result.pageable_stage_bytes == stage_by_hand(manifest_of(wide), wide.walk_plan, 6 * 2));
    CHECK(wide.walk_result.pageable_stage_bytes > tight.walk_result.pageable_stage_bytes);
    CHECK(walk_device_need(wide.walk_result) <= (512ull << 20));
  }
}

}  // namespace

int main() {
  test_prefill_tier_priority_and_ring_selection();
  test_close_densities_keep_the_densest_pinned();
  test_unstaged_candidate_spills_first_without_a_ring();
  test_rounding_does_not_break_a_density_tie();
  test_sort_value();
  test_decode_granule_ledger_no_magic_ratios();
  test_decode_ring_fills_the_pinned_limit();
  test_ddr5_conservation_roofline_in_price_walk_pass();
  test_native_grouped_indexer_spec();
  test_m4_4_kv_indexer_spec_and_decode_host_spill_priority();
  test_host_read_shares_the_h2d_link_with_pulls();
  test_host_read_uncontended_keeps_the_additive_price();
  test_host_read_joins_a_running_pull();
  test_host_read_leaves_the_d2h_direction_alone();
  test_host_read_under_the_host_ddr_cap();
  test_host_read_non_finite_and_causality();
  test_no_host_read_ignores_the_mapped_rate();
  test_mapped_rate_has_one_source();
  test_stage_waits_for_prior_write_back_of_same_object();
  test_decode_pageable_expert_stage();
  return flyx::test::finish("host_tier_allocator_test");
}
