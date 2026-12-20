// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Enumerate placements without invoking the search, its ranking, or its cache.
// The formula layer alone determines the time and peaks of each placement.
#include <cmath>
#include <limits>
#include "core/plan/planner/planner.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::interfaces;
using namespace flyx::plan;
namespace {
constexpr uint64_t MiB = 1ull << 20;

ResourceManifest make_manifest(bool moe, int rows, int repeats) {
  ResourceManifest m;
  for (int i = 0; i < 5; ++i) {
    ResourceObject o;
    o.kind = moe && i >= 2 ? ObjectKind::expert_group : ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, std::min(i, moe ? 2 : 4)};
    o.name = "weight" + std::to_string(i);
    o.bytes = (i == 0 ? 6 : i == 1 ? 4 : 2) * MiB;
    if (o.kind == ObjectKind::expert_group) {
      o.expert_first = i - 2;
      o.expert_count = 1;
      o.part = i - 2;
      o.prior_heat = i == 2 ? .7 : i == 3 ? .2 : .1;
    }
    m.add_object(o);
  }
  for (int pass = 0; pass < repeats; ++pass)
    for (int layer = 0; layer < (moe ? 3 : 5); ++layer) {
      auto& step = m.steps.emplace_back();
      step.kind = StepKind::layer;
      step.physical_layer = layer;
      step.rows = rows;
      for (auto& o : m.objects)
        if (o.owner.index == layer) step.uses.push_back({o.id, 0, o.bytes, Access::read});
    }
  return m;
}

void compare(bool moe, int rows, int repeats, Limits cap, double link, bool pageable = false) {
  const auto m = make_manifest(moe, rows, repeats);
  auto hw = HardwareProbe::conservative_defaults();
  hw.host_read_bytes_per_ms = hw.pcie_mapped_bytes_per_ms = hw.pcie_h2d_bytes_per_ms = link;
  PlanRequest req;
  req.work.rows = rows;
  req.work.max_ctx = rows;  // no following round or return transfer
  req.speeds = &hw;
  req.state.budgets = cap;
  req.state.pageable_weights_only = pageable;
  req.state.allow_layer_by_layer = false;
  req.build_manifest = [&](const ManifestRequest&) { return m; };
  req.search.candidate_pull_ahead = {1};
  req.search.candidate_stage_ahead = {1};
  req.search.allow_depth_proposal = false;
  const bool steady = rows == 1;
  WalkOptions opts = pass_walk_options({int(steady), ~0u, {}, 2 * MiB, true, 0});
  StepCosts rates;
  auto work = [&](int i, int, int64_t pos) { return estimate_manifest_step_work(m, i, steady ? 1 : pos); };
  CHECK(build_step_speeds_from_hardware(m, hw, work, &rates, nullptr, nullptr, steady ? 1 : 0));
  opts.stage_bw_bytes_per_ms = rates.stage_bytes_per_ms;
  std::vector<uint8_t> empty_home(steady ? 0 : m.objects.size());
  DecodeTransitionContext back{empty_home};
  double fastest = std::numeric_limits<double>::infinity();
  for (unsigned mask = 0; mask < (1u << m.objects.size()); ++mask) {
    auto wp = keep_everything(m, steady ? Keep::host_read : Keep::streamed);
    wp.pull_ahead = 1;
    wp.stage_ahead = pageable ? 1 : 0;
    wp.host_pageable.assign(m.objects.size(), pageable);
    wp.ownership.assign(m.objects.size(), OwnershipPolicy::keep_host_for_streaming);
    for (const auto& o : m.objects) {
      if (mask & (1u << o.id)) wp.keep[o.id] = Keep::resident;
      if (steady) wp.ownership[o.id] = OwnershipPolicy::single_copy;
    }
    const auto held = walk(m, wp, opts);
    if (!held.valid || walk_device_need(held) > cap.device_bytes || held.host_peak_bytes > cap.pinned_bytes ||
        held.host_peak_bytes + held.private_pageable_bytes > cap.ram_bytes)
      continue;
    const auto quote = price_walk_pass(m, wp, held, rates, &back);
    CHECK(quote.valid);
    if (!quote.valid) continue;
    double cost = quote.total_ms;
    if (!steady) {
      auto move = count_move_in(m, wp, {}, {}, {}, opts.held_granule_bytes, true);
      move.stage_ring_alloc_bytes = held.stage_ring_bytes;
      cost += price_move_in_ms(move, rates);
    }
    fastest = std::min(fastest, cost);
  }
  const auto result = Planner{}.plan(req);
  const double objective = steady ? result.exec_ms : result.total_cost_ms;
  const bool matches = result.ok == std::isfinite(fastest) &&
                       (!result.ok || std::abs(objective - fastest) <= 1e-7 * std::max(1., fastest));
  if (!matches)
    std::fprintf(stderr, "moe=%d rows=%d repeats=%d device=%llu pinned=%llu pageable=%d best=%.9g plan=%.9g %s\n",
                 int(moe), rows, repeats, static_cast<unsigned long long>(cap.device_bytes / MiB),
                 static_cast<unsigned long long>(cap.pinned_bytes / MiB), int(pageable), fastest, objective,
                 result.error.c_str());
  CHECK(matches);
  if (!result.ok) return;
  CHECK(result.held_peak_bytes <= cap.device_bytes);
  CHECK(result.walk_result.host_peak_bytes <= cap.pinned_bytes);
  CHECK(result.walk_result.host_peak_bytes + result.walk_result.private_pageable_bytes <= cap.ram_bytes);
}
// A first-fit fill takes the 6 MiB weight, leaving only 2 MiB for
// sparsely used experts. Two 4 MiB weights save more link time together.
void joint_allocation() {
  ResourceManifest m;
  for (int i = 0; i < 11; ++i) {
    ResourceObject o;
    const int layer = std::min(i, 3);
    o.owner = {OwnerKind::layer, layer};
    o.kind = i < 3 ? ObjectKind::dense_weights : ObjectKind::expert_group;
    o.bytes = (i == 0 ? 6 : i < 3 ? 4 : 2) * MiB;
    if (i >= 3) {
      o.expert_first = o.part = i - 3;
      o.expert_count = 1;
      o.prior_heat = 1. / 8;
    }
    if (i == layer) {
      auto& step = m.steps.emplace_back();
      step.kind = StepKind::layer;
      step.physical_layer = layer;
      step.rows = 1;
    }
    m.steps.back().uses.push_back({m.add_object(o), 0, o.bytes, Access::read});
  }
  auto hw = HardwareProbe::conservative_defaults();
  PlanRequest req;
  req.speeds = &hw;
  req.state.budgets = {8 * MiB, 32 * MiB, 64 * MiB};
  req.build_manifest = [&](const ManifestRequest&) { return m; };
  req.estimate_step_work = [](const ResourceManifest& m, int i, int, int64_t pos) {
    auto w = estimate_manifest_step_work(m, i, pos);
    if (i == 3) {
      w.moe_n_experts = 8;
      w.moe_top_k = 1;
      w.moe_expert_bytes_one = w.weight_read_bytes = 2 * MiB;
    }
    return w;
  };
  req.search.max_walks = 2;  // minimum placement plus one joint proposal
  const auto p = Planner{}.plan(req);
  CHECK(p.ok && p.solver_walks_evaluated == 2);
  if (!p.ok) return;
  CHECK(p.walk_plan.keep[0] == Keep::host_read);
  CHECK(p.walk_plan.keep[1] == Keep::resident && p.walk_plan.keep[2] == Keep::resident);
  CHECK(p.held_peak_bytes <= req.state.budgets.device_bytes);
}
}  // namespace

int main() {
  joint_allocation();
  for (bool moe : {false, true})
    for (double link : {4e6, 28e6}) {
      for (int rows : {1, 64})
        for (int repeats : {1, 3}) {
          compare(moe, rows, repeats, {32 * MiB, 32 * MiB, 64 * MiB}, link);
          compare(moe, rows, repeats, {12 * MiB, 32 * MiB, 64 * MiB}, link);
          compare(moe, rows, repeats, {1, 1, 1}, link);
        }
      compare(moe, 1, 1, {10 * MiB, 6 * MiB, 8 * MiB}, link);
      compare(moe, 64, 1, {12 * MiB, 32 * MiB, 64 * MiB}, link, true);
    }
  return test::finish("planner_oracle_test");
}
