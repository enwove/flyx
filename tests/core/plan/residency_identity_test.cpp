// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Residency identity counterexamples (oracle-multistep): three 5-object manifests where
// which experts are kept resident changes stream-arena coalescing, so a class-count
// domain that keeps a class's first parts resident can miss the optimum. Every
// resident mask is priced independently from floor_plan (walk/price/fit) and compared
// in production order (total_ms, traffic, private RAM, held, host); the solver must
// match that global best (and claim exact) under every part permutation of the
// layer-0 experts. Fixed pinned tiers and pull_ahead=1 throughout.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/hand_plan.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_projection.h"
#include "tests/common/check.h"
#include "tests/common/one_pass_prompt.h"

using namespace flyx;
using interfaces::Access;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;
using plan::DecodeTransitionContext;
using plan::Keep;
using plan::OwnershipPolicy;
using plan::PassWalkContract;
using plan::PrefillBudgets;
using plan::PrefillStepSpeeds;
using plan::WalkOptions;
using test::check;

namespace {
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGranule = 2 * kMiB;
constexpr uint64_t kPinnedLoose = 1ull << 40;
constexpr uint64_t kRamLoose = 1ull << 41;

struct ObjSpec {
  bool expert;
  int layer;
  uint64_t bytes;
  int part;
  uint32_t expert_first;
  std::vector<int> uses;
};

struct Case {
  const char* name;
  uint64_t budget;
  double want_ms;        // oracle optimum ms (every case here computes 1 ms/step)
  uint64_t want_held;    // 0 = not asserted
  std::vector<ObjSpec> objs;
  std::array<uint64_t, 3> ws;
};

ResourceManifest build_manifest(const std::vector<ObjSpec>& objs, const std::array<uint64_t, 3>& ws) {
  ResourceManifest m;
  for (const ObjSpec& o : objs) {
    ResourceObject r;
    r.kind = o.expert ? ObjectKind::expert_group : ObjectKind::dense_weights;
    r.owner = {OwnerKind::layer, o.layer};
    r.bytes = o.bytes;
    r.part = o.part;
    if (o.expert) {
      r.expert_first = o.expert_first;
      r.expert_count = 1;
    }
    m.add_object(r);
  }
  for (int s = 0; s < 3; ++s) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.visit = st.physical_layer = s;
    st.rows = 512;
    if (ws[size_t(s)] > 0) st.workspace_ops = {{"ws", ws[size_t(s)]}};
    for (size_t i = 0; i < objs.size(); ++i)
      for (int u : objs[i].uses)
        if (u == s) st.uses.push_back({int(i), 0, objs[i].bytes, Access::read});
    m.steps.push_back(st);
  }
  return m;
}

PrefillStepSpeeds speeds() {
  PrefillStepSpeeds sp;
  sp.step_compute_ms = {1.0, 1.0, 1.0};
  sp.pcie_h2d_bytes_per_ms = double(kMiB);
  sp.pcie_d2h_bytes_per_ms = double(kMiB);
  sp.stage_bytes_per_ms = double(kMiB);
  return sp;
}

struct Eval {
  bool feasible = false;
  double ms = 0.0;
  uint64_t traffic = 0, ram = 0, held = 0, host = 0;
};

uint64_t held_of(const plan::WalkResult& wr) {
  return wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes;
}

// Production lexicographic order (better_plan): ms (1e-9), traffic, private RAM, held, host.
bool better(const Eval& a, const Eval& b) {
  if (!a.feasible) return false;
  if (!b.feasible) return true;
  if (a.ms + 1e-9 < b.ms) return true;
  if (b.ms + 1e-9 < a.ms) return false;
  if (a.traffic != b.traffic) return a.traffic < b.traffic;
  if (a.ram != b.ram) return a.ram < b.ram;
  if (a.held != b.held) return a.held < b.held;
  return a.host < b.host;
}
bool same_keys(const Eval& a, const Eval& b) { return !better(a, b) && !better(b, a); }

// All 32 masks, built independently from floor_plan; `decode` outlives every pricing
// call (DecodeTransitionContext holds a span into it), as does `sp`.
Eval oracle_best(const ResourceManifest& m, uint64_t budget, const std::vector<uint8_t>& decode,
                 const PrefillStepSpeeds& sp) {
  const size_t n = m.objects.size();
  const std::vector<uint8_t> fixed(n, 0);  // pinned tiers, fixed
  PrefillBudgets budgets;
  budgets.device_bytes = budget;
  budgets.pinned_bytes = kPinnedLoose;
  budgets.ram_bytes = kRamLoose;
  PassWalkContract contract;
  contract.held_granule_bytes = kGranule;
  const WalkOptions wo = plan::pass_walk_options(contract);
  DecodeTransitionContext ctx;
  ctx.decode_resident_in_other_phase = decode;
  ctx.decode_held_peak_bytes = 0;
  ctx.held_granule_bytes = kGranule;
  ctx.pack_resident_weights_in_pool = wo.pack_resident_weights_in_pool;
  Eval best;
  for (int mask = 0; mask < (1 << int(n)); ++mask) {
    plan::WalkPlan wp = plan::floor_plan(m);
    wp.pull_ahead = 1;
    wp.stage_ahead = 1;
    wp.host_pageable = fixed;
    wp.ownership.assign(n, OwnershipPolicy::keep_host_for_streaming);
    bool any_pageable = false;
    for (size_t j = 0; j < n; ++j) {
      const bool resident = (mask >> j) & 1;
      wp.keep[j] = resident ? Keep::resident : Keep::streamed;
      if (resident) wp.ownership[j] = OwnershipPolicy::single_copy;  // decode_held == 0
      if (!resident && fixed[j] != 0) any_pageable = true;
    }
    if (!any_pageable) wp.stage_ahead = 0;
    const plan::WalkResult wr = plan::walk(m, wp, wo);
    if (!wr.valid) continue;
    const plan::PassTiming t = plan::price_walk_pass(m, wp, wr, sp, &ctx);
    if (!t.valid || !plan::check_hand_plan_fit(wr, m, budgets, nullptr)) continue;
    Eval e;
    e.feasible = true;
    e.ms = t.total_ms;
    e.traffic = wr.h2d_total + wr.d2h_total + t.stage_bytes_total;
    e.ram = wr.host_peak_bytes + wr.private_pageable_bytes;
    e.held = held_of(wr);
    e.host = wr.host_peak_bytes;
    if (!best.feasible || better(e, best)) best = e;
  }
  return best;
}

void run_case(const Case& c) {
  const PrefillStepSpeeds sp = speeds();
  const std::vector<uint8_t> decode(c.objs.size(), 0);  // owned; outlives all ctx spans below
  std::array<int, 3> parts{0, 1, 2};
  do {
    std::vector<ObjSpec> objs = c.objs;
    for (size_t i = 0; i < 3; ++i) objs[i].part = parts[i];  // layer-0 experts: every part permutation
    const ResourceManifest m = build_manifest(objs, c.ws);
    const Eval best = oracle_best(m, c.budget, decode, sp);
    check(best.feasible, std::string(c.name) + ": independent enumeration has a feasible mask");
    if (!best.feasible) continue;
    if (c.want_ms > 0) {
      check(std::abs(best.ms - c.want_ms) <= 1e-9,
            std::string(c.name) + ": oracle optimum is " + std::to_string(int(c.want_ms)) + " ms");
    }
    if (c.want_held > 0) {
      check(best.held == c.want_held, std::string(c.name) + ": oracle optimum held is the expected value");
    }

    test::OnePassPrompt in;
    in.manifest = &m;
    in.shape.rows = 512;
    in.budgets.device_bytes = c.budget;
    in.budgets.pinned_bytes = kPinnedLoose;
    in.budgets.ram_bytes = kRamLoose;
    in.fixed_host_pageable.assign(c.objs.size(), 0);
    in.decode_resident_in_other_phase = decode;
    in.decode_held_peak_bytes = 0;
    in.speeds = sp;
    in.candidate_pull_ahead = {1};
    in.candidate_stage_ahead = {1};
    in.contract.held_granule_bytes = kGranule;
    const auto res = test::solve_one_pass(in);
    const std::string at = std::string(c.name) + " parts " + std::to_string(parts[0]) + std::to_string(parts[1]) +
                           std::to_string(parts[2]) + ": ";
    check(res.ok, at + "solver finds the feasible optimum (" + res.error + ")");
    check(res.exact, at + "solver exact claim holds over all masks, not only its class domain");
    if (!res.ok) continue;
    check(res.walk_plan.pull_ahead == 1, at + "solver keeps the fixed ring depth");
    check(plan::check_hand_plan_fit(res.walk_result, m, in.budgets, nullptr), at + "solver plan fits");
    Eval got;
    got.feasible = true;
    got.ms = res.timing.total_ms;
    got.traffic = res.walk_result.h2d_total + res.walk_result.d2h_total + res.timing.stage_bytes_total;
    got.ram = res.walk_result.host_peak_bytes + res.walk_result.private_pageable_bytes;
    got.held = held_of(res.walk_result);
    got.host = res.walk_result.host_peak_bytes;
    check(same_keys(got, best), at + "solver five keys (ms, traffic, RAM, held, host) equal the global best");
    if (c.want_held > 0) {
      check(got.held == c.want_held, at + "solver selects the oracle held peak");
    }
  } while (std::next_permutation(parts.begin(), parts.end()));
}

std::vector<ObjSpec> three_experts(uint64_t bytes, int use_step) {
  std::vector<ObjSpec> v;
  for (int i = 0; i < 3; ++i) v.push_back({true, 0, bytes, i, uint32_t(i), {use_step}});
  return v;
}

}  // namespace

int main() {
  // 8 MiB: oracle optimum 9 ms; the class domain's first-parts placement misses it.
  {
    Case c;
    c.name = "ms 8MiB";
    c.budget = 8 * kMiB;
    c.want_ms = 9.0;
    c.want_held = 0;
    c.ws = {0, 0, 4 * kMiB};
    c.objs = three_experts(2 * kMiB, 0);
    c.objs.push_back({false, 1, 2 * kMiB, 0, 0, {1}});
    c.objs.push_back({false, 2, 2 * kMiB, 0, 0, {2}});
    run_case(c);
  }
  // 14 MiB: oracle optimum 13 ms is feasible; the class domain sees none.
  {
    Case c;
    c.name = "feasibility 14MiB";
    c.budget = 14 * kMiB;
    c.want_ms = 13.0;
    c.want_held = 0;
    c.ws = {4 * kMiB, 0, 8 * kMiB};
    c.objs = three_experts(2 * kMiB, 2);
    c.objs.push_back({false, 1, 2 * kMiB, 0, 0, {1}});
    c.objs.push_back({false, 2, 6 * kMiB, 0, 0, {1}});
    run_case(c);
  }
  // 22 MiB: two plans price at 21 ms; production order must select held 20 MiB.
  {
    Case c;
    c.name = "held 22MiB";
    c.budget = 22 * kMiB;
    c.want_ms = 21.0;
    c.want_held = 20 * kMiB;
    c.ws = {4 * kMiB, 0, 8 * kMiB};
    c.objs = three_experts(4 * kMiB, 2);
    c.objs.push_back({false, 1, 6 * kMiB, 0, 0, {0}});
    c.objs.push_back({false, 2, 6 * kMiB, 0, 0, {1}});
    run_case(c);
  }
  // Off the 256 B grid: same oracle-vs-solver property, optimum taken from enumeration.
  {
    Case c;
    c.name = "unaligned 8MiB";
    c.budget = 8 * kMiB;
    c.want_ms = 0.0;
    c.want_held = 0;
    c.ws = {0, 0, 4 * kMiB};
    c.objs = three_experts(2 * kMiB - 128, 0);
    c.objs.push_back({false, 1, 2 * kMiB, 0, 0, {1}});
    c.objs.push_back({false, 2, 2 * kMiB, 0, 0, {2}});
    run_case(c);
  }
  return test::finish("residency_identity_test");
}
