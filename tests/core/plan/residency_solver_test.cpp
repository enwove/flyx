// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill residency solver (core/plan/residency_solver.h):
//   1. Exact hand-verified ring overlap pricing (StepExecutor three-timeline model: CPU stage, PCIe copy, GPU compute, VMM).
//   2. Exact branch-and-bound optimality on small heterogeneous manifests + JSON round-trip bit-exactness.
//   3. Pinned vs pageable tier optimization including staging-ring shrinkage when pinning oversized pieces.
//   4. Other-phase host copies (Part 1 physics) and tight-RAM feasibility via GPU residency.
//   5. Monotonic device-budget sweep (synthetic Inkling layout + real Inkling-2-Mini NVFP4 when FLYX_HAND_PLAN_MODEL set),
//      asserting monotonic resident_bytes decrease, monotonic makespan non-decrease, hand-plan fit at every feasible
//      point, and refusal below floor.
//   6. Real Inkling-2-Mini NVFP4 Part 1 N-layers-resident host table when FLYX_HAND_PLAN_MODEL is set.
#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/hand_plan.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "tests/common/check.h"
#include "tests/common/keep_everything.h"
#include "tests/models/inkling2_test_layout.h"

using namespace flyx;
using interfaces::Access;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;
using interfaces::StepUse;
using plan::HandPlan;
using plan::HandPlanShape;
using plan::Keep;
using plan::PrefillBudgets;
using plan::PrefillStepSpeeds;
using plan::ResidencySolverInput;
using plan::ResidencySolverResult;
using test::check;

namespace {

bool near(double a, double b, double tol = 1e-6) { return std::abs(a - b) <= tol; }

int add_obj(ResourceManifest& m, const char* name, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes,
            int part = 0, bool persistent = false) {
  ResourceObject o;
  o.name = name;
  o.kind = kind;
  o.owner = {owner, index};
  o.bytes = bytes;
  o.part = part;
  o.persistent = persistent;
  return m.add_object(o);
}

ResourceStep make_step(const char* name, StepKind kind, int visit, int layer, int rows, uint64_t ws,
                       std::vector<StepUse> uses) {
  ResourceStep s;
  s.name = name;
  s.kind = kind;
  s.visit = visit;
  s.physical_layer = layer;
  s.rows = rows;
  s.uses = std::move(uses);
  if (ws > 0) s.workspace_ops = {{"op", ws}};
  return s;
}

void verify_json_roundtrip_and_fit(const ResourceManifest& m, const ResidencySolverResult& res,
                                   const PrefillBudgets& budgets, const char* label) {
  std::string err;
  HandPlan parsed;
  check(plan::parse_hand_plan_json(res.plan_json, &parsed, &err),
        std::string(label) + ": solver JSON parses (" + err + ")");
  plan::WalkPlan rebuilt;
  check(plan::build_hand_plan_walk(parsed, m, &rebuilt, &err),
        std::string(label) + ": parsed HandPlan builds walk (" + err + ")");
  check(rebuilt.pull_ahead == res.walk_plan.pull_ahead && rebuilt.stage_ahead == res.walk_plan.stage_ahead,
        std::string(label) + ": pull_ahead and stage_ahead round-trip exactly");
  check(rebuilt.keep == res.walk_plan.keep, std::string(label) + ": keep[] round-trips bit-for-bit");
  // host_pageable is only meaningful for streamed/host_read objects (resident objects have no pulls).
  bool tier_match = (rebuilt.host_pageable.size() == res.walk_plan.host_pageable.size());
  for (size_t i = 0; tier_match && i < m.objects.size(); ++i) {
    if (res.walk_plan.keep[i] == Keep::streamed) {
      tier_match = (rebuilt.host_pageable[i] == res.walk_plan.host_pageable[i]);
    }
  }
  check(tier_match, std::string(label) + ": host_pageable[] round-trips bit-for-bit on streamed objects");
  std::string dec_err;
  check(plan::same_hand_plan_decisions(m, res.walk_plan, rebuilt, &dec_err),
        std::string(label) +
            ": JSON-rebuilt plan states the same per-object keep/hold/host-tier/ownership (empty ownership reads "
            "back as keep_host) (" +
            dec_err + ")");
  // Original solver walk, not the JSON-rebuilt one: this helper has no WalkOptions to re-walk with (callers use
  // per-test granules), so the rebuilt plan's budget fit is checked in verify_independent_fit, where they are known.
  const bool fit_ok =
      plan::check_hand_plan_fit(res.walk_result, m, budgets, &err);
  check(fit_ok, std::string(label) + ": original solver plan passes check_hand_plan_fit(PrefillBudgets) (" + err + ")");
  if (budgets.device_bytes > 0) {
    check(res.held_vram_bytes <= budgets.device_bytes, std::string(label) + ": held VRAM <= device budget");
  }
  if (budgets.pinned_bytes > 0) {
    check(res.pinned_peak_bytes <= budgets.pinned_bytes, std::string(label) + ": pinned peak <= pinned budget");
  }
  if (budgets.ram_bytes > 0) {
    check(res.private_host_ram_bytes <= budgets.ram_bytes, std::string(label) + ": private host RAM <= RAM budget");
  }
}

void test_ring_overlap_pricing_by_hand() {
  // 3 layers: w0=100 B, w1=200 B, w2=100 B; compute=[10, 5, 10] ms; H2D=10 B/ms, D2H=10 B/ms, stage=5 B/ms.
  ResourceManifest m;
  const int w0 = add_obj(m, "w0", ObjectKind::dense_weights, OwnerKind::layer, 0, 100);
  const int w1 = add_obj(m, "w1", ObjectKind::dense_weights, OwnerKind::layer, 1, 200);
  const int w2 = add_obj(m, "w2", ObjectKind::dense_weights, OwnerKind::layer, 2, 100);
  m.steps.push_back(make_step("l0", StepKind::layer, 0, 0, 16, 10, {{w0, 0, 100, Access::read}}));
  m.steps.push_back(make_step("l1", StepKind::layer, 1, 1, 16, 10, {{w1, 0, 200, Access::read}}));
  m.steps.push_back(make_step("l2", StepKind::layer, 2, 2, 16, 10, {{w2, 0, 100, Access::read}}));

  PrefillStepSpeeds sp;
  sp.step_compute_ms = {10.0, 5.0, 10.0};
  sp.pcie_h2d_bytes_per_ms = 10.0;
  sp.pcie_d2h_bytes_per_ms = 10.0;
  sp.stage_bytes_per_ms = 5.0;

  // 1. All resident: 0 transfer, total = 10 + 5 + 10 = 25 ms.
  {
    const auto wp = test::keep_everything(m, Keep::resident);
    const auto wr = plan::walk(m, wp);
    const auto t = plan::price_walk_pass(m, wp, wr, sp);
    check(t.valid && near(t.total_ms, 25.0) && near(t.exposed_transfer_total_ms, 0.0),
          "all-resident prices at pure compute 25 ms");
  }

  // 2. All streamed pinned, pull_ahead=1:
  //    pull_before_first: w0 (100/10 = 10 ms) -> step 0 starts at 10 ms (startup stall 10 ms).
  //    step 0 compute [10, 20], overlaps w1 pull [10, 30] (200/10 = 20 ms).
  //    step 1 waits for w1 pull -> starts at 30 ms (exposed 10 ms!), compute [30, 35], overlaps w2 pull [30, 40] (10 ms).
  //    step 2 waits for w2 pull -> starts at 40 ms (exposed 5 ms!), compute [40, 50].
  //    Total = 50 ms (25 compute + 25 exposed).
  {
    const auto wp = plan::floor_plan(m);
    const auto wr = plan::walk(m, wp);
    const auto t = plan::price_walk_pass(m, wp, wr, sp);
    check(t.valid && near(t.total_ms, 50.0) && near(t.startup_stall_ms, 10.0) &&
              near(t.steps[1].exposed_transfer_ms, 10.0) && near(t.steps[2].exposed_transfer_ms, 5.0) &&
              near(t.exposed_transfer_total_ms, 25.0),
          "streamed pinned pull_ahead=1 matches exact hand timeline (50 ms)");
  }

  // 3. All streamed pageable, pull_ahead=1, stage_ahead=1:
  //    stage_before_first: w0 (100/5=20 ms) -> [0, 20], w1 (200/5=40 ms) -> [20, 60].
  //    pull_before_first: w0 waits for stage(w0)=20, H2D [20, 30].
  //    step 0: comp [30, 40]; stage(w2) starts max(60, 30)=60 -> [60, 80]; pull(w1) waits for stage(w1)=60 -> [60, 80].
  //    step 1: waits for pull(w1)=80 -> comp [80, 85]; pull(w2) waits for stage(w2)=80 -> [80, 90].
  //    step 2: waits for pull(w2)=90 -> comp [90, 100]. Total = 100 ms.
  {
    auto wp = plan::floor_plan(m);
    wp.host_pageable.assign(m.objects.size(), 1);
    wp.stage_ahead = 1;
    plan::WalkOptions wo;
    wo.stage_bw_bytes_per_ms = sp.stage_bytes_per_ms;
    const auto wr = plan::walk(m, wp, wo);
    const auto t = plan::price_walk_pass(m, wp, wr, sp);
    check(t.valid && near(t.total_ms, 100.0) && near(t.startup_stall_ms, 30.0) && near(t.stage_total_ms, 80.0),
          "streamed pageable pull_ahead=1 stage_ahead=1 matches exact hand timeline (100 ms)");
  }
}

void test_exact_solver_and_json_roundtrip() {
  // 4 steps: embed (compute 1 ms, w=100 B), L0 (compute 20 ms, w=100 B), L1 core (compute 20 ms, w=100 B, visited 2x),
  //          L2 (compute 20 ms, w=100 B).
  // Budget allows only 2 resident weights (200 B) + streaming arena (200 B) + ws (50 B) = 450 B.
  // Making embed resident saves 10 ms startup stall (pull_before_first); making L0 resident saves 9 ms exposed stall
  // during 1 ms embed compute! (Making L1 resident instead of L0 saves 0 ms makespan because L0's 20 ms hides L1's
  // 10 ms pull.) Exact solver MUST pick {embed, L0} resident for minimum makespan!
  ResourceManifest m;
  const int emb = add_obj(m, "embed", ObjectKind::embed_weights, OwnerKind::model, 0, 100);
  const int l0 = add_obj(m, "L0 dense", ObjectKind::dense_weights, OwnerKind::layer, 0, 100);
  const int l1 = add_obj(m, "L1 dense", ObjectKind::dense_weights, OwnerKind::layer, 1, 100);
  const int l2 = add_obj(m, "L2 dense", ObjectKind::dense_weights, OwnerKind::layer, 2, 100);
  m.steps.push_back(make_step("embed", StepKind::embed, -1, -1, 16, 10, {{emb, 0, 100, Access::read}}));
  m.steps.push_back(make_step("v0 L0", StepKind::layer, 0, 0, 16, 50, {{l0, 0, 100, Access::read}}));
  m.steps.push_back(make_step("v1 L1p0", StepKind::layer, 1, 1, 16, 50, {{l1, 0, 100, Access::read}}));
  m.steps.push_back(make_step("v2 L2", StepKind::layer, 2, 2, 16, 50, {{l2, 0, 100, Access::read}}));
  m.steps.push_back(make_step("v3 L1p1", StepKind::layer, 3, 1, 16, 50, {{l1, 0, 100, Access::read}}));

  ResidencySolverInput in;
  in.manifest = &m;
  in.shape = {16, ManifestOrder::layer_by_layer, 16};
  // Streamed arena for {L1, L2} with pull_ahead=1 is 256+100 (or 512 aligned) bytes: give exact room for 2 resident +
  // 2-slot aligned arena (512 B) + 50 B ws = 762 B.
  in.budgets.device_bytes = 762;
  in.budgets.pinned_bytes = 1000;
  in.budgets.ram_bytes = 2000;
  in.speeds.step_compute_ms = {1.0, 20.0, 20.0, 20.0, 20.0};
  in.speeds.pcie_h2d_bytes_per_ms = 10.0;
  in.speeds.pcie_d2h_bytes_per_ms = 10.0;
  in.speeds.stage_bytes_per_ms = 5.0;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.plan_name = "exact-toy";
  in.held_granule_bytes = 1;

  const auto res = plan::solve_prefill_residency(in);
  check(res.ok && res.search_method == "exact_subsets", "exact subsets used on small manifest");
  check(res.walk_plan.keep[size_t(emb)] == Keep::resident && res.walk_plan.keep[size_t(l0)] == Keep::resident,
        "exact solver keeps embed + L0 resident to eliminate both startup and step-0 stalls");
  check(near(res.timing.total_ms, 81.0) && near(res.timing.exposed_transfer_total_ms, 0.0),
        "exact solver reaches pure compute bound 81.0 ms (0 exposed transfer)");
  verify_json_roundtrip_and_fit(m, res, in.budgets, "exact_toy");
}

void test_r1_decode_and_fixed_tier_are_not_exchangeable() {
  // R1: two identical 8 MiB experts used by step 0 must not collapse into one
  // equivalence class when decode residency or the fixed host tier differs:
  // keeping the decode-resident expert out of prefill VRAM adds an 8 MiB
  // copy-back before decode, and a pageable expert adds staging traffic.
  // Oracle: enumerate all four masks from floor_plan(m) (never solver output),
  // price each with the input's WalkOptions + DecodeTransitionContext, and pick
  // by (total_ms, H2D+D2H+stage traffic, private RAM).
  constexpr uint64_t MiB = 1ull << 20;
  ResourceManifest m;
  for (int i = 0; i < 2; ++i) {
    const int id = add_obj(m, "expert", ObjectKind::expert_group, OwnerKind::layer, 0, 8 * MiB, i);
    m.objects[size_t(id)].expert_first = uint32_t(i);
    m.objects[size_t(id)].expert_count = 1;
  }
  m.steps.push_back(
      make_step("L0", StepKind::layer, 0, 0, 512, 0, {{0, 0, 8 * MiB, Access::read}, {1, 0, 8 * MiB, Access::read}}));
  m.steps.push_back(make_step("L1", StepKind::layer, 1, 1, 512, 12 * MiB, {}));

  struct OracleBest {
    int mask = -1;
    double ms = 0.0;
    uint64_t traffic = 0;
    uint64_t ram = 0;
  };
  auto run_case = [&](const std::vector<uint8_t>& decode, const std::vector<uint8_t>& fixed, const char* tag,
                      int want_mask, double want_ms, bool check_base_table) -> OracleBest {
    ResidencySolverInput in;
    in.manifest = &m;
    in.shape.rows = 512;
    in.budgets.device_bytes = 20 * MiB;
    in.budgets.pinned_bytes = 128 * MiB;
    in.budgets.ram_bytes = 256 * MiB;
    in.fixed_host_pageable = fixed;
    in.decode_resident_in_other_phase = decode;
    in.decode_held_peak_bytes = 8 * MiB;
    in.speeds.step_compute_ms = {1.0, 1.0};
    in.speeds.pcie_h2d_bytes_per_ms = double(MiB);
    in.speeds.pcie_d2h_bytes_per_ms = double(MiB);
    in.speeds.stage_bytes_per_ms = double(MiB);
    in.candidate_pull_ahead = {1};
    in.candidate_stage_ahead = {1};
    in.emit_hand_plan_json = false;
    in.held_granule_bytes = 2 * MiB;

    OracleBest best;
    bool table_ok = true;
    const uint64_t want_peak_mib[4] = {16, 20, 20, 28};
    const double want_cost_ms[4] = {26.0, 18.0, 10.0, 2.0};
    for (int mask = 0; mask < 4; ++mask) {
      auto wp = plan::floor_plan(m);
      bool any_streamed_pageable = false;
      for (int j = 0; j < 2; ++j) {
        const bool resident = (mask & (1 << j)) != 0;
        wp.keep[size_t(j)] = resident ? Keep::resident : Keep::streamed;
        any_streamed_pageable = any_streamed_pageable || (!resident && fixed[size_t(j)] != 0);
      }
      wp.host_pageable = fixed;
      wp.ownership.assign(m.objects.size(), plan::OwnershipPolicy::keep_host_for_streaming);
      wp.pull_ahead = 1;
      wp.stage_ahead = any_streamed_pageable ? 1 : 0;
      plan::WalkOptions wo;
      wo.vmm = in.speeds.vmm;
      wo.held_granule_bytes = in.held_granule_bytes;
      wo.stage_bw_bytes_per_ms = in.speeds.stage_bytes_per_ms;
      const auto wr = plan::walk(m, wp, wo);
      plan::DecodeTransitionContext ctx;
      ctx.decode_resident_in_other_phase = in.decode_resident_in_other_phase;
      ctx.decode_held_peak_bytes = in.decode_held_peak_bytes;
      ctx.held_granule_bytes = in.held_granule_bytes;
      const auto timing = plan::price_walk_pass(m, wp, wr, in.speeds, &ctx);
      const bool fit = wr.valid && timing.valid && plan::check_hand_plan_fit(wr, m, in.budgets, nullptr);
      if (check_base_table) {
        table_ok = table_ok && wr.held_peak_bytes == want_peak_mib[mask] * MiB &&
                   near(timing.total_ms, want_cost_ms[mask]) && fit == (mask != 3);
      }
      const uint64_t traffic = wr.h2d_total + wr.d2h_total + timing.stage_bytes_total;
      const uint64_t ram = wr.host_peak_bytes + wr.private_pageable_bytes;
      const bool better = fit && (best.mask < 0 || timing.total_ms < best.ms - 1e-6 ||
                                  (near(timing.total_ms, best.ms) &&
                                   (traffic < best.traffic || (traffic == best.traffic && ram < best.ram))));
      if (better) best = {mask, timing.total_ms, traffic, ram};
    }
    if (check_base_table) {
      check(table_ok, "R1 base masks peak 16/20/20/28 MiB at 26/18/10/2 ms, mask 3 over the 20 MiB budget");
    }
    check(best.mask == want_mask && near(best.ms, want_ms),
          std::string(tag) + ": independent enumeration optimum is mask " + std::to_string(want_mask));
    const auto res = plan::solve_prefill_residency(in);
    check(res.ok, std::string(tag) + ": solver succeeds (" + res.error + ")");
    check(!res.ok || res.walk_plan.keep.size() == m.objects.size(),
          std::string(tag) + ": solver walk plan places every manifest object");
    if (!res.ok || res.walk_plan.keep.size() != m.objects.size()) return best;
    check(res.exact, std::string(tag) + ": exact claim holds (every class count searched at the one ring depth)");
    const int solver_mask = (res.walk_plan.keep[0] == Keep::resident ? 1 : 0) |
                            (res.walk_plan.keep[1] == Keep::resident ? 2 : 0);
    const uint64_t solver_traffic =
        res.walk_result.h2d_total + res.walk_result.d2h_total + res.timing.stage_bytes_total;
    check(solver_mask == best.mask && near(res.timing.total_ms, best.ms) && solver_traffic == best.traffic,
          std::string(tag) + ": solver optimum matches independent enumeration (incl. traffic tie-break)");
    if (check_base_table) {
      in.single_copy_experts = true;
      const auto direct = plan::solve_prefill_residency(in);
      check(direct.ok && direct.walk_plan.keep == res.walk_plan.keep && direct.walk_plan.ownership.size() == 2 &&
                direct.walk_plan.ownership[1] == plan::OwnershipPolicy::single_copy &&
                direct.walk_plan.ownership[0] == plan::OwnershipPolicy::keep_host_for_streaming,
            "a directly packed expert keeps sole device ownership while its streamed peer retains its source");
    }
    return best;
  };

  const auto base = run_case({0, 1}, {0, 0}, "R1 base", 2, 10.0, true);
  const auto swapped = run_case({1, 0}, {0, 0}, "R1 swapped decode", 1, 10.0, false);
  check(near(base.ms, swapped.ms), "R1 swapping decode identity leaves the optimum cost unchanged");
  // Decode expert fixed pageable, the other pinned: only keeping the decode expert pays off.
  run_case({0, 1}, {0, 1}, "R1 fixed-tier asymmetric", 2, 10.0, false);
  // Decode expert fixed pinned, the other pageable: masks 1 and 2 tie at 18 ms;
  // streaming the pageable expert costs 16 MiB traffic vs 8 MiB, so mask 2 wins.
  run_case({1, 0}, {0, 1}, "R1 fixed-tier tie", 2, 18.0, false);
  // Same decode flag on both, fixed tiers differ: only the tier tells them apart. Streaming the pinned expert costs
  // 8 MiB H2D (8 + 2 ms compute = 10 ms); streaming the pageable one stages 8 MiB first (18 ms); both streamed pull
  // 16 MiB (> 10 ms). Merged into one class, the search would keep expert 0 resident and miss the 10 ms plan.
  const auto tier_only = run_case({0, 0}, {0, 1}, "R1 fixed-tier only", 2, 10.0, false);
  const auto tier_only_swapped = run_case({0, 0}, {1, 0}, "R1 fixed-tier only swapped", 1, 10.0, false);
  check(near(tier_only.ms, tier_only_swapped.ms), "R1 swapping fixed-tier identity leaves the optimum cost unchanged");

  // Every per-object mask of the wrong length is refused by name instead of being dropped silently; a migration-source
  // split alone changes nothing priced yet.
  {
    ResidencySolverInput in;
    in.manifest = &m;
    in.shape.rows = 512;
    in.budgets.device_bytes = 20 * MiB;
    in.budgets.pinned_bytes = 128 * MiB;
    in.budgets.ram_bytes = 256 * MiB;
    in.fixed_host_pageable = {0, 0};
    in.decode_resident_in_other_phase = {0, 1};
    in.decode_held_peak_bytes = 8 * MiB;
    in.speeds.step_compute_ms = {1.0, 1.0};
    in.speeds.pcie_h2d_bytes_per_ms = double(MiB);
    in.speeds.pcie_d2h_bytes_per_ms = double(MiB);
    in.speeds.stage_bytes_per_ms = double(MiB);
    in.candidate_pull_ahead = {1};
    in.candidate_stage_ahead = {1};
    in.emit_hand_plan_json = false;
    in.held_granule_bytes = 2 * MiB;
    in.move_in_source = {1, 0};
    const auto sourced = plan::solve_prefill_residency(in);
    check(sourced.ok && sourced.exact && sourced.walk_plan.keep.size() == m.objects.size() &&
              sourced.walk_plan.keep[0] == Keep::streamed && sourced.walk_plan.keep[1] == Keep::resident &&
              near(sourced.timing.total_ms, base.ms),
          "R1 a move_in_source split keeps the base optimum (sources are not priced yet)");
    using Mask = std::vector<uint8_t> ResidencySolverInput::*;
    const std::pair<const char*, Mask> masks[] = {
        {"moves_off_device_in_other_phase", &ResidencySolverInput::moves_off_device_in_other_phase},
        {"pinned_in_other_phase", &ResidencySolverInput::pinned_in_other_phase},
        {"decode_resident_in_other_phase", &ResidencySolverInput::decode_resident_in_other_phase},
        {"fixed_host_pageable", &ResidencySolverInput::fixed_host_pageable},
        {"must_be_resident", &ResidencySolverInput::must_be_resident},
        {"move_in_source", &ResidencySolverInput::move_in_source},
    };
    for (const auto& [name, mask] : masks) {
      ResidencySolverInput bad = in;
      bad.*mask = {0, 0, 0};
      const auto r = plan::solve_prefill_residency(bad);
      check(!r.ok && r.error.find(name) != std::string::npos,
            std::string("R1 a 3-entry ") + name + " on a 2-object manifest is refused by name");
    }
    // The solver indexes every per-object vector by object id, so an id that is not its own index (negative, past
    // the end, or a duplicate) is refused before any lookup.
    for (const int bad_id : {-1, 2, 0}) {
      ResourceManifest bad_m = m;
      bad_m.objects[1].id = bad_id;
      ResidencySolverInput bad = in;
      bad.manifest = &bad_m;
      const auto r = plan::solve_prefill_residency(bad);
      check(!r.ok && r.error.find("object ids must equal their index") != std::string::npos,
            "R1 object 1 with id " + std::to_string(bad_id) + " is refused, not indexed");
    }
  }
}

void test_pinned_tier_shrinks_stage_ring() {
  // Large embed (512 B) + four 256 B layers (aligned to kStreamArenaAlignBytes=256 so 0 alignment slack).
  // Device budget = exact floor (512 + 256 + 10 = 778 B) -> 0 spare VRAM for any resident weight.
  // Pinned budget = 1100 B:
  //   - If all weights are pageable: stage_ring = 2 * 512 = 1024 B (fits, slow staging of 1536 B).
  //   - If embed (512 B) is pinned and layers are pageable: pinned = 512 + 2 * 256 = 1024 B <= 1100 B
  //     (shrinks stage_ring from 1024 B to 512 B AND eliminates 512 B of startup embed staging!).
  ResourceManifest m;
  const int emb = add_obj(m, "embed", ObjectKind::embed_weights, OwnerKind::model, 0, 512);
  int w[4];
  for (int i = 0; i < 4; ++i) w[i] = add_obj(m, "w", ObjectKind::dense_weights, OwnerKind::layer, i, 256);
  m.steps.push_back(make_step("embed", StepKind::embed, -1, -1, 16, 10, {{emb, 0, 512, Access::read}}));
  for (int i = 0; i < 4; ++i)
    m.steps.push_back(make_step("layer", StepKind::layer, i, i, 16, 10, {{w[i], 0, 256, Access::read}}));

  const auto floor_wr = plan::walk(m, plan::floor_plan(m));
  ResidencySolverInput in;
  in.manifest = &m;
  in.shape = {16, ManifestOrder::layer_by_layer, 16};
  in.budgets.device_bytes = floor_wr.arena_peak_bytes;  // exact floor: 0 spare VRAM for resident weights
  in.budgets.pinned_bytes = 1100;
  in.budgets.ram_bytes = 4096;
  in.speeds.step_compute_ms = {10.0, 20.0, 20.0, 20.0, 20.0};
  in.speeds.pcie_h2d_bytes_per_ms = 50.0;
  in.speeds.pcie_d2h_bytes_per_ms = 50.0;
  in.speeds.stage_bytes_per_ms = 25.0;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.held_granule_bytes = 1;

  const auto res = plan::solve_prefill_residency(in);
  check(res.ok, "solver finds pinned-embed + pageable-layers solution under tight pinned budget: " + res.error);
  check(res.walk_plan.keep[size_t(emb)] == Keep::streamed && res.walk_plan.host_pageable[size_t(emb)] == 0,
        "oversized embed is kept pinned to shrink stage_ring from 1024 B to 512 B");
  check(res.walk_result.stage_ring_bytes == 512 && res.pinned_peak_bytes <= 1100,
        "stage_ring shrank to 512 B and fits within 1100 B pinned budget");
  verify_json_roundtrip_and_fit(m, res, in.budgets, "stage_ring_shrink");
}

// Six layers, each streaming its weights and its K/V.  With the K/V in pageable memory the plan is one byte over the
// pinned budget, so weights have to follow it there: no more of them than that, and the K/V stays where it is (pinned
// again, its bytes were paid for with every weight).
void test_spilled_kv_stays_pageable_beside_split_weights() {
  constexpr int kLayers = 6;
  ResourceManifest m;
  std::vector<int> weights, kv;
  std::vector<double> compute;
  for (int i = 0; i < kLayers; ++i) {
    weights.push_back(add_obj(m, "w", ObjectKind::dense_weights, OwnerKind::layer, i, 1024));
    kv.push_back(add_obj(m, "kv", ObjectKind::kv_exact, OwnerKind::visit, i, 512, 0, true));
    m.steps.push_back(make_step("layer", StepKind::layer, i, i, 16, 10,
                                {{weights.back(), 0, 1024, Access::read}, {kv.back(), 0, 512, Access::read_write, 512}}));
    compute.push_back(20.0);
  }
  ResidencySolverInput in;
  in.manifest = &m;
  in.shape = {16, ManifestOrder::layer_by_layer, 16};
  in.budgets.device_bytes = plan::walk(m, plan::floor_plan(m)).arena_peak_bytes;  // nothing stays on the device
  in.budgets.ram_bytes = 1 << 20;
  in.speeds.step_compute_ms = compute;
  in.speeds.pcie_h2d_bytes_per_ms = 50.0;
  in.speeds.pcie_d2h_bytes_per_ms = 50.0;
  in.speeds.stage_bytes_per_ms = 25.0;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.held_granule_bytes = 1;

  const auto count_pageable = [](const ResidencySolverResult& r, const std::vector<int>& ids) {
    return std::count_if(ids.begin(), ids.end(), [&](int id) { return r.walk_plan.host_pageable[size_t(id)] != 0; });
  };
  in.budgets.pinned_bytes = plan::solve_prefill_residency(in).pinned_peak_bytes - 1;
  const auto kv_spilled = plan::solve_prefill_residency(in);
  check(kv_spilled.ok && count_pageable(kv_spilled, kv) == kLayers && count_pageable(kv_spilled, weights) == 0,
        "one byte short of all pinned: the K/V alone moves to pageable memory (" + kv_spilled.error + ")");

  in.budgets.pinned_bytes = kv_spilled.pinned_peak_bytes - 1;
  const auto both = plan::solve_prefill_residency(in);
  const auto moved = count_pageable(both, weights);
  check(both.ok && count_pageable(both, kv) == kLayers,
        "one byte short of that: the K/V stays pageable, " + std::to_string(count_pageable(both, kv)) + " of " +
            std::to_string(kLayers) + " (" + both.error + ")");
  check(both.ok && moved >= 1 && moved < kLayers,
        "the weights that close the shortfall move, not every one: " + std::to_string(moved));
  verify_json_roundtrip_and_fit(m, both, in.budgets, "spilled K/V beside split weights");
}

// The previous prompt's ring (1024 B, everything staged) is held: the solver keeps it and places the pinned weights
// around it, rather than pinning the embed to shrink the ring to 512 B (which a backend at its pinned ceiling can only
// do by freeing the ring and page-locking a new one, every prompt).  The kept ring is not priced as an allocation.
void test_held_stage_ring_is_kept() {
  ResourceManifest m;
  const int emb = add_obj(m, "embed", ObjectKind::embed_weights, OwnerKind::model, 0, 512);
  int w[4];
  for (int i = 0; i < 4; ++i) w[i] = add_obj(m, "w", ObjectKind::dense_weights, OwnerKind::layer, i, 256);
  m.steps.push_back(make_step("embed", StepKind::embed, -1, -1, 16, 10, {{emb, 0, 512, Access::read}}));
  for (int i = 0; i < 4; ++i)
    m.steps.push_back(make_step("layer", StepKind::layer, i, i, 16, 10, {{w[i], 0, 256, Access::read}}));

  const auto floor_wr = plan::walk(m, plan::floor_plan(m));
  ResidencySolverInput in;
  in.manifest = &m;
  in.shape = {16, ManifestOrder::layer_by_layer, 16};
  in.budgets.device_bytes = floor_wr.arena_peak_bytes;
  in.budgets.pinned_bytes = 1100;
  in.budgets.ram_bytes = 4096;
  in.speeds.step_compute_ms = {10.0, 20.0, 20.0, 20.0, 20.0};
  in.speeds.pcie_h2d_bytes_per_ms = 50.0;
  in.speeds.pcie_d2h_bytes_per_ms = 50.0;
  in.speeds.stage_bytes_per_ms = 25.0;
  in.speeds.host_pin_alloc_bytes_per_ms = 1.0;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.held_granule_bytes = 1;
  in.price_move_in = true;

  const auto fresh = plan::solve_prefill_residency(in);
  check(fresh.ok && fresh.walk_result.stage_ring_bytes == 512 && fresh.timing.move_in.stage_ring_alloc_bytes == 512,
        "with no ring held the embed is pinned and a 512 B ring is page-locked: " + fresh.error);

  in.stage_ring_floor_bytes = 1024;
  const auto kept = plan::solve_prefill_residency(in);
  check(kept.ok, "a held ring leaves a plan: " + kept.error);
  check(kept.walk_result.stage_ring_bytes == 1024 && kept.walk_result.stage_ring_floor_bytes == 1024,
        "the held ring is kept");
  check(kept.walk_plan.host_pageable[size_t(emb)] == 1 && kept.pinned_peak_bytes <= in.budgets.pinned_bytes,
        "the pinned weights fit around the kept ring (the embed stays pageable)");
  check(kept.timing.move_in.stage_ring_alloc_bytes == 0, "the kept ring is not priced as a new allocation");
}

void test_tight_ram_solved_by_gpu_residency() {
  // 4 layers of 200 B each (800 B model). RAM budget = 500 B -> streaming all 4 layers (800 B host) does NOT fit RAM!
  // With ample VRAM and moves_off_device_in_other_phase = 0, keeping >= 2 layers resident cuts host RAM to <= 400 B.
  // If moves_off_device_in_other_phase = 1 for ALL 4 layers, then NO residency can drop host RAM below 800 B -> refused!
  ResourceManifest m;
  int w[4];
  for (int i = 0; i < 4; ++i) w[i] = add_obj(m, "w", ObjectKind::dense_weights, OwnerKind::layer, i, 200);
  for (int i = 0; i < 4; ++i)
    m.steps.push_back(make_step("l", StepKind::layer, i, i, 16, 10, {{w[i], 0, 200, Access::read}}));

  ResidencySolverInput in;
  in.manifest = &m;
  in.shape = {16, ManifestOrder::layer_by_layer, 16};
  in.budgets.device_bytes = 2000;
  in.budgets.pinned_bytes = 500;
  in.budgets.ram_bytes = 500;
  in.held_granule_bytes = 1;
  in.speeds.step_compute_ms = {10.0, 10.0, 10.0, 10.0};
  in.speeds.pcie_h2d_bytes_per_ms = 50.0;
  in.speeds.pcie_d2h_bytes_per_ms = 50.0;
  in.speeds.stage_bytes_per_ms = 25.0;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};

  const auto res_single = plan::solve_prefill_residency(in);
  check(res_single.ok && res_single.private_host_ram_bytes == 0 && res_single.resident_weight_bytes == 800,
        "tight RAM solved by keeping weights resident on GPU with zero host copy");
  verify_json_roundtrip_and_fit(m, res_single, in.budgets, "tight_ram_resident");

  in.moves_off_device_in_other_phase.assign(m.objects.size(), 1);
  const auto res_evicted = plan::solve_prefill_residency(in);
  check(!res_evicted.ok, "if another phase moves all weights off GPU, 800 B host copy cannot fit 500 B RAM -> refused");
}

void test_monotonic_device_budget_sweep_synthetic() {
  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.order = ManifestOrder::layer_by_layer;
  req.rows = 1024;
  req.pass_rows = 1024;
  req.sub_rows = 1024;
  req.context = 1280;
  // 2 expert groups of 8 a layer: 32768 B each.
  const ResourceManifest m =
      test::inkling_manifest(test::paged_inkling_layout(/*layer_expert_bytes=*/65536, /*push_every_pass=*/false), req);
  const auto floor_wr = plan::walk(m, plan::floor_plan(m));
  check(floor_wr.valid, "synthetic inkling floor walk valid");

  ResidencySolverInput in;
  in.manifest = &m;
  in.shape = {1024, ManifestOrder::layer_by_layer, 1024};
  in.budgets.pinned_bytes = floor_wr.host_peak_bytes + 1024 * 1024;
  in.budgets.ram_bytes = floor_wr.host_bytes_ever_needed + 4 * 1024 * 1024;
  in.speeds.step_compute_ms.assign(m.steps.size(), 10.0);
  in.speeds.step_compute_ms.front() = 0.5;  // short embed step -> startup + L0 stall
  in.speeds.step_compute_ms.back() = 0.5;   // short head step
  in.speeds.pcie_h2d_bytes_per_ms = 20000.0;
  in.speeds.pcie_d2h_bytes_per_ms = 20000.0;
  in.speeds.stage_bytes_per_ms = 10000.0;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.held_granule_bytes = 1;

  // Sweep device budget from generous down to below floor.
  const uint64_t hi = floor_wr.arena_peak_bytes + 512 * 1024;
  const uint64_t lo = floor_wr.arena_peak_bytes;
  uint64_t prev_res_bytes = UINT64_MAX;
  double prev_ms = 0.0;
  const int steps = 10;
  for (int i = 0; i <= steps; ++i) {
    const uint64_t budget = hi - uint64_t((hi - lo) * i / steps);
    in.budgets.device_bytes = budget;
    const auto res = plan::solve_prefill_residency(in);
    check(res.ok, "synthetic sweep budget " + std::to_string(budget) + " fits (" + res.error + ")");
    verify_json_roundtrip_and_fit(m, res, in.budgets, "synthetic_sweep");
    check(res.resident_weight_bytes <= prev_res_bytes,
          "shrinking device budget moves weights from resident to streamed monotonically");
    check(res.timing.total_ms + 1e-6 >= prev_ms,
          "shrinking device budget never yields a strictly faster plan than a larger budget");
    prev_res_bytes = res.resident_weight_bytes;
    prev_ms = res.timing.total_ms;
  }

  // Strictly below floor: must refuse, never return an overflowing plan.
  in.budgets.device_bytes = floor_wr.arena_peak_bytes > 4096 ? (floor_wr.arena_peak_bytes - 4096) : 1;
  const auto refused = plan::solve_prefill_residency(in);
  check(!refused.ok, "device budget below floor is refused cleanly (never yields a plan that does not fit)");
}

void test_slice_boundary() {
  auto full_widths = [](int rows, int max_width, plan::LayerSliceLimits limits) {
    std::vector<int> widths;
    for (const auto& sh : plan::default_candidate_shapes(rows, 16, max_width, limits)) {
      if (sh.pass_rows == 0 && sh.order == ManifestOrder::layer_by_layer) widths.push_back(sh.sub_rows);
    }
    return widths;
  };
  check(full_widths(1024, 256, {4, 16}) == std::vector<int>{256}, "exact power-of-two boundary appears once");
  check(full_widths(1025, 512, {4, 16}) == std::vector<int>({512, 272}),
        "one extra row retains an aligned full-pass alternative");
  check(full_widths(1025, 256, {4, 16}) == std::vector<int>{256},
        "past the slice count at the cap: the pass is cut at the cap (5 sub-passes), alignment never past it");
  check(full_widths(1025, 250, {4, 16}) == std::vector<int>{240}, "an unaligned cap: its aligned width");
  check(full_widths(1025, 512, {1, 16}).empty(), "pass-by-pass admission excludes multi-slice shapes");
  check(full_widths(1025, 512, {}) == std::vector<int>({512, 256, 128, 64, 32, 16}),
        "unrestricted search preserves the default width grid");
  check(full_widths(813, 512, {3, 16}) == std::vector<int>({512, 272}),
        "the boundary follows the slice count and row alignment");
}

// A long prompt's layer-major passes hold as many sub-passes as their rows need at the kernel cap (kSearchSlices bounds
// how far a kernel narrows below its pass, never the pass): with kernels of 4,096 rows a 128K prompt has a pass of all
// its rows (32 sub-passes, one trip over the streamed weights), where a ceiling of 8 sub-passes left passes of 32K rows
// at most (4 trips).  A pass within 8 kernels of the cap keeps the kernels it had; the grid stays logarithmic.
void test_long_prompt_slices() {
  constexpr int kRows = 131072, kMin = 512, kKernel = 4096;
  auto pass_of = [](const HandPlanShape& sh) { return sh.pass_rows > 0 ? sh.pass_rows : sh.rows; };
  auto slices_of = [&](const HandPlanShape& sh) {
    return sh.order == ManifestOrder::layer_by_layer ? (pass_of(sh) + sh.sub_rows - 1) / sh.sub_rows : 1;
  };
  auto trips_of = [&](const HandPlanShape& sh) { return (sh.rows + pass_of(sh) - 1) / pass_of(sh); };
  const auto shapes = plan::default_candidate_shapes(kRows, kMin, kKernel, {plan::kSearchSlices, 1});
  int most_slices = 0, fewest_trips = INT32_MAX;
  bool whole = false;
  for (const auto& sh : shapes) {
    most_slices = std::max(most_slices, slices_of(sh));
    fewest_trips = std::min(fewest_trips, trips_of(sh));
    whole = whole || (sh.order == ManifestOrder::layer_by_layer && sh.pass_rows == 0 && sh.sub_rows == kKernel);
    check(sh.sub_rows <= kKernel && (sh.order == ManifestOrder::layer_by_layer || pass_of(sh) <= kKernel),
          "every candidate's kernel is within the 4,096-row cap");
    // Past 8 sub-passes only where the cap makes a pass need them, and then at the cap's width.
    const bool cut_at_cap = pass_of(sh) > plan::kSearchSlices * kKernel && sh.sub_rows == kKernel;
    check(slices_of(sh) <= plan::kSearchSlices || cut_at_cap,
          "more than 8 sub-passes only for a pass wider than 8 kernels of the cap, cut at the cap");
  }
  check(whole && fewest_trips == 1 && most_slices == kRows / kKernel,
        "128K rows: one pass of all of them, 32 sub-passes of 4,096 rows (" + std::to_string(most_slices) + ")");
  // Within the cap the kernels are what they were: a 4K prompt at a 4,096-row cap cuts its pass into at most 8.
  {
    std::vector<int> subs;
    for (const auto& sh : plan::default_candidate_shapes(4096, 256, 4096, {plan::kSearchSlices, 1}))
      if (sh.order == ManifestOrder::layer_by_layer && sh.pass_rows == 0) subs.push_back(sh.sub_rows);
    check(subs == std::vector<int>({2048, 1024, 512}), "a 4K prompt's whole-pass kernels: halves down to an eighth");
  }
  // The pass-by-pass domain (an unaligned start, a backend without layer-major passes) stays pass-by-pass, past the cap
  // too.
  for (const auto& sh : plan::default_candidate_shapes(kRows, kMin, kKernel, {plan::kPassByPass, 1}))
    check(sh.order == ManifestOrder::pass_by_pass, "pass-by-pass limits keep layer-major shapes out");
  // The search stays bounded: power-of-two pass widths, and as many kernel widths each, at 1M rows too.
  for (const int rows : {kRows, 1 << 20}) {
    for (const int kernel : {kKernel, 16384}) {
      for (const int count : {plan::kSearchSlices, plan::kAnySlices}) {
        const auto grid = plan::default_candidate_shapes(rows, kMin, kernel, {count, 64});
        const int widths = int(std::bit_width(unsigned(rows / kMin))) + 1;  // rows down to kMin, and rows itself
        std::set<std::tuple<int, int, int>> seen;
        bool cut_whole = false;
        for (const auto& sh : grid) {
          seen.insert({int(sh.order), sh.sub_rows, sh.pass_rows});
          cut_whole = cut_whole || (sh.order == ManifestOrder::layer_by_layer && sh.pass_rows == 0);
          check(sh.order == ManifestOrder::pass_by_pass || sh.sub_rows % 64 == 0,
                "every kernel width keeps the 64-row alignment");
        }
        check(cut_whole && seen.size() == grid.size() && int(grid.size()) <= widths * widths,
              std::to_string(rows) + " rows, kernels of " + std::to_string(kernel) + ", limit " +
                  std::to_string(count) + ": " + std::to_string(grid.size()) +
                  " distinct shapes within the grid's square, a layer-major pass of all the rows among them");
      }
    }
  }
}

// Verifies joint shape (pass_rows x sub_rows) + residency trade-off and pass_rows JSON round-trip.
void test_joint_shape_and_residency_tradeoff() {
  // Helper: build a synthetic 2-layer manifest whose workspace scales linearly with step rows and whose
  // per-row compute is faster at wider step rows (simulating GEMM saturation).
  auto build_m = [](const HandPlanShape& sh) -> ResourceManifest {
    const int total = sh.rows;
    const int pr = (sh.pass_rows > 0 && sh.pass_rows < total) ? sh.pass_rows : total;
    const int sr = (sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 && sh.sub_rows < pr) ? sh.sub_rows : pr;
    const int chunks = (total + pr - 1) / pr;
    const int slices = (pr + sr - 1) / sr;
    ResourceManifest m;
    // 2 layer weights (256 KiB each) + 1 embed (256 KiB).
    auto add_w = [&](int id, ObjectKind kind, OwnerKind ok, int oidx, const char* name) {
      interfaces::ResourceObject o;
      o.id = id;
      o.name = name;
      o.kind = kind;
      o.owner = {ok, oidx};
      o.bytes = 256ull << 10;
      o.slices = 1;
      o.persistent = false;
      m.objects.push_back(std::move(o));
    };
    add_w(0, ObjectKind::embed_weights, OwnerKind::model, 0, "embed");
    add_w(1, ObjectKind::dense_weights, OwnerKind::layer, 0, "L0");
    add_w(2, ObjectKind::dense_weights, OwnerKind::layer, 1, "L1");
    for (int c = 0; c < chunks; ++c) {
      for (int s = 0; s < slices; ++s) {
        ResourceStep em;
        em.kind = StepKind::embed;
        em.name = "embed c" + std::to_string(c) + " s" + std::to_string(s);
        em.chunk = c;
        em.slice = s;
        em.rows = sr;
        em.uses.push_back({0, 0, 256ull << 10, Access::read, 0, 0, 0, 0});
        em.workspace_ops = {{"ws", uint64_t(sr) * 128ull, {{"ws", uint64_t(sr) * 128ull}}}};
        m.steps.push_back(std::move(em));
      }
      for (int l = 0; l < 2; ++l) {
        for (int s = 0; s < slices; ++s) {
          ResourceStep st;
          st.kind = StepKind::layer;
          st.name = "L" + std::to_string(l) + " c" + std::to_string(c) + " s" + std::to_string(s);
          st.visit = l;
          st.physical_layer = l;
          st.chunk = c;
          st.slice = s;
          st.rows = sr;
          st.uses.push_back({1 + l, 0, 256ull << 10, Access::read, 0, 0, 0, 0});
          st.workspace_ops = {{"ws", uint64_t(sr) * 256ull, {{"ws", uint64_t(sr) * 256ull}}}};
          m.steps.push_back(std::move(st));
        }
      }
    }
    return m;
  };
  auto build_sp = [](const ResourceManifest& m, const HandPlanShape&, PrefillStepSpeeds* out, std::string*) -> bool {
    out->step_compute_ms.assign(m.steps.size(), 0.0);
    // Wider step rows are strictly faster per row: fixed 2.0 ms overhead per launch + 0.001 ms/row.
    for (size_t i = 0; i < m.steps.size(); ++i) {
      out->step_compute_ms[i] = 2.0 + 0.001 * double(m.steps[i].rows);
    }
    out->pcie_h2d_bytes_per_ms = 256.0 * 1024.0 / 0.5;  // 0.5 ms per 256 KiB weight (fast enough to hide behind compute)
    out->pcie_d2h_bytes_per_ms = out->pcie_h2d_bytes_per_ms;
    out->stage_bytes_per_ms = out->pcie_h2d_bytes_per_ms;
    return true;
  };

  // Case 1: Generous VRAM (2048 KiB) -> solver prefers widest single-pass shape (4096 rows, 1024 KiB ws) over narrower.
  ResidencySolverInput in;
  in.shape.rows = 4096;
  in.min_shape_rows = 1024;
  in.build_manifest = build_m;
  in.build_speeds = build_sp;
  in.budgets.device_bytes = 2048ull << 10;
  in.budgets.pinned_bytes = 4096ull << 10;
  in.budgets.ram_bytes = 8192ull << 10;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.held_granule_bytes = 1;
  const auto wide_res = plan::solve_prefill_residency(in);
  check(wide_res.ok, "joint wide solve succeeded (" + wide_res.error + ")");
  check(wide_res.evaluated_shapes.size() >= 4, "joint solve evaluated multiple candidate shapes");
  check(wide_res.hand_plan.shape.pass_rows == 0 && wide_res.hand_plan.shape.order == ManifestOrder::pass_by_pass,
        "joint solve picks widest single-pass shape when it fits");

  // Case 2: Tight VRAM (1152 KiB) -> 4096-row workspace (1024 KiB) + arena (512 KiB) = 1536 KiB overflows!
  // Solver must narrow to 2048-row width (512 KiB ws + 512 KiB arena = 1024 KiB <= 1152 KiB) and round-trip pass_rows.
  in.budgets.device_bytes = 1152ull << 10;
  const auto tight_res = plan::solve_prefill_residency(in);
  check(tight_res.ok, "joint tight solve succeeded by narrowing shape (" + tight_res.error + ")");
  check(tight_res.held_vram_bytes <= in.budgets.device_bytes, "narrowed shape fits tight device budget");
  check(tight_res.hand_plan.shape.pass_rows == 2048 || tight_res.hand_plan.shape.sub_rows == 2048,
        "narrowed shape chose 2048-row width");
  {
    const ResourceManifest tm = build_m(tight_res.hand_plan.shape);
    verify_json_roundtrip_and_fit(tm, tight_res, in.budgets, "joint_tight");
    ManifestRequest base;
    base.context = 4096;
    const ManifestRequest req = plan::hand_plan_request(tight_res.hand_plan, base);
    std::string serr;
    check(plan::check_hand_plan_shape(tight_res.hand_plan, req, &serr),
          "narrowed shape passes check_hand_plan_shape (" + serr + ")");
  }

  // Case 3: max_shape_rows cap (like CUDA kMaxPrefillRows = 16384) filters shapes with step rows > cap.
  in.budgets.device_bytes = 2048ull << 10;
  in.max_shape_rows = 2048;
  const auto capped_res = plan::solve_prefill_residency(in);
  check(capped_res.ok, "joint capped solve succeeded (" + capped_res.error + ")");
  for (const auto& s : capped_res.evaluated_shapes) {
    const int pr = (s.shape.pass_rows > 0 && s.shape.pass_rows < s.shape.rows) ? s.shape.pass_rows : s.shape.rows;
    const int step_r =
        (s.shape.order == ManifestOrder::layer_by_layer && s.shape.sub_rows > 0 && s.shape.sub_rows < pr)
            ? s.shape.sub_rows
            : pr;
    check(step_r <= 2048, "max_shape_rows cap excludes shapes exceeding cap");
  }
}

// Verifies per-row_result hold_between_uses optimization, pinned peak elimination, and HandPlan JSON round-trip.
void test_row_result_hold_decision() {
  // 2-slice layer_by_layer manifest: embed + 2 layers, 2 slices each -> row_result objects have a 1-step gap
  // between slice 0 write and slice 0 read (while slice 1 runs).
  ResourceManifest m;
  auto add_obj_ex = [&](int id, const char* name, ObjectKind kind, OwnerKind ok, int oidx, uint64_t bytes, int slices) {
    ResourceObject o;
    o.id = id;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, oidx};
    o.bytes = bytes;
    o.slices = slices;
    o.persistent = false;
    m.objects.push_back(std::move(o));
  };
  add_obj_ex(0, "embed_w", ObjectKind::embed_weights, OwnerKind::model, 0, 256ull << 10, 1);
  add_obj_ex(1, "L0_w", ObjectKind::dense_weights, OwnerKind::layer, 0, 256ull << 10, 1);
  add_obj_ex(2, "L1_w", ObjectKind::dense_weights, OwnerKind::layer, 1, 256ull << 10, 1);
  add_obj_ex(3, "h0", ObjectKind::row_result, OwnerKind::model, 0, 512ull << 10, 2);
  add_obj_ex(4, "h1", ObjectKind::row_result, OwnerKind::visit, 0, 512ull << 10, 2);

  auto add_slice = [&](StepKind sk, const char* name, int visit, int phys, int slice, int w_id, int r_rr, int w_rr) {
    ResourceStep st;
    st.kind = sk;
    st.name = name;
    st.visit = visit;
    st.physical_layer = phys;
    st.slice = slice;
    st.rows = 64;
    st.uses.push_back({w_id, 0, 256ull << 10, Access::read, 0, 0, 0, 0});
    if (r_rr >= 0) st.uses.push_back({r_rr, slice, 256ull << 10, Access::read, 0, 0, uint64_t(slice) * (256ull << 10), 0});
    if (w_rr >= 0)
      st.uses.push_back({w_rr, slice, 256ull << 10, Access::write, 256ull << 10, 0, uint64_t(slice) * (256ull << 10),
                         uint64_t(slice) * (256ull << 10)});
    st.workspace_ops = {{"ws", 128ull << 10, {{"ws", 128ull << 10}}}};
    m.steps.push_back(std::move(st));
  };
  // Embed writes h0 (slices 0, 1); L0 reads h0 and writes h1 (slices 0, 1); L1 reads h0 and h1 (slices 0, 1).
  add_slice(StepKind::embed, "embed s0", -1, -1, 0, 0, -1, 3);
  add_slice(StepKind::embed, "embed s1", -1, -1, 1, 0, -1, 3);
  add_slice(StepKind::layer, "L0 s0", 0, 0, 0, 1, 3, 4);
  add_slice(StepKind::layer, "L0 s1", 0, 0, 1, 1, 3, 4);
  add_slice(StepKind::layer, "L1 s0", 1, 1, 0, 2, 4, -1);
  add_slice(StepKind::layer, "L1 s1", 1, 1, 1, 2, 4, -1);
  // Also make L1 read h0 (bank read -> higher reuse on h0).
  m.steps[4].uses.push_back({3, 0, 256ull << 10, Access::read, 0, 0, 0, 0});
  m.steps[5].uses.push_back({3, 1, 256ull << 10, Access::read, 0, 0, 256ull << 10, 0});

  ResidencySolverInput in;
  in.manifest = &m;
  in.shape = {128, ManifestOrder::layer_by_layer, 64};
  in.budgets.device_bytes = 2560ull << 10;
  in.budgets.pinned_bytes = 4096ull << 10;
  in.budgets.ram_bytes = 8192ull << 10;
  in.speeds.step_compute_ms.assign(m.steps.size(), 1.0);
  in.speeds.pcie_h2d_bytes_per_ms = 256.0 * 1024.0 / 2.0;  // 2 ms per 256 KiB -> spills stall compute
  in.speeds.pcie_d2h_bytes_per_ms = in.speeds.pcie_h2d_bytes_per_ms;
  in.speeds.stage_bytes_per_ms = in.speeds.pcie_h2d_bytes_per_ms;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.held_granule_bytes = 1;

  // Fixed spill baseline (optimize_row_result_hold = false).
  in.optimize_row_result_hold = false;
  const auto spilled = plan::solve_prefill_residency(in);
  check(spilled.ok, "row_result spill baseline solved (" + spilled.error + ")");
  check(spilled.walk_result.d2h_total > 0, "spilled row_result incurs D2H write-backs");
  check(spilled.row_result_pinned_peak_bytes > 0, "spilled row_result counts against pinned host peak");

  // Solver-decided hold (optimize_row_result_hold = true).
  in.optimize_row_result_hold = true;
  const auto held = plan::solve_prefill_residency(in);
  check(held.ok, "row_result hold solve succeeded (" + held.error + ")");
  check(held.held_row_result_objects == 2 && held.spilled_row_result_objects == 0,
        "solver holds both row_result objects when VRAM permits");
  check(held.walk_result.d2h_total == 0, "holding all row_result eliminates D2H completely");
  check(held.row_result_pinned_peak_bytes == 0, "holding all row_result eliminates row_result pinned host peak");
  check(held.timing.total_ms < spilled.timing.total_ms, "holding row_result strictly speeds up prefill");
  verify_json_roundtrip_and_fit(m, held, in.budgets, "row_result_hold");

  // 3-slice manifest where holding a row_result spans an extra idle step and competes directly for VRAM:
  // verify partial hold (mixed hold_between_uses = 1 on one object, 0 on another) and JSON round-trip.
  ResourceManifest m3;
  auto add3 = [&](int id, const char* name, ObjectKind kind, OwnerKind ok, int oidx, uint64_t bytes, int slices) {
    ResourceObject o;
    o.id = id;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, oidx};
    o.bytes = bytes;
    o.slices = slices;
    o.persistent = false;
    m3.objects.push_back(std::move(o));
  };
  add3(0, "embed_w", ObjectKind::embed_weights, OwnerKind::model, 0, 256ull << 10, 1);
  add3(1, "L0_w", ObjectKind::dense_weights, OwnerKind::layer, 0, 256ull << 10, 1);
  add3(2, "L1_w", ObjectKind::dense_weights, OwnerKind::layer, 1, 256ull << 10, 1);
  add3(3, "h0", ObjectKind::row_result, OwnerKind::model, 0, 768ull << 10, 3);
  add3(4, "h1", ObjectKind::row_result, OwnerKind::visit, 0, 768ull << 10, 3);
  auto add_s3 = [&](StepKind sk, const char* name, int visit, int phys, int slice, int w_id, int r_rr, int w_rr) {
    ResourceStep st;
    st.kind = sk;
    st.name = name;
    st.visit = visit;
    st.physical_layer = phys;
    st.slice = slice;
    st.rows = 64;
    st.uses.push_back({w_id, 0, 256ull << 10, Access::read, 0, 0, 0, 0});
    if (r_rr >= 0) st.uses.push_back({r_rr, slice, 256ull << 10, Access::read, 0, 0, uint64_t(slice) * (256ull << 10), 0});
    if (w_rr >= 0)
      st.uses.push_back({w_rr, slice, 256ull << 10, Access::write, 256ull << 10, 0, uint64_t(slice) * (256ull << 10),
                         uint64_t(slice) * (256ull << 10)});
    st.workspace_ops = {{"ws", 128ull << 10, {{"ws", 128ull << 10}}}};
    m3.steps.push_back(std::move(st));
  };
  for (int s = 0; s < 3; ++s) add_s3(StepKind::embed, "embed", -1, -1, s, 0, -1, 3);
  for (int s = 0; s < 3; ++s) add_s3(StepKind::layer, "L0", 0, 0, s, 1, 3, 4);
  for (int s = 0; s < 3; ++s) {
    add_s3(StepKind::layer, "L1", 1, 1, s, 2, 4, -1);
    m3.steps.back().uses.push_back({3, s, 256ull << 10, Access::read, 0, 0, uint64_t(s) * (256ull << 10), 0});
  }
  plan::WalkPlan wp_h0 = plan::floor_plan(m3);
  wp_h0.hold_between_uses.assign(m3.objects.size(), 0);
  wp_h0.hold_between_uses[3] = 1;
  plan::WalkPlan wp_both = wp_h0;
  wp_both.hold_between_uses[4] = 1;
  plan::WalkOptions wo1;
  wo1.held_granule_bytes = 1;
  const uint64_t held_h0 = plan::walk(m3, wp_h0, wo1).arena_peak_bytes;
  const uint64_t held_both = plan::walk(m3, wp_both, wo1).arena_peak_bytes;
  check(held_both > held_h0, "3-slice holding both row_results requires strictly more held VRAM than holding one");

  ResidencySolverInput in3 = in;
  in3.manifest = &m3;
  in3.shape = {192, ManifestOrder::layer_by_layer, 64};
  in3.budgets.device_bytes = held_h0;  // fits holding h0, refuses holding both h0 and h1
  in3.speeds.step_compute_ms.assign(m3.steps.size(), 1.0);
  in3.optimize_row_result_hold = true;
  const auto mixed = plan::solve_prefill_residency(in3);
  check(mixed.ok, "3-slice tight-VRAM mixed row_result solve succeeded (" + mixed.error + ")");
  check(mixed.held_row_result_objects == 1 && mixed.spilled_row_result_objects == 1,
        "tight VRAM holds 1 row_result (h0) and spills 1 (h1)");
  check(mixed.walk_plan.hold_between_uses[3] == 1 && mixed.walk_plan.hold_between_uses[4] == 0,
        "solver chooses higher-reuse h0 to hold when only one fits");
  verify_json_roundtrip_and_fit(m3, mixed, in3.budgets, "row_result_mixed_hold");
}

// A drafter part the prompt never reads stays off the device for the pass: its pinned host copy is in the pinned peak
// the solve prices and reports, and a pinned budget short of it moves it to pageable memory rather than overrun.
void test_unread_weight_counts_its_host_copy() {
  ResourceManifest m;
  const int w0 = add_obj(m, "w0", ObjectKind::dense_weights, OwnerKind::layer, 0, 256);
  const int w1 = add_obj(m, "w1", ObjectKind::dense_weights, OwnerKind::layer, 1, 256);
  const int dr = add_obj(m, "drafter layer", ObjectKind::drafter_weights, OwnerKind::model, 0, 512);
  m.steps.push_back(make_step("l0", StepKind::layer, 0, 0, 16, 10, {{w0, 0, 256, Access::read}}));
  m.steps.push_back(make_step("l1", StepKind::layer, 1, 1, 16, 10, {{w1, 0, 256, Access::read}}));

  plan::WalkOptions fw_opt;
  fw_opt.held_granule_bytes = 1;
  const plan::WalkResult floor_wr = plan::walk(m, plan::floor_plan(m), fw_opt);
  ResidencySolverInput in;
  in.manifest = &m;
  in.shape = {16, ManifestOrder::pass_by_pass, 0, 0};
  in.budgets.device_bytes = floor_wr.held_peak_bytes;  // exact floor: no weight fits resident
  in.budgets.pinned_bytes = 4096;
  in.speeds.step_compute_ms = {1.0, 1.0};
  in.speeds.pcie_h2d_bytes_per_ms = 256.0;
  in.speeds.pcie_d2h_bytes_per_ms = 256.0;
  in.speeds.stage_bytes_per_ms = 128.0;
  in.held_granule_bytes = 1;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.fixed_host_pageable = {0, 0, 0};  // every host copy pinned

  const ResidencySolverResult res = plan::solve_prefill_residency(in);
  check(res.ok, "a prompt with an unread drafter part solves (" + res.error + ")");
  if (res.ok) {
    check(res.walk_plan.keep[size_t(dr)] == Keep::streamed, "the unread drafter part stays off the device");
    uint64_t pulled_pinned = 0;  // the read weights' pinned copies the solve streams
    for (int id : {w0, w1})
      if (res.walk_plan.keep[size_t(id)] == Keep::streamed) pulled_pinned += 256;
    check(res.pinned_peak_bytes == res.walk_result.host_peak_bytes && res.pinned_peak_bytes == 512 + pulled_pinned,
          "its pinned host copy is in the solve's pinned peak beside the pulled weights'");
  }

  // A pinned budget short of the drafter part's copy alone: nothing gains from the part being pinned and nothing stages
  // it, so it goes to pageable memory and the pulled weights keep their places, with no ring.  Live tiers
  // (fixed_host_pageable) and tiers the solve picks alike; live tiers move only in the analytical search (the exact
  // small-domain enumeration keeps them as they are).
  in.certify_small_domain = false;
  auto pageable = [](const ResidencySolverResult& r, int id) {
    return (size_t(id) < r.walk_plan.host_pageable.size() && r.walk_plan.host_pageable[size_t(id)] != 0) ||
           (size_t(id) < r.walk_plan.host_tier.size() && r.walk_plan.host_tier[size_t(id)] == FLYX_RES_HOST_PAGEABLE);
  };
  in.budgets.pinned_bytes = 256;
  for (const bool live_tiers : {true, false}) {
    in.fixed_host_pageable = live_tiers ? std::vector<uint8_t>{0, 0, 0} : std::vector<uint8_t>{};
    const std::string how = live_tiers ? " (live tiers)" : " (solved tiers)";
    const ResidencySolverResult tight = plan::solve_prefill_residency(in);
    check(tight.ok, "a pinned budget short of the unread drafter part's copy still solves" + how + ": " + tight.error);
    if (!tight.ok) continue;
    check(tight.walk_plan.keep[size_t(dr)] == Keep::streamed && pageable(tight, dr),
          "the unread drafter part's host copy goes to pageable memory" + how);
    check(!pageable(tight, w0) && !pageable(tight, w1), "the pulled weights stay on the device or pinned" + how);
    check(tight.pinned_peak_bytes <= 256 && tight.walk_result.stage_ring_bytes == 0,
          "the pinned peak fits the budget and the unread part needs no ring" + how);
    check(tight.walk_result.private_pageable_bytes >= 512, "its pageable copy counts in the private pageable bytes" + how);
  }
}

void test_pinned_in_other_phase_constraint() {
  ResourceManifest m;
  const int w0 = add_obj(m, "w0", ObjectKind::dense_weights, OwnerKind::layer, 0, 256);
  const int w1 = add_obj(m, "w1", ObjectKind::dense_weights, OwnerKind::layer, 1, 256);
  const int w2 = add_obj(m, "w2", ObjectKind::dense_weights, OwnerKind::layer, 2, 256);
  const int w3 = add_obj(m, "w3", ObjectKind::dense_weights, OwnerKind::layer, 3, 256);
  m.steps.push_back(make_step("l0", StepKind::layer, 0, 0, 16, 10, {{w0, 0, 256, Access::read}}));
  m.steps.push_back(make_step("l1", StepKind::layer, 1, 1, 16, 10, {{w1, 0, 256, Access::read}}));
  m.steps.push_back(make_step("l2", StepKind::layer, 2, 2, 16, 10, {{w2, 0, 256, Access::read}}));
  m.steps.push_back(make_step("l3", StepKind::layer, 3, 3, 16, 10, {{w3, 0, 256, Access::read}}));

  plan::WalkOptions fw_opt;
  fw_opt.held_granule_bytes = 1;
  const plan::WalkResult floor_wr = plan::walk(m, plan::floor_plan(m), fw_opt);

  PrefillStepSpeeds sp;
  sp.step_compute_ms = {1.0, 1.0, 1.0, 1.0};
  sp.pcie_h2d_bytes_per_ms = 256.0;
  sp.pcie_d2h_bytes_per_ms = 256.0;
  sp.stage_bytes_per_ms = 128.0;

  ResidencySolverInput in;
  in.manifest = &m;
  in.shape = {16, ManifestOrder::pass_by_pass, 0, 0};
  in.budgets.device_bytes = floor_wr.held_peak_bytes;  // exact floor: no weight fits resident
  in.budgets.pinned_bytes = 900;   // all-pinned=1024>900; w0 pinned(256) + stage_ring(512) = 768 <= 900
  in.speeds = sp;
  in.held_granule_bytes = 1;
  in.pinned_in_other_phase = {1, 0, 0, 0};  // w0 must stay pinned, remaining weights must go pageable
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};

  const ResidencySolverResult res = plan::solve_prefill_residency(in);
  check(res.ok, "solver keeps pinned_in_other_phase object w0 pinned while placing w1..w3 pageable (" + res.error + ")");
  if (res.ok) {
    check(res.walk_plan.keep[w0] == Keep::resident || res.walk_plan.host_pageable[w0] == 0,
          "pinned_in_other_phase w0 is never placed in pageable host RAM");
    check(res.streamed_pageable_weight_bytes == 768,
          "only non-session-pinned streamed weights w1..w3 move to pageable RAM");
  }
}

void test_real_inkling_model(const std::string& plans_dir) {
  const char* model_path = std::getenv("FLYX_HAND_PLAN_MODEL");
  if (!model_path || !*model_path) {
    std::printf("residency_solver_test: FLYX_HAND_PLAN_MODEL unset; real Inkling validation skipped\n");
    return;
  }
  std::string err;
  ModelFile file;
  check(file.open(model_path, &err), "real Inkling GGUF opens (" + err + ")");
  interfaces::ModelOptions mo;
  mo.speculative = false;
  mo.vision = false;
  auto model = interfaces::open_model(file, mo, &err);
  check(model != nullptr, "real Inkling model opens (" + err + ")");
  if (!model) return;

  HandPlan owner_plan;
  check(plan::load_hand_plan_file(plans_dir + "/inkling2-32k-ring2-pageable.json", &owner_plan, &err),
        "owner ring-2-pageable plan loads (" + err + ")");

  ManifestRequest base;
  base.context = 33280;
  const ManifestRequest req = plan::hand_plan_request(owner_plan, base);
  const ResourceManifest m = model->resource_manifest(req);
  check(!m.objects.empty() && !m.steps.empty(), "real Inkling 32K manifest built");

  // Build real 16 GB decode-layout off-GPU mask (matches c.shape.json: embed host_read, L0..L19 [1,128] resident,
  // L20..L23 [1,20] -> groups with expert_first >= 20 i.e. parts 3..15 host_read, head resident).
  std::vector<uint8_t> decode_off_gpu(m.objects.size(), 0);
  uint64_t total_model_weight_bytes = 0;
  uint64_t decode_off_gpu_total_bytes = 0;
  for (const auto& o : m.objects) {
    if (!plan::is_weight_object_kind(o.kind)) continue;
    total_model_weight_bytes += o.bytes;
    bool off_in_decode = false;
    if (o.kind == ObjectKind::embed_weights) {
      off_in_decode = true;
    } else if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && o.owner.index >= 20 &&
               o.expert_first >= 20) {
      off_in_decode = true;
    }
    if (off_in_decode) {
      decode_off_gpu[size_t(o.id)] = 1;
      decode_off_gpu_total_bytes += o.bytes;
    }
  }
  std::printf("\n=== Part 1: Real Inkling-2-Mini NVFP4 (total weights %.2f MiB = %.3f GB; decode off-GPU %.2f MiB = %.3f GB) ===\n",
              double(total_model_weight_bytes) / double(1ull << 20), double(total_model_weight_bytes) / 1e9,
              double(decode_off_gpu_total_bytes) / double(1ull << 20), double(decode_off_gpu_total_bytes) / 1e9);

  // Report owner's ring-2-pageable plan with N physical layers (0..N-1) resident, both single-phase and with decode layout.
  plan::WalkPlan owner_wp;
  check(plan::build_hand_plan_walk(owner_plan, m, &owner_wp, &err), "owner plan builds walk");
  plan::WalkOptions wo;
  wo.stage_bw_bytes_per_ms = 27700000.0;  // 27.7 GB/s measured on home
  // Arena = arena_peak_bytes (unrounded: residents + mapped stream arena); Held = held_peak_bytes (the
  // granule-rounded VRAM the pool holds, what check_hand_plan_fit compares with the device budget).
  std::printf("  N_res | Res(MiB) | Arena(MiB) | Held(MiB) | Single:HostEver(MiB) Pinned(MiB) Pageable(MiB) | "
              "WithDecode:OtherPhase(MiB) Pinned(MiB) Pageable(MiB) TotalHost(MiB)\n");
  for (int n_res : {0, 1, 2, 4, 8, 12, 16, 20, 24}) {
    plan::WalkPlan wp = owner_wp;
    for (const auto& o : m.objects) {
      if ((o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::expert_group) &&
          o.owner.kind == OwnerKind::layer && o.owner.index < n_res) {
        wp.keep[size_t(o.id)] = Keep::resident;
        wp.host_pageable[size_t(o.id)] = 0;
      }
    }
    const auto wr_single = plan::walk(m, wp, wo);
    wp.moves_off_device_in_other_phase = decode_off_gpu;
    const auto wr_dec = plan::walk(m, wp, wo);
    check(wr_single.valid && wr_dec.valid, "N_res=" + std::to_string(n_res) + " walks valid");
    std::printf("  %5d | %8.1f | %10.1f | %9.1f | %20.1f %11.1f %13.1f | %26.1f %11.1f %13.1f %14.1f\n", n_res,
                double(wr_single.resident_bytes) / double(1ull << 20),
                double(wr_single.arena_peak_bytes) / double(1ull << 20),
                double(wr_single.held_peak_bytes) / double(1ull << 20),
                double(wr_single.host_bytes_ever_needed) / double(1ull << 20),
                double(wr_single.host_peak_bytes) / double(1ull << 20),
                double(wr_single.pageable_bytes) / double(1ull << 20),
                double(wr_dec.other_phase_host_bytes) / double(1ull << 20),
                double(wr_dec.host_peak_bytes) / double(1ull << 20),
                double(wr_dec.pageable_bytes) / double(1ull << 20),
                double(wr_dec.host_peak_bytes + wr_dec.pageable_bytes) / double(1ull << 20));
  }
}

// tier_only: the pageable weights are named by WalkPlan::host_tier alone (host_pageable left empty), as the solver's
// three-tier plans name them; the return home must classify them exactly as host_pageable does.
void test_decode_transition_ttft_formula(bool tier_only) {
  ResourceManifest m;
  m.steps.resize(3);
  for (int i = 0; i < 3; ++i) m.steps[size_t(i)].name = "s" + std::to_string(i);

  auto add_obj = [&](int id, ObjectKind k, const char* nm, uint64_t bytes) {
    ResourceObject o;
    o.id = id;
    o.kind = k;
    o.name = nm;
    o.owner = {OwnerKind::visit, id};
    o.bytes = bytes;
    o.key = interfaces::default_object_key(k, o.owner, 0);
    m.objects.push_back(o);
  };
  constexpr uint64_t MiB = 1ull << 20;
  // Obj 0 (L0 dense, pageable): finished at step 0, fits inside headroom (overlapped -> 0 ms TTFT).
  add_obj(0, ObjectKind::dense_weights, "w0", 20 * MiB);
  // Obj 1 (L1 dense, pageable): finished at step 1, leftover after headroom consumed -> priced at min(copy, h2d).
  add_obj(1, ObjectKind::dense_weights, "w1", 20 * MiB);
  // Obj 2 (L2 dense, pinned): finished at step 2 -> priced at h2d.
  add_obj(2, ObjectKind::dense_weights, "w2", 10 * MiB);
  // Obj 3 (visit KV): reloaded before decode -> priced at h2d.
  add_obj(3, ObjectKind::kv_exact, "kv", 8 * MiB);

  for (int s = 0; s < 3; ++s) {
    interfaces::StepUse u;
    u.object = s;
    u.slice = 0;
    u.bytes = m.objects[size_t(s)].bytes;
    u.access = interfaces::Access::read;
    m.steps[size_t(s)].uses.push_back(u);
  }
  {
    interfaces::StepUse kvu;
    kvu.object = 3;
    kvu.slice = 0;
    kvu.bytes = 8 * MiB;
    kvu.access = interfaces::Access::read_write;
    kvu.write_bytes = 8 * MiB;
    m.steps[0].uses.push_back(kvu);
  }
  m.objects[3].persistent = true;

  plan::WalkPlan wp = plan::floor_plan(m);
  wp.pull_ahead = 1;
  wp.stage_ahead = 1;
  if (tier_only) {
    wp.host_tier = {int8_t(FLYX_RES_HOST_PAGEABLE), int8_t(FLYX_RES_HOST_PAGEABLE), int8_t(FLYX_RES_HOST_PINNED),
                    int8_t(FLYX_RES_HOST_PINNED)};
  } else {
    wp.host_pageable = {1, 1, 0, 0};
  }

  plan::WalkOptions wopt;
  wopt.held_granule_bytes = 2 * MiB;
  const plan::WalkResult wr = plan::walk(m, wp, wopt);
  check(wr.valid, "ttft test walk valid");

  plan::PrefillStepSpeeds sp;
  sp.step_compute_ms = {10.0, 10.0, 10.0};
  sp.pcie_h2d_bytes_per_ms = double(50 * MiB);  // 50 MiB/ms
  sp.pcie_d2h_bytes_per_ms = double(50 * MiB);
  sp.stage_bytes_per_ms = double(10 * MiB);
  sp.decode_pageable_copy_bytes_per_ms = double(20 * MiB);  // < h2d (50) -> pageable priced at 20 MiB/ms
  plan::VmmCostModel vmm;
  vmm.granule_bytes = 2 * MiB;
  vmm.map_ms_per_granule = 0.2;
  vmm.unmap_ms_per_granule = 0.3;
  vmm.access_ms_per_granule = 0.5;
  sp.vmm = vmm;  // 1.0 ms per 2 MiB granule for (map + unmap + access)

  plan::DecodeTransitionContext ctx;
  const std::vector<uint8_t> dec_res = {1, 1, 1, 1};
  ctx.decode_resident_in_other_phase = dec_res;
  ctx.decode_held_peak_bytes = wr.held_peak_bytes + 20 * MiB;  // exact 20 MiB headroom overlaps w0 only
  ctx.held_granule_bytes = 2 * MiB;

  const plan::PassTiming no_trans = plan::price_walk_pass(m, wp, wr, sp);
  const plan::PassTiming with_trans = plan::price_walk_pass(m, wp, wr, sp, &ctx);
  check(no_trans.valid && with_trans.valid, "ttft timing valid");
  check(with_trans.decode_only_weight_bytes == 50 * MiB, "decode_only = 50 MiB");
  check(with_trans.tail_overlapped_decode_bytes == 20 * MiB, "w0 overlapped in 20 MiB headroom");
  check(with_trans.non_overlappable_pageable_bytes == 20 * MiB, "w1 is non-overlappable pageable");
  check(with_trans.non_overlappable_pinned_bytes == 10 * MiB, "w2 is non-overlappable pinned");
  check(with_trans.kv_reload_bytes == 8 * MiB, "kv reload = 8 MiB");
  check(std::abs(with_trans.decode_copy_back_ms - (1.0 + 0.2)) < 1e-6,
        "pageable 20/20=1.0 ms + pinned 10/50=0.2 ms");
  check(std::abs(with_trans.kv_reload_ms - (8.0 / 50.0)) < 1e-6, "kv reload 8/50 ms");
  const uint64_t expect_gran = (20 * MiB + 10 * MiB + 8 * MiB + wr.stream_arena_bytes + 2 * MiB - 1) / (2 * MiB);
  check(std::abs(with_trans.transition_vmm_ms - double(expect_gran) * 1.0) < 1e-6, "transition VMM granules");
  check(std::abs(with_trans.pass_ms - no_trans.pass_ms) < 1e-6, "pass_ms unchanged");
  check(std::abs(with_trans.ttft_ms - (with_trans.pass_ms + with_trans.decode_copy_back_ms + with_trans.kv_reload_ms +
                                      with_trans.transition_vmm_ms)) < 1e-6,
        "ttft = pass + decode_copy_back + kv_reload + trans_vmm");
  check(std::abs(with_trans.total_ms - with_trans.ttft_ms) < 1e-6, "total_ms tracks ttft_ms");

  // Under the shared pre-mapped phase pool (pack_resident_weights_in_pool = true), pool VA granules stay mapped
  // across phase=0 <-> phase=1: returning to decode charges VMM only for fixed-VA KV reload + net pool growth
  // (decode_held_peak - prefill_held_peak), NOT for unmapping stream_arena or remapping non-overlapped weights;
  // similarly count_move_in(..., packed=true) charges 0 unmap granules and maps only net enter - leave growth.
  plan::DecodeTransitionContext packed_ctx = ctx;
  packed_ctx.pack_resident_weights_in_pool = true;
  const plan::PassTiming with_packed = plan::price_walk_pass(m, wp, wr, sp, &packed_ctx);
  check(with_packed.valid, "packed ttft timing valid");
  const uint64_t expect_packed_gran = (8 * MiB + 20 * MiB + 2 * MiB - 1) / (2 * MiB);  // kv_reload (8M) + pool_grow (20M)
  check(std::abs(with_packed.transition_vmm_ms - double(expect_packed_gran) * 1.0) < 1e-6,
        "packed transition VMM charges only kv_reload + net pool growth");
  check(with_packed.transition_vmm_ms < with_trans.transition_vmm_ms,
        "packed transition VMM is strictly smaller than unpacked per-object VMM");
  const std::vector<uint8_t> all_dev_copy(m.objects.size(), plan::kMoveInDeviceCopy);
  const plan::MoveInCost mi_packed = plan::count_move_in(m, wp, all_dev_copy, {}, {}, 2 * MiB, /*packed=*/true);
  const plan::MoveInCost mi_unpacked = plan::count_move_in(m, wp, all_dev_copy, {}, {}, 2 * MiB, /*packed=*/false);
  check(mi_packed.leave_bytes == 50 * MiB && mi_packed.unmap_granules == 0 && mi_packed.map_granules == 0,
        "packed move_in leaving weights into shared arena pays 0 VMM unmap/map granules");
  check(mi_unpacked.unmap_granules > 0, "unpacked move_in still charges unmap granules");
}

// ---- R2: host DDR shared by the staging thread and the PCIe copy stream (OFFLOAD_REFACTOR.md section 6) ----

constexpr double kR2MiB = double(1ull << 20);

struct R2Use {
  uint64_t mib = 0;       // 0: the step reads no streamed weight
  bool pageable = false;  // host home of the weight
  bool written = false;   // a persistent KV the step reads and writes back (D2H)
};

struct R2Pass {
  ResourceManifest m;
  plan::WalkPlan wp;
  plan::WalkResult wr;
  PrefillStepSpeeds sp;
};

// One step per entry of `uses` (512 rows, `compute_ms` each), every weight streamed. H2D and D2H run at 6 MiB/ms,
// staging at 3 MiB/ms, and the host DDR cap is `ddr_mib` MiB/ms (0 = off).
R2Pass r2_pass(const std::vector<R2Use>& uses, double compute_ms, int pull_ahead, int stage_ahead, double ddr_mib) {
  R2Pass p;
  std::vector<uint8_t> pageable;
  for (size_t s = 0; s < uses.size(); ++s) {
    const std::string name = "L" + std::to_string(s);
    std::vector<StepUse> step_uses;
    if (uses[s].mib > 0) {
      const uint64_t bytes = uses[s].mib << 20;
      // A written use is a visit's K/V, the state a plan pages.
      const int id = add_obj(p.m, "w", uses[s].written ? ObjectKind::kv_exact : ObjectKind::dense_weights,
                             uses[s].written ? OwnerKind::visit : OwnerKind::layer, int(s), bytes, 0, uses[s].written);
      StepUse u{id, 0, bytes, uses[s].written ? Access::read_write : Access::read};
      if (uses[s].written) u.write_bytes = bytes;
      step_uses.push_back(u);
      pageable.push_back(uses[s].pageable ? 1 : 0);
    }
    p.m.steps.push_back(make_step(name.c_str(), StepKind::layer, int(s), int(s), 512, 0, std::move(step_uses)));
  }
  p.wp = plan::floor_plan(p.m);
  p.wp.host_pageable = pageable;
  p.wp.pull_ahead = pull_ahead;
  p.wp.stage_ahead = stage_ahead;
  plan::WalkOptions wo;
  wo.stage_bw_bytes_per_ms = 3.0 * kR2MiB;
  p.wr = plan::walk(p.m, p.wp, wo);
  p.sp.step_compute_ms.assign(uses.size(), compute_ms);
  p.sp.pcie_h2d_bytes_per_ms = 6.0 * kR2MiB;
  p.sp.pcie_d2h_bytes_per_ms = 6.0 * kR2MiB;
  p.sp.stage_bytes_per_ms = 3.0 * kR2MiB;
  p.sp.host_ddr_bytes_per_ms = ddr_mib * kR2MiB;
  return p;
}

plan::PassTiming r2_price(const R2Pass& p, double ddr_bytes_per_ms) {
  PrefillStepSpeeds sp = p.sp;
  sp.host_ddr_bytes_per_ms = ddr_bytes_per_ms;
  return plan::price_walk_pass(p.m, p.wp, p.wr, sp);
}

bool r2_same_timing(const plan::PassTiming& a, const plan::PassTiming& b) {
  bool same = a.valid == b.valid && a.total_ms == b.total_ms && a.pass_ms == b.pass_ms &&
              a.compute_total_ms == b.compute_total_ms && a.exposed_transfer_total_ms == b.exposed_transfer_total_ms &&
              a.startup_stall_ms == b.startup_stall_ms && a.h2d_total_ms == b.h2d_total_ms &&
              a.d2h_total_ms == b.d2h_total_ms && a.stage_total_ms == b.stage_total_ms &&
              a.stage_bytes_total == b.stage_bytes_total && a.steps.size() == b.steps.size();
  for (size_t s = 0; same && s < a.steps.size(); ++s) {
    const auto& x = a.steps[s];
    const auto& y = b.steps[s];
    same = x.comp_start_ms == y.comp_start_ms && x.comp_end_ms == y.comp_end_ms && x.step_ms == y.step_ms &&
           x.exposed_transfer_ms == y.exposed_transfer_ms && x.h2d_ms == y.h2d_ms && x.d2h_ms == y.d2h_ms &&
           x.stage_ms == y.stage_ms && x.pull_start_ms == y.pull_start_ms && x.pull_end_ms == y.pull_end_ms &&
           x.stage_start_ms == y.stage_start_ms && x.stage_end_ms == y.stage_end_ms && x.wb_end_ms == y.wb_end_ms;
  }
  return same;
}

// Bounds any cap-B pricing must meet, without assuming the makespan is monotonic in B:
//   - DDR conservation over the pass and over every window that holds whole step-issued transfers;
//   - each lane alone at its capped rate (stage <= min(r_stage, B/2), copy <= min(r_copy, B));
//   - no worse than every transfer serialized after the compute at its max-min floor (stage B/4, copy B/2).
void r2_check_bounds(const R2Pass& p, const plan::PassTiming& t, double ddr, const std::string& tag) {
  uint64_t h2d = 0, d2h = 0;
  for (const auto& piece : p.wr.pull_before_first) h2d += piece.bytes;
  struct Busy {
    double start, end, ddr_bytes;
  };
  std::vector<Busy> jobs;
  for (size_t s = 0; s < p.wr.steps.size(); ++s) {
    const auto& sw = p.wr.steps[s];
    const auto& st = t.steps[s];
    uint64_t stage_b = 0, pull_b = 0;
    for (const auto& piece : sw.stage) stage_b += piece.bytes;
    for (const auto& piece : sw.pull_for_next) pull_b += piece.bytes;
    h2d += pull_b;
    d2h += sw.d2h_after;
    if (stage_b > 0) jobs.push_back({st.stage_start_ms, st.stage_end_ms, 2.0 * double(stage_b)});
    if (pull_b > 0) jobs.push_back({st.pull_start_ms, st.pull_end_ms, double(pull_b)});
    if (sw.d2h_after > 0) jobs.push_back({st.wb_end_ms - st.d2h_ms, st.wb_end_ms, double(sw.d2h_after)});
  }
  auto lo = [](double a, double b) { return a < b ? a : b; };
  const double stage = double(t.stage_bytes_total);
  const double copy = double(h2d + d2h);
  const double r_s = p.sp.stage_bytes_per_ms;
  const double r_h2d = p.sp.pcie_h2d_bytes_per_ms;
  const double r_d2h = p.sp.pcie_d2h_bytes_per_ms;
  const double eps = 1e-9;
  check(t.valid && t.pass_ms + eps >= (2.0 * stage + copy) / ddr,
        tag + ": pass >= (2 x staged + H2D + D2H) / B over the whole pass");
  const double r_copy_max = r_h2d > r_d2h ? r_h2d : r_d2h;
  check(t.pass_ms + eps >= stage / lo(r_s, ddr / 2.0) && t.pass_ms + eps >= copy / lo(r_copy_max, ddr),
        tag + ": pass >= each lane alone at its capped rate");
  const double serial = t.compute_total_ms + t.vmm_pass_total_ms + stage / lo(r_s, ddr / 4.0) +
                        copy / lo(lo(r_h2d, r_d2h), ddr / 2.0);
  check(t.pass_ms <= serial + eps, tag + ": pass <= compute + every transfer at its max-min floor");
  bool windows_ok = true;
  for (const Busy& a : jobs) {
    for (const Busy& b : jobs) {
      if (b.end <= a.start) continue;
      double moved = 0.0;
      for (const Busy& j : jobs) {
        if (j.start >= a.start - eps && j.end <= b.end + eps) moved += j.ddr_bytes;
      }
      windows_ok = windows_ok && moved <= ddr * (b.end - a.start) + ddr * 1e-6;
    }
  }
  check(windows_ok, tag + ": every window of whole step-issued transfers moves <= B x its length");
}

void test_r2_ddr_cap_overlapped_stage_and_pull() {
  // R2: 0.01 ms steps read a 3 MiB pinned then a 6 MiB pageable weight (pull_ahead=1, stage_ahead=2): the 6 MiB stage
  // (2 DDR bytes a byte, 3 MiB/ms) runs beside the 3 MiB pull (6 MiB/ms), then the 6 MiB pull follows it.
  // 21 MiB of DDR traffic in all.
  //   B=6:  both lanes want 6 -> 3 each: pull [0, 1]; the stage gets all 6 after 1 ms: [0, 2.5]; pull [2.5, 3.5];
  //         compute ends at 3.51 = 21/6 + 0.01 (no idle share).
  //   B=9:  4.5 each: pull [0, 2/3]; stage [0, 13/6]; pull [13/6, 19/6]; 19/6 + 0.01.
  //   B=12: 6 + 6 fits: 3.01, bit-identical to the cap turned off.
  const auto p = r2_pass({{3, false}, {6, true}}, 0.01, 1, 2, 0.0);
  check(p.wr.valid && p.wr.stage_before_first.size() == 1 && p.wr.pull_before_first.size() == 1,
        "R2 fixture stages the pageable weight and pulls the pinned one before step 0");
  const auto off = r2_price(p, 0.0);
  const auto b6 = r2_price(p, 6.0 * kR2MiB);
  const auto b9 = r2_price(p, 9.0 * kR2MiB);
  const auto b12 = r2_price(p, 12.0 * kR2MiB);
  check(off.valid && near(off.total_ms, 3.01), "R2 without a DDR cap prices 3.01 ms");
  check(b6.valid && near(b6.total_ms, 3.51), "R2 B=6 prices 3.51 ms (21 MiB / 6 + 0.01)");
  check(near(b6.startup_stall_ms, 1.0) && near(b6.steps[0].pull_start_ms, 2.5) && near(b6.steps[0].pull_end_ms, 3.5),
        "R2 B=6: the first pull runs at half the cap and the second waits for the slowed stage (2.5 ms)");
  check(b9.valid && near(b9.total_ms, 19.0 / 6.0 + 0.01), "R2 B=9 prices 19/6 + 0.01 ms");
  check(near(b9.steps[0].pull_start_ms, 13.0 / 6.0), "R2 B=9: the second pull starts when the stage ends (13/6)");
  check(b12.valid && near(b12.total_ms, 3.01) && r2_same_timing(b12, off),
        "R2 B=12 never binds: bit-identical to no cap (3.01 ms)");
  r2_check_bounds(p, b6, 6.0 * kR2MiB, "R2 B=6");
  r2_check_bounds(p, b9, 9.0 * kR2MiB, "R2 B=9");
  r2_check_bounds(p, b12, 12.0 * kR2MiB, "R2 B=12");
  for (const double bad : {-6.0 * kR2MiB, std::nan(""), HUGE_VAL}) {
    check(r2_same_timing(r2_price(p, bad), off), "R2: a negative or non-finite DDR cap turns contention off");
  }
  const auto tiny = r2_price(p, std::nextafter(0.0, 1.0));
  check(!tiny.valid && !tiny.error.empty(), "R2: a cap too small for a representable finish time is refused");

  // Swapped order: the 6 MiB pageable weight first. Stage [0, 2] and its pull [2, 3] never overlap a transfer, so
  // B=6 is never exceeded and the pass is 3.51 ms with or without the cap.
  const auto q = r2_pass({{6, true}, {3, false}}, 0.01, 1, 2, 0.0);
  const auto q_off = r2_price(q, 0.0);
  const auto q6 = r2_price(q, 6.0 * kR2MiB);
  check(q6.valid && near(q6.total_ms, 3.51) && r2_same_timing(q6, q_off),
        "R2 swapped order prices 3.51 ms, identical to no cap");
  r2_check_bounds(q, q6, 6.0 * kR2MiB, "R2 swapped B=6");
}

void test_r2_ddr_cap_limits_one_lane_alone() {
  // B is a hard cap even for one lane: pinned-only pulls at min(6, 4) MiB/ms take 0.75 then 1.5 ms -> 2.26 ms.
  const auto p = r2_pass({{3, false}, {6, false}}, 0.01, 1, 2, 0.0);
  const auto off = r2_price(p, 0.0);
  const auto b4 = r2_price(p, 4.0 * kR2MiB);
  check(off.valid && near(off.total_ms, 1.51) && b4.valid && near(b4.total_ms, 2.26),
        "R2 lone copy lane: 1.51 ms uncontended, 2.26 ms under B=4 < H2D");
  r2_check_bounds(p, b4, 4.0 * kR2MiB, "R2 lone copy B=4");
  // A lone stage wants 2 x 3 = 6 DDR MiB/ms > 4: it stages at 2 MiB/ms [0, 3]; the pulls run at 4: [3, 4.5] and
  // [4.5, 5.25] -> 5.26 ms (21 MiB / 4 = 5.25 + 0.01).
  const auto q = r2_pass({{6, true}, {3, false}}, 0.01, 1, 2, 0.0);
  const auto q4 = r2_price(q, 4.0 * kR2MiB);
  check(q4.valid && near(q4.total_ms, 5.26) && near(q4.startup_stall_ms, 4.5),
        "R2 lone stage lane under B=4 runs at B/2: 5.26 ms");
  r2_check_bounds(q, q4, 4.0 * kR2MiB, "R2 lone stage B=4");
}

void test_r2_ddr_cap_shares_write_back_with_stage() {
  // Step 0 writes a 3 MiB persistent pinned KV (D2H after it); the 6 MiB pageable weight of step 3 stages from step 0
  // (stage_ahead=2). B=6, 0.01 ms steps: the stage runs alone at 3 MiB/ms until the D2H joins at 0.01; they share
  // the cap 3/3 (D2H 3 MiB/ms, stage 1.5 MiB/ms) until the D2H ends at 1.01; the stage ends at 2.5; the weight's
  // pull [2.5, 3.5]; step 3 ends at 3.51 (21 MiB / 6 + 0.01). Without the cap: stage [0, 2], pull [2, 3] -> 3.01.
  const auto p = r2_pass({{3, false, true}, {}, {}, {6, true}}, 0.01, 1, 2, 0.0);
  const auto off = r2_price(p, 0.0);
  const auto b6 = r2_price(p, 6.0 * kR2MiB);
  check(p.wr.valid && p.wr.steps[0].d2h_after == (3ull << 20) && p.wr.steps[0].stage.size() == 1,
        "R2 write-back fixture: step 0 writes 3 MiB back and stages the 6 MiB weight");
  check(off.valid && near(off.total_ms, 3.01) && b6.valid && near(b6.total_ms, 3.51),
        "R2 D2H beside the stage: 3.01 ms uncontended, 3.51 ms under B=6");
  check(near(b6.steps[0].wb_end_ms, 1.01) && near(b6.steps[0].d2h_ms, 1.0) && near(b6.steps[0].stage_end_ms, 2.5) &&
            near(b6.steps[2].pull_start_ms, 2.5),
        "R2 B=6: D2H [0.01, 1.01] at half the cap, the stage ends 2.5, the pull waits for it");
  r2_check_bounds(p, b6, 6.0 * kR2MiB, "R2 D2H B=6");
}

void test_r2_ddr_cap_pull_ahead2_overlaps_later_stage() {
  // pull_ahead=2, stage_ahead=1, 0.25 ms steps: step 0 pulls the 6 MiB pinned weight of step 2 at 0 ms; the 6 MiB
  // pageable weight of step 4 stages from step 1 (0.25 ms). The stage, issued a step after the pull, slows it:
  // B=6: pull alone [0, 0.25] (1.5 MiB), then 3/3 -> pull ends 1.75 ms; the stage moves 2.25 MiB by then and ends
  // 3.0; step 2 runs [1.75, 2.0]; the weight's pull [3, 4]; step 4 ends at 4.25.
  const auto p = r2_pass({{}, {}, {6, false}, {}, {6, true}}, 0.25, 2, 1, 0.0);
  const auto off = r2_price(p, 0.0);
  const auto b6 = r2_price(p, 6.0 * kR2MiB);
  check(p.wr.valid && !p.wr.steps[0].pull_for_next.empty() && p.wr.steps[1].stage.size() == 1,
        "R2 pull_ahead=2 fixture: step 0 pulls, step 1 stages");
  check(off.valid && near(off.total_ms, 3.5) && b6.valid && near(b6.total_ms, 4.25),
        "R2 pull_ahead=2: 3.5 ms uncontended, 4.25 ms under B=6");
  check(near(b6.steps[0].pull_end_ms, 1.75) && near(b6.steps[2].comp_start_ms, 1.75) &&
            near(b6.steps[1].stage_end_ms, 3.0) && near(b6.steps[2].pull_start_ms, 3.0),
        "R2 pull_ahead=2: a stage issued after the pull still slows it (1.75 ms), and the later pull waits for it");
  r2_check_bounds(p, b6, 6.0 * kR2MiB, "R2 pull_ahead=2 B=6");
}

void test_pre_phase2_load_relieves_pageable_spill_via_single_copy() {
  // 16 layers with one 10 MiB expert group each. Use the ordinary analytical path.
  // Layers 0..9 stay resident in decode (moves_off = 0); layers 10..15 move off GPU in decode (moves_off = 1).
  // Pinned budget = 100 MiB (floor r=0 spills ~60+ MiB to pageable), RAM = 300 MiB (ram_fits == true at r=0!),
  // VRAM = 140 MiB, decode_held_peak_bytes = 140 MiB, compute = 100 ms/step (hides all H2D + staging -> gain == 0).
  // Before Phase 2 (fixed_host_pageable empty), bulk single-copy promotion must eliminate pageable spill using
  // spare VRAM within decode_held_peak_bytes instead of dumping 60+ MiB into pageable RAM.
  constexpr uint64_t MiB = 1ull << 20;
  ResourceManifest m;
  for (int l = 0; l < 16; ++l) {
    const int id = add_obj(m, "eg", ObjectKind::expert_group, OwnerKind::layer, l, 10 * MiB);
    m.steps.push_back(make_step(("L" + std::to_string(l)).c_str(), StepKind::layer, l, l, 4096, 10 * MiB,
                                {{id, 0, 10 * MiB, Access::read}}));
  }
  ResidencySolverInput in;
  in.manifest = &m;
  in.shape = {4096, ManifestOrder::pass_by_pass, 0, 4096};
  in.budgets.device_bytes = 140 * MiB;
  in.budgets.pinned_bytes = 100 * MiB;
  in.budgets.ram_bytes = 300 * MiB;
  in.held_granule_bytes = 2 * MiB;
  in.pack_resident_weights_in_pool = true;
  in.decode_held_peak_bytes = 140 * MiB;
  in.moves_off_device_in_other_phase.assign(16, 0);
  in.decode_resident_in_other_phase.assign(16, 0);
  for (int l = 0; l < 10; ++l) in.decode_resident_in_other_phase[size_t(l)] = 1;
  for (int l = 10; l < 16; ++l) in.moves_off_device_in_other_phase[size_t(l)] = 1;
  in.speeds.step_compute_ms.assign(16, 100.0);
  in.speeds.pcie_h2d_bytes_per_ms = double(50 * MiB);
  in.speeds.pcie_d2h_bytes_per_ms = double(50 * MiB);
  in.speeds.stage_bytes_per_ms = double(20 * MiB);
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.emit_hand_plan_json = false;

  const auto res = plan::solve_prefill_residency(in);
  check(res.ok, "pre-Phase-2 load solve with pageable spill feasible");
  check(res.walk_result.pageable_bytes == 0,
        "pre-Phase-2 load solve eliminates pageable spill via single-copy GPU residency");
  check(res.resident_weight_bytes >= 60 * MiB,
        "pre-Phase-2 load solve promotes decode-resident single-copy experts into spare VRAM");
  check(res.walk_result.held_peak_bytes <= in.decode_held_peak_bytes,
        "promoted pre-Phase-2 load solve stays within decode_held_peak_bytes");

  // Isolate the zero-gain case. Pricing a reload of 100 MiB into a 70 MiB decode
  // pool would assign positive savings to every resident instead.
  auto tight = in;
  tight.decode_resident_in_other_phase.clear();
  tight.decode_held_peak_bytes = 70 * MiB;
  const auto partial = plan::solve_prefill_residency(tight);
  check(partial.ok && partial.walk_result.held_peak_bytes <= tight.decode_held_peak_bytes,
        "tie promotions respect the smaller decode peak even with spare device memory");
  check(partial.walk_result.pageable_bytes > 0 && partial.resident_weight_bytes == 40 * MiB,
        "a tight decode pool leaves some weights in pageable memory");

  // A published tier assignment cannot be repacked to use the space a promotion would free.
  in.fixed_host_pageable.assign(16, 0);
  for (int l = 8; l < 16; ++l) in.fixed_host_pageable[size_t(l)] = 1;
  const auto fixed = plan::solve_prefill_residency(in);
  check(fixed.ok && fixed.walk_result.pageable_bytes == 80 * MiB,
        "fixed pageable backing stays in place when all staging is hidden");
  check(fixed.resident_weight_bytes < res.resident_weight_bytes,
        "fixed host tiers do not promote extra pinned weights to relieve spill");

  // When a live pinned budget tightens below published fixed pinned weights (e.g., WDDM pressure or
  // newly evicted single-copy GPU residents with no pinned slab), demote only the minimum excess
  // streamed pinned weights (preferring GPU-only single-copy objects) while never promoting existing
  // pageable weights.
  auto tight_pin = in;
  tight_pin.budgets.device_bytes = 40 * MiB;  // forces streaming across layers
  tight_pin.budgets.pinned_bytes = 70 * MiB;  // below 80 MiB fixed-pinned + stage ring
  tight_pin.budgets.ram_bytes = 300 * MiB;
  tight_pin.decode_held_peak_bytes = 0;
  tight_pin.move_in_source.assign(16, plan::kMoveInNoDeviceCopy);
  tight_pin.move_in_source[2] = plan::kMoveInDeviceOnly;
  tight_pin.move_in_source[3] = plan::kMoveInDeviceOnly;
  const auto demoted = plan::solve_prefill_residency(tight_pin);
  check(demoted.ok && demoted.walk_result.host_peak_bytes <= tight_pin.budgets.pinned_bytes,
        "fixed host tiers demote minimum streamed pinned weights when live pinned budget tightens");
  if (demoted.ok) {
    bool kept_existing_pg = true;
    for (int l = 8; l < 16; ++l) {
      if (demoted.walk_plan.keep[size_t(l)] == Keep::streamed && demoted.walk_plan.host_pageable[size_t(l)] == 0) {
        kept_existing_pg = false;
      }
    }
    check(kept_existing_pg, "pinned-shortfall demotion never promotes already-pageable weights");
    const bool preferred_dev_only =
        demoted.walk_plan.host_pageable[2] == 1 || demoted.walk_plan.host_pageable[3] == 1;
    check(preferred_dev_only, "pinned-shortfall demotion prefers newly evicted device-only objects first");
  }

  // Multi-layer fixed-tier demotion must spread demoted objects across steps (minimizing stage-ring
  // growth) and converge in O(1) walks rather than iterating one object at a time through a single step.
  {
    constexpr int kLayers = 20;
    constexpr int kExpertsPerLayer = 16;
    constexpr int kTotalObjs = kLayers * kExpertsPerLayer;
    ResourceManifest ml_m;
    for (int l = 0; l < kLayers; ++l) {
      std::vector<StepUse> uses;
      uses.reserve(kExpertsPerLayer);
      for (int e = 0; e < kExpertsPerLayer; ++e) {
        const int id = add_obj(ml_m, ("eg" + std::to_string(e)).c_str(), ObjectKind::expert_group, OwnerKind::layer, l,
                               2 * MiB, e);
        uses.push_back({id, 0, 2 * MiB, Access::read});
      }
      ml_m.steps.push_back(
          make_step(("L" + std::to_string(l)).c_str(), StepKind::layer, l, l, 1024, 16 * MiB, std::move(uses)));
    }
    ResidencySolverInput ml;
    ml.manifest = &ml_m;
    ml.shape = {1024, ManifestOrder::pass_by_pass, 0, 1024};
    ml.budgets.device_bytes = 160 * MiB;    // fits ~3 layers + streaming ring + 16 MiB ws (forces streaming)
    ml.budgets.pinned_bytes = 360 * MiB;    // total weights = 640 MiB -> ~184+ MiB pinned shortfall
    ml.budgets.ram_bytes = 1024 * MiB;
    ml.held_granule_bytes = 2 * MiB;
    ml.pack_resident_weights_in_pool = true;
    ml.fixed_host_pageable.assign(kTotalObjs, 0);
    ml.speeds.step_compute_ms.assign(kLayers, 50.0);
    ml.speeds.pcie_h2d_bytes_per_ms = double(50 * MiB);
    ml.speeds.pcie_d2h_bytes_per_ms = double(50 * MiB);
    ml.speeds.stage_bytes_per_ms = double(20 * MiB);
    ml.candidate_pull_ahead = {1};
    ml.candidate_stage_ahead = {2};
    ml.certify_small_domain = false;
    ml.emit_hand_plan_json = false;
    const auto ml_res = plan::solve_prefill_residency(ml);
    check(ml_res.ok && ml_res.walk_result.host_peak_bytes <= ml.budgets.pinned_bytes,
          "multi-layer fixed-tier demotion fits tight pinned budget");
    check(ml_res.walk_result.pageable_bytes > 0,
          "multi-layer fixed-tier demotion actually spills excess pinned weights to pageable");
    check(ml_res.walks_evaluated <= 6,
          "multi-layer fixed-tier demotion converges in O(1) walks without single-layer stage-ring stall");
    check(ml_res.walk_result.stage_ring_bytes <= 64 * MiB,
          "multi-layer fixed-tier demotion water-fills across steps to keep stage_ring small");

    // When VRAM has enough room to satisfy the fixed pinned budget via single-copy GPU residency
    // (like decode residents kept on GPU across prefill), allocate_residency must relieve the
    // pinned deficit on GPU with 0 pageable demotions instead of demoting weights on the 0-resident seed.
    auto ml_gpu = ml;
    ml_gpu.budgets.device_bytes = 420 * MiB;  // fits ~10 layers (320 MiB) + streaming ring + ws
    ml_gpu.budgets.pinned_bytes = 400 * MiB;  // 640 MiB all-streamed overflows, but <= 320 MiB streamed fits!
    ml_gpu.decode_resident_in_other_phase.assign(kTotalObjs, 1);
    ml_gpu.moves_off_device_in_other_phase.assign(kTotalObjs, 0);
    const auto ml_gpu_res = plan::solve_prefill_residency(ml_gpu);
    check(ml_gpu_res.ok && ml_gpu_res.walk_result.host_peak_bytes <= ml_gpu.budgets.pinned_bytes,
          "fixed-tier solve uses GPU residency when VRAM can eliminate the pinned shortfall");
    check(ml_gpu_res.walk_result.pageable_bytes == 0,
          "fixed-tier solve avoids unnecessary pageable demotions when GPU residency fits pinned_bytes");
    check(ml_gpu_res.resident_weight_bytes >= 240 * MiB,
          "fixed-tier solve keeps single-copy residents on GPU instead of evicting and spilling to pageable");

    // When single-copy GPU-only objects are seeded with pageable spill homes (as load placement does)
    // and allocate_residency's initial promotion overshoots device_bytes due to startup arena credit
    // plus remaining streamed layers, the solver must trim only the overflowing tail of promoted
    // residents instead of collapsing to the 0-resident seed and spilling all single-copy weights.
    auto ml_trim = ml;
    ml_trim.budgets.device_bytes = 360 * MiB;  // fits ~8 layers (256 MiB) + 64 MiB ring + 16 MiB ws
    ml_trim.budgets.pinned_bytes = 512 * MiB;  // 0-resident seed IS feasible (pageable spill fits!)
    ml_trim.budgets.ram_bytes = 1024 * MiB;
    ml_trim.fixed_host_pageable.assign(kTotalObjs, 1);  // single-copy spill homes seeded pageable
    ml_trim.decode_resident_in_other_phase.assign(kTotalObjs, 1);
    ml_trim.moves_off_device_in_other_phase.assign(kTotalObjs, 0);
    ml_trim.move_in_source.assign(kTotalObjs, plan::kMoveInDeviceOnly);
    ml_trim.price_move_in = true;
    const auto ml_trim_res = plan::solve_prefill_residency(ml_trim);
    check(ml_trim_res.ok && ml_trim_res.held_vram_bytes <= ml_trim.budgets.device_bytes,
          "VRAM-overshoot trim produces a feasible plan inside device_bytes");
    check(ml_trim_res.resident_weight_bytes >= 200 * MiB,
          "VRAM-overshoot trim retains the fitting GPU-resident prefix instead of collapsing to 0 residents");
    check(ml_trim_res.walk_result.pageable_bytes < 440 * MiB,
          "VRAM-overshoot trim avoids spilling all single-copy GPU weights to pageable RAM");

    // A small pinned deficit on the 0-resident seed must only promote the minimum pinned-host bytes
    // needed to clear the deficit, leaving remaining VRAM for higher-value single-copy GPU residents
    // (seeded pageable) rather than letting all cold pinned objects crowd them out.
    auto ml_pin_crowd = ml;
    ml_pin_crowd.budgets.device_bytes = 420 * MiB;  // fits ~10 layers (320 MiB) + 64 MiB ring + 16 MiB ws
    ml_pin_crowd.budgets.pinned_bytes = 350 * MiB;  // small pinned shortfall on 0-resident seed (~26 MiB)
    ml_pin_crowd.budgets.ram_bytes = 1024 * MiB;
    ml_pin_crowd.fixed_host_pageable.assign(kTotalObjs, 0);
    ml_pin_crowd.decode_resident_in_other_phase.assign(kTotalObjs, 0);
    ml_pin_crowd.moves_off_device_in_other_phase.assign(kTotalObjs, 0);
    ml_pin_crowd.move_in_source.assign(kTotalObjs, plan::kMoveInNoDeviceCopy);
    // Half of each layer's experts (16 MiB/layer = 320 MiB total) are single-copy GPU-only residents
    // with pageable spill homes; the other half (320 MiB total) are cold pinned host objects.
    for (int l = 0; l < kLayers; ++l) {
      for (int e = 0; e < kExpertsPerLayer / 2; ++e) {
        const size_t idx = size_t(l * kExpertsPerLayer + e);
        ml_pin_crowd.fixed_host_pageable[idx] = 1;
        ml_pin_crowd.decode_resident_in_other_phase[idx] = 1;
        ml_pin_crowd.move_in_source[idx] = plan::kMoveInDeviceOnly;
      }
    }
    ml_pin_crowd.price_move_in = true;
    const auto ml_crowd_res = plan::solve_prefill_residency(ml_pin_crowd);
    check(ml_crowd_res.ok && ml_crowd_res.walk_result.host_peak_bytes <= ml_pin_crowd.budgets.pinned_bytes,
          "small pinned deficit with mixed single-copy GPU and cold pinned weights fits budgets");
    check(ml_crowd_res.walk_result.pageable_bytes <= 128 * MiB,
          "small pinned deficit does not let cold pinned weights crowd out high-value single-copy GPU residents");

    // Deep pull_ahead probe under a tight walk cap (max_walks=3, matching UnifiedPlanner's depth probe cap when
    // the base depth-1 solve took 3 walks): dynamic per-step stream-ring tracking avoids phantom startup-ring
    // credit from a single frozen peak step, so allocate_residency fits inside device_bytes without exhausting
    // the 3-walk budget.
    auto ml_deep = ml;
    ml_deep.budgets.device_bytes = 420 * MiB;
    ml_deep.budgets.pinned_bytes = 512 * MiB;  // 0-resident seed exceeds pinned_bytes (~640 MiB)
    ml_deep.budgets.ram_bytes = 1024 * MiB;
    ml_deep.candidate_pull_ahead = {5};
    ml_deep.candidate_stage_ahead = {0};
    ml_deep.max_walks = 3;
    ml_deep.fixed_host_pageable.assign(kTotalObjs, 0);
    ml_deep.decode_resident_in_other_phase.assign(kTotalObjs, 1);
    ml_deep.moves_off_device_in_other_phase.assign(kTotalObjs, 0);
    ml_deep.move_in_source.assign(kTotalObjs, plan::kMoveInDeviceCopy);
    ml_deep.price_move_in = true;
    const auto ml_deep_res = plan::solve_prefill_residency(ml_deep);
    check(ml_deep_res.ok && !ml_deep_res.budget_exhausted &&
              ml_deep_res.held_vram_bytes <= ml_deep.budgets.device_bytes &&
              ml_deep_res.walk_result.host_peak_bytes <= ml_deep.budgets.pinned_bytes,
          "deep pull_ahead=5 probe converges within max_walks=3 without phantom startup-ring overshoot");
    check(ml_deep_res.resident_weight_bytes >= 180 * MiB,
          "deep pull_ahead=5 probe retains substantial GPU residency inside the 3-walk cap");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string plans_dir = argc > 1 ? argv[1] : "tools/plans";
  test_ring_overlap_pricing_by_hand();
  test_exact_solver_and_json_roundtrip();
  test_r1_decode_and_fixed_tier_are_not_exchangeable();
  test_pinned_tier_shrinks_stage_ring();
  test_spilled_kv_stays_pageable_beside_split_weights();
  test_held_stage_ring_is_kept();
  test_tight_ram_solved_by_gpu_residency();
  test_monotonic_device_budget_sweep_synthetic();
  test_slice_boundary();
  test_long_prompt_slices();
  test_joint_shape_and_residency_tradeoff();
  test_row_result_hold_decision();
  test_unread_weight_counts_its_host_copy();
  test_pinned_in_other_phase_constraint();
  test_decode_transition_ttft_formula(false);
  test_decode_transition_ttft_formula(true);
  test_real_inkling_model(plans_dir);
  test_r2_ddr_cap_overlapped_stage_and_pull();
  test_r2_ddr_cap_limits_one_lane_alone();
  test_r2_ddr_cap_shares_write_back_with_stage();
  test_r2_ddr_cap_pull_ahead2_overlaps_later_stage();
  test_pre_phase2_load_relieves_pageable_spill_via_single_copy();
  return test::finish("residency_solver_test");
}
