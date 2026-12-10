// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill residency solver (core/plan/residency_solver.h):
//   1. Exact hand-verified ring overlap pricing (StepExecutor three-timeline model: CPU stage, PCIe copy, GPU compute, VMM).
//   2. Exact branch-and-bound optimality on small heterogeneous manifests + JSON round-trip bit-exactness.
//   3. Pinned vs pageable tier optimization including staging-ring shrinkage when pinning oversized pieces.
//   4. Other-phase host copies (Part 1 physics) and tight-RAM feasibility via GPU residency.
//   5. Monotonic device-budget sweep (synthetic Inkling layout + real Inkling-2-Mini NVFP4 when FLYX_HAND_PLAN_MODEL set),
//      asserting monotonic resident_bytes decrease, monotonic makespan non-decrease, hand-plan fit at every feasible
//      point, and refusal below floor.
//   6. Real Inkling-2-Mini NVFP4 Part 1 N-layers-resident host table and Part 2 solver vs owner ring-2-pageable plan
//      using the cached measured SpeedTable when FLYX_HAND_PLAN_MODEL (+ FLYX_SPEED_GPU_JSON / FLYX_SPEED_MODEL_JSON) are set.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/exec/startup_measurement.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/hand_plan.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "models/inkling2/manifest.h"
#include "tests/common/check.h"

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
  const bool fit_ok =
      plan::check_hand_plan_fit(res.walk_result, m, budgets, &err);
  check(fit_ok, std::string(label) + ": passes check_hand_plan_fit(PrefillBudgets) (" + err + ")");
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
    const auto wp = plan::keep_everything(m, Keep::resident);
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
  check(res.ok && res.search_method == "exact_branch_and_bound", "exact branch-and-bound used on small manifest");
  check(res.walk_plan.keep[size_t(emb)] == Keep::resident && res.walk_plan.keep[size_t(l0)] == Keep::resident,
        "exact solver keeps embed + L0 resident to eliminate both startup and step-0 stalls");
  check(near(res.timing.total_ms, 81.0) && near(res.timing.exposed_transfer_total_ms, 0.0),
        "exact solver reaches pure compute bound 81.0 ms (0 exposed transfer)");
  verify_json_roundtrip_and_fit(m, res, in.budgets, "exact_toy");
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

// Synthetic Inkling-2 layout (5 physical layers, 9 visits with 3x looped core L2..L3).
flyx::models::inkling2::Layout synthetic_inkling_layout() {
  using namespace flyx::models::inkling2;
  Layout L;
  L.hidden = 64;
  L.vocab = 100;
  L.core_start = 2;
  L.core_end = 4;
  L.n_passes = 3;
  L.dense_bytes.assign(5, 4096);
  L.expert_bytes.assign(5, 65536);  // 2 groups of 8 experts = 32768 B each
  L.embed_bytes = 16384;
  L.head_bytes = 16384;
  auto visit = [&](int layer, int pass, bool push, int window, int loop) {
    VisitShape v;
    v.physical_layer = layer;
    v.pass = pass;
    v.res_push = push;
    v.window = window;
    v.loop_rank = loop;
    v.n_heads = 4, v.n_kv = 2, v.head_dim = 16, v.d_rel = 4, v.conv = 4;
    v.n_experts = 16, v.top_k = 2, v.inter = 32;
    L.visits.push_back(v);
  };
  visit(0, 0, true, 8, 0);
  visit(1, 0, false, 0, 0);
  for (int pass = 0; pass < 3; ++pass) {
    visit(2, pass, pass == 0, 8, pass > 0 ? 2 : 0);
    visit(3, pass, false, 0, pass > 0 ? 2 : 0);
  }
  visit(4, 0, true, 0, 0);
  return L;
}

void test_monotonic_device_budget_sweep_synthetic() {
  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.order = ManifestOrder::layer_by_layer;
  req.rows = 1024;
  req.pass_rows = 1024;
  req.sub_rows = 1024;
  req.context = 1280;
  const ResourceManifest m = flyx::models::inkling2::build_manifest(synthetic_inkling_layout(), req);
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

std::vector<std::pair<std::string, std::string>> default_stage_kernels() {
  return {
      {"attn_qkv", "cuda_attn_qkv"},
      {"attn_gpu", "cuda_attn_gpu"},
      {"attn_gpu_decode", "cuda_attn_gpu_decode"},
      {"attn_gpu_prefill", "cuda_attn_gpu_prefill"},
      {"attn_o", "cuda_attn_o"},
      {"moe_router", "cuda_moe_router"},
      {"moe_router_decode", "cuda_moe_router_decode"},
      {"moe_router_prefill", "cuda_moe_router_prefill"},
      {"moe_gpu", "cuda_moe_gpu"},
      {"moe_gpu_decode", "cuda_moe_gpu_decode"},
      {"moe_gpu_prefill", "cuda_moe_gpu_prefill"},
  };
}

bool load_speed_table_from_files(const std::string& gpu_json_path, const std::string& model_json_path,
                                 plan::SpeedTable* speed, std::string* err) {
  auto read_key = [&](const std::string& path, std::string* dir_out, std::string* key_out) -> bool {
    std::ifstream in(path);
    if (!in) return false;
    nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (!j.is_object() || !j.contains("key") || !j["key"].is_string()) return false;
    *key_out = j["key"].get<std::string>();
    *dir_out = std::filesystem::path(path).parent_path().string();
    return true;
  };
  std::string dir, key;
  if (!read_key(gpu_json_path, &dir, &key)) {
    if (err) *err = "failed to read key from " + gpu_json_path;
    return false;
  }
  if (!exec::load_startup_measurements(dir, key, speed, nullptr, err)) return false;
  if (!model_json_path.empty()) {
    std::string mdir, mkey;
    if (!read_key(model_json_path, &mdir, &mkey)) {
      if (err) *err = "failed to read key from " + model_json_path;
      return false;
    }
    if (!exec::load_model_startup_measurements(mdir, mkey, speed, err)) return false;
  }
  return true;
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
  std::printf("  N_res | Res(MiB) | HeldVRAM(MiB) | Single:HostEver(MiB) Pinned(MiB) Pageable(MiB) | "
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
    std::printf("  %5d | %8.1f | %13.1f | %20.1f %11.1f %13.1f | %26.1f %11.1f %13.1f %14.1f\n", n_res,
                double(wr_single.resident_bytes) / double(1ull << 20),
                double(wr_single.arena_peak_bytes) / double(1ull << 20),
                double(wr_single.host_bytes_ever_needed) / double(1ull << 20),
                double(wr_single.host_peak_bytes) / double(1ull << 20),
                double(wr_single.pageable_bytes) / double(1ull << 20),
                double(wr_dec.other_phase_host_bytes) / double(1ull << 20),
                double(wr_dec.host_peak_bytes) / double(1ull << 20),
                double(wr_dec.pageable_bytes) / double(1ull << 20),
                double(wr_dec.host_peak_bytes + wr_dec.pageable_bytes) / double(1ull << 20));
  }

  // Part 2: Extract real SpeedTable speeds if FLYX_SPEED_GPU_JSON is set.
  const char* gpu_speed_path = std::getenv("FLYX_SPEED_GPU_JSON");
  const char* model_speed_path = std::getenv("FLYX_SPEED_MODEL_JSON");
  if (!gpu_speed_path || !*gpu_speed_path) {
    std::printf("residency_solver_test: FLYX_SPEED_GPU_JSON unset; real SpeedTable solve skipped\n");
    return;
  }

  plan::SpeedTable speed;
  check(load_speed_table_from_files(gpu_speed_path, model_speed_path ? model_speed_path : "", &speed, &err),
        "cached SpeedTable loaded (" + err + ")");
  if (speed.measurement_series.empty()) return;

  const auto kernels = default_stage_kernels();
  const flyx_model_desc& desc = model->desc();
  // Map visit -> (n_experts, top_k) from desc() for scalar_experts GPU compute extraction.
  std::vector<std::pair<int, int>> visit_moe;
  for (int32_t bi = 0; bi < desc.n_blocks; ++bi) {
    if (desc.blocks[bi].kind == FLYX_BLOCK_MOE) {
      visit_moe.push_back({desc.blocks[bi].moe.n_experts, desc.blocks[bi].moe.top_k});
    }
  }

  auto make_step_work = [&](const ResourceManifest& target_m) -> plan::StepWorkFn {
    return [&model, &kernels, &visit_moe, &target_m](int step_idx, int rows, int ctx_pos) -> std::optional<interfaces::LayerWork> {
      const auto& st = target_m.steps[size_t(step_idx)];
      interfaces::LayerWorkInput lwi;
      lwi.shape.rows = rows;
      lwi.shape.rows_per_pass = rows;
      lwi.shape.context_pos = ctx_pos;
      lwi.shape.weight_dtype = FLYX_DT_BF16;
      lwi.shape.compute_dtype = FLYX_DT_BF16;
      lwi.shape.kv_dtype = FLYX_DT_BF16;
      lwi.stage_kernels = kernels;
      if (st.kind == StepKind::embed) {
        lwi.kind = interfaces::LayerKind::embed;
        lwi.placement.dense_on_device = false;  // matches measured prefill_embed_host in model startup cache
        return model->layer_work(lwi);
      }
      if (st.kind == StepKind::head) {
        bool uses_head_w = false;
        for (const auto& u : st.uses) {
          if (u.object >= 0 && size_t(u.object) < target_m.objects.size() &&
              target_m.objects[size_t(u.object)].kind == ObjectKind::head_weights) {
            uses_head_w = true;
            break;
          }
        }
        if (!uses_head_w) {
          // Earlier sub-batch of head in layer_by_layer only runs residual mix / taps (no head GEMM).
          interfaces::LayerWork empty_lw;
          empty_lw.valid = true;
          return empty_lw;
        }
        lwi.kind = interfaces::LayerKind::head;
        lwi.shape.logits_rows = 1;
        lwi.placement.dense_on_device = true;
        return model->layer_work(lwi);
      }
      lwi.kind = interfaces::LayerKind::transformer;
      lwi.layer_index = st.visit;
      lwi.placement.dense_on_device = true;
      lwi.placement.gpu_kv_positions = ctx_pos + rows;
      if (st.visit >= 0 && size_t(st.visit) < visit_moe.size()) {
        interfaces::LayerWorkInput::ScalarExpertSummary se;
        se.resident_count = visit_moe[size_t(st.visit)].first;
        se.hot_distinct = double(se.resident_count);
        se.hot_rows = double(rows) * double(visit_moe[size_t(st.visit)].second);
        se.cold_distinct = 0.0;
        se.cold_rows = 0.0;
        se.counted_by = interfaces::BytesCountedBy::bound;
        lwi.scalar_experts = se;
      }
      return model->layer_work(lwi);
    };
  };

  auto build_decode_mask = [](const ResourceManifest& target_m) -> std::vector<uint8_t> {
    std::vector<uint8_t> mask(target_m.objects.size(), 0);
    for (const auto& o : target_m.objects) {
      if (!plan::is_weight_object_kind(o.kind)) continue;
      if (o.kind == ObjectKind::embed_weights ||
          (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && o.owner.index >= 20 &&
           o.expert_first >= 20)) {
        mask[size_t(o.id)] = 1;
      }
    }
    return mask;
  };

  PrefillStepSpeeds speeds;
  // Measured WDDM 2 MiB VMM costs on home RTX 5070 Ti (DESIGN_paged-inkling.md §12.2: map 1 us, unmap 64 us, access 17 us).
  plan::VmmCostModel vmm_home;
  vmm_home.granule_bytes = 2ull << 20;
  vmm_home.map_ms_per_granule = 0.001;
  vmm_home.unmap_ms_per_granule = 0.064;
  vmm_home.access_ms_per_granule = 0.017;
  const bool extracted =
      plan::extract_prefill_step_speeds(m, speed, make_step_work(m), 27700000.0, vmm_home, &speeds, &err);
  check(extracted, "extract_prefill_step_speeds succeeded on real Inkling-2-Mini (" + err + ")");
  if (speeds.step_compute_ms.empty()) return;

  std::printf("\n=== Part 2: Extracted Speeds (RTX 5070 Ti SpeedTable) ===\n");
  std::printf("  PCIe H2D = %.2f GB/s, PCIe D2H = %.2f GB/s, CPU stage = %.2f GB/s\n",
              speeds.pcie_h2d_bytes_per_ms / 1e6, speeds.pcie_d2h_bytes_per_ms / 1e6,
              speeds.stage_bytes_per_ms / 1e6);

  // Price owner's ring-2-pageable plan the exact same way.
  plan::WalkOptions owner_wo;
  owner_wo.vmm = vmm_home;
  owner_wo.stage_bw_bytes_per_ms = speeds.stage_bytes_per_ms;
  const auto owner_wr = plan::walk(m, owner_wp, owner_wo);
  const auto owner_timing = plan::price_walk_pass(m, owner_wp, owner_wr, speeds);
  check(owner_wr.valid && owner_timing.valid, "owner ring-2-pageable priced validly");

  // Real 16 GB card / 31 GB RAM machine budgets (c.err: 15109 MiB VRAM budget; c.shape.json: 14,926,546,560 B pinned;
  // 28 GiB available RAM).
  PrefillBudgets home_budgets;
  home_budgets.device_bytes = 15109ull << 20;      // 15,842,934,784 B (~15.1 GiB usable on 16 GB RTX 5070 Ti)
  home_budgets.pinned_bytes = 14926546560ull;     // exact c.shape.json:225 WDDM pinned budget
  home_budgets.ram_bytes = 28ull << 30;           // 28 GiB available RAM on 31.2 GB machine

  ResidencySolverInput sin;
  sin.manifest = &m;
  sin.shape = owner_plan.shape;
  sin.budgets = home_budgets;
  sin.speeds = speeds;
  sin.moves_off_device_in_other_phase = decode_off_gpu;
  sin.plan_name = "inkling2-32k-solved";
  sin.model_name = "inkling2";

  const auto solved = plan::solve_prefill_residency(sin);
  check(solved.ok, "solver succeeded on real Inkling-2-Mini (" + solved.error + ")");
  verify_json_roundtrip_and_fit(m, solved, home_budgets, "real_inkling_solved");
  check(solved.timing.total_ms <= owner_timing.total_ms + 1e-6,
        "solved plan is at least as fast as owner ring-2-pageable");

  std::printf("\n=== Owner ring-2-pageable vs Solved Plan (15109 MiB VRAM, 14.93 GB pinned, 28 GiB RAM) ===\n");
  auto print_summary = [](const char* name, const plan::WalkResult& wr, const plan::PassTiming& pt,
                          const plan::WalkPlan& wp) {
    std::printf("  %-22s | total=%7.1f ms (comp=%7.1f, exposed=%6.1f, startup=%5.1f, vmm=%5.1f, pub_vmm=%5.1f) | "
                "pull_ahead=%d stage_ahead=%d | peak=%7.1f MiB held=%7.1f MiB | res=%7.1f MiB pinned=%7.1f MiB "
                "pageable=%7.1f MiB privRAM=%7.1f MiB | H2D=%8.1f MiB stage=%8.1f MiB\n",
                name, pt.total_ms, pt.compute_total_ms, pt.exposed_transfer_total_ms, pt.startup_stall_ms,
                pt.vmm_pass_total_ms, pt.vmm_publish_ms, wp.pull_ahead, wp.stage_ahead,
                double(wr.peak_bytes) / double(1ull << 20), double(wr.arena_peak_bytes) / double(1ull << 20),
                double(wr.resident_bytes) / double(1ull << 20), double(wr.host_peak_bytes) / double(1ull << 20),
                double(wr.pageable_bytes) / double(1ull << 20),
                double(wr.host_peak_bytes + wr.pageable_bytes) / double(1ull << 20),
                double(wr.h2d_total) / double(1ull << 20), double(pt.stage_bytes_total) / double(1ull << 20));
  };
  print_summary("owner ring2-pageable", owner_wr, owner_timing, owner_wp);
  print_summary("solved (with decode)", solved.walk_result, solved.timing, solved.walk_plan);
  std::printf("  solver stats: method=%s walks=%zu res_objs=%d (%.1f MiB) pinned_objs=%d (%.1f MiB) "
              "pageable_objs=%d (%.1f MiB) other_phase_host=%.1f MiB\n",
              solved.search_method.c_str(), solved.walks_evaluated, solved.resident_weight_objects,
              double(solved.resident_weight_bytes) / double(1ull << 20), solved.streamed_pinned_weight_objects,
              double(solved.streamed_pinned_weight_bytes) / double(1ull << 20),
              solved.streamed_pageable_weight_objects,
              double(solved.streamed_pageable_weight_bytes) / double(1ull << 20),
              double(solved.walk_result.other_phase_host_bytes) / double(1ull << 20));

  if (const char* out_json = std::getenv("FLYX_SOLVER_OUT_JSON"); out_json && *out_json) {
    std::ofstream ofs(out_json);
    ofs << solved.plan_json;
    std::printf("  wrote solved plan JSON to %s\n", out_json);
  }
  if (const char* ps = std::getenv("FLYX_SOLVER_PRINT_STEPS"); ps && *ps && std::string(ps) != "0") {
    std::printf("\n=== Per-Step Priced Timing: Owner vs Solved (ms) ===\n");
    std::printf("  step | %-14s |  comp  |  vmm  | owner: exp   h2d  stage  step  | solved: exp   h2d  stage  step\n",
                "name");
    for (size_t s = 0; s < m.steps.size(); ++s) {
      const auto& o = owner_timing.steps[s];
      const auto& sv = solved.timing.steps[s];
      std::printf("  %4zu | %-14s | %6.2f | %5.2f | %5.2f %5.2f %6.2f %6.2f | %5.2f %5.2f %6.2f %6.2f\n", s,
                  m.steps[s].name.c_str(), sv.compute_ms, sv.vmm_ms, o.exposed_transfer_ms, o.h2d_ms, o.stage_ms,
                  o.step_ms, sv.exposed_transfer_ms, sv.h2d_ms, sv.stage_ms, sv.step_ms);
    }
  }

  // Real-model monotonic device-budget sweep (18 GiB down to 9.5 GiB).
  std::printf("\n=== Real Inkling Monotonic Device-Budget Sweep ===\n");
  uint64_t prev_res = UINT64_MAX;
  double prev_total_ms = 0.0;
  for (uint64_t gib_mib : {18432ull, 16384ull, 15109ull, 13312ull, 11776ull, 10240ull, 9850ull}) {
    ResidencySolverInput sw = sin;
    sw.budgets.device_bytes = gib_mib << 20;
    sw.candidate_pull_ahead = {1};
    sw.candidate_stage_ahead = {2};
    const auto r = plan::solve_prefill_residency(sw);
    check(r.ok, "real sweep " + std::to_string(gib_mib) + " MiB fits (" + r.error + ")");
    verify_json_roundtrip_and_fit(m, r, sw.budgets, "real_sweep");
    check(r.resident_weight_bytes <= prev_res, "real sweep: resident bytes monotonically non-increasing");
    check(r.timing.total_ms + 1e-6 >= prev_total_ms, "real sweep: total_ms monotonically non-decreasing");
    std::printf("  dev=%5llu MiB | held=%7.1f MiB | res=%7.1f MiB (%3d objs) | pinned=%7.1f MiB | pg=%7.1f MiB | "
                "privRAM=%7.1f MiB | total=%7.1f ms | H2D=%8.1f MiB\n",
                static_cast<unsigned long long>(gib_mib), double(r.held_vram_bytes) / double(1ull << 20),
                double(r.resident_weight_bytes) / double(1ull << 20), r.resident_weight_objects,
                double(r.pinned_peak_bytes) / double(1ull << 20),
                double(r.walk_result.pageable_bytes) / double(1ull << 20),
                double(r.private_host_ram_bytes) / double(1ull << 20), r.timing.total_ms,
                double(r.walk_result.h2d_total) / double(1ull << 20));
    prev_res = r.resident_weight_bytes;
    prev_total_ms = r.timing.total_ms;
  }
  {
    ResidencySolverInput too_small = sin;
    too_small.budgets.device_bytes = 8192ull << 20;  // below 9805 MiB floor
    const auto r = plan::solve_prefill_residency(too_small);
    check(!r.ok, "real Inkling 8192 MiB device budget is refused cleanly");
  }

  // Joint Shape x Residency Comparison for 32K, 64K (main case), and 128K.
  auto format_shape_label = [](const HandPlanShape& sh) {
    const int pr = (sh.pass_rows > 0 && sh.pass_rows < sh.rows) ? sh.pass_rows : sh.rows;
    char buf[96];
    if (sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 && sh.sub_rows < pr) {
      std::snprintf(buf, sizeof(buf), "lbl p=%d s=%d", pr, sh.sub_rows);
    } else {
      std::snprintf(buf, sizeof(buf), "pbp p=%d", pr);
    }
    return std::string(buf);
  };

  auto run_joint_request = [&](const char* title, int req_rows, int64_t ctx_len,
                               const std::vector<HandPlanShape>& cands, const char* out_env_var,
                               ResidencySolverResult* best_out) {
    ResidencySolverInput jin;
    jin.shape.rows = req_rows;
    jin.budgets = home_budgets;
    jin.candidate_shapes = cands;
    jin.candidate_pull_ahead = {1};
    jin.candidate_stage_ahead = {2};
    jin.plan_name = std::string("inkling2-") + std::to_string(req_rows / 1024) + "k-solved";
    jin.model_name = "inkling2";
    jin.build_manifest = [&](const HandPlanShape& sh) {
      ManifestRequest b;
      b.context = ctx_len;
      HandPlan hp;
      hp.shape = sh;
      return model->resource_manifest(plan::hand_plan_request(hp, b));
    };
    jin.build_speeds = [&](const ResourceManifest& tm, const HandPlanShape&, PrefillStepSpeeds* out_sp,
                           std::string* serr) {
      return plan::extract_prefill_step_speeds(tm, speed, make_step_work(tm), 27700000.0, vmm_home, out_sp, serr);
    };
    jin.build_other_phase_mask = build_decode_mask;

    const auto res = plan::solve_prefill_residency(jin);
    check(res.ok, std::string(title) + " joint solve succeeded (" + res.error + ")");
    if (res.ok) {
      const ResourceManifest bm = jin.build_manifest(res.hand_plan.shape);
      verify_json_roundtrip_and_fit(bm, res, home_budgets, title);
    }

    std::printf("\n=== %s (rows=%d, ctx=%lld, 15109 MiB VRAM, 14.93 GB pinned, 28 GiB RAM) ===\n", title, req_rows,
                static_cast<long long>(ctx_len));
    std::printf("  %-18s | status |  total ms |   comp ms |  exp ms |  vmm ms |  res MiB | held MiB |  H2D MiB |  D2H MiB | privRAM MiB | rrH/S rrPin | ex/in/xr/xc/as\n",
                "shape");
    for (const auto& s : res.evaluated_shapes) {
      const std::string lbl = format_shape_label(s.shape);
      if (!s.feasible) {
        std::printf("  %-18s | REFUSE | %s\n", lbl.c_str(), s.error.c_str());
        continue;
      }
      const bool is_best = res.ok &&
                           s.shape.pass_rows == res.hand_plan.shape.pass_rows &&
                           s.shape.order == res.hand_plan.shape.order &&
                           s.shape.sub_rows == res.hand_plan.shape.sub_rows;
      std::printf("  %-18s | %s | %9.1f | %9.1f | %7.1f | %7.1f | %8.1f | %8.1f | %8.1f | %8.1f | %11.1f | %2d/%2d %5.0f | %d/%d/%d/%d/%d\n",
                  lbl.c_str(), is_best ? " BEST " : "  ok  ", s.total_ms, s.compute_ms, s.exposed_transfer_ms,
                  s.vmm_pass_ms, double(s.resident_weight_bytes) / double(1ull << 20),
                  double(s.held_vram_bytes) / double(1ull << 20), double(s.h2d_total_bytes) / double(1ull << 20),
                  double(s.d2h_total_bytes) / double(1ull << 20),
                  double(s.private_host_ram_bytes) / double(1ull << 20), s.held_row_result_objects,
                  s.spilled_row_result_objects, double(s.row_result_pinned_peak_bytes) / double(1ull << 20),
                  s.speed_stats.exact_stages, s.speed_stats.interpolated_stages, s.speed_stats.extrapolated_rows_stages,
                  s.speed_stats.extrapolated_ctx_stages, s.speed_stats.extrapolated_attn_split_stages);
    }
    if (res.ok && out_env_var) {
      if (const char* p = std::getenv(out_env_var); p && *p) {
        std::ofstream ofs(p);
        ofs << res.plan_json;
        std::printf("  wrote %s JSON to %s\n", title, p);
      }
    }
    if (best_out) *best_out = res;
    std::fflush(stdout);
  };

  auto mk_shape = [](int rows, int pr, ManifestOrder ord, int sr) {
    HandPlanShape sh;
    sh.rows = rows;
    sh.pass_rows = (pr < rows) ? pr : 0;
    sh.order = ord;
    sh.sub_rows = (ord == ManifestOrder::layer_by_layer) ? sr : 0;
    return sh;
  };

  // 1) 32K Joint Shape x Residency (sub_rows 4096/8192/16384/32768 + pass_by_pass 4096/8192/16384).
  ResidencySolverResult best_32k;
  run_joint_request("Joint 32K", 32768, 33280,
                    std::vector<HandPlanShape>{
                        mk_shape(32768, 32768, ManifestOrder::pass_by_pass, 0),
                        mk_shape(32768, 32768, ManifestOrder::layer_by_layer, 16384),
                        mk_shape(32768, 32768, ManifestOrder::layer_by_layer, 8192),
                        mk_shape(32768, 32768, ManifestOrder::layer_by_layer, 4096),
                        mk_shape(32768, 16384, ManifestOrder::pass_by_pass, 0),
                        mk_shape(32768, 8192, ManifestOrder::pass_by_pass, 0),
                        mk_shape(32768, 4096, ManifestOrder::pass_by_pass, 0),
                    },
                    "FLYX_SOLVER_OUT_32K_JOINT_JSON", &best_32k);

  // 2) 64K Joint Shape x Residency (MAIN CASE).
  ResidencySolverResult best_64k;
  run_joint_request("Joint 64K", 65536, 66048,
                    std::vector<HandPlanShape>{
                        mk_shape(65536, 65536, ManifestOrder::pass_by_pass, 0),
                        mk_shape(65536, 65536, ManifestOrder::layer_by_layer, 32768),
                        mk_shape(65536, 65536, ManifestOrder::layer_by_layer, 16384),
                        mk_shape(65536, 65536, ManifestOrder::layer_by_layer, 8192),
                        mk_shape(65536, 65536, ManifestOrder::layer_by_layer, 4096),
                        mk_shape(65536, 32768, ManifestOrder::pass_by_pass, 0),
                        mk_shape(65536, 32768, ManifestOrder::layer_by_layer, 16384),
                        mk_shape(65536, 32768, ManifestOrder::layer_by_layer, 8192),
                        mk_shape(65536, 16384, ManifestOrder::pass_by_pass, 0),
                        mk_shape(65536, 8192, ManifestOrder::pass_by_pass, 0),
                        mk_shape(65536, 4096, ManifestOrder::pass_by_pass, 0),
                    },
                    "FLYX_SOLVER_OUT_64K_JSON", &best_64k);

  // Direct 64K alternatives comparison:
  //   (a) 64K solver pick
  //   (b) Owner-style all-streamed ring-2 pageable at 64K (tested on key shapes: pbp 65536, lbl 32768, lbl 16384, pbp 32768, pbp 16384)
  //   (c) 32K solved residency (5341.8 MiB) reused at 64K (tested on key shapes)
  std::printf("\n=== 64K Main Case: Solver Pick vs Owner-Style All-Streamed Ring-2 vs 32K Solved Residency Reused ===\n");
  auto eval_fixed_rules_64k = [&](const char* label, const HandPlan& rules_src, const HandPlanShape& sh) {
    HandPlan hp = rules_src;
    hp.shape = sh;
    ManifestRequest b;
    b.context = 66048;
    const ResourceManifest m64 = model->resource_manifest(plan::hand_plan_request(hp, b));
    plan::WalkPlan wp64;
    std::string werr;
    if (!plan::build_hand_plan_walk(hp, m64, &wp64, &werr)) {
      std::printf("  %-34s | %-18s | BUILD_FAIL: %s\n", label, format_shape_label(sh).c_str(), werr.c_str());
      return;
    }
    wp64.moves_off_device_in_other_phase = build_decode_mask(m64);
    plan::WalkOptions wo64;
    wo64.vmm = vmm_home;
    wo64.stage_bw_bytes_per_ms = 27700000.0;
    const auto wr64 = plan::walk(m64, wp64, wo64);
    PrefillStepSpeeds sp64;
    std::string serr;
    const bool ok_sp =
        plan::extract_prefill_step_speeds(m64, speed, make_step_work(m64), 27700000.0, vmm_home, &sp64, &serr);
    const auto pt64 = ok_sp ? plan::price_walk_pass(m64, wp64, wr64, sp64) : plan::PassTiming{};
    const uint64_t priv_ram = wr64.host_peak_bytes + wr64.pageable_bytes;
    const bool fits = wr64.valid && pt64.valid && wr64.arena_peak_bytes <= home_budgets.device_bytes &&
                      wr64.host_peak_bytes <= home_budgets.pinned_bytes && priv_ram <= home_budgets.ram_bytes;
    std::printf("  %-34s | %-18s | %s | total=%7.1f ms (comp=%7.1f exp=%5.1f vmm=%5.1f) | res=%7.1f MiB held=%7.1f MiB | H2D=%8.1f D2H=%7.1f | pinned=%7.1f pg=%7.1f privRAM=%7.1f MiB\n",
                label, format_shape_label(sh).c_str(), fits ? " FITS " : "OVERFL", pt64.total_ms,
                pt64.compute_total_ms, pt64.exposed_transfer_total_ms, pt64.vmm_pass_total_ms,
                double(wr64.resident_bytes) / double(1ull << 20), double(wr64.arena_peak_bytes) / double(1ull << 20),
                double(wr64.h2d_total) / double(1ull << 20), double(wr64.d2h_total) / double(1ull << 20),
                double(wr64.host_peak_bytes) / double(1ull << 20), double(wr64.pageable_bytes) / double(1ull << 20),
                double(priv_ram) / double(1ull << 20));
  };

  if (best_64k.ok) {
    eval_fixed_rules_64k("64K Solver Pick", best_64k.hand_plan, best_64k.hand_plan.shape);
  }
  for (const HandPlanShape& sh : {
           mk_shape(65536, 65536, ManifestOrder::pass_by_pass, 0),
           mk_shape(65536, 65536, ManifestOrder::layer_by_layer, 32768),
           mk_shape(65536, 65536, ManifestOrder::layer_by_layer, 16384),
           mk_shape(65536, 32768, ManifestOrder::pass_by_pass, 0),
           mk_shape(65536, 16384, ManifestOrder::pass_by_pass, 0),
       }) {
    eval_fixed_rules_64k("Owner all-streamed ring2-pageable", owner_plan, sh);
  }
  for (const HandPlanShape& sh : {
           mk_shape(65536, 65536, ManifestOrder::layer_by_layer, 32768),
           mk_shape(65536, 65536, ManifestOrder::layer_by_layer, 16384),
           mk_shape(65536, 32768, ManifestOrder::pass_by_pass, 0),
           mk_shape(65536, 16384, ManifestOrder::pass_by_pass, 0),
       }) {
    eval_fixed_rules_64k("32K solved residency reused @64K", solved.hand_plan, sh);
  }

  // Direct 32K & 64K comparison: row_result spill-all (hold=0) vs solver-decided hold_between_uses on lbl s=16384.
  auto compare_rr_hold = [&](const char* tag, int req_rows, int64_t ctx_len, int sub_rows) {
    HandPlanShape sh = mk_shape(req_rows, req_rows, ManifestOrder::layer_by_layer, sub_rows);
    ManifestRequest b;
    b.context = ctx_len;
    HandPlan hp;
    hp.shape = sh;
    const ResourceManifest tm = model->resource_manifest(plan::hand_plan_request(hp, b));
    PrefillStepSpeeds sp;
    std::string serr;
    check(plan::extract_prefill_step_speeds(tm, speed, make_step_work(tm), 27700000.0, vmm_home, &sp, &serr),
          std::string(tag) + " speeds extracted (" + serr + ")");
    ResidencySolverInput rin;
    rin.manifest = &tm;
    rin.shape = sh;
    rin.budgets = home_budgets;
    rin.speeds = sp;
    rin.moves_off_device_in_other_phase = build_decode_mask(tm);
    rin.candidate_pull_ahead = {1};
    rin.candidate_stage_ahead = {2};
    rin.plan_name = std::string("inkling2-") + tag;
    rin.model_name = "inkling2";

    rin.optimize_row_result_hold = false;
    const auto r_spill = plan::solve_prefill_residency(rin);
    rin.optimize_row_result_hold = true;
    const auto r_opt = plan::solve_prefill_residency(rin);
    check(r_spill.ok && r_opt.ok, std::string(tag) + " spill vs opt both fit");
    verify_json_roundtrip_and_fit(tm, r_opt, home_budgets, tag);

    auto pr_row = [&](const char* mode, const ResidencySolverResult& r) {
      std::printf("  %-18s %-10s | total=%7.1f ms (comp=%7.1f exp=%5.1f vmm=%5.1f) | res=%7.1f held=%7.1f | "
                  "H2D=%8.1f D2H=%7.1f | pinned=%7.1f (rrPin=%6.1f) pg=%6.1f privRAM=%7.1f | rrHeld=%2d/%2d\n",
                  tag, mode, r.timing.total_ms, r.timing.compute_total_ms, r.timing.exposed_transfer_total_ms,
                  r.timing.vmm_pass_total_ms, double(r.resident_weight_bytes) / double(1ull << 20),
                  double(r.held_vram_bytes) / double(1ull << 20), double(r.walk_result.h2d_total) / double(1ull << 20),
                  double(r.walk_result.d2h_total) / double(1ull << 20), double(r.pinned_peak_bytes) / double(1ull << 20),
                  double(r.row_result_pinned_peak_bytes) / double(1ull << 20),
                  double(r.walk_result.pageable_bytes) / double(1ull << 20),
                  double(r.private_host_ram_bytes) / double(1ull << 20), r.held_row_result_objects,
                  r.held_row_result_objects + r.spilled_row_result_objects);
    };
    pr_row("spill(0)", r_spill);
    pr_row("solver", r_opt);
    std::fflush(stdout);
  };
  std::printf("\n=== Row-Result Hold vs Spill Comparison (32K & 64K, lbl sub_rows=16384 / 8192 / 32768) ===\n");
  compare_rr_hold("32K lbl s=16384", 32768, 33280, 16384);
  compare_rr_hold("32K lbl s=8192", 32768, 33280, 8192);
  compare_rr_hold("64K lbl s=16384", 65536, 66048, 16384);
  compare_rr_hold("64K lbl s=8192", 65536, 66048, 8192);
  compare_rr_hold("64K lbl s=32768", 65536, 66048, 32768);

  // 3) 128K Joint Shape x Residency (context permitting: Inkling-2-Mini supports 1M ctx).
  ResidencySolverResult best_128k;
  run_joint_request("Joint 128K", 131072, 131584,
                    std::vector<HandPlanShape>{
                        mk_shape(131072, 131072, ManifestOrder::layer_by_layer, 32768),
                        mk_shape(131072, 131072, ManifestOrder::layer_by_layer, 16384),
                        mk_shape(131072, 65536, ManifestOrder::layer_by_layer, 16384),
                        mk_shape(131072, 32768, ManifestOrder::pass_by_pass, 0),
                        mk_shape(131072, 16384, ManifestOrder::pass_by_pass, 0),
                        mk_shape(131072, 8192, ManifestOrder::pass_by_pass, 0),
                    },
                    nullptr, &best_128k);
}

void test_decode_transition_ttft_formula() {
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
  wp.host_pageable = {1, 1, 0, 0};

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
}

}  // namespace

int main(int argc, char** argv) {
  const std::string plans_dir = argc > 1 ? argv[1] : "tools/plans";
  test_ring_overlap_pricing_by_hand();
  test_exact_solver_and_json_roundtrip();
  test_pinned_tier_shrinks_stage_ring();
  test_tight_ram_solved_by_gpu_residency();
  test_monotonic_device_budget_sweep_synthetic();
  test_joint_shape_and_residency_tradeoff();
  test_row_result_hold_decision();
  test_pinned_in_other_phase_constraint();
  test_decode_transition_ttft_formula();
  test_real_inkling_model(plans_dir);
  return test::finish("residency_solver_test");
}
