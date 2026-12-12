// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pull-ahead (ring) depth is not monotone, and it interacts with residency: a deeper ring can start its
// first pull later instead of slower compute, a tighter budget or a faster link flips the best depth, and
// fixing depth 1 can miss the joint optimum (case C: depth 1 keeps B resident at 5 ms; A resident at depth
// 2, with B's pull issued at step 0, reaches pure compute at 4 ms). The oracle below enumerates
// floor_plan + walk + price_walk_pass + check_hand_plan_fit itself; the solver must match it with the
// candidate depths passed explicitly. All cases: every streamed weight pinned, held granule 2 MiB.
// Two more production-walk facts are pinned below: held VRAM is not monotone in pull depth either (the
// depth-policy random search's trial 1767: held falls 7.50 -> 6.25 MiB from depth 2 to 3, so a budget that
// fits depth 3 can refuse depth 2; trial 1347's drop no longer reproduces after the multi-segment arena fix,
// held is flat there), and a zero-pageable winner at one stage depth must not skip the other stage depths
// (a pageable-staging leaf can win, or only fit, at the deeper stage), with duplicate depths searched once.
// The walk-budget tests at the end pin ResidencySolverInput::max_walks on these same cases: default 0 is the
// unlimited search above, the budget never crosses, a truncated search keeps its complete winner and is never
// exact (a failure then is no proof), and a budget spent exactly by the final candidate still traverses whole.
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "tests/common/check.h"

using namespace flyx;
using interfaces::Access;
using interfaces::ManifestOrder;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;
using interfaces::StepUse;
using plan::Keep;
using plan::PrefillBudgets;
using plan::PrefillStepSpeeds;
using test::check;

namespace {

constexpr uint64_t kMiB = 1ull << 20;

bool near(double a, double b) { return std::abs(a - b) < 1e-9; }

int add_obj(ResourceManifest& m, const char* name, int layer, uint64_t bytes,
            ObjectKind kind = ObjectKind::dense_weights, int part = 0, uint32_t expert_first = 0,
            uint32_t expert_count = 0) {
  ResourceObject o;
  o.name = name;
  o.kind = kind;
  o.owner = {OwnerKind::layer, layer};
  o.part = part;
  o.bytes = bytes;
  o.expert_first = expert_first;
  o.expert_count = expert_count;
  return m.add_object(o);
}

void add_step(ResourceManifest& m, const char* name, int i, uint64_t ws, std::vector<StepUse> uses) {
  ResourceStep s;
  s.kind = StepKind::layer;
  s.name = name;
  s.visit = s.physical_layer = i;
  s.rows = 16;
  s.uses = std::move(uses);
  if (ws > 0) s.workspace_ops = {{"ws", ws}};
  m.steps.push_back(std::move(s));
}

PrefillStepSpeeds speeds(const std::vector<double>& compute_ms, double link_mib_per_ms) {
  PrefillStepSpeeds sp;
  sp.step_compute_ms = compute_ms;
  const double rate = link_mib_per_ms * double(kMiB);
  sp.pcie_h2d_bytes_per_ms = rate;
  sp.pcie_d2h_bytes_per_ms = rate;
  sp.stage_bytes_per_ms = rate;
  sp.host_ddr_bytes_per_ms = 0.0;  // no shared host-DDR cap
  sp.pcie_mapped_bytes_per_ms = 0.0;
  return sp;
}

struct Row {
  int depth = -1;
  int mask = -1;  // -1: floor plan (every weight streamed); else bit j = object j resident
  bool valid = false;
  bool fit = false;
  uint64_t held = 0;
  double pass_ms = 0.0;
};

// One hand-priced candidate: floor_plan with the depth and residency mask overridden, all pinned.
Row eval(const ResourceManifest& m, const std::vector<double>& compute_ms, double link_mib_per_ms, int depth,
         int mask, uint64_t budget_mib) {
  plan::WalkPlan wp = plan::floor_plan(m);
  wp.pull_ahead = depth;
  wp.stage_ahead = 0;
  wp.host_pageable.assign(m.objects.size(), 0);  // pinned fixed
  if (mask >= 0) {
    for (size_t j = 0; j < m.objects.size(); ++j)
      wp.keep[j] = (mask & (1 << int(j))) ? Keep::resident : Keep::streamed;
  }
  plan::WalkOptions wo;
  wo.held_granule_bytes = 2 * kMiB;
  const plan::WalkResult wr = plan::walk(m, wp, wo);
  const plan::PassTiming t = plan::price_walk_pass(m, wp, wr, speeds(compute_ms, link_mib_per_ms));
  Row r;
  r.depth = depth;
  r.mask = mask;
  r.valid = wr.valid && t.valid;
  r.held = wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes;
  r.pass_ms = t.pass_ms;
  PrefillBudgets b;
  b.device_bytes = budget_mib * kMiB;  // pinned/RAM unchecked: the pinned tier is fixed by construction
  r.fit = wr.valid && plan::check_hand_plan_fit(wr, m, b, nullptr);
  return r;
}

// Cheapest fit row at one depth (or every depth when depth < 0); ties on pass_ms take the smaller held.
const Row* best_of(const std::vector<Row>& rows, int depth = -1) {
  const Row* best = nullptr;
  for (const Row& r : rows) {
    if (!r.valid || !r.fit || (depth >= 0 && r.depth != depth)) continue;
    if (!best || r.pass_ms < best->pass_ms - 1e-9 ||
        (near(r.pass_ms, best->pass_ms) && r.held < best->held))
      best = &r;
  }
  return best;
}

std::vector<Row> streamed_depths(const ResourceManifest& m, const std::vector<double>& compute_ms,
                                 double link_mib_per_ms, uint64_t budget_mib) {
  std::vector<Row> rows;
  for (int d = 1; d <= 3; ++d) rows.push_back(eval(m, compute_ms, link_mib_per_ms, d, -1, budget_mib));
  return rows;
}

ResourceManifest make_a() {  // only step 2 reads X (2 MiB streamed); workspace 6/4/4 MiB
  ResourceManifest m;
  const int x = add_obj(m, "X", 2, 2 * kMiB);
  add_step(m, "s0", 0, 6 * kMiB, {});
  add_step(m, "s1", 1, 4 * kMiB, {});
  add_step(m, "s2", 2, 4 * kMiB, {{x, 0, 2 * kMiB, Access::read}});
  return m;
}

ResourceManifest make_b(uint64_t ws0, uint64_t ws1, uint64_t ws2) {  // 0.5 MiB streamed at every step
  ResourceManifest m;
  const int a = add_obj(m, "A", 0, kMiB / 2);
  const int b = add_obj(m, "B", 1, kMiB / 2);
  const int c = add_obj(m, "C", 2, kMiB / 2);
  add_step(m, "s0", 0, ws0, {{a, 0, kMiB / 2, Access::read}});
  add_step(m, "s1", 1, ws1, {{b, 0, kMiB / 2, Access::read}});
  add_step(m, "s2", 2, ws2, {{c, 0, kMiB / 2, Access::read}});
  return m;
}

ResourceManifest make_c() {  // A 1 MiB at step 0, B 2 MiB at step 2, workspace only at step 3 (2 MiB)
  ResourceManifest m;
  const int a = add_obj(m, "A", 0, 1 * kMiB);
  const int b = add_obj(m, "B", 2, 2 * kMiB);
  add_step(m, "s0", 0, 0, {{a, 0, 1 * kMiB, Access::read}});
  add_step(m, "s1", 1, 0, {});
  add_step(m, "s2", 2, 0, {{b, 0, 2 * kMiB, Access::read}});
  add_step(m, "s3", 3, 2 * kMiB, {});
  return m;
}

// Case A: depth 2 hides the 2 MiB pull behind steps 0-1 (3 ms) but holds 8 MiB; depth 1 holds 6 MiB at
// 4 ms; depth 3 pays the pull before step 0 (5 ms). So the 8 -> 7 MiB budget flips the best depth 2 -> 1,
// and a 2 MiB/ms link (or a 2 ms step 1) makes depths 1 and 2 tie at 3 (resp. 4) ms, where depth 1 wins
// on held bytes.
void test_a_budget_and_link_flip_the_best_depth() {
  const ResourceManifest m = make_a();
  const std::vector<double> compute = {1.0, 1.0, 1.0};
  const std::vector<Row> rows = streamed_depths(m, compute, 1.0, 8);
  check(rows[0].valid && near(rows[0].pass_ms, 4.0) && rows[0].held == 6 * kMiB,
        "A depth 1: 4 ms at 6 MiB held");
  check(rows[1].valid && near(rows[1].pass_ms, 3.0) && rows[1].held == 8 * kMiB,
        "A depth 2: 3 ms at 8 MiB held");
  check(rows[2].valid && near(rows[2].pass_ms, 5.0) && rows[2].pass_ms > rows[1].pass_ms,
        "A depth 3 is slower than depth 2 (the pull moves before step 0)");
  const Row* best8 = best_of(rows);
  check(best8 && best8->depth == 2 && near(best8->pass_ms, 3.0), "A best at 8 MiB is depth 2 (3 ms)");
  const std::vector<Row> rows7 = streamed_depths(m, compute, 1.0, 7);
  const Row* best7 = best_of(rows7);
  check(best7 && best7->depth == 1 && near(best7->pass_ms, 4.0),
        "A best at 7 MiB flips to depth 1 (depth 2's 8 MiB held no longer fits)");

  const std::vector<Row> fast = streamed_depths(m, compute, 2.0, 8);
  const Row* fast_best = best_of(fast);
  check(fast[1].valid && near(fast[1].pass_ms, 3.0) && fast_best && fast_best->depth == 1 &&
            near(fast_best->pass_ms, 3.0),
        "A at a 2 MiB/ms link: depths 1 and 2 tie at 3 ms, depth 1 wins on held bytes");

  const std::vector<Row> long_step = streamed_depths(m, {1.0, 2.0, 1.0}, 1.0, 8);
  const Row* long_best = best_of(long_step);
  check(long_step[1].valid && near(long_step[1].pass_ms, 4.0) && long_best && long_best->depth == 1 &&
            near(long_best->pass_ms, 4.0),
        "A with a 2 ms step 1: depths 1 and 2 tie at 4 ms, depth 1 wins on held bytes");
}

// Case B: with 1 ms compute hiding each 0.5 MiB pull, a deeper ring only lengthens the startup pull
// before step 0, so cost rises strictly with depth (3.5 / 4 / 4.5 ms) at either workspace. The larger
// workspaces push held to the 8 MiB granule, where a 7 MiB budget has no feasible depth at all.
void test_b_deeper_is_slower() {
  const std::vector<double> compute = {1.0, 1.0, 1.0};
  const std::vector<Row> rows = streamed_depths(make_b(0, 0, 0), compute, 1.0, 4);
  check(rows[0].valid && near(rows[0].pass_ms, 3.5) && near(rows[1].pass_ms, 4.0) &&
            near(rows[2].pass_ms, 4.5),
        "B (no workspace): 3.5 / 4 / 4.5 ms at depths 1 / 2 / 3, strictly slower when deeper");
  const Row* best = best_of(rows);
  check(best && best->depth == 1 && near(best->pass_ms, 3.5), "B best is depth 1");

  const ResourceManifest ws = make_b(6 * kMiB, 4 * kMiB, 4 * kMiB);
  const std::vector<Row> rows_ws = streamed_depths(ws, compute, 1.0, 8);
  check(rows_ws[0].valid && rows_ws[0].held == 8 * kMiB && near(rows_ws[0].pass_ms, 3.5) &&
            near(rows_ws[2].pass_ms, 4.5),
        "B with workspace 6/4/4 MiB: same prices, held rounded to 8 MiB at every depth");
  const Row* best_ws = best_of(rows_ws);
  check(best_ws && best_ws->depth == 1, "B with workspace: best at 8 MiB is depth 1");
  const std::vector<Row> rows_ws7 = streamed_depths(ws, compute, 1.0, 7);
  check(best_of(rows_ws7) == nullptr, "B with workspace: no depth fits a 7 MiB budget");
}

// Case C (core): compute 1.5/0.5/1/1 ms, link 1 MiB/ms, device budget 4 MiB. At depth 1 the best fit
// keeps B resident (5 ms, A streamed); jointly searching depths 1..4, keeping A resident at depth 2
// issues B's 2 MiB pull at step 0, hides it behind steps 0-1 and reaches pure compute (4 ms) as the
// unique fit optimum. The solver, given candidate depths {1,2,3,4} explicitly, must find that plan.
void test_c_depth_must_be_searched_jointly_with_residency() {
  const ResourceManifest m = make_c();
  const std::vector<double> compute = {1.5, 0.5, 1.0, 1.0};
  std::vector<Row> rows;
  for (int d = 1; d <= 4; ++d)
    for (int mask = 0; mask < 4; ++mask) rows.push_back(eval(m, compute, 1.0, d, mask, 4));

  const Row* best1 = best_of(rows, 1);
  check(best1 && best1->mask == 2 && near(best1->pass_ms, 5.0),
        "C at fixed depth 1: best fit keeps B resident (mask 2) at 5 ms");
  const Row* best = best_of(rows);
  check(best && best->depth == 2 && best->mask == 1 && near(best->pass_ms, 4.0),
        "C joint optimum: depth 2 keeping A resident (mask 1) at 4 ms");
  int optima = 0;
  for (const Row& r : rows)
    if (r.valid && r.fit && near(r.pass_ms, best ? best->pass_ms : -1.0)) ++optima;
  check(best && optima == 1, "C joint optimum at 4 MiB is unique");

  plan::ResidencySolverInput in;
  in.manifest = &m;
  in.shape = {16, ManifestOrder::layer_by_layer, 16};
  in.budgets.device_bytes = 4 * kMiB;
  in.budgets.pinned_bytes = 64 * kMiB;  // generous: only the device budget binds, as in the oracle above
  in.budgets.ram_bytes = 64 * kMiB;
  in.fixed_host_pageable = {0, 0};  // every weight pinned, as in the oracle
  in.speeds = speeds(compute, 1.0);
  in.candidate_pull_ahead = {1, 2, 3, 4};
  in.candidate_stage_ahead = {1};  // pinned-only: the stage depth prices nothing
  in.held_granule_bytes = 2 * kMiB;
  in.emit_hand_plan_json = false;
  const plan::ResidencySolverResult res = plan::solve_prefill_residency(in);
  check(res.ok, "C solver succeeds with explicit candidate depths (" + res.error + ")");
  if (!res.ok) return;
  check(res.exact, "C solver claims exactness over the searched depths x residency masks");
  check(res.walk_plan.pull_ahead == 2 && res.walk_plan.keep.size() == m.objects.size() &&
            res.walk_plan.keep[0] == Keep::resident && res.walk_plan.keep[1] == Keep::streamed,
        "C solver picks depth 2 keeping A resident and B streamed");
  check(best && near(res.timing.pass_ms, best->pass_ms) && near(res.timing.pass_ms, 4.0),
        "C solver pass matches the enumerated joint optimum (4 ms)");
  check(plan::check_hand_plan_fit(res.walk_result, m, in.budgets, nullptr),
        "C solver plan fits the 4 MiB device budget");
}

// Production walk (floor plan + walk, no solver): held VRAM need not grow with pull depth. Trial 1347 of the
// depth-policy random search (2 objects, 7 steps, stage 2, granule 256 KiB, packed residents) once fell
// 4.50 -> 4.00 MiB from depth 2 to 3; after the multi-segment arena fix it is flat (3.50 MiB at depths 1-4), so
// it no longer serves as the counterexample. Trial 1767 from the same search (4 objects, 6 steps, stage 1)
// still drops: held 7.50 -> 6.25 MiB and pinned 8.00 -> 9.75 MiB from depth 2 to 3, so a 6.25 MiB device
// budget fits depth 3 and refuses depth 2 at the same keep/tiers.
void test_production_walk_held_is_not_monotone_in_depth() {
  auto walk_at = [](const ResourceManifest& m, plan::WalkPlan base, int depth) {
    base.pull_ahead = depth;
    plan::WalkOptions wo;
    wo.held_granule_bytes = kMiB / 4;
    wo.pack_resident_weights_in_pool = true;
    return plan::walk(m, base, wo);
  };
  auto held_of = [](const plan::WalkResult& wr) {
    return wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes;
  };

  ResourceManifest m47;
  const int w0 = add_obj(m47, "W0", 0, 5 * kMiB / 4, ObjectKind::expert_group, 0, 0, 8);
  const int w1 = add_obj(m47, "W1", 1, kMiB / 4, ObjectKind::dense_weights, 1);
  add_step(m47, "s0", 0, kMiB, {});
  add_step(m47, "s1", 1, kMiB, {{w1, 0, kMiB / 4, Access::read}});
  add_step(m47, "s2", 2, kMiB, {{w0, 0, 5 * kMiB / 4, Access::read}, {w1, 0, kMiB / 4, Access::read}});
  add_step(m47, "s3", 3, 2 * kMiB, {});
  add_step(m47, "s4", 4, 2 * kMiB, {{w0, 0, 5 * kMiB / 4, Access::read}});
  add_step(m47, "s5", 5, 2 * kMiB, {{w1, 0, kMiB / 4, Access::read}});
  add_step(m47, "s6", 6, 0, {});
  plan::WalkPlan base47 = plan::floor_plan(m47);
  base47.host_pageable.assign(m47.objects.size(), 0);
  base47.keep[w0] = Keep::streamed;
  base47.keep[w1] = Keep::streamed;
  base47.stage_ahead = 2;
  const plan::WalkResult t47_d2 = walk_at(m47, base47, 2);
  const plan::WalkResult t47_d3 = walk_at(m47, base47, 3);
  check(t47_d2.valid && t47_d3.valid && held_of(t47_d2) == 7 * kMiB / 2 && held_of(t47_d3) == 7 * kMiB / 2 &&
            t47_d2.host_peak_bytes == t47_d3.host_peak_bytes,
        "trial 1347 after the multi-segment arena fix: held is flat at 3.50 MiB (its 4.50 -> 4.00 drop is gone)");

  ResourceManifest m67;
  const int a0 = add_obj(m67, "W0", 0, 5 * kMiB / 4, ObjectKind::expert_group, 0, 0, 8);
  const int a1 = add_obj(m67, "W1", 1, 3 * kMiB / 2, ObjectKind::dense_weights, 1);
  const int a2 = add_obj(m67, "W2", 2, 7 * kMiB / 4, ObjectKind::dense_weights, 2);
  const int a3 = add_obj(m67, "W3", 3, kMiB, ObjectKind::dense_weights, 3);
  add_step(m67, "s0", 0, 0, {{a0, 0, 5 * kMiB / 4, Access::read}, {a1, 0, 3 * kMiB / 2, Access::read}});
  add_step(m67, "s1", 1, 0, {{a3, 0, kMiB, Access::read}});
  add_step(m67, "s2", 2, 0, {{a0, 0, 5 * kMiB / 4, Access::read}});
  add_step(m67, "s3", 3, 0, {{a0, 0, 5 * kMiB / 4, Access::read}, {a3, 0, kMiB, Access::read}});
  add_step(m67, "s4", 4, 2 * kMiB, {{a2, 0, 7 * kMiB / 4, Access::read}});
  add_step(m67, "s5", 5, kMiB, {{a1, 0, 3 * kMiB / 2, Access::read}, {a3, 0, kMiB, Access::read}});
  plan::WalkPlan base67 = plan::floor_plan(m67);
  base67.host_pageable = {0, 0, 1, 0};
  base67.keep[a0] = Keep::streamed;
  base67.keep[a1] = Keep::streamed;
  base67.keep[a2] = Keep::streamed;
  base67.keep[a3] = Keep::resident;
  base67.stage_ahead = 1;
  const plan::WalkResult d2 = walk_at(m67, base67, 2);
  const plan::WalkResult d3 = walk_at(m67, base67, 3);
  check(d2.valid && d3.valid, "trial 1767 walks are valid at depths 2 and 3");
  check(held_of(d2) == 15 * kMiB / 2 && held_of(d3) == 25 * kMiB / 4 && held_of(d3) < held_of(d2),
        "trial 1767: held falls 7.50 -> 6.25 MiB from depth 2 to 3");
  check(d2.host_peak_bytes == 8 * kMiB && d3.host_peak_bytes == 39 * kMiB / 4,
        "trial 1767: pinned rises 8.00 -> 9.75 MiB over the same step");
  PrefillBudgets b;
  b.device_bytes = 25 * kMiB / 4;
  check(!plan::check_hand_plan_fit(d2, m67, b, nullptr) && plan::check_hand_plan_fit(d3, m67, b, nullptr),
        "trial 1767: a 6.25 MiB device budget refuses depth 2 and fits depth 3");
}

// Stage depths are searched jointly with residency, never skipped on a zero-pageable winner. X (4 MiB,
// pageable host tier fixed) is read at step 4, Y (2 MiB, pinned) at step 1; compute 4/1/2/2/1/1 ms and every
// lane at 1 MiB/ms, pull_ahead fixed at 2, device budget 8 MiB (keeping both resident would hold 10 MiB).
// At stage 1, X's staging starts too late: the best fit keeps X resident and streams Y pinned (mask 1,
// 13 ms, 0 pageable bytes). At stage 2 the staging hides behind steps 0-1 and the pull behind steps 2-3, so
// keeping Y resident and streaming X pageable (mask 2) reaches 11 ms. Skipping stage 2 because the stage-1
// winner stages nothing would return the 13 ms plan.
void test_stage_depths_not_skipped_by_a_zero_pageable_winner() {
  ResourceManifest m;
  const int x = add_obj(m, "X", 4, 4 * kMiB, ObjectKind::dense_weights, 0);
  const int y = add_obj(m, "Y", 1, 2 * kMiB, ObjectKind::dense_weights, 1);
  add_step(m, "s0", 0, 0, {});
  add_step(m, "s1", 1, 0, {{y, 0, 2 * kMiB, Access::read}});
  add_step(m, "s2", 2, 0, {});
  add_step(m, "s3", 3, 0, {});
  add_step(m, "s4", 4, 0, {{x, 0, 4 * kMiB, Access::read}});
  add_step(m, "s5", 5, 4 * kMiB, {});
  const std::vector<double> compute = {4.0, 1.0, 2.0, 2.0, 1.0, 1.0};

  struct SRow {
    int stage = 0;
    int mask = -1;  // bit 0: X resident, bit 1: Y resident
    bool valid = false;
    bool fit = false;
    double pass_ms = 0.0;
    uint64_t held = 0;
    uint64_t pageable = 0;
  };
  auto eval_stage = [&](int stage, int mask) {
    plan::WalkPlan wp = plan::floor_plan(m);
    wp.pull_ahead = 2;
    wp.stage_ahead = stage;
    wp.host_pageable = {1, 0};
    wp.keep[x] = (mask & 1) ? Keep::resident : Keep::streamed;
    wp.keep[y] = (mask & 2) ? Keep::resident : Keep::streamed;
    plan::WalkOptions wo;
    wo.held_granule_bytes = 2 * kMiB;
    const plan::WalkResult wr = plan::walk(m, wp, wo);
    const plan::PassTiming t = plan::price_walk_pass(m, wp, wr, speeds(compute, 1.0));
    SRow r;
    r.stage = stage;
    r.mask = mask;
    r.valid = wr.valid && t.valid;
    r.pass_ms = t.pass_ms;
    r.held = wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes;
    r.pageable = wr.pageable_bytes;
    PrefillBudgets b;
    b.device_bytes = 8 * kMiB;
    r.fit = wr.valid && plan::check_hand_plan_fit(wr, m, b, nullptr);
    return r;
  };
  auto best_at = [&](int stage) {
    SRow best;
    bool have = false;
    for (int mask = 0; mask < 4; ++mask) {
      const SRow r = eval_stage(stage, mask);
      if (!r.valid || !r.fit) continue;
      if (!have || r.pass_ms < best.pass_ms - 1e-9 ||
          (near(r.pass_ms, best.pass_ms) && r.held < best.held)) {
        best = r;
        have = true;
      }
    }
    return best;
  };
  const SRow s1 = best_at(1);
  check(s1.mask == 1 && near(s1.pass_ms, 13.0) && s1.held == 8 * kMiB && s1.pageable == 0,
        "stage 1 oracle: best fit keeps X resident, streams Y pinned (mask 1, 13 ms, 0 pageable bytes)");
  const SRow s2 = best_at(2);
  check(s2.mask == 2 && near(s2.pass_ms, 11.0) && s2.held == 6 * kMiB && s2.pageable == 4 * kMiB,
        "stage 2 oracle: best fit streams X pageable, keeps Y resident (mask 2, 11 ms)");
  const SRow both1 = eval_stage(1, 3);
  const SRow both2 = eval_stage(2, 3);
  check(both1.valid && both2.valid && !both1.fit && !both2.fit && both1.held == 10 * kMiB,
        "keeping both resident is faster still (11 ms) but holds 10 MiB, outside the 8 MiB budget");

  auto solve_with = [&](std::vector<int> pulls, std::vector<int> stages, double link, size_t max_walks = 0) {
    plan::ResidencySolverInput in;
    in.manifest = &m;
    in.shape = {16, ManifestOrder::layer_by_layer, 16};
    in.budgets.device_bytes = 8 * kMiB;
    in.budgets.pinned_bytes = 64 * kMiB;
    in.budgets.ram_bytes = 64 * kMiB;
    in.fixed_host_pageable = {1, 0};
    in.speeds = speeds(compute, link);
    in.candidate_pull_ahead = std::move(pulls);
    in.candidate_stage_ahead = std::move(stages);
    in.held_granule_bytes = 2 * kMiB;
    in.emit_hand_plan_json = false;
    in.max_walks = max_walks;
    return plan::solve_prefill_residency(in);
  };

  // Duplicated pull/stage depths and stage 0 (= the pull, 2) dedup to the normalized pairs {2}x{1, 2}: three
  // non-pruned leaves per pair, searched exactly once each, and the stage-2 winner is not skipped.
  const plan::ResidencySolverResult res = solve_with({2, 2}, {1, 2, 2, 0}, 1.0);
  check(res.ok, "stage solver succeeds with duplicated depths (" + res.error + ")");
  if (!res.ok) return;
  check(res.exact, "stage solver is exact over the normalized depths (deduped pairs are proven duplicates)");
  check(res.walk_plan.pull_ahead == 2 && res.walk_plan.stage_ahead == 2 &&
            res.walk_plan.keep[x] == Keep::streamed && res.walk_plan.keep[y] == Keep::resident &&
            near(res.timing.pass_ms, 11.0),
        "stage solver finds the stage-2 pageable-staging winner (11 ms), not the stage-1 zero-pageable one");
  check(res.walks_evaluated == 6,
        "duplicate pull/stage depths are walked once: 3 leaves x 2 normalized stage depths = 6 walks");

  const plan::ResidencySolverResult zero = solve_with({2}, {0}, 1.0);
  check(zero.ok && zero.exact && zero.walk_plan.stage_ahead == 2 && near(zero.timing.pass_ms, 11.0) &&
            zero.walks_evaluated == 3,
        "stage 0 alone reads as the pull depth (stage 2): the same winner in 3 walks");

  // A negative stage depth names no walk: dropped beside a legal one, refused when it is the whole list.
  const plan::ResidencySolverResult mixed = solve_with({2}, {-1, 1}, 1.0);
  check(mixed.ok && mixed.exact && near(mixed.timing.pass_ms, 13.0) && mixed.walks_evaluated == 3 &&
            mixed.walk_plan.keep[x] == Keep::resident,
        "a negative stage beside a legal one is dropped: only stage 1 is searched (13 ms winner)");
  const plan::ResidencySolverResult neg = solve_with({2}, {-1, -5}, 1.0);
  check(!neg.ok && !neg.exact && neg.walks_evaluated == 0 &&
            neg.error.find("stage_ahead candidates {-1, -5}") != std::string::npos &&
            neg.error.find("none is substituted") != std::string::npos,
        "an all-negative explicit stage list refuses the shape, substituting nothing");

  // Unpriced leaves prove nothing: with no link rate every timing is refused, so the failure is no proof that
  // the domain is empty, however the (here impossible) search ends.
  const plan::ResidencySolverResult unpriced = solve_with({2}, {1, 2}, 0.0);
  check(!unpriced.ok && !unpriced.exact && unpriced.error.find("not a proof") != std::string::npos &&
            unpriced.error.find("no feasible plan fits") == std::string::npos,
        "unpriced leaves are not claimed as an exact no-feasible-plan proof");

  // The same normalized pairs ({2}x{1,2}, deduped) under a walk budget: 6 walks traverse them exactly (final
  // candidate spends the budget, nothing is truncated); 5 cuts the last stage-2 leaf (the winner's), and 3
  // cuts stage 2 outright after stage 1's complete winner. Both keep a complete winner and are never exact.
  const plan::ResidencySolverResult stage_exact = solve_with({2, 2}, {1, 2, 2, 0}, 1.0, 6);
  check(stage_exact.ok && stage_exact.exact && !stage_exact.budget_exhausted &&
            stage_exact.walks_evaluated == 6 && near(stage_exact.timing.pass_ms, 11.0),
        "stage budget of exactly the traversal (6) still proves the normalized pairs exact");
  // Leaf order per stage is none, X resident, Y resident, so 5 walks reach only stage 2's X-resident leaf: the
  // retained winner is still stage 1's complete X-resident plan (its stage depth canonicalizes to 0, nothing
  // pageable), at 13 ms, where 6 walks find the 11 ms stage-2 Y-resident plan.
  const plan::ResidencySolverResult stage_cut = solve_with({2, 2}, {1, 2, 2, 0}, 1.0, 5);
  check(stage_cut.ok && !stage_cut.exact && stage_cut.budget_exhausted && stage_cut.walks_evaluated == 5 &&
            stage_cut.walk_plan.keep[x] == Keep::resident && near(stage_cut.timing.pass_ms, 13.0),
        "stage budget of 5 stops before the stage-2 winner's leaf and keeps stage 1's complete winner");
  const plan::ResidencySolverResult stage_first = solve_with({2, 2}, {1, 2, 2, 0}, 1.0, 3);
  check(stage_first.ok && !stage_first.exact && stage_first.budget_exhausted && stage_first.walks_evaluated == 3 &&
            stage_first.walk_plan.keep[x] == Keep::resident && near(stage_first.timing.pass_ms, 13.0),
        "stage budget of 3 keeps stage 1's complete winner (13 ms) when stage 2 is never walked");
}

// Case C under max_walks: 3 non-pruned leaves at each of depths 1..4 (12 walks, one pinned walk per leaf).
// Exactly enough walks traverses the whole domain (exact, not exhausted); one short truncates the final leaf and
// keeps the depth-2 winner; 5 stops before that winner's leaf (6 reaches it); 1 evaluates only the first leaf.
void test_walk_budget_single_shape() {
  const ResourceManifest m = make_c();
  const std::vector<double> compute = {1.5, 0.5, 1.0, 1.0};
  auto solve_c = [&](size_t max_walks) {
    plan::ResidencySolverInput in;
    in.manifest = &m;
    in.shape = {16, ManifestOrder::layer_by_layer, 16};
    in.budgets.device_bytes = 4 * kMiB;
    in.budgets.pinned_bytes = 64 * kMiB;
    in.budgets.ram_bytes = 64 * kMiB;
    in.fixed_host_pageable = {0, 0};
    in.speeds = speeds(compute, 1.0);
    in.candidate_pull_ahead = {1, 2, 3, 4};
    in.candidate_stage_ahead = {1};
    in.held_granule_bytes = 2 * kMiB;
    in.emit_hand_plan_json = false;
    in.max_walks = max_walks;
    return plan::solve_prefill_residency(in);
  };

  const plan::ResidencySolverResult unlimited = solve_c(0);
  check(unlimited.ok && unlimited.exact && !unlimited.budget_exhausted && unlimited.walks_evaluated == 12,
        "C with max_walks 0 is the unlimited search: 3 leaves x 4 depths = 12 walks, exact");
  const plan::ResidencySolverResult just = solve_c(unlimited.walks_evaluated);
  check(just.ok && just.exact && !just.budget_exhausted && just.walks_evaluated == unlimited.walks_evaluated &&
            just.walk_plan.pull_ahead == 2 && just.timing.total_ms == unlimited.timing.total_ms,
        "C with a budget of exactly the traversal: complete, exact, not exhausted, the same winner");

  const plan::ResidencySolverResult cut = solve_c(unlimited.walks_evaluated - 1);
  check(cut.ok && !cut.exact && cut.budget_exhausted && cut.walks_evaluated == unlimited.walks_evaluated - 1 &&
            cut.walk_plan.pull_ahead == 2 && cut.walk_plan.keep[0] == Keep::resident &&
            cut.walk_plan.keep[1] == Keep::streamed && near(cut.timing.pass_ms, 4.0),
        "C one walk short: truncated on the final leaf, the complete depth-2 winner (4 ms) is kept");
  const plan::ResidencySolverResult cut2 = solve_c(unlimited.walks_evaluated - 1);
  check(cut2.walks_evaluated == cut.walks_evaluated && cut2.exact == cut.exact &&
            cut2.budget_exhausted == cut.budget_exhausted && cut2.walk_plan.pull_ahead == cut.walk_plan.pull_ahead &&
            cut2.timing.total_ms == cut.timing.total_ms,
        "C one walk short, twice: the truncated result is deterministic");

  // Leaf order per depth is none, B resident, A resident: 5 walks end at depth 2's B leaf, so the retained
  // winner is depth 1's complete B-resident plan (5 ms); the 4 ms depth-2 A plan is its depth's 3rd leaf (walk 6).
  const plan::ResidencySolverResult mid = solve_c(5);
  check(mid.ok && !mid.exact && mid.budget_exhausted && mid.walks_evaluated == 5 &&
            mid.walk_plan.pull_ahead == 1 && mid.walk_plan.keep[0] == Keep::streamed &&
            mid.walk_plan.keep[1] == Keep::resident && near(mid.timing.pass_ms, 5.0),
        "C with 5 walks stops before the depth-2 winner's leaf and keeps depth 1's complete winner, not exact");
  const plan::ResidencySolverResult winner_leaf = solve_c(6);
  check(winner_leaf.ok && !winner_leaf.exact && winner_leaf.budget_exhausted && winner_leaf.walks_evaluated == 6 &&
            winner_leaf.walk_plan.pull_ahead == 2 && winner_leaf.walk_plan.keep[0] == Keep::resident &&
            near(winner_leaf.timing.pass_ms, 4.0),
        "C with 6 walks evaluates the depth-2 winner itself, then truncates before its next leaf");

  const Row first = eval(m, compute, 1.0, 1, 0, 4);  // the first leaf in enumeration order: depth 1, none resident
  const plan::ResidencySolverResult one = solve_c(1);
  check(one.walks_evaluated == 1 && one.budget_exhausted && !one.exact && one.ok == first.fit,
        "C with 1 walk evaluates only the first leaf and reports the truncation");
  if (one.ok) {
    check(one.walk_plan.pull_ahead == 1 && one.walk_plan.keep[0] == Keep::streamed &&
              one.walk_plan.keep[1] == Keep::streamed,
          "C with 1 walk returns that first leaf when it fits");
  }
}

// Case B with workspace, at a 7 MiB budget nothing fits (held rounds to 8 MiB at every depth: an exact refusal
// unlimited). Exactly the walks of that refusal still prove it; one short only reports not finding a plan.
void test_walk_budget_unsolvable_boundary() {
  const ResourceManifest m = make_b(6 * kMiB, 4 * kMiB, 4 * kMiB);
  const std::vector<double> compute = {1.0, 1.0, 1.0};
  auto solve_b = [&](size_t max_walks) {
    plan::ResidencySolverInput in;
    in.manifest = &m;
    in.shape = {16, ManifestOrder::layer_by_layer, 16};
    in.budgets.device_bytes = 7 * kMiB;
    in.budgets.pinned_bytes = 64 * kMiB;
    in.budgets.ram_bytes = 64 * kMiB;
    in.fixed_host_pageable = {0, 0, 0};
    in.speeds = speeds(compute, 1.0);
    in.candidate_pull_ahead = {1, 2, 3};
    in.candidate_stage_ahead = {1};
    in.held_granule_bytes = 2 * kMiB;
    in.emit_hand_plan_json = false;
    in.max_walks = max_walks;
    return plan::solve_prefill_residency(in);
  };

  const plan::ResidencySolverResult unlimited = solve_b(0);
  check(!unlimited.ok && unlimited.exact && !unlimited.budget_exhausted && unlimited.walks_evaluated > 0 &&
            unlimited.error.find("no feasible plan fits") != std::string::npos,
        "B at 7 MiB unlimited: an exact proof that no depth fits");
  const plan::ResidencySolverResult just = solve_b(unlimited.walks_evaluated);
  check(!just.ok && just.exact && !just.budget_exhausted && just.walks_evaluated == unlimited.walks_evaluated &&
            just.error.find("no feasible plan fits") != std::string::npos,
        "B with exactly the proving walks: still the exact no-fit proof, not exhausted");
  const plan::ResidencySolverResult cut = solve_b(unlimited.walks_evaluated - 1);
  check(!cut.ok && !cut.exact && cut.budget_exhausted && cut.walks_evaluated == unlimited.walks_evaluated - 1 &&
            cut.error.find("not a proof") != std::string::npos &&
            cut.error.find("no feasible plan fits") == std::string::npos,
        "B one walk short of the proof: truncated, and only 'not a proof' is reported");
}

// One budget across a joint shape search: the same case-C manifest under two shapes, either of which alone takes
// 12 walks. The first shape's winner survives any later truncation; exactly 24 walks traverse both shapes exact.
void test_walk_budget_shared_across_shapes() {
  const ResourceManifest m = make_c();
  const std::vector<double> compute = {1.5, 0.5, 1.0, 1.0};
  auto solve_shapes = [&](size_t max_walks) {
    plan::ResidencySolverInput in;
    in.shape = {32, ManifestOrder::layer_by_layer, 16};
    in.budgets.device_bytes = 4 * kMiB;
    in.budgets.pinned_bytes = 64 * kMiB;
    in.budgets.ram_bytes = 64 * kMiB;
    in.candidate_shapes = {{16, ManifestOrder::layer_by_layer, 16}, {32, ManifestOrder::layer_by_layer, 16}};
    in.build_manifest = [&m](const plan::HandPlanShape&) { return m; };
    in.build_speeds = [&compute](const ResourceManifest&, const plan::HandPlanShape&, PrefillStepSpeeds* sp,
                                 std::string*) {
      *sp = speeds(compute, 1.0);
      return true;
    };
    in.build_fixed_host_pageable_mask = [](const ResourceManifest& mm) {
      return std::vector<uint8_t>(mm.objects.size(), 0);
    };
    in.candidate_pull_ahead = {1, 2, 3, 4};
    in.candidate_stage_ahead = {1};
    in.held_granule_bytes = 2 * kMiB;
    in.emit_hand_plan_json = false;
    in.max_walks = max_walks;
    return plan::solve_prefill_residency(in);
  };

  const plan::ResidencySolverResult unlimited = solve_shapes(0);
  check(unlimited.ok && unlimited.exact && !unlimited.budget_exhausted && unlimited.walks_evaluated == 24 &&
            unlimited.evaluated_shapes.size() == 2 && unlimited.evaluated_shapes[0].walks_evaluated == 12 &&
            unlimited.evaluated_shapes[1].walks_evaluated == 12,
        "two shapes unlimited: 12 walks each, exact");
  const plan::ResidencySolverResult just = solve_shapes(24);
  check(just.ok && just.exact && !just.budget_exhausted && just.walks_evaluated == 24,
        "two shapes with exactly 24: the whole joint traversal completes exact");
  const plan::ResidencySolverResult first_only = solve_shapes(12);
  check(first_only.ok && !first_only.exact && first_only.budget_exhausted && first_only.walks_evaluated == 12 &&
            first_only.hand_plan.shape.rows == 16 && first_only.evaluated_shapes.size() == 2 &&
            first_only.evaluated_shapes[0].feasible && !first_only.evaluated_shapes[0].budget_exhausted &&
            !first_only.evaluated_shapes[1].feasible && first_only.evaluated_shapes[1].budget_exhausted &&
            first_only.evaluated_shapes[1].walks_evaluated == 0 &&
            first_only.evaluated_shapes[1].error.find("walk budget was exhausted") != std::string::npos,
        "budget spent by shape 1: its winner stands, shape 2 is recorded unsearched");
  const plan::ResidencySolverResult off = solve_shapes(23);
  check(off.ok && !off.exact && off.budget_exhausted && off.walks_evaluated == 23 &&
            off.evaluated_shapes.size() == 2 && off.evaluated_shapes[1].feasible &&
            off.evaluated_shapes[1].walks_evaluated == 11 && off.evaluated_shapes[1].budget_exhausted,
        "one walk short across shapes: shape 2 stops on its final leaf, nothing crossed the cap");
}

}  // namespace

int main() {
  test_a_budget_and_link_flip_the_best_depth();
  test_b_deeper_is_slower();
  test_c_depth_must_be_searched_jointly_with_residency();
  test_production_walk_held_is_not_monotone_in_depth();
  test_stage_depths_not_skipped_by_a_zero_pageable_winner();
  test_walk_budget_single_shape();
  test_walk_budget_unsolvable_boundary();
  test_walk_budget_shared_across_shapes();
  return test::finish("residency_depth_test");
}
