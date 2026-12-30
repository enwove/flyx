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
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_projection.h"
#include "tests/common/check.h"
#include "tests/common/one_pass_prompt.h"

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

// How a pass is bound, with the 2 MiB held granule every case here uses.
plan::WalkOptions bound_pass() {
  plan::PassWalkContract contract;
  contract.held_granule_bytes = 2 * kMiB;
  return plan::pass_walk_options(contract);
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
  const plan::WalkResult wr = plan::walk(m, wp, bound_pass());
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

  test::OnePassPrompt in;
  in.manifest = &m;
  in.shape = {16, ManifestOrder::layer_by_layer, 16};
  in.budgets.device_bytes = 4 * kMiB;
  in.budgets.pinned_bytes = 64 * kMiB;  // generous: only the device budget binds, as in the oracle above
  in.budgets.ram_bytes = 64 * kMiB;
  in.fixed_host_pageable = {0, 0};  // every weight pinned, as in the oracle
  in.speeds = speeds(compute, 1.0);
  in.candidate_pull_ahead = {1, 2, 3, 4};
  in.candidate_stage_ahead = {1};  // pinned-only: the stage depth prices nothing
  in.contract.held_granule_bytes = 2 * kMiB;
  const plan::ResidencySolverResult res = test::solve_one_pass(in);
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
    const plan::WalkResult wr = plan::walk(m, wp, bound_pass());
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
    test::OnePassPrompt in;
    in.manifest = &m;
    in.shape = {16, ManifestOrder::layer_by_layer, 16};
    in.budgets.device_bytes = 8 * kMiB;
    in.budgets.pinned_bytes = 64 * kMiB;
    in.budgets.ram_bytes = 64 * kMiB;
    in.fixed_host_pageable = {1, 0};
    in.speeds = speeds(compute, link);
    in.candidate_pull_ahead = std::move(pulls);
    in.candidate_stage_ahead = std::move(stages);
    in.contract.held_granule_bytes = 2 * kMiB;
    in.max_walks = max_walks;
    return test::solve_one_pass(in);
  };

  // Duplicated pull/stage depths and stage 0 (= the pull, 2) dedup to the normalized pairs {2}x{1, 2}: four leaves
  // per pair, searched exactly once each, and the stage-2 winner is not skipped.
  const plan::ResidencySolverResult res = solve_with({2, 2}, {1, 2, 2, 0}, 1.0);
  check(res.ok, "stage solver succeeds with duplicated depths (" + res.error + ")");
  if (!res.ok) return;
  check(res.exact, "stage solver is exact over the normalized depths (deduped pairs are proven duplicates)");
  check(res.walk_plan.pull_ahead == 2 && res.walk_plan.stage_ahead == 2 &&
            res.walk_plan.keep[x] == Keep::streamed && res.walk_plan.keep[y] == Keep::resident &&
            near(res.timing.pass_ms, 11.0),
        "stage solver finds the stage-2 pageable-staging winner (11 ms), not the stage-1 zero-pageable one");
  check(res.walks_evaluated == 8,
        "duplicate pull/stage depths are walked once: 4 leaves x 2 normalized stage depths = 8 walks");

  const plan::ResidencySolverResult zero = solve_with({2}, {0}, 1.0);
  check(zero.ok && zero.exact && zero.walk_plan.stage_ahead == 2 && near(zero.timing.pass_ms, 11.0) &&
            zero.walks_evaluated == 4,
        "stage 0 alone reads as the pull depth (stage 2): the same winner in 4 walks");

  // A negative stage depth names no walk: dropped beside a legal one, refused when it is the whole list.
  const plan::ResidencySolverResult mixed = solve_with({2}, {-1, 1}, 1.0);
  check(mixed.ok && mixed.exact && near(mixed.timing.pass_ms, 13.0) && mixed.walks_evaluated == 4 &&
            mixed.walk_plan.keep[x] == Keep::resident,
        "a negative stage beside a legal one is dropped: only stage 1 is searched (13 ms winner)");
  const plan::ResidencySolverResult neg = solve_with({2}, {-1, -5}, 1.0);
  check(!neg.ok && !neg.exact && neg.walks_evaluated == 0 &&
            neg.error.find("stage_ahead candidates {-1, -5}") != std::string::npos &&
            neg.error.find("none is substituted") != std::string::npos,
        "an all-negative explicit stage list refuses the shape, substituting nothing");

  // Without a link rate nothing can be priced: the shape is refused before any walk, and that proves nothing about
  // the domain.
  const plan::ResidencySolverResult unpriced = solve_with({2}, {1, 2}, 0.0);
  check(!unpriced.ok && !unpriced.exact && unpriced.walks_evaluated == 0 &&
            unpriced.error.find("prefill pricing") != std::string::npos &&
            unpriced.error.find("no feasible plan fits") == std::string::npos,
        "a solve that cannot be priced is not claimed as an exact no-feasible-plan proof (" + unpriced.error + ")");

  // The same normalized pairs ({2}x{1,2}, deduped) under a walk budget: 8 walks traverse them exactly (final
  // candidate spends the budget, nothing is truncated); 6 stops before stage 2's third leaf (the winner's), and 4
  // cuts stage 2 outright after stage 1's complete winner. Both keep a complete winner and are never exact.
  const plan::ResidencySolverResult stage_exact = solve_with({2, 2}, {1, 2, 2, 0}, 1.0, 8);
  check(stage_exact.ok && stage_exact.exact && !stage_exact.budget_exhausted &&
            stage_exact.walks_evaluated == 8 && near(stage_exact.timing.pass_ms, 11.0),
        "stage budget of exactly the traversal (8) still proves the normalized pairs exact");
  // Leaf order per stage is none, X resident, Y resident, both, so 6 walks reach only stage 2's X-resident leaf: the
  // retained winner is still stage 1's complete X-resident plan (its stage depth canonicalizes to 0, nothing
  // pageable), at 13 ms, where 7 walks find the 11 ms stage-2 Y-resident plan.
  const plan::ResidencySolverResult stage_cut = solve_with({2, 2}, {1, 2, 2, 0}, 1.0, 6);
  check(stage_cut.ok && !stage_cut.exact && stage_cut.budget_exhausted && stage_cut.walks_evaluated == 6 &&
            stage_cut.walk_plan.keep[x] == Keep::resident && near(stage_cut.timing.pass_ms, 13.0),
        "stage budget of 6 stops before the stage-2 winner's leaf and keeps stage 1's complete winner");
  const plan::ResidencySolverResult stage_winner = solve_with({2, 2}, {1, 2, 2, 0}, 1.0, 7);
  check(stage_winner.ok && stage_winner.budget_exhausted && near(stage_winner.timing.pass_ms, 11.0),
        "stage budget of 7 reaches the stage-2 winner's leaf");
  const plan::ResidencySolverResult stage_first = solve_with({2, 2}, {1, 2, 2, 0}, 1.0, 4);
  check(stage_first.ok && !stage_first.exact && stage_first.budget_exhausted && stage_first.walks_evaluated == 4 &&
            stage_first.walk_plan.keep[x] == Keep::resident && near(stage_first.timing.pass_ms, 13.0),
        "stage budget of 4 keeps stage 1's complete winner (13 ms) when stage 2 is never walked");
}

// Case C under max_walks: 4 leaves at each of depths 1..4 (16 walks, one pinned walk per leaf).
// Exactly enough walks traverses the whole domain (exact, not exhausted); one short truncates the final leaf and
// keeps the depth-2 winner; 6 stops before that winner's leaf (7 reaches it); 1 evaluates only the first leaf.
void test_walk_budget_single_shape() {
  const ResourceManifest m = make_c();
  const std::vector<double> compute = {1.5, 0.5, 1.0, 1.0};
  auto solve_c = [&](size_t max_walks) {
    test::OnePassPrompt in;
    in.manifest = &m;
    in.shape = {16, ManifestOrder::layer_by_layer, 16};
    in.budgets.device_bytes = 4 * kMiB;
    in.budgets.pinned_bytes = 64 * kMiB;
    in.budgets.ram_bytes = 64 * kMiB;
    in.fixed_host_pageable = {0, 0};
    in.speeds = speeds(compute, 1.0);
    in.candidate_pull_ahead = {1, 2, 3, 4};
    in.candidate_stage_ahead = {1};
    in.contract.held_granule_bytes = 2 * kMiB;
    in.max_walks = max_walks;
    return test::solve_one_pass(in);
  };

  const plan::ResidencySolverResult unlimited = solve_c(0);
  check(unlimited.ok && unlimited.exact && !unlimited.budget_exhausted && unlimited.walks_evaluated == 16,
        "C with max_walks 0 is the unlimited search: 4 leaves x 4 depths = 16 walks, exact");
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

  // Leaf order per depth is none, B resident, A resident, both: 6 walks end at depth 2's B leaf, so the retained
  // winner is depth 1's complete B-resident plan (5 ms); the 4 ms depth-2 A plan is its depth's 3rd leaf (walk 7).
  const plan::ResidencySolverResult mid = solve_c(6);
  check(mid.ok && !mid.exact && mid.budget_exhausted && mid.walks_evaluated == 6 &&
            mid.walk_plan.pull_ahead == 1 && mid.walk_plan.keep[0] == Keep::streamed &&
            mid.walk_plan.keep[1] == Keep::resident && near(mid.timing.pass_ms, 5.0),
        "C with 6 walks stops before the depth-2 winner's leaf and keeps depth 1's complete winner, not exact");
  const plan::ResidencySolverResult winner_leaf = solve_c(7);
  check(winner_leaf.ok && !winner_leaf.exact && winner_leaf.budget_exhausted && winner_leaf.walks_evaluated == 7 &&
            winner_leaf.walk_plan.pull_ahead == 2 && winner_leaf.walk_plan.keep[0] == Keep::resident &&
            near(winner_leaf.timing.pass_ms, 4.0),
        "C with 7 walks evaluates the depth-2 winner itself, then truncates before its next leaf");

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
    test::OnePassPrompt in;
    in.manifest = &m;
    in.shape = {16, ManifestOrder::layer_by_layer, 16};
    in.budgets.device_bytes = 7 * kMiB;
    in.budgets.pinned_bytes = 64 * kMiB;
    in.budgets.ram_bytes = 64 * kMiB;
    in.fixed_host_pageable = {0, 0, 0};
    in.speeds = speeds(compute, 1.0);
    in.candidate_pull_ahead = {1, 2, 3};
    in.candidate_stage_ahead = {1};
    in.contract.held_granule_bytes = 2 * kMiB;
    in.max_walks = max_walks;
    return test::solve_one_pass(in);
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
// 16 walks. The first shape's winner survives any later truncation; exactly 32 walks traverse both shapes exact.
void test_walk_budget_shared_across_shapes() {
  const ResourceManifest m = make_c();
  const std::vector<double> compute = {1.5, 0.5, 1.0, 1.0};
  auto solve_shapes = [&](size_t max_walks) {
    test::OnePassPrompt in;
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
    in.contract.held_granule_bytes = 2 * kMiB;
    in.max_walks = max_walks;
    return test::solve_one_pass(in);
  };

  const plan::ResidencySolverResult unlimited = solve_shapes(0);
  check(unlimited.ok && unlimited.exact && !unlimited.budget_exhausted && unlimited.walks_evaluated == 32 &&
            unlimited.evaluated_shapes.size() == 2 && unlimited.evaluated_shapes[0].walks_evaluated == 16 &&
            unlimited.evaluated_shapes[1].walks_evaluated == 16,
        "two shapes unlimited: 16 walks each, exact");
  const plan::ResidencySolverResult just = solve_shapes(32);
  check(just.ok && just.exact && !just.budget_exhausted && just.walks_evaluated == 32,
        "two shapes with exactly 32: the whole joint traversal completes exact");
  const plan::ResidencySolverResult first_only = solve_shapes(16);
  check(first_only.ok && !first_only.exact && first_only.budget_exhausted && first_only.walks_evaluated == 16 &&
            first_only.hand_plan.shape.rows == 16 && first_only.evaluated_shapes.size() == 2 &&
            first_only.evaluated_shapes[0].feasible && !first_only.evaluated_shapes[0].budget_exhausted &&
            !first_only.evaluated_shapes[1].feasible && first_only.evaluated_shapes[1].budget_exhausted &&
            first_only.evaluated_shapes[1].walks_evaluated == 0 &&
            first_only.evaluated_shapes[1].error.find("walk budget was exhausted") != std::string::npos,
        "budget spent by shape 1: its winner stands, shape 2 is recorded unsearched");
  const plan::ResidencySolverResult off = solve_shapes(31);
  check(off.ok && !off.exact && off.budget_exhausted && off.walks_evaluated == 31 &&
            off.evaluated_shapes.size() == 2 && off.evaluated_shapes[1].feasible &&
            off.evaluated_shapes[1].walks_evaluated == 15 && off.evaluated_shapes[1].budget_exhausted,
        "one walk short across shapes: shape 2 stops on its final leaf, nothing crossed the cap");
}

// propose_deeper_prefill_depth (the production-default probe's depth pick): a heuristic over one candidate's own walk,
// checked here against the real walk + price_walk_pass on the fixtures above, plus its refusals.
plan::WalkPlan masked_plan(const ResourceManifest& m, int pull, int stage, int mask, bool pageable) {
  plan::WalkPlan wp = plan::floor_plan(m);
  wp.pull_ahead = pull;
  wp.stage_ahead = stage;
  wp.host_pageable.assign(m.objects.size(), pageable ? 1 : 0);
  for (size_t j = 0; j < m.objects.size(); ++j) wp.keep[j] = (mask & (1 << int(j))) ? Keep::resident : Keep::streamed;
  return wp;
}

plan::WalkResult walk_2mib(const ResourceManifest& m, const plan::WalkPlan& wp) {
  plan::WalkOptions wo;
  wo.held_granule_bytes = 2 * kMiB;
  return plan::walk(m, wp, wo);
}

void test_deeper_depth_proposal() {
  // Case C at depth 1 keeping A resident: B's 2 ms pull is issued at step 1 and hides only 0.5 ms (5.5 ms). Two steps
  // of compute (1.5 + 0.5 ms) cover it, so depth 2 is proposed, and the real pricer agrees it is 4 ms and fits.
  const ResourceManifest c = make_c();
  const std::vector<double> c_compute = {1.5, 0.5, 1.0, 1.0};
  const plan::WalkPlan c1 = masked_plan(c, 1, 0, 1, false);
  const plan::WalkResult c1w = walk_2mib(c, c1);
  const std::optional<plan::DeeperDepthProposal> pc =
      plan::propose_deeper_prefill_depth(c, c1, c1w, speeds(c_compute, 1.0), int(c.steps.size()));
  check(pc.has_value() && pc->pull_ahead == 2 && pc->stage_ahead == 0,
        "C: a pull two steps of compute cover proposes pull 2 (nothing pageable: the raw stage 0 stays)");
  const Row c_d1 = eval(c, c_compute, 1.0, 1, 1, 4);
  const Row c_d2 = eval(c, c_compute, 1.0, 2, 1, 4);
  if (pc) {
    check(near(pc->source_replay_ms, c_d1.pass_ms) && near(pc->replay_ms, c_d2.pass_ms) &&
              near(pc->replay_ms, 4.0) && near(pc->source_replay_ms, 5.5),
          "C: the replay matches price_walk_pass at both depths (5.5 -> 4 ms)");
  }
  check(c_d2.valid && c_d2.fit && c_d2.pass_ms < c_d1.pass_ms - 1.0, "C: the proposed depth is a real gain that fits");

  // Nothing pulled (every weight resident): nothing to hide, no proposal.
  const plan::WalkPlan c_all = masked_plan(c, 1, 0, 3, false);
  check(!plan::propose_deeper_prefill_depth(c, c_all, walk_2mib(c, c_all), speeds(c_compute, 1.0), 4),
        "all resident: no transfer to hide, no proposal");
  // The pull limit binds: depth 1 is the deepest legal one.
  check(!plan::propose_deeper_prefill_depth(c, c1, c1w, speeds(c_compute, 1.0), 1), "pull limit 1: no proposal");
  // Inputs it cannot read refuse rather than guess.
  check(!plan::propose_deeper_prefill_depth(c, c1, c1w, speeds({1.5, 0.5, 1.0}, 1.0), 4),
        "step speeds of another length: no proposal");
  check(!plan::propose_deeper_prefill_depth(c, c1, c1w, speeds({1.5, std::nan(""), 1.0, 1.0}, 1.0), 4),
        "a NaN step time: no proposal");
  check(!plan::propose_deeper_prefill_depth(c, c1, c1w, speeds({1.5, -0.5, 1.0, 1.0}, 1.0), 4),
        "a negative step time: no proposal");
  check(!plan::propose_deeper_prefill_depth(c, c1, c1w, speeds(c_compute, 0.0), 4), "no H2D rate: no proposal");

  // Short head: X's 2 ms pull is used at step 1 behind only 0.5 ms of compute; no number of earlier steps covers it,
  // and a deeper ring would only move it before the pass (the same stall), so nothing is proposed.
  ResourceManifest h;
  const int x = add_obj(h, "X", 1, 2 * kMiB);
  add_step(h, "s0", 0, 0, {});
  add_step(h, "s1", 1, 0, {{x, 0, 2 * kMiB, Access::read}});
  add_step(h, "s2", 2, 0, {});
  const plan::WalkPlan h1 = masked_plan(h, 1, 0, 0, false);
  check(!plan::propose_deeper_prefill_depth(h, h1, walk_2mib(h, h1), speeds({0.5, 1.0, 1.0}, 1.0), 3),
        "a pull no earlier compute covers: no proposal (startup only)");

  // Pageable: Z (2 MiB) read at step 3, staged two steps before its pull (stage 2 ms, pull 2 ms), compute 2/2/1/1 ms:
  // pull 1 exposes 1 ms (7 ms). Pull 2 issues the pull at step 1 behind a stage done before the pass (6 ms); stage 2
  // already covers the stage, so the stage depth stays.
  ResourceManifest z;
  const int zo = add_obj(z, "Z", 0, 2 * kMiB);
  add_step(z, "s0", 0, 0, {});
  add_step(z, "s1", 1, 0, {});
  add_step(z, "s2", 2, 0, {});
  add_step(z, "s3", 3, 0, {{zo, 0, 2 * kMiB, Access::read}});
  const std::vector<double> z_compute = {2.0, 2.0, 1.0, 1.0};
  const plan::WalkPlan z1 = masked_plan(z, 1, 2, 0, true);
  const plan::WalkResult z1w = walk_2mib(z, z1);
  check(z1w.valid && z1w.pageable_bytes > 0, "Z streams from pageable RAM");
  const std::optional<plan::DeeperDepthProposal> pz =
      plan::propose_deeper_prefill_depth(z, z1, z1w, speeds(z_compute, 1.0), 4);
  check(pz.has_value() && pz->pull_ahead == 2 && pz->stage_ahead == 2, "Z: pull 2 at stage 2 is proposed");
  if (pz) {
    const plan::WalkPlan z2 = masked_plan(z, pz->pull_ahead, pz->stage_ahead, 0, true);
    const plan::WalkResult z2w = walk_2mib(z, z2);
    const plan::PassTiming t1 = plan::price_walk_pass(z, z1, z1w, speeds(z_compute, 1.0));
    const plan::PassTiming t2 = plan::price_walk_pass(z, z2, z2w, speeds(z_compute, 1.0));
    check(t1.valid && t2.valid && near(t1.pass_ms, pz->source_replay_ms) && near(t2.pass_ms, pz->replay_ms) &&
              t2.pass_ms < t1.pass_ms - 0.5,
          "Z: the real pricer agrees with the replay at both depths, and the proposal is faster");
  }

  // Deterministic: the same inputs give the same proposal.
  const std::optional<plan::DeeperDepthProposal> pc2 =
      plan::propose_deeper_prefill_depth(c, c1, c1w, speeds(c_compute, 1.0), int(c.steps.size()));
  check(pc && pc2 && pc2->pull_ahead == pc->pull_ahead && pc2->stage_ahead == pc->stage_ahead &&
            pc2->replay_ms == pc->replay_ms,
        "the proposal is deterministic");
}

// Hand-built walks for the proposal's replay, placed as resource_walk places them (pull at use - pull_ahead, stage at
// that minus the effective stage depth, before the pass when negative; no write-back stage clamp), and priced by the
// real price_walk_pass on a manifest of the same steps. Depth arithmetic in int64 so INT_MAX depths stay defined.
struct SynthPull {
  int object;
  uint64_t bytes;
  int use;
};
struct SynthWb {
  int step;
  int object;
  uint64_t bytes;
};

ResourceManifest synth_manifest(int n, const std::vector<uint64_t>& object_bytes) {
  ResourceManifest m;
  for (size_t i = 0; i < object_bytes.size(); ++i) add_obj(m, "o", int(i), object_bytes[i]);
  for (int s = 0; s < n; ++s) add_step(m, "s", s, 0, {});
  return m;
}

plan::WalkResult synth_walk(int n, int pull_ahead, int stage_ahead, const std::vector<SynthPull>& pulls,
                            const std::vector<SynthWb>& wbs, const std::vector<int>& pageable_objects = {}) {
  plan::WalkResult r;
  r.steps.resize(size_t(n));
  const int64_t P = pull_ahead;
  const int64_t S = stage_ahead > 0 ? int64_t(stage_ahead) : P;
  for (const SynthPull& p : pulls) {
    const plan::Piece piece{p.object, 0, p.bytes, 0};
    r.steps[size_t(p.use)].h2d_before += p.bytes;
    r.h2d_total += p.bytes;
    bool pageable = false;
    for (int o : pageable_objects) pageable = pageable || o == p.object;
    if (pageable) {
      r.pageable_bytes += p.bytes;
      const int64_t stage_step = int64_t(p.use) - P - S;
      if (stage_step < 0) r.stage_before_first.push_back(piece);
      else r.steps[size_t(stage_step)].stage.push_back(piece);
    }
    const int64_t pull_step = int64_t(p.use) - P;
    if (pull_step < 0) r.pull_before_first.push_back(piece);
    else r.steps[size_t(pull_step)].pull_for_next.push_back(piece);
  }
  for (const SynthWb& w : wbs) {
    r.steps[size_t(w.step)].write_back.push_back(plan::Piece{w.object, 0, w.bytes, 0});
    r.steps[size_t(w.step)].d2h_after += w.bytes;
    r.d2h_total += w.bytes;
  }
  return r;
}

double synth_price(const ResourceManifest& m, int pull_ahead, int stage_ahead, int mask, bool pageable,
                   const plan::WalkResult& w, const PrefillStepSpeeds& sp, double* step0_start = nullptr) {
  const plan::WalkPlan wp = masked_plan(m, pull_ahead, stage_ahead, mask, pageable);
  const plan::PassTiming t = plan::price_walk_pass(m, wp, w, sp);
  check(t.valid, "synthetic walk prices (" + t.error + ")");
  if (step0_start && !t.steps.empty()) *step0_start = t.steps[0].comp_start_ms;
  return t.valid ? t.pass_ms : -1.0;
}

// An empty pull issues no copy job: its use step waits for nothing, least of all an earlier write-back on the FIFO.
// W (3 ms) is written back after step 1 (copy FIFO 2..5); Y (2 ms) is read at step 4. Depth 1 issues Y at step 3 behind
// that write-back (8 ms); depth 3 issues it at step 1 ahead of it (7 ms). A replay whose empty pulls for uses 2-3 join
// the FIFO would hold step 3 until 5 and replay depth 1 at 9 ms; a bound off compute alone (step 3's 3 ms covers Y)
// would stop at depth 1 and propose nothing.
void test_deeper_depth_empty_pull_behind_write_back() {
  const ResourceManifest m = synth_manifest(5, {3 * kMiB, 2 * kMiB});
  const std::vector<double> compute = {1.0, 1.0, 1.0, 3.0, 1.0};
  const PrefillStepSpeeds sp = speeds(compute, 1.0);
  const std::vector<SynthPull> pulls = {{1, 2 * kMiB, 4}};
  const std::vector<SynthWb> wbs = {{1, 0, 3 * kMiB}};
  const plan::WalkResult w1 = synth_walk(5, 1, 0, pulls, wbs);
  const double real1 = synth_price(m, 1, 0, 0, false, w1, sp);
  const double real2 = synth_price(m, 2, 0, 0, false, synth_walk(5, 2, 0, pulls, wbs), sp);
  const double real3 = synth_price(m, 3, 0, 0, false, synth_walk(5, 3, 0, pulls, wbs), sp);
  check(near(real1, 8.0) && near(real2, 8.0) && near(real3, 7.0),
        "write-back fixture: the real pricer gives 8 / 8 / 7 ms at depths 1 / 2 / 3");
  const std::optional<plan::DeeperDepthProposal> p =
      plan::propose_deeper_prefill_depth(m, masked_plan(m, 1, 0, 0, false), w1, sp, 5);
  check(p.has_value() && p->pull_ahead == 3 && p->stage_ahead == 0,
        "write-back fixture: pull 3 is proposed (the issue ahead of the write-back), raw stage 0 kept");
  if (p) {
    check(near(p->source_replay_ms, real1) && near(p->replay_ms, real3),
          "write-back fixture: the replay matches price_walk_pass at the source and the proposal (8 -> 7 ms)");
  }
}

// The startup is one merged pull: every step below pull_ahead waits for all of pull_before_first, as the pricer's
// reads_first_pull does. A (1 ms, step 0) and B (3 ms, step 1) behind 2 ms of step-0 VMM: depth 1 overlaps B with step
// 0 (7 ms); depth 2 starts step 0 only once A and B are both in (4 ms), also 7 ms. A per-use chained startup would let
// step 0 start at 2 ms at depth 2 and replay it at 6 ms: a gain that does not exist.
void test_deeper_depth_merged_startup() {
  const ResourceManifest m = synth_manifest(3, {1 * kMiB, 3 * kMiB});
  const std::vector<double> compute = {1.0, 1.0, 1.0};
  const PrefillStepSpeeds sp = speeds(compute, 1.0);
  const std::vector<SynthPull> pulls = {{0, 1 * kMiB, 0}, {1, 3 * kMiB, 1}};
  plan::WalkResult w1 = synth_walk(3, 1, 0, pulls, {});
  plan::WalkResult w2 = synth_walk(3, 2, 0, pulls, {});
  w1.steps[0].vmm_overhead_ms = w2.steps[0].vmm_overhead_ms = 2.0;  // no speeds.vmm: the pricer keeps all of it
  double start0 = -1.0;
  const double real1 = synth_price(m, 1, 0, 0, false, w1, sp);
  const double real2 = synth_price(m, 2, 0, 0, false, w2, sp, &start0);
  check(near(real1, 7.0) && near(real2, 7.0) && near(start0, 4.0),
        "merged startup: the real pricer gives 7 ms at depths 1 and 2, step 0 at depth 2 behind both pulls (4 ms)");
  check(!plan::propose_deeper_prefill_depth(m, masked_plan(m, 1, 0, 0, false), w1, sp, 3),
        "merged startup: no deeper depth replays faster, nothing proposed");
}

// Only the stage depth helps: Z (pageable, 2 MiB) is read at step 3; the pull is fast (0.5 ms at 4 MiB/ms) but its 2 ms
// stage issued at step 1 lands at 3 ms (4.5 ms). Stage 2 issues it at step 0 (4 ms). Pull limit 1 rules out the pull
// sweep; the proposal must still move the stage, and the real walk + pricer agree at both depths.
void test_deeper_depth_stage_only() {
  ResourceManifest z;
  const int zo = add_obj(z, "Z", 0, 2 * kMiB);
  add_step(z, "s0", 0, 0, {});
  add_step(z, "s1", 1, 0, {});
  add_step(z, "s2", 2, 0, {});
  add_step(z, "s3", 3, 0, {{zo, 0, 2 * kMiB, Access::read}});
  PrefillStepSpeeds sp = speeds({1.0, 1.0, 1.0, 1.0}, 4.0);
  sp.stage_bytes_per_ms = double(kMiB);
  const plan::WalkPlan z11 = masked_plan(z, 1, 1, 0, true);
  const plan::WalkResult z11w = walk_2mib(z, z11);
  const plan::WalkPlan z12 = masked_plan(z, 1, 2, 0, true);
  const plan::WalkResult z12w = walk_2mib(z, z12);
  const plan::PassTiming t11 = plan::price_walk_pass(z, z11, z11w, sp);
  const plan::PassTiming t12 = plan::price_walk_pass(z, z12, z12w, sp);
  check(z11w.valid && z12w.valid && t11.valid && t12.valid && near(t11.pass_ms, 4.5) && near(t12.pass_ms, 4.0),
        "stage only: the real walk + pricer give 4.5 ms at stage 1 and 4 ms at stage 2");
  const std::optional<plan::DeeperDepthProposal> p = plan::propose_deeper_prefill_depth(z, z11, z11w, sp, 1);
  check(p.has_value() && p->pull_ahead == 1 && p->stage_ahead == 2, "stage only: pull 1 kept, stage 2 proposed");
  if (p) {
    check(near(p->source_replay_ms, t11.pass_ms) && near(p->replay_ms, t12.pass_ms),
          "stage only: the replay matches price_walk_pass at both stage depths");
  }
}

// Step 0's publish map (residents + streaming arena) is not pass time: price_walk_pass subtracts it, and so does the
// replay.
// R (4 MiB, resident) costs 2 granules x 1 ms to publish, all of step 0's 2 ms VMM. With that model B's pull overlaps
// step 0 at depth 1 (3 ms) and moving it before the pass only exposes it (3.5 ms): nothing proposed. Without a VMM
// model the pricer keeps the 2 ms on step 0, which hides a startup pull: there depth 2 is a real gain (5 -> 4.5 ms).
void test_deeper_depth_publish_vmm() {
  const ResourceManifest m = synth_manifest(3, {4 * kMiB, 1 * kMiB});
  const std::vector<double> compute = {0.5, 1.0, 1.0};
  const std::vector<SynthPull> pulls = {{1, 1 * kMiB, 1}};
  plan::WalkResult w1 = synth_walk(3, 1, 0, pulls, {});
  plan::WalkResult w2 = synth_walk(3, 2, 0, pulls, {});
  for (plan::WalkResult* w : {&w1, &w2}) {
    w->resident_bytes = 4 * kMiB;
    w->steps[0].vmm_overhead_ms = 2.0;
  }
  PrefillStepSpeeds with_vmm = speeds(compute, 1.0);
  plan::VmmCostModel vm;
  vm.granule_bytes = 2 * kMiB;
  vm.map_ms_per_granule = vm.unmap_ms_per_granule = vm.access_ms_per_granule = 0.5;
  with_vmm.vmm = vm;
  const PrefillStepSpeeds no_vmm = speeds(compute, 1.0);
  const double v1 = synth_price(m, 1, 0, 1, false, w1, with_vmm);
  const double v2 = synth_price(m, 2, 0, 1, false, w2, with_vmm);
  const double r1 = synth_price(m, 1, 0, 1, false, w1, no_vmm);
  const double r2 = synth_price(m, 2, 0, 1, false, w2, no_vmm);
  check(near(v1, 3.0) && near(v2, 3.5) && near(r1, 5.0) && near(r2, 4.5),
        "publish fixture: the real pricer gives 3 / 3.5 ms with the publish subtracted, 5 / 4.5 ms without a model");
  const plan::WalkPlan wp = masked_plan(m, 1, 0, 1, false);
  check(!plan::propose_deeper_prefill_depth(m, wp, w1, with_vmm, 3),
        "publish fixture: with the publish out of step 0, nothing deeper is proposed");
  const std::optional<plan::DeeperDepthProposal> p = plan::propose_deeper_prefill_depth(m, wp, w1, no_vmm, 3);
  check(p.has_value() && p->pull_ahead == 2 && near(p->source_replay_ms, r1) && near(p->replay_ms, r2),
        "publish fixture: without a VMM model step 0's VMM stays and depth 2 is proposed at the real 5 -> 4.5 ms");
}

// The publish deduction rounds each resident object on its own (price_walk_pass), not the resident total once. Two
// 1 MiB residents under a 2 MiB granule publish as 2 granules (2 ms at 1 ms per granule), all of step 0's 2 ms VMM;
// rounding their 2 MiB total once would deduct only 1 ms and leave 1 ms on step 0 to hide the startup pull. With
// the per-object deduction B's pull overlaps step 0 at depth 1 (3 ms) and moving it before the pass exposes it
// (3.5 ms): nothing proposed. Without a VMM model the 2 ms stays on step 0 and depth 2 is a real gain (5 ->
// 4.5 ms), as above.
void test_deeper_depth_publish_vmm_per_object_rounding() {
  const ResourceManifest m = synth_manifest(3, {1 * kMiB, 1 * kMiB, 1 * kMiB});
  const std::vector<double> compute = {0.5, 1.0, 1.0};
  const std::vector<SynthPull> pulls = {{2, 1 * kMiB, 1}};
  plan::WalkResult w1 = synth_walk(3, 1, 0, pulls, {});
  plan::WalkResult w2 = synth_walk(3, 2, 0, pulls, {});
  for (plan::WalkResult* w : {&w1, &w2}) {
    w->resident_bytes = 2 * kMiB;
    w->steps[0].vmm_overhead_ms = 2.0;
  }
  PrefillStepSpeeds with_vmm = speeds(compute, 1.0);
  plan::VmmCostModel vm;
  vm.granule_bytes = 2 * kMiB;
  vm.map_ms_per_granule = vm.unmap_ms_per_granule = vm.access_ms_per_granule = 0.5;
  with_vmm.vmm = vm;
  const PrefillStepSpeeds no_vmm = speeds(compute, 1.0);
  const double v1 = synth_price(m, 1, 0, 3, false, w1, with_vmm);
  const double v2 = synth_price(m, 2, 0, 3, false, w2, with_vmm);
  const double r1 = synth_price(m, 1, 0, 3, false, w1, no_vmm);
  const double r2 = synth_price(m, 2, 0, 3, false, w2, no_vmm);
  check(near(v1, 3.0) && near(v2, 3.5) && near(r1, 5.0) && near(r2, 4.5),
        "per-object publish fixture: the real pricer gives 3 / 3.5 ms with each resident rounded alone, 5 / 4.5 ms "
        "without a model");
  const plan::WalkPlan wp = masked_plan(m, 1, 0, 3, false);
  check(!plan::propose_deeper_prefill_depth(m, wp, w1, with_vmm, 3),
        "per-object publish fixture: deducting both residents' granules leaves nothing deeper to propose (rounding "
        "the 2 MiB total once would propose pull 2)");
  const std::optional<plan::DeeperDepthProposal> p = plan::propose_deeper_prefill_depth(m, wp, w1, no_vmm, 3);
  check(p.has_value() && p->pull_ahead == 2 && near(p->source_replay_ms, r1) && near(p->replay_ms, r2),
        "per-object publish fixture: without a VMM model step 0's VMM stays and depth 2 is proposed at the real "
        "5 -> 4.5 ms");
}

// Bounds and cost. INT_MAX source depths (pull and stage, pageable) stay defined and propose nothing deeper; a pull
// limit of 0 or below means 1. A long walk (32768 steps, one 16384 ms pull read at the last step) needs exactly depth
// 16384 to hide it: the bound read off the walk is a candidate, so the smallest hiding depth is found, and the replay
// matches the real pricer there and one step shallower. The candidates are O(log n) (an exhaustive sweep replayed all
// 16383 deeper depths over 32768 steps).
void test_deeper_depth_bounds_and_long_walk() {
  {
    const ResourceManifest m = synth_manifest(3, {1 * kMiB});
    const int imax = std::numeric_limits<int>::max();
    const plan::WalkResult w = synth_walk(3, imax, imax, {{0, 1 * kMiB, 1}}, {}, {0});
    PrefillStepSpeeds sp = speeds({1.0, 1.0, 1.0}, 1.0);
    check(w.pull_before_first.size() == 1 && w.stage_before_first.size() == 1,
          "INT_MAX depths: the pull and its stage both land before the pass");
    check(!plan::propose_deeper_prefill_depth(m, masked_plan(m, imax, imax, 0, true), w, sp, imax),
          "INT_MAX pull and stage depths: nothing deeper, no overflow");
  }
  {
    const ResourceManifest c = make_c();
    const std::vector<double> c_compute = {1.5, 0.5, 1.0, 1.0};
    const plan::WalkPlan c1 = masked_plan(c, 1, 0, 1, false);
    const plan::WalkResult c1w = walk_2mib(c, c1);
    check(!plan::propose_deeper_prefill_depth(c, c1, c1w, speeds(c_compute, 1.0), 0) &&
              !plan::propose_deeper_prefill_depth(c, c1, c1w, speeds(c_compute, 1.0), -7),
          "pull limit 0 or negative: depth 1 is the limit, no proposal");
    const std::optional<plan::DeeperDepthProposal> big =
        plan::propose_deeper_prefill_depth(c, c1, c1w, speeds(c_compute, 1.0), std::numeric_limits<int>::max());
    check(big.has_value() && big->pull_ahead == 2 && near(big->replay_ms, 4.0),
          "pull limit INT_MAX clamps to the step count: C still proposes pull 2 at 4 ms");
  }
  {
    constexpr int n = 1 << 15;
    constexpr int half = n / 2;
    const ResourceManifest m = synth_manifest(n, {uint64_t(half) * kMiB});
    const PrefillStepSpeeds sp = speeds(std::vector<double>(size_t(n), 1.0), 1.0);
    const std::vector<SynthPull> pulls = {{0, uint64_t(half) * kMiB, n - 1}};
    const plan::WalkResult w1 = synth_walk(n, 1, 0, pulls, {});
    const double real1 = synth_price(m, 1, 0, 0, false, w1, sp);
    const double real_half = synth_price(m, half, 0, 0, false, synth_walk(n, half, 0, pulls, {}), sp);
    const double real_below = synth_price(m, half - 1, 0, 0, false, synth_walk(n, half - 1, 0, pulls, {}), sp);
    check(near(real1, double(half + n - 1)) && near(real_half, double(n)) && near(real_below, double(n + 1)),
          "long walk: the real pricer gives n + half - 1 at depth 1, n at depth half, n + 1 one shallower");
    const std::optional<plan::DeeperDepthProposal> p =
        plan::propose_deeper_prefill_depth(m, masked_plan(m, 1, 0, 0, false), w1, sp, n);
    check(p.has_value() && p->pull_ahead == half && near(p->replay_ms, real_half) &&
              near(p->source_replay_ms, real1),
          "long walk: the smallest hiding depth (half) is proposed, replayed at the real price");
  }
}

// An explicit stage depth of INT_MAX is legal (an explicit policy drops only negative depths): the real solver walks
// it and stages every pageable piece before the pass, exactly as stage 5 (a depth past every use of these 5 steps)
// does. Pull 2 with A pageable and read at step 0 put pull_step - stage at -2 - INT_MAX, which overflowed int. The 8
// MiB workspace at step 4 under the 8 MiB device budget prunes every resident, so A and B both stream. Without fixed
// tiers the 3 MiB all-pinned plan overflows the 2.5 MiB pinned budget and the solver splits tiers, reading its
// startup cutoff (pull + stage, which overflowed int too); staging everything before the pass keeps every pageable
// piece in the ring, so no split saves a pinned byte and stage INT_MAX refuses exactly as stage 5 does.
void test_int_max_stage_depth_in_the_solver() {
  ResourceManifest m;
  const int a = add_obj(m, "A", 0, 1 * kMiB);
  const int b = add_obj(m, "B", 3, 2 * kMiB);
  add_step(m, "s0", 0, 0, {{a, 0, 1 * kMiB, Access::read}});
  add_step(m, "s1", 1, 0, {});
  add_step(m, "s2", 2, 0, {});
  add_step(m, "s3", 3, 0, {{b, 0, 2 * kMiB, Access::read}});
  add_step(m, "s4", 4, 8 * kMiB, {});
  const std::vector<double> compute = {1.0, 1.0, 1.0, 1.0, 1.0};
  const int imax = std::numeric_limits<int>::max();
  auto solve_with = [&](int pull, int stage, bool fixed_tiers, uint64_t pinned_bytes) {
    test::OnePassPrompt in;
    in.manifest = &m;
    in.shape = {16, ManifestOrder::layer_by_layer, 16};
    in.budgets.device_bytes = 8 * kMiB;
    in.budgets.pinned_bytes = pinned_bytes;
    in.budgets.ram_bytes = 64 * kMiB;
    if (fixed_tiers) in.fixed_host_pageable = {1, 1};
    in.speeds = speeds(compute, 1.0);
    in.candidate_pull_ahead = {pull};
    in.candidate_stage_ahead = {stage};
    in.contract.held_granule_bytes = 2 * kMiB;
    return test::solve_one_pass(in);
  };
  const auto count_in = [](const std::vector<plan::Piece>& ps, int obj) {
    int k = 0;
    for (const auto& p : ps) k += p.object == obj;
    return k;
  };

  const plan::ResidencySolverResult deep = solve_with(2, imax, true, 64 * kMiB);
  const plan::ResidencySolverResult past = solve_with(2, 5, true, 64 * kMiB);
  check(deep.ok && past.ok, "stage INT_MAX and stage 5 both solve (" + deep.error + " / " + past.error + ")");
  if (deep.ok && past.ok) {
    const plan::WalkResult& w = deep.walk_result;
    bool staged_in_pass = false;
    for (const auto& s : w.steps) staged_in_pass = staged_in_pass || !s.stage.empty();
    check(deep.walk_plan.stage_ahead == imax && deep.walk_plan.pull_ahead == 2 &&
              deep.walk_plan.keep[size_t(a)] == Keep::streamed && deep.walk_plan.keep[size_t(b)] == Keep::streamed,
          "stage INT_MAX: the winner keeps the depth and streams both weights");
    check(count_in(w.stage_before_first, a) == 1 && count_in(w.stage_before_first, b) == 1 && !staged_in_pass &&
              count_in(w.pull_before_first, a) == 1 && w.steps.size() == 5 &&
              count_in(w.steps[1].pull_for_next, b) == 1,
          "stage INT_MAX: A (pulled before the pass) and B (pulled at step 1) both stage before the pass");
    check(near(deep.timing.pass_ms, past.timing.pass_ms) &&
              w.stage_ring_bytes == past.walk_result.stage_ring_bytes &&
              w.host_peak_bytes == past.walk_result.host_peak_bytes &&
              w.held_peak_bytes == past.walk_result.held_peak_bytes &&
              past.walk_result.stage_before_first.size() == w.stage_before_first.size(),
          "stage INT_MAX prices, stages and fits exactly as stage 5");
  }

  const plan::ResidencySolverResult deep_split = solve_with(1, imax, false, 5 * kMiB / 2);
  const plan::ResidencySolverResult past_split = solve_with(1, 5, false, 5 * kMiB / 2);
  check(!deep_split.ok && !past_split.ok && deep_split.fail_kind == past_split.fail_kind &&
            deep_split.walks_evaluated == past_split.walks_evaluated,
        "tier split at stage INT_MAX: refused exactly as at stage 5 (a ring holding every pageable piece saves no "
        "pinned byte)");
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
  test_deeper_depth_proposal();
  test_deeper_depth_empty_pull_behind_write_back();
  test_deeper_depth_merged_startup();
  test_deeper_depth_stage_only();
  test_deeper_depth_publish_vmm();
  test_deeper_depth_publish_vmm_per_object_rounding();
  test_deeper_depth_bounds_and_long_walk();
  test_int_max_stage_depth_in_the_solver();
  return test::finish("residency_depth_test");
}
