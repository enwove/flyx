// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt plan's stages (core/plan/prefill_layout.h), each asked its own question on a small synthetic model: where a
// pass on the decode layout keeps each weight and what it gives up, what an arena costs the decode pool, the shapes'
// order, the search's limits, and what is refused.  The whole solve's plans: unified_planner_test.  Pure CPU.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/manifest_objects.h"
#include "core/plan/prefill_layout.h"
#include "core/plan/request_walk.h"
#include "core/plan/unified_planner.h"
#include "tests/common/check.h"
#include "tests/core/plan/small_model.h"

using namespace flyx;
using interfaces::ManifestOrder;
using interfaces::ManifestRequest;
using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using plan::HandPlanShape;
using plan::Keep;
using test::check;
using test::kExperts;
using test::kLayers;
using test::kMiB;
using test::small_model;
using test::SmallModel;

namespace {

// A prompt after a solved decode layout, by default on a device that holds it all.
struct Prompt {
  const SmallModel x = small_model(1);  // the objects' ids, the same at every width
  plan::HardwareSpeeds speeds = plan::HardwareSpeeds::conservative_defaults();
  plan::PlanRequest req;
  plan::UnifiedPlanner planner;
  plan::UnifiedPlan home;
  std::optional<plan::MoveInSource> moves;
  plan::QuoteWorkers workers;
  std::optional<plan::PrefillPricer> pricer;
  std::optional<plan::PrefillTask> task;

  Prompt(int rows, uint64_t device_bytes, const std::function<void(Prompt&)>& set = {}) {
    req.speeds = &speeds;
    req.work.rows = rows;
    req.work.max_ctx = 65536;
    req.state.budgets.device_bytes = device_bytes;
    req.state.decode_streamed_weights = true;
    req.state.min_shape_rows = 512;
    req.build_manifest = [](const ManifestRequest& r) {
      return *small_model(r.phase == interfaces::ManifestPhase::prefill ? r.rows : 0).m;
    };
    if (set) set(*this);
    home = planner.solve_decode_layout(req, req.work.post_ctx());
    check(home.ok, "the decode layout has a plan: " + home.error);
    moves.emplace(req.state);
    pricer.emplace(req, rows, home, *moves, req.budget_for_shape, workers);
    const auto budgets = [this](const HandPlanShape& shape) {
      return req.budget_for_shape ? req.budget_for_shape(shape) : std::optional(req.state.budgets);
    };
    const auto manifest = [this](const ManifestRequest& r, size_t) {
      return std::make_shared<const ResourceManifest>(req.build_manifest(r));
    };
    task.emplace(plan::PrefillTask{req, rows, req.work.post_ctx(), home, std::nullopt, *moves, *pricer, budgets,
                                   req.budget_for_shape, manifest});
  }
  Prompt(const Prompt&) = delete;

  int resident(ObjectKind kind, const plan::UnifiedPlan& p) const {
    int n = 0;
    for (const ResourceObject& o : p.manifest->objects)
      n += o.kind == kind && p.walk_plan.keep[size_t(o.id)] == Keep::resident;
    return n;
  }
};

HandPlanShape pass_major(int rows, int pass) { return {rows, ManifestOrder::pass_by_pass, 0, pass}; }

void a_shape_has_three_widths() {
  const plan::ShapeWidths whole({4096, ManifestOrder::pass_by_pass, 0, 0}, 4096);
  check(whole.pass == 4096 && whole.sub == 0 && whole.kernel == 4096, "no pass rows: one pass");
  const plan::ShapeWidths cut({4096, ManifestOrder::layer_by_layer, 512, 2048}, 4096);
  check(cut.pass == 2048 && cut.sub == 512 && cut.kernel == 512 && cut.layer_major(),
        "layer-major: a sub-pass a kernel");
  const plan::ShapeWidths flat({4096, ManifestOrder::pass_by_pass, 512, 2048}, 4096);
  check(flat.kernel == 2048 && !flat.layer_major(), "pass-major passes have no sub-passes");
  const plan::ShapeWidths wide({4096, ManifestOrder::layer_by_layer, 4096, 8192}, 4096);
  check(wide.pass == 4096 && !wide.layer_major(), "no pass is wider than the work, no sub-pass as wide as its pass");
}

void a_pass_reads_weights_where_the_decode_does() {
  const int round = FLYX_MAX_ROWS, wide = FLYX_MAX_ROWS + 1;
  const auto keep = [](Keep home, ObjectKind kind, int rows, bool pageable = false, bool stream = false) {
    return plan::stay_home_weight_keep(home, kind, pageable, rows, stream);
  };
  check(keep(Keep::resident, ObjectKind::expert_group, wide, true, true) == Keep::resident, "a resident stays");
  check(keep(Keep::host_read, ObjectKind::dense_weights, round) == Keep::host_read, "a round's rows read in place");
  check(keep(Keep::host_read, ObjectKind::dense_weights, wide) == Keep::streamed, "a wide pass streams dense layers");
  check(keep(Keep::host_read, ObjectKind::expert_group, wide) == Keep::host_read, "but reads experts in place");
  check(keep(Keep::host_read, ObjectKind::expert_group, wide, false, true) == Keep::streamed, "unless asked not to");
  check(keep(Keep::host_read, ObjectKind::expert_group, round, true) == Keep::streamed, "never from pageable memory");
}

void staying_home_moves_nothing_where_it_fits() {
  Prompt p(256, 0);
  const plan::HomePool pool(*p.task);
  plan::StayHome stay(*p.task, pool);
  check(stay.try_width(256, false) && stay.ok(), "a device without a limit takes the pass as it is");
  check(stay.answer.quote.h2d_bytes == 256 * test::kRowBytes && stay.answer.quote.host_read_bytes == 0,
        "and copies nothing in but its rows' values");
  check(p.resident(ObjectKind::expert_group, stay.answer.plan) == kLayers * kExperts &&
            p.resident(ObjectKind::dense_weights, stay.answer.plan) == kLayers,
        "every weight is where the decode keeps it");
}

void staying_home_gives_up_the_coldest_experts() {
  // The decode layout fills the device; the pass's workspace needs some of it.
  const uint64_t device = 260 * kMiB;
  Prompt p(500, device);
  const plan::HomePool pool(*p.task);
  plan::StayHome stay(*p.task, pool);
  check(!stay.try_width(500, false) && !stay.ok(), "without giving up a weight the pass does not fit");
  check(stay.try_width(500, true), "it fits once it may");
  const plan::UnifiedPlan& a = stay.answer.plan;
  check(a.held_peak_bytes <= device && a.walk_result.held_peak_bytes <= device, "within the device");
  const int experts = p.resident(ObjectKind::expert_group, a);
  check(experts < p.resident(ObjectKind::expert_group, p.home), "it gave up experts");
  check(p.resident(ObjectKind::dense_weights, a) == p.resident(ObjectKind::dense_weights, p.home) || experts == 0,
        "and no dense layer before the last of them");
  for (int l = 0; l < kLayers; ++l)
    for (int e = 1; e < kExperts; ++e)
      check(a.walk_plan.keep[size_t(p.x.experts[l][e])] != Keep::resident ||
                a.walk_plan.keep[size_t(p.x.experts[l][e - 1])] == Keep::resident,
            "the hotter of two experts of a layer never leaves first");
}

void staying_home_compares_a_pinned_embedding_at_the_same_width() {
  constexpr int rows = FLYX_MAX_ROWS + 1;
  enum class Table { pinned, pageable, device_only, unknown, tied, expensive_return };
  const auto run = [](Table table) {
    // The small model's embedding, four dense layers and head. Streaming even one layer needs an arena.
    Prompt p(rows, 0, [=](Prompt& q) {
      q.req.build_manifest = [=](const ManifestRequest& r) {
        const auto model = small_model(r.phase == interfaces::ManifestPhase::prefill ? r.rows : 0);
        ResourceManifest m;
        m.steps = model.m->steps;
        for (auto& step : m.steps) {
          step.uses.resize(1);
          auto& use = step.uses.front();
          ResourceObject o = model.m->objects[size_t(use.object)];
          if (o.kind == ObjectKind::embed_weights && table == Table::expensive_return) o.bytes = 256 * kMiB;
          use.object = m.add_object(o);
          use.bytes = o.bytes;
        }
        if (table == Table::tied) {
          auto read = m.steps.front().uses.front();
          read.read_in_place_bytes = read.bytes;
          m.steps.back().uses.push_back(read);
        }
        return m;
      };
      auto live = std::make_shared<plan::ActiveWeightLayout>();
      live->known_classes_mask = q.req.state.active_classes_mask;
      q.req.state.host_tiers_fixed = true;
      for (const ResourceObject& o : q.req.build_manifest({}).objects) {
        const bool embed = o.kind == ObjectKind::embed_weights;
        live->resident[o.key] = {o.bytes, embed && table == Table::device_only};
        if (embed && table == Table::pageable) q.req.state.fixed_host_pageable_keys.insert(o.key);
        if (embed && table == Table::unknown) live->known_classes_mask &= ~(1u << uint32_t(o.kind));
      }
      q.req.state.active_weights = live;
      // Even a whole-table read could beat a pull at this rate. The tied head must still stay.
      q.speeds.host_read_bytes_per_ms = 2 * q.speeds.pcie_h2d_bytes_per_ms;
    });
    const plan::HomePool pool(*p.task);
    plan::StayHome stay(*p.task, pool);
    check(stay.try_width(rows, true) && stay.answer.plan.walk_plan.keep.front() == Keep::resident,
          "no reason to give up the table while the pass fits");
    p.req.state.budgets.device_bytes = stay.answer.plan.walk_result.held_peak_bytes - 2 * kMiB;
    check(!stay.try_width(rows, false), "a short pass still cannot trim when the caller forbids it");
    check(stay.try_width(rows, true), "the original width fits after trimming");
    const auto& a = stay.answer;
    check(a.plan.shape.pass_rows == rows && a.quote.feasible, "the quoted pass keeps its width");
    check(a.plan.exposed_transfer_ms == a.quote.exposed_transfer_ms,
          "the published plan carries the pass's exposed copies separately from the return");
    if (table == Table::pinned) {
      check(a.plan.walk_plan.keep.front() == Keep::host_read && a.quote.host_read_bytes == 4096 &&
                p.resident(ObjectKind::dense_weights, a.plan) == kLayers,
            "read just the looked-up rows of the pinned mirror and keep every layer");
    } else {
      check(a.plan.walk_plan.keep.front() == Keep::resident && p.resident(ObjectKind::dense_weights, a.plan) < kLayers,
            "keep a table without a known pinned mirror, read by the head, or too expensive to restore");
    }
  };
  for (Table table : {Table::pinned, Table::pageable, Table::device_only, Table::unknown, Table::tied,
                      Table::expensive_return})
    run(table);
}

void a_width_needs_a_budget() {
  Prompt p(1024, 0, [](Prompt& q) {
    q.req.budget_for_shape = [](const HandPlanShape& s) -> std::optional<plan::PrefillBudgets> {
      if (s.pass_rows == 512) return std::nullopt;
      return plan::PrefillBudgets{};
    };
  });
  const plan::HomePool pool(*p.task);
  plan::StayHome stay(*p.task, pool);
  check(!stay.try_width(512, true) && stay.try_width(1024, true), "a width without a budget is no candidate");

  plan::PrefillSearch search(*p.task);
  const auto one = search.inputs(pass_major(1, 1)).manifest, wide = search.inputs(pass_major(1024, 1024)).manifest;
  const plan::ShapeGeometry g = plan::read_shape_geometry(*p.task, *one, *wide, 1024);
  const std::vector<HandPlanShape> order =
      plan::rank_prefill_shapes(*p.task, g, {pass_major(1024, 512), pass_major(1024, 256), pass_major(1024, 1024)});
  check(order.size() == 2 && order[0].pass_rows == 1024 && order[1].pass_rows == 256,
        "nor is a shape; and where all of it fits, the widest pass comes first");
}

void two_manifests_give_every_width() {
  Prompt p(4096, 0);
  plan::PrefillSearch search(*p.task);
  const auto one = search.inputs(pass_major(1, 1)).manifest, wide = search.inputs(pass_major(4096, 4096)).manifest;
  check(search.inputs(pass_major(1, 1)).manifest == one, "a shape's manifest is built once");
  const plan::ShapeGeometry g = plan::read_shape_geometry(*p.task, *one, *wide, 4096);
  check(g.workspace_base == double(test::kWorkspaceBytes) && g.workspace_per_row == double(test::kWorkspaceRowBytes),
        "the workspace is a line over the rows");
  check(g.rows_base == 0.0 && g.rows_per_row == double(test::kRowBytes), "and so are the rows' values");
  check(g.weight_bytes == (8 + kLayers * (32 + kExperts * 4) + 16) * kMiB, "every weight counts once");
  check(g.step_pair_bytes == 2 * (32 + kExperts * 4) * kMiB, "two layers are the heaviest pair of steps");
  check(g.step_kv_bytes == 16 * kMiB && g.kv_bytes == kLayers * 16 * kMiB && g.kv_off_device_bytes == 0,
        "the K/V, a step's and all of it");
  check(g.visits == 1.0, "each weight is read once a pass");
}

void a_shape_that_cannot_fit_comes_last() {
  Prompt p(8192, 240 * kMiB);
  plan::PrefillSearch search(*p.task);
  const auto one = search.inputs(pass_major(1, 1)).manifest, wide = search.inputs(pass_major(4096, 4096)).manifest;
  const plan::ShapeGeometry g = plan::read_shape_geometry(*p.task, *one, *wide, 4096);
  // Two layers' weights and the K/V take 192 of the 240 MiB; 8192 rows need 67 more, 1024 rows 11.
  const std::vector<HandPlanShape> order =
      plan::rank_prefill_shapes(*p.task, g, {pass_major(8192, 8192), pass_major(8192, 1024)});
  check(order.size() == 2 && order[0].pass_rows == 1024 && order[1].pass_rows == 8192,
        "the shape whose arena is larger than the device is tried last");
}

void an_arena_costs_the_pool_what_it_moves() {
  Prompt p(500, 0);
  plan::HomePool pool(*p.task);
  check(pool.holds_any() && pool.end_bytes() >= pool.slots().end_bytes, "the decode layout's weights have slots");
  check(pool.source_of(-1) == plan::kMoveInUnknown && pool.source_of(1 << 20) == plan::kMoveInUnknown,
        "an object it does not know comes from nowhere known");
  plan::StayHome stay(*p.task, pool);
  check(stay.try_width(500, false), "the pass fits");
  const plan::UnifiedPlan& a = stay.answer.plan;
  check(pool.repack_ms(*a.manifest, a.walk_plan, a.walk_result, {}) == 0.0, "without a limit the arena lies past them");
  plan::WalkResult none = a.walk_result;
  none.stream_arena_bytes = 0;
  // A device as large as the decode layout with this pass's arena.
  plan::PrefillBudgets tight;
  tight.device_bytes = a.walk_result.held_peak_bytes;
  check(pool.repack_ms(*a.manifest, a.walk_plan, none, tight) == 0.0, "no arena moves nothing");
  check(pool.repack_ms(*a.manifest, a.walk_plan, a.walk_result, tight) == 0.0, "this one still lies past them");
  // Half the experts streamed, every other one: the arena grows by them, and no hole they leave is as large.
  plan::WalkPlan holes = a.walk_plan;
  for (int l = 0; l < kLayers; ++l)
    for (int e = 1; e < kExperts; e += 2) {
      holes.keep[size_t(p.x.experts[l][e])] = Keep::streamed;
      holes.ownership[size_t(p.x.experts[l][e])] = plan::OwnershipPolicy::keep_host_for_streaming;
    }
  const plan::WalkResult walked = walk(*a.manifest, holes, plan::state_walk_options(p.req.state, 0));
  check(walked.valid && walked.stream_arena_bytes > a.walk_result.stream_arena_bytes, "streamed experts need arena");
  check(pool.repack_ms(*a.manifest, holes, walked, tight) > 0.0, "an arena no hole takes moves the slots in its way");
  p.req.state.weights_on_disk = true;
  check(pool.repack_ms(*a.manifest, holes, walked, tight) == 0.0, "before the weights are loaded there are none");
}

void the_search_keeps_to_its_walks() {
  Prompt p(1024, 200 * kMiB, [](Prompt& q) { q.req.prefill_policy.max_walks = 1; });
  plan::PrefillSearch none(*p.task);
  const plan::ResidencySolverResult r = none.solve({}, 512, 16384);
  check(!r.ok && r.error == "UnifiedPlanner::plan: no candidate shape has a budget", "no shape, no plan");
  plan::PrefillSearch search(*p.task);
  search.solve({pass_major(1024, 1024), pass_major(1024, 512), pass_major(1024, 256)}, 256, 16384);
  plan::UnifiedPlan stats;
  search.stamp_stats(&stats, false);
  check(stats.prefill_solver_walks_evaluated <= 1, "a walk budget of one is one walk, whatever the shapes");
}

void what_is_refused() {
  Prompt unknown(1024, 0);
  unknown.speeds.pcie_h2d_bytes_per_ms = 0.0;
  const plan::PrefillAnswer a = plan::solve_prefill(*unknown.task);
  check(!a.plan.ok && a.plan.error.find("HardwareSpeeds not initialized") != std::string::npos,
        "no price without the hardware's speeds");

  Prompt wide(4096, 0);
  wide.task->borrowed_from = 0;
  const plan::PrefillAnswer b = plan::solve_prefill(*wide.task);
  check(!b.plan.ok && b.plan.error.empty(), "a wide prompt on a borrowed layout is left to a solve of its own");
  wide.task->borrowed_from.reset();
  check(plan::solve_prefill(*wide.task).plan.ok, "which has a plan");

  plan::HandPlan hand;
  hand.shape = {1024, ManifestOrder::layer_by_layer, 256, 512};
  for (const ObjectKind kind : {ObjectKind::graph, ObjectKind::kv_exact}) {
    plan::HandPlanRule rule;
    rule.kind = kind;
    rule.keep = Keep::resident;
    hand.rules.push_back(rule);
  }
  Prompt by_hand(1024, 0, [&](Prompt& q) {
    q.req.hand_plan_override = &hand;
    q.req.budget_for_shape = [](const HandPlanShape& s) -> std::optional<plan::PrefillBudgets> {
      if (s.sub_rows == 256) return std::nullopt;
      return plan::PrefillBudgets{};
    };
  });
  check(plan::plan_by_hand(*by_hand.task).error ==
            "UnifiedPlanner::plan: the hand plan's shape (rows=1024 pass_rows=512 sub_rows=256 layer_by_layer) has no "
            "budget",
        "a plan file's shape without a budget is refused by name");
}

}  // namespace

int main() {
  a_shape_has_three_widths();
  a_pass_reads_weights_where_the_decode_does();
  staying_home_moves_nothing_where_it_fits();
  staying_home_gives_up_the_coldest_experts();
  staying_home_compares_a_pinned_embedding_at_the_same_width();
  a_width_needs_a_budget();
  two_manifests_give_every_width();
  a_shape_that_cannot_fit_comes_last();
  an_arena_costs_the_pool_what_it_moves();
  the_search_keeps_to_its_walks();
  what_is_refused();
  return test::finish("prefill_layout_test");
}
