// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// residency_solver with a prefill pricing (ResidencySolverInput::build_prefill_pricing, OFFLOAD_REFACTOR R5): every
// candidate is quoted over the passes its work runs before anything compares it.  Pure CPU, synthetic manifests, hand
// references.  A 100 MiB weight X at 10 MiB/ms takes 10 ms to pull and 10 ms to move in; it is read by the layer step
// behind an embed step of `embed_ms`, so a streamed X hides embed_ms of its pull in every pass:
//   * the fence flips the winner: on one 2048-row pass streaming X wins (12.148 vs 16.148 ms with the move-in), over
//     the work's two passes keeping it resident wins (22.296 vs 24.296 ms), with the move-in in the total once; the
//     same flip decides between shapes, and the allocation finds it too;
//   * a 904-row tail under a tight pinned budget refuses streaming where streaming is faster; a narrow first pass is
//     solved against each pass's own budget, never pruned on the planned shape's tighter one; when no pass layout fits,
//     the refusal is exact and names the pass;
//   * one pass is the one-walk solve to the bit (decisions, all five keys, walks: the candidate's walk is reused), for
//     subset certification and analytical placement;
//   * a pricing callback answering nothing, throwing or not ok refuses the shape, never falls back; a joint search
//     with a shape unbudgeted or unpriced claims no proof, one whose every shape was searched exactly does;
//   * the ring-depth search is bounded by U = the minimum over the source and every actual pass of
//     max(1, steps): at-bound depths search, mixed lists keep only legal depths, all-illegal explicit lists
//     refuse (never substituted by depth 1), and the {1, 2} defaults filter by the same bound;
//   * a quote refused for every candidate (its pass manifest cannot be projected onto) leaves its leaves
//     unquoted: the failure is no exact proof that none fits;
//   * max_walks (default unlimited) charges every real walk once across shapes, depths, placements and
//     repairs: a reused one-pass walk is not charged again, a mid-quote refusal counts only the walks made, a
//     partial quote is never feasible, a complete winner survives truncation, and exactly-enough stays exact;
//   * a refused manifest (carrying data or only its refusal) is refused at the single and joint entries before
//     speeds, pricing or any walk, keeping its reason and shape/pass, never a proof that none fits and never a
//     published plan; other shapes still solve, and a pricing refused over a narrow tail walks nothing.
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/prefill_equations.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_projection.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::plan;
using flyx::test::check;
using interfaces::Access;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;
using interfaces::StepUse;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr double kH2d = double(10 * kMiB);  // B/ms
constexpr double kFlopsPerMs = 1e6;
constexpr uint64_t kWsPerRow = 1024;  // a layer step's workspace per row
constexpr uint64_t kRowBytes = 256;   // the rows' bytes per row

bool near(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(1.0, std::abs(b)); }

void test_prefill_equations() {
  const auto c = prefill::compute_ms(24, 8, 6, 6, 12, 4, 1);
  check(near(c, 5) && near(prefill::compute_ms(24, 8, 6, 6, 24, 4, 1), 7), "compute and HBM limits");
  const auto io = prefill::transfer_ms(24, 12, 12, 4);
  check(near(io, 3) && near(prefill::transfer_ms(24, 12, 0, 0), 2), "stage and link limits");
  check(near(prefill::execution_ms(c, io, 0.8), 5), "compute hides the transfer");
  check(near(prefill::execution_ms(c, io, 0.6), 5), "the curves meet");
  check(near(prefill::execution_ms(c, io, 0.4), 6), "only the uncovered millisecond delays the pass");
  check(prefill::displaced_bytes(10, 8, 16) == 2 && prefill::displaced_bytes(10, 20, 16) == 10 &&
            prefill::displaced_bytes(10, 8, 0) == 0, "migration is capped by the source layout");
  const double wait[] = {2, 0, 0, 1};
  const int pulls[] = {0, 2, 3};
  check(near(prefill::gain_ms(pulls, 3, wait, 2, 2, 4), 2), "merged startup charged once, migration paid once");
  const double prefix[] = {0, 1, 1, 4};
  check(prefill::cover(prefix, 3, 3) == 1 && prefill::cover(prefix, 3, 4) == 3 &&
            prefill::cover(prefix, 3, 6) == 3, "inverse curve skips plateaus and clips at startup");
}

struct Fixture {
  double embed_ms = 4.0;          // the embed step's compute, which X's pull hides behind
  uint64_t x_bytes = 100 * kMiB;  // X, read by the first layer step
  int extra_weights = 0;          // more weights, one layer step each, sizes 8, 9, ... MiB
};

// embed (writes the rows), a layer reading X, one layer per extra weight, the head; every step at the pass's position.
// keep_steps >= 0 keeps only that many leading steps (a fixture pass with fewer steps, e.g. a short tail).
ResourceManifest pass_manifest(const Fixture& f, int64_t pos, int rows, int keep_steps = -1) {
  ResourceManifest m;
  m.visits = 1 + f.extra_weights;
  auto add = [&](const std::string& name, ObjectKind kind, interfaces::ObjectOwner owner, uint64_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.bytes = bytes;
    return m.add_object(std::move(o));
  };
  const uint64_t rb = uint64_t(rows) * kRowBytes;
  const int rows_id = add("rows", ObjectKind::row_result, {OwnerKind::region, 0}, rb);
  const int x = add("x", ObjectKind::dense_weights, {OwnerKind::layer, 0}, f.x_bytes);
  std::vector<int> extra;
  for (int i = 0; i < f.extra_weights; ++i) {
    extra.push_back(add("extra" + std::to_string(i), ObjectKind::dense_weights, {OwnerKind::layer, 1 + i},
                        uint64_t(8 + i) * kMiB));
  }
  auto step = [&](StepKind kind, int visit) {
    ResourceStep s;
    s.kind = kind;
    s.name = "step";
    s.visit = visit;
    s.physical_layer = visit;
    s.rows = rows;
    s.pos_begin = pos;
    s.phase = ManifestPhase::prefill;
    return s;
  };
  ResourceStep e = step(StepKind::embed, -1);
  e.uses.push_back(StepUse{rows_id, 0, rb, Access::write, rb});
  m.steps.push_back(std::move(e));
  for (int v = 0; v <= f.extra_weights; ++v) {
    ResourceStep s = step(StepKind::layer, v);
    s.uses.push_back(StepUse{rows_id, 0, rb, Access::read_write, rb});
    const int w = v == 0 ? x : extra[size_t(v - 1)];
    s.uses.push_back(StepUse{w, 0, m.objects[size_t(w)].bytes, Access::read});
    s.workspace_carry_bytes = uint64_t(rows) * kWsPerRow;
    m.steps.push_back(std::move(s));
  }
  ResourceStep h = step(StepKind::head, -1);
  h.uses.push_back(StepUse{rows_id, 0, rb, Access::read});
  m.steps.push_back(std::move(h));
  if (keep_steps >= 0 && keep_steps < int(m.steps.size())) m.steps.resize(size_t(keep_steps));
  return m;
}

int id_of(const ResourceManifest& m, const std::string& name) {
  for (const ResourceObject& o : m.objects) {
    if (o.name == name) return o.id;
  }
  return -1;
}

HardwareSpeeds speeds() {
  HardwareSpeeds s;
  s.pcie_h2d_bytes_per_ms = kH2d;
  s.pcie_d2h_bytes_per_ms = kH2d;
  s.stage_bytes_per_ms = double(5 * kMiB);
  s.decode_copy_bytes_per_ms = double(5 * kMiB);
  s.gpu_hbm_bytes_per_ms = 1e15;
  s.gpu_compute_flops_per_ms = kFlopsPerMs;
  s.gemm_anchors = {ComputeAnchor{1, kFlopsPerMs}};
  s.gpu_launch_overhead_ms = 0.0;
  return s;
}

// Embed: embed_ms; a layer: rows x 1000 FLOPs (1 ms per 1000 rows); the head: 0.1 ms.
StepWorkEstimate work_of(const Fixture& f, const ResourceManifest& m, int s, int rows) {
  StepWorkEstimate w;
  w.launch_count = 1;
  switch (m.steps[size_t(s)].kind) {
    case StepKind::embed: w.compute_flops = f.embed_ms * kFlopsPerMs; break;
    case StepKind::layer: w.compute_flops = double(rows) * 1000.0; break;
    default: w.compute_flops = 1e5; break;
  }
  return w;
}

bool step_speeds(const Fixture& f, const HardwareSpeeds& hw, const ResourceManifest& m, PrefillStepSpeeds* out) {
  return build_step_speeds_from_hardware(
      m, hw, [&](int s, int rows, int64_t) { return work_of(f, m, s, rows); }, out, nullptr);
}

std::vector<uint8_t> from_nothing(const ResourceManifest& m) {
  return std::vector<uint8_t>(m.objects.size(), kMoveInNoDeviceCopy);
}

std::vector<uint8_t> all_pinned(const ResourceManifest& m) { return std::vector<uint8_t>(m.objects.size(), 0); }

PrefillBudgets generous() { return PrefillBudgets{4 * kGiB, 4 * kGiB, 8 * kGiB}; }

// A solve over m: one ring depth, the bind's arena packing, every host copy pinned and every weight moving in from
// nothing.
ResidencySolverInput solver_input(const Fixture& f, const HardwareSpeeds& hw, const ResourceManifest& m,
                                  const HandPlanShape& shape, const PrefillBudgets& budgets) {
  ResidencySolverInput in;
  in.manifest = &m;
  in.shape = shape;
  in.budgets = budgets;
  check(step_speeds(f, hw, m, &in.speeds), "the solve's step speeds");
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.include_lent_in_arena = true;
  in.pack_resident_weights_in_pool = true;
  in.price_move_in = true;
  in.move_in_source = from_nothing(m);
  in.fixed_host_pageable = all_pinned(m);
  in.emit_hand_plan_json = false;
  return in;
}

// What a solve asks for one shape: the work's split under that shape, each pass's manifest built at its position (the
// solved manifest itself where a pass is exactly it), budgets by pass shape, every weight moving in from nothing.
struct PricingFactory {
  PricingFactory(const Fixture& fx, const HardwareSpeeds* speeds_, int64_t begin_, int64_t end_,
                 std::vector<int64_t> cuts_ = {})
      : f(fx), hw(speeds_), begin(begin_), end(end_), cuts(std::move(cuts_)) {}

  Fixture f;
  const HardwareSpeeds* hw = nullptr;
  int64_t begin = 0;
  int64_t end = 0;
  std::vector<int64_t> cuts;
  BudgetForShapeFn budget_for_shape;  // unset: `budgets`
  PrefillBudgets budgets = generous();
  bool alias = true;
  // Faults: answer nothing, throw, or build a pricing that is not ok (a pass without a manifest).
  enum class Fault { none, null, thrown, not_ok } fault = Fault::none;
  std::function<bool(const HandPlanShape&)> faulty = [](const HandPlanShape&) { return true; };
  int calls = 0;
  // Unset: pass_manifest(f, p.pos, p.rows). Set: a pass's own manifest (nullopt: the default above).
  std::function<std::optional<ResourceManifest>(const PrefillPass&)> pass_override;

  std::shared_ptr<const PrefillPricing> make(const HandPlanShape& shape, const ResourceManifest& m) {
    ++calls;
    const bool fail = fault != Fault::none && faulty(shape);
    if (fail && fault == Fault::null) return nullptr;
    if (fail && fault == Fault::thrown) throw std::runtime_error("no pricing today");
    PrefillPassInputs in;
    in.begin = begin;
    in.end = end;
    for (int64_t c : cuts) check(in.add_cut(c), "the cut is accepted");
    PrefillPassSplit split;
    std::string err;
    check(PrefillPassSplit::make(in, shape, PrefillPassLimitsReader{}, &split, &err) == PrefillSplitStatus::ok,
          "the work splits under the shape");
    PrefillPricingInputs pi;
    pi.split = &split;
    const Fixture fx = f;
    const bool may_alias = alias;
    const auto override_manifest = pass_override;
    pi.pass_manifest = [fx, may_alias, fail, &m, override_manifest](const PrefillPass& p)
        -> std::shared_ptr<const ResourceManifest> {
      if (fail) return nullptr;
      if (override_manifest) {
        if (std::optional<ResourceManifest> om = override_manifest(p)) {
          return std::make_shared<const ResourceManifest>(std::move(*om));
        }
      }
      if (may_alias && p.pos == m.steps.front().pos_begin && p.rows == m.steps.front().rows) {
        return std::shared_ptr<const ResourceManifest>(&m, [](const ResourceManifest*) {});  // lent for this shape
      }
      return std::make_shared<const ResourceManifest>(pass_manifest(fx, p.pos, p.rows));
    };
    pi.speeds = hw;
    pi.estimate_step_work = [fx](const ResourceManifest& pm, int s, int rows, int64_t) {
      return work_of(fx, pm, s, rows);
    };
    pi.contract.phase = 0;  // every class, no VMM, 2 MiB granule, lent rows in the arena: the solve's options
    pi.budget_for_shape = budget_for_shape;
    pi.budgets = budgets;
    pi.move_in_source = [](const ResourceManifest& pm) { return from_nothing(pm); };
    return std::make_shared<const PrefillPricing>(pi);
  }
  std::function<std::shared_ptr<const PrefillPricing>(const HandPlanShape&, const ResourceManifest&)> callback() {
    return [this](const HandPlanShape& s, const ResourceManifest& m) { return make(s, m); };
  }
};

PrefillQuote quote_of(PricingFactory& fac, const HandPlanShape& shape, const ResourceManifest& m, const WalkPlan& wp) {
  const std::shared_ptr<const PrefillPricing> pricing = fac.make(shape, m);
  WalkSource src;
  src.phase = 0;
  src.walk_plan = &wp;
  src.manifest = &m;
  src.shape = shape;
  return pricing->quote(src);
}

WalkPlan with_x(const ResourceManifest& m, const WalkPlan& base, Keep keep) {
  WalkPlan wp = base;
  const int x = id_of(m, "x");
  wp.keep[size_t(x)] = keep;
  wp.ownership[size_t(x)] =
      keep == Keep::resident ? OwnershipPolicy::single_copy : OwnershipPolicy::keep_host_for_streaming;
  return wp;
}

bool same_keys(const PrefillQuoteKeys& a, const PrefillQuoteKeys& b) {
  return a.total_ms == b.total_ms && a.traffic_bytes == b.traffic_bytes && a.private_ram_bytes == b.private_ram_bytes &&
         a.held_vram_bytes == b.held_vram_bytes && a.pinned_peak_bytes == b.pinned_peak_bytes;
}

bool contains(const std::string& s, const std::string& what) { return s.find(what) != std::string::npos; }

// A joint search over `candidates` (one ring depth, moving in from nothing); `refused_speed_calls`, when given,
// counts build_speeds calls for the 2048-row shape (a refused shape must never reach speeds).
ResidencySolverInput joint_input(const Fixture& f, const HardwareSpeeds& hw, ManifestBuilderFn build_manifest,
                                 const HandPlanShape& shape, const std::vector<HandPlanShape>& candidates,
                                 int* refused_speed_calls = nullptr) {
  ResidencySolverInput in;
  in.shape = shape;
  in.budgets = generous();
  in.candidate_shapes = candidates;
  in.build_manifest = std::move(build_manifest);
  in.build_speeds = [f, &hw, refused_speed_calls](const ResourceManifest& m, const HandPlanShape& s,
                                                  PrefillStepSpeeds* sp, std::string*) {
    if (refused_speed_calls && s.pass_rows == 2048) ++*refused_speed_calls;
    return step_speeds(f, hw, m, sp);
  };
  in.build_move_in_source_mask = [](const ResourceManifest& m) { return from_nothing(m); };
  in.build_fixed_host_pageable_mask = all_pinned;
  in.price_move_in = true;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.include_lent_in_arena = true;
  in.pack_resident_weights_in_pool = true;
  in.emit_hand_plan_json = false;
  return in;
}

// Each use can save at most the uncovered part of a 10 ms copy. Compare both sides
// of the two-pass crossover (5 ms overlap) and the exact tie against every subset.
void test_analytical_crossover() {
  for (double overlap : {1.0, 4.99, 5.0, 5.01, 10.0, 12.0}) {
    Fixture f;
    f.embed_ms = overlap;
    const HardwareSpeeds hw = speeds();
    const HandPlanShape shape{4096, ManifestOrder::pass_by_pass, 0, 2048};
    const ResourceManifest m = pass_manifest(f, 0, 2048);
    ResidencySolverInput in = solver_input(f, hw, m, shape, generous());
    PricingFactory fac{f, &hw, 0, 4096};
    in.build_prefill_pricing = fac.callback();
    const auto oracle = solve_prefill_residency(in);
    in.certify_small_domain = false;
    const auto direct = solve_prefill_residency(in);
    check(oracle.ok && oracle.exact && direct.ok && !direct.exact, "independent reference and direct placement");
    if (!direct.ok || !oracle.ok) continue;
    check(same_walk_plan(oracle.walk_plan, direct.walk_plan) && near(oracle.timing.total_ms, direct.timing.total_ms),
          "analytical crossover matches the subset certificate");
    check(direct.walks_evaluated == (overlap <= 5 ? 6 : 3), "no alternative mask once migration costs more");
  }
}

// One 2048-row pass: streaming X wins; the work's two fenced passes: resident X wins, the move-in counted once.
void test_fence_flips_winner_and_move_in_once() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{4096, ManifestOrder::pass_by_pass, 0, 2048};
  const ResourceManifest m = pass_manifest(f, 0, 2048);
  const int x = id_of(m, "x");
  ResidencySolverInput in = solver_input(f, hw, m, plan, generous());

  PricingFactory first_pass{f, &hw, 0, 2048};
  in.shape.rows = 2048;
  in.build_prefill_pricing = first_pass.callback();
  const ResidencySolverResult one = solve_prefill_residency(in);
  check(one.ok && one.walk_plan.keep[size_t(x)] == Keep::streamed, "one pass: X streamed");
  check(near(one.timing.total_ms, 12.148) && one.timing.move_in.ms == 0.0,
        "one pass: X's pull hides 4 of 10 ms: 10 + 2.048 + 0.1, nothing moves in");

  PricingFactory fac{f, &hw, 0, 4096};
  in.shape = plan;
  in.build_prefill_pricing = fac.callback();
  const ResidencySolverResult two = solve_prefill_residency(in);
  check(two.ok && two.walk_plan.keep[size_t(x)] == Keep::resident, "two fenced passes: X resident");
  check(fac.calls == 1, "the pricing is asked once for the solved shape");
  check(two.search_method == "exact_subsets" && two.exact, "the subset certificate stays exact");
  const PrefillQuote* q = two.prefill_quote.get();
  check(q && q->feasible && q->passes.size() == 2, "the winner's quote covers both passes");
  if (!q || q->passes.size() != 2) return;
  check(!q->first.manifest && q->first.walk.steps.empty() && !q->first.reused_walk,
        "the kept quote holds no manifest, projection or walk");
  const double per_pass = 4.0 + 2.048 + 0.1;
  check(near(q->passes[0].pass_ms, per_pass) && near(q->passes[1].pass_ms, per_pass), "each pass is its compute");
  check(near(two.timing.pass_ms, 2 * per_pass), "the passes add up");
  check(near(two.timing.move_in.ms, 10.0) && two.timing.move_in.entered_objects == 1 &&
            two.timing.move_in.h2d_pinned_bytes == f.x_bytes,
        "X moves in once: 100 MiB, 10 ms");
  check(near(two.timing.total_ms, 22.296) && two.timing.total_ms == q->keys.total_ms,
        "total = both passes + one move-in, the quote's own");
  check(near(two.timing.ttft_ms, 2 * per_pass) && two.timing.decode_copy_back_ms == 0.0, "no return home here");
  check(two.held_vram_bytes == q->held_vram_bytes && two.pinned_peak_bytes == q->pinned_peak_bytes &&
            two.private_host_ram_bytes == q->private_ram_bytes,
        "the result's peaks are the quote's");
  check(two.walk_result.valid && two.walk_result.steps.size() == m.steps.size(),
        "the walk kept for the allocator is the candidate's own over the solved manifest");
  check(two.walks_evaluated == 6, "two candidates, each its own walk and two pass walks");

  // Independent quotes of both decisions over the same passes: resident 22.296, streamed 24.296 ms.
  const WalkPlan base = two.walk_plan;
  const PrefillQuote qr = quote_of(fac, plan, m, with_x(m, base, Keep::resident));
  const PrefillQuote qs = quote_of(fac, plan, m, with_x(m, base, Keep::streamed));
  check(qr.feasible && same_keys(qr.keys, q->keys), "the kept quote is the decisions' own quote");
  check(qs.feasible && near(qs.keys.total_ms, 24.296) && better_keys(qr.keys, qs.keys),
        "streaming pays the 6 ms stall in each pass: 24.296 ms, the loser");
}

// A 904-row tail whose shape has a 50 MiB pinned budget: streaming is faster but cannot keep X's host copy there.
void test_tail_budget_refuses_streaming() {
  Fixture f;
  f.embed_ms = 8.0;  // streaming hides 8 of 10 ms a pass: 25.2 ms against resident 31.2 ms
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{5000, ManifestOrder::pass_by_pass, 0, 4096};
  const ResourceManifest m = pass_manifest(f, 0, 4096);
  const int x = id_of(m, "x");
  ResidencySolverInput in = solver_input(f, hw, m, plan, generous());
  PricingFactory first_pass{f, &hw, 0, 4096};
  in.shape.rows = 4096;
  in.build_prefill_pricing = first_pass.callback();
  const ResidencySolverResult one = solve_prefill_residency(in);
  check(one.ok && one.walk_plan.keep[size_t(x)] == Keep::streamed, "the first pass alone: X streamed");
  in.shape = plan;

  PrefillBudgets tail = generous();
  tail.pinned_bytes = 50 * kMiB;
  PricingFactory fac{f, &hw, 0, 5000};
  fac.budget_for_shape = [tail](const HandPlanShape& s) -> std::optional<PrefillBudgets> {
    return s.rows < 4096 ? tail : generous();
  };
  in.build_prefill_pricing = fac.callback();
  const ResidencySolverResult two = solve_prefill_residency(in);
  check(two.ok && two.walk_plan.keep[size_t(x)] == Keep::resident, "the tail's pinned budget: X resident");
  const PrefillQuote* q = two.prefill_quote.get();
  check(q && q->passes.size() == 2 && q->passes[1].pass.rows == 904 && q->passes[1].pass.narrowed,
        "4096 rows, then the narrowed 904-row tail");
  check(q && near(q->keys.total_ms, 10.0 + (8.0 + 4.096 + 0.1) + (8.0 + 0.904 + 0.1)), "resident: 31.2 ms");

  const PrefillQuote qs = quote_of(fac, plan, m, with_x(m, two.walk_plan, Keep::streamed));
  check(qs.valid && !qs.feasible && qs.fail_kind == ResidencyFailKind::pinned && qs.fail_pass == 1 &&
            qs.fail_budget_bytes == 50 * kMiB && !qs.pinned_fits && qs.device_fits,
        "streaming fails the tail's pinned budget alone");
  check(two.held_vram_bytes == q->held_vram_bytes, "peaks are the largest pass's");

  // Nothing fits the tail (no room for X on the device either): an exact refusal over both passes, naming the tail.
  tail.device_bytes = 50 * kMiB;
  fac.budget_for_shape = [tail](const HandPlanShape& s) -> std::optional<PrefillBudgets> {
    return s.rows < 4096 ? tail : generous();
  };
  in.build_prefill_pricing = fac.callback();
  const ResidencySolverResult none = solve_prefill_residency(in);
  check(!none.ok && none.exact && !none.prefill_quote, "no layout fits the tail: refused, exactly");
  check(contains(none.error, "every one of the work's 2 passes") && contains(none.error, "pass 1 [4096, 5000)"),
        "the refusal names the passes and the tail");
}

// The planned shape's budget cannot hold X beside the 4096-row pass's workspace; each pass's own budget can.  The
// prune reads the passes, so resident X is found (the 4096-row pass on the planned budget finds nothing).
void test_narrow_first_pass_not_pruned_on_planned_budget() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{4608, ManifestOrder::pass_by_pass, 0, 4096};
  const ResourceManifest m = pass_manifest(f, 0, 4096);
  const int x = id_of(m, "x");
  PrefillBudgets planned = generous();
  planned.device_bytes = f.x_bytes + 2 * kMiB;  // X plus 4 MiB of workspace does not fit; nor does X in the arena
  ResidencySolverInput in = solver_input(f, hw, m, plan, planned);
  PricingFactory wide_pass{f, &hw, 0, 4096};
  wide_pass.budgets = planned;
  in.shape.rows = 4096;
  in.build_prefill_pricing = wide_pass.callback();
  const ResidencySolverResult one = solve_prefill_residency(in);
  check(!one.ok, "the 4096-row pass alone on the planned budget finds nothing");
  in.shape = plan;

  PricingFactory fac{f, &hw, 0, 4608, {512}};
  fac.budget_for_shape = [planned](const HandPlanShape& s) -> std::optional<PrefillBudgets> {
    return s.rows == 4608 ? planned : generous();
  };
  in.build_prefill_pricing = fac.callback();
  const ResidencySolverResult two = solve_prefill_residency(in);
  check(two.ok && two.walk_plan.keep[size_t(x)] == Keep::resident && two.exact,
        "each pass's own budget: X resident, exactly");
  const PrefillQuote* q = two.prefill_quote.get();
  check(q && q->passes.size() == 2 && q->passes[0].pass.rows == 512 && q->passes[1].pass.rows == 4096,
        "a narrow 512-row first pass, then 4096 rows");
  check(q && near(q->keys.total_ms, 10.0 + (4.0 + 0.512 + 0.1) + (4.0 + 4.096 + 0.1)),
        "resident: 22.808 ms (streaming would pay 24.808)");
}

// One pass whose manifest is the solved one: the same solve to the bit, with the candidate's walk reused.
void test_single_pass_equals_one_walk() {
  for (int extra : {0, 12}) {
    Fixture f;
    f.extra_weights = extra;  // 13 weights exceed the small certificate limit
    const HardwareSpeeds hw = speeds();
    const HandPlanShape plan{2048, ManifestOrder::pass_by_pass, 0, 2048};
    const ResourceManifest m = pass_manifest(f, 0, 2048);
    PrefillBudgets b = generous();
    b.device_bytes = f.x_bytes + 64 * kMiB;  // a bound the searches read
    ResidencySolverInput in = solver_input(f, hw, m, plan, b);
    const ResidencySolverResult one = solve_prefill_residency(in);
    PricingFactory fac{f, &hw, 0, 2048};
    fac.budgets = b;
    in.build_prefill_pricing = fac.callback();
    const ResidencySolverResult two = solve_prefill_residency(in);
    const std::string what = extra ? " (allocation)" : " (subset certificate)";
    check(one.ok && two.ok, "both solve" + what);
    check(two.search_method == one.search_method && two.exact == one.exact &&
              two.search_method == (extra ? "analytical" : "exact_subsets"),
          "the same search" + what);
    check(same_walk_plan(one.walk_plan, two.walk_plan), "the same decisions" + what);
    check(two.prefill_quote && two.prefill_quote->passes.size() == 1 &&
              same_keys(two.prefill_quote->keys, keys_of(one.timing, one.walk_result)),
          "the same five keys" + what);
    check(two.timing.total_ms == one.timing.total_ms && two.timing.pass_ms == one.timing.pass_ms &&
              two.timing.ttft_ms == one.timing.ttft_ms && two.timing.move_in.ms == one.timing.move_in.ms,
          "the same total, pass, ttft and move-in to the bit" + what);
    check(two.held_vram_bytes == one.held_vram_bytes && two.pinned_peak_bytes == one.pinned_peak_bytes &&
              two.private_host_ram_bytes == one.private_host_ram_bytes,
          "the same peaks" + what);
    check(two.walks_evaluated == one.walks_evaluated, "no walk more: each candidate's walk is the quote's" + what);
  }
}

// The allocation over the work's two passes finds the fence's winner too, and counts every pass walk.
void check_allocation_over_passes(int extra) {
  Fixture f;
  f.extra_weights = extra;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{4096, ManifestOrder::pass_by_pass, 0, 2048};
  const ResourceManifest m = pass_manifest(f, 0, 2048);
  // Keep the host tier fixed across sizes so this isolates residency decisions from ring repair.
  const PrefillBudgets capacity{8 * kGiB, 8 * kGiB, 16 * kGiB};
  ResidencySolverInput in = solver_input(f, hw, m, plan, capacity);
  in.certify_small_domain = false;
  PricingFactory fac{f, &hw, 0, 4096};
  fac.budgets = capacity;
  in.build_prefill_pricing = fac.callback();
  const ResidencySolverResult r = solve_prefill_residency(in);
  check(r.ok && r.search_method == "analytical" && !r.exact, "the analytical allocation makes no claim of exactness");
  check(r.ok && r.walk_plan.keep[size_t(id_of(m, "x"))] == Keep::resident, "X resident over two passes");
  check(r.walks_evaluated == 6, "one streamed plan and one placement, each with two actual pass walks");
  if (!r.ok || !r.prefill_quote) return;
  const PrefillQuote q = quote_of(fac, plan, m, r.walk_plan);
  check(q.feasible && same_keys(q.keys, r.prefill_quote->keys) && r.timing.total_ms == q.keys.total_ms,
        "the result is its decisions' quote");
}

// Shapes compare by their quotes: one 4096-row pass (14.196 ms) beats two 2048-row passes (22.296 ms), although one
// of those two alone (12.148 ms) beats both.
void test_shapes_compare_by_quotes() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  ResidencySolverInput in;
  in.shape = HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 4096};
  in.budgets = generous();
  in.candidate_shapes = {HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 2048},
                         HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 4096}};
  in.build_manifest = [f](const HandPlanShape& s) { return pass_manifest(f, 0, s.pass_rows); };
  in.build_speeds = [f, &hw](const ResourceManifest& m, const HandPlanShape&, PrefillStepSpeeds* sp, std::string*) {
    return step_speeds(f, hw, m, sp);
  };
  in.build_move_in_source_mask = [](const ResourceManifest& m) { return from_nothing(m); };
  in.build_fixed_host_pageable_mask = all_pinned;
  in.price_move_in = true;
  in.candidate_pull_ahead = {1};
  in.candidate_stage_ahead = {1};
  in.include_lent_in_arena = true;
  in.pack_resident_weights_in_pool = true;
  in.emit_hand_plan_json = false;

  PricingFactory fac{f, &hw, 0, 4096};
  in.build_prefill_pricing = fac.callback();
  const ResidencySolverResult r = solve_prefill_residency(in);
  check(fac.calls == 2, "the pricing is asked once per shape");
  check(r.ok && r.hand_plan.shape.pass_rows == 4096 && r.prefill_quote && r.prefill_quote->passes.size() == 1,
        "quoted over the work: one 4096-row pass wins");
  check(r.ok && near(r.timing.total_ms, 10.0 + 4.096 + 0.1) &&
            r.walk_plan.keep[size_t(id_of(pass_manifest(f, 0, 4096), "x"))] == Keep::streamed,
        "streaming X: 14.196 ms");
  check(r.exact, "every shape searched exactly");
  check(r.evaluated_shapes.size() == 2 && r.evaluated_shapes[0].feasible &&
            near(r.evaluated_shapes[0].total_ms, 22.296) && near(r.evaluated_shapes[1].total_ms, 14.196),
        "each shape's summary is its quote: 22.296 and 14.196 ms");
}

// A callback answering nothing, throwing or giving a pricing that is not ok refuses the shape.
void test_bad_callbacks_refuse() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{4096, ManifestOrder::pass_by_pass, 0, 2048};
  const ResourceManifest m = pass_manifest(f, 0, 2048);
  ResidencySolverInput in = solver_input(f, hw, m, plan, generous());
  PricingFactory good{f, &hw, 0, 4096};
  in.build_prefill_pricing = good.callback();
  check(solve_prefill_residency(in).ok, "a pricing without a fault solves the same input");
  const std::pair<PricingFactory::Fault, const char*> faults[] = {
      {PricingFactory::Fault::null, "answered nothing"},
      {PricingFactory::Fault::thrown, "threw: no pricing today"},
      {PricingFactory::Fault::not_ok, "has no manifest"},
  };
  for (const auto& [fault, why] : faults) {
    PricingFactory fac{f, &hw, 0, 4096};
    fac.fault = fault;
    in.build_prefill_pricing = fac.callback();
    const ResidencySolverResult r = solve_prefill_residency(in);
    check(!r.ok && r.fail_kind == ResidencyFailKind::other && !r.prefill_quote, std::string("refused: ") + why);
    check(contains(r.error, "prefill pricing") && contains(r.error, why), std::string("the error says ") + why);
    check(r.walks_evaluated == 0, "nothing was walked");
  }

  // A joint search: the 2048-row shape is refused, the 4096-row shape solves; the result is no longer exact.
  ResidencySolverInput joint;
  joint.shape = HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 4096};
  joint.budgets = generous();
  joint.candidate_shapes = {HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 2048},
                            HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 4096}};
  joint.build_manifest = [f](const HandPlanShape& s) { return pass_manifest(f, 0, s.pass_rows); };
  joint.build_speeds = [f, &hw](const ResourceManifest& mm, const HandPlanShape&, PrefillStepSpeeds* sp,
                                std::string*) { return step_speeds(f, hw, mm, sp); };
  joint.build_fixed_host_pageable_mask = all_pinned;
  joint.candidate_pull_ahead = {1};
  joint.candidate_stage_ahead = {1};
  joint.include_lent_in_arena = true;
  joint.pack_resident_weights_in_pool = true;
  joint.emit_hand_plan_json = false;
  PricingFactory fac{f, &hw, 0, 4096};
  fac.fault = PricingFactory::Fault::thrown;
  fac.faulty = [](const HandPlanShape& s) { return s.pass_rows == 2048; };
  joint.build_prefill_pricing = fac.callback();
  const ResidencySolverResult r = solve_prefill_residency(joint);
  check(r.ok && r.hand_plan.shape.pass_rows == 4096 && !r.exact, "the priced shape wins, not exactly");
  check(r.evaluated_shapes.size() == 2 && !r.evaluated_shapes[0].feasible &&
            r.evaluated_shapes[0].fail_kind == ResidencyFailKind::other &&
            contains(r.evaluated_shapes[0].error, "threw"),
        "the refused shape's summary says why");
}

// A joint search claims no feasible shape exists only when every shape was budgeted, built, priced and searched
// exactly; a shape without a budget or a pricing leaves its part of the domain unsearched.
void test_joint_failure_claims() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  PrefillBudgets tiny = generous();
  tiny.device_bytes = 8 * kMiB;  // X fits neither resident nor in the arena
  ResidencySolverInput joint;
  joint.shape = HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 4096};
  joint.budgets = tiny;
  joint.candidate_shapes = {HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 2048},
                            HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 4096}};
  joint.build_manifest = [f](const HandPlanShape& s) { return pass_manifest(f, 0, s.pass_rows); };
  joint.build_speeds = [f, &hw](const ResourceManifest& m, const HandPlanShape&, PrefillStepSpeeds* sp,
                                std::string*) { return step_speeds(f, hw, m, sp); };
  joint.build_fixed_host_pageable_mask = all_pinned;
  joint.candidate_pull_ahead = {1};
  joint.candidate_stage_ahead = {1};
  joint.emit_hand_plan_json = false;
  PricingFactory every_shape{f, &hw, 0, 4096};
  every_shape.budgets = tiny;
  joint.build_prefill_pricing = every_shape.callback();

  const ResidencySolverResult all = solve_prefill_residency(joint);
  check(!all.ok && all.exact && contains(all.error, "no candidate shape fits budgets"),
        "every shape searched exactly: a proof that none fits");

  joint.budget_for_shape = [tiny](const HandPlanShape& s) -> std::optional<PrefillBudgets> {
    if (s.pass_rows == 2048) return std::nullopt;
    return tiny;
  };
  const ResidencySolverResult unbudgeted = solve_prefill_residency(joint);
  check(!unbudgeted.ok && !unbudgeted.exact, "a shape without a budget: not exact");
  check(!contains(unbudgeted.error, "no candidate shape fits budgets") && contains(unbudgeted.error, "not a proof"),
        "and no claim that none fits");
  check(unbudgeted.evaluated_shapes.size() == 2 && unbudgeted.evaluated_shapes[0].error == "no budget for this shape",
        "the shape without a budget stays refused, never solved on another budget");

  joint.budget_for_shape = {};
  PricingFactory fac{f, &hw, 0, 4096};
  fac.budgets = tiny;
  fac.fault = PricingFactory::Fault::null;
  fac.faulty = [](const HandPlanShape& s) { return s.pass_rows == 2048; };
  joint.build_prefill_pricing = fac.callback();
  const ResidencySolverResult unpriced = solve_prefill_residency(joint);
  check(!unpriced.ok && !unpriced.exact && contains(unpriced.error, "not a proof") &&
            !contains(unpriced.error, "no candidate shape fits budgets"),
        "a shape without a pricing: no claim that none fits");
}

// Ring-depth search bound: only depths inside U = the minimum over the source manifest and every actual pass
// of max(1, steps) are searched. The solved manifest has 3 steps; the work's long first pass has 3 and its
// short tail 2, so U = 2: depth 2 (at the bound) is searched, a mixed list keeps only its legal depths, an
// all-illegal explicit list refuses the shape instead of silently searching depth 1, and no list at all still
// searches the defaults {1, 2} filtered by U.
void test_pull_ahead_search_bound() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{5000, ManifestOrder::pass_by_pass, 0, 4096};  // a 4096-row pass, then a 904-row tail
  const ResourceManifest m = pass_manifest(f, 0, 4096);                  // 3 steps: embed, layer, head
  PricingFactory fac{f, &hw, 0, 5000};
  fac.pass_override = [&f](const PrefillPass& p) -> std::optional<ResourceManifest> {
    if (!p.last) return std::nullopt;
    return pass_manifest(f, p.pos, p.rows, /*keep_steps=*/2);  // the short tail: embed, layer (2 steps)
  };
  const std::shared_ptr<const PrefillPricing> pricing = fac.make(plan, m);
  check(pricing && pricing->ok() && pricing->max_pull_ahead() == 2 &&
            pricing->manifest(0)->steps.size() == 3 && pricing->manifest(1)->steps.size() == 2,
        "a 3-step long pass and a 2-step tail: the pricing bound is the tail's 2");

  ResidencySolverInput in = solver_input(f, hw, m, plan, generous());
  in.build_prefill_pricing = fac.callback();

  in.candidate_pull_ahead = {2};
  const ResidencySolverResult at = solve_prefill_residency(in);
  check(at.ok && at.walk_plan.pull_ahead == 2, "depth at the bound (the tail's 2 steps) is searched");
  check(at.prefill_quote && at.prefill_quote->passes.size() == 2 && at.prefill_quote->passes[1].pass.rows == 904,
        "the winner is quoted over the long pass and the short tail");

  in.candidate_pull_ahead = {0, 3, 2};
  const ResidencySolverResult mixed = solve_prefill_residency(in);
  check(mixed.ok && mixed.walk_plan.pull_ahead == 2,
        "a mixed list: only the legal depth is searched (3 fits the source's 3 steps but not the tail's 2)");

  in.candidate_pull_ahead = {3, 4};
  const ResidencySolverResult none = solve_prefill_residency(in);
  check(!none.ok && none.fail_kind == ResidencyFailKind::other && !none.prefill_quote,
        "every explicit depth over the bound refuses the shape");
  check(contains(none.error, "pull_ahead candidates {3, 4}") && contains(none.error, "[1, 2]") &&
            contains(none.error, "source manifest: 3 steps") && contains(none.error, "pass 1 [4096, 5000)"),
        "the refusal lists the depths, the bound, the source and the limiting tail pass");
  check(none.walks_evaluated == 0, "nothing was searched at a substituted depth");

  in.candidate_pull_ahead = {0, -1};
  const ResidencySolverResult under = solve_prefill_residency(in);
  check(!under.ok && contains(under.error, "pull_ahead candidates {0, -1}"),
        "depths below 1 refuse too, naming them");

  in.candidate_pull_ahead = {};
  const ResidencySolverResult def = solve_prefill_residency(in);
  check(def.ok && (def.walk_plan.pull_ahead == 1 || def.walk_plan.pull_ahead == 2),
        "no explicit list: the defaults {1, 2} are searched, filtered by the same bound and never deeper");

  // The defaults against a bound of 1 (every pass trimmed to its embed step): depth 1 alone is searched.
  PricingFactory fac1{f, &hw, 0, 5000};
  fac1.pass_override = [&f](const PrefillPass& p) -> std::optional<ResourceManifest> {
    return pass_manifest(f, p.pos, p.rows, /*keep_steps=*/1);
  };
  in.build_prefill_pricing = fac1.callback();
  const ResidencySolverResult def1 = solve_prefill_residency(in);
  check(def1.ok && def1.walk_plan.pull_ahead == 1, "a bound of 1: the defaults filter to depth 1 alone");

  // The long pass alone: its own 3 steps bound the search, with the same rules.
  PricingFactory long_pass{f, &hw, 0, 4096};
  in.shape.rows = 4096;
  in.build_prefill_pricing = long_pass.callback();
  in.candidate_pull_ahead = {4};
  const ResidencySolverResult past = solve_prefill_residency(in);
  check(!past.ok && past.fail_kind == ResidencyFailKind::other &&
            contains(past.error, "pull_ahead candidates {4}") && contains(past.error, "[1, 3]"),
        "a depth over the only pass's steps refuses instead of becoming 1");
  in.candidate_pull_ahead = {4, 2};
  const ResidencySolverResult legal = solve_prefill_residency(in);
  check(legal.ok && legal.walk_plan.pull_ahead == 2, "a mixed list keeps the depth that pass admits");
}

// Every pass manifest carries two objects under one stable key, so projecting any candidate onto it is refused
// and every quote comes back unquoted (valid=false) while the pricing itself builds fine. Those leaves were
// never priced over the pass, feasible or budget-refused, so failing them all is no proof that none fits.
void test_unquoted_quote_is_no_proof() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{2048, ManifestOrder::pass_by_pass, 0, 2048};
  const ResourceManifest m = pass_manifest(f, 0, 2048);
  PricingFactory fac{f, &hw, 0, 2048};
  fac.pass_override = [&f](const PrefillPass& p) -> std::optional<ResourceManifest> {
    ResourceManifest dup = pass_manifest(f, p.pos, p.rows);
    dup.objects[0].key = 12345;
    dup.objects[1].key = 12345;
    return dup;
  };
  const std::shared_ptr<const PrefillPricing> pricing = fac.make(plan, m);
  check(pricing && pricing->ok(), "the pricing builds: only its per-candidate quotes are refused");
  const PrefillQuote q = quote_of(fac, plan, m, floor_plan(m));
  check(!q.valid && !q.feasible && contains(q.error, "share one stable key"),
        "an independent quote of the floor plan is refused at the projection, unquoted");

  ResidencySolverInput in = solver_input(f, hw, m, plan, generous());
  in.build_prefill_pricing = fac.callback();
  const ResidencySolverResult r = solve_prefill_residency(in);
  check(!r.ok && !r.exact && !r.prefill_quote, "every leaf unquoted: refused, and not exact");
  check(contains(r.error, "not a proof") && !contains(r.error, "no feasible plan fits"),
        "unquoted leaves are not claimed as a proof that no feasible plan fits");
  check(r.walks_evaluated > 0, "the candidates were walked before their quotes were refused");
}

// The fence case under max_walks: each of the two candidates costs its source walk plus two pass walks (3), so
// 6 walks traverse both exactly. With 5 the resident candidate's quote stops after its first pass: that partial
// quote must not win (its missing pass would only make it look faster), the complete streamed candidate (24.296
// ms) stands, and the result is truncated and not exact. With 2 nothing completes.
void test_walk_budget_fence() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{4096, ManifestOrder::pass_by_pass, 0, 2048};
  const ResourceManifest m = pass_manifest(f, 0, 2048);
  const int x = id_of(m, "x");
  auto solve_fence = [&](size_t max_walks) {
    ResidencySolverInput in = solver_input(f, hw, m, plan, generous());
    PricingFactory fac{f, &hw, 0, 4096};
    in.build_prefill_pricing = fac.callback();
    in.max_walks = max_walks;
    return solve_prefill_residency(in);
  };

  const ResidencySolverResult unlimited = solve_fence(0);
  check(unlimited.ok && unlimited.exact && !unlimited.budget_exhausted && unlimited.walks_evaluated == 6,
        "fence with max_walks 0: the unlimited search, 2 candidates x 3 walks");
  const ResidencySolverResult just = solve_fence(6);
  check(just.ok && just.exact && !just.budget_exhausted && just.walks_evaluated == 6 &&
            just.walk_plan.keep[size_t(x)] == Keep::resident && near(just.timing.total_ms, 22.296),
        "fence with exactly 6: resident X wins over the whole traversal, exact and not exhausted");
  const ResidencySolverResult cut = solve_fence(5);
  check(cut.ok && !cut.exact && cut.budget_exhausted && cut.walks_evaluated == 5 &&
            cut.walk_plan.keep[size_t(x)] == Keep::streamed && near(cut.timing.total_ms, 24.296) &&
            cut.prefill_quote && cut.prefill_quote->feasible,
        "fence with 5: the resident quote is partial (never feasible), the complete streamed winner stands");
  const ResidencySolverResult cut2 = solve_fence(5);
  check(cut2.walks_evaluated == cut.walks_evaluated && cut2.timing.total_ms == cut.timing.total_ms &&
            cut2.budget_exhausted == cut.budget_exhausted && cut2.exact == cut.exact,
        "fence with 5, twice: deterministic truncation");
  const ResidencySolverResult none = solve_fence(2);
  check(!none.ok && !none.exact && none.budget_exhausted && none.walks_evaluated == 2 && !none.prefill_quote &&
            contains(none.error, "walk budget was exhausted") && contains(none.error, "not a proof") &&
            !contains(none.error, "no feasible plan fits"),
        "fence with 2: no complete candidate, truncated, and only 'not a proof' is reported");
}

// A one-pass split on the solved manifest reuses the candidate's walk: it is charged once (by the solver), never
// again by the quote. A budget of the candidate count therefore still traverses both candidates exactly.
void test_walk_budget_reuses_single_pass_walk() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{2048, ManifestOrder::pass_by_pass, 0, 2048};
  const ResourceManifest m = pass_manifest(f, 0, 2048);
  const int x = id_of(m, "x");
  auto solve_one = [&](size_t max_walks) {
    ResidencySolverInput in = solver_input(f, hw, m, plan, generous());
    PricingFactory fac{f, &hw, 0, 2048};
    in.build_prefill_pricing = fac.callback();
    in.max_walks = max_walks;
    return solve_prefill_residency(in);
  };

  const ResidencySolverResult unlimited = solve_one(0);
  check(unlimited.ok && unlimited.exact && !unlimited.budget_exhausted && unlimited.walks_evaluated == 2 &&
            unlimited.walk_plan.keep[size_t(x)] == Keep::streamed,
        "one pass unlimited: streamed X wins in one walk per candidate (the quote reuses it)");
  const ResidencySolverResult just = solve_one(2);
  check(just.ok && just.exact && !just.budget_exhausted && just.walks_evaluated == 2 &&
            just.timing.total_ms == unlimited.timing.total_ms,
        "one pass with 2: both candidates fit the budget exactly because the reused walk is not charged again");
  const ResidencySolverResult cut = solve_one(1);
  check(cut.ok && !cut.exact && cut.budget_exhausted && cut.walks_evaluated == 1 &&
            cut.walk_plan.keep[size_t(x)] == Keep::streamed,
        "one pass with 1: only the first (streamed) candidate completes, truncated");

  PricingFactory fac{f, &hw, 0, 2048};
  const std::shared_ptr<const PrefillPricing> pricing = fac.make(plan, m);
  check(pricing && pricing->ok() && pricing->passes() == 1, "the one-pass pricing builds");
  if (!pricing) return;
  const WalkPlan wp = unlimited.walk_plan;
  const WalkOptions wo = pricing->walk_options();
  const WalkResult wr = walk(m, wp, wo);
  check(wr.valid, "the source walk handed to the quote is valid");
  WalkSource src;
  src.phase = 0;
  src.walk_plan = &wp;
  src.manifest = &m;
  src.shape = plan;
  PrefillWalkBudget budget;
  budget.max_walks = 1;
  const PrefillQuote q = pricing->quote(src, &wr, &wo, &budget);
  check(q.feasible && q.first.reused_walk && q.walks_evaluated == 0 && budget.walks_used == 0 && !budget.exhausted,
        "a direct one-pass quote reuses the walk: no charge, no count, still feasible");
}

// A two-pass quote charges one walk per pass at the call site: with room for one pass it stops mid-quote
// (partial peaks, never feasible), with room for both it prices whole, and without a budget it still counts.
void test_walk_budget_direct_quote_charges_each_pass() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{4096, ManifestOrder::pass_by_pass, 0, 2048};
  const ResourceManifest m = pass_manifest(f, 0, 2048);
  PricingFactory fac{f, &hw, 0, 4096};
  const std::shared_ptr<const PrefillPricing> pricing = fac.make(plan, m);
  check(pricing && pricing->ok() && pricing->passes() == 2, "the two-pass pricing builds");
  if (!pricing) return;
  const WalkPlan wp = floor_plan(m);
  WalkSource src;
  src.phase = 0;
  src.walk_plan = &wp;
  src.manifest = &m;
  src.shape = plan;

  const PrefillQuote unbudgeted = pricing->quote(src);
  check(unbudgeted.feasible && unbudgeted.walks_evaluated == 2 && !unbudgeted.budget_exhausted,
        "without a budget the quote still counts its two pass walks");

  PrefillWalkBudget one;
  one.max_walks = 1;
  const PrefillQuote partial = pricing->quote(src, nullptr, nullptr, &one);
  check(!partial.valid && !partial.feasible && partial.budget_exhausted && partial.walks_evaluated == 1 &&
            one.walks_used == 1 && one.exhausted && partial.passes.size() == 1,
        "a budget of 1 stops the quote after its first pass walk: partial, never feasible");

  PrefillWalkBudget two;
  two.max_walks = 2;
  const PrefillQuote whole = pricing->quote(src, nullptr, nullptr, &two);
  check(whole.feasible && whole.walks_evaluated == 2 && two.walks_used == 2 && !two.exhausted &&
            same_keys(whole.keys, unbudgeted.keys),
        "a budget of exactly both passes prices the same quote, unexhausted");
}

// A quote refused at its second pass (that pass's manifest cannot be projected onto) counts only the walks
// actually made before the refusal: its first pass walk, not the refused one. At solver level each candidate
// therefore costs 2 (source + first pass): 4 walks leave both candidates unquoted and unproven but untruncated,
// 3 truncates the second candidate mid-quote.
void test_walk_budget_rejection_midway_counts_walks() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{4096, ManifestOrder::pass_by_pass, 0, 2048};
  const ResourceManifest m = pass_manifest(f, 0, 2048);
  auto make_fac = [&]() {
    PricingFactory fac{f, &hw, 0, 4096};
    fac.pass_override = [&f](const PrefillPass& p) -> std::optional<ResourceManifest> {
      if (!p.last) return std::nullopt;
      ResourceManifest dup = pass_manifest(f, p.pos, p.rows);
      dup.objects[0].key = 12345;
      dup.objects[1].key = 12345;
      return dup;
    };
    return fac;
  };

  PricingFactory fac = make_fac();
  const std::shared_ptr<const PrefillPricing> pricing = fac.make(plan, m);
  check(pricing && pricing->ok(), "the midway-refused pricing builds");
  if (!pricing) return;
  const WalkPlan wp = floor_plan(m);
  WalkSource src;
  src.phase = 0;
  src.walk_plan = &wp;
  src.manifest = &m;
  src.shape = plan;
  const PrefillQuote refused_q = pricing->quote(src);
  check(!refused_q.valid && !refused_q.feasible && refused_q.walks_evaluated == 1 && refused_q.passes.size() == 1 &&
            contains(refused_q.error, "pass 1") && contains(refused_q.error, "share one stable key"),
        "refused at pass 1: exactly the one walk made (pass 0) is counted");
  PrefillWalkBudget one;
  one.max_walks = 1;
  const PrefillQuote refused_b = pricing->quote(src, nullptr, nullptr, &one);
  check(refused_b.walks_evaluated == 1 && one.walks_used == 1 && !refused_b.budget_exhausted && !one.exhausted,
        "the projection refusal happens before any charge for pass 1: the budget is not exhausted by it");

  auto solve_rej = [&](size_t max_walks) {
    ResidencySolverInput in = solver_input(f, hw, m, plan, generous());
    PricingFactory fac2 = make_fac();
    in.build_prefill_pricing = fac2.callback();
    in.max_walks = max_walks;
    return solve_prefill_residency(in);
  };
  // The other midway refusal: pass 1 projects fine but its own walk refuses (a use names a slice the object
  // lacks). That walk was made, so it counts: 2 walks for a quote whose passes list holds only pass 0.
  PricingFactory facw{f, &hw, 0, 4096};
  facw.pass_override = [&f](const PrefillPass& p) -> std::optional<ResourceManifest> {
    if (!p.last) return std::nullopt;
    ResourceManifest bad = pass_manifest(f, p.pos, p.rows);
    for (auto& st : bad.steps) {
      for (auto& u : st.uses) {
        if (u.object == id_of(bad, "x")) u.slice = 7;
      }
    }
    return bad;
  };
  const std::shared_ptr<const PrefillPricing> pricingw = facw.make(plan, m);
  check(pricingw && pricingw->ok(), "the walk-refused pricing builds (only its last pass walk refuses)");
  if (pricingw) {
    const PrefillQuote refused_w = pricingw->quote(src);
    check(!refused_w.valid && refused_w.walks_evaluated == 2 && refused_w.passes.size() == 1 &&
              contains(refused_w.error, "walk refused"),
          "refused by pass 1's walk: the refused walk itself is counted (2, not passes.size())");
  }

  const ResidencySolverResult both = solve_rej(4);
  check(!both.ok && !both.exact && !both.budget_exhausted && both.walks_evaluated == 4 &&
            contains(both.error, "not a proof"),
        "both candidates refused at pass 1: 2 walks each, unproven, and not a budget truncation");
  const ResidencySolverResult cut = solve_rej(3);
  check(!cut.ok && !cut.exact && cut.budget_exhausted && cut.walks_evaluated == 3 &&
            contains(cut.error, "walk budget was exhausted") && contains(cut.error, "not a proof"),
        "with 3 the second candidate's first pass walk is refused: truncated, no proof claimed");
}

// One budget across shapes (the 2048-row shape costs 6 quoted walks, the 4096-row shape 2 reusing ones) and
// across the streamed plan and placement (every candidate there costs 3): exactly the unlimited count finishes
// the same search unexhausted; one short truncates its final candidate and keeps the winner already complete.
void test_walk_budget_shared_across_shapes_and_allocation() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  auto solve_shapes = [&](size_t max_walks) {
    ResidencySolverInput in;
    in.shape = HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 4096};
    in.budgets = generous();
    in.candidate_shapes = {HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 2048},
                           HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 4096}};
    in.build_manifest = [f](const HandPlanShape& s) { return pass_manifest(f, 0, s.pass_rows); };
    in.build_speeds = [f, &hw](const ResourceManifest& mm, const HandPlanShape&, PrefillStepSpeeds* sp,
                               std::string*) { return step_speeds(f, hw, mm, sp); };
    in.build_move_in_source_mask = [](const ResourceManifest& mm) { return from_nothing(mm); };
    in.build_fixed_host_pageable_mask = all_pinned;
    in.price_move_in = true;
    in.candidate_pull_ahead = {1};
    in.candidate_stage_ahead = {1};
    in.include_lent_in_arena = true;
    in.pack_resident_weights_in_pool = true;
    in.emit_hand_plan_json = false;
    PricingFactory fac{f, &hw, 0, 4096};
    in.build_prefill_pricing = fac.callback();
    in.max_walks = max_walks;
    return solve_prefill_residency(in);
  };

  const ResidencySolverResult unlimited = solve_shapes(0);
  check(unlimited.ok && unlimited.exact && !unlimited.budget_exhausted && unlimited.walks_evaluated == 8 &&
            unlimited.evaluated_shapes.size() == 2 && unlimited.evaluated_shapes[0].walks_evaluated == 6 &&
            unlimited.evaluated_shapes[1].walks_evaluated == 2,
        "shapes unlimited: 6 quoted walks, then 2 reusing ones, every shape exact");
  const ResidencySolverResult just = solve_shapes(8);
  check(just.ok && just.exact && !just.budget_exhausted && just.walks_evaluated == 8 &&
            just.hand_plan.shape.pass_rows == 4096,
        "shapes with exactly 8: the whole joint search completes exact, the 4096-row shape wins");
  const ResidencySolverResult first_shape = solve_shapes(6);
  check(first_shape.ok && !first_shape.exact && first_shape.budget_exhausted && first_shape.walks_evaluated == 6 &&
            first_shape.hand_plan.shape.pass_rows == 2048 && first_shape.evaluated_shapes.size() == 2 &&
            first_shape.evaluated_shapes[0].feasible && !first_shape.evaluated_shapes[0].budget_exhausted &&
            !first_shape.evaluated_shapes[1].feasible && first_shape.evaluated_shapes[1].budget_exhausted &&
            first_shape.evaluated_shapes[1].walks_evaluated == 0,
        "shapes with 6: shape 1's winner stands, shape 2 records the exhausted budget");
  const ResidencySolverResult cut = solve_shapes(7);
  check(cut.ok && !cut.exact && cut.budget_exhausted && cut.walks_evaluated == 7 &&
            cut.hand_plan.shape.pass_rows == 4096 && cut.evaluated_shapes.size() == 2 &&
            cut.evaluated_shapes[1].feasible && cut.evaluated_shapes[1].walks_evaluated == 1 &&
            cut.evaluated_shapes[1].budget_exhausted && near(cut.evaluated_shapes[1].total_ms, 14.196),
        "shapes with 7: shape 2's complete streamed winner (14.196 ms) stands, its second candidate truncated");

  Fixture kf;
  kf.extra_weights = 12;
  const HandPlanShape plan{4096, ManifestOrder::pass_by_pass, 0, 2048};
  const ResourceManifest km = pass_manifest(kf, 0, 2048);
  const int kx = id_of(km, "x");
  auto solve_allocation = [&](size_t max_walks) {
    ResidencySolverInput in = solver_input(kf, hw, km, plan, generous());
    PricingFactory fac{kf, &hw, 0, 4096};
    in.build_prefill_pricing = fac.callback();
    in.max_walks = max_walks;
    return solve_prefill_residency(in);
  };
  const ResidencySolverResult kun = solve_allocation(0);
  check(kun.ok && kun.walk_plan.keep[size_t(kx)] == Keep::resident && kun.walks_evaluated % 3 == 0,
        "allocation unlimited: X resident over two passes, every candidate 3 walks");
  const size_t kw = kun.walks_evaluated;
  const ResidencySolverResult kjust = solve_allocation(kw);
  check(kjust.ok && !kjust.exact && !kjust.budget_exhausted && kjust.walks_evaluated == kw &&
            kjust.walk_plan.keep[size_t(kx)] == Keep::resident && kjust.timing.total_ms == kun.timing.total_ms,
        "allocation with exactly its unlimited walks: same winner, not exact (allocation), not exhausted");
  const ResidencySolverResult kcut = solve_allocation(kw - 1);
  check(kcut.walks_evaluated == kw - 1 && kcut.budget_exhausted && !kcut.exact,
        "allocation one walk short: the cap is never crossed and the search reports truncation");
  if (kcut.ok && kcut.prefill_quote) {
    PricingFactory fac{kf, &hw, 0, 4096};
    const PrefillQuote q = quote_of(fac, plan, km, kcut.walk_plan);
    check(q.feasible && same_keys(q.keys, kcut.prefill_quote->keys),
          "allocation truncated winner is still a complete candidate's own quote");
  }
  const ResidencySolverResult kfirst = solve_allocation(3);
  check(kfirst.ok && kfirst.budget_exhausted && !kfirst.exact && kfirst.walks_evaluated == 3 &&
            kfirst.walk_plan.keep[size_t(kx)] == Keep::streamed,
        "allocation with one candidate's walks: the complete streamed plan stands, X streamed");
}

// A refused manifest -- carrying data or only its refusal -- refuses the single-shape solve before any walk or
// pricing call, keeping its reason verbatim and publishing nothing; a pricing refused over its narrow tail (the
// 904-row pass of a 5000-row work) likewise walks nothing and publishes nothing, proved by the walk count.
void test_refused_manifests_no_walk_no_publish() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape plan{2048, ManifestOrder::pass_by_pass, 0, 2048};

  {
    ResourceManifest m = pass_manifest(f, 0, 2048);
    m.refusal = "backend refused rows=2048: boom";
    ResidencySolverInput in = solver_input(f, hw, m, plan, generous());
    in.emit_hand_plan_json = true;
    const ResidencySolverResult r = solve_prefill_residency(in);
    check(!r.ok && r.fail_kind == ResidencyFailKind::other && !r.exact && r.walks_evaluated == 0 &&
              !r.prefill_quote && r.plan_json.empty(),
          "refused with data: refused before any walk, and nothing is published");
    check(contains(r.error, "manifest refused: backend refused rows=2048: boom"),
          "refused with data: the reason is kept verbatim");
  }
  {
    ResourceManifest m;
    m.refusal = "backend refused rows=2048: boom";
    ResidencySolverInput in;
    in.manifest = &m;
    in.shape = plan;
    in.budgets = generous();
    in.candidate_pull_ahead = {1};
    in.candidate_stage_ahead = {1};
    in.emit_hand_plan_json = true;
    const ResidencySolverResult r = solve_prefill_residency(in);
    check(!r.ok && r.fail_kind == ResidencyFailKind::other && !r.exact && r.walks_evaluated == 0 &&
              r.plan_json.empty(),
          "only-refusal empty: refused before any walk, and nothing is published");
    check(contains(r.error, "manifest refused: backend refused rows=2048: boom") &&
              !contains(r.error, "has no steps"),
          "only-refusal empty: its reason, not a generic missing-steps claim");
  }
  {
    ResourceManifest m = pass_manifest(f, 0, 2048);
    m.refusal = "backend refused rows=2048: boom";
    ResidencySolverInput in = solver_input(f, hw, m, plan, generous());
    PricingFactory fac{f, &hw, 0, 2048};
    in.build_prefill_pricing = fac.callback();
    in.emit_hand_plan_json = true;
    const ResidencySolverResult r = solve_prefill_residency(in);
    check(!r.ok && fac.calls == 0 && r.walks_evaluated == 0 && r.plan_json.empty(),
          "refused with data and a pricing callback: the pricing is never asked and nothing walks");
  }
  {
    const HandPlanShape plan5000{5000, ManifestOrder::pass_by_pass, 0, 4096};
    const ResourceManifest m = pass_manifest(f, 0, 4096);
    PricingFactory fac{f, &hw, 0, 5000};
    fac.pass_override = [&f](const PrefillPass& p) -> std::optional<ResourceManifest> {
      if (p.rows != 904) return std::nullopt;
      ResourceManifest tail = pass_manifest(f, p.pos, p.rows);
      tail.refusal = "backend refused the narrow tail rows=904";
      return tail;
    };
    ResidencySolverInput in = solver_input(f, hw, m, plan5000, generous());
    in.build_prefill_pricing = fac.callback();
    in.emit_hand_plan_json = true;
    const ResidencySolverResult r = solve_prefill_residency(in);
    check(fac.calls == 1 && !r.ok && r.fail_kind == ResidencyFailKind::other && !r.exact &&
              r.walks_evaluated == 0 && !r.prefill_quote && r.plan_json.empty(),
          "narrow-tail pricing refused: no walk, no quote, no published plan");
    check(contains(r.error, "prefill pricing") && contains(r.error, "pass 1 [4096, 5000)") &&
              contains(r.error, "manifest refused: backend refused the narrow tail rows=904"),
          "narrow-tail pricing refused: the pass and its reason are kept");
  }
}

// Joint search over refused shapes: each refused shape (data or empty) is skipped before speeds/pricing/walks
// with its shape and reason in its summary and no exactness claimed, other shapes still solve and win; when
// every shape is refused the failure claims no proof that none fits and publishes nothing.
void test_joint_refused_shapes() {
  const Fixture f;
  const HardwareSpeeds hw = speeds();
  const HandPlanShape shape4096{4096, ManifestOrder::pass_by_pass, 0, 4096};
  const HandPlanShape shape2048{4096, ManifestOrder::pass_by_pass, 0, 2048};
  const std::vector<HandPlanShape> shapes{shape2048, shape4096};

  {
    int refused_speed_calls = 0;
    ResidencySolverInput in = joint_input(
        f, hw,
        [f](const HandPlanShape& s) {
          ResourceManifest m = pass_manifest(f, 0, s.pass_rows);
          if (s.pass_rows == 2048) m.refusal = "shape 2048 refused: backend boom";
          return m;
        },
        shape4096, shapes, &refused_speed_calls);
    PricingFactory fac{f, &hw, 0, 4096};
    in.build_prefill_pricing = fac.callback();
    const ResidencySolverResult r = solve_prefill_residency(in);
    check(r.ok && r.hand_plan.shape.pass_rows == 4096 && !r.exact && refused_speed_calls == 0,
          "mixed, data refusal: the feasible 4096-row shape wins, the refused shape never reaches speeds");
    check(r.evaluated_shapes.size() == 2 && !r.evaluated_shapes[0].feasible &&
              r.evaluated_shapes[0].fail_kind == ResidencyFailKind::other &&
              r.evaluated_shapes[0].shape.pass_rows == 2048 && r.evaluated_shapes[0].walks_evaluated == 0 &&
              contains(r.evaluated_shapes[0].error, "manifest refused: shape 2048 refused: backend boom"),
          "mixed, data refusal: its summary keeps the shape, the reason and zero walks");
    check(r.evaluated_shapes[1].feasible && r.walks_evaluated == r.evaluated_shapes[1].walks_evaluated,
          "mixed, data refusal: every walk counted is the winner shape's");
  }
  {
    int refused_speed_calls = 0;
    ResidencySolverInput in = joint_input(
        f, hw,
        [f](const HandPlanShape& s) {
          if (s.pass_rows == 2048) {
            ResourceManifest m;
            m.refusal = "shape 2048 refused empty";
            return m;
          }
          return pass_manifest(f, 0, s.pass_rows);
        },
        shape4096, shapes, &refused_speed_calls);
    PricingFactory fac{f, &hw, 0, 4096};
    in.build_prefill_pricing = fac.callback();
    const ResidencySolverResult r = solve_prefill_residency(in);
    check(r.ok && r.hand_plan.shape.pass_rows == 4096 && !r.exact && fac.calls == 1 && refused_speed_calls == 0,
          "mixed, empty refusal with pricing: only the winner shape is priced");
    check(r.evaluated_shapes.size() == 2 && !r.evaluated_shapes[0].feasible &&
              contains(r.evaluated_shapes[0].error, "manifest refused: shape 2048 refused empty") &&
              r.evaluated_shapes[0].walks_evaluated == 0 && r.evaluated_shapes[1].feasible,
          "mixed, empty refusal: its summary keeps the shape and reason, the winner is feasible");
  }
  {
    ResidencySolverInput in = joint_input(
        f, hw,
        [f](const HandPlanShape& s) {
          if (s.pass_rows == 2048) {
            ResourceManifest m = pass_manifest(f, 0, s.pass_rows);
            m.refusal = "shape 2048 refused: data";
            return m;
          }
          ResourceManifest m;
          m.refusal = "shape 4096 refused empty";
          return m;
        },
        shape4096, shapes);
    PricingFactory fac{f, &hw, 0, 4096};
    in.build_prefill_pricing = fac.callback();
    in.emit_hand_plan_json = true;
    const ResidencySolverResult r = solve_prefill_residency(in);
    check(!r.ok && !r.exact && r.walks_evaluated == 0 && fac.calls == 0 && r.plan_json.empty(),
          "all refused: no pricing, no walk, no published plan");
    check(contains(r.error, "not a proof") && !contains(r.error, "no candidate shape fits budgets") &&
              contains(r.error, "shape 4096 refused empty"),
          "all refused: no proof that none fits, and the last reason is kept");
    check(r.evaluated_shapes.size() == 2 && contains(r.evaluated_shapes[0].error, "shape 2048 refused: data") &&
              contains(r.evaluated_shapes[1].error, "shape 4096 refused empty") &&
              r.evaluated_shapes[0].fail_kind == ResidencyFailKind::other &&
              r.evaluated_shapes[1].fail_kind == ResidencyFailKind::other,
          "all refused: both summaries keep their shapes and reasons");
  }
  {
    const HandPlanShape shape5000{5000, ManifestOrder::pass_by_pass, 0, 5000};
    const HandPlanShape shape4096of5000{5000, ManifestOrder::pass_by_pass, 0, 4096};
    ResidencySolverInput in = joint_input(
        f, hw, [f](const HandPlanShape& s) { return pass_manifest(f, 0, s.pass_rows); }, shape5000,
        {shape4096of5000, shape5000});
    PricingFactory fac{f, &hw, 0, 5000};
    fac.pass_override = [&f](const PrefillPass& p) -> std::optional<ResourceManifest> {
      if (p.rows != 904) return std::nullopt;
      ResourceManifest tail = pass_manifest(f, p.pos, p.rows);
      tail.refusal = "backend refused the narrow tail rows=904";
      return tail;
    };
    in.build_prefill_pricing = fac.callback();
    const ResidencySolverResult r = solve_prefill_residency(in);
    check(r.ok && r.hand_plan.shape.pass_rows == 5000 && !r.exact && fac.calls == 2,
          "joint pricing refusal: the clean shape still wins");
    check(r.evaluated_shapes.size() == 2 && !r.evaluated_shapes[0].feasible &&
              r.evaluated_shapes[0].fail_kind == ResidencyFailKind::other &&
              r.evaluated_shapes[0].walks_evaluated == 0 &&
              contains(r.evaluated_shapes[0].error, "pass 1 [4096, 5000)") &&
              contains(r.evaluated_shapes[0].error, "manifest refused: backend refused the narrow tail rows=904"),
          "joint pricing refusal: the failed shape walked nothing and keeps pass and reason");
    check(r.evaluated_shapes[1].feasible && r.walks_evaluated == r.evaluated_shapes[1].walks_evaluated,
          "joint pricing refusal: every walk counted is the winner shape's");
  }
}

}  // namespace

int main() {
  test_prefill_equations();
  test_analytical_crossover();
  test_fence_flips_winner_and_move_in_once();
  test_tail_budget_refuses_streaming();
  test_narrow_first_pass_not_pruned_on_planned_budget();
  test_single_pass_equals_one_walk();
  for (int extra : {0, 12, 96}) check_allocation_over_passes(extra);
  test_shapes_compare_by_quotes();
  test_bad_callbacks_refuse();
  test_joint_failure_claims();
  test_pull_ahead_search_bound();
  test_unquoted_quote_is_no_proof();
  test_walk_budget_fence();
  test_walk_budget_reuses_single_pass_walk();
  test_walk_budget_direct_quote_charges_each_pass();
  test_walk_budget_rejection_midway_counts_walks();
  test_walk_budget_shared_across_shapes_and_allocation();
  test_refused_manifests_no_walk_no_publish();
  test_joint_refused_shapes();
  return flyx::test::finish("residency_pricing_test");
}
