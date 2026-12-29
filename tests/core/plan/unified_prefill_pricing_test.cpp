// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// UnifiedPlanner::plan prices every prefill entry (a solved shape, stay at decode layout, a manual plan) by its quote over the
// passes its work really runs (OFFLOAD_REFACTOR R5, prefill_pricing.h).  Pure CPU, a synthetic two-layer MoE:
//   * the returned price equals an independent PrefillPricing quote built the way each pass is bound (the split of the
//     plan's shape, each pass manifest at its absolute position and rows, the allocator's walk source, decode layout as the
//     decode layout resumed): a continuation with a checkpoint cut and a tail no pass width divides, and a plain
//     request without split inputs, split from its rows alone; the passes are fenced (times add, peaks are the max);
//   * a pass over its own shape's budget refuses a manual plan even when the first pass fits (also with the plan
//     file's rows differing from the work's), and no automatic plan runs such a pass; a budget callback refusing every
//     pass shape refuses every entry (never a fallback to the static budgets or the one-walk price);
//   * a manual plan with the decisions a solved plan took gets that plan's price;
//   * a one-pass work prices on the manifest its entry built (no second build), the winner keeps its own walk;
//   * the wide cache keys the host-tier facts, and a hit checks every pass shape's budget, not the first pass's alone;
//   * seq_limits: plan() reads none (the runtime freezes them before a solve); a split needing limits nobody froze is
//     priced as PrefillPassLimits{} and never cached, frozen limits are cached;
//   * a manual and a stay-at-home plan carry their manifest and request; a manual plan's rules still complete its
//     residents' moves_off by key on a pass manifest when it carries one;
//   * PrefillSearchPolicy: supplied pull/stage domains are the solver's joint search (explicit d1 vs d1+d2, the
//     production default preserved), one walk budget shared across every solver batch (exactly spent is not
//     truncated, a batch attempted past it spends none and is never unlimited), the wide cache keys the whole
//     policy, and UnifiedPlan carries the solver's real walks/truncation (ranking and stay walks excluded, a
//     cache hit spending none); the default depth probe obeys the winning quote's common pull bound (source and
//     every actual pass, so a short tail caps it below the source manifest), wins only on a complete
//     strictly-better quote (truncated probe or not), and a cache hit zeroes only the walk counts;
//   * within one plan(), an actual pass manifest built by the pricer for a complete request (position and
//     context included) is not rebuilt when the shape is priced again (search, then probe): the probe still
//     really searches and prices every pass, a pass at another position never takes its manifest, and the
//     short-tail winner/loser prices are preserved exactly.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hand_plan_export.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"
#include "core/plan/walk_projection.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::plan;
using flyx::test::check;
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

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kKvRow = 1024;     // K/V bytes a position takes, per visit
constexpr uint64_t kWsPerRow = 4096;  // a layer step's workspace per row
constexpr int64_t kMaxCtx = 16384;
constexpr uint64_t kSession = 5;

bool near(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(1.0, std::abs(b)); }

// Two layers (dense 4 MiB, two 8 MiB experts), embed and head 4 MiB, a K/V per visit sized by the request's context,
// and the pass's rows.  Every step states the request's absolute position and phase, so a manifest built at another
// position or width prices differently.
ResourceManifest model_manifest(const ManifestRequest& mr) {
  ResourceManifest m;
  m.visits = 2;
  const int rows = std::max(1, (mr.pass_rows > 0 && mr.pass_rows < mr.rows) ? mr.pass_rows : mr.rows);
  const int64_t pos = std::max<int64_t>(mr.pos_begin, 0);
  const int64_t ctx = std::max<int64_t>(mr.context, pos + rows);
  auto add = [&](const char* name, ObjectKind kind, interfaces::ObjectOwner owner, uint64_t bytes, int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.part = part;
    o.scope = interfaces::default_object_scope(kind);
    o.session_id = o.scope == interfaces::ObjectScope::session ? mr.session_id : 0;
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact;
    if (kind == ObjectKind::expert_group) {
      o.expert_first = uint32_t(part);
      o.expert_count = 1;
    }
    if (kind == ObjectKind::kv_exact && pos > 0) o.prior_host_valid = {{0, uint64_t(pos) * kKvRow}};
    return m.add_object(std::move(o));
  };
  const int embed = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 4 * kMiB);
  int dense[2];
  int exp[2][2];
  for (int l = 0; l < 2; ++l) {
    dense[l] = add("dense", ObjectKind::dense_weights, {OwnerKind::layer, l}, 4 * kMiB);
    for (int e = 0; e < 2; ++e) exp[l][e] = add("exp", ObjectKind::expert_group, {OwnerKind::layer, l}, 8 * kMiB, e);
  }
  const int head = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 4 * kMiB);
  int kv[2];
  for (int v = 0; v < 2; ++v) kv[v] = add("kv", ObjectKind::kv_exact, {OwnerKind::visit, v}, uint64_t(ctx) * kKvRow);
  const int rws = add("rows", ObjectKind::row_result, {OwnerKind::region, 0}, uint64_t(rows) * 8192);
  const uint64_t rb = m.objects[size_t(rws)].bytes;

  auto step = [&](StepKind kind, int visit, int step_rows) {
    ResourceStep s;
    s.kind = kind;
    s.name = "step";
    s.visit = visit;
    s.physical_layer = visit;
    s.rows = step_rows;
    s.pos_begin = pos;
    s.phase = mr.phase;
    return s;
  };
  ResourceStep e = step(StepKind::embed, -1, rows);
  e.uses.push_back(StepUse{embed, 0, 4 * kMiB, Access::read});
  e.uses.push_back(StepUse{rws, 0, rb, Access::write, rb});
  m.steps.push_back(std::move(e));
  for (int v = 0; v < 2; ++v) {
    ResourceStep s = step(StepKind::layer, v, rows);
    s.uses.push_back(StepUse{rws, 0, rb, Access::read_write, rb});
    s.uses.push_back(StepUse{dense[v], 0, 4 * kMiB, Access::read});
    for (int x = 0; x < 2; ++x) s.uses.push_back(StepUse{exp[v][x], 0, 8 * kMiB, Access::read});
    StepUse kvu{kv[v], 0, uint64_t(pos + rows) * kKvRow, pos > 0 ? Access::read_write : Access::write,
                uint64_t(rows) * kKvRow};
    kvu.write_offset = uint64_t(pos) * kKvRow;
    s.uses.push_back(kvu);
    s.workspace_carry_bytes = uint64_t(rows) * kWsPerRow;
    m.steps.push_back(std::move(s));
  }
  ResourceStep h = step(StepKind::head, -1, 1);
  h.uses.push_back(StepUse{rws, 0, rb, Access::read});
  h.uses.push_back(StepUse{head, 0, 4 * kMiB, Access::read});
  m.steps.push_back(std::move(h));
  return m;
}

HardwareSpeeds test_speeds() {
  HardwareSpeeds s;
  s.pcie_h2d_bytes_per_ms = double(10 * kMiB);
  s.pcie_d2h_bytes_per_ms = double(10 * kMiB);
  s.stage_bytes_per_ms = double(5 * kMiB);
  s.decode_copy_bytes_per_ms = double(5 * kMiB);
  s.host_read_bytes_per_ms = double(5 * kMiB);
  s.gpu_hbm_bytes_per_ms = 1e15;
  s.gpu_compute_flops_per_ms = 1e6;
  s.gpu_attn_flops_per_ms = 1e6;
  s.gemm_anchors = {ComputeAnchor{1, 1e6}};
  s.gpu_launch_overhead_ms = 0.0;
  return s;
}

// Embed: rows x 100 FLOPs; a layer: rows x (1000 + position); the head: 1e5.  A pass priced at another position costs
// another time.
StepWorkEstimate work(const ResourceManifest& m, int s, int rows, int64_t ctx) {
  StepWorkEstimate w;
  w.launch_count = 1;
  switch (m.steps[size_t(s)].kind) {
    case StepKind::embed: w.compute_flops = double(rows) * 100.0; break;
    case StepKind::layer: w.compute_flops = double(rows) * (1000.0 + double(ctx)); break;
    default: w.compute_flops = 1e5; break;
  }
  return w;
}

PrefillBudgets ample() {
  PrefillBudgets b;
  b.device_bytes = 4096 * kMiB;
  b.pinned_bytes = 4096 * kMiB;
  b.ram_bytes = 8192 * kMiB;
  return b;
}

bool same_shape(const HandPlanShape& a, const HandPlanShape& b) {
  return a.rows == b.rows && a.order == b.order && a.sub_rows == b.sub_rows && a.pass_rows == b.pass_rows;
}

struct Built {
  ManifestPhase phase = ManifestPhase::prefill;
  int rows = 0;
  int pass_rows = 0;
  int64_t pos = 0;
  int64_t ctx = 0;
  ManifestOrder order = ManifestOrder::pass_by_pass;
  int sub = 0;
};

// One request and the manifests plan() builds for it.
struct Rig {
  HardwareSpeeds hw = test_speeds();
  std::vector<Built> built;
  PlanRequest req;

  Rig(int64_t pos, int rows) {
    req.speeds = &hw;
    req.build_manifest = [this](const ManifestRequest& mr) {
      built.push_back(Built{mr.phase, mr.rows, mr.pass_rows, mr.pos_begin, mr.context, mr.order, mr.sub_rows});
      return model_manifest(mr);
    };
    req.estimate_step_work = work;
    req.state.budgets = ample();
    req.state.max_prefill_rows = 2048;
    req.state.min_shape_rows = 512;
    req.work.rows = rows;
    req.work.pos_begin = pos;
    req.work.max_ctx = kMaxCtx;
    req.work.session_id = kSession;
  }
  Rig(const Rig&) = delete;
  Rig& operator=(const Rig&) = delete;

  int prefill_builds(int rows, int pass_rows, int64_t pos) const {
    return int(std::count_if(built.begin(), built.end(), [&](const Built& b) {
      return b.phase == ManifestPhase::prefill && b.rows == rows && b.pass_rows == pass_rows && b.pos == pos;
    }));
  }
};

PrefillPassInputs inputs_of(const PlanRequest& req) {
  if (req.work.prefill_passes) return *req.work.prefill_passes;
  PrefillPassInputs in;
  in.begin = std::max<int64_t>(req.work.pos_begin, 0);
  in.end = in.begin + req.work.rows;
  return in;
}

std::optional<PrefillPassSplit> split_of(const PlanRequest& req, const HandPlanShape& shape) {
  PrefillPassSplit s;
  std::string err;
  // plan()'s contract: no seq_limits reader, PrefillPassLimits{} where a pass needs limits the inputs did not freeze.
  const PrefillPassLimitsReader unfrozen = [] { return PrefillPassLimits{}; };
  if (PrefillPassSplit::make(inputs_of(req), shape, unfrozen, &s, &err) != PrefillSplitStatus::ok) {
    std::printf("  split refused: %s\n", err.c_str());
    return std::nullopt;
  }
  return s;
}

std::vector<PrefillPass> passes_of(const PrefillPassSplit& s) {
  std::vector<PrefillPass> out;
  PrefillPassCursor c = s.start();
  PrefillPass p;
  while (s.next(&c, &p)) out.push_back(p);
  return out;
}

// A pass's manifest as the bind builds it: the first pass, unless narrowed, is bound with the whole work (the plan's
// order and sub-batch, context to the work's end: UnifiedExecutionLoop::prepare_step, PlanAllocator's request), any
// other as its own work (prefill_pass_shape + prepare_with_plan: its own shape, context to its own end).
ManifestRequest bind_request(const PlanRequest& req, const HandPlanShape& shape, const PrefillPass& p) {
  const int64_t work_end = std::max<int64_t>(req.work.pos_begin, 0) + req.work.rows;
  const bool whole_first = p.index == 0 && !p.narrowed;
  ManifestRequest mr;
  mr.phase = ManifestPhase::prefill;
  mr.rows = p.rows;
  mr.pass_rows = p.rows;
  mr.pos_begin = p.pos;
  mr.order = whole_first ? shape.order : p.order;
  mr.sub_rows = whole_first ? ((shape.order == ManifestOrder::layer_by_layer && shape.sub_rows > 0 &&
                                shape.sub_rows < p.rows)
                                   ? shape.sub_rows
                                   : 0)
                            : p.sub_rows;
  mr.context = std::max<int64_t>(req.work.max_ctx, whole_first ? work_end : p.end());
  mr.session_id = req.work.session_id;
  return mr;
}

// What PlanAllocator::prepare projects each pass from.
WalkSource allocator_source(const UnifiedPlan& p, uint32_t mask) {
  WalkSource s;
  s.phase = p.phase;
  s.walk_plan = &p.walk_plan;
  s.manifest = p.manifest.get();
  s.layout_hash = p.layout_hash;
  s.shape = p.shape;
  s.hashed_classes_mask = mask;
  s.kv_indexed = p.kv_indexed;
  s.resident_keys = &p.resident_keys;
  s.host_read_keys = &p.host_read_keys;
  s.host_compute_keys = &p.host_compute_keys;
  s.off_gpu_keys = &p.off_gpu_keys;
  s.hand_plan = p.manual_origin ? &p.hand_plan : nullptr;
  return s;
}

bool weight_kind(ObjectKind k) {
  return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
         k == ObjectKind::head_weights || k == ObjectKind::drafter_weights;
}

// An independent quote of plan `p` over the passes of `req`'s work: the split of p's shape, each pass manifest built
// here at the bind's request, the request's budgets and host-tier facts, decode layout (solved by another planner) as the
// decode layout resumed, and every weight's source unknown (the request binds no layout).
struct Reference {
  UnifiedPlan decode_plan;
  PrefillPassSplit split;
  std::vector<PrefillPass> passes;
  std::vector<std::shared_ptr<const ResourceManifest>> manifests;
  PrefillQuote quote;
  bool ok = false;
};

Reference reference_quote(const PlanRequest& req0, const UnifiedPlan& p) {
  Reference r;
  PlanRequest req = req0;
  req.build_manifest = model_manifest;
  UnifiedPlanner other;
  r.decode_plan = other.solve_decode_layout(req, req.work.post_ctx());
  if (!r.decode_plan.ok) {
    std::printf("  reference decode layout: %s\n", r.decode_plan.error.c_str());
    return r;
  }
  const std::optional<PrefillPassSplit> s = split_of(req, p.shape);
  if (!s) return r;
  r.split = *s;
  r.passes = passes_of(r.split);
  for (const PrefillPass& pp : r.passes) {
    r.manifests.push_back(std::make_shared<const ResourceManifest>(model_manifest(bind_request(req, p.shape, pp))));
  }
  PrefillPricingInputs in;
  in.split = &r.split;
  in.pass_manifest = [&](const PrefillPass& pp) { return r.manifests[size_t(pp.index)]; };
  in.speeds = req.speeds;
  in.estimate_step_work = work;
  in.contract.phase = 0;
  in.contract.active_classes_mask = req.state.active_classes_mask;
  in.contract.vmm = req.state.vmm_cost;
  in.contract.held_granule_bytes = req.state.held_granule_bytes;
  in.contract.include_lent_in_arena = req.state.include_lent_in_arena;
  if (req.budget_for_shape) {
    in.budget_for_shape = req.budget_for_shape;
  } else {
    in.budgets = req.state.budgets;
  }
  in.facts.session_pinned_keys = &req0.state.session_pinned_keys;
  in.facts.other_phase_off_gpu_keys = &req0.state.other_phase_off_gpu_keys;
  in.facts.fixed = req.state.host_tiers_fixed;
  in.facts.fixed_pageable_keys = &req0.state.fixed_host_pageable_keys;
  if (!r.decode_plan.resident_keys.empty()) in.decode_resident_keys = &r.decode_plan.resident_keys;
  in.decode_held_peak_bytes = r.decode_plan.held_peak_bytes;
  in.move_in_source = [](const ResourceManifest& m) {
    std::vector<uint8_t> codes(m.objects.size(), kMoveInNoDeviceCopy);
    for (const ResourceObject& o : m.objects) {
      if (weight_kind(o.kind)) codes[size_t(o.id)] = kMoveInUnknown;
    }
    return codes;
  };
  const PrefillPricing pricing(in);
  if (!pricing.ok()) {
    std::printf("  reference pricing: %s\n", pricing.error().c_str());
    return r;
  }
  r.quote = pricing.quote(allocator_source(p, req.state.active_classes_mask));
  r.ok = true;
  return r;
}

// The plan's price is the reference quote's, field for field.
void check_priced_like(const UnifiedPlan& p, const Reference& r, const char* what) {
  const std::string w = what;
  check(r.ok && r.quote.feasible, w + ": the reference quote is feasible");
  if (!r.ok || !r.quote.feasible) {
    if (r.ok) std::printf("  reference: %s\n", r.quote.error.c_str());
    return;
  }
  check(near(p.total_cost_ms, r.quote.keys.total_ms), w + ": total = the quote's (move-in + passes + return home)");
  check(near(p.exec_ms, r.quote.pass_ms), w + ": exec = every pass's makespan, summed");
  check(near(p.move_in_ms, r.quote.move_in.ms) && near(p.move_in.ms, r.quote.move_in.ms), w + ": move-in once");
  check(near(p.move_to_decode_ms, r.quote.home_ms()), w + ": the return home once");
  if (!near(p.total_cost_ms, r.quote.keys.total_ms)) {
    std::printf("  %s: plan total %.9f exec %.9f in %.9f home %.9f; quote %.9f pass %.9f in %.9f home %.9f\n", what,
                p.total_cost_ms, p.exec_ms, p.move_in_ms, p.move_to_decode_ms, r.quote.keys.total_ms, r.quote.pass_ms,
                r.quote.move_in.ms, r.quote.home_ms());
  }
}

// Passes are fenced: the quote's times add up over its passes, its peaks are the largest pass's.
void check_fenced(const Reference& r, const char* what) {
  const std::string w = what;
  if (!r.ok || !r.quote.feasible) return;
  double sum = 0.0;
  uint64_t dev = 0;
  uint64_t pinned = 0;
  for (const PrefillPassPrice& pp : r.quote.passes) {
    sum += pp.pass_ms;
    dev = std::max(dev, pp.device_need_bytes);
    pinned = std::max(pinned, pp.pinned_peak_bytes);
  }
  check(r.quote.passes.size() == r.passes.size(), w + ": one price a pass");
  check(near(r.quote.pass_ms, sum), w + ": pass times add up");
  check(r.quote.device_need_bytes == dev && r.quote.pinned_peak_bytes == pinned, w + ": peaks are the largest pass's");
}

// A continuation (4096 rows done) of 5000 rows with a checkpoint cut after 1500: every pass at its absolute position,
// the cut honored, the tail narrower than the planned pass.
void test_continuation_with_cut_and_tail() {
  Rig rig(4096, 5000);
  PrefillPassInputs in;
  in.begin = 4096;
  in.end = 9096;
  in.limits = PrefillPassLimits{INT32_MAX, INT32_MAX};
  check(in.add_cut(4096 + 1500), "the cut is accepted");
  rig.req.work.prefill_passes = in;
  UnifiedPlanner planner;
  const UnifiedPlan p = planner.plan(rig.req);
  check(p.ok, "the continuation plans");
  if (!p.ok) {
    std::printf("  plan: %s\n", p.error.c_str());
    return;
  }
  const Reference r = reference_quote(rig.req, p);
  check(r.passes.size() >= 2, "the cut ends a pass");
  if (r.passes.empty()) return;
  check(r.passes.front().pos == 4096 && r.passes.back().end() == 9096, "the passes cover [4096, 9096)");
  bool contiguous = true;
  bool cut_is_an_end = false;
  for (size_t k = 0; k < r.passes.size(); ++k) {
    if (k > 0 && r.passes[k].pos != r.passes[k - 1].end()) contiguous = false;
    if (r.passes[k].end() == 4096 + 1500) cut_is_an_end = true;
  }
  check(contiguous, "the passes are contiguous");
  check(cut_is_an_end, "a pass ends at the cut");
  check(r.passes.back().rows < r.split.planned_pass(), "the tail is narrower than the planned pass");
  check_fenced(r, "continuation");
  check_priced_like(p, r, "continuation");
  // The plan is the solve's own (never the first pass's projection or a synthesized walk of several passes).
  if (p.manifest) {
    check(p.walk_result.steps.size() == p.manifest->steps.size(), "the plan's walk is over its own manifest");
    check(p.manifest_req.pos_begin == 4096, "the plan's manifest is at the work's start");
    check(p.manifest->steps.front().rows == r.split.planned_pass(),
          "the plan's manifest has the planned pass's rows, not the first pass's");
  }
  check(p.shape.rows == 5000, "the plan's shape covers the whole work");

  // The same work under a manual 2048-row pass: 1500 (to the cut), 2048, then a 1452-row tail.
  HandPlan hp;
  hp.shape = HandPlanShape{5000, ManifestOrder::pass_by_pass, 0, 2048};
  hp.default_keep = Keep::resident;
  rig.req.hand_plan_override = &hp;
  const UnifiedPlan m = planner.plan(rig.req);
  check(m.ok, "the manual continuation plans");
  if (!m.ok) {
    std::printf("  manual: %s\n", m.error.c_str());
    return;
  }
  const Reference rm = reference_quote(rig.req, m);
  check(rm.passes.size() == 3 && rm.passes[0].rows == 1500 && rm.passes[1].rows == 2048 && rm.passes[2].rows == 1452,
        "1500 + 2048 + 1452");
  check(rm.passes.size() == 3 && rm.passes[0].narrowed && rm.passes[2].pos == 4096 + 3548,
        "the first pass narrowed at the cut, the tail at its absolute position");
  check_fenced(rm, "manual continuation");
  check_priced_like(m, rm, "manual continuation");
  check(m.manifest && m.manifest_req.pos_begin == 4096 && m.manifest_req.rows == 2048,
        "a manual plan carries its manifest and request");
  check(m.walk_arena_mask == 0, "its walk (not under the pass contract) is never reused by a bind");
}

// A plain request (no split inputs): its rows from its start, split by the shape alone.
void test_plain_request_split_by_shape() {
  Rig rig(1000, 5000);
  UnifiedPlanner planner;
  const UnifiedPlan p = planner.plan(rig.req);
  check(p.ok, "the plain request plans");
  if (!p.ok) {
    std::printf("  plan: %s\n", p.error.c_str());
    return;
  }
  const Reference r = reference_quote(rig.req, p);
  const int planned = r.split.planned_pass();
  check(planned > 0 && int(r.passes.size()) == (5000 + planned - 1) / planned, "ceil(rows / planned pass) passes");
  check(!r.passes.empty() && r.passes.front().pos == 1000 && r.passes.back().end() == 6000, "from 1000 to 6000");
  check_fenced(r, "plain");
  check_priced_like(p, r, "plain");
}

HandPlan resident_plan(int rows, int pass_rows) {
  HandPlan hp;
  hp.shape = HandPlanShape{rows, ManifestOrder::pass_by_pass, 0, pass_rows};
  hp.default_keep = Keep::resident;
  return hp;
}

bool runs_pass_of_rows(const PlanRequest& req, const UnifiedPlan& p, int rows) {
  const std::optional<PrefillPassSplit> s = split_of(req, p.shape);
  if (!s) return true;
  for (const PrefillPass& pp : passes_of(*s)) {
    if (pp.rows == rows) return true;
  }
  return false;
}

// 3000 rows under a 2048-row pass run 2048 + 952: the second pass's shape alone is over its budget (or has none).
void test_second_pass_refusal() {
  for (const bool nullopt_budget : {false, true}) {
    const std::string tag = nullopt_budget ? " (no budget)" : " (over budget)";
    Rig rig(0, 3000);
    rig.req.budget_for_shape = [nullopt_budget](const HandPlanShape& sh) -> std::optional<PrefillBudgets> {
      if (sh.rows != 952) return ample();
      if (nullopt_budget) return std::nullopt;
      PrefillBudgets tiny = ample();
      tiny.device_bytes = kMiB;
      return tiny;
    };
    UnifiedPlanner planner;
    {
      const HandPlan hp = resident_plan(3000, 2048);
      rig.req.hand_plan_override = &hp;
      const UnifiedPlan m = planner.plan(rig.req);
      check(!m.ok, "a manual plan whose second pass does not fit is refused" + tag);
      check(m.error.find("does not fit its passes") != std::string::npos, "the refusal names its passes" + tag);
      if (!nullopt_budget) check(m.error.find("pass 1") != std::string::npos, "the refusal names pass 1" + tag);
    }
    {
      // The plan file's rows are not the work's: priced over the work's 3000 rows (2048 + 952), still refused.
      const HandPlan hp = resident_plan(8192, 2048);
      rig.req.hand_plan_override = &hp;
      const UnifiedPlan m = planner.plan(rig.req);
      check(!m.ok, "a manual plan of other rows is priced over the work's rows" + tag);
    }
    {
      // 1000-row passes never run 952 rows: the same rules fit and are priced over three passes.
      const HandPlan hp = resident_plan(3000, 1000);
      rig.req.hand_plan_override = &hp;
      const UnifiedPlan m = planner.plan(rig.req);
      check(m.ok, "a manual plan whose passes fit plans" + tag);
      if (m.ok) {
        const Reference r = reference_quote(rig.req, m);
        check(r.passes.size() == 3, "three 1000-row passes" + tag);
        check_priced_like(m, r, ("manual 1000" + tag).c_str());
      } else {
        std::printf("  manual 1000: %s\n", m.error.c_str());
      }
    }
    rig.req.hand_plan_override = nullptr;
    const UnifiedPlan a = planner.plan(rig.req);
    check(a.ok, "the automatic plan finds passes that fit" + tag);
    if (a.ok) {
      check(!runs_pass_of_rows(rig.req, a, 952), "no automatic plan runs the refused pass" + tag);
      check_priced_like(a, reference_quote(rig.req, a), ("auto" + tag).c_str());
    } else {
      std::printf("  auto: %s\n", a.error.c_str());
    }
  }
}

// A budget callback refusing every pass shape: no entry falls back to the static budgets or a one-walk price.
void test_refused_pass_shapes_never_fall_back() {
  Rig rig(0, 3000);
  rig.req.budget_for_shape = [](const HandPlanShape& sh) -> std::optional<PrefillBudgets> {
    if (sh.rows > 1 && sh.pass_rows == sh.rows) return std::nullopt;  // a pass's own shape (prefill_pass_shape)
    return ample();
  };
  UnifiedPlanner planner;
  const UnifiedPlan a = planner.plan(rig.req);
  check(!a.ok, "no automatic entry is priced without its passes' budgets");
  const HandPlan hp = resident_plan(3000, 2048);
  rig.req.hand_plan_override = &hp;
  const UnifiedPlan m = planner.plan(rig.req);
  check(!m.ok, "no manual plan is priced without its passes' budgets");
}

// A manual plan stating, object by object, the decisions a solved plan took.
HandPlan rules_of(const UnifiedPlan& a) {
  HandPlan hp;
  hp.shape = a.shape;
  hp.pull_ahead = a.walk_plan.pull_ahead;
  hp.stage_ahead = a.walk_plan.stage_ahead;
  hp.default_keep = Keep::streamed;
  const WalkPlan& wp = a.walk_plan;
  for (const ResourceObject& o : a.manifest->objects) {
    const size_t id = size_t(o.id);
    HandPlanRule rule;
    rule.kind = o.kind;
    rule.keep = wp.keep[id];
    if (o.owner.kind == OwnerKind::layer) {
      rule.has_layers = true;
      rule.layers = {o.owner.index};
    } else if (o.owner.kind == OwnerKind::visit) {
      rule.has_visits = true;
      rule.visits = {o.owner.index};
    }
    if (o.kind == ObjectKind::expert_group) {
      rule.has_parts = true;
      rule.parts = {o.part};
    }
    if (id < wp.hold_between_uses.size()) {
      rule.has_hold_between_uses = true;
      rule.hold_between_uses = wp.hold_between_uses[id];
    }
    if (id < wp.host_pageable.size()) {
      rule.has_host = true;
      rule.host = wp.host_pageable[id] ? HostTier::pageable : HostTier::pinned;
    }
    if (id < wp.ownership.size()) {
      rule.has_ownership = true;
      rule.ownership = wp.ownership[id];
    }
    hp.rules.push_back(std::move(rule));
  }
  return hp;
}

// The same decisions through the solver and through a manual plan: one price.
void test_manual_and_solved_same_decisions_same_price() {
  Rig rig(2048, 3000);
  rig.req.candidate_shapes = {HandPlanShape{3000, ManifestOrder::pass_by_pass, 0, 1024}};
  UnifiedPlanner planner;
  const UnifiedPlan a = planner.plan(rig.req);
  check(a.ok && a.manifest != nullptr, "the solver plans the one shape");
  if (!a.ok || !a.manifest) {
    std::printf("  solver: %s\n", a.error.c_str());
    return;
  }
  const HandPlan hp = rules_of(a);
  rig.req.candidate_shapes.clear();
  const UnifiedPlan automatic = planner.plan(rig.req);
  check(automatic.ok && !automatic.cache_hit, "a constrained preview cannot seed the automatic plan cache");
  rig.req.hand_plan_override = &hp;
  const UnifiedPlan m = planner.plan(rig.req);
  check(m.ok, "the manual plan of the solved decisions plans");
  if (!m.ok) {
    std::printf("  manual: %s\n", m.error.c_str());
    return;
  }
  check(!a.manual_origin && m.manual_origin, "the solver's plan is automatic, the hand entry's is manual (explicit origin)");
  check(allocator_source(a, ~0u).hand_plan == nullptr && allocator_source(m, ~0u).hand_plan == &m.hand_plan,
        "the bind source follows the origin, never the hand_plan content");
  {
    // An all-default manual plan (no rules, the streamed default) is still manual: origin, not content.
    Rig bare_rig(0, 3000);
    HandPlan bare_hp;
    bare_hp.shape = HandPlanShape{3000, ManifestOrder::pass_by_pass, 0, 1024};
    bare_rig.req.hand_plan_override = &bare_hp;
    UnifiedPlanner bare_planner;
    const UnifiedPlan bare = bare_planner.plan(bare_rig.req);
    check(bare.ok && bare.manual_origin, "an all-default manual plan is still manual");
    if (bare.ok) {
      check(allocator_source(bare, ~0u).hand_plan == &bare.hand_plan, "its rules reach the projection despite being empty");
    } else {
      std::printf("  all-default manual: %s\n", bare.error.c_str());
    }
  }
  const Reference ra = reference_quote(rig.req, a);
  check(ra.passes.size() == 3, "1024 + 1024 + 952");
  // Precondition: every pass binds the same walk plan from either (else the prices may differ for a reason).
  const HostTierFacts facts{};
  bool same = !ra.manifests.empty();
  for (size_t k = 0; k < ra.manifests.size(); ++k) {
    const PassProjection pa = project_pass_walk_plan(allocator_source(a, ~0u), *ra.manifests[k], false, facts);
    const PassProjection pm = project_pass_walk_plan(allocator_source(m, ~0u), *ra.manifests[k], false, facts);
    if (!pa.ok || !pm.ok || !same_walk_plan(pa.wp, pm.wp)) {
      same = false;
      std::printf("  pass %zu: solved %s / manual %s, same %d\n", k, pa.ok ? "ok" : pa.error.c_str(),
                  pm.ok ? "ok" : pm.error.c_str(), int(pa.ok && pm.ok && same_walk_plan(pa.wp, pm.wp)));
    }
  }
  check(same, "every pass binds the same walk plan from the solved and the manual plan");
  check(near(m.total_cost_ms, a.total_cost_ms), "same decisions, same total");
  check(near(m.exec_ms, a.exec_ms) && near(m.move_in_ms, a.move_in_ms) && near(m.move_to_decode_ms, a.move_to_decode_ms),
        "same decisions, same passes, move-in and return home");
  check_priced_like(a, ra, "solved");
  check_priced_like(m, reference_quote(rig.req, m), "manual");
}

// One pass: priced on the manifest its entry built.
void test_single_pass_reuses_the_entry_manifest() {
  {
    Rig rig(0, 1500);
    const HandPlan hp = resident_plan(1500, 0);
    rig.req.hand_plan_override = &hp;
    UnifiedPlanner planner;
    const UnifiedPlan m = planner.plan(rig.req);
    check(m.ok, "the one-pass manual plan plans");
    check(rig.prefill_builds(1500, 1500, 0) == 1, "its manifest is built once (the pass prices on it)");
    if (m.ok) {
      const Reference r = reference_quote(rig.req, m);
      check(r.passes.size() == 1, "one pass");
      check_priced_like(m, r, "one-pass manual");
    }
  }
  {
    // The plan file's 4096 rows name a whole-work pass: still one pass of the work's 1500 rows.
    Rig rig(0, 1500);
    const HandPlan hp = resident_plan(4096, 0);
    rig.req.hand_plan_override = &hp;
    UnifiedPlanner planner;
    const UnifiedPlan m = planner.plan(rig.req);
    check(m.ok && m.shape.rows == 1500, "a wider plan file prices the work's rows");
    check(rig.prefill_builds(1500, 1500, 0) == 1, "built once");
  }
  {
    Rig rig(0, 1500);
    rig.req.candidate_shapes = {HandPlanShape{1500, ManifestOrder::pass_by_pass, 0, 0}};
    UnifiedPlanner planner;
    const UnifiedPlan a = planner.plan(rig.req);
    check(a.ok, "the one-pass solve plans");
    // At most the stay entry's build and the solver's: the pricing of either builds no copy.
    check(rig.prefill_builds(1500, 1500, 0) <= 2, "the pricing builds no copy of the entries' manifest");
    if (a.ok) {
      check_priced_like(a, reference_quote(rig.req, a), "one-pass solve");
      if (a.manifest) check(a.walk_result.steps.size() == a.manifest->steps.size(), "the winner keeps its own walk");
    }
  }
}

// The wide cache: the host-tier facts are part of what a hit must match.
void test_wide_cache_keys_host_facts() {
  Rig rig(0, 3000);
  UnifiedPlanner planner;
  const UnifiedPlan p1 = planner.plan(rig.req);
  check(p1.ok && !p1.cache_hit, "the first plan solves");
  const UnifiedPlan p2 = planner.plan(rig.req);
  check(p2.ok && p2.cache_hit && planner.wide_cache_hits() == 1, "the same request hits");
  const uint64_t embed_key =
      model_manifest(ManifestRequest{}).objects.front().key;  // any weight's stable key (the embed's)
  rig.req.state.session_pinned_keys.insert(embed_key);
  const UnifiedPlan p3 = planner.plan(rig.req);
  check(p3.ok && !p3.cache_hit && planner.wide_cache_hits() == 1, "new session-pinned keys miss");
  const UnifiedPlan p4 = planner.plan(rig.req);
  check(p4.ok && p4.cache_hit && planner.wide_cache_hits() == 2, "the same facts hit again");
  rig.req.state.other_phase_off_gpu_keys.insert(embed_key);
  const UnifiedPlan p5 = planner.plan(rig.req);
  check(p5.ok && !p5.cache_hit && planner.wide_cache_hits() == 2, "new other-phase off-GPU keys miss");
  if (p5.ok) check_priced_like(p5, reference_quote(rig.req, p5), "under host-tier facts");
}

// The wide cache: a hit checks every pass shape's budget, not the first pass's alone.
void test_wide_cache_checks_every_pass() {
  Rig rig(0, 3000);
  PrefillPassInputs in;
  in.begin = 0;
  in.end = 3000;
  in.limits = PrefillPassLimits{INT32_MAX, INT32_MAX};
  check(in.add_cut(1000), "the cut is accepted");
  rig.req.work.prefill_passes = in;
  std::optional<HandPlanShape> squeezed;
  rig.req.budget_for_shape = [&squeezed](const HandPlanShape& sh) -> std::optional<PrefillBudgets> {
    PrefillBudgets b = ample();
    if (squeezed && same_shape(sh, *squeezed)) b.device_bytes = kMiB;
    return b;
  };
  UnifiedPlanner planner;
  const UnifiedPlan p1 = planner.plan(rig.req);
  check(p1.ok, "the cut prompt plans");
  if (!p1.ok) {
    std::printf("  plan: %s\n", p1.error.c_str());
    return;
  }
  const UnifiedPlan p2 = planner.plan(rig.req);
  check(p2.cache_hit && planner.wide_cache_hits() == 1, "the same request hits");
  const std::optional<PrefillPassSplit> s = split_of(rig.req, p1.shape);
  if (!s) return;
  const std::vector<PrefillPass> passes = passes_of(*s);
  const HandPlanShape first = prefill_pass_shape(passes.front());
  const HandPlanShape last = prefill_pass_shape(passes.back());
  check(passes.size() >= 2 && !same_shape(first, last), "the last pass has a shape of its own");
  check(!same_shape(last, p1.shape), "the plan's own shape is not the last pass's");
  squeezed = last;  // the plan's shape and the first pass's keep their budgets
  const UnifiedPlan p3 = planner.plan(rig.req);
  check(!p3.cache_hit && planner.wide_cache_hits() == 1, "a later pass over its live budget misses");
  if (p3.ok) {
    bool runs_squeezed = false;
    if (const std::optional<PrefillPassSplit> s3 = split_of(rig.req, p3.shape)) {
      for (const PrefillPass& pp : passes_of(*s3)) runs_squeezed = runs_squeezed || same_shape(prefill_pass_shape(pp), last);
    }
    check(!runs_squeezed, "the re-solve runs no pass of the squeezed shape");
  }
}

// seq_limits: plan() has no reader.  A split needing limits nobody froze is priced as PrefillPassLimits{} and never
// cached (the bind reads the live ones); the same limits frozen give the same price and are cached.
void test_unfrozen_limits_priced_not_cached() {
  Rig rig(0, 3000);
  PrefillPassInputs in;
  in.begin = 0;
  in.end = 3000;
  in.base_chunk = 256;  // a pass wider than 256 rows needs seq_limits
  rig.req.work.prefill_passes = in;
  UnifiedPlanner planner;
  const UnifiedPlan l0 = planner.plan(rig.req);
  check(l0.ok && !l0.cache_hit, "unfrozen limits plan");
  if (!l0.ok) {
    std::printf("  plan: %s\n", l0.error.c_str());
    return;
  }
  PrefillPassSplit strict;
  std::string err;
  const bool needs = PrefillPassSplit::make(in, l0.shape, PrefillPassLimitsReader{}, &strict, &err) ==
                     PrefillSplitStatus::needs_limits;
  check(needs, "its split needs seq_limits");
  const UnifiedPlan l1 = planner.plan(rig.req);
  check(l1.ok && !l1.cache_hit && planner.wide_cache_hits() == 0, "a split read live is never served from the cache");
  check_priced_like(l0, reference_quote(rig.req, l0), "unfrozen limits");

  rig.req.work.prefill_passes->limits = PrefillPassLimits{};
  const UnifiedPlan f0 = planner.plan(rig.req);
  check(f0.ok && !f0.cache_hit, "frozen limits solve once");
  const UnifiedPlan f1 = planner.plan(rig.req);
  check(f1.ok && f1.cache_hit && planner.wide_cache_hits() == 1, "frozen limits are cached");
  check(f0.ok && same_shape(f0.shape, l0.shape) && near(f0.total_cost_ms, l0.total_cost_ms),
        "frozen PrefillPassLimits{} price what unfrozen ones were priced as");
  rig.req.work.prefill_passes->limits = PrefillPassLimits{1024, 0};
  const UnifiedPlan c0 = planner.plan(rig.req);
  check(c0.ok && !c0.cache_hit, "other frozen limits miss");
  if (c0.ok) {
    const Reference r = reference_quote(rig.req, c0);
    bool capped = !r.passes.empty();
    for (const PrefillPass& pp : r.passes) {
      const int eff_rows =
          (pp.order == ManifestOrder::layer_by_layer && pp.sub_rows > 0) ? std::min(pp.rows, pp.sub_rows) : pp.rows;
      capped = capped && eff_rows <= std::max(1024, 256);
    }
    check(capped, "every pass (or layer_by_layer sub-batch) within the frozen max_rows");
    check_priced_like(c0, r, "frozen max_rows");
  }
}

// A short prompt stays at decode layout: the plan carries its manifest, request and walk contract, priced like any other.
void test_short_active_layout() {
  Rig rig(0, 2);
  auto& req = rig.req;
  interfaces::ModuleNode tree;
  interfaces::SessionBinding session;
  session.session_id = kSession;
  session.context_cap = kMaxCtx;
  interfaces::BoundModelTree bound{&tree, session};
  req.bound_model = &bound;
  req.reusable_tree_manifest = true;
  UnifiedPlanner planner;
  const auto prev = planner.solve_decode_layout(req, req.work.post_ctx());
  check(prev.ok && prev.manifest, "the initial decode layout fits");
  if (!prev.ok || !prev.manifest) return;
  req.state.active_phase = 1;
  req.state.active_layout_hash = prev.layout_hash;
  req.state.active_kv_indexed = prev.kv_indexed;
  req.state.prev_decode_resident_keys = prev.resident_keys;
  auto owns_kv = [](const UnifiedPlan& p, uint64_t session_id) {
    int states = 0;
    if (!p.ok || !p.manifest || p.manifest_req.session_id != session_id) return false;
    for (const auto& o : p.manifest->objects) {
      if (o.kind != ObjectKind::kv_exact) continue;
      ++states;
      if (o.session_id != session_id ||
          o.key != interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, session_id)) return false;
    }
    return states == 2;
  };
  const auto misses = planner.decode_layout_cache_misses();
  const auto hits = planner.decode_layout_cache_hits();
  const size_t builds = rig.built.size();
  req.work.session_id = ++bound.session.session_id;
  const auto p = planner.plan(req);
  check(owns_kv(p, kSession + 1) && owns_kv(prev, kSession), "short prefill keeps both sessions' KV identities");
  check(planner.decode_layout_cache_misses() == misses && planner.decode_layout_cache_hits() == hits &&
            rig.built.size() == builds + 1 && rig.built.back().phase == ManifestPhase::prefill,
        "a new session can borrow active placement without rebuilding or solving decode");
  UnifiedPlanner fresh;
  auto independent = req;
  independent.reusable_tree_manifest = false;
  independent.build_manifest = model_manifest;
  const auto rebuilt = fresh.plan(independent);
  check(rebuilt.ok && rebuilt.resident_keys == p.resident_keys && rebuilt.walk_plan.keep == p.walk_plan.keep &&
            rebuilt.layout_hash == p.layout_hash && rebuilt.move_to_decode_ms == p.move_to_decode_ms,
        "borrowing a placement preserves the new session's full rebuild and return cost");
  const auto again = planner.plan(req);
  check(again.cache_hit && owns_kv(again, kSession + 1) && again.layout_hash == p.layout_hash &&
            again.resident_keys == p.resident_keys && planner.decode_layout_cache_misses() == misses &&
            rig.built.size() == builds + 1,
        "replaying the same short prefill retains its rebound layout without another decode solve");
  req.work.is_decode_round = true;
  const auto round = planner.plan(req);
  check(owns_kv(round, kSession + 1) && owns_kv(prev, kSession) &&
            planner.decode_layout_cache_misses() == misses + 1,
        "the first actual round solves with current session inputs");
  req.state.active_layout_hash = round.layout_hash;
  req.state.prev_decode_resident_keys = round.resident_keys;
  req.state.active_kv_indexed = round.kv_indexed;
  req.work.is_decode_round = false;
  req.work.pos_begin = bound.session.pos_begin = 4096;
  const auto next = planner.plan(req);
  check(owns_kv(next, kSession + 1) && planner.decode_layout_cache_misses() == misses + 2,
        "crossing the KV bucket invalidates the borrowed placement");
}

void test_noncanonical_session_key_rebuilt() {
  Rig rig(0, 2);
  auto& req = rig.req;
  interfaces::ModuleNode tree;
  interfaces::SessionBinding session;
  session.session_id = kSession;
  session.context_cap = kMaxCtx;
  interfaces::BoundModelTree bound{&tree, session};
  req.bound_model = &bound;
  req.reusable_tree_manifest = true;
  req.build_manifest = [](const ManifestRequest& mr) {
    auto m = model_manifest(mr);
    for (auto& o : m.objects)
      if (o.kind == ObjectKind::kv_exact) o.key ^= 0xf00d;
    return m;
  };
  UnifiedPlanner planner;
  const auto first = planner.solve_decode_layout(req, req.work.post_ctx());
  req.state.active_phase = 1;
  req.state.active_layout_hash = first.layout_hash;
  req.state.active_kv_indexed = first.kv_indexed;
  req.state.prev_decode_resident_keys = first.resident_keys;
  req.work.session_id = ++bound.session.session_id;
  const auto second = planner.plan(req);
  check(first.ok && second.ok && planner.decode_layout_cache_misses() == 2,
        "private keys from a custom builder require a new session solve");
}

void test_stay_carries_manifest() {
  Rig rig(512, 200);
  UnifiedPlanner planner;
  const UnifiedPlan s = planner.plan(rig.req);
  check(s.ok, "the short prompt plans");
  if (!s.ok) {
    std::printf("  plan: %s\n", s.error.c_str());
    return;
  }
  check(s.manifest != nullptr && s.manifest_req.pos_begin == 512 && s.manifest_req.rows == s.shape.pass_rows,
        "the stay plan carries its manifest and request");
  check(s.walk_arena_mask == rig.req.state.active_classes_mask &&
            s.walk_granule_bytes == rig.req.state.held_granule_bytes &&
            s.walk_include_lent == rig.req.state.include_lent_in_arena,
        "and the walk contract its walk was made under");
  check(s.manifest && s.walk_result.steps.size() == s.manifest->steps.size(), "its walk is over its manifest");
  check(!s.manual_origin, "the stay-at-home plan is automatic");
  check_priced_like(s, reference_quote(rig.req, s), "stay");
}

// Evicting a weight frees device memory but consumes pinned memory. The maximum trim
// can fail the latter constraint even when moving only one expert meets both budgets.
void test_stay_trim_pinned_limit() {
  Rig rig(0, 38);
  rig.req.state.decode_budgets = ample();
  // 48 MiB weights + 4 MiB demand-paged active KV (2 visits x 2 MiB granule for 38 tokens) = 52 MiB > 50 MiB,
  // so evicting 1 expert (8 MiB) fits both device (44 MiB <= 50 MiB) and pinned (8 MiB <= 12 MiB) budgets.
  rig.req.state.budgets.device_bytes = 50 * kMiB;
  rig.req.state.budgets.pinned_bytes = 12 * kMiB;
  const auto p = UnifiedPlanner().plan(rig.req);
  check(p.ok, "a small trim fits both device and pinned budgets");
  if (!p.ok) {
    std::printf("  trim: %s\n", p.error.c_str());
    return;
  }
  check(p.held_peak_bytes <= rig.req.state.budgets.device_bytes &&
            p.walk_result.host_peak_bytes <= rig.req.state.budgets.pinned_bytes,
        "the trimmed plan stays within both limits");
  check(p.host_read_keys.size() == 1 && p.walk_result.host_peak_bytes == 8 * kMiB,
        "only one expert moves, even though the largest trim would exceed the pinned budget");

  // When trimmed resident experts have fixed pageable host tiers, stay-at-home demotes them to Keep::streamed
  // and must also switch ownership from single_copy to keep_host_for_streaming so export_hand_plan succeeds.
  // With 4 layers (each 1 dense 4 MiB + 1 pageable expert 8 MiB = 56 MiB total weights + 8 MiB KV = 64 MiB),
  // a 60 MiB device budget trims 3 pageable experts (24 MiB resident -> 16 MiB pull_ahead=1 stream arena = -8 MiB).
  auto make_4l = [](const ManifestRequest& mr) {
    const int rows = std::max(1, mr.pass_rows > 0 ? mr.pass_rows : mr.rows);
    const int64_t ctx = std::max<int64_t>(1, mr.context > 0 ? mr.context : rows);
    ResourceManifest m;
    auto add = [&](const char* name, ObjectKind kind, interfaces::ObjectOwner owner, uint64_t bytes, int part = 0) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = owner;
      o.part = part;
      o.scope = interfaces::default_object_scope(kind);
      o.session_id = o.scope == interfaces::ObjectScope::session ? mr.session_id : 0;
      o.bytes = bytes;
      o.persistent = kind == ObjectKind::kv_exact;
      if (kind == ObjectKind::expert_group) {
        o.expert_first = uint32_t(part);
        o.expert_count = 1;
      }
      return m.add_object(std::move(o));
    };
    const int emb = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 4 * kMiB);
    int dn[4], ex[4], kv[4];
    for (int l = 0; l < 4; ++l) {
      dn[l] = add("dense", ObjectKind::dense_weights, {OwnerKind::layer, l}, 4 * kMiB);
      ex[l] = add("exp", ObjectKind::expert_group, {OwnerKind::layer, l}, 8 * kMiB, 0);
      kv[l] = add("kv", ObjectKind::kv_exact, {OwnerKind::visit, l}, uint64_t(ctx) * kKvRow);
    }
    const int hd = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 4 * kMiB);
    ResourceStep se;
    se.kind = StepKind::embed;
    se.name = "embed";
    se.rows = rows;
    se.phase = mr.phase;
    se.uses.push_back(StepUse{emb, 0, 4 * kMiB, Access::read});
    m.steps.push_back(se);
    for (int l = 0; l < 4; ++l) {
      ResourceStep sl;
      sl.kind = StepKind::layer;
      sl.name = "L" + std::to_string(l);
      sl.visit = l;
      sl.physical_layer = l;
      sl.rows = rows;
      sl.phase = mr.phase;
      sl.uses.push_back(StepUse{dn[l], 0, 4 * kMiB, Access::read});
      sl.uses.push_back(StepUse{ex[l], 0, 8 * kMiB, Access::read});
      sl.uses.push_back(StepUse{kv[l], 0, uint64_t(rows) * kKvRow, Access::write, uint64_t(rows) * kKvRow});
      m.steps.push_back(sl);
    }
    ResourceStep sh;
    sh.kind = StepKind::head;
    sh.name = "head";
    sh.rows = 1;
    sh.phase = mr.phase;
    sh.uses.push_back(StepUse{hd, 0, 4 * kMiB, Access::read});
    m.steps.push_back(sh);
    return m;
  };
  PlanRequest pg_req;
  HardwareSpeeds pg_speeds = test_speeds();
  pg_req.speeds = &pg_speeds;
  pg_req.work.rows = 38;
  pg_req.work.max_ctx = 1024;
  pg_req.work.expert_group_size = 1;
  pg_req.build_manifest = make_4l;
  pg_req.estimate_step_work = work;
  pg_req.state.decode_budgets = ample();
  pg_req.state.budgets = ample();
  pg_req.state.budgets.device_bytes = 60 * kMiB;  // 56 MiB weights + 8 MiB KV = 64 MiB -> must trim 3 pageable experts
  pg_req.state.budgets.pinned_bytes = 64 * kMiB;
  pg_req.state.host_tiers_fixed = true;
  const ResourceManifest probe4 = make_4l(ManifestRequest{});
  for (const ResourceObject& o : probe4.objects) {
    if (o.kind == ObjectKind::expert_group) pg_req.state.fixed_host_pageable_keys.insert(o.key);
    else if (o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::embed_weights ||
             o.kind == ObjectKind::head_weights)
      pg_req.state.session_resident_keys.insert(o.key);
  }
  const auto pg = UnifiedPlanner().plan(pg_req);
  check(pg.ok && pg.manifest != nullptr, "pageable stay-trim plans cleanly: " + pg.error);
  if (pg.ok && pg.manifest) {
    bool saw_streamed_exp = false, bad_ownership = false;
    for (const ResourceObject& o : pg.manifest->objects) {
      if (o.kind != ObjectKind::expert_group) continue;
      const size_t id = size_t(o.id);
      if (pg.walk_plan.keep[id] == Keep::streamed) {
        saw_streamed_exp = true;
        if (id < pg.walk_plan.ownership.size() && pg.walk_plan.ownership[id] == OwnershipPolicy::single_copy)
          bad_ownership = true;
      }
    }
    check(saw_streamed_exp && !bad_ownership,
          "pageable stay-trimmed expert is Keep::streamed with keep_host_for_streaming ownership");
    HandPlan exp_hp;
    std::string exp_json, exp_err;
    check(export_hand_plan(*pg.manifest, pg.walk_plan, pg.shape, "pg-trim", "toy", "trim test", &exp_hp, &exp_json,
                           &exp_err),
          "pageable stay-trimmed plan exports cleanly via export_hand_plan: " + exp_err);
  }
}

// A manual plan whose rules state ownership carries its manifest: the bind (and its quote) still complete moves_off of
// a resident another phase moves off the device, by key, on every pass manifest.
void test_manual_moves_off_with_manifest() {
  Rig rig(0, 3000);
  const ResourceManifest probe = model_manifest(ManifestRequest{});
  uint64_t exp_key = 0;
  for (const ResourceObject& o : probe.objects) {
    if (o.kind == ObjectKind::expert_group && exp_key == 0) exp_key = o.key;
  }
  rig.req.state.other_phase_off_gpu_keys.insert(exp_key);
  HandPlan hp = resident_plan(3000, 1024);
  HandPlanRule own;
  own.kind = ObjectKind::expert_group;
  own.keep = Keep::resident;
  own.has_ownership = true;
  own.ownership = OwnershipPolicy::keep_host_for_streaming;
  hp.rules.push_back(own);
  rig.req.hand_plan_override = &hp;
  UnifiedPlanner planner;
  const UnifiedPlan m = planner.plan(rig.req);
  check(m.ok && m.manifest != nullptr, "the manual plan plans and carries its manifest");
  if (!m.ok || !m.manifest) {
    std::printf("  manual: %s\n", m.error.c_str());
    return;
  }
  const Reference r = reference_quote(rig.req, m);
  HostTierFacts facts;
  facts.other_phase_off_gpu_keys = &rig.req.state.other_phase_off_gpu_keys;
  bool completed = !r.manifests.empty();
  bool rules_needed = false;
  for (const std::shared_ptr<const ResourceManifest>& pm : r.manifests) {
    const PassProjection with = project_pass_walk_plan(allocator_source(m, ~0u), *pm, false, facts);
    WalkSource bare = allocator_source(m, ~0u);
    bare.hand_plan = nullptr;
    const PassProjection without = project_pass_walk_plan(bare, *pm, false, facts);
    for (const ResourceObject& o : pm->objects) {
      if (o.key != exp_key) continue;
      const size_t id = size_t(o.id);
      const bool set = with.ok && id < with.wp.moves_off_device_in_other_phase.size() &&
                       with.wp.moves_off_device_in_other_phase[id] != 0;
      completed = completed && set;
      const bool set_bare = without.ok && id < without.wp.moves_off_device_in_other_phase.size() &&
                            without.wp.moves_off_device_in_other_phase[id] != 0;
      rules_needed = rules_needed || !set_bare;
    }
  }
  check(completed, "every pass completes the resident's moves_off by key");
  check(rules_needed, "it takes the manual rules (a manifest alone states ownership: no completion)");
  check_priced_like(m, r, "manual with ownership");
  // The identical content marked automatic: its exported hand_plan (rules naming ownership, a non-streamed default)
  // changes nothing -- no completion, and the quoted pinned peak is the automatic twin's lower one.
  UnifiedPlan twin = m;
  twin.manual_origin = false;
  check(m.manual_origin && !twin.hand_plan.rules.empty() &&
            twin.hand_plan.default_keep == m.hand_plan.default_keep,
        "the twin carries the manual plan's hand_plan content verbatim");
  check(allocator_source(twin, ~0u).hand_plan == nullptr, "the automatic twin's content is never read as manual rules");
  const Reference rt = reference_quote(rig.req, twin);
  check(rt.ok && rt.quote.feasible, "the automatic twin prices");
  if (rt.ok && rt.quote.feasible && r.ok && r.quote.feasible) {
    check(r.quote.pinned_peak_bytes > rt.quote.pinned_peak_bytes,
          "manual completion charges the host copy (pinned peak) the automatic twin does not");
  }
}

// The prefill search policy's depth domains ride the solver's joint search over residency x depths (the planner
// adds no winner-only refinement): explicit {1} keeps the production winner's depth, {1,2} spends a second
// depth's walks and can only do better, and the empty policy is exactly the explicit production {1} x {2}.
void test_prefill_policy_depth_domains() {
  Rig rig(0, 1500);
  rig.req.candidate_shapes = {HandPlanShape{1500, ManifestOrder::pass_by_pass, 0, 1024}};
  PrefillSearchPolicy production;
  production.candidate_pull_ahead = {1};
  production.candidate_stage_ahead = {2};

  rig.req.prefill_policy = PrefillSearchPolicy{};
  UnifiedPlanner def_planner;
  const UnifiedPlan def = def_planner.plan(rig.req);
  check(def.ok && def.walk_plan.pull_ahead == 1 && def.walk_plan.stage_ahead == 0 &&
            def.walk_result.pageable_bytes == 0,
        "the default policy keeps pull 1 on this all-pinned rig; with nothing pageable the searched stage "
        "depth 2 canonicalizes to 0 (no pageable weights, no stage)");
  check(def.prefill_solver_walks_evaluated > 0 && !def.prefill_solver_budget_exhausted,
        "the default policy spends real solver walks and is not truncated");

  rig.req.prefill_policy = production;
  UnifiedPlanner d1_planner;
  const UnifiedPlan d1 = d1_planner.plan(rig.req);
  check(d1.ok && d1.walk_plan.pull_ahead == 1 && d1.walk_plan.stage_ahead == 0 &&
            d1.walk_result.pageable_bytes == 0,
        "explicit {1} x {2} plans at pull 1 on the all-pinned rig (stage canonicalizes to 0, as the default)");
  check(def.ok && d1.prefill_solver_walks_evaluated == def.prefill_solver_walks_evaluated &&
            near(d1.total_cost_ms, def.total_cost_ms),
        "explicit production policy reproduces the default policy walk for walk");
  if (d1.ok) check_priced_like(d1, reference_quote(rig.req, d1), "policy d1");

  PrefillSearchPolicy d12 = production;
  d12.candidate_pull_ahead = {1, 2};
  rig.req.prefill_policy = d12;
  UnifiedPlanner d12_planner;
  const UnifiedPlan both = d12_planner.plan(rig.req);
  check(both.ok && (both.walk_plan.pull_ahead == 1 || both.walk_plan.pull_ahead == 2),
        "{1,2} wins at a searched depth");
  check(both.prefill_solver_walks_evaluated > d1.prefill_solver_walks_evaluated,
        "{1,2} spends the second depth's walks in the joint search (not a relabelled d1)");
  check(both.ok && both.total_cost_ms <= d1.total_cost_ms + 1e-9 * std::max(1.0, d1.total_cost_ms),
        "{1,2} is never worse than {1}: the shallower depth's winner is in its domain");
  if (both.ok) check_priced_like(both, reference_quote(rig.req, both), "policy d1+d2");

  // Custom-manifest fixtures through the real UnifiedPlanner::plan (no solver stub): step compute is encoded
  // as flops at the 1e6 flops/ms anchor (steps carry 16 rows), every lane runs at 1 MiB/ms, and the held
  // granule is the snapshot default 2 MiB.
  HardwareSpeeds chws;
  chws.pcie_h2d_bytes_per_ms = double(kMiB);
  chws.pcie_d2h_bytes_per_ms = double(kMiB);
  chws.stage_bytes_per_ms = double(kMiB);
  chws.decode_copy_bytes_per_ms = double(kMiB);
  chws.host_read_bytes_per_ms = double(kMiB);
  chws.gpu_hbm_bytes_per_ms = 1e15;
  chws.gpu_compute_flops_per_ms = 1e6;
  chws.gemm_anchors = {ComputeAnchor{16, 1e6}};
  chws.gpu_launch_overhead_ms = 0.0;

  // Case C with A grown to B's size (2 MiB): A used at step 0, B at step 2, 2 MiB workspace at step 3,
  // compute 1.5/0.5/1/1 ms. Depth 1's best fit keeps A resident and streams B (pull issued at step 1 hides
  // only step 1's 0.5 ms: 5.5 ms); depth 2 issues B's pull at step 0, hides it behind steps 0-1 (2 ms) and
  // reaches pure compute (4 ms), same residency. Keeping both resident holds 4 + 2 = 6 MiB, over the 4 MiB
  // budget. Equal sizes keep move-in and (with decode layout holding both, below) move-home identical between the
  // standalone depth winners, so the total gap is the pass gap alone.
  auto flip_manifest = [](const ManifestRequest&) {
    ResourceManifest m;
    auto add_obj = [&m](const char* name, int layer, uint64_t bytes) {
      ResourceObject o;
      o.name = name;
      o.kind = ObjectKind::dense_weights;
      o.owner = {OwnerKind::layer, layer};
      o.bytes = bytes;
      return m.add_object(o);
    };
    const int a = add_obj("A", 0, 2 * kMiB);
    const int b = add_obj("B", 2, 2 * kMiB);
    auto add_step = [&m](const char* name, int i, uint64_t ws, std::vector<StepUse> uses) {
      ResourceStep s;
      s.kind = StepKind::layer;
      s.name = name;
      s.visit = s.physical_layer = i;
      s.rows = 16;
      s.uses = std::move(uses);
      if (ws > 0) s.workspace_ops = {{"ws", ws}};
      m.steps.push_back(std::move(s));
    };
    add_step("s0", 0, 0, {{a, 0, 2 * kMiB, Access::read}});
    add_step("s1", 1, 0, {});
    add_step("s2", 2, 0, {{b, 0, 2 * kMiB, Access::read}});
    add_step("s3", 3, 2 * kMiB, {});
    return m;
  };
  const double flip_compute[4] = {1.5, 0.5, 1.0, 1.0};
  auto flip_work = [&flip_compute](const ResourceManifest&, int s, int, int64_t) {
    StepWorkEstimate w;
    w.launch_count = 1;
    if (s >= 0 && s < 4) w.compute_flops = flip_compute[size_t(s)] * 1e6;
    return w;
  };

  // Genuine pageable staging: Z (2 MiB, host tier fixed pageable) is used at step 3 under a 6 MiB device
  // budget whose step-0 workspace is 6 MiB, so resident Z would hold 8 MiB and no feasible plan keeps it
  // resident; the only fit streams it pageable (stage issued 2 steps before its step-2 pull, hidden behind
  // steps 0-1). Compute 2/2/1/1 ms: the 2 MiB pull behind step 2 exposes 1 ms, pass 7 ms.
  auto page_manifest = [](const ManifestRequest&) {
    ResourceManifest m;
    ResourceObject o;
    o.name = "Z";
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, 0};
    o.bytes = 2 * kMiB;
    const int z = m.add_object(o);
    auto add_step = [&m](const char* name, int i, uint64_t ws, std::vector<StepUse> uses) {
      ResourceStep s;
      s.kind = StepKind::layer;
      s.name = name;
      s.visit = s.physical_layer = i;
      s.rows = 16;
      s.uses = std::move(uses);
      if (ws > 0) s.workspace_ops = {{"ws", ws}};
      m.steps.push_back(std::move(s));
    };
    add_step("s0", 0, 6 * kMiB, {});
    add_step("s1", 1, 0, {});
    add_step("s2", 2, 0, {});
    add_step("s3", 3, 0, {{z, 0, 2 * kMiB, Access::read}});
    return m;
  };
  const double page_compute[4] = {2.0, 2.0, 1.0, 1.0};
  auto page_work = [&page_compute](const ResourceManifest&, int s, int, int64_t) {
    StepWorkEstimate w;
    w.launch_count = 1;
    if (s >= 0 && s < 4) w.compute_flops = page_compute[size_t(s)] * 1e6;
    return w;
  };

  auto make_custom_req = [&](const std::function<ResourceManifest(const ManifestRequest&)>& build,
                             const EstimateWorkForStepFn& est, uint64_t device_bytes,
                             const PrefillSearchPolicy& pol) {
    PlanRequest rq;
    rq.speeds = &chws;
    rq.build_manifest = build;
    rq.estimate_step_work = est;
    rq.state.budgets.device_bytes = device_bytes;
    rq.state.budgets.pinned_bytes = 64 * kMiB;
    rq.state.budgets.ram_bytes = 64 * kMiB;
    PrefillBudgets home;
    home.device_bytes = 64 * kMiB;
    home.pinned_bytes = 64 * kMiB;
    home.ram_bytes = 64 * kMiB;
    rq.state.decode_budgets = home;  // decode layout keeps both flip weights: move-home stays symmetric in A/B
    rq.state.max_prefill_rows = 2048;
    rq.state.min_shape_rows = 16;
    rq.work.rows = 16;
    rq.work.pos_begin = 0;
    rq.work.max_ctx = 16;
    rq.work.session_id = kSession;
    rq.candidate_shapes = {HandPlanShape{16, ManifestOrder::layer_by_layer, 16, 0}};
    rq.prefill_policy = pol;
    return rq;
  };

  // Independent oracle for the flip fixture: every residency mask at depths {1, 2} through floor_plan +
  // walk + price_walk_pass (the residency_depth_test enumeration, not the solver).
  const ResourceManifest fm = flip_manifest(ManifestRequest{});
  PrefillStepSpeeds fsp;
  fsp.step_compute_ms = {1.5, 0.5, 1.0, 1.0};
  fsp.pcie_h2d_bytes_per_ms = double(kMiB);
  fsp.pcie_d2h_bytes_per_ms = double(kMiB);
  fsp.stage_bytes_per_ms = double(kMiB);
  fsp.host_ddr_bytes_per_ms = 0.0;
  fsp.pcie_mapped_bytes_per_ms = 0.0;
  struct FlipRow {
    int depth = 0;
    int mask = -1;  // bit 0: A resident, bit 1: B resident
    bool valid = false;
    bool fit = false;
    double pass_ms = 0.0;
  };
  auto eval_flip = [&](int depth, int mask) {
    WalkPlan wp = floor_plan(fm);
    wp.pull_ahead = depth;
    wp.stage_ahead = 0;
    wp.host_pageable.assign(fm.objects.size(), 0);
    wp.keep[0] = (mask & 1) ? Keep::resident : Keep::streamed;
    wp.keep[1] = (mask & 2) ? Keep::resident : Keep::streamed;
    WalkOptions wo;
    wo.held_granule_bytes = 2 * kMiB;
    const WalkResult wr = walk(fm, wp, wo);
    const PassTiming t = price_walk_pass(fm, wp, wr, fsp);
    PrefillBudgets fb;
    fb.device_bytes = 4 * kMiB;
    return FlipRow{depth, mask, wr.valid && t.valid, wr.valid && check_hand_plan_fit(wr, fm, fb, nullptr),
                   t.pass_ms};
  };
  std::vector<FlipRow> flip_rows;
  for (const int depth : {1, 2}) {
    for (int mask = 0; mask < 4; ++mask) flip_rows.push_back(eval_flip(depth, mask));
  }
  const FlipRow* best1 = nullptr;
  const FlipRow* best2 = nullptr;
  bool both_resident_fits = false;
  int depth2_optima = 0;
  for (const FlipRow& r : flip_rows) {
    if (r.mask == 3 && r.fit) both_resident_fits = true;
    if (!r.valid || !r.fit) continue;
    if (r.depth == 1 && (!best1 || r.pass_ms < best1->pass_ms - 1e-9)) best1 = &r;
    if (r.depth == 2 && (!best2 || r.pass_ms < best2->pass_ms - 1e-9)) best2 = &r;
  }
  for (const FlipRow& r : flip_rows) {
    if (r.depth == 2 && r.valid && r.fit && best2 && near(r.pass_ms, best2->pass_ms)) ++depth2_optima;
  }
  check(best1 && best1->mask == 1 && near(best1->pass_ms, 5.5),
        "flip oracle at depth 1: best fit keeps A resident (mask 1) at 5.5 ms");
  check(best2 && best2->mask == 1 && near(best2->pass_ms, 4.0) && depth2_optima == 1 && !both_resident_fits,
        "flip oracle at depth 2: unique best keeps A resident at 4 ms; both resident never fits the 4 MiB budget");

  PrefillSearchPolicy fp1;
  fp1.candidate_pull_ahead = {1};
  fp1.candidate_stage_ahead = {2};
  PrefillSearchPolicy fp2;
  fp2.candidate_pull_ahead = {2};
  fp2.candidate_stage_ahead = {2};
  PrefillSearchPolicy fp12;
  fp12.candidate_pull_ahead = {1, 2};
  fp12.candidate_stage_ahead = {2};
  const UnifiedPlan f1 = UnifiedPlanner().plan(make_custom_req(flip_manifest, flip_work, 4 * kMiB, fp1));
  const UnifiedPlan f2 = UnifiedPlanner().plan(make_custom_req(flip_manifest, flip_work, 4 * kMiB, fp2));
  const UnifiedPlan f12 = UnifiedPlanner().plan(make_custom_req(flip_manifest, flip_work, 4 * kMiB, fp12));
  check(f1.ok && f2.ok && f12.ok, "the flip fixture plans at {1}, {2} and {1,2} (errors: " + f1.error + " / " +
                                     f2.error + " / " + f12.error + ")");
  if (f1.ok && f2.ok && f12.ok) {
    check(f1.walk_plan.pull_ahead == 1 && f2.walk_plan.pull_ahead == 2,
          "standalone domains keep their depths (1 and 2)");
    check(f1.walk_plan.keep.size() == 2 && f1.walk_plan.keep[0] == Keep::resident &&
              f1.walk_plan.keep[1] == Keep::streamed && f2.walk_plan.keep == f1.walk_plan.keep,
          "both standalone optima keep A resident and stream B (the oracle masks)");
    check(near(f1.exec_ms, 5.5) && near(f2.exec_ms, 4.0),
          "standalone pass times inside the totals are the oracle's 5.5 / 4.0 ms");
    check(near(f1.move_in_ms, f2.move_in_ms) && near(f1.move_in.ms, f2.move_in.ms) &&
              near(f1.move_to_decode_ms, f2.move_to_decode_ms),
          "same residency and same decode layout: move-in and return home are identical at both depths");
    check(f2.total_cost_ms < f1.total_cost_ms - 1.0,
          "depth 2 alone is strictly faster than depth 1 alone (1.5 ms pass margin, move-in/home equal)");
    check(f12.walk_plan.pull_ahead == 2, "{1,2} selects depth 2, not the depth-1 winner relabelled");
    check(f12.walk_plan.keep == f2.walk_plan.keep && f12.walk_plan.host_pageable == f2.walk_plan.host_pageable &&
              f12.walk_plan.stage_ahead == f2.walk_plan.stage_ahead && same_shape(f12.shape, f2.shape) &&
              f12.resident_keys == f2.resident_keys,
          "{1,2} winner is the standalone {2} plan, layout for layout");
    check(near(f12.total_cost_ms, f2.total_cost_ms) && near(f12.exec_ms, f2.exec_ms) &&
              near(f12.move_in_ms, f2.move_in_ms) && near(f12.move_to_decode_ms, f2.move_to_decode_ms),
          "{1,2} price equals standalone {2} price component for component (move-in + pass + home)");
    check(f12.prefill_solver_walks_evaluated > f1.prefill_solver_walks_evaluated,
          "{1,2} walks both depths in the joint search");
  }

  // The pageable fixture's static premise, by the same walk+price oracle: streamed pageable fits at 7 ms,
  // resident does not fit the device budget at any depth semantics that matter here.
  const ResourceManifest pm = page_manifest(ManifestRequest{});
  PrefillStepSpeeds psp;
  psp.step_compute_ms = {2.0, 2.0, 1.0, 1.0};
  psp.pcie_h2d_bytes_per_ms = double(kMiB);
  psp.pcie_d2h_bytes_per_ms = double(kMiB);
  psp.stage_bytes_per_ms = double(kMiB);
  psp.host_ddr_bytes_per_ms = 0.0;
  psp.pcie_mapped_bytes_per_ms = 0.0;
  struct PageRow {
    bool valid = false;
    bool fit = false;
    double pass_ms = 0.0;
  };
  auto eval_page = [&](bool resident) {
    WalkPlan wp = floor_plan(pm);
    wp.pull_ahead = 1;
    wp.stage_ahead = 2;
    wp.host_pageable.assign(pm.objects.size(), 1);
    wp.keep[0] = resident ? Keep::resident : Keep::streamed;
    WalkOptions wo;
    wo.held_granule_bytes = 2 * kMiB;
    const WalkResult wr = walk(pm, wp, wo);
    const PassTiming t = price_walk_pass(pm, wp, wr, psp);
    PrefillBudgets pb;
    pb.device_bytes = 6 * kMiB;
    return PageRow{wr.valid && t.valid, wr.valid && check_hand_plan_fit(wr, pm, pb, nullptr), t.pass_ms};
  };
  const PageRow page_resident = eval_page(true);
  const PageRow page_streamed = eval_page(false);
  check(page_streamed.valid && page_streamed.fit && !page_resident.fit && near(page_streamed.pass_ms, 7.0),
        "pageable oracle: streamed pageable Z fits at 7 ms; resident Z exceeds the 6 MiB device budget");

  auto page_req = [&](const PrefillSearchPolicy& pol) {
    PlanRequest rq = make_custom_req(page_manifest, page_work, 6 * kMiB, pol);
    rq.state.host_tiers_fixed = true;
    rq.state.fixed_host_pageable_keys = {pm.objects.front().key};
    return rq;
  };
  const UnifiedPlan pd = UnifiedPlanner().plan(page_req(PrefillSearchPolicy{}));
  const UnifiedPlan px = UnifiedPlanner().plan(page_req(production));
  check(pd.ok && px.ok, "the pageable fixture plans under the default and the explicit production policy");
  if (pd.ok && px.ok) {
    check(pd.walk_plan.pull_ahead == 1 && pd.walk_plan.stage_ahead == 2 && px.walk_plan.pull_ahead == 1 &&
              px.walk_plan.stage_ahead == 2,
          "a winner that truly stages keeps the searched stage depth 2 (never canonicalized to 0)");
    check(pd.walk_result.pageable_bytes > 0 && pd.walk_plan.keep.size() == 1 &&
              pd.walk_plan.keep[0] == Keep::streamed && pd.walk_plan.host_pageable.size() == 1 &&
              pd.walk_plan.host_pageable[0] != 0 && px.walk_plan.keep == pd.walk_plan.keep &&
              px.walk_plan.host_pageable == pd.walk_plan.host_pageable,
          "both winners really stream Z from pageable RAM");
    check(near(pd.exec_ms, 7.0) && near(px.exec_ms, 7.0), "both pageable plans price at the oracle's 7 ms pass");
    check(pd.prefill_solver_walks_evaluated == px.prefill_solver_walks_evaluated &&
              near(pd.total_cost_ms, px.total_cost_ms),
          "the default policy is exactly the explicit production {1} x {2} on the pageable fixture");
  }

  // The production-default depth probe: the flip fixture with no explicit shapes (the planner's own candidates). The
  // first search is the explicit {1} x {2} one (depth 1, 5.5 ms pass, 1.5 ms exposed); the probe re-solves its shape
  // at depth 2 jointly with residency and wins at the oracle's 4 ms. Explicit {1} x {2}, a finite walk budget and a
  // disabled depth proposal never probe.
  auto auto_req = [&](uint64_t device_bytes, const PrefillSearchPolicy& pol) {
    PlanRequest rq = make_custom_req(flip_manifest, flip_work, device_bytes, pol);
    rq.candidate_shapes.clear();
    return rq;
  };
  UnifiedPlanner ad_planner;
  const UnifiedPlan ad = ad_planner.plan(auto_req(4 * kMiB, PrefillSearchPolicy{}));
  const UnifiedPlan ax = UnifiedPlanner().plan(auto_req(4 * kMiB, production));
  auto startup = auto_req(4 * kMiB, PrefillSearchPolicy{});
  startup.state.weights_on_disk = true;
  const UnifiedPlan cold = UnifiedPlanner().plan(startup);
  check(cold.ok && cold.prefill_depth_probe_walks == 0 && cold.walk_plan.pull_ahead == 1,
        "initial disk placement reserves the base ring until a real request supplies the work");
  check(ad.ok && ax.ok, "the flip fixture plans automatically (errors: " + ad.error + " / " + ax.error + ")");
  if (ad.ok && ax.ok) {
    check(ax.prefill_depth_probe_pull == 0 && ax.prefill_depth_probe_walks == 0 && !ax.prefill_depth_probe_won,
          "explicit {1} x {2}: the original contract, no probe");
    check(ad.prefill_depth_probe_pull == 2 && ad.prefill_depth_probe_walks > 0 && !ad.prefill_depth_probe_truncated,
          "default: the hidden B pull probes pull 2, untruncated");
    check(ad.prefill_solver_walks_evaluated == ax.prefill_solver_walks_evaluated + ad.prefill_depth_probe_walks &&
              ad.prefill_depth_probe_walks <= ax.prefill_solver_walks_evaluated,
          "the first search is walk for walk the explicit one; the probe is counted and capped by it");
    check(ad.prefill_depth_probe_won, "the depth-2 joint solve beats the depth-1 winner (4 ms against 5.5 ms)");
    check(!ad.prefill_solver_budget_exhausted,
          "the probe's internal cap never sets the main search's shared-budget flag (probe_truncated reports it)");
    check(!ad.prefill_depth_probe_truncated || !ad.prefill_solver_exact,
          "a truncated probe never claims solver exactness");
    check(ad.total_cost_ms <= ax.total_cost_ms + 1e-9 * std::max(1.0, ax.total_cost_ms),
          "the probe never makes the plan worse");
    check(ad.walk_plan.pull_ahead == 2, "the probed plan really runs at pull 2 (not the depth-1 winner relabelled)");
    check(best2 && near(ad.exec_ms, best2->pass_ms) && near(ad.exec_ms, 4.0) &&
              ad.walk_plan.keep == f2.walk_plan.keep && near(ad.total_cost_ms, f2.total_cost_ms),
          "the probe winner is the oracle's depth-2 plan at the oracle's price (A resident, B streamed, 4 ms)");
    const UnifiedPlan again = ad_planner.plan(auto_req(4 * kMiB, PrefillSearchPolicy{}));
    // Served from the wide cache when this fixture is stored there (then no walk is spent), else solved again alike.
    const bool again_counts = again.cache_hit
                                  ? (again.prefill_depth_probe_walks == 0 && again.prefill_solver_walks_evaluated == 0)
                                  : (again.prefill_depth_probe_walks == ad.prefill_depth_probe_walks &&
                                     again.prefill_solver_walks_evaluated == ad.prefill_solver_walks_evaluated);
    check(again.ok && again_counts && again.walk_plan.pull_ahead == ad.walk_plan.pull_ahead &&
              near(again.total_cost_ms, ad.total_cost_ms),
          "the same planner serves the probed plan again (a hit spends no walk)");
    const UnifiedPlan fresh = UnifiedPlanner().plan(auto_req(4 * kMiB, PrefillSearchPolicy{}));
    check(fresh.ok && fresh.prefill_solver_walks_evaluated == ad.prefill_solver_walks_evaluated &&
              fresh.prefill_depth_probe_pull == ad.prefill_depth_probe_pull &&
              fresh.prefill_depth_probe_won == ad.prefill_depth_probe_won &&
              fresh.walk_plan.keep == ad.walk_plan.keep && fresh.total_cost_ms == ad.total_cost_ms,
          "the probe is deterministic");
  }
  PrefillSearchPolicy funded;  // default lists, a finite budget: the original contract
  funded.max_walks = 100000;
  const UnifiedPlan af = UnifiedPlanner().plan(auto_req(4 * kMiB, funded));
  check(af.ok && ax.ok && af.prefill_depth_probe_pull == 0 &&
            af.prefill_solver_walks_evaluated == ax.prefill_solver_walks_evaluated &&
            near(af.total_cost_ms, ax.total_cost_ms),
        "a finite walk budget never probes: the explicit production search, walk for walk");
  PrefillSearchPolicy seeded;
  seeded.allow_depth_proposal = false;
  const UnifiedPlan as = UnifiedPlanner().plan(auto_req(4 * kMiB, seeded));
  check(as.ok && as.prefill_depth_probe_pull == 0, "disabling the depth proposal never probes");
  // Ample device memory: both weights resident (or the stay-at-home exit), nothing to hide: no probe, no extra walk.
  const UnifiedPlan bd = UnifiedPlanner().plan(auto_req(64 * kMiB, PrefillSearchPolicy{}));
  const UnifiedPlan bx = UnifiedPlanner().plan(auto_req(64 * kMiB, production));
  check(bd.ok && bx.ok && bd.prefill_depth_probe_pull == 0 && bd.prefill_depth_probe_walks == 0 &&
            bd.prefill_solver_walks_evaluated == bx.prefill_solver_walks_evaluated &&
            near(bd.total_cost_ms, bx.total_cost_ms),
        "no transfer to hide: no probe and not one extra walk");

  // Short-tail bound: the source manifest runs 5 steps and its replay wants pull 3 for B at step 3 (compute
  // 1.5/0.5/1/1/1 ms, a 2 MiB pull: depth 1 exposes 1 ms, depth 2 exposes 0.5 ms, depth 3 none), but the work's
  // passes under the only offered shape (pass_rows 16 with max_prefill_rows 16) end in a shortened tail whose
  // manifest has fewer steps. The probe must obey the winning quote's common bound (source and every actual
  // pass), not the source manifest's 5 steps: with a 2-step tail it searches pull 2; with a 1-step tail no
  // deeper pull is legal, so no probe runs and the first winner stands walk for walk (the old source-only
  // bound proposed pull 3, wasted its one search on quotes the tail refuses, and kept the winner -- probe_pull
  // 3 exposes that here).
  //
  // Only this fixture turns layer-by-layer shapes off. The default (allow_layer_by_layer true) would also
  // offer the wide 40- and 32-row layer-by-layer shapes, whose passes never narrow to the 8-row tail, so a
  // winner among them would bypass the short tail entirely (and the probe would bound at the source's pull
  // 3). With them off the only candidate is pass_by_pass at pass_rows 16: the 40-row work runs 16/16/8 and
  // the 36-row work 16/16/4, so the tail manifest really is bound and priced -- the shape assertions below
  // pin that winner instead of trusting the probe depth alone.
  //
  // The 2-step neutral tail reads A at step 0 and does only workspace at step 1: A resident and B unused
  // there pull nothing at either depth, it costs its 2 ms of compute either way and holds exactly 2 MiB
  // resident + 2 MiB arena, so depth 2 wins on the two long passes alone (0.5 ms each). The 2-step losing
  // tail instead reads B (streamed) at step 1 with no workspace: depth 1 issues its pull at step 0 behind
  // A's 1.5 ms of compute (pass 2.5 ms), while depth 2 merges it into the startup pull step 0 waits for in
  // full (pass 4 ms). The source replay's gain (0.5 ms per long pass, 1 ms over two) does not cover the
  // 1.5 ms tail loss, so the depth-2 quote is complete and feasible but 0.5 ms worse and the first winner
  // must stand. (The old tail read B and held workspace together at step 1: resident A plus that step's B
  // and workspace exceed the 4 MiB budget at the intended residency, and its startup merge made it lose
  // 1.5 ms even where it fit -- neither neutral nor a clean bound test.)
  const double shorttail_compute[5] = {1.5, 0.5, 1.0, 1.0, 1.0};
  auto shorttail_work = [&shorttail_compute](const ResourceManifest&, int s, int, int64_t) {
    StepWorkEstimate w;
    w.launch_count = 1;
    if (s >= 0 && s < 5) w.compute_flops = shorttail_compute[size_t(s)] * 1e6;
    return w;
  };
  auto shorttail_build = [](int tail_rows, int tail_steps, bool b_in_tail) {
    return std::function<ResourceManifest(const ManifestRequest&)>(
        [tail_rows, tail_steps, b_in_tail](const ManifestRequest& mr) {
          ResourceManifest m;
          auto add_obj = [&m](const char* name, int layer, uint64_t bytes) {
            ResourceObject o;
            o.name = name;
            o.kind = ObjectKind::dense_weights;
            o.owner = {OwnerKind::layer, layer};
            o.bytes = bytes;
            return m.add_object(o);
          };
          const int a = add_obj("A", 0, 2 * kMiB);
          const int b = add_obj("B", 2, 2 * kMiB);
          auto add_step = [&m](int i, uint64_t ws, std::vector<StepUse> uses) {
            ResourceStep s;
            s.kind = StepKind::layer;
            s.name = "step";
            s.visit = s.physical_layer = i;
            s.rows = 16;
            s.uses = std::move(uses);
            if (ws > 0) s.workspace_ops = {{"ws", ws}};
            m.steps.push_back(std::move(s));
          };
          if (mr.phase == ManifestPhase::prefill && mr.pass_rows == tail_rows) {
            // Step 0 reads A beside the 1-step tail's workspace (nothing pulled, fits exactly). A 2-step
            // tail's step 1 is workspace only (neutral) or B only with no workspace (losing; see above).
            add_step(0, tail_steps > 1 ? 0 : 2 * kMiB, {{a, 0, 2 * kMiB, Access::read}});
            if (tail_steps > 1) {
              if (b_in_tail) add_step(1, 0, {{b, 0, 2 * kMiB, Access::read}});
              else add_step(1, 2 * kMiB, {});
            }
          } else {
            add_step(0, 0, {{a, 0, 2 * kMiB, Access::read}});
            add_step(1, 0, {});
            add_step(2, 0, {});
            add_step(3, 0, {{b, 0, 2 * kMiB, Access::read}});
            add_step(4, 2 * kMiB, {});
          }
          return m;
        });
  };
  auto shorttail_req = [&](int tail_rows, int tail_steps, bool b_in_tail, int work_rows,
                           const PrefillSearchPolicy& pol) {
    PlanRequest rq =
        make_custom_req(shorttail_build(tail_rows, tail_steps, b_in_tail), shorttail_work, 4 * kMiB, pol);
    rq.candidate_shapes.clear();
    rq.work.rows = work_rows;
    rq.work.max_ctx = work_rows;
    rq.state.max_prefill_rows = 16;
    rq.state.allow_layer_by_layer = false;  // this fixture only: see the short-tail comment above
    return rq;
  };

  const UnifiedPlan sd = UnifiedPlanner().plan(shorttail_req(8, 2, false, 40, PrefillSearchPolicy{}));
  const UnifiedPlan sx = UnifiedPlanner().plan(shorttail_req(8, 2, false, 40, production));
  check(sd.ok && sx.ok, "the short-tail fixture plans under the default and the explicit policy (errors: " +
                            sd.error + " / " + sx.error + ")");
  check(same_shape(sd.shape, {40, ManifestOrder::pass_by_pass, 0, 16}) &&
            same_shape(sx.shape, {40, ManifestOrder::pass_by_pass, 0, 16}),
        "layer-by-layer off leaves only the 16-row pass-by-pass shape: the 40-row work really runs 16/16/8, "
        "so the 8-row tail is bound (a wide layer-by-layer winner would bypass it)");
  check(sd.prefill_depth_probe_pull == 2 && sd.walk_plan.pull_ahead == 2 && sd.prefill_depth_probe_won,
        "a 2-step tail caps the probe at pull 2 (the source replay alone wants 3): searched legally and won");
  check(sx.prefill_depth_probe_pull == 0 && sx.walk_plan.pull_ahead == 1,
        "explicit {1} x {2} on the short-tail fixture is unchanged (no probe)");
  check(sd.walk_plan.keep == sx.walk_plan.keep && sd.walk_plan.host_pageable == sx.walk_plan.host_pageable &&
            near(sd.total_cost_ms, sx.total_cost_ms - 1.0) && near(sd.exec_ms, 13.0) && near(sx.exec_ms, 14.0),
        "same residency (move-in/home symmetric): pull 2 hides 0.5 ms on each long pass and the neutral "
        "2-step tail costs its 2 ms either way (13 ms against 14 ms)");
  check(sd.prefill_depth_probe_walks > 0 &&
            sd.prefill_solver_walks_evaluated == sx.prefill_solver_walks_evaluated + sd.prefill_depth_probe_walks,
        "the bounded probe's walks are counted on top of the explicit first search");
  check(!sd.prefill_solver_budget_exhausted, "the probe cap never sets the main search's shared-budget flag");
  check(!sd.prefill_depth_probe_truncated || !sd.prefill_solver_exact,
        "a truncated probe never claims solver exactness");

  // The losing tail: the source replay still proposes pull 2, and the probe really searches it, but its
  // complete quote is worse (see the tail timings above), so the first-round depth-1 winner stands. The
  // explicit single-depth controls prove the depth-2 quote exists, fits and loses on price -- the preserved
  // winner is not a probe that exited early or failed.
  PrefillSearchPolicy depth2_only;
  depth2_only.candidate_pull_ahead = {2};
  depth2_only.candidate_stage_ahead = {2};
  const UnifiedPlan ld = UnifiedPlanner().plan(shorttail_req(8, 2, true, 40, PrefillSearchPolicy{}));
  const UnifiedPlan lx = UnifiedPlanner().plan(shorttail_req(8, 2, true, 40, production));
  const UnifiedPlan l2 = UnifiedPlanner().plan(shorttail_req(8, 2, true, 40, depth2_only));
  check(ld.ok && lx.ok && l2.ok, "the losing-tail fixture plans under the default and both explicit depths "
                                  "(errors: " +
                                    ld.error + " / " + lx.error + " / " + l2.error + ")");
  check(same_shape(ld.shape, {40, ManifestOrder::pass_by_pass, 0, 16}) &&
            same_shape(lx.shape, {40, ManifestOrder::pass_by_pass, 0, 16}) &&
            same_shape(l2.shape, {40, ManifestOrder::pass_by_pass, 0, 16}),
        "the losing-tail plans all run the 16/16/8 split, so the 2-step B tail is really in every quote");
  check(ld.prefill_depth_probe_pull == 2 && ld.prefill_depth_probe_walks > 0 &&
            !ld.prefill_depth_probe_won && !ld.prefill_solver_budget_exhausted,
        "losing tail: pull 2 is proposed and searched (walks counted, main search untruncated), but does not win");
  check(lx.prefill_depth_probe_pull == 0 && lx.walk_plan.pull_ahead == 1 && l2.prefill_depth_probe_pull == 0 &&
            l2.walk_plan.pull_ahead == 2,
        "explicit {1} and {2} run at their own depths with no probe");
  check(l2.walk_plan.keep == lx.walk_plan.keep && l2.walk_plan.host_pageable == lx.walk_plan.host_pageable &&
            near(lx.exec_ms, 14.5) && near(l2.exec_ms, 15.0) &&
            near(l2.total_cost_ms, lx.total_cost_ms + 0.5),
        "explicit depth 2 at the same residency is complete and feasible but 0.5 ms worse: the long passes "
        "gain 0.5 ms each and the B tail loses 1.5 ms to the startup merge");
  check(ld.walk_plan.pull_ahead == 1 && ld.walk_plan.keep == lx.walk_plan.keep &&
            ld.walk_plan.host_pageable == lx.walk_plan.host_pageable && near(ld.exec_ms, lx.exec_ms) &&
            near(ld.total_cost_ms, lx.total_cost_ms),
        "the default keeps the first-round depth-1 winner untouched when the probe loses on price");
  check(ld.prefill_solver_walks_evaluated == lx.prefill_solver_walks_evaluated + ld.prefill_depth_probe_walks,
        "the losing probe's walks are counted on top of the explicit first search (it ran, it was not skipped)");
  check(!ld.prefill_depth_probe_truncated || !ld.prefill_solver_exact,
        "a truncated probe never claims solver exactness");

  const UnifiedPlan sd1 = UnifiedPlanner().plan(shorttail_req(4, 1, false, 36, PrefillSearchPolicy{}));
  const UnifiedPlan sx1 = UnifiedPlanner().plan(shorttail_req(4, 1, false, 36, production));
  check(sd1.ok && sx1.ok, "the 1-step-tail fixture plans under the default and the explicit policy (errors: " +
                              sd1.error + " / " + sx1.error + ")");
  check(same_shape(sd1.shape, {36, ManifestOrder::pass_by_pass, 0, 16}) &&
            same_shape(sx1.shape, {36, ManifestOrder::pass_by_pass, 0, 16}),
        "the 1-step-tail plans run the 16/16/4 split under the only offered shape (no layer-by-layer bypass)");
  check(sd1.prefill_depth_probe_pull == 0 && sd1.prefill_depth_probe_walks == 0 && !sd1.prefill_depth_probe_won,
        "a 1-step tail admits no deeper pull: no probe ran and no search was wasted on an illegal depth");
  check(sd1.walk_plan.pull_ahead == 1 &&
            sd1.prefill_solver_walks_evaluated == sx1.prefill_solver_walks_evaluated &&
            near(sd1.total_cost_ms, sx1.total_cost_ms),
        "with no legal deeper depth the first winner stands untouched, walk for walk");
}

// Within one plan(), a shape is priced more than once (the stay entry, the solver's search, then the default depth
// probe re-solving the winner's shape through a fresh PrefillPricing).  An actual pass manifest the pricer built for
// a complete request -- absolute position and context included -- must not be built again for the same request, a
// pass at another position must never take it, and the probe must still really search and price every pass (its
// walks counted, its winner/loser prices the oracle's).  This is the short-tail fixture made position-priced: steps
// state the request's absolute position and step work adds 0.01 ms per position unit to every step, so reusing the
// position-0 manifest for the position-16 pass (or the tail for a long pass) would move the exec prices below by
// tenths of a millisecond, far outside near()'s tolerance.  The position term also lengthens the step a pull hides
// behind, so it is priced through, not added on: at position 16 the long pass's steps cost
// 1.66/0.66/1.16/1.16/1.16 ms, hence depth 1 (pull hidden behind step 2) 6.64 ms and depth 2 (behind steps 1-2)
// 5.98 ms.  Neutral tail at position 32 (steps 1.82/0.82 ms, no pull there): depth 1 costs
// 6 + 6.64 + 2.64 = 15.28 ms, depth 2 costs 5.5 + 5.98 + 2.64 = 14.12 ms, and the probe wins by 1.16 ms.
// Losing B tail at position 32: depth 1 (pull hidden behind step 0's 1.82 ms) costs 2.82 ms there, depth 2
// (startup merge waits the full 2 ms pull) 4.64 ms, so depth 1 totals 6 + 6.64 + 2.82 = 15.46 ms against depth 2's
// 5.5 + 5.98 + 4.64 = 16.12 ms, and the probe searches pull 2, loses, and keeps the depth-1 winner.
// (The position-0 pass tuple is
// also built once as the stay entry's own manifest, outside the pricer; the discriminating count for it is
// default == explicit: the probe adds no build of it, while the later passes -- built by the pricer in the stay
// quote -- are built exactly once in total.)
void test_pass_manifest_reuse_across_probe() {
  HardwareSpeeds chws;
  chws.pcie_h2d_bytes_per_ms = double(kMiB);
  chws.pcie_d2h_bytes_per_ms = double(kMiB);
  chws.stage_bytes_per_ms = double(kMiB);
  chws.decode_copy_bytes_per_ms = double(kMiB);
  chws.host_read_bytes_per_ms = double(kMiB);
  chws.gpu_hbm_bytes_per_ms = 1e15;
  chws.gpu_compute_flops_per_ms = 1e6;
  chws.gemm_anchors = {ComputeAnchor{16, 1e6}};
  chws.gpu_launch_overhead_ms = 0.0;

  auto positional_build = [](int tail_rows, int tail_steps, bool b_in_tail) {
    return std::function<ResourceManifest(const ManifestRequest&)>(
        [tail_rows, tail_steps, b_in_tail](const ManifestRequest& mr) {
          ResourceManifest m;
          auto add_obj = [&m](const char* name, int layer, uint64_t bytes) {
            ResourceObject o;
            o.name = name;
            o.kind = ObjectKind::dense_weights;
            o.owner = {OwnerKind::layer, layer};
            o.bytes = bytes;
            return m.add_object(o);
          };
          const int a = add_obj("A", 0, 2 * kMiB);
          const int b = add_obj("B", 2, 2 * kMiB);
          auto add_step = [&m, &mr](int i, uint64_t ws, std::vector<StepUse> uses) {
            ResourceStep s;
            s.kind = StepKind::layer;
            s.name = "step";
            s.visit = s.physical_layer = i;
            s.rows = 16;
            s.phase = mr.phase;
            s.pos_begin = mr.pos_begin;
            s.uses = std::move(uses);
            if (ws > 0) s.workspace_ops = {{"ws", ws}};
            m.steps.push_back(std::move(s));
          };
          if (mr.phase == ManifestPhase::prefill && mr.pass_rows == tail_rows) {
            add_step(0, tail_steps > 1 ? 0 : 2 * kMiB, {{a, 0, 2 * kMiB, Access::read}});
            if (tail_steps > 1) {
              if (b_in_tail) add_step(1, 0, {{b, 0, 2 * kMiB, Access::read}});
              else add_step(1, 2 * kMiB, {});
            }
          } else {
            add_step(0, 0, {{a, 0, 2 * kMiB, Access::read}});
            add_step(1, 0, {});
            add_step(2, 0, {});
            add_step(3, 0, {{b, 0, 2 * kMiB, Access::read}});
            add_step(4, 2 * kMiB, {});
          }
          return m;
        });
  };
  const double positional_compute[5] = {1.5, 0.5, 1.0, 1.0, 1.0};
  auto positional_work = [&positional_compute](const ResourceManifest&, int s, int, int64_t ctx) {
    StepWorkEstimate w;
    w.launch_count = 1;
    const double base_ms = (s >= 0 && s < 5) ? positional_compute[size_t(s)] : 1.0;
    w.compute_flops = (base_ms + 0.01 * double(ctx)) * 1e6;
    return w;
  };

  std::vector<Built> built;
  auto make_req = [&](const std::function<ResourceManifest(const ManifestRequest&)>& base,
                      const PrefillSearchPolicy& pol) {
    PlanRequest rq;
    rq.speeds = &chws;
    rq.build_manifest = [&built, base](const ManifestRequest& mr) {
      built.push_back(Built{mr.phase, mr.rows, mr.pass_rows, mr.pos_begin, mr.context, mr.order, mr.sub_rows});
      return base(mr);
    };
    rq.estimate_step_work = positional_work;
    rq.state.budgets.device_bytes = 4 * kMiB;
    rq.state.budgets.pinned_bytes = 64 * kMiB;
    rq.state.budgets.ram_bytes = 64 * kMiB;
    PrefillBudgets home;
    home.device_bytes = 64 * kMiB;
    home.pinned_bytes = 64 * kMiB;
    home.ram_bytes = 64 * kMiB;
    rq.state.decode_budgets = home;
    rq.state.max_prefill_rows = 16;
    rq.state.min_shape_rows = 16;
    rq.state.allow_layer_by_layer = false;
    rq.work.rows = 40;
    rq.work.pos_begin = 0;
    rq.work.max_ctx = 40;
    rq.work.session_id = kSession;
    rq.candidate_shapes.clear();
    rq.prefill_policy = pol;
    return rq;
  };
  auto builds_of = [&](int rows, int pass_rows, int64_t pos) {
    return int(std::count_if(built.begin(), built.end(), [&](const Built& b) {
      return b.phase == ManifestPhase::prefill && b.rows == rows && b.pass_rows == pass_rows && b.pos == pos;
    }));
  };
  PrefillSearchPolicy production;
  production.candidate_pull_ahead = {1};
  production.candidate_stage_ahead = {2};

  built.clear();
  const UnifiedPlan sd = UnifiedPlanner().plan(make_req(positional_build(8, 2, false), PrefillSearchPolicy{}));
  const int sd0 = builds_of(16, 16, 0), sd1 = builds_of(16, 16, 16), sd2 = builds_of(8, 8, 32);
  built.clear();
  const UnifiedPlan sx = UnifiedPlanner().plan(make_req(positional_build(8, 2, false), production));
  const int sx0 = builds_of(16, 16, 0), sx1 = builds_of(16, 16, 16), sx2 = builds_of(8, 8, 32);
  check(sd.ok && sx.ok, "the position-priced short-tail fixture plans under the default and explicit policies");
  check(same_shape(sd.shape, {40, ManifestOrder::pass_by_pass, 0, 16}) &&
            same_shape(sx.shape, {40, ManifestOrder::pass_by_pass, 0, 16}),
        "both run the 16/16/8 split, so the 8-row tail at position 32 is really priced");
  check(sd.prefill_depth_probe_pull == 2 && sd.prefill_depth_probe_walks > 0 && sd.prefill_depth_probe_won &&
            !sd.prefill_depth_probe_truncated && !sd.prefill_solver_budget_exhausted,
        "the probe really searched pull 2 (walks counted on top of the first search) and won");
  check(sx.prefill_depth_probe_pull == 0 && sx.walk_plan.pull_ahead == 1, "explicit {1} x {2} runs no probe");
  check(sd.prefill_solver_walks_evaluated == sx.prefill_solver_walks_evaluated + sd.prefill_depth_probe_walks,
        "the default's walks are the explicit first search's plus the probe's");
  check(sd1 == 1 && sd2 == 1, "the actual passes at positions 16 and 32 are built exactly once across the stay "
                              "quote, the search and the probe (no rebuild for the same complete request)");
  check(sd0 == sx0 && sd1 == sx1 && sd2 == sx2,
        "the probe adds no manifest build at any position: default counts equal the explicit single search's");
  check(near(sd.exec_ms, 14.12) && near(sx.exec_ms, 15.28),
        "position-priced oracle: depth 2 (5.5 + 5.98 + 2.64) beats depth 1 (6 + 6.64 + 2.64) by 1.16 ms -- "
        "a manifest reused across positions would misprice the later passes");
  check(sd.walk_plan.pull_ahead == 2 && sd.walk_plan.keep == sx.walk_plan.keep &&
            near(sd.total_cost_ms, sx.total_cost_ms - 1.16),
        "same residency, move-in/home symmetric: the probe winner is depth 2 at the depth-1 price minus 1.16 ms");

  PrefillSearchPolicy depth2_only;
  depth2_only.candidate_pull_ahead = {2};
  depth2_only.candidate_stage_ahead = {2};
  built.clear();
  const UnifiedPlan ld = UnifiedPlanner().plan(make_req(positional_build(8, 2, true), PrefillSearchPolicy{}));
  const int ld0 = builds_of(16, 16, 0), ld1 = builds_of(16, 16, 16), ld2 = builds_of(8, 8, 32);
  built.clear();
  const UnifiedPlan lx = UnifiedPlanner().plan(make_req(positional_build(8, 2, true), production));
  const int lx0 = builds_of(16, 16, 0), lx1 = builds_of(16, 16, 16), lx2 = builds_of(8, 8, 32);
  built.clear();
  const UnifiedPlan l2 = UnifiedPlanner().plan(make_req(positional_build(8, 2, true), depth2_only));
  check(ld.ok && lx.ok && l2.ok, "the losing-tail position-priced fixture plans at the default and both depths");
  check(ld.prefill_depth_probe_pull == 2 && ld.prefill_depth_probe_walks > 0 && !ld.prefill_depth_probe_won &&
            !ld.prefill_solver_budget_exhausted,
        "losing tail: pull 2 is proposed and really searched (walks counted), but does not win");
  check(ld1 == 1 && ld2 == 1 && ld0 == lx0 && ld1 == lx1 && ld2 == lx2,
        "the losing probe adds no build either: later passes built once, every position's count equals the "
        "explicit single search's");
  check(near(lx.exec_ms, 15.46) && near(l2.exec_ms, 16.12) && near(ld.exec_ms, 15.46),
        "losing-tail oracle preserved under reuse: explicit depth 2 is complete but 0.66 ms worse, and the "
        "default keeps the depth-1 winner at its exact price");
  check(ld.walk_plan.pull_ahead == 1 && ld.walk_plan.keep == lx.walk_plan.keep &&
            near(ld.total_cost_ms, lx.total_cost_ms),
        "the depth-1 winner stands untouched when the probe loses on price");
}

// One shared walk budget across the call: exactly the unlimited traversal's walks completes untruncated with the
// same winner; one walk short spends exactly the cap, is truncated and never exact; 0 is unlimited again.
void test_prefill_policy_walk_budget_exact_and_cut() {
  Rig rig(0, 1500);
  rig.req.candidate_shapes = {HandPlanShape{1500, ManifestOrder::pass_by_pass, 0, 1024}};
  PrefillSearchPolicy pol;
  pol.candidate_pull_ahead = {1};
  pol.candidate_stage_ahead = {2};

  rig.req.prefill_policy = pol;  // max_walks 0: unlimited
  UnifiedPlanner unlimited_planner;
  const UnifiedPlan unlimited = unlimited_planner.plan(rig.req);
  check(unlimited.ok && unlimited.prefill_solver_walks_evaluated > 1 && !unlimited.prefill_solver_budget_exhausted,
        "unlimited (max_walks 0) traverses the whole search");
  const size_t walks = unlimited.prefill_solver_walks_evaluated;

  pol.max_walks = walks;
  rig.req.prefill_policy = pol;
  UnifiedPlanner exact_planner;
  const UnifiedPlan exact = exact_planner.plan(rig.req);
  check(exact.ok && exact.prefill_solver_walks_evaluated == walks && !exact.prefill_solver_budget_exhausted,
        "a budget of exactly the traversal completes and is not truncated");
  check(exact.ok && exact.walk_plan.pull_ahead == unlimited.walk_plan.pull_ahead &&
            near(exact.total_cost_ms, unlimited.total_cost_ms),
        "the exactly-funded search returns the unlimited winner");

  pol.max_walks = walks - 1;
  rig.req.prefill_policy = pol;
  UnifiedPlanner cut_planner;
  const UnifiedPlan cut = cut_planner.plan(rig.req);
  check(cut.prefill_solver_walks_evaluated == walks - 1 && cut.prefill_solver_budget_exhausted &&
            !cut.prefill_solver_exact,
        "one walk short spends the cap, reports truncation and claims no proof");

  pol.max_walks = 0;
  rig.req.prefill_policy = pol;
  UnifiedPlanner zero_planner;
  const UnifiedPlan zero = zero_planner.plan(rig.req);
  check(zero.ok && zero.prefill_solver_walks_evaluated == walks && !zero.prefill_solver_budget_exhausted &&
            near(zero.total_cost_ms, unlimited.total_cost_ms),
        "max_walks 0 is unlimited: the same traversal, untruncated");
}

// Cross-batch sharing: with one walk for the whole call, the first automatic batch (multi-pass quotes) cannot
// complete a candidate, any remaining widths
// spend nothing -- a zero remainder is never passed on as unlimited -- and the stay fallback's own walks stay
// out of the solver statistics. The returned stay plan keeps the truncation and claims no solver exactness.
void test_prefill_policy_shared_budget_across_batches() {
  Rig rig(0, 13000);
  rig.req.prefill_policy.max_walks = 1;
  UnifiedPlanner planner;
  const UnifiedPlan p = planner.plan(rig.req);
  check(p.ok, "the budget-1 automatic plan still returns (the stay fallback, whose walks are not counted)");
  check(p.prefill_solver_walks_evaluated == 1,
        "one shared walk across every automatic width");
  check(p.prefill_solver_budget_exhausted && !p.prefill_solver_exact,
        "attempted batches past the spent budget: truncated, and no proof is claimed");

  // The stay fallback's passes have a bound of their own: one fewer allowed than the plan above runs, and nothing is
  // left to return, with no pass built at any width past that bound.
  const int width = p.shape.pass_rows > 0 && p.shape.pass_rows < 13000 ? p.shape.pass_rows : 13000;
  const int passes = (13000 + width - 1) / width;
  check(passes > 1, "the stay fallback runs several passes");
  Rig bounded(0, 13000);
  bounded.req.prefill_policy.max_walks = 1;
  bounded.req.prefill_policy.max_stay_passes = size_t(passes - 1);
  UnifiedPlanner bounded_planner;
  const UnifiedPlan none = bounded_planner.plan(bounded.req);
  check(!none.ok && none.prefill_solver_budget_exhausted && !none.prefill_solver_exact,
        "one walk and a stay width of too many passes: no plan, and no proof claimed");
  check(bounded.prefill_builds(256, 256, 256) == 0, "the narrowest stay width, of too many passes, builds none");
  bounded.req.prefill_policy.max_stay_passes = size_t(passes);
  const UnifiedPlan all = bounded_planner.plan(bounded.req);
  check(all.ok && same_shape(all.shape, p.shape) && all.walk_plan.keep == p.walk_plan.keep &&
            near(all.total_cost_ms, p.total_cost_ms),
        "as many passes as it takes: the unbounded fallback's plan (a changed bound is not served from the cache)");
}

// A truncated search with no solver winner and no stay candidate fails as a failure -- the walk budget named,
// exact false -- never as a proven no-fit. The 128 MiB device budget keeps the wide stay probe off and the
// 256-row pass shapes refused keep the base stay out; the explicit shape's own passes (1024 + 476) are ample,
// so one walk simply cannot finish a two-pass quote.
void test_prefill_policy_truncated_failure_not_proven() {
  Rig rig(0, 1500);
  rig.req.state.budgets.device_bytes = 128 * kMiB;
  rig.req.budget_for_shape = [](const HandPlanShape& sh) -> std::optional<PrefillBudgets> {
    if (sh.rows == 256) return std::nullopt;  // every 256-row pass shape (the base stay's passes)
    return ample();
  };
  rig.req.candidate_shapes = {HandPlanShape{1500, ManifestOrder::pass_by_pass, 0, 1024}};
  PrefillSearchPolicy pol;
  pol.candidate_pull_ahead = {1};
  pol.candidate_stage_ahead = {2};
  pol.max_walks = 1;
  rig.req.prefill_policy = pol;
  UnifiedPlanner planner;
  const UnifiedPlan p = planner.plan(rig.req);
  check(!p.ok, "one walk, no complete quote and no stay candidate: the plan fails");
  check(p.prefill_solver_walks_evaluated == 1 && p.prefill_solver_budget_exhausted && !p.prefill_solver_exact,
        "the truncated failure carries its one walk and no proof claim");
  check(p.error.find("walk budget exhausted") != std::string::npos,
        "the failure names the exhausted walk budget (not a proof that none fits)");
  if (p.ok) std::printf("  unexpected plan: shape rows %d pass %d\n", p.shape.rows, p.shape.pass_rows);
}

// The wide cache keys the whole supplied policy: the same request hits (spending no solver walks this call),
// while a changed walk budget -- even one funding exactly the same traversal -- a changed depth domain, or a
// disabled depth proposal each miss and re-solve. An automatic top-shape plan is trimmed, so it never claims solver
// exactness over the full shape domain.
void test_prefill_policy_wide_cache_keys() {
  Rig rig(0, 3000);
  UnifiedPlanner planner;
  const UnifiedPlan p1 = planner.plan(rig.req);
  check(p1.ok && !p1.cache_hit && p1.prefill_solver_walks_evaluated > 0 && !p1.prefill_solver_budget_exhausted,
        "the first automatic plan solves under the default policy");
  check(p1.ok && !p1.prefill_solver_exact, "a trimmed top-shape pick claims no exactness over all shapes");
  // The default policy may add the depth probe after its first search (counted in its walks, capped by them); a
  // finite budget never probes, so "the same traversal" below is the first search alone.
  check(p1.prefill_depth_probe_walks <= p1.prefill_solver_walks_evaluated - p1.prefill_depth_probe_walks &&
            (p1.prefill_depth_probe_pull != 0 || p1.prefill_depth_probe_walks == 0),
        "a probe spends at most the first search's walks, and none when it does not run");
  const size_t walks_default = p1.prefill_solver_walks_evaluated - p1.prefill_depth_probe_walks;

  const UnifiedPlan p2 = planner.plan(rig.req);
  check(p2.ok && p2.cache_hit && p2.prefill_solver_walks_evaluated == 0 && planner.wide_cache_hits() == 1,
        "the same policy hits and spends no solver walks this call");
  check(p2.prefill_depth_probe_walks == 0 && p2.prefill_solver_budget_exhausted == p1.prefill_solver_budget_exhausted &&
            p2.prefill_solver_exact == p1.prefill_solver_exact &&
            p2.prefill_depth_probe_pull == p1.prefill_depth_probe_pull &&
            p2.prefill_depth_probe_stage == p1.prefill_depth_probe_stage &&
            p2.prefill_depth_probe_truncated == p1.prefill_depth_probe_truncated &&
            p2.prefill_depth_probe_won == p1.prefill_depth_probe_won,
        "a cache hit zeroes only the walk counts: budget, exactness and every probe field still describe the "
        "search that produced the stored plan");

  rig.req.prefill_policy.max_walks = walks_default;
  const UnifiedPlan p3 = planner.plan(rig.req);
  check(p3.ok && !p3.cache_hit && p3.prefill_solver_walks_evaluated == walks_default &&
            !p3.prefill_solver_budget_exhausted && planner.wide_cache_hits() == 1,
        "a changed walk budget misses, then funds exactly the same traversal");
  check(p3.ok && p3.prefill_depth_probe_pull == 0, "a finite walk budget runs no probe");
  // The default winner is kept unless the probe beat it: without a win, the finitely funded first search (no probe)
  // returns the same plan; with one, the default is strictly better by the planner's keys.
  if (p1.ok && p3.ok) {
    if (p1.prefill_depth_probe_won) {
      check(p1.total_cost_ms <= p3.total_cost_ms + 1e-9 * std::max(1.0, p3.total_cost_ms),
            "a probe win is never slower than the first search's winner");
    } else {
      check(p1.walk_plan.keep == p3.walk_plan.keep && p1.walk_plan.pull_ahead == p3.walk_plan.pull_ahead &&
                p1.walk_plan.stage_ahead == p3.walk_plan.stage_ahead && same_shape(p1.shape, p3.shape) &&
                near(p1.total_cost_ms, p3.total_cost_ms),
            "without a probe win the default plan is the first search's winner, layout for layout");
    }
  }

  rig.req.prefill_policy.candidate_pull_ahead = {1, 2};
  const UnifiedPlan p4 = planner.plan(rig.req);
  check(p4.ok && !p4.cache_hit && p4.prefill_solver_walks_evaluated > 0 && planner.wide_cache_hits() == 1,
        "adding pull 2 misses: the depth domain keys the wide cache");

  const UnifiedPlan p5 = planner.plan(rig.req);
  check(p5.ok && p5.cache_hit && planner.wide_cache_hits() == 2, "the same depth policy hits again");

  rig.req.prefill_policy.allow_depth_proposal = false;
  const UnifiedPlan p6 = planner.plan(rig.req);
  check(p6.ok && !p6.cache_hit && planner.wide_cache_hits() == 2, "disabling the depth proposal misses");
}

// Tier 0 (Disk) cold load: when RuntimeStateSnapshot::weights_on_disk is true, every weight object is priced as
// kMoveInDisk (zero RAM->VRAM move-in cost because load materializes directly Disk -> Final tier), and the wide
// cache key isolates weights_on_disk=true from steady-state weights_on_disk=false solves.
void test_weights_on_disk_zero_move_in_and_cache_key() {
  Rig rig(0, 1500);
  rig.req.state.budgets.device_bytes = 64 * kMiB;
  rig.req.state.weights_on_disk = true;
  UnifiedPlanner planner;

  const UnifiedPlan p_disk = planner.plan(rig.req);
  check(p_disk.ok && !p_disk.cache_hit, "weights_on_disk=true solves cleanly");
  check(p_disk.move_in_ms == 0.0 && p_disk.move_in.ms == 0.0,
        "weights_on_disk=true charges zero RAM->VRAM move-in cost (kMoveInDisk)");
  check(!p_disk.resident_keys.empty(), "weights_on_disk=true still places resident weights on device");

  // Switching to warm RAM (weights_on_disk=false) must miss the wide cache and price real move-in cost.
  rig.req.state.weights_on_disk = false;
  const UnifiedPlan p_ram = planner.plan(rig.req);
  check(p_ram.ok && !p_ram.cache_hit && planner.wide_cache_hits() == 0,
        "weights_on_disk=false misses the wide cache entry produced for weights_on_disk=true");
  check(!p_ram.resident_keys.empty() && p_ram.move_in_ms > 0.0,
        "weights_on_disk=false prices non-zero RAM->VRAM move-in cost for promoted resident weights");

  // Returning to weights_on_disk=true hits the cached cold-load entry with zero move-in cost.
  rig.req.state.weights_on_disk = true;
  const UnifiedPlan p_disk2 = planner.plan(rig.req);
  check(p_disk2.ok && p_disk2.cache_hit && planner.wide_cache_hits() == 1,
        "weights_on_disk=true hits its own wide cache entry");
  check(p_disk2.move_in_ms == 0.0 && p_disk2.move_in.ms == 0.0,
        "cached weights_on_disk=true plan preserves zero move-in cost");
}

// Native KvIndexerSpec (QSA) unification + demand-paged active KV sizing in solve_decode_layout:
// 1) A 1M-capacity native-indexed model at active_ctx=32K bills only active bucket KV (~36K tokens), not 1M.
// 2) Under tight VRAM where hot MoE experts yield higher ms/byte than keeping sparse QSA KV in VRAM, the
//    planner places native QSA kv_exact in pinned Keep::host_read (NEVER pageable even under tight pinned budget).
// 3) Under ample VRAM, native QSA kv_exact stays Keep::resident.
void test_native_kv_indexer_qsa_unification_and_demand_paging() {
  constexpr int64_t kCap1M = 1048576;
  constexpr uint64_t kPlaneRow = 1024;  // 1 KiB/tok per plane -> 1 GiB/plane at 1M, 36 MiB/plane at 36K bucket
  auto qsa_manifest = [=](const ManifestRequest& mr) {
    ResourceManifest m;
    m.visits = 2;
    const int rows = std::max(1, mr.rows);
    const int64_t pos = std::max<int64_t>(mr.pos_begin, 0);
    const int64_t active = std::min<int64_t>(kCap1M, std::max<int64_t>(pos + rows, 1));
    auto add = [&](const char* name, ObjectKind kind, interfaces::ObjectOwner owner, uint64_t bytes, int part = 0,
                   double heat = 0.0) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = owner;
      o.part = part;
      o.scope = interfaces::default_object_scope(kind);
      o.session_id = o.scope == interfaces::ObjectScope::session ? mr.session_id : 0;
      o.bytes = bytes;
      o.persistent = (kind == ObjectKind::kv_exact);
      if (kind == ObjectKind::expert_group) {
        o.expert_first = uint32_t(part);
        o.expert_count = 1;
        o.prior_heat = heat;
      }
      return m.add_object(std::move(o));
    };
    const int embed = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 4 * kMiB);
    const int head = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 4 * kMiB);
    int dense[2], exp[2][4], kv_k[2], kv_v[2];
    for (int l = 0; l < 2; ++l) {
      dense[l] = add("dense", ObjectKind::dense_weights, {OwnerKind::layer, l}, 4 * kMiB);
      for (int e = 0; e < 4; ++e) {
        exp[l][e] = add("exp", ObjectKind::expert_group, {OwnerKind::layer, l}, 32 * kMiB, e, 1.0);
      }
      kv_k[l] = add("kv_k", ObjectKind::kv_exact, {OwnerKind::visit, l}, uint64_t(kCap1M) * kPlaneRow, 0);
      kv_v[l] = add("kv_v", ObjectKind::kv_exact, {OwnerKind::visit, l}, uint64_t(kCap1M) * kPlaneRow, 1);
    }
    ResourceStep se;
    se.kind = StepKind::embed;
    se.name = "embed";
    se.rows = rows;
    se.uses.push_back(StepUse{embed, 0, 4 * kMiB, Access::read});
    m.steps.push_back(std::move(se));
    interfaces::KvIndexerSpec qsa_idx;
    qsa_idx.name = "qsa-test";
    qsa_idx.bits_per_elem = 0;
    qsa_idx.block_tokens = 4;
    qsa_idx.keep_blocks = 64;  // sparse read: only 256 tokens/round (256 KiB/plane) vs 36 MiB active KV!
    qsa_idx.native = true;
    const int qsa_idx_id = int(m.kv_indexers.size());
    m.kv_indexers.push_back(qsa_idx);
    for (int l = 0; l < 2; ++l) {
      ResourceStep sl;
      sl.kind = StepKind::layer;
      sl.name = "layer";
      sl.visit = sl.physical_layer = l;
      sl.rows = rows;
      sl.uses.push_back(StepUse{dense[l], 0, 4 * kMiB, Access::read});
      for (int e = 0; e < 4; ++e) sl.uses.push_back(StepUse{exp[l][e], 0, 32 * kMiB, Access::read});
      sl.kv_indexer = qsa_idx_id;
      const uint64_t sparse_read = uint64_t(qsa_idx.rows_read_tokens(active, rows)) * kPlaneRow;
      StepUse uk{kv_k[l], 0, uint64_t(active) * kPlaneRow, Access::read_write, uint64_t(rows) * kPlaneRow, 0, 0,
                 uint64_t(pos) * kPlaneRow};
      uk.read_in_place_bytes = sparse_read;
      StepUse uv{kv_v[l], 0, uint64_t(active) * kPlaneRow, Access::read_write, uint64_t(rows) * kPlaneRow, 0, 0,
                 uint64_t(pos) * kPlaneRow};
      uv.read_in_place_bytes = sparse_read;
      sl.uses.push_back(uk);
      sl.uses.push_back(uv);
      m.steps.push_back(std::move(sl));
    }
    ResourceStep sh;
    sh.kind = StepKind::head;
    sh.name = "head";
    sh.rows = 1;
    sh.uses.push_back(StepUse{head, 0, 4 * kMiB, Access::read});
    m.steps.push_back(std::move(sh));
    return m;
  };

  HardwareSpeeds hw = test_speeds();
  hw.host_read_bytes_per_ms = double(50 * kMiB);
  hw.pcie_mapped_bytes_per_ms = double(50 * kMiB);
  hw.pcie_h2d_bytes_per_ms = double(50 * kMiB);
  hw.pcie_d2h_bytes_per_ms = double(50 * kMiB);
  hw.gpu_hbm_bytes_per_ms = double(800 * kMiB);

  PlanRequest req;
  req.speeds = &hw;
  req.build_manifest = qsa_manifest;
  req.estimate_step_work = [](const ResourceManifest& m, int s, int rows, int64_t) {
    StepWorkEstimate w;
    w.launch_count = 1;
    w.moe_top_k = 2;
    w.compute_flops = double(rows) * 1e4;
    (void)m;
    (void)s;
    return w;
  };
  req.work.rows = 1;
  req.work.max_ctx = kCap1M;
  req.work.is_decode_round = true;
  req.work.session_id = kSession;
  req.state.budgets.pinned_bytes = 512 * kMiB;
  req.state.budgets.ram_bytes = 2048 * kMiB;
  req.state.host_tiers_fixed = true;

  // Tight VRAM = 280 MiB: total weights = 16 MiB dense/embed/head + 256 MiB experts = 272 MiB.
  // Active KV at 32K (bucket 36K) = 4 planes * 36 MiB = 144 MiB (whereas full 1M KV would be 4,096 MiB!).
  // Moving sparse QSA KV (only 1 MiB/round PCIe read) to pinned host_read fits ALL 8 hot experts (256 MiB) in VRAM!
  req.state.budgets.device_bytes = 280 * kMiB;
  UnifiedPlanner planner;
  const UnifiedPlan p_tight = planner.solve_decode_layout(req, 32768);
  check(p_tight.ok, "1M-cap QSA model plans cleanly at 32K active context under 280 MiB VRAM");
  if (p_tight.ok && p_tight.manifest) {
    int kv_host_pinned = 0, kv_pageable = 0, kv_res = 0;
    for (const ResourceObject& o : p_tight.manifest->objects) {
      if (o.kind != ObjectKind::kv_exact) continue;
      const size_t id = size_t(o.id);
      if (p_tight.walk_plan.keep[id] == Keep::host_read) {
        if (id < p_tight.walk_plan.host_pageable.size() && p_tight.walk_plan.host_pageable[id]) ++kv_pageable;
        else ++kv_host_pinned;
      } else if (p_tight.walk_plan.keep[id] == Keep::resident) {
        ++kv_res;
      }
    }
    check(kv_host_pinned == 4 && kv_pageable == 0 && kv_res == 0,
          "tight VRAM places all 4 native QSA kv_exact planes in pinned host_read (never pageable)");
    check(p_tight.walk_result.host_peak_by_kind[size_t(ObjectKind::kv_exact)] < 200 * kMiB,
          "pinned host_read QSA KV bills demand-paged 36K active bytes (~144 MiB), not 4 GiB 1M capacity");
  }

  // A cached home serves the whole bucket. The manifest prices the sparse span at its end,
  // even if this solve was requested by the first token. The step model above is position-independent.
  const auto first = planner.solve_decode_layout(req, 1, /*use_cache=*/false);
  const auto later = planner.solve_decode_layout(req, 2048, /*use_cache=*/false);
  check(first.ok && later.ok && first.exec_ms > 0 && near(first.exec_ms, later.exec_ms),
        "native KV in-place bytes are priced for the layout's bucket at either entry position");
  const double sparse_ms = hw.price_host_read_ms(4 * 256 * kPlaneRow);
  hw.host_read_bytes_per_ms *= 2;
  hw.pcie_mapped_bytes_per_ms *= 2;
  const auto faster = planner.solve_decode_layout(req, 1, /*use_cache=*/false);
  hw.host_read_bytes_per_ms /= 2;
  hw.pcie_mapped_bytes_per_ms /= 2;
  check(faster.ok && near(first.exec_ms - faster.exec_ms, sparse_ms / 2),
        "doubling mapped bandwidth halves the cost of four sparse reads, independent of KV capacity");

  // Ample VRAM = 1024 MiB: all weights (272 MiB) + active QSA KV (144 MiB) fit comfortably -> QSA KV stays resident.
  req.state.budgets.device_bytes = 1024 * kMiB;
  const UnifiedPlan p_ample = planner.solve_decode_layout(req, 32768);
  check(p_ample.ok, "1M-cap QSA model plans cleanly under 1024 MiB VRAM");
  if (p_ample.ok && p_ample.manifest) {
    int kv_res = 0;
    for (const ResourceObject& o : p_ample.manifest->objects) {
      if (o.kind == ObjectKind::kv_exact && p_ample.walk_plan.keep[size_t(o.id)] == Keep::resident) ++kv_res;
    }
    check(kv_res == 4 && p_ample.held_peak_bytes < 512 * kMiB,
          "ample VRAM keeps native QSA kv_exact resident with demand-paged active peak (< 512 MiB, not 4 GiB)");
  }
}

}  // namespace

int main(int argc, char**) {
  flyx::test::print_passes = argc > 1;  // any argument: list every check
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_continuation_with_cut_and_tail();
  test_plain_request_split_by_shape();
  test_second_pass_refusal();
  test_refused_pass_shapes_never_fall_back();
  test_manual_and_solved_same_decisions_same_price();
  test_single_pass_reuses_the_entry_manifest();
  test_wide_cache_keys_host_facts();
  test_wide_cache_checks_every_pass();
  test_unfrozen_limits_priced_not_cached();
  test_short_active_layout();
  test_noncanonical_session_key_rebuilt();
  test_stay_carries_manifest();
  test_stay_trim_pinned_limit();
  test_manual_moves_off_with_manifest();
  test_prefill_policy_depth_domains();
  test_pass_manifest_reuse_across_probe();
  test_prefill_policy_walk_budget_exact_and_cut();
  test_prefill_policy_shared_budget_across_batches();
  test_prefill_policy_truncated_failure_not_proven();
  test_prefill_policy_wide_cache_keys();
  test_weights_on_disk_zero_move_in_and_cache_key();
  test_native_kv_indexer_qsa_unification_and_demand_paging();
  return flyx::test::finish("unified_prefill_pricing_test");
}
