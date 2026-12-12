// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The initial-load binding sequence of Engine::publish_load_resource_manifest (the default prefill branch), on a
// mock backend (pure CPU, no CUDA), driving the real PlanAllocator:
//   * the phase=4 seed of decode R_home carries no live-budget query and moves nothing;
//   * the load prefill plan is bound with the loop context's budget query (lctx.budget_for_shape), so prepare()
//     checks the walk of its actual pass shape against the live budgets before the backend is touched: a live
//     shrink, or a budget query that answers nothing (no quote), refuses it as rejected (no side effect, the
//     decode R_home fallback may publish);
//   * a rejected seed likewise falls back to publishing decode R_home;
//   * backend_unknown from the seed or the prefill prepare (set_resource_plan failed) stops the load at once:
//     no decode fallback, no retry, and the prepare's own diagnostic is preserved as the outcome's error;
//   * the healthy path publishes seed (phase 4) then prefill (phase 0), querying the budget once, for the
//     prefill plan's own shape (rows = the solved rows, pass_rows = the pass the first binding runs: the same
//     shape a non-narrowed execution-loop bind hands the allocator).
// The sequence helper below mirrors the engine branch's branching; Engine itself has no mock load harness, so
// the engine wiring (request construction, the planner gate above the seed) is covered by compilation and the
// allocator-level proofs here, not by driving a load.
#include <algorithm>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include "core/exec/plan_allocator.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"

namespace {

using namespace flyx;
using namespace flyx::interfaces;
using namespace flyx::plan;
using namespace flyx::exec;

int g_checks = 0;
int g_fails = 0;

void check_impl(bool ok, const char* expr, int line) {
  ++g_checks;
  if (!ok) {
    ++g_fails;
    std::fprintf(stderr, "FAIL load_bind_budget_test.cpp:%d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl(!!(expr), #expr, __LINE__)

constexpr uint64_t kMiB = 1ull << 20;
constexpr int kExperts = 4;
constexpr int64_t kCtx = 16384;
constexpr const char* kMockDiagnostic = "mock set_resource_plan refused (diagnostic-42)";

// One layer (dense + 4 experts), embed/head, one visit's K/V and the row results (as in plan_allocator_facts_test).
ResourceManifest tiny_manifest(const ManifestRequest& req) {
  ResourceManifest m;
  m.visits = 1;
  const int rows = std::max(req.rows, 1);
  const int64_t ctx = std::max<int64_t>(req.context, req.pos_begin + rows);
  struct Ids {
    int embed = -1, dense = -1, head = -1, kv = -1, rows = -1;
    int exp[kExperts] = {-1, -1, -1, -1};
  } ids;
  auto add = [&](const char* name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.part = part;
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact;
    if (kind == ObjectKind::expert_group) {
      o.expert_first = uint32_t(part);
      o.expert_count = 1;
    }
    return m.add_object(std::move(o));
  };
  ids.embed = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 4 * kMiB);
  ids.dense = add("L0.dense", ObjectKind::dense_weights, {OwnerKind::layer, 0}, 4 * kMiB);
  for (int e = 0; e < kExperts; ++e) ids.exp[e] = add("L0.exp", ObjectKind::expert_group, {OwnerKind::layer, 0}, 8 * kMiB, e);
  ids.head = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 4 * kMiB);
  ids.kv = add("V0.kv", ObjectKind::kv_exact, {OwnerKind::visit, 0}, uint64_t(ctx) * 1024ull);
  ids.rows = add("rows", ObjectKind::row_result, {OwnerKind::region, 0}, uint64_t(rows) * 8192ull);
  const uint64_t rb = m.objects[size_t(ids.rows)].bytes;
  {
    ResourceStep s;
    s.kind = StepKind::embed;
    s.name = "embed";
    s.rows = rows;
    s.uses.push_back(StepUse{ids.embed, 0, 4 * kMiB, Access::read});
    s.uses.push_back(StepUse{ids.rows, 0, rb, Access::write, rb});
    m.steps.push_back(std::move(s));
  }
  {
    ResourceStep s;
    s.kind = StepKind::layer;
    s.name = "v0";
    s.visit = 0;
    s.physical_layer = 0;
    s.rows = rows;
    s.uses.push_back(StepUse{ids.rows, 0, rb, Access::read_write, rb});
    s.uses.push_back(StepUse{ids.dense, 0, 4 * kMiB, Access::read});
    s.uses.push_back(StepUse{ids.kv, 0, m.objects[size_t(ids.kv)].bytes,
                             req.pos_begin > 0 ? Access::read_write : Access::write, uint64_t(rows) * 1024ull});
    for (int e = 0; e < kExperts; ++e) s.uses.push_back(StepUse{ids.exp[e], 0, 8 * kMiB, Access::read});
    m.steps.push_back(std::move(s));
  }
  {
    ResourceStep s;
    s.kind = StepKind::head;
    s.name = "head";
    s.rows = 1;
    s.uses.push_back(StepUse{ids.rows, 0, rb, Access::read});
    s.uses.push_back(StepUse{ids.head, 0, 4 * kMiB, Access::read});
    m.steps.push_back(std::move(s));
  }
  return m;
}

ManifestRequest solved_request(int phase, int rows) {
  ManifestRequest mr;
  mr.phase = phase == 1 ? ManifestPhase::decode : ManifestPhase::prefill;
  mr.rows = phase == 1 ? 1 : rows;
  mr.pass_rows = mr.rows;
  mr.round_rows = 1;
  mr.context = kCtx;
  return mr;
}

// A planner-shaped plan carrying its manifest, request and walk as the planner's solves do (attach_solved), or —
// with_manifest=false — only its walk plan (decisions by key, projected onto the manifest prepare builds).
UnifiedPlan make_plan(int phase, int rows, const std::vector<int>& resident_experts, uint64_t layout_hash,
                      bool with_manifest = true) {
  const ManifestRequest mr = solved_request(phase, rows);
  const ResourceManifest m = tiny_manifest(mr);
  UnifiedPlan p;
  p.ok = true;
  p.phase = phase;
  p.layout_hash = layout_hash;
  p.shape.rows = rows;
  p.shape.pass_rows = rows;
  p.walk_plan = floor_plan(m);
  const auto keep_resident = [&](const char* name, int part) {
    for (const auto& o : m.objects)
      if (o.name == name && (o.kind != ObjectKind::expert_group || int(o.expert_first) == part)) {
        p.walk_plan.keep[size_t(o.id)] = Keep::resident;
        p.resident_keys.insert(o.key);
      }
  };
  keep_resident("embed", 0);
  keep_resident("L0.dense", 0);
  keep_resident("head", 0);
  for (int e : resident_experts) keep_resident("L0.exp", e);
  for (const auto& o : m.objects) {
    if (o.name == "V0.kv") p.walk_plan.keep[size_t(o.id)] = Keep::resident;
    if (o.name == "rows") p.walk_plan.keep[size_t(o.id)] = phase == 1 ? Keep::lent : Keep::streamed;
  }
  LayerResidency2D lr;
  lr.physical_layer = 0;
  lr.resident_experts = int(resident_experts.size());
  lr.total_experts = kExperts;
  p.layers = {lr};
  if (!with_manifest) return p;
  p.manifest = std::make_shared<ResourceManifest>(m);
  p.manifest_req = mr;
  PassWalkContract c;
  c.phase = phase;
  const WalkOptions o = pass_walk_options(c);
  p.walk_result = walk(m, p.walk_plan, o);
  p.walk_arena_mask = o.stream_arena_kind_mask;
  p.walk_include_lent = o.include_lent_in_arena;
  p.walk_granule_bytes = o.held_granule_bytes;
  p.host_read_keys.clear();
  p.host_compute_keys.clear();
  p.off_gpu_keys.clear();
  for (const auto& o2 : m.objects) {
    const Keep k = p.walk_plan.keep[size_t(o2.id)];
    if (k == Keep::host_read || k == Keep::streamed) p.off_gpu_keys.insert(o2.key);
  }
  return p;
}

struct MockBackend {
  int calls = 0;              // every set_resource_plan attempt
  int fail_on_call = 0;       // 1-based attempt to refuse; 0: never
  std::vector<uint32_t> phases;  // phases of successful publishes, in order
};

int mock_set_resource_plan(flyx_bmodel* bm, const flyx_resource_plan* plan) {
  auto* mock = reinterpret_cast<MockBackend*>(bm);
  ++mock->calls;
  if (mock->fail_on_call == mock->calls) return -1;
  mock->phases.push_back(plan ? plan->phase : 99u);
  return 0;
}

const char* mock_last_error() { return kMockDiagnostic; }

// A live-budget query (the lctx.budget_for_shape stand-in) that counts its queries and records the asked shape.
struct BudgetProbe {
  int queries = 0;
  std::optional<PrefillBudgets> answer;
  HandPlanShape last{};
  BudgetForShapeQueryFn fn() {
    return [this](const HandPlanShape& s) {
      ++queries;
      last = s;
      return answer;
    };
  }
};

PrefillBudgets device_budget(uint64_t bytes) {
  PrefillBudgets b;
  b.device_bytes = bytes;
  return b;
}

struct Fixture {
  MockBackend mock;
  flyx_backend_api api{};
  PlanAllocator alloc;
  int refuse_decode_manifests = 0;  // the next N decode manifests the builder refuses (seed-rejected case)
  Fixture() {
    api.abi_version = FLYX_BACKEND_ABI_VERSION;
    api.struct_size = sizeof(flyx_backend_api);
    api.set_resource_plan = mock_set_resource_plan;
    api.last_error = mock_last_error;
  }
  // An AllocateRequest as make_base_areq builds it: the budget query reaches only a real prefill bind.
  AllocateRequest req(const UnifiedPlan* p, bool seed_only, bool include_lent,
                      const BudgetForShapeQueryFn& budget_for_shape = {}) {
    AllocateRequest r;
    r.api = &api;
    r.bmodel = reinterpret_cast<flyx_bmodel*>(&mock);
    r.plan = p;
    r.work.rows = p->phase == 1 ? 1 : std::max(p->shape.rows, 1);
    r.work.pos_begin = 0;
    r.work.max_ctx = kCtx;
    r.work.is_decode_round = p->phase == 1;
    r.seed_only = seed_only;
    r.include_lent_in_arena = include_lent;
    if (!seed_only && p->phase == 0) r.budget_for_shape = budget_for_shape;
    r.build_manifest = [this](const ManifestRequest& mr) {
      if (mr.phase == ManifestPhase::decode && refuse_decode_manifests > 0) {
        --refuse_decode_manifests;
        ResourceManifest refused;
        refused.refusal = "mock decode manifest refused";
        return refused;
      }
      return tiny_manifest(mr);
    };
    return r;
  }
};

struct LoadOutcome {
  bool ok = false;
  bool into_prefill = false;  // the load bound the prefill layout (phase 0)
  PrepareFailure failure = PrepareFailure::none;
  std::string error;
  bool prefill_budget_checked = false;
};

// The engine branch's sequence for an eligible load prefill plan: seed decode R_home (phase 4, no budget query),
// prepare the prefill with the live budget query, and publish decode R_home (phase 1, no budget query) only as
// the fallback for a prepare refused before the backend was touched. backend_unknown fails at once, keeping the
// failing prepare's diagnostic and publishing nothing further.
LoadOutcome load_into_prefill(Fixture& f, const UnifiedPlan& home, const UnifiedPlan& pf,
                              const BudgetForShapeQueryFn& budget_for_shape) {
  LoadOutcome out;
  const PreparedExecution seed = f.alloc.prepare(f.req(&home, /*seed_only=*/true, /*include_lent=*/false));
  if (!seed.ok) {
    if (seed.failure == PrepareFailure::backend_unknown) {
      out.failure = seed.failure;
      out.error = std::string("initial decode seed resource plan failed: ") + seed.error;
      return out;
    }
    // rejected: fall through to the decode fallback below
  } else {
    const PreparedExecution pf_prep =
        f.alloc.prepare(f.req(&pf, /*seed_only=*/false, /*include_lent=*/true, budget_for_shape));
    out.prefill_budget_checked = pf_prep.budget_checked;
    if (pf_prep.ok) {
      out.ok = true;
      out.into_prefill = true;
      return out;
    }
    if (pf_prep.failure == PrepareFailure::backend_unknown) {
      out.failure = pf_prep.failure;
      out.error = std::string("initial load prefill resource plan failed: ") + pf_prep.error;
      return out;
    }
    // rejected: fall through (nothing was published for the prefill pass)
  }
  const PreparedExecution dec = f.alloc.prepare(f.req(&home, /*seed_only=*/false, /*include_lent=*/false));
  if (!dec.ok) {
    out.failure = dec.failure;
    out.error = std::string("initial unified decode R_home failed: ") + dec.error;
    return out;
  }
  out.ok = true;
  return out;
}

UnifiedPlan home_plan() { return make_plan(1, 1, {0, 1}, 0xB0BE); }

// A multi-pass load prefill solve: rows over the whole target, pass_rows the width each pass (and the first
// binding) runs.
UnifiedPlan load_prefill_plan() {
  UnifiedPlan pf = make_plan(0, 4096, {0, 1}, 0x10AD);
  pf.shape.rows = 16384;
  pf.shape.pass_rows = 4096;
  return pf;
}

// Healthy: seed (phase 4) then the prefill bind (phase 0); the budget is queried once, for the plan's own shape.
void test_healthy_load() {
  Fixture f;
  const UnifiedPlan home = home_plan();
  const UnifiedPlan pf = load_prefill_plan();
  BudgetProbe probe;
  probe.answer = device_budget(1ull << 40);
  const LoadOutcome out = load_into_prefill(f, home, pf, probe.fn());
  CHECK(out.ok && out.into_prefill && out.failure == PrepareFailure::none);
  CHECK(out.prefill_budget_checked);
  CHECK(f.mock.calls == 2 && f.mock.phases == std::vector<uint32_t>({4u, 0u}));
  CHECK(probe.queries == 1 && probe.last.rows == 16384 && probe.last.pass_rows == 4096);
  CHECK(f.alloc.active_phase() == 0 && f.alloc.active_layout_hash() == 0x10AD);
}

// Live shrink since the solve: the prefill walk exceeds the budgets now, so it is rejected before the backend
// is touched (no phase-0 publish) and the load falls back to decode R_home — whose bind gets no budget query.
void test_live_shrink_refuses_prefill() {
  Fixture f;
  const UnifiedPlan home = home_plan();
  const UnifiedPlan pf = load_prefill_plan();
  BudgetProbe probe;
  probe.answer = device_budget(1);  // would refuse anything checked
  const LoadOutcome out = load_into_prefill(f, home, pf, probe.fn());
  CHECK(out.ok && !out.into_prefill);
  CHECK(out.prefill_budget_checked);
  CHECK(f.mock.calls == 2 && f.mock.phases == std::vector<uint32_t>({4u, 1u}));
  CHECK(probe.queries == 1 && probe.last.rows == 16384 && probe.last.pass_rows == 4096);
  CHECK(f.alloc.active_phase() == 1 && f.alloc.active_layout_hash() == 0xB0BE);
}

// No quote: the budget query answers nothing, which is an error, never a pass — the prefill is not published and
// the decode fallback runs, as for any other rejected (side-effect-free) refusal.
void test_unknown_budget_refuses_prefill() {
  Fixture f;
  const UnifiedPlan home = home_plan();
  const UnifiedPlan pf = load_prefill_plan();
  BudgetProbe probe;
  probe.answer = std::nullopt;
  const LoadOutcome out = load_into_prefill(f, home, pf, probe.fn());
  CHECK(out.ok && !out.into_prefill);
  CHECK(f.mock.calls == 2 && f.mock.phases == std::vector<uint32_t>({4u, 1u}));
  CHECK(probe.queries == 1);
  CHECK(f.alloc.active_phase() == 1);
}

// backend_unknown on the prefill: its set_resource_plan call failed, so the load stops there — no decode
// fallback publish, no retry — and the outcome carries the prepare's diagnostic verbatim (prefixed only).
void test_prefill_backend_unknown_stops() {
  Fixture f;
  f.mock.fail_on_call = 2;  // the seed (call 1) succeeds; the prefill publish (call 2) fails
  const UnifiedPlan home = home_plan();
  const UnifiedPlan pf = load_prefill_plan();
  BudgetProbe probe;
  probe.answer = device_budget(1ull << 40);
  const LoadOutcome out = load_into_prefill(f, home, pf, probe.fn());
  CHECK(!out.ok && !out.into_prefill && out.failure == PrepareFailure::backend_unknown);
  CHECK(out.error.find("initial load prefill resource plan failed: ") == 0);
  CHECK(out.error.find(kMockDiagnostic) != std::string::npos);
  CHECK(f.mock.calls == 2 && f.mock.phases == std::vector<uint32_t>({4u}));  // never a decode retry
  CHECK(f.alloc.active_weights() == nullptr && f.alloc.active_phase() == -1);  // residency unknown
}

// backend_unknown on the seed: the load stops at the seed — no prefill attempt, no decode fallback — keeping
// the seed's diagnostic.
void test_seed_backend_unknown_stops() {
  Fixture f;
  f.mock.fail_on_call = 1;  // the seed publish itself fails
  const UnifiedPlan home = home_plan();
  const UnifiedPlan pf = load_prefill_plan();
  BudgetProbe probe;
  probe.answer = device_budget(1ull << 40);
  const LoadOutcome out = load_into_prefill(f, home, pf, probe.fn());
  CHECK(!out.ok && !out.into_prefill && out.failure == PrepareFailure::backend_unknown);
  CHECK(out.error.find("initial decode seed resource plan failed: ") == 0);
  CHECK(out.error.find(kMockDiagnostic) != std::string::npos);
  CHECK(f.mock.calls == 1 && f.mock.phases.empty());  // no prefill attempt, no publish after the unknown failure
  CHECK(probe.queries == 0);                          // the seed never queries a budget
  CHECK(f.alloc.active_weights() == nullptr);
}

// A rejected seed (the model refuses its manifest before anything binds) has no side effect: the load falls
// back to publishing decode R_home, exactly as a rejected prefill does.
void test_seed_rejected_falls_back_to_decode() {
  Fixture f;
  f.refuse_decode_manifests = 1;
  const UnifiedPlan home = make_plan(1, 1, {0, 1}, 0xB0BE, /*with_manifest=*/false);
  const UnifiedPlan pf = load_prefill_plan();
  BudgetProbe probe;
  probe.answer = device_budget(1ull << 40);
  const LoadOutcome out = load_into_prefill(f, home, pf, probe.fn());
  CHECK(out.ok && !out.into_prefill);
  CHECK(f.mock.calls == 1 && f.mock.phases == std::vector<uint32_t>({1u}));
  CHECK(probe.queries == 0);  // neither the seed nor the decode fallback is budget-checked
  CHECK(f.alloc.active_phase() == 1);
}

}  // namespace

int main() {
  test_healthy_load();
  test_live_shrink_refuses_prefill();
  test_unknown_budget_refuses_prefill();
  test_prefill_backend_unknown_stops();
  test_seed_backend_unknown_stops();
  test_seed_rejected_falls_back_to_decode();
  std::printf("load_bind_budget_test: %d checks, %d failures\n", g_checks, g_fails);
  return g_fails == 0 ? 0 : 1;
}
