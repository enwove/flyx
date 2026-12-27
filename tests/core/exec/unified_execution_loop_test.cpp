// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for UnifiedExecutionLoop, UnifiedPlanner (2D offload without horizon), PlanAllocator,
// HardwareSpeeds + SpeedFeedbackQueue, and ObjectScope + BoundModelTree session binding.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/execution_loop.h"
#include "core/exec/hardware_probe_registry.h"
#include "core/exec/plan_allocator.h"
#include "core/interfaces/atomic_file.h"
#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/budget.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/steady_knapsack_dp.h"
#include "core/plan/step_work.h"
#include "core/plan/unified_planner.h"
#include "tests/common/check.h"
#include "tests/common/exec_fixtures.h"
#include "tests/common/one_pass_prompt.h"

namespace {

using namespace flyx;
using namespace flyx::interfaces;
using namespace flyx::plan;
using namespace flyx::exec;

// Synthetic MoE + looped model (2 looped core layers visited 2x + 1 larger coda layer visited 1x)
// that mirrors Inkling/Qwen3.5/Llama 2D offload structure purely in memory without touching a GGUF or GPU.
ResourceManifest build_synthetic_moe_manifest(const ManifestRequest& req, int n_groups = 8,
                                              uint64_t core_group_bytes = 64ull << 20,
                                              uint64_t coda_group_bytes = 128ull << 20) {
  ResourceManifest m;
  m.visits = 5;
  const int rows = std::max(req.rows, 1);
  const int64_t ctx = std::max<int64_t>(req.context, rows);

  auto add_obj = [&](std::string name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part = 0,
                     int exp_first = 0, int exp_cnt = 0) -> int {
    ResourceObject o;
    o.kind = kind;
    o.owner = owner;
    o.part = part;
    o.scope = default_object_scope(kind);
    o.session_id = (o.scope == ObjectScope::session) ? req.session_id : 0;
    o.name = std::move(name);
    o.bytes = bytes;
    o.expert_first = exp_first;
    o.expert_count = exp_cnt;
    o.persistent = (kind == ObjectKind::kv_exact || kind == ObjectKind::kv_draft ||
                    kind == ObjectKind::recurrent_state);
    return m.add_object(std::move(o));
  };

  const int n_chunks =
      (req.order == ManifestOrder::layer_by_layer && req.sub_rows > 0 && req.sub_rows < rows)
          ? (rows + req.sub_rows - 1) / req.sub_rows
          : 1;
  const int emb_id = add_obj("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 32ull << 20);
  const int head_id = add_obj("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 32ull << 20);
  const int row_id =
      add_obj("rows", ObjectKind::row_result, {OwnerKind::region, 0}, uint64_t(rows) * 4096ull * 2ull);
  m.objects[size_t(row_id)].slices = n_chunks;

  int dense_id[3] = {};
  std::vector<int> exp_ids[3];
  for (int p = 0; p < 3; ++p) {
    dense_id[p] = add_obj("L" + std::to_string(p) + ".dense", ObjectKind::dense_weights, {OwnerKind::layer, p},
                          32ull << 20);
    const uint64_t gbytes = (p < 2) ? core_group_bytes : coda_group_bytes;
    for (int g = 0; g < n_groups; ++g) {
      exp_ids[p].push_back(add_obj("L" + std::to_string(p) + ".exp." + std::to_string(g), ObjectKind::expert_group,
                                   {OwnerKind::layer, p}, gbytes, g, g * 8, 8));
    }
  }
  int kv_id[5] = {};
  int kv_draft_id[5] = {-1, -1, -1, -1, -1};
  const uint64_t kv_bytes = std::max<uint64_t>(uint64_t(ctx) * 4096ull, 1ull << 20);
  const uint64_t draft_bytes = std::max<uint64_t>(uint64_t(ctx) * 1024ull, 1ull << 20);
  const int64_t active_ctx =
      (req.phase == ManifestPhase::decode && req.pos_begin > 0) ? std::min<int64_t>(ctx, req.pos_begin + rows) : ctx;
  const uint64_t active_kv_bytes = std::max<uint64_t>(uint64_t(active_ctx) * 4096ull, 4096ull);
  const uint64_t active_draft_bytes = std::max<uint64_t>(uint64_t(active_ctx) * 1024ull, 1024ull);
  const double sparse_ratio = op_sizing::kv_indexer_sparse_read_ratio(active_ctx, 2);
  for (int v = 0; v < 5; ++v) {
    kv_id[v] = add_obj("V" + std::to_string(v) + ".kv", ObjectKind::kv_exact, {OwnerKind::visit, v}, kv_bytes);
    // Global attention visits (0, 2, 4) declare a rebuildable 2-bit kv_draft indexer; visits (1, 3) are SWA.
    if (req.kv_draft && (v % 2 == 0)) {
      kv_draft_id[v] =
          add_obj("V" + std::to_string(v) + ".kv_draft", ObjectKind::kv_draft, {OwnerKind::visit, v}, draft_bytes);
    }
  }

  // Embed step (produces all row slices)
  {
    ResourceStep s;
    s.kind = StepKind::embed;
    s.name = "embed";
    s.rows = rows;
    s.uses.push_back(StepUse{emb_id, 0, m.objects[size_t(emb_id)].bytes, Access::read, 0, uint64_t(rows) * 4096ull});
    for (int c = 0; c < n_chunks; ++c) {
      const int c_rows = (n_chunks > 1) ? std::min(req.sub_rows, rows - c * req.sub_rows) : rows;
      const uint64_t cb = uint64_t(c_rows) * 4096ull * 2ull;
      s.uses.push_back(StepUse{row_id, c, cb, Access::write, cb, 0, uint64_t(c) * uint64_t(std::max(req.sub_rows, 1)) * 4096ull * 2ull,
                               uint64_t(c) * uint64_t(std::max(req.sub_rows, 1)) * 4096ull * 2ull});
    }
    m.steps.push_back(std::move(s));
  }

  // 5 visits: physical layers {0, 1, 0, 1, 2}
  const int visit_phys[5] = {0, 1, 0, 1, 2};
  for (int v = 0; v < 5; ++v) {
    const int p = visit_phys[v];
    for (int c = 0; c < n_chunks; ++c) {
      const int c_rows = (n_chunks > 1) ? std::min(req.sub_rows, rows - c * req.sub_rows) : rows;
      const uint64_t cb = uint64_t(c_rows) * 4096ull * 2ull;
      const uint64_t off = (n_chunks > 1) ? uint64_t(c) * uint64_t(req.sub_rows) * 4096ull * 2ull : 0ull;
      ResourceStep s;
      s.kind = StepKind::layer;
      s.name = "v" + std::to_string(v) + ".c" + std::to_string(c);
      s.visit = v;
      s.physical_layer = p;
      s.slice = c;
      s.rows = c_rows;
      s.workspace_bytes = uint64_t(c_rows) * 8192ull;
      s.uses.push_back(StepUse{row_id, c, cb, Access::read_write, cb, 0, off, off});
      s.uses.push_back(StepUse{dense_id[p], 0, m.objects[size_t(dense_id[p])].bytes, Access::read, 0, 0});
      const bool visit_indexed = (req.phase == ManifestPhase::decode) && req.kv_indexed && kv_draft_id[v] >= 0;
      const uint64_t kv_use_b = (req.phase == ManifestPhase::decode) ? active_kv_bytes : m.objects[size_t(kv_id[v])].bytes;
      const uint64_t sparse_in_place =
          visit_indexed ? std::max<uint64_t>(4096ull, uint64_t(std::ceil(double(kv_use_b) * sparse_ratio))) : 0ull;
      s.uses.push_back(StepUse{kv_id[v], 0, kv_use_b, req.pos_begin > 0 ? Access::read_write : Access::write,
                               uint64_t(c_rows) * 4096ull, sparse_in_place});
      if (visit_indexed) {
        s.uses.push_back(StepUse{kv_draft_id[v], 0, active_draft_bytes, Access::read_write,
                                 uint64_t(c_rows) * 1024ull, 0});
      }
      for (int eid : exp_ids[p]) {
        const uint64_t ob = m.objects[size_t(eid)].bytes;
        const uint64_t rip = std::min<uint64_t>(ob, uint64_t(c_rows) * (4ull << 20));
        s.uses.push_back(StepUse{eid, 0, ob, Access::read, 0, rip});
      }
      m.steps.push_back(std::move(s));
    }
  }

  // Head step (reads last slice)
  {
    ResourceStep s;
    s.kind = StepKind::head;
    s.name = "head";
    s.rows = 1;
    const int last_c = n_chunks - 1;
    const int last_rows = (n_chunks > 1) ? std::min(req.sub_rows, rows - last_c * req.sub_rows) : rows;
    const uint64_t last_b = uint64_t(last_rows) * 4096ull * 2ull;
    const uint64_t last_off = (n_chunks > 1) ? uint64_t(last_c) * uint64_t(req.sub_rows) * 4096ull * 2ull : 0ull;
    s.uses.push_back(StepUse{row_id, last_c, last_b, Access::read, 0, 0, last_off, 0});
    s.uses.push_back(StepUse{head_id, 0, m.objects[size_t(head_id)].bytes, Access::read, 0, 0});
    m.steps.push_back(std::move(s));
  }
  return m;
}

flyx::test::StubModel make_synthetic_model() {
  return flyx::test::StubModel([](const ManifestRequest& req) { return build_synthetic_moe_manifest(req); },
                               "synthetic_moe", /*with_tree=*/true, /*with_region=*/true);
}

HardwareSpeeds make_test_speeds() { return flyx::test::default_test_speeds(/*with_cpu_cold=*/true); }

// Mock backend counting set_resource_plan invocations (verifies steady decode fast-path skips backend calls).
struct MockBackendState {
  int set_plan_calls = 0;
  int last_phase = -1;
  std::vector<flyx_expert_move> moves;  // experts that changed places and the core has not taken
  int moves_calls = 0;
  int cache_layers = 0;  // the bound decode plan's layers with an expert cache
};

int mock_enter_prefill(flyx_bmodel* bm, const flyx_res_pass_plan* plan) {
  auto* st = reinterpret_cast<MockBackendState*>(bm);
  ++st->set_plan_calls;
  st->last_phase = plan ? 0 : -1;
  return 0;
}
int mock_enter_decode(flyx_bmodel* bm, const flyx_res_pass_plan* plan) {
  auto* st = reinterpret_cast<MockBackendState*>(bm);
  ++st->set_plan_calls;
  st->last_phase = plan ? 1 : -1;
  return 0;
}

void test_scope_and_session_binding() {
  CHECK(default_object_scope(ObjectKind::dense_weights) == ObjectScope::shared);
  CHECK(default_object_scope(ObjectKind::expert_group) == ObjectScope::shared);
  CHECK(default_object_scope(ObjectKind::kv_exact) == ObjectScope::session);
  CHECK(default_object_scope(ObjectKind::kv_draft) == ObjectScope::session);
  CHECK(default_object_scope(ObjectKind::recurrent_state) == ObjectScope::session);
  CHECK(default_object_scope(ObjectKind::row_result) == ObjectScope::pass);
  CHECK(default_object_scope(ObjectKind::feature_tap) == ObjectScope::pass);

  // Shared keys ignore session_id; session keys are distinct across sessions and preserve legacy key when session_id==0.
  const ObjectOwner v0{OwnerKind::visit, 0};
  const uint64_t kv_s0 = scoped_object_key(ObjectKind::kv_exact, v0, 0, ObjectScope::session, 0);
  const uint64_t kv_legacy = default_object_key(ObjectKind::kv_exact, v0, 0);
  const uint64_t kv_s1 = scoped_object_key(ObjectKind::kv_exact, v0, 0, ObjectScope::session, 1);
  const uint64_t kv_s2 = scoped_object_key(ObjectKind::kv_exact, v0, 0, ObjectScope::session, 2);
  CHECK(kv_s0 == kv_legacy);
  CHECK(kv_s1 != kv_s0);
  CHECK(kv_s2 != kv_s1);

  const ObjectOwner l0{OwnerKind::layer, 0};
  const uint64_t w_s1 = scoped_object_key(ObjectKind::dense_weights, l0, 0, ObjectScope::shared, 1);
  const uint64_t w_s2 = scoped_object_key(ObjectKind::dense_weights, l0, 0, ObjectScope::shared, 2);
  CHECK(w_s1 == w_s2);

  auto model = make_synthetic_model();
  SessionBinding s1;
  s1.session_id = 42;
  s1.pos_begin = 65536;
  s1.context_cap = 131072;
  s1.kv_draft = true;
  const BoundModelTree bm = model.bind_session(s1);
  CHECK(bm.valid());
  const ManifestRequest mr = bm.make_request(32768, /*is_decode=*/false, ManifestOrder::layer_by_layer, 4096, 32768);
  CHECK(mr.pos_begin == 65536);
  CHECK(mr.context == 131072);
  CHECK(mr.session_id == 42);
  CHECK(mr.kv_draft);
}

// The request every solve starts from takes each of the loop context's inputs, sizes manifests on the bound session's
// K/V geometry (a manifest request that carries its own keeps it) and gives a hand plan to prompt passes alone.
void test_plan_request_from_loop_context() {
  HardwareSpeeds sp;
  ExpertHeatTable heat;
  HandPlan hand;
  std::vector<std::shared_ptr<const SessionKvGeometry>> built;
  PromptTouchTable touch;
  LoopContext ctx;
  ctx.speeds = &sp;
  ctx.expert_heat = &heat;
  ctx.prompt_touch = &touch;
  ctx.hand_plan_override = &hand;
  ctx.model_name = "synthetic";
  ctx.dense_cpu_fits.resize(3);
  ctx.reusable_tree_manifest = true;
  ctx.estimate_step_work = [](const ResourceManifest&, int, int, int64_t) {
    StepWorkEstimate w;
    w.launch_count = 7;
    return w;
  };
  ctx.budget_for_shape = [](const HandPlanShape& sh) -> std::optional<PrefillBudgets> {
    return PrefillBudgets{uint64_t(sh.rows), 2, 3};
  };
  ctx.build_manifest = [&](const ManifestRequest& mr) {
    built.push_back(mr.kv_geometry);
    return ResourceManifest{};
  };

  auto geometry = std::make_shared<SessionKvGeometry>();
  geometry->kv_cap = 4096;
  BoundModelTree bound;
  bound.session.kv_geometry = geometry;
  WorkBatch prompt;
  prompt.rows = 512;
  prompt.session_id = 9;
  WorkBatch round = prompt;
  round.rows = 1;
  round.is_decode_round = true;

  const PlanRequest pf = make_plan_request(ctx, &bound, prompt), dec = make_plan_request(ctx, &bound, round);
  for (const PlanRequest* r : {&pf, &dec}) {
    CHECK(r->bound_model == &bound && r->speeds == &sp && r->expert_heat == &heat);
    CHECK(r->dense_cpu_fits.size() == 3 && r->model_name == "synthetic" && r->reusable_tree_manifest);
    CHECK(r->work.session_id == 9);
    CHECK(r->estimate_step_work(ResourceManifest{}, 0, 1, 1).launch_count == 7);
    CHECK(r->budget_for_shape(HandPlanShape{64})->device_bytes == 64);
  }
  CHECK(pf.work.rows == 512 && !pf.work.is_decode_round && pf.hand_plan_override == &hand);
  CHECK(dec.work.rows == 1 && dec.work.is_decode_round && !dec.hand_plan_override);

  ManifestRequest own;
  own.kv_geometry = std::make_shared<SessionKvGeometry>();
  pf.build_manifest(ManifestRequest{});
  pf.build_manifest(own);
  make_plan_request(ctx, nullptr, prompt).build_manifest(ManifestRequest{});
  CHECK(built.size() == 3 && built[0] == geometry && built[1] == own.kv_geometry && !built[2]);
}

void test_2d_decode_layout_prioritizes_high_density_layers() {
  auto model = make_synthetic_model();
  HardwareSpeeds speeds = make_test_speeds();
  UnifiedPlanner planner;

  // Budget = 1.4 GiB: fits all 3 dense layers (96 MiB) + head/embed (64 MiB) + KV (~40 MiB) + all 16 core expert
  // groups (2 layers x 8 groups x 64 MiB = 1024 MiB), leaving room for only ~1 coda group (128 MiB) instead of
  // starving the 2x-visited core layers!
  PlanRequest req;
  req.speeds = &speeds;
  req.build_manifest = [&](const ManifestRequest& mr) { return model.resource_manifest(mr); };
  req.state.budgets.device_bytes = 1400ull << 20;
  req.state.budgets.pinned_bytes = 4096ull << 20;
  req.state.budgets.ram_bytes = 8192ull << 20;
  req.work.rows = 1;
  req.work.max_ctx = 8192;
  req.work.is_decode_round = true;
  req.work.allow_host_compute = true;

  const UnifiedPlan decode_plan = planner.solve_decode_layout(req, 8192);
  CHECK(decode_plan.ok);
  CHECK(decode_plan.is_decode_layout);
  CHECK(decode_plan.phase == 1);
  CHECK(decode_plan.layers.size() == 7);  // embed + 5 visits + head
  // All dense layers resident (height axis kept whole for fast decode).
  for (size_t i = 1; i <= 5; ++i) CHECK(decode_plan.layers[i].dense_on_device);
  // Looped core visits (visits 0..3 -> layers 0,1) should hold MORE resident experts than coda visit 4 (layer 2).
  CHECK(decode_plan.layers[1].resident_experts > decode_plan.layers[5].resident_experts);
  CHECK(decode_plan.layers[1].resident_experts == 64);  // all 8 groups x 8 experts resident on high-density core!
  CHECK(decode_plan.layers[5].cold_on_cpu);             // cold coda experts assigned to host_compute!

  // Second call at ctx 7900 (same 8K bucket as 8192) hits home cache immediately.
  const UnifiedPlan decode_plan2 = planner.solve_decode_layout(req, 7900);
  CHECK(decode_plan2.ok);
  CHECK(decode_plan2.layout_hash == decode_plan.layout_hash);
  CHECK(planner.decode_layout_cache_hits() >= 1);
}

void test_unified_loop_prefill_to_steady_decode_no_horizon() {
  auto model = make_synthetic_model();
  HardwareSpeeds speeds = make_test_speeds();
  SpeedFeedbackQueue feedback_q;
  UnifiedPlanner planner;
  PlanAllocator allocator;

  MockBackendState mock_bm{};
  flyx_backend_api mock_api = flyx::test::make_mock_resource_api(mock_enter_prefill, mock_enter_decode);

  PublishOverhead publish;
  PromptTouchTable touch;
  LoopContext lctx;
  lctx.api = &mock_api;
  lctx.publish_overhead = &publish;
  lctx.prompt_touch = &touch;
  lctx.bmodel = reinterpret_cast<flyx_bmodel*>(&mock_bm);
  lctx.model = &model;
  lctx.planner = &planner;
  lctx.allocator = &allocator;
  lctx.speeds = &speeds;
  lctx.feedback_queue = &feedback_q;
  lctx.model_name = "synthetic_moe";
  uint64_t device_bytes = 1900ull << 20;
  lctx.snapshot_state = [&](const WorkBatch&) {
    RuntimeStateSnapshot st;
    // As in the engine, the allocator alone supplies the active layout.
    st.budgets.device_bytes = device_bytes;
    st.budgets.pinned_bytes = 4096ull << 20;
    st.budgets.ram_bytes = 8192ull << 20;
    st.max_prefill_rows = 8192;
    st.min_shape_rows = 512;
    return st;
  };

  SessionBinding sb;
  sb.session_id = 7;
  sb.pos_begin = 0;
  sb.context_cap = 16384;

  UnifiedExecutionLoop loop;
  loop.bind(lctx, sb);

  // One request through the loop as Generation drives it: 1 wide prefill pass (4096 rows), then 10 decode rounds,
  // each step prepared, executed (here: its metrics made up) and observed.
  WorkBatch init;
  init.rows = 4096;
  init.pos_begin = 0;
  init.max_ctx = 16384;
  init.session_id = 7;
  init.is_decode_round = false;

  int prefill_steps = 0;
  int decode_steps = 0;
  // Preview the exact initial work. The first real prepare must still publish the layout.
  PrefillPreview preview;
  const auto dry = loop.prepare_step(init, {}, &preview);
  CHECK(dry.ok && !dry.allocated.ok);
  CHECK(mock_bm.set_plan_calls == 0);
  planner.clear_cache();  // require an independent solve when comparing the real step
  int set_plans_after_first_decode = 0;

  bool ok = true;
  for (WorkBatch w = init; ok && decode_steps < 10;) {
    const PreparedStep prep = loop.prepare_step(w);
    if (!prep.ok) {
      std::fprintf(stderr, "prepare_step error: %s\n", prep.error.c_str());
      ok = false;
      break;
    }
    ExecutionMetrics m;
    if (!w.is_decode_round) {
      ++prefill_steps;
      CHECK(prep.plan.layout_hash == dry.plan.layout_hash);
      CHECK(prep.plan.walk_plan.keep == dry.plan.walk_plan.keep);
      CHECK(prep.plan.total_cost_ms == dry.plan.total_cost_ms);
      CHECK(prep.plan.phase == 0);
      CHECK(prep.plan.exec_ms > 0.0);
      CHECK(prep.plan.move_to_decode_ms >= 0.0);
      m.rows = w.rows;
      m.is_decode_round = false;
      m.total_flops = 1e12;
      m.total_weight_bytes = 1e9;
      m.compute_ms = 25.0;
      m.h2d_bytes = 512ull << 20;
      m.h2d_ms = 22.0;
    } else {
      ++decode_steps;
      CHECK(prep.plan.phase == 1);
      if (decode_steps == 1) {
        set_plans_after_first_decode = mock_bm.set_plan_calls;
      } else {
        // Steady decode rounds 2..10 MUST hit fast path: 0 new set_resource_plan calls, 0 moves!
        CHECK(prep.allocated.already_active);
        CHECK(mock_bm.set_plan_calls == set_plans_after_first_decode);
      }
      m.rows = 1;
      m.is_decode_round = true;
      m.total_weight_bytes = 256ull << 20;
      m.compute_ms = 5.0;
    }
    loop.observe_step(m);
    w.pos_begin += w.rows;
    w.rows = 1;
    w.is_decode_round = true;
  }

  CHECK(ok);
  CHECK(prefill_steps == 1);
  CHECK(decode_steps == 10);
  CHECK(loop.steady_fast_path_hits() >= 9);
  CHECK(allocator.fast_path_skips() >= 9);
  CHECK(mock_bm.set_plan_calls == 2);  // exactly 1 prefill publish + 1 return-to-decode layout publish!
  WorkBatch dec = init;
  dec.is_decode_round = true;
  dec.rows = 1;
  dec.pos_begin = 4106;
  CHECK(allocator.last_decode_resident_hash() == allocator.last_decode_resident_keys().hash());
  const auto launch = loop.prepare_decode_launch(dec);
  CHECK(launch.ok && launch.already_active && launch.phase == 1);
  CHECK(loop.borrowed_decode_launches() == 1);
  CHECK(mock_bm.set_plan_calls == 2);

  planner.clear_cache();
  CHECK(loop.prepare_decode_launch(dec).ok);
  CHECK(loop.borrowed_decode_launches() == 1);
  dec.pos_begin = 8192;
  CHECK(loop.prepare_decode_launch(dec).ok);
  CHECK(loop.borrowed_decode_launches() == 1);
  const auto misses = planner.decode_layout_cache_misses();
  --device_bytes;
  CHECK(loop.prepare_decode_launch(dec).ok);
  CHECK(planner.decode_layout_cache_misses() == misses + 1);
  CHECK(loop.borrowed_decode_launches() == 1);
  allocator.invalidate();
  const auto publishes = mock_bm.set_plan_calls;
  CHECK(loop.prepare_decode_launch(dec).ok && mock_bm.set_plan_calls == publishes + 1);
  CHECK(loop.borrowed_decode_launches() == 1);
  allocator.clear();
  CHECK(allocator.last_decode_resident_hash() == 0);
  // The sampled round's push was ingested in place by the next decode prepare (bounded, its version bump held): the
  // steady rounds above still borrowed the home and published nothing.
  CHECK(feedback_q.pending() == 0);
  CHECK(loop.metrics_ingested() >= 1);
  CHECK(speeds.online_samples >= 1);
}

// A decode round's prepare drains only after a sampled round's push, at most kMaxDecodeDrain samples, with the version
// bump held, as the reply's end does; the next wide pass's drain commits what was held.
void test_decode_drain_bounded_and_version_held() {
  HardwareSpeeds speeds = make_test_speeds();
  SpeedFeedbackQueue q;
  UnifiedExecutionLoop loop;
  LoopContext lctx;
  lctx.speeds = &speeds;
  lctx.feedback_queue = &q;
  loop.bind(lctx, SessionBinding{});
  // Nine clean H2D windows at twice the rate: past the 15% drift a version bump needs.
  ExecutionMetrics c;
  c.h2d_bytes = 400ull << 20;
  c.h2d_ms = double(c.h2d_bytes) / (2.0 * speeds.pcie_h2d_bytes_per_ms);
  for (int i = 0; i < 9; ++i) q.push(c);
  const uint64_t v0 = speeds.version;
  const double h2d0 = speeds.pcie_h2d_bytes_per_ms;
  // No sampled round pushed yet: a decode round's drain takes nothing.
  CHECK(loop.drain_feedback(/*decode_round=*/true) == 0);
  CHECK(q.pending() == 9);
  // A sampled round pushed: the next decode prepare ingests at most kMaxDecodeDrain, version held.
  ExecutionMetrics m;
  m.rows = 1;
  m.is_decode_round = true;
  m.compute_ms = 5.0;
  while (!loop.sample_decode_round(m.compute_ms)) {
  }
  loop.push_decode_sample(m);
  CHECK(q.pending() == 10);
  CHECK(loop.drain_feedback(/*decode_round=*/true) == UnifiedExecutionLoop::kMaxDecodeDrain);
  CHECK(q.pending() == 10 - UnifiedExecutionLoop::kMaxDecodeDrain);
  CHECK(speeds.pcie_h2d_bytes_per_ms > h2d0 * 1.15);  // refined in place
  CHECK(speeds.version == v0);                         // the replanning signal held mid-decode
  // Nothing more until another sampled round.
  CHECK(loop.drain_feedback(/*decode_round=*/true) == 0);
  CHECK(q.pending() == 10 - UnifiedExecutionLoop::kMaxDecodeDrain);
  // The reply's end takes as many, sampled round or not, the version still held.
  loop.reply_ended();
  CHECK(q.pending() == 10 - 2 * UnifiedExecutionLoop::kMaxDecodeDrain);
  CHECK(speeds.version == v0);
  // A wide pass's drain takes the rest and commits the held drift.
  loop.drain_feedback(/*decode_round=*/false);
  CHECK(q.pending() == 0);
  CHECK(speeds.version > v0);
}

void test_feedback_queue_bounded_and_ewma() {
  HardwareSpeeds sp = make_test_speeds();
  const double orig_h2d = sp.pcie_h2d_bytes_per_ms;
  SpeedFeedbackQueue q(4);
  for (int i = 0; i < 6; ++i) {
    ExecutionMetrics m;
    m.rows = 1024;
    m.h2d_bytes = 128ull << 20;
    m.h2d_ms = 4.0;  // ~33.5 GB/s > 24 GB/s
    q.push(m);
  }
  CHECK(q.dropped() == 2);
  CHECK(q.pending() == 4);
  const size_t drained = q.drain_into(&sp);
  CHECK(drained == 4);
  CHECK(sp.pcie_h2d_bytes_per_ms > orig_h2d);
  CHECK(sp.online_samples == 4);
}

void test_kv_indexer_auto_switch_and_hysteresis() {
  HardwareSpeeds speeds = make_test_speeds();
  UnifiedPlanner planner;

  auto make_req = [&](int64_t active_ctx, int64_t max_ctx, uint64_t dev_bytes, bool active_indexed,
                      std::optional<bool> force_indexed = std::nullopt) {
    PlanRequest req;
    req.speeds = &speeds;
    req.state.budgets = {dev_bytes, 32ull << 30, 64ull << 30};
    req.state.active_kv_indexed = active_indexed;
    req.work.rows = 1;
    req.work.pos_begin = active_ctx > 0 ? active_ctx - 1 : 0;
    req.work.max_ctx = max_ctx;
    req.work.is_decode_round = true;
    req.work.kv_draft = true;
    req.work.force_kv_indexed = force_indexed;
    req.work.allow_host_compute = false;
    req.build_manifest = [](const ManifestRequest& mr) { return build_synthetic_moe_manifest(mr); };
    return req;
  };

  auto make_dec_mr = [](int64_t pos_begin, int64_t context, bool kv_indexed) {
    ManifestRequest mr;
    mr.phase = ManifestPhase::decode;
    mr.rows = 1;
    mr.pos_begin = pos_begin;
    mr.context = context;
    mr.kv_draft = true;
    mr.kv_indexed = kv_indexed;
    return mr;
  };

  // 1) Short context (2K) under large --ctx 131072 where Exact fits VRAM: stays Exact, kv_draft stays 0-byte empty!
  {
    const auto req = make_req(/*active_ctx=*/2048, /*max_ctx=*/131072, /*dev_bytes=*/3200ull << 20, false);
    const UnifiedPlan p = planner.solve_decode_layout(req, 2048);
    CHECK(p.ok);
    CHECK(!p.kv_indexed);
    const ResourceManifest m = req.build_manifest(make_dec_mr(2047, 131072, false));
    for (const auto& o : m.objects) {
      if (o.kind == ObjectKind::kv_draft) {
        CHECK(p.walk_plan.keep[size_t(o.id)] == Keep::lent);
      }
    }
    for (const auto& st : m.steps) {
      for (const auto& u : st.uses) {
        CHECK(m.objects[size_t(u.object)].kind != ObjectKind::kv_draft);
      }
    }
  }

  // 2) Long context (128K) under tight VRAM where demoting global kv_exact to host_read frees VRAM for GPU experts:
  //    Auto switches to Indexed (kv_draft resident, global kv_exact host_read, strictly more GPU experts than Exact!).
  {
    const uint64_t tight_vram = 2800ull << 20;
    const auto req_auto = make_req(/*active_ctx=*/131072, /*max_ctx=*/131072, tight_vram, false, std::nullopt);
    const auto req_exact = make_req(/*active_ctx=*/131072, /*max_ctx=*/131072, tight_vram, false, false);
    const UnifiedPlan p_auto = planner.solve_decode_layout(req_auto, 131072);
    const UnifiedPlan p_exact = planner.solve_decode_layout(req_exact, 131072);
    CHECK(p_auto.ok && p_exact.ok);
    CHECK(p_auto.kv_indexed);
    CHECK(!p_exact.kv_indexed);
    CHECK(p_auto.exec_ms < p_exact.exec_ms);

    int exp_auto = 0, exp_exact = 0;
    for (size_t i = 1; i + 1 < p_auto.layers.size(); ++i) exp_auto += p_auto.layers[i].resident_experts;
    for (size_t i = 1; i + 1 < p_exact.layers.size(); ++i) exp_exact += p_exact.layers[i].resident_experts;
    CHECK(exp_auto > exp_exact);  // demoting global kv_exact freed VRAM for extra 2D resident GPU experts!

    // Verify global kv_exact visits (0, 2, 4) are host_read while SWA visits (1, 3) & kv_draft (0, 2, 4) are resident!
    const ResourceManifest dm = req_auto.build_manifest(make_dec_mr(131071, 131072, true));
    for (const auto& o : dm.objects) {
      if (o.kind == ObjectKind::kv_draft) {
        CHECK(p_auto.walk_plan.keep[size_t(o.id)] == Keep::resident);
      } else if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit) {
        if (o.owner.index % 2 == 0) CHECK(p_auto.walk_plan.keep[size_t(o.id)] == Keep::host_read);
        else CHECK(p_auto.walk_plan.keep[size_t(o.id)] == Keep::resident);
      }
    }
  }

  // 3) Forced --kv-method strata honors Indexed even at short context (512).
  {
    const auto req = make_req(/*active_ctx=*/512, /*max_ctx=*/32768, /*dev_bytes=*/2800ull << 20, false, true);
    const UnifiedPlan p = planner.solve_decode_layout(req, 512);
    CHECK(p.ok);
    CHECK(p.kv_indexed);
  }

  // 4) Extreme VRAM limit where even kv_draft overflows VRAM (1M+ ctx): demotes kv_draft to host_read without OOM!
  {
    const auto req = make_req(/*active_ctx=*/524288, /*max_ctx=*/524288, /*dev_bytes=*/1200ull << 20, false, true);
    const UnifiedPlan p = planner.solve_decode_layout(req, 524288);
    CHECK(p.ok);
    CHECK(p.kv_indexed);
    const ResourceManifest dm = req.build_manifest(make_dec_mr(524287, 524288, true));
    bool any_draft_host_read = false;
    for (const auto& o : dm.objects) {
      if (o.kind == ObjectKind::kv_draft && p.walk_plan.keep[size_t(o.id)] == Keep::host_read) {
        any_draft_host_read = true;
      }
    }
    CHECK(any_draft_host_read);
  }

  // 5) --kv-method auto's switch (KvIndexerSpec::min_read_ctx, a position): below it the indexed candidate is never
  //    tried, so neither the cost that picked it in 2), an indexed layout still active, nor exact K/V overflowing VRAM
  //    (where a drafter's bytes can push an exact plan) puts a round on the copy (Gate 4).  At or past it the choice
  //    is the planner's as before, and a forced copy (--kv-method strata, a switch inside the context) is not floored.
  //    Fresh planners: the decode layout cache is keyed per load, whose indexer is fixed.
  {
    const uint64_t tight_vram = 2800ull << 20;
    auto with_switch = [&](PlanRequest req, int min_read_ctx) {
      KvIndexerSpec spec = KvIndexerSpec::pair_indexer("strata-2bit", 2);
      spec.min_read_ctx = min_read_ctx;
      req.work.kv_indexer = spec;
      return req;
    };
    auto solve = [](const PlanRequest& req, int64_t ctx) {
      UnifiedPlanner fresh;
      return fresh.solve_decode_layout(req, ctx);
    };
    const auto base = make_req(/*active_ctx=*/131072, /*max_ctx=*/131072, tight_vram, false, std::nullopt);
    const UnifiedPlan no_floor = solve(with_switch(base, 0), 131072);
    CHECK(no_floor.ok && no_floor.kv_indexed);  // as 2): the cost picks the copy
    const UnifiedPlan past = solve(with_switch(base, INT32_MAX), 131072);
    CHECK(past.ok && !past.kv_indexed);
    const auto active = make_req(131072, 131072, tight_vram, /*active_indexed=*/true, std::nullopt);
    const UnifiedPlan past_active = solve(with_switch(active, INT32_MAX), 131072);
    CHECK(past_active.ok && !past_active.kv_indexed);
    const UnifiedPlan inside = solve(with_switch(base, 65536), 131072);
    CHECK(inside.ok && inside.kv_indexed);
    const auto forced = make_req(131072, 131072, tight_vram, false, true);
    const UnifiedPlan forced_past = solve(with_switch(forced, INT32_MAX), 131072);
    CHECK(forced_past.ok && forced_past.kv_indexed);
    // Exact overflowing VRAM: with no floor the copy is tried and taken; under the switch the plan stays exact, its
    // K/V read exactly wherever the walk placed it.
    const auto overflow = make_req(/*active_ctx=*/524288, /*max_ctx=*/524288, /*dev_bytes=*/1200ull << 20, false);
    const UnifiedPlan overflow_free = solve(with_switch(overflow, 0), 524288);
    CHECK(overflow_free.ok && overflow_free.kv_indexed);
    const UnifiedPlan overflow_past = solve(with_switch(overflow, INT32_MAX), 524288);
    CHECK(!overflow_past.kv_indexed);
  }
}

void test_object_level_compute_target_propagation() {
  UnifiedPlanner planner;
  auto build_m = [](const ManifestRequest& mr) { return build_synthetic_moe_manifest(mr); };

  // Budget = 1.4 GiB: core expert groups stay resident on GPU, while coda cold expert groups stay off-GPU.
  auto make_req = [&](double host_read_gbps, double cpu_cold_gbps, bool allow_cpu, bool force_cpu,
                      HardwareSpeeds* sp_out) {
    *sp_out = make_test_speeds();
    sp_out->host_read_bytes_per_ms = host_read_gbps * 1e6;
    sp_out->cpu_cold_bytes_per_ms = cpu_cold_gbps * 1e6;
    PlanRequest req;
    req.speeds = sp_out;
    req.build_manifest = build_m;
    req.work.rows = 1;
    req.work.pos_begin = 1024;
    req.work.max_ctx = 4096;
    req.work.is_decode_round = true;
    req.work.allow_host_compute = allow_cpu;
    req.work.force_host_compute = force_cpu;
    req.state.budgets.device_bytes = 1400ull << 20;
    req.state.budgets.pinned_bytes = 4096ull << 20;
    req.state.budgets.ram_bytes = 8192ull << 20;
    req.state.active_classes_mask = ~0u;
    return req;
  };

  // Case A: Fast PCIe 5.0 host_read (58 GB/s) vs moderate CPU (30 GB/s) -> auto chooses gpu_host_read.
  HardwareSpeeds sp_fast_pcie;
  const PlanRequest req_gpu = make_req(58.0, 30.0, /*allow_cpu=*/true, /*force_cpu=*/false, &sp_fast_pcie);
  const UnifiedPlan p_gpu = planner.solve_decode_layout(req_gpu, 1024);
  CHECK(p_gpu.ok);
  CHECK(p_gpu.host_compute_keys.empty());

  // Case B: Slower PCIe (24 GB/s) vs fast AVX-512 CPU (32 GB/s) -> auto promotes off-GPU expert_group to ComputeTarget::cpu.
  HardwareSpeeds sp_slow_pcie;
  const PlanRequest req_cpu = make_req(24.0, 32.0, /*allow_cpu=*/true, /*force_cpu=*/false, &sp_slow_pcie);
  const UnifiedPlan p_cpu = planner.solve_decode_layout(req_cpu, 1024);
  CHECK(p_cpu.ok);
  CHECK(!p_cpu.host_compute_keys.empty());
  CHECK(p_cpu.layout_hash != p_gpu.layout_hash);  // ComputeTarget flip must invalidate cached decode graph hash!

  // Case C: Explicit force_host_compute overrides fast PCIe and serializes FLYX_RES_COMPUTE_CPU into FlatResourcePlan.
  HardwareSpeeds sp_forced;
  const PlanRequest req_forced = make_req(58.0, 20.0, /*allow_cpu=*/true, /*force_cpu=*/true, &sp_forced);
  const UnifiedPlan p_forced = planner.solve_decode_layout(req_forced, 1024);
  CHECK(p_forced.ok);
  CHECK(!p_forced.host_compute_keys.empty());

  ManifestRequest mr;
  mr.phase = ManifestPhase::decode;
  mr.order = ManifestOrder::pass_by_pass;
  mr.rows = 1;
  mr.pass_rows = 1;
  mr.context = 4096;
  mr.pos_begin = 1023;
  const ResourceManifest dm = build_m(mr);
  const FlatResourcePlan flat = flatten_resource_plan(dm, p_forced.walk_result, mr, 0, nullptr, &p_forced.walk_plan);
  int n_gpu = 0, n_cpu = 0;
  for (const auto& fo : flat.objects) {
    if (fo.kind != FLYX_RES_OBJ_EXPERT_GROUP) continue;
    if (fo.keep == FLYX_RES_KEEP_RESIDENT) {
      CHECK(fo.compute_target == FLYX_RES_COMPUTE_GPU);
      ++n_gpu;
    } else {
      CHECK(fo.compute_target == FLYX_RES_COMPUTE_CPU);
      ++n_cpu;
    }
  }
  CHECK(n_gpu > 0);
  CHECK(n_cpu > 0);
}

void test_physics_ranker_and_online_compute_convergence() {
  // 1) First-principles analytical shape ranker cuts manifest builds dramatically vs 16-shape brute force
  //    while still finding a valid fast wide plan.
  HardwareSpeeds speeds = make_test_speeds();
  UnifiedPlanner planner;
  int manifest_calls = 0;
  PlanRequest req;
  req.speeds = &speeds;
  req.build_manifest = [&](const ManifestRequest& mr) {
    ++manifest_calls;
    return build_synthetic_moe_manifest(mr);
  };
  req.state.budgets.device_bytes = 2400ull << 20;
  req.state.budgets.pinned_bytes = 4096ull << 20;
  req.state.budgets.ram_bytes = 8192ull << 20;
  req.state.max_prefill_rows = 16384;
  req.state.min_shape_rows = 512;
  req.work.rows = 32768;
  req.work.pos_begin = 0;
  req.work.max_ctx = 32768;
  req.work.is_decode_round = false;

  const UnifiedPlan p = planner.plan(req);
  CHECK(p.ok);
  CHECK(p.phase == 0);
  // 1 decode layout + 1 stay_home + 2 probes (r_lo/r_hi) + Top-2..3 exact verify + 1 winner rebuild <= 10 (vs 20+ brute force).
  CHECK(manifest_calls <= 12);

  // 2) First wide compute pass (device-event window, no attention in it) converges briskly (alpha=0.55) from an
  //    overstated heuristic seed, rescaling the GEMM curve, and bumps version on >= 15% drift.  Attention keeps its own
  //    rate: a GEMM sample says nothing about it.  (Synthetic formula inputs, not a measured GPU.)
  HardwareSpeeds cal = make_test_speeds();
  cal.gpu_compute_flops_per_ms = 200.0e9;
  cal.gpu_attn_flops_per_ms = 150.0e9;
  cal.version_anchor_compute = 200.0e9;
  const uint64_t v0 = cal.version;
  const uint64_t pr0 = cal.price_revision;
  const double anchor_512_before = cal.gemm_anchors[2].flops_per_ms;
  ExecutionMetrics m;
  m.rows = 8192;
  m.is_decode_round = false;
  m.compute_events = true;
  m.compute_ms = 100.0;
  m.total_flops = 80.0e9 * 100.0;  // 80 TFLOP/s vs the 200 TFLOP/s seed
  CHECK(cal.ingest(m));
  CHECK(cal.online_wide_samples == 1);
  // 200 * 0.45 + 80 * 0.55 = 134 TFLOP/s, a 33% drift: one version bump, one price revision.
  CHECK(cal.gpu_compute_flops_per_ms > 130.0e9 && cal.gpu_compute_flops_per_ms < 138.0e9);
  CHECK(std::fabs(cal.gemm_anchors[2].flops_per_ms / anchor_512_before - cal.gpu_compute_flops_per_ms / 200.0e9) <
        1e-12);
  CHECK(cal.gpu_attn_flops_per_ms == 150.0e9);
  CHECK(cal.version == v0 + 1);
  CHECK(cal.price_revision == pr0 + 1);
}

void test_stay_home_minimal_trim_and_post_router_overlap() {
  // 1) Short prefill (rows=16, e.g. Turn-2 continuation / Vision) when decode layout fills nearly 100% of device_bytes:
  //    the prompt on the decode layout trims only a small tail of lowest-priority resident weights to fit prefill workspace instead of
  //    evicting the entire model into wide streaming.
  {
    HardwareSpeeds speeds = make_test_speeds();
    UnifiedPlanner planner;
    auto build_m = [](const ManifestRequest& mr) { return build_synthetic_moe_manifest(mr); };

    // First solve decode layout at 1600 MiB (fills device_bytes closely with resident dense + expert groups).
    PlanRequest dec_req;
    dec_req.speeds = &speeds;
    dec_req.build_manifest = build_m;
    dec_req.work.rows = 1;
    dec_req.work.pos_begin = 1024;
    dec_req.work.max_ctx = 4096;
    dec_req.work.is_decode_round = true;
    dec_req.state.budgets.device_bytes = 1600ull << 20;
    dec_req.state.budgets.pinned_bytes = 4096ull << 20;
    dec_req.state.budgets.ram_bytes = 8192ull << 20;
    dec_req.state.active_classes_mask = ~0u;
    const UnifiedPlan decode_plan = planner.solve_decode_layout(dec_req, 1024);
    CHECK(decode_plan.ok);
    int home_experts = 0;
    for (const auto& lr : decode_plan.layers) home_experts += lr.resident_experts;
    CHECK(home_experts > 0);

    // Now run a short 16-row continuation with device_bytes tightly equal to decode layout's held peak so extra prefill
    // workspace forces the pass on the decode layout to minimally tail-trim rather than failing and evicting everything.
    PlanRequest pf_req = dec_req;
    pf_req.work.rows = 16;
    pf_req.work.pos_begin = 1024;
    pf_req.work.is_decode_round = false;
    pf_req.state.current_layers = decode_plan.layers;
    pf_req.state.decode_budgets = dec_req.state.budgets;
    pf_req.state.budgets.device_bytes = decode_plan.held_peak_bytes;
    pf_req.state.max_prefill_rows = 4096;
    pf_req.state.min_shape_rows = 512;
    const UnifiedPlan pf = planner.plan(pf_req);
    CHECK(pf.ok);
    CHECK(pf.phase == 0);
    CHECK(pf.shape.order == ManifestOrder::pass_by_pass);
    int pf_experts = 0;
    for (const auto& lr : pf.layers) pf_experts += lr.resident_experts;
    // Retained >= 75% of decode layout's resident experts (minimal tail-trim, not full eviction).
    CHECK(pf_experts * 4 >= home_experts * 3);
  }

  // 2) Post-router MoE overlap physics: when PCIe 5.0 host_read (58 GB/s) exceeds CPU cold compute (51 GB/s),
  //    post-router overlap must NOT illegally hide CPU work behind pre-router Attention/KV -> picks gpu_host_read.
  {
    UnifiedPlanner planner;
    HardwareSpeeds sp = make_test_speeds();
    sp.host_read_bytes_per_ms = 58.0e6;
    sp.cpu_cold_bytes_per_ms = 51.0e6;
    sp.gpu_hbm_bytes_per_ms = 800.0e6;
    PlanRequest req;
    req.speeds = &sp;
    req.build_manifest = [](const ManifestRequest& mr) { return build_synthetic_moe_manifest(mr); };
    req.work.rows = 1;
    req.work.pos_begin = 1024;
    req.work.max_ctx = 4096;
    req.work.is_decode_round = true;
    req.work.allow_host_compute = true;
    req.state.budgets.device_bytes = 1400ull << 20;
    req.state.budgets.pinned_bytes = 4096ull << 20;
    req.state.budgets.ram_bytes = 8192ull << 20;
    req.state.active_classes_mask = ~0u;
    const UnifiedPlan p = planner.solve_decode_layout(req, 1024);
    CHECK(p.ok);
    CHECK(p.host_compute_keys.empty());

    // Gate 4 invariance: speculative decode (rows=8, speculation=true) with the same PCIe 5.0 speeds must also keep
    // cold experts on gpu_host_read rather than flipping to CPU due to larger multi-row hot MoE overlap.
    PlanRequest spec_req = req;
    spec_req.work.rows = 8;
    spec_req.work.speculation = true;
    const UnifiedPlan ps = planner.solve_decode_layout(spec_req, 1024);
    CHECK(ps.ok);
    CHECK(ps.host_compute_keys.empty());
  }

  // 3) Stated prefill positions reach the stay_home estimator: a 16-row continuation starting at 65700 must be
  //    priced at 65700 (its stated slice start) with each step's own rows, never at post_ctx (65716).
  {
    HardwareSpeeds speeds = make_test_speeds();
    UnifiedPlanner planner;
    struct Rec {
      bool stated_prefill = false;
      int64_t st_pos = -1;
      int st_rows = 0;
      int rows = 0;
      int64_t ctx = -1;
    };
    std::vector<Rec> recs;
    PlanRequest pf_req;
    pf_req.speeds = &speeds;
    pf_req.build_manifest = [](const ManifestRequest& mr) {
      ResourceManifest m = build_synthetic_moe_manifest(mr);
      if (mr.phase == ManifestPhase::prefill) {
        for (auto& st : m.steps) {
          st.phase = ManifestPhase::prefill;
          st.pos_begin = mr.pos_begin + int64_t(st.slice) * int64_t(mr.sub_rows > 0 ? mr.sub_rows : mr.rows);
        }
      }
      return m;
    };
    pf_req.estimate_step_work = [&](const ResourceManifest& m, int idx, int rows, int64_t ctx_pos) {
      Rec r;
      if (idx >= 0 && size_t(idx) < m.steps.size()) {
        const auto& st = m.steps[size_t(idx)];
        r.stated_prefill = st.stated_prefill();
        r.st_pos = st.pos_begin;
        r.st_rows = st.rows;
      }
      r.rows = rows;
      r.ctx = ctx_pos;
      recs.push_back(r);
      return estimate_manifest_step_work(m, idx, ctx_pos);
    };
    pf_req.work.rows = 16;
    pf_req.work.pos_begin = 65700;
    pf_req.work.max_ctx = 70000;
    pf_req.work.is_decode_round = false;
    pf_req.state.budgets.device_bytes = 8192ull << 20;
    pf_req.state.budgets.pinned_bytes = 16384ull << 20;
    pf_req.state.budgets.ram_bytes = 32768ull << 20;
    pf_req.state.active_classes_mask = ~0u;
    pf_req.state.max_prefill_rows = 4096;
    const UnifiedPlan pf = planner.plan(pf_req);
    CHECK(pf.ok);
    CHECK(pf.phase == 0);
    bool saw_start = false;
    bool all_at_start = true;
    bool widths_ok = true;
    for (const Rec& r : recs) {
      if (!r.stated_prefill) continue;  // steady decode keeps the caller's active_ctx
      if (r.ctx == 65700) saw_start = true;
      if (r.ctx != r.st_pos) all_at_start = false;
      if (r.st_rows > 0 && r.rows != r.st_rows) widths_ok = false;
    }
    CHECK(saw_start);
    CHECK(all_at_start);  // never post_ctx (65716) for a stated prefill step
    CHECK(widths_ok);
  }
}

void test_per_expert_obj_heat_ranking_and_online_adaptation() {
  // 1) Pure-math ExpertHeatTable MLE mixture fit, ModelTree seeding, hysteresis, and prompt/decode updates.
  {
    const std::vector<double> prompt_p = {0.70, 0.20, 0.05, 0.05};
    const std::vector<double> base_p = {0.05, 0.05, 0.20, 0.70};
    const std::vector<uint64_t> all_prompt = {700, 200, 50, 50};
    const std::vector<uint64_t> all_base = {50, 50, 200, 700};
    const std::vector<uint64_t> half_mix = {375, 125, 125, 375};
    CHECK(ExpertHeatTable::fit_mixture(all_prompt, prompt_p, base_p) > 0.95);
    CHECK(ExpertHeatTable::fit_mixture(all_base, prompt_p, base_p) < 0.05);
    const double mid = ExpertHeatTable::fit_mixture(half_mix, prompt_p, base_p);
    CHECK(mid > 0.40 && mid < 0.60);

    // Seed from ModelTree ModuleKind::expert leaves carrying prior_heat.
    ModuleNode root;
    root.name = "test_model";
    root.kind = ModuleKind::model;
    ModuleNode moe;
    moe.name = "L0.moe";
    moe.kind = ModuleKind::moe;
    moe.physical_layer = 0;
    const double priors[4] = {1.0, 2.0, 5.0, 92.0};
    for (int e = 0; e < 4; ++e) {
      ModuleNode en;
      en.name = "L0.expert." + std::to_string(e);
      en.kind = ModuleKind::expert;
      en.physical_layer = 0;
      en.expert_index = e;
      WeightBlock wb;
      wb.kind = ObjectKind::expert_group;
      wb.bytes = 4ull << 20;
      wb.n_experts = 4;
      wb.prior_heat = priors[e];
      en.weights.push_back(wb);
      moe.children.push_back(std::move(en));
    }
    root.children.push_back(std::move(moe));

    ExpertHeatTable heat;
    heat.seed_from_model_tree(root);
    CHECK(heat.has_any_signal());
    CHECK(heat.has_signal(0));
    CHECK(heat.version() == 1);
    CHECK(heat.expert_share(0, 3) > 0.90);
    CHECK(heat.expert_share(0, 0) < 0.02);

    // The backend's decode expert profile (expert_prior_scores, ABI 113): Engine::place_load_weights
    // replaces a seeded layer's prior with the profile's blend, which holds the model prior once already.  Model
    // prior counts {1,2,5,92} at weight 2 plus local routes {600,300,100,0}: {602,304,110,184}/1200.  Mixed with the
    // tree's prior a second time instead, expert 3 would take about (0.92 + 0.153) / 2.
    {
      ExpertHeatTable seeded;
      seeded.seed_from_model_tree(root);
      const std::vector<double> blend = {602.0 / 1200, 304.0 / 1200, 110.0 / 1200, 184.0 / 1200};
      seeded.set_layer_prior(0, blend);
      // The prior is stored as normalize_probs gives it (core/plan/expert_heat.cpp, smoothing 1e-6 spread over the
      // layer's experts): with no routes observed the share is exactly that, (p + 1e-6 / 4) / (1 + 1e-6).
      const double smooth = 1e-6;
      for (int e = 0; e < 4; ++e) {
        const double want = (blend[size_t(e)] + smooth / 4.0) / (1.0 + smooth);
        CHECK(std::abs(seeded.expert_share(0, e) - want) < 1e-12);
      }
      const uint64_t applied = seeded.version();
      seeded.set_layer_prior(0, blend);  // a publish repeated on the same load: the same blend changes nothing
      CHECK(seeded.version() == applied);
      // The blend is the layer's prior from here on: a decode reply's routes weigh against it as against any prior.
      CHECK(seeded.observe_decode(0, std::vector<uint64_t>{0, 0, 0, 40000}));
      CHECK(seeded.expert_share(0, 3) > blend[3] && seeded.expert_share(0, 3) < 0.92);
    }

    // Hysteresis: a prompt identical to the prior must NOT bump version().
    const uint64_t v_before = heat.version();
    const std::vector<uint64_t> same_prompt = {100, 200, 500, 9200};
    CHECK(!heat.observe_prompt(0, same_prompt));
    CHECK(heat.version() == v_before);

    // A strongly shifted prompt (favoring expert 0) DOES bump version() and lifts expert 0's share.
    const std::vector<uint64_t> shifted_prompt = {9000, 500, 300, 200};
    CHECK(heat.observe_prompt(0, shifted_prompt));
    CHECK(heat.version() == v_before + 1);
    CHECK(heat.expert_share(0, 0) > 0.15);

    // Decode observations matching the prompt raise prompt_mix via MLE.
    const std::vector<uint64_t> dec_matches_prompt = {900, 50, 30, 20};
    heat.observe_decode(0, dec_matches_prompt);
    CHECK(heat.layer_stats(0).prompt_mix > 0.50);
  }

  // 2) UnifiedPlanner::solve_decode_layout with G=1 per-expert OBJs:
  //    cross-layer visits * heat_share / bytes selects a super-hot 1x coda expert over a dead-cold 2x core expert,
  //    populates exact non-contiguous resident_expert_ids, honors fixed_host_pageable_keys, and adapts to prompts.
  {
    auto build_g1_manifest = [](const ManifestRequest& req) {
      ResourceManifest m;
      m.visits = 5;
      const int rows = std::max(req.rows, 1);
      const int64_t ctx = std::max<int64_t>(req.context, rows);
      auto add_obj = [&](std::string name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part = 0,
                         int exp_first = 0, int exp_cnt = 0) -> int {
        ResourceObject o;
        o.kind = kind;
        o.owner = owner;
        o.part = part;
        o.scope = default_object_scope(kind);
        o.name = std::move(name);
        o.bytes = bytes;
        o.expert_first = exp_first;
        o.expert_count = exp_cnt;
        o.persistent = (kind == ObjectKind::kv_exact);
        return m.add_object(std::move(o));
      };
      const int emb_id = add_obj("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 16ull << 20);
      const int head_id = add_obj("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 16ull << 20);
      const int row_id = add_obj("rows", ObjectKind::row_result, {OwnerKind::region, 0}, uint64_t(rows) * 4096ull);
      int dense_id[3] = {};
      std::vector<int> exp_ids[3];
      for (int p = 0; p < 3; ++p) {
        dense_id[p] = add_obj("L" + std::to_string(p) + ".dense", ObjectKind::dense_weights, {OwnerKind::layer, p},
                              16ull << 20);
        for (int e = 0; e < 8; ++e) {
          exp_ids[p].push_back(add_obj("L" + std::to_string(p) + ".exp." + std::to_string(e),
                                       ObjectKind::expert_group, {OwnerKind::layer, p}, 32ull << 20, e, e, 1));
        }
      }
      int kv_id[5] = {};
      for (int v = 0; v < 5; ++v) {
        kv_id[v] = add_obj("V" + std::to_string(v) + ".kv", ObjectKind::kv_exact, {OwnerKind::visit, v}, 4ull << 20);
      }
      ResourceStep es;
      es.kind = StepKind::embed;
      es.rows = rows;
      es.uses = {StepUse{emb_id, 0, 16ull << 20, Access::read, 0, 4096ull},
                 StepUse{row_id, 0, uint64_t(rows) * 4096ull, Access::write, uint64_t(rows) * 4096ull, 0}};
      m.steps.push_back(std::move(es));
      const int visit_phys[5] = {0, 1, 0, 1, 2};
      for (int v = 0; v < 5; ++v) {
        const int p = visit_phys[v];
        ResourceStep s;
        s.kind = StepKind::layer;
        s.visit = v;
        s.physical_layer = p;
        s.rows = rows;
        s.uses.push_back(StepUse{row_id, 0, uint64_t(rows) * 4096ull, Access::read_write, uint64_t(rows) * 4096ull, 0});
        s.uses.push_back(StepUse{dense_id[p], 0, 16ull << 20, Access::read, 0, 0});
        s.uses.push_back(StepUse{kv_id[v], 0, 4ull << 20, Access::read_write, 4096ull, 0});
        for (int eid : exp_ids[p]) {
          s.uses.push_back(StepUse{eid, 0, 32ull << 20, Access::read, 0, 32ull << 20});
        }
        m.steps.push_back(std::move(s));
      }
      ResourceStep hs;
      hs.kind = StepKind::head;
      hs.rows = 1;
      hs.uses = {StepUse{row_id, 0, uint64_t(rows) * 4096ull, Access::read, 0, 0},
                 StepUse{head_id, 0, 16ull << 20, Access::read, 0, 0}};
      m.steps.push_back(std::move(hs));
      return m;
    };

    ExpertHeatTable heat;
    // Layer 0 (2x visits): experts 0,1 dead cold (0.001), experts 2..7 warm.
    heat.set_layer_prior(0, std::vector<double>{0.001, 0.001, 0.166, 0.166, 0.166, 0.166, 0.167, 0.167});
    // Layer 1 (2x visits): uniform 0.125.
    heat.set_layer_prior(1, std::vector<double>{0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125});
    // Layer 2 (1x visit): expert 5 super-hot (0.70), rest cold!
    heat.set_layer_prior(2, std::vector<double>{0.04, 0.04, 0.04, 0.04, 0.04, 0.70, 0.05, 0.05});

    HardwareSpeeds speeds = make_test_speeds();
    UnifiedPlanner planner;
    PlanRequest req;
    req.speeds = &speeds;
    req.expert_heat = &heat;
    req.build_manifest = build_g1_manifest;
    req.work.rows = 1;
    req.work.pos_begin = 128;
    req.work.max_ctx = 4096;
    req.work.is_decode_round = true;
    req.work.expert_group_size = 1;
    // Fixed VRAM: embed(16) + head(16) + 3*dense(48) + 5*KV(20) = 100 MiB; budget 496 MiB -> fits ~12 of 24 experts.
    req.state.budgets.device_bytes = 496ull << 20;
    req.state.budgets.pinned_bytes = 4096ull << 20;
    req.state.budgets.ram_bytes = 8192ull << 20;
    req.state.active_classes_mask = ~0u;

    const UnifiedPlan p1 = planner.solve_decode_layout(req, 128);
    CHECK(p1.ok);
    CHECK(p1.layers.size() == 7);  // embed + 5 visits + head
    const auto& l0 = p1.layers[1];  // physical layer 0
    const auto& l2 = p1.layers[5];  // physical layer 2
    CHECK(l0.physical_layer == 0);
    CHECK(l2.physical_layer == 2);
    auto contains = [](const std::vector<int>& v, int x) {
      return std::find(v.begin(), v.end(), x) != v.end();
    };
    // Cross-layer ranking: super-hot coda expert 5 (1 * 0.70 = 0.70) beats dead-cold core expert 0 (2 * 0.001 = 0.002)!
    CHECK(contains(l2.resident_expert_ids, 5));
    CHECK(!l2.resident_expert_ids.empty() && l2.resident_expert_ids.front() == 5);
    CHECK(contains(l0.host_expert_ids, 0));
    CHECK(contains(l0.host_expert_ids, 1));
    CHECK(!contains(l0.resident_expert_ids, 0));

    // M1-M3 symmetric 3-tier pools (P0): an expert previously backed by pageable RAM is NOT welded into VRAM;
    // dead-cold L0 expert 0 still yields VRAM to super-hot coda expert 5 and re-tiers cleanly to host_read.
    PlanRequest req_rebalance = req;
    req_rebalance.state.host_tiers_fixed = true;
    req_rebalance.state.fixed_host_pageable_keys.insert(
        default_object_key(ObjectKind::expert_group, {OwnerKind::layer, 0}, 0));
    const UnifiedPlan p_rebalance = planner.solve_decode_layout(req_rebalance, 128);
    CHECK(p_rebalance.ok);
    CHECK(!contains(p_rebalance.layers[1].resident_expert_ids, 0));
    CHECK(contains(p_rebalance.layers[1].host_expert_ids, 0));
    CHECK(contains(p_rebalance.layers[5].resident_expert_ids, 5));

    // Online prompt shift: prompt routes heavily to L2 expert 3 -> bumps heat version and promotes expert 3 to VRAM.
    const std::vector<uint64_t> l2_prompt = {10, 10, 10, 20000, 10, 10, 10, 10};
    CHECK(heat.observe_prompt(2, l2_prompt));
    const UnifiedPlan p2 = planner.solve_decode_layout(req, 128);
    CHECK(p2.ok);
    CHECK(!p2.cache_hit);
    CHECK(contains(p2.layers[5].resident_expert_ids, 3));
  }
}

void test_m0_tight_pinned_fast_fallback() {
  // Simulates a 384K-like tight-pinned regime where fixed pinned weights + session KV leave less pinned
  // headroom than a streaming weight stage ring requires: UnifiedPlanner must prune analytically / fast-fail
  // on pinned and fall back directly to stay_home in < 20 ms without cascading narrow fallback walks.
  auto build_tight_manifest = [](const ManifestRequest& mr) {
    ResourceManifest m;
    const int n_layers = 4;
    const int n_exp = 16;
    const uint64_t exp_bytes = 32ull << 20;  // 512 MiB/layer * 4 = 2048 MiB total experts
    m.visits = n_layers;
    auto add_obj = [&](const std::string& name, ObjectKind kind, ObjectOwner owner, int part, uint64_t bytes,
                       bool persistent, int e_first = 0, int e_cnt = 0) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = owner;
      o.part = part;
      o.scope = default_object_scope(kind);
      o.bytes = bytes;
      o.persistent = persistent;
      o.key = default_object_key(kind, owner, part);
      o.expert_first = e_first;
      o.expert_count = e_cnt;
      return m.add_object(std::move(o));
    };
    const int head_id = add_obj("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 0, 64ull << 20, true);
    std::vector<int> dense_ids(static_cast<size_t>(n_layers));
    std::vector<int> kv_ids(static_cast<size_t>(n_layers));
    std::vector<std::vector<int>> exp_ids(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      dense_ids[size_t(l)] = add_obj("d" + std::to_string(l), ObjectKind::dense_weights, {OwnerKind::layer, l}, 0,
                                     32ull << 20, true);
      kv_ids[size_t(l)] = add_obj("kv" + std::to_string(l), ObjectKind::kv_exact, {OwnerKind::visit, l}, 0,
                                  32ull << 20, true);
      for (int e = 0; e < n_exp; ++e) {
        exp_ids[size_t(l)].push_back(add_obj("e" + std::to_string(l) + "_" + std::to_string(e),
                                             ObjectKind::expert_group, {OwnerKind::layer, l}, e, exp_bytes, true, e,
                                             1));
      }
    }
    const int pass_r = mr.pass_rows > 0 ? mr.pass_rows : std::max(mr.rows, 1);
    const int sub_r =
        (mr.order == ManifestOrder::layer_by_layer && mr.sub_rows > 0 && mr.sub_rows < pass_r) ? mr.sub_rows : pass_r;
    const int n_sub = (pass_r + sub_r - 1) / sub_r;
    const uint64_t ws = (16ull << 20) + uint64_t(sub_r) * 16384ull;
    if (mr.order == ManifestOrder::layer_by_layer && n_sub > 1) {
      for (int l = 0; l < n_layers; ++l) {
        for (int sb = 0; sb < n_sub; ++sb) {
          ResourceStep st;
          st.kind = StepKind::layer;
          st.visit = l;
          st.physical_layer = l;
          st.rows = std::min(sub_r, pass_r - sb * sub_r);
          st.workspace_bytes = ws;
          st.uses.push_back(StepUse{dense_ids[size_t(l)], 0, m.objects[size_t(dense_ids[size_t(l)])].bytes, Access::read, 0, 0});
          st.uses.push_back(StepUse{kv_ids[size_t(l)], 0, m.objects[size_t(kv_ids[size_t(l)])].bytes, Access::read_write,
                                    m.objects[size_t(kv_ids[size_t(l)])].bytes, 0});
          for (int eid : exp_ids[size_t(l)]) {
            st.uses.push_back(StepUse{eid, 0, exp_bytes, Access::read, 0, exp_bytes});
          }
          m.steps.push_back(std::move(st));
        }
      }
    } else {
      for (int l = 0; l < n_layers; ++l) {
        ResourceStep st;
        st.kind = StepKind::layer;
        st.visit = l;
        st.physical_layer = l;
        st.rows = pass_r;
        st.workspace_bytes = ws;
        st.uses.push_back(StepUse{dense_ids[size_t(l)], 0, m.objects[size_t(dense_ids[size_t(l)])].bytes, Access::read, 0, 0});
        st.uses.push_back(StepUse{kv_ids[size_t(l)], 0, m.objects[size_t(kv_ids[size_t(l)])].bytes, Access::read_write,
                                  m.objects[size_t(kv_ids[size_t(l)])].bytes, 0});
        for (int eid : exp_ids[size_t(l)]) {
          st.uses.push_back(StepUse{eid, 0, exp_bytes, Access::read, 0, exp_bytes});
        }
        m.steps.push_back(std::move(st));
      }
    }
    ResourceStep hst;
    hst.kind = StepKind::head;
    hst.rows = 1;
    hst.uses.push_back(StepUse{head_id, 0, m.objects[size_t(head_id)].bytes, Access::read, 0, 0});
    m.steps.push_back(std::move(hst));
    return m;
  };

  HardwareSpeeds speeds = make_test_speeds();
  UnifiedPlanner planner;
  PlanRequest req;
  req.speeds = &speeds;
  req.build_manifest = build_tight_manifest;
  req.work.rows = 16384;
  req.work.pos_begin = 0;
  req.work.max_ctx = 393216;
  req.work.is_decode_round = false;
  req.work.expert_group_size = 1;
  req.state.active_classes_mask = ~0u;
  req.state.host_tiers_fixed = true;
  req.state.min_shape_rows = 512;
  req.state.max_prefill_rows = 16384;
  // Half of experts (1024 MiB) fixed pinned, half (1024 MiB) fixed pageable (256 MiB/layer pageable).
  for (int l = 0; l < 4; ++l) {
    for (int e = 8; e < 16; ++e) {
      req.state.fixed_host_pageable_keys.insert(
          default_object_key(ObjectKind::expert_group, {OwnerKind::layer, l}, e));
    }
  }
  // Device VRAM fits 1800 MiB (so 1024 MiB pageable + 192 MiB head and dense layers + KV fit in decode, leaving ~512 MiB
  // of pinned experts on host_read); pinned budget is 1100 MiB (only 76 MiB above the 1024 MiB fixed pinned experts,
  // far below the >= 256 MiB staging ring needed to stream pageable experts!).
  req.state.budgets.device_bytes = 1800ull << 20;
  req.state.budgets.pinned_bytes = 1100ull << 20;
  req.state.budgets.ram_bytes = 4096ull << 20;
  req.state.decode_budgets = req.state.budgets;

  CHECK(planner.solve_decode_layout(req, 16384).ok);

  // Verify tight-pinned 16K prefill @ 384K ctx solves rapidly (< 50 ms even in debug/slow CI) while staying strictly
  // within pinned_bytes (via M3 single-copy resident pageable experts + pageable KV or fast stay_home fallback).
  const auto t0 = std::chrono::steady_clock::now();
  const UnifiedPlan pf = planner.plan(req);
  const double plan_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  CHECK(pf.ok);
  CHECK(pf.shape.order == ManifestOrder::pass_by_pass || pf.shape.order == ManifestOrder::layer_by_layer);
  CHECK(pf.shape.pass_rows <= 16384);
  CHECK(plan_ms < 50.0);
  CHECK(pf.walk_result.host_peak_bytes <= req.state.budgets.pinned_bytes);
}

void test_m3_single_copy_3tier_decode_and_1m_hybrid_kv() {
  // Simulates a 1M-context Inkling-2-like 3-tier regime:
  //   - 4 global attention visits with 512 MiB kv_exact each (2048 MiB total > 1600 MiB pinned budget!)
  //     and 128 MiB 2-bit kv_draft each (512 MiB total);
  //   - 4 MoE layers x 8 experts x 128 MiB = 4096 MiB weights;
  //   - VRAM = 2800 MiB, Pinned = 1600 MiB, RAM = 8192 MiB.
  // M3 UnifiedPlanner must:
  //   1) Promote >= 1 global kv_exact visit to VRAM (dropping its 2-bit kv_draft to lent) so host_read KV <= 92% pinned;
  //   2) Mark all Keep::resident weights OwnershipPolicy::single_copy + FLYX_RES_HOST_NONE (0 host RAM!);
  //   3) Spill overflowing cold expert_groups to FLYX_RES_HOST_PAGEABLE so host_peak_bytes <= pinned_bytes
  //      and host_peak_bytes + host_pageable_peak_bytes <= ram_bytes!
  auto build_1m_manifest = [](const ManifestRequest& mr) {
    ResourceManifest m;
    m.visits = 4;
    auto add_obj = [&](const std::string& name, ObjectKind kind, ObjectOwner owner, int part, uint64_t bytes,
                       bool persistent, int e_first = 0, int e_cnt = 0) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = owner;
      o.part = part;
      o.scope = default_object_scope(kind);
      o.bytes = bytes;
      o.persistent = persistent;
      o.expert_first = uint32_t(e_first);
      o.expert_count = uint32_t(e_cnt);
      o.key = scoped_object_key(o.kind, o.owner, o.part, o.scope, mr.session_id);
      return m.add_object(o);
    };
    const int dense0 = add_obj("L0_dense", ObjectKind::dense_weights, {OwnerKind::layer, 0}, 0, 64ull << 20, false);
    const int head = add_obj("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 0, 64ull << 20, false);
    std::vector<int> kv_ids, draft_ids;
    std::vector<std::vector<int>> exp_ids(4);
    for (int l = 0; l < 4; ++l) {
      kv_ids.push_back(add_obj("V" + std::to_string(l) + "_kv", ObjectKind::kv_exact, {OwnerKind::visit, l}, 0,
                               512ull << 20, true));
      draft_ids.push_back(add_obj("V" + std::to_string(l) + "_draft", ObjectKind::kv_draft, {OwnerKind::visit, l}, 0,
                                  128ull << 20, false));
      for (int e = 0; e < 8; ++e) {
        exp_ids[size_t(l)].push_back(add_obj("L" + std::to_string(l) + "_e" + std::to_string(e),
                                             ObjectKind::expert_group, {OwnerKind::layer, l}, e, 128ull << 20, false,
                                             e, 1));
      }
    }
    for (int l = 0; l < 4; ++l) {
      ResourceStep st;
      st.kind = StepKind::layer;
      st.visit = l;
      st.physical_layer = l;
      st.rows = std::max(mr.rows, 1);
      if (l == 0) st.uses.push_back({dense0, 0, 64ull << 20, Access::read, 0, 0, 0, 0});
      st.uses.push_back({kv_ids[size_t(l)], 0, 512ull << 20, Access::read_write, 0,
                         mr.kv_indexed ? (16ull << 20) : (512ull << 20), 0, 0});
      if (mr.kv_indexed) {
        st.uses.push_back({draft_ids[size_t(l)], 0, 128ull << 20, Access::read_write, 0, 128ull << 20, 0, 0});
      }
      for (int eid : exp_ids[size_t(l)]) {
        st.uses.push_back({eid, 0, 128ull << 20, Access::read, 0, 16ull << 20, 0, 0});
      }
      m.steps.push_back(std::move(st));
    }
    ResourceStep sh;
    sh.kind = StepKind::head;
    sh.rows = std::max(mr.rows, 1);
    sh.uses.push_back({head, 0, 64ull << 20, Access::read, 0, 0, 0, 0});
    m.steps.push_back(std::move(sh));
    return m;
  };

  HardwareSpeeds sp = make_test_speeds();
  UnifiedPlanner planner;
  PlanRequest req;
  req.speeds = &sp;
  req.build_manifest = build_1m_manifest;
  req.work.rows = 1;
  req.work.pos_begin = 1000000;
  req.work.max_ctx = 1048576;
  req.work.kv_format = kv_storage::KvFormat::fp8;
  req.work.kv_draft = true;
  req.work.is_decode_round = true;
  req.work.expert_group_size = 1;
  req.state.active_classes_mask = ~0u;
  req.state.budgets.device_bytes = 2800ull << 20;
  req.state.budgets.pinned_bytes = 1600ull << 20;
  req.state.budgets.ram_bytes = 8192ull << 20;
  req.state.decode_budgets = req.state.budgets;

  const UnifiedPlan home = planner.solve_decode_layout(req, 1048576);
  CHECK(home.ok);
  if (!home.ok) return;
  CHECK(home.kv_indexed);
  CHECK(home.held_peak_bytes <= req.state.budgets.device_bytes);
  CHECK(home.walk_result.host_peak_bytes <= req.state.budgets.pinned_bytes);
  CHECK(home.walk_result.host_peak_bytes + home.walk_result.host_pageable_peak_bytes <= req.state.budgets.ram_bytes);
  CHECK(home.walk_result.other_phase_host_bytes == 0);
  CHECK(home.walk_result.host_pageable_peak_bytes > 0);  // indexed kv_exact overflowed cleanly into PageablePool!

  // M4-4 convergence: 0 VRAM wasted on indexed kv_exact (all 4 visits stay Keep::host_read -> PageablePool via
  // SparseKvFetcher before spilling cold experts), and every Keep::resident object carries OwnershipPolicy::single_copy
  // + FLYX_RES_HOST_NONE!
  ManifestRequest dm_req{};
  dm_req.phase = ManifestPhase::decode;
  dm_req.rows = 1;
  dm_req.pass_rows = 1;
  dm_req.kv_indexed = true;
  const ResourceManifest dm = build_1m_manifest(dm_req);
  int res_kv_visits = 0;
  int pg_kv_visits = 0;
  int pinned_cold_experts = 0;
  int pg_cold_experts = 0;
  for (const auto& o : dm.objects) {
    const size_t id = size_t(o.id);
    CHECK(home.walk_plan.ownership[id] == OwnershipPolicy::single_copy);
    if (home.walk_plan.keep[id] == Keep::resident) {
      CHECK(home.walk_plan.host_tier[id] == int8_t(FLYX_RES_HOST_NONE));
      if (o.kind == ObjectKind::kv_exact) ++res_kv_visits;
    }
    if (o.kind == ObjectKind::kv_exact && home.walk_plan.keep[id] == Keep::host_read &&
        home.walk_plan.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE)) {
      ++pg_kv_visits;
    }
    if (o.kind == ObjectKind::expert_group && home.walk_plan.keep[id] == Keep::host_read) {
      if (home.walk_plan.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE)) ++pg_cold_experts;
      else ++pinned_cold_experts;
    }
  }
  CHECK(res_kv_visits == 0);
  CHECK(pg_kv_visits == 4);
  CHECK(pinned_cold_experts > pg_cold_experts);
}

struct MockProbeBackendState {
  int pcie_calls[3] = {};
  int host_alloc_calls = 0;
  int host_free_calls = 0;
  int plan_facts_calls = 0;
  int plan_facts_ret = 0;
  int32_t pf_cpu_gpu_order = 0;
  int32_t pf_exact_situ = 0;
  double pf_link_mapped = 53.0e9;
  double pf_host_read_measured = 51.0e9;
  double pf_cpu_cold_read = 28.0e9;
  double pf_gather_overhead_ms = 0.057;  // 0: not measured yet, as before a CUDA load binds its weights
  double pf_gather_save_ms = 0.012;
  int event_ovh_calls = 0;
  uint64_t mem_total = 16ull << 30;     // the device memory mock_probe_dev reports
  uint64_t mem_free = 15ull << 30;      // and the part of it free
  double d2d_bytes_per_ms = 838.8608e6;  // the mock device memory's rate: a D2D copy moves 2 * its bytes at it
  uint64_t d2d_bytes = 0;                // the last D2D probe's bytes per buffer
  double busy = 1.0;                     // how many times slower other work makes every probe
};

MockProbeBackendState* g_mock_probe = nullptr;

int mock_probe_dev(flyx_device_info* out) {
  std::memset(out, 0, sizeof(*out));
  std::snprintf(out->name, sizeof(out->name), "MockGPU-RTX5070Ti");
  out->sm_major = 12;
  out->sm_minor = 0;
  out->sm_count = 70;
  out->mem_total = g_mock_probe ? g_mock_probe->mem_total : 16ull << 30;
  out->mem_free = g_mock_probe ? g_mock_probe->mem_free : 15ull << 30;
  return 0;
}

int mock_startup_pcie(int direction, int /*pinned*/, uint64_t bytes, int /*reps*/, flyx_startup_point_result* out) {
  if (!g_mock_probe || direction < 0 || direction > 2 || !out) return -1;
  g_mock_probe->pcie_calls[direction]++;
  *out = {};
  out->ok = 1;
  if (direction == 0) out->min_ms = 0.64;       // 32 MiB / 0.64 ms = 52.4288 GB/s
  else if (direction == 1) out->min_ms = 0.70;  // 32 MiB / 0.70 ms = 47.9349 GB/s
  else {
    g_mock_probe->d2d_bytes = bytes;
    out->min_ms = 2.0 * double(bytes) / g_mock_probe->d2d_bytes_per_ms;  // read + write of each byte
  }
  out->min_ms *= g_mock_probe->busy;
  out->max_ms = out->min_ms;
  return 0;
}

// A pinned allocation and its release each take a measurable time (as cudaHostAlloc / cudaFreeHost do).
void mock_pin_latency() {
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2)) {
  }
}

void* mock_host_alloc(size_t bytes) {
  if (g_mock_probe) g_mock_probe->host_alloc_calls++;
  mock_pin_latency();
  return std::malloc(bytes);
}

void mock_host_free(void* p) {
  if (g_mock_probe) g_mock_probe->host_free_calls++;
  mock_pin_latency();
  std::free(p);
}

int mock_plan_facts(flyx_bmodel* /*m*/, flyx_plan_facts* out) {
  if (!g_mock_probe || !out) return -1;
  g_mock_probe->plan_facts_calls++;
  if (g_mock_probe->plan_facts_ret != 0) return g_mock_probe->plan_facts_ret;
  *out = {};
  out->cpu_gpu_order = g_mock_probe->pf_cpu_gpu_order;
  out->cold_worker_threads = 8;
  out->exact_situ = g_mock_probe->pf_exact_situ;
  out->link = 52.0e9;
  out->link_mapped = g_mock_probe->pf_link_mapped;
  out->host_read_measured = g_mock_probe->pf_host_read_measured;
  out->rounds = 1;
  out->cpu_cold_read = g_mock_probe->pf_cpu_cold_read;
  out->cpu_cold_flops = 140.0e9;
  out->gather_overhead_ms = g_mock_probe->pf_gather_overhead_ms;
  out->gather_save_per_cold_ms = g_mock_probe->pf_gather_save_ms;
  out->n_ddr = 2;
  out->ddr[0] = {0, 0, 53.0e9, 0.0};
  out->ddr[1] = {8, 0, 42.0e9, 30.0e9};
  return 0;
}

int mock_event_overhead(int /*reps*/, flyx_startup_point_result* out) {
  if (!g_mock_probe || !out) return -1;
  g_mock_probe->event_ovh_calls++;
  *out = {};
  out->ok = 1;
  out->min_ms = 0.008;
  out->max_ms = 0.008;
  return 0;
}

void test_p1_single_probe_audit() {
  // Single-probe execution + real D2D HBM measurement (P3) + the kept rates.
  MockProbeBackendState st{};
  g_mock_probe = &st;
  flyx_backend_api api{};
  api.abi_version = FLYX_BACKEND_ABI_VERSION;
  api.struct_size = sizeof(api);
  api.name = "mock_cuda";
  api.probe = mock_probe_dev;
  api.host_alloc = mock_host_alloc;
  api.host_free = mock_host_free;
  api.plan_facts = mock_plan_facts;
  api.startup_measure_pcie = mock_startup_pcie;
  api.startup_measure_event_overhead = mock_event_overhead;

  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx_p1_hw_registry_test_cache";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);

  HardwareProbeRequest req{};
  req.api = &api;
  req.bmodel = reinterpret_cast<flyx_bmodel*>(uintptr_t(0x1));  // non-null sentinel for mock_plan_facts
  req.cache_dir = tmp_dir.string();

  const auto sp1 = probe_hardware(req);
  CHECK(st.pcie_calls[0] == 1);
  CHECK(st.pcie_calls[1] == 1);
  CHECK(st.pcie_calls[2] == 1);
  CHECK(st.host_alloc_calls == 2);  // 1T stage + MT copy-back, each once
  CHECK(st.host_free_calls == 2);
  // The two pinned buffers also time pinned allocation + release (mock: >= 2 ms each way, 128 MiB).
  CHECK(sp1.host_pin_alloc_bytes_per_ms > 0.0);
  CHECK(sp1.host_pin_alloc_bytes_per_ms <= double(128ull << 20) / 4.0);
  {
    bool kept = false;
    for (const auto& e : std::filesystem::directory_iterator(tmp_dir, ec)) {
      kept = kept || e.path().filename().string().rfind("hw_profile_v5_", 0) == 0;
    }
    CHECK(kept);
  }
  CHECK(st.plan_facts_calls == 1);
  CHECK(st.event_ovh_calls == 1);

  // P3: the real D2D rate (NOT a hardcoded 600e6), timed on two buffers of 1/32 of the 16 GiB each, past any L2.
  CHECK(st.d2d_bytes == (16ull << 30) / 32);
  const double expected_hbm = st.d2d_bytes_per_ms;
  CHECK(std::fabs(sp1.gpu_hbm_bytes_per_ms - expected_hbm) < 1.0);
  CHECK(std::fabs(sp1.cpu_cold_bytes_per_ms - 28.0e6) < 1.0);
  CHECK(std::fabs(sp1.cpu_cold_flops_per_ms - 140.0e6) < 1.0);
  CHECK(!sp1.cpu_cold_bit_exact_with_gpu);  // rounds=1 (q8): ggml AVX CPU != GPU dp4a warp order (Gate 4)
  // The mapped read is link_mapped's; host_read_measured (a dense layer's round GEMV over mapped pages) is its own.
  CHECK(std::fabs(sp1.host_read_bytes_per_ms - 53.0e6) < 1.0);
  CHECK(std::fabs(sp1.mapped_read_bytes_per_ms() - 53.0e6) < 1.0);
  CHECK(std::fabs(sp1.dense_host_read_bytes_per_ms - 51.0e6) < 1.0);
  CHECK(std::fabs(sp1.gather_overhead_ms - 0.057) < 1e-6);
  CHECK(std::fabs(sp1.gather_save_per_cold_ms - 0.012) < 1e-6);
  CHECK(sp1.ddr_contention_curve.size() == 2);
  CHECK(std::fabs(sp1.gpu_launch_overhead_ms - 0.008) < 1e-6);
  CHECK(sp1.kv_index_scan_overhead_ms >= 0.05);

  // Canonical mapped-read unification: calibrated slow link_mapped is preserved without a 0.95*link clamp,
  // while completely unmeasured mapped reads fall back to 0.95 * link (or 0.95 * pcie_h2d without plan_facts).
  {
    st.pf_host_read_measured = 0.0;
    st.pf_link_mapped = 20.0e9;  // deliberately slower than 0.95 * 52 GB/s
    const auto sp_slow = probe_hardware(req);
    CHECK(std::fabs(sp_slow.host_read_bytes_per_ms - 20.0e6) < 1.0);
    CHECK(std::fabs(sp_slow.mapped_read_bytes_per_ms() - 20.0e6) < 1.0);

    st.pf_link_mapped = 0.0;
    const auto sp_link_fb = probe_hardware(req);
    CHECK(std::fabs(sp_link_fb.host_read_bytes_per_ms - 52.0e6 * 0.95) < 1.0);

    st.pf_host_read_measured = 51.0e9;
    st.pf_link_mapped = 53.0e9;
  }

  // The three loads so far each took a reading; past the fourth a load runs no micro-benchmark again and plans with
  // the best of them (interfaces::kept_rate_readings).
  (void)probe_hardware(req);
  const auto sp2 = probe_hardware(req);
  CHECK(st.pcie_calls[0] == int(interfaces::kFirstRateReadings));
  CHECK(st.pcie_calls[1] == int(interfaces::kFirstRateReadings));
  CHECK(st.pcie_calls[2] == int(interfaces::kFirstRateReadings));
  CHECK(st.host_alloc_calls == 2 * int(interfaces::kFirstRateReadings));
  CHECK(std::fabs(sp2.gpu_hbm_bytes_per_ms - sp1.gpu_hbm_bytes_per_ms) < 1.0);
  CHECK(std::fabs(sp2.pcie_h2d_bytes_per_ms - sp1.pcie_h2d_bytes_per_ms) < 1.0);
  CHECK(sp2.stage_bytes_per_ms >= sp1.stage_bytes_per_ms * (1.0 - 1e-6));
  CHECK(sp2.decode_copy_bytes_per_ms >= sp1.decode_copy_bytes_per_ms * (1.0 - 1e-6));
  CHECK(sp2.host_pin_alloc_bytes_per_ms >= sp1.host_pin_alloc_bytes_per_ms * (1.0 - 1e-6));

  // A first load on a busy machine: its rates are what it read, and the next load's are the machine's.
  {
    HardwareProbeRequest other = req;
    other.cache_dir = (tmp_dir / "busy").string();
    st.busy = 10.0;
    const auto sp_busy = probe_hardware(other);
    st.busy = 1.0;
    const auto sp_quiet = probe_hardware(other);
    st.busy = 10.0;
    const auto sp_busy_again = probe_hardware(other);
    st.busy = 1.0;
    CHECK(std::fabs(sp_busy.pcie_h2d_bytes_per_ms * 10.0 - sp1.pcie_h2d_bytes_per_ms) < 10.0);
    for (const auto* sp : {&sp_quiet, &sp_busy_again}) {
      CHECK(std::fabs(sp->pcie_h2d_bytes_per_ms - sp1.pcie_h2d_bytes_per_ms) < 1.0);
      CHECK(std::fabs(sp->pcie_d2h_bytes_per_ms - sp1.pcie_d2h_bytes_per_ms) < 1.0);
      CHECK(std::fabs(sp->gpu_hbm_bytes_per_ms - sp1.gpu_hbm_bytes_per_ms) < 1.0);
    }
  }

  // Gate 4 evidence: automatic CPU requires valid backend evidence. The default (no evidence) stays false.
  CHECK(!HardwareSpeeds{}.cpu_cold_bit_exact_with_gpu);
  {
    flyx_backend_api api_no_pf = api;
    api_no_pf.plan_facts = nullptr;
    HardwareProbeRequest req_no_pf = req;
    req_no_pf.api = &api_no_pf;
    const auto sp_no_pf = probe_hardware(req_no_pf);
    CHECK(!sp_no_pf.cpu_cold_bit_exact_with_gpu);
    CHECK(std::fabs(sp_no_pf.host_read_bytes_per_ms - sp_no_pf.pcie_h2d_bytes_per_ms * 0.95) < 1.0);
  }
  st.plan_facts_ret = -1;
  {
    const auto sp_fail = probe_hardware(req);
    CHECK(!sp_fail.cpu_cold_bit_exact_with_gpu);
  }
  st.plan_facts_ret = 0;
  st.pf_cpu_gpu_order = 1;
  st.pf_exact_situ = 1;
  {
    const auto sp_both = probe_hardware(req);
    CHECK(sp_both.cpu_cold_bit_exact_with_gpu);
    CHECK(sp_both.cache_split_measured);
    st.pf_link_mapped = 0.0;
    CHECK(!probe_hardware(req).cache_split_measured);
    st.pf_link_mapped = 53.0e9;
  }
  st.pf_exact_situ = 0;
  {
    const auto sp_order_only = probe_hardware(req);
    CHECK(!sp_order_only.cpu_cold_bit_exact_with_gpu);
    CHECK(!sp_order_only.cache_split_measured);
  }
  st.pf_cpu_gpu_order = 0;
  st.pf_exact_situ = 1;
  {
    const auto sp_situ_only = probe_hardware(req);
    CHECK(!sp_situ_only.cpu_cold_bit_exact_with_gpu);
  }

  g_mock_probe = nullptr;
  std::filesystem::remove_all(tmp_dir, ec);
}

// The backend's facts are read in one way at the load's probe and once its weights are bound (read_backend_facts): a
// rate only the second look finds is the one the first would have taken (the CPU's cold rate capped by the DDR it
// shares with the GPU, the gather's costs), and what the rounds observed since stays.
void test_backend_facts_read_one_way() {
  MockProbeBackendState st{};
  g_mock_probe = &st;
  flyx_backend_api api{};
  api.abi_version = FLYX_BACKEND_ABI_VERSION;
  api.struct_size = sizeof(api);
  api.name = "mock_cuda";
  api.probe = mock_probe_dev;
  api.plan_facts = mock_plan_facts;
  HardwareProbeRequest req{};
  req.api = &api;
  req.bmodel = reinterpret_cast<flyx_bmodel*>(uintptr_t(0x1));

  st.pf_cpu_gpu_order = 1;
  st.pf_exact_situ = 1;
  st.pf_cpu_cold_read = 90.0e9;  // the kernel alone, out of a large L3; beside the GPU the CPU reads 30 GB/s of the DDR
  const auto at_once = probe_hardware(req);
  CHECK(at_once.cpu_cold_bytes_per_ms == 30.0e6 && at_once.probed(SpeedParam::cpu_cold));
  CHECK(at_once.gather_overhead_ms == 0.057 && at_once.gather_save_per_cold_ms == 0.012);

  st.pf_cpu_cold_read = 0.0, st.pf_gather_overhead_ms = 0.0, st.pf_gather_save_ms = 0.0;
  auto later = probe_hardware(req);
  CHECK(!later.probed(SpeedParam::cpu_cold) && later.gather_overhead_ms == 0.0);
  CHECK(!later.cache_split_measured && at_once.cache_split_measured);
  const uint64_t version = later.version;
  st.pf_cpu_cold_read = 90.0e9, st.pf_gather_overhead_ms = 0.057, st.pf_gather_save_ms = 0.012;
  read_backend_facts(api, req.bmodel, &later);
  CHECK(later.cpu_cold_bytes_per_ms == at_once.cpu_cold_bytes_per_ms && later.probed(SpeedParam::cpu_cold));
  CHECK(later.cache_split_measured);
  CHECK(later.gather_overhead_ms == at_once.gather_overhead_ms);
  CHECK(later.gather_save_per_cold_ms == at_once.gather_save_per_cold_ms);
  CHECK(later.version == version + 1);
  read_backend_facts(api, req.bmodel, &later);
  CHECK(later.version == version + 1);  // nothing new, no plan re-solved

  later.cpu_cold_bytes_per_ms = 20.0e6;
  later.stamp_observed(SpeedParam::cpu_cold);
  read_backend_facts(api, req.bmodel, &later);
  CHECK(later.cpu_cold_bytes_per_ms == 20.0e6);
  g_mock_probe = nullptr;
}

// The D2D memory probe reads any rate the event timer resolves, with no ceiling (memory past 8 TB/s reads as is), on
// buffers sized past any last-level cache, and skips itself on a card without the free memory for them.
void test_hbm_probe_unclipped_sized_against_free_memory() {
  MockProbeBackendState st{};
  g_mock_probe = &st;
  flyx_backend_api api{};
  api.abi_version = FLYX_BACKEND_ABI_VERSION;
  api.struct_size = sizeof(api);
  api.name = "mock_cuda";
  api.probe = mock_probe_dev;
  api.startup_measure_pcie = mock_startup_pcie;
  api.startup_measure_event_overhead = mock_event_overhead;
  HardwareProbeRequest req{};
  req.api = &api;  // no cache_dir: every call probes
  const auto hbm_source = [](const HardwareSpeeds& sp) { return sp.param_stamps[size_t(SpeedParam::hbm)].source; };

  // 20 TB/s on a card of 192 GiB: past the 8 TB/s the probe once clipped every reading to.  Its buffers of 6 GiB
  // (1/32 of its memory, 48x a 128 MiB L2) copy in 0.64 ms, 80 event-timer floors.
  st.mem_total = 192ull << 30;
  st.mem_free = 180ull << 30;
  st.d2d_bytes_per_ms = 20.0e9;
  HardwareSpeeds sp = probe_hardware(req);
  CHECK(st.pcie_calls[2] == 1);
  CHECK(st.d2d_bytes == (192ull << 30) / 32);
  CHECK(std::fabs(sp.gpu_hbm_bytes_per_ms - 20.0e9) <= 1e-9 * 20.0e9);
  CHECK(hbm_source(sp) == ParamProvenance::kProbe);
  CHECK(std::fabs(sp.gpu_launch_overhead_ms - 0.008) < 1e-12);  // measured first: it is the copy's resolution

  // The mock's 16 GiB card: buffers of 512 MiB (1/32 of its memory, 4x any L2 of its card).
  st.mem_total = 16ull << 30;
  st.mem_free = 15ull << 30;
  constexpr uint64_t kBuffer = (16ull << 30) / 32;

  // A copy shorter than 10 event-timer floors (2 * 512 MiB at 1e13 B/ms is ~0.1 us): dropped, never clipped.
  st.d2d_bytes_per_ms = 1.0e13;
  sp = probe_hardware(req);
  CHECK(st.pcie_calls[2] == 2);
  CHECK(st.d2d_bytes == kBuffer);
  CHECK(sp.gpu_hbm_bytes_per_ms == 600.0e6);  // the unmeasured device's prior
  CHECK(hbm_source(sp) == ParamProvenance::kPrior);

  // A card whose free memory holds the pair only 4x over is probed; one with less is not (never an OOM).
  st.d2d_bytes_per_ms = 838.8608e6;
  st.mem_free = 4 * 2 * kBuffer;
  sp = probe_hardware(req);
  CHECK(st.pcie_calls[2] == 3);
  CHECK(std::fabs(sp.gpu_hbm_bytes_per_ms - 838.8608e6) < 1.0);
  st.mem_free = 4 * 2 * kBuffer - 1;
  sp = probe_hardware(req);
  CHECK(st.pcie_calls[2] == 3);  // skipped
  CHECK(st.pcie_calls[0] == 4);  // the PCIe probes still ran
  CHECK(sp.gpu_hbm_bytes_per_ms == 600.0e6);
  CHECK(hbm_source(sp) == ParamProvenance::kPrior);

  g_mock_probe = nullptr;
}

void test_p1_exact_step_work_model_bf16_nvfp4_gqa_and_moe() {
  // Construct two identical-shape 2-layer GQA 8:1 + MoE descriptors: BF16 vs NVFP4.
  // Layer 0: sliding_window = 2048; Layer 1: full attention (window = 0).
  auto build_work_model = [](double elem_bytes, int n_experts, int top_k, bool kv_fp8) {
    constexpr int H = 4096;
    constexpr int n_heads = 32;
    constexpr int n_kv = 4;  // GQA 8:1
    constexpr int head_dim = 128;
    constexpr int moe_inter = 1536;
    constexpr int vocab = 65536;

    std::vector<flyx_tensor_view> tensors(12);
    std::vector<flyx_weight> weights(12);
    auto set_w = [&](int idx, uint64_t elems) {
      tensors[size_t(idx)] = {};
      tensors[size_t(idx)].nbytes = uint64_t(std::llround(double(elems) * elem_bytes));
      weights[size_t(idx)] = {};
      weights[size_t(idx)].t = &tensors[size_t(idx)];
    };
    set_w(0, uint64_t(vocab) * H);                                       // embed
    set_w(1, uint64_t(H) * (n_heads * head_dim));                        // q
    set_w(2, uint64_t(H) * (n_kv * head_dim));                           // k
    set_w(3, uint64_t(H) * (n_kv * head_dim));                           // v
    set_w(4, uint64_t(n_heads * head_dim) * H);                          // o
    set_w(5, uint64_t(n_experts) * 2 * moe_inter * H);                   // moe gate_up
    set_w(6, uint64_t(n_experts) * H * moe_inter);                       // moe down
    set_w(7, uint64_t(H) * n_experts);                                   // router
    set_w(8, uint64_t(vocab) * H);                                       // head

    std::vector<flyx_block> blocks(6);
    // 0: embed
    blocks[0] = {};
    blocks[0].kind = FLYX_BLOCK_EMBED;
    blocks[0].embed.table = 0;
    blocks[0].embed.hidden = H;
    blocks[0].embed.vocab = vocab;
    blocks[0].embed.norm.w = -1;
    // 1: layer 0 attn (window = 2048)
    blocks[1] = {};
    blocks[1].kind = FLYX_BLOCK_ATTN;
    blocks[1].attn.hidden = H;
    blocks[1].attn.n_heads = n_heads;
    blocks[1].attn.n_kv = n_kv;
    blocks[1].attn.head_dim = head_dim;
    blocks[1].attn.window = 2048;
    blocks[1].attn.q = 1;
    blocks[1].attn.k = 2;
    blocks[1].attn.v = 3;
    blocks[1].attn.o = 4;
    blocks[1].attn.norm.w = blocks[1].attn.q_norm.w = blocks[1].attn.k_norm.w = blocks[1].attn.post_norm.w = -1;
    // 2: layer 0 moe
    blocks[2] = {};
    blocks[2].kind = FLYX_BLOCK_MOE;
    blocks[2].moe.hidden = H;
    blocks[2].moe.inter = moe_inter;
    blocks[2].moe.n_experts = n_experts;
    blocks[2].moe.top_k = top_k;
    blocks[2].moe.gate_up = 5;
    blocks[2].moe.gate = blocks[2].moe.up = -1;
    blocks[2].moe.down = 6;
    blocks[2].moe.router = 7;
    blocks[2].moe.norm.w = -1;
    // 3: layer 1 attn (full window = 0)
    blocks[3] = blocks[1];
    blocks[3].attn.window = 0;
    // 4: layer 1 moe
    blocks[4] = blocks[2];
    // 5: head
    blocks[5] = {};
    blocks[5].kind = FLYX_BLOCK_HEAD;
    blocks[5].head.w = 8;
    blocks[5].head.hidden = H;
    blocks[5].head.vocab = vocab;
    blocks[5].head.vocab_out = vocab;
    blocks[5].head.norm.w = -1;

    flyx_model_desc d{};
    d.hidden = H;
    d.vocab = vocab;
    d.weights = weights.data();
    d.n_weights = int32_t(weights.size());
    d.blocks = blocks.data();
    d.n_blocks = int32_t(blocks.size());

    std::vector<flyx_node> prog;
    for (int i = 0; i < 6; ++i) {
      flyx_node n{};
      n.kind = FLYX_NODE_RUN;
      n.block = i;
      prog.push_back(n);
    }
    return ExactStepWorkModel::from_desc(d, prog,
                                         kv_fp8 ? kv_storage::KvFormat::fp8 : kv_storage::KvFormat::binary16);
  };

  auto m_bf16 = build_work_model(2.0, 128, 8, /*kv_fp8=*/false);
  auto m_nvfp4 = build_work_model(0.5625, 128, 8, /*kv_fp8=*/false);
  auto m_nvfp4_fp8kv = build_work_model(0.5625, 128, 8, /*kv_fp8=*/true);
  auto m_e8_k2 = build_work_model(0.5625, 8, 2, /*kv_fp8=*/true);
  auto m_e256_k8 = build_work_model(0.5625, 256, 8, /*kv_fp8=*/true);

  // Minimal 4-step manifest (embed, visit 0, visit 1, head) with zero object bytes so ExactStepWorkModel's
  // exact descriptor geometry drives all weight/KV/FLOP numbers directly.
  ResourceManifest man;
  {
    ResourceStep s0;
    s0.kind = StepKind::embed;
    s0.rows = 1;
    man.steps.push_back(s0);
    ResourceStep s1;
    s1.kind = StepKind::layer;
    s1.visit = 0;
    s1.physical_layer = 0;
    s1.rows = 1;
    man.steps.push_back(s1);
    ResourceStep s2;
    s2.kind = StepKind::layer;
    s2.visit = 1;
    s2.physical_layer = 1;
    s2.rows = 1;
    man.steps.push_back(s2);
    ResourceStep s3;
    s3.kind = StepKind::head;
    s3.rows = 1;
    man.steps.push_back(s3);
  }

  // 1. BF16 vs NVFP4: identical FLOPs, exact quantization weight ratio (~3.5556x).
  const StepWorkEstimate w_bf16 = m_bf16->estimate_step(man, 1, /*rows=*/8, /*ctx_pos=*/16384);
  const StepWorkEstimate w_nvfp4 = m_nvfp4->estimate_step(man, 1, /*rows=*/8, /*ctx_pos=*/16384);
  CHECK(std::fabs(w_bf16.compute_flops - w_nvfp4.compute_flops) < 1e-3);
  CHECK(std::fabs(w_bf16.attn_flops - w_nvfp4.attn_flops) < 1e-3);
  const double w_ratio = w_bf16.weight_read_bytes / w_nvfp4.weight_read_bytes;
  CHECK(std::fabs(w_ratio - (2.0 / 0.5625)) < 1e-3);

  // 2. Sliding window (layer 0 = 2048) vs full context (layer 1 = 16384) + GQA 8:1 exact SDPA & KV bytes.
  const StepWorkEstimate w_win = m_nvfp4->estimate_step(man, 1, /*rows=*/1, /*ctx_pos=*/16384);
  const StepWorkEstimate w_full = m_nvfp4->estimate_step(man, 2, /*rows=*/1, /*ctx_pos=*/16384);
  const double expected_win_attn = 4.0 * 1.0 * 32.0 * 128.0 * 2048.0;
  const double expected_full_attn = 4.0 * 1.0 * 32.0 * 128.0 * 16384.0;
  CHECK(std::fabs(w_win.attn_flops - expected_win_attn) < 1.0);
  CHECK(std::fabs(w_full.attn_flops - expected_full_attn) < 1.0);
  CHECK(std::fabs(w_full.kv_read_bytes - 8.0 * w_win.kv_read_bytes) < 1.0);

  // 3. FP8 KV reads the bytes its cache keeps, half of binary16's and its scales, with identical SDPA FLOPs.
  const auto kv_row = [](kv_storage::KvFormat f) {
    return double(interfaces::op_sizing::kv_exact_row_bytes(/*n_kv=*/4, /*head_dim=*/128, f));
  };
  const double fp8_share = kv_row(kv_storage::KvFormat::fp8) / kv_row(kv_storage::KvFormat::binary16);
  const StepWorkEstimate w_full_fp8 = m_nvfp4_fp8kv->estimate_step(man, 2, /*rows=*/1, /*ctx_pos=*/16384);
  CHECK(std::fabs(w_full_fp8.attn_flops - w_full.attn_flops) < 1.0);
  CHECK(std::fabs(w_full_fp8.kv_read_bytes - fp8_share * w_full.kv_read_bytes) < 1.0);

  // 4. MoE E=8,K=2 vs E=128,K=8 vs E=256,K=8: exact active expert FLOPs & expected_expert_touch_share scaling.
  const StepWorkEstimate e8 = m_e8_k2->estimate_step(man, 2, /*rows=*/8, /*ctx_pos=*/1024);
  const StepWorkEstimate e128 = m_nvfp4_fp8kv->estimate_step(man, 2, /*rows=*/8, /*ctx_pos=*/1024);
  const StepWorkEstimate e256 = m_e256_k8->estimate_step(man, 2, /*rows=*/8, /*ctx_pos=*/1024);
  CHECK(e128.moe_n_experts == 128 && e128.moe_top_k == 8);
  CHECK(e256.moe_n_experts == 256 && e256.moe_top_k == 8);
  // E=256,K=8 vs E=128,K=8 have identical active expert FLOPs (except tiny 2*H*(256-128) router delta)
  // while E=256 touches slightly more distinct experts at R=8 than E=128 (less collision)!
  const double expected_moe_flops_k8 = 8.0 * 8.0 * 6.0 * 4096.0 * 1536.0;
  const double expected_moe_flops_k2 = 8.0 * 2.0 * 6.0 * 4096.0 * 1536.0;
  CHECK(std::fabs((e128.compute_flops - e8.compute_flops) -
                  ((expected_moe_flops_k8 - expected_moe_flops_k2) + 8.0 * 2.0 * 4096.0 * (128.0 - 8.0))) < 1.0);
  CHECK(e256.weight_read_bytes > e128.weight_read_bytes);

  // 5. prefill_pass_flops matches exact per-step sum (visit 0 + visit 1 + head).
  const double pf_flops = m_nvfp4_fp8kv->prefill_pass_flops(/*rows=*/4096, /*pos_begin=*/0);
  const StepWorkEstimate pf0 = m_nvfp4_fp8kv->estimate_step(man, 1, 4096, 0);
  const StepWorkEstimate pf1 = m_nvfp4_fp8kv->estimate_step(man, 2, 4096, 0);
  const StepWorkEstimate pfh = m_nvfp4_fp8kv->estimate_step(man, 3, 4096, 0);
  CHECK(std::fabs(pf_flops - (pf0.compute_flops + pf1.compute_flops + pfh.compute_flops)) < 1.0);

  // 6. A decode round's weight bytes grow with speculative batch width R on MoE models.  With every weight on the
  //    device and every K/V position in host memory, decode_round_reads gives the weights and the K/V apart.
  const auto round_reads = [](const auto& model, int rows, int64_t ctx) {
    return model->decode_round_reads(rows, ctx, {}, nullptr, /*kv_device_positions=*/0);
  };
  const double b_r1 = round_reads(m_nvfp4_fp8kv, 1, 16384).hbm_bytes;
  const double b_r8 = round_reads(m_nvfp4_fp8kv, 8, 16384).hbm_bytes;
  CHECK(b_r1 > 0.0 && b_r8 > b_r1 * 2.0);

  // 7. A decode round's K/V bytes are estimate_step's decode K/V reads summed over the visits: window-capped on layer
  //    0, whose cache stays binary16, and the whole live context on layer 1, fewer bytes with FP8 K/V.
  const double kv_16k = round_reads(m_nvfp4, 1, 16384).host_read_bytes;
  const double kv_1k = round_reads(m_nvfp4, 1, 1024).host_read_bytes;
  CHECK(std::fabs(kv_16k - (w_win.kv_read_bytes + w_full.kv_read_bytes)) < 1.0);
  const StepWorkEstimate kv1k_0 = m_nvfp4->estimate_step(man, 1, /*rows=*/1, /*ctx_pos=*/1024);
  const StepWorkEstimate kv1k_1 = m_nvfp4->estimate_step(man, 2, /*rows=*/1, /*ctx_pos=*/1024);
  CHECK(std::fabs(kv_1k - (kv1k_0.kv_read_bytes + kv1k_1.kv_read_bytes)) < 1.0);
  CHECK(kv_16k > kv_1k);
  CHECK(std::fabs(round_reads(m_nvfp4_fp8kv, 1, 16384).host_read_bytes -
                  (w_win.kv_read_bytes + w_full_fp8.kv_read_bytes)) < 1.0);

  // 8. A layer-major pass's work, slice by slice at absolute positions (a 64K continuation, 4096 rows in slices of
  //    1536 with a 1024-row tail), equals estimate_step summed over its layer steps; GEMM and attention apart; the
  //    head's one row and the embedding gather are the held memory-bound bytes.
  const int64_t cont = 65536;
  const PrefillPassWork pw = m_nvfp4_fp8kv->prefill_pass_work(/*rows=*/4096, cont, /*slice_rows=*/1536);
  double step_gemm = 0.0, step_attn = 0.0, tail_gemm = 0.0;
  for (const int64_t start : {cont, cont + 1536, cont + 3072}) {
    const int r = start == cont + 3072 ? 1024 : 1536;
    for (const int s : {1, 2}) {
      const StepWorkEstimate w = m_nvfp4_fp8kv->estimate_step(man, s, r, start);
      step_gemm += w.compute_flops - w.attn_flops;
      step_attn += w.attn_flops;
      if (r == 1024) tail_gemm += w.compute_flops - w.attn_flops;
    }
  }
  CHECK(std::fabs(pw.gemm_flops - step_gemm) < 1.0);
  CHECK(std::fabs(pw.attn_flops - step_attn) <= 1e-9 * step_attn);
  CHECK(pw.tail_rows == 1024 && std::fabs(pw.tail_gemm_flops - tail_gemm) < 1.0);
  const StepWorkEstimate emb = m_nvfp4_fp8kv->estimate_step(man, 0, 4096, cont);
  CHECK(std::fabs(pw.held_bytes - (pfh.weight_read_bytes + emb.weight_read_bytes)) < 1.0);
  const PrefillPassWork whole = m_nvfp4_fp8kv->prefill_pass_work(4096, cont, 0);
  CHECK(whole.tail_rows == 0 && whole.tail_gemm_flops == 0.0);
  CHECK(std::fabs(whole.gemm_flops - pw.gemm_flops) < 1.0);  // GEMM work does not depend on the slicing
  CHECK(whole.attn_flops > 0.0 && std::fabs(whole.attn_flops - pw.attn_flops) <= 1e-9 * pw.attn_flops);
}

// A3 calibration: what a polluted window may not move.  (Synthetic formula inputs, not measured GPU speeds.)
void test_a3_calibration_polluted_windows_fit_nothing() {
  const HardwareSpeeds base = make_test_speeds();
  auto unchanged = [&](const HardwareSpeeds& sp) {
    bool same = sp.gpu_compute_flops_per_ms == base.gpu_compute_flops_per_ms &&
                sp.gpu_attn_flops_per_ms == base.gpu_attn_flops_per_ms &&
                sp.gpu_hbm_bytes_per_ms == base.gpu_hbm_bytes_per_ms &&
                sp.pcie_h2d_bytes_per_ms == base.pcie_h2d_bytes_per_ms &&
                sp.pcie_d2h_bytes_per_ms == base.pcie_d2h_bytes_per_ms &&
                sp.stage_bytes_per_ms == base.stage_bytes_per_ms && sp.version == base.version &&
                sp.price_revision == base.price_revision && sp.gemm_anchors.size() == base.gemm_anchors.size();
    for (size_t i = 0; same && i < sp.gemm_anchors.size(); ++i) {
      same = sp.gemm_anchors[i].flops_per_ms == base.gemm_anchors[i].flops_per_ms;
    }
    return same;
  };
  ExecutionMetrics wide;
  wide.rows = 8192;
  wide.compute_ms = 100.0;
  wide.total_flops = 8.0e12;

  // 1. A host wall clock is never device time.
  {
    HardwareSpeeds sp = base;
    CHECK(!sp.ingest(wide));
    CHECK(unchanged(sp));
    ExecutionMetrics narrow = wide;
    narrow.rows = 64;
    narrow.total_flops = 4.0e9;
    CHECK(!sp.ingest(narrow));
    CHECK(unchanged(sp));
  }
  // 2. Mapped reads or CPU cold experts inside the kernels: no compute rate, and the link's copies shared it too.
  {
    HardwareSpeeds sp = base;
    ExecutionMetrics m = wide;
    m.compute_events = true;
    m.host_in_kernels = true;
    m.h2d_bytes = 512ull << 20;
    m.h2d_ms = 40.0;
    m.d2h_bytes = 256ull << 20;
    m.d2h_ms = 20.0;
    CHECK(!sp.ingest(m));
    CHECK(unchanged(sp));
  }
  // 3. Staging beside the copies (DDR shared), its stage_ms a sum over workers: no H2D, D2H or staging rate.
  {
    HardwareSpeeds sp = base;
    ExecutionMetrics m;
    m.rows = 4096;
    m.h2d_bytes = 512ull << 20;
    m.h2d_ms = 40.0;
    m.d2h_bytes = 256ull << 20;
    m.d2h_ms = 20.0;
    m.stage_bytes = 256ull << 20;
    m.stage_ms = 10.0;
    CHECK(!sp.ingest(m));
    CHECK(unchanged(sp));
  }
  // 4. A decode round with mapped reads in it is not HBM time.
  {
    HardwareSpeeds sp = base;
    ExecutionMetrics m;
    m.rows = 1;
    m.is_decode_round = true;
    m.host_in_kernels = true;
    m.total_weight_bytes = 1.0e9;
    m.compute_ms = 5.0;
    CHECK(!sp.ingest(m));
    CHECK(unchanged(sp));
  }
  // 5. Attention past the held share: GEMM and attention are not separable from the window, so neither moves.
  {
    HardwareSpeeds sp = base;
    ExecutionMetrics m;
    m.rows = 4096;
    m.compute_events = true;
    m.attn_flops = 8.0e12;               // 50 ms at the 160 TFLOP/s attention rate
    m.total_flops = m.attn_flops + 1.0e12;
    m.compute_ms = 60.0;
    CHECK(!sp.ingest(m));
    CHECK(unchanged(sp));
  }
  // 6. Non-finite windows.
  {
    HardwareSpeeds sp = base;
    ExecutionMetrics m = wide;
    m.compute_events = true;
    m.compute_ms = std::nan("");
    CHECK(!sp.ingest(m));
    m.compute_ms = 100.0;
    m.total_flops = std::numeric_limits<double>::infinity();
    CHECK(!sp.ingest(m));
    CHECK(unchanged(sp));
  }
}

// A3 calibration: clean windows fit exactly what they identify.  (Synthetic formula inputs.)
void test_a3_calibration_clean_windows() {
  const HardwareSpeeds base = make_test_speeds();
  // 1. Copies alone fit H2D and D2H; copies in a window with any staging beside them shared host DDR with it and
  //    stay unfitted (staging itself is probed at load, never fitted from online worker sums).
  {
    HardwareSpeeds sp = base;
    ExecutionMetrics m;
    m.h2d_bytes = 64ull << 20;
    m.h2d_ms = 2.0;  // 33.5 MB/ms against 24
    m.d2h_bytes = 64ull << 20;
    m.d2h_ms = 2.0;
    CHECK(sp.ingest(m));
    CHECK(sp.pcie_h2d_bytes_per_ms > base.pcie_h2d_bytes_per_ms);
    CHECK(sp.pcie_d2h_bytes_per_ms > base.pcie_d2h_bytes_per_ms);
    CHECK(sp.stage_bytes_per_ms == base.stage_bytes_per_ms);
    CHECK(sp.gpu_compute_flops_per_ms == base.gpu_compute_flops_per_ms);

    HardwareSpeeds st = base;
    m.stage_bytes = 64ull << 20;
    m.stage_ms = 3.0;  // 22.4 MB/ms against 14
    CHECK(!st.ingest(m));
    CHECK(st.stage_bytes_per_ms == base.stage_bytes_per_ms);
    CHECK(st.pcie_h2d_bytes_per_ms == base.pcie_h2d_bytes_per_ms);
    CHECK(st.pcie_d2h_bytes_per_ms == base.pcie_d2h_bytes_per_ms);
  }
  // 2. GEMM is fitted from the window less attention (at its 160 TFLOP/s rate) and the held head/embed bytes (at
  //    600 GB/s): 4 TFLOP GEMM priced 20 ms at the 4096-row anchor, run in 43 - 2 - 1 = 40 ms -> scale 0.5, implied
  //    peak 100 TFLOP/s, first wide sample 200 * 0.45 + 100 * 0.55 = 145.  Attention stays 160.
  {
    HardwareSpeeds sp = base;
    ExecutionMetrics m;
    m.rows = 4096;
    m.compute_events = true;
    m.attn_flops = 0.32e12;
    m.total_flops = 4.0e12 + m.attn_flops;
    m.held_hbm_bytes = 600.0e6;
    m.compute_ms = 43.0;
    CHECK(sp.ingest(m));
    CHECK(std::fabs(sp.gpu_compute_flops_per_ms - 145.0e9) < 1.0e3);
    CHECK(sp.gpu_attn_flops_per_ms == base.gpu_attn_flops_per_ms);
    CHECK(std::fabs(sp.gemm_anchors.back().flops_per_ms - 145.0e9) < 1.0e3);
  }
  // 2b. The same window with an embedding table read in place from host memory, 2 ms more at the current rate: the same
  //     fit, and the in-place rate stays.  Reads past the held share, of unknown bytes, or beside a copy fit nothing.
  {
    ExecutionMetrics m;
    m.rows = 4096;
    m.compute_events = true;
    m.attn_flops = 0.32e12;
    m.total_flops = 4.0e12 + m.attn_flops;
    m.held_hbm_bytes = 600.0e6;
    m.compute_ms = 45.0;
    m.host_in_kernels = true;
    m.host_read_bytes = 2.0 * base.host_read_bytes_per_ms;
    HardwareSpeeds sp = base;
    CHECK(sp.ingest(m));
    CHECK(std::fabs(sp.gpu_compute_flops_per_ms - 145.0e9) < 1.0e3);
    CHECK(sp.host_read_bytes_per_ms == base.host_read_bytes_per_ms && sp.fitted_host_read_bytes_per_ms <= 0.0);
    m.host_read_bytes = 20.0 * base.host_read_bytes_per_ms;
    HardwareSpeeds beside = base;
    CHECK(!beside.ingest(m));
    m.host_read_bytes = 0.0;
    HardwareSpeeds unknown = base;
    CHECK(!unknown.ingest(m));
    // A copy or staging in the window shares the link with the reads, and the kernels may wait on it: no fit.
    m.host_read_bytes = 2.0 * base.host_read_bytes_per_ms;
    m.h2d_bytes = 64ull << 20;
    m.h2d_ms = 3.0;
    HardwareSpeeds copied = base;
    CHECK(!copied.ingest(m) && copied.gpu_compute_flops_per_ms == base.gpu_compute_flops_per_ms);
    m.h2d_bytes = 0;
    m.h2d_ms = 0.0;
    m.stage_bytes = 64ull << 20;
    m.stage_ms = 3.0;
    HardwareSpeeds staged = base;
    CHECK(!staged.ingest(m) && staged.gpu_compute_flops_per_ms == base.gpu_compute_flops_per_ms);
    m.stage_bytes = 0;
    m.stage_ms = 0.0;
    // A window of 100 ms whose GEMMs are priced at 20 and its reads at 4: both rests are a quarter of it at most, and
    // the larger part, the GEMMs, takes the time: the curve slows, and the in-place rate is not fitted.
    m.compute_ms = 100.0;
    m.host_read_bytes = 4.0 * base.host_read_bytes_per_ms;
    HardwareSpeeds both = base;
    CHECK(both.ingest(m));
    CHECK(both.gpu_compute_flops_per_ms < base.gpu_compute_flops_per_ms && both.fitted_host_read_bytes_per_ms <= 0.0);
  }
  // 3. A narrower last slice is priced at its own width: 4096-row slices with a 512-row tail at 1 GFLOP a row price
  //    20.48 + 3.2 ms; run in 47.36 ms -> scale exactly 0.5 again (pricing the tail at 4096 rows would give 143.5).
  {
    HardwareSpeeds sp = base;
    ExecutionMetrics m;
    m.rows = 4096;
    m.compute_events = true;
    m.tail_rows = 512;
    m.tail_flops = 0.512e12;
    m.total_flops = 4.096e12 + m.tail_flops;
    m.compute_ms = 47.36;
    CHECK(sp.ingest(m));
    CHECK(std::fabs(sp.gpu_compute_flops_per_ms - 145.0e9) < 1.0e3);
  }
  // 4. A plain, all-resident decode round fits HBM from its weights + K/V bytes.
  {
    HardwareSpeeds sp = base;
    ExecutionMetrics m;
    m.rows = 1;
    m.is_decode_round = true;
    m.total_weight_bytes = 4.0e9;
    m.compute_ms = 5.0;  // 800 MB/ms against 600
    CHECK(sp.ingest(m));
    CHECK(sp.gpu_hbm_bytes_per_ms > base.gpu_hbm_bytes_per_ms);
    CHECK(sp.gpu_compute_flops_per_ms == base.gpu_compute_flops_per_ms);
  }
}

// A3 calibration: one outlier moves a rate by a bounded step.  (Synthetic formula inputs.)
void test_a3_calibration_outliers_bounded() {
  const HardwareSpeeds base = make_test_speeds();
  ExecutionMetrics m;
  m.rows = 4096;
  m.compute_events = true;
  m.total_flops = 4.0e12;  // 20 ms at the 4096-row anchor
  // 1. A first wide sample 100x slow is clamped to a quarter of the seed: 0.45 + 0.55 * 0.25 of it.
  {
    HardwareSpeeds sp = base;
    m.compute_ms = 2000.0;
    CHECK(sp.ingest(m));
    CHECK(std::fabs(sp.gpu_compute_flops_per_ms - 200.0e9 * (0.45 + 0.55 * 0.25)) < 1.0e3);
  }
  // 2. Past the first sample, a 10x stall moves the curve by exp(-0.2 * 0.65) at most.
  {
    HardwareSpeeds sp = base;
    sp.online_wide_samples = 1;
    m.compute_ms = 200.0;
    CHECK(sp.ingest(m));
    CHECK(sp.gpu_compute_flops_per_ms >= 200.0e9 * std::exp(-0.13) * (1.0 - 1e-12));
    CHECK(sp.gpu_compute_flops_per_ms < 200.0e9);
  }
  // 3. A narrow anchor 10x fast is Huber-bounded per sample and never passes its wider neighbour (monotone curve).
  {
    HardwareSpeeds sp = base;
    ExecutionMetrics n;
    n.rows = 64;
    n.compute_events = true;
    n.total_flops = 8.0e10;  // 1 ms at the 64-row anchor's 80 TFLOP/s
    n.compute_ms = 0.1001;   // ~10x
    CHECK(sp.ingest(n));
    CHECK(sp.gemm_anchors[1].flops_per_ms <= 80.0e9 * std::exp(0.13) * (1.0 + 1e-12));
    for (int i = 0; i < 40; ++i) sp.ingest(n);
    CHECK(sp.gemm_anchors[1].flops_per_ms <= sp.gemm_anchors[2].flops_per_ms);
    CHECK(sp.gemm_anchors[1].flops_per_ms == 160.0e9);
  }
}

// A3 calibration: price_revision counts every change, version only >= 15% drift, narrow anchors included.
void test_a3_calibration_version_and_price_revision() {
  // 1. A 1% H2D step is a price revision, not a replanning version.
  {
    HardwareSpeeds sp = make_test_speeds();
    const uint64_t v0 = sp.version, pr0 = sp.price_revision;
    ExecutionMetrics m;
    m.h2d_bytes = 64ull << 20;
    m.h2d_ms = double(64ull << 20) / (24.0e6 * 1.05);
    CHECK(sp.ingest(m));
    CHECK(sp.price_revision == pr0 + 1 && sp.version == v0);
  }
  // 2. A narrow anchor drifting >= 15% from its versioned price bumps version (it used to go unreported): 2x fast
  //    samples at 64 rows step it by exp(0.13) = +13.9% (no bump), then +29.7% (one bump).
  {
    HardwareSpeeds sp = make_test_speeds();
    const uint64_t v0 = sp.version, pr0 = sp.price_revision;
    ExecutionMetrics n;
    n.rows = 64;
    n.compute_events = true;
    n.total_flops = 1.6e11;  // 2 ms at 80 TFLOP/s
    n.compute_ms = 1.0;
    CHECK(sp.ingest(n));
    CHECK(sp.version == v0 && sp.price_revision == pr0 + 1);
    CHECK(sp.ingest(n));
    CHECK(sp.version == v0 + 1 && sp.price_revision == pr0 + 2);
    CHECK(sp.gpu_compute_flops_per_ms == 200.0e9);  // the wide curve is untouched by a narrow sample
  }
  // 3. A new narrow anchor goes in sorted, inside the measured curve, stepped from the width's interpolated price like
  //    any update (one 2x-slow sample: exp(-0.2 * 0.65), no version yet), versioned against that former price.
  {
    HardwareSpeeds sp = make_test_speeds();
    const uint64_t v0 = sp.version, pr0 = sp.price_revision;
    const double before = sp.effective_flops_per_ms(128);  // 106.7 TFLOP/s: a third of the way from 64 to 512 rows
    ExecutionMetrics n;
    n.rows = 128;
    n.compute_events = true;
    n.total_flops = before * 1.0;  // 1 ms at the interpolated price
    n.compute_ms = 2.0;            // half of it
    CHECK(sp.ingest(n));
    CHECK(sp.gemm_anchors.size() == 5 && sp.gemm_anchors[2].rows == 128);
    CHECK(std::fabs(sp.gemm_anchors[2].flops_per_ms - before * std::exp(-0.13)) <= 1e-9 * before);
    CHECK(sp.version == v0 && sp.price_revision == pr0 + 1);
    // The second sample updates that anchor (no second insert) by 0.2 of the log gap to the observation: 0.785 of
    // the versioned price (83.7 TFLOP/s), a 21% drift, so a new version.
    CHECK(sp.ingest(n));
    CHECK(sp.gemm_anchors.size() == 5);
    CHECK(std::fabs(sp.gemm_anchors[2].flops_per_ms - before * std::exp(-0.13 + 0.2 * (std::log(0.5) + 0.13))) <=
          1e-9 * before);
    CHECK(sp.version == v0 + 1 && sp.price_revision == pr0 + 2);
    // Further slow samples stop at the 64-row neighbour's 80 TFLOP/s: the curve stays monotone in rows, and a sample
    // held there revises no price.
    for (int k = 0; k < 8; ++k) sp.ingest(n);
    CHECK(sp.gemm_anchors.size() == 5);
    CHECK(sp.gemm_anchors[2].flops_per_ms == sp.gemm_anchors[1].flops_per_ms);
    const uint64_t pr_held = sp.price_revision, v_held = sp.version;
    CHECK(!sp.ingest(n));
    CHECK(sp.price_revision == pr_held && sp.version == v_held);
    for (size_t i = 1; i < sp.gemm_anchors.size(); ++i) {
      CHECK(sp.gemm_anchors[i - 1].rows < sp.gemm_anchors[i].rows);
      CHECK(sp.gemm_anchors[i - 1].flops_per_ms <= sp.gemm_anchors[i].flops_per_ms);
    }
  }
  // 4. No anchor past it (or none at all): a lone narrow point would price every wider pass, so it is not inserted.
  {
    HardwareSpeeds sp = make_test_speeds();
    sp.gemm_anchors = {{1, 8.0e9}, {64, 80.0e9}};
    ExecutionMetrics n;
    n.rows = 256;
    n.compute_events = true;
    n.total_flops = 1.0e11;
    n.compute_ms = 1.0;
    CHECK(!sp.ingest(n));
    CHECK(sp.gemm_anchors.size() == 2);
    sp.gemm_anchors.clear();
    CHECK(!sp.ingest(n));
    CHECK(sp.gemm_anchors.empty());
  }
  // 5. One window, one revision: copies or exclusive staging that moved their rates still revise prices when the
  //    same window's narrow GEMM sample is held at its neighbour (the 64-row anchor already at the 512-row 160
  //    TFLOP/s; a 2x-fast sample would step past it).
  {
    HardwareSpeeds held = make_test_speeds();
    held.gemm_anchors[1].flops_per_ms = held.gemm_anchors[2].flops_per_ms;
    ExecutionMetrics n;
    n.rows = 64;
    n.compute_events = true;
    n.total_flops = 3.2e11;  // 2 ms at 160 TFLOP/s
    n.compute_ms = 1.0;
    {
      HardwareSpeeds sp = held;
      ExecutionMetrics m = n;
      m.h2d_bytes = 64ull << 20;
      m.h2d_ms = 2.0;  // 33.5 MB/ms against 24: +6.9%, no version
      m.d2h_bytes = 64ull << 20;
      m.d2h_ms = 2.0;  // against 22: +8.8%
      CHECK(sp.ingest(m));
      CHECK(sp.pcie_h2d_bytes_per_ms > held.pcie_h2d_bytes_per_ms);
      CHECK(sp.pcie_d2h_bytes_per_ms > held.pcie_d2h_bytes_per_ms);
      CHECK(sp.gemm_anchors[1].flops_per_ms == held.gemm_anchors[1].flops_per_ms);
      CHECK(sp.price_revision == held.price_revision + 1 && sp.version == held.version);
      CHECK(sp.online_samples == held.online_samples + 1);
    }
  }
  // 6. A fit that lands where it started revises nothing: every rate observed at exactly its current price.  A wide
  //    pass still counts as a wide sample (the first one's brisk step is spent).
  {
    HardwareSpeeds sp = make_test_speeds();
    sp.online_wide_samples = 1;
    const HardwareSpeeds before = sp;
    ExecutionMetrics c;
    c.h2d_bytes = 48000000;  // 24 MB/ms
    c.h2d_ms = 2.0;
    c.d2h_bytes = 44000000;  // 22 MB/ms
    c.d2h_ms = 2.0;
    CHECK(!sp.ingest(c));
    ExecutionMetrics s;
    s.stage_bytes = 28000000;  // 14 MB/ms
    s.stage_ms = 2.0;
    CHECK(!sp.ingest(s));
    ExecutionMetrics d;
    d.rows = 1;
    d.is_decode_round = true;
    d.total_weight_bytes = 3.0e9;  // 600 MB/ms
    d.compute_ms = 5.0;
    CHECK(!sp.ingest(d));
    ExecutionMetrics n;
    n.rows = 64;
    n.compute_events = true;
    n.total_flops = 8.0e10;  // the 64-row anchor's 80 TFLOP/s
    n.compute_ms = 1.0;
    CHECK(!sp.ingest(n));
    ExecutionMetrics w;
    w.rows = 4096;
    w.compute_events = true;
    w.total_flops = 4.0e12;  // the 4096-row anchor's 200 TFLOP/s
    w.compute_ms = 20.0;
    CHECK(!sp.ingest(w));
    CHECK(sp.online_wide_samples == before.online_wide_samples + 1);
    CHECK(sp.pcie_h2d_bytes_per_ms == before.pcie_h2d_bytes_per_ms &&
          sp.pcie_d2h_bytes_per_ms == before.pcie_d2h_bytes_per_ms &&
          sp.stage_bytes_per_ms == before.stage_bytes_per_ms &&
          sp.gpu_hbm_bytes_per_ms == before.gpu_hbm_bytes_per_ms &&
          sp.gpu_compute_flops_per_ms == before.gpu_compute_flops_per_ms);
    CHECK(sp.gemm_anchors.size() == before.gemm_anchors.size());
    for (size_t i = 0; i < sp.gemm_anchors.size(); ++i) {
      CHECK(sp.gemm_anchors[i].flops_per_ms == before.gemm_anchors[i].flops_per_ms);
    }
    CHECK(sp.price_revision == before.price_revision && sp.version == before.version);
    CHECK(sp.online_samples == before.online_samples);
  }
  // 7. A new anchor at exactly its width's interpolated price is still a new knot (the curve around it is then
  //    interpolated from it, equal only up to rounding): one revision.  The same price there again revises nothing.
  {
    HardwareSpeeds sp = make_test_speeds();
    const uint64_t v0 = sp.version, pr0 = sp.price_revision;
    const double at128 = sp.effective_flops_per_ms(128);
    ExecutionMetrics n;
    n.rows = 128;
    n.compute_events = true;
    n.total_flops = at128;  // 1 ms at the interpolated price
    n.compute_ms = 1.0;
    CHECK(sp.ingest(n));
    CHECK(sp.gemm_anchors.size() == 5 && sp.gemm_anchors[2].rows == 128 && sp.gemm_anchors[2].flops_per_ms == at128);
    CHECK(sp.price_revision == pr0 + 1 && sp.version == v0);
    CHECK(!sp.ingest(n));
    CHECK(sp.gemm_anchors.size() == 5 && sp.price_revision == pr0 + 1 && sp.version == v0);
  }
}

// A3 calibration: decode sampling is <= 1% of rounds, counted across requests, decided before any work.
void test_a3_decode_sampling_cadence() {
  auto bound_loop = [](UnifiedExecutionLoop* loop, SpeedFeedbackQueue* q) {
    LoopContext lctx;
    lctx.feedback_queue = q;
    loop->bind(lctx, SessionBinding{});
  };
  // 1. One long request: at most one round in 100, never its first.
  {
    SpeedFeedbackQueue q;
    UnifiedExecutionLoop loop;
    bound_loop(&loop, &q);
    int sampled = 0, last = -1, min_gap = 1 << 30;
    for (int r = 0; r < 1000; ++r) {
      if (!loop.sample_decode_round(5.0)) continue;
      CHECK(r != 0);
      if (last >= 0) min_gap = std::min(min_gap, r - last);
      last = r;
      ++sampled;
    }
    CHECK(sampled >= 9 && sampled <= 10);
    CHECK(min_gap >= int(UnifiedExecutionLoop::kMinDecodeSampleInterval));
  }
  // 2. Sixty 5-round requests on one engine queue: the count carries over, so 300 rounds give 3 samples (a
  //    per-request count would sample each request's round 0: 60), and no request's first round is one.
  {
    SpeedFeedbackQueue q;
    int sampled = 0, sampled_first = 0;
    for (int req = 0; req < 60; ++req) {
      UnifiedExecutionLoop loop;
      bound_loop(&loop, &q);
      for (int r = 0; r < 5; ++r) {
        if (loop.sample_decode_round(5.0)) {
          ++sampled;
          sampled_first += r == 0;
        }
      }
    }
    CHECK(q.decode_rounds() == 300);
    CHECK(sampled == 3);
    CHECK(sampled_first == 0);
  }
  // 3. Fast rounds with costly events: the cadence controller's stricter stride (~400 at 0.01 ms rounds) wins.
  {
    SpeedFeedbackQueue q;
    UnifiedExecutionLoop loop;
    bound_loop(&loop, &q);
    int last = -1, min_gap_settled = 1 << 30, sampled = 0;
    for (int r = 0; r < 4000; ++r) {
      if (!loop.sample_decode_round(0.01)) continue;
      if (last >= 200) min_gap_settled = std::min(min_gap_settled, r - last);
      last = r;
      ++sampled;
    }
    CHECK(sampled >= 2 && sampled <= 4000 / 390 + 2);
    CHECK(min_gap_settled >= 390);
  }
  // 4. Every round counts once, whether it was asked first (then pushed with push_decode_sample) or handed straight
  //    to observe_step; an earlier round's refused claim does not decide a later observe_step, and a granted claim
  //    is pushed at most once.
  {
    SpeedFeedbackQueue q;
    UnifiedExecutionLoop loop;
    bound_loop(&loop, &q);
    ExecutionMetrics m;
    m.rows = 1;
    m.is_decode_round = true;
    m.compute_ms = 5.0;
    m.total_weight_bytes = 1.0e9;
    loop.push_decode_sample(m);  // nothing claimed: dropped
    CHECK(q.pending() == 0 && q.decode_rounds() == 0);
    for (int r = 0; r < 200; ++r) {
      if (r % 2 == 0) {
        if (loop.sample_decode_round(m.compute_ms)) loop.push_decode_sample(m);
      } else {
        loop.observe_step(m);  // follows a refused ask on every even round
      }
    }
    CHECK(q.decode_rounds() == 200);
    CHECK(q.pending() == 2);  // rounds 1 and 101, both observe_step rounds
    // A granted claim is pushed at most once.
    while (!loop.sample_decode_round(m.compute_ms)) {
    }
    loop.push_decode_sample(m);
    loop.push_decode_sample(m);
    CHECK(q.pending() == 3);
    // A granted round left unpushed (its window failed a check) does not decide the next round's observe_step:
    // that round counts on its own and, one past a grant, is refused.
    while (!loop.sample_decode_round(m.compute_ms)) {
    }
    const uint64_t rounds = q.decode_rounds();
    loop.observe_step(m);
    CHECK(q.pending() == 3 && q.decode_rounds() == rounds + 1);
    // Prefill passes are never rate-limited and never counted as decode rounds; push_decode_sample takes no prefill.
    ExecutionMetrics p;
    p.rows = 4096;
    loop.push_decode_sample(p);
    CHECK(q.pending() == 3);
    loop.observe_step(p);
    CHECK(q.pending() == 4 && q.decode_rounds() == rounds + 1);
  }
  // 5. A round observe_step was granted is pushed there, and only there: a push_decode_sample after it (both paths
  //    on one round) finds no open claim.
  {
    SpeedFeedbackQueue q;
    UnifiedExecutionLoop loop;
    bound_loop(&loop, &q);
    ExecutionMetrics m;
    m.rows = 1;
    m.is_decode_round = true;
    m.compute_ms = 5.0;
    m.total_weight_bytes = 1.0e9;
    for (int r = 0; r < 1000 && q.pending() == 0; ++r) loop.observe_step(m);
    CHECK(q.pending() == 1);
    loop.push_decode_sample(m);
    loop.push_decode_sample(m);
    CHECK(q.pending() == 1);
  }
}

void test_p2_cold_roofline_multistrategy_and_gate4() {
  // 1. PCIe 5.0 machine (RTX 5070 Ti): mapped 55 GB/s, CPU BW 67 GB/s, CPU compute 224 GFLOP/s.
  //    Even with bit-exact CPU enabled, CPU compute ceiling + handoff floor loses to GPU mapped at both R=1 and R=8!
  HardwareSpeeds pcie5{};
  pcie5.pcie_h2d_bytes_per_ms = 54.0e6;
  pcie5.host_read_bytes_per_ms = 55.0e6;
  pcie5.cpu_cold_bytes_per_ms = 67.0e6;
  pcie5.cpu_cold_flops_per_ms = 224.0e6;
  pcie5.gpu_hbm_bytes_per_ms = 773.0e6;
  pcie5.gpu_compute_flops_per_ms = 150.0e9;
  pcie5.gpu_launch_overhead_ms = 0.015;
  pcie5.gather_overhead_ms = 0.060;
  pcie5.gather_save_per_cold_ms = 0.0;
  pcie5.cpu_cold_bit_exact_with_gpu = true;

  const ColdMoeCost r1_p5 =
      pcie5.price_cold_moe_ms(/*rows=*/1, /*hot_gpu_ms=*/0.03, /*B=*/2.7e6, /*F=*/9.44e6, /*exp_cold=*/1.0,
                              /*handoff=*/8192, /*allow_cpu=*/true);
  CHECK(r1_p5.best == ColdStrategy::gpu_mapped);
  CHECK(r1_p5.gpu_mapped_ms < r1_p5.cpu_overlap_ms);
  CHECK(r1_p5.gpu_mapped_ms < r1_p5.gpu_gather_ms);

  const ColdMoeCost r8_p5 =
      pcie5.price_cold_moe_ms(/*rows=*/8, /*hot_gpu_ms=*/0.12, /*B=*/16.2e6, /*F=*/94.4e6, /*exp_cold=*/6.0,
                              /*handoff=*/65536, /*allow_cpu=*/true);
  CHECK(r8_p5.best == ColdStrategy::gpu_mapped);
  CHECK(r8_p5.cpu_overlap_ms > 0.44);  // 94.4 MFLOP / 224 GFLOP/s = 0.421 ms + wake floor > 0.44 ms!
  CHECK(r8_p5.gpu_mapped_ms < r8_p5.cpu_overlap_ms);

  // 2. PCIe 3.0 slow link (11 GB/s mapped) + DDR5 CPU (50 GB/s, 224 GFLOP/s): CPU beats GPU at BOTH R=1 and R=8!
  HardwareSpeeds pcie3 = pcie5;
  pcie3.pcie_h2d_bytes_per_ms = 12.0e6;
  pcie3.host_read_bytes_per_ms = 11.0e6;
  pcie3.cpu_cold_bytes_per_ms = 50.0e6;
  pcie3.gather_overhead_ms = 0.0;
  pcie3.ddr_contention_curve = {{0, 11.0e6, 0.0}, {8, 9.0e6, 44.0e6}};

  const ColdMoeCost r1_p3 =
      pcie3.price_cold_moe_ms(1, 0.03, 5.4e6, 18.88e6, 2.0, 8192, /*allow_cpu=*/true);
  CHECK(r1_p3.best == ColdStrategy::cpu_overlap || r1_p3.best == ColdStrategy::hybrid_split);
  CHECK(r1_p3.cpu_overlap_ms < r1_p3.gpu_mapped_ms * 0.5);
  CHECK(std::isfinite(r1_p3.hybrid_split_ms));

  const ColdMoeCost r8_p3 =
      pcie3.price_cold_moe_ms(8, 0.12, 16.2e6, 94.4e6, 6.0, 65536, /*allow_cpu=*/true);
  CHECK(r8_p3.best == ColdStrategy::cpu_overlap || r8_p3.best == ColdStrategy::hybrid_split);
  CHECK(r8_p3.best_ms < r8_p3.gpu_mapped_ms);

  // 3. Gate 4 guard: when cpu_cold_bit_exact_with_gpu == false (e.g., NVFP4 q8), auto mode NEVER picks CPU even on
  //    PCIe 3.0, while explicit force_cpu_compute == true still honors user opt-in.
  pcie3.cpu_cold_bit_exact_with_gpu = false;
  const ColdMoeCost g4_auto = pcie3.price_cold_moe_ms(1, 0.03, 5.4e6, 18.88e6, 2.0, 8192, /*allow_cpu=*/true);
  CHECK(g4_auto.best == ColdStrategy::gpu_mapped);
  CHECK(!std::isfinite(g4_auto.cpu_overlap_ms));
  const ColdMoeCost g4_force =
      pcie3.price_cold_moe_ms(1, 0.03, 5.4e6, 18.88e6, 2.0, 8192, /*allow_cpu=*/true, /*force_cpu=*/true);
  CHECK(g4_force.best == ColdStrategy::cpu_overlap);
  CHECK(std::isfinite(g4_force.cpu_overlap_ms));

  // 4. Side-stream Gather break-even crossover: small c=1 prefers mapped; large c=8 prefers gather!
  HardwareSpeeds gather_sp = pcie5;
  gather_sp.host_read_bytes_per_ms = 32.0e6;
  gather_sp.pcie_h2d_bytes_per_ms = 54.0e6;
  gather_sp.gather_overhead_ms = 0.090;
  gather_sp.gather_save_per_cold_ms = 0.015;
  const ColdMoeCost g_c1 = gather_sp.price_cold_moe_ms(1, 0.02, 2.7e6, 9.44e6, 1.0, 0, /*allow_cpu=*/false);
  const ColdMoeCost g_c8 = gather_sp.price_cold_moe_ms(8, 0.10, 21.6e6, 75.5e6, 8.0, 0, /*allow_cpu=*/false);
  CHECK(g_c1.best == ColdStrategy::gpu_mapped);
  CHECK(g_c8.best == ColdStrategy::gpu_gather);
}

void test_p2_unified_transition_and_huber_telemetry() {
  // 1. Unified full-duplex TransitionBytes pricer: pinned + pageable + KV reload || D2H + VMM.
  HardwareSpeeds sp{};
  sp.pcie_h2d_bytes_per_ms = 50.0e6;
  sp.pcie_d2h_bytes_per_ms = 40.0e6;
  sp.decode_copy_bytes_per_ms = 20.0e6;
  sp.gpu_hbm_bytes_per_ms = 750.0e6;
  sp.gpu_compute_flops_per_ms = 120.0e9;
  VmmCostModel vmm{};
  vmm.granule_bytes = 2ull << 20;
  vmm.map_ms_per_granule = 0.2;
  vmm.unmap_ms_per_granule = 0.3;
  vmm.access_ms_per_granule = 0.5;
  sp.vmm = vmm;

  TransitionBytes tr{};
  tr.h2d_pinned_bytes = 50ull * 1000000ull;    // 1.0 ms @ 50 MB/ms
  tr.h2d_pageable_bytes = 40ull * 1000000ull;  // 2.0 ms @ min(20, 50) MB/ms
  tr.kv_reload_bytes = 25ull * 1000000ull;     // 0.5 ms @ 50 MB/ms -> total H2D side = 3.5 ms
  tr.d2h_bytes = 200ull * 1000000ull;          // 5.0 ms @ 40 MB/ms -> dominates full-duplex seesaw!
  tr.vmm_granules = 4;                         // 4.0 ms VMM
  const TransitionTiming tt = sp.price_transition_components(tr);
  CHECK(std::fabs(tt.decode_copy_back_ms - 3.0) < 1e-6);
  CHECK(std::fabs(tt.kv_reload_ms - 0.5) < 1e-6);
  CHECK(std::fabs(tt.d2h_ms - 5.0) < 1e-6);
  CHECK(std::fabs(tt.vmm_ms - 4.0) < 1e-6);
  CHECK(std::fabs(tt.total_ms - 9.0) < 1e-6);  // max(3.5, 5.0) + 4.0 = 9.0 ms!
  CHECK(tt.stage_ring_alloc_ms == 0.0);

  // 1b. Pageable D2H lands in a pinned bounce and is copied out by the CPU: priced at min(copy, D2H), not pinned D2H.
  //     Both pageable directions share that one CPU copy (PCIe itself is full duplex).
  {
    HardwareSpeeds pg = sp;
    pg.vmm.reset();
    TransitionBytes out_only{};
    out_only.d2h_pageable_bytes = 40ull * 1000000ull;  // 2.0 ms @ min(20, 40) MB/ms (pinned D2H would be 1.0 ms)
    const TransitionTiming o = pg.price_transition_components(out_only);
    CHECK(std::fabs(o.d2h_ms - 2.0) < 1e-9 && std::fabs(o.total_ms - 2.0) < 1e-9);
    TransitionBytes both = out_only;
    both.h2d_pageable_bytes = 30ull * 1000000ull;  // 1.5 ms alone; the CPU bounces 70 MB at 20 MB/ms = 3.5 ms
    const TransitionTiming b = pg.price_transition_components(both);
    CHECK(std::fabs(b.decode_copy_back_ms - 1.5) < 1e-9 && std::fabs(b.d2h_ms - 2.0) < 1e-9);
    CHECK(std::fabs(b.total_ms - 3.5) < 1e-9);
    // A pinned D2H beside a pageable H2D still runs full duplex: max(1.5, 1.0) and the bounce (1.5) alone.
    TransitionBytes mixed{};
    mixed.h2d_pageable_bytes = 30ull * 1000000ull;
    mixed.d2h_bytes = 40ull * 1000000ull;
    CHECK(std::fabs(pg.price_transition_ms(mixed) - 1.5) < 1e-9);

    // 1c. The stage ring's pinned allocation: free while unmeasured, then bytes / host_pin_alloc_bytes_per_ms.
    TransitionBytes ring = both;
    ring.stage_ring_alloc_bytes = 10ull * 1000000ull;
    CHECK(std::fabs(pg.price_transition_ms(ring) - 3.5) < 1e-9);
    pg.host_pin_alloc_bytes_per_ms = 2.0e6;  // ~2 GB/s, the order of a WDDM cudaHostAlloc of a large block
    const TransitionTiming r = pg.price_transition_components(ring);
    CHECK(std::fabs(r.stage_ring_alloc_ms - 5.0) < 1e-9 && std::fabs(r.total_ms - 8.5) < 1e-9);
  }

  // 2. Huber-bounded ingest: resists a single 10x OS stall outlier while tracking real steady shifts.
  const double h2d_before = sp.pcie_h2d_bytes_per_ms;
  ExecutionMetrics spike{};
  spike.h2d_bytes = 100ull << 20;
  spike.h2d_ms = 20.0;  // ~5.24 MB/ms = 10x drop outlier!
  CHECK(sp.ingest(spike));
  // With kHuberDelta = 0.65 and alpha = 0.20, max single-sample log shift = 0.13 -> ratio >= exp(-0.13) = 0.878!
  CHECK(sp.pcie_h2d_bytes_per_ms > h2d_before * 0.85);
  CHECK(sp.pcie_h2d_bytes_per_ms < h2d_before);
}

void test_uniform_expert_prefixes() {
  auto layer = [](std::vector<double> gain) {
    KnapsackGroup g;
    g.is_moe = true;
    g.object_ids = {0, 1, 2};
    g.object_bytes = {512, 512, 512};
    g.full_gain_curve = gain;
    for (int m = 0; m <= 3; ++m) g.choices.push_back({m, uint64_t(m) * 512, gain[size_t(m)]});
    return g;
  };
  std::vector<KnapsackGroup> groups{layer({0, 6, 10, 11}), layer({0, 5, 9, 12})};
  // Keep the coarse choices unchanged and omit the optional polish curve to force the general recurrence.
  auto reference = groups;
  for (auto& g : reference) g.full_gain_curve.clear();
  for (uint64_t bytes = 1; bytes <= 4096; bytes += 1) {
    const auto a = solve_steady_knapsack_dp(groups, bytes);
    const auto b = solve_steady_knapsack_dp(reference, bytes);
    CHECK(a.chosen_prefix == b.chosen_prefix && a.dp_curve_ms == b.dp_curve_ms);
    CHECK(a.total_gain_ms == b.dp_curve_ms.back());
    CHECK(a.shadow_price_ms_per_byte(512) == b.shadow_price_ms_per_byte(512));
  }
  const auto tie = solve_steady_knapsack_dp(groups, 1536);
  CHECK(tie.chosen_prefix[0] == 2 && tie.chosen_prefix[1] == 1);
}

void test_p3_dp_knapsack_gather_cliff_polarization_and_shadow_price() {
  // 1. Non-convex Gather cliff polarization:
  //    2 identical MoE layers (16 experts x 16 MiB = 256 MiB each, uniform routing) under 256 MiB budget.
  //    With Gather fixed overhead (0.25 ms) beating slow mapped read (18 GB/s) when cold experts are present,
  //    splitting 8+8 pays the Gather cliff on BOTH layers, whereas polarizing 16+0 eliminates one cliff completely!
  HardwareSpeeds sp{};
  sp.pcie_h2d_bytes_per_ms = 54.0e6;
  sp.host_read_bytes_per_ms = 18.0e6;
  sp.gpu_hbm_bytes_per_ms = 750.0e6;
  sp.gpu_compute_flops_per_ms = 120.0e9;
  sp.gather_overhead_ms = 0.250;
  sp.gather_save_per_cold_ms = 0.040;
  sp.cpu_cold_bit_exact_with_gpu = false;

  auto make_layer = [](int phys, int base_id) {
    MoeLayerCurveInput lc;
    lc.physical_layer = phys;
    lc.visits = 1;
    lc.top_k = 4;
    lc.hidden = 2048;
    lc.flops_per_route = 6.0 * 2048.0 * 768.0;
    for (int e = 0; e < 16; ++e) {
      lc.object_ids.push_back(base_id + e);
      lc.object_bytes.push_back(16ull << 20);
      lc.object_prob.push_back(1.0 / 16.0);
      lc.object_expert_count.push_back(1);
    }
    return lc;
  };
  const MoeLayerCurveInput l0 = make_layer(0, 0);
  const MoeLayerCurveInput l1 = make_layer(1, 16);
  const std::vector<double> f0 = compute_moe_expected_latency_curve(l0, /*decode_rows=*/4, sp);
  // Verify non-convex cliff: 16+0 total latency < 8+8 total latency!
  CHECK(f0[16] + f0[0] < f0[8] + f0[8]);

  std::vector<KnapsackGroup> groups;
  groups.push_back(build_moe_knapsack_group(l0, /*decode_rows=*/4, sp));
  groups.push_back(build_moe_knapsack_group(l1, /*decode_rows=*/4, sp));

  const SteadyKnapsackResult tight = solve_steady_knapsack_dp(groups, 256ull << 20);
  CHECK(tight.ok);
  CHECK(tight.chosen_prefix.size() == 2);
  // DP must polarize to (16, 0) or (0, 16) instead of naive linear greedy (8, 8)!
  CHECK((tight.chosen_prefix[0] == 16 && tight.chosen_prefix[1] == 0) ||
        (tight.chosen_prefix[0] == 0 && tight.chosen_prefix[1] == 16));
  // Tight VRAM has strictly positive dual shadow price lambda(V) > 0.
  CHECK(tight.shadow_price_ms_per_byte(64ull << 20) > 0.0);

  // Abundant VRAM (1024 MiB > 512 MiB total): both layers 100% resident and marginal shadow price == 0!
  const SteadyKnapsackResult ample = solve_steady_knapsack_dp(groups, 1024ull << 20);
  CHECK(ample.ok);
  CHECK(ample.chosen_prefix[0] == 16 && ample.chosen_prefix[1] == 16);
  CHECK(ample.shadow_price_ms_per_byte(64ull << 20) == 0.0);
}

void test_p3_drafter_weights_dynamic_2d_offload() {
  auto build_drafter_manifest = [](const ManifestRequest& mr) {
    ResourceManifest m;
    auto add_obj = [&](const char* name, ObjectKind k, ObjectOwner o, uint64_t bytes, uint32_t ef = 0, uint32_t ec = 0) {
      ResourceObject obj;
      obj.id = int(m.objects.size());
      obj.name = name;
      obj.kind = k;
      obj.owner = o;
      obj.part = int(ef);
      obj.bytes = bytes;
      obj.expert_first = ef;
      obj.expert_count = ec;
      obj.key = interfaces::default_object_key(k, o, int(ef));
      m.objects.push_back(obj);
      return obj.id;
    };
    const int dense0 = add_obj("L0 dense", ObjectKind::dense_weights, {OwnerKind::layer, 0}, 128ull << 20);
    const int drafter = add_obj("drafter", ObjectKind::drafter_weights, {OwnerKind::model, 0}, 256ull << 20);
    std::vector<int> exps;
    for (int e = 0; e < 8; ++e) {
      exps.push_back(add_obj("L0 exp", ObjectKind::expert_group, {OwnerKind::layer, 0}, 32ull << 20, uint32_t(e), 1));
    }
    // Looped layer 0 visited twice -> dense0 has 2x value/byte vs drafter's 1x!
    for (int v = 0; v < 2; ++v) {
      ResourceStep st;
      st.kind = StepKind::layer;
      st.visit = v;
      st.physical_layer = 0;
      st.rows = std::max(mr.rows, 1);
      st.uses.push_back({dense0, 0, 128ull << 20, Access::read, 0, 128ull << 20, 0, 0});
      for (int eid : exps) {
        st.uses.push_back({eid, 0, 32ull << 20, Access::read, 0, 4ull << 20, 0, 0});
      }
      m.steps.push_back(std::move(st));
    }
    ResourceStep sd;
    sd.kind = StepKind::drafter_round;
    sd.rows = std::max(mr.rows, 1);
    sd.uses.push_back({drafter, 0, 256ull << 20, Access::read, 0, 256ull << 20, 0, 0});
    m.steps.push_back(std::move(sd));
    return m;
  };

  HardwareSpeeds sp = make_test_speeds();
  UnifiedPlanner planner;

  // 1. Comfortable decode VRAM (500 MiB): DP promotes looped dense (128 MiB) + drafter (256 MiB) + experts!
  PlanRequest req_fit;
  req_fit.speeds = &sp;
  req_fit.build_manifest = build_drafter_manifest;
  req_fit.work.rows = 4;
  req_fit.work.pos_begin = 512;
  req_fit.work.max_ctx = 4096;
  req_fit.work.is_decode_round = true;
  req_fit.work.speculation = true;
  req_fit.state.budgets = {500ull << 20, 4096ull << 20, 8192ull << 20};
  req_fit.state.decode_budgets = req_fit.state.budgets;
  const UnifiedPlan p_fit = planner.solve_decode_layout(req_fit, 512);
  CHECK(p_fit.ok);
  CHECK(p_fit.walk_plan.keep[0] == Keep::resident);  // dense0 resident
  CHECK(p_fit.walk_plan.keep[1] == Keep::resident);  // drafter_weights promoted by DP!

  // 2. Ultra-tight VRAM (200 MiB < 128 + 256): old hardcoded drafter_weights->resident failed or starved dense;
  //    dynamic DP keeps higher-density looped dense0 resident and demotes drafter_weights to Keep::host_read!
  PlanRequest req_tight = req_fit;
  req_tight.state.budgets = {200ull << 20, 4096ull << 20, 8192ull << 20};
  req_tight.state.decode_budgets = req_tight.state.budgets;
  const UnifiedPlan p_tight = planner.solve_decode_layout(req_tight, 512);
  CHECK(p_tight.ok);
  CHECK(p_tight.walk_plan.keep[0] == Keep::resident);   // dense0 (2x visits) kept resident
  CHECK(p_tight.walk_plan.keep[1] == Keep::host_read);  // drafter_weights dynamically demoted to host_read!
}

void test_p4c_active_decode_heat_and_ski_rental() {
  // 1. Three-timescale ExpertHeatTable: active_decode adapts mid-reply without double-counting at finish_up().
  ExpertHeatTable heat;
  std::vector<double> prior(16, 1.0);
  for (int e = 0; e < 8; ++e) prior[size_t(e)] = 8.0;  // prior favors experts 0..7
  heat.set_layer_prior(0, prior);
  std::vector<uint64_t> prompt_counts(16, 1);
  for (int e = 0; e < 8; ++e) prompt_counts[size_t(e)] = 100;
  (void)heat.observe_prompt(0, prompt_counts);
  const double p_e12_before = heat.expert_share(0, 12, 16);
  CHECK(p_e12_before < 0.03);

  // Mid-decode shifts sharply to experts 8..15 (e.g. English prompt -> structured JSON/code output).
  std::vector<uint64_t> active_delta(16, 0);
  for (int e = 8; e < 16; ++e) active_delta[size_t(e)] = 200;  // 1600 route visits
  const uint64_t ver_before = heat.version();
  CHECK(heat.observe_active_decode(0, active_delta));
  CHECK(heat.version() > ver_before);
  CHECK(heat.has_active_decode(0));
  CHECK(heat.layer_stats(0).decode_hits == 0);  // cross-request EMA untouched mid-reply!
  const double p_e12_active = heat.expert_share(0, 12, 16);
  CHECK(p_e12_active > 0.08);

  // clear_active_decode() reverts cleanly without losing prompt/prior.
  ExpertHeatTable copy_abort = heat;
  copy_abort.clear_active_decode();
  CHECK(!copy_abort.has_active_decode(0));
  CHECK(copy_abort.expert_share(0, 12, 16) < 0.03);

  // observe_decode() folds active_decode_counts + tail once (zero double-counting!) and clears active state.
  std::vector<uint64_t> tail_delta(16, 0);
  for (int e = 8; e < 16; ++e) tail_delta[size_t(e)] = 50;  // 400 tail visits -> 2000 total
  (void)heat.observe_decode(0, tail_delta);
  CHECK(!heat.has_active_decode(0));
  CHECK(heat.layer_stats(0).decode_hits == 2000);  // exact 1600 + 400!

  // 2. Competitive 2-Ski-Rental evaluator + zero decode_layout_cache_ pollution on read-only preview solves.
  auto build_moe = [](const ManifestRequest& mr) {
    ResourceManifest m;
    auto add_obj = [&](const char* name, ObjectKind k, ObjectOwner o, uint64_t bytes, uint32_t ef = 0, uint32_t ec = 0) {
      ResourceObject obj;
      obj.id = int(m.objects.size());
      obj.name = name;
      obj.kind = k;
      obj.owner = o;
      obj.part = int(ef);
      obj.bytes = bytes;
      obj.expert_first = ef;
      obj.expert_count = ec;
      obj.key = interfaces::default_object_key(k, o, int(ef));
      m.objects.push_back(obj);
      return obj.id;
    };
    std::vector<int> exps;
    for (int e = 0; e < 16; ++e) {
      exps.push_back(add_obj("L0 exp", ObjectKind::expert_group, {OwnerKind::layer, 0}, 8ull << 20, uint32_t(e), 1));
    }
    for (int v = 0; v < 2; ++v) {
      ResourceStep st;
      st.kind = StepKind::layer;
      st.visit = v;
      st.physical_layer = 0;
      st.rows = std::max(mr.rows, 1);
      for (int eid : exps) st.uses.push_back({eid, 0, 8ull << 20, Access::read, 0, 2ull << 20, 0, 0});
      m.steps.push_back(std::move(st));
    }
    return m;
  };

  HardwareSpeeds sp = make_test_speeds();
  sp.host_read_bytes_per_ms = 30.0e6;  // 30 GB/s PCIe host read
  sp.gpu_hbm_bytes_per_ms = 800.0e6;   // 800 GB/s HBM
  UnifiedPlanner planner;

  // Initial decode layout under prompt heat (experts 0..7 resident).
  ExpertHeatTable heat_prompt;
  heat_prompt.set_layer_prior(0, prior);
  PlanRequest req_cur;
  req_cur.speeds = &sp;
  req_cur.expert_heat = &heat_prompt;
  req_cur.build_manifest = build_moe;
  req_cur.work.rows = 1;
  req_cur.work.round_width = 3;  // 4-row speculative round
  req_cur.work.pos_begin = 256;
  req_cur.work.max_ctx = 4096;
  req_cur.work.is_decode_round = true;
  req_cur.state.budgets = {64ull << 20, 1024ull << 20, 4096ull << 20};  // fits exact 8 of 16 experts (64 MiB)
  req_cur.state.decode_budgets = req_cur.state.budgets;
  const UnifiedPlan cur_plan = planner.solve_decode_layout(req_cur, 256, /*use_cache=*/true);
  CHECK(cur_plan.ok);
  const uint64_t misses_before = planner.decode_layout_cache_misses();

  // Preview heat shifts strongly to experts 8..15; read-only solve (use_cache=false) must NOT pollute decode_layout_cache_!
  ExpertHeatTable preview = heat_prompt;
  CHECK(preview.observe_active_decode(0, active_delta));
  PlanRequest req_prev = req_cur;
  req_prev.expert_heat = &preview;
  const UnifiedPlan cand_plan = planner.solve_decode_layout(req_prev, 256, /*use_cache=*/false);
  CHECK(cand_plan.ok);
  CHECK(planner.decode_layout_cache_misses() == misses_before);  // zero cache mutation!

  CHECK(cand_plan.manifest != nullptr && cand_plan.shape.rows == 4);
  const flyx::plan::KeySet no_pg;

  // A second interval independently confirms the new hot set. The first is never billed as rent.
  const DecodeRoutes prefix{{{0, active_delta}}, 80, 3, 17};
  DecodeRoutes now = prefix;
  now.rounds += 100;
  for (size_t e = 8; e < 16; ++e) now.hits[0][e] += 70;
  const auto held_out = now.since(prefix);
  CHECK(held_out.size() == 1 && held_out.at(0)[8] == 70 && held_out.at(0)[0] == 0);
  CHECK(now.since({}).empty() && now.since(now).empty());
  auto invalid = now;
  ++invalid.layout_epoch;
  CHECK(invalid.since(prefix).empty());
  invalid = now;
  ++invalid.generation_epoch;
  CHECK(invalid.since(prefix).empty());
  invalid = now;
  invalid.hits[0][8] = 0;
  CHECK(invalid.since(prefix).empty());
  invalid.hits[0].pop_back();
  CHECK(invalid.since(prefix).empty());
  invalid.hits.clear();
  CHECK(invalid.since(prefix).empty());

  // Too early (elapsed=1 round): Ski-Rental declines until rent paid >= swap_cost_ms.
  const RebalanceEval ev_early = evaluate_mid_decode_rebalance(
      cur_plan.layers, cand_plan, held_out, sp, no_pg, 256, nullptr, /*elapsed=*/1.0, /*rem=*/200.0);
  CHECK(ev_early.added_experts == 8 && ev_early.evicted_experts == 8);
  CHECK(ev_early.new_hit_rate > ev_early.cur_hit_rate + 0.30);
  CHECK(ev_early.saving_per_round_ms > 0.5);
  CHECK(!ev_early.worth_swapping);

  // Near max_tokens (rem=2 rounds): Ski-Rental declines (cannot amortize 1.5x swap cost).
  const RebalanceEval ev_late = evaluate_mid_decode_rebalance(
      cur_plan.layers, cand_plan, held_out, sp, no_pg, 256, nullptr, /*elapsed=*/200.0, /*rem=*/2.0);
  CHECK(!ev_late.worth_swapping);

  // Rent paid + plenty of remaining rounds: Ski-Rental approves!
  const RebalanceEval ev_go = evaluate_mid_decode_rebalance(
      cur_plan.layers, cand_plan, held_out, sp, no_pg, 256, nullptr, /*elapsed=*/100.0, /*rem=*/200.0);
  CHECK(ev_go.worth_swapping);
  // Each bar from both sides, everything else in the move's favour.  Seven experts brought in, one short of the least.
  {
    UnifiedPlan seven = cand_plan;
    for (auto& l : seven.layers) l.resident_expert_ids.pop_back();
    const RebalanceEval few = evaluate_mid_decode_rebalance(cur_plan.layers, seven, held_out, sp, no_pg, 256, nullptr,
                                                            /*elapsed=*/1e6, /*rem=*/1e6);
    CHECK(few.added_experts == 7 && few.saving_per_round_ms > 0.5 && !few.worth_swapping);
  }
  // A saving of 0.045 ms a round, on a link and a GPU so much faster, and one of 0.055.
  for (const double saving : {0.045, 0.055}) {
    HardwareSpeeds fast = sp;
    fast.host_read_bytes_per_ms *= ev_go.saving_per_round_ms / saving;
    fast.gpu_hbm_bytes_per_ms *= ev_go.saving_per_round_ms / saving;
    const RebalanceEval ev = evaluate_mid_decode_rebalance(cur_plan.layers, cand_plan, held_out, fast, no_pg, 256,
                                                           nullptr, /*elapsed=*/1e9, /*rem=*/0.0);
    CHECK(std::abs(ev.saving_per_round_ms - saving) < 1e-6 && ev.worth_swapping == (saving > 0.05));
  }
  // Rounds left that save 1.4 times what the move costs, and 1.6.
  for (const double times : {1.4, 1.6}) {
    const RebalanceEval ev =
        evaluate_mid_decode_rebalance(cur_plan.layers, cand_plan, held_out, sp, no_pg, 256, nullptr, /*elapsed=*/1e6,
                                      times * ev_go.swap_cost_ms / ev_go.saving_per_round_ms);
    CHECK(ev.swap_cost_ms == ev_go.swap_cost_ms && ev.worth_swapping == (times > 1.5));
  }
  // Its only layer has a live expert cache: nothing to move.  Another layer's does not change the price.
  const RebalanceEval ev_cached = evaluate_mid_decode_rebalance(
      cur_plan.layers, cand_plan, held_out, sp, no_pg, 256, nullptr, 100.0, 200.0, 0.0, 0.0, /*cache_layers=*/{0});
  CHECK(ev_cached.added_experts == 0 && !ev_cached.worth_swapping);
  const RebalanceEval ev_other = evaluate_mid_decode_rebalance(
      cur_plan.layers, cand_plan, held_out, sp, no_pg, 256, nullptr, 100.0, 200.0, 0.0, 0.0, /*cache_layers=*/{1});
  CHECK(ev_other.worth_swapping && ev_other.saving_per_round_ms == ev_go.saving_per_round_ms);

  // The engine supplies budgets only. A preview must read resident experts from the allocator,
  // even immediately after a launch that needed only its identity.
  auto model = make_synthetic_model();
  PlanAllocator allocator;
  MockBackendState backend{};
  flyx_backend_api api = flyx::test::make_mock_resource_api(mock_enter_prefill, mock_enter_decode);
  PublishOverhead request_overhead;
  PromptTouchTable touch;
  LoopContext ctx;
  ctx.model = &model;
  ctx.allocator = &allocator;
  ctx.planner = &planner;
  ctx.api = &api;
  ctx.bmodel = reinterpret_cast<flyx_bmodel*>(&backend);
  ctx.speeds = &sp;
  ctx.expert_heat = &heat_prompt;
  ctx.publish_overhead = &request_overhead;
  ctx.prompt_touch = &touch;
  int builds = 0;
  ctx.build_manifest = [&](const ManifestRequest& mr) {
    ++builds;
    return build_moe(mr);
  };
  ctx.snapshot_state = [&](const WorkBatch&) { return req_cur.state; };
  UnifiedExecutionLoop loop;
  loop.bind(ctx, {});
  const auto home = loop.prepare_step(req_cur.work);
  CHECK(home.ok);
  CHECK(loop.prepare_decode_launch(req_cur.work).already_active);
  const auto quote_move = [&](const DecodeRoutes& before, const DecodeRoutes& after) {
    return planner.quote_mid_decode_rebalance(before, after, 200.0, loop.heat_check_source(req_cur.work));
  };
  builds = 0;
  CHECK(!quote_move({}, prefix).worth_swapping);
  CHECK(builds == 0);
  const auto swap = quote_move(prefix, now);
  CHECK(builds == 1);  // A single candidate solve, no second manifest for pricing.
  CHECK(swap.saving_per_round_ms == ev_go.saving_per_round_ms);
  CHECK(std::abs(swap.swap_cost_ms - ev_go.swap_cost_ms - home.plan_ms) < 1e-9);
  CHECK(swap.added_experts == 8 && swap.evicted_experts == 8);
  CHECK(swap.worth_swapping);

  // Short intervals can pay for a persistent change together. Quotes do not consume the sample.
  auto first = now;
  first.rounds = prefix.rounds + 1;
  const auto one = quote_move(prefix, first);
  CHECK(!one.worth_swapping && one.validated_ms == one.saving_per_round_ms);
  CHECK(quote_move(prefix, first).validated_ms == one.validated_ms);
  first.validated_ms = swap.swap_cost_ms - one.saving_per_round_ms / 2;
  auto next = first;
  ++next.rounds;
  for (size_t e = 8; e < 16; ++e) next.hits[0][e] += 70;
  const auto kept = quote_move(first, next);
  CHECK(kept.worth_swapping && kept.validated_ms == first.validated_ms + kept.saving_per_round_ms);
  first.validated_ms = 0;
  CHECK(!quote_move(first, next).worth_swapping);
  first.validated_ms = one.validated_ms;
  ++next.layout_epoch;
  CHECK(quote_move(first, next).validated_ms == 0.0);
  next = first;
  next.rounds += 100;
  for (size_t e = 0; e < 8; ++e) next.hits[0][e] += 70;
  CHECK(quote_move(first, next).validated_ms == 0.0);

  // Identical ranking, but the burst ended before it could repay the move.
  auto check = [&](const RouterHits& tail) {
    auto sample = now;
    sample.hits = tail;
    for (auto& [layer, counts] : sample.hits)
      for (size_t i = 0; i < counts.size(); ++i) counts[i] += prefix.hits.at(layer)[i];
    return quote_move(prefix, sample);
  };
  const auto reversed = check({{0, prompt_counts}});
  CHECK(!reversed.worth_swapping && reversed.saving_per_round_ms < 0.0);
  CHECK(reversed.cur_hit_rate > reversed.new_hit_rate && reversed.added_bytes == swap.added_bytes);
  CHECK(!check({}).worth_swapping);
  CHECK(!check({{0, {1}}}).worth_swapping);
  CHECK(!check({{0, std::vector<uint64_t>(16)}}).worth_swapping);
  CHECK(!check({{0, std::vector<uint64_t>(16, 100)}}).worth_swapping);
  CHECK(planner.decode_layout_cache_misses() == misses_before);
  CHECK(!heat_prompt.has_active_decode(0));

  // Price the next move from its bytes plus only the unmodeled portion of past publishes.
  auto quote = [&] { return quote_move(prefix, now); };
  PreparedStep sample;
  const double expensive = swap.saving_per_round_ms * 100.0;
  sample.plan_ms = expensive / 4;
  sample.allocate_ms = swap.transfer_ms + expensive - sample.plan_ms;
  loop.observe_rebalance(swap.transfer_ms, sample);  // failed publish
  sample.ok = true;
  sample.allocated.already_active = true;
  loop.observe_rebalance(swap.transfer_ms, sample);
  CHECK(quote().swap_cost_ms == swap.swap_cost_ms);
  sample.allocated.already_active = false;
  loop.observe_rebalance(swap.transfer_ms, sample);
  const auto measured = quote();
  CHECK(std::abs(measured.swap_cost_ms - ev_go.swap_cost_ms - expensive) < 1e-9 && !measured.worth_swapping);
  sample.plan_ms = sample.allocate_ms = 2.0;
  loop.observe_rebalance(4.0, sample);
  CHECK(std::abs(quote().swap_cost_ms - ev_go.swap_cost_ms - expensive / 2) < 1e-9);
  CHECK(backend.set_plan_calls == 1);

  // The overhead is the context's (the engine's), and outlives a request: the next request's loop, bound anew, prices
  // its first swap on what the swaps before it measured, until the engine clears its runtime.
  PublishOverhead engine_overhead;
  ctx.publish_overhead = &engine_overhead;
  loop.bind(ctx, {});
  CHECK(quote().swap_cost_ms == ev_go.swap_cost_ms);
  sample.plan_ms = expensive / 4;
  sample.allocate_ms = swap.transfer_ms + expensive - sample.plan_ms;
  loop.observe_rebalance(swap.transfer_ms, sample);
  CHECK(engine_overhead.observed_swaps == 1);
  UnifiedExecutionLoop next_request;
  next_request.bind(ctx, {});
  const auto next_quote =
      planner.quote_mid_decode_rebalance(prefix, now, 200.0, next_request.heat_check_source(req_cur.work));
  CHECK(std::abs(next_quote.swap_cost_ms - ev_go.swap_cost_ms - expensive) < 1e-9 && !next_quote.worth_swapping);
  loop.bind(ctx, {});
  CHECK(std::abs(quote().swap_cost_ms - ev_go.swap_cost_ms - expensive) < 1e-9);
  engine_overhead = {};
  CHECK(quote().swap_cost_ms == ev_go.swap_cost_ms);
}

// Seeded multinomial counts: n draws from p by inverse CDF on mt19937_64's fully specified stream (no
// implementation-defined std:: distribution), so every standard library draws the same counts.
std::vector<uint64_t> heat_multinomial(const std::vector<double>& p, int n, uint64_t seed) {
  std::vector<double> cdf(p.size());
  double acc = 0.0;
  for (size_t i = 0; i < p.size(); ++i) cdf[i] = (acc += p[i]);
  std::mt19937_64 rng(seed);
  std::vector<uint64_t> counts(p.size(), 0);
  for (int k = 0; k < n; ++k) {
    const double u = double(rng() >> 11) * (1.0 / 9007199254740992.0) * acc;
    const size_t i = size_t(std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
    ++counts[std::min(i, p.size() - 1)];
  }
  return counts;
}

std::vector<double> heat_shares(const ExpertHeatTable& heat, int layer, int n) {
  std::vector<double> v(static_cast<size_t>(n));
  for (int e = 0; e < n; ++e) v[size_t(e)] = heat.expert_share(layer, e, n);
  return v;
}

// Routing mass p_true puts on the k experts `share` ranks highest (a decode layout holding k experts).
double heat_hit_rate(const std::vector<double>& share, const std::vector<double>& p_true, int k) {
  std::vector<int> idx(share.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = int(i);
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return share[size_t(a)] > share[size_t(b)]; });
  double hit = 0.0;
  for (int j = 0; j < k; ++j) hit += p_true[size_t(idx[size_t(j)])];
  return hit;
}

// 256 experts routed ~1/rank, ranks scattered over expert ids by a seeded Fisher-Yates (a skewed MoE layer).
std::vector<double> heat_zipf_profile(int n) {
  std::vector<double> p(static_cast<size_t>(n));
  double sum = 0.0;
  for (int r = 0; r < n; ++r) sum += (p[size_t(r)] = 1.0 / double(r + 1));
  for (double& x : p) x /= sum;
  std::mt19937_64 rng(7);
  for (int i = n - 1; i > 0; --i) std::swap(p[size_t(i)], p[size_t(rng() % uint64_t(i + 1))]);
  return p;
}

void test_expert_heat_empirical_prior_and_james_stein() {
  // a) A measured decode profile (set_layer_prior(..., /*empirical_decode=*/true), Engine's expert_prior_scores) is
  //    not overwritten by a long prompt's prefill routing before a finished reply fits prompt_mix: 32K tokens at top-8
  //    routed only to experts the profile holds cold move at most 5% of the layer's mass, where a declared prior
  //    (default false) still moves ~30%.  A finished reply that follows the prompt then lifts prompt_mix by MLE.
  {
    constexpr int kE = 64;
    std::vector<double> profile(kE, 1.0);
    for (int e = 32; e < kE; ++e) profile[size_t(e)] = 1e-4;
    std::vector<uint64_t> prompt(kE, 0);
    for (int e = 32; e < kE; ++e) prompt[size_t(e)] = 32768ull * 8 / 32;
    auto cold_mass = [&](const ExpertHeatTable& h) {
      double m = 0.0;
      for (int e = 32; e < kE; ++e) m += h.expert_share(0, e, kE);
      return m;
    };
    ExpertHeatTable empirical;
    empirical.set_layer_prior(0, profile, /*empirical_decode=*/true);
    CHECK(empirical.layer_stats(0).empirical_prior);
    const uint64_t v_seed = empirical.version();
    empirical.set_layer_prior(0, profile, /*empirical_decode=*/true);  // republished on the same load: no change
    CHECK(empirical.version() == v_seed);
    CHECK(empirical.layer_stats(0).empirical_prior);
    ExpertHeatTable declared;
    declared.set_layer_prior(0, profile);
    CHECK(!declared.layer_stats(0).empirical_prior);

    const double before = cold_mass(empirical);
    CHECK(before < 1e-3);
    (void)empirical.observe_prompt(0, prompt);
    (void)declared.observe_prompt(0, prompt);
    const double moved_empirical = cold_mass(empirical) - before;
    const double moved_declared = cold_mass(declared) - before;
    CHECK(moved_empirical > 0.03 && moved_empirical <= 0.05);
    CHECK(moved_declared > 0.25 && moved_declared <= 0.30);

    // The reply follows the prompt: prompt_mix is fitted from it, and the prompt then leads the layer.
    std::vector<uint64_t> reply(kE, 0);
    for (int e = 32; e < kE; ++e) reply[size_t(e)] = 32;
    (void)empirical.observe_decode(0, reply);
    CHECK(empirical.layer_stats(0).prompt_mix > 0.50);
    CHECK(cold_mass(empirical) > 0.50);

    // A model-tree seed replacing the prior makes it a declared one again.
    ModuleNode root;
    root.kind = ModuleKind::model;
    for (int e = 0; e < kE; ++e) {
      ModuleNode en;
      en.kind = ModuleKind::expert;
      en.physical_layer = 0;
      en.expert_index = e;
      WeightBlock wb;
      wb.kind = ObjectKind::expert_group;
      wb.n_experts = kE;
      wb.prior_heat = double(e + 1);
      en.weights.push_back(wb);
      root.children.push_back(std::move(en));
    }
    ExpertHeatTable reseeded;
    reseeded.set_layer_prior(0, profile, /*empirical_decode=*/true);
    reseeded.seed_from_model_tree(root);
    CHECK(!reseeded.layer_stats(0).empirical_prior);
  }

  constexpr int kE = 256;
  constexpr int kRoutes = 768;   // ~96 tokens at top-8
  constexpr int kResident = 128;
  const std::vector<double> profile = heat_zipf_profile(kE);
  ExpertHeatTable base;
  base.set_layer_prior(0, profile);
  const std::vector<double> p0 = heat_shares(base, 0, kE);
  const double hit_planned = heat_hit_rate(p0, p0, kResident);

  // b) Stationary null: the reply routes exactly as the blend predicts.  Its counts differ from p0 by sampling noise
  //    only, so the James-Stein weight stays near zero and the blend barely moves; the fixed N / (N + 512) weight this
  //    replaced (0.60 here) chased that noise and lost hit rate out of sample.
  {
    constexpr int kTrials = 16;
    double sum_w = 0.0, sum_l1 = 0.0, max_l1 = 0.0, sum_hit = 0.0, sum_hit_fixed = 0.0;
    for (int t = 0; t < kTrials; ++t) {
      const std::vector<uint64_t> counts = heat_multinomial(p0, kRoutes, 1000 + uint64_t(t));
      ExpertHeatTable heat = base;
      (void)heat.observe_active_decode(0, counts);
      const std::vector<double> after = heat_shares(heat, 0, kE);
      double l1 = 0.0;
      for (int e = 0; e < kE; ++e) l1 += std::fabs(after[size_t(e)] - p0[size_t(e)]);
      const double w = heat.layer_stats(0).active_decode_weight;
      CHECK(w == ExpertHeatTable::active_decode_weight(counts, p0));
      sum_w += w;
      sum_l1 += l1;
      max_l1 = std::max(max_l1, l1);
      sum_hit += heat_hit_rate(after, p0, kResident) - hit_planned;
      const double w_fixed = double(kRoutes) / double(kRoutes + 512);
      std::vector<double> fixed_blend(static_cast<size_t>(kE));
      for (int e = 0; e < kE; ++e)
        fixed_blend[size_t(e)] = w_fixed * double(counts[size_t(e)]) / kRoutes + (1.0 - w_fixed) * p0[size_t(e)];
      sum_hit_fixed += heat_hit_rate(fixed_blend, p0, kResident) - hit_planned;
    }
    CHECK(sum_w / kTrials < 0.06);
    CHECK(sum_l1 / kTrials < 0.02);
    CHECK(max_l1 < 0.08);
    CHECK(sum_hit / kTrials > -0.002);
    CHECK(sum_hit_fixed / kTrials < -0.01);  // the noise the fixed weight followed cost over 1% hit rate
  }

  // c) A real regime shift: the 40 experts just outside the planned resident set route 5x as often.  The shift is far
  //    above the sampling noise, so the weight is large, version() moves, and the blend's top 128 catch the new set.
  {
    std::vector<int> rank(kE);
    for (int e = 0; e < kE; ++e) rank[size_t(e)] = e;
    std::stable_sort(rank.begin(), rank.end(), [&](int a, int b) { return p0[size_t(a)] > p0[size_t(b)]; });
    std::vector<double> p_true = p0;
    for (int j = kResident; j < kResident + 40; ++j) p_true[size_t(rank[size_t(j)])] *= 5.0;
    double norm = 0.0;
    for (double x : p_true) norm += x;
    for (double& x : p_true) x /= norm;
    const double hit_stale = heat_hit_rate(p0, p_true, kResident);
    const double hit_best = heat_hit_rate(p_true, p_true, kResident);
    CHECK(hit_best > hit_stale + 0.10);
    constexpr int kTrials = 8;
    double min_w = 1.0, sum_gain = 0.0;
    for (int t = 0; t < kTrials; ++t) {
      const std::vector<uint64_t> counts = heat_multinomial(p_true, kRoutes, 2000 + uint64_t(t));
      ExpertHeatTable heat = base;
      const uint64_t v0 = heat.version();
      CHECK(heat.observe_active_decode(0, counts));
      CHECK(heat.version() > v0);
      min_w = std::min(min_w, heat.layer_stats(0).active_decode_weight);
      sum_gain += heat_hit_rate(heat_shares(heat, 0, kE), p_true, kResident) - hit_stale;
    }
    CHECK(min_w > 0.40);
    CHECK(sum_gain / kTrials > 0.6 * (hit_best - hit_stale));
  }

  // Small samples: one token's routes (8) never move the blend, and the weight never exceeds N / (N + 64).
  {
    std::vector<uint64_t> one_token(kE, 0);
    for (int j = 0; j < 8; ++j) one_token[size_t(j * 31 % kE)] = 1;
    CHECK(ExpertHeatTable::active_decode_weight(one_token, p0) <= 8.0 / 72.0);
    std::vector<uint64_t> single(kE, 0);
    single[3] = 1;
    CHECK(ExpertHeatTable::active_decode_weight(single, p0) == 0.0);
  }

  // d) An empirical decode prior applies a stronger shrinkage pseudocount (4096) to in-flight decode counts so an
  //    opening phase (~460 tokens = 3680 routes) cannot immediately overwrite 90% of a measured multi-million-route
  //    profile, while a sustained shift (32K routes) still adapts.
  {
    std::vector<int> rank(kE);
    for (int e = 0; e < kE; ++e) rank[size_t(e)] = e;
    std::stable_sort(rank.begin(), rank.end(), [&](int a, int b) { return p0[size_t(a)] > p0[size_t(b)]; });
    std::vector<double> p_shift = p0;
    for (int j = kResident; j < kResident + 40; ++j) p_shift[size_t(rank[size_t(j)])] *= 5.0;
    double norm = 0.0;
    for (double x : p_shift) norm += x;
    for (double& x : p_shift) x /= norm;

    ExpertHeatTable emp, decl;
    emp.set_layer_prior(0, profile, /*empirical_decode=*/true);
    decl.set_layer_prior(0, profile, /*empirical_decode=*/false);
    const std::vector<uint64_t> opening = heat_multinomial(p_shift, 3680, 3001);
    (void)emp.observe_active_decode(0, opening);
    (void)decl.observe_active_decode(0, opening);
    const double w_emp = emp.layer_stats(0).active_decode_weight;
    const double w_decl = decl.layer_stats(0).active_decode_weight;
    CHECK(w_emp <= 3680.0 / (3680.0 + 4096.0) + 1e-12);
    CHECK(w_emp < w_decl - 0.25);

    const std::vector<uint64_t> sustained = heat_multinomial(p_shift, 32768, 3002);
    (void)emp.observe_active_decode(0, sustained);
    CHECK(emp.layer_stats(0).active_decode_weight > 0.75);
  }
}

constexpr uint32_t kR4WeightClasses =
    (1u << uint32_t(ObjectKind::dense_weights)) | (1u << uint32_t(ObjectKind::expert_group)) |
    (1u << uint32_t(ObjectKind::embed_weights)) | (1u << uint32_t(ObjectKind::head_weights)) |
    (1u << uint32_t(ObjectKind::drafter_weights));

bool r4_near(double a, double b) { return std::fabs(a - b) <= 1e-6 * std::max(1.0, std::fabs(b)); }

// R4: every candidate pays its move from the bound layout before candidates are compared. Experts A and B (8 MiB)
// both serve L0; A serves L2 again after L1's 5 ms; L3's 12 MiB workspace leaves room for one resident expert.
// Without move-in, keeping A saves A's second pull. With B on the device and A not, keeping A first pays A's 8 MiB
// H2D, so keeping B wins. Oracle: all four masks through walk(), price_walk_pass() and count_move_in() (never solver
// output), priced at 1 MiB/ms.
void test_r4_move_in_flips_solver_optimum() {
  constexpr uint64_t MiB = 1ull << 20;
  ResourceManifest m;
  for (int i = 0; i < 2; ++i) {
    ResourceObject o;
    o.name = i == 0 ? "A" : "B";
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, 0};
    o.part = i;
    o.bytes = 8 * MiB;
    o.expert_first = uint32_t(i);
    o.expert_count = 1;
    m.add_object(o);
  }
  auto add_step = [&](const char* name, int layer, uint64_t ws, std::vector<StepUse> uses) {
    ResourceStep s;
    s.name = name;
    s.kind = StepKind::layer;
    s.visit = int(m.steps.size());
    s.physical_layer = layer;
    s.rows = 512;
    s.uses = std::move(uses);
    s.workspace_bytes = ws;
    m.steps.push_back(std::move(s));
  };
  add_step("L0", 0, 0, {{0, 0, 8 * MiB, Access::read}, {1, 0, 8 * MiB, Access::read}});
  add_step("L1", 1, 0, {});
  add_step("L2", 0, 0, {{0, 0, 8 * MiB, Access::read}});
  add_step("L3", 2, 12 * MiB, {});

  test::OnePassPrompt base;
  base.manifest = &m;
  base.shape.rows = 512;
  base.budgets.device_bytes = 20 * MiB;
  base.budgets.pinned_bytes = 128 * MiB;
  base.budgets.ram_bytes = 256 * MiB;
  base.speeds.step_compute_ms = {1.0, 5.0, 1.0, 1.0};
  base.speeds.pcie_h2d_bytes_per_ms = double(MiB);
  base.speeds.pcie_d2h_bytes_per_ms = double(MiB);
  base.speeds.stage_bytes_per_ms = double(MiB);
  base.candidate_pull_ahead = {1};
  base.candidate_stage_ahead = {1};
  base.contract.held_granule_bytes = 2 * MiB;

  auto mask_plan = [&](int mask) {
    WalkPlan wp = floor_plan(m);
    for (int j = 0; j < 2; ++j) wp.keep[size_t(j)] = (mask & (1 << j)) != 0 ? Keep::resident : Keep::streamed;
    wp.ownership.assign(m.objects.size(), OwnershipPolicy::keep_host_for_streaming);
    wp.pull_ahead = 1;
    wp.stage_ahead = 0;
    return wp;
  };
  struct Best {
    int mask = -1;
    double ms = 0.0;
    uint64_t traffic = 0;
  };
  auto oracle = [&](const test::OnePassPrompt& in) {
    Best best;
    for (int mask = 0; mask < 4; ++mask) {
      const WalkPlan wp = mask_plan(mask);
      const WalkResult wr = walk(m, wp, pass_walk_options(in.contract));
      PassTiming t = price_walk_pass(m, wp, wr, in.speeds, nullptr);
      if (!wr.valid || !t.valid || !check_hand_plan_fit(wr, m, in.budgets, nullptr)) continue;
      uint64_t traffic = wr.h2d_total + wr.d2h_total + t.stage_bytes_total;
      if (!in.move_in_source.empty()) {
        const MoveInCost mv = count_move_in(m, wp, in.move_in_source, in.move_in_outside,
                                            in.contract.held_granule_bytes, /*packed=*/true);
        t.total_ms += price_move_in_ms(mv, in.speeds);
        traffic += mv.h2d_pinned_bytes + mv.h2d_pageable_bytes + mv.d2h_bytes;
      }
      if (best.mask < 0 || t.total_ms < best.ms - 1e-6 ||
          (std::fabs(t.total_ms - best.ms) <= 1e-6 && traffic < best.traffic)) {
        best = {mask, t.total_ms, traffic};
      }
    }
    return best;
  };
  auto solve = [&](const test::OnePassPrompt& in, ResidencySolverResult* res) {
    *res = test::solve_one_pass(in);
    if (!res->ok || res->walk_plan.keep.size() != m.objects.size()) return -1;
    return (res->walk_plan.keep[0] == Keep::resident ? 1 : 0) | (res->walk_plan.keep[1] == Keep::resident ? 2 : 0);
  };

  // Pass alone: keeping A wins (B is pulled once, A would be pulled twice).
  ResidencySolverResult pass_only;
  const Best pass_best = oracle(base);
  CHECK(pass_best.mask == 1);
  CHECK(solve(base, &pass_only) == pass_best.mask && r4_near(pass_only.timing.total_ms, pass_best.ms));
  CHECK(pass_only.timing.move_in.ms == 0.0 && pass_only.timing.move_in.entered_objects == 0);

  // B on the device (clean copy), A not: the move into A flips the optimum to B, before the comparison.
  test::OnePassPrompt b_home = base;
  b_home.move_in_source = {kMoveInNoDeviceCopy, kMoveInDeviceCopy};
  ResidencySolverResult flipped;
  const Best flip_best = oracle(b_home);
  CHECK(flip_best.mask == 2);
  CHECK(solve(b_home, &flipped) == flip_best.mask && r4_near(flipped.timing.total_ms, flip_best.ms));
  CHECK(flipped.exact);
  CHECK(flipped.timing.move_in.entered_objects == 0 && flipped.timing.move_in.left_objects == 0 &&
        flipped.timing.move_in.ms == 0.0);
  // The pass winner priced from B's layout costs its pass plus A's entry (8 ms), more than keeping B.
  {
    const WalkPlan a_wp = mask_plan(1);
    const MoveInCost a_mv = count_move_in(m, a_wp, b_home.move_in_source, {}, 2 * MiB, false);
    CHECK(a_mv.entered_objects == 1 && a_mv.left_objects == 1 && a_mv.h2d_pinned_bytes == 8 * MiB &&
          a_mv.leave_bytes == 8 * MiB && a_mv.d2h_bytes == 0 && !a_mv.estimated);
    CHECK(r4_near(price_move_in_ms(a_mv, base.speeds), 8.0));
    CHECK(pass_best.ms + 8.0 > flip_best.ms + 0.5);
  }

  // Nothing on the device (known empty): both enter alike, A wins again and carries its entry in total_ms.
  test::OnePassPrompt empty_src = base;
  empty_src.move_in_source = {kMoveInNoDeviceCopy, kMoveInNoDeviceCopy};
  ResidencySolverResult from_empty;
  CHECK(oracle(empty_src).mask == 1);
  CHECK(solve(empty_src, &from_empty) == 1);
  CHECK(from_empty.timing.move_in.entered_objects == 1 && from_empty.timing.move_in.h2d_pinned_bytes == 8 * MiB &&
        !from_empty.timing.move_in.estimated && r4_near(from_empty.timing.move_in.ms, 8.0));
  CHECK(r4_near(from_empty.timing.total_ms, pass_only.timing.total_ms + from_empty.timing.move_in.ms));

  // Unknown source: priced as absent (the same choice and ms) but flagged, never read as resident.
  test::OnePassPrompt unknown_src = empty_src;
  unknown_src.move_in_source = {kMoveInUnknown, kMoveInUnknown};
  ResidencySolverResult from_unknown;
  CHECK(solve(unknown_src, &from_unknown) == 1);
  CHECK(from_unknown.timing.move_in.estimated && from_unknown.timing.move_in.unknown_bytes == 16 * MiB &&
        r4_near(from_unknown.timing.move_in.ms, from_empty.timing.move_in.ms));

  // Clean vs single-copy exit of B under A's plan: a clean copy leaves with no D2H; a single copy is saved whole (an
  // estimate). Residents outside the manifest leave under every candidate and add to each alike.
  {
    const WalkPlan a_wp = mask_plan(1);
    const MoveInCost clean = count_move_in(m, a_wp, {kMoveInNoDeviceCopy, kMoveInDeviceCopy}, {}, 2 * MiB, false);
    const MoveInCost single = count_move_in(m, a_wp, {kMoveInNoDeviceCopy, kMoveInDeviceOnly}, {}, 2 * MiB, false);
    CHECK(clean.d2h_bytes == 0 && !clean.estimated);
    CHECK(single.d2h_bytes == 8 * MiB && single.leave_bytes == 8 * MiB && single.estimated);
    MoveInCost outside;
    outside.leave_bytes = 4 * MiB;
    outside.d2h_bytes = 4 * MiB;
    outside.unmap_granules = 2;
    outside.left_objects = 1;
    outside.estimated = true;
    // Shared pre-mapped phase pool (`packed=true`): leaving weights keep their pool granules mapped for entering
    // weights to reuse, so unmap_granules is 0 and map_granules charges only net pool growth (enter > leave).
    const MoveInCost with_outside =
        count_move_in(m, a_wp, {kMoveInNoDeviceCopy, kMoveInDeviceCopy}, outside, 2 * MiB, /*packed=*/true);
    CHECK(with_outside.left_objects == 2 && with_outside.leave_bytes == 12 * MiB && with_outside.d2h_bytes == 4 * MiB);
    CHECK(with_outside.map_granules == 0 && with_outside.unmap_granules == 0);  // enter 8 MiB <= leave 12 MiB
    const MoveInCost with_outside_grow =
        count_move_in(m, a_wp, {kMoveInNoDeviceCopy, kMoveInNoDeviceCopy}, outside, 2 * MiB, /*packed=*/true);
    CHECK(with_outside_grow.map_granules == 2 && with_outside_grow.unmap_granules == 0);  // net growth 8 - 4 = 4 MiB
    // Unpacked per-object VMM (`packed=false`): each entering and leaving object rounds up on its own.
    const MoveInCost with_outside_unpacked =
        count_move_in(m, a_wp, {kMoveInNoDeviceCopy, kMoveInDeviceCopy}, outside, 2 * MiB, /*packed=*/false);
    CHECK(with_outside_unpacked.map_granules == 4 && with_outside_unpacked.unmap_granules == 6);
  }

  // A single-copy retiree is saved to its own host tier: a pageable one (named by host_pageable or by host_tier alone)
  // bounces through the CPU copy, and the move pays the slower of that and the D2H link; a pinned one pays D2H alone.
  {
    const WalkPlan a_wp = mask_plan(1);
    const std::vector<uint8_t> src = {kMoveInNoDeviceCopy, kMoveInDeviceOnly};
    const MoveInCost to_pinned = count_move_in(m, a_wp, src, {}, 2 * MiB, false);
    CHECK(to_pinned.d2h_bytes == 8 * MiB && to_pinned.d2h_pageable_bytes == 0 && to_pinned.estimated);
    WalkPlan by_flag = a_wp;
    by_flag.host_pageable.assign(m.objects.size(), 0);
    by_flag.host_pageable[1] = 1;
    const MoveInCost flag_pg = count_move_in(m, by_flag, src, {}, 2 * MiB, false);
    CHECK(flag_pg.d2h_bytes == 0 && flag_pg.d2h_pageable_bytes == 8 * MiB && flag_pg.estimated);
    WalkPlan by_tier = a_wp;
    by_tier.host_pageable.clear();
    by_tier.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_PINNED));
    by_tier.host_tier[1] = int8_t(FLYX_RES_HOST_PAGEABLE);
    const MoveInCost tier_pg = count_move_in(m, by_tier, src, {}, 2 * MiB, false);
    CHECK(tier_pg.d2h_bytes == 0 && tier_pg.d2h_pageable_bytes == 8 * MiB && tier_pg.h2d_pinned_bytes == 8 * MiB);
    // A enters pinned (8 MiB at 1 MiB/ms) beside B's exit: pinned D2H at 1 MiB/ms is 8 ms, full duplex; pageable at the
    // 0.5 MiB/ms copy is 16 ms, the bounce alone.
    PrefillStepSpeeds sp = base.speeds;
    sp.decode_pageable_copy_bytes_per_ms = 0.5 * double(MiB);
    CHECK(r4_near(price_move_in_ms(to_pinned, sp), 8.0));
    CHECK(r4_near(price_move_in_ms(tier_pg, sp), 16.0));
    CHECK(r4_near(price_move_in_ms(flag_pg, sp), 16.0));
    // The candidate's stage ring: unpriced while the pinned allocation rate is unmeasured, after the copies otherwise,
    // and the two overloads agree.
    MoveInCost ring = to_pinned;
    ring.stage_ring_alloc_bytes = 4 * MiB;
    CHECK(r4_near(price_move_in_ms(ring, sp), 8.0));
    sp.host_pin_alloc_bytes_per_ms = 2.0 * double(MiB);
    CHECK(r4_near(price_move_in_ms(ring, sp), 10.0));
    HardwareSpeeds hs;
    hs.pcie_h2d_bytes_per_ms = sp.pcie_h2d_bytes_per_ms;
    hs.pcie_d2h_bytes_per_ms = sp.pcie_d2h_bytes_per_ms;
    hs.stage_bytes_per_ms = sp.stage_bytes_per_ms;
    hs.decode_copy_bytes_per_ms = sp.decode_pageable_copy_bytes_per_ms;
    hs.host_pin_alloc_bytes_per_ms = sp.host_pin_alloc_bytes_per_ms;
    CHECK(price_move_in_ms(ring, hs) == price_move_in_ms(ring, sp));

    // The solve charges each candidate its own stage ring (WalkResult::stage_ring_bytes).
    test::OnePassPrompt rated = empty_src;
    rated.speeds.host_pin_alloc_bytes_per_ms = 2.0 * double(MiB);
    ResidencySolverResult with_ring;
    CHECK(solve(rated, &with_ring) >= 0);
    CHECK(with_ring.timing.move_in.stage_ring_alloc_bytes == with_ring.walk_result.stage_ring_bytes);
    MoveInCost expect = with_ring.timing.move_in;
    expect.ms = 0.0;
    CHECK(r4_near(with_ring.timing.move_in.ms, price_move_in_ms(expect, rated.speeds)));
  }
}

// Pinned-RAM cliff: the full-width pass leaves so little device memory that, under single_copy, its streamed weights
// outgrow the pinned budget and spill to pageable RAM through a freshly allocated stage ring; a narrower layer-major
// kernel holds more on the device and streams within pinned RAM.  With a measured pinned allocation rate, the planner
// prices that ring and the pageable bounce, and picks the narrower shape: the one with the lower quoted total.
ResourceManifest build_pin_cliff_manifest(const ManifestRequest& mr) {
  constexpr uint64_t MiB = 1ull << 20;
  ResourceManifest m;
  const int n_layers = 4;
  const int n_exp = 16;
  m.visits = n_layers;
  auto add_obj = [&](const std::string& name, ObjectKind kind, ObjectOwner owner, int part, uint64_t bytes,
                     int e_first = 0, int e_cnt = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.part = part;
    o.scope = default_object_scope(kind);
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact;
    o.key = default_object_key(kind, owner, part);
    o.expert_first = e_first;
    o.expert_count = e_cnt;
    return m.add_object(std::move(o));
  };
  const int head_id = add_obj("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 0, 32 * MiB);
  std::vector<int> dense_ids, kv_ids;
  std::vector<std::vector<int>> exp_ids(static_cast<size_t>(n_layers));
  for (int l = 0; l < n_layers; ++l) {
    dense_ids.push_back(add_obj("d" + std::to_string(l), ObjectKind::dense_weights, {OwnerKind::layer, l}, 0, 32 * MiB));
    kv_ids.push_back(add_obj("kv" + std::to_string(l), ObjectKind::kv_exact, {OwnerKind::visit, l}, 0, 16 * MiB));
    for (int e = 0; e < n_exp; ++e) {
      exp_ids[size_t(l)].push_back(add_obj("e" + std::to_string(l) + "_" + std::to_string(e), ObjectKind::expert_group,
                                           {OwnerKind::layer, l}, e, 32 * MiB, e, 1));
    }
  }
  const int pass_r = mr.pass_rows > 0 ? mr.pass_rows : std::max(mr.rows, 1);
  const int sub_r =
      (mr.order == ManifestOrder::layer_by_layer && mr.sub_rows > 0 && mr.sub_rows < pass_r) ? mr.sub_rows : pass_r;
  const int n_sub = (pass_r + sub_r - 1) / sub_r;
  const uint64_t ws = 16 * MiB + uint64_t(sub_r) * (256ull << 10);  // 256 KiB of workspace per kernel row
  for (int l = 0; l < n_layers; ++l) {
    for (int sb = 0; sb < n_sub; ++sb) {
      ResourceStep st;
      st.kind = StepKind::layer;
      st.visit = l;
      st.physical_layer = l;
      st.slice = 0;
      st.rows = std::min(sub_r, pass_r - sb * sub_r);
      st.workspace_bytes = ws;
      st.uses.push_back(StepUse{dense_ids[size_t(l)], 0, 32 * MiB, Access::read, 0, 0});
      st.uses.push_back(StepUse{kv_ids[size_t(l)], 0, 16 * MiB, Access::read_write, 16 * MiB, 0});
      for (int eid : exp_ids[size_t(l)]) st.uses.push_back(StepUse{eid, 0, 32 * MiB, Access::read, 0, 0});
      m.steps.push_back(std::move(st));
    }
  }
  ResourceStep hst;
  hst.kind = StepKind::head;
  hst.rows = 1;
  hst.uses.push_back(StepUse{head_id, 0, 32 * MiB, Access::read, 0, 0});
  m.steps.push_back(std::move(hst));
  return m;
}

void test_pageable_cliff_prefers_narrower_shape() {
  constexpr uint64_t MiB = 1ull << 20;
  HardwareSpeeds speeds = make_test_speeds();
  speeds.host_pin_alloc_bytes_per_ms = 2.0e6;  // ~2 GB/s: a WDDM-like cudaHostAlloc of a large contiguous block
  auto kernel_width = [](const HandPlanShape& sh) {
    const int pass_r = (sh.pass_rows > 0 && sh.pass_rows < sh.rows) ? sh.pass_rows : sh.rows;
    return (sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 && sh.sub_rows < pass_r) ? sh.sub_rows
                                                                                                   : pass_r;
  };
  PlanRequest req;
  req.speeds = &speeds;
  req.build_manifest = build_pin_cliff_manifest;
  req.work.rows = 4096;
  req.work.pos_begin = 0;
  req.work.max_ctx = 8192;
  req.work.is_decode_round = false;
  req.work.expert_group_size = 1;
  req.state.active_classes_mask = ~0u;
  req.state.single_copy_experts = true;
  // Half of every layer's experts live in pageable RAM (fixed tiers): a shape that streams them needs a stage ring.
  req.state.host_tiers_fixed = true;
  for (int l = 0; l < 4; ++l) {
    for (int e = 8; e < 16; ++e) {
      req.state.fixed_host_pageable_keys.insert(default_object_key(ObjectKind::expert_group, {OwnerKind::layer, l}, e));
    }
  }
  req.state.min_shape_rows = 256;
  req.state.max_prefill_rows = 4096;
  // Total weights (2208 MiB) + KV (64 MiB) = 2272 MiB; at 2400 MiB, wider kernels (ws 272..1040 MiB) genuinely
  // outgrow device memory and spill pageable experts through a stage ring, while narrow kernels (ws 80 MiB) fit all
  // weights on device (2352 MiB) without spilling.
  req.state.budgets.device_bytes = 2400 * MiB;
  req.state.budgets.pinned_bytes = 1800 * MiB;
  req.state.budgets.ram_bytes = 8192 * MiB;
  req.state.decode_budgets = req.state.budgets;

  std::vector<ShapeCandidateSummary> trace;
  PlanRequest automatic = req;
  automatic.evaluated_shapes = &trace;
  UnifiedPlanner planner;
  const UnifiedPlan pf = planner.plan(automatic);
  CHECK(pf.ok && pf.phase == 0);
  if (!pf.ok) return;

  // The full-width pass quoted on its own: it fits, but spills and needs a stage ring.
  PlanRequest wide_only = req;
  wide_only.candidate_shapes = {HandPlanShape{4096, ManifestOrder::pass_by_pass, 0, 0}};
  UnifiedPlanner wide_planner;
  const UnifiedPlan wide = wide_planner.plan(wide_only);
  CHECK(wide.ok);
  if (!wide.ok) return;
  CHECK(wide.walk_result.stage_ring_bytes > 0 && wide.walk_result.pageable_bytes > 0);
  CHECK(wide.move_in.stage_ring_alloc_bytes == wide.walk_result.stage_ring_bytes);
  const double ring_ms = double(wide.walk_result.stage_ring_bytes) / speeds.host_pin_alloc_bytes_per_ms;
  CHECK(wide.move_in_ms >= ring_ms - 1e-6);
  // Unmeasured, the same ring is free: pricing the same move_in drops by exactly ring_ms, and re-planning
  // without ring-allocation cost is at least as cheap (and may choose a wider stage ring when it is free).
  {
    HardwareSpeeds unmeasured = speeds;
    unmeasured.host_pin_alloc_bytes_per_ms = 0.0;
    CHECK(r4_near(price_move_in_ms(wide.move_in, unmeasured) + ring_ms, wide.move_in_ms));
    PlanRequest r = wide_only;
    r.speeds = &unmeasured;
    UnifiedPlanner p;
    const UnifiedPlan free_ring = p.plan(r);
    CHECK(free_ring.ok && free_ring.total_cost_ms <= wide.total_cost_ms - ring_ms + 1e-6);
    CHECK(wide.walk_result.stage_ring_bytes <= free_ring.walk_result.stage_ring_bytes);
  }

  // The first shape the automatic search quoted spills to pageable RAM; the search then quoted one narrower kernel
  // width, which spills less and costs less, and the chosen plan eliminates pageable spill altogether.
  CHECK(trace.size() >= 2);
  if (trace.size() >= 2) {
    const ShapeCandidateSummary& first = trace[0];
    const ShapeCandidateSummary& narrower = trace[1];
    CHECK(first.feasible && first.pageable_bytes > 0);
    CHECK(narrower.feasible && kernel_width(narrower.shape) < kernel_width(first.shape));
    CHECK(narrower.pageable_bytes < first.pageable_bytes && narrower.total_ms < first.total_ms);
    CHECK(pf.total_cost_ms <= narrower.total_ms + 1e-6);
  }
  CHECK(kernel_width(pf.shape) < 4096);
  CHECK(pf.walk_result.pageable_bytes == 0 && pf.walk_result.stage_ring_bytes == 0);
  CHECK(pf.total_cost_ms < wide.total_cost_ms);
}

// R4 in the planner: the bound layout is read by object key (never by count), only for shared weight classes it knows,
// and never on the steady decode fast path. Round #1 after a wide pass prices the move into decode layout.
void test_r4_move_in_from_bound_layout_by_key() {
  constexpr uint64_t MiB = 1ull << 20;
  HardwareSpeeds speeds = make_test_speeds();
  UnifiedPlanner planner;
  int manifest_builds = 0;
  PlanRequest req;
  req.speeds = &speeds;
  req.build_manifest = [&](const ManifestRequest& mr) {
    ++manifest_builds;
    return build_synthetic_moe_manifest(mr);
  };
  req.work.rows = 1;
  req.work.pos_begin = 1024;
  req.work.max_ctx = 4096;
  req.work.session_id = 7;
  req.work.is_decode_round = true;
  req.state.budgets.device_bytes = 1600 * MiB;
  req.state.budgets.pinned_bytes = 4096 * MiB;
  req.state.budgets.ram_bytes = 8192 * MiB;
  req.state.active_classes_mask = ~0u;
  req.state.active_phase = 0;  // the first decode round after a wide pass

  auto first_round = [&](std::shared_ptr<const ActiveWeightLayout> src, uint32_t active_mask) {
    PlanRequest r = req;
    r.state.active_weights = std::move(src);
    r.state.active_classes_mask = active_mask;
    return planner.plan(r);
  };
  const UnifiedPlan unknown = first_round(nullptr, ~0u);
  CHECK(unknown.ok && !unknown.cache_hit && unknown.manifest != nullptr);
  if (!unknown.ok || !unknown.manifest) return;
  const ResourceManifest& hm = *unknown.manifest;
  const WalkPlan& hw = unknown.walk_plan;
  uint64_t resident_w = 0, all_w = 0, resident_exp_w = 0, all_exp_w = 0;
  int resident_n = 0;
  std::vector<int> home_ids, res_exp, cold_exp;
  for (const ResourceObject& o : hm.objects) {
    if (!is_weight_object_kind(o.kind) || o.bytes == 0) continue;
    const bool res = size_t(o.id) < hw.keep.size() && hw.keep[size_t(o.id)] == Keep::resident;
    all_w += o.bytes;
    if (o.kind == ObjectKind::expert_group) all_exp_w += o.bytes;
    if (res) {
      resident_w += o.bytes;
      ++resident_n;
      home_ids.push_back(o.id);
      if (o.kind == ObjectKind::expert_group) resident_exp_w += o.bytes;
    }
    if (o.kind == ObjectKind::expert_group) (res ? res_exp : cold_exp).push_back(o.id);
  }
  CHECK(resident_n > 0 && !res_exp.empty() && !cold_exp.empty());
  auto layout_of = [&](uint32_t known, const std::vector<int>& ids, bool single) {
    auto l = std::make_shared<ActiveWeightLayout>();
    l->known_classes_mask = known;
    for (int id : ids) l->resident[hm.objects[size_t(id)].key] = {hm.objects[size_t(id)].bytes, single};
    return std::shared_ptr<const ActiveWeightLayout>(std::move(l));
  };
  auto moved_bytes = [](const MoveInCost& c) { return c.h2d_pinned_bytes + c.h2d_pageable_bytes; };

  // Unknown: every resident is priced as entering, flagged as an estimate. KV and state are never counted.
  CHECK(unknown.move_in.estimated && unknown.move_in.unknown_bytes == all_w);
  CHECK(moved_bytes(unknown.move_in) == resident_w && unknown.move_in.entered_objects == resident_n);
  CHECK(unknown.move_in.left_objects == 0 && unknown.move_in.d2h_bytes == 0 && unknown.move_in_ms > 0.0);
  CHECK(r4_near(unknown.move_in_ms, unknown.move_in.ms) &&
        r4_near(unknown.total_cost_ms, unknown.move_in_ms + unknown.exec_ms));

  // Known and already decode layout: nothing moves (resident KV included).
  const UnifiedPlan exact = first_round(layout_of(kR4WeightClasses, home_ids, false), ~0u);
  CHECK(exact.ok && exact.resident_keys == unknown.resident_keys);
  CHECK(exact.move_in.entered_objects == 0 && exact.move_in.left_objects == 0 && moved_bytes(exact.move_in) == 0 &&
        exact.move_in.d2h_bytes == 0 && !exact.move_in.estimated && exact.move_in_ms == 0.0);

  // Known empty: the same full entry as unknown, but a fact (not an estimate).
  const UnifiedPlan empty = first_round(layout_of(kR4WeightClasses, {}, false), ~0u);
  CHECK(moved_bytes(empty.move_in) == resident_w && empty.move_in.entered_objects == resident_n);
  CHECK(!empty.move_in.estimated && empty.move_in.unknown_bytes == 0 && r4_near(empty.move_in_ms, unknown.move_in_ms));

  // Only experts known: the experts are facts, the dense/embed/head classes stay unknown (priced as entering).
  const uint32_t exp_bit = 1u << uint32_t(ObjectKind::expert_group);
  const UnifiedPlan partial = first_round(layout_of(exp_bit, res_exp, false), ~0u);
  CHECK(partial.move_in.estimated && partial.move_in.unknown_bytes == all_w - all_exp_w);
  CHECK(moved_bytes(partial.move_in) == resident_w - resident_exp_w && partial.move_in.left_objects == 0);

  // Same count, different IDs: one resident expert swapped for a cold one of equal size moves both.
  int in_id = -1, out_id = -1;
  for (int r : res_exp) {
    for (int c : cold_exp) {
      if (in_id < 0 && hm.objects[size_t(r)].bytes == hm.objects[size_t(c)].bytes) {
        in_id = r;
        out_id = c;
      }
    }
  }
  CHECK(in_id >= 0 && out_id >= 0);
  if (in_id >= 0 && out_id >= 0) {
    std::vector<int> swapped = home_ids;
    for (int& id : swapped) {
      if (id == in_id) id = out_id;
    }
    const uint64_t eb = hm.objects[size_t(in_id)].bytes;
    const UnifiedPlan clean = first_round(layout_of(kR4WeightClasses, swapped, false), ~0u);
    CHECK(clean.move_in.entered_objects == 1 && clean.move_in.left_objects == 1);
    CHECK(moved_bytes(clean.move_in) == eb && clean.move_in.leave_bytes == eb && clean.move_in.d2h_bytes == 0);
    CHECK(!clean.move_in.estimated && clean.move_in_ms > 0.0);
    // A single-copy retiree is saved whole on its way out: an estimate.
    const UnifiedPlan single = first_round(layout_of(kR4WeightClasses, swapped, true), ~0u);
    CHECK(single.move_in.d2h_bytes == eb && single.move_in.estimated && single.move_in_ms >= clean.move_in_ms);
  }

  // A resident the manifest does not name (a drafter) retires when its class is migrated, and stays otherwise.
  {
    auto with_drafter = std::make_shared<ActiveWeightLayout>(*layout_of(kR4WeightClasses, home_ids, false));
    const uint64_t dk = default_object_key(ObjectKind::drafter_weights, {OwnerKind::model, 0}, 0);
    with_drafter->resident[dk] = {16 * MiB, true};
    const UnifiedPlan retired = first_round(with_drafter, ~0u);
    CHECK(retired.move_in.left_objects == 1 && retired.move_in.leave_bytes == 16 * MiB &&
          retired.move_in.d2h_bytes == 16 * MiB && retired.move_in.estimated && retired.move_in.entered_objects == 0);
    const uint32_t no_drafter = ~(1u << uint32_t(ObjectKind::drafter_weights));
    const UnifiedPlan kept = first_round(with_drafter, no_drafter);
    CHECK(kept.ok && kept.resident_keys == unknown.resident_keys);
    CHECK(kept.move_in.left_objects == 0 && kept.move_in.leave_bytes == 0 && kept.move_in.d2h_bytes == 0 &&
          kept.move_in.entered_objects == 0);
  }

  // Steady decode at decode layout: the cached layout answers with no move-in priced and no manifest built.
  {
    PlanRequest steady = req;
    steady.state.active_phase = 1;
    steady.state.active_layout_hash = unknown.layout_hash;
    steady.state.active_weights = layout_of(kR4WeightClasses, {}, false);  // would be a full move if read
    const int builds_before = manifest_builds;
    const UnifiedPlan fast = planner.plan(steady);
    CHECK(fast.ok && fast.cache_hit);
    CHECK(fast.move_in_ms == 0.0 && fast.move_in.ms == 0.0 && fast.move_in.entered_objects == 0);
    CHECK(manifest_builds == builds_before);
  }
}

// R4 wide cache: a hit needs the same position, session and bound layout. Manifests stamp the request's absolute
// position, so a continuation in the same bucket (4097 then 4100) re-solves; a new layout re-solves and re-prices the
// move-in; an equal layout under a new pointer still hits; the entry holds its layout.
void test_r4_wide_cache_binds_position_session_and_source() {
  constexpr uint64_t MiB = 1ull << 20;
  HardwareSpeeds speeds = make_test_speeds();
  UnifiedPlanner planner;
  PlanRequest req;
  req.speeds = &speeds;
  req.build_manifest = [](const ManifestRequest& mr) {
    ResourceManifest m = build_synthetic_moe_manifest(mr);
    for (ResourceStep& s : m.steps) s.pos_begin = mr.pos_begin;
    return m;
  };
  // Past 1024 rows, with decode layout not all resident (host_read experts), no stay-at-home candidate is built; 2400 MiB
  // holds the streamed coda step, so the solver's winner, which carries its stamped manifest, returns and is cached.
  req.work.rows = 2048;
  req.work.pos_begin = 4097;
  req.work.max_ctx = 16384;
  req.work.session_id = 7;
  req.work.is_decode_round = false;
  req.state.budgets.device_bytes = 2400 * MiB;
  req.state.budgets.pinned_bytes = 4096 * MiB;
  req.state.budgets.ram_bytes = 8192 * MiB;
  req.state.max_prefill_rows = 2048;
  req.state.min_shape_rows = 512;
  req.state.active_classes_mask = ~0u;
  auto empty = std::make_shared<ActiveWeightLayout>();
  empty->known_classes_mask = kR4WeightClasses;
  req.state.active_weights = empty;
  auto stamped_at = [](const UnifiedPlan& p, int64_t pos) {
    if (!p.manifest || p.manifest_req.pos_begin != pos) return false;
    for (const ResourceStep& s : p.manifest->steps) {
      if (s.pos_begin != pos) return false;
    }
    return true;
  };

  const UnifiedPlan a = planner.plan(req);
  CHECK(a.ok && !a.cache_hit && stamped_at(a, 4097));
  if (!a.ok || !a.manifest) return;
  CHECK(a.move_in.entered_objects > 0 && a.move_in_ms > 0.0 && !a.move_in.estimated);
  const UnifiedPlan a_hit = planner.plan(req);
  CHECK(a_hit.cache_hit && stamped_at(a_hit, 4097) && r4_near(a_hit.move_in_ms, a.move_in_ms));

  // Same bucket, later position: never the manifest stamped at 4097.
  PlanRequest cont = req;
  cont.work.pos_begin = 4100;
  const UnifiedPlan c = planner.plan(cont);
  CHECK(c.ok && !c.cache_hit && stamped_at(c, 4100));
  CHECK(planner.plan(cont).cache_hit);

  // Another session at the same position re-solves.
  PlanRequest other_session = req;
  other_session.work.session_id = 8;
  CHECK(!planner.plan(other_session).cache_hit);

  // An equal layout under a new pointer hits.
  PlanRequest same_content = req;
  same_content.state.active_weights = std::make_shared<ActiveWeightLayout>(*empty);
  CHECK(planner.plan(same_content).cache_hit);

  // The winner's weights already bound: a re-solve, with less to move in.
  auto home = std::make_shared<ActiveWeightLayout>();
  home->known_classes_mask = kR4WeightClasses;
  for (const ResourceObject& o : a.manifest->objects) {
    if (is_weight_object_kind(o.kind) && size_t(o.id) < a.walk_plan.keep.size() &&
        a.walk_plan.keep[size_t(o.id)] == Keep::resident) {
      home->resident[o.key] = {o.bytes, false};
    }
  }
  CHECK(!home->resident.empty());
  PlanRequest from_home = req;
  from_home.state.active_weights = home;
  const UnifiedPlan d = planner.plan(from_home);
  CHECK(d.ok && !d.cache_hit && d.move_in_ms + 1e-9 < a.move_in_ms);
  from_home.state.active_weights.reset();
  CHECK(home.use_count() == 2);  // this test and the cache entry: its address cannot be reused while it lives

  // Back to the empty layout: re-solved and re-priced as before, and the replaced entry lets go of `home`.
  const UnifiedPlan e = planner.plan(req);
  CHECK(e.ok && !e.cache_hit && r4_near(e.move_in_ms, a.move_in_ms));
  CHECK(home.use_count() == 1);
}

// Shape guards: the wide request of the R4 cache test (2048 rows at 4097, no stay-at-home candidate, the solver's
// winner cached), static budgets 2400 MiB / 4 GiB / 8 GiB and no budget callback.
PlanRequest shape_guard_request(const HardwareSpeeds* speeds) {
  constexpr uint64_t MiB = 1ull << 20;
  PlanRequest req;
  req.speeds = speeds;
  req.build_manifest = [](const ManifestRequest& mr) {
    ResourceManifest m = build_synthetic_moe_manifest(mr);
    for (ResourceStep& s : m.steps) s.pos_begin = mr.pos_begin;
    return m;
  };
  req.work.rows = 2048;
  req.work.pos_begin = 4097;
  req.work.max_ctx = 16384;
  req.work.session_id = 7;
  req.work.is_decode_round = false;
  req.state.budgets = {2400 * MiB, 4096 * MiB, 8192 * MiB};
  req.state.max_prefill_rows = 2048;
  req.state.min_shape_rows = 512;
  req.state.active_classes_mask = ~0u;
  auto empty = std::make_shared<ActiveWeightLayout>();
  empty->known_classes_mask = kR4WeightClasses;
  req.state.active_weights = empty;
  return req;
}

bool same_shape(const HandPlanShape& a, const HandPlanShape& b) {
  return a.rows == b.rows && a.order == b.order && a.sub_rows == b.sub_rows && a.pass_rows == b.pass_rows;
}

int planned_pass_rows(const HandPlanShape& sh) {
  return (sh.pass_rows > 0 && sh.pass_rows < sh.rows) ? sh.pass_rows : sh.rows;
}

// A budget callback's nullopt makes that shape unavailable wherever the planner reads a shape's budgets: refused
// layer-major shapes leave the pass-major ones ranked and solved, a request no shape has budgets for gets no plan
// (never one fitted against the global budgets), and a hand plan whose shape has none is refused.  Without a
// callback the static budgets serve every shape.
void test_shape_guards_budget_callback_refusals() {
  HardwareSpeeds speeds = make_test_speeds();
  const PlanRequest base = shape_guard_request(&speeds);
  const PrefillBudgets budgets = base.state.budgets;

  UnifiedPlanner p_static;
  CHECK(p_static.plan(base).ok);

  int lbl_asked = 0;
  PlanRequest pbp_only = base;
  pbp_only.budget_for_shape = [&](const HandPlanShape& sh) -> std::optional<PrefillBudgets> {
    if (sh.order == ManifestOrder::layer_by_layer) {
      ++lbl_asked;
      return std::nullopt;
    }
    return budgets;
  };
  UnifiedPlanner p_pbp;
  const UnifiedPlan pbp = p_pbp.plan(pbp_only);
  CHECK(lbl_asked > 0);  // layer-major shapes were candidates, and refused
  CHECK(pbp.ok && pbp.shape.order == ManifestOrder::pass_by_pass);

  const BudgetForShapeQueryFn refuse_all = [](const HandPlanShape&) -> std::optional<PrefillBudgets> {
    return std::nullopt;
  };
  PlanRequest none = base;
  none.budget_for_shape = refuse_all;
  UnifiedPlanner p_none;
  const UnifiedPlan refused = p_none.plan(none);
  CHECK(!refused.ok && !refused.error.empty());

  HandPlan hp;
  hp.shape = {2048, ManifestOrder::pass_by_pass, 0, 512};
  hp.default_keep = Keep::streamed;
  PlanRequest hand = base;
  hand.hand_plan_override = &hp;
  hand.budget_for_shape = [&](const HandPlanShape&) -> std::optional<PrefillBudgets> { return budgets; };
  UnifiedPlanner p_hand;
  const UnifiedPlan hand_ok = p_hand.plan(hand);
  CHECK(hand_ok.ok);
  hand.budget_for_shape = refuse_all;
  const UnifiedPlan hand_refused = p_hand.plan(hand);
  CHECK(!hand_refused.ok && hand_refused.error.find("no budget") != std::string::npos);
  hand.budget_for_shape = {};
  CHECK(p_hand.plan(hand).ok);
}

// A cached wide plan whose shape lost its budget is not served: the request re-solves onto a shape that has one.
void test_shape_guards_cache_refuses_unavailable_shape() {
  HardwareSpeeds speeds = make_test_speeds();
  PlanRequest req = shape_guard_request(&speeds);
  const PrefillBudgets budgets = req.state.budgets;
  std::vector<HandPlanShape> refused;
  req.budget_for_shape = [&](const HandPlanShape& sh) -> std::optional<PrefillBudgets> {
    for (const HandPlanShape& r : refused) {
      if (same_shape(r, sh)) return std::nullopt;
    }
    return budgets;
  };
  UnifiedPlanner planner;
  const UnifiedPlan a = planner.plan(req);
  CHECK(a.ok && !a.cache_hit);
  CHECK(planner.plan(req).cache_hit);
  refused.push_back(a.shape);
  const uint64_t hits = planner.wide_cache_hits();
  const UnifiedPlan b = planner.plan(req);
  CHECK(b.ok && !b.cache_hit && planner.wide_cache_hits() == hits && !same_shape(b.shape, a.shape));
  const UnifiedPlan b_hit = planner.plan(req);
  CHECK(b_hit.cache_hit && same_shape(b_hit.shape, b.shape));
}

// The wide key reads HardwareSpeeds::price_revision beside version, and the split the passes follow
// (WorkBatch::prefill_passes): its cuts (only cut_count of them), its rules and frozen seq_limits.  A split that needs
// seq_limits its inputs did not freeze is read live at each bind, so its plan is not cached.
void test_shape_guards_cache_key_prices_and_passes() {
  HardwareSpeeds speeds = make_test_speeds();
  const PlanRequest req = shape_guard_request(&speeds);
  UnifiedPlanner planner;
  CHECK(planner.plan(req).ok);
  CHECK(planner.plan(req).cache_hit);
  const uint64_t version = speeds.version;
  ++speeds.price_revision;
  CHECK(!planner.plan(req).cache_hit && speeds.version == version);
  CHECK(planner.plan(req).cache_hit);

  PrefillPassInputs in;
  in.begin = req.work.pos_begin;
  in.end = req.work.pos_begin + req.work.rows;
  PlanRequest split = req;
  split.work.prefill_passes = in;
  const UnifiedPlan s0 = planner.plan(split);
  CHECK(s0.ok && !s0.cache_hit);
  CHECK(planner.plan(split).cache_hit);  // no base pass, no keepable cut: fixed by the inputs

  PlanRequest cut = split;
  CHECK(cut.work.prefill_passes->add_cut(in.begin + 1000));
  CHECK(!planner.plan(cut).cache_hit);
  CHECK(planner.plan(cut).cache_hit);
  PlanRequest stale_slot = cut;  // a slot past cut_count is no cut
  stale_slot.work.prefill_passes->cuts[1] = in.begin + 1500;
  CHECK(planner.plan(stale_slot).cache_hit);

  PlanRequest frozen = split;
  frozen.work.prefill_passes->limits = PrefillPassLimits{1024, 0};
  CHECK(!planner.plan(frozen).cache_hit);
  CHECK(planner.plan(frozen).cache_hit);
  PlanRequest refrozen = frozen;
  refrozen.work.prefill_passes->limits->max_rows = 512;
  CHECK(!planner.plan(refrozen).cache_hit);
  CHECK(planner.plan(refrozen).cache_hit);

  PlanRequest live = split;
  live.work.prefill_passes->base_chunk = 256;
  const UnifiedPlan l0 = planner.plan(live);
  CHECK(l0.ok && !l0.cache_hit && planned_pass_rows(l0.shape) > 256);  // the split needs seq_limits
  const UnifiedPlan l1 = planner.plan(live);
  CHECK(l1.ok && !l1.cache_hit);
  PlanRequest live_frozen = live;
  live_frozen.work.prefill_passes->limits = PrefillPassLimits{0, 0};
  CHECK(!planner.plan(live_frozen).cache_hit);
  CHECK(planner.plan(live_frozen).cache_hit);
}

// A hit re-checks the three budgets the solve optimizes against: the cached plan's peaks must fit the live budgets,
// and none of them may have grown past one held granule since the solve (a grown budget may admit a better plan;
// a shrunken one that still fits leaves the cached winner the best of what fits).  Static budgets and a callback's
// alike.
void test_shape_guards_budget_drift() {
  constexpr uint64_t MiB = 1ull << 20;
  HardwareSpeeds speeds = make_test_speeds();
  PlanRequest base = shape_guard_request(&speeds);
  // decode layout against the steady decode budget, as the engine sets it (decode_budgets): only the wide budgets drift here,
  // so decode layout, and with it the key, stays.
  base.state.decode_budgets = base.state.budgets;
  const PrefillBudgets b = base.state.budgets;
  const uint64_t band = base.state.held_granule_bytes;  // no VMM cost model: one held granule
  UnifiedPlan solved;
  auto hit_under = [&](const PrefillBudgets& live) {
    UnifiedPlanner planner;
    solved = planner.plan(base);
    PlanRequest again = base;
    again.state.budgets = live;
    const UnifiedPlan p = planner.plan(again);
    return p.ok && p.cache_hit;
  };
  CHECK(hit_under(b));
  // The winner, a pass-major shape quoted beside the layer-major one ranked first, may fill the device budget exactly.
  CHECK(solved.ok && solved.held_peak_bytes > band && solved.held_peak_bytes <= b.device_bytes);
  CHECK(hit_under({b.device_bytes + band, b.pinned_bytes + band, b.ram_bytes + band}));
  CHECK(!hit_under({b.device_bytes + band + 1, b.pinned_bytes, b.ram_bytes}));
  CHECK(!hit_under({b.device_bytes, b.pinned_bytes + 64 * MiB, b.ram_bytes}));
  CHECK(!hit_under({b.device_bytes, b.pinned_bytes, b.ram_bytes + 64 * MiB}));
  CHECK(!hit_under({0, b.pinned_bytes, b.ram_bytes}));
  CHECK(hit_under({solved.held_peak_bytes, b.pinned_bytes, b.ram_bytes}));
  CHECK(!hit_under({solved.held_peak_bytes - 1, b.pinned_bytes, b.ram_bytes}));
  const uint64_t pin_peak = solved.walk_result.host_peak_bytes;
  CHECK(pin_peak > 1 && pin_peak < b.pinned_bytes);
  CHECK(hit_under({b.device_bytes, pin_peak, b.ram_bytes}));
  CHECK(!hit_under({b.device_bytes, pin_peak - 1, b.ram_bytes}));

  // Through a callback: the budgets stored are the callback's for the winner's shape, and so are the live ones.
  PrefillBudgets live = b;
  PlanRequest cb = base;
  cb.budget_for_shape = [&](const HandPlanShape&) -> std::optional<PrefillBudgets> { return live; };
  UnifiedPlanner planner;
  CHECK(planner.plan(cb).ok);
  live.device_bytes += band;
  CHECK(planner.plan(cb).cache_hit);
  live.device_bytes += 64 * MiB;
  CHECK(!planner.plan(cb).cache_hit);
}

// Steady decode keeps its fast path: at decode layout it answers from the home cache (a price revision below the version band
// changes nothing there, and no shape budget is read); from another bound layout there is no fast path.
void test_shape_guards_steady_fast_path() {
  HardwareSpeeds speeds = make_test_speeds();
  PlanRequest dec = shape_guard_request(&speeds);
  dec.work.rows = 1;
  dec.work.pos_begin = 6145;
  dec.work.is_decode_round = true;
  UnifiedPlanner planner;
  const UnifiedPlan first = planner.plan(dec);
  CHECK(first.ok && !first.cache_hit);
  dec.state.active_phase = 1;
  dec.state.active_layout_hash = first.layout_hash;
  const uint64_t misses = planner.decode_layout_cache_misses();
  const UnifiedPlan fast = planner.plan(dec);
  CHECK(fast.ok && fast.cache_hit && fast.layout_hash == first.layout_hash);
  ++speeds.price_revision;
  CHECK(planner.plan(dec).cache_hit && planner.decode_layout_cache_misses() == misses);
  PlanRequest guarded = dec;
  guarded.budget_for_shape = [](const HandPlanShape&) -> std::optional<PrefillBudgets> { return std::nullopt; };
  CHECK(planner.plan(guarded).cache_hit);
  PlanRequest moved = dec;
  moved.state.active_layout_hash = first.layout_hash ^ 1;
  const UnifiedPlan slow = planner.plan(moved);
  CHECK(slow.ok && !slow.cache_hit && slow.layout_hash == first.layout_hash);
}

// R6: the steady decode request of the shape-guard tests (one row at 6145 in a 16K session).
PlanRequest r6_decode_request(const HardwareSpeeds* speeds) {
  PlanRequest dec = shape_guard_request(speeds);
  dec.work.rows = 1;
  dec.work.pos_begin = 6145;
  dec.work.is_decode_round = true;
  return dec;
}

bool r6_same_plan(const UnifiedPlan& a, const UnifiedPlan& b) {
  return a.ok && b.ok && a.layout_hash == b.layout_hash && a.kv_indexed == b.kv_indexed && a.exec_ms == b.exec_ms;
}

// R6: decode layout's three payback horizons are one policy in decode rounds (DecodeLayoutAmortization), 64/256/64 by default, and
// both caches are keyed by it: with every other input fixed, each horizon alone re-solves decode layout and the wide plan (a
// plan priced under one policy is never served under another, even at the same layout), the answer is a fresh
// planner's, the same policy again hits, and the first policy is still served.  A horizon < 1 is refused before
// either cache is read.
void test_r6_amortization_policy_keys_home_and_wide() {
  const DecodeLayoutAmortization def;
  CHECK(def.expert_swap_rounds == 64 && def.kv_pin_rounds == 256 && def.kv_switch_rounds == 64 && def.valid());
  const DecodeLayoutAmortization flips[] = {{65, 256, 64}, {64, 255, 64}, {64, 256, 63}};

  HardwareSpeeds speeds = make_test_speeds();
  const PlanRequest dec = r6_decode_request(&speeds);
  const int64_t ctx = dec.work.post_ctx();
  UnifiedPlanner planner;
  const UnifiedPlan h0 = planner.solve_decode_layout(dec, ctx);
  CHECK(h0.ok && planner.decode_layout_cache_misses() == 1);
  CHECK(r6_same_plan(planner.solve_decode_layout(dec, ctx), h0) && planner.decode_layout_cache_misses() == 1);
  PlanRequest spelled = dec;  // the defaults written out are the same key
  spelled.amortization = DecodeLayoutAmortization{64, 256, 64};
  CHECK(r6_same_plan(planner.solve_decode_layout(spelled, ctx), h0) && planner.decode_layout_cache_misses() == 1);
  uint64_t misses = 1;
  for (const DecodeLayoutAmortization& a : flips) {
    PlanRequest r = dec;
    r.amortization = a;
    const UnifiedPlan p = planner.solve_decode_layout(r, ctx);
    CHECK(p.ok && planner.decode_layout_cache_misses() == ++misses);
    CHECK(r6_same_plan(p, UnifiedPlanner().solve_decode_layout(r, ctx)));
    CHECK(r6_same_plan(planner.solve_decode_layout(r, ctx), p) && planner.decode_layout_cache_misses() == misses);
  }
  CHECK(r6_same_plan(planner.solve_decode_layout(dec, ctx), h0) && planner.decode_layout_cache_misses() == misses);

  const PlanRequest wide = shape_guard_request(&speeds);
  UnifiedPlanner wp;
  const UnifiedPlan w0 = wp.plan(wide);
  CHECK(w0.ok && !w0.cache_hit);
  CHECK(wp.plan(wide).cache_hit);
  for (const DecodeLayoutAmortization& a : flips) {
    PlanRequest r = wide;
    r.amortization = a;
    const uint64_t home_misses = wp.decode_layout_cache_misses();
    const uint64_t wide_hits = wp.wide_cache_hits();
    const UnifiedPlan p = wp.plan(r);
    CHECK(p.ok && !p.cache_hit && wp.wide_cache_hits() == wide_hits && wp.decode_layout_cache_misses() == home_misses + 1);
    CHECK(wp.plan(r).cache_hit);
  }
  const UnifiedPlan w_back = wp.plan(wide);
  CHECK(w_back.cache_hit && w_back.layout_hash == w0.layout_hash);

  const uint64_t hh = planner.decode_layout_cache_hits(), hm = planner.decode_layout_cache_misses();
  const uint64_t wh = wp.wide_cache_hits(), wm = wp.wide_cache_misses();
  const uint64_t whh = wp.decode_layout_cache_hits(), whm = wp.decode_layout_cache_misses();
  for (const DecodeLayoutAmortization& bad :
       {DecodeLayoutAmortization{0, 256, 64}, DecodeLayoutAmortization{64, -1, 64}, DecodeLayoutAmortization{64, 256, 0}}) {
    CHECK(!bad.valid());
    PlanRequest r = dec;
    r.amortization = bad;
    const UnifiedPlan p = planner.solve_decode_layout(r, ctx);
    CHECK(!p.ok && p.error.find("DecodeLayoutAmortization") != std::string::npos);
    PlanRequest w = wide;
    w.amortization = bad;
    const UnifiedPlan pw = wp.plan(w);
    CHECK(!pw.ok && pw.error.find("DecodeLayoutAmortization") != std::string::npos);
  }
  CHECK(planner.decode_layout_cache_hits() == hh && planner.decode_layout_cache_misses() == hm);
  CHECK(wp.wide_cache_hits() == wh && wp.wide_cache_misses() == wm);
  CHECK(wp.decode_layout_cache_hits() == whh && wp.decode_layout_cache_misses() == whm);
}

// R6: the horizons decide decode layout, so a plan served across policies would be a wrong plan, not just a stale price.
// Mid-decode on the K/V mode opposite to the unbiased winner, a 1-round switch horizon keeps the live mode and a
// 2^30-round one takes the winner; with a VMM cost per granule, a 1-round pin horizon stages the indexed K/V planes a
// 256-round one pins.  One planner serves each policy what a fresh planner solves for it.
void test_r6_policy_flip_changes_home_choice() {
  HardwareSpeeds speeds = make_test_speeds();
  auto request = [&](int64_t ctx, uint64_t device_bytes, std::optional<bool> force_indexed) {
    PlanRequest r;
    r.speeds = &speeds;
    r.build_manifest = [](const ManifestRequest& mr) { return build_synthetic_moe_manifest(mr); };
    r.state.budgets = {device_bytes, 32ull << 30, 64ull << 30};
    r.work.rows = 1;
    r.work.pos_begin = ctx - 1;
    r.work.max_ctx = ctx;
    r.work.is_decode_round = true;
    r.work.kv_draft = true;
    r.work.force_kv_indexed = force_indexed;
    return r;
  };
  {
    const PlanRequest base = request(65536, 8ull << 30, std::nullopt);
    const UnifiedPlan unbiased = UnifiedPlanner().solve_decode_layout(base, 65536);  // not in steady decode
    CHECK(unbiased.ok);
    PlanRequest keep = base;
    keep.state.active_phase = 1;
    keep.state.active_kv_indexed = !unbiased.kv_indexed;
    PlanRequest take = keep;
    keep.amortization.kv_switch_rounds = 1;
    take.amortization.kv_switch_rounds = 1 << 30;
    UnifiedPlanner planner;
    const UnifiedPlan k = planner.solve_decode_layout(keep, 65536);
    const UnifiedPlan t = planner.solve_decode_layout(take, 65536);
    CHECK(k.ok && k.kv_indexed == !unbiased.kv_indexed);
    CHECK(t.ok && t.kv_indexed == unbiased.kv_indexed);
    CHECK(planner.decode_layout_cache_misses() == 2);
    CHECK(r6_same_plan(k, UnifiedPlanner().solve_decode_layout(keep, 65536)));
    CHECK(r6_same_plan(t, UnifiedPlanner().solve_decode_layout(take, 65536)));
  }
  {
    speeds.vmm = VmmCostModel{2ull << 20, 0.05, 0.05, 0.05};
    const PlanRequest pin = request(131072, 2800ull << 20, true);
    PlanRequest stage = pin;
    stage.amortization.kv_pin_rounds = 1;
    UnifiedPlanner planner;
    const UnifiedPlan p = planner.solve_decode_layout(pin, 131072);
    const UnifiedPlan s = planner.solve_decode_layout(stage, 131072);
    CHECK(p.ok && s.ok && p.kv_indexed && s.kv_indexed && p.layout_hash != s.layout_hash);
    CHECK(planner.decode_layout_cache_misses() == 2);
    CHECK(r6_same_plan(p, UnifiedPlanner().solve_decode_layout(pin, 131072)));
    CHECK(r6_same_plan(s, UnifiedPlanner().solve_decode_layout(stage, 131072)));
    auto pageable_kv = [&](const UnifiedPlan& plan) {
      int n = 0;
      for (const ResourceObject& o : plan.manifest->objects) {
        n += o.kind == ObjectKind::kv_exact && plan.walk_plan.host_pageable[size_t(o.id)] != 0;
      }
      return n;
    };
    CHECK(p.manifest && s.manifest && pageable_kv(p) == 0 && pageable_kv(s) > 0);
  }
}

// R6: decode layout's key reads every rate its solve prices with, each in its own slot (no bit-packed buckets).  Same inputs
// keep hitting with the same plan.  A rate only a probe writes (mapped read, host read, decode copy-back, CPU cold,
// VMM) re-solves when it moves, and so do H2D/D2H/staging before any calibration; going back serves the first entry.
// A rate online calibration moves (HardwareSpeeds::ingest) is read at its value at the last version bump: a sample
// inside the 15% band (a price revision) never re-solves, a drift past it (a version bump) does.
void test_r6_home_key_reads_rates_through_version_band() {
  HardwareSpeeds speeds = make_test_speeds();
  PlanRequest dec = r6_decode_request(&speeds);
  const int64_t ctx = dec.work.post_ctx();
  UnifiedPlanner planner;
  const UnifiedPlan h0 = planner.solve_decode_layout(dec, ctx);
  CHECK(h0.ok);
  uint64_t misses = planner.decode_layout_cache_misses();
  UnifiedPlan last;
  auto solved = [&]() {  // true: this call solved (a miss), false: it was served from the home cache
    last = planner.solve_decode_layout(dec, ctx);
    const bool miss = planner.decode_layout_cache_misses() != misses;
    misses = planner.decode_layout_cache_misses();
    return miss;
  };
  for (int i = 0; i < 3; ++i) CHECK(!solved() && r6_same_plan(last, h0));

  double HardwareSpeeds::*const probe_rates[] = {
      &HardwareSpeeds::pcie_h2d_bytes_per_ms,    &HardwareSpeeds::pcie_d2h_bytes_per_ms,
      &HardwareSpeeds::stage_bytes_per_ms,       &HardwareSpeeds::decode_copy_bytes_per_ms,
      &HardwareSpeeds::host_read_bytes_per_ms,   &HardwareSpeeds::cpu_cold_bytes_per_ms,
      &HardwareSpeeds::gpu_hbm_bytes_per_ms,     &HardwareSpeeds::gather_overhead_ms,
  };
  for (double HardwareSpeeds::*rate : probe_rates) {
    const double before = speeds.*rate;
    speeds.*rate = before > 0.0 ? before * 1.5 : 1.0;
    CHECK(solved());
    CHECK(r6_same_plan(last, UnifiedPlanner().solve_decode_layout(dec, ctx)));
    speeds.*rate = before;
    CHECK(!solved() && r6_same_plan(last, h0));
  }
  speeds.vmm = VmmCostModel{2ull << 20, 0.05, 0.05, 0.05};
  CHECK(solved());
  speeds.vmm->map_ms_per_granule = 0.2;
  CHECK(solved());
  speeds.vmm.reset();
  CHECK(!solved() && r6_same_plan(last, h0));
  dec.state.vmm_cost = VmmCostModel{2ull << 20, 0.05, 0.05, 0.05};
  CHECK(solved());
  dec.state.vmm_cost.reset();
  CHECK(!solved() && r6_same_plan(last, h0));

  // Calibration: a +5% H2D sample is a price revision only; the key keeps the versioned rate, not the live one.
  auto h2d_sample = [](double bytes_per_ms) {
    ExecutionMetrics m;
    m.h2d_bytes = 64ull << 20;
    m.h2d_ms = double(m.h2d_bytes) / bytes_per_ms;
    return m;
  };
  const double h2d0 = speeds.pcie_h2d_bytes_per_ms;
  const uint64_t v0 = speeds.version, pr0 = speeds.price_revision;
  CHECK(speeds.ingest(h2d_sample(h2d0 * 1.05)));
  CHECK(speeds.version == v0 && speeds.price_revision == pr0 + 1 && speeds.pcie_h2d_bytes_per_ms != h2d0);
  CHECK(!solved() && r6_same_plan(last, h0));
  ExecutionMetrics d2h;
  d2h.d2h_bytes = 64ull << 20;
  d2h.d2h_ms = double(d2h.d2h_bytes) / (speeds.pcie_d2h_bytes_per_ms * 0.95);
  CHECK(speeds.ingest(d2h) && speeds.version == v0);
  CHECK(!solved());
  // Past the band: the version bumps and decode layout is solved again, then holds through the next small sample.
  int samples = 0;
  while (speeds.version == v0 && samples < 16) {
    CHECK(speeds.ingest(h2d_sample(h2d0 * 2.0)));
    ++samples;
  }
  CHECK(speeds.version == v0 + 1);
  CHECK(solved());
  CHECK(r6_same_plan(last, UnifiedPlanner().solve_decode_layout(dec, ctx)));
  CHECK(speeds.ingest(h2d_sample(speeds.pcie_h2d_bytes_per_ms * 1.03)) && speeds.version == v0 + 1);
  CHECK(!solved());
}

void test_decode_bucket_transitions() {
  WorkBatch w;
  w.is_decode_round = true;
  w.rows = 1;
  w.max_ctx = 10000;
  for (int widest : {1, 16, 32, 64}) {
    w.widest_round_rows = widest;
    w.pos_begin = 3900;
    const int64_t first = widest == 64 ? 3968 : 4032;
    CHECK(w.decode_replan_at() == first);
    w.pos_begin = first - 1;
    CHECK(w.decode_bucket_end(w.post_ctx(), w.max_ctx) == 4096);
    CHECK(w.decode_replan_at() == first);
    ++w.pos_begin;
    CHECK(w.decode_bucket_end(w.post_ctx(), w.max_ctx) == 8192);
    CHECK(w.decode_replan_at() == first + 4096);
    w.pos_begin = first + 4096;
    CHECK(w.decode_bucket_end(w.post_ctx(), w.max_ctx) == w.max_ctx);
    CHECK(w.decode_replan_at() == w.max_ctx);
  }
  w.max_ctx = 5000;
  w.widest_round_rows = 0;
  w.round_width = 63;
  w.rows = 4;
  w.pos_begin = 3964;
  CHECK(w.decode_replan_at() == 3965);
  ++w.pos_begin;
  CHECK(w.decode_bucket_end(w.post_ctx(), w.max_ctx) == 5000);
  CHECK(w.decode_demand_end(INT64_MAX) == INT64_MAX);
  CHECK(w.decode_bucket_end(INT64_MAX, INT64_MAX) == INT64_MAX);
}

int mock_expert_cache_moves(flyx_bmodel* bm, flyx_expert_move* out, uint32_t capacity, uint32_t* n) {
  auto* st = reinterpret_cast<MockBackendState*>(bm);
  ++st->moves_calls;
  *n = std::min<uint32_t>({capacity, uint32_t(st->moves.size()), 1u});  // one at a time: the loop asks until none is left
  std::copy_n(st->moves.begin(), *n, out);
  st->moves.erase(st->moves.begin(), st->moves.begin() + *n);
  return st->moves.empty() ? 0 : 1;
}

// Layers 0 .. cache_layers - 1, the bound decode plan's live ones.
int mock_expert_cache_layers(flyx_bmodel* bm, flyx_expert_cache_layer* out, uint32_t capacity, uint32_t* n) {
  *n = uint32_t(std::max(reinterpret_cast<MockBackendState*>(bm)->cache_layers, 0));
  for (uint32_t i = 0; i < std::min(*n, capacity); ++i) out[i] = {int32_t(i), 1};
  return 0;
}

// Rounds that replace a layer's experts (flyx_backend_api::expert_cache_moves): a steady round asks nothing, nor does
// one whose solve gives the bound layout again (a server's sessions, more host memory); the round that publishes a
// layout anew learns every move first and keeps the experts the device holds, also once the allocator forgot what it
// bound.  A mid-decode rebalance leaves the live layers out, and where every layer with experts off the device is live,
// the check reads no routes.  A decode plan the backend gave no live cache layer asks nothing at all.
void test_expert_moves_learnt_before_a_solve() {
  auto model = make_synthetic_model();
  HardwareSpeeds speeds = make_test_speeds();
  speeds.cpu_cold_bytes_per_ms = 0.0;
  speeds.cold_layer_caps.clear();
  ExpertHeatTable heat;
  UnifiedPlanner planner;
  PlanAllocator allocator;
  MockBackendState mock_bm{};
  flyx_backend_api mock_api = flyx::test::make_mock_resource_api(mock_enter_prefill, mock_enter_decode);
  mock_api.expert_cache_moves = mock_expert_cache_moves;
  mock_api.expert_cache_layers = mock_expert_cache_layers;
  mock_bm.cache_layers = 1;

  PublishOverhead publish;
  PromptTouchTable touch;
  LoopContext lctx;
  lctx.api = &mock_api;
  lctx.publish_overhead = &publish;
  lctx.prompt_touch = &touch;
  lctx.bmodel = reinterpret_cast<flyx_bmodel*>(&mock_bm);
  lctx.model = &model;
  lctx.planner = &planner;
  lctx.allocator = &allocator;
  lctx.speeds = &speeds;
  lctx.expert_heat = &heat;
  lctx.model_name = "synthetic_moe";
  uint64_t state_epoch = 1, ram_bytes = 8192ull << 20;
  int snapshots = 0;
  lctx.decode_state_epoch = [&]() { return state_epoch; };
  lctx.snapshot_state = [&](const WorkBatch&) {
    ++snapshots;
    RuntimeStateSnapshot st;
    st.budgets.device_bytes = 1800ull << 20;
    st.budgets.pinned_bytes = 4096ull << 20;
    st.budgets.ram_bytes = ram_bytes;
    st.decode_budgets = st.budgets;
    st.active_classes_mask = ~0u;
    st.allow_layer_by_layer = true;
    st.include_lent_in_arena = true;
    st.expert_cache = true;
    st.decode_sessions = 2;  // (a server's: its layouts leave a second session room)
    return st;
  };
  UnifiedExecutionLoop loop;
  SessionBinding sb;
  sb.session_id = 1;
  sb.context_cap = 16384;
  loop.bind(lctx, sb);
  auto decode_at = [](int64_t pos) {
    WorkBatch w;
    w.rows = 1;
    w.pos_begin = pos;
    w.max_ctx = 16384;
    w.session_id = 1;
    w.is_decode_round = true;
    return w;
  };
  WorkBatch prompt = decode_at(0);
  prompt.is_decode_round = false;
  prompt.rows = 512;
  CHECK(loop.prepare_step(prompt).ok);
  CHECK(loop.prepare_step(decode_at(512)).ok && allocator.active_phase() == 1 && allocator.expert_cache_live());

  // A layer with experts on both sides.
  std::vector<uint64_t> in, out;
  for (int layer = 0; layer < 3 && (in.size() < 2 || out.size() < 2); ++layer) {
    in.clear();
    out.clear();
    for (int g = 0; g < 8; ++g) {
      const uint64_t k = default_object_key(ObjectKind::expert_group, {OwnerKind::layer, layer}, g);
      (allocator.last_decode_resident_keys().count(k) ? out : in).push_back(k);
    }
  }
  CHECK(in.size() >= 2 && out.size() >= 2);
  if (in.size() < 2 || out.size() < 2) return;
  mock_bm.moves = {{out[0], in[0]}, {out[1], in[1]}};
  const std::vector<flyx_expert_move> moved = mock_bm.moves;

  const int asked = mock_bm.moves_calls, published = mock_bm.set_plan_calls;
  CHECK(loop.prepare_decode_launch(decode_at(513)).already_active);
  const int solved = snapshots;
  for (int i = 1; i < 5; ++i) CHECK(loop.prepare_decode_launch(decode_at(513 + i)).already_active);
  CHECK(mock_bm.moves_calls == asked && mock_bm.set_plan_calls == published && snapshots == solved);
  // A solve the bound layout serves (the facts changed, not the layout): the round runs on it, asking nothing.
  ram_bytes += 64ull << 20;
  ++state_epoch;
  CHECK(loop.prepare_decode_launch(decode_at(518)).already_active);
  CHECK(loop.prepare_step(decode_at(519)).allocated.already_active);
  CHECK(mock_bm.moves_calls == asked && mock_bm.set_plan_calls == published && mock_bm.moves.size() == moved.size());

  plan::KeySet held = allocator.last_decode_resident_keys();  // what the device holds by then
  for (const flyx_expert_move& m : moved) {
    held.erase(m.out_key);
    held.insert(m.in_key);
  }
  CHECK(loop.prepare_decode_launch(decode_at(4096)).ok);  // the next bucket's layout
  CHECK(mock_bm.moves.empty() && mock_bm.moves_calls > asked);
  // (Its longer K/V may take some of their room.)
  const plan::KeySet& next = allocator.last_decode_resident_keys();
  CHECK(std::all_of(next.begin(), next.end(), [&](uint64_t k) { return held.count(k) == 1; }));
  CHECK(std::any_of(moved.begin(), moved.end(), [&](const flyx_expert_move& m) { return next.count(m.in_key) == 1; }));

  // The allocator forgets what it bound (a failed publish, a test's invalidate): the backend still holds it, rounds
  // moved more since, and the layout solved next keeps those too.
  auto trade = [&](const plan::KeySet& residents) {
    for (int layer = 0; layer < 3; ++layer) {
      std::optional<uint64_t> held_one, cold_one;
      for (int g = 0; g < 8; ++g) {
        const uint64_t k = default_object_key(ObjectKind::expert_group, {OwnerKind::layer, layer}, g);
        (residents.count(k) ? held_one : cold_one) = k;
      }
      if (held_one && cold_one) return std::vector<flyx_expert_move>{{*held_one, *cold_one}};
    }
    return std::vector<flyx_expert_move>{};
  };
  mock_bm.moves = trade(next);
  CHECK(mock_bm.moves.size() == 1);
  if (mock_bm.moves.empty()) return;
  const flyx_expert_move again = mock_bm.moves.front();
  allocator.invalidate();
  CHECK(loop.prepare_decode_launch(decode_at(4097)).ok && mock_bm.moves.empty());
  const plan::KeySet& kept = allocator.last_decode_resident_keys();
  CHECK(kept.count(again.in_key) == 1 && kept.count(again.out_key) == 0);

  // A mid-decode rebalance leaves out the layer whose rounds bring in what they route to (layer 0 here): its routes
  // alone solve nothing; another layer's are priced.
  CHECK(allocator.expert_cache_live_layers() == std::vector<int>{0} && !loop.expert_cache_takes_every_miss());
  DecodeRoutes routed, later;
  routed.rounds = 16;
  routed.hits[0] = {64, 64, 0, 0, 0, 0, 0, 0};  // (a skew the heat takes in)
  later = routed;
  later.rounds = 80;
  for (uint64_t& c : later.hits[0]) c += 8;
  CHECK(later.since(routed).size() == 1);
  const int quoted = snapshots;
  const HeatCheckSource bound_at = loop.heat_check_source(decode_at(4098));
  CHECK(!planner.quote_mid_decode_rebalance(routed, later, 200.0, bound_at).worth_swapping);
  CHECK(snapshots == quoted);
  routed.hits[1] = routed.hits[0];
  later.hits[1] = {64, 64, 64, 64, 0, 0, 0, 0};
  (void)planner.quote_mid_decode_rebalance(routed, later, 200.0, bound_at);
  CHECK(snapshots == quoted + 1);

  // A decode plan with no live layer (every expert on the device, or none the backend may replace): its rounds move
  // nothing, and the core does not ask.
  mock_bm.cache_layers = 0;
  CHECK(loop.prepare_decode_launch(decode_at(8192)).ok && !allocator.expert_cache_live());
  mock_bm.moves = trade(allocator.last_decode_resident_keys());
  const int before = mock_bm.moves_calls;
  CHECK(loop.prepare_decode_launch(decode_at(12288)).ok && mock_bm.moves_calls == before);
  mock_bm.moves.clear();

  // Every layer whose experts the plan leaves off the device with a live cache: a rebalance check reads no routes
  // (UnifiedPlanner::check_heat_rebalance).
  CHECK(!loop.expert_cache_takes_every_miss());
  mock_bm.cache_layers = 3;  // (the synthetic manifest's three physical layers)
  allocator.invalidate();
  CHECK(loop.prepare_decode_launch(decode_at(12289)).ok && loop.expert_cache_takes_every_miss());
}

// The synthetic MoE model on the mock backend as the bound decode layout's tests run it: a snapshot of device_bytes on
// the device beside pinned_bytes pinned and 8 GiB of RAM, layer by layer allowed, the lent memory in the arena and the
// planner's shapes from 512 rows (min_shape_rows), then what `state` changes; the tree manifest reusable (the engine's
// for a model with a tree) and one decode state epoch.  work(): session 1's batches (16,384 positions), with the host
// compute and the bound pass rows the rig's fields give.
struct BoundDecodeRig {
  flyx::test::StubModel model = make_synthetic_model();
  HardwareSpeeds speeds = make_test_speeds();
  ExpertHeatTable heat;
  UnifiedPlanner planner;
  PlanAllocator allocator;
  MockBackendState mock_bm{};
  flyx_backend_api mock_api = flyx::test::make_mock_resource_api(mock_enter_prefill, mock_enter_decode);
  uint64_t device_bytes = 1900ull << 20, pinned_bytes = 4096ull << 20;
  std::function<void(RuntimeStateSnapshot*)> state;  // (none: the snapshot as above)
  uint64_t snapshot_calls = 0;
  bool allow_host_compute = false, force_host_compute = false;
  int bound_pass_rows = 0;
  PublishOverhead publish;
  PromptTouchTable touch;
  LoopContext lctx;

  BoundDecodeRig() {
    lctx.api = &mock_api;
    lctx.publish_overhead = &publish;
    lctx.prompt_touch = &touch;
    lctx.bmodel = reinterpret_cast<flyx_bmodel*>(&mock_bm);
    lctx.model = &model;
    lctx.planner = &planner;
    lctx.allocator = &allocator;
    lctx.speeds = &speeds;
    lctx.expert_heat = &heat;
    lctx.model_name = "synthetic_moe";
    lctx.reusable_tree_manifest = true;
    lctx.decode_state_epoch = [] { return uint64_t(1); };
    lctx.snapshot_state = [this](const WorkBatch&) {
      ++snapshot_calls;
      RuntimeStateSnapshot st;
      st.budgets.device_bytes = device_bytes;
      st.budgets.pinned_bytes = pinned_bytes;
      st.budgets.ram_bytes = 8192ull << 20;
      st.decode_budgets = st.budgets;
      st.active_classes_mask = ~0u;
      st.allow_layer_by_layer = true;
      st.include_lent_in_arena = true;
      st.min_shape_rows = 512;
      if (state) state(&st);
      return st;
    };
  }
  BoundDecodeRig(const BoundDecodeRig&) = delete;  // its context points into it
  BoundDecodeRig& operator=(const BoundDecodeRig&) = delete;

  // A loop of session `session`'s, of `context` positions.
  void bind(UnifiedExecutionLoop& loop, uint64_t session = 1, int64_t context = 16384) {
    SessionBinding sb;
    sb.session_id = session;
    sb.context_cap = context;
    loop.bind(lctx, sb);
  }

  // `rows` rows of session 1 from pos: a decode round or a prompt's pass.
  WorkBatch work(int64_t pos, int rows, bool decode) const {
    WorkBatch w;
    w.rows = rows;
    w.pos_begin = pos;
    w.max_ctx = 16384;
    w.session_id = 1;
    w.is_decode_round = decode;
    w.allow_host_compute = allow_host_compute;
    w.force_host_compute = force_host_compute;
    w.bound_pass_rows = bound_pass_rows;
    return w;
  }
};

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

// The mid-decode heat check of a reply (UnifiedPlanner::heat_check_due and check_heat_rebalance over
// UnifiedExecutionLoop::heat_check_source) against its rules written out, over scripted round ends on two rigs alike:
// routes read or none, in the layers with a live expert cache alone, a heat they leave as it was, a counter reset, an
// epoch changed, a move that pays; rounds batched, a layout with every expert on the device; replans, by whose end the
// routes and the transfer are cleared (its publish observed or not), and binds, which clear both; neither moves the
// next check's tokens.  Each round end alike to the bit: the ledger, the replan due, the quote, the routes read and the
// layouts solved.
void test_heat_check_procedure() {
  constexpr int kLayers = 3, kExperts = 64;
  // Rounds on a bound decode layout, `live` layers of it with a live expert cache.
  struct Side {
    BoundDecodeRig rig;
    UnifiedExecutionLoop loop;
    bool replan_due = false;
    int samples = 0;
    explicit Side(int live) {
      rig.device_bytes = 1800ull << 20;
      rig.speeds.cpu_cold_bytes_per_ms = 0.0;
      rig.speeds.cold_layer_caps.clear();
      rig.mock_api.expert_cache_moves = mock_expert_cache_moves;
      rig.mock_api.expert_cache_layers = mock_expert_cache_layers;
      rig.mock_bm.cache_layers = live;
      rig.state = [live](RuntimeStateSnapshot* st) {
        st->expert_cache = live > 0;
        for (int l = 0; l < live; ++l) st->expert_cache_layers.push_back(l);
      };
      rig.publish = PublishOverhead{3.0, 1};
      std::vector<double> prior(kExperts, 1.0);  // (a heat the routes then move)
      std::fill_n(prior.begin(), kExperts / 2, 2.0);
      for (int l = 0; l < kLayers; ++l) rig.heat.set_layer_prior(l, prior);
      rig.bind(loop);
      CHECK(loop.prepare_step(rig.work(0, 600, false)).ok && loop.prepare_step(rig.work(600, 1, true)).ok);
    }
  };
  // The state and the steps as the rules have them.
  struct Written {
    std::optional<double> pending;
    int next = 96;
    DecodeRoutes routes;
  };
  enum Exit {
    kNotDue, kLittleLeft, kCacheTakes, kEvery, kNoRoutes, kNoneSince, kCacheAlone, kSameHeat, kNoMove, kStays, kMoves,
    kExits
  };
  struct Outcome {
    RebalanceEval eval;
    double elapsed = 0.0, left = 0.0;
  };
  int seen[kExits] = {}, checks = 0, wrong = 0, replans = 0, binds = 0;
  for (const int live : {0, 1, 3}) {
    Side a(live), b(live);
    HeatCheckLedger ledger;
    Written w;
    std::mt19937 rng(uint32_t(71 + live));
    const auto draw = [&](int n) { return int(rng() % uint32_t(n)); };
    DecodeRoutes now;  // what the backend's counters hold since the last ingest
    int emitted = 0, max_new = 0, hot = 7;
    bool alone = false;  // for some round ends: only layer 0 routes, the one with a live expert cache where one has
    for (int step = 0; step < 400; ++step) {
      if (step == 0 || draw(40) == 0) {  // a reply starts
        emitted = 0;
        now.rounds = 0;
        max_new = std::vector<int>{0, 300, 2000, 1 << 20}[size_t(draw(4))];
        ledger = {};
        w = {};
        a.replan_due = b.replan_due = false;
      }
      const int rounds = 1 + draw(60);
      now.rounds += rounds;
      emitted += rounds * (1 + draw(3));
      // The routes of those rounds: a group of experts takes most of them, another one now and then.
      if (draw(12) == 0) hot = draw(8);
      const int kind = draw(20);
      const bool quiet = draw(8) == 0;
      if (now.hits.empty())
        for (int l = 0; l < kLayers; ++l) now.hits[l].assign(kExperts, 0);
      for (auto& [l, counts] : now.hits)
        for (int e = 0; e < kExperts && !quiet; ++e) counts[size_t(e)] += e / 8 == hot ? 40u * unsigned(rounds) : 1u;
      if (kind == 0) now.hits[2][size_t(hot * 8)] = 0;     // a counter reset
      if (kind == 1) ++now.generation_epoch;               // a generation came or went
      now.layout_epoch = a.rig.allocator.epoch();
      DecodeRoutes read = now;
      if (kind == 2) read = {};                            // another generation runs: none read
      if (draw(10) == 0) alone = !alone;
      if (alone) read.hits.erase(1), read.hits.erase(2);
      const auto sample = [&read](Side& s) {
        return [&read, &s](int at_rounds) {
          ++s.samples;
          DecodeRoutes r = read;
          if (!r.hits.empty()) r.rounds = at_rounds;
          return r;
        };
      };
      const bool batched = draw(12) == 0, every = draw(12) == 0;
      a.rig.publish.ms = b.rig.publish.ms = double(draw(400)) / 10.0;
      const WorkBatch work = a.rig.work(700, 1, true);
      const int rounds_run = now.rounds;

      // The planner's.
      Outcome got;
      const HeatCheckAt at{.emitted = emitted, .max_new = max_new, .rounds = rounds_run, .batched = batched,
                           .replan_due = a.replan_due};
      const bool due = a.rig.planner.heat_check_due(&ledger, at);
      if (due) {
        HeatCheckSource source = a.loop.heat_check_source(work);
        source.keeps_every_expert = a.rig.allocator.keeps_every_expert() || every;
        source.sample_routes = sample(a);
        const HeatCheckChoice c = a.rig.planner.check_heat_rebalance(&ledger, at, source);
        got = {c.eval, c.elapsed_rounds, c.rounds_left};
        if (c.eval.worth_swapping) a.replan_due = true;
      }

      // The rules'.
      Outcome want;
      bool want_due = false;
      const Exit exit = [&] {
        if (batched || b.replan_due || emitted < w.next) return kNotDue;
        w.next = emitted + std::clamp((emitted * 2) / 5, 64, 256);
        const int64_t remaining = max_new > 0 ? std::max<int64_t>(0, max_new - int64_t(emitted)) : 0;
        if (max_new > 0 && remaining < 64) return kLittleLeft;
        want_due = true;
        if (b.loop.expert_cache_takes_every_miss()) return kCacheTakes;
        if (b.rig.allocator.keeps_every_expert() || every) return kEvery;
        const DecodeRoutes prefix = std::exchange(w.routes, sample(b)(rounds_run));
        if (prefix.hits.empty() || w.routes.hits.empty()) return kNoRoutes;
        want.elapsed = double(rounds_run - prefix.rounds);
        want.left = max_new > 0 ? double(remaining) / std::max(1.0, double(emitted) / double(rounds_run)) : 0.0;
        Exit how = kNoMove;
        want.eval = [&]() -> RebalanceEval {
          const PlanAllocator& allocator = b.rig.allocator;
          if (allocator.active_phase() != 1 || allocator.active_layers().empty()) return {};
          const RouterHits held_out = w.routes.since(prefix);
          const std::vector<int>& cached = allocator.expert_cache_live_layers();
          how = held_out.empty() ? kNoneSince : kCacheAlone;
          if (std::all_of(held_out.begin(), held_out.end(), [&](const auto& hits) {
                return std::find(cached.begin(), cached.end(), hits.first) != cached.end();
              }))
            return {};
          ExpertHeatTable preview = b.rig.heat;
          const auto version = preview.version();
          for (const auto& [layer, counts] : prefix.hits) preview.observe_active_decode(layer, counts);
          how = kSameHeat;
          if (preview.version() == version) return {};
          PlanRequest req = make_plan_request(b.rig.lctx, &b.loop.bound_model(), work);
          req.state = snapshot_runtime_state(b.rig.lctx, work);
          req.expert_heat = &preview;
          how = kNoMove;
          const UnifiedPlan to = b.rig.planner.solve_decode_layout(req, work.post_ctx(), /*use_cache=*/false);
          if (!to.ok || to.layout_hash == req.state.active_layout_hash) return {};
          how = kStays;
          return evaluate_mid_decode_rebalance(
              req.state.current_layers, to, held_out, b.rig.speeds, req.state.fixed_host_pageable_keys,
              std::max<int64_t>(work.post_ctx(), 1), b.rig.lctx.estimate_step_work, w.routes.rounds - prefix.rounds,
              want.left, b.rig.publish.ms, prefix.validated_ms, cached);
        }();
        if (want.eval.worth_swapping) {
          b.replan_due = true;
          w.pending = want.eval.transfer_ms;
          return kMoves;
        }
        w.routes.validated_ms = want.eval.validated_ms;
        return how;
      }();
      ++seen[exit];
      ++checks;
      const auto alike = [&] {
        const RebalanceEval &g = got.eval, &e = want.eval;
        return due == want_due && ledger.next_check_tokens == w.next && a.replan_due == b.replan_due &&
               ledger.pending_transfer_ms.has_value() == w.pending.has_value() &&
               same_bits(ledger.pending_transfer_ms.value_or(0.0), w.pending.value_or(0.0)) &&
               ledger.routes.hits == w.routes.hits && ledger.routes.rounds == w.routes.rounds &&
               ledger.routes.generation_epoch == w.routes.generation_epoch &&
               ledger.routes.layout_epoch == w.routes.layout_epoch &&
               same_bits(ledger.routes.validated_ms, w.routes.validated_ms) && g.added_experts == e.added_experts &&
               g.evicted_experts == e.evicted_experts && g.added_bytes == e.added_bytes &&
               g.evicted_bytes == e.evicted_bytes && same_bits(g.transfer_ms, e.transfer_ms) &&
               same_bits(g.swap_cost_ms, e.swap_cost_ms) && same_bits(g.validated_ms, e.validated_ms) &&
               same_bits(g.saving_per_round_ms, e.saving_per_round_ms) &&
               same_bits(g.cur_hit_rate, e.cur_hit_rate) && same_bits(g.new_hit_rate, e.new_hit_rate) &&
               g.worth_swapping == e.worth_swapping && same_bits(got.elapsed, want.elapsed) &&
               same_bits(got.left, want.left) && a.samples == b.samples &&
               a.rig.snapshot_calls == b.rig.snapshot_calls &&
               a.rig.planner.decode_layout_cache_misses() == b.rig.planner.decode_layout_cache_misses();
      };
      if (!alike()) {
        if (++wrong <= 4)
          std::fprintf(stderr, "heat check: %d live layers, step %d, exit %d: not as the rules have it\n", live, step,
                       int(exit));
        ledger.routes = w.routes, ledger.pending_transfer_ms = w.pending, ledger.next_check_tokens = w.next;
        a.replan_due = b.replan_due, a.samples = b.samples;
        a.rig.snapshot_calls = b.rig.snapshot_calls;
      }

      // The next round: the replan, its refit where the epochs match, and the layout for the heat published.
      if (b.replan_due) {
        ++replans;
        const bool refit = w.routes.generation_epoch == now.generation_epoch &&
                           w.routes.layout_epoch == b.rig.allocator.epoch() && draw(6) != 0;
        for (Side* s : {&a, &b}) {
          if (refit)
            for (const auto& [layer, counts] : now.hits) s->rig.heat.observe_active_decode(layer, counts);
          CHECK(s->loop.prepare_step(work).ok);
          s->replan_due = false;
        }
        if (refit) now.hits.clear();
        ledger.routes = {}, ledger.pending_transfer_ms.reset();
        w.routes = {}, w.pending.reset();
      } else if (draw(30) == 0) {  // a bind
        ++binds;
        ledger.routes = {}, ledger.pending_transfer_ms.reset();
        w.routes = {}, w.pending.reset();
      }
    }
  }
  std::string exits;
  bool every_exit = true;
  for (const int n : seen) exits += " " + std::to_string(n), every_exit = every_exit && n > 0;
  flyx::test::check(wrong == 0, "heat check: " + std::to_string(wrong) + " of " + std::to_string(checks) +
                                    " round ends unlike the rules written out");
  flyx::test::check(every_exit && binds > 5,
                    "heat check: every way out occurs (" + exits.substr(1) + "; " + std::to_string(replans) +
                        " replans, " + std::to_string(binds) + " binds)");
}

// A short prompt on the bound decode layout (prompt_on_bound_decode, then try_bound_decode_launch for its decode
// home): nothing solved or published for it, and the rounds after it keep that layout even where the prompt's routes
// moved the heat (UnifiedPlanner::keep_decode_layout): no snapshot, no solve, no publish.  Only a prompt of fewer rows
// than min_shape_rows qualifies, and only while the decode layout is the one bound.
void test_prompt_on_bound_decode_keeps_layout() {
  BoundDecodeRig rig;
  rig.allow_host_compute = true;
  UnifiedExecutionLoop loop;
  rig.bind(loop);

  // A first prompt: its layout solved and published, then the decode home.
  CHECK(loop.prepare_step(rig.work(0, 600, false)).ok && rig.allocator.active_phase() == 0);
  CHECK(loop.prepare_step(rig.work(600, 1, true)).ok && rig.allocator.active_phase() == 1);
  const int publishes = rig.mock_bm.set_plan_calls;
  // The allocator alone says the session's decode layout is bound, with no snapshot (Generation asks it before the
  // sequence's bound rows, and the planner only where those take the prompt).
  const uint64_t snaps_bound = rig.snapshot_calls;
  CHECK(loop.decode_layout_bound(rig.work(0, 40, false)) && !loop.decode_layout_bound(rig.work(40, 1, true)) &&
        rig.snapshot_calls == snaps_bound);
  // The next prompt, short, runs on the bound layout; a wide one would not.
  CHECK(loop.prompt_on_bound_decode(rig.work(0, 40, false)));
  CHECK(!loop.prompt_on_bound_decode(rig.work(0, 600, false)));
  // Its routes move the heat.
  std::vector<uint64_t> counts(64, 0);
  counts[63] = 500;
  const uint64_t heat_before = rig.heat.version();
  CHECK(rig.heat.observe_prompt(2, counts) && rig.heat.version() != heat_before);
  const uint64_t misses = rig.planner.decode_layout_cache_misses();
  const auto home = loop.try_bound_decode_launch(rig.work(40, 1, true));
  CHECK(home && home->ok && home->already_active);
  const uint64_t snaps = rig.snapshot_calls;
  for (int i = 0; i < 8; ++i) {
    const PreparedExecution round = loop.prepare_decode_launch(rig.work(41 + i, 1, true));
    CHECK(round.ok && round.already_active);
  }
  CHECK(rig.snapshot_calls == snaps && rig.planner.decode_layout_cache_misses() == misses &&
        rig.mock_bm.set_plan_calls == publishes);
  // A prompt layout published: the decode layout is not the bound one, and neither holds.
  CHECK(loop.prepare_step(rig.work(0, 600, false)).ok && rig.allocator.active_phase() == 0);
  CHECK(!loop.decode_layout_bound(rig.work(0, 40, false)) && !loop.prompt_on_bound_decode(rig.work(0, 40, false)));
  CHECK(!loop.try_bound_decode_launch(rig.work(600, 1, true)));
}

// A prompt as wide as the planner's shapes (min_shape_rows) runs on the bound decode layout where its session keeps
// room there for a pass of its rows (WorkBatch::bound_pass_rows: the width the planner chose, UnifiedPlanner::
// bound_pass_room), and solves its own layout where that room is narrower or none; a short prompt takes the
// layout either way.  Nothing is published for either.
void test_wide_prompt_on_bound_decode_within_its_room() {
  constexpr int kRows = 600;  // past min_shape_rows (512)
  for (const int room : {0, 512, 1024}) {
    BoundDecodeRig rig;
    rig.allow_host_compute = true;
    rig.bound_pass_rows = room;
    UnifiedExecutionLoop loop;
    rig.bind(loop);
    const std::string what = "room for " + std::to_string(room) + " rows: ";
    flyx::test::check(loop.prepare_step(rig.work(0, kRows, false)).ok && rig.allocator.active_phase() == 0 &&
                          loop.prepare_step(rig.work(kRows, 1, true)).ok && rig.allocator.active_phase() == 1,
                      what + "a first prompt and its decode layout");
    const int publishes = rig.mock_bm.set_plan_calls;
    const bool wide = loop.prompt_on_bound_decode(rig.work(0, kRows, false));
    flyx::test::check(wide == (room >= kRows), what + "a prompt of " + std::to_string(kRows) + " rows " +
                                                   (room >= kRows ? "runs on the bound layout" : "solves its own"));
    flyx::test::check(loop.prompt_on_bound_decode(rig.work(0, 40, false)), what + "a short prompt runs on the layout");
    flyx::test::check(rig.mock_bm.set_plan_calls == publishes, what + "nothing published");
  }
}

// The room every session keeps for prompt passes (UnifiedPlanner::bound_pass_room) against its procedure written out,
// each on a rig of its own with the same builders: the sessions' bytes a session's size gives (paged ones billed
// without their pages), the engine's requests and a scripted clock.  Every field of the room alike to the bit, and the
// builders called alike, in order: a publish measured or timed, a size refused, a room the full-context sessions do not
// leave, no room kept at all, mapping costs or none, session limits, rounds that draft or none; at the end of the served
// context, tokens the room makes dearer, prompts it narrows, K/V mapped outside the manifest, an explicit prefill_chunk.
void test_bound_pass_room_procedure() {
  struct Case {
    const char* what;
    uint64_t row_bytes = 512ull << 10;  // of a session's room, a row
    uint64_t paged = 0;                 // of a session, the bytes in pages (its bill leaves them out)
    int refused_from = INT_MAX;         // the backend sizes no session with room for so many rows
    int limit = 0, committed = 1;
    bool observed = false, vmm = true, drafts = false, pageable = false;
    uint64_t device = 1900ull << 20;
    int widest = 300;
    uint64_t session = 64ull << 20;
    size_t widths = 0;  // the widths priced
    int full = 0;       // the full-context sessions held without the room (0: not named here)
    int end = 16384;    // the served context
    uint64_t demand = 0;  // of a session there, the K/V outside the manifest
    int chunk = 0;        // an explicit prefill_chunk
    bool live = false;    // a shape's budgets are read live
    double weight = 0.0;  // the workload's first output's
  };
  const Case cases[] = {
      {.what = "a publish timed", .widths = 4},
      {.what = "a publish measured", .observed = true, .widths = 4},
      {.what = "a publish timed, a first output that weighs 10", .widths = 4, .weight = 10.0},
      {.what = "a publish measured, a first output that weighs 10", .observed = true, .widths = 4, .weight = 10.0},
      {.what = "a first output that weighs 0.25", .widths = 4, .weight = 0.25},
      {.what = "no mapping costs", .vmm = false, .widths = 4},
      {.what = "paged sessions", .paged = 48ull << 20, .widths = 4},
      {.what = "paged sessions of a limit of 3", .paged = 48ull << 20, .limit = 3, .committed = 2, .widths = 4},
      {.what = "a size refused", .refused_from = 128, .widths = 2},
      {.what = "a session refused", .refused_from = 0},
      {.what = "no room kept", .row_bytes = 0},
      {.what = "rounds that draft", .drafts = true, .widths = 4},
      {.what = "rounds that draft, a publish measured", .limit = 1, .observed = true, .drafts = true, .widths = 4},
      {.what = "wide rooms, the budget gone", .row_bytes = 8ull << 20, .limit = 3, .widths = 2},
      {.what = "every weight held beside full-context sessions", .row_bytes = 256ull << 10, .committed = 2,
       .device = 3000ull << 20, .session = 200ull << 20, .widths = 2},
      {.what = "every weight held beside paged sessions", .row_bytes = 256ull << 10, .paged = 180ull << 20,
       .committed = 2, .device = 3000ull << 20, .session = 200ull << 20, .widths = 3},
      {.what = "every weight held, more sessions fit than the limit of 2", .row_bytes = 256ull << 10, .limit = 2,
       .device = 3000ull << 20, .widths = 4, .full = 2},
      {.what = "every weight held, more sessions fit than the 8 of an automatic limit", .row_bytes = 256ull << 10,
       .device = 3000ull << 20, .widths = 3, .full = 8},
      {.what = "every weight held, a limit below 0", .row_bytes = 256ull << 10, .limit = -1, .device = 3000ull << 20,
       .widths = 3, .full = 8},
      {.what = "a limit below 0", .limit = -1, .widths = 4, .full = 1},
      {.what = "experts in pageable memory", .pageable = true, .widths = 4},
      {.what = "experts in pageable memory, no layout beside their stage", .pageable = true, .device = 2200ull << 20},
      {.what = "K/V outside the manifest", .widths = 4, .demand = 300ull << 20},
      {.what = "K/V outside the manifest, budgets read live", .widths = 4, .demand = 300ull << 20, .live = true},
      {.what = "K/V outside the manifest past the budget", .widths = 4, .demand = 4000ull << 20},
      {.what = "a short context", .widths = 4, .end = 512},
      {.what = "a context longer than the prompt solved for it", .row_bytes = 1ull << 20, .limit = 1,
       .device = 3000ull << 20, .session = 16ull << 20, .widths = 4, .end = 1 << 20},
      {.what = "a context longer than the prompt solved for it, an explicit prefill_chunk", .row_bytes = 1ull << 20,
       .limit = 1, .device = 3000ull << 20, .session = 16ull << 20, .widths = 4, .end = 300000, .chunk = 256},
      {.what = "an explicit prefill_chunk", .widths = 4, .chunk = 256},
      {.what = "a room that narrows a full context's prompt", .row_bytes = 1ull << 20, .limit = 1,
       .device = 3000ull << 20, .session = 16ull << 20, .widths = 4},
      {.what = "rounds that draft beside K/V outside the manifest", .drafts = true, .widths = 4,
       .demand = 200ull << 20},
      {.what = "passes no wider than 32 rows", .widest = 63, .widths = 1},
      {.what = "passes narrower than two rounds", .widest = 31},
  };
  int widths = 0, saving = 0, mapping = 0, chosen = 0, timed = 0, dearer = 0, narrowed = 0;
  std::map<std::string, int> rooms;
  for (const Case& c : cases) {
    const std::string what = std::string("bound pass room, ") + c.what + ": ";
    struct Side {
      BoundDecodeRig rig;
      UnifiedExecutionLoop loop;
      std::vector<std::string> calls;
      size_t solves = 0;
      double scripted_ms() {  // the clock: every solve's time, the fastest neither first nor last
        static constexpr double kTimes[] = {40.0, 11.5, 23.25, 90.0, 300.0, 61.0, 7.0};
        return kTimes[solves++ % std::size(kTimes)];
      }
    };
    Side a, b;
    UnifiedPlan decode[2];
    int side = 0;
    for (Side* s : {&a, &b}) {
      s->rig.device_bytes = c.device;
      if (c.live)
        s->rig.lctx.budget_for_shape = [&c, s](const HandPlanShape&) -> std::optional<PrefillBudgets> {
          return PrefillBudgets{c.device + (64ull << 20), s->rig.pinned_bytes, 8192ull << 20};
        };
      s->rig.lctx.estimate_step_work = [](const ResourceManifest& m, int step, int rows, int64_t) {
        StepWorkEstimate w;
        w.moe_top_k = 2;
        w.compute_flops = double(std::max(rows, 1)) * 2.0e9;
        w.weight_read_bytes = m.steps[size_t(step)].kind == StepKind::layer ? 96.0 * double(1 << 20) : 0.0;
        w.launch_count = 6;
        return w;
      };
      if (c.pageable) {
        s->rig.pinned_bytes = 64ull << 20;
        KeySet keys;
        for (int l = 0; l < 3; ++l)
          for (int g = 0; g < 8; ++g)
            keys.insert(scoped_object_key(ObjectKind::expert_group, {OwnerKind::layer, l}, g, ObjectScope::shared, 0));
        s->rig.allocator.seed_host_pageable_keys(keys);
      }
      s->rig.bind(s->loop);
      decode[side++] = s->rig.planner.solve_decode_layout(s->loop.plan_request(s->rig.work(0, 1, true)), 1);
    }
    flyx::test::check(decode[0].ok && decode[1].ok && holds_every_weight(decode[0]) == (c.device == 3000ull << 20),
                      what + "the decode layout");
    LayoutRounds rounds;
    rounds.plans.push_back({});
    if (c.drafts) {
      rounds.plans.push_back({.width = 7, .drafter = 0, .tokens = 3.5});
      rounds.plans.push_back({.width = 15, .drafter = 0, .draft_tree = true, .tokens = 9.0});
    }
    rounds.described_drafter_bytes = 64.0 * double(1 << 20);
    rounds.estimate = a.rig.lctx.estimate_step_work;
    rounds.speeds = &a.rig.speeds;
    std::optional<VmmCostModel> vmm;
    if (c.vmm) {
      vmm.emplace();
      vmm->granule_bytes = 2ull << 20;
      vmm->map_ms_per_granule = 0.11, vmm->access_ms_per_granule = 0.07, vmm->unmap_ms_per_granule = 0.19;
    }
    constexpr int kDefault = 8;
    // The backend's sizes and the engine's builders.
    const auto seq_size = [&c](Side& s, int rows, flyx_seq_size* out) {
      s.calls.push_back("size " + std::to_string(rows));
      if (rows >= c.refused_from) return -1;
      out->device = c.session + uint64_t(rows) * c.row_bytes;
      if (c.paged) out->unpaged_device = out->device - c.paged;
      out->demand_device = c.demand;
      return 0;
    };
    const auto work = [](Side& s, int rows, int64_t pos, bool is_decode) {
      s.calls.push_back((is_decode ? "round " : "pass ") + std::to_string(rows) + " from " + std::to_string(pos));
      return s.rig.work(pos, rows, is_decode);
    };
    const auto request = [](Side& s, const WorkBatch& w) {
      s.calls.push_back("request " + std::to_string(w.rows) + " " + std::to_string(w.bound_pass_rows));
      return s.loop.plan_request(w);
    };

    BoundPassFacts facts;
    facts.decode_budgets = {c.device, a.rig.pinned_bytes, 8192ull << 20};
    facts.committed_sessions = c.committed;
    facts.session_limit = c.limit;
    facts.default_sessions = kDefault;
    facts.widest_rows = c.widest;
    facts.max_ctx = c.end;
    facts.prefill_chunk = c.chunk;
    facts.vmm = vmm;
    facts.publish_observed = c.observed;
    BoundPassBuilders build;
    build.session_bytes = [&](int rows) -> std::optional<SessionBytes> {
      flyx_seq_size size{};
      if (seq_size(a, rows, &size) != 0) return std::nullopt;
      return SessionBytes{size.device, session_device_bill(size, true), size.demand_device};
    };
    build.work = [&](int rows, int64_t pos, bool is_decode) { return work(a, rows, pos, is_decode); };
    build.request = [&](const WorkBatch& w) { return request(a, w); };
    build.time_ms = [&](const std::function<void()>& run) {
      run();
      return a.scripted_ms();
    };
    a.rig.planner.start_workload(c.drafts, 0, {}, c.weight);
    const BoundPassRoom got = a.rig.planner.bound_pass_room(decode[0], 1, rounds, facts, build);

    BoundPassRoom want;
    [&] {
      const UnifiedPlan& d = decode[1];
      flyx_seq_size none{};
      if (seq_size(b, 0, &none) != 0) return;
      want.priced = true;
      BoundPassSessionPromise promise;
      promise.decode_budget = c.device;
      promise.held_bytes = d.held_peak_bytes;
      promise.holds_every_weight = holds_every_weight(d);
      promise.session_bytes = none.device;
      promise.bill_bytes = none.unpaged_device > 0 ? none.unpaged_device : none.device;
      promise.committed_sessions = std::max(1, c.committed);
      promise.decode_sessions = c.limit == 0 ? 2 : std::max(1, c.limit);
      promise.ceiling = c.limit > 0 ? c.limit : kDefault;
      want.full_sessions = promise.full_sessions();
      want.sessions = uint64_t(std::max(want.full_sessions, promise.decode_sessions));
      UnifiedPlanner own_planner;
      if (c.drafts) want.round_tokens = {1.0, 3.5, 0.0};
      const auto token_price = [&](const UnifiedPlan& layout, int context) {
        DecodedTokenPrice p;
        if (c.drafts && layout.manifest)
          p = decoded_token_price(price_layout_rounds(rounds, layout, *layout.manifest, context, {}).ms,
                                  want.round_tokens);
        if (p.round < 0) p.ms = layout.exec_ms;
        return p;
      };
      want.base = token_price(d, 64);
      std::vector<PlanRequest> rounds_kept;
      std::vector<uint64_t> room_bytes;  // a session's
      for (int rows = 32; rows <= c.widest; rows *= 2) {
        flyx_seq_size size{};
        if (seq_size(b, rows, &size) != 0) break;
        const uint64_t bill = size.unpaged_device > 0 ? size.unpaged_device : size.device;
        const uint64_t each = bill - std::min(bill, promise.bill_bytes);
        if (each == 0) break;
        BoundPassWidthQuote q;
        q.rows = rows;
        q.device_bytes = each * want.sessions;
        const std::optional<uint64_t> left = promise.budget_with_room(each);
        if (!left) break;
        WorkBatch round = work(b, 1, 0, true);
        round.bound_pass_rows = rows;
        PlanRequest req = request(b, round);
        req.state.budgets = {*left, b.rig.pinned_bytes, 8192ull << 20};
        req.state.decode_budgets = req.state.budgets;
        const UnifiedPlan with_room = b.rig.planner.solve_decode_layout(req, 1, /*use_cache=*/false);
        if (!with_room.ok) break;
        q.token_ms = token_price(with_room, 64).ms;
        rounds_kept.push_back(req);
        room_bytes.push_back(each);
        PlanRequest pass = req;
        pass.work = work(b, rows, 0, false);
        pass.work.bound_pass_rows = rows;
        OwnLayoutExtras& extras = q.extras;
        if (!c.observed) {
          PlanRequest own = pass;
          own.work.bound_pass_rows = 0;
          own.state.active_phase = 0;
          own.state.budgets.device_bytes = c.device;
          own.state.decode_budgets = own.state.budgets;
          if (want.quotes.empty()) {
            PlanRequest first = own;
            first.work = work(b, 16, 0, false);
            (void)own_planner.plan(first);
          }
          UnifiedPlan own_layout;
          std::vector<double> times;
          for (int i = 0; i < 3; ++i) {
            own_planner.clear_cache();
            own_layout = own_planner.plan(own);
            const double ms = b.scripted_ms();
            if (!own_layout.ok) break;
            times.push_back(ms);
          }
          if (own_layout.ok) {
            std::sort(times.begin(), times.end());
            pass.publish_overhead_ms = times[1] / 2.0;
            if (vmm) {
              const uint64_t own_need = walk_device_need(own_layout.walk_result);
              const uint64_t decode_need = walk_device_need(d.walk_result);
              extras.maps_ms = own_layout_vmm_ms(own_need, decode_need, vmm->granule_bytes,
                                                 vmm->map_ms_per_granule + vmm->access_ms_per_granule +
                                                     vmm->unmap_ms_per_granule);
              extras.unmaps_ms =
                  own_layout_vmm_ms(own_need, decode_need, vmm->granule_bytes, vmm->unmap_ms_per_granule);
            }
            extras.move_back_ms = own_layout.move_to_decode_ms;
          }
        }
        q.publish_ms = pass.publish_overhead_ms;
        if (const auto saved = bound_pass_saving_ms(with_room, pass, rows)) q.saved_ms = *saved + extras.ms();
        want.quotes.push_back(q);
      }
      want.tokens = 1024;
      want.first_output_weight = c.weight;
      // The widest that pays, then at the end of the context: its token there dearer than one without the room by more
      // than at the start costs that much more, and a prompt that fills the context may run no narrower.
      const auto shrink = [](PrefillBudgets b, uint64_t bytes) {
        b.device_bytes = b.device_bytes > bytes ? b.device_bytes - bytes : 1;
        return b;
      };
      const PrefillBudgets whole{c.device, b.rig.pinned_bytes, 8192ull << 20};
      const auto token_at_end = [&](PlanRequest req, int rows, const PrefillBudgets& budgets) {
        req.work.bound_pass_rows = rows;
        req.state.budgets = shrink(budgets, c.demand);
        req.state.decode_budgets = req.state.budgets;
        const UnifiedPlan layout = b.rig.planner.solve_decode_layout(req, c.end, /*use_cache=*/false);
        return layout.ok ? token_price(layout, c.end).ms : std::numeric_limits<double>::infinity();
      };
      UnifiedPlanner prompts;
      const int last = std::min(c.end, 262144);  // the rows solved of the prompt that fills the context
      const auto prompt_at_end = [&](int rows, uint64_t room, const PrefillBudgets& decode_budgets) {
        WorkBatch prompt = work(b, last, c.end - last, false);
        prompt.bound_pass_rows = rows;
        PlanRequest req = request(b, prompt);
        req.state.active_phase = 0;
        req.prefill_policy.max_walks = 1024;
        req.prefill_policy.max_stay_passes = 256;
        if (c.chunk) req.state.max_prefill_rows = std::min(req.state.max_prefill_rows, c.chunk);
        req.state.budgets = shrink(req.state.budgets, room + c.demand);
        req.state.decode_budgets = shrink(decode_budgets, c.demand);
        if (c.live) {
          const PrefillBudgets live{c.device + (64ull << 20), b.rig.pinned_bytes, 8192ull << 20};
          req.budget_for_shape = [left = shrink(live, room + c.demand)](const HandPlanShape&) {
            return std::optional(left);
          };
        }
        const UnifiedPlan p = prompts.plan(req);
        std::optional<HandPlanShape> shape;
        if (p.ok) shape = p.shape;
        if (shape && c.chunk) shape->pass_rows = std::min(shape->pass_rows > 0 ? shape->pass_rows : last, c.chunk);
        return shape;
      };
      std::optional<double> bare_ms;
      std::optional<HandPlanShape> bare_shape;
      std::vector<bool> priced(want.quotes.size());
      for (;;) {
        want.rows = 0;
        // What a prompt saves before its reply's first token at 1 + the weight: all but the publish back, the graphs it
        // drops, the move back and the unmapping.
        for (const BoundPassWidthQuote& q : want.quotes) {
          if (!q.saved_ms || q.narrows_prompt) continue;
          const double after = q.publish_ms + 25.0 + q.extras.move_back_ms + q.extras.unmaps_ms;
          const double saved = *q.saved_ms + c.weight * (*q.saved_ms - after);
          if (saved > 1024 * std::max(0.0, q.token_ms - want.base.ms)) want.rows = q.rows;
        }
        if (want.rows == 0) break;
        size_t i = 0;
        while (want.quotes[i].rows != want.rows) ++i;
        BoundPassWidthQuote& q = want.quotes[i];
        if (!priced[i]) {
          priced[i] = true;
          if (!bare_ms) bare_ms = token_at_end(rounds_kept[i], 0, whole);
          const double extra = std::isinf(*bare_ms)
                                   ? 0.0
                                   : token_at_end(rounds_kept[i], q.rows, rounds_kept[i].state.budgets) - *bare_ms;
          dearer += want.base.ms + extra > q.token_ms;
          q.token_ms = std::max(q.token_ms, want.base.ms + extra);
          continue;
        }
        if (!bare_shape) bare_shape = prompt_at_end(0, 0, whole);
        if (!bare_shape) break;
        const auto with = prompt_at_end(q.rows, room_bytes[i] * uint64_t(std::max(1, c.committed)),
                                        rounds_kept[i].state.budgets);
        q.narrows_prompt = !with || narrower_prompt_passes(*with, *bare_shape, last);
        narrowed += q.narrows_prompt;
        if (!q.narrows_prompt) break;
      }
    }();

    bool alike = got.priced == want.priced && got.rows == want.rows && got.full_sessions == want.full_sessions &&
                 got.sessions == want.sessions && got.tokens == want.tokens && got.base.round == want.base.round &&
                 same_bits(got.base.ms, want.base.ms) && got.round_tokens == want.round_tokens &&
                 got.quotes.size() == want.quotes.size() &&
                 got.first_output_weight == want.first_output_weight;
    for (size_t i = 0; alike && i < want.quotes.size(); ++i) {
      const BoundPassWidthQuote &g = got.quotes[i], &w = want.quotes[i];
      alike = g.rows == w.rows && g.device_bytes == w.device_bytes && same_bits(g.token_ms, w.token_ms) &&
              g.narrows_prompt == w.narrows_prompt &&
              g.saved_ms.has_value() == w.saved_ms.has_value() &&
              same_bits(g.saved_ms.value_or(0.0), w.saved_ms.value_or(0.0)) &&
              same_bits(g.publish_ms, w.publish_ms) &&
              same_bits(g.extras.maps_ms, w.extras.maps_ms) &&
              same_bits(g.extras.unmaps_ms, w.extras.unmaps_ms) &&
              same_bits(g.extras.move_back_ms, w.extras.move_back_ms);
      saving += w.saved_ms.has_value();
      mapping += w.extras.maps_ms > 0.0;
    }
    flyx::test::check(alike, what + "as written out (" + std::to_string(got.rows) + " rows of " +
                                 std::to_string(got.quotes.size()) + " widths, " + std::to_string(want.rows) + " of " +
                                 std::to_string(want.quotes.size()) + " written out)");
    flyx::test::check(a.calls == b.calls && a.solves == b.solves &&
                          a.rig.planner.decode_layout_cache_misses() == b.rig.planner.decode_layout_cache_misses(),
                      what + "the sizes, batches, requests and timed solves asked for alike, in order");
    flyx::test::check(c.full == 0 || got.full_sessions == c.full,
                      what + std::to_string(got.full_sessions) + " full-context sessions");
    flyx::test::check(want.quotes.size() == c.widths, what + std::to_string(want.quotes.size()) + " widths priced");
    widths += int(want.quotes.size());
    rooms[c.what] = got.rows;
    chosen += want.rows > 0;
    timed += int(b.solves);
  }
  flyx::test::check(saving > 20 && saving < widths && mapping > 0 && chosen > 0 && timed > 60 && dearer > 0 &&
                        narrowed > 0,
                    "bound pass room: " + std::to_string(widths) + " widths, " + std::to_string(saving) +
                        " with a saving, " + std::to_string(mapping) + " that map more, " + std::to_string(chosen) +
                        " rooms chosen, " + std::to_string(timed) + " solves timed; at the end of the context " +
                        std::to_string(dearer) + " dearer, " + std::to_string(narrowed) + " that narrow a prompt");
  const int whole_time = rooms.at("a publish timed"),
            first_output = rooms.at("a publish timed, a first output that weighs 10");
  flyx::test::check(first_output > whole_time, "bound pass room: a first output that weighs 10 takes a room of " +
                                                   std::to_string(first_output) + " rows, whole time " +
                                                   std::to_string(whole_time));
}

// A session the bound decode layout was not walked for (another context: other K/V) joins it with its first short
// prompt: the layout walked for its objects with every weight where it is, one publish as the decode home of the round
// after the prompt, and the prompt runs on it.  The first session stays served (nothing it holds moved), neither
// session's later prompts or rounds publish, and where the walk does not fit the budget the prompt solves its own
// layout.
void test_new_session_joins_bound_decode_layout() {
  BoundDecodeRig rig;
  rig.allow_host_compute = true;
  // Session 1's batches, of 16,384 positions; the others' of 4,096.
  auto work = [&](uint64_t session, int64_t pos, int rows, bool decode) {
    WorkBatch w = rig.work(pos, rows, decode);
    w.max_ctx = session == 1 ? 16384 : 4096;
    w.session_id = session;
    return w;
  };
  UnifiedExecutionLoop loop1, loop2, loop3;
  rig.bind(loop1, 1, 16384);
  rig.bind(loop2, 2, 4096);
  rig.bind(loop3, 3, 4096);

  // Session 1's first prompt: its layout solved and published, then its decode home.
  CHECK(loop1.prepare_step(work(1, 0, 600, false)).ok);
  CHECK(loop1.prepare_step(work(1, 600, 1, true)).ok && rig.allocator.active_phase() == 1);
  const int publishes = rig.mock_bm.set_plan_calls;
  const auto weights = rig.allocator.active_weights();
  const std::vector<LayerResidency2D> layers = rig.allocator.active_layers();

  // Session 2 is not one the layout serves: without the round after its prompt it does not join.
  const WorkBatch prompt2 = work(2, 0, 40, false);
  const WorkBatch first2 = work(2, 40, 1, true);
  CHECK(!loop2.decode_layout_bound(prompt2) && loop2.decode_layout_published(prompt2));
  CHECK(!loop2.prompt_on_bound_decode(prompt2) && rig.mock_bm.set_plan_calls == publishes);
  // With it, one publish: its objects placed, no weight moved, session 1 still served.
  CHECK(loop2.prompt_on_bound_decode(prompt2, &first2));
  CHECK(rig.mock_bm.set_plan_calls == publishes + 1 && loop2.bound_layout_joins() == 1 &&
        loop2.prompt_join_ms() >= 0.0);
  CHECK(rig.allocator.active_phase() == 1 && rig.allocator.has_active_decode_session(1) &&
        rig.allocator.has_active_decode_session(2));
  CHECK(same_weight_layout(rig.allocator.active_weights(), weights) &&
        rig.allocator.active_layers().size() == layers.size());
  // Its rounds: the joined layout as their home, nothing published.
  const auto home = loop2.try_bound_decode_launch(first2);
  CHECK(home && home->ok && home->already_active);
  for (int i = 0; i < 4; ++i) {
    const PreparedExecution round = loop2.prepare_decode_launch(work(2, 41 + i, 1, true));
    CHECK(round.ok && round.already_active);
  }
  CHECK(rig.mock_bm.set_plan_calls == publishes + 1);

  // Each session's next short prompt runs on the layout with nothing published, whichever ran last.
  const WorkBatch first1 = work(1, 650, 1, true);
  CHECK(loop1.prompt_on_bound_decode(work(1, 610, 40, false), &first1) && loop1.prompt_join_ms() < 0.0);
  CHECK(loop1.try_bound_decode_launch(first1).value_or(PreparedExecution{}).already_active);
  const WorkBatch next2 = work(2, 85, 1, true);
  CHECK(loop2.prompt_on_bound_decode(work(2, 45, 40, false), &next2) && loop2.prompt_join_ms() < 0.0);
  CHECK(rig.mock_bm.set_plan_calls == publishes + 1 && loop2.bound_layout_joins() == 1);

  // A session whose walk does not fit the budget solves its own layout for its prompt.
  rig.device_bytes = 64ull << 20;
  const WorkBatch first3 = work(3, 40, 1, true);
  CHECK(!loop3.prompt_on_bound_decode(work(3, 0, 40, false), &first3));
  CHECK(rig.mock_bm.set_plan_calls == publishes + 1 && !rig.allocator.has_active_decode_session(3));
}

// The same after rounds that exchanged experts (flyx_backend_api::expert_cache_moves): the join learns them first and
// holds the experts the device holds, so that its publish moves none back.
void test_new_session_joins_exchanged_experts() {
  BoundDecodeRig rig;
  rig.allow_host_compute = true;
  rig.mock_api.expert_cache_moves = mock_expert_cache_moves;
  rig.mock_api.expert_cache_layers = mock_expert_cache_layers;
  rig.mock_bm.cache_layers = 3;
  rig.state = [](RuntimeStateSnapshot* st) { st->expert_cache = true; };
  UnifiedExecutionLoop loop1, loop2;
  rig.bind(loop1, 1, 16384);
  rig.bind(loop2, 2, 16384);
  CHECK(loop1.prepare_step(rig.work(0, 600, false)).ok);
  CHECK(loop1.prepare_step(rig.work(600, 1, true)).ok && rig.allocator.expert_cache_live());

  plan::KeySet held = rig.allocator.last_decode_resident_keys();
  for (int layer = 0; layer < 3 && rig.mock_bm.moves.empty(); ++layer) {
    std::optional<uint64_t> on, off;
    for (int g = 0; g < 8; ++g) {
      const uint64_t k = default_object_key(ObjectKind::expert_group, {OwnerKind::layer, layer}, g);
      (held.count(k) ? on : off) = k;
    }
    if (on && off) rig.mock_bm.moves = {{*on, *off}};
  }
  CHECK(rig.mock_bm.moves.size() == 1);
  if (rig.mock_bm.moves.empty()) return;
  held.erase(rig.mock_bm.moves[0].out_key);
  held.insert(rig.mock_bm.moves[0].in_key);

  WorkBatch prompt = rig.work(0, 40, false), first = rig.work(40, 1, true);
  prompt.session_id = first.session_id = 2;
  CHECK(loop2.prompt_on_bound_decode(prompt, &first) && loop2.bound_layout_joins() == 1);
  CHECK(rig.mock_bm.moves.empty());
  const plan::KeySet& now = rig.allocator.last_decode_resident_keys();
  for (int layer = 0; layer < 3; ++layer)
    for (int g = 0; g < 8; ++g) {
      const uint64_t k = default_object_key(ObjectKind::expert_group, {OwnerKind::layer, layer}, g);
      CHECK(now.count(k) == held.count(k));
    }
  CHECK(rig.allocator.has_active_decode_session(1) && rig.allocator.has_active_decode_session(2));
}

// A decode layout whose weights a prompt pass would read elsewhere than its rounds do takes no prompt: cold experts the
// CPU computes, dense layers streamed through the decode dense ring.  The prompt solves its own layout instead.  The
// allocator says which of them carries a ring (PlanAllocator::decode_ring: a reply's rounds one at a time until its
// first output), through the prompt's own layout too.
void test_prompt_off_decode_layouts_a_pass_cannot_read() {
  struct Case {
    const char* what;
    std::function<void(RuntimeStateSnapshot*)> state;
    bool cpu_experts;
    std::function<bool(const PlanAllocator&)> holds;  // the decode layout is of the case
    bool ring;                                         // its plan carries a decode dense ring
  };
  auto any_layer = [](const PlanAllocator& a, auto pred) {
    for (const auto& l : a.active_layers())
      if (l.physical_layer >= 0 && pred(l)) return true;
    return false;
  };
  const std::vector<Case> cases = {
      {"cold experts on the CPU", [](RuntimeStateSnapshot*) {}, true,
       [&](const PlanAllocator& a) { return any_layer(a, [](const LayerResidency2D& l) { return l.cold_on_cpu; }); },
       false},
      {"dense layers streamed",
       [](RuntimeStateSnapshot* st) {
         st->decode_streamed_weights = true;
         st->decode_stream_all = true;
       },
       false,
       [&](const PlanAllocator& a) {
         return any_layer(a, [](const LayerResidency2D& l) { return !l.dense_on_device; });
       },
       true},
  };
  for (const Case& c : cases) {
    BoundDecodeRig rig;
    rig.state = c.state;
    rig.allow_host_compute = true;
    rig.force_host_compute = c.cpu_experts;
    UnifiedExecutionLoop loop;
    rig.bind(loop);
    const std::string what = c.what;
    flyx::test::check(loop.prepare_step(rig.work(600, 1, true)).ok && rig.allocator.active_phase() == 1,
                      what + ": the decode layout bound");
    flyx::test::check(c.holds(rig.allocator), what + ": the decode layout is of the case");
    flyx::test::check(rig.allocator.decode_ring() == c.ring,
                      what + (c.ring ? ": its rounds run through a ring" : ": no ring"));
    flyx::test::check(
        !loop.prompt_on_bound_decode(rig.work(0, 40, false)) && !loop.prompt_on_bound_decode(rig.work(0, 8, false)),
        what + ": a short prompt solves its own layout");
    flyx::test::check(loop.prepare_step(rig.work(0, 40, false)).ok && rig.allocator.active_phase() == 0 &&
                          rig.allocator.decode_ring() == c.ring,
                      what + ": the prompt's own layout leaves the decode layout's ring as it was");
  }
}

// A decode layout that keeps experts in pageable host memory (no room to pin them) takes a short prompt where staging
// the groups its rows route to (plan::price_bound_pass_stage) costs less than the prompt's own layout with its two
// publishes, and where the stage the layout was priced with holds those groups: the pass stages them as the rounds do.
// Not where a publish costs nothing past its copies (every group routed, the pass's waits for its routers cost more
// than the copies it saves), and not where the stage was priced for rounds narrower than the prompt; the engine's
// bound_pass_rows (WorkBatch) prices it for the prompts the layout takes.
void test_prompt_on_pageable_decode_layout_priced() {
  struct Case {
    const char* what;
    double publish_ms;  // what a publish costs past its copies (PublishOverhead)
    int top_k;          // the work estimate's routed experts a row (0: unknown, every pageable group of a layer)
    int bound_rows;     // WorkBatch::bound_pass_rows
    bool on_bound;
  };
  const Case cases[] = {
      {"a publish costing a second, top_k unknown", 1000.0, 0, 0, true},
      {"a publish costing nothing past its copies", 0.0, 0, 0, false},
      {"the stage priced for rounds of one row", 1000.0, 1, 0, false},
      {"the stage priced for the engine's bound rows", 1000.0, 1, 8, true},
  };
  constexpr int kRows = 8;
  for (const Case& c : cases) {
    BoundDecodeRig rig;
    rig.pinned_bytes = 64ull << 20;  // no room to pin them: the rounds stage the ones they route to
    rig.bound_pass_rows = c.bound_rows;
    KeySet pageable;
    for (int l = 0; l < 3; ++l)
      for (int g = 0; g < 8; ++g)
        pageable.insert(scoped_object_key(ObjectKind::expert_group, {OwnerKind::layer, l}, g, ObjectScope::shared, 0));
    rig.allocator.seed_host_pageable_keys(pageable);
    rig.publish = PublishOverhead{c.publish_ms, 1};
    if (c.top_k > 0)
      rig.lctx.estimate_step_work = [k = c.top_k](const ResourceManifest&, int, int, int64_t) {
        StepWorkEstimate w;
        w.moe_top_k = k;
        return w;
      };
    UnifiedExecutionLoop loop;
    rig.bind(loop);
    const std::string what = c.what;
    flyx::test::check(loop.prepare_step(rig.work(600, 1, true)).ok && rig.allocator.active_phase() == 1,
                      what + ": the decode layout bound");
    int off_device = 0;
    for (const auto& l : rig.allocator.active_layers())
      if (l.physical_layer >= 0) off_device += l.total_experts - l.resident_experts;
    flyx::test::check(off_device > 0, what + ": the decode layout keeps experts off the device");
    const bool on = loop.prompt_on_bound_decode(rig.work(0, kRows, false));
    const BoundPassStagePrice& st = rig.planner.last_bound_pass_stage();
    flyx::test::check(on == c.on_bound, what + ": a prompt of " + std::to_string(kRows) + " rows " +
                                            (c.on_bound ? "runs on the bound layout" : "solves its own layout") +
                                            " (" + std::to_string(off_device) + " experts off the device)");
    if (on)
      flyx::test::check(st.layers > 0 && st.routed_bytes > 0.0 && st.routed_bytes <= double(st.all_bytes) &&
                            st.routed_ms < st.own_layout_ms,
                        what + ": priced on its routed groups (" + std::to_string(st.layers) + " layers, " +
                            std::to_string(st.routed_ms) + " ms against " + std::to_string(st.own_layout_ms) + ")");
  }
}

// A dense layer the decode reads in place from host memory: a prompt pass no wider than a round reads it so too, as its
// own layout would, and runs on the bound decode layout; a wider one would read it once per tile of rows where its own
// layout streams it, and solves its own layout.
void test_bound_prompt_wider_than_a_round_over_host_dense_solves() {
  BoundDecodeRig rig;
  rig.device_bytes = 128ull << 20;  // room for some of the dense layers alone
  UnifiedExecutionLoop loop;
  rig.bind(loop);
  CHECK(loop.prepare_step(rig.work(600, 1, true)).ok && rig.allocator.active_phase() == 1);
  bool dense_in_host = false;
  for (const auto& l : rig.allocator.active_layers()) dense_in_host |= l.physical_layer >= 0 && !l.dense_on_device;
  CHECK(dense_in_host);
  CHECK(loop.prompt_on_bound_decode(rig.work(0, FLYX_MAX_ROWS, false)));
  CHECK(!loop.prompt_on_bound_decode(rig.work(0, FLYX_MAX_ROWS + 1, false)));
}

// A decode layout kept for prompts' heat (keep_decode_layout) is rented: every round on it pays what it costs more than
// the layout of the heat as it now is, and once the rounds paid what moving costs, the next prompt solves its own
// layout and the decode layout of the heat after it (a ski rental across prompts).  With the decode expert cache on,
// the layers the layout gives it pay none (unified_planner_test's test_heat_gap_skips_expert_cache_layers); this
// rig's layout gives it no layer (none goes live), so the rent is the cache off's.
void test_kept_decode_layout_rent() {
  double rent_without_cache = 0.0;
  for (const bool cache : {false, true}) {
    BoundDecodeRig rig;
    rig.device_bytes = 1000ull << 20;  // about half the experts
    rig.state = [cache](RuntimeStateSnapshot* st) { st->expert_cache = cache; };
    UnifiedExecutionLoop loop;
    rig.bind(loop);
    const std::string what = cache ? "the expert cache on: " : "the cache off: ";
    flyx::test::check(loop.prepare_step(rig.work(0, 600, false)).ok && loop.prepare_step(rig.work(600, 1, true)).ok &&
                          rig.allocator.active_phase() == 1,
                      what + "the first prompt and its decode layout");
    // A prompt's routes move the heat to experts the layout leaves in host memory, layer by layer.
    bool moved = false;
    for (const auto& l : rig.allocator.active_layers()) {
      if (l.physical_layer < 0 || l.total_experts <= 0 || l.resident_experts >= l.total_experts) continue;
      std::vector<uint64_t> counts(size_t(l.total_experts), 1);
      std::vector<bool> resident(size_t(l.total_experts), false);
      for (int e : l.resident_expert_ids) resident[size_t(e)] = true;
      for (int e = 0; e < l.total_experts; ++e)
        if (!resident[size_t(e)]) counts[size_t(e)] = 400;
      moved |= rig.heat.observe_prompt(l.physical_layer, counts);
    }
    flyx::test::check(moved, what + "the heat moved");
    flyx::test::check(loop.prompt_on_bound_decode(rig.work(0, 40, false)), what + "a short prompt runs on the layout");
    const auto home = loop.try_bound_decode_launch(rig.work(40, 1, true));
    flyx::test::check(home && home->ok && home->already_active, what + "and its decode home keeps it");
    const KeptDecodeRent first = rig.planner.kept_decode_rent();
    if (cache)
      flyx::test::check(rig.allocator.expert_cache_live_layers().empty() && first.rate_ms == rent_without_cache,
                        what + "no layer the cache's: the cache off's rent (" + std::to_string(first.rate_ms) + " ms)");
    else
      rent_without_cache = first.rate_ms;
    flyx::test::check(first.rate_ms > 0.0 && first.swap_ms > 0.0 && first.rounds == 0,
                      what + "a round on the kept layout pays rent (" + std::to_string(first.rate_ms) + " ms of " +
                          std::to_string(first.swap_ms) + ")");
    const uint64_t due_at = uint64_t(std::ceil(first.swap_ms / first.rate_ms));
    flyx::test::check(due_at > 1 && due_at < 100000, what + "the rent reaches a move in " + std::to_string(due_at));
    const int publishes = rig.mock_bm.set_plan_calls;
    for (uint64_t i = 0; i + 1 < due_at; ++i) {
      const PreparedExecution round = loop.prepare_decode_launch(rig.work(41, 1, true));
      if (!round.ok || !round.already_active) break;
    }
    flyx::test::check(rig.planner.kept_decode_rent().rounds + 1 == due_at && !rig.planner.kept_decode_rent().due() &&
                          rig.mock_bm.set_plan_calls == publishes,
                      what + "the rounds before it run on the kept layout");
    flyx::test::check(loop.prompt_on_bound_decode(rig.work(0, 40, false)), what + "and a prompt still takes it");
    (void)loop.prepare_decode_launch(rig.work(41, 1, true));
    flyx::test::check(rig.planner.kept_decode_rent().due(), what + "one round more and the rent is due");
    flyx::test::check(!loop.prompt_on_bound_decode(rig.work(0, 40, false)), what + "the next prompt solves");
    // The normal path: the prompt's layout, then the decode layout of the heat, nothing kept past it.
    flyx::test::check(loop.prepare_step(rig.work(41, 40, false)).ok && loop.prepare_step(rig.work(81, 1, true)).ok &&
                          rig.allocator.active_phase() == 1 && rig.planner.kept_decode_rent().layout_hash == 0,
                      what + "the decode layout solved for the heat");
  }
}

// Solo and multi-session batched steady decode fast path: skips snapshot_state() and full re-plan on steady rounds
// when decode_state_epoch matches, and still invalidates cleanly on phase switch, bucket crossing, heat rebalance,
// speeds version bump, decode_state_epoch bump, planner cache clear, and multi-session layout eviction.
void test_solo_and_batched_steady_decode_skips_snapshot_state() {
  auto model = make_synthetic_model();
  HardwareSpeeds speeds = make_test_speeds();
  ExpertHeatTable heat;
  UnifiedPlanner planner;
  PlanAllocator allocator;
  MockBackendState mock_bm{};
  flyx_backend_api mock_api = flyx::test::make_mock_resource_api(mock_enter_prefill, mock_enter_decode);

  uint64_t state_epoch = 1;
  uint64_t snapshot_calls = 0;
  uint64_t device_bytes = 1900ull << 20;

  PublishOverhead publish;
  PromptTouchTable touch;
  auto make_ctx = [&]() {
    LoopContext lctx;
    lctx.api = &mock_api;
    lctx.publish_overhead = &publish;
    lctx.prompt_touch = &touch;
    lctx.bmodel = reinterpret_cast<flyx_bmodel*>(&mock_bm);
    lctx.model = &model;
    lctx.planner = &planner;
    lctx.allocator = &allocator;
    lctx.speeds = &speeds;
    lctx.expert_heat = &heat;
    lctx.model_name = "synthetic_moe";
    lctx.decode_state_epoch = [&]() { return state_epoch; };
    lctx.snapshot_state = [&](const WorkBatch&) {
      ++snapshot_calls;
      RuntimeStateSnapshot st;
      st.budgets.device_bytes = device_bytes;
      st.budgets.pinned_bytes = 4096ull << 20;
      st.budgets.ram_bytes = 8192ull << 20;
      st.decode_budgets = st.budgets;
      st.active_classes_mask = ~0u;
      st.allow_layer_by_layer = true;
      st.include_lent_in_arena = true;
      return st;
    };
    return lctx;
  };

  auto make_dec_work = [](uint64_t sid, int64_t pos) {
    WorkBatch w;
    w.rows = 1;
    w.pos_begin = pos;
    w.max_ctx = 16384;
    w.session_id = sid;
    w.is_decode_round = true;
    w.allow_host_compute = true;
    return w;
  };

  // --- 1. Solo decode steady-state fast path ---
  UnifiedExecutionLoop loop1;
  SessionBinding sb1;
  sb1.session_id = 1;
  sb1.context_cap = 16384;
  loop1.bind(make_ctx(), sb1);

  WorkBatch pf1 = make_dec_work(1, 0);
  pf1.is_decode_round = false;
  pf1.rows = 512;
  CHECK(loop1.prepare_step(pf1).ok);
  CHECK(mock_bm.set_plan_calls == 1 && allocator.active_phase() == 0);

  // Initial decode home publish (records steady_decode_).
  const PreparedStep home1 = loop1.prepare_step(make_dec_work(1, 512));
  CHECK(home1.ok && !home1.allocated.already_active && allocator.active_phase() == 1);
  CHECK(mock_bm.set_plan_calls == 2);

  // 10 steady solo decode rounds inside the same 4K bucket: 0 snapshot_state calls, 0 publishes!
  const uint64_t snaps_before_solo = snapshot_calls;
  const uint64_t borrowed_before_solo = loop1.borrowed_decode_launches();
  const uint64_t fast_before_solo = loop1.steady_fast_path_hits();
  for (int i = 0; i < 10; ++i) {
    const PreparedExecution exec = loop1.prepare_decode_launch(make_dec_work(1, 513 + i));
    CHECK(exec.ok && exec.already_active && exec.phase == 1);
  }
  CHECK(snapshot_calls == snaps_before_solo);
  CHECK(mock_bm.set_plan_calls == 2);
  CHECK(loop1.borrowed_decode_launches() == borrowed_before_solo + 10);
  CHECK(loop1.steady_fast_path_hits() == fast_before_solo + 10);

  // Bucket crossing triggers snapshot_state + replan.
  const uint64_t snaps_before_bucket = snapshot_calls;
  const PreparedExecution bucket_cross = loop1.prepare_decode_launch(make_dec_work(1, 4096));
  CHECK(bucket_cross.ok && snapshot_calls == snaps_before_bucket + 1);

  // Steady rounds inside the new bucket again skip snapshot_state.
  const uint64_t snaps_in_bucket2 = snapshot_calls;
  for (int i = 0; i < 5; ++i) {
    const PreparedExecution exec = loop1.prepare_decode_launch(make_dec_work(1, 4100 + i));
    CHECK(exec.ok && exec.already_active);
  }
  CHECK(snapshot_calls == snaps_in_bucket2);

  // Mid-decode heat rebalance (heat version bump) triggers snapshot_state + replan.
  const uint64_t snaps_before_heat = snapshot_calls;
  std::vector<uint64_t> counts(64, 0);
  counts[63] = 500;
  CHECK(heat.observe_active_decode(2, counts));
  CHECK(loop1.prepare_decode_launch(make_dec_work(1, 4105)).ok);
  CHECK(snapshot_calls == snaps_before_heat + 1);

  // Speeds version bump triggers snapshot_state.
  const uint64_t snaps_before_speeds = snapshot_calls;
  ++speeds.version;
  CHECK(loop1.prepare_decode_launch(make_dec_work(1, 4106)).ok);
  CHECK(snapshot_calls == snaps_before_speeds + 1);

  // decode_state_epoch bump triggers snapshot_state.
  const uint64_t snaps_before_epoch = snapshot_calls;
  ++state_epoch;
  CHECK(loop1.prepare_decode_launch(make_dec_work(1, 4107)).ok);
  CHECK(snapshot_calls == snaps_before_epoch + 1);

  // Phase switch (prefill -> decode) triggers snapshot_state and re-publish.
  const int calls_before_pf = mock_bm.set_plan_calls;
  CHECK(loop1.prepare_step(pf1).ok);
  CHECK(allocator.active_phase() == 0 && mock_bm.set_plan_calls == calls_before_pf + 1);
  const uint64_t snaps_before_return = snapshot_calls;
  const PreparedExecution returned = loop1.prepare_decode_launch(make_dec_work(1, 4108));
  CHECK(returned.ok && !returned.already_active && allocator.active_phase() == 1);
  CHECK(snapshot_calls == snaps_before_return + 1);
  CHECK(mock_bm.set_plan_calls == calls_before_pf + 2);

  // --- 2. Multi-session batched decode steady-state fast path (try_steady_decode_launch) ---
  UnifiedExecutionLoop loop2;
  SessionBinding sb2;
  sb2.session_id = 2;
  sb2.context_cap = 16384;
  loop2.bind(make_ctx(), sb2);

  // Bind session 2 at the same decode bucket as session 1 (4108) so both share identical phase=1 decode weights
  // and session 1 remains active in active_decode_keys_.
  const int calls_before_s2 = mock_bm.set_plan_calls;
  CHECK(loop2.prepare_step(make_dec_work(2, 4108)).ok);
  CHECK(mock_bm.set_plan_calls == calls_before_s2 + 1);
  CHECK(allocator.has_active_decode_session(1) && allocator.has_active_decode_session(2));

  // Batch round 1: session 1 sees allocator epoch changed by session 2's bind, verifies once against
  // active_decode_keys_ with 0 publishes, and refreshes its steady cache; session 2 hits steady cache immediately.
  const auto b1_s1 = loop1.try_steady_decode_launch(make_dec_work(1, 4108));
  const auto b1_s2 = loop2.try_steady_decode_launch(make_dec_work(2, 4108));
  CHECK(b1_s1 && b1_s1->ok && b1_s1->already_active);
  CHECK(b1_s2 && b1_s2->ok && b1_s2->already_active);
  CHECK(mock_bm.set_plan_calls == calls_before_s2 + 1);

  // Batch rounds 2..10: BOTH sessions skip snapshot_state() completely and do 0 backend publishes!
  const uint64_t snaps_before_batch = snapshot_calls;
  for (int r = 0; r < 9; ++r) {
    const auto r1 = loop1.try_steady_decode_launch(make_dec_work(1, 4109 + r));
    const auto r2 = loop2.try_steady_decode_launch(make_dec_work(2, 4109 + r));
    CHECK(r1 && r1->ok && r1->already_active);
    CHECK(r2 && r2->ok && r2->already_active);
  }
  CHECK(snapshot_calls == snaps_before_batch);
  CHECK(mock_bm.set_plan_calls == calls_before_s2 + 1);

  // Bucket crossing on session 2 returns nullopt (forces fallback to full ensure_decode_home).
  CHECK(!loop2.try_steady_decode_launch(make_dec_work(2, 8192)).has_value());

  // Publishing a different shared decode weight layout on session 2 evicts session 1 from active_decode_keys_,
  // so session 1's try_steady_decode_launch returns nullopt and forces full re-bind before batch launch.
  device_bytes = 1400ull << 20;
  ++state_epoch;
  CHECK(loop2.prepare_step(make_dec_work(2, 8192)).ok);
  CHECK(!allocator.has_active_decode_session(1) && allocator.has_active_decode_session(2));
  CHECK(!loop1.try_steady_decode_launch(make_dec_work(1, 4120)).has_value());

  // Phase switch to prefill causes both sessions' try_steady_decode_launch to return nullopt.
  CHECK(loop1.prepare_step(pf1).ok && allocator.active_phase() == 0);
  CHECK(!loop1.try_steady_decode_launch(make_dec_work(1, 4120)).has_value());
  CHECK(!loop2.try_steady_decode_launch(make_dec_work(2, 8195)).has_value());
}

}  // namespace

int main() {
  test_decode_bucket_transitions();
  test_scope_and_session_binding();
  test_plan_request_from_loop_context();
  test_2d_decode_layout_prioritizes_high_density_layers();
  test_unified_loop_prefill_to_steady_decode_no_horizon();
  test_feedback_queue_bounded_and_ewma();
  test_decode_drain_bounded_and_version_held();
  test_kv_indexer_auto_switch_and_hysteresis();
  test_object_level_compute_target_propagation();
  test_physics_ranker_and_online_compute_convergence();
  test_stay_home_minimal_trim_and_post_router_overlap();
  test_per_expert_obj_heat_ranking_and_online_adaptation();
  test_m0_tight_pinned_fast_fallback();
  test_m3_single_copy_3tier_decode_and_1m_hybrid_kv();
  test_p1_single_probe_audit();
  test_backend_facts_read_one_way();
  test_hbm_probe_unclipped_sized_against_free_memory();
  test_p1_exact_step_work_model_bf16_nvfp4_gqa_and_moe();
  test_a3_calibration_polluted_windows_fit_nothing();
  test_a3_calibration_clean_windows();
  test_a3_calibration_outliers_bounded();
  test_a3_calibration_version_and_price_revision();
  test_a3_decode_sampling_cadence();
  test_p2_cold_roofline_multistrategy_and_gate4();
  test_p2_unified_transition_and_huber_telemetry();
  test_uniform_expert_prefixes();
  test_p3_dp_knapsack_gather_cliff_polarization_and_shadow_price();
  test_p3_drafter_weights_dynamic_2d_offload();
  test_p4c_active_decode_heat_and_ski_rental();
  test_expert_heat_empirical_prior_and_james_stein();
  test_r4_move_in_flips_solver_optimum();
  test_r4_move_in_from_bound_layout_by_key();
  test_pageable_cliff_prefers_narrower_shape();
  test_r4_wide_cache_binds_position_session_and_source();
  test_shape_guards_budget_callback_refusals();
  test_shape_guards_cache_refuses_unavailable_shape();
  test_shape_guards_cache_key_prices_and_passes();
  test_shape_guards_budget_drift();
  test_shape_guards_steady_fast_path();
  test_r6_amortization_policy_keys_home_and_wide();
  test_r6_policy_flip_changes_home_choice();
  test_r6_home_key_reads_rates_through_version_band();
  test_expert_moves_learnt_before_a_solve();
  test_heat_check_procedure();
  test_solo_and_batched_steady_decode_skips_snapshot_state();
  test_prompt_on_bound_decode_keeps_layout();
  test_wide_prompt_on_bound_decode_within_its_room();
  test_new_session_joins_exchanged_experts();
  test_bound_pass_room_procedure();
  test_new_session_joins_bound_decode_layout();
  test_prompt_off_decode_layouts_a_pass_cannot_read();
  test_prompt_on_pageable_decode_layout_priced();
  test_bound_prompt_wider_than_a_round_over_host_dense_solves();
  test_kept_decode_layout_rent();
  return flyx::test::finish("unified_execution_loop_test");
}
