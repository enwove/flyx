// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for UnifiedExecutionLoop, UnifiedPlanner (2D offload without horizon), PlanAllocator,
// HardwareSpeeds + SpeedFeedbackQueue, and ObjectScope + BoundModelTree session binding.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "core/exec/execution_loop.h"
#include "core/exec/hardware_probe_registry.h"
#include "core/exec/plan_allocator.h"
#include "core/interfaces/hardware_metrics.h"
#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/steady_knapsack_dp.h"
#include "core/plan/step_work.h"
#include "core/plan/unified_planner.h"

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
    std::fprintf(stderr, "FAIL unified_execution_loop_test.cpp:%d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl(!!(expr), #expr, __LINE__)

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
      s.workspace_carry_bytes = uint64_t(c_rows) * 8192ull;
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

class SyntheticModel final : public Model {
 public:
  SyntheticModel() {
    desc_ = {};
    tree_.name = "synthetic_moe";
    tree_.kind = ModuleKind::model;
    ModuleNode reg;
    reg.name = "core_region";
    reg.kind = ModuleKind::region;
    tree_.children.push_back(std::move(reg));
  }
  const flyx_model_desc& desc() const override { return desc_; }
  int drafters() const override { return 0; }
  const char* drafter_name(int) const override { return "none"; }
  const char* drafter() const override { return "none"; }
  std::vector<int> draft_widths(int) const override { return {}; }
  int block_drafts(int) const override { return 0; }
  int trained_ctx() const override { return 32768; }
  bool kv_fp8_by_default() const override { return true; }
  std::vector<flyx_node> prefill_program() const override { return {}; }
  std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
  const ModuleNode* model_tree() const override { return &tree_; }
  ResourceManifest resource_manifest(const ManifestRequest& req) const override {
    return build_synthetic_moe_manifest(req);
  }
  GeneratedManifest generate_tree_manifest(const ManifestRequest& req, const ManifestGenOptions& = {},
                                           const TreePlacementSpec* = nullptr) const override {
    GeneratedManifest gm;
    gm.manifest = build_synthetic_moe_manifest(req);
    return gm;
  }

 private:
  flyx_model_desc desc_{};
  ModuleNode tree_;
};

HardwareSpeeds make_test_speeds() {
  HardwareSpeeds sp;
  sp.pcie_h2d_bytes_per_ms = 24.0 * 1e6;          // 24 GB/s
  sp.pcie_d2h_bytes_per_ms = 22.0 * 1e6;          // 22 GB/s
  sp.stage_bytes_per_ms = 14.0 * 1e6;             // 14 GB/s
  sp.decode_copy_bytes_per_ms = 20.0 * 1e6;       // 20 GB/s
  sp.host_read_bytes_per_ms = 18.0 * 1e6;         // 18 GB/s
  sp.cpu_cold_bytes_per_ms = 22.0 * 1e6;          // 22 GB/s (beats 18 GB/s PCIe host_read via CPU overlap)
  sp.gpu_hbm_bytes_per_ms = 600.0 * 1e6;          // 600 GB/s
  sp.gpu_compute_flops_per_ms = 200.0 * 1e9;      // 200 TFLOP/s
  sp.gpu_attn_flops_per_ms = 160.0 * 1e9;
  sp.gemm_anchors = {{1, 8.0e9}, {64, 80.0e9}, {512, 160.0e9}, {4096, 200.0e9}};
  return sp;
}

// Mock backend counting set_resource_plan invocations (verifies steady decode fast-path skips backend calls).
struct MockBackendState {
  int set_plan_calls = 0;
  int last_phase = -1;
};

int mock_set_resource_plan(flyx_bmodel* bm, const flyx_resource_plan* plan) {
  auto* st = reinterpret_cast<MockBackendState*>(bm);
  ++st->set_plan_calls;
  st->last_phase = plan ? int(plan->phase) : -1;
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

  SyntheticModel model;
  SessionBinding s1;
  s1.session_id = 42;
  s1.pos_begin = 65536;
  s1.context_cap = 131072;
  s1.kv_draft = true;
  const BoundModelTree bm = model.bind_session(s1);
  CHECK(bm.valid());
  CHECK(bm.resolve_key(ObjectKind::kv_exact, v0, 0) != kv_legacy);
  CHECK(bm.resolve_key(ObjectKind::dense_weights, l0, 0) == default_object_key(ObjectKind::dense_weights, l0, 0));
  const ManifestRequest mr = bm.make_request(32768, /*is_decode=*/false, ManifestOrder::layer_by_layer, 4096, 32768);
  CHECK(mr.pos_begin == 65536);
  CHECK(mr.context == 131072);
  CHECK(mr.session_id == 42);
  CHECK(mr.kv_draft);
}

void test_2d_steady_home_prioritizes_high_density_layers() {
  SyntheticModel model;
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

  const UnifiedPlan r_home = planner.solve_steady_layout(req, 8192);
  CHECK(r_home.ok);
  CHECK(r_home.is_steady_home);
  CHECK(r_home.phase == 1);
  CHECK(r_home.layers.size() == 7);  // embed + 5 visits + head
  // All dense layers resident (height axis kept whole for fast decode).
  for (size_t i = 1; i <= 5; ++i) CHECK(r_home.layers[i].dense_on_device);
  // Looped core visits (visits 0..3 -> layers 0,1) should hold MORE resident experts than coda visit 4 (layer 2).
  CHECK(r_home.layers[1].resident_experts > r_home.layers[5].resident_experts);
  CHECK(r_home.layers[1].resident_experts == 64);  // all 8 groups x 8 experts resident on high-density core!
  CHECK(r_home.layers[5].cold_on_cpu);             // cold coda experts assigned to host_compute!

  // Second call at ctx 7900 (same 8K bucket as 8192) hits home cache immediately.
  const UnifiedPlan r_home2 = planner.solve_steady_layout(req, 7900);
  CHECK(r_home2.ok);
  CHECK(r_home2.layout_hash == r_home.layout_hash);
  CHECK(planner.home_cache_hits() >= 1);
}

void test_unified_loop_prefill_to_steady_decode_no_horizon() {
  SyntheticModel model;
  HardwareSpeeds speeds = make_test_speeds();
  SpeedFeedbackQueue feedback_q;
  UnifiedPlanner planner;
  PlanAllocator allocator;

  MockBackendState mock_bm{};
  flyx_backend_api mock_api{};
  mock_api.abi_version = FLYX_BACKEND_ABI_VERSION;
  mock_api.struct_size = sizeof(flyx_backend_api);
  mock_api.set_resource_plan = mock_set_resource_plan;

  LoopContext lctx;
  lctx.api = &mock_api;
  lctx.bmodel = reinterpret_cast<flyx_bmodel*>(&mock_bm);
  lctx.model = &model;
  lctx.planner = &planner;
  lctx.allocator = &allocator;
  lctx.speeds = &speeds;
  lctx.feedback_queue = &feedback_q;
  lctx.model_name = "synthetic_moe";
  lctx.snapshot_state = [&](const WorkBatch&) {
    RuntimeStateSnapshot st;
    st.active_phase = allocator.active_phase();
    st.active_layout_hash = allocator.active_layout_hash();
    st.current_layers = allocator.active_layers();
    st.budgets.device_bytes = 1900ull << 20;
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

  // Run one unified while(!done) loop: 1 wide prefill pass (4096 rows) followed by 10 decode rounds!
  WorkBatch init;
  init.rows = 4096;
  init.pos_begin = 0;
  init.max_ctx = 16384;
  init.session_id = 7;
  init.is_decode_round = false;

  int prefill_steps = 0;
  int decode_steps = 0;
  int set_plans_after_first_decode = 0;
  std::string err;

  const bool ok = loop.run_while_not_done(
      init,
      [&](const PreparedStep& prep, const WorkBatch& w) -> StepExecutionResult {
        StepExecutionResult res;
        res.ok = prep.ok;
        if (!w.is_decode_round) {
          ++prefill_steps;
          CHECK(prep.plan.phase == 0);
          CHECK(prep.plan.exec_ms > 0.0);
          CHECK(prep.plan.move_home_ms >= 0.0);
          res.metrics.rows = w.rows;
          res.metrics.is_decode_round = false;
          res.metrics.total_flops = 1e12;
          res.metrics.total_weight_bytes = 1e9;
          res.metrics.compute_ms = 25.0;
          res.metrics.h2d_bytes = 512ull << 20;
          res.metrics.h2d_ms = 22.0;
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
          res.metrics.rows = 1;
          res.metrics.is_decode_round = true;
          res.metrics.total_weight_bytes = 256ull << 20;
          res.metrics.compute_ms = 5.0;
        }
        res.done = (decode_steps >= 10);
        return res;
      },
      [&](const StepExecutionResult& res, WorkBatch* w) -> bool {
        if (res.done) return false;
        w->pos_begin += w->rows;
        w->rows = 1;
        w->is_decode_round = true;
        return true;
      },
      &err);

  if (!ok) std::fprintf(stderr, "run_while_not_done error: %s\n", err.c_str());
  CHECK(ok);
  CHECK(prefill_steps == 1);
  CHECK(decode_steps == 10);
  CHECK(loop.steady_fast_path_hits() >= 9);
  CHECK(allocator.fast_path_skips() >= 9);
  CHECK(mock_bm.set_plan_calls == 2);  // exactly 1 prefill publish + 1 return-to-R_home publish!
  CHECK(feedback_q.pending() >= 1);    // async feedback queued without mutating speeds mid-decode!
  CHECK(feedback_q.drain_into(&speeds) >= 1);
  CHECK(speeds.online_samples >= 1);   // async feedback queue refined HardwareSpeeds for next request!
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
    const UnifiedPlan p = planner.solve_steady_layout(req, 2048);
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
    const UnifiedPlan p_auto = planner.solve_steady_layout(req_auto, 131072);
    const UnifiedPlan p_exact = planner.solve_steady_layout(req_exact, 131072);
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
    const UnifiedPlan p = planner.solve_steady_layout(req, 512);
    CHECK(p.ok);
    CHECK(p.kv_indexed);
  }

  // 4) Extreme VRAM limit where even kv_draft overflows VRAM (1M+ ctx): demotes kv_draft to host_read without OOM!
  {
    const auto req = make_req(/*active_ctx=*/524288, /*max_ctx=*/524288, /*dev_bytes=*/1200ull << 20, false, true);
    const UnifiedPlan p = planner.solve_steady_layout(req, 524288);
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
  const UnifiedPlan p_gpu = planner.solve_steady_layout(req_gpu, 1024);
  CHECK(p_gpu.ok);
  CHECK(p_gpu.host_compute_keys.empty());

  // Case B: Slower PCIe (24 GB/s) vs fast AVX-512 CPU (32 GB/s) -> auto promotes off-GPU expert_group to ComputeTarget::cpu.
  HardwareSpeeds sp_slow_pcie;
  const PlanRequest req_cpu = make_req(24.0, 32.0, /*allow_cpu=*/true, /*force_cpu=*/false, &sp_slow_pcie);
  const UnifiedPlan p_cpu = planner.solve_steady_layout(req_cpu, 1024);
  CHECK(p_cpu.ok);
  CHECK(!p_cpu.host_compute_keys.empty());
  CHECK(p_cpu.layout_hash != p_gpu.layout_hash);  // ComputeTarget flip must invalidate cached decode graph hash!

  // Case C: Explicit force_host_compute overrides fast PCIe and serializes FLYX_RES_COMPUTE_CPU into FlatResourcePlan.
  HardwareSpeeds sp_forced;
  const PlanRequest req_forced = make_req(58.0, 20.0, /*allow_cpu=*/true, /*force_cpu=*/true, &sp_forced);
  const UnifiedPlan p_forced = planner.solve_steady_layout(req_forced, 1024);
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
  // 1 R_home + 1 stay_home + 2 probes (r_lo/r_hi) + Top-2..3 exact verify + 1 winner rebuild <= 10 (vs 20+ brute force).
  CHECK(manifest_calls <= 12);

  // 2) First wide compute pass converges briskly (alpha=0.55) from an overstated heuristic seed toward real TFLOP/s,
  //    rescaling gemm_anchors & gpu_attn_flops_per_ms proportionally and bumping version on >= 15% drift.
  HardwareSpeeds cal = make_test_speeds();
  cal.gpu_compute_flops_per_ms = 200.0e9;
  cal.gpu_attn_flops_per_ms = 150.0e9;
  cal.version_anchor_compute = 200.0e9;
  const uint64_t v0 = cal.version;
  ExecutionMetrics m;
  m.rows = 8192;
  m.is_decode_round = false;
  m.compute_ms = 100.0;
  m.total_flops = 80.0e9 * 100.0;  // 80 TFLOP/s real vs 200 TFLOP/s heuristic seed
  CHECK(cal.ingest(m));
  CHECK(cal.online_wide_samples == 1);
  // 200 * 0.45 + 80 * 0.55 = 134 TFLOP/s (< 150 TFLOP/s, bumped version!)
  CHECK(cal.gpu_compute_flops_per_ms > 130.0e9 && cal.gpu_compute_flops_per_ms < 138.0e9);
  CHECK(cal.gpu_attn_flops_per_ms < 105.0e9);
  CHECK(cal.version == v0 + 1);
}

void test_stay_home_minimal_trim_and_post_router_overlap() {
  // 1) Short prefill (rows=16, e.g. Turn-2 continuation / Vision) when R_home fills nearly 100% of device_bytes:
  //    stay_home_cand trims only a small tail of lowest-priority resident weights to fit prefill workspace instead of
  //    evicting the entire model into wide streaming.
  {
    HardwareSpeeds speeds = make_test_speeds();
    UnifiedPlanner planner;
    auto build_m = [](const ManifestRequest& mr) { return build_synthetic_moe_manifest(mr); };

    // First solve R_home at 1600 MiB (fills device_bytes closely with resident dense + expert groups).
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
    const UnifiedPlan r_home = planner.solve_steady_layout(dec_req, 1024);
    CHECK(r_home.ok);
    int home_experts = 0;
    for (const auto& lr : r_home.layers) home_experts += lr.resident_experts;
    CHECK(home_experts > 0);

    // Now run a short 16-row continuation with device_bytes tightly equal to R_home's held peak so extra prefill
    // workspace forces stay_home_cand to minimally tail-trim rather than failing and evicting everything.
    PlanRequest pf_req = dec_req;
    pf_req.work.rows = 16;
    pf_req.work.pos_begin = 1024;
    pf_req.work.is_decode_round = false;
    pf_req.state.current_layers = r_home.layers;
    pf_req.state.home_budgets = dec_req.state.budgets;
    pf_req.state.budgets.device_bytes = r_home.held_peak_bytes;
    pf_req.state.max_prefill_rows = 4096;
    pf_req.state.min_shape_rows = 512;
    const UnifiedPlan pf = planner.plan(pf_req);
    CHECK(pf.ok);
    CHECK(pf.phase == 0);
    CHECK(pf.shape.order == ManifestOrder::pass_by_pass);
    int pf_experts = 0;
    for (const auto& lr : pf.layers) pf_experts += lr.resident_experts;
    // Retained >= 75% of R_home's resident experts (minimal tail-trim, not full eviction).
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
    const UnifiedPlan p = planner.solve_steady_layout(req, 1024);
    CHECK(p.ok);
    CHECK(p.host_compute_keys.empty());

    // Gate 4 invariance: speculative decode (rows=8, speculation=true) with the same PCIe 5.0 speeds must also keep
    // cold experts on gpu_host_read rather than flipping to CPU due to larger multi-row hot MoE overlap.
    PlanRequest spec_req = req;
    spec_req.work.rows = 8;
    spec_req.work.speculation = true;
    const UnifiedPlan ps = planner.solve_steady_layout(spec_req, 1024);
    CHECK(ps.ok);
    CHECK(ps.host_compute_keys.empty());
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

  // 2) UnifiedPlanner::solve_steady_layout with G=1 per-expert OBJs:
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

    const UnifiedPlan p1 = planner.solve_steady_layout(req, 128);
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
    const UnifiedPlan p_rebalance = planner.solve_steady_layout(req_rebalance, 128);
    CHECK(p_rebalance.ok);
    CHECK(!contains(p_rebalance.layers[1].resident_expert_ids, 0));
    CHECK(contains(p_rebalance.layers[1].host_expert_ids, 0));
    CHECK(contains(p_rebalance.layers[5].resident_expert_ids, 5));

    // Online prompt shift: prompt routes heavily to L2 expert 3 -> bumps heat version and promotes expert 3 to VRAM.
    const std::vector<uint64_t> l2_prompt = {10, 10, 10, 20000, 10, 10, 10, 10};
    CHECK(heat.observe_prompt(2, l2_prompt));
    const UnifiedPlan p2 = planner.solve_steady_layout(req, 128);
    CHECK(p2.ok);
    CHECK(!p2.cache_hit);
    CHECK(contains(p2.layers[5].resident_expert_ids, 3));
  }
}

void test_m0_tight_pinned_fast_fallback_and_session_resident_no_host() {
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
          st.workspace_carry_bytes = ws;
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
        st.workspace_carry_bytes = ws;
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
  // Mark head + all 4 dense layers as session_resident_no_host (192 MiB total, 0 host backing).
  req.state.session_resident_keys.insert(default_object_key(ObjectKind::head_weights, {OwnerKind::model, 0}, 0));
  for (int l = 0; l < 4; ++l) {
    req.state.session_resident_keys.insert(default_object_key(ObjectKind::dense_weights, {OwnerKind::layer, l}, 0));
  }
  // Half of experts (1024 MiB) fixed pinned, half (1024 MiB) fixed pageable (256 MiB/layer pageable).
  for (int l = 0; l < 4; ++l) {
    for (int e = 8; e < 16; ++e) {
      req.state.fixed_host_pageable_keys.insert(
          default_object_key(ObjectKind::expert_group, {OwnerKind::layer, l}, e));
    }
  }
  // Device VRAM fits 1800 MiB (so 1024 MiB pageable + 192 MiB session_resident + KV fit in decode, leaving ~512 MiB
  // of pinned experts on host_read); pinned budget is 1100 MiB (only 76 MiB above the 1024 MiB fixed pinned experts,
  // far below the >= 256 MiB staging ring needed to stream pageable experts!).
  req.state.budgets.device_bytes = 1800ull << 20;
  req.state.budgets.pinned_bytes = 1100ull << 20;
  req.state.budgets.ram_bytes = 4096ull << 20;
  req.state.home_budgets = req.state.budgets;

  // 1. Verify session_resident_keys stay Keep::resident in R_home with 0 host backing.
  const UnifiedPlan home = planner.solve_steady_layout(req, 16384);
  CHECK(home.ok);
  for (uint64_t k : req.state.session_resident_keys) {
    CHECK(home.resident_keys.count(k) == 1);
    CHECK(home.off_gpu_keys.count(k) == 0);
  }

  // 2. Verify tight-pinned 16K prefill @ 384K ctx solves rapidly (< 50 ms even in debug/slow CI) while keeping
  //    all session_resident_keys resident with zero host backing and staying strictly within pinned_bytes (via
  //    M3 single-copy resident pageable experts + pageable KV or fast stay_home fallback).
  const auto t0 = std::chrono::steady_clock::now();
  const UnifiedPlan pf = planner.plan(req);
  const double plan_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  CHECK(pf.ok);
  CHECK(pf.shape.order == ManifestOrder::pass_by_pass || pf.shape.order == ManifestOrder::layer_by_layer);
  CHECK(pf.shape.pass_rows <= 16384);
  CHECK(plan_ms < 50.0);
  for (uint64_t k : req.state.session_resident_keys) {
    CHECK(pf.resident_keys.count(k) == 1);
  }
  // Host pinned peak must stay within pinned_bytes (session_resident weights add 0 host pinned bytes!).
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
  req.work.kv_fp8 = true;
  req.work.kv_draft = true;
  req.work.is_decode_round = true;
  req.work.expert_group_size = 1;
  req.state.active_classes_mask = ~0u;
  req.state.budgets.device_bytes = 2800ull << 20;
  req.state.budgets.pinned_bytes = 1600ull << 20;
  req.state.budgets.ram_bytes = 8192ull << 20;
  req.state.home_budgets = req.state.budgets;

  const UnifiedPlan home = planner.solve_steady_layout(req, 1048576);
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
  int event_ovh_calls = 0;
};

MockProbeBackendState* g_mock_probe = nullptr;

int mock_probe_dev(flyx_device_info* out) {
  std::memset(out, 0, sizeof(*out));
  std::snprintf(out->name, sizeof(out->name), "MockGPU-RTX5070Ti");
  out->sm_major = 12;
  out->sm_minor = 0;
  out->sm_count = 70;
  out->mem_total = 16ull << 30;
  out->mem_free = 15ull << 30;
  return 0;
}

int mock_startup_pcie(int direction, int /*pinned*/, uint64_t /*bytes*/, int /*reps*/,
                      flyx_startup_point_result* out) {
  if (!g_mock_probe || direction < 0 || direction > 2 || !out) return -1;
  g_mock_probe->pcie_calls[direction]++;
  *out = {};
  out->ok = 1;
  if (direction == 0) out->min_ms = 0.64;       // 32 MiB / 0.64 ms = 52.4288 GB/s
  else if (direction == 1) out->min_ms = 0.70;  // 32 MiB / 0.70 ms = 47.9349 GB/s
  else out->min_ms = 0.16;                      // 2 * 64 MiB / 0.16 ms = 838.8608 GB/s
  out->max_ms = out->min_ms;
  out->sample_count = 3;
  return 0;
}

void* mock_host_alloc(size_t bytes) {
  if (g_mock_probe) g_mock_probe->host_alloc_calls++;
  return std::malloc(bytes);
}

void mock_host_free(void* p) {
  if (g_mock_probe) g_mock_probe->host_free_calls++;
  std::free(p);
}

int mock_plan_facts(flyx_bmodel* /*m*/, flyx_plan_facts* out) {
  if (!g_mock_probe || !out) return -1;
  g_mock_probe->plan_facts_calls++;
  *out = {};
  out->link = 52.0e9;
  out->link_mapped = 53.0e9;
  out->host_read_measured = 51.0e9;
  out->rounds = 1;                // Active rounds mode = 1 (q8), NOT 0 (vec)!
  out->hybrid_dot[0] = 90.0e9;    // Unrelated vec kernel — MUST NOT be picked via std::max!
  out->hybrid_dot[1] = 28.0e9;    // Active q8 kernel — MUST be picked!
  out->cpu_cold_flops[0] = 500.0e9;
  out->cpu_cold_flops[1] = 140.0e9;
  out->gather_overhead_ms = 0.057;
  out->gather_save_per_cold_ms = 0.012;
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
  out->sample_count = 5;
  return 0;
}

void test_p1_hardware_metric_registry_and_single_probe_audit() {
  // 1. Registry completeness & zero-orphan audit: every MetricId appears at its enum index with non-empty metadata.
  CHECK(kHardwareMetricCount == size_t(MetricId::kCount));
  for (size_t i = 0; i < kHardwareMetricCount; ++i) {
    const MetricSpec& s = kHardwareMetricSpecs[i];
    CHECK(size_t(s.id) == i);
    CHECK(s.name != nullptr && s.name[0] != '\0');
    CHECK(s.unit != nullptr && s.unit[0] != '\0');
    CHECK(s.probe_group != nullptr && s.probe_group[0] != '\0');
    CHECK(s.consumers != kConsumerNone);
  }

  // 2. Single-probe execution + active-rounds selection (P2) + real D2D HBM measurement (P3) + v2 disk cache.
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

  HardwareProbeRegistry reg;
  HardwareProbeRequest req{};
  req.api = &api;
  req.bmodel = reinterpret_cast<flyx_bmodel*>(uintptr_t(0x1));  // non-null sentinel for mock_plan_facts
  req.cache_dir = tmp_dir.string();

  HardwareSpeeds sp1{};
  HardwareProbeAudit audit1{};
  CHECK(reg.populate(req, &sp1, &audit1));
  CHECK(!audit1.cache_hit);
  CHECK(st.pcie_calls[0] == 1);
  CHECK(st.pcie_calls[1] == 1);
  CHECK(st.pcie_calls[2] == 1);
  CHECK(st.host_alloc_calls == 2);  // 1T stage + MT copy-back, each once
  CHECK(st.host_free_calls == 2);
  CHECK(st.plan_facts_calls == 1);
  CHECK(st.event_ovh_calls == 1);

  // P3: real D2D HBM rate = 2 * 64 MiB / 0.16 ms = 838.8608e6 B/ms (NOT hardcoded 600e6!).
  const double expected_hbm = 2.0 * double(64ull << 20) / 0.16;
  CHECK(std::fabs(sp1.gpu_hbm_bytes_per_ms - expected_hbm) < 1.0);
  // P2: active rounds=1 selected (28 GB/s, 140 GFLOP/s), NOT std::max across rounds=0 (90 GB/s, 500 GFLOP/s)!
  CHECK(std::fabs(sp1.cpu_cold_bytes_per_ms - 28.0e6) < 1.0);
  CHECK(std::fabs(sp1.cpu_cold_flops_per_ms - 140.0e6) < 1.0);
  CHECK(!sp1.cpu_cold_bit_exact_with_gpu);  // rounds=1 (q8): ggml AVX CPU != GPU dp4a warp order (Gate 4)
  CHECK(std::fabs(sp1.pcie_mapped_bytes_per_ms - 53.0e6) < 1.0);
  CHECK(std::fabs(sp1.host_read_bytes_per_ms - 51.0e6) < 1.0);
  CHECK(std::fabs(sp1.gather_overhead_ms - 0.057) < 1e-6);
  CHECK(std::fabs(sp1.gather_save_per_cold_ms - 0.012) < 1e-6);
  CHECK(sp1.ddr_contention_curve.size() == 2);
  CHECK(std::fabs(sp1.gpu_launch_overhead_ms - 0.008) < 1e-6);
  CHECK(sp1.kv_index_scan_overhead_ms >= 0.05);

  // Verify query_metric(MetricId) covers every scalar metric consistently.
  CHECK(std::fabs(sp1.query_metric(MetricId::kGpuHbmBpms) - expected_hbm) < 1.0);
  CHECK(std::fabs(sp1.query_metric(MetricId::kCpuColdBwBpms) - 28.0e6) < 1.0);
  CHECK(std::fabs(sp1.query_metric(MetricId::kCpuColdFlopsPms) - 140.0e6) < 1.0);
  CHECK(std::fabs(sp1.query_metric(MetricId::kPcieMappedReadBpms) - 53.0e6) < 1.0);
  CHECK(sp1.query_metric(MetricId::kDdrContentionCurve) == 2.0);

  // 3. Second populate must hit hw_profile_v2 disk cache with ZERO extra PCIe/HBM/CPU staging micro-benches!
  HardwareSpeeds sp2{};
  HardwareProbeAudit audit2{};
  CHECK(reg.populate(req, &sp2, &audit2));
  CHECK(audit2.cache_hit);
  CHECK(st.pcie_calls[0] == 1);
  CHECK(st.pcie_calls[1] == 1);
  CHECK(st.pcie_calls[2] == 1);
  CHECK(st.host_alloc_calls == 2);
  CHECK(std::fabs(sp2.gpu_hbm_bytes_per_ms - sp1.gpu_hbm_bytes_per_ms) < 1.0);
  CHECK(std::fabs(sp2.pcie_h2d_bytes_per_ms - sp1.pcie_h2d_bytes_per_ms) < 1.0);
  CHECK(std::fabs(sp2.stage_bytes_per_ms - sp1.stage_bytes_per_ms) < 1.0);
  CHECK(std::fabs(sp2.decode_copy_bytes_per_ms - sp1.decode_copy_bytes_per_ms) < 1.0);

  g_mock_probe = nullptr;
  std::filesystem::remove_all(tmp_dir, ec);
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
    return ExactStepWorkModel::from_desc(d, prog, kv_fp8);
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

  // 3. FP8 KV halves KV read bytes while keeping SDPA FLOPs identical.
  const StepWorkEstimate w_full_fp8 = m_nvfp4_fp8kv->estimate_step(man, 2, /*rows=*/1, /*ctx_pos=*/16384);
  CHECK(std::fabs(w_full_fp8.attn_flops - w_full.attn_flops) < 1.0);
  CHECK(std::fabs(w_full_fp8.kv_read_bytes * 2.0 - w_full.kv_read_bytes) < 1.0);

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

  // 6. active_decode_weight_bytes grows monotonically with speculative batch width R on MoE models.
  const double b_r1 = m_nvfp4_fp8kv->active_decode_weight_bytes(1);
  const double b_r8 = m_nvfp4_fp8kv->active_decode_weight_bytes(8);
  CHECK(b_r1 > 0.0 && b_r8 > b_r1 * 2.0);
}

void test_p2_cold_roofline_multistrategy_and_gate4() {
  // 1. PCIe 5.0 machine (RTX 5070 Ti): mapped 55 GB/s, CPU BW 67 GB/s, CPU compute 224 GFLOP/s.
  //    Even with bit-exact CPU enabled, CPU compute ceiling + handoff floor loses to GPU mapped at both R=1 and R=8!
  HardwareSpeeds pcie5{};
  pcie5.pcie_h2d_bytes_per_ms = 54.0e6;
  pcie5.pcie_mapped_bytes_per_ms = 55.0e6;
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
  pcie3.pcie_mapped_bytes_per_ms = 11.0e6;
  pcie3.host_read_bytes_per_ms = 11.0e6;
  pcie3.cpu_cold_bytes_per_ms = 50.0e6;
  pcie3.gather_overhead_ms = 0.0;
  pcie3.ddr_contention_curve = {{0, 11.0e6, 0.0}, {8, 9.0e6, 44.0e6}};

  const ColdMoeCost r1_p3 =
      pcie3.price_cold_moe_ms(1, 0.03, 5.4e6, 18.88e6, 2.0, 8192, /*allow_cpu=*/true);
  CHECK(r1_p3.best == ColdStrategy::cpu_overlap || r1_p3.best == ColdStrategy::hybrid_split);
  CHECK(r1_p3.cpu_overlap_ms < r1_p3.gpu_mapped_ms * 0.5);
  CHECK(std::isfinite(r1_p3.hybrid_split_ms) && r1_p3.hybrid_cpu_share > 0.0 && r1_p3.hybrid_cpu_share < 1.0);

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
  gather_sp.pcie_mapped_bytes_per_ms = 32.0e6;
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

void test_p3_dp_knapsack_gather_cliff_polarization_and_shadow_price() {
  // 1. Non-convex Gather cliff polarization:
  //    2 identical MoE layers (16 experts x 16 MiB = 256 MiB each, uniform routing) under 256 MiB budget.
  //    With Gather fixed overhead (0.25 ms) beating slow mapped read (18 GB/s) when cold experts are present,
  //    splitting 8+8 pays the Gather cliff on BOTH layers, whereas polarizing 16+0 eliminates one cliff completely!
  HardwareSpeeds sp{};
  sp.pcie_h2d_bytes_per_ms = 54.0e6;
  sp.pcie_mapped_bytes_per_ms = 18.0e6;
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
  req_fit.state.home_budgets = req_fit.state.budgets;
  const UnifiedPlan p_fit = planner.solve_steady_layout(req_fit, 512);
  CHECK(p_fit.ok);
  CHECK(p_fit.walk_plan.keep[0] == Keep::resident);  // dense0 resident
  CHECK(p_fit.walk_plan.keep[1] == Keep::resident);  // drafter_weights promoted by DP!

  // 2. Ultra-tight VRAM (200 MiB < 128 + 256): old hardcoded drafter_weights->resident failed or starved dense;
  //    dynamic DP keeps higher-density looped dense0 resident and demotes drafter_weights to Keep::host_read!
  PlanRequest req_tight = req_fit;
  req_tight.state.budgets = {200ull << 20, 4096ull << 20, 8192ull << 20};
  req_tight.state.home_budgets = req_tight.state.budgets;
  const UnifiedPlan p_tight = planner.solve_steady_layout(req_tight, 512);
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

  // 2. Competitive 2-Ski-Rental evaluator + zero home_cache_ pollution on read-only preview solves.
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

  // Initial R_home under prompt heat (experts 0..7 resident).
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
  req_cur.state.home_budgets = req_cur.state.budgets;
  const UnifiedPlan cur_plan = planner.solve_steady_layout(req_cur, 256, /*use_cache=*/true);
  CHECK(cur_plan.ok);
  const uint64_t misses_before = planner.home_cache_misses();

  // Preview heat shifts strongly to experts 8..15; read-only solve (use_cache=false) must NOT pollute home_cache_!
  ExpertHeatTable preview = heat_prompt;
  CHECK(preview.observe_active_decode(0, active_delta));
  PlanRequest req_prev = req_cur;
  req_prev.expert_heat = &preview;
  const UnifiedPlan cand_plan = planner.solve_steady_layout(req_prev, 256, /*use_cache=*/false);
  CHECK(cand_plan.ok);
  CHECK(planner.home_cache_misses() == misses_before);  // zero cache mutation!

  ManifestRequest mr;
  mr.phase = ManifestPhase::decode;
  mr.rows = 4;
  mr.pass_rows = 4;
  mr.round_rows = 4;
  mr.context = 4096;
  const ResourceManifest manifest = build_moe(mr);
  const std::unordered_set<uint64_t> no_pg;

  // Too early (elapsed=1 round): Ski-Rental declines until rent paid >= swap_cost_ms.
  const RebalanceEval ev_early = evaluate_mid_decode_rebalance(
      cur_plan.layers, cand_plan, manifest, preview, sp, no_pg, 4, 256, nullptr, /*elapsed=*/1.0, /*rem=*/200.0);
  CHECK(ev_early.added_experts == 8 && ev_early.evicted_experts == 8);
  CHECK(ev_early.new_hit_rate > ev_early.cur_hit_rate + 0.30);
  CHECK(ev_early.saving_per_round_ms > 0.5);
  CHECK(!ev_early.worth_swapping);

  // Near max_tokens (rem=2 rounds): Ski-Rental declines (cannot amortize 1.5x swap cost).
  const RebalanceEval ev_late = evaluate_mid_decode_rebalance(
      cur_plan.layers, cand_plan, manifest, preview, sp, no_pg, 4, 256, nullptr, /*elapsed=*/200.0, /*rem=*/2.0);
  CHECK(!ev_late.worth_swapping);

  // Rent paid + plenty of remaining rounds: Ski-Rental approves!
  const RebalanceEval ev_go = evaluate_mid_decode_rebalance(
      cur_plan.layers, cand_plan, manifest, preview, sp, no_pg, 4, 256, nullptr, /*elapsed=*/100.0, /*rem=*/200.0);
  CHECK(ev_go.worth_swapping);
}

}  // namespace

int main() {
  test_scope_and_session_binding();
  test_2d_steady_home_prioritizes_high_density_layers();
  test_unified_loop_prefill_to_steady_decode_no_horizon();
  test_feedback_queue_bounded_and_ewma();
  test_kv_indexer_auto_switch_and_hysteresis();
  test_object_level_compute_target_propagation();
  test_physics_ranker_and_online_compute_convergence();
  test_stay_home_minimal_trim_and_post_router_overlap();
  test_per_expert_obj_heat_ranking_and_online_adaptation();
  test_m0_tight_pinned_fast_fallback_and_session_resident_no_host();
  test_m3_single_copy_3tier_decode_and_1m_hybrid_kv();
  test_p1_hardware_metric_registry_and_single_probe_audit();
  test_p1_exact_step_work_model_bf16_nvfp4_gqa_and_moe();
  test_p2_cold_roofline_multistrategy_and_gate4();
  test_p2_unified_transition_and_huber_telemetry();
  test_p3_dp_knapsack_gather_cliff_polarization_and_shadow_price();
  test_p3_drafter_weights_dynamic_2d_offload();
  test_p4c_active_decode_heat_and_ski_rental();
  if (g_fails > 0) {
    std::fprintf(stderr, "unified_execution_loop_test: FAILED (%d/%d checks)\n", g_fails, g_checks);
    return 1;
  }
  std::printf("unified_execution_loop_test: PASSED (%d checks)\n", g_checks);
  return 0;
}
