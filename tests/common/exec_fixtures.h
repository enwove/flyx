// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared pure-CPU test fixtures for core/exec and core/plan tests: stub Model, tiny 1-layer MoE manifest builder,
// solved-plan walk attachment, default HardwareSpeeds, BudgetProbe, and mock resource-API wiring.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/plan_allocator.h"
#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"

namespace flyx::test {

// Minimal Model stub backed by a manifest builder callback, with an optional ModelTree root (and optional region).
class StubModel final : public interfaces::Model {
 public:
  using ManifestFn = std::function<interfaces::ResourceManifest(const interfaces::ManifestRequest&)>;

  StubModel(ManifestFn build, std::string tree_name = "stub", bool with_tree = true, bool with_region = false,
            int trained_context = 32768)
      : build_(std::move(build)), with_tree_(with_tree), trained_ctx_(trained_context) {
    tree_.name = std::move(tree_name);
    tree_.kind = interfaces::ModuleKind::model;
    if (with_region) {
      interfaces::ModuleNode reg;
      reg.name = "core_region";
      reg.kind = interfaces::ModuleKind::region;
      tree_.children.push_back(std::move(reg));
    }
  }

  const flyx_model_desc& desc() const override { return desc_; }
  int drafters() const override { return 0; }
  const char* drafter_name(int) const override { return "none"; }
  const char* drafter() const override { return "none"; }
  std::vector<int> draft_widths(int) const override { return {}; }
  int block_drafts(int) const override { return 0; }
  int trained_ctx() const override { return trained_ctx_; }
  bool kv_fp8_by_default() const override { return true; }
  std::vector<flyx_node> prefill_program() const override { return {}; }
  std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
  const interfaces::ModuleNode* model_tree() const override { return with_tree_ ? &tree_ : nullptr; }
  interfaces::ResourceManifest resource_manifest(const interfaces::ManifestRequest& req) const override {
    return build_(req);
  }
  interfaces::GeneratedManifest generate_tree_manifest(
      const interfaces::ManifestRequest& req, const interfaces::ManifestGenOptions& = {}) const override {
    interfaces::GeneratedManifest gm;
    gm.manifest = build_(req);
    return gm;
  }

 private:
  ManifestFn build_;
  bool with_tree_ = true;
  int trained_ctx_ = 32768;
  flyx_model_desc desc_{};
  interfaces::ModuleNode tree_;
};

// Standard synthetic HardwareSpeeds shared across planner/loop unit tests.
inline plan::HardwareSpeeds default_test_speeds(bool with_cpu_cold = false) {
  plan::HardwareSpeeds sp;
  sp.pcie_h2d_bytes_per_ms = 24.0 * 1e6;
  sp.pcie_d2h_bytes_per_ms = 22.0 * 1e6;
  sp.stage_bytes_per_ms = 14.0 * 1e6;
  sp.decode_copy_bytes_per_ms = 20.0 * 1e6;
  sp.host_read_bytes_per_ms = 18.0 * 1e6;
  sp.gpu_hbm_bytes_per_ms = 600.0 * 1e6;
  sp.gpu_compute_flops_per_ms = 200.0 * 1e9;
  sp.gpu_attn_flops_per_ms = 160.0 * 1e9;
  sp.gemm_anchors = {{1, 8.0e9}, {64, 80.0e9}, {512, 160.0e9}, {4096, 200.0e9}};
  if (with_cpu_cold) {
    sp.cpu_cold_bytes_per_ms = 22.0 * 1e6;
    sp.cpu_cold_bit_exact_with_gpu = true;
    sp.cold_layer_caps.assign(3, FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_CPU_EXACT |
                                     FLYX_COLD_CAP_GPU_MAPPED);
  }
  return sp;
}

inline constexpr int kTinyMoeExperts = 4;

struct TinyMoeIds {
  int embed = -1, dense = -1, head = -1, kv = -1, rows = -1;
  int exp[kTinyMoeExperts] = {-1, -1, -1, -1};
};

// One layer (dense + 4 experts), embed/head, one visit's K/V and row results.
inline interfaces::ResourceManifest build_tiny_moe_manifest(const interfaces::ManifestRequest& req,
                                                            TinyMoeIds* ids_out = nullptr,
                                                            bool session_scoped_experts = false,
                                                            bool set_session_id = false) {
  using namespace interfaces;
  constexpr uint64_t kMiB = 1ull << 20;
  ResourceManifest m;
  m.visits = 1;
  const int rows = std::max(req.rows, 1);
  const int64_t ctx = std::max<int64_t>(req.context, req.pos_begin + rows);
  auto add = [&](const char* name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.part = part;
    if (set_session_id) {
      o.scope = default_object_scope(kind);
      o.session_id = o.scope == ObjectScope::session ? req.session_id : 0;
    }
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact;
    if (kind == ObjectKind::expert_group) {
      o.expert_first = uint32_t(part);
      o.expert_count = 1;
    }
    return m.add_object(std::move(o));
  };
  TinyMoeIds ids;
  ids.embed = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 4 * kMiB);
  ids.dense = add("L0.dense", ObjectKind::dense_weights, {OwnerKind::layer, 0}, 4 * kMiB);
  for (int e = 0; e < kTinyMoeExperts; ++e) {
    ids.exp[e] = add("L0.exp", ObjectKind::expert_group, {OwnerKind::layer, 0}, 8 * kMiB, e);
    if (session_scoped_experts) m.objects[size_t(ids.exp[e])].scope = ObjectScope::session;
  }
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
    for (int e = 0; e < kTinyMoeExperts; ++e) s.uses.push_back(StepUse{ids.exp[e], 0, 8 * kMiB, Access::read});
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
  if (ids_out) *ids_out = ids;
  return m;
}

// The manifest request PlanAllocator builds for a plan of `phase` and pass `rows` at position 0 (no bound model).
inline interfaces::ManifestRequest solved_manifest_request(int phase, int rows, int64_t ctx) {
  interfaces::ManifestRequest mr;
  mr.phase = phase == 1 ? interfaces::ManifestPhase::decode : interfaces::ManifestPhase::prefill;
  mr.rows = phase == 1 ? 1 : rows;
  mr.pass_rows = mr.rows;
  mr.round_rows = 1;
  mr.context = ctx;
  return mr;
}

inline plan::WalkOptions contract_options(int phase) {
  plan::PassWalkContract c;
  c.phase = phase;
  return plan::pass_walk_options(c);
}

// Attaches a solved manifest, request, contract walk result, and key sets to `p` (mirrors UnifiedPlanner output).
inline void attach_solved_plan(plan::UnifiedPlan* p, const interfaces::ResourceManifest& m,
                               const interfaces::ManifestRequest& mr) {
  p->manifest = std::make_shared<interfaces::ResourceManifest>(m);
  p->manifest_req = mr;
  const plan::WalkOptions o = contract_options(p->phase);
  p->walk_result = plan::walk(m, p->walk_plan, o);
  p->walk_arena_mask = o.stream_arena_kind_mask;
  p->walk_include_lent = o.include_lent_in_arena;
  p->walk_granule_bytes = o.held_granule_bytes;
  p->resident_keys.clear();
  p->host_read_keys.clear();
  p->host_compute_keys.clear();
  p->off_gpu_keys.clear();
  for (const auto& obj : m.objects) {
    const size_t id = size_t(obj.id);
    const plan::Keep k = p->walk_plan.keep[id];
    if (k == plan::Keep::resident) p->resident_keys.insert(obj.key);
    if (k == plan::Keep::host_read) {
      p->host_read_keys.insert(obj.key);
      if (id < p->walk_plan.compute_target.size() && p->walk_plan.compute_target[id] == FLYX_RES_COMPUTE_CPU)
        p->host_compute_keys.insert(obj.key);
    }
    if (k == plan::Keep::host_read || k == plan::Keep::streamed) p->off_gpu_keys.insert(obj.key);
  }
}

// Live-budget query probe counting calls and capturing the last requested shape.
struct BudgetProbe {
  int queries = 0;
  std::optional<plan::PrefillBudgets> answer;
  plan::HandPlanShape last{};
  plan::BudgetForShapeQueryFn fn() {
    return [this](const plan::HandPlanShape& s) {
      ++queries;
      last = s;
      return answer;
    };
  }
};

inline plan::PrefillBudgets device_budget(uint64_t bytes) {
  plan::PrefillBudgets b;
  b.device_bytes = bytes;
  return b;
}

inline int noop_reserve_resources(flyx_bmodel*, const flyx_res_layout*) { return 0; }
inline int noop_place_weights(flyx_bmodel*, const flyx_res_layout*) { return 0; }
inline int noop_clear_resources(flyx_bmodel*) { return 0; }

inline flyx_backend_api make_mock_resource_api(int (*enter_prefill)(flyx_bmodel*, const flyx_res_pass_plan*),
                                               int (*enter_decode)(flyx_bmodel*, const flyx_res_pass_plan*),
                                               const char* (*last_error)() = nullptr) {
  flyx_backend_api api{};
  api.abi_version = FLYX_BACKEND_ABI_VERSION;
  api.struct_size = sizeof(flyx_backend_api);
  api.reserve_resources = noop_reserve_resources;
  api.place_weights = noop_place_weights;
  api.enter_prefill = enter_prefill;
  api.enter_decode = enter_decode;
  api.clear_resources = noop_clear_resources;
  api.last_error = last_error;
  return api;
}

}  // namespace flyx::test
