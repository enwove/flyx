// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU unit tests for HostTierAllocator (Class 1) and DDR5 Bandwidth Conservation Roofline (Design B).
#include "core/interfaces/kv_indexer.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/host_tier_allocator.h"
#include "core/plan/residency_solver.h"
#include "core/plan/unified_planner.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_failed = 0;
#define CHECK(cond)                                                                                     \
  do {                                                                                                  \
    if (!(cond)) {                                                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                              \
      ++g_failed;                                                                                       \
    }                                                                                                   \
  } while (0)

using namespace flyx::plan;
using namespace flyx::interfaces;

void test_prefill_tier_priority_and_ring_selection() {
  PrefillTierRequest req;
  req.num_objects = 8;
  req.pull_ahead = 1;
  req.granule_bytes = 2ull << 20;
  req.base_pinned_bytes = 10ull << 20;
  // Total candidate bytes = 8 + 16 + 32 + 32 = 88 MiB; budget = 90 MiB -> base 10 + must_pin 8 + ring 32 (M=16)
  // leaves 40 MiB room: startup(16) + high-benefit 2(8) + 3(8) + one 8 MiB tie-breaker fit in Pinned, rest spill.
  req.pinned_budget_bytes = 84ull << 20;

  // 0: must_be_pinned (8 MiB)
  // 1: startup_critical (16 MiB)
  // 2..5: high pull_count / benefit density (8 MiB each, 32 MiB total)
  // 6..7: low pull_count (32 MiB each, 64 MiB total — should spill or cap ring cleanly)
  auto add = [&](int id, uint64_t mib, uint64_t mult, bool must, bool startup, int step) {
    HostTierCandidate c;
    c.id = id;
    c.logical_bytes = mib << 20;
    c.access_bytes_per_pass = c.logical_bytes * mult;
    c.pinned_benefit_ms = double(c.access_bytes_per_pass) / 20.0e6;
    c.must_be_pinned = must;
    c.startup_critical = startup;
    c.first_use_step = step;
    c.tie_key = id;
    req.candidates.push_back(c);
  };
  add(0, 8, 2, true, true, 0);
  add(1, 16, 1, false, true, 0);
  add(2, 8, 4, false, false, 4);
  add(3, 8, 4, false, false, 5);
  add(4, 8, 1, false, false, 6);
  add(5, 8, 1, false, false, 7);
  add(6, 16, 1, false, false, 8);
  add(7, 16, 1, false, false, 9);

  const PrefillTierResult res = HostTierAllocator::solve_prefill(req);
  CHECK(res.feasible);
  // Must-pin & startup-critical objects must stay in Pinned RAM!
  CHECK(res.is_pageable[0] == 0);
  CHECK(res.is_pageable[1] == 0);
  // High-benefit objects (2, 3: pull_count=4) must stay in Pinned before low-benefit objects (4, 5).
  CHECK(res.is_pageable[2] == 0);
  CHECK(res.is_pageable[3] == 0);
  // Total pinned (base + must_pin + ring + assigned_pinned) must stay <= budget.
  CHECK(req.base_pinned_bytes + (8ull << 20) + res.estimated_ring_bytes + res.pinned_assigned_bytes <=
        req.pinned_budget_bytes);
  CHECK(res.pageable_assigned_bytes > 0);
}

void test_decode_granule_ledger_no_magic_ratios() {
  DecodeTierRequest req;
  req.num_objects = 32;
  req.granule_bytes = 2ull << 20;
  req.packed_boundary_granules_per_obj = 1;
  // 20 MiB non-candidate pinned KV + 100 MiB pinned budget = 80 MiB room for cold experts.
  req.non_candidate_pinned_bytes = 20ull << 20;
  req.pinned_budget_bytes = 100ull << 20;

  // 2 layers x 16 experts of 4.5 MiB each (72 MiB per layer, 144 MiB total > 80 MiB room).
  // With 2 MiB granule + 1 boundary granule: each isolated 4.5 MiB expert costs ceil(4.5/2)+1 = 4 granules = 8 MiB,
  // capped by each layer's total packed arena size (72 MiB).
  req.arena_group_max_bytes = {{0, 72ull << 20}, {1, 72ull << 20}};
  for (int layer = 0; layer < 2; ++layer) {
    for (int e = 0; e < 16; ++e) {
      HostTierCandidate c;
      c.id = layer * 16 + e;
      c.logical_bytes = (4ull << 20) + (512ull << 10);  // 4.5 MiB
      c.pinned_benefit_ms = double(32 - c.id);          // lower ids are hotter
      c.arena_group = layer;
      c.tie_key = e;
      req.candidates.push_back(c);
    }
  }

  const DecodeTierResult res = HostTierAllocator::solve_decode(req);
  CHECK(!res.all_fit_pinned);
  CHECK(res.accounted_pinned_bytes <= req.pinned_budget_bytes);
  CHECK(res.spilled_count > 0);
  // Layer 0 experts (hottest, ids 0..15) pack cleanly into 72 MiB (capped by arena_group_max_bytes!) and stay Pinned!
  for (int i = 0; i < 16; ++i) CHECK(res.is_pageable[size_t(i)] == 0);
  // Remaining 8 MiB accommodates exactly 1 expert of layer 1 (6 MiB aligned + 2 MiB boundary = 8 MiB), spilling 15!
  CHECK(res.is_pageable[16] == 0);
  for (int i = 17; i < 32; ++i) CHECK(res.is_pageable[size_t(i)] == 1);
  CHECK(res.accounted_pinned_bytes == req.pinned_budget_bytes);
}

void test_ddr5_conservation_roofline_in_price_walk_pass() {
  // Build a minimal 6-step streaming manifest (each step pulls a 64 MiB weight object).
  ResourceManifest m;
  for (int i = 0; i < 6; ++i) {
    ResourceObject o;
    o.name = "w" + std::to_string(i);
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, i};
    o.bytes = 64ull << 20;
    const int id = m.add_object(o);

    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "step" + std::to_string(i);
    st.visit = i;
    st.physical_layer = i;
    st.rows = 1024;
    StepUse u;
    u.object = id;
    u.slice = 0;
    u.bytes = o.bytes;
    u.access = Access::read;
    st.uses.push_back(u);
    m.steps.push_back(st);
  }

  HardwareSpeeds hs = HardwareSpeeds::conservative_defaults();
  hs.pcie_h2d_bytes_per_ms = 54.0e6;
  hs.pcie_d2h_bytes_per_ms = 54.0e6;
  hs.stage_bytes_per_ms = 24.0e6;
  hs.ddr_contention_curve = {
      {0, 30.0e6, 0.0},
      {2, 31.0e6, 45.0e6},  // sum = 76.0 GB/s
      {4, 17.0e6, 47.0e6},
  };
  CHECK(std::fabs(hs.effective_host_ddr_bytes_per_ms() - 76.0e6) < 1e3);

  PrefillStepSpeeds sp_noddr;
  sp_noddr.step_compute_ms.assign(6, 0.5);  // fast compute so H2D/stage overlap is exposed
  sp_noddr.pcie_h2d_bytes_per_ms = 54.0e6;
  sp_noddr.pcie_d2h_bytes_per_ms = 54.0e6;
  sp_noddr.stage_bytes_per_ms = 24.0e6;
  sp_noddr.host_ddr_bytes_per_ms = 0.0;

  PrefillStepSpeeds sp_ddr = sp_noddr;
  sp_ddr.host_ddr_bytes_per_ms = hs.effective_host_ddr_bytes_per_ms();

  WalkOptions wopt;
  wopt.held_granule_bytes = 2ull << 20;

  // Case 1: All pinned (p = 0) -> DDR5 contention model MUST leave pass_ms 100% identical!
  WalkPlan wp_pin;
  wp_pin.keep.assign(6, Keep::streamed);
  wp_pin.host_pageable.assign(6, 0);
  wp_pin.pull_ahead = 1;
  wp_pin.stage_ahead = 0;
  const WalkResult wr_pin = walk(m, wp_pin, wopt);
  CHECK(wr_pin.valid);
  const PassTiming pt_pin_0 = price_walk_pass(m, wp_pin, wr_pin, sp_noddr);
  const PassTiming pt_pin_1 = price_walk_pass(m, wp_pin, wr_pin, sp_ddr);
  CHECK(pt_pin_0.valid && pt_pin_1.valid);
  CHECK(std::fabs(pt_pin_0.pass_ms - pt_pin_1.pass_ms) < 1e-9);

  // Case 2: All pageable (p = 1) -> concurrent staging + H2D DMA derates H2D toward B_DDR5 / 3 = 25.33 GB/s!
  WalkPlan wp_pg = wp_pin;
  wp_pg.host_pageable.assign(6, 1);
  wp_pg.stage_ahead = 1;
  const WalkResult wr_pg = walk(m, wp_pg, wopt);
  CHECK(wr_pg.valid);
  const PassTiming pt_pg_0 = price_walk_pass(m, wp_pg, wr_pg, sp_noddr);
  const PassTiming pt_pg_1 = price_walk_pass(m, wp_pg, wr_pg, sp_ddr);
  CHECK(pt_pg_0.valid && pt_pg_1.valid);
  CHECK(pt_pg_1.h2d_total_ms > pt_pg_0.h2d_total_ms * 1.3);
  CHECK(pt_pg_1.pass_ms >= pt_pg_0.pass_ms);
}

void test_m4_4_kv_indexer_spec_and_decode_host_spill_priority() {
  // Non-Strata mock indexer (Quest-like 16-token blocks, min_quality_ctx = 8192) proving core/plan/ has zero
  // Strata-specific assumptions and automatically spills indexed kv_exact to Pageable BEFORE any cold expert_group.
  KvIndexerSpec quest;
  quest.name = "quest-block16";
  quest.bits_per_elem = 2;
  quest.block_tokens = 16;
  quest.min_quality_ctx = 8192;
  quest.select_denom = 16;
  quest.select_least = 16;
  quest.select_most = 64;
  quest.recent_tokens = 256;
  quest.fixed_scan_overhead_ms = 0.08;

  // Verify generic expected_selected_tokens math on non-Strata block size.
  CHECK(quest.expected_selected_tokens(4096) == 16 * 16);   // 256 blocks / 16 = 16 -> 256 tokens
  CHECK(quest.expected_selected_tokens(65536) == 64 * 16);  // 4096 / 16 = 256 capped to 64 -> 1024 tokens

  // Build a synthetic 2-layer decode manifest with 2 global indexed visits (1024 MiB/plane = 4096 MiB KV total,
  // 256 MiB kv_draft each) and 16 expert_groups (64 MiB each = 1024 MiB total).
  auto build_mock_manifest = [](const ManifestRequest& mr) {
    ResourceManifest m;
    auto add_obj = [&](const char* name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part = 0,
                       uint32_t ef = 0, uint32_t ec = 0) {
      ResourceObject o;
      o.id = int(m.objects.size());
      o.name = name;
      o.kind = kind;
      o.owner = owner;
      o.part = part;
      o.bytes = bytes;
      o.persistent = (kind == ObjectKind::kv_exact || kind == ObjectKind::kv_draft);
      o.expert_first = ef;
      o.expert_count = ec;
      o.prior_heat = (kind == ObjectKind::expert_group) ? (1.0 / double(ef + 1)) : 0.0;
      m.objects.push_back(o);
      return o.id;
    };
    const uint64_t kv_plane = 1024ull << 20;
    const uint64_t draft_b = 256ull << 20;
    const uint64_t exp_b = 64ull << 20;
    for (int v = 0; v < 2; ++v) {
      const int kid = add_obj("kv_k", ObjectKind::kv_exact, {OwnerKind::visit, v}, kv_plane, 0);
      const int vid = add_obj("kv_v", ObjectKind::kv_exact, {OwnerKind::visit, v}, kv_plane, 1);
      const int did = mr.kv_draft ? add_obj("kv_idx", ObjectKind::kv_draft, {OwnerKind::visit, v}, draft_b, 0) : -1;
      ResourceStep st;
      st.name = "layer";
      st.rows = mr.rows;
      st.uses.push_back({kid, 0, kv_plane, Access::read_write, 1024, mr.kv_indexed ? (1ull << 20) : kv_plane, 0, 0});
      st.uses.push_back({vid, 0, kv_plane, Access::read_write, 1024, mr.kv_indexed ? (1ull << 20) : kv_plane, 0, 0});
      if (did >= 0 && mr.kv_indexed) st.uses.push_back({did, 0, draft_b, Access::read_write, 256, draft_b, 0, 0});
      for (uint32_t e = 0; e < 8; ++e) {
        const int eid = add_obj("exp", ObjectKind::expert_group, {OwnerKind::layer, v}, exp_b, int(e), e, 1);
        st.uses.push_back({eid, 0, exp_b, Access::read, 0, exp_b / 4, 0, 0});
      }
      m.steps.push_back(std::move(st));
    }
    return m;
  };

  HardwareSpeeds speeds = HardwareSpeeds::conservative_defaults();
  speeds.pcie_h2d_bytes_per_ms = 50.0e6;
  speeds.pcie_d2h_bytes_per_ms = 50.0e6;
  speeds.host_read_bytes_per_ms = 25.0e6;
  speeds.pcie_mapped_bytes_per_ms = 25.0e6;
  speeds.stage_bytes_per_ms = 18.0e6;
  speeds.decode_copy_bytes_per_ms = 22.0e6;
  speeds.gpu_hbm_bytes_per_ms = 800.0e6;
  speeds.gpu_compute_flops_per_ms = 200.0e9;

  UnifiedPlanner planner;
  PlanRequest preq;
  preq.speeds = &speeds;
  preq.build_manifest = build_mock_manifest;
  preq.work.rows = 1;
  preq.work.max_ctx = 1048576;
  preq.work.is_decode_round = true;
  preq.work.kv_fp8 = true;
  preq.work.kv_draft = true;
  preq.work.kv_indexer = quest;
  preq.work.expert_group_size = 1;

  // Case A: Tight VRAM (1024 MiB) + Tight Pinned (1536 MiB) + Plenty RAM (8192 MiB) at active_ctx = 16384 >= 8192:
  // Exact (4096 MiB KV) cannot fit in 1024 MiB VRAM; Indexed (512 MiB draft + 512 MiB hot experts) fits VRAM cleanly,
  // and HostTierAllocator MUST spill 4096 MiB indexed kv_exact to HostTier::pageable FIRST while keeping 100% of
  // cold expert_groups (512 MiB) in Pinned RAM!
  preq.work.pos_begin = 16384;
  preq.state.budgets.device_bytes = 1024ull << 20;
  preq.state.budgets.pinned_bytes = 1536ull << 20;
  preq.state.budgets.ram_bytes = 8192ull << 20;
  const UnifiedPlan p_indexed = planner.plan(preq);
  CHECK(p_indexed.ok);
  CHECK(p_indexed.kv_indexed);

  const ResourceManifest m_idx = build_mock_manifest({ManifestPhase::decode, ManifestOrder::pass_by_pass, 1, 16384,
                                                      1048576, 1, true, true, true, false, 1, 0, 0});
  int kv_vram = 0, kv_pageable = 0, cold_exp_pinned = 0, cold_exp_pageable = 0;
  for (const auto& o : m_idx.objects) {
    const size_t id = size_t(o.id);
    if (o.kind == ObjectKind::kv_exact) {
      if (p_indexed.walk_plan.keep[id] == Keep::resident) ++kv_vram;
      if (p_indexed.walk_plan.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE)) ++kv_pageable;
    } else if (o.kind == ObjectKind::expert_group && p_indexed.walk_plan.keep[id] == Keep::host_read) {
      if (p_indexed.walk_plan.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE)) ++cold_exp_pageable;
      else ++cold_exp_pinned;
    }
  }
  CHECK(kv_vram == 0);            // 0 VRAM wasted on kv_exact!
  CHECK(kv_pageable == 4);        // All 4 indexed K/V planes spilled to HostTier::pageable!
  CHECK(cold_exp_pinned > 0);     // Cold experts preserved in direct-PCIe Pinned RAM!
  CHECK(cold_exp_pageable == 0);  // ZERO cold experts spilled to Pageable!

  // Case B: Below quest.min_quality_ctx (pos=4096 < 8192) when Exact easily fits in VRAM (8192 MiB): Exact MUST win!
  preq.work.pos_begin = 4096;
  preq.state.budgets.device_bytes = 8192ull << 20;
  preq.state.budgets.pinned_bytes = 4096ull << 20;
  const UnifiedPlan p_exact = planner.plan(preq);
  CHECK(p_exact.ok);
  CHECK(!p_exact.kv_indexed);
}

}  // namespace

int main() {
  test_prefill_tier_priority_and_ring_selection();
  test_decode_granule_ledger_no_magic_ratios();
  test_ddr5_conservation_roofline_in_price_walk_pass();
  test_m4_4_kv_indexer_spec_and_decode_host_spill_priority();
  if (g_failed) {
    std::fprintf(stderr, "host_tier_allocator_test: %d checks failed\n", g_failed);
    return 1;
  }
  std::printf("host_tier_allocator_test: all checks passed\n");
  return 0;
}
