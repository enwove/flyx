// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per physical layer cold-expert capabilities (ABI 112 cold_layer_caps; OFFLOAD_REFACTOR PR A):
//   * HardwareSpeeds: without caps no layer's cold experts may go to the CPU; a forced choice needs the CPU gate|up
//     bit, an automatic one gate|up, whole pairs, the layer's exact bit and the global Gate 4 evidence; no CPU work to
//     plan only where the caps are known and none has any;
//   * UnifiedPlanner on a synthetic decode manifest of three MoE layers, each left with cold experts: mixed caps put
//     forced CPU on the executable layers only and automatic CPU on the eligible layer only; empty caps, none, forced
//     or not; without the global evidence no automatic CPU while a forced choice keeps the executable layers; with
//     every expert resident, no CPU target even when forced (no workers needed);
//   * a prompt pass's in-place expert reads priced at the backend's pass rate on the layers whose passes do not copy
//     their experts, at the mapped rate elsewhere;
//   * probe_hardware reads the caps before any backend fact (plan_facts), and keeps none where the backend has
//     bound nothing yet, errs, or reports another layer count on the second read; it takes the pass rate.
// CPU only, synthetic inputs (no device, no weights); the times are formula outputs, not GPU measurements.
#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/exec/hardware_probe_registry.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"
#include "flyx/cold_split.h"
#include "tests/common/check.h"
#include "tests/common/routed_step_work.h"

using namespace flyx;
using namespace flyx::interfaces;
using namespace flyx::plan;
using flyx::test::check;

namespace {

constexpr int kLayers = 3;
constexpr int kGroups = 8;
constexpr uint64_t kGroupBytes = 64ull << 20;
constexpr uint32_t kAll = FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_CPU_EXACT |
                          FLYX_COLD_CAP_GPU_MAPPED;

// Three MoE layers, one visit each: dense weights, K/V and eight 64 MiB expert groups of eight experts per layer.
ResourceManifest build_manifest(const ManifestRequest& req) {
  ResourceManifest m;
  m.visits = kLayers;
  const int rows = std::max(req.rows, 1);
  const int64_t ctx = std::max<int64_t>(req.context, rows);
  auto add = [&](std::string name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part = 0, int first = 0,
                 int count = 0) {
    ResourceObject o;
    o.kind = kind;
    o.owner = owner;
    o.part = part;
    o.scope = default_object_scope(kind);
    o.session_id = (o.scope == ObjectScope::session) ? req.session_id : 0;
    o.name = std::move(name);
    o.bytes = bytes;
    o.expert_first = first;
    o.expert_count = count;
    o.persistent = (kind == ObjectKind::kv_exact);
    return m.add_object(std::move(o));
  };
  const int emb = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 32ull << 20);
  const int head = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 32ull << 20);
  const uint64_t row_bytes = uint64_t(rows) * 4096ull * 2ull;
  const int row = add("rows", ObjectKind::row_result, {OwnerKind::region, 0}, row_bytes);
  const int64_t active_ctx =
      (req.phase == ManifestPhase::decode && req.pos_begin > 0) ? std::min<int64_t>(ctx, req.pos_begin + rows) : ctx;
  const uint64_t kv_bytes = std::max<uint64_t>(uint64_t(ctx) * 4096ull, 1ull << 20);
  const uint64_t active_kv = std::max<uint64_t>(uint64_t(active_ctx) * 4096ull, 4096ull);

  ResourceStep embed;
  embed.kind = StepKind::embed;
  embed.name = "embed";
  embed.rows = rows;
  embed.uses.push_back(StepUse{emb, 0, m.objects[size_t(emb)].bytes, Access::read, 0, uint64_t(rows) * 4096ull});
  embed.uses.push_back(StepUse{row, 0, row_bytes, Access::write, row_bytes});
  m.steps.push_back(std::move(embed));
  for (int p = 0; p < kLayers; ++p) {
    const int dense = add("L" + std::to_string(p) + ".dense", ObjectKind::dense_weights, {OwnerKind::layer, p},
                          32ull << 20);
    const int kv = add("V" + std::to_string(p) + ".kv", ObjectKind::kv_exact, {OwnerKind::visit, p}, kv_bytes);
    ResourceStep s;
    s.kind = StepKind::layer;
    s.name = "v" + std::to_string(p);
    s.visit = p;
    s.physical_layer = p;
    s.rows = rows;
    s.workspace_bytes = uint64_t(rows) * 8192ull;
    s.uses.push_back(StepUse{row, 0, row_bytes, Access::read_write, row_bytes});
    s.uses.push_back(StepUse{dense, 0, 32ull << 20, Access::read, 0, 0});
    const uint64_t kv_use = (req.phase == ManifestPhase::decode) ? active_kv : kv_bytes;
    s.uses.push_back(StepUse{kv, 0, kv_use, req.pos_begin > 0 ? Access::read_write : Access::write,
                             uint64_t(rows) * 4096ull, 0});
    for (int g = 0; g < kGroups; ++g) {
      const int e = add("L" + std::to_string(p) + ".exp." + std::to_string(g), ObjectKind::expert_group,
                        {OwnerKind::layer, p}, kGroupBytes, g, g * 8, 8);
      s.uses.push_back(StepUse{e, 0, kGroupBytes, Access::read, 0, std::min<uint64_t>(kGroupBytes, 4ull << 20)});
    }
    m.steps.push_back(std::move(s));
  }
  ResourceStep h;
  h.kind = StepKind::head;
  h.name = "head";
  h.rows = 1;
  h.uses.push_back(StepUse{row, 0, row_bytes, Access::read, 0, 0});
  h.uses.push_back(StepUse{head, 0, 32ull << 20, Access::read, 0, 0});
  m.steps.push_back(std::move(h));
  return m;
}

// Slow mapped reads and a fast CPU, so an automatic choice takes the CPU wherever it may.
HardwareSpeeds cpu_favoured_speeds() {
  HardwareSpeeds sp;
  sp.pcie_h2d_bytes_per_ms = 2.0e6;
  sp.pcie_d2h_bytes_per_ms = 2.0e6;
  sp.stage_bytes_per_ms = 2.0e6;
  sp.decode_copy_bytes_per_ms = 2.0e6;
  sp.host_read_bytes_per_ms = 2.0e6;
  sp.cpu_cold_bytes_per_ms = 500.0e6;
  sp.cpu_cold_flops_per_ms = 5.0e12;
  sp.gpu_hbm_bytes_per_ms = 600.0e6;
  sp.gpu_compute_flops_per_ms = 200.0e9;
  sp.gpu_attn_flops_per_ms = 160.0e9;
  sp.gemm_anchors = {{1, 8.0e9}, {64, 80.0e9}, {512, 160.0e9}, {4096, 200.0e9}};
  sp.cpu_cold_bit_exact_with_gpu = true;
  return sp;
}

// A prompt pass's experts left in host memory are read at the pass's own rate where the layer's passes do not copy
// them (no FLYX_COLD_CAP_PASS_GATHER, flyx_plan_facts::pass_read_measured): pass_expert_read_bytes_per_ms states that
// rate on prompt layer steps of more than FLYX_MAX_ROWS rows alone, and build_step_speeds_from_hardware hands it to the
// walk's price step by step.  The manifest's bytes stay bytes.
void test_pass_expert_read_rate() {
  HardwareSpeeds sp = cpu_favoured_speeds();  // mapped reads at 2 GB/s
  sp.pass_host_read_bytes_per_ms = 0.5e6;     // a pass reading in place at a quarter of that
  sp.cold_layer_caps = {kAll | FLYX_COLD_CAP_PASS_GATHER, kAll, 0u};
  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.rows = 32;
  req.context = 4096;
  const ResourceManifest m = build_manifest(req);
  auto rate = [](const HardwareSpeeds& speeds, const ResourceManifest& man, int layer) {
    for (const auto& st : man.steps)
      if (st.kind == StepKind::layer && st.physical_layer == layer) return speeds.pass_expert_read_bytes_per_ms(st);
    return -1.0;
  };
  check(rate(sp, m, 0) == 0.0, "a layer whose passes copy its experts: its reads priced as copies, at the mapped rate");
  check(rate(sp, m, 1) == 0.5e6 && rate(sp, m, 2) == 0.5e6,
        "layers whose passes read their experts in place: at the pass rate");
  for (const auto& st : m.steps) {
    if (st.kind != StepKind::layer) check(sp.pass_expert_read_bytes_per_ms(st) == 0.0, "embed and head: mapped rate");
  }
  PrefillStepSpeeds steps;
  std::string err;
  const bool built = build_step_speeds_from_hardware(m, sp, {}, &steps, &err) &&
                     steps.pass_expert_read_bytes_per_ms.size() == m.steps.size();
  check(built, "the walk's speeds state one expert read rate a step: " + err);
  for (size_t s = 0; built && s < m.steps.size(); ++s) {
    check(steps.pass_expert_read_bytes_per_ms[s] == sp.pass_expert_read_bytes_per_ms(m.steps[s]),
          "each step's expert reads at its own rate");
  }
  auto mapped = [&](const HardwareSpeeds& speeds, int rows, const char* what) {
    ManifestRequest r = req;
    r.rows = rows;
    check(rate(speeds, build_manifest(r), 1) == 0.0, what);
  };
  mapped(sp, FLYX_MAX_ROWS, "a pass of no more rows than a round's: the round kernels, at the mapped rate");
  HardwareSpeeds unmeasured = sp;
  unmeasured.pass_host_read_bytes_per_ms = 0.0;
  mapped(unmeasured, 32, "no measured pass rate: priced as copies");
  HardwareSpeeds fast = sp;
  fast.pass_host_read_bytes_per_ms = 4.0e6;
  mapped(fast, 32, "a pass rate above the mapped one: the mapped rate");
  HardwareSpeeds no_caps = sp;
  no_caps.cold_layer_caps.clear();
  mapped(no_caps, 32, "no caps: nothing known of the layers' passes");
}

PlanRequest decode_request(const HardwareSpeeds* sp, uint64_t device_bytes, bool force) {
  PlanRequest req;
  req.speeds = sp;
  req.build_manifest = [](const ManifestRequest& mr) { return build_manifest(mr); };
  req.estimate_step_work = test::routed_step_work(1);
  req.work.rows = 1;
  req.work.pos_begin = 1024;
  req.work.max_ctx = 4096;
  req.work.is_decode_round = true;
  req.work.allow_host_compute = true;
  req.work.force_host_compute = force;
  req.state.budgets.device_bytes = device_bytes;
  req.state.budgets.pinned_bytes = 8192ull << 20;
  req.state.budgets.ram_bytes = 16384ull << 20;
  req.state.active_classes_mask = ~0u;
  return req;
}

struct LayerTargets {
  int cold[kLayers] = {};  // expert groups off the device
  int cpu[kLayers] = {};   // of those, handed to the CPU
};

LayerTargets targets_of(const UnifiedPlan& p) {
  LayerTargets t;
  for (int l = 0; l < kLayers; ++l) {
    for (int g = 0; g < kGroups; ++g) {
      const uint64_t k = default_object_key(ObjectKind::expert_group, {OwnerKind::layer, l}, g);
      if (p.host_read_keys.count(k)) ++t.cold[l];
      if (p.host_compute_keys.count(k)) ++t.cpu[l];
    }
  }
  return t;
}

constexpr uint64_t kTightDevice = 640ull << 20;  // leaves every layer cold experts (1.5 GiB of experts in all)

void test_speeds_rules() {
  HardwareSpeeds sp;
  check(sp.cold_layer_caps.empty(), "a HardwareSpeeds nobody filled carries no caps");
  check(!sp.cold_cpu_executable(0) && !sp.cold_cpu_auto_eligible(0), "no caps: no layer is executable on the CPU");
  check(!HardwareSpeeds::conservative_defaults().cold_cpu_executable(0), "the fallback rates carry no caps either");
  sp.cpu_cold_bit_exact_with_gpu = true;
  sp.cold_layer_caps = {kAll, FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_CPU_WHOLE,
                        FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_CPU_EXACT, FLYX_COLD_CAP_GPU_MAPPED |
                        FLYX_COLD_CAP_GATHER_R1 | FLYX_COLD_CAP_GATHER_MULTI};
  check(sp.cold_cpu_executable(0) && sp.cold_cpu_auto_eligible(0), "every bit: forced and automatic");
  check(sp.cold_cpu_executable(1) && !sp.cold_cpu_auto_eligible(1), "no exact bit: forced only");
  check(sp.cold_cpu_executable(2) && !sp.cold_cpu_auto_eligible(2), "gate|up only: forced only (whole is priced)");
  check(!sp.cold_cpu_executable(3) && !sp.cold_cpu_auto_eligible(3), "mapped and gathers alone: no CPU");
  check(!sp.cold_cpu_executable(-1) && !sp.cold_cpu_executable(4) && !sp.cold_cpu_auto_eligible(4),
        "a layer past the caps (or none): no CPU");
  sp.cpu_cold_bit_exact_with_gpu = false;
  check(sp.cold_cpu_executable(0) && !sp.cold_cpu_auto_eligible(0),
        "without the global Gate 4 evidence a layer's exact bit does not allow automatic CPU");
  // ABI 134: dense MLP CPU bits (6-7) are distinct from routed-expert bits (0-5) and never trigger MoE CPU rules.
  check(FLYX_COLD_CAP_DENSE_MLP_CPU == (1u << 6) && FLYX_COLD_CAP_DENSE_MLP_EXACT == (1u << 7),
        "ABI 134 dense MLP capability bit positions");
  sp.cpu_cold_bit_exact_with_gpu = true;
  sp.cold_layer_caps = {FLYX_COLD_CAP_DENSE_MLP_CPU | FLYX_COLD_CAP_DENSE_MLP_EXACT};
  check(!sp.cold_cpu_executable(0) && !sp.cold_cpu_auto_eligible(0),
        "dense MLP bits alone never trigger MoE cold_cpu_executable / cold_cpu_auto_eligible");
  check(!HardwareSpeeds{}.plans_no_cpu_work() && !sp.plans_no_cpu_work(), "no caps, or a dense MLP's: CPU work may be planned");
  sp.cold_layer_caps = {0, FLYX_COLD_CAP_GPU_MAPPED | FLYX_COLD_CAP_GATHER_MULTI};
  check(sp.plans_no_cpu_work(), "caps without the CPU: no CPU work to plan");
  sp.cold_layer_caps.push_back(FLYX_COLD_CAP_CPU_GATE_UP);
  check(!sp.plans_no_cpu_work(), "one layer the CPU can run: work to plan");
}

void test_routed_split() {
  // The CPU is slower per route. It wins only by hiding a small prefix behind GPU work.
  const flyx_cold_split p{100, 130, 110, 140, 10, 1, 110, 15, 1, 10};
  const int spread[] = {1, 1, 1, 1, 1, 1, 1, 1};
  const int heavy[] = {4, 4, 4, 4};
  const int skewed[] = {1, 1, 3, 3};
  const int even[] = {2, 2, 2, 2};
  check(cold_split::choose(p, 1, 0, 0, 8, 8, spread, 8) == 3, "one row: take the cheapest prefix");
  check(cold_split::choose(p, 4, 0, 0, 4, 16, heavy, 4) == 0, "repeated experts stay on GPU");
  check(cold_split::choose(p, 4, 0, 0, 4, 8, skewed, 4) == 2, "skewed routes let CPU take two light experts");
  check(cold_split::choose(p, 4, 0, 0, 4, 8, even, 4) == 1, "same distinct count and pairs but even routes");
  // One shared read takes 200 ns and two trailing solo reads take another 200 ns.
  flyx_cold_split ddr{100, 100, 200, 200, 100, 0, 0, 0, 0, 0};
  check(cold_split::cost(ddr, 1, 0, 0, 4, 4, 1, 1) == 400, "GPU recovers solo bandwidth");
  check(cold_split::cost(ddr, 1, 0, 0, 4, 4, 3, 3) == 400, "CPU recovers solo bandwidth");
  check(cold_split::cost(ddr, 1, 1, 1, 2, 2, 1, 1) == 200, "CPU finishes before GPU host reads");
  ddr.wake_ns = 100;
  check(cold_split::cost(ddr, 1, 0, 0, 2, 2, 1, 1) == 200, "GPU finishes before CPU wakes");
  auto missing = p;
  missing.shared_gpu_ns = 0;
  check(cold_split::choose(missing, 1, 0, 0, 8, 8, spread, 8) == 0, "no speculative concurrency without a sample");
  check(cold_split::choose_cache(p, 1, 8, 8, spread, 8).priced == 3, "cache: hide three CPU experts behind five copies");
  check(cold_split::choose_cache(p, 1, 8, 8, nullptr, 8).priced == 3, "cache: planner's distinct misses match one row");
  check(cold_split::choose_cache(p, 1, 1, 1, spread, 1).priced == 0, "cache: fill the only miss");
  check(cold_split::choose_cache(p, 4, 4, 4, heavy, 4).priced == 0, "cache: repeated routes outlast the fills");
  check(cold_split::choose_cache(p, 4, 4, 4, skewed, 4).priced == 2, "cache: hand off both light jobs");
  // Two misses cost 200 ns on the GPU. The CPU job finishes after the other
  // copy, but both readers together still beat copying twice.
  const auto tail = cold_split::choose_cache(p, 1, 2, 2, spread, 2);
  check(tail.covered == 0 && tail.priced == 1, "cache: an exposed CPU tail can win");
  check(cold_split::choose_cache(p, 1, 2, 2, nullptr, 2).priced == 1, "cache: same decision before routing");
  auto tie = p;
  tie.cpu_read_ns = tie.shared_cpu_ns = 174;
  check(cold_split::choose_cache(tie, 1, 2, 2, spread, 2).priced == 0, "cache: keep the fill on equal cost");
  check(cold_split::choose_cache(p, 2, 4, 0, spread, 4).priced == 0, "cache: hits protect all the slots");
  check(cold_split::choose_cache(p, 2, 4, 1, spread, 4).priced == 0, "cache: one fill cannot cover a handoff");
  check(cold_split::choose_cache(p, 2, 4, 2, spread, 4).priced == 1, "cache: two fills hide one CPU expert");
  check(cold_split::choose_cache(missing, 1, 8, 8, spread, 8).priced == 0, "cache: no shared DDR rate");
  missing = p;
  missing.cpu_route_ns = 0;
  check(cold_split::choose_cache(missing, 1, 8, 8, spread, 8).priced == 0, "cache: unmeasured arithmetic");
  missing.cpu_route_ns = 1000;
  check(cold_split::choose_cache(missing, 1, 8, 8, nullptr, 8).priced == 3 &&
            cold_split::choose_cache(missing, 8, 8, 8, spread, 8).priced == 3,
        "cache: distinct routes use the measured one-row projection, even in a wide round");
  const int mixed[] = {1, 1, 2, 2, 2, 2, 2, 2};
  check(cold_split::choose_cache(missing, 4, 4, 4, heavy, 4).priced == 0 &&
            cold_split::choose_cache(missing, 4, 8, 8, mixed, 8).priced == 2,
        "cache: a repeated expert pays the panel cost, a lighter prefix can still fit");
  missing.cpu_read_ns = missing.shared_cpu_ns = 1000;
  check(cold_split::choose_cache(missing, 1, 8, 8, spread, 8).priced == 0, "cache: slow one-row projection");
  HardwareSpeeds sp = cpu_favoured_speeds();
  sp.cold_worker_threads = 4;
  sp.ddr_contention_curve = {{1, 1e6, 25e6}, {4, 1.5e6, 40e6}};
  const auto quote = sp.cold_split_costs(6000000, 1000000, 1024);
  check(quote.shared_cpu_ns == 150000 && quote.shared_gpu_ns == 4000000, "quote the measured worker count");
}

void test_split_after_spill() {
  HardwareSpeeds sp = cpu_favoured_speeds();
  sp.cold_layer_caps.assign(kLayers, kAll);
  for (bool force : {false, true}) {
    for (int pin_mb : {64, 192, 256, 8192}) {
      UnifiedPlanner planner;
      auto req = decode_request(&sp, kTightDevice, force);
      req.state.budgets.pinned_bytes = uint64_t(pin_mb) << 20;
      const UnifiedPlan p = planner.solve_decode_layout(req, 1024, false);
      check(p.ok && p.manifest, "decode with a constrained pinned tier");
      if (!p.ok || !p.manifest) continue;
      const auto& w = p.walk_plan;
      const auto t = targets_of(p);
      int pinned[kLayers] = {};
      int staged = 0;
      for (const auto& o : p.manifest->objects) {
        if (o.kind != ObjectKind::expert_group || w.keep[o.id] != Keep::host_read) continue;
        if (w.host_tier[o.id] == FLYX_RES_HOST_PINNED) {
          ++pinned[o.owner.index];
        } else {
          ++staged;
          check(w.compute_target[o.id] == FLYX_RES_COMPUTE_GPU_HOST_READ, "pageable groups stage for the GPU");
        }
      }
      int eligible = 0;
      for (int l = 0; l < kLayers; ++l) {
        eligible += pinned[l];
        const bool priced = size_t(l) < w.cold_splits.size() && w.cold_splits[l].gpu_read_ns;
        check(priced == (!force && t.cpu[l] > 0), "only layers with automatic CPU work publish prices");
        check(force ? t.cpu[l] == pinned[l] : t.cpu[l] <= pinned[l], "CPU targets respect final host tiers");
      }
      if (pin_mb == 64) check(!eligible && staged && w.cold_splits.empty(), "full spill drops every split");
      if (pin_mb == 192 || pin_mb == 256) check(eligible && staged, "partial spill exercises both tiers");
      if (pin_mb == 8192) check(eligible && !staged, "unconstrained baseline");
    }
  }
}

void test_zero_pin_limit() {
  HardwareSpeeds sp = cpu_favoured_speeds();
  sp.cold_layer_caps.assign(kLayers, kAll);
  UnifiedPlanner planner;
  auto req = decode_request(&sp, 800ull << 20, true);
  auto baseline = planner.solve_decode_layout(req, 1024, true);
  check(baseline.ok && !baseline.host_compute_keys.empty(), "baseline can use the CPU");
  req.state.pageable_weights_only = true;
  auto p = planner.solve_decode_layout(req, 1024, true);
  check(p.ok && p.manifest && !p.host_read_keys.empty() && p.host_compute_keys.empty() &&
            p.walk_plan.cold_splits.empty(), "zero pin limit overrides cached and forced CPU placement: " + p.error);
  if (!p.ok || !p.manifest) return;
  for (const auto& o : p.manifest->objects) {
    if (o.kind == ObjectKind::expert_group && p.walk_plan.keep[o.id] == Keep::host_read)
      check(pageable_host_read(p.walk_plan, o.id), "zero pin limit keeps all cold groups pageable");
  }
}

void test_pageable_pricing() {
  auto cost = [](double stage_rate, bool allow_cpu, int pin_mb) {
    HardwareSpeeds sp = cpu_favoured_speeds();
    sp.cold_layer_caps.assign(kLayers, kAll);
    sp.stage_bytes_per_ms = stage_rate;
    auto req = decode_request(&sp, kTightDevice, false);
    req.work.allow_host_compute = allow_cpu;
    req.state.budgets.pinned_bytes = uint64_t(pin_mb) << 20;
    UnifiedPlanner planner;
    const auto p = planner.solve_decode_layout(req, 1024, false);
    check(p.ok && p.exec_ms > 0, "priced a decode round");
    return p.exec_ms;
  };
  const double spilled = cost(2e6, true, 64);
  check(spilled == cost(2e6, false, 64), "a fully staged layer cannot incur an extra CPU split charge");
  check(spilled < cost(1e6, true, 64), "pageable slabs pay the staged transfer rate");
  check(cost(2e6, true, 8192) == cost(1e6, true, 8192), "pinned expert groups do not pay for staging");
}

void test_planner_mixed_caps() {
  // Layer 0 eligible for everything, layer 1 executable but not exact, layer 2 nothing on the CPU.
  HardwareSpeeds sp = cpu_favoured_speeds();
  sp.cold_layer_caps = {kAll, FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_GPU_MAPPED,
                        FLYX_COLD_CAP_GPU_MAPPED};
  {
    UnifiedPlanner planner;
    const UnifiedPlan p = planner.solve_decode_layout(decode_request(&sp, kTightDevice, /*force=*/true), 1024, false);
    check(p.ok, "forced, mixed caps: a plan");
    const LayerTargets t = targets_of(p);
    for (int l = 0; l < kLayers; ++l) check(t.cold[l] > 0, "forced, mixed caps: layer " + std::to_string(l) + " cold");
    check(t.cpu[0] == t.cold[0] && t.cpu[1] == t.cold[1], "forced: every cold group of an executable layer on the CPU");
    check(t.cpu[2] == 0, "forced: none of a layer the CPU cannot run (it keeps the GPU's mapped reads)");
  }
  {
    UnifiedPlanner planner;
    const UnifiedPlan p = planner.solve_decode_layout(decode_request(&sp, kTightDevice, /*force=*/false), 1024, false);
    check(p.ok, "automatic, mixed caps: a plan");
    const auto& policy = p.walk_plan.cold_splits;
    check(!policy.empty() && policy[0].gpu_read_ns, "auto publishes a priced policy");
    WalkPlan changed = p.walk_plan;
    changed.cold_splits.clear();
    if (p.manifest) {
      const auto hash = [&](const WalkPlan& w) {
        return compute_plan_layout_hash(*p.manifest, w, p.shape, p.phase, ~0u, p.kv_indexed);
      };
      check(hash(changed) != hash(p.walk_plan), "a changed split invalidates a cached resource plan");
    }
    const LayerTargets t = targets_of(p);
    check(t.cold[0] > 0 && t.cpu[0] == t.cold[0], "automatic: the eligible layer's cold groups on the CPU");
    check(t.cpu[1] == 0, "automatic: not a layer without the exact bit");
    check(t.cpu[2] == 0, "automatic: not a layer the CPU cannot run");
  }
}

void test_planner_missing_caps_and_evidence() {
  HardwareSpeeds none = cpu_favoured_speeds();  // the evidence, but no caps
  for (const bool force : {true, false}) {
    UnifiedPlanner planner;
    const UnifiedPlan p = planner.solve_decode_layout(decode_request(&none, kTightDevice, force), 1024, false);
    const LayerTargets t = targets_of(p);
    check(p.ok && t.cold[0] > 0 && p.host_compute_keys.empty(),
          std::string(force ? "forced" : "automatic") + ", no caps: cold experts, none on the CPU");
  }
  {
    PlanRequest req = decode_request(nullptr, kTightDevice, /*force=*/true);
    UnifiedPlanner planner;
    const UnifiedPlan p = planner.solve_decode_layout(req, 1024, false);
    check(p.host_compute_keys.empty(), "forced without any speeds (so no caps): none on the CPU");
  }
  HardwareSpeeds no_evidence = cpu_favoured_speeds();
  no_evidence.cpu_cold_bit_exact_with_gpu = false;
  no_evidence.cold_layer_caps.assign(kLayers, kAll);
  {
    UnifiedPlanner planner;
    const UnifiedPlan p =
        planner.solve_decode_layout(decode_request(&no_evidence, kTightDevice, /*force=*/false), 1024, false);
    check(p.ok && p.host_compute_keys.empty(), "automatic without the global evidence: none on the CPU");
  }
  {
    UnifiedPlanner planner;
    const UnifiedPlan p =
        planner.solve_decode_layout(decode_request(&no_evidence, kTightDevice, /*force=*/true), 1024, false);
    const LayerTargets t = targets_of(p);
    bool all = p.ok;
    for (int l = 0; l < kLayers; ++l) all = all && t.cold[l] > 0 && t.cpu[l] == t.cold[l];
    check(all, "forced without the global evidence: the user's choice stands on every executable layer");
  }
}

void test_planner_all_resident() {
  HardwareSpeeds sp = cpu_favoured_speeds();
  sp.cold_layer_caps.assign(kLayers, kAll);
  UnifiedPlanner planner;
  const UnifiedPlan p = planner.solve_decode_layout(decode_request(&sp, 16384ull << 20, /*force=*/true), 1024, false);
  const LayerTargets t = targets_of(p);
  check(p.ok && t.cold[0] == 0 && t.cold[1] == 0 && t.cold[2] == 0, "a roomy card keeps every expert resident");
  check(p.host_compute_keys.empty(), "forced with no cold expert: no CPU target, so no workers to start");
}

// A backend whose cold_layer_caps and plan_facts note the order they are called in.
struct MockCaps {
  std::vector<uint32_t> caps;
  int ret = 0;
  bool grow_on_second = false;
  int calls = 0;
  std::vector<std::string> order;
};
MockCaps* g_mock = nullptr;

int mock_cold_layer_caps(flyx_bmodel*, uint32_t* out, uint32_t capacity, uint32_t* n) {
  g_mock->order.push_back("cold_layer_caps");
  const int call = g_mock->calls++;
  if (g_mock->ret != 0) return g_mock->ret;
  const uint32_t have = uint32_t(g_mock->caps.size()) + ((g_mock->grow_on_second && call > 0) ? 1u : 0u);
  for (uint32_t i = 0; i < capacity; ++i) out[i] = i < g_mock->caps.size() ? g_mock->caps[i] : 0u;
  *n = have;
  return 0;
}

int mock_plan_facts(flyx_bmodel*, flyx_plan_facts* out) {
  g_mock->order.push_back("plan_facts");
  *out = {};
  out->pass_read_measured = 3.0e9;
  return 0;
}

void test_registry_reads_caps_first() {
  flyx_backend_api api{};
  api.abi_version = FLYX_BACKEND_ABI_VERSION;
  api.struct_size = uint32_t(sizeof(api));
  api.name = "mock";
  api.cold_layer_caps = mock_cold_layer_caps;
  api.plan_facts = mock_plan_facts;
  int model_token = 0;
  exec::HardwareProbeRequest req;
  req.api = &api;
  req.bmodel = reinterpret_cast<flyx_bmodel*>(&model_token);

  MockCaps mock;
  g_mock = &mock;
  mock.caps = {kAll, 0u, FLYX_COLD_CAP_CPU_GATE_UP};
  const auto sp = exec::probe_hardware(req);
  check(sp.cold_layer_caps == mock.caps, "the caps are the backend's, layer by layer");
  check(sp.pass_host_read_bytes_per_ms == 3.0e6, "a prompt pass's in-place expert read rate, where the backend has it");
  check(!mock.order.empty() && mock.order.front() == "cold_layer_caps" &&
            std::find(mock.order.begin(), mock.order.end(), "plan_facts") != mock.order.end(),
        "the caps are read before any backend fact or probe");
  check(sp.cold_cpu_executable(0) && !sp.cold_cpu_executable(1) && sp.cold_cpu_executable(2),
        "the read caps drive the forced rule");

  MockCaps unbound;  // nothing bound yet
  g_mock = &unbound;
  const auto sp_unbound = exec::probe_hardware(req);
  check(sp_unbound.cold_layer_caps.empty(),
        "no binding yet: no caps, so no CPU");

  MockCaps failing;
  failing.caps = {kAll};
  failing.ret = -1;
  g_mock = &failing;
  const auto sp_fail = exec::probe_hardware(req);
  check(sp_fail.cold_layer_caps.empty(), "an error: no caps");

  MockCaps moving;
  moving.caps = {kAll, kAll};
  moving.grow_on_second = true;
  g_mock = &moving;
  const auto sp_moving = exec::probe_hardware(req);
  check(sp_moving.cold_layer_caps.empty(),
        "a count that changes between the two reads: no caps");

  flyx_backend_api without = api;
  without.cold_layer_caps = nullptr;
  req.api = &without;
  MockCaps quiet;
  g_mock = &quiet;
  const auto sp_without = exec::probe_hardware(req);
  check(sp_without.cold_layer_caps.empty(), "no hook: no caps");
  g_mock = nullptr;
}

}  // namespace

int main() {
  test_speeds_rules();
  test_pass_expert_read_rate();
  test_routed_split();
  test_split_after_spill();
  test_zero_pin_limit();
  test_pageable_pricing();
  test_planner_mixed_caps();
  test_planner_missing_caps_and_evidence();
  test_planner_all_resident();
  test_registry_reads_caps_first();
  return flyx::test::finish("cold_layer_caps_test");
}
