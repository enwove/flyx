// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Startup measurement & persistence tests (2D offload Step 4, C1).
#include "core/exec/startup_measurement.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "core/os/os.h"
#include "core/exec/step4_plan_trace.h"
#include "core/interfaces/atomic_file.h"
#include "core/os/path.h"
#include "core/plan/memory_table.h"
#include "core/plan/time_source.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

interfaces::LayerDims make_dims(int hidden) {
  interfaces::LayerDims d;
  d.hidden = hidden;
  d.inter = hidden * 2;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  d.n_experts = 8;
  d.top_k = 2;
  d.expert_inter = hidden;
  return d;
}

std::optional<interfaces::LayerWork> test_layer_work(int layer, const interfaces::LayerWorkInput& in) {
  interfaces::LayerWork w;
  w.layer_index = layer;
  w.rows = in.shape.rows;
  w.context_pos = in.shape.context_pos;
  const interfaces::LayerDims d = make_dims(layer == 0 ? 512 : 512);  // identical dims across layers 0 & 1

  // Stage 0: row-only GPU GEMM (context-independent).
  interfaces::WorkStage qkv;
  qkv.stage_id = "attn_qkv";
  qkv.device = interfaces::WorkStage::Device::gpu;
  qkv.precision = FLYX_DT_BF16;
  qkv.kernel = "gemm_bf16";
  qkv.flops = double(in.shape.rows) * 1000.0;
  qkv.dims = d;
  w.stages.push_back(qkv);

  // Stage 1: context-dependent GPU attention.
  interfaces::WorkStage attn;
  attn.stage_id = "attn_gpu";
  attn.device = interfaces::WorkStage::Device::gpu;
  attn.precision = FLYX_DT_BF16;
  attn.kernel = "flash_attn_bf16";
  attn.flops = double(in.shape.rows) * double(in.shape.context_pos + 1) * 64.0;
  attn.dims = d;
  attn.depends_on = {0};
  w.stages.push_back(attn);

  // Stage 2: CPU cold expert compute when cold_path uses CPU.
  if (in.placement.cold_path != interfaces::ColdExpertPath::gpu_reads_ram) {
    interfaces::WorkStage cpu_exp;
    cpu_exp.stage_id = "moe_cpu";
    cpu_exp.device = interfaces::WorkStage::Device::cpu;
    cpu_exp.precision = FLYX_DT_BF16;
    cpu_exp.kernel = "cpu_dot_bf16";
    cpu_exp.flops = double(in.shape.rows) * 500.0;
    cpu_exp.dims = d;
    cpu_exp.depends_on = {1};
    w.stages.push_back(cpu_exp);
  }
  return w;
}

plan::BakedState make_baked(int cpu_threads) {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 4, 0}, plan::LayerResidency{true, 4, 0}};
  b.layer_static = {plan::LayerStatic{8, 2, 128.0}, plan::LayerStatic{8, 2, 128.0}};
  b.cpu_threads = cpu_threads;
  return b;
}

std::vector<plan::OffloadPlan> make_candidates() {
  plan::OffloadPlan p1 = plan::make_uniform_plan(
      2, true, 4, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false);
  plan::OffloadPlan p2 = plan::make_uniform_plan(
      2, true, 2, 8, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass, false);
  return {p1, p2};
}

void test_resident_experts_contribute_startup_work() {
  const auto baked = make_baked(1);
  const auto opened = plan::make_uniform_plan(2, true, 8, 8);
  const auto work = [](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork result;
    const auto& rows = in.expert_rows->rows_per_expert[size_t(layer)];
    double pairs = 0;
    for (const double count : rows) pairs += count;
    if (pairs == 0) return result;
    auto& stage = result.stages.emplace_back();
    stage.stage_id = "moe_gpu";
    stage.kernel = "resident_moe";
    stage.dims = make_dims(512);
    stage.device = interfaces::WorkStage::Device::gpu;
    stage.work_axis = interfaces::WorkStage::WorkAxis::flops;
    stage.flops = pairs;
    return result;
  };
  const auto scopes = exec::collect_scopes_to_measure(baked, {opened}, work, 8, 64, {}, {}, {}, false);
  const auto stage = std::find_if(scopes.kernels.begin(), scopes.kernels.end(),
                                  [](const auto& k) { return k.scope.kernel == "resident_moe"; });
  check(stage != scopes.kernels.end() && stage->aliases.front().max_work_for(1, 0) == 2.0,
        "startup must sample all routed pairs in a fully resident layer");
}

exec::StartupProbeOps make_healthy_ops(int* kernel_calls, int* pcie_calls, int* res_calls, int* graph_calls) {
  exec::StartupProbeOps ops;
  ops.now_ms = [fake_now = 0.0]() mutable {
    fake_now += 1.0;
    return fake_now;
  };
  ops.query_free_vram = []() -> uint64_t { return 8ull << 30; };
  ops.measure_kernel = [kernel_calls](const plan::KernelScope& scope, int rows, int ctx, int repeats,
                                      uint64_t) -> exec::ProbePointResult {
    if (kernel_calls) ++(*kernel_calls);
    exec::ProbePointResult r;
    r.ok = true;
    r.sample_count = repeats;
    const double base = (scope.device == interfaces::WorkStage::Device::cpu ? 0.4 : 0.1) * rows + 0.001 * ctx;
    r.min_ms = base;
    r.max_ms = base * 1.1;
    return r;
  };
  ops.measure_pcie = [pcie_calls](interfaces::WorkStage::Device, plan::HostMemoryClass, double bytes,
                                  int repeats) -> exec::ProbePointResult {
    if (pcie_calls) ++(*pcie_calls);
    exec::ProbePointResult r;
    r.ok = true;
    r.sample_count = repeats;
    // Fixed latency + linear bandwidth: satisfies both rules (a) and (b).
    const double ms = 0.01 + bytes / 2e7;
    r.min_ms = ms;
    r.max_ms = ms * 1.05;
    return r;
  };
  ops.measure_residency = [res_calls](plan::ResidencySeries::Direction, double bytes,
                                      int repeats) -> exec::ProbePointResult {
    if (res_calls) ++(*res_calls);
    exec::ProbePointResult r;
    r.ok = true;
    r.sample_count = repeats;
    const double ms = 0.5 + bytes / 1.5e6;
    r.min_ms = ms;
    r.max_ms = ms * 1.05;
    return r;
  };
  ops.measure_graph_capture = [graph_calls](int repeats) -> exec::ProbePointResult {
    if (graph_calls) ++(*graph_calls);
    exec::ProbePointResult r;
    r.ok = true;
    r.sample_count = repeats;
    r.min_ms = 2.0;
    r.max_ms = 2.5;
    return r;
  };
  ops.measure_event_overhead = [](int repeats) -> exec::ProbePointResult {
    exec::ProbePointResult r;
    r.ok = true;
    r.sample_count = repeats;
    r.min_ms = 0.004;
    r.max_ms = 0.008;
    return r;
  };
  return ops;
}

void test_scope_dedup_and_measurement() {
  const auto baked = make_baked(4);
  const auto cands = make_candidates();
  const exec::TransferProbeSizes t_sizes{256.0 * 1024.0, 4.0 * 1024.0 * 1024.0, 32.0 * 1024.0 * 1024.0};
  const exec::ResidencyProbeSizes r_sizes{256.0 * 1024.0, 8.0 * 1024.0 * 1024.0, 256.0 * 1024.0,
                                          8.0 * 1024.0 * 1024.0};
  const exec::ScopesToMeasure scopes =
      exec::collect_scopes_to_measure(baked, cands, test_layer_work, 8, 512, plan::PassDtypes{}, t_sizes, r_sizes, true);

  // Two identical layers deduplicate to 3 kernels: gemm_bf16, flash_attn_bf16 (depends_on_context), cpu_dot_bf16.
  check(scopes.kernels.size() == 3, "identical layers deduplicate KernelScopes");
  check(scopes.rows == std::vector<int>({1, 2, 4, 8}), "rows grid is powers of 2 up to w_max");
  check(scopes.transfer_bytes.size() == 3, "PCIe probe measures single expert, single layer, max batch");
  auto verify_sizes = t_sizes;
  verify_sizes.routed_expert_bytes = {1024.0 * 1024.0, 8.0 * 1024.0 * 1024.0, t_sizes.single_layer_bytes};
  const auto verify_scopes =
      exec::collect_scopes_to_measure(baked, cands, test_layer_work, 8, 512, {}, verify_sizes, r_sizes, true);
  check(verify_scopes.transfer_bytes.size() == 5 &&
            std::find(verify_scopes.transfer_bytes.begin(), verify_scopes.transfer_bytes.end(),
                      8.0 * 1024.0 * 1024.0) != verify_scopes.transfer_bytes.end(),
        "PCIe probes include the routed batch between measured layer sizes");
  check(scopes.residency_shrink_bytes.size() == 2 && scopes.residency_grow_bytes.size() == 2,
        "residency measures small and large shrink and grow");

  int dep_ctx_count = 0;
  for (const auto& k : scopes.kernels) {
    if (k.scope.kernel == "flash_attn_bf16") {
      check(k.depends_on_context, "attention kernel detected as depends_on_context");
      ++dep_ctx_count;
    } else {
      check(!k.depends_on_context, "non-attention kernel is context-independent");
    }
  }
  check(dep_ctx_count == 1, "exactly one depends_on_context kernel");

  int k_calls = 0, p_calls = 0, r_calls = 0, g_calls = 0;
  auto ops = make_healthy_ops(&k_calls, &p_calls, &r_calls, &g_calls);
  exec::StartupMeasurementOptions opts;
  opts.repeats = 1;  // must clamp to >= 3!
  opts.budget_ms = 5000.0;

  plan::SpeedTable speed;
  exec::StartupMeasurementReport report;
  const bool ok = exec::run_startup_measurement(scopes, ops, opts, &speed, &report);
  check(ok && report.ok, "startup measurement succeeds: " + report.refusal_reason);
  check(report.scopes_measured == k_calls + p_calls + r_calls + g_calls, "measured count matches probe calls");
  check(report.startup_measurement_ms > 0.0, "startup_measurement_ms populated");
  check(report.event_overhead_ms > 0.0, "event overhead measured");
  check(speed.graph_capture_ms.counted_by == plan::TimeCountedBy::measurement &&
            speed.graph_capture_ms.sample_count >= 3,
        "graph_capture_ms recorded with >= 3 samples");

  // Verify TimeSource lookups succeed for measured transfer & residency points.
  plan::TimeSource ts(speed, plan::BatchKind::single);
  check(ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                            t_sizes.single_expert_bytes)
            .ok,
        "single expert PCIe bound succeeds");
  check(ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                            t_sizes.max_batch_bytes)
            .ok,
        "max batch PCIe bound succeeds");
  check(ts.residency_change_ms(plan::ResidencySeries::Direction::shrink, r_sizes.small_shrink_bytes).ok,
        "small shrink residency bound succeeds");
  check(ts.residency_change_ms(plan::ResidencySeries::Direction::grow, r_sizes.large_grow_bytes).ok,
        "large grow residency bound succeeds");
}

void test_tiny_pinned_transfers_do_not_require_pageable_points() {
  using Device = interfaces::WorkStage::Device;
  exec::ScopesToMeasure scopes;
  scopes.transfers = {{Device::pcie_h2d, plan::HostMemoryClass::pinned},
                      {Device::pcie_h2d, plan::HostMemoryClass::pageable}};
  scopes.transfer_bytes = {256, 4096, 65536};
  scopes.pageable_transfer_minimum = 4096;
  auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
  const auto measure = ops.measure_pcie;
  bool refused_tiny_pageable = false;
  ops.measure_pcie = [&](auto device, auto lane, double bytes, int repeats) {
    if (lane == plan::HostMemoryClass::pageable && bytes == 256) {
      refused_tiny_pageable = true;
      return exec::ProbePointResult{};
    }
    return measure(device, lane, bytes, repeats);
  };
  plan::SpeedTable speed;
  exec::StartupMeasurementReport report;
  check(exec::run_startup_measurement(scopes, ops, {}, &speed, &report) && !refused_tiny_pageable,
        "absence of an unused pageable point does not refuse startup");
}

void test_persistence_and_incremental_reload() {
  const std::string dir =
      (std::filesystem::temp_directory_path() / "flyx_startup_measurement_test_cache").string();
  std::error_code ec;
  std::filesystem::remove_all(os::to_path(dir), ec);

  exec::StartupCacheIdentity id;
  id.gpu_name = "RTX 5070 Ti";
  id.mem_total = 16ull << 30;
  id.sm_major = 12;
  id.sm_minor = 0;
  id.sm_count = 70;
  id.driver_version = "580.10";
  id.backend_name = "cuda";
  id.backend_build = "build-abc";
  id.model_id = "qwen4-35b";
  id.drafter_id = "mtp";

  const auto baked = make_baked(4);
  const auto cands = make_candidates();
  const exec::TransferProbeSizes t_sizes{256.0 * 1024.0, 4.0 * 1024.0 * 1024.0, 16.0 * 1024.0 * 1024.0};
  const exec::ResidencyProbeSizes r_sizes{256.0 * 1024.0, 4.0 * 1024.0 * 1024.0, 256.0 * 1024.0,
                                          4.0 * 1024.0 * 1024.0};
  const auto scopes1 =
      exec::collect_scopes_to_measure(baked, cands, test_layer_work, 4, 256, plan::PassDtypes{}, t_sizes, r_sizes, true);

  int k1 = 0, p1 = 0, r1 = 0, g1 = 0;
  auto ops1 = make_healthy_ops(&k1, &p1, &r1, &g1);
  exec::StartupMeasurementOptions opts;
  opts.repeats = 3;
  opts.cache_dir = dir;
  opts.cache_id = id;

  plan::SpeedTable speed1;
  exec::StartupMeasurementReport rep1;
  check(exec::run_startup_measurement(scopes1, ops1, opts, &speed1, &rep1), "initial startup probe succeeds");
  check(rep1.saved_to_cache, "persisted startup cache");

  // Second run with same scopes: zero probes executed!
  int k2 = 0, p2 = 0, r2 = 0, g2 = 0;
  auto ops2 = make_healthy_ops(&k2, &p2, &r2, &g2);
  plan::SpeedTable speed2;
  exec::StartupMeasurementReport rep2;
  check(exec::run_startup_measurement(scopes1, ops2, opts, &speed2, &rep2), "cached startup reload succeeds");
  check(rep2.loaded_from_cache && rep2.scopes_measured == 0 && rep2.scopes_reused_from_cache > 0,
        "second run reuses all cached scopes without probing");
  check(k2 == 0 && p2 == 0 && r2 == 0 && g2 == 0, "zero hardware probes on full cache hit");

  // Third run with wider w_max=8: only missing width=8 points are measured!
  const auto scopes_wider =
      exec::collect_scopes_to_measure(baked, cands, test_layer_work, 8, 256, plan::PassDtypes{}, t_sizes, r_sizes, true);
  int k3 = 0, p3 = 0, r3 = 0, g3 = 0;
  auto ops3 = make_healthy_ops(&k3, &p3, &r3, &g3);
  plan::SpeedTable speed3;
  exec::StartupMeasurementReport rep3;
  check(exec::run_startup_measurement(scopes_wider, ops3, opts, &speed3, &rep3), "wider grid incremental probe ok");
  check(p3 == 0 && r3 == 0 && g3 == 0 && k3 > 0 && k3 < k1,
        "incremental run measures ONLY missing width=8 kernel points");

  // Driver change invalidates cache key and re-measures.
  opts.cache_id.driver_version = "581.00";
  int k4 = 0, p4 = 0, r4 = 0, g4 = 0;
  auto ops4 = make_healthy_ops(&k4, &p4, &r4, &g4);
  plan::SpeedTable speed4;
  exec::StartupMeasurementReport rep4;
  check(exec::run_startup_measurement(scopes1, ops4, opts, &speed4, &rep4), "new driver key re-measures ok");
  check(!rep4.loaded_from_cache && k4 == k1 && p4 == p1, "driver bump triggers fresh measurement");

  // RoundDistribution persistence keyed by GPU + driver + build + model + drafter.
  exec::RoundDistribution dist;
  dist.record(4, 3);
  dist.record(4, 4);
  dist.record(1, 1);
  const std::string dist_key = exec::round_distribution_cache_key(id);
  check(exec::save_round_distribution(dir, dist_key, dist), "save round distribution succeeds");
  exec::RoundDistribution loaded_dist;
  check(exec::load_round_distribution(dir, dist_key, &loaded_dist), "load round distribution succeeds");
  check(loaded_dist == dist, "round distribution round-trips losslessly");

  std::filesystem::remove_all(os::to_path(dir), ec);
}

void test_refusals_vram_skip_and_contradiction() {
  const auto baked = make_baked(1);
  const std::vector<plan::OffloadPlan> cands = {plan::make_uniform_plan(
      2, true, 4, 4, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false)};
  const exec::TransferProbeSizes t_sizes{1e5, 1e6, 0};
  const exec::ResidencyProbeSizes r_sizes{1e5, 1e6, 1e5, 1e6};
  const auto scopes =
      exec::collect_scopes_to_measure(baked, cands, test_layer_work, 4, 64, plan::PassDtypes{}, t_sizes, r_sizes, true);

  // 1. VRAM skip refuses cleanly naming scopes_skipped_for_vram and missing_scopes.
  {
    auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops.measure_kernel = [](const plan::KernelScope& s, int rows, int, int repeats, uint64_t) {
      exec::ProbePointResult r;
      if (s.kernel == "flash_attn_bf16" && rows >= 4) {
        r.vram_skipped = true;
        r.error = "OOM";
        return r;
      }
      r.ok = true;
      r.sample_count = repeats;
      r.min_ms = 0.1 * rows;
      r.max_ms = 0.12 * rows;
      return r;
    };
    plan::SpeedTable speed;
    exec::StartupMeasurementReport rep;
    exec::StartupMeasurementOptions opts;
    check(!exec::run_startup_measurement(scopes, ops, opts, &speed, &rep), "VRAM skip causes strict refusal");
    check(!rep.ok && !rep.scopes_skipped_for_vram.empty(), "scopes_skipped_for_vram recorded");
    check(rep.refusal_reason.find("flash_attn_bf16") != std::string::npos,
          "refusal names the exact skipped/missing kernel scope");
  }

  // 2. Physical contradiction (larger work strictly faster than smaller work: rule (a) violation) refuses.
  {
    auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops.measure_kernel = [](const plan::KernelScope& s, int rows, int, int repeats, uint64_t) {
      exec::ProbePointResult r;
      r.ok = true;
      r.sample_count = repeats;
      if (s.kernel == "gemm_bf16") {
        // Every adjacent pair breaks rule (a) (10 -> 5 -> 1 ms), invalidating all bounds.
        r.min_ms = (rows == 1) ? 10.0 : (rows == 2 ? 5.0 : 0.9);
        r.max_ms = (rows == 1) ? 11.0 : (rows == 2 ? 6.0 : 1.0);
      } else {
        r.min_ms = 0.1 * rows;
        r.max_ms = 0.12 * rows;
      }
      return r;
    };
    plan::SpeedTable speed;
    exec::StartupMeasurementReport rep;
    exec::StartupMeasurementOptions opts;
    check(!exec::run_startup_measurement(scopes, ops, opts, &speed, &rep),
          "rule(a) physical contradiction invalidating series refuses");
    check(!rep.contradictions.empty() && !rep.measured_time_diffs.empty(),
          "SeriesContradiction and MeasuredTimeDiff recorded");
  }

  // 3. Default-OFF check: use_new_planner() defaults to false.
  check(!plan::use_new_planner(), "FLYX_USE_NEW_PLANNER defaults OFF");
}

void test_section_11b_rules() {
  // ABI 90 compatibility helper checks.
  flyx_backend_api old_api{};
  old_api.abi_version = 89u;
  old_api.struct_size = sizeof(flyx_backend_api);
  check(!flyx_backend_has_startup_probe(&old_api), "ABI 89 lacks startup probe");
  flyx_backend_api new_api{};
  new_api.abi_version = FLYX_BACKEND_ABI_VERSION;
  new_api.struct_size = sizeof(flyx_backend_api);
  check(!flyx_backend_has_startup_probe(&new_api), "ABI 90 with null pointers returns false");
  auto dummy_q = [](flyx_bmodel*, flyx_startup_switch_info*) { return 0; };
  auto dummy_e = [](int32_t, flyx_startup_point_result*) { return 0; };
  auto dummy_p = [](int32_t, int32_t, uint64_t, int32_t, flyx_startup_point_result*) { return 0; };
  auto dummy_s = [](flyx_bmodel*, const flyx_startup_stage_req*, flyx_startup_stages_result*) { return 0; };
  auto dummy_c = [](flyx_bmodel*, int32_t, int32_t, int32_t, int32_t, flyx_startup_point_result*) { return 0; };
  auto dummy_g = [](flyx_bmodel*, int32_t, flyx_startup_point_result*) { return 0; };
  new_api.startup_query_switches = dummy_q;
  new_api.startup_measure_event_overhead = dummy_e;
  new_api.startup_measure_pcie = dummy_p;
  new_api.startup_measure_stages = dummy_s;
  new_api.startup_measure_cpu_moe = dummy_c;
  new_api.startup_measure_graph_capture = dummy_g;
  check(flyx_backend_has_startup_probe(&new_api), "ABI 90 with full probe table returns true");

  const auto baked = make_baked(2);
  const std::vector<plan::OffloadPlan> cands = {plan::make_uniform_plan(
      2, true, 4, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false)};
  const exec::TransferProbeSizes t_sizes{256.0 * 1024.0, 2.0 * 1024.0 * 1024.0, 8.0 * 1024.0 * 1024.0};
  const exec::ResidencyProbeSizes r_sizes{256.0 * 1024.0, 4.0 * 1024.0 * 1024.0, 256.0 * 1024.0,
                                          4.0 * 1024.0 * 1024.0};
  const auto scopes =
      exec::collect_scopes_to_measure(baked, cands, test_layer_work, 8, 256, plan::PassDtypes{}, t_sizes, r_sizes, true);

  // Rule 1: healthy measure_block_stages passes block-sum validation.
  {
    auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    std::vector<int> probed_rows;
    ops.measure_block_stages = [&](const plan::KernelScope&, const std::vector<std::string>& stages, int rows,
                                   int ctx, int repeats, uint64_t) {
      probed_rows.push_back(rows);
      exec::BlockStageSample s;
      s.ok = true;
      s.sample_count = repeats;
      double total_min = 0.0, total_max = 0.0;
      for (const auto& sid : stages) {
        const double base = (sid == "attn_gpu" ? 0.1 * rows + 0.001 * ctx : 0.08 * rows);
        s.stages.push_back({sid, base, base * 1.1, repeats});
        total_min += base;
        total_max += base * 1.1;
      }
      s.block_min_ms = total_min;
      s.block_max_ms = total_max;
      s.sum_min_ms = total_min;
      s.sum_max_ms = total_max;
      s.max_sum_diff_ms = 0.002;
      return s;
    };
    plan::SpeedTable speed;
    exec::StartupMeasurementReport rep;
    exec::StartupMeasurementOptions opts;
    opts.repeats = 3;
    check(exec::run_startup_measurement(scopes, ops, opts, &speed, &rep),
          "Rule 1 healthy block stage sample succeeds");
    check(!rep.stage_sum_checks.empty(), "Rule 1 records stage_sum_checks");
    check(!probed_rows.empty() && probed_rows.front() < probed_rows.back() &&
              std::is_sorted(probed_rows.begin(), probed_rows.end()),
          "all block and context probes at one width reuse its placement before widening");
  }

  // Rule 1 refusal: stage sum mismatch against block_total_ms.
  {
    auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops.measure_block_stages = [](const plan::KernelScope&, const std::vector<std::string>& stages, int rows,
                                  int ctx, int repeats, uint64_t) {
      exec::BlockStageSample s;
      s.ok = true;
      s.sample_count = repeats;
      double total_min = 0.0, total_max = 0.0;
      for (const auto& sid : stages) {
        const double base = 0.1 * rows + 0.001 * ctx;
        s.stages.push_back({sid, base, base * 1.05, repeats});
        total_min += base;
        total_max += base * 1.05;
      }
      s.block_min_ms = total_min + 2.5;
      s.block_max_ms = total_max + 2.5;
      s.sum_min_ms = total_min;
      s.sum_max_ms = total_max;
      s.max_sum_diff_ms = 2.5;
      return s;
    };
    plan::SpeedTable speed;
    exec::StartupMeasurementReport rep;
    exec::StartupMeasurementOptions opts;
    opts.repeats = 3;
    check(!exec::run_startup_measurement(scopes, ops, opts, &speed, &rep),
          "Rule 1 stage sum mismatch refuses strictly");
    check(rep.refusal_reason.find("sum mismatch") != std::string::npos,
          "Rule 1 refusal mentions block stage sum mismatch");
  }

  // Optional scopes (hand plan): the same mismatch is advisory only — the load proceeds, the missing
  // scopes and machine load are reported, and nothing is persisted from a partial table.
  {
    auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops.measure_block_stages = [](const plan::KernelScope&, const std::vector<std::string>& stages, int rows,
                                  int ctx, int repeats, uint64_t) {
      exec::BlockStageSample s;
      s.ok = true;
      s.sample_count = repeats;
      double total_min = 0.0, total_max = 0.0;
      for (const auto& sid : stages) {
        const double base = 0.1 * rows + 0.001 * ctx;
        s.stages.push_back({sid, base, base * 1.05, repeats});
        total_min += base;
        total_max += base * 1.05;
      }
      s.block_min_ms = total_min + 2.5;
      s.block_max_ms = total_max + 2.5;
      s.sum_min_ms = total_min;
      s.sum_max_ms = total_max;
      s.max_sum_diff_ms = 2.5;
      return s;
    };
    plan::SpeedTable speed;
    exec::StartupMeasurementReport rep;
    exec::StartupMeasurementOptions opts;
    opts.repeats = 3;
    opts.scopes_optional = true;
    check(exec::run_startup_measurement(scopes, ops, opts, &speed, &rep) && rep.ok && !rep.missing_scopes.empty(),
          "optional scopes: a failing block sample loads with the scopes reported missing");
    check(rep.refusal_reason.find("optional") != std::string::npos &&
              rep.refusal_reason.find("machine load") != std::string::npos &&
              rep.refusal_reason.find("mismatch") != std::string::npos,
          "optional refusal names the scope diff and the machine load: " + rep.refusal_reason);
  }

  // Rule 5 refusal: KV crossed off device during context-dependent stage measurement.
  {
    auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops.measure_block_stages = [](const plan::KernelScope&, const std::vector<std::string>& stages, int rows,
                                  int ctx, int repeats, uint64_t) {
      exec::BlockStageSample s;
      s.ok = true;
      s.sample_count = repeats;
      s.crossed_kv_boundary = (ctx > 0);
      double total = 0.0;
      for (const auto& sid : stages) {
        const double base = 0.1 * rows + 0.001 * ctx;
        s.stages.push_back({sid, base, base, repeats});
        total += base;
      }
      s.block_min_ms = s.block_max_ms = s.sum_min_ms = s.sum_max_ms = total;
      return s;
    };
    plan::SpeedTable speed;
    exec::StartupMeasurementReport rep;
    exec::StartupMeasurementOptions opts;
    check(!exec::run_startup_measurement(scopes, ops, opts, &speed, &rep),
          "Rule 5 crossed KV boundary refuses cleanly");
    check(rep.refusal_reason.find("KV boundary") != std::string::npos,
          "Rule 5 refusal mentions KV boundary");
  }

  // Rule 4 refusal: residency returning identical bytes across both deltas (< 2 distinct points).
  {
    auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops.measure_residency = [](plan::ResidencySeries::Direction, double, int repeats) {
      exec::ProbePointResult r;
      r.ok = true;
      r.sample_count = repeats;
      r.measured_bytes = 256.0 * 1024.0;
      r.min_ms = 0.5;
      r.max_ms = 0.6;
      return r;
    };
    plan::SpeedTable speed;
    exec::StartupMeasurementReport rep;
    exec::StartupMeasurementOptions opts;
    check(!exec::run_startup_measurement(scopes, ops, opts, &speed, &rep),
          "Rule 4 single-byte residency measurement refuses cleanly");
    check(rep.refusal_reason.find("distinct real deltas") != std::string::npos,
          "Rule 4 refusal reports fewer than 2 distinct residency points");
  }

  // Multiple requested sizes may land on one page-aligned split. Distinct actual points still price the series.
  {
    auto rounded = scopes;
    rounded.residency_shrink_bytes = rounded.residency_grow_bytes = {1.0, 2.0, 3.0};
    auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops.measure_residency = [](plan::ResidencySeries::Direction, double bytes, int repeats) {
      exec::ProbePointResult r;
      r.ok = true;
      r.sample_count = repeats;
      r.measured_bytes = bytes < 3.0 ? 2.0 : 4.0;
      r.min_ms = r.max_ms = r.measured_bytes;
      return r;
    };
    plan::SpeedTable speed;
    exec::StartupMeasurementReport report;
    check(exec::run_startup_measurement(rounded, ops, {}, &speed, &report),
          "two distinct rounded deltas satisfy the residency coverage check: " + report.refusal_reason);
  }

  // Rule 6: row-switched kernels receive active row subsets on each side of the boundary.
  {
    auto switched_lw = [](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork w = *test_layer_work(layer, in);
      if (in.shape.rows <= FLYX_MAX_ROWS) w.stages[1].kernel = "cuda_attn_gpu_decode";
      else w.stages[1].kernel = "cuda_attn_gpu_prefill";
      return w;
    };
    const auto sw_scopes = exec::collect_scopes_to_measure(
        baked, cands, switched_lw, 32, 128, plan::PassDtypes{}, t_sizes, r_sizes, false, 32);
    bool found_dec = false, found_pre = false;
    for (const auto& ke : sw_scopes.kernels) {
      if (ke.scope.kernel == "cuda_attn_gpu_decode") {
        found_dec = true;
        for (int r : ke.rows) check(r <= FLYX_MAX_ROWS, "decode scope restricted to r <= 16");
      } else if (ke.scope.kernel == "cuda_attn_gpu_prefill") {
        found_pre = true;
        for (int r : ke.rows) check(r > FLYX_MAX_ROWS, "prefill scope restricted to r > 16");
      }
    }
    check(found_dec && found_pre, "Rule 6 emits distinct decode and prefill attention KernelScopes");

    auto gdn_lw = [](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork w;
      w.valid = true;
      const int gmax = in.shape.gdn_round_max_rows > 0 ? in.shape.gdn_round_max_rows : FLYX_MAX_ROWS;
      interfaces::WorkStage s;
      s.stage_id = (in.shape.rows <= gmax) ? "gdn_round" : "gdn_conv";
      s.kernel = (in.shape.rows <= gmax) ? "cuda_gdn_round" : "cuda_gdn_conv";
      s.device = interfaces::WorkStage::Device::gpu;
      s.bytes = 1024.0 * in.shape.rows;
      w.stages.push_back(s);
      return w;
    };
    const auto gdn_scopes = exec::collect_scopes_to_measure(
        baked, cands, gdn_lw, 32, 0, plan::PassDtypes{}, t_sizes, r_sizes, false, 32, 8);
    bool found_gr = false, found_gc = false;
    for (const auto& ke : gdn_scopes.kernels) {
      if (ke.scope.kernel == "cuda_gdn_round") {
        found_gr = true;
        for (int r : ke.rows) check(r <= 8, "gdn_round restricted to r <= gdn_round_max_rows (8)");
      } else if (ke.scope.kernel == "cuda_gdn_conv") {
        found_gc = true;
        for (int r : ke.rows) check(r > 8, "gdn_conv starts at r > gdn_round_max_rows (16+)");
      }
    }
    check(found_gr && found_gc, "gdn_round_max_rows splits GDN round vs conv scopes accurately");
  }

  // Items 8a/8b/8c & 9: spread noise filtering, preserved PR1 upper bounds, branch edges, and 2-sample large residency.
  {
    // 8a + 8c: Noise within recorded spread is filtered from contradictions, but PR1 interval_b_dropped upper bound holds.
    plan::SpeedTable st;
    plan::MeasurementSeries noise_ms;
    noise_ms.varies = plan::MeasurementSeries::Varies::rows;
    noise_ms.kernel = "cuda_hc_mix";
    noise_ms.precision = FLYX_DT_BF16;
    noise_ms.device = interfaces::WorkStage::Device::gpu;
    noise_ms.dims.hidden = 1024;
    noise_ms.points = {
        {512, 0, 0, 100.0, 0.149, 0.152, 3},
        {1024, 0, 0, 200.0, 0.307, 0.310, 3},  // +1.0% rate excess, inside scaled spread 2*(0.003)+0.003+0.002
    };
    std::string diag;
    check(plan::insert_measurement_series(st, noise_ms, &diag), "insert noisy series");
    const auto idx = plan::build_measurement_series_index(st);
    check(idx.size() == 1 && idx[0].contradictions.empty(),
          "Item 8a: Rule(b) jitter within recorded [min, max] spread drops from contradictions");
    check(idx[0].interval_b_dropped.size() == 1 && idx[0].interval_b_dropped[0] == 1,
          "Item 8c: PR1 interval_b_dropped still set (upper bound never weakened)");
    const auto b_mid = plan::evaluate_two_rule_series_bound(idx[0], 150.0);
    check(b_mid.ok && std::abs(b_mid.bound_ms - 0.310) < 1e-6,
          "Item 8c: dropped Rule(b) interval uses Rule(a) cap t(x) <= hi.max_ms");

    // Genuine out-of-spread contradiction still reports AND preserves PR1 Rule(a) cap.
    plan::SpeedTable st_bad;
    plan::MeasurementSeries bad_ms = noise_ms;
    bad_ms.points = {
        {16, 0, 0, 100.0, 1.00, 1.02, 3},
        {32, 0, 0, 200.0, 3.00, 3.10, 3},  // +47% jump well outside spread
    };
    check(plan::insert_measurement_series(st_bad, bad_ms, &diag), "insert defective series");
    const auto bad_idx = plan::build_measurement_series_index(st_bad);
    check(bad_idx.size() == 1 && bad_idx[0].contradictions.size() == 1,
          "Item 8a/8c: out-of-spread Rule(b) jump still reported as defect");
    const auto b_bad = plan::evaluate_two_rule_series_bound(bad_idx[0], 150.0);
    check(b_bad.ok && std::abs(b_bad.bound_ms - 3.10) < 1e-6,
          "Item 8c: surviving violation keeps PR1 conservative Rule(a) cap");

    // Item 8b: QSA token_budget (2048) + moe_router split + CPU L3 working-set split & BranchPoints.
    plan::BakedState b2;
    b2.cpu_threads = 8;
    b2.shared_row_buffers = 64;
    b2.residency.push_back({true, 8, 4096});
    b2.layer_static.push_back({16, 2, 1024.0});
    std::vector<plan::OffloadPlan> c2{plan::make_uniform_plan(
        1, true, 8, 64, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass, false)};
    auto lw_8b = [](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork w;
      w.valid = true;
      interfaces::LayerDims d;
      d.hidden = 1024;
      d.n_heads = 8;
      d.n_kv = 2;
      d.head_dim = 64;
      d.qsa_keep = 32;
      d.qsa_group = 64;  // token_budget = 2048
      d.n_experts = 16;
      d.top_k = 2;
      const int sw = std::max(FLYX_MAX_ROWS + 1, in.shape.moe_prefill_min_rows);
      interfaces::WorkStage mr{"moe_router", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16,
                               (in.shape.rows < sw) ? "cuda_moe_router_decode" : "cuda_moe_router_prefill",
                               1024.0 * in.shape.rows, 1024.0 * in.shape.rows};
      mr.dims = d;
      w.stages.push_back(mr);

      const int ctx_eff = std::min(in.shape.context_pos + 1, d.qsa_keep * d.qsa_group);
      interfaces::WorkStage ag{"attn_gpu", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16,
                               (in.shape.context_pos > 2048) ? "cuda_qsa_attn_gpu_prefill" : "cuda_attn_gpu_prefill",
                               1024.0 * in.shape.rows, 1024.0 * in.shape.rows * ctx_eff};
      ag.dims = d;
      w.stages.push_back(ag);

      const int cold_active = std::min(8, in.shape.rows * 2);  // 2..16 -> crosses 8 MiB at r=2..4
      interfaces::WorkStage mc{"moe_cpu", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "cpu_moe",
                               double(cold_active) * (2.0 * 1024.0 * 1024.0), 1e6 * in.shape.rows};
      mc.dims = d;
      w.stages.push_back(mc);
      return w;
    };
    const exec::HardwareCacheInfo hw2{32ull << 20, 9ull << 20};
    const auto sc8b = exec::collect_scopes_to_measure(b2, c2, lw_8b, 64, 16384, plan::PassDtypes{}, t_sizes, r_sizes,
                                                      false, 32, 8, hw2);
    bool saw_rdec = false, saw_rpre = false, saw_qsa_sparse = false, saw_l3_split = false;
    for (const auto& ke : sc8b.kernels) {
      if (ke.scope.kernel == "cuda_moe_router_decode") saw_rdec = true;
      if (ke.scope.kernel == "cuda_moe_router_prefill") saw_rpre = true;
      if (ke.scope.kernel == "cuda_qsa_attn_gpu_prefill") {
        saw_qsa_sparse = true;
        check(!ke.context_points.empty() && ke.context_points.front() > 2048,
              "Item 8b: sparse QSA scope restricted strictly to ctx > token_budget (2048)");
      }
      if (ke.scope.kernel == "cpu_moe_l3") saw_l3_split = true;
    }
    check(saw_rdec && saw_rpre, "Item 8b: moe_router split into decode and prefill scopes");
    check(saw_qsa_sparse, "Item 8b: QSA sparse attention scope discovered across ctx > token_budget");
    check(saw_l3_split, "Item 8b: cpu_moe split at host L3 working-set boundary");
    bool bp_qsa = false, bp_l3 = false;
    for (const auto& bp : sc8b.branch_points) {
      if (bp.kind == "qsa_token_budget" && bp.threshold == 2049) bp_qsa = true;
      if (bp.kind == "cache_l3" && bp.scope_split) bp_l3 = true;
    }
    check(bp_qsa && bp_l3, "Item 8b: BranchPoints report QSA token_budget and CPU L3 edge");

    // Item 9: large residency delta = 2 samples succeeds on both cold run and cache reload.
    auto ops9 = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops9.measure_residency = [&](plan::ResidencySeries::Direction, double bytes, int repeats) {
      exec::ProbePointResult r;
      r.ok = true;
      r.measured_bytes = bytes;
      r.sample_count = (bytes > r_sizes.small_shrink_bytes * 1.5) ? 2 : repeats;
      r.min_ms = 0.001 * bytes / (1024.0 * 1024.0);
      r.max_ms = r.min_ms * 1.05;
      return r;
    };
    const std::string cdir =
        (std::filesystem::temp_directory_path() / "flyx_startup_item9_cache").string();
    std::error_code ec9;
    std::filesystem::remove_all(os::to_path(cdir), ec9);
    exec::StartupMeasurementOptions o9;
    o9.repeats = 3;
    o9.cache_dir = cdir;
    o9.persist_on_success = true;
    plan::SpeedTable sp9;
    exec::StartupMeasurementReport rep9;
    check(exec::run_startup_measurement(scopes, ops9, o9, &sp9, &rep9) && rep9.ok && rep9.saved_to_cache,
          "Item 9: 2-sample large residency succeeds cold run: " + rep9.refusal_reason);
    plan::SpeedTable sp9w;
    exec::StartupMeasurementReport rep9w;
    check(exec::run_startup_measurement(scopes, ops9, o9, &sp9w, &rep9w) && rep9w.ok && rep9w.loaded_from_cache &&
              rep9w.scopes_measured == 0,
          "Item 9: 2-sample large residency reloads cleanly from cache with 0 re-probes");

    // Rev-4 Section 11b: verify per-segment 2-point endpoints around branch points (gdn_round_max_rows=8 -> 8 & 9,
    // FLYX_MAX_ROWS=16 -> 16 & 17, moe_prefill_min_rows=32 -> 31 & 32, qsa_budget=2048 -> 2048 & 2049)
    // and spread_ms persistence across startup cache save/load!
    auto has_row = [&](int r) {
      return std::find(sc8b.rows.begin(), sc8b.rows.end(), r) != sc8b.rows.end();
    };
    auto has_ctx = [&](int c) {
      return std::find(sc8b.context_points.begin(), sc8b.context_points.end(), c) != sc8b.context_points.end();
    };
    check(has_row(8) && has_row(9) && has_row(16) && has_row(17) && has_row(31) && has_row(32),
          "Rev-4 11b: startup row ladder places both ends of every queryable segment (8/9, 16/17, 31/32)");
    check(has_ctx(2048) && has_ctx(2049),
          "Rev-4 11b: startup context ladder places both ends of QSA token_budget segment (2048/2049)");
    check(sp9w.sync_ms.spread_ms >= 0.0 && sp9w.copy_start_ms.spread_ms >= 0.0 &&
              sp9w.graph_capture_ms.spread_ms >= 0.0,
          "Rev-4 11b: fixed-cost spread_ms persists cleanly across cache save/reload");
    std::filesystem::remove_all(os::to_path(cdir), ec9);
  }
}

void test_section5_r5_measurements_and_non_extrapolation() {
  // 1. Full ABI compatibility and concurrent RAM probe hook check.
  flyx_backend_api abi90{};
  abi90.abi_version = 90u;
  abi90.struct_size = offsetof(flyx_backend_api, startup_measure_graph_capture) +
                      sizeof(abi90.startup_measure_graph_capture);
  check(flyx_backend_abi_compatible(&abi90) == 0, "the combined ABI rejects the old table");
  check(!flyx_backend_has_concurrent_ram_probe(&abi90), "ABI 90 reports no concurrent RAM probe");
  flyx_backend_api current{};
  current.abi_version = FLYX_BACKEND_ABI_VERSION;
  current.struct_size = sizeof(flyx_backend_api);
  check(flyx_backend_abi_compatible(&current) != 0, "Current ABI compatible");
  check(!flyx_backend_has_concurrent_ram_probe(&current), "Current ABI null concurrent RAM probe returns false");
  current.startup_measure_concurrent_ram = [](int32_t, uint64_t, int32_t, int32_t,
                                            flyx_startup_concurrent_ram_result*) { return 0; };
  check(flyx_backend_has_concurrent_ram_probe(&current) != 0, "Current ABI populated concurrent RAM probe returns true");

  // 2. 3-size copy linearity check + concurrent RAM measurement & cache persistence + non-extrapolation.
  const auto baked = make_baked(2);
  const std::vector<plan::OffloadPlan> cands = {plan::make_uniform_plan(
      2, true, 4, 32, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false)};
  exec::TransferProbeSizes t_sizes;
  t_sizes.tiny_activation_bytes = 4096.0;
  t_sizes.single_expert_bytes = 4.0 * 1024.0 * 1024.0;
  t_sizes.single_layer_bytes = 16.0 * 1024.0 * 1024.0;
  t_sizes.max_batch_bytes = 64.0 * 1024.0 * 1024.0;
  const exec::ResidencyProbeSizes r_sizes{256.0 * 1024.0, 4.0 * 1024.0 * 1024.0, 256.0 * 1024.0,
                                          4.0 * 1024.0 * 1024.0};
  const auto scopes =
      exec::collect_scopes_to_measure(baked, cands, test_layer_work, 32, 256, plan::PassDtypes{}, t_sizes, r_sizes, true);
  check(scopes.measure_concurrent_ram && scopes.concurrent_ram_probe_bytes >= (16ull << 20),
        "collect_scopes_to_measure schedules concurrent RAM probe");
  check(scopes.transfer_bytes.size() >= 4 && scopes.transfer_bytes.front() <= 4096.0,
        "3+ size copy ladder starts at tiny activation message (<= 4 KiB)");
  auto has_r = [&](int r) { return std::find(scopes.rows.begin(), scopes.rows.end(), r) != scopes.rows.end(); };
  check(has_r(8) && has_r(9) && has_r(16) && has_r(17) && has_r(31) && has_r(32),
        "crossover boundaries 8/9, 16/17, 31/32 always placed in row ladder");

  auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
  int cram_calls = 0;
  ops.measure_concurrent_ram = [&](plan::HostMemoryClass mc, uint64_t bytes, int thr,
                                   int repeats) -> std::optional<plan::ConcurrentRamProfile> {
    ++cram_calls;
    plan::ConcurrentRamProfile cp;
    cp.memory_class = mc;
    cp.cpu_threads = thr;
    cp.probe_bytes = double(bytes);
    cp.cpu_solo_bytes_per_ms = 40e6;
    cp.dma_h2d_solo_bytes_per_ms = (mc == plan::HostMemoryClass::pinned) ? 24e6 : 12e6;
    cp.dma_d2h_solo_bytes_per_ms = (mc == plan::HostMemoryClass::pinned) ? 22e6 : 11e6;
    cp.concurrent_cpu_bytes_per_ms = 28e6;
    cp.concurrent_dma_h2d_bytes_per_ms = (mc == plan::HostMemoryClass::pinned) ? 18e6 : 9e6;
    cp.concurrent_dma_d2h_bytes_per_ms = (mc == plan::HostMemoryClass::pinned) ? 17e6 : 8e6;
    cp.concurrent_h2d_with_d2h_bytes_per_ms = (mc == plan::HostMemoryClass::pinned) ? 20e6 : 10e6;
    cp.concurrent_d2h_with_h2d_bytes_per_ms = (mc == plan::HostMemoryClass::pinned) ? 19e6 : 9e6;
    cp.sample_count = repeats;
    cp.scope = "mock_cram";
    return cp;
  };
  const std::string cdir =
      (std::filesystem::temp_directory_path() / "flyx_startup_r5_cache").string();
  std::error_code ec;
  std::filesystem::remove_all(os::to_path(cdir), ec);

  exec::StartupMeasurementOptions opts;
  opts.repeats = 3;
  opts.cache_dir = cdir;
  opts.persist_on_success = true;
  opts.cache_id.gpu_name = "TestGPU";
  opts.cache_id.driver_version = "drv1";
  opts.cache_id.backend_name = "cuda";
  opts.cache_id.backend_build = "r5";

  plan::SpeedTable sp_cold;
  exec::StartupMeasurementReport rep_cold;
  check(exec::run_startup_measurement(scopes, ops, opts, &sp_cold, &rep_cold) && rep_cold.ok,
        "R5 cold startup measurement succeeds: " + rep_cold.refusal_reason);
  check(cram_calls == 2 && sp_cold.concurrent_ram_profiles.size() == 2 &&
            rep_cold.concurrent_ram_profiles.size() == 2,
        "concurrent RAM probe measures both pinned and pageable classes");
  check(rep_cold.copy_linearity_checks.size() == 4,
        "3-size copy linearity check runs for all 4 (H2D|D2H) x (pinned|pageable) classes");
  check(rep_cold.residency_deltas.size() == 4,
        "2-delta residency probe records all 4 (small/large x shrink/grow) delta records");

  // Reload from cache: concurrent_ram_profiles persist with 0 re-probes!
  cram_calls = 0;
  plan::SpeedTable sp_warm;
  exec::StartupMeasurementReport rep_warm;
  check(exec::run_startup_measurement(scopes, ops, opts, &sp_warm, &rep_warm) && rep_warm.ok &&
            rep_warm.loaded_from_cache && cram_calls == 0 && sp_warm.concurrent_ram_profiles.size() == 2,
        "concurrent_ram_profiles round-trip cleanly through startup cache JSON");

  // Regression: two-rule non-extrapolation refuses strictly below first_healthy and above last_healthy!
  const plan::TimeSource ts(sp_warm, plan::BatchKind::single);
  const auto pcie_below = ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d,
                                              plan::HostMemoryClass::pinned, 128.0);
  const auto pcie_above = ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d,
                                              plan::HostMemoryClass::pinned, 128.0 * 1024.0 * 1024.0);
  const auto pcie_mid = ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d,
                                            plan::HostMemoryClass::pinned, 8.0 * 1024.0 * 1024.0);
  check(!pcie_below.ok && !pcie_above.ok && pcie_mid.ok,
        "two-rule non-extrapolation refuses < first_healthy (128 B) and > last_healthy (128 MiB) while pricing interior");
  const auto res_below = ts.residency_change_ms(plan::ResidencySeries::Direction::shrink, 1024.0);
  const auto res_above = ts.residency_change_ms(plan::ResidencySeries::Direction::shrink, 16.0 * 1024.0 * 1024.0);
  const auto res_mid = ts.residency_change_ms(plan::ResidencySeries::Direction::shrink, 1024.0 * 1024.0);
  check(!res_below.ok && !res_above.ok && res_mid.ok,
        "residency series refuses < first_healthy and > last_healthy while pricing interior");
  std::filesystem::remove_all(os::to_path(cdir), ec);

  // 3. Section 11b Rule 10: backend-reported graph widths (e.g. 2, 3, 4, 6, 8, 16) flow into scopes.rows
  //    AND executed_kernel mismatch against declared layer_work kernel refuses strictly!
  {
    exec::HardwareCacheInfo hw_r10;
    hw_r10.reported_rows = {1, 2, 3, 4, 6, 8, 16};
    const auto sc_r10 = exec::collect_scopes_to_measure(baked, cands, test_layer_work, 32, 256, plan::PassDtypes{},
                                                        t_sizes, r_sizes, true, 0, 0, hw_r10);
    auto has_r10 = [&](int r) {
      return std::find(sc_r10.rows.begin(), sc_r10.rows.end(), r) != sc_r10.rows.end();
    };
    check(has_r10(2) && has_r10(3) && has_r10(4) && has_r10(6) && has_r10(8) && has_r10(16),
          "Rule 10: backend-reported graph widths (2/3/4/6/8/16) flow directly into scopes.rows");

    auto ops_bad_k = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops_bad_k.measure_block_stages = [](const plan::KernelScope&, const std::vector<std::string>& stages, int rows,
                                        int ctx, int repeats, uint64_t) {
      exec::BlockStageSample s;
      s.ok = true;
      s.sample_count = repeats;
      double tot = 0.0;
      for (const auto& sid : stages) {
        const double base = 0.1 * rows + 0.001 * ctx;
        exec::BlockStageSample::Stage st;
        st.stage_id = sid;
        st.min_ms = base;
        st.max_ms = base * 1.05;
        st.sample_count = repeats;
        st.executed_kernel = (rows == 9) ? "wrong_dispatched_kernel" : "";
        s.stages.push_back(std::move(st));
        tot += base;
      }
      s.block_min_ms = s.sum_min_ms = tot;
      s.block_max_ms = s.sum_max_ms = tot * 1.05;
      s.max_sum_diff_ms = 0.001;
      return s;
    };
    plan::SpeedTable sp_bad;
    exec::StartupMeasurementReport rep_bad;
    exec::StartupMeasurementOptions o_bad;
    o_bad.repeats = 3;
    check(!exec::run_startup_measurement(sc_r10, ops_bad_k, o_bad, &sp_bad, &rep_bad),
          "Rule 10: executed_kernel mismatch against declared layer_work kernel refuses strictly");
    check(rep_bad.refusal_reason.find("Rule 10 kernel mismatch") != std::string::npos,
          "Rule 10: refusal names executed vs declared kernel mismatch");
  }
}

void test_one_stage_one_axis_and_per_model_cache() {
  // 1. One stage, one axis + all 3 MoE cold paths + max_pcie_stage_bytes + no (rows,ctx) dedup.
  {
    plan::BakedState baked;
    baked.residency = {plan::LayerResidency{true, 0, 256}};
    baked.layer_static = {plan::LayerStatic{16, 4, 0, 0, false, false, false, std::nullopt, std::nullopt,
                                            std::nullopt, false, 0.0}};
    baked.shared_row_buffers = 16;
    baked.cpu_threads = 4;

    interfaces::LayerDims moe_dims;
    moe_dims.hidden = 256;
    moe_dims.inter = 512;
    moe_dims.n_heads = 4;
    moe_dims.n_kv = 4;
    moe_dims.head_dim = 64;
    moe_dims.n_experts = 16;
    moe_dims.top_k = 4;
    moe_dims.expert_inter = 128;

    auto moe_lw = [moe_dims](int layer, const interfaces::LayerWorkInput& raw) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      lw.rows = raw.shape.rows;
      lw.context_pos = raw.shape.context_pos;
      const int r = raw.shape.rows;
      const double one_pair_flops = 6.0 * double(moe_dims.hidden) * double(moe_dims.expert_inter);
      const double total_pairs = double(r) * double(moe_dims.top_k);
      if (raw.placement.cold_path == interfaces::ColdExpertPath::cpu) {
        // Zero GPU experts -> moe_gpu_act on bytes axis (NEVER 0-FLOP on moe_gpu!) + full cpu_moe.
        interfaces::WorkStage act;
        act.stage_id = "moe_gpu_act";
        act.kernel = "cuda_moe_gpu_act";
        act.device = interfaces::WorkStage::Device::gpu;
        act.precision = FLYX_DT_BF16;
        act.bytes = 2.0 * double(r) * double(moe_dims.hidden) * 2.0;
        act.flops = 0.0;
        act.work_axis = interfaces::WorkStage::WorkAxis::bytes;
        act.dims = moe_dims;
        lw.stages.push_back(act);

        interfaces::WorkStage cm;
        cm.stage_id = "moe_cpu";
        cm.kernel = "cpu_moe";
        cm.device = interfaces::WorkStage::Device::cpu;
        cm.precision = FLYX_DT_BF16;
        cm.bytes = total_pairs * 1024.0;
        cm.flops = total_pairs * one_pair_flops;
        cm.work_axis = interfaces::WorkStage::WorkAxis::flops;
        cm.dims = moe_dims;
        lw.stages.push_back(cm);
      } else if (raw.placement.cold_path == interfaces::ColdExpertPath::gpu_and_cpu) {
        // Half share: 0.5 pairs on GPU, 0.5 pairs on CPU + PCIe gather.
        interfaces::WorkStage h2d;
        h2d.stage_id = "moe_cold_h2d";
        h2d.device = interfaces::WorkStage::Device::pcie_h2d;
        h2d.precision = FLYX_DT_BF16;
        h2d.bytes = double(r) * 20.0 * 1024.0 * 1024.0;  // larger than TransferProbeSizes::max_batch_bytes!
        h2d.pinned_host = true;
        h2d.work_axis = interfaces::WorkStage::WorkAxis::bytes;
        h2d.dims = moe_dims;
        lw.stages.push_back(h2d);

        interfaces::WorkStage mg;
        mg.stage_id = "moe_gpu";
        mg.kernel = "cuda_moe_gpu_decode";
        mg.device = interfaces::WorkStage::Device::gpu;
        mg.precision = FLYX_DT_BF16;
        mg.bytes = 4096.0 * double(r);
        mg.flops = 0.5 * total_pairs * one_pair_flops;
        mg.work_axis = interfaces::WorkStage::WorkAxis::flops;
        mg.dims = moe_dims;
        lw.stages.push_back(mg);

        interfaces::WorkStage cm;
        cm.stage_id = "moe_cpu";
        cm.kernel = "cpu_moe";
        cm.device = interfaces::WorkStage::Device::cpu;
        cm.precision = FLYX_DT_BF16;
        cm.bytes = 0.5 * total_pairs * 1024.0;
        cm.flops = 0.5 * total_pairs * one_pair_flops;
        cm.work_axis = interfaces::WorkStage::WorkAxis::flops;
        cm.dims = moe_dims;
        lw.stages.push_back(cm);
      } else {
        // gpu_reads_ram: full pairs on GPU + large PCIe gather.
        interfaces::WorkStage h2d;
        h2d.stage_id = "moe_cold_h2d";
        h2d.device = interfaces::WorkStage::Device::pcie_h2d;
        h2d.precision = FLYX_DT_BF16;
        h2d.bytes = double(r) * 40.0 * 1024.0 * 1024.0;  // 160 MiB at r=4
        h2d.pinned_host = true;
        h2d.work_axis = interfaces::WorkStage::WorkAxis::bytes;
        h2d.dims = moe_dims;
        lw.stages.push_back(h2d);

        interfaces::WorkStage mg;
        mg.stage_id = "moe_gpu";
        mg.kernel = "cuda_moe_gpu_decode";
        mg.device = interfaces::WorkStage::Device::gpu;
        mg.precision = FLYX_DT_BF16;
        mg.bytes = 4096.0 * double(r);
        mg.flops = total_pairs * one_pair_flops;
        mg.work_axis = interfaces::WorkStage::WorkAxis::flops;
        mg.dims = moe_dims;
        lw.stages.push_back(mg);
      }
      lw.valid = true;
      return lw;
    };

    std::vector<plan::OffloadPlan> cands = {
        plan::make_uniform_plan(1, true, 0, 4, interfaces::ColdExpertPath::cpu),
        plan::make_uniform_plan(1, true, 0, 4, interfaces::ColdExpertPath::gpu_and_cpu),
        plan::make_uniform_plan(1, true, 0, 4, interfaces::ColdExpertPath::gpu_reads_ram),
    };
    exec::TransferProbeSizes t_sizes{1e6, 8e6, 32e6, 4096.0};
    exec::ResidencyProbeSizes r_sizes{};
    const auto sc = exec::collect_scopes_to_measure(baked, cands, moe_lw, 4, 64, plan::PassDtypes{}, t_sizes, r_sizes,
                                                    /*measure_graph_capture=*/false);
    // Verify distinct scopes (moe_gpu_act separate from moe_gpu), no (rows,ctx) dedup on cpu_moe/moe_gpu,
    // and max_pcie_stage_bytes (160 MiB) included in transfer_bytes.
    bool saw_act = false, saw_gpu = false, saw_cpu_half_and_full = false;
    for (const auto& ke : sc.kernels) {
      if (ke.stage_id == "moe_gpu_act") saw_act = true;
      if (ke.stage_id == "moe_gpu") saw_gpu = true;
      if (ke.stage_id == "moe_cpu") {
        const double wmin = ke.min_work_for(1, 0);
        const double wmax = ke.max_work_for(1, 0);
        if (wmin > 0.0 && wmax > wmin * 1.9) saw_cpu_half_and_full = true;
      }
    }
    check(saw_act && saw_gpu, "one-stage-one-axis: moe_gpu_act (bytes) and moe_gpu (flops) are distinct scopes");
    check(saw_cpu_half_and_full, "no (rows,ctx) dedup: cpu_moe keeps both half-share and full work at r=1");
    check(!sc.transfer_bytes.empty() && sc.transfer_bytes.back() >= 160.0 * 1024.0 * 1024.0 - 1.0,
          "max_pcie_stage_bytes extends transfer_bytes to cover wide moe_cold_h2d (160 MiB)");

    auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops.measure_kernel = [](const plan::KernelScope&, int rows, int, int repeats, uint64_t) {
      exec::ProbePointResult r;
      r.ok = true;
      r.sample_count = repeats;
      // Negative rows = exact pair count (partial-share ColdPool probe).
      const double units = (rows < 0) ? (double(-rows) / 4.0) : double(rows);
      r.min_ms = 0.05 + 0.1 * units;
      r.max_ms = r.min_ms * 1.05;
      return r;
    };
    ops.measure_block_stages = [](const plan::KernelScope& ks, const std::vector<std::string>& stages, int rows,
                                  int ctx, int repeats, uint64_t) {
      exec::BlockStageSample s;
      s.ok = true;
      s.sample_count = repeats;
      const double k_frac = (ctx < 0 && ks.dims.top_k > 0) ? (double(-ctx) / double(ks.dims.top_k)) : 1.0;
      double tot = 0.0;
      for (const auto& sid : stages) {
        exec::BlockStageSample::Stage st;
        st.stage_id = sid;
        st.min_ms = 0.02 + 0.1 * double(rows) * k_frac;
        st.max_ms = st.min_ms * 1.05;
        st.sample_count = repeats;
        s.stages.push_back(st);
        tot += st.min_ms;
      }
      s.block_min_ms = s.sum_min_ms = tot;
      s.block_max_ms = s.sum_max_ms = tot * 1.05;
      s.max_sum_diff_ms = 0.001;
      return s;
    };
    plan::SpeedTable sp;
    exec::StartupMeasurementReport rep;
    exec::StartupMeasurementOptions o;
    o.repeats = 3;
    check(exec::run_startup_measurement(sc, ops, o, &sp, &rep),
          "MoE 3-cold-path startup measurement succeeds: " + rep.refusal_reason);
    const plan::TimeSource ts(sp, plan::BatchKind::single);
    const double one_pair_flops = 6.0 * double(moe_dims.hidden) * double(moe_dims.expert_inter);
    const plan::KernelScope ks_cpu{"cpu_moe", moe_dims, interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, 4};
    const plan::KernelScope ks_gpu{"cuda_moe_gpu_decode", moe_dims, interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, 4};
    const plan::KernelScope ks_act{"cuda_moe_gpu_act", moe_dims, interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, 4};
    check(ts.stage_ms(ks_cpu, 2.0 * one_pair_flops, 1, 0).ok, "gpu_and_cpu half-share cpu_moe at r=1 is priced (ok=true)");
    check(ts.stage_ms(ks_gpu, 2.0 * one_pair_flops, 1, 0).ok, "gpu_and_cpu half-share moe_gpu at r=1 is priced (ok=true)");
    check(ts.stage_ms(ks_gpu, 4.0 * one_pair_flops, 1, 0).ok, "gpu_reads_ram full moe_gpu at r=1 is priced (ok=true)");
    check(ts.stage_ms(ks_act, 2.0 * 1.0 * double(moe_dims.hidden) * 2.0, 1, 0).ok,
          "cpu cold path moe_gpu_act on bytes axis at r=1 is priced (ok=true)");
    check(ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                              160.0 * 1024.0 * 1024.0).ok,
          "wide moe_cold_h2d transfer (160 MiB) is priced without extrapolation");
  }

  // 2. Per-model non-kernel cache isolation: graph_capture_ms & residency_series are keyed by
  //    GPU + driver + build + model_id, while kernel & PCIe series are shared across models.
  {
    const std::string cdir =
        (std::filesystem::temp_directory_path() / "flyx_per_model_cache_test").string();
    std::error_code ec;
    std::filesystem::remove_all(os::to_path(cdir), ec);
    std::filesystem::create_directories(os::to_path(cdir), ec);

    plan::BakedState baked;
    baked.residency = {plan::LayerResidency{true, 4, 256}};
    baked.shared_row_buffers = 8;
    baked.cpu_threads = 4;
    std::vector<plan::OffloadPlan> cands = {
        plan::make_uniform_plan(1, true, 4, 4, interfaces::ColdExpertPath::gpu_reads_ram),
    };
    exec::TransferProbeSizes t_sizes{4096.0, 65536.0, 262144.0, 1024.0};
    exec::ResidencyProbeSizes r_sizes{1e6, 4e6, 1e6, 4e6};
    const auto sc = exec::collect_scopes_to_measure(baked, cands, test_layer_work, 4, 64, plan::PassDtypes{}, t_sizes,
                                                    r_sizes, /*measure_graph_capture=*/true);

    exec::StartupCacheIdentity id_a;
    id_a.gpu_name = "TestGPU";
    id_a.mem_total = 24ull << 30;
    id_a.sm_major = 8;
    id_a.sm_minor = 9;
    id_a.sm_count = 128;
    id_a.driver_version = "580.00";
    id_a.backend_name = "cuda";
    id_a.backend_build = "abi90";
    id_a.model_id = "ModelA.flyx";

    int ka = 0, pa = 0, ra = 0, ga = 0;
    auto ops_a = make_healthy_ops(&ka, &pa, &ra, &ga);
    exec::StartupMeasurementOptions oa;
    oa.repeats = 3;
    oa.cache_dir = cdir;
    oa.cache_id = id_a;
    plan::SpeedTable sp_a;
    exec::StartupMeasurementReport rep_a;
    check(exec::run_startup_measurement(sc, ops_a, oa, &sp_a, &rep_a), "ModelA startup measurement ok");
    check(ka > 0 && pa > 0 && ra > 0 && ga > 0, "ModelA probed kernels, PCIe, residency, and graph_capture");

    // ModelB on SAME GPU + driver + build: reuses kernels & PCIe, MUST re-measure residency & graph_capture!
    exec::StartupCacheIdentity id_b = id_a;
    id_b.model_id = "ModelB.flyx";
    int kb = 0, pb = 0, rb = 0, gb = 0;
    auto ops_b = make_healthy_ops(&kb, &pb, &rb, &gb);
    exec::StartupMeasurementOptions ob = oa;
    ob.cache_id = id_b;
    plan::SpeedTable sp_b;
    exec::StartupMeasurementReport rep_b;
    check(exec::run_startup_measurement(sc, ops_b, ob, &sp_b, &rep_b), "ModelB startup measurement ok");
    check(kb == 0 && pb == 0, "ModelB reused shared kernel and PCIe series from GPU cache");
    check(rb > 0 && gb > 0, "ModelB NEVER reused ModelA's residency_series or graph_capture_ms");

    // ModelB warm reload: 0 probes of any kind!
    int kb2 = 0, pb2 = 0, rb2 = 0, gb2 = 0;
    auto ops_b2 = make_healthy_ops(&kb2, &pb2, &rb2, &gb2);
    plan::SpeedTable sp_b2;
    exec::StartupMeasurementReport rep_b2;
    check(exec::run_startup_measurement(sc, ops_b2, ob, &sp_b2, &rep_b2), "ModelB warm reload ok");
    check(kb2 == 0 && pb2 == 0 && rb2 == 0 && gb2 == 0, "ModelB warm reload hits both GPU and per-model caches");

    bool wrote_old_cache = false;
    for (const auto& entry : std::filesystem::directory_iterator(os::to_path(cdir))) {
      if (!entry.path().filename().string().starts_with("startup-model-")) continue;
      auto contents = interfaces::read_small_file(entry.path(), 1u << 20);
      if (!contents || contents->find("model=ModelB.flyx") == std::string::npos) continue;
      constexpr std::string_view marker = "\"residency_probe_version\":1,";
      const size_t pos = contents->find(marker);
      if (pos == std::string::npos) break;
      contents->erase(pos, marker.size());
      wrote_old_cache = interfaces::write_file_atomic(entry.path(), *contents);
      break;
    }
    plan::SpeedTable migrated;
    exec::StartupMeasurementReport migrated_report;
    check(wrote_old_cache && exec::run_startup_measurement(sc, ops_b2, ob, &migrated, &migrated_report) &&
              kb2 == 0 && pb2 == 0 && rb2 > 0 && gb2 == 0,
          "a sparse residency cache remeasures moves while retaining its other calibrated scopes");

    // 3. allow_vram_skip_wide records wide-row VRAM skip without failing startup when >=2 narrower points exist.
    const auto sc_w = exec::collect_scopes_to_measure(baked, cands, test_layer_work, 8, 64, plan::PassDtypes{}, t_sizes,
                                                      r_sizes, /*measure_graph_capture=*/true);
    auto ops_w = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops_w.measure_kernel = [](const plan::KernelScope&, int rows, int, int repeats, uint64_t) {
      exec::ProbePointResult r;
      if (rows >= 8) {
        r.vram_skipped = true;
        r.error = "OOM at wide width";
        return r;
      }
      r.ok = true;
      r.sample_count = repeats;
      r.min_ms = 0.1 * rows;
      r.max_ms = 0.105 * rows;
      return r;
    };
    exec::StartupMeasurementOptions ow;
    ow.repeats = 3;
    ow.allow_vram_skip_wide = true;
    plan::SpeedTable sp_w;
    exec::StartupMeasurementReport rep_w;
    check(exec::run_startup_measurement(sc_w, ops_w, ow, &sp_w, &rep_w),
          "allow_vram_skip_wide succeeds while recording wide-row VRAM skip");
    check(!rep_w.scopes_skipped_for_vram.empty(), "scopes_skipped_for_vram records skipped wide width");

    std::filesystem::remove_all(os::to_path(cdir), ec);
  }
}

void test_non_grid_tail_and_exact_width_shortfall() {
  auto baked = make_baked(4);
  baked.split_rules.align = 32;
  auto cands = make_candidates();
  cands.resize(1);
  cands.front().rows_per_pass = 96;
  const auto work = [](int l, const interfaces::LayerWorkInput& in) {
    auto w = test_layer_work(l, in);
    w->stages.resize(1);
    w->stages.front().bytes = double(in.shape.rows);
    return w;
  };
  const auto scopes = exec::collect_scopes_to_measure(baked, cands, work, 8192, 32784, {}, {}, {}, false,
                                                      0, 0, {300, 0, {}});
  for (int width : {1, 32, 64, 96, 128, 256, 512, 1024, 2048, 4096, 8192})
    check(std::find(scopes.rows.begin(), scopes.rows.end(), width) != scopes.rows.end(),
          "startup grid includes aligned minimum, candidates and legal ladder");
  auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
  ops.now_ms = [now = 0.0]() mutable { return ++now; };
  ops.query_width_room = [](int width) -> std::optional<exec::StartupWidthRoom> {
    return exec::StartupWidthRoom{width, uint64_t(width) * 1024, 12'000'013};
  };
  exec::StartupMeasurementOptions options;
  options.legal_widths = {8192, 16384};
  options.committed_sequence_device_bytes = 2'000'002;
  plan::SpeedTable speed;
  exec::StartupMeasurementReport report;
  check(exec::run_startup_measurement(scopes, ops, options, &speed, &report), "tail scope startup succeeded");
  const plan::TimeSource time(speed, plan::BatchKind::single);
  const auto scope = scopes.kernels.front().scope;
  check(time.stage_ms(scope, 286'000, 286, 0).ok, "286-row tail is bounded across cache branches");
  check(time.stage_ms(scope, 1'310'000, 1310, 0).ok, "1310-row tail is bounded across candidate widths");
  check(report.width_shortfalls.size() == 1, "only 16384 exceeds the available workspace room");
  exec::StartupTraceRecord trace;
  trace.width_shortfalls = report.width_shortfalls;
  check(exec::format_startup_trace(trace).find(
            "\"width\":16384,\"required_bytes\":16777216,\"available_bytes\":10000011,\"shortfall_bytes\":6777205") !=
            std::string::npos,
        "startup trace preserves the exact width and byte shortfall");
}

void test_probe_uses_exact_weight_storage_representative() {
  const auto baked = make_baked(4);
  auto candidates = make_candidates();
  candidates.resize(1);
  const auto work = [](int l, const interfaces::LayerWorkInput& in) {
    auto w = test_layer_work(l, in);
    w->stages.resize(1);
    w->stages[0].dims.weight_storage_block = l + 10;
    return w;
  };
  const auto scopes = exec::collect_scopes_to_measure(baked, candidates, work, 8, 128, {}, {}, {}, false);
  check(scopes.kernels.size() == 2, "equal geometry retains two distinct weight storage representatives");
  auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
  ops.now_ms = [now = 0.0]() mutable { return ++now; };
  ops.measure_block_stages = [](const plan::KernelScope& scope, const std::vector<std::string>& ids,
                                 int rows, int, int repeats, uint64_t) {
    exec::BlockStageSample sample;
    sample.ok = true;
    const double ms = (scope.dims.weight_storage_block - 9) * rows;
    sample.block_min_ms = sample.block_max_ms = sample.sum_min_ms = sample.sum_max_ms = ms;
    sample.sample_count = repeats;
    sample.sm_clock_mhz = 2345;
    sample.stages.push_back({ids.front(), ms, ms, repeats, scope.kernel});
    return sample;
  };
  plan::SpeedTable speed;
  exec::StartupMeasurementReport report;
  check(exec::run_startup_measurement(scopes, ops, {}, &speed, &report), "both real block scopes are measured");
  const plan::TimeSource time(speed, plan::BatchKind::single);
  check(time.stage_ms(scopes.kernels[0].scope, 8'000, 8, 0).ms == 8 &&
        time.stage_ms(scopes.kernels[1].scope, 8'000, 8, 0).ms == 16,
        "representative measurements stay in their own scopes");
  check(std::all_of(speed.measurement_series.begin(), speed.measurement_series.end(), [](const auto& series) {
          return std::all_of(series.points.begin(), series.points.end(),
                             [](const auto& point) { return point.sm_clock_mhz == 2345; });
        }),
        "measured points retain the observed clock");
}

void test_hybrid_and_fixed_map_do_not_share_measurements() {
  exec::StartupCacheIdentity fixed;
  fixed.gpu_name = "test GPU";
  fixed.backend_name = "cuda";
  fixed.backend_build = "same build";
  fixed.model_id = "same model";
  fixed.drafter_id = "same drafter";
  fixed.backend_options = "expert_hybrid=0";
  auto hybrid = fixed;
  hybrid.backend_options = "expert_hybrid=1,expert_adapt=1,expert_profile=1";
  check(exec::startup_cache_key(fixed) != exec::startup_cache_key(hybrid),
        "the same GPU and build keep separate fixed-map and hybrid kernel measurements");
  check(exec::model_startup_cache_key(fixed) != exec::model_startup_cache_key(hybrid) &&
        exec::round_distribution_cache_key(fixed) != exec::round_distribution_cache_key(hybrid),
        "model timings and decode width histories follow the active backend selectors too");
  fixed.backend_options = hybrid.backend_options = "expert_path=exact";
  fixed.decode_path = int(interfaces::ColdExpertPath::gpu_reads_ram);
  hybrid.decode_path = int(interfaces::ColdExpertPath::gpu_and_cpu);
  check(exec::startup_cache_key(fixed) != exec::startup_cache_key(hybrid),
        "different resolved paths from the same selector keep distinct timings");
}

void test_workspace_shortfall_retains_measured_wide_scope() {
  exec::ScopesToMeasure scopes;
  scopes.measure_event_overhead = false;
  scopes.rows = {8192, 16384};
  auto& entry = scopes.kernels.emplace_back();
  entry.scope = {"large_working_set", {}, interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, 1};
  entry.rows = scopes.rows;
  entry.point_works = {{8192, 0, 8192.0}, {16384, 0, 16384.0}};
  auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
  ops.query_width_room = [](int rows) -> std::optional<exec::StartupWidthRoom> {
    return exec::StartupWidthRoom{rows, uint64_t(rows) * 1024, uint64_t(8192) * 1024};
  };
  exec::StartupMeasurementOptions options;
  options.legal_widths = scopes.rows;
  options.allow_vram_skip_wide = true;
  exec::StartupMeasurementReport report;
  plan::SpeedTable speed;
  check(exec::run_startup_measurement(scopes, ops, options, &speed, &report),
        "a workspace shortfall keeps the feasible member of the split kernel scope");
  const plan::TimeSource time(speed, plan::BatchKind::single);
  check(report.width_shortfalls.size() == 1 && report.width_shortfalls.front().width == 16384 &&
            time.stage_ms(entry.scope, 8192, 8192, 0).ok &&
            !time.stage_ms(entry.scope, 16384, 16384, 0).ok,
        "preflight records the refused width and only the measured row has a bound");
}

void test_backend_ladder_ignores_serving_boundary() {
  auto candidates = make_candidates();
  candidates.resize(1);
  const auto baked = make_baked(4);
  const exec::HardwareCacheInfo hw{0, 0, {1, 8, 16, 32, 256, 512, 8192, 16384}, true};
  auto collect = [&](int serving_width) {
    candidates.front().rows_per_pass = serving_width;
    const auto work = [](int l, const interfaces::LayerWorkInput& in) {
      auto result = test_layer_work(l, in);
      result->stages.resize(1);
      return result;
    };
    return exec::collect_scopes_to_measure(baked, candidates, work, 32768, 32784,
                                          {}, {}, {}, false, 0, 0, hw);
  };
  const auto cold = collect(16224);
  const auto reload = collect(16064);
  auto expected = hw.reported_rows;
  expected.push_back(32768);
  check(cold.rows == expected && reload.rows == expected,
        "startup anchors are the backend ladder plus the stable maximum across a serving-width change");
  check(cold.kernels.size() == reload.kernels.size(), "serving-width change adds no kernel scopes");
  for (size_t i = 0; i < std::min(cold.kernels.size(), reload.kernels.size()); ++i)
    check(cold.kernels[i].rows == reload.kernels[i].rows, "serving-width change adds no kernel probe widths");
  int kernel_calls = 0;
  auto ops = make_healthy_ops(&kernel_calls, nullptr, nullptr, nullptr);
  ops.now_ms = [now = 0.0]() mutable { return ++now; };
  ops.measure_kernel = [measure = ops.measure_kernel](const auto& scope, int rows, int ctx,
                                                       int repeats, uint64_t free) {
    auto result = measure(scope, rows, ctx, repeats, free);
    if (rows == 512) {
      result.min_ms = 2000;
      result.max_ms = 2001;
    }
    return result;
  };
  plan::SpeedTable speed;
  exec::StartupMeasurementReport report;
  check(exec::run_startup_measurement(cold, ops, {}, &speed, &report) && kernel_calls > 0,
        "cold startup measures the independent ladder");
  kernel_calls = 0;
  check(exec::run_startup_measurement(reload, ops, {}, &speed, &report) &&
            kernel_calls == 0 && report.scopes_measured == 0,
        "a changed serving boundary reuses the same measured scopes");
  const plan::TimeSource time(speed, plan::BatchKind::single);
  check(time.stage_ms(cold.kernels.front().scope, 512'000, 512, 0).is_bound,
        "the contradictory 512-row sample is excluded and priced from its neighbors");
  for (int width : {16224, 16064}) {
    const auto quote = time.stage_ms(cold.kernels.front().scope, width * 1000.0, width, 0);
    check(quote.ok && quote.is_bound && std::abs(quote.ms - width * 0.11) < 1e-6,
          "the two-rule bound prices the serving tail");
  }
}

// The serving row-buffer series must reach below the narrowest quoted width: a series prices no byte count under its
// smallest point, so a ladder width of 384 rows (a candidate of every unit, never a quoted one) was unpriced.
void test_serving_row_buffer_ladder_reaches_below_512_rows() {
  constexpr uint64_t kMiB = 1ull << 20;
  const std::vector<int> ladder = {1, 16, 32, 64, 128, 256, 384, 385, 512, 513, 640, 641, 736, 768, 1024, 2048,
                                   4096, 8192, 16384, 32768};
  // The backend's workspace grows with the rows; 256 rows is the shared buffer.
  auto workspace = [](int rows) -> std::optional<uint64_t> {
    if (rows > 20000) return std::nullopt;
    return uint64_t(rows) * 600 * 1024 + 40 * kMiB;
  };
  const uint64_t shared = *workspace(256);
  const std::vector<exec::StartupWidthRoom> shortfalls = {{16384, 5842665472ull, 3456732160ull}};
  const auto probes = exec::serving_row_buffer_probe_ladder(ladder, 32768, 1, shared, shortfalls, workspace);

  auto rows_of = [&](int rows) {
    return std::find_if(probes.begin(), probes.end(), [rows](const auto& p) { return p.rows == rows; });
  };
  check(rows_of(384) != probes.end(), "a 384-row serving row buffer is probed");
  check(rows_of(384) != probes.end() && rows_of(384)->workspace_bytes == *workspace(384),
        "the 384-row probe takes the backend's workspace bytes");
  check(rows_of(385) != probes.end() && rows_of(512) != probes.end() && rows_of(640) != probes.end() &&
            rows_of(736) != probes.end() && rows_of(768) != probes.end(),
        "ladder widths between the quoted widths are probed too");
  check(!probes.empty() && probes.front().rows == 384,
        "the narrowest probe is the first width past the shared buffers, below 512 rows");
  check(rows_of(256) == probes.end() && rows_of(128) == probes.end() && rows_of(1) == probes.end(),
        "widths inside the shared row buffers need no serving probe");
  check(rows_of(16384) == probes.end() && rows_of(32768) == probes.end(),
        "a refused width and one that does not fit take no probe");
  check(rows_of(8192) != probes.end(), "the widest width that fits is probed");
  check(std::is_sorted(probes.begin(), probes.end(),
                       [](const auto& a, const auto& b) { return a.workspace_bytes < b.workspace_bytes; }),
        "probes rise in bytes");

  // The series the probes make prices every ladder width past the shared buffers, 384 rows included.
  plan::SpeedTable speed;
  for (const auto& probe : probes) {
    const double ms = 1.0 + double(probe.workspace_bytes) / double(kMiB) * 0.02;
    check(plan::record_row_buffer_point(speed, false, double(probe.workspace_bytes), ms, ms * 1.1, 3, nullptr, true) &&
              plan::record_row_buffer_point(speed, true, double(probe.workspace_bytes), ms, ms * 1.1, 3, nullptr, true),
          "serving point recorded at " + std::to_string(probe.rows) + " rows");
  }
  const plan::TimeSource time(speed, plan::BatchKind::single);
  for (int width : ladder) {
    const auto bytes = workspace(width);
    if (!bytes || *bytes <= shared || width == 16384) continue;
    const auto alloc = time.row_buffer_alloc_ms(double(*bytes), false, true);
    const auto release = time.row_buffer_free_ms(double(*bytes), false, true);
    check(alloc.ok && release.ok, "serving alloc and free are priced at " + std::to_string(width) + " rows");
  }
  // The old series (quoted widths only) left 384 rows unpriced.
  plan::SpeedTable quoted_only;
  for (int width : {512, 1024, 2048, 4096, 8192}) {
    const double bytes = double(*workspace(width));
    plan::record_row_buffer_point(quoted_only, false, bytes, 10.0, 11.0, 3, nullptr, true);
    plan::record_row_buffer_point(quoted_only, true, bytes, 10.0, 11.0, 3, nullptr, true);
  }
  const plan::TimeSource quoted_time(quoted_only, plan::BatchKind::single);
  check(!quoted_time.row_buffer_alloc_ms(double(*workspace(384)), false, true).ok,
        "quoted widths alone leave the 384-row serving alloc unpriced (the defect)");
}

void test_residency_ladder_reaches_the_largest_feasible_split() {
  constexpr uint64_t unit = 300000000;
  constexpr int owners = 18, limit = 16;
  flyx_backend_api api{};
  // The exact movable backing accepts whole-layout transactions only.
  api.set_expert_residency = [](flyx_bmodel*, int32_t, flyx_residency_cost*) { return 2; };
  int dropped = 0;
  exec::ResidencyHomeLayers home;
  // One physical owner's expert allocation is visited twice by the execution program.
  for (int o = 0; o < owners; ++o) {
    for (int visit = 0; visit < 2; ++visit) {
      home.counts.push_back(64);
      home.experts.push_back(128);
      home.group.push_back(o);
      home.unit_bytes.push_back(unit);
      home.quantum.push_back(64);
    }
  }
  home.apply = [&](const std::vector<int>& target, flyx_residency_cost* cost) {
    int next = 0;
    for (size_t l = 0; l < target.size(); l += 2) {
      check(target[l] == target[l + 1], "every physical owner has one allocation");
      if (!target[l]) ++next;
    }
    if (next > limit) return 2;
    const int changed = std::abs(dropped - next);
    cost->bytes = unit * changed;
    cost->pages = uint32_t(150 * changed);
    cost->ms = changed ? 3.0 + 130.0 * changed : 0;
    dropped = next;
    return 0;
  };
  const auto ops = exec::make_backend_startup_probe_ops(
      &api, reinterpret_cast<flyx_bmodel*>(&dropped), 64, nullptr, nullptr, nullptr, 0, std::move(home));
  const exec::ResidencyProbeSizes sizes{double(unit), double(unit * owners), double(unit), double(unit * owners), 4};
  const auto scopes = exec::collect_scopes_to_measure({}, {}, test_layer_work, 1, 1, {}, {}, sizes, false);
  const auto check_direction = [&](plan::ResidencySeries::Direction direction, const std::vector<double>& requests) {
    plan::SpeedTable speed;
    check(requests.size() == 5, "startup requests intermediate residency sizes");
    for (double bytes : requests) {
      const auto point = ops.measure_residency(direction, bytes, 2);
      check(point.ok && dropped == 0, "a residency sample restores the exact opening placement");
      if (point.ok)
        plan::record_residency_point(speed, direction, point.measured_bytes, point.min_ms, point.max_ms,
                                     point.sample_count, nullptr);
    }
    const plan::TimeSource time(speed, plan::BatchKind::single);
    const auto near_mid = time.residency_change_ms(direction, 1.43e9);
    check(near_mid.ok && near_mid.ms < 800, "the mid-size bill uses nearby measured moves");
    check(time.residency_change_ms(direction, 4729802752.0).ok, "the wide move has a measured bound");
    check(!time.residency_change_ms(direction, double(unit * (limit + 1))).ok,
          "the series stops at the last successful physical split");
  };
  check_direction(plan::ResidencySeries::Direction::shrink, scopes.residency_shrink_bytes);
  check_direction(plan::ResidencySeries::Direction::grow, scopes.residency_grow_bytes);
  auto ladder_ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
  ladder_ops.measure_residency_ladder = ops.measure_residency_ladder;
  plan::SpeedTable speed;
  exec::StartupMeasurementReport measured, warm;
  exec::StartupMeasurementOptions options;
  options.residency_cache_cover_bytes = 4729802752ull;
  const bool cold_ok = exec::run_startup_measurement(scopes, ladder_ops, options, &speed, &measured);
  check(cold_ok && dropped == 0,
        "startup publishes all measured residency tiers and restores the starting layout: " + measured.refusal_reason);
  const plan::TimeSource time(speed, plan::BatchKind::single);
  for (const auto dir : {plan::ResidencySeries::Direction::shrink, plan::ResidencySeries::Direction::grow}) {
    const auto exact = time.residency_change_ms(dir, double(2 * unit));
    check(exact.ok && !exact.is_bound && exact.ms == 263.0,
          "a two-unit request uses the small physical sample even when no nominal ladder size requested it");
  }
  const bool warm_ok = exec::run_startup_measurement(scopes, ladder_ops, options, &speed, &warm);
  check(warm_ok && warm.scopes_measured == 0,
        "the warm load reuses measured physical coverage below the nominal full shrink size: " + warm.refusal_reason);
}

void test_refresh_replaces_cached_residency_ladder() {
  using Direction = plan::ResidencySeries::Direction;
  exec::ScopesToMeasure scopes;
  scopes.measure_event_overhead = false;
  scopes.residency_grow_bytes = {2e6, 5e9};
  auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
  ops.measure_residency_ladder = [](Direction, double, int repeats) {
    std::vector<exec::ProbePointResult> points;
    for (const auto& [bytes, ms] : {std::pair{2e6, 2.0}, std::pair{5e9, 3000.0}}) {
      auto& pt = points.emplace_back();
      pt.ok = true;
      pt.sample_count = repeats;
      pt.measured_bytes = bytes;
      pt.min_ms = pt.max_ms = ms;
    }
    return points;
  };

  plan::SpeedTable speed;
  plan::record_residency_point(speed, Direction::grow, 2e6, 2.0, 2.0, 3, nullptr);
  plan::record_residency_point(speed, Direction::grow, 4.99e9, 4200.0, 4200.0, 3, nullptr);
  exec::StartupMeasurementOptions options;
  options.residency_cache_cover_bytes = 5'000'000'000ull;
  exec::StartupMeasurementReport report;
  check(exec::run_startup_measurement(scopes, ops, options, &speed, &report),
        "a fresh move ladder replaces cached observations from a different opening: " + report.refusal_reason);
  const plan::TimeSource time(speed, plan::BatchKind::single);
  const auto last = time.residency_change_ms(Direction::grow, 5e9);
  check(last.ok && last.ms == 3000.0 && speed.residency_series.front().points.size() == 2,
        "only the coherent fresh grow series authorizes the wider loans");
}

void test_remeasure_cold_start_work_contradiction() {
  using namespace flyx;
  const plan::KernelScope scope{"gpu_test", {}, interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, 1};
  exec::ScopesToMeasure scopes;
  scopes.rows = {1, 2, 4};
  scopes.measure_event_overhead = false;
  exec::ScopesToMeasure::KernelEntry entry;
  entry.scope = scope;
  entry.stage_id = "ffn";
  entry.rows = scopes.rows;
  for (int r : scopes.rows) entry.point_works.push_back({r, 0, double(r)});
  scopes.kernels.push_back(entry);

  for (bool transient : {true, false}) {
    int calls[5]{};
    exec::StartupProbeOps ops;
    ops.measure_block_stages = [&](const plan::KernelScope&, const std::vector<std::string>&, int rows, int,
                                   int repeats, uint64_t) {
      const int count = ++calls[rows];
      const double ms = rows == 1 && (!transient || count == 1) ? 1.50 : 0.1 * rows;
      exec::BlockStageSample sample;
      sample.ok = true;
      sample.sample_count = repeats;
      sample.block_min_ms = sample.sum_min_ms = ms;
      sample.block_max_ms = sample.sum_max_ms = ms;
      sample.stages.push_back({entry.stage_id, ms, ms, repeats, scope.kernel});
      return sample;
    };
    plan::SpeedTable speed;
    exec::StartupMeasurementReport report;
    const bool measured = exec::run_startup_measurement(scopes, ops, {}, &speed, &report);
    check(calls[1] == 2 && calls[2] == 2 && calls[4] == 1,
          "startup revisits both sides of the work contradiction once");
    check(report.remeasured_contradictions.size() == 1 &&
              report.remeasured_contradictions.front().samples.lo.min_ms == 1.5,
          "the original bad pair is retained even when the new measurements recover");
    check(measured == transient, "only a repeatable physical contradiction refuses startup: " + report.refusal_reason);
    if (transient) {
      const auto bound = plan::TimeSource(speed, plan::BatchKind::single).stage_ms(scope, 1.0, 1, 0);
      check(bound.ok && bound.ms == 0.1, "the new interval replaces the inconsistent cold-start interval");
    }
  }
}

}  // namespace

int main() {
  test_tiny_pinned_transfers_do_not_require_pageable_points();
  test_resident_experts_contribute_startup_work();
  test_scope_dedup_and_measurement();
  test_persistence_and_incremental_reload();
  test_refusals_vram_skip_and_contradiction();
  test_section_11b_rules();
  test_section5_r5_measurements_and_non_extrapolation();
  test_one_stage_one_axis_and_per_model_cache();
  test_non_grid_tail_and_exact_width_shortfall();
  test_probe_uses_exact_weight_storage_representative();
  test_workspace_shortfall_retains_measured_wide_scope();
  test_hybrid_and_fixed_map_do_not_share_measurements();
  test_backend_ladder_ignores_serving_boundary();
  test_serving_row_buffer_ladder_reaches_below_512_rows();
  test_residency_ladder_reaches_the_largest_feasible_split();
  test_refresh_replaces_cached_residency_ladder();
  test_remeasure_cold_start_work_contradiction();
  return flyx::test::finish("startup_measurement_test");
}
