// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Startup measurement & persistence tests (2D offload Step 4, C1).
#include "core/exec/startup_measurement.h"

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "core/os/os.h"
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
  plan::OffloadPlan p1{4, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false};
  plan::OffloadPlan p2{2, 8, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass, false};
  return {p1, p2};
}

exec::StartupProbeOps make_healthy_ops(int* kernel_calls, int* pcie_calls, int* res_calls, int* graph_calls) {
  exec::StartupProbeOps ops;
  double fake_now = 0.0;
  ops.now_ms = [&fake_now]() mutable {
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
  const std::vector<plan::OffloadPlan> cands = {
      {4, 4, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false}};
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
  const std::vector<plan::OffloadPlan> cands = {
      {4, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false}};
  const exec::TransferProbeSizes t_sizes{256.0 * 1024.0, 2.0 * 1024.0 * 1024.0, 8.0 * 1024.0 * 1024.0};
  const exec::ResidencyProbeSizes r_sizes{256.0 * 1024.0, 4.0 * 1024.0 * 1024.0, 256.0 * 1024.0,
                                          4.0 * 1024.0 * 1024.0};
  const auto scopes =
      exec::collect_scopes_to_measure(baked, cands, test_layer_work, 8, 256, plan::PassDtypes{}, t_sizes, r_sizes, true);

  // Rule 1: healthy measure_block_stages passes block-sum validation.
  {
    auto ops = make_healthy_ops(nullptr, nullptr, nullptr, nullptr);
    ops.measure_block_stages = [](const plan::KernelScope&, const std::vector<std::string>& stages, int rows,
                                  int ctx, int repeats, uint64_t) {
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
    std::vector<plan::OffloadPlan> c2{{8, 64, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass}};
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
  // 1. ABI 91 compatibility and concurrent RAM probe hook check.
  flyx_backend_api abi90{};
  abi90.abi_version = 90u;
  abi90.struct_size = offsetof(flyx_backend_api, startup_measure_graph_capture) +
                      sizeof(abi90.startup_measure_graph_capture);
  check(flyx_backend_abi_compatible(&abi90) != 0, "ABI 90 remains backward compatible");
  check(!flyx_backend_has_concurrent_ram_probe(&abi90), "ABI 90 reports no concurrent RAM probe");
  flyx_backend_api abi91{};
  abi91.abi_version = FLYX_BACKEND_ABI_VERSION;
  abi91.struct_size = sizeof(flyx_backend_api);
  check(flyx_backend_abi_compatible(&abi91) != 0, "ABI 91 compatible");
  check(!flyx_backend_has_concurrent_ram_probe(&abi91), "ABI 91 null concurrent RAM probe returns false");
  abi91.startup_measure_concurrent_ram = [](int32_t, uint64_t, int32_t, int32_t,
                                            flyx_startup_concurrent_ram_result*) { return 0; };
  check(flyx_backend_has_concurrent_ram_probe(&abi91) != 0, "ABI 91 populated concurrent RAM probe returns true");

  // 2. 3-size copy linearity check + concurrent RAM measurement & cache persistence + non-extrapolation.
  const auto baked = make_baked(2);
  const std::vector<plan::OffloadPlan> cands = {
      {4, 32, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false}};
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

}  // namespace

int main() {
  test_scope_dedup_and_measurement();
  test_persistence_and_incremental_reload();
  test_refusals_vram_skip_and_contradiction();
  test_section_11b_rules();
  test_section5_r5_measurements_and_non_extrapolation();
  return flyx::test::finish("startup_measurement_test");
}
