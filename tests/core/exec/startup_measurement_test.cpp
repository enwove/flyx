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

}  // namespace

int main() {
  test_scope_dedup_and_measurement();
  test_persistence_and_incremental_reload();
  test_refusals_vram_skip_and_contradiction();
  return flyx::test::finish("startup_measurement_test");
}
