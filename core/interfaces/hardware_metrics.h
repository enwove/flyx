// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Declarative single-source registry of hardware metrics measured once and consumed by the unified planner.
// Pure interface header (no implementation): core/exec/hardware_probe_registry.h implements measurement & caching.
#pragma once

#include <cstddef>
#include <cstdint>

namespace flyx::interfaces {

enum class MetricId : uint16_t {
  kPcieH2dBpms = 0,         // Pinned host -> device DMA rate (B/ms)
  kPcieD2hBpms,             // Device -> pinned host DMA rate (B/ms)
  kHostStage1tBpms,         // CPU 1-thread pageable -> pinned staging rate under concurrent DMA (B/ms)
  kHostCopyMtBpms,          // CPU multi-thread pageable -> pinned copy-back rate (B/ms)
  kGpuHbmBpms,              // GPU device-to-device HBM memory bandwidth (B/ms)
  kGpuGemmFlopsPms,         // GPU large-row effective GEMM compute rate (FLOP/ms)
  kGpuAttnFlopsPms,         // GPU effective SDPA compute rate (FLOP/ms)
  kGpuLaunchOvhMs,          // GPU per-step kernel launch floor (ms)
  kPcieMappedReadBpms,      // GPU zero-copy kernel mapped-host read rate (B/ms)
  kGpuGatherOvhMs,          // Side-stream cold-expert gather fixed overhead (ms)
  kGpuGatherSavePerColdMs,  // Side-stream cold-expert gather saving per cold expert (ms)
  kCpuColdBwBpms,           // CPU cold-expert R=1 effective bandwidth for active rounds kernel (B/ms)
  kCpuColdFlopsPms,         // CPU cold-expert multi-row compute ceiling for active rounds kernel (FLOP/ms)
  kDdrContentionCurve,      // Shared host DDR contention envelope (cpu_threads -> gpu_read, cpu_read)
  kVmmGranuleCost,          // Per-granule VMM map / unmap / access latency (ms)
  kKvIndexScanOvhMs,        // KV indexer fixed scan+select overhead per global visit (ms)
  kHostPinAllocBpms,        // Contiguous pinned host allocate + release rate (host_alloc + host_free, B/ms)
  kCount,
};

enum class MetricScope : uint8_t {
  kStaticHost = 0,      // Keyed by CPU + thread count (disk-cached)
  kStaticDevice,        // Keyed by GPU + PCIe link + driver (disk-cached)
  kStaticDeviceDtype,   // Keyed by GPU/CPU + quantization rounds/dtype (disk-cached)
  kDynamicRuntime,      // Seeded from probe and refined by clean online feedback
};

enum CostConsumer : uint32_t {
  kConsumerNone = 0u,
  kConsumerPrefill = 1u << 0,
  kConsumerTransition = 1u << 1,
  kConsumerRoofline = 1u << 2,
  kConsumerColdRoofline = 1u << 3,
  kConsumerKvIndex = 1u << 4,
};

struct MetricSpec {
  MetricId id;
  const char* name;
  const char* unit;
  MetricScope scope;
  bool online_ewma;
  uint32_t consumers;
  const char* probe_group;  // Multiple metrics sharing a probe_group are produced by one single micro-bench run.
};

struct DdrContentionPoint {
  int cpu_threads = 0;
  double gpu_read_bytes_per_ms = 0.0;
  double cpu_read_bytes_per_ms = 0.0;
};

inline constexpr MetricSpec kHardwareMetricSpecs[] = {
    {MetricId::kPcieH2dBpms, "pcie_h2d_bpms", "B/ms", MetricScope::kStaticDevice, true,
     kConsumerPrefill | kConsumerTransition | kConsumerColdRoofline, "pcie_dma"},
    {MetricId::kPcieD2hBpms, "pcie_d2h_bpms", "B/ms", MetricScope::kStaticDevice, true,
     kConsumerPrefill | kConsumerTransition, "pcie_dma"},
    {MetricId::kHostStage1tBpms, "host_stage_1t_bpms", "B/ms", MetricScope::kStaticHost, true,
     kConsumerPrefill | kConsumerTransition, "cpu_stage"},
    {MetricId::kHostCopyMtBpms, "host_copy_mt_bpms", "B/ms", MetricScope::kStaticHost, false,
     kConsumerPrefill | kConsumerTransition, "cpu_stage"},
    {MetricId::kGpuHbmBpms, "gpu_hbm_bpms", "B/ms", MetricScope::kStaticDevice, true,
     kConsumerPrefill | kConsumerRoofline | kConsumerColdRoofline, "gpu_hbm"},
    {MetricId::kGpuGemmFlopsPms, "gpu_gemm_flops_pms", "FLOP/ms", MetricScope::kDynamicRuntime, true,
     kConsumerPrefill | kConsumerRoofline | kConsumerColdRoofline, "gpu_compute"},
    {MetricId::kGpuAttnFlopsPms, "gpu_attn_flops_pms", "FLOP/ms", MetricScope::kDynamicRuntime, true,
     kConsumerPrefill | kConsumerRoofline, "gpu_compute"},
    {MetricId::kGpuLaunchOvhMs, "gpu_launch_ovh_ms", "ms", MetricScope::kStaticDevice, false,
     kConsumerRoofline | kConsumerColdRoofline, "gpu_overhead"},
    {MetricId::kPcieMappedReadBpms, "pcie_mapped_read_bpms", "B/ms", MetricScope::kStaticDevice, false,
     kConsumerColdRoofline, "backend_plan_facts"},
    {MetricId::kGpuGatherOvhMs, "gpu_gather_ovh_ms", "ms", MetricScope::kStaticDeviceDtype, false,
     kConsumerColdRoofline, "backend_plan_facts"},
    {MetricId::kGpuGatherSavePerColdMs, "gpu_gather_save_per_cold_ms", "ms", MetricScope::kStaticDeviceDtype, false,
     kConsumerColdRoofline, "backend_plan_facts"},
    {MetricId::kCpuColdBwBpms, "cpu_cold_bw_bpms", "B/ms", MetricScope::kStaticDeviceDtype, false,
     kConsumerColdRoofline, "backend_plan_facts"},
    {MetricId::kCpuColdFlopsPms, "cpu_cold_flops_pms", "FLOP/ms", MetricScope::kStaticDeviceDtype, false,
     kConsumerColdRoofline, "backend_plan_facts"},
    {MetricId::kDdrContentionCurve, "ddr_contention_curve", "B/ms[]", MetricScope::kStaticDevice, false,
     kConsumerPrefill | kConsumerTransition | kConsumerColdRoofline, "backend_plan_facts"},
    {MetricId::kVmmGranuleCost, "vmm_granule_cost", "ms/granule", MetricScope::kStaticDevice, false,
     kConsumerPrefill | kConsumerTransition, "vmm_cost"},
    {MetricId::kKvIndexScanOvhMs, "kv_index_scan_ovh_ms", "ms", MetricScope::kStaticDevice, false,
     kConsumerKvIndex, "gpu_overhead"},
    {MetricId::kHostPinAllocBpms, "host_pin_alloc_bpms", "B/ms", MetricScope::kStaticHost, false,
     kConsumerPrefill | kConsumerTransition, "cpu_stage"},
};

inline constexpr size_t kHardwareMetricCount = sizeof(kHardwareMetricSpecs) / sizeof(kHardwareMetricSpecs[0]);
static_assert(kHardwareMetricCount == size_t(MetricId::kCount),
              "kHardwareMetricSpecs must declare every MetricId exactly once in enum order");

}  // namespace flyx::interfaces
