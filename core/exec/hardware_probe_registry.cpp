// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/hardware_probe_registry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <thread>
#include <vector>

#include "core/interfaces/atomic_file.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"

namespace flyx::exec {
namespace {

// What the profile's file keeps of this machine, bytes a millisecond each.
enum ProfileRate : size_t { kH2d, kD2h, kHbm, kStage, kDecodeCopy, kPinAlloc, kProfileRates };

uint64_t fnv1a_bytes(const void* data, size_t len, uint64_t h = 14695981039346656037ull) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) {
    h ^= uint64_t(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

// The key of this machine's profile: the device and the CPU threads its rates were measured with.
uint64_t profile_key(const flyx_backend_api* api, const flyx_device_info& dev, bool have_dev, unsigned hw_threads) {
  std::ostringstream key;
  key << "v5|" << (api && api->name ? api->name : "unknown") << "|";
  if (have_dev) {
    key << dev.name << "|" << dev.sm_major << "." << dev.sm_minor << "|" << dev.sm_count << "|" << dev.mem_total;
  } else {
    key << "nodev";
  }
  key << "|thr=" << hw_threads;
  const std::string ks = key.str();
  return fnv1a_bytes(ks.data(), ks.size());
}

std::filesystem::path profile_file(const std::string& cache_dir, uint64_t key) {
  if (cache_dir.empty()) return {};
  char name[64];
  std::snprintf(name, sizeof(name), "hw_profile_v5_%016llx.txt", static_cast<unsigned long long>(key));
  return os::to_path(cache_dir) / name;
}

constexpr size_t kStageProbeBytes = size_t(128) << 20;

// The D2D memory probe's buffers.  Each holds 1/kHbmProbeShare of the device's memory: a last-level cache is at most
// 0.8% of its card's memory (24-128 MiB of L2 or Infinity Cache on 4-192 GiB cards), so each buffer is 4x past any
// cache and the copy times memory, not cache.  The pair may take at most 1/kHbmProbeRoomShare of the memory free above
// the device's reserve floor, so a full card (another process, a small 4-8 GiB card) never runs out for it: there it is
// skipped and the rate comes from the plain rounds' timing instead.
constexpr uint64_t kHbmProbeShare = 32;
constexpr uint64_t kHbmProbeRoomShare = 4;
// The copy must take this many event-timer floors (gpu_launch_overhead_ms) for its time to be the memory's, not the
// timer's: a reading the timer does not resolve is dropped, never clipped to a guessed ceiling.
constexpr double kHbmProbeResolvedLaunches = 10.0;
constexpr double kHbmFloorBytesPerMs = 50.0e6;  // 50 GB/s, below any device memory flyx runs on

uint64_t hbm_probe_bytes(const flyx_device_info& dev, bool have_dev) {
  if (!have_dev) return 0;
  const uint64_t bytes = (dev.mem_total / kHbmProbeShare) & ~((uint64_t(1) << 20) - 1);
  const uint64_t room = dev.mem_free > dev.reserve_floor ? dev.mem_free - dev.reserve_floor : 0;
  if (bytes == 0 || 2 * bytes > room / kHbmProbeRoomShare) return 0;
  return bytes;
}

// Striped CPU pageable -> pinned copy micro-bench (128 MiB x 2 avg, ~15-20 ms on DDR5; exceeds L3).  With
// `alloc_free_ms`, also the wall time of the pinned destination's host_alloc plus its host_free (0 when not timed).
double measure_cpu_stage_rate(const flyx_backend_api* api, size_t n_threads, double* alloc_free_ms = nullptr) {
  if (alloc_free_ms) *alloc_free_ms = 0.0;
  if (!api || !api->host_alloc || !api->host_free) return 0.0;
  constexpr size_t kProbeBytes = kStageProbeBytes;
  constexpr size_t kAlign = 4096;
  std::vector<uint8_t> src(kProbeBytes, uint8_t{0x5A});
  const double t_alloc0 = os::now_ms();
  void* dst_raw = api->host_alloc(kProbeBytes);
  const double alloc_ms = std::max(0.0, os::now_ms() - t_alloc0);
  if (!dst_raw) return 0.0;
  auto* dst = static_cast<uint8_t*>(dst_raw);
  std::memset(dst, 0, kProbeBytes);

  auto run_copy = [&]() {
    if (n_threads <= 1) {
      std::memcpy(dst, src.data(), kProbeBytes);
      return;
    }
    const size_t raw_chunk = (kProbeBytes + n_threads - 1) / n_threads;
    const size_t stripe = ((raw_chunk + kAlign - 1) / kAlign) * kAlign;
    std::vector<std::thread> workers;
    workers.reserve(n_threads - 1);
    for (size_t tid = 1; tid < n_threads; ++tid) {
      workers.emplace_back([&, tid] {
        const size_t lo = std::min(tid * stripe, kProbeBytes);
        const size_t hi = (tid + 1 == n_threads) ? kProbeBytes : std::min(lo + stripe, kProbeBytes);
        if (hi > lo) std::memcpy(dst + lo, src.data() + lo, hi - lo);
      });
    }
    const size_t hi0 = std::min(stripe, kProbeBytes);
    if (hi0 > 0) std::memcpy(dst, src.data(), hi0);
    for (auto& w : workers) w.join();
  };

  run_copy();  // 1 warm-up pass
  double samples[2] = {};
  for (int i = 0; i < 2; ++i) {
    const double t0 = os::now_ms();
    run_copy();
    samples[i] = std::max(1e-6, os::now_ms() - t0);
  }
  const double t_free0 = os::now_ms();
  api->host_free(dst_raw);
  const double free_ms = std::max(0.0, os::now_ms() - t_free0);
  if (alloc_free_ms) *alloc_free_ms = alloc_ms + free_ms;
  return double(kProbeBytes) / (0.5 * (samples[0] + samples[1]));
}

// One reading of the profile's rates (0: not measured), the link's, the device memory's and the host copies'.
std::vector<double> measure_profile(const flyx_backend_api& api, const flyx_device_info& dev, bool have_dev,
                                    unsigned hw_threads, double launch_overhead_ms) {
  std::vector<double> rates(kProfileRates, 0.0);
  if (api.startup_measure_pcie) {
    // `moved` bytes over the fastest of 3 runs of `bytes`, where it took longer than `floor_ms`.
    const auto timed = [&](int direction, uint64_t bytes, double moved, double floor_ms) {
      flyx_startup_point_result pm{};
      return bytes > 0 && api.startup_measure_pcie(direction, /*pinned=*/1, bytes, 3, &pm) == 0 && pm.ok &&
                     pm.min_ms > 0.0 && pm.min_ms >= floor_ms
                 ? moved / pm.min_ms
                 : 0.0;
    };
    constexpr uint64_t kPcieBytes = 32ull << 20;
    rates[kH2d] = timed(/*h2d*/ 0, kPcieBytes, double(kPcieBytes), 0.0);
    rates[kD2h] = timed(/*d2h*/ 1, kPcieBytes, double(kPcieBytes), 0.0);
    // The device's memory rate from one D2D copy (reads one buffer, writes the other), sized by hbm_probe_bytes past
    // any last-level cache.  No ceiling: a reading the event timer resolves is the rate.
    const uint64_t hbm_bytes = hbm_probe_bytes(dev, have_dev);
    const double hbm =
        timed(/*d2d*/ 2, hbm_bytes, 2.0 * double(hbm_bytes), kHbmProbeResolvedLaunches * launch_overhead_ms);
    if (hbm > 0.0) rates[kHbm] = std::max(hbm, kHbmFloorBytesPerMs);
  }
  if (!(rates[kH2d] > 0.0) && api.link_rate) {
    double link = 0.0;
    if (api.link_rate(&link) == 0 && link > 0.0) rates[kH2d] = link;
  }
  // 1-thread staging (scaled by 2/3 under concurrent DMA) and the multi-thread copy back.  Their pinned buffers also
  // time pinned allocation: the second's (the driver warm), else the first's.
  const size_t mt_threads = std::clamp<size_t>(hw_threads / 4u, size_t(2), size_t(4));
  double solo_alloc_ms = 0.0, mt_alloc_ms = 0.0;
  rates[kStage] = measure_cpu_stage_rate(&api, 1, &solo_alloc_ms) * (2.0 / 3.0);
  rates[kDecodeCopy] = measure_cpu_stage_rate(&api, mt_threads, &mt_alloc_ms);
  const double alloc_ms = mt_alloc_ms > 0.0 ? mt_alloc_ms : solo_alloc_ms;
  if (alloc_ms > 0.0) rates[kPinAlloc] = double(kStageProbeBytes) / alloc_ms;
  return rates;
}

// The cold experts' read rate of the CPU kernel the model's rounds run (pf.rounds: another kernel's is never taken),
// where the backend has it, else the whole CPU path's over the threads the hybrid takes.  Never above what the CPU was
// measured to read of the DDR beside the GPU (`ddr`): a large L3 (96 MiB of 3D V-Cache) overstates the kernel alone.
double cold_read_rate(const flyx_plan_facts& pf, const std::vector<plan::DdrContentionPoint>& ddr) {
  double rate = pf.rounds >= 0 && pf.rounds < 2 ? pf.hybrid_dot[pf.rounds] / 1000.0 : 0.0;
  if (!(rate > 0.0)) {
    rate = std::max(pf.cpu_dot[0], pf.cpu_dot[1]) / 1000.0;
    if (pf.hybrid_threads > 0 && pf.cpu_threads > pf.hybrid_threads)
      rate *= std::clamp(std::sqrt(double(pf.hybrid_threads) / double(pf.cpu_threads)), 0.5, 1.0);
  }
  double most = 0.0;
  for (const auto& p : ddr)
    if (p.cpu_threads > 0) most = std::max(most, p.cpu_read_bytes_per_ms);
  return most > 0.0 ? std::min(rate, most) : rate;
}

}  // namespace

void read_backend_facts(const flyx_backend_api& api, flyx_bmodel* bm, plan::HardwareSpeeds* speeds) {
  if (!bm) return;
  plan::HardwareSpeeds& out = *speeds;
  bool changed = false;
  const auto take = [&changed](auto& have, auto now) {
    if (have == now) return;
    have = std::move(now);
    changed = true;
  };
  // No hook, nothing bound yet, or an error: what was known, so no layer's cold experts go to the CPU on a guess.
  if (uint32_t n = 0; api.cold_layer_caps && api.cold_layer_caps(bm, nullptr, 0, &n) == 0 && n > 0) {
    std::vector<uint32_t> caps(n, 0u);
    uint32_t again = 0;
    if (api.cold_layer_caps(bm, caps.data(), n, &again) == 0 && again == n) take(out.cold_layer_caps, std::move(caps));
  }
  flyx_plan_facts pf{};
  if (!api.plan_facts || api.plan_facts(bm, &pf) != 0) return;
  // A rate the probe has not measured: what the rounds observed since (kObserved) stays.
  const auto measured = [&](plan::SpeedParam p, double& have, double now) {
    if (!(now > 0.0) || out.param_stamps[size_t(p)].source != plan::ParamProvenance::kPrior) return;
    take(have, now);
    out.stamp_probe(p);
  };
  // The mapped read, one coalesced stream over host pages; from the link's alone it stays a guess.  A dense layer's
  // round GEMV and a prompt pass's experts read such pages at rates of their own.
  if (pf.link_mapped > 0.0) {
    measured(plan::SpeedParam::host_read, out.host_read_bytes_per_ms, pf.link_mapped / 1000.0);
  } else if (pf.link > 0.0 && !(out.host_read_bytes_per_ms > 0.0)) {
    out.host_read_bytes_per_ms = pf.link * 0.95 / 1000.0;
  }
  if (pf.host_read_measured > 0.0) take(out.dense_host_read_bytes_per_ms, pf.host_read_measured / 1000.0);
  take(out.pass_host_read_bytes_per_ms, std::max(0.0, pf.pass_read_measured / 1000.0));

  // The backend says so only where every MoE layer's CPU kernel matches the GPU's bit for bit, beside the exact SiTU /
  // SwiGLU (Gate 4, docs/design/numerics.md).
  out.cpu_cold_bit_exact_with_gpu = pf.cpu_gpu_order != 0 && pf.exact_situ != 0;
  if (pf.n_ddr > 0) {
    std::vector<plan::DdrContentionPoint> curve;
    for (int i = 0; i < std::min<int>(pf.n_ddr, FLYX_MAX_DDR_POINTS); ++i)
      if (pf.ddr[i].gpu_read > 0.0 || pf.ddr[i].cpu_read > 0.0)
        curve.push_back({pf.ddr[i].cpu_threads, pf.ddr[i].gpu_read / 1000.0, pf.ddr[i].cpu_read / 1000.0});
    take(out.ddr_contention_curve, std::move(curve));
  }
  measured(plan::SpeedParam::cpu_cold, out.cpu_cold_bytes_per_ms, cold_read_rate(pf, out.ddr_contention_curve));
  if (pf.rounds >= 0 && pf.rounds < 2 && pf.cpu_cold_flops[pf.rounds] > 0.0)
    take(out.cpu_cold_flops_per_ms, pf.cpu_cold_flops[pf.rounds] / 1000.0);
  take(out.dense_cpu_widths, plan::dense_cpu_widths_of(pf));
  take(out.dense_cpu_repack_bytes_per_ms, std::max(0.0, pf.dense_cpu_repack / 1000.0));
  take(out.cold_worker_threads, int(pf.cold_worker_threads));
  if (pf.gather_overhead_ms > 0.0) take(out.gather_overhead_ms, pf.gather_overhead_ms);
  if (pf.gather_save_per_cold_ms > 0.0) take(out.gather_save_per_cold_ms, pf.gather_save_per_cold_ms);
  if (changed) ++out.version;
}

plan::HardwareSpeeds probe_hardware(const HardwareProbeRequest& req) {
  plan::HardwareSpeeds out{};
  const double t_start = os::now_ms();
  out.vmm = req.vmm_cost;

  const bool is_cpu = !req.api || (req.api->name && std::string(req.api->name) == "cpu_ref");
  out.is_cpu_backend = is_cpu;

  if (is_cpu) {
    out.pcie_h2d_bytes_per_ms = 50.0e6;
    out.pcie_d2h_bytes_per_ms = 50.0e6;
    out.stage_bytes_per_ms = 50.0e6;
    out.decode_copy_bytes_per_ms = 50.0e6;
    out.host_read_bytes_per_ms = 50.0e6;
    out.cpu_cold_bytes_per_ms = 25.0e6;
    out.cpu_cold_flops_per_ms = 5.0e7;
    out.gpu_hbm_bytes_per_ms = 50.0e6;
    out.gpu_compute_flops_per_ms = 1.0e8;
    out.gpu_attn_flops_per_ms = 1.0e8;
    out.gpu_launch_overhead_ms = 0.001;
    out.kv_index_scan_overhead_ms = 0.005;
    out.version = 1;
    for (size_t i = 0; i < plan::kSpeedParamCount; ++i) out.stamp_prior(plan::SpeedParam(i));  // fixed, never measured
    return out;
  }

  flyx_device_info dev{};
  const bool have_dev = (req.api->probe && req.api->probe(&dev) == 0 && dev.mem_total > 0);

  // Measure or anchor the per-kernel launch floor (before the HBM probe, whose copy must outlast it for the event
  // timer to resolve the copy).
  if (req.api->startup_measure_event_overhead) {
    flyx_startup_point_result eo{};
    if (req.api->startup_measure_event_overhead(5, &eo) == 0 && eo.ok && eo.min_ms > 0.0) {
      out.gpu_launch_overhead_ms = std::clamp(eo.min_ms, 0.002, 0.05);
    }
  }

  const unsigned hw = std::thread::hardware_concurrency();
  const uint64_t key = profile_key(req.api, dev, have_dev, hw);
  bool measured = false;
  const std::vector<double> kept = interfaces::best_rates(
      interfaces::kept_rate_readings(profile_file(req.cache_dir, key), key, kProfileRates, [&] {
        measured = true;
        return measure_profile(*req.api, dev, have_dev, hw, out.gpu_launch_overhead_ms);
      }));
  out.pcie_h2d_bytes_per_ms = kept[kH2d];
  out.pcie_d2h_bytes_per_ms = kept[kD2h];
  out.gpu_hbm_bytes_per_ms = kept[kHbm];
  out.stage_bytes_per_ms = kept[kStage];
  out.decode_copy_bytes_per_ms = kept[kDecodeCopy];
  out.host_pin_alloc_bytes_per_ms = kept[kPinAlloc];
  // Which rates a measurement gave (ParamProvenance::kProbe); the rest are defaults or seeds (kPrior), stamped below.
  const bool probed_h2d = kept[kH2d] > 0.0, probed_d2h = kept[kD2h] > 0.0, probed_stage = kept[kStage] > 0.0;
  bool probed_hbm = kept[kHbm] > 0.0;
  if (!probed_h2d) out.pcie_h2d_bytes_per_ms = 24.0e6;
  if (!probed_d2h) out.pcie_d2h_bytes_per_ms = out.pcie_h2d_bytes_per_ms * 0.9;
  if (!probed_stage) out.stage_bytes_per_ms = out.pcie_h2d_bytes_per_ms * 0.5;
  if (!(out.decode_copy_bytes_per_ms > 0.0)) out.decode_copy_bytes_per_ms = out.stage_bytes_per_ms;

  StaticHardwareProfileV4 static_hw{};
  const bool cache_hit = load_static_hw_profile_v4(cache_path, &static_hw);
  if (cached) *cached = cache_hit;
  if (cache_hit) {
    out.pcie_h2d_bytes_per_ms = static_hw.pcie_h2d_bytes_per_ms;
    out.pcie_d2h_bytes_per_ms = static_hw.pcie_d2h_bytes_per_ms;
    out.gpu_hbm_bytes_per_ms = static_hw.gpu_hbm_bytes_per_ms;
    out.stage_bytes_per_ms = static_hw.stage_bytes_per_ms;
    out.decode_copy_bytes_per_ms = static_hw.decode_copy_bytes_per_ms;
    out.host_pin_alloc_bytes_per_ms = static_hw.host_pin_alloc_bytes_per_ms;
    probed_h2d = probed_d2h = probed_hbm = probed_stage = true;  // an earlier load's measurement of this machine
  } else {
    // Pinned H2D & D2H ceiling once (32 MiB x 3 reps).
    if (req.api->startup_measure_pcie) {
      constexpr uint64_t kPcieBytes = 32ull << 20;
      flyx_startup_point_result pm{};
      if (req.api->startup_measure_pcie(/*direction=h2d*/ 0, /*pinned=*/1, kPcieBytes, 3, &pm) == 0 && pm.ok &&
          pm.min_ms > 0.0) {
        out.pcie_h2d_bytes_per_ms = double(kPcieBytes) / pm.min_ms;
        probed_h2d = true;
      }
      pm = {};
      if (req.api->startup_measure_pcie(/*direction=d2h*/ 1, /*pinned=*/1, kPcieBytes, 3, &pm) == 0 && pm.ok &&
          pm.min_ms > 0.0) {
        out.pcie_d2h_bytes_per_ms = double(kPcieBytes) / pm.min_ms;
        probed_d2h = true;
      }

      // The device's memory rate from one D2D copy (reads one buffer, writes the other), sized by hbm_probe_bytes past
      // any last-level cache.  No ceiling: a reading the event timer resolves is the rate.
      const uint64_t hbm_bytes = hbm_probe_bytes(dev, have_dev);
      pm = {};
      if (hbm_bytes > 0 &&
          req.api->startup_measure_pcie(/*direction=d2d*/ 2, /*pinned=*/1, hbm_bytes, 3, &pm) == 0 && pm.ok &&
          pm.min_ms >= kHbmProbeResolvedLaunches * out.gpu_launch_overhead_ms) {
        out.gpu_hbm_bytes_per_ms = std::max(2.0 * double(hbm_bytes) / pm.min_ms, kHbmFloorBytesPerMs);
        probed_hbm = true;
      }
    }
    if (!(out.pcie_h2d_bytes_per_ms > 0.0) && req.api->link_rate) {
      double lr = 0.0;
      if (req.api->link_rate(&lr) == 0 && lr > 0.0) {
        out.pcie_h2d_bytes_per_ms = lr;
        probed_h2d = true;
      }
    }
    if (!(out.pcie_h2d_bytes_per_ms > 0.0)) out.pcie_h2d_bytes_per_ms = 24.0e6;
    if (!(out.pcie_d2h_bytes_per_ms > 0.0)) out.pcie_d2h_bytes_per_ms = out.pcie_h2d_bytes_per_ms * 0.9;

    // 1-thread staging (scaled by 2/3 under concurrent DMA) and MT copy-back once.
    const size_t mt_threads = std::clamp<size_t>(hw / 4u, size_t(2), size_t(4));
    // The same two pinned buffers time pinned allocation: the second (the driver warm) first, else the first.
    double alloc_free_solo_ms = 0.0, alloc_free_mt_ms = 0.0;
    const double solo_stage = measure_cpu_stage_rate(req.api, 1, &alloc_free_solo_ms);
    out.stage_bytes_per_ms = solo_stage * (2.0 / 3.0);
    probed_stage = solo_stage > 0.0;
    out.decode_copy_bytes_per_ms = measure_cpu_stage_rate(req.api, mt_threads, &alloc_free_mt_ms);
    const double alloc_free_ms = alloc_free_mt_ms > 0.0 ? alloc_free_mt_ms : alloc_free_solo_ms;
    out.host_pin_alloc_bytes_per_ms = (alloc_free_ms > 0.0) ? double(kStageProbeBytes) / alloc_free_ms : 0.0;
    if (!(out.stage_bytes_per_ms > 0.0)) out.stage_bytes_per_ms = out.pcie_h2d_bytes_per_ms * 0.5;
    if (!(out.decode_copy_bytes_per_ms > 0.0)) out.decode_copy_bytes_per_ms = out.stage_bytes_per_ms;

    if (!cache_path.empty() && solo_stage > 0.0 && out.gpu_hbm_bytes_per_ms > 0.0) {
      save_static_hw_profile_v4(cache_path, {out.pcie_h2d_bytes_per_ms, out.pcie_d2h_bytes_per_ms,
                                             out.gpu_hbm_bytes_per_ms, out.stage_bytes_per_ms,
                                             out.decode_copy_bytes_per_ms, out.host_pin_alloc_bytes_per_ms});
    }
  }

  // Mapped host_read, active-rounds CPU cold BW + FLOP/s, gather break-even, and shared DDR contention envelope from
  // the backend in one single ABI query (0 duplicate micro-benches).
  if (req.api->plan_facts && req.bmodel) {
    flyx_plan_facts pf{};
    if (req.api->plan_facts(req.bmodel, &pf) == 0) {
      // Mapped zero-copy read rate: one canonical value written to both host_read_bytes_per_ms and
      // pcie_mapped_bytes_per_ms.  Prefer the calibrated PCIe mapped probe (link_mapped, preserved without an
      // artificial 0.95*link floor so slow mapped reads are never hidden), else unmeasured fallback at 0.95 * link (or
      // 0.95 * pcie_h2d below).  The dense layers' in-place read is its own rate (host_read_measured: the round GEMV's
      // many rows over mapped pages at once, not one coalesced stream).
      if (pf.host_read_measured > 0.0) out.dense_host_read_bytes_per_ms = pf.host_read_measured / 1000.0;
      double mapped_bpms = 0.0;
      if (pf.link_mapped > 0.0) {
        mapped_bpms = pf.link_mapped / 1000.0;
        probed_host_read = true;
      } else if (pf.link > 0.0) {
        mapped_bpms = (pf.link * 0.95) / 1000.0;
      }
      if (mapped_bpms > 0.0) {
        out.host_read_bytes_per_ms = mapped_bpms;
        out.pcie_mapped_bytes_per_ms = mapped_bpms;
      }

      // P2 fix: select hybrid_dot and cpu_cold_flops strictly for the model's active rounds mode (pf.rounds),
      // never std::max across other rounds' kernels!
      const int rounds_idx = (pf.rounds >= 0 && pf.rounds < 2) ? pf.rounds : -1;
      // Gate 4 (docs/design/numerics.md): backend sets pf.cpu_gpu_order=true only when every MoE layer's CPU
      // split-plane kernel matches GPU k_moe_blocks_q8_dp4a bit-for-bit (0 ULP), paired with exact SiTU/SwiGLU.
      out.cpu_cold_bit_exact_with_gpu = (pf.cpu_gpu_order && pf.exact_situ);
      const double active_hyb_dot = (rounds_idx >= 0) ? pf.hybrid_dot[rounds_idx] : 0.0;
      const double active_cpu_flops = (rounds_idx >= 0) ? pf.cpu_cold_flops[rounds_idx] : 0.0;
      const double all_cpu_dot = std::max(pf.cpu_dot[0], pf.cpu_dot[1]);
      probed_cpu_cold = active_hyb_dot > 0.0 || all_cpu_dot > 0.0;
      if (active_hyb_dot > 0.0) {
        out.cpu_cold_bytes_per_ms = active_hyb_dot / 1000.0;
      } else if (all_cpu_dot > 0.0) {
        const double thread_scale =
            (pf.hybrid_threads > 0 && pf.cpu_threads > pf.hybrid_threads)
                ? std::clamp(std::sqrt(double(pf.hybrid_threads) / double(pf.cpu_threads)), 0.5, 1.0)
                : 1.0;
        out.cpu_cold_bytes_per_ms = (all_cpu_dot / 1000.0) * thread_scale;
      }
      if (active_cpu_flops > 0.0) {
        out.cpu_cold_flops_per_ms = active_cpu_flops / 1000.0;
      }
      out.dense_cpu_widths = plan::dense_cpu_widths_of(pf);
      out.dense_cpu_repack_bytes_per_ms = std::max(0.0, pf.dense_cpu_repack / 1000.0);
      if (pf.gather_overhead_ms > 0.0) out.gather_overhead_ms = pf.gather_overhead_ms;
      if (pf.gather_save_per_cold_ms > 0.0) out.gather_save_per_cold_ms = pf.gather_save_per_cold_ms;
      out.cold_worker_threads = pf.cold_worker_threads;
      // A fallback bandwidth can price a plan but cannot justify starting CPU work on a cache miss.
      out.cache_split_measured = out.cpu_cold_bit_exact_with_gpu && pf.link_mapped > 0.0 &&
                                 active_hyb_dot > 0.0 && active_cpu_flops > 0.0 && pf.cold_worker_threads > 0;
      if (pf.n_ddr > 0) {
        const int n = std::min<int>(pf.n_ddr, FLYX_MAX_DDR_POINTS);
        out.ddr_contention_curve.reserve(size_t(n));
        double max_ddr_cpu_read = 0.0;
        for (int i = 0; i < n; ++i) {
          if (pf.ddr[i].gpu_read > 0.0 || pf.ddr[i].cpu_read > 0.0) {
            const double gpu_bpms = pf.ddr[i].gpu_read / 1000.0;
            const double cpu_bpms = pf.ddr[i].cpu_read / 1000.0;
            out.ddr_contention_curve.push_back({pf.ddr[i].cpu_threads, gpu_bpms, cpu_bpms});
            if (pf.ddr[i].cpu_threads > 0 && cpu_bpms > max_ddr_cpu_read) {
              max_ddr_cpu_read = cpu_bpms;
            }
          }
        }
        // Cap solo hybrid_dot by the measured concurrent DDR streaming ceiling so large L3 caches (e.g. 96 MiB
        // 3D V-Cache) or solo-CPU runs cannot overstate real DRAM streaming bandwidth during concurrent GPU execution.
        if (max_ddr_cpu_read > 0.0 && out.cpu_cold_bytes_per_ms > max_ddr_cpu_read) {
          out.cpu_cold_bytes_per_ms = max_ddr_cpu_read;
        }
      }
      if (pf.link > 0.0 && !(out.pcie_h2d_bytes_per_ms > 0.0)) out.pcie_h2d_bytes_per_ms = pf.link / 1000.0;
    }
  }
  if (!(out.host_read_bytes_per_ms > 0.0)) {
    const double fallback_mapped = out.pcie_h2d_bytes_per_ms * 0.95;
    out.host_read_bytes_per_ms = fallback_mapped;
    out.pcie_mapped_bytes_per_ms = fallback_mapped;
  } else if (!(out.pcie_mapped_bytes_per_ms > 0.0)) {
    out.pcie_mapped_bytes_per_ms = out.host_read_bytes_per_ms;
  }
  if (!(out.cpu_cold_bytes_per_ms > 0.0)) out.cpu_cold_bytes_per_ms = out.decode_copy_bytes_per_ms * 0.65;
  // Conservative arithmetic-intensity fallback for CPU FLOP/ms when backend did not supply multi-row FLOP probe.
  if (!(out.cpu_cold_flops_per_ms > 0.0)) out.cpu_cold_flops_per_ms = out.cpu_cold_bytes_per_ms * 4.0;

  // Derive exact model summary once via ExactStepWorkModel (zero duplicated geometry loops).
  std::shared_ptr<plan::ExactStepWorkModel> owned_work;
  const plan::ExactStepWorkModel* sw = req.step_work;
  if (!sw && req.model) {
    owned_work = plan::ExactStepWorkModel::from_model(*req.model);
    sw = owned_work.get();
  }
  double active_dec_bytes = 0.0;
  uint64_t total_weight_bytes = 0;
  if (sw) sw->model_summary(&active_dec_bytes, nullptr, &total_weight_bytes);

  // If D2D HBM micro-bench was unavailable (e.g., synthetic mock backend), refine from all-resident decode timing
  // before falling back to a safe floor.
  const bool likely_all_resident =
      have_dev && total_weight_bytes > 0 && double(total_weight_bytes) <= double(dev.mem_total) * 0.80;
  if (!(out.gpu_hbm_bytes_per_ms > 0.0) && likely_all_resident && req.plain_round_ms > 0.5 && active_dec_bytes > 0.0) {
    // The rate this model's plain rounds stream their weights at (launches included, so never above the memory's).
    out.gpu_hbm_bytes_per_ms = std::max(active_dec_bytes / req.plain_round_ms, kHbmFloorBytesPerMs);
    probed_hbm = true;  // timed on this device's plain round
  }
  if (!(out.gpu_hbm_bytes_per_ms > 0.0)) {
    out.gpu_hbm_bytes_per_ms = have_dev ? 600.0e6 : 400.0e6;
  }

  // Seed compute rates from HBM bandwidth until measured rates are available.
  double moe_dilution = 1.0;
  if (req.model) {
    const flyx_model_desc& md = req.model->desc();
    for (int32_t i = 0; i < md.n_blocks; ++i) {
      if (md.blocks[i].kind == FLYX_BLOCK_MOE && md.blocks[i].moe.n_experts > 1) {
        const double d = double(md.blocks[i].moe.n_experts) / double(std::max(md.blocks[i].moe.top_k, 1));
        moe_dilution = std::max(moe_dilution, d);
      }
    }
  }
  out.gpu_compute_flops_per_ms = out.gpu_hbm_bytes_per_ms * 200.0;
  const double peak = out.gpu_compute_flops_per_ms;
  auto push_anchor = [&](int r, double frac) {
    const int clamped_r = std::clamp(r, 1, 32768);
    if (!out.gemm_anchors.empty() && out.gemm_anchors.back().rows >= clamped_r) {
      out.gemm_anchors.back().flops_per_ms = peak * frac;
    } else {
      out.gemm_anchors.push_back({clamped_r, peak * frac});
    }
  };
  push_anchor(1, 0.08);
  push_anchor(int(std::llround(16.0 * moe_dilution)), 0.35);
  push_anchor(int(std::llround(64.0 * moe_dilution)), 0.65);
  push_anchor(int(std::llround(256.0 * moe_dilution)), 0.86);
  push_anchor(int(std::llround(512.0 * moe_dilution)), 0.96);
  push_anchor(int(std::llround(1024.0 * moe_dilution)), 1.00);
  out.gpu_attn_flops_per_ms = out.gpu_compute_flops_per_ms * 0.75;

  out.kv_index_scan_overhead_ms = std::max(0.05, out.gpu_launch_overhead_ms * 4.0);

  // Probes stamped kProbe, the defaults and heuristic seeds (the GEMM peak is seeded from HBM) kPrior: either is the
  // anchor online calibration starts from and stays within bounds of.
  auto stamp = [&out](plan::SpeedParam p, bool probed) { probed ? out.stamp_probe(p) : out.stamp_prior(p); };
  stamp(plan::SpeedParam::hbm, probed_hbm);
  stamp(plan::SpeedParam::pcie_h2d, probed_h2d);
  stamp(plan::SpeedParam::pcie_d2h, probed_d2h);
  stamp(plan::SpeedParam::host_read, out.probed(plan::SpeedParam::host_read));  // read_backend_facts stamps the two
  stamp(plan::SpeedParam::stage, probed_stage);
  stamp(plan::SpeedParam::cpu_cold, out.probed(plan::SpeedParam::cpu_cold));
  stamp(plan::SpeedParam::gpu_compute, false);

  out.version = 1;
  out.version_anchor_h2d = out.pcie_h2d_bytes_per_ms;
  out.version_anchor_d2h = out.pcie_d2h_bytes_per_ms;
  out.version_anchor_stage = out.stage_bytes_per_ms;
  out.version_anchor_hbm = out.gpu_hbm_bytes_per_ms;
  out.version_anchor_compute = out.gpu_compute_flops_per_ms;

  const double elapsed_ms = os::now_ms() - t_start;
  log::info("flyx: hardware registry %.1f ms [%s] (PCIe H2D %.1f / D2H %.1f GB/s, "
            "stage %.1f / mt %.1f GB/s, host_read %.1f (dense %.1f) / cpu_cold %.1f GB/s %.0f GFLOP/s, "
            "HBM %.0f GB/s, compute %.1f TFLOP/s, ddr_pts=%zu)",
            elapsed_ms, measured ? "probed" : "cached", out.pcie_h2d_bytes_per_ms / 1e6,
            out.pcie_d2h_bytes_per_ms / 1e6, out.stage_bytes_per_ms / 1e6, out.decode_copy_bytes_per_ms / 1e6,
            out.host_read_bytes_per_ms / 1e6, out.dense_host_read_bytes_per_ms / 1e6, out.cpu_cold_bytes_per_ms / 1e6,
            out.cpu_cold_flops_per_ms / 1e6, out.gpu_hbm_bytes_per_ms / 1e6, out.gpu_compute_flops_per_ms / 1e9,
            out.ddr_contention_curve.size());
  return out;
}

}  // namespace flyx::exec
