// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The machine's rates for MoE cold-expert planning, measured on the device and the CPU (expert_path.h), and the
// options' resolution.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "backends/cuda/backend.h"
#include "backends/cuda/loader/layout.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/cold_rates.h"
#include "backends/cuda/runtime/offload/dense_cpu_mlp.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "core/interfaces/atomic_file.h"

namespace flyx::cuda {
cudaError_t ddr_mapped_read(const void* mapped, size_t bytes, unsigned* check, int sms, cudaStream_t st);
namespace {
constexpr size_t kLinkBytes = size_t(64) << 20;  // pinned copies: past any cache on the way
// The CPU's reads come from DRAM: a plane of twice the last-level caches the probe's threads share between them (a
// server's chiplets' L3s add up: 12 of 32 MiB would hold a 256 MiB plane split over their threads), at least 256 MiB.
constexpr size_t kMinPlaneBytes = size_t(256) << 20;
size_t probe_plane_bytes() {
  static const size_t bytes = std::max(kMinPlaneBytes, 2 * last_level_cache_bytes());
  return bytes;
}
// The probes' dots run over the K of the model's cold experts (expert_path_rates' expert_k: its gate|up input, the
// hidden size) where every probe kernel takes it (whole 64-value NVFP4 blocks, within the hybrid's widest visit), else
// over kDefaultProbeK (no model, or a K they do not take).  A row's fixed costs spread over K, so the rates move a
// little with it, and the cache keeps a machine's rates for each K.
constexpr int kDefaultProbeK = 4096;
int probe_k(int expert_k) {
  return expert_k > 0 && expert_k % 64 == 0 && expert_k <= kColdSplitMaxK ? expert_k : kDefaultProbeK;
}

bool is_cuda_context_fatal(cudaError_t err) {
  switch (err) {
    case cudaErrorIllegalAddress:
    case cudaErrorIllegalInstruction:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorLaunchFailure:
    case cudaErrorLaunchTimeout:
    case cudaErrorMisalignedAddress:
    case cudaErrorAssert:
    case cudaErrorHardwareStackError:
    case cudaErrorECCUncorrectable:
    case cudaErrorDeviceUninitialized:
    case cudaErrorSystemNotReady:
    case cudaErrorUnknown:
      return true;
    default:
      return false;
  }
}

void throw_if_cuda_fatal(cudaError_t err, const char* where) {
  if (is_cuda_context_fatal(err)) {
    throw CudaContextFatal(std::string(where) + ": " + cudaGetErrorName(err) + ": " + cudaGetErrorString(err));
  }
}

// Scoped owner for CUDA resources acquired by a probe.  Destruction drains the stream before destroying events,
// stream, device memory, and pinned host memory (mirrors GpuScan in ddr_envelope.cpp).
struct ScopedProbeCuda {
  void* host = nullptr;
  void* device = nullptr;
  cudaStream_t st = nullptr;
  cudaEvent_t t0 = nullptr;
  cudaEvent_t t1 = nullptr;
  cudaError_t fatal = cudaSuccess;

  bool note(cudaError_t e) {
    if (e != cudaSuccess && fatal == cudaSuccess && is_cuda_context_fatal(e)) fatal = e;
    return e == cudaSuccess;
  }

  void drain() {
    if (st) (void)note(cudaStreamSynchronize(st));
  }

  ~ScopedProbeCuda() {
    if (st) (void)cudaStreamSynchronize(st);
    if (t1) cudaEventDestroy(t1);
    if (t0) cudaEventDestroy(t0);
    if (st) cudaStreamDestroy(st);
    if (device) cudaFree(device);
    if (host) cudaFreeHost(host);
    if (fatal == cudaSuccess) cudaGetLastError();
  }
};

struct JoinGuard {
  std::vector<std::thread>& workers;
  ~JoinGuard() {
    for (auto& w : workers)
      if (w.joinable()) w.join();
  }
};

std::mutex g_probe_worker_hook_mu;
std::atomic<ProbeWorkerHook> g_probe_worker_hook{nullptr};
void* g_probe_worker_ctx = nullptr;

void invoke_probe_worker_hook(int stage, int worker) {
  if (!g_probe_worker_hook.load(std::memory_order_acquire)) return;
  ProbeWorkerHook hook = nullptr;
  void* ctx = nullptr;
  {
    std::lock_guard lock(g_probe_worker_hook_mu);
    hook = g_probe_worker_hook.load(std::memory_order_relaxed);
    ctx = g_probe_worker_ctx;
  }
  if (hook) hook(stage, worker, ctx);
}

std::atomic<int> g_probe_cuda_error{0};
std::atomic<int> g_probe_cap_error{0};

// The best of five 64 MiB pinned host to device copies after one to warm up, GB/s; 0 where it could not measure.
double measure_link() {
  double best = 0;
  cudaError_t fatal = cudaSuccess;
  {
    ScopedProbeCuda r;
    const int injected = g_probe_cuda_error.load(std::memory_order_acquire);
    if (injected != 0) {
      (void)r.note(cudaError_t(injected));
    } else if (r.note(cuda_alloc_pinned(&r.host, kLinkBytes, cudaHostAllocDefault)) &&
               r.note(cuda_alloc_device(&r.device, kLinkBytes)) &&
               r.note(cudaStreamCreateWithFlags(&r.st, cudaStreamNonBlocking)) && r.note(cudaEventCreate(&r.t0)) &&
               r.note(cudaEventCreate(&r.t1))) {
      std::memset(r.host, 0x5a, kLinkBytes);
      for (int i = 0; i < 6; ++i) {
        if (!r.note(cudaEventRecord(r.t0, r.st)) ||
            !r.note(cudaMemcpyAsync(r.device, r.host, kLinkBytes, cudaMemcpyHostToDevice, r.st)) ||
            !r.note(cudaEventRecord(r.t1, r.st)) || !r.note(cudaEventSynchronize(r.t1)))
          break;
        float ms = 0;
        if (i && r.note(cudaEventElapsedTime(&ms, r.t0, r.t1)) && ms > 0)
          best = std::max(best, double(kLinkBytes) / (double(ms) * 1e-3) / 1e9);
      }
      r.drain();
    }
    fatal = r.fatal;
  }
  throw_if_cuda_fatal(fatal, "expert path link probe");
  return best;
}

// fn(first, last) over [0, n) on `threads` threads (the caller one of them), the best of three passes after one to
// warm up: seconds.
template <class Fn>
double best_pass(int threads, size_t n, Fn fn) {
  threads = std::max(1, threads);
  double best = 0;
  for (int pass = 0; pass < 4; ++pass) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(size_t(threads - 1));
    std::mutex err_mu;
    std::exception_ptr first_err;
    auto record_err = [&](std::exception_ptr ep) {
      std::lock_guard lock(err_mu);
      if (!first_err) first_err = ep;
    };
    {
      JoinGuard join{workers};
      for (int t = 1; t < threads; ++t) {
        workers.emplace_back([&, t] {
          try {
            invoke_probe_worker_hook(0, t);
            fn(n * size_t(t) / size_t(threads), n * size_t(t + 1) / size_t(threads));
          } catch (...) {
            record_err(std::current_exception());
          }
        });
      }
      try {
        invoke_probe_worker_hook(0, 0);
        fn(0, n / size_t(threads));
      } catch (...) {
        record_err(std::current_exception());
      }
    }
    if (first_err) std::rethrow_exception(first_err);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (pass && (best == 0 || s < best)) best = s;
  }
  return best;
}

// The CPU path's NVFP4 dot with its own fast kernels (ggml's Q8_0 inputs and integer dot where the type takes it,
// else the generic float kernel) over NVFP4 rows of the plane, one input row.
double measure_cpu_path(const uint8_t* plane, size_t plane_bytes, int threads, CpuIsa isa, bool fast, int K) {
  const int dt = FLYX_DT_GGML_NVFP4;
  const size_t row = size_t(K) / size_t(flyx_block_values(dt)) * size_t(flyx_block_bytes(dt));
  const size_t rows = plane_bytes / row;
  const QuantDot quant = !fast ? nullptr : cold_ggml_kernel(dt, K, isa);
  const FloatDot floats = quant ? nullptr : cold_float_kernel(dt, K, isa);
  if (!quant && !floats) return 0;
  const std::vector<float> x32(K, 1.f);
  std::vector<ColdQ8> x8(K / 32);
  if (quant)
    quantize_ggml_q8_0(x32.data(), x8.data(), K, isa);
  else
    prepare_cold_q8(x32.data(), x8.data(), K, isa);
  std::atomic<float> sink{0};
  const double s = best_pass(threads, rows, [&](size_t first, size_t last) {
    float sum = 0;
    for (size_t r = first; r < last; ++r)
      sum += quant ? quant(plane + r * row, x8.data(), K) : floats(plane + r * row, x32.data(), K);
    sink.store(sum, std::memory_order_relaxed);
  });
  return s > 0 ? double(rows * row) / s / 1e9 : 0;
}

// Fast (< 5 ms) multi-row L2-resident CPU compute ceiling probe in GFLOP/s for the q8 rounds' NVFP4 cold-expert
// kernel.  Keeps a small 64-row weight slice hot in L2 cache while sweeping 8 activation rows per weight row so the
// measurement isolates pure SIMD dot compute throughput (not DDR5 bandwidth) for multi-row roofline pricing.
double measure_exact_gflops(const uint8_t* plane, int threads, CpuIsa isa, int K) {
  constexpr size_t kSliceRows = 64;
  constexpr int kBatch = 8;
  constexpr size_t kWorkItems = 4096;
  const size_t p_row = size_t(K) / 2, s_row = size_t(K) / 16;
  const uint8_t* payload = plane;
  const uint8_t* scales = plane + kSliceRows * p_row;
  const size_t q8_stride = K / 32;
  std::vector<float> x(K);
  std::vector<ColdQ8> xqs(size_t(kBatch) * q8_stride);
  for (int b = 0; b < kBatch; ++b) {
    for (size_t k = 0; k < size_t(K); ++k) x[k] = 0.5f + 0.05f * float((b + k) & 7u);
    prepare_cold_q8(x.data(), xqs.data() + size_t(b) * q8_stride, K, isa);
  }
  std::atomic<float> sink{0};
  const double s = best_pass(threads, kWorkItems, [&](size_t first, size_t last) {
    float sum = 0.f;
    for (size_t it = first; it < last; ++it) {
      const size_t r = it & (kSliceRows - 1);
      for (int b = 0; b < kBatch; ++b)
        sum += cold_split_q8_dot(FLYX_DT_GGML_NVFP4, payload + r * p_row, scales + r * s_row,
                                 xqs.data() + size_t(b) * q8_stride, K, isa);
    }
    sink.store(sum, std::memory_order_relaxed);
  });
  const double total_flops = 2.0 * double(kWorkItems) * double(kBatch) * double(K);
  return s > 0 ? total_flops / s / 1e9 : 0;
}

// The hybrid's actual NVFP4 gate|up dot over split planes: int8 ColdQ8 SIMD (cold_split_q8_dot on prepare_cold_q8
// inputs; q8 rounds).
double measure_exact(const uint8_t* plane, size_t plane_bytes, int threads, CpuIsa isa, int K) {
  const size_t p_row = size_t(K) / 2, s_row = size_t(K) / 16, row = p_row + s_row,
               rows = plane_bytes / row;
  const uint8_t* payload = plane;
  const uint8_t* scales = plane + rows * p_row;
  const std::vector<float> x(K, 1.f);
  std::vector<ColdQ8> xq(K / 32);
  prepare_cold_q8(x.data(), xq.data(), K, isa);
  std::atomic<float> sink{0};
  const double s = best_pass(threads, rows, [&](size_t first, size_t last) {
    float sum = 0;
    for (size_t r = first; r < last; ++r)
      sum += cold_split_q8_dot(FLYX_DT_GGML_NVFP4, payload + r * p_row, scales + r * s_row, xq.data(), K, isa);
    sink.store(sum, std::memory_order_relaxed);
  });
  return s > 0 ? double(rows * row) / s / 1e9 : 0;
}

// A cold MXFP4 expert reads two equally large planes of weights. Time the actual tiled worker
// calls in each direction, including the intermediate activation, with signed up inputs and
// nonnegative down inputs. A single-row stream measures DRAM, an eight-row tile the compute rate.
double measure_mxfp4(uint8_t* plane, size_t bytes, int threads, CpuIsa isa, int K, int I, int rows) {
  constexpr int tile = 32, batch = 8;
  auto seconds_per_weight = [&](int width, bool up) {
    const size_t payload = size_t(width) / 2, scale = size_t(width) / 16;
    const size_t tiles = bytes / (tile * (payload + scale));
    const size_t work = rows == 1 ? tiles : 128;
    if (!tiles) return 0.0;
    uint8_t* scales = plane + tiles * tile * payload;
    // Random scale bits can be NaNs or denormals. Use a finite power of two for every group.
    const uint16_t unit = 0x3f00;
    for (size_t j = 0; j < tiles * tile * scale; j += 2) std::memcpy(scales + j, &unit, 2);
    std::vector<float> input(width);
    std::vector<ColdQ8> x(size_t(rows) * (width / 32));
    const ColdQ8* in[batch];
    int out_rows[batch];
    for (int i = 0; i < rows; ++i) {
      for (int k = 0; k < width; ++k) input[k] = float((k + i) % 13 - (up ? 6 : 0)) / 16.f;
      ColdQ8* q = x.data() + size_t(i) * (width / 32);
      prepare_cold_q8(input.data(), q, width, isa);
      in[i] = q;
      out_rows[i] = i;
    }
    const double t = best_pass(threads, work, [&](size_t first, size_t last) {
      float out[tile * batch], act[tile * batch];
      ColdQ8 q[batch];
      for (size_t j = first; j < last; ++j) {
        const size_t b = (rows == 1 ? j : first % tiles) * tile;
        cold_split_q8_project(FLYX_DT_GGML_MXFP4, plane + b * payload, payload, scales + b * scale, scale, 0, tile,
                              width, in, out_rows, rows, 1.f, out, tile, isa);
        if (up) {
          cold_relu2(out, rows * tile, 1.f, act, isa);
          prepare_cold_q8(act, q, rows * tile, isa);
        }
      }
    });
    return t / (double(work) * tile * width);
  };
  const double up = seconds_per_weight(K, true), down = seconds_per_weight(I, false);
  if (!(up > 0 && down > 0)) return 0;
  const double per_weight = (up + down) * 0.5;
  return (rows == 1 ? 18.0 / 32 : 2.0 * rows) / per_weight / 1e9;
}

// Solo GPU mapped-page read rate (`link_mapped`, GB/s) over mapped host memory.
double measure_link_mapped() {
  double best = 0;
  int device = 0;
  cudaDeviceProp prop{};
  const cudaError_t dev_err = cudaGetDevice(&device);
  if (dev_err != cudaSuccess) {
    throw_if_cuda_fatal(dev_err, "expert path mapped probe");
    cudaGetLastError();
    return 0;
  }
  const cudaError_t prop_err = cudaGetDeviceProperties(&prop, device);
  if (prop_err != cudaSuccess || !prop.canMapHostMemory || prop.multiProcessorCount <= 0) {
    throw_if_cuda_fatal(prop_err, "expert path mapped probe");
    cudaGetLastError();
    return 0;
  }
  const int sms = prop.multiProcessorCount;
  cudaError_t fatal = cudaSuccess;
  {
    ScopedProbeCuda r;
    void* mapped = nullptr;
    if (r.note(cuda_alloc_pinned(&r.host, kLinkBytes, cudaHostAllocMapped)) &&
        r.note(cudaHostGetDevicePointer(&mapped, r.host, 0)) && r.note(cuda_alloc_device(&r.device, sizeof(unsigned))) &&
        r.note(cudaStreamCreateWithFlags(&r.st, cudaStreamNonBlocking)) && r.note(cudaEventCreate(&r.t0)) &&
        r.note(cudaEventCreate(&r.t1))) {
      auto* check = static_cast<unsigned*>(r.device);
      std::fill_n(static_cast<unsigned*>(r.host), kLinkBytes / sizeof(unsigned), 1u);
      auto gpu_scan = [&](int passes) -> double {
        if (!r.note(cudaMemsetAsync(check, 0, sizeof(*check), r.st)) || !r.note(cudaEventRecord(r.t0, r.st))) {
          r.drain();
          return 0;
        }
        for (int i = 0; i < passes; ++i) {
          if (!r.note(ddr_mapped_read(mapped, kLinkBytes, check, sms, r.st))) {
            r.drain();
            return 0;
          }
        }
        if (!r.note(cudaEventRecord(r.t1, r.st)) || !r.note(cudaEventSynchronize(r.t1))) {
          r.drain();
          return 0;
        }
        float ms = 0;
        unsigned sum = 0;
        if (!r.note(cudaEventElapsedTime(&ms, r.t0, r.t1)) || !(ms > 0) ||
            !r.note(cudaMemcpy(&sum, check, sizeof(sum), cudaMemcpyDeviceToHost)) ||
            sum != unsigned(size_t(passes) * (kLinkBytes / sizeof(unsigned))))
          return 0;
        return double(passes) * double(kLinkBytes) / (double(ms) * 1e-3) / 1e9;
      };
      // Solo mapped-page read rate (1 warm-up pass, best of 3 runs of 2 passes).
      if (gpu_scan(1) > 0) {
        for (int i = 0; i < 3 && r.fatal == cudaSuccess; ++i) best = std::max(best, gpu_scan(2));
      }
      r.drain();
    }
    fatal = r.fatal;
  }
  throw_if_cuda_fatal(fatal, "expert path mapped probe");
  return best;
}

}  // namespace

int hybrid_pool_threads(const BackendOptions& o) {
  return HybridPool::default_threads(cpu_static_threads(o.cpu_quota_milli));
}

int effective_hybrid_threads(const BackendOptions& o) {
  return o.expert_hybrid_threads > 0 ? std::min(o.expert_hybrid_threads, HybridPool::kMaxThreads)
                                     : hybrid_pool_threads(o);
}

int dense_cpu_mlp_threads(const BackendOptions& o) {
  return o.expert_hybrid_threads > 0 ? effective_hybrid_threads(o) : cpu_static_threads(o.cpu_quota_milli);
}

namespace {

int cpu_path_threads(const BackendOptions& o) {
  // Bound to the execution pool's own cap (ColdPool clamps to 64).
  if (o.expert_threads > 0) return std::clamp(o.expert_threads, 1, 64);
  return cpu_static_threads(o.cpu_quota_milli);
}
CpuIsa hybrid_isa(const BackendOptions& o) {
  const CpuIsa widest = cold_fast_isa();
  return o.expert_simd >= 512 ? widest : o.expert_simd >= 256 ? std::min(widest, CpuIsa::avx2) : CpuIsa::scalar;
}

std::string path_machine_prefix(const BackendOptions& o) {
  int device = 0, driver = 0;
  cudaDeviceProp p{};
  const cudaError_t dev_err = cudaGetDevice(&device);
  if (dev_err != cudaSuccess) {
    throw_if_cuda_fatal(dev_err, "expert path machine key");
    cudaGetLastError();
    return "";
  }
  const cudaError_t prop_err = cudaGetDeviceProperties(&p, device);
  if (prop_err != cudaSuccess) {
    throw_if_cuda_fatal(prop_err, "expert path machine key");
    cudaGetLastError();
    return "";
  }
  cudaDriverGetVersion(&driver);
  std::string s = p.name;
  char part[128];
  for (unsigned char b : p.uuid.bytes) {
    std::snprintf(part, sizeof(part), "%02x", unsigned(b));
    s += part;
  }
  std::snprintf(part, sizeof(part), "|%04x:%02x:%02x|%d|", unsigned(p.pciDomainID), unsigned(p.pciBusID),
                unsigned(p.pciDeviceID), driver);
  s += part;
  s += o.cpu_brand;
  return s;
}

int legacy_cpu_threads(const BackendOptions& o) {
  if (o.expert_threads > 0) return o.expert_threads;
  return cpu_static_threads(o.cpu_quota_milli);
}

// Stable v3 identity format, unchanged by rates cache schema bumps
// or the execution pool's thread clamp on explicit expert_threads > 64.
std::string path_machine_v3(const BackendOptions& o) {
  std::string s = path_machine_prefix(o);
  if (s.empty()) return s;
  char part[128];
  std::snprintf(part, sizeof(part), "|%d|%d|%d|%d|%d", legacy_cpu_threads(o), effective_hybrid_threads(o), o.expert_simd,
                int(o.expert_cpu_kernels), int(hybrid_isa(o)));
  s += "|planes";  // the retired expert_cpu_planes' default, kept so cached calibrations keep their key
  return s + part;
}

// What the rates cache depends on: hardware, driver, thread counts, ISA limits and both projection widths.
std::string path_rates_machine(const BackendOptions& o, int K, int inter) {
  std::string s = path_machine_prefix(o);
  if (s.empty()) return s;
  char part[128];
  std::snprintf(part, sizeof(part), "|%d|%d|%d|%d|%d|K%d", cpu_path_threads(o), effective_hybrid_threads(o),
                o.expert_simd, int(o.expert_cpu_kernels), int(hybrid_isa(o)), K);
  if (inter) return s + part + "|mxfp4-1-I" + std::to_string(inter);
  return s + part;
}

std::optional<bool> query_can_map_host_memory() {
  const int injected = g_probe_cap_error.load(std::memory_order_acquire);
  if (injected != 0) {
    throw_if_cuda_fatal(cudaError_t(injected), "expert path probe");
    return std::nullopt;
  }
  int device = 0;
  cudaDeviceProp prop{};
  const cudaError_t dev_err = cudaGetDevice(&device);
  if (dev_err != cudaSuccess) {
    throw_if_cuda_fatal(dev_err, "expert path probe");
    cudaGetLastError();
    return std::nullopt;
  }
  const cudaError_t prop_err = cudaGetDeviceProperties(&prop, device);
  if (prop_err != cudaSuccess) {
    throw_if_cuda_fatal(prop_err, "expert path probe");
    cudaGetLastError();
    return std::nullopt;
  }
  return prop.canMapHostMemory != 0;
}

// Every rate the planner reads, in the file's order.
constexpr double PathRates::* kKeptPathRates[] = {&PathRates::link, &PathRates::link_mapped, &PathRates::cpu_ggml,
                                                   &PathRates::exact_q8, &PathRates::exact_q8_gflops};

// Whether a probe read them all: the mapped link's only where the device maps host memory (can_map; unknown: no).
bool rates_complete_for(const PathRates& r, std::optional<bool> can_map) {
  if (!can_map.has_value()) return false;
  for (const auto rate : kKeptPathRates)
    if (!(r.*rate > 0) && (rate != &PathRates::link_mapped || *can_map)) return false;
  return true;
}

PathRates measure_rates(const BackendOptions& o, int K, int inter, bool* complete,
                        std::optional<bool> known_can_map = std::nullopt) {
  if (complete) *complete = false;
  PathRates r;
  r.link = measure_link();
  r.cpu_threads = cpu_path_threads(o);
  r.hybrid_threads = effective_hybrid_threads(o);
  const std::optional<bool> can_map = query_can_map_host_memory();
  std::vector<uint8_t> plane;
  // A plane past a large L3 the host cannot spare: the least one (past a desktop's caches still).
  for (const size_t bytes : {probe_plane_bytes(), kMinPlaneBytes}) {
    try {
      plane.resize(bytes);
      break;
    } catch (const std::bad_alloc&) {
    }
  }
  if (plane.empty()) return r;
  std::mt19937_64 rng(2026);
  for (size_t i = 0; i + 8 <= plane.size(); i += 8) {
    const uint64_t v = rng();
    std::memcpy(plane.data() + i, &v, 8);
  }
  const CpuIsa isa = cpu_isa_limit(o.expert_simd);
  auto safe_probe = [](auto&& fn) {
    try {
      fn();
    } catch (const CudaContextFatal&) {
      throw;
    } catch (const std::bad_alloc&) {
    } catch (const std::system_error&) {
    }
  };
  const size_t plane_bytes = plane.size();
  safe_probe([&] {
    r.cpu_ggml = measure_cpu_path(plane.data(), plane_bytes, r.cpu_threads, isa, o.expert_cpu_kernels, probe_k(K));
    r.cpu_gpu = 0;
  });
  safe_probe([&] {
    const CpuIsa simd = hybrid_isa(o);
    if (inter) {
      r.exact_q8 = measure_mxfp4(plane.data(), plane_bytes, r.hybrid_threads, simd, K, inter, 1);
      r.exact_q8_gflops = measure_mxfp4(plane.data(), plane_bytes, r.hybrid_threads, simd, K, inter, 8);
    } else {
      r.exact_q8 = measure_exact(plane.data(), plane_bytes, r.hybrid_threads, simd, K);
      r.exact_q8_gflops = measure_exact_gflops(plane.data(), r.hybrid_threads, simd, K);
    }
  });
  safe_probe([&] { r.link_mapped = measure_link_mapped(); });
  *complete = rates_complete_for(r, can_map);
  return r;
}
}  // namespace

void expert_path_probe_worker_hook_for_test(ProbeWorkerHook hook, void* ctx) {
  std::lock_guard lock(g_probe_worker_hook_mu);
  g_probe_worker_ctx = hook ? ctx : nullptr;
  g_probe_worker_hook.store(hook, std::memory_order_release);
}

bool is_cuda_context_fatal_code(int cuda_error) { return is_cuda_context_fatal(cudaError_t(cuda_error)); }

void expert_path_probe_cuda_error_for_test(int cuda_error) {
  g_probe_cuda_error.store(cuda_error, std::memory_order_release);
}

void expert_path_probe_cap_error_for_test(int cuda_error) {
  g_probe_cap_error.store(cuda_error, std::memory_order_release);
}

uint64_t expert_path_rates_key_for_test(const BackendOptions& o, int expert_k, int inter) {
  const std::string machine = path_rates_machine(o, inter ? expert_k : probe_k(expert_k), inter);
  return machine.empty() ? 0 : expert_path_key(machine);
}

PathRates expert_path_rates(const BackendOptions& o, const char** source, int expert_k, int inter) {
  static std::mutex mu;
  static std::vector<std::pair<uint64_t, PathRates>> kept;
  const auto valid = [](int n) { return n > 0 && n <= kColdSplitMaxK && n % 32 == 0; };
  if (inter && (!valid(expert_k) || !valid(inter))) return {};
  const int K = inter ? expert_k : probe_k(expert_k);
  const std::string machine = path_rates_machine(o, K, inter);
  if (machine.empty()) {
    bool complete = false;
    PathRates r = measure_rates(o, K, inter, &complete);
    if (source) *source = "measured";
    return r;
  }
  const uint64_t key = expert_path_key(machine);
  std::lock_guard lock(mu);
  for (const auto& [k, r] : kept)
    if (k == key) {
      if (source) *source = "kept";
      return r;
    }
  PathRates r;
  const auto measure = [&] {
    bool complete = false;
    r = measure_rates(o, K, &complete);
    std::vector<double> rates;
    if (complete)
      for (const auto rate : kKeptPathRates) rates.push_back(r.*rate);
    return rates;
  };
  std::vector<double> best;
  if (machine.empty()) {  // no device to name: nothing to keep them under
    if (source) *source = "measured";
    best = measure();
  } else {
    best = interfaces::best_rates(machine_rate_readings(o.expert_path_cache, "expert-path", machine,
                                                        std::size(kKeptPathRates), measure, source));
  }
  bool complete = cached;
  if (!cached) {
    r = measure_rates(o, K, inter, &complete, can_map);
    if (!file.empty() && complete) {
      const std::string encoded = encode_path_rates(key, r);
      if (!encoded.empty()) (void)interfaces::write_file_atomic(file, encoded);
    }
  }
  if (source) *source = cached ? "cached" : "measured";
  if (complete) kept.emplace_back(key, r);
  return r;
}

uint64_t expert_path_machine_key(const BackendOptions& o) {
  return expert_path_machine_id_from_string(path_machine_v3(o));
}

namespace {

// One CPU kernel's rates on `threads` threads (kernel: its name in the file's and in the key).
Q4KPanelRates cached_kernel_rates(const BackendOptions& o, int threads, const char* kernel,
                                  Q4KPanelRates (*measure)(int, CpuIsa, size_t), const char** source) {
  constexpr int kWidths = Q4KPanelRates::kWidths;
  const CpuIsa limit = hybrid_isa(o);
  const std::string id = o.cpu_brand + "|" + std::to_string(threads) + "|" +
                         q4k_panel_isa_name(q4k_panel_isa_from_cpu_isa(limit)) + "|" + kernel;
  const std::vector<double> best = interfaces::best_rates(machine_rate_readings(
      o.expert_path_cache, kernel, id, 3 + 2 * size_t(kWidths),
      [&] {
        const Q4KPanelRates r = measure(threads, limit, size_t(256) << 20);
        std::vector<double> rates;
        if (!(r.bw_gbs > 0.0) || !(r.gflops > 0.0)) return rates;
        rates = {r.bw_gbs, r.gflops, r.repack_gbs};
        for (int k = 0; k < kWidths; ++k) rates.insert(rates.end(), {double(r.widths[k]), r.width_read_gbs[k]});
        return rates;
      },
      source));
  Q4KPanelRates r;
  if (best.empty()) return r;
  r.bw_gbs = best[0], r.gflops = best[1], r.repack_gbs = best[2];
  for (int k = 0; k < kWidths; ++k)
    r.widths[k] = int(best[size_t(3 + 2 * k)]), r.width_read_gbs[k] = best[size_t(4 + 2 * k)];
  return r;
}

}  // namespace

Q4KPanelRates cached_q4k_panel_rates(const BackendOptions& o, const char** source) {
  return cached_kernel_rates(o, effective_hybrid_threads(o), "cold-q4k", measure_q4k_panel_rates, source);
}

Q4KPanelRates cached_cold_bf16_rates(const BackendOptions& o, const char** source) {
  return cached_kernel_rates(o, effective_hybrid_threads(o), "cold-bf16", measure_cold_bf16_rates, source);
}

Q4KPanelRates cached_dense_cpu_mlp_rates(const BackendOptions& o, const char** source) {
  return cached_kernel_rates(o, dense_cpu_mlp_threads(o), "dense-mlp", measure_dense_cpu_mlp_rates, source);
}

static_assert(kNvfp4RoundsMma == 0 && kNvfp4RoundsQ8 == 1, "nvfp4_decode_for's rounds (expert_path.cpp)");

// Whether every target MoE block's experts are gateless (up, relu^2, down); skips draft-only MTP MoE blocks
// identically to nvfp4_expert_file (Gate 4: loading a drafter must not change target prefill arithmetic).
static bool gateless_experts(const flyx_model_desc& d) {
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks)) return false;
  const std::vector<char> draft_moe = draft_moe_blocks(d);
  bool any = false;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE || draft_moe[size_t(i)]) continue;
    if (d.blocks[i].moe.act != FLYX_MOE_RELU2) return false;
    any = true;
  }
  return any;
}

// Whether every target MoE block's routed experts are held as bfloat16 rows (loader/layout.h expert_blocks: BF16 and
// other float files, block types the kernels take no packed form of, any but NVFP4 with blocks=bf16) and the CPU takes
// their layers: SwiGLU or SiTU, no expert biases, no latent experts.  resolve_nvfp4_decode gives such a file
// moe_situ=exact, the activation the CPU's rounds compute bit for bit (Gate 4).
static bool bf16_expert_file(const flyx_model_desc& d, bool packed_blocks) {
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  const std::vector<char> draft_moe = draft_moe_blocks(d);
  bool any = false;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE || draft_moe[size_t(i)]) continue;
    const auto& f = d.blocks[i].moe;
    if ((f.act != FLYX_MOE_SWIGLU && f.act != FLYX_MOE_SITU) || f.gate_b >= 0 || f.up_b >= 0 || f.down_b >= 0 ||
        f.latent > 0)
      return false;
    for (int w : {f.gate_up < 0 ? f.gate : f.gate_up, f.gate_up < 0 ? f.up : f.gate_up, f.down}) {
      if (w < 0 || w >= d.n_weights || !d.weights[w].t) return false;
      const auto& t = *d.weights[w].t;
      if (t.ndim != 3 || t.shape[2] <= 0 || t.dtype == FLYX_DT_NVFP4 || t.dtype == FLYX_DT_GGML_NVFP4 ||
          expert_blocks(t.dtype, size_t(t.shape[2]), packed_blocks).values)
        return false;
    }
    any = true;
  }
  return any;
}

void resolve_nvfp4_decode(const flyx_model_desc& d, BackendOptions* o, std::string* why) {
  if (why) why->clear();
  const bool rounds_given = o->nvfp4_rounds_given;
  const bool file = nvfp4_expert_file(d);
  const bool dense_q4k = !file && dense_q4k_file(d, o->packed_blocks);
  const bool bf16_experts = !file && bf16_expert_file(d, o->packed_blocks);
  if (!o->moe_pairs_f16_given) o->kernels.moe_pairs_f16 = file;
  // FP4 inputs for a down whose K ends inside a 128-value stage: gateless experts' (Nemotron-3-Nano's 1,856) keep the
  // output close to exact inputs'; Gemma 4 26B-A4B's (704, GELU) moved it twice as far and gained 4% (numerics.md).
  o->kernels.moe_a4_half = file && gateless_experts(d);
  const Nvfp4Decode c = nvfp4_decode_for(file, rounds_given ? o->kernels.moe_nvfp4_rounds : -1,
                                         o->moe_situ_given ? int(o->kernels.moe_situ == kSituExact) : -1);
  o->kernels.moe_nvfp4_rounds = c.rounds;
  const bool exact = c.exact_situ || (!o->moe_situ_given && (dense_q4k || bf16_experts));
  o->kernels.moe_situ = exact ? kSituExact : kSituFast;
  if (!why) return;
  if (!file) {
    if (dense_q4k || bf16_experts) {
      *why = std::string(dense_q4k ? "dense Q4_K SwiGLU" : "experts held as bf16 rows") +
             " (auto): moe_situ=" + (exact ? "exact" : "fast") + (o->moe_situ_given ? " (given)" : "");
    }
    return;
  }
  // q8exact: the auto bundle on an NVFP4 expert file (q8 rounds, exact SiTU). Unlike the old q8x it carries no
  // placement-invariance promise: the CPU path uses its own arithmetic (Gate 4: KL close, not bits).
  const bool q8exact =
      c.rounds == kNvfp4RoundsQ8 && c.exact_situ && nvfp4_expert_file(d, o->packed_blocks);
  *why = std::string(q8exact ? "q8exact" : "not q8exact") +
         " (auto, NVFP4 expert file): moe_nvfp4_rounds=" + (c.rounds == kNvfp4RoundsQ8 ? "q8" : "mma") +
         (rounds_given ? " (given)" : "") + ", moe_situ=" + (c.exact_situ ? "exact" : "fast") +
         (o->moe_situ_given ? " (given)" : "") + (o->expert_cpu_kernels ? "" : ", expert_cpu_kernels=0");
}

void resolve_expert_path(BackendOptions* o, std::string* why) {
  // auto leaves expert_hybrid as given: every expert starts on the device (the planner places the cold ones), so no
  // machine rates choose a path at open.
  const auto path = ExpertPath(std::clamp(o->expert_path, 0, 2));
  switch (path) {
    case ExpertPath::mapped:
      o->expert_hybrid = 0;
      break;
    case ExpertPath::hybrid:
      o->expert_hybrid = std::max(1, o->expert_hybrid);
      break;
    default:
      break;
  }
  if (why) *why = path == ExpertPath::automatic ? std::string() : std::string(expert_path_name(path)) + " (the option)";
}

}  // namespace flyx::cuda
