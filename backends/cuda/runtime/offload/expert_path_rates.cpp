// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The machine's rates for MoE cold-expert planning, measured on the device and the CPU (expert_path.h), and the
// options' resolution.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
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
#include "backends/cuda/runtime/row_pool.h"
#include "core/interfaces/atomic_file.h"

namespace flyx::cuda {
cudaError_t ddr_mapped_read(const void* mapped, size_t bytes, unsigned* check, int sms, cudaStream_t st);
namespace {
constexpr size_t kLinkBytes = size_t(64) << 20;  // pinned copies: past any cache on the way
// The CPU's reads come from DRAM: a matrix of twice the last-level caches its threads share between them (a server's
// chiplets' L3s add up: 12 of 32 MiB would hold 256 MiB split over their threads), at least 256 MiB.
size_t stream_bytes() {
  static const size_t bytes = std::max(size_t(256) << 20, 2 * last_level_cache_bytes());
  return bytes;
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

CpuIsa hybrid_isa(const BackendOptions& o) {
  const CpuIsa widest = cold_fast_isa();
  return o.expert_simd >= 512 ? widest : o.expert_simd >= 256 ? std::min(widest, CpuIsa::avx2) : CpuIsa::scalar;
}

}  // namespace

std::string expert_path_machine(const BackendOptions& o) {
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

namespace {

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

}  // namespace

bool is_cuda_context_fatal_code(int cuda_error) { return is_cuda_context_fatal(cudaError_t(cuda_error)); }

void expert_path_probe_cuda_error_for_test(int cuda_error) {
  g_probe_cuda_error.store(cuda_error, std::memory_order_release);
}

void expert_path_probe_cap_error_for_test(int cuda_error) {
  g_probe_cap_error.store(cuda_error, std::memory_order_release);
}

PathRates expert_path_rates(const BackendOptions& o, const char** source) {
  const std::string machine = expert_path_machine(o);
  PathRates r;
  const auto measure = [&]() -> std::vector<double> {
    r.link = measure_link();
    const std::optional<bool> can_map = query_can_map_host_memory();
    r.link_mapped = measure_link_mapped();
    // Kept where both were read: the mapped link's only where the device maps host memory (unknown: not kept).
    if (!can_map || !(r.link > 0) || (*can_map && !(r.link_mapped > 0))) return {};
    return {r.link, r.link_mapped};
  };
  if (machine.empty()) {  // no device to name: nothing to keep them under
    if (source) *source = "measured";
    measure();
    return r;
  }
  const std::vector<double> best =
      interfaces::best_rates(machine_rate_readings(o.expert_path_cache, "link", machine, 2, measure, source));
  // An incomplete probe's rates serve this look alone, and only where no reading was kept.
  if (!best.empty()) r.link = best[0], r.link_mapped = best[1];
  return r;
}

namespace {

// One CPU kernel's rates on `threads` threads (kernel: its name in the file's and in the key).
Q4KPanelRates cached_kernel_rates(const BackendOptions& o, int threads, const char* kernel,
                                  const std::function<Q4KPanelRates(int, CpuIsa, size_t)>& measure,
                                  const char** source) {
  constexpr int kWidths = Q4KPanelRates::kWidths;
  const CpuIsa limit = hybrid_isa(o);
  const std::string id = o.cpu_brand + "|" + std::to_string(threads) + "|" +
                         q4k_panel_isa_name(q4k_panel_isa_from_cpu_isa(limit)) + "|" + kernel;
  const std::vector<double> best = interfaces::best_rates(machine_rate_readings(
      o.expert_path_cache, kernel, id, 3 + 2 * size_t(kWidths),
      [&] {
        const Q4KPanelRates r = measure(threads, limit, stream_bytes());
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

Q4KPanelRates cached_cold_rates(const BackendOptions& o, int dtype, const char** source) {
  const int threads = effective_hybrid_threads(o);
  if (dtype == FLYX_DT_GGML_Q4_K) return cached_kernel_rates(o, threads, "cold-q4k", measure_q4k_panel_rates, source);
  if (dtype == kColdBf16Rows) return cached_kernel_rates(o, threads, "cold-bf16", measure_cold_bf16_rates, source);
  // Both the MXFP4 kernel and the number of bytes it reads depend on the scale layout.
  const std::string kernel = dtype == FLYX_DT_GGML_MXFP4 ? "cold-mxfp4-e8m0" : "cold-" + std::to_string(dtype);
  return cached_kernel_rates(
      o, threads, kernel.c_str(),
      [dtype](int n, CpuIsa limit, size_t bytes) { return measure_cold_split_rates(dtype, n, limit, bytes); }, source);
}

Q4KPanelRates cached_dense_cpu_mlp_rates(const BackendOptions& o, const char** source) {
  return cached_kernel_rates(o, dense_cpu_mlp_threads(o), "dense-mlp", measure_dense_cpu_mlp_rates, source);
}

static_assert(kNvfp4RoundsMma == 0 && kNvfp4RoundsQ8 == 1, "nvfp4_decode_for's rounds (expert_path.cpp)");

// Whether every target MoE block's routed experts are held as bfloat16 rows (loader/layout.h expert_blocks: BF16 and
// other float files, block types the kernels take no packed form of, any but NVFP4 with blocks=bf16) and the CPU takes
// their layers: cpu_gated_act's activations, no latent experts.  resolve_nvfp4_decode gives such a file
// moe_situ=exact, the activation the CPU's rounds compute bit for bit (Gate 4).
static bool bf16_expert_file(const flyx_model_desc& d, bool packed_blocks) {
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  const std::vector<char> draft_moe = draft_moe_blocks(d);
  bool any = false;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE || draft_moe[size_t(i)]) continue;
    const auto& f = d.blocks[i].moe;
    if (!cpu_gated_act(f) || f.latent > 0) return false;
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
         (o->moe_situ_given ? " (given)" : "");
}

}  // namespace flyx::cuda
