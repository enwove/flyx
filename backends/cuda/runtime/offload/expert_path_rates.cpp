// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The machine's rates for the expert path's choice, measured on the device and the CPU (expert_path.h), and the
// options' resolution.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <sstream>
#include <system_error>
#include <thread>
#include <vector>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/cpu_gate_up.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/offload_plan.h"
#include "backends/cuda/runtime/row_pool.h"
#include "core/interfaces/atomic_file.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace flyx::cuda {
cudaError_t ddr_mapped_read(const void* mapped, size_t bytes, unsigned* check, int sms, cudaStream_t st);
cudaError_t ddr_handoff_visit(uint32_t* mapped_ticket, const uint32_t* mapped_published, const uint32_t* mapped_abort,
                              uint32_t* mapped_timed_out, uint32_t generation, uint64_t deadline_ns, cudaStream_t st);
namespace {
constexpr size_t kLinkBytes = size_t(64) << 20;    // pinned copies: past any cache on the way
constexpr size_t kPlaneBytes = size_t(256) << 20;  // the CPU's reads: past a 96 MiB L3
constexpr int kHidden = 2304;                      // Inkling-2-Mini's experts' K (the rates hardly depend on it)
// One cold expert visit unit (~2.0 MB of NVFP4 weights: 1024 gate|up rows + 512 down rows at K = 2304, matching one
// cold expert per visit in 1-row plain rounds and four cold experts per visit in 4-row verify rounds).
constexpr size_t kVisitGuRows = 1024;
constexpr size_t kVisitDownRows = 512;
// Hard GPU wait deadline per visit (5 s): prevents an orphaned wait from hanging the stream if the host cannot reply.
constexpr uint64_t kVisitWaitDeadlineNs = 5'000'000'000ull;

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
  cudaEvent_t ev = nullptr;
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
    if (ev) cudaEventDestroy(ev);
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

struct StopJoinGuard {
  std::atomic<bool>& stop;
  std::vector<std::thread>& workers;
  ~StopJoinGuard() {
    stop.store(true, std::memory_order_release);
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
    } else if (r.note(cudaHostAlloc(&r.host, kLinkBytes, cudaHostAllocDefault)) &&
               r.note(cudaMalloc(&r.device, kLinkBytes)) &&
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

// The CPU path's NVFP4 dot (its kernels as ColdMatrix::resolve picks them: with expert_cpu_kernels ggml's Q8_0 inputs
// and integer dot, or the GPU's q8 order with expert_cpu_order=gpu — directly from planes under expert_cpu_planes —
// else the generic float kernel) over NVFP4 rows of the plane, one input row.
double measure_cpu_path(const uint8_t* plane, int threads, CpuIsa isa, bool fast, bool gpu_order, bool planes) {
  const int dt = FLYX_DT_GGML_NVFP4;
  if (fast && gpu_order && planes) {
    PlaneExpertKernel shared = nullptr;
    const PlaneQuantDot dot = cold_gpu_q8_plane_kernel(dt, kHidden, isa, &shared);
    if (!dot || !shared) return 0;
    const size_t p_row = kHidden / 2, s_row = kHidden / 16, row = p_row + s_row, rows = kPlaneBytes / row;
    const uint8_t* payload = plane;
    const uint8_t* scales = plane + rows * p_row;
    const std::vector<float> x32(kHidden, 1.f);
    std::vector<ColdQ8> x8(kHidden / 32);
    prepare_cold_q8(x32.data(), x8.data(), kHidden, isa);
    const int slot = 0;
    ActRows x{&slot, 1, 1, kHidden, dt, x32.data(), x8.data(), 1.f, nullptr, nullptr};
    std::atomic<float> sink{0};
    const double s = best_pass(threads, rows, [&](size_t first, size_t last) {
      float buf[64], sum = 0;
      for (size_t r = first; r < last; r += 64) {
        const size_t stop = std::min(r + 64, last);
        shared(payload, p_row, scales, s_row, int(r), int(stop), x, buf, 64);
        for (size_t i = 0; i < stop - r; ++i) sum += buf[i];
      }
      sink.store(sum, std::memory_order_relaxed);
    });
    return s > 0 ? double(rows * row) / s / 1e9 : 0;
  }
  const size_t row = size_t(kHidden) / size_t(flyx_block_values(dt)) * size_t(flyx_block_bytes(dt));
  const size_t rows = kPlaneBytes / row;
  const QuantDot quant = !fast        ? nullptr
                         : gpu_order ? cold_gpu_q8_kernel(dt, kHidden, isa)
                                     : cold_ggml_kernel(dt, kHidden, isa);
  const FloatDot floats = quant ? nullptr : cold_float_kernel(dt, kHidden, isa);
  if (!quant && !floats) return 0;
  const std::vector<float> x32(kHidden, 1.f);
  std::vector<ColdQ8> x8(kHidden / 32);
  if (fast && gpu_order)
    prepare_cold_q8(x32.data(), x8.data(), kHidden, isa);
  else if (quant)
    quantize_ggml_q8_0(x32.data(), x8.data(), kHidden, isa);
  std::atomic<float> sink{0};
  const double s = best_pass(threads, rows, [&](size_t first, size_t last) {
    float sum = 0;
    for (size_t r = first; r < last; ++r)
      sum += quant ? quant(plane + r * row, x8.data(), kHidden) : floats(plane + r * row, x32.data(), kHidden);
    sink.store(sum, std::memory_order_relaxed);
  });
  return s > 0 ? double(rows * row) / s / 1e9 : 0;
}

// Visit-level CPU path throughput (GB/s) at `round_rows` (1 or 4): measures either the GPU<->Host ticketed handoff
// (including WDDM stream query flush) or the synchronous host-wait visit loop, activation quantization, and pool
// dispatch (ColdPool or RowPool) for gate|up and down over fresh DRAM rows of `plane`.  `*cursor` advances
// monotonically through the 256 MiB plane across passes and calls so large L3 caches cannot inflate 1-row visits.
template <class DispatchFn>
double measure_cpu_visit(const uint8_t* plane, DispatchFn&& dispatch_range, CpuIsa isa, bool fast, bool gpu_order,
                         bool planes, bool use_ticket_handoff, int round_rows, size_t* cursor) {
  int device = 0;
  cudaDeviceProp prop{};
  const cudaError_t dev_err = cudaGetDevice(&device);
  if (dev_err != cudaSuccess) {
    throw_if_cuda_fatal(dev_err, "expert path visit probe");
    cudaGetLastError();
    return 0;
  }
  const cudaError_t prop_err = cudaGetDeviceProperties(&prop, device);
  if (prop_err != cudaSuccess || (use_ticket_handoff && !prop.canMapHostMemory)) {
    throw_if_cuda_fatal(prop_err, "expert path visit probe");
    cudaGetLastError();
    return 0;
  }
  const int dt = FLYX_DT_GGML_NVFP4;
  const bool use_planes = fast && gpu_order && planes;
  PlaneExpertKernel shared = nullptr;
  QuantDot quant = nullptr;
  FloatDot floats = nullptr;
  size_t p_row = 0, s_row = 0, row = 0;
  if (use_planes) {
    const PlaneQuantDot dot = cold_gpu_q8_plane_kernel(dt, kHidden, isa, &shared);
    if (!dot || !shared) return 0;
    p_row = kHidden / 2;
    s_row = kHidden / 16;
    row = p_row + s_row;
  } else {
    row = size_t(kHidden) / size_t(flyx_block_values(dt)) * size_t(flyx_block_bytes(dt));
    quant = !fast ? nullptr : gpu_order ? cold_gpu_q8_kernel(dt, kHidden, isa) : cold_ggml_kernel(dt, kHidden, isa);
    floats = quant ? nullptr : cold_float_kernel(dt, kHidden, isa);
    if (!quant && !floats) return 0;
  }
  const size_t total_rows = kPlaneBytes / row;
  const size_t gu_rows = size_t(round_rows) * kVisitGuRows;
  const size_t down_rows = size_t(round_rows) * kVisitDownRows;
  const size_t visit_rows = gu_rows + down_rows;
  if (visit_rows > total_rows) return 0;
  const size_t visit_bytes = visit_rows * row;
  const uint8_t* payload = plane;
  const uint8_t* scales = plane + total_rows * p_row;
  const std::vector<float> x32(kHidden, 1.f);
  std::vector<ColdQ8> x8(kHidden / 32);
  const bool use_gpu_q8 = use_planes || (fast && gpu_order);
  if (use_gpu_q8)
    prepare_cold_q8(x32.data(), x8.data(), kHidden, isa);
  else if (quant)
    quantize_ggml_q8_0(x32.data(), x8.data(), kHidden, isa);
  const int slot = 0;
  ActRows x{&slot, 1, 1, kHidden, dt, x32.data(), x8.data(), 1.f, nullptr, nullptr};

  std::vector<double> rates;
  rates.reserve(3);
  cudaError_t fatal = cudaSuccess;
  {
    ScopedProbeCuda r;
    const int warmup = round_rows == 1 ? 4 : 2;
    const int timed = round_rows == 1 ? 32 : 12;
    const uint32_t total = uint32_t(warmup + timed);
    std::atomic<float> sink{0};
    size_t pos = cursor ? (*cursor % total_rows) : 0;

    auto run_visit_body = [&] {
      for (int rr = 0; rr < round_rows; ++rr) {
        if (use_gpu_q8)
          prepare_cold_q8(x32.data(), x8.data(), kHidden, isa);
        else if (quant)
          quantize_ggml_q8_0(x32.data(), x8.data(), kHidden, isa);
      }
      for (size_t phase_rows : {gu_rows, down_rows}) {
        if (pos + phase_rows > total_rows) pos = 0;
        const size_t base = pos;
        pos += phase_rows;
        dispatch_range(phase_rows, [&](size_t off_begin, size_t off_end) {
          const size_t first = base + off_begin;
          const size_t stop = base + off_end;
          float sum = 0;
          if (use_planes) {
            float buf[64];
            for (size_t r0 = first; r0 < stop; r0 += 64) {
              const size_t r1 = std::min(r0 + 64, stop);
              shared(payload, p_row, scales, s_row, int(r0), int(r1), x, buf, 64);
              for (size_t i = 0; i < r1 - r0; ++i) sum += buf[i];
            }
          } else {
            for (size_t rr_i = first; rr_i < stop; ++rr_i)
              sum += quant ? quant(plane + rr_i * row, x8.data(), kHidden)
                           : floats(plane + rr_i * row, x32.data(), kHidden);
          }
          sink.store(sum, std::memory_order_relaxed);
        });
      }
    };

    if (use_ticket_handoff) {
      void* dev_words = nullptr;
      if (r.note(cudaHostAlloc(&r.host, 256, cudaHostAllocMapped)) &&
          r.note(cudaHostGetDevicePointer(&dev_words, r.host, 0)) &&
          r.note(cudaStreamCreateWithFlags(&r.st, cudaStreamNonBlocking)) && r.note(cudaEventCreate(&r.t0)) &&
          r.note(cudaEventCreate(&r.t1))) {
        auto* words = static_cast<uint32_t*>(r.host);
        auto* dwords = static_cast<uint32_t*>(dev_words);
        uint32_t* host_ticket = words;
        uint32_t* host_pub = words + 16;        // separate cache line
        uint32_t* host_abort = words + 32;      // separate cache line
        uint32_t* host_timed_out = words + 48;  // separate cache line
        uint32_t* dev_ticket = dwords;
        uint32_t* dev_pub = dwords + 16;
        uint32_t* dev_abort = dwords + 32;
        uint32_t* dev_timed_out = dwords + 48;

        for (int pass = 0; pass < 3; ++pass) {
          *host_ticket = 0;
          *host_pub = 0;
          *host_abort = 0;
          *host_timed_out = 0;
          std::atomic<bool> abort{false};
          std::atomic<bool> driver_failed{false};
          std::exception_ptr driver_err;
          auto cancel_wait = [&] {
            abort.store(true, std::memory_order_release);
            std::atomic_ref<uint32_t>(*host_abort).store(1u, std::memory_order_release);
            std::atomic_ref<uint32_t>(*host_pub).store(total, std::memory_order_release);
          };
          struct DriverGuard {
            std::atomic<bool>& abort;
            uint32_t* host_abort;
            uint32_t* host_pub;
            uint32_t total;
            cudaStream_t st;
            std::thread driver;
            void cancel() {
              abort.store(true, std::memory_order_release);
              std::atomic_ref<uint32_t>(*host_abort).store(1u, std::memory_order_release);
              std::atomic_ref<uint32_t>(*host_pub).store(total, std::memory_order_release);
            }
            ~DriverGuard() {
              cancel();
              if (st) (void)cudaStreamSynchronize(st);
              if (driver.joinable()) driver.join();
            }
          } guard{abort, host_abort, host_pub, total, r.st, {}};
          guard.driver = std::thread([&] {
            try {
              const std::atomic_ref<uint32_t> obs(*host_ticket);
              std::atomic_ref<uint32_t> pub(*host_pub);
              for (uint32_t g = 1; g <= total; ++g) {
                while (int32_t(obs.load(std::memory_order_acquire) - g) < 0) {
                  if (abort.load(std::memory_order_relaxed)) {
                    pub.store(total, std::memory_order_release);
                    return;
                  }
#if defined(_M_X64) || defined(__x86_64__)
                  _mm_pause();
#else
                  std::this_thread::yield();
#endif
                }
                invoke_probe_worker_hook(2, 0);
                run_visit_body();
                pub.store(g, std::memory_order_release);
              }
            } catch (...) {
              driver_err = std::current_exception();
              driver_failed.store(true, std::memory_order_release);
              cancel_wait();
            }
          });

          bool ok = true;
          for (uint32_t g = 1; g <= total && ok; ++g) {
            if (driver_failed.load(std::memory_order_acquire)) {
              ok = false;
              break;
            }
            if (g == uint32_t(warmup + 1) && !r.note(cudaEventRecord(r.t0, r.st))) {
              ok = false;
              break;
            }
            if (!r.note(ddr_handoff_visit(dev_ticket, dev_pub, dev_abort, dev_timed_out, g, kVisitWaitDeadlineNs,
                                          r.st))) {
              ok = false;
              break;
            }
            const cudaError_t q = cudaStreamQuery(r.st);
            if (q != cudaSuccess && q != cudaErrorNotReady) {
              r.note(q);
              ok = false;
              break;
            }
          }
          if (driver_failed.load(std::memory_order_acquire)) ok = false;
          if (ok && !r.note(cudaEventRecord(r.t1, r.st))) ok = false;
          if (!ok) cancel_wait();
          if (ok && !r.note(cudaEventSynchronize(r.t1))) {
            ok = false;
            cancel_wait();
          }
          // Establish GPU stream completion before joining/resetting mailbox words or freeing mapped memory.
          if (!r.note(cudaStreamSynchronize(r.st))) ok = false;
          cancel_wait();
          guard.driver.join();
          if (driver_err) {
            rates.clear();
            if (r.fatal != cudaSuccess) break;
            std::rethrow_exception(driver_err);
          }
          if (std::atomic_ref<uint32_t>(*host_timed_out).load(std::memory_order_acquire) != 0) ok = false;
          float ms = 0;
          if (!ok || !r.note(cudaEventElapsedTime(&ms, r.t0, r.t1)) || !(ms > 0)) {
            // Stop the entire probe on the first failed pass so no subsequent pass runs after a stream or handoff
            // failure.
            rates.clear();
            break;
          }
          rates.push_back(double(timed) * double(visit_bytes) / (double(ms) * 1e-3) / 1e9);
        }
        if (cursor) *cursor = pos;
        r.drain();
      }
    } else {
      // Synchronous host-wait visit loop (when ticketed/mapped handoff or driver thread is disabled).
      if (r.note(cudaHostAlloc(&r.host, 256, cudaHostAllocDefault)) && r.note(cudaMalloc(&r.device, 256)) &&
          r.note(cudaStreamCreateWithFlags(&r.st, cudaStreamNonBlocking)) && r.note(cudaEventCreate(&r.t0)) &&
          r.note(cudaEventCreate(&r.t1)) && r.note(cudaEventCreate(&r.ev))) {
        std::memset(r.host, 0, 256);
        for (int pass = 0; pass < 3; ++pass) {
          bool ok = true;
          for (uint32_t g = 1; g <= total && ok; ++g) {
            if (g == uint32_t(warmup + 1) && !r.note(cudaEventRecord(r.t0, r.st))) {
              ok = false;
              break;
            }
            if (!r.note(cudaEventRecord(r.ev, r.st)) || !r.note(cudaEventSynchronize(r.ev))) {
              ok = false;
              break;
            }
            run_visit_body();
            if (!r.note(cudaMemcpyAsync(r.device, r.host, 256, cudaMemcpyHostToDevice, r.st))) {
              ok = false;
              break;
            }
          }
          if (ok && (!r.note(cudaEventRecord(r.t1, r.st)) || !r.note(cudaEventSynchronize(r.t1)))) ok = false;
          if (!r.note(cudaStreamSynchronize(r.st))) ok = false;
          float ms = 0;
          if (!ok || !r.note(cudaEventElapsedTime(&ms, r.t0, r.t1)) || !(ms > 0)) {
            rates.clear();
            break;
          }
          rates.push_back(double(timed) * double(visit_bytes) / (double(ms) * 1e-3) / 1e9);
        }
        if (cursor) *cursor = pos;
        r.drain();
      }
    }
    fatal = r.fatal;
  }
  throw_if_cuda_fatal(fatal, "expert path visit probe");
  if (rates.empty()) return 0;
  std::sort(rates.begin(), rates.end());
  return rates[rates.size() / 2];
}

// The hybrid's exact NVFP4 gate|up (cpu_gate_up) over the plane's rows (K / 2 code bytes, then the scales), one row:
// the vector rounds' order on float32 inputs (FLYX_DT_NVFP4), or the q8 rounds' on 8-bit ones (FLYX_DT_GGML_NVFP4).
double measure_exact(const uint8_t* plane, int threads, CpuIsa isa, int dtype) {
  const size_t row = kHidden / 2 + kHidden / 16, rows = kPlaneBytes / row;
  const std::vector<float> x(kHidden, 1.f), dx(kHidden / 32, 1.f / 127);
  const std::vector<int8_t> x8(kHidden, 127);
  std::vector<float> out(rows);
  CpuGateUpJob job;
  job.dtype = dtype;
  job.K = kHidden;
  job.payload = plane;
  job.scales = plane + rows * (kHidden / 2);
  job.xf = x.data();
  job.x = x8.data();
  job.dx = dx.data();
  job.rows = 1;
  job.out = out.data();
  job.ld_out = rows;
  const double s = best_pass(threads, rows, [&](size_t first, size_t last) {
    cpu_gate_up(job, int(first), int(last), isa);
  });
  return s > 0 ? double(rows * row) / s / 1e9 : 0;
}

// Measure solo GPU mapped-page read rate (`link_mapped`) and concurrent GPU mapped-read + hybrid CPU gate|up rates
// for both vec and q8 rounds over shared host DDR.
void measure_hybrid_concurrent(const uint8_t* plane, int threads, CpuIsa isa, double* link_mapped,
                               double* link_vec, double* exact_vec, double* link_q8, double* exact_q8) {
  *link_mapped = *link_vec = *exact_vec = *link_q8 = *exact_q8 = 0;
  int device = 0;
  cudaDeviceProp prop{};
  const cudaError_t dev_err = cudaGetDevice(&device);
  if (dev_err != cudaSuccess) {
    throw_if_cuda_fatal(dev_err, "expert path hybrid probe");
    cudaGetLastError();
    return;
  }
  const cudaError_t prop_err = cudaGetDeviceProperties(&prop, device);
  if (prop_err != cudaSuccess || !prop.canMapHostMemory || prop.multiProcessorCount <= 0) {
    throw_if_cuda_fatal(prop_err, "expert path hybrid probe");
    cudaGetLastError();
    return;
  }
  const int sms = prop.multiProcessorCount;
  cudaError_t fatal = cudaSuccess;
  {
    ScopedProbeCuda r;
    void* mapped = nullptr;
    if (r.note(cudaHostAlloc(&r.host, kLinkBytes, cudaHostAllocMapped)) &&
        r.note(cudaHostGetDevicePointer(&mapped, r.host, 0)) && r.note(cudaMalloc(&r.device, sizeof(unsigned))) &&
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
        for (int i = 0; i < 3 && r.fatal == cudaSuccess; ++i) *link_mapped = std::max(*link_mapped, gpu_scan(2));
      }

      // Concurrent GPU mapped read + hybrid CPU gate|up over shared host DDR.
      const size_t row = kHidden / 2 + kHidden / 16, rows = kPlaneBytes / row;
      const std::vector<float> x(kHidden, 1.f), dx(kHidden / 32, 1.f / 127);
      const std::vector<int8_t> x8(kHidden, 127);
      std::vector<float> out(rows);
      struct alignas(64) Progress {
        std::atomic<uint64_t> bytes{0};
      };
      auto measure_pair = [&](int dtype, double* out_link, double* out_exact) {
        if (!(*link_mapped > 0) || r.fatal != cudaSuccess) return;
        CpuGateUpJob job;
        job.dtype = dtype;
        job.K = kHidden;
        job.payload = plane;
        job.scales = plane + rows * (kHidden / 2);
        job.xf = x.data();
        job.x = x8.data();
        job.dx = dx.data();
        job.rows = 1;
        job.out = out.data();
        job.ld_out = rows;
        auto progress = std::make_unique<Progress[]>(size_t(threads));
        Progress* const prog = progress.get();
        std::atomic<bool> stop{false};
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::exception_ptr first_err;
        std::vector<std::thread> workers;
        workers.reserve(size_t(threads));
        constexpr size_t kChunkRows = 256;
        uint64_t b0 = 0, b1 = 0;
        double gl = 0, wall = 0;
        {
          StopJoinGuard guard{stop, workers};
          for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&job, &stop, &failed, &err_mu, &first_err, prog, rows, row, threads, isa, t] {
              try {
                const size_t lo = rows * size_t(t) / size_t(threads);
                const size_t hi = rows * size_t(t + 1) / size_t(threads);
                size_t pos = lo;
                uint64_t done = 0;
                invoke_probe_worker_hook(1, t);
                while (!stop.load(std::memory_order_relaxed)) {
                  const size_t stop_r = std::min(pos + kChunkRows, hi);
                  cpu_gate_up(job, int(pos), int(stop_r), isa);
                  done += uint64_t(stop_r - pos) * uint64_t(row);
                  prog[size_t(t)].bytes.store(done, std::memory_order_relaxed);
                  pos = stop_r < hi ? stop_r : lo;
                }
              } catch (...) {
                {
                  std::lock_guard lock(err_mu);
                  if (!first_err) first_err = std::current_exception();
                }
                failed.store(true, std::memory_order_release);
                stop.store(true, std::memory_order_release);
              }
            });
          }
          for (int t = 0; t < threads && !failed.load(std::memory_order_acquire); ++t) {
            while (!prog[size_t(t)].bytes.load(std::memory_order_relaxed) && !failed.load(std::memory_order_acquire))
              std::this_thread::yield();
          }
          if (!failed.load(std::memory_order_acquire)) {
            auto sum_bytes = [prog, threads] {
              uint64_t b = 0;
              for (int t = 0; t < threads; ++t) b += prog[size_t(t)].bytes.load(std::memory_order_relaxed);
              return b;
            };
            b0 = sum_bytes();
            const auto t_start = std::chrono::steady_clock::now();
            gl = gpu_scan(3);
            wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            b1 = sum_bytes();
          }
        }
        if (first_err) {
          if (r.fatal != cudaSuccess) return;
          std::rethrow_exception(first_err);
        }
        if (gl > 0 && wall > 0 && b1 > b0) {
          *out_link = gl;
          *out_exact = double(b1 - b0) / wall / 1e9;
        }
      };
      measure_pair(FLYX_DT_NVFP4, link_vec, exact_vec);
      measure_pair(FLYX_DT_GGML_NVFP4, link_q8, exact_q8);
      r.drain();
    }
    fatal = r.fatal;
  }
  throw_if_cuda_fatal(fatal, "expert path hybrid probe");
}

}  // namespace

int hybrid_pool_threads(const BackendOptions& o) {
  return std::clamp(cpu_static_threads(o.cpu_quota_milli) - 1, 1, HybridPool::kDefaultMaxThreads);
}

size_t row_pool_threads(const BackendOptions& o) {
  const size_t n = RowPool::default_threads();
  return o.cpu_quota_milli > 0 ? std::min(n, size_t(cpu_static_threads(o.cpu_quota_milli))) : n;
}

namespace {

int cpu_path_threads(const BackendOptions& o) {
  if (o.expert_threads > 0) {
    // Bound to the execution pool's own cap (ColdPool clamps to 64; RowPool clamps to hardware_concurrency).
    const int cap = o.expert_cpu_pool ? 64 : int(std::max(1u, std::thread::hardware_concurrency()));
    return std::clamp(o.expert_threads, 1, cap);
  }
  return o.expert_cpu_pool ? cpu_static_threads(o.cpu_quota_milli) : int(row_pool_threads(o));
}
int hybrid_threads(const BackendOptions& o) {
  return o.expert_hybrid_threads > 0 ? std::min(o.expert_hybrid_threads, 64) : hybrid_pool_threads(o);
}
CpuIsa hybrid_isa(const BackendOptions& o) {
  const CpuIsa widest = cpu_gate_up_isa();
  return o.expert_simd >= 512 ? widest : o.expert_simd >= 256 ? std::min(widest, CpuIsa::avx2) : CpuIsa::scalar;
}

void select_active_rates(const BackendOptions& o, PathRates* r) {
  const bool gpu = o.cpu_uses_gpu_order();
  r->cpu = gpu ? r->cpu_gpu : r->cpu_ggml;
  r->cpu_r1 = gpu ? r->cpu_gpu_r1 : r->cpu_ggml_r1;
  r->cpu_r4 = gpu ? r->cpu_gpu_r4 : r->cpu_ggml_r4;
  const int rounds = nvfp4_rounds_of(o.kernels);
  r->exact = rounds == kNvfp4RoundsQ8 ? r->exact_q8 : rounds == kNvfp4RoundsVec ? r->exact_vec : 0;
  r->hybrid_link = rounds == kNvfp4RoundsQ8   ? r->hybrid_link_q8
                   : rounds == kNvfp4RoundsVec ? r->hybrid_link_vec
                                               : 0;
  r->hybrid_exact = rounds == kNvfp4RoundsQ8   ? r->hybrid_exact_q8
                    : rounds == kNvfp4RoundsVec ? r->hybrid_exact_vec
                                                : 0;
}

bool effective_cpu_planes(const BackendOptions& o) {
  return o.expert_cpu_planes && o.keep_expert_archive && o.expert_cpu_kernels;
}

bool effective_ticket_handoff(const BackendOptions& o) {
  return o.expert_ticket && o.expert_mapped_output && o.expert_cpu_handoff && o.expert_cpu_driver &&
         !o.profile && o.keep_expert_archive && o.expert_adapt && o.gpu_experts > 0;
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
  return o.expert_cpu_pool ? cpu_static_threads(o.cpu_quota_milli) : int(row_pool_threads(o));
}

// Stable v3 identity format for plan calibrations (core/plan/chooser.h), unchanged by rates cache schema bumps
// or the execution pool's thread clamp on explicit expert_threads > 64.
std::string path_machine_v3(const BackendOptions& o) {
  std::string s = path_machine_prefix(o);
  if (s.empty()) return s;
  char part[128];
  std::snprintf(part, sizeof(part), "|%d|%d|%d|%d|%d", legacy_cpu_threads(o), hybrid_threads(o), o.expert_simd,
                int(o.expert_cpu_kernels), int(hybrid_isa(o)));
  if (o.expert_cpu_planes) s += "|planes";
  return s + part;
}

// What the v4 rates cache depends on: hardware/driver prefix, thread counts, ISA limits, and execution-mode flags
// that change visit throughput.
std::string path_rates_machine(const BackendOptions& o) {
  std::string s = path_machine_prefix(o);
  if (s.empty()) return s;
  char part[128];
  // Every choice's rates are measured together, so the order and the rounds pick among them and stay out of the key.
  std::snprintf(part, sizeof(part), "|%d|%d|%d|%d|%d|%d|%d|%d", cpu_path_threads(o), hybrid_threads(o), o.expert_simd,
                int(o.expert_cpu_kernels), int(hybrid_isa(o)), int(o.expert_cpu_pool),
                o.expert_cpu_pool ? std::max(0, o.expert_cpu_spin_us) : 0, int(effective_ticket_handoff(o)));
  if (effective_cpu_planes(o)) s += "|planes";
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

bool rates_complete_for(const PathRates& r, std::optional<bool> can_map, bool use_ticket_handoff) {
  if (!can_map.has_value()) return false;
  const bool visit_expected = !use_ticket_handoff || *can_map;
  const bool hybrid_expected = *can_map;
  return r.link > 0 && r.cpu_ggml > 0 && r.cpu_gpu > 0 && r.exact_vec > 0 && r.exact_q8 > 0 &&
         (!visit_expected ||
          (r.cpu_ggml_r1 > 0 && r.cpu_ggml_r4 > 0 && r.cpu_gpu_r1 > 0 && r.cpu_gpu_r4 > 0)) &&
         (!hybrid_expected || (r.link_mapped > 0 && r.hybrid_link_vec > 0 && r.hybrid_exact_vec > 0 &&
                               r.hybrid_link_q8 > 0 && r.hybrid_exact_q8 > 0));
}

PathRates measure_rates(const BackendOptions& o, bool* complete, std::optional<bool> known_can_map = std::nullopt) {
  if (complete) *complete = false;
  PathRates r;
  r.link = measure_link();
  r.cpu_threads = cpu_path_threads(o);
  r.hybrid_threads = hybrid_threads(o);
  const std::optional<bool> can_map = known_can_map.has_value() ? known_can_map : query_can_map_host_memory();
  const bool use_planes = effective_cpu_planes(o);
  const bool use_ticket_handoff = effective_ticket_handoff(o);
  std::vector<uint8_t> plane;
  try {
    plane.resize(kPlaneBytes);
  } catch (const std::bad_alloc&) {
    select_active_rates(o, &r);
    return r;
  }
  std::mt19937_64 rng(2026);
  for (size_t i = 0; i + 8 <= plane.size(); i += 8) {
    const uint64_t v = rng();
    std::memcpy(plane.data() + i, &v, 8);
  }
  // Every choice's CPU-side rate (a chooser compares them from one probe); cpu and exact: the options' own.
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
  safe_probe([&] {
    r.cpu_ggml = measure_cpu_path(plane.data(), r.cpu_threads, isa, o.expert_cpu_kernels, false, false);
    r.cpu_gpu = o.expert_cpu_kernels
                    ? measure_cpu_path(plane.data(), r.cpu_threads, isa, true, true, use_planes)
                    : r.cpu_ggml;
  });
  safe_probe([&] {
    r.exact_vec = measure_exact(plane.data(), r.hybrid_threads, hybrid_isa(o), FLYX_DT_NVFP4);
    r.exact_q8 = measure_exact(plane.data(), r.hybrid_threads, hybrid_isa(o), FLYX_DT_GGML_NVFP4);
  });
  safe_probe([&] {
    size_t cursor = 0;
    auto run_visits = [&](auto&& dispatch_range) {
      r.cpu_ggml_r1 = measure_cpu_visit(plane.data(), dispatch_range, isa, o.expert_cpu_kernels, false, false,
                                        use_ticket_handoff, 1, &cursor);
      r.cpu_ggml_r4 = measure_cpu_visit(plane.data(), dispatch_range, isa, o.expert_cpu_kernels, false, false,
                                        use_ticket_handoff, kPathProbeWideRows, &cursor);
      if (o.expert_cpu_kernels) {
        r.cpu_gpu_r1 = measure_cpu_visit(plane.data(), dispatch_range, isa, true, true, use_planes,
                                         use_ticket_handoff, 1, &cursor);
        r.cpu_gpu_r4 = measure_cpu_visit(plane.data(), dispatch_range, isa, true, true, use_planes,
                                         use_ticket_handoff, kPathProbeWideRows, &cursor);
      } else {
        r.cpu_gpu_r1 = r.cpu_ggml_r1;
        r.cpu_gpu_r4 = r.cpu_ggml_r4;
      }
    };
    if (o.expert_cpu_pool) {
      ColdPool pool(r.cpu_threads, std::max(0, o.expert_cpu_spin_us));
      constexpr size_t kTaskRows = 64;
      run_visits([&](size_t phase_rows, auto&& body) {
        const int tasks = int((phase_rows + kTaskRows - 1) / kTaskRows);
        pool.run(tasks, [&](int t) {
          const size_t first = size_t(t) * kTaskRows;
          const size_t stop = std::min(first + kTaskRows, phase_rows);
          body(first, stop);
        });
      });
    } else {
      RowPool pool(size_t(r.cpu_threads), /*spin=*/true);
      run_visits([&](size_t phase_rows, auto&& body) {
        pool.run(phase_rows, [&](size_t first, size_t stop) { body(first, stop); });
      });
    }
  });
  safe_probe([&] {
    measure_hybrid_concurrent(plane.data(), r.hybrid_threads, hybrid_isa(o), &r.link_mapped, &r.hybrid_link_vec,
                              &r.hybrid_exact_vec, &r.hybrid_link_q8, &r.hybrid_exact_q8);
  });
  if (complete) *complete = rates_complete_for(r, can_map, use_ticket_handoff);
  select_active_rates(o, &r);
  return r;
}
std::mutex g_rates_override_mu;
std::optional<PathRates> g_rates_override;
std::mutex g_commit_headroom_override_mu;
bool g_commit_headroom_override_set = false;
std::optional<uint64_t> g_commit_headroom_override;
}  // namespace

void expert_path_rates_override_for_test(const PathRates* rates) {
  std::lock_guard lock(g_rates_override_mu);
  if (rates)
    g_rates_override = *rates;
  else
    g_rates_override.reset();
}

void expert_path_commit_headroom_override_for_test(const std::optional<uint64_t>* headroom) {
  std::lock_guard lock(g_commit_headroom_override_mu);
  if (headroom) {
    g_commit_headroom_override_set = true;
    g_commit_headroom_override = *headroom;
  } else {
    g_commit_headroom_override_set = false;
    g_commit_headroom_override.reset();
  }
}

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

uint64_t expert_path_rates_key_for_test(const BackendOptions& o) {
  const std::string machine = path_rates_machine(o);
  return machine.empty() ? 0 : expert_path_key(machine);
}

bool expert_path_ticket_eligible(const flyx_model_desc& d, const BackendOptions& o, int round_rows) {
  if (!effective_ticket_handoff(o)) return false;
  const int rows = std::max(1, round_rows);
  if (rows > 16) return false;  // ColdShape::chunk (hybrid_moe.cpp:384)
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  // Mirror offload_plan.cpp placement_blocks + hybrid_moe.cpp direct/ticketed/deferred gates:
  // ticketed handoff requires at least one cold MoE block with a partial-hot placement (0 < hot < n_experts)
  // and rows * top_k <= 128.
  std::map<std::pair<int, int>, size_t> group_layers;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    if (f.n_experts <= 0 || f.top_k <= 0 || o.gpu_experts >= f.n_experts) continue;
    ++group_layers[{f.n_experts, f.top_k}];
  }
  for (const auto& [shape, layers] : group_layers) {
    const auto [experts, top_k] = shape;
    if (rows * top_k > 128) continue;
    const int cold = experts - o.gpu_experts;
    if (cold <= 0) continue;
    // Under CPU-path consolidation (offload_plan.cpp:439-446), top_k >= 2 keeps hot >= 1 on every cold layer;
    // top_k == 1 packs whole layers all-cold and leaves a partial-hot layer only when (layers * cold) % experts != 0.
    if (top_k >= 2) return true;
    if ((layers * size_t(cold)) % size_t(experts) != 0) return true;
  }
  return false;
}

bool cpu_path_bit_identical(const flyx_model_desc& d, const BackendOptions& bo) {
  if (nvfp4_rounds_of(bo.kernels) != kNvfp4RoundsQ8 || bo.kernels.moe_situ != kSituExact ||
      !bo.expert_cpu_gpu_order || !bo.expert_cpu_kernels || !bo.keep_expert_archive)
    return false;
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  const CpuIsa isa = cpu_isa_limit(bo.expert_simd);
  bool any_nvfp4 = false;
  auto projection_ok = [&](int w) -> bool {
    if (w < 0 || w >= d.n_weights || !d.weights[w].t) return false;
    const flyx_weight& wt = d.weights[w];
    const flyx_tensor_view& t = *wt.t;
    if (t.ndim != 3 || t.shape[0] <= 0 || t.shape[1] <= 0 || t.shape[2] <= 0 || t.shape[2] > INT_MAX ||
        t.shape[0] > INT_MAX / t.shape[1] || wt.scale)
      return false;
    const int cols = int(t.shape[2]);
    // Mirror expert_layout() + ColdMatrix + ColdMatrix::resolve() + WeightLoader::expert_mat():
    // 1) GGUF NVFP4 always loads as ExpertLayout::nvfp4 (even under blocks=bf16) and runs GPU-order q8 on both paths.
    if (t.dtype == FLYX_DT_GGML_NVFP4) {
      if (cols % 64 != 0 || size_t(cols) / 64 * 36 > kLoadSlotBytes - 16) return false;
      any_nvfp4 = true;
      return cold_gpu_q8_kernel(t.dtype, cols, isa) != nullptr;
    }
    // 2) GGUF Q8_0 loads as ExpertLayout::ggml_blocks only with packed_blocks (not blocks=bf16) and enters GPU-order
    //    q8 only when activations are FLYX_ACT_Q8 (not --activations exact); otherwise CPU falls back to float/bf16
    //    dots whose reduction order differs from the GPU kernels.
    if (t.dtype == FLYX_DT_GGML_Q8_0) {
      if (!bo.packed_blocks || wt.activations != FLYX_ACT_Q8) return false;
      const BlockLayout lo = blocks_layout(t.dtype);
      if (!lo.values || cols % lo.values != 0) return false;
      const size_t blocks = size_t(cols) / size_t(lo.values);
      if (size_mul(blocks, lo.stride + lo.scales * sizeof(uint16_t)) > kLoadSlotBytes - 16) return false;
      return cold_gpu_q8_kernel(t.dtype, cols, isa) != nullptr;
    }
    return false;
  };
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    for (int w : {f.separate_gate_up ? f.gate : f.gate_up, f.separate_gate_up ? f.up : -1, f.down}) {
      if (w < 0) continue;
      if (!projection_ok(w)) return false;
    }
  }
  return any_nvfp4;
}

PathRates expert_path_rates(const BackendOptions& o, const char** source) {
  {
    std::lock_guard lock(g_rates_override_mu);
    if (g_rates_override) {
      if (source) *source = "override";
      PathRates out = *g_rates_override;
      select_active_rates(o, &out);
      return out;
    }
  }
  static std::mutex mu;
  static std::vector<std::pair<uint64_t, PathRates>> kept;
  const std::string machine = path_rates_machine(o);
  if (machine.empty()) {
    bool complete = false;
    PathRates r = measure_rates(o, &complete);
    if (source) *source = "measured";
    select_active_rates(o, &r);
    return r;
  }
  const uint64_t key = expert_path_key(machine);
  std::lock_guard lock(mu);
  for (const auto& [k, r] : kept)
    if (k == key) {
      if (source) *source = "kept";
      PathRates out = r;
      select_active_rates(o, &out);
      return out;
    }
  PathRates r;
  const std::optional<bool> can_map = query_can_map_host_memory();
  const bool use_ticket_handoff = effective_ticket_handoff(o);
  const auto folder = expert_path_folder(o.expert_path_cache);
  const auto file = folder.empty() ? folder : expert_path_file(folder, key);
  bool cached = false;
  if (!file.empty()) {
    if (const auto text = interfaces::read_small_file(file, 64u << 10))
      cached = decode_path_rates(*text, key, &r) && rates_complete_for(r, can_map, use_ticket_handoff);
  }
  bool complete = cached;
  if (!cached) {
    r = measure_rates(o, &complete, can_map);
    if (!file.empty() && complete) {
      const std::string encoded = encode_path_rates(key, r);
      if (!encoded.empty()) (void)interfaces::write_file_atomic(file, encoded);
    }
  }
  if (source) *source = cached ? "cached" : "measured";
  if (complete) kept.emplace_back(key, r);
  select_active_rates(o, &r);
  return r;
}

uint64_t expert_path_machine_key(const BackendOptions& o) {
  return expert_path_machine_id_from_string(path_machine_v3(o));
}

ExpertChoice expert_choice_of(const BackendOptions& o) {
  ExpertChoice c;
  const auto path = ExpertPath(std::clamp(o.expert_path, 0, 3));
  c.path = path != ExpertPath::automatic ? path : o.expert_direct ? (o.expert_hybrid ? ExpertPath::hybrid : ExpertPath::mapped)
                                                                  : ExpertPath::cpu;
  c.rounds = o.kernels.moe_nvfp4_rounds;
  c.cpu_gpu_order = o.expert_cpu_gpu_order;
  c.exact_situ = o.kernels.moe_situ == kSituExact;
  return c;
}

void apply_expert_choice(const ExpertChoice& c, BackendOptions* o) {
  o->expert_path = int(c.path);
  o->kernels.moe_nvfp4_rounds = std::clamp(c.rounds, 0, 2);
  o->expert_cpu_gpu_order = c.cpu_gpu_order;
  o->kernels.moe_situ = c.exact_situ ? kSituExact : kSituFast;
  o->nvfp4_rounds_given = o->moe_situ_given = o->expert_cpu_order_given = true;  // pinned, as its options pin it
}

static_assert(kNvfp4RoundsMma == 0 && kNvfp4RoundsQ8 == 2, "nvfp4_decode_for's rounds (expert_path.cpp)");

void resolve_nvfp4_decode(const flyx_model_desc& d, BackendOptions* o, std::string* why) {
  if (why) why->clear();
  // moe_vec (FLYX_MOE_VEC) names the vector rounds as moe_nvfp4_rounds=vec does.
  const bool rounds_given = o->nvfp4_rounds_given || o->kernels.moe_vec;
  const bool file = nvfp4_expert_file(d);
  if (!o->moe_pairs_f16_given) o->kernels.moe_pairs_f16 = file;
  if (rounds_given && o->moe_situ_given && o->expert_cpu_order_given) return;
  const Nvfp4Decode c = nvfp4_decode_for(file, rounds_given ? nvfp4_rounds_of(o->kernels) : -1,
                                         o->moe_situ_given ? int(o->kernels.moe_situ == kSituExact) : -1,
                                         o->expert_cpu_order_given ? int(o->expert_cpu_gpu_order) : -1);
  if (!o->kernels.moe_vec) o->kernels.moe_nvfp4_rounds = c.rounds;
  o->kernels.moe_situ = c.exact_situ ? kSituExact : kSituFast;
  o->expert_cpu_gpu_order = c.cpu_gpu_order;
  if (!why || !file) return;
  const char* rounds[] = {"mma", "vec", "q8"};
  const bool q8x = c.rounds == kNvfp4RoundsQ8 && c.exact_situ && o->cpu_uses_gpu_order() &&
                   nvfp4_expert_file(d, o->packed_blocks);
  *why = std::string(q8x ? "q8x" : "not q8x") +
         " (auto, NVFP4 expert file): moe_nvfp4_rounds=" + rounds[std::clamp(c.rounds, 0, 2)] +
         (rounds_given ? " (given)" : "") + ", moe_situ=" + (c.exact_situ ? "exact" : "fast") +
         (o->moe_situ_given ? " (given)" : "") + ", expert_cpu_order=" + (c.cpu_gpu_order ? "gpu" : "ggml") +
         (o->expert_cpu_order_given ? " (given)" : "") + (o->expert_cpu_kernels ? "" : ", expert_cpu_kernels=0");
}

namespace {
// The commit this process may still charge (Windows: the commit limit less the commit charge, GlobalMemoryStatusEx's
// ullAvailPageFile); nullopt elsewhere, where device memory is not charged to host commit.
std::optional<uint64_t> commit_headroom() {
#ifdef _WIN32
  MEMORYSTATUSEX s{};
  s.dwLength = sizeof(s);
  if (GlobalMemoryStatusEx(&s)) return uint64_t(s.ullAvailPageFile);
#endif
  return std::nullopt;
}

std::optional<uint64_t> test_or_live_commit_headroom() {
  {
    std::lock_guard lock(g_commit_headroom_override_mu);
    if (g_commit_headroom_override_set) return g_commit_headroom_override;
  }
  return commit_headroom();
}
}  // namespace

bool check_cpu_path_host_commit(const BackendOptions& o, uint64_t bytes, uint64_t device_vram, std::string* why) {
  if (why) why->clear();
  if (o.host_room && !cpu_path_fits_host(bytes, o.host_room)) {
    if (why) {
      const char* what =
          o.expert_cpu_planes && o.keep_expert_archive && o.expert_cpu_gpu_order && o.expert_cpu_kernels
              ? "the cold experts' planes"
              : !o.keep_expert_archive ? "the CPU's copy of the cold experts"
                                       : "the cold experts' planes and the CPU's copy of them";
      char msg[256];
      std::snprintf(msg, sizeof(msg), "its host memory (%.2f GiB: %s) is past %.0f%% of the host room (%.2f GiB)",
                    double(bytes) / (1 << 30), what, 100 * kCpuPathHostShare, double(o.host_room) / (1 << 30));
      *why = msg;
    }
    return false;
  }
  const std::optional<uint64_t> commit = test_or_live_commit_headroom();
  if (commit.has_value()) {
    // Where device memory is charged to host commit (Windows), the VRAM the load may take: the caller's hypothetical
    // free_vram during estimate_load, else live free VRAM.
    uint64_t device_need = device_vram;
    if (!device_need) {
      size_t device_free = 0, device_total = 0;
      if (gpu_memory(&device_free, &device_total)) device_need = uint64_t(device_free);
      cudaGetLastError();
    }
    const bool exhausted = *commit == 0 && (bytes > 0 || device_need > 0);
    if (exhausted || !cpu_path_fits_commit(bytes, device_need, *commit)) {
      if (why) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "its host memory (%.2f GiB) and the device memory the load may take (%.2f GiB, charged to "
                      "commit here) are past %.0f%% of the commit headroom (%.2f GiB)",
                      double(bytes) / (1 << 30), double(device_need) / (1 << 30), 100 * kCpuPathHostShare,
                      double(*commit) / (1 << 30));
        *why = msg;
      }
      return false;
    }
  }
  return true;
}

void resolve_expert_path(const flyx_model_desc& d, BackendOptions* o, std::string* why, size_t held_pinned,
                         uint64_t device_vram) {
  o->expert_cpu_refused = false;
  o->expert_cpu_refusal.clear();
  auto path = ExpertPath(std::clamp(o->expert_path, 0, 3));
  char reason[640] = "the option";
  if (path == ExpertPath::automatic) {
    // The older options decide where given, and auto leaves everything else as it was: a model whose offload is not
    // mostly NVFP4 experts (Q2 and IQ GGUFs keep the mapped path), none past the cap, no mapped pages here.
    if (o->expert_direct_given || o->expert_hybrid_given || !nvfp4_expert_offload(d, o->gpu_experts) ||
        !o->expert_direct || !expert_pages_supported()) {
      if (why) why->clear();
      return;
    }
    // Gate 4: a drafter's width may change expert_path=auto only among bit-identical implementations (q8x on an
    // all-NVFP4/Q8_0 expert file with GPU-order CPU kernels enabled and prompt archive retained).  When the CPU path
    // uses placement-dependent arithmetic, price at the plain 1-row shape so enabling a drafter cannot switch
    // arithmetic contracts on the same split.
    const bool drafter_free = cpu_path_bit_identical(d, *o);
    const int round_rows = drafter_free ? std::max(1, o->round_rows) : 1;
    BackendOptions probe_o = *o;
    if (!expert_path_ticket_eligible(d, *o, round_rows)) probe_o.expert_ticket = false;
    const char* source = "";
    PathRates r = expert_path_rates(probe_o, &source);
    select_active_rates(*o, &r);
    const double gu_share = nvfp4_expert_gu_share(d, o->gpu_experts, o->packed_blocks, nvfp4_rounds_of(o->kernels));
    path = choose_expert_path(r, round_rows, true, gu_share);
    o->expert_path_chosen = true;
    double mapped, hybrid, cpu;
    expert_path_times(r, round_rows, &mapped, &hybrid, &cpu, gu_share);
    int n = std::snprintf(
        reason, sizeof(reason),
        "auto (%d-row rounds%s, %s rates): link %.1f GB/s (mapped %.1f), CPU %.1f GB/s (visit %.1f at 1r / %.1f at "
        "%dr) on %d threads, hybrid %.1f + %.1f GB/s on %d; predicted cold reads mapped %.1f, hybrid %.1f, cpu %.1f GB/s",
        round_rows, (!drafter_free && o->round_rows > 1) ? " [pinned to plain: CPU path not bit-identical]" : "", source,
        r.link,
        r.link_mapped > 0 ? r.link_mapped : r.link, r.cpu, r.cpu_r1, r.cpu_r4, kPathProbeWideRows, r.cpu_threads,
        r.hybrid_link, r.hybrid_exact, r.hybrid_threads, 1 / mapped, 1 / hybrid, 1 / cpu);
    const bool check_guard = path == ExpertPath::cpu && (o->host_room || test_or_live_commit_headroom().has_value());
    if (check_guard) {
      // Price the CPU path's host bytes with the same profiling / profile mode as the final plan_offload: with
      // unequal per-expert sizes across layers, expert_cpu_profile >= 2 can leave different cold bytes than the
      // unprofiled uniform split.  Clear expert_path_chosen on this dry plan so plan_offload returns the exact byte
      // totals for resolve_expert_path to check and fall back to hybrid/mapped cleanly.
      BackendOptions cpu_path = *o;
      cpu_path.expert_direct = false;
      cpu_path.expert_hybrid = 0;
      cpu_path.expert_path_chosen = false;
      uint64_t bytes = 0;
      bool plan_failed = false;
      try {
        const OffloadPlan plan = plan_offload(d, cpu_path, held_pinned, device_vram);
        bytes = uint64_t(plan.pinned_bytes) + uint64_t(plan.pageable_bytes);
      } catch (const std::exception&) {
        plan_failed = true;
      }
      std::string guard_why;
      if (plan_failed) {
        guard_why = "its offload plan exceeds the pinned host memory budget";
      } else if (!check_cpu_path_host_commit(*o, bytes, device_vram, &guard_why)) {
        if (guard_why.empty()) guard_why = "host/commit memory guard refused the CPU path";
      }
      if (!guard_why.empty()) {
        o->expert_cpu_refused = true;
        o->expert_cpu_refusal = guard_why;
        path = choose_expert_path(r, round_rows, false, gu_share);
        if (n > 0 && size_t(n) < sizeof(reason))
          std::snprintf(reason + n, sizeof(reason) - size_t(n), "; not the CPU path: %s", guard_why.c_str());
      }
    }
  }
  switch (path) {
    case ExpertPath::mapped:
      o->expert_direct = true;
      o->expert_hybrid = 0;
      break;
    case ExpertPath::hybrid:
      o->expert_direct = true;
      o->expert_hybrid = std::max(1, o->expert_hybrid);
      break;
    case ExpertPath::cpu:
      o->expert_direct = false;
      break;
    default:
      break;
  }
  if (why) *why = std::string(expert_path_name(path)) + " (" + reason + ")";
}

}  // namespace flyx::cuda
