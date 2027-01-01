// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
//
// CUDA backend: implements the backend ABI on one GPU.
//
// * Weights are uploaded once; projections that share an input are stored
//   side by side so one GEMM computes them (q|k|v, gate|up, GDN in-proj).
// * A round is a fixed sequence of kernels whose varying inputs live in
//   DevParams on the device.  It is captured into a CUDA graph per sequence
//   on first use and replayed afterwards (option graphs=0 disables this).
// * Recurrent state uses FLYX_ROUND_SLOTS slots; each round keeps its per-row inputs, so
//   committing the accepted rows and rolling back inside the last rounds are
//   both folds of a saved state, never a recompute of the prompt.
#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/class_bindings.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/module_loading.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <span>
#include <unordered_set>
#include <vector>

namespace flyx::cuda {

thread_local std::string g_error;

void ck(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  if (e == cudaErrorMemoryAllocation) {
    (void)cudaGetLastError();  // not sticky: clear it
    const std::string msg = std::string(what) + ": " + cudaGetErrorString(e);
    // Page-locked host memory refused (cuda_alloc_pinned, cuda_alloc.h): the host's, not the device's.
    if (what && std::strstr(what, "cuda_alloc_pinned")) throw OutOfHostMemory(msg);
    throw OutOfDeviceMemory(msg);
  }
  throw CudaError(std::string(what) + ": " + cudaGetErrorString(e));
}

// An ask in MiB, or in KiB below one, a decimal below 10: not "0 MiB".
static std::string asked(size_t bytes) {
  const bool kib = bytes < (size_t(1) << 20);
  const double n = kib ? bytes / 1024.0 : bytes / 1048576.0;
  char s[32];
  std::snprintf(s, sizeof(s), "%.*f %s", n < 10 ? 1 : 0, n, kib ? "KiB" : "MiB");
  return s;
}

#ifdef FLYX_TEST_DEVICE_ALLOC
// Only the loader test executable supplies these. The production module always calls the driver.
void test_device_room(size_t bytes);
size_t test_device_spare(size_t spare);  // what device_spare reports, given what the device says
cudaError_t test_cuda_malloc(void** ptr, size_t bytes);
cudaError_t test_cuda_stream_create(cudaStream_t* out, unsigned flags, int priority, bool with_priority);
cudaError_t test_cuda_event_create(cudaEvent_t* out, unsigned flags);
cudaError_t test_cuda_mem_get_info(size_t* free, size_t* total);
cudaError_t test_cuda_device_synchronize();
cudaError_t test_cuda_host_alloc(void** out, size_t bytes, unsigned flags);
cudaError_t test_cuda_host_register(void* p, size_t bytes, unsigned flags);
cudaError_t test_cuda_host_device_pointer(void** out, void* p);
cudaError_t test_cuda_registered_at_host_address(int* yes, int device);
#endif

cudaError_t create_stream_flags(cudaStream_t* out, unsigned flags) {
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_cuda_stream_create(out, flags, 0, false);
#else
  return cudaStreamCreateWithFlags(out, flags);
#endif
}

cudaError_t create_stream_priority(cudaStream_t* out, unsigned flags, int priority) {
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_cuda_stream_create(out, flags, priority, true);
#else
  return cudaStreamCreateWithPriority(out, flags, priority);
#endif
}

cudaError_t create_event_flags(cudaEvent_t* out, unsigned flags) {
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_cuda_event_create(out, flags);
#else
  return cudaEventCreateWithFlags(out, flags);
#endif
}

cudaError_t mem_get_info(size_t* free, size_t* total) {
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_cuda_mem_get_info(free, total);
#else
  return cudaMemGetInfo(free, total);
#endif
}

cudaError_t device_synchronize() {
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_cuda_device_synchronize();
#else
  return cudaDeviceSynchronize();
#endif
}

cudaError_t host_alloc_mapped(void** out, size_t bytes) {
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_cuda_host_alloc(out, bytes, cudaHostAllocMapped);
#else
  return cuda_alloc_pinned(out, bytes, cudaHostAllocMapped);
#endif
}

cudaError_t host_register_mapped(void* p, size_t bytes) {
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_cuda_host_register(p, bytes, cudaHostRegisterMapped);
#else
  return cuda_register_host(p, bytes, cudaHostRegisterMapped);
#endif
}

cudaError_t host_device_pointer(void** out, void* p) {
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_cuda_host_device_pointer(out, p);
#else
  return cudaHostGetDevicePointer(out, p, 0);
#endif
}

cudaError_t registered_at_host_address(int* yes) {
  *yes = 0;
  int device = 0;
  if (const cudaError_t e = cudaGetDevice(&device); e != cudaSuccess) return e;
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_cuda_registered_at_host_address(yes, device);
#else
  return cudaDeviceGetAttribute(yes, cudaDevAttrCanUseHostPointerForRegisteredMem, device);
#endif
}

void device_room(size_t bytes, size_t floor) {
#ifdef FLYX_TEST_DEVICE_ALLOC
  test_device_room(bytes);
#endif
#if defined(_WIN32)
  // Windows' driver places an allocation past what its video memory manager keeps free in host memory instead of
  // refusing it: refused here first, against NVML's free memory (gpu_memory) less the floor for allocations that size.
  size_t free = 0, total = 0;
  if (!gpu_memory(&free, &total)) CK(cudaMemGetInfo(&free, &total));
  if (free < floor || bytes > free - floor) {
    char m[240];
    std::snprintf(m, sizeof(m), "out of GPU memory: %s asked, %.0f MiB free, of which flyx keeps %.0f MiB (past "
                  "70 to 630 MiB free, by the allocation's size, Windows puts allocations in host memory)",
                  asked(bytes).c_str(), free / 1048576.0, floor / 1048576.0);
    throw OutOfDeviceMemory(m);
  }
#else
  (void)bytes;
  (void)floor;
#endif
}

size_t device_spare(size_t floor) {
  size_t free = 0, total = 0;
#if defined(_WIN32)
  if (!gpu_memory(&free, &total)) CK(cudaMemGetInfo(&free, &total));
  const size_t spare = free > floor ? free - floor : 0;
#else
  (void)floor;
  CK(cudaMemGetInfo(&free, &total));
  const size_t spare = free;
#endif
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_device_spare(spare);
#else
  return spare;
#endif
}

void* device_malloc(size_t bytes, const std::source_location& where) {
  device_room(bytes, allocation_floor(bytes));
  char m[240];
  // The driver refuses elsewhere; on Windows it may too (another program between device_room and the allocation).
  void* p = nullptr;
#ifdef FLYX_TEST_DEVICE_ALLOC
  const cudaError_t e = test_cuda_malloc(&p, bytes);
  if (e == cudaSuccess) audit::alloc(p, bytes, "cudaMalloc", where);
#else
  const cudaError_t e = cuda_alloc_device(&p, bytes, where);  // audited at the caller's line
#endif
  if (e == cudaErrorMemoryAllocation) {
    cudaGetLastError();  // not sticky: clear it
    std::snprintf(m, sizeof(m), "out of GPU memory: %s asked, the driver refused it", asked(bytes).c_str());
    throw OutOfDeviceMemory(m);
  }
  CK(e);
  return p;
}

int fail(const std::string& m) {
  g_error = m;
  return -1;
}

int fail_oom(const std::string& m) {
  g_error = m;
  return FLYX_ERR_OOM;
}

namespace {
std::atomic<bool> g_device_lost{false};
std::mutex g_device_lost_mu;
std::string g_device_lost_why;  // under g_device_lost_mu: the message naming the first error
std::atomic<int> g_device_lost_answer{-1};
std::atomic<int> g_device_sync_fault{0};  // device_sync_fault_for_test

// The probe's wait for the device: its answer, else the test's.
cudaError_t probe_wait() {
  const cudaError_t e = cudaDeviceSynchronize();
  const int fault = g_device_sync_fault.load(std::memory_order_relaxed);
  return fault ? cudaError_t(fault) : e;
}

// Whether the device's context failed: a sticky error (cudaErrorIllegalAddress, cudaErrorLaunchFailure,
// cudaErrorUnknown, ...) comes back from every call after it, so the device still fails to synchronize once an error
// the context does not keep (cleared by cudaGetLastError) is gone.  Out of memory is not one (CUDA keeps no such
// error: is_cuda_context_fatal): WDDM answers it to every wait while the machine's memory is short, and takes work
// again once it is not, so the device is short now, not failed.  *why: the device's error.
bool context_failed(std::string* why) {
  if (const int answer = g_device_lost_answer.load(std::memory_order_relaxed); answer >= 0) {
    *why = "the device's error (test)";
    return answer == 1;
  }
  (void)cudaGetLastError();
  if (probe_wait() == cudaSuccess) return false;
  (void)cudaGetLastError();
  const cudaError_t again = probe_wait();
  if (again == cudaSuccess) return false;
  if (again == cudaErrorMemoryAllocation) {
    (void)cudaGetLastError();
    return false;
  }
  *why = std::string(cudaGetErrorName(again)) + ": " + cudaGetErrorString(again);
  return true;
}
}  // namespace

bool device_lost() { return g_device_lost.load(std::memory_order_acquire); }

int fail_device_lost() {
  std::lock_guard<std::mutex> lock(g_device_lost_mu);
  g_error = g_device_lost_why;
  return FLYX_ERR_DEVICE;
}

// The device is lost to the process from here; `why` is the message of the first loss, kept for every later one.
static int latch_device_lost(const std::string& why) {
  {
    std::lock_guard<std::mutex> lock(g_device_lost_mu);
    if (g_device_lost_why.empty()) g_device_lost_why = why;
  }
  g_device_lost.store(true, std::memory_order_release);
  return fail_device_lost();
}

int fail_exception(const std::exception& e, const std::string& what) {
  if (device_lost()) return fail_device_lost();
  std::string device;
  if (context_failed(&device)) {
    return latch_device_lost("the GPU's CUDA context failed (" + device + ", first seen in: " + what + e.what() +
                             "); every later call on the GPU fails the same way: restart flyx");
  }
  if (dynamic_cast<const CudaContextFatal*>(&e)) {
    return latch_device_lost("the GPU's CUDA context failed (" + what + e.what() +
                             "); every later call on the GPU fails the same way: restart flyx");
  }
  if (dynamic_cast<const DeviceStateLost*>(&e)) {
    return latch_device_lost("the GPU no longer holds the loaded model (" + what + e.what() +
                             "); every later call on the GPU is refused: restart flyx");
  }
  if (dynamic_cast<const OutOfDeviceMemory*>(&e)) return fail_oom(what + e.what());
  return fail(what + e.what());
}

void device_sync_fault_for_test(int error) { g_device_sync_fault.store(error, std::memory_order_relaxed); }

void device_lost_for_test(int answer) {
  g_device_lost_answer.store(answer, std::memory_order_relaxed);
  if (answer >= 0) return;
  std::lock_guard<std::mutex> lock(g_device_lost_mu);
  g_device_lost_why.clear();
  g_device_lost.store(false, std::memory_order_release);
}

int no_sequence(const char* call) {
  return fail(std::string(call) + ": no sequence (seq_new failed or was not called)");
}

int probe(flyx_device_info* out) {
  *out = {};
  int driver = 0;
  cudaDriverGetVersion(&driver);
  const int need = CUDART_VERSION / 1000 * 1000;  // any driver of this CUDA major version (minor version compatibility)
  if (driver == 0) return fail("no NVIDIA driver found");
  if (driver < need)
    return fail("the NVIDIA driver supports CUDA " + std::to_string(driver / 1000) + "." +
                std::to_string(driver % 1000 / 10) + "; this build needs CUDA " + std::to_string(need / 1000) +
                (need == 13000 ? " (driver 580 or newer)" : " or newer"));
  int n = 0;
  cudaError_t e = cudaGetDeviceCount(&n);
  // A CUDA forward-compatibility driver (a container's libcuda newer than the kernel driver: the version above is its)
  // runs on data-center GPUs only: an RTX 4080 SUPER with kernel driver 570 under a CUDA 13 image said only "forward
  // compatibility was attempted on non supported HW".
  if (e == cudaErrorCompatNotSupportedOnDevice)
    return fail("the NVIDIA kernel driver is older than CUDA " + std::to_string(need / 1000) + " needs" +
                (need == 13000 ? " (580 or newer)" : "") +
                ", and the CUDA forward-compatibility driver in use runs on data-center GPUs only: update the driver");
  if (e != cudaSuccess || n == 0) return fail(std::string("no CUDA device: ") + cudaGetErrorString(e));
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, kBackendDevice) != cudaSuccess) return fail("cannot query device 0");
  if (prop.major < 8) return fail(std::string(prop.name) + ": needs compute capability 8.0 or newer");
  if (!device_supported())
    return fail(std::string(prop.name) + " (sm_" + std::to_string(prop.major) + std::to_string(prop.minor) +
                "): this build of the CUDA backend has no code for it (FLYX_CUDA_ARCHS)");
  remember_device(kBackendDevice);
  std::snprintf(out->name, sizeof(out->name), "%.95s", prop.name);
  out->sm_major = prop.major;
  out->sm_minor = prop.minor;
  out->sm_count = prop.multiProcessorCount;
  out->fp4_inputs = gemm_w4a4_supported() ? 1 : 0;  // the FP4 tensor cores of sm_120, and a build with them
  size_t fr = 0, tot = 0;
  if (!gpu_memory(&fr, &tot)) return fail("cannot query device memory");
  out->mem_free = fr;
  out->mem_total = tot;
  out->reserve_floor = device_reserve_floor();
#if defined(_WIN32)
  BackendOptions probe_options;
  apply_env_aliases(&probe_options, nullptr);
  if (probe_options.wddm_budget) {
    const uint64_t floor = out->reserve_floor;
    out->reserve_floor = wddm_budget_reserve(fr, floor);
    std::fprintf(stderr, "flyx-cuda: WDDM budget reserve %.0f MiB with %.0f MiB free (allocator floor %.0f MiB)\n",
                 double(out->reserve_floor) / (1 << 20), double(fr) / (1 << 20), double(floor) / (1 << 20));
  }
#endif
  // Some prefill kernels place one row on each grid.y or grid.z entry. The loaded model may also have narrower
  // kernel offset limits (kernel_limits).
  out->max_prefill_rows = std::min(prop.maxGridSize[1], prop.maxGridSize[2]);
  card_of(&out->mem_card, &out->display);
  return 0;
}

void close_model(flyx_bmodel* m) {
  if (!m) return;
  const auto& batch = m->batch;
  // (tests/common/shared_rounds.h reads this line: the rounds of several sequences, those from graphs and the graphs,
  // those a launch a sequence, and the sequences a DSpark drafter drafted for together)
  if (batch && m->verbose && batch->launched) {
    std::fprintf(stderr,
                 "flyx-cuda: %ld rounds of several sequences (%.2f sequences, %.1f rows each), %ld of them from "
                 "the %ld graphs captured",
                 batch->launched, double(batch->sequences) / batch->launched, double(batch->rows) / batch->launched,
                 batch->graphed, batch->captured);
    // A stack whose rounds have their tables (BatchRounds::seq_dev): the rounds that still launched a sequence's
    // own state a sequence at a time.
    if (batch->seq_dev)
      std::fprintf(stderr, ", %ld of them a launch a sequence on its own state", batch->by_sequence);
    // A drafter whose sequences draft together (BatchRounds::dspark): how many did, summed over the rounds.
    if (batch->dspark.prev) std::fprintf(stderr, ", %ld drafting sequences", batch->draft_seqs);
    std::fprintf(stderr, "\n");
  }
  // (tests/e2e/inkling2_test.cpp reads this line too: how prompt passes ran their looped attention blocks' loop gate
  // controllers)
  if (m->verbose && (m->loop_together.load() || m->loop_each.load()))
    std::fprintf(stderr,
                 "flyx-cuda: prompt passes: %ld looped attention blocks' controllers together, %ld a controller a "
                 "launch\n",
                 m->loop_together.load(), m->loop_each.load());
  // (tests/e2e/inkling2_test.cpp reads this line: the checkpoints whose rings went to host memory after them,
  // checkpoints.cpp's late_copy)
  if (const uint64_t copied = m->late_copies.load(); m->verbose && copied)
    std::fprintf(stderr, "flyx-cuda: %llu checkpoints' rings copied after them\n",
                 static_cast<unsigned long long>(copied));
  // (tests/e2e/expert_cache_test.cpp reads this line)
  if (const long ahead = m->routed_ahead.load(); m->verbose && ahead)
    std::fprintf(stderr, "flyx-cuda: %ld latent MoE blocks routed ahead of their mixers\n", ahead);
  // (tests/e2e/pass_gather_test.cpp reads this line: the prompt pass slices that copied their cold experts)
  if (m->verbose && (m->pass_gathers.load() || m->pass_gather_refusals.load() || m->pass_ring_bytes.load()))
    std::fprintf(stderr,
                 "flyx-cuda: paged pass gather: %llu slices copied their experts (the host waited for %llu counts), "
                 "%llu refused; the last sequence's ring %llu bytes\n",
                 static_cast<unsigned long long>(m->pass_gathers.load()),
                 static_cast<unsigned long long>(m->pass_count_waits.load()),
                 static_cast<unsigned long long>(m->pass_gather_refusals.load()),
                 static_cast<unsigned long long>(m->pass_ring_bytes.load()));
  // (tests/e2e/bound_pass_test.cpp reads this line)
  if (m->verbose && m->bound_ws_bytes.load())
    std::fprintf(stderr,
                 "flyx-cuda: prompt passes on the bound decode layout: %llu ran; the last sequence keeps %.2f MiB for "
                 "one of up to %d rows (%.2f MiB of row buffers)\n",
                 static_cast<unsigned long long>(m->bound_passes.load()),
                 double(m->bound_ws_bytes.load()) / 1048576.0, int(m->bound_pass_rows.load()),
                 double(m->bound_bufs_bytes.load()) / 1048576.0);
  if (m->opt.bus_bill) forget_bus_bill(m);
  delete m;
}

const char* last_error() { return g_error.c_str(); }

int32_t prefill_align(flyx_bmodel* m) { return m->prefill_align; }

// Page-locked, portable (any context may copy through it): a 32K-token snapshot of the 27B (2.3 GB) moves in about
// 0.1 s instead of the second or two that fresh pageable memory took.
void* pinned_alloc(uint64_t bytes) {
  void* p = nullptr;
  if (bytes == 0 || cuda_alloc_pinned(&p, size_t(bytes), cudaHostAllocPortable) != cudaSuccess) {
    (void)cudaGetLastError();  // not sticky: clear it for the next call
    return nullptr;
  }
  return p;
}

void pinned_free(void* p) {
  if (p) (void)cudaFreeHost(p);
}

const char* draft_weights_active(flyx_bmodel* m) { return m ? m->active_draft_weights.c_str() : ""; }

// Measures host-to-device transfer rate along prefill's pinned staging path (portable page-locked host memory ->
// device memory via cudaMemcpyAsync on a non-blocking stream). Tries 64 MiB first (falls back to 16 MiB if memory
// is tight), pre-touches host pages, runs one warmup copy plus three event-timed copies, and takes the median.
int measure_link_rate(double* bytes_per_ms) {
  if (!bytes_per_ms) return fail("link_rate: null output");
  *bytes_per_ms = 0;
  if (device_lost()) return fail_device_lost();
  if (cudaSetDevice(0) != cudaSuccess) {
    (void)cudaGetLastError();
    return fail("link_rate: no CUDA device");
  }
  void* host = nullptr;
  void* dev = nullptr;
  size_t bytes = 0;
  cudaStream_t stream = nullptr;
  cudaEvent_t t0 = nullptr, t1 = nullptr;
  struct Guard {
    void*& host;
    void*& dev;
    cudaStream_t& stream;
    cudaEvent_t& t0;
    cudaEvent_t& t1;
    ~Guard() {
      if (stream && !device_lost()) (void)cudaStreamSynchronize(stream);
      if (t0) (void)cudaEventDestroy(t0);
      if (t1) (void)cudaEventDestroy(t1);
      if (stream) (void)cudaStreamDestroy(stream);
      if (dev) (void)cudaFree(dev);
      if (host) (void)cudaFreeHost(host);
    }
  } guard{host, dev, stream, t0, t1};

  for (const size_t try_bytes : {size_t(64) << 20, size_t(16) << 20}) {
    if (cuda_alloc_pinned(&host, try_bytes, cudaHostAllocPortable) != cudaSuccess) {
      (void)cudaGetLastError();
      host = nullptr;
      continue;
    }
    try {
      dev = device_malloc(try_bytes);
      bytes = try_bytes;
      break;
    } catch (const OutOfDeviceMemory&) {
      (void)cudaFreeHost(host);
      host = nullptr;
      dev = nullptr;
    } catch (const CudaError& e) {
      return fail_exception(e, "link_rate: ");
    }
  }
  if (!bytes) return fail("link_rate: out of memory for staging probe");

  std::memset(host, 0x5a, bytes);
  try {
    CK(create_stream_flags(&stream, cudaStreamNonBlocking));
    CK(create_event_flags(&t0, cudaEventDefault));
    CK(create_event_flags(&t1, cudaEventDefault));
    // Warmup copy to settle DMA queues and page tables before timing.
    CK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream));
    CK(cudaStreamSynchronize(stream));
    float ms[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) {
      CK(cudaEventRecord(t0, stream));
      CK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream));
      CK(cudaEventRecord(t1, stream));
      CK(cudaEventSynchronize(t1));
      CK(cudaEventElapsedTime(&ms[i], t0, t1));
    }
    std::sort(ms, ms + 3);
    if (!(ms[1] > 0.0f)) return fail("link_rate: zero elapsed transfer time");
    *bytes_per_ms = double(bytes) / double(ms[1]);
    return 0;
  } catch (const CudaError& e) {
    return fail_exception(e, "link_rate: ");
  }
}

// The loader fixes visit order once, with embedding and head as bookends. Read the live
// blocks through that layout, including repeated visits to a shared physical layer.
static std::span<const WeightLayer> target_layers(const flyx_bmodel* m) {
  if (m->weight_layers.size() < 2) return {};
  const std::span<const WeightLayer> all = m->weight_layers;
  return all.subspan(1, all.size() - 2);
}

// The MoE block of target layer `layer`; at the count of target layers, the drafter's own routed layer's (an MTP's
// experts where they are an expert layer: router_hits' addressing).
static const MoeBlock* target_moe(const flyx_bmodel* m, int layer, int* block = nullptr) {
  const auto layers = target_layers(m);
  if (size_t(layer) == layers.size()) {
    const int index = paged::drafter_expert_block(m);
    if (index < 0) return nullptr;
    if (block) *block = index;
    return std::get_if<MoeBlock>(&m->blocks[size_t(index)]);
  }
  if (size_t(layer) >= layers.size()) return nullptr;
  for (int index : layers[size_t(layer)].blocks) {
    if (const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(index)])) {
      if (block) *block = index;
      return moe;
    }
  }
  return nullptr;
}

// What the decode rounds' expert cache moved and found (runtime/paged/expert_cache.h), once every round
// launched is done.
template <class Read>
static int after_expert_rounds(flyx_bmodel* m, const char* op, Read&& read) {
  if (!m) return fail(std::string(op) + ": null model");
  if (device_lost()) return fail_device_lost();
  std::unique_lock<std::shared_mutex> residency(m->residency_mu);
  std::lock_guard lock(m->prefill_mu);
  try {
    if (paged::expert_cache_dirty(m)) drain_model_weight_streams(m);
    return read();
  } catch (const std::exception& e) {
    return fail_exception(e, std::string(op) + ": ");
  }
}

static int expert_cache_moves(flyx_bmodel* m, flyx_expert_move* moves, uint32_t capacity, uint32_t* n) {
  if (!n || (capacity && !moves)) return fail("expert_cache_moves: missing output");
  return after_expert_rounds(m, "expert_cache_moves",
                             [&] { return paged::take_expert_moves(m, moves, capacity, n); });
}

// The layers that may take the cache, and those the bound decode plan gives it: set by binds, under residency_mu
// exclusive, read under it shared.
static int expert_cache_layers(flyx_bmodel* m, flyx_expert_cache_layer* layers, uint32_t capacity, uint32_t* n) {
  if (!m) return fail("expert_cache_layers: null model");
  if (!n || (capacity && !layers)) return fail("expert_cache_layers: missing output");
  std::shared_lock<std::shared_mutex> residency(m->residency_mu);
  paged::read_expert_cache_layers(m, layers, capacity, n);
  return 0;
}

static int expert_cache_stats(flyx_bmodel* m, flyx_expert_cache_stats* out) {
  if (!out) return fail("expert_cache_stats: missing output");
  return after_expert_rounds(m, "expert_cache_stats", [&] {
    paged::read_expert_cache_stats(m, out);
    return 0;
  });
}

// ABI 90 (PR 4) read-only observation hook: a target MoE layer's router hit counters.
int router_hits(flyx_bmodel* m, int32_t layer, uint64_t* out_distinct, uint64_t* out_rows, uint64_t* per_expert,
                int32_t n_per_expert) {
  if (!m || layer < 0) return -1;
  if (n_per_expert < 0 || (n_per_expert > 0 && !per_expert)) return -1;
  if (device_lost()) return -1;
  std::shared_lock lock(m->residency_mu);
  const MoeBlock* moe = target_moe(m, layer);
  if (!moe || moe->n_experts <= 0) return -1;
  if (!moe->paged_groups.empty() && moe->route_histogram != nullptr) {
    const int rc = paged::read_paged_router_hits(m, moe, out_distinct, out_rows, per_expert, n_per_expert);
    if (rc == 0) return 0;
  }
  return -1;
}

// ABI 113 (appended): the decode expert profile's blend for a target layer, router_hits' addressing.  Host only: the
// file was read at open (bind_skeleton -> DecodeExpertProfile::load_profile); the layer's key is the one the paged
// binding keeps (paged::paged_layer_profile_weights).
int expert_prior_scores(flyx_bmodel* m, int32_t layer, double* out, int32_t n) {
  if (!m || !out || layer < 0 || n <= 0) return -1;
  try {
    std::shared_lock lock(m->residency_mu);
    DecodeExpertProfile* profile = m->expert_profile();
    if (!profile) return -1;
    int block = -1;
    const MoeBlock* moe = target_moe(m, layer, &block);
    if (!moe || moe->n_experts != n) return -1;
    std::pair<int, int> weights;
    if (!paged::paged_layer_profile_weights(m, block, &weights)) return -1;
    return profile->profile_scores(weights, out, size_t(n)) ? 0 : -1;
  } catch (...) {
    return -1;
  }
}

int last_pass_telemetry(flyx_bmodel* m, flyx_pass_telemetry* out) {
  if (!m || !out) return -1;
  *out = {};
  if (!m->paged) return 0;
  const auto& st = m->paged->executor().last_pass_stats();
  out->valid = (st.steps_executed > 0) ? 1 : 0;
  out->steps_executed = int32_t(st.steps_executed);
  out->h2d_bytes = st.h2d_bytes;
  out->d2h_bytes = st.d2h_bytes;
  out->stage_bytes = st.stage_bytes;
  out->h2d_ms = st.h2d_ms;
  out->d2h_ms = st.d2h_ms;
  out->stage_ms = st.stage_ms;
  out->compute_ms = st.compute_ms;
  return 0;
}

// ABI 112: read-only; the residency lock keeps a publish from changing the bound layers mid-read.
int cold_layer_caps(flyx_bmodel* m, uint32_t* out_caps, uint32_t capacity, uint32_t* out_n_layers) {
  if (!m || !out_n_layers || (capacity > 0 && !out_caps)) return fail("cold_layer_caps: null argument");
  try {
    std::shared_lock<std::shared_mutex> residency(m->residency_mu);
    return paged::read_cold_layer_caps(m, out_caps, capacity, out_n_layers);
  } catch (const std::exception& e) {
    return fail_exception(e, "cold_layer_caps: ");
  }
}

// ABI 131: best-effort host-side read-ahead of a request's inputs (flyx_prefetch_req::flags).  Never throws across the
// C ABI, never touches device state or allocates device memory, never pins or locks host memory.
//  - FLYX_PREFETCH_VISION: vision weights kept on disk (vision=disk) asked of the OS file cache (VisionDiskStore).
//  - FLYX_PREFETCH_PLE: the session's off-device PLE rows of the prompt range (PlePrefetcher::prefetch_prompt), which
//    the pass's begin_prefill takes only where its range, tokens and n-gram history match.  Any token id hashes to a
//    row of the table (offset + hash % modulus, ops/ple/hash.h), an image's placeholder ids included.
//  - FLYX_PREFETCH_EMBED: nothing to read.  A pass reads token-embedding rows in place only from the device or from
//    page-locked host memory (embed=host's host_alloc; the residency solver's host_read embedding is pinned only, a
//    pageable one is streamed whole), whose pages are resident already.
void prefetch_inputs(const flyx_bmodel* m, const flyx_prefetch_req* req) {
  if (!m || !req) return;
  if ((req->flags & FLYX_PREFETCH_VISION) && m->vision_disk.active()) (void)m->vision_disk.prefetch_async();
  flyx_seq* s = req->seq;
  if (!(req->flags & FLYX_PREFETCH_PLE) || !s || s->m != m || !req->tokens || req->n <= 0 || req->pos < 0) return;
  if (s->ple_prefetch.empty()) return;
  try {
    std::shared_lock<std::shared_mutex> residency(m->residency_mu);
    s->ple_prefetch.prefetch_prompt(m, req->pos, req->tokens, req->n, req->prev_tokens, req->n_prev);
  } catch (...) {
    s->ple_prefetch.end_prefill();
  }
}

static uint64_t graph_capture_attempts(const flyx_seq* s) { return s->graph_capture_attempts; }

const flyx_backend_api kApi = {
    FLYX_BACKEND_ABI_VERSION, sizeof(flyx_backend_api), "cuda",
    probe, open_model, close_model, lower, plan_free, seq_new, seq_free,
    prefill, launch, read_result, rewind, checkpoint, restore, set_oracle, last_error, memory,
    prefill_align, device_stats, ready, set_reply, snapshot_bytes, snapshot_save, snapshot_load, launch_batch,
    pinned_alloc, pinned_free, read_logits, seq_new_in, seq_size,
    graph_stats, prefill_snapshot,
    encode_vision, prefill_ex, qsa_host_bytes_per_position, draft_weights_active, replay_head,
    request_boundary, measure_link_rate, plan_facts,
    seq_limits,
    vision_room, host_pinned,
    router_hits,
    prefill_workspace,
    startup_measure_event_overhead, startup_measure_pcie,
    backend_abilities,
    reserve_resources,
    place_weights,
    enter_prefill,
    enter_decode,
    prefill_carried_workspace,
    last_pass_telemetry,
    cold_layer_caps,
    seq_kv_geometry,           // ABI 113: runtime/state.cpp, seq_size's dry build
    prefill_step_workspaces,  // ABI 159: regions/pass_steps.cpp
    expert_prior_scores,
    kv_pool_usage,
    seq_stops_on_device,  // ABI 122: runtime/runner.cpp
    prefetch_inputs,      // ABI 131: host-side read-ahead of PLE rows and on-disk vision weights
    seq_commit,           // ABI 137: runtime/checkpoints.cpp
    checkpoint_drop,
    expert_cache_moves,
    expert_cache_stats,
    expert_cache_layers,
    read_logprobs,        // ABI 145: runtime/runner.cpp
    score_head,           // ABI 145: runtime/runner.cpp
    graph_capture_attempts,
};

}  // namespace flyx::cuda

// A host's first call into the backend, before any of CUDA's: the driver's loader threads are named here.
#ifdef FLYX_STATIC_BACKEND
extern "C" const flyx_backend_api* flyx_backend_get_api_cuda(void) {
  flyx::cuda::configure_module_loading();
  return &flyx::cuda::kApi;
}
#else
extern "C" FLYX_BACKEND_EXPORT const flyx_backend_api* flyx_backend_get_api(void) {
  flyx::cuda::configure_module_loading();
  return &flyx::cuda::kApi;
}
#endif
