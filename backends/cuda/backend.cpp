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
#include "backends/cuda/runtime/paged/kept_state.h"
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

static void drain_model_weight_streams(flyx_bmodel* m) {
  if (!m) return;
  if (m->paged) m->paged->executor().drain();
  paged::drain_paged_weight_streams(m);
  if (m->batch) {
    if (m->batch->st) CK(cudaStreamSynchronize(m->batch->st));
    if (m->batch->side.st) CK(cudaStreamSynchronize(m->batch->side.st));
    m->batch->drain_seq_sides();
  }
  {
    std::lock_guard<std::mutex> slock(m->active_seqs_mu);
    for (flyx_seq* seq : m->active_seqs) {
      if (seq) seq->drain();
    }
  }
  paged::sync_expert_cache(m);  // the rounds are done: the object table names the experts they left on the device
}

size_t compute_live_pinned_ceiling(const flyx_bmodel* m) {
  uint64_t pin_use = 0, pin_cap = 0;
  if (host_pinned(&pin_use, &pin_cap) != 0 || pin_cap == 0) return std::numeric_limits<size_t>::max();
  const size_t gran = vmm_supported() ? vmm_granularity() : size_t(1);
  // Reserve 256 MiB below live OS pinned headroom for stage_ring / bounce allocations outside host_pool_
  // so retiring single-copy weights spill cleanly to PageablePool instead of tripping WDDM pinned OOM.
  const uint64_t pin_margin = uint64_t(256) << 20;
  const uint64_t pin_room = pin_cap > pin_use + pin_margin ? (pin_cap - pin_use - pin_margin) : 0;
  const size_t cur_host_created = m->paged->host_pool().created_bytes() +
                                  m->paged->transfer_engine().total_accounted_pinned_bytes();
  const size_t pool_ceiling =
      cur_host_created > std::numeric_limits<size_t>::max() - size_t(pin_room)
          ? std::numeric_limits<size_t>::max()
          : (cur_host_created + size_t(pin_room));
  const size_t bounded = std::min(pool_ceiling, m->paged->observed_pinned_ceiling());
  return (bounded / gran) * gran;
}

// A layout from the core with its objects as the backend packs them: a weight that packs smaller than the core thought
// takes its size, and the slots and spans that hold it are cut to match.
struct MeasuredLayout {
  flyx_res_layout layout;  // reads the vectors below where they are filled
  std::vector<flyx_res_object> objects;
  std::vector<flyx_res_piece> spans;
  std::vector<flyx_res_slot> slots;
  MeasuredLayout(flyx_bmodel* m, const flyx_res_layout& given);
  MeasuredLayout(const MeasuredLayout&) = delete;
  MeasuredLayout& operator=(const MeasuredLayout&) = delete;
};

MeasuredLayout::MeasuredLayout(flyx_bmodel* m, const flyx_res_layout& given) : layout(given) {
  if (!given.objects || given.n_objects == 0) return;
  objects.assign(given.objects, given.objects + given.n_objects);
  paged::probe_packed_weight_bytes(m, &objects);
  layout.objects = objects.data();
  std::unordered_map<int32_t, uint64_t> shrunk_bytes;
  for (uint32_t i = 0; i < given.n_objects; ++i) {
    if (objects[i].bytes < given.objects[i].bytes) shrunk_bytes.emplace(objects[i].id, objects[i].bytes);
  }
  // Clip core-assigned resident slots alongside resident_spans so first-pack pool slots and fixed-VA checks match
  // the shrunken logical_bytes (shrinking a slot preserves alignment and cannot introduce slot overlaps).
  if (!shrunk_bytes.empty() && given.resident && given.n_resident > 0) {
    slots.assign(given.resident, given.resident + given.n_resident);
    for (flyx_res_slot& slot : slots) {
      const auto it = shrunk_bytes.find(slot.object);
      if (it != shrunk_bytes.end() && slot.bytes > it->second) slot.bytes = it->second;
    }
    layout.resident = slots.data();
  }
  if (!shrunk_bytes.empty() && given.resident_spans && given.n_resident_spans > 0) {
    spans.assign(given.resident_spans, given.resident_spans + given.n_resident_spans);
    for (flyx_res_piece& fp : spans) {
      const auto it = shrunk_bytes.find(fp.object);
      if (it == shrunk_bytes.end()) continue;
      const uint64_t new_b = it->second;
      if (fp.offset >= new_b) {
        fp.offset = 0;
        fp.bytes = 0;
      } else if (fp.bytes > new_b - fp.offset) {
        fp.bytes = new_b - fp.offset;
      }
    }
    layout.resident_spans = spans.data();
  }
}

// The CPU threads the model's staging copies take beside the GPU's DMA: its DDR envelope's, once plan_facts measured it
// (0 before), for the placement or the passes that follow.
static void stage_beside_dma(flyx_bmodel* m) {
  std::lock_guard<std::mutex> lock(m->plan_rates_mu);
  m->paged->transfer_engine().set_stripes_beside_dma(size_t(threads_beside_gpu_reads(m->ddr)));
}

// reserve_resources and place_weights: `take` binds a layout from the core as the backend measures it, once `ready` (0, or
// the call's error) has run.  The model's weight streams drain first where a plan of another phase than the call's is
// bound.
template <class Ready, class Take>
static int take_layout(flyx_bmodel* m, const flyx_res_layout* given, const char* op, uint32_t phase, Ready&& ready,
                       Take&& take) {
  const std::string at = std::string(op) + ": ";
  if (!m) return fail(at + "null model");
  if (!given) return fail(at + "null layout");
  if (device_lost()) return fail_device_lost();
  if (!vmm_supported()) return fail(at + "CUDA VMM is not supported on this device");
  // Both locks are held through the handler: launch, prefill, rewind and checkpoint read the plan it clears under
  // residency_mu shared, and every other user of the direct K/V holds it gives back takes prefill_mu.
  std::unique_lock<std::shared_mutex> residency(m->residency_mu);
  std::lock_guard lock(m->prefill_mu);
  // Under the exclusive lock, so no graph captured beside the call (residency_mu shared) records the new value against
  // the layout it replaces.  A call refused before this point changes nothing bound.
  m->layout_gen.fetch_add(1, std::memory_order_relaxed);
  try {
    paged::ensure_runtime(m);
    if (paged::has_paged_weights(m) && m->paged->has_plan() && m->paged->plan_phase() != phase)
      drain_model_weight_streams(m);
    if (const int rc = ready()) return rc;
    const void* arena = m->paged->objects().stream_arena_ptr();
    const MeasuredLayout measured(m, *given);
    take(measured.layout);
    if (arena && m->paged->objects().stream_arena_ptr() != arena)
      throw std::logic_error(at + "fixed DevicePool VA unexpectedly relocated");
    if (given->out_object_bytes)
      for (size_t i = 0; i < measured.objects.size(); ++i) given->out_object_bytes[i] = measured.objects[i].bytes;
    if (given->out_active_classes_mask) *given->out_active_classes_mask = m->paged->active_classes_mask();
    return 0;
  } catch (const std::exception& e) {
    if (m->paged && !paged::has_paged_weights(m)) {
      m->paged->clear();
      paged::on_paged_plan_cleared(m);
    }
    return fail_exception(e, at);
  }
}

static int reserve_resources(flyx_bmodel* m, const flyx_res_layout* layout) {
  return take_layout(m, layout, "reserve_resources", 3u, [] { return 0; },
                     [&](const flyx_res_layout& measured) { m->paged->reserve(measured); });
}

static int place_weights(flyx_bmodel* m, const flyx_res_layout* layout) {
  const auto ready = [&] {
    stage_beside_dma(m);
    try {
      paged::prepare_cpu_cold_experts(m, layout->objects, layout->n_objects, layout->cold_splits,
                                      layout->n_cold_splits, "place_weights");
    } catch (const std::exception& e) {
      return fail_exception(e, "place_weights: ");
    }
    if (auto* pool = m->cpu_workers()) pool->quiesce();
    return 0;
  };
  return take_layout(m, layout, "place_weights", 2u, ready, [&](const flyx_res_layout& measured) {
    // ABI 114: core's reader for deferred expert packing, scoped strictly to this call.
    struct PackReads {
      flyx_bmodel* m;
      ~PackReads() { m->file_reads = nullptr; }
    } pack_reads{m};
    m->file_reads = layout->file_reads;
    m->paged->place(measured);
    paged::bind_active_class_objects(m, nullptr);
    m->paged->fill_live_host_tier(measured.objects, measured.n_objects, measured.out_object_host_tier);
    paged::report_dense_parts(m, layout->objects, layout->n_objects, layout->out_object_cpu_mlp_bytes,
                              layout->out_object_lead_bytes);
  });
}

static int enter_pass_plan(flyx_bmodel* m, const flyx_res_pass_plan* plan, bool is_decode) {
  const char* op = is_decode ? "enter_decode" : "enter_prefill";
  const uint32_t phase = is_decode ? 1u : 0u;
  if (!m) return fail(std::string(op) + ": null model");
  if (!plan) return fail(std::string(op) + ": null pass plan");
  if (device_lost()) return fail_device_lost();
  if (!vmm_supported()) return fail(std::string(op) + ": CUDA VMM is not supported on this device");
  // Both locks are held through the handler, as in reserve_resources: it clears the plan or, with paged weights,
  // reclaims pinned memory, trims the device pool and reports the objects' live host tiers.
  std::unique_lock<std::shared_mutex> residency(m->residency_mu);
  // The round graphs this decode plan's rounds do not capture: the core gave their room to the plan's weights.  They
  // go before the weights move in (and before prefill_mu: the lock order), and no round captures one from here on;
  // a kind the plan adds is captured once the plan is bound.
  const uint32_t dropped_graphs = is_decode ? m->capturing_graphs & ~plan->round_graphs : 0u;
  if (dropped_graphs) {
    try {
      drop_round_graphs(m, dropped_graphs);
    } catch (const std::exception& e) {
      return fail_exception(e, std::string(op) + ": ");
    }
    m->capturing_graphs &= ~dropped_graphs;
  }
  std::lock_guard lock(m->prefill_mu);
  m->layout_gen.fetch_add(1, std::memory_order_relaxed);  // published, or left unknown where it fails (reserve_resources)
  try {
    paged::ensure_runtime(m);
    stage_beside_dma(m);
    const auto pub_t0 = std::chrono::steady_clock::now();
    // A prefill plan may stream the block drafter's weights its context step reads, which have no device pages
    // outside that plan's steps: the rows every sequence kept (flyx_seq::KeptTaps) settle first, on the decode
    // layout's weights, and the drain below waits for them.  A prefill pass then has none to settle.
    if (!is_decode && m->kept_tap_rows > 0) {
      std::lock_guard<std::mutex> slock(m->active_seqs_mu);
      for (flyx_seq* seq : m->active_seqs) settle_kept(seq);
    }
    // Drain only the streams on this model that can access migrating weight objects, and only when the resident
    // pin set or bound weight base pointers actually change (B3: never cudaDeviceSynchronize).
    if (paged::has_paged_weights(m) &&
        (paged::expert_cache_dirty(m) || (m->paged->has_plan() && m->paged->plan_phase() != phase) ||
         paged::plan_changes_paged_weights(m, plan, phase))) {
      drain_model_weight_streams(m);
    }
    if (m->prefill_ev && m->paged->has_plan() && m->paged->plan_phase() != phase) {
      CK(cudaEventSynchronize(m->prefill_ev));
    }
    const auto pub_t1 = std::chrono::steady_clock::now();
    bool preserve_resident_kv = false;
    {
      std::lock_guard<std::mutex> slock(m->active_seqs_mu);
      preserve_resident_kv = paged::publish_keeps_state(
          m->active_seqs, plan->session_id, m->paged->direct_seq(), [](const flyx_seq& seq) { seq.drain(); });
    }
    if (m->batch) m->batch->drain_seq_sides();
    try {
      paged::prepare_cpu_cold_experts(m, plan->objects, plan->n_objects, plan->cold_splits, plan->n_cold_splits, op);
    } catch (const std::exception& e) {
      const int rc = fail_exception(e, std::string(op) + ": ");
      return rc == -1 && dynamic_cast<const OutOfHostMemory*>(&e) ? FLYX_ERR_HOST_OOM : rc;
    }
    if (auto* pool = m->cpu_workers()) pool->quiesce();
    paged::release_pageable_stage(m);
    const paged::VmmStats vmm_before = m->paged->load_vmm_stats();
    const uintptr_t arena_va_before = reinterpret_cast<uintptr_t>(m->paged->objects().stream_arena_ptr());
    size_t phase0_pool_ceiling = std::numeric_limits<size_t>::max();
    if (!is_decode && plan->rows > 0) {
      const size_t gran = vmm_supported() ? vmm_granularity() : size_t(1);
      size_t extra_carried_ws = 0;
      const bool carried_in_arena = (plan->carried_prefill_bytes > 0);
      if (!carried_in_arena) {
        const int pass_r = (plan->pass_rows > 0 && plan->pass_rows < plan->rows) ? plan->pass_rows : plan->rows;
        LayerMajor lm{};
        if (plan->order == 1 && plan->sub_rows > 0 && pass_r > plan->sub_rows) {
          lm.res_depth = std::max(m->need.max_bank, 1);
          lm.prelude_depth = std::max(m->need.max_bank, 1);
          lm.loop_depth = std::max(m->need.max_bank, 1);
          lm = prefill_layout(m, pass_r, plan->sub_rows, lm);
        }
        const size_t carried_ws = (prefill_carried_bytes(m, pass_r, lm, nullptr) + gran - 1) / gran * gran;
        size_t reusable_carried = 0;
        const size_t owned = m->owned_prefill_bytes.load(std::memory_order_relaxed);
        const bool want_lm = (lm.sub_rows > 0);
        if (owned > 0) {
          reusable_carried = owned;
        } else if (pass_r <= m->prefill_rows && want_lm == m->prefill_lm_active) {
          reusable_carried = m->prefill_bytes;
        }
        extra_carried_ws = carried_ws > reusable_carried ? (carried_ws - reusable_carried) : 0;
      }
      size_t fr_before = 0, tot_before = 0;
      if (gpu_memory(&fr_before, &tot_before)) {
        // The backend's own floor: the reserve the core keeps (--vram-reserve's) is off plan->device_budget_bytes.
        const size_t reserve = wddm_budget_reserve(fr_before, device_reserve_floor());
        const size_t phase0_need_outside = reserve + extra_carried_ws + (carried_in_arena ? size_t(0) : (size_t(256) << 20));
        const size_t cur_created = m->paged->device_pool().created_bytes();
        const size_t ext_dev = m->external_pool_bytes() + m->paged->other_session_device_bytes(plan->session_id);
        const size_t cur_plan_pool = cur_created > ext_dev ? (cur_created - ext_dev) : 0;
        phase0_pool_ceiling =
            (fr_before + cur_plan_pool > phase0_need_outside) ? (fr_before + cur_plan_pool - phase0_need_outside) : 0;
      }
    }
    const size_t live_pinned_ceiling = compute_live_pinned_ceiling(m);
    if (is_decode) {
      m->paged->enter_decode(*plan, preserve_resident_kv, live_pinned_ceiling);
    } else {
      m->paged->enter_prefill(*plan, preserve_resident_kv, phase0_pool_ceiling, live_pinned_ceiling);
    }
    const uintptr_t arena_va_after = reinterpret_cast<uintptr_t>(m->paged->objects().stream_arena_ptr());
    if (arena_va_before != 0 && arena_va_after != arena_va_before) {
      throw std::logic_error(std::string(op) + ": fixed DevicePool VA unexpectedly relocated");
    }
    const paged::VmmStats vmm_load = m->paged->load_vmm_stats();
    const auto pub_t2 = std::chrono::steady_clock::now();
    paged::bind_active_class_objects(m, plan);
    if (is_decode) paged::settle_paged_weights(m, *plan);
    if (is_decode && (m->paged_any_cpu_decode || m->paged_cache_split_decode)) {
      if (auto* pool = m->cpu_workers()) pool->resume();
    }
    m->paged->fill_live_host_tier(plan->objects, plan->n_objects, plan->out_object_host_tier);
    const auto pub_t3 = std::chrono::steady_clock::now();
    if (plan->out_active_classes_mask) *plan->out_active_classes_mask = m->paged->active_classes_mask();
    if (is_decode && m->paged) {
      paged::take_pageable_stage(m);
      m->paged->trim_device_pool_after_decode_bind();
    } else if (!is_decode && plan->carried_prefill_bytes == 0 && m->paged &&
               m->paged->device_pool().free_bytes() > 0) {
      m->paged->trim_device_pool(0);
    }
    // Reclaim single-copy host spans freed by bind_active_class_objects() outside Request 1's TTFT:
    // enter_decode()/enter_prefill() ran before bind populated newly-resident single-copy objects and
    // released their host backing into HostSpanPool. On load (session_id == 0) return those one-time
    // load-staging granules immediately; on live sessions trim only when created bytes exceed the live
    // pinned ceiling / warm pool cap so warm phase-switch handles are retained.
    if (m->paged && m->paged->objects().pinned_span_idle_bytes() > 0) {
      if (plan->session_id == 0) {
        m->paged->trim_host_pool_reclaiming(0);
      } else {
        const size_t cur_outside_pin = m->paged->transfer_engine().total_accounted_pinned_bytes();
        const size_t tight_pin_cap =
            std::min(live_pinned_ceiling, m->paged->warm_pinned_cap(plan->pinned_peak_bytes));
        const size_t tight_pool_cap =
            (tight_pin_cap < std::numeric_limits<size_t>::max())
                ? (tight_pin_cap > cur_outside_pin ? (tight_pin_cap - cur_outside_pin) : 0)
                : std::numeric_limits<size_t>::max();
        if (tight_pool_cap < std::numeric_limits<size_t>::max() &&
            m->paged->host_pool().created_bytes() > tight_pool_cap) {
          const size_t active_lent = m->paged->active_host_lent_bytes();
          const size_t keep_idle = tight_pool_cap > active_lent ? (tight_pool_cap - active_lent) : 0;
          m->paged->trim_host_pool_reclaiming(keep_idle);
        }
      }
    }
    const paged::VmmStats vmm_after = m->paged->load_vmm_stats();
    if (is_decode) m->capturing_graphs = plan->round_graphs & (FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH);
    const auto pub_t4 = std::chrono::steady_clock::now();
    if (m->verbose) {
      const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
      // The load's own driver calls (inside load=[...]); vmm_calls counts the whole publish's, the binds and the trim
      // after the load included.
      const uint64_t map_g = vmm_load.map_granules - vmm_before.map_granules;
      const uint64_t unmap_g = vmm_load.unmap_granules - vmm_before.unmap_granules;
      const uint64_t acc_g = vmm_load.access_granules - vmm_before.access_granules;
      const double map_ms = vmm_load.map_ms - vmm_before.map_ms;
      const double unmap_ms = vmm_load.unmap_ms - vmm_before.unmap_ms;
      const double acc_ms = vmm_load.access_ms - vmm_before.access_ms;
      const double create_ms = vmm_load.create_ms - vmm_before.create_ms;
      const double release_ms = vmm_load.release_ms - vmm_before.release_ms;
      const auto& ld = m->paged->last_load_diag();
      const auto dev = m->paged->device_pool().usage();
      const auto pin = m->paged->host_pool().usage();
      const auto& transfers = m->paged->transfer_engine();
      const auto ts = transfers.staging_stats();
      std::fprintf(stderr, "flyx-cuda: staging totals limit=%zu transient=%zu peak=%llu redirect=%llu "
                           "ring_waits=%llu lease_wait_ns=%llu",
                   transfers.transient_pin_limit(), transfers.transient_pinned_bytes(),
                   (unsigned long long)ts.peak_transient_bytes, (unsigned long long)ts.ring_redirect_bytes,
                   (unsigned long long)ts.ring_slot_waits, (unsigned long long)ts.lease_wait_ns);
      for (size_t i = 0; i < ts.kReasons; ++i) {
        std::fprintf(stderr, " %s=%llu", paged::staging_fallback_name(paged::StagingFallback(i)),
                     (unsigned long long)ts.unstaged_bytes[i]);
      }
      std::fputc('\n', stderr);
      std::fprintf(stderr,
                   "flyx-cuda: publish bytes device=%d epoch=%llu session=%llu phase=%u walk=%llu budget=%llu limit=%zu "
                   "required_arena=%zu outside=%zu mapped=%zu lent=%zu idle=%zu pinned_lent=%zu pinned_idle=%zu "
                   "transfer=%zu stage=%zu evicting=%llu held=%zu\n",
                   m->paged->device_pool().device(), (unsigned long long)m->paged->backing_epoch(),
                   (unsigned long long)plan->session_id, phase,
                   (unsigned long long)plan->held_peak_bytes, (unsigned long long)plan->device_budget_bytes,
                   ld.device.limit, ld.device.required_arena, ld.device.outside_arena,
                   m->paged->stream_arena_mapped_bytes(),
                   dev.lent, dev.idle, pin.lent, pin.idle, m->paged->transfer_engine().total_accounted_pinned_bytes(),
                   m->paged->executor().stage_ring_bytes(), (unsigned long long)ld.async_evict_bytes,
                   m->paged->objects().stream_arena_held_bytes());
      std::fprintf(stderr,
                   "flyx-cuda: paged publish (phase=%u): total=%.2f ms (drain=%.2f load=%.2f "
                   "[map=%llu g/%.2f unmap=%llu g/%.2f acc=%llu g/%.2f create=%.2f rel=%.2f | "
                   "lay=%.1f hz=%zu(%.0fM) ret=%zu/%.1f aev=%zu(%.0fM:pin=%.0fM,pg=%.0fM,seg=%zu)/%.2f "
                   "promo=%zu(%.0fM) reloc=%zu(%.0fM)/%.1f stepC=%zu(%.0fM)/%.1f retier=%.1f swb=%.1f sring=%.1f] "
                   "bind=%.2f trim=%.2f%s) publish vmm_calls map/unmap/access=%llu/%llu/%llu\n",
                   phase, ms(pub_t0, pub_t4), ms(pub_t0, pub_t1), ms(pub_t1, pub_t2),
                   (unsigned long long)map_g, map_ms, (unsigned long long)unmap_g, unmap_ms,
                   (unsigned long long)acc_g, acc_ms, create_ms, release_ms,
                   ld.layout_ms, ld.high_zone_surviving_count,
                   double(ld.high_zone_surviving_bytes) / double(1ull << 20),
                   ld.retire_count, ld.retire_d2h_ms,
                   ld.async_evict_count, double(ld.async_evict_bytes) / double(1ull << 20),
                   double(ld.async_evict_pinned_bytes) / double(1ull << 20),
                   double(ld.async_evict_pageable_bytes) / double(1ull << 20),
                   ld.async_evict_segments, ld.async_evict_arm_ms,
                   ld.promoted_in_place_count, double(ld.promoted_in_place_bytes) / double(1ull << 20),
                   ld.reloc_count, double(ld.reloc_bytes) / double(1ull << 20), ld.reloc_d2h_ms,
                   ld.stepc_count, double(ld.stepc_bytes) / double(1ull << 20), ld.stepc_h2d_ms,
                   ld.retier_ms, ld.scratch_wb_ms, ld.stage_ring_ms,
                   ms(pub_t2, pub_t3), ms(pub_t3, pub_t4), ld.weights_stayed ? " weights=stay" : "",
                   (unsigned long long)(vmm_after.map_calls - vmm_before.map_calls),
                   (unsigned long long)(vmm_after.unmap_calls - vmm_before.unmap_calls),
                   (unsigned long long)(vmm_after.access_calls - vmm_before.access_calls));
    }
    return 0;
  } catch (const std::exception& e) {
    if (m && m->paged) {
      if (!paged::has_paged_weights(m)) {
        m->paged->clear();
        paged::on_paged_plan_cleared(m);
      } else {
        if (m->verbose) {
          size_t fr_c = 0, tot_c = 0;
          const cudaError_t me = cudaMemGetInfo(&fr_c, &tot_c);
          if (me != cudaSuccess) (void)cudaGetLastError();
          std::fprintf(stderr,
                       "flyx-cuda: %s failed (%s): dev_pool=%.1f/%.1fM (free=%.1fM) host_pool=%.1f/%.1fM "
                       "sring=%.1fM cudaMemGetInfo=%d(free=%.1fM)\n",
                       op, e.what(),
                       double(m->paged->device_pool().lent_bytes()) / double(1 << 20),
                       double(m->paged->device_pool().created_bytes()) / double(1 << 20),
                       double(m->paged->device_pool().free_bytes()) / double(1 << 20),
                       double(m->paged->host_pool().lent_bytes()) / double(1 << 20),
                       double(m->paged->host_pool().created_bytes()) / double(1 << 20),
                       double(m->paged->executor().stage_ring_bytes()) / double(1 << 20),
                       int(me), double(fr_c) / double(1 << 20));
        }
        m->paged->reclaim_emergency_pinned_memory(size_t(256) << 20);
        try {
          if (m->paged->device_pool().free_bytes() > 0) m->paged->device_pool().trim(0);
        } catch (...) {
        }
        try {
          m->paged->fill_live_host_tier(plan->objects, plan->n_objects, plan->out_object_host_tier);
        } catch (...) {
        }
        // release_pageable_stage() quiesced the decode dense ring ahead of enter_decode/enter_prefill; re-arm the
        // surviving decode plan's ring so subsequent rounds and seq_size() dry captures still have an active ring.
        paged::restore_decode_dense_ring_after_failed_publish(m);
      }
    }
    const int rc = fail_exception(e, std::string(op) + ": ");
    return rc == -1 && dynamic_cast<const OutOfHostMemory*>(&e) ? FLYX_ERR_HOST_OOM : rc;
  }
}

static int enter_prefill(flyx_bmodel* m, const flyx_res_pass_plan* plan) {
  return enter_pass_plan(m, plan, /*is_decode=*/false);
}

static int enter_decode(flyx_bmodel* m, const flyx_res_pass_plan* plan) {
  return enter_pass_plan(m, plan, /*is_decode=*/true);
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
    prefill_workspace_minimum,  // ABI 113: runtime/state.cpp, forced-split, load-made 8-bit and decode-once floors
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
