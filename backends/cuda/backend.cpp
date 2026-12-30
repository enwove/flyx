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
#include "backends/common/residual_rule.h"
#include "backends/cuda/backend.h"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/runtime/paged/class_bindings.h"
#include "backends/cuda/runtime/paged/kept_state.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/loader/draft_experts.h"
#include "backends/cuda/runtime/module_loading.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/regions/layers.h"
#include "core/interfaces/memory_policy.h"
#include "core/interfaces/options.h"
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
  device_room(bytes, kPagedFloor);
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

// Whether the model's NVFP4 weights take NVFP4 inputs in passes of more than 16 rows (FLYX_ACT_NVFP4_BF16: the W4A4
// kernels), on a device that has those kernels.  The prefill GEMMs pick them by K (gemm_prefill.cu w4a4: K a multiple
// of 128, their tile), so where any 2D NVFP4 weight takes them every one of such a K does, and the others (another K,
// which those kernels do not take) take bf16 ones; 3D expert stacks take what their kernels give them (FLYX_ACT_FORMAT,
// option moe_nvfp4).  A contract this backend cannot compute fails here rather than turning into another one.
bool nvfp4_inputs(const flyx_model_desc& desc, bool* on, std::string* err) {
  constexpr int64_t kTile = 128;
  int with = 0;
  const flyx_tensor_view* bf16_in_tile = nullptr;  // a 2D NVFP4 weight of such a K without NVFP4 inputs
  for (int i = 0; i < desc.n_weights; ++i) {
    const flyx_weight& w = desc.weights[i];
    if (!w.t || (w.t->dtype != FLYX_DT_NVFP4 && w.t->dtype != FLYX_DT_GGML_NVFP4)) continue;
    if (w.activations != FLYX_ACT_NVFP4_BF16) {
      if (w.t->ndim == 2 && w.t->shape[1] % kTile == 0 && !bf16_in_tile) bf16_in_tile = w.t;
      continue;
    }
    ++with;
    if (w.t->ndim != 2 || w.t->shape[1] % kTile)
      return *err = std::string(w.t->name) + ": NVFP4 inputs need K a multiple of 128 (asked for with --activations "
                    "nvfp4; left unset, such matrices take bf16 inputs)", false;
  }
  if (with && bf16_in_tile)
    return *err = std::string(bf16_in_tile->name) + ": bf16 inputs beside NVFP4 weights of NVFP4 inputs, at a K the "
                  "W4A4 kernels take (they pick by K: one K, one way)", false;
  if (with && !gemm_w4a4_supported())
    return *err = "the model's NVFP4 weights take NVFP4 inputs, which this device or build cannot compute (they need "
                  "the FP4 tensor cores of sm_120a: RTX 50 series, RTX PRO Blackwell; leave --activations unset for bf16 "
                  "inputs here, or use --activations bf16)", false;
  *on = with > 0;
  return true;
}

bool mxfp4_pass_moe(const flyx_model_desc& desc, const flyx_moe_block& f, bool packed_blocks) {
  auto mxfp4 = [&](int32_t w) {
    return w >= 0 && w < desc.n_weights && desc.weights[w].t && desc.weights[w].t->dtype == FLYX_DT_GGML_MXFP4 &&
           desc.weights[w].t->ndim == 3;
  };
  return packed_blocks && f.act == FLYX_MOE_SWIGLU_OAI && !f.separate_gate_up &&
         (f.gate_up >= 0 ? mxfp4(f.gate_up) : mxfp4(f.gate) && mxfp4(f.up)) && mxfp4(f.down);
}

bool mxfp4_inputs(const flyx_model_desc& desc, bool packed_blocks, std::string* err) {
  // The experts of the MoE blocks the MXFP4 expert pass kernels take (mxfp4_pass_moe, the packing apart: said below)
  std::vector<char> pass_experts(size_t(std::max(0, desc.n_weights)), 0);
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (b.kind != FLYX_BLOCK_MOE || !mxfp4_pass_moe(desc, b.moe, true)) continue;
    for (const int32_t w : {b.moe.gate_up, b.moe.gate, b.moe.up, b.moe.down})
      if (w >= 0 && w < desc.n_weights) pass_experts[size_t(w)] = 1;
  }
  for (int i = 0; i < desc.n_weights; ++i) {
    const flyx_weight& w = desc.weights[i];
    const bool mxfp8 = w.activations == FLYX_ACT_MXFP8 || w.activations == FLYX_ACT_MXFP8_Q8;
    if (!w.t || (w.activations != FLYX_ACT_BF16 && !mxfp8)) continue;
    const char* what = w.activations == FLYX_ACT_BF16 ? "bf16" : "MXFP8";
    if (w.t->dtype != FLYX_DT_GGML_MXFP4 || w.t->ndim != 3)
      return *err = std::string(w.t->name) + ": " + what + " inputs on CUDA are MXFP4 experts' alone", false;
    if (!pass_experts[size_t(i)])
      return *err = std::string(w.t->name) + ": " + what + " inputs on CUDA are gpt-oss's MXFP4 experts' alone (the "
                    "clamped SwiGLU, gate and up stacked), which the MXFP4 expert pass kernels take; this model's "
                    "MXFP4 experts take the GGML blocks' expert kernels, whose inputs are 8-bit (--activations q8)",
             false;
    if (!packed_blocks)
      return *err = std::string(w.t->name) + ": " + what + " inputs on MXFP4 experts kept packed alone (the option "
                    "blocks=bf16 decodes them, whose kernels take float32 inputs)", false;
    if (mxfp8 && !moe_mxfp4_mxfp8_supported())
      return *err = "MXFP8 inputs need block-scaled tensor cores this device or build does not have (sm_120)", false;
  }
  return true;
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

bool resolve_tuning(BackendOptions* r, std::string* why) {
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, kBackendDevice) != cudaSuccess) {
    cudaGetLastError();
    return *why = "cannot query device 0", false;
  }
  const int dev_cc = prop.major * 10 + prop.minor, code_cc = compiled_arch();
  r->kernels.tuning_arch = 0;
  if (r->tuning_defaults) {
    r->kernels.tuning = -1;
  } else if (!r->tuning_table.empty()) {
    r->kernels.tuning = gemm_tuning_named(r->tuning_table.c_str());
    if (r->kernels.tuning < 0)
      return *why = "options: no tuning table named \"" + r->tuning_table + "\" (" + gemm_tuning_names() + ")", false;
    if (!gemm_tuning_compiled_for(r->kernels.tuning, code_cc))
      return *why = "options: tuning table \"" + r->tuning_table + "\" is not compiled for loaded sm_" +
                    std::to_string(code_cc) + " code in this release build",
             false;
  } else {
    r->kernels.tuning = gemm_tuning_auto(prop.name, dev_cc, code_cc, &r->kernels.tuning_arch);
  }
  return true;
}

void take_table_counts(BackendOptions* r) {
  const int own = own_table(r->kernels);
  int round_far = 0, far_pairs = 0;
  gemm_tuning_attn_far(own, &round_far, &far_pairs);
  if (!r->attn_round_far_given) r->kernels.attn_round_far = round_far;
  if (!r->attn_far_pairs_given) r->kernels.attn_far_pairs = far_pairs;
  if (const int n = gemm_tuning_guess_experts(own); n > 0 && !r->guess_k_given) r->kernels.guess_k = n;
  if (const int n = gemm_tuning_prefetch_experts(own); n > 0 && !r->prefetch_k_given) r->kernels.prefetch_k = n;
  if (!r->round_wide_given) r->kernels.round_wide = gemm_tuning_round_wide(own);
  r->kernels.rel_wide_least = gemm_tuning_rel_round_wide_least(own);
  r->kernels.round_sandwich_q8 = gemm_tuning_round_sandwich_q8(own);
  r->kernels.hc_down_slices = gemm_tuning_hc_down_slices(own);
  r->kernels.hc_up_rows4 = gemm_tuning_hc_up_rows4(own);
  r->kernels.moe_gu_units2 = gemm_tuning_moe_gu_units2(own);
  r->kernels.selector_pairs = gemm_tuning_selector_pairs(own);
  if (!r->select_loads16_given) r->kernels.select_loads16 = gemm_tuning_select_loads16(own);
  gemm_tuning_loop_gate(own, &r->kernels.loop_gate_two, &r->kernels.loop_gate_four);
  if (!r->ahead_blocks_given) r->kernels.ahead_blocks = gemm_tuning_ahead_blocks(own);
  if (!r->side_ahead_given) r->side_ahead = gemm_tuning_side_ahead(own);
  if (!r->scatter_ahead_given) r->scatter_ahead = gemm_tuning_scatter_ahead(own);
  if (!r->gdn_ahead_blocks_given) r->kernels.gdn_ahead_blocks = gemm_tuning_gdn_ahead_blocks(own);
  if (!r->mixer_ahead_blocks_given) r->kernels.mixer_ahead_blocks = gemm_tuning_mixer_ahead_blocks(own);
  if (!r->head_screen_given) r->head_screen = gemm_tuning_head_screen(own);
  if (!r->context_beside_given) r->kernels.context_beside = gemm_tuning_context_beside(own);
}

// Whether a model's head scores a wide round's rows at once: the round GEMM of every head block of the model, a
// drafter's own head among them, is its packed blocks' with inputs in 8 bits (head_gemm), whose launches take a
// wide round's rows (gemm_blocks_staged).
static bool head_scores_wide(const flyx_bmodel* m) {
  for (const Block& b : m->blocks)
    if (const auto* h = std::get_if<HeadBlock>(&b))
      if (!h->wb.data || !h->wb.q8) return false;
  return true;
}

// Whether a description has a relative attention with an adapter on one of its linears (flyx_rel_attn_block::lora).
static bool rel_adapters(const flyx_model_desc& d) {
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_REL_ATTN)
      for (const flyx_lora& l : d.blocks[i].rel_attn.lora)
        if (l.rank > 0) return true;
  return false;
}

// The rows of a wide round a model's head scores at once: the round's widest where its head scores a wide round's
// rows at once; else 16, the head 16 rows at a time.
static int head_wide_rows(const flyx_bmodel* m) {
  return m->wide_rows > FLYX_MAX_ROWS && head_scores_wide(m) ? m->wide_rows : FLYX_MAX_ROWS;
}

// The rows a model's passes and rounds size their buffers by, from its bound blocks (their weights placed or not:
// bind.cpp bind_unplaced): what the kernels need of a row (row_needs, 8-bit inputs as the file declares them), the
// passes' alignment, the rounds' widest rows, and those of them the head scores at once.
void settle_rows(flyx_bmodel* m, const flyx_model_desc& d, std::optional<uint64_t> free_after_weights) {
  const flyx_model_desc* desc = &d;
  m->need = row_needs(m);
  for (int i = 0; i < desc->n_weights; ++i)
    m->need.q8 = m->need.q8 || desc->weights[i].activations == FLYX_ACT_Q8 ||
                 desc->weights[i].activations == FLYX_ACT_MXFP8_Q8;
  // Prefill passes must start at multiples of the chunk to reproduce a longer pass (numerics.md: K).  A gated delta
  // product's pass runs the chunks (gdp_chunk, under fusion=0 gdn_chunk) on u rows a token from position u pos0: a
  // chunk boundary exactly where pos0 is one (u 3, coprime to the chunk).
  bool chunked = !m->states.gdn.empty();
  for (const GdnDims& gd : m->states.gdn) chunked = chunked && gdn_chunk_takes(gd.one_update());
  m->prefill_align = chunked ? gdn_chunk_align() : 1;
  // Wide lookup rounds (up to FLYX_MAX_WIDE_ROWS rows, every row the 1..16-row bits): wide=1, or wide=auto where
  // every projection of the stack is NVFP4 (17..64-row GEMMs that read the weights once) and 24 GB of the GPU stay
  // free for the sequences' wider round buffers.
  if (m->opt.wide != 1) {
    size_t free_b = 0, total_b = 0;
    const bool have_free =
        free_after_weights ? (free_b = size_t(*free_after_weights), true) : gpu_memory(&free_b, &total_b);
    const bool roomy = have_free && free_b >= size_t(24) * 1000000000;
    if (m->opt.wide == 2 || (m->need.fp4 && roomy)) m->wide_rows = FLYX_MAX_WIDE_ROWS;  // RowNeeds::fp4
  }
  m->head_once_rows = head_wide_rows(m);
  m->kept_tap_rows = m->opt.kernels.kept_taps && m->drafters.dflash_block() >= 0 ? 4 * m->wide_rows : 0;
}

static void advance_placement_epoch(flyx_bmodel& model) {
  static std::atomic<uint64_t> epoch{0};
  model.opened_epoch.store(epoch.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}

static int open_model_impl(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  if (!out) return fail("missing model output");
  *out = nullptr;
  if (device_lost()) return fail_device_lost();
  set_commit_room_verbose(opts && opts->verbose);
  std::shared_ptr<DraftExperts> held_draft_experts;  // the model keeps them (flyx_bmodel::draft_experts)
  DraftExperts* draft_blocks = nullptr;               // theirs, released once bind has copied them
  if (!desc || desc->n_weights < 0 || (desc->n_weights && !desc->weights) || desc->n_blocks < 0 ||
      (desc->n_blocks && !desc->blocks))
    return fail("invalid model tables");
  // The rules over the description (backends/common/abi_checks.h), before anything else reads it.
  if (std::string why; !keeps_mode_rules(*desc, &why)) return fail(why);
  std::unique_ptr<flyx_bmodel> m;
  {
    BackendOptions resolved;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, kBackendDevice);
    std::string err;
    int auto_from = -1;  // flyx_bmodel::auto_from, the switch the open locks (the model is built from the options)
    if (opts) {
      if (opts->lock_auto_from) auto_from = std::max(0, opts->auto_from);
      resolved.vision = opts->vision_device;
      resolved.vision_quant = opts->vision_quant;
      if (opts->draft_weights == FLYX_DRAFT_WEIGHTS_NVFP4)
        resolved.draft_weights = interfaces::DraftWeightsMode::kNvfp4;
      else if (opts->draft_weights == FLYX_DRAFT_WEIGHTS_Q8)
        resolved.draft_weights = interfaces::DraftWeightsMode::kQ8;
      else if (opts->draft_weights == FLYX_DRAFT_WEIGHTS_EXACT)
        resolved.draft_weights = interfaces::DraftWeightsMode::kExact;
      else
        resolved.draft_weights = interfaces::DraftWeightsMode::kAuto;
      resolved.kernels.flash_fp8 = opts->prompt_attention == FLYX_PROMPT_ATTENTION_E4M3;  // flash_fp8= wins
      resolved.kernels.moe_pass_mxfp8 = opts->prompt_experts == FLYX_PROMPT_EXPERTS_MXFP8;  // moe_pass_mxfp8= wins
    }
    if (!resolve_options(opts ? opts->options : nullptr, &resolved, &err)) return fail("options: " + err);
    const std::string_view options = opts && opts->options ? opts->options : "";
    const auto path = interfaces::backend_opt_get(options, "expert_path");
    // expert_path=exact, which names no processor, only the GPU's bits, is the mapped path on latent experts.  An
    // option that hands experts to the CPU is refused on a model whose experts it cannot compute.
    if (path == "exact" && latent_experts(*desc)) resolved.expert_path = int(ExpertPath::mapped);
    if (resolved.expert_path == int(ExpertPath::hybrid)) {
      const std::string why = cpu_path_refusal(*desc, resolved.packed_blocks);
      if (!why.empty()) return fail(why + ". Use expert_path=mapped instead of expert_path=hybrid.");
    }
    audit::start(resolved.alloc_audit.c_str());
    // Draft-only experts held in fewer bits: everything below (the estimate, the plan, bind) reads their new views.
    try {
      auto de = std::make_shared<DraftExperts>();
      // draft_experts=auto: the smaller type where the device is short of room for the raw weights and 2 GiB beside
      // them (the plan then sheds target experts for the drafter).
      bool sheds_experts = false;
      if (resolved.draft_experts < 0) {
        uint64_t raw_weights = 0;
        for (int i = 0; i < desc->n_weights; ++i)
          if (desc->weights[i].t) raw_weights += desc->weights[i].t->nbytes;
        size_t free_b = 0, total_b = 0;
        const bool ok_mem = gpu_memory(&free_b, &total_b);
        cudaGetLastError();
        sheds_experts = ok_mem && (raw_weights >= free_b || free_b - raw_weights < (uint64_t(2) << 30));
      }
      const double t0 = load_clock();
      if (draft_experts(*desc, resolved, sheds_experts, true, de.get())) {
        desc = &de->desc;
        if (opts && opts->verbose)
          std::fprintf(stderr,
                       "flyx-cuda: draft-only experts: %d tensors, %.0f MiB as stored -> %.0f MiB as %s (%.2f s)\n",
                       de->tensors, double(de->file_bytes) / (1 << 20), double(de->held_bytes) / (1 << 20),
                       de->dtype == FLYX_DT_GGML_Q4_K ? "Q4_K" : "IQ4_XS", load_clock() - t0);
        draft_blocks = de.get();
        held_draft_experts = std::move(de);
      }
    } catch (const std::exception& e) {
      return fail_exception(e, "open_model: draft-only experts: ");
    }
    if (opts) {  // the core's CPU ledger (ABI 69): what the CPU pools take, and the machine's CPU
      resolved.cpu_cap = opts->cpu_cap;
      resolved.cpu_brand = opts->cpu_brand ? opts->cpu_brand : "";
      resolved.cpu_quota_milli = opts->cpu_quota_milli;
      resolved.round_rows = opts->round_rows > 0 ? opts->round_rows : 1;
    }
    std::string nvfp4_decode;
    resolve_nvfp4_decode(*desc, &resolved, &nvfp4_decode);
    if (!nvfp4_inputs(*desc, &resolved.kernels.prefill_fp4, &err)) return fail(err);
    if (resolved.embed == 0) {
      // embed=auto: host memory frees the table's GPU memory for a few kilobytes of reads a token; where 32 GB stay
      // free after the weights the memory is not missed, and a prefill pass reads its rows faster on the GPU (the
      // 27B's 4096 rows: 2.6 ms over PCIe on the RTX PRO 6000).
      uint64_t weights = 0;
      for (int i = 0; i < desc->n_weights; ++i)
        if (desc->weights[i].t) weights += desc->weights[i].t->nbytes;
      size_t free_b = 0, total_b = 0;
      const bool roomy = gpu_memory(&free_b, &total_b) && free_b > weights &&
                         free_b - weights >= size_t(32) * 1000000000;
      cudaGetLastError();
      resolved.embed = roomy ? 2 : 1;
    }
    int ple_placement = FLYX_PLE_AUTO;
    uint64_t ple_hot_bytes = 0;
    for (int i = 0; i < desc->n_blocks; ++i)
      if (desc->blocks[i].kind == FLYX_BLOCK_PLE) {
        ple_placement = opts ? opts->ple_placement : FLYX_PLE_AUTO;
        ple_hot_bytes = opts ? opts->ple_hot_bytes : 0;
        if (ple_placement == FLYX_PLE_AUTO) {
          size_t free_b = 0, total_b = 0;
          if (!gpu_memory(&free_b, &total_b) && cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            cudaGetLastError();
            free_b = total_b = 0;
          }
          uint64_t raw_weights = 0;
          for (int w = 0; w < desc->n_weights; ++w)
            if (desc->weights[w].t) raw_weights += desc->weights[w].t->nbytes;
          const flyx_tensor_view* pt = desc->weights[desc->blocks[i].ple.table].t;
          const bool file_backed = pt && pt->read_at != nullptr;
          // Off the device: whole on the host where it fits the room the core gives the load (0: unknown, none), else
          // read from its file through a row cache of ple_hot_bytes (FLYX_PLE_DISK), as the estimate places it.
          if (free_b > raw_weights && free_b - raw_weights >= (uint64_t(4) << 30))
            ple_placement = FLYX_PLE_GPU;
          else
            ple_placement = interfaces::host_ple_placement(pt ? pt->nbytes : 0, file_backed,
                                                           opts ? opts->ple_host_room : 0, ple_hot_bytes);
        }
        break;
      }
    if (!mxfp4_inputs(*desc, resolved.packed_blocks, &err)) return fail(err);
    if (resolved.vision == FLYX_VISION_DEV_AUTO) {
      size_t free_b = 0, total_b = 0;
      if (!gpu_memory(&free_b, &total_b) && cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        free_b = 0;
      }
      resolved.vision = resolve_vision_device(*desc, resolved, free_b, nullptr);
    }
    // FP8 tensor cores whose e4m3 sums are float32's: sm_90 and later.  Ada's (sm_89: L4, L40S) sum in fewer bits:
    // attention with q in e4m3 came out about 50 times past the op test's tolerance (relative error up to 1.5e-3
    // against 2e-5), where H100 and B200 held it.  Without them rows_attention_q=fp8 sums the same e4m3 query
    // vector on the binary16 tensor cores (attention_rows.cu). And the loaded code must have them.
    const int dev_cc = prop.major * 10 + prop.minor;
    const int code_cc = compiled_arch();
    resolved.kernels.fp8_mma = dev_cc >= 90 && code_cc >= 89;
    // FP8 tensor cores summing in binary16 (prompt attention, flash_fp8): sm_89 and later.
    resolved.kernels.flash_fp8 = resolved.kernels.flash_fp8 && dev_cc >= 89 && code_cc >= 89;
    resolved.kernels.moe_pass_mxfp8 = resolved.kernels.moe_pass_mxfp8 && moe_mxfp4_mxfp8_supported();
    // The GPU's own table, else its architecture's, unless the options name one or none.
    if (!resolve_tuning(&resolved, &err)) return fail(err);
    const int grid_rows = std::min(prop.maxGridSize[1], prop.maxGridSize[2]);
    if (!resolved.pdl_given) resolved.kernels.pdl = gemm_tuning_pdl(resolved.kernels.tuning);
    take_table_counts(&resolved);
    // The far key tiles of a round's row (attn_round_far) change the bits of the rows that take them, and a table
    // names its count with the accuracy held on the model as its file has it.  A stack with an adapter on a relative
    // attention's linears, which the tiles' queries and keys come from, takes the table's count by the option alone:
    // without it every key of its rounds' rows stays in the float32 kernel.
    const int far_table = resolved.kernels.attn_round_far;
    if (!resolved.attn_round_far_given && far_table > 0 && rel_adapters(*desc)) resolved.kernels.attn_round_far = 0;
    m = std::make_unique<flyx_bmodel>(std::move(resolved));
    m->prefill_launch_rows = grid_rows;
    m->draft_experts = std::move(held_draft_experts);
    m->auto_from = auto_from;
    m->ple_placement = ple_placement;
    m->ple_unpinned_file =
        m->opt.ple_unpinned >= 0 ? m->opt.ple_unpinned == 1 : !opts || opts->ple_placement == FLYX_PLE_AUTO;
    m->ple_hot_bytes = ple_hot_bytes;
    m->verbose = opts ? opts->verbose : 0;
    static_assert(int32_t(flyx::kv_storage::KvFormat::binary16) == 0 &&
                  int32_t(flyx::kv_storage::KvFormat::fp8) == 1 &&
                  int32_t(flyx::kv_storage::KvFormat::nvfp4) == 2);
    const int32_t kv_fmt = opts ? opts->kv_format : 0;
    if (kv_fmt < 0 || kv_fmt > int32_t(flyx::kv_storage::KvFormat::nvfp4))
      return fail("cuda: unknown kv_format " + std::to_string(kv_fmt));
    m->kv_format = static_cast<flyx::kv_storage::KvFormat>(kv_fmt);
    m->max_ctx = opts ? opts->max_ctx : 0;
    m->graph_prices = graph_prices(dev_cc);
    if (const char* late = module_loading_warning()) {
      static std::once_flag told;  // once a process: every load of it runs on the same count
      std::call_once(told, [late] { std::fprintf(stderr, "flyx-cuda: %s\n", late); });
    }
    if (m->verbose) {
      const std::string table = gemm_tuning_label(m->opt.kernels.tuning, m->opt.kernels.tuning_arch, dev_cc);
      std::fprintf(stderr, "flyx-cuda: options %s; tuning table %s\n", describe(m->opt).c_str(), table.c_str());
      if (!nvfp4_decode.empty()) std::fprintf(stderr, "flyx-cuda: NVFP4 decode %s\n", nvfp4_decode.c_str());
      // (tests/e2e/inkling2_test.cpp reads this line)
      if (far_table != m->opt.kernels.attn_round_far)
        std::fprintf(stderr,
                     "flyx-cuda: attn_round_far=0: a relative attention with adapters takes the table's far key tiles "
                     "(attn_round_far=%d) by the option alone\n",
                     far_table);
      std::fprintf(stderr, "flyx-cuda: kernel modules loaded with %s\n", configure_module_loading());
    }
  }
  // The kernels' hard limits, before anything is allocated for the model.
  if (std::string why; !kernel_limits(*desc, &m->prefill_launch_rows, &why)) return fail(why);
  double t[5] = {load_clock(), 0, 0, 0, 0};  // the load's steps, for its report
  try {
    CK(cudaSetDevice(kBackendDevice));
    if (m->opt.strata_copy_timing && !m->opt.strata_copy_chunks) {
      const auto timing = copy_ring_timing(kCopyChunksAuto);
      if (m->verbose && timing.bytes_per_ms > 0)
        std::fprintf(stderr, "flyx-cuda: copy timing %.1f GB/s, %.2f us per added node, %.0f%% overlap\n",
                     timing.bytes_per_ms / 1e6, 1000 * timing.extra_node_ms, 100 * timing.overlap);
    }
    CK(cudaFree(nullptr));  // the context, here rather than in the first upload
    t[1] = load_clock();
    {
      struct Reads {  // the core's, for bind's copies only
        flyx_bmodel* m;
        ~Reads() { m->file_reads = nullptr; }
      } reads{m.get()};
      m->file_reads = opts ? opts->file_reads : nullptr;
      bind_skeleton(m.get(), *desc);
    }
    m->res16 = flyx::backends::residual_in_bf16(*desc);
    if (m->verbose)
      std::fprintf(stderr, "flyx-cuda: prefill passes of more than 16 rows keep the residual in %s\n",
                   m->res16 ? "bf16" : "float32");
    std::string why;
    for (const Block& b : m->blocks)
      if (!supported(m.get(), b, &why)) return fail(why);
    t[2] = load_clock();
    settle_rows(m.get(), *desc);
    // The probes of the sm_120a prompt GEMMs load their kernels' code (CUDA loads a kernel's at its first use): here,
    // not in the first prompt.
    if (m->need.q8 && m->opt.kernels.q8_tma) {
      gemm_q8_0_tma_supported();
      if (m->opt.kernels.i8_row) gemm_i8_row_tma_supported();
    }
    init_qsa_stage_shape(m.get());
    alloc_batch(m.get());
    CK(create_event_flags(&m->prefill_ev, cudaEventDisableTiming));
    t[3] = load_clock();
    CK(cudaDeviceSynchronize());
    t[4] = load_clock();
  } catch (const OutOfDeviceMemory& e) {
    // Not the free memory at the start: on Windows that leaves out what other programs hold until the GPU runs short.
    // Past the free memory, what this process holds (the weights so far and its CUDA runtime) where the system says,
    // else the weights so far: the rest is other programs'.  Sample before releasing partial allocations.
    size_t free = 0, total = 0;
    const bool mem_ok = gpu_memory(&free, &total) && total > 0;
    const size_t process = gpu_process_memory();
    const size_t held = m->bytes;
    // From the description: a drafter's layers may come before its block, and run out of memory before it is bound.
    // Read before m.reset(): with draft-only experts desc is the description they hold, and the model owns it.
    bool drafter = false;
    for (int i = 0; i < desc->n_blocks; ++i)
      for (int k : {FLYX_BLOCK_MTP, FLYX_BLOCK_KV_SHARED_MTP, FLYX_BLOCK_DFLASH2, FLYX_BLOCK_DFLASH2_LAYER,
                    FLYX_BLOCK_DSPARK, FLYX_BLOCK_DSPARK_LAYER, FLYX_BLOCK_DSPINE, FLYX_BLOCK_DSPINE_LAYER,
                    FLYX_BLOCK_EAGLE4})
        drafter = drafter || desc->blocks[i].kind == k;
    m.reset();
    if (device_lost()) return fail_device_lost();
    if (std::string device; context_failed(&device)) return fail_exception(e, "uploading weights: ");
    const bool runtime_known = process > 0 && process >= held;
    const size_t own = runtime_known ? process : held;
    const size_t others = mem_ok && total > free && total - free > own ? total - free - own : 0;
    const bool has_others =
        others >= (runtime_known ? interfaces::kClosableOthersKnownBytes : interfaces::kClosableOthersUnknownBytes);
    char head[160] = "Not enough VRAM while loading weights.";
    if (has_others)
      std::snprintf(head, sizeof(head), "Not enough VRAM while loading weights: %.2f / %.2f GB used by other apps.",
                    others / 1e9, total / 1e9);
    else if (mem_ok)
      std::snprintf(head, sizeof(head), "Not enough VRAM while loading weights (%.2f GB GPU).", total / 1e9);
    const std::string advice =
        has_others
            ? std::string("Close other apps") + (drafter ? ", disable speculative decoding" : "") +
                  ", or use a smaller quantization."
            : (drafter ? "Disable speculative decoding or use a smaller quantization."
                       : "Use a smaller quantization.");
    return fail_oom(std::string(head) + " " + advice);
  } catch (const std::exception& e) {
    m.reset();
    return fail_exception(e, "uploading weights: ");
  }
  // Paged skeleton defers MTP MoE materialization to phase=2; keep requantized blocks alive until materialize.
  if (draft_blocks) {
    DraftExperts* db = draft_blocks;
    const bool verbose = m->verbose != 0;
    m->release_draft_blocks = [db, verbose]() {
      const uint64_t freed = db->release_blocks();
      if (verbose)
        std::fprintf(stderr,
                     "flyx-cuda: draft-only experts: %.0f MiB of re-quantized blocks released after materialize\n",
                     double(freed) / (1 << 20));
    };
  }
  if (m->verbose) {
    std::fprintf(stderr, "flyx-cuda: weights %.2f GB on the GPU", m->bytes / 1e9);
    if (m->vision_dev_bytes) std::fprintf(stderr, " (vision %.2f GB)", m->vision_dev_bytes / 1e9);
    if (m->host_bytes) {
      std::fprintf(stderr, ", %.2f GB in host memory", m->host_bytes / 1e9);
      if (m->vision_host_bytes && m->host_bytes > m->vision_host_bytes)
        std::fprintf(stderr, " (embedding + vision %.2f GB)", m->vision_host_bytes / 1e9);
      else if (m->vision_host_bytes)
        std::fprintf(stderr, " (vision)");
      else
        std::fprintf(stderr, " (the embedding)");
    }
    if (m->vision_disk_bytes) std::fprintf(stderr, ", %.2f GB on disk (vision)", m->vision_disk_bytes / 1e9);
    std::fprintf(stderr, "\n");
    std::fprintf(stderr,
                 "flyx-cuda: load %.2f s: the GPU's context %.2f s; skeleton %.2f s; round buffers %.2f s; sync %.2f s\n",
                 t[4] - t[0], t[1] - t[0], t[2] - t[1], t[3] - t[2], t[4] - t[3]);
  }
  advance_placement_epoch(*m);
  *out = m.release();
  return 0;
}

int open_model(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  return open_model_impl(desc, opts, out);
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
  // runner.cpp's late_copy)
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

static bool probe_layout_objects(flyx_bmodel* m, const flyx_res_layout& layout,
                                 std::vector<flyx_res_object>* probed_objects,
                                 std::vector<flyx_res_piece>* probed_resident_spans,
                                 std::vector<flyx_res_slot>* probed_resident_slots,
                                 flyx_res_layout* effective) {
  *effective = layout;
  if (!layout.objects || layout.n_objects == 0) return false;
  probed_objects->assign(layout.objects, layout.objects + layout.n_objects);
  paged::probe_packed_weight_bytes(m, probed_objects);
  effective->objects = probed_objects->data();
  std::unordered_map<int32_t, uint64_t> shrunk_bytes;
  for (uint32_t i = 0; i < layout.n_objects; ++i) {
    if ((*probed_objects)[i].bytes < layout.objects[i].bytes) {
      shrunk_bytes.emplace((*probed_objects)[i].id, (*probed_objects)[i].bytes);
    }
  }
  // Clip core-assigned resident slots alongside resident_spans so first-pack pool slots and fixed-VA checks match
  // the shrunken logical_bytes (shrinking a slot preserves alignment and cannot introduce slot overlaps).
  if (!shrunk_bytes.empty() && layout.resident && layout.n_resident > 0) {
    probed_resident_slots->assign(layout.resident, layout.resident + layout.n_resident);
    for (flyx_res_slot& slot : *probed_resident_slots) {
      const auto it = shrunk_bytes.find(slot.object);
      if (it != shrunk_bytes.end() && slot.bytes > it->second) slot.bytes = it->second;
    }
    effective->resident = probed_resident_slots->data();
  }
  if (!shrunk_bytes.empty() && layout.resident_spans && layout.n_resident_spans > 0) {
    probed_resident_spans->assign(layout.resident_spans, layout.resident_spans + layout.n_resident_spans);
    for (flyx_res_piece& fp : *probed_resident_spans) {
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
    effective->resident_spans = probed_resident_spans->data();
  }
  return true;
}

// The CPU threads the model's staging copies take beside the GPU's DMA: its DDR envelope's, once plan_facts measured it
// (0 before), for the placement or the passes that follow.
static void stage_beside_dma(flyx_bmodel* m) {
  std::lock_guard<std::mutex> lock(m->plan_rates_mu);
  m->paged->transfer_engine().set_stripes_beside_dma(size_t(threads_beside_gpu_reads(m->ddr)));
}

static int reserve_resources(flyx_bmodel* m, const flyx_res_layout* layout) {
  if (!m) return fail("reserve_resources: null model");
  if (!layout) return fail("reserve_resources: null layout");
  if (device_lost()) return fail_device_lost();
  if (!vmm_supported()) return fail("reserve_resources: CUDA VMM is not supported on this device");
  // Both locks are held through the handler: launch, prefill, rewind and checkpoint read the plan it clears under
  // residency_mu shared, and every other user of the direct K/V holds it gives back takes prefill_mu.
  std::unique_lock<std::shared_mutex> residency(m->residency_mu);
  std::lock_guard lock(m->prefill_mu);
  // Under the exclusive lock, so no graph captured beside the call (residency_mu shared) records the new value against
  // the layout it replaces.  A call refused before this point changes nothing bound.
  m->layout_gen.fetch_add(1, std::memory_order_relaxed);
  try {
    paged::ensure_runtime(m);
    if (paged::has_paged_weights(m) && m->paged->has_plan() && m->paged->plan_phase() != 3u) {
      drain_model_weight_streams(m);
    }
    const uintptr_t arena_va_before = reinterpret_cast<uintptr_t>(m->paged->objects().stream_arena_ptr());
    std::vector<flyx_res_object> probed_objects;
    std::vector<flyx_res_piece> probed_resident_spans;
    std::vector<flyx_res_slot> probed_resident_slots;
    flyx_res_layout effective{};
    probe_layout_objects(m, *layout, &probed_objects, &probed_resident_spans, &probed_resident_slots, &effective);
    m->paged->reserve(effective);
    const uintptr_t arena_va_after = reinterpret_cast<uintptr_t>(m->paged->objects().stream_arena_ptr());
    if (arena_va_before != 0 && arena_va_after != arena_va_before) {
      throw std::logic_error("reserve_resources: fixed DevicePool VA unexpectedly relocated");
    }
    if (layout->out_object_bytes && !probed_objects.empty()) {
      for (uint32_t i = 0; i < layout->n_objects; ++i) layout->out_object_bytes[i] = probed_objects[i].bytes;
    }
    if (layout->out_active_classes_mask) *layout->out_active_classes_mask = m->paged->active_classes_mask();
    return 0;
  } catch (const std::exception& e) {
    if (m && m->paged && !paged::has_paged_weights(m)) {
      m->paged->clear();
      paged::on_paged_plan_cleared(m);
    }
    return fail_exception(e, "reserve_resources: ");
  }
}

static int place_weights(flyx_bmodel* m, const flyx_res_layout* layout) {
  if (!m) return fail("place_weights: null model");
  if (!layout) return fail("place_weights: null layout");
  if (device_lost()) return fail_device_lost();
  if (!vmm_supported()) return fail("place_weights: CUDA VMM is not supported on this device");
  // Both locks are held through the handler, as in reserve_resources.
  std::unique_lock<std::shared_mutex> residency(m->residency_mu);
  std::lock_guard lock(m->prefill_mu);
  m->layout_gen.fetch_add(1, std::memory_order_relaxed);  // as in reserve_resources
  try {
    // ABI 114: core's reader for deferred expert packing, scoped strictly to this call.
    struct PackReads {
      flyx_bmodel* m;
      ~PackReads() { m->file_reads = nullptr; }
    } pack_reads{m};
    m->file_reads = layout->file_reads;
    paged::ensure_runtime(m);
    stage_beside_dma(m);
    if (paged::has_paged_weights(m) && m->paged->has_plan() && m->paged->plan_phase() != 2u) {
      drain_model_weight_streams(m);
    }
    try {
      paged::prepare_cpu_cold_experts(m, layout->objects, layout->n_objects, layout->cold_splits,
                                      layout->n_cold_splits, "place_weights");
    } catch (const std::exception& e) {
      return fail_exception(e, "place_weights: ");
    }
    if (auto* pool = m->cpu_workers()) pool->quiesce();
    const uintptr_t arena_va_before = reinterpret_cast<uintptr_t>(m->paged->objects().stream_arena_ptr());
    std::vector<flyx_res_object> probed_objects;
    std::vector<flyx_res_piece> probed_resident_spans;
    std::vector<flyx_res_slot> probed_resident_slots;
    flyx_res_layout effective{};
    probe_layout_objects(m, *layout, &probed_objects, &probed_resident_spans, &probed_resident_slots, &effective);
    m->paged->place(effective);
    const uintptr_t arena_va_after = reinterpret_cast<uintptr_t>(m->paged->objects().stream_arena_ptr());
    if (arena_va_before != 0 && arena_va_after != arena_va_before) {
      throw std::logic_error("place_weights: fixed DevicePool VA unexpectedly relocated");
    }
    paged::bind_active_class_objects(m, effective.cold_splits, effective.n_cold_splits);
    m->paged->fill_live_host_tier(effective.objects, effective.n_objects, effective.out_object_host_tier);
    paged::report_cpu_mlp_bytes(m, layout->objects, layout->n_objects, layout->out_object_cpu_mlp_bytes);
    if (layout->out_object_bytes && !probed_objects.empty()) {
      for (uint32_t i = 0; i < layout->n_objects; ++i) layout->out_object_bytes[i] = probed_objects[i].bytes;
    }
    if (layout->out_active_classes_mask) *layout->out_active_classes_mask = m->paged->active_classes_mask();
    return 0;
  } catch (const std::exception& e) {
    if (m && m->paged && !paged::has_paged_weights(m)) {
      m->paged->clear();
      paged::on_paged_plan_cleared(m);
    }
    return fail_exception(e, "place_weights: ");
  }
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
    paged::bind_active_class_objects(m, plan->cold_splits, plan->n_cold_splits);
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
    seq_commit,           // ABI 137: runtime/runner.cpp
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
