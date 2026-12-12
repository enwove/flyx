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
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/loader/draft_experts.h"
#include "backends/cuda/runtime/host_link.h"
#include "backends/cuda/runtime/module_loading.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/layer_ring.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "backends/cuda/regions/layers.h"
#include "core/interfaces/memory_policy.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace flyx::cuda {

thread_local std::string g_error;

void ck(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  if (e == cudaErrorMemoryAllocation) {
    (void)cudaGetLastError();  // not sticky: clear it
    const std::string msg = std::string(what) + ": " + cudaGetErrorString(e);
    if (what && std::strstr(what, "cudaHostAlloc")) throw OutOfHostMemory(msg);
    throw OutOfDeviceMemory(msg);
  }
  throw CudaError(std::string(what) + ": " + cudaGetErrorString(e));
}

// An ask in MiB, or in KiB below one (a W12 head's last parts are a few KB), a decimal below 10: not "0 MiB".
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

cudaError_t host_alloc_mapped(void** out, size_t bytes) {
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_cuda_host_alloc(out, bytes, cudaHostAllocMapped);
#else
  return cudaHostAlloc(out, bytes, cudaHostAllocMapped);
#endif
}

cudaError_t host_register_mapped(void* p, size_t bytes) {
#ifdef FLYX_TEST_DEVICE_ALLOC
  return test_cuda_host_register(p, bytes, cudaHostRegisterMapped);
#else
  return cudaHostRegister(p, bytes, cudaHostRegisterMapped);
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
#else
  const cudaError_t e = cudaMalloc(&p, bytes);
#endif
  if (e == cudaErrorMemoryAllocation) {
    cudaGetLastError();  // not sticky: clear it
    std::snprintf(m, sizeof(m), "out of GPU memory: %s asked, the driver refused it", asked(bytes).c_str());
    throw OutOfDeviceMemory(m);
  }
  CK(e);
  audit::alloc(p, bytes, "cudaMalloc", where);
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

int fail_exception(const std::exception& e, const std::string& what) {
  if (device_lost()) return fail_device_lost();
  std::string device;
  const bool bad_mapping = dynamic_cast<const InvalidDeviceMapping*>(&e) != nullptr;
  if (bad_mapping || context_failed(&device)) {
    {
      std::lock_guard<std::mutex> lock(g_device_lost_mu);
      if (g_device_lost_why.empty()) {
        if (bad_mapping)
          g_device_lost_why = "the GPU's CUDA address space could not be restored (" + what + e.what() +
                              "); restart flyx";
        else
          g_device_lost_why = "the GPU's CUDA context failed (" + device + ", first seen in: " + what + e.what() +
                              "); every later call on the GPU fails the same way: restart flyx";
      }
    }
    g_device_lost.store(true, std::memory_order_release);
    return fail_device_lost();
  }
  if (dynamic_cast<const CudaContextFatal*>(&e)) {
    {
      std::lock_guard<std::mutex> lock(g_device_lost_mu);
      if (g_device_lost_why.empty())
        g_device_lost_why = "the GPU's CUDA context failed (" + what + e.what() +
                            "); every later call on the GPU fails the same way: restart flyx";
    }
    g_device_lost.store(true, std::memory_order_release);
    return fail_device_lost();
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

// The models open_model opened and close_model has not closed yet (open_models_pinned).
namespace {
std::mutex g_open_models_mu;
std::vector<const flyx_bmodel*> g_open_models;

void note_open_model(const flyx_bmodel* m, bool open) {
  std::lock_guard<std::mutex> lock(g_open_models_mu);
  if (open) g_open_models.push_back(m);
  else g_open_models.erase(std::remove(g_open_models.begin(), g_open_models.end(), m), g_open_models.end());
}
}  // namespace

uint64_t open_models_pinned() {
  std::lock_guard<std::mutex> lock(g_open_models_mu);
  uint64_t held = 0;
  for (const flyx_bmodel* m : g_open_models) held += m->pinned_bytes.load(std::memory_order_relaxed);
  return held;
}

int no_sequence(const char* call) {
  return fail(std::string(call) + ": no sequence (seq_new failed or was not called)");
}

namespace {

bool parse_flag_val(const std::string& key, const std::string& val, bool* f, std::string* err) {
  if (val != "0" && val != "1") return *err = key + " takes 0 or 1, not \"" + val + "\"", false;
  *f = val == "1";
  return true;
}

bool parse_whole_val(const std::string& key, const std::string& val, int* v, std::string* err) {
  char* end = nullptr;
  const long long n = std::strtoll(val.c_str(), &end, 10);
  if (val.empty() || *end || n < 0 || n > INT_MAX)
    return *err = key + " takes a whole number, not \"" + val + "\"", false;
  *v = int(n);
  return true;
}

bool check_choice(const std::string& key, const std::string& val, std::initializer_list<const char*> allowed,
                  std::string* err) {
  for (const char* a : allowed)
    if (val == a) return true;
  *err = "bad value \"" + val + "\" for " + key;
  return false;
}

struct OptionSpec {
  const char* name;
  std::function<bool(const std::string& key, const std::string& val, BackendOptions* o, std::string* err)> parse;
  std::function<std::string(const BackendOptions& o, const BackendOptions& def)> describe;
};

template <class Member>
OptionSpec flag_opt(const char* name, Member ptr) {
  return {
      name,
      [ptr](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
        return parse_flag_val(key, val, &(o->*ptr), err);
      },
      [name, ptr](const BackendOptions& o, const BackendOptions& def) -> std::string {
        return o.*ptr != def.*ptr ? std::string(name) + (o.*ptr ? "=1" : "=0") : "";
      },
  };
}

OptionSpec kernel_flag_opt(const char* name, bool KernelOptions::*ptr) {
  return {
      name,
      [ptr](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
        return parse_flag_val(key, val, &(o->kernels.*ptr), err);
      },
      [name, ptr](const BackendOptions& o, const BackendOptions& def) -> std::string {
        return o.kernels.*ptr != def.kernels.*ptr ? std::string(name) + (o.kernels.*ptr ? "=1" : "=0") : "";
      },
  };
}

OptionSpec bool_choice_opt(const char* name, bool BackendOptions::*ptr, const char* on_name, const char* off_name) {
  return {
      name,
      [ptr, on_name, off_name](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
        if (!check_choice(key, val, {on_name, off_name}, err)) return false;
        o->*ptr = val == on_name;
        return true;
      },
      [name, ptr, on_name, off_name](const BackendOptions& o, const BackendOptions& def) -> std::string {
        return o.*ptr != def.*ptr ? std::string(name) + "=" + (o.*ptr ? on_name : off_name) : "";
      },
  };
}

template <class T>
OptionSpec kernel_bool_choice_opt(const char* name, T KernelOptions::*ptr, const char* on_name,
                                  const char* off_name) {
  return {
      name,
      [ptr, on_name, off_name](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
        if (!check_choice(key, val, {on_name, off_name}, err)) return false;
        o->kernels.*ptr = static_cast<T>(val == on_name);
        return true;
      },
      [name, ptr, on_name, off_name](const BackendOptions& o, const BackendOptions& def) -> std::string {
        return o.kernels.*ptr != def.kernels.*ptr ? std::string(name) + "=" + (o.kernels.*ptr ? on_name : off_name)
                                                  : "";
      },
  };
}

OptionSpec kernel_whole_opt(const char* name, int KernelOptions::*ptr, int min_val = 0, int max_val = INT_MAX) {
  return {
      name,
      [ptr, min_val, max_val](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
        if (!parse_whole_val(key, val, &(o->kernels.*ptr), err)) return false;
        if (o->kernels.*ptr < min_val || o->kernels.*ptr > max_val) {
          *err = key + " takes " + std::to_string(min_val) +
                 (max_val == INT_MAX ? " or more" : " to " + std::to_string(max_val));
          return false;
        }
        return true;
      },
      [name, ptr](const BackendOptions& o, const BackendOptions& def) -> std::string {
        return o.kernels.*ptr != def.kernels.*ptr ? std::string(name) + "=" + std::to_string(o.kernels.*ptr) : "";
      },
  };
}

OptionSpec kernel_int_choice_opt(const char* name, int KernelOptions::*ptr, std::initializer_list<const char*> allowed) {
  std::vector<const char*> choices(allowed);
  return {
      name,
      [ptr, choices](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
        for (const char* a : choices)
          if (val == a) {
            o->kernels.*ptr = std::stoi(val);
            return true;
          }
        *err = "bad value \"" + val + "\" for " + key;
        return false;
      },
      [name, ptr](const BackendOptions& o, const BackendOptions& def) -> std::string {
        return o.kernels.*ptr != def.kernels.*ptr ? std::string(name) + "=" + std::to_string(o.kernels.*ptr) : "";
      },
  };
}

// A kernel option of named values or auto (the default: `given` false, the value the struct's own until a load
// resolves it); a named value sets `given`, which keeps it at load and in the description.
OptionSpec auto_name_choice_opt(const char* name, int KernelOptions::*ptr, bool BackendOptions::*given,
                                std::initializer_list<const char*> names) {
  std::vector<const char*> choices(names);
  return {
      name,
      [ptr, given, choices](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
        if (val == "auto") {
          o->kernels.*ptr = KernelOptions{}.*ptr;
          o->*given = false;
          return true;
        }
        for (size_t i = 0; i < choices.size(); ++i)
          if (val == choices[i]) {
            o->kernels.*ptr = int(i);
            o->*given = true;
            return true;
          }
        *err = "bad value \"" + val + "\" for " + key;
        return false;
      },
      [name, ptr, given, choices](const BackendOptions& o, const BackendOptions& def) -> std::string {
        const int v = o.kernels.*ptr;
        if (v == def.kernels.*ptr && !(o.*given)) return "";
        return std::string(name) + "=" + (v >= 0 && size_t(v) < choices.size() ? choices[size_t(v)] : "?");
      },
  };
}

OptionSpec whole_opt(const char* name, int BackendOptions::*field) {
  return {name,
          [field](const std::string& key, const std::string& value, BackendOptions* options, std::string* error) {
            return parse_whole_val(key, value, &(options->*field), error);
          },
          [name, field](const BackendOptions& options, const BackendOptions& defaults) {
            return options.*field == defaults.*field ? std::string{} : std::string(name) + "=" + std::to_string(options.*field);
          }};
}

// expert_hybrid_share: -1 (the default) for the online share, -2 for the take the load measures, else at most that
// percent of a visit's host candidates.
OptionSpec share_opt(const char* name, int BackendOptions::*field) {
  OptionSpec spec = whole_opt(name, field);
  spec.parse = [field](const std::string& key, const std::string& value, BackendOptions* options, std::string* error) {
    int v = value == "-3" ? -3 : value == "-2" ? -2 : -1;
    if (value != "-3" && value != "-1" && value != "-2" && (!parse_whole_val(key, value, &v, error) || v > 100))
      return *error = key + " takes -3 (timed per token), -1 (the online share), -2 (the measured take) or a percent from 0 to 100, not \"" +
                      value + "\"", false;
    options->*field = v;
    return true;
  };
  return spec;
}

const std::vector<OptionSpec>& option_specs() {
  static const std::vector<OptionSpec> specs = {
      flag_opt("ddr_probe", &BackendOptions::ddr_probe),
      {"alloc_audit",
       [](const std::string&, const std::string& val, BackendOptions* o, std::string*) {
         o->alloc_audit = val;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.alloc_audit == def.alloc_audit ? std::string{} : "alloc_audit=" + o.alloc_audit;
       }},
      {"paged_step_trace",
       [](const std::string&, const std::string& val, BackendOptions* o, std::string*) {
         o->paged_step_trace = val;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.paged_step_trace == def.paged_step_trace ? std::string{}
                                                           : "paged_step_trace=" + o.paged_step_trace;
       }},
      whole_opt("bus_bill", &BackendOptions::bus_bill),
      whole_opt("checkpoint_ahead", &BackendOptions::checkpoint_ahead),
      whole_opt("strata_warm", &BackendOptions::strata_warm),
      whole_opt("gpu_layers", &BackendOptions::gpu_layers),
      whole_opt("gpu_experts", &BackendOptions::gpu_experts),
      whole_opt("expert_prefill_min", &BackendOptions::expert_prefill_min),
      {"prefill_layer_major",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (val == "auto") return o->prefill_layer_major = kLayerMajorAuto, true;
         return parse_whole_val(key, val, &o->prefill_layer_major, err);
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         if (o.prefill_layer_major == def.prefill_layer_major) return "";
         return "prefill_layer_major=" +
                (o.prefill_layer_major == kLayerMajorAuto ? std::string("auto") : std::to_string(o.prefill_layer_major));
       }},
      whole_opt("expert_bank_experts", &BackendOptions::expert_bank_experts),
      whole_opt("expert_threads", &BackendOptions::expert_threads),
      whole_opt("expert_probe_rounds", &BackendOptions::expert_probe_rounds),
      whole_opt("expert_simd", &BackendOptions::expert_simd),
      {"expert_hybrid",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         o->expert_hybrid_given = true;
         return parse_whole_val(key, val, &o->expert_hybrid, err);
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.expert_hybrid != def.expert_hybrid || o.expert_hybrid_given
                    ? "expert_hybrid=" + std::to_string(o.expert_hybrid)
                    : "";
       }},
      {"expert_path",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "mapped", "hybrid", "cpu", "exact"}, err)) return false;
         o->expert_path = val == "mapped" ? 1 : val == "hybrid" ? 2 : val == "cpu" ? 3 : val == "exact" ? 4 : 0;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions&) -> std::string {
         static const char* names[] = {"auto", "mapped", "hybrid", "cpu"};
         return o.expert_path ? std::string("expert_path=") + names[o.expert_path & 3] : "";
       }},
      {"expert_path_cache",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (val.empty()) return *err = key + " takes auto, 0 or a folder", false;
         o->expert_path_cache = val;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.expert_path_cache != def.expert_path_cache ? "expert_path_cache=" + o.expert_path_cache : "";
       }},
      share_opt("expert_hybrid_share", &BackendOptions::expert_hybrid_share),
      {"expert_hybrid_mode",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "fixed"}, err)) return false;
         o->expert_hybrid_mode = val == "fixed" ? 1 : 0;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.expert_hybrid_mode != def.expert_hybrid_mode ? "expert_hybrid_mode=fixed" : "";
       }},
      whole_opt("expert_hybrid_threads", &BackendOptions::expert_hybrid_threads),
      whole_opt("expert_hybrid_wait_us", &BackendOptions::expert_hybrid_wait_us),
      flag_opt("expert_gather", &BackendOptions::expert_gather),
      flag_opt("expert_overlap", &BackendOptions::expert_overlap),
      flag_opt("expert_split_strict", &BackendOptions::expert_split_strict),
      {"expert_profile",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (val.empty()) return *err = key + " takes auto, 0 or a folder", false;
         o->expert_profile = val;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.expert_profile != def.expert_profile ? "expert_profile=" + o.expert_profile : "";
       }},
      {"expert_hybrid_cache",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (val.empty()) return *err = key + " takes auto, 0 or a folder", false;
         o->expert_hybrid_cache = val;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.expert_hybrid_cache != def.expert_hybrid_cache ? "expert_hybrid_cache=" + o.expert_hybrid_cache : "";
       }},
      {"expert_direct",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         o->expert_direct_given = true;
         return parse_flag_val(key, val, &o->expert_direct, err);
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.expert_direct != def.expert_direct || o.expert_direct_given
                    ? std::string("expert_direct=") + (o.expert_direct ? "1" : "0")
                    : "";
       }},
      flag_opt("expert_ticket", &BackendOptions::expert_ticket),
      flag_opt("expert_mapped_output", &BackendOptions::expert_mapped_output),
      flag_opt("expert_integer", &BackendOptions::expert_integer),
      flag_opt("expert_cpu_kernels", &BackendOptions::expert_cpu_kernels),
      // Deprecated no-op (parsed so existing callers keep loading): the GPU-order kernels were removed in Gate 4,
      // the CPU path always uses its own arithmetic. Kept accepted (never a hard load failure for a legacy key).
      {"expert_cpu_order",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "ggml", "gpu"}, err)) return false;
         o->expert_cpu_gpu_order = val == "gpu";
         o->expert_cpu_order_given = val != "auto";
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.expert_cpu_gpu_order != def.expert_cpu_gpu_order || o.expert_cpu_order_given
                    ? std::string("expert_cpu_order=") + (o.expert_cpu_gpu_order ? "gpu" : "ggml")
                    : "";
       }},
      flag_opt("expert_cpu_planes", &BackendOptions::expert_cpu_planes),
      whole_opt("expert_cpu_profile", &BackendOptions::expert_cpu_profile),
      flag_opt("expert_cpu_pool", &BackendOptions::expert_cpu_pool),
      whole_opt("expert_cpu_spin_us", &BackendOptions::expert_cpu_spin_us),
      flag_opt("expert_cpu_handoff", &BackendOptions::expert_cpu_handoff),
      flag_opt("expert_cpu_driver", &BackendOptions::expert_cpu_driver),
      flag_opt("expert_adapt", &BackendOptions::expert_adapt),
      flag_opt("expert_load_order", &BackendOptions::expert_load_order),
      flag_opt("expert_relocate_batch", &BackendOptions::expert_relocate_batch),
      flag_opt("profile", &BackendOptions::profile),
      flag_opt("graphs", &BackendOptions::graphs),
      flag_opt("dv_conditional", &BackendOptions::dv_conditional),
      flag_opt("fusion", &BackendOptions::fusion),
      kernel_flag_opt("gdn_round", &KernelOptions::gdn_round),
      kernel_flag_opt("stacks", &KernelOptions::stacks),
      kernel_flag_opt("round_glu", &KernelOptions::round_glu),
      {"moe_dp4a",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (val == moe_dp4a_name(-1)) {
           o->kernels.moe_dp4a = -1;
           return true;
         }
         for (int i = 0; i < kMoeDp4aConfigCount; ++i) {
           if (val != moe_dp4a_name(i)) continue;
           // Every type, op kind and row band must compile it: a release build compiles only fused gate|up
           // configurations its tables reach, so non-original overrides require FLYX_TUNE_CANDIDATES=ON.
           for (int dtype : kMoeDp4aTypes)
             for (bool fused : {false, true})
               for (int r : {1, 2})
                 if (!moe_dp4a_compiled(dtype, i, fused, r)) {
                   *err = key + "=" + val + " is not compiled in this build (configure with -DFLYX_TUNE_CANDIDATES=ON)";
                   return false;
                 }
           o->kernels.moe_dp4a = i;
           return true;
         }
         *err = "bad value \"" + val + "\" for " + key;
         return false;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         if (o.kernels.moe_dp4a == def.kernels.moe_dp4a) return "";
         return std::string("moe_dp4a=") + moe_dp4a_name(o.kernels.moe_dp4a);
       }},
      kernel_whole_opt("moe_expert_tasks", &KernelOptions::moe_expert_tasks, 0, FLYX_MAX_WIDE_ROWS),
      kernel_whole_opt("moe_expert_spread", &KernelOptions::moe_expert_spread, 0, 32),
      kernel_flag_opt("side_stream", &KernelOptions::side_stream),
      kernel_int_choice_opt("lora_lanes", &KernelOptions::lora_lanes, {"0", "1", "2", "4", "8"}),
      kernel_flag_opt("lora_glu", &KernelOptions::lora_glu),
      {"attention",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "split", "head"}, err)) return false;
         o->kernels.attention = val == "split" ? kAttnSplit : val == "head" ? kAttnPerHead : kAttnAuto;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions&) -> std::string {
         return o.kernels.attention != kAttnAuto
                    ? (o.kernels.attention == kAttnSplit ? "attention=split" : "attention=head")
                    : "";
       }},
      {"index_prec",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"fp32", "fp16", "fp8"}, err)) return false;
         o->kernels.index_prec = val == "fp16" ? kIndexFp16 : val == "fp8" ? kIndexFp8 : kIndexFp32;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         if (o.kernels.index_prec == def.kernels.index_prec) return "";
         return std::string("index_prec=") +
                (o.kernels.index_prec == kIndexFp16 ? "fp16" : o.kernels.index_prec == kIndexFp8 ? "fp8" : "fp32");
       }},
      kernel_bool_choice_opt("gemm", &KernelOptions::row_gemms, "rows", "auto"),
      kernel_bool_choice_opt("rows_attention", &KernelOptions::rows_mma, "mma", "cores"),
      kernel_whole_opt("rows_attention_from", &KernelOptions::rows_mma_from),
      kernel_int_choice_opt("rows_attention_parts", &KernelOptions::rows_mma_parts, {"1", "2", "3"}),
      kernel_bool_choice_opt("rows_attention_q", &KernelOptions::rows_mma_q8, "fp8", "16"),
      {"pdl",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         o->pdl_given = true;
         return parse_flag_val(key, val, &o->kernels.pdl, err);
       },
       [](const BackendOptions& o, const BackendOptions&) -> std::string {
         return (o.kernels.pdl || o.pdl_given) ? (o.kernels.pdl ? "pdl=1" : "pdl=0") : "";
       }},
      kernel_int_choice_opt("skinny_l1", &KernelOptions::skinny_l1, {"0", "1"}),
      kernel_flag_opt("head_fp8", &KernelOptions::head_fp8),
      kernel_flag_opt("head_cert", &KernelOptions::head_cert),
      kernel_flag_opt("head_w12", &KernelOptions::head_w12),
      {"wait",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"poll", "spin", "auto"}, err)) return false;
         o->wait = val == "spin" ? WaitMode::spin : val == "poll" ? WaitMode::poll : WaitMode::automatic;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         if (o.wait == def.wait) return "";
         return o.wait == WaitMode::spin ? "wait=spin" : o.wait == WaitMode::poll ? "wait=poll" : "wait=auto";
       }},
      {"draft_weights",
       [](const std::string&, const std::string& val, BackendOptions* o, std::string* err) {
         return interfaces::parse_draft_weights(val, &o->draft_weights, nullptr, err);
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.draft_weights != def.draft_weights
                    ? std::string("draft_weights=") + interfaces::draft_weights_name(o.draft_weights)
                    : "";
       }},
      {"draft_experts",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "exact", "q4_k", "iq4_xs"}, err)) return false;
         o->draft_experts = val == "auto"   ? -1
                            : val == "q4_k" ? int(FLYX_DT_GGML_Q4_K)
                            : val == "iq4_xs" ? int(FLYX_DT_GGML_IQ4_XS)
                                              : 0;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         if (o.draft_experts == def.draft_experts) return "";
         return std::string("draft_experts=") + (o.draft_experts < 0                        ? "auto"
                                                 : o.draft_experts == FLYX_DT_GGML_Q4_K   ? "q4_k"
                                                 : o.draft_experts == FLYX_DT_GGML_IQ4_XS ? "iq4_xs"
                                                                                          : "exact");
       }},
      kernel_int_choice_opt("act_group", &KernelOptions::act_group, {"32", "64", "128", "256"}),
      kernel_int_choice_opt("act_fp4", &KernelOptions::act_fp4, {"0", "1", "2"}),
      bool_choice_opt("draft_head", &BackendOptions::full_draft_head, "full", "pick"),
      {"eagle4_tree",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         // STEPS 0 (by the width) or at least the trunk: a shallower tree would cut the chain its trunk is, whose
         // acceptance the controller counts to its 7th draft (Model::block_drafts)
         int beam = 0, steps = 0;
         const char *p = val.data(), *end = p + val.size();
         auto r = std::from_chars(p, end, beam);
         bool ok = r.ec == std::errc() && r.ptr < end && *r.ptr == 'x';
         if (ok) {
           r = std::from_chars(r.ptr + 1, end, steps);
           ok = r.ec == std::errc() && r.ptr == end;
         }
         if (!ok || beam < 1 || beam > flyx::cuda::kEagleBeamMax || (steps != 0 && steps < flyx::cuda::kEagleTrunk) ||
             int64_t(steps) * beam + 1 > flyx::cuda::kEagleSlots) {
           *err = "bad value \"" + val + "\" for " + key + " (BEAMxSTEPS: BEAM 1.." +
                  std::to_string(flyx::cuda::kEagleBeamMax) + ", STEPS 0 or " +
                  std::to_string(flyx::cuda::kEagleTrunk) + " or more, 1 + BEAM * STEPS <= " +
                  std::to_string(flyx::cuda::kEagleSlots) + ")";
           return false;
         }
         o->eagle4_beam = beam;
         o->eagle4_steps = steps;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         if (o.eagle4_beam == def.eagle4_beam && o.eagle4_steps == def.eagle4_steps) return "";
         return "eagle4_tree=" + std::to_string(o.eagle4_beam) + "x" + std::to_string(o.eagle4_steps);
       }},
      bool_choice_opt("draft_kv", &BackendOptions::draft_kv16, "16", "fp8"),
      bool_choice_opt("blocks", &BackendOptions::packed_blocks, "packed", "bf16"),
      {"hc_quant",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "0", "1"}, err)) return false;
         o->hc_quant = val == "auto" ? -1 : (val == "1" ? 1 : 0);
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         if (o.hc_quant == def.hc_quant) return "";
         return std::string("hc_quant=") + (o.hc_quant < 0 ? "auto" : (o.hc_quant ? "1" : "0"));
       }},
      {"embed",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "host", "gpu"}, err)) return false;
         o->embed = val == "host" ? 1 : val == "gpu" ? 2 : 0;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.embed != def.embed ? std::string("embed=") + (o.embed == 1 ? "host" : o.embed == 2 ? "gpu" : "auto")
                                     : "";
       }},
      {"vision",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"disk", "file", "host", "cpu", "gpu", "auto"}, err)) return false;
         o->vision = (val == "disk" || val == "file")   ? FLYX_VISION_DEV_DISK
                     : (val == "host" || val == "cpu")  ? FLYX_VISION_DEV_HOST
                     : val == "gpu"                     ? FLYX_VISION_DEV_GPU
                                                        : FLYX_VISION_DEV_AUTO;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         if (o.vision == def.vision) return "";
         return std::string("vision=") +
                (o.vision == FLYX_VISION_DEV_DISK   ? "disk"
                 : o.vision == FLYX_VISION_DEV_HOST ? "host"
                 : o.vision == FLYX_VISION_DEV_GPU  ? "gpu"
                                                    : "auto");
       }},
      {"vision_quant",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"exact", "bf16", "q8", "q8_0", "nvfp4", "fp4"}, err)) return false;
         o->vision_quant = (val == "q8" || val == "q8_0")       ? FLYX_VISION_QUANT_Q8
                           : (val == "nvfp4" || val == "fp4")   ? FLYX_VISION_QUANT_NVFP4
                                                                : FLYX_VISION_QUANT_EXACT;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         if (o.vision_quant == def.vision_quant) return "";
         return std::string("vision_quant=") +
                (o.vision_quant == FLYX_VISION_QUANT_Q8     ? "q8"
                 : o.vision_quant == FLYX_VISION_QUANT_NVFP4 ? "nvfp4"
                                                             : "exact");
       }},
      {"wide",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "0", "1"}, err)) return false;
         o->wide = val == "0" ? 1 : val == "1" ? 2 : 0;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.wide != def.wide ? std::string("wide=") + (o.wide == 1 ? "0" : o.wide == 2 ? "1" : "auto") : "";
       }},
      {"tuning",
       [](const std::string&, const std::string& val, BackendOptions* o, std::string* err) {
         o->tuning_defaults = val == "defaults";
         o->tuning_table = val == "table" || val == "defaults" ? "" : val;
         if (val.empty()) {
           *err = "tuning: table, defaults or a table's name";
           return false;
         }
         return true;
       },
       [](const BackendOptions& o, const BackendOptions&) -> std::string {
         if (o.tuning_defaults) return "tuning=defaults";
         if (!o.tuning_table.empty()) return "tuning=" + o.tuning_table;
         return "";
       }},
      kernel_flag_opt("log_shapes", &KernelOptions::log_shapes),
      kernel_whole_opt("strata_denom", &KernelOptions::strata_denom), // 0: no pairs refined (the copy alone)
      kernel_whole_opt("strata_least", &KernelOptions::strata_least, 1),
      kernel_whole_opt("strata_recent", &KernelOptions::strata_recent),
      kernel_whole_opt("strata_most", &KernelOptions::strata_most),
      kernel_whole_opt("strata_chunk", &KernelOptions::strata_chunk, 1),
      {"strata_hot",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!parse_whole_val(key, val, &o->kernels.strata_hot, err)) return false;
         const int h = o->kernels.strata_hot;
         if (h != 0 && (h < 32 || h > (1 << 20) || (h & (h - 1)))) {
           *err = key + " takes 0 or a power of two from 32";
           return false;
         }
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.kernels.strata_hot != def.kernels.strata_hot ? "strata_hot=" + std::to_string(o.kernels.strata_hot)
                                                               : "";
       }},
      {"strata_from",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         return parse_whole_val(key, val, &o->kernels.strata_from, err);
       },
       [](const BackendOptions& o, const BackendOptions&) -> std::string {
         return o.kernels.strata_from >= 0 ? "strata_from=" + std::to_string(o.kernels.strata_from) : "";
       }},
      {"kv_full_precision_rows",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         // New name for the AUTO switch quote-time position (§11.1); same hard
         // semantics and storage as strata_from, which stays as the
         // compatibility alias. Last value wins across both spellings via the
         // option table's in-order application.
         return parse_whole_val(key, val, &o->kernels.strata_from, err);
       },
       [](const BackendOptions&, const BackendOptions&) -> std::string {
         return "";
       }},
      kernel_bool_choice_opt("strata_grid", &KernelOptions::strata_grid, "normal", "range"),
      kernel_bool_choice_opt("strata_scan", &KernelOptions::strata_mma, "mma", "cores"),
      kernel_flag_opt("strata_cta2", &KernelOptions::strata_cta2),
      kernel_flag_opt("stage_ahead", &KernelOptions::stage_ahead),
      flag_opt("stage_dma", &BackendOptions::stage_dma),
      flag_opt("strata_compact", &BackendOptions::strata_compact),
      flag_opt("copy_calendar", &BackendOptions::copy_calendar),
      flag_opt("strata_copy_timing", &BackendOptions::strata_copy_timing),
      flag_opt("wddm_budget", &BackendOptions::wddm_budget),
      whole_opt("copy_lead", &BackendOptions::copy_lead),
      whole_opt("copy_dma_us", &BackendOptions::copy_dma_us),
      whole_opt("ple_io_depth", &BackendOptions::ple_io_depth),
      {"strata_copy_slots",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!parse_whole_val(key, val, &o->strata_copy_slots, err)) return false;
         if (o->strata_copy_slots != 2 && o->strata_copy_slots != 3) {
           *err = key + " takes 2 or 3";
           return false;
         }
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.strata_copy_slots != def.strata_copy_slots
                    ? "strata_copy_slots=" + std::to_string(o.strata_copy_slots)
                    : "";
       }},
      {"strata_copy_chunks",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!parse_whole_val(key, val, &o->strata_copy_chunks, err)) return false;
         const int n = o->strata_copy_chunks;
         if (n < 0 || n > kStrataMaxChunks || (n & (n - 1))) {
           *err = key + " takes 0 (where the ring keeps copies on the GPU) or a power of two from 1 to " +
                  std::to_string(kStrataMaxChunks);
           return false;
         }
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.strata_copy_chunks != def.strata_copy_chunks
                    ? "strata_copy_chunks=" + std::to_string(o.strata_copy_chunks)
                    : "";
       }},
      kernel_whole_opt("stage_blocks", &KernelOptions::stage_blocks, 1),
      {"stage_window",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!parse_whole_val(key, val, &o->kernels.stage_window, err)) return false;
         if (o->kernels.stage_window < kFlashWindowAlign || o->kernels.stage_window % kFlashWindowAlign) {
           *err = key + " takes a multiple of " + std::to_string(kFlashWindowAlign);
           return false;
         }
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.kernels.stage_window != def.kernels.stage_window
                    ? "stage_window=" + std::to_string(o.kernels.stage_window)
                    : "";
       }},
      kernel_whole_opt("mtp_window", &KernelOptions::mtp_window),
      kernel_whole_opt("mtp_copy", &KernelOptions::mtp_copy),
      kernel_whole_opt("mtp_sink", &KernelOptions::mtp_sink),
      kernel_flag_opt("mtp_ring", &KernelOptions::mtp_ring),
      kernel_flag_opt("dflash_ring", &KernelOptions::dflash_ring),
      // Inkling-2's rounds (kEnvAliases: the environment spellings they had before they were options).
      kernel_int_choice_opt("sc_cluster", &KernelOptions::sc_cluster, {"1", "4", "8"}),
      kernel_int_choice_opt("loop_gate_outs", &KernelOptions::loop_gate_outs, {"0", "1", "2", "4"}),
      kernel_flag_opt("attn_round_lean", &KernelOptions::attn_round_lean),
      kernel_whole_opt("attn_round_ctas", &KernelOptions::attn_round_ctas, 0, 48),
      {"attn_round_far",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!parse_whole_val(key, val, &o->kernels.attn_round_far, err)) return false;
         o->attn_round_far_given = true;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         // (given: a 0 that turns a GPU table's tiles off is said too)
         return o.attn_round_far_given || o.kernels.attn_round_far != def.kernels.attn_round_far
                    ? "attn_round_far=" + std::to_string(o.kernels.attn_round_far)
                    : "";
       }},
      kernel_flag_opt("moe_vec", &KernelOptions::moe_vec),
      // auto (the default): resolve_nvfp4_decode's choice at load (q8 and exact on an NVFP4 expert file, else mma and
      // fast).
      auto_name_choice_opt("moe_nvfp4_rounds", &KernelOptions::moe_nvfp4_rounds, &BackendOptions::nvfp4_rounds_given,
                           {"mma", "vec", "q8"}),
      auto_name_choice_opt("moe_situ", &KernelOptions::moe_situ, &BackendOptions::moe_situ_given, {"fast", "exact"}),
      // moe_nvfp4_rounds' spelling of 2026-11-29: 1 vec, 0 mma (moe_nvfp4_rounds names the choice it makes).
      {"moe_vec_rounds",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         bool vec = false;
         if (!parse_flag_val(key, val, &vec, err)) return false;
         o->kernels.moe_nvfp4_rounds = vec ? kNvfp4RoundsVec : kNvfp4RoundsMma;
         o->nvfp4_rounds_given = true;
         return true;
       },
       [](const BackendOptions&, const BackendOptions&) -> std::string { return ""; }},
      kernel_flag_opt("moe_mmq", &KernelOptions::moe_mmq),
      kernel_int_choice_opt("moe_nvfp4", &KernelOptions::moe_nvfp4, {"0", "1", "2"}),
      kernel_flag_opt("moe_stage_once", &KernelOptions::moe_stage_once),
      kernel_flag_opt("moe_q8_fast", &KernelOptions::moe_q8_fast),
      kernel_flag_opt("moe_w4a4_fast", &KernelOptions::moe_w4a4_fast),
      kernel_flag_opt("moe_w4a4_tma", &KernelOptions::moe_w4a4_tma),
      kernel_flag_opt("moe_group_wide", &KernelOptions::moe_group_wide),
      kernel_flag_opt("prefill_proj_fuse", &KernelOptions::prefill_proj_fuse),
      kernel_flag_opt("attn_rb_stage", &KernelOptions::attn_rb_stage),
      kernel_flag_opt("attn_kv_prefetch", &KernelOptions::attn_kv_prefetch),
      kernel_int_choice_opt("attn_gqa_block", &KernelOptions::attn_gqa_block, {"0", "1", "2"}),
      kernel_flag_opt("attn_full_tiles", &KernelOptions::attn_full_tiles),
      kernel_flag_opt("attn_far_tiles", &KernelOptions::attn_far_tiles),
      {"attn_far_pairs",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!parse_whole_val(key, val, &o->kernels.attn_far_pairs, err)) return false;
         o->attn_far_pairs_given = true;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.attn_far_pairs_given || o.kernels.attn_far_pairs != def.kernels.attn_far_pairs
                    ? "attn_far_pairs=" + std::to_string(o.kernels.attn_far_pairs)
                    : "";
       }},
      kernel_flag_opt("attn_prep_warp", &KernelOptions::attn_prep_warp),
      kernel_flag_opt("proj_norm_q8", &KernelOptions::proj_norm_q8),
      kernel_flag_opt("attn_out_q8", &KernelOptions::attn_out_q8),
      kernel_flag_opt("loop_ctrl_up_fuse", &KernelOptions::loop_ctrl_up_fuse),
      kernel_flag_opt("loop_ctrl_stack", &KernelOptions::loop_ctrl_stack),
      kernel_flag_opt("attn_res_planes", &KernelOptions::attn_res_planes),
      kernel_flag_opt("attn_res_lean", &KernelOptions::attn_res_lean),
      {"moe_pairs_f16",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (val == "auto") {
           o->kernels.moe_pairs_f16 = false;
           o->moe_pairs_f16_given = false;
           return true;
         }
         if (!parse_flag_val(key, val, &o->kernels.moe_pairs_f16, err)) return false;
         o->moe_pairs_f16_given = true;
         return true;
       },
       // auto (not given) is the default whatever resolve_nvfp4_decode made of it: printing the resolved value would
       // read back as given.
       [](const BackendOptions& o, const BackendOptions&) -> std::string {
         if (!o.moe_pairs_f16_given) return "";
         return o.kernels.moe_pairs_f16 ? "moe_pairs_f16=1" : "moe_pairs_f16=0";
       }},
      kernel_flag_opt("q8_tma", &KernelOptions::q8_tma),
      {"warm",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!parse_whole_val(key, val, &o->kernels.warm, err)) return false;
         if (o->kernels.warm & ~kWarmAll) {
           *err = key + " takes a sum of 1, 2, 4 and 16";
           return false;
         }
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.kernels.warm != def.kernels.warm ? "warm=" + std::to_string(o.kernels.warm) : "";
       }},
      kernel_int_choice_opt("expert_prefetch", &KernelOptions::expert_prefetch, {"0", "1", "2"}),
      kernel_whole_opt("guess", &KernelOptions::guess, 0, 15),
      {"guess_k",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         o->guess_k_given = true;
         return parse_whole_val(key, val, &o->kernels.guess_k, err);
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.kernels.guess_k != def.kernels.guess_k ? "guess_k=" + std::to_string(o.kernels.guess_k) : "";
       }},
      kernel_whole_opt("prefetch", &KernelOptions::prefetch, 0, 15),
      {"prefetch_k",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!parse_whole_val(key, val, &o->kernels.prefetch_k, err)) return false;
         if (o->kernels.prefetch_k > 256) return *err = key + " takes 0 to 256", false;
         o->prefetch_k_given = true;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.kernels.prefetch_k != def.kernels.prefetch_k ? "prefetch_k=" + std::to_string(o.kernels.prefetch_k)
                                                               : "";
       }},
      {"round_wide",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!parse_whole_val(key, val, &o->kernels.round_wide, err)) return false;
         if (o->kernels.round_wide != 16 && o->kernels.round_wide != kRoundWideRows)
           return *err = key + " takes 16 or " + std::to_string(kRoundWideRows), false;
         // A launch of more than 16 rows is the split kernel's: a release build compiles it, for every block type,
         // for the architectures of the GPU tables that name blocks_round_wide.
         if (o->kernels.round_wide > 16 &&
             !gemm_blocks_round_kernel_compiled(FLYX_DT_GGML_Q8_0, 3, o->kernels.round_wide))
           return *err = key + "=" + val + ": the kernel of a " + std::to_string(o->kernels.round_wide) +
                         "-row launch is not compiled for loaded sm_" + std::to_string(compiled_arch()) +
                         " code in this release build (configure with -DFLYX_TUNE_CANDIDATES=ON)",
                  false;
         o->round_wide_given = true;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.round_wide_given && o.kernels.round_wide != def.kernels.round_wide
                    ? "round_wide=" + std::to_string(o.kernels.round_wide)
                    : "";
       }},
      {"batch_rows",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!parse_whole_val(key, val, &o->batch_rows, err)) return false;
         if (o->batch_rows < FLYX_MAX_ROWS || o->batch_rows > FLYX_MAX_WIDE_ROWS)
           return *err = key + " takes " + std::to_string(FLYX_MAX_ROWS) + " to " + std::to_string(FLYX_MAX_WIDE_ROWS),
                  false;
         o->batch_rows_given = true;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions&) -> std::string {
         return o.batch_rows_given ? "batch_rows=" + std::to_string(o.batch_rows) : "";
       }},
      kernel_flag_opt("side_loop_msg", &KernelOptions::side_loop_msg),
      kernel_flag_opt("side_companion", &KernelOptions::side_companion),
      kernel_flag_opt("side_kv", &KernelOptions::side_kv),
      kernel_flag_opt("side_drafts", &KernelOptions::side_drafts),
      kernel_whole_opt("draft_group_rows", &KernelOptions::draft_group_rows, 1, kDraftGroupRows),
      kernel_flag_opt("attn_group", &KernelOptions::attn_group),
      {"ahead_blocks",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!parse_whole_val(key, val, &o->kernels.ahead_blocks, err)) return false;
         if (o->kernels.ahead_blocks > 64) return *err = key + " takes 0 to 64", false;
         o->ahead_blocks_given = true;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         // (given: a 0 that turns a GPU table's count off is said too)
         return o.ahead_blocks_given || o.kernels.ahead_blocks != def.kernels.ahead_blocks
                    ? "ahead_blocks=" + std::to_string(o.kernels.ahead_blocks)
                    : "";
       }},
      {"pageable_kv",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "on", "off"}, err)) return false;
         o->pageable_kv = val == "on" ? PageableKvMode::on : val == "off" ? PageableKvMode::off : PageableKvMode::automatic;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         if (o.pageable_kv == def.pageable_kv) return "";
         return o.pageable_kv == PageableKvMode::on ? "pageable_kv=on"
                : o.pageable_kv == PageableKvMode::off ? "pageable_kv=off"
                                                       : "pageable_kv=auto";
       }},
      {"qsa_host",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "0", "1"}, err)) return false;
         o->qsa_host = val == "auto" ? -1 : val == "1" ? 1 : 0;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.qsa_host == def.qsa_host ? "" : std::string("qsa_host=") + (o.qsa_host < 0 ? "auto" : o.qsa_host ? "1" : "0");
       }},
      {"qsa_stage",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "0", "1"}, err)) return false;
         o->qsa_stage = val == "auto" ? -1 : val == "1" ? 1 : 0;
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.qsa_stage == def.qsa_stage
                    ? ""
                    : std::string("qsa_stage=") + (o.qsa_stage < 0 ? "auto" : o.qsa_stage ? "1" : "0");
       }},
      whole_opt("qsa_slots", &BackendOptions::qsa_slots),
      whole_opt("qsa_window", &BackendOptions::qsa_window),
      whole_opt("qsa_protect", &BackendOptions::qsa_protect),
      flag_opt("qsa_stats", &BackendOptions::qsa_stats),
      whole_opt("qsa_trace", &BackendOptions::qsa_trace),
      {"qsa_host_store",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (val == "auto") {
           o->qsa_host_store = kQsaStoreAuto;
           return true;
         }
         if (val == "0") {
           o->qsa_host_store = kQsaStoreExact;
           return true;
         }
         static const char* names[] = {"exact", "sym4", "q4_0", "k8v4", "nvfp4"};
         if (!check_choice(key, val, {"auto", "0", names[0], names[1], names[2], names[3], names[4]}, err)) return false;
         o->qsa_host_store = int(std::find(std::begin(names), std::end(names), val) - std::begin(names));
         return true;
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         static const char* names[] = {"exact", "sym4", "q4_0", "k8v4", "nvfp4"};
         if (o.qsa_host_store == def.qsa_host_store) return "";
         return std::string("qsa_host_store=") +
                (o.qsa_host_store == kQsaStoreAuto ? "auto" : names[o.qsa_host_store]);
       }},
      flag_opt("qsa_reuse", &BackendOptions::qsa_reuse),
      {"strata_profile",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         if (!check_choice(key, val, {"auto", "off", "nocache"}, err)) return false;
         return strata_profile::parse_mode(val, &o->strata_profile);
       },
       [](const BackendOptions& o, const BackendOptions& def) -> std::string {
         return o.strata_profile == def.strata_profile
                    ? ""
                    : std::string("strata_profile=") + strata_profile::mode_name(o.strata_profile);
       }},
      {"pinned_host_mb",
       [](const std::string& key, const std::string& val, BackendOptions* o, std::string* err) {
         return parse_whole_val(key, val, &o->pinned_host_mb, err);
       },
       [](const BackendOptions& o, const BackendOptions&) -> std::string {
         return o.pinned_host_mb >= 0 ? "pinned_host_mb=" + std::to_string(o.pinned_host_mb) : "";
       }},
  };
  return specs;
}

// The environment spellings some options had while the kernels that take them read them at first use, FLYX_<NAME>
// for option <name> (docs/server.md).  resolve_options reads them at every load, before the options given, which
// override them; unset, empty or not an integer (the whole value): the option keeps its default.  An integer keeps
// the meaning it had there, among the option's values.
struct EnvAlias {
  const char* env;
  const char* option;
  void (*set)(BackendOptions* o, int v);
};
const EnvAlias kEnvAliases[] = {
    {"FLYX_SC_CLUSTER", "sc_cluster", [](BackendOptions* o, int v) { o->kernels.sc_cluster = v == 4 || v == 8 ? v : 1; }},
    {"FLYX_MOE_VEC", "moe_vec", [](BackendOptions* o, int v) { o->kernels.moe_vec = v != 0; }},
    {"FLYX_WARM", "warm", [](BackendOptions* o, int v) { o->kernels.warm = v & kWarmAll; }},
    {"FLYX_EXPERT_PREFETCH", "expert_prefetch",
     [](BackendOptions* o, int v) { o->kernels.expert_prefetch = v == 0 || v == 2 ? v : 1; }},
    {"FLYX_GUESS", "guess", [](BackendOptions* o, int v) { o->kernels.guess = v > 0 ? v & 15 : 0; }},
    {"FLYX_GUESS_K", "guess_k",
     [](BackendOptions* o, int v) {
       o->kernels.guess_k = std::max(v, 0);
       o->guess_k_given = true;
     }},
    {"FLYX_SIDE_LOOP_MSG", "side_loop_msg", [](BackendOptions* o, int v) { o->kernels.side_loop_msg = v != 0; }},
    {"FLYX_SIDE_COMPANION", "side_companion", [](BackendOptions* o, int v) { o->kernels.side_companion = v != 0; }},
    {"FLYX_SIDE_KV", "side_kv", [](BackendOptions* o, int v) { o->kernels.side_kv = v != 0; }},
    {"FLYX_WDDM_BUDGET", "wddm_budget", [](BackendOptions* o, int v) { o->wddm_budget = v != 0; }},
};

}  // namespace

void apply_env_aliases(BackendOptions* o, EnvLookup lookup) {
  for (const EnvAlias& a : kEnvAliases) {
    const char* text = lookup ? lookup(a.env) : std::getenv(a.env);
    if (!text || !*text) continue;
    const char* end = text + std::strlen(text);
    int v = 0;
    const auto [stop, ec] = std::from_chars(text, end, v);
    if (ec != std::errc{} || stop != end) {
      std::fprintf(stderr, "flyx-cuda: %s=\"%s\" is not an integer: ignored (option %s keeps its default)\n", a.env,
                   text, a.option);
      continue;
    }
    a.set(o, v);
  }
}

bool resolve_options(const char* text, BackendOptions* o, std::string* err, EnvLookup lookup) {
  apply_env_aliases(o, lookup);
  return parse_options(text, o, err);
}

bool parse_options(const char* text, BackendOptions* o, std::string* err) {
  const auto& specs = option_specs();
  std::string s = text ? text : "";
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    const std::string kv = s.substr(i, j - i);
    i = j + 1;
    if (kv.empty()) continue;
    const size_t eq = kv.find('=');
    const std::string key = kv.substr(0, eq), val = eq == std::string::npos ? "" : kv.substr(eq + 1);
    const OptionSpec* found = nullptr;
    for (const OptionSpec& spec : specs)
      if (key == spec.name) {
        found = &spec;
        break;
      }
    if (!found) return *err = "unknown option \"" + key + "\"", false;
    if (!found->parse(key, val, o, err)) return false;
  }
  if (o->profile) o->graphs = false;  // a timed node needs its kernels launched one by one
  // expert_path=exact (the engine's pick beside a named drafter, where auto's CPU path would keep plain decoding's
  // split): a path whose tokens no split moves, the GPU's bits.  The hybrid under the rounds the options name, or under
  // the q8 rounds where they name none (the owner's choice of 2026-11-30: of those the nearest to the CPU path's speed),
  // and the mapped path where they name the tensor cores' (the hybrid hands no gate|up to the CPU under them).  Resolved
  // here, after every option of the text, so the rest of the backend sees only mapped or hybrid.
  if (o->expert_path == 4) {
    const bool rounds_given = o->nvfp4_rounds_given || o->kernels.moe_vec;
    if (!rounds_given) {
      o->kernels.moe_nvfp4_rounds = kNvfp4RoundsQ8;
      o->nvfp4_rounds_given = true;
    }
    o->expert_path = rounds_given && nvfp4_rounds_of(o->kernels) == kNvfp4RoundsMma ? 1 : 2;
  }
  return true;
}

// Whether the model's NVFP4 weights take NVFP4 inputs in passes of more than 16 rows (FLYX_ACT_NVFP4_BF16: the W4A4
// kernels): all of them or none, on a device that has those kernels, every K a multiple of 128 (their tile).
// A contract this backend cannot compute fails here rather than turning into another one.
bool nvfp4_inputs(const flyx_model_desc& desc, bool* on, std::string* err) {
  int with = 0, without = 0;
  for (int i = 0; i < desc.n_weights; ++i) {
    const flyx_weight& w = desc.weights[i];
    if (!w.t || (w.t->dtype != FLYX_DT_NVFP4 && w.t->dtype != FLYX_DT_GGML_NVFP4)) continue;
    if (w.activations != FLYX_ACT_NVFP4_BF16) {
      if (w.t->ndim == 2) ++without;  // 3D MoE experts always use bf16 activations (FLYX_ACT_FORMAT)
      continue;
    }
    ++with;
    if (w.t->ndim != 2 || w.t->shape[1] % 128)
      return *err = std::string(w.t->name) + ": NVFP4 inputs need K a multiple of 128 (use --activations exact)", false;
  }
  if (with && without) return *err = "NVFP4 weights that round their inputs apart: one model, one way", false;
  if (with && !gemm_w4a4_supported())
    return *err = "the model's NVFP4 weights take NVFP4 inputs, which this device or build cannot compute (use "
                  "--activations exact)", false;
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

bool mxfp4_pass_model(const flyx_model_desc& desc, bool packed_blocks) {
  bool any = false;
  for (int i = 0; i < desc.n_blocks; ++i) {
    if (desc.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    if (!mxfp4_pass_moe(desc, desc.blocks[i].moe, packed_blocks)) return false;
    any = true;
  }
  return any;
}

bool wide_prefill_for(const flyx_model_desc& desc, const BackendOptions& o, int32_t* rows, uint64_t* free_bytes) {
  *rows = 0;
  *free_bytes = 0;
  if (!mxfp4_pass_model(desc, o.packed_blocks)) return false;
  int top_k = 0, experts = 0;  // the MoE blocks' one shape
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (b.kind != FLYX_BLOCK_MOE) continue;
    if (top_k && (b.moe.top_k != top_k || b.moe.n_experts != experts)) return false;
    top_k = b.moe.top_k;
    experts = b.moe.n_experts;
  }
  int wide = 0;
  uint64_t free = 0;
  if (!gemm_tuning_wide_prefill(o.kernels.tuning, top_k, experts, &wide, &free)) return false;
  *rows = wide;
  *free_bytes = free;
  return true;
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

std::string describe(const BackendOptions& o) {
  const BackendOptions def{};
  std::string s;
  for (const OptionSpec& spec : option_specs()) {
    const std::string item = spec.describe(o, def);
    if (!item.empty()) s += (s.empty() ? "" : ",") + item;
  }
  return s.empty() ? "defaults" : s;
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
  r->kernels.rel_wide_waves = gemm_tuning_rel_round_wide_waves(own);
  r->kernels.rel_wide_least = gemm_tuning_rel_round_wide_least(own);
  if (!r->batch_rows_given) r->batch_rows = gemm_tuning_batch_rows(own);
  gemm_tuning_loop_gate(own, &r->kernels.loop_gate_two, &r->kernels.loop_gate_four);
  if (!r->ahead_blocks_given) r->kernels.ahead_blocks = gemm_tuning_ahead_blocks(own);
}

// Whether a model's head scores a wide round's rows at once: its round GEMM is its packed blocks' with inputs in 8
// bits (no FP8, certified or W12 copy beside them: head_gemm), whose launches take a wide round's rows
// (gemm_blocks_staged).
static bool head_scores_wide(const flyx_bmodel* m) {
  for (const Block& b : m->blocks)
    if (const auto* h = std::get_if<HeadBlock>(&b))
      if (!h->wb.data || !h->wb.q8 || h->w8 || h->cert || h->w12.hi) return false;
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

bool rel_round_model(const flyx_bmodel* m) {
  if (m->need.max_bank <= 0 || m->states.sconv.empty() || serial_batch_model(m)) return false;
  std::vector<bool> named(m->states.sconv.size(), false);
  for (const Block& b : m->blocks)
    if (const auto* a = std::get_if<RelAttnBlock>(&b)) {
      if (a->sconv < 0 || named[size_t(a->sconv)]) return false;
      named[size_t(a->sconv)] = true;
    }
  return true;
}

bool shares_wide_rounds(const flyx_bmodel* m) {
  if (!rel_round_model(m) || !head_scores_wide(m)) return false;
  for (const Block& b : m->blocks)
    if (const auto* f = std::get_if<MoeBlock>(&b); f && !f->wide_fused()) return false;
  return true;
}

// The rows a model's passes and rounds size their buffers by, from its bound blocks (or their shapes: the load
// estimate's sizing, bind.cpp): what the kernels need of a row (row_needs, 8-bit inputs as the file declares them), the
// passes' alignment, the widest rows of a sequence's own round and of a round of several sequences, and those of
// them the head scores at once.
void settle_rows(flyx_bmodel* m, const flyx_model_desc& d, std::optional<uint64_t> free_after_weights) {
  const flyx_model_desc* desc = &d;
  m->need = row_needs(m);
  for (int i = 0; i < desc->n_weights; ++i)
    m->need.q8 = m->need.q8 || desc->weights[i].activations == FLYX_ACT_Q8 ||
                 desc->weights[i].activations == FLYX_ACT_MXFP8_Q8;
  // Prefill passes must start at multiples of the chunk to reproduce a longer pass (numerics.md: K).
  bool chunked = !m->states.gdn.empty();
  for (const GdnDims& gd : m->states.gdn) chunked = chunked && gdn_chunk_takes(gd);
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
  // A model that holds DV drafts its file's tree every round (docs/design/dv.md): where wide=auto gives no wide
  // rows, it has those of DV's widest round (its tree's drafts and the anchor); wide=0 keeps 16, and DV's rounds of
  // more drafts are refused (said at load).
  if (m->opt.wide == 0 && m->dv_block >= 0)
    m->wide_rows = std::max(m->wide_rows,
                            std::min(FLYX_MAX_WIDE_ROWS, block<DvBlock>(m, m->dv_block).tree_width + 1));
  // Those are the rows of one sequence's round.  A round of several sequences takes the options' batch_rows in all
  // (the GPU's own table's, or the option's) where the model's shared rounds take a wide round's rows: the sessions
  // hold that many (the round's rows lie in one session's buffers), and no sequence's own round is wider for it.
  // Any other model's take FLYX_MAX_ROWS, its sessions as they are (an option that asked for more: said with -v).
  m->given_rows = m->wide_rows;
  m->batch_rows = m->opt.batch_rows > FLYX_MAX_ROWS && shares_wide_rounds(m) ? m->opt.batch_rows : FLYX_MAX_ROWS;
  if (m->verbose && m->opt.batch_rows_given && m->batch_rows != m->opt.batch_rows)
    std::fprintf(stderr, "flyx-cuda: batch_rows=%d: this model's rounds of several sequences take %d rows\n",
                 m->opt.batch_rows, m->batch_rows);
  m->wide_rows = std::max(m->given_rows, m->batch_rows);
  m->head_once_rows = head_wide_rows(m);
}

static void advance_placement_epoch(flyx_bmodel& model) {
  static std::atomic<uint64_t> epoch{0};
  model.opened_epoch.store(epoch.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}

static int open_model_impl(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out,
                           const flyx_open_layout_options* exact,
                           std::optional<uint64_t> free_pinned_ram_bytes = std::nullopt) {
  struct ForgetOnFail {
    bool armed = true;
    ~ForgetOnFail() {
      if (armed) forget_f32_copies();
    }
  } forget_on_fail;
  if (!out) return fail("missing model output");
  *out = nullptr;
  if (device_lost()) return fail_device_lost();
  set_commit_room_verbose(opts && opts->verbose);
  std::shared_ptr<DraftExperts> held_draft_experts;  // the model keeps them (flyx_bmodel::draft_experts)
  DraftExperts* draft_blocks = nullptr;               // theirs, released once bind has copied them
  if (!desc || desc->n_weights < 0 || (desc->n_weights && !desc->weights) || desc->n_blocks < 0 ||
      (desc->n_blocks && !desc->blocks))
    return fail("invalid model tables");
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
    }
    if (!resolve_options(opts ? opts->options : nullptr, &resolved, &err)) return fail("options: " + err);
    audit::start(resolved.alloc_audit.c_str());
    if (!apply_weight_caps(opts, &resolved)) return fail("GPU residency cap exceeds INT_MAX");
    if (!read_weight_residency_options(exact, &resolved)) return fail("invalid exact layer residency");
    // Draft-only experts held in fewer bits: everything below (the estimate, the plan, bind) reads their new views.
    try {
      auto de = std::make_shared<DraftExperts>();
      const double t0 = load_clock();
      if (draft_experts(*desc, resolved, true, de.get())) {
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
      resolved.host_room = opts->ple_host_room;
      resolved.round_rows = opts->round_rows > 0 ? opts->round_rows : 1;
    }
    resolved.keep_expert_archive = resolved.expert_prefill_min != 0;
    std::string nvfp4_decode, expert_path;
    resolve_nvfp4_decode(*desc, &resolved, &nvfp4_decode);
    try {
      resolve_expert_path(*desc, &resolved, &expert_path);
    } catch (const std::exception& e) {
      return fail_exception(e, "open_model: ");
    }
    if (!nvfp4_inputs(*desc, &resolved.kernels.prefill_fp4, &err)) return fail(err);
    resolved.kernels.verbose = opts && opts->verbose;  // a launcher's fallback is said once (launch_took)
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
        if (ple_placement == FLYX_PLE_AUTO) {
          size_t free_b = 0, total_b = 0;
          if (!gpu_memory(&free_b, &total_b) && cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            cudaGetLastError();
            free_b = total_b = 0;
          }
          flyx_load_estimate estimate{};
          flyx_dense_stream_estimate dense{};
          const int rc = exact && free_pinned_ram_bytes
                             ? estimate_load_layout_with_pinned_room(desc, exact, free_b, total_b,
                                                                     *free_pinned_ram_bytes, &estimate, &dense)
                             : exact ? estimate_load_layout(desc, exact, free_b, total_b, &estimate, &dense)
                                     : estimate_load(desc, opts, free_b, total_b, &estimate);
          if (rc != 0) return rc;
          ple_placement = estimate.ple_placement;
        }
        ple_hot_bytes = opts ? opts->ple_hot_bytes : 0;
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
    // The GPU's own table, else its architecture's, unless the options name one or none.
    if (!resolve_tuning(&resolved, &err)) return fail(err);
    const int grid_rows = std::min(prop.maxGridSize[1], prop.maxGridSize[2]);
    if (resolved.prefill_layer_major != 0 && resolved.prefill_layer_major != kLayerMajorAuto &&
        (resolved.prefill_layer_major < kMinLayerMajorSubRows || resolved.prefill_layer_major > grid_rows))
      return fail("options: prefill_layer_major takes 0 (off), auto, or a sub-pass's rows, " +
                  std::to_string(kMinLayerMajorSubRows) + " to " + std::to_string(grid_rows));
    if (resolved.expert_prefill_min < 0)
      resolved.expert_prefill_min = gemm_tuning_expert_prefill(resolved.kernels.tuning);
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
    m->ple_auto = !opts || opts->ple_placement == FLYX_PLE_AUTO;
    m->ple_hot_bytes = ple_hot_bytes;
    m->verbose = opts ? opts->verbose : 0;
    m->kv_fp8 = opts && opts->kv_fp8;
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
      if (!expert_path.empty()) std::fprintf(stderr, "flyx-cuda: expert path %s\n", expert_path.c_str());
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
  double t[6] = {load_clock(), 0, 0, 0, 0, 0};  // the load's steps, for its report
  LoadTimes load_times{};
  try {
    CK(cudaSetDevice(kBackendDevice));
    if (m->opt.strata_copy_timing && !m->opt.strata_copy_chunks) {
      const auto timing = copy_ring_timing(kCopyChunksAuto);
      if (m->verbose && timing.bytes_per_ms > 0)
        std::fprintf(stderr, "flyx-cuda: copy timing %.1f GB/s, %.2f us per added node, %.0f%% overlap\n",
                     timing.bytes_per_ms / 1e6, 1000 * timing.extra_node_ms, 100 * timing.overlap);
    }
    CK(cudaFree(nullptr));  // the context, here rather than in the first upload
    if (m->opt.ddr_probe || (m->opt.expert_hybrid && m->opt.expert_hybrid_share == -3))
      m->ddr = machine_ddr_envelope(m->opt, m->verbose);
    t[1] = load_clock();
    {
      struct Reads {  // the core's, for bind's copies only
        flyx_bmodel* m;
        ~Reads() { m->file_reads = nullptr; }
      } reads{m.get()};
      m->file_reads = opts ? opts->file_reads : nullptr;
      bind(m.get(), *desc, &load_times, free_pinned_ram_bytes);
    }
    t[2] = load_clock();
    if (m->verbose)  // the bf16 residual (residual16): a stack of W4A4 residual adds and no adapters
      std::fprintf(stderr, "flyx-cuda: prefill passes of more than 16 rows keep the residual in %s\n",
                   residual16_model(m.get()) ? "bf16" : "float32");
    std::string why;
    for (const Block& b : m->blocks)
      if (!supported(m.get(), b, &why)) return fail(why);
    make_draft_weights(m.get());
    t[3] = load_clock();
    settle_rows(m.get(), *desc);
    init_qsa_stage_shape(m.get());
    // The buffers rounds need, before the copies of the head kept only for speed: those take what room is left
    // (device_malloc) and go without where none is.
    if (!m->offload || m->offload->allows_batched_rounds() ||
        (!m->opt.layer_residency.empty() && !m->offload->experts()))
      alloc_batch(m.get());  // a different residency can enable batching on this same model
    CK(create_event_flags(&m->prefill_ev, cudaEventDisableTiming));
    t[4] = load_clock();
    make_head_fp8(m.get());
    make_head_w12(m.get());
    CK(cudaDeviceSynchronize());
    const double head_done = load_clock();
    double seq_size_s = 0.0, cache_pages_s = 0.0;
    uint64_t quote_pinned_bytes = 0, cache_pinned_delta = 0;
    if (m->offload && m->offload->maps_experts() && !m->opt.layer_residency.empty()) {
      const flyx_seq_layout session{m->max_ctx, INT32_MAX, FLYX_KV_READ_ALL};
      flyx_seq_size quote{};
      const double seq_t0 = load_clock();
      if (const int rc = seq_size(m.get(), &session, &quote); rc != 0) return rc;
      seq_size_s = load_clock() - seq_t0;
      quote_pinned_bytes = quote.pinned;
      const size_t pinned_before = m->pinned_bytes.load(std::memory_order_relaxed);
      const double cache_t0 = load_clock();
      m->offload->mapped_experts().cache_movable_pages(m.get(), size_t(quote.pinned), free_pinned_ram_bytes);
      cache_pages_s = load_clock() - cache_t0;
      const size_t pinned_after = m->pinned_bytes.load(std::memory_order_relaxed);
      cache_pinned_delta = pinned_after > pinned_before ? pinned_after - pinned_before : 0;
    }
    t[5] = load_clock();
    // The head-copies segment (t[5]-t[4]) split into its three sequential parts, for the load report below to
    // stay comparable: make_head_*+sync, the seq_size quote, and cache_movable_pages with the pinned bytes it
    // actually added (quote.pinned is the headroom it was offered, not what it took).
    if (m->verbose)
      std::fprintf(stderr,
                   "flyx-cuda: head section %.2f s: make_head+sync %.2f s; seq_size %.2f s; "
                   "cache_movable_pages %.2f s (quote pinned %.1f MiB, cached %.1f MiB)\n",
                   t[5] - t[4], head_done - t[4], seq_size_s, cache_pages_s,
                   double(quote_pinned_bytes) / double(1 << 20), double(cache_pinned_delta) / double(1 << 20));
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
                    FLYX_BLOCK_DV, FLYX_BLOCK_DV_LAYER, FLYX_BLOCK_DSPARK, FLYX_BLOCK_DSPARK_LAYER,
                    FLYX_BLOCK_DSPINE, FLYX_BLOCK_DSPINE_LAYER, FLYX_BLOCK_EAGLE4})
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
  // Bind copied the draft-only experts' blocks to the GPU and to the offload's own host pages (which the estimate's
  // host bytes count) and reads none of them later: their heap copy goes, so the model holds no host memory the
  // estimate leaves out.
  if (draft_blocks) {
    const uint64_t freed = draft_blocks->release_blocks();
    if (m->verbose)
      std::fprintf(stderr, "flyx-cuda: draft-only experts: %.0f MiB of re-quantized blocks released after bind\n",
                   double(freed) / (1 << 20));
  }
  if (m->verbose) {
    std::fprintf(stderr, "flyx-cuda: weights %.2f GB on the GPU", m->bytes / 1e9);
    if (m->vision_dev_bytes) std::fprintf(stderr, " (vision %.2f GB)", m->vision_dev_bytes / 1e9);
    if (m->host_bytes) {
      std::fprintf(stderr, ", %.2f GB in host memory", m->host_bytes / 1e9);
      if (m->offload && m->offload->layers())
        std::fprintf(stderr, " (includes streamed layers)");
      else if (m->offload && (m->offload->experts() || m->offload->maps_experts()))
        std::fprintf(stderr, " (includes cold experts, GPU expert budget %d per layer on average)", m->opt.gpu_experts);
      else if (m->vision_host_bytes && m->host_bytes > m->vision_host_bytes)
        std::fprintf(stderr, " (embedding + vision %.2f GB)", m->vision_host_bytes / 1e9);
      else if (m->vision_host_bytes)
        std::fprintf(stderr, " (vision)");
      else
        std::fprintf(stderr, " (the embedding)");
    }
    if (m->vision_disk_bytes) std::fprintf(stderr, ", %.2f GB on disk (vision)", m->vision_disk_bytes / 1e9);
    std::fprintf(stderr, "\n");
    const auto& L = load_times;
    std::fprintf(stderr,
                 "flyx-cuda: load %.2f s: the GPU's context %.2f s; weights %.2f s (GGML blocks: %.2f GB read and laid "
                 "out in %.2f s, waits for their copies %.2f s, for the core's reads of the file %.2f s); drafting "
                 "copies %.2f s; round buffers %.2f s; head copies %.2f s\n",
                 t[5] - t[0], t[1] - t[0], t[2] - t[1], L.file_bytes / 1e9, L.pack_s, L.copy_s, L.read_s, t[3] - t[2],
                 t[4] - t[3], t[5] - t[4]);
  }
  advance_placement_epoch(*m);
  note_open_model(m.get(), true);
  *out = m.release();
  forget_on_fail.armed = false;
  return 0;
}

int open_model(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  return open_model_impl(desc, opts, out, nullptr);
}

int open_layout(const flyx_model_desc* desc, const flyx_open_layout_options* opts, flyx_bmodel** out) {
  if (!opts) return fail("open_layout: missing options");
  return open_model_impl(desc, &opts->open, out, opts);
}

int open_layout_with_pinned_room(const flyx_model_desc* desc, const flyx_open_layout_options* opts,
                                 uint64_t free_pinned_ram_bytes, flyx_bmodel** out) {
  if (!opts) return fail("open_layout_with_pinned_room: missing options");
  return open_model_impl(desc, &opts->open, out, opts, free_pinned_ram_bytes);
}

void close_model(flyx_bmodel* m) {
  if (!m) return;
  if (m->offload && m->offload->maps_experts()) m->offload->mapped_experts().wait_for_adapt();
  note_open_model(m, false);
  const auto& batch = m->batch;
  // (tests/common/shared_rounds.h reads this line: the rounds of several sequences, those from graphs and the graphs,
  // those a launch a sequence, and a DSpark drafter's groups)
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
    // A drafter whose sequences draft together a group at a time (BatchRounds::dspark): how they did.
    if (batch->dspark.prev)
      std::fprintf(stderr, ", %ld drafting sequences in %ld groups of them, %ld of those on the side stream",
                   batch->draft_seqs, batch->draft_groups, batch->draft_side);
    std::fprintf(stderr, "\n");
  }
  // (tests/e2e/inkling2_test.cpp reads this line too: how prompt passes ran their looped attention blocks' loop gate
  // controllers)
  if (m->verbose && (m->loop_together.load() || m->loop_each.load()))
    std::fprintf(stderr,
                 "flyx-cuda: prompt passes: %ld looped attention blocks' controllers together (%ld on planes their "
                 "mixes wrote), %ld a controller a launch\n",
                 m->loop_together.load(), m->loop_mix_planes.load(), m->loop_each.load());
  if (m->offload) m->offload->report(stderr);
  // (tests/e2e/inkling2_test.cpp reads this line: the checkpoints whose rings went to host memory after them,
  // runner.cpp's late_copy, and those given up there)
  if (const uint64_t copied = m->late_copies.load(), lost = m->late_lost.load(); m->verbose && (copied || lost))
    std::fprintf(stderr, "flyx-cuda: %llu checkpoints' rings copied after them, %llu given up at that copy\n",
                 static_cast<unsigned long long>(copied), static_cast<unsigned long long>(lost));
  if (m->opt.bus_bill) forget_bus_bill(m);
  delete m;
  forget_f32_copies();
}

const char* last_error() { return g_error.c_str(); }

int32_t prefill_align(flyx_bmodel* m) { return m->prefill_align; }

// The ABI's batch_rows: launch_batch's limit, the rows a round of several sequences takes in all.
int32_t batch_rows(flyx_bmodel* m) { return m ? m->batch_rows : FLYX_MAX_ROWS; }

// Page-locked, portable (any context may copy through it): a 32K-token snapshot of the 27B (2.3 GB) moves in about
// 0.1 s instead of the second or two that fresh pageable memory took.
void* pinned_alloc(uint64_t bytes) {
  void* p = nullptr;
  if (bytes == 0 || cudaHostAlloc(&p, size_t(bytes), cudaHostAllocPortable) != cudaSuccess) {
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
    if (cudaHostAlloc(&host, try_bytes, cudaHostAllocPortable) != cudaSuccess) {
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

// The unstaged QSA fetch's rate (qsa_fetch_rate, loader/bind.cpp gives the shape): `groups` groups of `group_rows`
// rows (a group's positions times the KV heads) of K, each k_row_bytes, and as many of V, each v_row_bytes (a k8v4
// store's K row is 66 bytes per 64 values, its V row 36), read lane_bytes a lane, at scattered places of a 64 MiB
// mapped page-locked buffer (16 MiB where memory is tight), into device memory: one warmup launch, then the median of
// five event-timed launches, each a scoring tile's fetch (its K rows, then its V rows).
static int probe_qsa_fetch(int k_row_bytes, int v_row_bytes, int lane_bytes, int group_rows, int groups,
                           double* bytes_per_ms) {
  void* host = nullptr;
  void* dev = nullptr;
  int* rows_dev = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t t0 = nullptr, t1 = nullptr;
  struct Guard {
    void*& host;
    void*& dev;
    int*& rows;
    cudaStream_t& stream;
    cudaEvent_t& t0;
    cudaEvent_t& t1;
    ~Guard() {
      if (stream && !device_lost()) (void)cudaStreamSynchronize(stream);
      if (t0) (void)cudaEventDestroy(t0);
      if (t1) (void)cudaEventDestroy(t1);
      if (stream) (void)cudaStreamDestroy(stream);
      if (rows) (void)cudaFree(rows);
      if (dev) (void)cudaFree(dev);
      if (host) (void)cudaFreeHost(host);
    }
  } guard{host, dev, rows_dev, stream, t0, t1};
  const int row_bytes = std::max(k_row_bytes, v_row_bytes);
  const size_t group_bytes = size_t(group_rows) * size_t(row_bytes);
  size_t held = 0;
  for (const size_t try_bytes : {size_t(64) << 20, size_t(16) << 20}) {
    if (try_bytes < 4 * group_bytes) continue;
    if (cudaHostAlloc(&host, try_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
      held = try_bytes;
      break;
    }
    (void)cudaGetLastError();
    host = nullptr;
  }
  if (!held) return fail("qsa_fetch_rate: no page-locked memory for the probe");
  // K's groups in the first half (rows of k_row_bytes), V's in the second (rows of v_row_bytes); the tile's groups
  // spread over them (an LCG's distinct picks), the same groups of each.
  const int cap = int(held / 2 / group_bytes);
  const int take = std::min(groups, cap);
  std::vector<int> picked, rows;
  std::vector<char> used(size_t(cap), 0);
  uint32_t lcg = 12345u;
  while (int(picked.size()) < take) {
    lcg = lcg * 1664525u + 1013904223u;
    const int g = int((lcg >> 8) % uint32_t(cap));
    if (!used[size_t(g)]) used[size_t(g)] = 1, picked.push_back(g);
  }
  for (int g : picked)
    for (int r = 0; r < group_rows; ++r) rows.push_back(g * group_rows + r);
  std::memset(host, 0x5a, held);
  try {
    void* mapped = nullptr;
    CK(cudaHostGetDevicePointer(&mapped, host, 0));
    const int n = int(rows.size());
    uint8_t* const v_host = static_cast<uint8_t*>(mapped) + held / 2;
    dev = device_malloc(size_t(n) * size_t(k_row_bytes + v_row_bytes));
    uint8_t* const v_dev = static_cast<uint8_t*>(dev) + size_t(n) * size_t(k_row_bytes);
    auto fetch = [&] {
      qsa_fetch_probe(mapped, dev, rows_dev, n, k_row_bytes, lane_bytes, stream);
      qsa_fetch_probe(v_host, v_dev, rows_dev, n, v_row_bytes, lane_bytes, stream);
    };
    rows_dev = static_cast<int*>(device_malloc(rows.size() * sizeof(int)));
    CK(create_stream_flags(&stream, cudaStreamNonBlocking));
    // The rows go on the fetch's stream: a cudaMemcpy from pageable memory can return before the device has them, and
    // the kernels on this non-blocking stream do not wait for the legacy stream's copy.
    CK(cudaMemcpyAsync(rows_dev, rows.data(), rows.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    CK(create_event_flags(&t0, cudaEventDefault));
    CK(create_event_flags(&t1, cudaEventDefault));
    fetch();
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(stream));
    float ms[5] = {0, 0, 0, 0, 0};
    for (float& m : ms) {
      CK(cudaEventRecord(t0, stream));
      fetch();
      CK(cudaEventRecord(t1, stream));
      CK(cudaEventSynchronize(t1));
      CK(cudaEventElapsedTime(&m, t0, t1));
    }
    std::sort(ms, ms + 5);
    if (!(ms[2] > 0.0f)) return fail("qsa_fetch_rate: zero elapsed time");
    *bytes_per_ms = double(n) * double(k_row_bytes + v_row_bytes) / double(ms[2]);
    return 0;
  } catch (const OutOfDeviceMemory& e) {
    return fail_exception(e, "qsa_fetch_rate: ");
  } catch (const CudaError& e) {
    return fail_exception(e, "qsa_fetch_rate: ");
  }
}

int measure_qsa_fetch(int k_row_bytes, int v_row_bytes, int lane_bytes, int group_rows, int groups,
                      double* bytes_per_ms) {
  if (!bytes_per_ms || k_row_bytes <= 0 || v_row_bytes <= 0 || group_rows <= 0 || groups <= 0)
    return fail("qsa_fetch_rate: no shape");
  *bytes_per_ms = 0;
  if (device_lost()) return fail_device_lost();
  static HostLinkRateCache cache;
  const auto status = cache.measure(
      kBackendDevice, {k_row_bytes, v_row_bytes, lane_bytes, group_rows, groups}, bytes_per_ms,
      [&](double* out) { return probe_qsa_fetch(k_row_bytes, v_row_bytes, lane_bytes, group_rows, groups, out); });
  return status ? *status : fail("qsa_fetch_rate: could not select the CUDA device");
}

// Per-layer residency/staging observation (ABI 90): checks that target layer `layer`
// is bound with resident device weights or staged offload backing on the open model.
std::vector<std::vector<int>> collect_target_layers(const flyx_bmodel* m) {
  // The core counts target layers the same way (its layer table) and compares: a drafter's layers are none of them
  // (MTP's attention and MLP; a kv-shared MTP drafter's, an attention and an MLP block each), and the MLP an MoE
  // block runs beside its experts is in that block's layer, no feed-forward block of its own.
  std::unordered_set<int> draft_blocks, beside_experts;
  for (const Block& blk : m->blocks) {
    if (const auto* mtp = std::get_if<MtpBlock>(&blk)) {
      if (mtp->attn >= 0) draft_blocks.insert(mtp->attn);
      if (mtp->mlp >= 0) draft_blocks.insert(mtp->mlp);
    } else if (const auto* g = std::get_if<KvSharedMtpBlock>(&blk)) {
      for (int j = 0; j < 2 * g->layers; ++j) draft_blocks.insert(g->first_layer + j);
    } else if (const auto* moe = std::get_if<MoeBlock>(&blk)) {
      if (moe->mlp >= 0) beside_experts.insert(moe->mlp);
    }
  }
  std::vector<std::vector<int>> target_layers;
  bool expecting_ffn = false;
  for (int i = 0; i < int(m->blocks.size()); ++i) {
    if (draft_blocks.count(i) || beside_experts.count(i)) continue;
    const Block& blk = m->blocks[size_t(i)];
    if (std::holds_alternative<AttnBlock>(blk) || std::holds_alternative<GdnBlock>(blk) ||
        std::holds_alternative<RelAttnBlock>(blk)) {
      target_layers.push_back({i});
      expecting_ffn = true;
    } else if (std::holds_alternative<MlpBlock>(blk) || std::holds_alternative<MoeBlock>(blk)) {
      if (expecting_ffn && !target_layers.empty()) {
        target_layers.back().push_back(i);
        expecting_ffn = false;
      } else {
        target_layers.push_back({i});
      }
      if (const auto* moe = std::get_if<MoeBlock>(&blk); moe && moe->mlp >= 0)
        target_layers.back().push_back(moe->mlp);
    }
  }
  return target_layers;
}

int layer_ready(flyx_bmodel* m, int32_t layer) {
  if (!m || layer < 0) return 0;
  if (device_lost()) return fail_device_lost();
  std::shared_lock lock(m->residency_mu);
  const std::vector<std::vector<int>> target_layers = collect_target_layers(m);
  if (layer >= int(target_layers.size())) return 0;
  auto lin_ready = [](const Lin& l) { return l.w != nullptr || l.q != nullptr || l.packed(); };
  auto exp_ready = [](const ExpertMat& e) { return e.w != nullptr || e.q != nullptr || e.packed(); };
  auto offloaded_node_ready = [&](int bi) {
    return m->offload && m->offload->layers() && m->offload->layers()->wraps_node(size_t(bi));
  };
  for (int bi : target_layers[size_t(layer)]) {
    if (offloaded_node_ready(bi)) continue;
    const Block& blk = m->blocks[size_t(bi)];
    if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      if (!lin_ready(a->w_in) || !lin_ready(a->w_out)) return 0;
    } else if (const auto* g = std::get_if<GdnBlock>(&blk)) {
      if (!lin_ready(g->w_in) || !lin_ready(g->w_out)) return 0;
    } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      const bool q_ok = r->stacked_qgr ? lin_ready(r->w_qgr) : lin_ready(r->w_q);
      if (!q_ok || !lin_ready(r->w_k) || !lin_ready(r->w_v) || !lin_ready(r->w_o)) return 0;
    } else if (const auto* mlp = std::get_if<MlpBlock>(&blk)) {
      if (!lin_ready(mlp->w_gu) || !lin_ready(mlp->w_down)) return 0;
    } else if (const auto* moe = std::get_if<MoeBlock>(&blk)) {
      const bool gu_ok = exp_ready(moe->gate_up) || moe->mapped != nullptr || moe->cold_gu != nullptr;
      const bool dn_ok = exp_ready(moe->down) || moe->mapped != nullptr || moe->cold_down != nullptr;
      if (!lin_ready(moe->router) || !gu_ok || !dn_ok) return 0;
    }
  }
  return 1;
}

static int observed_moe_experts(flyx_bmodel* m, const MoeBlock& moe) {
  if (!moe.paged_groups.empty()) {
    int count = 0;
    for (const auto& g : moe.paged_groups)
      if (g.resident) count += g.count;
    return count;
  }
  if (moe.mapped) {
    return m->offload && m->offload->maps_experts()
               ? m->offload->mapped_experts().layer_resident_experts(*moe.mapped)
               : -1;
  }
  if (moe.cold_gu) {
    const int hot = moe.cold_gu->first;
    if (moe.cold_down && moe.cold_down->first == hot &&
        (!moe.separate_gate_up || (moe.cold_up && moe.cold_up->first == hot)))
      return std::clamp(hot, 0, moe.n_experts);
    return -1;
  }
  const auto ready = [](const ExpertMat& e) { return e.w != nullptr || e.q != nullptr || e.packed(); };
  return ready(moe.gate_up) && ready(moe.down) ? std::max(0, moe.n_experts) : -1;
}

int opened_expert_split(flyx_bmodel* m, int32_t* out, uint32_t count) {
  if (!m || !out || device_lost()) return fail("opened_expert_split: unavailable model or output");
  std::shared_lock lock(m->residency_mu);
  const auto layers = collect_target_layers(m);
  if (layers.size() != count) return fail("opened_expert_split: wrong target layer count");
  for (size_t l = 0; l < layers.size(); ++l) {
    out[l] = 0;
    for (int b : layers[l]) {
      const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(b)]);
      if (!moe) continue;
      out[l] = observed_moe_experts(m, *moe);
      if (out[l] < 0) return fail("opened_expert_split: unknown layer residency");
    }
  }
  return 0;
}

int expert_device_page_bytes(flyx_bmodel* m, int32_t layer, int32_t count, uint64_t* out, uint64_t* unbacked) {
  if (!m || !out || device_lost() || !m->offload || !m->offload->maps_experts()) return 1;
  try {
    const auto layers = collect_target_layers(m);
    if (layer < 0 || size_t(layer) >= layers.size()) return 1;
    for (int block : layers[size_t(layer)]) {
      const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(block)]);
      if (moe && moe->mapped)
        return m->offload->mapped_experts().layer_device_page_bytes(*moe->mapped, count, out, unbacked);
    }
    return 1;
  } catch (const std::exception& e) {
    return fail_exception(e, "expert device page bytes: ");
  }
}

int expert_prefill_copy(flyx_bmodel* m, int32_t layer, int32_t count, int32_t* min_rows, uint64_t bytes[3]) {
  if (!m || !min_rows || !bytes || device_lost() || !m->offload || !m->offload->maps_experts()) return 1;
  try {
    const auto layers = collect_target_layers(m);
    if (layer < 0 || size_t(layer) >= layers.size()) return 1;
    for (int block : layers[size_t(layer)]) {
      const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(block)]);
      if (!moe || !moe->mapped) continue;
      auto& runtime = *m->offload;
      const ColdWorkPlan p = runtime.cold_executor().plan_work(
          {CpuWorkKind::cold_expert, moe, moe->mapped->stage_min_rows, true});
      if (!p.supported || !p.read_mapped_pages || !p.stage_mapped_prefill) return 1;
      return runtime.mapped_experts().layer_prefill_copy_bytes(*moe->mapped, count, min_rows, bytes);
    }
    return 1;
  } catch (const std::exception& e) {
    return fail_exception(e, "expert prefill copy: ");
  }
}

// Authoritative post-open placement observation (ABI 90): inspects the open
// model's live blocks, per-layer bound residency pages/matrices, layer-major
// layout, device weight bytes, and backend-owned epoch (never falls back to
// requested options or averages).
int opened_placement(flyx_bmodel* m, flyx_opened_placement* out) {
  if (!m || !out) return fail("opened_placement: null model or output");
  if (device_lost()) return fail_device_lost();
  std::shared_lock lock(m->residency_mu);
  *out = {};
  const std::vector<std::vector<int>> target_layers = collect_target_layers(m);
  auto offloaded_node = [&](int bi) {
    return m->offload && m->offload->layers() && m->offload->layers()->wraps_node(size_t(bi));
  };
  OffloadRuntime* o = m->offload.get();
  int resident_layers = 0;
  int moe_layers = 0;
  int first_resident = -1;
  bool uniform_resident = true;
  bool any_unknown = false;
  for (const auto& layer_blocks : target_layers) {
    bool any_offloaded = false;
    for (int bi : layer_blocks) {
      if (offloaded_node(bi)) {
        any_offloaded = true;
        break;
      }
    }
    if (!any_offloaded) ++resident_layers;
    for (int bi : layer_blocks) {
      const Block& blk = m->blocks[size_t(bi)];
      const auto* moe = std::get_if<MoeBlock>(&blk);
      if (!moe) continue;
      ++moe_layers;
      const int layer_res = observed_moe_experts(m, *moe);
      if (layer_res < 0) {
        any_unknown = true;
      } else if (first_resident < 0) {
        first_resident = layer_res;
      } else if (layer_res != first_resident) {
        uniform_resident = false;
      }
    }
  }
  out->gpu_layers = resident_layers;
  if (moe_layers == 0) {
    out->gpu_experts_per_layer = 0;
  } else if (any_unknown || !uniform_resident || first_resident < 0) {
    out->gpu_experts_per_layer = -1;
  } else {
    out->gpu_experts_per_layer = first_resident;
  }
  if (o && o->maps_experts()) {
    out->cold_path = o->hybrid() ? FLYX_OBSERVED_COLD_GPU_AND_CPU : FLYX_OBSERVED_COLD_GPU_READS_RAM;
  } else if (o && o->experts()) {
    out->cold_path = FLYX_OBSERVED_COLD_CPU;
  } else {
    out->cold_path = FLYX_OBSERVED_COLD_GPU_READS_RAM;
  }
  out->prefill_order = (m->layer_major.sub_rows > 0) ? FLYX_OBSERVED_ORDER_LAYER_BY_LAYER
                                                     : FLYX_OBSERVED_ORDER_PASS_BY_PASS;
  out->device_weight_bytes = m->bytes;
  out->placement_epoch = m->opened_epoch.load(std::memory_order_relaxed);
  return 0;
}

static LayerRing* movable_layers(flyx_bmodel* m) {
  return m->offload && !m->opt.layer_residency.empty() ? m->offload->layers() : nullptr;
}

static bool can_move_layer(const LayerRing& ring, const WeightLayer& layer) {
  return !layer.blocks.empty() && std::all_of(layer.blocks.begin(), layer.blocks.end(),
                                             [&](int block) { return ring.movable(size_t(block)); });
}

int residency_abilities(flyx_bmodel* m, flyx_residency_abilities* out) {
  if (!m || !out) return fail("residency_abilities: null model or output");
  std::shared_lock lock(m->residency_mu);
  *out = {};
  if (auto* ring = movable_layers(m); ring && !m->residency_failed) {
    out->layer_count = uint32_t(ring->weight_layers().size());
    if (paged::has_paged_weights(m)) {
      for (const auto& layer : ring->weight_layers()) out->can_move_at_runtime[layer.kind] = true;
      out->can_move_at_runtime[FLYX_WEIGHT_ROUTED_EXPERT] = m->offload && m->offload->maps_experts();
    } else {
      for (const auto& layer : ring->weight_layers())
        if (can_move_layer(*ring, layer)) out->can_move_at_runtime[layer.kind] = true;
      out->can_move_at_runtime[FLYX_WEIGHT_ROUTED_EXPERT] =
          m->offload->maps_experts() && m->offload->mapped_experts().allows_exact_moves();
    }
  }
  return 0;
}

static std::vector<flyx_layer_residency> read_layer_residency(flyx_bmodel* m, const LayerRing& ring) {
  if (paged::has_paged_weights(m)) return paged::read_paged_weight_residency(m);
  std::vector<flyx_layer_residency> current;
  current.reserve(ring.weight_layers().size());
  for (const auto& layer : ring.weight_layers()) {
    flyx_layer_residency placement{1, 0};
    for (int block : layer.blocks) {
      if (ring.host_resident(size_t(block))) placement.dense_on_device = 0;
      if (const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(block)]))
        placement.resident_experts = observed_moe_experts(m, *moe);
    }
    current.push_back(placement);
  }
  return current;
}

int layer_residency(flyx_bmodel* m, const flyx_layer_residency* target, uint32_t count,
                    flyx_layer_residency* observed, flyx_layer_residency_cost* cost) try {
  if (!m || (target ? !cost : !observed)) return fail("layer_residency: missing input or output");
  const auto start = std::chrono::steady_clock::now();
  if (cost) *cost = {};
  if (device_lost()) return fail_device_lost();
  std::unique_lock lock(m->residency_mu);
  auto* ring = movable_layers(m);
  if (!ring) return 2;
  if (m->residency_failed) return fail("layer_residency: previous driver failure quarantined this model");
  const auto& layers = ring->weight_layers();
  if (count != layers.size()) return fail("layer_residency: wrong layer count");
  if (target && m->offload->maps_experts()) m->offload->mapped_experts().wait_for_adapt(true);
  const auto current = read_layer_residency(m, *ring);
  if (!target) {
    std::copy(current.begin(), current.end(), observed);
    return 0;
  }
  if (m->open_requests > 1 || (m->open_requests == 1 && !m->residency_barrier.load())) return 1;
  std::vector<std::pair<const MappedExpertPair*, int>> experts;
  for (size_t i = 0; i < layers.size(); ++i) {
    const auto& to = target[i];
    if ((to.dense_on_device != 0 && to.dense_on_device != 1) || to.resident_experts < 0)
      return fail("layer_residency: invalid target");
    if (!to.dense_on_device && !can_move_layer(*ring, layers[i]))
      return fail("layer_residency: weights used outside their staging lease");
    if (to.resident_experts == current[i].resident_experts) continue;
    bool found = false;
    for (const int block : layers[i].blocks) {
      const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(block)]);
      if (!moe) continue;
      if (!moe->mapped || to.resident_experts > moe->n_experts)
        return fail("layer_residency: layer has no such movable expert count");
      experts.emplace_back(moe->mapped, to.resident_experts);
      found = true;
    }
    if (!found) return fail("layer_residency: experts requested for a dense layer");
  }
  if (!experts.empty() && !m->offload->mapped_experts().allows_exact_moves())
    return fail("layer_residency: this expert backing cannot move transactionally");
  auto move = ring->prepare_move(m, layers, {target, count});
  if (!move.changes.empty() || !experts.empty()) {
    // A shared submission lock covers enqueuing. Draining under the exclusive
    // lock makes the previous addresses and contents safe to replace.
    CK(cudaDeviceSynchronize());
    // Return idle paged workspace pages to the driver before weight residency grows.
    unmap_prefill_workspace(m, nullptr, /*release_to_driver=*/true);
    flyx_layer_residency_cost measured{};
    if (experts.empty())
      ring->copy_move(m, move, measured);
    else
      m->offload->mapped_experts().move_exact(m, experts, measured, move.pages, move.pinned_donors);
    ring->publish_move(m, move);
    advance_placement_epoch(*m);
    // Destroy superseded backing before reporting the transaction's wall time.
    move.ring.reset();
    move = {};
    measured.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    *cost = measured;
  }
  if (observed) std::copy_n(target, count, observed);
  return 0;
} catch (const std::exception& e) {
  return fail_exception(e, "layer_residency: ");
}

static int expert_move_room(flyx_bmodel* m, flyx_expert_move_room* room) {
  if (!m || !room || device_lost()) return 1;
  std::shared_lock lock(m->residency_mu);
  auto* offload = m->offload.get();
  return offload && offload->maps_experts() ? offload->mapped_experts().expert_move_room(room) : 1;
}

static void drain_model_weight_streams(flyx_bmodel* m) {
  if (!m) return;
  if (m->paged) m->paged->executor().drain();
  paged::drain_paged_weight_streams(m);
  if (m->batch) {
    if (m->batch->st) CK(cudaStreamSynchronize(m->batch->st));
    if (m->batch->side.st) CK(cudaStreamSynchronize(m->batch->side.st));
  }
  std::lock_guard<std::mutex> slock(m->active_seqs_mu);
  for (flyx_seq* seq : m->active_seqs) {
    if (!seq) continue;
    if (seq->st) CK(cudaStreamSynchronize(seq->st));
    if (seq->side.st) CK(cudaStreamSynchronize(seq->side.st));
    if (seq->expert_side.st) CK(cudaStreamSynchronize(seq->expert_side.st));
    if (seq->ahead_side.st) CK(cudaStreamSynchronize(seq->ahead_side.st));
    if (seq->gather_side.st) CK(cudaStreamSynchronize(seq->gather_side.st));
  }
}

static int set_resource_plan(flyx_bmodel* m, const flyx_resource_plan* plan) {
  if (!m) return fail("set_resource_plan: null model");
  if (device_lost()) return fail_device_lost();
  if (!vmm_supported()) return fail("set_resource_plan: CUDA VMM is not supported on this device");
  try {
    std::unique_lock<std::shared_mutex> residency(m->residency_mu);
    std::lock_guard<std::mutex> lock(m->prefill_mu);
    if (!plan) {
      if (paged::has_paged_weights(m)) drain_model_weight_streams(m);
      if (m->paged) m->paged->load_plan(nullptr);
      paged::on_paged_plan_cleared(m);
      return 0;
    }
    if (!m->paged) {
      auto on_dev = [m](int64_t delta) {
        if (delta >= 0) m->paged_dev_bytes.fetch_add(size_t(delta), std::memory_order_relaxed);
        else m->paged_dev_bytes.fetch_sub(size_t(-delta), std::memory_order_relaxed);
      };
      auto on_host = [m](int64_t delta) {
        if (delta >= 0) m->pinned_bytes.fetch_add(size_t(delta), std::memory_order_relaxed);
        else m->pinned_bytes.fetch_sub(size_t(-delta), std::memory_order_relaxed);
      };
      auto on_pageable = [m](int64_t delta) {
        if (delta >= 0) m->pageable_weight_bytes.fetch_add(size_t(delta), std::memory_order_relaxed);
        else m->pageable_weight_bytes.fetch_sub(size_t(-delta), std::memory_order_relaxed);
      };
      uint32_t classes = paged::kActivePagedClasses;
      if (m->need.max_bank == 0) {
        // Linear-residual models update one carried hidden buffer in place (no AttnRes/loop residual banks),
        // so row_result / feature_tap objects do not need streaming-arena VRAM or host write-backs.
        classes &= ~(paged::object_class_bit(paged::ObjectClass::row_result) |
                     paged::object_class_bit(paged::ObjectClass::feature_tap));
      }
      m->paged.reset(new paged::PagedRuntime(/*device=*/-1, classes, std::move(on_dev),
                                             std::move(on_host), /*register_audit=*/true, std::move(on_pageable)));
    }
    if (plan->phase == 4u) {
      m->paged->load_plan(plan, false);
      if (plan->out_active_classes_mask) {
        *plan->out_active_classes_mask = m->paged->active_classes_mask();
      }
      return 0;
    }
    const auto pub_t0 = std::chrono::steady_clock::now();
    // Drain only the streams on this model that can access migrating weight objects, and only when the resident
    // pin set or bound weight base pointers actually change (B3: never cudaDeviceSynchronize).
    if (paged::has_paged_weights(m) &&
        (paged::plan_changes_paged_weights(m, plan) ||
         (m->paged->has_plan() && m->paged->plan_phase() != plan->phase))) {
      drain_model_weight_streams(m);
    }
    if (m->prefill_ev && (plan->phase == 0u || plan->phase == 1u) && m->paged->has_plan() &&
        m->paged->plan_phase() != plan->phase) {
      CK(cudaEventSynchronize(m->prefill_ev));
    }
    const auto pub_t1 = std::chrono::steady_clock::now();
    const bool preserve_resident_kv =
        paged::owner_state_to_keep(m->paged_kv_owner, m->active_seqs_mu, [](const flyx_seq& owner) {
          for (cudaStream_t st : {owner.st, owner.side.st, owner.expert_side.st, owner.gather_side.st})
            if (st) CK(cudaStreamSynchronize(st));
        });
    // Before an executable plan (phase 0/1) pins resident weights into ObjectTable, ensure legacy
    // WeightPages/LayerRing weights have been migrated out of VRAM into packed host slabs so legacy + paged
    // VRAM are never simultaneously live. Phase 3 reserves VAs only before load probes; phase 2 is the post-probe
    // load publish that triggers migration.
    if (plan->phase != 2u && plan->phase != 3u && m->paged->has_plan()) {
      paged::migrate_paged_weights_if_needed(m);
    }
    // A plan handing cold experts to the CPU is checked, and the CPU workers started, before load_plan changes
    // anything bound; refused here, the bound plan stays as it was (no clearing as in the catch below).
    if (plan->phase != 3u) {
      try {
        paged::prepare_cpu_cold_experts(m, plan);
      } catch (const std::exception& e) {
        return fail_exception(e, "set_resource_plan: ");
      }
    }
    const paged::VmmStats vmm_before = m->paged->load_vmm_stats();
    const uintptr_t arena_va_before = reinterpret_cast<uintptr_t>(m->paged->objects().stream_arena_ptr());
    std::vector<flyx_res_object> probed_objects;
    flyx_resource_plan effective_plan = *plan;
    if ((plan->phase == 2u || plan->phase == 3u) && plan->objects && plan->n_objects > 0) {
      probed_objects.assign(plan->objects, plan->objects + plan->n_objects);
      paged::probe_packed_weight_bytes(m, &probed_objects);
      effective_plan.objects = probed_objects.data();
    }
    m->paged->load_plan(&effective_plan, preserve_resident_kv);
    const uintptr_t arena_va_after = reinterpret_cast<uintptr_t>(m->paged->objects().stream_arena_ptr());
    if (arena_va_before != 0 && arena_va_after != arena_va_before) {
      // Shared phase pool VA relocated on growth: invalidate any captured decode graphs holding the old base.
      m->opened_epoch.fetch_add(1, std::memory_order_relaxed);
    }
    const paged::VmmStats vmm_after = m->paged->load_vmm_stats();
    const auto pub_t2 = std::chrono::steady_clock::now();
    if (plan->phase != 3u) {
      paged::bind_active_class_objects(m);
    }
    if (plan->out_object_bytes && !probed_objects.empty()) {
      for (uint32_t i = 0; i < plan->n_objects; ++i) {
        plan->out_object_bytes[i] = probed_objects[i].bytes;
      }
    }
    const auto pub_t3 = std::chrono::steady_clock::now();
    if (plan->out_active_classes_mask) {
      *plan->out_active_classes_mask = m->paged->active_classes_mask();
    }
    // In decode (phase 1), trim excess idle pages left over from prefill workspace/streaming so decode KV & graphs
    // have full VRAM room while resident weight pins stay untouched.
    if (plan->phase == 1u && m->paged) {
      m->paged->device_pool().trim(0);
    }
    const auto pub_t4 = std::chrono::steady_clock::now();
    if (m->verbose && (plan->phase == 0u || plan->phase == 1u)) {
      const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
      const uint64_t map_g = vmm_after.map_granules - vmm_before.map_granules;
      const uint64_t unmap_g = vmm_after.unmap_granules - vmm_before.unmap_granules;
      const uint64_t acc_g = vmm_after.access_granules - vmm_before.access_granules;
      const double map_ms = vmm_after.map_ms - vmm_before.map_ms;
      const double unmap_ms = vmm_after.unmap_ms - vmm_before.unmap_ms;
      const double acc_ms = vmm_after.access_ms - vmm_before.access_ms;
      const double create_ms = vmm_after.create_ms - vmm_before.create_ms;
      const auto& ld = m->paged->last_load_diag();
      std::fprintf(stderr,
                   "flyx-cuda: paged publish (phase=%u): total=%.2f ms (drain=%.2f load=%.2f "
                   "[map=%llu g/%.2f unmap=%llu g/%.2f acc=%llu g/%.2f create=%.2f | "
                   "lay=%.1f ret=%zu/%.1f reloc=%zu(%.0fM)/%.1f stepC=%zu(%.0fM)/%.1f retier=%.1f swb=%.1f] "
                   "bind=%.2f trim=%.2f)\n",
                   plan->phase, ms(pub_t0, pub_t4), ms(pub_t0, pub_t1), ms(pub_t1, pub_t2),
                   (unsigned long long)map_g, map_ms, (unsigned long long)unmap_g, unmap_ms,
                   (unsigned long long)acc_g, acc_ms, create_ms,
                   ld.layout_ms, ld.retire_count, ld.retire_d2h_ms,
                   ld.reloc_count, double(ld.reloc_bytes) / double(1ull << 20), ld.reloc_d2h_ms,
                   ld.stepc_count, double(ld.stepc_bytes) / double(1ull << 20), ld.stepc_h2d_ms,
                   ld.retier_ms, ld.scratch_wb_ms,
                   ms(pub_t2, pub_t3), ms(pub_t3, pub_t4));
    }
    return 0;
  } catch (const std::exception& e) {
    if (m && m->paged && !paged::has_paged_weights(m)) {
      m->paged->load_plan(nullptr);
      paged::on_paged_plan_cleared(m);
    }
    return fail_exception(e, "set_resource_plan: ");
  }
}

static int legacy_migratable_host_bytes(flyx_bmodel* m, uint64_t* out_bytes) {
  if (!out_bytes) return fail("legacy_migratable_host_bytes: null out_bytes");
  *out_bytes = m ? paged::legacy_migratable_host_bytes(m) : 0;
  return 0;
}

int measure_layer_move(flyx_bmodel* m, uint32_t layer, flyx_layer_residency_cost* cost) try {
  if (!m || !cost) return fail("measure_layer_move: missing model or output");
  *cost = {};
  if (device_lost()) return fail_device_lost();
  std::unique_lock lock(m->residency_mu);
  auto* ring = movable_layers(m);
  if (!ring || m->residency_failed) return 2;
  if (layer >= ring->weight_layers().size()) return fail("measure_layer_move: layer out of range");
  if (m->open_requests) return 1;
  const auto& weights = ring->weight_layers()[layer];
  if (!can_move_layer(*ring, weights)) return 2;
  const auto start = std::chrono::steady_clock::now();
  CK(cudaDeviceSynchronize());
  flyx_layer_residency_cost measured{};
  ring->measure_move(m, weights, measured);
  measured.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  *cost = measured;
  return 0;
} catch (const std::exception& e) {
  return fail_exception(e, "measure_layer_move: ");
}

// ABI 90 (PR 4) read-only observation hooks: inspect actual per-layer/per-expert backing and router hit counters.
int expert_host_copy(flyx_bmodel* m, int32_t layer, int32_t expert) {
  if (!m || layer < 0 || expert < 0) return -1;
  if (device_lost()) return -1;
  std::shared_lock lock(m->residency_mu);
  const std::vector<std::vector<int>> target_layers = collect_target_layers(m);
  if (layer >= int(target_layers.size())) return -1;
  const MoeBlock* moe = nullptr;
  for (int bi : target_layers[size_t(layer)]) {
    if (const auto* blk = std::get_if<MoeBlock>(&m->blocks[size_t(bi)])) {
      moe = blk;
      break;
    }
  }
  if (!moe || expert >= moe->n_experts) return -1;
  OffloadRuntime* o = m->offload.get();
  if (moe->mapped != nullptr) {
    if (!o || !o->maps_experts()) return -1;
    return o->mapped_experts().layer_expert_host_copy(*moe->mapped, expert);
  }
  if (paged::has_paged_weights(m) && !moe->paged_groups.empty()) {
    const int hc = paged::is_paged_expert_gpu_host_accessible(m, moe, expert);
    if (hc >= 0) return hc;
  }
  if (moe->cold_gu != nullptr) {
    if (!o) return -1;
    return o->cold_expert_host_copy(*moe, expert);
  }
  auto exp_ready = [](const ExpertMat& e) { return e.w != nullptr || e.q != nullptr || e.packed(); };
  if (exp_ready(moe->gate_up) && exp_ready(moe->down)) return 0;
  return -1;
}

int router_hits(flyx_bmodel* m, int32_t layer, uint64_t* out_distinct, uint64_t* out_rows, uint64_t* per_expert,
                int32_t n_per_expert) {
  if (!m || layer < 0) return -1;
  if (n_per_expert < 0 || (n_per_expert > 0 && !per_expert)) return -1;
  if (device_lost()) return -1;
  std::shared_lock lock(m->residency_mu);
  const std::vector<std::vector<int>> target_layers = collect_target_layers(m);
  if (layer >= int(target_layers.size())) return -1;
  const MoeBlock* moe = nullptr;
  for (int bi : target_layers[size_t(layer)]) {
    if (const auto* blk = std::get_if<MoeBlock>(&m->blocks[size_t(bi)])) {
      moe = blk;
      break;
    }
  }
  if (!moe || moe->n_experts <= 0) return -1;
  if (!moe->paged_groups.empty() && moe->route_histogram != nullptr) {
    const int rc = paged::read_paged_router_hits(m, moe, out_distinct, out_rows, per_expert, n_per_expert);
    if (rc == 0) return 0;
  }
  OffloadRuntime* o = m->offload.get();
  if (moe->mapped != nullptr && o && o->maps_experts()) {
    return o->mapped_experts().layer_router_hits(*moe->mapped, out_distinct, out_rows, per_expert, n_per_expert);
  }
  if (moe->cold_gu != nullptr && o && o->experts()) {
    return o->cold_router_hits(*moe, out_distinct, out_rows, per_expert, n_per_expert);
  }
  return -1;
}

// ABI 113 (appended): the decode expert profile's blend for a target layer, router_hits' addressing.  Host only: the
// file was read at open (ExpertAddressSpace::load_profile); the layer's key is its mapped pair's, or once its planes
// are paged the one the migration kept (paged::paged_layer_profile_weights).
int expert_prior_scores(flyx_bmodel* m, int32_t layer, double* out, int32_t n) {
  if (!m || !out || layer < 0 || n <= 0) return -1;
  try {
    std::shared_lock lock(m->residency_mu);
    OffloadRuntime* o = m->offload.get();
    if (!o || !o->maps_experts()) return -1;
    const std::vector<std::vector<int>> target_layers = collect_target_layers(m);
    if (layer >= int(target_layers.size())) return -1;
    const MoeBlock* moe = nullptr;
    int block = -1;
    for (int bi : target_layers[size_t(layer)]) {
      if (const auto* blk = std::get_if<MoeBlock>(&m->blocks[size_t(bi)])) {
        moe = blk;
        block = bi;
        break;
      }
    }
    if (!moe || moe->n_experts != n) return -1;
    std::pair<int, int> weights;
    if (moe->mapped) weights = moe->mapped->weights;
    else if (!paged::paged_layer_profile_weights(m, block, &weights)) return -1;
    return o->mapped_experts().profile_scores(weights, out, size_t(n)) ? 0 : -1;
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

const flyx_backend_api kApi = {
    FLYX_BACKEND_ABI_VERSION, sizeof(flyx_backend_api), "cuda",
    probe, open_model, close_model, lower, plan_free, seq_new, seq_free,
    prefill, launch, read_result, rewind, checkpoint, restore, set_oracle, last_error, memory, seq_bytes,
    prefill_align, device_stats, ready, set_reply, snapshot_bytes, snapshot_save, snapshot_load, launch_batch,
    pinned_alloc, pinned_free, read_logits, seq_new_in, seq_size, trim, graph_stats, prefill_snapshot,
    encode_vision, prefill_ex, estimate_load, draft_weights_active, replay_head, prepare_strata_advice,
    request_boundary, set_expert_residency, measure_link_rate, plan_facts, plan_apply, prefill_rows_like,
    expert_cold_routes, host_copy_rate, estimate_cold_routes, measure_attention, qsa_fetch_rate, seq_limits,
    keep_lent_pages, vision_room, host_pinned, warm_prefill_rows,
    free_pinned_ram_bytes,
    layer_ready,
    opened_placement,
    expert_host_copy,
    router_hits,
    estimate_load_layout,
    open_layout,
    opened_expert_split,
    estimate_load_layout_with_pinned_room,
    open_layout_with_pinned_room,
    layer_residency,
    residency_abilities,
    measure_layer_move,
    prefill_workspace,
    startup_query_switches, startup_measure_event_overhead, startup_measure_pcie,
    startup_measure_stages, startup_measure_cpu_moe, startup_measure_graph_capture,
    startup_measure_concurrent_ram,
    backend_abilities, prefill_workspace_budget,
    set_expert_residency_layers,
    expert_device_page_bytes,
    expert_prefill_copy,
    startup_measure_clocked_stages,
    expert_move_room,
    set_resource_plan,
    legacy_migratable_host_bytes,
    prefill_carried_workspace,
    last_pass_telemetry,
    cold_layer_caps,
    seq_kv_geometry,           // ABI 113: runtime/state.cpp, seq_size's dry build
    prefill_workspace_minimum,  // ABI 113: runtime/state.cpp, the forced-split carve floor (0 otherwise)
    expert_prior_scores,        // ABI 113: the decode expert profile's blend for the planner's seed (above)
    batch_rows,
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
