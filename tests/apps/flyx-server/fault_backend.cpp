// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Test-only delegating backend (libflyx-test-fault) wrapping sibling libflyx-cpu_ref for end-to-end flyx serve
// device-failure and persistent-OOM tests on pure CPU.
//
// Backend options (--backend-opt):
//   trigger=PATH   file whose first token selects injected fault mode:
//                    "device" -> latches sticky FLYX_ERR_DEVICE on next prefill/rewind/read/memory
//                    "oom"    -> returns FLYX_ERR_OOM on prefill/prefill_ex
//                    absent/empty -> delegates cleanly to cpu_ref
//   release=PATH   optional gate file: when set, a triggered fault waits until PATH exists (bounded 10s safety
//                  timeout) before returning, so concurrent requests can queue deterministically behind it
//   delay_ms=N     optional delay (ms) before injecting a fault (used when release= is not set)
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>

#include "flyx/backend_abi.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

constexpr const char* kDeviceFaultMsg = "the GPU's CUDA context failed (test); restart flyx";
constexpr const char* kOomFaultMsg = "cudaEventRecord(s->idle_ev, s->st): out of memory (test)";

enum class FaultMode { kNone, kDevice, kOom };

std::mutex g_mu;
const flyx_backend_api* g_cpu = nullptr;
flyx_backend_api g_api{};
bool g_initialized = false;
std::string g_trigger_path;
std::string g_release_path;
int g_delay_ms = 0;
std::atomic<bool> g_device_latched{false};
std::atomic<bool> g_last_oom{false};

std::filesystem::path this_module_dir() {
#if defined(_WIN32)
  HMODULE mod = nullptr;
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCSTR>(&this_module_dir), &mod))
    return {};
  std::wstring buf(32768, L'\0');
  const DWORD n = GetModuleFileNameW(mod, buf.data(), static_cast<DWORD>(buf.size()));
  if (n == 0 || n >= buf.size()) return {};
  buf.resize(n);
  return std::filesystem::path(buf).parent_path();
#else
  Dl_info info{};
  if (dladdr(reinterpret_cast<void*>(&this_module_dir), &info) == 0 || !info.dli_fname) return {};
  return std::filesystem::path(info.dli_fname).parent_path();
#endif
}

const flyx_backend_api* load_cpu_ref() {
  const std::filesystem::path dir = this_module_dir();
  if (dir.empty()) return nullptr;
#if defined(_WIN32)
  const std::filesystem::path lib_path = dir / L"libflyx-cpu_ref.dll";
  HMODULE h = LoadLibraryW(lib_path.c_str());
  if (!h) return nullptr;
  auto entry = reinterpret_cast<flyx_backend_entry_fn>(GetProcAddress(h, FLYX_BACKEND_ENTRY));
  return entry ? entry() : nullptr;
#else
  const std::filesystem::path lib_path = dir / "libflyx-cpu_ref.so";
  void* h = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) return nullptr;
  auto entry = reinterpret_cast<flyx_backend_entry_fn>(dlsym(h, FLYX_BACKEND_ENTRY));
  return entry ? entry() : nullptr;
#endif
}

FaultMode read_fault_mode() {
  if (g_device_latched.load(std::memory_order_acquire)) return FaultMode::kDevice;
  std::string path;
  {
    std::lock_guard<std::mutex> lock(g_mu);
    path = g_trigger_path;
  }
  if (path.empty()) return FaultMode::kNone;
  const std::filesystem::path fs_path(
      std::u8string_view(reinterpret_cast<const char8_t*>(path.data()), path.size()));
  std::ifstream f(fs_path);
  if (!f) return FaultMode::kNone;
  std::string word;
  f >> word;
  if (word == "device") return FaultMode::kDevice;
  if (word == "oom") return FaultMode::kOom;
  return FaultMode::kNone;
}

void maybe_delay() {
  std::string release_path;
  int ms = 0;
  {
    std::lock_guard<std::mutex> lock(g_mu);
    release_path = g_release_path;
    ms = g_delay_ms;
  }
  if (!release_path.empty()) {
    const std::filesystem::path fs_path(
        std::u8string_view(reinterpret_cast<const char8_t*>(release_path.data()), release_path.size()));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    std::error_code ec;
    while (!std::filesystem::exists(fs_path, ec) && std::chrono::steady_clock::now() < deadline) {
      ec.clear();
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return;
  }
  if (ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

int wrap_open(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  std::string filtered;
  std::string trigger;
  std::string release;
  int delay = 0;
  if (opts && opts->options && *opts->options) {
    const std::string all = opts->options;
    for (size_t at = 0; at < all.size();) {
      size_t end = all.find(',', at);
      if (end == std::string::npos) end = all.size();
      const std::string kv = all.substr(at, end - at);
      at = end + 1;
      if (kv.rfind("trigger=", 0) == 0) {
        trigger = kv.substr(8);
      } else if (kv.rfind("release=", 0) == 0) {
        release = kv.substr(8);
      } else if (kv.rfind("delay_ms=", 0) == 0) {
        delay = std::atoi(kv.substr(9).c_str());
      } else if (!kv.empty()) {
        if (!filtered.empty()) filtered += ',';
        filtered += kv;
      }
    }
  }
  {
    std::lock_guard<std::mutex> lock(g_mu);
    g_trigger_path = trigger;
    g_release_path = release;
    g_delay_ms = delay;
  }
  g_device_latched.store(false, std::memory_order_release);
  g_last_oom.store(false, std::memory_order_release);
  if (!opts) return g_cpu->open(desc, nullptr, out);
  flyx_open_options forwarded = *opts;
  forwarded.options = filtered.empty() ? nullptr : filtered.c_str();
  return g_cpu->open(desc, &forwarded, out);
}

int wrap_memory(flyx_bmodel* m, flyx_memory_info* out) {
  if (g_device_latched.load(std::memory_order_acquire)) return FLYX_ERR_DEVICE;
  return g_cpu->memory(m, out);
}

int inject_fault_if_armed(bool allow_delay) {
  const bool already_latched = g_device_latched.load(std::memory_order_acquire);
  if (already_latched) return FLYX_ERR_DEVICE;
  const FaultMode mode = read_fault_mode();
  if (mode == FaultMode::kDevice) {
    if (allow_delay) maybe_delay();
    g_device_latched.store(true, std::memory_order_release);
    g_last_oom.store(false, std::memory_order_release);
    return FLYX_ERR_DEVICE;
  }
  if (mode == FaultMode::kOom) {
    if (allow_delay) maybe_delay();
    g_last_oom.store(true, std::memory_order_release);
    return FLYX_ERR_OOM;
  }
  g_last_oom.store(false, std::memory_order_release);
  return 0;
}

int wrap_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  if (const int rc = inject_fault_if_armed(/*allow_delay=*/true); rc != 0) return rc;
  return g_cpu->prefill(p, s, t, n, g);
}

int wrap_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  if (const int rc = inject_fault_if_armed(/*allow_delay=*/true); rc != 0) return rc;
  return g_cpu->prefill_ex(p, s, in, g);
}

int wrap_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  if (const int rc = inject_fault_if_armed(/*allow_delay=*/true); rc != 0) return rc;
  return g_cpu->launch(p, s, g);
}

int wrap_launch_batch(flyx_plan* const* p, flyx_seq* const* s, const flyx_gen_params* const* g, int32_t n) {
  if (const int rc = inject_fault_if_armed(/*allow_delay=*/true); rc != 0) return rc;
  return g_cpu->launch_batch(p, s, g, n);
}

int wrap_rewind(flyx_seq* s, int32_t pos, int32_t anchor) {
  if (const int rc = inject_fault_if_armed(/*allow_delay=*/true); rc != 0) return rc;
  return g_cpu->rewind(s, pos, anchor);
}

int wrap_read(flyx_seq* s, flyx_round_result* r) {
  if (const int rc = inject_fault_if_armed(/*allow_delay=*/false); rc != 0) return rc;
  return g_cpu->read(s, r);
}

const char* wrap_last_error() {
  if (g_device_latched.load(std::memory_order_acquire)) return kDeviceFaultMsg;
  if (g_last_oom.load(std::memory_order_acquire)) return kOomFaultMsg;
  return g_cpu->last_error();
}

}  // namespace

extern "C" FLYX_BACKEND_EXPORT const flyx_backend_api* flyx_backend_get_api() {
  std::lock_guard<std::mutex> lock(g_mu);
  if (g_initialized) return g_cpu ? &g_api : nullptr;
  g_initialized = true;
  g_cpu = load_cpu_ref();
  if (!g_cpu) return nullptr;
  g_api = *g_cpu;
  g_api.name = "test-fault";
  g_api.open = wrap_open;
  g_api.memory = wrap_memory;
  g_api.prefill = wrap_prefill;
  g_api.prefill_ex = wrap_prefill_ex;
  g_api.launch = wrap_launch;
  g_api.launch_batch = wrap_launch_batch;
  g_api.rewind = wrap_rewind;
  g_api.read = wrap_read;
  g_api.last_error = wrap_last_error;
  return &g_api;
}
