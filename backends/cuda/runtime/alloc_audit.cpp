// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The allocation audit's recorder (alloc_audit.h).
#include "backends/cuda/runtime/alloc_audit.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace flyx::cuda::audit {

std::atomic<bool> g_on{false};

namespace {

struct Live {
  size_t bytes = 0;
  bool runtime = false;  // cudaMalloc: whether it is still allocated can be asked of the driver
  std::function<size_t()> measure;  // an object whose bytes change (dynamic)
  std::string api, scope, name, file;
  unsigned line = 0;
};

struct Recorder {
  std::mutex mu;
  std::FILE* out = nullptr;
  std::map<uintptr_t, Live> live;
  uint64_t steps = 0;
  void open(const char* path) {
    std::lock_guard<std::mutex> lock(mu);
    if (out || !path || !*path) return;
    out = std::fopen(path, "w");
    if (out) g_on.store(true, std::memory_order_relaxed);
  }
  ~Recorder() {
    if (out) std::fclose(out);
  }
};

Recorder& recorder() {
  static Recorder r;
  return r;
}

struct ThreadTag {
  std::vector<std::pair<std::string, std::string>> scopes;
  std::string weight;
};
thread_local ThreadTag t_tag;

std::string escaped(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += (unsigned char)c < 0x20 ? ' ' : c;
  }
  return out;
}

// The path from the repository's top directory on.
std::string repo_path(const char* file) {
  const std::string f = file ? file : "";
  for (const char* top : {"backends", "core", "models", "ops", "apps"}) {
    for (const char sep : {'/', '\\'}) {
      const std::string key = std::string(1, sep) + top + sep;
      const size_t at = f.rfind(key);
      if (at != std::string::npos) return f.substr(at + 1);
    }
  }
  return f;
}

void drop_dead(Recorder& r) {
  for (auto it = r.live.begin(); it != r.live.end();) {
    bool dead = false;
    if (it->second.runtime) {
      cudaPointerAttributes attr{};
      const cudaError_t e = cudaPointerGetAttributes(&attr, reinterpret_cast<const void*>(it->first));
      if (e != cudaSuccess) {
        (void)cudaGetLastError();
        dead = true;
      } else if (attr.type == cudaMemoryTypeUnregistered) {
        dead = true;
      }
    }
    if (dead) {
      std::fprintf(r.out, "{\"ev\":\"free\",\"p\":%llu}\n", (unsigned long long)it->first);
      it = r.live.erase(it);
    } else {
      ++it;
    }
  }
}

}  // namespace

void start(const char* path) { recorder().open(path); }

void alloc_slow(const void* p, size_t bytes, const char* api, const std::source_location& where) {
  if (!p) return;
  Recorder& r = recorder();
  std::lock_guard<std::mutex> lock(r.mu);
  if (!r.out) return;
  const std::string scope = t_tag.scopes.empty() ? std::string() : t_tag.scopes.back().first;
  const std::string name = t_tag.scopes.empty() ? t_tag.weight : t_tag.scopes.back().second;
  r.live[reinterpret_cast<uintptr_t>(p)] = {bytes, std::string(api) == "cudaMalloc", {}, api, scope, name,
                                            repo_path(where.file_name()), where.line()};
  std::fprintf(r.out, "{\"ev\":\"alloc\",\"p\":%llu,\"bytes\":%llu,\"api\":\"%s\",\"scope\":\"%s\",\"name\":\"%s\",\"file\":\"%s\",\"line\":%u}\n",
               (unsigned long long)reinterpret_cast<uintptr_t>(p), (unsigned long long)bytes, api, escaped(scope).c_str(),
               escaped(name).c_str(), escaped(repo_path(where.file_name())).c_str(), where.line());
}

void free_slow(const void* p) {
  if (!p) return;
  Recorder& r = recorder();
  std::lock_guard<std::mutex> lock(r.mu);
  if (!r.out) return;
  if (r.live.erase(reinterpret_cast<uintptr_t>(p)) == 0) return;
  std::fprintf(r.out, "{\"ev\":\"free\",\"p\":%llu}\n", (unsigned long long)reinterpret_cast<uintptr_t>(p));
}

void extent_slow(const void* p, size_t bytes, std::string_view name, const std::source_location& where) {
  if (!p) return;
  Recorder& r = recorder();
  std::lock_guard<std::mutex> lock(r.mu);
  if (!r.out) return;
  std::fprintf(r.out, "{\"ev\":\"extent\",\"p\":%llu,\"bytes\":%llu,\"name\":\"%s\",\"file\":\"%s\",\"line\":%u}\n",
               (unsigned long long)reinterpret_cast<uintptr_t>(p), (unsigned long long)bytes, escaped(name).c_str(),
               escaped(repo_path(where.file_name())).c_str(), where.line());
}

// The objects whose bytes change, measured now: a changed one is written again as an allocation of its new size.
static void measure_dynamic(Recorder& r) {
  for (auto& [id, e] : r.live) {
    if (!e.measure) continue;
    const size_t now = e.measure();
    if (now == e.bytes) continue;
    e.bytes = now;
    std::fprintf(r.out, "{\"ev\":\"alloc\",\"p\":%llu,\"bytes\":%llu,\"api\":\"%s\",\"scope\":\"%s\",\"name\":\"%s\",\"file\":\"%s\",\"line\":%u}\n",
                 (unsigned long long)id, (unsigned long long)now, e.api.c_str(), escaped(e.scope).c_str(),
                 escaped(e.name).c_str(), escaped(e.file).c_str(), e.line);
  }
}

void step_slow(const char* kind, int block, int rows) {
  Recorder& r = recorder();
  std::lock_guard<std::mutex> lock(r.mu);
  if (!r.out) return;
  drop_dead(r);
  measure_dynamic(r);
  uint64_t total = 0;
  for (const auto& e : r.live) total += e.second.bytes;
  std::fprintf(r.out, "{\"ev\":\"step\",\"n\":%llu,\"kind\":\"%s\",\"block\":%d,\"rows\":%d,\"live\":%llu}\n",
               (unsigned long long)r.steps++, kind, block, rows, (unsigned long long)total);
  std::fflush(r.out);
}

void phase_slow(std::string_view name) {
  Recorder& r = recorder();
  std::lock_guard<std::mutex> lock(r.mu);
  if (!r.out) return;
  drop_dead(r);
  measure_dynamic(r);
  uint64_t total = 0;
  for (const auto& e : r.live) total += e.second.bytes;
  std::fprintf(r.out, "{\"ev\":\"phase\",\"name\":\"%s\",\"live\":%llu}\n", escaped(name).c_str(), (unsigned long long)total);
  std::fflush(r.out);
}

void dynamic_slow(const void* id, const char* api, std::function<size_t()> bytes, const std::source_location& where) {
  if (!id) return;
  Recorder& r = recorder();
  std::lock_guard<std::mutex> lock(r.mu);
  if (!r.out) return;
  const std::string scope = t_tag.scopes.empty() ? std::string() : t_tag.scopes.back().first;
  const std::string name = t_tag.scopes.empty() ? t_tag.weight : t_tag.scopes.back().second;
  Live e{0, false, std::move(bytes), api, scope, name, repo_path(where.file_name()), where.line()};
  r.live[reinterpret_cast<uintptr_t>(id)] = std::move(e);
}

void dynamic_drop_slow(const void* id) {
  Recorder& r = recorder();
  std::lock_guard<std::mutex> lock(r.mu);
  if (!r.out) return;
  auto it = r.live.find(reinterpret_cast<uintptr_t>(id));
  if (it == r.live.end()) return;
  r.live.erase(it);
  std::fprintf(r.out, "{\"ev\":\"free\",\"p\":%llu}\n", (unsigned long long)reinterpret_cast<uintptr_t>(id));
}

void name_slow(std::string_view name) { t_tag.weight.assign(name.data(), name.size()); }

void scope_enter(std::string_view what, std::string_view name) {
  t_tag.scopes.emplace_back(std::string(what), std::string(name));
}

void scope_leave() {
  if (!t_tag.scopes.empty()) t_tag.scopes.pop_back();
}

}  // namespace flyx::cuda::audit
