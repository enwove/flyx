// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/host_keep.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string_view>

#include "core/os/path.h"

namespace flyx::plan {
namespace {

constexpr uint64_t kOneMillion = 1'000'000ull;
// Sanity ceiling on proportional pinning overhead (5% = 50,000 ppm) so an unrelated background process allocating
// gigabytes on a shared host during a single session cannot corrupt pin_overhead_ppm. Real Linux/CUDA pinning
// overhead (page tables + driver tracking + allocator rounding) is ~1.0-1.8%.
constexpr uint64_t kMaxPinOverheadPpm = 50'000ull;
// Minimum pinned allocation required before inferring cgroup v2 kernel accounting or proportional pin overhead.
constexpr uint64_t kKernelDetectMinBytes = 16ull << 20;
constexpr uint64_t kOverheadMinBytes = 256ull << 20;
// Minimum change in measured_extra (16 MiB) or pin_overhead_ppm (2,000 ppm = 0.2%) to rewrite an existing record.
constexpr uint64_t kPersistExtraDelta = 16ull << 20;
constexpr uint64_t kPersistPpmDelta = 2'000ull;

uint64_t sat_add(uint64_t a, uint64_t b) {
  return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

uint64_t sat_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

// Exact floor(value * num / den) without 64-bit overflow.
uint64_t scale_down(uint64_t value, uint64_t num, uint64_t den) {
  if (den == 0 || num >= den) return value;
  const uint64_t q = value / den;
  const uint64_t r = value % den;
  return q * num + (r * num) / den;
}

uint64_t fnv1a_64(std::string_view s) {
  uint64_t h = 14695981039346656037ull;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

std::string sanitize_field(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) out.push_back(c == '\n' || c == '\r' || c == '|' ? ' ' : char(c));
  return out;
}

std::string lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) out.push_back(char(std::tolower(c)));
  return out;
}

bool parse_u64(std::string_view s, uint64_t* out) {
  if (s.empty()) return false;
  uint64_t v = 0;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
  if (ec != std::errc() || ptr != s.data() + s.size()) return false;
  *out = v;
  return true;
}

uint64_t cgroup_non_file(const os::HostMemory& mem) {
  const uint64_t parts = sat_add(sat_add(mem.cgroup_anon, mem.cgroup_shmem), mem.cgroup_kernel);
  return std::max(mem.cgroup_held(), parts);
}

uint64_t fallback_exec_working_set(const os::HostMemory& mem) {
  if (mem.process_file > 0) return mem.process_file;
  const uint64_t non_file = sat_add(mem.process_anon, mem.process_shmem);
  return sat_sub(mem.process_rss, non_file);
}

uint64_t measure_pin_ppm(uint64_t avail_drop, uint64_t accounted_delta, uint64_t pinned_bytes) {
  if (pinned_bytes < kOverheadMinBytes || avail_drop <= accounted_delta) return 0;
  const uint64_t extra = avail_drop - accounted_delta;
  const uint64_t ppm =
      extra > std::numeric_limits<uint64_t>::max() / kOneMillion ? kMaxPinOverheadPpm + 1
                                                                 : (extra * kOneMillion) / pinned_bytes;
  return ppm <= kMaxPinOverheadPpm ? ppm : 0;
}

}  // namespace

uint64_t sample_exec_working_set(const os::HostMemory& before_model) {
  uint64_t ws = fallback_exec_working_set(before_model);
  if (before_model.cgroup_v2 && before_model.cgroup_file_mapped > before_model.cgroup_shmem) {
    // Before mapping the model file, cgroup file_mapped minus shmem holds the executable and shared-library
    // working set of all processes in the cgroup (cannot be evicted without thrashing/OOMing).
    ws = std::max(ws, before_model.cgroup_file_mapped - before_model.cgroup_shmem);
  }
  return ws;
}

uint64_t physical_host_floor(const os::HostMemory& mem, const HostKeepProfile& profile) {
  // 2 * min_free keeps Linux above wmark_high (~1.5 * min_free_kbytes) with headroom for atomic DMA/kernel
  // allocations; exec_ws protects active file-backed executable/shared-library pages that MemAvailable and
  // cgroup_available treat as reclaimable.
  const uint64_t watermark = sat_add(mem.min_free, mem.min_free);
  const uint64_t exec_ws = profile.exec_working_set > 0 ? profile.exec_working_set : fallback_exec_working_set(mem);
  return sat_add(watermark, exec_ws);
}

uint64_t host_keep(const os::HostMemory& mem, const HostKeepProfile& profile) {
  const uint64_t growth = profile.has_measurement ? profile.measured_extra : profile.load_runtime_growth;
  return sat_add(physical_host_floor(mem, profile), growth);
}

uint64_t host_pinnable_available(const os::HostMemory& mem, const HostKeepProfile& profile) {
  const uint64_t machine_raw = mem.host_available > 0 ? mem.host_available : mem.available;
  // On Linux kernels with free CMA pages (CmaFree > 0, e.g. Linux 7.0), MemAvailable includes CmaFree even though
  // unmovable pinned host allocations (cuMemCreate(HOST) / cudaHostAlloc) cannot allocate from MIGRATE_CMA.
  const uint64_t machine_pinnable = sat_sub(machine_raw, mem.cma_free);
  if (!mem.cgroup_limited()) return machine_pinnable;
  uint64_t cg_avail = mem.cgroup_available;
  if (mem.cgroup_v2 && (profile.cgroup_kernel_accounted || mem.cgroup_kernel > 0)) {
    const uint64_t cg_held = cgroup_non_file(mem);
    cg_avail = std::min(cg_avail, sat_sub(mem.cgroup_limit, cg_held));
  }
  return std::min(machine_pinnable, cg_avail);
}

uint64_t host_room_for(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve,
                       const HostKeepProfile& profile, bool for_pinned) {
  if (mem.total == 0) return 0;
  const uint64_t avail = for_pinned ? host_pinnable_available(mem, profile) : mem.available;
  const uint64_t keep = ram_reserve >= 0 ? uint64_t(ram_reserve) : host_keep(mem, profile);
  uint64_t spare = sat_sub(avail, keep);
  spare = sat_sub(spare, reserved);
  if (for_pinned && ram_reserve < 0 && profile.pin_overhead_ppm > 0) {
    const uint64_t ppm = std::min(profile.pin_overhead_ppm, kMaxPinOverheadPpm);
    spare = scale_down(spare, kOneMillion, kOneMillion + ppm);
  }
  return spare;
}

bool observe_open(HostKeepProfile* profile, const os::HostMemory& before_open, const os::HostMemory& after_open,
                  uint64_t offloaded_pinned_bytes, uint64_t offloaded_pageable_bytes) {
  if (!profile) return false;
  bool persisted_changed = false;
  if (after_open.cgroup_v2 && offloaded_pinned_bytes >= kKernelDetectMinBytes) {
    const uint64_t dk = sat_sub(after_open.cgroup_kernel, before_open.cgroup_kernel);
    const uint64_t cg_held_delta = sat_sub(cgroup_non_file(after_open), cgroup_non_file(before_open));
    const uint64_t cg_anon_shmem_delta = sat_add(sat_sub(after_open.cgroup_anon, before_open.cgroup_anon),
                                                 sat_sub(after_open.cgroup_shmem, before_open.cgroup_shmem));
    const uint64_t d_unattributed_held = sat_sub(cg_held_delta, cg_anon_shmem_delta);
    const uint64_t threshold = std::min<uint64_t>(offloaded_pinned_bytes / 2, 64ull << 20);
    if (std::max(dk, d_unattributed_held) >= threshold && !profile->cgroup_kernel_accounted) {
      profile->cgroup_kernel_accounted = true;
      persisted_changed = true;
    }
  }
  // Measure non-weight runtime growth during backend open (CUDA context, host metadata) for cold-start floor.
  const uint64_t anon_delta = sat_sub(after_open.process_anon, before_open.process_anon);
  const uint64_t shmem_delta = sat_sub(after_open.process_shmem, before_open.process_shmem);
  const uint64_t non_weight_anon = sat_sub(anon_delta, offloaded_pageable_bytes);
  const uint64_t non_weight_shmem = sat_sub(shmem_delta, offloaded_pinned_bytes);
  const uint64_t open_runtime = sat_add(non_weight_anon, non_weight_shmem);
  profile->load_runtime_growth = std::max(profile->load_runtime_growth, open_runtime);

  // If open() pinned substantial offloaded weights, we can already measure proportional pinning overhead on Load #1.
  if (offloaded_pinned_bytes >= kOverheadMinBytes && before_open.host_available > 0 && after_open.host_available > 0) {
    const uint64_t avail_drop = sat_sub(before_open.host_available, after_open.host_available);
    const uint64_t accounted =
        sat_add(sat_add(offloaded_pinned_bytes, offloaded_pageable_bytes), open_runtime);
    const uint64_t ppm = measure_pin_ppm(avail_drop, accounted, offloaded_pinned_bytes);
    if (ppm > profile->pin_overhead_ppm) {
      if (ppm - profile->pin_overhead_ppm >= kPersistPpmDelta || !profile->has_measurement) persisted_changed = true;
      profile->pin_overhead_ppm = ppm;
    }
  }
  return persisted_changed;
}

void observe_lower(HostKeepProfile* profile, const os::HostMemory& before_lower, const os::HostMemory& after_lower) {
  if (!profile) return;
  const uint64_t proc_growth = sat_add(sat_sub(after_lower.process_anon, before_lower.process_anon),
                                       sat_sub(after_lower.process_shmem, before_lower.process_shmem));
  uint64_t cg_growth = 0;
  if (after_lower.cgroup_v2) cg_growth = sat_sub(cgroup_non_file(after_lower), cgroup_non_file(before_lower));
  const uint64_t growth = std::max(proc_growth, cg_growth);
  profile->load_runtime_growth = sat_add(profile->load_runtime_growth, growth);
}

bool observe_first_session(HostKeepProfile* profile, const os::HostMemory& before_alloc,
                           const os::HostMemory& after_peak, uint64_t planned_host_bytes,
                           uint64_t planned_mapped_bytes, const os::HostMemory* after_alloc) {
  if (!profile) return false;
  bool changed = false;

  // 1. Detect Linux cgroup v2 accounting of pinned / device-mapped K/V.
  // On Linux >= 5.18 this appears in memory.stat's `kernel` counter; on older cgroup v2 kernels (e.g. Linux 5.15)
  // that omit `kernel` from memory.stat, driver allocations are still charged to `memory.current` and appear as
  // non-file cgroup growth beyond `anon + shmem`.
  const uint64_t mapped = std::min(planned_mapped_bytes, planned_host_bytes);
  const uint64_t cg_held_delta =
      after_peak.cgroup_v2 ? sat_sub(cgroup_non_file(after_peak), cgroup_non_file(before_alloc)) : 0;
  const uint64_t cg_anon_shmem_delta =
      after_peak.cgroup_v2 ? sat_add(sat_sub(after_peak.cgroup_anon, before_alloc.cgroup_anon),
                                     sat_sub(after_peak.cgroup_shmem, before_alloc.cgroup_shmem))
                           : 0;
  if (after_peak.cgroup_v2 && mapped >= kKernelDetectMinBytes) {
    const uint64_t dk = sat_sub(after_peak.cgroup_kernel, before_alloc.cgroup_kernel);
    const uint64_t d_unattributed_held = sat_sub(cg_held_delta, cg_anon_shmem_delta);
    const uint64_t threshold = std::min<uint64_t>(mapped / 2, 64ull << 20);
    if (std::max(dk, d_unattributed_held) >= threshold && !profile->cgroup_kernel_accounted) {
      profile->cgroup_kernel_accounted = true;
      changed = true;
    }
  }

  // 2. Measure fixed host growth beyond planned_host_bytes (process- and cgroup-scoped so unrelated host processes
  // cannot inflate measured_extra).
  // On Linux, cuMemCreate(HOST) + cuMemMap is counted in /proc/self/status RssShmem alongside cudaHostAlloc,
  // whereas cgroup v2 memory.stat `shmem` only counts cudaHostAlloc (cuMemCreate goes to `kernel` / memory.current).
  // When process_shmem reflects the mapped allocation, compare proc_delta against full planned_host_bytes so the
  // planned mapped K/V is never mistaken for extra growth.
  const uint64_t planned_in_proc = sat_sub(planned_host_bytes, mapped);
  auto overshoot_against_plan = [&](const os::HostMemory& snap, uint64_t* accounted_out) -> uint64_t {
    const uint64_t p_anon = sat_sub(snap.process_anon, before_alloc.process_anon);
    const uint64_t p_shmem = sat_sub(snap.process_shmem, before_alloc.process_shmem);
    const uint64_t p_delta = sat_add(p_anon, p_shmem);
    const bool proc_includes_mapped = mapped > 0 && p_shmem >= sat_add(planned_in_proc, mapped / 2);
    const uint64_t planned_for_proc = proc_includes_mapped ? planned_host_bytes : planned_in_proc;
    uint64_t ov = sat_sub(p_delta, planned_for_proc);
    uint64_t acc = sat_add(planned_host_bytes, ov);
    if (snap.cgroup_v2) {
      const uint64_t snap_cg_delta = sat_sub(cgroup_non_file(snap), cgroup_non_file(before_alloc));
      const uint64_t planned_in_cg = profile->cgroup_kernel_accounted ? planned_host_bytes : planned_in_proc;
      const uint64_t cg_ov = sat_sub(snap_cg_delta, planned_in_cg);
      if (cg_ov > ov) {
        ov = cg_ov;
        acc = profile->cgroup_kernel_accounted ? snap_cg_delta : sat_add(planned_host_bytes, ov);
      }
    }
    if (accounted_out) *accounted_out = acc;
    return ov;
  };

  uint64_t accounted_delta = 0;
  uint64_t extra = overshoot_against_plan(after_peak, &accounted_delta);

  // When `after_alloc` (immediately after seq_new_in) is provided, any further process or non-file cgroup growth
  // during request execution (CUDA graphs, prefill staging, tokenizer/runtime buffers) is real runtime overhead
  // beyond K/V even when seq_new_in did not fault every planned checkpoint/K/V page eagerly.
  if (after_alloc) {
    const uint64_t alloc_ov = overshoot_against_plan(*after_alloc, nullptr);
    const uint64_t post_proc = sat_add(sat_sub(after_peak.process_anon, after_alloc->process_anon),
                                       sat_sub(after_peak.process_shmem, after_alloc->process_shmem));
    uint64_t post_cg = 0;
    if (after_peak.cgroup_v2) {
      post_cg = sat_sub(cgroup_non_file(after_peak), cgroup_non_file(*after_alloc));
    }
    const uint64_t post_extra = std::max(post_proc, post_cg);
    const uint64_t combined = sat_add(alloc_ov, post_extra);
    if (combined > extra) extra = combined;
  }

  // 3. Measure proportional pinning overhead (page tables + driver tracking beyond 1:1) when a session pins >= 256 MiB.
  if (planned_host_bytes >= kOverheadMinBytes && before_alloc.host_available > 0 && after_peak.host_available > 0) {
    const uint64_t avail_drop = sat_sub(before_alloc.host_available, after_peak.host_available);
    const uint64_t ppm = measure_pin_ppm(avail_drop, accounted_delta, planned_host_bytes);
    if (ppm > profile->pin_overhead_ppm) {
      if (ppm - profile->pin_overhead_ppm >= kPersistPpmDelta) changed = true;
      profile->pin_overhead_ppm = ppm;
    }
  }

  if (!profile->has_measurement) {
    profile->has_measurement = true;
    profile->measured_extra = extra;
    changed = true;
  } else if (extra > profile->measured_extra) {
    if (extra - profile->measured_extra >= kPersistExtraDelta) changed = true;
    profile->measured_extra = extra;
  }
  return changed;
}

std::string host_keep_key(const std::string& os_release, const std::string& backend, const std::string& device,
                          const os::HostMemory& mem) {
  std::string cg = "nocg";
  if (mem.cgroup_v2) cg = mem.cgroup_limited() ? "cg2:lim" : "cg2:unlim";
  else if (mem.cgroup_limited()) cg = "cg1:lim";
  return "v1|" + sanitize_field(os_release) + "|" + sanitize_field(backend) + "|" + sanitize_field(device) + "|" + cg;
}

bool host_keep_cache_enabled(const std::string& dir, const std::string& backend_opts) {
  if (dir.empty()) return false;
  bool enabled = true;
  size_t i = 0;
  while (i < backend_opts.size()) {
    while (i < backend_opts.size() && (backend_opts[i] == ',' || std::isspace(static_cast<unsigned char>(backend_opts[i]))))
      ++i;
    size_t j = i;
    while (j < backend_opts.size() && backend_opts[j] != ',' && !std::isspace(static_cast<unsigned char>(backend_opts[j])))
      ++j;
    const std::string_view tok(backend_opts.data() + i, j - i);
    const size_t eq = tok.find('=');
    if (eq != std::string_view::npos && lower_ascii(tok.substr(0, eq)) == "strata_profile") {
      const std::string val = lower_ascii(tok.substr(eq + 1));
      enabled = (val != "off" && val != "nocache");
    }
    i = j;
  }
  return enabled;
}

std::string host_keep_path(const std::string& dir, const std::string& key) {
  char hex[17];
  std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fnv1a_64(key)));
  return dir + "/host-keep-" + hex + ".txt";
}

std::optional<HostKeepProfile> read_host_keep(const std::string& dir, const std::string& key) {
  if (dir.empty() || key.empty()) return std::nullopt;
  std::ifstream in(os::to_path(host_keep_path(dir, key)));
  std::string line;
  if (!std::getline(in, line)) return std::nullopt;
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != key) return std::nullopt;

  HostKeepProfile p;
  bool got_extra = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string_view k(line.data(), eq);
    const std::string_view v(line.data() + eq + 1, line.size() - eq - 1);
    uint64_t n = 0;
    if (!parse_u64(v, &n)) continue;
    if (k == "measured_extra") {
      p.measured_extra = n;
      got_extra = true;
    } else if (k == "pin_overhead_ppm") {
      p.pin_overhead_ppm = std::min(n, kMaxPinOverheadPpm);
    } else if (k == "cgroup_kernel_accounted") {
      p.cgroup_kernel_accounted = (n != 0);
    }
  }
  if (!got_extra) return std::nullopt;
  p.has_measurement = true;
  return p;
}

bool write_host_keep(const std::string& dir, const std::string& key, const HostKeepProfile& profile) {
  if (dir.empty() || key.empty() || !profile.has_measurement) return false;
  const std::filesystem::path target = os::to_path(host_keep_path(dir, key));
  std::error_code ec;
  std::filesystem::create_directories(target.parent_path(), ec);
  // Staged beside the record under a unique name created exclusively ("wbx", matching write_session_room and
  // flyx_pack.cpp), so concurrent loads never clobber one another's temp file and failures leave no stray files.
  struct Staging {
    std::filesystem::path path;
    std::FILE* f = nullptr;
    bool placed = false;
    ~Staging() {
      if (f) std::fclose(f);
      std::error_code ignored;
      if (!path.empty() && !placed) std::filesystem::remove(path, ignored);
    }
  };
  Staging staging;
  std::random_device rd;
  for (int attempt = 0; attempt < 16 && !staging.f; ++attempt) {
    char name[48];
    std::snprintf(name, sizeof(name), ".host-keep-%08x%08x.tmp", unsigned(rd()), unsigned(rd()));
    std::filesystem::path p = target.parent_path() / name;
    errno = 0;
#ifdef _WIN32
    std::FILE* f = _wfopen(p.c_str(), L"wbx");
#else
    std::FILE* f = std::fopen(p.c_str(), "wbx");
#endif
    if (f) {
      staging.f = f;
      staging.path = std::move(p);
    } else if (errno != EEXIST) {
      return false;
    }
  }
  if (!staging.f) return false;
  const std::string text = key + "\nmeasured_extra=" + std::to_string(profile.measured_extra) +
                           "\npin_overhead_ppm=" + std::to_string(std::min(profile.pin_overhead_ppm, kMaxPinOverheadPpm)) +
                           "\ncgroup_kernel_accounted=" + (profile.cgroup_kernel_accounted ? "1" : "0") + "\n";
  std::FILE* f = staging.f;
  const bool wrote = std::fwrite(text.data(), 1, text.size(), f) == text.size();
  staging.f = nullptr;
  const bool closed = std::fclose(f) == 0;
  if (!wrote || !closed) return false;
  std::filesystem::rename(staging.path, target, ec);
  if (ec) return false;
  staging.placed = true;
  return true;
}

}  // namespace flyx::plan
