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
// Absolute sanity ceiling on persisted measured_extra (16 GiB; callers also clamp to host_total / 2).
constexpr uint64_t kMaxMeasuredExtra = 16ull << 30;
// Minimum pinned allocation required before inferring cgroup v2 kernel accounting or proportional pin overhead.
constexpr uint64_t kKernelDetectMinBytes = 16ull << 20;
constexpr uint64_t kOverheadMinBytes = 256ull << 20;
// Disk-write-reduction heuristics (not physical floor parameters): on warm loads with an existing record, suppress
// redundant atomic rewrites of host-keep-*.txt when run-to-run allocator jitter is below 16 MiB (smaller than a
// typical 1024-token host K/V alignment step) or 2,000 ppm (0.2%); in-memory values still update and cold loads always
// persist after the first completed host-K/V request.
constexpr uint64_t kPersistExtraDelta = 16ull << 20;
constexpr uint64_t kPersistPpmDelta = 2'000ull;

uint64_t sat_add(uint64_t a, uint64_t b) {
  return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

uint64_t sat_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

uint64_t effective_extra_cap(uint64_t max_measured_extra) {
  return max_measured_extra > 0 ? std::min(max_measured_extra, kMaxMeasuredExtra) : kMaxMeasuredExtra;
}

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
  // Linux's /proc/meminfo MemAvailable already subtracts totalreserve_pages (WMARK_HIGH + lowmem_reserve per zone,
  // while counting reclaimable file/slab pages buffered by WMARK_LOW). Keeping one kswapd watermark hysteresis band
  // (sum_zones(high - low) * page_size from /proc/zoneinfo, or min_free / 4 fallback) buffers transient kernel and
  // page-cache bursts without a fixed RAM fraction. exec_ws protects active file-backed executable/shared-library
  // pages that MemAvailable and cgroup_available treat as reclaimable.
  const uint64_t watermark = mem.watermark_headroom > 0 ? mem.watermark_headroom : (mem.min_free / 4);
  const uint64_t exec_ws = profile.exec_working_set > 0 ? profile.exec_working_set : fallback_exec_working_set(mem);
  return sat_add(watermark, exec_ws);
}

uint64_t host_keep(const os::HostMemory& mem, const HostKeepProfile& profile) {
  const uint64_t growth = profile.has_measurement ? profile.measured_extra : profile.load_runtime_growth;
  return sat_add(physical_host_floor(mem, profile), growth);
}

uint64_t host_pinnable_available(const os::HostMemory& mem, const HostKeepProfile& profile) {
  const uint64_t machine_raw = mem.host_available > 0 ? mem.host_available : mem.available;
  // On Linux kernels with CMA regions (CmaTotal / CmaFree > 0, e.g. Linux 7.0), unmovable pinned host allocations
  // (cuMemCreate(HOST) / cudaHostAlloc) cannot allocate from MIGRATE_CMA even when MemAvailable counts those pages.
  const uint64_t machine_pinnable = sat_sub(machine_raw, mem.cma_free);
  if (!mem.cgroup_limited()) return machine_pinnable;
  uint64_t cg_avail = mem.cgroup_available;
  if (mem.cgroup_v2 && (profile.cgroup_kernel_accounted || mem.cgroup_kernel > 0)) {
    // Use per-level non_file_available when populated by cgroup_memory() so nested hierarchies never mix a child's
    // limit with a parent's counters; fall back to single-level calculation for synthetic HostMemory snapshots.
    const uint64_t cg_non_file_avail = mem.cgroup_non_file_available != UINT64_MAX
                                           ? mem.cgroup_non_file_available
                                           : sat_sub(mem.cgroup_limit, cgroup_non_file(mem));
    cg_avail = std::min(cg_avail, cg_non_file_avail);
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
  // On Linux, pinned weights appear in RssShmem or cgroup kernel; on Windows, pinned allocations raise
  // PrivateWorkingSetSize (process_anon) while process_shmem stays near 0. Test against offloaded_pinned_bytes / 2
  // directly (not offloaded_pageable_bytes + offloaded_pinned_bytes / 2) so partially-faulted pageable weights can
  // never hide pinned weights in proc_delta and falsely charge up to offloaded_pinned_bytes / 2 to load_runtime_growth.
  const uint64_t anon_delta = sat_sub(after_open.process_anon, before_open.process_anon);
  const uint64_t shmem_delta = sat_sub(after_open.process_shmem, before_open.process_shmem);
  const uint64_t proc_delta = sat_add(anon_delta, shmem_delta);
  const bool proc_includes_pinned = offloaded_pinned_bytes > 0 && proc_delta >= offloaded_pinned_bytes / 2;
  const uint64_t planned_open_in_proc =
      sat_add(offloaded_pageable_bytes, proc_includes_pinned ? offloaded_pinned_bytes : 0);
  const uint64_t open_runtime = sat_sub(proc_delta, planned_open_in_proc);
  profile->attempt_open_growth = open_runtime;
  profile->attempt_lower_growth = 0;
  profile->load_runtime_growth = std::max(profile->load_runtime_growth, open_runtime);

  // If open() pinned substantial offloaded weights, we can already measure proportional pinning overhead on Load #1.
  if (offloaded_pinned_bytes >= kOverheadMinBytes && before_open.host_available > 0 && after_open.host_available > 0) {
    const uint64_t avail_drop = sat_sub(before_open.host_available, after_open.host_available);
    const uint64_t accounted = sat_add(sat_add(offloaded_pinned_bytes, offloaded_pageable_bytes), open_runtime);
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
  profile->attempt_lower_growth = std::max(profile->attempt_lower_growth, growth);
  profile->load_runtime_growth =
      std::max(profile->load_runtime_growth, sat_add(profile->attempt_open_growth, profile->attempt_lower_growth));
}

bool observe_first_session(HostKeepProfile* profile, const os::HostMemory& before_alloc,
                           const os::HostMemory& after_peak, uint64_t planned_host_bytes,
                           uint64_t planned_mapped_bytes, bool allow_decrease, uint64_t floor_extra,
                           uint64_t floor_ppm, SessionObservation* obs_out) {
  if (!profile || planned_host_bytes == 0) return false;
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
    if (std::max(dk, d_unattributed_held) >= threshold) {
      if (!profile->cgroup_kernel_accounted) {
        profile->cgroup_kernel_accounted = true;
        changed = true;
      }
    } else if (allow_decrease && profile->cgroup_kernel_accounted && before_alloc.cgroup_kernel < mapped / 2) {
      // Only clear a cached true flag when pre-existing cgroup kernel pages are strictly less than mapped / 2, so
      // reusing a warm NVIDIA driver pool on Linux >= 7.0 can never falsely clear cgroup_kernel_accounted.
      profile->cgroup_kernel_accounted = false;
      changed = true;
    }
  }

  // 2. Measure fixed host growth beyond planned_host_bytes directly against before_alloc (process- and cgroup-scoped
  // so unrelated host processes cannot inflate measured_extra, and lazy checkpoints/pageable K/V already budgeted in
  // planned_host_bytes are never double-counted).
  // On Linux, cuMemCreate(HOST) + cuMemMap is counted in RssShmem alongside cudaHostAlloc; on Windows, pinned/mapped
  // allocations raise PrivateWorkingSetSize (process_anon). Because `mapped` is allocated eagerly while
  // `planned_in_proc` (pageable K/V and checkpoints) may be faulted lazily (0..planned_in_proc), compare p_delta
  // against `mapped / 2` rather than `planned_in_proc + mapped / 2`: when process counters include `mapped`,
  // p_delta >= mapped >= mapped / 2 always holds even on hybrid sessions with planned_in_proc > mapped / 2, so
  // partially faulted lazy bytes can never cause up to mapped / 2 to be miscounted as measured_extra.
  const uint64_t planned_in_proc = sat_sub(planned_host_bytes, mapped);
  const uint64_t p_anon = sat_sub(after_peak.process_anon, before_alloc.process_anon);
  const uint64_t p_shmem = sat_sub(after_peak.process_shmem, before_alloc.process_shmem);
  const uint64_t p_delta = sat_add(p_anon, p_shmem);
  const bool proc_includes_mapped = mapped > 0 && p_delta >= mapped / 2;
  const uint64_t planned_for_proc = proc_includes_mapped ? planned_host_bytes : planned_in_proc;
  uint64_t ov = sat_sub(p_delta, planned_for_proc);
  uint64_t accounted_delta = sat_add(planned_host_bytes, ov);
  if (after_peak.cgroup_v2) {
    const uint64_t planned_in_cg = profile->cgroup_kernel_accounted ? planned_host_bytes : planned_in_proc;
    const uint64_t cg_ov = sat_sub(cg_held_delta, planned_in_cg);
    if (cg_ov > ov) {
      ov = cg_ov;
      accounted_delta = profile->cgroup_kernel_accounted ? cg_held_delta : sat_add(planned_host_bytes, ov);
    }
  }
  const uint64_t extra = std::max(ov, floor_extra);

  // Reject implausible spikes past the sanity ceiling (e.g. a cgroup sibling allocating gigabytes during measurement)
  // so they cannot poison the persisted profile.
  const uint64_t sane_cap =
      effective_extra_cap(before_alloc.host_total > 0 ? before_alloc.host_total / 2 : 0);
  if (extra > sane_cap) return false;

  if (obs_out) {
    obs_out->extra = extra;
    obs_out->pin_overhead_ppm = 0;
    obs_out->pin_overhead_measured = false;
  }

  // 3. Measure proportional pinning overhead (page tables + driver tracking beyond 1:1) when a session pins >= 256 MiB.
  if (planned_host_bytes >= kOverheadMinBytes && before_alloc.host_available > 0 && after_peak.host_available > 0) {
    const uint64_t avail_drop = sat_sub(before_alloc.host_available, after_peak.host_available);
    const uint64_t ppm = std::min(std::max(measure_pin_ppm(avail_drop, accounted_delta, planned_host_bytes), floor_ppm),
                                  kMaxPinOverheadPpm);
    if (obs_out) {
      obs_out->pin_overhead_ppm = ppm;
      obs_out->pin_overhead_measured = true;
    }
    if (ppm > profile->pin_overhead_ppm) {
      if (ppm - profile->pin_overhead_ppm >= kPersistPpmDelta) changed = true;
      profile->pin_overhead_ppm = ppm;
    } else if (allow_decrease && profile->pin_overhead_ppm > ppm) {
      if (profile->pin_overhead_ppm - ppm >= kPersistPpmDelta) changed = true;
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
  } else if (allow_decrease && profile->measured_extra > extra) {
    if (profile->measured_extra - extra >= kPersistExtraDelta) changed = true;
    profile->measured_extra = extra;
  }
  return changed;
}

std::string host_keep_key(const std::string& os_release, const std::string& driver_version, const std::string& backend,
                          const std::string& backend_build, const std::string& device, const os::HostMemory& mem) {
  std::string cg = "nocg";
  if (mem.cgroup_v2) cg = mem.cgroup_limited() ? "cg2:lim" : "cg2:unlim";
  else if (mem.cgroup_limited()) cg = "cg1:lim";
  return "v2|" + sanitize_field(os_release) + "|" + sanitize_field(driver_version) + "|" + sanitize_field(backend) +
         "|" + sanitize_field(backend_build) + "|" + sanitize_field(device) + "|" + cg;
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

std::optional<HostKeepProfile> read_host_keep(const std::string& dir, const std::string& key,
                                              uint64_t max_measured_extra) {
  if (dir.empty() || key.empty()) return std::nullopt;
  std::ifstream in(os::to_path(host_keep_path(dir, key)), std::ios::binary);
  std::string line;
  if (!std::getline(in, line)) return std::nullopt;
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != key) return std::nullopt;

  const uint64_t extra_cap = effective_extra_cap(max_measured_extra);
  HostKeepProfile p;
  bool got_extra = false, got_ppm = false, got_cg = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    const size_t eq = line.find('=');
    if (eq == std::string::npos) return std::nullopt;
    const std::string_view k(line.data(), eq);
    const std::string_view v(line.data() + eq + 1, line.size() - eq - 1);
    uint64_t n = 0;
    if (!parse_u64(v, &n)) return std::nullopt;
    if (k == "measured_extra") {
      if (got_extra || n > extra_cap) return std::nullopt;
      p.measured_extra = n;
      got_extra = true;
    } else if (k == "pin_overhead_ppm") {
      if (got_ppm || n > kMaxPinOverheadPpm) return std::nullopt;
      p.pin_overhead_ppm = n;
      got_ppm = true;
    } else if (k == "cgroup_kernel_accounted") {
      if (got_cg || n > 1) return std::nullopt;
      p.cgroup_kernel_accounted = (n == 1);
      got_cg = true;
    } else {
      return std::nullopt;
    }
  }
  if (!got_extra || !got_ppm || !got_cg) return std::nullopt;
  p.has_measurement = true;
  return p;
}

bool write_host_keep(const std::string& dir, const std::string& key, const HostKeepProfile& profile,
                     uint64_t max_measured_extra) {
  if (dir.empty() || key.empty() || !profile.has_measurement) return false;
  const uint64_t extra_cap = effective_extra_cap(max_measured_extra);
  if (profile.measured_extra > extra_cap || profile.pin_overhead_ppm > kMaxPinOverheadPpm) return false;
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
                           "\npin_overhead_ppm=" + std::to_string(profile.pin_overhead_ppm) +
                           "\ncgroup_kernel_accounted=" + (profile.cgroup_kernel_accounted ? "1" : "0") + "\n";
  std::FILE* f = staging.f;
  const bool wrote = std::fwrite(text.data(), 1, text.size(), f) == text.size() && std::fflush(f) == 0;
  staging.f = nullptr;
  const bool closed = std::fclose(f) == 0;
  if (!wrote || !closed) return false;
#ifdef _WIN32
  // On Windows, replacing a target another process is concurrently reading or replacing can return a transient
  // sharing violation / access denied; retry briefly before giving up.
  bool renamed = false;
  for (int attempt = 0; attempt < 8; ++attempt) {
    ec.clear();
    std::filesystem::rename(staging.path, target, ec);
    if (!ec) {
      renamed = true;
      break;
    }
    os::sleep_ms(1 + attempt * 2);
  }
  if (!renamed) return false;
#else
  std::filesystem::rename(staging.path, target, ec);
  if (ec) return false;
#endif
  staging.placed = true;
  return true;
}

}  // namespace flyx::plan
