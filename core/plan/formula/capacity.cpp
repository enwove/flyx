// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/capacity.h"

#include "core/interfaces/options.h"
#include "core/interfaces/atomic_file.h"
#include "core/interfaces/memory_policy.h"
#include "flyx/kv_storage.h"
#include <fstream>
#include <sstream>
#include <cctype>

namespace flyx::plan {
namespace {
using Mem = os::HostMemory;
constexpr uint64_t MiB = 1ull << 20;
uint64_t plus(uint64_t a, uint64_t b) {
  return a + std::min(b, UINT64_MAX - a);
}
uint64_t minus(uint64_t a, uint64_t b) {
  return a - std::min(a, b);
}
constexpr uint64_t kOneMillion = 1'000'000ull;
constexpr uint64_t kMaxPinOverheadPpm = 50'000ull;
constexpr uint64_t kMaxMeasuredExtra = 16ull << 30;
constexpr uint64_t kKernelDetectMinBytes = 16ull << 20;
constexpr uint64_t kOverheadMinBytes = 256ull << 20;
constexpr uint64_t kPersistExtraDelta = 16ull << 20;
constexpr uint64_t kPersistPpmDelta = 2'000ull;

uint64_t effective_extra_cap(uint64_t max_measured_extra) {
  return max_measured_extra > 0 ? std::min(max_measured_extra, kMaxMeasuredExtra) : kMaxMeasuredExtra;
}

uint64_t scale_down(uint64_t value, uint64_t num, uint64_t den) {
  if (den == 0 || num >= den) return value;
  const uint64_t q = value / den;
  const uint64_t r = value % den;
  return q * num + (r * num) / den;
}
uint64_t cgroup_live_kernel(const Mem& mem) {
  return minus(mem.cgroup_kernel, plus(mem.cgroup_slab_reclaimable, mem.cgroup_kernel_reclaimable));
}

uint64_t cgroup_non_file(const Mem& mem) {
  const uint64_t live_held = minus(mem.cgroup_held(), mem.cgroup_kernel_reclaimable);
  const uint64_t parts = plus(plus(mem.cgroup_anon, mem.cgroup_shmem), cgroup_live_kernel(mem));
  return std::max(live_held, parts);
}

uint64_t fallback_exec_working_set(const Mem& mem) {
  if (mem.process_file > 0) return mem.process_file;
  const uint64_t non_file = plus(mem.process_anon, mem.process_shmem);
  return minus(mem.process_rss, non_file);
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
uint64_t device_reserve(uint64_t total, bool paged) {
  return std::max((paged ? 832 : 384) * MiB, total / 40);
}
uint64_t effective_device_reserve(uint64_t total, bool paged, int64_t requested, uint64_t floor) {
  return std::max(floor, requested < 0 ? device_reserve(total, paged) : uint64_t(requested));
}
uint64_t paged_prefill_device_reserve(uint64_t total, bool paged, int64_t requested, uint64_t floor, uint64_t granule) {
  return requested < 0 && granule && floor ? floor : effective_device_reserve(total, paged, requested, floor);
}
bool wddm_device_memory(bool paged, uint64_t floor) {
  return paged || floor != 0;
}
int64_t signed_device_room(uint64_t free, uint64_t reserve) {
  return free >= reserve              ? int64_t(std::min<uint64_t>(INT64_MAX, free - reserve))
         : reserve - free > INT64_MAX ? INT64_MIN
                                      : -int64_t(reserve - free);
}
uint64_t session_room_device_reserve(uint64_t kept, bool wddm) {
  return wddm ? std::max(kept, 768 * MiB) : kept;
}
uint64_t steady_headroom_pad(uint64_t kept, bool wddm, bool) {
  return session_room_device_reserve(kept, wddm) - kept + 256 * MiB;
}
uint64_t prefill_workspace_growth(uint64_t asked, uint64_t released, bool wddm) {
  return plus(minus(asked, released), wddm ? 128 * MiB : 0);
}
uint64_t session_device_bill(const flyx_seq_size& s, bool ready) {
  return ready && s.unpaged_device ? s.unpaged_device : s.device;
}
uint64_t pending_session_bytes(int committed, int allocated, bool taken, uint64_t first, uint64_t next) {
  int count = std::max(1, committed) - std::max(0, allocated);
  if (count <= 0) return 0;
  if (!taken) --count;
  return count && next > UINT64_MAX / count ? UINT64_MAX : plus(taken ? 0 : first, next * count);
}
SessionRoom session_room(const SessionRoomInputs& in) {
  if (!in.total) return {};
  auto room = minus(in.free, in.reserve);
  auto need = pending_session_bytes(in.sessions, 0, false, in.session_bill,
                                    in.additional_session_bill.value_or(in.session_bill));
  return {true, room, need, minus(need, room), std::max<uint64_t>(1, plus(in.leased, room))};
}
GpuHeld held_of(const flyx_memory_info& m) {
  const auto used = minus(m.total, m.free), own = plus(m.weights, m.workspace);
  const bool known = m.process && own <= m.process && m.process <= used;
  return {m.total, minus(used, known ? m.process : own), known ? m.process - own : 0, known};
}
bool closable(const GpuHeld& h) {
  return h.others >= (h.runtime_known ? interfaces::kClosableOthersKnownBytes : interfaces::kClosableOthersUnknownBytes);
}
std::string held_note(const GpuHeld& h) {
  if (!h.total || !h.others) return {};
  return std::to_string(h.others / MiB) +
         (h.runtime_known ? " MiB used by other processes" : " MiB used by runtime and other processes");
}
int copy_words(int head_dim, int bits) {
  if (bits < 2 || bits > 4 || head_dim <= 0) return 0;
  const int per = 16 / bits;
  auto words = [per](int pairs, int lanes) {
    const int own = pairs / per, left = pairs - own * per;
    const int share = left ? per / left : 1;
    return lanes * own + (left ? (lanes + share - 1) / share : 0);
  };
  return std::max(words(head_dim / 8, 4), words(head_dim / 16, 8));
}

uint64_t copy_position_bytes(const flyx_model_desc& m, int bits) {
  if (bits < 2 || bits > 4) return 0;
  for (int i = 0; i < m.n_states; ++i) {
    const auto& s = m.states[i];
    if (s.kind == FLYX_STATE_KV && s.n_kv > 0 && s.head_dim > 0 &&
        kv_storage::tier_candidate(s.layers, s.draft, s.window, false, s.head_dim))
      return uint64_t(s.n_kv) * 8 * (1 + copy_words(s.head_dim, bits));
  }
  return 0;
}
Limits compute_prefill_budgets(const MemorySnapshot& s) {
  Limits b;
  uint64_t reserve =
      paged_prefill_device_reserve(s.device_total_bytes, s.gpu_memory_paged, s.device_reserve_override_bytes,
                                   s.device_reserve_floor_bytes, s.device_granularity_bytes);
  auto device = plus(s.device_free_bytes, plus(s.live_paged_pool_device_bytes, s.reclaimable_device_bytes));
  b.carried_prefill_bytes = s.pending_prefill_carried_device_bytes;
  // Zero denotes an unknown limit. A measured, exhausted pool must still constrain the search.
  auto room = [](uint64_t available, uint64_t need) { return std::max<uint64_t>(1, minus(available, need)); };
  if (s.device_total_bytes)
    b.device_bytes = room(device, plus(reserve, plus(s.pending_unpaged_session_device_bytes, b.carried_prefill_bytes)));
  auto used = minus(s.pinned_usage_bytes, plus(s.live_paged_pinned_bytes, s.reclaimable_pinned_bytes));
  if (s.pinned_cap_bytes) b.pinned_bytes = room(s.pinned_cap_bytes, plus(used, s.pending_session_pinned_host_bytes));
  if (s.ram_available_bytes)
    b.ram_bytes = room(plus(plus(s.ram_available_bytes, s.legacy_freed_host_bytes), s.live_paged_host_bytes),
                       s.pending_session_pinned_host_bytes);
  return b;
}
uint64_t synced_steady_decode_device_bytes(uint64_t frozen, uint64_t post) {
  return post ? post : frozen;
}
uint64_t sample_exec_working_set(const Mem& before_model) {
  uint64_t ws = fallback_exec_working_set(before_model);
  if (before_model.cgroup_v2 && before_model.cgroup_file_mapped > before_model.cgroup_shmem) {
    ws = std::max(ws, before_model.cgroup_file_mapped - before_model.cgroup_shmem);
  }
  return ws;
}

uint64_t physical_host_floor(const Mem& mem, const HostKeepProfile& profile) {
  const uint64_t watermark = mem.watermark_headroom > 0 ? mem.watermark_headroom : (mem.min_free / 4);
  const uint64_t exec_ws = profile.exec_working_set > 0 ? profile.exec_working_set : fallback_exec_working_set(mem);
  return plus(watermark, exec_ws);
}

uint64_t host_keep(const Mem& mem, const HostKeepProfile& profile) {
  const uint64_t growth = profile.has_measurement ? profile.measured_extra : profile.load_runtime_growth;
  return plus(physical_host_floor(mem, profile), growth);
}

uint64_t host_pinnable_available(const Mem& mem, const HostKeepProfile& profile) {
  const uint64_t machine_raw = mem.host_available > 0 ? mem.host_available : mem.available;
  const uint64_t machine_pinnable = minus(machine_raw, mem.cma_free);
  if (!mem.cgroup_limited()) return machine_pinnable;
  uint64_t cg_avail = mem.cgroup_available;
  if (mem.cgroup_v2) {
    if (mem.cgroup_pinnable_available != UINT64_MAX) {
      if (profile.cgroup_kernel_accounted || mem.cgroup_kernel > 0)
        cg_avail = mem.cgroup_pinnable_available;
      else
        cg_avail = std::max(cg_avail, mem.cgroup_pinnable_available);
    } else if (profile.cgroup_kernel_accounted || mem.cgroup_kernel > 0 || mem.cgroup_kernel_reclaimable > 0) {
      if (mem.cgroup_kernel_reclaimable > 0) {
        cg_avail = minus(mem.cgroup_limit, cgroup_non_file(mem));
      } else {
        const uint64_t cg_non_file_avail = mem.cgroup_non_file_available != UINT64_MAX
                                               ? mem.cgroup_non_file_available
                                               : minus(mem.cgroup_limit, cgroup_non_file(mem));
        cg_avail = std::min(cg_avail, cg_non_file_avail);
      }
    }
  }
  return std::min(machine_pinnable, cg_avail);
}

uint64_t host_room_for(const Mem& mem, uint64_t reserved, int64_t ram_reserve,
                       const HostKeepProfile& profile, bool for_pinned) {
  if (mem.total == 0) return 0;
  const uint64_t avail = for_pinned ? host_pinnable_available(mem, profile) : mem.available;
  const uint64_t keep = ram_reserve >= 0 ? uint64_t(ram_reserve) : host_keep(mem, profile);
  uint64_t spare = minus(avail, keep);
  spare = minus(spare, reserved);
  if (for_pinned && ram_reserve < 0 && profile.pin_overhead_ppm > 0) {
    const uint64_t ppm = std::min(profile.pin_overhead_ppm, kMaxPinOverheadPpm);
    spare = scale_down(spare, kOneMillion, kOneMillion + ppm);
  }
  return spare;
}

HostBudget kv_host_budget(const Mem& mem, int64_t kv_ram, uint64_t reserved, int64_t ram_reserve,
                          const HostKeepProfile& profile) {
  if (kv_ram > 0) return {uint64_t(kv_ram), uint64_t(kv_ram)};
  const uint64_t pinned = host_room_for(mem, reserved, ram_reserve, profile, /*for_pinned=*/true);
  const uint64_t pageable = std::min(pinned, host_room_for(mem, reserved, ram_reserve, profile, /*for_pinned=*/false));
  return {kv_ram == 0 ? pageable : pinned, pageable};
}

uint64_t ple_host_room(const Mem& mem, uint64_t reserved, int64_t ram_reserve,
                       const HostKeepProfile& profile) {
  return kv_host_budget(mem, -1, reserved, ram_reserve, profile).pageable;
}

uint64_t host_room_after_switch(Mem m, uint64_t freed, uint64_t used, int64_t reserve, const HostKeepProfile& p) {
  m.host_available = std::min(m.host_total, plus(m.host_available, freed));
  m.available = std::min(m.total, plus(m.available, freed));
  if (m.cgroup_limited()) {
    auto release = [&](uint64_t& room) {
      if (room != UINT64_MAX) room = std::min(m.cgroup_limit, plus(room, freed));
    };
    release(m.cgroup_available);
    release(m.cgroup_non_file_available);
    release(m.cgroup_pinnable_available);
    m.cgroup_current = minus(m.cgroup_current, freed);
    m.cgroup_anon = minus(m.cgroup_anon, freed);
  }
  return ple_host_room(m, used, reserve, p);
}
bool observe_open(HostKeepProfile* profile, const Mem& before_open, const Mem& after_open,
                  uint64_t offloaded_pinned_bytes, uint64_t offloaded_pageable_bytes) {
  if (!profile) return false;
  bool persisted_changed = false;
  if (after_open.cgroup_v2 && offloaded_pinned_bytes >= kKernelDetectMinBytes) {
    const uint64_t dk = minus(cgroup_live_kernel(after_open), cgroup_live_kernel(before_open));
    const uint64_t cg_held_delta = minus(cgroup_non_file(after_open), cgroup_non_file(before_open));
    const uint64_t cg_anon_shmem_delta = plus(minus(after_open.cgroup_anon, before_open.cgroup_anon),
                                                 minus(after_open.cgroup_shmem, before_open.cgroup_shmem));
    const uint64_t d_unattributed_held = minus(cg_held_delta, cg_anon_shmem_delta);
    const uint64_t threshold = std::min<uint64_t>(offloaded_pinned_bytes / 2, 64ull << 20);
    if (std::max(dk, d_unattributed_held) >= threshold && !profile->cgroup_kernel_accounted) {
      profile->cgroup_kernel_accounted = true;
      persisted_changed = true;
    }
  }
  const uint64_t anon_delta = minus(after_open.process_anon, before_open.process_anon);
  const uint64_t shmem_delta = minus(after_open.process_shmem, before_open.process_shmem);
  const uint64_t proc_delta = plus(anon_delta, shmem_delta);
  const bool proc_includes_pinned = offloaded_pinned_bytes > 0 && proc_delta >= offloaded_pinned_bytes / 2;
  const uint64_t planned_open_in_proc =
      plus(offloaded_pageable_bytes, proc_includes_pinned ? offloaded_pinned_bytes : 0);
  const uint64_t open_runtime = minus(proc_delta, planned_open_in_proc);
  profile->attempt_open_growth = open_runtime;
  profile->attempt_lower_growth = 0;
  profile->load_runtime_growth = std::max(profile->load_runtime_growth, open_runtime);

  if (offloaded_pinned_bytes >= kOverheadMinBytes && before_open.host_available > 0 && after_open.host_available > 0) {
    const uint64_t avail_drop = minus(before_open.host_available, after_open.host_available);
    const uint64_t accounted = plus(plus(offloaded_pinned_bytes, offloaded_pageable_bytes), open_runtime);
    const uint64_t ppm = measure_pin_ppm(avail_drop, accounted, offloaded_pinned_bytes);
    if (ppm > profile->pin_overhead_ppm) {
      if (ppm - profile->pin_overhead_ppm >= kPersistPpmDelta || !profile->has_measurement) persisted_changed = true;
      profile->pin_overhead_ppm = ppm;
    }
  }
  return persisted_changed;
}

void observe_lower(HostKeepProfile* profile, const Mem& before_lower, const Mem& after_lower) {
  if (!profile) return;
  const uint64_t proc_growth = plus(minus(after_lower.process_anon, before_lower.process_anon),
                                       minus(after_lower.process_shmem, before_lower.process_shmem));
  uint64_t cg_growth = 0;
  if (after_lower.cgroup_v2) cg_growth = minus(cgroup_non_file(after_lower), cgroup_non_file(before_lower));
  const uint64_t growth = std::max(proc_growth, cg_growth);
  profile->attempt_lower_growth = std::max(profile->attempt_lower_growth, growth);
  profile->load_runtime_growth =
      std::max(profile->load_runtime_growth, plus(profile->attempt_open_growth, profile->attempt_lower_growth));
}

bool observe_first_session(HostKeepProfile* profile, const Mem& before_alloc,
                           const Mem& after_peak, uint64_t planned_host_bytes,
                           uint64_t planned_mapped_bytes, bool allow_decrease, uint64_t floor_extra,
                           uint64_t floor_ppm, SessionObservation* obs_out) {
  if (!profile || planned_host_bytes == 0) return false;
  bool changed = false;

  const uint64_t mapped = std::min(planned_mapped_bytes, planned_host_bytes);
  const uint64_t cg_held_delta =
      after_peak.cgroup_v2 ? minus(cgroup_non_file(after_peak), cgroup_non_file(before_alloc)) : 0;
  const uint64_t cg_anon_shmem_delta =
      after_peak.cgroup_v2 ? plus(minus(after_peak.cgroup_anon, before_alloc.cgroup_anon),
                                     minus(after_peak.cgroup_shmem, before_alloc.cgroup_shmem))
                           : 0;
  if (after_peak.cgroup_v2 && mapped >= kKernelDetectMinBytes) {
    const uint64_t dk = minus(cgroup_live_kernel(after_peak), cgroup_live_kernel(before_alloc));
    const uint64_t d_unattributed_held = minus(cg_held_delta, cg_anon_shmem_delta);
    const uint64_t threshold = std::min<uint64_t>(mapped / 2, 64ull << 20);
    if (std::max(dk, d_unattributed_held) >= threshold) {
      if (!profile->cgroup_kernel_accounted) {
        profile->cgroup_kernel_accounted = true;
        changed = true;
      }
    } else if (allow_decrease && profile->cgroup_kernel_accounted && before_alloc.cgroup_kernel < mapped / 2) {
      profile->cgroup_kernel_accounted = false;
      changed = true;
    }
  }

  const uint64_t planned_in_proc = minus(planned_host_bytes, mapped);
  const uint64_t p_anon = minus(after_peak.process_anon, before_alloc.process_anon);
  const uint64_t p_shmem = minus(after_peak.process_shmem, before_alloc.process_shmem);
  const uint64_t p_delta = plus(p_anon, p_shmem);
  const bool proc_includes_mapped = mapped > 0 && p_delta >= mapped / 2;
  const uint64_t planned_for_proc = proc_includes_mapped ? planned_host_bytes : planned_in_proc;
  uint64_t ov = minus(p_delta, planned_for_proc);
  uint64_t accounted_delta = plus(planned_host_bytes, ov);
  if (after_peak.cgroup_v2) {
    const uint64_t planned_in_cg = profile->cgroup_kernel_accounted ? planned_host_bytes : planned_in_proc;
    const uint64_t cg_ov = minus(cg_held_delta, planned_in_cg);
    if (cg_ov > ov) {
      ov = cg_ov;
      accounted_delta = profile->cgroup_kernel_accounted ? cg_held_delta : plus(planned_host_bytes, ov);
    }
  }
  const uint64_t extra = std::max(ov, floor_extra);

  const uint64_t sane_cap =
      effective_extra_cap(before_alloc.host_total > 0 ? before_alloc.host_total / 2 : 0);
  if (extra > sane_cap) return false;

  if (obs_out) {
    obs_out->extra = extra;
    obs_out->pin_overhead_ppm = 0;
    obs_out->pin_overhead_measured = false;
  }

  if (planned_host_bytes >= kOverheadMinBytes && before_alloc.host_available > 0 && after_peak.host_available > 0) {
    const uint64_t avail_drop = minus(before_alloc.host_available, after_peak.host_available);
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

std::string host_keep_key(const std::string& os, const std::string& driver, const std::string& backend,
                          const std::string& build, const std::string& gpu, const Mem& m) {
  return "v2|" + os + "|" + driver + "|" + backend + "|" + build + "|" + gpu + "|" + std::to_string(m.host_total) +
         "|" + std::to_string(m.cgroup_limit);
}
bool host_keep_cache_enabled(const std::string& dir, const std::string& opts) {
  std::string norm;
  for (unsigned char c : opts)
    if (!std::isspace(c)) norm += char(std::tolower(c));
  auto pos = norm.rfind("strata_profile=");
  auto value = pos == std::string::npos ? "" : norm.substr(pos + 15, norm.find(',', pos) - pos - 15);
  return !dir.empty() && dir != "off" && value != "off" && value != "nocache";
}
std::string host_keep_path(const std::string& dir, const std::string& key) {
  uint64_t hash = 0;
  for (unsigned char c : key) hash = hash * 131 + c;
  return dir + "/host_keep_" + std::to_string(hash) + ".txt";
}
namespace {
std::string record(const std::string& key, const HostKeepProfile& p) {
  return key + "\nmeasured_extra=" + std::to_string(p.measured_extra) +
         "\npin_overhead_ppm=" + std::to_string(p.pin_overhead_ppm) +
         "\ncgroup_kernel_accounted=" + std::to_string(p.cgroup_kernel_accounted) + "\n";
}
bool allowed(const HostKeepProfile& p, uint64_t max) {
  return p.measured_extra <= effective_extra_cap(max) && p.pin_overhead_ppm <= kMaxPinOverheadPpm;
}
}  // namespace
bool write_host_keep(const std::string& dir, const std::string& key, const HostKeepProfile& p, uint64_t max) {
  if (dir.empty() || !p.has_measurement || !allowed(p, max)) return false;
  auto path = std::filesystem::u8path(host_keep_path(dir, key));
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  return !ec && interfaces::write_file_atomic(path, record(key, p));
}
std::optional<HostKeepProfile> read_host_keep(const std::string& dir, const std::string& key, uint64_t max) {
  if (dir.empty()) return {};
  std::ifstream in(std::filesystem::u8path(host_keep_path(dir, key)), std::ios::binary);
  char data[4096];
  in.read(data, sizeof(data));
  if (!in.gcount() || in.gcount() == sizeof(data)) return {};
  std::string str(data, size_t(in.gcount()));
  HostKeepProfile p;
  p.has_measurement = true;
  std::istringstream lines(str);
  std::string line;
  std::getline(lines, line);
  auto field = [&](auto& target) {
    if (!std::getline(lines, line)) return false;
    std::istringstream num(line.substr(line.find('=') + 1));
    return bool(num >> target);
  };
  if (field(p.measured_extra) && field(p.pin_overhead_ppm) && field(p.cgroup_kernel_accounted) && allowed(p, max) &&
      record(key, p) == str)
    return p;
  return {};
}
const char* fit_name(FileFitKind k) {
  switch (k) {
    case FileFitKind::kGpu:
      return "gpu";
    case FileFitKind::kHost:
      return "host";
    case FileFitKind::kTooBig:
      return "too_big";
    default:
      return "unknown";
  }
}
FileFit fit_file(const FileBytes& f, const FitRoom& r) {
  if (!f.total) return {FileFitKind::kUnknown};
  auto usable = minus(r.gpu, interfaces::device_runtime_floor(r.gpu));
  if (f.total <= usable) return {FileFitKind::kGpu, f.total, 0, 0, f.table ? FLYX_PLE_GPU : FLYX_PLE_AUTO};
  auto table = std::min(f.table, f.total), gpu = std::min(f.total - table, usable), host = f.total - table - gpu;
  int place =
      !table ? FLYX_PLE_AUTO
             : interfaces::host_ple_placement(table, true, minus(r.host, host), r.ple_hot_bytes, minus(r.pinned, host));
  auto cache = interfaces::ple_host_bytes(place, table, r.ple_hot_bytes);
  if (place == FLYX_PLE_DISK) {
    // A disk table leaves room to use the reserve for the resident weights alone.
    auto max_gpu = std::min(f.total - table, r.gpu);
    while (gpu < max_gpu) {
      const auto trial = max_gpu - (max_gpu - gpu) / 2;
      if (interfaces::device_runtime_floor(trial) <= r.gpu - trial)
        gpu = trial;
      else
        max_gpu = trial - 1;
    }
    host = f.total - table - gpu;
  }
  bool past = host + cache > r.pinned;
  auto kind = past || host + cache > r.host
                  ? FileFitKind::kTooBig
                  : (!host && place != FLYX_PLE_DISK ? FileFitKind::kGpu : FileFitKind::kHost);
  if (kind == FileFitKind::kTooBig && !table && f.maybe_table > table &&
      minus(f.total, f.maybe_table) <= plus(r.host, r.gpu))
    kind = FileFitKind::kUnknown;
  return {kind, gpu, host + cache, table - cache, place, past};
}
}  // namespace flyx::plan
