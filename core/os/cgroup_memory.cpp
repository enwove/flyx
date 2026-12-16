// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/os/cgroup_memory.h"

#include <algorithm>
#include <charconv>
#include <string_view>
#include <vector>

namespace flyx::os {
namespace {

uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }

template <class Fn>
void for_each_line(std::string_view text, Fn&& fn) {
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t nl = text.find('\n', pos);
    const std::string_view line = nl == std::string_view::npos ? text.substr(pos) : text.substr(pos, nl - pos);
    if (!fn(line)) return;
    if (nl == std::string_view::npos) break;
    pos = nl + 1;
  }
}

// A whole number at the start of `text` (a cgroup file's value); false for "max", empty text or no digits.
bool number(std::string_view text, uint64_t* out) {
  size_t i = 0;
  while (i < text.size() && (text[i] == ' ' || text[i] == '\n' || text[i] == '\t')) ++i;
  if (i >= text.size() || text[i] < '0' || text[i] > '9') return false;
  uint64_t val = 0;
  const auto res = std::from_chars(text.data() + i, text.data() + text.size(), val);
  if (res.ec == std::errc::result_out_of_range) {
    *out = UINT64_MAX;
    return true;
  }
  if (res.ec != std::errc{}) return false;
  *out = val;
  return true;
}

// A "key value" line of a memory.stat file (0 where absent).
uint64_t stat_value(std::string_view stat, std::string_view key) {
  uint64_t result = 0;
  for_each_line(stat, [&](std::string_view line) {
    if (line.size() > key.size() && line.starts_with(key) && line[key.size()] == ' ') {
      uint64_t v = 0;
      result = number(line.substr(key.size() + 1), &v) ? v : 0;
      return false;
    }
    return true;
  });
  return result;
}

// v1 reports "no limit" as a page-rounded LONG_MAX; anything past half the address space is none.
constexpr uint64_t kNoLimit = uint64_t(1) << 62;

void take(CgroupMemory* m, uint64_t limit, uint64_t used, uint64_t reclaimable) {
  if (limit >= kNoLimit) return;
  const uint64_t held = used - std::min(used, reclaimable);
  m->limit = std::min(m->limit, limit);
  m->available = std::min(m->available, limit - std::min(limit, held));
}

}  // namespace

std::string cgroup_path(std::string_view proc_self_cgroup, std::string_view controller, bool* found) {
  std::string result;
  for_each_line(proc_self_cgroup, [&](std::string_view line) {
    const size_t a = line.find(':');
    const size_t b = a == std::string_view::npos ? a : line.find(':', a + 1);
    if (b == std::string_view::npos) return true;
    const std::string_view controllers = line.substr(a + 1, b - a - 1);
    const std::string_view path = line.substr(b + 1);
    if (controller.empty()) {
      if (controllers.empty() && line.substr(0, a) == "0") {
        if (found) *found = true;
        result = std::string(path);
        return false;
      }
      return true;
    }
    size_t pos = 0;
    while (pos <= controllers.size()) {
      const size_t comma = controllers.find(',', pos);
      const std::string_view name =
          comma == std::string_view::npos ? controllers.substr(pos) : controllers.substr(pos, comma - pos);
      if (name == controller) {
        if (found) *found = true;
        result = std::string(path);
        return false;
      }
      if (comma == std::string_view::npos) break;
      pos = comma + 1;
    }
    return true;
  });
  return result;
}

std::vector<std::string> cgroup_dirs(const std::string& mount, std::string path) {
  std::vector<std::string> dirs;
  while (!path.empty() && path.back() == '/') path.pop_back();
  for (;;) {
    dirs.push_back(mount + path);
    if (path.empty()) break;
    const size_t slash = path.rfind('/');
    path = slash == std::string::npos ? std::string() : path.substr(0, slash);
  }
  return dirs;
}

HostKernelMisc parse_meminfo_kernel_misc(const std::string& proc_meminfo) {
  HostKernelMisc out;
  if (proc_meminfo.empty()) return out;
  uint64_t mem_total = 0, mem_free = 0, buffers = 0, cached = 0, anon_pages = 0;
  uint64_t k_reclaimable = 0, s_reclaimable = 0, s_unreclaim = 0, slab_field = 0;
  uint64_t kernel_stack = 0, page_tables = 0, sec_page_tables = 0, percpu = 0, hugetlb = 0, zswap = 0;
  for_each_line(proc_meminfo, [&](std::string_view line) {
    const size_t colon = line.find(':');
    if (colon == std::string_view::npos) return true;
    uint64_t kb = 0;
    if (!number(line.substr(colon + 1), &kb)) return true;
    const uint64_t bytes = kb > UINT64_MAX / 1024 ? UINT64_MAX : kb * 1024;
    const std::string_view key = line.substr(0, colon);
    if (key == "MemTotal") mem_total = bytes;
    else if (key == "MemFree") mem_free = bytes;
    else if (key == "Buffers") buffers = bytes;
    else if (key == "Cached") cached = bytes;
    else if (key == "AnonPages") anon_pages = bytes;
    else if (key == "KReclaimable") k_reclaimable = bytes;
    else if (key == "SReclaimable") s_reclaimable = bytes;
    else if (key == "SUnreclaim") s_unreclaim = bytes;
    else if (key == "Slab") slab_field = bytes;
    else if (key == "KernelStack") kernel_stack = bytes;
    else if (key == "PageTables") page_tables = bytes;
    else if (key == "SecPageTables") sec_page_tables = bytes;
    else if (key == "Percpu") percpu = bytes;
    else if (key == "Hugetlb") hugetlb = bytes;
    else if (key == "Zswap") zswap = bytes;
    return true;
  });
  out.reclaimable = k_reclaimable > s_reclaimable ? k_reclaimable - s_reclaimable : 0;
  if (mem_total == 0) return out;
  const uint64_t slab = slab_field > 0 ? slab_field : sat_add(s_reclaimable, s_unreclaim);
  uint64_t known = mem_free;
  known = sat_add(known, buffers);
  known = sat_add(known, cached);
  known = sat_add(known, anon_pages);
  known = sat_add(known, slab);
  known = sat_add(known, kernel_stack);
  known = sat_add(known, page_tables);
  known = sat_add(known, sec_page_tables);
  known = sat_add(known, percpu);
  known = sat_add(known, hugetlb);
  known = sat_add(known, zswap);
  out.total = mem_total > known ? mem_total - known : 0;
  return out;
}

CgroupMemory cgroup_memory(const std::string& proc_self_cgroup,
                           const std::function<std::string(const std::string&)>& read,
                           HostKernelMisc host_kernel_misc) {
  CgroupMemory m;
  bool v2 = false;
  const std::string unified = cgroup_path(proc_self_cgroup, "", &v2);
  if (v2) {
    // The mount point comes last: a private cgroup namespace (a container's) shows its own cgroup there.
    for (const std::string& dir : cgroup_dirs("/sys/fs/cgroup", unified)) {
      // memory.high too (systemd's MemoryHigh=, Kubernetes' memory QoS, often 0.9 of the limit): past it the kernel
      // throttles every allocation of the cgroup, and pinned pages cannot be reclaimed to get back under it, so a load
      // sized past it stalls where one past memory.max is killed.  "max" in either: no limit there.
      uint64_t used = 0;
      if (!number(read(dir + "/memory.current"), &used)) continue;
      const std::string stat = read(dir + "/memory.stat");
      const uint64_t anon = stat_value(stat, "anon");
      const uint64_t shmem = stat_value(stat, "shmem");
      const uint64_t kernel = stat_value(stat, "kernel");
      const uint64_t slab_reclaimable = stat_value(stat, "slab_reclaimable");
      const uint64_t slab_unreclaimable = stat_value(stat, "slab_unreclaimable");
      const uint64_t slab_stat = stat_value(stat, "slab");
      const uint64_t slab = slab_stat > 0 ? slab_stat : sat_add(slab_reclaimable, slab_unreclaimable);
      // Sub-counters included inside MEMCG_KMEM (`kernel`).  `sock` (MEMCG_SOCK) is charged directly to memory.current
      // rather than `kernel`, so it is deliberately excluded here.
      const uint64_t kernel_known =
          sat_add(slab, sat_add(stat_value(stat, "kernel_stack"),
                                sat_add(stat_value(stat, "pagetables"),
                                        sat_add(stat_value(stat, "sec_pagetables"),
                                                sat_add(stat_value(stat, "percpu"),
                                                        stat_value(stat, "vmalloc"))))));
      const uint64_t kernel_misc = kernel > kernel_known ? kernel - kernel_known : 0;
      // Pigeonhole lower bound on the portion of host NR_KERNEL_MISC_RECLAIMABLE that must reside in this cgroup's
      // `kernel_misc`: everything in host_kernel_misc.total outside `kernel_misc` (ZFS ARC, DRM/TTM, other
      // containers' pools, host kernel misc) could hold part of host_kernel_misc.reclaimable, so only the excess
      // above `outside_kernel_misc` is guaranteed to belong to this cgroup.
      uint64_t kernel_reclaimable = 0;
      if (host_kernel_misc.total > 0 && host_kernel_misc.reclaimable > 0) {
        const uint64_t outside_kernel_misc =
            host_kernel_misc.total > kernel_misc ? host_kernel_misc.total - kernel_misc : 0;
        const uint64_t own_reclaimable = host_kernel_misc.reclaimable > outside_kernel_misc
                                             ? host_kernel_misc.reclaimable - outside_kernel_misc
                                             : 0;
        kernel_reclaimable = std::min(kernel_misc, own_reclaimable);
      }
      const uint64_t file_mapped = stat_value(stat, "file_mapped");
      const uint64_t active_file = stat_value(stat, "active_file");
      const uint64_t inactive_file = stat_value(stat, "inactive_file");
      uint64_t swap_max = UINT64_MAX;
      if (uint64_t s = 0; number(read(dir + "/memory.swap.max"), &s) && s < kNoLimit) swap_max = s;
      const bool first_v2 = !m.v2;
      m.v2 = true;
      m.swap_limit = std::min(m.swap_limit, swap_max);
      if (first_v2 && !m.limited()) {
        m.current = used;
        m.anon = anon;
        m.shmem = shmem;
        m.kernel = kernel;
        m.slab_reclaimable = slab_reclaimable;
        m.kernel_reclaimable = kernel_reclaimable;
        m.file_mapped = file_mapped;
        m.active_file = active_file;
        m.inactive_file = inactive_file;
      }
      uint64_t max = 0, high = 0;
      const bool has_max = number(read(dir + "/memory.max"), &max), has_high = number(read(dir + "/memory.high"), &high);
      if (!has_max && !has_high) continue;
      const uint64_t limit = std::min(has_max ? max : UINT64_MAX, has_high ? high : UINT64_MAX);
      if (limit >= kNoLimit) continue;
      const uint64_t reclaimable = sat_add(sat_add(active_file, inactive_file), slab_reclaimable);
      const uint64_t held = used - std::min(used, reclaimable);
      const uint64_t avail = limit - std::min(limit, held);
      const uint64_t kernel_unreclaimable = kernel - std::min(kernel, slab_reclaimable);
      const uint64_t non_file = std::max(held, sat_add(sat_add(anon, shmem), kernel_unreclaimable));
      const uint64_t non_file_avail = limit - std::min(limit, non_file);
      const uint64_t held_pinnable = held - std::min(held, kernel_reclaimable);
      const uint64_t kernel_live = kernel_unreclaimable - std::min(kernel_unreclaimable, kernel_reclaimable);
      const uint64_t non_file_pinnable = std::max(held_pinnable, sat_add(sat_add(anon, shmem), kernel_live));
      const uint64_t pinnable_avail = limit - std::min(limit, non_file_pinnable);
      const bool tighter = !m.limited() || avail < m.available;
      m.limit = std::min(m.limit, limit);
      m.available = std::min(m.available, avail);
      m.non_file_available = std::min(m.non_file_available, non_file_avail);
      m.pinnable_available = std::min(m.pinnable_available, pinnable_avail);
      if (tighter) {
        m.current = used;
        m.anon = anon;
        m.shmem = shmem;
        m.kernel = kernel;
        m.slab_reclaimable = slab_reclaimable;
        m.kernel_reclaimable = kernel_reclaimable;
        m.file_mapped = file_mapped;
        m.active_file = active_file;
        m.inactive_file = inactive_file;
      }
    }
    if (m.limit != UINT64_MAX) return m;
  }
  bool v1 = false;
  const std::string memory = cgroup_path(proc_self_cgroup, "memory", &v1);
  if (!v1) return m;
  for (const std::string& dir : cgroup_dirs("/sys/fs/cgroup/memory", memory)) {
    uint64_t limit = 0, used = 0;
    if (!number(read(dir + "/memory.limit_in_bytes"), &limit) || !number(read(dir + "/memory.usage_in_bytes"), &used))
      continue;
    const std::string stat = read(dir + "/memory.stat");
    // The hierarchy's limit (a parent's tighter one included) where the kernel gives it.
    if (const uint64_t h = stat_value(stat, "hierarchical_memory_limit"); h > 0) limit = std::min(limit, h);
    const uint64_t prev_limit = m.limit;
    take(&m, limit, used, stat_value(stat, "total_active_file") + stat_value(stat, "total_inactive_file"));
    if (m.limit != prev_limit) m.v2 = false;
  }
  return m;
}

uint64_t zoneinfo_watermark_headroom(const std::string& proc_zoneinfo, uint64_t page_size) {
  if (proc_zoneinfo.empty() || page_size == 0) return 0;
  uint64_t total_pages = 0;
  bool in_watermarks = false, have_low = false, have_high = false;
  uint64_t low = 0, high = 0;
  auto flush_zone = [&]() {
    if (have_low && have_high && high > low) {
      const uint64_t diff = high - low;
      total_pages = total_pages > UINT64_MAX - diff ? UINT64_MAX : total_pages + diff;
    }
    in_watermarks = false;
    have_low = false;
    have_high = false;
    low = high = 0;
  };
  for_each_line(proc_zoneinfo, [&](std::string_view line) {
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.starts_with("Node ")) {
      flush_zone();
      return true;
    }
    size_t i = 0;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
    if (i >= line.size()) return true;
    if (line.substr(i).starts_with("pages free")) {
      in_watermarks = true;
      return true;
    }
    if (!in_watermarks) return true;
    size_t j = i;
    while (j < line.size() && line[j] != ' ' && line[j] != '\t') ++j;
    const std::string_view key = line.substr(i, j - i);
    // Zone watermarks use bare "low <N>" / "high <N>" before "spanned"/"protection:"/"pagesets";
    // per-CPU pagesets use "high: <N>" with a colon and are intentionally ignored.
    if (key == "low" && j < line.size()) {
      have_low = number(line.substr(j), &low);
    } else if (key == "high" && j < line.size()) {
      have_high = number(line.substr(j), &high);
    } else if (key == "spanned" || key == "protection:" || key == "pagesets") {
      in_watermarks = false;
    }
    return true;
  });
  flush_zone();
  if (total_pages > UINT64_MAX / page_size) return UINT64_MAX;
  return total_pages * page_size;
}

}  // namespace flyx::os
