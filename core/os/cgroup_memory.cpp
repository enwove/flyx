// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/os/cgroup_memory.h"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <vector>

namespace flyx::os {
namespace {

// The path of the process's cgroup in a hierarchy: v2's "0::/path" line (controller ""), or v1's line naming
// `controller` among its comma-separated controllers.  Empty where none says.
std::string cgroup_path(const std::string& proc_self_cgroup, const std::string& controller, bool* found) {
  std::istringstream lines(proc_self_cgroup);
  for (std::string line; std::getline(lines, line);) {
    const size_t a = line.find(':'), b = a == std::string::npos ? a : line.find(':', a + 1);
    if (b == std::string::npos) continue;
    const std::string controllers = line.substr(a + 1, b - a - 1), path = line.substr(b + 1);
    if (controller.empty()) {
      if (controllers.empty() && line.compare(0, a, "0") == 0) return *found = true, path;
      continue;
    }
    std::istringstream names(controllers);
    for (std::string name; std::getline(names, name, ',');)
      if (name == controller) return *found = true, path;
  }
  return "";
}

// The cgroup's directory and its parents' up to the mount point, the deepest first.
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

// A whole number at the start of `text` (a cgroup file's value); false for "max", empty text or no digits.
bool number(const std::string& text, uint64_t* out) {
  const char* s = text.c_str();
  while (*s == ' ' || *s == '\n' || *s == '\t') ++s;
  if (*s < '0' || *s > '9') return false;
  char* end = nullptr;
  *out = std::strtoull(s, &end, 10);
  return end != s;
}

// A "key value" line of a memory.stat file (0 where absent).
uint64_t stat_value(const std::string& stat, const std::string& key) {
  std::istringstream lines(stat);
  for (std::string line; std::getline(lines, line);)
    if (line.size() > key.size() && line.compare(0, key.size(), key) == 0 && line[key.size()] == ' ') {
      uint64_t v = 0;
      return number(line.substr(key.size() + 1), &v) ? v : 0;
    }
  return 0;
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

CgroupMemory cgroup_memory(const std::string& proc_self_cgroup,
                           const std::function<std::string(const std::string&)>& read) {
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
        m.file_mapped = file_mapped;
        m.active_file = active_file;
        m.inactive_file = inactive_file;
      }
      uint64_t max = 0, high = 0;
      const bool has_max = number(read(dir + "/memory.max"), &max), has_high = number(read(dir + "/memory.high"), &high);
      if (!has_max && !has_high) continue;
      const uint64_t limit = std::min(has_max ? max : UINT64_MAX, has_high ? high : UINT64_MAX);
      if (limit >= kNoLimit) continue;
      const uint64_t held = used - std::min(used, active_file + inactive_file);
      const uint64_t avail = limit - std::min(limit, held);
      const bool tighter = !m.limited() || avail < m.available;
      m.limit = std::min(m.limit, limit);
      m.available = std::min(m.available, avail);
      if (tighter) {
        m.current = used;
        m.anon = anon;
        m.shmem = shmem;
        m.kernel = kernel;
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

}  // namespace flyx::os
