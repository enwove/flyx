// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/resources/cpu_budget.h"
#include "core/os/cgroup_memory.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string_view>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#elif defined(__linux__)
#include <sched.h>
#endif
#if !defined(_WIN32) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

namespace flyx::resources {
namespace {
[[maybe_unused]] std::string read_text(const std::string& path) {
  std::ifstream in(path);
  return in ? std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()) : std::string();
}
}  // namespace

double cgroup_quota(const std::string& cpu_max) {
  long long quota = 0, period = 0;
  if (std::sscanf(cpu_max.c_str(), "%lld %lld", &quota, &period) != 2 || quota <= 0 || period <= 0) return 0;
  return double(quota) / double(period);
}

std::string cgroup_path(const std::string& proc_self_cgroup, const std::string& controller) {
  return os::cgroup_path(proc_self_cgroup, controller);
}

std::vector<std::string> cgroup_dirs(const std::string& mount, const std::string& path) {
  return os::cgroup_dirs(mount, path);
}

double tightest_quota(const std::vector<double>& quotas) {
  double least = 0;
  for (double q : quotas)
    if (q > 0 && (least == 0 || q < least)) least = q;
  return least;
}

int unique_cores(std::vector<std::pair<int, int>> package_core) {
  std::sort(package_core.begin(), package_core.end());
  return int(std::unique(package_core.begin(), package_core.end()) - package_core.begin());
}

double job_rate_cpus(unsigned rate, int processors) {
  return rate ? double(rate) / 10000.0 * double(std::max(1, processors)) : 0;
}

int pool_threads(const CpuBudget& b, int cap) {
  const int logical = std::max(1, b.logical);
  int usable = logical;
  if (b.quota > 0) usable = std::min(usable, std::max(1, int(std::floor(b.quota + 1e-9))));
  const int cores = b.cores > 0 ? std::min(b.cores, logical) : std::max(1, logical / 2);
  return std::clamp(std::min(cores, usable) - 1, 1, std::max(1, cap));
}

std::string cpu_brand() {
  std::string brand;
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
  unsigned regs[12] = {};
  for (unsigned i = 0; i < 3; ++i) {
#if defined(_WIN32)
    int r[4];
    __cpuid(r, int(0x80000002u + i));
    for (int j = 0; j < 4; ++j) regs[4 * i + j] = unsigned(r[j]);
#else
    __get_cpuid(0x80000002u + i, &regs[4 * i], &regs[4 * i + 1], &regs[4 * i + 2], &regs[4 * i + 3]);
#endif
  }
  brand.assign(reinterpret_cast<const char*>(regs), sizeof(regs));
  brand.resize(brand.find('\0') == std::string::npos ? brand.size() : brand.find('\0'));
#elif defined(__linux__)
  const std::string cpuinfo = read_text("/proc/cpuinfo");
  for (size_t pos = 0; pos < cpuinfo.size();) {
    const size_t nl = cpuinfo.find('\n', pos);
    const std::string_view line =
        nl == std::string::npos ? std::string_view(cpuinfo).substr(pos) : std::string_view(cpuinfo).substr(pos, nl - pos);
    if (line.starts_with("model name") || line.starts_with("CPU part")) {
      const size_t colon = line.find(':');
      brand = std::string(colon == std::string_view::npos ? line : line.substr(colon + 1));
      break;
    }
    if (nl == std::string::npos) break;
    pos = nl + 1;
  }
#endif
  while (!brand.empty() && brand.back() == ' ') brand.pop_back();
  const size_t first = brand.find_first_not_of(' ');
  return first == std::string::npos ? std::string() : brand.substr(first);
}

CpuBudget cpu_budget() {
  CpuBudget b;
  b.logical = std::max(1, int(std::thread::hardware_concurrency()));
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  std::vector<int> allowed;
  if (sched_getaffinity(0, sizeof(set), &set) == 0)
    for (int c = 0; c < CPU_SETSIZE; ++c)
      if (CPU_ISSET(c, &set)) allowed.push_back(c);
  if (!allowed.empty()) b.logical = int(allowed.size());
  std::vector<std::pair<int, int>> ids;
  for (int c : allowed) {
    const std::string topo = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
    int package = -1, core = -1;
    if (std::sscanf(read_text(topo + "physical_package_id").c_str(), "%d", &package) != 1 ||
        std::sscanf(read_text(topo + "core_id").c_str(), "%d", &core) != 1) {
      ids.clear();
      break;
    }
    ids.emplace_back(package, core);
  }
  if (!ids.empty()) b.cores = unique_cores(ids);
  // The quota: the process's own cgroup and its parents, v2 then v1 (a private cgroup namespace shows its root).
  const std::string self = read_text("/proc/self/cgroup");
  std::vector<double> quotas;
  for (const auto& dir : cgroup_dirs("/sys/fs/cgroup", cgroup_path(self, "")))
    quotas.push_back(cgroup_quota(read_text(dir + "/cpu.max")));
  double quota = tightest_quota(quotas);
  if (!quota) {
    const std::string v1 = cgroup_path(self, "cpu");
    for (const char* mount : {"/sys/fs/cgroup/cpu,cpuacct", "/sys/fs/cgroup/cpu"}) {
      quotas.clear();
      for (const auto& dir : cgroup_dirs(mount, v1))
        quotas.push_back(cgroup_quota(read_text(dir + "/cpu.cfs_quota_us") + " " +
                                      read_text(dir + "/cpu.cfs_period_us")));
      if ((quota = tightest_quota(quotas))) break;
    }
  }
  b.quota = quota;
#elif defined(_WIN32)
  DWORD_PTR process = 0, system = 0;
  if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process) {
    int n = 0;
    for (DWORD_PTR m = process; m; m &= m - 1) ++n;
    // One processor group's mask: a process across groups (more than 64 threads) takes them all.
    const DWORD all = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    b.logical = GetActiveProcessorGroupCount() > 1 ? int(all) : n;
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<char> buffer(bytes);
    auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data());
    if (bytes && GetLogicalProcessorInformationEx(RelationProcessorCore, info, &bytes)) {
      int cores = 0;
      for (DWORD at = 0; at < bytes;) {
        auto* p = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + at);
        const GROUP_AFFINITY& g = p->Processor.GroupMask[0];
        if (GetActiveProcessorGroupCount() > 1 || (g.Mask & process)) ++cores;
        at += p->Size;
      }
      b.cores = cores;
    }
  }
  JOBOBJECT_CPU_RATE_CONTROL_INFORMATION rate{};
  if (QueryInformationJobObject(nullptr, JobObjectCpuRateControlInformation, &rate, sizeof(rate), nullptr) &&
      (rate.ControlFlags & JOB_OBJECT_CPU_RATE_CONTROL_ENABLE) && (rate.ControlFlags & JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP))
    b.quota = job_rate_cpus(rate.CpuRate, int(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS)));
#endif
  return b;
}

}  // namespace flyx::resources
