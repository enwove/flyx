// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CPUs a process may give worker threads: the hardware threads of its affinity, the physical cores among them, and
// a quota the system sets on its CPU time (Linux: the cgroup cpu.max along the process's own cgroup and its parents,
// systemd's CPUQuota= and a container's limit alike; Windows: a job's hard CPU rate cap).  Workers past a quota are
// throttled together, mid-visit; workers on a core's second thread share its arithmetic.  Plain C++: the core's
// ledger (core_ledger.h) reads it and gives the backend its pools' threads; tests/core/resources/cpu_budget_test.cpp.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace flyx::resources {

struct CpuBudget {
  int logical = 1;   // hardware threads in the process's affinity
  int cores = 0;     // physical cores among them (0: not known)
  double quota = 0;  // CPUs' worth of CPU time a quota allows (0: none)
};

// This process's, read now.
CpuBudget cpu_budget();
// The CPU's brand string (x86 CPUID; elsewhere /proc/cpuinfo's model name), "" where there is none: part of a
// machine's identity for what is measured on it.
std::string cpu_brand();
// A pool's workers by default: the physical cores but one (the engine's own thread keeps a core; half the hardware
// threads where the cores are not known), within a quota (rounded down), at least 1 and at most `cap`.
int pool_threads(const CpuBudget& budget, int cap);

// The parts, for the tests.
// A cgroup v2 cpu.max ("quota period"), or cgroup v1's quota and period ("quota period", -1 for none): the CPUs it
// allows; 0 for none ("max period", -1, or anything else).
double cgroup_quota(const std::string& cpu_max);
// From /proc/self/cgroup: the path of the cgroup v2 hierarchy ("0::path", controller empty) or of the v1 hierarchy
// whose controllers include `controller`; "" where there is none.
std::string cgroup_path(const std::string& proc_self_cgroup, const std::string& controller);
// The cgroup directories from `path` up to the hierarchy's root under `mount` ("/a/b" under "/sys/fs/cgroup":
// /sys/fs/cgroup/a/b, /sys/fs/cgroup/a, /sys/fs/cgroup).
std::vector<std::string> cgroup_dirs(const std::string& mount, const std::string& path);
// The tightest of the quotas along a cgroup's path (the least above 0), 0 for none.
double tightest_quota(const std::vector<double>& quotas);
// The physical cores among hardware threads given as (package, core) ids.
int unique_cores(std::vector<std::pair<int, int>> package_core);
// A Windows job's hard CPU rate cap (JOBOBJECT_CPU_RATE_CONTROL_INFORMATION::CpuRate: hundredths of a percent of all
// the system's processors) as CPUs, for a system of `processors`.
double job_rate_cpus(unsigned rate, int processors);

}  // namespace flyx::resources
