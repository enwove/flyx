// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CPUs a process's busy threads may take (core/resources/cpu_budget.h): the quota parsers, the cgroup tree from
// /proc/self/cgroup, physical cores, a Windows job's rate, the default worker count, and this process's own budget
// read on this system.
#include "core/resources/cpu_budget.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

#include "tests/common/check.h"

using namespace flyx::resources;

int main() {
  // cgroup v2 cpu.max and v1's quota and period: CPUs, none for "max" or -1.
  check(cgroup_quota("1152000 100000\n") == 11.52 && cgroup_quota("max 100000") == 0 && cgroup_quota("-1\n 100000\n") == 0 &&
            cgroup_quota("50000 100000") == 0.5 && cgroup_quota("") == 0,
        "cgroup_quota: a quota over its period in CPUs, none without one");
  // /proc/self/cgroup: v2's "0::path", or a v1 hierarchy by controller.
  const std::string v2 = "0::/system.slice/flyx.service\n";
  const std::string v1 = "12:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n1:name=systemd:/docker/abc\n";
  check(cgroup_path(v2, "") == "/system.slice/flyx.service" && cgroup_path(v1, "cpu") == "/docker/abc" &&
            cgroup_path(v1, "") == "" && cgroup_path(v2, "cpu") == "" && cgroup_path("0::/\n", "") == "/",
        "cgroup_path: the v2 path, and a v1 hierarchy's by its controller");
  // The directories up the tree: the process's own cgroup, its parents, the root.
  const auto dirs = cgroup_dirs("/sys/fs/cgroup", "/system.slice/flyx.service");
  check(dirs.size() == 3 && dirs[0] == "/sys/fs/cgroup/system.slice/flyx.service" &&
            dirs[1] == "/sys/fs/cgroup/system.slice" && dirs[2] == "/sys/fs/cgroup" &&
            cgroup_dirs("/sys/fs/cgroup", "/").size() == 1 && cgroup_dirs("/m", "").size() == 1,
        "cgroup_dirs: the cgroup, its parents and the root (a private namespace's root alone)");
  // A nested quota (systemd's CPUQuota= on a service under an unlimited slice) is the tightest along the path.
  check(tightest_quota({4.0, 0, 11.5}) == 4.0 && tightest_quota({0, 0}) == 0 && tightest_quota({}) == 0,
        "tightest_quota: the least quota along the path, none where none is set");
  // Physical cores: distinct (package, core) ids, so an SMT sibling counts once and a non-SMT thread is a core.
  check(unique_cores({{0, 0}, {0, 0}, {0, 1}, {0, 1}}) == 2 && unique_cores({{0, 0}, {0, 1}, {0, 2}}) == 3 &&
            unique_cores({{0, 0}, {1, 0}}) == 2,
        "unique_cores: SMT siblings once, each package's cores apart");
  // A Windows job's hard cap: hundredths of a percent of every processor.
  check(job_rate_cpus(5000, 16) == 8 && job_rate_cpus(10000, 12) == 12 && job_rate_cpus(0, 8) == 0,
        "job_rate_cpus: a CPU rate cap as CPUs");
  // The default workers: the physical cores but one, within a quota, at most the cap; half the threads where the
  // cores are not known.  A 16-core 32-thread machine takes 15; a 20-core one without SMT 16 (the cap), not 9; a
  // container's 11.5 CPUs 10; systemd's CPUQuota=400% 3.
  check(pool_threads({32, 16, 0}, 16) == 15 && pool_threads({20, 20, 0}, 16) == 16 && pool_threads({20, 20, 0}, 8) == 8 &&
            pool_threads({96, 48, 11.52}, 16) == 10 && pool_threads({32, 16, 4}, 16) == 3 &&
            pool_threads({32, 0, 0}, 16) == 15 && pool_threads({1, 1, 0}, 16) == 1 && pool_threads({8, 8, 0.5}, 16) == 1,
        "pool_threads: physical cores but one, within the quota and the cap");
  // This process on this system: at least one thread, cores among them, a quota if any.
  const CpuBudget here = cpu_budget();
  const int threads = pool_threads(here, 16);
  const unsigned system = std::thread::hardware_concurrency();
  check(here.logical >= 1 && (system == 0 || here.logical <= int(system)) && here.cores >= 0 &&
            here.cores <= here.logical && here.quota >= 0 && threads >= 1 && threads <= 16,
        "cpu_budget: this process's threads, cores and quota, and a pool size from them");
  std::printf("cpu_budget here: %d threads, %d cores, quota %.2f CPUs: %d workers; CPU \"%s\"\n", here.logical,
              here.cores, here.quota, threads, cpu_brand().c_str());

  return flyx::test::finish("cpu_budget_test");
}
