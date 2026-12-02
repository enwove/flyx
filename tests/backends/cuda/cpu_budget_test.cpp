// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CPUs a worker pool may take (backends/cuda/runtime/offload/cpu_budget.h), without CUDA: the quota parsers, the
// cgroup tree from /proc/self/cgroup, physical cores, a Windows job's rate, the default worker count, and this
// process's own budget read on this system; and the hybrid's take tables kept between loads, and what they are worth
// to a layer's rounds (hybrid_cache.h).
#include "backends/cuda/runtime/offload/cpu_budget.h"
#include "backends/cuda/runtime/offload/hybrid_cache.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "tests/common/check.h"

using namespace flyx::cuda;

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

  // The hybrid's take tables between loads (hybrid_cache.h): a file of this key and its shapes, whole, or nothing.
  std::vector<HybridTakeEntry> entries(2);
  entries[0].dtype = 16, entries[0].N = 2048, entries[0].K = 2560, entries[0].host = 59;
  entries[1].dtype = 29, entries[1].N = 2048, entries[1].K = 2560, entries[1].host = 59;
  for (int n = 0; n < kHybridTakeEntries; ++n) {
    entries[0].take[0].k[n] = uint8_t(std::min(n / 2, 4));
    entries[1].take[1].k[n] = uint8_t(n % 9);
    entries[0].value[0].save_us[n] = n / 2 ? 0.1f * float(n) : 0.f;
  }
  entries[0].value[0].measured = true;
  entries[0].value[0].idle_us = 4.3f;
  const std::string machine = "RTX 5070 Ti|ab12|0000:01:00|13000|AMD Ryzen 9 5950X|15|1|2000";
  const HybridCacheKernel kernel{true, -1, "rtx5070ti"};
  const uint64_t key = hybrid_cache_key(machine, kernel, entries);
  const std::string text = encode_hybrid_takes(key, entries);
  std::vector<HybridTakeEntry> back;
  const bool round = decode_hybrid_takes(text, key, &back) && back.size() == 2 && back[0].host == 59 &&
                     back[1].dtype == 29 && std::equal(std::begin(back[0].take[0].k), std::end(back[0].take[0].k),
                                                       std::begin(entries[0].take[0].k)) &&
                     back[1].take[1].k[17] == 17 % 9 && back[0].value[0].measured && back[0].value[0].idle_us == 4.3f &&
                     std::abs(back[0].value[0].save_us[17] - 1.7f) < 1e-4f && back[0].value[0].save_us[1] == 0 &&
                     !back[0].value[1].measured && !back[1].value[0].measured;
  std::vector<HybridTakeEntry> untouched(1);
  std::string flipped = text;
  flipped[text.find("shape") + 8] ^= 1;  // a digit of the first shape's dtype
  const bool refused = !decode_hybrid_takes(text, key + 1, &untouched) && !decode_hybrid_takes(flipped, key, &untouched) &&
                       !decode_hybrid_takes(text.substr(0, text.rfind("sum")), key, &untouched) &&
                       !decode_hybrid_takes("", key, &untouched) && untouched.size() == 1;
  const bool keyed = hybrid_cache_key("another machine", kernel, entries) != key &&
                     hybrid_cache_key(machine, kernel, {entries[0]}) != key &&
                     hybrid_cache_key(machine, {false, -1, "rtx5070ti"}, entries) != key &&
                     hybrid_cache_key(machine, {true, 0, "rtx5070ti"}, entries) != key &&
                     hybrid_cache_key(machine, {true, -1, "rtx4090"}, entries) != key &&
                     hybrid_cache_key(machine, {true, -1, ""}, entries) ==
                         hybrid_cache_key(machine, {true, -1, "defaults"}, entries) &&
                     hybrid_cache_key(machine, {true, -1, "defaults"}, entries) != key;
  check(round && refused && keyed && hybrid_cache_folder("0").empty() &&
            hybrid_cache_folder("/tmp/x") == std::filesystem::path("/tmp/x"),
        "hybrid take cache: the text round-trips; another key, kernel config, changed byte or missing checksum is refused");
  const auto folder = std::filesystem::temp_directory_path() / "flyx_hybrid_cache_test";
  std::filesystem::remove_all(folder);
  const auto file = hybrid_cache_file(folder, key);
  std::vector<HybridTakeEntry> loaded;
  check(!load_hybrid_takes(file, key, &loaded) && save_hybrid_takes(file, key, entries) &&
            load_hybrid_takes(file, key, &loaded) && loaded.size() == 2 && save_hybrid_takes(file, key, entries) &&
            !std::filesystem::exists(std::filesystem::path(file.string() + ".tmp")),
        "hybrid take cache: none before, kept and read back, rewritten in place without its temporary");
  std::filesystem::remove_all(folder);

  // Whether a layer's rounds take the hybrid's kernels (hybrid_visit_gain): a visit's expected saving with them, its
  // routes on host experts as often as the layer's go there, the measured saving where the take hands some and the
  // kernels' cost where it hands none.  One row of 8 routes, the table handing 1 from 3 candidates on (13 us saved) and
  // the kernels 4 us: at a host share of 0.15 (P(n >= 3) = 0.105) the visit loses 2.2 us, at 0.5 (0.855) it saves 10.5.
  HybridTake from3;
  HybridValue v;
  v.measured = true, v.idle_us = 4;
  for (int n = 3; n < kHybridTakeEntries; ++n) from3.k[n] = 1, v.save_us[n] = 13;
  const double rare = hybrid_visit_gain(from3, v, 8, 0.15), often = hybrid_visit_gain(from3, v, 8, 0.5);
  const double none = hybrid_visit_gain(from3, v, 8, 0), all = hybrid_visit_gain(from3, v, 8, 1);
  check(std::abs(rare - (0.10522 * 13 - 0.89478 * 4)) < 1e-3 && std::abs(often - (0.85547 * 13 - 0.14453 * 4)) < 1e-3 &&
            none == -4 && all == 13 && hybrid_visit_gain(from3, HybridValue{}, 8, 0.15) > 0,
        "hybrid_visit_gain: a binomial visit's saving with the kernels, against their cost where none is handed");
  return flyx::test::finish("cpu_budget_test");
}
