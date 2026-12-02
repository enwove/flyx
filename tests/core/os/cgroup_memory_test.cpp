// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cgroup_memory (core/os/cgroup_memory.h): the headroom a container's or a unit's memory cgroup leaves, from fake
// cgroup files (v2 and v1, private namespaces, nested limits, page cache and pinned memory).
#include <cstdint>
#include <map>
#include <string>

#include "core/os/cgroup_memory.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

constexpr uint64_t GiB = 1ull << 30, MiB = 1ull << 20;

struct Files {
  std::map<std::string, std::string> f;
  os::CgroupMemory of(const std::string& self, os::HostKernelMisc host_kmisc = {}) const {
    return os::cgroup_memory(
        self,
        [this](const std::string& p) {
          const auto it = f.find(p);
          return it == f.end() ? std::string() : it->second;
        },
        host_kmisc);
  }
};

std::string stat_v2(uint64_t active_file, uint64_t inactive_file, uint64_t shmem) {
  return "anon 123\nfile " + std::to_string(active_file + inactive_file + shmem) + "\nshmem " + std::to_string(shmem) +
         "\nactive_file " + std::to_string(active_file) + "\ninactive_file " + std::to_string(inactive_file) + "\n";
}

}  // namespace

int main() {
  {  // No cgroup file at all (macOS, a bare machine's root cgroup): no limit.
    const auto m = Files{}.of("0::/\n");
    check(m.limit == UINT64_MAX && m.available == UINT64_MAX, "no cgroup files: no limit");
  }
  {  // A container (private namespace, the Vast.ai case): 42.5 GiB limit, 10 GiB held, 7 GiB of it page cache.
    Files fs;
    fs.f["/sys/fs/cgroup/memory.max"] = std::to_string(45634027520ull) + "\n";
    fs.f["/sys/fs/cgroup/memory.current"] = std::to_string(10 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/memory.stat"] = stat_v2(GiB, 6 * GiB, 0);
    const auto m = fs.of("0::/\n");
    check(m.limit == 45634027520ull, "v2 namespace root: the limit");
    check(m.available == 45634027520ull - 3 * GiB, "v2: page cache is headroom, the rest held");
  }
  {  // Pinned host memory is shared memory, not file pages: it counts as held.
    Files fs;
    fs.f["/sys/fs/cgroup/memory.max"] = std::to_string(32 * GiB);
    fs.f["/sys/fs/cgroup/memory.current"] = std::to_string(12 * GiB);
    fs.f["/sys/fs/cgroup/memory.stat"] = stat_v2(0, 2 * GiB, 8 * GiB);
    const auto m = fs.of("0::/\n");
    check(m.available == 22 * GiB, "v2: pinned (shmem) held, inactive file pages not");
  }
  {  // "max": no limit at that level; a parent's limit is the tighter one (a systemd slice).
    Files fs;
    fs.f["/sys/fs/cgroup/system.slice/flyx.service/memory.max"] = "max\n";
    fs.f["/sys/fs/cgroup/system.slice/flyx.service/memory.current"] = std::to_string(GiB);
    fs.f["/sys/fs/cgroup/system.slice/memory.max"] = std::to_string(16 * GiB);
    fs.f["/sys/fs/cgroup/system.slice/memory.current"] = std::to_string(15 * GiB);
    fs.f["/sys/fs/cgroup/system.slice/memory.stat"] = stat_v2(0, 512 * MiB, 0);
    const auto m = fs.of("0::/system.slice/flyx.service\n");
    check(m.limit == 16 * GiB && m.available == GiB + 512 * MiB, "v2 nested: the parent's headroom");
  }
  {  // Both levels limited: the least headroom wins, not the least limit.
    Files fs;
    fs.f["/sys/fs/cgroup/a/b/memory.max"] = std::to_string(8 * GiB);
    fs.f["/sys/fs/cgroup/a/b/memory.current"] = std::to_string(GiB);
    fs.f["/sys/fs/cgroup/a/memory.max"] = std::to_string(64 * GiB);
    fs.f["/sys/fs/cgroup/a/memory.current"] = std::to_string(60 * GiB);
    const auto m = fs.of("0::/a/b\n");
    check(m.limit == 8 * GiB && m.available == 4 * GiB, "v2 nested: least headroom and least limit apart");
  }
  {  // memory.high below memory.max (systemd's MemoryHigh=): the kernel throttles past it, so it is the limit; with
     // memory.max "max", memory.high alone; "max" in memory.high: memory.max alone.
    Files fs;
    fs.f["/sys/fs/cgroup/memory.max"] = std::to_string(32 * GiB);
    fs.f["/sys/fs/cgroup/memory.high"] = std::to_string(28 * GiB);
    fs.f["/sys/fs/cgroup/memory.current"] = std::to_string(10 * GiB);
    auto m = fs.of("0::/\n");
    check(m.limit == 28 * GiB && m.available == 18 * GiB, "v2: memory.high under memory.max is the limit");
    fs.f["/sys/fs/cgroup/memory.max"] = "max\n";
    m = fs.of("0::/\n");
    check(m.limit == 28 * GiB && m.available == 18 * GiB, "v2: memory.high alone, memory.max unlimited");
    fs.f["/sys/fs/cgroup/memory.max"] = std::to_string(32 * GiB);
    fs.f["/sys/fs/cgroup/memory.high"] = "max\n";
    m = fs.of("0::/\n");
    check(m.limit == 32 * GiB && m.available == 22 * GiB, "v2: memory.high max, memory.max the limit");
  }
  {  // Held past the limit (pages the kernel has yet to reclaim): no headroom, not a wrapped number.
    Files fs;
    fs.f["/sys/fs/cgroup/memory.max"] = std::to_string(4 * GiB);
    fs.f["/sys/fs/cgroup/memory.current"] = std::to_string(5 * GiB);
    check(fs.of("0::/\n").available == 0, "v2: over the limit leaves 0");
  }
  {  // A container without its own namespace: its cgroup's path is not under the mount, the mount is its cgroup.
    Files fs;
    fs.f["/sys/fs/cgroup/memory.max"] = std::to_string(20 * GiB);
    fs.f["/sys/fs/cgroup/memory.current"] = std::to_string(2 * GiB);
    const auto m = fs.of("0::/docker/abc123\n");
    check(m.limit == 20 * GiB && m.available == 18 * GiB, "v2: the mount point read as the container's own");
  }
  {  // cgroup v1: the memory controller's line, LONG_MAX page-rounded as "no limit", the hierarchical limit.
    Files fs;
    const std::string self = "12:cpu,cpuacct:/docker/x\n11:memory:/docker/x\n0::/\n";
    fs.f["/sys/fs/cgroup/memory/docker/x/memory.limit_in_bytes"] = "9223372036854771712\n";
    fs.f["/sys/fs/cgroup/memory/docker/x/memory.usage_in_bytes"] = std::to_string(3 * GiB);
    fs.f["/sys/fs/cgroup/memory/docker/x/memory.stat"] =
        "cache 1\nhierarchical_memory_limit " + std::to_string(24 * GiB) + "\ntotal_active_file " +
        std::to_string(GiB) + "\ntotal_inactive_file " + std::to_string(GiB) + "\n";
    const auto m = fs.of(self);
    check(m.limit == 24 * GiB && m.available == 23 * GiB, "v1: hierarchical limit, page cache as headroom");
  }
  {  // v1 without any limit: none.
    Files fs;
    fs.f["/sys/fs/cgroup/memory/memory.limit_in_bytes"] = "9223372036854771712\n";
    fs.f["/sys/fs/cgroup/memory/memory.usage_in_bytes"] = std::to_string(GiB);
    const auto m = fs.of("5:memory:/\n");
    check(m.limit == UINT64_MAX && m.available == UINT64_MAX && !m.v2, "v1 unlimited: no limit");
  }
  {  // v2 with kernel-charged pinned memory and swap disabled (Linux >= 7.0 container).
    Files fs;
    fs.f["/sys/fs/cgroup/memory.max"] = std::to_string(30 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/memory.swap.max"] = "0\n";
    fs.f["/sys/fs/cgroup/memory.current"] = std::to_string(24 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/memory.stat"] =
        "anon " + std::to_string(800 * MiB) + "\nshmem " + std::to_string(500 * MiB) + "\nkernel " +
        std::to_string(6 * GiB) + "\nfile_mapped " + std::to_string(17 * GiB) + "\nactive_file " +
        std::to_string(1 * GiB) + "\ninactive_file " + std::to_string(15 * GiB) + "\n";
    const auto m = fs.of("0::/\n");
    check(m.v2 && m.limited(), "v2 kernel-charged container detected");
    check(m.current == 24 * GiB && m.anon == 800 * MiB && m.shmem == 500 * MiB && m.kernel == 6 * GiB &&
              m.file_mapped == 17 * GiB && m.active_file == GiB && m.inactive_file == 15 * GiB,
          "v2 memory.stat fields parsed");
    check(m.held() == 8 * GiB && m.available == 22 * GiB, "v2 held() and available match");
    check(m.swap_limit == 0, "v2 memory.swap.max=0 parsed");
  }
  {  // v2 unlimited: limit and available stay UINT64_MAX, while v2 counters are still readable.
    Files fs;
    fs.f["/sys/fs/cgroup/memory.max"] = "max\n";
    fs.f["/sys/fs/cgroup/memory.swap.max"] = "max\n";
    fs.f["/sys/fs/cgroup/memory.current"] = std::to_string(12 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/memory.stat"] =
        "anon " + std::to_string(2 * GiB) + "\nkernel " + std::to_string(5 * GiB) + "\nactive_file " +
        std::to_string(3 * GiB) + "\ninactive_file " + std::to_string(2 * GiB) + "\n";
    const auto m = fs.of("0::/\n");
    check(m.v2 && !m.limited() && m.limit == UINT64_MAX && m.available == UINT64_MAX,
          "v2 unlimited keeps UINT64_MAX limit/available");
    check(m.kernel == 5 * GiB && m.held() == 7 * GiB && m.swap_limit == UINT64_MAX,
          "v2 unlimited still exposes kernel/held/swap_limit");
  }
  {  // Nested v2: counters come from the level with the least headroom; swap_limit is the tightest;
     // non_file_available is computed per level (never mixing child limit with parent current).
    Files fs;
    fs.f["/sys/fs/cgroup/a/b/memory.max"] = std::to_string(16 * GiB);
    fs.f["/sys/fs/cgroup/a/b/memory.swap.max"] = "max\n";
    fs.f["/sys/fs/cgroup/a/b/memory.current"] = std::to_string(2 * GiB);
    fs.f["/sys/fs/cgroup/a/b/memory.stat"] = "kernel " + std::to_string(1 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/a/memory.max"] = std::to_string(64 * GiB);
    fs.f["/sys/fs/cgroup/a/memory.swap.max"] = "0\n";
    fs.f["/sys/fs/cgroup/a/memory.current"] = std::to_string(60 * GiB);
    fs.f["/sys/fs/cgroup/a/memory.stat"] = "kernel " + std::to_string(12 * GiB) + "\n";
    const auto m = fs.of("0::/a/b\n");
    check(m.v2 && m.limit == 16 * GiB && m.available == 4 * GiB && m.non_file_available == 4 * GiB &&
              m.kernel == 12 * GiB && m.swap_limit == 0,
          "nested v2 picks counters from tightest-headroom cgroup, tightest swap_limit, and per-level non_file_available");
  }
  {  // Nested v2 where anon + shmem + kernel exceeds held at a level: non_file_available reflects the tighter per-level cap.
    Files fs;
    fs.f["/sys/fs/cgroup/a/b/memory.max"] = std::to_string(16 * GiB);
    fs.f["/sys/fs/cgroup/a/b/memory.current"] = std::to_string(6 * GiB);
    fs.f["/sys/fs/cgroup/a/b/memory.stat"] =
        "anon " + std::to_string(4 * GiB) + "\nkernel " + std::to_string(4 * GiB) + "\ninactive_file " +
        std::to_string(2 * GiB) + "\n";  // held=4G (avail=12G), anon+kernel=8G (non_file_avail=8G)
    fs.f["/sys/fs/cgroup/a/memory.max"] = std::to_string(64 * GiB);
    fs.f["/sys/fs/cgroup/a/memory.current"] = std::to_string(54 * GiB);
    fs.f["/sys/fs/cgroup/a/memory.stat"] =
        "anon " + std::to_string(10 * GiB) + "\nkernel " + std::to_string(10 * GiB) + "\ninactive_file " +
        std::to_string(4 * GiB) + "\n";  // held=50G (avail=14G), non_file_avail=14G
    const auto m = fs.of("0::/a/b\n");
    check(m.v2 && m.limit == 16 * GiB && m.available == 12 * GiB && m.non_file_available == 8 * GiB,
          "nested v2 per-level non_file_available tightens when anon+shmem+kernel > held");
  }
  {  // Linux /proc/zoneinfo parser: sum_zones(high - low) * page_size, ignoring per-CPU pagesets' "high:" lines.
    const std::string zi =
        "Node 0, zone      DMA\n"
        "  pages free     3976\n"
        "        boost    0\n"
        "        min      0\n"
        "        low      0\n"
        "        high     0\n"
        "        spanned  4095\n"
        "  pagesets\n"
        "    cpu: 0\n"
        "              count: 0\n"
        "              high:  378\n"
        "              batch: 63\n"
        "Node 0, zone    DMA32\n"
        "  pages free     451234\n"
        "        min      1000\n"
        "        low      2000\n"
        "        high     3000\n"
        "        spanned  1044480\n"
        "  pagesets\n"
        "    cpu: 0\n"
        "              high:  99999\n"
        "Node 0, zone   Normal\n"
        "  pages free     2000000\n"
        "        min      16384\n"
        "        low      32768\n"
        "        high     49152\n"
        "        spanned  8388608\n";
    const uint64_t headroom = os::zoneinfo_watermark_headroom(zi, 4096);
    check(headroom == (1000ull + 16384ull) * 4096ull,
          "zoneinfo_watermark_headroom sums (high - low) * page_size and ignores pagesets high:");
    check(os::zoneinfo_watermark_headroom("", 4096) == 0 && os::zoneinfo_watermark_headroom(zi, 0) == 0,
          "zoneinfo_watermark_headroom handles empty text and 0 page_size");
  }
  {  // v2 slab_reclaimable is reclaimable by cgroup pressure: excluded from held(), available, and non_file_available.
    Files fs;
    fs.f["/sys/fs/cgroup/memory.max"] = std::to_string(32 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/memory.current"] = std::to_string(12 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/memory.stat"] =
        "anon " + std::to_string(6 * GiB) + "\nkernel " + std::to_string(4 * GiB) + "\nslab_reclaimable " +
        std::to_string(1 * GiB) + "\nslab_unreclaimable " + std::to_string(512 * MiB) + "\nactive_file " +
        std::to_string(1 * GiB) + "\ninactive_file " + std::to_string(1 * GiB) + "\n";
    const auto m = fs.of("0::/\n");
    check(m.slab_reclaimable == 1 * GiB && m.held() == 9 * GiB && m.available == 23 * GiB &&
              m.non_file_available == 23 * GiB && m.pinnable_available == 23 * GiB,
          "v2: slab_reclaimable counts as reclaimable in held(), available, non_file_available, and pinnable_available");
  }
  {  // Linux >= 7.0 warm driver-pooled kernel pages (KReclaimable - SReclaimable): cuMemCreate(HOST) reuses them in
     // place without raising memory.current, so pinnable_available includes them while available does NOT (keeping
     // anonymous / pageable allocations safe from cgroup OOM-kill when global MemFree is high).
    Files fs;
    fs.f["/sys/fs/cgroup/memory.max"] = std::to_string(45 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/memory.current"] = std::to_string(39 * GiB + 8 * MiB) + "\n";
    fs.f["/sys/fs/cgroup/memory.stat"] =
        "anon " + std::to_string(20 * GiB) + "\nshmem " + std::to_string(8 * MiB) + "\nkernel " +
        std::to_string(18 * GiB + 512 * MiB) + "\nslab_reclaimable " + std::to_string(64 * MiB) +
        "\nslab_unreclaimable " + std::to_string(64 * MiB) + "\nkernel_stack " + std::to_string(8 * MiB) +
        "\npagetables " + std::to_string(32 * MiB) + "\nactive_file " + std::to_string(256 * MiB) + "\ninactive_file " +
        std::to_string(256 * MiB) + "\n";
    // kernel_misc = 18.5 GiB - (64 + 64 + 8 + 32) MiB = 18 GiB + 344 MiB.
    const uint64_t expected_misc = (18 * GiB + 512 * MiB) - (64 + 64 + 8 + 32) * MiB;
    const uint64_t host_reclaim = 18 * GiB;
    // Host kernel_misc total equals this cgroup's kernel_misc (outside = 0): full 18 GiB belongs to this cgroup.
    const auto m = fs.of("0::/\n", os::HostKernelMisc{host_reclaim, expected_misc});
    // held = (39 GiB + 8 MiB) - 512 MiB (file) - 64 MiB (slab_reclaimable) = 38 GiB + 456 MiB -> avail = 6 GiB + 568 MiB.
    const uint64_t want_avail = 45 * GiB - (39 * GiB + 8 * MiB - 576 * MiB);
    check(m.kernel_reclaimable == host_reclaim && m.available == want_avail &&
              m.pinnable_available == want_avail + host_reclaim,
          "v2: warm driver pool raises pinnable_available without inflating pageable available");
    // Cap at this cgroup's own kernel_misc when host reclaimable >= host total.
    const auto capped = fs.of("0::/\n", os::HostKernelMisc{30 * GiB, expected_misc});
    check(capped.kernel_reclaimable == expected_misc && capped.pinnable_available == want_avail + expected_misc,
          "v2: kernel_reclaimable is capped by this cgroup's own unaccounted kernel bytes");
    // Host-global ZFS ARC / another container's idle pool (18 GiB) while our cgroup's 18 GiB kernel_misc is LIVE
    // (host_total = 18 GiB + expected_misc -> outside = 18 GiB): pigeonhole lower bound = 0 (no false credit!).
    const auto zfs_or_other = fs.of("0::/\n", os::HostKernelMisc{18 * GiB, 18 * GiB + expected_misc});
    check(zfs_or_other.kernel_reclaimable == 0 && zfs_or_other.pinnable_available == want_avail,
          "v2: host-global reclaimable outside this cgroup (ZFS ARC / other container) credits 0 to live kernel_misc");
    // Partial outside kernel_misc (2 GiB outside, 16 GiB host reclaimable -> at least 14 GiB inside this cgroup).
    const auto partial = fs.of("0::/\n", os::HostKernelMisc{16 * GiB, expected_misc + 2 * GiB});
    check(partial.kernel_reclaimable == 14 * GiB && partial.pinnable_available == want_avail + 14 * GiB,
          "v2: pigeonhole lower bound subtracts host-outside kernel_misc (16 - 2 = 14 GiB)");
    // Unknown host total (total == 0): fail-safe to 0 credit rather than trusting host-global reclaimable.
    const auto unknown_total = fs.of("0::/\n", os::HostKernelMisc{18 * GiB, 0});
    check(unknown_total.kernel_reclaimable == 0 && unknown_total.pinnable_available == want_avail,
          "v2: unknown host kernel_misc total (0) fails safe to 0 kernel_reclaimable");
    // Live pinned pages (host reclaimable == 0): kernel_reclaimable is 0, no double counting.
    const auto live = fs.of("0::/\n", os::HostKernelMisc{0, expected_misc});
    check(live.kernel_reclaimable == 0 && live.pinnable_available == want_avail,
          "v2: live pinned kernel pages (reclaimable == 0) add 0 to pinnable_available");
  }
  {  // Nested cgroup v2: pinnable_available is computed per level and picks the tightest ancestor, AND does not credit
     // a sibling cgroup's idle pool to this child's live kernel_misc.
    Files fs;
    fs.f["/sys/fs/cgroup/a/b/memory.max"] = std::to_string(20 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/a/b/memory.current"] = std::to_string(18 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/a/b/memory.stat"] =
        "anon " + std::to_string(6 * GiB) + "\nkernel " + std::to_string(12 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/a/memory.max"] = std::to_string(40 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/a/memory.current"] = std::to_string(36 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/a/memory.stat"] =
        "anon " + std::to_string(24 * GiB) + "\nkernel " + std::to_string(12 * GiB) + "\n";
    // Both levels have kernel_misc = 12 GiB, host total = 12 GiB, reclaimable = 10 GiB: child 2+10=12, parent 4+10=14.
    const auto m = fs.of("0::/a/b\n", os::HostKernelMisc{10 * GiB, 12 * GiB});
    check(m.available == 2 * GiB && m.pinnable_available == 12 * GiB,
          "nested v2: pinnable_available picks tightest ancestor per level");

    // Sibling cgroup holds 12 GiB idle pool while our child holds 12 GiB live kernel (parent sees 24 GiB total):
    // host_total = 24 GiB, host_reclaimable = 12 GiB -> child outside = 12 GiB -> child own_reclaimable = 0!
    fs.f["/sys/fs/cgroup/a/memory.max"] = std::to_string(64 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/a/memory.current"] = std::to_string(48 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/a/memory.stat"] =
        "anon " + std::to_string(24 * GiB) + "\nkernel " + std::to_string(24 * GiB) + "\n";
    const auto sib = fs.of("0::/a/b\n", os::HostKernelMisc{12 * GiB, 24 * GiB});
    check(sib.available == 2 * GiB && sib.kernel_reclaimable == 0 && sib.pinnable_available == 2 * GiB,
          "nested v2: sibling cgroup's 12 GiB idle pool is NOT credited to child's 12 GiB live kernel_misc");
  }
  {  // Linux cgroup v2 `sock` (MEMCG_SOCK) is accounted separately from `kernel` (MEMCG_KMEM) and must NOT be
     // subtracted from kernel_misc.
    Files fs;
    fs.f["/sys/fs/cgroup/memory.max"] = std::to_string(20 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/memory.current"] = std::to_string(16 * GiB) + "\n";
    fs.f["/sys/fs/cgroup/memory.stat"] =
        "anon " + std::to_string(2 * GiB) + "\nkernel " + std::to_string(10 * GiB) + "\nsock " +
        std::to_string(4 * GiB) + "\n";
    const auto m = fs.of("0::/\n", os::HostKernelMisc{10 * GiB, 10 * GiB});
    check(m.kernel_reclaimable == 10 * GiB && m.pinnable_available == 14 * GiB,
          "v2: sock (MEMCG_SOCK) is not subtracted from kernel_misc");
  }
  {  // /proc/meminfo parser for HostKernelMisc: exact reclaimable (KReclaimable - SReclaimable) and residual total.
    const std::string meminfo =
        "MemTotal:       67108864 kB\n"  // 64 GiB
        "MemFree:        10485760 kB\n"  // 10 GiB
        "MemAvailable:   31457280 kB\n"
        "Buffers:          524288 kB\n"  // 0.5 GiB
        "Cached:         12582912 kB\n"  // 12 GiB
        "SwapCached:            0 kB\n"
        "AnonPages:      20971520 kB\n"  // 20 GiB
        "Slab:            1048576 kB\n"  // 1 GiB
        "SReclaimable:     524288 kB\n"  // 0.5 GiB
        "SUnreclaim:       524288 kB\n"
        "KernelStack:       16384 kB\n"  // 16 MiB
        "PageTables:        65536 kB\n"  // 64 MiB
        "SecPageTables:      4096 kB\n"  // 4 MiB
        "Percpu:            32768 kB\n"  // 32 MiB
        "Hugetlb:         1048576 kB\n"  // 1 GiB
        "Zswap:             16384 kB\n"  // 16 MiB
        "KReclaimable:   19398656 kB\n"; // 18.5 GiB -> KReclaimable - SReclaimable = 18 GiB
    const auto hk = os::parse_meminfo_kernel_misc(meminfo);
    const uint64_t accounted = (10 * GiB) + (512 * MiB) + (12 * GiB) + (20 * GiB) + (1 * GiB) + (16 * MiB) +
                               (64 * MiB) + (4 * MiB) + (32 * MiB) + (1 * GiB) + (16 * MiB);
    const uint64_t expected_total = 64 * GiB - accounted;  // 19.5 GiB - 132 MiB
    check(hk.reclaimable == 18 * GiB && hk.total == expected_total,
          "parse_meminfo_kernel_misc computes exact reclaimable (18 GiB) and disjoint residual total");
    // KReclaimable <= SReclaimable -> reclaimable == 0; missing MemTotal -> {0, 0}.
    const auto no_reclaim = os::parse_meminfo_kernel_misc(
        "MemTotal: 1048576 kB\nSReclaimable: 262144 kB\nKReclaimable: 262144 kB\n");
    check(no_reclaim.reclaimable == 0 && no_reclaim.total == 768 * MiB,
          "parse_meminfo_kernel_misc returns 0 reclaimable when KReclaimable == SReclaimable");
    const auto empty = os::parse_meminfo_kernel_misc("");
    check(empty.reclaimable == 0 && empty.total == 0, "parse_meminfo_kernel_misc handles empty input");
    // SwapCached overlaps AnonPages (mapped swapcache pages are counted in NR_ANON_MAPPED too): omitting SwapCached
    // prevents double subtraction from shrinking host.total and falsely crediting external KReclaimable (e.g. ZFS ARC)
    // to this cgroup's live non-reclaimable kernel_misc.
    const std::string swap_meminfo =
        "MemTotal:       33554432 kB\n"  // 32 GiB
        "MemFree:         2097152 kB\n"  //  2 GiB
        "Buffers:         1048576 kB\n"  //  1 GiB
        "Cached:          5242880 kB\n"  //  5 GiB
        "SwapCached:      4194304 kB\n"  //  4 GiB (mapped swapcache; also included in AnonPages)
        "AnonPages:      14680064 kB\n"  // 14 GiB
        "Slab:            2097152 kB\n"  //  2 GiB (1 GiB SReclaimable + 1 GiB SUnreclaim)
        "SReclaimable:    1048576 kB\n"
        "SUnreclaim:      1048576 kB\n"
        "KReclaimable:    5242880 kB\n"; //  5 GiB -> host.reclaimable = 4 GiB (external ZFS ARC)
    const auto hk_swap = os::parse_meminfo_kernel_misc(swap_meminfo);
    // Known = 2 + 1 + 5 + 14 + 2 = 24 GiB (SwapCached NOT subtracted) -> host.total = 8 GiB.
    check(hk_swap.reclaimable == 4 * GiB && hk_swap.total == 8 * GiB,
          "parse_meminfo_kernel_misc omits SwapCached so host.total is not double-subtracted (8 GiB, not 4 GiB)");
    const auto cg_swap = os::cgroup_memory("0::/\n", [&](const std::string& p) -> std::string {
      if (p == "/sys/fs/cgroup/memory.max") return std::to_string(20 * GiB) + "\n";
      if (p == "/sys/fs/cgroup/memory.current") return std::to_string(14 * GiB) + "\n";
      if (p == "/sys/fs/cgroup/memory.stat") {
        // 4 GiB live non-reclaimable kernel_misc in this cgroup; the 4 GiB host.reclaimable is outside (ZFS ARC).
        return "anon " + std::to_string(10 * GiB) + "\nkernel " + std::to_string(4 * GiB) + "\n";
      }
      return {};
    }, hk_swap);
    check(cg_swap.kernel_reclaimable == 0 && cg_swap.pinnable_available == 6 * GiB,
          "SwapCached > 0: external KReclaimable (ZFS ARC) is not credited to this cgroup's live kernel_misc");
  }
  return flyx::test::finish("cgroup_memory_test");
}
