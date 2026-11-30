// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The memory a Linux cgroup (a container's, a systemd unit's) still lets its processes take, read from its files.
// /proc/meminfo is the machine's: in a container it can show far more available memory than the container's own
// limit allows (Vast.ai, an RTX 5070 Ti instance: 53 GB MemAvailable beside a 42.5 GiB memory.max), and a load sized
// by it would be stopped by the kernel's out-of-memory killer instead of a clear refusal.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace flyx::os {

struct CgroupMemory {
  uint64_t limit = UINT64_MAX;      // the tightest limit of the process's cgroup and its parents
  uint64_t available = UINT64_MAX;  // the least headroom among them: limit less what that cgroup holds for good
};

// read(path) returns a file's text, empty when it cannot be read.  proc_self_cgroup: /proc/self/cgroup's text.
// A cgroup's headroom is its limit less what it holds, its page cache's file pages (active and inactive, which
// reclaim gives back before the limit stops anything) not counted.  Pinned host memory is shared memory there (shmem),
// not file pages, so it counts as held.  cgroup v2 (memory.max, memory.current, memory.stat) is read first, then v1
// (memory.limit_in_bytes, memory.usage_in_bytes, memory.stat's total_ fields); a private cgroup namespace shows its
// own cgroup as the root, which is read as well.  No limit anywhere: both UINT64_MAX.
CgroupMemory cgroup_memory(const std::string& proc_self_cgroup,
                           const std::function<std::string(const std::string&)>& read);

}  // namespace flyx::os
