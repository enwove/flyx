# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The --ram-reserve that leaves flyx R/2 GiB of this machine's RAM: what a machine of R GiB gives it (run_tiers.sh
fit, speed with CARD, verify).

    python3 bench/tiers/host_ram.py R    prints "--ram-reserve GB"; exit 3 where this machine has less than R/2 GiB
                                         available, 1 where its memory could not be read, 2 for an R that is no
                                         positive number

flyx's room in RAM, for the layers it streams and (--kv-ram auto) the K/V after them, is the available memory less
--ram-reserve (core/plan/host_keep.cpp host_room_for). Available is read as flyx reads it for pinned memory
(host_pinnable_available; core/os/os_posix.cpp host_memory, core/os/cgroup_memory.cpp): /proc/meminfo's MemAvailable
less the larger of CmaTotal and CmaFree, within the memory cgroup's room. cgroup v2: of this process's cgroup and its
ancestors with a memory.max or memory.high below 2^62 (none: no limit), the least of the limit less what is held (its
use less file pages and reclaimable slab), or, where the level setting that least has kernel memory, less its
anonymous, shared and unreclaimable kernel memory where that is more. With no v2 limit, cgroup v1's limit_in_bytes
(and hierarchical_memory_limit) less usage without file pages. Not counted: the idle driver pool flyx may reuse for
cuMemCreate(HOST) (Linux 7.0's KReclaimable less SReclaimable) and a cgroup flyx's profile has seen charge pinned memory
to `kernel`, which only change how much more or less than R/2 flyx gets where they apply.
"""
import math
import os
import sys

GIB = 1 << 30
MAX_GIB = 1 << 30  # an exbibyte: the largest RAM size taken
NO_LIMIT = 1 << 62  # cgroup_memory.cpp kNoLimit: v1 reports "no limit" as a page-rounded LONG_MAX
SHORT = 3  # the exit status of a machine with less than R/2 GiB available


def read(path):
    """A file's text, or "" where it does not exist (a cgroup file the kernel does not have); other errors raise."""
    try:
        return open(path).read()
    except FileNotFoundError:
        return ""


def whole(text):
    """A cgroup file's whole number, or None ("max", absent)."""
    text = text.strip()
    return int(text) if text.isdigit() else None


def number(text):
    """A cgroup limit below NO_LIMIT, or None ("max", absent, or no limit)."""
    n = whole(text)
    return n if n is not None and n < NO_LIMIT else None


def stat(text):
    out = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) == 2 and f[1].isdigit():
            out[f[0]] = int(f[1])
    return out


def dirs(mount, path):
    """The cgroup's directory and its parents' up to the mount point, the deepest first."""
    path = path.rstrip("/")
    out = []
    while True:
        out.append(mount + path)
        if not path:
            return out
        path = path[:path.rfind("/")] if "/" in path else ""


def cgroup_path(proc_cgroup, controller):
    """The cgroup of /proc/self/cgroup's line for controller ("": the v2 line, 0::PATH), or None."""
    for line in proc_cgroup.splitlines():
        f = line.split(":", 2)
        if len(f) != 3:
            continue
        if controller == "" and f[0] == "0" and f[1] == "":
            return f[2]
        if controller and controller in f[1].split(","):
            return f[2]
    return None


def cgroup_room(own, cgroup):
    """The memory cgroup's room for pinned memory in bytes, or None where no cgroup limits it."""
    unified = cgroup_path(own, "")
    if unified is not None:
        least = None  # (room, kernel memory) of the level giving the least room
        least_non_file = None
        for d in dirs(cgroup, unified):
            used = whole(read(os.path.join(d, "memory.current")))
            limits = [x for x in (number(read(os.path.join(d, f))) for f in ("memory.max", "memory.high"))
                      if x is not None]
            if used is None or not limits:
                continue
            limit = min(limits)
            s = stat(read(os.path.join(d, "memory.stat")))
            slab = s.get("slab_reclaimable", 0)
            held = max(used - s.get("active_file", 0) - s.get("inactive_file", 0) - slab, 0)
            kernel = s.get("kernel", 0)
            non_file = max(held, s.get("anon", 0) + s.get("shmem", 0) + max(kernel - slab, 0))
            avail = max(limit - held, 0)
            if least is None or avail < least[0]:
                least = (avail, kernel)
            least_non_file = min(x for x in (least_non_file, max(limit - non_file, 0)) if x is not None)
        if least is not None:  # flyx: the non-file room where the tightest level holds kernel memory
            return least_non_file if least[1] > 0 else least[0]
    v1 = cgroup_path(own, "memory")
    room = None
    if v1 is not None:
        for d in dirs(os.path.join(cgroup, "memory"), v1):
            limit = whole(read(os.path.join(d, "memory.limit_in_bytes")))
            used = whole(read(os.path.join(d, "memory.usage_in_bytes")))
            if limit is None or used is None:
                continue
            s = stat(read(os.path.join(d, "memory.stat")))
            if 0 < s.get("hierarchical_memory_limit", 0) < limit:  # a parent's tighter limit, where the kernel gives it
                limit = s["hierarchical_memory_limit"]
            if limit >= NO_LIMIT:
                continue
            held = max(used - s.get("total_active_file", 0) - s.get("total_inactive_file", 0), 0)
            room = max(limit - held, 0) if room is None else min(room, max(limit - held, 0))
    return room


def available(proc="/proc", cgroup="/sys/fs/cgroup"):
    """Bytes of RAM flyx counts as available for pinned memory."""
    info = {}
    for line in read(os.path.join(proc, "meminfo")).splitlines():
        f = line.split()
        if len(f) >= 2 and f[1].isdigit():
            info[f[0].rstrip(":")] = int(f[1]) * 1024
    if "MemAvailable" not in info:
        raise OSError(f"{proc}/meminfo gives no MemAvailable")
    machine = max(info["MemAvailable"] - max(info.get("CmaTotal", 0), info.get("CmaFree", 0)), 0)
    room = cgroup_room(read(os.path.join(proc, "self", "cgroup")), cgroup)
    return machine if room is None else min(machine, room)


def ram_reserve(r_gib, proc="/proc", cgroup="/sys/fs/cgroup"):
    """The GB (10^9 bytes, what --ram-reserve takes) to keep free so flyx gets r_gib / 2 GiB, or None."""
    half = r_gib * GIB // 2
    avail = available(proc, cgroup)
    return None if avail < half else (avail - half) / 1e9


def main(argv):
    """argv: R, then (tests) the /proc and /sys/fs/cgroup to read. A usage error is exit 2."""
    try:
        r_gib = float(argv[0]) if 1 <= len(argv) <= 3 else math.nan
    except ValueError:
        r_gib = math.nan
    if not (0 < r_gib <= MAX_GIB):  # nan fails too; past MAX_GIB its bytes would be no number a machine has
        print(f"usage: host_ram.py R (a RAM size in GiB, a positive number up to {MAX_GIB})", file=sys.stderr)
        return 2
    reserve = ram_reserve(r_gib, *argv[1:3])
    if reserve is None:
        print(f"less than {r_gib / 2:g} GiB of RAM available", file=sys.stderr)
        return SHORT
    print(f"--ram-reserve {reserve:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
