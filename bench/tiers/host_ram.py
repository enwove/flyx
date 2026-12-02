# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The --ram-reserve that leaves flyx R/2 GiB of this machine's RAM: what a machine of R GiB gives it (run_tiers.sh
fit, speed with CARD, verify).

    python3 bench/tiers/host_ram.py R          prints "--ram-reserve GB", or nothing (exit 1) below R/2 GiB available

flyx's room in RAM, for the layers it streams and (--kv-ram auto) the K/V after them, is the available memory less
--ram-reserve (core/plan/host_keep.cpp host_room_for). Available is read as flyx reads it (host_pinnable_available,
core/os/cgroup_memory.cpp): /proc/meminfo's MemAvailable less CmaFree, within the tightest memory.max or memory.high
of this process's cgroup v2 and its ancestors (the cgroup's use less its file pages and reclaimable slab, or its
anonymous, shared and unreclaimable kernel memory where that is more and it has kernel memory), else cgroup v1's
limit_in_bytes less usage without file pages. Not counted: the idle driver pool flyx may reuse for cuMemCreate(HOST)
(Linux 7.0's KReclaimable less SReclaimable), which only gives flyx more.
"""
import os
import sys

GIB = 1 << 30


def read(path):
    try:
        return open(path).read()
    except FileNotFoundError:
        return ""


def number(text):
    """A cgroup file's whole number, or None ("max", absent)."""
    text = text.strip()
    return int(text) if text.isdigit() else None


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
    for line in proc_cgroup.splitlines():
        f = line.split(":", 2)
        if len(f) != 3:
            continue
        if controller == "" and f[0] == "0" and f[1] == "":
            return f[2]
        if controller and controller in f[1].split(","):
            return f[2]
    return None


def available(proc="/proc", cgroup="/sys/fs/cgroup"):
    """Bytes of RAM flyx counts as available for pinned memory."""
    info = {}
    for line in read(os.path.join(proc, "meminfo")).splitlines():
        f = line.split()
        if len(f) >= 2 and f[1].isdigit():
            info[f[0].rstrip(":")] = int(f[1]) * 1024
    machine = max(info.get("MemAvailable", 0) - info.get("CmaFree", 0), 0)
    own = read(os.path.join(proc, "self", "cgroup"))
    limited = None
    unified = cgroup_path(own, "")
    if unified is not None:
        for d in dirs(cgroup, unified):
            used = number(read(os.path.join(d, "memory.current")))
            if used is None:
                continue
            limits = [x for x in (number(read(os.path.join(d, f))) for f in ("memory.max", "memory.high"))
                      if x is not None]
            if not limits:
                continue
            limit = min(limits)
            s = stat(read(os.path.join(d, "memory.stat")))
            held = max(used - s.get("active_file", 0) - s.get("inactive_file", 0) - s.get("slab_reclaimable", 0), 0)
            kernel = s.get("kernel", 0)
            non_file = max(held, s.get("anon", 0) + s.get("shmem", 0) + max(kernel - s.get("slab_reclaimable", 0), 0))
            avail = max(limit - (non_file if kernel > 0 else held), 0)
            limited = avail if limited is None else min(limited, avail)
    if limited is None:
        v1 = cgroup_path(own, "memory")
        if v1 is not None:
            for d in dirs(os.path.join(cgroup, "memory"), v1):
                limit = number(read(os.path.join(d, "memory.limit_in_bytes")))
                used = number(read(os.path.join(d, "memory.usage_in_bytes")))
                if limit is None or used is None:
                    continue
                s = stat(read(os.path.join(d, "memory.stat")))
                if s.get("hierarchical_memory_limit", 0) > 0:
                    limit = min(limit, s["hierarchical_memory_limit"])
                held = max(used - s.get("total_active_file", 0) - s.get("total_inactive_file", 0), 0)
                avail = max(limit - held, 0)
                limited = avail if limited is None else min(limited, avail)
    return machine if limited is None else min(machine, limited)


def ram_reserve(r_gib, proc="/proc", cgroup="/sys/fs/cgroup"):
    """The GB (10^9 bytes, what --ram-reserve takes) to keep free so flyx gets r_gib / 2 GiB, or None."""
    half = r_gib * GIB // 2
    avail = available(proc, cgroup)
    return None if avail < half else (avail - half) / 1e9


def main(argv):
    reserve = ram_reserve(float(argv[0]), *argv[1:3])
    if reserve is None:
        return 1
    print(f"--ram-reserve {reserve:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
