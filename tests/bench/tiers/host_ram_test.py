# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""bench/tiers/host_ram.py on a /proc and /sys/fs/cgroup made up here: the machine's MemAvailable less CmaFree, the
tightest memory.max or memory.high of the process's cgroup v2 and its ancestors (file pages and reclaimable slab not
held; anonymous, shared and unreclaimable kernel memory held where the cgroup has kernel memory), cgroup v1's
hierarchical limit, byte counts past 32 bits, and the --ram-reserve leaving half of a RAM size or none.

    python tests/bench/tiers/host_ram_test.py
"""
from __future__ import annotations

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "bench", "tiers"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))

import host_ram  # noqa: E402
from check import check, finish  # noqa: E402

GIB = 1 << 30


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def machine(root, avail_gib, cma_gib=0, cgroup="0::/\n"):
    proc, cg = os.path.join(root, "proc"), os.path.join(root, "cg")
    write(os.path.join(proc, "meminfo"), f"MemTotal: {256 * GIB // 1024} kB\nMemAvailable: {avail_gib * GIB // 1024} "
          f"kB\nCmaFree: {cma_gib * GIB // 1024} kB\n")
    write(os.path.join(proc, "self", "cgroup"), cgroup)
    return proc, cg


with tempfile.TemporaryDirectory() as root:
    proc, cg = machine(root, 100, cma_gib=4)
    check(host_ram.available(proc, cg) == 96 * GIB, "no cgroup limit: MemAvailable less CmaFree",
          host_ram.available(proc, cg))
    check(abs(host_ram.ram_reserve(32, proc, cg) - 80 * GIB / 1e9) < 1e-9, "--ram-reserve leaves R/2 GiB",
          host_ram.ram_reserve(32, proc, cg))
    check(host_ram.ram_reserve(256, proc, cg) is None, "a RAM size of which this machine has not half: none", None)

with tempfile.TemporaryDirectory() as root:
    # a container's cgroup under a parent with memory.high 24 GiB: 4 GiB used there, 1 GiB of it file pages
    proc, cg = machine(root, 64, cgroup="0::/kube/pod\n")
    write(os.path.join(cg, "kube", "memory.current"), f"{4 * GIB}\n")
    write(os.path.join(cg, "kube", "memory.max"), "max\n")
    write(os.path.join(cg, "kube", "memory.high"), f"{24 * GIB}\n")
    write(os.path.join(cg, "kube", "memory.stat"), f"anon {3 * GIB}\nactive_file {GIB}\ninactive_file 0\n")
    write(os.path.join(cg, "kube", "pod", "memory.current"), f"{2 * GIB}\n")
    write(os.path.join(cg, "kube", "pod", "memory.max"), f"{40 * GIB}\n")
    write(os.path.join(cg, "kube", "pod", "memory.stat"), "anon 0\n")
    write(os.path.join(cg, "memory.current"), f"{10 * GIB}\n")  # the root: no limit files
    check(host_ram.available(proc, cg) == 21 * GIB,
          "cgroup v2: the tightest of the ancestors' memory.max and memory.high, file pages not held",
          host_ram.available(proc, cg) / GIB)
    # with kernel memory: anonymous, shared and unreclaimable kernel memory held, though more than use less files
    write(os.path.join(cg, "kube", "memory.stat"), f"anon {3 * GIB}\nshmem {2 * GIB}\nkernel {GIB}\n"
          f"slab_reclaimable 0\nactive_file {GIB}\ninactive_file 0\n")
    check(host_ram.available(proc, cg) == 18 * GIB, "cgroup v2: shared memory held, though file pages count it",
          host_ram.available(proc, cg) / GIB)
    check(abs(host_ram.ram_reserve(32, proc, cg) - 2 * GIB / 1e9) < 1e-9 and host_ram.ram_reserve(48, proc, cg) is None,
          "--ram-reserve within the cgroup's headroom, past 32 bits (a 32 GiB machine: 2 GiB kept)",
          host_ram.ram_reserve(32, proc, cg))

with tempfile.TemporaryDirectory() as root:
    proc, cg = machine(root, 64, cgroup="5:memory:/docker/abc\n")
    v1 = os.path.join(cg, "memory", "docker", "abc")
    write(os.path.join(v1, "memory.limit_in_bytes"), f"{48 * GIB}\n")
    write(os.path.join(v1, "memory.usage_in_bytes"), f"{6 * GIB}\n")
    write(os.path.join(v1, "memory.stat"), f"hierarchical_memory_limit {30 * GIB}\ntotal_active_file {GIB}\n"
          f"total_inactive_file {GIB}\n")
    check(host_ram.available(proc, cg) == 26 * GIB, "cgroup v1: the hierarchical limit, file pages not held",
          host_ram.available(proc, cg) / GIB)

sys.exit(finish("host_ram_test"))
