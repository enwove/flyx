# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""bench/tiers/host_ram.py on a /proc and /sys/fs/cgroup made up here: the machine's MemAvailable less the larger of
CmaTotal and CmaFree, the tightest memory.max or memory.high of the process's cgroup v2 and its ancestors (file pages
and reclaimable slab not held; anonymous, shared and unreclaimable kernel memory held where the tightest level has
kernel memory), a limit of 2^62 or more as none (v2 then v1's), cgroup v1's hierarchical limit, byte counts past 32
bits, the --ram-reserve leaving half of a RAM size, and its exit status: 3 where there is not half, 1 where /proc gives
no MemAvailable, 2 for a RAM size that is no positive number (or one past an exbibyte, whose bytes would overflow)
or more arguments than it takes.

    python tests/bench/tiers/host_ram_test.py
"""
from __future__ import annotations

import contextlib
import io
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


def machine(root, avail_gib, cma_total_gib=0, cma_free_gib=0, cgroup="0::/\n"):
    proc, cg = os.path.join(root, "proc"), os.path.join(root, "cg")
    write(os.path.join(proc, "meminfo"), f"MemTotal: {256 * GIB // 1024} kB\nMemAvailable: {avail_gib * GIB // 1024} "
          f"kB\nCmaTotal: {cma_total_gib * GIB // 1024} kB\nCmaFree: {cma_free_gib * GIB // 1024} kB\n")
    write(os.path.join(proc, "self", "cgroup"), cgroup)
    return proc, cg


with tempfile.TemporaryDirectory() as root:
    proc, cg = machine(root, 100, cma_total_gib=8, cma_free_gib=2)
    check(host_ram.available(proc, cg) == 92 * GIB, "no cgroup limit: MemAvailable less the larger of CmaTotal and "
          "CmaFree (8, not CmaFree's 2)", host_ram.available(proc, cg) / GIB)
    proc, cg = machine(root, 100, cma_total_gib=0, cma_free_gib=4)
    check(host_ram.available(proc, cg) == 96 * GIB, "CmaFree where it is the larger (hugetlb CMA, CmaTotal 0)",
          host_ram.available(proc, cg) / GIB)
    check(abs(host_ram.ram_reserve(32, proc, cg) - 80 * GIB / 1e9) < 1e-9, "--ram-reserve leaves R/2 GiB",
          host_ram.ram_reserve(32, proc, cg))
    check(host_ram.ram_reserve(256, proc, cg) is None, "a RAM size of which this machine has not half: none", None)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out):
        code = host_ram.main(["256", proc, cg])
    check(code == host_ram.SHORT == 3 and out.getvalue() == "", "exit 3, nothing printed, where there is not half",
          code)
    with contextlib.redirect_stdout(out):
        code = host_ram.main(["32", proc, cg])
    check(code == 0 and out.getvalue() == "--ram-reserve 85.90\n", "exit 0, --ram-reserve printed", out.getvalue())
    for bad in (["nan"], ["inf"], ["1e308"], [str(host_ram.MAX_GIB + 1)], ["-32"], ["0"], ["x"], [],
                ["32", proc, cg, "extra"]):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = host_ram.main(bad)
        check(code == 2 and "usage" in err.getvalue(), f"a RAM size or arguments refused (exit 2): {bad}", code)
    write(os.path.join(proc, "meminfo"), "MemTotal: 1 kB\n")
    try:
        host_ram.main(["32", proc, cg])
        raised = False
    except OSError:
        raised = True
    check(raised, "no MemAvailable: an error (exit 1), not a machine with too little RAM", raised)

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
    # v2 limits of 2^62 and more are none (a page-rounded LONG_MAX): v1's then
    proc, cg = machine(root, 64, cgroup="0::/svc\n5:memory:/svc\n")
    write(os.path.join(cg, "svc", "memory.current"), f"{GIB}\n")
    write(os.path.join(cg, "svc", "memory.max"), f"{(1 << 63) - 4096}\n")
    write(os.path.join(cg, "memory", "svc", "memory.limit_in_bytes"), f"{20 * GIB}\n")
    write(os.path.join(cg, "memory", "svc", "memory.usage_in_bytes"), f"{2 * GIB}\n")
    check(host_ram.available(proc, cg) == 18 * GIB, "a v2 limit of 2^62 or more is none: v1's limit",
          host_ram.available(proc, cg) / GIB)

with tempfile.TemporaryDirectory() as root:
    proc, cg = machine(root, 64, cgroup="5:memory:/docker/abc\n")
    v1 = os.path.join(cg, "memory", "docker", "abc")
    write(os.path.join(v1, "memory.limit_in_bytes"), f"{(1 << 63) - 4096}\n")  # none here; the hierarchy's below
    write(os.path.join(v1, "memory.usage_in_bytes"), f"{6 * GIB}\n")
    write(os.path.join(v1, "memory.stat"), f"hierarchical_memory_limit {30 * GIB}\ntotal_active_file {GIB}\n"
          f"total_inactive_file {GIB}\n")
    check(host_ram.available(proc, cg) == 26 * GIB, "cgroup v1: the hierarchical limit (under a LONG_MAX one), file "
          "pages not held",
          host_ram.available(proc, cg) / GIB)

sys.exit(finish("host_ram_test"))
