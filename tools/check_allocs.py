# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The CUDA backend allocates through one door; this test enforces it.

    python tools/check_allocs.py [REPO]

No source under backends/cuda/ names a CUDA allocator (cudaMalloc and its kin, cudaHostAlloc, cudaHostRegister,
cuMemCreate, the driver's cuMemAlloc family) outside comments and string literals, but the few files that implement
the allocators: backends/cuda/runtime/cuda_alloc.h (cuda_alloc_device, cuda_alloc_pinned, cuda_register_host: the
runtime's calls, device memory audited) and backends/cuda/runtime/paged/vmm.h (vmm::Driver, the driver's entry points
every mapped range is made through).  Everywhere else an allocation goes through those or through the pools built on
them, so it has one place to be audited and one name its error carries.  ALLOWED names each exception and why; an
entry that no longer names an allocator is stale and fails too.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

SCOPE = "backends/cuda/"
SOURCES = (".h", ".hpp", ".cpp", ".cc", ".cu", ".cuh", ".inc")
# The allocators: any mention outside comments and strings (a call, its address taken, decltype of it).
ALLOCATORS = (
    "cudaMalloc", "cudaMallocHost", "cudaMallocManaged", "cudaMallocAsync", "cudaMallocFromPoolAsync",
    "cudaMallocPitch", "cudaMalloc3D", "cudaMallocArray", "cudaMalloc3DArray", "cudaMallocMipmappedArray",
    "cudaHostAlloc", "cudaHostRegister",
    "cuMemCreate", "cuMemAlloc", "cuMemAlloc_v2", "cuMemAllocHost", "cuMemAllocHost_v2", "cuMemAllocManaged",
    "cuMemAllocPitch", "cuMemAllocPitch_v2", "cuMemAllocAsync", "cuMemAllocFromPoolAsync", "cuMemHostAlloc",
    "cuMemHostRegister", "cuMemHostRegister_v2",
)
PATTERN = re.compile(r"\b(" + "|".join(sorted(ALLOCATORS, key=len, reverse=True)) + r")\b")
# Files that implement an allocator, and why each may name one.
ALLOWED = {
    "backends/cuda/runtime/cuda_alloc.h": "the runtime allocators' one door (device memory audited)",
    "backends/cuda/runtime/paged/vmm.h": "the driver's VMM entry points (vmm::Driver::create is cuMemCreate)",
    "backends/cuda/kernels/gemm_blocks_tables.cu":
        "the GEMM kernels' one-time constant tables, uploaded by the kernels' library, which includes no runtime/",
}


def tracked(root: str) -> list[str]:
    """Files under version control and new ones not ignored (falls back to a walk outside a git checkout)."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", SCOPE],
                             cwd=root, capture_output=True, text=True, check=True).stdout
        return sorted({l for l in out.splitlines() if l and os.path.isfile(os.path.join(root, l))})
    except (OSError, subprocess.CalledProcessError):
        files = []
        for d, _, fs in os.walk(os.path.join(root, SCOPE)):
            files += [os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/") for f in fs]
        return sorted(files)


def code_only(text: str) -> str:
    """The text with comments, string literals and character literals blanked (newlines kept, for line numbers)."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("\n" * text.count("\n", i, j))
            i = j
        elif c == "R" and i + 1 < n and text[i + 1] == '"' and (i == 0 or not (text[i - 1].isalnum() or
                                                                              text[i - 1] == "_")):
            open_paren = text.find("(", i + 2)
            delim = text[i + 2:open_paren] if open_paren >= 0 else ""
            j = text.find(")" + delim + '"', open_paren + 1) if open_paren >= 0 else -1
            j = n if j < 0 else j + len(delim) + 2
            out.append('""' + "\n" * text.count("\n", i, j))
            i = j
        elif c == "'" and i > 0 and text[i - 1].isdigit():  # a digit separator (5'000'000), not a literal
            out.append(c)
            i += 1
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(c + c)
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def main(root: str) -> int:
    failures: list[str] = []
    named: set[str] = set()
    for rel in tracked(root):
        if not rel.startswith(SCOPE) or not rel.endswith(SOURCES):
            continue
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
            code = code_only(f.read())
        for line_no, line in enumerate(code.splitlines(), 1):
            for m in PATTERN.finditer(line):
                if rel in ALLOWED:
                    named.add(rel)
                    continue
                failures.append(f"{rel}:{line_no}: {m.group(1)} outside the allocators: use "
                                f"backends/cuda/runtime/cuda_alloc.h or a pool (paged/vmm.h)")
    for rel, why in ALLOWED.items():
        if rel not in named:
            failures.append(f"{rel}: allowed ({why}) but names no allocator: drop it from ALLOWED")
    for f in failures:
        print(f, file=sys.stderr)
    if failures:
        return 1
    print(f"allocs: every CUDA allocator under {SCOPE} is named only in {len(ALLOWED)} allowed files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
