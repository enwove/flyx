# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Static CUDA runtime hygiene gates for backends/cuda/.

    python tools/check_cuda_runtime.py [REPO]

Enforces four invariants across backends/cuda/ (comments, string literals, and character literals are stripped):

1. Allocators (backends/cuda/): no source names a CUDA allocator (cudaMalloc and kin, cudaHostAlloc, cudaHostRegister,
   cuMemCreate, the driver's cuMemAlloc family) outside ALLOC_ALLOWED (backends/cuda/runtime/cuda_alloc.h,
   backends/cuda/runtime/paged/vmm.h, and backends/cuda/kernels/gemm_blocks_tables.cu).
2. VMM driver APIs (backends/cuda/): cuMemMap, cuMemUnmap, cuMemSetAccess, cuMemAddressReserve, cuMemRelease, and
   cuMemAddressFree are strictly confined to VMM_ALLOWED (backends/cuda/runtime/paged/vmm.h).
3. Stream creation (backends/cuda/runtime/paged/): every bulk transfer in the paged runtime goes through TransferLanes
   (docs/design/architecture.md, "One transfer engine"), so no source under paged/ creates a CUDA stream or names the
   owning handle CudaStream outside STREAM_ALLOWED.
4. Raw free / copy / sync ratchet (backends/cuda/runtime/paged/): cudaFree, cudaFreeHost, cudaMemcpy, cudaMemcpyAsync,
   cudaMemsetAsync, cudaStreamSynchronize, and cudaDeviceSynchronize are locked to exact per-(file, op) counts in
   RAW_PAGED_ALLOWED so no new raw call sites can be added while refactors shrink existing ones.

Every allowlist entry is enforced against staleness: if an allowed file, stream entry, or raw-call count no longer
matches the codebase (including when raw call sites drop below their recorded count), this check exits non-zero so
allowlists shrink automatically.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

CUDA_SCOPE = "backends/cuda/"
PAGED_SCOPE = "backends/cuda/runtime/paged/"
SOURCES = (".h", ".hpp", ".cpp", ".cc", ".cu", ".cuh", ".inc")

# Rule 1: CUDA allocators under backends/cuda/.
ALLOCATORS = (
    "cudaMalloc", "cudaMallocHost", "cudaMallocManaged", "cudaMallocAsync", "cudaMallocFromPoolAsync",
    "cudaMallocPitch", "cudaMalloc3D", "cudaMallocArray", "cudaMalloc3DArray", "cudaMallocMipmappedArray",
    "cudaHostAlloc", "cudaHostRegister",
    "cuMemCreate", "cuMemAlloc", "cuMemAlloc_v2", "cuMemAllocHost", "cuMemAllocHost_v2", "cuMemAllocManaged",
    "cuMemAllocPitch", "cuMemAllocPitch_v2", "cuMemAllocAsync", "cuMemAllocFromPoolAsync", "cuMemHostAlloc",
    "cuMemHostRegister", "cuMemHostRegister_v2",
)
ALLOC_PATTERN = re.compile(r"\b(" + "|".join(sorted(ALLOCATORS, key=len, reverse=True)) + r")\b")
ALLOC_ALLOWED: dict[str, str] = {
    "backends/cuda/runtime/cuda_alloc.h": "the runtime allocators' one door (device memory audited)",
    "backends/cuda/runtime/paged/vmm.h": "the driver's VMM entry points (vmm::Driver::create is cuMemCreate)",
    "backends/cuda/kernels/gemm_blocks_tables.cu":
        "the GEMM kernels' one-time constant tables, uploaded by the kernels' library, which includes no runtime/",
}

# Rule 2: VMM driver APIs under backends/cuda/.
VMM_APIS = (
    "cuMemMap", "cuMemUnmap", "cuMemSetAccess", "cuMemAddressReserve", "cuMemRelease", "cuMemAddressFree",
)
VMM_PATTERN = re.compile(r"\b(" + "|".join(sorted(VMM_APIS, key=len, reverse=True)) + r")\b")
VMM_ALLOWED: dict[str, str] = {
    "backends/cuda/runtime/paged/vmm.h": "the driver's VMM wrapper (vmm::Driver)",
}

# Rule 3: Stream creation under backends/cuda/runtime/paged/.
STREAM_PATTERN = re.compile(r"\b(cudaStreamCreate\w*|cuStreamCreate\w*|create_stream_flags|create_side|CudaStream)\b")
# (file, name, a word the line must also hold or None, why).  A line matches the first entry whose file and name are its
# own and whose word it holds.
STREAM_ALLOWED: list[tuple[str, str, str | None, str]] = [
    ("backends/cuda/runtime/paged/cuda_handles.h", "CudaStream", None,
     "the owning stream handle's definition"),
    ("backends/cuda/runtime/paged/cuda_handles.h", "create_stream_flags", None,
     "CudaStream::create, the one place a CudaStream is made"),
    ("backends/cuda/runtime/paged/cuda_transfer_backend.h", "CudaStream", None,
     "CudaTransferBackend's copy_, tail_ and d2h_: the engine's kH2DCritical, kH2DBackground and kD2H streams"),
    ("backends/cuda/runtime/paged/weight_bind.cpp", "cudaStreamCreateWithFlags", "hist_stream",
     "hist_stream: the expert-hit telemetry's own stream (a counter read back while the pass runs, no bulk copy)"),
    ("backends/cuda/runtime/paged/gather_probe.cpp", "cudaStreamCreateWithFlags", "hist_stream",
     "hist_stream, as in weight_bind.cpp (the probe's pass binds it)"),
    ("backends/cuda/runtime/paged/gather_probe.cpp", "cudaStreamCreateWithFlags", "pst",
     "the load-time gather probe's compute stream: it times the round's grouped MoE kernel before any pass, "
     "synchronized and destroyed before it returns"),
    ("backends/cuda/runtime/paged/gather_probe.cpp", "create_side", "gs",
     "the gather probe's side stream, mirroring the round's gather_side (backends/cuda/runtime/state.cpp): its "
     "device-to-device gathers are what the probe times"),
]

# Rule 4: Raw free / copy / sync ratchet under backends/cuda/runtime/paged/.
RAW_PAGED_OPS = (
    "cudaFree", "cudaFreeHost", "cudaMemcpy", "cudaMemcpyAsync", "cudaMemsetAsync",
    "cudaStreamSynchronize", "cudaDeviceSynchronize",
)
RAW_PAGED_PATTERN = re.compile(r"\b(" + "|".join(sorted(RAW_PAGED_OPS, key=len, reverse=True)) + r")\b")
RAW_PAGED_ALLOWED: dict[tuple[str, str], int] = {
    ("backends/cuda/runtime/paged/bind_kv.cpp", "cudaMemcpyAsync"): 4,
    ("backends/cuda/runtime/paged/bind_kv.cpp", "cudaMemsetAsync"): 7,
    ("backends/cuda/runtime/paged/bind_kv.cpp", "cudaStreamSynchronize"): 3,
    ("backends/cuda/runtime/paged/cuda_transfer_backend.cpp", "cudaMemcpyAsync"): 1,
    ("backends/cuda/runtime/paged/cuda_transfer_backend.cpp", "cudaStreamSynchronize"): 3,
    ("backends/cuda/runtime/paged/decode_dense_ring.cpp", "cudaFree"): 1,
    ("backends/cuda/runtime/paged/gather_probe.cpp", "cudaFree"): 1,
    ("backends/cuda/runtime/paged/gather_probe.cpp", "cudaFreeHost"): 1,
    ("backends/cuda/runtime/paged/gather_probe.cpp", "cudaMemcpyAsync"): 8,
    ("backends/cuda/runtime/paged/gather_probe.cpp", "cudaStreamSynchronize"): 1,
    ("backends/cuda/runtime/paged/host_copy.h", "cudaMemcpyAsync"): 5,
    ("backends/cuda/runtime/paged/host_copy.h", "cudaStreamSynchronize"): 2,
    ("backends/cuda/runtime/paged/host_transfer_engine.cpp", "cudaFreeHost"): 1,
    ("backends/cuda/runtime/paged/host_transfer_engine.cpp", "cudaMemcpyAsync"): 3,
    ("backends/cuda/runtime/paged/host_transfer_engine.cpp", "cudaStreamSynchronize"): 3,
    ("backends/cuda/runtime/paged/paged_runtime.cpp", "cudaMemcpyAsync"): 2,
    ("backends/cuda/runtime/paged/paged_runtime.cpp", "cudaStreamSynchronize"): 5,
    ("backends/cuda/runtime/paged/paged_weights_state.cpp", "cudaFree"): 1,
    ("backends/cuda/runtime/paged/paged_weights_state.cpp", "cudaMemcpyAsync"): 2,
    ("backends/cuda/runtime/paged/paged_weights_state.h", "cudaDeviceSynchronize"): 1,
    ("backends/cuda/runtime/paged/paged_weights_state.h", "cudaFree"): 6,
    ("backends/cuda/runtime/paged/paged_weights_state.h", "cudaFreeHost"): 3,
    ("backends/cuda/runtime/paged/paged_weights_state.h", "cudaStreamSynchronize"): 1,
    ("backends/cuda/runtime/paged/pass_hooks.cpp", "cudaMemsetAsync"): 2,
    ("backends/cuda/runtime/paged/pass_hooks.cpp", "cudaStreamSynchronize"): 2,
    ("backends/cuda/runtime/paged/phase_switch.cpp", "cudaMemcpyAsync"): 10,
    ("backends/cuda/runtime/paged/pool_buf.h", "cudaMemsetAsync"): 1,
    ("backends/cuda/runtime/paged/sparse_kv_fetcher.cpp", "cudaFree"): 4,
    ("backends/cuda/runtime/paged/sparse_kv_fetcher.cpp", "cudaFreeHost"): 2,
    ("backends/cuda/runtime/paged/sparse_kv_fetcher.cpp", "cudaMemcpy"): 1,
    ("backends/cuda/runtime/paged/sparse_kv_fetcher.cpp", "cudaMemcpyAsync"): 2,
    ("backends/cuda/runtime/paged/sparse_kv_fetcher.cpp", "cudaStreamSynchronize"): 4,
    ("backends/cuda/runtime/paged/step_executor.cpp", "cudaMemcpyAsync"): 3,
    ("backends/cuda/runtime/paged/step_executor.cpp", "cudaStreamSynchronize"): 11,
    ("backends/cuda/runtime/paged/weight_bind.cpp", "cudaFreeHost"): 1,
    ("backends/cuda/runtime/paged/weight_bind.cpp", "cudaMemcpyAsync"): 9,
    ("backends/cuda/runtime/paged/weight_bind.cpp", "cudaStreamSynchronize"): 2,
    ("backends/cuda/runtime/paged/weight_pack.cpp", "cudaMemcpyAsync"): 4,
    ("backends/cuda/runtime/paged/weight_pack.cpp", "cudaMemsetAsync"): 4,
    ("backends/cuda/runtime/paged/weight_profile.cpp", "cudaDeviceSynchronize"): 1,
    ("backends/cuda/runtime/paged/weight_profile.cpp", "cudaFreeHost"): 1,
    ("backends/cuda/runtime/paged/weight_profile.cpp", "cudaMemcpyAsync"): 1,
    ("backends/cuda/runtime/paged/weight_profile.cpp", "cudaStreamSynchronize"): 2,
}


def tracked(root: str) -> list[str]:
    """Files under version control and new ones not ignored (falls back to a walk outside a git checkout)."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", CUDA_SCOPE],
                             cwd=root, capture_output=True, text=True, check=True).stdout
        return sorted({line for line in out.splitlines() if line and os.path.isfile(os.path.join(root, line))})
    except (OSError, subprocess.CalledProcessError):
        files = []
        for d, _, fs in os.walk(os.path.join(root, CUDA_SCOPE)):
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


def _match_stream_allowed(rel: str, name: str, line: str) -> int:
    for i, (f, n, word, _) in enumerate(STREAM_ALLOWED):
        if f == rel and n == name and (word is None or re.search(r"\b" + re.escape(word) + r"\b", line)):
            return i
    return -1


def check(root: str) -> list[str]:
    failures: list[str] = []
    alloc_named: set[str] = set()
    vmm_named: set[str] = set()
    stream_used: set[int] = set()
    raw_hits: dict[tuple[str, str], list[int]] = {}

    for rel in tracked(root):
        if not rel.startswith(CUDA_SCOPE) or not rel.endswith(SOURCES):
            continue
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
            code = code_only(f.read())
        in_paged = rel.startswith(PAGED_SCOPE)
        for line_no, line in enumerate(code.splitlines(), 1):
            for m in ALLOC_PATTERN.finditer(line):
                if rel in ALLOC_ALLOWED:
                    alloc_named.add(rel)
                else:
                    failures.append(f"[alloc] {rel}:{line_no}: {m.group(1)} outside the allocators: use "
                                    f"backends/cuda/runtime/cuda_alloc.h or a pool (paged/vmm.h)")
            for m in VMM_PATTERN.finditer(line):
                if rel in VMM_ALLOWED:
                    vmm_named.add(rel)
                else:
                    failures.append(f"[vmm] {rel}:{line_no}: {m.group(1)} outside vmm.h: use "
                                    f"backends/cuda/runtime/paged/vmm.h")
            if in_paged:
                for m in STREAM_PATTERN.finditer(line):
                    idx = _match_stream_allowed(rel, m.group(1), line)
                    if idx >= 0:
                        stream_used.add(idx)
                    else:
                        failures.append(f"[streams] {rel}:{line_no}: {m.group(1)} creates a stream outside the "
                                        f"transfer engine: issue copies through TransferLanes "
                                        f"(cuda_transfer_backend.h) or the engine")
                for m in RAW_PAGED_PATTERN.finditer(line):
                    raw_hits.setdefault((rel, m.group(1)), []).append(line_no)

    for rel, why in ALLOC_ALLOWED.items():
        if rel not in alloc_named:
            failures.append(f"[alloc] {rel}: allowed ({why}) but names no allocator: drop it from ALLOC_ALLOWED")
    for rel, why in VMM_ALLOWED.items():
        if rel not in vmm_named:
            failures.append(f"[vmm] {rel}: allowed ({why}) but names no VMM API: drop it from VMM_ALLOWED")
    for i, (f, n, word, why) in enumerate(STREAM_ALLOWED):
        if i not in stream_used:
            failures.append(f"[streams] {f}: {n}{' (' + word + ')' if word else ''} allowed ({why}) but not found: "
                            f"drop it from STREAM_ALLOWED")

    for (rel, op), lines in sorted(raw_hits.items()):
        allowed = RAW_PAGED_ALLOWED.get((rel, op))
        if allowed is None:
            for ln in lines:
                failures.append(f"[raw_paged] {rel}:{ln}: raw {op} is not allowlisted under {PAGED_SCOPE}")
        elif len(lines) > allowed:
            line_list = ", ".join(str(ln) for ln in lines)
            failures.append(f"[raw_paged] {rel}: {op} found {len(lines)} times (allowed {allowed}; lines {line_list}): "
                            f"do not add raw CUDA calls under {PAGED_SCOPE}")
    for (rel, op), allowed in sorted(RAW_PAGED_ALLOWED.items()):
        found = len(raw_hits.get((rel, op), ()))
        if found < allowed:
            failures.append(f"[raw_paged] {rel}: {op} allowed {allowed} but found {found}: "
                            f"tighten or drop it from RAW_PAGED_ALLOWED")

    return failures


def main(root: str) -> int:
    failures = check(root)
    for f in failures:
        print(f, file=sys.stderr)
    if failures:
        return 1
    total_raw = sum(RAW_PAGED_ALLOWED.values())
    print(f"cuda_runtime: ok (alloc={len(ALLOC_ALLOWED)} files, vmm={len(VMM_ALLOWED)} file, "
          f"streams={len(STREAM_ALLOWED)} entries, raw_paged={total_raw} calls across {len(RAW_PAGED_ALLOWED)} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
