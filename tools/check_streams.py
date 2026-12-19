# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The paged runtime's bulk copies run on one set of streams; this test keeps it so.

    python tools/check_streams.py [REPO]

Every bulk transfer of the paged runtime (backends/cuda/runtime/paged/: loads, binds, prefill pulls, sparse K/V,
checkpoints, phase switches, tail restores, evictions) goes through its TransferEngine, on the three copy streams
CudaTransferBackend owns (kH2DCritical, kH2DBackground, kD2H), so no two copies fight for the copy engine behind the
engine's arbitration (docs/design/architecture.md, "One transfer engine").  A stream created anywhere else in paged/
would be a copy path the engine cannot order or hold back.  So no source there creates a CUDA stream (outside comments
and string literals) but the exceptions in ALLOWED, each with its reason:

* cudaStreamCreate*, cuStreamCreate*, create_stream_flags (the runtime's wrapper), create_side (a SideStream);
* the owning handle CudaStream (backends/cuda/runtime/paged/cuda_handles.h), named anywhere: a CudaStream member or
  local is a stream its owner creates.

An entry of ALLOWED that no longer matches anything is stale and fails too.
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_allocs import code_only, tracked  # noqa: E402  (the same comment and literal stripping)

SCOPE = "backends/cuda/runtime/paged/"
SOURCES = (".h", ".hpp", ".cpp", ".cc", ".cu", ".cuh", ".inc")
CREATORS = re.compile(r"\b(cudaStreamCreate\w*|cuStreamCreate\w*|create_stream_flags|create_side|CudaStream)\b")
# (file, name, a word the line must also hold or None, why).  A line matches the first entry whose file and name are its
# own and whose word it holds.
ALLOWED = [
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


def allowed(rel: str, name: str, line: str) -> int:
    for i, (f, n, word, _) in enumerate(ALLOWED):
        if f == rel and n == name and (word is None or re.search(r"\b" + re.escape(word) + r"\b", line)):
            return i
    return -1


def main(root: str) -> int:
    failures: list[str] = []
    used: set[int] = set()
    for rel in tracked(root):
        if not rel.startswith(SCOPE) or not rel.endswith(SOURCES):
            continue
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
            code = code_only(f.read())
        for line_no, line in enumerate(code.splitlines(), 1):
            for m in CREATORS.finditer(line):
                i = allowed(rel, m.group(1), line)
                if i >= 0:
                    used.add(i)
                    continue
                failures.append(f"{rel}:{line_no}: {m.group(1)} creates a stream outside the transfer engine: issue "
                                f"the copies through TransferLanes (cuda_transfer_backend.h) or the engine")
    for i, (f, n, word, why) in enumerate(ALLOWED):
        if i not in used:
            failures.append(f"{f}: {n}{' (' + word + ')' if word else ''} allowed ({why}) but not found: drop it "
                            f"from ALLOWED")
    for f in failures:
        print(f, file=sys.stderr)
    if failures:
        return 1
    print(f"streams: no stream is created under {SCOPE} but by the {len(ALLOWED)} allowed uses")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
