# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The backend ABI holds only what the core and the apps use; this test enforces it.

    python tools/check_abi.py [REPO]

* Every callback of `struct flyx_backend_api` (include/flyx/backend_abi.h) is called from core/ or apps/ (tests and
  bench do not count): `->name(` or `.name(`, its pointer taken as a value (assigned, chosen by `?:` or passed on;
  a null test alone is no use), or through one of the header's own inline helpers that calls it and that core/ or
  apps/ call.  A callback nothing calls is dead weight every backend still implements; delete it with the
  ABI bump that removes its last caller.  ALLOWED names the exceptions and says why.
* No version windows (AGENTS.md: only the latest interface): core/, models/, backends/ and apps/ never compare an
  `abi_version` with <, <=, > or >= (flyx_backend_abi_compatible's exact check is the only test of it).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

HEADER = "include/flyx/backend_abi.h"
# Callbacks kept without a caller in core/ or apps/, and why.
ALLOWED = {
    "set_oracle": "the golden and replay tests force a backend's draft through it (tests/, bench/)",
    "logits": "tests and benchmarks read a sequence's raw logits through it (tests/, bench/)",
    "graph_stats": "CUDA tests check graph coverage and memory leases (tests/e2e/), launches read only graph_capture_attempts",
}
CALLER_DIRS = ("core", "apps")
NO_WINDOW_DIRS = ("core", "models", "backends", "apps")
SOURCES = (".h", ".hpp", ".cpp", ".cc", ".cu", ".cuh")
CALLBACK = re.compile(r"\(\s*\*\s*([A-Za-z_]\w*)\s*\)\s*\(")
INLINE = re.compile(r"static\s+inline\b[^{;]*?\b([A-Za-z_]\w*)\s*\([^)]*\)\s*\{", re.S)
WINDOW = re.compile(r"\babi_version\s*(<|>)")


def tracked(root: str) -> list[str]:
    """Files under version control (falls back to a walk outside a git checkout)."""
    try:
        out = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True).stdout
        return [l for l in out.splitlines() if l]
    except (OSError, subprocess.CalledProcessError):
        files = []
        for d, _, fs in os.walk(root):
            files += [os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/") for f in fs]
        return files


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def api_callbacks(header: str) -> list[str]:
    start = header.find("typedef struct flyx_backend_api {")
    end = header.find("} flyx_backend_api;", start)
    if start < 0 or end < 0:
        raise SystemExit(f"check_abi: no struct flyx_backend_api in {HEADER}")
    return CALLBACK.findall(strip_comments(header[start:end]))


def inline_helpers(header: str) -> dict[str, str]:
    """The header's static inline functions: name -> body."""
    text = strip_comments(header)
    helpers = {}
    for m in INLINE.finditer(text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        helpers[m.group(1)] = text[m.end():i]
    return helpers


def called(name: str, text: str) -> bool:
    member = r"(->|\.)\s*" + re.escape(name) + r"\b"
    if re.search(member + r"\s*\(", text):
        return True
    # The pointer as a value: `= api->name;`, `? api->name :`, `f(api->name, ...)`.
    return re.search(r"[=?:(,]\s*\w+\s*" + member + r"\s*[;:,)]", text) is not None


def main(root: str) -> int:
    with open(os.path.join(root, HEADER), encoding="utf-8") as f:
        header = f.read()
    callbacks = api_callbacks(header)
    helpers = inline_helpers(header)
    files = [r for r in tracked(root) if r.endswith(SOURCES) and r != HEADER]
    texts = {}
    for rel in files:
        top = rel.split("/", 1)[0]
        if top not in CALLER_DIRS and top not in NO_WINDOW_DIRS:
            continue
        with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
            texts[rel] = strip_comments(f.read())
    callers = "\n".join(t for rel, t in texts.items() if rel.split("/", 1)[0] in CALLER_DIRS)

    bad = []
    used_helpers = {h for h in helpers if re.search(r"\b" + re.escape(h) + r"\s*\(", callers)}
    for name in callbacks:
        if name in ALLOWED:
            continue
        if called(name, callers) or any(called(name, helpers[h]) for h in used_helpers):
            continue
        bad.append(f"flyx_backend_api::{name}: no caller in core/ or apps/ (delete it, or add it to ALLOWED with why)")
    for name in sorted(set(ALLOWED) - set(callbacks)):
        bad.append(f"ALLOWED names {name}, which flyx_backend_api no longer has")
    for rel, text in sorted(texts.items()):
        if rel.split("/", 1)[0] not in NO_WINDOW_DIRS:
            continue
        for m in WINDOW.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            bad.append(f"{rel}:{line}: an abi_version window (only the exact ABI is taken: flyx_backend_abi_compatible)")
    for b in bad:
        print("FAIL", b)
    print(f"abi: {len(callbacks)} callbacks, " + ("ok" if not bad else f"{len(bad)} problems"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..")))
