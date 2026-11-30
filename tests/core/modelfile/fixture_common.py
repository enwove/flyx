# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""What the fixture scripts share (tiny_gpt_oss.py, tiny_gemma4.py, gemma4_tokenizer.py; make_gguf.py puts this
directory on sys.path): GPT-2's byte tokens, an array's GGML blocks, and a script's stamp: the digest of what its
files are made from, written beside them once they are made.  The script makes them again where the digest differs
(an input changed) or a file is missing."""
from __future__ import annotations

import hashlib
import os
from importlib import metadata
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def byte_tokens():
    """GPT-2's printable stand-ins for the 256 bytes (its bytes_to_unicode)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = dict(zip(bs, cs))
    return [chr(table[b]) for b in range(256)]


def quantized(a, typ):
    """a's rows in GGML blocks of type typ, and the values they decode to (typ None: float32 as it is)."""
    if typ is None:
        return a.astype(np.float32), a.astype(np.float32)
    q = gguf.quants.quantize(np.ascontiguousarray(a, dtype=np.float32), typ)
    return q, gguf.quants.dequantize(q, typ).reshape(a.shape).astype(np.float32)


def inputs_digest(script: Path, packages, files=(), dirs=()) -> str:
    """The script, the files and every file under the directories (none of a __pycache__), each by its path from the
    repository's root and its bytes, and the installed versions of the packages."""
    paths = [Path(script), *map(Path, files)]
    for d in dirs:
        for at, subdirs, names in os.walk(d):
            subdirs[:] = sorted(s for s in subdirs if s != "__pycache__")
            paths += [Path(at) / n for n in sorted(names)]
    h = hashlib.sha256()
    for p in paths:
        h.update(p.resolve().relative_to(ROOT).as_posix().encode() + b"\0")
        h.update(p.read_bytes())
    for pkg in packages:
        h.update(f"{pkg} {metadata.version(pkg)}\0".encode())
    return h.hexdigest()
