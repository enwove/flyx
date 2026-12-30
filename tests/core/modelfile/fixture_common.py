# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Byte tokens and GGML blocks shared by the GGUF test generators."""
from __future__ import annotations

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
