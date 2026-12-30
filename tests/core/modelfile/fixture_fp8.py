# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""FP8 weights in GGUF fixtures whose writer has no native F8_E4M3 support."""
from pathlib import Path
import struct

import numpy as np


F8_E4M3 = 43  # GGML's FP8 E4M3 (ggml.h), which this gguf package does not know: written as I8, then retyped


def e4m3_codes(a):
    """The nearest FP8 E4M3 (OCP's e4m3fn: no infinities, 0x7F the NaN) byte of each value."""
    codes = np.array([c for c in range(256) if c & 0x7F != 0x7F], np.uint8)
    e, m = (codes >> 3) & 0xF, (codes & 7).astype(np.float64)
    mag = np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e.astype(np.float64) - 7))
    values = np.where(codes & 0x80, -mag, mag)
    order = np.argsort(values, kind="stable")
    values, codes = values[order], codes[order]
    x = np.asarray(a, np.float64)
    i = np.clip(np.searchsorted(values, x), 1, len(values) - 1)
    pick = np.where(np.abs(x - values[i - 1]) <= np.abs(values[i] - x), i - 1, i)
    return codes[pick].reshape(a.shape)


def _tensor_infos(data):
    """A GGUF file's tensor infos: each tensor's name, its type field's offset and its data's offset in the file."""
    o = 4 + 4
    nt, nkv = struct.unpack_from("<QQ", data, o)
    o += 16
    def string():
        nonlocal o
        n = struct.unpack_from("<Q", data, o)[0]
        o += 8 + n
        return bytes(data[o - n:o]).decode()
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    alignment = 32
    for _ in range(nkv):
        key = string()
        t = struct.unpack_from("<I", data, o)[0]
        o += 4
        if t == 8:
            string()
        elif t == 9:
            at, n = struct.unpack_from("<IQ", data, o)
            o += 12
            for _ in range(n):
                if at == 8:
                    string()
                else:
                    o += sizes[at]
        else:
            if key == "general.alignment":
                alignment = struct.unpack_from("<I", data, o)[0]
            o += sizes[t]
    infos = []
    for _ in range(nt):
        name = string()
        nd = struct.unpack_from("<I", data, o)[0]
        o += 4 + 8 * nd
        infos.append((name, o, struct.unpack_from("<Q", data, o + 4)[0]))
        o += 12
    start = (o + alignment - 1) // alignment * alignment
    return [(name, type_at, start + offset) for name, type_at, offset in infos]


def _retype(path, names, code):
    """Rewrites the GGML type of the named tensors in a GGUF file's header."""
    data = bytearray(Path(path).read_bytes())
    left = set(names)
    for name, type_at, _ in _tensor_infos(data):
        if name in left:
            struct.pack_into("<I", data, type_at, code)
            left.discard(name)
    assert not left, left
    Path(path).write_bytes(bytes(data))
