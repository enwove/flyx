# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""kld --save's file (bench/quality/kld.cpp), read.  Little-endian: 'FLYXKLD1', int32 vocab, texts and tokens a text,
every text's tokens, then text after text a float32 log-probability row over the vocabulary a compared position (the
distribution after the position's token).  Standard library and numpy only."""
from __future__ import annotations

from pathlib import Path

import numpy as np

MAGIC = b"FLYXKLD1"


def read_kld_save(path) -> tuple[np.ndarray, np.ndarray]:
    """(tokens [texts, tokens a text], log-probabilities [texts, positions, vocab]) of a kld --save file; ValueError
    where the file is not one."""
    raw = Path(path).read_bytes()
    if raw[:8] != MAGIC or len(raw) < 20:
        raise ValueError(f"{path} is not a kld --save file")
    vocab, texts, length = (int(x) for x in np.frombuffer(raw, dtype="<i4", count=3, offset=8))
    rows_at = 20 + 4 * texts * length
    if vocab < 1 or texts < 1 or length < 1 or len(raw) < rows_at or (len(raw) - rows_at) % (4 * vocab * texts):
        raise ValueError(f"{path}: {len(raw)} bytes are no kld --save file of {texts} texts of {length} tokens over "
                         f"{vocab}")
    tokens = np.frombuffer(raw, dtype="<i4", count=texts * length, offset=20).reshape(texts, length)
    rows = np.frombuffer(raw, dtype="<f4", offset=rows_at).reshape(texts, -1, vocab)
    return tokens, rows
