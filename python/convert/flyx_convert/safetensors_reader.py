# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The tensors of safetensors files as raw bytes (no dtype conversion).  numpy only."""
from __future__ import annotations

import glob
import json
import os
import struct

import numpy as np

from .fileformat import NUMPY

DTYPES = {"BF16": "bf16", "F16": "f16", "F32": "f32", "F64": "f64", "I32": "i32", "I64": "i64", "U8": "u8",
          "F8_E4M3": "f8e4m3"}


class SafeTensors:
    """The tensors of `files`, each file opened at the first read of one of its own and kept open until close()."""

    def __init__(self, files: list[str]):
        self.files = files
        self.index = {}
        self._handles: dict[str, object] = {}
        for path in files:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            for name, rec in hdr.items():
                if name == "__metadata__":
                    continue
                if rec["dtype"] not in DTYPES:
                    raise ValueError(f"{path}: {name} is {rec['dtype']}, none of {', '.join(DTYPES)}")
                begin, end = rec["data_offsets"]
                self.index[name] = (path, 8 + n + begin, end - begin, DTYPES[rec["dtype"]], rec["shape"])

    @classmethod
    def of_directory(cls, directory: str) -> SafeTensors:
        files = sorted(glob.glob(os.path.join(glob.escape(directory), "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no *.safetensors in {directory}")
        return cls(files)

    def names(self):
        return list(self.index)

    def read(self, name: str):
        path, off, size, dtype, shape = self.index[name]
        f = self._handles.get(path)
        if f is None:
            f = open(path, "rb")
            self._handles[path] = f
        f.seek(off)
        return np.frombuffer(f.read(size), dtype=NUMPY[dtype]).reshape(shape), dtype

    def close(self):
        for f in self._handles.values():
            f.close()
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
