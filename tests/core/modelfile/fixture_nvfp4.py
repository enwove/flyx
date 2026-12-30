# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""NVFP4 writers shared by the tiny model fixtures. Digest checks run without loading torch."""

E2M1 = (0, 0.5, 1, 1.5, 2, 3, 4, 6)


def nvfp4_blocks(a):
    """GGML NVFP4 blocks of a [rows, K] float32 matrix (K % 64 == 0), which gguf.quants decodes but does not write:
    per 16 values an unsigned e4m3 scale of about their largest / 6 (its value as GGML reads it, halved, times the
    table's doubled codes), each value the nearest e2m1 code; in a group the low nibbles hold values 0..7."""
    import gguf
    import numpy as np
    q = gguf.quants.NVFP4
    x = np.ascontiguousarray(a, np.float32).reshape(-1, 4, 16)
    d = q.fp32_to_ue4m3((np.abs(x).max(axis=2) / 6).astype(np.float32)).astype(np.uint8)
    step = q.ue4m3_to_fp32(d).astype(np.float32)[..., None] * 2  # what a code of magnitude 1 is worth
    v = np.where(step > 0, x / np.where(step > 0, step, 1), 0)
    grid = np.array(E2M1, np.float32)
    mag = np.abs(np.abs(v)[..., None] - grid).argmin(axis=-1)
    code = (mag | np.where((v < 0) & (mag > 0), 8, 0)).astype(np.uint8)
    qs = (code[..., :8] | (code[..., 8:] << 4)).astype(np.uint8)
    return np.concatenate([d, qs.reshape(-1, 32)], axis=1).reshape(a.shape[0], -1)


def quantize_nvfp4(w):
    """ModelOpt-style NVFP4: per-tensor scale2 = amax / (6 * 448); per 16 values an e4m3 scale; e2m1 values."""
    import torch
    grid = torch.tensor(E2M1, dtype=torch.float64)
    w = w.to(torch.float64)
    N, K = w.shape
    s2 = w.abs().max().clamp(min=1e-12) / (6.0 * 448.0)
    blocks = w.view(N, K // 16, 16)
    sb = (blocks.abs().amax(-1) / 6.0 / s2).clamp(max=448.0).to(torch.float8_e4m3fn)
    sbv = sb.to(torch.float64).clamp(min=2.0 ** -9)
    x = blocks / (sbv[..., None] * s2)
    idx = (x.abs()[..., None] - grid).abs().argmin(-1)              # nearest magnitude
    code = (idx | ((x < 0) & (idx > 0)).to(torch.long) * 8).view(N, K)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)
    return packed, sb, torch.tensor(float(s2), dtype=torch.float32)
