# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Load a .flyx file into the reference model."""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "convert"))
from flyx_convert.fileformat import Reader  # noqa: E402

from .draft import Draft, draft_config_from_canonical  # noqa: E402
from .dspine import DSpine, dspine_config_from_canonical  # noqa: E402
from .eagle4 import Eagle4, eagle4_config_from_canonical  # noqa: E402
from .mtp import Mtp  # noqa: E402
from .target import Target, TargetConfig  # noqa: E402


READS = ("lora",)  # the parts a file may require (fileformat.py: format 2) that the reference reads


def make_draft(d: dict | None, W: dict, dtype=torch.float64, a16=()):
    """The drafter a file's "draft" config describes (DFlash2, DSpine or EAGLE-4), or None.  a16: the linears whose
    inputs the engine rounds to bf16 (a16_of)."""
    if not d:
        return None
    if d["kind"] == "eagle4":
        return Eagle4(eagle4_config_from_canonical(d), W, dtype, a16)
    if d["kind"] == "dspine":
        return DSpine(dspine_config_from_canonical(d), W, dtype, a16)
    return Draft(draft_config_from_canonical(d), W, dtype, a16)


def a16_of(header: dict, bf16_inputs=True) -> set:
    """The linears whose inputs the engine rounds to bf16: NVFP4 ones, and with bf16_inputs the float ones of K % 32
    == 0 of the target, its drafter and its MTP layer (their bf16 GEMMs; gemm_rows takes other K in float32 at 1..16
    rows).  An output head keeps its inputs (a round's rows of it on three bf16 parts): the target's is no _lin, and
    EAGLE-4's own (draft.head) is left out.  The classes' _lin read the set."""
    def bf16_gemm(n, rec):
        return (n.split(".")[0] in ("target", "draft", "mtp") and n != "draft.head"
                and rec["dtype"] in ("bf16", "f16", "f32") and len(rec["shape"]) == 2 and rec["shape"][1] % 32 == 0)
    return {n for n, rec in header["tensors"].items()
            if rec["dtype"] == "nvfp4" or (bf16_inputs and bf16_gemm(n, rec))}


def load(path: str, dtype=torch.float64, device="cpu", with_mtp=False, bf16_inputs=True):
    """bf16_inputs=False: the float linears' inputs as they are, the drafters' too (the model's own arithmetic,
    transformers')."""
    with Reader(path) as r:
        unread = [p for p in r.requires if p not in READS]
        if unread:
            raise ValueError(f"{path}: requires {unread}, which the reference does not read")
        W = {k: v.to(device) for k, v in r.all_torch().items()}
        h = r.header
    cfg = TargetConfig.from_canonical(h["config"])
    a16 = a16_of(h, bf16_inputs)
    target = Target(cfg, W, dtype, a16, lora_scale=float((h.get("lora") or {}).get("scale", 1.0)))
    draft = make_draft(h.get("draft"), W, dtype, a16)
    if with_mtp:
        return target, draft, (Mtp(cfg, W, dtype, a16) if h.get("mtp") else None), h, None
    return target, draft, h, None
