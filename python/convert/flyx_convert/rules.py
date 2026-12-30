# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""What the converter's parts share about a checkpoint: an attention layer's tensors as the engine names them, a name
mapped by rules, and the check that every tensor the engine reads is there."""
from __future__ import annotations

import re

# An attention layer's tensors as the engine names them.
ATTN_LAYER_KEYS = ("in_norm", "post_norm", "attn.q", "attn.k", "attn.v", "attn.o", "attn.q_norm", "attn.k_norm",
                   "mlp.gate", "mlp.up", "mlp.down")


def map_name(name: str, rules) -> str | None:
    """The engine's name for a checkpoint's `name` by the first rule whose pattern it matches whole, else None."""
    for pat, out in rules:
        m = re.fullmatch(pat, name)
        if m:
            return out.format(*m.groups())
    return None


def check_tensors(kind: str, need: set[str], seen: set[str]) -> None:
    """Every tensor the engine reads of `kind` was written."""
    missing = need - seen
    if missing:
        raise ValueError(f"missing {kind} tensors: {sorted(missing)[:10]}")
