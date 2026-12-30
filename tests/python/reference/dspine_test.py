# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The reference's candidate cutoff on the tiny DSpine drafter: ties take the lowest ids."""
import sys
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "python" / "reference"))
from flyx_ref.load import load  # noqa: E402


def main(assets):
    _, draft, _, _ = load(assets / "tiny_dspine.flyx")
    draft.head = torch.zeros_like(draft.head)  # every score ties, including the first excluded candidate
    ids, debug = draft.block(draft.new_state(), 5)
    expected = torch.arange(draft.cfg.topk).expand(draft.block_drafts, -1)
    assert torch.equal(debug["cand"], expected) and ids == [0] * draft.block_drafts


if __name__ == "__main__":
    main(Path(sys.argv[1]))
