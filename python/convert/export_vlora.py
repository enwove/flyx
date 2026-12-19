# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A V-LoRA (a target's own adapters, PyTorch .pt) -> the directory flyx_convert --lora reads.

    python -I python/convert/export_vlora.py --vlora lora_g_b2h.pt -o minicpm5-vlora/ [--vlora-scale 1]

The checkpoint holds {'lora': per layer q, k, v, o, gate, up, down, each {'A' [rank, in], 'B' [out, rank]},
'cfg': {'r': rank, ...}}: adapters the target runs unmerged on every row, y = W x + scale B (A x).  Writes
vlora.safetensors and vlora.json (python/convert/flyx_convert/lora.py says what each holds), its adapters in bf16
(rounded to nearest even), its scale 1 unless --vlora-scale gives another, the checkpoint's sha256.  Checkpoints are
read with torch.load(weights_only=True), never unpickling code; this script needs torch, flyx_convert does not.
Refused: a V-LoRA of partial layers, ranks apart, adapters that do not fit one layer's linears, or a cfg that names a
scale of its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flyx_convert.lora import LINEARS  # noqa: E402

# Keys a LoRA's cfg would hold a scale under (PEFT's lora_alpha, others' alpha or scale): the checkpoints this reads
# multiply by none.
LORA_SCALE_KEYS = ("alpha", "lora_alpha", "scale", "scaling")


def check_vlora(ck: dict) -> tuple[int, int]:
    """A V-LoRA checkpoint ({'lora': per layer q, k, v, o, gate, up, down, each {'A' [rank, in], 'B' [out, rank]},
    'cfg': {'r': rank, ...}}) -> (layers, rank).  Refused: adapters that are not whole layers of 7, of ranks apart (or
    not its cfg's), that do not fit one layer's linears (q, k, v, gate, up read the hidden size, o reads q's outputs
    and down gate's and up's, o and down write the hidden size), or a cfg that names a scale of its own (give
    --vlora-scale instead)."""
    lora = ck.get("lora")
    if not isinstance(lora, (list, tuple)) or not lora or len(lora) % len(LINEARS):
        raise ValueError(f"a V-LoRA of {len(lora) if isinstance(lora, (list, tuple)) else 'no'} adapters "
                         f"({len(LINEARS)} a layer: {', '.join(LINEARS)})")
    cfg = ck.get("cfg") or {}
    named = [k for k in LORA_SCALE_KEYS if k in cfg]
    if named:
        raise ValueError(f"a V-LoRA whose cfg names {named}: its LoRA has no scale (give --vlora-scale for "
                         "another's)")
    rank = int(cfg["r"]) if "r" in cfg else int(lora[0]["A"].shape[0])
    for i, ab in enumerate(lora):
        if set(ab) != {"A", "B"}:
            raise ValueError(f"V-LoRA adapter {i}: tensors {sorted(ab)}, not A and B")
        A, B = ab["A"], ab["B"]
        if len(A.shape) != 2 or len(B.shape) != 2 or A.shape[0] != rank or B.shape[1] != rank:
            raise ValueError(f"V-LoRA adapter {i} ({LINEARS[i % 7]} of layer {i // 7}): A {list(A.shape)}, B "
                             f"{list(B.shape)}: not of rank {rank}")
    for layer in range(len(lora) // 7):
        q, k, v, o, g, u, d = lora[7 * layer:7 * layer + 7]
        H = q["A"].shape[1]
        fits = (all(x["A"].shape[1] == H for x in (k, v, g, u)) and k["B"].shape[0] == v["B"].shape[0] and
                o["A"].shape[1] == q["B"].shape[0] and o["B"].shape[0] == H and
                g["B"].shape[0] == u["B"].shape[0] == d["A"].shape[1] and d["B"].shape[0] == H)
        if not fits:
            raise ValueError(f"V-LoRA layer {layer}: adapters that do not fit one layer's linears")
    return len(lora) // 7, rank


def export_vlora(ck: dict, out: str, source: dict | None = None, scale: float = 1.0) -> dict:
    """A V-LoRA as loaded -> out/vlora.safetensors (bf16, nearest even) and out/vlora.json; returns vlora.json's
    contents."""
    import torch
    from safetensors.torch import save_file

    layers, rank = check_vlora(ck)
    if not math.isfinite(scale) or scale == 0.0:
        raise ValueError(f"V-LoRA scale {scale}: a finite number other than 0")
    t = {}
    for i, ab in enumerate(ck["lora"]):
        n = f"L{i // 7}.{LINEARS[i % 7]}"
        t[n + ".lora_a"] = ab["A"].detach().to(torch.bfloat16).contiguous()
        t[n + ".lora_b"] = ab["B"].detach().to(torch.bfloat16).contiguous()
    src = dict(source or {})
    if "step" in ck:
        src["step"] = int(ck["step"])
    if "name" in (ck.get("cfg") or {}):
        src["name"] = ck["cfg"]["name"]
    meta = {"kind": "lora", "layers": layers, "rank": rank, "scale": float(scale), "source": src}
    os.makedirs(out, exist_ok=True)
    save_file(t, os.path.join(out, "vlora.safetensors"))
    with open(os.path.join(out, "vlora.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vlora", required=True, help="V-LoRA checkpoint ({'lora', 'cfg'}): the target's own adapters")
    ap.add_argument("--vlora-scale", type=float, default=1.0,
                    help="what the V-LoRA's product is multiplied by (default %(default)s)")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    import torch
    ck = torch.load(a.vlora, map_location="cpu", weights_only=True)
    v = export_vlora(ck, a.out, {"vlora": os.path.basename(a.vlora), "sha256": file_sha256(a.vlora)}, a.vlora_scale)
    print(f"wrote {a.out}: a V-LoRA of {v['layers']} layers, rank {v['rank']}, scale {v['scale']} "
          f"(sha256 {v['source']['sha256'][:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
