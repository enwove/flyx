# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A .flyx file with a V-LoRA (python/convert --lora) against what it was made from.

    python -I tests/python/convert/check_lora_convert.py MODEL.flyx EXPORT_DIR [--vlora VLORA.pt] [--hf HF_DIR]

* The file's target.L{l}.{attn,mlp}.*.lora_{a,b} are EXPORT_DIR's vlora.safetensors' L{l}.*.lora_{a,b}
  (export_vlora.py's), byte for byte, and no other adapter; its header's lora section is vlora.json's (rank, scale,
  layers, source); the file is of format 2, requiring its adapters (which a build of format 1 only refuses).
* --vlora (the checkpoint, read with torch.load(weights_only=True)): the file's adapters are its A and B rounded to
  bf16 (nearest even), byte for byte.
* --hf: the file's target weights (its adapters left out) are the Hugging Face directory's, byte for byte, and its
  config is the one the converter reads from it.

ctest lora_convert runs it on the tiny Llama's V-LoRA file (make_tiny.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python", "convert"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from flyx_convert.convert import canonical_dense_config  # noqa: E402
from flyx_convert.fileformat import Reader  # noqa: E402
from flyx_convert.lora import BLOCK, LINEARS, read_lora_meta  # noqa: E402
from check import check, finish  # noqa: E402


def same_bytes(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8),
                                                                     b.contiguous().view(torch.uint8))


def compare(what, mine, theirs):
    """mine's tensors against theirs, by name: all of theirs, byte for byte, and none besides."""
    same = sum(k in mine and same_bytes(mine[k], v) for k, v in theirs.items())
    extra = sorted(set(mine) - set(theirs))
    dtypes = sorted({str(v.dtype).removeprefix("torch.") for v in theirs.values()})
    check(same == len(theirs) and not extra, f"{what}: {same}/{len(theirs)} tensors byte for byte ({', '.join(dtypes)})"
          + (f"; besides them: {extra[:5]}" if extra else ""))


def hf_llama_weights(model_dir):
    """A Hugging Face Llama directory's weights under the file's target.* names, as stored."""
    from safetensors.torch import load_file
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    names = {"model.embed_tokens.weight": "target.embed", "model.norm.weight": "target.norm",
             "lm_head.weight": "target.lm_head"}
    for layer in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        names[p + "input_layernorm.weight"] = f"target.L{layer}.in_norm"
        names[p + "post_attention_layernorm.weight"] = f"target.L{layer}.post_norm"
        for n in LINEARS:
            names[f"{p}{'self_attn' if BLOCK[n] == 'attn' else 'mlp'}.{n}_proj.weight"] = f"target.L{layer}.{BLOCK[n]}.{n}"
    W = {}
    for name in sorted(x for x in os.listdir(model_dir) if x.endswith(".safetensors")):
        for k, v in load_file(os.path.join(model_dir, name)).items():
            if k not in names:
                raise ValueError(f"{k}: not a Llama weight")
            W[names[k]] = v
    if cfg.get("tie_word_embeddings"):
        W.pop("target.lm_head", None)
    return cfg, W


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("export")
    ap.add_argument("--vlora")
    ap.add_argument("--hf")
    a = ap.parse_args(argv)
    from safetensors.torch import load_file
    r = Reader(a.model)
    h = r.header
    base = os.path.basename(a.model)
    check(r.version == 2 and r.requires == ["lora"],
          f"{base}: format {r.version}, requires {r.requires} (2, ['lora']: its adapters)")
    mine = {n: r.torch(n) for n in h["tensors"] if n.startswith("target.") and ".lora_" in n}
    theirs = {}
    for k, v in load_file(os.path.join(a.export, "vlora.safetensors")).items():
        layer, linear, part = k.split(".")
        theirs[f"target.{layer}.{BLOCK[linear]}.{linear}.{part}"] = v
    compare(f"{base}'s V-LoRA tensors against {a.export}", mine, theirs)
    meta = read_lora_meta(a.export)
    got = {k: h.get("lora", {}).get(k) for k in ("rank", "scale", "layers", "source")}
    want = {k: meta.get(k) for k in ("rank", "scale", "layers", "source")}
    check(got == want, f"header lora section: {json.dumps(got)}" + ("" if got == want else f", vlora.json: {want}"))
    if a.vlora:
        ck = torch.load(a.vlora, map_location="cpu", weights_only=True)
        rounded = {}
        for i, ab in enumerate(ck["lora"]):
            p = f"target.L{i // 7}.{BLOCK[LINEARS[i % 7]]}.{LINEARS[i % 7]}"
            rounded[p + ".lora_a"] = ab["A"].to(torch.bfloat16)
            rounded[p + ".lora_b"] = ab["B"].to(torch.bfloat16)
        compare(f"{base}'s V-LoRA tensors against {os.path.basename(a.vlora)} in bf16", mine, rounded)
    if a.hf:
        hcfg, target = hf_llama_weights(a.hf)
        compare("the file against the Hugging Face directory (the target, its adapters left out)",
                {n: r.torch(n) for n in h["tensors"] if n.startswith("target.") and ".lora_" not in n}, target)
        want_cfg = canonical_dense_config(hcfg)
        check(h["config"] == want_cfg, "config: the Hugging Face directory's" +
              ("" if h["config"] == want_cfg else f"; file {h['config']}, directory {want_cfg}"))
    return finish("check_lora_convert")


if __name__ == "__main__":
    sys.exit(main())
