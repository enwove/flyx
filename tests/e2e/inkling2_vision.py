# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Compare the tiny GGUF's projected features from a two-image chat against Transformers."""
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel

assets = Path(sys.argv[1])
reader = gguf.GGUFReader(assets / "vision-projector.gguf")
config = Inkling2VisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                             patch_size=2, posemb_grid_size=4, projection_hidden_dim=32, text_hidden_size=64)
config._attn_implementation = "eager"
model = Inkling2VisionModel(config).eval()
names = {
    "v.patch_embd.weight": "embeddings.patch_embedding.weight",
    "v.position_embd.weight": "embeddings.position_embedding.weight",
    "v.class_embd": "embeddings.class_embedding",
    "v.class_position_embd.weight": "embeddings.cls_position_embedding",
    "v.blk.0.ls1.weight": "layers.0.lambda_1",
    "v.blk.0.ls2.weight": "layers.0.lambda_2",
    "mm.1.weight": "merger.linear_1.weight",
    "mm.2.weight": "merger.linear_2.weight",
}
for src, dst in [("v.pre_ln", "pre_layernorm"), ("v.blk.0.ln1", "layers.0.layernorm_before"),
                 ("v.blk.0.ln2", "layers.0.layernorm_after"), ("v.blk.0.ffn_up", "layers.0.mlp.fc1"),
                 ("v.blk.0.ffn_down", "layers.0.mlp.fc2")]:
    for suffix in ["weight", "bias"]:
        names[f"{src}.{suffix}"] = f"{dst}.{suffix}"
for projection in ["q", "k", "v", "out"]:
    for suffix in ["weight", "bias"]:
        names[f"v.blk.0.attn_{projection}.{suffix}"] = f"layers.0.self_attn.{projection}_proj.{suffix}"
state = {}
for tensor in reader.tensors:
    value = torch.from_numpy(gguf.quants.dequantize(tensor.data, tensor.tensor_type).copy())
    if tensor.name == "v.patch_embd.weight":
        value = value.permute(0, 2, 3, 1).flatten(1)
    state[names[tensor.name]] = value
model.load_state_dict(state, strict=True)

# The two 7x3 RGB fixtures in inkling2_test, bottom/right padded with -1 before normalization.
pixels = torch.full((2, 4, 8, 3), -1.0)
for image, red in enumerate([0, 250]):
    pixels[image, :3, :7, 0] = red
    pixels[image, :3, :7, 1] = torch.arange(21).reshape(3, 7) * 11
    pixels[image, :3, :7, 2] = 17
tiles = ((pixels - 127.5) / 127.5).reshape(2, 4, 2, 4, 3).transpose(1, 2).reshape(4, 4, 4, 3)
with torch.no_grad():
    expected = model(tiles, torch.tensor([[1, 1, 2], [1, 1, 2]])).pooler_output
actual = np.fromfile(assets / "vision-features.f32", dtype=np.float32).reshape(4, 64)
np.testing.assert_allclose(actual, expected.numpy(), atol=1e-5, rtol=1e-5)
