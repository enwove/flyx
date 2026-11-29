# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Compare the tiny GGUF's projected features from a two-image chat against Transformers."""
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from PIL import Image
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel

assets = Path(sys.argv[1])
reader = gguf.GGUFReader(assets / "vision-projector.gguf")
config = Inkling2VisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                             patch_size=2, posemb_grid_size=4, projection_hidden_dim=32, text_hidden_size=64, projector_bias=True)
config._attn_implementation = "eager"
model = Inkling2VisionModel(config).eval()
names = {
    "v.patch_embd.weight": "embeddings.patch_embedding.weight",
    "v.position_embd.weight": "embeddings.position_embedding.weight",
    "v.class_embd": "embeddings.class_embedding",
    "v.class_position_embd.weight": "embeddings.cls_position_embedding",
    "v.blk.0.ls1.weight": "layers.0.lambda_1",
    "v.blk.0.ls2.weight": "layers.0.lambda_2",
    "mm.1.bias": "merger.linear_1.bias",
    "mm.2.bias": "merger.linear_2.bias",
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

# The PNG spans two checkerboard squares on each axis and contains clear, translucent and opaque pixels.
processor = Inkling2ImageProcessor(size={"height": 4, "width": 4})
with Image.open(assets / "vision.ppm") as rgb, Image.open(assets / "vision.png") as rgba:
    assert rgba.mode == "RGBA" and rgba.getchannel("A").getextrema() == (0, 255)
    inputs = processor(images=[rgb, rgba], return_tensors="pt")
assert inputs.image_grid_thw.tolist() == [[1, 1, 2], [1, 3, 3]]
with torch.no_grad():
    expected = model(**inputs).pooler_output
actual = np.fromfile(assets / "vision-features.f32", dtype=np.float32).reshape(11, 64)
np.testing.assert_allclose(actual, expected.numpy(), atol=1e-5, rtol=1e-5)
