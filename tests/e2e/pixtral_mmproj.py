# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A Pixtral tower of NemoChonk's kind (Mistral 3's) for the tests that need one: random weights, the mmproj GGUF
llama.cpp's converter writes of them, and what transformers' PixtralVisionModel and Mistral3MultiModalProjector give
on them in float64.

pixtral_oracle.py holds flyx's tower to transformers' with it; make_nemochonk.py writes its tiny models' mmproj files
and their images' embeddings with it.  torch and transformers are imported by transformers_tower alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import gguf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core" / "modelfile"))
from fixture_common import quantized  # noqa: E402

MEAN = (0.48145466, 0.4578275, 0.40821073)  # the CLIP values NemoChonk's files carry
STD = (0.26862954, 0.26130258, 0.27577711)
IMG, IMG_BREAK, IMG_END = 10, 12, 13  # Tekken's ids of the tokens an image is written with


@dataclass(frozen=True)
class Tower:
    """The dimensions of a tower with a 2 x 2 patch merger: `out` the text model's width, `max_image` the longest edge
    an image keeps."""
    patch: int
    hidden: int
    heads: int
    inter: int
    layers: int
    max_image: int
    out: int

    @property
    def tile(self) -> int:
        """The pixels a side of a merged token."""
        return 2 * self.patch


def bf16_values(a):
    """float32 values rounded to the nearest bf16 (ties to even, gguf's BF16 encoder), still float32."""
    return quantized(a, gguf.GGMLQuantizationType.BF16)[1]


def normal(rng, shape, scale, mean=0.0):
    return (rng.standard_normal(shape) * scale + mean).astype(np.float32)


def weights(t: Tower, rng):
    """Transformers' tensors by their names: the linears bf16 values, the merger's too, the rest float32."""
    H, P = t.hidden, t.patch
    w = {"vision.patch_conv.weight": normal(rng, (H, 3, P, P), 0.1), "vision.ln_pre.weight": normal(rng, H, 0.05, 1.0)}
    for layer in range(t.layers):
        p = f"vision.transformer.layers.{layer}."
        for proj, scale in (("q", 0.25), ("k", 0.25), ("v", 0.08), ("o", 0.08)):  # q and k: attention by position
            w[p + f"attention.{proj}_proj.weight"] = bf16_values(normal(rng, (H, H), scale))
        w[p + "attention_norm.weight"] = normal(rng, H, 0.05, 1.0)
        w[p + "ffn_norm.weight"] = normal(rng, H, 0.05, 1.0)
        w[p + "feed_forward.gate_proj.weight"] = bf16_values(normal(rng, (t.inter, H), 0.08))
        w[p + "feed_forward.up_proj.weight"] = bf16_values(normal(rng, (t.inter, H), 0.08))
        w[p + "feed_forward.down_proj.weight"] = bf16_values(normal(rng, (H, t.inter), 0.08))
    w["projector.norm.weight"] = normal(rng, H, 0.05, 1.0)
    w["projector.patch_merger.merging_layer.weight"] = bf16_values(normal(rng, (H, 4 * H), 0.05))
    w["projector.linear_1.weight"] = bf16_values(normal(rng, (t.out, H), 0.08))
    w["projector.linear_2.weight"] = bf16_values(normal(rng, (t.out, t.out), 0.08))
    return w


def adjacent_pairs(a, heads: int):
    """A q or k matrix's rows as the converter stores them: a head's rotary pairs, its rows i and i + head_dim / 2 in
    transformers' order, made rows 2i and 2i + 1."""
    rows, cols = a.shape
    half = rows // heads // 2
    return np.ascontiguousarray(a.reshape(heads, 2, half, cols).transpose(0, 2, 1, 3).reshape(rows, cols))


def write_mmproj(path, t: Tower, w, img_break, projector: str = "pixtral"):
    """The weights `w` as llama.cpp's converter writes NemoChonk's mmproj: its keys and tensor names, the linears BF16,
    the patch embedding, norms and patch merger float32; `img_break` the row of [IMG_BREAK]'s embedding it copies from
    the text model.  `projector`: the clip.projector_type it says."""
    out = gguf.GGUFWriter(str(path), "clip")
    out.add_string("general.type", "mmproj")
    out.add_bool("clip.has_vision_encoder", True)
    out.add_uint32("clip.vision.projection_dim", t.out)
    out.add_uint32("clip.vision.image_size", t.max_image)
    out.add_uint32("clip.vision.patch_size", t.patch)
    out.add_uint32("clip.vision.embedding_length", t.hidden)
    out.add_uint32("clip.vision.feed_forward_length", t.inter)
    out.add_uint32("clip.vision.block_count", t.layers)
    out.add_uint32("clip.vision.attention.head_count", t.heads)
    out.add_array("clip.vision.image_mean", list(MEAN))
    out.add_array("clip.vision.image_std", list(STD))
    out.add_string("clip.projector_type", projector)
    out.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-5)
    out.add_float32("clip.rope.freq_base", 10000.0)
    out.add_bool("clip.use_silu", True)
    out.add_uint32("clip.vision.preproc_image_size", t.max_image)
    out.add_string("clip.vision.image_resize_algo", "bicubic_opencv")
    out.add_uint32("clip.vision.spatial_merge_size", 2)

    def bf16(name, a):
        bits = (np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)
        out.add_tensor(name, bits.view(np.uint8).reshape(a.shape[0], -1), raw_dtype=gguf.GGMLQuantizationType.BF16)

    out.add_tensor("mm.patch_merger.weight", w["projector.patch_merger.merging_layer.weight"])
    out.add_tensor("mm.input_norm.weight", w["projector.norm.weight"])
    out.add_tensor("v.token_embd.img_break", np.asarray(img_break, np.float32))
    out.add_tensor("v.pre_ln.weight", w["vision.ln_pre.weight"])
    out.add_tensor("v.patch_embd.weight", w["vision.patch_conv.weight"])
    for layer in range(t.layers):
        src, dst = f"vision.transformer.layers.{layer}.", f"v.blk.{layer}."
        bf16(dst + "attn_q.weight", adjacent_pairs(w[src + "attention.q_proj.weight"], t.heads))
        bf16(dst + "attn_k.weight", adjacent_pairs(w[src + "attention.k_proj.weight"], t.heads))
        bf16(dst + "attn_v.weight", w[src + "attention.v_proj.weight"])
        bf16(dst + "attn_out.weight", w[src + "attention.o_proj.weight"])
        out.add_tensor(dst + "ln1.weight", w[src + "attention_norm.weight"])
        bf16(dst + "ffn_gate.weight", w[src + "feed_forward.gate_proj.weight"])
        bf16(dst + "ffn_up.weight", w[src + "feed_forward.up_proj.weight"])
        bf16(dst + "ffn_down.weight", w[src + "feed_forward.down_proj.weight"])
        out.add_tensor(dst + "ln2.weight", w[src + "ffn_norm.weight"])
    bf16("mm.1.weight", w["projector.linear_1.weight"])
    bf16("mm.2.weight", w["projector.linear_2.weight"])
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()


def transformers_tower(t: Tower, w):
    """transformers' tower and projector holding `w` in float64 (its norms, rotary angles and softmax compute in
    float32): a function of one image's normalized pixels, its merged tokens' embeddings."""
    import torch
    from transformers.models.mistral3.configuration_mistral3 import Mistral3Config
    from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector
    from transformers.models.pixtral.configuration_pixtral import PixtralVisionConfig
    from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

    vision_config = PixtralVisionConfig(hidden_size=t.hidden, intermediate_size=t.inter, num_hidden_layers=t.layers,
                                        num_attention_heads=t.heads, num_channels=3, image_size=t.max_image,
                                        patch_size=t.patch, hidden_act="silu",
                                        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0})
    vision_config._attn_implementation = "eager"
    text_config = {"model_type": "mistral", "hidden_size": t.out, "rms_norm_eps": 1e-5, "num_attention_heads": 2,
                   "num_key_value_heads": 2, "head_dim": 64, "intermediate_size": 256, "num_hidden_layers": 1,
                   "vocab_size": 64}
    config = Mistral3Config(vision_config=vision_config, text_config=text_config,
                            projector_hidden_act="gelu_pytorch_tanh", multimodal_projector_bias=False,
                            spatial_merge_size=2, vision_feature_layer=-1)
    vision = PixtralVisionModel(config.vision_config).eval()
    projector = Mistral3MultiModalProjector(config).eval()
    for module, prefix in ((vision, "vision."), (projector, "projector.")):
        state = {k[len(prefix):]: torch.from_numpy(v.astype(np.float64)) for k, v in w.items() if k.startswith(prefix)}
        module.double()
        module.load_state_dict(state, strict=True)
    assert vision.patch_conv.weight.dtype == torch.float64 and projector.linear_1.weight.dtype == torch.float64

    def run(pixels):
        """The merged tokens' embeddings of one image's normalized pixels [h, w, 3] float32, float64 [n, out]."""
        h, w_ = pixels.shape[:2]
        x = torch.from_numpy(pixels.transpose(2, 0, 1)[None].astype(np.float64))
        with torch.no_grad():
            feats = vision(pixel_values=x, image_sizes=[(h, w_)]).last_hidden_state
            return projector(feats.squeeze(0), [(h, w_)]).numpy()

    return run


def normalized(rgb):
    """mistral_common's normalization of RGB888 pixels: float32 v / 255, minus the mean, over the std."""
    return (rgb.astype(np.float32) / np.float32(255) - np.array(MEAN, np.float32)) / np.array(STD, np.float32)


def tokens_of(cols: int, rows: int) -> tuple[list[int], list[int]]:
    """The tokens an image of cols x rows merged tokens is written as, [IMG] x cols a row, [IMG_BREAK] after each row
    but the last, [IMG_END] after it; and the offsets of the [IMG] ones, which take its embeddings."""
    tokens, offsets = [], []
    for r in range(rows):
        for _ in range(cols):
            offsets.append(len(tokens))
            tokens.append(IMG)
        tokens.append(IMG_BREAK if r + 1 < rows else IMG_END)
    return tokens, offsets
