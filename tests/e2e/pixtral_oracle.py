# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Mistral 3's Pixtral tower in flyx against transformers' PixtralVisionModel and Mistral3MultiModalProjector.

    python tests/e2e/pixtral_oracle.py PIXTRAL_VISION_TEST WORK_DIR

A tiny tower of NemoChonk's kind (a 4 x 4 patch, 64 wide, two layers of 2 heads of 32, gated SiLU, a 2 x 2 patch
merger, the projector's GELU (tanh), no biases, 128 wide out) with random weights, written to WORK_DIR/mmproj.gguf as
llama.cpp's converter writes NemoChonk's mmproj: its keys and tensor names, the linears BF16, the patch embedding,
norms and patch merger float32 (the merger's values bf16 ones widened, as the published files' are, so that flyx's
bf16 holding of it is exact), q and k rows in adjacent rotary pairs (the converter's order for a Hugging Face
checkpoint, whose pairs are a head's two halves).  pixtral_vision_test --oracle WORK_DIR prepares images of whole
tiles with flyx's Mistral preprocessing and encodes them on cpu_ref and CUDA; transformers runs the same weights on the
same pixels in float64 (its norms, rotary angles and softmax in float32).  Held to it:
  * each image's tokens ([IMG] x cols a row, [IMG_BREAK] after each row but the last, [IMG_END]) and the offsets of
    its embeddings, and its patches: the pixels transformers is given, bit for bit;
  * cpu_ref's embeddings (float64 sums) and CUDA's with every GEMM on the float32 row path (gemm=rows) within 1e-5
    (RMS relative, an image and all of them in one encode), CUDA's default kernels within 1e-2: bf16 inputs on tensor
    cores in passes of more than 16 rows (numerics.md: the prefill GEMMs).  The q and k weights are large enough for
    attention to follow position: q and k rows left in transformers' order put flyx 0.36 off.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import gguf
import numpy as np
import torch
from transformers.models.mistral3.configuration_mistral3 import Mistral3Config
from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector
from transformers.models.pixtral.configuration_pixtral import PixtralVisionConfig
from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

P, H, HEADS, INTER, LAYERS, MAX_IMAGE, OUT = 4, 64, 2, 144, 2, 64, 128
TILE = 2 * P
MEAN = (0.48145466, 0.4578275, 0.40821073)  # the CLIP values NemoChonk's files carry
STD = (0.26862954, 0.26130258, 0.27577711)
IMAGES = [(40, 24), (16, 48), (64, 64), (8, 8), (24, 56)]  # width x height, whole tiles of 8, the longest edge 64
TOLERANCE = {"cpu_ref": 1e-5, "cuda_rows": 1e-5, "cuda": 1e-2}
rng = np.random.default_rng(2026)


def bf16_values(a):
    """float32 values rounded to the nearest bf16 (ties to even), still float32."""
    bits = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    bits = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    return bits.astype(np.uint32).view(np.float32)


def normal(shape, scale, mean=0.0):
    return (rng.standard_normal(shape) * scale + mean).astype(np.float32)


def weights():
    """Transformers' tensors by their names: the linears bf16 values, the merger's too, the rest float32."""
    w = {"vision.patch_conv.weight": normal((H, 3, P, P), 0.1), "vision.ln_pre.weight": normal(H, 0.05, 1.0)}
    for layer in range(LAYERS):
        p = f"vision.transformer.layers.{layer}."
        for proj, scale in (("q", 0.25), ("k", 0.25), ("v", 0.08), ("o", 0.08)):  # q and k: attention by position
            w[p + f"attention.{proj}_proj.weight"] = bf16_values(normal((H, H), scale))
        w[p + "attention_norm.weight"] = normal(H, 0.05, 1.0)
        w[p + "ffn_norm.weight"] = normal(H, 0.05, 1.0)
        w[p + "feed_forward.gate_proj.weight"] = bf16_values(normal((INTER, H), 0.08))
        w[p + "feed_forward.up_proj.weight"] = bf16_values(normal((INTER, H), 0.08))
        w[p + "feed_forward.down_proj.weight"] = bf16_values(normal((H, INTER), 0.08))
    w["projector.norm.weight"] = normal(H, 0.05, 1.0)
    w["projector.patch_merger.merging_layer.weight"] = bf16_values(normal((H, 4 * H), 0.05))
    w["projector.linear_1.weight"] = bf16_values(normal((OUT, H), 0.08))
    w["projector.linear_2.weight"] = bf16_values(normal((OUT, OUT), 0.08))
    return w


def adjacent_pairs(a):
    """A q or k matrix's rows as the converter stores them: a head's rotary pairs, its rows i and i + head_dim / 2 in
    transformers' order, made rows 2i and 2i + 1."""
    rows, cols = a.shape
    half = rows // HEADS // 2
    return np.ascontiguousarray(a.reshape(HEADS, 2, half, cols).transpose(0, 2, 1, 3).reshape(rows, cols))


def write_mmproj(path, w):
    out = gguf.GGUFWriter(str(path), "clip")
    out.add_string("general.type", "mmproj")
    out.add_bool("clip.has_vision_encoder", True)
    out.add_uint32("clip.vision.projection_dim", OUT)
    out.add_uint32("clip.vision.image_size", MAX_IMAGE)
    out.add_uint32("clip.vision.patch_size", P)
    out.add_uint32("clip.vision.embedding_length", H)
    out.add_uint32("clip.vision.feed_forward_length", INTER)
    out.add_uint32("clip.vision.block_count", LAYERS)
    out.add_uint32("clip.vision.attention.head_count", HEADS)
    out.add_array("clip.vision.image_mean", list(MEAN))
    out.add_array("clip.vision.image_std", list(STD))
    out.add_string("clip.projector_type", "pixtral")
    out.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-5)
    out.add_float32("clip.rope.freq_base", 10000.0)
    out.add_bool("clip.use_silu", True)
    out.add_uint32("clip.vision.preproc_image_size", MAX_IMAGE)
    out.add_string("clip.vision.image_resize_algo", "bicubic_opencv")
    out.add_uint32("clip.vision.spatial_merge_size", 2)

    def bf16(name, a):
        bits = (np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)
        out.add_tensor(name, bits.view(np.uint8).reshape(a.shape[0], -1), raw_dtype=gguf.GGMLQuantizationType.BF16)

    out.add_tensor("mm.patch_merger.weight", w["projector.patch_merger.merging_layer.weight"])
    out.add_tensor("mm.input_norm.weight", w["projector.norm.weight"])
    out.add_tensor("v.token_embd.img_break", normal(OUT, 0.25))  # [IMG_BREAK]'s row: the text model embeds it
    out.add_tensor("v.pre_ln.weight", w["vision.ln_pre.weight"])
    out.add_tensor("v.patch_embd.weight", w["vision.patch_conv.weight"])
    for layer in range(LAYERS):
        src, dst = f"vision.transformer.layers.{layer}.", f"v.blk.{layer}."
        bf16(dst + "attn_q.weight", adjacent_pairs(w[src + "attention.q_proj.weight"]))
        bf16(dst + "attn_k.weight", adjacent_pairs(w[src + "attention.k_proj.weight"]))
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


def transformers_tower(w):
    vision_config = PixtralVisionConfig(hidden_size=H, intermediate_size=INTER, num_hidden_layers=LAYERS,
                                        num_attention_heads=HEADS, num_channels=3, image_size=MAX_IMAGE, patch_size=P,
                                        hidden_act="silu",
                                        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0})
    vision_config._attn_implementation = "eager"
    text_config = {"model_type": "mistral", "hidden_size": OUT, "rms_norm_eps": 1e-5, "num_attention_heads": 2,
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
        """The merged tokens' embeddings of one image's normalized pixels [h, w, 3] float32, float64 [n, OUT]."""
        h, w_ = pixels.shape[:2]
        x = torch.from_numpy(pixels.transpose(2, 0, 1)[None].astype(np.float64))
        with torch.no_grad():
            feats = vision(pixel_values=x, image_sizes=[(h, w_)]).last_hidden_state
            return projector(feats.squeeze(0), [(h, w_)]).numpy()

    return run


def tokens_of(cols, rows):
    tokens, offsets = [], []
    for r in range(rows):
        for _ in range(cols):
            offsets.append(len(tokens))
            tokens.append(10)
        tokens.append(12 if r + 1 < rows else 13)
    return tokens, offsets


def flyx_patches(pixels):
    """Normalized pixels [h, w, 3] as flyx's patch rows: 2 x 2 blocks of patches row by row, a block's patches row by
    row, a patch's values (channel, y, x)."""
    h, w, _ = pixels.shape
    t = pixels.reshape(h // TILE, 2, P, w // TILE, 2, P, 3)  # by, my, ky, bx, mx, kx, c
    return t.transpose(0, 3, 1, 4, 6, 2, 5).reshape(-1, 3 * P * P)


def rel(got, want):
    return float(np.sqrt(((got - want) ** 2).sum() / (want ** 2).sum()))


def main():
    exe, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    for stale in list(work.glob("*.f32")) + list(work.glob("*.rgb")) + [work / "flyx.json"]:
        stale.unlink(missing_ok=True)
    w = weights()
    write_mmproj(work / "mmproj.gguf", w)
    mean, std = np.array(MEAN, np.float32), np.array(STD, np.float32)
    pixels, spec = [], {"images": []}
    for i, (width, height) in enumerate(IMAGES):
        rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        (work / f"image_{i}.rgb").write_bytes(rgb.tobytes())
        spec["images"].append({"rgb": f"image_{i}.rgb", "width": width, "height": height})
        # mistral_common's normalization: float32 v / 255, minus the mean, over the std
        pixels.append((rgb.astype(np.float32) / np.float32(255) - mean) / std)
    (work / "oracle.json").write_text(json.dumps(spec), encoding="utf-8")
    subprocess.run([str(exe), "--oracle", str(work.resolve())], check=True, cwd=exe.parent)

    got = json.loads((work / "flyx.json").read_text(encoding="utf-8"))
    run = transformers_tower(w)
    failures = []
    want_all = []
    for i, ((width, height), image) in enumerate(zip(IMAGES, got["images"])):
        cols, rows = width // TILE, height // TILE
        tokens, offsets = tokens_of(cols, rows)
        if image["tokens"] != tokens or image["embed_offsets"] != offsets or image["n_embeds"] != cols * rows:
            failures.append(f"image {i} ({width}x{height}): tokens {image['tokens']}, offsets {image['embed_offsets']}")
        if image["grid_thw"] != [1, 2 * rows, 2 * cols]:
            failures.append(f"image {i}: grid {image['grid_thw']}")
        patches = np.fromfile(work / f"patches_{i}.f32", np.float32)
        if not np.array_equal(patches, flyx_patches(pixels[i]).reshape(-1)):
            failures.append(f"image {i}: flyx's patches are not the pixels transformers is given")
        want_all.append(run(pixels[i]))
    want_all_rows = np.concatenate(want_all)
    lines = []
    for label in got["backends"]:
        tolerance = TOLERANCE[label]
        errors = []
        for i, want in enumerate(want_all):
            embeds = np.fromfile(work / f"{label}_{i}.f32", np.float32).reshape(-1, OUT).astype(np.float64)
            errors.append(rel(embeds, want) if embeds.shape == want.shape else float("inf"))
        together = np.fromfile(work / f"{label}_all.f32", np.float32).reshape(-1, OUT).astype(np.float64)
        error_all = rel(together, want_all_rows) if together.shape == want_all_rows.shape else float("inf")
        worst = max(errors + [error_all])
        lines.append(f"  {label:9s} worst {worst:.2e} (images " + ", ".join(f"{e:.2e}" for e in errors) +
                     f"; all in one encode {error_all:.2e}), within {tolerance:g}")
        if not worst < tolerance:
            failures.append(f"{label}: {worst:.3e} from transformers, over {tolerance:g}")
    sizes = ", ".join(f"{a}x{b}" for a, b in IMAGES)
    print(f"pixtral_oracle: {len(IMAGES)} images ({sizes}), {sum(len(e) for e in want_all)} embeddings against "
          f"transformers' Pixtral and Mistral 3 projector (float64); tokens, offsets and patches as transformers'")
    print("\n".join(lines))
    if "cuda" not in got["backends"]:
        print("  (no CUDA backend in this build: cpu_ref only)")
    for f in failures:
        print("FAIL " + f)
    print("pixtral_oracle: " + ("FAILED" if failures else "PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
