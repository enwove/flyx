# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A tiny Muse Glimmer 1.5 as llama.cpp's converter lays it out, and Hugging Face's own outputs for it.

    tiny_muse_glimmer.gguf
        arch "muse-glimmer": 4 layers (sliding, sliding, sliding, full; a window of 8), 4 query heads of 32 over 2
        K/V heads on a hidden size of 64; rotary (theta 5e5) on the sliding layers, none on the full one; each head's
        q and k RMS-normed without a weight, q then times qk_scale_factor (the converter writes both as attn_q_norm's
        and attn_k_norm's weights) and their rows in ggml's interleaved rotary order; the attention's output times the
        sigmoid of a projection of the layer's normed input (attn_gate); centered norms before and after attention and
        the MLP (the file holds 1 + w); SiLU GLU MLPs of 96; a weightless norm on the embedding; the head's norm, the
        logits times output_multiplier, softcapped at 20.  Linears and the embedding in Q8_0, norms in float32.  Its
        chat template is the model's own (tests/core/render/templates/muse_glimmer.jinja)
    mmproj-tiny_muse_glimmer.gguf
        its vision tower and projector (arch "clip", projector "muse-glimmer-1.5"): patches of 14 over two frames (the
        image twice), a position table of 4 x 4 resampled to the image's grid (bilinear, half-pixel centres, zero past
        its edge), a LayerNorm, 6 layers of 32 (2 heads, GELU MLPs of 64; 2-D rotary, theta 1e4) attending within
        windows of 4 x 4 patches but the fourth and the last to the whole image, a LayerNorm, each 2 x 2 patches'
        features interleaved into a row, an adapter of 64 (two linears, GELU after each), the projection to 64 and a
        weightless RMSNorm.  q, k, the output and the MLP's up in Q4_1, v and down in Q8_0, the adapter and the
        projection in BF16, the rest float32, as the real projector holds them
    golden_muse_glimmer.json
        transformers' MuseGlimmerForConditionalGeneration in float64 on the weights the files hold (every block
        decoded back into it): text cases, greedy, each case's tokens and the smallest margin between the best two
        logits along them; and an image case for each image: its projected features, with the inputs of the linears
        held in GGML blocks rounded as the engine's kernels take them (blocks_bf16: the reference rounds as the
        kernel does), and the greedy tokens after a prompt holding them (the image's rows in place of its <|patch|>
        tokens).  A case is kept where the model gives the same tokens with those inputs rounded and with every
        linear's weights and inputs in bf16 and its K/V in binary16 (coarse), each at a margin of at least MIN_MARGIN
        (min_margin: the least of the three): an engine's rounding then moves none of its tokens
    muse_glimmer_HxW.ppm
        the images, of sizes the processor keeps as they are (multiples of 28, under its token cap): 8 x 8 patches
        (2 x 2 windows), 4 x 12 (1 x 3), 6 x 10 (windows cut at the right and the bottom), 2 x 4 (one cut window)

Its vocabulary: the 256 bytes as GPT-2 writes them, the special tokens its template and processor write, reserved ones
up to 512.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import gguf
import numpy as np

from fixture_common import ROOT, byte_tokens, inputs_digest, quantized

TEMPLATE = ROOT / "tests" / "core" / "render" / "templates" / "muse_glimmer.jinja"
H, LAYERS, NH, NKV, HD, INTER, WINDOW, VOCAB = 64, 4, 4, 2, 32, 96, 8, 512
SLIDING = [True, True, True, False]
THETA, EPS, POST_EPS, QK_SCALE, MULT, SOFTCAP = 500000.0, 1e-5, 1e-8, 3.87, 0.19611613513818404, 20.0
V_H, V_HEADS, V_INTER, V_LAYERS, PATCH, SIDE, MERGE, PROJ = 32, 2, 64, 6, 14, 4, 2, 64
SPECIALS = ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>",
            "<|image_start|>", "<|image_end|>", "<|patch|>", "<|video|>", "<|finetune_right_pad|>"]
IMAGES = [(112, 112), (56, 168), (84, 140), (28, 56)]  # height, width
MIN_MARGIN, NEW_TOKENS, CASES = 0.15, 12, 8


def made_from() -> str:
    """What the files are made from (their stamp): this script, fixture_common.py (byte_tokens, quantized), the chat
    template and the packages that make them."""
    return inputs_digest(Path(__file__), ("torch", "transformers", "gguf", "numpy", "safetensors"),
                         files=(Path(__file__).resolve().parent / "fixture_common.py", TEMPLATE))


def interleaved(w, heads: int):
    """Rows of q or k as Hugging Face holds them (each head's rotary pairs half a head apart) in ggml's order (each
    pair adjacent), as llama.cpp's converter writes them."""
    d = w.shape[0] // heads
    return w.reshape(heads, 2, d // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def halves(w, heads: int):
    """interleaved's inverse: the file's rows back in Hugging Face's order."""
    d = w.shape[0] // heads
    return w.reshape(heads, d // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def image(h: int, w: int, seed: int):
    """An image of h x w pixels: smooth gradients and a few hard edges (uint8 RGB)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    out = np.empty((h, w, 3))
    for c in range(3):
        a, b, ph = rng.uniform(0.02, 0.2, size=3)
        out[..., c] = 127.5 + 100 * np.sin(a * x + b * y + 6.3 * ph)
    out[h // 3: h // 2, w // 4: w // 2] = rng.uniform(0, 255, size=3)  # a block of one colour
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def pixel_values(img):
    """The processor's patches of an image it keeps as it is: (x / 255 - 0.5) / 0.5, each patch of 14 x 14 pixels as
    (frame, channel, row, column) with its two frames the image twice, patches in raster order; and the grid."""
    h, w, _ = img.shape
    x = (img.astype(np.float64) / 255.0 - 0.5) / 0.5
    gh, gw = h // PATCH, w // PATCH
    p = x.reshape(gh, PATCH, gw, PATCH, 3).transpose(0, 2, 4, 1, 3)  # gh, gw, c, ph, pw
    p = np.broadcast_to(p[:, :, None], (gh, gw, 2, 3, PATCH, PATCH))
    return p.reshape(gh * gw, 2 * 3 * PATCH * PATCH), [1, gh, gw]


def write_ppm(path: Path, img):
    h, w, _ = img.shape
    path.write_bytes(f"P6\n{w} {h}\n255\n".encode() + img.tobytes())


def _bf16_input(_module, inputs):
    import torch
    return (inputs[0].to(torch.bfloat16).to(inputs[0].dtype),) + tuple(inputs[1:])


def _ij_pos_encoding(embedder):
    """Ensure MuseGlimmerVisionPatchEmbedder honors use_ij_pos_encoding=True (row-major (h, w) interpolation, as real
    Muse-Glimmer-1.5-30B sets in config.json).  transformers 5.24.0/5.24.1 ignores the flag and keeps Muse 1.0's
    grid_thw[:, [0, 2, 1]] swap; detect that on a non-square 2x4 probe and wrap forward only when needed."""
    import torch
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mm

    def probe():
        grid = torch.tensor([[1, 2, 4]], device=embedder.patch_embedding.weight.device)
        zeros = torch.zeros((8, embedder.patch_embedding.in_features),
                            dtype=embedder.patch_embedding.weight.dtype,
                            device=embedder.patch_embedding.weight.device)
        with torch.no_grad():
            got = embedder(zeros, grid)
            idx, wt = mm.get_vision_interpolation_indices_and_weights(
                grid,
                num_grid_per_side=embedder.num_grid_per_side,
                mode=embedder.interpolation_mode,
                align_corners=embedder.interpolation_align_corners,
                spatial_merge_size=1,
                padding=embedder.interpolation_padding,
            )
            want = (embedder.position_embedding_table(idx) * wt[:, :, None]).sum(1).to(got.dtype)
        return torch.allclose(got, want, atol=1e-6)

    if probe():
        return
    cls = mm.MuseGlimmerVisionPatchEmbedder
    orig = cls.forward
    if not getattr(orig, "ij_aware", False):
        def forward(self, pixel_values, grid_thw=None, **kwargs):
            if getattr(self.config, "use_ij_pos_encoding", False) and grid_thw is not None:
                embeddings = self.patch_embedding(pixel_values.to(dtype=self.patch_embedding.weight.dtype))
                interp_indices, interp_weights = mm.get_vision_interpolation_indices_and_weights(
                    grid_thw,
                    num_grid_per_side=self.num_grid_per_side,
                    mode=self.interpolation_mode,
                    align_corners=self.interpolation_align_corners,
                    spatial_merge_size=1,
                    padding=self.interpolation_padding,
                    kwargs=kwargs,
                )
                pos_embeds = (self.position_embedding_table(interp_indices) * interp_weights[:, :, None]).sum(1)
                return embeddings + pos_embeds.to(embeddings.dtype)
            return orig(self, pixel_values, grid_thw=grid_thw, **kwargs)

        forward.ij_aware = True
        cls.forward = forward
    assert probe(), "MuseGlimmerVisionPatchEmbedder still does not match row-major (ij) position interpolation"


def _kv16_attention():
    """Hugging Face's eager attention reading K and V rounded to binary16 for a module marked kv16 (the cache the tests
    load holds them so); every other module's as it is."""
    import torch
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mm
    eager = mm.eager_attention_forward
    if getattr(eager, "kv16_aware", False):
        return

    def attention(module, query, key, value, *args, **kwargs):
        if getattr(module, "kv16", False):
            key, value = key.to(torch.float16).to(key.dtype), value.to(torch.float16).to(value.dtype)
        if getattr(module, "f64_softmax", False):
            attention_mask = args[0] if args else kwargs.get("attention_mask")
            scaling = kwargs.get("scaling", module.scaling)
            ks = mm.repeat_kv(key, module.num_key_value_groups)
            vs = mm.repeat_kv(value, module.num_key_value_groups)
            w = torch.matmul(query, ks.transpose(2, 3)) * scaling
            if attention_mask is not None:
                w = w + attention_mask
            w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float64)
            return torch.matmul(w, vs).transpose(1, 2).contiguous(), w
        return eager(module, query, key, value, *args, **kwargs)

    attention.kv16_aware = True
    mm.eager_attention_forward = attention


def blocks_bf16(model):
    """The model as the engine's kernels take the files at exact inputs (--activations exact): each linear whose
    weights are GGML blocks (the text model's, its head's, the vision tower's but the patch embedding's) takes its
    input rounded to bf16 (ops/dtype/ref.h round_a16h: bf16, then binary16 over the row's scale, which keeps it)."""
    rounded = copy.deepcopy(model)
    for name, mod in rounded.named_modules():
        if type(mod).__name__ == "Linear" and (name == "lm_head" or name.startswith("model.language_model.") or
                                                 name.startswith("model.vision_tower.layers.")):
            mod.register_forward_pre_hook(_bf16_input)
    return rounded


def coarse(model):
    """The model with every linear's weights and input rounded to bf16, the coarsest an engine reads one (bf16 tensor
    cores in a long pass), and its K/V in binary16."""
    import torch
    _kv16_attention()
    rounded = copy.deepcopy(model)
    for mod in rounded.modules():
        if type(mod).__name__ == "Linear":
            mod.weight.data = mod.weight.data.to(torch.bfloat16).to(mod.weight.dtype)
            mod.register_forward_pre_hook(_bf16_input)
        elif type(mod).__name__ == "MuseGlimmerTextAttention":
            mod.kv16 = True
    return rounded


def build():
    """transformers' model in float64 on the values the files hold (every block decoded back into it), the files'
    tensors, the special tokens' ids and the random generator after them."""
    import torch
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

    torch.set_num_threads(min(4, os.cpu_count() or 1))  # a tiny model's products: more threads only spin
    torch.manual_seed(20261218)
    rng = np.random.default_rng(20261218)
    special = {t: 256 + i for i, t in enumerate(SPECIALS)}
    cfg = MuseGlimmerConfig(
        text_config=dict(vocab_size=VOCAB, hidden_size=H, intermediate_size=INTER, num_hidden_layers=LAYERS,
                         num_attention_heads=NH, num_key_value_heads=NKV, head_dim=HD, sliding_window=WINDOW,
                         rms_norm_eps=EPS, post_norm_eps=POST_EPS, qk_scale_factor=QK_SCALE, output_multiplier=MULT,
                         final_logit_softcapping=SOFTCAP, max_position_embeddings=4096,
                         layer_types=["sliding_attention" if s else "full_attention" for s in SLIDING],
                         layer_rope_theta=[THETA if s else 0 for s in SLIDING],
                         rope_parameters={"rope_type": "default", "rope_theta": THETA},
                         bos_token_id=special["<|begin_of_text|>"], eos_token_id=special["<|end_of_text|>"],
                         pad_token_id=special["<|finetune_right_pad|>"]),
        vision_config=dict(hidden_size=V_H, intermediate_size=V_INTER, num_hidden_layers=V_LAYERS,
                           num_attention_heads=V_HEADS, patch_size=PATCH, pos_emb_height=SIDE, pos_emb_width=SIDE,
                           max_position_embeddings=SIDE * SIDE, merge_size=MERGE, use_ij_pos_encoding=True),
        out_hidden_size=V_H * MERGE * MERGE, projector_hidden_size=PROJ,
        image_token_id=special["<|patch|>"], video_token_id=special["<|video|>"])
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    model = MuseGlimmerForConditionalGeneration(cfg).eval()
    sd = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    def rnd(shape, std):
        return rng.normal(0.0, std, size=shape).astype(np.float32)

    text, vision = [], []  # (gguf name, data, raw dtype or None)

    def put(into, name, a, typ=None, hf=None, back=None):
        """a into the file (typ: GGML blocks, None: float32), and what the file holds into Hugging Face's tensor hf
        (back: from the file's layout to hf's)."""
        q, held = quantized(a, typ)
        into.append((name, q, typ))
        if hf is not None:
            v = back(held) if back else held
            assert sd[hf].shape == tuple(v.shape), (hf, sd[hf].shape, v.shape)
            sd[hf] = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))

    T = gguf.GGMLQuantizationType
    lm = "model.language_model."
    put(text, "token_embd.weight", rnd((VOCAB, H), 1.0), T.Q8_0, lm + "embed_tokens.weight")
    put(text, "output_norm.weight", 1 + rnd((H,), 0.1), None, lm + "norm.weight")
    put(text, "output.weight", rnd((VOCAB, H), 24 / np.sqrt(H)), T.Q8_0, "lm_head.weight")  # logits far apart
    for i in range(LAYERS):
        b, p = f"blk.{i}.", f"{lm}layers.{i}."
        for gname, hname, eps_std in (("attn_norm", "input_layernorm", 0.1),
                                      ("post_attention_norm", "post_attention_layernorm", 0.1),
                                      ("ffn_norm", "pre_feedforward_layernorm", 0.1),
                                      ("post_ffw_norm", "post_feedforward_layernorm", 0.1)):
            # centered: Hugging Face holds w, the file 1 + w
            put(text, b + gname + ".weight", 1 + rnd((H,), eps_std), None, p + hname + ".weight", lambda v: v - 1)
        put(text, b + "attn_q.weight", interleaved(rnd((NH * HD, H), 1 / np.sqrt(H)), NH), T.Q8_0,
            p + "self_attn.q_proj.weight", lambda v: halves(v, NH))
        put(text, b + "attn_k.weight", interleaved(rnd((NKV * HD, H), 1 / np.sqrt(H)), NKV), T.Q8_0,
            p + "self_attn.k_proj.weight", lambda v: halves(v, NKV))
        put(text, b + "attn_v.weight", rnd((NKV * HD, H), 1 / np.sqrt(H)), T.Q8_0, p + "self_attn.v_proj.weight")
        put(text, b + "attn_gate.weight", rnd((NH * HD, H), 2 / np.sqrt(H)), T.Q8_0, p + "self_attn.gate_proj.weight")
        put(text, b + "attn_output.weight", rnd((H, NH * HD), 1 / np.sqrt(NH * HD)), T.Q8_0,
            p + "self_attn.o_proj.weight")
        # the scale after the weightless q and k norms, as the converter writes it
        put(text, b + "attn_q_norm.weight", np.full((HD,), QK_SCALE, np.float32))
        put(text, b + "attn_k_norm.weight", np.ones((HD,), np.float32))
        put(text, b + "ffn_gate.weight", rnd((INTER, H), 1 / np.sqrt(H)), T.Q8_0, p + "mlp.gate_proj.weight")
        put(text, b + "ffn_up.weight", rnd((INTER, H), 1 / np.sqrt(H)), T.Q8_0, p + "mlp.up_proj.weight")
        put(text, b + "ffn_down.weight", rnd((H, INTER), 1 / np.sqrt(INTER)), T.Q8_0, p + "mlp.down_proj.weight")

    vt = "model.vision_tower."
    slabs = rnd((V_H, 2, 3, PATCH, PATCH), 1 / np.sqrt(2 * 3 * PATCH * PATCH))
    put(vision, "v.patch_embd.weight", slabs[:, 0])
    put(vision, "v.patch_embd.weight.1", slabs[:, 1])
    sd[vt + "patch_embedder.patch_embedding.weight"] = torch.from_numpy(slabs.reshape(V_H, -1).copy())
    put(vision, "v.position_embd.weight", rnd((SIDE * SIDE, V_H), 1.0), None,
        vt + "patch_embedder.position_embedding_table.weight")
    for gname, hname in (("v.pre_ln", "ln_pre"), ("v.post_ln", "ln_post")):
        put(vision, gname + ".weight", 1 + rnd((V_H,), 0.1), None, vt + hname + ".weight")
        put(vision, gname + ".bias", rnd((V_H,), 0.1), None, vt + hname + ".bias")
    for i in range(V_LAYERS):
        b, p = f"v.blk.{i}.", f"{vt}layers.{i}."
        for gname, hname in (("ln1", "norm1"), ("ln2", "norm2")):
            put(vision, b + gname + ".weight", 1 + rnd((V_H,), 0.1), None, p + hname + ".weight")
            put(vision, b + gname + ".bias", rnd((V_H,), 0.1), None, p + hname + ".bias")
        for gname, hname, typ, rot in (("attn_q", "attn.q_proj", T.Q4_1, True), ("attn_k", "attn.k_proj", T.Q4_1, True),
                                       ("attn_v", "attn.v_proj", T.Q8_0, False), ("attn_out", "attn.proj", T.Q4_1, False)):
            w, bias = rnd((V_H, V_H), 1 / np.sqrt(V_H)), rnd((V_H,), 0.2)
            if rot:  # the converter's rotary order, pairs adjacent
                w, bias = interleaved(w, V_HEADS), interleaved(bias, V_HEADS)
            back = (lambda v: halves(v, V_HEADS)) if rot else None
            put(vision, b + gname + ".weight", w, typ, p + hname + ".weight", back)
            put(vision, b + gname + ".bias", bias, None, p + hname + ".bias", back)
        put(vision, b + "ffn_up.weight", rnd((V_INTER, V_H), 1 / np.sqrt(V_H)), T.Q4_1, p + "mlp.fc1.weight")
        put(vision, b + "ffn_up.bias", rnd((V_INTER,), 0.2), None, p + "mlp.fc1.bias")
        put(vision, b + "ffn_down.weight", rnd((V_H, V_INTER), 1 / np.sqrt(V_INTER)), T.Q8_0, p + "mlp.fc2.weight")
        put(vision, b + "ffn_down.bias", rnd((V_H,), 0.2), None, p + "mlp.fc2.bias")
    put(vision, "mm.0.weight", rnd((PROJ, V_H * MERGE * MERGE), 2 / np.sqrt(V_H * MERGE * MERGE)), T.BF16,
        "model.vision_adapter.fc1.weight")
    put(vision, "mm.1.weight", rnd((PROJ, PROJ), 2 / np.sqrt(PROJ)), T.BF16, "model.vision_adapter.fc2.weight")
    put(vision, "mm.2.weight", rnd((H, PROJ), 1 / np.sqrt(PROJ)), T.BF16, "model.vision_projection.weight")
    model.load_state_dict(sd)
    model = model.double()
    _ij_pos_encoding(model.model.vision_tower.patch_embedder)
    return model, text, vision, special, rng


def write(out: Path):
    """Skipped where the files are there, made from the same inputs (their stamp)."""
    stamp = out / "tiny_muse_glimmer.stamp"
    digest = made_from()  # before anything is made: an input edited meanwhile makes the files again next time
    lora_dirs = ["peft_muse_full", "peft_muse_qk_sliding", "peft_muse_qk_nope", "peft_muse_gate_only",
                 "peft_muse_head", "peft_muse_zero_b"]
    names = ["tiny_muse_glimmer.gguf", "mmproj-tiny_muse_glimmer.gguf", "golden_muse_glimmer.json",
             "golden_muse_glimmer_lora.json"] + \
        [f"muse_glimmer_{h}x{w}.ppm" for h, w in IMAGES] + \
        [f"{d}/adapter_config.json" for d in lora_dirs] + \
        [f"{d}/adapter_model.safetensors" for d in lora_dirs]
    if stamp.exists() and stamp.read_text() == digest and all((out / n).exists() for n in names):
        return
    import torch

    model, text, vision, special, rng = build()
    text_file(out / "tiny_muse_glimmer.gguf", text, special)
    vision_file(out / "mmproj-tiny_muse_glimmer.gguf", vision)
    eos = [special["<|end_of_text|>"], special["<|eot|>"]]
    engine_like, rough = blocks_bf16(model), coarse(model)

    def greedy(m, prompt, embeds=None, at=None):
        """m's greedy tokens after the prompt (embeds: rows in place of the tokens at `at`) and their least margin."""
        ids, margin = list(prompt), float("inf")
        for _ in range(NEW_TOKENS):
            x = m.model.language_model.embed_tokens(torch.tensor([ids]))
            if embeds is not None:
                x[0, at] = embeds
            logits = m(inputs_embeds=x).logits[0, -1]
            top = torch.topk(logits, 2).values
            margin = min(margin, float(top[0] - top[1]))
            t = int(torch.argmax(logits))
            ids.append(t)
            if t in eos:
                break
        return ids[len(prompt):], margin

    def clear(prompt, embeds=None, rough_embeds=None, at=None):
        """The prompt's tokens and their least margin, the model's and the rounded ones' (which must give the same
        tokens), where that is at least MIN_MARGIN; None where it is not."""
        tokens, margin = greedy(model, prompt, embeds, at)
        for m, e in ((engine_like, embeds), (rough, rough_embeds)):
            if margin < MIN_MARGIN:
                return None
            rounded, rounded_margin = greedy(m, prompt, e, at)
            if rounded != tokens:
                return None
            margin = min(margin, rounded_margin)
        return (tokens, margin) if margin >= MIN_MARGIN else None

    def features(m, img):
        pv, grid = pixel_values(img)
        return m.model.get_image_features(torch.from_numpy(pv), torch.tensor([grid])).pooler_output[0], grid

    cases, images = [], []
    with torch.no_grad():
        for n in [int(x) for x in rng.integers(3, 41, size=600)]:
            if len(cases) == CASES:
                break
            prompt = [int(t) for t in rng.integers(0, 256, size=n)]
            if kept := clear(prompt):
                cases.append({"prompt": prompt, "tokens": kept[0], "min_margin": kept[1]})
        assert len(cases) == CASES, f"only {len(cases)} text cases with a clear margin"
        for k, (h, w) in enumerate(IMAGES):
            img = image(h, w, 100 + k)
            write_ppm(out / f"muse_glimmer_{h}x{w}.ppm", img)
            feats, grid = features(engine_like, img)
            rough_feats = features(rough, img)[0]
            rows = feats.shape[0]
            assert rows == grid[1] * grid[2] // (MERGE * MERGE)
            for attempt in range(64):  # a prompt around the image whose tokens are clear
                before = [int(t) for t in rng.integers(0, 256, size=int(rng.integers(2, 9)))]
                after = [int(t) for t in rng.integers(0, 256, size=int(rng.integers(1, 6)))]
                prompt = [special["<|begin_of_text|>"]] + before + [special["<|image_start|>"]] + \
                    [special["<|patch|>"]] * rows + [special["<|image_end|>"]] + after
                at = list(range(len(before) + 2, len(before) + 2 + rows))
                if kept := clear(prompt, feats, rough_feats, at):
                    break
            else:
                raise AssertionError(f"no prompt around image {h}x{w} with a clear margin")
            images.append({"file": f"muse_glimmer_{h}x{w}.ppm", "grid": grid, "rows": rows,
                           "features": feats.flatten().tolist(), "prompt": prompt, "embed_rows": at,
                           "tokens": kept[0], "min_margin": kept[1]})
    (out / "golden_muse_glimmer.json").write_text(json.dumps({"eos": eos, "cases": cases, "images": images}),
                                                  encoding="utf-8")
    write_lora_fixtures(out, model, cases[0]["prompt"], eos)
    stamp.write_text(digest)


def _round_bf16_f32(a: np.ndarray) -> np.ndarray:
    """Round float32 values to nearest-even bfloat16, stored back in float32 (exact bf16 values)."""
    b = np.ascontiguousarray(a, np.float32).view(np.uint32)
    b = ((b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).astype(np.uint32)
    return b.view(np.float32)


def _write_peft_dir(out: Path, name: str, rank: int, alpha: float, tensors: dict[str, np.ndarray],
                    targets: list[str]) -> None:
    from safetensors.numpy import save_file
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(d / "adapter_model.safetensors"))
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "tiny-muse-glimmer",
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": False,
        "target_modules": targets,
        "bias": "none",
    }
    (d / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _model_with_lora(model, adapters: dict[str, tuple[np.ndarray, np.ndarray]], scale: float,
                     wrong_unpermuted: bool = False):
    """Copy `model` in float64 with exact float64 norms/RoPE/softmax (removing transformers' `.float()` casts whose
    ~1e-7 rounding would flip bf16 input midpoints), GGUF float32 scalars, blocks_bf16 base-linear input rounding, and
    exact float64 LoRA hooks on the named HF modules (matching cpu_ref --activations exact).  With
    wrong_unpermuted=True, q_proj/k_proj LoRA B rows are passed through halves() to simulate adding unpermuted HF LoRA
    onto GGUF interleaved base weights."""
    import torch
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mm

    _kv16_attention()
    m = copy.deepcopy(model)
    # Match the float32 scalars written into GGUF (text_file) so float64 reference has zero scalar drift vs cpu_ref.
    m.config.text_config.output_multiplier = float(np.float32(MULT))
    m.config.text_config.final_logit_softcapping = float(np.float32(SOFTCAP))
    eps_f32 = float(np.float32(EPS))
    qk_f32 = float(np.float32(QK_SCALE))
    for mod in m.modules():
        if isinstance(mod, mm.MuseGlimmerTextAttention):
            mod.qk_scale_factor = qk_f32
            mod.qk_norm.eps = eps_f32
            mod.f64_softmax = True
        elif isinstance(mod, mm.MuseGlimmerRMSNorm):
            if mod.eps == EPS:
                mod.eps = eps_f32
            def make_rmsnorm(nm):
                def fwd(h):
                    out = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + nm.eps)
                    return out * nm.weight if nm.with_scale else out
                return fwd
            mod.forward = make_rmsnorm(mod)
        elif isinstance(mod, mm.MuseGlimmerTextCenteredRMSNorm):
            if mod.eps == EPS:
                mod.eps = eps_f32
            def make_centered(nm):
                def fwd(h):
                    out = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + nm.eps)
                    return out * (1.0 + nm.weight)
                return fwd
            mod.forward = make_centered(mod)
        elif isinstance(mod, mm.MuseGlimmerTextRotaryEmbedding):
            inv = 1.0 / (float(np.float32(THETA)) ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
            def make_rope(inv_f64):
                def fwd(x, position_ids):
                    freqs = position_ids[..., None].to(torch.float64) * inv_f64.to(x.device)
                    emb = torch.cat((freqs, freqs), dim=-1)
                    return emb.cos().to(x.dtype), emb.sin().to(x.dtype)
                return fwd
            mod.forward = make_rope(inv)

    for mod_name, mod in m.named_modules():
        if type(mod).__name__ != "Linear":
            continue
        if not (mod_name == "lm_head" or mod_name.startswith("model.language_model.")):
            continue
        ab = adapters.get(mod_name)
        a_t = b_t = None
        if ab is not None:
            a_np, b_np = ab
            if wrong_unpermuted and mod_name.endswith(".self_attn.q_proj"):
                b_np = halves(b_np, NH)
            elif wrong_unpermuted and mod_name.endswith(".self_attn.k_proj"):
                b_np = halves(b_np, NKV)
            a_t = torch.from_numpy(np.ascontiguousarray(a_np, dtype=np.float64))
            b_t = torch.from_numpy(np.ascontiguousarray(b_np, dtype=np.float64))

        orig_fwd = mod.forward

        def make_fwd(orig, at, bt, sc):
            def fwd(x):
                out = orig(x.to(torch.bfloat16).to(x.dtype))
                if at is not None:
                    u = (x @ at.T) * sc
                    out = out + (u @ bt.T)
                return out
            return fwd

        mod.forward = make_fwd(orig_fwd, a_t, b_t, float(scale))
    return m


def write_lora_fixtures(out: Path, model, base_prompt: list[int], eos: list[int]) -> None:
    """Emit deterministic PEFT LoRA directories and exact float64 HF reference logits/tokens for tiny Muse Glimmer."""
    import torch

    # 24-token prompt (> WINDOW=8 and > FLYX_MAX_ROWS=16) so both sliding eviction and multi-chunk prefill run.
    prompt = [int(base_prompt[i % len(base_prompt)]) for i in range(24)]
    rank, alpha = 4, 16.0
    scale = alpha / rank
    rng = np.random.default_rng(20261223)

    proj_dims = {
        "self_attn.q_proj": (NH * HD, H),
        "self_attn.gate_proj": (NH * HD, H),
        "self_attn.k_proj": (NKV * HD, H),
        "self_attn.v_proj": (NKV * HD, H),
        "self_attn.o_proj": (H, NH * HD),
        "mlp.gate_proj": (INTER, H),
        "mlp.up_proj": (INTER, H),
        "mlp.down_proj": (H, INTER),
    }

    def rand_ab(out_dim: int, in_dim: int, b_scale: float = 0.35, zero_b: bool = False,
                asymmetric_heads: int = 0) -> tuple[np.ndarray, np.ndarray]:
        a = _round_bf16_f32(rng.normal(0.0, 0.5 / np.sqrt(in_dim), size=(rank, in_dim)))
        if zero_b:
            b = np.zeros((out_dim, rank), dtype=np.float32)
        elif asymmetric_heads > 0:
            # Put strong energy exclusively in the first half [0, HD/2) of each head and negative bias in [HD/2, HD),
            # so misaligning split-half vs interleaved rows shifts Q.K and logits strongly.
            b = np.zeros((out_dim, rank), dtype=np.float32)
            half = HD // 2
            for h in range(asymmetric_heads):
                b[h * HD: h * HD + half] = rng.normal(0.6, 0.4, size=(half, rank)) * b_scale
                b[h * HD + half: (h + 1) * HD] = rng.normal(-0.5, 0.2, size=(half, rank)) * b_scale
            b = _round_bf16_f32(b)
        else:
            b = _round_bf16_f32(rng.normal(0.0, b_scale / np.sqrt(rank), size=(out_dim, rank)))
        return a, b

    def eval_ref(m):
        with torch.no_grad():
            ids = list(prompt)
            logits0 = m(input_ids=torch.tensor([ids])).logits[0, -1].cpu().numpy().astype(np.float64)
            toks = []
            for _ in range(NEW_TOKENS):
                lg = m(input_ids=torch.tensor([ids])).logits[0, -1]
                t = int(torch.argmax(lg))
                toks.append(t)
                ids.append(t)
                if t in eos:
                    break
            return logits0, toks

    base_ref = _model_with_lora(model, {}, scale)
    base_logits, base_tokens = eval_ref(base_ref)

    lm_hf = "model.language_model."
    peft_pfx = "base_model.model.model.language_model."

    def build_and_save(dir_name: str, spec: list[tuple[int, str, dict]], include_head: bool = False,
                       check_wrong: bool = False):
        peft_tensors: dict[str, np.ndarray] = {}
        hf_adapters: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        targets: set[str] = set()
        for layer, proj, kw in spec:
            o, i = proj_dims[proj]
            a, b = rand_ab(o, i, **kw)
            peft_tensors[f"{peft_pfx}layers.{layer}.{proj}.lora_A.weight"] = a
            peft_tensors[f"{peft_pfx}layers.{layer}.{proj}.lora_B.weight"] = b
            hf_adapters[f"{lm_hf}layers.{layer}.{proj}"] = (a, b)
            targets.add(proj.split(".")[1])
        if include_head:
            a, b = rand_ab(VOCAB, H, b_scale=0.6)
            peft_tensors["base_model.model.lm_head.lora_A.weight"] = a
            peft_tensors["base_model.model.lm_head.lora_B.weight"] = b
            hf_adapters["lm_head"] = (a, b)
            targets.add("lm_head")
        _write_peft_dir(out, dir_name, rank, alpha, peft_tensors, sorted(targets))
        ref_m = _model_with_lora(model, hf_adapters, scale, wrong_unpermuted=False)
        logits, tokens = eval_ref(ref_m)
        entry = {"dir": dir_name, "logits": logits.tolist(), "tokens": tokens}
        if check_wrong:
            wrong_m = _model_with_lora(model, hf_adapters, scale, wrong_unpermuted=True)
            wrong_logits, _ = eval_ref(wrong_m)
            wrong_diff = float(np.max(np.abs(logits - wrong_logits)))
            assert wrong_diff > 0.2, f"{dir_name}: weak RoPE permutation sensitivity ({wrong_diff})"
            entry["wrong_logits"] = wrong_logits.tolist()
            entry["wrong_max_diff"] = wrong_diff
        return entry

    all_projs = list(proj_dims.keys())
    full = build_and_save("peft_muse_full", [(l, p, {}) for l in range(LAYERS) for p in all_projs])
    qk_sliding = build_and_save(
        "peft_muse_qk_sliding",
        [(l, "self_attn.q_proj", {"b_scale": 1.2, "asymmetric_heads": NH}) for l in range(LAYERS) if SLIDING[l]] +
        [(l, "self_attn.k_proj", {"b_scale": 1.2, "asymmetric_heads": NKV}) for l in range(LAYERS) if SLIDING[l]],
        check_wrong=True,
    )
    qk_nope = build_and_save(
        "peft_muse_qk_nope",
        [(l, "self_attn.q_proj", {"b_scale": 1.5, "asymmetric_heads": NH}) for l in range(LAYERS) if not SLIDING[l]] +
        [(l, "self_attn.k_proj", {"b_scale": 1.5, "asymmetric_heads": NKV}) for l in range(LAYERS) if not SLIDING[l]],
        check_wrong=True,
    )
    gate_only = build_and_save(
        "peft_muse_gate_only",
        [(l, "self_attn.gate_proj", {"b_scale": 1.0}) for l in range(LAYERS)],
    )
    head = build_and_save(
        "peft_muse_head",
        [(LAYERS - 1, "self_attn.gate_proj", {"b_scale": 0.6})],
        include_head=True,
    )
    zero_b = build_and_save(
        "peft_muse_zero_b",
        [(l, p, {"zero_b": True}) for l in range(LAYERS) for p in all_projs],
    )
    assert float(np.max(np.abs(np.array(zero_b["logits"]) - base_logits))) == 0.0, "zero_b must match base"

    (out / "golden_muse_glimmer_lora.json").write_text(
        json.dumps({
            "prompt": prompt,
            "base_logits": base_logits.tolist(),
            "base_tokens": base_tokens,
            "full": full,
            "qk_sliding": qk_sliding,
            "qk_nope": qk_nope,
            "gate_only": gate_only,
            "head": head,
            "zero_b": zero_b,
        }),
        encoding="utf-8",
    )


def text_file(path: Path, tensors, special):
    """The model's file: muse-glimmer's keys for these sizes, the vocabulary and the chat template, the tensors."""
    arch = "muse-glimmer"
    w = gguf.GGUFWriter(str(path), arch)
    w.add_name("tiny-muse-glimmer")
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    w.add_block_count(LAYERS)
    w.add_context_length(4096)
    w.add_embedding_length(H)
    w.add_feed_forward_length(INTER)
    w.add_head_count(NH)
    w.add_head_count_kv(NKV)
    w.add_key_length(HD)
    w.add_value_length(HD)
    w.add_rope_freq_base(THETA)
    w.add_float32(f"{arch}.rope.freq_base_swa", THETA)
    w.add_rope_dimension_count(HD)
    w.add_layer_norm_rms_eps(EPS)
    w.add_float32(f"{arch}.final_logit_softcapping", SOFTCAP)
    w.add_float32(f"{arch}.logit_scale", MULT)
    w.add_uint32(f"{arch}.attention.sliding_window", WINDOW)
    w.add_array(f"{arch}.attention.sliding_window_pattern", SLIDING)
    w.add_uint32(f"{arch}.vocab_size", VOCAB)
    b = byte_tokens()
    merged = [b[ord("t")] + b[ord("h")], b[ord("h")] + b[ord("e")]]  # two merges: a tokenizer has some
    reserved = VOCAB - 256 - len(SPECIALS) - len(merged)
    tokens = b + SPECIALS + merged + [f"<|reserved_special_token_{i}|>" for i in range(reserved)]
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "inkling2")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", [1] * 256 + [3] * len(SPECIALS) + [1] * len(merged) + [3] * reserved)
    w.add_array("tokenizer.ggml.merges", [f"{b[ord('t')]} {b[ord('h')]}", f"{b[ord('h')]} {b[ord('e')]}"])
    w.add_uint32("tokenizer.ggml.bos_token_id", special["<|begin_of_text|>"])
    w.add_uint32("tokenizer.ggml.eos_token_id", special["<|end_of_text|>"])
    w.add_uint32("tokenizer.ggml.eot_token_id", special["<|eot|>"])
    w.add_uint32("tokenizer.ggml.padding_token_id", special["<|finetune_right_pad|>"])
    w.add_bool("tokenizer.ggml.add_bos_token", True)
    w.add_string("tokenizer.chat_template", TEMPLATE.read_text(encoding="utf-8"))
    finish(w, tensors)


def vision_file(path: Path, tensors):
    """The projector's file, as llama.cpp's converter writes the real one's keys."""
    w = gguf.GGUFWriter(str(path), "clip")
    w.add_name("tiny-muse-glimmer vision projector")
    w.add_string("general.type", "mmproj")
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    w.add_bool("clip.has_vision_encoder", True)
    w.add_uint32("clip.vision.projection_dim", H)
    w.add_uint32("clip.vision.image_size", SIDE * PATCH * MERGE)
    w.add_uint32("clip.vision.patch_size", PATCH)
    w.add_uint32("clip.vision.embedding_length", V_H)
    w.add_uint32("clip.vision.feed_forward_length", V_INTER)
    w.add_uint32("clip.vision.block_count", V_LAYERS)
    w.add_uint32("clip.vision.attention.head_count", V_HEADS)
    w.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
    w.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-5)
    w.add_uint32("clip.vision.spatial_merge_size", MERGE)
    w.add_bool("clip.use_gelu", True)
    w.add_string("clip.vision.projector_type", "muse-glimmer-1.5")
    finish(w, tensors)


def finish(w, tensors):
    for name, data, typ in tensors:
        if typ is None:
            w.add_tensor(name, data)
        else:
            w.add_tensor(name, data, raw_dtype=typ)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    import sys
    write(Path(sys.argv[1]))
