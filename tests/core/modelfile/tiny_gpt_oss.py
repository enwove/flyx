# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A tiny gpt-oss as llama.cpp's converter lays it out (arch "gpt-oss"), and Hugging Face's own outputs for it.

    tiny_gpt_oss.gguf     4 layers (sliding, full, sliding, full; a window of 8), 4 query heads of 32 over 2 KV heads
                          on a hidden size of 64, 4 experts of 96 (2 a token) in MXFP4, attention and the embedding
                          and head in Q8_0, the router, biases, sinks and norms in float32; YaRN rotary
    golden_gpt_oss.json   transformers' GptOssForCausalLM in float64 on the weights the file holds (every block
                          decoded back into it), greedy: each case's tokens and the smallest margin between the best
                          two logits along them; the cases kept have one of at least MIN_MARGIN, and every router of
                          every position a gap of at least MIN_ROUTER_GAP between the logits of its k-th and (k+1)-th
                          experts (an engine's rounding then moves no token and no expert)
    tiny_gpt_oss_hd64.gguf, golden_gpt_oss_hd64.json
                          the same at gpt-oss's head dimension, 64 (write's hd): the CUDA backend's kernels for a
                          pass's heads of 64 (the attention making q itself, attn_prep's pass kernel) take its passes
    tiny_gpt_oss_wide.gguf
                          the same layout with experts wide enough for mapped expert pages (write_wide: 16 of 512 x
                          512 on a hidden size of 512), no reference beside it: gguf_test holds a split's tokens to
                          full residency's
    tiny_gpt_oss_f32_experts.gguf
                          the same sizes with the experts in float32 beside Q8_0 attention (write_float_experts), no
                          reference: gguf_test holds a fused pass to fusion=0's bits

Its vocabulary: the 256 bytes as GPT-2 writes them, harmony's special tokens, reserved ones up to 512.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import gguf
import numpy as np

from fixture_common import byte_tokens, inputs_digest, quantized

H, LAYERS, NH, NKV, HD, E, TOP_K, INTER, WINDOW, VOCAB = 64, 4, 4, 2, 32, 4, 2, 96, 8, 512
THETA, EPS, FACTOR, ORIG_CTX, BETA_FAST, BETA_SLOW = 150000.0, 1e-5, 32.0, 4096, 32.0, 1.0
SPECIALS = ["<|startoftext|>", "<|endoftext|>", "<|return|>", "<|constrain|>", "<|channel|>", "<|start|>", "<|end|>",
            "<|message|>", "<|call|>"]
MIN_MARGIN, MIN_ROUTER_GAP, NEW_TOKENS, CASES = 0.15, 0.05, 12, 8


def made_from() -> str:
    """What the files are made from (their stamp): this script, fixture_common.py (byte_tokens, quantized) and the
    packages that make them."""
    return inputs_digest(Path(__file__), ("torch", "transformers", "gguf", "numpy"),
                         files=(Path(__file__).resolve().parent / "fixture_common.py",))


def write_all(out: Path):
    write(out)
    write(out, quant=False, stem="gpt_oss_f32")
    write(out, stem="gpt_oss_hd64", hd=64)
    write_wide(out)
    write_float_experts(out)
    # golden_test's prompts for tiny_gpt_oss_hd64.gguf (golden_test ASSET_DIR cuda gpt_oss_plain ...): its default 8-bit
    # inputs round more coarsely than transformers' cases' margins absorb, so the file is held to its own plain
    # decoding, its tree rounds of more than 16 rows included; not after a prompt's long pass, whose kernels round
    # apart from a round's (own_through_passes)
    golden = json.loads((out / "golden_gpt_oss_hd64.json").read_text(encoding="utf-8"))
    cases = [{"prompt": c["prompt"]} for c in golden["cases"]]
    (out / "golden_gpt_oss_plain.json").write_text(json.dumps({"eos": golden["eos"], "plain_only": True,
                                                               "own_through_passes": False, "cases": cases}),
                                                   encoding="utf-8")


def write(out: Path, quant: bool = True, stem: str = "gpt_oss", hd: int = HD):
    """quant False: every tensor float32 (no input rounding anywhere); hd: the heads' dimension.  Skipped where the
    files are there, made from the same inputs (their stamp)."""
    stamp = out / f"tiny_{stem}.stamp"
    digest = made_from()  # before anything is made: an input edited meanwhile makes the files again next time
    if stamp.exists() and stamp.read_text() == digest and (out / f"tiny_{stem}.gguf").exists() and \
            (out / f"golden_{stem}.json").exists():
        return
    import torch
    from transformers import GptOssConfig, GptOssForCausalLM

    torch.set_num_threads(min(4, os.cpu_count() or 1))  # a tiny model's products: more threads only spin
    torch.manual_seed(20261127)
    rng = np.random.default_rng(20261127)
    cfg = GptOssConfig(
        num_hidden_layers=LAYERS, num_local_experts=E, vocab_size=VOCAB, hidden_size=H, intermediate_size=INTER,
        head_dim=hd, num_attention_heads=NH, num_key_value_heads=NKV, sliding_window=WINDOW, rms_norm_eps=EPS,
        num_experts_per_tok=TOP_K, layer_types=["sliding_attention" if i % 2 == 0 else "full_attention"
                                                for i in range(LAYERS)],
        rope_parameters={"rope_type": "yarn", "rope_theta": THETA, "factor": FACTOR,
                         "original_max_position_embeddings": ORIG_CTX, "beta_fast": BETA_FAST,
                         "beta_slow": BETA_SLOW, "truncate": False},
        max_position_embeddings=131072, tie_word_embeddings=False, attention_bias=True)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"  # its loop over the experts (grouped_mm takes no float64)
    model = GptOssForCausalLM(cfg).eval()
    sd = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    def rnd(shape, std):
        return rng.normal(0.0, std, size=shape).astype(np.float32)

    tensors = []  # (gguf name, data, raw dtype or None)

    def put(name, a, typ=None, hf=None, back=None):
        """a into the file (typ: GGML blocks, None: float32), and what the file holds into Hugging Face's tensor hf
        (back: from the file's layout to hf's)."""
        if typ is None:
            held = a.astype(np.float32)
            tensors.append((name, held, None))
        else:
            q, held = quantized(a, typ)
            tensors.append((name, q, typ))
        if hf is not None:
            v = back(held) if back else held
            assert sd[hf].shape == tuple(v.shape), (hf, sd[hf].shape, v.shape)
            sd[hf] = torch.from_numpy(np.ascontiguousarray(v))

    Q8, FP4 = (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.MXFP4) if quant else (None, None)
    put("token_embd.weight", rnd((VOCAB, H), 1.0), Q8, "model.embed_tokens.weight")
    put("output_norm.weight", 1 + rnd((H,), 0.1), None, "model.norm.weight")
    put("output.weight", rnd((VOCAB, H), 4 / np.sqrt(H)), Q8, "lm_head.weight")  # logits far apart
    for i in range(LAYERS):
        b, p = f"blk.{i}.", f"model.layers.{i}."
        put(b + "attn_norm.weight", 1 + rnd((H,), 0.1), None, p + "input_layernorm.weight")
        put(b + "post_attention_norm.weight", 1 + rnd((H,), 0.1), None, p + "post_attention_layernorm.weight")
        for n, rows in (("q", NH * hd), ("k", NKV * hd), ("v", NKV * hd)):
            put(b + f"attn_{n}.weight", rnd((rows, H), 1 / np.sqrt(H)), Q8, p + f"self_attn.{n}_proj.weight")
            put(b + f"attn_{n}.bias", rnd((rows,), 0.2), None, p + f"self_attn.{n}_proj.bias")
        put(b + "attn_output.weight", rnd((H, NH * hd), 1 / np.sqrt(NH * hd)), Q8, p + "self_attn.o_proj.weight")
        put(b + "attn_output.bias", rnd((H,), 0.2), None, p + "self_attn.o_proj.bias")
        put(b + "attn_sinks.weight", rnd((NH,), 1.0), None, p + "self_attn.sinks")
        put(b + "ffn_gate_inp.weight", rnd((E, H), 8 / np.sqrt(H)), None, p + "mlp.router.weight")  # experts apart
        put(b + "ffn_gate_inp.bias", rnd((E,), 0.5), None, p + "mlp.router.bias")
        # Hugging Face's experts: gate_up [E, H, 2 I] with a gate column then its up column, down [E, I, H]
        gate, up = rnd((E, INTER, H), 1 / np.sqrt(H)), rnd((E, INTER, H), 1 / np.sqrt(H))
        down = rnd((E, H, INTER), 1 / np.sqrt(INTER))
        _, gate_h = quantized(gate, FP4)
        _, up_h = quantized(up, FP4)
        put(b + "ffn_gate_exps.weight", gate, FP4)
        put(b + "ffn_up_exps.weight", up, FP4)
        gu = np.empty((E, H, 2 * INTER), np.float32)
        gu[:, :, 0::2] = gate_h.transpose(0, 2, 1)
        gu[:, :, 1::2] = up_h.transpose(0, 2, 1)
        sd[p + "mlp.experts.gate_up_proj"] = torch.from_numpy(gu)
        put(b + "ffn_down_exps.weight", down, FP4, p + "mlp.experts.down_proj", lambda d: d.transpose(0, 2, 1))
        gb, ub = rnd((E, INTER), 0.2), rnd((E, INTER), 0.2)
        put(b + "ffn_gate_exps.bias", gb)
        put(b + "ffn_up_exps.bias", ub)
        gub = np.empty((E, 2 * INTER), np.float32)
        gub[:, 0::2], gub[:, 1::2] = gb, ub
        sd[p + "mlp.experts.gate_up_proj_bias"] = torch.from_numpy(gub)
        put(b + "ffn_down_exps.bias", rnd((E, H), 0.2), None, p + "mlp.experts.down_proj_bias")
    model.load_state_dict(sd)
    model = model.double()
    special = gguf_file(out / f"tiny_{stem}.gguf", tensors, hd)

    eos = [special["<|return|>"], special["<|endoftext|>"], special["<|call|>"]]
    cases = []
    gaps = []  # the routers' smallest k-th to (k+1)-th gap in the last forward
    def router_gap(_module, _inputs, output):
        top = torch.topk(output[0], TOP_K + 1, dim=-1).values  # the router's logits (router_logits, scores, idx)
        gaps.append(float((top[..., TOP_K - 1] - top[..., TOP_K]).min()))
    for layer in model.model.layers:
        layer.mlp.router.register_forward_hook(router_gap)
    with torch.no_grad():
        for n in [int(x) for x in rng.integers(3, 41, size=600)]:
            if len(cases) == CASES:
                break
            prompt = [int(t) for t in rng.integers(0, 256, size=n)]
            ids, margin, gap = list(prompt), float("inf"), float("inf")
            for _ in range(NEW_TOKENS):
                gaps.clear()
                logits = model(torch.tensor([ids])).logits[0, -1]
                gap = min([gap] + gaps)
                top = torch.topk(logits, 2).values
                margin = min(margin, float(top[0] - top[1]))
                t = int(torch.argmax(logits))
                ids.append(t)
                if t in eos:
                    break
            if margin >= MIN_MARGIN and gap >= MIN_ROUTER_GAP:
                cases.append({"prompt": prompt, "tokens": ids[n:], "min_margin": margin, "min_router_gap": gap})
    assert len(cases) == CASES, f"only {len(cases)} cases with a clear margin"
    (out / f"golden_{stem}.json").write_text(json.dumps({"eos": eos, "cases": cases}), encoding="utf-8")
    stamp.write_text(digest)


def gguf_file(path: Path, tensors, hd: int, h: int = H, inter: int = INTER, e: int = E) -> dict:
    """The file at path: gpt-oss's keys for these sizes, the vocabulary, the tensors (name, data, raw dtype or None);
    the special tokens' ids."""
    w = gguf.GGUFWriter(str(path), "gpt-oss")
    w.add_name("tiny-gpt-oss")
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    w.add_block_count(LAYERS)
    w.add_context_length(131072)
    w.add_embedding_length(h)
    w.add_feed_forward_length(inter)
    w.add_head_count(NH)
    w.add_head_count_kv(NKV)
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_layer_norm_rms_eps(EPS)
    w.add_expert_count(e)
    w.add_expert_used_count(TOP_K)
    w.add_uint32("gpt-oss.expert_feed_forward_length", inter)
    w.add_sliding_window(WINDOW)
    w.add_rope_freq_base(THETA)
    w.add_string("gpt-oss.rope.scaling.type", "yarn")
    w.add_float32("gpt-oss.rope.scaling.factor", FACTOR)
    w.add_uint32("gpt-oss.rope.scaling.original_context_length", ORIG_CTX)
    w.add_float32("gpt-oss.rope.scaling.yarn_beta_fast", BETA_FAST)
    w.add_float32("gpt-oss.rope.scaling.yarn_beta_slow", BETA_SLOW)
    b = byte_tokens()
    merged = [b[ord("t")] + b[ord("h")], b[ord("h")] + b[ord("e")]]  # two merges: a tokenizer has some
    tokens = b + SPECIALS + merged + [f"<|reserved_{i}|>" for i in range(VOCAB - 256 - len(SPECIALS) - len(merged))]
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "gpt-4o")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", [1] * 256 + [3] * len(SPECIALS) + [1] * len(merged) +
                [3] * (VOCAB - 256 - len(SPECIALS) - len(merged)))
    w.add_array("tokenizer.ggml.merges", [f"{b[ord('t')]} {b[ord('h')]}", f"{b[ord('h')]} {b[ord('e')]}"])
    special = {t: 256 + i for i, t in enumerate(SPECIALS)}
    w.add_uint32("tokenizer.ggml.bos_token_id", special["<|startoftext|>"])
    w.add_uint32("tokenizer.ggml.eos_token_id", special["<|return|>"])
    w.add_uint32("tokenizer.ggml.padding_token_id", special["<|endoftext|>"])
    for name, data, typ in tensors:
        if typ is None:
            w.add_tensor(name, data)
        else:
            w.add_tensor(name, data, raw_dtype=typ)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return special


WIDE_H, WIDE_E, WIDE_INTER = 512, 16, 512


def write_wide(out: Path):
    """tiny_gpt_oss_wide.gguf: write's layout with experts wide enough for mapped expert pages, its stacked gate|up
    4 MiB of MXFP4 blocks a layer and its down 2 MiB (the VMM granule is 2 MiB; the tiny model's planes are under it,
    which sends their split to the CPU path).  No reference: the tokens of every split are full residency's."""
    write_unreferenced(out, "gpt_oss_wide", 20261201, WIDE_H, WIDE_E, WIDE_INTER, gguf.GGMLQuantizationType.MXFP4)


def write_float_experts(out: Path):
    """tiny_gpt_oss_f32_experts.gguf: write's sizes with its experts in float32, held as rows of bf16, beside Q8_0
    attention (gguf_test's q8_fusion).  No reference."""
    write_unreferenced(out, "gpt_oss_f32_experts", 20261226, H, E, INTER, None)


def write_unreferenced(out: Path, stem: str, seed: int, h: int, e: int, inter: int, experts):
    """tiny_{stem}.gguf: write's layout on a hidden size h, e experts of inter, in the type experts (None: float32),
    every other weight as write quantizes it.  Skipped where the file is there, made from the same inputs."""
    path, stamp = out / f"tiny_{stem}.gguf", out / f"tiny_{stem}.stamp"
    digest = made_from()
    if stamp.exists() and stamp.read_text() == digest and path.exists():
        return
    rng = np.random.default_rng(seed)

    def rnd(shape, std):
        return rng.normal(0.0, std, size=shape).astype(np.float32)

    Q8 = gguf.GGMLQuantizationType.Q8_0
    tensors = []

    def put(name, a, typ=None):
        tensors.append((name, a.astype(np.float32), None) if typ is None else (name, quantized(a, typ)[0], typ))

    put("token_embd.weight", rnd((VOCAB, h), 1.0), Q8)
    put("output_norm.weight", 1 + rnd((h,), 0.1))
    put("output.weight", rnd((VOCAB, h), 4 / np.sqrt(h)), Q8)
    for i in range(LAYERS):
        b = f"blk.{i}."
        put(b + "attn_norm.weight", 1 + rnd((h,), 0.1))
        put(b + "post_attention_norm.weight", 1 + rnd((h,), 0.1))
        for n, rows in (("q", NH * HD), ("k", NKV * HD), ("v", NKV * HD)):
            put(b + f"attn_{n}.weight", rnd((rows, h), 1 / np.sqrt(h)), Q8)
            put(b + f"attn_{n}.bias", rnd((rows,), 0.2))
        put(b + "attn_output.weight", rnd((h, NH * HD), 1 / np.sqrt(NH * HD)), Q8)
        put(b + "attn_output.bias", rnd((h,), 0.2))
        put(b + "attn_sinks.weight", rnd((NH,), 1.0))
        put(b + "ffn_gate_inp.weight", rnd((e, h), 8 / np.sqrt(h)))
        put(b + "ffn_gate_inp.bias", rnd((e,), 0.5))
        put(b + "ffn_gate_exps.weight", rnd((e, inter, h), 1 / np.sqrt(h)), experts)
        put(b + "ffn_up_exps.weight", rnd((e, inter, h), 1 / np.sqrt(h)), experts)
        put(b + "ffn_down_exps.weight", rnd((e, h, inter), 1 / np.sqrt(inter)), experts)
        put(b + "ffn_gate_exps.bias", rnd((e, inter), 0.2))
        put(b + "ffn_up_exps.bias", rnd((e, inter), 0.2))
        put(b + "ffn_down_exps.bias", rnd((e, h), 0.2))
    gguf_file(path, tensors, HD, h, inter, e)
    stamp.write_text(digest)
