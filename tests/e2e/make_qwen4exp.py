# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Tiny text checkpoints with the Hugging Face eager model as an independent logits oracle."""

import json
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from tokenizers.pre_tokenizers import ByteLevel
from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python" / "reference"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core" / "modelfile"))
from flyx_ref.qwen4exp import logits as reference_logits, plain_logits, q8_inputs
from make_gguf import F8_E4M3, _retype, e4m3_codes, nvfp4_blocks


def _add_mtp_block(w, block_idx, H, C, R, D, I, vocab, rng, include_unused_indexer=True, heads=2, kv_heads=1,
                   experts=4, index_heads=2, index_dim=None, nvfp4=False, shared_gate_2d=False):
    p = f"blk.{block_idx}."
    W = C * H

    def add_mat(name, shape, scale=0.08):
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        if nvfp4 and len(shape) == 3:
            _write_nvfp4(w, name, arr)
        else:
            w.add_tensor(name, arr)

    def add_norm(name, n, mean=1.0, sd=0.1):
        arr = (mean + rng.standard_normal((n,)) * sd).astype(np.float32)
        w.add_tensor(name, arr)

    def add_hc(prefix, with_inject):
        add_norm(prefix + "norm.weight", W)
        add_mat(prefix + "down.weight", (R, W), W ** -0.5)
        add_mat(prefix + "up.weight", (W, R), R ** -0.5)
        if with_inject:
            add_mat(prefix + "inject.weight", (C, W), W ** -0.5)

    add_norm(p + "nextn.enorm.weight", H)
    add_norm(p + "nextn.hnorm.weight", W)
    add_mat(p + "nextn.eh_proj.weight", (H, 2 * H), (2 * H) ** -0.5)
    add_hc(p + "nextn.hc_head_", False)
    add_hc(p + "hc_attn_", True)
    add_hc(p + "hc_ffn_", True)

    add_mat(p + "attn_q.weight", (2 * heads * D, H), H ** -0.5)
    add_mat(p + "attn_k.weight", (kv_heads * D, H), H ** -0.5)
    add_mat(p + "attn_v.weight", (kv_heads * D, H), H ** -0.5)
    add_mat(p + "attn_output.weight", (H, heads * D), (heads * D) ** -0.5)
    add_norm(p + "attn_q_norm.weight", D)
    add_norm(p + "attn_k_norm.weight", D)
    if include_unused_indexer:
        dim = D if index_dim is None else index_dim
        add_mat(p + "indexer.q_proj.weight", (index_heads * dim, H), H ** -0.5)
        add_mat(p + "indexer.k_proj.weight", (dim, H), H ** -0.5)
        add_norm(p + "indexer.q_norm.weight", dim)
        add_norm(p + "indexer.k_norm.weight", dim)

    if not experts:  # a dense FFN's, which the caller adds
        return
    add_mat(p + "ffn_gate_inp.weight", (experts, H), H ** -0.5)
    add_mat(p + "ffn_gate_exps.weight", (experts, I, H), H ** -0.5)
    add_mat(p + "ffn_up_exps.weight", (experts, I, H), H ** -0.5)
    add_mat(p + "ffn_down_exps.weight", (experts, H, I), I ** -0.5)
    add_mat(p + "ffn_gate_shexp.weight", (I, H), H ** -0.5)
    add_mat(p + "ffn_up_shexp.weight", (I, H), H ** -0.5)
    add_mat(p + "ffn_down_shexp.weight", (H, I), I ** -0.5)
    if shared_gate_2d:
        add_mat(p + "ffn_gate_inp_shexp.weight", (1, H), 0.1)
    else:
        add_norm(p + "ffn_gate_inp_shexp.weight", H, mean=0.0, sd=0.1)


def _write_nvfp4(w, name, arr):
    raw = nvfp4_blocks(arr.reshape(-1, arr.shape[-1])).reshape(*arr.shape[:-1], -1)
    w.add_tensor(name, raw, raw_dtype=gguf.GGMLQuantizationType.NVFP4)


def write_fixture(out, ple, mixed=False, mmq=False, embedded_mtp=False, wide=False, nvfp4=False, official_moe=False,
                  long_ctx=0):
    """long_ctx: the same file under stem + "_long" with that context length (the weights have no length of their
    own): a context that an MTP layer's ring of slots goes round."""
    torch.manual_seed(31415)
    H, C, D, I, R = 64, 4, 32, 64, 16
    E, K = 4, 2
    if official_moe:
        H, I, E, K = 256, 64, 512, 10
    elif wide:
        # Mapped expert pages: every expert plane past the driver's 2 MiB mapping granularity (32 experts of 256 x 512,
        # Q8_0 gate and down 4.5 MB, Q4_0 up 2.4 MB; NVFP4 uses 64 experts so its 4 MiB payload spans 2 granules).
        # No logits oracle: the test compares placements of one engine.
        H, I, E, K = 512, 256, 64 if nvfp4 else 32, 4
    tokens = sorted(ByteLevel.alphabet()) + [
        "aa",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|im_end|>",
        "<|endoftext|>",
    ]
    img_tok = tokens.index("<|image_pad|>")
    eos = len(tokens) - 1
    nk, nv = 2, 4
    cfg = Qwen4ExpTextConfig(
        vocab_size=len(tokens),
        hidden_size=H,
        hc_count=C,
        hc_lowrank=R,
        head_dim=D,
        num_hidden_layers=2,
        full_attention_interval=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        linear_key_head_dim=D,
        linear_value_head_dim=D,
        linear_num_key_heads=nk,
        linear_num_value_heads=nv,
        num_experts=E,
        num_experts_per_tok=K,
        moe_intermediate_size=I,
        shared_expert_intermediate_size=I,
        max_position_embeddings=128,
        output_gate_type="sigmoid",
        eos_token_id=eos,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000.0,
            partial_rotary_factor=0.5,
            mrope_section=[3, 3, 2],
            mrope_interleaved=True,
        ),
        ple_layer_ids=[1] if ple else [],
        ple_embed_dim=4 * 160 if mixed else H,
        heads_per_ngram=2,
        ngram_vocab_size_base=97,
        make_ngram_vocab_size_divisible_by=32,
        split_ngram_parts=1,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=D,
        indexer_compress_ratio=4,
        indexer_budget=8 if ple else 128,
    )
    cfg._attn_implementation = "eager"
    model = Qwen4ExpForCausalLM(cfg).cpu().eval()
    with torch.no_grad():
        for name, v in model.named_parameters():
            if v.ndim > 1:
                v.normal_(0.0, v.shape[-1] ** -0.5)
            elif name.endswith("norm.weight") and ".linear_attn." not in name:
                v.normal_(0.0, 0.13)
            v.copy_(v.bfloat16().float())
        # ReLU makes exact zero-score ties common for two random query heads. Opposite
        # heads give distinct absolute scores for the cross-platform Transformers oracle.
        # The dedicated selection test exercises the engine's chronological tie policy.
        index_qk = model.model.layers[1].self_attn.indexer.index_qk_proj.weight
        index_qk[D : 2 * D].copy_(-index_qk[:D])
    if official_moe:
        stem = "qwen4exp_official_moe"
    elif embedded_mtp:
        stem = "qwen4exp_embedded_mtp_long" if long_ctx else "qwen4exp_embedded_mtp"
    elif wide:
        stem = "qwen4exp_nvfp4" if nvfp4 else "qwen4exp_wide"
    else:
        stem = "qwen4exp_mmq" if mmq else "qwen4exp_mixed" if mixed else "qwen4exp_parent" if ple else "qwen4exp_coder"
    w = gguf.GGUFWriter(out / (stem + ".gguf"), "qwen4exp")
    w.add_quantization_version(2)
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen35")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", [1] * (len(tokens) - 5) + [3, 3, 3, 3, 3])
    w.add_array("tokenizer.ggml.merges", ["a a"])
    w.add_uint32("tokenizer.ggml.eos_token_id", eos - 1)
    w.add_uint32("tokenizer.ggml.bos_token_id", eos)

    def integer(k, v):
        w.add_uint32("qwen4exp." + k, v)

    def array(k, v):
        w.add_key_value("qwen4exp." + k, v, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)

    for k, v in {
        "embedding_length": H,
        "context_length": long_ctx or 128,
        "block_count": 3 if embedded_mtp else 2,
        "full_attention_interval": 2,
        "hyper_connection.count": C,
        "hyper_connection.low_rank": R,
        "ssm.group_count": nk,
        "ssm.time_step_rank": nv,
        "ssm.state_size": D,
        "ssm.inner_size": nv * D,
        "ssm.conv_kernel": 4,
        "attention.head_count": 2,
        "attention.head_count_kv": 1,
        "attention.key_length": D,
        "attention.value_length": D,
        "rope.dimension_count": D // 2,
        "attention.indexer.head_count": 2,
        "attention.indexer.key_length": D,
        "attention.indexer.top_k": 8,
        "expert_count": E,
        "expert_used_count": K,
        "expert_feed_forward_length": I,
        "expert_shared_feed_forward_length": I,
    }.items():
        integer(k, v)
    if embedded_mtp:
        integer("nextn_predict_layers", 1)
    w.add_float32("qwen4exp.rope.freq_base", 10000.0)
    ratios = [0, 4 if ple or official_moe else 0]
    if embedded_mtp:
        ratios.append(4 if official_moe else 0)
    array("attention.compress_ratios", ratios)
    array("rope.dimension_sections", [3, 3, 2, 0])

    def tensor(name, v):
        w.add_tensor(name, v.detach().float().contiguous().numpy())

    def quantized(name, value, dtype):
        raw = gguf.quants.quantize(value.detach().contiguous().numpy(), dtype)
        w.add_tensor(name, raw, raw_dtype=dtype)
        with torch.no_grad():
            value.copy_(torch.from_numpy(gguf.quants.dequantize(raw, dtype)))

    fp8_names = []

    def fp8(prefix, value, g):
        # g: one scale ([1]) or one an expert ([E], the leading dimension's), float32 as the file keeps it.
        g = np.asarray(g, np.float32).astype(np.float64)
        per = g.reshape(-1, *([1] * (value.dim() - 1))) if g.size > 1 else g
        codes = e4m3_codes(value.detach().double().numpy() / per)
        w.add_tensor(prefix + ".weight", codes.view(np.int8), raw_dtype=gguf.GGMLQuantizationType.I8)
        w.add_tensor(prefix + ".scale", g.reshape(-1).astype(np.float32))
        fp8_names.append(prefix + ".weight")
        e, m = (codes.astype(np.int64) >> 3) & 0xF, (codes & 7).astype(np.float64)
        mag = np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e - 7))
        with torch.no_grad():
            value.copy_(torch.from_numpy(np.where(codes & 0x80, -mag, mag) * per))

    def hc(prefix, block):
        tensor(prefix + "norm.weight", 1 + block.hc_norm.weight)
        tensor(prefix + "down.weight", block.input_mix_weight_down.weight)
        tensor(prefix + "up.weight", block.input_mix_weight_up.weight)
        if block.block_inject_weight is not None:
            tensor(prefix + "inject.weight", block.block_inject_weight.weight)

    tensor("token_embd.weight", model.model.embed_tokens.weight)
    tensor("output.weight", model.lm_head.weight)
    hc("output_hc_", model.model.hyper_connection_mixer)
    for i, layer in enumerate(model.model.layers):
        p = f"blk.{i}."
        hc(p + "hc_attn_", layer.attn_hyper_connection)
        hc(p + "hc_ffn_", layer.mlp_hyper_connection)
        f = layer.mlp
        tensor(p + "ffn_gate_inp.weight", f.gate.weight)
        gate, up = f.experts.gate_up_proj.chunk(2, dim=1)
        if official_moe:
            for name, val in (("ffn_gate_exps.weight", gate), ("ffn_up_exps.weight", up)):
                _write_nvfp4(w, p + name, val.detach().contiguous().numpy())
        elif wide and nvfp4:
            if i == 0:
                nv4 = gguf.GGMLQuantizationType.NVFP4
                for name, val in (("ffn_gate_exps.weight", gate), ("ffn_up_exps.weight", up)):
                    arr = val.detach().float().contiguous().numpy()
                    raw = nvfp4_blocks(arr.reshape(-1, arr.shape[-1])).reshape(arr.shape[0], arr.shape[1], -1)
                    w.add_tensor(p + name, raw, raw_dtype=nv4)
            else:
                q8 = gguf.GGMLQuantizationType.Q8_0
                quantized(p + "ffn_gate_exps.weight", gate, q8)
                quantized(p + "ffn_up_exps.weight", up, q8)
        elif wide:
            q8, q4 = gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.Q4_0
            quantized(p + "ffn_gate_exps.weight", gate, q8)
            quantized(p + "ffn_up_exps.weight", up, q4 if i == 0 else q8)
        elif mixed and i == 0:
            # mmq: a type the 64-row prompt kernel takes, the gate and up stored apart (prompt passes of 19 rows).
            gate_type = gguf.GGMLQuantizationType.MXFP4 if mmq else gguf.GGMLQuantizationType.Q8_0
            up_type = gguf.GGMLQuantizationType.MXFP4 if mmq else gguf.GGMLQuantizationType.Q4_0
            quantized(p + "ffn_gate_exps.weight", gate, gate_type)
            quantized(p + "ffn_up_exps.weight", up, up_type)
        elif not ple and i == 1:
            tensor(p + "ffn_gate_up_exps.weight", f.experts.gate_up_proj)
        else:
            tensor(p + "ffn_gate_exps.weight", gate)
            tensor(p + "ffn_up_exps.weight", up)
        if mixed and i == 0:
            # F8_E4M3 experts, their values / g stored and g as NAME.scale, one an expert ([E]). Not powers of two:
            # a scale applied before the bf16 rounding of the values or after it then gives other products.
            E = f.experts.down_proj.shape[0]
            fp8(p + "ffn_down_exps", f.experts.down_proj, [0.0137 * (1 + 0.11 * e) for e in range(E)])
        elif official_moe:
            _write_nvfp4(w, p + "ffn_down_exps.weight", f.experts.down_proj.detach().contiguous().numpy())
        elif wide and nvfp4 and i == 0:
            arr = f.experts.down_proj.detach().float().contiguous().numpy()
            raw = nvfp4_blocks(arr.reshape(-1, arr.shape[-1])).reshape(arr.shape[0], arr.shape[1], -1)
            w.add_tensor(p + "ffn_down_exps.weight", raw, raw_dtype=gguf.GGMLQuantizationType.NVFP4)
        elif wide:
            quantized(p + "ffn_down_exps.weight", f.experts.down_proj, gguf.GGMLQuantizationType.Q8_0)
        else:
            tensor(p + "ffn_down_exps.weight", f.experts.down_proj)
        for key in ("gate", "up", "down"):
            tensor(p + "ffn_" + key + "_shexp.weight", getattr(f.shared_expert, key + "_proj").weight)
        tensor(p + "ffn_gate_inp_shexp.weight", f.shared_expert_gate.weight.flatten())
        if i == 0:
            g = layer.linear_attn
            # GGUF tiles value heads across key heads, while Transformers groups them by key.
            heads = torch.arange(nv).reshape(nk, nv // nk).T.flatten()
            features = (heads[:, None] * D + torch.arange(D)).flatten()
            qk = torch.arange(2 * nk * D)
            channels = torch.cat((qk, qk.numel() + features))
            for k, v in {
                "attn_qkv.weight": g.in_proj_qkv.weight[channels],
                "attn_gate.weight": g.in_proj_z.weight[features],
                "ssm_beta.weight": g.in_proj_b.weight[heads],
                "ssm_alpha.weight": g.in_proj_a.weight[heads],
                "ssm_out.weight": g.out_proj.weight[:, features],
                "ssm_conv1d.weight": g.conv1d.weight[channels, 0],
                "ssm_a": -g.A_log[heads].exp(),
                "ssm_norm.weight": g.norm.weight,
                "ssm_dt.bias": g.dt_bias[heads],
            }.items():
                tensor(p + k, v)
        else:
            a = layer.self_attn
            for k in ("q", "k", "v", "o"):
                tensor(p + "attn_" + ("output" if k == "o" else k) + ".weight", getattr(a, k + "_proj").weight)
            for k in ("q", "k"):
                tensor(p + "attn_" + k + "_norm.weight", 1 + getattr(a, k + "_norm").weight)
                tensor(p + "indexer." + k + "_norm.weight", 1 + getattr(a.indexer, k + "_layernorm").weight)
            q, k = a.indexer.index_qk_proj.weight.split([2 * D, D])
            tensor(p + "indexer.q_proj.weight", q)
            tensor(p + "indexer.k_proj.weight", k)
        if layer.ple is not None:
            b = layer.ple
            e = b.ple_embedding
            for key, v in {
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "conv_kernel": 4,
                "eos_token_id": eos,
                "image_token_id": img_tok,
            }.items():
                integer("ple." + key, v)
            table = e.ngram_embedding.weight
            integer("embedding_length_per_layer_input", table.shape[1])
            array("ple.layers", [i])
            for k, v in {
                "layer_multipliers": e.layer_multipliers,
                "head_vocab_sizes": e.ngram_heads_vocab_sizes,
                "head_offsets": e.ngram_heads_offsets,
            }.items():
                array("ple." + k, v.tolist())
            if mixed:
                # Five IQ4_NL blocks per row; every block exercises both halves of the codebook.
                rows, width = table.shape
                blocks = np.empty((rows * (width // 32), 18), dtype=np.uint8)
                index = np.arange(len(blocks))
                scales = ((1 + index % 7) / 8192).astype("<f2")
                blocks[:, :2] = scales.view(np.uint8).reshape(-1, 2)
                lo = (index[:, None] + np.arange(16)) % 16
                blocks[:, 2:] = lo | ((15 - lo) << 4)
                raw = blocks.reshape(rows, -1)
                dtype = gguf.GGMLQuantizationType.IQ4_NL
                w.add_tensor("per_layer_token_embd.weight", raw, raw_dtype=dtype)
                with torch.no_grad():
                    table.copy_(torch.from_numpy(gguf.quants.dequantize(raw, dtype)))
            else:
                tensor("per_layer_token_embd.weight", table)
            for k in ("key", "value"):
                tensor(p + "ple_" + k + ".weight", getattr(b, k + "_proj").weight)
            for k in ("key", "query", "conv"):
                tensor(p + "ple_norm_" + k + ".weight", 1 + getattr(b, "norm_" + k).weight)
            tensor(p + "ple_conv1d.weight", b.conv1d.weight[:, 0])
    if embedded_mtp:
        _add_mtp_block(w, 2, H, C, R, D, I, len(tokens), np.random.default_rng(7001), experts=E, nvfp4=official_moe)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    if fp8_names:
        _retype(out / (stem + ".gguf"), fp8_names, F8_E4M3)
    if embedded_mtp or wide:
        return len(tokens)
    prompt = [42, 43, 44, 2, 57, 8, 11, 32, 7, 13, 39, 81, 49, 0, 28, 34, 12, eos, 42]
    if mixed:
        # Both packed projections take q8 inputs. The router and shared expert still see x.
        model.model.layers[0].mlp.experts.register_forward_pre_hook(
            lambda _, args: (q8_inputs(args[0]), *args[1:])
        )
    with torch.inference_mode():
        logits = model(torch.tensor([prompt]), use_cache=False).logits[0]
    reference = reference_logits(model, prompt, (0,) if mixed else ())
    torch.testing.assert_close(reference, logits.double(), atol=2e-4, rtol=0)
    golden = {"prompt": prompt, "logits": logits.tolist(), "reference64": reference.tolist()}
    (out / (stem + ".json")).write_text(json.dumps(golden), encoding="utf-8")
    return len(tokens)


QWEN4_MARKERS = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]


class _Tensors:
    """Tensors as GGUFWriter.add_tensor takes them, kept to be written into several files."""

    def __init__(self):
        self.items = []

    def add_tensor(self, name, value, raw_dtype=None):
        self.items.append((name, value, raw_dtype))


def _write_gguf(path, arch, keys, tensors, tokenizer=None, split=None):
    """keys: (kind, name, value), the name without the architecture's prefix; tokenizer: a function writing the
    tokenizer's keys; split: (number, count, all tensors) for a split's file."""
    w = gguf.GGUFWriter(path, arch)
    if split is None or split[0] == 0:
        w.add_quantization_version(2)
        for kind, k, v in keys:
            name = arch + "." + k
            if kind == "u32":
                w.add_uint32(name, v)
            elif kind == "f32":
                w.add_float32(name, v)
            elif kind == "str":
                w.add_string(name, v)
            elif kind == "bool":
                w.add_bool(name, v)
            elif kind == "bool_arr":
                w.add_key_value(name, v, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.BOOL)
            else:
                w.add_key_value(name, v, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
        if tokenizer:
            tokenizer(w)
    if split is not None:
        w.add_uint16("split.no", split[0])
        w.add_uint16("split.count", split[1])
        w.add_int32("split.tensors.count", split[2])
    for name, value, raw in tensors:
        w.add_tensor(name, value, raw_dtype=raw)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _merged(tensors, gdn_layers):
    """The tensors as llama.cpp's converter merges them (#31028, #32102): a GDN layer's attn_qkv and attn_gate, its
    ssm_beta and ssm_alpha, and every block's hyper-connection down and inject, each pair one matrix of their rows."""
    by_name = {name: (value, raw) for name, value, raw in tensors}
    pairs = []
    for blk in sorted({int(n.split(".")[1]) for n in by_name if n.startswith("blk.")}):
        p = f"blk.{blk}."
        if blk in gdn_layers:
            pairs.append((p + "attn_qkv_gate.weight", p + "attn_qkv.weight", p + "attn_gate.weight"))
            pairs.append((p + "ssm_beta_alpha.weight", p + "ssm_beta.weight", p + "ssm_alpha.weight"))
        for hc in ("hc_attn_", "hc_ffn_"):
            pairs.append((p + hc + "down_inject.weight", p + hc + "down.weight", p + hc + "inject.weight"))
    merged_of = {a: (m, a, b) for m, a, b in pairs}
    parts = {b for _, _, b in pairs}
    out = []
    for name, value, raw in tensors:
        if name in parts:
            continue
        if name in merged_of:
            m, a, b = merged_of[name]
            out.append((m, np.concatenate([by_name[a][0], by_name[b][0]], axis=0), None))
        else:
            out.append((name, value, raw))
    return out


def _as_blocks(tensors, dtype=gguf.GGMLQuantizationType.Q8_0):
    """The tensors with every matrix as GGML blocks of `dtype`, as a quantized release stores them (the embedding, the
    PLE table and the head too); float32 stay what blocks do not hold (vectors, a convolution's taps) and the routers
    (ffn_gate_inp, the shared expert's gate), which a release keeps."""
    res = []
    for name, value, raw in tensors:
        v = np.asarray(value)
        if raw is None and v.ndim >= 2 and v.shape[-1] % 32 == 0 and "ffn_gate_inp" not in name:
            res.append((name, gguf.quants.quantize(np.ascontiguousarray(v, np.float32), dtype), dtype))
        else:
            res.append((name, value, raw))
    return res


def _write_qwen4_variants(out, stem, keys, apart, merged, gdn_layers, tokenizer):
    """The Qwen4 fixture's other files: its merged and separate matrices as Q8_0 blocks (llama-quantize keeps a merged
    matrix's rows; Q8_0 blocks never cross one), which must give the same bits; files a load refuses (both layouts at
    once, a merged matrix of other rows, YaRN, an unknown gate activation); and the target without its MTP layer beside
    that layer in a file under qwen4exp's name (the alias's companion)."""
    q8 = gguf.GGMLQuantizationType.Q8_0
    merged_names = {"attn_qkv_gate", "ssm_beta_alpha", "hc_attn_down_inject", "hc_ffn_down_inject"}
    part_names = {"attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "hc_attn_down", "hc_attn_inject", "hc_ffn_down",
                  "hc_ffn_inject"}

    def quantized(items, names):
        res = []
        for name, value, raw in items:
            short = name.split(".")[-2] if name.startswith("blk.") else ""
            if short in names and raw is None:
                res.append((name, gguf.quants.quantize(np.ascontiguousarray(value, np.float32), q8), q8))
            else:
                res.append((name, value, raw))
        return res

    _write_gguf(out / "qwen4_q8.gguf", "qwen4moe", keys, quantized(merged, merged_names), tokenizer)
    _write_gguf(out / "qwen4_q8_exp.gguf", "qwen4exp", keys, quantized(apart, part_names), tokenizer)
    extra = [x for x in apart if x[0] == "blk.0.attn_qkv.weight"]
    _write_gguf(out / "qwen4_bad_both.gguf", "qwen4moe", keys, merged + extra, tokenizer)
    short = [(n, v[:-1] if n == "blk.0.attn_qkv_gate.weight" else v, r) for n, v, r in merged]
    _write_gguf(out / "qwen4_bad_rows.gguf", "qwen4moe", keys, short, tokenizer)
    bad_rope = keys + [("str", "rope.scaling.type", "linear"), ("f32", "rope.scaling.factor", 4.0)]
    _write_gguf(out / "qwen4_bad_rope.gguf", "qwen4moe", bad_rope, merged, tokenizer)
    bad_yarn = keys + [("str", "rope.scaling.type", "yarn"), ("f32", "rope.scaling.factor", 1.0),
                       ("u32", "rope.scaling.original_context_length", 32)]
    _write_gguf(out / "qwen4_bad_yarn_factor.gguf", "qwen4moe", bad_yarn, merged, tokenizer)
    _write_gguf(out / "qwen4_bad_gate.gguf", "qwen4moe", keys + [("str", "ssm.output_gate_type", "gelu")], merged,
                tokenizer)

    def without(ks, names):
        return [k for k in ks if k[1] not in names]

    trunk_keys = without(keys, {"block_count", "nextn_predict_layers", "attention.compress_ratios"})
    trunk_keys += [("u32", "block_count", 4), ("arr", "attention.compress_ratios", [0, 0, 0, 4])]
    _write_gguf(out / (stem + "-no-mtp.gguf"), "qwen4moe", trunk_keys,
                [x for x in merged if not x[0].startswith("blk.4.")], tokenizer)
    mtp_keys = [k for k in keys if not k[1].startswith("ple.") and k[1] != "embedding_length_per_layer_input"]
    mtp_keys.append(("bool", "nextn_shared_target_tensors", True))
    _write_gguf(out / ("mtp-" + stem + ".gguf"), "qwen4exp", mtp_keys, [x for x in apart if x[0].startswith("blk.4.")])


def write_qwen4(out, gate="sigmoid", stem="qwen4_moe", budget=8, interval=4, yarn=None):
    """Qwen4-35B-A3B's shape scaled down (Qwen/Qwen4-35B-A3B-1118, served as qwen4_exp by sgl-project/sglang#54234;
    its dimensions from the SGLang and aiter PRs): three GDN layers to one QSA layer, 16 query heads over 2 K/V heads,
    partial rotary 0.25, a hyper-connection rank other than Flash-Next's, 8 of 16 routed experts and a shared one, PLE
    on layer 2 (one-indexed, as the config counts) with 16 heads of 128-wide rows, an MTP layer in the file, and
    Qwen4Tokenizer's think and tool markers as special tokens.  Written as llama.cpp's converter writes it from an
    unquantized checkpoint (its name for the release, qwen4moe, and the matrices that read one input merged); for the
    sigmoid gate also as the qwen4exp file of the same weights with them apart, which must give the same logits, and
    as the PLE-less and PLE-only files of llama.cpp's --no-ple / --ple-only (#31185), whole and as a split in three
    whose third file holds the table alone (qwen4_split/, and qwen4_split_partial/ without that file).  budget: the
    indexer's tokens; past 8, a 120-token prompt (qwen4_wide: 16 groups kept, the first 67 positions attending to every
    one before them, a boundary past a round's 16 rows).  interval: full_attention_interval (2 puts a GDN+PLE layer
    and a second QSA layer after the first QSA layer so its outputs flow into later layers' states)."""
    torch.manual_seed(27182)
    ctx = 1024 if yarn else (128 if budget <= 8 else 256)
    theta = float(yarn["rope_theta"]) if yarn and "rope_theta" in yarn else 10000000.0
    H, C, R, D, I, E, DI = 64, 4, 32, 64, 32, 16, 32
    nk, nv, dk = 2, 4, 32
    ple_idx = 1 if (1 + 1) % interval != 0 else 2
    tokens = sorted(ByteLevel.alphabet()) + ["aa", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    tokens += QWEN4_MARKERS + ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    img_tok = tokens.index("<|image_pad|>")
    first_special = tokens.index("<|vision_start|>")
    eos = len(tokens) - 1
    rope_params = dict(
        rope_type="yarn" if yarn else "default",
        rope_theta=theta,
        partial_rotary_factor=0.25,
        mrope_section=[3, 3, 2],
        mrope_interleaved=True,
    )
    if yarn:
        rope_params.update(
            factor=float(yarn["factor"]),
            original_max_position_embeddings=int(yarn["original_max_position_embeddings"]),
            beta_fast=float(yarn.get("beta_fast", 32.0)),
            beta_slow=float(yarn.get("beta_slow", 1.0)),
        )
        if "truncate" in yarn:
            rope_params["truncate"] = bool(yarn["truncate"])
    cfg = Qwen4ExpTextConfig(
        vocab_size=len(tokens),
        hidden_size=H,
        hc_count=C,
        hc_lowrank=R,
        head_dim=D,
        num_hidden_layers=4,
        full_attention_interval=interval,
        num_attention_heads=16,
        num_key_value_heads=2,
        linear_key_head_dim=dk,
        linear_value_head_dim=dk,
        linear_num_key_heads=nk,
        linear_num_value_heads=nv,
        num_experts=E,
        num_experts_per_tok=8,
        moe_intermediate_size=I,
        shared_expert_intermediate_size=I,
        max_position_embeddings=ctx,
        output_gate_type=gate,
        eos_token_id=eos,
        rope_parameters=rope_params,
        ple_layer_ids=[ple_idx + 1],
        ple_embed_dim=16 * 128,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=97,
        make_ngram_vocab_size_divisible_by=32,
        split_ngram_parts=1,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=DI,
        indexer_compress_ratio=4,
        indexer_budget=budget,
    )
    cfg._attn_implementation = "eager"
    model = Qwen4ExpForCausalLM(cfg).cpu().eval()
    with torch.no_grad():
        for name, v in model.named_parameters():
            if v.ndim > 1:
                v.normal_(0.0, v.shape[-1] ** -0.5)
            elif name.endswith("norm.weight") and ".linear_attn." not in name:
                v.normal_(0.0, 0.13)
            v.copy_(v.bfloat16().float())
        # Opposite pairs of indexer heads: a group's score is |a| + |b|, no exact zero ties for the oracle.
        for layer in model.model.layers:
            if layer.layer_type != "linear_attention":
                index_qk = layer.self_attn.indexer.index_qk_proj.weight
                index_qk[DI : 2 * DI].copy_(-index_qk[:DI])
                index_qk[3 * DI : 4 * DI].copy_(-index_qk[2 * DI : 3 * DI])

    keys = [("u32", k, v) for k, v in {
        "embedding_length": H,
        "context_length": ctx,
        "block_count": 5,
        "nextn_predict_layers": 1,
        "full_attention_interval": interval,
        "hyper_connection.count": C,
        "hyper_connection.low_rank": R,
        "ssm.group_count": nk,
        "ssm.time_step_rank": nv,
        "ssm.state_size": dk,
        "ssm.inner_size": nv * dk,
        "ssm.conv_kernel": 4,
        "attention.head_count": 16,
        "attention.head_count_kv": 2,
        "attention.key_length": D,
        "attention.value_length": D,
        "rope.dimension_count": D // 4,
        "attention.indexer.head_count": 4,
        "attention.indexer.key_length": DI,
        "attention.indexer.top_k": budget,
        "expert_count": E,
        "expert_used_count": 8,
        "expert_feed_forward_length": I,
        "expert_shared_feed_forward_length": I,
    }.items()]
    keys += [("f32", "rope.freq_base", theta), ("f32", "attention.layer_norm_rms_epsilon", 1e-6)]
    ratios = [4 if (i + 1) % interval == 0 else 0 for i in range(4)] + [4]
    keys += [("arr", "attention.compress_ratios", ratios), ("arr", "rope.dimension_sections", [3, 3, 2, 0])]
    if yarn:
        keys += [
            ("str", "rope.scaling.type", "yarn"),
            ("f32", "rope.scaling.factor", float(yarn["factor"])),
            ("u32", "rope.scaling.original_context_length", int(yarn["original_max_position_embeddings"])),
            ("f32", "rope.scaling.yarn_beta_fast", float(yarn.get("beta_fast", 32.0))),
            ("f32", "rope.scaling.yarn_beta_slow", float(yarn.get("beta_slow", 1.0))),
        ]
        if "truncate" in yarn:
            keys.append(("bool", "rope.scaling.yarn_truncate", bool(yarn["truncate"])))
    if gate != "sigmoid":
        keys.append(("str", "ssm.output_gate_type", gate))

    def tokenizer(w):
        w.add_string("tokenizer.ggml.model", "gpt2")
        w.add_string("tokenizer.ggml.pre", "qwen35")
        w.add_array("tokenizer.ggml.tokens", tokens)
        w.add_array("tokenizer.ggml.token_type", [1] * first_special + [3] * (len(tokens) - first_special))
        w.add_array("tokenizer.ggml.merges", ["a a"])
        w.add_uint32("tokenizer.ggml.eos_token_id", eos - 1)
        w.add_uint32("tokenizer.ggml.bos_token_id", eos)

    t = _Tensors()

    def tensor(name, v):
        t.add_tensor(name, v.detach().float().contiguous().numpy())

    def hc(prefix, block):
        tensor(prefix + "norm.weight", 1 + block.hc_norm.weight)
        tensor(prefix + "down.weight", block.input_mix_weight_down.weight)
        tensor(prefix + "up.weight", block.input_mix_weight_up.weight)
        if block.block_inject_weight is not None:
            tensor(prefix + "inject.weight", block.block_inject_weight.weight)

    tensor("token_embd.weight", model.model.embed_tokens.weight)
    tensor("output.weight", model.lm_head.weight)
    hc("output_hc_", model.model.hyper_connection_mixer)
    gdn_layers = []
    for i, layer in enumerate(model.model.layers):
        p = f"blk.{i}."
        hc(p + "hc_attn_", layer.attn_hyper_connection)
        hc(p + "hc_ffn_", layer.mlp_hyper_connection)
        f = layer.mlp
        tensor(p + "ffn_gate_inp.weight", f.gate.weight)
        gate_w, up_w = f.experts.gate_up_proj.chunk(2, dim=1)
        tensor(p + "ffn_gate_exps.weight", gate_w)
        tensor(p + "ffn_up_exps.weight", up_w)
        tensor(p + "ffn_down_exps.weight", f.experts.down_proj)
        for k in ("gate", "up", "down"):
            tensor(p + "ffn_" + k + "_shexp.weight", getattr(f.shared_expert, k + "_proj").weight)
        tensor(p + "ffn_gate_inp_shexp.weight", f.shared_expert_gate.weight.flatten())
        if layer.layer_type == "linear_attention":
            gdn_layers.append(i)
            g = layer.linear_attn
            heads = torch.arange(nv).reshape(nk, nv // nk).T.flatten()
            features = (heads[:, None] * dk + torch.arange(dk)).flatten()
            qk = torch.arange(2 * nk * dk)
            channels = torch.cat((qk, qk.numel() + features))
            for k, v in {
                "attn_qkv.weight": g.in_proj_qkv.weight[channels],
                "attn_gate.weight": g.in_proj_z.weight[features],
                "ssm_beta.weight": g.in_proj_b.weight[heads],
                "ssm_alpha.weight": g.in_proj_a.weight[heads],
                "ssm_out.weight": g.out_proj.weight[:, features],
                "ssm_conv1d.weight": g.conv1d.weight[channels, 0],
                "ssm_a": -g.A_log[heads].exp(),
                "ssm_norm.weight": g.norm.weight,
                "ssm_dt.bias": g.dt_bias[heads],
            }.items():
                tensor(p + k, v)
        else:
            a = layer.self_attn
            for k in ("q", "k", "v", "o"):
                tensor(p + "attn_" + ("output" if k == "o" else k) + ".weight", getattr(a, k + "_proj").weight)
            for k in ("q", "k"):
                tensor(p + "attn_" + k + "_norm.weight", 1 + getattr(a, k + "_norm").weight)
                tensor(p + "indexer." + k + "_norm.weight", 1 + getattr(a.indexer, k + "_layernorm").weight)
            q, k = a.indexer.index_qk_proj.weight.split([4 * DI, DI])
            tensor(p + "indexer.q_proj.weight", q)
            tensor(p + "indexer.k_proj.weight", k)
        if layer.ple is not None:
            b = layer.ple
            e = b.ple_embedding
            for key, v in {"ngram_size": 3, "heads_per_ngram": 8, "conv_kernel": 4, "eos_token_id": eos,
                           "image_token_id": img_tok}.items():
                keys.append(("u32", "ple." + key, v))
            table = e.ngram_embedding.weight
            keys.append(("u32", "embedding_length_per_layer_input", table.shape[1]))
            keys.append(("arr", "ple.layers", [i]))
            for k, v in {"layer_multipliers": e.layer_multipliers, "head_vocab_sizes": e.ngram_heads_vocab_sizes,
                         "head_offsets": e.ngram_heads_offsets}.items():
                keys.append(("arr", "ple." + k, v.tolist()))
            tensor("per_layer_token_embd.weight", table)
            for k in ("key", "value"):
                tensor(p + "ple_" + k + ".weight", getattr(b, k + "_proj").weight)
            for k in ("key", "query", "conv"):
                tensor(p + "ple_norm_" + k + ".weight", 1 + getattr(b, "norm_" + k).weight)
            tensor(p + "ple_conv1d.weight", b.conv1d.weight[:, 0])
    assert gdn_layers == [i for i in range(4) if (i + 1) % interval != 0] and keys and model.model.layers[ple_idx].ple is not None
    _add_mtp_block(t, 4, H, C, R, D, I, len(tokens), np.random.default_rng(7401), heads=16, kv_heads=2, experts=E,
                   index_heads=4)

    merged = _merged(t.items, gdn_layers)
    _write_gguf(out / (stem + ".gguf"), "qwen4moe", keys, merged, tokenizer)
    if gate == "sigmoid" and budget == 8 and not yarn:
        _write_gguf(out / "qwen4_exp.gguf", "qwen4exp", keys, t.items, tokenizer)
        table = [x for x in merged if x[0] == "per_layer_token_embd.weight"]
        rest = [x for x in merged if x[0] != "per_layer_token_embd.weight"]
        _write_gguf(out / (stem + "-no-ple.gguf"), "qwen4moe", keys, rest, tokenizer)
        _write_gguf(out / ("ple-" + stem + ".gguf"), "qwen4moe", keys, table)
        _write_qwen4_variants(out, stem, keys, t.items, merged, gdn_layers, tokenizer)
        for sub, files in (("qwen4_split", 3), ("qwen4_split_partial", 2)):
            (out / sub).mkdir(exist_ok=True)
            half = len(rest) // 2
            for no, part in enumerate((rest[:half], rest[half:], table)[:files]):
                _write_gguf(out / sub / f"{stem}-{no + 1:05d}-of-00003.gguf", "qwen4moe", keys, part,
                            tokenizer if no == 0 else None, split=(no, 3, len(merged)))

    prompt = [42, 43, 44, 2, 57, 8, 11, 32, 7, 13, 39, 81, 49, 0, 28, 34, 12, eos, 42, 99, 101, 17, 18, 63]
    if budget > 8:
        prompt = [(37 * i + 11) % first_special for i in range(119)] + [eos]
    with torch.inference_mode():
        logits = model(torch.tensor([prompt]), use_cache=False).logits[0]
    reference = reference_logits(model, prompt)
    torch.testing.assert_close(reference, logits.double(), atol=2e-4, rtol=0)
    golden = {"prompt": prompt, "logits": logits.tolist(), "reference64": reference.tolist(),
              "markers": {m: tokens.index(m) for m in QWEN4_MARKERS}}
    (out / (stem + ".json")).write_text(json.dumps(golden), encoding="utf-8")


def _add_dense_ffn(t, p, H, I, rng):
    """A dense SwiGLU FFN's three matrices (an MTP layer's, which no oracle reads)."""
    t.add_tensor(p + "ffn_gate.weight", (rng.standard_normal((I, H)) * H ** -0.5).astype(np.float32))
    t.add_tensor(p + "ffn_up.weight", (rng.standard_normal((I, H)) * H ** -0.5).astype(np.float32))
    t.add_tensor(p + "ffn_down.weight", (rng.standard_normal((H, I)) * I ** -0.5).astype(np.float32))


def _add_plain_mtp_block(t, p, H, D, I, heads, kv_heads, rng):
    """An MTP layer without hyper-connections, as Qwen3.5's in llama.cpp's names: its input norms and projection, a
    pre-norm attention and dense FFN, and its own final norm (shared_head_norm)."""
    def mat(name, shape, scale):
        t.add_tensor(p + name, (rng.standard_normal(shape) * scale).astype(np.float32))

    def norm(name, n):
        t.add_tensor(p + name, (1 + rng.standard_normal((n,)) * 0.1).astype(np.float32))

    for name in ("nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight", "attn_norm.weight",
                 "post_attention_norm.weight"):
        norm(name, H)
    mat("nextn.eh_proj.weight", (H, 2 * H), (2 * H) ** -0.5)
    mat("attn_q.weight", (2 * heads * D, H), H ** -0.5)
    mat("attn_k.weight", (kv_heads * D, H), H ** -0.5)
    mat("attn_v.weight", (kv_heads * D, H), H ** -0.5)
    mat("attn_output.weight", (H, heads * D), (heads * D) ** -0.5)
    norm("attn_q_norm.weight", D)
    norm("attn_k_norm.weight", D)
    _add_dense_ffn(t, p, H, I, rng)


def write_qwen4_size(out, stem, arch, *, dense=0, tied=False, experts=16, hc=True, hc_rank=32, ple=False, mtp=False,
                     qsa=True, gdn=True, gdn_dim=32, variant=None, norm_topk=True, extra=(), layer_types=None,
                     idx_heads=4, idx_dim=32, pre="qwen35", shared_gate_2d=False, q8=False, long_ctx=0):
    """A Qwen4 release's network scaled down, read as qwen4exp under another architecture name, against Transformers
    (Qwen4ExpForCausalLM, with dense: Qwen4ExpTextMLP in place of each layer's routed experts, as the dense Qwen4 sizes
    have; tied: lm_head the embedding's table, no output.weight) where it has hyper-connections, else against the
    float64 reference of the same layers on one plain pre-norm residual stream (plain_logits: Transformers' Qwen4Exp
    has no such model).  dense: the FFN's width (0: routed experts, top 8 of `experts` and a shared one); qsa: one
    QSA layer of ratio 4 and 8 tokens (else no attention.compress_ratios, no indexer); gdn: three gated delta nets to
    one attention (else attention alone and no full_attention_interval or ssm.* keys); mtp: an MTP layer in the file.
    variant: also as the same weights with a dense FFN's gate and up as one matrix (ffn_gate_up, "gate_up") or the
    routed experts' (ffn_gate_up_exps, "gate_up_exps"), stem + "_" + variant, which must give the same bits.
    norm_topk: Transformers' norm_topk_prob; extra: more keys; layer_types: explicit per-layer attention layout
    emitted via attention.recurrent_layers without full_attention_interval.  q8: also stem + "_q8", every matrix
    as Q8_0 blocks (_as_blocks: the layout of a quantized release); long_ctx: also stem + "_long", the same file with
    that context length (a context that an MTP layer's ring of slots goes round).  Returns the keys, the tensors as
    written (merged) and the tokenizer's writer, for the files a load refuses."""
    torch.manual_seed(14142 + experts + dense)
    rng = np.random.default_rng(9100 + experts + dense)
    H, C, R, D, I, DI = 64, 4, hc_rank, 64, 32, idx_dim
    nk, nv, dk = 2, 4, gdn_dim
    layers = len(layer_types) if layer_types is not None else 4
    interval = 4 if gdn else 1
    ple_idx = 0 if (layer_types is not None and layer_types[1] != "linear_attention") else 1
    tokens = sorted(ByteLevel.alphabet()) + ["aa", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    tokens += QWEN4_MARKERS + ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    img_tok = tokens.index("<|image_pad|>")
    first_special = tokens.index("<|vision_start|>")
    eos = len(tokens) - 1
    cfg_kwargs = dict(
        vocab_size=len(tokens),
        hidden_size=H,
        hc_count=C if hc else 2,  # Transformers takes no model of one stream: plain_logits reads its layers alone
        hc_lowrank=R,
        head_dim=D,
        num_hidden_layers=layers,
        num_attention_heads=16,
        num_key_value_heads=2,
        linear_key_head_dim=dk,
        linear_value_head_dim=dk,
        linear_num_key_heads=nk,
        linear_num_value_heads=nv,
        num_experts=experts,
        num_experts_per_tok=8,
        moe_intermediate_size=I,
        shared_expert_intermediate_size=I,
        max_position_embeddings=128,
        tie_word_embeddings=tied,
        output_gate_type="sigmoid",  # a file without ssm.output_gate_type: Flash-Next's, llama.cpp's
        eos_token_id=eos,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000000.0,
            partial_rotary_factor=0.25,
            mrope_section=[3, 3, 2],
            mrope_interleaved=True,
        ),
        ple_layer_ids=[ple_idx + 1] if ple else [],
        ple_embed_dim=16 * 128,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=97,
        make_ngram_vocab_size_divisible_by=32,
        split_ngram_parts=1,
        indexer_n_heads=idx_heads,
        indexer_kv_heads=1,
        indexer_head_dim=DI,
        indexer_compress_ratio=4,
        indexer_budget=8 if qsa else 1024,  # without QSA a budget no prompt here reaches: dense attention
        norm_topk_prob=norm_topk,
    )
    if layer_types is not None:
        cfg_kwargs["layer_types"] = list(layer_types)
    else:
        cfg_kwargs["full_attention_interval"] = interval
    cfg = Qwen4ExpTextConfig(**cfg_kwargs)
    cfg._attn_implementation = "eager"
    model = Qwen4ExpForCausalLM(cfg).cpu().eval()
    if dense:
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextMLP
        for layer in model.model.layers:
            layer.mlp = Qwen4ExpTextMLP(cfg, intermediate_size=dense)
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm
    norms = [(Qwen4ExpTextRMSNorm(H), Qwen4ExpTextRMSNorm(H)) for _ in range(layers)]
    final = Qwen4ExpTextRMSNorm(H)
    with torch.no_grad():
        params = list(model.named_parameters())
        params += [(f"plain.{i}.norm.weight", n.weight) for i, pair in enumerate(norms) for n in pair]
        params += [("plain.final.norm.weight", final.weight)]
        for name, v in params:
            if v.ndim > 1:
                v.normal_(0.0, v.shape[-1] ** -0.5)
            elif name.endswith("norm.weight") and ".linear_attn." not in name:
                v.normal_(0.0, 0.13)
            v.copy_(v.bfloat16().float())
        if tied:
            assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
        attn = [i for i, layer in enumerate(model.model.layers) if layer.layer_type != "linear_attention"]
        for i in attn:  # opposite pairs of indexer heads: no exact zero-score ties for the oracle
            index_qk = model.model.layers[i].self_attn.indexer.index_qk_proj.weight
            for h in range(0, idx_heads, 2):
                index_qk[(h + 1) * DI : (h + 2) * DI].copy_(-index_qk[h * DI : (h + 1) * DI])
    blocks = layers + (1 if mtp else 0)
    keys = [("u32", k, v) for k, v in {
        "embedding_length": H,
        "context_length": 128,
        "block_count": blocks,
        "attention.head_count": 16,
        "attention.head_count_kv": 2,
        "attention.key_length": D,
        "attention.value_length": D,
        "rope.dimension_count": D // 4,
    }.items()]
    if mtp:
        keys.append(("u32", "nextn_predict_layers", 1))
    if hc:
        keys += [("u32", "hyper_connection.count", C), ("u32", "hyper_connection.low_rank", R)]
    if layer_types is not None:
        keys.append(("bool_arr", "attention.recurrent_layers",
                     [lt == "linear_attention" for lt in layer_types] + ([False] if mtp else [])))
    if gdn:
        ssm_keys = {"ssm.group_count": nk, "ssm.time_step_rank": nv, "ssm.state_size": dk,
                    "ssm.inner_size": nv * dk, "ssm.conv_kernel": 4}
        if layer_types is None:
            ssm_keys["full_attention_interval"] = interval
        keys += [("u32", k, v) for k, v in ssm_keys.items()]
    if qsa:
        keys += [("u32", "attention.indexer.head_count", idx_heads), ("u32", "attention.indexer.key_length", DI),
                 ("u32", "attention.indexer.top_k", 8)]
        keys.append(("arr", "attention.compress_ratios",
                     [4 if model.model.layers[i].layer_type != "linear_attention" else 0 for i in range(layers)] +
                     ([4 if hc and dense else 0] if mtp else [])))
    if dense:
        keys.append(("u32", "feed_forward_length", dense))
    else:
        keys += [("u32", k, v) for k, v in {"expert_count": experts, "expert_used_count": 8,
                                            "expert_feed_forward_length": I,
                                            "expert_shared_feed_forward_length": I}.items()]
    keys += [("f32", "rope.freq_base", 10000000.0), ("f32", "attention.layer_norm_rms_epsilon", 1e-6)]
    keys.append(("arr", "rope.dimension_sections", [3, 3, 2, 0]))
    keys += list(extra)

    def tokenizer(w):
        w.add_string("tokenizer.ggml.model", "gpt2")
        w.add_string("tokenizer.ggml.pre", pre)
        w.add_array("tokenizer.ggml.tokens", tokens)
        w.add_array("tokenizer.ggml.token_type", [1] * first_special + [3] * (len(tokens) - first_special))
        w.add_array("tokenizer.ggml.merges", ["a a"])
        w.add_uint32("tokenizer.ggml.eos_token_id", eos - 1)
        w.add_uint32("tokenizer.ggml.bos_token_id", eos)

    t = _Tensors()

    def tensor(name, v):
        t.add_tensor(name, v.detach().float().contiguous().numpy())

    def hc_tensors(prefix, block):
        tensor(prefix + "norm.weight", 1 + block.hc_norm.weight)
        tensor(prefix + "down.weight", block.input_mix_weight_down.weight)
        tensor(prefix + "up.weight", block.input_mix_weight_up.weight)
        if block.block_inject_weight is not None:
            tensor(prefix + "inject.weight", block.block_inject_weight.weight)

    tensor("token_embd.weight", model.model.embed_tokens.weight)
    if not tied:
        tensor("output.weight", model.lm_head.weight)
    if hc:
        hc_tensors("output_hc_", model.model.hyper_connection_mixer)
    else:
        tensor("output_norm.weight", 1 + final.weight)
    gdn_layers = []
    for i, layer in enumerate(model.model.layers):
        p = f"blk.{i}."
        if hc:
            hc_tensors(p + "hc_attn_", layer.attn_hyper_connection)
            hc_tensors(p + "hc_ffn_", layer.mlp_hyper_connection)
        else:
            tensor(p + "attn_norm.weight", 1 + norms[i][0].weight)
            tensor(p + "post_attention_norm.weight", 1 + norms[i][1].weight)
        f = layer.mlp
        if dense:
            for k in ("gate", "up", "down"):
                tensor(p + "ffn_" + k + ".weight", getattr(f, k + "_proj").weight)
        else:
            tensor(p + "ffn_gate_inp.weight", f.gate.weight)
            gate_w, up_w = f.experts.gate_up_proj.chunk(2, dim=1)
            tensor(p + "ffn_gate_exps.weight", gate_w)
            tensor(p + "ffn_up_exps.weight", up_w)
            tensor(p + "ffn_down_exps.weight", f.experts.down_proj)
            for k in ("gate", "up", "down"):
                tensor(p + "ffn_" + k + "_shexp.weight", getattr(f.shared_expert, k + "_proj").weight)
            tensor(p + "ffn_gate_inp_shexp.weight",
                   f.shared_expert_gate.weight if shared_gate_2d else f.shared_expert_gate.weight.flatten())
        if layer.layer_type == "linear_attention":
            gdn_layers.append(i)
            g = layer.linear_attn
            heads = torch.arange(nv).reshape(nk, nv // nk).T.flatten()
            features = (heads[:, None] * dk + torch.arange(dk)).flatten()
            qk = torch.arange(2 * nk * dk)
            channels = torch.cat((qk, qk.numel() + features))
            for k, v in {
                "attn_qkv.weight": g.in_proj_qkv.weight[channels],
                "attn_gate.weight": g.in_proj_z.weight[features],
                "ssm_beta.weight": g.in_proj_b.weight[heads],
                "ssm_alpha.weight": g.in_proj_a.weight[heads],
                "ssm_out.weight": g.out_proj.weight[:, features],
                "ssm_conv1d.weight": g.conv1d.weight[channels, 0],
                "ssm_a": -g.A_log[heads].exp(),
                "ssm_norm.weight": g.norm.weight,
                "ssm_dt.bias": g.dt_bias[heads],
            }.items():
                tensor(p + k, v)
        else:
            a = layer.self_attn
            for k in ("q", "k", "v", "o"):
                tensor(p + "attn_" + ("output" if k == "o" else k) + ".weight", getattr(a, k + "_proj").weight)
            for k in ("q", "k"):
                tensor(p + "attn_" + k + "_norm.weight", 1 + getattr(a, k + "_norm").weight)
            if qsa:
                for k in ("q", "k"):
                    tensor(p + "indexer." + k + "_norm.weight", 1 + getattr(a.indexer, k + "_layernorm").weight)
                q, k = a.indexer.index_qk_proj.weight.split([idx_heads * DI, DI])
                tensor(p + "indexer.q_proj.weight", q)
                tensor(p + "indexer.k_proj.weight", k)
        if layer.ple is not None:
            b = layer.ple
            e = b.ple_embedding
            for key, v in {"ngram_size": 3, "heads_per_ngram": 8, "conv_kernel": 4, "eos_token_id": eos,
                           "image_token_id": img_tok}.items():
                keys.append(("u32", "ple." + key, v))
            table = e.ngram_embedding.weight
            keys.append(("u32", "embedding_length_per_layer_input", table.shape[1]))
            keys.append(("arr", "ple.layers", [i]))
            for k, v in {"layer_multipliers": e.layer_multipliers, "head_vocab_sizes": e.ngram_heads_vocab_sizes,
                         "head_offsets": e.ngram_heads_offsets}.items():
                keys.append(("arr", "ple." + k, v.tolist()))
            tensor("per_layer_token_embd.weight", table)
            for k in ("key", "value"):
                tensor(p + "ple_" + k + ".weight", getattr(b, k + "_proj").weight)
            for k in ("key", "query", "conv"):
                tensor(p + "ple_norm_" + k + ".weight", 1 + getattr(b, "norm_" + k).weight)
            tensor(p + "ple_conv1d.weight", b.conv1d.weight[:, 0])
    assert (model.model.layers[ple_idx].ple is not None) == ple
    if mtp:
        p = f"blk.{layers}."
        if not hc:
            _add_plain_mtp_block(t, p, H, D, dense, 16, 2, rng)
        elif dense:
            _add_mtp_block(t, layers, H, C, R, D, I, len(tokens), rng, heads=16, kv_heads=2, experts=0,
                           index_heads=idx_heads, index_dim=DI)
        else:
            _add_mtp_block(t, layers, H, C, R, D, I, len(tokens), rng, heads=16, kv_heads=2, experts=experts,
                           index_heads=idx_heads, shared_gate_2d=shared_gate_2d)
        if hc and dense:
            _add_dense_ffn(t, p, H, dense, rng)

    # llama.cpp's converter's layout of an unquantized checkpoint: the matrices that read one input merged
    merged = _merged(t.items, gdn_layers) if hc else t.items
    _write_gguf(out / (stem + ".gguf"), arch, keys, merged, tokenizer)
    if q8:
        _write_gguf(out / (stem + "_q8.gguf"), arch, keys, _as_blocks(merged), tokenizer)
    if long_ctx:
        longer = [("u32", "context_length", long_ctx) if k[1] == "context_length" else k for k in keys]
        _write_gguf(out / (stem + "_long.gguf"), arch, longer, merged, tokenizer)
    if variant:
        joined = {"gate_up": ("ffn_gate", "ffn_up", "ffn_gate_up"),
                  "gate_up_exps": ("ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps")}[variant]
        by_name = {name: value for name, value, _ in merged}
        items = []
        for name, value, raw in merged:
            parts = name.split(".")
            if name.startswith("blk.") and parts[2] == joined[1]:
                continue
            if name.startswith("blk.") and parts[2] == joined[0]:
                up = by_name[name.replace(joined[0], joined[1])]
                items.append((name.replace(joined[0], joined[2]), np.concatenate([value, up], axis=-2), None))
            else:
                items.append((name, value, raw))
        assert len(items) < len(merged)
        _write_gguf(out / (stem + "_" + variant + ".gguf"), "qwen4exp", keys, items, tokenizer)

    prompt = [42, 43, 44, 2, 57, 8, 11, 32, 7, 13, 39, 81, 49, 0, 28, 34, 12, eos, 42, 99, 101, 17, 18, 63]
    if hc:
        with torch.inference_mode():
            logits = model(torch.tensor([prompt]), use_cache=False).logits[0]
        reference = reference_logits(model, prompt)
        torch.testing.assert_close(reference, logits.double(), atol=2e-4, rtol=0)
    else:
        reference = plain_logits(model, prompt, norms, final)
        logits = reference.float()
    golden = {"prompt": prompt, "logits": logits.tolist(), "reference64": reference.tolist(),
              "markers": {m: tokens.index(m) for m in QWEN4_MARKERS}}
    (out / (stem + ".json")).write_text(json.dumps(golden), encoding="utf-8")
    return keys, merged, tokenizer


def write_qwen4_family(out):
    """The Qwen4 sizes' networks (docs/models.md): Qwen4-4B's (a dense FFN, tied embeddings, hyper-connections, QSA,
    gated delta nets and PLE), Qwen4-27B's (a dense FFN, its own output.weight, an MTP layer of a dense FFN), and
    Qwen4-35B-A3B's (256 routed experts, top 8, and a shared one, PLE, an MTP layer of the same experts), each under a
    name llama.cpp or another converter may give it; and a dense model without hyper-connections, with QSA and gated
    delta nets and an MTP layer (tied), and with attention alone (untied).  The 27B's and the 35B-A3B's also with
    every matrix as Q8_0 blocks, and the 35B-A3B's with a context of 512 tokens.  Routed experts whose kept weights are
    not normalized (norm_topk_prob false: expert_weights_norm), llama.cpp's routing keys at their Qwen values beside it.
    And files a load refuses: PLE without hyper-connections, a plain layer with both FFN norm names, routed experts in
    a file without expert_count."""
    keys, merged, tok = write_qwen4_size(out, "qwen4_4b", "qwen4", dense=128, tied=True, ple=True)
    _write_gguf(out / "qwen4_bad_ple.gguf", "qwen4", [k for k in keys if not k[1].startswith("hyper_connection.")],
                merged, tok)
    _write_gguf(out / "qwen4_bad_dense_no_ffn.gguf", "qwen4",
                [k for k in keys if k[1] != "feed_forward_length"], merged, tok)
    write_qwen4_size(out, "qwen4_27b", "qwen4dense", dense=128, mtp=True, variant="gate_up", q8=True)
    keys, merged, tok = write_qwen4_size(out, "qwen4_35b", "qwen4_moe", experts=256, ple=True, mtp=True,
                                         variant="gate_up_exps", shared_gate_2d=True, q8=True, long_ctx=512)
    _write_gguf(out / "qwen4_bad_shexp_gate.gguf", "qwen4_moe", keys,
                [(n, np.zeros((2, 64), np.float32), None) if n == "blk.0.ffn_gate_inp_shexp.weight" else (n, v, r)
                 for n, v, r in merged], tok)
    _write_gguf(out / "qwen4_bad_experts.gguf", "qwen4",
                [k for k in keys if not k[1].startswith("expert_")] + [("u32", "feed_forward_length", 32)], merged, tok)
    keys, merged, tok = write_qwen4_size(out, "qwen4_plain", "qwen4_dense", dense=128, tied=True, hc=False, mtp=True)
    _write_gguf(out / "qwen4_bad_norms.gguf", "qwen4_dense", keys,
                merged + [("blk.0.ffn_norm.weight", np.ones(64, np.float32), None)], tok)
    # Its trunk alone, and its MTP layer as a file of its own beside it with the embedding and an output head of its
    # own (no nextn_shared_target_tensors): a head with no norm (models/qwen4exp), on one residual stream.
    trunk = []
    for kind, k, v in keys:
        if k == "nextn_predict_layers":
            continue
        if k == "block_count":
            v -= 1
        elif k in ("attention.compress_ratios", "attention.recurrent_layers"):
            v = v[:-1]
        trunk.append((kind, k, v))
    _write_gguf(out / "qwen4_plain-no-mtp.gguf", "qwen4_dense", trunk,
                [x for x in merged if not x[0].startswith("blk.4.")], tok)
    table = next(x for x in merged if x[0] == "token_embd.weight")
    _write_gguf(out / "mtp-qwen4_plain-own-head.gguf", "qwen4_dense", keys,
                [x for x in merged if x[0].startswith("blk.4.")] + [table, ("output.weight",) + tuple(table[1:])])
    write_qwen4_size(out, "qwen4_attn", "qwen4", dense=128, hc=False, qsa=False, gdn=False)
    write_qwen4_size(out, "qwen4_qsa_snapshot", "qwen4_dense", dense=128, tied=True, hc=False, gdn_dim=128)
    write_qwen4_size(out, "qwen4_plain_moe", "qwen4moe", experts=16, hc=False, qsa=False, gdn=False)
    write_qwen4_size(out, "qwen4_bad_hc_rank", "qwen4", dense=128, hc=True, hc_rank=12)
    write_qwen4_size(out, "qwen4_unnormed", "qwen4moe", experts=16, norm_topk=False,
                     extra=[("bool", "expert_weights_norm", False), ("u32", "expert_gating_func", 1),
                            ("f32", "expert_weights_scale", 0.0)])
    write_qwen4_size(out, "qwen4_recurrent", "qwen4", dense=128, ple=True, pre="qwen4",
                     layer_types=["linear_attention", "full_attention", "linear_attention", "linear_attention"])
    write_qwen4_size(out, "qwen4_idx16", "qwen4", dense=128, idx_heads=16, idx_dim=256, pre="qwen4")


def write_mmproj(out, proj_dim=64, stem="qwen4exp_mmproj"):
    rng = np.random.default_rng(7101 if proj_dim == 64 else 7102)
    H, I, nh, P, M = 64, 128, 2, 16, 2
    merged = H * M * M
    w = gguf.GGUFWriter(out / (stem + ".gguf"), "clip")
    w.add_quantization_version(2)
    w.add_string("general.type", "mmproj")
    w.add_bool("clip.has_vision_encoder", True)
    w.add_string("clip.projector_type", "qwen3vl_merger")
    w.add_bool("clip.use_gelu", True)
    for k, v in {
        "block_count": 1,
        "embedding_length": H,
        "feed_forward_length": I,
        "attention.head_count": nh,
        "patch_size": P,
        "spatial_merge_size": M,
        "projection_dim": proj_dim,
    }.items():
        w.add_uint32("clip.vision." + k, v)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_key_value("clip.vision.image_mean", [0.5, 0.5, 0.5], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.FLOAT32)
    w.add_key_value("clip.vision.image_std", [0.5, 0.5, 0.5], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.FLOAT32)
    w.add_key_value("clip.vision.is_deepstack_layers", [False], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.BOOL)

    def mat(name, shape, sd=0.08):
        w.add_tensor(name, (rng.standard_normal(shape) * sd).astype(np.float32))

    def vec(name, n, mean=0.0, sd=0.05):
        w.add_tensor(name, (mean + rng.standard_normal((n,)) * sd).astype(np.float32))

    mat("v.patch_embd.weight", (H, 3, P, P), (3 * P * P) ** -0.5)
    mat("v.patch_embd.weight.1", (H, 3, P, P), (3 * P * P) ** -0.5)
    vec("v.patch_embd.bias", H)
    mat("v.position_embd.weight", (16, H), 0.05)

    p = "v.blk.0."
    vec(p + "ln1.weight", H, mean=1.0, sd=0.1)
    vec(p + "ln1.bias", H)
    mat(p + "attn_qkv.weight", (3 * H, H), H ** -0.5)
    vec(p + "attn_qkv.bias", 3 * H)
    mat(p + "attn_out.weight", (H, H), H ** -0.5)
    vec(p + "attn_out.bias", H)
    vec(p + "ln2.weight", H, mean=1.0, sd=0.1)
    vec(p + "ln2.bias", H)
    mat(p + "ffn_up.weight", (I, H), H ** -0.5)
    vec(p + "ffn_up.bias", I)
    mat(p + "ffn_down.weight", (H, I), I ** -0.5)
    vec(p + "ffn_down.bias", H)

    vec("v.post_ln.weight", H, mean=1.0, sd=0.1)
    vec("v.post_ln.bias", H)
    mat("mm.0.weight", (merged, merged), merged ** -0.5)
    vec("mm.0.bias", merged)
    mat("mm.2.weight", (proj_dim, merged), merged ** -0.5)
    vec("mm.2.bias", proj_dim)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_mtp_companion(out, vocab, shared, stem, block_count=3, seed=7201):
    rng = np.random.default_rng(seed)
    H, C, R, D, I = 64, 4, 16, 32, 64
    w = gguf.GGUFWriter(out / (stem + ".gguf"), "qwen4exp")
    w.add_quantization_version(2)
    for k, v in {
        "embedding_length": H,
        "context_length": 128,
        "block_count": block_count,
        "nextn_predict_layers": 1,
        "full_attention_interval": 2,
        "hyper_connection.count": C,
        "hyper_connection.low_rank": R,
        "attention.head_count": 2,
        "attention.head_count_kv": 1,
        "attention.key_length": D,
        "attention.value_length": D,
        "rope.dimension_count": D // 2,
        "expert_count": 4,
        "expert_used_count": 2,
        "expert_feed_forward_length": I,
        "expert_shared_feed_forward_length": I,
    }.items():
        w.add_uint32("qwen4exp." + k, v)
    w.add_float32("qwen4exp.rope.freq_base", 10000.0)
    w.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    # Deliberately set stale ratio=4 on self-contained MTP like real unsloth GGUFs to verify dense MTP ignores it.
    ratios = [0, 4] + ([0] if shared else [4]) * max(0, block_count - 2)
    w.add_key_value("qwen4exp.attention.compress_ratios", ratios, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    w.add_key_value("qwen4exp.rope.dimension_sections", [3, 3, 2, 0], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    if shared:
        w.add_bool("qwen4exp.nextn_shared_target_tensors", True)
    else:
        w.add_tensor("token_embd.weight", (rng.standard_normal((vocab, H)) * (H ** -0.5)).astype(np.float32))
        w.add_tensor("output.weight", (rng.standard_normal((vocab, H)) * (H ** -0.5)).astype(np.float32))
    _add_mtp_block(w, block_count - 1, H, C, R, D, I, vocab, rng, include_unused_indexer=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_dflash2_gguf(out, vocab, seed=7301):
    rng = np.random.default_rng(seed)
    H, I, nh, nkv, hd = 64, 128, 2, 1, 32
    layers, block, conv_taps, conv_group, rank, topk = 2, 8, 2, 16, 16, 16
    taps = [1, 2]
    w = gguf.GGUFWriter(out / "qwen4exp_dflash2.gguf", "dflash")
    w.add_quantization_version(2)
    for k, v in {
        "block_count": layers,
        "embedding_length": H,
        "feed_forward_length": I,
        "attention.head_count": nh,
        "attention.head_count_kv": nkv,
        "attention.key_length": hd,
        "attention.value_length": hd,
        "block_size": block,
        "conv_kernel_size": conv_taps,
        "conv_group_size": conv_group,
        "selector_rank": rank,
        "selector_top_k": topk,
    }.items():
        w.add_uint32("dflash." + k, v)
    w.add_bool("dflash.attention.causal", False)
    w.add_float32("dflash.rope.freq_base", 10000.0)
    w.add_float32("dflash.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_key_value("dflash.target_layers", taps, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
    w.add_uint32("tokenizer.ggml.mask_token_id", 0)

    def mat(name, shape, sd=0.08):
        w.add_tensor(name, (rng.standard_normal(shape) * sd).astype(np.float32))

    def vec(name, shape, mean=1.0, sd=0.1):
        w.add_tensor(name, (mean + rng.standard_normal(shape) * sd).astype(np.float32))

    tg2 = 2 * conv_taps * (H // conv_group)
    for l in range(layers):
        p = f"blk.{l}."
        vec(p + "attn_norm.weight", (H,))
        vec(p + "ffn_norm.weight", (H,))
        vec(p + "attn_q_norm.weight", (hd,))
        vec(p + "attn_k_norm.weight", (hd,))
        mat(p + "attn_q.weight", (nh * hd, H), H ** -0.5)
        mat(p + "attn_k.weight", (nkv * hd, H), H ** -0.5)
        mat(p + "attn_v.weight", (nkv * hd, H), H ** -0.5)
        mat(p + "attn_output.weight", (H, nh * hd), (nh * hd) ** -0.5)
        mat(p + "ffn_gate.weight", (I, H), H ** -0.5)
        mat(p + "ffn_up.weight", (I, H), H ** -0.5)
        mat(p + "ffn_down.weight", (H, I), I ** -0.5)
        mat(p + "attn_conv_proj.weight", (tg2, H), 0.05)
        vec(p + "attn_conv_base", (2, conv_taps, H), mean=0.5)
        mat(p + "ffn_conv_proj.weight", (tg2, H), 0.05)
        vec(p + "ffn_conv_base", (2, conv_taps, H), mean=0.5)
    mat("fc.weight", (H, len(taps) * H), (len(taps) * H) ** -0.5)
    vec("enc.output_norm.weight", (H,))
    vec("output_norm.weight", (H,))
    mat("selector_predecessor.weight", (vocab, rank), 0.1)
    mat("selector_successor.weight", (vocab, rank), 0.1)
    mat("selector_hidden.weight", (rank, H), H ** -0.5)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_dspark_gguf(out, vocab, seed=7401):
    rng = np.random.default_rng(seed)
    H, I, nh, nkv, hd = 64, 128, 2, 1, 32
    layers, block, rank = 2, 8, 16
    taps = [0, 1, 2]
    w = gguf.GGUFWriter(out / "qwen4exp_dspark.gguf", "dflash")
    w.add_quantization_version(2)
    w.add_bool("dflash.has_markov_context", True)
    for k, v in {
        "block_count": layers,
        "embedding_length": H,
        "feed_forward_length": I,
        "attention.head_count": nh,
        "attention.head_count_kv": nkv,
        "attention.key_length": hd,
        "block_size": block,
    }.items():
        w.add_uint32("dflash." + k, v)
    w.add_float32("dflash.rope.freq_base", 10000.0)
    w.add_float32("dflash.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_key_value("dflash.target_layers", taps, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)

    def mat(name, shape, sd=0.08):
        w.add_tensor(name, (rng.standard_normal(shape) * sd).astype(np.float32))

    def vec(name, shape, mean=1.0, sd=0.1):
        w.add_tensor(name, (mean + rng.standard_normal(shape) * sd).astype(np.float32))

    for l in range(layers):
        p = f"blk.{l}."
        vec(p + "attn_norm.weight", (H,))
        vec(p + "ffn_norm.weight", (H,))
        vec(p + "attn_q_norm.weight", (hd,))
        vec(p + "attn_k_norm.weight", (hd,))
        vec(p + "attn_k_ctx_norm.weight", (hd,))
        vec(p + "ctx_norm.weight", (H,))
        mat(p + "attn_q.weight", (nh * hd, H), H ** -0.5)
        mat(p + "attn_k.weight", (nkv * hd, H), H ** -0.5)
        mat(p + "attn_v.weight", (nkv * hd, H), H ** -0.5)
        mat(p + "attn_output.weight", (H, nh * hd), (nh * hd) ** -0.5)
        mat(p + "attn_k_ctx.weight", (nkv * hd, H), H ** -0.5)
        mat(p + "attn_v_ctx.weight", (nkv * hd, H), H ** -0.5)
        vec(p + "ctx_mix.weight", (len(taps),), mean=0.25)
        mat(p + "ffn_gate.weight", (I, H), H ** -0.5)
        mat(p + "ffn_up.weight", (I, H), H ** -0.5)
        mat(p + "ffn_down.weight", (H, I), I ** -0.5)
    vec("token_embd_norm.weight", (H,))
    vec("output_norm.weight", (H,))
    vec("markov_ctx_norm.weight", (H,))
    vec("mask_embd.weight", (block - 1, H), mean=0.0, sd=0.2)
    vec("markov_ctx_mix.weight", (len(taps),), mean=0.25)
    mat("markov_w1.weight", (vocab, rank), 0.1)
    mat("markov_w2.weight", (vocab, rank), 0.1)
    vec("markov_w2.bias", (vocab,), mean=0.0, sd=0.1)
    mat("joint_proj.weight", (3 * rank, 2 * H + 2 * rank), 0.05)
    vec("joint_proj.bias", (3 * rank,), mean=0.0, sd=0.1)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_hf_drafters(out, vocab):
    from safetensors.torch import save_file

    H, I, nh, nkv, hd = 64, 128, 2, 1, 32
    layers, block = 2, 8

    # 1. DFlash2 HF directory (z-lab / incoai dflash_config layout)
    d2_dir = out / "qwen4exp_dflash2_hf"
    d2_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(7501)
    r = lambda *s, scale=1.0: torch.randn(*s, generator=gen) * scale  # noqa: E731
    taps = [0, 1]
    ktaps, group, rank, topk = 2, 16, 16, 16
    G = H // group
    W = {
        "fc.weight": r(H, len(taps) * H, scale=(len(taps) * H) ** -0.5),
        "hidden_norm.weight": 1 + 0.2 * r(H),
        "norm.weight": 1 + 0.2 * r(H),
        "candidate_selector.predecessor_codebook": r(vocab, rank, scale=0.2),
        "candidate_selector.successor_codebook": r(vocab, rank, scale=0.2),
        "candidate_selector.hidden_projection.weight": r(rank, H, scale=H ** -0.5),
    }
    for j in range(layers):
        p = f"layers.{j}."
        W.update({
            p + "input_layernorm.weight": 1 + 0.2 * r(H),
            p + "post_attention_layernorm.weight": 1 + 0.2 * r(H),
            p + "self_attn.q_proj.weight": r(nh * hd, H, scale=H ** -0.5),
            p + "self_attn.k_proj.weight": r(nkv * hd, H, scale=H ** -0.5),
            p + "self_attn.v_proj.weight": r(nkv * hd, H, scale=H ** -0.5),
            p + "self_attn.o_proj.weight": r(H, nh * hd, scale=(nh * hd) ** -0.5),
            p + "self_attn.q_norm.weight": 1 + 0.2 * r(hd),
            p + "self_attn.k_norm.weight": 1 + 0.2 * r(hd),
            p + "mlp.gate_proj.weight": r(I, H, scale=H ** -0.5),
            p + "mlp.up_proj.weight": r(I, H, scale=H ** -0.5),
            p + "mlp.down_proj.weight": r(H, I, scale=I ** -0.5),
        })
        for c in ("attention_conv", "mlp_conv"):
            base = 0.3 * r(2, ktaps, H)
            base[:, 0] += 1.0
            W[p + c + ".base_kernel"] = base
            W[p + c + ".kernel_projection.weight"] = r(2 * ktaps * G, H, scale=0.3 * (H ** -0.5))
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in W.items()}, str(d2_dir / "model.safetensors"))
    (d2_dir / "config.json").write_text(json.dumps({
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "is_causal": False,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
        "num_target_layers": 2,
        "layer_types": ["full_attention"] * layers,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "dflash_config": {
            "block_size": block,
            "mask_token_id": 0,
            "conv_kernel_size": ktaps,
            "conv_group_size": group,
            "selector_rank": rank,
            "selector_top_k": topk,
            "target_layer_ids": taps,
        },
    }, indent=1), encoding="utf-8")

    # 2. DSpine HF directory
    ds_dir = out / "qwen4exp_dspine_hf"
    ds_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(7601)
    code, s_rank, s_topk = 32, 16, 16
    one = lambda: torch.ones((), dtype=torch.int64)  # noqa: E731
    W = {
        "fc.weight": r(H, len(taps) * H, scale=(len(taps) * H) ** -0.5),
        "hidden_norm.weight": 1 + 0.2 * r(H),
        "norm.weight": 1 + 0.2 * r(H),
        "draft_block_causal_version": one(),
        "last_write_refine_version": one(),
    }
    b = "selected_prefix_bridge."
    W.update({
        b + "codebook": r(vocab, code),
        b + "read_weight": r(code, H, scale=H ** -0.5),
        b + "early_read_weights": r(layers - 1, code, H, scale=H ** -0.5),
        b + "feature_write_weights": r(layers, H, s_rank, scale=1.5 * (s_rank ** -0.5)),
        b + "gate.weight": r(s_rank, code, scale=code ** -0.5),
        b + "gate.bias": 0.5 * r(s_rank),
        b + "predecessor_gate.weight": r(s_rank, code, scale=code ** -0.5),
        b + "prev.weight": r(s_rank, code, scale=code ** -0.5),
        b + "out.weight": torch.zeros(code, s_rank),
        b + "independent_write_version": one(),
        b + "terminal_disabled_version": one(),
    })
    for j in range(layers):
        p = f"layers.{j}."
        W.update({
            p + "input_layernorm.weight": 1 + 0.2 * r(H),
            p + "post_attention_layernorm.weight": 1 + 0.2 * r(H),
            p + "self_attn.q_proj.weight": r(nh * hd, H, scale=H ** -0.5),
            p + "self_attn.k_proj.weight": r(nkv * hd, H, scale=H ** -0.5),
            p + "self_attn.v_proj.weight": r(nkv * hd, H, scale=H ** -0.5),
            p + "self_attn.o_proj.weight": r(H, nh * hd, scale=(nh * hd) ** -0.5),
            p + "self_attn.q_norm.weight": 1 + 0.2 * r(hd),
            p + "self_attn.k_norm.weight": 1 + 0.2 * r(hd),
            p + "mlp.gate_proj.weight": r(I, H, scale=H ** -0.5),
            p + "mlp.up_proj.weight": r(I, H, scale=H ** -0.5),
            p + "mlp.down_proj.weight": r(H, I, scale=I ** -0.5),
        })
    save_file(
        {k: (v if v.dtype == torch.int64 else v.to(torch.bfloat16)).contiguous() for k, v in W.items()},
        str(ds_dir / "model.safetensors"),
    )
    (ds_dir / "config.json").write_text(json.dumps({
        "architectures": ["DSpineDraftModel"],
        "model_type": "qwen3",
        "attention_bias": False,
        "block_size": block,
        "hidden_act": "silu",
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
        "draft_vocab_size": vocab,
        "num_target_layers": 2,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "rope_theta": 10000.0,
        "layer_types": ["full_attention"] * layers,
        "use_sliding_window": False,
        "sliding_window": None,
        "max_window_layers": layers,
        "dflash_config": {
            "draft_block_causal": True,
            "mask_token_id": 0,
            "target_layer_ids": taps,
            "selected_prefix_code_bridge": {"code_size": code, "eps": 1e-6, "kappa": 10.0, "rank": s_rank},
            "selected_prefix_decode_mode": "serial",
            "selected_prefix_feature_gt_training": True,
            "selected_prefix_feature_layers": list(range(1, layers + 1)),
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_feature_writes": True,
            "selected_prefix_last_write_refine": {
                "head_topk": s_topk,
                "kind": "exact_sender",
                "version": 1,
                "weight": 1.0,
            },
            "selected_prefix_terminal": False,
        },
    }, indent=1), encoding="utf-8")

    # 3. EAGLE-4 HF directory
    e4_dir = out / "qwen4exp_eagle4_hf"
    e4_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(7701)
    e4_taps = [0]
    e_rank, e_cands = 8, 16
    p = "layers.0."
    W = {
        "fc.weight": r(H, len(e4_taps) * H, scale=(len(e4_taps) * H) ** -0.5),
        "norm.weight": 1 + 0.2 * r(H),
        "embed_tokens.weight": r(vocab, H),
        "lm_head.weight": r(vocab, e_rank, scale=2 * (e_rank ** -0.5)) @ r(e_rank, H, scale=H ** -0.5) * 2
        + r(vocab, H, scale=2 * (H ** -0.5)),
        "efficient_lm_head_down_proj.weight": r(e_rank, H, scale=H ** -0.5),
        "efficient_lm_head.weight": r(vocab, e_rank, scale=e_rank ** -0.5),
        **{f"fc_norm.{i}.weight": 1 + 0.2 * r(H) for i in range(len(e4_taps))},
        p + "input_layernorm.weight": 1 + 0.2 * r(H),
        p + "hidden_norm.weight": 1 + 0.2 * r(H),
        p + "post_attention_layernorm.weight": 1 + 0.2 * r(H),
        p + "self_attn.q_proj.weight": r(nh * hd, 2 * H, scale=(2 * H) ** -0.5),
        p + "self_attn.k_proj.weight": r(nkv * hd, 2 * H, scale=(2 * H) ** -0.5),
        p + "self_attn.v_proj.weight": r(nkv * hd, 2 * H, scale=(2 * H) ** -0.5),
        p + "self_attn.o_proj.weight": r(H, nh * hd, scale=(nh * hd) ** -0.5),
        p + "mlp.gate_proj.weight": r(I, H, scale=H ** -0.5),
        p + "mlp.up_proj.weight": r(I, H, scale=H ** -0.5),
        p + "mlp.down_proj.weight": r(H, I, scale=I ** -0.5),
    }
    u, sv, vt = torch.linalg.svd(W["lm_head.weight"], full_matrices=False)
    W["efficient_lm_head_down_proj.weight"] = vt[:e_rank] * sv[:e_rank, None] ** 0.5 + 0.1 * W["efficient_lm_head_down_proj.weight"]
    W["efficient_lm_head.weight"] = u[:, :e_rank] * sv[None, :e_rank] ** 0.5 + 0.1 * W["efficient_lm_head.weight"]
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in W.items()}, str(e4_dir / "model.safetensors"))
    (e4_dir / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLMEagle4"],
        "model_type": "llama",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "mlp_bias": False,
        "hidden_act": "silu",
        "hidden_size": H,
        "target_hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": 1,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
        "draft_vocab_size": vocab,
        "tie_word_embeddings": False,
        "pretraining_tp": 1,
        "dtype": "bfloat16",
        "max_position_embeddings": 128,
        "bos_token_id": 0,
        "eos_token_id": vocab - 1,
        "pad_token_id": 0,
        "eagle_config": {"eagle_aux_hidden_state_layer_ids": e4_taps, "use_aux_hidden_state": True},
        "num_aux_hidden_states": len(e4_taps),
        "fc_norm": True,
        "norm_output": True,
        "efficient_lm_head_config": {"num_candidates": e_cands, "rank": e_rank, "type": "low_rank"},
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "layer_types": ["full_attention"],
        "use_sliding_window": False,
        "sliding_window": None,
        "use_cache": True,
    }, indent=1), encoding="utf-8")

    # 4. DSpark HF directory (SpecForge DSparkDraftModel layout)
    dk_dir = out / "qwen4exp_dspark_hf"
    dk_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(7801)
    dk_rank = 16
    W = {
        "fc.weight": r(H, len(taps) * H, scale=(len(taps) * H) ** -0.5),
        "hidden_norm.weight": 1 + 0.1 * r(H),
        "norm.weight": 1 + 0.1 * r(H),
        "markov_head.markov_w1.weight": r(vocab, dk_rank, scale=0.1),
        "markov_head.markov_w2.weight": r(vocab, dk_rank, scale=0.1),
        "confidence_head.proj.weight": r(1, H + dk_rank, scale=0.05),
        "confidence_head.proj.bias": r(1, scale=0.05),
    }
    for l in range(layers):
        p = f"layers.{l}."
        W.update({
            p + "input_layernorm.weight": 1 + 0.1 * r(H),
            p + "post_attention_layernorm.weight": 1 + 0.1 * r(H),
            p + "self_attn.q_proj.weight": r(nh * hd, H, scale=H ** -0.5),
            p + "self_attn.k_proj.weight": r(nkv * hd, H, scale=H ** -0.5),
            p + "self_attn.v_proj.weight": r(nkv * hd, H, scale=H ** -0.5),
            p + "self_attn.o_proj.weight": r(H, nh * hd, scale=(nh * hd) ** -0.5),
            p + "self_attn.q_norm.weight": 1 + 0.1 * r(hd),
            p + "self_attn.k_norm.weight": 1 + 0.1 * r(hd),
            p + "mlp.gate_proj.weight": r(I, H, scale=H ** -0.5),
            p + "mlp.up_proj.weight": r(I, H, scale=H ** -0.5),
            p + "mlp.down_proj.weight": r(H, I, scale=I ** -0.5),
        })
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in W.items()}, str(dk_dir / "model.safetensors"))
    (dk_dir / "config.json").write_text(json.dumps({
        "architectures": ["DSparkDraftModel"],
        "model_type": "qwen3",
        "attention_bias": False,
        "block_size": block - 1,
        "hidden_act": "silu",
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": layers,
        "num_attention_heads": nh,
        "num_key_value_heads": nkv,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
        "num_target_layers": 2,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "rope_theta": 10000.0,
        "rope_scaling": None,
        "layer_types": ["full_attention"] * layers,
        "use_sliding_window": False,
        "sliding_window": None,
        "markov_rank": dk_rank,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "dflash_config": {
            "mask_token_id": 0,
            "target_layer_ids": [0, 1],
            "markov_rank": dk_rank,
            "markov_head_type": "vanilla",
            "projector_type": "dspark",
        },
    }, indent=1), encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(1)
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    vocab = 0
    for parent in (False, True):
        vocab = write_fixture(target, parent)
    write_fixture(target, True, mixed=True)
    write_fixture(target, True, mixed=True, mmq=True)
    write_fixture(target, True, embedded_mtp=True)
    write_fixture(target, True, embedded_mtp=True, long_ctx=512)
    write_fixture(target, False, wide=True)
    write_fixture(target, False, wide=True, nvfp4=True)
    write_fixture(target, False, embedded_mtp=True, official_moe=True)
    write_qwen4(target)
    write_qwen4(target, gate="silu", stem="qwen4_silu")
    write_qwen4(target, stem="qwen4_wide", budget=64, interval=2)
    write_qwen4(
        target,
        stem="qwen4_yarn",
        yarn={"factor": 4.0, "original_max_position_embeddings": 256, "beta_fast": 8.0, "beta_slow": 1.0,
              "rope_theta": 10000.0},
    )
    write_qwen4(
        target,
        stem="qwen4_yarn_notrunc",
        yarn={"factor": 4.0, "original_max_position_embeddings": 256, "beta_fast": 8.0, "beta_slow": 1.0,
              "rope_theta": 10000.0, "truncate": False},
    )
    write_qwen4_family(target)
    write_mmproj(target, proj_dim=64, stem="qwen4exp_mmproj")
    write_mmproj(target, proj_dim=32, stem="qwen4exp_mmproj_bad")
    write_mtp_companion(target, vocab, shared=False, stem="qwen4exp_mtp_full", seed=7201)
    write_mtp_companion(target, vocab, shared=True, stem="qwen4exp_mtp_shared", seed=7202)
    write_mtp_companion(target, vocab, shared=True, stem="qwen4exp_mtp_bad", block_count=5, seed=7203)
    write_dflash2_gguf(target, vocab)
    write_dspark_gguf(target, vocab)
    write_hf_drafters(target, vocab)
