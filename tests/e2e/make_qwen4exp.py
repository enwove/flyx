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
from flyx_ref.qwen4exp import logits as reference_logits, q8_inputs
from make_gguf import F8_E4M3, _retype, e4m3_codes


def _add_mtp_block(w, block_idx, H, C, R, D, I, vocab, rng, include_unused_indexer=True):
    p = f"blk.{block_idx}."
    W = C * H

    def add_mat(name, shape, scale=0.08):
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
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

    add_mat(p + "attn_q.weight", (2 * 2 * D, H), H ** -0.5)
    add_mat(p + "attn_k.weight", (1 * D, H), H ** -0.5)
    add_mat(p + "attn_v.weight", (1 * D, H), H ** -0.5)
    add_mat(p + "attn_output.weight", (H, 2 * D), (2 * D) ** -0.5)
    add_norm(p + "attn_q_norm.weight", D)
    add_norm(p + "attn_k_norm.weight", D)
    if include_unused_indexer:
        add_mat(p + "indexer.q_proj.weight", (2 * D, H), H ** -0.5)
        add_mat(p + "indexer.k_proj.weight", (D, H), H ** -0.5)
        add_norm(p + "indexer.q_norm.weight", D)
        add_norm(p + "indexer.k_norm.weight", D)

    add_mat(p + "ffn_gate_inp.weight", (4, H), H ** -0.5)
    add_mat(p + "ffn_gate_exps.weight", (4, I, H), H ** -0.5)
    add_mat(p + "ffn_up_exps.weight", (4, I, H), H ** -0.5)
    add_mat(p + "ffn_down_exps.weight", (4, H, I), I ** -0.5)
    add_mat(p + "ffn_gate_shexp.weight", (I, H), H ** -0.5)
    add_mat(p + "ffn_up_shexp.weight", (I, H), H ** -0.5)
    add_mat(p + "ffn_down_shexp.weight", (H, I), I ** -0.5)
    add_norm(p + "ffn_gate_inp_shexp.weight", H, mean=0.0, sd=0.1)


def write_fixture(out, ple, mixed=False, mmq=False, embedded_mtp=False, wide=False):
    torch.manual_seed(31415)
    H, C, D, I, R = 64, 4, 32, 64, 16
    E, K = 4, 2
    if wide:
        # Mapped expert pages: every expert plane past the driver's 2 MiB mapping granularity (32 experts of 256 x 512,
        # Q8_0 gate and down 4.5 MB, Q4_0 up 2.4 MB). No logits oracle: the test compares placements of one engine.
        H, I, E, K = 512, 256, 32, 4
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
    if embedded_mtp:
        stem = "qwen4exp_embedded_mtp"
    elif wide:
        stem = "qwen4exp_wide"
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
        "context_length": 128,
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
    ratios = [0, 4 if ple else 0]
    if embedded_mtp:
        ratios.append(0)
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
        if wide:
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
        _add_mtp_block(w, 2, H, C, R, D, I, len(tokens), np.random.default_rng(7001))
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
    write_fixture(target, False, wide=True)
    write_mmproj(target, proj_dim=64, stem="qwen4exp_mmproj")
    write_mmproj(target, proj_dim=32, stem="qwen4exp_mmproj_bad")
    write_mtp_companion(target, vocab, shared=False, stem="qwen4exp_mtp_full", seed=7201)
    write_mtp_companion(target, vocab, shared=True, stem="qwen4exp_mtp_shared", seed=7202)
    write_mtp_companion(target, vocab, shared=True, stem="qwen4exp_mtp_bad", block_count=5, seed=7203)
    write_dflash2_gguf(target, vocab)
    write_dspark_gguf(target, vocab)
    write_hf_drafters(target, vocab)
