# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Teacher-forced Qwen4Exp text equations on CPU doubles and original checkpoint weights.  bf16_inputs: the inputs of
the linears the engine runs on its bf16 GEMMs rounded once to bf16 as it rounds them (flyx_ref.load.a16_of's rule:
K % 32 == 0), as cpu_ref and the CUDA backend compute; not the router's (a float32 file's, as make_qwen4exp.py
writes it: lin_f32), the shared expert's gate's (a vector), the head's (three bf16 parts) or the experts'.  Without
it, the model's own arithmetic (transformers')."""
import math

import torch
from torch.nn import functional as F

from .target import attention, rms_norm, rope, round_bf16


def _norm(x, module):
    shape = x.shape[-1:] if module.group_size is None else x.shape[-2:]
    return rms_norm(x, module.weight.double().reshape(shape), module.eps, 1.0)


def _linear(x, module, a16):
    w = module.weight.double()
    return F.linear(round_bf16(x) if a16 and w.shape[-1] % 32 == 0 else x, w)


def _mix(wide, hc, a16):
    normalized = _norm(wide, hc.hc_norm)
    flat = normalized.flatten(1)
    streams = wide.shape[1]
    low = F.silu(_linear(flat, hc.input_mix_weight_down, a16) / streams)
    selector = _linear(low, hc.input_mix_weight_up, a16).sigmoid().reshape_as(wide)
    body = (selector * normalized).mean(1)
    inject = hc.block_inject_weight
    return body, None if inject is None else 2 * (_linear(flat, inject, a16) / streams).sigmoid().unsqueeze(-1)


def _causal(x, module, dilation=1):
    channels = x.shape[-1]
    weight = module.weight.double()
    padded = F.pad(x.T.unsqueeze(0), ((weight.shape[-1] - 1) * dilation, 0))
    return F.conv1d(padded, weight, groups=channels, dilation=dilation)[0].T


def _gdn(x, g, a16):
    qkv = F.silu(_causal(_linear(x, g.in_proj_qkv, a16), g.conv1d))
    q, k, v = qkv.split([g.key_dim, g.key_dim, g.value_dim], -1)
    dim, vdim = g.head_k_dim, g.head_v_dim
    v = v.reshape(len(x), -1, vdim)
    def heads(z):
        z = z.reshape(len(x), -1, dim)
        z = z * torch.rsqrt(z.square().sum(-1, keepdim=True) + 1e-6)
        return z.repeat_interleave(v.shape[1] // z.shape[1], 1)
    q, k = heads(q) / math.sqrt(dim), heads(k)
    decay = (-g.A_log.double().exp() * F.softplus(_linear(x, g.in_proj_a, a16) + g.dt_bias.double())).exp()
    beta = _linear(x, g.in_proj_b, a16).sigmoid()
    state = x.new_zeros(v.shape[1], dim, vdim)
    outputs = []
    for t in range(len(x)):
        state = state * decay[t, :, None, None]
        error = v[t] - torch.einsum("hd,hdv->hv", k[t], state)
        state += k[t, :, :, None] * (beta[t, :, None] * error)[:, None, :]
        outputs.append(torch.einsum("hd,hdv->hv", q[t], state))
    z = _linear(x, g.in_proj_z, a16).reshape_as(v)
    y = rms_norm(torch.stack(outputs), g.norm.weight.double(), g.norm.variance_epsilon)
    gated = F.silu(z) if g.norm.activation == "silu" else z.sigmoid()  # output_gate_type
    return _linear((y * gated).flatten(1), g.out_proj, a16)


def _rope_yarn(x, pos, rp, rot_dim):
    theta = float(rp["rope_theta"])
    if rp.get("rope_type", "default") != "yarn":
        return rope(x, pos, theta, rot_dim)
    factor = float(rp["factor"])
    orig_ctx = int(rp["original_max_position_embeddings"])
    beta_fast = float(rp.get("beta_fast") or 32.0)
    beta_slow = float(rp.get("beta_slow") or 1.0)
    truncate = rp.get("truncate", True)
    attn_factor = rp.get("attention_factor")
    if attn_factor is None:
        mscale = rp.get("mscale")
        mscale_all_dim = rp.get("mscale_all_dim")
        get_mscale = lambda s, m=1.0: 1.0 if s <= 1.0 else (0.1 * m * math.log(s) + 1.0)
        attn_factor = (get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)
                       if (mscale and mscale_all_dim) else get_mscale(factor))
    attn_factor = float(attn_factor)
    half = rot_dim // 2
    idx = torch.arange(half, dtype=torch.float64)
    pos_freqs = theta ** ((2.0 * idx) / rot_dim)
    low = (rot_dim * math.log(orig_ctx / (beta_fast * 2.0 * math.pi))) / (2.0 * math.log(theta))
    high = (rot_dim * math.log(orig_ctx / (beta_slow * 2.0 * math.pi))) / (2.0 * math.log(theta))
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0.0), min(high, float(rot_dim - 1))
    if low == high:
        high += 0.001
    ramp = ((idx - low) / (high - low)).clamp(0.0, 1.0)
    extrap = 1.0 - ramp
    inv = (1.0 / (factor * pos_freqs)) * (1.0 - extrap) + (1.0 / pos_freqs) * extrap
    ang = pos[:, None].double() * inv[None, :]
    c = ang.cos()[:, None, :] * attn_factor
    s = ang.sin()[:, None, :] * attn_factor
    x1, x2 = x[..., :half], x[..., half:rot_dim]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., rot_dim:]], dim=-1)


def _attention(x, a, cfg, a16):
    t, dim = len(x), a.head_dim
    pos = torch.arange(t)
    rp = cfg.rope_parameters
    rot = int(dim * rp["partial_rotary_factor"])
    def rotate(z, p):
        return _rope_yarn(z, p, rp, rot)
    q, gate = _linear(x, a.q_proj, a16).reshape(t, -1, 2 * dim).chunk(2, -1)
    q = rotate(_norm(q, a.q_norm), pos)
    k = rotate(_norm(_linear(x, a.k_proj, a16).reshape(t, -1, dim), a.k_norm), pos)
    v = _linear(x, a.v_proj, a16).reshape_as(k)
    mask = pos[:, None] >= pos
    ix = a.indexer
    group = ix.compress_ratio
    if t >= (ix.block_topk + 1) * group:
        d = ix.index_head_dim
        iq, raw = _linear(x, ix.index_qk_proj, a16).reshape(t, -1, d).split([ix.index_n_heads, ix.index_kv_heads], 1)
        iq = rotate(_norm(iq, ix.q_layernorm), pos)
        starts = torch.arange(0, t - group + 1, group)
        pooled = raw[:len(starts) * group].reshape(len(starts), group, ix.index_kv_heads, d).mean(1)
        keys = rotate(_norm(pooled, ix.k_layernorm), starts)
        for i in range(t):
            count = (i + 1) // group
            if count <= ix.block_topk:
                continue
            scores = (iq[i] @ keys[:count, 0].T).relu().sum(0)
            keep = scores.argsort(descending=True, stable=True)[:ix.block_topk]
            mask[i, :count * group] = False
            mask[i, (group * keep[:, None] + torch.arange(group)).flatten()] = True
    y = attention(q, k, v, dim ** -0.5, mask) * gate.sigmoid()
    return _linear(y.flatten(1), a.o_proj, a16)


def q8_inputs(x):
    """GGML's per-block activation rounding before a packed weight projection."""
    blocks = x.float().reshape(*x.shape[:-1], -1, 32)
    scale = blocks.abs().amax(-1, keepdim=True) / 127
    codes = (blocks / torch.where(scale == 0, 1, scale)).round()
    return (codes.to(x.dtype) * scale.to(x.dtype)).reshape_as(x)


def _experts(x, m, q8, a16):
    scores = _linear(x, m.gate, False)
    vals, ids = scores.topk(m.gate.top_k)
    # The kept experts' share of the softmax over all of them, renormalized among them unless norm_topk_prob is false
    weights = vals.softmax(-1) if m.gate.norm_topk_prob else scores.softmax(-1).gather(-1, ids)
    routed = q8_inputs(x) if q8 else x
    out = x.new_zeros(x.shape)
    for r in range(len(x)):
        for expert, weight in zip(ids[r], weights[r]):
            g, u = (m.experts.gate_up_proj[expert].double() @ routed[r]).chunk(2)
            out[r] += weight * (m.experts.down_proj[expert].double() @ (F.silu(g) * u))
    return out + _linear(x, m.shared_expert_gate, False).sigmoid() * _dense(x, m.shared_expert, a16)


def _dense(x, mlp, a16):
    """A SwiGLU MLP: the shared expert, and the dense Qwen4 sizes' (4B, 27B) FFN in place of the routed experts."""
    return _linear(F.silu(_linear(x, mlp.gate_proj, a16)) * _linear(x, mlp.up_proj, a16), mlp.down_proj, a16)


def _ffn(x, mlp, q8, a16):
    return _experts(x, mlp, q8, a16) if hasattr(mlp, "experts") else _dense(x, mlp, a16)


def _ple(wide, tokens, b, a16):
    e = b.ple_embedding
    mul = e.layer_multipliers.tolist()
    offsets, sizes = e.ngram_heads_offsets.tolist(), e.ngram_heads_vocab_sizes.tolist()
    history, ids = [], []
    for token in tokens:
        neighbors = [token] + (history[::-1] + [e.eos_token_id] * len(mul))[:len(mul) - 1]
        mixed, row = neighbors[0] * mul[0], []
        for order in range(1, len(mul)):
            mixed ^= neighbors[order] * mul[order]
            for sub in range(e.heads_per_ngram):
                h = (order - 1) * e.heads_per_ngram + sub
                row.append(offsets[h] + mixed % sizes[h])
        ids.append(row)
        history = [] if token == e.eos_token_id else (history + [token])[-len(mul):]
    embed = e.ngram_embedding.weight[torch.tensor(ids)].double().flatten(1)
    k = _norm(_linear(embed, b.key_proj, a16).reshape_as(wide), b.norm_key)
    alignment = (_norm(wide, b.norm_query) * k).sum(-1, keepdim=True) / math.sqrt(wide.shape[-1])
    gate = (alignment.sign() * alignment.abs().clamp_min(1e-6).sqrt()).sigmoid()
    y = gate * _linear(embed, b.value_proj, a16)[:, None, :]
    conv = _causal(_norm(y, b.norm_conv).flatten(1), b.conv1d, b.conv1d.dilation[0])
    return wide + (y + F.silu(conv).reshape_as(wide))


@torch.inference_mode()
def logits(model, tokens, q8_expert_layers=(), bf16_inputs=True):
    cfg, trunk = model.config, model.model
    x = trunk.embed_tokens.weight[tokens].double()[:, None, :].expand(-1, cfg.hc_count, -1)
    for index, layer in enumerate(trunk.layers):
        if layer.ple is not None:
            x = _ple(x, tokens, layer.ple, bf16_inputs)
        body, inject = _mix(x, layer.attn_hyper_connection, bf16_inputs)
        y = (_gdn(body, layer.linear_attn, bf16_inputs) if layer.layer_type == "linear_attention"
             else _attention(body, layer.self_attn, cfg, bf16_inputs))
        x = x + inject * y[:, None, :]
        body, inject = _mix(x, layer.mlp_hyper_connection, bf16_inputs)
        x = x + inject * _ffn(body, layer.mlp, index in q8_expert_layers, bf16_inputs)[:, None, :]
    out, _ = _mix(x, trunk.hyper_connection_mixer, bf16_inputs)
    return _linear(out, model.lm_head, False)


@torch.inference_mode()
def plain_logits(model, tokens, layer_norms, final_norm, bf16_inputs=True):
    """The same layers on one residual stream, without hyper-connections: x += mixer(norm(x)), x += ffn(norm(x)), the
    logits of norm(x).  layer_norms: each layer's (mixer's, FFN's) norm; norms are modules with a zero-centered weight
    (Qwen's) and eps, as Qwen4ExpTextRMSNorm.  bf16_inputs as logits'."""
    cfg, trunk = model.config, model.model
    x = trunk.embed_tokens.weight[tokens].double()
    for layer, (mixer_norm, ffn_norm) in zip(trunk.layers, layer_norms):
        h = _norm(x, mixer_norm)
        x = x + (_gdn(h, layer.linear_attn, bf16_inputs) if layer.layer_type == "linear_attention"
                 else _attention(h, layer.self_attn, cfg, bf16_inputs))
        x = x + _ffn(_norm(x, ffn_norm), layer.mlp, False, bf16_inputs)
    return _linear(_norm(x, final_norm), model.lm_head, False)
