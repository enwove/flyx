# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""NemoChonk (Mistral 5) in float64, read from a GGUF file in llama.cpp's `nemochonk` layout.

The text model, its MTP layer and the GGUF blocks it is stored in, written from the architecture as the model cards
and Mistral's vLLM fork define it (docs/prior-art.md), with no transformers model to lean on:

* blocks: one mixer (`M` a gated DeltaProduct "GDP", `*` NoPE MQA with a DSA lightning indexer) and an optional FFN
  (`-` dense squared ReLU, `E` latent shortcut MoE); the kind of block b follows from `head_count_kv[b]` (0: GDP),
  `feed_forward_length[b]` (> 0: dense) and `expert_feed_forward_length[b]` (> 0: MoE);
* a wide residual of `hyper_connection.count` streams, all starting as the token's embedding row: a read is
  RMSNorm(sum_s read_s X_s) times the sublayer's norm, a write X_s <- rho_s X_s + omega_s u (rho the diagonal of
  `hc_*_mix`, read as stored, F32 or BF16); a block reads its mixer input and its MoE shortcut from the streams it
  starts with, its FFN input from the streams the mixer wrote;
* GDP: q | k_j | v_j projected (k, v and beta rows update-major, as the GGUF stores them), a causal depthwise conv
  of `ssm.conv_kernel` taps (the last one on the current token) then SiLU, L2-normed q and k (eps 1e-6), beta =
  sigmoid, one log-decay g = softplus(alpha + dt) * ssm_a per head and token (floored at `ssm.decay_min` when that
  is below 0), the state [dv, dk] decayed once and then updated by UPDATES delta rules in order, read after the last
  one with 1 / sqrt(dk); the output gated by silu(z), RMS-normed per head, times `ssm_norm`;
* attention: q heads of `key_length` over one K/V head, no rotary, scale 1 / sqrt(key_length), softmax over the
  positions the indexer selects: every visible one while at most `top_k` are visible, else the `top_k` best by
  sum_h w_h relu(q_h . k_s) (w = indexer.proj a / sqrt(dim * heads); its query from a LayerNorm of a, its key a
  LayerNorm of a projection, written before it is scored), ties to the lower position;
* MoE: router logits z from the shortcut read, p = sigmoid(z); the `expert_used_count` best of p + b ("score") or
  z + b ("logit"), ties to the lower expert; weights p / sum p (no epsilon) times `expert_weights_scale`; the latent
  path RMSNorm(sum_k w_k down_k(act(up_k(latent_down x)))) times `ffn_routed_norm`, then `ffn_latent_up`; plus the
  shared expert on the FFN read; act(s) = (16 tanh(max(s, 0) / 16))^2 everywhere;
* the head reads the streams with `hc_head_read` and `output_norm` (the hidden the MTP takes), logits untied;
* MTP: x0 = eh_proj [RMSNorm(embed t); RMSNorm(h)], attention of its own (own caches) on RMSNorm(x0), then its MoE
  routed from RMSNorm(x0) times `ffn_pre_exp_norm` when the file has one (pre-attention, Nano), else from the FFN
  norm's output (Flash), the shared expert on the FFN norm's output; g = RMSNorm(x2) times `shared_head_norm`,
  logits through the target's head.  Entry j of its cache is (h_j, t_{j+1}), no extra (t_0, h = 0) entry; a draft
  step reads (anchor, h_{p-1}), the next ones (d_{i-1}, g_{i-1}).

Tensors decode to float64 exactly from F32, F16, BF16, Q8_0 and MXFP4 (an MXFP4 block scale of 0xFF, NaN in the
OCP format and 2^128 in ggml's, is refused).  `load` reads a model and, when given, an `mtp-*.gguf` sidecar.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ARCH = "nemochonk"
UPDATES = 3       # delta-rule updates a GDP mixer makes per token (llama.cpp fixes it; the GGUF does not say)
ACT_CLAMP = 16.0  # the squared ReLU's tanh clamp (likewise)
L2_EPS = 1e-6     # the GDP q / k L2 norm's epsilon (likewise)

# GGML tensor types decoded here
F32, F16, Q8_0, BF16, MXFP4 = 0, 1, 8, 30, 39
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def decode(raw, ggml_type: int, count: int) -> np.ndarray:
    """`count` values of a tensor of GGML type `ggml_type` from its bytes, as float64 (flat, ne0 fastest)."""
    raw = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)
    if ggml_type == F32:
        values = raw.view("<f4")
    elif ggml_type == F16:
        values = raw.view("<f2")
    elif ggml_type == BF16:
        values = (raw.view("<u2").astype(np.uint32) << 16).view("<f4")
    elif ggml_type == Q8_0:  # 34 bytes per 32 values: a binary16 scale, then 32 int8
        blocks = raw.reshape(-1, 34)
        values = blocks[:, :2].copy().view("<f2").astype(np.float64) * blocks[:, 2:].copy().view(np.int8)
    elif ggml_type == MXFP4:  # 17 bytes per 32 values: an E8M0 scale, byte j holding value j (low) and j + 16 (high)
        blocks = raw.reshape(-1, 17)
        exponent = blocks[:, :1].astype(np.int32)
        if (exponent == 0xFF).any():
            raise ValueError("MXFP4 block scale 0xFF (NaN in OCP MX, 2^128 in ggml): refused")
        codes = np.concatenate([blocks[:, 1:] & 0x0F, blocks[:, 1:] >> 4], axis=1)
        values = np.ldexp(_E2M1[codes], exponent - 127)
    else:
        raise ValueError(f"GGML type {ggml_type} is not one this reference reads")
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size != count:
        raise ValueError(f"{values.size} values decoded, {count} expected")
    return values


def bf16_round(x) -> np.ndarray:
    """x through float32 to bfloat16 (round to nearest, ties to even), back in float64."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    bits = ((bits.astype(np.uint64) + 0x7FFF + ((bits >> 16) & 1)) >> 16 << 16).astype(np.uint32)
    return bits.view(np.float32).astype(np.float64)


def read_gguf(path) -> tuple[dict, dict]:
    """The metadata of a GGUF file (key -> value) and its tensors (name -> (float64 array, GGML type)); an array's
    shape is the GGUF's dims reversed (row-major, ne0 last), trailing dims of 1 dropped."""
    from gguf import GGUFReader  # the pinned reader parses the container; the blocks are decoded above

    reader = GGUFReader(str(path))
    kv = {name: f.contents() for name, f in reader.fields.items() if not name.startswith("GGUF.")}
    tensors = {}
    for t in reader.tensors:
        dims = [int(d) for d in t.shape]
        while len(dims) > 1 and dims[-1] == 1:  # llama-quantize writes every tensor with 4 dims
            dims.pop()
        raw = reader.data[t.data_offset:t.data_offset + t.n_bytes]
        tensors[t.name] = (decode(raw, int(t.tensor_type), int(t.n_elements)).reshape(dims[::-1]), int(t.tensor_type))
    return kv, tensors


@dataclass(frozen=True)
class Config:
    n_embd: int
    n_vocab: int
    n_layer: int                       # trunk blocks (the MTP block, if any, is block n_layer)
    head_count_kv: tuple[int, ...]     # every block's, the MTP's last: 0 GDP, 1 attention
    ffn_length: tuple[int, ...]        # dense FFN width (0: none)
    expert_ffn_length: tuple[int, ...]  # expert width (0: no MoE)
    n_head: int                        # attention query heads
    head_dim: int                      # attention head dim (K and V)
    n_expert: int
    n_expert_used: int
    expert_weights_scale: float
    latent: int
    idx_heads: int
    idx_dim: int
    idx_top_k: int
    eps_rms: float
    eps_ln: float
    conv_kernel: int
    ssm_heads: int
    ssm_dk: int
    ssm_dv: int
    bias_on_logits: bool
    decay_min: float                   # a floor on the GDP log-decay where below 0 (0: none, llama.cpp's rule)
    n_stream: int
    n_nextn: int                       # MTP blocks the file describes (0 or 1)

    @property
    def conv_channels(self) -> int:
        return self.ssm_heads * (self.ssm_dk + UPDATES * (self.ssm_dk + self.ssm_dv))

    def attention(self, b: int) -> bool:
        return self.head_count_kv[b] > 0

    def moe(self, b: int) -> bool:
        return self.expert_ffn_length[b] > 0

    def dense(self, b: int) -> bool:
        return self.ffn_length[b] > 0

    def kind(self, b: int) -> str:
        """Block b as the layer pattern writes it: M- M *E ME (and the other mixer and FFN pairs)."""
        return ("*" if self.attention(b) else "M") + ("E" if self.moe(b) else "-" if self.dense(b) else "")


def config_from_kv(kv: dict, tensors: dict | None = None) -> Config:
    """The model's description from its GGUF keys (llama.cpp's names); refuses what NemoChonk is not."""
    if kv.get("general.architecture") != ARCH:
        raise ValueError(f"not a {ARCH} file: general.architecture {kv.get('general.architecture')!r}")
    missing = object()

    def get(key, default=missing):
        value = kv.get(f"{ARCH}.{key}", default)
        if value is missing:
            raise ValueError(f"{ARCH}.{key} missing")
        return value

    n_block = int(get("block_count"))
    n_nextn = int(get("nextn_predict_layers", 0))

    def per_block(key):
        value = get(key)
        values = [int(v) for v in value] if isinstance(value, list) else [int(value)] * n_block
        if len(values) != n_block:
            raise ValueError(f"{ARCH}.{key}: {len(values)} entries for {n_block} blocks")
        return tuple(values)

    bias_space = get("router_bias_space")
    if bias_space not in ("score", "logit"):
        raise ValueError(f"router bias space {bias_space!r}")
    heads, inner = int(get("ssm.group_count")), int(get("ssm.inner_size"))
    if heads <= 0 or int(get("ssm.time_step_rank")) != heads or inner % heads:
        raise ValueError("GDP heads: ssm.time_step_rank must equal ssm.group_count and divide ssm.inner_size")
    if int(get("expert_gating_func")) != 2 or int(get("expert_shared_count")) != 1:
        raise ValueError("NemoChonk routes by sigmoid with one shared expert")
    norm_weights = get("expert_weights_norm")
    if not isinstance(norm_weights, (bool, np.bool_)) or not norm_weights:
        raise ValueError(f"expert_weights_norm {norm_weights!r}: NemoChonk normalizes the kept weights (true)")
    if int(get("attention.key_length")) != int(get("attention.value_length")):
        raise ValueError("attention key and value heads differ in size")
    n_vocab = int(kv.get(f"{ARCH}.vocab_size", 0))
    if tensors is not None and "token_embd.weight" in tensors:
        n_vocab = tensors["token_embd.weight"][0].shape[0]
    cfg = Config(
        n_embd=int(get("embedding_length")), n_vocab=n_vocab, n_layer=n_block - n_nextn,
        head_count_kv=per_block("attention.head_count_kv"), ffn_length=per_block("feed_forward_length"),
        expert_ffn_length=per_block("expert_feed_forward_length"), n_head=int(get("attention.head_count")),
        head_dim=int(get("attention.key_length")), n_expert=int(get("expert_count")),
        n_expert_used=int(get("expert_used_count")), expert_weights_scale=float(get("expert_weights_scale")),
        latent=int(get("moe_latent_size")),
        idx_heads=int(get("attention.indexer.head_count")), idx_dim=int(get("attention.indexer.key_length")),
        idx_top_k=int(get("attention.indexer.top_k")), eps_rms=float(get("attention.layer_norm_rms_epsilon")),
        eps_ln=float(get("attention.layer_norm_epsilon")), conv_kernel=int(get("ssm.conv_kernel")),
        ssm_heads=heads, ssm_dk=int(get("ssm.state_size")), ssm_dv=inner // heads,
        bias_on_logits=bias_space == "logit", decay_min=float(get("ssm.decay_min", 0.0)),
        n_stream=int(get("hyper_connection.count")), n_nextn=n_nextn)
    if n_nextn not in (0, 1) or cfg.n_layer <= 0:
        raise ValueError(f"{n_block} blocks with {n_nextn} MTP blocks")
    for b in range(n_block):
        if cfg.head_count_kv[b] not in (0, 1):
            raise ValueError(f"block {b}: {cfg.head_count_kv[b]} K/V heads (NemoChonk: 0 GDP, 1 attention)")
        if cfg.dense(b) and cfg.moe(b):
            raise ValueError(f"block {b}: a dense FFN and experts")
        if cfg.moe(b) and cfg.expert_ffn_length[b] != cfg.expert_ffn_length[next(i for i in range(n_block)
                                                                                   if cfg.moe(i))]:
            raise ValueError("experts of different widths")
    if n_nextn and (not cfg.attention(cfg.n_layer) or not cfg.moe(cfg.n_layer) or cfg.dense(cfg.n_layer)):
        raise ValueError("the MTP block must be attention and experts")
    if not 0 < cfg.n_expert_used <= cfg.n_expert or cfg.idx_top_k <= 0 or cfg.n_stream <= 0:
        raise ValueError("expert, indexer or stream counts")
    return cfg


def weight_shapes(cfg: Config, *, trunk: bool = True, mtp: bool = True,
                  mtp_shortcut: bool = True) -> dict[str, tuple[int, ...]]:
    """Every tensor a model (trunk) and its MTP block hold: name -> row-major shape (the GGUF dims reversed).
    mtp_shortcut: the MTP block has its own `ffn_pre_exp_norm` (Nano's)."""
    D, V, S = cfg.n_embd, cfg.n_vocab, cfg.n_stream
    H, DK, DV = cfg.ssm_heads, cfg.ssm_dk, cfg.ssm_dv
    shapes = {}
    if trunk:
        shapes.update({"token_embd.weight": (V, D), "output.weight": (V, D), "output_norm.weight": (D,),
                       "hc_head_read.weight": (S,)})
    blocks = list(range(cfg.n_layer)) if trunk else []
    if mtp and cfg.n_nextn:
        blocks.append(cfg.n_layer)
    for b in blocks:
        draft, p = b >= cfg.n_layer, f"blk.{b}."
        shapes[p + "attn_norm.weight"] = (D,)
        if draft:
            shapes.update({p + "nextn.eh_proj.weight": (D, 2 * D), p + "nextn.enorm.weight": (D,),
                           p + "nextn.hnorm.weight": (D,), p + "nextn.shared_head_norm.weight": (D,)})
        else:
            shapes.update({p + "hc_attn_read.weight": (S,), p + "hc_attn_write.weight": (S,),
                           p + "hc_attn_mix.weight": (S, S)})
        if cfg.attention(b):
            HQ, DH, HI, DI = cfg.n_head, cfg.head_dim, cfg.idx_heads, cfg.idx_dim
            shapes.update({p + "attn_q.weight": (HQ * DH, D), p + "attn_k.weight": (DH, D),
                           p + "attn_v.weight": (DH, D), p + "attn_output.weight": (D, HQ * DH),
                           p + "indexer.q_norm.weight": (D,), p + "indexer.q_norm.bias": (D,),
                           p + "indexer.attn_q_b.weight": (HI * DI, D), p + "indexer.attn_k.weight": (DI, D),
                           p + "indexer.k_norm.weight": (DI,), p + "indexer.k_norm.bias": (DI,),
                           p + "indexer.proj.weight": (HI, D)})
        else:
            shapes.update({p + "attn_q.weight": (H * DK, D), p + "attn_k.weight": (UPDATES * H * DK, D),
                           p + "attn_v.weight": (UPDATES * H * DV, D), p + "attn_gate.weight": (H * DV, D),
                           p + "attn_output.weight": (D, H * DV), p + "ssm_alpha.weight": (H, D),
                           p + "ssm_beta.weight": (UPDATES * H, D),
                           p + "ssm_conv1d.weight": (cfg.conv_channels, cfg.conv_kernel), p + "ssm_a.weight": (H,),
                           p + "ssm_dt.bias": (H,), p + "ssm_norm.weight": (H * DV,)})
        if not (cfg.dense(b) or cfg.moe(b)):
            continue
        shapes[p + "ffn_norm.weight"] = (D,)
        if not draft:
            shapes.update({p + "hc_ffn_read.weight": (S,), p + "hc_ffn_write.weight": (S,),
                           p + "hc_ffn_mix.weight": (S, S)})
        if cfg.dense(b):
            shapes.update({p + "ffn_up.weight": (cfg.ffn_length[b], D), p + "ffn_down.weight": (D, cfg.ffn_length[b])})
            continue
        E, L, F = cfg.n_expert, cfg.latent, cfg.expert_ffn_length[b]
        if not draft:
            shapes[p + "hc_moe_read.weight"] = (S,)
        if not draft or mtp_shortcut:
            shapes[p + "ffn_pre_exp_norm.weight"] = (D,)
        shapes.update({p + "ffn_gate_inp.weight": (E, D), p + "exp_probs_b.bias": (E,),
                       p + "ffn_latent_down.weight": (L, D), p + "ffn_up_exps.weight": (E, F, L),
                       p + "ffn_down_exps.weight": (E, L, F), p + "ffn_routed_norm.weight": (L,),
                       p + "ffn_latent_up.weight": (D, L), p + "ffn_up_shexp.weight": (F, D),
                       p + "ffn_down_shexp.weight": (D, F)})
    return shapes


def _rms_norm(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _layer_norm(x, w, b, eps):
    centred = x - np.mean(x, axis=-1, keepdims=True)
    return centred / np.sqrt(np.mean(centred * centred, axis=-1, keepdims=True) + eps) * w + b


def _l2_norm(x):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + L2_EPS)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x):
    return x * _sigmoid(x)


def _softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def act(s):
    """The squared ReLU of every FFN here, its input clamped by a tanh: (16 tanh(max(s, 0) / 16))^2."""
    return np.square(ACT_CLAMP * np.tanh(np.maximum(s, 0.0) / ACT_CLAMP))


class State:
    """One sequence: how many positions it holds, each GDP block's conv window (its last conv_kernel - 1 raw inputs)
    and state [heads, dv, dk], each attention block's K, V and index keys (a row a position).  The MTP's state is
    one of these with its block's caches alone."""

    def __init__(self):
        self.n = 0
        self.conv: dict[int, np.ndarray] = {}
        self.ssm: dict[int, np.ndarray] = {}
        self.cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def clone(self) -> State:
        other = State()
        other.n = self.n
        other.conv = {b: a.copy() for b, a in self.conv.items()}
        other.ssm = {b: a.copy() for b, a in self.ssm.items()}
        other.cache = {b: tuple(a.copy() for a in kv) for b, kv in self.cache.items()}
        return other

    def truncate(self, n: int) -> None:
        """Keep the first n positions (attention caches alone: a recurrent state cannot go back)."""
        if self.conv or self.ssm:
            raise ValueError("a GDP state cannot be rewound")
        self.n = n
        self.cache = {b: tuple(a[:n] for a in kv) for b, kv in self.cache.items()}


@dataclass
class Trace:
    """What a pass chose, for robustness checks and comparisons.  index: (block, position, the positions selected,
    the gap between the last selected and the first left-out score) for every row past top_k; experts: (block,
    position, the experts best first, the gap between the last chosen and the first left-out key); floor: the GDP
    log-decays below the floor, and all of them."""
    index: list = field(default_factory=list)
    experts: list = field(default_factory=list)
    floor: list = field(default_factory=lambda: [0, 0])


class NemoChonk:
    """The model from its tensors (name -> float64 array in the shapes of weight_shapes).

    coarse: every linear's weights and inputs rounded to bfloat16 (the experts' too), the roughest an engine reads
    them; gdp_form: "steps" (the UPDATES delta rules one after another) or "product" (the same transition as one
    product of generalized Householder factors, for the self-test)."""

    def __init__(self, cfg: Config, weights: dict, *, coarse: bool = False, gdp_form: str = "steps"):
        if gdp_form not in ("steps", "product"):
            raise ValueError(gdp_form)
        self.cfg, self.w, self.coarse, self.gdp_form = cfg, weights, coarse, gdp_form
        self.has_mtp = cfg.n_nextn > 0
        self.mtp_shortcut = self.has_mtp and f"blk.{cfg.n_layer}.ffn_pre_exp_norm.weight" in weights
        want = weight_shapes(cfg, mtp=self.has_mtp, mtp_shortcut=self.mtp_shortcut)
        if set(want) != set(weights):
            raise ValueError(f"tensors: missing {sorted(set(want) - set(weights))}, "
                             f"unexpected {sorted(set(weights) - set(want))}")
        for name, shape in want.items():
            if tuple(weights[name].shape) != shape:
                raise ValueError(f"{name}: shape {tuple(weights[name].shape)}, expected {shape}")
            if name.endswith("_mix.weight"):  # a retention: a diagonal, every stream kept apart
                mix = weights[name]
                if np.any(mix - np.diag(np.diag(mix))):
                    raise ValueError(f"{name}: a stream mix that is not diagonal")
            if name.endswith("ssm_a.weight") and np.any(weights[name] > 0):
                raise ValueError(f"{name}: a positive decay rate")
        self._rounded: dict[str, np.ndarray] = {}

    def new_state(self) -> State:
        return State()

    # -- building blocks

    def _weight(self, name):
        if not self.coarse:
            return self.w[name]
        if name not in self._rounded:
            self._rounded[name] = bf16_round(self.w[name])
        return self._rounded[name]

    def _lin(self, x, name):
        """x times the linear `name` ([out, in]) transposed."""
        return (bf16_round(x) if self.coarse else x) @ self._weight(name).T

    def _norm(self, x, name):
        return _rms_norm(x, self.w[name], self.cfg.eps_rms)

    def _read(self, streams, read, norm):
        """RMSNorm of the streams [T, S, D] summed with the read weights, times the norm's weights."""
        return self._norm(np.einsum("s,tsd->td", self.w[read], streams), norm)

    def _write(self, streams, mix, write, update):
        rho, omega = np.diag(self.w[mix]), self.w[write]
        return rho[None, :, None] * streams + omega[None, :, None] * update[:, None, :]

    def _gdp(self, b, x, state, trace):
        cfg, p = self.cfg, f"blk.{b}."
        H, DK, DV, K, C, T = cfg.ssm_heads, cfg.ssm_dk, cfg.ssm_dv, cfg.conv_kernel, cfg.conv_channels, len(x)
        raw = np.concatenate([self._lin(x, p + "attn_q.weight"), self._lin(x, p + "attn_k.weight"),
                              self._lin(x, p + "attn_v.weight")], axis=1)
        window = np.concatenate([state.conv.get(b, np.zeros((K - 1, C))), raw])
        taps = self.w[p + "ssm_conv1d.weight"]  # [C, K], tap K - 1 on the current token
        conv = sum(window[i:i + T] * taps[:, i] for i in range(K))
        state.conv[b] = window[T:]
        mixed = _silu(conv)
        q = _l2_norm(mixed[:, :H * DK].reshape(T, H, DK))
        k = _l2_norm(mixed[:, H * DK:H * DK * (1 + UPDATES)].reshape(T, UPDATES, H, DK))
        v = mixed[:, H * DK * (1 + UPDATES):].reshape(T, UPDATES, H, DV)
        beta = _sigmoid(self._lin(x, p + "ssm_beta.weight")).reshape(T, UPDATES, H)
        g = _softplus(self._lin(x, p + "ssm_alpha.weight") + self.w[p + "ssm_dt.bias"]) * self.w[p + "ssm_a.weight"]
        if cfg.decay_min < 0:
            if trace is not None:
                trace.floor[0] += int(np.count_nonzero(g < cfg.decay_min))
                trace.floor[1] += g.size
            g = np.maximum(g, cfg.decay_min)
        out, state.ssm[b] = self._recurrence(state.ssm.get(b, np.zeros((H, DV, DK))), q, k, v, beta, g, state.n)
        gated = out * _silu(self._lin(x, p + "attn_gate.weight").reshape(T, H, DV))
        gated = gated / np.sqrt(np.mean(gated * gated, axis=-1, keepdims=True) + cfg.eps_rms)
        return self._lin(gated.reshape(T, H * DV) * self.w[p + "ssm_norm.weight"], p + "attn_output.weight")

    def _recurrence(self, S, q, k, v, beta, g, first):
        """A GDP block's outputs [T, H, dv] at positions first, first + 1, .. for q [T, H, dk], k [T, UPDATES, H, dk],
        v [T, UPDATES, H, dv], beta [T, UPDATES, H] and g [T, H], from the state S [H, dv, dk] before them; and the
        state after them."""
        T, H, DK, DV = *q.shape, v.shape[-1]
        out = np.empty((T, H, DV))
        eye = np.eye(DK)
        for t in range(T):
            if self.gdp_form == "steps":
                S = S * np.exp(g[t])[:, None, None]
                for j in range(UPDATES):
                    error = v[t, j] - np.einsum("hvk,hk->hv", S, k[t, j])
                    S = S + (beta[t, j][:, None] * error)[:, :, None] * k[t, j][:, None, :]
            else:  # S e^g P_0 P_1 P_2 + sum_j beta_j v_j k_j^T P_{j+1} .. P_2, P_j = I - beta_j k_j k_j^T
                P = [eye - beta[t, j][:, None, None] * k[t, j][:, :, None] * k[t, j][:, None, :]
                     for j in range(UPDATES)]
                tail = np.broadcast_to(eye, (H, DK, DK))
                written = np.zeros((H, DV, DK))
                for j in reversed(range(UPDATES)):
                    written = written + (beta[t, j][:, None, None] * v[t, j][:, :, None] * k[t, j][:, None, :]) @ tail
                    tail = P[j] @ tail
                S = np.exp(g[t])[:, None, None] * S @ tail + written
            out[t] = np.einsum("hvk,hk->hv", S, q[t]) / math.sqrt(DK)
        return out, S

    def _attention(self, b, a, state, trace):
        cfg, p = self.cfg, f"blk.{b}."
        HQ, DH, HI, DI, T = cfg.n_head, cfg.head_dim, cfg.idx_heads, cfg.idx_dim, len(a)
        q = self._lin(a, p + "attn_q.weight").reshape(T, HQ, DH)
        new = (self._cached(self._lin(a, p + "attn_k.weight")), self._cached(self._lin(a, p + "attn_v.weight")),
               self._index_key(b, a))
        first = len(state.cache[b][0]) if b in state.cache else 0
        keys, values, index_keys = state.cache[b] = tuple(
            np.concatenate([old, cur]) for old, cur in zip(state.cache.get(b, tuple(c[:0] for c in new)), new))
        index_q = self._lin(_layer_norm(a, self.w[p + "indexer.q_norm.weight"], self.w[p + "indexer.q_norm.bias"],
                                        cfg.eps_ln), p + "indexer.attn_q_b.weight").reshape(T, HI, DI)
        head_w = self._lin(a, p + "indexer.proj.weight") / math.sqrt(DI * HI)
        out = np.empty((T, HQ, DH))
        for t in range(T):
            visible = first + t + 1
            if visible <= cfg.idx_top_k:
                selected = np.arange(visible)
            else:
                score = (np.maximum(index_q[t] @ index_keys[:visible].T, 0.0) * head_w[t][:, None]).sum(0)
                order = np.argsort(-score, kind="stable")  # best first, ties to the lower position
                selected = np.sort(order[:cfg.idx_top_k])
                if trace is not None:
                    gap = score[order[cfg.idx_top_k - 1]] - score[order[cfg.idx_top_k]]
                    trace.index.append((b, visible - 1, tuple(int(s) for s in selected), float(gap)))
            out[t] = self._attend(q[t], keys[selected], values[selected])
        return self._lin(out.reshape(T, HQ * DH), p + "attn_output.weight")

    def _attend(self, q, keys, values):
        """One position's attention [heads, dim]: its queries q [heads, dim] over the selected keys and values."""
        logit = np.einsum("hd,sd->hs", q, keys) / math.sqrt(q.shape[-1])
        prob = np.exp(logit - logit.max(-1, keepdims=True))
        return (prob / prob.sum(-1, keepdims=True)) @ values

    def _cached(self, rows):
        """An attention's keys or values as its cache keeps them."""
        return rows

    def _index_key(self, b, a):
        """The indexer's keys of block b's rows a, as its cache keeps them."""
        p = f"blk.{b}."
        return _layer_norm(self._lin(a, p + "indexer.attn_k.weight"), self.w[p + "indexer.k_norm.weight"],
                           self.w[p + "indexer.k_norm.bias"], self.cfg.eps_ln)

    def _expert(self, x, w):
        """One expert's linear (w [out, in], already rounded when coarse) on one row."""
        return (bf16_round(x) if self.coarse else x) @ w.T

    def _moe(self, b, routed_in, ffn_in, first, trace):
        cfg, p = self.cfg, f"blk.{b}."
        T, K = len(routed_in), cfg.n_expert_used
        logits = self._lin(routed_in, p + "ffn_gate_inp.weight")
        prob = _sigmoid(logits)
        key = (logits if cfg.bias_on_logits else prob) + self.w[p + "exp_probs_b.bias"]
        key = np.where(np.isnan(key), np.inf, key)
        latent = self._lin(routed_in, p + "ffn_latent_down.weight")
        up, down = self._weight(p + "ffn_up_exps.weight"), self._weight(p + "ffn_down_exps.weight")
        routed = np.zeros((T, cfg.latent))
        for t in range(T):
            order = np.argsort(-key[t], kind="stable")  # best first, ties to the lower expert
            chosen = order[:K]
            weight = prob[t, chosen] / prob[t, chosen].sum() * cfg.expert_weights_scale
            if trace is not None:
                gap = key[t, order[K - 1]] - key[t, order[K]] if K < cfg.n_expert else math.inf
                trace.experts.append((b, first + t, tuple(int(e) for e in chosen), float(gap)))
            for e, we in zip(chosen, weight):
                routed[t] += we * self._expert(act(self._expert(latent[t], up[e])), down[e])
        routed = self._lin(self._norm(routed, p + "ffn_routed_norm.weight"), p + "ffn_latent_up.weight")
        shared = self._lin(act(self._lin(ffn_in, p + "ffn_up_shexp.weight")), p + "ffn_down_shexp.weight")
        return routed + shared

    # -- the model

    def _embed(self, tokens, embeds):
        """Each token's row of token_embd; `embeds` (rows, values), an image's: tokens[rows[i]] is values[i] instead."""
        x = self.w["token_embd.weight"][tokens]
        if embeds is not None:
            rows, values = embeds
            x[np.asarray(rows, dtype=np.int64)] = values
        return x

    def forward(self, tokens, state: State, trace: Trace | None = None, embeds=None):
        """Runs tokens after what state holds, those `embeds` (_embed) names from its rows; returns their logits
        [T, vocab] and hidden [T, n_embd] (the head's input, after output_norm: what the MTP reads)."""
        cfg = self.cfg
        tokens = np.asarray(tokens, dtype=np.int64).reshape(-1)
        first = state.n
        streams = np.repeat(self._embed(tokens, embeds)[:, None, :], cfg.n_stream, axis=1)
        for b in range(cfg.n_layer):
            p = f"blk.{b}."
            x = self._read(streams, p + "hc_attn_read.weight", p + "attn_norm.weight")
            shortcut = self._read(streams, p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight") if cfg.moe(b) \
                else None
            y = self._attention(b, x, state, trace) if cfg.attention(b) else self._gdp(b, x, state, trace)
            streams = self._write(streams, p + "hc_attn_mix.weight", p + "hc_attn_write.weight", y)
            if cfg.moe(b) or cfg.dense(b):
                x = self._read(streams, p + "hc_ffn_read.weight", p + "ffn_norm.weight")
                u = self._moe(b, shortcut, x, first, trace) if cfg.moe(b) else \
                    self._lin(act(self._lin(x, p + "ffn_up.weight")), p + "ffn_down.weight")
                streams = self._write(streams, p + "hc_ffn_mix.weight", p + "hc_ffn_write.weight", u)
        hidden = self._read(streams, "hc_head_read.weight", "output_norm.weight")
        state.n += len(tokens)
        return self._lin(hidden, "output.weight"), hidden

    def logits(self, tokens):
        """Every position's logits of a sequence from its start."""
        return self.forward(tokens, self.new_state())[0]

    def mtp_forward(self, state: State, tokens, hiddens, trace: Trace | None = None, embeds=None):
        """MTP entries after what state holds, entry r from (tokens[r], hiddens[r]): the context pass's (h_j,
        t_{j+1}) and a draft step's (token, h) alike; a token `embeds` (_embed) names is embedded as forward embeds it.
        Returns their logits [T, vocab] and outputs g [T, n_embd] (after shared_head_norm: what the next draft step
        reads)."""
        if not self.has_mtp:
            raise ValueError("the model has no MTP block")
        cfg = self.cfg
        b, p = cfg.n_layer, f"blk.{cfg.n_layer}."
        tokens = np.asarray(tokens, dtype=np.int64).reshape(-1)
        first = state.n
        embedded = self._norm(self._embed(tokens, embeds), p + "nextn.enorm.weight")
        hidden = self._norm(np.asarray(hiddens, dtype=np.float64).reshape(len(tokens), cfg.n_embd),
                            p + "nextn.hnorm.weight")
        x0 = self._lin(np.concatenate([embedded, hidden], axis=1), p + "nextn.eh_proj.weight")
        x1 = x0 + self._attention(b, self._norm(x0, p + "attn_norm.weight"), state, trace)
        f = self._norm(x1, p + "ffn_norm.weight")
        routed_in = self._norm(x0, p + "ffn_pre_exp_norm.weight") if self.mtp_shortcut else f
        g = self._norm(x1 + self._moe(b, routed_in, f, first, trace), p + "nextn.shared_head_norm.weight")
        state.n += len(tokens)
        return self._lin(g, "output.weight"), g

    def mtp_draft(self, state: State, anchor: int, hidden, depth: int):
        """depth greedy drafts from anchor (at position p) and the target's hidden at p - 1, on a copy of state (which
        holds the entries 0 .. p - 2): step 1 reads (anchor, hidden), step i (d_{i-1}, g_{i-1}).  Returns the drafts,
        each step's logits [depth, vocab] and its output g [depth, n_embd]."""
        state = state.clone()
        drafts, rows, outputs, token, h = [], [], [], int(anchor), np.asarray(hidden, dtype=np.float64)
        for _ in range(depth):
            logits, g = self.mtp_forward(state, [token], h[None])
            token, h = int(np.argmax(logits[0])), g[0]
            drafts.append(token)
            rows.append(logits[0])
            outputs.append(h)
        return drafts, np.array(rows), np.array(outputs)


def load(path, mtp=None, **options) -> NemoChonk:
    """A model from its GGUF file and, when given, its MTP layer from an `mtp-*.gguf` sidecar, which drafts with the
    model's token_embd and output whatever copies of them the sidecar holds (a warning says where those differ)."""
    kv, tensors = read_gguf(path)
    cfg = config_from_kv(kv, tensors)
    weights = {name: value for name, (value, _) in tensors.items()}
    if mtp is not None:
        mkv, mtensors = read_gguf(mtp)
        mcfg = config_from_kv(mkv, mtensors)
        if cfg.n_nextn or mcfg.n_nextn != 1 or mcfg.n_layer != cfg.n_layer:
            raise ValueError(f"{mtp}: not the MTP layer of a model of {cfg.n_layer} blocks without one")
        trunk_part = {k: getattr(mcfg, k) for k in ("head_count_kv", "ffn_length", "expert_ffn_length")}
        if any(trunk_part[k][:cfg.n_layer] != getattr(cfg, k) for k in trunk_part) or \
                any(getattr(mcfg, k) != getattr(cfg, k) for k in Config.__dataclass_fields__
                    if k not in trunk_part and k not in ("n_layer", "n_nextn")):
            raise ValueError(f"{mtp}: the MTP layer of another model")
        if any(name in mtensors and not np.array_equal(mtensors[name][0], weights[name])
               for name in ("token_embd.weight", "output.weight")):
            warnings.warn(f"{mtp}: the MTP drafts with the trunk's embedding and head (the sidecar's differ)")
        prefix = f"blk.{mcfg.n_layer}."
        extra = set(mtensors) - {"token_embd.weight", "output.weight"}
        if any(not name.startswith(prefix) for name in extra):
            raise ValueError(f"{mtp}: tensors of other blocks than the MTP's")
        weights.update({name: mtensors[name][0] for name in extra})
        cfg = mcfg
    return NemoChonk(cfg, weights, **options)


# -- decoding loops (greedy, as the engine decodes: the largest logit, the lower token on a tie)

def _margin(row):
    top = np.partition(row, -2)[-2:]
    return float(top[1] - top[0])


def greedy(model: NemoChonk, prompt, max_new: int, stop=(), presence: float = 0.0, frequency: float = 0.0,
           trace: Trace | None = None, embeds=None):
    """Plain greedy decoding; presence / frequency: what a token already chosen in this reply loses from its logit,
    once and per time (ops/sampling/sampling.h); embeds: the prompt's rows given as embeddings (forward's).  Returns
    the tokens and each choice's top-2 margin."""
    state = model.new_state()
    row = model.forward(prompt, state, trace, embeds)[0][-1]
    out, margins, counts = [], [], {}
    while True:
        row = row.copy()
        for token, count in counts.items():
            row[token] -= presence + frequency * count
        token = int(np.argmax(row))
        counts[token] = counts.get(token, 0) + 1
        out.append(token)
        margins.append(_margin(row))
        if len(out) >= max_new or token in stop:
            return out, margins
        row = model.forward([token], state, trace)[0][-1]


def greedy_spec_mtp(model: NemoChonk, prompt, max_new: int, width: int = 3, stop=(), oracle=None, embeds=None):
    """Greedy decoding verified with the MTP layer's drafts, width a round: the same tokens as greedy(), embeds as
    its.  oracle(pos, token) -> token replaces each draft as it is made, and feeds the next step (tests: long accepted
    runs).  Returns the tokens and the rounds: pos (the anchor's position), anchor, drafts, logits (each draft step's
    [width, vocab]), margins (their top-2 margins), n (drafts accepted)."""
    state, mtp = model.new_state(), model.new_state()
    logits, hidden = model.forward(prompt, state, embeds=embeds)
    if embeds is not None:  # the MTP's entry j reads token j + 1, none the first
        rows, values = (np.asarray(part) for part in embeds)
        embeds = rows[rows > 0] - 1, values[rows > 0]
    model.mtp_forward(mtp, list(prompt[1:]), hidden[:-1], embeds=embeds)
    pending = hidden[-1]
    out, rounds = [int(np.argmax(logits[-1]))], []
    while len(out) < max_new and out[-1] not in stop:
        anchor, pos = out[-1], state.n
        drafts, steps, token, h = [], [], anchor, pending
        for i in range(width):  # written at MTP positions pos - 1 ..: the first the context entry (h_{p-1}, anchor)
            row, g = model.mtp_forward(mtp, [token], h[None])
            token, h = int(np.argmax(row[0])), g[0]
            if oracle is not None:
                token = int(oracle(pos + 1 + i, token))
            drafts.append(token)
            steps.append(row[0])
        rows = [anchor] + drafts
        choice = [int(c) for c in np.argmax(model.forward(rows, state.clone())[0], axis=1)]
        n = 0
        while n < width and drafts[n] == choice[n] and choice[n] not in stop:
            n += 1
        _, hidden = model.forward(rows[:n + 1], state)
        rounds.append({"pos": pos, "anchor": anchor, "drafts": drafts, "logits": np.array(steps),
                       "margins": [_margin(row) for row in steps], "n": n})
        for token in choice[:n + 1]:
            out.append(token)
            if token in stop or len(out) >= max_new:
                break
        mtp.truncate(pos)  # the draft entries past pos - 1 go; the accepted rows' come from the target's hiddens
        model.mtp_forward(mtp, rows[1:n + 1], hidden[:n])
        pending = hidden[n]
    return out[:max_new], rounds


# -- the self-test: what the reference must agree with itself on

def _close(a, b, tol, what):
    scale = max(1.0, float(np.max(np.abs(a))))
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    if not err <= tol * scale:
        raise AssertionError(f"{what}: max difference {err:.3g} (scale {scale:.3g}, tolerance {tol:g})")
    return err / scale


def self_test(model: NemoChonk, tokens, splits=(), tol: float = 1e-11) -> dict:
    """The reference against itself on `tokens`: the GDP as UPDATES delta rules and as one product of Householder
    factors; every position at once, in the chunks `splits` cut, and one at a time; every other token given as an
    embedding (its row of the table, another token's id there); the MTP layer's entries at once, one at a time and
    from those embeddings, and its recursive drafts against entries written one by one.  Returns the relative
    differences."""
    tokens = list(tokens)
    full, hidden = model.forward(tokens, model.new_state())
    product = NemoChonk(model.cfg, model.w, coarse=model.coarse, gdp_form="product")
    report = {"gdp_product": _close(full, product.logits(tokens), tol, "GDP delta rules vs Householder product")}
    for cut in splits:
        state = model.new_state()
        head = model.forward(tokens[:cut], state)[0]
        tail = model.forward(tokens[cut:], state)[0]
        report[f"split_{cut}"] = _close(full, np.concatenate([head, tail]), tol, f"prefill split at {cut}")
    state, rows = model.new_state(), []
    for token in tokens:
        rows.append(model.forward([token], state)[0][0])
    report["step"] = _close(full, np.array(rows), tol, "one position at a time")
    odd = np.arange(1, len(tokens), 2)
    ids, given = np.array(tokens), model.w["token_embd.weight"][np.array(tokens)[odd]]
    ids[odd] = tokens[0]
    report["embeds"] = _close(full, model.forward(ids, model.new_state(), embeds=(odd, given))[0], tol,
                              "tokens given as embeddings")
    if model.has_mtp:
        mtp = model.new_state()
        whole = model.mtp_forward(mtp, tokens[1:], hidden[:-1])[0]
        mtp_step, rows = model.new_state(), []
        for r in range(len(tokens) - 1):
            rows.append(model.mtp_forward(mtp_step, [tokens[r + 1]], hidden[r:r + 1])[0][0])
        report["mtp_step"] = _close(whole, np.array(rows), tol, "MTP entries one at a time")
        entries = model.mtp_forward(model.new_state(), ids[1:], hidden[:-1], embeds=(odd - 1, given))[0]
        report["mtp_embeds"] = _close(whole, entries, tol, "MTP entries of tokens given as embeddings")
        context = model.new_state()
        p = len(tokens) - 1
        model.mtp_forward(context, tokens[1:p], hidden[:p - 1])
        drafts, logits, outputs = model.mtp_draft(context, tokens[p], hidden[p - 1], 3)
        if context.n != p - 1:
            raise AssertionError("mtp_draft changed the state it was given")
        batched = model.mtp_forward(context, [tokens[p]] + drafts[:-1], np.concatenate([hidden[p - 1:p], outputs[:-1]]))
        report["mtp_recursion"] = _close(logits, batched[0], tol, "MTP drafts one by one vs their entries at once")
    return report
