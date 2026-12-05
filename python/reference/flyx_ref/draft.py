# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""DFlash2, DFlash and DSpark block drafters (reference).

Behaviour follows the published DFlash / DFlash2 description (z-lab DFlash,
vllm-project/speculators ``dflash2``): a few attention layers whose
keys/values for the context come from target hidden states (several taps,
concatenated, projected by ``fc`` and normalised), a query block of
``[anchor, mask * (B-1)]`` attending bidirectionally to itself (causal: each
row to the rows up to its own, RadixArk's Qwen4-35B-A3B drafter's) and to the
context before the anchor (all of it, or with a sliding window the positions
less than ``window`` from the query's, both ways, as z-lab's mask has it),
token-conditioned grouped causal convolutions around attention and MLP, and a
low-rank candidate selector that re-ranks the unary top-k with a
predecessor/hidden/successor bilinear score while walking the block left to
right.

DSpark (DeepSeek's DSpark paper; DeepSpec's ``Qwen3DSparkModel``) is the same
block drafter without the convolutions (plain decoder layers around the shared
context keys/values), every row of the block a draft (row ``k`` predicts the
token after the anchor's ``k``-th successor, the anchor's own row included), and
a Markov head in place of the selector: ``logits + W2 W1[previous token]``,
the selector's score with a unit hidden gate (``sel.pred`` = W1, ``sel.succ`` =
W2, no ``sel.hid``).  Like DFlash2's here, the walk takes the unary top-k (DSpark's
converted config: the top 1024; DeepSpec's walk is over the whole vocabulary).

DFlash (z-lab's ``DFlashDraftModel``, what DFlash2 grew from) is the block
without the convolutions or the selector (sel_rank 0, sel_topk 1): each row's
draft is the head's best.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .target import attention, rms_norm, rope, round_bf16


@dataclass
class DraftConfig:
    hidden: int
    layers: int
    n_heads: int
    n_kv: int
    head_dim: int
    inter: int
    eps: float
    rope_theta: float
    block: int
    mask_token: int
    taps: list[int]                 # target hidden after this many layers
    conv_taps: int
    conv_group: int
    sel_rank: int
    sel_topk: int
    draft_from: int                 # the block's first row that drafts: 1, or 0 (DSpark: the anchor's)
    sel_gate: bool                  # the selector's hidden gate (sel.hid); DSpark's Markov head has none (a unit gate)
    window: int                     # positions attend to positions less than this far from them (0: all)
    causal: bool = False            # the block's rows attend to the rows up to their own only


def draft_config_from_canonical(c: dict) -> DraftConfig:
    keys = DraftConfig.__dataclass_fields__.keys()
    return DraftConfig(**{k: c[k] for k in keys if k in c})  # causal: absent from configs written before it


@dataclass
class DraftState:
    ctx: int = 0
    k: dict = field(default_factory=dict)   # layer -> [ctx, n_kv, hd] (normed, roped)
    v: dict = field(default_factory=dict)


def grouped_conv(x, delta, base, block, group):
    """x: [T, H]; delta: [T, taps, G]; base: [taps, H]. Causal within each block."""
    T, H = x.shape
    taps, G = base.shape[0], H // group
    xg = x.view(T, G, group)
    out = torch.zeros_like(xg)
    posn = torch.arange(T) % block
    for t in range(taps):
        sh = xg if t == 0 else torch.cat([torch.zeros(t, G, group, dtype=x.dtype), xg[:-t]])
        coef = base[t].view(1, G, group) + delta[:, t, :, None]
        out = out + sh * coef * (posn >= t).view(-1, 1, 1).to(x.dtype)
    return out.view(T, H)


class Draft:
    def __init__(self, cfg: DraftConfig, W: dict, dtype=torch.float64, a16=()):
        """a16: canonical names of the linears whose inputs the engine rounds to bf16 (load.a16_of)."""
        self.cfg, self.dtype = cfg, dtype
        self.W = {k: v.to(dtype) for k, v in W.items() if k.startswith("draft.")}
        self.a16 = set(a16)
        # Embedding and head are the target's (full-vocabulary DFlash2).
        self.embed = W["target.embed"].to(dtype)
        self.head = W.get("target.lm_head", W["target.embed"]).to(dtype)

    def w(self, name):
        return self.W["draft." + name]

    def _lin(self, x, name):
        """x times the weight's transpose, x rounded to bf16 where the engine's GEMM takes it so (a16)."""
        return (round_bf16(x) if "draft." + name in self.a16 else x) @ self.w(name).T

    @property
    def block_drafts(self) -> int:
        """The drafts one pass of its block makes (DFlash2: block - 1; DSpark: block, the anchor's row too)."""
        return self.cfg.block - self.cfg.draft_from

    def new_state(self):
        c, st = self.cfg, DraftState()
        for j in range(c.layers):
            st.k[j] = torch.zeros(0, c.n_kv, c.head_dim, dtype=self.dtype)
            st.v[j] = torch.zeros(0, c.n_kv, c.head_dim, dtype=self.dtype)
        return st

    def append_context(self, st: DraftState, feats):
        """feats: [n, len(taps)*hidden] target taps for positions st.ctx.. (in order)."""
        c = self.cfg
        n = feats.shape[0]
        h = rms_norm(self._lin(feats.to(self.dtype), "fc"), self.w("hidden_norm"), c.eps)
        pos = torch.arange(st.ctx, st.ctx + n)
        for j in range(c.layers):
            p = f"L{j}.attn."
            k = rms_norm(self._lin(h, p + "k").view(n, c.n_kv, c.head_dim), self.w(p + "k_norm"), c.eps)
            k = rope(k, pos, c.rope_theta, c.head_dim)
            v = self._lin(h, p + "v").view(n, c.n_kv, c.head_dim)
            st.k[j] = torch.cat([st.k[j], k]); st.v[j] = torch.cat([st.v[j], v])
        st.ctx += n

    def _conv(self, name, x):
        c = self.cfg
        G = c.hidden // c.conv_group
        ker = self._lin(x, name + ".proj").view(x.shape[0], 2, c.conv_taps, G)
        base = self.w(name + ".base")                       # [2, taps, H]
        return grouped_conv(x, ker[:, 0], base[0], c.block, c.conv_group), ker[:, 1], base[1]

    def block(self, st: DraftState, anchor: int):
        """Run one block at positions ctx..ctx+B-1. Returns (drafts [B - draft_from], debug dict)."""
        c = self.cfg
        B = c.block
        ids = torch.tensor([anchor] + [c.mask_token] * (B - 1))
        x = self.embed[ids]
        pos = torch.arange(st.ctx, st.ctx + B)
        scale = 1.0 / math.sqrt(c.head_dim)
        # keys: the context's positions 0..ctx-1, then the block's; causal: none after the query's own
        keys = torch.arange(st.ctx + B)[None, :]
        mask = (pos[:, None] - keys).abs() < c.window if c.window else None
        if c.causal:
            before = keys <= pos[:, None]
            mask = before if mask is None else mask & before
        for j in range(c.layers):
            p = f"L{j}."
            r = x
            h = rms_norm(x, self.w(p + "in_norm"), c.eps)
            conv = c.conv_taps > 0  # DSpark: plain decoder layers
            if conv:
                h, ker, base = self._conv(p + "attn_conv", h)
            q = rms_norm(self._lin(h, p + "attn.q").view(B, c.n_heads, c.head_dim), self.w(p + "attn.q_norm"), c.eps)
            k = rms_norm(self._lin(h, p + "attn.k").view(B, c.n_kv, c.head_dim), self.w(p + "attn.k_norm"), c.eps)
            v = self._lin(h, p + "attn.v").view(B, c.n_kv, c.head_dim)
            q = rope(q, pos, c.rope_theta, c.head_dim)
            k = rope(k, pos, c.rope_theta, c.head_dim)
            K = torch.cat([st.k[j], k]); V = torch.cat([st.v[j], v])   # both ways unless causal (within the window)
            o = self._lin(attention(q, K, V, scale, mask).reshape(B, -1), p + "attn.o")
            if conv:
                o = grouped_conv(o, ker, base, B, c.conv_group)
            x = r + o
            r = x
            h = rms_norm(x, self.w(p + "post_norm"), c.eps)
            if conv:
                h, ker, base = self._conv(p + "mlp_conv", h)
            m = self._lin(torch.nn.functional.silu(self._lin(h, p + "mlp.gate")) * self._lin(h, p + "mlp.up"),
                          p + "mlp.down")
            x = r + (grouped_conv(m, ker, base, B, c.conv_group) if conv else m)
        hn = rms_norm(x, self.w("norm"), c.eps)[c.draft_from:]  # rows that predict tokens
        logits = hn @ self.head.T
        cand = logits.argsort(dim=-1, descending=True, stable=True)[:, :c.sel_topk]  # ties toward lower token ids
        unary = logits.gather(-1, cand)
        if not c.sel_rank:                                     # DFlash: no selector, each candidate its logit
            pred = succ = torch.zeros(self.head.shape[0], 0, dtype=self.dtype)
        else:
            pred, succ = self.w("sel.pred"), self.w("sel.succ")
        if c.sel_gate:
            hid = self._lin(hn, "sel.hid")                     # [rows, rank]
        else:                                                  # DSpark's Markov head: no hidden gate
            hid = torch.ones(hn.shape[0], pred.shape[1], dtype=self.dtype)
        prev, drafts, scores = anchor, [], []
        for s in range(hn.shape[0]):
            sc = unary[s] + (succ[cand[s]] * (pred[prev] * hid[s])[None, :]).sum(-1)
            idx = int(torch.argmax(sc))
            prev = int(cand[s, idx])
            drafts.append(prev); scores.append(sc)
        return drafts, {"cand": cand, "unary": unary, "scores": torch.stack(scores), "hidden": hn}
