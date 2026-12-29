# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The tiny NemoChonk (Mistral 5) models in llama.cpp's GGUF layout, their golden outputs from the float64 reference
(python/reference/flyx_ref/nemochonk.py), and copies of the nano flavour's files, each changed in one way a load
checks.  No GPU, no network.

    python tests/e2e/make_nemochonk.py OUT_DIR|--digest

Two flavours, both with the real models' per-head sizes (GDP keys of 128, values of 64, 3 updates a token, a conv of
4 taps; attention heads of 256 over one K/V head; indexer heads of 128), a hidden size of 256, 512 tokens and an
indexer top_k of 8, and every block kind (M- M *E ME, a GDP block just before an attention block):

* nano: blocks M- M *E ME M *E ME M-, 2 GDP heads, 16 query heads, 4 indexer heads, 16 experts of 128 (4 used) over a
  latent of 64; the router's bias on its scores; no decay floor; the MTP layer routes from before its attention
  (its own ffn_pre_exp_norm);
* flash: blocks M- M *E ME ME M *E ME M-, 4 GDP heads, 32 query heads, 8 indexer heads, 24 experts of 160 (6 used)
  over a latent of 96; the bias on the router's logits; ssm.decay_min -20 (one GDP head a block decays past it); the
  MTP layer routes from its FFN norm's output.

And a third, wide: the nano's blocks and sizes but 512 experts of 64 (4 used), as many as the real models' routers
score, in the MXFP4 set alone (nemochonk-wide-MXFP4.gguf and its mtp- sidecar) and no golden: expert_cache_test holds
its replies to its own with every expert on the device, its rounds routing their latent experts from the side rows
ahead of the mixer as the real models' do (a router of more than 128 experts, more than 256 in rounds of several rows).

Each flavour in three sets of files holding the same values (every weight drawn on the grid of the narrowest type
that stores it: matrices q 2^k with |q| <= 127 a block of 32 (Q8_0 with a power-of-two scale, BF16, F32 alike),
experts E2M1 codes times a power of two (MXFP4), stream retentions of 8 bits (BF16)):

* nemochonk-<f>-F32.gguf: every tensor F32, the MTP layer inside (block_count one more, nextn_predict_layers 1);
* nemochonk-<f>-BF16.gguf and mtp-nemochonk-<f>-BF16.gguf: matrices BF16, experts MXFP4, the rest F32 (unsloth's
  BF16 conversion); the MTP layer in a file of its own beside the model (its arrays a block longer, its block's
  tensors and copies of token_embd and output);
* nemochonk-<f>-MXFP4.gguf and mtp-nemochonk-<f>-MXFP4.gguf: ggml-org's types (matrices Q8_0, experts MXFP4, stream
  mixes and indexer.proj BF16, router, conv and vectors F32).

Beside them mmproj-nemochonk-<f>.gguf, the flavour's vision tower as llama.cpp's converter writes NemoChonk's
(pixtral_mmproj.py: patches of 14, 64 wide, two layers, projecting to 256; its patch merger F32);
image-nemochonk.ppm, an image of 56 x 56 pixels, two tiles a side, which no preprocessing resizes; and
golden_nemochonk_<f>.json, one for all three file sets (their weights decode to the same float64 values, checked here):

    {"flavour", "files": {"F32": [model], "BF16": [model, mtp], "MXFP4": [model, mtp]},
     "bos", "eos": [ids], "top_k", "new_tokens", "min_margin", "penalty": [presence, frequency],
     "logits": [{"prompt", "reference64": [T][vocab] float64 logits,
                 "hidden64": [T][256] the head's input after output_norm (what the MTP reads),
                 "mtp64": [T-1][vocab] the MTP layer's logits over the entries (hidden64[j], prompt[j+1]),
                 "coarse_max_abs": how far the bf16 copy's logits are, SELECTIONS, "mtp": {SELECTIONS},
                 "engine": {set: {"logits": [T][vocab], SELECTIONS, "cuda_passes": PASSES}}}],
     "alone": {"tokens", "cuda": {set: {"round": [tokens][vocab], "pass": [tokens][vocab]}}},
     "long_passes": [{"prompt", "cuda_passes": {set: PASSES}}],
     "cases": [{"prompt", "tokens", "min_margin", SELECTIONS,
                "penalty": {"presence", "frequency", "tokens", "min_margin", "differs"} or null,
                "mtp_rounds": [{"pos", "anchor", "drafts", "n", "margins", ("logits64": [3][vocab], the first two)}],
                "oracle": prompt + tokens wrong where the position is 3 mod 7, "mtp_oracle_n": [accepted a round],
                "engine": {set: {"min_margin", SELECTIONS, "mtp_rounds": [{"pos", "anchor", "drafts", "n",
                                                                           "margins"}]}}}],
     "image": {"mmproj", "file", "at": the image's first position in the prompt,
               "image_tokens", "embed_offsets", "embeds64": [4][256] the tower's rows (float32 of them decoded),
               "prompt", "tokens", "min_margin", "without": the first tokens where the prompt has no image,
               "engine": {set: {"min_margin", "mtp_rounds"}}}}

SELECTIONS: "index_gap_min" and "expert_gap_min", the least gap between the last chosen and the first left-out indexer
score or router key (null: none chosen from more; a boundary between equal scores, in practice positions every
indexer head's ReLU gives 0, which the tie rule decides, is no gap).

PASSES: {"chunked" or "rowwise": {rows a pass: [passes][vocab]}}, the last row's logits of each of the prompt's passes.

"engine" is each file set's engine copy (Engine): the reference computing as the engine computes that set, 8-bit
inputs for the weights it stores in GGML blocks (the MTP's head aside) and binary16 indexer keys, which cpu_ref
computes exactly and which move the MXFP4 set's logits further than the bf16 copy's.

"cuda_passes" and "alone" are each set's CUDA copy (CudaCopy, 6 decimals): the engine copy with what the CUDA backend
rounds beside, K/V in binary16, a prompt pass's gated delta product on bf16 products ("chunked"; "rowwise" as a GPU
without gdn_chunk runs it) and, in a pass of more than 16 rows, the inputs of its linears and its attention.  An
entry's: its prompt in passes of PASS_ROWS rows.  "alone": ALONE tokens each at position 0 of a sequence of its own,
from a plain round and from a pass.  "long_passes": prompts of LONG_LENGTHS tokens in passes of LONG_PASS_ROWS rows,
kept where float32's own roundings (Nudged) leave the logits of their passes of more than 16 rows within LONG_NEAR on
the F32 and BF16 sets (the MXFP4 set's 8-bit inputs step further than that whatever the prompt, and are not held to it).
A set of 8-bit inputs steps where one crosses from an 8-bit value to the next, and what is computed after a step
differs; a token alone is short enough for most of them to meet none.

The cases decode greedily NEW_TOKENS tokens past their prompt (no stop) and are kept where every choice leads by
MIN_MARGIN, a copy that rounds every linear's weights and inputs to bfloat16 makes the same choices, and every engine
copy makes them by MIN_MARGIN too; penalties likewise or null, the first case's changing its tokens.  The MTP rounds
are greedy_spec_mtp's (3 drafts a round, entries (h_j, t_{j+1}), no (t_0, 0) entry), the reference's and each engine
copy's; the oracle's as golden_test's MTP oracle runs them (its accepted counts every copy's: they follow from the
tokens).

"image" is a case whose prompt holds the image as mistral_common writes it ([IMG] [IMG] [IMG_BREAK] [IMG] [IMG]
[IMG_END]), at IMAGE_AT, so that a prompt pass of 32 tokens ends between the two [IMG] of its second row.  The [IMG]
tokens take the tower's rows (transformers' Pixtral on the mmproj's weights in float64, rounded to float32 as an engine
takes them), in the MTP's entries too, the others the model's own.  It is kept where every copy makes the same choices
by MIN_MARGIN, the bf16 one, the engine's and CUDA's, whose prompt goes in passes of 32 tokens and in one; and where
the tokens are others with the tower's rows in column order, and from the first on with the table's own [IMG] rows
("without": the prompt as a text spells it, with no image).  Its tokens are IMAGE_NEW, "without" WITHOUT_NEW.

Every file's tokenizer is Tekken's as the real files write it: tokenizer.ggml.pre tekken-num3 and add_bos_token true
(a raw prompt begins with <s>), over Tekken's first 40 special tokens (tekken_tokenizer.py's SPECIALS), GPT-2's bytes
and merges of them.
The goldens' prompts are token ids, each beginning with <s> as a raw prompt does.

bad/ holds copies of the nano flavour's MXFP4 set and of its mmproj, each the good file but for what it is named for
(checked here key by key and tensor by tensor; the reference's load refuses each it reads the difference of, but the
token-embd sidecar, which it loads as the engine does):

* nemochonk-nano-MXFP4-mix.gguf: an entry off blk.7.hc_attn_mix's diagonal (a retention that mixes streams);
* nemochonk-nano-MXFP4-decay.gguf: blk.7.ssm_a's last head positive (a decay that grows);
* nemochonk-nano-MXFP4-bias-space.gguf: router_bias_space "other";
* nemochonk-nano-MXFP4-u2.gguf: every GDP block's attn_k, attn_v, ssm_beta and ssm_conv1d cut to its first two updates
  (a gated delta product of 2 updates a token);
* mtp-nemochonk-nano-MXFP4-<x>.gguf, sidecars to open beside the good nemochonk-nano-MXFP4.gguf: block-count, its
  block_count 10 (its arrays and tensors those of 9 blocks still); indexer, its attention.indexer.top_k 16 (the
  model's 8); no-experts, its block 8 attention alone (expert_feed_forward_length's last entry 0, none of the block's
  FFN tensors); token-embd, its token_embd's last row negated, the last row an engine compares with the model's: the
  one copy that loads (the MTP drafting with the model's table, and the load saying so), the reference's load too (a
  warning saying so);
* nemochonk-nano-MXFP4-image-ids.gguf, its tokenizer's [IMG] and [IMG_BREAK] in each other's place (a load refuses it
  beside the good mmproj-nemochonk-nano.gguf), and mmproj-nemochonk-nano-projector.gguf, its clip.projector_type another
  tower's: the reference reads neither a tokenizer nor a tower.

The files are made again where one is missing or the stamp is not the digest of what they are made from (this script,
the reference, pixtral_mmproj.py, fixture_common.py, tekken_tokenizer.py, the packages' versions).
"""
from __future__ import annotations

import json
import math
import os
import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

# One BLAS thread, set before numpy loads it: the products are of small matrices, over which a thread a core mostly
# waits for the others (the same bytes in half an hour on 16 threads, in three minutes on one).
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import gguf  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python" / "reference"), str(ROOT / "tests" / "core" / "modelfile")]
from fixture_common import byte_tokens, inputs_digest, quantized  # noqa: E402
from tekken_tokenizer import BOS, EOS, PAD, SPECIALS, UNK  # noqa: E402
from flyx_ref import nemochonk as nc  # noqa: E402
import pixtral_mmproj as px  # noqa: E402

EMBD, VOCAB, TOP_K, CONTEXT = 256, 512, 8, 4096
HEAD_DIM, INDEX_DIM, SSM_DK, SSM_DV, CONV = 256, 128, 128, 64, 4
ROUTED_SCALE = float(np.float32(3.16))  # the real models' expert_weights_scale, as its f32 key holds it
EPS_RMS, EPS_LN = float(np.float32(1e-5)), float(np.float32(1e-6))
PRE_TOKENIZER = "tekken-num3"  # the real files' (Mistral's Tekken), with add_bos_token true
# the vocabulary: Tekken's first special tokens (ids 0 to 39 of its 1000), then GPT-2's bytes, then merges of them
FIRST_TEXT = len(SPECIALS)  # prompts draw from the bytes and merges
MIN_MARGIN, NEW_TOKENS, CASES, LONG_CASES = 0.15, 16, 6, 2
PENALTY = (1.5, 0.25)  # presence, frequency (make_tiny.py's)
LOGIT_LENGTHS = (6, 9, 48)  # all visible; just past top_k; past top_k and a prefill chunk of 32
PASS_ROWS = (1, 5, 16)  # the CUDA copy's prompt passes of the logits entries
ROUND_ROWS = 16  # FLYX_MAX_ROWS: a pass of more runs the prompt passes' kernels
# prompts whose passes of 32 rows are all of more than ROUND_ROWS, near half of them after another one
LONG_LENGTHS, LONG_PASS_ROWS, LONG_NEAR, NUDGES = (17, 24, 32, 50, 64, 83, 96), (5, 16, 32), 0.2, 3
ALONE = 16  # tokens each alone in a sequence
MTP_WIDTH, MTP_LOGIT_ROUNDS = 3, 2
TOWER = px.Tower(patch=14, hidden=64, heads=2, inter=144, layers=2, max_image=112, out=EMBD)
IMAGE_FILE, IMAGE_TILES = "image-nemochonk.ppm", 2  # tiles a side
# the image case: its prompt's tokens and the image's first of them, the tokens decoded with the image and without it,
# and the rows of the prompt's passes on CUDA
IMAGE_PROMPT, IMAGE_AT, IMAGE_NEW, WITHOUT_NEW, IMAGE_PASS_ROWS = 44, 28, 8, 4, (32, 64)


@dataclass(frozen=True)
class Flavour:
    blocks: tuple[str, ...]
    ssm_heads: int
    n_head: int
    idx_heads: int
    n_expert: int
    n_expert_used: int
    latent: int
    expert_ffn: int
    dense_ffn: int
    bias_space: str
    decay_min: float | None
    mtp_shortcut: bool
    ssm_a: tuple[tuple[float, float], ...]  # each GDP head's decay rate -ssm_a drawn from this range
    router_bias: float                     # exp_probs_b drawn from +-this
    seed: int


FLAVOURS = {
    "nano": Flavour(blocks=("M-", "M", "*E", "ME", "M", "*E", "ME", "M-"), ssm_heads=2, n_head=16, idx_heads=4,
                    n_expert=16, n_expert_used=4, latent=64, expert_ffn=128, dense_ffn=192, bias_space="score",
                    decay_min=None, mtp_shortcut=True, ssm_a=((0.02, 0.2), (0.5, 3.0)), router_bias=0.1, seed=5),
    "flash": Flavour(blocks=("M-", "M", "*E", "ME", "ME", "M", "*E", "ME", "M-"), ssm_heads=4, n_head=32,
                     idx_heads=8, n_expert=24, n_expert_used=6, latent=96, expert_ffn=160, dense_ffn=224,
                     bias_space="logit", decay_min=-20.0, mtp_shortcut=False,
                     ssm_a=((0.02, 0.1), (0.3, 1.0), (2.0, 6.0), (300.0, 1000.0)), router_bias=1.0, seed=6),
}
WIDE = replace(FLAVOURS["nano"], n_expert=512, expert_ffn=64, seed=7)

F32, Q8_0, BF16, MXFP4 = (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.Q8_0,
                          gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.MXFP4)
FILE_TYPE = {"F32": 0, "BF16": 32, "MXFP4": 38}  # general.file_type: all F32, mostly BF16, MXFP4 experts
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def config(fl: Flavour) -> nc.Config:
    kinds = list(fl.blocks) + ["*E"]  # the MTP layer last
    return nc.Config(
        n_embd=EMBD, n_vocab=VOCAB, n_layer=len(fl.blocks), head_count_kv=tuple(int(k[0] == "*") for k in kinds),
        ffn_length=tuple(fl.dense_ffn if k.endswith("-") else 0 for k in kinds),
        expert_ffn_length=tuple(fl.expert_ffn if k.endswith("E") else 0 for k in kinds), n_head=fl.n_head,
        head_dim=HEAD_DIM, n_expert=fl.n_expert, n_expert_used=fl.n_expert_used, expert_weights_scale=ROUTED_SCALE,
        latent=fl.latent, idx_heads=fl.idx_heads, idx_dim=INDEX_DIM, idx_top_k=TOP_K,
        eps_rms=EPS_RMS, eps_ln=EPS_LN, conv_kernel=CONV, ssm_heads=fl.ssm_heads, ssm_dk=SSM_DK, ssm_dv=SSM_DV,
        bias_on_logits=fl.bias_space == "logit", decay_min=fl.decay_min or 0.0, n_stream=3, n_nextn=1)


# -- weights on their storage grids

def matrix_grid(rng, shape, std):
    """Values q 2^k, q integers within +-127 and one k a block of 32 along the last axis (k drawn around std's):
    Q8_0 blocks of scale 2^k hold them exactly, as do BF16 (8 significant bits) and F32."""
    blocks = (*shape[:-1], shape[-1] // 32)
    q = np.clip(np.rint(rng.normal(0.0, 32.0, (*blocks, 32))), -127, 127)
    k = round(math.log2(std / 32.0)) + rng.integers(-1, 2, (*blocks, 1))
    return np.ldexp(q, k.astype(np.int32)).reshape(shape)


def expert_grid(rng, shape, std):
    """E2M1 values times 2^(e - 127), one e a block of 32 along the last axis: what MXFP4 holds."""
    blocks = (*shape[:-1], shape[-1] // 32)
    codes = rng.integers(0, 16, (*blocks, 32))
    values = np.where(codes >= 8, -E2M1[codes % 8], E2M1[codes % 8])
    k = round(math.log2(std / math.sqrt(np.mean(E2M1 ** 2)))) + rng.integers(-1, 2, (*blocks, 1))
    return np.ldexp(values, k.astype(np.int32)).reshape(shape)


def f32(values):
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def draw_weights(cfg: nc.Config, fl: Flavour) -> dict[str, np.ndarray]:
    """Random weights of unit-sized activations: matrices of std gain / sqrt(inputs), logits of std about 4."""
    rng = np.random.default_rng(fl.seed)
    weights = {}
    for name, shape in nc.weight_shapes(cfg, mtp_shortcut=fl.mtp_shortcut).items():
        if name.endswith("_mix.weight"):  # retentions 1 - j / 256 in (0.9, 1): 8 bits, as BF16 holds them
            value = np.diag(1.0 - rng.integers(1, 26, shape[0]) / 256.0)
        elif name.endswith("_read.weight"):
            value = f32(rng.uniform(0.1, 0.9, shape))
        elif name.endswith("_write.weight"):
            value = f32(rng.uniform(0.2, 1.8, shape))
        elif name.endswith("ssm_a.weight"):
            value = f32([-rng.uniform(lo, hi) for lo, hi in fl.ssm_a])
        elif name.endswith("ssm_dt.bias"):
            value = f32(rng.uniform(-1.0, 1.0, shape))
        elif name.endswith("exp_probs_b.bias"):
            value = f32(rng.uniform(-fl.router_bias, fl.router_bias, shape))
        elif name.endswith("norm.bias"):
            value = f32(rng.uniform(-0.3, 0.3, shape))
        elif name.endswith("ssm_conv1d.weight"):
            value = f32(rng.normal(0.0, 0.5, shape))
        elif len(shape) == 1:
            value = f32(rng.uniform(0.6, 1.4, shape))
        elif name.endswith("ffn_gate_inp.weight"):
            value = f32(rng.normal(0.0, 2.0 / math.sqrt(shape[-1]), shape))
        elif name.endswith(("ffn_up_exps.weight", "ffn_down_exps.weight")):
            value = expert_grid(rng, shape, (2.0 if "up" in name else 1.0) / math.sqrt(shape[-1]))
        elif name == "token_embd.weight":
            value = matrix_grid(rng, shape, 1.0)
        elif name == "output.weight":
            value = matrix_grid(rng, shape, 0.25)
        else:
            gain = 2.0 if name.endswith(("ffn_up.weight", "ffn_up_shexp.weight")) else 1.0
            value = matrix_grid(rng, shape, gain / math.sqrt(shape[-1]))
        weights[name] = value
    return weights


# -- the files

def storage(name: str, shape, column: str):
    """The GGML type of a tensor in a file of column F32, BF16 (unsloth's BF16) or MXFP4 (ggml-org's)."""
    if column == "F32":
        return F32
    if name.endswith(("ffn_up_exps.weight", "ffn_down_exps.weight")):
        return MXFP4
    if len(shape) == 1 or name.endswith(("ffn_gate_inp.weight", "ssm_conv1d.weight")):
        return F32
    if name.endswith(("_mix.weight", "indexer.proj.weight")):
        return BF16 if column == "MXFP4" else F32
    return Q8_0 if column == "MXFP4" else BF16


def q8_0_blocks(values):
    """Q8_0 blocks holding values exactly: each block's scale the least power of two that keeps |q| <= 127."""
    v = values.reshape(-1, 32)
    amax = np.abs(v).max(axis=1)
    k = np.where(amax > 0, np.ceil(np.log2(np.where(amax > 0, amax, 1.0) / 127.0)), 0.0).astype(np.int32)
    scale = np.ldexp(1.0, k)
    q = v / scale[:, None]
    assert np.array_equal(q, np.rint(q)) and np.abs(q).max() <= 127, "not on a Q8_0 grid"
    assert np.array_equal(scale.astype(np.float16).astype(np.float64), scale), "a scale binary16 does not hold"
    blocks = np.empty((len(v), 34), np.uint8)
    blocks[:, :2] = scale.astype("<f2").view(np.uint8).reshape(-1, 2)
    blocks[:, 2:] = q.astype(np.int8).view(np.uint8)
    return blocks.reshape(*values.shape[:-1], -1)


def encoded(values, typ):
    """values as the writer takes a tensor of type typ: its array and raw type."""
    if typ == F32:
        return values.astype(np.float32), None
    if typ == BF16:
        bits = values.astype(np.float32).view(np.uint32)
        assert not (bits & 0xFFFF).any(), "not on a BF16 grid"
        return (bits >> 16).astype(np.uint16).view(np.uint8).reshape(*values.shape[:-1], -1), BF16
    if typ == MXFP4:  # gguf's encoder: each block's scale from its largest magnitude, exact on expert_grid's values
        blocks, held = quantized(values, MXFP4)
        assert np.array_equal(held, values), "not on an MXFP4 grid"
        return blocks, MXFP4
    return q8_0_blocks(values), Q8_0


def tokenizer_keys():
    letters = "abcdefghijklmnopqrstuvwxyz"
    space = byte_tokens()[ord(" ")]
    pairs = [(space, c) for c in letters] + [(a, b) for a in letters for b in letters]
    merges = pairs[:VOCAB - FIRST_TEXT - 256]
    tokens = SPECIALS + byte_tokens() + [a + b for a, b in merges]
    assert len(tokens) == VOCAB and len(set(tokens)) == VOCAB
    return [("tokenizer.ggml.model", "str", "gpt2"), ("tokenizer.ggml.pre", "str", PRE_TOKENIZER),
            ("tokenizer.ggml.merges", "str[]", [f"{a} {b}" for a, b in merges]),
            ("tokenizer.ggml.bos_token_id", "u32", BOS), ("tokenizer.ggml.eos_token_id", "u32", EOS),
            ("tokenizer.ggml.unknown_token_id", "u32", UNK), ("tokenizer.ggml.padding_token_id", "u32", PAD),
            ("tokenizer.ggml.tokens", "str[]", tokens), ("tokenizer.ggml.scores", "i32[]", [0] * VOCAB),
            ("tokenizer.ggml.token_type", "i32[]", [3] * FIRST_TEXT + [1] * (VOCAB - FIRST_TEXT))]


def model_keys(flavour: str, fl: Flavour, cfg: nc.Config, column: str, with_mtp: bool):
    """The keys in the real files' order; the per-block arrays a block longer where the file has the MTP layer."""
    n = cfg.n_layer + int(with_mtp)
    a = "nemochonk."
    keys = [("general.type", "str", "model"), ("general.name", "str", f"NemoChonk tiny {flavour}"),
            (a + "block_count", "u32", n), (a + "context_length", "u32", CONTEXT),
            (a + "embedding_length", "u32", EMBD), (a + "feed_forward_length", "i32[]", list(cfg.ffn_length[:n])),
            (a + "attention.head_count", "u32", cfg.n_head),
            (a + "attention.head_count_kv", "i32[]", list(cfg.head_count_kv[:n])),
            (a + "rope.freq_base", "f32", 10000.0), (a + "attention.layer_norm_rms_epsilon", "f32", EPS_RMS),
            (a + "attention.key_length", "u32", HEAD_DIM), (a + "attention.value_length", "u32", HEAD_DIM)]
    if with_mtp:
        keys.append((a + "nextn_predict_layers", "u32", 1))
    keys += [(a + "expert_count", "u32", cfg.n_expert), (a + "expert_used_count", "u32", cfg.n_expert_used),
             (a + "expert_shared_count", "u32", 1),
             (a + "expert_feed_forward_length", "i32[]", list(cfg.expert_ffn_length[:n])),
             (a + "expert_weights_scale", "f32", ROUTED_SCALE), (a + "expert_weights_norm", "bool", True),
             (a + "expert_gating_func", "u32", 2), (a + "moe_latent_size", "u32", cfg.latent),
             (a + "attention.indexer.head_count", "u32", cfg.idx_heads),
             (a + "attention.indexer.key_length", "u32", INDEX_DIM), (a + "attention.indexer.top_k", "u32", TOP_K),
             (a + "attention.layer_norm_epsilon", "f32", EPS_LN), (a + "ssm.conv_kernel", "u32", CONV),
             (a + "ssm.group_count", "u32", cfg.ssm_heads), (a + "ssm.state_size", "u32", SSM_DK),
             (a + "ssm.time_step_rank", "u32", cfg.ssm_heads),
             (a + "ssm.inner_size", "u32", cfg.ssm_heads * SSM_DV), (a + "router_bias_space", "str", fl.bias_space)]
    if fl.decay_min is not None:
        keys.append((a + "ssm.decay_min", "f32", fl.decay_min))
    keys.append((a + "hyper_connection.count", "u32", 3))
    keys += tokenizer_keys()
    keys += [(a + "vocab_size", "u32", VOCAB), ("tokenizer.ggml.add_bos_token", "bool", True),
             ("tokenizer.ggml.add_eos_token", "bool", False)]
    if column != "F32":
        keys.append(("general.quantization_version", "u32", 2))
    keys.append(("general.file_type", "u32", FILE_TYPE[column]))
    return keys


def write_gguf(path: Path, keys, tensors):
    """keys: (name, kind, value); tensors: (name, values, GGML type)."""
    writer = gguf.GGUFWriter(str(path), nc.ARCH)
    for name, kind, value in keys:
        if kind == "u32":
            writer.add_uint32(name, value)
        elif kind == "f32":
            writer.add_float32(name, value)
        elif kind == "str":
            writer.add_string(name, value)
        elif kind == "bool":
            writer.add_bool(name, value)
        elif kind == "i32[]":
            writer.add_key_value(name, value, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32)
        else:
            writer.add_key_value(name, value, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING)
    for name, values, typ in tensors:
        data, raw = encoded(values, typ)
        writer.add_tensor(name, data, raw_dtype=raw)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def tensor_order(name: str):
    """Global tensors first, then block by block, each by name (the real files' order)."""
    if not name.startswith("blk."):
        return -1, name
    _, block, rest = name.split(".", 2)
    return int(block), rest


def file_parts(cfg: nc.Config, weights) -> tuple[list[str], list[str], list[str]]:
    """The tensors of a model with its MTP layer, without it, and of its sidecar (the MTP layer's, and copies of
    token_embd and output), each in the real files' order."""
    mtp_prefix = f"blk.{cfg.n_layer}."
    names = sorted(weights, key=tensor_order)
    return (names, [n for n in names if not n.startswith(mtp_prefix)],
            [n for n in names if n.startswith(mtp_prefix) or n in ("output.weight", "token_embd.weight")])


def write_files(out: Path, flavour: str, fl: Flavour, cfg: nc.Config, weights,
                columns=("F32", "BF16", "MXFP4")) -> dict[str, list[str]]:
    whole, trunk, sidecar = file_parts(cfg, weights)
    files = {}
    for column in columns:
        model = f"nemochonk-{flavour}-{column}.gguf"
        embedded = column == "F32"
        write_gguf(out / model, model_keys(flavour, fl, cfg, column, embedded),
                   [(n, weights[n], storage(n, weights[n].shape, column)) for n in (whole if embedded else trunk)])
        files[column] = [model]
        if not embedded:
            write_gguf(out / f"mtp-{model}", model_keys(flavour, fl, cfg, column, True),
                       [(n, weights[n], storage(n, weights[n].shape, column)) for n in sidecar])
            files[column].append(f"mtp-{model}")
    return files


# -- the copies in bad/

BAD_FLAVOUR, BAD_COLUMN = "nano", "MXFP4"
BAD_STEM = f"nemochonk-{BAD_FLAVOUR}-{BAD_COLUMN}"  # the good set they copy: BAD_STEM.gguf and mtp-BAD_STEM.gguf
BAD_FILES = tuple(f"{BAD_STEM}-{defect}.gguf" for defect in ("mix", "decay", "bias-space", "u2")) + \
    tuple(f"mtp-{BAD_STEM}-{defect}.gguf" for defect in ("block-count", "indexer", "no-experts", "token-embd")) + \
    (f"{BAD_STEM}-image-ids.gguf",)
BAD_PROJECTOR = f"mmproj-nemochonk-{BAD_FLAVOUR}-projector.gguf"
# a GDP block's tensors that hold a part for each of its updates (rows of attn_k, attn_v and ssm_beta, conv channels)
PER_UPDATE = ("attn_k.weight", "attn_v.weight", "ssm_beta.weight", "ssm_conv1d.weight")


def with_key(keys, name: str, value):
    """keys with <name>'s value replaced, a nemochonk one's without its prefix."""
    name = name if name.startswith("tokenizer.") else f"{nc.ARCH}.{name}"
    assert any(k == name for k, _, _ in keys), name
    return [(k, kind, value if k == name else v) for k, kind, v in keys]


def fewer_updates(cfg: nc.Config, weights, u: int) -> dict:
    """weights with every GDP block making the first u of its updates alone: its k, v and beta rows are update-major,
    its conv's channels q, then the k's, then the v's."""
    w, kd, vd = dict(weights), cfg.ssm_heads * cfg.ssm_dk, cfg.ssm_heads * cfg.ssm_dv
    for b in range(cfg.n_layer):
        if not cfg.attention(b):
            p = f"blk.{b}."
            conv = weights[p + "ssm_conv1d.weight"]
            w[p + "attn_k.weight"] = weights[p + "attn_k.weight"][:u * kd]
            w[p + "attn_v.weight"] = weights[p + "attn_v.weight"][:u * vd]
            w[p + "ssm_beta.weight"] = weights[p + "ssm_beta.weight"][:u * cfg.ssm_heads]
            w[p + "ssm_conv1d.weight"] = np.concatenate([conv[:(1 + u) * kd], conv[(1 + nc.UPDATES) * kd:][:u * vd]])
    return w


def write_bad(out: Path, fl: Flavour, cfg: nc.Config, weights) -> dict[str, set[str]]:
    """BAD_FILES in bad/ (the docstring's list, the mmproj aside) from BAD_FLAVOUR's description and weights.  Returns
    each one's path and the keys and tensors it differs from its good file in."""
    _, trunk, sidecar = file_parts(cfg, weights)
    trunk_keys, sidecar_keys = (model_keys(BAD_FLAVOUR, fl, cfg, BAD_COLUMN, mtp) for mtp in (False, True))
    gdp = [b for b in range(cfg.n_layer) if not cfg.attention(b)]
    mix, decay, embd = f"blk.{gdp[-1]}.hc_attn_mix.weight", f"blk.{gdp[-1]}.ssm_a.weight", "token_embd.weight"
    mixing, growing, other_embd = weights[mix].copy(), weights[decay].copy(), weights[embd].copy()
    mixing[-1, 0] = 2.0 ** -8  # an entry off the diagonal (BF16 holds it)
    growing[-1] = -growing[-1]  # the last head's decay rate positive
    other_embd[-1] = -other_embd[-1]  # the last row, the last of those the engine compares with the model's
    attention_only = replace(cfg, expert_ffn_length=cfg.expert_ffn_length[:-1] + (0,))
    mtp_block = nc.weight_shapes(attention_only, trunk=False, mtp_shortcut=fl.mtp_shortcut)
    no_ffn = [n for n in sidecar if n in mtp_block or not n.startswith(f"blk.{cfg.n_layer}.")]
    tokens = list(dict((name, value) for name, _, value in trunk_keys)["tokenizer.ggml.tokens"])
    tokens[px.IMG], tokens[px.IMG_BREAK] = tokens[px.IMG_BREAK], tokens[px.IMG]
    a = f"{nc.ARCH}."
    copies = {  # name: its keys, its weights, the tensors it holds, and what makes it differ from its good file
        f"{BAD_STEM}-mix.gguf": (trunk_keys, {**weights, mix: mixing}, trunk, {mix}),
        f"{BAD_STEM}-decay.gguf": (trunk_keys, {**weights, decay: growing}, trunk, {decay}),
        f"{BAD_STEM}-bias-space.gguf": (with_key(trunk_keys, "router_bias_space", "other"), weights, trunk,
                                        {a + "router_bias_space"}),
        f"{BAD_STEM}-u2.gguf": (trunk_keys, fewer_updates(cfg, weights, 2), trunk,
                                {f"blk.{b}.{t}" for b in gdp for t in PER_UPDATE}),
        f"mtp-{BAD_STEM}-block-count.gguf": (with_key(sidecar_keys, "block_count", cfg.n_layer + 2), weights, sidecar,
                                             {a + "block_count"}),
        f"mtp-{BAD_STEM}-indexer.gguf": (with_key(sidecar_keys, "attention.indexer.top_k", 2 * TOP_K), weights,
                                         sidecar, {a + "attention.indexer.top_k"}),
        f"mtp-{BAD_STEM}-no-experts.gguf": (model_keys(BAD_FLAVOUR, fl, attention_only, BAD_COLUMN, True), weights,
                                            no_ffn, {a + "expert_feed_forward_length", *set(sidecar) - set(no_ffn)}),
        f"mtp-{BAD_STEM}-token-embd.gguf": (sidecar_keys, {**weights, embd: other_embd}, sidecar, {embd}),
        f"{BAD_STEM}-image-ids.gguf": (with_key(trunk_keys, "tokenizer.ggml.tokens", tokens), weights, trunk,
                                       {"tokenizer.ggml.tokens"}),
    }
    assert tuple(copies) == BAD_FILES, tuple(copies)
    (out / "bad").mkdir(exist_ok=True)
    for name, (keys, w, names, _) in copies.items():
        write_gguf(out / "bad" / name, keys, [(n, w[n], storage(n, w[n].shape, BAD_COLUMN)) for n in names])
    return {f"bad/{name}": differs for name, (*_, differs) in copies.items()}


def differences(a: Path, b: Path) -> set[str]:
    """The keys and tensors two GGUF files differ in: a value, a type, a shape or the bytes, or one file alone holding
    it."""
    def contents(path):
        reader = gguf.GGUFReader(str(path))
        keys = {name: f.contents() for name, f in reader.fields.items() if not name.startswith("GGUF.")}
        return keys | {t.name: (int(t.tensor_type), tuple(int(d) for d in t.shape), t.data.tobytes())
                       for t in reader.tensors}
    first, second = contents(a), contents(b)
    return {name for name in first.keys() | second.keys() if first.get(name) != second.get(name)}


def check_bad(out: Path, copies: dict[str, set[str]]):
    """Each copy differs from its good file in what it is named for alone, and the reference's load refuses it (but for
    a tokenizer's, which the reference does not read, and the token-embd sidecar, which it loads with a warning that
    the MTP drafts with the model's table)."""
    for name, differs in copies.items():
        sidecar = Path(name).name.startswith("mtp-")
        found = differences(out / f"{'mtp-' if sidecar else ''}{BAD_STEM}.gguf", out / name)
        assert found == differs, (name, sorted(found ^ differs))
        if all(key.startswith("tokenizer.") for key in differs):
            continue
        if Path(name).name == f"mtp-{BAD_STEM}-token-embd.gguf":
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                nc.load(out / f"{BAD_STEM}.gguf", mtp=out / name)
            assert any("drafts with the trunk's embedding and head" in str(w.message) for w in caught), name
            continue
        try:
            nc.load(out / f"{BAD_STEM}.gguf", mtp=out / name) if sidecar else nc.load(out / name)
        except ValueError:
            continue
        raise AssertionError(f"the reference loads {name}")


# -- the engine's arithmetic

def q8_inputs(x):
    """x as the engine feeds a weight stored in GGML blocks (FLYX_ACT_Q8, cpu_ref's linear_a8): along the last axis,
    blocks of 32 as 8-bit integers over a float32 scale max|x| / 127, rounded to the nearest (ties to even); llama.cpp's
    q8_1 values."""
    rows = np.asarray(x, dtype=np.float64)
    assert rows.shape[-1] % 32 == 0, rows.shape
    blocks = rows.astype(np.float32).reshape(*rows.shape[:-1], rows.shape[-1] // 32, 32)
    scale = np.abs(blocks).max(axis=-1, keepdims=True) / np.float32(127)
    q = np.rint(blocks / np.where(scale > 0, scale, np.float32(1))).clip(-127, 127)
    return (q.astype(np.float64) * scale.astype(np.float64)).reshape(rows.shape)


class Engine(nc.NemoChonk):
    """The model as the engine computes a file set of it (cpu_ref exactly, CUDA but for the order of its sums): the
    inputs of every weight the set stores in GGML blocks (Q8_0, MXFP4) as q8_inputs gives them, the indexer's keys
    binary16 (the model's index_key_bits); the router, indexer.proj, K/V and the rest as the reference has them; and
    the MTP's head, which scores a draft's candidates from float32 inputs (CUDA's draft_pick_blocks, cpu_ref's
    mtp_draft), on its inputs as they are."""

    def __init__(self, cfg: nc.Config, weights: dict, column: str):
        super().__init__(cfg, weights)
        self.in_blocks = {name for name, w in weights.items() if storage(name, w.shape, column) in (Q8_0, MXFP4)}
        self.experts_in_blocks = any(name.endswith("_exps.weight") for name in self.in_blocks)
        self.drafting = False

    def mtp_forward(self, state, tokens, hiddens, trace=None, embeds=None):
        self.drafting = True
        try:
            return super().mtp_forward(state, tokens, hiddens, trace, embeds)
        finally:
            self.drafting = False

    def _lin(self, x, name):
        rounded = name in self.in_blocks and not (self.drafting and name == "output.weight")
        return (q8_inputs(x) if rounded else x) @ self.w[name].T

    def _expert(self, x, w):
        return (q8_inputs(x) if self.experts_in_blocks else x) @ w.T

    def _index_key(self, b, a):
        return super()._index_key(b, a).astype(np.float16).astype(np.float64)


def binary16(x):
    return x.astype(np.float16).astype(np.float64)


class CudaCopy(Engine):
    """The engine copy with what the CUDA backend rounds beside (docs/design/numerics.md), float64 where it sums in
    float32: K/V in binary16; in a prompt pass (chunked) the gated delta product as gdn_chunk computes it on three
    pseudo-rows a token, every product's operands bf16's; and in a pass of more than ROUND_ROWS rows, on the tensor
    cores, bf16 inputs for the float linears and experts and binary16 attention queries and probabilities.  Its rounds,
    and its passes on a GPU without gdn_chunk, are the copy not chunked; a pass is one forward call."""

    def __init__(self, cfg: nc.Config, weights: dict, column: str, chunked: bool):
        super().__init__(cfg, weights, column)
        self.chunked, self.long = chunked, False

    def forward(self, tokens, state, trace=None, embeds=None):
        self.long = len(tokens) > ROUND_ROWS
        return super().forward(tokens, state, trace, embeds)

    def _lin(self, x, name):
        # float32 inputs in every pass: the router and indexer.proj (FLYX_ACT_F32), and the head, which a pass runs on
        # its last row alone
        exact = name.endswith(("ffn_gate_inp.weight", "indexer.proj.weight")) or name == "output.weight"
        return super()._lin(nc.bf16_round(x) if self.long and not exact and name not in self.in_blocks else x, name)

    def _expert(self, x, w):
        return super()._expert(nc.bf16_round(x) if self.long and not self.experts_in_blocks else x, w)

    def _cached(self, rows):
        return binary16(rows)

    def _attend(self, q, keys, values):
        if not self.long:
            return super()._attend(q, keys, values)
        logit = np.einsum("hd,sd->hs", binary16(q), keys) / math.sqrt(q.shape[-1])
        prob = np.exp(logit - logit.max(-1, keepdims=True))
        return binary16(prob) @ values / prob.sum(-1, keepdims=True)

    def _recurrence(self, S, q, k, v, beta, g, first):
        if not self.chunked:
            return super()._recurrence(S, q, k, v, beta, g, first)
        # The chunkwise delta rule (gdn_chunk.cu's header): token t's update j is pseudo-row 3 t + j, its decay on the
        # first and its query on the last; chunks of 32 pseudo-rows from absolute multiples of 32, zeros outside the
        # pass.  Heads lead: K, Q [H, rows, dk], V [H, rows, dv].
        bf16, u, chunk = nc.bf16_round, nc.UPDATES, 32
        T, H, DK, DV = *q.shape, v.shape[-1]
        off = u * first % chunk
        rows = -(-(off + u * T) // chunk) * chunk
        inside, decays, reads = slice(off, off + u * T), slice(off, off + u * T, u), slice(off + u - 1, off + u * T, u)
        K, Q, V = np.zeros((H, rows, DK)), np.zeros((H, rows, DK)), np.zeros((H, rows, DV))
        B, G, out = np.zeros((H, rows)), np.zeros((H, rows)), np.empty((H, rows, DV))
        K[:, inside] = bf16(k.reshape(u * T, H, DK).swapaxes(0, 1))
        Q[:, reads] = bf16(q.swapaxes(0, 1) / math.sqrt(DK))
        V[:, inside] = v.reshape(u * T, H, DV).swapaxes(0, 1)
        B[:, inside] = beta.reshape(u * T, H).T
        G[:, decays] = g.T
        for at in range(0, rows, chunk):
            Kc, Qc, Vc, Bc = (x[:, at:at + chunk] for x in (K, Q, V, B))
            gamma = np.cumsum(G[:, at:at + chunk], axis=1)
            decay = np.exp(np.minimum(gamma[:, :, None] - gamma[:, None, :], 0.0))  # read where s <= t
            L = np.tril(Bc[:, :, None] * decay * (Kc @ Kc.swapaxes(1, 2)), -1)
            inverse = bf16(np.linalg.inv(np.eye(chunk) + L))
            A = bf16(np.tril(decay * (Qc @ Kc.swapaxes(1, 2))))
            start, kept = bf16(S).swapaxes(1, 2), np.exp(gamma)[:, :, None]
            U = inverse @ bf16(Bc[:, :, None] * (Vc - kept * (Kc @ start)))
            out[:, at:at + chunk] = kept * (Qc @ start) + A @ bf16(U)
            S = kept[:, -1:] * S + bf16(np.exp(gamma[:, -1:] - gamma)[:, :, None] * U).swapaxes(1, 2) @ Kc
        return out[:, reads].swapaxes(0, 1), S


class Nudged(CudaCopy):
    """A CUDA copy whose linears' outputs are a float32 rounding off, a part in 10^7 (another order of CUDA's float32
    sums).  That alone moves a pass of more than ROUND_ROWS rows by about 0.1: the values it carries over a bf16 step
    move what follows, whose roundings then fall otherwise; and by more where they turn a close selection."""

    def __init__(self, cfg: nc.Config, weights: dict, column: str, seed: int):
        super().__init__(cfg, weights, column, chunked=True)
        self.rng = np.random.default_rng(seed)

    def _lin(self, x, name):
        y = super()._lin(x, name)
        return y * (1 + 1e-7 * self.rng.standard_normal(y.shape))


class CudaDecoding(CudaCopy):
    """The CUDA copy decoding a prompt: its tokens in passes of `rows`, chunked, then a token a round."""

    def __init__(self, cfg: nc.Config, weights: dict, column: str, rows: int):
        super().__init__(cfg, weights, column, chunked=True)
        self.rows = rows

    def forward(self, tokens, state, trace=None, embeds=None):
        self.chunked = len(tokens) > 1
        passes = []
        for at in range(0, len(tokens), self.rows):
            part = None
            if embeds is not None:
                inside = (embeds[0] >= at) & (embeds[0] < at + self.rows)
                part = embeds[0][inside] - at, embeds[1][inside]
            passes.append(super().forward(tokens[at:at + self.rows], state, trace, part))
        return tuple(np.concatenate(rows) for rows in zip(*passes))


# -- the goldens

def gaps(trace: nc.Trace) -> dict:
    """How far the selections were from going otherwise: the least gap between the last chosen and the first left-out
    score (indexer rows past top_k) or router key; a boundary between equal scores (every head's ReLU zero: the tie
    rule, the lower positions, decides them) is none."""
    index = [gap for *_, gap in trace.index]
    experts = [gap for *_, gap in trace.experts]
    return {"index_gap_min": min((g for g in index if g > 0), default=None),
            "expert_gap_min": min((g for g in experts if g > 0), default=None)}


def decimals(rows) -> list:
    return np.round(rows, 6).tolist()


def pass_ends(copy: CudaCopy, prompt, rows: int) -> np.ndarray:
    """The last row's logits of each of prompt's passes of `rows` tokens."""
    state = copy.new_state()
    return np.stack([copy.forward(prompt[i:i + rows], state)[0][-1] for i in range(0, len(prompt), rows)])


def cuda_passes(cfg, weights, column: str, prompt, sizes) -> dict:
    """PASSES of prompt in passes of each of sizes rows, on a file set of the model."""
    return {how: {str(n): decimals(pass_ends(CudaCopy(cfg, weights, column, how == "chunked"), prompt, n))
                  for n in sizes} for how in ("chunked", "rowwise")}


def settled(cfg, weights, column: str, prompt) -> bool:
    """Whether float32's own roundings, NUDGES times over, leave the logits of prompt's long passes within LONG_NEAR."""
    rows = max(LONG_PASS_ROWS)
    want = pass_ends(CudaCopy(cfg, weights, column, chunked=True), prompt, rows)
    return all(np.abs(pass_ends(Nudged(cfg, weights, column, seed), prompt, rows) - want).max() <= LONG_NEAR
               for seed in range(NUDGES))


def long_passes(cfg, weights, columns, rng) -> list:
    entries, tries = [], 0
    for length in LONG_LENGTHS:
        while True:
            tries += 1
            assert tries <= 200, f"{len(entries)} prompts of {len(LONG_LENGTHS)} in {tries - 1}"
            prompt = [BOS] + [int(t) for t in rng.integers(FIRST_TEXT, VOCAB, length - 1)]
            # (the MXFP4 set's 8-bit inputs step further than this whatever the prompt)
            if all(settled(cfg, weights, column, prompt) for column in columns if column != "MXFP4"):
                break
        entries.append({"prompt": prompt,
                        "cuda_passes": {column: cuda_passes(cfg, weights, column, prompt, LONG_PASS_ROWS)
                                        for column in columns}})
    print(f"{len(entries)} prompts of long passes in {tries}")
    return entries


def alone(cfg, weights, columns) -> dict:
    tokens = [int(t) for t in np.linspace(FIRST_TEXT, VOCAB - 1, ALONE)]
    cuda = {}
    for column in columns:
        copies = {"round": CudaCopy(cfg, weights, column, chunked=False),
                  "pass": CudaCopy(cfg, weights, column, chunked=True)}
        cuda[column] = {how: decimals([copy.logits([t])[0] for t in tokens]) for how, copy in copies.items()}
    return {"tokens": tokens, "cuda": cuda}


def logit_entries(model, coarse, engines, rng):
    entries = []
    for length in LOGIT_LENGTHS:
        prompt = [BOS] + [int(t) for t in rng.integers(FIRST_TEXT, VOCAB, length - 1)]
        trace, mtp_trace = nc.Trace(), nc.Trace()
        logits, hidden = model.forward(prompt, model.new_state(), trace)
        mtp = model.mtp_forward(model.new_state(), prompt[1:], hidden[:-1], mtp_trace)[0]
        engine = {}
        for column, copy in engines.items():
            copy_trace = nc.Trace()
            engine[column] = {"logits": copy.forward(prompt, copy.new_state(), copy_trace)[0].tolist(),
                              **gaps(copy_trace),
                              "cuda_passes": cuda_passes(copy.cfg, copy.w, column, prompt, PASS_ROWS)}
        entries.append({"prompt": prompt, "reference64": logits.tolist(), "hidden64": hidden.tolist(),
                        "mtp64": mtp.tolist(), "coarse_max_abs": float(np.abs(coarse.logits(prompt) - logits).max()),
                        **gaps(trace), "mtp": gaps(mtp_trace), "engine": engine})
    return entries


def same_choices(copies, prompt, tokens, **how) -> bool:
    """Every copy decodes prompt's tokens (`how`: greedy's penalties or embeds), each choice by MIN_MARGIN or more."""
    for copy in copies:
        chosen, margins = nc.greedy(copy, prompt, len(tokens), **how)
        if chosen != tokens or min(margins) < MIN_MARGIN:
            return False
    return True


def mtp_rounds(rounds, logit_rounds: int = 0) -> list:
    out = []
    for i, r in enumerate(rounds):
        entry = {"pos": r["pos"], "anchor": r["anchor"], "drafts": r["drafts"], "n": r["n"], "margins": r["margins"]}
        if i < logit_rounds:
            entry["logits64"] = r["logits"].tolist()
        out.append(entry)
    return out


def case(model, coarse, engines, prompt, penalty_changes: bool):
    """A golden case for prompt, or None where a choice is too close, the bf16 copy chooses otherwise, an engine copy
    chooses otherwise or closer than MIN_MARGIN, or (penalty_changes) the penalties keep or lose the tokens."""
    trace = nc.Trace()
    plain, margins = nc.greedy(model, prompt, NEW_TOKENS, trace=trace)
    if min(margins) < MIN_MARGIN or nc.greedy(coarse, prompt, NEW_TOKENS)[0] != plain or \
            not same_choices(engines.values(), prompt, plain):
        return None
    presence, frequency = PENALTY
    penalized, penalized_margins = nc.greedy(model, prompt, NEW_TOKENS, presence=presence, frequency=frequency)
    penalty = None
    if min(penalized_margins) >= MIN_MARGIN and \
            nc.greedy(coarse, prompt, NEW_TOKENS, presence=presence, frequency=frequency)[0] == penalized and \
            same_choices(engines.values(), prompt, penalized, presence=presence, frequency=frequency):
        penalty = {"presence": presence, "frequency": frequency, "tokens": penalized,
                   "min_margin": min(penalized_margins), "differs": penalized != plain}
    if penalty_changes and not (penalty and penalty["differs"]):
        return None
    spec, rounds = nc.greedy_spec_mtp(model, prompt, NEW_TOKENS, width=MTP_WIDTH)
    assert spec == plain, (spec, plain)
    sequence = prompt + plain
    oracle = [t if i < len(prompt) or i % 7 != 3 else (t + 1) % VOCAB for i, t in enumerate(sequence)]
    forced, forced_rounds = nc.greedy_spec_mtp(model, prompt, NEW_TOKENS, width=MTP_WIDTH,
                                               oracle=lambda pos, token: oracle[pos] if pos < len(oracle) else 0)
    assert forced == plain, (forced, plain)
    engine = {}
    for column, copy in engines.items():
        copy_trace = nc.Trace()
        copy_margins = nc.greedy(copy, prompt, NEW_TOKENS, trace=copy_trace)[1]
        copy_spec, copy_rounds = nc.greedy_spec_mtp(copy, prompt, NEW_TOKENS, width=MTP_WIDTH)
        assert copy_spec == plain, (column, copy_spec, plain)
        engine[column] = {"min_margin": min(copy_margins), **gaps(copy_trace), "mtp_rounds": mtp_rounds(copy_rounds)}
    return {"prompt": prompt, "tokens": plain, "min_margin": min(margins), **gaps(trace), "penalty": penalty,
            "mtp_rounds": mtp_rounds(rounds, MTP_LOGIT_ROUNDS), "oracle": oracle,
            "mtp_oracle_n": [r["n"] for r in forced_rounds], "engine": engine}


def write_image(out: Path) -> np.ndarray:
    """IMAGE_FILE, as a PPM; returns its pixels [h, w, 3]."""
    side = IMAGE_TILES * TOWER.tile
    rgb = np.random.default_rng(56).integers(0, 256, (side, side, 3), dtype=np.uint8)
    (out / IMAGE_FILE).write_bytes(f"P6\n{side} {side}\n255\n".encode() + rgb.tobytes())
    return rgb


def write_tower(out: Path, flavour: str, weights, rgb) -> dict:
    """The flavour's mmproj, and what the image `rgb` is through it: the golden's "image" but for its prompt."""
    w = px.weights(TOWER, np.random.default_rng(FLAVOURS[flavour].seed + 200))
    name, img_break = f"mmproj-nemochonk-{flavour}.gguf", weights["token_embd.weight"][px.IMG_BREAK]
    px.write_mmproj(out / name, TOWER, w, img_break)
    if flavour == BAD_FLAVOUR:
        px.write_mmproj(out / "bad" / BAD_PROJECTOR, TOWER, w, img_break, projector="another")
        found = differences(out / name, out / "bad" / BAD_PROJECTOR)
        assert found == {"clip.projector_type"}, sorted(found)
    tokens, offsets = px.tokens_of(IMAGE_TILES, IMAGE_TILES)
    embeds = px.transformers_tower(TOWER, w)(px.normalized(rgb))
    assert embeds.shape == (len(offsets), EMBD) and embeds.dtype == np.float64
    return {"mmproj": name, "file": IMAGE_FILE, "at": IMAGE_AT, "image_tokens": tokens, "embed_offsets": offsets,
            "embeds64": embeds.tolist()}


def image_case(cfg, model, coarse, engines, image, rng) -> dict:
    """The golden's "image": write_tower's `image` in the first drawn prompt that keeps the docstring's rule.  The
    image's rows are decoded as float32, as an engine takes them: that rounding alone can step an 8-bit input."""
    rows = IMAGE_AT + np.array(image["embed_offsets"])
    embeds = np.array(image["embeds64"]).astype(np.float32).astype(np.float64)
    in_columns = embeds.reshape(IMAGE_TILES, IMAGE_TILES, EMBD).swapaxes(0, 1).reshape(embeds.shape)
    copies = [coarse, *engines.values(),
              *(CudaDecoding(cfg, model.w, column, n) for column in engines for n in IMAGE_PASS_ROWS)]
    tries, given = 0, {"embeds": (rows, embeds)}
    while True:
        tries += 1
        assert tries <= 400, "no prompt for the image case"
        text = [int(t) for t in rng.integers(FIRST_TEXT, VOCAB, IMAGE_PROMPT - 1 - len(image["image_tokens"]))]
        prompt = [BOS] + text[:IMAGE_AT - 1] + image["image_tokens"] + text[IMAGE_AT - 1:]
        plain, margins = nc.greedy(model, prompt, IMAGE_NEW, **given)
        if min(margins) < MIN_MARGIN:
            continue
        without, text_margins = nc.greedy(model, prompt, WITHOUT_NEW)
        if min(text_margins) < MIN_MARGIN or without[0] == plain[0] or \
                nc.greedy(model, prompt, IMAGE_NEW, embeds=(rows, in_columns))[0] == plain:
            continue
        if same_choices(copies, prompt, plain, **given) and same_choices(copies, prompt, without):
            break
    engine = {}
    for column, copy in engines.items():
        spec, rounds = nc.greedy_spec_mtp(copy, prompt, IMAGE_NEW, width=MTP_WIDTH, **given)
        assert spec == plain, (column, spec, plain)
        engine[column] = {"min_margin": min(nc.greedy(copy, prompt, IMAGE_NEW, **given)[1]),
                          "mtp_rounds": mtp_rounds(rounds)}
    print(f"the image case in {tries} prompts; the RMS of its rows {math.sqrt(np.mean(embeds ** 2)):.2f}")
    return {**image, "prompt": prompt, "tokens": plain, "min_margin": min(margins), "without": without,
            "engine": engine}


def golden(flavour: str, cfg: nc.Config, model, files, image) -> dict:
    coarse = nc.NemoChonk(cfg, model.w, coarse=True)
    engines = {column: Engine(cfg, model.w, column) for column in files}
    rng = np.random.default_rng(FLAVOURS[flavour].seed + 100)
    cases, tries = [], 0
    while len(cases) < CASES:
        tries += 1
        assert tries <= 400, f"{flavour}: {len(cases)} cases of {CASES} in {tries - 1} prompts"
        long = len(cases) >= CASES - LONG_CASES  # the last ones past top_k and a prefill chunk before decoding
        length = int(rng.integers(TOP_K + 33, TOP_K + 57) if long else rng.integers(3, 41))
        prompt = [BOS] + [int(t) for t in rng.integers(FIRST_TEXT, VOCAB, length - 1)]
        found = case(model, coarse, engines, prompt, penalty_changes=not cases)  # the first case's: seen to work
        if found is not None:
            cases.append(found)
    print(f"{flavour}: {len(cases)} cases in {tries} prompts; MTP drafts accepted "
          f"{sum(r['n'] for c in cases for r in c['mtp_rounds'])}, with the oracle "
          f"{[c['mtp_oracle_n'] for c in cases][0]} (first case)")
    return {"flavour": flavour, "files": files, "bos": BOS, "eos": [EOS], "top_k": TOP_K, "new_tokens": NEW_TOKENS,
            "min_margin": MIN_MARGIN, "penalty": list(PENALTY),
            "logits": logit_entries(model, coarse, engines, rng),
            "alone": alone(cfg, model.w, files),
            "long_passes": long_passes(cfg, model.w, files, rng),
            "cases": cases,
            "image": image_case(cfg, model, coarse, engines, image, rng)}


def check_files(out: Path, files, cfg: nc.Config, weights):
    """Every file set reads back as the model: the same description, every weight the same float64 values."""
    for column, (model, *mtp) in files.items():
        loaded = nc.load(out / model, mtp=out / mtp[0] if mtp else None)
        assert loaded.cfg == cfg, (column, loaded.cfg, cfg)
        assert set(loaded.w) == set(weights), column
        for name, value in weights.items():
            assert np.array_equal(loaded.w[name], value), (column, name)


def made_from() -> str:
    """What the files are made from (their stamp): this script, the reference, the towers' pixtral_mmproj.py,
    fixture_common.py (byte_tokens), tekken_tokenizer.py (the special tokens) and the packages' versions."""
    return inputs_digest(Path(__file__), ("gguf", "numpy", "torch", "transformers"),
                         files=(ROOT / "python" / "reference" / "flyx_ref" / "nemochonk.py",
                                ROOT / "tests" / "e2e" / "pixtral_mmproj.py",
                                ROOT / "tests" / "core" / "modelfile" / "fixture_common.py",
                                ROOT / "tests" / "core" / "modelfile" / "tekken_tokenizer.py"))


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / "nemochonk.stamp"
    digest = made_from()  # before anything is made: an input edited meanwhile makes the files again next time
    made = [out / f"golden_nemochonk_{f}.json" for f in FLAVOURS]
    made += [out / f"{prefix}nemochonk-{f}-{c}.gguf" for f in FLAVOURS for c in ("F32", "BF16", "MXFP4")
             for prefix in ("", "mtp-") if prefix == "" or c != "F32"]
    made += [out / f"mmproj-nemochonk-{f}.gguf" for f in FLAVOURS] + [out / IMAGE_FILE]
    made += [out / "bad" / name for name in (*BAD_FILES, BAD_PROJECTOR)]
    made += [out / f"{prefix}nemochonk-wide-MXFP4.gguf" for prefix in ("", "mtp-")]
    if stamp.exists() and stamp.read_text() == digest and all(m.exists() for m in made):
        return
    stamp.unlink(missing_ok=True)
    cfg = config(WIDE)
    weights = draw_weights(cfg, WIDE)
    check_files(out, write_files(out, "wide", WIDE, cfg, weights, columns=("MXFP4",)), cfg, weights)
    rgb = write_image(out)
    for flavour, fl in FLAVOURS.items():
        cfg = config(fl)
        weights = draw_weights(cfg, fl)
        files = write_files(out, flavour, fl, cfg, weights)
        check_files(out, files, cfg, weights)
        if flavour == BAD_FLAVOUR:
            check_bad(out, write_bad(out, fl, cfg, weights))
        image = write_tower(out, flavour, weights, rgb)
        model = nc.NemoChonk(cfg, weights)
        report = nc.self_test(model, list(range(FIRST_TEXT, FIRST_TEXT + TOP_K + 5)), splits=(TOP_K, TOP_K + 1))
        assert all(v < 1e-11 for v in report.values()), report
        with open(out / f"golden_nemochonk_{flavour}.json", "w", encoding="utf-8") as f:
            json.dump(golden(flavour, cfg, model, files, image), f, separators=(",", ":"))
    stamp.write_text(digest)


if __name__ == "__main__":
    if sys.argv[1:] == ["--digest"]:
        print(made_from())
    else:
        main(Path(sys.argv[1]))
