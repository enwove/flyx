# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The tiny NemoChonk (Mistral 5) models in llama.cpp's GGUF layout and their golden outputs from the float64
reference (python/reference/flyx_ref/nemochonk.py).  No GPU, no network.

    python tests/e2e/make_nemochonk.py OUT_DIR

Two flavours, both with the real models' per-head sizes (GDP keys of 128, values of 64, 3 updates a token, a conv of
4 taps; attention heads of 256 over one K/V head; indexer heads of 128), a hidden size of 256, 512 tokens and an
indexer top_k of 8, and every block kind (M- M *E ME, a GDP block just before an attention block):

* nano: blocks M- M *E ME M *E ME M-, 2 GDP heads, 16 query heads, 4 indexer heads, 16 experts of 128 (4 used) over a
  latent of 64; the router's bias on its scores; no decay floor; the MTP layer routes from before its attention
  (its own ffn_pre_exp_norm);
* flash: blocks M- M *E ME ME M *E ME M-, 4 GDP heads, 32 query heads, 8 indexer heads, 24 experts of 160 (6 used)
  over a latent of 96; the bias on the router's logits; ssm.decay_min -20 (one GDP head a block decays past it); the
  MTP layer routes from its FFN norm's output.

Each flavour in three sets of files holding the same values (every weight drawn on the grid of the narrowest type
that stores it: matrices q 2^k with |q| <= 127 a block of 32 (Q8_0 with a power-of-two scale, BF16, F32 alike),
experts E2M1 codes times a power of two (MXFP4), stream retentions of 8 bits (BF16)):

* nemochonk-<f>-F32.gguf: every tensor F32, the MTP layer inside (block_count one more, nextn_predict_layers 1);
* nemochonk-<f>-BF16.gguf and mtp-nemochonk-<f>-BF16.gguf: matrices BF16, experts MXFP4, the rest F32 (unsloth's
  BF16 conversion); the MTP layer in a file of its own beside the model (its arrays a block longer, its block's
  tensors and copies of token_embd and output);
* nemochonk-<f>-MXFP4.gguf and mtp-nemochonk-<f>-MXFP4.gguf: ggml-org's types (matrices Q8_0, experts MXFP4, stream
  mixes and indexer.proj BF16, router, conv and vectors F32).

and golden_nemochonk_<f>.json, one for all three (their weights decode to the same float64 values, checked here):

    {"flavour", "files": {"F32": [model], "BF16": [model, mtp], "MXFP4": [model, mtp]},
     "bos", "eos": [ids], "top_k", "new_tokens", "min_margin", "penalty": [presence, frequency],
     "logits": [{"prompt", "reference64": [T][vocab] float64 logits,
                 "hidden64": [T][256] the head's input after output_norm (what the MTP reads),
                 "mtp64": [T-1][vocab] the MTP layer's logits over the entries (hidden64[j], prompt[j+1]),
                 "coarse_max_abs": how far the bf16 copy's logits are, SELECTIONS, "mtp": {SELECTIONS}}],
     "cases": [{"prompt", "tokens", "min_margin", SELECTIONS,
                "penalty": {"presence", "frequency", "tokens", "min_margin", "differs"} or null,
                "mtp_rounds": [{"pos", "anchor", "drafts", "n", "margins", ("logits64": [3][vocab], the first two)}],
                "oracle": prompt + tokens wrong where the position is 3 mod 7, "mtp_oracle_n": [accepted a round]}]}

SELECTIONS: "index_gap_min" and "expert_gap_min", the least gap between the last chosen and the first left-out indexer
score or router key (null: none chosen from more), "index_ties" and "expert_ties", the rows whose boundary fell
between equal scores (in practice positions every indexer head's ReLU gives 0; the tie rule decides them).

The cases decode greedily NEW_TOKENS tokens past their prompt (no stop) and are kept where every choice leads by
MIN_MARGIN and a copy that rounds every linear's weights and inputs to bfloat16 makes the same choices; penalties
likewise or null.  The MTP rounds are greedy_spec_mtp's (3 drafts a round, entries (h_j, t_{j+1}), no (t_0, 0) entry),
the oracle's as golden_test's MTP oracle runs them.  The files are made again where one is missing or the stamp is not
the digest of what they are made from (this script, the reference, fixture_common.py, the packages' versions).
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python" / "reference"), str(ROOT / "tests" / "core" / "modelfile")]
from fixture_common import byte_tokens, inputs_digest  # noqa: E402
from flyx_ref import nemochonk as nc  # noqa: E402

EMBD, VOCAB, TOP_K, CONTEXT = 256, 512, 8, 4096
HEAD_DIM, INDEX_DIM, SSM_DK, SSM_DV, CONV = 256, 128, 128, 64, 4
ROUTED_SCALE = float(np.float32(3.16))  # the real models' expert_weights_scale, as its f32 key holds it
EPS_RMS, EPS_LN = float(np.float32(1e-5)), float(np.float32(1e-6))
# the real files' pre-tokenizer is tekken-num3, which flyx's tokenizer does not split yet: gpt-4o loads in flyx and
# llama.cpp alike, and the goldens are token ids
PRE_TOKENIZER = "gpt-4o"
# the real vocabulary's first control tokens (ids 0 to 39 of its 1000), then GPT-2's bytes, then merges of them
CONTROL = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
           "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]", "[PREFIX]", "[MIDDLE]",
           "[SUFFIX]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_CONTENT]"] + \
          [f"<SPECIAL_{i}>" for i in range(20, 24)] + ["[AUDIO]", "[BEGIN_AUDIO]"] + \
          [f"<SPECIAL_{i}>" for i in range(26, 32)] + \
          ["[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "<SPECIAL_38>",
           "<SPECIAL_39>"]
UNK, BOS, EOS, PAD = 0, 1, 2, 11
FIRST_TEXT = len(CONTROL)  # prompts draw from the bytes and merges
MIN_MARGIN, NEW_TOKENS, CASES, LONG_CASES = 0.15, 16, 6, 2
PENALTY = (1.5, 0.25)  # presence, frequency (make_tiny.py's)
LOGIT_LENGTHS = (6, 9, 48)  # all visible; just past top_k; past top_k and a prefill chunk of 32
MTP_WIDTH, MTP_LOGIT_ROUNDS = 3, 2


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

F32, F16, Q8_0, BF16, MXFP4 = (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16,
                               gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.BF16,
                               gguf.GGMLQuantizationType.MXFP4)
FILE_TYPE = {"F32": 0, "BF16": 32, "MXFP4": 38}  # general.file_type: all F32, mostly BF16, MXFP4 experts
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def config(fl: Flavour) -> nc.Config:
    kinds = list(fl.blocks) + ["*E"]  # the MTP layer last
    return nc.Config(
        n_embd=EMBD, n_vocab=VOCAB, n_layer=len(fl.blocks), head_count_kv=tuple(int(k[0] == "*") for k in kinds),
        ffn_length=tuple(fl.dense_ffn if k.endswith("-") else 0 for k in kinds),
        expert_ffn_length=tuple(fl.expert_ffn if k.endswith("E") else 0 for k in kinds), n_head=fl.n_head,
        head_dim=HEAD_DIM, n_expert=fl.n_expert, n_expert_used=fl.n_expert_used, expert_weights_scale=ROUTED_SCALE,
        expert_weights_norm=True, latent=fl.latent, idx_heads=fl.idx_heads, idx_dim=INDEX_DIM, idx_top_k=TOP_K,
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


def mxfp4_blocks(values):
    """MXFP4 blocks holding values exactly: a power-of-two scale that makes every value of the block an E2M1 one."""
    v = values.reshape(-1, 32)
    amax = np.abs(v).max(axis=1)
    exponent = np.where(amax == 0, 127, -1)
    for top in E2M1[:0:-1]:  # the block's largest magnitude as each code in turn
        mantissa, power = np.frexp(amax / top)
        fits = (mantissa == 0.5) & (amax > 0)
        scaled = np.abs(v) / np.where(fits, amax / top, 1.0)[:, None]
        fits &= np.isin(scaled, E2M1).all(axis=1)
        exponent = np.where((exponent < 0) & fits, power + 126, exponent)
    assert (exponent >= 0).all() and (exponent < 255).all(), "not on an MXFP4 grid"
    scaled = v / np.ldexp(1.0, exponent - 127)[:, None]
    codes = np.searchsorted(E2M1, np.abs(scaled)) + 8 * (scaled < 0)
    blocks = np.empty((len(v), 17), np.uint8)
    blocks[:, 0] = exponent
    blocks[:, 1:] = codes[:, :16] | (codes[:, 16:] << 4)
    return blocks.reshape(*values.shape[:-1], -1)


def encoded(values, typ):
    """values as the writer takes a tensor of type typ: its array and raw type."""
    if typ == F32:
        return values.astype(np.float32), None
    if typ == BF16:
        bits = values.astype(np.float32).view(np.uint32)
        assert not (bits & 0xFFFF).any(), "not on a BF16 grid"
        return (bits >> 16).astype(np.uint16).view(np.uint8).reshape(*values.shape[:-1], -1), BF16
    return (q8_0_blocks(values) if typ == Q8_0 else mxfp4_blocks(values)), typ


def tokenizer_keys():
    letters = "abcdefghijklmnopqrstuvwxyz"
    space = byte_tokens()[ord(" ")]
    pairs = [(space, c) for c in letters] + [(a, b) for a in letters for b in letters]
    merges = pairs[:VOCAB - FIRST_TEXT - 256]
    tokens = CONTROL + byte_tokens() + [a + b for a, b in merges]
    assert len(tokens) == VOCAB and len(set(tokens)) == VOCAB
    return [("tokenizer.ggml.model", "str", "gpt2"), ("tokenizer.ggml.pre", "str", PRE_TOKENIZER),
            ("tokenizer.ggml.merges", "str[]", [f"{a} {b}" for a, b in merges]),
            ("tokenizer.ggml.bos_token_id", "u32", BOS), ("tokenizer.ggml.eos_token_id", "u32", EOS),
            ("tokenizer.ggml.unknown_token_id", "u32", UNK), ("tokenizer.ggml.padding_token_id", "u32", PAD),
            ("tokenizer.ggml.tokens", "str[]", tokens), ("tokenizer.ggml.scores", "i32[]", [0] * VOCAB),
            ("tokenizer.ggml.token_type", "i32[]", [3] * FIRST_TEXT + [1] * (VOCAB - FIRST_TEXT))]


def model_keys(flavour: str, fl: Flavour, cfg: nc.Config, column: str, with_mtp: bool):
    """The keys in the real files' order; the per-block arrays a block longer where the file has the MTP layer.
    add_bos_token is left out (the real files say true, which flyx's GGUF reader refuses today)."""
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
    keys += [(a + "vocab_size", "u32", VOCAB), ("tokenizer.ggml.add_eos_token", "bool", False)]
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


def write_files(out: Path, flavour: str, fl: Flavour, cfg: nc.Config, weights) -> dict[str, list[str]]:
    mtp_prefix = f"blk.{cfg.n_layer}."
    names = sorted(weights, key=tensor_order)
    files = {}
    for column in ("F32", "BF16", "MXFP4"):
        model = f"nemochonk-{flavour}-{column}.gguf"
        embedded = column == "F32"
        in_model = [n for n in names if embedded or not n.startswith(mtp_prefix)]
        write_gguf(out / model, model_keys(flavour, fl, cfg, column, embedded),
                   [(n, weights[n], storage(n, weights[n].shape, column)) for n in in_model])
        files[column] = [model]
        if not embedded:
            sidecar = f"mtp-{model}"
            in_sidecar = [n for n in names if n.startswith(mtp_prefix) or n in ("output.weight", "token_embd.weight")]
            write_gguf(out / sidecar, model_keys(flavour, fl, cfg, column, True),
                       [(n, weights[n], storage(n, weights[n].shape, column)) for n in in_sidecar])
            files[column].append(sidecar)
    return files


# -- the goldens

def gaps(trace: nc.Trace) -> dict:
    """How far the selections were from going otherwise: the least gap between the last chosen and the first left-out
    score (indexer rows past top_k) or router key, and the rows whose boundary fell between equal scores (every head's
    ReLU zero: the tie rule, the lower positions, decides them)."""
    index = [gap for *_, gap in trace.index]
    experts = [gap for *_, gap in trace.experts]
    return {"index_gap_min": min((g for g in index if g > 0), default=None), "index_ties": index.count(0.0),
            "expert_gap_min": min((g for g in experts if g > 0), default=None), "expert_ties": experts.count(0.0)}


def logit_entries(model, coarse, rng):
    entries = []
    for length in LOGIT_LENGTHS:
        prompt = [BOS] + [int(t) for t in rng.integers(FIRST_TEXT, VOCAB, length - 1)]
        trace, mtp_trace = nc.Trace(), nc.Trace()
        logits, hidden = model.forward(prompt, model.new_state(), trace)
        mtp = model.mtp_forward(model.new_state(), prompt[1:], hidden[:-1], mtp_trace)[0]
        entries.append({"prompt": prompt, "reference64": logits.tolist(), "hidden64": hidden.tolist(),
                        "mtp64": mtp.tolist(), "coarse_max_abs": float(np.abs(coarse.logits(prompt) - logits).max()),
                        **gaps(trace), "mtp": gaps(mtp_trace)})
    return entries


def case(model, coarse, prompt):
    """A golden case for prompt, or None where a choice is too close or the bf16 copy chooses otherwise."""
    trace = nc.Trace()
    plain, margins = nc.greedy(model, prompt, NEW_TOKENS, trace=trace)
    if min(margins) < MIN_MARGIN or nc.greedy(coarse, prompt, NEW_TOKENS)[0] != plain:
        return None
    spec, rounds = nc.greedy_spec_mtp(model, prompt, NEW_TOKENS, width=MTP_WIDTH)
    assert spec == plain, (spec, plain)
    sequence = prompt + plain
    oracle = [t if i < len(prompt) or i % 7 != 3 else (t + 1) % VOCAB for i, t in enumerate(sequence)]
    forced, forced_rounds = nc.greedy_spec_mtp(model, prompt, NEW_TOKENS, width=MTP_WIDTH,
                                               oracle=lambda pos, token: oracle[pos] if pos < len(oracle) else 0)
    assert forced == plain, (forced, plain)
    presence, frequency = PENALTY
    penalized, penalized_margins = nc.greedy(model, prompt, NEW_TOKENS, presence=presence, frequency=frequency)
    penalty = None
    if min(penalized_margins) >= MIN_MARGIN and \
            nc.greedy(coarse, prompt, NEW_TOKENS, presence=presence, frequency=frequency)[0] == penalized:
        penalty = {"presence": presence, "frequency": frequency, "tokens": penalized,
                   "min_margin": min(penalized_margins), "differs": penalized != plain}
    mtp_rounds = []
    for i, r in enumerate(rounds):
        entry = {"pos": r["pos"], "anchor": r["anchor"], "drafts": r["drafts"], "n": r["n"], "margins": r["margins"]}
        if i < MTP_LOGIT_ROUNDS:
            entry["logits64"] = r["logits"].tolist()
        mtp_rounds.append(entry)
    return {"prompt": prompt, "tokens": plain, "min_margin": min(margins), **gaps(trace), "penalty": penalty,
            "mtp_rounds": mtp_rounds, "oracle": oracle, "mtp_oracle_n": [r["n"] for r in forced_rounds]}


def golden(flavour: str, cfg: nc.Config, model, files) -> dict:
    coarse = nc.NemoChonk(cfg, model.w, coarse=True)
    rng = np.random.default_rng(FLAVOURS[flavour].seed + 100)
    cases, tries = [], 0
    while len(cases) < CASES:
        tries += 1
        assert tries <= 400, f"{flavour}: {len(cases)} cases of {CASES} in {tries - 1} prompts"
        long = len(cases) >= CASES - LONG_CASES  # the last ones past top_k and a prefill chunk before decoding
        length = int(rng.integers(TOP_K + 33, TOP_K + 57) if long else rng.integers(3, 41))
        prompt = [BOS] + [int(t) for t in rng.integers(FIRST_TEXT, VOCAB, length - 1)]
        found = case(model, coarse, prompt)
        if found is not None:
            cases.append(found)
    assert any(c["penalty"] and c["penalty"]["differs"] for c in cases), "the penalties change no case"
    print(f"{flavour}: {len(cases)} cases in {tries} prompts; MTP drafts accepted "
          f"{sum(r['n'] for c in cases for r in c['mtp_rounds'])}, with the oracle "
          f"{[c['mtp_oracle_n'] for c in cases][0]} (first case)")
    return {"flavour": flavour, "files": files, "bos": BOS, "eos": [EOS], "top_k": TOP_K, "new_tokens": NEW_TOKENS,
            "min_margin": MIN_MARGIN, "penalty": list(PENALTY), "logits": logit_entries(model, coarse, rng),
            "cases": cases}


def check_files(out: Path, files, cfg: nc.Config, weights):
    """Every file set reads back as the model: the same description, every weight the same float64 values."""
    for column, (model, *mtp) in files.items():
        loaded = nc.load(out / model, mtp=out / mtp[0] if mtp else None)
        assert loaded.cfg == cfg, (column, loaded.cfg, cfg)
        assert set(loaded.w) == set(weights), column
        for name, value in weights.items():
            assert np.array_equal(loaded.w[name], value), (column, name)


def made_from() -> str:
    """What the files are made from (their stamp): this script, the reference, fixture_common.py (byte_tokens) and
    the packages' versions."""
    return inputs_digest(Path(__file__), ("gguf", "numpy"),
                         files=(ROOT / "python" / "reference" / "flyx_ref" / "nemochonk.py",
                                ROOT / "tests" / "core" / "modelfile" / "fixture_common.py"))


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / "nemochonk.stamp"
    digest = made_from()  # before anything is made: an input edited meanwhile makes the files again next time
    made = [out / f"golden_nemochonk_{f}.json" for f in FLAVOURS]
    made += [out / f"{prefix}nemochonk-{f}-{c}.gguf" for f in FLAVOURS for c in ("F32", "BF16", "MXFP4")
             for prefix in ("", "mtp-") if prefix == "" or c != "F32"]
    if stamp.exists() and stamp.read_text() == digest and all(m.exists() for m in made):
        return
    stamp.unlink(missing_ok=True)
    for flavour, fl in FLAVOURS.items():
        cfg = config(fl)
        weights = draw_weights(cfg, fl)
        files = write_files(out, flavour, fl, cfg, weights)
        check_files(out, files, cfg, weights)
        model = nc.NemoChonk(cfg, weights)
        report = nc.self_test(model, list(range(FIRST_TEXT, FIRST_TEXT + TOP_K + 5)), splits=(TOP_K, TOP_K + 1))
        assert all(v < 1e-11 for v in report.values()), report
        with open(out / f"golden_nemochonk_{flavour}.json", "w", encoding="utf-8") as f:
            json.dump(golden(flavour, cfg, model, files), f, separators=(",", ":"))
    stamp.write_text(digest)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
