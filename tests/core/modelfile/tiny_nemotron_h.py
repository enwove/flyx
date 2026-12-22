# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A tiny Nemotron-H with experts as llama.cpp's converter lays it out (arch "nemotron_h_moe"), and Hugging Face's own
outputs for it.

    tiny_nemotron_h.gguf      PATTERN's layers on a hidden size of 64: Mamba-2 mixers (8 heads of 16 in 2 groups, a
                              state of 32, a conv of 4 with a bias), an attention (4 heads of 32 over 2 K/V heads, no
                              rotary), 8 gateless experts of 96 (2 a token) beside a shared one of 160; the mixers',
                              experts' and shared expert's matrices in Q5_0 (the real files' main type: none of their
                              widths holds whole K-quant blocks), the attention, embedding and head in Q8_0, the rest
                              float32
    golden_nemotron_h.json    transformers' NemotronHForCausalLM in float64 on the weights the file holds (every block
                              decoded back into it), greedy: each case's tokens and the smallest margin between the
                              best two logits along them; the cases kept have one of at least MIN_MARGIN, and every
                              router of every position a gap of at least MIN_ROUTER_GAP between the scores it chooses
                              its k-th and (k+1)-th experts by (an engine's rounding then moves no token and no expert)
    tiny_nemotron_h_f32.gguf, golden_nemotron_h_f32.json
                              the same with every tensor float32 (write's quant False)
    tiny_nemotron_h_nvfp4.gguf, golden_nemotron_h_nvfp4.json
                              wider (NVFP4_WIDTHS) with the mixers', experts' and shared expert's matrices in GGML's
                              NVFP4 as llama.cpp's converter writes NVIDIA's Nemotron-3-Nano NVFP4: NAME.scale beside
                              each, one value a matrix and one an expert; the attention, embedding and head in bf16.
                              Every matrix's columns are whole stages of 128 values, but the down experts' 1.5, as the
                              real file's 14.5

Its vocabulary: the 256 bytes as GPT-2 writes them, ChatML's and the text's control tokens, reserved ones up to 512;
its pre-tokenizer tekken, with add_bos_token as the real files have it.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import gguf
import numpy as np

from fixture_common import byte_tokens, inputs_digest, quantized

WIDTHS = (64, 96, 160)  # the hidden size, an expert's and the shared one's
NH, NKV, HD, E, TOP_K, VOCAB = 4, 2, 32, 8, 2, 512
GROUPS, HEADS, CH, STATE, CONV = 2, 8, 16, 32, 4  # Mamba-2
INNER = HEADS * CH
EPS, ROUTE_SCALE = 1e-5, 2.5
PATTERN = "MEM*EMEMEM*E"  # M Mamba-2, E experts, * attention: mixers with and without experts after them
NVFP4_WIDTHS = (128, 192, 256)  # the hidden size, an expert's and the shared one's, in place of H, INTER, SHARED
SPECIALS = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"]
MIN_MARGIN, MIN_ROUTER_GAP, NEW_TOKENS, CASES = 0.15, 0.002, 12, 8


def made_from() -> str:
    """What the files are made from (their stamp): this script, fixture_common.py (byte_tokens, quantized),
    make_gguf.py (nvfp4_blocks) and the packages that make them."""
    return inputs_digest(Path(__file__), ("torch", "transformers", "gguf", "numpy"),
                         files=tuple(Path(__file__).resolve().parent / n for n in ("fixture_common.py", "make_gguf.py")))


def write(out: Path, quant: bool = True, stem: str = "nemotron_h", nvfp4=None):
    """quant False: every tensor float32 (no input rounding anywhere).  nvfp4: the writer of GGML's NVFP4 blocks
    (make_gguf.py's nvfp4_blocks), for the file in them.  Skipped where the files are there, made from the same inputs
    (their stamp)."""
    H, INTER, SHARED = NVFP4_WIDTHS if nvfp4 else WIDTHS
    stamp = out / f"tiny_{stem}.stamp"
    digest = made_from()  # before anything is made: an input edited meanwhile makes the files again next time
    if stamp.exists() and stamp.read_text() == digest and (out / f"tiny_{stem}.gguf").exists() and \
            (out / f"golden_{stem}.json").exists():
        return
    import torch
    from transformers import NemotronHConfig, NemotronHForCausalLM

    torch.set_num_threads(min(4, os.cpu_count() or 1))  # a tiny model's products: more threads only spin
    torch.manual_seed(20261219)
    rng = np.random.default_rng(20261219)
    kinds = {"M": "linear_attention", "E": "moe", "*": "full_attention"}
    cfg = NemotronHConfig(
        vocab_size=VOCAB, hidden_size=H, layers_block_type=[kinds[c] for c in PATTERN], num_attention_heads=NH,
        num_key_value_heads=NKV, head_dim=HD, ssm_state_size=STATE, mamba_num_heads=HEADS, mamba_head_dim=CH,
        n_groups=GROUPS, conv_kernel=CONV, expand=INNER // H, n_routed_experts=E, num_experts_per_tok=TOP_K,
        moe_intermediate_size=INTER, moe_shared_expert_intermediate_size=SHARED, routed_scaling_factor=ROUTE_SCALE,
        norm_topk_prob=True, layer_norm_epsilon=EPS, tie_word_embeddings=False,
        max_position_embeddings=131072)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"  # its loop over the experts (grouped_mm takes no float64)
    model = NemotronHForCausalLM(cfg).eval()
    sd = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    filled = set()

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
        v = back(held) if back else held
        assert sd[hf].shape == tuple(v.shape), (hf, sd[hf].shape, v.shape)
        sd[hf] = torch.from_numpy(np.ascontiguousarray(v))
        filled.add(hf)

    def put_nvfp4(name, a, hf):
        """a [N, K] or [E, N, K] into the file as GGML NVFP4 blocks over a scale a matrix or an expert, NAME.scale."""
        stack = a if a.ndim == 3 else a[None]
        s = (np.abs(stack).reshape(len(stack), -1).max(axis=1) / (6 * 448) *
             rng.uniform(1.0, 4.0, size=len(stack))).astype(np.float32)
        blocks = nvfp4(np.ascontiguousarray((stack / s[:, None, None]).reshape(-1, a.shape[-1]), np.float32))
        nv = gguf.GGMLQuantizationType.NVFP4
        tensors.append((name, blocks.reshape(*a.shape[:-1], -1), nv))
        tensors.append((name.removesuffix(".weight") + ".scale", s, None))
        held = gguf.quants.dequantize(blocks, nv).reshape(stack.shape) * s[:, None, None]
        assert sd[hf].shape == a.shape, (hf, sd[hf].shape, a.shape)
        sd[hf] = torch.from_numpy(held.reshape(a.shape).astype(np.float32))
        filled.add(hf)

    def put_main(name, a, hf):
        """A mixer's, an expert stack's or the shared expert's matrix: the file's main type."""
        if nvfp4:
            put_nvfp4(name, a, hf)
        else:
            put(name, a, gguf.GGMLQuantizationType.Q5_0 if quant else None, hf)

    Q8 = None if not quant else gguf.GGMLQuantizationType.BF16 if nvfp4 else gguf.GGMLQuantizationType.Q8_0
    put("token_embd.weight", rnd((VOCAB, H), 1.0), Q8, "model.embeddings.weight")
    put("output_norm.weight", 1 + rnd((H,), 0.1), None, "model.norm_f.weight")
    put("output.weight", rnd((VOCAB, H), 4 / np.sqrt(H)), Q8, "lm_head.weight")  # logits far apart
    for i, kind in enumerate(PATTERN):
        b, p = f"blk.{i}.", f"model.layers.{i}."
        m = p + "mixer."
        put(b + "attn_norm.weight", 1 + rnd((H,), 0.1), None, p + "norm.weight")
        if kind == "*":
            for n, rows in (("q", NH * HD), ("k", NKV * HD), ("v", NKV * HD)):
                put(b + f"attn_{n}.weight", rnd((rows, H), 1 / np.sqrt(H)), Q8, m + f"{n}_proj.weight")
            put(b + "attn_output.weight", rnd((H, NH * HD), 1 / np.sqrt(NH * HD)), Q8, m + "o_proj.weight")
        elif kind == "E":
            put(b + "ffn_gate_inp.weight", rnd((E, H), 2 / np.sqrt(H)), None, m + "gate.weight")  # no score at 0 or 1
            put(b + "exp_probs_b.bias", rnd((E,), 0.1), None, m + "gate.e_score_correction_bias")
            put_main(b + "ffn_up_exps.weight", rnd((E, INTER, H), 1 / np.sqrt(H)), m + "experts.up_proj")
            put_main(b + "ffn_down_exps.weight", rnd((E, H, INTER), 1 / np.sqrt(INTER)), m + "experts.down_proj")
            put_main(b + "ffn_up_shexp.weight", rnd((SHARED, H), 1 / np.sqrt(H)), m + "shared_experts.up_proj.weight")
            put_main(b + "ffn_down_shexp.weight", rnd((H, SHARED), 1 / np.sqrt(SHARED)),
                     m + "shared_experts.down_proj.weight")
        else:
            C = INNER + 2 * GROUPS * STATE
            put_main(b + "ssm_in.weight", rnd((INNER + C + HEADS, H), 1 / np.sqrt(H)), m + "in_proj.weight")
            put(b + "ssm_conv1d.weight", rnd((C, CONV), 0.6), None, m + "conv1d.weight", lambda w: w[:, None, :])
            put(b + "ssm_conv1d.bias", rnd((C,), 0.2), None, m + "conv1d.bias")
            put(b + "ssm_dt.bias", rnd((HEADS,), 0.5) - 1, None, m + "dt_bias")
            # the file's A is -exp(A_log); a decay of e^(-dt) to e^(-4 dt) a row
            put(b + "ssm_a", -rng.uniform(1, 4, size=(HEADS, 1)), None, m + "A_log", lambda a: np.log(-a[:, 0]))
            put(b + "ssm_d", 1 + rnd((HEADS, 1), 0.3), None, m + "D", lambda d: d[:, 0])
            put(b + "ssm_norm.weight", 1 + rnd((GROUPS, INNER // GROUPS), 0.1), None, m + "norm.weight",
                lambda w: w.reshape(-1))
            put_main(b + "ssm_out.weight", rnd((H, INNER), 1 / np.sqrt(INNER)), m + "out_proj.weight")
    assert filled == set(sd), f"tensors of transformers' model the file does not hold: {sorted(set(sd) - filled)}"
    model.load_state_dict(sd)
    model = model.double()
    special = gguf_file(out / f"tiny_{stem}.gguf", tensors, (H, INTER, SHARED))

    eos = [special["</s>"], special["<|im_end|>"]]
    cases = []
    gaps = []  # the routers' smallest k-th to (k+1)-th gap in the last forward

    def router_gap(module, inputs, _output):
        z = torch.nn.functional.linear(inputs[0].reshape(-1, H).double(), module.weight.double())
        top = torch.topk(z.sigmoid() + module.e_score_correction_bias, TOP_K + 1, dim=-1).values
        gaps.append(float((top[..., TOP_K - 1] - top[..., TOP_K]).min()))

    # The coarsest an engine reads this model with no 8-bit inputs: every matrix's inputs and a Mamba-2 in-projection's
    # outputs in bf16 (a prefill pass's tensor cores), a float32 file's matrices in bf16 too, or those alone (a round,
    # which keeps float32 inputs and a float32 router).  A case kept gives the same tokens under each: a random model's
    # next token moves with one expert, and one expert with its router's last bits.
    def b16(t):
        return t.to(torch.bfloat16).to(t.dtype)

    def rounded(weights, inputs):
        m = copy.deepcopy(model)
        for name, mod in m.named_modules():
            router, experts = (type(mod).__name__ == "NemotronH" + k for k in ("TopkRouter", "Experts"))
            if not (isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)) or router or experts):
                continue
            if inputs and not isinstance(mod, torch.nn.Embedding):
                mod.register_forward_pre_hook(lambda _m, inp: (b16(inp[0]),) + tuple(inp[1:]))
            if inputs and name.endswith("in_proj"):
                mod.register_forward_hook(lambda _m, _inp, out: b16(out))
            if weights and not router:
                for w in mod.parameters(recurse=False):
                    w.data = b16(w.data)
        return m

    coarse = [rounded(False, True)] if quant else [rounded(True, True), rounded(True, False)]

    def greedy(m, prompt):
        ids = list(prompt)
        for _ in range(NEW_TOKENS):
            ids.append(int(torch.argmax(m(torch.tensor([ids]), use_cache=False).logits[0, -1])))
            if ids[-1] in eos:
                break
        return ids[len(prompt):]

    for layer, kind in zip(model.model.layers, PATTERN):
        if kind == "E":
            layer.mixer.gate.register_forward_hook(router_gap)
    with torch.no_grad():
        for n in [int(x) for x in rng.integers(3, 41, size=600)]:
            if len(cases) == CASES:
                break
            prompt = [int(t) for t in rng.integers(0, 256, size=n)]
            ids, margin, gap = list(prompt), float("inf"), float("inf")
            for _ in range(NEW_TOKENS):
                gaps.clear()
                logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
                gap = min([gap] + gaps)
                top = torch.topk(logits, 2).values
                margin = min(margin, float(top[0] - top[1]))
                if margin < MIN_MARGIN or gap < MIN_ROUTER_GAP:
                    break
                t = int(torch.argmax(logits))
                ids.append(t)
                if t in eos:
                    break
            if margin >= MIN_MARGIN and gap >= MIN_ROUTER_GAP and all(greedy(m, prompt) == ids[n:] for m in coarse):
                cases.append({"prompt": prompt, "tokens": ids[n:], "min_margin": margin, "min_router_gap": gap})
    assert len(cases) == CASES, f"only {len(cases)} cases with a clear margin"
    (out / f"golden_{stem}.json").write_text(json.dumps({"eos": eos, "cases": cases}), encoding="utf-8")
    stamp.write_text(digest)


def gguf_file(path: Path, tensors, widths) -> dict:
    """The file at path: Nemotron-H's keys for these sizes (widths: WIDTHS' or NVFP4_WIDTHS'), the vocabulary, the
    tensors (name, data, raw dtype or None); the special tokens' ids."""
    H, INTER, SHARED = widths
    arch = "nemotron_h_moe"
    w = gguf.GGUFWriter(str(path), arch)
    w.add_name("tiny-nemotron-h")
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    w.add_block_count(len(PATTERN))
    w.add_context_length(131072)
    w.add_embedding_length(H)
    w.add_feed_forward_length([INTER if c == "E" else 0 for c in PATTERN])
    w.add_head_count(NH)
    w.add_head_count_kv([NKV if c == "*" else 0 for c in PATTERN])
    w.add_key_length(HD)
    w.add_value_length(HD)
    w.add_layer_norm_rms_eps(EPS)
    w.add_expert_count(E)
    w.add_expert_used_count(TOP_K)
    w.add_expert_group_count(1)
    w.add_expert_shared_count(1)
    w.add_expert_weights_norm(True)
    w.add_expert_weights_scale(ROUTE_SCALE)
    w.add_uint32(f"{arch}.expert_feed_forward_length", INTER)
    w.add_uint32(f"{arch}.expert_shared_feed_forward_length", SHARED)
    for key, v in (("conv_kernel", CONV), ("state_size", STATE), ("group_count", GROUPS), ("inner_size", INNER),
                   ("time_step_rank", HEADS)):
        w.add_uint32(f"{arch}.ssm.{key}", v)
    b = byte_tokens()
    merged = [b[ord("t")] + b[ord("h")], b[ord("h")] + b[ord("e")]]  # two merges: a tokenizer has some
    tokens = b + SPECIALS + merged + [f"<SPECIAL_{i}>" for i in range(VOCAB - 256 - len(SPECIALS) - len(merged))]
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "tekken")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", [1] * 256 + [3] * len(SPECIALS) + [1] * len(merged) +
                [3] * (VOCAB - 256 - len(SPECIALS) - len(merged)))
    w.add_array("tokenizer.ggml.merges", [f"{b[ord('t')]} {b[ord('h')]}", f"{b[ord('h')]} {b[ord('e')]}"])
    special = {t: 256 + i for i, t in enumerate(SPECIALS)}
    w.add_uint32("tokenizer.ggml.bos_token_id", special["<s>"])
    w.add_uint32("tokenizer.ggml.eos_token_id", special["<|im_end|>"])
    w.add_bool("tokenizer.ggml.add_bos_token", True)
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


if __name__ == "__main__":
    import sys
    write(Path(sys.argv[1]))
    write(Path(sys.argv[1]), quant=False, stem="nemotron_h_f32")
    from make_gguf import nvfp4_blocks
    write(Path(sys.argv[1]), stem="nemotron_h_nvfp4", nvfp4=nvfp4_blocks)
