# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""python/convert: what the converter refuses rather than write a model the engine computes differently from
transformers, and the tokens a tokenizer's post-processor puts before a text (the engine puts them before a raw
prompt); a V-LoRA's (the target's own adapters: export_vlora.py's directory) and what is refused of it and of its
checkpoints; a drafter kept as published.  No model, no torch: configs written here, a tokenizer trained here,
safetensors written here, checkpoints as numpy arrays.

    python tests/python/convert/convert_test.py

The V-LoRA tensors of a converted file against their sources, byte for byte: check_lora_convert.py.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python", "convert"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))

from check import check, finish  # noqa: E402
import export_vlora  # noqa: E402
from flyx_convert.convert import (canonical_dense_config, canonical_gemma4_config,  # noqa: E402
                                  canonical_target_config, convert, convert_draft)
from flyx_convert.fileformat import MAGIC, Reader, Writer  # noqa: E402
from flyx_convert.lora import add_lora  # noqa: E402
from flyx_convert.tokenizer_export import GEMMA4_TEXT_MARKS, MINICPM5_NUMBERS, MINICPM5_SPLIT, export  # noqa: E402


def refused(f, arg, because: str) -> bool:
    try:
        f(arg)
    except ValueError as e:
        return because in str(e)
    return False


# MiniCPM5-1B's config.json, as published (a Llama).
LLAMA = {"model_type": "llama", "hidden_size": 1536, "num_hidden_layers": 24, "num_attention_heads": 16,
         "num_key_value_heads": 2, "head_dim": 128, "intermediate_size": 4608, "vocab_size": 130560,
         "rms_norm_eps": 1e-6, "rope_theta": 5000000, "rope_scaling": None, "hidden_act": "silu",
         "attention_bias": False, "mlp_bias": False, "tie_word_embeddings": False}
# Qwen3.5's text config, its rotary in rope_parameters.
QWEN35 = {"hidden_size": 2560, "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 4,
          "head_dim": 256, "intermediate_size": 9216, "vocab_size": 248320, "rms_norm_eps": 1e-6,
          "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                              "mrope_section": [11, 11, 10], "mrope_interleaved": True},
          "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
          "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4}


def rotary():
    """A scaled rotary is refused whichever key names its kind (transformers reads `rope_type` and the older `type`)
    and wherever it is (rope_parameters, the older rope_scaling): the engine's rotary is unscaled."""
    check(canonical_dense_config(LLAMA)["rope_theta"] == 5e6, "MiniCPM5-1B's config: plain rotary, theta 5e6")
    for scaling in ({"rope_type": "default"}, {"type": "default"}, {"rope_type": "default", "factor": 1.0}):
        check(canonical_dense_config({**LLAMA, "rope_scaling": scaling})["rope_theta"] == 5e6,
              f"rope_scaling {scaling}: taken as plain")
    for kind in ("linear", "dynamic", "yarn", "llama3"):
        for key in ("rope_type", "type"):
            scaling = {key: kind, "factor": 4.0}
            check(refused(canonical_dense_config, {**LLAMA, "rope_scaling": scaling}, f"unsupported rope type {kind}"),
                  f"rope_scaling {scaling}: refused")
    check(refused(canonical_dense_config, {**LLAMA, "rope_scaling": {"factor": 2.0}}, "scaled rotary"),
          "a factor without a kind: refused")
    check(refused(canonical_dense_config, {**LLAMA, "rope_scaling": {"type": "default", "factor": 2.0}},
                  "scaled rotary"), "a factor of 2 called default: refused")
    both = {**LLAMA, "rope_parameters": {"rope_type": "default", "rope_theta": 5e6},
            "rope_scaling": {"type": "linear", "factor": 2.0}}
    check(refused(canonical_dense_config, both, "unsupported rope type linear"),
          "plain rope_parameters beside a scaled legacy rope_scaling: refused")
    check(canonical_target_config(QWEN35)["rot_dim"] == 64, "Qwen3.5's config: plain rotary on a quarter of the head")
    plain = {k: v for k, v in QWEN35["rope_parameters"].items() if k != "rope_type"}
    for key in ("rope_type", "type"):
        cfg = {**QWEN35, "rope_parameters": {**plain, key: "yarn", "factor": 4.0}}
        check(refused(canonical_target_config, cfg, "unsupported rope type yarn"),
              f"Qwen3.5 with {key} yarn: refused")


# A Gemma 4 text config, the global layers' heads as Google's configs give them; its own partial_rotary_factor null,
# none as transformers takes it.
GEMMA4_ROPE = {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
               "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1000000.0}}
GEMMA4 = {"model_type": "gemma4_text", "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 512,
          "intermediate_size": 96, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
          "global_head_dim": 64, "num_global_key_value_heads": 1, "attention_k_eq_v": True, "sliding_window": 8,
          "layer_types": ["sliding_attention", "full_attention"], "rms_norm_eps": 1e-6,
          "rope_parameters": GEMMA4_ROPE, "partial_rotary_factor": None}


def gemma4_rotary():
    """Gemma 4's global rotary as transformers turns it (Gemma4TextRotaryEmbedding, its proportional rotary): the
    share its rope_parameters give, else the config's own partial_rotary_factor, else the whole head; without
    rope_parameters Gemma4TextConfig's, a quarter.  A config transformers fails on (a kind or a theta missing) or
    turns another way (a global rotary without its rope_type turns the whole head whatever the share) is refused.
    models/gemma4/assistant.cpp reads an assistant's alike (drafter_dir_test)."""
    def with_global(**changes):
        full = {k: v for k, v in {**GEMMA4_ROPE["full_attention"], **changes}.items() if v is not None}
        return {**GEMMA4, "rope_parameters": {**GEMMA4_ROPE, "full_attention": full}}

    def turned(cfg):
        return canonical_gemma4_config(cfg)["rot_dim_full"]
    check(turned(GEMMA4) == 16, "Gemma 4's global heads of 64: a quarter turned, its share")
    check(turned(with_global(partial_rotary_factor=None)) == 64,
          "without partial_rotary_factor: the whole head (proportional rotary's 1.0), not a quarter")
    check(turned({**with_global(partial_rotary_factor=None), "partial_rotary_factor": 0.5}) == 32,
          "without it, the config's own share")
    c = canonical_gemma4_config({k: v for k, v in GEMMA4.items() if k != "rope_parameters"})
    check(c["rot_dim_full"] == 16 and c["rope_theta"] == 1e6 and c["rope_theta_swa"] == 1e4,
          f"without rope_parameters: Gemma4TextConfig's (a quarter, thetas 1e6 and 1e4): {c['rot_dim_full']}")
    for what, cfg in (("a global rotary without its rope_type", with_global(rope_type=None)),
                      ("a global rotary without its theta", with_global(rope_theta=None)),
                      ("a scaled global rotary", with_global(factor=2.0)),
                      ("a share of 0", with_global(partial_rotary_factor=0.0)),
                      ("a share that is no number", with_global(partial_rotary_factor="0.25")),
                      ("no sliding rotary", {**GEMMA4, "rope_parameters": {k: v for k, v in GEMMA4_ROPE.items()
                                                                           if k == "full_attention"}}),
                      ("empty rope_parameters", {**GEMMA4, "rope_parameters": {}})):
        check(refused(canonical_gemma4_config, cfg, "unsupported Gemma 4 rotary"), f"{what}: refused")


def tokenizer_json(path: str, special_s: bool, post_processor) -> str:
    """A small byte-level BPE with MiniCPM5's pre-tokenizer; <s> special or not, the post-processor given."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(Regex(r), behavior="isolated", invert=False) for r in (MINICPM5_NUMBERS, MINICPM5_SPLIT)]
        + [pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    trainer = trainers.BpeTrainer(vocab_size=300, special_tokens=["</s>"] + (["<s>"] if special_s else []),
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(["a small text, 123 4567 to train on"] * 4, trainer)
    if not special_s:
        tok.add_tokens(["<s>"])
    tj = json.loads(tok.to_str())
    tj["post_processor"] = post_processor(tok.token_to_id("<s>"), tok.token_to_id("</s>"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tj, f)
    return path


def template(single, ids):
    return {"type": "TemplateProcessing", "single": single, "pair": single,
            "special_tokens": {name: {"id": name, "ids": [i], "tokens": [name]} for name, i in ids.items()}}


def special(name):
    return {"SpecialToken": {"id": name, "type_id": 0}}


def text(name="A"):
    return {"Sequence": {"id": name, "type_id": 0}}


def post_processor(tmp: str):
    """The post-processor's tokens before a text become the header's prefix_ids; anything else is refused."""
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    accepted = {
        "none": (lambda s, e: None, lambda s, e: None),
        "ByteLevel (Qwen's)": (lambda s, e: byte_level, lambda s, e: None),
        "<s> $A (MiniCPM5's)": (lambda s, e: template([special("<s>"), text()], {"<s>": s}), lambda s, e: [s]),
        "ByteLevel, then <s> $A": (lambda s, e: {"type": "Sequence", "processors": [
            byte_level, template([special("<s>"), text()], {"<s>": s})]}, lambda s, e: [s]),
        "$A alone": (lambda s, e: template([text()], {}), lambda s, e: None),
    }
    for name, (make, want) in accepted.items():
        info, _ = export(tokenizer_json(os.path.join(tmp, "t.json"), True, make))
        s = json.load(open(os.path.join(tmp, "t.json"), encoding="utf-8"))["added_tokens"]
        ids = {a["content"]: a["id"] for a in s}
        check(info.get("prefix_ids") == want(ids["<s>"], ids["</s>"]), f"post-processor {name}: prefix_ids "
              f"{info.get('prefix_ids')}")
    refusals = {
        "a token after the text": lambda s, e: template([special("<s>"), text(), special("</s>")],
                                                        {"<s>": s, "</s>": e}),
        "the second text in the single form": lambda s, e: template([special("<s>"), text("B")], {"<s>": s}),
        "two templates": lambda s, e: {"type": "Sequence", "processors": [
            template([special("<s>"), text()], {"<s>": s}), template([special("<s>"), text()], {"<s>": s})]},
        "BERT's": lambda s, e: {"type": "BertProcessing", "sep": ["</s>", e], "cls": ["<s>", s]},
        "RoBERTa's": lambda s, e: {"type": "RobertaProcessing", "sep": ["</s>", e], "cls": ["<s>", s],
                                   "trim_offsets": True, "add_prefix_space": False},
    }
    for name, make in refusals.items():
        check(refused(export, tokenizer_json(os.path.join(tmp, "t.json"), True, make), "post_processor"),
              f"post-processor with {name}: refused")
    not_special = tokenizer_json(os.path.join(tmp, "t.json"), False,
                                 lambda s, e: template([special("<s>"), text()], {"<s>": s}))
    check(refused(export, not_special, "not all special"), "a prefix token that is not special: refused")


def metaspace(tmp: str):
    """Gemma 4's SentencePiece BPE (its spaces written U+2581, a character the vocabulary lacks as its bytes' <0xNN>
    tokens), as its tokenizer.json has it: the tables the engine reads (core/tokenizer's pipeline gemma4, the byte
    tokens' ids in the header), the marks of its replies read as text as its GGUF files have them, and what is refused
    rather than tokenized otherwise than tokenizers does.  Its tokens against tokenizers' own: ctest's
    flyx_gemma4_tok, on the tokenizer.json of tests/core/modelfile/gemma4_tokenizer.py."""
    specials, marks = ["<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>"], sorted(GEMMA4_TEXT_MARKS)
    vocab = {t: i for i, t in enumerate(specials + marks)}
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)
    for piece in ("▁", "a", "b", "é", "\n", "▁a", "ab", "▁ab", "\n\n"):
        vocab[piece] = len(vocab)
    merges = [["▁", "a"], ["a", "b"], ["▁a", "b"], ["\n", "\n"]]

    def tokenizer_json(edit=None) -> str:
        model = {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                 "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
                 "vocab": dict(vocab), "merges": [list(m) for m in merges]}
        tj = {"version": "1.0", "truncation": None, "padding": None,
              "added_tokens": [{"id": vocab[t], "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                                "normalized": False, "special": True} for t in specials + marks],
              "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
              "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious",
                                "invert": False},
              "post_processor": {"type": "TemplateProcessing", "single": [text()], "pair": [text(), text("B")],
                                 "special_tokens": {}},
              "decoder": {"type": "Sequence", "decoders": [
                  {"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"},
                  {"type": "Fuse"}]},
              "model": model}
        if edit:
            edit(tj)
        path = os.path.join(tmp, "tokenizer.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(tj, f, ensure_ascii=False)
        return path

    info, blobs = export(tokenizer_json())
    check(info.get("pretokenizer") == "gemma4" and info.get("normalizer") == "none" and not info.get("ignore_merges")
          and "prefix_ids" not in info and info.get("n_tokens") == len(vocab),
          f"Gemma 4's pipeline: gemma4, no NFC, no tokens before a text: {dict(info, byte_ids='...')}")
    check(info.get("byte_ids") == [vocab[f"<0x{b:02X}>"] for b in range(256)], "byte_ids: each byte's <0xNN> token")
    n = len(vocab)
    offsets = struct.unpack_from(f"<{n + 1}I", blobs["tokenizer.vocab"])
    data = blobs["tokenizer.vocab"][4 * (n + 1):]

    def bytes_of(token):
        return data[offsets[vocab[token]]:offsets[vocab[token] + 1]]
    check(all(bytes_of(f"<0x{b:02X}>") == bytes([b]) for b in range(256)), "a byte token's text: its byte")
    check(bytes_of("▁ab") == b" ab" and bytes_of("▁") == b" " and bytes_of("é") == "é".encode() and
          bytes_of("\n\n") == b"\n\n" and bytes_of("<|channel>") == b"<|channel>",
          "a piece's text with U+2581 a space again, an added token's its content")
    check(list(struct.unpack(f"<{3 * len(merges)}I", blobs["tokenizer.merges"])) ==
          [vocab[t] for a, b in merges for t in (a, b, a + b)], "the merges in rank order, (left, right, merged)")
    added = {a["content"]: a["special"] for a in json.loads(blobs["tokenizer.added"])}
    check(set(added) == set(specials + marks) and not any(added[m] for m in marks) and all(added[s] for s in specials),
          f"its replies' marks text, as its GGUF files have them; <bos>, <eos> and its turns special: {added}")

    def pop(key):
        return lambda tj: tj["model"]["vocab"].pop(key)

    def add(piece):
        return lambda tj: tj["model"]["vocab"].update({piece: n})
    refusals = {
        "the token of a byte missing": (pop("<0x41>"), "byte fallback without the token of byte 65"),
        "a piece with a space in it": (add("a b"), "with a space in it"),
        # the engine cuts a text at its newlines: a merge into such a piece would join what the cut keeps apart
        "a piece that mixes a newline with other text": (add("a\n"), "mixes a newline with other text"),
        "dropout": (lambda tj: tj["model"].update(dropout=0.1), "unsupported SentencePiece BPE"),
        "no byte fallback (no pipeline the engine runs)": (lambda tj: tj["model"].update(byte_fallback=False),
                                                           "unsupported normalizer"),
    }
    for what, (edit, because) in refusals.items():
        check(refused(export, tokenizer_json(edit), because), f"Gemma 4's pipeline with {what}: refused")

    def added_token(tj):  # matched whole where it stands, before the cut and the merges
        tj["model"]["vocab"]["<br>\n"] = n
        tj["added_tokens"].append({"id": n, "content": "<br>\n", "single_word": False, "lstrip": False,
                                   "rstrip": False, "normalized": False, "special": False})
    info, blobs = export(tokenizer_json(added_token))
    check(info["n_tokens"] == n + 1 and {"id": n, "content": "<br>\n", "special": False} in
          json.loads(blobs["tokenizer.added"]), "an added token that mixes a newline with other text: taken")


def save_safetensors(path: str, tensors: dict):
    """{name: (dtype "BF16" | "F32", array)} as a safetensors file (bf16: the array's uint16 bits)."""
    header, blobs, off = {}, [], 0
    for name, (dtype, a) in tensors.items():
        b = np.ascontiguousarray(a).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


# A Llama's canonical config, small: what a V-LoRA export must fit.
TINY = {"hidden": 8, "layers": 2, "n_heads": 2, "n_kv": 1, "head_dim": 4, "inter": 16, "vocab": 50}
def lora_export(d: str, meta_changes=None, drop=(), extra=None, retype=None, reshape=None):
    """An export_vlora.py directory for TINY (rank 2), changed as asked."""
    rng = np.random.default_rng(1)
    D, q, kv, inter, R = 8, 8, 4, 16, 2
    dims = {"q": (q, D), "k": (kv, D), "v": (kv, D), "o": (D, q), "gate": (inter, D), "up": (inter, D),
            "down": (D, inter)}
    bf = lambda *s: ("BF16", rng.integers(0, 1 << 15, size=s, dtype=np.uint16))  # noqa: E731
    t = {}
    for layer in range(2):
        for n, (o, i) in dims.items():
            t[f"L{layer}.{n}.lora_a"], t[f"L{layer}.{n}.lora_b"] = bf(R, i), bf(o, R)
    for name in drop:
        t.pop(name)
    t.update(extra or {})
    for name, dtype in (retype or {}).items():
        t[name] = (dtype, t[name][1].astype(np.float32))
    for name, shape in (reshape or {}).items():
        t[name] = bf(*shape)
    os.makedirs(d, exist_ok=True)
    save_safetensors(os.path.join(d, "vlora.safetensors"), t)
    meta = {"kind": "lora", "layers": 2, "rank": R, "scale": 1.0, "source": {"vlora": "v.pt", "sha256": "ab" * 32}}
    meta.update(meta_changes or {})
    with open(os.path.join(d, "vlora.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return d


def vlora_files(tmp: str):
    """A V-LoRA export becomes the target's target.L{l}.{attn,mlp}.<linear>.lora_{a,b} (as stored, bf16) and the
    header's lora section; what does not fit the model is refused; --lora on a Qwen3.5 checkpoint refused."""
    def take(d):
        w = Writer()
        return add_lora(w, d, TINY, log=lambda *_: None), w

    def refused_lora(d, because):
        try:
            take(d)
        except (ValueError, FileNotFoundError) as e:
            return because in str(e)
        return False

    head, w = take(lora_export(os.path.join(tmp, "lora_ok")))
    names = {e[1]: (e[3]["dtype"], e[3]["shape"]) for e in w.entries}
    check(len(names) == 2 * 14 and names["target.L0.attn.q.lora_a"] == ("bf16", [2, 8]) and
          names["target.L1.mlp.down.lora_b"] == ("bf16", [8, 2]) and
          names["target.L1.attn.o.lora_a"] == ("bf16", [2, 8]) and
          names["target.L0.mlp.down.lora_a"] == ("bf16", [2, 16]),
          f"a V-LoRA export: {len(names)} tensors, target.L{{l}}.{{attn,mlp}}.<linear>.lora_{{a,b}} in bf16")
    check(head == {"rank": 2, "scale": 1.0, "layers": 2, "source": {"vlora": "v.pt", "sha256": "ab" * 32}},
          f"the header's lora section: {head}")
    half, _ = take(lora_export(os.path.join(tmp, "lora_half"), {"scale": 0.5}))
    check(half["scale"] == 0.5, "the scale is vlora.json's")
    cases = [
        ("layers", {"meta_changes": {"layers": 3}}, "a V-LoRA for 3 layers"),
        ("rank in vlora.json", {"meta_changes": {"rank": 4}}, "rank 2 ([2, 8]), vlora.json says 4"),
        ("rank of one adapter", {"reshape": {"L1.v.lora_b": (4, 3)}}, "L1.v.lora_b: rank 3"),
        ("shape", {"reshape": {"L0.o.lora_a": (2, 16)}}, "L0.o.lora_a: shape [2, 16], the model needs [2, 8]"),
        ("missing", {"drop": ("L1.down.lora_b",)}, "missing V-LoRA tensors: ['L1.down.lora_b']"),
        ("unknown", {"extra": {"L0.gate.lora_c": ("BF16", np.zeros((2, 8), dtype=np.uint16))}},
         "unknown V-LoRA tensors"),
        ("dtype", {"retype": {"L0.q.lora_a": "F32"}}, "is f32, not bf16"),
        ("rank 0", {"meta_changes": {"rank": 0}}, "rank 0 (at least 1)"),
        ("scale 0", {"meta_changes": {"scale": 0.0}}, "a finite number other than 0"),
        ("scale not finite", {"meta_changes": {"scale": float("inf")}}, "a finite number other than 0"),
        ("kind", {"meta_changes": {"kind": "dflash2"}}, "not a V-LoRA export"),
    ]
    for name, change, because in cases:
        check(refused_lora(lora_export(os.path.join(tmp, "lora_" + name.replace(" ", "_")), **change), because),
              f"a V-LoRA export, {name}: refused")
    q35 = os.path.join(tmp, "qwen35")
    os.makedirs(q35, exist_ok=True)
    with open(os.path.join(q35, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**QWEN35, "model_type": "qwen3_5_text"}, f)
    check(refused(lambda d: convert(d, os.path.join(tmp, "x.flyx"), lora_dir=os.path.join(tmp, "lora_ok")), q35,
                  "only supported for Llama and Qwen3"), "--lora with a Qwen3.5 checkpoint: refused")


def file_format(tmp: str):
    """A file with parts a reader must not ignore (the header's requires: a V-LoRA's "lora") is format 2, which a
    reader of format 1 only refuses; one without them format 1.  The reader refuses requires in format 1, format 2
    without it, and requires that is not a list of names."""
    def written(meta, name):
        w = Writer()
        w.meta = meta
        w.add_tensor("x", "u8", [4], bytes(4))
        path = os.path.join(tmp, name)
        w.write(path)
        with open(path, "rb") as f:
            return path, struct.unpack("<I", f.read(12)[8:12])[0]

    plain, v1 = written({"arch": "llama", "lora": None}, "plain.flyx")
    lora, v2 = written({"arch": "llama", "lora": {"rank": 2}, "requires": ["lora"]}, "lora.flyx")
    r1, r2 = Reader(plain), Reader(lora)
    check(v1 == 1 and r1.version == 1 and r1.requires == [], f"a file requiring nothing: format {v1}")
    check(v2 == 2 and r2.version == 2 and r2.requires == ["lora"], f"a file requiring its adapters: format {v2}")
    for f in (r1, r2):
        f.mm.close()
        f.f.close()
    check(refused(lambda m: written(m, "bad.flyx"), {"arch": "llama", "requires": []}, "not a list of the parts"),
          "requires that names nothing: not written")

    def rewritten(version, header):  # a file of its own each: a refused one may stay mapped until collected
        hj = json.dumps(header).encode()
        path = os.path.join(tmp, f"rewritten{len(os.listdir(tmp))}.flyx")
        with open(path, "wb") as f:
            f.write(MAGIC + struct.pack("<IIQ", version, 0, len(hj)) + hj)
            f.write(bytes(4096 - 24 - len(hj)))
        return path

    def read_refused(path, because):
        try:
            r = Reader(path)
        except ValueError as e:
            return because in str(e)
        r.mm.close()
        r.f.close()
        return False

    base = {"arch": "llama", "tensors": {}, "blobs": {}}
    check(read_refused(rewritten(1, {**base, "requires": ["lora"]}), "format version 1 with 'requires'"),
          "format 1 with requires: refused")
    check(read_refused(rewritten(2, base), "format version 2 without 'requires'"), "format 2 without requires: refused")
    check(read_refused(rewritten(2, {**base, "requires": "lora"}), "not a list of the parts"),
          "format 2 with requires not a list: refused")
    check(read_refused(rewritten(3, {**base, "requires": ["lora"]}), "expected 1 or 2"), "format 3: refused")


def vlora_checkpoints():
    """export_vlora.py's checks on V-LoRA checkpoints (as loaded): whole layers of q, k, v, o, gate, up, down of one
    rank that fit one layer's linears, and no scale of their own."""
    D, q, kv, inter, R = 8, 8, 4, 16, 2
    dims = {"q": (q, D), "k": (kv, D), "v": (kv, D), "o": (D, q), "gate": (inter, D), "up": (inter, D),
            "down": (D, inter)}

    def ck(layers=2, rank=R, cfg=None, change=None):
        lora = [{"A": np.zeros((rank, dims[n][1])), "B": np.zeros((dims[n][0], rank))}
                for _ in range(layers) for n in dims]
        if change:
            change(lora)
        return {"lora": lora, "cfg": {"r": rank, **(cfg or {})}, "step": 20}

    check(export_vlora.check_vlora(ck()) == (2, 2), "a V-LoRA of 2 layers, rank 2")
    check(export_vlora.check_vlora(ck(3, 4)) == (3, 4), "a V-LoRA of 3 layers, rank 4")
    bad = [
        ("a partial layer", {"change": lambda lo: lo.pop()}, "7 a layer"),
        ("rank apart from its cfg", {"cfg": {"r": 3}}, "not of rank 3"),
        ("ranks apart", {"change": lambda lo: lo[3].update(A=np.zeros((3, q)), B=np.zeros((D, 3)))}, "not of rank 2"),
        ("an adapter of another input", {"change": lambda lo: lo[9].update(A=np.zeros((R, 7)))},
         "layer 1: adapters that do not fit"),
        ("o of another output", {"change": lambda lo: lo[3].update(B=np.zeros((9, R)))}, "layer 0: adapters"),
        ("down of another input", {"change": lambda lo: lo[6].update(A=np.zeros((R, 15)))}, "do not fit"),
        ("a third tensor", {"change": lambda lo: lo[0].update(C=np.zeros(2))}, "not A and B"),
        ("PEFT's lora_alpha", {"cfg": {"lora_alpha": 16}}, "names ['lora_alpha']"),
        ("an alpha", {"cfg": {"alpha": 2}}, "has no scale"),
    ]
    for what, kw, because in bad:
        check(refused(export_vlora.check_vlora, ck(**kw), because), f"a V-LoRA checkpoint with {what}: refused")
    check(refused(export_vlora.check_vlora, {"cfg": {"r": 2}}, "no adapters"), "a checkpoint without adapters: refused")


def drafter_as_published(tmp: str):
    """A block drafter converted alone: its config.json as it is and its tensors, of every shard, under their own names,
    as stored; only the copies of its target's embedding and head left out, for the architectures known to have
    them there (an EAGLE-4's lm_head is its own).  What the engine makes of it: drafter_dir, drafter_configs."""
    print("a drafter as published")
    copies = ("embed_tokens.weight", "model.embed_tokens.weight", "lm_head.weight", "verifier_lm_head.weight")
    kept = {"fc.weight": ("BF16", np.arange(8, dtype=np.uint16).reshape(2, 4)),
            "layers.0.norm": ("F32", np.array([1.5, -0.0], np.float32)),
            "empty": ("F32", np.zeros((0, 3, 4), np.float32))}
    for arch, own in (("DFlash2DraftModel", ()), ("DSpineDraftModel", ()), ("Qwen3DSparkModel", ()),
                      ("LlamaForCausalLMEagle4", copies[2:]), ("LaterDraftModel", copies)):
        d = os.path.join(tmp, arch)
        os.makedirs(d)
        config = {"architectures": [arch], "note": "\u00fcber", "rope_theta": 1e6, "nested": {"x": None, "y": [1, 2.5]}}
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f)
        save_safetensors(os.path.join(d, "model-00001-of-00002.safetensors"), kept)
        save_safetensors(os.path.join(d, "model-00002-of-00002.safetensors"),
                         {n: ("BF16", np.full((3, 2), i, np.uint16)) for i, n in enumerate(copies)})
        out = os.path.join(tmp, arch + ".flyx")
        convert_draft(d, out, log=lambda *_: None)
        with Reader(out) as r:
            h, part = r.header, r.drafter()
            check(r.requires == ["directory_config"] and part.header["directory_config"] == config
                  and h["kind"] == "drafter" and "draft" not in h and h["source"]["draft"] == arch,
                  f"{arch}: its config.json as it is, which a reader must not ignore")
            recs = part.header["tensors"]
            same = all((recs[n]["dtype"], recs[n]["shape"], bytes(part.raw(recs[n])))
                       == (t.lower(), list(a.shape), a.tobytes()) for n, (t, a) in kept.items())
            check(set(recs) == {*kept, *own} and same,
                  f"{arch}: its tensors as stored, but {len(copies) - len(own)} copies of its target's: "
                  f"{sorted(recs)}")
    bad = os.path.join(tmp, "nan")
    os.makedirs(bad)
    with open(os.path.join(bad, "config.json"), "w", encoding="utf-8") as f:
        f.write('{"architectures": ["DFlash2DraftModel"], "rope_theta": NaN}')
    save_safetensors(os.path.join(bad, "model.safetensors"), kept)
    out = os.path.join(tmp, "nan.flyx")
    check(refused(lambda o: convert_draft(bad, o, log=lambda *_: None), out, "JSON") and not os.path.exists(out),
          "a config.json with a NaN, which is no JSON: refused, no file left")


def main():
    rotary()
    gemma4_rotary()
    with tempfile.TemporaryDirectory() as tmp:
        post_processor(tmp)
    with tempfile.TemporaryDirectory() as tmp:
        metaspace(tmp)
    with tempfile.TemporaryDirectory() as tmp:
        vlora_files(tmp)
    with tempfile.TemporaryDirectory() as tmp:
        file_format(tmp)
    with tempfile.TemporaryDirectory() as tmp:
        drafter_as_published(tmp)
    vlora_checkpoints()
    sys.exit(finish("convert_test"))


if __name__ == "__main__":
    main()
