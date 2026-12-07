# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A small tokenizer of Gemma 4's kind (SentencePiece's BPE as Hugging Face's tokenizers runs it: every space written
U+2581, BPE over a segment's characters by merge rank, <0xNN> byte tokens for a character the vocabulary lacks), as
llama.cpp's converter writes Gemma 4's into a GGUF file (tokenizer.ggml.model "gemma4") and as python/convert writes
it from its tokenizer.json, and tokenizers' own ids.

    gemma4_tok.gguf   the vocabulary (special tokens, <eos> a normal one there as in some of Gemma 4's GGUF files,
                      those that name <turn|> the eos id as this one does (a file converted from Google's own
                      tokenizer_config.json names <eos> a control token and the eos id), the 256 byte tokens, a few
                      hundred pieces trained on the texts below, none mixing a newline with another character, as
                      Gemma 4's own) and its merges; add_bos_token, as Gemma 4's files have it (a raw prompt still
                      takes tokenizers' tokens, no <bos> first: the chat template writes it)
    hf_gemma4_tok/tokenizer.json
                      the same tokenizer as tokenizers saves it, the marks of its replies special added tokens there
                      as in Gemma 4's (text in the GGUF file, as llama.cpp writes them)
    gemma4_tok.flyx   python/convert's tables of that tokenizer.json (flyx_convert.tokenizer_export), nothing else
    gemma4_tok.json   tokenizer_test's cases: each text's ids from tokenizers, alone and as a raw prompt
"""
from __future__ import annotations

import json
from pathlib import Path

import gguf
import numpy as np

from fixture_common import ROOT, inputs_digest

CONVERT = ROOT / "python" / "convert"
SPECIALS = ["<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>"]
VISIBLE = ["<|tool_call>", "<tool_call|>", "<|channel>", "<channel|>"]  # text in the GGUF file (llama.cpp's USER_DEFINED)
CORPUS = [
    "the quick brown fox jumps over the lazy dog", "The rain in Spain stays mainly in the plain.",
    "def tokenize(text):\n    return [piece for piece in text.split()]\n", "numbers 0123456789 and 3.14159",
    "a sentence, with punctuation; and more!  Double  spaces too.", "naïve façade café über", "日本語 中文 한국어",
    "line one\nline two\n\nline four\n\n\n", "<html><body>hello</body></html>", "tokens tokens tokens tokenizer",
]
TEXTS = [
    "the quick brown fox", " leading space", "trailing space ", "  two  spaces  ", "\n", "\n\n\n\n", "a\nb\n\nc",
    "line one\r\nline two\r\n", "tab\tseparated", "naïve façade", "é decomposed, é composed",
    "日本語のテキスト", "emoji 😀 and \U00010348", "<|turn>user\nhi<turn|>", "<bos> written", "one<eos>two",
    "<|tool_call>call:f{}<tool_call|> <|channel>thought<channel|>", "▁ a metaspace", "\x00\x01 bytes",
    "the " * 70, "x" * 300,
]


def made_from() -> str:
    """What the files are made from (their stamp): this script, python/convert's tables and its file writer, and the
    packages that make them."""
    return inputs_digest(Path(__file__), ("tokenizers", "gguf", "numpy"),
                         files=[CONVERT / "flyx_convert" / m for m in ("tokenizer_export.py", "fileformat.py")])


def write(out: Path):
    stamp = out / "gemma4_tok.stamp"
    digest = made_from()  # before anything is made: an input edited meanwhile makes the files again next time
    tokenizer_json, flyx = out / "hf_gemma4_tok" / "tokenizer.json", out / "gemma4_tok.flyx"
    made = [out / "gemma4_tok.gguf", tokenizer_json, flyx, out / "gemma4_tok.json"]
    if stamp.exists() and stamp.read_text() == digest and all(p.exists() for p in made):
        return
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    from flyx_convert.fileformat import Writer
    from flyx_convert.tokenizer_export import export

    # Trained with newlines apart (Gemma 4's vocabulary mixes none with another character), then run as Gemma 4's
    # tokenizer.json runs: the spaces replaced, no split (its Split on " " finds none left), byte fallback.
    trainer_tok = Tokenizer(models.BPE())
    trainer_tok.normalizer = normalizers.Replace(" ", "▁")
    trainer_tok.pre_tokenizer = pre_tokenizers.Split(Regex("\n+"), "isolated")
    trainer_tok.train_from_iterator(CORPUS * 4, trainers.BpeTrainer(vocab_size=420, show_progress=False))
    learned = json.loads(trainer_tok.to_str())["model"]
    vocab = {t: i for i, t in enumerate(SPECIALS + VISIBLE)}
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)
    for piece, _ in sorted(learned["vocab"].items(), key=lambda kv: kv[1]):
        if piece not in vocab:
            vocab[piece] = len(vocab)
    merges = [tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in learned["merges"]]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=True, fuse_unk=True, unk_token="<unk>"))
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.pre_tokenizer = pre_tokenizers.Split(" ", "merged_with_previous")
    tok.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIALS + VISIBLE])

    tokens = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    types = [3] * len(SPECIALS) + [4] * len(VISIBLE) + [6] * 256 + [1] * (len(tokens) - len(SPECIALS) - len(VISIBLE)
                                                                         - 256)
    # <eos>: a normal token in some of Gemma 4's GGUF files, which name <turn|> the eos id as below (special in its
    # tokenizer.json; a file converted from Google's own tokenizer_config.json names it a control token and the eos id)
    types[vocab["<eos>"]] = 1
    w = gguf.GGUFWriter(str(out / "gemma4_tok.gguf"), "gemma4")
    w.add_name("gemma4-tokenizer")
    w.add_string("tokenizer.ggml.model", "gemma4")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.scores", [-1000.0] * len(tokens))
    w.add_array("tokenizer.ggml.token_type", types)
    w.add_array("tokenizer.ggml.merges", [f"{a} {b}" for a, b in merges])
    w.add_uint32("tokenizer.ggml.bos_token_id", vocab["<bos>"])
    w.add_uint32("tokenizer.ggml.eos_token_id", vocab["<turn|>"])
    w.add_uint32("tokenizer.ggml.unknown_token_id", vocab["<unk>"])
    w.add_uint32("tokenizer.ggml.padding_token_id", vocab["<pad>"])
    w.add_bool("tokenizer.ggml.add_bos_token", True)
    w.add_bool("tokenizer.ggml.add_space_prefix", False)
    w.add_tensor("token_embd.weight", np.zeros((len(tokens), 4), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    tokenizer_json.parent.mkdir(exist_ok=True)
    tok.save(str(tokenizer_json))
    info, blobs = export(str(tokenizer_json))
    f = Writer()
    for name, data in blobs.items():
        f.add_blob(name, data)
    f.meta = {"tokenizer": info}
    f.write(str(flyx))

    cases = []
    for text in TEXTS:
        ids = tok.encode(text, add_special_tokens=False).ids
        cases.append({"text": text, "ids": ids, "prompt_ids": tok.encode(text).ids})
    (out / "gemma4_tok.json").write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    stamp.write_text(digest)
