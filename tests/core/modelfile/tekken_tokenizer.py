# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A small tokenizer of Mistral's Tekken kind (tiktoken's byte-level BPE: a piece's whole bytes looked up first, then
the pair of neighbours whose token ranks lowest merged, the leftmost of equals; a token's id is its rank after the
special tokens), as llama.cpp's converter writes one into a GGUF file (tokenizer.ggml.model gpt2, pre tekken-num3,
merges made from the ranks), and tiktoken's own ids for it.

    tekken_tok.gguf   the vocabulary: 40 special tokens (control tokens, those Mistral names at their Tekken ids: <unk>,
                      <s>, </s>, [INST], ..., [ARGS], [THINK], [/THINK], [MODEL_SETTINGS]), the 256 bytes, a few
                      hundred pieces trained here on the texts below, and a few made up whose halves the merges reach
                      in other ways, or not at all (the whole piece's lookup alone finds one); every split of a token
                      into two tokens is a merge, ordered by the token's rank, then by the halves' ranks; <s> the bos
                      id, </s> the eos id, add_bos_token (a raw prompt begins with <s>)
    tekken_tok.json   tokenizer_test's cases: each text's ids from tiktoken over the same ranks and split, a special
                      token's id where the text names one (flyx reads a raw prompt's special tokens everywhere), alone
                      and after <s> as a raw prompt
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import gguf
import numpy as np

from fixture_common import byte_tokens, inputs_digest

# Tekken's special tokens Mistral names, at their ids (its others, up to 1000, are <SPECIAL_n>); make_nemochonk.py's
# vocabulary takes SPECIALS too
NAMED = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]",
         7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]",
         13: "[IMG_END]", 14: "[PREFIX]", 15: "[MIDDLE]", 16: "[SUFFIX]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]",
         19: "[TOOL_CONTENT]", 32: "[ARGS]", 33: "[CALL_ID]", 34: "[THINK]", 35: "[/THINK]", 36: "[MODEL_SETTINGS]",
         37: "[/MODEL_SETTINGS]"}
SPECIALS = [NAMED.get(i, f"<SPECIAL_{i}>") for i in range(40)]
BOS, EOS, UNK, PAD = 1, 2, 0, 11

# The tekken-num3 split: o200k's letter runs without its contractions, a run of numbers in threes from its right end
# (Mistral's pattern lists \p{N}{1,2} after the numbers too, which no number reaches), o200k's punctuation and spaces.
UPPER, LOWER, LEAD = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]", r"[^\r\n\p{L}\p{N}]?"
SPLIT = "|".join([
    LEAD + UPPER + "*" + LOWER + "+",
    LEAD + UPPER + "+" + LOWER + "*",
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"\s*[\r\n]+",
    r"\s+(?!\S)",
    r"\s+",
])
CORPUS = [
    "the quick brown fox jumps over the lazy dog", "The rain in Spain stays mainly in the plain.",
    "def tokenize(text):\n    return [piece for piece in text.split()]\n", "numbers 0123456789, 2024-12-19 and 3.14159",
    "It's what they'd said: we're sure you'll see I'M right.", "a sentence, with punctuation; and more!  Double  spaces.",
    "naïve façade café über École", "日本語 中文 한국어 привет мир", "line one\nline two\r\n\nline four\n\n\n",
    "<html><body>hello</body></html> path/to/file.txt", "tokens tokens tokens tokenizer 1,000,000",
]
# Pieces no training made, which the merges reach in other ways or not at all, so that only the whole piece's lookup
# finds them: "zqxj" has no split into two tokens; "qvkw" is q + vkw, but its bytes merge q v first, and nothing
# merges with qv or after it (neither qvk nor kw is a token).
MADE_UP = [b"zqxj", b"qv", b"vk", b"vkw", b"qvkw"]
TEXTS = [
    "the quick brown fox", "The Quick BROWN fox's tail", "it's, don't, I'LL, we've, She'd", "HTTPServer HelloWorld",
    "1", "12", "123", "1234", "12345", "123456", "1234567", "3.14159 and 1,000,000", "on 2024-12-19 at 10:30",
    "٠١٢٣٤ ¹²³⁴ ⅠⅡⅢⅣ 12٣٤5", "écoleÉCOLE naïve façade", "приветМИР αβγΑΒΓ", "日本語のテキスト 中文", "emoji 😀 and \U00010348",
    "  two  spaces  ", "\n", "a\r\n\r\nb", "path/to/x\n/", "tab\tseparated\t", "e\u0301 decomposed, \u00e9 composed",
    "[INST]hello[/INST]", "<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT]", '[THINK]hmm[/THINK]ok[TOOL_CALLS]f[ARGS]{"a": 1}',
    "zqxj zqxjz qvkw qvkwx", "the " * 70, "x" * 300, "9" * 100,
]


def made_from() -> str:
    """What the files are made from (their stamp): this script, the GPT-2 byte tokens it writes, and the packages that
    make them."""
    return inputs_digest(Path(__file__), ("tiktoken", "regex", "gguf", "numpy"),
                         files=[Path(__file__).with_name("fixture_common.py")])


def trained_ranks(merges: int) -> dict[bytes, int]:
    """Byte-level BPE trained on the corpus' pieces: the 256 bytes, then at each step the pair of neighbours most
    frequent over the pieces (the first of equals in the pieces' order) merged everywhere, its token the next rank."""
    import regex

    words = Counter(piece.encode() for text in CORPUS for piece in regex.findall(SPLIT, text))
    parts = {w: [bytes([b]) for b in w] for w in words}
    ranks = {bytes([b]): b for b in range(256)}
    for _ in range(merges):
        pairs = Counter()
        for w, n in words.items():
            p = parts[w]
            for pair in zip(p, p[1:]):
                pairs[pair] += n
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        token = best[0] + best[1]
        ranks.setdefault(token, len(ranks))
        for w, p in parts.items():
            merged, i = [], 0
            while i < len(p):
                if i + 1 < len(p) and (p[i], p[i + 1]) == best:
                    merged.append(token)
                    i += 2
                else:
                    merged.append(p[i])
                    i += 1
            parts[w] = merged
    return ranks


def write(out: Path):
    stamp = out / "tekken_tok.stamp"
    digest = made_from()  # before anything is made: an input edited meanwhile makes the files again next time
    made = [out / "tekken_tok.gguf", out / "tekken_tok.json"]
    if stamp.exists() and stamp.read_text() == digest and all(p.exists() for p in made):
        return
    import tiktoken

    ranks = trained_ranks(300)
    for piece in MADE_UP:
        assert piece not in ranks, piece
        ranks[piece] = len(ranks)
    by_rank = sorted(ranks, key=ranks.get)
    alphabet = byte_tokens()

    def text(token: bytes) -> str:
        return "".join(alphabet[b] for b in token)

    merges = []
    for token in by_rank:
        halves = [(token[:i], token[i:]) for i in range(1, len(token)) if token[:i] in ranks and token[i:] in ranks]
        for a, b in sorted(halves, key=lambda ab: (ranks[ab[0]], ranks[ab[1]])):
            merges.append(f"{text(a)} {text(b)}")
    tokens = SPECIALS + [text(t) for t in by_rank]
    w = gguf.GGUFWriter(str(out / "tekken_tok.gguf"), "nemochonk")
    w.add_name("tekken-tokenizer")
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "tekken-num3")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", [3] * len(SPECIALS) + [1] * len(by_rank))
    w.add_array("tokenizer.ggml.merges", merges)
    w.add_uint32("tokenizer.ggml.bos_token_id", BOS)
    w.add_uint32("tokenizer.ggml.eos_token_id", EOS)
    w.add_uint32("tokenizer.ggml.unknown_token_id", UNK)
    w.add_uint32("tokenizer.ggml.padding_token_id", PAD)
    w.add_bool("tokenizer.ggml.add_bos_token", True)
    w.add_bool("tokenizer.ggml.add_eos_token", False)
    w.add_tensor("token_embd.weight", np.zeros((len(tokens), 4), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    enc = tiktoken.Encoding("tekken_tok", pat_str=SPLIT, mergeable_ranks=ranks, special_tokens={})

    def ids(s: str) -> list[int]:
        """tiktoken's ids (ranks after the special tokens) for the text between special tokens, read leftmost first,
        the longest of those that begin at one place."""
        out_ids, at = [], 0
        while True:
            found = [(s.find(t, at), -len(t), i) for i, t in enumerate(SPECIALS) if s.find(t, at) >= 0]
            end = min(found)[0] if found else len(s)
            out_ids += [len(SPECIALS) + r for r in enc.encode_ordinary(s[at:end])]
            if not found:
                return out_ids
            _, minus_len, special = min(found)
            out_ids.append(special)
            at = end - minus_len

    cases = [{"text": s, "ids": ids(s), "prompt_ids": [BOS] + ids(s)} for s in TEXTS]
    (out / "tekken_tok.json").write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    stamp.write_text(digest)
