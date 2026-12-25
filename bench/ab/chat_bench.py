# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""One OpenAI-compatible chat server (flyx serve, llama-server, SGLang, vLLM) timed as a chat client sees it: one
request at a time, streamed, greedy, the same body for every engine.

    python -I bench/ab/chat_bench.py URL decode PROMPTS.jsonl --limit L --tokens N [--texts OUT.jsonl] [COMMON]
    python -I bench/ab/chat_bench.py URL prefill FILE [--head BYTES | --parts K] [--label NAME] [COMMON]
    python -I bench/ab/chat_bench.py URL turns PROMPTS.jsonl --limit L --tokens N [--texts OUT.jsonl] [COMMON]

COMMON: [--model M] [--reasoning-effort E].

decode: each of the set's first L questions (`{"question"}` lines) as one user message, N tokens, `ignore_eos`.
Decode tok/s = (completion tokens - 1) / (last streamed chunk - first), summed over the prompts, and its median over
them; TTFT = first chunk - request, its median over the prompts.  prefill: FILE (or its first BYTES bytes, or K copies
of it each headed "Part i of the record.") as one user message: after a warm-up, three requests of 1 token without
streaming, timed end to end (the best is the prefill rate, the token included), then three streamed requests of 8
tokens (the best time to the first chunk).  Each request starts with its own first line, so no engine can reuse a
cached prefix of an earlier one.  turns: each question, then two short follow-ups in the same conversation (N tokens a
turn); the follow-ups' TTFT.

Every request asks for greedy decoding (temperature 0, top_k 1, seed 1).  --reasoning-effort E sends
`reasoning_effort` E as the OpenAI field and as a chat-template argument (a server ignores what it does not know):
`low` is the least thinking NemoChonk's template has.  decode and prefill send `cache_prompt` false; turns leave it at
the server's default, so that a follow-up can reuse its conversation on every engine.  Every line prints
prompt_tokens, so two engines' templates can be compared.  The requests are bench/replay/http_api.py's (FLYX_KEY: a
bearer token), a stream read to its [DONE] and refused where it ends without a finish reason.  Standard library only.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replay"))
from http_api import api_request, chat_events  # noqa: E402

FOLLOW_UPS = ["Thanks. Say that again in one short sentence.", "And now in five words."]


def body(a, messages, max_tokens, stream, cache_prompt):
    b = {"model": a.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_k": 1,
         "ignore_eos": True, "seed": 1}
    if a.reasoning_effort:
        b.update(reasoning_effort=a.reasoning_effort, chat_template_kwargs={"reasoning_effort": a.reasoning_effort})
    if stream:
        b.update(stream=True, stream_options={"include_usage": True})
    if cache_prompt is not None:
        b["cache_prompt"] = cache_prompt
    return b


def post(a, b):
    return urllib.request.urlopen(api_request(a.url, "/v1/chat/completions", b), timeout=3600)


def usage_of(usage):
    if not usage:
        raise RuntimeError("the server gave no usage: its token counts are what every rate is computed from")
    return usage


def streamed(a, messages, max_tokens, cache_prompt=False):
    """(completion tokens, prompt tokens, time to the first chunk, first to last chunk, text) of one request."""
    t0 = time.perf_counter()
    first = last = usage = None
    text = []
    with post(a, body(a, messages, max_tokens, True, cache_prompt)) as r:
        for ev in chat_events(r):
            if ev.get("usage"):
                usage = ev["usage"]
            for c in ev.get("choices") or []:
                d = c.get("delta") or {}
                piece = d.get("content") or d.get("reasoning_content") or d.get("reasoning")
                if piece:
                    now = time.perf_counter()
                    first = now if first is None else first
                    last = now
                    text.append(piece)
    usage = usage_of(usage)
    toks, ptoks = usage["completion_tokens"], usage["prompt_tokens"]
    return toks, ptoks, (first - t0) if first else 0.0, (last - first) if first else 0.0, "".join(text)


def whole(a, messages, max_tokens):
    """One request without streaming, timed end to end: (seconds, prompt tokens)."""
    t0 = time.perf_counter()
    with post(a, body(a, messages, max_tokens, False, False)) as r:
        out = json.load(r)
    return time.perf_counter() - t0, usage_of(out.get("usage"))["prompt_tokens"]


def texts_file(path):
    """Where every reply's text goes, a JSON line each (nowhere without a path)."""
    return open(path, "w", encoding="utf-8") if path else contextlib.nullcontext()


def questions(path, limit):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["question"] for line in f if line.strip()][:limit]


def decode(a):
    streamed(a, [{"role": "user", "content": "hi"}], 8)
    with texts_file(a.texts) as texts:
        tok = sec = 0.0
        rates, ttfts = [], []
        qs = questions(a.prompts, a.limit)
        for i, q in enumerate(qs):
            t, p, ttft, dec, text = streamed(a, [{"role": "user", "content": q}], a.tokens)
            rate = (t - 1) / dec if dec else 0.0
            rates.append(rate)
            ttfts.append(ttft * 1000)
            print(f"[{i}] prompt_tokens {p}, {t} tok, ttft {ttft * 1000:.0f} ms, decode {dec:.2f} s = "
                  f"{rate:.1f} tok/s | {text[:60]!r}", flush=True)
            tok += t - 1
            sec += dec
            if texts:
                texts.write(json.dumps({"i": i, "prompt_tokens": p, "tokens": t, "text": text}) + "\n")
    print(f"decode: {tok / sec:.1f} tok/s (p50 {statistics.median(rates):.1f}, {len(qs)} prompts, {a.tokens} tokens); "
          f"ttft p50 {statistics.median(ttfts):.0f} ms")


def prefill(a):
    with open(a.file, encoding="utf-8", newline="") as f:
        msg = f.read()
    if a.head:
        msg = msg.encode("utf-8")[:a.head].decode("utf-8", "ignore")
    if a.parts:
        msg = "\n\n".join(f"Part {i} of the record.\n\n{msg}" for i in range(1, a.parts + 1))
    name = a.label or os.path.basename(a.file)
    whole(a, [{"role": "user", "content": "hi"}], 2)
    best = None
    for i in range(3):
        sec, p = whole(a, [{"role": "user", "content": f"Run {i} of {name}.\n{msg}"}], 1)
        print(f"prefill run {i}: prompt_tokens {p}, {sec * 1000:.0f} ms = {p / sec:.0f} tok/s", flush=True)
        best = sec if best is None else min(best, sec)
    sbest = None
    for i in range(3):
        _, _, ttft, _, _ = streamed(a, [{"role": "user", "content": f"Stream run {i} of {name}.\n{msg}"}], 8)
        print(f"prefill stream run {i}: ttft {ttft * 1000:.0f} ms", flush=True)
        sbest = ttft if sbest is None else min(sbest, ttft)
    print(f"prefill: prompt_tokens {p}, best {best * 1000:.0f} ms = {p / best:.0f} tok/s (1 output token included); "
          f"streamed ttft best {sbest * 1000:.0f} ms")


def turns(a):
    streamed(a, [{"role": "user", "content": "hi"}], 8, cache_prompt=None)
    with texts_file(a.texts) as texts:
        later = []
        for i, q in enumerate(questions(a.prompts, a.limit)):
            msgs = [{"role": "user", "content": q}]
            for turn in range(len(FOLLOW_UPS) + 1):
                t, p, ttft, _, text = streamed(a, msgs, a.tokens, cache_prompt=None)
                print(f"[{i}.{turn}] prompt_tokens {p}, {t} tok, ttft {ttft * 1000:.0f} ms | {text[:50]!r}", flush=True)
                if turn > 0:
                    later.append(ttft * 1000)
                if texts:
                    line = {"i": i, "turn": turn, "prompt_tokens": p, "tokens": t, "text": text}
                    texts.write(json.dumps(line) + "\n")
                if turn < len(FOLLOW_UPS):
                    msgs = msgs + [{"role": "assistant", "content": text},
                                   {"role": "user", "content": FOLLOW_UPS[turn]}]
    print(f"ttft turns 2-3: mean {statistics.mean(later):.0f} ms, p50 {statistics.median(later):.0f} ms, "
          f"min {min(later):.0f}, max {max(later):.0f} ({len(later)} turns)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("url", help="the server, e.g. http://127.0.0.1:8080")
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("decode", "turns"):
        p = sub.add_parser(mode)
        p.add_argument("prompts", help='a set of {"question"} lines, e.g. bench/prompts/chat_short.jsonl')
        p.add_argument("--limit", type=int, required=True, help="the set's first L questions")
        p.add_argument("--tokens", type=int, required=True, help="tokens a reply (a turn)")
        p.add_argument("--texts", help="every reply's text, a JSON line each")
    p = sub.add_parser("prefill")
    p.add_argument("file", help="the prompt, e.g. bench/prompts/prompt_6k.txt")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--head", type=int, help="only the file's first BYTES bytes")
    g.add_argument("--parts", type=int, help="K copies of the file, each headed 'Part i of the record.'")
    p.add_argument("--label", help="the name each request's first line gives the prompt (default: the file's)")
    for p in sub.choices.values():
        p.add_argument("--model", default="default", help="the model name to send (a server of one model ignores it)")
        p.add_argument("--reasoning-effort", help="reasoning_effort to send, as the OpenAI field and as a "
                       "chat-template argument (low: NemoChonk's least thinking); unset, none is sent")
    a = ap.parse_args()
    a.url = a.url.rstrip("/")
    {"decode": decode, "prefill": prefill, "turns": turns}[a.mode](a)


if __name__ == "__main__":
    main()
