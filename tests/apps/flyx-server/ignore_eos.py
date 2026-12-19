# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
""""ignore_eos" on /v1/messages and /v1/chat/completions (bench/replay/trace_replay.py's fixed-length replies): true
runs every reply, whole or streamed, to its max_tokens; a value that is no boolean is refused with HTTP 400 naming the
field, by count_tokens too.  (The tiny model's greedy replies do not end on their own before a few hundred tokens, so
the end-of-sequence itself is core's to test: GenerateRequest::ignore_eos; http_util_test checks the field reaches it.)"""
from pathlib import Path
import sys
import tempfile

from local_server import Client, serve, server_env

MODEL = "test model"
LIMIT = 24
PROMPTS = ["Say hi.", "Hello", "1"]


def messages(content, **extra):
    return dict({"model": MODEL, "messages": [{"role": "user", "content": content}],
                 "thinking": {"type": "disabled"}, "temperature": 0, "max_tokens": LIMIT}, **extra)


def chat(content, **extra):
    return dict({"model": MODEL, "messages": [{"role": "user", "content": content}],
                 "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": LIMIT}, **extra)


def responses(content, **extra):
    return dict({"model": MODEL, "input": content, "reasoning": {"effort": "none"},
                 "temperature": 0, "max_output_tokens": LIMIT}, **extra)


def streamed_messages(client, body):
    text, usage, stop = "", {}, None
    for name, data in client.stream("/v1/messages", dict(body, stream=True)):
        assert name != "http_error", data
        if data["type"] == "content_block_delta" and data["delta"]["type"] == "text_delta":
            text += data["delta"]["text"]
        elif data["type"] == "message_delta":
            usage, stop = data["usage"], data["delta"]["stop_reason"]
    return text, usage, stop


def streamed_responses(client, body):
    text, done = "", None
    for name, data in client.stream("/v1/responses", dict(body, stream=True)):
        assert name != "http_error", data
        if data["type"] == "response.output_text.delta":
            text += data["delta"]
        elif data["type"] in ("response.completed", "response.incomplete"):
            done = data["response"]
    return text, done


def check(url):
    client = Client(url, None)
    for path, body in (("/v1/messages", messages("hi")), ("/v1/chat/completions", chat("hi")),
                       ("/v1/responses", responses("hi")), ("/v1/messages/count_tokens", messages("hi"))):
        for bad in ("true", 1, [], {}):
            status, err = client.post(path, dict(body, ignore_eos=bad))
            text = str(err)
            assert status == 400 and "ignore_eos must be a boolean" in text, (path, bad, status, err)
        if path.endswith("count_tokens"):
            status, counted = client.post(path, dict(body, ignore_eos=True))
            assert status == 200 and counted["input_tokens"] > 0, counted
    print("ok refused a non-boolean ignore_eos", flush=True)

    for content in PROMPTS:
        status, r = client.post("/v1/messages", messages(content, ignore_eos=True))
        assert status == 200 and r["stop_reason"] == "max_tokens" and r["usage"]["output_tokens"] == LIMIT, r
        text, usage, stop = streamed_messages(client, messages(content, ignore_eos=True))
        assert stop == "max_tokens" and usage["output_tokens"] == LIMIT, (usage, stop)
        assert text == "".join(b.get("text", "") for b in r["content"]), "streamed and whole replies agree"
        status, r = client.post("/v1/chat/completions", chat(content, ignore_eos=True))
        choice = r["choices"][0]
        assert status == 200 and choice["finish_reason"] == "length", r
        assert r["usage"]["completion_tokens"] == LIMIT, r
        status, r = client.post("/v1/responses", responses(content, ignore_eos=True))
        assert status == 200 and r["status"] == "incomplete" and \
            r["incomplete_details"] == {"reason": "max_output_tokens"} and \
            r["usage"]["output_tokens"] == LIMIT, r
        r_text, r_done = streamed_responses(client, responses(content, ignore_eos=True))
        assert r_done and r_done["status"] == "incomplete" and r_done["usage"]["output_tokens"] == LIMIT, r_done
        want_text = "".join(p.get("text", "") for item in r["output"] if item["type"] == "message"
                            for p in item.get("content", []))
        assert r_text == want_text, "streamed and whole responses replies agree"
    print("ok ignore_eos runs every reply to max_tokens", flush=True)


if __name__ == "__main__":
    exe, asset = (Path(arg).resolve() for arg in sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        env = server_env(tmp, exe)
        serve(exe, tmp, env, [asset], check, ctx=4096, options=["--name", MODEL, "--sessions", "1", "--no-spec"])
