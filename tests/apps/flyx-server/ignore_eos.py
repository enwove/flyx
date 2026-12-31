# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
""""ignore_eos" on chat, messages, responses and raw completions (including token ID streams): true
runs every reply, whole or streamed, to its max_tokens; a value that is no boolean is refused with HTTP 400 naming the
field, by count_tokens too.  (The tiny model's greedy replies do not end on their own before a few hundred tokens, so
the end-of-sequence itself is core's to test: GenerateRequest::ignore_eos; http_util_test checks the field reaches it.)"""
import json
from pathlib import Path
import subprocess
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


def check_completion_ids(client, url):
    path = "/v1/completions"
    prompt = [7, 10, 11, 19] * 12
    base = dict(model=MODEL, prompt=prompt, max_tokens=LIMIT, temperature=0, ignore_eos=True,
                presence_penalty=0, frequency_penalty=0)
    status, whole = client.post(path, base)
    assert status == 200 and "token_ids" not in whole["choices"][0], whole
    body = dict(base, stream=True, return_token_ids=True, prefix_reuse=False, stream_options={"include_usage": True})
    replies = []
    for _ in range(2):
        # The same warm server has the entire prompt cached. Neither request may reuse it or add a BOS.
        frames = [event for _, event in client.stream(path, body)]
        assert frames[-1] == "[DONE]", frames
        usage = frames[-2]["usage"]
        assert usage["prompt_tokens"] == len(prompt) and usage["prompt_tokens_details"]["cached_tokens"] == 0, usage
        choices = [event["choices"][0] for event in frames[:-2]]
        assert len(choices[0]["token_ids"]) == 1, choices[0]  # first token from prefill, even with no text yet
        assert choices[-1]["finish_reason"] == "length" and choices[-1]["token_ids"] == [], choices[-1]
        assert "".join(c["text"] for c in choices) == whole["choices"][0]["text"]
        ids = [token for c in choices for token in c["token_ids"]]
        assert len(ids) == usage["completion_tokens"] == LIMIT and all(type(t) is int and t >= 0 for t in ids)
        assert all(c["logprobs"] is None for c in choices)
        replies.append(ids)
    assert replies[0] == replies[1]
    # Exercise the CLI against the same live server, including repeated requests on a warm slot.
    with tempfile.TemporaryDirectory() as folder:
        prompts = Path(folder) / "ids.jsonl"
        prompts.write_text(json.dumps({"ids": prompt}) + "\n", encoding="utf-8")
        report = json.loads(subprocess.check_output(
            [exe, "bench", "--url", url, "--prompts", prompts, "-n", str(LIMIT),
             "--warmup", "1", "--repeat", "2", "--json"], timeout=60))
        assert len(report["requests"]) == 2
        for row in report["requests"]:
            assert row["ids"] == replies[0] and row["cached_tokens"] == 0, row
            assert row["ttft_ms"] < row["last_token_ms"] <= row["e2e_ms"], row
    for bad in ([], [[7]], [False], [-1], [1.5], ["7"], [2**31 - 1], [2**64 - 1]):
        status, err = client.post(path, dict(base, prompt=bad))
        assert status == 400 and "prompt" in err["error"]["message"], (bad, status, err)
    for bad in ({"prefix_reuse": 0}, {"return_token_ids": "true"}, {"return_token_ids": True}):
        status, err = client.post(path, dict(base, **bad))
        assert status == 400 and next(iter(bad)) in err["error"]["message"], (bad, status, err)
    print("ok completions streams raw token IDs without prefix reuse", flush=True)


def check(url):
    client = Client(url, None)
    check_completion_ids(client, url)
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
