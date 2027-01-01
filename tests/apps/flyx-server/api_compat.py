# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""OpenAI/Anthropic/Responses API compatibility: GET /v1/models/:id, reasoning_effort, output_config.effort, validation;
a request's own "workload" and "first_output_weight" beside the server's --workload and --first-output-weight."""
import os
from pathlib import Path
import re
import sys
import tempfile

from chat_template_kwargs import check_template_kwargs
from local_server import Client, wait_load
from remembered_model import serve

MODEL_NAME = "org/test-model"

# Deterministic marker lengths make enable_thinking and reasoning_effort directly observable via prompt_tokens.
TEMPLATE = (
    "{% if enable_thinking %}{{ 'think ' * 16 }}{% endif %}"
    "{% if reasoning_effort is defined %}"
    "{% if reasoning_effort == 'high' %}{{ 'hi ' * 32 }}"
    "{% elif reasoning_effort == 'xhigh' %}{{ 'xh ' * 48 }}"
    "{% elif reasoning_effort == 'low' %}{{ 'lo ' * 8 }}"
    "{% elif reasoning_effort == 'max' %}{{ 'mx ' * 64 }}"
    "{% elif reasoning_effort == 'none' %}{{ 'no ' * 4 }}"
    "{% endif %}"
    "{% endif %}"
    "{% for m in messages %}{{ m.content }}|{% endfor %}"
)


def check_compat(url):
    cl = Client(url, None)

    # 1. GET /v1/models and GET /v1/models/:id (including slash and percent-encoded slash)
    st, listed = cl.get("/v1/models")
    assert st == 200 and len(listed["data"]) == 1 and listed["data"][0]["id"] == MODEL_NAME, (st, listed)
    expected_ctx = listed["data"][0]["max_model_len"]

    for path in (f"/v1/models/{MODEL_NAME}", "/v1/models/org%2Ftest-model"):
        st, m = cl.get(path)
        assert st == 200 and m["id"] == MODEL_NAME and m["object"] == "model" and m["owned_by"] == "flyx", (path, st, m)
        assert m["max_model_len"] == expected_ctx, (path, m)

    st, err = cl.get("/v1/models/does-not-exist")
    assert st == 404 and err["error"]["code"] == "model_not_found" and err["error"]["type"] == "invalid_request_error", (st, err)

    # The version the build is of, for a bug report to name (`flyx --version` prints the same).
    st, t = cl.get("/v1/telemetry?recent=0")
    assert st == 200 and re.fullmatch(r"\d+\.\d+\.\d+(?:\+[0-9a-f]+(?:-dirty)?)?", t["server"]["version"]), (
        st, t.get("server"))
    assert t.get("health") == {"status": "ok", "error": None}, (st, t.get("health"))
    # The machine's disk counters (null where the system gives none); the GPU link's traffic only when asked for
    # (?pcie=1: a thread samples it while someone reads it), null without a device's figures or before its first sample.
    for k in ("disk_read_bytes", "disk_written_bytes"):
        v = t["system"][k]
        assert v is None or (isinstance(v, int) and v >= 0), (k, t["system"])
    if t["device"]:
        assert (t["device"]["pcie_to_gpu_bytes_s"], t["device"]["pcie_from_gpu_bytes_s"]) == (None, None), t["device"]
    st, t = cl.get("/v1/telemetry?recent=0&pcie=1")
    assert st == 200, st
    for k in ("pcie_to_gpu_bytes_s", "pcie_from_gpu_bytes_s"):
        v = (t["device"] or {}).get(k)
        assert v is None or v >= 0, (k, t["device"])

    # 2. /v1/chat/completions reasoning_effort, enable_thinking, and chat_template_kwargs precedence
    def chat_prompt_tokens(extra):
        body = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "temperature": 0}
        body.update(extra)
        st, r = cl.post("/v1/chat/completions", body)
        assert st == 200, (extra, st, r)
        return r["usage"]["prompt_tokens"]

    tok_none = chat_prompt_tokens({"reasoning_effort": "none"})
    tok_low = chat_prompt_tokens({"reasoning_effort": "low"})
    tok_high = chat_prompt_tokens({"reasoning_effort": "high"})
    # reasoning_effort: "high" + top-level enable_thinking: False alongside chat_template_kwargs without enable_thinking
    tok_high_no_think = chat_prompt_tokens({
        "reasoning_effort": "high",
        "enable_thinking": False,
        "chat_template_kwargs": {"extra_var": 1},
    })
    # chat_template_kwargs.reasoning_effort overrides top-level reasoning_effort
    tok_override_low = chat_prompt_tokens({
        "reasoning_effort": "high",
        "chat_template_kwargs": {"reasoning_effort": "low"},
    })
    assert tok_high > tok_low > tok_none, (tok_none, tok_low, tok_high)
    assert tok_high > tok_high_no_think > tok_none, (tok_none, tok_high_no_think, tok_high)
    assert tok_override_low == tok_low, (tok_override_low, tok_low)

    # Huge max_tokens is clamped cleanly without signed overflow
    st, r = cl.post("/v1/chat/completions", {
        "model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 999999999999, "stop": [" "], "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    assert st == 200, (st, r)

    # Validation -> 400 (never 500 or silent ignore / signed overflow)
    for bad in ({"reasoning_effort": "turbo"}, {"reasoning_effort": 123},
                {"enable_thinking": "false"}, {"chat_template_kwargs": ["bad"]},
                {"chat_template_kwargs": {"enable_thinking": "false"}},
                {"n": 4294967297}, {"n": 1.5}, {"n": "1"}, {"n": True},
                {"max_tokens": "50"}, {"max_tokens": 0}, {"max_tokens": -5}, {"max_tokens": 1.5},
                {"max_completion_tokens": "5"}, {"response_format": "json_object"},
                {"parallel_tool_calls": "no"}):
        body = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
        body.update(bad)
        st, r = cl.post("/v1/chat/completions", body)
        assert st == 400 and r["error"]["type"] == "invalid_request_error", (bad, st, r)

    # Valid explicit n=1 and max_completion_tokens override
    st, r = cl.post("/v1/chat/completions", {
        "model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}],
        "n": 1, "max_tokens": None, "max_completion_tokens": 2, "temperature": 0,
    })
    assert st == 200, (st, r)

    # 3. /v1/responses reasoning.effort, empty-thinking fast path, chained input move-restore, and validation
    st, r_none = cl.post("/v1/responses", {"model": MODEL_NAME, "input": "hi", "max_output_tokens": 1,
                                           "reasoning": {"effort": "none"}})
    st2, r_high = cl.post("/v1/responses", {"model": MODEL_NAME, "input": "hi", "max_output_tokens": 1,
                                            "reasoning": {"effort": "high"}})
    assert st == 200 and st2 == 200, (st, r_none, st2, r_high)
    assert r_high["usage"]["input_tokens"] > r_none["usage"]["input_tokens"], (r_none, r_high)
    assert r_none["usage"]["output_tokens_details"]["reasoning_tokens"] == 0, r_none
    # Chained continuation with list input borrows items into the combined array and restores body for RequestLog + store.
    follow_input = [{"type": "message", "role": "user", "content": "follow up"}]
    st_nulls, r_nulls = cl.post("/v1/responses", {
        "model": MODEL_NAME, "input": "hi", "max_output_tokens": 1,
        "text": {"format": None}, "tool_choice": None,
    })
    assert st_nulls == 200 and r_nulls["text"]["format"] == {"type": "text"} and r_nulls["tool_choice"] == "auto", (
        st_nulls, r_nulls)
    st_f, r_follow = cl.post("/v1/responses", {"model": MODEL_NAME, "previous_response_id": r_none["id"],
                                               "input": follow_input, "max_output_tokens": 1, "temperature": 0})
    assert st_f == 200 and r_follow["previous_response_id"] == r_none["id"], (st_f, r_follow)
    st_ii, ii = cl.get(f"/v1/responses/{r_follow['id']}/input_items")
    assert st_ii == 200 and len(ii["data"]) == 1 and ii["data"][0]["content"][0]["text"] == "follow up", (st_ii, ii)
    st_rq, rq_log = cl.get("/v1/requests?limit=5")
    assert st_rq == 200, (st_rq, rq_log)
    logged_follow = next((e for e in rq_log["requests"] if e["id"] == r_follow["id"]), None)
    assert logged_follow and logged_follow["request"]["input"][0]["content"] == "follow up", logged_follow
    # store: false continuation succeeds without storing the response.
    st_ns, r_ns = cl.post("/v1/responses", {"model": MODEL_NAME, "previous_response_id": r_none["id"],
                                            "input": follow_input, "store": False, "max_output_tokens": 1})
    assert st_ns == 200, (st_ns, r_ns)
    st_404, _ = cl.get(f"/v1/responses/{r_ns['id']}")
    assert st_404 == 404, st_404
    for bad in ({"reasoning": "high"}, {"reasoning": {"effort": "turbo"}},
                {"reasoning": {"effort": 42}}, {"chat_template_kwargs": 123},
                {"max_output_tokens": 0}, {"max_output_tokens": -1}, {"max_output_tokens": "10"},
                {"previous_response_id": 123}, {"instructions": 123},
                {"include": "reasoning.encrypted_content"}, {"include": [123]},
                {"metadata": "bad"}, {"text": "bad"}, {"text": {"format": "json_object"}},
                {"ignore_eos": "true"}):
        body = {"model": MODEL_NAME, "input": "hi", "max_output_tokens": 1}
        body.update(bad)
        st, r = cl.post("/v1/responses", body)
        assert st == 400 and r["error"]["type"] == "invalid_request_error", (bad, st, r)

    # 4. /v1/messages + /v1/messages/count_tokens: output_config.effort and malformed thinking -> 400
    st, c_low = cl.post("/v1/messages/count_tokens", {
        "model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
    })
    st_xh, c_xhigh = cl.post("/v1/messages/count_tokens", {
        "model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "xhigh"},
    })
    st2, c_max = cl.post("/v1/messages/count_tokens", {
        "model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "max"},
    })
    assert st == 200 and st_xh == 200 and st2 == 200 and \
        c_low["input_tokens"] < c_xhigh["input_tokens"] < c_max["input_tokens"], (st, c_low, st_xh, c_xhigh, st2, c_max)
    # No "thinking": none, as Anthropic's API gives (the template's think markers left out); "adaptive" (Claude
    # Code's) thinks.
    counted = {}
    for name, extra in (("absent", {}), ("disabled", {"thinking": {"type": "disabled"}}),
                        ("adaptive", {"thinking": {"type": "adaptive"}})):
        st, c = cl.post("/v1/messages/count_tokens", {"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}],
                                                      **extra})
        assert st == 200, (name, st, c)
        counted[name] = c["input_tokens"]
    assert counted["absent"] == counted["disabled"] < counted["adaptive"], counted

    # Claude Code sends its environment block (working directory, platform, git state) as a system turn inside
    # the history, where Anthropic's spec has only user and assistant: the turn is counted and answered, and a
    # role the templates have no token for is still refused.
    env = {"model": MODEL_NAME, "max_tokens": 4,
           "messages": [{"role": "user", "content": "Fix the test."},
                        {"role": "system", "content": [{"type": "text", "text": "# Environment"},
                                                       {"type": "text", "text": "Platform: linux."}]}]}
    st, c = cl.post("/v1/messages/count_tokens", env)
    assert st == 200, (st, c)
    st, r = cl.post("/v1/messages", {**env, "temperature": 0})
    assert st == 200 and r["role"] == "assistant" and r["content"], (st, r)
    st, r = cl.post("/v1/messages", {**env, "temperature": 0,
                                     "messages": env["messages"] + [{"role": "developer", "content": "Be brief."}]})
    assert st == 200, (st, r)
    for role in ("tool", ""):
        st, r = cl.post("/v1/messages", {"model": MODEL_NAME, "max_tokens": 4,
                                         "messages": [{"role": role, "content": "out"}]})
        assert st == 400, (role, st, r)

    # This template writes no thinking markers: "enabled" asks for thinking its replies cannot have, refused before
    # anything streams (streamed too, a real 400), counted tokens alike, with or without a budget; "adaptive" (Claude
    # Code's, with every request) and "disabled" are taken, as is "enabled" whose chat_template_kwargs turn thinking
    # off. reasoning_effort and enable_thinking, template variables, are taken above.
    ask = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "temperature": 0}
    for thinking in ({"type": "enabled"}, {"type": "enabled", "budget_tokens": 2048}, {"budget_tokens": 2048}):
        for path, extra in (("/v1/messages", {}), ("/v1/messages", {"stream": True}), ("/v1/messages/count_tokens", {})):
            st, r = cl.post(path, {**ask, "thinking": thinking, **extra})
            assert st == 400 and r["error"]["type"] == "invalid_request_error" and \
                r["error"]["message"].startswith("thinking: ") and "no thinking" in r["error"]["message"], \
                (path, thinking, extra, st, r)
    for thinking in ({"type": "adaptive"}, {"type": "disabled"}, {"type": "adaptive", "budget_tokens": 2048},
                     {"type": "adaptive", "budget_tokens": 18446744073709551615}):
        st, r = cl.post("/v1/messages", {**ask, "thinking": thinking})
        assert st == 200 and r["type"] == "message", (thinking, st, r)
        events = [name for name, _ in cl.stream("/v1/messages", {**ask, "thinking": thinking, "stream": True})]
        assert "http_error" not in events and events[-1] == "message_stop", (thinking, events)
    st, r = cl.post("/v1/messages", {**ask, "thinking": {"type": "enabled"},
                                     "chat_template_kwargs": {"enable_thinking": False}})
    assert st == 200 and r["type"] == "message", (st, r)
    # count_tokens reads and renders a payload as /v1/messages does, with its 400s (an assistant prefill with
    # output_config.format among them); stream, which it does not take, and a prewarm's rules (max_tokens 0 with
    # streaming) it does not check.
    prefill = {**ask, "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "{"}],
               "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}}
    for path in ("/v1/messages", "/v1/messages/count_tokens"):
        st, r = cl.post(path, prefill)
        assert st == 400 and r["error"]["message"] == \
            "output_config.format cannot be combined with an assistant message prefill", (path, st, r)
    for extra in ({"stream": "yes"}, {"max_tokens": 0, "stream": True}):
        st, r = cl.post("/v1/messages", {**ask, **extra})
        assert st == 400 and r["error"]["type"] == "invalid_request_error", (extra, st, r)
        st, r = cl.post("/v1/messages/count_tokens", {**ask, **extra})
        assert st == 200 and r["input_tokens"] > 0, ("count_tokens", extra, st, r)
    # chat_template_kwargs whose enable_thinking is no boolean: the request's fault, refused before thinking is
    # resolved from it, on /v1/messages (streamed too) and count_tokens as on chat completions.
    for kwargs in ({"enable_thinking": "no"}, {"enable_thinking": None}):
        for path, extra in (("/v1/messages", {}), ("/v1/messages", {"stream": True}), ("/v1/messages/count_tokens", {}),
                            ("/v1/chat/completions", {})):
            st, r = cl.post(path, {**ask, "chat_template_kwargs": kwargs, **extra})
            assert st == 400 and r["error"]["type"] == "invalid_request_error" and \
                r["error"]["message"] == "chat_template_kwargs enable_thinking must be true or false", \
                (path, kwargs, extra, st, r)

    # chat_template_kwargs.reasoning_effort wins over output_config.effort, and chat_template_kwargs.enable_thinking=False
    # suppresses output_config.effort (single-pass read_chat_options in anthropic_messages.cpp).
    st, c_kw_low = cl.post("/v1/messages/count_tokens", {
        "model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "max"},
        "chat_template_kwargs": {"reasoning_effort": "low"},
    })
    assert st == 200 and c_kw_low["input_tokens"] == c_low["input_tokens"], (st, c_kw_low, c_low)
    st, c_kw_off = cl.post("/v1/messages/count_tokens", {
        "model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "max"},
        "chat_template_kwargs": {"enable_thinking": False},
    })
    assert st == 200 and c_kw_off["input_tokens"] == counted["disabled"], (st, c_kw_off, counted)
    # Invalid chat_template_kwargs still fails before output_config.effort validation.
    st, err_prec = cl.post("/v1/messages", {
        "model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "turbo"},
        "chat_template_kwargs": {"enable_thinking": "no"},
    })
    assert st == 400 and err_prec["error"]["message"] == "chat_template_kwargs enable_thinking must be true or false", (
        st, err_prec)

    # Shared job_error classification preserves exact HTTP 400 status and wire payloads across Chat, Completions,
    # Responses, and Anthropic Messages when the prompt exceeds context length.
    overflow_text = "word " * 5000
    st, r = cl.post("/v1/chat/completions", {"model": MODEL_NAME, "messages": [{"role": "user", "content": overflow_text}],
                                             "max_tokens": 1})
    assert st == 400 and r["error"]["type"] == "invalid_request_error" and r["error"]["param"] == "messages" and \
        r["error"]["code"] == "context_length_exceeded" and \
        "maximum context length is " in r["error"]["message"] and \
        "your messages resulted in " in r["error"]["message"], (st, r)
    st, r = cl.post("/v1/completions", {"model": MODEL_NAME, "prompt": overflow_text, "max_tokens": 1})
    assert st == 400 and r["error"]["type"] == "invalid_request_error" and r["error"]["param"] == "prompt" and \
        r["error"]["code"] == "context_length_exceeded" and \
        "your prompt resulted in " in r["error"]["message"], (st, r)
    st, r = cl.post("/v1/responses", {"model": MODEL_NAME, "input": overflow_text, "max_output_tokens": 1})
    assert st == 400 and r["error"]["type"] == "invalid_request_error" and r["error"]["param"] == "input" and \
        r["error"]["code"] == "context_length_exceeded" and \
        r["error"]["message"].startswith("Your input exceeds the context window of this model: "), (st, r)
    st, r = cl.post("/v1/messages", {"model": MODEL_NAME, "messages": [{"role": "user", "content": overflow_text}],
                                     "max_tokens": 1})
    assert st == 400 and r["type"] == "error" and r["error"]["type"] == "invalid_request_error" and \
        r["error"]["message"].startswith("prompt is too long: ") and \
        r["error"]["message"].endswith(" maximum"), (st, r)

    for bad in ({"thinking": "enabled"}, {"thinking": {"type": 123}}, {"thinking": {"type": "bogus"}},
                {"thinking": {"type": "adaptive", "budget_tokens": 1.5}},
                {"output_config": {"effort": "turbo"}}, {"output_config": {"effort": 42}},
                {"max_tokens": -1}, {"max_tokens": "10"}, {"max_tokens": 1.5},
                {"tool_choice": "auto"}, {"system": 123}, {"tools": "bad"}):
        body = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
        body.update(bad)
        st, r = cl.post("/v1/messages", body)
        assert st == 400 and r["error"]["type"] == "invalid_request_error", (bad, st, r)

    # 5. POST /v1/load rejects non-null wrong JSON types with 400 (never silently ignored)
    for bad in ({"drafter": 123}, {"speculative": "yes"}, {"kv": 16},
                {"name": 42}, {"draft_trees": "on"}, {"lookup": 1}):
        body = {"model": "dummy.flyx"}
        body.update(bad)
        st, err = cl.post("/v1/load", body)
        assert st == 400 and err["error"]["type"] == "invalid_request_error", (bad, st, err)
    # a drafter of the wrong type is told the same choices as an unknown one's, dspark among them
    for bad in (123, "eagle"):
        st, err = cl.post("/v1/load", {"model": "dummy.flyx", "drafter": bad})
        want = '"drafter": mtp, dflash2, dflash, dspark, dspine, eagle4, all or none'
        assert st == 400 and err["error"]["message"] == want, (bad, st, err)

    # 6. Unloaded model -> GET /v1/models/:id returns 404; the telemetry keeps what the server counted (the totals,
    # the recent requests, the server's start), as the request log does.
    st, before = cl.get("/v1/telemetry?recent=100")
    assert st == 200 and before["totals"]["requests"] > 0, (st, before.get("totals"))
    st, _ = cl.post("/v1/unload", {})
    assert st == 200, st
    st, after = cl.get("/v1/telemetry?recent=100")
    assert st == 200 and after["model"]["loaded"] is False and after["totals"] == before["totals"], after.get("totals")
    assert after["recent"] == before["recent"] and after["server"]["started_at"] == before["server"]["started_at"]
    st, err = cl.get(f"/v1/models/{MODEL_NAME}")
    assert st == 404 and err["error"]["code"] == "model_not_found", (st, err)


def check_kv_default(url, asset):
    """POST /v1/load's "kv": "auto" loads the engine's default cache type, not the server's --kv (the dashboard's
    auto choice); a value of none of the three is refused."""
    cl = Client(url, None)
    for bad in ("fp16", "default"):
        st, err = cl.post("/v1/load", {"model": "dummy.flyx", "kv": bad})
        assert st == 400 and err["error"]["message"] == '"kv": fp8, nvfp4, 16 or auto', (bad, st, err)
    st, s = cl.get("/v1/load")
    assert st == 200 and s["loaded"]["kv"] == "fp8", s
    st, s = cl.post("/v1/load", {"model": str(asset), "kv": "nvfp4", "name": MODEL_NAME, "speculative": False})
    assert st == 202, (st, s)
    s = wait_load(cl, 60)
    assert s.get("state") == "ready" and s["loaded"]["kv"] == "nvfp4", s
    st, s = cl.post("/v1/load", {"model": str(asset), "kv": "auto", "name": MODEL_NAME, "speculative": False})
    assert st == 202, (st, s)
    s = wait_load(cl, 60)
    # said as it was asked: null would be the server's --kv when "loaded" is sent back
    assert s.get("state") == "ready" and s["loaded"]["kv"] == "auto", s


def check_models_auth(url):
    no_key = Client(url, None)
    st, _ = no_key.get(f"/v1/models/{MODEL_NAME}")
    assert st == 401, st
    authed = Client(url, "secret-key")
    st, m = authed.get(f"/v1/models/{MODEL_NAME}")
    assert st == 200 and m["id"] == MODEL_NAME, (st, m)


def check_queued_anthropic_stream_error(url):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    import time
    from check_server import wait_telemetry

    cl = Client(url, None)
    # Hold the single session busy past kStartWaitMs (10s) so the queued streaming /v1/messages commits HTTP 200 SSE
    # before prefill, then fails with context overflow (prompt_tokens == 0). It must emit event: error without a
    # bogus 0-token message_start or ping.
    blocker = {"model": MODEL_NAME, "prompt": "0 Count up forever.", "temperature": 0, "max_tokens": 16000, "stream": True}
    too_long = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "word " * 17000}],
        "max_tokens": 8,
        "stream": True,
    }

    def run_queued():
        events = []
        with closing(cl.stream("/v1/messages", too_long)) as s:
            for ev_name, data in s:
                events.append((ev_name, data))
        return events

    with ThreadPoolExecutor(max_workers=1) as pool:
        with closing(cl.stream("/v1/completions", blocker, stop_after=1)) as hold:
            _, first = next(hold)
            assert first["choices"][0]["text"], first
            fut = pool.submit(run_queued)
            wait_telemetry(cl, lambda t: t["state"]["queued"] == 1, 10)
            time.sleep(10.6)
            assert not fut.done(), "queued /v1/messages should still be waiting for the slot past kStartWaitMs"
            next(hold, None)
        events = fut.result(timeout=15)
    names = [name for name, _ in events]
    assert "error" in names, f"expected SSE error event, got {events}"
    assert "message_start" not in names and "ping" not in names, (
        f"bogus message_start/ping emitted before prefill error: {names}"
    )


# A template whose replies think in <think> blocks: a thinking budget ends the block and the answer follows.
THINK_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)


def check_no_think_effort(url):
    """A server started with --no-think: a Messages request naming no thinking but an effort thinks not, and the
    effort is not given the template (Inkling-2's would take one for thinking on)."""
    cl = Client(url, None)
    counted = {}
    for name, extra in (("plain", {}), ("effort", {"output_config": {"effort": "high"}})):
        st, c = cl.post("/v1/messages/count_tokens", {"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}],
                                                      **extra})
        assert st == 200, (name, st, c)
        counted[name] = c["input_tokens"]
    assert counted["effort"] == counted["plain"], counted


def check_thinking_budget(url):
    cl = Client(url, None)
    body = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "Count to ten."}], "max_tokens": 48,
            "temperature": 0}

    def blocks(extra):
        st, r = cl.post("/v1/messages", {**body, **extra})
        assert st == 200, (extra, st, r)
        return {b["type"]: b for b in r["content"]}, r["usage"]["output_tokens"]

    unbounded, _ = blocks({"thinking": {"type": "enabled"}})
    budgeted, out = blocks({"thinking": {"type": "enabled", "budget_tokens": 6}})
    # The tiny model never closes its thinking itself: all 48 tokens think without a budget.  With one, the block
    # ends and the answer is written in what is left.
    assert "thinking" in unbounded and "text" not in unbounded, unbounded
    assert "thinking" in budgeted and budgeted["text"]["text"], budgeted
    assert len(budgeted["thinking"]["thinking"]) < len(unbounded["thinking"]["thinking"]), (budgeted, unbounded)
    st, r = cl.post("/v1/messages", {**body, "thinking": {"type": "enabled", "budget_tokens": 0}})
    assert st == 400 and "budget_tokens" in r["error"]["message"], (st, r)


def check_workload(url):
    """What a reply's time is worth to its reader: "workload" and "first_output_weight" on every endpoint that runs the
    model, and on count_tokens, which reads a payload as /v1/messages does.  A kind that is none of the four, or a
    weight that is no number from 0 to 1e6, is refused with the field named, before the model is asked for anything;
    the four kinds, a weight, both, and null are taken by the endpoints that generate, by a streamed request too, and
    by count_tokens.  The load's, the server's --workload batch and --first-output-weight 3, is GET /v1/load's and the
    telemetry's."""
    cl = Client(url, None)
    st, s = cl.get("/v1/load")
    assert st == 200 and (s["loaded"]["workload"], s["loaded"]["first_output_weight"]) == ("batch", 3), s
    st, tm = cl.get("/v1/telemetry")
    assert st == 200 and (tm["model"]["workload"], tm["model"]["first_output_weight"]) == ("batch", 3), tm
    chat = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
    endpoints = (("/v1/chat/completions", chat),
                 ("/v1/completions", {"model": MODEL_NAME, "prompt": "hi", "max_tokens": 1}),
                 ("/v1/responses", {"model": MODEL_NAME, "input": "hi", "max_output_tokens": 1}),
                 ("/v1/messages", chat))
    # Refused values only: what these two answer to a request they take is other tests' (logprobs_score_http,
    # activations_http), and activations answer with no JSON.
    unanswered = (("/v1/score", {"model": MODEL_NAME, "prompt": "hi", "continuation": " a"}),
                  ("/v1/activations", {"model": MODEL_NAME, "prompt": "hi", "layers": [0],
                                       "projections": ["mlp.down_proj"]}))
    counted = ("/v1/messages/count_tokens", chat)
    refused = (("workload", ("fast", "Chat", "", 1, True, ["chat"], {})),
               ("first_output_weight", (-1, -0.5, 1000001, "2", True, [1], {})))
    taken = ({"workload": "auto"}, {"workload": "chat"}, {"workload": "agent"}, {"workload": "batch"},
             {"first_output_weight": 0}, {"first_output_weight": 2.5},
             {"workload": "chat", "first_output_weight": 1000000}, {"workload": None, "first_output_weight": None})
    for path, body in endpoints + unanswered + (counted,):
        for field, values in refused:
            for bad in values:
                st, r = cl.post(path, {**body, field: bad})
                assert st == 400 and r["error"]["type"] == "invalid_request_error" and \
                    r["error"]["message"].startswith(field + " must be "), (path, field, bad, st, r)
    for path, body in endpoints + (counted,):
        for good in taken:
            st, r = cl.post(path, {**body, **good})
            assert st == 200 and (path != counted[0] or r["input_tokens"] > 0), (path, good, st, r)
    for path, body in endpoints:
        events = list(cl.stream(path, {**body, "stream": True, "workload": "agent", "first_output_weight": 3}))
        assert events and all(name != "http_error" for name, _ in events), (path, events[:2])
        events = list(cl.stream(path, {**body, "stream": True, "workload": "stream"}))
        assert [name for name, _ in events] == ["http_error"] and events[0][1]["status"] == 400 and \
            "workload must be " in events[0][1]["body"], (path, events)


if __name__ == "__main__":
    exe, asset = (Path(arg).resolve() for arg in sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        check_template_kwargs(exe, asset, Path(tmp) / "kwargs")
        env = dict(os.environ, APPDATA=tmp, XDG_CONFIG_HOME=tmp, FLYX_BACKEND_DIR=str(exe.parent))
        template = Path(tmp) / "chat.jinja"
        template.write_text(TEMPLATE, encoding="utf-8")
        serve(exe, tmp, env, [asset], check_compat, ctx=4096,
              options=["--name", MODEL_NAME, "--no-spec", "--chat-template", template], expect_name=MODEL_NAME)
        serve(exe, tmp, env, [asset], lambda url: check_kv_default(url, asset), ctx=4096,
              options=["--name", MODEL_NAME, "--no-spec", "--kv", "fp8"], expect_name=MODEL_NAME)
        serve(exe, tmp, env, [asset], check_models_auth, ctx=4096,
              options=["--name", MODEL_NAME, "--no-spec", "--api-key", "secret-key"], expect_name=MODEL_NAME)
        serve(exe, tmp, env, [asset], check_queued_anthropic_stream_error, ctx=16384,
              options=["--name", MODEL_NAME, "--sessions", "1", "--no-spec", "--chat-template", template],
              expect_name=MODEL_NAME)
        serve(exe, tmp, env, [asset], check_no_think_effort, ctx=4096,
              options=["--name", MODEL_NAME, "--no-spec", "--no-think", "--chat-template", template],
              expect_name=MODEL_NAME)
        think = Path(tmp) / "think.jinja"
        think.write_text(THINK_TEMPLATE, encoding="utf-8")
        serve(exe, tmp, env, [asset], check_thinking_budget, ctx=4096,
              options=["--name", MODEL_NAME, "--no-spec", "--chat-template", think], expect_name=MODEL_NAME)
        log = serve(exe, tmp, env, [asset], check_workload, ctx=4096,
                    options=["--name", MODEL_NAME, "--no-spec", "--chat-template", template, "--workload", "batch",
                             "--first-output-weight", "3"],
                    expect_name=MODEL_NAME, stderr=True).decode("utf-8", "replace")
        said = "flyx-server: workload batch: a reply's first output weighs 3, the queue's wait not counted"
        assert re.search("^" + re.escape(said) + "\\r?$", log, re.M), log
    print("api_compat: ok")
