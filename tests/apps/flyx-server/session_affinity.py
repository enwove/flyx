# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Session affinity over HTTP: agents that share a system prompt and their first question keep slots of their own when
they name their sessions (Claude Code's session header, OpenAI's prompt_cache_key), share one by prefix as before when
they do not, and telemetry shows only a digest's first digits of what they sent.

    session_affinity.py FLYX_EXE TINY_MODEL
"""
from pathlib import Path
import sys
import tempfile

from local_server import Client, serve, server_env


def check(url):
    client = Client(url, None)
    model = "test model"
    system = "You are one of several agents working on the same repository. " * 6

    def messages(session, turns, agent=None):
        headers = {"x-claude-code-session-id": session} if session else {}
        if agent:
            headers["x-claude-code-agent-id"] = agent
        body = {"model": model, "max_tokens": 6, "temperature": 0, "system": system, "messages": turns}
        status, reply = client.post("/v1/messages", body, headers)
        assert status == 200, (status, reply)
        return reply

    def last():
        status, t = client.get("/v1/telemetry?recent=1")
        assert status == 200, t
        return t["recent"][0], t

    opening = [{"role": "user", "content": "Start the task."}]
    # Without a session: the same opening continues the slot that holds it.
    messages(None, opening)
    plain, _ = last()
    messages(None, opening)
    again, _ = last()
    assert again["session"] == plain["session"] and "session_key" not in again, (plain, again)

    # Two named sessions with the same system prompt and first question: a slot each.
    secret = "private-session-value-1234"
    first = messages(secret, opening)
    s1, _ = last()
    messages("other-session", opening)
    t1, telemetry = last()
    assert s1["session"] != t1["session"], (s1, t1)
    assert len(s1["session_key"]) == 8 and s1["session_key"] != t1["session_key"], (s1, t1)
    assert secret not in str(telemetry), "telemetry shows the session header's value"

    # Each one's follow-up continues its own slot.
    reply_text = "".join(block.get("text", "") for block in first["content"])
    follow = opening + [{"role": "assistant", "content": reply_text}, {"role": "user", "content": "Next step."}]
    messages(secret, follow)
    s2, _ = last()
    messages("other-session", follow)
    t2, telemetry = last()
    assert (s2["session"], t2["session"]) == (s1["session"], t1["session"]), (s1, t1, s2, t2)
    assert s2["session_slot"] == t2["session_slot"] == "own" and s2["reused_tokens"] > 0, (s2, t2)
    keys = telemetry["totals"]["session_keys"]
    assert keys["requests"] == 4 and keys["own"] >= 2, keys
    slots = {slot["id"]: slot["session_key"] for slot in telemetry["memory"]["sessions"]}
    assert slots.get(s2["session"]) == s2["session_key"] and slots.get(t2["session"]) == t2["session_key"], slots

    # A subagent of the session is a session of its own.
    messages(secret, opening, agent="worker")
    sub, _ = last()
    assert sub["session_key"] != s2["session_key"], (sub, s2)

    # OpenAI chat completions: prompt_cache_key names the session when no header does.
    chat = {"model": model, "max_tokens": 4, "temperature": 0,
            "messages": [{"role": "system", "content": system}, *opening], "prompt_cache_key": secret}
    status, reply = client.post("/v1/chat/completions", chat)
    assert status == 200, reply
    keyed, _ = last()
    assert keyed["session_key"] == s2["session_key"], (keyed, s2)


def main():
    exe, asset = (Path(arg).resolve() for arg in sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        env = server_env(tmp, exe)
        template = Path(tmp) / "chat.jinja"
        template.write_text("{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                            "{% if add_generation_prompt %}assistant:{% endif %}", encoding="utf-8")
        serve(exe, tmp, env, [asset], check, ctx=4096,
              options=["--name", "test model", "--sessions", "3", "--no-spec", "--chat-template", template])


if __name__ == "__main__":
    main()
