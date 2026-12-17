# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""bench/replay/fetch_prompts.py without the network: the cache outside the repository (and a cache inside it
refused), a pinned file checked against its SHA-256 (a changed one refused, another --sha's taken and kept), a kept
file not fetched again, a session's turns (the library prompt then the task, then the follow-ups), and Claude Code's
settings and command as flyx serve's agent launcher gives them, and `record` end to end with a stand-in for Claude
Code (each user turn one request through the proxy to a stand-in server) writing the trace."""
from pathlib import Path
import argparse
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "bench" / "replay"))
import fetch_prompts  # noqa: E402
import mock_messages_server  # noqa: E402


class Opener:
    def __init__(self, data: bytes):
        self.data, self.urls = data, []

    def __call__(self, url, timeout=None):
        self.urls.append(url)
        return _Response(self.data)


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def refused(fn) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as exc:
        return str(exc)
    raise AssertionError("not refused")


def main():
    with mock.patch.dict(os.environ, {"FLYX_BENCH_CACHE": "/somewhere/cache"}):
        assert fetch_prompts.cache_root() == Path("/somewhere/cache")
    env = {k: v for k, v in os.environ.items() if k != "FLYX_BENCH_CACHE"}
    with mock.patch.dict(os.environ, env, clear=True):
        root = fetch_prompts.cache_root()
        assert root.name == "flyx-bench-cache" and fetch_prompts.ROOT not in root.parents, root
    assert fetch_prompts.cache_root("x") == Path("x")
    assert "inside the repository" in refused(lambda: fetch_prompts.fetch(fetch_prompts.ROOT / "cache"))

    name = "python-bug-fixer"
    entry = fetch_prompts.MANIFEST[name]
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        text = b"# Fixer\n\nFind the bugs.\n"
        opener = Opener(text)
        # The pinned commit: the file must be the one the manifest hashed.
        assert "SHA-256" in refused(lambda: fetch_prompts.fetch(cache, names=[name], opener=opener))
        assert not fetch_prompts.prompt_path(cache, fetch_prompts.PINNED_SHA, name).exists(), "a refused file is not kept"
        assert opener.urls[0] == ("https://raw.githubusercontent.com/abilzerian/LLM-Prompt-Library/"
                                  f"{fetch_prompts.PINNED_SHA}/prompts/programming/PythonBugFixer.md"), opener.urls
        # Another commit: taken as it comes (its hash printed), and then read from the cache.
        other = "0" * 40
        with contextlib.redirect_stdout(io.StringIO()) as out:
            paths = fetch_prompts.fetch(cache, other, [name], opener=opener)
        assert paths[name].read_bytes() == text and hashlib.sha256(text).hexdigest() in out.getvalue()
        with contextlib.redirect_stdout(io.StringIO()):
            fetch_prompts.fetch(cache, other, [name], opener=Opener(b"never read"))
        assert paths[name].read_bytes() == text, "a kept file is not fetched again"
        turns = fetch_prompts.session_prompts(cache, other, name)
        assert turns[0] == "# Fixer\n\nFind the bugs.\n\n---\n\n" + entry["task"], turns[0]
        assert turns[1:] == entry["follow_ups"] and len(turns) == 3

    for entry in fetch_prompts.MANIFEST.values():
        assert len(entry["sha256"]) == 64 and entry["follow_ups"], entry

    settings = fetch_prompts.claude_settings("org/model", 65536, "http://127.0.0.1:1")
    env = settings["env"]
    assert settings["model"] == env["ANTHROPIC_MODEL"] == "org/model"
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:1" and env["CLAUDE_CODE_GATEWAY_HINT_HEADERS"] == "1"
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "65536" and env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "32768"
    assert fetch_prompts.claude_settings("m", 1 << 20, "u")["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "128000"
    first = fetch_prompts.claude_command("claude", Path("s.json"), "id", True, "acceptEdits", ["--verbose"])
    assert first[:2] == ["claude", "-p"] and first[-3:] == ["--session-id", "id", "--verbose"], first
    later = fetch_prompts.claude_command("claude", Path("s.json"), "id", False, "plan", [])
    assert later[-2:] == ["--resume", "id"] and later[later.index("--permission-mode") + 1] == "plan", later
    test_record()
    print("fetch_prompts_test: PASSED")


def test_record():
    server = mock_messages_server.start(delay_ms=1)
    calls = []

    def fake_claude(cmd, input=None, cwd=None, **kwargs):
        """Claude Code as the session sees it: one main-turn request a user turn, to the settings' base URL."""
        calls.append(cmd)
        settings = json.loads(Path(cmd[cmd.index("--settings") + 1]).read_text(encoding="utf-8"))
        body = {"model": settings["model"], "max_tokens": 8, "stream": True, "tools": [{"name": "x"}],
                "messages": [{"role": "user", "content": input}]}
        request = urllib.request.Request(settings["env"]["ANTHROPIC_BASE_URL"] + "/v1/messages",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json",
                                                  "x-claude-code-request-class": "main",
                                                  "Authorization": "Bearer " + settings["env"]["ANTHROPIC_AUTH_TOKEN"]})
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
        return subprocess.CompletedProcess(cmd, 0, "done", "")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        other = "1" * 40
        path = fetch_prompts.prompt_path(tmp / "cache", other, "copilot")
        path.parent.mkdir(parents=True)
        path.write_text("# Copilot\n", encoding="utf-8")
        (tmp / "sandbox").mkdir()
        args = argparse.Namespace(cache=str(tmp / "cache"), sha=other, prompt="copilot", turns=2, claude="claude",
                                  upstream=server.url, out=str(tmp / "trace.jsonl"), flyx_commit="HEAD",
                                  sandbox=str(tmp / "sandbox"), keep_sandbox=False, permission_mode="acceptEdits",
                                  claude_arg=None)
        with mock.patch.object(fetch_prompts, "make_sandbox", lambda commit, dest: Path(dest)), \
                mock.patch.object(fetch_prompts.subprocess, "run", fake_claude), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            assert fetch_prompts.record(args) == 0
        assert "recorded 2 requests" in out.getvalue(), out.getvalue()
        assert [c[-2] for c in calls] == ["--session-id", "--resume"] and calls[0][-1] == calls[1][-1], calls
        assert all(Path(c[0]).name.startswith("claude") or c[0] == "claude" for c in calls), calls
        rows = [json.loads(line) for line in (tmp / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [r["turn"] for r in sorted(rows, key=lambda r: r["turn"])] == [0, 1] and all(r["kind"] == "main" for r in rows)
        sent = sorted(rows, key=lambda r: r["turn"])
        entry = fetch_prompts.MANIFEST["copilot"]
        assert sent[0]["body"]["messages"][0]["content"] == "# Copilot\n\n---\n\n" + entry["task"], sent[0]
        assert sent[1]["body"]["messages"][0]["content"] == entry["follow_ups"][0], sent[1]
        assert sent[0]["body"]["model"] == "mock model" and sent[0]["response"]["status"] == 200, sent[0]
        assert (tmp / "sandbox").is_dir(), "a sandbox the caller named is kept"
    server.shutdown()


if __name__ == "__main__":
    main()
