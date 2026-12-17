# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Real coding prompts for recorded Claude Code sessions: fetched at a pinned commit, never kept in this repository.

    python -I bench/replay/fetch_prompts.py list
    python -I bench/replay/fetch_prompts.py fetch [--sha SHA] [--cache DIR]
    python -I bench/replay/fetch_prompts.py record --prompt python-bug-fixer --upstream http://127.0.0.1:8080 \\
        --out trace.jsonl [--flyx-commit REV] [--sandbox DIR] [--permission-mode acceptEdits]

The prompts are files of abilzerian/LLM-Prompt-Library (MIT license; https://github.com/abilzerian/LLM-Prompt-Library),
`prompts/programming/`, at commit PINNED_SHA, each checked against its SHA-256 below (another --sha: printed, not
checked).  `fetch` downloads them into a cache outside the repository (%LOCALAPPDATA%/flyx-bench-cache on Windows,
$XDG_CACHE_HOME/flyx-bench-cache or ~/.cache/flyx-bench-cache elsewhere; --cache or FLYX_BENCH_CACHE to choose):
the prompt text is the library's, not ours, so it is not vendored here.

`record` runs one multi-turn Claude Code session to record: it clones this repository at --flyx-commit (default HEAD)
into a temporary sandbox (or --sandbox DIR; a shared clone, which reads this repository's objects), starts bench/replay/record_proxy.py in front of --upstream, and runs
`claude -p` in the sandbox with the manifest's prompt (the library file, then a task on a file of this repository),
then each follow-up with --resume of the same session, with Claude Code's settings as `flyx serve`'s agent launcher
writes them (apps/flyx-server/agent_launch.cpp: the served model, its context, gateway hint headers on).  The trace
goes to --out for bench/replay/trace_replay.py.  The sandbox is removed afterwards unless --keep-sandbox.  Claude Code
edits files in the sandbox only; --permission-mode (default acceptEdits) says what else it may do.  Python stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from http_api import api_request  # noqa: E402
import record_proxy  # noqa: E402

REPO = "abilzerian/LLM-Prompt-Library"
PINNED_SHA = "bd9557061458926308b33cd776f168942c30df3c"  # main on 2025-07-12
RAW = "https://raw.githubusercontent.com/{repo}/{sha}/prompts/programming/{file}"
ROOT = Path(__file__).resolve().parents[2]

# name -> the library file (its SHA-256 at PINNED_SHA), the task given after it on a file of this repository at the
# sandbox's commit, and the follow-up turns of the session.
MANIFEST = {
    "code-explainer": {
        "file": "Code_Explainer.md",
        "sha256": "2405869d2f6dc83f3351b585d250429bb6e45e9f86064cf697ef07263b397cf4",
        "task": "Apply the instructions above to bench/ab/same_runs.py in this repository: read it and explain it.",
        "follow_ups": ["Which function decides that two runs differ? Show its lines and explain each check.",
                       "Explain what --answers-only changes, with an example of two records it accepts."],
    },
    "python-bug-fixer": {
        "file": "PythonBugFixer.md",
        "sha256": "f02668ba982bda8d240ce7bc431ea6479182c844a42e433c194d1f828ef83524",
        "task": "Apply the instructions above to bench/replay/http_api.py in this repository: find its bugs and fix "
                "them in place.",
        "follow_ups": ["Add a small unit test for chat_events under tests/bench/replay/ and explain how to run it.",
                       "Summarize every change you made in this session as a commit message."],
    },
    "python-style": {
        "file": "Python.md",
        "sha256": "d781b252d20be73a44061925c13e4159b658fe8d52cbd06667addbc6a882ca49",
        "task": "Following the conventions above, refactor bench/ab/gguf_tables.py for readability without changing "
                "what it prints.",
        "follow_ups": ["Add docstrings to every function you touched.",
                       "List the changes and why each keeps the output the same."],
    },
    "copilot": {
        "file": "Copilot.md",
        "sha256": "95c38bdaf066fdc2c599a821b3f7a768656114f329da2778d34e7146e9738d22",
        "task": "Task: add a --json flag to bench/ab/summarize_records.py in this repository that prints the "
                "per-configuration medians as JSON instead of the table. Read the file first.",
        "follow_ups": ["I endorse the simplest strategy. Implement it in the file.",
                       "Now add a test for the --json output under tests/bench/ab/."],
    },
    "jinja2-optimizer": {
        "file": "Jinja2_Code_Optimizer.md",
        "sha256": "e4d475b634a3545cb952949fff73237f78a82740803dc053dd77df76d5203495",
        "task": "Ready. The code is tests/core/render/templates/qwen3.5.jinja in this repository: read it and run "
                "your loops on it.",
        "follow_ups": ["Apply the optimizations that keep the rendered output byte for byte the same.",
                       "Which of your proposals would change the output? List them."],
    },
}


def cache_root(explicit=None) -> Path:
    """Where fetched prompts are kept: outside the repository (the module's docstring)."""
    if explicit:
        return Path(explicit)
    if os.environ.get("FLYX_BENCH_CACHE"):
        return Path(os.environ["FLYX_BENCH_CACHE"])
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "flyx-bench-cache"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "flyx-bench-cache"


def prompt_path(cache: Path, sha: str, name: str) -> Path:
    return cache / "LLM-Prompt-Library" / sha / "prompts" / "programming" / MANIFEST[name]["file"]


def fetch(cache: Path, sha=PINNED_SHA, names=None, opener=urllib.request.urlopen):
    """Download the manifest's files at `sha` into the cache (kept ones are checked, not fetched again)."""
    if ROOT in cache.resolve().parents or cache.resolve() == ROOT:
        raise SystemExit(f"{cache}: inside the repository; prompts are kept outside it (--cache)")
    out = {}
    for name in names or MANIFEST:
        entry = MANIFEST[name]
        path = prompt_path(cache, sha, name)
        if path.is_file():
            data = path.read_bytes()
        else:
            url = RAW.format(repo=REPO, sha=sha, file=urllib.parse.quote(entry["file"]))
            with opener(url, timeout=60) as response:
                data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if sha == PINNED_SHA and digest != entry["sha256"]:
            raise SystemExit(f"{entry['file']}: SHA-256 {digest}, the manifest pins {entry['sha256']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, path)
        out[name] = path
        print(f"{name}: {path} sha256 {digest}", flush=True)
    return out


def session_prompts(cache: Path, sha: str, name: str):
    """The session's user turns: the library prompt and the task, then the follow-ups."""
    entry = MANIFEST[name]
    text = prompt_path(cache, sha, name).read_text(encoding="utf-8")
    return [text.rstrip() + "\n\n---\n\n" + entry["task"]] + list(entry["follow_ups"])


def make_sandbox(commit: str, dest=None) -> Path:
    """A clone of this repository at `commit`, detached, in its own directory (the repository is not touched)."""
    rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", commit + "^{commit}"],
                         check=True, capture_output=True, text=True).stdout.strip()
    target = Path(dest) if dest else Path(tempfile.mkdtemp(prefix="flyx-sandbox-"))
    subprocess.run(["git", "clone", "--quiet", "--shared", "--no-checkout", str(ROOT), str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--quiet", "--detach", rev], check=True)
    print(f"sandbox: {target} at {rev}", flush=True)
    return target


def served_model(upstream: str):
    """(model id, context) of the model the server serves."""
    with urllib.request.urlopen(api_request(upstream, "/v1/models"), timeout=30) as response:
        data = json.load(response)["data"]
    if not data:
        raise SystemExit(f"{upstream} serves no model")
    return data[0]["id"], int(data[0].get("max_model_len") or 32768)


def claude_settings(model: str, context: int, base_url: str) -> dict:
    """Claude Code's settings for the session, as flyx serve's agent launcher writes them (agent_launch.cpp)."""
    return {"model": model, "env": {
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_BASE_URL": base_url,
        "ANTHROPIC_AUTH_TOKEN": os.environ.get("FLYX_KEY") or "flyx",
        "API_TIMEOUT_MS": "600000",
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(context),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max(1, min(128000, context // 2))),
        "CLAUDE_CODE_MODEL_CAPABILITIES": "-mid_conv_system",
        "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1",
        # No update checks or telemetry: the trace holds the session's own requests.
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }}


def claude_command(claude: str, settings_file: Path, session: str, first: bool, permission_mode: str, extra):
    cmd = [claude, "-p", "--settings", str(settings_file), "--strict-mcp-config", "--permission-mode", permission_mode]
    cmd += ["--session-id", session] if first else ["--resume", session]
    return cmd + list(extra)


def record(a):
    cache = cache_root(a.cache)
    fetch(cache, a.sha, [a.prompt])
    turns = session_prompts(cache, a.sha, a.prompt)[: a.turns or None]
    claude = shutil.which(a.claude) or a.claude
    model, context = served_model(a.upstream)
    sandbox = make_sandbox(a.flyx_commit, a.sandbox)
    proxy, thread = record_proxy.start(a.upstream, a.out)
    fd, name = tempfile.mkstemp(prefix="flyx-claude-", suffix=".json")
    os.close(fd)  # written and removed by name (Windows refuses to remove a file still open)
    settings_file = Path(name)
    try:
        settings_file.write_text(json.dumps(claude_settings(model, context, proxy.url)), encoding="utf-8")
        session = str(uuid.uuid4())
        for i, text in enumerate(turns):
            print(f"turn {i + 1}/{len(turns)}: {text.splitlines()[-1][:100]}", flush=True)
            cmd = claude_command(claude, settings_file, session, i == 0, a.permission_mode, a.claude_arg or [])
            # The prompt goes on stdin: a library file is longer than a Windows command line can safely carry.
            done = subprocess.run(cmd, input=text, text=True, encoding="utf-8", cwd=sandbox, capture_output=True)
            if done.stdout:
                print(done.stdout.rstrip()[-2000:], flush=True)
            if done.returncode != 0:
                raise SystemExit(f"claude exited {done.returncode}: {done.stderr.strip()[-2000:]}")
        proxy.trace.wait_for(proxy.trace.next_turn)
    finally:
        proxy.shutdown()
        proxy.server_close()
        proxy.trace.close()
        settings_file.unlink(missing_ok=True)
        if not a.keep_sandbox and not a.sandbox:
            shutil.rmtree(sandbox, ignore_errors=True)
    kinds = {}
    for r in proxy.trace.records:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"recorded {len(proxy.trace.records)} requests to {a.out}: {kinds}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the manifest's prompts")
    f = sub.add_parser("fetch", help="download the manifest's prompts into the cache")
    r = sub.add_parser("record", help="record a Claude Code session on one prompt in a sandbox")
    for p in (f, r):
        p.add_argument("--sha", default=PINNED_SHA, help=f"the library's commit (default {PINNED_SHA[:12]})")
        p.add_argument("--cache", help="the prompt cache (outside the repository)")
    f.add_argument("names", nargs="*", help="prompts to fetch (default all): " + ", ".join(MANIFEST))
    r.add_argument("--prompt", required=True, choices=sorted(MANIFEST))
    r.add_argument("--upstream", required=True, help="the flyx server, e.g. http://127.0.0.1:8080")
    r.add_argument("--out", required=True, help="the trace (JSONL), appended to")
    r.add_argument("--flyx-commit", default="HEAD", help="the commit the sandbox checks out (default HEAD)")
    r.add_argument("--sandbox", help="clone into this directory (kept) instead of a temporary one")
    r.add_argument("--keep-sandbox", action="store_true", help="keep the temporary sandbox")
    r.add_argument("--turns", type=int, default=0, help="the first N user turns only (default all)")
    r.add_argument("--permission-mode", default="acceptEdits",
                   help="Claude Code's --permission-mode in the sandbox (default acceptEdits)")
    r.add_argument("--claude", default="claude", help="the Claude Code program")
    r.add_argument("--claude-arg", action="append", help="another argument for claude (repeatable)")
    a = ap.parse_args(argv)
    if a.command == "list":
        for name, entry in MANIFEST.items():
            print(f"{name:18s} {entry['file']:28s} {entry['task'][:70]}...")
        return 0
    if a.command == "fetch":
        if unknown := [n for n in a.names if n not in MANIFEST]:
            ap.error(f"unknown prompts {unknown}: choose from {', '.join(MANIFEST)}")
        fetch(cache_root(a.cache), a.sha, a.names or None)
        return 0
    return record(a)


if __name__ == "__main__":
    sys.exit(main())
