# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""How many real tasks a running server's model gets right: HumanEval's programs run against their tests, GSM8K's
answers compared with the set's, each task asked on its own or after a long text, and what it recalls of that text.

    python -I bench/quality/tasks.py HF_DIR [--url URL] [--limit N] [--after FILE] [--json OUT.json] [--ref OUT.json]

HF_DIR holds the datasets as `hf download --repo-type dataset` writes them, one directory each: openai/gsm8k (gsm8k/,
config main) and openai/openai_humaneval (openai_humaneval/). Each set's first N test tasks go to /v1/chat/completions
one at a time, greedy, thinking off. --after gives FILE's text as the system message before every task, whose end
servers keep the state of, so it is prefilled once and every answer is written at that depth of the context. It also
adds a set, recall: STATIONS lines that differ in a number and a code alone, spread evenly through the text, each code
asked for on its own. --ref compares with an earlier run's --json, task by task: a precision setting is no worse on a
set when the tasks only it gets wrong are as few as the ones only it gets right (the sign test's p is printed).

This runs the programs the model writes, each in its own process with a time limit and no other isolation: run it on a
machine that holds nothing you would miss. Needs pyarrow.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import urllib.request

MATH = "\nPlease reason step by step, and put your final answer within \\boxed{}."
CODE = "Write a solution to the following problem and make sure that it passes the tests:\n```python\n%s\n```"

STATIONS = 64


def with_stations(text: str) -> tuple[str, list[dict]]:
    """The text with a line for every station, and the stations: a number and its code."""
    codes = random.Random(7).sample(range(100000, 1000000), STATIONS)
    numbers = random.Random(8).sample(range(100, 1000), STATIONS)
    stations = [{"station": n, "code": c} for n, c in zip(numbers, codes)]
    parts, at = [], 0
    for i, s in enumerate(stations):
        cut = text.find("\n", len(text) * (2 * i + 1) // (2 * STATIONS)) + 1 or len(text)
        parts += [text[at:cut], f"// NOTE: the access code of station {s['station']} is {s['code']}.\n"]
        at = cut
    return "".join(parts) + text[at:], stations


def rows(pattern: str, limit: int) -> list[dict]:
    import pyarrow.parquet as pq
    found = sorted(glob.glob(pattern, recursive=True))
    if not found:
        raise SystemExit(f"nothing matches {pattern}")
    return pq.read_table(found[0]).to_pylist()[:limit]


def number(text: str) -> float | None:
    found = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return float(found[-1].replace(",", "")) if found else None


def math_right(task: dict, reply: str) -> bool:
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", reply)
    want = number(task["answer"].split("####")[-1])
    got = number(boxed[-1] if boxed else reply)
    return got is not None and want is not None and abs(got - want) < 1e-6


def code_right(task: dict, reply: str) -> bool:
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", reply, re.S)
    if not blocks:
        return False
    # The task's own text first: its imports and helper functions, which an answer may leave out.
    entry = task["entry_point"]
    body = next((b for b in blocks if f"def {entry}" in b), blocks[0])
    program = f"{task['prompt']}\n    pass\n\n{body}\n\n{task['test']}\n\ncheck({entry})\n"
    with tempfile.TemporaryDirectory() as cwd:
        try:
            done = subprocess.run([sys.executable, "-I", "-"], input=program.encode(), cwd=cwd, timeout=20,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False
    return done.returncode == 0


def ask(url: str, system: str, text: str, most: int) -> tuple[str, dict]:
    messages = [{"role": "system", "content": system}] if system else []
    body = {"messages": messages + [{"role": "user", "content": text}], "temperature": 0, "max_tokens": most,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        reply = json.load(r)
    return reply["choices"][0]["message"]["content"] or "", reply.get("usage", {})


def sign_test(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("hf")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--after", help="a text file put before every task")
    ap.add_argument("--json", help="write every task's reply and whether it is right")
    ap.add_argument("--ref", help="an earlier run's --json to compare with")
    a = ap.parse_args()

    before, sets = "", []
    if a.after:
        with open(a.after, encoding="utf-8") as f:
            text, stations = with_stations(f.read())
        before = text + "\n\nThat was reference material. Each message from the user is a separate task."
        sets.append(("recall", stations,
                     lambda t: f"What is the access code of station {t['station']}, given in a note in the reference "
                               "material? Reply with the code alone.",
                     lambda t, reply: re.findall(r"\d+", reply) == [str(t["code"])]))
    ref = {}
    if a.ref:
        with open(a.ref, encoding="utf-8") as f:
            ref = {(t["set"], t["id"]): t["right"] for t in json.load(f)["tasks"]}

    sets += [("humaneval", rows(f"{a.hf}/openai_humaneval/**/test-*.parquet", a.limit),
              lambda t: CODE % t["prompt"].rstrip(), code_right),
             ("gsm8k", rows(f"{a.hf}/gsm8k/main/test-*.parquet", a.limit), lambda t: t["question"] + MATH, math_right)]
    out = []
    for name, tasks, question, right in sets:
        mine = []
        for i, task in enumerate(tasks):
            reply, usage = ask(a.url, before, question(task), 1024)
            mine.append({"set": name, "id": i, "right": right(task, reply), "reply": reply, "usage": usage})
        out += mine
        line = f"{name}: {sum(t['right'] for t in mine)} of {len(mine)} right"
        if ref:
            pairs = [(t["right"], ref[name, t["id"]]) for t in mine if (name, t["id"]) in ref]
            only, lost = sum(m and not r for m, r in pairs), sum(r and not m for m, r in pairs)
            line += (f"; the reference {sum(r for _, r in pairs)} of {len(pairs)}, only this {only}, "
                     f"only the reference {lost}, p {sign_test(only, lost):.2f}")
        print(line, flush=True)
        if a.json:
            with open(a.json, "w", encoding="utf-8", newline="\n") as f:
                json.dump({"after": a.after, "tasks": out}, f, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
