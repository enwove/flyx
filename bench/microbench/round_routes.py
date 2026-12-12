# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The routes of real decode rows for `cuda_bench roundexp`: the experts the rows of a reply take, by MoE layer.

    flyx serve MODEL --no-spec --sessions 1 --gpu-experts N --backend-opt expert_path=mapped \\
        --backend-opt expert_profile=DIR
    python -I bench/microbench/round_routes.py --url http://127.0.0.1:8080 --profile DIR --out ROUTES.txt \\
        [--limit 8] [--depths 64,128] [--windows 1,2,3,4,6,8] [--prefix TEXT] SET.jsonl ...

A server whose layers each keep some experts in host memory (N under a layer's experts: 71 of Inkling-2-Mini's
128) counts every decode row's routes per MoE layer and merges the counts into DIR/v2-*.bin at each request's end.
This client sends one prompt at a time (each SET's lines {"question": ...}, as bench/prompts and
bench/prompts/eval_sets.py write them; greedy, thinking on, so a prompt gives the same tokens every time) with
max_tokens = depth and then depth + w for every w of --windows, and takes what each request added to the counts: a
request of depth + w tokens less the one of depth tokens is the routes of the w decode rows after row `depth` of
that reply, a window.  n sessions' windows of w rows are what a round of n sessions x w rows routes to.  A set gives
its first --limit prompts whose replies are long enough for every window.

ROUTES.txt: a line `windows N top T experts E`, then N lines `set depth prompt w layer e e ...`: the set (its place
among the SETs), the depth (its place in --depths), the prompt (its place among the set's kept ones), the window's
rows w, the layer (the MoE layers in the model's order) and w * T experts, row after row.  The counts do not say
which row took which expert: an expert of c routes goes to the c rows that hold the fewest so far, which is all a
round's expert GEMMs see of the routes (how many pairs each expert has).  Only the layers a row visits once are
written: a looped layer's counts hold its visits together.
"""
import argparse
import glob
import json
import os
import struct
import sys
import time
import urllib.request


def read_profile(folder):
    """The profile's layers [(gate, down)] and their counts, or (None, None) while there is no whole file."""
    files = sorted(glob.glob(os.path.join(folder, "v2-*.bin")))
    if not files:
        return None, None
    with open(files[0], "rb") as f:
        blob = f.read()
    if len(blob) < 32:
        return None, None
    magic, version, count, _ = struct.unpack_from("<8sIIQ", blob)
    if (magic, version) != (b"FLYXEXP1", 2):
        raise SystemExit(f"{files[0]} is not a version 2 expert profile")
    layers, counts, at = [], [], 24
    for _ in range(count):
        gate, down, n, _ = struct.unpack_from("<iiII", blob, at)
        counts.append(list(struct.unpack_from(f"<{n}Q", blob, at + 16)))
        layers.append((gate, down))
        at += 16 + 8 * n
    return layers, counts


def signature(folder):
    files = sorted(glob.glob(os.path.join(folder, "v2-*.bin")))
    if not files:
        return None
    try:
        s = os.stat(files[0])
    except OSError:
        return None
    return s.st_mtime_ns, s.st_size, s.st_ino


def ask(args, question, max_tokens):
    """One reply of max_tokens tokens; the counts once the server has merged the request's routes."""
    body = {"model": args.model, "messages": [{"role": "user", "content": args.prefix + question}],
            "max_tokens": max_tokens, "temperature": 0, "top_p": 1, "seed": 4242, "stream": False,
            "reasoning_effort": "high"}
    before = signature(args.profile)
    request = urllib.request.Request(args.url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as r:
        reply = json.load(r)
    usage, choice = reply.get("usage") or {}, (reply.get("choices") or [{}])[0]
    start = time.time()
    while signature(args.profile) == before and time.time() - start < args.wait:
        time.sleep(0.01)
    merged = signature(args.profile) != before
    time.sleep(0.02)
    _, counts = read_profile(args.profile)
    whole = merged and choice.get("finish_reason") == "length" and usage.get("completion_tokens") == max_tokens
    return whole, counts


def difference(a, b):
    return [[x - y for x, y in zip(la, lb)] for la, lb in zip(a, b)]


def rows_of(counts, w, top):
    """w rows of `top` experts each from a window's counts of one layer: an expert goes to the emptiest rows."""
    rows = [[] for _ in range(w)]
    for e in sorted(range(len(counts)), key=lambda e: (-counts[e], e)):
        c = counts[e]
        if c > w:
            raise SystemExit(f"an expert with {c} routes in a window of {w} rows")
        for r in sorted(range(w), key=lambda r: (len(rows[r]), r))[:c]:
            rows[r].append(e)
    if any(len(r) != top for r in rows):
        raise SystemExit(f"a window's rows of {[len(r) for r in rows]} experts, not {top} each")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--profile", required=True, help="the server's expert_profile directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="flyx")
    ap.add_argument("--limit", type=int, default=8, help="prompts a set")
    ap.add_argument("--depths", default="64,128", help="decode rows before a window")
    ap.add_argument("--windows", default="1,2,3,4,6,8", help="rows of a window")
    ap.add_argument("--prefix", default="", help="text in front of every question")
    ap.add_argument("--wait", type=float, default=6.0, help="seconds to wait for a request's routes in the profile")
    ap.add_argument("sets", nargs="+")
    args = ap.parse_args()
    depths = [int(x) for x in args.depths.split(",")]
    widths = [int(x) for x in args.windows.split(",")]

    # The first requests write the profile; every later one is read against the request before it.
    layers = previous = None
    for tokens in (8, 12, 16):
        _, previous = ask(args, "Say hello in one short sentence.", tokens)
        layers, _ = read_profile(args.profile)
        if layers:
            break
    if not layers:
        raise SystemExit(f"no expert profile in {args.profile}: is the server's expert_path mapped, with experts "
                         "in host memory?")
    count = len(layers)

    kept = []    # (set, depth, prompt, w) -> the window's counts by layer
    totals = [0] * count
    for si, path in enumerate(args.sets):
        with open(path, encoding="utf-8") as f:
            questions = [json.loads(line)["question"] for line in f if line.strip()]
        took = []
        for qi, question in enumerate(questions):
            if len(took) == args.limit:
                break
            windows, whole = {}, True
            for di, depth in enumerate(depths):
                added = {}
                for w in [0] + widths:
                    ok, counts = ask(args, question, depth + w)
                    if counts is not None:
                        added[w] = difference(counts, previous)
                        previous = counts
                    whole = whole and ok and counts is not None
                    if not whole:
                        break
                if not whole:
                    break
                for layer in range(count):
                    totals[layer] += sum(added[0][layer])
                for w in widths:
                    windows[(di, w)] = difference(added[w], added[0])
            if not whole:
                print(f"{path}: prompt {qi} skipped (a reply shorter than a window's end, or no routes merged)",
                      flush=True)
                continue
            for (di, w), c in windows.items():
                kept.append(((si, di, len(took), w), c))
            took.append(qi)
        if len(took) != args.limit:
            raise SystemExit(f"{path}: {len(took)} prompts with every window, not {args.limit}")
        print(f"{path}: prompts {took}", flush=True)

    # A layer's visits a row: its routes over those of the layer with the fewest.  The model's order: by the gate
    # weights' index.
    least = min(t for t in totals if t > 0)
    order = sorted(range(count), key=lambda l: layers[l][0])
    visits = [round(totals[l] / least) for l in order]
    experts = len(kept[0][1][0])
    once = [p for p in range(count) if visits[p] == 1]
    top = sum(kept[0][1][order[once[0]]]) // kept[0][0][3]
    lines = []
    for (si, di, qi, w), c in sorted(kept, key=lambda k: k[0]):
        for p in once:
            window = c[order[p]]
            if min(window) < 0 or sum(window) != top * w:
                raise SystemExit(f"set {si} depth {depths[di]} prompt {qi}: {sum(window)} routes in {w} rows of layer "
                                 f"{p}, not {top} a row")
            rows = rows_of(window, w, top)
            lines.append(f"{si} {di} {qi} {w} {p} " + " ".join(str(e) for row in rows for e in row))
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"windows {len(lines)} top {top} experts {experts}\n")
        f.write("\n".join(lines) + "\n")
    print(f"{args.out}: {len(lines)} windows of {len(args.sets)} sets x {len(depths)} depths x {args.limit} prompts x "
          f"rows {widths}; {top} of {experts} experts a row; layers a row visits once: {once}; visits by layer: "
          f"{visits}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
