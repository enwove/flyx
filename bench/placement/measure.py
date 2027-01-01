# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""What a request costs at each expert split and prefill pass width, and what moving between splits costs.

The inputs of simulate.py.  For one model on one GPU:

1. A default load (`flyx bench -v`) gives the split the load picks (R0: resident experts a layer, prefill pass width)
   and the timed residency moves its request-plan seed makes (`set_expert_residency` down and back).
2. A grid of fixed splits (`--gpu-experts E --prefill-chunk W --plan-switch off --strict`), each running two
   documents (long prompt) and two chats (short prompt), 256 tokens each: prefill time, and decode time a token after
   a long and after a short prompt.  A split the GPU cannot hold is recorded as refused.

The prompts are this repository's own documentation (README.md, docs/*.md, docs/design/*.md), so the routing is
the same on every machine.

    python bench/placement/measure.py --flyx build/bin/flyx --model Inkling-2-Mini-UD-IQ2_XXS.gguf \
        --out results/local [--budget-gb 4.7]

--budget-gb pins the VRAM flyx may use (--vram-reserve: what the GPU has free at each load, less the budget): it
emulates a smaller card on a larger one, and keeps a desktop's changing use out of the comparison.
"""
import argparse, json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHAT_TOPICS = ["how a CPU cache works", "the history of the printing press"]


def corpus():
    names = ["README.md"]
    for d in ("docs", "docs/design"):
        names += sorted(f"{d}/{f}" for f in os.listdir(os.path.join(ROOT, d)) if f.endswith(".md"))
    return "\n\n".join(open(os.path.join(ROOT, n), encoding="utf-8").read() for n in names)


def write_prompts(path, doc_chars):
    text = corpus()
    with open(path, "w", encoding="utf-8") as fh:
        for k in range(2):
            doc = text[k * doc_chars:(k + 1) * doc_chars]
            question = f"[doc {k}]\n{doc}\n\nSummarize the text above in three sentences."
            fh.write(json.dumps({"question": question}) + "\n")
        for topic in CHAT_TOPICS:
            fh.write(json.dumps({"question": f"Write a long, detailed essay explaining {topic}."}) + "\n")


def free_gb():  # in flyx's GB (10^9 bytes), as --vram-reserve takes them
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0]) * 2**20 / 1e9


def load_args(a):
    """The options every load takes.  The VRAM budget is pinned at each load: what a desktop leaves free moves
    between loads, and a load given more room picks another split and K/V placement."""
    args = ["--no-spec", "--ctx", str(a.ctx)]
    if a.budget_gb:
        args += ["--vram-reserve", f"{max(0.0, free_gb() - a.budget_gb):.2f}"]
    return args


def run(cmd, log):
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    return rc, time.time() - t0


MOVED = re.compile(r"(\d+) expert pages moved for (\d+) resident experts a layer in ([\d.]+) ms")
PLANS_ON = re.compile(r"per-request plans on: (\d+) of (\d+) experts a layer resident")
BASE_WIDTH = re.compile(r"for prefill passes of (\d+) rows")


def default_load(a, out):
    log = os.path.join(out, "default_load.log")
    rc, _ = run([a.flyx, "bench", a.model, "-v", "-n", "16"] + load_args(a), log)
    text = open(log, encoding="utf-8", errors="replace").read()
    if rc != 0:
        sys.exit(f"default load failed: see {log}")
    on, width = PLANS_ON.search(text), BASE_WIDTH.search(text)
    if not on:
        sys.exit(f"no expert offload at this budget (every expert fits, or plans off): see {log}")
    r0, n_experts = int(on.group(1)), int(on.group(2))
    # The seed's moves come in pairs: down to a split, then back to the load's.
    moves, at = [], None
    for pages, to, ms in MOVED.findall(text):
        pages, to, ms = int(pages), int(to), float(ms)
        if at is not None and to != at:
            moves.append({"from": at, "to": to, "pages": pages, "ms": ms})
        at = to
    down = [m for m in moves if m["to"] < m["from"]]
    up = [m for m in moves if m["to"] > m["from"]]
    per = lambda ms: sum(m["ms"] for m in ms) / max(1, sum(abs(m["from"] - m["to"]) for m in ms))
    return {"experts": r0, "n_experts": n_experts, "width": int(width.group(1)) if width else 1024,
            "moves": moves, "down_ms_per_expert": per(down) if down else None,
            "up_ms_per_expert": per(up) if up else None}


def grid(r0, base):
    experts = sorted({r0, round(r0 * 0.75), r0 // 2, r0 // 4, 8, 0} & set(range(r0 + 1)), reverse=True)
    widths = sorted({base * k for k in (1, 2, 4, 8) if base * k <= 8192} | {base})
    return [(e, w) for e in experts for w in widths]


def measure_state(a, out, prompts, e, w):
    tag = f"e{e}_w{w}"
    rec_path = os.path.join(out, tag + ".json")
    cmd = [a.flyx, "bench", a.model, "--prompts", prompts, "-n", "256", "--ignore-eos", "--plan-switch", "off",
           "--strict", "--gpu-experts", str(e), "--prefill-chunk", str(w), "--json", rec_path]
    rc, secs = run(cmd + load_args(a), os.path.join(out, tag + ".log"))
    if rc != 0 or not os.path.exists(rec_path):
        return {"experts": e, "width": w, "refused": True}
    p = json.load(open(rec_path))["prompts"]
    doc = [x for x in p if x["prompt_tokens"] > 1000]
    chat = [x for x in p if x["prompt_tokens"] <= 1000]
    mean = lambda xs: sum(xs) / len(xs)
    per_token = lambda xs: mean([x["decode_ms"] / (x["new_tokens"] - 1) for x in xs])
    return {"experts": e, "width": w, "refused": False, "seconds": secs,
            "doc_L": mean([x["prompt_tokens"] for x in doc]),
            "doc_prefill_ms": mean([x["prefill_ms"] for x in doc]),
            "chat_L": mean([x["prompt_tokens"] for x in chat]),
            "chat_prefill_ms": mean([x["prefill_ms"] for x in chat]),
            "dec_long_ms": per_token(doc), "dec_short_ms": per_token(chat)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flyx", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--doc-chars", type=int, default=44000, help="a document's characters (~17K tokens)")
    ap.add_argument("--budget-gb", type=float, help="emulate a card with this much VRAM free for flyx")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    prompts = os.path.join(a.out, "prompts.jsonl")
    write_prompts(prompts, a.doc_chars)
    r0 = default_load(a, a.out)
    print(f"R0: {r0['experts']} of {r0['n_experts']} experts a layer, {r0['width']}-row passes; moves "
          f"{r0['down_ms_per_expert']} ms down / {r0['up_ms_per_expert']} ms up an expert a layer", flush=True)
    states = []
    for e, w in grid(r0["experts"], r0["width"]):
        st = measure_state(a, a.out, prompts, e, w)
        states.append(st)
        print(f"  {e:4d} experts {w:5d} rows: " + ("refused" if st["refused"] else
              f"prefill {st['doc_L']:.0f} tok {st['doc_prefill_ms']:8.0f} ms, decode {st['dec_long_ms']:5.1f} / "
              f"{st['dec_short_ms']:5.1f} ms a token"), flush=True)
    dev = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,pcie.link.gen.current,"
                          "pcie.link.width.current", "--format=csv,noheader"], capture_output=True, text=True).stdout
    json.dump({"device": dev.strip(), "platform": sys.platform, "model": os.path.basename(a.model), "ctx": a.ctx,
               "budget_gb": a.budget_gb, "r0": r0, "states": states},
              open(os.path.join(a.out, "costs.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
