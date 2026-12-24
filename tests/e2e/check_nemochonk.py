# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""NemoChonk (Mistral 5) on its published files: the steps below, each one's commands, then one table.  It needs a GPU,
llama.cpp's binaries and the files.

    python tests/e2e/check_nemochonk.py --bin BUILD/bin --llama LLAMA/build/bin --work DIR \
        --model Nano-MXFP4.gguf --mtp mtp-Nano-MXFP4.gguf --mmproj mmproj-Nano-Q8_0.gguf --images DIR \
        --texts bench/quality/texts/*.txt --long-texts LONG.txt ... --llama-src LLAMA \
        [--steps kl chunked mtp precision speed vision scans compare] [--index32-bin BUILD32/bin] \
        [--base-bin BASE/bin] [--qwen Qwen3.5-4B.gguf --main-bin MAIN/bin] [--llama-args "-ngl 99 --n-cpu-moe 24"]
    python tests/e2e/check_nemochonk.py --bin ... --llama ... --work DIR --model Flash-MXFP4.gguf \
        --mtp mtp-Flash-MXFP4.gguf --texts bench/quality/texts/{code_py,design_en,models_en,zh}.txt \
        --steps flash scans

Every command line and its output go to WORK/<step>/<name>.log.  The table has a row a number: the step, what it
measured, the number, its bar, and ok, FAIL, recorded (no bar: the number goes to the docs) or not run (why: an input it
needs was not given).  ALL OK when no row failed.  Both engines run at their defaults unless a step says otherwise;
--llama-args go after every llama.cpp command (-ngl 99, and --n-cpu-moe N where the model does not fit).  llama.cpp's
references (kl, vision, flash) run its experts on the CPU, prompt batches included (-cmoe --no-op-offload after them):
its CUDA MXFP4 experts take 4-bit activations, whose own KL against that path (0.038 on Nano) is past kl's bar.

kl         KL against llama.cpp: for each --texts file, llama-perplexity -m MODEL -f TEXT -c 512 --chunks C
           (--llama-chunks, default 2: 510 positions a text) --kl-divergence-base WORK/kl/<text>.kld -cmoe
           --no-op-offload, then one kld MODEL --ref-llama-cpp ... over them all.  Bars: mean KL D(llama.cpp || flyx)
           <= 0.01, p99 <= 0.1, the same top-1 >= 97%.  Each text at least 2 x 512 tokens long.
chunked    prefill in passes of 64 rows against the default's: kld MODEL --text (the --texts) --start S --tokens N
           --save (the default prefill, its automatic passes), then the same with --prefill-chunk 64 --save; every
           compared position's log-probabilities the default's bit for bit (numerics.md, class K: among passes of more
           than 16 rows, a row's result depends neither on where its pass ends nor, where the pass starts at a multiple
           of the prefill alignment, 32 with the chunked recurrence, on where it starts; a pass of 16 rows or fewer
           computes as a round does, with a round's kernels and other bits).  Where positions differ, their mean KL
           D(default || 64 rows) and the same top-1 are recorded.  S a multiple of 64.
mtp        the MTP: flyx bench MODEL --drafter-file MTP --prompts SET --limit P -n 256 --json on chat_short and
           code_short, greedy and seeded (--temperature 0.7 --top-p 0.95 --seed 7); plain (--no-spec), then MTP chains
           (--no-draft-trees) and MTP trees (--draft-trees): every prompt's tokens must be plain decoding's; tokens a
           round recorded, below 1.5 a FAIL.
precision  kld --save with --index32-bin's build and --ref with this one, on --long-texts at positions 8K and 32K: mean
           KL <= 1e-3.  --index32-bin is a build of this commit with one line changed: in models/nemochonk/nemochonk.cpp
           (NemoChonk::attention_block), `a.index_key_bits = 16;` made `a.index_key_bits = 32;` (float32 index
           keys; no option sets it).  llama.cpp's KL of binary16 K/V against float32 on the same file
           (llama-perplexity -c 8192 --chunks 1 -ctk f32 -ctv f32 --kl-divergence-base, then the default caches with
           --kl-divergence; a --long-texts file of 16K tokens or more): <= 1e-3.  llama.cpp's index-key cache type,
           read from --llama-src (the indexer's cache made with the attention's type_k, the context's, and that type's
           default): the model's 16 must be its default (GGML_TYPE_F16).
speed      flyx bench on moe_offload and code_short, -n 128, plain and MTP; prefill of prompt_6k.txt; llama-bench -fa 1
           -p 512 -n 128 -r 2: recorded.  --qwen with --main-bin: Qwen3.5-4B's decode with --main-bin's build and this
           one, the same flags, within 2%.
vision     llama-server MODEL --mmproj MMPROJ -c 8192 --reasoning-format none -cmoe --no-op-offload answers each
           --images file (PNG or JPEG) greedily (64 tokens, the top 20 log-probabilities a token), every image before
           flyx runs on any (the server stopped first: a card need not hold the model twice); kld --mmproj --image
           --text (that answer) --ctx 8192 --save teacher forces flyx on it, and the KL over llama.cpp's top 20 (both
           renormalized over those tokens) is computed here: mean <= 0.02, the same top-1 >= 95%.  The answer's tokens
           must be flyx's tokens of its text.  flyx run --image answers each image (a smoke test).  Images pre-sized to
           whole 28-pixel tiles (long side <= 1540), so neither engine resamples: llama.cpp takes each at its own size,
           and flyx's image budget at kld's context of 8192 (Engine::image_token_budget_for: 3080 tokens) takes up to
           1540 x 1540 whole.  kld's line an image must show its tokens at its own size, or the image is not compared
           (FAIL); the prompts' lengths in both engines are recorded.
flash      NemoChonk Flash: kl's KL on the texts given (four texts of 2 x 512 tokens or more at the default
           --llama-chunks 2: 4 x 510 positions), and flyx bench on code_short with --drafter none and --drafter mtp
           (which is faster, recorded).
scans      every MXFP4 block's E8M0 scale in MODEL, MTP and the --scan files is not 0xFF; the sidecar's token_embd and
           output equal to the trunk's (sha256).  A finding is recorded, not a failure: a load does not check the
           scales, and a sidecar whose token_embd or output differs loads, its MTP drafting with the trunk's.
compare    the speed step's flyx bench with --base-bin's build and this one, the change recorded (the change measured
           has a bar of its own; whether its kernels keep their bits is tools/compare_bits.py's).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "quality"))
from kld_save import read_kld_save  # noqa: E402

STEPS = ("kl", "chunked", "mtp", "precision", "speed", "vision", "flash", "scans", "compare")
# llama.cpp's reference runs: the experts on the CPU, prompt batches included.  Its CUDA MXFP4 experts take 4-bit
# activations, whose own KL against this path (0.038 on Nano) is past the kl step's bar.
LLAMA_EXACT = ["-cmoe", "--no-op-offload"]
GGML_MXFP4, MXFP4_BLOCK_BYTES = 39, 17  # a block: one E8M0 scale, then 32 four-bit values
SEEDED = ["--temperature", "0.7", "--top-p", "0.95", "--seed", "7"]
# The chunked step's passes: more than 16 rows (a prompt pass's kernels) and a multiple of the chunked recurrence's
# alignment (32), so that the default's bits are guaranteed (numerics.md, class K)
CHUNKED_ROWS = 64
# kld's totals line: positions, mean KL, p90, p99, the same top-1
KLD_ALL = re.compile(r"^all\s+(\d+) positions\s+KL mean\s+(-?[\d.]+)\s+p90\s+(-?[\d.]+)\s+p99\s+(-?[\d.]+)\s+"
                     r"same top-1\s+([\d.]+)%", re.M)
# kld --image's line an image: its tokens in the prompt, at its own size, and the prompt's length
KLD_IMAGE = re.compile(r"^image .+: (\d+) tokens \((\d+) at its own size\), prompt (\d+) tokens$", re.M)
# The vision step's context in both engines: flyx's image budget there (3080 tokens) takes Pixtral's largest image
# (1540 x 1540) whole
VISION_CTX = 8192


class StepFailed(Exception):
    pass


class Table:
    def __init__(self):
        self.rows: list[tuple[str, str, str, str, str]] = []

    def record(self, step: str, what: str, value: str, bar: str = "", result: str = "recorded"):
        self.rows.append((step, what, value, bar, result))
        print(f"[{step}] {what}: {value}" + (f" ({bar})" if bar else "") + f" {result}", flush=True)

    def held(self, step: str, what: str, value: str, bar: str, good: bool):
        self.record(step, what, value, bar, "ok" if good else "FAIL")

    def not_run(self, step: str, what: str, why: str):
        self.record(step, what, "-", "", f"not run ({why})")

    def show(self) -> bool:
        head = ("step", "what", "measured", "bar", "result")
        width = [max(len(r[i]) for r in self.rows + [head]) for i in range(5)]
        print()
        for row in [head, tuple("-" * w for w in width)] + self.rows:
            print("  ".join(cell.ljust(w) for cell, w in zip(row, width)).rstrip())
        ok = all(r[4] != "FAIL" for r in self.rows)
        print("ALL OK" if ok else "SOME CHECKS FAILED")
        return ok


class Runner:
    """Runs a step's commands: each command line and its output kept in WORK/<step>/<name>.log."""

    def __init__(self, work: Path, llama_args: list[str]):
        self.work, self.llama_args = work, llama_args

    def dir(self, step: str) -> Path:
        path = self.work / step
        path.mkdir(parents=True, exist_ok=True)
        return path

    def run(self, step: str, name: str, cmd: list, ok_codes=(0,)) -> str:
        cmd = [str(c) for c in cmd]
        log = self.dir(step) / f"{name}.log"
        print(f"[{step}] {shlex.join(cmd)}", flush=True)
        started = time.time()
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                              errors="replace")
        log.write_text(f"$ {shlex.join(cmd)}\n{proc.stdout}\nexit {proc.returncode} in {time.time() - started:.1f} s\n",
                       encoding="utf-8")
        if proc.returncode not in ok_codes:
            tail = "\n".join(proc.stdout.strip().splitlines()[-5:])
            raise StepFailed(f"{Path(cmd[0]).name} exited {proc.returncode} (see {log}): {tail}")
        return proc.stdout


def exe(directory: Path, name: str) -> Path:
    for candidate in (directory / name, directory / f"{name}.exe"):
        if candidate.is_file():
            return candidate
    raise StepFailed(f"no {name} in {directory}")


def kld_totals(text: str) -> dict:
    m = KLD_ALL.search(text)
    if not m:
        raise StepFailed("kld printed no totals line")
    return {"n": int(m[1]), "mean": float(m[2]), "p90": float(m[3]), "p99": float(m[4]), "top1": float(m[5])}


def bench_record(path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("error"):
        raise StepFailed(f"{path.name}: {record['error']}")
    return record


def bench(r: Runner, a, step: str, name: str, model: Path, prompts: Path, n: int, flags: list, binary: Path,
          limit: int = 0) -> dict:
    """flyx bench MODEL [--drafter-file MTP] --prompts PROMPTS -n N FLAGS --json: its record."""
    out = r.dir(step) / f"{name}.json"
    drafter = ["--drafter-file", a.mtp] if a.mtp and model == a.model else []
    r.run(step, name, [exe(binary, "flyx"), "bench", model, *drafter, "--prompts", prompts, "-n", n,
                       *(["--limit", limit] if limit else []), *flags, "--json", out])
    return bench_record(out)


# -- kl, flash: KL against llama.cpp


def kl_against_llama(r: Runner, a, t: Table, step: str, model: Path):
    if not a.texts:
        return t.not_run(step, "KL against llama.cpp", "no --texts")
    bases = []
    for text in a.texts:
        base = r.dir(step) / f"{text.stem}.kld"
        r.run(step, f"llama-perplexity-{text.stem}",
              [exe(a.llama, "llama-perplexity"), "-m", model, "-f", text, "-c", "512", "--chunks", a.llama_chunks,
               "--kl-divergence-base", base, *r.llama_args, *LLAMA_EXACT])
        bases.append(base)
    s = kld_totals(r.run(step, "kld", [exe(a.bin, "kld"), model] + [x for b in bases for x in ("--ref-llama-cpp", b)]))
    what = f"{len(bases)} texts, {s['n']} positions"
    t.held(step, f"mean KL D(llama.cpp || flyx), {what}", f"{s['mean']:.5f}", "<= 0.01", s["mean"] <= 0.01)
    t.held(step, "KL p99", f"{s['p99']:.5f}", "<= 0.1", s["p99"] <= 0.1)
    t.held(step, "the same top-1", f"{s['top1']:.2f}%", ">= 97%", s["top1"] >= 97.0)


def chunked(r: Runner, a, t: Table):
    step = "chunked"
    what = f"--prefill-chunk {CHUNKED_ROWS} against the default"
    if not a.texts:
        return t.not_run(step, what, "no --texts")
    if a.kld_start < CHUNKED_ROWS or a.kld_start % CHUNKED_ROWS:
        raise StepFailed(f"--kld-start {a.kld_start}: the chunked step prefills a multiple of {CHUNKED_ROWS} tokens")
    texts = [x for text in a.texts for x in ("--text", text)]
    common = [exe(a.bin, "kld"), a.model, *texts, "--start", a.kld_start, "--tokens", a.kld_tokens]
    default, chunks = r.dir(step) / "default.bin", r.dir(step) / f"chunk{CHUNKED_ROWS}.bin"
    r.run(step, "default", [*common, "--save", default])
    r.run(step, f"chunk{CHUNKED_ROWS}", [*common, "--prefill-chunk", CHUNKED_ROWS, "--save", chunks])
    (want_tokens, want), (got_tokens, got) = read_kld_save(default), read_kld_save(chunks)
    if not np.array_equal(want_tokens, got_tokens) or want.shape != got.shape:
        raise StepFailed(f"{default.name} and {chunks.name} hold other tokens or positions")
    want, got = want.reshape(-1, want.shape[-1]), got.reshape(-1, got.shape[-1])
    same = (want.view(np.uint32) == got.view(np.uint32)).all(axis=-1)
    t.held(step, f"{what}: positions whose log-probabilities are the default's bit for bit", f"{same.sum()} of "
           f"{len(same)}", "all", bool(same.all()))
    if not same.all():
        p, q = want[~same].astype(np.float64), got[~same].astype(np.float64)
        kl = (np.exp(p) * (p - q)).sum(axis=-1)
        top = (p.argmax(axis=-1) == q.argmax(axis=-1)).mean()
        t.record(step, "those positions: mean KL D(default || chunked), the same top-1", f"{kl.mean():.3g}, "
                 f"{100 * top:.2f}%")


# -- mtp: the MTP's output is plain decoding's


def mtp_as_plain(r: Runner, a, t: Table):
    step = "mtp"
    if not a.mtp:
        return t.not_run(step, "the MTP against plain decoding", "no --mtp")
    modes = {"MTP chains": ["--drafter", "mtp", "--no-draft-trees"],
             "MTP trees": ["--drafter", "mtp", "--draft-trees"]}
    for prompts in (a.prompts / "chat_short.jsonl", a.prompts / "code_short.jsonl"):
        for sampling, flags in (("greedy", []), ("seeded", SEEDED)):
            name = f"{prompts.stem}-{sampling}"
            plain = [p["ids"] for p in bench(r, a, step, f"{name}-plain", a.model, prompts, 256,
                                             flags + ["--no-spec"], a.bin, a.mtp_prompts)["prompts"]]
            for mode, mode_flags in modes.items():
                record = bench(r, a, step, f"{name}-{mode.replace(' ', '-')}", a.model, prompts, 256,
                               flags + mode_flags, a.bin, a.mtp_prompts)
                got = [p["ids"] for p in record["prompts"]]
                same = sum(x == y for x, y in zip(got, plain))
                t.held(step, f"{prompts.stem}, {sampling}, {mode}: prompts as plain decoding",
                       f"{same}/{len(plain)}", "all", same == len(plain) == len(got))
                per_round = record["tokens_per_round"]
                t.held(step, f"{prompts.stem}, {sampling}, {mode}: tokens a round", f"{per_round:.3f}",
                       ">= 1.5", per_round >= 1.5)


# -- precision: index keys and K/V in binary16


def precision(r: Runner, a, t: Table):
    step = "precision"
    if not a.index32_bin:
        t.not_run(step, "index keys 16 against 32", "no --index32-bin")
    elif not a.long_texts:
        t.not_run(step, "index keys 16 against 32", "no --long-texts")
    else:
        for depth in (8192, 32768):
            ref = r.dir(step) / f"index32-{depth}.bin"
            common = [a.model, *[x for text in a.long_texts for x in ("--text", text)], "--start",
                      depth - a.precision_tokens, "--tokens", a.precision_tokens, "--ctx", depth + 64]
            r.run(step, f"index32-{depth}", [exe(a.index32_bin, "kld"), *common, "--save", ref])
            s = kld_totals(r.run(step, f"index16-{depth}", [exe(a.bin, "kld"), *common, "--ref", ref]))
            t.held(step, f"index keys 16 against 32 at {depth // 1024}K: mean KL, {s['n']} positions",
                   f"{s['mean']:.6f}", "<= 1e-3", s["mean"] <= 1e-3)
    if not a.long_texts:
        t.not_run(step, "llama.cpp: binary16 K/V against float32", "no --long-texts")
    else:
        base = r.dir(step) / "llama-f32.kld"
        text = a.long_texts[0]
        perplexity = exe(a.llama, "llama-perplexity")
        r.run(step, "llama-f32", [perplexity, "-m", a.model, "-f", text, "-c", "8192", "--chunks", "1",
                                  "-ctk", "f32", "-ctv", "f32", "--kl-divergence-base", base, *r.llama_args])
        out = r.run(step, "llama-f16", [perplexity, "-m", a.model, "-c", "8192", "--chunks", "1",
                                        "--kl-divergence-base", base, "--kl-divergence", *r.llama_args])
        m = re.search(r"Mean\s+KLD:\s*(-?[\d.]+)", out)
        if not m:
            raise StepFailed("llama-perplexity printed no Mean KLD")
        t.held(step, f"llama.cpp: binary16 K/V against float32 at 8K ({text.name}), mean KLD", m[1], "<= 1e-3",
               float(m[1]) <= 1e-3)
    if not a.llama_src:
        return t.not_run(step, "llama.cpp's index-key cache type", "no --llama-src")
    read, why = llama_index_key_type(a.llama_src)
    if not read:
        return t.not_run(step, "llama.cpp's index-key cache type", f"{why}: read it by hand")
    t.held(step, "llama.cpp's index-key cache type, by default", read, "GGML_TYPE_F16 (the model's 16)",
           why == "GGML_TYPE_F16")


def call_arguments(text: str, call: str) -> list[str]:
    """The arguments of the first `call(` in C++ `text`, comments dropped, each stripped; [] where there is none."""
    at = text.find(call + "(")
    if at < 0:
        return []
    depth, args, part = 0, [], ""
    for ch in re.sub(r"/\*.*?\*/", "", text[at + len(call):], flags=re.S):
        depth += (ch == "(") - (ch == ")")
        if depth == 0 and ch == ")":
            return args + [part.strip()]
        if depth == 1 and ch == ",":
            args.append(part.strip())
            part = ""
        elif depth > 1 or ch != "(":
            part += ch
    return []


def llama_index_key_type(src: Path) -> tuple[str, str]:
    """llama.cpp's index-key cache type by default, read from its source at `src`: (what was read, the type), or ("",
    why) where the source does not say it in the shape read here.  The indexer's cache is made with the memory's
    attention type_k (llama-memory-hybrid-idx.cpp), which llama-model.cpp gives it from the context's type_k, whose
    default is llama_context_default_params' and common's cache_type_k (-ctk)."""
    def read(path: str) -> str:
        f = src / path
        return f.read_text(encoding="utf-8") if f.is_file() else ""

    idx = call_arguments(read("src/llama-memory-hybrid-idx.cpp"), "new llama_kv_cache")
    if idx[2:3] == ["hparams_idx"] and idx[3:4] and idx[3].startswith("GGML_TYPE_"):
        return f"{idx[3]}, the indexer's llama_kv_cache's own", idx[3]
    if idx[2:4] != ["hparams_idx", "type_k"]:
        return "", "the indexer's llama_kv_cache not made with hparams_idx and type_k"
    model = call_arguments(read("src/llama-model.cpp"), "new llama_memory_hybrid_idx")
    if model[2:3] != ["params.type_k"]:
        return "", "llama_memory_hybrid_idx not given the context's type_k"
    context = re.search(r"/\*\.type_k\s*=\*/\s*(GGML_TYPE_\w+)", read("src/llama-context.cpp"))
    common = re.search(r"ggml_type\s+cache_type_k\s*=\s*(GGML_TYPE_\w+)", read("common/common.h"))
    if not context or not common:
        return "", "no default type_k in llama-context.cpp or cache_type_k in common.h"
    if context[1] != common[1]:
        return f"llama_context_default_params' {context[1]}, common's {common[1]}", "two defaults"
    return f"the attention's type_k, {context[1]} by default (llama_context_default_params, common's -ctk)", context[1]


# -- speed, compare: decode speed


def decode_rates(r: Runner, a, step: str, binary: Path, tag: str = "") -> dict:
    """flyx bench on moe_offload and code_short, plain and MTP: {(set, mode): (tok/s, tokens a round)}."""
    out = {}
    for prompts in (a.prompts / "moe_offload.jsonl", a.prompts / "code_short.jsonl"):
        for mode, flags in (("plain", ["--no-spec"]), ("MTP", ["--drafter", "mtp"] if a.mtp else None)):
            if flags is None:
                continue
            record = bench(r, a, step, f"{prompts.stem}-{mode}{tag}", a.model, prompts, 128, flags, binary)
            out[(prompts.stem, mode)] = (record["decode_tok_s"], record["tokens_per_round"])
    return out


def speed(r: Runner, a, t: Table):
    step = "speed"
    for (prompts, mode), (tok_s, per_round) in decode_rates(r, a, step, a.bin).items():
        t.record(step, f"flyx decode, {prompts}, {mode}", f"{tok_s:.1f} tok/s, {per_round:.2f} tokens a round")
    long = r.dir(step) / "prompt_6k.jsonl"
    long.write_text(json.dumps({"question": (a.prompts / "prompt_6k.txt").read_text(encoding="utf-8")}) + "\n",
                    encoding="utf-8")
    first = bench(r, a, step, "prefill-6k", a.model, long, 1, ["--no-spec"], a.bin)["prompts"][0]
    rate = first["prompt_tokens"] * 1000 / max(first["prefill_ms"], 1e-9)
    t.record(step, f"flyx prefill, prompt_6k ({first['prompt_tokens']} tokens)",
             f"{rate:.0f} tok/s, {first['prefill_ms']:.0f} ms")
    text = r.run(step, "llama-bench", [exe(a.llama, "llama-bench"), "-m", a.model, "-fa", "1", "-p", "512", "-n",
                                       "128", "-r", "2", *r.llama_args])
    for test, value in re.findall(r"^\|.*\|\s*(pp512|tg128)\s*\|\s*([\d.]+)", text, re.M):
        t.record(step, f"llama-bench {test} ({shlex.join(r.llama_args)})", f"{value} tok/s")
    if not (a.qwen and a.main_bin):
        return t.not_run(step, "Qwen3.5-4B against main", "no --qwen and --main-bin")
    for mode, flags in (("plain", ["--no-spec"]), ("default drafter", [])):
        rates = [bench(r, a, step, f"qwen-{mode.replace(' ', '-')}-{which}", a.qwen, a.prompts / "code_short.jsonl",
                       128, flags, binary)["decode_tok_s"] for which, binary in (("main", a.main_bin), ("this", a.bin))]
        change = rates[1] / max(rates[0], 1e-9) - 1
        t.held(step, f"Qwen3.5-4B {mode}, code_short: this build against main",
               f"{rates[1]:.1f} against {rates[0]:.1f} tok/s ({change:+.1%})", "within 2%", abs(change) <= 0.02)


def compare(r: Runner, a, t: Table):
    step = "compare"
    if not a.base_bin:
        return t.not_run(step, "this build against --base-bin's", "no --base-bin")
    base = decode_rates(r, a, step, a.base_bin, "-base")
    this = decode_rates(r, a, step, a.bin, "-this")
    for key, (tok_s, _) in this.items():
        old = base[key][0]
        t.record(step, f"flyx decode, {key[0]}, {key[1]}: this build against the base",
                 f"{tok_s:.1f} against {old:.1f} tok/s ({tok_s / max(old, 1e-9) - 1:+.1%})", "the change's own bar")


# -- vision: against llama.cpp's top 20


def vision_kld_command(a, image: Path, answer: Path, tokens: int, saved: Path) -> list:
    """The vision step's kld run, at llama-server's context (VISION_CTX): kld's own default (2048) shrinks an image of
    more than 888 tokens, which llama.cpp takes whole."""
    return [exe(a.bin, "kld"), a.model, "--mmproj", a.mmproj, "--image", image, "--text", answer, "--prompt",
            a.vision_prompt, "--tokens", tokens, "--ctx", VISION_CTX, "--save", saved]


def kld_image(text: str) -> tuple[int, int, int]:
    """kld --image's line: the image's tokens in the prompt, its tokens at its own size, the prompt's length."""
    m = KLD_IMAGE.search(text)
    if not m:
        raise StepFailed("kld printed no image line")
    return int(m[1]), int(m[2]), int(m[3])


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url: str, body: dict, timeout: float = 600) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def vision(r: Runner, a, t: Table):
    step = "vision"
    if not (a.mmproj and a.images):
        return t.not_run(step, "vision against llama.cpp", "no --mmproj and --images")
    images = sorted(p for p in a.images.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not images:
        raise StepFailed(f"no images in {a.images}")
    port = free_port()
    log = (r.dir(step) / "llama-server.log").open("w", encoding="utf-8")
    server = subprocess.Popen([str(c) for c in [exe(a.llama, "llama-server"), "-m", a.model, "--mmproj", a.mmproj,
                                                "--port", port, "-c", VISION_CTX, "--reasoning-format", "none",
                                                *r.llama_args, *LLAMA_EXACT]], stdout=log, stderr=subprocess.STDOUT)
    replies = {}
    kls, same, positions = [], 0, 0
    try:
        for _ in range(900):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                    if response.status == 200:
                        break
            except OSError:
                if server.poll() is not None:
                    raise StepFailed(f"llama-server exited {server.returncode} (see {log.name})")
            time.sleep(2)
        else:
            raise StepFailed("llama-server did not come up in 30 minutes")
        for image in images:
            data = base64.b64encode(image.read_bytes()).decode("ascii")
            kind = "jpeg" if image.suffix.lower() in (".jpg", ".jpeg") else image.suffix.lower()[1:]
            reply = post(f"http://127.0.0.1:{port}/v1/chat/completions", {
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64,{data}"}},
                    {"type": "text", "text": a.vision_prompt}]}],
                "max_tokens": 64, "temperature": 0, "logprobs": True, "top_logprobs": 20})
            (r.dir(step) / f"{image.stem}.llama.json").write_text(json.dumps(reply), encoding="utf-8")
            replies[image] = reply
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()
    for image, reply in replies.items():  # the server gone, so that both models never share the GPU
        entries = reply["choices"][0]["logprobs"]["content"]
        if reply["choices"][0]["finish_reason"] == "stop":
            entries = entries[:-1]  # the end token, which the answer's text does not hold
        answer = r.dir(step) / f"{image.stem}.txt"
        answer.write_text(reply["choices"][0]["message"]["content"], encoding="utf-8", newline="")
        ids = [e["id"] for e in entries]
        saved = r.dir(step) / f"{image.stem}.bin"
        taken, own, prompt = kld_image(r.run(step, f"kld-{image.stem}",
                                             vision_kld_command(a, image, answer, len(ids) - 1, saved)))
        t.record(step, f"{image.name}: prompt tokens, flyx / llama.cpp",
                 f"{prompt} / {reply.get('usage', {}).get('prompt_tokens', '-')}")
        t.held(step, f"{image.name}: flyx's image tokens of its own size's", f"{taken} of {own}", "all",
               taken == own)
        if taken != own:  # flyx shrank it: another image than llama.cpp's
            continue
        tokens, rows = read_kld_save(saved)
        if len(tokens) != 1:
            raise StepFailed(f"{saved}: {len(tokens)} texts, one expected")
        tokens, rows = tokens[0].tolist(), rows[0]
        if tokens != ids:
            t.held(step, f"{image.name}: flyx's tokens of llama.cpp's answer", "other tokens", "llama.cpp's",
                   False)
            continue
        # row k: flyx's distribution after token k; llama.cpp's entry k + 1 the distribution its token k + 1
        # came from
        for k, row in enumerate(rows):
            top = entries[k + 1]["top_logprobs"]
            p = np.exp(np.array([e["logprob"] for e in top], dtype=np.float64))
            q = np.exp(np.array([row[e["id"]] for e in top], dtype=np.float64))
            p, q = p / p.sum(), q / q.sum()
            kls.append(float(np.sum(p * (np.log(p) - np.log(q)))))
            same += int(np.argmax(row)) == top[0]["id"]
            positions += 1
        smoke = r.run(step, f"run-{image.stem}", [exe(a.bin, "flyx"), "run", a.model, "--mmproj", a.mmproj,
                                                  "--image", image, "-p", a.vision_prompt, "-n", "32"])
        t.held(step, f"{image.name}: flyx run --image answers", f"{len(smoke.strip())} characters", "some",
               bool(smoke.strip()))
    if positions:
        mean = sum(kls) / positions
        t.held(step, f"top-20 KL D(llama.cpp || flyx), {positions} positions of {len(images)} images",
               f"{mean:.5f}", "<= 0.02", mean <= 0.02)
        t.held(step, "the same top-1", f"{100 * same / positions:.2f}%", ">= 95%", same >= 0.95 * positions)


# -- flash: NemoChonk Flash


def flash(r: Runner, a, t: Table):
    step = "flash"
    kl_against_llama(r, a, t, step, a.model)
    rates = {}
    for drafter in ("none", "mtp"):
        if drafter == "mtp" and not a.mtp:
            t.not_run(step, "flyx decode with --drafter mtp", "no --mtp")
            continue
        record = bench(r, a, step, f"code_short-{drafter}", a.model, a.prompts / "code_short.jsonl", 128,
                       ["--drafter", drafter], a.bin)
        rates[drafter] = record["decode_tok_s"]
        t.record(step, f"flyx decode, code_short, --drafter {drafter}",
                 f"{record['decode_tok_s']:.1f} tok/s, {record['tokens_per_round']:.2f} tokens a round")
    if len(rates) == 2:
        t.record(step, "the faster drafter on this machine", "mtp" if rates["mtp"] > rates["none"] else "none")


# -- scans: the files


def scans(r: Runner, a, t: Table):
    step = "scans"
    import gguf

    files = [f for f in [a.model, a.mtp, *a.scan] if f]
    readers = {}
    for f in files:
        reader = readers[f] = gguf.GGUFReader(str(f))
        bad = blocks = 0
        for tensor in reader.tensors:
            if int(tensor.tensor_type) != GGML_MXFP4:
                continue
            raw = np.asarray(reader.data[tensor.data_offset:tensor.data_offset + tensor.n_bytes])
            scales = raw.reshape(-1, MXFP4_BLOCK_BYTES)[:, 0]
            blocks += len(scales)
            bad += int(np.count_nonzero(scales == 0xFF))
        if blocks == 0:
            t.record(step, f"{f.name}: MXFP4 blocks", "none in the file")
        else:
            t.record(step, f"{f.name}: MXFP4 blocks with an E8M0 scale of 0xFF", f"{bad} of {blocks}",
                     "none (a load does not check them)", "ok" if bad == 0 else "recorded")
    if not a.mtp:
        return t.not_run(step, "the sidecar's token_embd and output", "no --mtp")

    def digest(reader, name):
        tensor = next((x for x in reader.tensors if x.name == name), None)
        if tensor is None:
            return None
        raw = np.asarray(reader.data[tensor.data_offset:tensor.data_offset + tensor.n_bytes])
        return int(tensor.tensor_type), tuple(int(d) for d in tensor.shape), hashlib.sha256(raw.tobytes()).hexdigest()

    for name in ("token_embd.weight", "output.weight"):
        trunk, sidecar = digest(readers[a.model], name), digest(readers[a.mtp], name)
        if sidecar is None:
            t.record(step, f"{a.mtp.name}: {name}", "not in the sidecar (the trunk's is used)")
        else:
            t.record(step, f"{a.mtp.name}: {name} against the trunk's (sha256)",
                     "equal" if sidecar == trunk else f"different: {sidecar[2][:16]} against "
                     f"{trunk[2][:16] if trunk else 'none'}", "equal (else the MTP drafts with the trunk's)",
                     "ok" if sidecar == trunk else "recorded")


# -- the run


def versions(r: Runner, a, t: Table):
    try:
        t.record("setup", "flyx", r.run("setup", "flyx-version", [exe(a.bin, "flyx"), "--version"]).strip()
                 .splitlines()[0])
    except (StepFailed, IndexError) as e:
        t.record("setup", "flyx", str(e), "", "FAIL")
    try:
        lines = r.run("setup", "llama-version", [exe(a.llama, "llama-perplexity"), "--version"]).splitlines()
        t.record("setup", "llama.cpp", next((x for x in lines if x.startswith("version")), "?").strip())
    except StepFailed as e:
        t.record("setup", "llama.cpp", str(e), "", "FAIL")
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, encoding="utf-8").stdout.strip()
        t.record("setup", "GPU", gpu or "none found")
    except OSError:
        t.record("setup", "GPU", "nvidia-smi not found")
    t.record("setup", "model", f"{a.model.name}" + (f" + {a.mtp.name}" if a.mtp else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bin", type=Path, required=True, help="this build's bin directory (flyx, kld)")
    ap.add_argument("--llama", type=Path, required=True,
                    help="llama.cpp's bin directory (llama-perplexity, llama-bench, llama-server)")
    ap.add_argument("--work", type=Path, required=True, help="where every step's commands and outputs go")
    ap.add_argument("--model", type=Path, required=True, help="the trunk's GGUF file (the first of a split)")
    ap.add_argument("--mtp", type=Path, help="its MTP sidecar (mtp-*.gguf)")
    ap.add_argument("--mmproj", type=Path, help="its vision projector (mmproj-*.gguf), for the vision step")
    ap.add_argument("--images", type=Path,
                    help="the vision step's images (PNG or JPEG), pre-sized to whole 28-pixel tiles")
    ap.add_argument("--texts", type=Path, nargs="*", default=[], help="the kl, chunked and flash steps' texts")
    ap.add_argument("--long-texts", type=Path, nargs="*", default=[],
                    help="the precision step's texts (32K tokens and more)")
    ap.add_argument("--scan", type=Path, nargs="*", default=[], help="more files for the scans step")
    ap.add_argument("--prompts", type=Path, default=ROOT / "bench" / "prompts",
                    help="where chat_short, code_short and moe_offload.jsonl and prompt_6k.txt are (default: the "
                         "repository's bench/prompts)")
    ap.add_argument("--steps", nargs="*", choices=STEPS, default=[s for s in STEPS if s != "flash"],
                    help="the steps to run, in the order given (default: all but flash)")
    ap.add_argument("--llama-args", default="-ngl 99", help="after every llama.cpp command (default %(default)r)")
    ap.add_argument("--llama-chunks", type=int, default=2, help="llama-perplexity's chunks a text (default 2)")
    ap.add_argument("--llama-src", type=Path, help="llama.cpp's source at the tested commit, for the precision step")
    ap.add_argument("--kld-start", type=int, default=384,
                    help=f"the chunked step's prefilled tokens, a multiple of {CHUNKED_ROWS} (default %(default)s)")
    ap.add_argument("--kld-tokens", type=int, default=128,
                    help="the chunked step's compared positions (default %(default)s)")
    ap.add_argument("--mtp-prompts", type=int, default=10, help="the mtp step's prompts a set (default %(default)s)")
    ap.add_argument("--precision-tokens", type=int, default=64,
                    help="the precision step's compared positions a depth (default %(default)s)")
    ap.add_argument("--vision-prompt", default="Describe this image in detail.", help="the vision step's question")
    ap.add_argument("--index32-bin", type=Path,
                    help="the precision step: a build of this commit with a.index_key_bits = 32 in "
                         "models/nemochonk/nemochonk.cpp's NemoChonk::attention_block (float32 index keys)")
    ap.add_argument("--base-bin", type=Path, help="the compare step: the build whose speed this one's is compared with")
    ap.add_argument("--qwen", type=Path, help="the speed step: Qwen3.5-4B's file, run with this build and --main-bin's")
    ap.add_argument("--main-bin", type=Path, help="the speed step: a build of main, for --qwen")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    r, t = Runner(a.work, shlex.split(a.llama_args)), Table()
    versions(r, a, t)
    for step in a.steps:
        try:
            {"kl": lambda: kl_against_llama(r, a, t, "kl", a.model), "chunked": lambda: chunked(r, a, t),
             "mtp": lambda: mtp_as_plain(r, a, t), "precision": lambda: precision(r, a, t),
             "speed": lambda: speed(r, a, t), "vision": lambda: vision(r, a, t), "flash": lambda: flash(r, a, t),
             "scans": lambda: scans(r, a, t), "compare": lambda: compare(r, a, t)}[step]()
        except (StepFailed, OSError, LookupError, ValueError) as e:
            t.record(step, "the step", str(e).replace("\n", " | ")[:300], "", "FAIL")
    sys.exit(0 if t.show() else 1)


if __name__ == "__main__":
    main()
