# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""kld --ref-llama-cpp end to end on the tiny model, on the float64 backend.

    kld_llama_cpp_test.py KLD MODEL

kld --save writes the model's distributions on two texts; this test writes them again in llama.cpp's KL base layout
(bench/quality/llama_kld_base.h) as llama-perplexity would have for the same tokens: one chunk a text, its second half
recorded, 16-bit codes, a special token first (the bos llama-perplexity's vocabulary adds) and the second chunk's
first token as the text has it.  kld --ref-llama-cpp on that file must give back the codes' rounding alone (KL near
0, the same top-1 everywhere, flyx's perplexity as --save's distributions give it, llama.cpp's as the codes do: a next
token at the floor counted there): it read the chunks from the bos, at llama.cpp's positions.  The
same records with an ordinary token first, which kld then reads as the file holds it, must not; nor must records
one position late.  A file of another vocabulary, a file cut short, flags beside --ref-llama-cpp that its file
replaces, and a --kv-gpu that is not a count of positions are refused.
"""

import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "bench" / "quality"))
from kld_save import read_kld_save  # noqa: E402

START = 12          # llama.cpp's n_ctx / 2: the positions recorded are START .. 2 START - 2
POSITIONS = START - 1
TEXTS = [
    "<|endoftext|>The quick brown fox jumps over the lazy dog. It's 2026; we'll ship v0.1 soon! "
    "Then the dog sleeps by the fire, and the fox runs back into the woods before the rain comes.",
    "<|endoftext|>Numbers like 12345 and 678 sit beside words: alpha, beta, gamma, delta. "
    "A list of things to do today: write the tests, read the papers, fix the build and go home.",
]

failures = 0


def check(ok, what):
    global failures
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    failures += not ok


def run(kld, model, *args):
    env = dict(os.environ, FLYX_BACKEND="cpu_ref")
    return subprocess.run([kld, model, *args], capture_output=True, text=True, env=env, timeout=300)


def llama_words(lp):
    """One position in llama.cpp's layout, from log-probabilities (the logits up to a shift, which changes nothing)."""
    hi = float(lp.max())
    lo = max(float(lp.min()), hi - 16)
    scale = np.float32((hi - lo) / 65535)
    floor = np.float32(lo)  # the least resolved entry's log-probability
    codes = np.zeros(lp.size)
    if scale > 0:
        codes = np.where(lp > lo, np.clip(np.rint((lp.astype(np.float64) - lo) / float(scale)), 0, 65535), 0)
    words = np.zeros(2 * ((lp.size + 1) // 2) + 4, dtype="<u2")
    words[:4] = np.frombuffer(struct.pack("<2f", scale, floor), dtype="<u2")
    words[4:4 + lp.size] = codes.astype("<u2")
    return words


def llama_record(lp):
    return llama_words(lp).tobytes()


def llama_log_prob(words, token):
    """A record's log-probability of a token: floor + scale code."""
    scale, floor = struct.unpack("<2f", words[:4].tobytes())
    return float(floor) + float(scale) * float(words[4 + token])


def write_llama(path, vocab, chunks, records, n_ctx=2 * START):
    with open(path, "wb") as f:
        f.write(b"_logits_" + struct.pack("<3i", n_ctx, vocab, len(chunks)))
        for t in chunks:
            f.write(np.asarray(t, dtype="<i4").tobytes())
        for r in records:
            f.write(r)


LINE = re.compile(r"^(?P<name>.*?)\s+(?P<n>\d+) positions\s+KL mean (?P<kl>\S+)\s+p90 \S+\s+p99 \S+\s+"
                  r"same top-1\s+(?P<top>\S+)%\s+ppl (?P<ppl>\S+) \(llama\.cpp (?P<ref>\S+)\)$")


def results(out):
    rows = {}
    for line in out.splitlines():
        m = LINE.match(line)
        if m:
            rows[m["name"].strip()] = (int(m["n"]), float(m["kl"]), float(m["top"]), float(m["ppl"]), float(m["ref"]))
    return rows


def main():
    kld, model = sys.argv[1], sys.argv[2]
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        texts = []
        for i, text in enumerate(TEXTS):
            texts += ["--text", str(work / f"text{i}.txt")]
            (work / f"text{i}.txt").write_text(text, encoding="utf-8")
        saved = work / "flyx.bin"
        r = run(kld, model, *texts, "--start", str(START), "--tokens", str(POSITIONS), "--save", str(saved))
        check(r.returncode == 0, "kld --save on the tiny model")
        if r.returncode:
            print(r.stdout + r.stderr)
            return 1
        tokens, lp = read_kld_save(saved)
        vocab = lp.shape[-1]
        check(tokens.shape == (2, 2 * START) and lp.shape == (2, POSITIONS, vocab), "the saved texts and positions")
        bos = int(tokens[0, 0])
        check(bos == int(tokens[1, 0]), "both texts start with the same special token")
        records = [llama_record(lp[c, i]) for c in range(2) for i in range(POSITIONS)]
        # The second chunk as llama-perplexity stores it: the text's token at the chunk's start, the bos read there.
        stored = [tokens[0].copy(), tokens[1].copy()]
        stored[1][0] = tokens[1, 1]
        base = work / "llama.kld"
        write_llama(base, vocab, stored, records)

        r = run(kld, model, "--ref-llama-cpp", str(base))
        rows = results(r.stdout)
        check(r.returncode == 0 and set(rows) == {f"{base} #0", f"{base} #1", "all"}, "a line per chunk and in all")
        if r.returncode or "all" not in rows:
            print(r.stdout + r.stderr)
            return 1
        check(f"read from token {bos}, the bos" in r.stdout, "each chunk read from the file's first token, the bos")
        n, kl, top, ppl, ref = rows["all"]
        check(n == 2 * POSITIONS, "every recorded position compared")
        check(abs(kl) <= 1e-4, f"KL of the codes' rounding alone ({kl})")
        check(top == 100.0, f"the same top-1 everywhere ({top}%)")
        # The perplexities on the chunks' second halves: flyx's from --save's distributions, llama.cpp's from the
        # codes (a next token 16 or more below the top at the floor's log-probability, as llama.cpp's own report has
        # it: the tiny random model puts many there).
        nexts = [(c, i, int(tokens[c, START + i + 1])) for c in range(2) for i in range(POSITIONS)]
        want = math.exp(-sum(float(lp[c, i, t]) for c, i, t in nexts) / len(nexts))
        want_ref = math.exp(-sum(llama_log_prob(llama_words(lp[c, i]), t) for c, i, t in nexts) / len(nexts))
        check(abs(ppl - want) <= 1e-3 * want, f"flyx's perplexity ({ppl}; its saved distributions' {want:.4f})")
        check(abs(ref - want_ref) <= 1e-3 * want_ref, f"llama.cpp's perplexity ({ref}; the codes' {want_ref:.4f})")

        # The same records with an ordinary token first: the chunks read as the file holds them, the second from
        # another token than the records were made from.
        plain = [stored[0].copy(), stored[1].copy()]
        plain[0][0] = tokens[0, 1]
        write_llama(work / "plain.kld", vocab, plain, records)
        r = run(kld, model, "--ref-llama-cpp", str(work / "plain.kld"))
        rows = results(r.stdout)
        check(r.returncode == 0 and "as the file holds it" in r.stdout, "no special token first: chunks as stored")
        moved = [rows.get(f"{work / 'plain.kld'} #{c}", (0, 0.0))[1] for c in range(2)]
        check(min(moved) > 100 * max(abs(kl), 1e-6), f"each chunk's first token changed: KL {moved}")
        # Records a position late.
        late = [records[c * POSITIONS + min(i + 1, POSITIONS - 1)] for c in range(2) for i in range(POSITIONS)]
        write_llama(work / "late.kld", vocab, stored, late)
        r = run(kld, model, "--ref-llama-cpp", str(work / "late.kld"))
        rows = results(r.stdout)
        late_kl = rows.get("all", (0, 0.0))[1]
        check(r.returncode == 0 and late_kl > 100 * max(abs(kl), 1e-6), f"records a position late: KL {late_kl}")

        # Refused.
        other = [llama_record(np.append(lp[c, i], np.float32(-30))) for c in range(2) for i in range(POSITIONS)]
        write_llama(work / "vocab.kld", vocab + 1, stored, other)
        r = run(kld, model, "--ref-llama-cpp", str(work / "vocab.kld"))
        check(r.returncode == 1 and "the model's vocabulary has" in r.stderr, "a file of another vocabulary")
        (work / "short.kld").write_bytes(base.read_bytes()[:-2])
        r = run(kld, model, "--ref-llama-cpp", str(work / "short.kld"))
        check(r.returncode == 1 and "where its header" in r.stderr, "a file cut short")
        for extra in (["--text", texts[1]], ["--start", "4"], ["--tokens", "4"], ["--save", str(work / "x.bin")],
                      ["--ref", str(saved)]):
            r = run(kld, model, "--ref-llama-cpp", str(base), *extra)
            check(r.returncode == 2 and "takes its tokens and positions from the file" in r.stderr,
                  f"--ref-llama-cpp beside {extra[0]}")
        for value in ("4k", "-1", "1e3", ""):
            r = run(kld, model, *texts, "--kv-gpu", value, "--save", str(work / "x.bin"))
            check(r.returncode == 2 and f"--kv-gpu takes a count of K/V positions, 0 or more (got {value})" in r.stderr,
                  f"--kv-gpu {value!r}")
    print(f"kld_llama_cpp: {'PASSED' if not failures else f'FAILED ({failures})'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
