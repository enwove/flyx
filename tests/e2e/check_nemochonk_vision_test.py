# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""check_nemochonk.py's vision step holds flyx to the image llama.cpp takes: kld run as that step runs it takes an image
whole, and kld's line an image tells a shrunk one apart.  On the tiny Qwen4Exp VLM (cpu_ref), whose mmproj merges
16-pixel patches 2 x 2 into a token: a 1024 x 1024 image takes 32 x 32 = 1024 tokens at its own size.

    check_nemochonk_vision_test.py KLD QWEN4EXP_ASSET_DIR

The vision step's kld command (vision_kld_command, with a chat template the tiny model's file lacks) must take it whole:
kld's line (kld_image) gives 1024 tokens of 1024, and the prompt holds them.  The same command at kld's own default
context (2048: an image gets at most 888 tokens, Engine::image_token_budget_for) must shrink it, and the line must say
so: that is the mismatch the vision step fails an image for.  A 64 x 64 image (scaled up to 256 x 256: 64 tokens) is
whole at both.
"""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_nemochonk  # noqa: E402

TOKENS = 4  # teacher-forced positions of the answer
# The tiny model's GGUF has no template: the user's text with each image's placeholder, as Qwen's templates write it.
TEMPLATE = (
    "{% for m in messages %}{{ m.role }}: "
    "{% if m.content is string %}{{ m.content }}{% else %}{% for c in m.content %}"
    "{% if c.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c.text }}{% endif %}"
    "{% endfor %}{% endif %}<|im_end|>{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
)

failures = 0


def check(ok, what):
    global failures
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    failures += not ok


def png(w, h, seed):
    """An RGB PNG of w x h pixels (a pattern that `seed` varies)."""
    rows = bytearray()
    for y in range(h):
        rows.append(0)  # no filter
        rows += bytes(((x * 7 + y * 3 + seed) % 256, (x * 5 + seed * 11) % 256, (y * 9 + x + seed) % 256)[c]
                      for x in range(w) for c in range(3))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b""))


def image_line(cmd, what):
    """kld's line of the image (kld_image: its tokens, at its own size, the prompt's), None where kld failed."""
    env = dict(os.environ, FLYX_BACKEND="cpu_ref")
    proc = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env, timeout=600)
    try:
        if proc.returncode == 0:
            return check_nemochonk.kld_image(proc.stdout)
    except check_nemochonk.StepFailed:
        pass
    print(proc.stdout[-2000:], proc.stderr[-2000:], sep="\n")
    check(False, f"{what}: kld exited {proc.returncode}, or printed no image line")
    return None


def main():
    kld, assets = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="flyx-vision-"))
    try:
        template = tmp / "template.jinja"
        template.write_text(TEMPLATE, encoding="utf-8")
        answer = tmp / "answer.txt"
        answer.write_text("A square of colored stripes, bright and dark in turn.", encoding="utf-8")
        a = SimpleNamespace(bin=kld.parent, model=assets / "qwen4exp_parent.gguf",
                            mmproj=assets / "qwen4exp_mmproj.gguf", vision_prompt="What is in it?")
        for side, own in ((1024, 1024), (64, 64)):
            image = tmp / f"square{side}.png"
            image.write_bytes(png(side, side, side % 251))
            saved = tmp / f"square{side}.bin"
            cmd = check_nemochonk.vision_kld_command(a, image, answer, TOKENS, saved) + ["--chat-template", template]
            ctx = cmd.index("--ctx") if "--ctx" in cmd else None
            check(ctx is not None and cmd[ctx + 1] == check_nemochonk.VISION_CTX == 8192,
                  "the vision step's kld runs at --ctx 8192, llama-server's -c")
            line = image_line(cmd, f"{side} x {side}, the vision step's command")
            if line:
                taken, whole, prompt = line
                check(taken == whole == own and prompt > taken,
                      f"{side} x {side} at the vision step's context: {taken} tokens of its own {whole} ({own}), "
                      f"in a prompt of {prompt}")
                tokens, rows = check_nemochonk.read_kld_save(saved)
                check(tokens.shape == (1, TOKENS + 1) and rows.shape[:2] == (1, TOKENS),
                      f"{side} x {side}: the saved file holds {TOKENS} positions of the answer")
            default = cmd[:ctx] + cmd[ctx + 2:] if ctx is not None else cmd
            line = image_line(default, f"{side} x {side}, kld's default context")
            if line:
                taken, whole, _ = line
                if own > 888:
                    check(whole == own and taken <= 888,
                          f"{side} x {side} at kld's default context: shrunk to {taken} tokens of its own {whole}")
                else:
                    check(taken == whole == own, f"{side} x {side} at kld's default context: {taken} of {whole}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("check_nemochonk_vision:", "ALL OK" if failures == 0 else f"{failures} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
