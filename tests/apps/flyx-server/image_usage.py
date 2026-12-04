# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A reply names its images where the GPU's memory capped one: usage.images {count, capped, tokens, tokens_uncapped}
in OpenAI chat completions (whole, and streamed with include_usage), Anthropic messages (whole, and the stream's
message_delta) and Responses, the same as the request log's; a reply whose images all got their tokens has none.

The encoder's room is cpu_ref's test option vision_room=N (patches of one image, as a GPU short of memory holds them),
on the tiny Qwen4Exp model and its mmproj (patches of 16 pixels, merged 2 x 2 into a token; an image smaller
than 256 x 256 pixels is scaled up to 256 patches, 64 tokens).

    image_usage.py FLYX QWEN4EXP_ASSET_DIR
"""
import base64
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import zlib

from local_server import Client, serve, server_env, wait_load

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
from check import check, finish  # noqa: E402

ROOM = 300  # patches: a 512 x 512 image takes 1024 (256 tokens), a 32 x 32 one 256 (scaled up to 256 x 256)

# The tiny model's GGUF has no template: the user's text with each image's placeholder, as Qwen's templates write it.
TEMPLATE = (
    "{% for m in messages %}{{ m.role }}: "
    "{% if m.content is string %}{{ m.content }}{% else %}{% for c in m.content %}"
    "{% if c.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c.text }}{% endif %}"
    "{% endfor %}{% endif %}<|im_end|>{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
)


def png(w, h, seed):
    """An RGB PNG of w x h pixels (a pattern that `seed` varies)."""
    rows = bytearray()
    for y in range(h):
        rows.append(0)  # no filter
        for x in range(w):
            rows += bytes(((x * 7 + y * 3 + seed) % 256, (x * 5 + seed * 11) % 256, (y * 9 + x + seed) % 256))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b""))


def check_replies(origin):
    cl = Client(origin, None)
    wait_load(cl, 60)
    _, models = cl.get("/v1/models")
    model = models["data"][0]["id"]
    big, small = base64.b64encode(png(512, 512, 1)).decode(), base64.b64encode(png(32, 32, 2)).decode()

    def chat(b64, **extra):
        return {"model": model, "max_tokens": 4, "temperature": 0, **extra,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                    {"type": "text", "text": "What is in it?"}]}]}

    def logged():
        st, log = cl.get("/v1/requests?limit=1")
        return log["requests"][0]["usage"].get("images") if st == 200 and log.get("requests") else None

    # OpenAI chat completions, whole: the capped image's counts, as the request log has them.
    st, r = cl.post("/v1/chat/completions", chat(big))
    images = r.get("usage", {}).get("images") if st == 200 else None
    check(st == 200 and images is not None, "a reply whose image was capped has usage.images", str((st, r))[:600])
    if not images:
        return
    check(images["count"] == 1 and images["capped"] == 1 and 1 <= images["tokens"] < images["tokens_uncapped"],
          "usage.images: one image, capped, fewer tokens than uncapped", str(images))
    check(images["tokens_uncapped"] == 256, "the 512 x 512 image takes 256 tokens uncapped (1024 patches)", str(images))
    check(images["tokens"] * 4 <= ROOM, f"its tokens' patches within the room of {ROOM}", str(images))
    check(logged() == images, "the reply's usage.images == the request log's", str((logged(), images)))

    # Streamed, with stream_options.include_usage: the usage chunk.
    usage = [d["usage"] for e, d in cl.stream("/v1/chat/completions",
                                             chat(big, stream=True, stream_options={"include_usage": True}))
             if isinstance(d, dict) and d.get("usage")]
    check(len(usage) == 1 and usage[0].get("images") == images, "the streamed usage chunk has usage.images",
          str(usage)[:600])

    # Anthropic messages, whole and streamed (message_delta's usage).
    msg = {"model": model, "max_tokens": 4, "temperature": 0,
           "messages": [{"role": "user", "content": [
               {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": big}},
               {"type": "text", "text": "What is in it?"}]}]}
    st, r = cl.post("/v1/messages", msg)
    check(st == 200 and r.get("usage", {}).get("images") == images, "an Anthropic reply has usage.images",
          str((st, r))[:600])
    deltas = [d for e, d in cl.stream("/v1/messages", {**msg, "stream": True}) if e == "message_delta"]
    check(len(deltas) == 1 and deltas[0].get("usage", {}).get("images") == images,
          "an Anthropic stream's message_delta has usage.images", str(deltas)[:600])

    # Responses.
    st, r = cl.post("/v1/responses", {"model": model, "max_output_tokens": 16, "temperature": 0, "store": False,
                                      "input": [{"role": "user", "content": [
                                          {"type": "input_image", "image_url": "data:image/png;base64," + big},
                                          {"type": "input_text", "text": "What is in it?"}]}]})
    check(st == 200 and r.get("usage", {}).get("images") == images, "a Responses reply has usage.images",
          str((st, r))[:600])

    # An image within the room: no usage.images in the reply; the request log still counts it.
    st, r = cl.post("/v1/chat/completions", chat(small))
    check(st == 200 and "images" not in r.get("usage", {}), "a reply whose images were not capped has no usage.images",
          str((st, r))[:600])
    whole = logged()
    check(whole is not None and whole["count"] == 1 and whole["capped"] == 0 and
          whole["tokens"] == whole["tokens_uncapped"], "the request log counts the uncapped image", str(whole))


def main():
    exe, assets = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="flyx-image-usage-"))
    try:
        template = tmp / "template.jinja"
        template.write_text(TEMPLATE, encoding="utf-8")
        serve(str(exe), tmp, server_env(tmp / "config", exe), model=[str(assets / "qwen4exp_parent.gguf")],
              on_ready=check_replies, ctx=1024, expect_name=None,
              options=["--mmproj", str(assets / "qwen4exp_mmproj.gguf"), "--chat-template", str(template),
                       "--backend-opt", f"vision_room={ROOM}", "--no-spec"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return finish("image_usage")


if __name__ == "__main__":
    raise SystemExit(main())
