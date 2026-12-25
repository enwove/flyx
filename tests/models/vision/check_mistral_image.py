# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Mistral's image preprocessing in flyx (models/vision/mistral_image.cpp) against OpenCV and mistral_common.

Not a ctest: it needs opencv-python-headless and mistral_common (2.0.0rc1 is the version it was written against),
which flyx does not depend on.  Run it with an environment that has them:

    python -I tests/models/vision/check_mistral_image.py <build>/bin/mistral_image_test <work dir> [--cases N]

1. The resize: random images and sizes (Mistral's grid sizes of random images, and arbitrary ones that shrink, grow,
   or both), flyx's float32 values (mistral_image_test --resize) against cv2.resize(image as float32, INTER_AREA).
2. End to end: PNG files of each mode PIL reads (RGB, RGBA, L, LA, P with transparency) at sizes that are kept,
   enlarged to whole tiles and scaled down to 1540, decoded and prepared by flyx (mistral_image_test --prepare, as the
   engine does) against mistral_common's ImageEncoder (tokens, and the normalized image rebuilt from flyx's patches);
   and under a budget, against ImageEncoder at the longest edge whose tokens fit it.  JPEG files are compared too but
   not counted: flyx decodes them with stb_image, mistral_common with PIL (libjpeg), whose pixels differ.
It prints how many agree bit for bit and the largest difference, and exits 1 when any (but JPEG) differs.
"""
import argparse
import os
import struct
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs

PATCH, MERGE, LONG_EDGE = 14, 2, 1540
TILE = PATCH * MERGE


def mistral_grid(w, h, edge):
    ratio = max(h / edge, w / edge)
    if ratio > 1:
        w, h = max(round(w / ratio), 1), max(round(h / ratio), 1)
    return (w - 1) // TILE + 1, (h - 1) // TILE + 1


def resize_cases(rng, n):
    cases = []
    while len(cases) < n:
        sw, sh = int(rng.integers(1, 2400)), int(rng.integers(1, 2400))
        if len(cases) % 2 == 0:
            cols, rows = mistral_grid(sw, sh, LONG_EDGE)
            dw, dh = cols * TILE, rows * TILE
        else:
            dw, dh = int(rng.integers(1, 2 * sw + 2)), int(rng.integers(1, 2 * sh + 2))
        if dw * dh <= 2000 * 2000:
            cases.append((sw, sh, dw, dh))
    return cases


def check_resize(binary, work, rng, n):
    exact, worst, worst_case = 0, 0.0, None
    paths = {"grow both": 0, "shrink both": 0, "mixed": 0, "same": 0}
    for sw, sh, dw, dh in resize_cases(rng, n):
        img = rng.integers(0, 256, size=(sh, sw, 3), dtype=np.uint8)
        src, out = os.path.join(work, "resize.rgb"), os.path.join(work, "resize.f32")
        img.tofile(src)
        subprocess.run([binary, "--resize", src, str(sw), str(sh), str(dw), str(dh), out], check=True)
        got = np.fromfile(out, dtype=np.float32).reshape(dh, dw, 3)
        want = cv2.resize(img.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA).reshape(dh, dw, 3)
        kind = ("same" if (sw, sh) == (dw, dh) else "shrink both" if dw <= sw and dh <= sh
                else "grow both" if dw >= sw and dh >= sh else "mixed")
        paths[kind] += 1
        if got.tobytes() == want.tobytes():
            exact += 1
        else:
            diff = float(np.max(np.abs(got.astype(np.float64) - want)))
            if diff > worst:
                worst, worst_case = diff, (sw, sh, dw, dh)
    print(f"resize: {exact} of {n} cases bit-exact against cv2 {cv2.__version__} INTER_AREA on float32 "
          f"({', '.join(f'{v} {k}' for k, v in paths.items())}); largest difference {worst:g}"
          + (f" ({worst_case[0]}x{worst_case[1]} to {worst_case[2]}x{worst_case[3]})" if worst_case else ""))
    return exact == n


def make_images(rng, work):
    images = []
    for w, h in [(60, 30), (84, 56), (5, 5), (300, 2500), (1541, 1000), (2000, 1500), (1540, 1540), (777, 333)]:
        rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        alpha = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        alpha[: h // 3] = 255  # opaque, clear and partial pixels
        alpha[h // 3: h // 2] = 0
        base = Image.fromarray(rgb, "RGB")
        modes = {
            "RGB": base,
            "RGBA": Image.fromarray(np.dstack([rgb, alpha]), "RGBA"),
            "L": base.convert("L"),
            "LA": Image.fromarray(np.dstack([np.asarray(base.convert("L")), alpha]), "LA"),
        }
        pal = base.convert("P", palette=Image.Palette.ADAPTIVE, colors=64)
        pal.info["transparency"] = 3  # palette entry 3 transparent
        modes["P"] = pal
        for mode, im in modes.items():
            path = os.path.join(work, f"img_{w}x{h}_{mode}.png")
            im.save(path)
            images.append((path, mode, w, h))
    return images


def flyx_prepare(binary, path, budget, out):
    subprocess.run([binary, "--prepare", path, str(budget), out], check=True)
    blob = open(out, "rb").read()
    cols, rows, n_tokens, n_patches, patch_dim = struct.unpack_from("<5i", blob)
    tokens = list(struct.unpack_from(f"<{n_tokens}i", blob, 20))
    patches = np.frombuffer(blob, dtype=np.float32, offset=20 + 4 * n_tokens).reshape(n_patches, 3, PATCH, PATCH)
    # Block order back to the image: patch ((by * cols + bx) * 2 + my) * 2 + mx at rows (by*2+my)*14, cols (bx*2+mx)*14.
    grid = patches.reshape(rows, cols, MERGE, MERGE, 3, PATCH, PATCH)
    image = grid.transpose(4, 0, 2, 5, 1, 3, 6).reshape(3, rows * TILE, cols * TILE)
    return cols, rows, tokens, image


def encoder(edge):
    return ImageEncoder(ImageConfig(image_patch_size=PATCH, max_image_size=edge, spatial_merge_size=MERGE),
                        SpecialImageIDs(img=10, img_break=12, img_end=13))


def compare(name, got_tokens, got_image, enc, stats):
    want = enc(ImageChunk(image=Image.open(name)))
    want_image = np.asarray(want.image, dtype=np.float32)
    same_tokens = got_tokens == list(want.tokens)
    same_shape = got_image.shape == want_image.shape
    same_bits = same_shape and got_image.tobytes() == want_image.tobytes()
    stats["n"] += 1
    stats["exact"] += same_tokens and same_bits
    if same_shape:
        diff = float(np.max(np.abs(got_image.astype(np.float64) - want_image)))
        stats["values"] += got_image.size
        stats["differing"] += int(np.count_nonzero(got_image != want_image))
        stats["worst"] = max(stats["worst"], diff)
    if not (same_tokens and same_bits):
        print(f"  differs: {os.path.basename(name)} tokens {'same' if same_tokens else 'DIFFER'}, image "
              f"{'shape ' + str(got_image.shape) + ' vs ' + str(want_image.shape) if not same_shape else 'values'}")


def check_end_to_end(binary, work, rng):
    images = make_images(rng, work)
    stats = {"n": 0, "exact": 0, "values": 0, "differing": 0, "worst": 0.0}
    out = os.path.join(work, "prepared.bin")
    enc = encoder(LONG_EDGE)
    for path, mode, w, h in images:
        _, _, tokens, image = flyx_prepare(binary, path, 0, out)
        compare(path, tokens, image, enc, stats)
    print(f"end to end: {stats['exact']} of {stats['n']} PNG images (RGB, RGBA, L, LA, P; 8 sizes) the same tokens "
          f"and bits as mistral_common's ImageEncoder; {stats['differing']} of {stats['values']} values differ, "
          f"largest difference {stats['worst']:g}")
    ok = stats["exact"] == stats["n"]

    budgets = {"n": 0, "exact": 0, "values": 0, "differing": 0, "worst": 0.0}
    for path, mode, w, h in images:
        if mode != "RGB" or max(w, h) < 300:
            continue
        for budget in (100, 777, 2047):
            cols, rows, tokens, image = flyx_prepare(binary, path, budget, out)
            fits = [e for e in range(1, LONG_EDGE + 1)
                    if (lambda g: g[1] * (g[0] + 1))(mistral_grid(w, h, e)) <= budget]
            edge = max(fits)
            compare(path, tokens, image, encoder(edge), budgets)
    print(f"budgets: {budgets['exact']} of {budgets['n']} (images over 300 pixels, budgets 100, 777, 2047 tokens) the "
          f"same as ImageEncoder at the longest edge that fits; largest difference {budgets['worst']:g}")

    # JPEG, not counted: flyx decodes it with stb_image, PIL with libjpeg, whose pixels differ (the IDCT, the chroma
    # upsampling); what follows the decoding is the same as above.
    jpeg = {"n": 0, "exact": 0, "values": 0, "differing": 0, "worst": 0.0}
    for path, mode, w, h in images:
        if mode != "RGB":
            continue
        jpg = path[:-4] + ".jpg"
        Image.open(path).save(jpg, quality=90)
        _, _, tokens, image = flyx_prepare(binary, jpg, 0, out)
        want = enc(ImageChunk(image=Image.open(jpg)))
        want_image = np.asarray(want.image, dtype=np.float32)
        jpeg["n"] += 1
        jpeg["exact"] += tokens == list(want.tokens) and image.tobytes() == want_image.tobytes()
        jpeg["values"] += image.size
        jpeg["differing"] += int(np.count_nonzero(image != want_image))
        jpeg["worst"] = max(jpeg["worst"], float(np.max(np.abs(image.astype(np.float64) - want_image))))
    print(f"JPEG (the decoders differ; not counted): {jpeg['exact']} of {jpeg['n']} the same; {jpeg['differing']} of "
          f"{jpeg['values']} values differ, largest difference {jpeg['worst']:g} (normalized units; a pixel level is "
          f"about {1 / 255 / 0.26:.4f})")
    return ok and budgets["exact"] == budgets["n"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("work")
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    ok = check_resize(args.binary, args.work, rng, args.cases)
    ok = check_end_to_end(args.binary, args.work, rng) and ok
    print("PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
