# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Mistral 3's Pixtral tower in flyx against transformers' PixtralVisionModel and Mistral3MultiModalProjector.

    python tests/e2e/pixtral_oracle.py PIXTRAL_VISION_TEST WORK_DIR

A tiny tower of NemoChonk's kind (a 4 x 4 patch, 64 wide, two layers of 2 heads of 32, gated SiLU, a 2 x 2 patch
merger, the projector's GELU (tanh), no biases, 128 wide out) with random weights, written to WORK_DIR/mmproj.gguf as
llama.cpp's converter writes NemoChonk's mmproj (pixtral_mmproj.py): its keys and tensor names, the linears BF16, the
patch embedding, norms and patch merger float32 (the merger's values bf16 ones widened, as the published files' are, so
that flyx's bf16 holding of it is exact), q and k rows in adjacent rotary pairs (the converter's order for a Hugging
Face checkpoint, whose pairs are a head's two halves).  pixtral_vision_test --oracle WORK_DIR prepares images of whole
tiles with flyx's Mistral preprocessing and encodes them on cpu_ref and CUDA; transformers runs the same weights on the
same pixels in float64 (its norms, rotary angles and softmax in float32).  Held to it:
  * each image's tokens ([IMG] x cols a row, [IMG_BREAK] after each row but the last, [IMG_END]) and the offsets of
    its embeddings, and its patches: the pixels transformers is given, bit for bit;
  * cpu_ref's embeddings (float64 sums) and CUDA's with every GEMM on the float32 row path (gemm=rows) within 1e-5
    (RMS relative, an image and all of them in one encode), CUDA's default kernels within 1e-2: bf16 inputs on tensor
    cores in passes of more than 16 rows (numerics.md: the prefill GEMMs).  The q and k weights are large enough for
    attention to follow position: q and k rows left in transformers' order put flyx 0.36 off.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import pixtral_mmproj as px

TOWER = px.Tower(patch=4, hidden=64, heads=2, inter=144, layers=2, max_image=64, out=128)
IMAGES = [(40, 24), (16, 48), (64, 64), (8, 8), (24, 56)]  # width x height, whole tiles of 8, the longest edge 64
TOLERANCE = {"cpu_ref": 1e-5, "cuda_rows": 1e-5, "cuda": 1e-2}


def flyx_patches(pixels):
    """Normalized pixels [h, w, 3] as flyx's patch rows: 2 x 2 blocks of patches row by row, a block's patches row by
    row, a patch's values (channel, y, x)."""
    h, w, _ = pixels.shape
    P, tile = TOWER.patch, TOWER.tile
    t = pixels.reshape(h // tile, 2, P, w // tile, 2, P, 3)  # by, my, ky, bx, mx, kx, c
    return t.transpose(0, 3, 1, 4, 6, 2, 5).reshape(-1, 3 * P * P)


def rel(got, want):
    return float(np.sqrt(((got - want) ** 2).sum() / (want ** 2).sum()))


def main():
    exe, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    for stale in list(work.glob("*.f32")) + list(work.glob("*.rgb")) + [work / "flyx.json"]:
        stale.unlink(missing_ok=True)
    rng = np.random.default_rng(2026)
    w = px.weights(TOWER, rng)
    img_break = px.normal(rng, TOWER.out, 0.25)  # [IMG_BREAK]'s row: the text model embeds it
    px.write_mmproj(work / "mmproj.gguf", TOWER, w, img_break)
    pixels, spec = [], {"images": []}
    for i, (width, height) in enumerate(IMAGES):
        rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        (work / f"image_{i}.rgb").write_bytes(rgb.tobytes())
        spec["images"].append({"rgb": f"image_{i}.rgb", "width": width, "height": height})
        pixels.append(px.normalized(rgb))
    (work / "oracle.json").write_text(json.dumps(spec), encoding="utf-8")
    subprocess.run([str(exe), "--oracle", str(work.resolve())], check=True, cwd=exe.parent)

    got = json.loads((work / "flyx.json").read_text(encoding="utf-8"))
    run = px.transformers_tower(TOWER, w)
    failures = []
    want_all = []
    for i, ((width, height), image) in enumerate(zip(IMAGES, got["images"])):
        cols, rows = width // TOWER.tile, height // TOWER.tile
        tokens, offsets = px.tokens_of(cols, rows)
        if image["tokens"] != tokens or image["embed_offsets"] != offsets or image["n_embeds"] != cols * rows:
            failures.append(f"image {i} ({width}x{height}): tokens {image['tokens']}, offsets {image['embed_offsets']}")
        if image["grid_thw"] != [1, 2 * rows, 2 * cols]:
            failures.append(f"image {i}: grid {image['grid_thw']}")
        patches = np.fromfile(work / f"patches_{i}.f32", np.float32)
        if not np.array_equal(patches, flyx_patches(pixels[i]).reshape(-1)):
            failures.append(f"image {i}: flyx's patches are not the pixels transformers is given")
        want_all.append(run(pixels[i]))
    want_all_rows = np.concatenate(want_all)
    lines = []
    for label in got["backends"]:
        tolerance = TOLERANCE[label]
        errors = []
        for i, want in enumerate(want_all):
            embeds = np.fromfile(work / f"{label}_{i}.f32", np.float32).reshape(-1, TOWER.out).astype(np.float64)
            errors.append(rel(embeds, want) if embeds.shape == want.shape else float("inf"))
        together = np.fromfile(work / f"{label}_all.f32", np.float32).reshape(-1, TOWER.out).astype(np.float64)
        error_all = rel(together, want_all_rows) if together.shape == want_all_rows.shape else float("inf")
        worst = max(errors + [error_all])
        lines.append(f"  {label:9s} worst {worst:.2e} (images " + ", ".join(f"{e:.2e}" for e in errors) +
                     f"; all in one encode {error_all:.2e}), within {tolerance:g}")
        if not worst < tolerance:
            failures.append(f"{label}: {worst:.3e} from transformers, over {tolerance:g}")
    sizes = ", ".join(f"{a}x{b}" for a, b in IMAGES)
    print(f"pixtral_oracle: {len(IMAGES)} images ({sizes}), {sum(len(e) for e in want_all)} embeddings against "
          f"transformers' Pixtral and Mistral 3 projector (float64); tokens, offsets and patches as transformers'")
    print("\n".join(lines))
    if "cuda" not in got["backends"]:
        print("  (no CUDA backend in this build: cpu_ref only)")
    for f in failures:
        print("FAIL " + f)
    print("pixtral_oracle: " + ("FAILED" if failures else "PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
