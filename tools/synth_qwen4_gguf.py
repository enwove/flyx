# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A Qwen4-shaped GGUF of random weights at a release's real size, for capacity and speed runs (no output to judge).

Writes the metadata and the tensors of llama.cpp's qwen4exp layout (Qwen3.8-Flash-Next's: GDN and QSA layers, hyper-
connections, MoE or dense feed-forward) with each tensor's bytes streamed in chunks: the process holds at most a chunk
(64 MiB by default) besides the tokenizer, whatever the file's size.  Quantized blocks carry fixed scales and random
codes, so that every weight is about N(0, 0.02) in size (no inf or NaN through 40+ layers); the MoE router
(ffn_gate_inp) is random float32, so routing spreads over the experts.  The tokenizer (every tokenizer.* key) comes
from a GGUF given with --tokenizer, e.g. the first file of unsloth/Qwen3.8-Flash-Next-GGUF.

  python tools/synth_qwen4_gguf.py --size 35b-a3b --quant q4_k --tokenizer FN-00001-of-00003.gguf --out q4-35b.gguf

Sizes (from the release's public configs as relayed for the 1M work; the GDN head counts of 35b-a3b and 4b are
assumptions, marked below): 35b-a3b (MoE), 27b and 4b (dense: llama.cpp's ffn_gate/ffn_up/ffn_down, which flyx's qwen4exp
reader takes once dense layers are supported).  --layers N writes the first N layers only (a quick check).
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

# GGML types and their blocks: (elements a block, bytes a block).
F32, F16, Q8_0, Q3_K, Q4_K, BF16 = 0, 1, 8, 11, 12, 30
BLOCK = {F32: (1, 4), F16: (1, 2), BF16: (1, 2), Q8_0: (32, 34), Q3_K: (256, 110), Q4_K: (256, 144)}
QUANTS = {"q4_k": Q4_K, "q3_k": Q3_K, "q8_0": Q8_0}

SIZES = {
    # hidden, layers, QSA heads (q, kv, dim), rotary dims, GDN (key heads, value heads, dim), hyper-connection rank,
    # feed-forward (experts, top-k, expert width, shared width) or dense width, tied embedding.
    "35b-a3b": dict(hidden=2048, layers=40, nh=16, nkv=2, hd=256, rot=64, gk=16, gv=32, gd=128, hc_rank=256,
                    idx_heads=4, idx_dim=256, experts=256, top_k=8, inter=512, shared=512, dense=0),
    "27b": dict(hidden=5120, layers=64, nh=24, nkv=4, hd=256, rot=64, gk=16, gv=48, gd=128, hc_rank=640,
                idx_heads=16, idx_dim=256, experts=0, top_k=0, inter=0, shared=0, dense=14336),
    "4b": dict(hidden=2560, layers=32, nh=16, nkv=4, hd=256, rot=64, gk=16, gv=32, gd=128, hc_rank=320,
               idx_heads=16, idx_dim=256, experts=0, top_k=0, inter=0, shared=0, dense=9216),
}

STD = 0.02  # a weight's size


def nbytes(ggml_type, n):
    per, size = BLOCK[ggml_type]
    assert n % per == 0, (ggml_type, n)
    return n // per * size


def f16(x):
    return np.float16(x).tobytes()


def quant_chunk(rng, ggml_type, blocks):
    """`blocks` random blocks of a quantized type, scales fixed (each weight about N(0, STD) in size)."""
    per, size = BLOCK[ggml_type]
    b = rng.integers(0, 256, size=(blocks, size), dtype=np.uint8)
    if ggml_type == Q8_0:  # d, 32 int8: d * q (q uniform in [-128, 127]: deviation ~74)
        b[:, 0:2] = np.frombuffer(f16(STD / 74), np.uint8)
    elif ggml_type == Q4_K:  # d, dmin, scales (all sub-blocks 32 and mins 32), 128 bytes of 4-bit codes
        b[:, 0:2] = np.frombuffer(f16(STD / (32 * 4.6)), np.uint8)  # d * 32 * q, q uniform in [0, 15]
        b[:, 2:4] = np.frombuffer(f16(7.5 * STD / (32 * 4.6)), np.uint8)  # - dmin * 32: centred
        b[:, 4:16] = np.array([160] * 8 + [0] * 4, np.uint8)
    elif ggml_type == Q3_K:  # hmask, qs, scales (all 40: 8 after the offset), d
        b[:, 96:108] = np.array([0x88] * 8 + [0xAA] * 4, np.uint8)
        b[:, 108:110] = np.frombuffer(f16(STD / (8 * 2.29)), np.uint8)  # d * 8 * q, q uniform in [-4, 3]
    return b.tobytes()


def float_chunk(rng, ggml_type, n, fill):
    if fill == "ones":
        v = np.ones(n, np.float32)
    elif fill == "decay":  # ssm_a: -exp(A_log), as llama.cpp's converter writes it (A_log in [-1, 1])
        v = (-np.exp(rng.uniform(-1.0, 1.0, n))).astype(np.float32)
    else:
        v = (rng.standard_normal(n) * float(fill)).astype(np.float32)
    if ggml_type == F32:
        return v.tobytes()
    if ggml_type == F16:
        return v.astype(np.float16).tobytes()
    return (v.view(np.uint32) >> 16).astype(np.uint16).tobytes()  # BF16 (truncated)


class Tensor:
    def __init__(self, name, dims, ggml_type, fill=STD):
        self.name, self.dims, self.type, self.fill = name, list(dims), ggml_type, fill
        self.elements = 1
        for d in dims:
            self.elements *= d
        self.bytes = nbytes(ggml_type, self.elements)


def tensors(cfg, quant):
    H, L = cfg["hidden"], cfg["layers"]
    nh, nkv, hd = cfg["nh"], cfg["nkv"], cfg["hd"]
    gk, gv, gd = cfg["gk"], cfg["gv"], cfg["gd"]
    wide, rank, streams = 4 * H, cfg["hc_rank"], 4
    big = QUANTS[quant]
    out = [Tensor("token_embd.weight", (H, cfg["vocab"]), Q8_0), Tensor("output.weight", (H, cfg["vocab"]), Q8_0)]
    for part in ("output_hc_",):
        out += [Tensor(part + "norm.weight", (wide,), F32, "ones"), Tensor(part + "down.weight", (wide, rank), Q8_0),
                Tensor(part + "up.weight", (rank, wide), Q8_0)]
    for i in range(cfg["write_layers"]):
        p = f"blk.{i}."
        for hc in ("hc_attn_", "hc_ffn_"):
            out += [Tensor(p + hc + "norm.weight", (wide,), F32, "ones"),
                    Tensor(p + hc + "down.weight", (wide, rank), Q8_0),
                    Tensor(p + hc + "up.weight", (rank, wide), Q8_0),
                    Tensor(p + hc + "inject.weight", (wide, streams), BF16)]
        if (i + 1) % 4 == 0:  # QSA
            out += [Tensor(p + "attn_q.weight", (H, 2 * nh * hd), big), Tensor(p + "attn_k.weight", (H, nkv * hd), big),
                    Tensor(p + "attn_v.weight", (H, nkv * hd), big), Tensor(p + "attn_output.weight", (nh * hd, H), big),
                    Tensor(p + "attn_q_norm.weight", (hd,), F32, "ones"),
                    Tensor(p + "attn_k_norm.weight", (hd,), F32, "ones"),
                    Tensor(p + "indexer.q_proj.weight", (H, cfg["idx_heads"] * cfg["idx_dim"]), BF16),
                    Tensor(p + "indexer.k_proj.weight", (H, cfg["idx_dim"]), BF16),
                    Tensor(p + "indexer.q_norm.weight", (cfg["idx_dim"],), F32, "ones"),
                    Tensor(p + "indexer.k_norm.weight", (cfg["idx_dim"],), F32, "ones")]
        else:  # GDN
            channels = 2 * gk * gd + gv * gd
            out += [Tensor(p + "attn_qkv.weight", (H, channels), big), Tensor(p + "attn_gate.weight", (H, gv * gd), big),
                    Tensor(p + "ssm_alpha.weight", (H, gv), BF16), Tensor(p + "ssm_beta.weight", (H, gv), BF16),
                    Tensor(p + "ssm_out.weight", (gv * gd, H), big), Tensor(p + "ssm_conv1d.weight", (4, channels), F32, 0.1),
                    Tensor(p + "ssm_a", (gv,), F32, "decay"), Tensor(p + "ssm_dt.bias", (gv,), F32, 0.5),
                    Tensor(p + "ssm_norm.weight", (gd,), F32, "ones")]
        if cfg["experts"]:
            E, I, S = cfg["experts"], cfg["inter"], cfg["shared"]
            out += [Tensor(p + "ffn_gate_inp.weight", (H, E), F32, STD),
                    Tensor(p + "ffn_gate_exps.weight", (H, I, E), big), Tensor(p + "ffn_up_exps.weight", (H, I, E), big),
                    Tensor(p + "ffn_down_exps.weight", (I, H, E), big)]
            if S:
                out += [Tensor(p + "ffn_gate_inp_shexp.weight", (H,), F32, STD),
                        Tensor(p + "ffn_gate_shexp.weight", (H, S), Q8_0), Tensor(p + "ffn_up_shexp.weight", (H, S), Q8_0),
                        Tensor(p + "ffn_down_shexp.weight", (S, H), Q8_0)]
        else:
            D = cfg["dense"]
            out += [Tensor(p + "ffn_gate.weight", (H, D), big), Tensor(p + "ffn_up.weight", (H, D), big),
                    Tensor(p + "ffn_down.weight", (D, H), big)]
    return out


# ---- GGUF ---------------------------------------------------------------------------------------------------------
U32, I32, F32V, BOOL, STR, ARR, U64 = 4, 5, 6, 7, 8, 9, 10


def gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv(key, vtype, value):
    out = gstr(key) + struct.pack("<I", vtype)
    if vtype == U32:
        return out + struct.pack("<I", value)
    if vtype == F32V:
        return out + struct.pack("<f", value)
    if vtype == STR:
        return out + gstr(value)
    if vtype == ARR:  # value: (element type, list)
        et, items = value
        out += struct.pack("<IQ", et, len(items))
        fmt = {U32: "<I", I32: "<i"}[et]
        return out + b"".join(struct.pack(fmt, v) for v in items)
    raise ValueError(vtype)


def tokenizer_kvs(path):
    """Every tokenizer.* key of a GGUF, as its bytes (a raw copy), and how many."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    raw, count = [], 0
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", path
        f.read(4)
        _, n = struct.unpack("<QQ", f.read(16))

        def skip_value(t):
            if t in sizes:
                f.seek(sizes[t], 1)
            elif t == STR:
                (k,) = struct.unpack("<Q", f.read(8))
                f.seek(k, 1)
            elif t == ARR:
                et, k = struct.unpack("<IQ", f.read(12))
                if et in sizes:
                    f.seek(sizes[et] * k, 1)
                else:
                    for _ in range(k):
                        skip_value(et)
            else:
                raise ValueError(t)

        for _ in range(n):
            start = f.tell()
            (k,) = struct.unpack("<Q", f.read(8))
            key = f.read(k).decode("utf-8")
            (t,) = struct.unpack("<I", f.read(4))
            skip_value(t)
            if key.startswith("tokenizer."):
                end = f.tell()
                f.seek(start)
                raw.append(f.read(end - start))
                count += 1
    return b"".join(raw), count


def vocab_size(path):
    """The number of tokens of a GGUF's tokenizer.ggml.tokens."""
    blob, _ = tokenizer_kvs(path)
    at = 0
    while at < len(blob):
        (k,) = struct.unpack_from("<Q", blob, at)
        key = blob[at + 8:at + 8 + k].decode()
        at += 8 + k
        (t,) = struct.unpack_from("<I", blob, at)
        at += 4
        if key == "tokenizer.ggml.tokens":
            _, n = struct.unpack_from("<IQ", blob, at)
            return n
        if t == ARR:  # skip to the next key the slow way: re-parse (only tokens is asked for)
            et, n = struct.unpack_from("<IQ", blob, at)
            at += 12
            if et == STR:
                for _ in range(n):
                    (m,) = struct.unpack_from("<Q", blob, at)
                    at += 8 + m
            else:
                at += {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et] * n
        elif t == STR:
            (m,) = struct.unpack_from("<Q", blob, at)
            at += 8 + m
        else:
            at += {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[t]
    raise SystemExit(f"{path}: no tokenizer.ggml.tokens")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=sorted(SIZES), default="35b-a3b")
    ap.add_argument("--quant", choices=sorted(QUANTS), default="q4_k", help="the large matrices' type")
    ap.add_argument("--tokenizer", required=True, help="a GGUF whose tokenizer.* keys the file takes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=1048576, help="context_length")
    ap.add_argument("--layers", type=int, default=0, help="write only the first N layers (0: all)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--chunk-mb", type=int, default=64)
    args = ap.parse_args()

    cfg = dict(SIZES[args.size])
    cfg["vocab"] = vocab_size(args.tokenizer)
    cfg["write_layers"] = args.layers or cfg["layers"]
    if cfg["write_layers"] % 4:
        raise SystemExit("--layers takes a multiple of 4 (every fourth layer is QSA)")
    L = cfg["write_layers"]
    tok_blob, tok_count = tokenizer_kvs(args.tokenizer)
    a = "qwen4exp."
    kvs = [
        kv("general.architecture", STR, "qwen4exp"),
        kv("general.name", STR, f"synthetic Qwen4 {args.size} ({args.quant}, random weights)"),
        kv("general.alignment", U32, 32),
        kv("general.quantization_version", U32, 2),
        kv(a + "block_count", U32, L),
        kv(a + "context_length", U32, args.ctx),
        kv(a + "embedding_length", U32, cfg["hidden"]),
        kv(a + "attention.head_count", U32, cfg["nh"]),
        kv(a + "attention.head_count_kv", U32, cfg["nkv"]),
        kv(a + "attention.key_length", U32, cfg["hd"]),
        kv(a + "attention.value_length", U32, cfg["hd"]),
        kv(a + "attention.layer_norm_rms_epsilon", F32V, 1e-6),
        kv(a + "rope.dimension_count", U32, cfg["rot"]),
        kv(a + "rope.dimension_sections", ARR, (I32, [11, 11, 10, 0])),
        kv(a + "rope.freq_base", F32V, 10000000.0),
        kv(a + "ssm.conv_kernel", U32, 4),
        kv(a + "ssm.state_size", U32, cfg["gd"]),
        kv(a + "ssm.group_count", U32, cfg["gk"]),
        kv(a + "ssm.time_step_rank", U32, cfg["gv"]),
        kv(a + "ssm.inner_size", U32, cfg["gv"] * cfg["gd"]),
        kv(a + "full_attention_interval", U32, 4),
        kv(a + "hyper_connection.count", U32, 4),
        kv(a + "hyper_connection.low_rank", U32, cfg["hc_rank"]),
        kv(a + "attention.indexer.head_count", U32, cfg["idx_heads"]),
        kv(a + "attention.indexer.key_length", U32, cfg["idx_dim"]),
        kv(a + "attention.indexer.top_k", U32, 2048),
        kv(a + "attention.compress_ratios", ARR, (I32, [4 if (i + 1) % 4 == 0 else 0 for i in range(L)])),
    ]
    if cfg["experts"]:
        kvs += [kv(a + "expert_count", U32, cfg["experts"]), kv(a + "expert_used_count", U32, cfg["top_k"]),
                kv(a + "expert_feed_forward_length", U32, cfg["inter"]),
                kv(a + "expert_shared_feed_forward_length", U32, cfg["shared"])]
    else:
        kvs += [kv(a + "feed_forward_length", U32, cfg["dense"])]
    ts = tensors(cfg, args.quant)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(ts), len(kvs) + tok_count) + b"".join(kvs) + tok_blob
    offset, infos = 0, []
    for t in ts:
        infos.append(gstr(t.name) + struct.pack("<I", len(t.dims)) + struct.pack(f"<{len(t.dims)}Q", *t.dims) +
                     struct.pack("<IQ", t.type, offset))
        offset += (t.bytes + 31) // 32 * 32
    head = header + b"".join(infos)
    head += b"\0" * ((32 - len(head) % 32) % 32)
    total = len(head) + offset
    print(f"{args.out}: {len(ts)} tensors, {total / 1e9:.2f} GB ({cfg['vocab']} tokens, {L} layers)", flush=True)
    rng = np.random.default_rng(args.seed)
    chunk = args.chunk_mb << 20
    written = 0
    with open(args.out, "wb") as f:
        f.write(head)
        for t in ts:
            left = t.elements
            per, size = BLOCK[t.type]
            step = max(per, chunk // size * per)
            while left:
                n = min(left, step)
                if t.type in (F32, F16, BF16):
                    f.write(float_chunk(rng, t.type, n, t.fill))
                else:
                    f.write(quant_chunk(rng, t.type, n // per))
                left -= n
            f.write(b"\0" * ((32 - t.bytes % 32) % 32))
            written += t.bytes
            if t.bytes > 256 << 20:
                print(f"  {t.name} {t.bytes / 1e9:.2f} GB ({written / 1e9:.1f} of {offset / 1e9:.1f})", flush=True)
    if Path(args.out).stat().st_size != total:
        raise SystemExit("size mismatch")
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
