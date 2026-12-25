# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""End-to-end HTTP (`POST /v1/activations`) and CLI (`flyx capture`) tests on tiny Qwen3.5 GGUF (+ --lora).

    activations_http.py FLYX ASSETS
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from local_server import Client, serve, server_env

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from check import check, finish  # noqa: E402


def parse_safetensors_f32(blob: bytes):
    """Parse an F32 safetensors binary payload into (metadata_dict, {name: (shape, [float, ...])})."""
    if len(blob) < 8:
        raise ValueError(f"safetensors too short ({len(blob)} bytes)")
    hdr_len = struct.unpack("<Q", blob[:8])[0]
    if hdr_len % 8 != 0:
        raise ValueError(f"header length {hdr_len} not 8-byte aligned")
    if 8 + hdr_len > len(blob):
        raise ValueError(f"header length {hdr_len} past EOF ({len(blob)})")
    header = json.loads(blob[8:8 + hdr_len].decode("utf-8"))
    meta = header.pop("__metadata__", {})
    data = blob[8 + hdr_len:]
    tensors = {}
    for name, info in header.items():
        if info["dtype"] != "F32":
            raise ValueError(f"{name}: expected F32, got {info['dtype']}")
        lo, hi = info["data_offsets"]
        raw = data[lo:hi]
        count = 1
        for d in info["shape"]:
            count *= d
        if len(raw) != count * 4:
            raise ValueError(f"{name}: byte size {len(raw)} != {count * 4}")
        vals = list(struct.unpack(f"<{count}f", raw)) if count else []
        tensors[name] = (info["shape"], vals)
    return meta, tensors


def all_finite_nonzero(vals):
    return bool(vals) and all(math.isfinite(v) for v in vals) and any(v != 0.0 for v in vals)


def max_abs_diff(a, b):
    if len(a) != len(b):
        return float("inf")
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def main():
    if len(sys.argv) < 3:
        print("usage: activations_http.py FLYX ASSETS", file=sys.stderr)
        return 2
    exe = Path(sys.argv[1]).resolve()
    assets = Path(sys.argv[2]).resolve()
    gguf = assets / "tiny_gguf.gguf"
    peft = assets / "peft_qwen35"
    tmp = Path(tempfile.mkdtemp(prefix="flyx-activations-http-"))
    try:
        env = server_env(tmp / "cfg", exe)
        base_out = {}

        def run_base(origin):
            cl = Client(origin, timeout=60)

            # 1. messages + tools + cross-product layers x projections (hybrid GDN/Attn skipping!) + safetensors
            tools = [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }]
            body_chat = {
                "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
                "tools": tools,
                "enable_thinking": False,
                "layers": [0, 3],
                "projections": ["linear_attn.out_proj", "self_attn.o_proj", "mlp.down_proj"],
                "sides": ["input", "output"],
                "positions": [-2, -1],
            }
            status, headers, raw = cl.request_raw("POST", "/v1/activations", json.dumps(body_chat))
            check(status == 200, "POST /v1/activations messages+tools returns 200", f"status={status}")
            ctype = headers.get("Content-Type", "")
            check("application/octet-stream" in ctype, "safetensors response uses application/octet-stream", ctype)
            hdr_pt = int(headers.get("X-Flyx-Prompt-Tokens", "0"))
            hdr_rt = int(headers.get("X-Flyx-Reused-Tokens", "-1"))
            check(hdr_pt >= 2 and hdr_rt >= 0, "X-Flyx-Prompt-Tokens and X-Flyx-Reused-Tokens headers present",
                  f"pt={hdr_pt} rt={hdr_rt}")
            meta, tensors = parse_safetensors_f32(raw)
            check(int(meta.get("prompt_tokens", "0")) == hdr_pt and int(meta.get("reused_tokens", "-1")) == hdr_rt,
                  "safetensors __metadata__ matches HTTP headers", json.dumps(meta))
            check(json.loads(meta.get("positions", "[]")) == [hdr_pt - 2, hdr_pt - 1],
                  "safetensors __metadata__ records resolved positions", json.dumps(meta))
            check(bool(meta.get("model")) and meta.get("lora", "x") == "",
                  "safetensors __metadata__ has model name and empty lora without --lora", json.dumps(meta))
            expected_keys = {
                "layers.0.gdn.out.in", "layers.0.gdn.out.out",
                "layers.0.mlp.down.in", "layers.0.mlp.down.out",
                "layers.3.attn.o.in", "layers.3.attn.o.out",
                "layers.3.mlp.down.in", "layers.3.mlp.down.out",
            }
            check(set(tensors.keys()) == expected_keys,
                  "cross-product skips attn.o on GDN layer 0 and gdn.out on Attn layer 3",
                  f"got={sorted(tensors.keys())}")
            for name, (shape, vals) in tensors.items():
                check(len(shape) == 2 and shape[0] == 2 and shape[1] > 0 and all_finite_nonzero(vals),
                      f"tensor {name} shape={shape} finite & non-zero")

            # 2. Raw prompt in safetensors vs json format: bit-for-bit/exact numeric match
            prompt_text = "The quick brown fox jumps over the lazy dog"
            body_raw_st = {
                "prompt": prompt_text,
                "layers": [0, 3],
                "projections": ["gdn.out", "attn.o", "mlp.down"],
                "sides": ["in", "out"],
                "positions": [-1],
                "format": "safetensors",
            }
            st_code, _, st_raw = cl.request_raw("POST", "/v1/activations", json.dumps(body_raw_st))
            check(st_code == 200, "raw prompt safetensors returns 200", str(st_code))
            st_meta, st_tensors = parse_safetensors_f32(st_raw)
            body_raw_json = dict(body_raw_st, format="json")
            j_code, j_data = cl.post("/v1/activations", body_raw_json)
            check(j_code == 200, "raw prompt format=json returns 200", str(j_code))
            check(j_data["prompt_tokens"] == int(st_meta["prompt_tokens"]) and
                  j_data["positions"] == json.loads(st_meta["positions"]) and
                  set(j_data["tensors"].keys()) == set(st_tensors.keys()),
                  "format=json schema matches safetensors metadata and keys")
            worst = 0.0
            for k, (shape, vals) in st_tensors.items():
                jt = j_data["tensors"][k]
                check(jt["shape"] == shape, f"format=json shape matches for {k}")
                worst = max(worst, max_abs_diff(vals, jt["data"]))
            check(worst < 1e-6, f"format=json values match safetensors (max_abs_diff={worst:.3g})")
            base_out["prompt_text"] = prompt_text
            base_out["st_tensors"] = st_tensors

            # 3. prompt_tokens + explicit hooks + prefix_reuse=true vs prefix_reuse=false
            tok_ids = [5, 17, 33, 9, 11, 21, 42, 7, 13, 19]
            sess_hdr = {"x-flyx-session-id": "act-reuse-test"}
            warm_tok = {
                "prompt_tokens": tok_ids[:-2],
                "hooks": [{"layer": 0, "proj": "linear_attn.out_proj", "sides": ["output"]}],
                "positions": [-1],
                "format": "json",
            }
            body_tok = {
                "prompt_tokens": tok_ids,
                "hooks": [
                    {"layer": 0, "proj": "linear_attn.out_proj", "sides": ["input", "output"]},
                    {"layer": 3, "proj": "self_attn.o_proj", "sides": ["output"]},
                ],
                "positions": [-2, -1],
                "prefix_reuse": True,
                "format": "json",
            }
            c_warm, _ = cl.post("/v1/activations", warm_tok, headers=sess_hdr)
            c1, d1 = cl.post("/v1/activations", body_tok, headers=sess_hdr)
            c3, d3 = cl.post("/v1/activations", dict(body_tok, prefix_reuse=False), headers=sess_hdr)
            check(c_warm == 200 and c1 == 200 and c3 == 200, "prompt_tokens + explicit hooks returns 200")
            check(d1["prompt_tokens"] == len(tok_ids) and d1["reused_tokens"] == len(tok_ids) - 2,
                  f"second capture reuses prefix up to min(positions) (reused={d1['reused_tokens']})")
            check(d3["reused_tokens"] == 0, f"prefix_reuse=false forces reused_tokens=0 (got {d3['reused_tokens']})")
            diff_fresh = max(max_abs_diff(d1["tensors"][k]["data"], d3["tensors"][k]["data"]) for k in d1["tensors"])
            check(diff_fresh == 0.0,
                  f"reused and fresh captures are identical (diff={diff_fresh:.3g})")
            base_out["tok_ids"] = tok_ids
            base_out["tok_base_gdn_out"] = d3["tensors"]["layers.0.gdn.out.out"]["data"]

            # 4. 400 validation errors
            bad_cases = [
                ("missing input", {"layers": [0], "projections": ["gdn.out"]}),
                ("multiple inputs", {"prompt": "hi", "prompt_tokens": [1, 2], "layers": [0], "projections": ["gdn.out"]}),
                ("empty layers", {"prompt": "hi", "layers": [], "projections": ["gdn.out"]}),
                ("invalid layer 99", {"prompt": "hi", "layers": [99], "projections": ["gdn.out"]}),
                ("unknown projection", {"prompt": "hi", "layers": [0], "projections": ["foo.bar"]}),
                ("explicit hook mixer mismatch",
                 {"prompt": "hi", "hooks": [{"layer": 0, "proj": "self_attn.o_proj", "sides": ["output"]}]}),
                ("cross-product 0 matched hooks", {"prompt": "hi", "layers": [0], "projections": ["self_attn.o_proj"]}),
                ("position out of range (+)", {"prompt_tokens": [1, 2, 3], "layers": [0], "projections": ["gdn.out"],
                                               "positions": [9999]}),
                ("position out of range (-)", {"prompt_tokens": [1, 2, 3], "layers": [0], "projections": ["gdn.out"],
                                               "positions": [-9999]}),
                ("uint64 max position wrap", {"prompt_tokens": [1, 2, 3], "layers": [0], "projections": ["gdn.out"],
                                              "positions": [18446744073709551615]}),
                ("uint64 max layer wrap", {"prompt_tokens": [1, 2, 3], "layers": [18446744073709551615],
                                           "projections": ["gdn.out"]}),
                ("uint64 max token wrap", {"prompt_tokens": [18446744073709551615], "layers": [0],
                                           "projections": ["gdn.out"]}),
                ("invalid sides", {"prompt": "hi", "layers": [0], "projections": ["gdn.out"], "sides": ["middle"]}),
                ("invalid format", {"prompt": "hi", "layers": [0], "projections": ["gdn.out"], "format": "npz"}),
            ]
            for label, payload in bad_cases:
                code, resp = cl.post("/v1/activations", payload)
                check(code == 400, f"400 validation ({label})", f"got {code} {resp}")

        qwen35_tmpl = Path(__file__).resolve().parents[2] / "core" / "render" / "templates" / "qwen3.5.jinja"
        serve(exe, tmp, env, model=[str(gguf)], on_ready=run_base, ctx=2048,
              options=["--no-spec", "--name", "tiny-gguf", "--chat-template", str(qwen35_tmpl)],
              expect_name="tiny-gguf")

        # 5. Server started with --lora peft_qwen35: __metadata__.lora set and activations shifted!
        def run_lora(origin):
            cl = Client(origin, timeout=60)
            body = {
                "prompt_tokens": base_out["tok_ids"],
                "hooks": [{"layer": 0, "proj": "linear_attn.out_proj", "sides": ["input", "output"]}],
                "positions": [-2, -1],
                "format": "safetensors",
            }
            code, _, raw = cl.request_raw("POST", "/v1/activations", json.dumps(body))
            check(code == 200, "POST /v1/activations with --lora returns 200", str(code))
            meta, tensors = parse_safetensors_f32(raw)
            check(bool(meta.get("lora")), "safetensors __metadata__['lora'] non-empty with --lora", json.dumps(meta))
            lora_out = tensors["layers.0.gdn.out.out"][1]
            shift = max_abs_diff(lora_out, base_out["tok_base_gdn_out"])
            check(shift > 1e-3, f"--lora shifts layers.0.gdn.out.out (max_abs_diff={shift:.4g})")

        serve(exe, tmp, env, model=[str(gguf)], on_ready=run_lora,
              options=["--no-spec", "--lora", str(peft), "--name", "tiny-gguf-lora"], expect_name="tiny-gguf-lora")

        # 6. CLI `flyx capture` subcommand matches HTTP safetensors output bit-for-bit!
        cli_out = tmp / "cli_capture.safetensors"
        cmd = [
            str(exe), "capture", str(gguf),
            "--backend", "cpu_ref", "--no-spec", "--ctx", "128",
            "-p", base_out["prompt_text"],
            "--layers", "0,3",
            "--projections", "gdn.out,attn.o,mlp.down",
            "--sides", "in,out",
            "--positions", "-1",
            "-o", str(cli_out),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
        check(res.returncode == 0 and cli_out.is_file(), "flyx capture CLI exits 0 and writes safetensors",
              f"rc={res.returncode} stderr={res.stderr}")
        if cli_out.is_file():
            _, cli_tensors = parse_safetensors_f32(cli_out.read_bytes())
            check(set(cli_tensors.keys()) == set(base_out["st_tensors"].keys()),
                  "flyx capture CLI tensor keys match HTTP")
            cli_worst = max(
                max_abs_diff(cli_tensors[k][1], base_out["st_tensors"][k][1])
                for k in base_out["st_tensors"]
            )
            check(cli_worst == 0.0, f"flyx capture CLI matches HTTP bit-for-bit (max_abs_diff={cli_worst:.3g})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return finish("activations_http")


if __name__ == "__main__":
    sys.exit(main())
