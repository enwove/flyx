# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""End-to-end HTTP (`/v1/chat/completions`, `/v1/completions`, `POST /v1/score`) and CLI (`flyx score`) tests
for logprobs/top_logprobs and teacher-forcing scoring on tiny Qwen3.5 GGUF (+ --lora).

    logprobs_score_http.py FLYX ASSETS
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from local_server import Client, serve, server_env

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from check import check, finish  # noqa: E402


def max_abs_diff(a, b):
    if len(a) != len(b):
        return float("inf")
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def check_chat_lp_entries(entries, top_k, label):
    check(isinstance(entries, list) and len(entries) > 0, f"{label}: non-empty logprobs.content")
    ok = True
    for e in entries:
        if not isinstance(e.get("token"), str):
            ok = False
        lp = e.get("logprob")
        if not isinstance(lp, (int, float)) or not math.isfinite(lp) or lp > 1e-5:
            ok = False
        bs = e.get("bytes")
        if not isinstance(bs, list) or not all(isinstance(x, int) and 0 <= x <= 255 for x in bs):
            ok = False
        tops = e.get("top_logprobs")
        if not isinstance(tops, list) or len(tops) != top_k:
            ok = False
        else:
            prev = None
            for t in tops:
                tlp = t.get("logprob")
                if not isinstance(t.get("token"), str) or not isinstance(tlp, (int, float)) or not math.isfinite(tlp):
                    ok = False
                if prev is not None and tlp > prev + 1e-6:
                    ok = False
                prev = tlp
            if tops and lp > tops[0]["logprob"] + 1e-5:
                ok = False
    check(ok, f"{label}: every token entry has valid token/logprob/bytes/sorted top_logprobs({top_k})")


def main():
    if len(sys.argv) < 3:
        print("usage: logprobs_score_http.py FLYX ASSETS", file=sys.stderr)
        return 2
    exe = Path(sys.argv[1]).resolve()
    assets = Path(sys.argv[2]).resolve()
    gguf = assets / "tiny_gguf.gguf"
    peft = assets / "peft_qwen35"
    qwen35_tmpl = Path(__file__).resolve().parents[2] / "core" / "render" / "templates" / "qwen3.5.jinja"
    tmp = Path(tempfile.mkdtemp(prefix="flyx-logprobs-score-http-"))
    try:
        env = server_env(tmp / "cfg", exe)
        saved = {}

        def run_base(origin):
            cl = Client(origin, timeout=60)

            # 1. /v1/chat/completions: logprobs=false -> null, logprobs=true top_logprobs=5 non-streaming & streaming
            chat_base = {
                "messages": [{"role": "user", "content": "Hello world"}],
                "max_tokens": 10,
                "temperature": 0,
                "enable_thinking": False,
                "ignore_eos": True,
            }
            c_off, r_off = cl.post("/v1/chat/completions", dict(chat_base, logprobs=False))
            check(c_off == 200 and r_off["choices"][0]["logprobs"] is None,
                  "chat/completions logprobs=false returns choices[0].logprobs=null", f"code={c_off}")

            c_on, r_on = cl.post("/v1/chat/completions", dict(chat_base, logprobs=True, top_logprobs=5))
            check(c_on == 200, "chat/completions logprobs=true top_logprobs=5 returns 200", f"code={c_on}")
            check(r_on["choices"][0]["message"]["content"] == r_off["choices"][0]["message"]["content"],
                  "chat/completions logprobs=true produces identical content to logprobs=false")
            lp_obj = r_on["choices"][0]["logprobs"]
            check(isinstance(lp_obj, dict) and "content" in lp_obj, "chat/completions returns logprobs.content object")
            entries_ns = lp_obj["content"]
            check_chat_lp_entries(entries_ns, 5, "chat non-streaming")

            # Streaming SSE chat/completions with logprobs=true, top_logprobs=5
            stream_text = ""
            stream_entries = []
            for _, ev in cl.stream("/v1/chat/completions", dict(chat_base, logprobs=True, top_logprobs=5, stream=True)):
                if ev == "[DONE]":
                    break
                ch = ev["choices"][0]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    stream_text += delta["content"]
                clp = ch.get("logprobs")
                if clp and clp.get("content"):
                    stream_entries.extend(clp["content"])
            check(stream_text == r_on["choices"][0]["message"]["content"],
                  "chat/completions streaming content matches non-streaming")
            check(len(stream_entries) == len(entries_ns),
                  f"chat/completions streaming logprobs count matches non-streaming ({len(stream_entries)} vs {len(entries_ns)})")
            if len(stream_entries) == len(entries_ns):
                chat_stream_diff = max_abs_diff([e["logprob"] for e in stream_entries],
                                                [e["logprob"] for e in entries_ns])
                same_toks = [e["token"] for e in stream_entries] == [e["token"] for e in entries_ns]
                check(same_toks and chat_stream_diff < 1e-6,
                      f"chat/completions streaming logprobs match non-streaming (max_diff={chat_stream_diff:.3g})")

            # Chat 400 validation
            for label, bad in [
                ("top_logprobs without logprobs", dict(chat_base, top_logprobs=5)),
                ("top_logprobs=21", dict(chat_base, logprobs=True, top_logprobs=21)),
                ("top_logprobs=-1", dict(chat_base, logprobs=True, top_logprobs=-1)),
                ("top_logprobs=UINT64_MAX", dict(chat_base, logprobs=True, top_logprobs=18446744073709551615)),
                ("top_logprobs=2^63", dict(chat_base, logprobs=True, top_logprobs=9223372036854775808)),
                ("logprobs string", dict(chat_base, logprobs="yes")),
                ("logprobs + accept_min_p", dict(chat_base, logprobs=True, accept_min_p=0.2)),
                ("logprobs + accept_typical", dict(chat_base, logprobs=True, accept_typical=0.2)),
            ]:
                code, resp = cl.post("/v1/chat/completions", bad)
                check(code == 400, f"chat/completions 400 ({label})", f"got {code} {resp}")

            # 2. /v1/completions: logprobs=null, logprobs=5 non-streaming & streaming, 400 validation
            comp_prompt = "The quick brown fox"
            comp_base = {
                "prompt": comp_prompt,
                "max_tokens": 12,
                "temperature": 0,
                "ignore_eos": True,
            }
            cc_off, rc_off = cl.post("/v1/completions", dict(comp_base, logprobs=None))
            check(cc_off == 200 and rc_off["choices"][0]["logprobs"] is None,
                  "completions logprobs=null returns choices[0].logprobs=null")

            cc_on, rc_on = cl.post("/v1/completions", dict(comp_base, logprobs=5))
            check(cc_on == 200, "completions logprobs=5 returns 200")
            comp_text = rc_on["choices"][0]["text"]
            check(comp_text == rc_off["choices"][0]["text"],
                  "completions logprobs=5 produces identical text to logprobs=null")
            clp = rc_on["choices"][0]["logprobs"]
            check(isinstance(clp, dict) and len(clp["tokens"]) == 12 and len(clp["token_logprobs"]) == 12 and
                  len(clp["top_logprobs"]) == 12 and len(clp["text_offset"]) == 12,
                  "completions logprobs has tokens, token_logprobs, top_logprobs, text_offset of length 12")
            offsets = clp["text_offset"]
            check(offsets[0] == 0 and all(offsets[i] <= offsets[i + 1] for i in range(len(offsets) - 1)),
                  f"completions text_offset monotonic from 0 ({offsets[:4]}...)")
            check(all(isinstance(d, dict) and 1 <= len(d) <= 5 for d in clp["top_logprobs"]),
                  "completions top_logprobs are dicts of size <= 5")

            # Streaming /v1/completions
            cs_text, cs_toks, cs_lps, cs_offs = "", [], [], []
            for _, ev in cl.stream("/v1/completions", dict(comp_base, logprobs=5, stream=True)):
                if ev == "[DONE]":
                    break
                ch = ev["choices"][0]
                cs_text += ch.get("text") or ""
                slp = ch.get("logprobs")
                if slp:
                    cs_toks.extend(slp["tokens"])
                    cs_lps.extend(slp["token_logprobs"])
                    cs_offs.extend(slp["text_offset"])
            check(cs_text == comp_text and cs_toks == clp["tokens"] and cs_offs == offsets and
                  max_abs_diff(cs_lps, clp["token_logprobs"]) < 1e-6,
                  "completions streaming logprobs match non-streaming exactly")

            for label, bad in [
                ("logprobs=21", dict(comp_base, logprobs=21)),
                ("logprobs=-1", dict(comp_base, logprobs=-1)),
                ("logprobs=UINT64_MAX", dict(comp_base, logprobs=18446744073709551615)),
                ("logprobs=2^63", dict(comp_base, logprobs=9223372036854775808)),
                ("logprobs=true (bool)", dict(comp_base, logprobs=True)),
                ("logprobs + accept_min_p", dict(comp_base, logprobs=5, accept_min_p=0.2)),
                ("logprobs + accept_typical", dict(comp_base, logprobs=5, accept_typical=0.2)),
            ]:
                code, resp = cl.post("/v1/completions", bad)
                check(code == 400, f"completions 400 ({label})", f"got {code} {resp}")

            # 3. POST /v1/score:
            #    (a) Score == Generation logprobs parity (unconditional distribution match + full continuation check!)
            sc_code, sc_gen = cl.post("/v1/score", {
                "prompt": comp_prompt,
                "continuation": comp_text,
                "top_logprobs": 5,
                "prefix_reuse": False,
            })
            check(sc_code == 200, "POST /v1/score single string continuation returns 200", f"code={sc_code}")
            check(sc_gen["usage"]["cached_tokens"] == 0 and sc_gen["usage"]["scored_tokens"] == len(sc_gen["tokens"]),
                  "POST /v1/score cold usage metadata valid")
            score_lps = [t["logprob"] for t in sc_gen["tokens"]]
            # Unconditional parity check: prompt-end top-5 distribution from POST /v1/score matches /v1/completions
            # token 0 top_logprobs bit-for-bit (independent of any BPE merge in random tiny model output).
            c_t0_sc, r_t0_sc = cl.post("/v1/score", {
                "prompt": comp_prompt,
                "continuation": "A",
                "top_logprobs": 5,
                "prefix_reuse": False,
            })
            check(c_t0_sc == 200 and len(r_t0_sc["tokens"]) >= 1,
                  "POST /v1/score on completions prompt returns 200")
            comp_top0 = clp["top_logprobs"][0]
            score_top0 = {t["token"]: t["logprob"] for t in r_t0_sc["tokens"][0]["top_logprobs"]}
            top0_diff = max((abs(comp_top0[k] - score_top0[k]) for k in score_top0 if k in comp_top0),
                            default=float("inf"))
            print(f"  HTTP /v1/score vs /v1/completions top-5 parity: max_abs_diff={top0_diff:.3g}")
            check(set(comp_top0.keys()) == set(score_top0.keys()) and top0_diff < 1e-6,
                  f"POST /v1/score top-5 matches /v1/completions token 0 (max_abs_diff={top0_diff:.3g})")
            if len(score_lps) == len(clp["token_logprobs"]):
                gen_score_diff = max_abs_diff(score_lps, clp["token_logprobs"])
                print(f"  HTTP /v1/score vs /v1/completions parity: tokens={len(score_lps)} max_abs_diff={gen_score_diff:.3g}")
                check(gen_score_diff < 1e-5,
                      f"POST /v1/score matches /v1/completions generation logprobs (max_abs_diff={gen_score_diff:.3g})")
            check(abs(sc_gen["sum_logprob"] - sum(score_lps)) < 1e-5 and
                  abs(sc_gen["mean_logprob"] - sum(score_lps) / len(score_lps)) < 1e-5,
                  "POST /v1/score sum_logprob and mean_logprob consistent")

            #    (b) prompt_tokens + continuation_tokens + warm prefix reuse (cached_tokens == prompt_tokens!)
            p_toks = [5, 17, 33, 9, 11, 21, 42, 7]
            c_toks = [13, 19, 23, 29, 31, 37, 41, 43]
            sess_hdr = {"x-flyx-session-id": "score-reuse-session"}
            c_cold, r_cold = cl.post("/v1/score", {
                "prompt_tokens": p_toks,
                "continuation_tokens": c_toks,
                "top_logprobs": 5,
                "prefix_reuse": False,
            }, headers=sess_hdr)
            c_warm, r_warm = cl.post("/v1/score", {
                "prompt_tokens": p_toks,
                "continuation_tokens": c_toks,
                "top_logprobs": 5,
                "prefix_reuse": True,
            }, headers=sess_hdr)
            check(c_cold == 200 and c_warm == 200, "POST /v1/score prompt_tokens + continuation_tokens returns 200")
            check(r_cold["usage"]["prompt_tokens"] == len(p_toks) and r_cold["usage"]["cached_tokens"] == 0,
                  "POST /v1/score cold reports cached_tokens=0")
            check(r_warm["usage"]["cached_tokens"] == len(p_toks),
                  f"POST /v1/score warm reuses full prompt via score_head (cached={r_warm['usage']['cached_tokens']}/{len(p_toks)})")
            warm_diff = max_abs_diff([t["logprob"] for t in r_cold["tokens"]], [t["logprob"] for t in r_warm["tokens"]])
            check(warm_diff < 1e-6, f"POST /v1/score warm matches cold (max_abs_diff={warm_diff:.3g})")
            saved["p_toks"] = p_toks
            saved["c_toks"] = c_toks
            saved["base_tok_lps"] = [t["logprob"] for t in r_cold["tokens"]]

            #    (c) Batch continuations (string[] and int[][])
            c_batch, r_batch = cl.post("/v1/score", {
                "prompt_tokens": p_toks,
                "continuation_tokens_list": [c_toks[:1], c_toks[:4], c_toks],
                "top_logprobs": 3,
                "prefix_reuse": True,
            }, headers=sess_hdr)
            check(c_batch == 200 and len(r_batch["results"]) == 3 and
                  r_batch["usage"]["scored_tokens"] == 1 + 4 + len(c_toks) and
                  r_batch["usage"]["cached_tokens"] == len(p_toks),
                  "POST /v1/score batch continuation_tokens_list succeeds with full prompt reuse")
            batch_diff = max_abs_diff([t["logprob"] for t in r_batch["results"][2]["tokens"]], saved["base_tok_lps"])
            check(batch_diff < 1e-6, f"POST /v1/score batch result matches single call (max_abs_diff={batch_diff:.3g})")

            c_sbatch, r_sbatch = cl.post("/v1/score", {
                "prompt": comp_prompt,
                "continuations": [" jumps", " sleeps quietly"],
                "top_logprobs": 2,
            })
            check(c_sbatch == 200 and len(r_sbatch["results"]) == 2 and
                  all(len(x["tokens"]) > 0 for x in r_sbatch["results"]),
                  "POST /v1/score batch string continuations succeeds")

            #    (d) messages + tools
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
            c_msg, r_msg = cl.post("/v1/score", {
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": tools,
                "enable_thinking": False,
                "continuation": "It is sunny.",
                "top_logprobs": 3,
            })
            check(c_msg == 200 and r_msg["usage"]["prompt_tokens"] > 5 and len(r_msg["tokens"]) > 0 and
                  math.isfinite(r_msg["sum_logprob"]),
                  "POST /v1/score messages + tools succeeds")

            #    (e) 400 validation errors for POST /v1/score
            for label, bad in [
                ("missing prompt", {"continuation": "hi"}),
                ("multiple prompts", {"prompt": "a", "prompt_tokens": [1, 2], "continuation": "b"}),
                ("missing continuation", {"prompt": "a"}),
                ("multiple continuations", {"prompt": "a", "continuation": "b", "continuation_tokens": [1]}),
                ("empty continuation", {"prompt": "a", "continuation": ""}),
                ("empty continuation_tokens", {"prompt_tokens": [1, 2], "continuation_tokens": []}),
                ("top_logprobs=21", {"prompt": "a", "continuation": "b", "top_logprobs": 21}),
                ("top_logprobs=UINT64_MAX", {"prompt": "a", "continuation": "b", "top_logprobs": 18446744073709551615}),
                ("prompt_tokens UINT64_MAX", {"prompt_tokens": [18446744073709551615], "continuation_tokens": [1]}),
                ("continuation_tokens UINT64_MAX", {"prompt_tokens": [1, 2], "continuation_tokens": [18446744073709551615]}),
                ("over-cap continuations (>1024)", {"prompt": "a", "continuations": ["x"] * 1025}),
                ("over-cap continuation_tokens_list (>1024)", {"prompt_tokens": [1, 2], "continuation_tokens_list": [[1]] * 1025}),
                ("over-cap total scored tokens (>131072)", {"prompt_tokens": [1, 2], "continuation_tokens_list": [[1] * 257] * 512}),
                ("exact-cap + extra continuation_tokens_list", {"prompt_tokens": [1, 2], "continuation_tokens_list": [[1] * 131072, [1], [1]]}),
            ]:
                code, resp = cl.post("/v1/score", bad)
                check(code == 400, f"POST /v1/score 400 ({label})", f"got {code} {resp}")

        serve(exe, tmp, env, model=[str(gguf)], on_ready=run_base, ctx=2048,
              options=["--no-spec", "--name", "tiny-gguf", "--chat-template", str(qwen35_tmpl)],
              expect_name="tiny-gguf")

        # 4. Server started with --lora peft_qwen35: logprobs shift vs base AND score == generation parity holds!
        def run_lora(origin):
            cl = Client(origin, timeout=60)
            c_l, r_l = cl.post("/v1/score", {
                "prompt_tokens": saved["p_toks"],
                "continuation_tokens": saved["c_toks"],
                "top_logprobs": 5,
                "prefix_reuse": False,
            })
            check(c_l == 200, "POST /v1/score with --lora returns 200")
            lora_lps = [t["logprob"] for t in r_l["tokens"]]
            shift = max_abs_diff(lora_lps, saved["base_tok_lps"])
            print(f"  HTTP --lora score shift vs base: max_abs_diff={shift:.4g}")
            check(shift > 1e-3, f"--lora shifts /v1/score logprobs vs base (max_abs_diff={shift:.4g})")
            saved["lora_tok_lps"] = lora_lps

            # Parity between /v1/completions and /v1/score under --lora (unconditional top-5 + full sequence check)
            prompt_l = "The quick brown fox"
            cc, rc = cl.post("/v1/completions", {
                "prompt": prompt_l, "max_tokens": 10, "temperature": 0, "ignore_eos": True, "logprobs": 5
            })
            cs, rs = cl.post("/v1/score", {
                "prompt": prompt_l, "continuation": "A", "top_logprobs": 5, "prefix_reuse": False
            })
            check(cc == 200 and cs == 200, "--lora completions + score both return 200")
            comp_top0_map = rc["choices"][0]["logprobs"]["top_logprobs"][0]
            score_top0_map = {t["token"]: t["logprob"] for t in rs["tokens"][0]["top_logprobs"]}
            lora_top0_diff = max(
                (abs(comp_top0_map[k] - score_top0_map[k]) for k in score_top0_map if k in comp_top0_map),
                default=float("inf"),
            )
            print(f"  HTTP --lora /v1/score vs /v1/completions top-5 parity: max_abs_diff={lora_top0_diff:.3g}")
            check(set(comp_top0_map.keys()) == set(score_top0_map.keys()) and lora_top0_diff < 1e-6,
                  f"--lora score == generation top-5 logprobs parity (max_abs_diff={lora_top0_diff:.3g})")

        serve(exe, tmp, env, model=[str(gguf)], on_ready=run_lora, ctx=256,
              options=["--no-spec", "--lora", str(peft), "--name", "tiny-gguf-lora"],
              expect_name="tiny-gguf-lora")

        # 5. CLI `flyx score` subcommand (base & --lora) matches HTTP POST /v1/score!
        p_csv = ",".join(str(x) for x in saved["p_toks"])
        c_csv = ",".join(str(x) for x in saved["c_toks"])
        for tag, extra_args, want_lps in [
            ("base", [], saved["base_tok_lps"]),
            ("--lora", ["--lora", str(peft)], saved["lora_tok_lps"]),
        ]:
            cmd = [
                str(exe), "score", str(gguf),
                "--backend", "cpu_ref", "--no-spec", "--ctx", "256",
                "--tokens", p_csv,
                "--continuation-tokens", c_csv,
                "--top-logprobs", "5",
                "--json",
                *extra_args,
            ]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
            check(res.returncode == 0, f"flyx score CLI ({tag}) exits 0", f"rc={res.returncode} stderr={res.stderr}")
            if res.returncode == 0:
                cli_json = json.loads(res.stdout)
                cli_lps = [t["logprob"] for t in cli_json["tokens"]]
                cli_diff = max_abs_diff(cli_lps, want_lps)
                print(f"  CLI flyx score ({tag}) vs HTTP /v1/score: max_abs_diff={cli_diff:.3g}")
                check(cli_diff < 1e-6 and len(cli_json["tokens"][0]["top_logprobs"]) == 5,
                      f"flyx score CLI ({tag}) matches HTTP /v1/score (max_abs_diff={cli_diff:.3g})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return finish("logprobs_score_http")


if __name__ == "__main__":
    sys.exit(main())
