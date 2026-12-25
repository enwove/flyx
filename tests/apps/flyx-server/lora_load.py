# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A LoRA adapter from the dashboard's way in: listed among a models directory's files (kind "lora"), loaded with
POST /v1/load's "lora" beside its model, shown in GET /v1/load, remembered for the next start, and refused with its
reason (no such folder, a DoRA adapter) without taking the server down; GET /v1/hub/loras and /v1/hub/lora (the Hub's
adapters) where the Hub cannot be asked; and a repository of the Hugging Face cache with two adapters, one whole and
one with a linear's lora_A alone, which GET /v1/hub/lora lists as the load then finds them (the first loads by its
Hub name, the second is refused for that reason by both).  The servers are local_server.py's (--port 0, server_env:
none of the shell's FLYX_* settings).

    lora_load.py FLYX MODEL.gguf PEFT_DIR
"""
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from urllib.parse import quote

from local_server import Client, serve, server_env, wait_load

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from check import check, finish  # noqa: E402


def reply(client):
    return client.greedy_text("The cat", 12)


def without_one_tensor(src, dst):
    """src's adapter with the first lora_B its safetensors header lists left out (its lora_A then alone); that
    tensor's linear as the loader names it (L<layer>.<attn|mlp>.<linear>)."""
    blob = (src / "adapter_model.safetensors").read_bytes()
    n = struct.unpack("<Q", blob[:8])[0]
    header, data = json.loads(blob[8:8 + n]), blob[8 + n:]
    dropped = next(k for k in sorted(header) if ".lora_B." in k)
    out, parts, at = {}, [], 0
    for key, t in header.items():
        if key == "__metadata__" or key == dropped:
            continue
        first, last = t["data_offsets"]
        out[key] = dict(t, data_offsets=[at, at + last - first])
        parts.append(data[first:last])
        at += last - first
    text = json.dumps(out).encode()
    dst.mkdir(parents=True)
    (dst / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + b"".join(parts))
    shutil.copy(src / "adapter_config.json", dst / "adapter_config.json")
    parts = dropped.split(".")
    layer = parts[parts.index("layers") + 1]
    blk, proj = parts[parts.index("layers") + 2], parts[parts.index("layers") + 3]
    return f"L{layer}.{'attn' if blk == 'self_attn' else 'mlp'}.{proj.removesuffix('_proj')}"


def variable_rank_adapter(src, dst):
    """Derive a variable-rank PEFT adapter (r=0 global, rank_pattern with 0 and non-multiples of 8, alpha_pattern,
    use_rslora=True) by slicing src's float32 rank-6 safetensors."""
    blob = (src / "adapter_model.safetensors").read_bytes()
    n = struct.unpack("<Q", blob[:8])[0]
    header, data = json.loads(blob[8:8 + n]), blob[8 + n:]
    # Layer 0 becomes o-only attention and down-only MLP; layers 1..2 carry mixed ranks 2..6.
    rank_pattern = {
        "layers.0.self_attn.q_proj": 0,
        "layers.0.self_attn.v_proj": 0,
        "layers.0.mlp.gate_proj": 0,
        "q_proj": 3,
        "v_proj": 5,
        "o_proj": 4,
        "gate_proj": 2,
        "down_proj": 6,
    }
    alpha_pattern = {
        r"layers\.0\..*": 12.0,
        "o_proj": 16.0,
        "down_proj": 24.0,
    }

    def resolve_rank(tensor_key):
        # Strip base_model.model. and .lora_{A,B}.weight
        mk = tensor_key.removeprefix("base_model.model.")
        for suf in (".lora_A.weight", ".lora_B.weight"):
            if mk.endswith(suf):
                mk = mk[:-len(suf)]
                break
        for pat, r in rank_pattern.items():
            if mk == pat or mk.endswith("." + pat):
                return r
        return 0

    out, parts, at = {}, [], 0
    for key, t in header.items():
        if key == "__metadata__":
            continue
        rk = resolve_rank(key)
        if rk <= 0:
            continue
        first, last = t["data_offsets"]
        raw = data[first:last]
        assert t["dtype"] == "F32", f"expected F32 tensor in {src}, got {t['dtype']}"
        r0, r1 = t["shape"]
        if ".lora_A." in key:
            sliced = raw[:rk * r1 * 4]
            shape = [rk, r1]
        else:
            row_bytes = r1 * 4
            sliced = b"".join(raw[row * row_bytes:row * row_bytes + rk * 4] for row in range(r0))
            shape = [r0, rk]
        out[key] = {"dtype": "F32", "shape": shape, "data_offsets": [at, at + len(sliced)]}
        parts.append(sliced)
        at += len(sliced)
    text = json.dumps(out).encode()
    dst.mkdir(parents=True)
    (dst / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + b"".join(parts))
    cfg = json.loads((src / "adapter_config.json").read_text())
    cfg["r"] = 0
    cfg["lora_alpha"] = 8
    cfg["use_rslora"] = True
    cfg["rank_pattern"] = rank_pattern
    cfg["alpha_pattern"] = alpha_pattern
    (dst / "adapter_config.json").write_text(json.dumps(cfg))


def main():
    exe, model, peft = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="flyx-lora-load-"))
    try:
        models = tmp / "models"
        models.mkdir()
        shutil.copy(model, models / model.name)
        adapter = models / "my-adapter"
        shutil.copytree(peft, adapter)
        dora = tmp / "dora"
        shutil.copytree(peft, dora)
        cfg = json.loads((dora / "adapter_config.json").read_text())
        cfg["use_dora"] = True
        (dora / "adapter_config.json").write_text(json.dumps(cfg))
        # A repository of the Hugging Face cache (read offline): whole/ the adapter, one_sided/ it with a lora_B left
        # out.
        commit = "c" * 40
        repo_dir = tmp / "hf" / "hub" / "models--acme--tiny-loras"
        (repo_dir / "refs").mkdir(parents=True)
        (repo_dir / "refs" / "main").write_text(commit)
        snapshot = repo_dir / "snapshots" / commit
        shutil.copytree(peft, snapshot / "whole")
        alone = without_one_tensor(peft, snapshot / "one_sided")
        variable_rank_adapter(peft, snapshot / "var_rank")
        env = server_env(tmp / "config", exe, HF_HUB_CACHE=tmp / "hf" / "hub", HF_HUB_OFFLINE="1")
        gguf = str(models / model.name)
        served = {}

        def first(origin):
            client = Client(origin, timeout=30)
            _, cached = client.get("/v1/hub/cached")
            loras = [m for m in cached.get("models", []) if m.get("kind") == "lora" and m.get("source") != "hub"]
            check(len(loras) == 1 and Path(loras[0]["path"]) == adapter and loras[0]["size"] > 0,
                  "the models directory's adapter is listed, kind lora, by its folder", json.dumps(loras))
            check(all(m.get("kind") != "lora" or m.get("source") == "hub" or m["name"] == m["path"]
                      for m in cached.get("models", [])),
                  "a listed adapter's name is the folder \"lora\" takes")
            hub_loras = sorted(m["name"] for m in cached.get("models", [])
                               if m.get("kind") == "lora" and m.get("source") == "hub")
            check(hub_loras == ["acme/tiny-loras:one_sided", "acme/tiny-loras:var_rank", "acme/tiny-loras:whole"],
                  "the cache's adapters are listed by the names that fetch them", json.dumps(hub_loras))

            # The Hub's adapters: a file outside the cache has no base to ask for; offline, the Hub is not asked.
            code, found = client.get("/v1/hub/loras?model=" + quote(gguf))
            check(code == 200 and found.get("base") is None and found.get("models") == [],
                  "GET /v1/hub/loras: a local file's base is not known", json.dumps(found))
            code, found = client.get("/v1/hub/loras?base=Qwen/Qwen3-0.6B")
            check(code == 502 and "HF_HUB_OFFLINE" in json.dumps(found), "GET /v1/hub/loras offline: 502, not asked",
                  f"{code} {json.dumps(found)}")
            code, _ = client.get("/v1/hub/lora?repo=" + quote("not a repo"))
            check(code == 400, "GET /v1/hub/lora: a name that is not a repository is refused (400)", str(code))
            # A repository's adapters as the listing reads them (config and safetensors header): what the load does.
            code, listed = client.get("/v1/hub/lora?repo=acme/tiny-loras")
            why = {a["folder"]: a["why"] for a in listed.get("adapters", [])}
            ranks = {a["folder"]: a.get("rank") for a in listed.get("adapters", [])}
            check(code == 200 and why.get("whole", "") is None, "GET /v1/hub/lora: the whole adapter loads (why null)",
                  json.dumps(listed)[:600])
            check(why.get("var_rank", "") is None and ranks.get("var_rank") == 6,
                  "GET /v1/hub/lora: rank_pattern/alpha_pattern (r=0) adapter loads (why null, rank=max_rank=6)",
                  json.dumps(listed)[:600])
            check(f"{alone} has lora_A alone" in (why.get("one_sided") or ""),
                  "GET /v1/hub/lora: a linear's lora_A alone is not loadable, for the load's reason",
                  json.dumps(listed)[:600])

            code, _ = client.post("/v1/load", {"model": gguf, "lora": 5})
            check(code == 400, "\"lora\": 5 is refused (400)", str(code))

            st = client.load(gguf, speculative=False)
            check(st["state"] == "ready" and st["loaded"]["lora"] is None,
                  "the model alone loads; GET /v1/load says no adapter", json.dumps(st)[:300])
            _, tm_plain = client.get("/v1/telemetry")
            plain = reply(client)

            st = client.load(gguf, lora=str(adapter), speculative=False)
            check(st["state"] == "ready" and st["loaded"]["lora"] == str(adapter),
                  "the model with the adapter loads; GET /v1/load names it", json.dumps(st)[:300])
            _, tm_lora = client.get("/v1/telemetry")
            check(tm_lora["sampling_defaults"] == tm_plain["sampling_defaults"],
                  "attaching a LoRA adapter keeps the base model's sampling_defaults",
                  f"{tm_plain.get('sampling_defaults')} vs {tm_lora.get('sampling_defaults')}")
            adapted = reply(client)
            check(adapted != plain, "the adapter changes what the model says", f"{plain!r} vs {adapted!r}")

            # A file of the adapter's folder names the folder.
            st = client.load(gguf, lora=str(adapter / "adapter_config.json"), speculative=False)
            check(st["state"] == "ready" and reply(client) == adapted,
                  "a file of the adapter's folder loads the folder's adapter", json.dumps(st)[:300])
            # The cache's whole adapter by its Hub name: the folder's own.
            st = client.load(gguf, lora="acme/tiny-loras:whole", speculative=False)
            check(st["state"] == "ready" and reply(client) == adapted,
                  "a cached adapter loads by its Hub name (org/name:FOLDER)", json.dumps(st)[:300])
            # The cache's variable-rank (rank_pattern + alpha_pattern + r=0 + use_rslora) adapter loads and runs.
            st = client.load(gguf, lora="acme/tiny-loras:var_rank", speculative=False)
            var_reply = reply(client) if st["state"] == "ready" else ""
            check(st["state"] == "ready" and var_reply != plain,
                  "a cached rank_pattern/alpha_pattern adapter loads by Hub name and changes output",
                  f"{st.get('state')} {var_reply!r} vs plain {plain!r}")

            # A name that cannot be fetched fails before the model served goes: it keeps serving.  An adapter that
            # is read and refused fails the load.
            for what, lora, state, why in (("no such folder", str(tmp / "missing"), "ready", "no such directory"),
                                           ("a DoRA adapter", str(dora), "failed", "DoRA"),
                                           ("a linear's lora_A alone", "acme/tiny-loras:one_sided", "failed",
                                            f"{alone} has lora_A alone")):
                st = client.load(gguf, lora=lora, speculative=False)
                check(st["state"] == state and why in (st.get("error") or ""),
                      f"{what} is refused with its reason ({state})", json.dumps(st)[:400])

            st = client.load(gguf, lora=str(adapter), speculative=False)
            check(st["state"] == "ready" and st["loaded"]["lora"] == str(adapter), "after a refusal, the adapter loads")
            _, health = client.get("/health")
            served.update(name=health.get("model"), plain=plain, adapted=adapted)

        serve(exe, tmp, env, on_ready=first, options=["--models-dir", str(models)], expect_name=None)
        saved = json.loads(next((tmp / "config").rglob("serve.json")).read_text())
        check(saved["last"].get("lora") == str(adapter), "serve.json remembers the adapter", json.dumps(saved)[:300])

        def again(origin):
            client = Client(origin, timeout=30)
            st = wait_load(client, 60)
            check(st["state"] == "ready" and st["loaded"]["lora"] == str(adapter) and reply(client) == served["adapted"],
                  "the next start loads the model with its adapter again", json.dumps(st)[:300])
            st = client.load(gguf, lora=None, speculative=False)
            check(st["state"] == "ready" and st["loaded"]["lora"] is None and reply(client) == served["plain"],
                  "\"lora\": null loads the model alone")

        serve(exe, tmp, env, on_ready=again, expect_name=served["name"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return finish("lora_load")


if __name__ == "__main__":
    sys.exit(main())
