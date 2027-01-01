# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A server started with no model takes its first model from one POST /v1/load, with the settings that request carries:
the model loads once for it, with those, and says so in its log, the load's workload with it; a setting the server
refuses starts no load and says why, a workload and a first_output_weight in a request's words; "loaded" gives a load
with no workload or no weight of its own "auto".  A reload that names the load's workload and weight holds them: in GET
/v1/load's "loaded", in what the next start loads (serve.json), in the telemetry's model and in the log."""
import json
from pathlib import Path
import re
import sys
import tempfile

from local_server import Client, serve, server_env, wait_load

# The body of a first load whose settings were set before it: what was left alone goes as null, so that the server's
# own flag holds for it, or as the default.
BODY = {"ctx": 64, "kv": "16", "kv_ram": "auto", "kv_gpu": None, "vram_reserve": None, "ram_reserve": None,
        "name": "tiny-chat", "lora": None, "prefer": None, "speculative": False, "drafter": "", "drafters": [],
        "width": None, "draft_trees": None, "lookup": False, "draft_head": None, "draft_weights": None,
        "vision": True, "mmproj": None, "vision_device": "disk", "vision_quant": "q8", "vision_max_tokens": None,
        "workload": None, "first_output_weight": None}


def check(origin, model):
    cl = Client(origin, None)
    st, s = cl.get("/v1/load")
    assert st == 200 and s.get("loaded") is None and s["state"] != "ready", s
    body = dict(BODY, model=str(model))
    refused = (({"vision_max_tokens": 8}, '"vision_max_tokens": 16 to 16777216, or null for auto'),
               ({"workload": "fast"}, "workload must be auto, chat, agent or batch"),
               ({"first_output_weight": -1}, "first_output_weight must be a number from 0 to 1e6"))
    for change, words in refused:  # each refused before anything loads
        st, err = cl.post("/v1/load", dict(body, **change))
        assert st == 400 and err["error"]["message"] == words, (change, st, err)
        st, s = cl.get("/v1/load")
        assert st == 200 and s.get("loaded") is None, s
    st, s = cl.post("/v1/load", body)
    assert st == 202, (st, s)
    s = wait_load(cl, 60)
    assert s.get("state") == "ready", s
    loaded = s["loaded"]
    # no workload given, and no weight: "auto" (posted back or remembered, it drops a server's flag)
    wanted = {"ctx": 64, "kv": "16", "name": "tiny-chat", "speculative": False, "lookup": False, "kv_gpu": "auto",
              "vram_reserve": "auto", "ram_reserve": "auto", "drafters": [], "workload": "auto",
              "first_output_weight": "auto"}
    assert {k: loaded[k] for k in wanted} == wanted, loaded
    assert Path(loaded["model"]) == model, loaded
    assert s["remembered"] == loaded, s  # the next start, or "Load the last model again", takes the same
    st, tm = cl.get("/v1/telemetry")
    assert st == 200, tm
    served = tm["model"]
    assert (served["id"], served["context"], served["drafter"]) == ("tiny-chat", 64, "none"), served
    # a request that names no objective: auto's, its reply streamed
    assert (served["workload"], served["first_output_weight"]) == ("auto", 10), served
    st, models = cl.get("/v1/models")
    assert st == 200 and [m["id"] for m in models["data"]] == ["tiny-chat"], models

    st, s = cl.post("/v1/load", dict(body, workload="chat", first_output_weight=0))
    assert st == 202, (st, s)
    s = wait_load(cl, 60)
    assert s.get("state") == "ready", s
    loaded = s["loaded"]
    assert (loaded["workload"], loaded["first_output_weight"]) == ("chat", 0), loaded
    assert s["remembered"] == loaded, s
    st, tm = cl.get("/v1/telemetry")
    assert st == 200 and (tm["model"]["workload"], tm["model"]["first_output_weight"]) == ("chat", 0), tm


if __name__ == "__main__":
    exe, asset = (Path(arg).resolve() for arg in sys.argv[1:])
    sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        log = serve(exe, root, server_env(root / "settings", exe), expect_name=None,
                    on_ready=lambda origin: check(origin, asset), stderr=True).decode("utf-8", "replace")
        loads = re.findall(r"^flyx-server: loading (.+?)\r?$", log, re.M)
        assert loads == [str(asset), str(asset)], log
        assert re.search(r"^flyx-server: tiny-chat on .*, context 64, drafter none ", log, re.M), log
        # the load's workload, which no flag named: each reply as it is read
        said = "flyx-server: workload auto: a streamed reply's first output weighs 10, a whole reply's 0"
        assert re.search("^" + re.escape(said) + "\\r?$", log, re.M), log
        said = "flyx-server: workload chat: a reply's first output weighs 0"  # the reload's, which named both
        assert re.search("^" + re.escape(said) + "\\r?$", log, re.M), log
        print(json.dumps({"loads": loads}))
