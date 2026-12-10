# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The model listing publishes stable Unix times and notices a changed, same-sized GGUF header, lists a split with
the table it keeps in a file of its own; a switch to a model that fails to load leaves none served."""
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen
import time

from local_server import serve, server_env


def gguf(layers, arch="test", markov=False):
    def string(text):
        return struct.pack("<Q", len(text)) + text.encode("ascii")

    extra = string("dflash.has_markov_context") + struct.pack("<I?", 7, True) if markov else b""
    return (b"GGUF" + struct.pack("<IQQ", 3, 0, 2 + bool(extra))
            + string("general.architecture") + struct.pack("<I", 8) + string(arch)
            + string(arch + ".nextn_predict_layers") + struct.pack("<II", 4, layers) + extra)


def check_drafter_alone(url, root, drafter, with_drafter):
    """A .flyx of a drafter alone is listed as the drafter it is (not a model to switch to), and a load of it is
    refused while the model served stays served; a model file with its own drafter is a model."""
    alone, model = root / "mini-draft.flyx", root / "mini-with-draft.flyx"
    shutil.copyfile(drafter, alone)
    shutil.copyfile(with_drafter, model)
    with urlopen(url + "/v1/hub/dir?path=" + quote(str(root)), timeout=5) as response:
        listed = {Path(m["path"]).name: m for m in json.load(response)["models"]}
    assert listed["mini-draft.flyx"]["kind"] == "drafter" and listed["mini-draft.flyx"]["drafter_kind"], listed
    assert listed["mini-with-draft.flyx"]["kind"] == "flyx", listed
    with urlopen(url + "/v1/load", timeout=5) as response:
        before = json.load(response)
    req = Request(url + "/v1/load", data=json.dumps({"model": str(alone)}).encode("utf-8"),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=5) as response:
        assert response.status == 202
    deadline, after = time.monotonic() + 30, {}
    while time.monotonic() < deadline:
        with urlopen(url + "/v1/load", timeout=5) as response:
            after = json.load(response)
        if after.get("state") not in ("fetching", "loading"):
            break
        time.sleep(0.05)
    assert after["state"] == "ready" and after["model"] == before["model"], after
    assert "holds a drafter alone" in after["error"] and after["error"].count(str(alone)) == 1, after


def check_failed_switch(url, root):
    """A switch to a model that fails to load leaves the server with none (state "failed"): the model served before
    is not loaded again, and what the settings file remembers stays, for a reload that is asked for."""
    with urlopen(url + "/v1/load", timeout=5) as response:
        before = json.load(response)
    assert before["state"] == "ready" and before["model"] is not None and before["remembered"] is not None, before
    bogus = root / "not-a-model.gguf"
    bogus.write_bytes(b"not a valid gguf \x00\x01\x02")
    req = Request(url + "/v1/load", data=json.dumps({"model": str(bogus)}).encode("utf-8"),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=5) as response:
        assert response.status == 202
    deadline = time.monotonic() + 30
    after = {}
    while time.monotonic() < deadline:
        with urlopen(url + "/v1/load", timeout=5) as response:
            after = json.load(response)
        if after.get("state") not in ("fetching", "loading"):
            break
        time.sleep(0.05)
    assert after["state"] == "failed" and after["model"] is None and after["fallback"] is None, after
    assert after["error"] and after["remembered"] == before["remembered"], after


def check_listing(url, file):
    def entry():
        with urlopen(url + "/v1/hub/cached", timeout=5) as response:
            models = json.load(response)["models"]
        return next(m for m in models if m["file"] == file.name)

    stamp = 1_700_000_000_000_000_000
    file.write_bytes(gguf(1))
    os.utime(file, ns=(stamp, stamp))
    first = entry()
    assert first["mtp"] == "in-file" and first["modified"] == file.stat().st_mtime, first
    for _ in range(12):
        assert entry()["modified"] == first["modified"]

    # A 100 ns change here fits inside one double's unit. Use two seconds on coarser filesystems.
    before = file.stat().st_mtime_ns
    file.write_bytes(gguf(0))
    for step in (100, 2_000_000_000):
        os.utime(file, ns=(stamp + step, stamp + step))
        if file.stat().st_mtime_ns != before:
            break
    assert file.stat().st_mtime_ns != before
    second = entry()
    assert second["modified"] == file.stat().st_mtime and second["mtp"] is None, second

    # Complete split GGUF in --models-dir is listed once at shard 1 with summed size; incomplete split is omitted.
    root = file.parent
    p1 = root / "demo-Q4_K_M-00001-of-00002.gguf"
    p2 = root / "demo-Q4_K_M-00002-of-00002.gguf"
    inc = root / "broken-Q8_0-00001-of-00003.gguf"
    p1.write_bytes(gguf(1))
    p2.write_bytes(gguf(0) + b"\0" * 128)
    inc.write_bytes(gguf(0))
    with urlopen(url + "/v1/hub/cached", timeout=5) as response:
        models = json.load(response)["models"]
    split_rows = [m for m in models if "demo-Q4_K_M" in m["file"]]
    assert len(split_rows) == 1, split_rows
    assert split_rows[0]["file"] == p1.name and split_rows[0]["size"] == p1.stat().st_size + p2.stat().st_size, split_rows[0]
    assert split_rows[0]["quant"] == "Q4_K_M" and split_rows[0]["mtp"] == "in-file", split_rows[0]
    assert not any("broken-Q8_0" in m["file"] for m in models), models

    # Dangling symlink in --models-dir must be ignored cleanly (never reported with UINT64_MAX size).
    dangling = root / "dangling-Q4_K_M.gguf"
    try:
        os.symlink(root / "does-not-exist.gguf", dangling)
    except OSError:
        dangling = None
    if dangling is not None:
        with urlopen(url + "/v1/hub/cached", timeout=5) as response:
            models2 = json.load(response)["models"]
        assert not any("dangling-Q4_K_M" in m["file"] for m in models2), models2
        assert all(0 <= m["size"] < (1 << 60) for m in models2), models2

    # Cached Hub GGUFs with general.architecture=dflash (DFlash2 or DSpark) and local arch=dflash GGUFs
    # must be classified as kind="drafter" (never as standalone models).
    commit = "a" * 40
    for repo_dir, fname, markov, want_dk in (
        ("models--acme--Mini-DFlash2-GGUF", "Mini-DFlash2-Draft-BF16.gguf", False, "dflash2"),
        ("models--acme--Mini-DSpark-GGUF", "Mini-DSpark-Draft-Q8_0.gguf", True, "dspark"),
    ):
        rdir = root / "hub" / repo_dir
        (rdir / "refs").mkdir(parents=True, exist_ok=True)
        (rdir / "refs" / "main").write_text(commit, encoding="ascii")
        sdir = rdir / "snapshots" / commit
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / fname).write_bytes(gguf(0, arch="dflash", markov=markov))
    (root / "unnamed-draft-Q8_0.gguf").write_bytes(gguf(0, arch="dflash"))
    with urlopen(url + "/v1/hub/cached", timeout=5) as response:
        models3 = json.load(response)["models"]
    by_key = {(m["source"], m["file"]): m for m in models3}
    df_row = by_key[("hub", "Mini-DFlash2-Draft-BF16.gguf")]
    ds_row = by_key[("hub", "Mini-DSpark-Draft-Q8_0.gguf")]
    loc_row = by_key[("dir", "unnamed-draft-Q8_0.gguf")]
    assert df_row["kind"] == "drafter" and df_row["drafter_kind"] == "dflash2", df_row
    assert ds_row["kind"] == "drafter" and ds_row["drafter_kind"] == "dspark", ds_row
    assert loc_row["kind"] == "drafter" and loc_row["drafter_kind"] == "dflash2", loc_row

    # Cached Hub repos with an mmproj file: vision-capable arch (qwen35) advertises mmproj; non-vision arch
    # (qwen3) suppresses it. Inkling-2 supports a projector alongside its drafter.
    for repo_dir, fname, arch in (
        ("models--acme--Mini-Qwen35-GGUF", "Mini-Qwen35-Q4_K_M.gguf", "qwen35"),
        ("models--acme--Mini-Qwen3-GGUF", "Mini-Qwen3-Q4_K_M.gguf", "qwen3"),
        ("models--acme--Mini-Inkling2-GGUF", "Mini-Inkling2-Q4_K_M.gguf", "inkling2_loop"),
    ):
        rdir = root / "hub" / repo_dir
        (rdir / "refs").mkdir(parents=True, exist_ok=True)
        (rdir / "refs" / "main").write_text(commit, encoding="ascii")
        sdir = rdir / "snapshots" / commit
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / fname).write_bytes(gguf(0, arch=arch))
        (sdir / "mmproj-BF16.gguf").write_bytes(gguf(0, arch="clip"))
    with urlopen(url + "/v1/hub/cached", timeout=5) as response:
        by_key4 = {(m["source"], m["file"]): m for m in json.load(response)["models"]}
    assert by_key4[("hub", "Mini-Qwen35-Q4_K_M.gguf")]["mmproj"] == "in-repo", by_key4[("hub", "Mini-Qwen35-Q4_K_M.gguf")]
    assert by_key4[("hub", "Mini-Inkling2-Q4_K_M.gguf")]["mmproj"] == "in-repo", by_key4[("hub", "Mini-Inkling2-Q4_K_M.gguf")]
    with urlopen(url + "/v1/hub/files?repo=acme/Mini-Qwen35-GGUF", timeout=5) as response:
        q_repo = json.load(response)
    assert q_repo["mmproj"] is not None and any(c["kind"] == "mmproj" for c in q_repo["companions"]), q_repo
    with urlopen(url + "/v1/hub/files?repo=acme/Mini-Inkling2-GGUF", timeout=5) as response:
        i_repo = json.load(response)
    assert i_repo["mmproj"] is not None and any(c["kind"] == "mmproj" for c in i_repo["companions"]), i_repo

    assert by_key4[("hub", "Mini-Qwen3-Q4_K_M.gguf")]["mmproj"] is None
    with urlopen(url + "/v1/hub/files?repo=acme/Mini-Qwen3-GGUF", timeout=5) as response:
        nonvision = json.load(response)
    assert nonvision["mmproj"] is None and not any(c["kind"] == "mmproj" for c in nonvision["companions"])

    # These are complete GGUF headers; filenames deliberately disagree with their contents.  The models are of an
    # architecture this build reads a projector beside (qwen35).
    repo = "acme/Mixed"
    cached = root / "hub" / "models--acme--Mixed"
    commit = "a" * 40
    snap = cached / "snapshots" / commit
    old = snap.with_name("b" * 40)
    old.mkdir(parents=True)
    snap.mkdir()
    (cached / "refs").mkdir()
    (cached / "refs" / "main").write_text(commit, encoding="ascii")
    for folder in [root, snap]:
        (folder / "helper.gguf").write_bytes(gguf(0, "dflash"))
        (folder / "mmproj-Q4_0.gguf").write_bytes(gguf(0, "dflash"))
        (folder / "imatrix-ignored.gguf").write_bytes(gguf(0, "dflash"))
        (folder / "mtp-vision.gguf").write_bytes(gguf(0, "clip"))
        (folder / "mmproj-markov.gguf").write_bytes(gguf(0, "dflash", markov=True))
    (snap / "Main-Q8_0.gguf").write_bytes(gguf(1, "qwen35"))
    (snap / "Plain-Q6_K.gguf").write_bytes(gguf(0, "qwen35"))
    (old / "Old-Q4_0.gguf").write_bytes(gguf(0, "qwen35"))
    (old / "mtp-layer.gguf").write_bytes(gguf(1, "qwen35"))
    (old / "mmproj-incomplete-00001-of-00002.gguf").write_bytes(gguf(0, "clip"))

    with urlopen(url + "/v1/hub/cached", timeout=5) as response:
        models = json.load(response)["models"]
    for source in ["dir", "hub"]:
        entries = {m["file"]: m for m in models if m["source"] == source
                   and (source == "hub" or Path(m["path"]).parent == root)}
        for name in ["helper.gguf", "mmproj-Q4_0.gguf", "mmproj-markov.gguf"]:
            row = entries[name]
            assert row["kind"] == "drafter" and row["drafter_kind"] == ("dspark" if "markov" in name else "dflash2"), row
        assert entries["mtp-vision.gguf"]["kind"] == "mmproj"
        assert "imatrix-ignored.gguf" not in entries and not any("mmproj-incomplete" in f for f in entries)
    main = entries["Main-Q8_0.gguf"]
    assert (main["kind"], main["mtp"], main["mmproj"], main["dflash2"]) == ("gguf", "in-file", "in-repo", "in-repo"), main
    # Its snapshot holds no MTP file: the older snapshot's is not one a load of this revision finds (its own files).
    assert entries["Plain-Q6_K.gguf"]["mtp"] is None, entries["Plain-Q6_K.gguf"]
    older = entries["Old-Q4_0.gguf"]
    assert (older["mtp"], older["mmproj"], older["dflash2"]) == ("in-repo", None, None), older
    assert entries["mtp-layer.gguf"]["drafter_kind"] == "mtp"
    # A companion is offered by the name that loads it (repository:file, never its path in the cache): not one whose
    # file's name selects another file (sub/helper.gguf's names helper.gguf), nor one the Hub listed beside another
    # of its paths a case-insensitive file system names the same (the record kept beside the snapshots): a fetch
    # serves neither of those.
    (snap / "sub").mkdir()
    (snap / "sub" / "helper.gguf").write_bytes(gguf(0, "dflash"))
    (cached / "flyx-aliased").mkdir()
    (cached / "flyx-aliased" / commit).write_text(json.dumps(["mmproj-markov.gguf", "MMPROJ-markov.gguf"]),
                                                  encoding="ascii")
    with urlopen(url + "/v1/hub/files?repo=" + repo, timeout=5) as response:
        details = json.load(response)
    assert {m["name"] for m in details["ggufs"]} == {repo + ":Q8_0", repo + ":Q6_K"}, details
    assert {c["path"]: (c["name"], c["kind"]) for c in details["companions"]} == {
        "helper.gguf": (repo + ":helper.gguf", "dflash2"), "mmproj-Q4_0.gguf": (repo + ":mmproj-Q4_0.gguf", "dflash2"),
        "mtp-vision.gguf": (repo + ":mtp-vision.gguf", "mmproj")}, details
    assert not any("disk" in c for c in details["companions"]), details
    assert details["mmproj"]["path"] == "mtp-vision.gguf" and details["mtp"] is None, details
    # A model whose MTP file and projector are each one name with another of the repository's paths: a load passes
    # them over, so the cache's listing names neither beside it.
    arepo = root / "hub" / "models--acme--Aliased-Companions"
    asnap = arepo / "snapshots" / commit
    asnap.mkdir(parents=True)
    (arepo / "refs").mkdir()
    (arepo / "refs" / "main").write_text(commit, encoding="ascii")
    (asnap / "Model-Q8_0.gguf").write_bytes(gguf(0, "qwen35"))
    (asnap / "mtp-aliased.gguf").write_bytes(gguf(1, "qwen35"))
    (asnap / "mmproj-aliased.gguf").write_bytes(gguf(0, "clip"))
    (arepo / "flyx-aliased").mkdir()
    (arepo / "flyx-aliased" / commit).write_text(
        json.dumps(["mtp-aliased.gguf", "MTP-ALIASED.gguf", "mmproj-aliased.gguf", "MMPROJ-ALIASED.gguf"]),
        encoding="ascii")
    with urlopen(url + "/v1/hub/cached", timeout=5) as response:
        listed = [m for m in json.load(response)["models"] if m["repo"] == "acme/Aliased-Companions"]
    model = next(m for m in listed if m["file"] == "Model-Q8_0.gguf")
    assert (model["mtp"], model["mmproj"]) == (None, None), model


def table_split(data_bytes):
    """The second file of a Qwen4 split GGUF as llama.cpp writes it: the n-gram table (per_layer_token_embd.weight)
    alone, its data `data_bytes` long past the header's 32-byte alignment.  Returns (bytes, table bytes)."""
    def string(text):
        return struct.pack("<Q", len(text)) + text.encode("ascii")

    head = (b"GGUF" + struct.pack("<IQQ", 3, 1, 3)
            + string("split.no") + struct.pack("<IH", 2, 1) + string("split.count") + struct.pack("<IH", 2, 2)
            + string("split.tensors.count") + struct.pack("<Ii", 5, 2)
            + string("per_layer_token_embd.weight") + struct.pack("<IQIQ", 1, data_bytes // 4, 0, 0))
    head += b"\0" * (-len(head) % 32)
    return head + b"\1" * data_bytes, data_bytes


def check_split_tables(url, root):
    """A split GGUF of this machine, in a folder and in the Hugging Face cache, is listed with the table it keeps in a
    file of its own (found by that file's header, as GET /v1/hub/files finds it) and its fit (null here: cpu_ref has no
    GPU budget); a file whose header cannot be read gives no table, and one read is not read again while it keeps its
    size and time.  Browsing to any of a split's files answers with the split, as a load of any of them reads them
    all."""
    folder, commit = root / "split", "d" * 40
    snap = root / "hub" / "models--acme--Split-GGUF" / "snapshots" / commit
    (root / "hub" / "models--acme--Split-GGUF" / "refs").mkdir(parents=True)
    (root / "hub" / "models--acme--Split-GGUF" / "refs" / "main").write_text(commit, encoding="ascii")
    second, table = table_split(4096)
    for where in (folder, snap):
        where.mkdir(parents=True)
        (where / "Split-Q4_K_M-00001-of-00002.gguf").write_bytes(gguf(0, "qwen4exp") + b"\0" * 64)
        (where / "Split-Q4_K_M-00002-of-00002.gguf").write_bytes(second)
    (folder / "Garbled-IQ4_XS-00001-of-00002.gguf").write_bytes(gguf(0, "qwen4exp"))
    (folder / "Garbled-IQ4_XS-00002-of-00002.gguf").write_bytes(b"not a GGUF header" * 8)
    with urlopen(url + "/v1/hub/dir?path=" + quote(str(folder)), timeout=5) as response:
        rows = {m["file"]: m for m in json.load(response)["models"]}
    with urlopen(url + "/v1/hub/cached", timeout=5) as response:
        cached = next(m for m in json.load(response)["models"] if m.get("repo") == "acme/Split-GGUF")
    for row in (rows["Split-Q4_K_M-00001-of-00002.gguf"], cached):
        assert row["parts"] == 2 and row["table_size"] == table and "fit" in row and row["fit"] is None, row
    garbled = rows["Garbled-IQ4_XS-00001-of-00002.gguf"]
    assert garbled["parts"] == 2 and garbled["table_size"] is None and "fit" in garbled, garbled
    # A part's header is read once while the file keeps its size and time: listed again, the folder reads none of
    # it (its bytes changed under the same size and time give the same answer); a new time has it read again.
    part2 = folder / "Split-Q4_K_M-00002-of-00002.gguf"
    was = part2.stat()
    part2.write_bytes(b"not a GGUF header".ljust(len(second), b"\0"))
    for later, size in ((0, table), (10 ** 9, None)):
        os.utime(part2, ns=(was.st_atime_ns, was.st_mtime_ns + later))
        with urlopen(url + "/v1/hub/dir?path=" + quote(str(folder)), timeout=5) as response:
            row = next(m for m in json.load(response)["models"] if m["file"] == "Split-Q4_K_M-00001-of-00002.gguf")
        assert row["table_size"] == size, (later, row)
    part2.write_bytes(second)
    for part in ("00001", "00002"):
        path = folder / ("Split-Q4_K_M-%s-of-00002.gguf" % part)
        with urlopen(url + "/v1/hub/dir?path=" + quote(str(path)), timeout=5) as response:
            browsed = json.load(response)
        assert browsed["kind"] == "file" and [m["path"] for m in browsed["models"]] == [
            str(folder / "Split-Q4_K_M-00001-of-00002.gguf")], (part, browsed)


def check_flyx_tiers(url, root, packed, drafter):
    """A cached repository of .flyx tiers (flyx pack's) lists each one: in the cache by its file name, which loads it
    whatever the snapshot leaves out; in /v1/hub/files by its quantization, or its file name where another tier
    carries the same one. A drafter's .flyx among them is listed as a drafter, and is no tier."""
    repo, commit = "acme/Mini-flyx", "c" * 40
    rdir = root / "hub" / "models--acme--Mini-flyx"
    (rdir / "refs").mkdir(parents=True)
    (rdir / "refs" / "main").write_text(commit, encoding="ascii")
    snap = rdir / "snapshots" / commit
    snap.mkdir(parents=True)
    tiers = ["Mini-UD-IQ4_XS.flyx", "Mini-Q4_K_M.flyx", "Other-Q4_K_M.flyx"]
    for name in tiers:
        shutil.copyfile(packed, snap / name)
    shutil.copyfile(drafter, snap / "Mini-DFlash2-Q8_0.flyx")
    with urlopen(url + "/v1/hub/cached", timeout=5) as response:
        listed = {m["file"]: m for m in json.load(response)["models"] if m.get("repo") == repo}
    assert {f: m["name"] for f, m in listed.items() if m["kind"] == "flyx"} == {f: repo + ":" + f for f in tiers}, listed
    assert all(Path(m["path"]).parent == snap for m in listed.values()), listed
    assert listed["Mini-UD-IQ4_XS.flyx"]["quant"] == "UD-IQ4_XS", listed
    assert listed["Mini-DFlash2-Q8_0.flyx"]["kind"] == "drafter" and listed["Mini-DFlash2-Q8_0.flyx"]["drafter_kind"], listed
    with urlopen(url + "/v1/hub/files?repo=" + repo, timeout=5) as response:
        details = json.load(response)
    assert details["ggufs"] == [] and not details["drafter_repo"] and {f["file"]: f["name"] for f in details["flyx"]} == {
        "Mini-UD-IQ4_XS.flyx": repo + ":UD-IQ4_XS", "Mini-Q4_K_M.flyx": repo + ":Mini-Q4_K_M.flyx",
        "Other-Q4_K_M.flyx": repo + ":Other-Q4_K_M.flyx"}, details
    assert all(f["cached"] and Path(f["disk"]).parent == snap for f in details["flyx"]), details
    # One tier of the duplicated quantization downloaded: still by its file, not by a quantization the Hub's other
    # tier carries too.
    (snap / "Other-Q4_K_M.flyx").unlink()
    with urlopen(url + "/v1/hub/cached", timeout=5) as response:
        listed = [m["name"] for m in json.load(response)["models"] if m.get("repo") == repo and m["kind"] == "flyx"]
    assert sorted(listed) == [repo + ":Mini-Q4_K_M.flyx", repo + ":Mini-UD-IQ4_XS.flyx"], listed


if __name__ == "__main__":
    exe, asset, drafter, with_drafter = (Path(arg).resolve() for arg in sys.argv[1:])
    with tempfile.TemporaryDirectory(prefix="flyx-model-times-") as tmp:
        root = Path(tmp).resolve()  # Windows: the long name the server reports, not TEMP's 8.3 one (RUNNER~1)
        model = root / "test model.flyx"
        shutil.copyfile(asset, model)
        env = server_env(root, exe, HF_HOME=root, HF_HUB_CACHE=root / "hub", HF_HUB_OFFLINE="1", FLYX_MODELS_DIR=root)

        def checks(url):
            check_listing(url, root / "weights.gguf")
            check_drafter_alone(url, root, drafter, with_drafter)
            check_flyx_tiers(url, root, with_drafter, drafter)
            check_split_tables(url, root)
            check_failed_switch(url, root)  # last: it leaves the server with no model

        serve(exe, root, env, [str(model)], checks)
