# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""flyx pack on the command line: the files it reads are never its output, a GGUF is packed from the parts its
header says it has (a single file whose name looks like a split GGUF's part is one file), and a recommended list of
drafters is packed when every drafter in it opens (no auto, all or none, none twice, none the file lacks).

    pack_cli.py FLYX_EXE ASSETS
"""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

exe, assets = (Path(arg).resolve() for arg in sys.argv[1:])
env = {k: v for k, v in os.environ.items() if not k.upper().startswith("FLYX_")}
env["FLYX_BACKEND_DIR"] = str(exe.parent)
env["HF_HUB_OFFLINE"] = "1"


def pack(*args):
    r = subprocess.run([exe, "pack", *map(str, args)], env=env, capture_output=True, timeout=120,
                       stdin=subprocess.DEVNULL)
    return r.returncode, r.stderr.decode("utf-8", "replace")


def header(path):
    data = Path(path).read_bytes()
    (length,) = struct.unpack_from("<Q", data, 16)
    return json.loads(data[24:24 + length])


with tempfile.TemporaryDirectory(prefix="flyx-pack-cli-") as tmp:
    tmp = Path(tmp)
    model = assets / "tiny_gguf.gguf"
    # The recommendation's file as the output: refused, the file as it was.
    rec = tmp / "rec.json"
    rec.write_text('{"drafter": "none"}')
    rc, err = pack(model, "--recommended", rec, "-o", rec)
    assert rc != 0 and "a file it is packed from" in err and rec.read_text() == '{"drafter": "none"}', (rc, err)
    # The model as the output: refused.
    copy = tmp / "copy.gguf"
    shutil.copy(model, copy)
    rc, err = pack(copy, "-o", copy)
    assert rc != 0 and "a file it is packed from" in err and copy.read_bytes() == model.read_bytes(), (rc, err)
    # One GGUF named as a split's first part, a file beside it named as the second: the one file is packed.
    single = tmp / "Single-00001-of-00002.gguf"
    shutil.copy(model, single)
    (tmp / "Single-00002-of-00002.gguf").write_bytes(b"not a part of it")
    out = tmp / "single.flyx"
    rc, err = pack(single, "-o", out)
    assert rc == 0, (rc, err)
    names = [f["name"] for f in header(out)["packed"]["files"]]
    assert names == ["Single-00001-of-00002.gguf"], names
    # A split GGUF: its every part.
    split = assets / "tiny_q8_split-00001-of-00002.gguf"
    rc, err = pack(split, "-o", tmp / "split.flyx")
    assert rc == 0, (rc, err)
    names = [f["name"] for f in header(tmp / "split.flyx")["packed"]["files"]]
    assert names == ["tiny_q8_split-00001-of-00002.gguf", "tiny_q8_split-00002-of-00002.gguf"], names
    # A list of recommended drafters, fastest first: packed as given when each opens with the file's drafters.
    draft = assets / "tiny_draft_q8.gguf"
    rec.write_text('{"drafter": ["dflash2", "mtp"]}')
    rc, err = pack(model, "--drafter-file", draft, "--recommended", rec, "-o", tmp / "list.flyx")
    assert rc == 0 and header(tmp / "list.flyx")["recommended"]["drafter"] == ["dflash2", "mtp"], (rc, err)
    for bad in ('["dflash2", ""]', '["dflash2", "all"]', '["none", "mtp"]', '["dflash2", "auto"]', '["mtp", "mtp"]',
                '[]', '["dflash2", 3]'):
        rec.write_text('{"drafter": %s}' % bad)
        rc, err = pack(model, "--drafter-file", draft, "--recommended", rec, "-o", tmp / "bad.flyx")
        assert rc != 0 and "nor a list of named ones" in err and not (tmp / "bad.flyx").exists(), (bad, rc, err)
    rec.write_text('{"drafter": ["mtp", "dflash2"]}')  # no DFlash2 drafter bundled
    rc, err = pack(model, "--no-auto-drafters", "--recommended", rec, "-o", tmp / "bad.flyx")
    assert rc != 0 and "with drafter dflash2" in err and not (tmp / "bad.flyx").exists(), (rc, err)
    assert not [p.name for p in tmp.iterdir() if p.name.startswith(".flyx-pack-")], "a staging file left"
print("pack_cli: ok")
