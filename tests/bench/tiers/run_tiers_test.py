# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""bench/tiers/run_tiers.sh from speed to manifest, with a made-up flyx and nvidia-smi: what each phase leaves is what
the next one reads, and a flyx whose drafted text differs is caught.

    python3 tests/bench/tiers/run_tiers_test.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from check import check, finish  # noqa: E402

# A flyx that drafts with the drafter named, else with its packed file's first; the larger tier gets less context.
FLYX = '''#!/usr/bin/env python3
import json, os, struct, sys
command, model, *args = sys.argv[1:]
value = lambda flag: args[args.index(flag) + 1] if flag in args else None
data = open(model, "rb").read()
packed = json.loads(data[24:])["recommended"] if data.startswith(b"FLYX") else None
if command == "pack":
    header = json.dumps({"recommended": json.load(open(value("--recommended")))}).encode()
    open(value("-o"), "wb").write(b"FLYX" + bytes(4) + struct.pack("<IIQ", 2, 0, len(header)) + header)
    sys.exit()
word = None if "--no-spec" in args else value("--drafter") or (packed and packed["drafter"][0])
assert "--no-lookup" in args or "--rounds" not in args or not word
speed = {None: 150, "mtp": 200, "dflash2": 300}[word]
if command == "run":
    print("another reply" if os.environ.get("BROKEN") == word and word else "the reply")
    print(f"[prompt 9 (reused 0) | prefill 1.0 ms | 9 tokens in 9.0 ms = {speed}.0 tok/s | 3 rounds, 2.67 tokens/round, "
          "4.0 drafts/round | finish 1]", file=sys.stderr)
    if value("--rounds"):
        with open(value("--rounds"), "w") as f:
            f.write(json.dumps({"round": "prefill", "drafts": 0}) + "\\n")
            f.write(json.dumps({"round": f"{word} 4" if word else "0", "drafts": 4 if word else 0}) + "\\n")
else:
    out = open(value("--json"), "w")
    if "Large" in model and word == "dflash2":
        sys.exit("error: does not fit")
    json.dump({"ctx": 65536 if "Large" in model else 131072, "ctx_wanted": 131072, "rounds": ["0", f"{word} 4"],
               "prompts": [{"trace": [[1, 0, False, 0, 0]] + ([[3, 2, False, 1, 4]] if word else [])}]}, out)
'''
SMI = '''#!/usr/bin/env bash
case $* in
  *query-gpu=uuid*) echo GPU-1 ;;
  *lms*) while :; do echo 2048; sleep 0.01; done ;;
  *query-gpu=memory.total*) echo 24564 ;;
  *query-gpu=memory.used*) echo 10 ;;
  *) echo "RTX 4090, 610.57, 2500, 1300, 40, 60, 10, 24564" ;;
esac
'''
KLD = '''#!/usr/bin/env bash
echo "all  3072 positions  KL mean 0.0$([[ $1 == *Large* ]] && echo 1 || echo 2)00  p90 0.04  p99 0.10  \
same top-1  95.35%  ppl 4.100 (ref 4.000)"
'''
CONFIG = '''TIERS=("large org/m Large.gguf" "small org/m Small.gguf")
REF_REPO=org/m REF_FILES=(BF16.gguf)
DRAFTERS=(plain mtp df)
drafter_flags() {
  case $1 in
    plain) echo --no-spec ;; mtp) echo --drafter mtp ;; df) echo --drafter dflash2 --drafter-file org/df ;; *) return 1 ;;
  esac
}
VRAM_SIZES=(24) RAM_SIZES=(1) RANK_RAM=1
'''

with tempfile.TemporaryDirectory(prefix="flyx tiers ") as tmp:
    root = Path(tmp)
    for path, text in (("bin/flyx", FLYX), ("bin/nvidia-smi", SMI), ("bin/kld", KLD), ("m.sh", CONFIG),
                       ("models/org/m/Large.gguf", "GGUF"), ("models/org/m/Small.gguf", "GGUF")):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
        (root / path).chmod(0o755)
    out = root / "out"

    def phase(name, *args, **more):
        env = {**os.environ, "PATH": f"{root / 'bin'}{os.pathsep}{os.environ['PATH']}", "BIN": str(root / "bin"),
               "MODELS": str(root / "models"), "OUT": str(out), "REPS": "1", "FLYX_COMMIT": "abc1234", **more}
        p = subprocess.run(["bash", HERE.parents[2] / "bench/tiers/run_tiers.sh", name, root / "m.sh", *args], env=env,
                           capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout + p.stderr

    for name in ("speed", "kl", "fit", "table"):
        code, text = phase(name)
        check(code == 0, f"{name}: exit 0", text)
    check((out / "speed/mismatches.txt").read_text() == "", "speed: every drafted text plain decoding's")
    picks = {c: [(p["pick"], p["tier"], p["drafter"], p["ctx"]) for p in ps]
             for c, ps in json.loads((out / "cards.json").read_text())["cards"].items()}
    want = [("quality", "large", "mtp", {"1": 65536}), ("long context", "small", "df", {"1": 131072})]
    check(picks == {"24": want, "24h": want}, "table: the picks of fit's loads and speed's runs", picks)

    for tier, drafter in (("large", "mtp"), ("small", "df")):
        code, text = phase("pack", tier)
        check(code == 0 and (out / "pack" / f"{tier.title()}.flyx").exists(), f"pack: {tier}", text)
        check(json.loads((out / "pack" / tier / "recommended.json").read_text())["measured"]["configurations"][-1]
              == drafter, f"pack: {tier}'s file records the card table's drafter")
    code, text = phase("verify")
    check(code == 0 and text.count("| yes |") == 2, "verify: both files as the card table says", text)
    code, text = phase("manifest")
    check(code == 0 and [c["quality"]["file"] for c in json.loads((out / "pack/flyx-tiers.json").read_text())["cards"]]
          == ["Large.flyx"] * 2, "manifest: written", text)

    code, text = phase("pack", "small", "df", BROKEN="dflash2")
    check(code != 0 and not (out / "pack/Small.flyx").exists(), "pack: a file whose text differs stays out", text)
    code, text = phase("speed", BROKEN="mtp", CARD="24")
    check(code == 0 and (out / "speed.24G/mismatches.txt").read_text().count("mtp") == 8,
          "speed: a drafter whose text differs listed, for each tier and workload", text)
    check(phase("speed", CARD="16")[0] != 0, "speed: CARD another card than this GPU refused")

sys.exit(finish("run_tiers_test"))
