# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""How far the prefill planner's own shape is from the best shape measured on the GPU, for one or two builds.

    python -I bench/ab/planner_oracle.py --side A=PATH/flyx.exe [--side B=PATH/flyx.exe]
        --model NAME=MODEL.gguf[@CTX] [--model ...] --text PROMPT.txt
        [--rows 64,90,512,2048,8192,16384,32768] [--shapes lbl:1024,lbl:2048,lbl:4096,lbl:8192,lbl:16384,pbp]
        [--forced-min-rows 2048] [-n 64] [--reps 3] [--warmup 1] [--out-dir DIR] [--extra "--backend-opt K=V ..."]

For every model, row count and side it runs `flyx bench` on one prompt of exactly that many tokens (the text's
tokens repeated, rotated per point so no prefix is reused, in a fresh process each, as a server's first request of
that size meets it). The first run of a new size pays a cold start of hundreds of ms at wide rows whichever build
runs it, so --warmup untimed runs take it and the sides' timed runs take turns (A B B A ...):

  - auto: the planner's own shape (`-v`: plan and alloc ms, order, pass and sub rows, est move_in/exec, held), the
    prefill time, the decode speed after it and the decode layout's publish (alloc) time;
  - forced: each --shapes entry exported by `flyx solve-plan --rows R --solve-order O [--solve-sub-rows S]` and run
    with `--resource-plan-file` (lbl shapes only where R exceeds their sub rows; none below --forced-min-rows). A
    plan solved in its own process can miss the bench's budget by the VRAM the two processes see free; one the load
    refuses as over budget is solved again with each --solve-reserves value as --vram-reserve until one loads.

The oracle is the fastest prefill measured at the point (auto included). Regret = auto / oracle - 1; predicted is
the planner's est move_in + exec against the measured prefill. With two sides it also prints B against A for the
auto runs (prefill, plan and alloc ms at prefill and decode, decode tok/s). The raw records land in --out-dir
(bench JSON, stderr, exported plans) and a summary in DIR/oracle.json.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys

PLAN_RE = re.compile(
    r"unified plan \(rows=(\d+), pos=(\d+)\): pass_rows=(\d+) order=(\w+) sub_rows=(\d+).*?"
    r"plan=([0-9.]+) ms alloc=([0-9.]+) ms(?: \| est move_in=([0-9.]+) exec=([0-9.]+) move_to_decode=([0-9.]+) ms)?"
    r"(?: \| held=([0-9.]+) MiB)?")
DECODE_RE = re.compile(r"unified decode layout \(pos=(\d+).*?plan=([0-9.]+) ms, alloc=([0-9.]+) ms")


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", action="append", required=True, help="NAME=PATH to a flyx executable (one or two)")
    ap.add_argument("--model", action="append", required=True, help="NAME=MODEL[@CTX]")
    ap.add_argument("--text", required=True, help="a text file whose tokens make every prompt")
    ap.add_argument("--rows", default="64,90,512,2048,8192,16384,32768")
    ap.add_argument("--shapes", default="lbl:1024,lbl:2048,lbl:4096,lbl:8192,lbl:16384,pbp",
                    help="forced shapes: lbl:SUB_ROWS or pbp, comma-separated; empty for auto alone")
    ap.add_argument("--forced-min-rows", type=int, default=2048, help="no forced shapes below this many rows")
    ap.add_argument("-n", type=int, default=64, help="decode tokens after each prefill")
    ap.add_argument("--reps", type=int, default=3, help="timed runs of every point and side (the median is reported);"
                    " the sides take turns in ABBA order")
    ap.add_argument("--warmup", type=int, default=1, help="untimed runs of every point before the timed ones")
    ap.add_argument("--out-dir", default="planner_oracle_out")
    ap.add_argument("--extra", default="", help="more flyx bench arguments, space-separated")
    ap.add_argument("--solve-reserves", default="0.8,1.5,2.5",
                    help="--vram-reserve GB values solve-plan retries with when a forced plan misses the budget")
    a = ap.parse_args(argv)
    a.reserve_list = [float(x) for x in a.solve_reserves.split(",") if x]
    a.sides = [tuple(s.split("=", 1)) for s in a.side]
    if len(a.sides) > 2 or any(len(s) != 2 for s in a.sides):
        ap.error("--side takes NAME=PATH, once or twice")
    a.models = []
    for spec in a.model:
        name, _, rest = spec.partition("=")
        path, _, ctx = rest.rpartition("@") if "@" in rest else (rest, "", "")
        if not name or not path:
            ap.error(f"--model {spec}: NAME=MODEL[@CTX]")
        a.models.append((name, path, int(ctx) if ctx else 0))
    a.row_list = [int(r) for r in a.rows.split(",") if r]
    a.shape_list = []
    for s in a.shapes.split(","):
        if not s:
            continue
        order, _, sub = s.partition(":")
        if order not in ("lbl", "pbp") or (order == "lbl" and not sub.isdigit()):
            ap.error(f"--shapes {s}: lbl:SUB_ROWS or pbp")
        a.shape_list.append((order, int(sub) if sub else 0))
    return a


def tokenize(exe, model, text_path):
    out = subprocess.run([exe, "tokenize", model, "-f", text_path], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"flyx tokenize {model} -f {text_path} failed ({out.returncode}): {out.stderr.strip()}")
    ids = [int(t) for t in out.stdout.split()]
    if not ids:
        raise SystemExit(f"tokenize gave no tokens for {text_path}")
    return ids


def write_prompt(path, base, rows, rotate):
    ids = [base[(rotate + j) % len(base)] for j in range(rows)]
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ids": ids, "prefix_reuse": False}) + "\n")


def run_bench(exe, model, ctx, prompt, n, extra, stem, plan_file=None):
    cmd = [exe, "bench", model, "--prompts", prompt, "-n", str(n), "--ignore-eos", "-v", "--json", stem + ".json"]
    if ctx:
        cmd += ["--ctx", str(ctx)]
    if plan_file:
        cmd += ["--resource-plan-file", plan_file]
    cmd += extra
    with open(stem + ".err", "w", encoding="utf-8", errors="replace") as err:
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=err).returncode
    rec = {"rc": rc, "ok": False}
    if rc != 0 or not os.path.exists(stem + ".json") or os.path.getsize(stem + ".json") == 0:
        with open(stem + ".err", encoding="utf-8", errors="replace") as f:
            log = f.read()
        rec["over_budget"] = "does not fit the device budget" in log
        rec["oom"] = ("out of memory" in log.lower()) or ("OutOfDeviceMemory" in log)
        return rec
    with open(stem + ".json", encoding="utf-8") as f:
        j = json.load(f)
    p = j["prompts"][0]
    rec.update(ok=True, prefill_ms=p["prefill_ms"], plan_ms=p["plan_ms"], decode_tok_s=j.get("decode_tok_s"),
               tokens_per_round=j.get("tokens_per_round"))
    with open(stem + ".err", encoding="utf-8", errors="replace") as f:
        log = f.read()
    m = PLAN_RE.search(log)
    if m:
        rec.update(order=m.group(4), pass_rows=int(m.group(3)), sub_rows=int(m.group(5)),
                   alloc_ms=float(m.group(7)))
        if m.group(8):
            rec["est_ms"] = float(m.group(8)) + float(m.group(9))
        if m.group(11):
            rec["held_mib"] = float(m.group(11))
    d = DECODE_RE.search(log)
    if d:
        rec["decode_alloc_ms"] = float(d.group(3))
    rec["oom"] = ("out of memory" in log.lower()) or ("OutOfDeviceMemory" in log)
    return rec


def solve(exe, model, ctx, rows, order, sub, path, reserve_gb=None):
    cmd = [exe, "solve-plan", model, "--rows", str(rows), "--solve-order", order, "--out", path]
    if ctx:
        cmd += ["--ctx", str(ctx)]
    if order == "lbl":
        cmd += ["--solve-sub-rows", str(sub)]
    if reserve_gb is not None:
        cmd += ["--vram-reserve", f"{reserve_gb:g}"]
    return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def run_forced(exe, model, ctx, rows, order, sub, prompt, n, extra, stem, reserves):
    """Exports the shape and runs it; a plan solved in its own process can miss the bench process's budget by the
    VRAM the two see free, so a plan the load refuses as over budget is solved again with a larger reserve."""
    for reserve in [None] + reserves:
        plan = f"{stem}.plan.json"
        if not solve(exe, model, ctx, rows, order, sub, plan, reserve):
            return {"ok": False, "solve_failed": True}
        rec = run_bench(exe, model, ctx, prompt, n, extra, stem, plan)
        rec["solve_reserve_gb"] = reserve
        if rec.get("ok") or not rec.get("over_budget"):
            return rec
    return rec


def median_rec(recs):
    ok = [r for r in recs if r.get("ok")]
    if not ok:
        return {"ok": False, "oom": any(r.get("oom") for r in recs)}
    out = dict(ok[0])
    for k in ("prefill_ms", "plan_ms", "alloc_ms", "decode_alloc_ms", "decode_tok_s", "est_ms"):
        vals = [r[k] for r in ok if r.get(k) is not None]
        if vals:
            out[k] = statistics.median(vals)
    out["runs"] = len(ok)
    reserves = [r.get("solve_reserve_gb") for r in ok if r.get("solve_reserve_gb") is not None]
    if reserves:
        out["solve_reserve_gb"] = max(reserves)
    out["oom"] = any(r.get("oom") for r in recs)
    return out


def shape_name(order, sub):
    return f"lbl/{sub}" if order == "lbl" else "pbp"


def fmt(v, spec=".1f"):
    return "-" if v is None else format(v, spec)


def main(argv):
    a = parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    extra = a.extra.split() if a.extra else []
    summary = []
    for mi, (mname, mpath, ctx) in enumerate(a.models):
        base = tokenize(a.sides[0][1], mpath, a.text)
        for ri, rows in enumerate(a.row_list):
            rotate = 97 * (mi * len(a.row_list) + ri)
            point = {"model": mname, "rows": rows, "sides": {}}
            prompts = {}
            for sname, _ in a.sides:
                prompts[sname] = os.path.join(a.out_dir, f"{mname}_{rows}_{sname}.prompt.jsonl")
                write_prompt(prompts[sname], base, rows, rotate)
            # The first run of a new prompt size pays a cold start (hundreds of ms at wide rows, whichever build runs
            # it): an untimed run takes it, and the timed runs take turns in ABBA order.
            for k in range(a.warmup):
                sname, exe = a.sides[0]
                run_bench(exe, mpath, ctx, prompts[sname], a.n, extra,
                          os.path.join(a.out_dir, f"{mname}_{rows}_{sname}_warmup_{k}"))
            autos = {sname: [] for sname, _ in a.sides}
            for k in range(a.reps):
                for sname, exe in (a.sides if k % 2 == 0 else a.sides[::-1]):
                    stem0 = os.path.join(a.out_dir, f"{mname}_{rows}_{sname}")
                    autos[sname].append(run_bench(exe, mpath, ctx, prompts[sname], a.n, extra, f"{stem0}_auto_{k}"))
            for sname, exe in a.sides:
                stem0 = os.path.join(a.out_dir, f"{mname}_{rows}_{sname}")
                prompt = prompts[sname]
                auto = median_rec(autos[sname])
                forced = {}
                if rows >= a.forced_min_rows:
                    for order, sub in a.shape_list:
                        if order == "lbl" and sub >= rows:
                            continue
                        forced[shape_name(order, sub)] = median_rec([
                            run_forced(exe, mpath, ctx, rows, order, sub, prompt, a.n, extra,
                                       f"{stem0}_{order}{sub}_{k}", a.reserve_list)
                            for k in range(a.reps)])
                cands = [("auto", auto)] + list(forced.items())
                best = min((c for c in cands if c[1].get("ok")), key=lambda c: c[1]["prefill_ms"], default=None)
                side = {"auto": auto, "forced": forced}
                if best and auto.get("ok"):
                    side["oracle"] = best[0]
                    side["oracle_ms"] = best[1]["prefill_ms"]
                    side["regret_pct"] = 100.0 * (auto["prefill_ms"] / best[1]["prefill_ms"] - 1.0)
                point["sides"][sname] = side
                print(f"[{mname} rows={rows} {sname}] auto "
                      f"{auto.get('order', '?')}/{auto.get('sub_rows', '?')} {fmt(auto.get('prefill_ms'))} ms, "
                      f"oracle {side.get('oracle', '-')} {fmt(side.get('oracle_ms'))} ms", file=sys.stderr, flush=True)
            summary.append(point)
            with open(os.path.join(a.out_dir, "oracle.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=1)

    names = [s[0] for s in a.sides]
    print("| model | rows | side | auto shape | prefill ms | est ms | oracle | oracle ms | regret % | plan ms | "
          "alloc ms | decode alloc ms | decode tok/s | forced (ms) |")
    print("|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for pt in summary:
        for sname in names:
            s = pt["sides"][sname]
            au = s["auto"]
            shape = f"{au.get('order', '?')}/{au.get('sub_rows', '?')}" if au.get("ok") else ("OOM" if au.get("oom") else "fail")
            def cell(k, v):
                if not v.get("ok"):
                    return f"{k} {'OOM' if v.get('oom') else 'fail'}"
                r = v.get("solve_reserve_gb")
                return f"{k} {fmt(v.get('prefill_ms'), '.0f')}" + (f" (r{r:g})" if r is not None else "")

            forced = ", ".join(cell(k, v) for k, v in s["forced"].items())
            print(f"| {pt['model']} | {pt['rows']} | {sname} | {shape} | {fmt(au.get('prefill_ms'))} | "
                  f"{fmt(au.get('est_ms'))} | {s.get('oracle', '-')} | {fmt(s.get('oracle_ms'))} | "
                  f"{fmt(s.get('regret_pct'))} | {fmt(au.get('plan_ms'))} | {fmt(au.get('alloc_ms'))} | "
                  f"{fmt(au.get('decode_alloc_ms'))} | {fmt(au.get('decode_tok_s'))} | {forced or '-'} |")
    if len(names) == 2:
        a_name, b_name = names
        print(f"\n{b_name} against {a_name} (auto runs; negative = {b_name} faster, except tok/s):\n")
        print("| model | rows | prefill % | plan ms | alloc ms | decode alloc ms | decode tok/s % |")
        print("|---|---:|---:|---|---|---|---:|")

        def pct(x, y):
            return None if x is None or y is None or x == 0 else 100.0 * (y / x - 1.0)

        for pt in summary:
            ra, rb = pt["sides"][a_name]["auto"], pt["sides"][b_name]["auto"]
            pair = lambda k: f"{fmt(ra.get(k))} -> {fmt(rb.get(k))}"  # noqa: E731
            print(f"| {pt['model']} | {pt['rows']} | {fmt(pct(ra.get('prefill_ms'), rb.get('prefill_ms')), '+.1f')} | "
                  f"{pair('plan_ms')} | {pair('alloc_ms')} | {pair('decode_alloc_ms')} | "
                  f"{fmt(pct(ra.get('decode_tok_s'), rb.get('decode_tok_s')), '+.1f')} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
