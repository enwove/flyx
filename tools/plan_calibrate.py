# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The plan chooser's calibration (core/plan/chooser.h) from forced-path runs.

Each `flyx bench --prompts ... --json FILE` record of a load whose plan shadow ran (FLYX_PLAN_SHADOW, the default)
carries, per prompt, the plan that ran, what it measured, the model's inputs and every candidate's forecast on its
own layout.  Run every cold-expert path (`--backend-opt expert_path=mapped|hybrid|cpu`), plain and with the drafter,
at each context on one machine; then:

  plan_calibrate.py check  RECORD...            the Python model reproduces each record's C++ forecasts
  plan_calibrate.py fit    RECORD... -o FILE    fit the machine's calibration (a "flyx plan calibration 1" file)
  plan_calibrate.py validate RECORD... [-c FILE] [--holdout]
                                                every run's forecast of every other path in its cell against what
                                                that path measured: errors, and whether the forecast ranks the
                                                paths as they measured (--holdout: each context fitted without it)

A cell is (machine, model, context, drafter mode); its runs are the paths.  Standard library only.
"""
import argparse
import itertools
import json
import math
import re
import statistics
import sys

MAPPED, HYBRID, CPU = 1, 2, 3
NAMES = {0: "none", 1: "mapped", 2: "hybrid", 3: "cpu"}

SCALARS = ["mapped_eff", "scan_eff", "mapped_exposed", "cpu_exposed", "dedup", "cpu_eff", "cpu_rows", "cpu_visit_ms",
           "cpu_round_ms", "cpu_miss", "hybrid_eff", "hybrid_rows", "gpu_rows", "gpu_rows_mpos", "gpu_exact_ms", "gpu_strata_ms", "pass_fixed_ms",
           "pass_row_ms", "pass_attn_ms"]
DEFAULTS = {"mapped_eff": 1, "scan_eff": 1, "mapped_exposed": 1, "cpu_exposed": 1, "dedup": 0, "cpu_eff": 1,
            "cpu_rows": 0, "cpu_visit_ms": 0, "cpu_round_ms": 0, "cpu_miss": 1, "hybrid_eff": 1, "hybrid_rows": 0,
            "gpu_rows": 0, "gpu_rows_mpos": 0,
            "gpu_exact_ms": 0, "gpu_strata_ms": 0, "pass_fixed_ms": 0, "pass_row_ms": 0, "pass_attn_ms": 0}
# The values the engine's parser takes for each scalar (core/plan/chooser.cpp decode_calibration's Domain): above 0,
# any finite value, else at least 0.  A calibration this tool writes or checks must also load there.
POSITIVE = {"mapped_eff", "scan_eff", "cpu_eff", "cpu_miss", "hybrid_eff"}
ANY_SIGN = {"hybrid_rows", "gpu_rows_mpos"}
# Strict ASCII grammars matching core/plan/chooser.cpp's decode_calibration (line breaks on '\n' with optional
# trailing '\r', field breaks on ASCII ' '/'\t' only, comments at column 0, full-token decimal/hex numbers).
_CALIB_MAGIC = "flyx plan calibration 1"
_SPACE_RE = re.compile(r"[ \t]+")
_HEX_RE = re.compile(r"^(?:0[xX])?[0-9a-fA-F]+\Z")
_INT_RE = re.compile(r"^[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


def _parse_hex64_nonzero(tok):
    if not _HEX_RE.match(tok):
        raise ValueError("bad machine line")
    digits = tok[2:] if tok[:2] in ("0x", "0X") else tok
    digits = digits.lstrip("0")
    if not digits or len(digits) > 16:
        raise ValueError("bad machine line")
    return int(digits, 16)


def _parse_int(tok, label):
    if not _INT_RE.match(tok):
        raise ValueError("bad " + label)
    neg = tok[0] == "-"
    digits = (tok[1:] if tok[0] in "+-" else tok).lstrip("0")
    if len(digits) > 10:
        raise ValueError("bad " + label)
    v = -int(digits, 10) if (neg and digits) else (int(digits, 10) if digits else 0)
    if not -(1 << 31) <= v < (1 << 31):
        raise ValueError("bad " + label)
    return v


def _parse_float(tok, label):
    if not _FLOAT_RE.match(tok):
        raise ValueError("bad " + label)
    v = float(tok)
    if not math.isfinite(v):
        raise ValueError("non-finite " + label)
    return v


def new_calibration():
    c = dict(DEFAULTS)
    c["machine"] = 0
    c["pass_ms"] = [0.0, 0.0, 0.0, 0.0]
    c["pass_row_extra_ms"] = [0.0, 0.0, 0.0, 0.0]
    c["switch_ms"] = [[0.0] * 4 for _ in range(4)]
    c["measured_rounds"] = [0, 0, 0, 0]
    return c


def decode_calibration(text):
    if not text:
        raise ValueError("not a plan calibration")
    lines = text.split("\n")
    first = lines[0][:-1] if lines[0].endswith("\r") else lines[0]
    if not first.startswith(_CALIB_MAGIC) or any(ch not in (" ", "\t") for ch in first[len(_CALIB_MAGIC):]):
        raise ValueError("not a plan calibration")
    c = new_calibration()
    for raw in lines[1:]:
        line = raw[:-1] if raw.endswith("\r") else raw
        if not line or line[0] == "#":
            continue
        f = [tok for tok in _SPACE_RE.split(line) if tok]
        if not f:
            continue
        if f[0] == "machine":
            if len(f) != 2:
                raise ValueError("bad machine line")
            c["machine"] = _parse_hex64_nonzero(f[1])
        elif f[0] in ("pass_ms", "pass_row_extra_ms"):
            if len(f) != 5:
                raise ValueError("bad " + f[0] + " line")
            c[f[0]] = [_parse_float(v, f[0]) for v in f[1:5]]
        elif f[0] == "switch_ms":
            if len(f) != 4:
                raise ValueError("bad switch_ms line")
            a = _parse_int(f[1], "switch_ms entry")
            b = _parse_int(f[2], "switch_ms entry")
            v = _parse_float(f[3], "switch_ms entry")
            if not (0 <= a < 4 and 0 <= b < 4 and v >= 0):
                raise ValueError("bad switch_ms entry")
            c["switch_ms"][a][b] = v
        elif f[0] == "measured_rounds":
            if len(f) != 3:
                raise ValueError("bad measured_rounds line")
            p = _parse_int(f[1], "measured_rounds entry")
            n = _parse_int(f[2], "measured_rounds entry")
            if not (0 <= p < 4 and n >= 0):
                raise ValueError("bad measured_rounds entry")
            c["measured_rounds"][p] = n
        elif f[0] in DEFAULTS:
            if len(f) != 2:
                raise ValueError("bad " + f[0] + " line")
            v = _parse_float(f[1], f[0])
            if (f[0] in POSITIVE and not v > 0) or (f[0] not in POSITIVE | ANY_SIGN and not v >= 0):
                raise ValueError("out-of-range " + f[0])
            c[f[0]] = v
        else:
            raise ValueError("unknown key " + f[0])
    return c


_CALIB_MAX_BYTES = 64 << 10


def read_calibration_file(path):
    with open(path, "rb") as fh:
        raw = fh.read(_CALIB_MAX_BYTES + 1)
    if not raw:
        raise ValueError("not a plan calibration")
    if len(raw) > _CALIB_MAX_BYTES:
        raise ValueError("calibration file exceeds 64 KiB limit")
    # Preserve raw bytes without universal-newline translation, matching core/interfaces/atomic_file.h read_small_file.
    return decode_calibration(raw.decode("latin-1"))


def encode_calibration(c):
    # The engine writes no machine line for 0, and refuses one that says 0.
    s = "flyx plan calibration 1\n" + ("machine %016x\n" % c["machine"] if c["machine"] else "")
    for k in SCALARS:
        s += "%s %.6g\n" % (k, c[k])
    s += "pass_ms %s\n" % " ".join("%.6g" % v for v in c["pass_ms"])
    if any(c.get("pass_row_extra_ms", [0, 0, 0, 0])):
        s += "pass_row_extra_ms %s\n" % " ".join("%.6g" % v for v in c["pass_row_extra_ms"])
    for path in range(4):
        if c["measured_rounds"][path]:
            s += "measured_rounds %d %d\n" % (path, c["measured_rounds"][path])
    for a in range(4):
        for b in range(4):
            if c["switch_ms"][a][b] > 0:
                s += "switch_ms %d %d %.6g\n" % (a, b, c["switch_ms"][a][b])
    return s


# ---- the model: chooser.cpp, line for line ---------------------------------------------------------------------


def gpu_at(c, l, length, rows):
    s = max(0, min(length, l["strata_from"]))
    past = max(0, length - l["strata_from"])
    return (c["gpu_exact_ms"] * s + c["gpu_strata_ms"] * past) / 1e6 * max(1, rows) ** c["gpu_rows"]


def whole_pair_ratio(r):
    link = r["mapped"] if r["mapped"] > 0 else r["link"]
    rate = r["cpu"][1]
    if not link > 0 or not rate > 0:
        return 0.0
    a, b = 1 / link, 1 / rate
    t = a * b / (a + b)
    cpu = max(r["cpu"][0], r["cpu"][1])
    if cpu > 0:
        t = max(t, 1 / cpu)
    return t / a


def hybrid_ratio(r, rounds):
    link = r["mapped"] if r["mapped"] > 0 else r["link"]
    exact = r["hybrid"][min(max(rounds, 0), 2)]
    if not link > 0 or not exact > 0:
        return 0.0
    a, b = 1 / link, 1 / exact
    s = min(1.0, 3 * a / (2 * (a + b)))
    t = max(a * (1 - 2 * s / 3), b * 2 * s / 3)
    cpu = max(r["cpu"][0], r["cpu"][1])
    if cpu > 0:
        t = max(t, 1 / cpu)
    return t / a


def passes_of(rows, pass_rows):
    return (rows + pass_rows - 1) // pass_rows if pass_rows > 0 and rows > 0 else 0


def modelled_prompt_ms(c, path, pass_rows, start, rows):
    ms, at = 0.0, 0
    while at < rows:
        r = min(pass_rows, rows - at)
        mid = start + at + r / 2.0
        q = min(max(path, 0), 3)
        ms += c["pass_fixed_ms"] + (c["pass_row_ms"] + c.get("pass_row_extra_ms", [0] * 4)[q]) * r + \
            c["pass_attn_ms"] * r * mid / 1e6 + c["pass_ms"][q]
        at += pass_rows
    return ms


def round_ms(inp, c, path, rounds, gpu_order, l, length, rows, cold_pairs, gpu_ms):
    sh, rt = inp["shape"], inp["rates"]
    mapped_rate = (rt["mapped"] if rt["mapped"] > 0 else rt["link"]) * c["mapped_eff"]
    scan_rate = rt["link"] * c["scan_eff"]
    R = max(1, rows)
    scan_row = l.get("hosted_copy_row_bytes", l["hosted"] * sh["copy_bytes"])
    exact_row = l.get("exact_host_row_bytes", sh["states"] * sh["kv_bytes"])
    scan_bytes = scan_row * length if length >= l["strata_from"] else 0.0
    exact_bytes = exact_row * max(0, length - l["device_positions"]) \
        if l.get("copies", 1) == 0 or length < l["strata_from"] else 0.0
    p = {"gpu": gpu_ms, "cold": 0.0, "scan": 0.0, "exact": 0.0, "fixed": 0.0}
    p["exact"] = exact_bytes / mapped_rate * 1e3 if mapped_rate > 0 else 0.0
    if rt["link"] > 0:
        sink = l.get("qsa_sink")
        qsa_rows = R if sink is None else min(R, max(0, length - sink))
        p["exact"] += l.get("qsa_round_bytes", 0) * qsa_rows / rt["link"] * 1e3
    scan_ms = scan_bytes / scan_rate * 1e3 if scan_rate > 0 else 0.0
    pair_bytes = cold_pairs * sh["expert_bytes"]
    if path == CPU:
        cpu = rt["cpu"][1 if gpu_order else 0] * c["cpu_eff"]
        p["cold"] = pair_bytes / cpu * 1e3 * R ** (-c["cpu_rows"]) if cpu > 0 else 0.0
        p["fixed"] = sh["moe_visits"] * c["cpu_visit_ms"] + c["cpu_round_ms"]
        p["scan"] = scan_ms * c["cpu_exposed"]
    else:
        cold = pair_bytes * R ** (-c["dedup"]) / mapped_rate * 1e3 if mapped_rate > 0 else 0.0
        if path == HYBRID:
            cold *= (whole_pair_ratio(rt) if gpu_order else hybrid_ratio(rt, rounds)) * c["hybrid_eff"] * \
                R ** c["hybrid_rows"]
        p["cold"] = cold
        p["scan"] = scan_ms * c["mapped_exposed"]
    return sum(p.values()), p


def cold_pairs_on(c, o, path, rows):
    if not o["cold_pairs"] > 0 or o["rows"] <= 0:
        return 0.0
    per_row = o["cold_pairs"] / o["rows"]
    miss = c["cpu_miss"] if c["cpu_miss"] > 0 else 1
    if o["path"] in (MAPPED, HYBRID) and path == CPU and o.get("cold_pairs_cpu", 0) > 0:
        return o["cold_pairs_cpu"] / o["rows"] * max(1, rows)
    if o["path"] in (MAPPED, HYBRID) and path == CPU:
        per_row *= miss
    if o["path"] == CPU and path in (MAPPED, HYBRID):
        per_row /= miss
    return per_row * max(1, rows)


def path_ms(inp, c, o, l):
    hw = o.get("hybrid_whole", -1)
    order = bool(hw) if o["path"] == HYBRID and hw is not None and hw >= 0 else inp["loaded"]["gpu_order"]
    _, p = round_ms(inp, c, o["path"], inp["loaded"]["rounds"], order, l, o["length"], o["rows"], o["cold_pairs"], 0)
    cold = o["cpu_ms"] if o["path"] == CPU and o["cpu_ms"] > 0 else p["cold"]
    return cold + p["scan"] + p["exact"] + p["fixed"]


def prompt_ms(c, o, path, pass_rows, start, rows, observed_qsa=0):
    if rows <= 0:
        return 0.0
    model = c["pass_fixed_ms"] > 0 or c["pass_row_ms"] > 0 or c["pass_attn_ms"] > 0
    if o["prompt_ms"] > 0 and o["prompt_rows"] > 0:
        o_pass = (o["prompt_rows"] + o["passes"] - 1) // o["passes"] if o["passes"] > 0 else pass_rows
        o_base = modelled_prompt_ms(c, 0, o_pass, o["prompt_start"], o["prompt_rows"]) if model else 0
        base = modelled_prompt_ms(c, 0, pass_rows, start, rows) if model else 0
        rx = c.get("pass_row_extra_ms", [0.0] * 4)
        oq, q = min(max(o["path"], 0), 3), min(max(path, 0), 3)
        own = o["prompt_ms"] - observed_qsa - passes_of(o["prompt_rows"], o_pass) * c["pass_ms"][oq] - o["prompt_rows"] * rx[oq]
        scaled = own * base / o_base if model and o_base > 0 else own * rows / o["prompt_rows"]
        return max(0.0, scaled) + passes_of(rows, pass_rows) * c["pass_ms"][q] + rows * rx[q]
    return modelled_prompt_ms(c, path, pass_rows, start, rows) if model else 0.0


def loaded_candidate(inp):
    ld = inp["loaded"]
    return {"prefill": ld["path"], "decode": ld["path"], "rounds": ld["rounds"], "gpu_order": ld["gpu_order"],
            "pass_rows": ld["pass_rows"], "drafter": ld["drafter"], "drafter_freed": False, "lent_scratch": False}


def forecast_one(inp, c_given, o, req, cand, layout, ran_layout):
    """One candidate's forecast (chooser.cpp's forecast(), the loop's body)."""
    c = dict(c_given)
    if o["path"] == CPU and o["cpu_ms"] > 0 and o["cold_pairs"] > 0:
        empty = {"strata_from": 0, "hosted": 0, "device_positions": 0}
        _, p = round_ms(inp, c, CPU, inp["loaded"]["rounds"], inp["loaded"]["gpu_order"], empty, 0, o["rows"],
                        o["cold_pairs"], 0)
        if p["cold"] > 0:
            c["cpu_eff"] = c["cpu_eff"] * p["cold"] / o["cpu_ms"]
    if not layout["fits"] or layout.get("refused") or o["round_ms"] <= 0:
        return None
    g_obs = max(0.0, o["round_ms"] - path_ms(inp, c, o, ran_layout))
    g_obs_layout = gpu_at(c, ran_layout, o["length"], o["rows"])
    length = req["prompt_start"] + req["prompt_rows"] + max(0, req["outputs"]) // 2
    R = max(1, req["rows"]) if cand["drafter"] else 1
    tpr = max(1.0, req["tokens_per_round"]) if cand["drafter"] else 1.0
    g_rows = (R / max(1, o["rows"])) ** (c["gpu_rows"] + c["gpu_rows_mpos"] * length / 1e6)
    g = max(0.0, g_obs * g_rows + gpu_at(c, layout, length, R) - g_obs_layout * g_rows)
    pairs = cold_pairs_on(c, o, cand["decode"], R)
    rm, parts = round_ms(inp, c, cand["decode"], cand["rounds"], cand["gpu_order"], layout, length, R, pairs, g)
    out = {"round_ms": rm, "ms_per_token": rm / tpr, "parts": parts}
    out["decode_ms"] = out["ms_per_token"] * max(0, req["outputs"])
    rate = inp["rates"]["link"]
    def qsa_prompt(l, start, rows):
        after_sink = max(0, rows - max(0, (l.get("qsa_sink") or 0) - start))
        return l.get("qsa_prompt_bytes", 0) * after_sink / rate * 1e3 if rate > 0 else 0.0

    start, rows = req["prompt_start"], req["prompt_rows"]
    if layout.get("qsa_sink") is None and ran_layout.get("qsa_sink") is None and rate > 0:
        delta = layout.get("qsa_prompt_bytes", 0) - ran_layout.get("qsa_prompt_bytes", 0)
        out["prefill_ms"] = max(0, prompt_ms(c, o, cand["prefill"], cand["pass_rows"], start, rows)
                                + delta * max(0, rows) / rate * 1e3)
    else:
        observed_qsa = qsa_prompt(ran_layout, o["prompt_start"], o["prompt_rows"])
        qsa_ms = qsa_prompt(layout, start, rows)
        matched_prompt = (rows > 0 and o["prompt_ms"] > 0 and start == o["prompt_start"] and
                          rows == o["prompt_rows"] and cand["prefill"] == o["path"] and
                          cand["pass_rows"] == inp["loaded"]["pass_rows"] and qsa_ms == observed_qsa)
        out["prefill_ms"] = (o["prompt_ms"] if matched_prompt else
                             prompt_ms(c, o, cand["prefill"], cand["pass_rows"], start, rows, observed_qsa) + qsa_ms)
    out["hypothetical"] = cand.get("lent_scratch", cand.get("borrowed_scratch", False))
    sw = c["switch_ms"]
    lp = inp["loaded"]["path"]
    out["switch_ms"] = (sw[lp][cand["prefill"]] if cand["prefill"] != lp else 0) + \
        (sw[cand["prefill"]][cand["decode"]] if cand["decode"] != cand["prefill"] else 0)
    out["whole_ms"] = out["prefill_ms"] + out["switch_ms"] + out["decode_ms"]
    mask = c.get("measured_rounds", [0, 0, 0, 0])[min(max(cand["decode"], 0), 3)]
    out["supported"] = not mask or bool(mask & (1 << min(max(cand["rounds"], 0), 2))) or cand == loaded_candidate(inp)
    return out


def choose(fs, incumbent, slack=0.05, min_gain=0.02):
    """chooser.cpp's choose(): fs a list of forecasts (None: infeasible); the index chosen."""
    inc = fs[incumbent] if 0 <= incumbent < len(fs) else None
    best = -1
    for i, f in enumerate(fs):
        if f is None or f.get("hypothetical"):
            continue
        if inc is not None and i != incumbent:
            if f["prefill_ms"] + f["switch_ms"] > (1 + slack) * inc["prefill_ms"] + 1e-9 or                     f["round_ms"] > (1 + slack) * inc["round_ms"] + 1e-9:
                continue
        if best < 0 or f["whole_ms"] < fs[best]["whole_ms"]:
            best = i
    if inc is None or best < 0 or best == incumbent:
        return best
    saved = inc["whole_ms"] - fs[best]["whole_ms"]
    return best if saved >= min_gain * inc["whole_ms"] and saved >= 3 * fs[best]["switch_ms"] else incumbent


def replay(run, calib):
    """Every candidate of a run forecast under `calib`, and the choice; per-phase and borrowed plans included."""
    rl = ran_layout(run)
    cands = run["plan"]["matched"]
    fs, inc = [], -1
    lc = loaded_candidate(run["inputs"])
    if cands and "borrowed_scratch" in cands[0].get("candidate", {}) and "lent_scratch" not in cands[0]["candidate"]:
        lc["borrowed_scratch"] = lc.pop("lent_scratch")
    for i, fc in enumerate(cands):
        if fc["candidate"] == lc:
            inc = i
        ok = fc["feasible"] or fc.get("why", "").startswith("no cold")
        got = forecast_one(run["inputs"], calib, run["observed"], run["request"], fc["candidate"], layout_of(fc),
                           rl) if ok and fc["layout"]["fits"] else None
        fs.append(got if got and got["supported"] else None)
    return cands, fs, choose(fs, inc), inc


def cname(c):
    s = NAMES[c["prefill"]]
    if c["decode"] != c["prefill"]:
        s += ">" + NAMES[c["decode"]]
    if CPU in (c["prefill"], c["decode"]):
        s += "-gpu" if c["gpu_order"] else "-ggml"
    elif c["decode"] == HYBRID and c["gpu_order"]:
        s += "-whole"
    s += " %s %d%s %s" % (["mma", "vec", "q8"][c["rounds"]], c["pass_rows"],
                          "L" if c.get("lent_scratch", c.get("borrowed_scratch", False)) else "",
                          "w" if c["drafter"] else ("P" if c["drafter_freed"] else "p"))
    return s


# ---- records --------------------------------------------------------------------------------------------------


def runs_of(files):
    """Every prompt record with a plan shadow: its observation, inputs, candidates and the C++ forecasts."""
    runs = []
    for name in files:
        with open(name, encoding="utf-8") as f:
            rec = json.load(f)
        for p in rec.get("prompts", []):
            plan = p.get("plan")
            if not plan:
                continue
            inp = plan["inputs"]
            inp["rates"].setdefault("mapped", 0)
            m = plan["measured"]
            o = {"path": inp["loaded"]["path"], "rows": max(1, round(m["rows"])), "length": m["length"],
                 "round_ms": m["round_ms"], "tokens_per_round": m["tokens_per_round"],
                 "cold_pairs": m["cold_pairs"], "cold_pairs_cpu": m.get("cold_pairs_cpu_path", 0),
                 "hybrid_whole": m.get("hybrid_whole", -1),
                 "cpu_ms": m["cpu_ms"], "prompt_rows": m["prompt_rows"],
                 "passes": m["passes"], "prompt_start": m["prompt_start"], "prompt_ms": m["prefill_ms"]}
            req = {"prompt_start": m["prompt_start"], "prompt_rows": m["prompt_rows"], "outputs": m["outputs"],
                   "rows": max(1, round(m["rows"])), "tokens_per_round": m["tokens_per_round"]}
            runs.append({"file": name, "record": rec, "plan": plan, "inputs": inp, "observed": o, "request": req,
                         "calibration": decode_calibration(inp["calibration"]), "ctx": rec.get("ctx"),
                         "model": rec.get("model", ""), "machine": inp["machine"],
                         "drafter": bool(inp["loaded"]["drafter"]),
                         "path": inp["loaded"]["path"], "gpu_order": bool(inp["loaded"]["gpu_order"]),
                         "measured_ms_per_token": m["round_ms"] / max(1.0, m["tokens_per_round"])})
    return runs


def layout_of(fc):
    l = fc["layout"]
    return {"fits": l["fits"], "device_positions": l["device_positions"], "strata_from": l["strata_from"],
            "hosted": l["hosted_copies"], "copies": l["copies"], "refused": l.get("refused", False),
            "qsa_round_bytes": l.get("qsa_round_bytes", 0), "qsa_prompt_bytes": l.get("qsa_prompt_bytes", 0),
            **{k: l[k] for k in ("qsa_sink", "hosted_copy_row_bytes", "exact_host_row_bytes") if k in l}}


def ran_layout(run):
    lc = loaded_candidate(run["inputs"])
    matched = run["plan"]["matched"]
    if matched and "borrowed_scratch" in matched[0].get("candidate", {}) and "lent_scratch" not in matched[0]["candidate"]:
        lc["borrowed_scratch"] = lc.pop("lent_scratch")
    for fc in matched:
        if fc["candidate"] == lc:
            return layout_of(fc)
    return None


def cmd_check(args):
    runs = runs_of(args.records)
    worst, n = 0.0, 0
    for run in runs:
        rl = ran_layout(run)
        if rl is None:
            continue
        for fc in run["plan"]["matched"]:
            if not fc["feasible"]:
                continue
            got = forecast_one(run["inputs"], run["calibration"], run["observed"], run["request"], fc["candidate"],
                               layout_of(fc), rl)
            if got is None:
                continue
            for key in ("round_ms", "prefill_ms", "whole_ms"):
                err = abs(got[key] - fc[key]) / max(1e-9, abs(fc[key])) if fc[key] else abs(got[key])
                worst = max(worst, err)
                n += 1
    print("check: %d forecasts of %d runs, worst relative difference %.2e" % (n, len(runs), worst))
    return 0 if worst < 1e-6 else 1


# ---- validation and fit --------------------------------------------------------------------------------------


def cell_of(run):
    return (run["machine"], run["model"], run["ctx"], run["drafter"])


def target_candidate(src, dst):
    """The candidate in src's list that dst ran: dst's path and order, src's rounds and passes; dst's drafter mode,
    on the drafter-free layout where dst loaded without the drafter src has."""
    for rounds in (dst["inputs"]["loaded"]["rounds"], src["inputs"]["loaded"]["rounds"]):
        base_want = {"prefill": MAPPED if dst["path"] == HYBRID else dst["path"], "decode": dst["path"],
                     "rounds": rounds, "gpu_order": dst["gpu_order"] if dst["path"] in (CPU, HYBRID) else False,
                     "pass_rows": src["inputs"]["loaded"]["pass_rows"], "drafter": dst["drafter"],
                     "drafter_freed": src["drafter"] and not dst["drafter"]}
        for key in ("lent_scratch", "borrowed_scratch"):
            w = dict(base_want)
            w[key] = False
            for fc in src["plan"]["matched"]:
                if fc["candidate"] == w:
                    return fc
    return None


def pairs_of(runs, same_mode=True):
    """(src, dst) with the same machine, model and context; same drafter mode unless asked."""
    out = []
    for a, b in itertools.permutations(runs, 2):
        if (a["machine"], a["model"], a["ctx"]) != (b["machine"], b["model"], b["ctx"]):
            continue
        if (a["observed"]["prompt_start"] > 0) != (b["observed"]["prompt_start"] > 0):
            continue  # a restored prefix's placement came from other routes than a fresh prompt's
        if same_mode and a["drafter"] != b["drafter"]:
            continue
        out.append((a, b))
    return out


def predict(src, dst, calib):
    fc = target_candidate(src, dst)
    if not fc:
        return None
    rl = ran_layout(src)
    if rl is None:
        return None
    req = dict(src["request"])
    got = forecast_one(src["inputs"], calib, src["observed"], req, fc["candidate"], layout_of(fc), rl)
    if got is None:
        return None
    got["layout"] = layout_of(fc)
    return got


def errors(runs, calib, same_mode=True):
    rows = []
    for a, b in pairs_of(runs, same_mode):
        got = predict(a, b, calib)
        if got is None:
            continue
        meas = b["observed"]["round_ms"]
        row = {"src": a, "dst": b, "pred_round": got["round_ms"], "meas_round": meas,
               "err": got["round_ms"] / meas - 1, "pred_layout": got["layout"], "pred": got}
        if fresh_pair(a, b):
            row["pred_prefill"], row["meas_prefill"] = got["prefill_ms"], b["observed"]["prompt_ms"]
            row["prefill_err"] = got["prefill_ms"] / b["observed"]["prompt_ms"] - 1
        rows.append(row)
    return rows


def fresh_pair(a, b):
    """Both prefilled the same prompt from nothing (TTFT comparable)."""
    oa, ob = a["observed"], b["observed"]
    return (oa["prompt_start"] == 0 and ob["prompt_start"] == 0 and oa["prompt_rows"] == ob["prompt_rows"] and
            oa["prompt_ms"] > 0 and ob["prompt_ms"] > 0 and oa["passes"] > 0 and oa["passes"] == ob["passes"])


def fit_pass(runs, c):
    """Each path's extra a prompt pass over mapped's (pass_ms), from fresh prefills of the same prompt."""
    c = dict(c)
    c["pass_ms"] = list(c["pass_ms"])
    for q in (HYBRID, CPU):
        d = []
        for a, b in pairs_of(runs, same_mode=False):
            if a["path"] == MAPPED and b["path"] == q and fresh_pair(a, b):
                d.append((b["observed"]["prompt_ms"] - a["observed"]["prompt_ms"]) / a["observed"]["passes"])
        if d:
            c["pass_ms"][q] = statistics.median(d)
    return c


def loss(runs, calib):
    e = errors(runs, calib, same_mode=False)
    if not e:
        return 1e9
    return sum(math.log(max(1e-6, r["pred_round"] / r["meas_round"])) ** 2 for r in e) / len(e)


FIT_KEYS = [("mapped_eff", 0.2, 3), ("mapped_exposed", 0, 1.5), ("cpu_exposed", 0, 1.5), ("dedup", 0, 1),
            ("cpu_eff", 0.2, 5), ("cpu_rows", 0, 1), ("cpu_visit_ms", 0, 2), ("cpu_round_ms", 0, 20),
            ("cpu_miss", 0.2, 2), ("hybrid_eff", 0.3, 3), ("hybrid_rows", -0.5, 1), ("gpu_rows", 0, 1.2)]


def fit(runs, start=None, rounds=6):
    c = start or new_calibration()
    best = loss(runs, c)
    for _ in range(rounds):
        improved = False
        for key, lo, hi in FIT_KEYS:
            step = (hi - lo) / 8
            while step > (hi - lo) / 512:
                moved = False
                for d in (step, -step):
                    trial = dict(c)
                    trial[key] = min(hi, max(lo, c[key] + d))
                    v = loss(runs, trial)
                    if v < best - 1e-12:
                        c, best, moved, improved = trial, v, True, True
                        break
                if not moved:
                    step /= 2
        if not improved:
            break
    return c, best


def per_pass(runs):
    """Each path's cost of one more prompt pass: the same fresh prompt in passes of different rows (T = A + c x
    passes, least squares per path and prompt)."""
    out = {}
    groups = {}
    for r in runs:
        o = r["observed"]
        if o["prompt_start"] == 0 and o["prompt_ms"] > 0 and o["passes"] > 0:
            groups.setdefault((r["path"], r["ctx"], r["drafter"]), []).append((o["passes"], o["prompt_ms"]))
    for (path, ctx, _), pts in groups.items():
        if len({p for p, _ in pts}) < 2:
            continue
        n = len(pts)
        mx = sum(p for p, _ in pts) / n
        my = sum(t for _, t in pts) / n
        sxx = sum((p - mx) ** 2 for p, _ in pts)
        c = sum((p - mx) * (t - my) for p, t in pts) / sxx
        out.setdefault(path, []).append((ctx, c, my - c * mx))
    return out


def solve(a, b):
    """Gaussian elimination of the small normal equations a x = b."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for i in range(n):
        k = max(range(i, n), key=lambda r: abs(m[r][i]))
        if abs(m[k][i]) < 1e-12:
            return None
        m[i], m[k] = m[k], m[i]
        for r in range(n):
            if r != i:
                f = m[r][i] / m[i][i]
                m[r] = [x - f * y for x, y in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def attn_sum(start, rows, pass_rows):
    s, at = 0.0, 0
    while at < rows:
        r = min(pass_rows, rows - at)
        s += r * (start + at + r / 2.0) / 1e6
        at += pass_rows
    return s


def fit_prompt(runs, c):
    """The shared prompt model: a pass's fixed cost from the mapped path's same prompts in passes of other rows
    (per_pass), then its rows and their positions from its fresh prompts (ms - fixed x passes = row x rows + attn x
    the rows' positions); each other path's per-pass extra over it (fit_pass where no pass-size runs say)."""
    c = dict(c)
    c["pass_ms"] = list(c["pass_ms"])
    pp = per_pass(runs)
    if MAPPED in pp:
        c["pass_fixed_ms"] = max(0.0, statistics.median(x[1] for x in pp[MAPPED]))
    pts = []
    for r in runs:
        o = r["observed"]
        if r["path"] == MAPPED and o["prompt_start"] == 0 and o["prompt_ms"] > 0 and o["passes"] > 0:
            pr = (o["prompt_rows"] + o["passes"] - 1) // o["passes"]
            pts.append(([o["prompt_rows"], attn_sum(0, o["prompt_rows"], pr)],
                        o["prompt_ms"] - c["pass_fixed_ms"] * o["passes"]))
    ratios = {round(x[1] / x[0], 3) for x, _ in pts if x[0]}
    if len(ratios) >= 2:
        ata = [[sum(x[i] * x[j] for x, _ in pts) for j in range(2)] for i in range(2)]
        atb = [sum(x[i] * y for x, y in pts) for i in range(2)]
        sol = solve(ata, atb)
        if sol:
            c["pass_row_ms"], c["pass_attn_ms"] = max(0.0, sol[0]), max(0.0, sol[1])
    elif pts:
        c["pass_row_ms"] = max(0.0, statistics.median(y / x[0] for x, y in pts if x[0]))
    for q in (HYBRID, CPU):
        if q in pp and MAPPED in pp:
            c["pass_ms"][q] = statistics.median(x[1] for x in pp[q]) - c["pass_fixed_ms"]
            continue
        d = []
        for r in runs:
            o = r["observed"]
            if r["path"] == q and o["prompt_start"] == 0 and o["prompt_ms"] > 0 and o["passes"] > 0:
                pr = (o["prompt_rows"] + o["passes"] - 1) // o["passes"]
                d.append((o["prompt_ms"] - modelled_prompt_ms(c, 0, pr, 0, o["prompt_rows"])) / o["passes"])
        if d:
            c["pass_ms"][q] = statistics.median(d)
    # A path whose fresh prompts ran in passes of more than one size: its pass and row extras over the shared model
    # together, least squares on the passes and rows of what that model leaves, each prompt's error relative to its
    # time (the CPU path's staged passes cost less a pass and more a row than the mapped path's: pass_row_extra_ms; one
    # extra a pass would be off both ways).
    c["pass_row_extra_ms"] = list(c.get("pass_row_extra_ms", [0.0] * 4))
    for q in (HYBRID, CPU):
        pts = []
        for r in runs:
            o = r["observed"]
            if r["path"] == q and o["prompt_start"] == 0 and o["prompt_ms"] > 0 and o["passes"] > 0:
                pr = (o["prompt_rows"] + o["passes"] - 1) // o["passes"]
                left = o["prompt_ms"] - modelled_prompt_ms(c, 0, pr, 0, o["prompt_rows"])
                pts.append((o["passes"] / o["prompt_ms"], o["prompt_rows"] / o["prompt_ms"], left / o["prompt_ms"]))
        if len({round(w / n) for n, w, _ in pts}) < 2:
            continue
        sol = solve([[sum(n * n for n, _, _ in pts), sum(n * w for n, w, _ in pts)],
                     [sum(n * w for n, w, _ in pts), sum(w * w for _, w, _ in pts)]],
                    [sum(n * y for n, _, y in pts), sum(w * y for _, w, y in pts)])
        if sol:
            c["pass_ms"][q], c["pass_row_extra_ms"][q] = sol
    return c


def context_pairs(runs):
    """(a, b): the same path, drafter mode and prefix provenance at two contexts: b's round forecast from a's
    observation on b's own layout (what a start-of-request forecast does across requests)."""
    out = []
    for a, b in itertools.permutations(runs, 2):
        if (a["machine"], a["model"], a["path"], a["drafter"], a["gpu_order"]) != \
                (b["machine"], b["model"], b["path"], b["drafter"], b["gpu_order"]) or a["ctx"] == b["ctx"]:
            continue
        if (a["observed"]["prompt_start"] > 0) != (b["observed"]["prompt_start"] > 0):
            continue
        out.append((a, b))
    return out


def context_loss(runs, c):
    e = []
    for a, b in context_pairs(runs):
        rl, lb = ran_layout(a), ran_layout(b)
        if not rl or not lb:
            continue
        req = dict(b["request"])
        req["rows"], req["tokens_per_round"] = a["request"]["rows"], a["request"]["tokens_per_round"]
        got = forecast_one(a["inputs"], c, a["observed"], req, loaded_candidate(a["inputs"]), lb, rl)
        if got:
            e.append(math.log(max(1e-6, got["round_ms"] / b["observed"]["round_ms"])) ** 2)
    return sum(e) / len(e) if e else 0.0


def fit_slopes(runs, c):
    """G's growth with context (milliseconds per million positions read before the switch and through the copy past
    it) from the same plans at different contexts."""
    if not context_pairs(runs):
        return c
    best = context_loss(runs, c)
    for _ in range(4):
        for key, lo, hi in (("gpu_exact_ms", 0, 2000), ("gpu_strata_ms", 0, 400)):
            step = (hi - lo) / 8
            while step > (hi - lo) / 1024:
                moved = False
                for d in (step, -step):
                    trial = dict(c)
                    trial[key] = min(hi, max(lo, c[key] + d))
                    v = context_loss(runs, trial)
                    if v < best - 1e-12:
                        c, best, moved = trial, v, True
                        break
                if not moved:
                    step /= 2
    return c


def measured_rounds(runs):
    m = [0, 0, 0, 0]
    for r in runs:
        m[r["path"]] |= 1 << r["inputs"]["loaded"]["rounds"]
    return m


def fit_all(runs, start=None):
    c, v = fit(runs, start)
    c["measured_rounds"] = measured_rounds(runs)
    c = fit_prompt(runs, fit_pass(runs, c))
    c = fit_slopes(runs, c)
    return c, v


def cmd_fit(args):
    runs = runs_of(args.records)
    machines = {r["machine"] for r in runs}
    if len(machines) != 1:
        print("fit: the records come from %d machines; fit one at a time" % len(machines))
        return 1
    c, v = fit_all(runs)
    pp = per_pass(runs)
    for path, rows in sorted(pp.items()):
        for ctx, cost, base in rows:
            print("fit: %s at ctx %s: %.1f ms a prompt pass (rest %.0f ms)" % (NAMES[path], ctx, cost, base))
    c["machine"] = int(machines.pop(), 16)
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        f.write(encode_calibration(c))
    print("fit: %d runs, rms log error %.3f, wrote %s" % (len(runs), math.sqrt(v), args.output))
    return 0


def summarize(rows, title):
    if not rows:
        print("%s: no pairs" % title)
        return
    errs = [abs(r["err"]) for r in rows]
    print("%s: %d cross-path forecasts, median |error| %.1f%%, worst %.1f%%" %
          (title, len(errs), 100 * statistics.median(errs), 100 * max(errs)))
    for r in sorted(rows, key=lambda r: (r["src"]["ctx"], r["src"]["drafter"], r["src"]["path"], r["dst"]["path"])):
        a, b = r["src"], r["dst"]
        pl, al = r["pred_layout"], ran_layout(b)
        extra = ""
        if "prefill_err" in r:
            extra = "; prompt %.0f vs %.0f ms (%+.1f%%)" % (r["pred_prefill"], r["meas_prefill"], 100 * r["prefill_err"])
        print("  ctx %8s %s>%s %-6s -> %-6s  %7.2f vs %7.2f ms/round (%+5.1f%%); layout hosted %d/%d D %d/%d S %d/%d%s" % (
            a["ctx"], "w" if a["drafter"] else "p", "w" if b["drafter"] else "p", NAMES[a["path"]], NAMES[b["path"]],
            r["pred_round"], r["meas_round"], 100 * r["err"], pl["hosted"], al["hosted"], pl["device_positions"],
            al["device_positions"], pl["strata_from"], al["strata_from"], extra))
    pre = [abs(r["prefill_err"]) for r in rows if "prefill_err" in r]
    if pre:
        print("%s: %d prompt forecasts, median |error| %.1f%%, worst %.1f%%" % (
            title, len(pre), 100 * statistics.median(pre), 100 * max(pre)))


def rankings(runs, calib):
    """Per cell and source run: whether the forecast ranks the paths (ms per committed token) as they measured."""
    cells = {}
    for r in runs:
        cells.setdefault(cell_of(r), []).append(r)
    agree = total = 0
    for key, rs in sorted(cells.items(), key=lambda kv: (kv[0][2] or 0, kv[0][3])):
        if len(rs) < 2:
            continue
        measured = sorted(rs, key=lambda r: r["measured_ms_per_token"])
        for src in rs:
            pred = {}
            for dst in rs:
                if dst is src:
                    pred[id(dst)] = src["measured_ms_per_token"]
                    continue
                got = predict(src, dst, calib)
                if got:
                    pred[id(dst)] = got["ms_per_token"]
            if len(pred) < len(rs):
                continue
            ranked = sorted(rs, key=lambda r: pred[id(r)])
            ok = [r["path"] for r in ranked] == [r["path"] for r in measured]
            agree += ok
            total += 1
            print("  ctx %8s %s from %-6s: forecast %s, measured %s %s" % (
                key[2], "w" if key[3] else "p", NAMES[src["path"]], " < ".join(NAMES[r["path"]] for r in ranked),
                " < ".join(NAMES[r["path"]] for r in measured), "ok" if ok else "DIFFERS"))
    print("ranking: %d of %d forecasts rank the paths as measured" % (agree, total))
    return agree, total


def decisions(runs, calib):
    """What the calibrated chooser picks from each run, beside the measured best path of its cell (same mode)."""
    cells = {}
    for r in runs:
        cells.setdefault(cell_of(r), []).append(r)
    for key, rs in sorted(cells.items(), key=lambda kv: (kv[0][2] or 0, kv[0][3])):
        best = min(rs, key=lambda r: r["measured_ms_per_token"])
        for src in sorted(rs, key=lambda r: r["path"]):
            cands, fs, ch, inc = replay(src, calib)
            if ch < 0:
                continue
            c = cands[ch]["candidate"]
            gain = 1 - fs[ch]["whole_ms"] / fs[inc]["whole_ms"] if inc >= 0 and fs[inc] else 0
            print("  ctx %8s %s ran %-6s: picks %-28s (whole %+.1f%%); measured best path %s (%.2f ms/token)" % (
                key[2], "w" if key[3] else "p", NAMES[src["path"]], cname(c), -100 * gain, NAMES[best["path"]],
                best["measured_ms_per_token"]))


def cmd_validate(args):
    runs = runs_of(args.records)
    calib = None
    if args.calibration:
        calib = read_calibration_file(args.calibration)
    if args.holdout:
        rows = []
        for ctx in sorted({r["ctx"] for r in runs}):
            train = [r for r in runs if r["ctx"] != ctx]
            c, _ = fit_all(train, calib)
            test = [r for r in runs if r["ctx"] == ctx]
            rows += errors(test, c)
        summarize(rows, "holdout (each context fitted without it)")
        return 0
    if calib is None:
        calib = runs[0]["calibration"] if runs else new_calibration()
    summarize(errors(runs, calib, same_mode=False), "in sample")
    rankings(runs, calib)
    decisions(runs, calib)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("records", nargs="+")
    p = sub.add_parser("fit")
    p.add_argument("records", nargs="+")
    p.add_argument("-o", "--output", required=True)
    p = sub.add_parser("validate")
    p.add_argument("records", nargs="+")
    p.add_argument("-c", "--calibration")
    p.add_argument("--holdout", action="store_true")
    args = ap.parse_args()
    return {"check": cmd_check, "fit": cmd_fit, "validate": cmd_validate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
