# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""flyx bench --json records clean per-round decode time (GenerateResult::decode_round_ms).

Each prompt's record carries "decode_round_ms" (milliseconds, one entry per counted decode round, in order) with its
mean/median/min/max, and the run's totals carry the run-wide mean/median/min/max over every prompt's rounds plus
"decode_rounds".  The entries time each decode round's own backend execution alone (the launch call plus its read),
excluding prefill, post-prefill host work (--plan-trace serialization, JSON) and prompt-end teardown, so traced and
untraced runs report the same per-round times.  Existing fields ("rounds", "round_ms", "decode_ms", per-prompt
"rounds" and "trace") are preserved unchanged.

Covers both bench modes (the built-in prompts and --prompts) under both the default planner and the new planner
(FLYX_USE_NEW_PLANNER=1), and traced vs untraced runs.

    python tests/apps/flyx-cli/bench_round_time_test.py FLYX ASSETS TEMPLATE   (TEMPLATE: tests/core/render/templates/
                                                                             qwen3.5.jinja, the tiny model's has none)
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "e2e"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))

from check import check, finish  # noqa: E402

FLYX, ASSETS, TEMPLATE = sys.argv[1:4]
MODEL = os.path.join(ASSETS, "tiny.flyx")


def flyx(*args, extra_env=None):
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    return subprocess.run([FLYX, *args], capture_output=True, text=True, encoding="utf8", env=env)


def check_round_field(rec, where):
    ms = rec.get("decode_round_ms")
    check(isinstance(ms, list) and len(ms) == rec.get("rounds"),
          f"{where}: decode_round_ms has one entry per counted decode round", (len(ms) if isinstance(ms, list) else ms,
                                                                                rec.get("rounds")))
    if not isinstance(ms, list) or len(ms) != rec.get("rounds"):
        return []
    ok = all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in ms)
    check(ok, f"{where}: every per-round entry finite and non-negative")
    n = len(ms)
    mean = sum(ms) / n if n else 0
    check(rec.get("decode_round_ms_mean") == check_approx(mean, rec.get("decode_round_ms_mean")),
          f"{where}: decode_round_ms_mean matches the entries' mean", rec.get("decode_round_ms_mean"))
    if n:
        srt = sorted(ms)
        median = srt[n // 2] if n % 2 else 0.5 * (srt[n // 2 - 1] + srt[n // 2])
        check(rec.get("decode_round_ms_median") == check_approx(median, rec.get("decode_round_ms_median")) and
              rec.get("decode_round_ms_min") == srt[0] and rec.get("decode_round_ms_max") == srt[-1] and
              srt[0] <= median <= srt[-1],
              f"{where}: median/min/max match the entries", (rec.get("decode_round_ms_median"),
                                                             rec.get("decode_round_ms_min"),
                                                             rec.get("decode_round_ms_max")))
        check(mean > 0, f"{where}: the mean per-round device time is positive")
        check(sum(ms) <= rec.get("decode_ms", 0) + 1e-6,
              f"{where}: the per-round entries fit inside decode_ms (host gaps excluded)",
              (sum(ms), rec.get("decode_ms")))
    return ms


def check_approx(a, b):
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return None
    return b if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) else None


def check_record(j, mode, planner):
    where = f"{mode} ({planner} planner)"
    check(isinstance(j.get("rounds"), list) and all(isinstance(r, str) for r in j["rounds"]),
          f"{where}: the rounds' names are still a list of strings", j.get("rounds"))
    check(isinstance(j.get("round_ms"), list) and len(j["round_ms"]) == len(j["rounds"]),
          f"{where}: the load's round_ms costs are still beside the rounds", j.get("round_ms"))
    check(isinstance(j.get("prompts"), list) and len(j["prompts"]) > 0, f"{where}: prompts ran", len(j.get("prompts", [])))
    all_ms = []
    total_rounds = 0
    for k, p in enumerate(j["prompts"]):
        check(isinstance(p.get("rounds"), int) and isinstance(p.get("decode_ms"), (int, float)),
              f"{where} prompt {k}: the rounds count and decode_ms are still there",
              (p.get("rounds"), p.get("decode_ms")))
        all_ms.extend(check_round_field(p, f"{where} prompt {k}"))
        total_rounds += p.get("rounds", 0) if isinstance(p.get("rounds"), int) else 0
    check(j.get("decode_rounds") == total_rounds, f"{where}: decode_rounds totals every prompt's rounds",
          (j.get("decode_rounds"), total_rounds))
    if all_ms:
        srt = sorted(all_ms)
        n = len(srt)
        median = srt[n // 2] if n % 2 else 0.5 * (srt[n // 2 - 1] + srt[n // 2])
        check(math.isclose(j.get("decode_round_ms_mean", -1), sum(all_ms) / n, rel_tol=1e-9, abs_tol=1e-12) and
              j.get("decode_round_ms_min") == srt[0] and j.get("decode_round_ms_max") == srt[-1] and
              math.isclose(j.get("decode_round_ms_median", -1), median, rel_tol=1e-9, abs_tol=1e-12),
              f"{where}: the run-wide mean/median/min/max cover every prompt's rounds")
    return all_ms


def mean(ms):
    return sum(ms) / len(ms) if ms else 0


with tempfile.TemporaryDirectory() as tmp:
    planners = {"default": {}, "new": {"FLYX_USE_NEW_PLANNER": "1"}}
    builtin_means = {}
    loads = {}
    for name, env in planners.items():
        r = flyx("bench", MODEL, "--backend", "cpu_ref", "-n", "8", "--json", extra_env=env)
        try:
            builtin = json.loads(r.stdout)
        except ValueError:
            builtin = None
        # The new planner's Step A load refuses without a measured SpeedTable (no fallback, by design:
        # new_planner_load_test asserts the unmeasured_scope refusal).  Where it refuses, its bench legs are
        # skipped: the per-round timing lives in the planner-agnostic Generation layer, so it applies to the new
        # planner by construction (round_timing_test covers that layer directly).
        if name != "default" and r.returncode != 0 and "unmeasured_scope" in r.stderr:
            print(f"SKIP {name} planner bench legs: the load refuses without a measured SpeedTable "
                  f"({r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'no stderr'})")
            loads[name] = False
            continue
        loads[name] = r.returncode == 0 and builtin is not None
        check(r.returncode == 0 and builtin is not None and len(builtin.get("prompts", [])) == 3,
              f"built-in prompts ({name} planner): --json still the record alone on stdout", r.stdout[:200])
        if not loads[name]:
            continue
        if builtin is not None:
            builtin_means[name] = mean(check_record(builtin, "built-in prompts", name))

        prompt_set = os.path.join(tmp, f"set_{name}.jsonl")
        with open(prompt_set, "w", encoding="utf8") as f:
            f.write(json.dumps({"question": "What is 2 + 3?"}) + "\n")
            f.write(json.dumps({"ids": [1, 5, 6, 7]}) + "\n")
        rec_path = os.path.join(tmp, f"prompts_{name}.json")
        r = flyx("bench", MODEL, "--prompts", prompt_set, "--backend", "cpu_ref", "--chat-template", TEMPLATE,
                 "-n", "16", "--json", rec_path, extra_env=env)
        check(r.returncode == 0 and os.path.exists(rec_path),
              f"prompt set ({name} planner): --json FILE, the summary on stdout", r.stdout)
        if os.path.exists(rec_path):
            with open(rec_path, encoding="utf8") as f:
                ps = json.load(f)
            check(len(ps.get("prompts", [])) == 2, f"prompt set ({name} planner): both prompts ran",
                  len(ps.get("prompts", [])))
            check_record(ps, "prompt set", name)
            for k, p in enumerate(ps.get("prompts", [])):
                trace = p.get("trace", [])
                check(len(trace) == p.get("rounds") and all(len(step) == 4 for step in trace),
                      f"prompt set ({name} planner) prompt {k}: trace still [tokens, accepted, last, round] a round")

    # Traced and untraced runs report the same per-round decode time (the post-prefill --plan-trace host writes fall
    # outside the per-round windows, however much they widen decode_ms).
    for name, env in planners.items():
        if not loads.get(name, False):
            continue
        trace_path = os.path.join(tmp, f"plan_trace_{name}.jsonl")
        r = flyx("bench", MODEL, "--backend", "cpu_ref", "-n", "8", "--json", "--plan-trace", trace_path,
                 extra_env=env)
        try:
            traced = json.loads(r.stdout)
        except ValueError:
            traced = None
        check(r.returncode == 0 and traced is not None, f"built-in prompts ({name} planner): traced run's record",
              r.stdout[:200])
        if traced is not None and name in builtin_means:
            traced_ms = []
            for p in traced.get("prompts", []):
                traced_ms.extend(p.get("decode_round_ms", []))
            check(len(traced_ms) > 0, f"built-in prompts ({name} planner): traced run has per-round entries")
            if traced_ms and builtin_means[name] > 0:
                ratio = mean(traced_ms) / builtin_means[name]
                check(0.5 <= ratio <= 2.0,
                      f"built-in prompts ({name} planner): traced and untraced per-round means agree "
                      f"(no duplicate untraced run needed)", (mean(traced_ms), builtin_means[name]))

sys.exit(finish("bench_round_time_test"))
