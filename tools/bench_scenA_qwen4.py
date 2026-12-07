# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Scenario A Harness: Qwen4 (MoE) decode evaluation on RTX 5070 Ti.

Runs baseline (FLYX_USE_NEW_PLANNER=0) vs OffloadPlanner (FLYX_USE_NEW_PLANNER=1 --plan-trace),
forced-neighbor perturbations (#1 experts/layer-experts, #2 --kv-gpu, #3 --gpu-layers),
and each openable cold-expert path (mapped / hybrid / cpu) across short context and 32K
context, with fixed-prompt warmup followed by >= 20 steady-state decode rounds.

NEVER runs GPU binaries when invoked with --dry-run (CPU verification mode).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from typing import Any


DEFAULT_REPORT_PATH = Path(r"C:\Users\SEAL\orca-build\plan-redesign-20261207\REPORT_SCENARIO_A_QWEN4_DECODE.md")
WARMUP_PROMPT = (
    "Explain in clear technical prose how two-dimensional tensor offloading "
    "balances resident routed MoE experts, dense transformer layers, and KV cache "
    "across PCIe bandwidth limits during single-request decode and speculative "
    "verification."
)


@dataclass
class RunSpec:
    name: str
    category: str
    new_planner: bool
    ctx: int
    cold_path: str = "auto"
    gpu_layers: int | None = None
    gpu_experts: int | None = None
    forced_layer_experts: str | None = None
    kv_gpu: int | None = None
    width: int | None = None
    no_spec: bool = False
    n_predict: int = 48


@dataclass
class RunResult:
    spec: RunSpec
    ok: bool
    exit_code: int
    wall_s: float
    gen_tok_s: float | None = None
    prompt_tok_s: float | None = None
    steady_decode_ms_median: float | None = None
    steady_rounds: int = 0
    opened_gpu_layers: int | None = None
    opened_gpu_experts: int | None = None
    opened_kv_gpu: int | None = None
    opened_cold_path: str | None = None
    router_observed_units: int = 0
    router_physical_units: int = 0
    gap_units: int = 0
    max_gap_ms: float = 0.0
    reuse_entries: int = 0
    error: str = ""
    json_path: Path | None = None
    trace_path: Path | None = None
    notes: list[str] = field(default_factory=list)


def parse_trace_summary(trace_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "opened_placement": None,
        "choose_residency": None,
        "decode_layout": None,
        "router_observed_units": 0,
        "router_physical_units": 0,
        "gap_units": 0,
        "max_gap_ms": 0.0,
        "reuse_entries": 0,
        "reuse_medians_ms": [],
        "refusals": [],
    }
    if not trace_path.exists():
        return out
    for raw in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        typ = obj.get("type", "")
        if typ == "opened_placement":
            out["opened_placement"] = obj
        elif typ in ("choose_residency", "decode_layout"):
            out[typ] = obj
        elif typ == "unit_lookup":
            if obj.get("has_gap"):
                out["gap_units"] += 1
                g = obj.get("gap_ms")
                if isinstance(g, (int, float)):
                    out["max_gap_ms"] = max(out["max_gap_ms"], float(g))
            routers = obj.get("router") or []
            if routers:
                used_obs = any(bool(r.get("used_observed")) for r in routers)
                if used_obs:
                    out["router_observed_units"] += 1
                else:
                    out["router_physical_units"] += 1
        elif typ == "decode_reuse":
            out["reuse_entries"] += 1
            cnt = int(obj.get("reuse_count") or 0)
            s = obj.get("actual_total_ms_sum")
            if cnt > 0 and isinstance(s, (int, float)):
                out["reuse_medians_ms"].append(float(s) / cnt)
        elif typ == "refusal":
            out["refusals"].append(obj.get("reason", ""))
    return out


def build_cli_cmd(
    flyx_cli: Path,
    model: Path,
    prompt_file: Path,
    spec: RunSpec,
    json_out: Path,
    trace_out: Path | None,
) -> list[str]:
    cmd = [
        str(flyx_cli),
        "bench",
        str(model),
        "--prompts",
        str(prompt_file),
        "--ctx",
        str(spec.ctx),
        "-n",
        str(spec.n_predict),
        "--strict",
        "--json",
        str(json_out),
    ]
    if spec.no_spec:
        cmd.append("--no-spec")
    if spec.width is not None:
        cmd.extend(["--width", str(spec.width)])
    if spec.gpu_layers is not None:
        cmd.extend(["--gpu-layers", str(spec.gpu_layers)])
    if spec.gpu_experts is not None:
        cmd.extend(["--gpu-experts", str(spec.gpu_experts)])
    if spec.forced_layer_experts is not None:
        cmd.extend(["--gpu-layer-experts", spec.forced_layer_experts])
    if spec.kv_gpu is not None:
        cmd.extend(["--kv-gpu", str(spec.kv_gpu)])
    if spec.cold_path != "auto":
        cmd.extend(["--backend-opt", f"expert_path={spec.cold_path}"])
    if spec.new_planner and trace_out is not None:
        cmd.extend(["--plan-trace", str(trace_out)])
    return cmd


def run_arm(
    flyx_cli: Path,
    model: Path,
    prompt_file: Path,
    work_dir: Path,
    spec: RunSpec,
    dry_run: bool,
) -> RunResult:
    json_out = work_dir / f"{spec.name}.bench.json"
    trace_out = (work_dir / f"{spec.name}.trace.jsonl") if spec.new_planner else None
    cmd = build_cli_cmd(flyx_cli, model, prompt_file, spec, json_out, trace_out)
    if dry_run:
        return RunResult(
            spec=spec,
            ok=True,
            exit_code=0,
            wall_s=0.0,
            json_path=json_out,
            trace_path=trace_out,
            notes=["dry_run: " + " ".join(cmd)],
        )

    env = os.environ.copy()
    env["FLYX_USE_NEW_PLANNER"] = "1" if spec.new_planner else "0"
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    res = RunResult(
        spec=spec,
        ok=(proc.returncode == 0),
        exit_code=proc.returncode,
        wall_s=wall,
        json_path=json_out,
        trace_path=trace_out,
        error=(proc.stderr.strip() or proc.stdout.strip()) if proc.returncode != 0 else "",
    )
    if json_out.exists():
        try:
            data = json.loads(json_out.read_text(encoding="utf-8"))
            prompts = data.get("prompts") or []
            # Skip first prompt (warmup + initial CUDA graph capture); report median over remaining prompts.
            steady = prompts[1:] if len(prompts) > 1 else prompts
            gen_rates = [float(p["gen_tok_s"]) for p in steady if isinstance(p.get("gen_tok_s"), (int, float))]
            prompt_rates = [float(p["prompt_tok_s"]) for p in steady if isinstance(p.get("prompt_tok_s"), (int, float))]
            rounds_sum = sum(int(p.get("rounds") or 0) for p in steady)
            if gen_rates:
                res.gen_tok_s = statistics.median(gen_rates)
            if prompt_rates:
                res.prompt_tok_s = statistics.median(prompt_rates)
            res.steady_rounds = rounds_sum
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            res.notes.append(f"bench json parse warning: {exc}")
    if trace_out is not None and trace_out.exists():
        tsum = parse_trace_summary(trace_out)
        op = tsum.get("opened_placement") or {}
        res.opened_gpu_layers = op.get("gpu_layers")
        res.opened_gpu_experts = op.get("gpu_experts_per_layer")
        res.opened_kv_gpu = op.get("device_positions")
        res.opened_cold_path = op.get("cold_path")
        res.router_observed_units = int(tsum["router_observed_units"])
        res.router_physical_units = int(tsum["router_physical_units"])
        res.gap_units = int(tsum["gap_units"])
        res.max_gap_ms = float(tsum["max_gap_ms"])
        res.reuse_entries = int(tsum["reuse_entries"])
        if tsum["reuse_medians_ms"]:
            res.steady_decode_ms_median = statistics.median(tsum["reuse_medians_ms"])
    return res


def build_base_arms(ctx_short: int, ctx_long: int, n_predict: int, allow_draft: bool) -> list[RunSpec]:
    arms = [
        RunSpec("old_auto_short_r1", "baseline", False, ctx_short, no_spec=True, n_predict=n_predict),
        RunSpec("new_auto_short_r1", "planner_auto", True, ctx_short, no_spec=True, n_predict=n_predict),
        RunSpec("old_auto_32k_r1", "baseline_32k", False, ctx_long, no_spec=True, n_predict=n_predict),
        RunSpec("new_auto_32k_r1", "planner_auto_32k", True, ctx_long, no_spec=True, n_predict=n_predict),
    ]
    if allow_draft:
        arms.extend([
            RunSpec("old_auto_short_draft", "baseline", False, ctx_short, no_spec=False, n_predict=n_predict),
            RunSpec("new_auto_short_draft", "planner_auto", True, ctx_short, no_spec=False, n_predict=n_predict),
            RunSpec("new_auto_32k_draft", "planner_auto_32k", True, ctx_long, no_spec=False, n_predict=n_predict),
        ])
    for cp in ("mapped", "hybrid", "cpu"):
        arms.append(RunSpec(f"old_cold_{cp}", "cold_path_old", False, ctx_short, cold_path=cp, no_spec=True, n_predict=n_predict))
        arms.append(RunSpec(f"new_cold_{cp}", "cold_path_new", True, ctx_short, cold_path=cp, no_spec=True, n_predict=n_predict))
    return arms


def build_forced_neighbor_arms(auto_res: RunResult, ctx_short: int, n_predict: int) -> list[RunSpec]:
    neighbors: list[RunSpec] = []
    gl = auto_res.opened_gpu_layers if auto_res.opened_gpu_layers is not None else 24
    ge = auto_res.opened_gpu_experts if auto_res.opened_gpu_experts is not None else 32
    kv = auto_res.opened_kv_gpu if auto_res.opened_kv_gpu is not None else ctx_short
    # Neighbor #1: perturb gpu_experts +/- 2 (clamped >= 0)
    neighbors.append(RunSpec("neighbor_1_experts_minus", "forced_neighbor", True, ctx_short,
                             gpu_experts=max(0, ge - 2), no_spec=True, n_predict=n_predict))
    neighbors.append(RunSpec("neighbor_1_experts_plus", "forced_neighbor", True, ctx_short,
                             gpu_experts=ge + 2, no_spec=True, n_predict=n_predict))
    # Neighbor #2: perturb kv_gpu
    neighbors.append(RunSpec("neighbor_2_kv_half", "forced_neighbor", True, ctx_short,
                             kv_gpu=max(0, kv // 2), no_spec=True, n_predict=n_predict))
    # Neighbor #3: perturb gpu_layers +/- 1
    if gl > 0:
        neighbors.append(RunSpec("neighbor_3_layers_minus1", "forced_neighbor", True, ctx_short,
                                 gpu_layers=gl - 1, no_spec=True, n_predict=n_predict))
    return neighbors


def render_report(model: Path, results: list[RunResult]) -> str:
    lines = [
        "# Scenario A: Decode on Qwen4 (MoE) on OffloadPlanner (RTX 5070 Ti)",
        "",
        f"- Model: `{model}`",
        "",
        "| Arm | Category | Planner | Ctx | Path | Status | Gen tok/s (median) | Steady ms/round | Opened `(L, E, KV, path)` | Router `(obs/phys)` | Gap units (max ms) |",
        "|---|---|---|---:|---|---|---:|---:|---|---|---|",
    ]
    for r in results:
        pl = "NEW" if r.spec.new_planner else "OLD"
        status = "OK" if r.ok else f"FAIL({r.exit_code})"
        tps = f"{r.gen_tok_s:.2f}" if r.gen_tok_s is not None else "-"
        ms = f"{r.steady_decode_ms_median:.3f}" if r.steady_decode_ms_median is not None else "-"
        opened = (
            f"({r.opened_gpu_layers}, {r.opened_gpu_experts}, {r.opened_kv_gpu}, {r.opened_cold_path})"
            if r.spec.new_planner and r.ok
            else "-"
        )
        rtr = f"{r.router_observed_units}/{r.router_physical_units}" if r.spec.new_planner else "-"
        gap = f"{r.gap_units} ({r.max_gap_ms:.3f})" if r.spec.new_planner else "-"
        lines.append(
            f"| `{r.spec.name}` | {r.spec.category} | {pl} | {r.spec.ctx} | {r.spec.cold_path} | {status} | "
            f"{tps} | {ms} | {opened} | {rtr} | {gap} |"
        )
    lines.append("")
    failures = [r for r in results if not r.ok]
    if failures:
        lines.append("## Failures / Refusals")
        for r in failures:
            lines.append(f"- `{r.spec.name}`: {r.error[:300]}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Scenario A Qwen4 MoE Decode Harness")
    ap.add_argument("--flyx-cli", type=Path, default=Path("flyx-cli.exe"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path(r"C:\Users\SEAL\orca-build\plan-redesign-20261207\scenA_runs"))
    ap.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--ctx-short", type=int, default=1024)
    ap.add_argument("--ctx-long", type=int, default=32768)
    ap.add_argument("--n-predict", type=int, default=48, help="Tokens per steady prompt (>=20 rounds)")
    ap.add_argument("--steady-prompts", type=int, default=2, help="1 warmup + steady prompts")
    ap.add_argument("--with-drafter", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Emit command matrix & dry report without running GPU")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prompt_file = args.work_dir / "prompts_scenA.jsonl"
    with prompt_file.open("w", encoding="utf-8") as f:
        for i in range(max(2, 1 + args.steady_prompts)):
            f.write(json.dumps({"id": f"p{i}", "prompt": WARMUP_PROMPT}) + "\n")

    arms = build_base_arms(args.ctx_short, args.ctx_long, max(24, args.n_predict), args.with_drafter)
    results: list[RunResult] = []
    auto_short: RunResult | None = None
    for spec in arms:
        r = run_arm(args.flyx_cli, args.model, prompt_file, args.work_dir, spec, args.dry_run)
        results.append(r)
        if spec.name == "new_auto_short_r1":
            auto_short = r

    if auto_short is not None:
        for nspec in build_forced_neighbor_arms(auto_short, args.ctx_short, max(24, args.n_predict)):
            results.append(run_arm(args.flyx_cli, args.model, prompt_file, args.work_dir, nspec, args.dry_run))

    report = render_report(args.model, results)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote Scenario A report ({len(results)} arms) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
