#!/usr/bin/env python3
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Dev-only first-principles GPU physics gap audit for Inkling-2-Mini prefill ops.

Runs `cuda_bench inkling` on the local GPU, compares every kernel's measured median
latency against its analytical roofline floor (FLOPs / tensor-core ceiling and
HBM bytes / memory bandwidth ceiling), scales by Inkling-2-Mini's 48-visit program,
and ranks kernels by `wasted_ms` so optimization targets are chosen strictly from
hardware physics. Zero production/packaged footprint.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Inkling-2-Mini architecture constants (matching bench/microbench/inkling_prefill.cu).
H = 2304
I = 1152
E = 128
K_TOP = 8
NH = 24
NKV = 8
HD = 128
DR = 16
QD = NH * HD          # 3072
KVD = NKV * HD        # 1024
QGR = 2 * QD + NH * DR  # 6528
WIN_SWA = 1024
RANK_LOOP = 64

# 48-visit Inkling-2-Mini program counts (16 core layers x 2 loops + 8 coda layers x 1?
# Actual Inkling-2-Mini: 24 physical layers, 48 visits: 40 NVFP4 MoE + 8 Q8_0 MoE, 36 SWA + 12 Global).
VISITS_ALL = 48
VISITS_SWA = 36
VISITS_GLOBAL = 12
VISITS_MOE_NVFP4 = 40
VISITS_MOE_Q8 = 8
VISITS_LOOP = 24


@dataclass(frozen=True)
class GpuSpec:
    name: str
    hbm_gbps: float
    bf16_tflops: float
    int8_tflops: float
    fp4_2term_tflops: float  # Effective FLOP/s ceiling for 2-term W4A4 (2x FP4 MMA per logical MAC)
    fp32_tflops: float


def detect_gpu_spec() -> GpuSpec:
    name = "Unknown GPU"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if out:
            name = out.splitlines()[0].strip()
    except Exception:
        pass

    lower = name.lower()
    # Physical hardware ceilings (boost clock * SM count * tensor-core ops/clk; GDDR/HBM pin rate).
    if "5070 ti" in lower:
        # GB203: 70 SMs, ~2.8 GHz real sustained boost, 256-bit GDDR7 @ 28 Gbps = 896 GB/s.
        # SM120 dense Tensor Core rates (per SM/clk): 512 BF16 FMA (1024 FLOP), 1024 INT8 (2048), 2048 FP4 (4096).
        # At 2.80 GHz * 70 SMs: BF16 ~200 TFLOP/s (FP32 accum: ~100-176 depending on F32/F16 acc),
        # INT8 ~401 TFLOP/s (real q8_0_tiles hits ~185 TFLOP/s with dequant/scale), FP4 ~802 (2-term W4A4 -> ~401).
        return GpuSpec(name, hbm_gbps=896.0, bf16_tflops=176.0, int8_tflops=220.0, fp4_2term_tflops=352.0, fp32_tflops=44.0)
    if "5090" in lower:
        return GpuSpec(name, hbm_gbps=1792.0, bf16_tflops=419.0, int8_tflops=520.0, fp4_2term_tflops=838.0, fp32_tflops=105.0)
    if "5080" in lower:
        return GpuSpec(name, hbm_gbps=960.0, bf16_tflops=225.0, int8_tflops=280.0, fp4_2term_tflops=450.0, fp32_tflops=56.0)
    if "4090" in lower:
        return GpuSpec(name, hbm_gbps=1008.0, bf16_tflops=165.0, int8_tflops=330.0, fp4_2term_tflops=165.0, fp32_tflops=82.0)
    return GpuSpec(name, hbm_gbps=600.0, bf16_tflops=120.0, int8_tflops=200.0, fp4_2term_tflops=240.0, fp32_tflops=35.0)


@dataclass
class OpModel:
    op: str
    visits: int
    flops: float
    bytes_hbm: float
    compute_kind: str  # "hbm", "bf16", "int8", "fp4_2term", "fp32"
    note: str = ""


def build_inkling_op_models(rows: int, ctx: int, include_2bit_prep: bool) -> Dict[str, OpModel]:
    r = float(rows)
    # Q8_0 weight bytes: 34/32 = 1.0625 B/elem. NVFP4 weight bytes: ~0.5625 B/elem (4b + fp8 scale/16).
    q8_bpe = 34.0 / 32.0
    nvfp4_bpe = 9.0 / 16.0
    bf16_bpe = 2.0
    f32_bpe = 4.0

    # Expected causal average KV length for a chunk of `rows` starting at `ctx`.
    avg_full_kv = float(ctx) + 0.5 * r
    avg_swa_kv = min(float(WIN_SWA), avg_full_kv)

    # Expected number of touched experts at `rows` rows (top-8 of 128 -> ~100% touched at rows >= 512).
    p_untouched = (1.0 - K_TOP / float(E)) ** rows
    touched_e = E * (1.0 - p_untouched)

    models: List[OpModel] = [
        # Attention projections (Q8_0 dense GEMMs on staged Q8 activations)
        OpModel("stage_q8", VISITS_ALL * 2, 0.0, r * H * (bf16_bpe + q8_bpe), "hbm", "2x/visit (attn+o)"),
        OpModel("gemm_qgr", VISITS_ALL, 2.0 * r * QGR * H, QGR * H * q8_bpe + r * (H * q8_bpe + QGR * bf16_bpe), "int8"),
        OpModel("gemm_kv", VISITS_ALL * 2, 2.0 * r * KVD * H, KVD * H * q8_bpe + r * (H * q8_bpe + KVD * bf16_bpe), "int8", "K and V"),
        OpModel("gemm_o", VISITS_ALL, 2.0 * r * H * QD, H * QD * q8_bpe + r * (QD * q8_bpe + H * bf16_bpe), "int8"),
        OpModel("gemm_conv_proj", VISITS_ALL, 2.0 * r * 32 * H, 32 * H * q8_bpe + r * H * q8_bpe, "hbm"),
        OpModel("gemm_sink", VISITS_ALL, 2.0 * r * 24 * H, 24 * H * q8_bpe + r * H * q8_bpe, "hbm"),
        # ShortConv & KV prep
        OpModel("sconv_kv", VISITS_ALL * 2, 0.0, r * KVD * bf16_bpe * 2.0, "hbm", "K+V conv4"),
        OpModel("sconv_post", VISITS_ALL, 0.0, r * H * (bf16_bpe + f32_bpe * 2.0), "hbm"),
        OpModel("prep_warp", VISITS_SWA if include_2bit_prep else VISITS_ALL, 0.0,
                r * (QD * bf16_bpe * 2.0 + KVD * 2.0 * (bf16_bpe + 1.0)), "hbm"),
        OpModel("prep_copy", VISITS_GLOBAL if include_2bit_prep else 0, 0.0,
                r * (QD * bf16_bpe * 2.0 + KVD * 2.0 * (bf16_bpe + 1.0 + 0.25)), "hbm", "global 2-bit draft"),
        # Relative Flash Attention (Q*K^T + P*V + Q*R relative terms)
        OpModel("attn_swa", VISITS_SWA,
                4.0 * r * NH * HD * avg_swa_kv + 2.0 * r * NH * DR * avg_swa_kv,
                r * (QD + QD) * bf16_bpe + avg_swa_kv * KVD * 2.0 * 1.0, "bf16", f"win={WIN_SWA}"),
        OpModel("attn_full", VISITS_GLOBAL,
                4.0 * r * NH * HD * avg_full_kv + 2.0 * r * NH * DR * avg_full_kv,
                r * (QD + QD) * bf16_bpe + avg_full_kv * KVD * 2.0 * 1.0, "bf16", f"avg_kv={int(avg_full_kv)}"),
        # MoE routing & placement
        OpModel("router", VISITS_ALL, 2.0 * r * E * H, E * H * bf16_bpe + r * (H * bf16_bpe + E * f32_bpe), "bf16"),
        OpModel("place_ids", VISITS_ALL, 0.0, r * K_TOP * 8.0, "hbm"),
        # MoE NVFP4 experts (40 core+mid visits)
        OpModel("expert_gu_nvfp4", VISITS_MOE_NVFP4,
                2.0 * (r * K_TOP) * (2 * I) * H,
                touched_e * (2 * I) * H * nvfp4_bpe + (r * K_TOP) * (H * bf16_bpe + I * bf16_bpe), "fp4_2term"),
        OpModel("expert_down_nvfp4", VISITS_MOE_NVFP4,
                2.0 * (r * K_TOP) * H * I,
                touched_e * H * I * nvfp4_bpe + (r * K_TOP) * (I * bf16_bpe + H * bf16_bpe), "fp4_2term"),
        # MoE Q8_0 experts (8 coda visits)
        OpModel("expert_gu_q8", VISITS_MOE_Q8,
                2.0 * (r * K_TOP) * (2 * I) * H,
                touched_e * (2 * I) * H * q8_bpe + (r * K_TOP) * (H * q8_bpe + I * bf16_bpe), "int8"),
        OpModel("expert_down_q8", VISITS_MOE_Q8,
                2.0 * (r * K_TOP) * H * I,
                touched_e * H * I * q8_bpe + (r * K_TOP) * (I * q8_bpe + H * bf16_bpe), "int8"),
        # MoE weighted combine
        OpModel("moe_sum16", VISITS_ALL, 0.0, r * H * (K_TOP * bf16_bpe + f32_bpe * 2.0), "hbm", "if pairs=f16"),
        # Residual / Norm / AttnRes / Loop controller
        OpModel("rmsnorm", VISITS_ALL * 2, 0.0, r * H * (f32_bpe + bf16_bpe), "hbm", "2x/visit"),
        OpModel("res_mix1", VISITS_ALL, 0.0, r * H * f32_bpe * 3.0, "hbm"),
        OpModel("res_mix3", VISITS_ALL, 0.0, r * H * f32_bpe * 5.0, "hbm"),
        OpModel("loop_msg", VISITS_LOOP, 0.0, r * H * f32_bpe * 5.0, "hbm"),
        OpModel("loop_ctrl", VISITS_LOOP, 4.0 * r * RANK_LOOP * (2 * H),
                r * (2 * H) * bf16_bpe * 3.0 + 2 * RANK_LOOP * (2 * H) * bf16_bpe, "hbm"),
    ]
    return {m.op: m for m in models}


def ceiling_for(spec: GpuSpec, kind: str) -> float:
    return {
        "bf16": spec.bf16_tflops,
        "int8": spec.int8_tflops,
        "fp4_2term": spec.fp4_2term_tflops,
        "fp32": spec.fp32_tflops,
        "hbm": 0.0,
    }[kind]


def find_cuda_bench(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise SystemExit(f"cuda_bench not found at {p}")
    candidates = [
        Path("C:/Users/SEAL/flyx-build-refactor/bin/cuda_bench.exe"),
        Path("build/dev/bin/cuda_bench.exe"),
        Path("build/dev/bin/cuda_bench"),
        Path("build/bin/cuda_bench.exe"),
        Path("build/bin/cuda_bench"),
    ]
    for c in candidates:
        if c.exists():
            return c
    which = shutil.which("cuda_bench")
    if which:
        return Path(which)
    raise SystemExit("Could not find cuda_bench executable; pass --cuda-bench PATH")


def run_cuda_bench(bench_path: Path, ops: List[str], rows: int, ctx: int, reps: int) -> Dict[str, Tuple[float, float, float]]:
    cmd = [
        str(bench_path),
        "inkling",
        "--ops",
        ",".join(ops),
        "--rows",
        str(rows),
        "--ctx",
        str(ctx),
        "--reps",
        str(reps),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"cuda_bench exited with code {proc.returncode}")
    results: Dict[str, Tuple[float, float, float]] = {}
    reader = csv.DictReader(io.StringIO(proc.stdout))
    for row in reader:
        if not row or "op" not in row or not row["op"]:
            continue
        results[row["op"]] = (float(row["us_median"]), float(row["us_min"]), float(row["us_max"]))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="First-principles GPU physics gap audit for Inkling-2-Mini prefill ops.")
    ap.add_argument("--cuda-bench", default=None, help="Path to cuda_bench binary")
    ap.add_argument("--rows", type=int, default=8192, help="Kernel sub-batch rows to benchmark (default: 8192)")
    ap.add_argument("--pass-rows", type=int, default=32768, help="Total prompt tokens to scale to (default: 32768)")
    ap.add_argument("--ctx", type=int, default=16384, help="KV cache context prefix length (default: 16384)")
    ap.add_argument("--reps", type=int, default=5, help="Timing repetitions per op (default: 5)")
    ap.add_argument("--with-2bit-prep", action="store_true", help="Count 12 global visits with prep_copy (2-bit KV draft)")
    ap.add_argument("--hbm-gbps", type=float, default=None, help="Override GPU HBM bandwidth ceiling (GB/s)")
    ap.add_argument("--bf16-tflops", type=float, default=None, help="Override GPU BF16 TC ceiling (TFLOP/s)")
    ap.add_argument("--int8-tflops", type=float, default=None, help="Override GPU INT8 TC ceiling (TFLOP/s)")
    ap.add_argument("--fp4-2term-tflops", type=float, default=None, help="Override 2-term NVFP4 W4A4 ceiling (TFLOP/s)")
    args = ap.parse_args()

    spec = detect_gpu_spec()
    spec = GpuSpec(
        name=spec.name,
        hbm_gbps=args.hbm_gbps or spec.hbm_gbps,
        bf16_tflops=args.bf16_tflops or spec.bf16_tflops,
        int8_tflops=args.int8_tflops or spec.int8_tflops,
        fp4_2term_tflops=args.fp4_2term_tflops or spec.fp4_2term_tflops,
        fp32_tflops=spec.fp32_tflops,
    )

    bench_path = find_cuda_bench(args.cuda_bench)
    models = build_inkling_op_models(args.rows, args.ctx, include_2bit_prep=args.with_2bit_prep)
    ops_to_run = [op for op, m in models.items() if m.visits > 0]
    # Also benchmark moe_sum32 and prep_copy for visibility even when visits==0.
    for extra in ("moe_sum32", "prep_copy"):
        if extra not in ops_to_run:
            ops_to_run.append(extra)

    measured = run_cuda_bench(bench_path, ops_to_run, args.rows, args.ctx, args.reps)
    n_chunks = float(args.pass_rows) / float(args.rows)

    print(
        f"GPU: {spec.name} | Ceilings: HBM {spec.hbm_gbps:.0f} GB/s, "
        f"BF16 {spec.bf16_tflops:.0f} TF/s, INT8 {spec.int8_tflops:.0f} TF/s, "
        f"W4A4(2-term) {spec.fp4_2term_tflops:.0f} TF/s"
    )
    print(
        f"Workload: Inkling-2-Mini NVFP4 | sub_rows={args.rows}, pass_rows={args.pass_rows} "
        f"({n_chunks:.2f} chunks), ctx={args.ctx}, 2bit_prep={int(args.with_2bit_prep)}"
    )
    print()

    rows_out = []
    sum_total_ms = 0.0
    sum_floor_ms = 0.0
    for op, m in models.items():
        if m.visits <= 0 or op not in measured:
            continue
        us_med, _, _ = measured[op]
        t_hbm_us = (m.bytes_hbm / (spec.hbm_gbps * 1e9)) * 1e6 if m.bytes_hbm > 0 else 0.0
        ceil_tf = ceiling_for(spec, m.compute_kind)
        t_comp_us = (m.flops / (ceil_tf * 1e12)) * 1e6 if (m.flops > 0 and ceil_tf > 0) else 0.0
        floor_us = max(t_hbm_us, t_comp_us, 1e-3)
        bound = m.compute_kind.upper() if t_comp_us >= t_hbm_us and t_comp_us > 0 else "HBM"
        eff_pct = min(100.0, 100.0 * floor_us / max(us_med, 1e-6))

        if bound == "HBM":
            ach = f"{(m.bytes_hbm / (us_med * 1e-6)) / 1e9:6.1f} GB/s"
        else:
            ach = f"{(m.flops / (us_med * 1e-6)) / 1e12:6.1f} TF/s"

        total_ms = (us_med * 1e-3) * m.visits * n_chunks
        floor_ms = (floor_us * 1e-3) * m.visits * n_chunks
        wasted_ms = max(0.0, total_ms - floor_ms)
        sum_total_ms += total_ms
        sum_floor_ms += floor_ms
        rows_out.append((wasted_ms, op, m.visits, us_med, floor_us, eff_pct, ach, bound, total_ms, floor_ms, m.note))

    rows_out.sort(key=lambda x: x[0], reverse=True)

    hdr = (
        f"{'Op':<20} {'Vis':>4} {'Med(us)':>9} {'Floor(us)':>10} {'Eff%':>6} "
        f"{'Achieved':>12} {'Bound':>10} {'Tot(ms)':>8} {'Flr(ms)':>8} {'Waste(ms)':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for wasted_ms, op, vis, us_med, floor_us, eff_pct, ach, bound, total_ms, floor_ms, note in rows_out:
        print(
            f"{op:<20} {vis:>4} {us_med:>9.1f} {floor_us:>10.1f} {eff_pct:>5.1f}% "
            f"{ach:>12} {bound:>10} {total_ms:>8.1f} {floor_ms:>8.1f} {wasted_ms:>10.1f}"
        )
    print("-" * len(hdr))
    overall_eff = 100.0 * sum_floor_ms / max(sum_total_ms, 1e-6)
    print(
        f"{'TOTAL (GPU compute)':<20} {'':>4} {'':>9} {'':>10} {overall_eff:>5.1f}% "
        f"{'':>12} {'':>10} {sum_total_ms:>8.1f} {sum_floor_ms:>8.1f} {max(0.0, sum_total_ms - sum_floor_ms):>10.1f}"
    )

    if "prep_copy" in measured and not args.with_2bit_prep:
        pc_us = measured["prep_copy"][0]
        pw_us = measured.get("prep_warp", (0.0, 0.0, 0.0))[0]
        print(f"\nNote: prep_copy (2-bit KV draft) = {pc_us:.1f} us vs prep_warp = {pw_us:.1f} us "
              f"({pc_us / max(pw_us, 1e-3):.1f}x slower; +{((pc_us - pw_us) * 1e-3) * VISITS_GLOBAL * n_chunks:.1f} ms if enabled)")
    if "moe_sum32" in measured and "moe_sum16" in measured:
        s32 = measured["moe_sum32"][0]
        s16 = measured["moe_sum16"][0]
        print(f"Note: moe_sum32 = {s32:.1f} us vs moe_sum16 = {s16:.1f} us "
              f"(+{((s32 - s16) * 1e-3) * VISITS_ALL * n_chunks:.1f} ms when pairs=f32)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
