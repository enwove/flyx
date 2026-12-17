# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Generate a self-contained interactive ModelTree + Space-Time Profiler HTML report.

Usage:
    # From a saved `flyx dry-run` JSON trace:
    python tools/plan_viz.py trace.json -o report.html

    # One-step metadata-only dry-run directly on a local .gguf / .flyx model:
    python tools/plan_viz.py MODEL.gguf --kv-pos 32768 --prefill 16384 --decode 256 -o report.html
"""
from __future__ import annotations

import argparse
import html as html_mod
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__PAGE_TITLE__</title>
<style>
  :root {
    --pv-bg: var(--background, #0d1117);
    --pv-fg: var(--foreground, #e6edf3);
    --pv-muted: var(--muted-foreground, #8b949e);
    --pv-card: var(--card, #161b22);
    --pv-sec: var(--secondary, #21262d);
    --pv-border: var(--border, #30363d);
    --pv-ring: var(--ring, #58a6ff);
    --pv-pri: var(--primary, #2f81f7);
    --pv-pri-fg: var(--primary-foreground, #ffffff);
    --pv-info: var(--info, #58a6ff);
    --pv-ok: var(--success, #3fb950);
    --pv-warn: var(--warning, #d29922);
    --pv-bad: var(--destructive, #f85149);
    --pv-c1: var(--chart-1, #58a6ff);
    --pv-c2: var(--chart-2, #2ea09b);
    --pv-c3: var(--chart-3, #e39a2d);
    --pv-c4: var(--chart-4, #a371f7);
    --pv-c5: var(--chart-5, #ea5d87);
    --pv-r: var(--radius, 8px);
    --pv-sans: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    --pv-mono: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, Consolas, monospace);
  }
  @media (prefers-color-scheme: light) {
    :root:not([data-theme="dark"]) {
      --pv-bg: var(--background, #f6f8fa);
      --pv-fg: var(--foreground, #1f2328);
      --pv-muted: var(--muted-foreground, #59636e);
      --pv-card: var(--card, #ffffff);
      --pv-sec: var(--secondary, #eff2f5);
      --pv-border: var(--border, #d0d7de);
      --pv-ring: var(--ring, #0969da);
      --pv-pri: var(--primary, #0969da);
      --pv-pri-fg: var(--primary-foreground, #ffffff);
      --pv-info: var(--info, #0969da);
      --pv-ok: var(--success, #1a7f37);
      --pv-warn: var(--warning, #9a6700);
      --pv-bad: var(--destructive, #cf222e);
      --pv-c1: var(--chart-1, #0969da);
      --pv-c2: var(--chart-2, #1b8a82);
      --pv-c3: var(--chart-3, #c4760e);
      --pv-c4: var(--chart-4, #8250df);
      --pv-c5: var(--chart-5, #cf3c6e);
    }
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    font-family: var(--pv-sans);
    color: var(--pv-fg);
    font-size: 12px;
    line-height: 1.4;
  }
  body.standalone {
    background: var(--pv-bg);
    padding: 16px;
  }
  .wrap {
    width: 100%;
    max-width: 1200px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .cmdbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px 10px;
    padding: 6px 10px;
    background: var(--pv-sec);
    border: 1px solid var(--pv-border);
    border-radius: var(--pv-r);
    font-family: var(--pv-mono);
    font-size: 10px;
    color: var(--pv-muted);
  }
  .cmdbar strong { color: var(--pv-fg); font-weight: 600; }

  .main-nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
  .page-tabs {
    display: inline-flex;
    background: var(--pv-sec);
    border: 1px solid var(--pv-border);
    border-radius: var(--pv-r);
    padding: 3px;
    gap: 3px;
  }
  .ptab {
    appearance: none;
    border: none;
    background: transparent;
    color: var(--pv-muted);
    font: inherit;
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: calc(var(--pv-r) - 2px);
    cursor: pointer;
    transition: background 0.14s, color 0.14s;
  }
  .ptab:hover { color: var(--pv-fg); }
  .ptab.active { background: var(--pv-pri); color: var(--pv-pri-fg); }

  .workload-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    font-family: var(--pv-mono);
    font-size: 10px;
  }
  .wpill {
    padding: 3px 7px;
    border-radius: 5px;
    background: var(--pv-card);
    border: 1px solid var(--pv-border);
    color: var(--pv-muted);
  }
  .wpill strong { color: var(--pv-fg); }

  .view { display: none; flex-direction: column; gap: 8px; }
  .view.active { display: flex; }

  .panel {
    background: var(--pv-card);
    border: 1px solid var(--pv-border);
    border-radius: var(--pv-r);
    padding: 9px 11px 8px 11px;
  }
  .panel-head {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 4px 10px;
    margin-bottom: 6px;
  }
  .panel-title { font-size: 11.5px; font-weight: 600; color: var(--pv-fg); }
  .panel-note  { font-size: 10px; color: var(--pv-muted); }

  .sizebar {
    height: 18px;
    border-radius: 5px;
    overflow: hidden;
    display: flex;
    border: 1px solid var(--pv-border);
    background: var(--pv-sec);
  }
  .sizebar-seg {
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 9px;
    font-weight: 600;
    font-family: var(--pv-mono);
    color: #ffffff;
    white-space: nowrap;
    overflow: hidden;
    padding: 0 3px;
  }

  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 11px;
    font-size: 10px;
    color: var(--pv-muted);
    margin-top: 5px;
  }
  .leg-item { display: inline-flex; align-items: center; gap: 4px; }
  .swatch { width: 9px; height: 9px; border-radius: 2px; display: inline-block; flex-shrink: 0; }
  .swatch.bg-dash { background: color-mix(in srgb, var(--pv-ok) 24%, transparent); border: 1px dashed var(--pv-ok); }
  .swatch.hatch {
    background: repeating-linear-gradient(
      -45deg,
      color-mix(in srgb, var(--pv-bad) 55%, transparent),
      color-mix(in srgb, var(--pv-bad) 55%, transparent) 2px,
      transparent 2px,
      transparent 4px
    );
    border: 1px solid var(--pv-bad);
  }
  .swatch.dashed { width: 13px; height: 0; border-top: 2px dashed var(--pv-warn); border-radius: 0; }

  .tree-grid {
    display: grid;
    grid-template-columns: 230px minmax(0, 1fr);
    gap: 8px;
    align-items: start;
  }
  @media (max-width: 640px) { .tree-grid { grid-template-columns: 1fr; } }
  .tree-pane {
    background: var(--pv-card);
    border: 1px solid var(--pv-border);
    border-radius: var(--pv-r);
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    max-height: 540px;
    overflow-y: auto;
  }
  .tree-search {
    width: 100%;
    padding: 4px 7px;
    margin-bottom: 4px;
    border: 1px solid var(--pv-border);
    border-radius: 5px;
    background: var(--pv-sec);
    color: var(--pv-fg);
    font: inherit;
    font-size: 10.5px;
  }
  .tree-group-hd {
    font-size: 9.8px;
    font-weight: 700;
    color: var(--pv-muted);
    padding: 5px 6px 2px 6px;
    display: flex;
    justify-content: space-between;
    cursor: pointer;
    user-select: none;
  }
  .tree-group-hd:hover { color: var(--pv-fg); }
  .tree-node {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 4.5px 7px;
    border-radius: 6px;
    border: 1px solid transparent;
    cursor: pointer;
    font-size: 10.8px;
  }
  .tree-node:hover { background: var(--pv-sec); }
  .tree-node.selected {
    background: color-mix(in srgb, var(--pv-pri) 14%, transparent);
    border-color: var(--pv-pri);
    color: var(--pv-fg);
  }
  .tn-left { display: flex; align-items: center; gap: 5px; min-width: 0; }
  .tn-dot  { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
  .tn-name { font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .tn-meta { font-family: var(--pv-mono); font-size: 9.2px; color: var(--pv-muted); white-space: nowrap; }

  .detail-pane {
    background: var(--pv-card);
    border: 1px solid var(--pv-border);
    border-radius: var(--pv-r);
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .det-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding-bottom: 7px;
    border-bottom: 1px solid var(--pv-border);
  }
  .det-title { font-size: 13px; font-weight: 700; color: var(--pv-fg); }
  .det-sub   { font-size: 10px; color: var(--pv-muted); font-family: var(--pv-mono); }

  .jump-btn {
    appearance: none;
    border: 1px solid var(--pv-pri);
    background: color-mix(in srgb, var(--pv-pri) 12%, transparent);
    color: var(--pv-pri);
    font: inherit;
    font-size: 10.2px;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 6px;
    cursor: pointer;
    white-space: nowrap;
  }
  .jump-btn:hover { background: var(--pv-pri); color: var(--pv-pri-fg); }

  .sec-label {
    font-size: 10px;
    font-weight: 700;
    color: var(--pv-muted);
    margin-bottom: 4px;
    display: flex;
    justify-content: space-between;
  }
  .tbl-wrap { width: 100%; overflow-x: auto; }
  table.dtbl { width: 100%; border-collapse: collapse; font-size: 10px; }
  table.dtbl th {
    text-align: left;
    font-weight: 600;
    color: var(--pv-muted);
    padding: 3.5px 5px;
    border-bottom: 1px solid var(--pv-border);
    background: color-mix(in srgb, var(--pv-sec) 60%, transparent);
    font-size: 9.2px;
    white-space: nowrap;
  }
  table.dtbl td {
    padding: 4px 5px;
    border-bottom: 1px solid color-mix(in srgb, var(--pv-border) 55%, transparent);
    vertical-align: middle;
  }
  table.dtbl tr:last-child td { border-bottom: none; }
  .mono { font-family: var(--pv-mono); }
  .num  { text-align: right; font-family: var(--pv-mono); white-space: nowrap; }

  .tag {
    display: inline-block;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 9.1px;
    font-weight: 600;
    font-family: var(--pv-mono);
    white-space: nowrap;
  }
  .tag.vram  { background: color-mix(in srgb, var(--pv-ok) 18%, transparent); color: var(--pv-ok); }
  .tag.pin   { background: color-mix(in srgb, var(--pv-c2) 18%, transparent); color: var(--pv-c2); }
  .tag.pag   { background: color-mix(in srgb, var(--pv-c5) 18%, transparent); color: var(--pv-c5); }
  .tag.disk  { background: color-mix(in srgb, var(--pv-c4) 18%, transparent); color: var(--pv-c4); }
  .tag.fixed { background: color-mix(in srgb, var(--pv-info) 18%, transparent); color: var(--pv-info); }
  .tag.warn  { background: color-mix(in srgb, var(--pv-warn) 18%, transparent); color: var(--pv-warn); }
  .tag.bad   { background: color-mix(in srgb, var(--pv-bad) 18%, transparent); color: var(--pv-bad); }

  .roofline-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 6px;
  }
  @media (max-width: 520px) { .roofline-grid { grid-template-columns: repeat(2, 1fr); } }
  .rl-box { background: var(--pv-sec); border: 1px solid var(--pv-border); border-radius: 6px; padding: 5px 7px; }
  .rl-k   { font-size: 9.2px; color: var(--pv-muted); }
  .rl-v   { font-family: var(--pv-mono); font-size: 11.2px; font-weight: 700; color: var(--pv-fg); margin-top: 1px; }

  .topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; }
  .toggles { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; font-size: 10.5px; color: var(--pv-muted); }
  .toggles label { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; user-select: none; }
  .toggles input[type="checkbox"] { accent-color: var(--pv-pri); margin: 0; }
  .zoom-btn {
    appearance: none;
    border: 1px solid var(--pv-border);
    background: var(--pv-card);
    color: var(--pv-muted);
    font: inherit;
    font-size: 10px;
    padding: 3px 7px;
    border-radius: 5px;
    cursor: pointer;
  }
  .zoom-btn.active { background: var(--pv-pri); color: var(--pv-pri-fg); border-color: var(--pv-pri); }

  .kpis { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 6px; }
  @media (max-width: 560px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .kpi { background: var(--pv-card); border: 1px solid var(--pv-border); border-radius: var(--pv-r); padding: 6px 8px; }
  .kpi-label { font-size: 9.8px; color: var(--pv-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .kpi-val   { font-family: var(--pv-mono); font-size: 13px; font-weight: 700; margin-top: 1px; color: var(--pv-fg); }
  .kpi-sub   { font-size: 9.2px; color: var(--pv-muted); font-family: var(--pv-mono); }
  .kpi-val.warn { color: var(--pv-warn); }
  .kpi-val.bad  { color: var(--pv-bad); }
  .kpi-val.good { color: var(--pv-ok); }

  svg.chart { width: 100%; display: block; overflow: visible; }
  .op-rect { cursor: pointer; transition: opacity 0.12s, filter 0.12s; }
  .op-rect.dim { opacity: 0.22; }
  .op-rect.hi  { filter: brightness(1.18); }
  .dag-node { cursor: pointer; transition: filter 0.12s; }
  .dag-node:hover { filter: brightness(1.12); }

  .sub-title {
    font-size: 10.2px;
    font-weight: 600;
    color: var(--pv-muted);
    margin: 5px 0 2px 0;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }
  .sub-title:first-of-type { margin-top: 0; }
  .sub-title span.sub-note { font-weight: 400; font-size: 9.4px; }

  .inspector {
    background: var(--pv-card);
    border: 1px solid var(--pv-border);
    border-radius: var(--pv-r);
    padding: 7px 10px;
    font-family: var(--pv-mono);
    font-size: 10px;
    color: var(--pv-muted);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 4px 10px;
    min-height: 36px;
  }
  .inspector strong { color: var(--pv-fg); }
  .badge { display: inline-block; padding: 1px 5px; border-radius: 4px; font-size: 9.2px; font-weight: 600; }
  .badge.crit  { background: color-mix(in srgb, var(--pv-info) 20%, transparent); color: var(--pv-info); }
  .badge.bg    { background: color-mix(in srgb, var(--pv-ok) 20%, transparent); color: var(--pv-ok); }
  .badge.stall { background: color-mix(in srgb, var(--pv-bad) 20%, transparent); color: var(--pv-bad); }

  .cand-grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 8px; }
  @media (max-width: 640px) { .cand-grid { grid-template-columns: 1fr; } }
  .empty-note { padding: 16px; text-align: center; color: var(--pv-muted); font-size: 11px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="cmdbar" id="cmdbar"></div>

  <div class="main-nav">
    <div class="page-tabs" id="pageTabs">
      <button class="ptab active" data-page="tree">① 模型树 (ModelTree · 输入/输出/权重/工作区)</button>
      <button class="ptab" data-page="profile">② 时空 Profiling 图 (Timeline + VRAM + Host RAM + 链路)</button>
    </div>
    <div class="workload-pills" id="workloadPills"></div>
  </div>

  <!-- ===================== PAGE 1: MODEL TREE ===================== -->
  <div class="view active" id="view-tree">
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title" id="footprintTitle">模型全局体量分布</span>
        <span class="panel-note">按 ObjectKind 实算字节汇总</span>
      </div>
      <div class="sizebar" id="sizebar"></div>
      <div class="legend" id="sizeLegend"></div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">前向数据流 DAG（按 ModelTree 结构自动生成 · 点击节点查看端口细节）</span>
        <span class="panel-note" id="dagNote"></span>
      </div>
      <svg id="svgDag" class="chart" height="78"></svg>
    </div>

    <div class="tree-grid">
      <div class="tree-pane" id="treePane"></div>
      <div class="detail-pane" id="detailPane"></div>
    </div>
  </div>

  <!-- ===================== PAGE 2: SPACE-TIME PROFILER ===================== -->
  <div class="view" id="view-profile">
    <div class="topbar">
      <div class="toggles" id="zoomBar"></div>
      <div class="toggles">
        <label><input type="checkbox" id="chkDeps" checked /> 依赖 & 搬运箭头</label>
      </div>
    </div>

    <div class="kpis" id="kpis"></div>

    <div class="panel" id="panelTimeline">
      <div class="panel-head">
        <span class="panel-title">① 多通道执行时间线（price_walk_pass 实算起止 · 悬停/点击块跨图联动）</span>
        <span class="panel-note" id="timelineNote"></span>
      </div>
      <svg id="svgTimeline" class="chart" height="178"></svg>
      <div class="legend">
        <span class="leg-item"><span class="swatch" style="background:var(--pv-info)"></span>GPU Calc</span>
        <span class="leg-item"><span class="swatch" style="background:var(--pv-c2)"></span>PCIe H2D (Pull)</span>
        <span class="leg-item"><span class="swatch bg-dash"></span>Return-to-Decode</span>
        <span class="leg-item"><span class="swatch" style="background:var(--pv-c3)"></span>PCIe D2H (Write-back)</span>
        <span class="leg-item"><span class="swatch" style="background:var(--pv-c5)"></span>CPU Stage (2×DDR)</span>
        <span class="leg-item"><span class="swatch" style="background:var(--pv-c4)"></span>Disk (PLE)</span>
        <span class="leg-item"><span class="swatch hatch"></span>暴露等待 (Stall)</span>
      </div>
    </div>

    <div class="panel" id="panelVram">
      <div class="panel-head">
        <span class="panel-title">② 时间 × VRAM 空间图（上: Fixed VA & 常驻/高区保留 / 下: StreamArena 瞬态与工作区）</span>
        <span class="panel-note" id="vramNote"></span>
      </div>
      <svg id="svgVram" class="chart" height="190"></svg>
    </div>

    <div class="panel" id="panelRam">
      <div class="panel-head">
        <span class="panel-title">③ 时间 × Host RAM 统一空间图（上↓ Pinned 锁页 + 中间共享余量 + 下↑ Private Pageable）</span>
        <span class="panel-note" id="ramNote"></span>
      </div>
      <svg id="svgRam" class="chart" height="252"></svg>
    </div>

    <div class="panel" id="panelBw">
      <div class="panel-head">
        <span class="panel-title">④ 全部物理链路转移带宽图（Host DDR 争用 · PCIe 全双工 H2D/D2H · CPU Stage & Disk）</span>
        <span class="panel-note" id="bwNote"></span>
      </div>
      <div class="sub-title"><span>4a. Host DDR 总带宽争用（2·Stage + H2D + D2H + Disk ≤ C_DDR）</span><span class="sub-note">红顶 = 触发 DDR 限速</span></div>
      <svg id="svgBwDdr" class="chart" height="76"></svg>
      <div class="sub-title"><span>4b. PCIe 全双工链路（上方 +H2D 下行 / 下方 −D2H 上行）</span><span class="sub-note">上 = Host→Device · 下 = Device→Host</span></div>
      <svg id="svgBwPcie" class="chart" height="82"></svg>
      <div class="sub-title"><span>4c. 主机搬运 & 磁盘链路（CPU Stage: Pageable↔Pinned · Disk: File→Host）</span></div>
      <svg id="svgBwHost" class="chart" height="76"></svg>
    </div>

    <div class="cand-grid">
      <div class="panel">
        <div class="panel-head">
          <span class="panel-title">候选 Shape 求解对比（UnifiedPlanner 全部评估记录）</span>
          <span class="panel-note" id="candNote"></span>
        </div>
        <div class="tbl-wrap" id="candTable"></div>
      </div>
      <div class="panel">
        <div class="panel-head">
          <span class="panel-title">稳态 Decode 预测（price_decode_round）</span>
          <span class="panel-note" id="decNote"></span>
        </div>
        <div id="decSummary"></div>
      </div>
    </div>

    <div class="inspector" id="inspector">
      <span>悬停或点击任意时间线 / VRAM / Host RAM 块查看公式拆解，支持一键跳转回<strong>① 模型树</strong>查看对应层的精确输入/输出。</span>
    </div>
  </div>
</div>

<script id="flyx-trace-data" type="application/json">__TRACE_JSON__</script>
<script>
(function () {
  const TRACE = JSON.parse(document.getElementById("flyx-trace-data").textContent);
  if (window.self === window.top) document.body.classList.add("standalone");

  const NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs = {}, text = null) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text !== null) n.textContent = text;
    return n;
  }

  function fmtBytes(b) {
    if (!b || b <= 0) return "0 B";
    if (b >= 1073741824) return (b / 1073741824).toFixed(2) + " GiB";
    if (b >= 1048576) return (b / 1048576).toFixed(1) + " MiB";
    if (b >= 1024) return (b / 1024).toFixed(1) + " KiB";
    return b + " B";
  }
  function fmtFlops(f) {
    if (!f || f <= 0) return "—";
    if (f >= 1e12) return (f / 1e12).toFixed(2) + " TFLOP";
    if (f >= 1e9)  return (f / 1e9).toFixed(2) + " GFLOP";
    if (f >= 1e6)  return (f / 1e6).toFixed(1) + " MFLOP";
    return f.toFixed(0);
  }
  function fmtMs(ms) {
    if (!isFinite(ms)) return "—";
    if (ms >= 1000) return (ms / 1000).toFixed(2) + " s";
    if (ms >= 10) return ms.toFixed(1) + " ms";
    return ms.toFixed(2) + " ms";
  }
  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  // ---------------- Shared Header ----------------
  const m = TRACE.model || {};
  const wl = TRACE.workload || {};
  const hw = TRACE.hardware || {};
  const pre = TRACE.prefill || {};
  const dec = TRACE.decode || {};
  const sum = TRACE.summary || {};

  document.getElementById("cmdbar").innerHTML = `
    <span><strong>${esc(m.name || "model")}</strong> (${esc(m.arch || "unknown")}) · VRAM <strong>${fmtBytes(hw.vram_bytes)}</strong> · Pinned <strong>${fmtBytes(hw.pinned_bytes)}</strong> · RAM <strong>${fmtBytes(hw.ram_bytes)}</strong></span>
    <span>H2D <strong>${(hw.pcie_h2d_gbps || 0).toFixed(1)}</strong> · D2H <strong>${(hw.pcie_d2h_gbps || 0).toFixed(1)}</strong> · Stage <strong>${(hw.stage_bw_gbps || 0).toFixed(1)}</strong> · DDR <strong>${(hw.ddr_cap_gbps || 0).toFixed(1)}</strong> GB/s · HBM <strong>${(hw.hbm_bw_gbps || 0).toFixed(0)}</strong> GB/s</span>
  `;

  document.getElementById("workloadPills").innerHTML = `
    <span class="wpill">已有 KV <strong>${wl.kv_pos || 0}</strong></span>
    <span class="wpill">Prefill <strong>${wl.prefill_rows || 0}</strong></span>
    <span class="wpill">Decode <strong>${wl.decode_tokens || 0} tok</strong></span>
    <span class="wpill">KV <strong>${wl.kv_fp8 ? "FP8" : "FP16"}</strong></span>
  `;

  // ---------------- PAGE 1: MODEL TREE ----------------
  const KIND_META = [
    ["expert_group",    "MoE 专家",   "var(--pv-c2)"],
    ["dense_weights",   "Dense 权重", "var(--pv-c3)"],
    ["kv_exact",        "KV Exact",   "var(--pv-info)"],
    ["kv_draft",        "KV Draft",   "var(--pv-c1)"],
    ["recurrent_state", "Recurrent",  "var(--pv-c1)"],
    ["workspace",       "Workspace",  "var(--pv-c5)"],
    ["fixed_weights",   "PLE / 固定", "var(--pv-c4)"],
    ["embed_weights",   "Embed",      "var(--pv-muted)"],
    ["head_weights",    "Head",       "var(--pv-ok)"],
    ["drafter_weights", "Drafter",    "var(--pv-ok)"],
  ];

  function renderFootprint() {
    const byKind = Object.assign({}, sum.bytes_by_kind || {});
    if ((sum.max_step_workspace_bytes || 0) > 0) byKind.workspace = sum.max_step_workspace_bytes;
    const items = KIND_META
      .map(([k, lbl, col]) => ({ key: k, label: lbl, color: col, bytes: byKind[k] || 0 }))
      .filter(x => x.bytes > 0);
    const total = items.reduce((a, x) => a + x.bytes, 0) || 1;

    document.getElementById("footprintTitle").textContent =
      `模型全局体量分布（权重 ${fmtBytes(sum.total_weight_bytes)} · Session 状态 ${fmtBytes(sum.session_state_bytes)} · 单步工作区峰值 ${fmtBytes(sum.max_step_workspace_bytes)}）`;

    const bar = document.getElementById("sizebar");
    const leg = document.getElementById("sizeLegend");
    bar.innerHTML = "";
    leg.innerHTML = "";
    for (const it of items) {
      const pct = (it.bytes / total) * 100;
      const seg = document.createElement("div");
      seg.className = "sizebar-seg";
      seg.style.width = pct.toFixed(3) + "%";
      seg.style.background = it.color;
      seg.title = `${it.label}: ${fmtBytes(it.bytes)} (${pct.toFixed(1)}%)`;
      if (pct >= 8) seg.textContent = `${it.label} ${fmtBytes(it.bytes)}`;
      else if (pct >= 4.2) seg.textContent = it.label;
      bar.appendChild(seg);

      const li = document.createElement("span");
      li.className = "leg-item";
      li.innerHTML = `<span class="swatch" style="background:${it.color}"></span>${esc(it.label)} ${fmtBytes(it.bytes)}`;
      leg.appendChild(li);
    }
  }

  // Flatten displayable tree entries while keeping logical grouping (Embed, Layers..., Drafter, Head).
  const flatNodes = [];
  const nodeByUid = new Map();
  let uidSeq = 0;

  function collectSubtreeData(node) {
    const inputs = [], outputs = [], states = [], weights = [], wops = [];
    let expSummary = null;
    function walk(n, prefix) {
      for (const p of (n.inputs || []))  inputs.push({ ...p, owner: prefix || n.name });
      for (const p of (n.outputs || [])) outputs.push({ ...p, owner: prefix || n.name });
      for (const p of (n.states || []))  states.push({ ...p, owner: prefix || n.name });
      for (const w of (n.weights || [])) weights.push({ ...w, owner: prefix || n.name });
      for (const op of (n.workspace_ops || [])) wops.push({ ...op, owner: prefix || n.name });
      if (n.expert_summary) expSummary = n.expert_summary;
      for (const ch of (n.children || [])) {
        // When inspecting a layer, include its immediate sub-modules (attn/gdn/moe/mlp/ple), not sibling layers.
        if (n.kind === "layer" || n.kind === "drafter" || n.kind === "attention" || n.kind === "moe" || n.kind === "mlp" || n.kind === "gdn" || n.kind === "per_layer_input") {
          walk(ch, ch.name);
        }
      }
    }
    walk(node, "");
    return { inputs, outputs, states, weights, wops, expSummary };
  }

  function extractTreeItems(root) {
    const groups = [];
    const addToGroup = (gName, item) => {
      let g = groups.find(x => x.title === gName);
      if (!g) { g = { title: gName, collapsed: false, items: [] }; groups.push(g); }
      g.items.push(item);
      flatNodes.push(item);
      nodeByUid.set(item.uid, item);
    };

    function colorOfKind(k, hasPle) {
      if (hasPle) return "var(--pv-c4)";
      if (k === "embed") return "var(--pv-muted)";
      if (k === "head" || k === "drafter") return "var(--pv-ok)";
      if (k === "layer") return "var(--pv-c2)";
      if (k === "loop") return "var(--pv-c4)";
      return "var(--pv-info)";
    }

    function walk(n, parentGroup) {
      if (!n) return;
      if (n.kind === "model" || n.kind === "sequence" || n.kind === "region") {
        const grp = n.kind === "region" ? n.name : parentGroup;
        for (const ch of (n.children || [])) walk(ch, grp);
        return;
      }
      if (n.kind === "loop") {
        const gLabel = `${n.name} (循环 ×${n.iterations || 1})`;
        for (const ch of (n.children || [])) walk(ch, gLabel);
        return;
      }
      const hasPle = Boolean((n.dims && n.dims.has_ple) || (n.children || []).some(c => c.kind === "per_layer_input"));
      const groupName = n.kind === "embed" ? "入口模块"
        : (n.kind === "head" || n.kind === "drafter") ? "输出 & 草稿器"
        : (parentGroup || "Transformer 层");
      const uid = "n_" + (uidSeq++);
      const agg = collectSubtreeData(n);
      addToGroup(groupName, {
        uid,
        node: n,
        agg,
        name: n.name || n.kind,
        kind: n.kind,
        physical_layer: n.physical_layer ?? -1,
        color: colorOfKind(n.kind, hasPle),
        meta: fmtBytes(n.total_weight_bytes || 0),
      });
    }
    walk(root, null);
    if (!flatNodes.length && root) {
      const uid = "n_0";
      const item = { uid, node: root, agg: collectSubtreeData(root), name: root.name || "model", kind: root.kind || "model", physical_layer: -1, color: "var(--pv-info)", meta: fmtBytes(sum.total_weight_bytes || 0) };
      addToGroup("模型", item);
    }
    return groups;
  }

  const treeGroups = extractTreeItems(TRACE.model_tree || {});
  let selectedUid = (flatNodes.find(x => x.kind === "layer") || flatNodes[0])?.uid || null;
  let treeFilter = "";

  function renderDag() {
    const svg = document.getElementById("svgDag");
    svg.innerHTML = "";
    const W = 860, H = 82;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const defs = el("defs");
    const mk = el("marker", { id: "dagArr", viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 5, markerHeight: 5, orient: "auto" });
    mk.appendChild(el("path", { d: "M0,1 L8,4 L0,7 Z", fill: "var(--pv-muted)" }));
    defs.appendChild(mk);
    svg.appendChild(defs);

    const embedNode = flatNodes.find(x => x.kind === "embed");
    const layerNodes = flatNodes.filter(x => x.kind === "layer");
    const drafterNode = flatNodes.find(x => x.kind === "drafter");
    const headNode = flatNodes.find(x => x.kind === "head");

    const stages = [];
    if (embedNode) stages.push({ uid: embedNode.uid, title: "Embed", sub: fmtBytes(embedNode.node.total_weight_bytes), col: "var(--pv-muted)" });
    if (layerNodes.length > 0) {
      const n = layerNodes.length;
      if (n <= 3) {
        for (const ln of layerNodes) {
          stages.push({ uid: ln.uid, title: ln.name, sub: fmtBytes(ln.node.total_weight_bytes), col: ln.color });
        }
      } else {
        const mid = Math.floor(n / 2);
        const sumW = (arr) => arr.reduce((a, x) => a + (x.node.total_weight_bytes || 0), 0);
        const midLayers = layerNodes.slice(1, -1);
        stages.push({ uid: layerNodes[0].uid, title: `首层 ${layerNodes[0].name}`, sub: fmtBytes(layerNodes[0].node.total_weight_bytes), col: "var(--pv-c2)" });
        stages.push({ uid: layerNodes[mid].uid, title: `中间层 (${midLayers.length} 层)`, sub: fmtBytes(sumW(midLayers)), col: "var(--pv-c4)" });
        stages.push({ uid: layerNodes[n - 1].uid, title: `尾层 ${layerNodes[n - 1].name}`, sub: fmtBytes(layerNodes[n - 1].node.total_weight_bytes), col: "var(--pv-ok)" });
      }
    }
    if (headNode) stages.push({ uid: headNode.uid, title: "LM Head", sub: fmtBytes(headNode.node.total_weight_bytes), col: "var(--pv-info)" });
    if (drafterNode) stages.push({ uid: drafterNode.uid, title: drafterNode.name, sub: fmtBytes(drafterNode.node.total_weight_bytes), col: "var(--pv-ok)" });

    if (!stages.length) return;
    const count = stages.length;
    const gap = 50;
    const bw = Math.min(116, Math.floor((W - 24 - gap * (count - 1)) / count));
    const totalW = bw * count + gap * (count - 1);
    const startX = (W - totalW) / 2;

    // Representative hidden tensor size from first layer input
    let edgeLbl = "hidden";
    const firstHidden = (layerNodes[0]?.agg.inputs || []).find(p => p.port_type === "hidden_vector" || p.port_type === "activation") ||
                        (embedNode?.agg.outputs || []).find(p => p.port_type === "hidden_vector" || p.port_type === "activation");
    if (firstHidden && firstHidden.valid_bytes > 0) edgeLbl = fmtBytes(firstHidden.valid_bytes);

    document.getElementById("dagNote").textContent = pre.ok && pre.shape
      ? `胜出形状: pass=${pre.shape.pass_rows}, ${pre.shape.order === "layer_by_layer" ? "lbl sub=" + pre.shape.sub_rows : "pbp"}, pull=${pre.shape.pull_ahead}`
      : `ctx=${wl.max_ctx || 0}`;

    stages.forEach((st, idx) => {
      const x = startX + idx * (bw + gap);
      const y = 10, h = 42;
      if (idx > 0) {
        const px = startX + (idx - 1) * (bw + gap) + bw;
        svg.appendChild(el("line", { x1: px, y1: y + h / 2, x2: x - 2, y2: y + h / 2, stroke: "var(--pv-muted)", "stroke-width": 1.2, "marker-end": "url(#dagArr)" }));
        svg.appendChild(el("text", { x: (px + x) / 2, y: y + h / 2 - 5, "text-anchor": "middle", "font-size": 8, "font-family": "var(--pv-mono)", fill: "var(--pv-muted)" }, edgeLbl));
      }
      const sel = st.uid === selectedUid;
      const g = el("g", { class: "dag-node" });
      g.appendChild(el("rect", {
        x, y, width: bw, height: h, rx: 6,
        fill: sel ? `color-mix(in srgb, ${st.col} 24%, transparent)` : `color-mix(in srgb, ${st.col} 10%, transparent)`,
        stroke: sel ? "var(--pv-pri)" : st.col, "stroke-width": sel ? 2 : 1.1
      }));
      g.appendChild(el("text", { x: x + bw / 2, y: y + 17, "text-anchor": "middle", "font-size": 9.8, "font-weight": 700, fill: "var(--pv-fg)" }, st.title.slice(0, 15)));
      g.appendChild(el("text", { x: x + bw / 2, y: y + 32, "text-anchor": "middle", "font-size": 8.6, "font-family": "var(--pv-mono)", fill: "var(--pv-muted)" }, st.sub));
      g.addEventListener("click", () => selectNode(st.uid));
      svg.appendChild(g);
    });

    if ((sum.session_state_bytes || 0) > 0) {
      svg.appendChild(el("line", { x1: startX + 20, y1: 60, x2: startX + totalW - 20, y2: 60, stroke: "var(--pv-info)", "stroke-width": 1.15, "stroke-dasharray": "4,2" }));
      svg.appendChild(el("text", { x: W / 2, y: 73, "text-anchor": "middle", "font-size": 8.4, "font-weight": 600, fill: "var(--pv-info)" },
        `Session 状态总线：KV + Recurrent = ${fmtBytes(sum.session_state_bytes)}（max_ctx=${wl.max_ctx || 0}）`));
    }
  }

  function renderTree() {
    const pane = document.getElementById("treePane");
    pane.innerHTML = "";
    const inp = document.createElement("input");
    inp.className = "tree-search";
    inp.placeholder = "过滤层名 / 模块（如 L16, moe, head）...";
    inp.value = treeFilter;
    inp.addEventListener("input", () => { treeFilter = inp.value.trim().toLowerCase(); renderTreeList(listHost); });
    pane.appendChild(inp);

    const listHost = document.createElement("div");
    pane.appendChild(listHost);
    renderTreeList(listHost);
  }

  function renderTreeList(host) {
    host.innerHTML = "";
    for (const grp of treeGroups) {
      const visible = grp.items.filter(it => !treeFilter || it.name.toLowerCase().includes(treeFilter) || it.kind.includes(treeFilter));
      if (!visible.length) continue;
      const hd = document.createElement("div");
      hd.className = "tree-group-hd";
      hd.innerHTML = `<span>${grp.collapsed ? "▸" : "▾"} ${esc(grp.title)}</span><span>${visible.length}</span>`;
      hd.addEventListener("click", () => { grp.collapsed = !grp.collapsed; renderTreeList(host); });
      host.appendChild(hd);
      if (grp.collapsed && !treeFilter) continue;
      for (const it of visible) {
        const row = document.createElement("div");
        row.className = "tree-node" + (it.uid === selectedUid ? " selected" : "");
        row.innerHTML = `
          <span class="tn-left"><span class="tn-dot" style="background:${it.color}"></span><span class="tn-name">${esc(it.name)}</span></span>
          <span class="tn-meta">${esc(it.meta)}</span>
        `;
        row.addEventListener("click", () => selectNode(it.uid));
        host.appendChild(row);
      }
    }
  }

  function formatPlacementBadge(pl) {
    if (!pl) return `<span class="tag fixed">—</span>`;
    const parts = [];
    if (pl.resident_bytes > 0) parts.push(`<span class="tag vram">VRAM ${fmtBytes(pl.resident_bytes)}</span>`);
    if (pl.streamed_pinned_bytes > 0) parts.push(`<span class="tag pin">流式Pin ${fmtBytes(pl.streamed_pinned_bytes)}</span>`);
    if (pl.streamed_pageable_bytes > 0) parts.push(`<span class="tag pag">流式Pag ${fmtBytes(pl.streamed_pageable_bytes)}</span>`);
    if (pl.host_read_bytes > 0) parts.push(`<span class="tag pin">直读 ${fmtBytes(pl.host_read_bytes)}</span>`);
    if (pl.host_compute_bytes > 0) parts.push(`<span class="tag warn">CPU ${fmtBytes(pl.host_compute_bytes)}</span>`);
    if (pl.total_experts > 0) parts.push(`<span class="tag fixed">专家 ${pl.resident_experts}/${pl.total_experts} VRAM</span>`);
    return parts.length ? parts.join(" ") : `<span class="tag fixed">—</span>`;
  }

  function renderDetail() {
    const item = nodeByUid.get(selectedUid) || flatNodes[0];
    const pane = document.getElementById("detailPane");
    if (!item) { pane.innerHTML = `<div class="empty-note">模型无可用树节点</div>`; return; }
    const n = item.node;
    const agg = item.agg;
    const d = n.dims || {};
    const dimBits = [];
    if (d.hidden) dimBits.push(`H=${d.hidden}`);
    if (d.n_heads) dimBits.push(`Q=${d.n_heads}/KV=${d.n_kv}×${d.head_dim}`);
    if (d.sliding_window) dimBits.push(`SWA=${d.sliding_window}`);
    if (d.recurrent) dimBits.push("Recurrent/GDN");
    if (d.n_experts) dimBits.push(`MoE ${d.n_experts}E top-${d.top_k}`);
    if (d.has_ple) dimBits.push("PLE");

    const portRows = (arr, emptyMsg) => arr.length
      ? arr.map(p => `
          <tr>
            <td class="mono"><strong>${esc(p.name)}</strong></td>
            <td>${esc(p.owner || n.name)}</td>
            <td class="mono">${esc(p.shape || "—")} ${esc(p.dtype || "")}</td>
            <td class="num"><strong>${fmtBytes(p.valid_bytes || p.capacity_bytes)}</strong></td>
            <td class="num">${fmtBytes(p.capacity_bytes)}</td>
            <td><span class="tag ${p.persistent ? "fixed" : "vram"}">${esc(p.scope || "pass")}</span></td>
          </tr>`).join("")
      : `<tr><td colspan="6" style="color:var(--pv-muted)">${emptyMsg}</td></tr>`;

    const weightRows = [];
    for (const w of agg.weights) {
      weightRows.push(`
        <tr>
          <td class="mono"><strong>${esc(w.name)}</strong></td>
          <td class="mono">${esc(w.kind)} · ${esc(w.dtype)}</td>
          <td class="num"><strong>${fmtBytes(w.bytes)}</strong></td>
        </tr>`);
    }
    if (agg.expSummary) {
      const es = agg.expSummary;
      weightRows.push(`
        <tr>
          <td class="mono"><strong>moe.experts[0..${es.count - 1}]</strong></td>
          <td class="mono">${es.count} × ${fmtBytes(es.min_bytes)}${es.max_bytes !== es.min_bytes ? "–" + fmtBytes(es.max_bytes) : ""} · top-${es.top_k} · ${esc(es.dtype)}</td>
          <td class="num"><strong>${fmtBytes(es.total_bytes)}</strong></td>
        </tr>`);
    }

    const sw = n.step_work || null;
    const canJump = pre.ok && (n.physical_layer >= 0 || n.kind === "embed" || n.kind === "head");

    pane.innerHTML = `
      <div class="det-head">
        <div style="min-width:0;flex:1">
          <div class="det-title">${esc(item.name)} <span class="tag fixed">${esc(n.kind)}</span></div>
          <div class="det-sub">physical_layer=${n.physical_layer ?? -1}${dimBits.length ? " · " + esc(dimBits.join(" · ")) : ""} · 权重 ${fmtBytes(n.total_weight_bytes)} · 状态 ${fmtBytes(n.total_state_bytes)}</div>
        </div>
        ${canJump ? `<button class="jump-btn" id="btnJumpProfile">时空图中定位 ↗</button>` : ""}
      </div>

      ${(n.prefill_placement || n.decode_placement) ? `
      <div class="roofline-grid" style="grid-template-columns:repeat(2,minmax(0,1fr))">
        <div class="rl-box"><div class="rl-k">Prefill 落点</div><div style="margin-top:3px;display:flex;flex-wrap:wrap;gap:4px">${formatPlacementBadge(n.prefill_placement)}</div></div>
        <div class="rl-box"><div class="rl-k">Decode 落点</div><div style="margin-top:3px;display:flex;flex-wrap:wrap;gap:4px">${formatPlacementBadge(n.decode_placement)}</div></div>
      </div>` : ""}

      <div>
        <div class="sec-label"><span>输入端口 (Inputs · 本层需要什么)</span><span>${agg.inputs.length} 项</span></div>
        <div class="tbl-wrap"><table class="dtbl">
          <thead><tr><th>端口</th><th>子模块</th><th>Shape / Dtype</th><th class="num">本步有效</th><th class="num">容量</th><th>作用域</th></tr></thead>
          <tbody>${portRows(agg.inputs, "无显式输入端口（见父/子节点）")}</tbody>
        </table></div>
      </div>

      <div>
        <div class="sec-label"><span>输出与持久化状态 (Outputs & States · 本层产出/维护什么)</span><span>${agg.outputs.length + agg.states.length} 项</span></div>
        <div class="tbl-wrap"><table class="dtbl">
          <thead><tr><th>端口 / 状态</th><th>子模块</th><th>Shape / Dtype</th><th class="num">本步有效</th><th class="num">容量</th><th>作用域</th></tr></thead>
          <tbody>${portRows([...agg.outputs, ...agg.states], "无显式输出/状态端口")}</tbody>
        </table></div>
      </div>

      ${weightRows.length ? `
      <div>
        <div class="sec-label"><span>权重叶子 (Weights)</span><span>总计 ${fmtBytes(n.total_weight_bytes)}</span></div>
        <div class="tbl-wrap"><table class="dtbl">
          <thead><tr><th>权重对象</th><th>类型 / 规格 / Dtype</th><th class="num">体积</th></tr></thead>
          <tbody>${weightRows.join("")}</tbody>
        </table></div>
      </div>` : ""}

      <div>
        <div class="sec-label"><span>工作区 & Roofline 估算</span><span>传给 UnifiedPlanner 的计算公式项</span></div>
        <div class="roofline-grid">
          <div class="rl-box"><div class="rl-k">Step Workspace</div><div class="rl-v">${fmtBytes(sw ? sw.workspace_bytes : n.max_workspace_bytes)}</div></div>
          <div class="rl-box"><div class="rl-k">总算力 (FLOPs)</div><div class="rl-v">${sw ? fmtFlops(sw.flops) : "—"}</div></div>
          <div class="rl-box"><div class="rl-k">HBM 读写</div><div class="rl-v">${sw ? fmtBytes((sw.weight_read_bytes || 0) + (sw.kv_read_bytes || 0) + (sw.act_bytes || 0)) : "—"}</div></div>
          <div class="rl-box"><div class="rl-k">估算计算 c_i</div><div class="rl-v" style="color:var(--pv-info)">${sw ? fmtMs(sw.compute_ms) : "—"}</div></div>
        </div>
      </div>
    `;

    const jb = document.getElementById("btnJumpProfile");
    if (jb) {
      jb.addEventListener("click", () => {
        const targetLayer = n.physical_layer;
        switchPage("profile", targetLayer);
      });
    }
  }

  function selectNode(uid) {
    selectedUid = uid;
    renderDag();
    renderTree();
    renderDetail();
  }

  // ---------------- PAGE 2: SPACE-TIME PROFILER ----------------
  let showDeps = true;
  let zoomMode = "all"; // "all" | "head" | "tail"
  let lockedLayer = null;

  function drawTimeGrid(svg, W, L, R, tMin, tMax, xOf, topY, botY, labelY, readyMs) {
    const span = Math.max(tMax - tMin, 1);
    const rawStep = span / 8;
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const nice = [1, 2, 5, 10].find(m => m * mag >= rawStep) * mag;
    const first = Math.ceil(tMin / nice) * nice;
    for (let ms = first; ms <= tMax + 1e-6; ms += nice) {
      const x = xOf(ms);
      if (x < L - 1 || x > W - R + 1) continue;
      svg.appendChild(el("line", {
        x1: x, y1: topY, x2: x, y2: botY,
        stroke: Math.abs(ms) < 1e-6 ? "var(--pv-ring)" : "var(--pv-border)",
        "stroke-width": Math.abs(ms) < 1e-6 ? 1.2 : 0.6,
        "stroke-dasharray": Math.abs(ms) < 1e-6 ? "3,2" : "none",
      }));
      if (labelY !== null) {
        svg.appendChild(el("text", {
          x, y: labelY, "text-anchor": "middle", "font-size": 8.6, "font-family": "var(--pv-mono)",
          fill: Math.abs(ms) < 1e-6 ? "var(--pv-fg)" : "var(--pv-muted)"
        }, Math.abs(ms) < 1e-6 ? "0 ms" : (nice >= 1 ? `${Math.round(ms)}` : ms.toFixed(1))));
      }
    }
    if (readyMs !== null && readyMs >= tMin && readyMs <= tMax) {
      const xR = xOf(readyMs);
      svg.appendChild(el("line", { x1: xR, y1: topY, x2: xR, y2: botY, stroke: "var(--pv-ok)", "stroke-width": 1.2, "stroke-dasharray": "4,2" }));
    }
  }

  function renderProfile(focusLayer = null) {
    if (focusLayer !== null && focusLayer !== undefined) lockedLayer = focusLayer;

    // Candidate & Decode tables always render even in decode-only mode.
    renderCandidatesAndDecode();

    if (!pre.ok || !pre.steps || !pre.steps.length) {
      document.getElementById("kpis").innerHTML = `
        <div class="kpi"><div class="kpi-label">模式</div><div class="kpi-val">${pre.error ? "Prefill 不可行" : "Decode-only"}</div><div class="kpi-sub">${esc(pre.error || "prefill=0")}</div></div>
      `;
      for (const id of ["panelTimeline", "panelVram", "panelRam", "panelBw"]) {
        document.getElementById(id).style.display = "none";
      }
      return;
    }
    for (const id of ["panelTimeline", "panelVram", "panelRam", "panelBw"]) {
      document.getElementById(id).style.display = "";
    }

    const timing = pre.timing || {};
    const vram = pre.vram_layout || {};
    const ram = pre.host_ram || {};
    const steps = pre.steps || [];
    const startup = pre.startup || {};
    const bwSamples = pre.bandwidth_timeline || [];

    const passMs = Math.max(timing.pass_ms || 0, ...steps.map(s => s.comp_end_ms || 0), 0.1);
    const returnMs = (timing.decode_copy_back_ms || 0) + (timing.kv_reload_ms || 0) + (timing.transition_vmm_ms || 0);
    const readyMs = passMs + returnMs;
    const pleLead = (startup.ple_disk_bytes || 0) > 0 ? Math.min(0, startup.ple_disk_start_ms || 0) : 0;

    // Zoom window buttons
    const zBar = document.getElementById("zoomBar");
    zBar.innerHTML = "";
    for (const [key, lbl] of [["all", "完整时间轴"], ["head", "前 35% (进场+启动)"], ["tail", "后 35% (尾步+回填)"]]) {
      const b = document.createElement("button");
      b.className = "zoom-btn" + (zoomMode === key ? " active" : "");
      b.textContent = lbl;
      b.addEventListener("click", () => { zoomMode = key; renderProfile(); });
      zBar.appendChild(b);
    }

    let tMin = pleLead < 0 ? pleLead * 1.08 : -Math.max(readyMs * 0.04, 0.5);
    let tMax = readyMs * 1.07 + 0.5;
    if (zoomMode === "head") { tMax = tMin + (tMax - tMin) * 0.36; }
    else if (zoomMode === "tail") { tMin = tMax - (tMax - tMin) * 0.38; }

    // KPIs
    const gpuUtil = passMs > 0 ? ((timing.compute_total_ms || 0) / passMs) * 100 : 0;
    const stallCnt = steps.filter(s => (s.exposed_transfer_ms || 0) > 0.05).length;
    const throttledMs = bwSamples.filter(s => s.ddr_throttled).reduce((a, s) => a + (s.t1 - s.t0), 0);
    document.getElementById("kpis").innerHTML = `
      <div class="kpi"><div class="kpi-label">Prefill TTFT (含相变)</div><div class="kpi-val">${fmtMs(timing.ttft_ms)}</div><div class="kpi-sub">GPU 活跃 ${gpuUtil.toFixed(1)}% · ${steps.length} 步</div></div>
      <div class="kpi"><div class="kpi-label">GPU 暴露等待 (Stall)</div><div class="kpi-val ${(timing.exposed_transfer_total_ms || 0) > passMs * 0.25 ? "bad" : (timing.exposed_transfer_total_ms || 0) > passMs * 0.1 ? "warn" : "good"}">${fmtMs(timing.exposed_transfer_total_ms)}</div><div class="kpi-sub">${stallCnt} 步有等待</div></div>
      <div class="kpi"><div class="kpi-label">切回 Decode 暴露耗时</div><div class="kpi-val ${returnMs > 1.0 ? "warn" : "good"}">${fmtMs(returnMs)}</div><div class="kpi-sub">尾预载隐藏 ${fmtBytes(timing.tail_overlapped_decode_bytes)}</div></div>
      <div class="kpi"><div class="kpi-label">VRAM 峰值 / 高区保留</div><div class="kpi-val">${fmtBytes(vram.held_peak_bytes)}</div><div class="kpi-sub">高区 0 拷贝 ${fmtBytes(vram.decode_high_zone_bytes)}</div></div>
      <div class="kpi"><div class="kpi-label">Host Pinned / Private RAM</div><div class="kpi-val">${fmtBytes(ram.pinned_peak_bytes)}</div><div class="kpi-sub">RAM ${fmtBytes((ram.pinned_peak_bytes || 0) + (ram.private_pageable_bytes || 0))} · DDR限速 ${fmtMs(throttledMs)}</div></div>
    `;

    const W = 690, L = 76, R = 16, plotW = W - L - R;
    const xOf = (ms) => L + ((ms - tMin) / Math.max(tMax - tMin, 1e-6)) * plotW;

    renderTimelineSvg(W, L, R, tMin, tMax, xOf, steps, startup, timing, passMs, readyMs);
    renderVramSvg(W, L, R, tMin, tMax, xOf, steps, vram, readyMs);
    renderRamSvg(W, L, R, tMin, tMax, xOf, steps, startup, ram, readyMs);
    renderBwSvgs(W, L, R, tMin, tMax, xOf, bwSamples, readyMs);

    if (lockedLayer !== null) highlightLayer(lockedLayer);
    else updateInspector(null);
  }

  function renderTimelineSvg(W, L, R, tMin, tMax, xOf, steps, startup, timing, passMs, readyMs) {
    const svg = document.getElementById("svgTimeline");
    svg.innerHTML = "";
    const H = 178;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const defs = el("defs");
    const pat = el("pattern", { id: "hatchStall", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
    pat.appendChild(el("rect", { width: 6, height: 6, fill: "color-mix(in srgb, var(--pv-bad) 12%, transparent)" }));
    pat.appendChild(el("line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: "var(--pv-bad)", "stroke-width": 1.6, opacity: 0.72 }));
    defs.appendChild(pat);
    svg.appendChild(defs);

    const lanes = [
      { id: "gpu", label: "GPU Calc" },
      { id: "h2d", label: "PCIe H2D" },
      { id: "d2h", label: "PCIe D2H" },
      { id: "stage", label: "CPU Stage" },
      { id: "disk", label: "Disk (PLE)" },
    ];
    const topPad = 14, rowH = 28, barH = 19;
    const laneY = Object.fromEntries(lanes.map((l, i) => [l.id, topPad + i * rowH]));

    document.getElementById("timelineNote").textContent =
      `pass=${fmtMs(passMs)} · H2D ${fmtBytes(timing.h2d_total_bytes)} · D2H ${fmtBytes(timing.d2h_total_bytes)} · Stage ${fmtBytes(timing.stage_total_bytes)}`;

    drawTimeGrid(svg, W, L, R, tMin, tMax, xOf, topPad - 2, topPad + lanes.length * rowH, H - 4, readyMs);
    if (readyMs >= tMin && readyMs <= tMax) {
      svg.appendChild(el("text", { x: xOf(readyMs) - 3, y: topPad - 5, "text-anchor": "end", "font-size": 8.4, "font-weight": 600, fill: "var(--pv-ok)" }, `Decode 就绪 (${fmtMs(readyMs)})`));
    }

    lanes.forEach((l, idx) => {
      const y = laneY[l.id];
      if (idx % 2 === 1) svg.appendChild(el("rect", { x: L, y: y - 4, width: W - L - R, height: rowH, fill: "color-mix(in srgb, var(--pv-sec) 45%, transparent)" }));
      svg.appendChild(el("text", { x: L - 7, y: y + barH / 2 + 3.2, "text-anchor": "end", "font-size": 9.6, "font-weight": 600, fill: "var(--pv-fg)" }, l.label));
    });

    const clipBar = (t0, t1) => {
      const a = Math.max(t0, tMin), b = Math.min(t1, tMax);
      return b > a ? [xOf(a), xOf(b)] : null;
    };

    const drawBar = (lane, t0, t1, col, label, info, dashed = false) => {
      const seg = clipBar(t0, t1);
      if (!seg) return;
      const [x0, x1] = seg, w = Math.max(1.5, x1 - x0), y = laneY[lane];
      const g = el("g", { class: "op-rect", "data-layer": info.physical_layer ?? -1 });
      g.appendChild(el("rect", {
        x: x0, y, width: w, height: barH, rx: 2.5,
        fill: dashed ? `color-mix(in srgb, ${col} 22%, transparent)` : `color-mix(in srgb, ${col} 82%, transparent)`,
        stroke: col, "stroke-width": dashed ? 1.15 : 0.75, "stroke-dasharray": dashed ? "3,2" : "none"
      }));
      if (w >= 28 && label) {
        const maxChars = Math.floor((w - 6) / 5.4);
        if (maxChars >= 2) {
          const shown = label.length <= maxChars ? label : label.slice(0, maxChars - 1) + "…";
          g.appendChild(el("text", {
            x: (x0 + x1) / 2, y: y + barH / 2 + 3, "text-anchor": "middle",
            "font-size": w > 42 ? 8.4 : 7.4, "font-weight": 600, fill: dashed ? "var(--pv-fg)" : "#ffffff"
          }, shown));
        }
      }
      g.addEventListener("mouseenter", () => { if ((info.physical_layer ?? -1) >= 0) highlightLayer(info.physical_layer); updateInspector(info); });
      g.addEventListener("mouseleave", () => { if (lockedLayer !== null) highlightLayer(lockedLayer); else clearHighlight(); });
      g.addEventListener("click", () => {
        if ((info.physical_layer ?? -1) >= 0) {
          lockedLayer = lockedLayer === info.physical_layer ? null : info.physical_layer;
          if (lockedLayer !== null) highlightLayer(lockedLayer); else clearHighlight();
        }
        updateInspector(info);
      });
      svg.appendChild(g);
    };

    // Startup Disk PLE, Startup Stage, Startup H2D
    if ((startup.ple_disk_bytes || 0) > 0) {
      drawBar("disk", startup.ple_disk_start_ms, startup.ple_disk_end_ms, "var(--pv-c4)", "PLE Disk",
        { kind: "Disk (PLE)", label: "PLE Disk offer()", t0: startup.ple_disk_start_ms, t1: startup.ple_disk_end_ms, bytes: startup.ple_disk_bytes, physical_layer: -1, note: "规划前提前读盘进入主存缓冲 Q" });
    }
    if ((startup.stage_bytes || 0) > 0 && startup.stage_end_ms > startup.stage_start_ms) {
      drawBar("stage", startup.stage_start_ms, startup.stage_end_ms, "var(--pv-c5)", "Init Stg",
        { kind: "Stage", label: "Startup Stage", t0: startup.stage_start_ms, t1: startup.stage_end_ms, bytes: startup.stage_bytes, physical_layer: -1, note: "首步前 Pageable→Pinned 预中转" });
    }
    if ((startup.pull_bytes || 0) > 0 && startup.pull_end_ms > startup.pull_start_ms) {
      drawBar("h2d", startup.pull_start_ms, startup.pull_end_ms, "var(--pv-c2)", "Init H2D",
        { kind: "H2D", label: "Startup Pull", t0: startup.pull_start_ms, t1: startup.pull_end_ms, bytes: startup.pull_bytes, physical_layer: -1, note: "首步前合批 H2D 拉取" });
    }

    // Per-step GPU, Stall, H2D, D2H, Stage
    for (let i = 0; i < steps.length; i++) {
      const s = steps[i];
      const prevEnd = i === 0 ? 0 : steps[i - 1].comp_end_ms;
      if ((s.exposed_transfer_ms || 0) > 0.05 && s.comp_start_ms > prevEnd + 0.02) {
        const seg = clipBar(prevEnd, s.comp_start_ms);
        if (seg) {
          const [x0, x1] = seg, w = Math.max(2, x1 - x0), y = laneY.gpu;
          const g = el("g", { class: "op-rect", "data-layer": s.physical_layer });
          g.appendChild(el("rect", { x: x0, y, width: w, height: barH, rx: 2.5, fill: "url(#hatchStall)", stroke: "var(--pv-bad)", "stroke-width": 0.9 }));
          if (w >= 26) g.appendChild(el("text", { x: (x0 + x1) / 2, y: y + barH / 2 + 3, "text-anchor": "middle", "font-size": 7.6, "font-weight": 700, fill: "var(--pv-bad)" }, `等${s.exposed_transfer_ms.toFixed(0)}m`));
          g.addEventListener("mouseenter", () => updateInspector({ kind: "STALL", label: `${s.name} 等待`, t0: prevEnd, t1: s.comp_start_ms, physical_layer: s.physical_layer, note: s.stall_cause || "等待前序搬运" }));
          svg.appendChild(g);
        }
      }
      const shortLbl = s.physical_layer >= 0 ? `L${s.physical_layer}` : s.name;
      drawBar("gpu", s.comp_start_ms, s.comp_end_ms, "var(--pv-info)", shortLbl,
        { kind: "GPU", label: s.name, t0: s.comp_start_ms, t1: s.comp_end_ms, physical_layer: s.physical_layer, note: `compute=${fmtMs(s.compute_ms)} · ws=${fmtBytes(s.workspace_bytes)} · stall=${fmtMs(s.exposed_transfer_ms)}` });
      if ((s.h2d_bytes || 0) > 0 && s.pull_end_ms > s.pull_start_ms) {
        drawBar("h2d", s.pull_start_ms, s.pull_end_ms, "var(--pv-c2)", shortLbl,
          { kind: "H2D", label: `Pull @${s.name}`, t0: s.pull_start_ms, t1: s.pull_end_ms, bytes: s.h2d_bytes, physical_layer: s.physical_layer, note: `pull_for_next · 实算 ${fmtBytes(s.h2d_bytes)} / ${fmtMs(s.pull_end_ms - s.pull_start_ms)}` });
      }
      if ((s.d2h_bytes || 0) > 0 && s.wb_end_ms > s.wb_start_ms) {
        drawBar("d2h", s.wb_start_ms, s.wb_end_ms, "var(--pv-c3)", `WB`,
          { kind: "D2H", label: `WriteBack @${s.name}`, t0: s.wb_start_ms, t1: s.wb_end_ms, bytes: s.d2h_bytes, physical_layer: s.physical_layer, note: `持久化状态异步写回 Host` });
      }
      if ((s.stage_bytes || 0) > 0 && s.stage_end_ms > s.stage_start_ms) {
        drawBar("stage", s.stage_start_ms, s.stage_end_ms, "var(--pv-c5)", `S:${shortLbl}`,
          { kind: "Stage", label: `Stage @${s.name}`, t0: s.stage_start_ms, t1: s.stage_end_ms, bytes: s.stage_bytes, physical_layer: s.physical_layer, note: `Pageable → Pinned StagingRing (2×DDR)` });
      }
    }

    // Return-to-Decode copy-back bar
    const retMs = (timing.decode_copy_back_ms || 0) + (timing.kv_reload_ms || 0);
    const retBytes = (timing.non_overlappable_pinned_bytes || 0) + (timing.non_overlappable_pageable_bytes || 0) + (timing.kv_reload_bytes || 0);
    if (retMs > 0.05) {
      drawBar("h2d", passMs, passMs + retMs, "var(--pv-ok)", "Return",
        { kind: "Return", label: "切回 Decode 回填", t0: passMs, t1: passMs + retMs, bytes: retBytes, physical_layer: -1, note: `非重叠权重回填 ${fmtMs(timing.decode_copy_back_ms)} + KV 重载 ${fmtMs(timing.kv_reload_ms)}` }, true);
    }
  }

  function renderVramSvg(W, L, R, tMin, tMax, xOf, steps, vram, readyMs) {
    const svg = document.getElementById("svgVram");
    svg.innerHTML = "";
    const H = 190;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const topPad = 8, botPad = 18, plotH = H - topPad - botPad;
    const capBytes = Math.max(vram.budget_bytes || 1, vram.held_peak_bytes || 1);
    const yOf = (b) => topPad + ((capBytes - Math.min(b, capBytes)) / capBytes) * plotH;

    document.getElementById("vramNote").textContent =
      `预算 ${fmtBytes(vram.budget_bytes)} · Arena ${fmtBytes(vram.arena_bytes)} · 常驻 ${fmtBytes(vram.resident_bytes)} · D_dual ${fmtBytes(vram.d_dual_bytes)}`;

    for (let k = 0; k <= 4; k++) {
      const val = (capBytes * k) / 4;
      const y = yOf(val);
      svg.appendChild(el("line", { x1: L, y1: y, x2: W - R, y2: y, stroke: "var(--pv-border)", "stroke-width": 0.65 }));
      svg.appendChild(el("text", { x: L - 7, y: y + 3, "text-anchor": "end", "font-size": 8.4, "font-family": "var(--pv-mono)", fill: "var(--pv-muted)" }, fmtBytes(val).replace(" GiB", "G").replace(" MiB", "M")));
    }
    drawTimeGrid(svg, W, L, R, tMin, tMax, xOf, topPad, topPad + plotH, H - 4, readyMs);

    const x0All = L, wAll = W - L - R;
    // Top bands: Fixed VA, then Decode High-Zone / Prefill Resident weights above Arena
    let topCursor = capBytes;
    if ((vram.fixed_bytes || 0) > 0) {
      const lo = Math.max(0, topCursor - vram.fixed_bytes);
      svg.appendChild(el("rect", { x: x0All, y: yOf(topCursor), width: wAll, height: Math.max(2, yOf(lo) - yOf(topCursor)), fill: "color-mix(in srgb, var(--pv-muted) 22%, transparent)", stroke: "var(--pv-border)", "stroke-width": 0.75 }));
      if (yOf(lo) - yOf(topCursor) > 10) svg.appendChild(el("text", { x: x0All + 6, y: (yOf(topCursor) + yOf(lo)) / 2 + 3, "font-size": 8.4, "font-weight": 600, fill: "var(--pv-fg)" }, `Fixed VA (${fmtBytes(vram.fixed_bytes)} · KV / Session State)`));
      topCursor = lo;
    }
    if ((vram.decode_high_zone_bytes || 0) > 0) {
      const lo = Math.max(vram.arena_bytes || 0, topCursor - vram.decode_high_zone_bytes);
      if (topCursor > lo) {
        svg.appendChild(el("rect", { x: x0All, y: yOf(topCursor), width: wAll, height: Math.max(2, yOf(lo) - yOf(topCursor)), fill: "color-mix(in srgb, var(--pv-c4) 15%, transparent)", stroke: "var(--pv-c4)", "stroke-width": 0.8 }));
        if (yOf(lo) - yOf(topCursor) > 10) svg.appendChild(el("text", { x: x0All + 6, y: (yOf(topCursor) + yOf(lo)) / 2 + 3, "font-size": 8.4, "font-weight": 600, fill: "var(--pv-c4)" }, `Decode 高区保留 (${fmtBytes(vram.decode_high_zone_bytes)} · Prefill 未覆盖，0 拷贝)`));
        topCursor = lo;
      }
    }
    const extraRes = Math.max(0, (vram.resident_bytes || 0) - (vram.decode_high_zone_bytes || 0));
    if (extraRes > 0) {
      const lo = Math.max(vram.arena_bytes || 0, topCursor - extraRes);
      if (topCursor > lo) {
        svg.appendChild(el("rect", { x: x0All, y: yOf(topCursor), width: wAll, height: Math.max(2, yOf(lo) - yOf(topCursor)), fill: "color-mix(in srgb, var(--pv-ok) 15%, transparent)", stroke: "var(--pv-ok)", "stroke-width": 0.75 }));
        if (yOf(lo) - yOf(topCursor) > 10) svg.appendChild(el("text", { x: x0All + 6, y: (yOf(topCursor) + yOf(lo)) / 2 + 3, "font-size": 8.4, "font-weight": 600, fill: "var(--pv-ok)" }, `Prefill 常驻权重 (${fmtBytes(extraRes)})`));
      }
    }

    // StreamArena coalesced blocks [offset, offset + bytes)
    for (const blk of (vram.arena_blocks || [])) {
      const a = Math.max(blk.t_start_ms, tMin), b = Math.min(blk.t_end_ms, tMax);
      if (b <= a || !blk.bytes) continue;
      const x0 = xOf(a), x1 = xOf(b), yTop = yOf(blk.offset + blk.bytes), yBot = yOf(blk.offset);
      const col = blk.host_tier === "pageable" ? "var(--pv-c5)" : "var(--pv-c2)";
      const g = el("g", { class: "op-rect", "data-layer": blk.physical_layer ?? -1 });
      g.appendChild(el("rect", { x: x0, y: yTop + 0.5, width: Math.max(1.5, x1 - x0), height: Math.max(1.5, yBot - yTop - 1), rx: 1.5, fill: `color-mix(in srgb, ${col} 30%, transparent)`, stroke: col, "stroke-width": 0.8 }));
      if (x1 - x0 > 26 && yBot - yTop > 10) {
        g.appendChild(el("text", { x: (x0 + x1) / 2, y: (yTop + yBot) / 2 + 2.8, "text-anchor": "middle", "font-size": 7.6, "font-weight": 600, fill: "var(--pv-fg)" }, blk.label));
      }
      g.addEventListener("mouseenter", () => {
        if ((blk.physical_layer ?? -1) >= 0) highlightLayer(blk.physical_layer);
        updateInspector({ kind: "VRAM Arena", label: blk.label, t0: blk.t_start_ms, t1: blk.t_end_ms, bytes: blk.bytes, physical_layer: blk.physical_layer, note: `offset=${fmtBytes(blk.offset)} · host=${blk.host_tier} · ${blk.object_count} 对象` });
      });
      g.addEventListener("mouseleave", () => { if (lockedLayer !== null) highlightLayer(lockedLayer); else clearHighlight(); });
      svg.appendChild(g);
    }

    // Per-step Workspace transient rectangles inside Arena
    for (const s of steps) {
      if (!s.workspace_bytes) continue;
      const a = Math.max(s.comp_start_ms, tMin), b = Math.min(s.comp_end_ms, tMax);
      if (b <= a) continue;
      const x0 = xOf(a), x1 = xOf(b), yTop = yOf(s.workspace_offset + s.workspace_bytes), yBot = yOf(s.workspace_offset);
      const g = el("g", { class: "op-rect", "data-layer": s.physical_layer ?? -1 });
      g.appendChild(el("rect", { x: x0, y: yTop + 0.5, width: Math.max(1.5, x1 - x0), height: Math.max(1.5, yBot - yTop - 1), rx: 1.5, fill: "color-mix(in srgb, var(--pv-info) 24%, transparent)", stroke: "var(--pv-info)", "stroke-width": 0.75 }));
      if (x1 - x0 > 22 && yBot - yTop > 10) {
        g.appendChild(el("text", { x: (x0 + x1) / 2, y: (yTop + yBot) / 2 + 2.8, "text-anchor": "middle", "font-size": 7.4, "font-weight": 600, fill: "var(--pv-fg)" }, `WS${s.index}`));
      }
      svg.appendChild(g);
    }

    // D_dual watermark dashed line (pill placed inside right plot edge so it never overlaps left y-axis ticks)
    if ((vram.d_dual_bytes || 0) > 0 && vram.d_dual_bytes < capBytes) {
      const yD = yOf(vram.d_dual_bytes);
      svg.appendChild(el("line", { x1: L, y1: yD, x2: W - R, y2: yD, stroke: "var(--pv-warn)", "stroke-width": 1.25, "stroke-dasharray": "5,3" }));
      const dLbl = `D_dual ${fmtBytes(vram.d_dual_bytes)}`;
      const pillW = Math.max(76, dLbl.length * 5.2 + 12);
      const pillX = W - R - pillW - 4;
      svg.appendChild(el("rect", { x: pillX, y: yD - 7, width: pillW, height: 14, rx: 3, fill: "var(--pv-card)", stroke: "var(--pv-warn)", "stroke-width": 0.9 }));
      svg.appendChild(el("text", { x: pillX + pillW / 2, y: yD + 2.6, "text-anchor": "middle", "font-size": 7.4, "font-weight": 700, "font-family": "var(--pv-mono)", fill: "var(--pv-warn)" }, dLbl));
    }
  }

  function renderRamSvg(W, L, R, tMin, tMax, xOf, steps, startup, ram, readyMs) {
    const svg = document.getElementById("svgRam");
    svg.innerHTML = "";
    const H = 252;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const topPad = 8, ramBot = 212, plotH = ramBot - topPad;
    const ramCap = Math.max(ram.ram_budget_bytes || 1, (ram.pinned_peak_bytes || 0) + (ram.private_pageable_bytes || 0));
    const pinCap = Math.min(ram.pinned_budget_bytes || 0, ramCap);
    const yOf = (b) => topPad + ((ramCap - Math.max(0, Math.min(b, ramCap))) / ramCap) * plotH;

    document.getElementById("ramNote").textContent =
      `Pinned 峰值 ${fmtBytes(ram.pinned_peak_bytes)} / ${fmtBytes(pinCap)} · Private Pageable ${fmtBytes(ram.private_pageable_bytes)} · StagingRing ${fmtBytes(ram.stage_ring_bytes)}`;

    // Zone tints: Top Pinned Cap Zone, Middle Free Headroom, Bottom Pageable Zone
    const pinFloor = Math.max(0, ramCap - pinCap);
    svg.appendChild(el("rect", { x: L, y: yOf(ramCap), width: W - L - R, height: yOf(pinFloor) - yOf(ramCap), fill: "color-mix(in srgb, var(--pv-c2) 5%, transparent)" }));
    svg.appendChild(el("rect", { x: L, y: yOf(pinFloor), width: W - L - R, height: yOf(0) - yOf(pinFloor), fill: "color-mix(in srgb, var(--pv-c5) 5%, transparent)" }));

    for (const [b, lbl] of [[ramCap, fmtBytes(ramCap).replace(" GiB", "G")], [ramCap * 0.8, "Pin↓"], [ramCap * 0.25, "Pag↑"], [0, "0"]]) {
      const y = yOf(b);
      if (b === ramCap || b === 0) svg.appendChild(el("line", { x1: L, y1: y, x2: W - R, y2: y, stroke: "var(--pv-border)", "stroke-width": 0.7 }));
      svg.appendChild(el("text", { x: L - 7, y: y + 3, "text-anchor": "end", "font-size": 8.4, "font-family": "var(--pv-mono)", "font-weight": (lbl === "Pin↓" || lbl === "Pag↑") ? 700 : 400, fill: lbl === "Pin↓" ? "var(--pv-c2)" : lbl === "Pag↑" ? "var(--pv-c5)" : "var(--pv-muted)" }, lbl));
    }
    drawTimeGrid(svg, W, L, R, tMin, tMax, xOf, topPad, 234, H - 4, readyMs);

    const x0All = L, wAll = W - L - R;

    // Top-down Pinned: Persistent Pinned weights -> StagingRing -> Dynamic events
    let pinCur = ramCap;
    const pinW = Math.min(ram.pinned_weight_bytes || 0, pinCap);
    if (pinW > 0) {
      const lo = pinCur - pinW;
      svg.appendChild(el("rect", { x: x0All, y: yOf(pinCur), width: wAll, height: Math.max(2, yOf(lo) - yOf(pinCur)), fill: "color-mix(in srgb, var(--pv-c2) 18%, transparent)", stroke: "var(--pv-c2)", "stroke-width": 0.75 }));
      if (yOf(lo) - yOf(pinCur) > 10) svg.appendChild(el("text", { x: x0All + 6, y: (yOf(pinCur) + yOf(lo)) / 2 + 3, "font-size": 8.2, "font-weight": 600, fill: "var(--pv-fg)" }, `Pinned 常驻权重 / 镜像 (${fmtBytes(pinW)})`));
      pinCur = lo;
    }

    const ringB = Math.min(ram.stage_ring_bytes || 0, Math.max(0, pinCur - pinFloor));
    const ringTop = pinCur, ringBot = pinCur - ringB;
    if (ringB > 0) {
      svg.appendChild(el("rect", { x: x0All, y: yOf(ringTop), width: wAll, height: Math.max(2, yOf(ringBot) - yOf(ringTop)), fill: "color-mix(in srgb, var(--pv-c5) 10%, transparent)", stroke: "var(--pv-c5)", "stroke-width": 0.7, "stroke-dasharray": "3,2" }));
      if (yOf(ringBot) - yOf(ringTop) > 9) svg.appendChild(el("text", { x: x0All + 6, y: (yOf(ringTop) + yOf(ringBot)) / 2 + 2.8, "font-size": 8, fill: "var(--pv-muted)" }, `StagingRing 预留 (${fmtBytes(ringB)})`));
      pinCur = ringBot;
    }

    // Bottom-up Private Pageable weights
    const pagB = Math.min(ram.private_pageable_bytes || ram.pageable_weight_bytes || 0, Math.max(0, pinCur));
    if (pagB > 0) {
      svg.appendChild(el("rect", { x: x0All, y: yOf(pagB), width: wAll, height: Math.max(2, yOf(0) - yOf(pagB)), fill: "color-mix(in srgb, var(--pv-c5) 16%, transparent)", stroke: "var(--pv-c5)", "stroke-width": 0.75 }));
      if (yOf(0) - yOf(pagB) > 10) svg.appendChild(el("text", { x: x0All + 6, y: (yOf(pagB) + yOf(0)) / 2 + 3, "font-size": 8.2, "font-weight": 600, fill: "var(--pv-fg)" }, `Private Pageable 权重 & 状态 (${fmtBytes(pagB)})`));
    }

    // Dynamic Host RAM events (stage_ring pulses, d2h_wb, ple_disk)
    const events = ram.events || [];
    let ringToggle = 0;
    for (const ev of events) {
      const a = Math.max(ev.t_start_ms, tMin), b = Math.min(ev.t_end_ms, tMax);
      if (b <= a) continue;
      const x0 = xOf(a), x1 = xOf(b);
      if (ev.kind === "stage_ring" && ringB > 0) {
        const half = ringB * 0.5;
        const slotTop = ringToggle % 2 === 0 ? ringTop : ringTop - half;
        const slotBot = slotTop - half;
        ringToggle++;
        const g = el("g", { class: "op-rect", "data-layer": ev.physical_layer ?? -1 });
        g.appendChild(el("rect", { x: x0, y: yOf(slotTop) + 0.5, width: Math.max(1.5, x1 - x0), height: Math.max(2, yOf(slotBot) - yOf(slotTop) - 1), rx: 1.5, fill: "color-mix(in srgb, var(--pv-c5) 38%, transparent)", stroke: "var(--pv-c5)", "stroke-width": 0.8 }));
        if (showDeps && pagB > 0 && events.length <= 40) {
          const mx = (x0 + Math.min(x1, xOf(ev.t_write_end_ms))) / 2;
          svg.appendChild(el("line", { x1: mx, y1: yOf(pagB), x2: mx, y2: yOf(slotBot), stroke: "var(--pv-c5)", "stroke-width": 0.9, "stroke-dasharray": "2,2", opacity: 0.65 }));
        }
        svg.appendChild(g);
      } else if (ev.kind === "d2h_wb") {
        const wbH = Math.max(ramCap * 0.035, ev.bytes);
        const top = Math.max(pinFloor + wbH, pinCur), bot = top - wbH;
        svg.appendChild(el("rect", { x: x0, y: yOf(top), width: Math.max(1.5, x1 - x0), height: Math.max(2, yOf(bot) - yOf(top)), rx: 1.5, fill: "color-mix(in srgb, var(--pv-c3) 34%, transparent)", stroke: "var(--pv-c3)", "stroke-width": 0.8 }));
      }
    }

    // Free RAM headroom label between pinCur and pagB
    const freeBytes = Math.max(0, pinCur - pagB);
    if (yOf(pagB) - yOf(pinCur) > 18) {
      const midY = (yOf(pinCur) + yOf(pagB)) / 2;
      const lbl = `共享空闲 Host RAM 余量 ≈ ${fmtBytes(freeBytes)}（上↓ Pinned / 下↑ Pageable）`;
      const pillW = 330, pillX = L + (W - L - R - pillW) / 2;
      svg.appendChild(el("rect", { x: pillX, y: midY - 8.5, width: pillW, height: 17, rx: 4, fill: "color-mix(in srgb, var(--pv-card) 88%, transparent)", stroke: "color-mix(in srgb, var(--pv-ok) 38%, transparent)", "stroke-width": 0.8 }));
      svg.appendChild(el("text", { x: L + (W - L - R) / 2, y: midY + 3, "text-anchor": "middle", "font-size": 8.4, "font-weight": 600, fill: "var(--pv-ok)" }, lbl));
    }

    // Pinned Cap dashed line (pill inside right plot edge so it never collides with left Pin↓ / Pag↑ ticks)
    const yPinCap = yOf(pinFloor);
    svg.appendChild(el("line", { x1: L, y1: yPinCap, x2: W - R, y2: yPinCap, stroke: "var(--pv-warn)", "stroke-width": 1.25, "stroke-dasharray": "5,3" }));
    const pinLbl = `Pin上限 ${fmtBytes(pinCap)}`;
    const pinPillW = Math.max(80, pinLbl.length * 5.2 + 16);
    const pinPillX = W - R - pinPillW - 4;
    svg.appendChild(el("rect", { x: pinPillX, y: yPinCap - 7, width: pinPillW, height: 14, rx: 3, fill: "var(--pv-card)", stroke: "var(--pv-warn)", "stroke-width": 0.9 }));
    svg.appendChild(el("text", { x: pinPillX + pinPillW / 2, y: yPinCap + 2.6, "text-anchor": "middle", "font-size": 7.4, "font-weight": 700, "font-family": "var(--pv-mono)", fill: "var(--pv-warn)" }, pinLbl));

    // External Disk / mmap strip
    svg.appendChild(el("rect", { x: L, y: 218, width: W - L - R, height: 15, rx: 2, fill: "color-mix(in srgb, var(--pv-c4) 10%, transparent)", stroke: "var(--pv-border)", "stroke-width": 0.7, "stroke-dasharray": "3,2" }));
    svg.appendChild(el("text", { x: L - 7, y: 228.5, "text-anchor": "end", "font-size": 8.2, "font-weight": 600, fill: "var(--pv-c4)" }, "Disk/mmap"));
    svg.appendChild(el("text", { x: L + 8, y: 228.5, "font-size": 7.8, fill: "var(--pv-muted)" },
      (ram.disk_fixed_bytes || 0) > 0
        ? `File-Backed / PLE 表 (${fmtBytes(ram.disk_fixed_bytes)} · 不计入 Private RAM 预算)`
        : `File-Backed / NVMe 模型文件映射 (${fmtBytes(m.file_bytes)} · 不计入 Private RAM 预算)`));
    if ((startup.ple_disk_bytes || 0) > 0) {
      const a = Math.max(startup.ple_disk_start_ms, tMin), b = Math.min(startup.ple_disk_end_ms, tMax);
      if (b > a) {
        svg.appendChild(el("rect", { x: xOf(a), y: 219, width: Math.max(2, xOf(b) - xOf(a)), height: 13, rx: 2, fill: "color-mix(in srgb, var(--pv-c4) 70%, transparent)", stroke: "var(--pv-c4)", "stroke-width": 0.9 }));
      }
    }
  }

  function renderBwSvgs(W, L, R, tMin, tMax, xOf, samples, readyMs) {
    const capDdr = hw.ddr_cap_gbps || 64;
    const capH2d = hw.pcie_h2d_gbps || 50;
    const capD2h = hw.pcie_d2h_gbps || 46;
    const capStg = hw.stage_bw_gbps || 28;
    const capDsk = hw.disk_bw_gbps || 6.5;

    document.getElementById("bwNote").textContent =
      `C_DDR=${capDdr.toFixed(1)} · C_H2D=${capH2d.toFixed(1)} · C_D2H=${capD2h.toFixed(1)} · C_Stage=${capStg.toFixed(1)} GB/s`;

    // 4a. Host DDR
    {
      const svg = document.getElementById("svgBwDdr"); svg.innerHTML = "";
      const H = 76; svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      const topPad = 8, botPad = 10, plotH = H - topPad - botPad;
      const maxBw = Math.max(capDdr * 1.15, ...samples.map(s => s.ddr_used_gbps || 0), 20);
      const yOf = (v) => topPad + ((maxBw - v) / maxBw) * plotH;
      for (const v of [0, maxBw / 2, maxBw]) {
        const y = yOf(v);
        svg.appendChild(el("line", { x1: L, y1: y, x2: W - R, y2: y, stroke: "var(--pv-border)", "stroke-width": 0.6 }));
        svg.appendChild(el("text", { x: L - 7, y: y + 3, "text-anchor": "end", "font-size": 8.2, "font-family": "var(--pv-mono)", fill: "var(--pv-muted)" }, `${Math.round(v)}G`));
      }
      drawTimeGrid(svg, W, L, R, tMin, tMax, xOf, topPad, topPad + plotH, null, readyMs);
      for (const s of samples) {
        const a = Math.max(s.t0, tMin), b = Math.min(s.t1, tMax);
        if (b <= a) continue;
        const x0 = xOf(a), w = Math.max(1, xOf(b) - x0);
        let acc = 0;
        for (const [k, mult, col] of [["disk_gbps", 1, "var(--pv-c4)"], ["d2h_gbps", 1, "var(--pv-c3)"], ["h2d_gbps", 1, "var(--pv-c2)"], ["stage_gbps", 2, "var(--pv-c5)"]]) {
          const v = (s[k] || 0) * mult;
          if (v <= 0.01) continue;
          const top = Math.min(acc + v, maxBw);
          svg.appendChild(el("rect", { x: x0, y: yOf(top), width: w + 0.3, height: Math.max(0.5, yOf(acc) - yOf(top)), fill: `color-mix(in srgb, ${col} 68%, transparent)` }));
          acc = top;
        }
        if (s.ddr_throttled) svg.appendChild(el("line", { x1: x0, y1: yOf(capDdr), x2: x0 + w, y2: yOf(capDdr), stroke: "var(--pv-bad)", "stroke-width": 2.2 }));
      }
      const yCap = yOf(capDdr);
      svg.appendChild(el("line", { x1: L, y1: yCap, x2: W - R, y2: yCap, stroke: "var(--pv-bad)", "stroke-width": 1.1, "stroke-dasharray": "4,3" }));
      svg.appendChild(el("text", { x: W - R - 4, y: yCap - 2, "text-anchor": "end", "font-size": 8, "font-weight": 600, fill: "var(--pv-bad)", style: "paint-order:stroke;stroke:var(--pv-card);stroke-width:3px" }, `C_DDR=${capDdr.toFixed(1)} GB/s`));
    }

    // 4b. PCIe Full-Duplex (+H2D / -D2H)
    {
      const svg = document.getElementById("svgBwPcie"); svg.innerHTML = "";
      const H = 82; svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      const topPad = 8, botPad = 8, plotH = H - topPad - botPad, maxV = Math.max(capH2d, capD2h) * 1.15, midY = topPad + plotH / 2;
      const yOf = (v) => midY - (v / maxV) * (plotH / 2);
      for (const [v, lbl] of [[capH2d, `+${Math.round(capH2d)} H2D`], [0, "0"], [-capD2h, `−${Math.round(capD2h)} D2H`]]) {
        const y = yOf(v);
        svg.appendChild(el("line", { x1: L, y1: y, x2: W - R, y2: y, stroke: v === 0 ? "var(--pv-ring)" : "var(--pv-border)", "stroke-width": v === 0 ? 1 : 0.6 }));
        svg.appendChild(el("text", { x: L - 7, y: y + 3, "text-anchor": "end", "font-size": 7.8, "font-family": "var(--pv-mono)", fill: "var(--pv-muted)" }, lbl));
      }
      drawTimeGrid(svg, W, L, R, tMin, tMax, xOf, topPad, topPad + plotH, null, readyMs);
      for (const s of samples) {
        const a = Math.max(s.t0, tMin), b = Math.min(s.t1, tMax);
        if (b <= a) continue;
        const x0 = xOf(a), w = Math.max(1, xOf(b) - x0);
        if ((s.h2d_gbps || 0) > 0.05) {
          svg.appendChild(el("rect", { x: x0, y: yOf(s.h2d_gbps), width: w + 0.3, height: midY - yOf(s.h2d_gbps), fill: s.h2d_bg ? "color-mix(in srgb, var(--pv-ok) 58%, transparent)" : "color-mix(in srgb, var(--pv-c2) 72%, transparent)" }));
        }
        if ((s.d2h_gbps || 0) > 0.05) {
          svg.appendChild(el("rect", { x: x0, y: midY, width: w + 0.3, height: yOf(-s.d2h_gbps) - midY, fill: "color-mix(in srgb, var(--pv-c3) 72%, transparent)" }));
        }
      }
      svg.appendChild(el("line", { x1: L, y1: yOf(capH2d), x2: W - R, y2: yOf(capH2d), stroke: "var(--pv-c2)", "stroke-width": 1, "stroke-dasharray": "4,3" }));
      svg.appendChild(el("line", { x1: L, y1: yOf(-capD2h), x2: W - R, y2: yOf(-capD2h), stroke: "var(--pv-c3)", "stroke-width": 1, "stroke-dasharray": "4,3" }));
    }

    // 4c. CPU Stage & Disk
    {
      const svg = document.getElementById("svgBwHost"); svg.innerHTML = "";
      const H = 76; svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      const topPad = 9, botPad = 17, plotH = H - topPad - botPad, maxV = Math.max(capStg, capDsk) * 1.25;
      const yOf = (v) => topPad + ((maxV - v) / maxV) * plotH;
      for (const v of [0, maxV / 2, maxV]) {
        const y = yOf(v);
        svg.appendChild(el("line", { x1: L, y1: y, x2: W - R, y2: y, stroke: "var(--pv-border)", "stroke-width": 0.6 }));
        svg.appendChild(el("text", { x: L - 7, y: y + 3, "text-anchor": "end", "font-size": 8.2, "font-family": "var(--pv-mono)", fill: "var(--pv-muted)" }, `${Math.round(v)}G`));
      }
      drawTimeGrid(svg, W, L, R, tMin, tMax, xOf, topPad, topPad + plotH, H - 4, readyMs);
      for (const s of samples) {
        const a = Math.max(s.t0, tMin), b = Math.min(s.t1, tMax);
        if (b <= a) continue;
        const x0 = xOf(a), w = Math.max(1, xOf(b) - x0);
        if ((s.stage_gbps || 0) > 0.05) svg.appendChild(el("rect", { x: x0, y: yOf(s.stage_gbps), width: w + 0.3, height: yOf(0) - yOf(s.stage_gbps), fill: "color-mix(in srgb, var(--pv-c5) 65%, transparent)" }));
        if ((s.disk_gbps || 0) > 0.05)  svg.appendChild(el("rect", { x: x0, y: yOf(s.disk_gbps),  width: w + 0.3, height: yOf(0) - yOf(s.disk_gbps),  fill: "color-mix(in srgb, var(--pv-c4) 72%, transparent)" }));
      }
      svg.appendChild(el("line", { x1: L, y1: yOf(capStg), x2: W - R, y2: yOf(capStg), stroke: "var(--pv-c5)", "stroke-width": 1, "stroke-dasharray": "4,3" }));
      svg.appendChild(el("line", { x1: L, y1: yOf(capDsk), x2: W - R, y2: yOf(capDsk), stroke: "var(--pv-c4)", "stroke-width": 1, "stroke-dasharray": "4,3" }));
      svg.appendChild(el("text", { x: W - R - 4, y: yOf(capStg) - 2, "text-anchor": "end", "font-size": 7.8, "font-weight": 600, fill: "var(--pv-c5)", style: "paint-order:stroke;stroke:var(--pv-card);stroke-width:3px" }, `C_Stage=${capStg.toFixed(1)} GB/s`));
      svg.appendChild(el("text", { x: W - R - 4, y: yOf(capDsk) - 2, "text-anchor": "end", "font-size": 7.8, "font-weight": 600, fill: "var(--pv-c4)", style: "paint-order:stroke;stroke:var(--pv-card);stroke-width:3px" }, `C_Disk=${capDsk.toFixed(1)} GB/s`));
    }
  }

  function renderCandidatesAndDecode() {
    const cands = TRACE.candidates || [];
    document.getElementById("candNote").textContent = `${cands.length} 个候选`;
    const cHost = document.getElementById("candTable");
    if (!cands.length) {
      cHost.innerHTML = `<div class="empty-note">无多形状搜索记录（单形状或全常驻快捷路径）</div>`;
    } else {
      const bestMs = Math.min(...cands.filter(c => c.feasible).map(c => c.total_ms), Infinity);
      cHost.innerHTML = `
        <table class="dtbl">
          <thead><tr><th>候选形状</th><th class="num">TTFT</th><th class="num">H2D 流量</th><th class="num">VRAM 峰值</th><th>结果</th></tr></thead>
          <tbody>
            ${cands.slice(0, 10).map(c => {
              const ord = c.order === "layer_by_layer" ? `lbl(${c.sub_rows})` : "pbp";
              const win = c.feasible && Math.abs(c.total_ms - bestMs) < 1e-4;
              return `<tr>
                <td class="mono">${win ? "<strong>" : ""}pass=${c.pass_rows} ${ord} d=${c.pull_ahead}${win ? "</strong>" : ""}</td>
                <td class="num">${c.feasible ? (win ? "<strong>" + fmtMs(c.total_ms) + "</strong>" : fmtMs(c.total_ms)) : "—"}</td>
                <td class="num">${c.feasible ? fmtBytes(c.h2d_total_bytes) : "—"}</td>
                <td class="num">${c.held_vram_bytes ? fmtBytes(c.held_vram_bytes) : "—"}</td>
                <td>${win ? `<span class="tag vram">★ 胜出</span>` : c.feasible ? `<span class="tag pin">+${fmtMs(c.total_ms - bestMs)}</span>` : `<span class="tag bad">${esc(c.fail_kind || "不可行")}</span>`}</td>
              </tr>`;
            }).join("")}
          </tbody>
        </table>`;
    }

    const pr = dec.plain_round || {};
    document.getElementById("decNote").textContent = `post_ctx=${dec.post_ctx || 0} · ${dec.kv_indexed ? "KV Indexed" : "KV Exact"}`;
    const dHost = document.getElementById("decSummary");
    dHost.innerHTML = `
      <div class="roofline-grid" style="grid-template-columns:repeat(2,minmax(0,1fr))">
        <div class="rl-box"><div class="rl-k">Plain 单轮耗时</div><div class="rl-v">${pr.ok ? fmtMs(pr.ms) : "—"}</div></div>
        <div class="rl-box"><div class="rl-k">Plain 估算速率</div><div class="rl-v" style="color:var(--pv-ok)">${pr.ok ? pr.tok_per_s.toFixed(1) + " tok/s" : "—"}</div></div>
        <div class="rl-box"><div class="rl-k">冷专家/主机读开销</div><div class="rl-v">${pr.ok ? fmtMs(pr.cold_ms) : "—"}</div></div>
        <div class="rl-box"><div class="rl-k">${dec.decode_tokens || 0} tok + Prefill E2E</div><div class="rl-v">${fmtMs(dec.projected_e2e_ms)}</div></div>
      </div>
      ${(dec.drafter_rounds || []).length ? `
        <div class="tbl-wrap" style="margin-top:6px"><table class="dtbl">
          <thead><tr><th>Drafter</th><th class="num">验证行数</th><th class="num">单轮耗时</th><th class="num">冷专家</th></tr></thead>
          <tbody>${dec.drafter_rounds.map(dr => `<tr><td class="mono"><strong>${esc(dr.name)}</strong></td><td class="num">${dr.verify_rows}</td><td class="num">${fmtMs(dr.round_ms)}</td><td class="num">${fmtMs(dr.cold_ms)}</td></tr>`).join("")}</tbody>
        </table></div>` : ""}
    `;
  }

  function highlightLayer(layerIdx) {
    document.querySelectorAll("#view-profile .op-rect").forEach(n => {
      const l = parseInt(n.getAttribute("data-layer"), 10);
      if (l === layerIdx) { n.classList.add("hi"); n.classList.remove("dim"); }
      else { n.classList.add("dim"); n.classList.remove("hi"); }
    });
  }
  function clearHighlight() {
    document.querySelectorAll("#view-profile .op-rect").forEach(n => n.classList.remove("dim", "hi"));
    updateInspector(null);
  }
  function updateInspector(info) {
    const box = document.getElementById("inspector");
    if (!info) {
      box.innerHTML = `<span>悬停或点击任意时间线 / VRAM / Host RAM 块查看公式拆解，支持一键跳转回<strong>① 模型树</strong>查看对应层的精确输入/输出。</span>`;
      return;
    }
    const dur = (info.t1 || 0) - (info.t0 || 0);
    const bCls = info.kind === "STALL" ? "stall" : info.kind === "Return" ? "bg" : "crit";
    const matchNode = (info.physical_layer ?? -1) >= 0 ? flatNodes.find(x => x.physical_layer === info.physical_layer) : null;
    box.innerHTML = `
      <span><span class="badge ${bCls}">${esc(info.kind)}</span> <strong>${esc(info.label)}</strong> [${fmtMs(info.t0)} → ${fmtMs(info.t1)}, Δ=${fmtMs(dur)}]${info.bytes ? " · <strong>" + fmtBytes(info.bytes) + "</strong>" : ""} · ${esc(info.note || "")}</span>
      ${matchNode ? `<button class="jump-btn" id="btnBackTree">← 模型树查看 ${esc(matchNode.name)}</button>` : ""}
    `;
    const btn = document.getElementById("btnBackTree");
    if (btn && matchNode) {
      btn.addEventListener("click", () => { selectNode(matchNode.uid); switchPage("tree"); });
    }
  }

  function switchPage(page, focusLayer = null) {
    document.querySelectorAll(".ptab").forEach(b => b.classList.toggle("active", b.dataset.page === page));
    document.getElementById("view-tree").classList.toggle("active", page === "tree");
    document.getElementById("view-profile").classList.toggle("active", page === "profile");
    if (page === "profile") renderProfile(focusLayer);
  }

  document.getElementById("pageTabs").addEventListener("click", (e) => {
    const b = e.target.closest(".ptab");
    if (b) switchPage(b.dataset.page);
  });
  document.getElementById("chkDeps").addEventListener("change", (e) => {
    showDeps = e.target.checked;
    renderProfile();
  });

  renderFootprint();
  if (selectedUid) selectNode(selectedUid);
  else { renderDag(); renderTree(); renderDetail(); }
  const initTab = (window.location.hash === "#profile") ? "profile" : "__DEFAULT_TAB__";
  if (initTab === "profile") switchPage("profile");
})();
</script>
</body>
</html>
"""


def validate_trace(trace: Any) -> dict[str, Any]:
    if not isinstance(trace, dict):
        raise ValueError("dry-run trace must be a JSON object")
    ver = trace.get("schema_version")
    if ver != 1:
        raise ValueError(f"unsupported dry-run schema_version: {ver!r} (expected 1)")
    for key in ("model", "workload", "hardware", "summary", "model_tree"):
        if key not in trace:
            raise ValueError(f"dry-run trace missing required key '{key}'")
    return trace


def render_html(trace: dict[str, Any], title: str | None = None, default_tab: str = "tree") -> str:
    """Render a validated `flyx dry-run` JSON dict into a single self-contained HTML string."""
    validate_trace(trace)
    if default_tab not in ("tree", "profile"):
        raise ValueError(f"unsupported default_tab: {default_tab!r} (expected 'tree' or 'profile')")
    model_name = str(trace.get("model", {}).get("name", "model"))
    page_title = title or f"flyx plan_viz — {model_name}"
    # Prevent closing </script> sequences inside embedded JSON.
    safe_json = json.dumps(trace, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = _HTML_TEMPLATE.replace("__PAGE_TITLE__", html_mod.escape(page_title, quote=True))
    out = out.replace("__DEFAULT_TAB__", default_tab)
    return out.replace("__TRACE_JSON__", safe_json)


def find_flyx_binary(explicit: str | None = None) -> str:
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(f"flyx binary not found: {explicit}")
        return explicit
    found = shutil.which("flyx")
    if found:
        return found
    home = Path.home()
    ext = ".exe" if os.name == "nt" else ""
    for candidate in (
        home / "flyx-build" / "bin" / f"flyx{ext}",
        home / "flyx-build-cpu" / "bin" / f"flyx{ext}",
        Path(__file__).resolve().parent.parent / "build" / "bin" / f"flyx{ext}",
    ):
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError("could not locate 'flyx' executable; pass --flyx PATH or supply a .json trace")


def run_dry_run(flyx_bin: str, model_path: str, passthrough: list[str]) -> dict[str, Any]:
    cmd = [flyx_bin, "dry-run", model_path, *passthrough]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"flyx dry-run failed (exit {proc.returncode}): {detail}")
    return validate_trace(json.loads(proc.stdout))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="plan_viz.py",
        description="Render an interactive ModelTree + Space-Time Profiler HTML report from a flyx dry-run.",
    )
    p.add_argument("input", help="A flyx dry-run .json trace, or a local .gguf / .flyx model file.")
    p.add_argument("-o", "--out", default="plan_viz.html", help="Output HTML file path (default: plan_viz.html).")
    p.add_argument("--title", default=None, help="Optional HTML document title.")
    p.add_argument("--tab", choices=("tree", "profile"), default="tree", help="Initial active tab (default: tree).")
    p.add_argument("--from-json", action="store_true", help="Force reading INPUT as a dry-run JSON file.")
    p.add_argument("--flyx", default=None, help="Path to the flyx CLI binary (for model inputs).")
    p.add_argument("--save-json", default=None, help="Also save the intermediate dry-run JSON trace to FILE.")
    # Dry-run workload & hardware passthrough flags (used when INPUT is a model file).
    p.add_argument("--kv-pos", type=int, default=None, help="Existing KV positions before prefill.")
    p.add_argument("--prefill", type=int, default=None, help="Prompt rows to prefill (0 = decode-only).")
    p.add_argument("--decode", type=int, default=None, help="Decode tokens to project after prefill.")
    p.add_argument("--ctx", type=int, default=None, help="Session max context capacity.")
    p.add_argument("--kv", type=int, choices=(8, 16), default=None, help="KV precision (8 or 16).")
    p.add_argument("--drafter", default=None, help="Drafter mode (auto, none, mtp, ...).")
    p.add_argument("--drafter-file", dest="drafter_files", action="append", default=[], help="Companion drafter file (repeatable).")
    p.add_argument("--shard", "--ple-file", dest="shards", action="append", default=[], help="Extra shard or PLE file.")
    p.add_argument("--vram", type=float, default=None, help="Device VRAM budget in GiB.")
    p.add_argument("--pinned", type=float, default=None, help="Pinned host RAM budget in GiB.")
    p.add_argument("--ram", type=float, default=None, help="Total private host RAM budget in GiB.")
    p.add_argument("--pcie-h2d", type=float, default=None, help="PCIe H2D bandwidth in GB/s.")
    p.add_argument("--pcie-d2h", type=float, default=None, help="PCIe D2H bandwidth in GB/s.")
    p.add_argument("--stage-bw", type=float, default=None, help="CPU staging bandwidth in GB/s.")
    p.add_argument("--ddr-bw", type=float, default=None, help="Explicit Host DDR cap in GB/s.")
    p.add_argument("--disk-bw", type=float, default=None, help="Disk read bandwidth in GB/s.")
    p.add_argument("--hbm-bw", type=float, default=None, help="GPU HBM bandwidth in GB/s.")
    p.add_argument("--compute-tflops", type=float, default=None, help="GPU peak GEMM compute in TFLOP/s.")
    p.add_argument("--hw-profile", default=None, help="Path to hw_profile_v3_*.txt cache file.")
    p.add_argument("--max-sub-rows", type=int, default=None, help="Max prefill sub-batch / pass rows.")
    p.add_argument("--expert-group", type=int, default=None, help="Experts per residency group.")
    p.add_argument("--single-copy", action="store_true", help="Model single-copy VRAM-resident experts.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    inp = Path(args.input)
    is_json = args.from_json or inp.suffix.lower() == ".json"

    try:
        if is_json:
            trace = validate_trace(json.loads(inp.read_text(encoding="utf-8")))
        else:
            flyx_bin = find_flyx_binary(args.flyx)
            pass_args: list[str] = []
            scalar_map = [
                ("--kv-pos", args.kv_pos),
                ("--prefill", args.prefill),
                ("--decode", args.decode),
                ("--ctx", args.ctx),
                ("--kv", args.kv),
                ("--drafter", args.drafter),
                ("--vram", args.vram),
                ("--pinned", args.pinned),
                ("--ram", args.ram),
                ("--pcie-h2d", args.pcie_h2d),
                ("--pcie-d2h", args.pcie_d2h),
                ("--stage-bw", args.stage_bw),
                ("--ddr-bw", args.ddr_bw),
                ("--disk-bw", args.disk_bw),
                ("--hbm-bw", args.hbm_bw),
                ("--compute-tflops", args.compute_tflops),
                ("--hw-profile", args.hw_profile),
                ("--max-sub-rows", args.max_sub_rows),
                ("--expert-group", args.expert_group),
            ]
            for flag, val in scalar_map:
                if val is not None:
                    pass_args += [flag, str(val)]
            for df in args.drafter_files:
                pass_args += ["--drafter-file", df]
            for sh in args.shards:
                pass_args += ["--shard", sh]
            if args.single_copy:
                pass_args.append("--single-copy")
            trace = run_dry_run(flyx_bin, str(inp), pass_args)
            if args.save_json:
                save_path = Path(args.save_json)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        rendered = render_html(trace, title=args.title, default_tab=args.tab)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"wrote {out_path} ({len(rendered):,} bytes)")
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
