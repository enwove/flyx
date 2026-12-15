// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The Overview's System strip: the machine's CPU, RAM, disks, GPU link, GPU and VRAM over the last two minutes (the
// throughput chart's window), a tile each as a task manager draws them: the name and the scale's top, the figure now,
// a line of detail, and the samples to the right.  The line is the whole machine's, the deeper fill under it FLYX's
// part (CPU, RAM, VRAM), a dashed line the second direction (disk writes, the GPU's traffic to the host).  Pointing
// at a tile marks the same second in every tile.
import { html, useEffect, useRef, useState } from "../lib/html.js";
import { t } from "../lib/i18n.js";
import { fmt, clock } from "../lib/format.js";
import { drawTile } from "../lib/charts.js";

const SPAN = 120, GiB = 1073741824;
const has = (v) => v !== null && v !== undefined && isFinite(v);
const gibs = (b, d = 1) => has(b) ? fmt(b / GiB, d) : "-";
// The top of an auto scale: 1, 2 or 5 times a power of ten, above the largest sample and at least `floor`.
function niceTop(v, floor) {
  v = Math.max(v * 1.08, floor);
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const f of [1, 2, 5]) if (f * p >= v) return f * p;
  return 10 * p;
}
// Bytes a second as [figure, unit], in MB/s or GB/s (decimal, as the page writes downloads).
const rate = (b) => !has(b) ? ["-", ""] : b >= 1e9 ? [fmt(b / 1e9, b >= 1e10 ? 0 : 1), "GB/s"] : [fmt(b / 1e6, b < 1e7 ? 1 : 0), "MB/s"];
const rateText = (b) => rate(b).join(" ").trim();
// Two rates in the larger's unit: ["8.1", "0.2", "GB/s"].
function ratePair(a, b) {
  const big = Math.max(a, b) >= 1e9, f = (v) => big ? fmt(v / 1e9, 1) : fmt(v / 1e6, v < 1e7 ? 1 : 0);
  return [f(a), f(b), big ? "GB/s" : "MB/s"];
}
const cores = (s, pct) => has(pct) && s.cpus > 0 ? t(fmt(pct * s.cpus / 100, 1) + " cores") : "-";

// Each tile: its samples' keys (the line, FLYX's part, the dashed second line), the top of its scale (a whole, or the
// window's largest sample rounded up, at least `floor`), and what it and the tooltip say of a sample.  `device`: a
// tile of the GPU's, shown while the server has figures of one.
const TILES = [
  { id: "cpu", name: "CPU", key: "cpu", own: "cpuOwn", top: () => 100, topText: () => "100%",
    value: (s) => [fmt(s.cpu, 0), has(s.cpu) ? "%" : ""],
    sub: (s) => [true, "FLYX " + (has(s.cpuOwn) && s.cpus > 0 ? fmt(s.cpuOwn * s.cpus / 100, 1) + " / " + t(fmt(s.cpus) + " cores") : "-")],
    tip: (s) => fmt(s.cpu, 0) + "% · FLYX " + fmt(s.cpuOwn, 0) + "% (" + cores(s, s.cpuOwn) + ")" },
  { id: "ram", name: "RAM", key: "ram", own: "ramOwn", top: (s) => s.ramTotal, topText: (s) => gibs(s.ramTotal) + " GiB",
    value: (s) => [gibs(s.ram), has(s.ram) ? "GiB" : ""],
    sub: (s) => [true, "FLYX " + gibs(s.ramOwn) + " GiB" + (has(s.ram) && s.ramTotal ? " · " + fmt(s.ram / s.ramTotal * 100) + "%" : "")],
    tip: (s) => gibs(s.ram) + " GiB · FLYX " + gibs(s.ramOwn) + " · " + t("others") + " " + gibs(s.ram - s.ramOwn) },
  { id: "disk", name: "Disk", key: "diskR", second: "diskW", floor: 1e6,
    value: (s) => rate(has(s.diskR) ? s.diskR + s.diskW : null),
    sub: (s) => {
      if (!has(s.diskR)) return [false, ""];
      const [r, w, u] = ratePair(s.diskR, s.diskW);
      return [false, t("read") + " " + r + " · " + t("write") + " " + w + " " + u];
    },
    tip: (s) => t("read") + " " + rateText(s.diskR) + " · " + t("write") + " " + rateText(s.diskW) },
  { id: "pcie", name: "PCIe", device: true, key: "h2d", second: "d2h", floor: 1e8,
    extra: (d) => d && d.pcie_gen ? "gen " + d.pcie_gen + " x" + d.pcie_width : "",
    value: (s) => rate(has(s.h2d) ? s.h2d + s.d2h : null),
    sub: (s) => {
      if (!has(s.h2d)) return [false, ""];
      const [a, b, u] = ratePair(s.h2d, s.d2h);
      return [false, "H2D " + a + " · D2H " + b + " " + u];
    },
    tip: (s) => "H2D " + rateText(s.h2d) + " · D2H " + rateText(s.d2h) },
  { id: "gpu", name: "GPU", device: true, key: "gpu", top: () => 100, topText: () => "100%",
    value: (s) => [fmt(s.gpu, 0), has(s.gpu) ? "%" : ""],
    sub: (s) => [false, (has(s.temp) ? fmt(s.temp) + " °C · " : "") + fmt(s.power) + (has(s.powerLimit) ? " / " + fmt(s.powerLimit) : "") + " W"],
    tip: (s) => fmt(s.gpu, 0) + "% · " + fmt(s.power) + " W" + (has(s.clock) ? " · " + fmt(s.clock) + " MHz" : "") },
  { id: "vram", name: "VRAM", device: true, key: "vram", own: "vramOwn", top: (s) => s.vramTotal,
    topText: (s) => gibs(s.vramTotal) + " GiB",
    value: (s) => [gibs(s.vram), has(s.vram) ? "GiB" : ""],
    sub: (s) => [true, "FLYX " + gibs(s.vramOwn) + " · " + t("others") + " " + gibs(s.vram - s.vramOwn)],
    tip: (s) => gibs(s.vram, 2) + " GiB · FLYX " + gibs(s.vramOwn, 2) + " · " + t("free") + " " + gibs(s.vramTotal - s.vram, 2) },
];

// The top of a tile's scale and how its head writes it.
function scaleOf(T, samples, last) {
  if (T.top) {
    const top = T.top(last);
    return has(top) && top > 0 ? { top, text: T.topText(last) } : { top: 1, text: "" };
  }
  const now = last.t || 0;
  let m = 0;
  for (const s of samples)
    if (now - s.t <= SPAN) m = Math.max(m, s[T.key] || 0, T.second ? s[T.second] || 0 : 0);
  const top = niceTop(m, T.floor);
  return { top, text: top >= 1e9 ? fmt(top / 1e9) + " GB/s" : fmt(top / 1e6, top < 1e6 ? 1 : 0) + " MB/s" };
}

export function SystemStrip({ samples, device }) {
  const [hover, setHover] = useState(null);  // {t, id, x, y, w}: the second pointed at, in which tile, where
  const canvases = useRef({}), geo = useRef({}), pane = useRef(null);
  const last = samples[samples.length - 1] || {};
  const tiles = TILES.filter((T) => !T.device || device);
  const scales = Object.fromEntries(tiles.map((T) => [T.id, scaleOf(T, samples, last)]));
  useEffect(() => {
    for (const T of tiles) {
      const c = canvases.current[T.id];
      if (c) geo.current[T.id] = drawTile(c, samples, { key: T.key, own: T.own, second: T.second, top: scales[T.id].top,
                                                       span: SPAN, hover: hover ? hover.t : null });
    }
  });
  const move = (T, e) => {
    const c = canvases.current[T.id], g = geo.current[T.id];
    if (!c || !g || !pane.current) return;
    const r = c.getBoundingClientRect(), fx = (e.clientX - r.left) / r.width;
    let best = null;
    if (fx >= 0) {
      const at = g.now - (1 - fx) * g.span;
      for (const s of samples)
        if (g.now - s.t <= g.span && (!best || Math.abs(s.t - at) < Math.abs(best.t - at))) best = s;
      if (best && Math.abs(best.t - at) > 3) best = null;
    }
    const p = pane.current.getBoundingClientRect();
    setHover(best ? { t: best.t, id: T.id, x: e.clientX - p.left, y: e.clientY - p.top, w: p.width } : null);
  };
  const tipTile = hover && tiles.find((T) => T.id === hover.id), tipAt = tipTile && samples.find((s) => s.t === hover.t);
  const tipStyle = tipAt ? { display: "block", top: Math.max(4, hover.y - 34) + "px",
                             ...(hover.x > hover.w / 2 ? { right: hover.w - hover.x + 12 + "px" } : { left: hover.x + 12 + "px" }) } : {};
  return html`
    <div class="pane sys" id="ov-system" ref=${pane}>
      <div class="pane-h"><h2>${t("System")}</h2>
        <span class="legend"><span class="lg-own">${t("FLYX's part")}</span><span>${t("whole machine")}</span>
          <span class="lg-dash">${t("write · D2H")}</span></span>
        <span class="aside">${t("last 2 minutes")}</span></div>
      <div class="sysgrid" style=${"--n: " + tiles.length}>
        ${tiles.map((T) => {
          const [v, unit] = T.value(last), [swatch, sub] = T.sub(last);
          return html`
          <div class="st" id=${"st-" + T.id} onMouseMove=${(e) => move(T, e)} onMouseLeave=${() => setHover(null)}>
            <div class="st-h"><span class="name">${t(T.name)}</span><span class="extra">${T.extra ? T.extra(device) : ""}</span>
              <span class="max">${scales[T.id].text}</span></div>
            <div class="st-v"><b>${v}</b><small>${unit}</small></div>
            <canvas ref=${(c) => { canvases.current[T.id] = c; }} role="img"
                    aria-label=${t(T.name) + ", " + t("last 2 minutes")}></canvas>
            <div class="st-sub">${swatch ? html`<i></i>` : ""}${sub}</div>
          </div>`;
        })}
      </div>
      <div class="tip" style=${tipStyle}>${tipAt ? clock(tipAt.t) + "  " + t(tipTile.name) + " " + tipTile.tip(tipAt) : ""}</div>
    </div>`;
}
