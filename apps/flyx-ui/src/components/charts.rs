// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Reusable CPUI `Canvas` visualizations: sparklines, multi-series time charts
//! with axes and hover inspection, stacked VRAM/RAM memory bars, utilization
//! meters, and the vector FLYX brand lockup.

use crate::format::{MeterLevel, clock_hms, fmt_num, meter_level, nice_top};
use crate::telemetry::MemorySplit;
use crate::theme::FlyxPalette;
use cpui::{
    Color, ColorStop, FillRule, Font, GradientShape, LineCap, LineJoin, Path, Rect, Response,
    Sizing, StrokeStyle, Ui,
};

/// Draws the 5-pill FLYX brand mark + `FLYX` wordmark on a compact canvas.
pub fn render_brand_lockup(ui: &mut Ui<'_>, palette: FlyxPalette, height: f32) -> Response {
    let width = height * 3.8;
    ui.canvas(width, height).paint(move |p| {
        let (w, h) = p.size();
        if w <= 1.0 || h <= 1.0 {
            return;
        }
        let pill_w = (h * 0.14).max(2.0);
        let pill_gap = (h * 0.08).max(1.5);
        let heights = [0.42f32, 0.58, 0.72, 0.86, 1.0];
        let mut x = 0.0f32;
        for (i, &frac) in heights.iter().enumerate() {
            let ph = (h * frac * 0.82).max(4.0);
            let py = (h - ph) * 0.5;
            p.rounded(
                Rect::new(x, py, pill_w, ph),
                pill_w * 0.5,
                palette.brand_pills[i],
            );
            x += pill_w + pill_gap;
        }
        let text_x = x + h * 0.18;
        let font = Font::ui(h * 0.72).bold();
        let fly_w = p.measure(font, "FLY");
        let text_y = (h - h * 0.72) * 0.5 - 1.0;
        p.text(font, (text_x, text_y), "FLY", palette.brand_fly);
        p.text(font, (text_x + fly_w, text_y), "X", palette.brand_x);
    })
}

/// Compact sparkline (`Sidebar` 60 s and collapsed `Rail` 30 s output/s).
pub fn render_sparkline(
    ui: &mut Ui<'_>,
    values: &[u32],
    width: Sizing,
    height: f32,
    line_color: Color,
    fill_color: Color,
) -> Response {
    let data: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    ui.canvas(width, height).pointer_events_none().paint(move |p| {
        let (w, h) = p.size();
        if w <= 2.0 || h <= 2.0 || data.is_empty() {
            return;
        }
        let max_v = data.iter().copied().fold(1.0f32, f32::max);
        let n = data.len();
        let pad_y = 2.0f32;
        let plot_h = (h - pad_y * 2.0).max(1.0);
        let step_x = if n > 1 { w / (n - 1) as f32 } else { 0.0 };

        let mut stroke_path = Path::new();
        let mut fill_path = Path::new();
        for (i, &v) in data.iter().enumerate() {
            let x = if n > 1 { i as f32 * step_x } else { w * 0.5 };
            let y = pad_y + plot_h * (1.0 - (v / max_v).clamp(0.0, 1.0));
            if i == 0 {
                stroke_path.move_to(x, y);
                fill_path.move_to(x, h);
                fill_path.line_to(x, y);
            } else {
                stroke_path.line_to(x, y);
                fill_path.line_to(x, y);
            }
        }
        if n > 1 {
            fill_path.line_to(w, h);
            fill_path.close();
            p.fill_path(&fill_path, FillRule::NonZero, fill_color);
            p.stroke_path(
                &stroke_path,
                StrokeStyle::new(1.5).cap(LineCap::Round).join(LineJoin::Round),
                line_color,
            );
        } else {
            let y = pad_y + plot_h * (1.0 - (data[0] / max_v).clamp(0.0, 1.0));
            p.rounded(Rect::new(w * 0.5 - 2.0, y - 2.0, 4.0, 4.0), 2.0, line_color);
        }
    })
}

/// One data series for [`render_time_chart`].
#[derive(Debug, Clone)]
pub struct ChartSeries {
    pub label: String,
    pub unit: String,
    pub color: Color,
    pub fill: Option<Color>,
    pub dashed: bool,
    pub secondary_axis: bool,
    pub min_top: f64,
    pub fixed_top: Option<f64>,
    /// Ordered `(unix_secs, value)` samples.
    pub points: Vec<(f64, f64)>,
}

/// Configuration for [`render_time_chart`].
#[derive(Debug, Clone)]
pub struct TimeChartConfig {
    pub span_secs: f64,
    pub now_secs: f64,
    pub height: f32,
    pub gap_break_secs: f64,
    pub left_unit: String,
    pub right_unit: String,
    pub span_label: String,
}

impl TimeChartConfig {
    pub fn last_two_minutes(now_secs: f64, height: f32) -> Self {
        Self {
            span_secs: 120.0,
            now_secs,
            height,
            gap_break_secs: 1.5,
            left_unit: String::new(),
            right_unit: String::new(),
            span_label: "-2 min".to_owned(),
        }
    }
}

/// Multi-series area/line chart with optional dual Y-axis, dashed horizontal grid,
/// gap-aware polylines, and pointer hover inspection.
pub fn render_time_chart(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    cfg: &TimeChartConfig,
    series: &[ChartSeries],
    hover_t: &mut Option<f64>,
) -> Response {
    let has_right = series.iter().any(|s| s.secondary_axis);
    let left_top = compute_axis_top(series.iter().filter(|s| !s.secondary_axis));
    let right_top = if has_right {
        compute_axis_top(series.iter().filter(|s| s.secondary_axis))
    } else {
        1.0
    };

    let t_end = cfg.now_secs;
    let t_start = t_end - cfg.span_secs.max(1.0);
    let gap_break = cfg.gap_break_secs;
    let left_unit = cfg.left_unit.clone();
    let right_unit = cfg.right_unit.clone();
    let span_label = cfg.span_label.clone();
    let series_owned = series.to_vec();
    let cur_hover = *hover_t;

    let pointer = ui.input().pointer;
    let resp = ui
        .canvas(Sizing::FILL, cfg.height)
        .track_pointer()
        .paint(move |p| {
            let (w, h) = p.size();
            if w <= 24.0 || h <= 24.0 {
                return;
            }
            let pad_l = 40.0f32;
            let pad_r = if has_right { 40.0f32 } else { 8.0f32 };
            let pad_t = 10.0f32;
            let pad_b = 20.0f32;
            let plot_w = (w - pad_l - pad_r).max(1.0);
            let plot_h = (h - pad_t - pad_b).max(1.0);
            let axis_font = Font::mono(10.5).tabular_nums();

            // 4 dashed horizontal gridlines + solid baseline
            let dashes = [2.0f32, 3.0];
            for step in 0..=4 {
                let frac = step as f32 / 4.0;
                let y = pad_t + plot_h * frac;
                let mut gp = Path::new();
                gp.move_to(pad_l, y).line_to(pad_l + plot_w, y);
                if step == 4 {
                    p.stroke_path(&gp, StrokeStyle::new(1.0), palette.border);
                } else {
                    p.stroke_path(
                        &gp,
                        StrokeStyle::new(1.0).dash(&dashes, 0.0),
                        palette.border,
                    );
                }

                let left_val = left_top * (1.0 - frac as f64);
                let l_txt = format_axis_tick(left_val, &left_unit);
                let lw = p.measure(axis_font, &l_txt);
                p.text(
                    axis_font,
                    ((pad_l - lw - 6.0).max(0.0), y - 6.0),
                    &l_txt,
                    palette.faint,
                );

                if has_right {
                    let right_val = right_top * (1.0 - frac as f64);
                    let r_txt = format_axis_tick(right_val, &right_unit);
                    p.text(axis_font, (pad_l + plot_w + 6.0, y - 6.0), &r_txt, palette.faint);
                }
            }

            // Bottom time axis labels
            let bottom_y = pad_t + plot_h + 4.0;
            p.text(axis_font, (pad_l, bottom_y), &span_label, palette.faint);
            let now_w = p.measure(axis_font, "now");
            p.text(
                axis_font,
                (pad_l + plot_w - now_w, bottom_y),
                "now",
                palette.faint,
            );

            // Plot series
            let x_of = |t: f64| -> f32 {
                let f = ((t - t_start) / (t_end - t_start)).clamp(0.0, 1.0) as f32;
                pad_l + f * plot_w
            };
            let y_of = |v: f64, top: f64| -> f32 {
                let f = (v / top.max(1e-9)).clamp(0.0, 1.0) as f32;
                pad_t + plot_h * (1.0 - f)
            };

            for s in &series_owned {
                let top = if s.secondary_axis { right_top } else { left_top };
                let visible: Vec<(f64, f64)> = s
                    .points
                    .iter()
                    .copied()
                    .filter(|(t, v)| *t >= t_start && *t <= t_end && v.is_finite())
                    .collect();
                if visible.is_empty() {
                    continue;
                }

                // Split into continuous runs separated by gaps > gap_break
                let mut run_start = 0usize;
                while run_start < visible.len() {
                    let mut run_end = run_start + 1;
                    while run_end < visible.len()
                        && (visible[run_end].0 - visible[run_end - 1].0) <= gap_break
                    {
                        run_end += 1;
                    }
                    let run = &visible[run_start..run_end];
                    if run.len() == 1 {
                        let cx = x_of(run[0].0);
                        let cy = y_of(run[0].1, top);
                        p.rounded(Rect::new(cx - 2.25, cy - 2.25, 4.5, 4.5), 2.25, s.color);
                    } else {
                        let mut line_p = Path::new();
                        let mut fill_p = Path::new();
                        let base_y = pad_t + plot_h;
                        for (idx, &(t, v)) in run.iter().enumerate() {
                            let x = x_of(t);
                            let y = y_of(v, top);
                            if idx == 0 {
                                line_p.move_to(x, y);
                                fill_p.move_to(x, base_y);
                                fill_p.line_to(x, y);
                            } else {
                                line_p.line_to(x, y);
                                fill_p.line_to(x, y);
                            }
                        }
                        if let Some(fill_c) = s.fill
                            && let Some(last) = run.last()
                        {
                            let last_x = x_of(last.0);
                            fill_p.line_to(last_x, base_y);
                            fill_p.close();
                            p.fill_path(&fill_p, FillRule::NonZero, fill_c);
                        }
                        let dash_arr = [4.0f32, 3.0];
                        let style = if s.dashed {
                            StrokeStyle::new(1.5)
                                .join(LineJoin::Round)
                                .dash(&dash_arr, 0.0)
                        } else {
                            StrokeStyle::new(1.75)
                                .cap(LineCap::Round)
                                .join(LineJoin::Round)
                        };
                        p.stroke_path(&line_p, style, s.color);
                    }
                    run_start = run_end;
                }
            }

            // Hover vertical hairline & ringed dots
            if let Some(ht) = cur_hover
                && ht >= t_start
                && ht <= t_end
            {
                let hx = x_of(ht);
                p.line((hx, pad_t), (hx, pad_t + plot_h), 1.0, palette.faint);
                for s in &series_owned {
                    let top = if s.secondary_axis { right_top } else { left_top };
                    if let Some((nt, nv)) = nearest_point(&s.points, ht, 3.0) {
                        let nx = x_of(nt);
                        let ny = y_of(nv, top);
                        p.rounded(
                            Rect::new(nx - 3.5, ny - 3.5, 7.0, 7.0),
                            3.5,
                            palette.surface,
                        );
                        p.rounded(Rect::new(nx - 2.5, ny - 2.5, 5.0, 5.0), 2.5, s.color);
                    }
                }
            }
        });

    // Update hover timestamp and dynamic tooltip when hovered
    let rect = resp.rect();
    if resp.hovered() && rect.w > 48.0
        && let Some((px, _)) = pointer
    {
        let pad_l = 40.0f32;
        let pad_r = if has_right { 40.0f32 } else { 8.0f32 };
        let plot_w = (rect.w - pad_l - pad_r).max(1.0);
        let rel = ((px - rect.x - pad_l) / plot_w).clamp(0.0, 1.0) as f64;
        let target_t = t_start + rel * (t_end - t_start);
        *hover_t = Some(target_t);

        let mut tip_parts = vec![clock_hms(target_t)];
        for s in series {
            if let Some((_, val)) = nearest_point(&s.points, target_t, 3.0) {
                let num = fmt_num(Some(val), if val >= 100.0 { 0 } else { 1 });
                if s.unit.is_empty() {
                    tip_parts.push(format!("{} {}", s.label, num));
                } else {
                    tip_parts.push(format!("{} {} {}", s.label, num, s.unit));
                }
            }
        }
        ui.tooltip(&resp, tip_parts.join("  ·  "));
    } else if !resp.hovered() {
        *hover_t = None;
    }

    resp
}

/// Compact tile spark-area chart matching `SystemStrip` (`charts.js::drawTile`).
#[allow(clippy::too_many_arguments)]
pub fn render_system_tile_chart(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    primary: &[(f64, f64)],
    own: Option<&[(f64, f64)]>,
    secondary_dashed: Option<&[(f64, f64)]>,
    top: f64,
    t_start: f64,
    t_end: f64,
    height: f32,
    hover_t: Option<f64>,
) -> Response {
    let primary_vec = primary.to_vec();
    let own_vec = own.map(|s| s.to_vec());
    let sec_vec = secondary_dashed.map(|s| s.to_vec());
    let safe_top = top.max(1e-6);

    ui.canvas(Sizing::FILL, height)
        .track_pointer()
        .paint(move |p| {
            let (w, h) = p.size();
            if w <= 2.0 || h <= 2.0 {
                return;
            }
            let span = (t_end - t_start).max(1.0);
            let x_of = |t: f64| -> f32 { (((t - t_start) / span).clamp(0.0, 1.0) as f32) * w };
            let y_of = |v: f64| -> f32 {
                let frac = (v / safe_top).clamp(0.0, 1.0) as f32;
                (h - 1.0) * (1.0 - frac) + 1.0
            };

            // Top hairline
            p.line((0.0, 0.5), (w, 0.5), 1.0, palette.chart.alpha(0.35));

            // Whole-machine gradient area + primary solid line
            draw_tile_runs(
                p,
                &primary_vec,
                t_start,
                t_end,
                h,
                &x_of,
                &y_of,
                Some(FillMode::Gradient(
                    palette.chart.alpha(0.22),
                    palette.chart.alpha(0.02),
                )),
                Some((palette.chart, 1.5, false)),
            );

            // FLYX own deeper solid fill
            if let Some(ref own_pts) = own_vec {
                draw_tile_runs(
                    p,
                    own_pts,
                    t_start,
                    t_end,
                    h,
                    &x_of,
                    &y_of,
                    Some(FillMode::Solid(palette.chart.alpha(0.30))),
                    None,
                );
            }

            // Secondary dashed line (disk write / PCIe D2H)
            if let Some(ref sec_pts) = sec_vec {
                draw_tile_runs(
                    p,
                    sec_pts,
                    t_start,
                    t_end,
                    h,
                    &x_of,
                    &y_of,
                    None,
                    Some((palette.chart.alpha(0.90), 1.25, true)),
                );
            }

            // Synchronized hover cursor
            if let Some(ht) = hover_t
                && ht >= t_start
                && ht <= t_end
            {
                let hx = x_of(ht);
                p.line((hx, 0.0), (hx, h), 1.0, palette.faint);
                if let Some((nt, nv)) = nearest_point(&primary_vec, ht, 3.0) {
                    let nx = x_of(nt);
                    let ny = y_of(nv);
                    p.rounded(
                        Rect::new(nx - 3.5, ny - 3.5, 7.0, 7.0),
                        3.5,
                        palette.surface,
                    );
                    p.rounded(
                        Rect::new(nx - 2.5, ny - 2.5, 5.0, 5.0),
                        2.5,
                        palette.chart,
                    );
                }
            }
        })
}

enum FillMode {
    Solid(Color),
    Gradient(Color, Color),
}

#[allow(clippy::too_many_arguments)]
fn draw_tile_runs(
    p: &mut cpui::Painter<'_>,
    pts: &[(f64, f64)],
    t_start: f64,
    t_end: f64,
    h: f32,
    x_of: &impl Fn(f64) -> f32,
    y_of: &impl Fn(f64) -> f32,
    fill: Option<FillMode>,
    stroke: Option<(Color, f32, bool)>,
) {
    let vis: Vec<(f64, f64)> = pts
        .iter()
        .copied()
        .filter(|(t, v)| *t >= t_start && *t <= t_end && v.is_finite())
        .collect();
    let mut i = 0;
    while i < vis.len() {
        let mut j = i + 1;
        while j < vis.len() && (vis[j].0 - vis[j - 1].0) <= 2.5 {
            j += 1;
        }
        let run = &vis[i..j];
        if run.len() == 1 {
            if let Some((col, _, _)) = stroke {
                let x = x_of(run[0].0);
                let y = y_of(run[0].1);
                p.rect(Rect::new(x, y, 1.5, (h - y).max(1.5)), col);
            }
        } else {
            let mut lp = Path::new();
            let mut fp = Path::new();
            for (k, &(t, v)) in run.iter().enumerate() {
                let x = x_of(t);
                let y = y_of(v);
                if k == 0 {
                    lp.move_to(x, y);
                    fp.move_to(x, h);
                    fp.line_to(x, y);
                } else {
                    lp.line_to(x, y);
                    fp.line_to(x, y);
                }
            }
            if let Some(ref fm) = fill
                && let Some(last) = run.last()
            {
                let lx = x_of(last.0);
                fp.line_to(lx, h);
                fp.close();
                match *fm {
                    FillMode::Solid(c) => p.fill_path(&fp, FillRule::NonZero, c),
                    FillMode::Gradient(top_c, bot_c) => {
                        let bounds = Rect::new(0.0, 0.0, p.size().0, h);
                        let stops = [ColorStop::new(top_c, 0.0), ColorStop::new(bot_c, 1.0)];
                        p.fill_path_gradient(
                            &fp,
                            FillRule::NonZero,
                            GradientShape::Linear(180.0),
                            &stops,
                            bounds,
                        );
                    }
                }
            }
            if let Some((col, width, dashed)) = stroke {
                let dash_arr = [3.0f32, 3.0];
                let style = if dashed {
                    StrokeStyle::new(width).dash(&dash_arr, 0.0)
                } else {
                    StrokeStyle::new(width).join(LineJoin::Round)
                };
                p.stroke_path(&lp, style, col);
            }
        }
        i = j;
    }
}

/// Segmented stacked bar for VRAM or RAM (`FLYX own` + `others` + free track).
pub fn render_mem_bar(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    split: MemorySplit,
    height: f32,
) -> Response {
    let total = split.total.max(1) as f32;
    let own_frac = (split.own as f32 / total).clamp(0.0, 1.0);
    let oth_frac = (split.others as f32 / total).clamp(0.0, (1.0 - own_frac).max(0.0));

    ui.canvas(Sizing::FILL, height)
        .pointer_events_none()
        .paint(move |p| {
        let (w, h) = p.size();
        if w <= 1.0 || h <= 1.0 {
            return;
        }
        let r = (h * 0.5).min(4.0);
        p.rounded(Rect::new(0.0, 0.0, w, h), r, palette.surface_2);

        let gap = if own_frac > 0.002 && oth_frac > 0.002 {
            2.0
        } else {
            0.0
        };
        let mut cursor = 0.0f32;
        if own_frac > 0.002 {
            let seg_w = (w * own_frac).max(2.0).min(w);
            p.rounded(Rect::new(cursor, 0.0, seg_w, h), r, palette.mem_own);
            cursor += seg_w + gap;
        }
        if oth_frac > 0.002 && cursor < w {
            let seg_w = (w * oth_frac).max(2.0).min(w - cursor);
            p.rounded(Rect::new(cursor, 0.0, seg_w, h), r, palette.mem_other);
        }
    })
}

/// Single-series utilization meter (`normal` / `warn > 85%` / `hot > 95%`).
pub fn render_meter(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    frac: f64,
    height: f32,
) -> Response {
    let clamped = if frac.is_finite() {
        frac.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fill_color = match meter_level(clamped) {
        MeterLevel::Normal => palette.accent,
        MeterLevel::Warn => palette.warn,
        MeterLevel::Hot => palette.bad,
    };

    ui.canvas(Sizing::FILL, height)
        .pointer_events_none()
        .paint(move |p| {
        let (w, h) = p.size();
        if w <= 1.0 || h <= 1.0 {
            return;
        }
        let r = (h * 0.5).min(4.0);
        p.rounded(Rect::new(0.0, 0.0, w, h), r, palette.surface_2);
        if clamped > 0.002 {
            let fill_w = (w * clamped as f32).max(2.0).min(w);
            p.rounded(Rect::new(0.0, 0.0, fill_w, h), r, fill_color);
        }
    })
}

fn compute_axis_top<'a>(iter: impl Iterator<Item = &'a ChartSeries>) -> f64 {
    let mut raw_max = 0.0f64;
    let mut floor = 1.0f64;
    let mut fixed: Option<f64> = None;
    for s in iter {
        if let Some(f) = s.fixed_top {
            fixed = Some(fixed.map_or(f, |cur| cur.max(f)));
        }
        floor = floor.max(s.min_top);
        for &(_, v) in &s.points {
            if v.is_finite() && v > raw_max {
                raw_max = v;
            }
        }
    }
    if let Some(f) = fixed {
        return f.max(1.0);
    }
    nice_top(raw_max * 1.08, floor)
}

fn format_axis_tick(v: f64, unit: &str) -> String {
    let base = if v >= 10_000.0 {
        format!("{:.0}k", v / 1_000.0)
    } else if v >= 100.0 || (v - v.round()).abs() < 1e-6 {
        format!("{:.0}", v)
    } else {
        format!("{:.1}", v)
    };
    if unit.is_empty() {
        base
    } else {
        format!("{base}{unit}")
    }
}

pub(crate) fn nearest_point(pts: &[(f64, f64)], target_t: f64, max_dist: f64) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64, f64)> = None;
    for &(t, v) in pts {
        let d = (t - target_t).abs();
        if d <= max_dist && best.is_none_or(|(bd, _, _)| d < bd) {
            best = Some((d, t, v));
        }
    }
    best.map(|(_, t, v)| (t, v))
}
