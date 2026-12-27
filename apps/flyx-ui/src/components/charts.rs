// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Reusable CPUI `Canvas` visualizations: sparklines, multi-series time charts
//! with axes and hover inspection, stacked VRAM/RAM memory bars and utilization
//! meters.

use crate::components::kit::dot;
use crate::format::{MeterLevel, clock_hms, fmt_num, meter_level, nice_top};
use crate::telemetry::MemorySplit;
use crate::theme::FlyxPalette;
use cpui::{
    BoxShadow, Color, ColorStop, FillRule, Font, GradientShape, LineCap, LineJoin, Path, Place,
    Rect, Response, Sizing, StrokeStyle, Ui,
};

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

/// One measure over time in [`render_time_chart`], on an axis of its own.
#[derive(Debug, Clone)]
pub struct ChartSeries {
    pub label: String,
    pub unit: &'static str,
    pub color: Color,
    pub min_top: f64,
    pub fixed_top: Option<f64>,
    /// Ordered `(unix_secs, value)` samples.
    pub points: Vec<(f64, f64)>,
}

/// What time a [`render_time_chart`] shows, and the words at the two ends of its axis.
#[derive(Debug, Clone)]
pub struct TimeChartConfig {
    pub span_secs: f64,
    pub now_secs: f64,
    pub start_label: String,
    pub now_label: String,
}

/// A box of a canvas that time runs across, from `t0` to `t1`, and values rise in, to `top`.
#[derive(Clone, Copy)]
struct Plot {
    area: Rect,
    t0: f64,
    t1: f64,
    top: f64,
    /// Samples further apart than this many seconds are not joined.
    gap: f64,
}

impl Plot {
    fn x(&self, t: f64) -> f32 {
        let share = ((t - self.t0) / (self.t1 - self.t0).max(1.0)).clamp(0.0, 1.0);
        self.area.x + share as f32 * self.area.w
    }

    fn y(&self, v: f64) -> f32 {
        let share = (v / self.top.max(1e-9)).clamp(0.0, 1.0);
        self.area.y + self.area.h * (1.0 - share as f32)
    }

    /// Draws `points` as a line, `(color, width, dashed)`, over an area that fades from the
    /// first color of `fill` at the top to the second at the bottom.
    fn draw(
        &self,
        p: &mut cpui::Painter<'_>,
        points: &[(f64, f64)],
        fill: Option<(Color, Color)>,
        line: Option<(Color, f32, bool)>,
    ) {
        let shown: Vec<(f64, f64)> = points
            .iter()
            .copied()
            .filter(|(t, v)| (self.t0..=self.t1).contains(t) && v.is_finite())
            .collect();
        let bottom = self.area.y + self.area.h;
        for run in shown.chunk_by(|a, b| b.0 - a.0 <= self.gap) {
            if let [(t, v)] = *run {
                if let Some((color, ..)) = line {
                    p.rounded(Rect::new(self.x(t) - 1.5, self.y(v) - 1.5, 3.0, 3.0), 1.5, color);
                }
                continue;
            }
            let (mut edge, mut under) = (Path::new(), Path::new());
            for (i, &(t, v)) in run.iter().enumerate() {
                let (x, y) = (self.x(t), self.y(v));
                if i == 0 {
                    edge.move_to(x, y);
                    under.move_to(x, bottom).line_to(x, y);
                } else {
                    edge.line_to(x, y);
                    under.line_to(x, y);
                }
            }
            if let Some((from, to)) = fill {
                under.line_to(self.x(run[run.len() - 1].0), bottom).close();
                let stops = [ColorStop::new(from, 0.0), ColorStop::new(to, 1.0)];
                let shape = GradientShape::Linear(180.0);
                p.fill_path_gradient(&under, FillRule::NonZero, shape, &stops, self.area);
            }
            if let Some((color, width, dashed)) = line {
                let dashes = [3.0f32, 3.0];
                let style = StrokeStyle::new(width).join(LineJoin::Round);
                let style = if dashed { style.dash(&dashes, 0.0) } else { style };
                p.stroke_path(&edge, style, color);
            }
        }
    }

    /// Marks the sample of `points` nearest to `t`, ringed in the ground's color.
    fn mark(&self, p: &mut cpui::Painter<'_>, points: &[(f64, f64)], t: f64, ink: Color, ground: Color) {
        if let Some((nt, nv)) = nearest_point(points, t, 3.0) {
            let (x, y) = (self.x(nt), self.y(nv));
            p.rounded(Rect::new(x - 5.0, y - 5.0, 10.0, 10.0), 5.0, ground);
            p.rounded(Rect::new(x - 3.0, y - 3.0, 6.0, 6.0), 3.0, ink);
        }
    }
}

/// Room for the figures of the left and of the right axis.
const AXIS: (f32, f32) = (38.0, 42.0);
/// The parts the grid cuts both axes into.
const AXIS_STEPS: u8 = 4;

/// Two measures over the same time: the first by the axis at the left, over a faint area, the
/// second by the axis at the right. It fills what it is in. `marked` is the time pointed at in
/// any chart of the page; returns the one pointed at here.
pub fn render_time_chart(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    cfg: &TimeChartConfig,
    series: &[ChartSeries; 2],
    marked: Option<f64>,
) -> Option<f64> {
    let (t0, t1) = (cfg.now_secs - cfg.span_secs.max(1.0), cfg.now_secs);
    let (drawn, words) = (series.clone(), cfg.clone());
    let resp = ui.canvas(Sizing::FILL, Sizing::FILL).track_pointer().paint(move |p| {
        let (width, height) = p.size();
        let area = Rect::new(AXIS.0, 8.0, width - AXIS.0 - AXIS.1, height - 30.0);
        if area.w <= 24.0 || area.h <= 24.0 {
            return;
        }
        let plots = drawn.each_ref().map(|s| Plot { area, t0, t1, top: axis_top(s), gap: 1.5 });
        let font = Font::ui(11.0).tabular_nums();
        for step in 0..=AXIS_STEPS {
            let share = f32::from(step) / f32::from(AXIS_STEPS);
            let y = (area.y + area.h * (1.0 - share)).round() + 0.5;
            let (from, to) = ((area.x, y), (area.x + area.w, y));
            if step == 0 {
                p.line(from, to, 1.0, palette.border);
            } else {
                let mut line = Path::new();
                line.move_to(from.0, from.1).line_to(to.0, to.1);
                let dashes = [3.0f32, 3.0];
                p.stroke_path(&line, StrokeStyle::new(1.0).dash(&dashes, 0.0), palette.border);
            }
            let tick = |i: usize| axis_tick(plots[i].top * f64::from(share), drawn[i].unit);
            let left = tick(0);
            let at = area.x - 10.0 - p.measure(font, &left);
            p.text(font, (at, y - 7.5), &left, palette.faint);
            p.text(font, (to.0 + 10.0, y - 7.5), tick(1), palette.faint);
        }
        if let Some(t) = marked {
            let x = plots[0].x(t).round() + 0.5;
            p.line((x, area.y), (x, area.y + area.h), 1.0, palette.faint.alpha(0.6));
        }
        for (i, (s, plot)) in drawn.iter().zip(&plots).enumerate() {
            let fill = (i == 0).then(|| (s.color.alpha(0.18), s.color.alpha(0.04)));
            plot.draw(p, &s.points, fill, Some((s.color, 1.5, false)));
            if let Some(t) = marked {
                plot.mark(p, &s.points, t, s.color, palette.surface);
            }
        }
        let below = height - 14.0;
        p.text(font, (area.x, below), &words.start_label, palette.faint);
        let end = area.x + area.w - p.measure(font, &words.now_label);
        p.text(font, (end, below), &words.now_label, palette.faint);
    });

    let rect = resp.rect();
    let area = Rect::new(rect.x + AXIS.0, rect.y, rect.w - AXIS.0 - AXIS.1, rect.h);
    let t = ui
        .input()
        .pointer
        .filter(|_| resp.hovered() && area.w > 24.0)
        .map(|(x, _)| (x - area.x) / area.w)
        .filter(|share| (0.0..=1.0).contains(share))
        .map(|share| t0 + f64::from(share) * (t1 - t0))
        // The line stands on the sample it reads.
        .map(|t| series.iter().find_map(|s| nearest_point(&s.points, t, 3.0)).map_or(t, |at| at.0))?;
    render_readout(ui, palette, area, t, (t - t0) / (t1 - t0), series);
    Some(t)
}

/// What the two measures read at `t`, on a card beside the pointer line.
fn render_readout(
    ui: &mut Ui<'_>,
    p: FlyxPalette,
    area: Rect,
    t: f64,
    share: f64,
    series: &[ChartSeries; 2],
) {
    const WIDTH: f32 = 184.0;
    let line = area.x + share as f32 * area.w;
    let left = if share > 0.5 { line - WIDTH - 14.0 } else { line + 14.0 };
    ui.overlay(Place::At(left, area.y + 8.0))
        .w(WIDTH)
        .px(12)
        .py(10)
        .gap(6)
        .rounded(10)
        .bg(p.surface)
        .border(1, p.border)
        .box_shadow(BoxShadow::new(16, p.text.alpha(0.10)).offset(0, 4))
        .children(|ui| {
            ui.text(clock_hms(t)).text_size(11.5).tabular_nums(true).text_color(p.faint);
            for s in series {
                let value = nearest_point(&s.points, t, 3.0).map(|(_, v)| v);
                let decimals = if value.is_some_and(|v| v >= 10.0 || v == 0.0) { 0 } else { 2 };
                ui.row().w_fill().gap(6).items_center().children(|ui| {
                    dot(ui, 7.0, s.color);
                    ui.text(&s.label).text_size(12).muted().truncate();
                    ui.spacer();
                    let unit = if value.is_some() { s.unit } else { "" };
                    let value = format!("{}{unit}", fmt_num(value, decimals));
                    ui.text(value).text_size(12.5).font_medium().tabular_nums(true);
                });
            }
        });
}

/// The head of a panel of charts: its title, what is drawn and, at the right, of when or what.
pub fn chart_head(ui: &mut Ui<'_>, title: &str, aside: &str, drawn: impl FnOnce(&mut Ui<'_>)) {
    ui.row().w_fill().min_h(24).gap(12).items_center().children(|ui| {
        ui.row().w_fill().flex_wrap().gap_x(14).gap_y(4).items_center().children(|ui| {
            ui.text(title).text_size(15).font_semibold();
            drawn(ui);
        });
        ui.text(aside).text_size(12.5).muted().truncate();
    });
}

/// How a chart's legend shows a measure.
pub enum Swatch {
    Line,
    Dashed,
    Area,
}

/// A measure's sign and name, for the legend of a chart.
pub fn legend(ui: &mut Ui<'_>, swatch: Swatch, color: Color, label: &str) {
    ui.row().gap(6).items_center().children(|ui| {
        ui.canvas(12.0, 8.0).pointer_events_none().paint(move |p| match swatch {
            Swatch::Line => p.rounded(Rect::new(0.0, 3.0, 12.0, 2.0), 1.0, color),
            Swatch::Dashed => {
                for i in 0..3 {
                    p.rounded(Rect::new(i as f32 * 4.5, 3.0, 3.0, 2.0), 1.0, color);
                }
            }
            Swatch::Area => p.rounded(Rect::new(1.0, 0.0, 10.0, 8.0), 2.0, color.alpha(0.45)),
        });
        ui.text(label).text_size(12).muted();
    });
}

/// What a small chart of the machine draws: all of it, its share that is flyx's as an area, and
/// a second measure as a dashed line.
pub struct TileChart<'a> {
    pub all: &'a [(f64, f64)],
    pub own: Option<&'a [(f64, f64)]>,
    pub second: Option<&'a [(f64, f64)]>,
    pub top: f64,
}

pub fn render_tile_chart(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    chart: &TileChart<'_>,
    (t0, t1): (f64, f64),
    height: f32,
    hover_t: Option<f64>,
) -> Response {
    let all = chart.all.to_vec();
    let own = chart.own.map(<[_]>::to_vec);
    let second = chart.second.map(<[_]>::to_vec);
    let top = chart.top;
    ui.canvas(Sizing::FILL, height).track_pointer().paint(move |p| {
        let (w, h) = p.size();
        let area = Rect::new(0.0, 1.0, w, (h - 2.0).max(1.0));
        let plot = Plot { area, t0, t1, top, gap: 2.5 };
        let ink = palette.chart;
        // The top of the scale.
        p.line((0.0, 0.5), (w, 0.5), 1.0, palette.border);
        plot.draw(p, &all, Some((ink.alpha(0.16), ink.alpha(0.02))), Some((ink, 1.25, false)));
        if let Some(own) = &own {
            plot.draw(p, own, Some((ink.alpha(0.28), ink.alpha(0.28))), None);
        }
        if let Some(second) = &second {
            plot.draw(p, second, None, Some((ink.alpha(0.8), 1.25, true)));
        }
        if let Some(t) = hover_t {
            let x = plot.x(t).round() + 0.5;
            p.line((x, 0.0), (x, h), 1.0, palette.faint.alpha(0.6));
            plot.mark(p, &all, t, ink, palette.surface);
        }
    })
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

/// The top of a measure's axis, which [`AXIS_STEPS`] cuts into round figures.
fn axis_top(s: &ChartSeries) -> f64 {
    let steps = f64::from(AXIS_STEPS);
    let highest = s.points.iter().map(|&(_, v)| v).filter(|v| v.is_finite()).fold(0.0, f64::max);
    s.fixed_top.unwrap_or_else(|| steps * nice_top(highest / steps, s.min_top.max(1.0) / steps))
}

fn axis_tick(v: f64, unit: &str) -> String {
    let whole = (v - v.round()).abs() < 1e-6;
    if v >= 10_000.0 {
        let thousands = v / 1_000.0;
        let decimals = usize::from((thousands - thousands.round()).abs() > 1e-6);
        return format!("{thousands:.decimals$}k{unit}");
    }
    format!("{}{unit}", fmt_num(Some(v), if whole { 0 } else { 1 }))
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
