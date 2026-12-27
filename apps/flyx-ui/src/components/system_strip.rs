// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The machine over the last two minutes: a cell each for CPU, RAM, disk, PCIe, GPU and VRAM
//! with the figure now, its chart and a line of detail, all read at the time pointed at.

use crate::components::charts::{
    Swatch, TileChart, chart_head, legend, nearest_point, render_tile_chart,
};
use crate::components::kit::{clipped, hairline, panel};
use crate::format::{
    GIB, clock_hms, fmt_num, gib_of, nice_top, now_unix_s, rate_bytes_s, rate_pair_bytes_s,
};
use crate::i18n::{Lang, t};
use crate::state::AppState;
use crate::telemetry::MachineSample;
use crate::theme::FlyxPalette;
use cpui::{Rect, Ui};

const SPAN_SECS: f64 = 120.0;

type Points = Vec<(f64, f64)>;
/// A figure of a sample.
type Of = fn(&MachineSample) -> Option<f64>;

struct Tile {
    title: &'static str,
    /// What the thing is, in a few letters.
    detail: String,
    /// The top of the chart's scale.
    scale: String,
    value: String,
    unit: &'static str,
    note: String,
    all: Points,
    own: Option<Points>,
    second: Option<Points>,
    top: f64,
}

/// `marked` is the time pointed at in any chart of the page; returns the one pointed at here.
pub fn render_system_strip(
    ui: &mut Ui<'_>,
    state: &AppState,
    marked: Option<f64>,
) -> Option<f64> {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let device = state.telemetry.as_ref().and_then(|tm| tm.device.as_ref());
    let pcie = device.and_then(|d| Some(format!("gen {} x{}", d.pcie_gen?, d.pcie_width?)));
    let samples: Vec<&MachineSample> = state.history.system.iter().collect();
    let end = samples.last().map_or_else(now_unix_s, |s| s.t);
    let tiles = tiles_of(&samples, device.is_some().then(|| pcie.unwrap_or_default()), lang);

    let mut pointed = None;
    panel(ui).children(|ui| clipped(ui, |ui| {
        ui.column().w_fill().px(24).pt(18).pb(14).children(|ui| {
            chart_head(ui, &t(lang, "System"), &t(lang, "last 2 minutes"), |ui| {
                legend(ui, Swatch::Area, p.chart, &t(lang, "FLYX's part"));
                legend(ui, Swatch::Line, p.chart, &t(lang, "whole machine"));
                legend(ui, Swatch::Dashed, p.chart, &t(lang, "write · D2H"));
            });
        });
        hairline(ui);
        let columns = match ui.available_width() {
            w if w < 460.0 => 2,
            w if w < 860.0 => 3,
            _ => tiles.len(),
        };
        // The ground shows between the cells, as the lines parting them.
        ui.grid_cols(columns as u32).w_fill().gap(1).bg(p.border).items_stretch().children(|ui| {
            for tile in &tiles {
                ui.key(("system", tile.title), |ui| {
                    pointed = render_tile(ui, p, lang, tile, end, marked).or(pointed);
                });
            }
            for _ in 0..tiles.len().next_multiple_of(columns) - tiles.len() {
                ui.column().w_fill().bg(p.surface).children(|_| {});
            }
        });
    }));
    pointed
}

fn render_tile(
    ui: &mut Ui<'_>,
    p: FlyxPalette,
    lang: Lang,
    tile: &Tile,
    end: f64,
    marked: Option<f64>,
) -> Option<f64> {
    let start = end - SPAN_SECS;
    let mut pointed = None;
    ui.column().w_fill().bg(p.surface).pt(12).pb(12).gap(6).children(|ui| {
        ui.row().w_fill().px(14).gap(4).items_baseline().children(|ui| {
            ui.text(t(lang, tile.title)).text_size(13).font_medium().layout_priority(1.0);
            ui.text(&tile.detail).text_size(10.5).text_color(p.faint).truncate();
            ui.spacer();
            let scale = ui.text(&tile.scale).text_size(11).text_color(p.faint).tabular_nums(true);
            scale.layout_priority(1.0);
        });
        ui.row().w_fill().pl(14).gap(6).items_start().children(|ui| {
            ui.row().w(80).pt(12).gap(3).items_baseline().children(|ui| {
                ui.text(&tile.value).text_size(22).font_semibold().tabular_nums(true);
                ui.text(tile.unit).text_size(11.5).muted();
            });
            let chart = TileChart {
                all: &tile.all,
                own: tile.own.as_deref(),
                second: tile.second.as_deref(),
                top: tile.top,
            };
            let drawn = render_tile_chart(ui, p, &chart, (start, end), 64.0, marked);
            let rect = drawn.rect();
            let Some((x, _)) = ui.input().pointer.filter(|_| drawn.hovered() && rect.w > 4.0)
            else {
                return;
            };
            let at = start + f64::from(((x - rect.x) / rect.w).clamp(0.0, 1.0)) * SPAN_SECS;
            pointed = Some(at);
            if let Some((_, value)) = nearest_point(&tile.all, at, 3.0) {
                let (value, unit) = match tile.unit {
                    "GiB" => (gib_of(value.max(0.0) as u64), "GiB"),
                    "%" => (fmt_num(Some(value), 0), "%"),
                    _ => rate_bytes_s(Some(value)),
                };
                ui.tooltip(&drawn, format!("{}  {value} {unit}", clock_hms(at)));
            }
        });
        ui.row().w_fill().px(14).gap(6).items_center().children(|ui| {
            if tile.own.is_some() {
                ui.canvas(7.0, 7.0).pointer_events_none().paint(move |painter| {
                    let square = Rect::new(0.0, 0.0, 7.0, 7.0);
                    painter.rounded(square, 2.0, p.chart.alpha(0.55));
                });
            }
            ui.text(&tile.note).text_size(11.5).muted().tabular_nums(true).truncate();
        });
    });
    pointed
}

/// The tiles for `samples`; `pcie` is the bus of the graphics card, if there is one.
fn tiles_of(samples: &[&MachineSample], pcie: Option<String>, lang: Lang) -> Vec<Tile> {
    let points = |of: Of| -> Points {
        samples.iter().filter_map(|s| Some((s.t, of(s)?))).collect()
    };
    let last = |of: Of| samples.last().and_then(|s| of(s));

    let share = |title, note, all, own| Tile {
        title,
        detail: String::new(),
        scale: "100%".to_owned(),
        value: fmt_num(last(all), 0),
        unit: "%",
        note,
        all: points(all),
        own,
        second: None,
        top: 100.0,
    };
    let memory = |title, note, [used, ours, total]: [Of; 3]| {
        let bytes = |of| last(of).map(|v| v.max(0.0) as u64);
        let (all, own, size) = (bytes(used), bytes(ours), bytes(total).filter(|&v| v > 0));
        let said = |v: Option<u64>| v.map_or_else(|| "-".to_owned(), gib_of);
        Tile {
            title,
            detail: String::new(),
            scale: size.map_or_else(String::new, |size| format!("{} GiB", gib_of(size))),
            value: said(all),
            unit: "GiB",
            note: match note {
                MemoryNote::Share => {
                    let share = all.zip(size).map(|(all, size)| all as f64 / size as f64 * 100.0);
                    format!("FLYX {} GiB · {}%", said(own), fmt_num(share, 0))
                }
                MemoryNote::Others => {
                    let others = all.zip(own).map(|(all, own)| all.saturating_sub(own));
                    format!("FLYX {} · {} {}", said(own), t(lang, "others"), said(others))
                }
            },
            all: points(used),
            own: Some(points(ours)),
            second: None,
            top: size.map_or(GIB, |size| size as f64),
        }
    };
    let rates = |title, detail, least: f64, [of, second]: [(Of, &str); 2]| {
        let (all, other) = (points(of.0), points(second.0));
        let peak = all.iter().chain(&other).map(|&(_, v)| v).fold(0.0, f64::max);
        let top = nice_top(peak * 1.08, least);
        let (now, now_second) = (last(of.0), last(second.0));
        let both = now.or(now_second).map(|_| now.unwrap_or(0.0) + now_second.unwrap_or(0.0));
        let (value, unit) = rate_bytes_s(both);
        let (a, b, pair) = rate_pair_bytes_s(now.unwrap_or(0.0), now_second.unwrap_or(0.0));
        let (scaled, scale_unit) = if top >= 1e9 { (top / 1e9, "GB/s") } else { (top / 1e6, "MB/s") };
        Tile {
            title,
            detail,
            scale: format!("{scaled} {scale_unit}"),
            value,
            unit,
            note: format!("{} {a} · {} {b} {pair}", of.1, second.1),
            all,
            own: None,
            second: Some(other),
            top,
        }
    };

    let cores = samples.last().map_or(1, |s| s.cpus);
    let own_cores = last(|s| s.cpu_own).map(|pct| pct / 100.0 * f64::from(cores));
    let own_cores = fmt_num(own_cores, 1);
    let cores = t(lang, &format!("{cores} cores")).into_owned();
    let (read, write) = (t(lang, "read"), t(lang, "write"));
    let mut tiles = vec![
        share("CPU", format!("FLYX {own_cores} / {cores}"), |s| s.cpu, Some(points(|s| s.cpu_own))),
        memory(
            "RAM",
            MemoryNote::Share,
            [
                |s| s.ram.map(|v| v as f64),
                |s| s.ram_own.map(|v| v as f64),
                |s| s.ram_total.map(|v| v as f64),
            ],
        ),
        rates("Disk", String::new(), 1e6, [(|s| s.disk_r, &*read), (|s| s.disk_w, &*write)]),
    ];
    let Some(bus) = pcie else {
        return tiles;
    };
    let figures = [
        last(|s| s.temp).map(|v| format!("{v:.0} °C")),
        last(|s| s.power).map(|v| match last(|s| s.power_limit) {
            Some(limit) => format!("{v:.0} / {limit:.0} W"),
            None => format!("{v:.0} W"),
        }),
    ];
    let figures = figures.into_iter().flatten().collect::<Vec<_>>().join(" · ");
    tiles.extend([
        rates("PCIe", bus, 1e8, [(|s| s.h2d, "H2D"), (|s| s.d2h, "D2H")]),
        share("GPU", figures, |s| s.gpu, None),
        memory(
            "VRAM",
            MemoryNote::Others,
            [
                |s| s.vram.map(|v| v as f64),
                |s| s.vram_own.map(|v| v as f64),
                |s| s.vram_total.map(|v| v as f64),
            ],
        ),
    ]);
    tiles
}

/// What is said of a memory next to flyx's part of it.
enum MemoryNote {
    Share,
    Others,
}
