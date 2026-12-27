// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The machine over the last two minutes: a small chart each for CPU, RAM, disk, PCIe, GPU and
//! VRAM, read together at the pointer. Pressed, a memory lists the apps that use it.

use crate::api::types::DeviceMemKind;
use crate::components::charts::{TileChart, nearest_point, render_tile_chart};
use crate::format::{
    GIB, clock_hms, fmt_num, gib_of, nice_top, now_unix_s, rate_bytes_s, rate_pair_bytes_s,
};
use crate::i18n::{Lang, t};
use crate::state::AppState;
use crate::telemetry::MachineSample;
use crate::theme::FlyxPalette;
use cpui::{CursorIcon, IconName, Ui};

const SPAN_SECS: f64 = 120.0;

type Points = Vec<(f64, f64)>;

struct Tile {
    title: &'static str,
    value: String,
    unit: &'static str,
    note: String,
    all: Points,
    own: Option<Points>,
    second: Option<Points>,
    top: f64,
    memory: Option<DeviceMemKind>,
}

pub fn render_system_strip(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let device = state.telemetry.as_ref().and_then(|tm| tm.device.as_ref());
    let pcie = device.and_then(|d| Some(format!("gen {} x{}", d.pcie_gen?, d.pcie_width?)));
    let samples: Vec<&MachineSample> = state.history.system.iter().collect();
    let end = samples.last().map_or_else(now_unix_s, |s| s.t);
    let tiles = tiles_of(&samples, device.is_some().then(|| pcie.unwrap_or_default()), state.lang);

    let width = ui.available_width();
    let columns = if width < 520.0 { 2 } else { 3 };
    let hover_t = state.overview.system_hover_t;
    let mut next_hover = None;
    let mut open = None;
    ui.grid_cols(columns).w_fill().gap_x(32).gap_y(20).children(|ui| {
        for tile in &tiles {
            ui.key(("system", tile.title), |ui| {
                if render_tile(ui, palette, state.lang, tile, end, hover_t, &mut next_hover) {
                    open = tile.memory;
                }
            });
        }
    });
    state.overview.system_hover_t = next_hover;
    if let Some(kind) = open {
        state.open_vram_modal(kind, 0);
    }
}

fn render_tile(
    ui: &mut Ui<'_>,
    p: FlyxPalette,
    lang: Lang,
    tile: &Tile,
    end: f64,
    hover_t: Option<f64>,
    next_hover: &mut Option<f64>,
) -> bool {
    let start = end - SPAN_SECS;
    let mut pressed = false;
    let (_, response) = ui.column().w_fill().gap(6).children_with_response(|ui| {
        ui.row().w_fill().gap(3).items_baseline().children(|ui| {
            ui.row().gap(3).items_center().children(|ui| {
                ui.text(t(lang, tile.title)).text_size(12.5).muted();
                if tile.memory.is_some() {
                    ui.icon(IconName::ChevronRight).size(12).text_color(p.faint);
                }
            });
            ui.spacer();
            ui.text(&tile.value).text_size(14).font_semibold().tabular_nums(true);
            ui.text(tile.unit).text_size(11.5).text_color(p.faint);
        });
        let chart = TileChart {
            all: &tile.all,
            own: tile.own.as_deref(),
            second: tile.second.as_deref(),
            top: tile.top,
        };
        let drawn = render_tile_chart(ui, p, &chart, (start, end), 40.0, hover_t);
        pressed = drawn.clicked();
        let rect = drawn.rect();
        if let Some((x, _)) = ui.input().pointer.filter(|_| drawn.hovered() && rect.w > 4.0) {
            let at = start + f64::from(((x - rect.x) / rect.w).clamp(0.0, 1.0)) * SPAN_SECS;
            *next_hover = Some(at);
            if let Some((_, value)) = nearest_point(&tile.all, at, 3.0) {
                let (value, unit) = match tile.unit {
                    "GiB" => (gib_of(value.max(0.0) as u64), "GiB"),
                    "%" => (fmt_num(Some(value), 0), "%"),
                    _ => rate_bytes_s(Some(value)),
                };
                ui.tooltip(&drawn, format!("{}  {value} {unit}", clock_hms(at)));
            }
        }
        ui.text(&tile.note).text_size(11.5).text_color(p.faint).tabular_nums(true).truncate();
    });
    if tile.memory.is_some() && response.hovered() {
        ui.set_cursor(CursorIcon::Pointer);
    }
    pressed || response.clicked()
}

/// The tiles for `samples`; `pcie` is the bus of the graphics card, if there is one.
fn tiles_of(samples: &[&MachineSample], pcie: Option<String>, lang: Lang) -> Vec<Tile> {
    let points = |of: fn(&MachineSample) -> Option<f64>| -> Points {
        samples.iter().filter_map(|s| Some((s.t, of(s)?))).collect()
    };
    let last = |of: fn(&MachineSample) -> Option<f64>| samples.last().and_then(|s| of(s));
    let peak = |a: &Points, b: &Points| a.iter().chain(b).map(|&(_, v)| v).fold(0.0, f64::max);
    let of_rates = |a: Option<f64>, b: Option<f64>| {
        rate_bytes_s(a.or(b).map(|_| a.unwrap_or(0.0) + b.unwrap_or(0.0)))
    };

    let cores = samples.last().map_or(1, |s| s.cpus);
    let own_cores = last(|s| s.cpu_own).map(|pct| pct / 100.0 * f64::from(cores));
    let mut tiles = vec![Tile {
        title: "CPU",
        value: fmt_num(last(|s| s.cpu), 0),
        unit: "%",
        note: format!(
            "FLYX {} / {}",
            fmt_num(own_cores, 1),
            t(lang, &format!("{cores} cores"))
        ),
        all: points(|s| s.cpu),
        own: Some(points(|s| s.cpu_own)),
        second: None,
        top: 100.0,
        memory: None,
    }];

    let memory = |title, kind, all: Points, own: Points, used: f64, ours: f64, total: f64| Tile {
        title,
        value: if total > 0.0 { gib_of(used as u64) } else { "-".to_owned() },
        unit: "GiB",
        note: format!(
            "FLYX {} · {} {}",
            gib_of(ours as u64),
            t(lang, "others"),
            gib_of((used - ours).max(0.0) as u64)
        ),
        all,
        own: Some(own),
        second: None,
        top: total.max(GIB),
        memory: Some(kind),
    };
    tiles.push(memory(
        "RAM",
        DeviceMemKind::Ram,
        points(|s| s.ram.map(|v| v as f64)),
        points(|s| s.ram_own.map(|v| v as f64)),
        last(|s| s.ram.map(|v| v as f64)).unwrap_or(0.0),
        last(|s| s.ram_own.map(|v| v as f64)).unwrap_or(0.0),
        last(|s| s.ram_total.map(|v| v as f64)).unwrap_or(0.0),
    ));

    let (read, written) = (points(|s| s.disk_r), points(|s| s.disk_w));
    let (r, w) = (last(|s| s.disk_r), last(|s| s.disk_w));
    let (value, unit) = of_rates(r, w);
    let (r, w, pair_unit) = rate_pair_bytes_s(r.unwrap_or(0.0), w.unwrap_or(0.0));
    tiles.push(Tile {
        title: "Disk",
        value,
        unit,
        note: format!("{} {r} · {} {w} {pair_unit}", t(lang, "read"), t(lang, "write")),
        top: nice_top(peak(&read, &written) * 1.08, 1e6),
        all: read,
        own: None,
        second: Some(written),
        memory: None,
    });
    let Some(bus) = pcie else {
        return tiles;
    };

    let (h2d, d2h) = (points(|s| s.h2d), points(|s| s.d2h));
    let (down, up) = (last(|s| s.h2d), last(|s| s.d2h));
    let (value, unit) = of_rates(down, up);
    let (down, up, pair_unit) = rate_pair_bytes_s(down.unwrap_or(0.0), up.unwrap_or(0.0));
    let note = format!("H2D {down} · D2H {up} {pair_unit}");
    tiles.push(Tile {
        title: "PCIe",
        value,
        unit,
        note: if bus.is_empty() { note } else { format!("{note} · {bus}") },
        top: nice_top(peak(&h2d, &d2h) * 1.08, 1e8),
        all: h2d,
        own: None,
        second: Some(d2h),
        memory: None,
    });

    let figures = [
        last(|s| s.temp).map(|v| format!("{v:.0} °C")),
        last(|s| s.power).map(|v| match last(|s| s.power_limit) {
            Some(limit) => format!("{v:.0} / {limit:.0} W"),
            None => format!("{v:.0} W"),
        }),
        last(|s| s.clock.map(f64::from)).map(|v| format!("{v:.0} MHz")),
    ];
    tiles.push(Tile {
        title: "GPU",
        value: fmt_num(last(|s| s.gpu), 0),
        unit: "%",
        note: figures.into_iter().flatten().collect::<Vec<_>>().join(" · "),
        all: points(|s| s.gpu),
        own: None,
        second: None,
        top: 100.0,
        memory: None,
    });
    tiles.push(memory(
        "VRAM",
        DeviceMemKind::Vram,
        points(|s| s.vram.map(|v| v as f64)),
        points(|s| s.vram_own.map(|v| v as f64)),
        last(|s| s.vram.map(|v| v as f64)).unwrap_or(0.0),
        last(|s| s.vram_own.map(|v| v as f64)).unwrap_or(0.0),
        last(|s| s.vram_total.map(|v| v as f64)).unwrap_or(0.0),
    ));
    tiles
}
