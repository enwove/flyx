// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Live 120-second system resource strip (CPU, RAM, Disk, PCIe, GPU, VRAM)
//! with synchronized hover readout and click-to-manage VRAM/RAM.

use crate::api::types::DeviceMemKind;
use crate::components::charts::{nearest_point, render_system_tile_chart};
use crate::format::{
    GIB, clock_hms, fmt_num, gib_of, nice_top, now_unix_s, rate_bytes_s, rate_pair_bytes_s,
};
use crate::i18n::t;
use crate::state::AppState;
use crate::theme::FlyxPalette;
use cpui::{IconName, Ui};

const STRIP_SPAN_SECS: f64 = 120.0;

struct TileSpec {
    id: &'static str,
    title: String,
    extra: Option<String>,
    value: String,
    unit: String,
    sub: String,
    primary: Vec<(f64, f64)>,
    own: Option<Vec<(f64, f64)>>,
    secondary: Option<Vec<(f64, f64)>>,
    top: f64,
    clickable_mem: Option<DeviceMemKind>,
}

/// Renders the live system resource strip; clicking the VRAM or RAM tile opens `VramModal`.
pub fn render_system_strip(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let samples = &state.history.system;
    let latest = samples.back();
    let has_device = state
        .telemetry
        .as_ref()
        .and_then(|tm| tm.device.as_ref())
        .is_some();

    let now_s = latest.map(|s| s.t).unwrap_or_else(now_unix_s);
    let t_start = now_s - STRIP_SPAN_SECS;

    let mut tiles: Vec<TileSpec> = Vec::with_capacity(6);

    // 1. CPU
    let cpu_pts: Vec<(f64, f64)> = samples
        .iter()
        .filter_map(|s| s.cpu.map(|v| (s.t, v)))
        .collect();
    let cpu_own: Vec<(f64, f64)> = samples
        .iter()
        .filter_map(|s| s.cpu_own.map(|v| (s.t, v)))
        .collect();
    let cpus = latest.map(|s| s.cpus).unwrap_or(1);
    let cpu_val = latest.and_then(|s| s.cpu);
    let own_cores = latest
        .and_then(|s| s.cpu_own)
        .map(|pct| (pct / 100.0) * cpus as f64);
    tiles.push(TileSpec {
        id: "cpu",
        title: t(lang, "CPU").into_owned(),
        extra: Some(format!("{cpus} cores")),
        value: fmt_num(cpu_val, 0),
        unit: "%".to_owned(),
        sub: format!("FLYX {} / {} cores", fmt_num(own_cores, 1), cpus),
        primary: cpu_pts,
        own: Some(cpu_own),
        secondary: None,
        top: 100.0,
        clickable_mem: None,
    });

    // 2. RAM (clickable -> VramModal(Ram))
    let ram_pts: Vec<(f64, f64)> = samples
        .iter()
        .filter_map(|s| s.ram.map(|v| (s.t, v as f64)))
        .collect();
    let ram_own: Vec<(f64, f64)> = samples
        .iter()
        .filter_map(|s| s.ram_own.map(|v| (s.t, v as f64)))
        .collect();
    let ram_total = latest.and_then(|s| s.ram_total).unwrap_or(0);
    let ram_used = latest.and_then(|s| s.ram).unwrap_or(0);
    let ram_flyx = latest.and_then(|s| s.ram_own).unwrap_or(0);
    let ram_pct = if ram_total > 0 {
        Some((ram_used as f64 / ram_total as f64) * 100.0)
    } else {
        None
    };
    tiles.push(TileSpec {
        id: "ram",
        title: t(lang, "RAM").into_owned(),
        extra: (ram_total > 0).then(|| format!("{} GiB", gib_of(ram_total))),
        value: if ram_total > 0 {
            gib_of(ram_used)
        } else {
            "-".to_owned()
        },
        unit: "GiB".to_owned(),
        sub: format!(
            "FLYX {} GiB · {}%",
            gib_of(ram_flyx),
            fmt_num(ram_pct, 0)
        ),
        primary: ram_pts,
        own: Some(ram_own),
        secondary: None,
        top: (ram_total as f64).max(GIB),
        clickable_mem: Some(DeviceMemKind::Ram),
    });

    // 3. Disk I/O
    let disk_r_pts: Vec<(f64, f64)> = samples
        .iter()
        .filter_map(|s| s.disk_r.map(|v| (s.t, v)))
        .collect();
    let disk_w_pts: Vec<(f64, f64)> = samples
        .iter()
        .filter_map(|s| s.disk_w.map(|v| (s.t, v)))
        .collect();
    let dr = latest.and_then(|s| s.disk_r).unwrap_or(0.0);
    let dw = latest.and_then(|s| s.disk_w).unwrap_or(0.0);
    let (d_val, d_unit) = rate_bytes_s(latest.and_then(|s| match (s.disk_r, s.disk_w) {
        (Some(r), Some(w)) => Some(r + w),
        (Some(r), None) => Some(r),
        (None, Some(w)) => Some(w),
        _ => None,
    }));
    let (r_str, w_str, pair_u) = rate_pair_bytes_s(dr, dw);
    let disk_peak = disk_r_pts
        .iter()
        .chain(disk_w_pts.iter())
        .map(|(_, v)| *v)
        .fold(0.0f64, f64::max);
    tiles.push(TileSpec {
        id: "disk",
        title: t(lang, "Disk").into_owned(),
        extra: None,
        value: d_val,
        unit: d_unit.to_owned(),
        sub: format!("read {r_str} · write {w_str} {pair_u}"),
        primary: disk_r_pts,
        own: None,
        secondary: Some(disk_w_pts),
        top: nice_top(disk_peak * 1.08, 1e6),
        clickable_mem: None,
    });

    if has_device {
        // 4. PCIe
        let h2d_pts: Vec<(f64, f64)> = samples
            .iter()
            .filter_map(|s| s.h2d.map(|v| (s.t, v)))
            .collect();
        let d2h_pts: Vec<(f64, f64)> = samples
            .iter()
            .filter_map(|s| s.d2h.map(|v| (s.t, v)))
            .collect();
        let h2d = latest.and_then(|s| s.h2d).unwrap_or(0.0);
        let d2h = latest.and_then(|s| s.d2h).unwrap_or(0.0);
        let (p_val, p_unit) = rate_bytes_s(latest.and_then(|s| match (s.h2d, s.d2h) {
            (Some(a), Some(b)) => Some(a + b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            _ => None,
        }));
        let (h_str, d_str, p_pair_u) = rate_pair_bytes_s(h2d, d2h);
        let pcie_peak = h2d_pts
            .iter()
            .chain(d2h_pts.iter())
            .map(|(_, v)| *v)
            .fold(0.0f64, f64::max);
        let dev = state.telemetry.as_ref().and_then(|tm| tm.device.as_ref());
        let pcie_extra = dev.and_then(|d| match (d.pcie_gen, d.pcie_width) {
            (Some(g), Some(w)) => Some(format!("gen {g} x{w}")),
            _ => None,
        });
        tiles.push(TileSpec {
            id: "pcie",
            title: t(lang, "PCIe").into_owned(),
            extra: pcie_extra,
            value: p_val,
            unit: p_unit.to_owned(),
            sub: format!("H2D {h_str} · D2H {d_str} {p_pair_u}"),
            primary: h2d_pts,
            own: None,
            secondary: Some(d2h_pts),
            top: nice_top(pcie_peak * 1.08, 1e8),
            clickable_mem: None,
        });

        // 5. GPU
        let gpu_pts: Vec<(f64, f64)> = samples
            .iter()
            .filter_map(|s| s.gpu.map(|v| (s.t, v)))
            .collect();
        let temp = latest.and_then(|s| s.temp);
        let pwr = latest.and_then(|s| s.power);
        let pwr_lim = latest.and_then(|s| s.power_limit);
        let gpu_sub = match (temp, pwr, pwr_lim) {
            (Some(tc), Some(pw), Some(pl)) => {
                format!("{} °C · {} / {} W", fmt_num(Some(tc), 0), fmt_num(Some(pw), 0), fmt_num(Some(pl), 0))
            }
            (Some(tc), Some(pw), None) => {
                format!("{} °C · {} W", fmt_num(Some(tc), 0), fmt_num(Some(pw), 0))
            }
            (Some(tc), None, _) => format!("{} °C", fmt_num(Some(tc), 0)),
            _ => "-".to_owned(),
        };
        tiles.push(TileSpec {
            id: "gpu",
            title: t(lang, "GPU").into_owned(),
            extra: latest.and_then(|s| s.clock).map(|c| format!("{c} MHz")),
            value: fmt_num(latest.and_then(|s| s.gpu), 0),
            unit: "%".to_owned(),
            sub: gpu_sub,
            primary: gpu_pts,
            own: None,
            secondary: None,
            top: 100.0,
            clickable_mem: None,
        });

        // 6. VRAM (clickable -> VramModal(Vram))
        let vram_pts: Vec<(f64, f64)> = samples
            .iter()
            .filter_map(|s| s.vram.map(|v| (s.t, v as f64)))
            .collect();
        let vram_own_pts: Vec<(f64, f64)> = samples
            .iter()
            .filter_map(|s| s.vram_own.map(|v| (s.t, v as f64)))
            .collect();
        let vram_total = latest.and_then(|s| s.vram_total).unwrap_or(0);
        let vram_used = latest.and_then(|s| s.vram).unwrap_or(0);
        let vram_own = latest.and_then(|s| s.vram_own).unwrap_or(0);
        let vram_oth = vram_used.saturating_sub(vram_own);
        tiles.push(TileSpec {
            id: "vram",
            title: t(lang, "VRAM").into_owned(),
            extra: (vram_total > 0).then(|| format!("{} GiB", gib_of(vram_total))),
            value: if vram_total > 0 {
                gib_of(vram_used)
            } else {
                "-".to_owned()
            },
            unit: "GiB".to_owned(),
            sub: format!("FLYX {} · others {}", gib_of(vram_own), gib_of(vram_oth)),
            primary: vram_pts,
            own: Some(vram_own_pts),
            secondary: None,
            top: (vram_total as f64).max(GIB),
            clickable_mem: Some(DeviceMemKind::Vram),
        });
    }

    let cols = if ui.available_width() <= 680.0 {
        2
    } else if tiles.len() <= 3 || ui.available_width() <= 1080.0 {
        3
    } else {
        tiles.len() as u32
    };

    let pointer = ui.input().pointer;
    let cur_hover = state.overview.system_hover_t;
    let mut next_hover: Option<f64> = None;
    let mut open_mem: Option<DeviceMemKind> = None;

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .rounded(8)
        .border(1, palette.border)
        .p(14)
        .gap(10)
        .children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.row().gap(12).items_center().children(|ui| {
                        ui.text(t(lang, "System")).font_semibold();
                        ui.text(t(lang, "Click VRAM or RAM to manage apps"))
                            .text_sm()
                            .muted();
                    });
                    ui.text(t(lang, "last 2 minutes")).text_sm().muted();
                });

            ui.grid_cols(cols).w_fill().gap(10).children(|ui| {
                for tile in &tiles {
                    ui.key(("systile", tile.id), |ui| {
                        let mut chart_clicked = false;
                        let (_, tile_resp) = ui
                            .column()
                            .w_fill()
                            .p(10)
                            .gap(4)
                            .bg(palette.bg)
                            .border(1, palette.border)
                            .rounded(6)
                            .when(tile.clickable_mem.is_some(), |c| {
                                c.hover(|s| s.border(1, palette.accent))
                            })
                            .children_with_response(|ui| {
                                ui.row()
                                    .w_fill()
                                    .justify_between()
                                    .items_center()
                                    .children(|ui| {
                                        ui.row().gap(4).items_center().children(|ui| {
                                            ui.text(&tile.title).text_sm().font_semibold();
                                            if tile.clickable_mem.is_some() {
                                                ui.icon(IconName::ChevronRight)
                                                    .size(12)
                                                    .text_color(palette.muted);
                                            }
                                        });
                                        if let Some(ref extra) = tile.extra {
                                            ui.text(extra).text_sm().mono().muted();
                                        }
                                    });

                                ui.row().gap(4).items_baseline().children(|ui| {
                                    ui.text(&tile.value)
                                        .text_size(20.0)
                                        .mono()
                                        .font_medium()
                                        .tabular_nums(true);
                                    ui.text(&tile.unit).text_sm().muted();
                                });

                                let chart_resp = render_system_tile_chart(
                                    ui,
                                    palette,
                                    &tile.primary,
                                    tile.own.as_deref(),
                                    tile.secondary.as_deref(),
                                    tile.top,
                                    t_start,
                                    now_s,
                                    44.0,
                                    cur_hover,
                                );
                                if chart_resp.clicked() {
                                    chart_clicked = true;
                                }
                                if chart_resp.hovered()
                                    && chart_resp.rect().w > 4.0
                                    && let Some((px, _)) = pointer
                                {
                                    let rel = ((px - chart_resp.rect().x)
                                        / chart_resp.rect().w)
                                        .clamp(0.0, 1.0)
                                        as f64;
                                    let ht = t_start + rel * STRIP_SPAN_SECS;
                                    next_hover = Some(ht);
                                    if let Some((_, val)) = nearest_point(&tile.primary, ht, 3.0) {
                                        let fmt_v = if tile.unit == "GiB" {
                                            format!("{} GiB", gib_of(val.max(0.0) as u64))
                                        } else if tile.unit.ends_with("/s") {
                                            let (rv, ru) = rate_bytes_s(Some(val));
                                            format!("{rv} {ru}")
                                        } else {
                                            format!("{} {}", fmt_num(Some(val), 0), tile.unit)
                                        };
                                        ui.tooltip(
                                            &chart_resp,
                                            format!("{}  {} {}", clock_hms(ht), tile.title, fmt_v),
                                        );
                                    }
                                }

                                ui.text(&tile.sub).text_sm().muted().truncate();
                            });

                        if (tile_resp.clicked() || chart_clicked)
                            && let Some(kind) = tile.clickable_mem
                        {
                            open_mem = Some(kind);
                        }
                    });
                }
            });
        });

    state.overview.system_hover_t = next_hover;
    if let Some(kind) = open_mem {
        state.open_vram_modal(kind, 0);
    }
}
