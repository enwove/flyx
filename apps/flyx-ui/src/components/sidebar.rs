// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Left navigation sidebar with expanded live telemetry card (`LiveCard`),
//! collapsed rail (`Rail`), clickable VRAM/RAM bars, server connection pill,
//! and collapse toggle matching `apps/flyx-server/dashboard/components/sidebar.js`.

use crate::api::types::DeviceMemKind;
use crate::components::charts::{render_mem_bar, render_meter, render_sparkline};
use crate::format::{fmt_num, gib_of, ktok, secs, short_device, short_num};
use crate::i18n::t;
use crate::state::{AppState, Tab};
use crate::telemetry::{
    DisplayPhase, PhaseTone, display_phase, memory_of, prefill_rate, served_recent, ttft_seconds,
};
use crate::theme::FlyxPalette;
use cpui::{IconName, Rect, Sizing, Ui};

const SIDEBAR_EXPANDED_W: f32 = 228.0;
const SIDEBAR_COLLAPSED_W: f32 = 64.0;
#[cfg(target_os = "macos")]
const MOD_KEY_NAME: &str = "Cmd";
#[cfg(not(target_os = "macos"))]
const MOD_KEY_NAME: &str = "Ctrl";

pub fn render_sidebar(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let collapsed = state.sidebar_collapsed;
    let width = if collapsed {
        SIDEBAR_COLLAPSED_W
    } else {
        SIDEBAR_EXPANDED_W
    };

    ui.column()
        .w(width)
        .h_fill()
        .bg(palette.bg)
        .border(1, palette.border)
        .p(8)
        .gap(8)
        .children(|ui| {
            // Navigation tabs
            render_nav_tabs(ui, state, collapsed);

            // Live telemetry card (expanded) or compact rail (collapsed)
            ui.scroll().w_fill().h_fill().children(|ui| {
                if collapsed {
                    render_collapsed_rail(ui, state, palette);
                } else {
                    render_live_card(ui, state, palette);
                }
            });

            // Footer: server URL pill & collapse button
            render_sidebar_footer(ui, state, palette, collapsed);
        });
}

fn tab_icon(tab: Tab) -> IconName {
    match tab {
        Tab::Overview => IconName::Home,
        Tab::Model => IconName::Layers,
        Tab::Requests => IconName::List,
        Tab::Chat => IconName::MessageSquare,
        Tab::Logs => IconName::Terminal,
        Tab::Integration => IconName::Code,
        Tab::Settings => IconName::Settings,
    }
}

fn render_nav_tabs(ui: &mut Ui<'_>, state: &mut AppState, collapsed: bool) {
    let lang = state.lang;
    let mut selected = state.tab;

    let running_count = state
        .telemetry
        .as_ref()
        .map(|tm| tm.state.running + tm.state.queued)
        .unwrap_or(0);
    let req_total = state
        .telemetry
        .as_ref()
        .map(|tm| tm.totals.requests)
        .unwrap_or(0);

    ui.column().w_fill().gap(2).children(|ui| {
        for (idx, &tab) in Tab::SIDEBAR_ORDER.iter().enumerate() {
            let label = t(lang, tab.title());
            let tip = format!("{label}  ({MOD_KEY_NAME}+{})", idx + 1);
            if collapsed {
                let is_active = selected == tab;
                let btn = if is_active {
                    ui.button(label)
                        .primary()
                        .icon(tab_icon(tab))
                        .icon_only()
                        .tooltip(tip)
                } else {
                    ui.button(label)
                        .ghost()
                        .icon(tab_icon(tab))
                        .icon_only()
                        .tooltip(tip)
                };
                if btn.clicked() {
                    selected = tab;
                }
            } else {
                let mut item = ui
                    .sidebar_item(&mut selected, tab, label)
                    .icon(tab_icon(tab))
                    .tooltip(tip);
                if tab == Tab::Overview && running_count > 0 {
                    item = item.badge(running_count);
                } else if tab == Tab::Requests && req_total > 0 {
                    item = item.badge(req_total);
                }
                let _ = item;
            }
        }
    });

    if selected != state.tab {
        state.switch_tab(selected);
    }
}

fn render_live_card(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    let Some(tm) = state.telemetry.as_ref() else {
        return;
    };
    let lang = state.lang;
    let recent = served_recent(tm);
    let last_req = recent.first().copied();
    let phase = display_phase(Some(tm));

    let (decode_val, decode_sub) = if phase == DisplayPhase::Decode && tm.rates.decode_tok_s > 0.0 {
        (Some(tm.rates.decode_tok_s), t(lang, "now"))
    } else if let Some(r) = last_req.filter(|r| r.decode_tok_s > 0.0) {
        (Some(r.decode_tok_s), t(lang, "last request"))
    } else {
        (None, t(lang, "tok/s"))
    };

    let (prefill_val, prefill_sub) = if let Some(ps) = tm.state.prefill_tok_s.filter(|&v| v > 0.0) {
        (
            Some(ps),
            if phase == DisplayPhase::Prefill {
                t(lang, "now")
            } else {
                t(lang, "this request")
            },
        )
    } else if let Some(ps) = last_req.and_then(prefill_rate) {
        (Some(ps), t(lang, "last request"))
    } else {
        (None, t(lang, "prefill"))
    };

    let tpr = tm
        .rates
        .tokens_per_round
        .or(tm.state.tokens_per_round)
        .or_else(|| last_req.map(|r| r.tokens_per_round).filter(|&v| v > 0.0));
    let ttft = last_req.and_then(ttft_seconds);
    let mem = memory_of(tm);

    let ctx_cap = tm.model.context.unwrap_or(0);
    let ctx_used: u32 = tm.memory.sessions.iter().map(|s| s.tokens).max().unwrap_or(0);
    let ctx_frac = if ctx_cap > 0 {
        ctx_used as f64 / ctx_cap as f64
    } else {
        0.0
    };

    let spark_vals: Vec<u32> = tm
        .rates
        .output_per_second
        .iter()
        .rev()
        .take(60)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    let mut open_mem: Option<DeviceMemKind> = None;

    ui.column()
        .w_fill()
        .p(10)
        .gap(8)
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .children(|ui| {
            // Hero speeds: Decode + Prefill
            ui.grid_cols(2).w_fill().gap(8).children(|ui| {
                ui.column().w_fill().gap(1).children(|ui| {
                    ui.text(fmt_num(decode_val, 1))
                        .text_size(17.0)
                        .mono()
                        .font_semibold()
                        .tabular_nums(true);
                    ui.text(format!("{} · {}", t(lang, "Decode"), decode_sub))
                        .text_size(11.0)
                        .muted()
                        .truncate();
                });
                ui.column().w_fill().gap(1).children(|ui| {
                    ui.text(fmt_num(prefill_val, 0))
                        .text_size(17.0)
                        .mono()
                        .font_semibold()
                        .tabular_nums(true);
                    ui.text(format!("{} · {}", t(lang, "Prefill"), prefill_sub))
                        .text_size(11.0)
                        .muted()
                        .truncate();
                });
            });

            render_sparkline(
                ui,
                &spark_vals,
                Sizing::FILL,
                28.0,
                palette.chart,
                palette.chart_fill,
            );

            // Pair: Tokens / round & TTFT
            ui.grid_cols(2).w_fill().gap(8).children(|ui| {
                ui.column().w_fill().gap(1).children(|ui| {
                    ui.text(fmt_num(tpr, 2))
                        .text_size(14.0)
                        .mono()
                        .font_medium()
                        .tabular_nums(true);
                    ui.text(t(lang, "tok/round")).text_size(11.0).muted();
                });
                ui.column().w_fill().gap(1).children(|ui| {
                    ui.text(secs(ttft))
                        .text_size(14.0)
                        .mono()
                        .font_medium()
                        .tabular_nums(true);
                    ui.text(t(lang, "TTFT")).text_size(11.0).muted();
                });
            });

            ui.separator();

            // Clickable VRAM bar
            if let Some(vram) = mem.vram {
                let (_, resp) = ui
                    .column()
                    .w_fill()
                    .gap(3)
                    .p(4)
                    .rounded(5)
                    .hover(|s| s.bg(palette.surface_2))
                    .children_with_response(|ui| {
                        ui.row().w_fill().justify_between().items_center().children(|ui| {
                            ui.text(format!("{} ›", t(lang, "VRAM")))
                                .text_size(11.5)
                                .font_medium();
                            ui.text(format!("{} / {} GiB", gib_of(vram.used), gib_of(vram.total)))
                                .text_size(11.5)
                                .mono()
                                .muted()
                                .tabular_nums(true);
                        });
                        render_mem_bar(ui, palette, vram, 6.0);
                    });
                if resp.clicked() {
                    open_mem = Some(DeviceMemKind::Vram);
                }
            }

            // Clickable RAM bar
            if let Some(ram) = mem.ram {
                let (_, resp) = ui
                    .column()
                    .w_fill()
                    .gap(3)
                    .p(4)
                    .rounded(5)
                    .hover(|s| s.bg(palette.surface_2))
                    .children_with_response(|ui| {
                        ui.row().w_fill().justify_between().items_center().children(|ui| {
                            ui.text(format!("{} ›", t(lang, "RAM")))
                                .text_size(11.5)
                                .font_medium();
                            ui.text(format!("{} / {} GiB", gib_of(ram.used), gib_of(ram.total)))
                                .text_size(11.5)
                                .mono()
                                .muted()
                                .tabular_nums(true);
                        });
                        render_mem_bar(ui, palette, ram, 6.0);
                    });
                if resp.clicked() {
                    open_mem = Some(DeviceMemKind::Ram);
                }
            }

            // Context meter
            if ctx_cap > 0 {
                ui.column().w_fill().gap(3).px(4).children(|ui| {
                    ui.row().w_fill().justify_between().items_center().children(|ui| {
                        ui.text(t(lang, "Context")).text_size(11.5).muted();
                        ui.text(format!("{} / {}", ktok(ctx_used as u64), ktok(ctx_cap as u64)))
                            .text_size(11.5)
                            .mono()
                            .muted()
                            .tabular_nums(true);
                    });
                    render_meter(ui, palette, ctx_frac, 5.0);
                });
            }

            // Compact live metrics rows
            ui.column().w_fill().gap(3).px(4).children(|ui| {
                ui.row().w_fill().justify_between().children(|ui| {
                    ui.text(t(lang, "Running / queued")).text_size(11.5).muted();
                    ui.text(format!("{} / {}", tm.state.running, tm.state.queued))
                        .text_size(11.5)
                        .mono()
                        .tabular_nums(true);
                });
                if let Some(ref d) = tm.device {
                    ui.row().w_fill().justify_between().children(|ui| {
                        ui.text(t(lang, "GPU")).text_size(11.5).muted();
                        ui.text(format!(
                            "{}% · {}°C · {}W",
                            fmt_num(d.util, 0),
                            fmt_num(d.temp_c, 0),
                            fmt_num(d.power_w, 0)
                        ))
                        .text_size(11.5)
                        .mono()
                        .tabular_nums(true);
                    });
                }
                ui.row().w_fill().justify_between().children(|ui| {
                    ui.text(t(lang, "CPU")).text_size(11.5).muted();
                    ui.text(format!("{}%", fmt_num(state.last_poll_delta.sys_cpu_pct, 0)))
                        .text_size(11.5)
                        .mono()
                        .tabular_nums(true);
                });
            });

            // Device & uptime footer
            let dev_name = tm
                .model
                .device
                .as_deref()
                .or_else(|| tm.device.as_ref().map(|d| d.name.as_str()))
                .map(short_device)
                .filter(|s| !s.is_empty());
            let up_txt = match dev_name {
                Some(d) => format!("{d} · up {}", secs(Some(tm.server.uptime_s))),
                None => format!("up {}", secs(Some(tm.server.uptime_s))),
            };
            ui.text(up_txt).text_size(11.0).muted().truncate();
        });

    if let Some(kind) = open_mem {
        state.open_vram_modal(kind, 0);
    }
}

fn render_collapsed_rail(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    let Some(tm) = state.telemetry.as_ref() else {
        return;
    };
    let phase = display_phase(Some(tm));
    let dot_col = if state.offline {
        palette.bad
    } else {
        match phase.tone() {
            PhaseTone::Ok => palette.jade,
            PhaseTone::Warn => palette.warn,
            PhaseTone::Bad => palette.bad,
            PhaseTone::Neutral => palette.faint,
        }
    };
    let mem = memory_of(tm);
    let spark_30: Vec<u32> = tm
        .rates
        .output_per_second
        .iter()
        .rev()
        .take(30)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let decode = if tm.rates.decode_tok_s > 0.0 {
        Some(tm.rates.decode_tok_s)
    } else {
        served_recent(tm).first().map(|r| r.decode_tok_s).filter(|&v| v > 0.0)
    };

    let mut open_mem: Option<DeviceMemKind> = None;

    ui.column()
        .w_fill()
        .py(8)
        .px(4)
        .gap(8)
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .items_center()
        .children(|ui| {
            ui.canvas(10, 10).pointer_events_none().paint(move |p| {
                p.rounded(Rect::new(1.0, 1.0, 8.0, 8.0), 4.0, dot_col);
            });
            ui.text(short_num(decode))
                .text_size(13.0)
                .mono()
                .font_semibold()
                .tabular_nums(true);
            render_sparkline(
                ui,
                &spark_30,
                Sizing::Fixed(40.0),
                16.0,
                palette.chart,
                palette.chart_fill,
            );
            if let Some(vram) = mem.vram {
                let (_, r) = ui
                    .column()
                    .w_fill()
                    .gap(2)
                    .p(2)
                    .rounded(4)
                    .items_center()
                    .hover(|s| s.bg(palette.surface_2))
                    .children_with_response(|ui| {
                        ui.text("VRAM").text_size(9.5).muted();
                        render_mem_bar(ui, palette, vram, 4.0);
                    });
                if r.clicked() {
                    open_mem = Some(DeviceMemKind::Vram);
                }
            }
            if let Some(ram) = mem.ram {
                let (_, r) = ui
                    .column()
                    .w_fill()
                    .gap(2)
                    .p(2)
                    .rounded(4)
                    .items_center()
                    .hover(|s| s.bg(palette.surface_2))
                    .children_with_response(|ui| {
                        ui.text("RAM").text_size(9.5).muted();
                        render_mem_bar(ui, palette, ram, 4.0);
                    });
                if r.clicked() {
                    open_mem = Some(DeviceMemKind::Ram);
                }
            }
            if let Some(util) = tm.device.as_ref().and_then(|d| d.util) {
                ui.text(format!("{}%", fmt_num(Some(util), 0)))
                    .text_size(11.0)
                    .mono()
                    .muted();
            }
        });

    if let Some(kind) = open_mem {
        state.open_vram_modal(kind, 0);
    }
}

fn render_sidebar_footer(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    palette: FlyxPalette,
    collapsed: bool,
) {
    let lang = state.lang;
    let dot_col = if state.offline {
        palette.bad
    } else if state.auth_required {
        palette.warn
    } else if state.telemetry.is_some() {
        palette.ok
    } else {
        palette.faint
    };

    if collapsed {
        ui.column().w_fill().items_center().gap(6).children(|ui| {
            ui.canvas(8, 8).pointer_events_none().paint(move |p| {
                p.rounded(Rect::new(0.0, 0.0, 8.0, 8.0), 4.0, dot_col);
            });
            if ui
                .button(t(lang, "Expand"))
                .ghost()
                .small()
                .icon(IconName::ChevronRight)
                .icon_only()
                .tooltip(format!("{} ({MOD_KEY_NAME}+[)", t(lang, "Expand sidebar")))
                .clicked()
            {
                state.set_sidebar_collapsed(false);
            }
        });
    } else {
        ui.row()
            .w_fill()
            .px(8)
            .py(6)
            .gap(6)
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(6)
            .items_center()
            .children(|ui| {
                ui.canvas(8, 8).pointer_events_none().paint(move |p| {
                    p.rounded(Rect::new(0.0, 0.0, 8.0, 8.0), 4.0, dot_col);
                });
                let short_url = state
                    .server_url
                    .trim_start_matches("http://")
                    .trim_start_matches("https://");
                ui.text(short_url)
                    .text_size(11.5)
                    .mono()
                    .muted()
                    .truncate()
                    .w_fill();
                if ui
                    .button(t(lang, "Collapse"))
                    .ghost()
                    .small()
                    .icon(IconName::ChevronLeft)
                    .icon_only()
                    .tooltip(format!("{} ({MOD_KEY_NAME}+[)", t(lang, "Collapse sidebar")))
                    .clicked()
                {
                    state.set_sidebar_collapsed(true);
                }
            });
    }
}
