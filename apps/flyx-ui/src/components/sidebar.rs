// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Left navigation with the live figures under it, or, collapsed, a rail of icons with the few that
//! matter most.

use crate::api::types::{DeviceMemKind, TelemetrySnapshot};
use crate::components::charts::{render_mem_bar, render_meter, render_sparkline};
use crate::components::kit::dot;
use crate::format::{fmt_num, gib_of, ktok, short_num};
use crate::i18n::{Lang, t};
use crate::state::{AppState, Tab};
use crate::telemetry::{
    DisplayPhase, MemorySplit, PhaseTone, display_phase, memory_of, prefill_rate, served_recent,
};
use crate::theme::FlyxPalette;
use cpui::{CursorIcon, IconName, Sizing, Ui};

const SIDEBAR_EXPANDED_W: f32 = 224.0;
const SIDEBAR_COLLAPSED_W: f32 = 60.0;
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

    ui.column().w(width).h_fill().px(8).pt(2).pb(8).gap(8).children(|ui| {
        let mut nav = ui.theme();
        nav.muted = palette.primary_soft;
        nav.radius_sm = 8.0;
        ui.with_theme(nav, |ui| {
            render_nav(ui, state, collapsed);
        });
        ui.scroll().w_fill().h_fill().children(|ui| {
            if collapsed {
                render_rail(ui, state, palette);
            } else {
                render_live(ui, state, palette);
            }
        });
        ui.with_theme(nav, |ui| {
            render_collapse_row(ui, state, collapsed);
        });
    });
}

fn tab_icon(tab: Tab) -> IconName {
    match tab {
        Tab::Overview => IconName::Modules,
        Tab::Model => IconName::Cube,
        Tab::Requests => IconName::List,
        Tab::Chat => IconName::MessageSquare,
        Tab::Logs => IconName::Terminal,
        Tab::Integration => IconName::FileText,
        Tab::Settings => IconName::Gear,
    }
}

fn render_nav(ui: &mut Ui<'_>, state: &mut AppState, collapsed: bool) {
    let lang = state.lang;
    let mut selected = state.tab;
    ui.column().w_fill().gap(2).children(|ui| {
        for (idx, &tab) in Tab::SIDEBAR_ORDER.iter().enumerate() {
            let name = t(lang, tab.title());
            let tip = format!("{name}  ({MOD_KEY_NAME}+{})", idx + 1);
            let label = if collapsed { "" } else { &*name };
            ui.sidebar_item(&mut selected, tab, label)
                .icon(tab_icon(tab))
                .aria_label(&name)
                .tooltip(tip);
        }
    });
    if selected != state.tab {
        state.switch_tab(selected);
    }
}

fn render_collapse_row(ui: &mut Ui<'_>, state: &mut AppState, collapsed: bool) {
    let name = t(state.lang, if collapsed { "Expand" } else { "Collapse" });
    // An item of a list that never holds it: a press only toggles.
    let mut toggled = false;
    ui.sidebar_item(&mut toggled, true, if collapsed { "" } else { &*name })
        .icon(if collapsed {
            IconName::SidebarCollapsed
        } else {
            IconName::Sidebar
        })
        .aria_label(&name)
        .tooltip(format!("{name}  ({MOD_KEY_NAME}+[)"));
    if toggled {
        state.set_sidebar_collapsed(!collapsed);
    }
}

/// The figures the expanded card and the rail both show.
struct Figures {
    decode: Option<f64>,
    decode_when: &'static str,
    prefill: Option<f64>,
    prefill_when: &'static str,
    tokens_per_round: Option<f64>,
    context: (u32, u32),
    output: Vec<u32>,
}

impl Figures {
    fn of(tm: &TelemetrySnapshot) -> Figures {
        let recent = served_recent(tm);
        let last = recent.first().copied();
        let phase = display_phase(Some(tm));

        let (decode, decode_when) =
            if phase == DisplayPhase::Decode && tm.rates.decode_tok_s > 0.0 {
                (Some(tm.rates.decode_tok_s), "now")
            } else if let Some(r) = last.filter(|r| r.decode_tok_s > 0.0) {
                (Some(r.decode_tok_s), "last request")
            } else {
                (None, "")
            };
        let (prefill, prefill_when) =
            if let Some(rate) = tm.state.prefill_tok_s.filter(|&v| v > 0.0) {
                let when = if phase == DisplayPhase::Prefill {
                    "now"
                } else {
                    "this request"
                };
                (Some(rate), when)
            } else if let Some(rate) = last.and_then(prefill_rate) {
                (Some(rate), "last request")
            } else {
                (None, "")
            };
        let output = &tm.rates.output_per_second;

        Figures {
            decode,
            decode_when,
            prefill,
            prefill_when,
            tokens_per_round: tm
                .rates
                .tokens_per_round
                .or(tm.state.tokens_per_round)
                .or_else(|| last.map(|r| r.tokens_per_round).filter(|&v| v > 0.0)),
            context: (
                tm.memory.sessions.iter().map(|s| s.tokens).max().unwrap_or(0),
                tm.model.context.unwrap_or(0),
            ),
            output: output[output.len().saturating_sub(60)..].to_vec(),
        }
    }

    fn context_share(&self) -> f64 {
        match self.context {
            (_, 0) => 0.0,
            (used, all) => f64::from(used) / f64::from(all),
        }
    }
}

fn render_live(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    let Some(tm) = state.telemetry.as_ref() else {
        return;
    };
    let lang = state.lang;
    let f = Figures::of(tm);
    let mem = memory_of(tm);
    let mut open_mem: Option<DeviceMemKind> = None;

    ui.column().w_fill().px(10).pt(12).pb(4).children(|ui| {
        ui.text(t(lang, "Live"))
            .text_size(11)
            .letter_spacing(1)
            .text_color(palette.faint);

        ui.grid_cols(2).w_fill().gap(10).pt(8).children(|ui| {
            let decode = fmt_num(f.decode, 1);
            figure(ui, palette, &t(lang, "Decode"), &decode, "tok/s", &t(lang, f.decode_when));
            let prefill = fmt_num(f.prefill, 0);
            // The same word in every language; its key is the phase's, "reading the prompt".
            figure(ui, palette, "Prefill", &prefill, "tok/s", &t(lang, f.prefill_when));
        });
        ui.column().w_fill().pt(8).pb(12).children(|ui| {
            let (line, fill) = (palette.chart, palette.chart_fill);
            render_sparkline(ui, &f.output, Sizing::FILL, 30.0, line, fill);
        });
        for (kind, name, split) in [
            (DeviceMemKind::Vram, "VRAM", mem.vram),
            (DeviceMemKind::Ram, "RAM", mem.ram),
        ] {
            if let Some(split) = split
                && memory_row(ui, lang, name, split)
            {
                open_mem = Some(kind);
            }
        }

        let (used, all) = f.context;
        if all > 0 {
            ui.column().w_fill().py(6).gap(6).children(|ui| {
                let value = format!("{} / {}", ktok(used.into()), ktok(all.into()));
                row(ui, &t(lang, "Context"), &value);
                render_meter(ui, palette, f.context_share(), 4.0);
            });
        }
    });

    if let Some(kind) = open_mem {
        state.open_vram_modal(kind, 0);
    }
}

/// A figure under its name, and under it when or of what it is.
fn figure(ui: &mut Ui<'_>, p: FlyxPalette, name: &str, value: &str, unit: &str, note: &str) {
    ui.column().w_fill().gap(1).children(|ui| {
        ui.text(name).text_size(12.5).muted().truncate();
        ui.row().gap(3).items_baseline().children(|ui| {
            ui.text(value).text_size(18).font_semibold().tabular_nums(true);
            if !unit.is_empty() {
                ui.text(unit).text_size(11).text_color(p.faint);
            }
        });
        if !note.is_empty() {
            ui.text(note).text_size(11).text_color(p.faint).truncate();
        }
    });
}

fn row(ui: &mut Ui<'_>, name: &str, value: &str) {
    ui.row().w_fill().gap(8).items_center().children(|ui| {
        ui.text(name).text_size(12.5).muted();
        ui.spacer();
        ui.text(value).text_size(12.5).font_medium().tabular_nums(true);
    });
}

/// One memory's bar with its shares; pressed, it opens the list of what is using it.
pub fn memory_row(ui: &mut Ui<'_>, lang: Lang, name: &str, m: MemorySplit) -> bool {
    let p = FlyxPalette::from_ui(ui);
    let (_, response) = ui
        .column()
        .w_fill()
        .mx(-6)
        .p(6)
        .gap(6)
        .rounded(8)
        .hover(|s| s.bg(p.surface_2))
        .children_with_response(|ui| {
            ui.row().w_fill().gap(3).items_center().children(|ui| {
                ui.text(t(lang, name)).text_size(12.5).muted();
                ui.icon(IconName::ChevronRight).size(12).text_color(p.faint);
                ui.spacer();
                ui.text(format!("{} / {}", gib_of(m.used), gib_of(m.total)))
                    .text_size(12.5)
                    .font_medium()
                    .tabular_nums(true);
                ui.text("GiB").text_size(11).text_color(p.faint);
            });
            render_mem_bar(ui, p, m, 4.0);
        });
    if response.hovered() {
        ui.set_cursor(CursorIcon::Pointer);
    }
    response.clicked()
}

fn render_rail(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    let Some(tm) = state.telemetry.as_ref() else {
        return;
    };
    let lang = state.lang;
    let f = Figures::of(tm);
    let mem = memory_of(tm);
    let lamp = if state.offline {
        palette.bad
    } else {
        match display_phase(Some(tm)).tone() {
            PhaseTone::Ok => palette.jade,
            PhaseTone::Warn => palette.warn,
            PhaseTone::Bad => palette.bad,
            PhaseTone::Neutral => palette.faint,
        }
    };
    let mut open_mem: Option<DeviceMemKind> = None;

    ui.column().w_fill().pt(10).gap(12).items_center().children(|ui| {
        dot(ui, 8.0, lamp);
        rail_figure(ui, palette, &short_num(f.decode), "tok/s", |ui| {
            let last = &f.output[f.output.len().saturating_sub(30)..];
            let (line, fill) = (palette.chart, palette.chart_fill);
            render_sparkline(ui, last, Sizing::Fixed(36.0), 14.0, line, fill);
        });
        let rounds = fmt_num(f.tokens_per_round, 2);
        rail_figure(ui, palette, &rounds, &t(lang, "tok/rnd"), |_| {});
        for (kind, name, split) in [
            (DeviceMemKind::Vram, "VRAM", mem.vram),
            (DeviceMemKind::Ram, "RAM", mem.ram),
        ] {
            let Some(split) = split else { continue };
            let bar = |ui: &mut Ui<'_>| {
                render_mem_bar(ui, palette, split, 4.0);
            };
            if rail_figure(ui, palette, &gib_of(split.used), &t(lang, name), bar) {
                open_mem = Some(kind);
            }
        }
        if f.context.1 > 0 {
            let share = f.context_share();
            let value = format!("{}%", fmt_num(Some(share * 100.0), 0));
            rail_figure(ui, palette, &value, &t(lang, "context"), |ui| {
                render_meter(ui, palette, share, 3.0);
            });
        }
        if let Some(load) = tm.device.as_ref().and_then(|d| d.util) {
            rail_figure(ui, palette, &format!("{}%", fmt_num(Some(load), 0)), "GPU", |_| {});
        }
    });

    if let Some(kind) = open_mem {
        state.open_vram_modal(kind, 0);
    }
}

fn rail_figure(
    ui: &mut Ui<'_>,
    p: FlyxPalette,
    value: &str,
    name: &str,
    under: impl FnOnce(&mut Ui<'_>),
) -> bool {
    let (_, response) = ui
        .column()
        .w(40)
        .gap(2)
        .items_center()
        .children_with_response(|ui| {
            ui.text(value).text_size(12.5).font_semibold().tabular_nums(true);
            ui.text(name).text_size(10).text_color(p.faint);
            under(ui);
        });
    response.clicked()
}
