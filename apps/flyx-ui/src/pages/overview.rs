// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The overview: what the engine does now, its speeds and its drafts over the last two minutes,
//! the machine under them, then the latest requests, the sessions, the engine and its device.

use crate::api::types::{
    DeviceMemKind, LoadStateKind, LoadWant, RecentRequest, SessionSlotInfo, TelemetrySnapshot,
};
use crate::api::worker::WorkerCommand;
use crate::components::charts::{
    ChartSeries, Swatch, TimeChartConfig, chart_head, legend, render_meter, render_time_chart,
};
use crate::components::hints::pending_connect;
use crate::components::kit::{Tone, badge, clipped, hairline, link, panel, panel_head};
use crate::components::sidebar::memory_row;
use crate::components::system_strip::render_system_strip;
use crate::format::{
    clock_hms, context_limit_summary, fetch_eta_secs, fmt_num, fmt_u64, gb, is_vram_error, ktok,
    mem, now_unix_s, parse_vram_needed_bytes, secs, short_device,
};
use crate::i18n::{Lang, t, t_err};
use crate::pages::requests::render_status;
use crate::state::{AppState, Tab};
use crate::telemetry::{
    DisplayPhase, PerSecondCounters, PhaseTone, TelemetryHistory, acceptance_pct, cache_hit_pct, display_phase,
    memory_of, prefill_rate, served_recent, ttft_seconds,
};
use crate::theme::FlyxPalette;
use cpui::{Align, CursorIcon, Rect, Sizing, Ui};

const RECENT_ROW_LIMIT: usize = 8;
/// The time the charts show.
const SPAN_SECS: f64 = 120.0;
/// The gap between panels, as between those the page stacks itself.
const GAP: f32 = 16.0;

enum OverviewAction {
    OpenModelLibrary,
    OpenModelCurrent,
    OpenRequests,
    OpenRequestDetail(String),
    OpenIntegration,
    OpenLogs,
    OpenVramModal(DeviceMemKind, u64),
    CancelFetch,
    LoadRemembered(Box<LoadWant>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NowSegment {
    Plain(String),
    Bold(String),
    Error(String),
}

#[derive(Debug, Clone, PartialEq)]
enum NowButton {
    CancelFetch,
    ManageVram(u64),
    ViewDetails,
    ViewLogs,
    ReloadRemembered(Box<LoadWant>),
    ExploreLibrary,
    ViewRequest(Option<String>),
    SetUpClient,
}

#[derive(Debug, Clone, PartialEq)]
struct NowSummary {
    segments: Vec<NowSegment>,
    side: String,
    progress_frac: Option<f64>,
    indeterminate: bool,
    load_failed_error: Option<String>,
    buttons: Vec<NowButton>,
}

#[derive(Debug, Clone, PartialEq)]
struct SpeedSummary {
    decode: Option<f64>,
    decode_when: &'static str,
    prefill: Option<f64>,
    prefill_when: &'static str,
}

#[derive(Debug, Clone, PartialEq)]
struct SpecSummary {
    tokens_per_round: Option<f64>,
    acceptance_pct: Option<f64>,
    when: &'static str,
    drafter_summary: Option<String>,
}

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let Some(snap) = state.telemetry.clone() else {
        return;
    };
    let lang = state.lang;
    let phase = display_phase(Some(&snap));
    let mut actions: Vec<OverviewAction> = Vec::new();

    render_now(ui, state, &snap, phase, &mut actions);
    // All charts span the same time, so the one pointed at marks its moment in every other.
    let marked = state.overview_mark;
    let mut pointed = None;
    if snap.model.loaded {
        two_to_one(ui, |ui| {
            pointed = render_throughput(ui, state, &snap, phase, marked).or(pointed);
            pointed = render_speculation(ui, state, &snap, phase, marked).or(pointed);
        });
    }
    pointed = render_system_strip(ui, state, marked).or(pointed);
    state.overview_mark = pointed;
    two_to_one(ui, |ui| {
        render_recent(ui, &snap, lang, &mut actions);
        render_sessions(ui, &snap, lang, &mut actions);
    });
    render_about(ui, &snap, lang, &mut actions);

    for action in actions {
        apply_action(state, action);
    }
}

/// Two panels side by side, the first twice as wide; one over the other on a narrow page.
fn two_to_one(ui: &mut Ui<'_>, panels: impl FnOnce(&mut Ui<'_>)) {
    let grid = if ui.available_width() < 760.0 {
        ui.grid_cols(1)
    } else {
        ui.grid_cols(2).col_weights(&[2.0, 1.0])
    };
    grid.w_fill().gap(GAP).items_stretch().children(panels);
}

fn apply_action(state: &mut AppState, action: OverviewAction) {
    match action {
        OverviewAction::OpenModelLibrary => state.open_model_library(),
        OverviewAction::OpenModelCurrent => state.open_model_current(),
        OverviewAction::OpenRequests => state.switch_tab(Tab::Requests),
        OverviewAction::OpenRequestDetail(id) => state.open_request_detail(id),
        OverviewAction::OpenIntegration => state.switch_tab(Tab::Integration),
        OverviewAction::OpenLogs => state.switch_tab(Tab::Logs),
        OverviewAction::OpenVramModal(kind, need) => state.open_vram_modal(kind, need),
        OverviewAction::CancelFetch => state.send_cmd(WorkerCommand::CancelFetch),
        OverviewAction::LoadRemembered(want) => {
            state.send_cmd(WorkerCommand::LoadModel { want: *want });
            state.open_model_current();
        }
    }
}

/// What the engine does now, on one line over how far it is.
fn render_now(
    ui: &mut Ui<'_>,
    state: &AppState,
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    actions: &mut Vec<OverviewAction>,
) {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let mut now = build_now_summary(snap, phase, lang);
    let failed = now.load_failed_error.is_some();

    if phase == DisplayPhase::None && !failed {
        panel(ui).px(24).py(56).gap(6).items_center().children(|ui| {
            ui.text(t(lang, "No model loaded")).text_size(15).font_semibold();
            let last = snap.load.remembered.as_ref().map(|want| want.model.clone());
            match last {
                Some(name) => ui.text(name).text_size(13).muted().text_align(Align::Center),
                None => ui
                    .text(t(lang, "Choose one from Hugging Face or a file on this machine."))
                    .text_size(13)
                    .muted()
                    .text_align(Align::Center),
            };
            ui.row().pt(12).gap(8).children(|ui| now_buttons(ui, lang, &now.buttons, actions));
        });
        return;
    }
    if phase == DisplayPhase::Idle && now.buttons.is_empty() && pending_connect(state) {
        now.buttons.push(NowButton::SetUpClient);
    }

    let (tone, word) = if state.offline {
        (Tone::Bad, "Offline")
    } else if failed {
        (Tone::Bad, "Error")
    } else {
        let tone = match phase.tone() {
            PhaseTone::Ok => Tone::Ok,
            PhaseTone::Warn => Tone::Warn,
            PhaseTone::Bad => Tone::Bad,
            PhaseTone::Neutral => Tone::Neutral,
        };
        (tone, phase.label())
    };
    panel(ui).children(|ui| clipped(ui, |ui| {
        ui.row().w_fill().min_h(56).px(24).py(10).gap(14).items_center().children(|ui| {
            badge(ui, tone, false, &t(lang, word));
            let segments = now.segments.clone();
            ui.rich_text::<()>(move |rt| {
                for segment in &segments {
                    match segment {
                        NowSegment::Plain(s) => rt.text(s),
                        NowSegment::Bold(s) => rt.text(s).font_bold().tabular_nums(true),
                        NowSegment::Error(s) => rt.text(s).text_color(p.bad),
                    };
                }
            })
            .text_size(14)
            .w_fill();
            if !now.side.is_empty() {
                ui.text(&now.side).text_size(13).tabular_nums(true).muted();
            }
            if !failed {
                now_buttons(ui, lang, &now.buttons, actions);
            }
        });
        if let Some(error) = &now.load_failed_error {
            ui.column().w_fill().px(24).pt(2).pb(18).gap(14).children(|ui| {
                ui.text(error).text_size(13).muted().w_fill().selectable();
                ui.row().gap(8).children(|ui| now_buttons(ui, lang, &now.buttons, actions));
            });
        }
        // Along the lower edge, how far it is; where that is not known, that it goes on.
        let (from, to) = if now.indeterminate {
            ui.request_repaint();
            let at = (ui.elapsed().as_secs_f32() / 1.6).fract() * 1.3 - 0.3;
            (at.max(0.0), (at + 0.3).min(1.0))
        } else {
            (0.0, now.progress_frac.unwrap_or(0.0) as f32)
        };
        ui.canvas(Sizing::FILL, 2.0).pointer_events_none().paint(move |painter| {
            let (w, h) = painter.size();
            painter.rounded(Rect::new(w * from, 0.0, w * (to - from), h), 0.0, p.accent);
        });
    }));
}

fn now_buttons(
    ui: &mut Ui<'_>,
    lang: Lang,
    buttons: &[NowButton],
    actions: &mut Vec<OverviewAction>,
) {
    for (i, button) in buttons.iter().enumerate() {
        let (label, action) = match button {
            NowButton::CancelFetch => ("Cancel", OverviewAction::CancelFetch),
            NowButton::ManageVram(need) => (
                "Manage VRAM",
                OverviewAction::OpenVramModal(DeviceMemKind::Vram, *need),
            ),
            NowButton::ViewDetails => ("View details", OverviewAction::OpenModelCurrent),
            NowButton::ViewLogs => ("View logs", OverviewAction::OpenLogs),
            NowButton::ReloadRemembered(want) => {
                ("Reload", OverviewAction::LoadRemembered(want.clone()))
            }
            NowButton::ExploreLibrary => {
                ("Explore the model library", OverviewAction::OpenModelLibrary)
            }
            NowButton::ViewRequest(id) => (
                "View request",
                match id {
                    Some(id) => OverviewAction::OpenRequestDetail(id.clone()),
                    None => OverviewAction::OpenRequests,
                },
            ),
            NowButton::SetUpClient => ("Set up a client", OverviewAction::OpenIntegration),
        };
        // The way out of a page with nothing to show comes first, and alone in color.
        let leads = i == 0
            && !matches!(button, NowButton::CancelFetch | NowButton::ViewRequest(_));
        ui.key(("now", i), |ui| {
            let button = ui.button(t(lang, label));
            let button = if leads { button.primary() } else { button.outline() };
            if button.clicked() {
                actions.push(action);
            }
        });
    }
}

/// A figure and what it is, beside it or, where there is little room, under it.
fn render_figure(ui: &mut Ui<'_>, value: &str, what: &str, beside: bool) {
    let figure = |ui: &mut Ui<'_>| {
        ui.text(value).text_size(26).font_semibold().tabular_nums(true);
        ui.text(what).text_size(12.5).muted().truncate();
    };
    if beside {
        ui.row().gap(8).items_baseline().children(figure);
    } else {
        ui.column().w_fill().children(figure);
    }
}

/// `what` with when it was, if that is known.
fn figure_name(lang: Lang, what: &str, when: &str) -> String {
    match when {
        "" => t(lang, what).into_owned(),
        _ => t(lang, &format!("{what}, {when}")).into_owned(),
    }
}

/// A chart in what its panel has left, where the panel beside it may be the taller.
fn chart_area(ui: &mut Ui<'_>, chart: impl FnOnce(&mut Ui<'_>) -> Option<f64>) -> Option<f64> {
    ui.column().w_fill().h_fill().min_h(216).children(chart)
}

fn chart_config(history: &TelemetryHistory, snap: &TelemetrySnapshot, lang: Lang) -> TimeChartConfig {
    let now_s = if snap.sampled_at > 0.0 { snap.sampled_at } else { now_unix_s() };
    // The newest second counted is a little old: the chart ends there, not on a gap.
    let newest = history.by_second.keys().next_back().map(|&second| second as f64);
    TimeChartConfig {
        span_secs: SPAN_SECS,
        now_secs: newest.filter(|t| (now_s - 5.0..now_s).contains(t)).unwrap_or(now_s),
        start_label: t(lang, "-2 min").into_owned(),
        now_label: t(lang, "now").into_owned(),
    }
}

fn render_throughput(
    ui: &mut Ui<'_>,
    state: &AppState,
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    marked: Option<f64>,
) -> Option<f64> {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let speeds = compute_speeds(snap, phase, &served_recent(snap));
    let cfg = chart_config(&state.history, snap, lang);
    panel(ui).px(24).pt(18).pb(16).gap(12).children(|ui| {
        chart_head(ui, &t(lang, "Throughput"), &t(lang, "last 2 minutes"), |ui| {
            legend(ui, Swatch::Line, p.chart, &t(lang, "decode, left axis"));
            legend(ui, Swatch::Line, p.chart_2, &t(lang, "prefill, right axis"));
        });
        ui.row().w_fill().flex_wrap().gap_x(28).gap_y(4).children(|ui| {
            let decode = figure_name(lang, "decode tok/s", speeds.decode_when);
            render_figure(ui, &fmt_num(speeds.decode, 1), &decode, true);
            let prefill = figure_name(lang, "prefill tok/s", speeds.prefill_when);
            render_figure(ui, &fmt_num(speeds.prefill, 0), &prefill, true);
        });
        let series = build_throughput_series(&state.history, cfg.now_secs, p, lang);
        chart_area(ui, |ui| render_time_chart(ui, p, &cfg, &series, marked))
    })
}

fn render_speculation(
    ui: &mut Ui<'_>,
    state: &AppState,
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    marked: Option<f64>,
) -> Option<f64> {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let spec = compute_speculation(snap, phase, &served_recent(snap));
    let cfg = chart_config(&state.history, snap, lang);
    panel(ui).px(24).pt(18).pb(16).gap(12).children(|ui| {
        let drafter = spec.drafter_summary.as_deref().unwrap_or("no drafter");
        ui.row().w_fill().min_h(24).gap(12).items_center().children(|ui| {
            let title = ui.text(t(lang, "Speculative decoding")).text_size(15).font_semibold();
            title.layout_priority(1.0);
            let drafter = t(lang, drafter);
            let aside = ui.text(&*drafter).text_size(12.5).muted().w_fill().text_align(Align::End);
            aside.truncate().tooltip(&drafter);
        });
        ui.grid_cols(2).w_fill().gap(16).children(|ui| {
            let rounds = figure_name(lang, "tok/round", spec.when);
            render_figure(ui, &fmt_num(spec.tokens_per_round, 2), &rounds, false);
            let accepted = figure_name(lang, "accepted", spec.when);
            let share = spec.acceptance_pct;
            let share = share.map_or_else(|| "-".to_owned(), |v| format!("{v:.0}%"));
            render_figure(ui, &share, &accepted, false);
        });
        ui.row().w_fill().flex_wrap().gap_x(14).gap_y(4).children(|ui| {
            legend(ui, Swatch::Line, p.chart, &t(lang, "tokens a round, left axis"));
            legend(ui, Swatch::Line, p.chart_2, &t(lang, "drafts accepted, right axis"));
        });
        let widest = snap.model.max_width;
        let series = build_spec_series(&state.history, cfg.now_secs, widest, p, lang);
        chart_area(ui, |ui| render_time_chart(ui, p, &cfg, &series, marked))
    })
}

/// The columns of the latest requests: name, share of the width, and whether it is a figure.
const RECENT_COLUMNS: [(&str, f32, bool); 8] = [
    ("Finished", 1.1, false),
    ("API", 1.2, false),
    ("Status", 1.5, false),
    ("Output", 0.8, true),
    ("Tok/s", 0.9, true),
    ("TTFT", 1.0, true),
    ("Cache hit", 1.1, true),
    ("Tok/round", 1.1, true),
];

fn render_recent(
    ui: &mut Ui<'_>,
    snap: &TelemetrySnapshot,
    lang: Lang,
    actions: &mut Vec<OverviewAction>,
) {
    let p = FlyxPalette::from_ui(ui);
    let served = served_recent(snap);
    panel(ui).px(16).pt(18).pb(12).children(|ui| {
        // A narrow page leaves out the last columns first.
        let shown = match ui.available_width() {
            w if w < 440.0 => 5,
            w if w < 520.0 => 7,
            _ => RECENT_COLUMNS.len(),
        };
        let columns = &RECENT_COLUMNS[..shown];
        let weights: Vec<f32> = columns.iter().map(|c| c.1).collect();

        ui.column().w_fill().px(8).pb(12).children(|ui| {
            panel_head(ui, &t(lang, "Recent requests"), |ui| {
                if snap.totals.requests > 0 {
                    let all = format!("{} ({})", t(lang, "View all"), fmt_u64(snap.totals.requests));
                    if link(ui, &all) {
                        actions.push(OverviewAction::OpenRequests);
                    }
                }
            });
        });
        if served.is_empty() {
            ui.row().w_fill().pt(20).pb(36).center().children(|ui| {
                ui.text(t(lang, "No requests yet.")).text_size(13).muted();
            });
            return;
        }

        let row = |ui: &mut Ui<'_>, cells: &mut dyn FnMut(&mut Ui<'_>, usize, bool)| {
            ui.grid_cols(shown as u32).col_weights(&weights).w_fill().gap(12).items_center()
                .children(|ui| {
                    for (i, column) in columns.iter().enumerate() {
                        cells(ui, i, column.2);
                    }
                });
        };
        ui.column().w_fill().px(8).pb(8).children(|ui| {
            row(ui, &mut |ui, i, figure| {
                let align = if figure { Align::End } else { Align::Start };
                let name = t(lang, columns[i].0);
                ui.text(name).text_size(12).text_color(p.faint).w_fill().text_align(align).truncate();
            });
        });
        ui.column().w_fill().px(8).pb(4).children(hairline);
        for (i, r) in served.iter().take(RECENT_ROW_LIMIT).enumerate() {
            ui.key(("recent", r.id.as_deref().unwrap_or(""), i), |ui| {
                let line = ui.column().w_fill().px(8).h(36).justify_center().rounded(8);
                let (_, response) = line.hover(|s| s.bg(p.bg)).children_with_response(|ui| {
                    row(ui, &mut |ui, i, figure| match i {
                        2 => render_status(ui, lang, &r.status, r.cancel_reason.as_deref()),
                        _ => {
                            let align = if figure { Align::End } else { Align::Start };
                            let cell = ui.text(recent_cell(r, i)).text_size(13).tabular_nums(true);
                            let cell = if i == 0 { cell.muted() } else { cell };
                            cell.w_fill().text_align(align).truncate();
                        }
                    });
                });
                if let Some(error) = r.error.as_deref().filter(|e| !e.is_empty()) {
                    ui.tooltip(&response, t_err(lang, error));
                }
                if response.hovered() {
                    ui.set_cursor(CursorIcon::Pointer);
                }
                if response.clicked() {
                    actions.push(match &r.id {
                        Some(id) => OverviewAction::OpenRequestDetail(id.clone()),
                        None => OverviewAction::OpenRequests,
                    });
                }
            });
        }
    });
}

/// What column `i` of [`RECENT_COLUMNS`] says of `r`.
fn recent_cell(r: &RecentRequest, i: usize) -> String {
    let above_zero = |v: f64, decimals| fmt_num(Some(v).filter(|&v| v > 0.0), decimals);
    match i {
        0 => clock_hms(r.finished_at),
        1 => r.label.clone(),
        3 => fmt_u64(r.output_tokens.into()),
        4 => above_zero(r.decode_tok_s, 1),
        5 => secs(ttft_seconds(r)),
        6 => cache_hit_pct(r).map_or_else(|| "-".to_owned(), |v| format!("{v:.1}%")),
        _ => above_zero(r.tokens_per_round, 2),
    }
}

fn render_sessions(
    ui: &mut Ui<'_>,
    snap: &TelemetrySnapshot,
    lang: Lang,
    actions: &mut Vec<OverviewAction>,
) {
    let p = FlyxPalette::from_ui(ui);
    let sessions = &snap.memory.sessions;
    panel(ui).px(24).pt(18).pb(20).gap(12).children(|ui| {
        panel_head(ui, &t(lang, "Sessions"), |ui| {
            if let Some(most) = snap.model.max_sessions {
                let count = format!("{} of {most} on the GPU", sessions.len());
                ui.text(t(lang, &count)).text_size(12.5).muted();
            }
        });
        if sessions.is_empty() {
            ui.row().w_fill().py(20).center().children(|ui| {
                ui.text(t(lang, "No conversation yet.")).text_size(13).muted();
            });
        }
        for s in sessions {
            ui.key(("session", s.id), |ui| {
                render_session(ui, lang, s, snap.model.context.unwrap_or(0));
            });
        }
        if let Some(limit) = context_limit_summary(&snap.model) {
            let said: Vec<_> = limit.parts.iter().map(|part| t(lang, part)).collect();
            let ink = if limit.short { p.warn } else { p.muted };
            ui.text(said.join(" ")).text_size(12).text_color(ink).w_fill();
            if let Some(by) = &snap.model.context_limit {
                let (kind, label) = if by.by == "host" {
                    (DeviceMemKind::Ram, "Manage RAM")
                } else {
                    (DeviceMemKind::Vram, "Manage VRAM")
                };
                if (by.by == "host" || by.closable)
                    && ui.button(t(lang, label)).outline().small().clicked()
                {
                    let need = by.need_more.unwrap_or(0);
                    actions.push(OverviewAction::OpenVramModal(kind, need));
                }
            }
        }
    });
}

/// How full a session is; what it holds, for the pointer.
fn render_session(ui: &mut Ui<'_>, lang: Lang, s: &SessionSlotInfo, context: u32) {
    let p = FlyxPalette::from_ui(ui);
    let room = if s.capacity > 0 { s.capacity } else { context };
    let line = ui.row().w_fill().min_h(24).gap(12).items_center();
    let (_, response) = line.children_with_response(|ui| {
        ui.text(format!("#{}", s.id)).text_size(13).tabular_nums(true);
        render_meter(ui, p, f64::from(s.tokens) / f64::from(room.max(1)), 4.0);
        let used = format!("{} / {}", fmt_u64(s.tokens.into()), ktok(room.into()));
        ui.text(used).text_size(12.5).tabular_nums(true).muted();
    });
    let held = [("VRAM", s.device_bytes), ("RAM", s.host_bytes)]
        .into_iter()
        .filter(|(_, bytes)| *bytes > 0)
        .map(|(name, bytes)| format!("{} {}", t(lang, name), mem(bytes)));
    let key = s.session_key.clone().filter(|key| !key.is_empty());
    let said: Vec<String> = key.into_iter().chain(held).collect();
    if !said.is_empty() {
        ui.tooltip(&response, said.join(" · "));
    }
}

/// The engine, its device and the machine it runs on.
fn render_about(
    ui: &mut Ui<'_>,
    snap: &TelemetrySnapshot,
    lang: Lang,
    actions: &mut Vec<OverviewAction>,
) {
    let engine = engine_facts(snap, lang);
    let device = snap.device.as_ref();
    let shown = 1 + u32::from(!engine.is_empty()) + u32::from(device.is_some());
    let columns = if ui.available_width() < 760.0 { 1 } else { shown };
    ui.grid_cols(columns).w_fill().gap(GAP).items_stretch().children(|ui| {
        if !engine.is_empty() {
            render_facts(ui, &t(lang, "Engine"), "", &engine, |ui| {
                let p = FlyxPalette::from_ui(ui);
                let notes = snap.model.memory.as_deref().unwrap_or("");
                let mut notes = notes.split(" | ").filter(|note| !note.is_empty()).peekable();
                if notes.peek().is_some() {
                    hairline(ui);
                }
                ui.column().w_fill().gap(4).children(|ui| {
                    for note in notes {
                        ui.text(note).text_size(11.5).text_color(p.faint).w_fill();
                    }
                });
            });
        }
        if let Some(d) = device {
            let name = short_device(&d.name);
            render_facts(ui, &t(lang, "Device"), name, &device_facts(snap, lang), |_| {});
        }
        render_facts(ui, &t(lang, "Host"), "", &host_facts(snap, lang), |ui| {
            let held = memory_of(snap);
            for (kind, name, split) in [
                (DeviceMemKind::Vram, "VRAM", held.vram),
                (DeviceMemKind::Ram, "RAM", held.ram),
            ] {
                if let Some(split) = split
                    && memory_row(ui, lang, name, split)
                {
                    actions.push(OverviewAction::OpenVramModal(kind, 0));
                }
            }
        });
    });
}

/// A panel of `facts`, a line each, over what else there is to say.
fn render_facts(
    ui: &mut Ui<'_>,
    title: &str,
    aside: &str,
    facts: &[(String, String)],
    more: impl FnOnce(&mut Ui<'_>),
) {
    panel(ui).px(24).pt(18).pb(20).gap(10).children(|ui| {
        panel_head(ui, title, |ui| {
            ui.text(aside).text_size(12.5).muted().truncate();
        });
        for (name, value) in facts {
            ui.row().w_fill().gap(16).justify_between().items_start().children(|ui| {
                ui.text(name).text_size(13).muted();
                ui.text(value).text_size(13).tabular_nums(true).text_align(Align::End);
            });
        }
        more(ui);
    });
}

fn engine_facts(snap: &TelemetrySnapshot, lang: Lang) -> Vec<(String, String)> {
    let model = &snap.model;
    let mut facts = Vec::new();
    let mut say = |name: &str, value: Option<String>| {
        if let Some(value) = value.filter(|v| !v.is_empty()) {
            facts.push((t(lang, name).into_owned(), value));
        }
    };
    if model.loaded {
        say("Backend", model.backend.clone());
        say("Context", model.context.map(|c| fmt_u64(c.into())));
        let drafter = format_drafter_summary(snap).unwrap_or_else(|| "none".to_owned());
        say("Drafter", Some(t(lang, &drafter).into_owned()));
        say("Chat format", model.chat_format.clone());
        let vision = [&model.vision_device, &model.vision_quant];
        let vision: Vec<&str> = vision.into_iter().filter_map(Option::as_deref).collect();
        say("Vision", model.vision.then(|| vision.join(" · ")));
        say("Load time", model.load_s.map(|s| secs(Some(s))));
    }
    if snap.memory.ledger_used > 0 {
        let budget = snap.memory.ledger_budget.filter(|&b| b > 0);
        let budget = budget.map(|b| format!(" / {}", mem(b))).unwrap_or_default();
        say("GPU memory planned", Some(mem(snap.memory.ledger_used) + &budget));
    }
    if snap.memory.host_mapped > 0 {
        say("Paged in RAM", Some(mem(snap.memory.host_mapped)));
    }
    if let Some(docs) = snap.totals.documents.as_ref().filter(|d| d.cached + d.read > 0) {
        let said = format!("{} · {}", fmt_u64(docs.cached), mem(docs.cached_bytes));
        say("Documents kept", Some(said));
    }
    facts
}

fn device_facts(snap: &TelemetrySnapshot, lang: Lang) -> Vec<(String, String)> {
    let mut facts = Vec::new();
    let mut say = |name: &str, value: Option<String>| {
        if let Some(value) = value.filter(|v| !v.is_empty()) {
            facts.push((t(lang, name).into_owned(), value));
        }
    };
    if let Some(d) = &snap.device {
        say("Temp, fan", d.temp_c.map(|c| match d.fan {
            Some(fan) => format!("{c:.0} °C, {fan}%"),
            None => format!("{c:.0} °C"),
        }));
        say("Power draw", d.power_w.map(|w| match d.power_limit_w {
            Some(limit) => format!("{w:.0} / {limit:.0} W"),
            None => format!("{w:.0} W"),
        }));
        let limits = d.clock_limits.as_deref().filter(|s| !s.is_empty() && *s != "idle");
        let limits = limits.map(|s| format!(" ({s})")).unwrap_or_default();
        let clock = d.sm_clock_mhz.filter(|&mhz| mhz > 0);
        say("SM clock", clock.map(|mhz| format!("{} MHz{limits}", fmt_u64(mhz as u64))));
        say("PCIe", d.pcie_gen.zip(d.pcie_width).map(|(gen_, w)| format!("gen {gen_} x{w}")));
    }
    facts
}

fn host_facts(snap: &TelemetrySnapshot, lang: Lang) -> Vec<(String, String)> {
    let mut facts = vec![(t(lang, "Uptime").into_owned(), secs(Some(snap.server.uptime_s)))];
    if !snap.server.version.is_empty() {
        facts.push((t(lang, "Server").into_owned(), snap.server.version.clone()));
    }
    facts
}

fn build_now_summary(
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    lang: Lang,
) -> NowSummary {
    let model = &snap.model;
    let st = &snap.state;
    let load = &snap.load;
    let prompt = st.prompt_tokens.unwrap_or(0);
    let generated = st.generated.unwrap_or(0);

    let mut segments: Vec<NowSegment> = Vec::new();
    let mut side: Vec<String> = Vec::new();
    let mut progress_frac: Option<f64> = None;
    let mut indeterminate = false;
    let mut load_failed_error: Option<String> = None;
    let mut buttons: Vec<NowButton> = Vec::new();

    match phase {
        DisplayPhase::Prefill => {
            if prompt > 0 {
                let prefilled = st.prefilled.unwrap_or(0);
                progress_frac = Some((prefilled as f64 / prompt as f64).clamp(0.0, 1.0));
                segments.push(NowSegment::Plain(
                    t(lang, "Reading the prompt: ").into_owned(),
                ));
                segments.push(NowSegment::Bold(format!(
                    "{} / {}",
                    fmt_u64(prefilled as u64),
                    fmt_u64(prompt as u64)
                )));
                segments.push(NowSegment::Plain(t(lang, " tokens").into_owned()));
                if let Some(reused) = st.reused_tokens.filter(|&r| r > 0) {
                    let reused = format!(", {} reused", fmt_u64(reused as u64));
                    segments.push(NowSegment::Plain(t(lang, &reused).into_owned()));
                }
            } else {
                indeterminate = true;
                segments.push(NowSegment::Plain(
                    t(lang, "Reading the prompt…").into_owned(),
                ));
            }
        }
        DisplayPhase::Decode => {
            if snap.rates.decode_tok_s.is_finite() && snap.rates.decode_tok_s > 0.0 {
                side.push(format!("{} tok/s", fmt_num(Some(snap.rates.decode_tok_s), 1)));
            }
            let max_new = st.max_new_tokens.unwrap_or(0);
            let limit = if max_new > 0 {
                max_new
            } else {
                model.context.unwrap_or(0).saturating_sub(prompt)
            };
            if limit > 0 {
                progress_frac = Some((generated as f64 / limit as f64).clamp(0.0, 1.0));
            }
            segments.push(NowSegment::Plain(t(lang, "Generating: ").into_owned()));
            segments.push(NowSegment::Bold(fmt_u64(generated as u64)));
            segments.push(NowSegment::Plain(t(lang, " tokens").into_owned()));
            if max_new > 0 {
                segments.push(NowSegment::Plain(format!(
                    " · {} ",
                    t(lang, "Request output limit")
                )));
                segments.push(NowSegment::Bold(fmt_u64(max_new as u64)));
            }
        }
        DisplayPhase::Fetching => {
            if let Some(p) = load.progress.as_ref().filter(|p| p.total > 0) {
                progress_frac = Some((p.done as f64 / p.total as f64).clamp(0.0, 1.0));
                segments.push(NowSegment::Plain(t(lang, "Fetching ").into_owned()));
                let file_name = if p.file.is_empty() {
                    load.target.as_deref().unwrap_or("model files")
                } else {
                    p.file.as_str()
                };
                segments.push(NowSegment::Bold(file_name.to_owned()));
                side.push(format!("{} / {} GB", gb(p.done), gb(p.total)));
                if p.bytes_per_s.is_finite() && p.bytes_per_s > 0.0 {
                    side.push(format!("{} MB/s", fmt_num(Some(p.bytes_per_s / 1e6), 1)));
                }
                if let Some(eta) = fetch_eta_secs(p) {
                    side.push(format!("ETA {}", secs(Some(eta))));
                }
            } else {
                indeterminate = true;
                segments.push(NowSegment::Plain(
                    t(lang, "Asking Hugging Face about ").into_owned(),
                ));
                segments.push(NowSegment::Bold(
                    load.target
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("the model")
                        .to_owned(),
                ));
            }
            buttons.push(NowButton::CancelFetch);
        }
        DisplayPhase::Loading => {
            indeterminate = true;
            segments.push(NowSegment::Plain(t(lang, "Loading ").into_owned()));
            segments.push(NowSegment::Bold(
                load.target
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("the model")
                    .to_owned(),
            ));
            if let Some(last_note) = load.notes.last().filter(|s| !s.trim().is_empty()) {
                segments.push(NowSegment::Plain(format!(" · {}", last_note.trim())));
            }
            if let Some(el) = load.elapsed_s.filter(|&v| v.is_finite() && v >= 0.0) {
                side.push(secs(Some(el)));
            }
        }
        DisplayPhase::None => {
            if load.state == LoadStateKind::Failed {
                let raw_err = load.error.as_deref().unwrap_or("Unknown load error");
                let localized = t_err(lang, raw_err);
                if let Some(target) = load.target.as_deref().filter(|s| !s.is_empty()) {
                    let failed = format!("Failed to load {target}");
                    segments.push(NowSegment::Error(t(lang, &failed).into_owned()));
                } else {
                    segments.push(NowSegment::Error(t(lang, "Failed").into_owned()));
                }
                load_failed_error = Some(localized);
                if is_vram_error(Some(raw_err)) {
                    let need = parse_vram_needed_bytes(Some(raw_err));
                    buttons.push(NowButton::ManageVram(need));
                }
                buttons.push(NowButton::ViewDetails);
                buttons.push(NowButton::ViewLogs);
            } else {
                if let Some(ref rem) = load.remembered {
                    buttons.push(NowButton::ReloadRemembered(Box::new(rem.clone())));
                }
                buttons.push(NowButton::ExploreLibrary);
            }
        }
        DisplayPhase::Unloaded => {
            segments.push(NowSegment::Plain(
                t(lang, "Unloaded after idling; the next request loads it again.").into_owned(),
            ));
        }
        DisplayPhase::Idle | DisplayPhase::Connecting => {
            segments.push(NowSegment::Plain(
                t(lang, "Waiting for a request").into_owned(),
            ));
            if let Some(last) = snap.recent.first() {
                if last.status == "error" {
                    let err_detail = last
                        .error
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .map(|e| format!(": {}", t_err(lang, e)))
                        .unwrap_or_else(|| ".".to_owned());
                    segments.push(NowSegment::Error(format!(
                        " · {}{}",
                        t(lang, "Last request failed"),
                        err_detail
                    )));
                    let at = format!("at {}", clock_hms(last.finished_at));
                    side.push(t(lang, &at).into_owned());
                    buttons.push(NowButton::ViewRequest(last.id.clone()));
                } else {
                    let last = format!("last one finished {}", clock_hms(last.finished_at));
                    side.push(t(lang, &last).into_owned());
                }
            }
        }
    }

    if let Some(label) = st.label.as_deref().filter(|s| !s.is_empty()) {
        let whose = match st.session {
            Some(session) => t(lang, &format!("· {label}, session {session}")).into_owned(),
            None => format!("· {label}"),
        };
        segments.push(NowSegment::Plain(format!(" {whose}")));
        if let Some(el) = st.elapsed_s {
            side.push(secs(Some(el)));
        }
    }
    if st.queued > 0 {
        side.push(t(lang, &format!("{} queued", st.queued)).into_owned());
    }

    NowSummary {
        segments,
        side: side.join(" · "),
        progress_frac,
        indeterminate,
        load_failed_error,
        buttons,
    }
}

fn compute_speeds(
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    served: &[&RecentRequest],
) -> SpeedSummary {
    let last = served.first().copied();
    let decoding = phase == DisplayPhase::Decode;
    let prefilling = phase == DisplayPhase::Prefill;
    let running = decoding || prefilling;

    let decode = if decoding {
        snap.rates
            .decode_tok_s
            .is_finite()
            .then_some(snap.rates.decode_tok_s)
    } else {
        last.map(|r| r.decode_tok_s).filter(|&v| v.is_finite() && v > 0.0)
    };
    let decode_when = if decoding {
        "now"
    } else if !served.is_empty() {
        "last request"
    } else {
        ""
    };

    let prefill = if running {
        snap.state
            .prefill_tok_s
            .filter(|&v| v.is_finite() && v > 0.0)
    } else {
        last.and_then(prefill_rate)
    };
    let prefill_when = if prefilling {
        "now"
    } else if decoding {
        "this request"
    } else if !served.is_empty() {
        "last request"
    } else {
        ""
    };

    SpeedSummary {
        decode,
        decode_when,
        prefill,
        prefill_when,
    }
}

fn format_drafter_summary(snap: &TelemetrySnapshot) -> Option<String> {
    let drafter = snap.model.active_drafter()?;
    let mut out = drafter.to_owned();
    if let Some(dw) = snap
        .model
        .draft_weights
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        out.push_str(" · ");
        out.push_str(dw);
    }
    if let Some(mw) = snap.model.max_width.filter(|&w| w > 0) {
        out.push_str(&format!(", up to {mw}"));
    }
    Some(out)
}

fn compute_speculation(
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    served: &[&RecentRequest],
) -> SpecSummary {
    let running = phase == DisplayPhase::Decode;
    let last = served.first().copied();
    let has_now = running
        && snap
            .rates
            .tokens_per_round
            .is_some_and(|v| v.is_finite() && v > 0.0);

    let when = if has_now {
        "now"
    } else if running {
        "this request"
    } else if !served.is_empty() {
        "last request"
    } else {
        ""
    };

    let tokens_per_round = if has_now {
        snap.rates.tokens_per_round
    } else if running {
        snap.state
            .tokens_per_round
            .filter(|&v| v.is_finite() && v > 0.0)
    } else {
        last.map(|r| r.tokens_per_round)
            .filter(|&v| v.is_finite() && v > 0.0)
    };

    let acceptance = if has_now {
        snap.rates
            .acceptance
            .filter(|&v| v.is_finite() && v >= 0.0)
            .map(|v| (v * 100.0).clamp(0.0, 100.0))
    } else if running {
        acceptance_pct(
            snap.state.accepted.unwrap_or(0),
            snap.state.drafted.unwrap_or(0),
        )
    } else {
        last.and_then(|r| acceptance_pct(r.accepted_drafts, r.drafted))
    };

    SpecSummary {
        tokens_per_round,
        acceptance_pct: acceptance,
        when,
        drafter_summary: format_drafter_summary(snap),
    }
}

/// What `of` says of each second the charts show, `(unix_secs, value)`.
fn seconds_of(
    history: &TelemetryHistory,
    now_s: f64,
    of: fn(&PerSecondCounters) -> Option<f64>,
) -> Vec<(f64, f64)> {
    history
        .by_second
        .range((now_s - SPAN_SECS).floor() as i64..=now_s.ceil() as i64)
        .filter_map(|(&second, c)| Some((second as f64, of(c)?)))
        .collect()
}

fn build_throughput_series(
    history: &TelemetryHistory,
    now_s: f64,
    p: FlyxPalette,
    lang: Lang,
) -> [ChartSeries; 2] {
    [
        ChartSeries {
            label: t(lang, "Decode").into_owned(),
            unit: "",
            color: p.chart,
            min_top: 10.0,
            fixed_top: None,
            points: seconds_of(history, now_s, |c| Some(f64::from(c.out))),
        },
        ChartSeries {
            label: "Prefill".to_owned(),
            unit: "",
            color: p.chart_2,
            min_top: 100.0,
            fixed_top: None,
            points: seconds_of(history, now_s, |c| c.pre.map(f64::from)),
        },
    ]
}

/// `max_width`: the most drafts a round of the drafter's, for the scale to reach.
fn build_spec_series(
    history: &TelemetryHistory,
    now_s: f64,
    max_width: Option<u32>,
    p: FlyxPalette,
    lang: Lang,
) -> [ChartSeries; 2] {
    [
        ChartSeries {
            label: t(lang, "Tok/round").into_owned(),
            unit: "",
            color: p.chart,
            min_top: f64::from(max_width.unwrap_or(1).saturating_add(1).max(2)),
            fixed_top: None,
            points: seconds_of(history, now_s, PerSecondCounters::tokens_per_round),
        },
        ChartSeries {
            label: t(lang, "Drafts accepted").into_owned(),
            unit: "%",
            color: p.chart_2,
            min_top: 100.0,
            fixed_top: Some(100.0),
            points: seconds_of(history, now_s, PerSecondCounters::acceptance),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::{
        DeviceStats, EnginePhase, EngineStateInfo, FetchProgress, LoadStatus, MemoryInfo, PlanInfo,
        RatesInfo, RecentPlanInfo, TelemetryModelInfo, TotalsInfo,
    };
    use crate::telemetry::MachineSample;

    fn make_history() -> TelemetryHistory {
        let mut h = TelemetryHistory::default();
        // Samples spanning 10 minutes up to t = 1000.0
        for sec in [450i64, 900, 950, 995, 998, 1000] {
            h.by_second.insert(
                sec,
                PerSecondCounters {
                    out: if sec == 450 { 500 } else { (sec - 900).max(10) as u32 },
                    pre: Some(if sec == 998 { 1200 } else { 0 }),
                    rounds: Some(10),
                    drafted: Some(40),
                    accepted: Some(30),
                },
            );
            h.system.push_back(MachineSample {
                t: sec as f64,
                cpus: 16,
                cpu: Some(35.0),
                cpu_own: Some(12.0),
                ram: Some(16_000_000_000),
                ram_own: Some(4_000_000_000),
                ram_total: Some(64_000_000_000),
                disk_r: Some(10_000_000.0),
                disk_w: Some(2_000_000.0),
                h2d: Some(4_000_000_000.0),
                d2h: Some(1_500_000_000.0),
                gpu: Some(72.0),
                temp: Some(64.0),
                power: Some(220.0),
                power_limit: Some(450.0),
                clock: Some(2400),
                vram: Some(12_000_000_000),
                vram_own: Some(10_000_000_000),
                vram_total: Some(24_000_000_000),
            });
        }
        h
    }

    #[test]
    fn the_charts_show_the_last_two_minutes() {
        let h = make_history();
        let p = FlyxPalette::dark();

        // The burst of 500 tokens at 450 is long past.
        let [decode, prefill] = build_throughput_series(&h, 1000.0, p, Lang::En);
        assert_eq!(decode.points, [(900.0, 10.0), (950.0, 50.0), (995.0, 95.0), (998.0, 98.0), (1000.0, 100.0)]);
        assert_eq!(prefill.points.iter().map(|p| p.1).fold(0.0, f64::max), 1200.0);

        // 1 + 30/10 = 4 tok/round, 30/40 = 75%, on a scale the widest round of 6 drafts fits.
        let [rounds, accepted] = build_spec_series(&h, 1000.0, Some(6), p, Lang::En);
        assert_eq!(rounds.min_top, 7.0);
        assert_eq!(rounds.points[0], (900.0, 4.0));
        assert_eq!(accepted.points[0], (900.0, 75.0));
    }

    #[test]
    fn now_summary_covers_all_phases_and_vram_oom_recovery() {
        // 1. Prefill with reused tokens
        let prefill_snap = TelemetrySnapshot {
            model: TelemetryModelInfo {
                id: Some("qwen3".into()),
                loaded: true,
                context: Some(32768),
                ..Default::default()
            },
            state: EngineStateInfo {
                phase: EnginePhase::Prefill,
                prompt_tokens: Some(2000),
                prefilled: Some(1000),
                reused_tokens: Some(400),
                prefill_tok_s: Some(3200.0),
                label: Some("chat".into()),
                session: Some(0),
                elapsed_s: Some(0.45),
                queued: 2,
                ..Default::default()
            },
            ..Default::default()
        };
        let s = build_now_summary(&prefill_snap, DisplayPhase::Prefill, Lang::En);
        assert!((s.progress_frac.unwrap() - 0.5).abs() < 1e-6);
        assert!(s.side.contains("2 queued"));
        assert!(s.segments.iter().any(|seg| matches!(seg, NowSegment::Bold(t) if t == "1,000 / 2,000")));

        // 2. Decode with max_new_tokens
        let decode_snap = TelemetrySnapshot {
            model: TelemetryModelInfo {
                id: Some("qwen3".into()),
                loaded: true,
                context: Some(32768),
                ..Default::default()
            },
            state: EngineStateInfo {
                phase: EnginePhase::Decode,
                generated: Some(50),
                max_new_tokens: Some(200),
                ..Default::default()
            },
            rates: RatesInfo {
                decode_tok_s: 145.6,
                ..Default::default()
            },
            ..Default::default()
        };
        let d = build_now_summary(&decode_snap, DisplayPhase::Decode, Lang::En);
        assert!((d.progress_frac.unwrap() - 0.25).abs() < 1e-6);
        assert!(d.side.starts_with("145.6 tok/s"));

        // 3. Fetching with ETA & Cancel button
        let fetch_snap = TelemetrySnapshot {
            load: LoadStatus {
                state: LoadStateKind::Fetching,
                target: Some("org/model".into()),
                progress: Some(FetchProgress {
                    file: "model-Q4.gguf".into(),
                    done: 2_000_000_000,
                    total: 4_000_000_000,
                    bytes_per_s: 50_000_000.0,
                    checking: false,
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let f = build_now_summary(&fetch_snap, DisplayPhase::Fetching, Lang::En);
        assert!((f.progress_frac.unwrap() - 0.5).abs() < 1e-6);
        assert!(f.side.contains("ETA 40.0 s"));
        assert!(f.buttons.contains(&NowButton::CancelFetch));

        // 4. Load failed with VRAM OOM -> exposes ManageVram button with parsed bytes
        let oom_snap = TelemetrySnapshot {
            load: LoadStatus {
                state: LoadStateKind::Failed,
                error: Some("Not enough VRAM: 2.5 GB short.".into()),
                ..Default::default()
            },
            ..Default::default()
        };
        let oom = build_now_summary(&oom_snap, DisplayPhase::None, Lang::En);
        assert!(oom.buttons.contains(&NowButton::ManageVram(2_500_000_000)));
        assert!(oom.buttons.contains(&NowButton::ViewDetails));

        // 5. Idle with last request error -> exposes ViewRequest button
        let idle_err_snap = TelemetrySnapshot {
            model: TelemetryModelInfo {
                id: Some("qwen3".into()),
                loaded: true,
                ..Default::default()
            },
            state: EngineStateInfo {
                phase: EnginePhase::Idle,
                ..Default::default()
            },
            recent: vec![RecentRequest {
                id: Some("req-42".into()),
                status: "error".into(),
                error: Some("context exceeded".into()),
                finished_at: 1_700_000_000.0,
                ..Default::default()
            }],
            ..Default::default()
        };
        let ie = build_now_summary(&idle_err_snap, DisplayPhase::Idle, Lang::En);
        assert!(ie.buttons.contains(&NowButton::ViewRequest(Some("req-42".into()))));
    }

    #[test]
    fn computes_speeds_speculation_and_engine_facts() {
        let snap = TelemetrySnapshot {
            model: TelemetryModelInfo {
                id: Some("qwen3-30b".into()),
                loaded: true,
                loaded_at: Some(900.0),
                context: Some(65536),
                drafter: Some("dflash2".into()),
                draft_weights: Some("nvfp4".into()),
                max_width: Some(8),
                memory: Some("Weights 14.0 GiB GPU | KV 4.2 GiB GPU".into()),
                ..Default::default()
            },
            plan: Some(PlanInfo {
                dynamic: true,
                off: "experts".into(),
                epoch: 3,
                changes: vec![],
            }),
            state: EngineStateInfo {
                phase: EnginePhase::Decode,
                prefill_tok_s: Some(4100.0),
                ..Default::default()
            },
            rates: RatesInfo {
                decode_tok_s: 180.5,
                tokens_per_round: Some(4.25),
                acceptance: Some(0.65),
                ..Default::default()
            },
            memory: MemoryInfo {
                ledger_used: 18_000_000_000,
                ledger_budget: Some(22_000_000_000),
                host_mapped: 4_000_000_000,
                sessions: vec![SessionSlotInfo {
                    id: 0,
                    tokens: 16384,
                    capacity: 65536,
                    device_bytes: 2_000_000_000,
                    host_bytes: 512_000_000,
                    session_key: Some("sess-a".into()),
                }],
                ..Default::default()
            },
            device: Some(DeviceStats {
                name: "NVIDIA GeForce RTX 5090".into(),
                ..Default::default()
            }),
            totals: TotalsInfo {
                requests: 12,
                prompt_tokens: 10_000,
                reused_tokens: 7_500,
                output_tokens: 3_200,
                ..Default::default()
            },
            recent: vec![RecentRequest {
                id: Some("r1".into()),
                finished_at: 980.0,
                status: "cancelled".into(),
                cancel_reason: Some("superseded".into()),
                prompt_tokens: 1000,
                reused_tokens: 800,
                output_tokens: 120,
                decode_tok_s: 150.0,
                tokens_per_round: 3.5,
                plan: Some(RecentPlanInfo {
                    device_positions: Some(32768),
                    copies_host: Some(2),
                    note: Some("paged".into()),
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        };

        let served = served_recent(&snap);
        let sp = compute_speeds(&snap, DisplayPhase::Decode, &served);
        assert_eq!(sp.decode, Some(180.5));
        assert_eq!(sp.decode_when, "now");
        assert_eq!(sp.prefill, Some(4100.0));
        assert_eq!(sp.prefill_when, "this request");

        let spec = compute_speculation(&snap, DisplayPhase::Decode, &served);
        assert_eq!(spec.tokens_per_round, Some(4.25));
        assert!((spec.acceptance_pct.unwrap() - 65.0).abs() < 1e-6);
        assert_eq!(spec.when, "now");
        assert_eq!(
            spec.drafter_summary.as_deref(),
            Some("dflash2 · nvfp4, up to 8")
        );

        let facts = engine_facts(&snap, Lang::En);
        let fact = |name: &str| facts.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str());
        assert_eq!(fact("Context"), Some("65,536"));
        assert_eq!(fact("Drafter"), Some("dflash2 · nvfp4, up to 8"));
        assert!(fact("Paged in RAM").is_some());
    }

    #[test]
    fn now_summary_of_loading_unloaded_and_idle() {
        // Loading & Unloaded & Idle-ready phases
        let loading_snap = TelemetrySnapshot {
            load: LoadStatus {
                state: LoadStateKind::Loading,
                target: Some("Qwen/Qwen3".into()),
                notes: vec!["Mapping tensors".into()],
                elapsed_s: Some(4.2),
                ..Default::default()
            },
            ..Default::default()
        };
        let ld = build_now_summary(&loading_snap, DisplayPhase::Loading, Lang::En);
        assert!(ld.indeterminate);
        assert!(ld.side.contains("4.20 s"));

        let unloaded_snap = TelemetrySnapshot {
            model: TelemetryModelInfo {
                id: Some("qwen3".into()),
                ..Default::default()
            },
            ..Default::default()
        };
        let un = build_now_summary(&unloaded_snap, DisplayPhase::Unloaded, Lang::En);
        assert!(un.buttons.is_empty() && !un.segments.is_empty());

        let idle_snap = TelemetrySnapshot {
            model: TelemetryModelInfo {
                id: Some("qwen3".into()),
                loaded: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let idl = build_now_summary(&idle_snap, DisplayPhase::Idle, Lang::En);
        assert!(idl.buttons.is_empty() && !idl.segments.is_empty());
    }
}
