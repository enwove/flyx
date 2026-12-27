// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The overview: the current model with what it does and its speeds over time, the latest
//! requests, and, folded, the machine, the sessions and the engine.

use crate::api::types::{
    DeviceMemKind, LoadStateKind, LoadWant, RecentRequest, SessionSlotInfo, TelemetrySnapshot,
};
use crate::api::worker::WorkerCommand;
use crate::components::charts::{ChartSeries, TimeChartConfig, render_meter, render_time_chart};
use crate::components::hints::pending_connect;
use crate::components::kit::{Tone, badge, dot, link, on_well, panel, panel_head};
use crate::components::marks::{Mark, render_mark};
use crate::components::system_strip::render_system_strip;
use crate::format::{
    clock_hms, context_limit_summary, fetch_eta_secs, fmt_num, fmt_u64, gb, is_vram_error, ktok,
    mem, now_unix_s, parse_vram_needed_bytes, secs, short_device,
};
use crate::i18n::{Lang, t, t_err};
use crate::pages::requests::render_status;
use crate::state::{AppState, Tab};
use crate::telemetry::{
    DisplayPhase, PhaseTone, TelemetryHistory, acceptance_pct, cache_hit_pct, display_phase,
    prefill_rate, served_recent, ttft_seconds,
};
use crate::theme::FlyxPalette;
use cpui::{Align, Color, CursorIcon, IconName, Ui};
use std::cell::Cell;

const RECENT_ROW_LIMIT: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ChartWindow {
    #[default]
    Min1,
    Min2,
    Min10,
}

impl ChartWindow {
    const ALL: [Self; 3] = [Self::Min1, Self::Min2, Self::Min10];

    fn minutes(self) -> u32 {
        match self {
            Self::Min1 => 1,
            Self::Min2 => 2,
            Self::Min10 => 10,
        }
    }

    fn span_secs(self) -> f64 {
        f64::from(self.minutes()) * 60.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ChartView {
    #[default]
    Speed,
    Drafts,
}

/// What the page shows of itself, kept while the console runs.
#[derive(Debug, Clone, Copy, Default)]
struct View {
    window: ChartWindow,
    chart: ChartView,
    details: bool,
}

thread_local! {
    static VIEW: Cell<View> = const {
        Cell::new(View { window: ChartWindow::Min1, chart: ChartView::Speed, details: false })
    };
}

enum OverviewAction {
    OpenModelLibrary,
    OpenModelCurrent,
    OpenChat,
    OpenRequests,
    OpenRequestDetail(String),
    OpenIntegration,
    CloseConnect,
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
    let mut view = VIEW.get();
    let mut actions: Vec<OverviewAction> = Vec::new();

    render_model(ui, state, &snap, &mut view, &mut actions);
    if pending_connect(state) {
        render_connect(ui, state.lang, &mut actions);
    }
    render_recent(ui, &snap, state.lang, &mut actions);
    render_details(ui, state, &snap, &mut view.details, &mut actions);

    VIEW.set(view);
    for action in actions {
        apply_action(state, action);
    }
}

fn apply_action(state: &mut AppState, action: OverviewAction) {
    match action {
        OverviewAction::OpenModelLibrary => state.open_model_library(),
        OverviewAction::OpenModelCurrent => state.open_model_current(),
        OverviewAction::OpenChat => state.switch_tab(Tab::Chat),
        OverviewAction::OpenRequests => state.switch_tab(Tab::Requests),
        OverviewAction::OpenRequestDetail(id) => state.open_request_detail(id),
        OverviewAction::OpenIntegration => state.switch_tab(Tab::Integration),
        OverviewAction::CloseConnect => state.dismiss_hint("connect".to_owned()),
        OverviewAction::OpenLogs => state.switch_tab(Tab::Logs),
        OverviewAction::OpenVramModal(kind, need) => state.open_vram_modal(kind, need),
        OverviewAction::CancelFetch => state.send_cmd(WorkerCommand::CancelFetch),
        OverviewAction::LoadRemembered(want) => {
            state.send_cmd(WorkerCommand::LoadModel { want: *want });
            state.open_model_current();
        }
    }
}

fn render_model(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    snap: &TelemetrySnapshot,
    view: &mut View,
    actions: &mut Vec<OverviewAction>,
) {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let phase = display_phase(Some(snap));
    let now = build_now_summary(snap, phase, lang);
    let failed = now.load_failed_error.is_some();
    let named = |s: &Option<String>| s.clone().filter(|s| !s.is_empty());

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

    let title = match phase {
        DisplayPhase::Fetching | DisplayPhase::Loading | DisplayPhase::None => {
            named(&snap.load.target)
        }
        _ => named(&snap.model.id),
    }
    .unwrap_or_else(|| t(lang, "the model").into_owned());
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

    panel(ui).p(24).gap(20).children(|ui| {
        ui.column().w_fill().gap(6).children(|ui| {
            ui.row().w_fill().min_h(32).gap(12).items_center().children(|ui| {
                ui.text(title).text_size(20).font_bold().truncate();
                ui.row().layout_priority(1.0).children(|ui| badge(ui, tone, true, &t(lang, word)));
                ui.spacer();
                ui.row().gap(8).layout_priority(1.0).children(|ui| {
                    if !failed {
                        now_buttons(ui, lang, &now.buttons, actions);
                    }
                    if snap.model.loaded && !phase.is_busy_load() {
                        if ui.button(t(lang, "View details")).ghost().clicked() {
                            actions.push(OverviewAction::OpenModelCurrent);
                        }
                        let chat = ui.button(t(lang, "Chat")).outline();
                        if chat.icon(IconName::MessageSquare).clicked() {
                            actions.push(OverviewAction::OpenChat);
                        }
                    }
                });
            });
            render_now(ui, p, &now);
        });

        if let Some(error) = &now.load_failed_error {
            ui.text(error).text_size(13).text_color(p.bad).w_fill().selectable();
            ui.row().gap(8).children(|ui| now_buttons(ui, lang, &now.buttons, actions));
        }
        if phase.is_busy_load() {
            ui.progress(now.progress_frac).w_fill();
        }
        if snap.model.loaded {
            render_chart(ui, state, snap, phase, view);
        }
    });
}

/// What the engine does now, on one line.
fn render_now(ui: &mut Ui<'_>, p: FlyxPalette, now: &NowSummary) {
    if now.load_failed_error.is_some() {
        return;
    }
    ui.row().w_fill().gap(16).items_center().children(|ui| {
        let segments = now.segments.clone();
        ui.rich_text::<()>(move |rt| {
            for segment in &segments {
                match segment {
                    NowSegment::Plain(s) => rt.text(s).text_color(p.muted),
                    NowSegment::Bold(s) => rt.text(s).tabular_nums(true),
                    NowSegment::Error(s) => rt.text(s).text_color(p.bad),
                };
            }
        })
        .text_size(13)
        .w_fill();
        if !now.side.is_empty() {
            ui.text(&now.side).text_size(13).tabular_nums(true).text_color(p.faint);
        }
    });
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

struct Stat<'a> {
    lamp: Option<Color>,
    label: &'a str,
    value: String,
    unit: &'a str,
    /// When or of what the figure is.
    note: &'a str,
}

fn render_stat(ui: &mut Ui<'_>, p: FlyxPalette, lang: Lang, stat: &Stat<'_>) {
    ui.column().gap(4).children(|ui| {
        ui.row().gap(6).items_center().children(|ui| {
            if let Some(color) = stat.lamp {
                dot(ui, 7.0, color);
            }
            ui.text(t(lang, stat.label)).text_size(12.5).muted();
        });
        let (_, value) = ui.row().gap(4).items_baseline().children_with_response(|ui| {
            ui.text(&stat.value).text_size(20).font_semibold().tabular_nums(true);
            if !stat.unit.is_empty() {
                ui.text(stat.unit).text_size(12).text_color(p.faint);
            }
        });
        if !stat.note.is_empty() {
            ui.tooltip(&value, t(lang, stat.note));
        }
    });
}

fn render_chart(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    view: &mut View,
) {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let served = served_recent(snap);
    let speeds = compute_speeds(snap, phase, &served);
    let spec = compute_speculation(snap, phase, &served);
    let now_s = if snap.sampled_at > 0.0 { snap.sampled_at } else { now_unix_s() };
    // The newest second counted is a little old: the chart ends there, not on a gap.
    let newest = state.history.by_second.keys().next_back().map(|&second| second as f64);
    let now_s = newest.filter(|t| (now_s - 5.0..now_s).contains(t)).unwrap_or(now_s);
    let span = view.window.span_secs();

    // Drafts are shown only where a drafter makes some.
    let drafts = spec.drafter_summary.is_some();
    if !drafts {
        view.chart = ChartView::Speed;
    }
    let percent = |v: Option<f64>, decimals| match v {
        Some(v) => format!("{}%", fmt_num(Some(v), decimals)),
        None => "-".to_owned(),
    };
    let (stats, series) = match view.chart {
        ChartView::Speed => (
            vec![
                Stat {
                    lamp: Some(p.chart),
                    label: "Decode speed",
                    value: fmt_num(speeds.decode, 1),
                    unit: "tok/s",
                    note: speeds.decode_when,
                },
                Stat {
                    lamp: Some(p.chart_2),
                    label: "Prefill speed",
                    value: fmt_num(speeds.prefill, 0),
                    unit: "tok/s",
                    note: speeds.prefill_when,
                },
                Stat {
                    lamp: None,
                    label: "Peak",
                    value: fmt_num(compute_peak_decode(&state.history, now_s, span), 0),
                    unit: "tok/s",
                    note: "",
                },
                Stat {
                    lamp: None,
                    label: "TTFT",
                    value: secs(served.first().and_then(|r| ttft_seconds(r))),
                    unit: "",
                    note: "last request",
                },
                Stat {
                    lamp: None,
                    label: "Cache hit",
                    value: percent(compute_overall_cache_hit(snap, &served), 1),
                    unit: "",
                    note: "",
                },
            ],
            build_throughput_series(&state.history, now_s, span, p, lang),
        ),
        ChartView::Drafts => (
            vec![
                Stat {
                    lamp: Some(p.chart),
                    label: "Tok/round",
                    value: fmt_num(spec.tokens_per_round, 2),
                    unit: "",
                    note: spec.when,
                },
                Stat {
                    lamp: Some(p.chart_2),
                    label: "Drafts accepted",
                    value: percent(spec.acceptance_pct, 0),
                    unit: "",
                    note: spec.when,
                },
                Stat {
                    lamp: None,
                    label: "Drafter",
                    value: t(lang, spec.drafter_summary.as_deref().unwrap_or("")).into_owned(),
                    unit: "",
                    note: "",
                },
            ],
            build_spec_series(&state.history, now_s, span, snap.model.max_width, p, lang),
        ),
    };

    let head = ui.row().w_fill().flex_wrap().justify_between().items_center();
    head.gap_x(24).gap_y(16).children(|ui| {
        ui.row().flex_wrap().gap_x(36).gap_y(12).children(|ui| {
            for stat in &stats {
                render_stat(ui, p, lang, stat);
            }
        });
        ui.row().gap(8).items_center().children(|ui| {
            on_well(ui, |ui| {
                if drafts {
                    ui.segmented(&mut view.chart).small().children(|g| {
                        g.item(ChartView::Speed, t(lang, "Speed"));
                        g.item(ChartView::Drafts, t(lang, "Drafting"));
                    });
                }
                ui.segmented(&mut view.window).small().children(|g| {
                    for window in ChartWindow::ALL {
                        g.item(window, t(lang, &format!("{} min", window.minutes())));
                    }
                });
            });
        });
    });

    let cfg = TimeChartConfig {
        span_secs: span,
        now_secs: now_s,
        start_label: t(lang, &format!("-{} min", view.window.minutes())).into_owned(),
        now_label: t(lang, "now").into_owned(),
    };
    render_time_chart(ui, p, &cfg, &series, &mut state.overview.chart_hover_t);
}

/// Until the first client is set up: what the server is for, on one line.
fn render_connect(ui: &mut Ui<'_>, lang: Lang, actions: &mut Vec<OverviewAction>) {
    let p = FlyxPalette::from_ui(ui);
    panel(ui).pl(24).pr(12).py(10).children(|ui| {
        ui.row().w_fill().gap(12).items_center().children(|ui| {
            ui.row().gap(8).items_center().children(|ui| {
                render_mark(ui, Mark::Claude, 16.0, p.muted);
                render_mark(ui, Mark::Codex, 16.0, p.muted);
            });
            ui.text(t(lang, "Use this model in Claude Code, Codex or another client."))
                .text_size(13)
                .muted()
                .w_fill();
            if ui.button(t(lang, "Set up a client")).outline().small().clicked() {
                actions.push(OverviewAction::OpenIntegration);
            }
            let close = ui.button(t(lang, "Close")).ghost().small().icon(IconName::Close);
            if close.icon_only().tooltip(t(lang, "Close")).clicked() {
                actions.push(OverviewAction::CloseConnect);
            }
        });
    });
}

/// The columns of the latest requests: name, share of the width, and whether it is a figure.
const RECENT_COLUMNS: [(&str, f32, bool); 9] = [
    ("Finished", 1.1, false),
    ("API", 1.2, false),
    ("Status", 1.3, false),
    ("Prompt", 1.0, true),
    ("Output", 0.9, true),
    ("Cache hit", 1.0, true),
    ("TTFT", 1.0, true),
    ("Tok/s", 0.9, true),
    ("Tok/round", 1.0, true),
];

fn render_recent(
    ui: &mut Ui<'_>,
    snap: &TelemetrySnapshot,
    lang: Lang,
    actions: &mut Vec<OverviewAction>,
) {
    let p = FlyxPalette::from_ui(ui);
    let served = served_recent(snap);
    panel(ui).px(16).pt(20).pb(12).children(|ui| {
        // A narrow page leaves out the last columns first.
        let shown = match ui.available_width() {
            w if w < 620.0 => 6,
            w if w < 760.0 => 8,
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
        ui.column().w_fill().px(8).pb(4).children(|ui| {
            ui.column().w_fill().h(1).bg(p.border).children(|_| {});
        });
        for (i, r) in served.iter().take(RECENT_ROW_LIMIT).enumerate() {
            ui.key(("recent", r.id.as_deref().unwrap_or(""), i), |ui| {
                let line = ui.column().w_fill().px(8).h(36).justify_center().rounded(8);
                let (_, response) = line.hover(|s| s.bg(p.bg)).children_with_response(|ui| {
                    row(ui, &mut |ui, i, figure| match i {
                        2 => render_status(
                            ui,
                            lang,
                            &r.status,
                            r.cancel_reason.as_deref(),
                            r.error.as_deref(),
                        ),
                        _ => {
                            let align = if figure { Align::End } else { Align::Start };
                            let cell = ui.text(recent_cell(r, i)).text_size(13).tabular_nums(true);
                            let cell = if i == 0 { cell.muted() } else { cell };
                            cell.w_fill().text_align(align).truncate();
                        }
                    });
                });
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
        3 => fmt_u64(r.prompt_tokens.into()),
        4 => fmt_u64(r.output_tokens.into()),
        5 => cache_hit_pct(r).map_or_else(|| "-".to_owned(), |v| format!("{v:.1}%")),
        6 => secs(ttft_seconds(r)),
        7 => above_zero(r.decode_tok_s, 1),
        _ => above_zero(r.tokens_per_round, 2),
    }
}

/// The machine, the sessions and the engine, folded until asked for.
fn render_details(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    snap: &TelemetrySnapshot,
    open: &mut bool,
    actions: &mut Vec<OverviewAction>,
) {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    panel(ui).children(|ui| {
        let head = ui.row().w_fill().px(24).h(56).gap(12).items_center();
        let (_, response) = head.children_with_response(|ui| {
            ui.text(t(lang, "System and sessions")).text_size(15).font_semibold();
            ui.spacer();
            if let Some(device) = &snap.device {
                ui.text(short_device(&device.name)).text_size(13).muted().truncate();
            }
            let arrow = if *open { IconName::ChevronUp } else { IconName::ChevronDown };
            ui.icon(arrow).size(16).text_color(p.muted);
        });
        if response.hovered() {
            ui.set_cursor(CursorIcon::Pointer);
        }
        if response.clicked() {
            *open = !*open;
        }
        ui.reveal("details", *open).children(|ui, _| {
            ui.column().w_fill().px(24).pt(4).pb(24).gap(28).children(|ui| {
                render_system_strip(ui, state);
                ui.column().w_fill().h(1).bg(p.border).children(|_| {});
                let columns = if ui.available_width() < 720.0 { 1 } else { 3 };
                ui.grid_cols(columns).w_fill().gap_x(40).gap_y(28).children(|ui| {
                    render_sessions(ui, snap, lang, actions);
                    let notes = snap.model.memory.as_deref().unwrap_or("");
                    render_facts(ui, &t(lang, "Engine"), &engine_facts(snap, lang), notes);
                    render_facts(ui, &t(lang, "Device"), &device_facts(snap, lang), "");
                });
            });
        });
    });
}

/// `facts` under a title, and under them the parts of `notes`, a line each.
fn render_facts(ui: &mut Ui<'_>, title: &str, facts: &[(String, String)], notes: &str) {
    let p = FlyxPalette::from_ui(ui);
    ui.column().w_fill().gap(10).children(|ui| {
        ui.text(title).text_size(13).font_semibold();
        for (name, value) in facts {
            ui.row().w_fill().gap(16).justify_between().items_start().children(|ui| {
                ui.text(name).text_size(12.5).muted();
                let value = ui.text(value).text_size(12.5).tabular_nums(true);
                value.text_align(Align::End);
            });
        }
        for note in notes.split(" | ").filter(|note| !note.is_empty()) {
            ui.text(note).text_size(11.5).text_color(p.faint).w_fill();
        }
    });
}

fn render_sessions(
    ui: &mut Ui<'_>,
    snap: &TelemetrySnapshot,
    lang: Lang,
    actions: &mut Vec<OverviewAction>,
) {
    let p = FlyxPalette::from_ui(ui);
    let sessions = &snap.memory.sessions;
    let busy = display_phase(Some(snap)).is_busy_inference();
    ui.column().w_fill().gap(10).children(|ui| {
        ui.row().w_fill().justify_between().items_center().children(|ui| {
            ui.text(t(lang, "Sessions")).text_size(13).font_semibold();
            if let Some(most) = snap.model.max_sessions {
                let count = format!("{} of {most} on the GPU", sessions.len());
                ui.text(t(lang, &count)).text_size(12).text_color(p.faint);
            }
        });
        if sessions.is_empty() {
            ui.text(t(lang, "No conversation yet.")).text_size(12.5).muted();
        }
        for s in sessions {
            let active = busy && snap.state.session == Some(s.id);
            ui.key(("session", s.id), |ui| {
                render_session(ui, lang, s, snap.model.context.unwrap_or(0), active);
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

fn render_session(ui: &mut Ui<'_>, lang: Lang, s: &SessionSlotInfo, context: u32, active: bool) {
    let p = FlyxPalette::from_ui(ui);
    let room = if s.capacity > 0 { s.capacity } else { context };
    ui.column().w_fill().gap(5).children(|ui| {
        ui.row().w_fill().gap(8).items_center().children(|ui| {
            dot(ui, 6.0, if active { p.jade } else { p.mem_other });
            ui.text(format!("#{}", s.id)).text_size(12.5).tabular_nums(true);
            if let Some(key) = s.session_key.as_deref().filter(|key| !key.is_empty()) {
                ui.text(key).text_size(11.5).mono().text_color(p.faint).truncate();
            }
            ui.spacer();
            let used = format!("{} / {}", ktok(s.tokens.into()), ktok(room.into()));
            ui.text(used).text_size(12.5).tabular_nums(true);
        });
        render_meter(ui, p, f64::from(s.tokens) / f64::from(room.max(1)), 4.0);
        let held: Vec<String> = [("VRAM", s.device_bytes), ("RAM", s.host_bytes)]
            .iter()
            .filter(|(_, bytes)| *bytes > 0)
            .map(|(name, bytes)| format!("{} {}", t(lang, name), mem(*bytes)))
            .collect();
        if !held.is_empty() {
            let held = format!("KV · {}", held.join(" · "));
            ui.text(held).text_size(11.5).tabular_nums(true).text_color(p.faint);
        }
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
        say("GPU", Some(short_device(&d.name).to_owned()));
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
    say("Uptime", Some(secs(Some(snap.server.uptime_s))));
    say("Server", Some(snap.server.version.clone()));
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

fn compute_peak_decode(history: &TelemetryHistory, now_s: f64, span_secs: f64) -> Option<f64> {
    let t_start = (now_s - span_secs.max(1.0)).floor() as i64;
    let t_end = now_s.ceil() as i64;
    history
        .by_second
        .range(t_start..=t_end)
        .map(|(_, c)| c.out as f64)
        .filter(|&v| v > 0.0)
        .fold(None, |acc: Option<f64>, v| {
            Some(acc.map_or(v, |cur| cur.max(v)))
        })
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

fn compute_overall_cache_hit(
    snap: &TelemetrySnapshot,
    served: &[&RecentRequest],
) -> Option<f64> {
    if snap.totals.prompt_tokens > 0 {
        let frac = (snap.totals.reused_tokens as f64 / snap.totals.prompt_tokens as f64)
            .clamp(0.0, 1.0);
        return Some(frac * 100.0);
    }
    served.first().and_then(|r| cache_hit_pct(r))
}

fn build_throughput_series(
    history: &TelemetryHistory,
    now_s: f64,
    span_secs: f64,
    palette: FlyxPalette,
    lang: Lang,
) -> Vec<ChartSeries> {
    let t_start = (now_s - span_secs.max(1.0)).floor() as i64;
    let t_end = now_s.ceil() as i64;

    let mut decode_pts = Vec::new();
    let mut prefill_pts = Vec::new();
    for (&sec, c) in history.by_second.range(t_start..=t_end) {
        let t = sec as f64;
        decode_pts.push((t, c.out as f64));
        if let Some(p) = c.pre {
            prefill_pts.push((t, p as f64));
        }
    }

    vec![
        ChartSeries {
            label: t(lang, "Decode speed").into_owned(),
            unit: "",
            color: palette.chart,
            height: 144.0,
            min_top: 10.0,
            fixed_top: None,
            points: decode_pts,
        },
        ChartSeries {
            label: t(lang, "Prefill speed").into_owned(),
            unit: "",
            color: palette.chart_2,
            height: 56.0,
            min_top: 100.0,
            fixed_top: None,
            points: prefill_pts,
        },
    ]
}

fn build_spec_series(
    history: &TelemetryHistory,
    now_s: f64,
    span_secs: f64,
    max_width: Option<u32>,
    palette: FlyxPalette,
    lang: Lang,
) -> Vec<ChartSeries> {
    let t_start = (now_s - span_secs.max(1.0)).floor() as i64;
    let t_end = now_s.ceil() as i64;

    let mut tpr_pts = Vec::new();
    let mut acc_pts = Vec::new();
    for (&sec, c) in history.by_second.range(t_start..=t_end) {
        let t = sec as f64;
        if let Some(tpr) = c.tokens_per_round() {
            tpr_pts.push((t, tpr));
        }
        if let Some(acc) = c.acceptance() {
            acc_pts.push((t, acc));
        }
    }

    let min_tpr_top = (max_width.unwrap_or(1).saturating_add(1)).max(2) as f64;
    vec![
        ChartSeries {
            label: t(lang, "Tok/round").into_owned(),
            unit: "",
            color: palette.chart,
            height: 144.0,
            min_top: min_tpr_top,
            fixed_top: None,
            points: tpr_pts,
        },
        ChartSeries {
            label: t(lang, "Drafts accepted").into_owned(),
            unit: "%",
            color: palette.chart_2,
            height: 56.0,
            min_top: 100.0,
            fixed_top: Some(100.0),
            points: acc_pts,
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
    use crate::telemetry::{MachineSample, PerSecondCounters};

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
    fn chart_window_filters_throughput_and_spec_series() {
        let h = make_history();
        let pal = FlyxPalette::dark();

        // 60s window excludes sec=450 (which had a huge out=500 spike) and sec=900
        assert_eq!(compute_peak_decode(&h, 1000.0, 60.0), Some(100.0));
        // 10m window includes sec=450
        assert_eq!(compute_peak_decode(&h, 1000.0, 600.0), Some(500.0));

        let tp_60 = build_throughput_series(&h, 1000.0, 60.0, pal, Lang::En);
        assert_eq!(tp_60.len(), 2);
        assert_eq!(tp_60[0].points.len(), 4); // 950, 995, 998, 1000
        assert_eq!(tp_60[1].points.len(), 4);

        let tp_10m = build_throughput_series(&h, 1000.0, 600.0, pal, Lang::En);
        assert_eq!(tp_10m[0].points.len(), 6);

        let spec_60 = build_spec_series(&h, 1000.0, 60.0, Some(6), pal, Lang::En);
        assert_eq!(spec_60.len(), 2);
        assert!((spec_60[0].min_top - 7.0).abs() < 1e-6);
        // 1 + 30/10 = 4.0 tok/round, 30/40 = 75%
        assert!((spec_60[0].points[0].1 - 4.0).abs() < 1e-6);
        assert!((spec_60[1].points[0].1 - 75.0).abs() < 1e-6);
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
    fn computes_speeds_speculation_cache_and_engine_facts() {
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

        assert!((compute_overall_cache_hit(&snap, &served).unwrap() - 75.0).abs() < 1e-6);

        let facts = engine_facts(&snap, Lang::En);
        let fact = |name: &str| facts.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str());
        assert_eq!(fact("Context"), Some("65,536"));
        assert_eq!(fact("Drafter"), Some("dflash2 · nvfp4, up to 8"));
        assert!(fact("Paged in RAM").is_some());
    }

    #[test]
    fn now_summary_of_loading_unloaded_and_idle() {
        assert_eq!(ChartWindow::ALL.map(ChartWindow::span_secs), [60.0, 120.0, 600.0]);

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
