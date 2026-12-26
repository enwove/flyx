// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Overview page: first-visit hint banner, live activity / now strip, 4 summary
//! KPI cards, rolling telemetry charts (`60s` / `2m` / `10m`) for throughput,
//! speculative decoding, and hardware/bus utilization, the synchronized system
//! resource strip, clickable recent requests table, active sessions / context &
//! cache / weight plan card, and engine / device / host details.

use crate::api::types::{
    DeviceMemKind, LoadStateKind, LoadWant, RecentRequest, SessionSlotInfo, TelemetrySnapshot,
};
use crate::api::worker::WorkerCommand;
use crate::components::charts::{
    ChartSeries, TimeChartConfig, render_mem_bar, render_meter, render_time_chart,
};
use crate::components::hints::pending_connect;
use crate::components::system_strip::render_system_strip;
use crate::format::{
    MeterLevel, clock_hms, context_limit_summary, fetch_eta_secs, fmt_num, fmt_u64, gb, gib,
    gib_of, is_vram_error, ktok, mem, meter_level, now_unix_s, parse_vram_needed_bytes,
    rate_pair_bytes_s, secs, short_device,
};
use crate::i18n::{Lang, t, t_err};
use crate::state::{AppState, Tab};
use crate::telemetry::{
    DisplayPhase, MemorySplit, PhaseTone, TelemetryHistory, acceptance_pct, cache_hit_pct,
    display_phase, memory_of, prefill_rate, served_recent, ttft_seconds,
};
use crate::theme::FlyxPalette;
use cpui::{Align, Color, IconName, Rect, Sizing, Ui};
use std::cell::RefCell;

const OVERVIEW_HINT_KEY: &str = "overview";
const RECENT_ROW_LIMIT: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ChartWindow {
    Sec60,
    #[default]
    Min2,
    Min10,
}

impl ChartWindow {
    fn span_secs(self) -> f64 {
        match self {
            Self::Sec60 => 60.0,
            Self::Min2 => 120.0,
            Self::Min10 => 600.0,
        }
    }

    fn axis_start_label(self) -> &'static str {
        match self {
            Self::Sec60 => "-60s",
            Self::Min2 => "-2 min",
            Self::Min10 => "-10 min",
        }
    }

    fn aside_label(self) -> &'static str {
        match self {
            Self::Sec60 => "last 60 seconds",
            Self::Min2 => "last 2 minutes",
            Self::Min10 => "last 10 minutes",
        }
    }
}

#[derive(Debug, Default)]
struct OverviewLocalState {
    window: ChartWindow,
    hw_hover_t: Option<f64>,
}

thread_local! {
    static OVERVIEW_LOCAL: RefCell<OverviewLocalState> = RefCell::new(OverviewLocalState::default());
}

enum OverviewAction {
    OpenModelLibrary,
    OpenModelCurrent,
    OpenChat,
    OpenRequests,
    OpenRequestDetail(String),
    OpenIntegration,
    OpenLogs,
    OpenVramModal(DeviceMemKind, u64),
    CancelFetch,
    LoadRemembered(Box<LoadWant>),
    RetryTelemetry,
    StartLocalServer,
    DismissOverviewHint,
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
    OpenChat,
    OpenModel,
}

#[derive(Debug, Clone, PartialEq)]
struct NowSummary {
    segments: Vec<NowSegment>,
    side: String,
    progress_frac: Option<f64>,
    indeterminate: bool,
    load_failed_error: Option<String>,
    vram_oom_needed: Option<u64>,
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

#[derive(Debug, Clone, PartialEq)]
struct RequestStatusStyle {
    label: String,
    bg: Color,
    fg: Color,
    tooltip: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WeightPlanSummary {
    badge: Option<(String, bool)>,
    details: Vec<String>,
    memory_lines: Vec<String>,
}

/// Renders the Overview page.
pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    // Empty / Offline / Connecting state when no telemetry snapshot is available yet.
    if state.telemetry.is_none() {
        render_empty_or_connecting(ui, state, palette);
        return;
    }

    let mut actions: Vec<OverviewAction> = Vec::new();
    let avail = ui.available_width();

    // Load local chart window & hardware chart hover timestamp.
    let (mut window, mut hw_hover_t) = OVERVIEW_LOCAL.with(|cell| {
        let s = cell.borrow();
        (s.window, s.hw_hover_t)
    });

    ui.column().w_fill().gap(14).children(|ui| {
        // 1. First-visit Overview hint banner (dismissible & persisted in hints_closed).
        if !state.hints_closed.contains(OVERVIEW_HINT_KEY) && state.notice.is_none() {
            render_overview_hint_banner(ui, state, palette, &mut actions);
        }

        // Snapshot cloned only via reference where safe; clone small derived views
        // so we can pass `&mut state.overview.*_hover_t` cleanly.
        let snap = state.telemetry.clone().expect("checked is_some above");
        let phase = display_phase(Some(&snap));
        let served = served_recent(&snap);
        let mem_summary = memory_of(&snap);
        let can_connect = pending_connect(state);

        // 2. Live Activity / Now Strip.
        render_now_strip(ui, &snap, phase, state.offline, can_connect, lang, palette, &mut actions);

        // 3. 4 Summary KPI Cards (responsive 4 / 2 / 1 columns).
        let now_s = if snap.sampled_at > 0.0 {
            snap.sampled_at
        } else {
            now_unix_s()
        };
        render_kpi_cards(
            ui,
            &snap,
            phase,
            &served,
            mem_summary,
            &state.history,
            state.last_poll_delta.sys_cpu_pct,
            state.last_poll_delta.disk_read_bytes_s,
            state.last_poll_delta.disk_write_bytes_s,
            now_s,
            window,
            avail,
            lang,
            palette,
            &mut actions,
        );

        // 4. Live Rolling Telemetry Charts (Throughput + Speculative + Hardware & Bus).
        render_telemetry_charts(
            ui,
            &snap,
            phase,
            &served,
            &state.history,
            now_s,
            avail,
            lang,
            palette,
            &mut window,
            &mut state.overview.throughput_hover_t,
            &mut state.overview.spec_hover_t,
            &mut hw_hover_t,
        );

        // 5. Synchronized 6-tile System Resource Strip (reusing components::system_strip).
        render_system_strip(ui, state);

        // 6. Recent Requests Table + Active Sessions / Context & Cache Card.
        render_requests_and_sessions(
            ui,
            &snap,
            phase,
            &served,
            avail,
            lang,
            palette,
            &mut actions,
        );

        // 7. Engine + Device + Host Summary Row (full overview.js parity).
        render_engine_device_host(ui, &snap, mem_summary, avail, lang, palette, &mut actions);
    });

    // Save local chart state.
    OVERVIEW_LOCAL.with(|cell| {
        let mut s = cell.borrow_mut();
        s.window = window;
        s.hw_hover_t = hw_hover_t;
    });

    // Execute queued UI actions against AppState.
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
        OverviewAction::OpenLogs => state.switch_tab(Tab::Logs),
        OverviewAction::OpenVramModal(kind, need) => state.open_vram_modal(kind, need),
        OverviewAction::CancelFetch => state.send_cmd(WorkerCommand::CancelFetch),
        OverviewAction::LoadRemembered(want) => {
            state.send_cmd(WorkerCommand::LoadModel { want: *want });
            state.open_model_current();
        }
        OverviewAction::RetryTelemetry => state.send_cmd(WorkerCommand::NudgeTelemetry),
        OverviewAction::StartLocalServer => state.start_local_server_requested = true,
        OverviewAction::DismissOverviewHint => state.dismiss_hint(OVERVIEW_HINT_KEY.to_owned()),
    }
}

// ============================================================================
// 0. Empty / Offline / Connecting State
// ============================================================================

fn render_empty_or_connecting(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    let lang = state.lang;
    let offline = state.offline;
    let is_loopback = state.is_loopback_server();
    let local_running = state.local_server_running;
    let server_url = state.server_url.clone();
    let spawn_status = state.server_spawn_status.clone();
    let mut actions = Vec::new();

    ui.column().w_fill().gap(14).children(|ui| {
        // Compact connecting / offline now strip matching overview.js.
        ui.row()
            .w_fill()
            .px(14)
            .py(10)
            .gap(10)
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .items_center()
            .children(|ui| {
                let (label, bg, fg, dot) = if offline {
                    (t(lang, "Offline"), palette.bad_bg(), palette.bad, palette.bad)
                } else {
                    (
                        t(lang, DisplayPhase::Connecting.label()),
                        palette.surface_2,
                        palette.muted,
                        palette.faint,
                    )
                };
                render_phase_pill(ui, &label, bg, fg, dot);
                ui.text(if offline {
                    t(lang, "The server does not answer: stopped, or restarting.")
                } else {
                    t(lang, "Waiting for live telemetry from flyx-server…")
                })
                .muted()
                .w_fill();
                if !offline {
                    ui.spinner().size(14);
                }
            });

        // Clean empty/offline card with Retry & Start Local Server actions.
        ui.column()
            .w_fill()
            .max_w(640)
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(20)
            .gap(12)
            .children(|ui| {
                ui.row().gap(10).items_center().children(|ui| {
                    ui.icon(if offline {
                        IconName::WifiOff
                    } else {
                        IconName::Server
                    })
                    .size(20)
                    .text_color(if offline { palette.bad } else { palette.accent });
                    ui.heading(if offline {
                        t(lang, "Server offline")
                    } else {
                        t(lang, "Connecting to flyx-server")
                    });
                });

                ui.text(if offline {
                    t(
                        lang,
                        "Could not reach flyx-server. Retry the connection, check the server address, or start a local server.",
                    )
                } else {
                    t(
                        lang,
                        "Polling telemetry from the configured server. Live throughput, hardware metrics, sessions, and recent requests will appear automatically.",
                    )
                })
                .muted()
                .w_fill();

                ui.row()
                    .px(10)
                    .py(6)
                    .gap(8)
                    .bg(palette.bg)
                    .border(1, palette.border)
                    .rounded(6)
                    .items_center()
                    .children(|ui| {
                        ui.text(t(lang, "Endpoint")).text_sm().muted();
                        ui.text(&server_url).text_sm().mono().selectable();
                    });

                if let Some(ref msg) = spawn_status {
                    ui.text(msg).text_sm().muted().w_fill();
                }

                ui.row().gap(8).items_center().children(|ui| {
                    if ui
                        .button(t(lang, "Retry"))
                        .outline()
                        .small()
                        .icon(IconName::Refresh)
                        .clicked()
                    {
                        actions.push(OverviewAction::RetryTelemetry);
                    }
                    if is_loopback
                        && ui
                            .button(t(lang, "Start local flyx serve"))
                            .primary()
                            .small()
                            .icon(IconName::Play)
                            .disabled(local_running)
                            .clicked()
                    {
                        actions.push(OverviewAction::StartLocalServer);
                    }
                });
            });
    });

    for act in actions {
        apply_action(state, act);
    }
}

// ============================================================================
// 1. First-Visit Overview Hint Banner
// ============================================================================

fn render_overview_hint_banner(
    ui: &mut Ui<'_>,
    state: &AppState,
    palette: FlyxPalette,
    actions: &mut Vec<OverviewAction>,
) {
    let lang = state.lang;
    let model_loaded = state
        .telemetry
        .as_ref()
        .is_some_and(|tm| tm.model.loaded && tm.model.id.as_deref().is_some_and(|s| !s.is_empty()));

    ui.row()
        .w_fill()
        .px(14)
        .py(10)
        .gap(12)
        .bg(palette.ok_bg())
        .border(1, palette.hint_ok_border())
        .rounded(8)
        .items_center()
        .children(|ui| {
            ui.icon(IconName::Sparkle).size(18).text_color(palette.ok);
            ui.column().w_fill().gap(2).children(|ui| {
                ui.text(t(lang, "Live server overview"))
                    .font_semibold()
                    .w_fill();
                ui.text(t(
                    lang,
                    "Track live decoding speed, speculative acceptance, GPU/CPU hardware, active sessions, and recent requests. Click VRAM or RAM to inspect apps, or click any request row to open its details.",
                ))
                .text_sm()
                .muted()
                .w_fill();
            });
            ui.row().gap(6).items_center().children(|ui| {
                if model_loaded {
                    if ui
                        .button(t(lang, "Open Chat"))
                        .outline()
                        .small()
                        .icon(IconName::MessageSquare)
                        .clicked()
                    {
                        actions.push(OverviewAction::OpenChat);
                    }
                } else if ui
                    .button(t(lang, "Browse models"))
                    .primary()
                    .small()
                    .icon(IconName::Layers)
                    .clicked()
                {
                    actions.push(OverviewAction::OpenModelLibrary);
                }

                if ui
                    .button(t(lang, "Dismiss"))
                    .ghost()
                    .small()
                    .icon(IconName::Close)
                    .icon_only()
                    .tooltip(t(lang, "Dismiss"))
                    .clicked()
                {
                    actions.push(OverviewAction::DismissOverviewHint);
                }
            });
        });
}

// ============================================================================
// 2. Live Activity / Now Strip
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn render_now_strip(
    ui: &mut Ui<'_>,
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    offline: bool,
    can_connect: bool,
    lang: Lang,
    palette: FlyxPalette,
    actions: &mut Vec<OverviewAction>,
) {
    let summary = build_now_summary(snap, phase, lang, can_connect);
    let (badge_bg, badge_fg, dot_col) = if offline {
        (palette.bad_bg(), palette.bad, palette.bad)
    } else {
        phase_badge_colors(phase, palette)
    };
    let badge_label = if offline {
        t(lang, "Offline")
    } else {
        t(lang, phase.label())
    };

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .overflow_hidden()
        .children(|ui| {
            ui.row()
                .w_fill()
                .px(16)
                .py(12)
                .gap(12)
                .items_center()
                .children(|ui| {
                    render_phase_pill(ui, &badge_label, badge_bg, badge_fg, dot_col);

                    // Live activity sentence with bold figures & red error highlight
                    ui.column().w_fill().children(|ui| {
                        let segments = summary.segments.clone();
                        ui.rich_text::<()>(move |rt| {
                            for seg in &segments {
                                match seg {
                                    NowSegment::Plain(s) => {
                                        rt.text(s);
                                    }
                                    NowSegment::Bold(s) => {
                                        rt.bold(s).tabular_nums(true);
                                    }
                                    NowSegment::Error(s) => {
                                        rt.text(s).text_color(palette.bad).font_bold();
                                    }
                                }
                            }
                        })
                        .w_fill();
                    });

                    // Right side metrics & contextual action buttons
                    ui.row().gap(8).items_center().children(|ui| {
                        if !summary.side.is_empty() {
                            ui.text(&summary.side)
                                .text_sm()
                                .mono()
                                .muted()
                                .tabular_nums(true);
                        }

                        for (btn_idx, btn) in summary.buttons.iter().enumerate() {
                            ui.key(("now-btn", btn_idx, std::mem::discriminant(btn)), |ui| {
                                match btn {
                                    NowButton::CancelFetch => {
                                        if ui
                                            .button(t(lang, "Cancel"))
                                            .danger()
                                            .small()
                                            .icon(IconName::Stop)
                                            .clicked()
                                        {
                                            actions.push(OverviewAction::CancelFetch);
                                        }
                                    }
                                    NowButton::ManageVram(need) => {
                                        if ui
                                            .button(t(lang, "Manage VRAM"))
                                            .primary()
                                            .small()
                                            .clicked()
                                        {
                                            actions.push(OverviewAction::OpenVramModal(
                                                DeviceMemKind::Vram,
                                                *need,
                                            ));
                                        }
                                    }
                                    NowButton::ViewDetails => {
                                        if ui
                                            .button(t(lang, "View details"))
                                            .outline()
                                            .small()
                                            .clicked()
                                        {
                                            actions.push(OverviewAction::OpenModelCurrent);
                                        }
                                    }
                                    NowButton::ViewLogs => {
                                        if ui.button(t(lang, "Logs")).ghost().small().clicked() {
                                            actions.push(OverviewAction::OpenLogs);
                                        }
                                    }
                                    NowButton::ReloadRemembered(want) => {
                                        if ui
                                            .button(t(lang, "Reload"))
                                            .primary()
                                            .small()
                                            .icon(IconName::Refresh)
                                            .clicked()
                                        {
                                            actions.push(OverviewAction::LoadRemembered(
                                                want.clone(),
                                            ));
                                        }
                                    }
                                    NowButton::ExploreLibrary => {
                                        let is_primary = !summary
                                            .buttons
                                            .iter()
                                            .any(|b| matches!(b, NowButton::ReloadRemembered(_)));
                                        let clicked = if is_primary {
                                            ui.button(t(lang, "Explore the model library"))
                                                .primary()
                                                .small()
                                                .clicked()
                                        } else {
                                            ui.button(t(lang, "Explore the model library"))
                                                .outline()
                                                .small()
                                                .clicked()
                                        };
                                        if clicked {
                                            actions.push(OverviewAction::OpenModelLibrary);
                                        }
                                    }
                                    NowButton::ViewRequest(req_id) => {
                                        if ui
                                            .button(t(lang, "View request"))
                                            .outline()
                                            .small()
                                            .clicked()
                                        {
                                            if let Some(id) = req_id {
                                                actions.push(OverviewAction::OpenRequestDetail(
                                                    id.clone(),
                                                ));
                                            } else {
                                                actions.push(OverviewAction::OpenRequests);
                                            }
                                        }
                                    }
                                    NowButton::SetUpClient => {
                                        if ui
                                            .button(format!("{} →", t(lang, "Set up a client")))
                                            .primary()
                                            .small()
                                            .clicked()
                                        {
                                            actions.push(OverviewAction::OpenIntegration);
                                        }
                                    }
                                    NowButton::OpenChat => {
                                        if ui
                                            .button(t(lang, "Chat"))
                                            .outline()
                                            .small()
                                            .icon(IconName::MessageSquare)
                                            .clicked()
                                        {
                                            actions.push(OverviewAction::OpenChat);
                                        }
                                    }
                                    NowButton::OpenModel => {
                                        if ui
                                            .button(t(lang, "Model"))
                                            .ghost()
                                            .small()
                                            .icon(IconName::Layers)
                                            .clicked()
                                        {
                                            actions.push(OverviewAction::OpenModelCurrent);
                                        }
                                    }
                                }
                            });
                        }
                    });
                });

            // Optional prominent load-failed error banner with VRAM OOM recovery button.
            if let Some(ref err_msg) = summary.load_failed_error {
                ui.row()
                    .w_fill()
                    .px(16)
                    .py(10)
                    .gap(10)
                    .bg(palette.hint_bad_bg())
                    .border(1, palette.hint_bad_border())
                    .items_center()
                    .children(|ui| {
                        ui.icon(IconName::Alert).size(16).text_color(palette.bad);
                        ui.text(err_msg)
                            .text_sm()
                            .text_color(palette.bad)
                            .w_fill()
                            .selectable();
                        if let Some(need) = summary.vram_oom_needed
                            && ui
                                .button(t(lang, "Inspect VRAM apps"))
                                .outline()
                                .small()
                                .clicked()
                        {
                            actions.push(OverviewAction::OpenVramModal(DeviceMemKind::Vram, need));
                        }
                    });
            }

            // Bottom full-bleed progress bar (determinate or indeterminate).
            if let Some(frac) = summary.progress_frac {
                let bar_color = if phase == DisplayPhase::Fetching {
                    palette.warn
                } else {
                    palette.accent
                };
                render_strip_progress_bar(ui, palette, frac, bar_color);
            } else if summary.indeterminate {
                ui.progress(None::<f64>).w_fill();
            } else {
                // Hairline track keeping strip geometry uniform with overview.js `.now .bar`.
                render_strip_progress_bar(ui, palette, 0.0, palette.accent);
            }
        });
}

fn render_phase_pill(ui: &mut Ui<'_>, label: &str, bg: Color, fg: Color, dot: Color) {
    ui.row()
        .px(8)
        .py(3)
        .gap(6)
        .bg(bg)
        .rounded(4)
        .items_center()
        .children(|ui| {
            ui.canvas(7, 7).paint(move |p| {
                let (w, h) = p.size();
                if w <= 1.0 || h <= 1.0 {
                    return;
                }
                let r = w.min(h) * 0.5;
                p.rounded(Rect::new(0.0, 0.0, r * 2.0, r * 2.0), r, dot);
            });
            ui.text(label).text_sm().font_semibold().text_color(fg);
        });
}

fn render_strip_progress_bar(ui: &mut Ui<'_>, palette: FlyxPalette, frac: f64, fill: Color) {
    let clamped = if frac.is_finite() {
        frac.clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    ui.canvas(Sizing::FILL, 3.0).paint(move |p| {
        let (w, h) = p.size();
        if w <= 1.0 || h <= 1.0 {
            return;
        }
        p.rect(Rect::new(0.0, 0.0, w, h), palette.surface_2);
        if clamped > 0.001 {
            p.rect(Rect::new(0.0, 0.0, (w * clamped).max(2.0), h), fill);
        }
    });
}

fn phase_badge_colors(phase: DisplayPhase, palette: FlyxPalette) -> (Color, Color, Color) {
    match phase.tone() {
        PhaseTone::Ok => (palette.ok_bg(), palette.ok, palette.jade),
        PhaseTone::Warn => (palette.warn_bg(), palette.warn, palette.warn),
        PhaseTone::Bad => (palette.bad_bg(), palette.bad, palette.bad),
        PhaseTone::Neutral => (palette.surface_2, palette.muted, palette.faint),
    }
}

fn build_now_summary(
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    lang: Lang,
    can_connect: bool,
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
    let mut vram_oom_needed: Option<u64> = None;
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
                    segments.push(NowSegment::Plain(format!(
                        ", {} {}",
                        fmt_u64(reused as u64),
                        t(lang, "reused")
                    )));
                }
            } else {
                indeterminate = true;
                segments.push(NowSegment::Plain(
                    t(lang, "Reading the prompt…").into_owned(),
                ));
            }
            if let Some(ps) = st.prefill_tok_s.filter(|&v| v.is_finite() && v > 0.0) {
                side.push(format!("{} tok/s", fmt_num(Some(ps), 0)));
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
            if snap.rates.decode_tok_s.is_finite() && snap.rates.decode_tok_s > 0.0 {
                side.push(format!("{} tok/s", fmt_num(Some(snap.rates.decode_tok_s), 1)));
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
                side.push(format!("{} of {} GB", gb(p.done), gb(p.total)));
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
                    segments.push(NowSegment::Plain(t(lang, "Failed to load ").into_owned()));
                    segments.push(NowSegment::Bold(target.to_owned()));
                } else {
                    segments.push(NowSegment::Error(t(lang, "Model load failed").into_owned()));
                }
                load_failed_error = Some(localized);
                if is_vram_error(Some(raw_err)) {
                    let need = parse_vram_needed_bytes(Some(raw_err));
                    vram_oom_needed = Some(need);
                    buttons.push(NowButton::ManageVram(need));
                }
                buttons.push(NowButton::ViewDetails);
                buttons.push(NowButton::ViewLogs);
            } else {
                segments.push(NowSegment::Plain(
                    t(lang, "No model loaded. Choose one under Model.").into_owned(),
                ));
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
            buttons.push(NowButton::OpenModel);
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
                    side.push(format!("at {}", clock_hms(last.finished_at)));
                    buttons.push(NowButton::ViewRequest(last.id.clone()));
                } else {
                    side.push(format!("last one finished {}", clock_hms(last.finished_at)));
                    if can_connect {
                        buttons.push(NowButton::SetUpClient);
                    }
                    buttons.push(NowButton::OpenChat);
                    buttons.push(NowButton::OpenModel);
                }
            } else {
                if can_connect {
                    buttons.push(NowButton::SetUpClient);
                }
                buttons.push(NowButton::OpenChat);
                buttons.push(NowButton::OpenModel);
            }
        }
    }

    if let Some(label) = st.label.as_deref().filter(|s| !s.is_empty()) {
        if let Some(sess) = st.session {
            segments.push(NowSegment::Plain(format!(
                "  ·  {label}, {} {sess}",
                t(lang, "session")
            )));
        } else {
            segments.push(NowSegment::Plain(format!("  ·  {label}")));
        }
        if let Some(el) = st.elapsed_s {
            side.push(secs(Some(el)));
        }
    }
    if st.queued > 0 {
        side.push(format!("{} {}", st.queued, t(lang, "queued")));
    }

    NowSummary {
        segments,
        side: side.join(" · "),
        progress_frac,
        indeterminate,
        load_failed_error,
        vram_oom_needed,
        buttons,
    }
}

// ============================================================================
// 3. 4 Summary KPI Cards
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn render_kpi_cards(
    ui: &mut Ui<'_>,
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    served: &[&RecentRequest],
    mem_summary: crate::telemetry::MemorySummary,
    history: &TelemetryHistory,
    sys_cpu_pct: Option<f64>,
    disk_read_bytes_s: Option<f64>,
    disk_write_bytes_s: Option<f64>,
    now_s: f64,
    window: ChartWindow,
    avail: f32,
    lang: Lang,
    palette: FlyxPalette,
    actions: &mut Vec<OverviewAction>,
) {
    let cols = if avail >= 920.0 {
        4
    } else if avail >= 520.0 {
        2
    } else {
        1
    };

    let speeds = compute_speeds(snap, phase, served);
    let peak_decode = compute_peak_decode(history, now_s, window.span_secs());
    let spec = compute_speculation(snap, phase, served);
    let cache_hit = compute_overall_cache_hit(snap, served);
    let (ctx_used, ctx_cap, ctx_frac) = compute_context_usage(snap);

    ui.grid_cols(cols).w_fill().gap(12).items_stretch().children(|ui| {
        // Card 1: Throughput
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(14)
            .gap(8)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .children(|ui| {
                        ui.text(t(lang, "Throughput")).text_sm().font_semibold();
                        let active_total = snap.state.running + snap.state.queued;
                        let (pill_txt, pill_bg, pill_fg) = if snap.state.running > 0 {
                            (
                                format!("{} active · {} q", snap.state.running, snap.state.queued),
                                palette.ok_bg(),
                                palette.ok,
                            )
                        } else if active_total > 0 {
                            (
                                format!("{} queued", snap.state.queued),
                                palette.warn_bg(),
                                palette.warn,
                            )
                        } else {
                            (t(lang, "Idle").into_owned(), palette.surface_2, palette.muted)
                        };
                        ui.row().px(6).py(2).bg(pill_bg).rounded(4).children(|ui| {
                            ui.text(pill_txt)
                                .text_size(11.0)
                                .mono()
                                .font_medium()
                                .text_color(pill_fg);
                        });
                    });

                ui.row().gap(6).items_baseline().children(|ui| {
                    ui.text(fmt_num(speeds.decode, 1))
                        .text_size(26.0)
                        .mono()
                        .font_semibold()
                        .tabular_nums(true);
                    ui.text("tok/s").text_sm().muted();
                });

                ui.column().w_fill().gap(3).children(|ui| {
                    ui.row()
                        .w_fill()
                        .justify_between()
                        .items_center()
                        .children(|ui| {
                            ui.text(format!("{} ({})", t(lang, "Peak"), window.aside_label()))
                                .text_size(11.5)
                                .muted();
                            ui.text(format!("{} tok/s", fmt_num(peak_decode, 0)))
                                .text_size(11.5)
                                .mono()
                                .tabular_nums(true);
                        });
                    ui.row()
                        .w_fill()
                        .justify_between()
                        .items_center()
                        .children(|ui| {
                            ui.text(t(lang, "Prefill")).text_size(11.5).muted();
                            ui.text(format!("{} tok/s", fmt_num(speeds.prefill, 0)))
                                .text_size(11.5)
                                .mono()
                                .tabular_nums(true);
                        });
                    ui.row()
                        .w_fill()
                        .justify_between()
                        .items_center()
                        .children(|ui| {
                            ui.text(t(lang, "Running / queued")).text_size(11.5).muted();
                            ui.text(format!("{} / {}", snap.state.running, snap.state.queued))
                                .text_size(11.5)
                                .mono()
                                .tabular_nums(true);
                        });
                });
            });

        // Card 2: VRAM (clickable -> VramModal::Vram)
        let dev_short = snap
            .model
            .device
            .as_deref()
            .or_else(|| snap.device.as_ref().map(|d| d.name.as_str()))
            .map(short_device)
            .filter(|s| !s.is_empty())
            .unwrap_or("No GPU");
        let (_, vram_resp) = ui
            .column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(14)
            .gap(8)
            .when(mem_summary.vram.is_some(), |c| {
                c.hover(|s| s.border(1, palette.accent))
            })
            .children_with_response(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .gap(6)
                    .children(|ui| {
                        ui.row().gap(4).items_center().children(|ui| {
                            ui.text(t(lang, "VRAM")).text_sm().font_semibold();
                            if mem_summary.vram.is_some() {
                                ui.icon(IconName::ChevronRight)
                                    .size(12)
                                    .text_color(palette.muted);
                            }
                        });
                        ui.text(dev_short).text_size(11.5).muted().truncate();
                    });

                if let Some(vram) = mem_summary.vram {
                    let frac = vram.used as f64 / vram.total.max(1) as f64;
                    let pct_color = meter_level_color(meter_level(frac), palette);
                    ui.row()
                        .w_fill()
                        .justify_between()
                        .items_baseline()
                        .children(|ui| {
                            ui.row().gap(4).items_baseline().children(|ui| {
                                ui.text(gib_of(vram.used))
                                    .text_size(26.0)
                                    .mono()
                                    .font_semibold()
                                    .tabular_nums(true);
                                ui.text(format!("/ {} GiB", gib_of(vram.total)))
                                    .text_sm()
                                    .mono()
                                    .muted();
                            });
                            ui.text(format!("{:.0}%", (frac * 100.0).clamp(0.0, 100.0)))
                                .text_sm()
                                .mono()
                                .font_semibold()
                                .text_color(pct_color);
                        });

                    render_level_mem_bar(ui, palette, vram, 8.0);

                    ui.column().w_fill().gap(2).children(|ui| {
                        ui.text(format!(
                            "FLYX {} · {} {}",
                            mem(vram.own),
                            t(lang, "others"),
                            mem(vram.others)
                        ))
                        .text_size(11.5)
                        .muted()
                        .truncate();

                        if let Some(ref d) = snap.device {
                            let gpu_line = format!(
                                "GPU {}% · {}°C · {}W",
                                fmt_num(d.util, 0),
                                fmt_num(d.temp_c, 0),
                                fmt_num(d.power_w, 0)
                            );
                            ui.text(gpu_line).text_size(11.5).mono().muted().truncate();
                        }
                    });
                } else {
                    ui.text("-").text_size(26.0).mono().muted();
                    ui.text(t(lang, "No GPU memory figures"))
                        .text_size(11.5)
                        .muted();
                }
            });
        if mem_summary.vram.is_some() {
            ui.tooltip(&vram_resp, t(lang, "Inspect and close apps using VRAM"));
            if vram_resp.clicked() {
                actions.push(OverviewAction::OpenVramModal(DeviceMemKind::Vram, 0));
            }
        }

        // Card 3: RAM (clickable -> VramModal::Ram)
        let (_, ram_resp) = ui
            .column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(14)
            .gap(8)
            .when(mem_summary.ram.is_some(), |c| {
                c.hover(|s| s.border(1, palette.accent))
            })
            .children_with_response(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .gap(6)
                    .children(|ui| {
                        ui.row().gap(4).items_center().children(|ui| {
                            ui.text(t(lang, "RAM")).text_sm().font_semibold();
                            if mem_summary.ram.is_some() {
                                ui.icon(IconName::ChevronRight)
                                    .size(12)
                                    .text_color(palette.muted);
                            }
                        });
                        let cpus = snap.system.cpus.max(1);
                        ui.text(format!("{cpus} cores")).text_size(11.5).mono().muted();
                    });

                if let Some(ram) = mem_summary.ram {
                    let frac = ram.used as f64 / ram.total.max(1) as f64;
                    let pct_color = meter_level_color(meter_level(frac), palette);
                    ui.row()
                        .w_fill()
                        .justify_between()
                        .items_baseline()
                        .children(|ui| {
                            ui.row().gap(4).items_baseline().children(|ui| {
                                ui.text(gib_of(ram.used))
                                    .text_size(26.0)
                                    .mono()
                                    .font_semibold()
                                    .tabular_nums(true);
                                ui.text(format!("/ {} GiB", gib_of(ram.total)))
                                    .text_sm()
                                    .mono()
                                    .muted();
                            });
                            ui.text(format!("{:.0}%", (frac * 100.0).clamp(0.0, 100.0)))
                                .text_sm()
                                .mono()
                                .font_semibold()
                                .text_color(pct_color);
                        });

                    render_level_mem_bar(ui, palette, ram, 8.0);

                    ui.column().w_fill().gap(2).children(|ui| {
                        ui.text(format!(
                            "FLYX {} · {} {}",
                            mem(ram.own),
                            t(lang, "others"),
                            mem(ram.others)
                        ))
                        .text_size(11.5)
                        .muted()
                        .truncate();

                        let disk_line = format_cpu_disk_line(
                            sys_cpu_pct,
                            disk_read_bytes_s,
                            disk_write_bytes_s,
                        );
                        ui.text(disk_line).text_size(11.5).mono().muted().truncate();
                    });
                } else {
                    ui.text("-").text_size(26.0).mono().muted();
                    ui.text(t(lang, "No host memory figures"))
                        .text_size(11.5)
                        .muted();
                }
            });
        if mem_summary.ram.is_some() {
            ui.tooltip(&ram_resp, t(lang, "Inspect and close apps using RAM"));
            if ram_resp.clicked() {
                actions.push(OverviewAction::OpenVramModal(DeviceMemKind::Ram, 0));
            }
        }

        // Card 4: Speculation & Efficiency
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(14)
            .gap(8)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .gap(6)
                    .children(|ui| {
                        ui.text(t(lang, "Speculation")).text_sm().font_semibold();
                        let drafter_tag = snap
                            .model
                            .active_drafter()
                            .map(|d| d.to_owned())
                            .unwrap_or_else(|| t(lang, "no drafter").into_owned());
                        ui.text(drafter_tag)
                            .text_size(11.5)
                            .mono()
                            .muted()
                            .truncate();
                    });

                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_baseline()
                    .children(|ui| {
                        ui.row().gap(4).items_baseline().children(|ui| {
                            ui.text(fmt_num(spec.tokens_per_round, 2))
                                .text_size(26.0)
                                .mono()
                                .font_semibold()
                                .tabular_nums(true);
                            ui.text("tok/rnd").text_sm().muted();
                        });
                        let acc_txt = spec
                            .acceptance_pct
                            .map(|v| format!("{}% acc", fmt_num(Some(v), 0)))
                            .unwrap_or_else(|| "-% acc".to_owned());
                        ui.text(acc_txt)
                            .text_sm()
                            .mono()
                            .font_medium()
                            .text_color(palette.chart_2);
                    });

                render_meter(ui, palette, ctx_frac, 6.0);

                ui.column().w_fill().gap(2).children(|ui| {
                    ui.row()
                        .w_fill()
                        .justify_between()
                        .items_center()
                        .children(|ui| {
                            ui.text(t(lang, "KV cache hit")).text_size(11.5).muted();
                            let hit_txt = cache_hit
                                .map(|v| format!("{}%", fmt_num(Some(v), 1)))
                                .unwrap_or_else(|| "-".to_owned());
                            ui.text(hit_txt)
                                .text_size(11.5)
                                .mono()
                                .tabular_nums(true);
                        });
                    ui.row()
                        .w_fill()
                        .justify_between()
                        .items_center()
                        .children(|ui| {
                            ui.text(t(lang, "Context")).text_size(11.5).muted();
                            let ctx_txt = if ctx_cap > 0 {
                                format!("{} / {}", ktok(ctx_used as u64), ktok(ctx_cap as u64))
                            } else {
                                "-".to_owned()
                            };
                            ui.text(ctx_txt)
                                .text_size(11.5)
                                .mono()
                                .tabular_nums(true);
                        });
                });
            });
    });
}

fn meter_level_color(level: MeterLevel, palette: FlyxPalette) -> Color {
    match level {
        MeterLevel::Normal => palette.accent,
        MeterLevel::Warn => palette.warn,
        MeterLevel::Hot => palette.bad,
    }
}

/// Stacked own + others memory bar whose `own` segment adopts `MeterLevel` coloring
/// when overall memory pressure enters warning (> 85%) or hot (> 95%) thresholds.
fn render_level_mem_bar(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    split: MemorySplit,
    height: f32,
) {
    let total = split.total.max(1) as f64;
    let used_frac = (split.used as f64 / total).clamp(0.0, 1.0);
    let own_frac = (split.own as f64 / total).clamp(0.0, 1.0) as f32;
    let oth_frac = (split.others as f64 / total).clamp(0.0, (1.0 - own_frac as f64).max(0.0)) as f32;
    let own_color = match meter_level(used_frac) {
        MeterLevel::Normal => palette.mem_own,
        MeterLevel::Warn => palette.warn,
        MeterLevel::Hot => palette.bad,
    };

    ui.canvas(Sizing::FILL, height).paint(move |p| {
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
            p.rounded(Rect::new(cursor, 0.0, seg_w, h), r, own_color);
            cursor += seg_w + gap;
        }
        if oth_frac > 0.002 && cursor < w {
            let seg_w = (w * oth_frac).max(2.0).min(w - cursor);
            p.rounded(Rect::new(cursor, 0.0, seg_w, h), r, palette.mem_other);
        }
    });
}

// ============================================================================
// 4. Live Rolling Telemetry Charts (Throughput, Speculative, Hardware & Bus)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn render_telemetry_charts(
    ui: &mut Ui<'_>,
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    served: &[&RecentRequest],
    history: &TelemetryHistory,
    now_s: f64,
    avail: f32,
    lang: Lang,
    palette: FlyxPalette,
    window: &mut ChartWindow,
    throughput_hover_t: &mut Option<f64>,
    spec_hover_t: &mut Option<f64>,
    hw_hover_t: &mut Option<f64>,
) {
    let span_secs = window.span_secs();
    let speeds = compute_speeds(snap, phase, served);
    let spec = compute_speculation(snap, phase, served);
    let throughput_series = build_throughput_series(history, now_s, span_secs, palette);
    let spec_series = build_spec_series(history, now_s, span_secs, snap.model.max_width, palette);

    let has_device = snap.device.is_some();
    let (hw_series, has_pcie_axis) =
        build_hardware_series(history, now_s, span_secs, has_device, palette);

    // Window toolbar row shared across rolling telemetry charts.
    ui.row()
        .w_fill()
        .justify_between()
        .items_center()
        .children(|ui| {
            ui.row().gap(8).items_center().children(|ui| {
                ui.text(t(lang, "Live telemetry")).font_semibold();
                ui.text(t(lang, window.aside_label())).text_sm().muted();
            });
            ui.segmented(window).small().children(|g| {
                g.item(ChartWindow::Sec60, "60s");
                g.item(ChartWindow::Min2, "2m");
                g.item(ChartWindow::Min10, "10m");
            });
        });

    let tp_cfg = TimeChartConfig {
        span_secs,
        now_secs: now_s,
        height: 196.0,
        gap_break_secs: 1.5,
        left_unit: String::new(),
        right_unit: String::new(),
        span_label: window.axis_start_label().to_owned(),
    };

    let spec_cfg = TimeChartConfig {
        span_secs,
        now_secs: now_s,
        height: 196.0,
        gap_break_secs: 1.5,
        left_unit: String::new(),
        right_unit: "%".to_owned(),
        span_label: window.axis_start_label().to_owned(),
    };

    // Row A: Throughput (2fr) + Speculative decoding (1fr)
    let render_tp_card = |ui: &mut Ui<'_>, hover_t: &mut Option<f64>| {
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(16)
            .gap(10)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .gap(8)
                    .children(|ui| {
                        ui.text(t(lang, "Throughput")).font_semibold();
                        ui.row().gap(12).items_center().children(|ui| {
                            render_legend_swatch(
                                ui,
                                palette.chart,
                                false,
                                t(lang, "decode, left axis").as_ref(),
                            );
                            render_legend_swatch(
                                ui,
                                palette.chart_2,
                                false,
                                t(lang, "prefill, right axis").as_ref(),
                            );
                        });
                    });

                ui.row().gap(18).items_baseline().children(|ui| {
                    ui.row().gap(6).items_baseline().children(|ui| {
                        ui.text(fmt_num(speeds.decode, 1))
                            .text_size(24.0)
                            .mono()
                            .font_medium()
                            .tabular_nums(true);
                        let sub = if speeds.decode_when.is_empty() {
                            t(lang, "decode tok/s").into_owned()
                        } else {
                            format!("{}, {}", t(lang, "decode tok/s"), t(lang, speeds.decode_when))
                        };
                        ui.text(sub).text_sm().muted();
                    });
                    ui.row().gap(6).items_baseline().children(|ui| {
                        ui.text(fmt_num(speeds.prefill, 0))
                            .text_size(24.0)
                            .mono()
                            .font_medium()
                            .tabular_nums(true);
                        let sub = if speeds.prefill_when.is_empty() {
                            t(lang, "prefill tok/s").into_owned()
                        } else {
                            format!(
                                "{}, {}",
                                t(lang, "prefill tok/s"),
                                t(lang, speeds.prefill_when)
                            )
                        };
                        ui.text(sub).text_sm().muted();
                    });
                });

                render_time_chart(ui, palette, &tp_cfg, &throughput_series, hover_t);
            });
    };

    let render_spec_card = |ui: &mut Ui<'_>, hover_t: &mut Option<f64>| {
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(16)
            .gap(10)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .gap(8)
                    .children(|ui| {
                        ui.text(t(lang, "Speculative decoding")).font_semibold();
                        let aside = spec.drafter_summary.clone().unwrap_or_else(|| {
                            if snap.model.loaded {
                                t(lang, "no drafter").into_owned()
                            } else {
                                String::new()
                            }
                        });
                        if !aside.is_empty() {
                            ui.text(aside).text_sm().muted().truncate();
                        }
                    });

                ui.row().gap(16).items_baseline().children(|ui| {
                    ui.row().gap(5).items_baseline().children(|ui| {
                        ui.text(fmt_num(spec.tokens_per_round, 2))
                            .text_size(24.0)
                            .mono()
                            .font_medium()
                            .tabular_nums(true);
                        let lbl = if spec.when.is_empty() {
                            t(lang, "tok/round").into_owned()
                        } else {
                            format!("{}, {}", t(lang, "tok/round"), t(lang, spec.when))
                        };
                        ui.text(lbl).text_sm().muted();
                    });
                    ui.row().gap(5).items_baseline().children(|ui| {
                        let acc_s = spec
                            .acceptance_pct
                            .map(|v| format!("{}%", fmt_num(Some(v), 0)))
                            .unwrap_or_else(|| "-".to_owned());
                        ui.text(acc_s)
                            .text_size(24.0)
                            .mono()
                            .font_medium()
                            .tabular_nums(true);
                        let lbl = if spec.when.is_empty() {
                            t(lang, "accepted").into_owned()
                        } else {
                            format!("{}, {}", t(lang, "accepted"), t(lang, spec.when))
                        };
                        ui.text(lbl).text_sm().muted();
                    });
                });

                ui.row().gap(12).items_center().children(|ui| {
                    render_legend_swatch(
                        ui,
                        palette.chart,
                        false,
                        t(lang, "tokens a round, left axis").as_ref(),
                    );
                    render_legend_swatch(
                        ui,
                        palette.chart_2,
                        false,
                        t(lang, "drafts accepted, right axis").as_ref(),
                    );
                });

                render_time_chart(ui, palette, &spec_cfg, &spec_series, hover_t);
            });
    };

    if avail >= 880.0 {
        ui.grid_cols(2)
            .col_weights(&[2.0, 1.0])
            .w_fill()
            .gap(14)
            .items_stretch()
            .children(|ui| {
                render_tp_card(ui, throughput_hover_t);
                render_spec_card(ui, spec_hover_t);
            });
    } else {
        render_tp_card(ui, throughput_hover_t);
        render_spec_card(ui, spec_hover_t);
    }

    // Row B: Hardware & Bus Chart (GPU%, CPU%, VRAM%, RAM%, PCIe H2D/D2H GB/s)
    let hw_cfg = TimeChartConfig {
        span_secs,
        now_secs: now_s,
        height: 176.0,
        gap_break_secs: 2.5,
        left_unit: "%".to_owned(),
        right_unit: if has_pcie_axis {
            "G".to_owned()
        } else {
            String::new()
        },
        span_label: window.axis_start_label().to_owned(),
    };

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(10)
        .children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .gap(10)
                .children(|ui| {
                    ui.text(t(lang, "Hardware & bus")).font_semibold();
                    ui.flow().gap_x(12).gap_y(4).items_center().children(|ui| {
                        if has_device {
                            render_legend_swatch(ui, palette.chart, false, "GPU %");
                        }
                        render_legend_swatch(ui, palette.info, false, "CPU %");
                        if has_device {
                            render_legend_swatch(ui, palette.warn, true, "VRAM %");
                        }
                        render_legend_swatch(ui, palette.muted, true, "RAM %");
                        if has_pcie_axis {
                            render_legend_swatch(ui, palette.chart_2, false, "PCIe H2D (GB/s)");
                            render_legend_swatch(ui, palette.bad, true, "PCIe D2H (GB/s)");
                        }
                    });
                });

            render_time_chart(ui, palette, &hw_cfg, &hw_series, hw_hover_t);
        });
}

fn render_legend_swatch(ui: &mut Ui<'_>, color: Color, dashed: bool, label: &str) {
    ui.row().gap(5).items_center().children(|ui| {
        ui.canvas(14, 8).paint(move |p| {
            let (w, h) = p.size();
            if w <= 1.0 || h <= 1.0 {
                return;
            }
            let y = h * 0.5;
            if dashed {
                p.line((0.0, y), (5.0, y), 2.0, color);
                p.line((8.0, y), (w, y), 2.0, color);
            } else {
                p.rounded(Rect::new(0.0, y - 1.5, w, 3.0), 1.5, color);
            }
        });
        ui.text(label).text_size(11.5).muted();
    });
}

// ============================================================================
// 6. Recent Requests Table + Active Sessions / Context & Cache Card
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn render_requests_and_sessions(
    ui: &mut Ui<'_>,
    snap: &TelemetrySnapshot,
    phase: DisplayPhase,
    served: &[&RecentRequest],
    avail: f32,
    lang: Lang,
    palette: FlyxPalette,
    actions: &mut Vec<OverviewAction>,
) {
    let render_recent_card = |ui: &mut Ui<'_>, actions: &mut Vec<OverviewAction>| {
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(16)
            .gap(10)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .children(|ui| {
                        ui.row().gap(8).items_center().children(|ui| {
                            ui.text(t(lang, "Recent requests")).font_semibold();
                            if let Some(mid) =
                                snap.model.id.as_deref().filter(|s| !s.is_empty())
                            {
                                ui.text(mid).text_sm().mono().muted().truncate();
                            }
                        });
                        let all_lbl = if snap.totals.requests > 0 {
                            format!(
                                "{} ({})",
                                t(lang, "View all"),
                                fmt_u64(snap.totals.requests)
                            )
                        } else {
                            t(lang, "View all").into_owned()
                        };
                        if ui.button(all_lbl).link().small().clicked() {
                            actions.push(OverviewAction::OpenRequests);
                        }
                    });

                // Column headers
                ui.row()
                    .w_fill()
                    .px(6)
                    .pb(4)
                    .gap(6)
                    .items_center()
                    .children(|ui| {
                        ui.text(t(lang, "Finished")).w(66).text_size(11.5).muted();
                        ui.text(t(lang, "API")).w(64).text_size(11.5).muted();
                        ui.text(t(lang, "Status")).w(78).text_size(11.5).muted();
                        ui.text(t(lang, "Prompt / cache"))
                            .w_fill()
                            .text_size(11.5)
                            .muted();
                        ui.text(t(lang, "Output"))
                            .w(54)
                            .text_align(Align::End)
                            .text_size(11.5)
                            .muted();
                        ui.text(t(lang, "TTFT"))
                            .w(58)
                            .text_align(Align::End)
                            .text_size(11.5)
                            .muted();
                        ui.text(t(lang, "Tok/s"))
                            .w(54)
                            .text_align(Align::End)
                            .text_size(11.5)
                            .muted();
                        ui.text(t(lang, "Tok/rnd"))
                            .w(54)
                            .text_align(Align::End)
                            .text_size(11.5)
                            .muted();
                    });
                ui.separator();

                if served.is_empty() {
                    let empty_msg = if snap.recent.is_empty() {
                        t(lang, "No requests yet.")
                    } else {
                        t(lang, "No requests for the currently served model yet.")
                    };
                    ui.row().w_fill().py(14).px(6).children(|ui| {
                        ui.text(empty_msg).text_sm().muted();
                    });
                } else {
                    let model_id = snap.model.id.as_deref().unwrap_or("-");
                    ui.column().w_fill().gap(2).children(|ui| {
                        for (idx, r) in served.iter().take(RECENT_ROW_LIMIT).enumerate() {
                            let row_key = r
                                .id
                                .as_deref()
                                .filter(|s| !s.is_empty())
                                .map(|id| format!("req-{id}-{idx}"))
                                .unwrap_or_else(|| format!("req-idx-{idx}"));
                            ui.key(row_key, |ui| {
                                let status = request_status_style(r, lang, palette);
                                let hit = cache_hit_pct(r);
                                let prompt_cell = match hit {
                                    Some(pct) if r.reused_tokens > 0 => format!(
                                        "{} ({:.0}%)",
                                        ktok(r.prompt_tokens as u64),
                                        pct
                                    ),
                                    _ if r.prompt_tokens > 0 => ktok(r.prompt_tokens as u64),
                                    _ => "-".to_owned(),
                                };
                                let tps = if r.decode_tok_s > 0.0 {
                                    fmt_num(Some(r.decode_tok_s), 1)
                                } else {
                                    "-".to_owned()
                                };
                                let tpr = if r.tokens_per_round > 0.0 {
                                    fmt_num(Some(r.tokens_per_round), 2)
                                } else {
                                    "-".to_owned()
                                };
                                let row_bg = if r.status == "error" {
                                    palette.error_row_bg()
                                } else {
                                    Color::hex(0x000000).alpha(0.0)
                                };

                                let (_, row_resp) = ui
                                    .row()
                                    .w_fill()
                                    .px(6)
                                    .py(6)
                                    .gap(6)
                                    .bg(row_bg)
                                    .rounded(5)
                                    .items_center()
                                    .hover(|s| s.bg(palette.surface_2.alpha(0.55)))
                                    .children_with_response(|ui| {
                                        ui.text(clock_hms(r.finished_at))
                                            .w(66)
                                            .text_size(12.0)
                                            .mono()
                                            .muted()
                                            .tabular_nums(true);

                                        let api_label = if r.label.is_empty() {
                                            model_id
                                        } else {
                                            r.label.as_str()
                                        };
                                        ui.text(api_label).w(64).text_size(12.5).truncate();

                                        ui.row().w(78).items_center().children(|ui| {
                                            let (_, b_resp) = ui
                                                .row()
                                                .px(6)
                                                .py(2)
                                                .bg(status.bg)
                                                .rounded(4)
                                                .children_with_response(|ui| {
                                                    ui.text(&status.label)
                                                        .text_size(11.0)
                                                        .font_medium()
                                                        .text_color(status.fg)
                                                        .truncate();
                                                });
                                            if let Some(ref tip) = status.tooltip {
                                                ui.tooltip(&b_resp, tip);
                                            }
                                        });

                                        let prompt_resp = ui
                                            .text(&prompt_cell)
                                            .w_fill()
                                            .text_size(12.0)
                                            .mono()
                                            .tabular_nums(true)
                                            .truncate()
                                            .response();
                                        if r.prompt_tokens > 0 {
                                            ui.tooltip(
                                                &prompt_resp,
                                                format!(
                                                    "{} of {} prompt tokens reused",
                                                    fmt_u64(r.reused_tokens as u64),
                                                    fmt_u64(r.prompt_tokens as u64)
                                                ),
                                            );
                                        }

                                        ui.text(fmt_u64(r.output_tokens as u64))
                                            .w(54)
                                            .text_align(Align::End)
                                            .text_size(12.0)
                                            .mono()
                                            .tabular_nums(true);

                                        ui.text(secs(ttft_seconds(r)))
                                            .w(58)
                                            .text_align(Align::End)
                                            .text_size(12.0)
                                            .mono()
                                            .tabular_nums(true);

                                        ui.text(tps)
                                            .w(54)
                                            .text_align(Align::End)
                                            .text_size(12.0)
                                            .mono()
                                            .tabular_nums(true);

                                        ui.text(tpr)
                                            .w(54)
                                            .text_align(Align::End)
                                            .text_size(12.0)
                                            .mono()
                                            .tabular_nums(true);
                                    });

                                if row_resp.clicked() {
                                    if let Some(ref id) = r.id {
                                        actions.push(OverviewAction::OpenRequestDetail(id.clone()));
                                    } else {
                                        actions.push(OverviewAction::OpenRequests);
                                    }
                                }
                            });
                        }
                    });
                }

                // Totals strip footer when server has served requests
                if snap.totals.requests > 0 {
                    ui.separator();
                    let overall_hit = if snap.totals.prompt_tokens > 0 {
                        let pct = (snap.totals.reused_tokens as f64
                            / snap.totals.prompt_tokens as f64)
                            .clamp(0.0, 1.0)
                            * 100.0;
                        format!(" · {} {:.1}%", t(lang, "cache hit"), pct)
                    } else {
                        String::new()
                    };
                    ui.text(format!(
                        "{} {} · {} {} · {} {}{}",
                        fmt_u64(snap.totals.requests),
                        t(lang, "requests"),
                        ktok(snap.totals.prompt_tokens),
                        t(lang, "prompt"),
                        ktok(snap.totals.output_tokens),
                        t(lang, "output"),
                        overall_hit
                    ))
                    .text_size(11.5)
                    .mono()
                    .muted();
                }
            });
    };

    let render_sessions_card = |ui: &mut Ui<'_>, actions: &mut Vec<OverviewAction>| {
        let sessions = &snap.memory.sessions;
        let ctx_cap = snap.model.context.unwrap_or(0);
        let ctx_limit = context_limit_summary(&snap.model);
        let plan_summary = extract_weight_plan(snap);

        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(16)
            .gap(10)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .gap(8)
                    .children(|ui| {
                        ui.text(t(lang, "Sessions & cache")).font_semibold();
                        if let Some(max_s) = snap.model.max_sessions {
                            ui.text(format!(
                                "{} of {} {}",
                                sessions.len(),
                                max_s,
                                t(lang, "on the GPU")
                            ))
                            .text_size(11.5)
                            .muted();
                        }
                    });

                // Live sessions list
                if sessions.is_empty() {
                    ui.text(t(lang, "No conversation yet.")).text_sm().muted();
                } else {
                    ui.column().w_fill().gap(8).children(|ui| {
                        for s in sessions {
                            ui.key(("ov-session", s.id), |ui| {
                                render_session_row(
                                    ui,
                                    s,
                                    ctx_cap,
                                    snap.state.session == Some(s.id) && phase.is_busy_inference(),
                                    lang,
                                    palette,
                                );
                            });
                        }
                    });
                }

                // Context limit explanation banner (`format::context_limit_summary`)
                if let Some(ref summary) = ctx_limit {
                    let (bg, border, fg) = if summary.short {
                        (palette.hint_warn_bg(), palette.warn_line, palette.warn)
                    } else {
                        (palette.surface_2, palette.border, palette.muted)
                    };
                    ui.column()
                        .w_fill()
                        .p(10)
                        .gap(4)
                        .bg(bg)
                        .border(1, border)
                        .rounded(6)
                        .children(|ui| {
                            for (i, part) in summary.parts.iter().enumerate() {
                                if i == 0 {
                                    ui.text(part)
                                        .text_size(12.0)
                                        .font_semibold()
                                        .text_color(fg)
                                        .w_fill();
                                } else {
                                    ui.text(part).text_size(11.5).muted().w_fill();
                                }
                            }
                            if let Some(ref cl) = snap.model.context_limit {
                                if cl.by == "host" {
                                    if ui
                                        .button(t(lang, "Manage RAM"))
                                        .outline()
                                        .small()
                                        .clicked()
                                    {
                                        actions.push(OverviewAction::OpenVramModal(
                                            DeviceMemKind::Ram,
                                            cl.need_more.unwrap_or(0),
                                        ));
                                    }
                                } else if cl.closable
                                    && ui
                                        .button(t(lang, "Manage VRAM"))
                                        .outline()
                                        .small()
                                        .clicked()
                                {
                                    actions.push(OverviewAction::OpenVramModal(
                                        DeviceMemKind::Vram,
                                        cl.need_more.unwrap_or(0),
                                    ));
                                }
                            }
                        });
                }

                // Resident / paged weight plan & KV memory breakdown
                if plan_summary.badge.is_some()
                    || !plan_summary.details.is_empty()
                    || !plan_summary.memory_lines.is_empty()
                {
                    ui.separator();
                    ui.column().w_fill().gap(4).children(|ui| {
                        ui.row()
                            .w_fill()
                            .justify_between()
                            .items_center()
                            .children(|ui| {
                                ui.text(t(lang, "Memory & weight plan"))
                                    .text_size(12.0)
                                    .font_semibold();
                                if let Some((ref txt, dynamic)) = plan_summary.badge {
                                    let (bg, fg) = if dynamic {
                                        (palette.info_bg(), palette.info)
                                    } else {
                                        (palette.ok_bg(), palette.ok)
                                    };
                                    ui.row().px(6).py(2).bg(bg).rounded(4).children(|ui| {
                                        ui.text(txt)
                                            .text_size(10.5)
                                            .mono()
                                            .font_medium()
                                            .text_color(fg);
                                    });
                                }
                            });

                        for line in &plan_summary.details {
                            ui.text(line).text_size(11.5).mono().muted().w_fill();
                        }
                        for line in &plan_summary.memory_lines {
                            ui.text(line).text_size(11.5).muted().w_fill();
                        }
                    });
                }
            });
    };

    if avail >= 960.0 {
        ui.grid_cols(2)
            .col_weights(&[2.0, 1.0])
            .w_fill()
            .gap(14)
            .items_stretch()
            .children(|ui| {
                render_recent_card(ui, actions);
                render_sessions_card(ui, actions);
            });
    } else {
        render_recent_card(ui, actions);
        render_sessions_card(ui, actions);
    }
}

fn render_session_row(
    ui: &mut Ui<'_>,
    s: &SessionSlotInfo,
    model_ctx: u32,
    is_active: bool,
    lang: Lang,
    palette: FlyxPalette,
) {
    let cap = if s.capacity > 0 {
        s.capacity
    } else {
        model_ctx
    };
    let frac = if cap > 0 {
        (s.tokens as f64 / cap as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };

    ui.column()
        .w_fill()
        .p(8)
        .gap(5)
        .bg(palette.bg)
        .border(1, palette.border)
        .rounded(6)
        .children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .gap(6)
                .children(|ui| {
                    ui.row().gap(6).items_center().children(|ui| {
                        ui.text(format!("#{}", s.id))
                            .text_size(12.0)
                            .mono()
                            .font_semibold();
                        let (st_lbl, st_bg, st_fg) = if is_active {
                            (t(lang, "Active"), palette.ok_bg(), palette.ok)
                        } else {
                            (t(lang, "Idle"), palette.surface_2, palette.muted)
                        };
                        ui.row().px(5).py(1).bg(st_bg).rounded(3).children(|ui| {
                            ui.text(st_lbl).text_size(10.5).text_color(st_fg);
                        });
                        if let Some(ref key) = s.session_key
                            && !key.is_empty()
                        {
                            ui.text(key).text_size(11.0).mono().muted().truncate();
                        }
                    });

                    let pos_txt = if cap > 0 {
                        format!("{} / {}", fmt_u64(s.tokens as u64), ktok(cap as u64))
                    } else {
                        fmt_u64(s.tokens as u64)
                    };
                    ui.text(pos_txt)
                        .text_size(11.5)
                        .mono()
                        .tabular_nums(true)
                        .muted();
                });

            render_meter(ui, palette, frac, 5.0);

            if s.device_bytes > 0 || s.host_bytes > 0 {
                let mut kv_parts = Vec::new();
                if s.device_bytes > 0 {
                    kv_parts.push(format!("GPU KV {}", mem(s.device_bytes)));
                }
                if s.host_bytes > 0 {
                    kv_parts.push(format!("Host KV {}", mem(s.host_bytes)));
                }
                ui.text(kv_parts.join(" · "))
                    .text_size(11.0)
                    .mono()
                    .muted();
            }
        });
}

// ============================================================================
// 7. Engine + Device + Host Summary Row (overview.js Row 4 Parity)
// ============================================================================

fn render_engine_device_host(
    ui: &mut Ui<'_>,
    snap: &TelemetrySnapshot,
    mem_summary: crate::telemetry::MemorySummary,
    avail: f32,
    lang: Lang,
    palette: FlyxPalette,
    actions: &mut Vec<OverviewAction>,
) {
    let cols = if avail >= 840.0 { 3 } else { 1 };
    let model = &snap.model;
    let draft_summary = format_drafter_summary(snap);

    ui.grid_cols(cols).w_fill().gap(14).items_stretch().children(|ui| {
        // Engine card
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(16)
            .gap(10)
            .children(|ui| {
                ui.text(t(lang, "Engine")).font_semibold();
                let mut pairs: Vec<(String, String)> = vec![
                    (
                        t(lang, "Backend").into_owned(),
                        model.backend.clone().unwrap_or_else(|| "-".to_owned()),
                    ),
                    (
                        t(lang, "Context").into_owned(),
                        model
                            .context
                            .map(|c| fmt_u64(c as u64))
                            .unwrap_or_else(|| "-".to_owned()),
                    ),
                    (
                        t(lang, "Drafter").into_owned(),
                        draft_summary.unwrap_or_else(|| t(lang, "none").into_owned()),
                    ),
                    (
                        t(lang, "Chat format").into_owned(),
                        model.chat_format.clone().unwrap_or_else(|| "-".to_owned()),
                    ),
                    (
                        t(lang, "Sessions").into_owned(),
                        model
                            .max_sessions
                            .map(|n| fmt_u64(n as u64))
                            .unwrap_or_else(|| "-".to_owned()),
                    ),
                    (t(lang, "Load time").into_owned(), secs(model.load_s)),
                ];
                if model.vision {
                    let vis_val = match (&model.vision_device, &model.vision_quant) {
                        (Some(dev), Some(q)) => format!("{dev} · {q}"),
                        (Some(dev), None) => dev.clone(),
                        (None, Some(q)) => q.clone(),
                        (None, None) => t(lang, "enabled").into_owned(),
                    };
                    pairs.push((t(lang, "Vision").into_owned(), vis_val));
                }
                render_kv_list(ui, &pairs);

                if let Some(mem_note) = model.memory.as_deref().filter(|s| !s.trim().is_empty()) {
                    ui.separator();
                    let formatted = mem_note
                        .split(" | ")
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join("\n");
                    ui.text(formatted).text_size(11.5).mono().muted().w_fill();
                }
            });

        // Device card
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(16)
            .gap(10)
            .children(|ui| {
                let dev_aside = snap
                    .device
                    .as_ref()
                    .and_then(|d| {
                        model
                            .device
                            .as_deref()
                            .or(Some(d.name.as_str()))
                            .map(short_device)
                            .filter(|s| !s.is_empty())
                    })
                    .unwrap_or("");
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .gap(8)
                    .children(|ui| {
                        ui.text(t(lang, "Device")).font_semibold();
                        if !dev_aside.is_empty() {
                            ui.text(dev_aside).text_sm().muted().truncate();
                        }
                    });

                let pairs: Vec<(String, String)> = if let Some(ref d) = snap.device {
                    let temp_fan = match (d.temp_c, d.fan) {
                        (Some(tc), Some(f)) => format!("{}°C, {}%", fmt_num(Some(tc), 0), f),
                        (Some(tc), None) => format!("{}°C", fmt_num(Some(tc), 0)),
                        _ => "-".to_owned(),
                    };
                    let power_str = match (d.power_w, d.power_limit_w) {
                        (Some(pw), Some(pl)) => {
                            format!("{} / {} W", fmt_num(Some(pw), 0), fmt_num(Some(pl), 0))
                        }
                        (Some(pw), None) => format!("{} W", fmt_num(Some(pw), 0)),
                        _ => "-".to_owned(),
                    };
                    let sm_clock = match d.sm_clock_mhz.filter(|&c| c > 0) {
                        Some(clk) => {
                            let lim = d
                                .clock_limits
                                .as_deref()
                                .filter(|s| !s.is_empty() && *s != "idle");
                            match lim {
                                Some(l) => format!("{} MHz ({l})", fmt_u64(clk as u64)),
                                None => format!("{} MHz", fmt_u64(clk as u64)),
                            }
                        }
                        None => "-".to_owned(),
                    };
                    let pcie = match (d.pcie_gen, d.pcie_width) {
                        (Some(g), Some(w)) if g > 0 && w > 0 => format!("gen {g} x{w}"),
                        _ => "-".to_owned(),
                    };
                    vec![
                        (t(lang, "Temp, fan").into_owned(), temp_fan),
                        (t(lang, "Power").into_owned(), power_str),
                        (t(lang, "SM clock").into_owned(), sm_clock),
                        (t(lang, "PCIe").into_owned(), pcie),
                    ]
                } else {
                    vec![(
                        t(lang, "GPU").into_owned(),
                        if model.loaded {
                            t(lang, "no figures from this device").into_owned()
                        } else {
                            t(lang, "model not loaded").into_owned()
                        },
                    )]
                };
                render_kv_list(ui, &pairs);
            });

        // Host card (clickable VRAM & RAM stacked bars + uptime)
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(16)
            .gap(10)
            .children(|ui| {
                ui.text(t(lang, "Host")).font_semibold();

                for (label, kind, split_opt, tip) in [
                    (
                        "VRAM",
                        DeviceMemKind::Vram,
                        mem_summary.vram,
                        "Inspect and close apps using VRAM",
                    ),
                    (
                        "RAM",
                        DeviceMemKind::Ram,
                        mem_summary.ram,
                        "Inspect and close apps using RAM",
                    ),
                ] {
                    ui.key(("host-mem", label), |ui| {
                        let (_, resp) = ui
                            .column()
                            .w_fill()
                            .p(6)
                            .gap(4)
                            .rounded(6)
                            .when(split_opt.is_some(), |c| {
                                c.hover(|s| s.bg(palette.surface_2))
                            })
                            .children_with_response(|ui| {
                                ui.row()
                                    .w_fill()
                                    .justify_between()
                                    .items_center()
                                    .children(|ui| {
                                        ui.row().gap(4).items_center().children(|ui| {
                                            ui.text(t(lang, label)).text_sm().font_medium();
                                            if split_opt.is_some() {
                                                ui.icon(IconName::ChevronRight)
                                                    .size(12)
                                                    .text_color(palette.muted);
                                            }
                                        });
                                        let amt = split_opt
                                            .map(|m| {
                                                format!("{} / {} GiB", gib(m.used), gib(m.total))
                                            })
                                            .unwrap_or_else(|| "-".to_owned());
                                        ui.text(amt)
                                            .text_sm()
                                            .mono()
                                            .muted()
                                            .tabular_nums(true);
                                    });
                                if let Some(split) = split_opt {
                                    render_mem_bar(ui, palette, split, 8.0);
                                    ui.text(format!(
                                        "FLYX {} · {} {}",
                                        mem(split.own),
                                        t(lang, "others"),
                                        mem(split.others)
                                    ))
                                    .text_size(11.0)
                                    .muted();
                                }
                            });
                        if split_opt.is_some() {
                            ui.tooltip(&resp, t(lang, tip));
                            if resp.clicked() {
                                actions.push(OverviewAction::OpenVramModal(kind, 0));
                            }
                        }
                    });
                }

                let mut host_pairs = vec![(
                    t(lang, "Uptime").into_owned(),
                    secs(Some(snap.server.uptime_s)),
                )];
                if !snap.server.version.is_empty() {
                    host_pairs.push((
                        t(lang, "Server").into_owned(),
                        snap.server.version.clone(),
                    ));
                }
                render_kv_list(ui, &host_pairs);
            });
    });
}

fn render_kv_list(ui: &mut Ui<'_>, pairs: &[(String, String)]) {
    ui.column().w_fill().gap(5).children(|ui| {
        for (k, v) in pairs {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .gap(8)
                .children(|ui| {
                    ui.text(k).text_size(12.5).muted();
                    ui.text(v)
                        .text_size(12.5)
                        .mono()
                        .tabular_nums(true)
                        .truncate();
                });
        }
    });
}

// ============================================================================
// Pure Data Aggregation & Derivation Helpers (unit-tested below)
// ============================================================================

fn format_cpu_disk_line(
    sys_cpu_pct: Option<f64>,
    disk_read_bytes_s: Option<f64>,
    disk_write_bytes_s: Option<f64>,
) -> String {
    let cpu_txt = format!("CPU {}%", fmt_num(sys_cpu_pct, 0));
    match (disk_read_bytes_s, disk_write_bytes_s) {
        (None, None) => format!("{cpu_txt} · Disk -"),
        (r, w) => {
            let (r_str, w_str, unit) = rate_pair_bytes_s(r.unwrap_or(0.0), w.unwrap_or(0.0));
            format!("{cpu_txt} · Disk {r_str}/{w_str} {unit}")
        }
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

fn compute_context_usage(snap: &TelemetrySnapshot) -> (u32, u32, f64) {
    let cap = snap.model.context.unwrap_or(0);
    let used = snap
        .memory
        .sessions
        .iter()
        .map(|s| s.tokens)
        .max()
        .unwrap_or(0);
    let frac = if cap > 0 {
        (used as f64 / cap as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (used, cap, frac)
}

fn build_throughput_series(
    history: &TelemetryHistory,
    now_s: f64,
    span_secs: f64,
    palette: FlyxPalette,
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
            label: "decode".to_owned(),
            unit: "tok/s".to_owned(),
            color: palette.chart,
            fill: Some(palette.chart_fill),
            dashed: false,
            secondary_axis: false,
            min_top: 10.0,
            fixed_top: None,
            points: decode_pts,
        },
        ChartSeries {
            label: "prefill".to_owned(),
            unit: "tok/s".to_owned(),
            color: palette.chart_2,
            fill: None,
            dashed: false,
            secondary_axis: true,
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
            label: "tok/round".to_owned(),
            unit: String::new(),
            color: palette.chart,
            fill: Some(palette.chart_fill),
            dashed: false,
            secondary_axis: false,
            min_top: min_tpr_top,
            fixed_top: None,
            points: tpr_pts,
        },
        ChartSeries {
            label: "accepted".to_owned(),
            unit: "%".to_owned(),
            color: palette.chart_2,
            fill: None,
            dashed: false,
            secondary_axis: true,
            min_top: 100.0,
            fixed_top: Some(100.0),
            points: acc_pts,
        },
    ]
}

fn build_hardware_series(
    history: &TelemetryHistory,
    now_s: f64,
    span_secs: f64,
    has_device: bool,
    palette: FlyxPalette,
) -> (Vec<ChartSeries>, bool) {
    let t_start = now_s - span_secs.max(1.0);
    let mut gpu_pts = Vec::new();
    let mut cpu_pts = Vec::new();
    let mut vram_pts = Vec::new();
    let mut ram_pts = Vec::new();
    let mut h2d_pts = Vec::new();
    let mut d2h_pts = Vec::new();

    for s in &history.system {
        if s.t < t_start || s.t > now_s {
            continue;
        }
        if let Some(g) = s.gpu.filter(|v| v.is_finite()) {
            gpu_pts.push((s.t, g.clamp(0.0, 100.0)));
        }
        if let Some(c) = s.cpu.filter(|v| v.is_finite()) {
            cpu_pts.push((s.t, c.clamp(0.0, 100.0)));
        }
        if let (Some(used), Some(tot)) = (s.vram, s.vram_total)
            && tot > 0
        {
            vram_pts.push((s.t, (used as f64 / tot as f64 * 100.0).clamp(0.0, 100.0)));
        }
        if let (Some(used), Some(tot)) = (s.ram, s.ram_total)
            && tot > 0
        {
            ram_pts.push((s.t, (used as f64 / tot as f64 * 100.0).clamp(0.0, 100.0)));
        }
        if let Some(h) = s.h2d.filter(|v| v.is_finite() && *v >= 0.0) {
            h2d_pts.push((s.t, h / 1e9));
        }
        if let Some(d) = s.d2h.filter(|v| v.is_finite() && *v >= 0.0) {
            d2h_pts.push((s.t, d / 1e9));
        }
    }

    let has_pcie = has_device && (!h2d_pts.is_empty() || !d2h_pts.is_empty());
    let mut series = Vec::new();
    if has_device {
        series.push(ChartSeries {
            label: "GPU".to_owned(),
            unit: "%".to_owned(),
            color: palette.chart,
            fill: Some(palette.chart_fill),
            dashed: false,
            secondary_axis: false,
            min_top: 100.0,
            fixed_top: Some(100.0),
            points: gpu_pts,
        });
    }
    series.push(ChartSeries {
        label: "CPU".to_owned(),
        unit: "%".to_owned(),
        color: palette.info,
        fill: (!has_device).then_some(palette.info.alpha(0.12)),
        dashed: false,
        secondary_axis: false,
        min_top: 100.0,
        fixed_top: Some(100.0),
        points: cpu_pts,
    });
    if has_device {
        series.push(ChartSeries {
            label: "VRAM".to_owned(),
            unit: "%".to_owned(),
            color: palette.warn,
            fill: None,
            dashed: true,
            secondary_axis: false,
            min_top: 100.0,
            fixed_top: Some(100.0),
            points: vram_pts,
        });
    }
    series.push(ChartSeries {
        label: "RAM".to_owned(),
        unit: "%".to_owned(),
        color: palette.muted,
        fill: None,
        dashed: true,
        secondary_axis: false,
        min_top: 100.0,
        fixed_top: Some(100.0),
        points: ram_pts,
    });

    if has_pcie {
        series.push(ChartSeries {
            label: "PCIe H2D".to_owned(),
            unit: "GB/s".to_owned(),
            color: palette.chart_2,
            fill: None,
            dashed: false,
            secondary_axis: true,
            min_top: 1.0,
            fixed_top: None,
            points: h2d_pts,
        });
        series.push(ChartSeries {
            label: "PCIe D2H".to_owned(),
            unit: "GB/s".to_owned(),
            color: palette.bad,
            fill: None,
            dashed: true,
            secondary_axis: true,
            min_top: 1.0,
            fixed_top: None,
            points: d2h_pts,
        });
    }

    (series, has_pcie)
}

fn request_status_style(
    r: &RecentRequest,
    lang: Lang,
    palette: FlyxPalette,
) -> RequestStatusStyle {
    let superseded = r.cancel_reason.as_deref() == Some("superseded");
    match r.status.as_str() {
        "stop" => RequestStatusStyle {
            label: t(lang, "Done").into_owned(),
            bg: palette.ok_bg(),
            fg: palette.ok,
            tooltip: r.error.clone(),
        },
        "tool_calls" => RequestStatusStyle {
            label: t(lang, "Tool calls").into_owned(),
            bg: palette.info_bg(),
            fg: palette.info,
            tooltip: r.error.clone(),
        },
        "cancelled" => RequestStatusStyle {
            label: if superseded {
                t(lang, "Replaced").into_owned()
            } else {
                t(lang, "Cancelled").into_owned()
            },
            bg: palette.surface_2,
            fg: palette.muted,
            tooltip: if superseded {
                Some(t(lang, "Replaced by a newer request").into_owned())
            } else {
                r.error.clone()
            },
        },
        "length" => RequestStatusStyle {
            label: t(lang, "Length").into_owned(),
            bg: palette.warn_bg(),
            fg: palette.warn,
            tooltip: r.error.clone(),
        },
        "error" => RequestStatusStyle {
            label: t(lang, "Error").into_owned(),
            bg: palette.bad_bg(),
            fg: palette.bad,
            tooltip: r.error.as_deref().map(|e| t_err(lang, e)),
        },
        other => RequestStatusStyle {
            label: other.to_owned(),
            bg: palette.surface_2,
            fg: palette.muted,
            tooltip: r.error.clone(),
        },
    }
}

fn extract_weight_plan(snap: &TelemetrySnapshot) -> WeightPlanSummary {
    let mut details = Vec::new();
    let badge = snap.plan.as_ref().map(|p| {
        if p.dynamic {
            ("Dynamic paging".to_owned(), true)
        } else {
            ("Resident plan".to_owned(), false)
        }
    });

    if let Some(ref p) = snap.plan {
        let mut parts = Vec::new();
        if p.epoch > 0 {
            parts.push(format!("epoch {}", p.epoch));
        }
        if !p.off.is_empty() {
            parts.push(format!("offload {}", p.off));
        }
        if !p.changes.is_empty() {
            parts.push(format!("{} adjustments", p.changes.len()));
        }
        if !parts.is_empty() {
            details.push(parts.join(" · "));
        }
    }

    if snap.memory.ledger_used > 0 || snap.memory.host_mapped > 0 {
        let mut mem_parts = Vec::new();
        if snap.memory.ledger_used > 0 {
            if let Some(budget) = snap.memory.ledger_budget.filter(|&b| b > 0) {
                mem_parts.push(format!(
                    "GPU ledger {} / {}",
                    mem(snap.memory.ledger_used),
                    mem(budget)
                ));
            } else {
                mem_parts.push(format!("GPU ledger {}", mem(snap.memory.ledger_used)));
            }
        }
        if snap.memory.host_mapped > 0 {
            mem_parts.push(format!("Host paged {}", mem(snap.memory.host_mapped)));
        }
        if !mem_parts.is_empty() {
            details.push(mem_parts.join(" · "));
        }
    }

    if let Some(rp) = snap.recent.first().and_then(|r| r.plan.as_ref()) {
        let mut rp_parts = Vec::new();
        if let Some(pos) = rp.device_positions.filter(|&v| v > 0) {
            rp_parts.push(format!("GPU KV {} pos", ktok(pos as u64)));
        }
        if let Some(ch) = rp.copies_host.filter(|&v| v > 0) {
            rp_parts.push(format!("{ch} host copies"));
        }
        if let Some(ref note) = rp.note
            && !note.is_empty()
        {
            rp_parts.push(note.clone());
        }
        if !rp_parts.is_empty() {
            details.push(rp_parts.join(" · "));
        }
    }

    if let Some(ref docs) = snap.totals.documents
        && (docs.cached > 0 || docs.read > 0)
    {
        let mut doc_parts = vec![format!("{} cached docs", fmt_u64(docs.cached))];
        if docs.cached_bytes > 0 {
            doc_parts.push(mem(docs.cached_bytes));
        }
        if docs.read > 0 {
            doc_parts.push(format!(
                "{}/{} hits",
                fmt_u64(docs.cache_hits),
                fmt_u64(docs.read)
            ));
        }
        details.push(doc_parts.join(" · "));
    }

    let memory_lines = snap
        .model
        .memory
        .as_deref()
        .map(|s| {
            s.split(" | ")
                .map(str::trim)
                .filter(|seg| !seg.is_empty())
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();

    WeightPlanSummary {
        badge,
        details,
        memory_lines,
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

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
    fn chart_window_filters_throughput_spec_and_hardware_series() {
        let h = make_history();
        let pal = FlyxPalette::dark();

        // 60s window excludes sec=450 (which had a huge out=500 spike) and sec=900
        assert_eq!(compute_peak_decode(&h, 1000.0, 60.0), Some(100.0));
        // 10m window includes sec=450
        assert_eq!(compute_peak_decode(&h, 1000.0, 600.0), Some(500.0));

        let tp_60 = build_throughput_series(&h, 1000.0, 60.0, pal);
        assert_eq!(tp_60.len(), 2);
        assert_eq!(tp_60[0].points.len(), 4); // 950, 995, 998, 1000
        assert_eq!(tp_60[1].points.len(), 4);

        let tp_10m = build_throughput_series(&h, 1000.0, 600.0, pal);
        assert_eq!(tp_10m[0].points.len(), 6);

        let spec_60 = build_spec_series(&h, 1000.0, 60.0, Some(6), pal);
        assert_eq!(spec_60.len(), 2);
        assert!((spec_60[0].min_top - 7.0).abs() < 1e-6);
        // 1 + 30/10 = 4.0 tok/round, 30/40 = 75%
        assert!((spec_60[0].points[0].1 - 4.0).abs() < 1e-6);
        assert!((spec_60[1].points[0].1 - 75.0).abs() < 1e-6);

        let (hw_60, has_pcie) = build_hardware_series(&h, 1000.0, 60.0, true, pal);
        assert!(has_pcie);
        assert_eq!(hw_60.len(), 6); // GPU, CPU, VRAM, RAM, H2D, D2H
        assert_eq!(hw_60[0].points.len(), 4);
        assert!((hw_60[2].points[0].1 - 50.0).abs() < 1e-6); // VRAM 12/24 GB = 50%
        assert!((hw_60[3].points[0].1 - 25.0).abs() < 1e-6); // RAM 16/64 GB = 25%
        assert!((hw_60[4].points[0].1 - 4.0).abs() < 1e-6); // H2D 4 GB/s
        assert!((hw_60[5].points[0].1 - 1.5).abs() < 1e-6); // D2H 1.5 GB/s

        // Without GPU device: CPU + RAM only, no PCIe axis
        let (hw_cpu, has_pcie_cpu) = build_hardware_series(&h, 1000.0, 60.0, false, pal);
        assert!(!has_pcie_cpu);
        assert_eq!(hw_cpu.len(), 2);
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
        let s = build_now_summary(&prefill_snap, DisplayPhase::Prefill, Lang::En, false);
        assert!((s.progress_frac.unwrap() - 0.5).abs() < 1e-6);
        assert!(s.side.contains("3,200 tok/s"));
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
        let d = build_now_summary(&decode_snap, DisplayPhase::Decode, Lang::En, false);
        assert!((d.progress_frac.unwrap() - 0.25).abs() < 1e-6);
        assert!(d.side.contains("145.6 tok/s"));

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
        let f = build_now_summary(&fetch_snap, DisplayPhase::Fetching, Lang::En, false);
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
        let oom = build_now_summary(&oom_snap, DisplayPhase::None, Lang::En, false);
        assert_eq!(oom.vram_oom_needed, Some(2_500_000_000));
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
        let ie = build_now_summary(&idle_err_snap, DisplayPhase::Idle, Lang::En, true);
        assert!(ie.buttons.contains(&NowButton::ViewRequest(Some("req-42".into()))));
    }

    #[test]
    fn computes_speeds_speculation_cache_and_weight_plan() {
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
        let (used, cap, frac) = compute_context_usage(&snap);
        assert_eq!(used, 16384);
        assert_eq!(cap, 65536);
        assert!((frac - 0.25).abs() < 1e-6);

        let plan = extract_weight_plan(&snap);
        assert_eq!(plan.badge, Some(("Dynamic paging".into(), true)));
        assert!(plan.details.iter().any(|l| l.contains("epoch 3")));
        assert!(plan.details.iter().any(|l| l.contains("Host paged")));
        assert_eq!(plan.memory_lines.len(), 2);

        let st = request_status_style(served[0], Lang::En, FlyxPalette::light());
        assert_eq!(st.label, "Replaced");
        assert_eq!(
            st.tooltip.as_deref(),
            Some("Replaced by a newer request")
        );
    }

    #[test]
    fn covers_request_status_badges_cpu_disk_line_and_chart_windows() {
        let pal = FlyxPalette::dark();
        let mk = |status: &str, err: Option<&str>| RecentRequest {
            status: status.into(),
            error: err.map(ToOwned::to_owned),
            ..Default::default()
        };

        assert_eq!(request_status_style(&mk("stop", None), Lang::En, pal).label, "Done");
        assert_eq!(
            request_status_style(&mk("tool_calls", None), Lang::En, pal).label,
            "Tool calls"
        );
        assert_eq!(
            request_status_style(&mk("cancelled", None), Lang::En, pal).label,
            "Cancelled"
        );
        assert_eq!(
            request_status_style(&mk("length", None), Lang::En, pal).label,
            "Length"
        );
        let err_st = request_status_style(&mk("error", Some("boom")), Lang::En, pal);
        assert_eq!(err_st.label, "Error");
        assert_eq!(err_st.tooltip.as_deref(), Some("boom"));

        assert_eq!(format_cpu_disk_line(None, None, None), "CPU -% · Disk -");
        assert_eq!(
            format_cpu_disk_line(Some(42.0), Some(12_500_000.0), Some(2_500_000.0)),
            "CPU 42% · Disk 12.5/2.5 MB/s"
        );

        assert_eq!(ChartWindow::Sec60.span_secs(), 60.0);
        assert_eq!(ChartWindow::Min2.span_secs(), 120.0);
        assert_eq!(ChartWindow::Min10.span_secs(), 600.0);
        assert_eq!(ChartWindow::Sec60.axis_start_label(), "-60s");
        assert_eq!(ChartWindow::Min10.axis_start_label(), "-10 min");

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
        let ld = build_now_summary(&loading_snap, DisplayPhase::Loading, Lang::En, false);
        assert!(ld.indeterminate);
        assert!(ld.side.contains("4.20 s"));

        let unloaded_snap = TelemetrySnapshot {
            model: TelemetryModelInfo {
                id: Some("qwen3".into()),
                ..Default::default()
            },
            ..Default::default()
        };
        let un = build_now_summary(&unloaded_snap, DisplayPhase::Unloaded, Lang::En, false);
        assert!(un.buttons.contains(&NowButton::OpenModel));

        let idle_snap = TelemetrySnapshot {
            model: TelemetryModelInfo {
                id: Some("qwen3".into()),
                loaded: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let idl = build_now_summary(&idle_snap, DisplayPhase::Idle, Lang::En, true);
        assert!(idl.buttons.contains(&NowButton::SetUpClient));
        assert!(idl.buttons.contains(&NowButton::OpenChat));
    }
}
