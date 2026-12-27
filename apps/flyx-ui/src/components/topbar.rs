// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Global top bar (sidebar toggle, FLYX lockup, page breadcrumb, active model
//! pill + action menu, theme selector, 7-language dropdown) and auth/offline
//! notice banner.

use crate::api::types::LoadStateKind;
use crate::api::worker::WorkerCommand;
use crate::components::charts::render_brand_lockup;
use crate::format::{fmt_u64, short_device};
use crate::i18n::{Lang, t};
use crate::state::{AppState, ConfirmAction, Tab};
use crate::telemetry::{DisplayPhase, PhaseTone, display_phase};
use crate::theme::{FlyxPalette, ThemeMode};
use cpui::{Align, IconName, Rect, Side, Ui};

#[cfg(target_os = "macos")]
const SIDEBAR_SHORTCUT_HINT: &str = "Cmd+[";
#[cfg(not(target_os = "macos"))]
const SIDEBAR_SHORTCUT_HINT: &str = "Ctrl+[";

/// Renders the 48 px top application bar.
pub fn render_topbar(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    ui.row()
        .w_fill()
        .h(48)
        .px(14)
        .gap(10)
        .bg(palette.surface)
        .border(1, palette.border)
        .items_center()
        .children(|ui| {
            // Left: Sidebar toggle + Brand lockup + breadcrumb
            let collapse_icon = if state.sidebar_collapsed {
                IconName::SidebarCollapsed
            } else {
                IconName::Sidebar
            };
            if ui
                .button(t(lang, "Toggle sidebar"))
                .ghost()
                .small()
                .icon(collapse_icon)
                .icon_only()
                .tooltip(if state.sidebar_collapsed {
                    format!("{} ({SIDEBAR_SHORTCUT_HINT})", t(lang, "Expand sidebar"))
                } else {
                    format!("{} ({SIDEBAR_SHORTCUT_HINT})", t(lang, "Collapse sidebar"))
                })
                .clicked()
            {
                state.set_sidebar_collapsed(!state.sidebar_collapsed);
            }

            let brand_resp = render_brand_lockup(ui, palette, 22.0);
            if brand_resp.clicked() {
                state.switch_tab(Tab::Overview);
            }

            ui.text("/").muted();
            ui.text(t(lang, state.tab.title()))
                .font_semibold()
                .text_size(14.0);

            ui.spacer();

            // Right 1: Active model chip + phase badge + dropdown actions
            render_model_chip(ui, state, palette);

            // Right 2: Theme selector dropdown
            render_theme_menu(ui, state);

            // Right 3: Language selector dropdown (all 7 languages)
            render_lang_menu(ui, state);
        });
}

fn render_model_chip(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    let lang = state.lang;
    let tm = state.telemetry.as_ref();
    let phase = display_phase(tm);
    let offline = state.offline;

    let chip_name = tm
        .and_then(|t| t.model.id.as_deref().or(t.load.target.as_deref()))
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| t(lang, "No model").into_owned());

    let (dot_color, badge_label) = if offline {
        (palette.bad, t(lang, "Offline").into_owned())
    } else {
        let col = match phase.tone() {
            PhaseTone::Ok => palette.ok,
            PhaseTone::Warn => palette.warn,
            PhaseTone::Bad => palette.bad,
            PhaseTone::Neutral => palette.faint,
        };
        let suffix = match phase {
            DisplayPhase::Fetching => tm
                .and_then(|t| t.load.progress.as_ref())
                .filter(|p| p.total > 0)
                .map(|p| {
                    let pct = ((u128::from(p.done) * 100) / u128::from(p.total)).min(100);
                    format!(" {pct}%")
                })
                .unwrap_or_default(),
            DisplayPhase::Prefill => tm
                .and_then(|t| match (t.state.prefilled, t.state.prompt_tokens) {
                    (Some(pf), Some(pt)) if pt > 0 => {
                        let pct = ((u64::from(pf) * 100) / u64::from(pt)).min(100);
                        Some(format!(" {pct}%"))
                    }
                    _ => None,
                })
                .unwrap_or_default(),
            _ => String::new(),
        };
        (col, format!("{}{}", t(lang, phase.label()), suffix))
    };

    let show_badge = offline || phase != DisplayPhase::None;

    let (_, trigger) = ui
        .row()
        .px(10)
        .py(5)
        .gap(8)
        .bg(palette.bg)
        .border(1, palette.border)
        .rounded(6)
        .items_center()
        .hover(|s| s.bg(palette.surface_2))
        .children_with_response(|ui| {
            ui.icon(IconName::Layers).size(14).text_color(palette.muted);
            ui.text(&chip_name)
                .font_semibold()
                .text_size(13.0)
                .truncate();
            if show_badge {
                ui.canvas(8, 8).pointer_events_none().paint(move |p| {
                    p.rounded(Rect::new(0.0, 0.0, 8.0, 8.0), 4.0, dot_color);
                });
                ui.text(&badge_label).text_sm().muted();
            }
            ui.icon(IconName::ChevronDown)
                .size(13)
                .text_color(palette.muted);
        });

    let loaded_want = tm.and_then(|t| t.load.loaded.clone());
    let remembered = tm.and_then(|t| t.load.remembered.clone());
    let model_id = tm.and_then(|t| t.model.id.clone()).filter(|s| !s.is_empty());
    let busy = tm.is_some_and(|t| t.load.state.is_busy());
    let is_fetching = tm.is_some_and(|t| t.load.state == LoadStateKind::Fetching);
    let subline = tm
        .map(|tm| {
            if busy {
                phase.label().to_owned()
            } else if tm.model.loaded {
                let mut parts = Vec::new();
                if let Some(ref d) = tm.model.device {
                    parts.push(short_device(d).to_owned());
                }
                if let Some(ref b) = tm.model.backend {
                    parts.push(b.clone());
                }
                if let Some(c) = tm.model.context {
                    parts.push(format!("ctx {}", fmt_u64(c as u64)));
                }
                parts.join(" · ")
            } else if remembered.is_some() {
                t(lang, "not loaded").into_owned()
            } else {
                t(lang, "No model loaded").into_owned()
            }
        })
        .unwrap_or_else(|| t(lang, "Connecting…").into_owned());

    let mut load_remembered = false;
    let mut stop_fetch = false;
    let mut confirm_reload: Option<crate::api::types::LoadWant> = None;
    let mut confirm_unload: Option<String> = None;
    let mut go_tab: Option<Tab> = None;

    ui.dropdown_menu(&trigger)
        .side(Side::Bottom)
        .align(Align::End)
        .children(|ui| {
            ui.menu_label(format!("{chip_name}  ({subline})"));
            ui.menu_separator();

            if model_id.is_none() && !busy && remembered.is_some()
                && ui
                    .menu_item(t(lang, "Load model"))
                    .icon(IconName::Play)
                    .clicked()
            {
                load_remembered = true;
            }
            if is_fetching
                && ui
                    .menu_item(t(lang, "Stop fetching"))
                    .icon(IconName::Stop)
                    .danger()
                    .clicked()
            {
                stop_fetch = true;
            }
            if model_id.is_some() && !busy {
                if let Some(ref lw) = loaded_want
                    && ui
                        .menu_item(t(lang, "Reload"))
                        .icon(IconName::Refresh)
                        .clicked()
                {
                    confirm_reload = Some(lw.clone());
                }
                if ui
                    .menu_item(t(lang, "Unload"))
                    .icon(IconName::Power)
                    .danger()
                    .clicked()
                {
                    confirm_unload = model_id.clone();
                }
                ui.menu_separator();
            }

            if ui
                .menu_item(t(lang, "Model settings"))
                .icon(IconName::Layers)
                .clicked()
            {
                go_tab = Some(Tab::Model);
            }
            if ui
                .menu_item(t(lang, "Logs"))
                .icon(IconName::Terminal)
                .clicked()
            {
                go_tab = Some(Tab::Logs);
            }
        });

    if load_remembered && let Some(want) = remembered {
        state.send_cmd(WorkerCommand::LoadModel { want });
    }
    if stop_fetch {
        state.send_cmd(WorkerCommand::CancelFetch);
    }
    if let Some(want) = confirm_reload {
        state.confirm_action = Some(ConfirmAction::ReloadModel(Box::new(want)));
    }
    if let Some(name) = confirm_unload {
        state.confirm_action = Some(ConfirmAction::UnloadModel(name));
    }
    if let Some(tab) = go_tab {
        state.switch_tab(tab);
    }
}

fn render_theme_menu(ui: &mut Ui<'_>, state: &mut AppState) {
    let lang = state.lang;
    let is_dark = ui.theme().is_dark();
    let icon = if is_dark {
        IconName::Moon
    } else {
        IconName::Sun
    };
    let trigger = ui
        .button(t(lang, "Theme"))
        .ghost()
        .small()
        .icon(icon)
        .icon_only()
        .tooltip(format!(
            "{}: {}",
            t(lang, "Theme"),
            t(lang, state.theme_mode.label())
        ))
        .response();

    let mut chosen: Option<ThemeMode> = None;
    ui.dropdown_menu(&trigger)
        .side(Side::Bottom)
        .align(Align::End)
        .children(|ui| {
            for &mode in ThemeMode::ALL {
                let item_icon = match mode {
                    ThemeMode::System => IconName::Contrast,
                    ThemeMode::Light => IconName::Sun,
                    ThemeMode::Dark => IconName::Moon,
                };
                if ui
                    .menu_item(t(lang, mode.label()))
                    .icon(item_icon)
                    .checked(state.theme_mode == mode)
                    .clicked()
                {
                    chosen = Some(mode);
                }
            }
        });

    if let Some(mode) = chosen {
        state.set_theme_mode(mode);
        ui.set_appearance(mode.to_appearance());
    }
}

fn render_lang_menu(ui: &mut Ui<'_>, state: &mut AppState) {
    let lang = state.lang;
    let trigger = ui
        .button(lang.label())
        .ghost()
        .small()
        .icon(IconName::Globe)
        .tooltip(t(lang, "Language"))
        .response();

    let mut chosen: Option<Lang> = None;
    ui.dropdown_menu(&trigger)
        .side(Side::Bottom)
        .align(Align::End)
        .children(|ui| {
            for &candidate in Lang::ALL {
                if ui
                    .menu_item(candidate.label())
                    .checked(state.lang == candidate)
                    .clicked()
                {
                    chosen = Some(candidate);
                }
            }
        });

    if let Some(new_lang) = chosen {
        state.set_lang(new_lang);
    }
}

/// Renders the global auth (`401` API key input) or offline/spawn notice bar above the active page.
pub fn render_notice_bar(ui: &mut Ui<'_>, state: &mut AppState) {
    let Some(notice) = state.notice.clone() else {
        return;
    };
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    let (bg, border, icon, icon_col) = if notice.needs_api_key {
        (
            palette.hint_warn_bg(),
            palette.warn_line,
            IconName::Key,
            palette.warn,
        )
    } else if notice.offline {
        (
            palette.hint_bad_bg(),
            palette.hint_bad_border(),
            IconName::WifiOff,
            palette.bad,
        )
    } else {
        (
            palette.hint_bad_bg(),
            palette.hint_bad_border(),
            IconName::Lock,
            palette.bad,
        )
    };

    let mut submit_key = false;
    let mut retry_poll = false;
    let mut start_local = false;
    let mut open_settings = false;

    ui.row()
        .w_fill()
        .px(14)
        .py(10)
        .gap(12)
        .bg(bg)
        .border(1, border)
        .rounded(8)
        .items_center()
        .children(|ui| {
            ui.icon(icon).size(18).text_color(icon_col);
            ui.column().w_fill().gap(2).children(|ui| {
                ui.text(t(lang, &notice.message)).font_semibold().w_fill();
                if let Some(ref spawn_msg) = state.server_spawn_status {
                    ui.text(spawn_msg).text_sm().muted().w_fill();
                } else if notice.offline {
                    ui.text(format!(
                        "{} {}",
                        t(lang, "Target server:"),
                        state.server_url
                    ))
                    .text_sm()
                    .mono()
                    .muted();
                }
            });

            if notice.needs_api_key {
                ui.row().gap(6).items_center().children(|ui| {
                    let inp = ui
                        .text_input(&mut state.api_key_draft)
                        .placeholder(t(lang, "API key"))
                        .password()
                        .revealable()
                        .small()
                        .w(200)
                        .response();
                    if inp.submitted() {
                        submit_key = true;
                    }
                    if ui.button(t(lang, "Use key")).primary().small().clicked() {
                        submit_key = true;
                    }
                });
            } else if notice.offline {
                ui.row().gap(6).items_center().children(|ui| {
                    if state.is_loopback_server() && !state.local_server_running
                        && ui
                            .button(t(lang, "Start local flyx serve"))
                            .primary()
                            .small()
                            .icon(IconName::Play)
                            .clicked()
                    {
                        start_local = true;
                    }
                    if ui
                        .button(t(lang, "Retry"))
                        .outline()
                        .small()
                        .icon(IconName::Refresh)
                        .clicked()
                    {
                        retry_poll = true;
                    }
                });
            } else {
                ui.row().gap(6).items_center().children(|ui| {
                    if state.tab != Tab::Settings
                        && ui
                            .button(t(lang, "Settings"))
                            .outline()
                            .small()
                            .icon(IconName::Settings)
                            .clicked()
                    {
                        open_settings = true;
                    }
                    if ui
                        .button(t(lang, "Retry"))
                        .outline()
                        .small()
                        .icon(IconName::Refresh)
                        .clicked()
                    {
                        retry_poll = true;
                    }
                });
            }
        });

    if submit_key {
        let key = state.api_key_draft.clone();
        state.apply_api_key(key);
    }
    if open_settings {
        state.switch_tab(Tab::Settings);
    }
    if retry_poll {
        state.send_cmd(WorkerCommand::NudgeTelemetry);
    }
    if start_local {
        state.start_local_server_requested = true;
    }
}
