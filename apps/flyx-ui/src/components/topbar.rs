// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The window's own title bar (FLYX lockup, page, active model pill + action menu, theme selector,
//! 7-language dropdown, window buttons) and the auth/offline notice banner.

use crate::api::types::LoadStateKind;
use crate::api::worker::WorkerCommand;
use crate::components::kit::{self, Tone};
use crate::components::marks::{Mark, render_mark};
use crate::format::{fmt_u64, short_device};
use crate::i18n::{Lang, t};
use crate::state::{AppState, ConfirmAction, Tab};
use crate::telemetry::{DisplayPhase, PhaseTone, display_phase};
use crate::theme::{FlyxPalette, ThemeMode};
use cpui::{
    Align, CursorIcon, IconName, LineCap, LineJoin, Path, Rect, Side, StrokeStyle, Ui,
};

/// Height of the bar that stands in for the window's title bar.
pub const TOPBAR_H: f32 = 48.0;

/// Renders the top bar: brand and page at the left, the served model and the console's own settings
/// at the right, then the window's buttons.  Its empty space drags the window.
pub fn render_topbar(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let system = ui.title_bar_insets();

    ui.row()
        .w_fill()
        .h(TOPBAR_H)
        .pl(if system.left > 0.0 { system.left + 8.0 } else { 16.0 })
        .pr(if WINDOW_BUTTONS { 0.0 } else { 12.0 })
        .gap(8)
        .items_center()
        .drag_window()
        .children(|ui| {
            render_mark(ui, Mark::Lockup, 24.0, palette.text);
            ui.text("/").text_color(palette.faint);
            ui.text(t(lang, state.tab.title()))
                .font_semibold()
                .text_size(13.0);
            ui.spacer();
            render_model_chip(ui, state, palette);
            render_theme_menu(ui, state);
            render_lang_menu(ui, state);
            if WINDOW_BUTTONS {
                render_window_buttons(ui, lang, palette);
            }
        });
}

/// Whether the window's buttons are drawn here: macOS keeps its own over the bar's left end.
const WINDOW_BUTTONS: bool = !cfg!(target_os = "macos");

#[derive(Clone, Copy, PartialEq)]
enum WindowButton {
    Minimize,
    Maximize,
    Restore,
    Close,
}

fn render_window_buttons(ui: &mut Ui<'_>, lang: Lang, palette: FlyxPalette) {
    ui.column().w(1).h(18).bg(palette.border).children(|_| {});
    ui.row().h_fill().pr(4).children(|ui| {
        if window_button(ui, WindowButton::Minimize, &t(lang, "Minimize"), palette) {
            ui.minimize_window();
        }
        let maximized = ui.window_maximized();
        let (kind, name) = if maximized {
            (WindowButton::Restore, "Restore")
        } else {
            (WindowButton::Maximize, "Maximize")
        };
        if window_button(ui, kind, &t(lang, name), palette) {
            ui.set_window_maximized(!maximized);
        }
        if window_button(ui, WindowButton::Close, &t(lang, "Close"), palette) {
            ui.request_close();
        }
    });
}

/// One window button.  The button itself is unseen and as high as the bar, so the corner is easy to
/// hit; over it a smaller tile and the glyph are painted.
fn window_button(ui: &mut Ui<'_>, kind: WindowButton, name: &str, p: FlyxPalette) -> bool {
    const W: f32 = 40.0;
    const TILE: Rect = Rect::new((W - 32.0) * 0.5, (TOPBAR_H - 28.0) * 0.5, 32.0, 28.0);
    const GLYPH: f32 = 10.0;
    let mut unseen = ui.theme();
    unseen.control_height = TOPBAR_H;
    unseen.muted = unseen.muted.alpha(0.0);
    unseen.foreground = unseen.foreground.alpha(0.0);
    let focused = ui.window_focused();

    ui.stack().size(W, TOPBAR_H).children(|ui| {
        let response = ui.with_theme(unseen, |ui| {
            let button = ui.button(name).ghost().w(W).icon(IconName::Minus).icon_only();
            let button = button.tab_stop(false).tooltip(name);
            match kind {
                WindowButton::Maximize | WindowButton::Restore => button.maximize_button(),
                _ => button,
            }
            .response()
        });
        let (fill, ink) = match kind {
            _ if !response.hovered() => (None, if focused { p.muted } else { p.faint }),
            WindowButton::Close => (Some(p.bad), p.on_bad),
            _ => (Some(p.surface_2), p.text),
        };
        let strength = if response.pressed() { 0.8 } else { 1.0 };
        ui.canvas(W, TOPBAR_H).pointer_events_none().paint(move |g| {
            if let Some(fill) = fill {
                g.rounded(TILE, 6.0, fill.alpha(strength));
            }
            let (x, y) = ((W - GLYPH) * 0.5, (TOPBAR_H - GLYPH) * 0.5);
            let mut path = Path::new();
            match kind {
                WindowButton::Minimize => {
                    let mid = TOPBAR_H * 0.5;
                    path.move_to(x, mid).line_to(x + GLYPH, mid);
                }
                WindowButton::Maximize => {
                    path.rounded_rect(Rect::new(x, y, GLYPH, GLYPH), 2.5);
                }
                WindowButton::Restore => {
                    path.rounded_rect(Rect::new(x - 0.5, y + 2.0, 8.5, 8.5), 2.0);
                    path.move_to(x + 2.5, y - 0.5)
                        .line_to(x + 8.0, y - 0.5)
                        .quad_to(x + 10.5, y - 0.5, x + 10.5, y + 2.0)
                        .line_to(x + 10.5, y + 7.5);
                }
                WindowButton::Close => {
                    path.move_to(x, y).line_to(x + GLYPH, y + GLYPH);
                    path.move_to(x + GLYPH, y).line_to(x, y + GLYPH);
                }
            }
            let style = StrokeStyle::new(1.4).cap(LineCap::Round).join(LineJoin::Round);
            g.stroke_path(&path, style, ink);
        });
        response.clicked()
    })
}

fn render_model_chip(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    let lang = state.lang;
    let tm = state.telemetry.as_ref();
    let phase = display_phase(tm);
    let offline = state.offline;
    let failed = phase == DisplayPhase::None
        && tm.is_some_and(|t| t.load.state == LoadStateKind::Failed && t.model.id.is_none());

    let chip_name = tm
        .and_then(|t| t.model.id.as_deref().or(t.load.target.as_deref()))
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| t(lang, "No model").into_owned());

    let (tone, badge_label) = if offline {
        (Tone::Bad, t(lang, "Offline").into_owned())
    } else if failed {
        (Tone::Bad, t(lang, "Failed").into_owned())
    } else {
        let tone = match phase.tone() {
            PhaseTone::Ok => Tone::Ok,
            PhaseTone::Warn => Tone::Warn,
            PhaseTone::Bad => Tone::Bad,
            PhaseTone::Neutral => Tone::Neutral,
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
        (tone, format!("{}{}", t(lang, phase.label()), suffix))
    };

    let show_badge = offline || failed || phase != DisplayPhase::None;

    let (_, trigger) = ui
        .row()
        .h(32)
        .max_w(520)
        .pl(10)
        .pr(if show_badge { 5.0 } else { 9.0 })
        .gap(8)
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .items_center()
        .hover(|s| s.border(1, palette.accent))
        .children_with_response(|ui| {
            ui.icon(IconName::Cube).size(16).text_color(palette.accent);
            ui.text(&chip_name)
                .font_semibold()
                .text_size(13)
                .truncate();
            if show_badge {
                kit::badge(ui, tone, true, &badge_label);
            }
            ui.icon(IconName::ChevronDown)
                .size(12)
                .text_color(palette.faint);
        });
    if trigger.hovered() {
        ui.set_cursor(CursorIcon::Pointer);
    }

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
                .icon(IconName::Cube)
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
        .button(t(lang, "Language"))
        .ghost()
        .small()
        .icon(IconName::Globe)
        .icon_only()
        .tooltip(format!("{}: {}", t(lang, "Language"), lang.label()))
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
