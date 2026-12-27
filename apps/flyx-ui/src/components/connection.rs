// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! What shows while the server is out of reach: a card in place of the page before it ever
//! answered, a line over the page once it had.

use crate::api::client::normalize_base_url;
use crate::api::worker::{ConnectionNotice, WorkerCommand};
use crate::components::kit::{self, Tone};
use crate::i18n::t;
use crate::state::AppState;
use crate::storage::DEFAULT_SERVER_URL;
use crate::theme::FlyxPalette;
use cpui::{Align, IconName, Ui};

/// The icon, the tone and the one line for why the server is out of reach.
fn reason(state: &AppState, notice: &ConnectionNotice) -> (IconName, Tone, String) {
    let lang = state.lang;
    if notice.needs_api_key {
        return (IconName::Key, Tone::Warn, t(lang, &notice.message).into_owned());
    }
    if !notice.offline {
        let denied = "Access denied (HTTP 403). Enable LAN management or configure an API key.";
        return (IconName::Lock, Tone::Bad, t(lang, denied).into_owned());
    }
    let line = if let Some(status) = &state.server_spawn_status {
        status.clone()
    } else if notice.message.starts_with("Unsupported telemetry") {
        t(lang, "This server is of another version. Update FLYX.").into_owned()
    } else {
        t(lang, "The server does not answer: stopped, or restarting. Retrying.").into_owned()
    };
    (IconName::WifiOff, Tone::Bad, line)
}

/// The API key to type and to use, the button beside it.
fn key_field(ui: &mut Ui<'_>, state: &mut AppState, slim: bool) {
    let lang = state.lang;
    let field = ui.text_input(&mut state.api_key_draft).placeholder(t(lang, "API key"));
    let field = field.password().revealable();
    let field = if slim { field.small().w(200) } else { field.w_fill() };
    let entered = field.response().submitted();
    let button = ui.button(t(lang, "Use key"));
    let button = if slim { button.outline().small() } else { button.primary() };
    if (button.clicked() || entered) && !state.api_key_draft.trim().is_empty() {
        state.apply_api_key(state.api_key_draft.clone());
    }
}

/// A slim line over the page, in the tint of what is wrong.
pub fn render_notice_bar(ui: &mut Ui<'_>, state: &mut AppState) {
    let Some(notice) = state.notice.clone().filter(|_| !state.notice_closed) else {
        return;
    };
    let lang = state.lang;
    let (icon, tone, line) = reason(state, &notice);
    let p = FlyxPalette::from_ui(ui);
    let (ink, _) = tone.colors(&p);
    let fill = if tone == Tone::Warn { p.hint_warn_bg() } else { p.hint_bad_bg() };

    let bar = ui.row().w_fill().min_h(40).pl(24).pr(12).py(5).gap(10).rounded(8).bg(fill);
    bar.items_center().children(|ui| {
        ui.icon(icon).size(16).text_color(ink);
        let text = ui.text(line).text_size(13).w_fill();
        text.when(!notice.needs_api_key, |text| text.tooltip(&notice.message));
        if notice.offline {
            if state.is_loopback_server()
                && !state.local_server_running
                && ui.button(t(lang, "Start the local server")).outline().small().clicked()
            {
                state.start_local_server_requested = true;
            }
            if ui.button(t(lang, "Retry")).outline().small().clicked() {
                state.send_cmd(WorkerCommand::NudgeTelemetry);
            }
        } else {
            key_field(ui, state, true);
        }
        let close = ui.button(t(lang, "Close")).ghost().small().icon(IconName::Close).icon_only();
        if close.tooltip(t(lang, "Close")).clicked() {
            state.notice_closed = true;
        }
    });
}

/// Stands in the middle of the page until the server first answers.
pub fn render_connection(ui: &mut Ui<'_>, state: &mut AppState) {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    ui.column().fill().center().children(|ui| {
        let Some(notice) = state.notice.clone() else {
            ui.column().gap(8).items_center().children(|ui| {
                ui.row().gap(10).items_center().children(|ui| {
                    ui.spinner().size(16);
                    ui.text(t(lang, "Connecting")).muted();
                });
                ui.text(&state.server_url).mono().text_size(12).text_color(p.faint);
            });
            return;
        };
        let (icon, _, line) = reason(state, &notice);
        kit::panel(ui).max_w(440).p(24).gap(20).children(|ui| {
            ui.column().w_fill().gap(14).items_center().children(|ui| {
                kit::icon_tile(ui, 44.0, icon, Tone::Neutral);
                let text = ui.text(line).text_size(14).w_fill().text_align(Align::Center);
                text.when(!notice.needs_api_key, |text| text.tooltip(&notice.message));
            });
            if !notice.offline {
                ui.row().w_fill().gap(8).items_center().children(|ui| key_field(ui, state, false));
                let at = ui.text(&state.server_url).mono().text_size(12).text_color(p.faint);
                at.w_fill().text_align(Align::Center);
                return;
            }
            ui.column().w_fill().gap(10).children(|ui| {
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    let address = ui.text_input(&mut state.server_url_draft);
                    let address = address.placeholder(DEFAULT_SERVER_URL).mono().w_fill().response();
                    let retry = ui.button(t(lang, "Retry")).outline().clicked();
                    if address.submitted() || retry {
                        let asked = normalize_base_url(&state.server_url_draft);
                        if asked == state.server_url {
                            state.send_cmd(WorkerCommand::NudgeTelemetry);
                        } else {
                            state.apply_server_url(asked);
                        }
                    }
                });
                if state.is_loopback_server() {
                    let start = ui.button(t(lang, "Start the local server")).primary().w_fill();
                    if start.loading(state.local_server_running).clicked() {
                        state.start_local_server_requested = true;
                    }
                }
            });
        });
    });
}
