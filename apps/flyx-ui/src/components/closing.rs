// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Closing the window while a server on this machine answers: leave both in the background, or end
//! both. `app.rs` carries out what is chosen here.

use crate::i18n::t;
use crate::state::AppState;
use crate::storage::OnClose;
use crate::telemetry::display_phase;
use crate::theme::FlyxPalette;
use cpui::Ui;

const DIALOG_KEY: &str = "flyx.closing";

/// How far a close has come.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Closing {
    Asking,
    ToBackground,
    /// The server is being told to end; the console follows it.
    Stopping,
    /// The server did not end, for this reason.
    Failed(String),
}

/// The window's close button. Returns whether the console just ends, with no server here to keep or
/// to stop; otherwise `state.closing` says what comes next.
pub fn requested(state: &mut AppState) -> bool {
    let serving_here = state.is_loopback_server() && !state.offline && state.telemetry.is_some();
    if !serving_here || state.closing == Some(Closing::Stopping) {
        return true;
    }
    state.closing = Some(match state.store.on_close {
        OnClose::Ask => Closing::Asking,
        OnClose::Background => Closing::ToBackground,
        OnClose::Quit => Closing::Stopping,
    });
    false
}

/// The question, or why the server did not end.
pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let failure = match &state.closing {
        Some(Closing::Asking) => None,
        Some(Closing::Failed(why)) => Some(why.clone()),
        _ => {
            if ui.is_dialog_open(DIALOG_KEY) {
                ui.close_dialog(DIALOG_KEY);
            }
            return;
        }
    };
    if !ui.is_dialog_open(DIALOG_KEY) {
        state.close_remember = false;
        ui.open_dialog(DIALOG_KEY);
    }
    match failure {
        None => ask(ui, state),
        Some(why) => failed(ui, state, &why),
    }
    if ui.dialog_dismissed(DIALOG_KEY) {
        state.closing = None;
    }
}

fn ask(ui: &mut Ui<'_>, state: &mut AppState) {
    let lang = state.lang;
    let warn = FlyxPalette::from_ui(ui).warn;
    let mut chosen = None;
    ui.dialog(DIALOG_KEY).title(t(lang, "Close FLYX?")).children(|ui| {
        let what = if cfg!(windows) {
            "In the background the server keeps answering and FLYX waits in the system tray. Quitting stops the server and unloads the model."
        } else if cfg!(target_os = "macos") {
            "In the background the server keeps answering and FLYX waits in the menu bar. Quitting stops the server and unloads the model."
        } else {
            "In the background the server keeps answering and the window is minimized. Quitting stops the server and unloads the model."
        };
        ui.text(t(lang, what)).muted().w_fill();
        if display_phase(state.telemetry.as_ref()).is_busy_inference() {
            ui.text(t(lang, "A request is being answered: quitting cuts it off."))
                .text_color(warn)
                .w_fill();
        }
        ui.column().gap(2).pt(4).pb(8).children(|ui| {
            ui.checkbox(&mut state.close_remember, t(lang, "Remember my choice"));
            ui.text(t(lang, "It can be changed in Server settings.")).text_size(12.5).muted().ml(24);
        });
        ui.flow().w_fill().gap(8).justify_end().children(|ui| {
            if ui.button(t(lang, "Quit with the server")).outline().clicked() {
                chosen = Some((OnClose::Quit, Closing::Stopping));
            }
            if ui.button(t(lang, "Keep in the background")).primary().clicked() {
                chosen = Some((OnClose::Background, Closing::ToBackground));
            }
        });
    });
    if let Some((choice, next)) = chosen {
        if state.close_remember {
            state.store.on_close = choice;
            state.persist_store();
        }
        state.closing = Some(next);
    }
}

fn failed(ui: &mut Ui<'_>, state: &mut AppState, why: &str) {
    let lang = state.lang;
    ui.dialog(DIALOG_KEY).title(t(lang, "The server could not be stopped")).children(|ui| {
        ui.text(why).muted().w_fill();
        ui.flow().w_fill().pt(8).gap(8).justify_end().children(|ui| {
            if ui.button(t(lang, "Close the console only")).outline().clicked() {
                ui.close_window();
            }
            if ui.button(t(lang, "Cancel")).primary().clicked() {
                state.closing = None;
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::TelemetrySnapshot;

    fn serving(url: &str, on_close: OnClose) -> AppState {
        let mut state =
            AppState::from_store_and_overrides(Some(url.to_owned()), None, None, None, None);
        state.telemetry = Some(TelemetrySnapshot::default());
        state.offline = false;
        state.store.on_close = on_close;
        state
    }

    #[test]
    fn a_server_here_is_asked_about_or_dealt_with_as_remembered() {
        let here = "http://127.0.0.1:8080";
        for (saved, next) in [
            (OnClose::Ask, Closing::Asking),
            (OnClose::Background, Closing::ToBackground),
            (OnClose::Quit, Closing::Stopping),
        ] {
            let mut state = serving(here, saved);
            assert!(!requested(&mut state), "{saved:?} keeps the window");
            assert_eq!(state.closing, Some(next));
        }
        let mut stopping = serving(here, OnClose::Quit);
        assert!(!requested(&mut stopping));
        assert!(requested(&mut stopping), "a second close does not wait for the server");
    }

    #[test]
    fn with_no_server_here_the_console_just_ends() {
        let mut elsewhere = serving("http://192.168.1.5:8080", OnClose::Quit);
        assert!(requested(&mut elsewhere));
        let mut gone = serving("http://127.0.0.1:8080", OnClose::Quit);
        gone.offline = true;
        assert!(requested(&mut gone));
        assert_eq!((elsewhere.closing, gone.closing), (None, None));
    }
}
