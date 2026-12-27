// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Where a memory goes (the GPU's or the machine's): its parts, and the apps that use it, which
//! can be closed.  In a dialog, or inline on the Model page after a load that did not fit.

use crate::api::types::{
    CloseDeviceAppRequest, DeviceMemKind, DeviceProcessApp, DeviceProcessesSnapshot,
};
use crate::api::worker::WorkerCommand;
use crate::components::kit::{self, Tone, badge, dot, link};
use crate::format::{fmt_vram, gib_of, mem, short_device};
use crate::i18n::{Lang, t, t_err};
use crate::state::{AppState, ConfirmAction, VramRowStatus};
use crate::theme::FlyxPalette;
use cpui::{Align, Color, IconName, Rect, Sizing, Ui};

const INITIAL_LIMIT: usize = 8;
/// One app's row with the hairline over it.
const ROW_H: f32 = 41.0;
const FREED_BADGE_THRESHOLD: u64 = 16_000_000;
const RETRY_PRIMARY_THRESHOLD: u64 = 64_000_000;
const VRAM_DIALOG_KEY: &str = "flyx-vram-modal";

/// Syncs `cpui`'s modal dialog state with `state.vram_modal_kind` and renders `VramModal`.
pub fn render_vram_modal(ui: &mut Ui<'_>, state: &mut AppState) {
    let want_open = state.vram_modal_kind.is_some();
    let is_open = ui.is_dialog_open(VRAM_DIALOG_KEY);
    if want_open && !is_open {
        ui.open_dialog(VRAM_DIALOG_KEY);
    } else if !want_open && is_open {
        ui.close_dialog(VRAM_DIALOG_KEY);
    }

    let Some(kind) = state.vram_modal_kind else {
        return;
    };
    let title = match kind {
        DeviceMemKind::Vram => "VRAM",
        DeviceMemKind::Ram => "RAM",
    };
    let theme = ui.theme();
    ui.with_theme(kit::dialog_theme(ui), |ui| {
        ui.dialog(VRAM_DIALOG_KEY).title(t(state.lang, title)).children(|ui| {
            ui.with_theme(theme, |ui| render_vram_apps(ui, state, kind, true));
        });
    });

    if ui.dialog_dismissed(VRAM_DIALOG_KEY) {
        state.close_vram_modal();
    }
}

/// What the user asked of the list, done once it is drawn.
#[derive(Default)]
struct Asked {
    close: Option<String>,
    force: Option<(String, String)>,
}

/// A memory's parts, the apps that use it and the load to try again; `in_modal` adds the button
/// that closes the dialog around it.
pub fn render_vram_apps(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    kind: DeviceMemKind,
    in_modal: bool,
) {
    let snap = state.vram_apps.clone();
    let freed = match (&snap, state.vram_base_free) {
        (Some(s), Some(base)) => s.mem_free.saturating_sub(base),
        _ => 0,
    };
    let mut asked = Asked::default();

    ui.column().w_fill().gap(20).children(|ui| {
        if let Some(snap) = snap.as_ref().filter(|s| s.mem_total > 0) {
            render_parts(ui, state.lang, kind, snap);
        }
        ui.column().w_fill().gap(6).children(|ui| {
            render_apps_head(ui, state, kind, freed);
            render_need(ui, state, freed);
            render_apps(ui, state, kind, snap.as_ref(), &mut asked);
        });
        render_actions(ui, state, freed, in_modal);
    });

    if let Some(id) = asked.close {
        state.vram_row_status.insert(id.clone(), VramRowStatus::Closing);
        let req = CloseDeviceAppRequest { id, force: false, kind };
        state.send_cmd(WorkerCommand::CloseDeviceApp { req });
    }
    if let Some((id, name)) = asked.force {
        state.confirm_action = Some(ConfirmAction::ForceQuitApp { id, name, kind });
    }
}

/// How much is used, one bar of who uses it, and each share under its name.
fn render_parts(ui: &mut Ui<'_>, lang: Lang, kind: DeviceMemKind, snap: &DeviceProcessesSnapshot) {
    let p = FlyxPalette::from_ui(ui);
    let apps = snap.others_bytes.saturating_sub(snap.system_bytes);
    let parts: [(Color, &str, u64); 4] = [
        (p.mem_own, "FLYX", snap.own_bytes),
        (p.mem_other, "Other apps", apps),
        (p.mem_other.alpha(p.mem_other.a * 0.55), "System", snap.system_bytes),
        (p.faint, "Free", snap.mem_free),
    ];

    ui.column().w_fill().gap(12).children(|ui| {
        ui.row().w_fill().gap(5).items_baseline().children(|ui| {
            let used = gib_of(snap.mem_total.saturating_sub(snap.mem_free));
            ui.text(used).text_size(20).font_semibold().tabular_nums(true);
            let total = format!("/ {} GiB", gib_of(snap.mem_total));
            ui.text(total).text_size(13).muted().tabular_nums(true);
            ui.spacer();
            if let Some(device) = snap.device.as_ref().filter(|_| kind == DeviceMemKind::Vram) {
                ui.text(short_device(device)).text_size(12.5).muted().truncate();
            }
        });

        let total = snap.mem_total as f32;
        ui.canvas(Sizing::FILL, 8.0).pointer_events_none().paint(move |painter| {
            let (w, h) = painter.size();
            painter.rounded(Rect::new(0.0, 0.0, w, h), 4.0, p.border);
            let mut x = 0.0;
            for (color, _, bytes) in &parts[..3] {
                let part = (w * *bytes as f32 / total).min(w - x);
                if part >= 1.0 {
                    painter.rounded(Rect::new(x, 0.0, (part - 2.0).max(2.0), h), 4.0, *color);
                    x += part;
                }
            }
        });

        ui.grid_cols(4).w_fill().gap_x(16).items_start().children(|ui| {
            for (color, name, bytes) in parts {
                ui.column().w_fill().gap(3).children(|ui| {
                    ui.row().w_fill().gap(6).items_center().children(|ui| {
                        ui.stack().children(|ui| {
                            dot(ui, 8.0, color);
                            if name == "Free" {
                                ui.row().p(1).children(|ui| dot(ui, 6.0, p.surface));
                            }
                        });
                        ui.text(t(lang, name)).text_size(12.5).muted().truncate();
                    });
                    let bytes = mem(bytes);
                    ui.text(bytes).text_size(14).font_semibold().tabular_nums(true);
                });
            }
        });
    });
}

fn render_apps_head(ui: &mut Ui<'_>, state: &mut AppState, kind: DeviceMemKind, freed: u64) {
    let lang = state.lang;
    let title = match kind {
        DeviceMemKind::Vram => "Apps using VRAM",
        DeviceMemKind::Ram => "Apps using RAM",
    };
    ui.row().w_fill().h(28).gap(10).items_center().children(|ui| {
        ui.text(t(lang, title)).text_size(13.5).font_semibold();
        if freed >= FREED_BADGE_THRESHOLD {
            badge(ui, Tone::Ok, false, &format!("{} +{}", t(lang, "Free"), mem(freed)));
        }
        ui.spacer();
        ui.row().mr(-7).children(|ui| {
            let refresh = ui.button(t(lang, "Refresh")).ghost().small().icon(IconName::Refresh);
            let refresh = refresh.icon_only().tooltip(t(lang, "Refresh"));
            if refresh.loading(state.vram_loading).clicked() {
                state.refresh_vram_apps(kind);
            }
        });
    });
}

/// How much is still missing for the load that did not fit.
fn render_need(ui: &mut Ui<'_>, state: &AppState, freed: u64) {
    if state.vram_needed_bytes == 0 {
        return;
    }
    let p = FlyxPalette::from_ui(ui);
    let missing = state.vram_needed_bytes.saturating_sub(freed);
    let (ink, icon, line) = if missing > 0 {
        // In GB, as the error that asked for it says.
        let need = t(state.lang, "Still needed to load the model");
        (p.warn, IconName::Alert, format!("{need}: {}", fmt_vram(missing)))
    } else {
        let line = t(state.lang, "Enough is free now to load the model.");
        (p.ok, IconName::Info, line.into_owned())
    };
    ui.row().w_fill().pb(4).gap(8).items_center().children(|ui| {
        ui.icon(icon).size(15).text_color(ink);
        ui.text(line).text_size(13).text_color(ink).tabular_nums(true).w_fill();
    });
}

fn render_apps(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    kind: DeviceMemKind,
    snap: Option<&DeviceProcessesSnapshot>,
    asked: &mut Asked,
) {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let ram = kind == DeviceMemKind::Ram;
    let say = |ui: &mut Ui<'_>, vram_line: &str, ram_line: &str| {
        ui.row().w_fill().h(40).items_center().children(|ui| {
            ui.text(t(lang, if ram { ram_line } else { vram_line })).text_size(13).muted().w_fill();
        });
    };

    if let Some(error) = &state.vram_error {
        ui.text(t_err(lang, error)).text_size(13).text_color(p.bad).w_fill();
    }
    let Some(snap) = snap else {
        if state.vram_loading {
            say(ui, "Checking GPU processes...", "Checking running apps...");
        }
        return;
    };
    if !snap.supported {
        let gpu = "GPU process details are unavailable on this system.";
        say(ui, gpu, "Memory process details are unavailable on this system.");
        return;
    }
    if snap.apps.is_empty() {
        let none = "No other apps are using significant VRAM.";
        say(ui, none, "No other apps are using significant RAM.");
    }

    let shown = if state.vram_show_all { snap.apps.len() } else { INITIAL_LIMIT };
    let height = (ui.window_size().1 - 430.0).clamp(4.0 * ROW_H, INITIAL_LIMIT as f32 * ROW_H);
    let forced = snap.apps.iter().any(|app| needs_force(state.vram_row_status.get(&app.id)));
    // The scroll bar stands in the margin, clear of the buttons.
    ui.scroll().w_fill().mr(-16).max_h(height).children(|ui| {
        ui.column().w_fill().pr(16).children(|ui| {
            for (i, app) in snap.apps.iter().take(shown).enumerate() {
                ui.key(("vram-app", &app.id), |ui| {
                    if i > 0 {
                        ui.separator();
                    }
                    let status = state.vram_row_status.get(&app.id);
                    let action_w = if forced { 144.0 } else { 84.0 };
                    render_app(ui, lang, app, status, (snap.can_close, action_w), asked);
                });
            }
        });
    });
    if snap.apps.len() > shown {
        let more = format!("Show {} more", snap.apps.len() - shown);
        if link(ui, &t(lang, &more)) {
            state.vram_show_all = true;
        }
    }

    if let Some(gpu) = snap.idle_igpu.as_deref().filter(|gpu| !ram && !gpu.is_empty()) {
        let tip = format!(
            "Tip: Idle integrated GPU detected ({gpu}). Assigning browsers and chat apps to it in Windows Graphics settings keeps VRAM free."
        );
        ui.text(t(lang, &tip)).text_size(12).text_color(p.faint).mt(6).w_fill();
    }
}

/// Whether closing the app was tried and it did not end.
fn needs_force(status: Option<&VramRowStatus>) -> bool {
    matches!(status, Some(VramRowStatus::StillRunning | VramRowStatus::NoWindow))
}

/// One app: its name and what is to know of it, what it holds, and the button that closes it.
fn render_app(
    ui: &mut Ui<'_>,
    lang: Lang,
    app: &DeviceProcessApp,
    status: Option<&VramRowStatus>,
    (can_close, action_w): (bool, f32),
    asked: &mut Asked,
) {
    let p = FlyxPalette::from_ui(ui);
    let force = needs_force(status);
    let about = match app.reason.as_deref() {
        Some("runs_flyx") => t(lang, "Runs FLYX").into_owned(),
        Some("other_user") => t(lang, "Other user").into_owned(),
        _ if app.processes > 1 => t(lang, &format!("{} processes", app.processes)).into_owned(),
        _ => String::new(),
    };
    let (ink, tried) = match status {
        None => (p.faint, String::new()),
        Some(VramRowStatus::Closing) => (p.faint, t(lang, "Closing...").into_owned()),
        Some(VramRowStatus::StillRunning) => {
            (p.warn, t(lang, "Still running (tray or unsaved prompt)").into_owned())
        }
        Some(VramRowStatus::NoWindow) => {
            (p.warn, t(lang, "Background app (no window)").into_owned())
        }
        Some(VramRowStatus::Error(error)) => (p.bad, t_err(lang, error)),
    };

    ui.row().w_fill().min_h(ROW_H - 1.0).gap(12).items_center().children(|ui| {
        ui.column().w_fill().py(6).children(|ui| {
            ui.row().w_fill().gap(8).items_baseline().children(|ui| {
                ui.text(&app.name).text_size(13.5).truncate();
                if !about.is_empty() {
                    ui.text(about).text_size(12).text_color(p.faint);
                }
            });
            if !tried.is_empty() {
                ui.text(tried).text_size(12).text_color(ink).w_fill();
            }
        });
        let size = ui.text(mem(app.bytes)).text_size(13).tabular_nums(true);
        size.w(72).text_align(Align::End);
        ui.row().w(action_w).justify_end().children(|ui| {
            if !(can_close && app.closable) {
                if can_close || app.reason.as_deref() == Some("runs_flyx") {
                    ui.text(t(lang, "Protected")).text_size(12.5).text_color(p.faint);
                }
            } else if force {
                if ui.button(t(lang, "Force quit")).outline().small().clicked() {
                    asked.force = Some((app.id.clone(), app.name.clone()));
                }
            } else {
                let closing = matches!(status, Some(VramRowStatus::Closing));
                let close = ui.button(t(lang, "Close")).outline().small().loading(closing);
                if close.clicked() {
                    asked.close = Some(app.id.clone());
                }
            }
        });
    });
}

/// The dialog's Close, and the load to run again: the one to press once enough is free.
fn render_actions(ui: &mut Ui<'_>, state: &mut AppState, freed: u64, in_modal: bool) {
    let lang = state.lang;
    let served = state.telemetry.as_ref().is_some_and(|tm| tm.model.loaded);
    let want = state.telemetry.as_ref().and_then(|tm| {
        tm.load.loaded.clone().or_else(|| tm.load.remembered.clone())
    });
    if want.is_none() && !in_modal {
        return;
    }
    let needed = state.vram_needed_bytes;
    let ready = (needed > 0 && freed >= needed) || freed >= RETRY_PRIMARY_THRESHOLD;

    let mut done = false;
    ui.row().w_fill().gap(8).justify_end().children(|ui| {
        if in_modal {
            done = ui.button(t(lang, "Close")).outline().clicked();
        }
        if let Some(want) = want {
            let label = if served { "Reload model" } else { "Retry loading" };
            let load = ui.button(t(lang, label));
            if if ready { load.primary() } else { load.outline() }.clicked() {
                done = true;
                if served {
                    state.confirm_action = Some(ConfirmAction::ReloadModel(Box::new(want)));
                } else {
                    state.send_cmd(WorkerCommand::LoadModel { want });
                }
            }
        }
    });
    if done && in_modal {
        state.close_vram_modal();
        ui.close_dialog(VRAM_DIALOG_KEY);
    }
}
