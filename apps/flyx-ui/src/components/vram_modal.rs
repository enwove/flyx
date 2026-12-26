// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! GPU VRAM and host RAM process inspector (`VramModal` + reusable inline
//! `render_vram_apps` matching `apps/flyx-server/dashboard/components/vram_apps.js`).

use crate::api::types::{CloseDeviceAppRequest, DeviceMemKind};
use crate::api::worker::WorkerCommand;
use crate::format::{fmt_vram, short_device};
use crate::i18n::{t, t_err};
use crate::state::{AppState, ConfirmAction, VramRowStatus};
use crate::theme::FlyxPalette;
use cpui::{IconName, Ui};

const INITIAL_LIMIT: usize = 8;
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

    if ui.dialog_dismissed(VRAM_DIALOG_KEY) {
        state.close_vram_modal();
        return;
    }

    let Some(kind) = state.vram_modal_kind else {
        return;
    };
    let lang = state.lang;
    let title = match kind {
        DeviceMemKind::Vram => t(lang, "GPU memory (VRAM)"),
        DeviceMemKind::Ram => t(lang, "System memory (RAM)"),
    };

    ui.dialog(VRAM_DIALOG_KEY).title(title).children(|ui| {
        ui.column().min_w(540).max_w(640).gap(12).children(|ui| {
            render_vram_apps(ui, state, kind, true);
        });
    });
}

/// Reusable VRAM/RAM process inspector body (used in both `VramModal` and inline on Model page).
pub fn render_vram_apps(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    kind: DeviceMemKind,
    in_modal: bool,
) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let is_ram = kind == DeviceMemKind::Ram;

    let snap = state.vram_apps.clone();
    let loading = state.vram_loading;
    let err = state.vram_error.clone();
    let needed = state.vram_needed_bytes;
    let base_free = state.vram_base_free;
    let show_all = state.vram_show_all;

    let freed = match (&snap, base_free) {
        (Some(s), Some(base)) => s.mem_free.saturating_sub(base),
        _ => 0,
    };
    let enough_freed = needed > 0 && freed >= needed;

    // Header summary + toolbar
    ui.row()
        .w_fill()
        .justify_between()
        .items_center()
        .gap(8)
        .children(|ui| {
            ui.column().w_fill().gap(2).children(|ui| {
                if let Some(ref s) = snap {
                    let dev_label = s
                        .device
                        .as_deref()
                        .map(short_device)
                        .filter(|d| !d.is_empty());
                    let summary = format!(
                        "{} {} · {} {}",
                        fmt_vram(s.others_bytes),
                        t(lang, "by other apps"),
                        fmt_vram(s.mem_free),
                        t(lang, "free")
                    );
                    if let Some(dev) = dev_label {
                        ui.text(format!("{dev}  ·  {summary}")).text_sm().muted();
                    } else {
                        ui.text(summary).text_sm().muted();
                    }
                } else if loading {
                    ui.text(t(lang, "Inspecting processes…")).text_sm().muted();
                }
            });

            ui.row().gap(6).items_center().children(|ui| {
                if freed >= FREED_BADGE_THRESHOLD {
                    let badge_text = format!("+{} {}", fmt_vram(freed), t(lang, "freed"));
                    if enough_freed {
                        ui.badge(badge_text).success();
                    } else {
                        ui.badge(badge_text).warning();
                    }
                }
                if ui
                    .button(t(lang, "Refresh"))
                    .outline()
                    .small()
                    .icon(IconName::Refresh)
                    .loading(loading)
                    .clicked()
                {
                    state.refresh_vram_apps(kind);
                }
                if in_modal
                    && ui
                        .button(t(lang, "Close"))
                        .ghost()
                        .small()
                        .icon(IconName::Close)
                        .icon_only()
                        .tooltip(t(lang, "Close"))
                        .clicked()
                {
                    state.close_vram_modal();
                    ui.close_dialog(VRAM_DIALOG_KEY);
                }
            });
        });

    // OOM needed banner
    if needed > 0 {
        let banner_msg = format!(
            "{} {} {}",
            t(lang, "Needs at least"),
            fmt_vram(needed),
            if is_ram {
                t(lang, "more RAM free.")
            } else {
                t(lang, "more VRAM free.")
            }
        );
        if enough_freed {
            ui.alert(banner_msg).success();
        } else {
            ui.alert(banner_msg).warning();
        }
    }

    if let Some(ref e) = err {
        ui.alert(t_err(lang, e)).danger();
    }

    let Some(snap) = snap else {
        if loading {
            ui.row().py(16).gap(8).items_center().children(|ui| {
                ui.spinner().size(16);
                ui.text(t(lang, "Loading process list…")).muted();
            });
        }
        return;
    };

    if !snap.supported {
        ui.alert(t(
            lang,
            "Per-process memory breakdown is not supported on this host.",
        ))
        .warning();
        return;
    }

    // Idle iGPU note (Windows graphics tip)
    if !is_ram
        && let Some(ref igpu) = snap.idle_igpu
        && !igpu.is_empty()
    {
        ui.alert(format!(
            "Tip: Idle integrated GPU detected ({igpu}). Assigning browsers and chat apps to it in Windows Graphics settings keeps VRAM free."
        ))
        .primary();
    }

    // Process list
    let total_apps = snap.apps.len();
    let visible_len = if show_all {
        total_apps
    } else {
        total_apps.min(INITIAL_LIMIT)
    };

    let mut close_req: Option<CloseDeviceAppRequest> = None;
    let mut force_confirm: Option<(String, String)> = None;

    ui.scroll()
        .w_fill()
        .max_h(340)
        .border(1, palette.border)
        .rounded(6)
        .bg(palette.surface)
        .children(|ui| {
            ui.column().w_fill().children(|ui| {
                if visible_len == 0 && snap.system_bytes == 0 {
                    ui.row().p(14).children(|ui| {
                        ui.text(t(lang, "No other apps are using memory.")).muted();
                    });
                }

                for (idx, app) in snap.apps.iter().take(visible_len).enumerate() {
                    if idx > 0 {
                        ui.separator();
                    }
                    let row_status = state.vram_row_status.get(&app.id).cloned();
                    ui.key(("vram-app", &app.id), |ui| {
                        ui.row()
                            .w_fill()
                            .px(12)
                            .py(8)
                            .gap(10)
                            .items_center()
                            .children(|ui| {
                                ui.column().w_fill().gap(2).children(|ui| {
                                    ui.text(&app.name).font_medium();
                                    let sub = match &row_status {
                                        Some(VramRowStatus::Closing) => {
                                            Some((t(lang, "Closing…").into_owned(), false))
                                        }
                                        Some(VramRowStatus::StillRunning) => Some((
                                            t(lang, "Still running (tray or unsaved prompt)")
                                                .into_owned(),
                                            false,
                                        )),
                                        Some(VramRowStatus::NoWindow) => Some((
                                            t(lang, "Background app (no window)").into_owned(),
                                            false,
                                        )),
                                        Some(VramRowStatus::Error(msg)) => {
                                            Some((t_err(lang, msg), true))
                                        }
                                        None => match app.reason.as_deref() {
                                            Some("runs_flyx") => {
                                                Some((t(lang, "Runs FLYX").into_owned(), false))
                                            }
                                            Some("other_user") => {
                                                Some((t(lang, "Other user").into_owned(), false))
                                            }
                                            _ if app.processes > 1 => Some((
                                                format!("{} processes", app.processes),
                                                false,
                                            )),
                                            _ => None,
                                        },
                                    };
                                    if let Some((sub_txt, is_err)) = sub {
                                        if is_err {
                                            ui.text(sub_txt).text_sm().text_color(palette.bad);
                                        } else {
                                            ui.text(sub_txt).text_sm().muted();
                                        }
                                    }
                                });

                                ui.text(fmt_vram(app.bytes))
                                    .mono()
                                    .tabular_nums(true)
                                    .font_medium();

                                if snap.can_close && app.closable {
                                    let needs_force = matches!(
                                        row_status,
                                        Some(
                                            VramRowStatus::StillRunning | VramRowStatus::NoWindow
                                        )
                                    );
                                    let closing = matches!(row_status, Some(VramRowStatus::Closing));
                                    if needs_force {
                                        if ui
                                            .button(t(lang, "Force quit"))
                                            .danger()
                                            .small()
                                            .disabled(closing)
                                            .clicked()
                                        {
                                            force_confirm =
                                                Some((app.id.clone(), app.name.clone()));
                                        }
                                    } else if ui
                                        .button(t(lang, "Close"))
                                        .outline()
                                        .small()
                                        .loading(closing)
                                        .clicked()
                                    {
                                        close_req = Some(CloseDeviceAppRequest {
                                            id: app.id.clone(),
                                            force: false,
                                            kind,
                                        });
                                    }
                                } else if snap.can_close || app.reason.as_deref() == Some("runs_flyx") {
                                    ui.badge(t(lang, "Protected"));
                                }
                            });
                    });
                }

                // System / desktop row
                if snap.system_bytes > 0 {
                    if visible_len > 0 {
                        ui.separator();
                    }
                    let sys_label = if is_ram {
                        t(lang, "System processes")
                    } else {
                        t(lang, "Desktop & system")
                    };
                    ui.row()
                        .w_fill()
                        .px(12)
                        .py(8)
                        .gap(10)
                        .items_center()
                        .children(|ui| {
                            ui.text(sys_label).muted().w_fill();
                            ui.text(fmt_vram(snap.system_bytes))
                                .mono()
                                .tabular_nums(true)
                                .muted();
                            ui.badge(t(lang, "System"));
                        });
                }
            });
        });

    if !show_all && total_apps > INITIAL_LIMIT {
        let more = total_apps - INITIAL_LIMIT;
        if ui
            .button(format!("Show {more} more"))
            .ghost()
            .small()
            .clicked()
        {
            state.vram_show_all = true;
        }
    }

    // Retry / Reload footer when relevant
    let retry_want = state
        .telemetry
        .as_ref()
        .and_then(|tm| tm.load.loaded.clone().or_else(|| tm.load.remembered.clone()));
    if let Some(want) = retry_want {
        let highlight = enough_freed || freed >= RETRY_PRIMARY_THRESHOLD;
        let label = if state
            .telemetry
            .as_ref()
            .is_some_and(|tm| tm.model.loaded)
        {
            t(lang, "Reload model")
        } else {
            t(lang, "Retry loading")
        };
        ui.row().w_fill().justify_end().children(|ui| {
            let btn = if highlight {
                ui.button(label).primary().small()
            } else {
                ui.button(label).outline().small()
            };
            if btn.clicked() {
                state.send_cmd(WorkerCommand::LoadModel { want });
                if in_modal {
                    state.close_vram_modal();
                    ui.close_dialog(VRAM_DIALOG_KEY);
                }
            }
        });
    }

    if let Some(req) = close_req {
        state
            .vram_row_status
            .insert(req.id.clone(), VramRowStatus::Closing);
        state.send_cmd(WorkerCommand::CloseDeviceApp { req });
    }
    if let Some((id, name)) = force_confirm {
        state.confirm_action = Some(ConfirmAction::ForceQuitApp { id, name, kind });
    }
}
