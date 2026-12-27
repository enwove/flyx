// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The hint over the pages: what the server's state asks of the user next, one at a time.

use crate::api::types::{DeviceMemKind, LoadStateKind};
use crate::api::worker::WorkerCommand;
use crate::components::kit::Tone;
use crate::format::{fmt_u64, is_vram_error, parse_vram_needed_bytes};
use crate::i18n::{t, t_err};
use crate::state::{AppState, Tab};
use crate::theme::FlyxPalette;
use cpui::{IconName, Ui};

enum HintAction {
    ManageMem(DeviceMemKind, u64),
    OpenModelCurrent,
    OpenModelLibrary,
    ReloadRemembered,
    OpenLogs,
}

struct ActiveHint {
    key: String,
    tone: Tone,
    closable: bool,
    title: String,
    body: String,
    primary: Option<(String, HintAction)>,
    secondary: Option<(String, HintAction)>,
}

/// True when a model is served and the user has not yet visited `Integration`
/// or dismissed the `"connect"` hint: Overview then offers it.
pub fn pending_connect(state: &AppState) -> bool {
    let served = state
        .telemetry
        .as_ref()
        .is_some_and(|tm| tm.model.loaded && tm.model.id.as_deref().is_some_and(|s| !s.is_empty()));
    served
        && !state.visited_hints.contains(Tab::Integration.id())
        && !state.hints_closed.contains("connect")
}

/// Renders at most one active hint banner at the top of the current page.
pub fn render_hints(ui: &mut Ui<'_>, state: &mut AppState) {
    if state.notice.is_some() {
        return;
    }
    let Some(hint) = evaluate_hint(state) else {
        return;
    };

    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let (bg, border, title_ink) = match hint.tone {
        Tone::Warn => (palette.hint_warn_bg(), palette.warn_line, palette.text),
        Tone::Bad => (palette.hint_bad_bg(), palette.hint_bad_border(), palette.bad),
        _ => (palette.ok_bg(), palette.hint_ok_border(), palette.text),
    };

    let mut run_action: Option<HintAction> = None;
    let mut dismiss = false;

    ui.row()
        .w_fill()
        .pl(18)
        .pr(10)
        .py(12)
        .gap(14)
        .bg(bg)
        .border(1, border)
        .rounded(12)
        .items_center()
        .children(|ui| {
            ui.column().w_fill().gap(1).children(|ui| {
                ui.text(&hint.title).text_size(13).font_semibold().text_color(title_ink).w_fill();
                if !hint.body.is_empty() {
                    ui.text(&hint.body).text_size(13).muted().w_fill();
                }
            });
            ui.row().gap(6).items_center().children(|ui| {
                if let Some((sec_label, sec_act)) = hint.secondary
                    && ui.button(sec_label).outline().small().clicked()
                {
                    run_action = Some(sec_act);
                }
                if let Some((pri_label, pri_act)) = hint.primary
                    && ui.button(pri_label).primary().small().clicked()
                {
                    run_action = Some(pri_act);
                }
                if hint.closable
                    && ui
                        .button(t(lang, "Close"))
                        .ghost()
                        .small()
                        .icon(IconName::Close)
                        .icon_only()
                        .tooltip(t(lang, "Close"))
                        .clicked()
                {
                    dismiss = true;
                }
            });
        });

    if dismiss {
        state.dismiss_hint(hint.key);
    } else if let Some(act) = run_action {
        execute_action(state, act);
    }
}

fn evaluate_hint(state: &AppState) -> Option<ActiveHint> {
    let tm = state.telemetry.as_ref()?;
    let lang = state.lang;
    let tab = state.tab;
    let load = &tm.load;
    let model = &tm.model;
    let busy = load.state.is_busy();
    let served = model.loaded && model.id.as_deref().is_some_and(|s| !s.is_empty());

    // 1. Failed load
    if load.state == LoadStateKind::Failed
        && let Some(err) = load.error.as_deref().filter(|s| !s.is_empty())
    {
        let key = format!("failed:{err}");
        let hide = tab == Tab::Model || (tab == Tab::Overview && load.fallback.is_none());
        if !hide && !state.hints_closed.contains(&key) {
            let vram = is_vram_error(Some(err));
            let need = parse_vram_needed_bytes(Some(err));
            let tone = if load.fallback.is_some() {
                Tone::Warn
            } else {
                Tone::Bad
            };
            let name = load.target.as_deref().unwrap_or("the model");
            let title = match &load.fallback {
                Some(fb) => format!("Failed to load {name}; reverted to {fb}"),
                None => format!("Failed to load {name}"),
            };
            return Some(ActiveHint {
                key,
                tone,
                closable: true,
                title: t(lang, &title).into_owned(),
                body: t_err(lang, err),
                primary: Some((
                    if vram {
                        t(lang, "Manage VRAM").into_owned()
                    } else {
                        t(lang, "View details").into_owned()
                    },
                    if vram {
                        HintAction::ManageMem(DeviceMemKind::Vram, need)
                    } else {
                        HintAction::OpenModelCurrent
                    },
                )),
                secondary: Some((
                    t(lang, "View logs").into_owned(),
                    HintAction::OpenLogs,
                )),
            });
        }
    }

    // 2. No model loaded (non-closable)
    if !served && !busy && !matches!(tab, Tab::Model | Tab::Overview) {
        let browse = (
            t(lang, "Browse models").into_owned(),
            HintAction::OpenModelLibrary,
        );
        let (body, primary, secondary) = match &load.remembered {
            Some(last) => (
                format!(
                    "Requests will fail until a model is loaded. Reload {} or choose another model.",
                    last.model
                ),
                (t(lang, "Reload").into_owned(), HintAction::ReloadRemembered),
                Some(browse),
            ),
            None => (
                "Requests will fail until a model is loaded. Choose one from Hugging Face or a local GGUF file."
                    .to_owned(),
                browse,
                None,
            ),
        };
        return Some(ActiveHint {
            key: "no-model".to_owned(),
            tone: Tone::Warn,
            closable: false,
            title: t(lang, "No model loaded").into_owned(),
            body: t(lang, &body).into_owned(),
            primary: Some(primary),
            secondary,
        });
    }

    // 3. Short context window
    if served
        && tab != Tab::Model
        && let Some(cl) = &model.context_limit
        && cl.short
    {
        let mid = model.id.as_deref().unwrap_or("");
        let ctx = model.context.unwrap_or(0);
        let key = format!("short:{mid}:{ctx}");
        if !state.hints_closed.contains(&key) {
            let gb = |bytes: u64| bytes as f64 / 1e9;
            let need = cl.need_more.unwrap_or(0);
            let details = || {
                (
                    t(lang, "View details").into_owned(),
                    HintAction::OpenModelCurrent,
                )
            };
            let (fix, memory, primary) = if cl.by == "host" {
                (
                    "Free system memory or raise the host KV cache limit, then reload the model."
                        .to_owned(),
                    "RAM",
                    Some((
                        t(lang, "Manage RAM").into_owned(),
                        HintAction::ManageMem(DeviceMemKind::Ram, need),
                    )),
                )
            } else if cl.closable {
                (
                    format!(
                        "Other processes are using {:.1} GB of GPU memory. Close them and reload the model.",
                        gb(cl.others.unwrap_or(0))
                    ),
                    "VRAM",
                    Some((
                        t(lang, "Manage VRAM").into_owned(),
                        HintAction::ManageMem(DeviceMemKind::Vram, need),
                    )),
                )
            } else {
                (
                    "Disable speculative decoding or use a smaller quantization to free GPU memory."
                        .to_owned(),
                    "VRAM",
                    None,
                )
            };
            let mut said = vec![
                "Coding agents may run out of context in long sessions.".to_owned(),
                fix,
            ];
            if need > 0 {
                said.push(format!("Needs {:.2} GB more {memory} for max context.", gb(need)));
            }
            let (primary, secondary) = match primary {
                Some(primary) => (primary, Some(details())),
                None => (details(), None),
            };
            return Some(ActiveHint {
                key,
                tone: Tone::Warn,
                closable: true,
                title: t(
                    lang,
                    &format!(
                        "Context limited to {} tokens (model supports {})",
                        fmt_u64(ctx as u64),
                        fmt_u64(cl.wanted as u64)
                    ),
                )
                .into_owned(),
                body: said.iter().map(|s| t(lang, s)).collect::<Vec<_>>().join(" "),
                primary: Some(primary),
                secondary,
            });
        }
    }

    // 4. Degraded VRAM adjustments
    let degraded = if !load.degraded.is_empty() {
        &load.degraded
    } else {
        &model.degraded
    };
    if served && !busy && tab != Tab::Model && !degraded.is_empty() {
        let mid = model.id.as_deref().unwrap_or("");
        let sig: String = degraded.iter().map(|d| d.kind.as_str()).collect::<Vec<_>>().join(",");
        let key = format!("degraded:{mid}:{sig}");
        if !state.hints_closed.contains(&key) {
            let detail = degraded
                .iter()
                .map(|d| t(lang, &d.detail))
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            return Some(ActiveHint {
                key,
                tone: Tone::Warn,
                closable: true,
                title: t(lang, "Loaded with VRAM adjustments").into_owned(),
                body: detail,
                primary: Some((
                    t(lang, "Manage VRAM").into_owned(),
                    HintAction::ManageMem(DeviceMemKind::Vram, 0),
                )),
                secondary: Some((
                    t(lang, "View details").into_owned(),
                    HintAction::OpenModelCurrent,
                )),
            });
        }
    }

    None
}

fn execute_action(state: &mut AppState, action: HintAction) {
    match action {
        HintAction::ManageMem(kind, need) => state.open_vram_modal(kind, need),
        HintAction::OpenModelCurrent => state.open_model_current(),
        HintAction::OpenModelLibrary => state.open_model_library(),
        HintAction::OpenLogs => state.switch_tab(Tab::Logs),
        HintAction::ReloadRemembered => {
            if let Some(want) = state
                .telemetry
                .as_ref()
                .and_then(|t| t.load.remembered.clone())
            {
                state.send_cmd(WorkerCommand::LoadModel { want });
                state.open_model_current();
            }
        }
    }
}
