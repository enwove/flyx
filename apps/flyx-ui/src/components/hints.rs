// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Priority-ordered dismissible first-visit and diagnostic hint banners matching
//! `apps/flyx-server/dashboard/components/hints.js`.

use crate::api::types::{DeviceMemKind, LoadStateKind};
use crate::api::worker::WorkerCommand;
use crate::format::{fmt_u64, is_vram_error, parse_vram_needed_bytes};
use crate::i18n::{t, t_err};
use crate::state::{AppState, Tab};
use crate::theme::FlyxPalette;
use cpui::{IconName, Ui};

#[derive(Clone, Copy)]
enum HintTone {
    Ok,
    Info,
    Warn,
    Bad,
}

enum HintAction {
    ManageMem(DeviceMemKind, u64),
    OpenModelCurrent,
    OpenModelLibrary,
    OpenChat,
    ReloadRemembered,
    OpenLogs,
    OpenIntegration,
}

struct ActiveHint {
    key: String,
    tone: HintTone,
    closable: bool,
    title: String,
    body: String,
    primary: Option<(String, HintAction)>,
    secondary: Option<(String, HintAction)>,
}

/// True when a model is served and the user has not yet visited `Integration`
/// or dismissed the `"connect"` hint (matches `hints.js::pendingConnect`).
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
    let (bg, border, accent_text, icon) = match hint.tone {
        HintTone::Ok => (
            palette.ok_bg(),
            palette.hint_ok_border(),
            palette.ok,
            IconName::Sparkle,
        ),
        HintTone::Info => (
            palette.info_bg(),
            palette.info.alpha(0.28),
            palette.info,
            IconName::Info,
        ),
        HintTone::Warn => (
            palette.hint_warn_bg(),
            palette.warn_line,
            palette.warn,
            IconName::Warning,
        ),
        HintTone::Bad => (
            palette.hint_bad_bg(),
            palette.hint_bad_border(),
            palette.bad,
            IconName::Alert,
        ),
    };

    let mut run_action: Option<HintAction> = None;
    let mut dismiss = false;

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
            ui.icon(icon).size(18).text_color(accent_text);
            ui.column().w_fill().gap(2).children(|ui| {
                ui.text(&hint.title).font_semibold().w_fill();
                if !hint.body.is_empty() {
                    ui.text(&hint.body).text_sm().muted().w_fill();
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
                        .button(t(lang, "Dismiss"))
                        .ghost()
                        .small()
                        .icon(IconName::Close)
                        .icon_only()
                        .tooltip(t(lang, "Dismiss"))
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
                HintTone::Warn
            } else {
                HintTone::Bad
            };
            let title = if let Some(ref fb) = load.fallback {
                format!("{} (reverted to {fb})", t(lang, "Model load failed"))
            } else {
                t(lang, "Model load failed").into_owned()
            };
            return Some(ActiveHint {
                key,
                tone,
                closable: true,
                title,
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
        if let Some(rem) = &load.remembered {
            return Some(ActiveHint {
                key: "no-model".to_owned(),
                tone: HintTone::Warn,
                closable: false,
                title: t(lang, "No model loaded").into_owned(),
                body: format!(
                    "{} {}",
                    t(lang, "Requests will fail until a model is loaded. Last served:"),
                    rem.model
                ),
                primary: Some((
                    t(lang, "Reload").into_owned(),
                    HintAction::ReloadRemembered,
                )),
                secondary: Some((
                    t(lang, "Browse models").into_owned(),
                    HintAction::OpenModelLibrary,
                )),
            });
        }
        return Some(ActiveHint {
            key: "no-model".to_owned(),
            tone: HintTone::Warn,
            closable: false,
            title: t(lang, "No model loaded").into_owned(),
            body: t(lang, "Choose a model in the Model library to start serving.").into_owned(),
            primary: Some((
                t(lang, "Browse models").into_owned(),
                HintAction::OpenModelLibrary,
            )),
            secondary: None,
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
            let (btn_label, action) = if cl.by == "host" {
                (
                    t(lang, "Manage RAM").into_owned(),
                    HintAction::ManageMem(DeviceMemKind::Ram, cl.need_more.unwrap_or(0)),
                )
            } else if cl.closable {
                (
                    t(lang, "Manage VRAM").into_owned(),
                    HintAction::ManageMem(DeviceMemKind::Vram, cl.need_more.unwrap_or(0)),
                )
            } else {
                (
                    t(lang, "View details").into_owned(),
                    HintAction::OpenModelCurrent,
                )
            };
            return Some(ActiveHint {
                key,
                tone: HintTone::Warn,
                closable: true,
                title: format!(
                    "Context limited to {} tokens (model supports {})",
                    fmt_u64(ctx as u64),
                    fmt_u64(cl.wanted as u64)
                ),
                body: t(
                    lang,
                    "Free memory or adjust KV cache settings for a longer context window.",
                )
                .into_owned(),
                primary: Some((btn_label, action)),
                secondary: Some((
                    t(lang, "View details").into_owned(),
                    HintAction::OpenModelCurrent,
                )),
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
                .map(|d| d.detail.as_str())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" · ");
            return Some(ActiveHint {
                key,
                tone: HintTone::Warn,
                closable: true,
                title: t(lang, "Adjusted to fit available VRAM").into_owned(),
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

    // 5. Connect coding agent / client CTA
    if pending_connect(state) && !matches!(tab, Tab::Integration | Tab::Overview) {
        return Some(ActiveHint {
            key: "connect".to_owned(),
            tone: HintTone::Ok,
            closable: true,
            title: t(lang, "Connect a client or coding agent").into_owned(),
            body: t(
                lang,
                "Launch Claude Code, Codex CLI, OpenCode, or copy SDK snippets for this server.",
            )
            .into_owned(),
            primary: Some((
                format!("{} →", t(lang, "Set up a client")),
                HintAction::OpenIntegration,
            )),
            secondary: None,
        });
    }

    // 6. First-visit page intro banners (only when no higher-priority diagnostic hint is active)
    if tab == Tab::Overview && !state.hints_closed.contains("overview") {
        let cta = if served {
            Some((t(lang, "Open Chat").into_owned(), HintAction::OpenChat))
        } else {
            Some((
                t(lang, "Browse models").into_owned(),
                HintAction::OpenModelLibrary,
            ))
        };
        return Some(ActiveHint {
            key: "overview".to_owned(),
            tone: HintTone::Ok,
            closable: true,
            title: t(lang, "Live server overview").into_owned(),
            body: t(
                lang,
                "Track live decoding speed, speculative acceptance, GPU/CPU hardware, active sessions, and recent requests. Click VRAM or RAM to inspect apps, or click any request row to open its details.",
            )
            .into_owned(),
            primary: cta,
            secondary: None,
        });
    }

    if tab == Tab::Model && !state.hints_closed.contains("model") {
        return Some(ActiveHint {
            key: "model".to_owned(),
            tone: HintTone::Info,
            closable: true,
            title: t(lang, "Model management & local library").into_owned(),
            body: t(
                lang,
                "Monitor the active model at top, tune context/KV/speculative/vision/LoRA load options with a live CLI preview, and browse local folders, Hugging Face, or LoRA adapters below.",
            )
            .into_owned(),
            primary: None,
            secondary: None,
        });
    }

    None
}

fn execute_action(state: &mut AppState, action: HintAction) {
    match action {
        HintAction::ManageMem(kind, need) => state.open_vram_modal(kind, need),
        HintAction::OpenModelCurrent => state.open_model_current(),
        HintAction::OpenModelLibrary => state.open_model_library(),
        HintAction::OpenChat => state.switch_tab(Tab::Chat),
        HintAction::OpenLogs => state.switch_tab(Tab::Logs),
        HintAction::OpenIntegration => state.switch_tab(Tab::Integration),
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
