// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The model being served: its state, facts, a fetch's or a load's progress and what went wrong.

use super::settings::open_gear_for;
use super::*;
use crate::api::types::{LoadStatus, TelemetryModelInfo};
use crate::components::kit::{self, Tone};
use crate::format::rate_bytes_s;
use crate::i18n::Lang;

/// What a click on the card asks for, done once the card is drawn.
enum Act {
    StopFetch,
    Reload(LoadWant),
    Unload(String),
    Load(LoadWant),
    Settings(LoadWant),
    Browse,
    OpenFile,
    Memory(DeviceMemKind, u64),
}

pub(super) fn render(ui: &mut Ui<'_>, state: &mut AppState, local: &mut ModelUiLocal) {
    let lang = state.lang;
    let tm = state.telemetry.clone().unwrap_or_default();
    let (load, model) = (&tm.load, &tm.model);
    let id = model.id.clone().filter(|s| !s.is_empty());
    let busy = load.state.is_busy();
    let want = id.as_ref().and(load.loaded.clone());
    let error = load
        .error
        .clone()
        .or_else(|| state.model.action_error.clone())
        .filter(|s| !s.is_empty());
    let mut act = None;

    if id.is_none() && !busy && error.is_none() {
        render_idle(ui, lang, load, &mut act);
        run(ui, state, local, act);
        return;
    }

    kit::panel(ui).p(24).gap(22).children(|ui| {
        let (tone, word) = match load.state {
            _ if busy && load.state == LoadStateKind::Fetching => (Tone::Warn, "Fetching"),
            _ if busy => (Tone::Warn, "Loading"),
            _ if id.is_some() => (Tone::Ok, "Serving"),
            LoadStateKind::Failed => (Tone::Bad, "Failed"),
            _ => (Tone::Neutral, "Nothing loaded"),
        };
        let name = match (&id, &load.target) {
            (Some(id), _) if !busy => id.clone(),
            (_, Some(target)) if !target.is_empty() => target.clone(),
            _ => t(lang, "No model loaded").into_owned(),
        };
        let narrow = ui.available_width() < 680.0;
        let source = want.as_ref().map(|w| w.model.clone()).filter(|m| !busy && *m != name);

        ui.row().w_fill().gap(16).items_center().children(|ui| {
            kit::icon_tile(ui, 44.0, IconName::Cube, tone);
            ui.column().w_fill().gap(4).children(|ui| {
                ui.row().w_fill().gap(10).items_center().children(|ui| {
                    ui.text(&name).text_size(19).font_semibold().truncate();
                    kit::badge(ui, tone, true, &t(lang, word));
                });
                if let Some(source) = &source {
                    ui.text(source).mono().text_size(12.5).muted().truncate();
                }
            });
            if load.state == LoadStateKind::Fetching {
                if ui.button(t(lang, "Stop fetching")).outline().clicked() {
                    act = Some(Act::StopFetch);
                }
            } else if let (Some(id), false) = (&id, busy) {
                ui.row().gap(8).children(|ui| {
                    if let Some(want) = &want
                        && head_button(ui, narrow, &t(lang, "Reload model"), IconName::Refresh)
                    {
                        act = Some(Act::Reload(want.clone()));
                    }
                    if head_button(ui, narrow, &t(lang, "Unload"), IconName::Power) {
                        act = Some(Act::Unload(id.clone()));
                    }
                });
            }
        });

        if busy {
            render_progress(ui, lang, load, id.is_some());
        } else if id.is_some() {
            render_facts(ui, lang, &tm, want.as_ref());
            render_shortfalls(ui, lang, &tm, want.as_ref(), &mut act);
        }
        if let Some(error) = error.filter(|_| !busy) {
            render_failure(ui, state, load, &error, &mut act);
        }
    });

    run(ui, state, local, act);
}

fn run(ui: &mut Ui<'_>, state: &mut AppState, local: &mut ModelUiLocal, act: Option<Act>) {
    match act {
        None => {}
        Some(Act::StopFetch) => state.send_cmd(WorkerCommand::CancelFetch),
        Some(Act::Reload(want)) => dispatch_load_request(state, want, true),
        Some(Act::Load(want)) => dispatch_load_request(state, want, false),
        Some(Act::Unload(id)) => state.confirm_action = Some(ConfirmAction::UnloadModel(id)),
        Some(Act::Settings(want)) => open_gear_for(state, local, want),
        Some(Act::Browse) => state.model.view = ModelView::Library,
        Some(Act::OpenFile) => ui.show_file_dialog(
            FILE_DIALOG_MODEL,
            FileDialog::open_file()
                .title(t(state.lang, "Open a file…"))
                .filter("GGUF, FLYX", &["gguf", "flyx"]),
        ),
        Some(Act::Memory(kind, need)) => state.open_vram_modal(kind, need),
    }
}

/// Nothing served: the model loaded last, or the way to one.
fn render_idle(ui: &mut Ui<'_>, lang: Lang, load: &LoadStatus, act: &mut Option<Act>) {
    kit::panel(ui).px(24).py(56).gap(6).items_center().children(|ui| {
        kit::icon_tile(ui, 52.0, IconName::Cube, Tone::Neutral);
        ui.column().h(8).children(|_| {});
        ui.text(t(lang, "No model loaded")).text_size(17).font_semibold();
        match &load.remembered {
            Some(last) => {
                ui.row().gap(6).items_baseline().children(|ui| {
                    ui.text(t(lang, "Loaded last")).muted();
                    ui.text(base_name(&last.model, cfg!(windows))).font_medium();
                });
            }
            None => {
                ui.text(t(
                    lang,
                    "Pick one in the model library: from Hugging Face, or one on this machine.",
                ))
                .muted();
            }
        }
        ui.column().h(12).children(|_| {});
        ui.flow().gap(8).items_center().justify_center().children(|ui| {
            if let Some(last) = &load.remembered {
                if ui
                    .button(t(lang, "Load the last model again"))
                    .primary()
                    .icon(IconName::Play)
                    .clicked()
                {
                    *act = Some(Act::Load(last.clone()));
                }
                if settings_button(ui, lang) {
                    *act = Some(Act::Settings(last.clone()));
                }
            }
            let library = ui.button(t(lang, "Explore the model library"));
            let library = if load.remembered.is_some() {
                library.outline()
            } else {
                library.primary()
            };
            if library.clicked() {
                *act = Some(Act::Browse);
            }
            if ui.button(t(lang, "Open a file…")).ghost().clicked() {
                *act = Some(Act::OpenFile);
            }
        });
    });
}

/// A button at the panel's head; its icon alone where the model's name needs the room.
fn head_button(ui: &mut Ui<'_>, narrow: bool, label: &str, icon: IconName) -> bool {
    let button = ui.button(label).outline().icon(icon);
    if narrow {
        button.icon_only().tooltip(label).clicked()
    } else {
        button.clicked()
    }
}

fn settings_button(ui: &mut Ui<'_>, lang: Lang) -> bool {
    ui.button(t(lang, "Load settings"))
        .outline()
        .icon(IconName::Gear)
        .icon_only()
        .tooltip(t(lang, "Load settings"))
        .clicked()
}

fn render_progress(ui: &mut Ui<'_>, lang: Lang, load: &LoadStatus, serving: bool) {
    let fetch = load.progress.as_ref().filter(|p| p.total > 0);
    let fetching = load.state == LoadStateKind::Fetching;
    ui.column().w_fill().gap(10).children(|ui| {
        let fraction = fetch.filter(|_| fetching).map(|p| p.done as f64 / p.total as f64);
        ui.progress(fraction).w_fill();
        ui.row().w_fill().gap(12).children(|ui| {
            let (what, figures) = match fetch {
                Some(p) if fetching => {
                    let mut figures = format!("{} / {} GB", gb(p.done), gb(p.total));
                    if p.checking {
                        figures += &format!(" · {}", t(lang, "checking the file"));
                    } else if p.bytes_per_s > 0.0 {
                        let (rate, unit) = rate_bytes_s(Some(p.bytes_per_s));
                        figures += &format!(" · {rate} {unit}");
                        if let Some(left) = fetch_eta_secs(p) {
                            figures += &format!(" · {}", secs(Some(left)));
                        }
                    }
                    (p.file.clone(), figures)
                }
                _ if fetching => {
                    let asking = t(lang, "asking Hugging Face which files it needs");
                    (asking.into_owned(), String::new())
                }
                _ => {
                    let loading = format!("loading onto the GPU · {}", secs(load.elapsed_s));
                    (t(lang, &loading).into_owned(), String::new())
                }
            };
            ui.text(what).muted().truncate().w_fill();
            ui.text(figures).muted().tabular_nums(true);
        });
        if serving {
            ui.text(t(lang, "The model being served keeps answering meanwhile.")).muted();
        }
        for note in &load.notes {
            ui.text(note).muted().w_fill();
        }
    });
}

fn render_facts(ui: &mut Ui<'_>, lang: Lang, tm: &TelemetrySnapshot, want: Option<&LoadWant>) {
    let model = &tm.model;
    let count = |n: Option<u32>| n.map_or_else(|| "-".to_owned(), |n| fmt_u64(n.into()));
    let mut facts = vec![
        ("Context", count(model.context)),
        ("KV cache", kv_label(lang, want.and_then(|w| w.kv.as_deref()))),
        ("Sessions", count(model.max_sessions)),
        ("Memory", mem(tm.memory.ledger_used)),
        ("Drafting", drafting_label(lang, model)),
        ("Vision", vision_label(lang, model)),
        ("GPU", short_device(model.device.as_deref().unwrap_or("-")).to_owned()),
        ("Load time", secs(model.load_s)),
    ];
    if let Some(lora) = want.and_then(|w| w.lora.as_deref()).filter(|s| !s.is_empty()) {
        let windows = is_win_path(lora);
        facts.push(("LoRA", base_name(trim_trailing_sep(lora, windows), windows).to_owned()));
    }

    let columns = if ui.available_width() < 680.0 { 3 } else { 4 };
    ui.grid_cols(columns).gap_x(24).gap_y(18).children(|ui| {
        for (label, value) in &facts {
            ui.column().w_fill().gap(3).children(|ui| {
                ui.text(t(lang, label)).text_size(12).muted().truncate();
                ui.text(value).text_size(14).font_medium().tabular_nums(true).truncate();
            });
        }
    });
}

fn kv_label(lang: Lang, kv: Option<&str>) -> String {
    match kv {
        Some("16") => t(lang, "16-bit").into_owned(),
        Some(kv @ ("nvfp4" | "fp8")) => kv.to_owned(),
        _ => t(lang, "auto").into_owned(),
    }
}

fn drafting_label(lang: Lang, model: &TelemetryModelInfo) -> String {
    let Some(kind) = model.active_drafter() else {
        return t(lang, "off").into_owned();
    };
    let kinds: Vec<&str> = kind.split('+').map(drafter_label).collect();
    let mut label = kinds.join(" + ");
    if let Some(weights) = model.draft_weights.as_deref().filter(|w| !w.is_empty()) {
        label += &format!(" · {weights}");
    }
    label
}

fn vision_label(lang: Lang, model: &TelemetryModelInfo) -> String {
    if !model.vision {
        return t(lang, "off").into_owned();
    }
    let device = norm_vision_device(model.vision_device.as_deref());
    let quant = norm_vision_quant(model.vision_quant.as_deref());
    format!("{} · {quant}", t(lang, device))
}

/// What the load gave up for want of memory: settings it changed, context it cut.
fn render_shortfalls(
    ui: &mut Ui<'_>,
    lang: Lang,
    tm: &TelemetrySnapshot,
    want: Option<&LoadWant>,
    act: &mut Option<Act>,
) {
    let degraded = if tm.load.degraded.is_empty() {
        &tm.model.degraded
    } else {
        &tm.load.degraded
    };
    if !degraded.is_empty() {
        let lines: Vec<_> = degraded.iter().map(|d| t(lang, &d.detail).into_owned()).collect();
        let title = t(lang, "Loaded with VRAM adjustments");
        kit::callout(ui, Tone::Warn, &title, &lines.join("\n"), |ui| {
            if let Some(want) = want
                && ui.button(t(lang, "Restore full settings")).outline().small().clicked()
            {
                *act = Some(Act::Reload(want.clone()));
            }
            if ui.button(t(lang, "Manage VRAM")).outline().small().clicked() {
                *act = Some(Act::Memory(DeviceMemKind::Vram, 0));
            }
        });
    }

    if let Some(cut) = context_limit_summary(&tm.model) {
        let lines: Vec<_> = cut.parts.iter().map(|s| t(lang, s).into_owned()).collect();
        let tone = if cut.short { Tone::Warn } else { Tone::Neutral };
        let memory = tm.model.context_limit.as_ref().and_then(|limit| match limit.by.as_str() {
            "host" => Some((DeviceMemKind::Ram, "Manage RAM", limit.need_more)),
            "gpu" if limit.closable => Some((DeviceMemKind::Vram, "Manage VRAM", limit.need_more)),
            _ => None,
        });
        let (title, body) = lines.split_first().map_or(("", String::new()), |(first, rest)| {
            (first.as_str(), rest.join(" "))
        });
        kit::callout(ui, tone, title, &body, |ui| {
            if let Some((kind, label, need)) = memory
                && ui.button(t(lang, label)).outline().small().clicked()
            {
                *act = Some(Act::Memory(kind, need.unwrap_or(0)));
            }
        });
    }
}

fn render_failure(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    load: &LoadStatus,
    error: &str,
    act: &mut Option<Act>,
) {
    let lang = state.lang;
    let (reason, served) = (t_err(lang, error), load.fallback.as_deref().filter(|s| !s.is_empty()));
    // With nothing served, the panel's head has said what failed.
    let (title, body) = match (load.target.as_deref(), served) {
        (Some(name), Some(back)) => {
            (t(lang, &format!("Failed to load {name}; reverted to {back}")).into_owned(), reason)
        }
        _ => (reason, String::new()),
    };
    let retry = failed_want(state, load);
    let vram = is_vram_error(Some(error));
    kit::callout(ui, Tone::Bad, &title, &body, |ui| {
        if let Some(want) = &retry {
            if ui.button(t(lang, "Retry loading")).primary().small().clicked() {
                *act = Some(Act::Load(want.clone()));
            }
            if ui.button(t(lang, "Load settings")).outline().small().clicked() {
                *act = Some(Act::Settings(want.clone()));
            }
        }
        let open = state.model.vram_inline_open;
        let apps = if open { "Hide apps" } else { "Manage VRAM" };
        if vram && ui.button(t(lang, apps)).outline().small().clicked() {
            state.model.vram_inline_open = !open;
            if !open {
                state.vram_needed_bytes = parse_vram_needed_bytes(Some(error));
                state.refresh_vram_apps(DeviceMemKind::Vram);
            }
        }
    });
    if vram && state.model.vram_inline_open {
        ui.column().w_fill().gap(12).children(|ui| {
            render_vram_apps(ui, state, DeviceMemKind::Vram, false);
        });
    }
}

/// The load that failed, as it was asked for: this console's last, or the one the server remembers.
fn failed_want(state: &AppState, load: &LoadStatus) -> Option<LoadWant> {
    let asked = [state.model.last_attempt.as_ref(), load.remembered.as_ref()];
    match load.target.as_deref().filter(|s| !s.is_empty()) {
        Some(target) => Some(
            asked
                .into_iter()
                .flatten()
                .find(|w| w.model == target)
                .cloned()
                .unwrap_or_else(|| LoadWant { model: target.to_owned(), ..Default::default() }),
        ),
        None => asked.into_iter().flatten().next().cloned(),
    }
}
