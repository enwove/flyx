// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! What a model loads with: the settings under the served model, and over a load about to start.

use super::*;
use crate::components::kit::{self, Tone};
use crate::i18n::Lang;
use cpui::Response;

pub(super) fn render(ui: &mut Ui<'_>, state: &mut AppState, local: &mut ModelUiLocal) {
    let lang = state.lang;
    let Some(tm) = state.telemetry.clone() else {
        return;
    };
    let Some(loaded) = tm.load.loaded.as_ref().filter(|_| tm.model.id.is_some()) else {
        return;
    };
    let changed = count_form_changes(Some(loaded), &state.model.form).total();
    let (mut reset, mut reload) = (false, false);

    kit::panel(ui).p(24).gap(20).children(|ui| {
        ui.row().w_fill().min_h(34).gap(8).items_center().children(|ui| {
            ui.column().w_fill().gap(3).children(|ui| {
                ui.text(t(lang, "Load settings")).text_size(15).font_semibold();
                ui.text(t(lang, "A change takes effect when the model is reloaded."))
                    .text_size(12.5)
                    .muted();
            });
            if changed > 0 {
                reset = ui
                    .button(t(lang, "Undo changes"))
                    .ghost()
                    .tooltip(t(lang, "Reset to what is loaded"))
                    .clicked();
                reload = ui
                    .button(t(lang, "Reload with these settings"))
                    .primary()
                    .disabled(tm.load.state.is_busy())
                    .clicked();
            }
        });
        render_body(ui, state, local, &tm, Some(loaded), &loaded.model);
    });

    if reset {
        state.model.form = form_of(loaded);
        state.model.action_error = None;
    }
    if reload {
        let want = build_load_want_for_target(&loaded.model, Some(loaded), &state.model.form);
        dispatch_load_request(state, want, true);
    }
}

/// Opens the settings over the page, holding `want`'s, to change them before it loads.
pub(super) fn open_gear_for(state: &mut AppState, local: &mut ModelUiLocal, want: LoadWant) {
    local.gear_stash = Some(std::mem::replace(&mut state.model.form, form_of(&want)));
    state.model.gear_modal = Some(ModelGearMode::Again(Box::new(want)));
}

fn dialog_base<'a>(mode: &'a ModelGearMode, loaded: Option<&'a LoadWant>) -> Option<&'a LoadWant> {
    match mode {
        ModelGearMode::Again(want) => Some(want),
        ModelGearMode::Library => loaded,
    }
}

pub(super) fn render_dialog(ui: &mut Ui<'_>, state: &mut AppState, local: &mut ModelUiLocal) {
    let want_open = state.model.gear_modal.is_some();
    let is_open = ui.is_dialog_open(GEAR_DIALOG_KEY);
    if want_open && !is_open {
        ui.open_dialog(GEAR_DIALOG_KEY);
    } else if !want_open && is_open {
        ui.close_dialog(GEAR_DIALOG_KEY);
    }
    let Some(mode) = state.model.gear_modal.clone() else {
        return;
    };

    let lang = state.lang;
    let tm = state.telemetry.clone().unwrap_or_default();
    let model = match &mode {
        ModelGearMode::Again(want) => want.model.clone(),
        ModelGearMode::Library => {
            take_companions(state);
            let picked = state.model.selected_file.clone().filter(|s| !s.is_empty());
            let model = picked.unwrap_or_else(|| active_or_staged_model(state, local));
            local.model_path_input.clone_from(&model);
            model
        }
    };
    let base = dialog_base(&mode, tm.load.loaded.as_ref());
    let changed = count_form_changes(base, &state.model.form).total();

    let (mut reset, mut cancel, mut load) = (false, false, false);
    let width = (ui.window_size().0 - 160.0).min(620.0);
    ui.sheet(GEAR_DIALOG_KEY).title(t(lang, "Load settings")).size(width).children(|ui| {
        ui.text(&model).mono().text_size(12.5).muted().truncate();
        ui.scroll().fill().children(|ui| {
            ui.column().w_fill().py(8).gap(20).children(|ui| {
                render_body(ui, state, local, &tm, base, &model);
            });
        });
        ui.row().w_fill().gap(8).items_center().children(|ui| {
            if changed > 0 {
                reset = ui.button(t(lang, "Undo changes")).ghost().clicked();
            }
            ui.spacer();
            cancel = ui.button(t(lang, "Cancel")).outline().clicked();
            load = ui
                .button(t(lang, "Load model"))
                .primary()
                .disabled(tm.load.state.is_busy() || model.is_empty())
                .clicked();
        });
    });

    if reset {
        state.model.form = base.map(form_of).unwrap_or_default();
    }
    if load {
        let want = build_load_want_for_target(&model, base, &state.model.form);
        close_gear_modal(state, local);
        ui.close_dialog(GEAR_DIALOG_KEY);
        dispatch_load_request(state, want, true);
    } else if cancel || ui.dialog_dismissed(GEAR_DIALOG_KEY) {
        close_gear_modal(state, local);
        ui.close_dialog(GEAR_DIALOG_KEY);
    }
}

/// The drafter and projector picked beside a model in the library go into its settings, to be seen there.
fn take_companions(state: &mut AppState) {
    let given = |s: Option<String>| s.filter(|s| !s.trim().is_empty());
    let form = &mut state.model.form;
    if let Some(drafter) = given(state.model.selected_drafter_companion.take()) {
        set_custom_drafter(form, drafter, "");
    }
    if let Some(projector) = given(state.model.selected_vision_companion.take()) {
        form.vision = true;
        form.vision_source = VisionSourceMode::Custom;
        form.mmproj = projector;
    }
}

fn close_gear_modal(state: &mut AppState, local: &mut ModelUiLocal) {
    if let Some(form) = local.gear_stash.take() {
        state.model.form = form;
    }
    state.model.gear_modal = None;
}

fn render_body(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut ModelUiLocal,
    tm: &TelemetrySnapshot,
    base: Option<&LoadWant>,
    model: &str,
) {
    let lang = state.lang;
    let diff = count_form_changes(base, &state.model.form);
    ui.row().children(|ui| {
        kit::on_well(ui, |ui| {
            ui.segmented(&mut state.model.settings_tab).children(|tabs| {
                for (tab, label, changes) in [
                    (ModelSettingsTab::General, "Configuration", diff.general),
                    (ModelSettingsTab::Speculative, "Speculative decoding", diff.spec),
                    (ModelSettingsTab::Vision, "Vision encoder", diff.vision),
                    (ModelSettingsTab::Lora, "LoRA", diff.lora),
                ] {
                    let tab = tabs.item(tab, t(lang, label));
                    if changes > 0 {
                        tab.badge(changes);
                    }
                }
            });
        });
    });

    match state.model.settings_tab {
        ModelSettingsTab::General => render_general(ui, lang, &mut state.model.form, local),
        ModelSettingsTab::Speculative => render_drafting(ui, state, local, tm),
        ModelSettingsTab::Vision => render_vision(ui, lang, &mut state.model.form, tm),
        ModelSettingsTab::Lora => lora::render(ui, state, local),
    }

    kit::hairline(ui);
    kit::more(ui, &t(lang, "Command line"), &mut local.command_open, |ui| {
        ui.row().children(|ui| {
            kit::on_well(ui, |ui| {
                ui.segmented(&mut state.model.shell).small().children(|shells| {
                    shells.item(ShellKind::PowerShell, "PowerShell");
                    shells.item(ShellKind::Bash, "Bash / zsh");
                });
            });
        });
        let want = build_load_want_for_target(model, base, &state.model.form);
        let command = build_cli_command(&want, state.model.shell, &state.server_url);
        kit::snippet(ui, lang, &command);
    });
}

/// Fields side by side, as many as the width holds in three.
fn fields(ui: &mut Ui<'_>, f: impl FnOnce(&mut Ui<'_>)) {
    let columns = match ui.available_width() {
        w if w < 420.0 => 1,
        w if w < 600.0 => 2,
        _ => 3,
    };
    ui.grid_cols(columns).gap_x(20).gap_y(20).children(f);
}

fn text_field(ui: &mut Ui<'_>, lang: Lang, value: &mut String, label: &str, empty: &str, help: &str) {
    kit::field(ui, &t(lang, label), &t(lang, help), |ui| {
        ui.text_input(value).placeholder(t(lang, empty)).w_fill();
    });
}

fn select_field(
    ui: &mut Ui<'_>,
    lang: Lang,
    value: &mut String,
    label: &str,
    options: &[(&str, &str)],
    help: &str,
) {
    let options: Vec<(String, String)> = options
        .iter()
        .map(|(value, name)| ((*value).to_owned(), t(lang, name).into_owned()))
        .collect();
    kit::field(ui, &t(lang, label), &t(lang, help), |ui| {
        ui.select(value, &options).w_fill();
    });
}

fn render_general(ui: &mut Ui<'_>, lang: Lang, form: &mut LoadFormState, local: &mut ModelUiLocal) {
    fields(ui, |ui| {
        text_field(
            ui,
            lang,
            &mut form.ctx,
            "Context length",
            "auto",
            "Tokens. Empty: as many as the memory holds.",
        );
        select_field(
            ui,
            lang,
            &mut form.kv,
            "KV cache",
            &[("", "auto"), ("fp8", "fp8"), ("nvfp4", "NVFP4 (4-bit)"), ("16", "16-bit")],
            "fp8 holds twice the context of 16-bit.",
        );
        select_field(
            ui,
            lang,
            &mut form.auto,
            "Automatic choices",
            &[("", "default"), ("aggressive", "aggressive")],
            "Aggressive gives up a little precision for speed or context.",
        );
    });

    let set = [
        &form.kv_ram,
        &form.kv_gpu,
        &form.vram_reserve,
        &form.ram_reserve,
        &form.workload,
        &form.first_output_weight,
        &form.name,
    ]
    .iter()
    .any(|v| !v.trim().is_empty());
    let open = local.advanced_open.get_or_insert(set);
    kit::more(ui, &t(lang, "Advanced"), open, |ui| {
            fields(ui, |ui| {
                text_field(
                    ui,
                    lang,
                    &mut form.kv_ram,
                    "KV in host RAM",
                    "auto",
                    "GB, for context past the GPU.",
                );
                text_field(ui, lang, &mut form.kv_gpu, "KV on the GPU", "as many as fit", "Tokens, at most.");
                text_field(ui, lang, &mut form.name, "API model id", "the file's name", "");
                text_field(ui, lang, &mut form.vram_reserve, "VRAM reserve", "auto", "GB left free on the GPU.");
                text_field(ui, lang, &mut form.ram_reserve, "RAM reserve", "auto", "GB kept free in host RAM.");
                select_field(
                    ui,
                    lang,
                    &mut form.workload,
                    "Workload",
                    &[("", "auto"), ("chat", "chat"), ("agent", "agent"), ("batch", "batch")],
                    "Who reads the replies. Auto: by whether they stream.",
                );
                text_field(
                    ui,
                    lang,
                    &mut form.first_output_weight,
                    "First output weight",
                    "the workload's",
                    "How much the wait for the first output counts beside the whole reply.",
                );
            });
    });
}

/// Where the drafts come from, as the radios offer it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum DrafterPick {
    Default,
    /// Files and modes loaded last that the other choices cannot say.
    Saved,
    /// One published for the model, by its repository.
    Known(String),
    Custom,
}

fn render_drafting(ui: &mut Ui<'_>, state: &mut AppState, local: &mut ModelUiLocal, tm: &TelemetrySnapshot) {
    let lang = state.lang;
    ui.switch(&mut state.model.form.spec, t(lang, "Speculative decoding"));
    if !state.model.form.spec {
        ui.text(t(lang, "Plain decoding: one token a step.")).muted();
        return;
    }

    let known = known_drafters(state, tm);
    let form = &mut state.model.form;
    let before = match form.draft_source {
        DraftSourceMode::Default => DrafterPick::Default,
        DraftSourceMode::Saved => DrafterPick::Saved,
        DraftSourceMode::Custom if known.iter().any(|k| k.repo == form.drafter.trim()) => {
            DrafterPick::Known(form.drafter.trim().to_owned())
        }
        DraftSourceMode::Custom => DrafterPick::Custom,
    };
    let mut pick = before.clone();
    let (mut browse, mut probe) = (false, false);

    ui.column().w_fill().gap(16).children(|ui| {
        choice_row(
            |ui| ui.radio(&mut pick, DrafterPick::Default, t(lang, "Default")).response(),
            ui,
            &default_drafter(lang, tm),
        );
        if !form.saved_drafters.is_empty() || form.saved_drafter.is_some() {
            choice_row(
                |ui| ui.radio(&mut pick, DrafterPick::Saved, t(lang, "last loaded")).response(),
                ui,
                &form.saved_drafters.join(", "),
            );
        }
        for k in &known {
            let mut what = k.repo.clone();
            if let Some(speed) = k.tok_s {
                what += &format!(" · {} tok/s", speed.round() as u64);
            }
            let name = format!("{} ({})", drafter_label(&k.kind), t(lang, "verified"));
            choice_row(
                |ui| ui.radio(&mut pick, DrafterPick::Known(k.repo.clone()), name).response(),
                ui,
                &what,
            );
        }
        ui.radio(&mut pick, DrafterPick::Custom, t(lang, "Custom drafter"));
        if pick == DrafterPick::Custom {
            ui.row().w_fill().pl(24).gap(8).items_center().children(|ui| {
                let input = ui
                    .text_input(&mut form.drafter)
                    .placeholder(t(lang, "org/name, or a path"))
                    .w_fill()
                    .response();
                if input.changed() {
                    form.drafter_kind.clear();
                    form.draft_auto = false;
                }
                probe = input.submitted() || input.lost_focus();
                let kinds: Vec<(String, String)> = std::iter::once(String::new())
                    .chain(FILE_DRAFTER_KINDS.iter().map(|k| (*k).to_owned()))
                    .map(|k| {
                        let name = if k.is_empty() { t(lang, "auto").into_owned() } else { drafter_label(&k).to_owned() };
                        (k, name)
                    })
                    .collect();
                ui.select(&mut form.drafter_kind, &kinds).w(120);
                browse = ui.button(t(lang, "Browse…")).outline().clicked();
            });
        }
    });

    if pick != before {
        match pick {
            DrafterPick::Default => form.draft_source = DraftSourceMode::Default,
            DrafterPick::Saved => form.draft_source = DraftSourceMode::Saved,
            DrafterPick::Custom | DrafterPick::Known(_) => {
                let picked = known.iter().find(|k| pick == DrafterPick::Known(k.repo.clone()));
                form.draft_source = DraftSourceMode::Custom;
                form.drafter = picked.map_or_else(String::new, |k| k.repo.clone());
                form.drafter_kind = picked.map_or_else(String::new, |k| k.kind.clone());
                form.draft_auto = false;
            }
        }
    }
    render_drafters_in_use(ui, state, tm);

    let form = &mut state.model.form;
    if browse {
        ui.show_file_dialog(
            FILE_DIALOG_DRAFTER,
            FileDialog::open_file()
                .title(t(lang, "Custom drafter"))
                .filter("GGUF, FLYX, safetensors", &["gguf", "flyx", "safetensors"]),
        );
    }
    kit::more(ui, &t(lang, "Advanced"), &mut local.draft_advanced_open, |ui| {
        ui.column().w_fill().gap(20).children(|ui| {
            fields(ui, |ui| {
                select_field(
                    ui,
                    lang,
                    &mut form.width,
                    "Drafts a round",
                    DRAFT_WIDTHS,
                    "How many drafts the model checks a step.",
                );
                select_field(
                    ui,
                    lang,
                    &mut form.draft_weights,
                    "Drafter weights",
                    &[
                        ("", "Auto (default)"),
                        ("nvfp4", "NVFP4 (4-bit)"),
                        ("q8", "Q8_0 (8-bit)"),
                        ("exact", "Exact"),
                    ],
                    "Only drafts change, never output.",
                );
                select_field(
                    ui,
                    lang,
                    &mut form.draft_head,
                    "Draft head",
                    &[("", "1-bit pick (default)"), ("full", "Full head")],
                    "How drafts choose their tokens.",
                );
                select_field(
                    ui,
                    lang,
                    &mut form.draft_trees,
                    "Draft trees",
                    &[("", "default"), ("on", "on"), ("off", "off")],
                    "The drafter proposes several branches at once, not one line.",
                );
            });
            ui.switch(&mut form.lookup, t(lang, "Drafts from repeated text"));
        });
    });
    let drafter = form.drafter.trim().to_owned();
    if probe && form.drafter_kind.is_empty() && !form.draft_auto {
        trigger_drafter_probe(state, local, &drafter);
    }
}

/// A choice and, under it past its mark, what it stands for.
fn choice_row(radio: impl FnOnce(&mut Ui<'_>) -> Response, ui: &mut Ui<'_>, what: &str) {
    ui.column().w_fill().gap(2).children(|ui| {
        radio(ui);
        if !what.is_empty() {
            ui.row().w_fill().pl(24).children(|ui| {
                ui.text(what).text_size(12.5).muted().w_fill();
            });
        }
    });
}

fn set_custom_drafter(form: &mut LoadFormState, drafter: String, kind: &str) {
    form.spec = true;
    form.draft_source = DraftSourceMode::Custom;
    form.saved_drafter = None;
    form.saved_drafters.clear();
    form.drafter = drafter;
    form.drafter_kind = kind.to_owned();
    form.draft_auto = false;
}

/// The drafters published for the model: found by its load, or for the repository looked at.
fn known_drafters(state: &AppState, tm: &TelemetrySnapshot) -> Vec<KnownDrafter> {
    let library = matches!(state.model.gear_modal, Some(ModelGearMode::Library));
    let of_repo = state.model.repo_files.as_ref().filter(|_| library);
    of_repo.map_or_else(|| tm.load.suggested.clone(), |files| files.known_drafters.clone())
}

/// What the default drafts with: what the load found while the model runs with it, else what models bring along.
fn default_drafter(lang: Lang, tm: &TelemetrySnapshot) -> String {
    let defaults = tm.load.loaded.as_ref().is_some_and(|w| {
        w.speculative != Some(false) && w.drafters.is_empty() && w.drafter.as_deref().unwrap_or("").is_empty()
    });
    let used = drafters_in_use(tm);
    if !defaults {
        return t(lang, "The model's own MTP layer, if it has one.").into_owned();
    }
    if used.is_empty() {
        return t(lang, "This model loaded no drafter: plain decoding.").into_owned();
    }
    let used: Vec<String> = used.iter().map(|d| drafter_line(lang, d)).collect();
    used.join("\n")
}

fn drafter_line(lang: Lang, d: &ActiveDrafterSource) -> String {
    let from = if d.from == MODEL_FILE {
        t(lang, "the model file's own layer").into_owned()
    } else {
        d.from.clone()
    };
    let size = d.size.filter(|&s| s > 0).map(|s| format!(" · {}", gb_bytes(s)));
    format!("{} · {from}{}", drafter_label(&d.kind), size.unwrap_or_default())
}

/// The served model's drafters, its own MTP layer among them even where the load only names it as active.
fn drafters_in_use(tm: &TelemetrySnapshot) -> Vec<ActiveDrafterSource> {
    if !tm.model.loaded || tm.load.state.is_busy() {
        return Vec::new();
    }
    let mut used = tm.load.drafters.clone();
    let mtp = tm.model.active_drafter().is_some_and(|d| d.contains("mtp"));
    if mtp && !used.iter().any(|d| d.kind == "mtp") {
        let own = ActiveDrafterSource { kind: "mtp".to_owned(), from: MODEL_FILE.to_owned(), size: None };
        used.insert(0, own);
    }
    used
}

/// Several drafters at once: which stay at the next load, and a way to drop or keep each.
fn render_drafters_in_use(ui: &mut Ui<'_>, state: &mut AppState, tm: &TelemetrySnapshot) {
    let lang = state.lang;
    let used = drafters_in_use(tm);
    if used.len() < 2 || state.model.gear_modal.is_some() {
        return;
    }
    let next = build_load_want("", &state.model.form, true);
    let mut new_form = None;
    kit::hairline(ui);
    ui.column().w_fill().gap(10).children(|ui| {
        ui.text(t(lang, "Each round, FLYX drafts with whichever of these it expects to be faster."))
            .text_size(12.5)
            .muted();
        for (i, drafter) in used.iter().enumerate() {
            let kept = keeps_drafter(&next, drafter);
            ui.row().w_fill().min_h(28).gap(10).items_center().children(|ui| {
                let (tone, word) = if kept { (Tone::Ok, "in use") } else { (Tone::Neutral, "off after reload") };
                kit::badge(ui, tone, false, &t(lang, word));
                ui.text(drafter_line(lang, drafter)).truncate().w_fill();
                if !kept {
                    if let Some(loaded) = &tm.load.loaded
                        && ui.button(t(lang, "Keep")).ghost().small().clicked()
                    {
                        new_form = Some(with_drafting_of(&state.model.form, loaded));
                    }
                } else if let [a, b] = used.as_slice() {
                    let other = if i == 0 { b } else { a };
                    let nameable = other.from == MODEL_FILE || FILE_DRAFTER_KINDS.contains(&other.kind.as_str());
                    if nameable && ui.button(t(lang, "Remove")).ghost().small().clicked() {
                        new_form = Some(with_only(&state.model.form, other, tm));
                    }
                }
            });
        }
    });
    if let Some(form) = new_form {
        state.model.form = form;
    }
}

fn keeps_drafter(next: &LoadWant, drafter: &ActiveDrafterSource) -> bool {
    let modes = next.drafter.as_deref().unwrap_or("");
    let named = |kind: &str| modes.is_empty() || modes.split('+').any(|m| m == kind || m == "all");
    next.speculative != Some(false)
        && if drafter.from == MODEL_FILE {
            named("mtp")
        } else {
            !next.drafters.is_empty() && named(&drafter.kind)
        }
}

/// `form` with the drafting the served model loaded with.
fn with_drafting_of(form: &LoadFormState, loaded: &LoadWant) -> LoadFormState {
    let was = form_of(loaded);
    LoadFormState {
        spec: was.spec,
        draft_source: was.draft_source,
        saved_drafter: was.saved_drafter,
        saved_drafters: was.saved_drafters,
        drafter: was.drafter,
        drafter_kind: was.drafter_kind,
        draft_auto: was.draft_auto,
        ..form.clone()
    }
}

/// `form` drafting with `drafter` alone.
fn with_only(form: &LoadFormState, drafter: &ActiveDrafterSource, tm: &TelemetrySnapshot) -> LoadFormState {
    let mut form = form.clone();
    if drafter.from == MODEL_FILE {
        set_custom_drafter(&mut form, String::new(), "");
        form.draft_source = DraftSourceMode::Default;
    } else {
        let loaded = tm.load.loaded.as_ref().map_or(&[][..], |w| &w.drafters);
        let file = if let [file] = loaded { file } else { &drafter.from };
        set_custom_drafter(&mut form, file.clone(), &drafter.kind);
    }
    form
}

fn render_vision(ui: &mut Ui<'_>, lang: Lang, form: &mut LoadFormState, tm: &TelemetrySnapshot) {
    ui.switch(&mut form.vision, t(lang, "Vision encoder"));
    if !form.vision {
        ui.text(t(lang, "Vision disabled: text-only decoding.")).muted();
        return;
    }

    let own = tm.load.loaded.as_ref().is_some_and(|w| w.vision != Some(false) && w.mmproj.is_none());
    let default = match &tm.load.vision_projector {
        _ if !own => t(lang, "Auto-loads mmproj from Hugging Face if available.").into_owned(),
        Some(v) if tm.model.vision && !v.from.is_empty() => {
            let size = v.size.filter(|&s| s > 0).map(|s| format!(" · {}", gb_bytes(s)));
            format!("{}{}", v.from, size.unwrap_or_default())
        }
        _ if tm.model.vision => t(lang, "Loaded from the model file.").into_owned(),
        _ => t(lang, "No vision projector loaded: text-only.").into_owned(),
    };
    let mut browse = false;
    ui.column().w_fill().gap(16).children(|ui| {
        let source = &mut form.vision_source;
        choice_row(
            |ui| ui.radio(source, VisionSourceMode::Default, t(lang, "Default")).response(),
            ui,
            &default,
        );
        ui.radio(source, VisionSourceMode::Custom, t(lang, "Custom projector"));
        if *source == VisionSourceMode::Custom {
            ui.row().w_fill().pl(24).gap(8).items_center().children(|ui| {
                ui.text_input(&mut form.mmproj)
                    .placeholder(t(lang, "path to mmproj-*.gguf"))
                    .w_fill();
                browse = ui.button(t(lang, "Browse…")).outline().clicked();
            });
        }
    });
    if browse {
        ui.show_file_dialog(
            FILE_DIALOG_MMPROJ,
            FileDialog::open_file()
                .title(t(lang, "Custom projector"))
                .filter("GGUF", &["gguf"]),
        );
    }

    fields(ui, |ui| {
        select_field(
            ui,
            lang,
            &mut form.vision_device,
            "Vision storage",
            &[
                ("disk", "Disk (default · 0 VRAM, 0 RAM)"),
                ("host", "Host RAM (0 VRAM)"),
                ("gpu", "GPU (VRAM)"),
                ("auto", "Auto (GPU if >= 8 GB free)"),
            ],
            "Where its weights are kept between images.",
        );
        select_field(
            ui,
            lang,
            &mut form.vision_quant,
            "Vision precision",
            &[("q8", "Q8_0 (default)"), ("exact", "Exact (file precision)"), ("nvfp4", "NVFP4 (compact)")],
            "Q8_0 is as good as BF16 and about half its size.",
        );
        text_field(
            ui,
            lang,
            &mut form.vision_max_tokens,
            "Max tokens / image",
            "auto",
            "Cap merged visual tokens per image (empty: auto).",
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loading_again_preserves_auto_when_nothing_is_served() {
        let last = LoadWant {
            model: "m".into(),
            workload: Some("auto".into()),
            first_output_weight: Some(AutoOrF64::Auto),
            ..Default::default()
        };
        let mode = ModelGearMode::Again(Box::new(last.clone()));
        let form = form_of(&last);
        let want = build_load_want_for_target("m", dialog_base(&mode, None), &form);
        assert_eq!(want.workload, last.workload);
        assert_eq!(want.first_output_weight, last.first_output_weight);
        assert_eq!(dialog_base(&ModelGearMode::Library, None), None);
    }

    #[test]
    fn cancelling_retry_restores_the_served_form_unless_the_model_changed() {
        let mut state = AppState::from_store_and_overrides(None, None, None, None, None);
        let mut local = ModelUiLocal::default();
        let mut tm = TelemetrySnapshot::default();
        tm.model.id = Some("served".into());
        tm.load.loaded = Some(LoadWant { model: "served".into(), ..Default::default() });
        state.telemetry = Some(tm);
        sync_state(&mut state, &mut local);
        state.model.form.workload = "chat".into();
        let edited = state.model.form.clone();
        let failed = LoadWant {
            model: "failed".into(),
            shards: vec!["shard.gguf".into()],
            ..Default::default()
        };

        open_gear_for(&mut state, &mut local, failed.clone());
        close_gear_modal(&mut state, &mut local);
        assert_eq!(state.model.form, edited);
        assert_eq!(local.model_path_input, "served");

        open_gear_for(&mut state, &mut local, failed.clone());
        let next = LoadWant { model: "next".into(), ..Default::default() };
        let tm = state.telemetry.as_mut().unwrap();
        tm.model.id = Some(next.model.clone());
        tm.load.loaded = Some(next.clone());
        sync_state(&mut state, &mut local);
        assert_eq!(state.model.form, form_of(&failed));
        close_gear_modal(&mut state, &mut local);
        assert_eq!(state.model.form, form_of(&next));
        assert_eq!(local.model_path_input, "next");
    }

    #[test]
    fn retry_edits_the_failed_attempt_even_when_another_model_is_served() {
        let failed = LoadWant {
            model: "failed".into(),
            shards: vec!["shard.gguf".into()],
            ..Default::default()
        };
        let served = LoadWant { model: "other".into(), ..Default::default() };
        let mode = ModelGearMode::Again(Box::new(failed.clone()));
        let base = dialog_base(&mode, Some(&served));
        let retry = build_load_want_for_target("failed", base, &form_of(&failed));
        assert_eq!(retry.shards, failed.shards);
        assert_eq!(retry.workload, None);
        assert_eq!(retry.first_output_weight, None);
        assert_eq!(dialog_base(&ModelGearMode::Library, Some(&served)), Some(&served));
    }
}
