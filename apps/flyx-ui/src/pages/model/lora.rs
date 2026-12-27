// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The LoRA adapter a model loads with: by name or path, one on this machine, or one from Hugging Face.

use super::*;
use crate::api::types::{HubLoraAdapter, HubLoraRepoItem};
use crate::api::worker::RequestSeq;
use crate::components::kit::{self, Tone};
use crate::format::compact_count;
use crate::i18n::Lang;
use crate::pages::model_hub::{active_hub_endpoint, active_model_spec, parse_hub_spec};

/// The adapters Hugging Face lists for a base model, gathered page by page.
#[derive(Debug, Default)]
pub(super) struct LoraHub {
    server: String,
    /// What the list was first asked for, so that it is asked once.
    asked_for: Option<String>,
    applied: RequestSeq,
    appending: bool,
    repos: Vec<HubLoraRepoItem>,
    next: Option<String>,
}

pub(super) fn render(ui: &mut Ui<'_>, state: &mut AppState, local: &mut ModelUiLocal) {
    let lang = state.lang;
    let mut browse = false;
    kit::field(
        ui,
        &t(lang, "LoRA adapter"),
        &t(lang, "A PEFT adapter's folder on the server's machine, or a Hugging Face name; empty: none."),
        |ui| {
            ui.row().w_fill().gap(8).items_center().children(|ui| {
                ui.text_input(&mut state.model.form.lora)
                    .placeholder(t(lang, "none"))
                    .clearable()
                    .w_fill();
                browse = ui.button(t(lang, "Browse…")).outline().clicked();
            });
        },
    );
    if browse {
        ui.show_file_dialog(
            FILE_DIALOG_LORA,
            FileDialog::open_folder().title(t(lang, "LoRA adapter")),
        );
    }
    render_on_this_machine(ui, state);
    render_hub(ui, state, local);
}

fn render_on_this_machine(ui: &mut Ui<'_>, state: &mut AppState) {
    let lang = state.lang;
    let adapters: Vec<(String, u64)> = state
        .model
        .cached
        .iter()
        .flat_map(|c| &c.models)
        .filter(|m| m.kind == "lora")
        .map(|m| (if m.source == "hub" || m.path.is_empty() { &m.name } else { &m.path }.clone(), m.size))
        .collect();
    if adapters.is_empty() {
        return;
    }
    ui.column().w_fill().gap(12).children(|ui| {
        ui.text(t(lang, "On this machine")).font_medium();
        let chosen = &mut state.model.form.lora;
        ui.radio(chosen, String::new(), t(lang, "None"));
        for (adapter, size) in adapters {
            ui.row().w_fill().gap(12).items_center().children(|ui| {
                let windows = is_win_path(&adapter);
                let name = if is_hub_spec(&adapter) {
                    adapter.as_str()
                } else {
                    base_name(trim_trailing_sep(&adapter, windows), windows)
                };
                let label = name.to_owned();
                ui.radio(chosen, adapter, label);
                ui.spacer();
                ui.text(gb_bytes(size)).muted().tabular_nums(true);
            });
        }
    });
}

fn render_hub(ui: &mut Ui<'_>, state: &mut AppState, local: &mut ModelUiLocal) {
    let lang = state.lang;
    let hub = &mut local.lora_hub;
    hub.gather(state);
    hub.ask_once(state);

    let (mut find, mut more, mut open, mut choose) = (false, false, None, None);
    ui.column().w_fill().gap(12).children(|ui| {
        ui.text("Hugging Face").font_medium();
        ui.row().w_fill().gap(8).items_center().children(|ui| {
            let base = state.model.loras.as_ref().and_then(|r| r.base.clone());
            let input = ui
                .text_input(&mut state.model.lora_base_input)
                .placeholder(base.filter(|b| !b.is_empty()).unwrap_or_else(|| "org/name".to_owned()))
                .icon(IconName::Search)
                .aria_label(t(lang, "Adapters made for"))
                .w_fill()
                .response();
            find = input.submitted();
            find |= ui
                .button(t(lang, "Find"))
                .outline()
                .loading(state.model.lora_loading)
                .clicked();
        });

        let no_base = state.model.loras.as_ref().is_some_and(|r| r.base.as_deref().unwrap_or("").is_empty());
        let note = if let Some(error) = &state.model.lora_error {
            t_err(lang, error)
        } else if !hub.repos.is_empty() || state.model.lora_loading || state.model.loras.is_none() {
            String::new()
        } else if no_base {
            t(
                lang,
                "The model's base is not known: type the Hugging Face model the adapters were trained on.",
            )
            .into_owned()
        } else {
            t(lang, "Hugging Face lists no LoRA adapter for this model.").into_owned()
        };
        if !note.is_empty() {
            ui.text(note).muted().w_fill();
        }

        ui.column().w_fill().children(|ui| {
            for (i, repo) in hub.repos.iter().enumerate() {
                if i > 0 {
                    kit::hairline(ui);
                }
                ui.key(("lora-repo", &repo.id), |ui| {
                    let expanded = state.model.expanded_lora_repo.as_deref() == Some(&repo.id);
                    if render_repo(ui, lang, repo, expanded) {
                        open = Some(repo.id.clone());
                    }
                    if expanded {
                        render_adapters(ui, state, &mut choose);
                    }
                });
            }
        });
        if hub.next.is_some() {
            more = ui
                .button(t(lang, "Load more"))
                .ghost()
                .small()
                .loading(state.model.lora_loading)
                .clicked();
        }
    });

    if find || more {
        hub.search(state, more);
    }
    if let Some(repo) = open {
        if state.model.expanded_lora_repo.as_ref() == Some(&repo) {
            state.model.expanded_lora_repo = None;
        } else {
            inspect(state, repo);
        }
    }
    if let Some(adapter) = choose {
        state.model.form.lora = adapter;
    }
}

/// One repository's line; returns whether it was clicked.
fn render_repo(ui: &mut Ui<'_>, lang: Lang, repo: &HubLoraRepoItem, expanded: bool) -> bool {
    let p = FlyxPalette::from_ui(ui);
    let row = ui.row().w_fill().h(40).mx(-8).px(8).gap(10).rounded(6).items_center();
    let ((), row) = row.hover(|s| s.bg(p.bg)).children_with_response(|ui| {
        ui.icon(if expanded { IconName::ChevronDown } else { IconName::ChevronRight })
            .size(14)
            .text_color(p.faint);
        ui.text(&repo.id).truncate();
        if repo.cached {
            kit::badge(ui, Tone::Ok, false, &t(lang, "downloaded"));
        }
        if repo.gated {
            kit::badge(ui, Tone::Warn, false, &t(lang, "gated"));
        }
        ui.spacer();
        for (icon, count) in [(IconName::Heart, repo.likes), (IconName::Download, repo.downloads)] {
            ui.icon(icon).size(13).text_color(p.faint);
            ui.text(compact_count(Some(count))).text_size(12.5).muted().tabular_nums(true);
        }
    });
    row.clicked()
}

fn render_adapters(ui: &mut Ui<'_>, state: &AppState, choose: &mut Option<String>) {
    let lang = state.lang;
    ui.column().w_fill().pl(24).pt(6).pb(12).gap(10).children(|ui| {
        let adapters = match &state.model.lora_detail {
            _ if state.model.lora_detail_loading => {
                ui.text(t(lang, "Reading its adapters ...")).muted();
                return;
            }
            Some(detail) if !detail.adapters.is_empty() => &detail.adapters,
            _ => {
                ui.text(t(lang, "No adapter_config.json in this repository.")).muted();
                return;
            }
        };
        for adapter in adapters {
            ui.row().w_fill().gap(12).items_center().children(|ui| {
                ui.column().w_fill().gap(2).children(|ui| {
                    let top = || t(lang, "(top folder)").into_owned();
                    let folder = Some(adapter.folder.clone()).filter(|f| !f.is_empty());
                    ui.text(folder.unwrap_or_else(top)).truncate();
                    ui.text(describe(lang, adapter)).text_size(12.5).muted().w_fill();
                });
                if adapter.why.is_none() {
                    let chosen = state.model.form.lora.trim() == adapter.name;
                    let label = if chosen { "Chosen" } else { "Use" };
                    if ui.button(t(lang, label)).outline().small().disabled(chosen).clicked() {
                        *choose = Some(adapter.name.clone());
                    }
                }
            });
        }
    });
}

fn describe(lang: Lang, adapter: &HubLoraAdapter) -> String {
    if let Some(why) = &adapter.why {
        return format!("{}: {why}", t(lang, "Cannot load"));
    }
    let mut parts = Vec::new();
    parts.extend(adapter.rank.map(|r| format!("r{r}")));
    parts.extend(adapter.size.filter(|&s| s > 0).map(gb_bytes));
    if adapter.layers > 0 {
        parts.push(format!("{} {}", adapter.layers, t(lang, "layers")));
    }
    if !adapter.linears.is_empty() {
        parts.push(adapter.linears.join(", "));
    }
    parts.join(" · ")
}

impl LoraHub {
    /// Takes in what the last search answered, after what came before it if it asked for more.
    fn gather(&mut self, state: &AppState) {
        if self.server != state.server_url {
            *self = Self { server: state.server_url.clone(), ..Self::default() };
        }
        let Some(found) = state.model.loras.as_ref().filter(|_| !state.model.lora_loading) else {
            return;
        };
        if self.applied == state.model.lora_seq {
            return;
        }
        self.applied = state.model.lora_seq;
        self.next = found.next_cursor.clone().filter(|c| !c.is_empty());
        if !std::mem::take(&mut self.appending) {
            self.repos.clear();
        }
        for repo in &found.models {
            if !self.repos.iter().any(|r| r.id == repo.id) {
                self.repos.push(repo.clone());
            }
        }
    }

    /// Looks for the adapters of the model the settings are for, the first time they are shown for it.
    fn ask_once(&mut self, state: &mut AppState) {
        let model = active_model_spec(state).filter(|_| !state.offline && !state.model.lora_loading);
        if model.is_some() && self.asked_for != model {
            self.asked_for = model;
            self.search(state, false);
        }
    }

    fn search(&mut self, state: &mut AppState, more: bool) {
        let cursor = self.next.clone().filter(|_| more).unwrap_or_default();
        let typed = state.model.lora_base_input.trim();
        let base = (!typed.is_empty()).then(|| {
            parse_hub_spec(typed, Some(&active_hub_endpoint(state)))
                .map_or_else(|| typed.to_owned(), |spec| spec.repo)
        });
        let model = if base.is_none() { active_model_spec(state) } else { None };
        let seq = state.next_request_seq();
        state.model.lora_seq = seq;
        state.model.lora_loading = true;
        state.model.lora_error = None;
        if !more {
            state.model.expanded_lora_repo = None;
        }
        self.appending = more;
        state.send_cmd(WorkerCommand::HubLoras { seq, base, model, cursor });
    }
}

fn inspect(state: &mut AppState, repo: String) {
    let seq = state.next_request_seq();
    state.model.expanded_lora_repo = Some(repo.clone());
    state.model.lora_detail_seq = seq;
    state.model.lora_detail_loading = true;
    state.model.lora_detail = None;
    state.send_cmd(WorkerCommand::HubLoraInspect { seq, repo_spec: repo });
}
