// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Hugging Face in the model library: the repositories and the files of the one chosen, the Hub's
//! address, what a load of its files asks for, and the LoRA adapters of a base model.

use crate::api::types::{
    AutoOrF64, AutoOrU32, CtxSetting, FileFit, FileFitKind, HubLoraAdapter, HubLoraRepoItem,
    HubRepoFiles, HubSearchItem, LoadWant, TelemetrySnapshot,
};
use crate::api::worker::{RequestSeq, WorkerCommand};
use crate::components::kit;
use crate::components::markdown_view::open_external_url;
use crate::format::{ago_iso, base_name, compact_count, gb, gb_bytes, gib_of, ktok, now_unix_s};
use crate::i18n::{Lang, t, t_err};
use crate::pages::model::auto_level;
use crate::pages::model_library::{
    Columns, Detail, FOOTER_H, FileRow, LIST_NARROW_W, LIST_W, LibraryUi, Role, blank, copy_button,
    hairline, known_drafter_row, list_row, render_detail,
};
use crate::state::{
    AppState, DraftSourceMode, LoadFormState, ModelSettingsTab, ModelView, VisionSourceMode,
};
use crate::storage::ModelsTab;
use crate::theme::FlyxPalette;
use cpui::{IconName, Ui};
use std::cell::RefCell;
use std::time::Duration;

const DEFAULT_HF_ORIGIN: &str = "https://huggingface.co";
const HF_MIRROR_PRESET: &str = "https://hf-mirror.com";
const SEARCH_PAGE_LIMIT: u32 = 20;

const HUB_SORTS: &[(&str, &str)] = &[
    ("trending", "Trending"),
    ("downloads", "Most downloaded"),
    ("likes", "Most liked"),
    ("updated", "Recently updated"),
    ("created", "Newest"),
];

const FILE_DRAFTER_KINDS: &[&str] = &["mtp", "dflash2", "dflash", "dspark", "dspine", "eagle4"];

#[derive(Debug, Default)]
struct HubUiLocal {
    server_url_seen: String,
    hub_config_requested: bool,
    last_endpoint_seen: Option<String>,
    initial_search_sent: bool,
    /// When the search field last changed, until it is searched for.
    typed_at: Option<Duration>,
    last_repo_seq_applied: RequestSeq,
    pending_quant_select: Option<String>,
    initial_lora_key: Option<String>,
    last_lora_seq_applied: RequestSeq,
    appending_loras: bool,
    accumulated_loras: Vec<HubLoraRepoItem>,
    lora_next_cursor: Option<String>,
}

thread_local! {
    static HUB_UI: RefCell<HubUiLocal> = RefCell::new(HubUiLocal::default());
}

/// Parsed Hugging Face model/repo specification (`org/name[:quant|file][@rev]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHubSpec {
    pub repo: String,
    pub quant: Option<String>,
    pub revision: Option<String>,
}

impl ParsedHubSpec {
    /// Formats `org/name` or `org/name@rev` (omitting `@main`).
    pub fn repo_spec(&self) -> String {
        match self.revision.as_deref() {
            Some(rev) if !rev.is_empty() && rev != "main" => format!("{}@{rev}", self.repo),
            _ => self.repo.clone(),
        }
    }
}

/// Visual fit severity for a GGUF file or `.flyx` tier on this machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitLevel {
    Good,
    Warning,
    Danger,
    Unknown,
}

/// Computed fit verdict badge with concise summary and detailed placement tooltip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitBadge {
    pub level: FitLevel,
    pub label: String,
    pub summary: String,
    pub detail: String,
}

/// Reusable Hugging Face LoRA adapter browser and `adapter_config.json` inspector.
///
/// Called directly by `render()` when in LoRA mode and reusable from the Model
/// page's LoRA settings tab.
pub fn render_lora_hub(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    sync_lora_local_state(state);

    let active_model_name = active_model_spec(state);

    // Auto-trigger initial LoRA lookup when opening with an active model or typed base.
    let should_auto_lora = HUB_UI.with(|cell| {
        let local = cell.borrow();
        let target_key = if !state.model.lora_base_input.trim().is_empty() {
            Some(format!("base:{}", state.model.lora_base_input.trim()))
        } else {
            active_model_name
                .as_deref()
                .map(|m| format!("model:{m}"))
        };
        match target_key {
            Some(key)
                if !state.offline
                    && !state.model.lora_loading
                    && state.model.loras.is_none()
                    && local.initial_lora_key.as_deref() != Some(key.as_str()) =>
            {
                Some(key)
            }
            _ => None,
        }
    });
    if let Some(key) = should_auto_lora {
        HUB_UI.with(|cell| {
            cell.borrow_mut().initial_lora_key = Some(key);
        });
        trigger_lora_search(state, false);
    }

    let mut run_search = false;
    let mut use_active_model = false;
    let mut load_more_loras = false;
    let mut toggle_repo: Option<String> = None;
    let mut retry_inspect: Option<String> = None;
    let mut attach_lora: Option<String> = None;
    let mut clear_lora = false;
    let mut reload_with_lora: Option<LoadWant> = None;
    let mut go_lora_settings = false;

    let endpoint = active_hub_endpoint(state);
    let now_s = current_timestamp_s(state);
    let attached_lora = state.model.form.lora.trim().to_owned();
    let loaded_want = state
        .telemetry
        .as_ref()
        .and_then(|tm| tm.load.loaded.clone());
    let load_busy = state
        .telemetry
        .as_ref()
        .is_some_and(|tm| tm.load.state.is_busy());

    ui.column().w_fill().gap(12).children(|ui| {
        // Attached LoRA summary bar (when an adapter has been attached)
        if !attached_lora.is_empty() {
            ui.row()
                .w_fill()
                .px(12)
                .py(10)
                .gap(10)
                .bg(palette.ok_bg())
                .border(1, palette.hint_ok_border())
                .rounded(8)
                .items_center()
                .children(|ui| {
                    ui.icon(IconName::Sparkle).size(16).text_color(palette.ok);
                    ui.column().w_fill().gap(2).children(|ui| {
                        ui.text(t(lang, "Attached LoRA adapter"))
                            .text_sm()
                            .font_semibold();
                        ui.text(&attached_lora)
                            .text_sm()
                            .mono()
                            .selectable()
                            .w_fill();
                    });
                    if let Some(ref lw) = loaded_want
                        && ui
                            .button(t(lang, "Reload with LoRA"))
                            .primary()
                            .small()
                            .icon(IconName::Refresh)
                            .disabled(load_busy)
                            .clicked()
                    {
                        let mut next = lw.clone();
                        next.lora = Some(attached_lora.clone());
                        reload_with_lora = Some(next);
                    }
                    if ui
                        .button(t(lang, "LoRA settings"))
                        .outline()
                        .small()
                        .icon(IconName::Wrench)
                        .clicked()
                    {
                        go_lora_settings = true;
                    }
                    if ui
                        .button(t(lang, "Clear"))
                        .ghost()
                        .small()
                        .icon(IconName::Close)
                        .icon_only()
                        .tooltip(t(lang, "Detach LoRA adapter"))
                        .clicked()
                    {
                        clear_lora = true;
                    }
                });
        }

        // LoRA base model search bar
        ui.column()
            .w_fill()
            .p(14)
            .gap(10)
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .gap(8)
                    .children(|ui| {
                        ui.row().gap(8).items_center().children(|ui| {
                            ui.icon(IconName::Sparkle)
                                .size(16)
                                .text_color(palette.accent);
                            ui.heading(t(lang, "Hugging Face LoRA Adapters"));
                        });
                        if let Some(ref resp) = state.model.loras
                            && let Some(ref base) = resp.base
                            && !base.is_empty()
                        {
                            let from_txt = resp
                                .from
                                .as_deref()
                                .filter(|s| !s.is_empty())
                                .map(|f| format!(" ({f})"))
                                .unwrap_or_default();
                            ui.badge(format!("Base: {base}{from_txt}")).primary();
                        }
                    });

                ui.row()
                    .w_fill()
                    .gap(8)
                    .items_center()
                    .children(|ui| {
                        let placeholder = match active_model_name.as_deref() {
                            Some(m) => format!("Base model repo (org/name) — blank uses {m}"),
                            None => "Base model repo on Hugging Face (e.g. Qwen/Qwen3-8B)"
                                .to_owned(),
                        };
                        let inp = ui
                            .text_input(&mut state.model.lora_base_input)
                            .placeholder(placeholder)
                            .icon(IconName::Search)
                            .clearable()
                            .w_fill()
                            .response();
                        if inp.submitted() {
                            run_search = true;
                        }
                        if ui
                            .button(t(lang, "Find LoRAs"))
                            .primary()
                            .icon(IconName::Search)
                            .loading(state.model.lora_loading)
                            .clicked()
                        {
                            run_search = true;
                        }
                        if active_model_name.is_some()
                            && !state.model.lora_base_input.trim().is_empty()
                            && ui
                                .button(t(lang, "Use active model"))
                                .outline()
                                .small()
                                .clicked()
                        {
                            use_active_model = true;
                        }
                    });

                ui.text(t(
                    lang,
                    "Click a repository to inspect up to 32 adapter_config.json folders in memory without downloading weights.",
                ))
                .text_sm()
                .muted()
                .w_fill();
            });

        // Error state
        if let Some(ref err) = state.model.lora_error {
            ui.row()
                .w_fill()
                .p(12)
                .gap(10)
                .bg(palette.hint_bad_bg())
                .border(1, palette.hint_bad_border())
                .rounded(8)
                .items_center()
                .children(|ui| {
                    ui.icon(IconName::Warning)
                        .size(16)
                        .text_color(palette.bad);
                    ui.text(t_err(lang, err)).w_fill();
                    if ui
                        .button(t(lang, "Retry"))
                        .outline()
                        .small()
                        .icon(IconName::Refresh)
                        .clicked()
                    {
                        run_search = true;
                    }
                });
        }

        // Results list
        let items: Vec<HubLoraRepoItem> =
            HUB_UI.with(|cell| cell.borrow().accumulated_loras.clone());
        let next_cursor: Option<String> =
            HUB_UI.with(|cell| cell.borrow().lora_next_cursor.clone());

        if state.model.lora_loading && items.is_empty() {
            ui.row()
                .w_fill()
                .p(20)
                .gap(10)
                .bg(palette.surface)
                .border(1, palette.border)
                .rounded(8)
                .items_center()
                .children(|ui| {
                    ui.spinner().size(16);
                    ui.text(t(lang, "Searching Hugging Face for compatible LoRA adapters…"))
                        .muted();
                });
        } else if items.is_empty() && state.model.lora_error.is_none() {
            let desc = if state.model.loras.is_some() {
                "No LoRA adapters were found for this base model. Try entering another Hugging Face base repo (org/name)."
            } else if active_model_name.is_none() {
                "Enter a Hugging Face base model repository (org/name) above, or load a model first to discover matching LoRA adapters."
            } else {
                "Press Find LoRAs to query compatible PEFT LoRA repositories on Hugging Face."
            };
            ui.column()
                .w_fill()
                .p(24)
                .bg(palette.surface)
                .border(1, palette.border)
                .rounded(8)
                .children(|ui| {
                    ui.empty(t(lang, "No LoRA adapters shown"))
                        .icon(IconName::Sparkle)
                        .description(t(lang, desc));
                });
        } else if !items.is_empty() {
            let expanded_repo = state.model.expanded_lora_repo.clone();
            let detail_loading = state.model.lora_detail_loading;
            let detail = state.model.lora_detail.clone();

            ui.column().w_fill().gap(8).children(|ui| {
                for item in &items {
                    let is_expanded = expanded_repo.as_deref() == Some(item.id.as_str());
                    let (author, short) = split_repo_id(&item.id);
                    let updated = item
                        .updated
                        .as_deref()
                        .map(|ts| ago_iso(ts, now_s))
                        .unwrap_or_default();

                    ui.key(("lora-repo", &item.id), |ui| {
                        ui.column()
                            .w_fill()
                            .p(12)
                            .gap(8)
                            .bg(palette.surface)
                            .border(
                                1,
                                if is_expanded {
                                    palette.accent
                                } else {
                                    palette.border
                                },
                            )
                            .rounded(8)
                            .children(|ui| {
                                ui.row()
                                    .w_fill()
                                    .gap(10)
                                    .items_center()
                                    .children(|ui| {
                                        ui.column().w_fill().gap(3).children(|ui| {
                                            ui.row()
                                                .w_fill()
                                                .gap(8)
                                                .items_center()
                                                .children(|ui| {
                                                    ui.text(short).font_semibold();
                                                    ui.text(author).text_sm().muted();
                                                    if item.cached {
                                                        ui.badge(t(lang, "Downloaded")).primary();
                                                    }
                                                    if item.gated {
                                                        ui.badge(t(lang, "Gated")).warning();
                                                    }
                                                });
                                            ui.row()
                                                .gap(12)
                                                .items_center()
                                                .children(|ui| {
                                                    ui.row().gap(4).items_center().children(|ui| {
                                                        ui.icon(IconName::Download)
                                                            .size(12)
                                                            .text_color(palette.muted);
                                                        ui.text(compact_count(Some(
                                                            item.downloads,
                                                        )))
                                                        .text_sm()
                                                        .mono()
                                                        .muted();
                                                    });
                                                    ui.row().gap(4).items_center().children(|ui| {
                                                        ui.icon(IconName::Star)
                                                            .size(12)
                                                            .text_color(palette.muted);
                                                        ui.text(compact_count(Some(item.likes)))
                                                            .text_sm()
                                                            .mono()
                                                            .muted();
                                                    });
                                                    if !updated.is_empty() {
                                                        ui.text(updated).text_sm().muted();
                                                    }
                                                });
                                        });

                                        if ui
                                            .button(t(lang, "Open on Hugging Face"))
                                            .ghost()
                                            .small()
                                            .icon(IconName::ExternalLink)
                                            .icon_only()
                                            .tooltip(t(lang, "Open repository on Hugging Face"))
                                            .clicked()
                                        {
                                            let url = format!(
                                                "{}/{}",
                                                safe_hub_origin(Some(&endpoint)),
                                                item.id
                                            );
                                            if let Err(e) = open_external_url(&url) {
                                                ui.copy_text(&url);
                                                ui.toast("Copied Hugging Face URL")
                                                    .description(e)
                                                    .warning();
                                            }
                                        }

                                        let btn_label = if is_expanded {
                                            t(lang, "Hide adapters")
                                        } else {
                                            t(lang, "Inspect adapters")
                                        };
                                        let btn_icon = if is_expanded {
                                            IconName::ChevronUp
                                        } else {
                                            IconName::ChevronDown
                                        };
                                        if ui
                                            .button(btn_label)
                                            .outline()
                                            .small()
                                            .icon(btn_icon)
                                            .clicked()
                                        {
                                            toggle_repo = Some(item.id.clone());
                                        }
                                    });

                                if is_expanded {
                                    ui.separator();
                                    render_lora_adapter_folders(
                                        ui,
                                        palette,
                                        lang,
                                        &item.id,
                                        detail_loading,
                                        detail.as_ref(),
                                        &attached_lora,
                                        &mut attach_lora,
                                        &mut retry_inspect,
                                    );
                                }
                            });
                    });
                }

                if next_cursor.is_some() {
                    ui.row()
                        .w_fill()
                        .justify_between()
                        .items_center()
                        .pt(4)
                        .children(|ui| {
                            ui.text(format!("Showing {} LoRA repositories", items.len()))
                                .text_sm()
                                .muted();
                            if ui
                                .button(t(lang, "Load more"))
                                .outline()
                                .small()
                                .icon(IconName::ChevronDown)
                                .loading(state.model.lora_loading)
                                .clicked()
                            {
                                load_more_loras = true;
                            }
                        });
                }
            });
        }
    });

    if use_active_model {
        state.model.lora_base_input.clear();
        trigger_lora_search(state, false);
    } else if run_search {
        trigger_lora_search(state, false);
    } else if load_more_loras {
        trigger_lora_search(state, true);
    }

    if let Some(repo_id) = toggle_repo {
        if state.model.expanded_lora_repo.as_deref() == Some(repo_id.as_str()) {
            state.model.expanded_lora_repo = None;
        } else {
            inspect_lora_repo(state, repo_id);
        }
    }

    if let Some(repo_id) = retry_inspect {
        inspect_lora_repo(state, repo_id);
    }

    if let Some(adapter_name) = attach_lora {
        state.model.form.lora = adapter_name.clone();
        ui.toast(t(lang, "LoRA adapter attached"))
            .description(format!(
                "{adapter_name} — reload the current model or load a model from Hub to apply it."
            ))
            .success();
    }

    if clear_lora {
        state.model.form.lora.clear();
    }

    if let Some(want) = reload_with_lora {
        dispatch_load_model(ui, state, want);
    }

    if go_lora_settings {
        state.model.view = ModelView::Current;
        state.model.settings_tab = ModelSettingsTab::Lora;
    }
}

#[allow(clippy::too_many_arguments)]
fn render_lora_adapter_folders(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    repo_id: &str,
    loading: bool,
    detail: Option<&crate::api::types::HubLoraInspectResponse>,
    attached_lora: &str,
    attach_lora: &mut Option<String>,
    retry_inspect: &mut Option<String>,
) {
    if loading {
        ui.row().py(8).gap(8).items_center().children(|ui| {
            ui.spinner().size(14);
            ui.text(t(lang, "Inspecting adapter_config.json folders…"))
                .text_sm()
                .muted();
        });
        return;
    }

    let Some(detail) = detail.filter(|d| d.repo.eq_ignore_ascii_case(repo_id)) else {
        ui.row()
            .w_fill()
            .py(6)
            .gap(8)
            .items_center()
            .children(|ui| {
                ui.text(t(
                    lang,
                    "Could not inspect adapter folders for this repository.",
                ))
                .text_sm()
                .text_color(palette.bad)
                .w_fill();
                if ui
                    .button(t(lang, "Retry"))
                    .outline()
                    .small()
                    .icon(IconName::Refresh)
                    .clicked()
                {
                    *retry_inspect = Some(repo_id.to_owned());
                }
            });
        return;
    };

    if detail.adapters.is_empty() {
        ui.text(t(lang, "No adapter_config.json found in this repository."))
            .text_sm()
            .muted();
        return;
    }

    ui.column().w_fill().gap(6).children(|ui| {
        for adapter in detail.adapters.iter().take(32) {
            render_single_lora_adapter_row(ui, palette, lang, adapter, attached_lora, attach_lora);
        }
    });
}

fn render_single_lora_adapter_row(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    adapter: &HubLoraAdapter,
    attached_lora: &str,
    attach_lora: &mut Option<String>,
) {
    let incompatible = adapter.why.as_deref().filter(|s| !s.is_empty());
    let is_attached = !attached_lora.is_empty() && attached_lora == adapter.name;
    let folder_title = if adapter.folder.is_empty() {
        t(lang, "(top folder)").into_owned()
    } else {
        adapter.folder.clone()
    };
    let alpha_label = format_lora_alpha(adapter.rank, adapter.scale);
    let module_list = if !adapter.targets.is_empty() {
        adapter.targets.join(", ")
    } else {
        adapter.linears.join(", ")
    };

    ui.key(("lora-adapter", &adapter.name), |ui| {
        ui.row()
            .w_fill()
            .p(10)
            .gap(10)
            .bg(if is_attached {
                palette.ok_bg()
            } else {
                palette.bg
            })
            .border(
                1,
                if is_attached {
                    palette.hint_ok_border()
                } else {
                    palette.border
                },
            )
            .rounded(6)
            .items_center()
            .children(|ui| {
                ui.column().w_fill().gap(4).children(|ui| {
                    ui.flow().w_fill().gap(6).items_center().children(|ui| {
                        ui.text(&folder_title).font_medium().mono();
                        if let Some(r) = adapter.rank {
                            ui.badge(format!("r{r}"));
                        }
                        if let Some(ref alpha) = alpha_label {
                            ui.badge(alpha).primary();
                        }
                        if let Some(sz) = adapter.size.filter(|&s| s > 0) {
                            ui.badge(gb_bytes(sz));
                        }
                        if adapter.layers > 0 {
                            ui.badge(format!("{} layers", adapter.layers));
                        }
                    });

                    if let Some(reason) = incompatible {
                        ui.text(format!("{}: {reason}", t(lang, "Cannot load")))
                            .text_sm()
                            .text_color(palette.bad)
                            .w_fill();
                    } else {
                        let mut meta_parts = Vec::new();
                        if !module_list.is_empty() {
                            meta_parts.push(format!("Targets: {module_list}"));
                        }
                        if let Some(ref base) = adapter.base
                            && !base.is_empty()
                        {
                            meta_parts.push(format!("Trained on {base}"));
                        }
                        if !meta_parts.is_empty() {
                            ui.text(meta_parts.join("  ·  "))
                                .text_sm()
                                .muted()
                                .w_fill();
                        }
                    }
                });

                if incompatible.is_none() {
                    let btn = if is_attached {
                        ui.button(t(lang, "Attached"))
                            .outline()
                            .small()
                            .icon(IconName::Check)
                            .disabled(true)
                    } else {
                        ui.button(t(lang, "Attach LoRA"))
                            .primary()
                            .small()
                            .icon(IconName::Plus)
                    };
                    if btn.clicked() {
                        *attach_lora = Some(adapter.name.clone());
                    }
                }
            });
    });
}

// ============================================================================
// Header tools: search, order, mirror
// ============================================================================

/// How long typing rests before it is searched for.
const TYPING_REST: Duration = Duration::from_millis(400);
const ENDPOINT_DIALOG: &str = "flyx-hub-endpoint";

pub(super) fn render_tools(ui: &mut Ui<'_>, state: &mut AppState, narrow: bool) {
    let lang = state.lang;
    let input = ui
        .text_input(&mut state.model.hub_query)
        .placeholder(t(
            lang,
            if narrow { "Search" } else { "Search Hugging Face, or give a repository: org/name" },
        ))
        .icon(IconName::Search)
        .clearable()
        .w_fill()
        .response();
    if input.submitted() {
        let endpoint = active_hub_endpoint(state);
        if let Some(spec) = parse_hub_spec(&state.model.hub_query, Some(&endpoint)) {
            open_hub_repo(state, spec);
        }
        search_hub(state, 0);
    } else if input.changed() {
        let now = ui.elapsed();
        HUB_UI.with(|cell| cell.borrow_mut().typed_at = Some(now));
    }

    if !HUB_SORTS.iter().any(|(k, _)| *k == state.model.hub_sort) {
        state.model.hub_sort = HUB_SORTS[0].0.to_owned();
    }
    let sorts: Vec<(String, _)> =
        HUB_SORTS.iter().map(|(k, label)| ((*k).to_owned(), t(lang, label))).collect();
    let before = state.model.hub_sort.clone();
    ui.select(&mut state.model.hub_sort, &sorts).w(if narrow { 118 } else { 164 });
    if state.model.hub_sort != before {
        search_hub(state, 0);
    }
    if ui
        .button(t(lang, "Hub mirror"))
        .outline()
        .icon(IconName::Server)
        .icon_only()
        .tooltip(t(lang, "Hub mirror"))
        .clicked()
    {
        state.model.hub_endpoint_open = true;
    }
}

/// Where the Hub is asked: huggingface.co, a mirror of it, or an address given.
pub(super) fn render_endpoint_dialog(ui: &mut Ui<'_>, state: &mut AppState) {
    let lang = state.lang;
    match (state.model.hub_endpoint_open, ui.is_dialog_open(ENDPOINT_DIALOG)) {
        (true, false) => {
            state.model.hub_endpoint_draft = active_hub_endpoint(state);
            state.model.hub_endpoint_error = None;
            ui.open_dialog(ENDPOINT_DIALOG);
        }
        (false, true) => ui.close_dialog(ENDPOINT_DIALOG),
        _ => {}
    }
    if !state.model.hub_endpoint_open {
        return;
    }
    let p = FlyxPalette::from_ui(ui);
    let config = state.model.hub_config.clone();
    let mut save = None;
    ui.dialog(ENDPOINT_DIALOG).title(t(lang, "Hub mirror")).children(|ui| {
        ui.column().w_fill().gap(16).children(|ui| {
            ui.row().gap(8).children(|ui| {
                for origin in [DEFAULT_HF_ORIGIN, HF_MIRROR_PRESET] {
                    let chosen = state.model.hub_endpoint_draft.trim_end_matches('/') == origin;
                    if kit::choice(ui, chosen, host_of(origin), None) {
                        state.model.hub_endpoint_draft = origin.to_owned();
                    }
                }
            });
            let from_env = config.as_ref().is_some_and(|c| c.source == "HF_ENDPOINT");
            let help = if from_env { t(lang, "from HF_ENDPOINT") } else { "".into() };
            kit::field(ui, &t(lang, "Hugging Face mirror or endpoint"), &help, |ui| {
                let typed = ui
                    .text_input(&mut state.model.hub_endpoint_draft)
                    .placeholder(DEFAULT_HF_ORIGIN)
                    .w_fill()
                    .response();
                if typed.submitted() {
                    save = Some(state.model.hub_endpoint_draft.trim().to_owned());
                }
            });
            if let Some(err) = &state.model.hub_endpoint_error {
                ui.text(t_err(lang, err)).text_size(12.5).text_color(p.bad).w_fill();
            }
            ui.row().w_fill().gap(8).items_center().children(|ui| {
                if ui.button(t(lang, "Reset")).outline().clicked() {
                    save = Some(String::new());
                }
                ui.spacer();
                if ui.button(t(lang, "Cancel")).outline().clicked() {
                    state.model.hub_endpoint_open = false;
                }
                if ui.button(t(lang, "Apply")).primary().clicked() {
                    save = Some(state.model.hub_endpoint_draft.trim().to_owned());
                }
            });
        });
    });
    if let Some(endpoint) = save {
        state.model.hub_endpoint_error = None;
        // A new address closes the dialog as it arrives; the one in use closes it now.
        let asked = if endpoint.is_empty() {
            config.map(|c| c.default_endpoint).unwrap_or_default()
        } else {
            endpoint.clone()
        };
        if asked.trim_end_matches('/') == active_hub_endpoint(state).trim_end_matches('/') {
            state.model.hub_endpoint_open = false;
        }
        state.send_cmd(WorkerCommand::SetHubEndpoint { endpoint });
    }
    if ui.dialog_dismissed(ENDPOINT_DIALOG) {
        state.model.hub_endpoint_open = false;
    }
}

// ============================================================================
// The repositories, and the files of the one chosen
// ============================================================================

pub(super) fn render(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut LibraryUi,
    narrow: bool,
) {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let found = state.model.hub_results.as_ref().map(|r| !r.models.is_empty());
    if found != Some(true) && state.model.selected_repo.is_none() {
        let offline = state.model.hub_config.as_ref().is_some_and(|c| c.offline);
        match state.model.hub_search_error.clone() {
            Some(_) if offline => {
                let text = t(lang, "Hugging Face is off: HF_HUB_OFFLINE is set.");
                if blank(ui, p, false, &text, Some(&t(lang, "On this PC"))) {
                    state.model.library_tab = ModelsTab::Local;
                    state.persist_store();
                }
            }
            Some(err) => {
                if blank(ui, p, false, &t_err(lang, &err), Some(&t(lang, "Use a mirror"))) {
                    state.model.hub_endpoint_open = true;
                }
            }
            None if found.is_some() && !state.model.hub_searching => {
                blank(ui, p, false, &t(lang, "Nothing matches."), None);
            }
            None => {
                blank(ui, p, true, &t(lang, "Asking Hugging Face ..."), None);
            }
        }
        return;
    }
    ui.row().w_fill().h_fill().items_stretch().children(|ui| {
        ui.column().w(if narrow { LIST_NARROW_W } else { LIST_W }).h_fill().children(|ui| {
            render_repo_list(ui, state, p, narrow);
        });
        ui.column().w(1).h_fill().bg(p.border).children(|_| {});
        ui.column().w_fill().h_fill().children(|ui| {
            render_repo(ui, state, local, p, narrow);
        });
    });
}

fn render_repo_list(ui: &mut Ui<'_>, state: &mut AppState, p: FlyxPalette, narrow: bool) {
    let lang = state.lang;
    let results = state.model.hub_results.clone().unwrap_or_default();
    let mut turn = None;

    if state.model.hub_query.trim().is_empty() && results.architectures.len() > 1 {
        let mut archs = vec![(String::new(), t(lang, "All architectures").into_owned())];
        archs.extend(results.architectures.iter().map(|a| (a.clone(), a.clone())));
        let before = state.model.hub_arch.clone();
        ui.row().w_fill().px(12).pt(12).children(|ui| {
            ui.select(&mut state.model.hub_arch, &archs).small().w_fill();
        });
        if state.model.hub_arch != before {
            turn = Some(0);
        }
    }

    if results.models.is_empty() {
        let searching = state.model.hub_searching;
        let error = state.model.hub_search_error.as_deref().filter(|_| !searching);
        let (text, action) = match error {
            Some(err) => (t_err(lang, err).into(), Some(t(lang, "Retry"))),
            None if searching => (t(lang, "Asking Hugging Face ..."), None),
            None => (t(lang, "Nothing matches."), None),
        };
        if blank(ui, p, searching, &text, action.as_deref()) {
            turn = Some(state.model.hub_page);
        }
    } else {
        let chosen = state.model.selected_repo.clone();
        let chosen = chosen.as_deref().map(|r| split_repo_and_rev(r).0).unwrap_or_default();
        ui.key(("repos", state.model.hub_page, &results.query, &results.arch), |ui| {
            ui.scroll().w_fill().h_fill().p(12).gap(2).children(|ui| {
                for item in &results.models {
                    if repo_row(ui, p, lang, item, item.id == chosen, narrow) {
                        open_repo(state, &item.id);
                    }
                }
            });
        });
    }

    let page = state.model.hub_page;
    let next = results.next_cursor.filter(|c| !c.is_empty());
    hairline(ui, p);
    ui.row().w_fill().h(FOOTER_H).px(12).gap(4).items_center().children(|ui| {
        let arrow = |ui: &mut Ui<'_>, icon, label, on: bool| {
            let label = t(lang, label);
            ui.button(&label).ghost().small().icon(icon).icon_only().tooltip(&label).disabled(!on)
                .clicked()
        };
        if arrow(ui, IconName::ChevronLeft, "Prev page", page > 0) {
            turn = Some(page - 1);
        }
        ui.text(t(lang, &format!("Page {}", page + 1)))
            .text_size(12.5)
            .muted()
            .tabular_nums(true);
        if arrow(ui, IconName::ChevronRight, "Next page", next.is_some()) {
            state.model.hub_cursors.truncate(page + 1);
            state.model.hub_cursors.extend(next);
            turn = Some(page + 1);
        }
        ui.spacer();
        if ui
            .button(t(lang, "Refresh"))
            .ghost()
            .small()
            .icon(IconName::Refresh)
            .icon_only()
            .tooltip(t(lang, "Refresh"))
            .loading(state.model.hub_searching)
            .clicked()
        {
            turn = Some(page);
        }
    });
    if let Some(page) = turn {
        search_hub(state, page);
    }
}

fn repo_row(
    ui: &mut Ui<'_>,
    p: FlyxPalette,
    lang: Lang,
    item: &HubSearchItem,
    chosen: bool,
    narrow: bool,
) -> bool {
    let (owner, name) = split_repo_id(&item.id);
    list_row(
        ui,
        p,
        (&item.id, name, owner),
        (chosen, item.runs == Some(false)),
        |ui| {
            let marks = [
                (item.gated, IconName::Lock, p.faint, "gated"),
                (item.drafter, IconName::Zap, p.faint, "drafter"),
                (item.cached, IconName::Check, p.accent, "downloaded"),
            ];
            for (_, icon, ink, tip) in marks.into_iter().filter(|m| m.0) {
                ui.icon(icon).size(13).text_color(ink).tooltip(t(lang, tip));
            }
        },
        |ui| {
            let mut count = |w, icon, n| {
                ui.row().w(w).gap(4).items_center().justify_end().children(|ui| {
                    ui.icon(icon).size(11).text_color(p.faint);
                    ui.text(compact_count(Some(n)))
                        .text_size(12)
                        .text_color(p.faint)
                        .tabular_nums(true);
                });
            };
            count(62, IconName::Download, item.downloads);
            if !narrow {
                count(52, IconName::Heart, item.likes);
            }
        },
    )
}

fn render_repo(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut LibraryUi,
    p: FlyxPalette,
    narrow: bool,
) {
    let lang = state.lang;
    let Some(spec) = state.model.selected_repo.clone() else {
        blank(ui, p, false, &t(lang, "Pick a repository on the left to see its files."), None);
        return;
    };
    let Some(files) = state.model.repo_files.clone() else {
        match state.model.repo_error.clone() {
            Some(err) => {
                if blank(ui, p, false, &t_err(lang, &err), Some(&t(lang, "Retry"))) {
                    ask_files(state, spec);
                }
            }
            None => {
                let text = t(lang, &format!("Asking Hugging Face about {spec} ...")).into_owned();
                blank(ui, p, true, &text, None);
            }
        }
        return;
    };

    let rows = repo_rows(state, &files);
    let mut stats = Vec::new();
    if let Some(info) = &files.info {
        stats.push(format!("{} {}", t(lang, "Downloads"), compact_count(Some(info.downloads))));
        stats.push(format!("{} {}", t(lang, "Likes"), compact_count(Some(info.likes))));
        stats.extend(info.architecture.clone().filter(|a| !a.is_empty()));
        if let Some(n) = info.parameters.filter(|&n| n > 0) {
            stats.push(format!("{} {}", compact_count(Some(n)), t(lang, "parameters")));
        }
        if let Some(n) = info.context.filter(|&n| n > 0) {
            stats.push(format!("{} {}", ktok(n), t(lang, "context")));
        }
        stats.extend(info.license.clone().filter(|l| !l.is_empty()));
        if let Some(at) = info.updated.as_deref() {
            let when = ago_iso(at, current_timestamp_s(state));
            if !when.is_empty() {
                stats.push(t(lang, &when).into_owned());
            }
        }
    }
    let note = if files.runs == Some(false) {
        Some(t(lang, "This build does not run this architecture."))
    } else if files.from_cache {
        Some(t(lang, "From the local cache: Hugging Face was not reached."))
    } else {
        None
    };
    let (id, revision) = split_repo_and_rev(&spec);
    let (owner, name) = split_repo_id(id);
    let empty = t(lang, &format!("No GGUF or .flyx files in {spec}.")).into_owned();
    let detail = Detail {
        name,
        owner,
        revision: if revision == "main" { "" } else { revision },
        stats,
        note: note.map(|n| n.into_owned()),
        rows: &rows,
        columns: Columns { when: false, on_disk: true, fit_words: !narrow },
        empty: &empty,
    };
    render_detail(ui, state, local, &detail, |ui, state| {
        copy_button(ui, lang, &spec);
        let label = t(lang, "Open on Hugging Face");
        let button = ui.button(&label).ghost().small().icon(IconName::ExternalLink).icon_only();
        if button.tooltip(&label).clicked() {
            let endpoint = Some(files.endpoint.clone()).filter(|e| !e.is_empty());
            let endpoint = endpoint.unwrap_or_else(|| active_hub_endpoint(state));
            let url = format!("{}/{id}", safe_hub_origin(Some(&endpoint)));
            if open_external_url(&url).is_err() {
                ui.copy_text(&url);
                ui.toast(t(lang, "Copied"));
            }
        }
    });
}

/// The repository's files as the table lists them: what loads first, then what goes with it.
fn repo_rows(state: &AppState, files: &HubRepoFiles) -> Vec<FileRow> {
    let lang = state.lang;
    let tm = state.telemetry.as_ref();
    let runs = files.runs != Some(false);
    let remembered = tm.and_then(|t| t.load.remembered.as_ref()).map(|w| w.model.as_str());
    let of_drafter = files.drafter_repo || files.drafter.is_some();
    let row = |spec: &str, role: Role, name: &str, size: u64, on_disk: bool| FileRow {
        size,
        on_disk,
        ..FileRow::new(spec, role, name)
    };
    let mut rows = Vec::new();

    for f in &files.flyx {
        let quant = f.quant.as_deref().unwrap_or_default();
        let twin = files.flyx.iter().filter(|x| x.quant == f.quant).count() > 1;
        let label = if twin { f.file.clone() } else { format_quant_label(quant, &f.file) };
        let serving = is_hub_file_serving(tm, &f.name, f.disk.as_deref(), f.cached);
        let mut r = row(&f.name, Role::Model, &label, f.size, f.cached);
        if !twin {
            r.notes.push(".flyx".to_owned());
        }
        r.fit = Some(compute_fit_badge(f.size, None, serving, tm));
        r.serving = serving;
        r.loadable = runs;
        r.cached_as = f.cached.then(|| f.name.clone());
        r.path = f.disk.clone();
        rows.push(r);
    }
    for g in &files.ggufs {
        let serving = is_hub_file_serving(tm, &g.name, g.disk.as_deref(), g.cached);
        let role = if of_drafter { Role::Drafter(None) } else { Role::Model };
        let label = format_quant_label(&g.quant, &g.name);
        let mut r = row(&g.name, role, &label, g.size, g.cached);
        if g.split && !g.complete {
            r.notes.push(t(lang, "split, incomplete").into_owned());
            r.loadable = false;
        } else if g.parts > 1 {
            r.notes.push(t(lang, &format!("{} parts", g.parts)).into_owned());
        }
        if remembered == Some(g.name.as_str()) && !serving {
            r.notes.push(t(lang, "last loaded").into_owned());
        }
        r.fit = (!of_drafter).then(|| compute_fit_badge(g.size, g.fit.as_ref(), serving, tm));
        r.serving = serving;
        r.loadable &= runs || of_drafter;
        r.cached_as = g.cached.then(|| g.name.clone());
        r.path = g.disk.clone();
        rows.push(r);
    }
    if let Some(d) = files.drafter.as_ref().filter(|_| files.ggufs.is_empty()) {
        let (_, name) = split_repo_id(split_repo_and_rev(&files.repo).0);
        let kind = Some(d.kind.clone()).filter(|k| !k.is_empty());
        let mut r = row(&files.repo, Role::Drafter(kind), name, d.size, false);
        r.notes.push(drafter_label(&d.kind).to_owned());
        rows.push(r);
    }
    for c in &files.companions {
        let projector = c.kind == "mmproj";
        let kind = if c.drafter_kind.is_empty() { &c.kind } else { &c.drafter_kind };
        let role = if projector {
            Role::Projector
        } else {
            Role::Drafter(resolve_paired_drafter_kind(files, &c.name).map(ToOwned::to_owned))
        };
        let mut r = row(&c.name, role, &c.file, c.size, c.cached);
        r.notes.push(if projector {
            t(lang, "Vision projector").into_owned()
        } else {
            drafter_label(kind).to_owned()
        });
        if c.default {
            r.notes.push(t(lang, "auto").into_owned());
        }
        rows.push(r);
    }
    rows.extend(files.known_drafters.iter().map(|k| known_drafter_row(state, k)));
    rows
}

/// Opens `repo` (`org/name`, `@revision`) in the right pane.
pub(super) fn open_repo(state: &mut AppState, repo: &str) {
    let endpoint = active_hub_endpoint(state);
    if let Some(spec) = parse_hub_spec(repo, Some(&endpoint)) {
        open_hub_repo(state, spec);
    }
}

fn ask_files(state: &mut AppState, repo_spec: String) {
    let seq = state.next_request_seq();
    state.model.repo_seq = seq;
    state.model.repo_loading = true;
    state.model.repo_error = None;
    state.send_cmd(WorkerCommand::HubFiles { seq, repo_spec });
}

// ============================================================================
// Worker Dispatch & State Synchronization Helpers
// ============================================================================

/// Keeps the browser asking: the Hub's address, the first page, what was typed, and a repository
/// to show before one is chosen.
pub(super) fn sync(ui: &mut Ui<'_>, state: &mut AppState) {
    sync_hub_local_state(state);
    if state.offline {
        return;
    }
    let now = ui.elapsed();
    let (config, search) = HUB_UI.with(|cell| {
        let mut local = cell.borrow_mut();
        let config = !local.hub_config_requested && state.model.hub_config.is_none();
        local.hub_config_requested |= config;
        let first = !local.initial_search_sent && state.model.hub_results.is_none();
        let rested = local.typed_at.map(|at| now.saturating_sub(at));
        if let Some(rest) = rested.filter(|r| *r < TYPING_REST) {
            ui.request_repaint_after(TYPING_REST - rest);
        }
        (config, first || rested.is_some_and(|r| r >= TYPING_REST))
    });
    if config {
        state.send_cmd(WorkerCommand::GetHubConfig);
    }
    if search {
        search_hub(state, 0);
    }
    if state.model.selected_repo.is_none()
        && let Some(found) = &state.model.hub_results
    {
        let served = state
            .telemetry
            .as_ref()
            .and_then(|tm| tm.load.loaded.as_ref())
            .filter(|w| parse_hub_spec(&w.model, None).is_some())
            .map(|w| w.model.clone());
        let first = || found.models.iter().find(|m| m.runs != Some(false)).map(|m| m.id.clone());
        if let Some(repo) = served.or_else(first) {
            open_repo(state, &repo);
        }
    }
}

fn sync_hub_local_state(state: &mut AppState) {
    let mut refresh_after_endpoint_change = false;
    let mut refresh_repo_after_endpoint_change: Option<String> = None;

    HUB_UI.with(|cell| {
        let mut local = cell.borrow_mut();

        if local.server_url_seen != state.server_url {
            local.server_url_seen = state.server_url.clone();
            local.hub_config_requested = false;
            local.last_endpoint_seen = None;
            local.initial_search_sent = false;
            local.accumulated_loras.clear();
            local.lora_next_cursor = None;
            local.initial_lora_key = None;
            local.appending_loras = false;
        }

        // Detect endpoint change from POST /v1/hub/config and re-run active queries.
        if let Some(ref cfg) = state.model.hub_config {
            match local.last_endpoint_seen.as_deref() {
                Some(prev) if prev != cfg.endpoint => {
                    local.last_endpoint_seen = Some(cfg.endpoint.clone());
                    refresh_after_endpoint_change = true;
                    state.model.hub_endpoint_open = false;
                    refresh_repo_after_endpoint_change = state.model.selected_repo.clone();
                }
                None => {
                    local.last_endpoint_seen = Some(cfg.endpoint.clone());
                }
                _ => {}
            }
        }

        // Apply pending quant selection once HubFiles completes.
        if !state.model.repo_loading
            && state.model.repo_seq != local.last_repo_seq_applied
            && let Some(ref files) = state.model.repo_files
        {
            local.last_repo_seq_applied = state.model.repo_seq;
            if let Some(want_q) = local.pending_quant_select.take() {
                if let Some(hit) = match_repo_quant(files, &want_q) {
                    state.model.selected_file = Some(hit);
                }
            } else if state.model.selected_file.is_none() {
                let total = files.ggufs.len() + files.flyx.len();
                if total == 1 {
                    if let Some(g) = files.ggufs.first().filter(|g| !g.split || g.complete) {
                        state.model.selected_file = Some(g.name.clone());
                    } else if let Some(f) = files.flyx.first() {
                        state.model.selected_file = Some(f.name.clone());
                    }
                }
            }
        }
    });

    if refresh_after_endpoint_change {
        search_hub(state, 0);
        if let Some(repo_spec) = refresh_repo_after_endpoint_change {
            ask_files(state, repo_spec);
        }
    }
}

fn sync_lora_local_state(state: &mut AppState) {
    HUB_UI.with(|cell| {
        let mut local = cell.borrow_mut();

        if local.server_url_seen != state.server_url {
            local.server_url_seen = state.server_url.clone();
            local.accumulated_loras.clear();
            local.lora_next_cursor = None;
            local.initial_lora_key = None;
            local.appending_loras = false;
        }

        if !state.model.lora_loading
            && let Some(ref resp) = state.model.loras
        {
            if state.model.lora_seq != local.last_lora_seq_applied {
                local.last_lora_seq_applied = state.model.lora_seq;
                local.lora_next_cursor = resp.next_cursor.clone();
                if local.appending_loras {
                    for item in &resp.models {
                        if !local.accumulated_loras.iter().any(|x| x.id == item.id) {
                            local.accumulated_loras.push(item.clone());
                        }
                    }
                    local.appending_loras = false;
                } else {
                    local.accumulated_loras = resp.models.clone();
                }
            } else if local.accumulated_loras.is_empty() && !resp.models.is_empty() {
                local.accumulated_loras = resp.models.clone();
                local.lora_next_cursor = resp.next_cursor.clone();
            }
        }
    });
}

/// Asks for page `page` of the search as it stands; the pages before it were seen.
fn search_hub(state: &mut AppState, page: usize) {
    let endpoint = active_hub_endpoint(state);
    if page == 0 {
        state.model.hub_cursors = vec![String::new()];
    }
    let Some(cursor) = state.model.hub_cursors.get(page).cloned() else {
        return;
    };
    state.model.hub_page = page;

    let raw_q = state.model.hub_query.trim();
    let query = match parse_hub_spec(raw_q, Some(&endpoint)) {
        Some(spec) => spec.repo,
        None => raw_q.to_owned(),
    };
    let sort = if state.model.hub_sort.is_empty() {
        "trending".to_owned()
    } else {
        state.model.hub_sort.clone()
    };
    let arch = if query.is_empty() {
        state.model.hub_arch.clone()
    } else {
        String::new()
    };

    let seq = state.next_request_seq();
    state.model.hub_search_seq = seq;
    state.model.hub_searching = true;
    state.model.hub_search_error = None;

    HUB_UI.with(|cell| {
        let mut local = cell.borrow_mut();
        local.initial_search_sent = true;
        local.typed_at = None;
    });

    state.send_cmd(WorkerCommand::HubSearch {
        seq,
        query,
        sort,
        arch,
        limit: SEARCH_PAGE_LIMIT,
        cursor,
    });
}

fn open_hub_repo(state: &mut AppState, spec: ParsedHubSpec) {
    let repo_spec = spec.repo_spec();
    state.model.selected_repo = Some(repo_spec.clone());
    state.model.selected_file = None;
    state.model.selected_drafter_companion = None;
    state.model.selected_vision_companion = None;
    state.model.repo_files = None;

    HUB_UI.with(|cell| {
        cell.borrow_mut().pending_quant_select = spec.quant;
    });

    ask_files(state, repo_spec);
}

fn trigger_lora_search(state: &mut AppState, append_more: bool) {
    let endpoint = active_hub_endpoint(state);
    let cursor = if append_more {
        let next = HUB_UI.with(|cell| cell.borrow().lora_next_cursor.clone());
        match next.filter(|s| !s.is_empty()) {
            Some(c) => c,
            None => return,
        }
    } else {
        String::new()
    };

    let raw_base = state.model.lora_base_input.trim();
    let base = if raw_base.is_empty() {
        None
    } else {
        Some(
            parse_hub_spec(raw_base, Some(&endpoint))
                .map(|s| s.repo)
                .unwrap_or_else(|| raw_base.to_owned()),
        )
    };
    let model = if base.is_none() {
        active_model_spec(state)
    } else {
        None
    };

    let seq = state.next_request_seq();
    state.model.lora_seq = seq;
    state.model.lora_loading = true;
    state.model.lora_error = None;
    if !append_more {
        state.model.expanded_lora_repo = None;
        state.model.lora_detail = None;
    }

    HUB_UI.with(|cell| {
        cell.borrow_mut().appending_loras = append_more;
    });

    state.send_cmd(WorkerCommand::HubLoras {
        seq,
        base,
        model,
        cursor,
    });
}

fn inspect_lora_repo(state: &mut AppState, repo_spec: String) {
    let seq = state.next_request_seq();
    state.model.expanded_lora_repo = Some(repo_spec.clone());
    state.model.lora_detail_seq = seq;
    state.model.lora_detail_loading = true;
    state.model.lora_detail = None;
    state.send_cmd(WorkerCommand::HubLoraInspect { seq, repo_spec });
}

fn dispatch_load_model(ui: &mut Ui<'_>, state: &mut AppState, want: LoadWant) {
    let label = want.model.clone();
    state.model.last_attempt = Some(want.clone());
    state.model.action_error = None;
    state.send_cmd(WorkerCommand::LoadModel { want });
    ui.toast(t(state.lang, "Starting model load"))
        .description(label)
        .primary();
}

// ============================================================================
// Pure Parsing, Fit Badge & Payload Helpers (Unit Tested)
// ============================================================================

fn strip_ascii_ci_prefix<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let n = prefix.len();
    if s.len() >= n
        && s.is_char_boundary(n)
        && s.as_bytes()[..n].eq_ignore_ascii_case(prefix.as_bytes())
    {
        Some(&s[n..])
    } else {
        None
    }
}

/// Returns a validated `http(s)://...` origin without trailing slash, defaulting
/// to `https://huggingface.co`.
pub fn safe_hub_origin(raw: Option<&str>) -> String {
    if let Some(u) = raw.map(str::trim)
        && (strip_ascii_ci_prefix(u, "https://").is_some_and(|rest| !rest.is_empty())
            || strip_ascii_ci_prefix(u, "http://").is_some_and(|rest| !rest.is_empty()))
    {
        return u.trim_end_matches('/').to_owned();
    }
    DEFAULT_HF_ORIGIN.to_owned()
}

/// Extracts `host[:port]` from an HTTP(S) URL, falling back to `"huggingface.co"`.
pub fn host_of(url: &str) -> &str {
    let trimmed = url.trim();
    let without_scheme = strip_ascii_ci_prefix(trimmed, "https://")
        .or_else(|| strip_ascii_ci_prefix(trimmed, "http://"))
        .unwrap_or(trimmed);
    let host = without_scheme.split('/').next().unwrap_or("");
    if host.is_empty() {
        "huggingface.co"
    } else {
        host
    }
}

/// Strips standard Hugging Face / mirror URL prefixes (plus an optional custom
/// mirror origin) from user input.
pub fn strip_hub_prefix<'a>(raw: &'a str, extra_origin: Option<&str>) -> &'a str {
    let s = raw.trim();
    if let Some(extra) = extra_origin {
        let clean = safe_hub_origin(Some(extra));
        let with_slash = format!("{clean}/");
        if let Some(rest) = strip_ascii_ci_prefix(s, &with_slash)
            && !rest.is_empty()
        {
            return rest;
        }
        let host_prefix = format!("{}/", host_of(&clean));
        if let Some(rest) = strip_ascii_ci_prefix(s, &host_prefix)
            && !rest.is_empty()
        {
            return rest;
        }
    }
    const PREFIXES: &[&str] = &[
        "https://huggingface.co/",
        "http://huggingface.co/",
        "huggingface.co/",
        "https://hf.co/",
        "http://hf.co/",
        "hf.co/",
        "https://hf-mirror.com/",
        "http://hf-mirror.com/",
        "hf-mirror.com/",
    ];
    for p in PREFIXES {
        if let Some(rest) = strip_ascii_ci_prefix(s, p)
            && !rest.is_empty()
        {
            return rest;
        }
    }
    s
}

fn is_hub_token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Parses a Hugging Face repository ID or URL (`org/name[:quant|file][@rev]`).
///
/// Rejects bare relative paths ending in `.gguf` or `.flyx` without a `:`
/// selector so local relative file paths are not misclassified as Hub repos.
pub fn parse_hub_spec(input: &str, extra_origin: Option<&str>) -> Option<ParsedHubSpec> {
    let stripped = strip_hub_prefix(input, extra_origin).trim_end_matches('/');
    if stripped.is_empty() {
        return None;
    }

    // Handle pasted browser URLs like `org/repo/tree/main` or `org/repo/blob/main/file.gguf`
    let normalized_storage: String;
    let candidate = if let Some((head, tail)) = stripped.split_once("/tree/") {
        let rev = tail.split('/').next().unwrap_or("");
        if !rev.is_empty() && rev != "main" {
            normalized_storage = format!("{head}@{rev}");
            normalized_storage.as_str()
        } else {
            head
        }
    } else if let Some((head, tail)) = stripped.split_once("/blob/") {
        let mut parts = tail.splitn(2, '/');
        let rev = parts.next().unwrap_or("");
        let file = parts.next().unwrap_or("");
        let file_base = file.rsplit('/').next().unwrap_or("");
        if !file_base.is_empty() {
            normalized_storage = if !rev.is_empty() && rev != "main" {
                format!("{head}:{file_base}@{rev}")
            } else {
                format!("{head}:{file_base}")
            };
            normalized_storage.as_str()
        } else {
            head
        }
    } else {
        stripped
    };

    // Split optional `@revision`
    let (before_at, rev_opt) = match candidate.split_once('@') {
        Some((head, rev)) => {
            if !is_hub_token(rev) {
                return None;
            }
            (head, Some(rev.to_owned()))
        }
        None => (candidate, None),
    };

    // Split optional `:quant|file`
    let (repo_part, quant_opt) = match before_at.split_once(':') {
        Some((repo, quant)) => {
            if !is_hub_token(quant) {
                return None;
            }
            (repo, Some(quant.to_owned()))
        }
        None => (before_at, None),
    };

    // Validate `org/name` (exactly two slash-separated tokens)
    let (org, name) = repo_part.split_once('/')?;
    if name.contains('/') || !is_hub_token(org) || !is_hub_token(name) {
        return None;
    }

    // Reject bare `dir/model.gguf` or `dir/model.flyx` without a `:` selector.
    if quant_opt.is_none() {
        let low = name.to_ascii_lowercase();
        if low.ends_with(".gguf") || low.ends_with(".flyx") {
            return None;
        }
    }

    Some(ParsedHubSpec {
        repo: format!("{org}/{name}"),
        quant: quant_opt,
        revision: rev_opt,
    })
}

/// Splits `org/repo` into `(author, short_name)`.
pub fn split_repo_id(id: &str) -> (&str, &str) {
    match id.split_once('/') {
        Some((org, short)) => (org, short),
        None => ("", id),
    }
}

fn split_repo_and_rev(spec: &str) -> (&str, &str) {
    match spec.split_once('@') {
        Some((repo, rev)) => (repo, rev),
        None => (spec, ""),
    }
}

/// Formats a human-readable drafter label from the server's kind token.
pub fn drafter_label(kind: &str) -> &str {
    match kind.trim().to_ascii_lowercase().as_str() {
        "mtp" => "MTP",
        "dflash2" => "DFlash2",
        "dflash" => "DFlash",
        "dspark" => "DSpark",
        "dspine" => "DSpine",
        "eagle4" => "EAGLE-4",
        "" => "Drafter",
        _ => kind.trim(),
    }
}

pub(super) fn is_file_drafter_kind(kind: &str) -> bool {
    FILE_DRAFTER_KINDS
        .iter()
        .any(|k| k.eq_ignore_ascii_case(kind.trim()))
}

/// Formats a quantization display label from an explicit `quant` string or file spec.
pub fn format_quant_label(quant: &str, fallback_name: &str) -> String {
    let q = quant.trim();
    if !q.is_empty() {
        return q.to_owned();
    }
    let before_at = fallback_name.split('@').next().unwrap_or(fallback_name);
    if let Some((_, sel)) = before_at.split_once(':')
        && !sel.trim().is_empty()
    {
        return sel.trim().to_owned();
    }
    base_name(before_at, false).to_owned()
}

/// Formats LoRA `alpha` / `scale` from `HubLoraAdapter` fields (`scale = lora_alpha / r`).
pub fn format_lora_alpha(rank: Option<u32>, scale: Option<f64>) -> Option<String> {
    let s = scale.filter(|v| v.is_finite() && *v > 0.0)?;
    if let Some(r) = rank.filter(|&r| r > 0) {
        let alpha = s * (r as f64);
        let rounded = alpha.round();
        if (alpha - rounded).abs() < 1e-4 {
            Some(format!("alpha {}", rounded as u64))
        } else {
            Some(format!("alpha {alpha:.1}"))
        }
    } else {
        Some(format!("scale {s:.2}"))
    }
}

/// Computes GPU memory budget `(budget_bytes, reserve_bytes)` from live telemetry.
pub fn model_budget_bytes(tm: Option<&TelemetrySnapshot>) -> Option<(u64, Option<u64>)> {
    let tm = tm?;
    if let Some(budget) = tm.memory.ledger_budget.filter(|&b| b > 0) {
        return Some((budget, tm.memory.device_reserve));
    }
    let dev = tm.device.as_ref()?;
    let total = dev.mem_total.filter(|&v| v > 0)?;
    let used = dev.mem_used?;
    let reserve = tm.memory.device_reserve?;
    Some((total.saturating_sub(used).saturating_sub(reserve), Some(reserve)))
}

/// Computes the VRAM/RAM fit badge, concise placement summary, and detailed tooltip.
pub fn compute_fit_badge(
    size: u64,
    fit: Option<&FileFit>,
    serving: bool,
    tm: Option<&TelemetrySnapshot>,
) -> FitBadge {
    if serving
        && let Some(m) = tm.map(|t| &t.memory)
        && let Some(budget) = m.ledger_budget.filter(|&b| b > 0)
        && m.ledger_used > 0
    {
        let used_s = gib_of(m.ledger_used);
        let budget_s = gib_of(budget);
        return FitBadge {
            level: FitLevel::Good,
            label: "Fits".to_owned(),
            summary: format!("{used_s} / {budget_s} GiB VRAM"),
            detail: format!("Loaded: {used_s} of {budget_s} GiB GPU memory budget."),
        };
    }

    if let Some(f) = fit {
        let disk_clause = if f.disk_bytes > 0 {
            format!(", {} GB read from disk", gb(f.disk_bytes))
        } else {
            String::new()
        };
        let where_detail = format!(
            "{} GB GPU ({} GiB room), {} GB host RAM ({} GiB room){disk_clause}.",
            gb(f.gpu_bytes),
            gib_of(f.gpu_room),
            gb(f.host_bytes),
            gib_of(f.host_room),
        );

        return match f.kind {
            FileFitKind::Gpu => {
                let mut sum = format!("{} GB GPU", gb(f.gpu_bytes));
                if f.host_bytes > 0 {
                    sum.push_str(&format!(" + {} GB RAM", gb(f.host_bytes)));
                }
                if f.disk_bytes > 0 {
                    sum.push_str(&format!(" + {} GB disk", gb(f.disk_bytes)));
                }
                FitBadge {
                    level: FitLevel::Good,
                    label: "Fits in VRAM".to_owned(),
                    summary: sum,
                    detail: format!(
                        "Weights: {where_detail} Context, drafter, and vision projector need additional room."
                    ),
                }
            }
            FileFitKind::Host => {
                let mut sum = format!(
                    "{} GB GPU + {} GB RAM",
                    gb(f.gpu_bytes),
                    gb(f.host_bytes)
                );
                if f.disk_bytes > 0 {
                    sum.push_str(&format!(" + {} GB disk", gb(f.disk_bytes)));
                }
                FitBadge {
                    level: FitLevel::Warning,
                    label: "Fits with RAM".to_owned(),
                    summary: sum,
                    detail: format!(
                        "Weights spill to host RAM: {where_detail} Context, drafter, and vision projector need additional room."
                    ),
                }
            }
            FileFitKind::TooBig => {
                let why = if f.past_pinned
                    && let Some(pinned) = f.pinned_room
                {
                    format!(
                        " Weights past the GPU exceed Windows page-locked RAM limit ({} GiB).",
                        gib_of(pinned)
                    )
                } else {
                    " Host memory cannot hold the weights that overflow the GPU.".to_owned()
                };
                FitBadge {
                    level: FitLevel::Danger,
                    label: "Too big".to_owned(),
                    summary: format!(
                        "{} GB GPU + {} GB RAM",
                        gb(f.gpu_bytes),
                        gb(f.host_bytes)
                    ),
                    detail: format!("Too big for this machine: {where_detail}{why}"),
                }
            }
            FileFitKind::Unknown => FitBadge {
                level: FitLevel::Unknown,
                label: "Fit unknown".to_owned(),
                summary: "Split part header unread".to_owned(),
                detail: "Not known: an unread split part may hold an off-GPU table.".to_owned(),
            },
        };
    }

    // Fallback when server did not send a per-file FileFit (e.g. `.flyx` tiers)
    let Some((budget, reserve)) = model_budget_bytes(tm) else {
        return FitBadge {
            level: FitLevel::Unknown,
            label: "Fit unknown".to_owned(),
            summary: String::new(),
            detail: "The server has not reported available GPU memory budget yet.".to_owned(),
        };
    };
    if size == 0 {
        return FitBadge {
            level: FitLevel::Unknown,
            label: "Fit unknown".to_owned(),
            summary: String::new(),
            detail: "File size is not known.".to_owned(),
        };
    }

    let reserve_clause = reserve
        .map(|r| format!(" (after {} GiB reserve)", gib_of(r)))
        .unwrap_or_default();
    if size <= budget {
        FitBadge {
            level: FitLevel::Good,
            label: "Fits in VRAM".to_owned(),
            summary: format!("{} GB / {} GiB VRAM", gb(size), gib_of(budget)),
            detail: format!(
                "File alone: {} GB against {} GiB GPU budget{reserve_clause}. Context and companions are sized on load.",
                gb(size),
                gib_of(budget),
            ),
        }
    } else {
        let ram_avail = tm.map(|t| t.system.ram_available).unwrap_or(0);
        if ram_avail > 0 && size <= budget.saturating_add(ram_avail) {
            FitBadge {
                level: FitLevel::Warning,
                label: "Fits with RAM".to_owned(),
                summary: format!(
                    "{} GB > {} GiB VRAM",
                    gb(size),
                    gib_of(budget)
                ),
                detail: format!(
                    "File ({} GB) exceeds GPU budget ({} GiB{reserve_clause}) and will offload part of its weights to host RAM ({} GiB available).",
                    gb(size),
                    gib_of(budget),
                    gib_of(ram_avail),
                ),
            }
        } else {
            FitBadge {
                level: FitLevel::Danger,
                label: "Too big".to_owned(),
                summary: format!("{} GB > {} GiB VRAM", gb(size), gib_of(budget)),
                detail: format!(
                    "File ({} GB) exceeds GPU memory budget ({} GiB{reserve_clause}).",
                    gb(size),
                    gib_of(budget),
                ),
            }
        }
    }
}

/// Builds a `POST /v1/load` request from `LoadFormState` and optional paired
/// drafter / vision projector companions.
pub fn build_load_want(
    model_spec: &str,
    form: &LoadFormState,
    loaded_want: Option<&LoadWant>,
    paired_drafter: Option<(&str, Option<&str>)>,
    paired_mmproj: Option<&str>,
) -> LoadWant {
    let has_loaded = loaded_want.is_some();
    let same_model = loaded_want.is_some_and(|lw| lw.model == model_spec);

    let ctx_raw = form.ctx.trim();
    let ctx = if ctx_raw.eq_ignore_ascii_case("max") {
        Some(CtxSetting::Max)
    } else if let Ok(n) = ctx_raw.parse::<u32>()
        && n > 0
    {
        Some(CtxSetting::Tokens(n))
    } else {
        has_loaded.then_some(CtxSetting::Tokens(0))
    };

    // "default" for a blank field, as the form shows it: null would keep the server's --auto
    let auto = Some(auto_level(Some(&form.auto)).to_owned());

    let kv = {
        let k = form.kv.trim();
        if matches!(k, "fp8" | "nvfp4" | "16") {
            Some(k.to_owned())
        } else {
            Some("auto".to_owned())
        }
    };

    let kv_ram = match form.kv_ram.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Some(AutoOrF64::Value(v)),
        _ => Some(AutoOrF64::Auto),
    };

    let blank_reserve_f64 = if has_loaded {
        Some(AutoOrF64::Auto)
    } else {
        None
    };
    let kv_gpu = match form.kv_gpu.trim().parse::<u32>() {
        Ok(v) => Some(AutoOrU32::Value(v)),
        Err(_) if has_loaded => Some(AutoOrU32::Auto),
        Err(_) => None,
    };
    let vram_reserve = match form.vram_reserve.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Some(AutoOrF64::Value(v)),
        _ => blank_reserve_f64,
    };
    let ram_reserve = match form.ram_reserve.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Some(AutoOrF64::Value(v)),
        _ => blank_reserve_f64,
    };

    let (speculative, drafter, drafters) = if let Some((d_spec, d_kind)) = paired_drafter {
        let kind = d_kind
            .map(str::trim)
            .filter(|k| is_file_drafter_kind(k))
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        (Some(true), Some(kind), vec![d_spec.to_owned()])
    } else if !form.spec {
        (Some(false), Some(String::new()), Vec::new())
    } else if !has_loaded || same_model {
        match form.draft_source {
            DraftSourceMode::Saved => (
                Some(true),
                Some(form.saved_drafter.clone().unwrap_or_default()),
                form.saved_drafters.clone(),
            ),
            DraftSourceMode::Custom if !form.drafter.trim().is_empty() => {
                let kind = form.drafter_kind.trim();
                let valid_kind = if is_file_drafter_kind(kind) {
                    kind.to_ascii_lowercase()
                } else {
                    String::new()
                };
                (
                    Some(true),
                    Some(valid_kind),
                    vec![form.drafter.trim().to_owned()],
                )
            }
            _ => {
                let kind = form.drafter_kind.trim();
                let valid_kind = if is_file_drafter_kind(kind) {
                    kind.to_ascii_lowercase()
                } else {
                    String::new()
                };
                (Some(true), Some(valid_kind), Vec::new())
            }
        }
    } else {
        // Cross-model isolation: do not carry an unrelated model's custom drafter.
        (Some(true), Some(String::new()), Vec::new())
    };

    let (vision, mmproj) = if let Some(mm) = paired_mmproj {
        (Some(true), Some(mm.to_owned()))
    } else if !form.vision {
        (Some(false), None)
    } else if (!has_loaded || same_model)
        && form.vision_source == VisionSourceMode::Custom
        && !form.mmproj.trim().is_empty()
    {
        (Some(true), Some(form.mmproj.trim().to_owned()))
    } else {
        (Some(true), None)
    };

    let vision_device = Some(match form.vision_device.trim() {
        "host" | "cpu" => "host".to_owned(),
        "gpu" => "gpu".to_owned(),
        "auto" => "auto".to_owned(),
        _ => "disk".to_owned(),
    });
    let vision_quant = Some(match form.vision_quant.trim() {
        "exact" | "bf16" => "exact".to_owned(),
        "nvfp4" | "fp4" => "nvfp4".to_owned(),
        _ => "q8".to_owned(),
    });
    let vision_max_tokens = form
        .vision_max_tokens
        .trim()
        .parse::<u32>()
        .ok()
        .filter(|&v| v >= 16)
        .or_else(|| has_loaded.then_some(0));

    let width = form.width.trim().parse::<u32>().ok().filter(|&v| v <= 64);
    let draft_trees = match form.draft_trees.trim() {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    };
    let draft_head = if form.draft_head.trim() == "full" {
        Some("full".to_owned())
    } else {
        has_loaded.then(|| "pick".to_owned())
    };
    let draft_weights = match form.draft_weights.trim() {
        "nvfp4" | "fp4" => Some("nvfp4".to_owned()),
        "q8" | "q8_0" => Some("q8".to_owned()),
        "exact" | "bf16" => Some("exact".to_owned()),
        _ => has_loaded.then(|| "auto".to_owned()),
    };

    let lora = {
        let l = form.lora.trim();
        if !l.is_empty() && (!has_loaded || same_model) {
            Some(l.to_owned())
        } else {
            None
        }
    };

    let name = if (!has_loaded || same_model) && !form.name.trim().is_empty() {
        Some(form.name.trim().to_owned())
    } else {
        None
    };

    LoadWant {
        model: model_spec.to_owned(),
        drafters,
        ctx,
        drafter,
        speculative,
        prefer: if same_model {
            form.prefer.clone()
        } else {
            None
        },
        auto,
        kv,
        kv_ram,
        kv_gpu,
        vram_reserve,
        ram_reserve,
        width,
        draft_trees,
        lookup: Some(form.lookup),
        draft_head,
        draft_weights,
        mmproj,
        lora,
        shards: if same_model {
            form.shards.clone()
        } else {
            Vec::new()
        },
        vision,
        vision_device,
        vision_quant,
        vision_max_tokens,
        name,
    }
}

fn active_hub_endpoint(state: &AppState) -> String {
    state
        .model
        .hub_config
        .as_ref()
        .map(|c| c.endpoint.as_str())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| DEFAULT_HF_ORIGIN.to_owned())
}

fn active_model_spec(state: &AppState) -> Option<String> {
    state
        .telemetry
        .as_ref()
        .and_then(|tm| {
            tm.load
                .loaded
                .as_ref()
                .map(|w| w.model.as_str())
                .or(tm.model.id.as_deref())
        })
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| state.model.selected_repo.clone())
}

fn current_timestamp_s(state: &AppState) -> f64 {
    state
        .telemetry
        .as_ref()
        .map(|tm| tm.sampled_at)
        .filter(|&t| t.is_finite() && t > 0.0)
        .unwrap_or_else(now_unix_s)
}

fn same_path_loose(a: &str, b: &str) -> bool {
    let na = a.replace('\\', "/").trim_end_matches('/').to_owned();
    let nb = b.replace('\\', "/").trim_end_matches('/').to_owned();
    if cfg!(windows) {
        na.eq_ignore_ascii_case(&nb)
    } else {
        na == nb
    }
}

fn is_hub_file_serving(
    tm: Option<&TelemetrySnapshot>,
    hub_name: &str,
    disk: Option<&str>,
    cached: bool,
) -> bool {
    let Some(tm) = tm else {
        return false;
    };
    if !tm.model.loaded {
        return false;
    }
    if let (Some(d), Some(lf)) = (disk, tm.load.loaded_file.as_deref()) {
        return same_path_loose(d, lf);
    }
    cached
        && tm
            .load
            .loaded
            .as_ref()
            .is_some_and(|lw| lw.model == hub_name)
}

fn resolve_paired_drafter_kind<'a>(rf: &'a HubRepoFiles, spec: &str) -> Option<&'a str> {
    if let Some(kd) = rf.known_drafters.iter().find(|k| k.repo == spec)
        && !kd.kind.is_empty()
    {
        return Some(kd.kind.as_str());
    }
    if let Some(c) = rf.companions.iter().find(|c| c.name == spec)
        && !c.drafter_kind.is_empty()
    {
        return Some(c.drafter_kind.as_str());
    }
    None
}

fn match_repo_quant(files: &HubRepoFiles, want_quant: &str) -> Option<String> {
    let wq = want_quant.trim().to_ascii_lowercase();
    if wq.is_empty() {
        return None;
    }
    // Check exact selector or filename first, then quant label.
    for g in files.ggufs.iter().filter(|g| !g.split || g.complete) {
        let sel = format_quant_label("", &g.name).to_ascii_lowercase();
        if sel == wq || g.quant.to_ascii_lowercase() == wq {
            return Some(g.name.clone());
        }
    }
    for f in &files.flyx {
        let sel = format_quant_label("", &f.name).to_ascii_lowercase();
        if sel == wq
            || f.file.to_ascii_lowercase() == wq
            || f.quant
                .as_deref()
                .is_some_and(|q| q.to_ascii_lowercase() == wq)
        {
            return Some(f.name.clone());
        }
    }
    None
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::{DeviceStats, MemoryInfo, SystemInfo};
    use crate::api::{HubCompanionFile, HubFlyxTier, HubGgufFile, KnownDrafter};

    #[test]
    fn parses_hub_repo_specs_and_urls() {
        assert_eq!(
            parse_hub_spec("Qwen/Qwen3-8B-GGUF", None),
            Some(ParsedHubSpec {
                repo: "Qwen/Qwen3-8B-GGUF".into(),
                quant: None,
                revision: None,
            })
        );
        assert_eq!(
            parse_hub_spec("https://huggingface.co/Qwen/Qwen3-8B-GGUF:Q4_K_M@main", None),
            Some(ParsedHubSpec {
                repo: "Qwen/Qwen3-8B-GGUF".into(),
                quant: Some("Q4_K_M".into()),
                revision: Some("main".into()),
            })
        );
        let pinned = parse_hub_spec("hf-mirror.com/org/model:Q8_0@rev123", None).unwrap();
        assert_eq!(pinned.repo, "org/model");
        assert_eq!(pinned.quant.as_deref(), Some("Q8_0"));
        assert_eq!(pinned.revision.as_deref(), Some("rev123"));
        assert_eq!(pinned.repo_spec(), "org/model@rev123");

        let main_spec = parse_hub_spec("org/model@main", None).unwrap();
        assert_eq!(main_spec.repo_spec(), "org/model");

        // Custom mirror prefix
        let mirror = parse_hub_spec(
            "https://mirror.internal.local/org/custom-model",
            Some("https://mirror.internal.local/"),
        )
        .unwrap();
        assert_eq!(mirror.repo, "org/custom-model");

        // Browser tree / blob URLs
        let blob = parse_hub_spec(
            "https://huggingface.co/org/model/blob/v2/model-q4.gguf",
            None,
        )
        .unwrap();
        assert_eq!(blob.repo, "org/model");
        assert_eq!(blob.quant.as_deref(), Some("model-q4.gguf"));
        assert_eq!(blob.revision.as_deref(), Some("v2"));

        // Rejects bare relative model file paths and plain search queries
        assert_eq!(parse_hub_spec("models/qwen.gguf", None), None);
        assert_eq!(parse_hub_spec("models/tier.flyx", None), None);
        assert_eq!(parse_hub_spec("qwen3 8b", None), None);
        assert_eq!(parse_hub_spec("just-a-word", None), None);
    }

    #[test]
    fn normalizes_hub_origins_and_hosts() {
        assert_eq!(safe_hub_origin(None), "https://huggingface.co");
        assert_eq!(
            safe_hub_origin(Some("https://hf-mirror.com///")),
            "https://hf-mirror.com"
        );
        assert_eq!(
            safe_hub_origin(Some("javascript:alert(1)")),
            "https://huggingface.co"
        );
        assert_eq!(host_of("https://hf-mirror.com/api"), "hf-mirror.com");
        assert_eq!(host_of(""), "huggingface.co");
    }

    #[test]
    fn handles_non_ascii_utf8_queries_and_endpoints_without_panicking() {
        for sample in ["千问大模型", "a千问", "modèles_français", "日本語モデル"] {
            assert_eq!(safe_hub_origin(Some(sample)), DEFAULT_HF_ORIGIN);
            assert_eq!(host_of(sample), sample);
            assert_eq!(strip_hub_prefix(sample, None), sample);
            assert_eq!(strip_hub_prefix(sample, Some(sample)), sample);
            assert_eq!(
                strip_hub_prefix(sample, Some("https://hf-mirror.com")),
                sample
            );
            assert_eq!(parse_hub_spec(sample, None), None);
            assert_eq!(parse_hub_spec(sample, Some("https://hf-mirror.com")), None);
        }

        // Exact prefix without trailing path must not strip to empty
        assert_eq!(
            strip_hub_prefix("https://huggingface.co/", None),
            "https://huggingface.co/"
        );
        assert_eq!(
            strip_hub_prefix("HTTPS://HUGGINGFACE.CO/Qwen/Qwen3-8B", None),
            "Qwen/Qwen3-8B"
        );
        assert_eq!(safe_hub_origin(Some("https://")), DEFAULT_HF_ORIGIN);
        assert_eq!(safe_hub_origin(Some("http://")), DEFAULT_HF_ORIGIN);
    }

    #[test]
    fn formats_quant_fit_badges_for_gpu_host_too_big_and_fallback() {
        let gpu_fit = FileFit {
            kind: FileFitKind::Gpu,
            gpu_bytes: 5_400_000_000,
            host_bytes: 0,
            disk_bytes: 0,
            gpu_room: 20 * 1_073_741_824,
            host_room: 32 * 1_073_741_824,
            pinned_room: None,
            past_pinned: false,
        };
        let badge = compute_fit_badge(5_400_000_000, Some(&gpu_fit), false, None);
        assert_eq!(badge.level, FitLevel::Good);
        assert_eq!(badge.label, "Fits in VRAM");
        assert!(badge.summary.contains("5.4 GB GPU"));

        let host_fit = FileFit {
            kind: FileFitKind::Host,
            gpu_bytes: 18_000_000_000,
            host_bytes: 8_500_000_000,
            disk_bytes: 1_200_000_000,
            gpu_room: 20 * 1_073_741_824,
            host_room: 32 * 1_073_741_824,
            pinned_room: None,
            past_pinned: false,
        };
        let badge = compute_fit_badge(27_700_000_000, Some(&host_fit), false, None);
        assert_eq!(badge.level, FitLevel::Warning);
        assert_eq!(badge.label, "Fits with RAM");
        assert!(badge.summary.contains("18.0 GB GPU + 8.5 GB RAM + 1.2 GB disk"));

        let pinned_too_big = FileFit {
            kind: FileFitKind::TooBig,
            gpu_bytes: 20_000_000_000,
            host_bytes: 25_000_000_000,
            disk_bytes: 0,
            gpu_room: 20 * 1_073_741_824,
            host_room: 32 * 1_073_741_824,
            pinned_room: Some(16 * 1_073_741_824),
            past_pinned: true,
        };
        let badge = compute_fit_badge(45_000_000_000, Some(&pinned_too_big), false, None);
        assert_eq!(badge.level, FitLevel::Danger);
        assert_eq!(badge.label, "Too big");
        assert!(badge.detail.contains("page-locked"));

        // Fallback `.flyx` tier budget check
        let tm = TelemetrySnapshot {
            memory: MemoryInfo {
                ledger_budget: Some(16 * 1_073_741_824),
                device_reserve: Some(1_073_741_824),
                ..Default::default()
            },
            device: Some(DeviceStats {
                mem_total: Some(24 * 1_073_741_824),
                mem_used: Some(4 * 1_073_741_824),
                ..Default::default()
            }),
            system: SystemInfo {
                ram_available: 24 * 1_073_741_824,
                ..Default::default()
            },
            ..Default::default()
        };
        let small_tier = compute_fit_badge(10_000_000_000, None, false, Some(&tm));
        assert_eq!(small_tier.level, FitLevel::Good);
        let medium_tier = compute_fit_badge(24_000_000_000, None, false, Some(&tm));
        assert_eq!(medium_tier.level, FitLevel::Warning);
        let huge_tier = compute_fit_badge(80_000_000_000, None, false, Some(&tm));
        assert_eq!(huge_tier.level, FitLevel::Danger);
    }

    #[test]
    fn formats_quant_labels_drafter_labels_and_lora_alpha() {
        assert_eq!(format_quant_label("Q4_K_M", "org/repo:Q4_K_M"), "Q4_K_M");
        assert_eq!(format_quant_label("", "org/repo:tier-nvfp4.flyx@rev1"), "tier-nvfp4.flyx");
        assert_eq!(drafter_label("dflash2"), "DFlash2");
        assert_eq!(drafter_label("eagle4"), "EAGLE-4");
        assert_eq!(drafter_label("mtp"), "MTP");
        assert_eq!(format_lora_alpha(Some(16), Some(2.0)).as_deref(), Some("alpha 32"));
        assert_eq!(format_lora_alpha(Some(8), Some(1.5)).as_deref(), Some("alpha 12"));
        assert_eq!(format_lora_alpha(None, Some(2.0)).as_deref(), Some("scale 2.00"));
        assert_eq!(format_lora_alpha(Some(16), None), None);
    }

    #[test]
    fn builds_load_want_with_paired_drafter_and_cross_model_isolation() {
        let form = LoadFormState {
            ctx: "max".into(),
            kv: "fp8".into(),
            drafter: "old/drafter".into(),
            draft_source: DraftSourceMode::Custom,
            lora: "old/lora".into(),
            name: "old-alias".into(),
            ..Default::default()
        };
        let current = LoadWant {
            model: "old/model:Q4_K_M".into(),
            ..Default::default()
        };

        // Switching to a new model clears old model's custom name/lora/drafter,
        // while honoring explicitly paired drafter + mmproj companions.
        let want = build_load_want(
            "Qwen/Qwen3-8B:Q4_K_M",
            &form,
            Some(&current),
            Some(("Qwen/Qwen3-8B-DFlash2", Some("dflash2"))),
            Some("Qwen/Qwen3-8B:mmproj-f16.gguf"),
        );
        assert_eq!(want.model, "Qwen/Qwen3-8B:Q4_K_M");
        assert_eq!(want.ctx, Some(CtxSetting::Max));
        assert_eq!(want.auto.as_deref(), Some("default"));
        assert_eq!(want.kv.as_deref(), Some("fp8"));
        assert_eq!(want.drafter.as_deref(), Some("dflash2"));
        assert_eq!(want.drafters, vec!["Qwen/Qwen3-8B-DFlash2".to_owned()]);
        assert_eq!(want.mmproj.as_deref(), Some("Qwen/Qwen3-8B:mmproj-f16.gguf"));
        assert_eq!(want.lora, None);
        assert_eq!(want.name, None);
    }

    #[test]
    fn build_load_want_validates_width_drafter_kind_and_disabled_spec() {
        // Width 0..=64 accepted, >64 rejected
        let mut form = LoadFormState {
            width: "0".into(),
            ..Default::default()
        };
        assert_eq!(
            build_load_want("Qwen/Qwen3-8B:Q4_K_M", &form, None, None, None).width,
            Some(0)
        );
        form.width = "64".into();
        assert_eq!(
            build_load_want("Qwen/Qwen3-8B:Q4_K_M", &form, None, None, None).width,
            Some(64)
        );
        form.width = "65".into();
        assert_eq!(
            build_load_want("Qwen/Qwen3-8B:Q4_K_M", &form, None, None, None).width,
            None
        );

        // Invalid drafter_kind is stripped; valid file drafter kind is preserved
        let custom_invalid = LoadFormState {
            spec: true,
            draft_source: DraftSourceMode::Custom,
            drafter: "org/my-drafter".into(),
            drafter_kind: "bogus".into(),
            ..Default::default()
        };
        let want_invalid =
            build_load_want("Qwen/Qwen3-8B:Q4_K_M", &custom_invalid, None, None, None);
        assert_eq!(want_invalid.drafter.as_deref(), Some(""));
        assert_eq!(want_invalid.drafters, vec!["org/my-drafter".to_owned()]);

        let custom_valid = LoadFormState {
            drafter_kind: "DFlash2".into(),
            ..custom_invalid
        };
        let want_valid =
            build_load_want("Qwen/Qwen3-8B:Q4_K_M", &custom_valid, None, None, None);
        assert_eq!(want_valid.drafter.as_deref(), Some("dflash2"));

        // Disabled speculation does not forward saved_drafters
        let disabled_spec = LoadFormState {
            spec: false,
            draft_source: DraftSourceMode::Saved,
            saved_drafter: Some("dflash2".into()),
            saved_drafters: vec!["org/saved-drafter".into()],
            ..Default::default()
        };
        let want_off =
            build_load_want("Qwen/Qwen3-8B:Q4_K_M", &disabled_spec, None, None, None);
        assert_eq!(want_off.speculative, Some(false));
        assert_eq!(want_off.drafter.as_deref(), Some(""));
        assert!(want_off.drafters.is_empty());
    }

    #[test]
    fn matches_repo_quant_and_resolves_paired_drafter_kind() {
        let rf = HubRepoFiles {
            repo: "Qwen/Qwen3-8B".into(),
            ggufs: vec![
                HubGgufFile {
                    name: "Qwen/Qwen3-8B:Q4_K_M".into(),
                    quant: "Q4_K_M".into(),
                    size: 5_000_000_000,
                    split: false,
                    parts: 1,
                    complete: true,
                    ..Default::default()
                },
                HubGgufFile {
                    name: "Qwen/Qwen3-8B:BF16".into(),
                    quant: "BF16".into(),
                    size: 16_000_000_000,
                    split: true,
                    parts: 4,
                    complete: false,
                    ..Default::default()
                },
            ],
            flyx: vec![HubFlyxTier {
                name: "Qwen/Qwen3-8B:qwen3-8b-nvfp4.flyx".into(),
                quant: Some("NVFP4".into()),
                file: "qwen3-8b-nvfp4.flyx".into(),
                size: 4_800_000_000,
                cached: false,
                disk: None,
            }],
            known_drafters: vec![KnownDrafter {
                repo: "Qwen/Qwen3-8B-DFlash2".into(),
                kind: "dflash2".into(),
                base: "Qwen/Qwen3-8B".into(),
                exact: true,
                relation: None,
                size: Some(600_000_000),
                tok_s: Some(184.5),
            }],
            companions: vec![HubCompanionFile {
                name: "Qwen/Qwen3-8B:mtp.gguf".into(),
                file: "mtp.gguf".into(),
                kind: "mtp".into(),
                drafter_kind: "mtp".into(),
                ..Default::default()
            }],
            ..Default::default()
        };

        assert_eq!(
            match_repo_quant(&rf, "q4_k_m").as_deref(),
            Some("Qwen/Qwen3-8B:Q4_K_M")
        );
        // Incomplete split GGUF is not auto-matched
        assert_eq!(match_repo_quant(&rf, "bf16"), None);
        // .flyx tiers match by quant or filename
        assert_eq!(
            match_repo_quant(&rf, "nvfp4").as_deref(),
            Some("Qwen/Qwen3-8B:qwen3-8b-nvfp4.flyx")
        );
        assert_eq!(
            match_repo_quant(&rf, "qwen3-8b-nvfp4.flyx").as_deref(),
            Some("Qwen/Qwen3-8B:qwen3-8b-nvfp4.flyx")
        );

        assert_eq!(
            resolve_paired_drafter_kind(&rf, "Qwen/Qwen3-8B-DFlash2"),
            Some("dflash2")
        );
        assert_eq!(
            resolve_paired_drafter_kind(&rf, "Qwen/Qwen3-8B:mtp.gguf"),
            Some("mtp")
        );
        assert_eq!(resolve_paired_drafter_kind(&rf, "unknown/drafter"), None);
    }
}
