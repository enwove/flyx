// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Model library — Hugging Face Hub browser, `.flyx` tiers & GGUF quantization
//! inspector, companion drafter pairing, download progress banner, mirror
//! configuration, and HF LoRA adapter browser.

use crate::api::types::{
    AutoOrF64, AutoOrU32, CtxSetting, FileFit, FileFitKind, HubCompanionFile, HubFlyxTier,
    HubGgufFile, HubLoraAdapter, HubLoraRepoItem, HubRepoFiles, HubSearchItem, KnownDrafter,
    LoadStateKind, LoadWant, TelemetrySnapshot,
};
use crate::api::worker::{RequestSeq, WorkerCommand};
use crate::components::markdown_view::open_external_url;
use crate::format::{
    ago_iso, base_name, compact_count, fetch_eta_secs, fmt_u64, gb, gb_bytes, gib_of, now_unix_s,
    rate_bytes_s, secs,
};
use crate::i18n::{Lang, t, t_err};
use crate::pages::model::auto_level;
use crate::state::{
    AppState, ConfirmAction, DraftSourceMode, LoadFormState, ModelSettingsTab, ModelView,
    VisionSourceMode,
};
use crate::theme::FlyxPalette;
use cpui::{IconName, Tone, Ui};
use std::cell::RefCell;

const DEFAULT_HF_ORIGIN: &str = "https://huggingface.co";
const HF_MIRROR_PRESET: &str = "https://hf-mirror.com";
const SEARCH_PAGE_LIMIT: u32 = 20;

const HUB_SORTS: &[(&str, &str)] = &[
    ("trending", "Trending"),
    ("downloads", "Most downloaded"),
    ("likes", "Most liked"),
    ("updated", "Last modified"),
    ("created", "Newest"),
];

const FILE_DRAFTER_KINDS: &[&str] = &["mtp", "dflash2", "dflash", "dspark", "dspine", "eagle4"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum HubBrowserMode {
    #[default]
    Models,
    Loras,
}

#[derive(Debug, Default)]
struct HubUiLocal {
    mode: HubBrowserMode,
    server_url_seen: String,
    hub_config_requested: bool,
    last_endpoint_seen: Option<String>,
    initial_search_sent: bool,
    last_search_seq_applied: RequestSeq,
    appending_search: bool,
    accumulated_models: Vec<HubSearchItem>,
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

/// Main entry point for the Hugging Face Hub browser and inspector.
pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    sync_hub_local_state(state);

    // Fetch Hub endpoint configuration once per connection.
    let should_fetch_cfg = HUB_UI.with(|cell| {
        let mut local = cell.borrow_mut();
        if !local.hub_config_requested && state.model.hub_config.is_none() && !state.offline {
            local.hub_config_requested = true;
            true
        } else {
            false
        }
    });
    if should_fetch_cfg {
        state.send_cmd(WorkerCommand::GetHubConfig);
    }

    let mut mode = HUB_UI.with(|cell| cell.borrow().mode);

    ui.column().w_fill().gap(12).children(|ui| {
        // 1. Live download / model load progress banner (when fetching or loading)
        render_active_fetch_banner(ui, state, palette);

        // 2. HF Mirror & Endpoint status bar + inline collapsible editor
        render_hub_endpoint_bar(ui, state, palette);

        // 3. Mode switcher header (Models & Drafters vs LoRA Adapters)
        ui.row()
            .w_fill()
            .justify_between()
            .items_center()
            .gap(10)
            .children(|ui| {
                ui.segmented(&mut mode).small().children(|g| {
                    g.item(HubBrowserMode::Models, t(lang, "Models & Drafters"))
                        .icon(IconName::Layers);
                    g.item(HubBrowserMode::Loras, t(lang, "LoRA Adapters"))
                        .icon(IconName::Sparkle);
                });

                if !state.model.form.lora.trim().is_empty() && mode == HubBrowserMode::Models {
                    let attached = state.model.form.lora.trim().to_owned();
                    ui.row().gap(6).items_center().children(|ui| {
                        ui.badge(format!("LoRA: {}", base_name(&attached, cfg!(windows))))
                            .primary()
                            .tooltip(format!("Attached LoRA adapter: {attached}"));
                    });
                }
            });

        HUB_UI.with(|cell| {
            cell.borrow_mut().mode = mode;
        });

        match mode {
            HubBrowserMode::Models => {
                if state.model.selected_repo.is_some() {
                    render_repo_inspector(ui, state, palette);
                } else {
                    ensure_initial_hub_browse(state);
                    render_hub_search_browser(ui, state, palette);
                }
            }
            HubBrowserMode::Loras => {
                render_lora_hub(ui, state);
            }
        }
    });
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
// Active Download / Loading Banner
// ============================================================================

fn render_active_fetch_banner(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    let Some(tm) = state.telemetry.as_ref() else {
        return;
    };
    let load = &tm.load;
    if !load.state.is_busy() {
        return;
    }

    let lang = state.lang;
    let is_fetching = load.state == LoadStateKind::Fetching;
    let target = load
        .target
        .as_deref()
        .filter(|s| !s.is_empty())
        .or(load.model.as_deref())
        .unwrap_or("Model");
    let serving_meanwhile = tm
        .model
        .id
        .as_deref()
        .filter(|s| !s.is_empty() && tm.model.loaded);
    let mut cancel_fetch = false;

    ui.column()
        .w_fill()
        .p(14)
        .gap(8)
        .bg(palette.hint_warn_bg())
        .border(1, palette.warn_line)
        .rounded(8)
        .children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .gap(10)
                .children(|ui| {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.spinner().size(15);
                        ui.badge(if is_fetching {
                            t(lang, "Downloading")
                        } else {
                            t(lang, "Loading")
                        })
                        .warning();
                        ui.text(target).font_semibold().truncate();
                    });

                    if is_fetching
                        && ui
                            .button(t(lang, "Cancel"))
                            .danger()
                            .small()
                            .icon(IconName::Stop)
                            .clicked()
                    {
                        cancel_fetch = true;
                    }
                });

            if is_fetching {
                if let Some(ref p) = load.progress
                    && p.total > 0
                {
                    let frac = (p.done as f64 / p.total as f64).clamp(0.0, 1.0);
                    let pct = (frac * 100.0).round() as u32;
                    ui.progress(frac).w_fill();

                    let (speed_val, speed_unit) = rate_bytes_s(Some(p.bytes_per_s));
                    let eta_txt = fetch_eta_secs(p)
                        .map(|e| format!("{} left", secs(Some(e))))
                        .unwrap_or_default();

                    ui.row()
                        .w_fill()
                        .justify_between()
                        .items_center()
                        .gap(10)
                        .children(|ui| {
                            ui.row().gap(8).items_center().children(|ui| {
                                if !p.file.is_empty() {
                                    ui.text(&p.file).text_sm().mono().truncate();
                                }
                                if p.checking {
                                    ui.badge(t(lang, "Checking SHA-256")).warning();
                                }
                            });

                            let mut stats = vec![
                                format!("{pct}%"),
                                format!("{} / {} GB", gb(p.done), gb(p.total)),
                            ];
                            if p.bytes_per_s.is_finite() && p.bytes_per_s > 0.0 && !p.checking {
                                stats.push(format!("{speed_val} {speed_unit}"));
                            }
                            if !eta_txt.is_empty() {
                                stats.push(eta_txt);
                            }
                            ui.text(stats.join("  ·  "))
                                .text_sm()
                                .mono()
                                .tabular_nums(true)
                                .muted();
                        });
                } else {
                    ui.progress(None::<f64>).w_fill();
                    ui.text(t(lang, "Asking Hugging Face which files are needed…"))
                        .text_sm()
                        .muted();
                }

                if let Some(served) = serving_meanwhile {
                    ui.text(format!(
                        "{served} {}",
                        t(lang, "keeps serving requests while files download.")
                    ))
                    .text_sm()
                    .muted();
                }
            } else {
                ui.progress(None::<f64>).w_fill();
                let elapsed = load
                    .elapsed_s
                    .map(|s| format!(" · {}", secs(Some(s))))
                    .unwrap_or_default();
                ui.text(format!(
                    "{}{elapsed}",
                    t(lang, "Loading weights onto device")
                ))
                .text_sm()
                .muted();
            }
        });

    if cancel_fetch {
        state.send_cmd(WorkerCommand::CancelFetch);
    }
}

// ============================================================================
// HF Mirror & Endpoint Bar
// ============================================================================

fn render_hub_endpoint_bar(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    let lang = state.lang;
    let cfg = state.model.hub_config.clone();
    let active_ep = active_hub_endpoint(state);
    let host = host_of(&active_ep).to_owned();
    let is_offline = state.offline || cfg.as_ref().is_some_and(|c| c.offline);
    let is_custom = cfg
        .as_ref()
        .is_some_and(|c| !c.default_endpoint.is_empty() && c.endpoint != c.default_endpoint);

    let mut toggle_editor = false;
    let mut save_endpoint: Option<String> = None;
    let mut reset_endpoint = false;
    let mut preset_url: Option<String> = None;

    ui.column()
        .w_fill()
        .px(12)
        .py(8)
        .gap(8)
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
                        ui.icon(if is_offline {
                            IconName::WifiOff
                        } else {
                            IconName::Globe
                        })
                        .size(15)
                        .text_color(if is_offline {
                            palette.warn
                        } else {
                            palette.accent
                        });

                        ui.text(t(lang, "Hugging Face Hub")).text_sm().font_medium();
                        ui.text(&host).text_sm().mono().muted();

                        if is_custom {
                            ui.badge(t(lang, "Mirror")).primary();
                        }
                        if let Some(ref c) = cfg
                            && c.source == "HF_ENDPOINT"
                        {
                            ui.badge("HF_ENDPOINT");
                        }
                        if is_offline {
                            ui.badge(t(lang, "Offline"))
                                .warning()
                                .icon(IconName::WifiOff);
                        }
                    });

                    ui.row().gap(6).items_center().children(|ui| {
                        let label = if state.model.hub_endpoint_open {
                            t(lang, "Close mirror settings")
                        } else {
                            t(lang, "Mirror / Endpoint")
                        };
                        if ui
                            .button(label)
                            .ghost()
                            .small()
                            .icon(if state.model.hub_endpoint_open {
                                IconName::ChevronUp
                            } else {
                                IconName::Wrench
                            })
                            .clicked()
                        {
                            toggle_editor = true;
                        }
                    });
                });

            if state.model.hub_endpoint_open {
                ui.separator();
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    let inp = ui
                        .text_input(&mut state.model.hub_endpoint_draft)
                        .placeholder(DEFAULT_HF_ORIGIN)
                        .small()
                        .w_fill()
                        .response();
                    if inp.submitted() {
                        save_endpoint = Some(state.model.hub_endpoint_draft.trim().to_owned());
                    }
                    if ui
                        .button(t(lang, "Save"))
                        .primary()
                        .small()
                        .icon(IconName::Check)
                        .clicked()
                    {
                        save_endpoint = Some(state.model.hub_endpoint_draft.trim().to_owned());
                    }
                    if ui
                        .button(t(lang, "Reset to default"))
                        .outline()
                        .small()
                        .clicked()
                    {
                        reset_endpoint = true;
                    }
                });

                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .gap(8)
                    .children(|ui| {
                        ui.row().gap(6).items_center().children(|ui| {
                            ui.text(t(lang, "Presets:")).text_sm().muted();
                            if ui.button("huggingface.co").ghost().small().clicked() {
                                preset_url = Some(DEFAULT_HF_ORIGIN.to_owned());
                            }
                            if ui.button("hf-mirror.com").ghost().small().clicked() {
                                preset_url = Some(HF_MIRROR_PRESET.to_owned());
                            }
                        });

                        if let Some(ref c) = cfg {
                            let src_note = match c.source.as_str() {
                                "HF_ENDPOINT" => "Active via HF_ENDPOINT environment variable",
                                "setting" => "Saved in serve.json",
                                _ => "Using default endpoint",
                            };
                            ui.text(t(lang, src_note)).text_sm().muted();
                        }
                    });

                if let Some(ref err) = state.model.hub_endpoint_error {
                    ui.text(t_err(lang, err))
                        .text_sm()
                        .text_color(palette.bad)
                        .w_fill();
                }
            }
        });

    if toggle_editor {
        state.model.hub_endpoint_open = !state.model.hub_endpoint_open;
        if state.model.hub_endpoint_open && state.model.hub_endpoint_draft.is_empty() {
            state.model.hub_endpoint_draft = active_ep;
        }
        state.model.hub_endpoint_error = None;
    }
    if let Some(url) = preset_url {
        state.model.hub_endpoint_draft = url;
    }
    if let Some(endpoint) = save_endpoint {
        state.model.hub_endpoint_error = None;
        state.send_cmd(WorkerCommand::SetHubEndpoint { endpoint });
    }
    if reset_endpoint {
        state.model.hub_endpoint_error = None;
        state.send_cmd(WorkerCommand::SetHubEndpoint {
            endpoint: String::new(),
        });
    }
}

// ============================================================================
// Search & Filter Controls + Results List + Pagination
// ============================================================================

fn render_hub_search_browser(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    let lang = state.lang;
    let endpoint = active_hub_endpoint(state);
    let now_s = current_timestamp_s(state);

    let direct_spec = parse_hub_spec(&state.model.hub_query, Some(&endpoint));
    let sort_options: Vec<(String, String)> = HUB_SORTS
        .iter()
        .map(|(k, lbl)| ((*k).to_owned(), t(lang, lbl).into_owned()))
        .collect();
    if !HUB_SORTS.iter().any(|(k, _)| *k == state.model.hub_sort) {
        state.model.hub_sort = "trending".to_owned();
    }

    let prev_sort = state.model.hub_sort.clone();
    let architectures: Vec<String> = state
        .model
        .hub_results
        .as_ref()
        .map(|r| r.architectures.clone())
        .unwrap_or_default();
    let show_arch_filter = state.model.hub_query.trim().is_empty() && architectures.len() > 1;
    let has_next_cursor = state
        .model
        .hub_results
        .as_ref()
        .and_then(|r| r.next_cursor.as_deref())
        .is_some_and(|c| !c.is_empty());

    let mut submit_search = false;
    let mut open_direct: Option<ParsedHubSpec> = None;
    let mut select_arch: Option<String> = None;
    let mut open_repo_id: Option<String> = None;
    let mut load_more = false;
    let mut open_mirror = false;

    ui.column().w_fill().gap(12).children(|ui| {
        // Search + Sort + Architecture controls card
        ui.column()
            .w_fill()
            .p(14)
            .gap(10)
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .children(|ui| {
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    let inp = ui
                        .text_input(&mut state.model.hub_query)
                        .placeholder(t(
                            lang,
                            "Search models & drafters, or paste org/repo[:quant][@rev]…",
                        ))
                        .icon(IconName::Search)
                        .clearable()
                        .w_fill()
                        .response();
                    if inp.submitted() {
                        if let Some(spec) = direct_spec.clone() {
                            open_direct = Some(spec);
                        } else {
                            submit_search = true;
                        }
                    } else if inp.changed()
                        && state.model.hub_query.is_empty()
                        && state
                            .model
                            .hub_results
                            .as_ref()
                            .is_some_and(|r| !r.query.is_empty())
                    {
                        submit_search = true;
                    }

                    if let Some(ref spec) = direct_spec
                        && ui
                            .button(format!("Open {}", spec.repo))
                            .primary()
                            .icon(IconName::ArrowRight)
                            .tooltip(t(lang, "Inspect this repository's files directly"))
                            .clicked()
                    {
                        open_direct = Some(spec.clone());
                    }

                    let search_btn = if direct_spec.is_some() {
                        ui.button(t(lang, "Search")).outline()
                    } else {
                        ui.button(t(lang, "Search")).primary()
                    };
                    if search_btn
                        .icon(IconName::Search)
                        .loading(state.model.hub_searching)
                        .clicked()
                    {
                        submit_search = true;
                    }

                    ui.select(&mut state.model.hub_sort, &sort_options)
                        .w(168);
                });

                if show_arch_filter {
                    ui.flow().w_fill().gap(6).items_center().children(|ui| {
                        ui.icon(IconName::Filter)
                            .size(13)
                            .text_color(palette.muted);
                        let all_active = state.model.hub_arch.is_empty();
                        let all_btn = if all_active {
                            ui.button(t(lang, "All")).primary().small()
                        } else {
                            ui.button(t(lang, "All")).outline().small()
                        };
                        if all_btn.clicked() && !all_active {
                            select_arch = Some(String::new());
                        }
                        for arch in &architectures {
                            let active = state.model.hub_arch == *arch;
                            let btn = if active {
                                ui.button(arch).primary().small()
                            } else {
                                ui.button(arch).outline().small()
                            };
                            if btn.clicked() && !active {
                                select_arch = Some(arch.clone());
                            }
                        }
                    });
                }
            });

        // Search error banner
        if let Some(ref err) = state.model.hub_search_error {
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
                        .button(t(lang, "Use a mirror"))
                        .outline()
                        .small()
                        .icon(IconName::Globe)
                        .clicked()
                    {
                        open_mirror = true;
                    }
                    if ui
                        .button(t(lang, "Retry"))
                        .outline()
                        .small()
                        .icon(IconName::Refresh)
                        .clicked()
                    {
                        submit_search = true;
                    }
                });
        }

        // Results list
        let items: Vec<HubSearchItem> =
            HUB_UI.with(|cell| cell.borrow().accumulated_models.clone());

        if state.model.hub_searching && items.is_empty() {
            ui.row()
                .w_fill()
                .p(24)
                .gap(10)
                .bg(palette.surface)
                .border(1, palette.border)
                .rounded(8)
                .items_center()
                .children(|ui| {
                    ui.spinner().size(16);
                    ui.text(t(lang, "Asking Hugging Face…")).muted();
                });
        } else if items.is_empty() && state.model.hub_search_error.is_none() {
            ui.column()
                .w_fill()
                .p(24)
                .bg(palette.surface)
                .border(1, palette.border)
                .rounded(8)
                .children(|ui| {
                    ui.empty(t(lang, "No repositories match"))
                        .icon(IconName::Search)
                        .description(t(
                            lang,
                            "Try a different query, switch architecture filter, or paste an org/repo ID directly.",
                        ));
                });
        } else {
            ui.column().w_fill().gap(8).children(|ui| {
                for item in &items {
                    render_search_result_card(
                        ui,
                        palette,
                        lang,
                        item,
                        now_s,
                        &mut open_repo_id,
                    );
                }

                // Footer count & Load more pagination
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .pt(4)
                    .children(|ui| {
                        ui.text(format!(
                            "Showing {} {}",
                            items.len(),
                            if items.len() == 1 {
                                "repository"
                            } else {
                                "repositories"
                            }
                        ))
                        .text_sm()
                        .muted();

                        if has_next_cursor
                            && ui
                                .button(t(lang, "Load more"))
                                .outline()
                                .small()
                                .icon(IconName::ChevronDown)
                                .loading(state.model.hub_searching)
                                .clicked()
                        {
                            load_more = true;
                        }
                    });
            });
        }
    });

    if open_mirror {
        state.model.hub_endpoint_open = true;
    }
    if let Some(spec) = open_direct {
        open_hub_repo(state, spec);
        return;
    }
    if let Some(repo_id) = open_repo_id {
        open_hub_repo(
            state,
            ParsedHubSpec {
                repo: repo_id,
                quant: None,
                revision: None,
            },
        );
        return;
    }
    if let Some(new_arch) = select_arch {
        state.model.hub_arch = new_arch;
        trigger_hub_search(state, false);
    } else if state.model.hub_sort != prev_sort || submit_search {
        trigger_hub_search(state, false);
    } else if load_more {
        trigger_hub_search(state, true);
    }
}

fn render_search_result_card(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    item: &HubSearchItem,
    now_s: f64,
    open_repo_id: &mut Option<String>,
) {
    let (author, short_name) = split_repo_id(&item.id);
    let updated = item
        .updated
        .as_deref()
        .or(item.created.as_deref())
        .map(|ts| ago_iso(ts, now_s))
        .unwrap_or_default();
    let kind_badge = repo_kind_badge(item);

    ui.key(("hub-repo", &item.id), |ui| {
        let (_, row_resp) = ui
            .row()
            .w_fill()
            .p(12)
            .gap(12)
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .items_center()
            .hover(|s| s.bg(palette.surface_2))
            .children_with_response(|ui| {
                ui.column().w_fill().gap(4).children(|ui| {
                    // Top line: repo short name, full repo ID / author, badges
                    ui.flow().w_fill().gap(6).items_center().children(|ui| {
                        ui.text(short_name).font_semibold().text_size(14.0);
                        ui.text(author).text_sm().muted();

                        // Kind badge (GGUF / .flyx / Drafter)
                        ui.badge(kind_badge.0).tone(kind_badge.1);

                        if let Some(ref arch) = item.architecture
                            && !arch.is_empty()
                        {
                            let tone = if item.runs == Some(false) {
                                Tone::Danger
                            } else if item.drafter {
                                Tone::Success
                            } else {
                                Tone::Neutral
                            };
                            ui.badge(arch).tone(tone);
                        }

                        if item.cached {
                            ui.badge(t(lang, "Downloaded")).primary();
                        }
                        if item.gated {
                            ui.badge(t(lang, "Gated")).warning();
                        }
                        if let Some(ref pipe) = item.pipeline
                            && !pipe.is_empty()
                        {
                            ui.badge(pipe);
                        }
                    });

                    // Bottom metadata row: full repo id, downloads, likes, updated
                    ui.row().w_fill().gap(14).items_center().children(|ui| {
                        ui.text(&item.id).text_sm().mono().muted().truncate();
                        ui.row().gap(4).items_center().children(|ui| {
                            ui.icon(IconName::Download)
                                .size(12)
                                .text_color(palette.muted);
                            ui.text(compact_count(Some(item.downloads)))
                                .text_sm()
                                .mono()
                                .tabular_nums(true)
                                .muted();
                        });
                        ui.row().gap(4).items_center().children(|ui| {
                            ui.icon(IconName::Star)
                                .size(12)
                                .text_color(palette.muted);
                            ui.text(compact_count(Some(item.likes)))
                                .text_sm()
                                .mono()
                                .tabular_nums(true)
                                .muted();
                        });
                        if !updated.is_empty() {
                            ui.text(updated).text_sm().muted();
                        }
                    });
                });

                if ui
                    .button(t(lang, "Inspect"))
                    .outline()
                    .small()
                    .icon(IconName::Layers)
                    .clicked()
                {
                    *open_repo_id = Some(item.id.clone());
                }
            });
        if row_resp.clicked() {
            *open_repo_id = Some(item.id.clone());
        }
    });
}

// ============================================================================
// Repo Files & `.flyx` Tiers Inspector
// ============================================================================

fn render_repo_inspector(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    let lang = state.lang;
    let Some(repo_spec) = state.model.selected_repo.clone() else {
        return;
    };
    let (repo_id, repo_rev) = split_repo_and_rev(&repo_spec);
    let (author, short_name) = split_repo_id(repo_id);
    let endpoint = state
        .model
        .repo_files
        .as_ref()
        .map(|f| f.endpoint.as_str())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| active_hub_endpoint(state));
    let hf_url = format!("{}/{}", safe_hub_origin(Some(&endpoint)), repo_id);
    let now_s = current_timestamp_s(state);

    let mut go_back = false;
    let mut refresh_repo = false;
    let mut start_load: Option<LoadWant> = None;
    let mut draft_with_probe: Option<(String, Option<String>)> = None;
    let mut toggle_pair_drafter: Option<String> = None;
    let mut toggle_pair_mmproj: Option<String> = None;
    let mut delete_cached: Option<(String, u64)> = None;
    let mut open_spec_settings = false;

    let repo_files = state.model.repo_files.clone();
    let repo_loading = state.model.repo_loading;
    let repo_error = state.model.repo_error.clone();
    let tm = state.telemetry.as_ref();
    let load_busy = tm.is_some_and(|t| t.load.state.is_busy());
    let has_loaded_want = tm.is_some_and(|t| t.load.loaded.is_some());
    let has_loaded_model = tm.is_some_and(|t| {
        t.model.loaded && t.model.id.as_deref().is_some_and(|s| !s.is_empty())
    });
    let paired_drafter_spec = state.model.selected_drafter_companion.clone();
    let paired_mmproj_spec = state.model.selected_vision_companion.clone();

    ui.column().w_fill().gap(12).children(|ui| {
        // Header bar: Back to search + repo title + Copy + Open on Hugging Face + Refresh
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
                    .gap(10)
                    .children(|ui| {
                        ui.row().gap(8).items_center().children(|ui| {
                            if ui
                                .button(t(lang, "Back to search"))
                                .outline()
                                .small()
                                .icon(IconName::ArrowLeft)
                                .clicked()
                            {
                                go_back = true;
                            }
                            ui.column().gap(1).children(|ui| {
                                ui.row().gap(8).items_center().children(|ui| {
                                    ui.heading(short_name);
                                    if !repo_rev.is_empty() && repo_rev != "main" {
                                        ui.badge(format!("@{repo_rev}"));
                                    }
                                });
                                ui.text(format!("{author} / {short_name}"))
                                    .text_sm()
                                    .mono()
                                    .muted()
                                    .selectable();
                            });
                        });

                        ui.row().gap(6).items_center().children(|ui| {
                            if ui
                                .button(t(lang, "Copy ID"))
                                .outline()
                                .small()
                                .icon(IconName::Copy)
                                .clicked()
                            {
                                ui.copy_text(&repo_spec);
                                ui.toast(t(lang, "Copied repository ID"))
                                    .description(repo_spec.clone())
                                    .success();
                            }
                            if ui
                                .button(t(lang, "Open on Hugging Face"))
                                .outline()
                                .small()
                                .icon(IconName::ExternalLink)
                                .clicked()
                                && let Err(e) = open_external_url(&hf_url)
                            {
                                ui.copy_text(&hf_url);
                                ui.toast(t(lang, "Copied Hugging Face URL"))
                                    .description(e)
                                    .warning();
                            }
                            if ui
                                .button(t(lang, "Refresh"))
                                .ghost()
                                .small()
                                .icon(IconName::Refresh)
                                .icon_only()
                                .tooltip(t(lang, "Refresh repository files"))
                                .loading(repo_loading)
                                .clicked()
                            {
                                refresh_repo = true;
                            }
                        });
                    });

                // Model info summary chips & stats
                if let Some(ref rf) = repo_files {
                    render_repo_info_summary(ui, palette, lang, rf, now_s);
                }
            });

        // Loading / error / cache banners
        if repo_loading && repo_files.is_none() {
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
                    ui.text(format!("Asking Hugging Face about {repo_spec}…"))
                        .muted();
                });
        }

        if let Some(ref err) = repo_error {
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
                        refresh_repo = true;
                    }
                });
        }

        let Some(ref rf) = repo_files else {
            return;
        };

        if rf.from_cache {
            ui.alert(t(
                lang,
                "Loaded from local cache: Hugging Face could not be reached.",
            ))
            .primary();
        }

        if rf.runs == Some(false) {
            let arch = rf
                .info
                .as_ref()
                .and_then(|i| i.architecture.as_deref())
                .unwrap_or("unknown");
            let supported = rf.build_architectures.join(", ");
            ui.alert(format!(
                "Architecture `{arch}` is not supported by this build. Supported architectures: {supported}."
            ))
            .warning();
        }

        // Active drafter-probing / companion pairing summary strip
        if paired_drafter_spec.is_some()
            || paired_mmproj_spec.is_some()
            || state.model.drafter_probing
        {
            ui.row()
                .w_fill()
                .px(12)
                .py(8)
                .gap(10)
                .bg(palette.ok_bg())
                .border(1, palette.hint_ok_border())
                .rounded(8)
                .items_center()
                .children(|ui| {
                    ui.icon(IconName::Zap).size(15).text_color(palette.ok);
                    ui.flow().w_fill().gap(8).items_center().children(|ui| {
                        if let Some(ref d) = paired_drafter_spec {
                            ui.badge(format!("Paired drafter: {d}")).success();
                        }
                        if let Some(ref mm) = paired_mmproj_spec {
                            ui.badge(format!("Paired projector: {}", base_name(mm, false)))
                                .primary();
                        }
                        if state.model.drafter_probing {
                            ui.spinner().size(13);
                            ui.text(t(lang, "Probing drafter header…"))
                                .text_sm()
                                .muted();
                        }
                    });
                    if let Some(ref d) = paired_drafter_spec
                        && ui
                            .button(t(lang, "Clear drafter"))
                            .ghost()
                            .small()
                            .clicked()
                    {
                        toggle_pair_drafter = Some(d.clone());
                    }
                    if let Some(ref mm) = paired_mmproj_spec
                        && ui
                            .button(t(lang, "Clear projector"))
                            .ghost()
                            .small()
                            .clicked()
                    {
                        toggle_pair_mmproj = Some(mm.clone());
                    }
                });
        }

        let paired_drafter_resolved = paired_drafter_spec.as_deref().map(|spec| {
            let kind = resolve_paired_drafter_kind(rf, spec);
            (spec, kind)
        });

        let unsupported = rf.runs == Some(false);

        // 1. `.flyx` Pre-Packed Tiers Section
        if !rf.flyx.is_empty() {
            render_flyx_tiers_section(
                ui,
                palette,
                lang,
                rf,
                tm,
                state,
                load_busy || unsupported,
                paired_drafter_resolved,
                paired_mmproj_spec.as_deref(),
                &mut start_load,
                &mut delete_cached,
            );
        }

        // 2. GGUF Quantization Files Section
        if !rf.ggufs.is_empty() {
            render_gguf_files_section(
                ui,
                palette,
                lang,
                rf,
                tm,
                state,
                load_busy || unsupported,
                paired_drafter_resolved,
                paired_mmproj_spec.as_deref(),
                &mut start_load,
                &mut draft_with_probe,
                &mut delete_cached,
            );
        }

        // 3. Standalone Safetensors Drafter Repo Card (when repo.drafter is present)
        if let Some(ref standalone) = rf.drafter {
            ui.row()
                .w_fill()
                .p(14)
                .gap(12)
                .bg(palette.surface)
                .border(1, palette.border)
                .rounded(8)
                .items_center()
                .children(|ui| {
                    ui.icon(IconName::Zap).size(18).text_color(palette.ok);
                    ui.column().w_fill().gap(4).children(|ui| {
                        ui.row().gap(8).items_center().children(|ui| {
                            ui.text(t(lang, "Standalone Drafter Repository"))
                                .font_semibold();
                            if !standalone.kind.is_empty() {
                                ui.badge(drafter_label(&standalone.kind)).success();
                            }
                            if standalone.size > 0 {
                                ui.badge(gb_bytes(standalone.size));
                            }
                        });
                        ui.text(t(
                            lang,
                            "This repository holds a speculative drafter, not a standalone target model. Attach it to draft for a loaded model.",
                        ))
                        .text_sm()
                        .muted()
                        .w_fill();
                    });
                    if ui
                        .button(t(lang, "Draft with it"))
                        .primary()
                        .small()
                        .icon(IconName::Zap)
                        .disabled(load_busy)
                        .tooltip(t(
                            lang,
                            "Probe with /v1/hub/drafter and stage as speculative drafter",
                        ))
                        .clicked()
                    {
                        let known_kind = (!standalone.kind.is_empty())
                            .then(|| standalone.kind.clone());
                        draft_with_probe = Some((repo_spec.clone(), known_kind));
                    }
                    if has_loaded_model
                        && state.model.form.drafter == repo_spec
                        && ui
                            .button(t(lang, "Speculative settings"))
                            .outline()
                            .small()
                            .clicked()
                    {
                        open_spec_settings = true;
                    }
                });
        }

        // 4. Companion Files (in-repo drafters & vision projectors)
        if !rf.companions.is_empty() {
            render_companions_section(
                ui,
                palette,
                lang,
                rf,
                paired_drafter_spec.as_deref(),
                paired_mmproj_spec.as_deref(),
                !load_busy,
                &mut toggle_pair_drafter,
                &mut toggle_pair_mmproj,
                &mut draft_with_probe,
            );
        }

        // 5. Known Drafters Section (`repo.known_drafters`)
        if !rf.known_drafters.is_empty() {
            render_known_drafters_section(
                ui,
                palette,
                lang,
                &rf.known_drafters,
                &endpoint,
                paired_drafter_spec.as_deref(),
                !load_busy,
                &mut toggle_pair_drafter,
                &mut draft_with_probe,
            );
        }

        // Empty repo fallback
        if rf.flyx.is_empty()
            && rf.ggufs.is_empty()
            && rf.drafter.is_none()
            && rf.companions.is_empty()
        {
            ui.column()
                .w_fill()
                .p(20)
                .bg(palette.surface)
                .border(1, palette.border)
                .rounded(8)
                .children(|ui| {
                    ui.empty(t(lang, "No loadable model files found"))
                        .icon(IconName::File)
                        .description(format!(
                            "No GGUF or .flyx files were found in {repo_spec}."
                        ));
                });
        }
    });

    if go_back {
        state.model.selected_repo = None;
        state.model.selected_file = None;
        state.model.selected_drafter_companion = None;
        state.model.selected_vision_companion = None;
        return;
    }

    if refresh_repo {
        let seq = state.next_request_seq();
        state.model.repo_seq = seq;
        state.model.repo_loading = true;
        state.model.repo_error = None;
        state.send_cmd(WorkerCommand::HubFiles { seq, repo_spec });
    }

    if let Some(d_spec) = toggle_pair_drafter {
        if state.model.selected_drafter_companion.as_deref() == Some(d_spec.as_str()) {
            state.model.selected_drafter_companion = None;
        } else {
            state.model.selected_drafter_companion = Some(d_spec);
        }
    }

    if let Some(mm_spec) = toggle_pair_mmproj {
        if state.model.selected_vision_companion.as_deref() == Some(mm_spec.as_str()) {
            state.model.selected_vision_companion = None;
        } else {
            state.model.selected_vision_companion = Some(mm_spec);
        }
    }

    if let Some((drafter_name, known_kind)) = draft_with_probe {
        state.model.form.spec = true;
        state.model.form.draft_source = DraftSourceMode::Custom;
        state.model.form.drafter = drafter_name.clone();
        state.model.form.draft_auto = false;
        state.model.form.drafter_kind = known_kind
            .as_deref()
            .filter(|k| is_file_drafter_kind(k))
            .unwrap_or("")
            .to_owned();

        // Always probe with GET /v1/hub/drafter to confirm header kind.
        let seq = state.next_request_seq();
        state.model.drafter_probe_seq = seq;
        state.model.drafter_probing = true;
        state.send_cmd(WorkerCommand::HubDrafterProbe {
            seq,
            name: drafter_name.clone(),
        });

        ui.toast(t(lang, "Drafter configured"))
            .description(format!(
                "Probing {drafter_name} — switch to Current model to reload with it."
            ))
            .success();

        if has_loaded_want {
            state.model.view = ModelView::Current;
            state.model.settings_tab = ModelSettingsTab::Speculative;
        }
    }

    if open_spec_settings {
        state.model.view = ModelView::Current;
        state.model.settings_tab = ModelSettingsTab::Speculative;
    }

    if let Some((name, size_bytes)) = delete_cached {
        state.confirm_action = Some(ConfirmAction::DeleteCached { name, size_bytes });
    }

    if let Some(want) = start_load {
        state.model.selected_drafter_companion = None;
        state.model.selected_vision_companion = None;
        dispatch_load_model(ui, state, want);
    }
}

fn render_repo_info_summary(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    rf: &HubRepoFiles,
    now_s: f64,
) {
    let has_vision = rf.mmproj.is_some() || rf.companions.iter().any(|c| c.kind == "mmproj");
    let has_mtp = rf.mtp.is_some()
        || rf
            .companions
            .iter()
            .any(|c| c.kind == "mtp" || c.drafter_kind == "mtp");
    let has_dflash2 = rf
        .companions
        .iter()
        .any(|c| c.kind == "dflash2" || c.drafter_kind == "dflash2");

    // Capability & architecture chips
    ui.flow().w_fill().gap(6).items_center().children(|ui| {
        if let Some(ref info) = rf.info {
            if let Some(ref arch) = info.architecture
                && !arch.is_empty()
            {
                let tone = if rf.runs == Some(false) {
                    Tone::Danger
                } else if rf.runs == Some(true) {
                    Tone::Success
                } else {
                    Tone::Neutral
                };
                ui.badge(arch).icon(IconName::Cpu).tone(tone);
            }
            if let Some(params) = info.parameters.filter(|&p| p > 0) {
                ui.badge(format!("{} params", compact_count(Some(params))));
            }
            if let Some(ctx) = info.context.filter(|&c| c > 0) {
                ui.badge(format!("ctx {}", fmt_u64(ctx)));
            }
            if let Some(ref lic) = info.license
                && !lic.is_empty()
            {
                ui.badge(lic);
            }
            if let Some(ref pipe) = info.pipeline
                && !pipe.is_empty()
            {
                ui.badge(pipe);
            }
            if info.gated {
                ui.badge(t(lang, "Gated")).warning();
            }
        }
        if has_vision {
            ui.badge(t(lang, "Vision supported")).success();
        }
        if has_mtp {
            ui.badge("+ MTP").success();
        }
        if has_dflash2 {
            ui.badge("+ DFlash2").success();
        }
        if !rf.flyx.is_empty() {
            ui.badge(format!("{} .flyx tiers", rf.flyx.len())).primary();
        }
    });

    // Stats row: Downloads, Likes, Updated, Base model
    if let Some(ref info) = rf.info {
        let updated = info
            .updated
            .as_deref()
            .map(|ts| ago_iso(ts, now_s))
            .unwrap_or_default();
        ui.flow().w_fill().gap(16).items_center().children(|ui| {
            ui.row().gap(4).items_center().children(|ui| {
                ui.icon(IconName::Download)
                    .size(13)
                    .text_color(palette.muted);
                ui.text(format!("{} downloads", compact_count(Some(info.downloads))))
                    .text_sm()
                    .muted();
            });
            ui.row().gap(4).items_center().children(|ui| {
                ui.icon(IconName::Star).size(13).text_color(palette.muted);
                ui.text(format!("{} likes", compact_count(Some(info.likes))))
                    .text_sm()
                    .muted();
            });
            if !updated.is_empty() {
                ui.text(format!("Updated {updated}")).text_sm().muted();
            }
            if let Some(base) = rf.base_models.first().filter(|s| !s.is_empty()) {
                ui.text(format!("Base: {base}")).text_sm().mono().muted();
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn render_flyx_tiers_section(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    rf: &HubRepoFiles,
    tm: Option<&TelemetrySnapshot>,
    state: &AppState,
    disable_load: bool,
    paired_drafter: Option<(&str, Option<&str>)>,
    paired_mmproj: Option<&str>,
    start_load: &mut Option<LoadWant>,
    delete_cached: &mut Option<(String, u64)>,
) {
    let loaded_want = tm.and_then(|t| t.load.loaded.as_ref());
    let has_repo_vision = rf.mmproj.is_some() || rf.companions.iter().any(|c| c.kind == "mmproj");
    let has_repo_drafter = rf.mtp.is_some()
        || rf.companions.iter().any(|c| c.kind != "mmproj");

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
                        ui.icon(IconName::Layers)
                            .size(16)
                            .text_color(palette.accent);
                        ui.heading(t(lang, ".flyx Pre-Packed Tiers"));
                        ui.badge(rf.flyx.len().to_string()).primary();
                    });
                    ui.text(t(
                        lang,
                        "Single-file pre-packed tiers with weights, metadata, and optional bundled drafter/vision.",
                    ))
                    .text_sm()
                    .muted();
                });

            ui.column().w_fill().gap(8).children(|ui| {
                for tier in &rf.flyx {
                    render_flyx_tier_card(
                        ui,
                        palette,
                        lang,
                        tier,
                        rf,
                        tm,
                        state,
                        loaded_want,
                        has_repo_vision,
                        has_repo_drafter,
                        disable_load,
                        paired_drafter,
                        paired_mmproj,
                        start_load,
                        delete_cached,
                    );
                }
            });
        });
}

#[allow(clippy::too_many_arguments)]
fn render_flyx_tier_card(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    tier: &HubFlyxTier,
    rf: &HubRepoFiles,
    tm: Option<&TelemetrySnapshot>,
    state: &AppState,
    loaded_want: Option<&LoadWant>,
    has_repo_vision: bool,
    has_repo_drafter: bool,
    disable_load: bool,
    paired_drafter: Option<(&str, Option<&str>)>,
    paired_mmproj: Option<&str>,
    start_load: &mut Option<LoadWant>,
    delete_cached: &mut Option<(String, u64)>,
) {
    let serving = is_hub_file_serving(tm, &tier.name, tier.disk.as_deref(), tier.cached);
    let highlighted = state.model.selected_file.as_deref() == Some(tier.name.as_str());
    let fit = compute_fit_badge(tier.size, None, serving, tm);
    let cached_meta = state.model.cached.as_ref().and_then(|c| {
        c.models.iter().find(|m| {
            m.source == "hub"
                && (m.name == tier.name
                    || tier
                        .disk
                        .as_deref()
                        .is_some_and(|d| same_path_loose(&m.path, d)))
        })
    });

    let tier_quant = tier
        .quant
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format_quant_label("", &tier.file));
    let twin_quant = tier.quant.as_deref().is_some_and(|q| {
        rf.flyx
            .iter()
            .filter(|f| f.quant.as_deref() == Some(q))
            .count()
            > 1
    });

    let has_mtp = cached_meta.and_then(|m| m.mtp.as_deref()).is_some() || has_repo_drafter;
    let has_dflash = cached_meta.and_then(|m| m.dflash2.as_deref()).is_some()
        || tier.file.to_ascii_lowercase().contains("dflash");
    let has_vision = cached_meta.and_then(|m| m.mmproj.as_deref()).is_some()
        || cached_meta.and_then(|m| m.vision) == Some(true)
        || has_repo_vision;

    ui.key(("flyx-tier", &tier.name), |ui| {
        ui.row()
            .w_fill()
            .p(12)
            .gap(12)
            .bg(if serving {
                palette.ok_bg()
            } else {
                palette.bg
            })
            .border(
                1,
                if serving {
                    palette.hint_ok_border()
                } else if highlighted {
                    palette.accent
                } else {
                    palette.border
                },
            )
            .rounded(6)
            .items_center()
            .children(|ui| {
                ui.column().w_fill().gap(4).children(|ui| {
                    ui.flow().w_fill().gap(6).items_center().children(|ui| {
                        ui.text(&tier_quant).font_semibold().mono();
                        ui.badge(".flyx").primary();
                        if highlighted && !serving {
                            ui.badge(t(lang, "Selected")).primary();
                        }
                        if serving {
                            ui.badge(t(lang, "Serving")).success();
                        }
                        if tier.cached {
                            ui.badge(t(lang, "Downloaded")).primary();
                        }
                        if has_dflash {
                            ui.badge("+ DFlash2").success();
                        } else if has_mtp {
                            ui.badge("+ Drafter").success();
                        }
                        if has_vision {
                            ui.badge("+ Vision").success();
                        }
                        render_fit_badge_widget(ui, &fit);
                    });

                    let mut sub_parts = vec![gb_bytes(tier.size)];
                    if twin_quant || tier.file != tier_quant {
                        sub_parts.push(tier.file.clone());
                    }
                    if !fit.summary.is_empty() {
                        sub_parts.push(fit.summary.clone());
                    }
                    ui.text(sub_parts.join("  ·  "))
                        .text_sm()
                        .mono()
                        .muted()
                        .w_fill();
                });

                ui.row().gap(6).items_center().children(|ui| {
                    if tier.cached
                        && !serving
                        && ui
                            .button(t(lang, "Delete"))
                            .ghost()
                            .small()
                            .icon(IconName::Trash)
                            .icon_only()
                            .tooltip(t(lang, "Delete from Hugging Face cache"))
                            .clicked()
                    {
                        *delete_cached = Some((tier.name.clone(), tier.size));
                    }

                    let load_label = if serving {
                        t(lang, "Reload")
                    } else if tier.cached {
                        t(lang, "Load")
                    } else {
                        t(lang, "Download & Load")
                    };
                    let btn = if serving {
                        ui.button(load_label).outline().small()
                    } else {
                        ui.button(load_label).primary().small()
                    };
                    if btn
                        .icon(if tier.cached {
                            IconName::Play
                        } else {
                            IconName::Download
                        })
                        .disabled(disable_load)
                        .clicked()
                    {
                        let spec = if serving {
                            loaded_want
                                .map(|lw| lw.model.as_str())
                                .unwrap_or(tier.name.as_str())
                        } else {
                            tier.name.as_str()
                        };
                        *start_load = Some(build_load_want(
                            spec,
                            &state.model.form,
                            loaded_want,
                            paired_drafter,
                            paired_mmproj,
                        ));
                    }
                });
            });
    });
}

#[allow(clippy::too_many_arguments)]
fn render_gguf_files_section(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    rf: &HubRepoFiles,
    tm: Option<&TelemetrySnapshot>,
    state: &AppState,
    disable_load: bool,
    paired_drafter: Option<(&str, Option<&str>)>,
    paired_mmproj: Option<&str>,
    start_load: &mut Option<LoadWant>,
    draft_with_probe: &mut Option<(String, Option<String>)>,
    delete_cached: &mut Option<(String, u64)>,
) {
    let loaded_want = tm.and_then(|t| t.load.loaded.as_ref());
    let remembered_model = tm
        .and_then(|t| t.load.remembered.as_ref())
        .map(|w| w.model.as_str());
    let is_drafter_repo = rf.drafter_repo
        || rf.drafter.is_some()
        || rf
            .info
            .as_ref()
            .and_then(|i| i.architecture.as_deref())
            .is_some_and(|a| a.eq_ignore_ascii_case("dflash"));

    // Companion mmproj auto-match note
    let auto_mmproj_note = rf
        .mmproj
        .as_ref()
        .map(|m| {
            let file = base_name(&m.path, false);
            let status = if m.cached {
                "already in cache"
            } else {
                "auto-fetched on load"
            };
            format!(
                "Companion vision projector auto-matched: {file} ({}, {status}).",
                gb_bytes(m.size)
            )
        })
        .or_else(|| {
            rf.companions
                .iter()
                .find(|c| c.kind == "mmproj" && c.default)
                .or_else(|| rf.companions.iter().find(|c| c.kind == "mmproj"))
                .map(|c| {
                    let status = if c.cached {
                        "already in cache"
                    } else {
                        "auto-fetched on load"
                    };
                    format!(
                        "Companion vision projector auto-matched: {} ({}, {status}).",
                        c.file,
                        gb_bytes(c.size)
                    )
                })
        });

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
                        ui.icon(IconName::HardDrive)
                            .size(16)
                            .text_color(palette.accent);
                        ui.heading(t(lang, "GGUF Quantizations"));
                        ui.badge(rf.ggufs.len().to_string());
                    });
                    if let Some((drafter, _)) = paired_drafter {
                        ui.badge(format!("Will pair: {drafter}")).success();
                    }
                });

            if let Some(ref note) = auto_mmproj_note {
                ui.row()
                    .w_fill()
                    .px(10)
                    .py(7)
                    .gap(8)
                    .bg(palette.info_bg())
                    .border(1, palette.border)
                    .rounded(6)
                    .items_center()
                    .children(|ui| {
                        ui.icon(IconName::Info).size(14).text_color(palette.info);
                        ui.text(note).text_sm().w_fill();
                    });
            }

            ui.column().w_fill().gap(8).children(|ui| {
                for g in &rf.ggufs {
                    render_gguf_file_row(
                        ui,
                        palette,
                        lang,
                        g,
                        tm,
                        state,
                        loaded_want,
                        remembered_model,
                        is_drafter_repo,
                        disable_load,
                        paired_drafter,
                        paired_mmproj,
                        start_load,
                        draft_with_probe,
                        delete_cached,
                    );
                }
            });
        });
}

#[allow(clippy::too_many_arguments)]
fn render_gguf_file_row(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    g: &HubGgufFile,
    tm: Option<&TelemetrySnapshot>,
    state: &AppState,
    loaded_want: Option<&LoadWant>,
    remembered_model: Option<&str>,
    is_drafter_repo: bool,
    disable_load: bool,
    paired_drafter: Option<(&str, Option<&str>)>,
    paired_mmproj: Option<&str>,
    start_load: &mut Option<LoadWant>,
    draft_with_probe: &mut Option<(String, Option<String>)>,
    delete_cached: &mut Option<(String, u64)>,
) {
    let serving = is_hub_file_serving(tm, &g.name, g.disk.as_deref(), g.cached);
    let highlighted = state.model.selected_file.as_deref() == Some(g.name.as_str());
    let incomplete_split = g.split && !g.complete;
    let is_last_loaded = !serving && remembered_model == Some(g.name.as_str());
    let quant_label = format_quant_label(&g.quant, &g.name);
    let fit = compute_fit_badge(g.size, g.fit.as_ref(), serving, tm);

    ui.key(("gguf-file", &g.name), |ui| {
        ui.row()
            .w_fill()
            .p(12)
            .gap(12)
            .bg(if serving {
                palette.ok_bg()
            } else {
                palette.bg
            })
            .border(
                1,
                if serving {
                    palette.hint_ok_border()
                } else if highlighted {
                    palette.accent
                } else {
                    palette.border
                },
            )
            .rounded(6)
            .items_center()
            .children(|ui| {
                ui.column().w_fill().gap(4).children(|ui| {
                    ui.flow().w_fill().gap(6).items_center().children(|ui| {
                        ui.text(&quant_label).font_semibold().mono();
                        if highlighted && !serving {
                            ui.badge(t(lang, "Selected")).primary();
                        }
                        if g.split && g.parts > 1 {
                            ui.badge(format!("{} shards", g.parts));
                        }
                        if incomplete_split {
                            ui.badge(t(lang, "Incomplete split")).danger();
                        }
                        if serving {
                            ui.badge(t(lang, "Serving")).success();
                        } else if is_last_loaded {
                            ui.badge(t(lang, "Last loaded"));
                        }
                        if g.cached {
                            ui.badge(t(lang, "Downloaded")).primary();
                        }
                        if !incomplete_split {
                            render_fit_badge_widget(ui, &fit);
                        }
                    });

                    let mut meta = vec![gb_bytes(g.size)];
                    if !incomplete_split && !fit.summary.is_empty() {
                        meta.push(fit.summary.clone());
                    }
                    if let Some(tbl) = g.table_size.filter(|&s| s > 0) {
                        meta.push(format!("off-GPU table {}", gb_bytes(tbl)));
                    }
                    ui.text(meta.join("  ·  "))
                        .text_sm()
                        .mono()
                        .muted()
                        .w_fill();
                });

                ui.row().gap(6).items_center().children(|ui| {
                    if g.cached
                        && !serving
                        && ui
                            .button(t(lang, "Delete"))
                            .ghost()
                            .small()
                            .icon(IconName::Trash)
                            .icon_only()
                            .tooltip(t(lang, "Delete from Hugging Face cache"))
                            .clicked()
                    {
                        *delete_cached = Some((g.name.clone(), g.size));
                    }

                    if is_drafter_repo
                        && !incomplete_split
                        && ui
                            .button(t(lang, "Draft with it"))
                            .outline()
                            .small()
                            .icon(IconName::Zap)
                            .disabled(disable_load)
                            .tooltip(t(
                                lang,
                                "Probe with /v1/hub/drafter and attach as speculative drafter",
                            ))
                            .clicked()
                    {
                        *draft_with_probe = Some((g.name.clone(), None));
                    }

                    if !is_drafter_repo {
                        let load_label = if serving {
                            t(lang, "Reload")
                        } else if g.cached {
                            t(lang, "Load")
                        } else {
                            t(lang, "Download & Load")
                        };
                        let btn = if serving {
                            ui.button(load_label).outline().small()
                        } else {
                            ui.button(load_label).primary().small()
                        };
                        if btn
                            .icon(if g.cached {
                                IconName::Play
                            } else {
                                IconName::Download
                            })
                            .disabled(disable_load || incomplete_split)
                            .clicked()
                        {
                            let spec = if serving {
                                loaded_want
                                    .map(|lw| lw.model.as_str())
                                    .unwrap_or(g.name.as_str())
                            } else {
                                g.name.as_str()
                            };
                            *start_load = Some(build_load_want(
                                spec,
                                &state.model.form,
                                loaded_want,
                                paired_drafter,
                                paired_mmproj,
                            ));
                        }
                    }
                });
            });
    });
}

#[allow(clippy::too_many_arguments)]
fn render_companions_section(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    rf: &HubRepoFiles,
    paired_drafter: Option<&str>,
    paired_mmproj: Option<&str>,
    can_draft_current: bool,
    toggle_pair_drafter: &mut Option<String>,
    toggle_pair_mmproj: &mut Option<String>,
    draft_with_probe: &mut Option<(String, Option<String>)>,
) {
    let drafts: Vec<&HubCompanionFile> = rf
        .companions
        .iter()
        .filter(|c| c.kind != "mmproj")
        .collect();
    let mmprojs: Vec<&HubCompanionFile> = rf
        .companions
        .iter()
        .filter(|c| c.kind == "mmproj")
        .collect();

    ui.column()
        .w_fill()
        .p(14)
        .gap(10)
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .children(|ui| {
            ui.row().gap(8).items_center().children(|ui| {
                ui.icon(IconName::Link).size(15).text_color(palette.accent);
                ui.heading(t(lang, "Repository Companion Files"));
                ui.badge(rf.companions.len().to_string());
            });

            if !drafts.is_empty() {
                ui.text(t(lang, "Drafter files (pair up to one with load)"))
                    .text_sm()
                    .muted();
                for c in drafts {
                    let is_paired = paired_drafter == Some(c.name.as_str());
                    let display_kind = if !c.kind.is_empty() {
                        drafter_label(&c.kind)
                    } else if !c.drafter_kind.is_empty() {
                        drafter_label(&c.drafter_kind)
                    } else {
                        "Drafter"
                    };

                    ui.key(("comp-draft", &c.name), |ui| {
                        ui.row()
                            .w_fill()
                            .p(10)
                            .gap(10)
                            .bg(if is_paired {
                                palette.ok_bg()
                            } else {
                                palette.bg
                            })
                            .border(
                                1,
                                if is_paired {
                                    palette.hint_ok_border()
                                } else {
                                    palette.border
                                },
                            )
                            .rounded(6)
                            .items_center()
                            .children(|ui| {
                                ui.icon(IconName::Zap).size(15).text_color(palette.ok);
                                ui.column().w_fill().gap(2).children(|ui| {
                                    ui.flow().w_fill().gap(6).items_center().children(|ui| {
                                        ui.text(&c.file).font_medium().mono();
                                        ui.badge(display_kind).success();
                                        if c.default {
                                            ui.badge(t(lang, "Auto")).success();
                                        }
                                        if c.cached {
                                            ui.badge(t(lang, "Downloaded")).primary();
                                        }
                                        if c.size > 0 {
                                            ui.badge(gb_bytes(c.size));
                                        }
                                    });
                                    if !c.path.is_empty() && c.path != c.file {
                                        ui.text(&c.path).text_sm().mono().muted();
                                    }
                                });

                                ui.row().gap(6).items_center().children(|ui| {
                                    if (!rf.ggufs.is_empty() || !rf.flyx.is_empty())
                                        && ui
                                            .button(if is_paired {
                                                t(lang, "Paired")
                                            } else {
                                                t(lang, "Pair with Load")
                                            })
                                            .outline()
                                            .small()
                                            .icon(if is_paired {
                                                IconName::Check
                                            } else {
                                                IconName::Link
                                            })
                                            .clicked()
                                    {
                                        *toggle_pair_drafter = Some(c.name.clone());
                                    }
                                    if ui
                                        .button(t(lang, "Draft with it"))
                                        .primary()
                                        .small()
                                        .icon(IconName::Zap)
                                        .disabled(!can_draft_current)
                                        .tooltip(t(
                                            lang,
                                            "Probe with /v1/hub/drafter and use with current model",
                                        ))
                                        .clicked()
                                    {
                                        let kind = (!c.drafter_kind.is_empty())
                                            .then(|| c.drafter_kind.clone());
                                        *draft_with_probe = Some((c.name.clone(), kind));
                                    }
                                });
                            });
                    });
                }
            }

            if !mmprojs.is_empty() {
                ui.text(t(lang, "Vision projectors (mmproj)"))
                    .text_sm()
                    .muted();
                for c in mmprojs {
                    let is_paired = paired_mmproj == Some(c.name.as_str());
                    ui.key(("comp-mmproj", &c.name), |ui| {
                        ui.row()
                            .w_fill()
                            .p(10)
                            .gap(10)
                            .bg(if is_paired {
                                palette.ok_bg()
                            } else {
                                palette.bg
                            })
                            .border(
                                1,
                                if is_paired {
                                    palette.hint_ok_border()
                                } else {
                                    palette.border
                                },
                            )
                            .rounded(6)
                            .items_center()
                            .children(|ui| {
                                ui.icon(IconName::Tag).size(15).text_color(palette.info);
                                ui.column().w_fill().gap(2).children(|ui| {
                                    ui.flow().w_fill().gap(6).items_center().children(|ui| {
                                        ui.text(&c.file).font_medium().mono();
                                        ui.badge("mmproj").primary();
                                        if c.default {
                                            ui.badge(t(lang, "Auto-matched")).success();
                                        }
                                        if c.cached {
                                            ui.badge(t(lang, "Downloaded")).primary();
                                        }
                                        if c.size > 0 {
                                            ui.badge(gb_bytes(c.size));
                                        }
                                    });
                                    if !c.path.is_empty() && c.path != c.file {
                                        ui.text(&c.path).text_sm().mono().muted();
                                    }
                                });

                                if ui
                                    .button(if is_paired {
                                        t(lang, "Selected")
                                    } else {
                                        t(lang, "Pair with Load")
                                    })
                                    .outline()
                                    .small()
                                    .icon(if is_paired {
                                        IconName::Check
                                    } else {
                                        IconName::Link
                                    })
                                    .clicked()
                                {
                                    *toggle_pair_mmproj = Some(c.name.clone());
                                }
                            });
                    });
                }
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn render_known_drafters_section(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    known_drafters: &[KnownDrafter],
    endpoint: &str,
    paired_drafter: Option<&str>,
    can_draft_current: bool,
    toggle_pair_drafter: &mut Option<String>,
    draft_with_probe: &mut Option<(String, Option<String>)>,
) {
    ui.column()
        .w_fill()
        .p(14)
        .gap(10)
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .children(|ui| {
            ui.row().gap(8).items_center().children(|ui| {
                ui.icon(IconName::Zap).size(16).text_color(palette.ok);
                ui.heading(t(lang, "Known Compatible Drafters"));
                ui.badge(known_drafters.len().to_string()).success();
            });
            ui.text(t(
                lang,
                "Verified speculative drafters compatible with this model. Toggle Pair with Load to download and activate one together with any tier or GGUF above.",
            ))
            .text_sm()
            .muted()
            .w_fill();

            for kd in known_drafters {
                let is_paired = paired_drafter == Some(kd.repo.as_str());
                ui.key(("known-drafter", &kd.repo), |ui| {
                    ui.row()
                        .w_fill()
                        .p(12)
                        .gap(10)
                        .bg(if is_paired {
                            palette.ok_bg()
                        } else {
                            palette.bg
                        })
                        .border(
                            1,
                            if is_paired {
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
                                    ui.text(&kd.repo).font_semibold().mono().selectable();
                                    ui.badge(drafter_label(&kd.kind)).success();
                                    ui.badge(t(lang, "Verified")).success();
                                    if let Some(sz) = kd.size.filter(|&s| s > 0) {
                                        ui.badge(gb_bytes(sz));
                                    }
                                    if let Some(tps) = kd.tok_s.filter(|v| v.is_finite() && *v > 0.0)
                                    {
                                        ui.badge(format!("{} tok/s on this machine", tps.round() as u64))
                                            .primary();
                                    }
                                });

                                let origin_note = if kd.exact {
                                    "Made for this model".to_owned()
                                } else if let Some(ref rel) = kd.relation
                                    && !rel.is_empty()
                                {
                                    format!("Inferred from {} ({rel})", kd.base)
                                } else {
                                    format!("Inferred from base model {}", kd.base)
                                };
                                ui.text(origin_note).text_sm().muted();
                            });

                            ui.row().gap(6).items_center().children(|ui| {
                                if ui
                                    .button(t(lang, "Open on Hugging Face"))
                                    .ghost()
                                    .small()
                                    .icon(IconName::ExternalLink)
                                    .icon_only()
                                    .tooltip(t(lang, "Open drafter on Hugging Face"))
                                    .clicked()
                                {
                                    let url = format!(
                                        "{}/{}",
                                        safe_hub_origin(Some(endpoint)),
                                        kd.repo
                                    );
                                    if let Err(e) = open_external_url(&url) {
                                        ui.copy_text(&url);
                                        ui.toast(t(lang, "Copied Hugging Face URL"))
                                            .description(e)
                                            .warning();
                                    }
                                }

                                let pair_btn = if is_paired {
                                    ui.button(t(lang, "Paired"))
                                        .primary()
                                        .small()
                                        .icon(IconName::Check)
                                } else {
                                    ui.button(t(lang, "Pair with Load"))
                                        .outline()
                                        .small()
                                        .icon(IconName::Link)
                                };
                                if pair_btn.clicked() {
                                    *toggle_pair_drafter = Some(kd.repo.clone());
                                }

                                if can_draft_current
                                    && ui
                                        .button(t(lang, "Draft with it"))
                                        .ghost()
                                        .small()
                                        .icon(IconName::Zap)
                                        .tooltip(t(
                                            lang,
                                            "Apply this drafter to the currently loaded model",
                                        ))
                                        .clicked()
                                {
                                    let kind = (!kd.kind.is_empty()).then(|| kd.kind.clone());
                                    *draft_with_probe = Some((kd.repo.clone(), kind));
                                }
                            });
                        });
                });
            }
        });
}

fn render_fit_badge_widget(ui: &mut Ui<'_>, fit: &FitBadge) {
    let tone = match fit.level {
        FitLevel::Good => Tone::Success,
        FitLevel::Warning => Tone::Warning,
        FitLevel::Danger => Tone::Danger,
        FitLevel::Unknown => Tone::Neutral,
    };
    ui.badge(&fit.label).tone(tone).tooltip(&fit.detail);
}

// ============================================================================
// Worker Dispatch & State Synchronization Helpers
// ============================================================================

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
            local.accumulated_models.clear();
            local.accumulated_loras.clear();
            local.lora_next_cursor = None;
            local.initial_lora_key = None;
            local.appending_search = false;
            local.appending_loras = false;
        }

        // Detect endpoint change from POST /v1/hub/config and re-run active queries.
        if let Some(ref cfg) = state.model.hub_config {
            match local.last_endpoint_seen.as_deref() {
                Some(prev) if prev != cfg.endpoint => {
                    local.last_endpoint_seen = Some(cfg.endpoint.clone());
                    refresh_after_endpoint_change = true;
                    refresh_repo_after_endpoint_change = state.model.selected_repo.clone();
                }
                None => {
                    local.last_endpoint_seen = Some(cfg.endpoint.clone());
                }
                _ => {}
            }
        }

        // Sync completed Hub search responses into accumulated list (supporting Load more).
        if !state.model.hub_searching
            && let Some(ref resp) = state.model.hub_results
        {
            if state.model.hub_search_seq != local.last_search_seq_applied {
                local.last_search_seq_applied = state.model.hub_search_seq;
                if local.appending_search {
                    for item in &resp.models {
                        if !local.accumulated_models.iter().any(|x| x.id == item.id) {
                            local.accumulated_models.push(item.clone());
                        }
                    }
                    local.appending_search = false;
                } else {
                    local.accumulated_models = resp.models.clone();
                }
            } else if local.accumulated_models.is_empty() && !resp.models.is_empty() {
                local.accumulated_models = resp.models.clone();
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
        trigger_hub_search(state, false);
        if let Some(repo_spec) = refresh_repo_after_endpoint_change {
            let seq = state.next_request_seq();
            state.model.repo_seq = seq;
            state.model.repo_loading = true;
            state.model.repo_error = None;
            state.send_cmd(WorkerCommand::HubFiles { seq, repo_spec });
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

fn ensure_initial_hub_browse(state: &mut AppState) {
    let should_trigger = HUB_UI.with(|cell| {
        let mut local = cell.borrow_mut();
        if !local.initial_search_sent
            && state.model.hub_results.is_none()
            && !state.model.hub_searching
            && !state.offline
        {
            local.initial_search_sent = true;
            true
        } else {
            false
        }
    });
    if should_trigger {
        trigger_hub_search(state, false);
    }
}

fn trigger_hub_search(state: &mut AppState, append_more: bool) {
    let endpoint = active_hub_endpoint(state);
    let cursor = if append_more {
        let next = state
            .model
            .hub_results
            .as_ref()
            .and_then(|r| r.next_cursor.clone())
            .unwrap_or_default();
        if next.is_empty() {
            return;
        }
        state.model.hub_page = state.model.hub_page.saturating_add(1);
        state.model.hub_cursors.push(next.clone());
        next
    } else {
        state.model.hub_page = 0;
        state.model.hub_cursors.clear();
        state.model.hub_cursors.push(String::new());
        String::new()
    };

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
        local.appending_search = append_more;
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
    let seq = state.next_request_seq();
    state.model.selected_repo = Some(repo_spec.clone());
    state.model.selected_file = None;
    state.model.selected_drafter_companion = None;
    state.model.selected_vision_companion = None;
    state.model.repo_seq = seq;
    state.model.repo_loading = true;
    state.model.repo_error = None;
    state.model.repo_files = None;

    HUB_UI.with(|cell| {
        cell.borrow_mut().pending_quant_select = spec.quant;
    });

    state.send_cmd(WorkerCommand::HubFiles { seq, repo_spec });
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

fn is_file_drafter_kind(kind: &str) -> bool {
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
            summary: format!("Loaded: {used_s} / {budget_s} GiB"),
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
                        "{} GB GPU · {} GB RAM needed",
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
                    "{} GB > {} GiB VRAM (uses RAM)",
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

fn repo_kind_badge(item: &HubSearchItem) -> (&'static str, Tone) {
    if item.drafter {
        ("Drafter", Tone::Success)
    } else if item.id.to_ascii_lowercase().contains("flyx") {
        (".flyx", Tone::Accent)
    } else {
        ("GGUF", Tone::Neutral)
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
