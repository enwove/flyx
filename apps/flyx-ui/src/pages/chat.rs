// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Full-featured native CPUI Chat page:
//! - Full-height responsive 3-pane layout (collapsible conversation history
//!   sidebar, scrollable SSE transcript + multimodal IME-safe composer, and
//!   collapsible sampling parameters drawer).
//! - Live reasoning / `<think>` folding (auto-expanded while streaming),
//!   Markdown + copyable fenced code blocks, structured tool-call cards,
//!   per-turn telemetry performance footers, and edit/regenerate workflows.
//! - Three vision image attachment paths (native FileDialog, clipboard paste
//!   button / Ctrl+V, and drag-and-drop) with WebP->PNG transcoding and lazy
//!   `cpui::Bitmap` thumbnail caching.

use crate::api::types::{
    ChatAttachment, ChatCompletionRequest, ChatContentPart, ChatMessage, ChatMessageContent,
    ChatWireMessage, EnginePhase, ImageRows, ImageUrlPart, LoggedToolCall, RecentRequest,
    ResolvedSamplingInfo, SamplingDefaultsInfo, StreamOptions, TelemetrySnapshot,
};
use crate::api::worker::WorkerCommand;
use crate::components::markdown_view::render_blocks;
use crate::format::{ago, fmt_num, fmt_u64, ktok, now_unix_s, secs};
use crate::i18n::{Lang, t};
use crate::markdown::{Block, parse_assistant_message};
use crate::state::{AppState, ConfirmAction, saved_to_chat_message};
use crate::storage::{ChatParams, SavedChat};
use crate::telemetry::{DisplayPhase, display_phase, ttft_seconds};
use crate::theme::FlyxPalette;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use cpui::{Bitmap, ClipboardImage, FileDialog, IconName, Key, Rect, Shortcut, Ui};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const ATTACH_DIALOG_KEY: &str = "flyx-chat-attach-images";
const MAX_IMAGE_BYTES: usize = 32 * 1024 * 1024;
const MAX_TITLE_CHARS: usize = 80;
const MAX_BITMAP_CACHE: usize = 48;
const MAX_RECENT_CACHE: usize = 128;
const LEFT_SIDEBAR_W: f32 = 224.0;
const RIGHT_DRAWER_W: f32 = 268.0;

const NO_VISION_NOTE: &str =
    "Load a vision projector (mmproj) in Model settings to send images to the model.";

static CHAT_ID_SEQ: AtomicU64 = AtomicU64::new(1);

cpui::actions! {
    enum ChatToastAction {
        UndoDeleteChat = "flyx-chat-undo-delete",
    }
}

struct StarterPrompt {
    title: &'static str,
    subtitle: &'static str,
    prompt: &'static str,
    icon: IconName,
}

const STARTER_PROMPTS: &[StarterPrompt] = &[
    StarterPrompt {
        title: "Explain speculative decoding",
        subtitle: "How draft verification speeds up tokens",
        prompt: "Explain how speculative decoding accelerates LLM inference without changing the output distribution.",
        icon: IconName::Zap,
    },
    StarterPrompt {
        title: "Write an idiomatic Rust parser",
        subtitle: "Zero-copy SSE framing with unit tests",
        prompt: "Write a clean, idiomatic Rust function to parse Server-Sent Events (SSE) frames with unit tests.",
        icon: IconName::Code,
    },
    StarterPrompt {
        title: "Compare KV cache quantization",
        subtitle: "FP16 vs Q8 vs Q4 memory & quality",
        prompt: "Compare KV cache quantization choices (FP16, Q8, Q4) in terms of VRAM footprint, bandwidth, and quality.",
        icon: IconName::Cpu,
    },
    StarterPrompt {
        title: "Diagnose decode bottlenecks",
        subtitle: "Memory bandwidth vs compute roofline",
        prompt: "Walk me through diagnosing whether LLM token generation is memory-bandwidth bound or compute bound on a modern GPU.",
        icon: IconName::Flame,
    },
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallCard {
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone)]
struct DeletedChatUndo {
    index: usize,
    chat: SavedChat,
    was_active: bool,
    prev_messages: Vec<ChatMessage>,
}

#[derive(Default)]
struct ThinkTiming {
    stream_id: u64,
    started_at: Option<Instant>,
    finished_s: Option<f64>,
}

#[derive(Default)]
struct ChatLocalUi {
    sidebar_initialized: bool,
    bitmap_cache: HashMap<(u64, usize), Option<Bitmap>>,
    recent_cache: HashMap<String, RecentRequest>,
    editing_turn: Option<(usize, String)>,
    seed_draft: String,
    seed_synced: Option<u64>,
    seed_error: bool,
    params_dirty: bool,
    undo_deleted: Option<DeletedChatUndo>,
    /// Per `(chat_scope, msg_idx, think_idx)` -> `(is_open, user_overrode)`.
    think_open: HashMap<(String, usize, usize), (bool, bool)>,
    /// Recorded reasoning durations for completed messages in this session.
    think_durations: HashMap<(String, usize), f64>,
    active_think: ThinkTiming,
    paste_seq: u64,
}

thread_local! {
    static CHAT_LOCAL: RefCell<ChatLocalUi> = RefCell::new(ChatLocalUi::default());
}

enum ChatAction {
    NewChat,
    ClearChat,
    OpenChat(String),
    DeleteChat(String),
    ClearAllChats,
    SendDraft,
    SendPrompt(String),
    StopStream,
    EditSave(usize, String),
    Regenerate(usize),
    DeleteMessage(usize),
    RemoveAttachment(usize),
    ResetParams,
    GoToModelLibrary,
    GoToModelCurrent,
}

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let avail_w = ui.available_width();

    // 1. Handle Undo-Delete toast action first.
    if ui.action(ChatToastAction::UndoDeleteChat) {
        let restore = CHAT_LOCAL.with(|cell| cell.borrow_mut().undo_deleted.take());
        if let Some(undo) = restore {
            let insert_at = undo.index.min(state.chat.chats.len());
            let chat_id = undo.chat.id.clone();
            state.chat.chats.insert(insert_at, undo.chat);
            if undo.was_active && state.chat.messages.is_empty() {
                state.chat.active_chat_id = Some(chat_id);
                state.chat.messages = undo.prev_messages;
            }
            state.persist_store();
            ui.toast(t(lang, "Conversation restored")).success();
        }
    }

    // 2. One-time responsive initialization of the left conversation sidebar.
    CHAT_LOCAL.with(|cell| {
        let mut local = cell.borrow_mut();
        if !local.sidebar_initialized {
            local.sidebar_initialized = true;
            if avail_w >= 900.0 {
                state.chat.history_open = true;
            }
        }
        if state.chat.messages.is_empty()
            || local
                .editing_turn
                .as_ref()
                .is_some_and(|(idx, _)| *idx >= state.chat.messages.len())
        {
            local.editing_turn = None;
        }
        // Cache telemetry recent entries by id so finished turn footers persist
        // even after the server's 40-item ring buffer advances.
        if let Some(tm) = &state.telemetry {
            for r in &tm.recent {
                if let Some(ref id) = r.id
                    && !id.is_empty()
                {
                    if local.recent_cache.len() >= MAX_RECENT_CACHE
                        && !local.recent_cache.contains_key(id)
                    {
                        local.recent_cache.clear();
                    }
                    local.recent_cache.insert(id.clone(), r.clone());
                }
            }
        }
        // Track live thinking duration while streaming.
        update_think_timing(&mut local, state);

        // Keep seed text draft aligned with ChatParams::seed.
        if local.seed_synced != state.chat.params.seed && !local.seed_error {
            local.seed_synced = state.chat.params.seed;
            local.seed_draft = state
                .chat
                .params
                .seed
                .map(|s| s.to_string())
                .unwrap_or_default();
        }
    });

    // 3. Poll native file dialog & dropped files BEFORE calling `&mut ui` (Gotcha #1).
    let picked_files: Option<Vec<PathBuf>> = ui
        .file_dialog_result(ATTACH_DIALOG_KEY)
        .map(|paths| paths.to_vec());
    let dropped_files: Vec<PathBuf> = ui.dropped_files().to_vec();
    let files_hovering = ui.files_hovering();

    if let Some(paths) = picked_files {
        attach_image_paths(state, &paths);
    }
    if !dropped_files.is_empty() && !state.chat.streaming {
        attach_image_paths(state, &dropped_files);
    }

    // 4. Snapshot model / telemetry info for this frame.
    let model_id = state
        .telemetry
        .as_ref()
        .and_then(|tm| tm.model.id.clone())
        .filter(|s| !s.is_empty());
    let model_loaded = state
        .telemetry
        .as_ref()
        .is_some_and(|tm| tm.model.loaded && model_id.is_some());
    let has_vision = state
        .telemetry
        .as_ref()
        .is_some_and(|tm| tm.model.vision);
    let phase = display_phase(state.telemetry.as_ref());
    let can_send = !state.offline && model_loaded && !state.chat.streaming;

    let mut action: Option<ChatAction> = None;

    // 5. Full-height 3-pane responsive layout.
    ui.row()
        .fill()
        .gap(12)
        .items_stretch()
        .children(|ui| {
            // Pane 1: Left Collapsible Conversation Sidebar (~224px)
            if state.chat.history_open {
                render_history_sidebar(ui, state, palette, &mut action);
            }

            // Pane 2: Center Transcript + Composer (fills remaining width & full height)
            render_center_pane(
                ui,
                state,
                palette,
                model_id.as_deref(),
                model_loaded,
                has_vision,
                phase,
                can_send,
                files_hovering,
                avail_w,
                &mut action,
            );

            // Pane 3: Right Collapsible Parameters Drawer (~268px)
            if state.chat.params_open {
                render_params_drawer(ui, state, palette, &mut action);
            }
        });

    // 6. Flush debounced parameter persistence when pointer is released.
    let should_persist_params = CHAT_LOCAL.with(|cell| {
        let mut local = cell.borrow_mut();
        if local.params_dirty && !ui.input().down {
            local.params_dirty = false;
            true
        } else {
            false
        }
    });
    if should_persist_params {
        state.persist_store();
    }

    // 7. Execute deferred state-mutating action cleanly outside widget borrows.
    if let Some(act) = action {
        handle_chat_action(ui, state, act);
    }
}

// ============================================================================
// Left Pane: Collapsible Conversation History Sidebar
// ============================================================================

fn render_history_sidebar(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    palette: FlyxPalette,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let now_s = now_unix_s();
    let active_id = state.chat.active_chat_id.as_deref();

    ui.column()
        .w(LEFT_SIDEBAR_W)
        .h_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .overflow_hidden()
        .children(|ui| {
            // Top bar: + New Chat & Collapse toggle
            ui.row()
                .w_fill()
                .px(10)
                .py(8)
                .gap(6)
                .items_center()
                .children(|ui| {
                    if ui
                        .button(t(lang, "New Chat"))
                        .primary()
                        .small()
                        .icon(IconName::Plus)
                        .w_fill()
                        .clicked()
                    {
                        *action = Some(ChatAction::NewChat);
                    }
                    if ui
                        .button(t(lang, "Hide conversations"))
                        .ghost()
                        .small()
                        .icon(IconName::SidebarCollapsed)
                        .icon_only()
                        .tooltip(t(lang, "Collapse conversation list"))
                        .clicked()
                    {
                        state.chat.history_open = false;
                    }
                });

            ui.separator();

            // Saved conversation list
            ui.scroll().fill().children(|ui| {
                ui.column().w_fill().p(8).gap(4).children(|ui| {
                    if state.chat.chats.is_empty() {
                        ui.column()
                            .w_fill()
                            .py(24)
                            .px(8)
                            .gap(6)
                            .items_center()
                            .children(|ui| {
                                ui.icon(IconName::MessageSquare)
                                    .size(20)
                                    .text_color(palette.faint);
                                ui.text(t(lang, "No saved conversations yet."))
                                    .text_sm()
                                    .muted()
                                    .w_fill();
                            });
                    } else {
                        for chat in &state.chat.chats {
                            let is_active = active_id == Some(chat.id.as_str());
                            let chat_id_open = chat.id.clone();
                            let chat_id_del = chat.id.clone();
                            let display_title = if chat.title == "[Image]" {
                                t(lang, "[Image]").into_owned()
                            } else {
                                truncate_chat_title(&chat.title, 54)
                            };
                            let msg_count = chat.msgs.len();
                            let msg_word = if msg_count == 1 {
                                t(lang, "message")
                            } else {
                                t(lang, "messages")
                            };
                            let age = ago((chat.at as f64) / 1000.0, now_s);
                            let meta = if age.is_empty() {
                                format!("{msg_count} {msg_word}")
                            } else {
                                format!("{msg_count} {msg_word} · {age}")
                            };

                            ui.key(("chat-hist", &chat.id), |ui| {
                                let row_bg = if is_active {
                                    palette.primary_soft
                                } else {
                                    palette.surface
                                };
                                let row_border = if is_active {
                                    palette.accent.alpha(0.35)
                                } else {
                                    palette.border.alpha(0.0)
                                };

                                ui.row()
                                    .w_fill()
                                    .px(8)
                                    .py(6)
                                    .gap(4)
                                    .bg(row_bg)
                                    .border(1, row_border)
                                    .rounded(6)
                                    .items_center()
                                    .hover(|s| {
                                        if is_active {
                                            s.bg(palette.primary_soft)
                                        } else {
                                            s.bg(palette.surface_2)
                                        }
                                    })
                                    .children(|ui| {
                                        let (_, open_resp) = ui
                                            .column()
                                            .w_fill()
                                            .gap(2)
                                            .children_with_response(|ui| {
                                                ui.text(&display_title)
                                                    .text_size(13.0)
                                                    .when(is_active, |el| el.font_semibold())
                                                    .truncate()
                                                    .w_fill();
                                                ui.text(&meta)
                                                    .text_size(11.0)
                                                    .muted()
                                                    .truncate()
                                                    .w_fill();
                                            });
                                        if open_resp.clicked() {
                                            *action = Some(ChatAction::OpenChat(chat_id_open));
                                        }

                                        if ui
                                            .button(t(lang, "Delete"))
                                            .ghost()
                                            .small()
                                            .icon(IconName::Close)
                                            .icon_only()
                                            .tooltip(t(lang, "Delete conversation"))
                                            .clicked()
                                        {
                                            *action = Some(ChatAction::DeleteChat(chat_id_del));
                                        }
                                    });
                            });
                        }
                    }
                });
            });

            // Footer: conversation count + Delete all
            if !state.chat.chats.is_empty() {
                ui.separator();
                ui.row()
                    .w_fill()
                    .px(10)
                    .py(6)
                    .justify_between()
                    .items_center()
                    .children(|ui| {
                        ui.text(format!(
                            "{} {}",
                            state.chat.chats.len(),
                            if state.chat.chats.len() == 1 {
                                t(lang, "chat")
                            } else {
                                t(lang, "chats")
                            }
                        ))
                        .text_size(11.5)
                        .muted();
                        if ui
                            .button(t(lang, "Delete all"))
                            .ghost()
                            .small()
                            .disabled(state.chat.streaming)
                            .clicked()
                        {
                            *action = Some(ChatAction::ClearAllChats);
                        }
                    });
            }
        });
}

// ============================================================================
// Center Pane: Mini-bar + Transcript + Multimodal Composer
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn render_center_pane(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    palette: FlyxPalette,
    model_id: Option<&str>,
    model_loaded: bool,
    has_vision: bool,
    phase: DisplayPhase,
    can_send: bool,
    files_hovering: bool,
    avail_w: f32,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let active_title = active_conversation_title(state, lang);
    let has_custom_params = has_non_default_params(&state.chat.params);

    ui.column()
        .fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .overflow_hidden()
        .children(|ui| {
            // 1. Top mini-bar
            ui.row()
                .w_fill()
                .px(14)
                .py(8)
                .gap(8)
                .items_center()
                .children(|ui| {
                    if !state.chat.history_open {
                        if ui
                            .button(t(lang, "Conversations"))
                            .ghost()
                            .small()
                            .icon(IconName::History)
                            .icon_only()
                            .tooltip(t(lang, "Show conversations"))
                            .clicked()
                        {
                            state.chat.history_open = true;
                            if avail_w < 860.0 {
                                state.chat.params_open = false;
                            }
                        }
                        if ui
                            .button(t(lang, "New Chat"))
                            .ghost()
                            .small()
                            .icon(IconName::Plus)
                            .icon_only()
                            .tooltip(t(lang, "New chat"))
                            .clicked()
                        {
                            *action = Some(ChatAction::NewChat);
                        }
                    }

                    // Current conversation title
                    ui.column().w_fill().gap(1).children(|ui| {
                        ui.text(&active_title)
                            .font_semibold()
                            .text_size(14.0)
                            .truncate()
                            .w_fill();
                    });

                    // Active model indicator pill
                    if model_loaded
                        && let Some(mid) = model_id
                    {
                        ui.row()
                            .px(8)
                            .py(3)
                            .gap(6)
                            .bg(palette.bg)
                            .border(1, palette.border)
                            .rounded(5)
                            .items_center()
                            .children(|ui| {
                                let dot = if state.chat.streaming {
                                    palette.jade
                                } else {
                                    palette.ok
                                };
                                ui.canvas(7, 7).pointer_events_none().paint(move |p| {
                                    p.rounded(Rect::new(0.0, 0.0, 7.0, 7.0), 3.5, dot);
                                });
                                ui.text(mid).text_size(12.0).mono().truncate();
                                if has_vision {
                                    ui.icon(IconName::Image)
                                        .size(12)
                                        .text_color(palette.info)
                                        .tooltip(t(lang, "Vision enabled"));
                                }
                            });
                    } else if phase.is_busy_load() {
                        if ui
                            .button(t(lang, phase.label()))
                            .outline()
                            .small()
                            .icon(IconName::Loader)
                            .clicked()
                        {
                            *action = Some(ChatAction::GoToModelCurrent);
                        }
                    } else {
                        ui.badge(t(lang, "No model")).warning();
                        if ui
                            .button(t(lang, "Go to Model"))
                            .outline()
                            .small()
                            .icon(IconName::Layers)
                            .clicked()
                        {
                            *action = Some(ChatAction::GoToModelLibrary);
                        }
                    }

                    // Clear Chat button
                    if ui
                        .button(t(lang, "Clear"))
                        .ghost()
                        .small()
                        .icon(IconName::Trash)
                        .disabled(state.chat.messages.is_empty() && !state.chat.streaming)
                        .tooltip(t(lang, "Clear current conversation"))
                        .clicked()
                    {
                        *action = Some(ChatAction::ClearChat);
                    }

                    // Parameters drawer toggle button
                    let params_label = if has_custom_params {
                        format!("{} •", t(lang, "Parameters"))
                    } else {
                        t(lang, "Parameters").into_owned()
                    };
                    let params_btn = if state.chat.params_open {
                        ui.button(params_label)
                            .outline()
                            .small()
                            .icon(IconName::Settings)
                    } else {
                        ui.button(params_label)
                            .ghost()
                            .small()
                            .icon(IconName::Settings)
                    };
                    if params_btn
                        .tooltip(t(lang, "Toggle sampling parameters drawer"))
                        .clicked()
                    {
                        state.chat.params_open = !state.chat.params_open;
                        if state.chat.params_open && avail_w < 860.0 {
                            state.chat.history_open = false;
                        }
                    }
                });

            ui.separator();

            // 2. Contextual No-Model Banner & Compact Status/Hint Strip
            if !model_loaded && !phase.is_busy_load() && !state.offline {
                ui.row()
                    .w_fill()
                    .px(14)
                    .py(8)
                    .gap(10)
                    .bg(palette.hint_warn_bg())
                    .items_center()
                    .children(|ui| {
                        ui.icon(IconName::Warning).size(16).text_color(palette.warn);
                        ui.text(t(
                            lang,
                            "No model loaded — Go to Model to load a checkpoint before chatting.",
                        ))
                        .text_sm()
                        .w_fill();
                        if ui
                            .button(t(lang, "Go to Model"))
                            .primary()
                            .small()
                            .icon(IconName::ArrowRight)
                            .clicked()
                        {
                            *action = Some(ChatAction::GoToModelLibrary);
                        }
                    });
                ui.separator();
            } else if let Some(hint_strip) = build_chat_hint_strip(state, lang) {
                ui.row()
                    .w_fill()
                    .px(14)
                    .py(5)
                    .gap(12)
                    .bg(palette.bg)
                    .items_center()
                    .children(|ui| {
                        ui.text(hint_strip)
                            .text_size(11.5)
                            .mono()
                            .muted()
                            .truncate()
                            .w_fill();
                    });
                ui.separator();
            }

            // 3. Scrollable Conversation Transcript (`stick_to_end`!)
            let scope_key = state
                .chat
                .active_chat_id
                .clone()
                .unwrap_or_else(|| "unsaved".to_owned());

            ui.scroll()
                .fill()
                .stick_to_end()
                .children(|ui| {
                    ui.column()
                        .w_fill()
                        .items_center()
                        .px(16)
                        .py(16)
                        .children(|ui| {
                            ui.column().w_fill().max_w(800).gap(16).children(|ui| {
                                if state.chat.messages.is_empty() {
                                    render_empty_hero(
                                        ui,
                                        lang,
                                        palette,
                                        model_id,
                                        model_loaded,
                                        has_vision,
                                        action,
                                    );
                                } else {
                                    let total_msgs = state.chat.messages.len();
                                    let last_asst_idx = state
                                        .chat
                                        .messages
                                        .iter()
                                        .rposition(|m| m.role == "assistant");

                                    for idx in 0..total_msgs {
                                        let is_last = idx + 1 == total_msgs;
                                        let is_last_asst = last_asst_idx == Some(idx);
                                        let is_streaming_this = state.chat.streaming && is_last;

                                        ui.key(("chat-msg", &scope_key, idx), |ui| {
                                            let role_is_user =
                                                state.chat.messages[idx].role == "user";
                                            if role_is_user {
                                                render_user_bubble(
                                                    ui,
                                                    state,
                                                    palette,
                                                    idx,
                                                    can_send,
                                                    action,
                                                );
                                            } else {
                                                render_assistant_bubble(
                                                    ui,
                                                    state,
                                                    palette,
                                                    &scope_key,
                                                    idx,
                                                    is_streaming_this,
                                                    is_last_asst,
                                                    can_send,
                                                    action,
                                                );
                                            }
                                        });
                                    }
                                }
                            });
                        });
                });

            ui.separator();

            // 4. Bottom Multimodal IME-safe Composer
            render_composer(
                ui,
                state,
                palette,
                has_vision,
                can_send,
                files_hovering,
                action,
            );
        });
}

fn render_empty_hero(
    ui: &mut Ui<'_>,
    lang: Lang,
    palette: FlyxPalette,
    model_id: Option<&str>,
    model_loaded: bool,
    has_vision: bool,
    action: &mut Option<ChatAction>,
) {
    ui.column()
        .w_fill()
        .py(28)
        .gap(18)
        .items_center()
        .children(|ui| {
            ui.column()
                .w_fill()
                .gap(8)
                .items_center()
                .children(|ui| {
                    ui.row()
                        .size(44, 44)
                        .bg(palette.primary_soft)
                        .border(1, palette.accent.alpha(0.3))
                        .rounded(12)
                        .center()
                        .children(|ui| {
                            ui.icon(IconName::Sparkle)
                                .size(22)
                                .text_color(palette.accent);
                        });
                    let heading = match model_id {
                        Some(id) if model_loaded => format!("{} {id}", t(lang, "Chat with")),
                        _ => t(lang, "Start a conversation").into_owned(),
                    };
                    ui.title(heading);
                    let sub = if has_vision {
                        t(
                            lang,
                            "Stream replies from POST /v1/chat/completions. Attach, paste, or drop images anytime.",
                        )
                    } else {
                        t(
                            lang,
                            "Talk to the served model. Replies stream from POST /v1/chat/completions with live speed metrics.",
                        )
                    };
                    ui.text(sub).muted().text_align(cpui::Align::Center).w_fill();
                });

            // 4 Clickable starter prompt chips
            ui.grid_cols(2).w_fill().gap(10).children(|ui| {
                for (chip_idx, chip) in STARTER_PROMPTS.iter().enumerate() {
                    ui.key(("chat-starter", chip_idx), |ui| {
                        let (_, resp) = ui
                            .column()
                            .w_fill()
                            .p(12)
                            .gap(4)
                            .bg(palette.bg)
                            .border(1, palette.border)
                            .rounded(8)
                            .hover(|s| s.bg(palette.surface_2).border(1, palette.accent.alpha(0.5)))
                            .children_with_response(|ui| {
                                ui.row().w_fill().gap(6).items_center().children(|ui| {
                                    ui.icon(chip.icon).size(15).text_color(palette.accent);
                                    ui.text(t(lang, chip.title))
                                        .font_semibold()
                                        .text_size(13.0)
                                        .truncate()
                                        .w_fill();
                                });
                                ui.text(t(lang, chip.subtitle))
                                    .text_sm()
                                    .muted()
                                    .w_fill();
                            });
                        if resp.clicked() {
                            *action = Some(ChatAction::SendPrompt(chip.prompt.to_owned()));
                        }
                    });
                }
            });
        });
}

// ============================================================================
// Message Bubbles: User & Assistant
// ============================================================================

fn render_user_bubble(
    ui: &mut Ui<'_>,
    state: &AppState,
    palette: FlyxPalette,
    idx: usize,
    can_send: bool,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let msg = &state.chat.messages[idx];

    let is_editing = CHAT_LOCAL.with(|cell| {
        cell.borrow()
            .editing_turn
            .as_ref()
            .is_some_and(|(edit_idx, _)| *edit_idx == idx)
    });

    ui.row().w_fill().justify_end().children(|ui| {
        ui.column()
            .w_fill()
            .max_w(640)
            .gap(6)
            .items_end()
            .children(|ui| {
                ui.column()
                    .w_fill()
                    .p(12)
                    .gap(8)
                    .bg(palette.primary_soft)
                    .border(1, palette.border)
                    .rounded_tl(10)
                    .rounded_tr(10)
                    .rounded_bl(10)
                    .rounded_br(3)
                    .children(|ui| {
                        // Attached Vision image thumbnails (lazy cached cpui::Bitmap!)
                        if !msg.attachments.is_empty() {
                            ui.flow().w_fill().gap(8).children(|ui| {
                                for (att_idx, att) in msg.attachments.iter().enumerate() {
                                    ui.key(("u-att", idx, att_idx), |ui| {
                                        render_attachment_thumbnail(ui, att, palette, 220.0, 160.0);
                                    });
                                }
                            });
                        } else if msg.image_count > 0 {
                            let label = if msg.image_count == 1 {
                                t(lang, "[1 image attached]").into_owned()
                            } else {
                                format!("[{} {}]", msg.image_count, t(lang, "images attached"))
                            };
                            ui.row()
                                .px(8)
                                .py(4)
                                .gap(6)
                                .bg(palette.surface)
                                .border(1, palette.border)
                                .rounded(5)
                                .items_center()
                                .children(|ui| {
                                    ui.icon(IconName::Image)
                                        .size(13)
                                        .text_color(palette.muted);
                                    ui.text(label).text_sm().mono().muted();
                                });
                        }

                        // Text body or inline edit box
                        if is_editing {
                            let mut edit_buf = CHAT_LOCAL.with(|cell| {
                                cell.borrow()
                                    .editing_turn
                                    .as_ref()
                                    .map(|(_, s)| s.clone())
                                    .unwrap_or_default()
                            });
                            let mut save_edit = false;
                            let mut cancel_edit = false;

                            ui.textarea(&mut edit_buf)
                                .multiline(2)
                                .max_rows(8)
                                .w_fill();

                            ui.row().w_fill().justify_end().gap(6).children(|ui| {
                                if ui.button(t(lang, "Cancel")).ghost().small().clicked() {
                                    cancel_edit = true;
                                }
                                let can_commit = can_send
                                    && (!edit_buf.trim().is_empty() || !msg.attachments.is_empty());
                                if ui
                                    .button(t(lang, "Save & Resend"))
                                    .primary()
                                    .small()
                                    .icon(IconName::Send)
                                    .disabled(!can_commit)
                                    .clicked()
                                {
                                    save_edit = true;
                                }
                            });

                            if cancel_edit {
                                CHAT_LOCAL.with(|cell| {
                                    cell.borrow_mut().editing_turn = None;
                                });
                            } else if save_edit {
                                let final_text = edit_buf.trim().to_owned();
                                CHAT_LOCAL.with(|cell| {
                                    cell.borrow_mut().editing_turn = None;
                                });
                                *action = Some(ChatAction::EditSave(idx, final_text));
                            } else {
                                CHAT_LOCAL.with(|cell| {
                                    if let Some((_, ref mut buf)) = cell.borrow_mut().editing_turn {
                                        *buf = edit_buf;
                                    }
                                });
                            }
                        } else if !msg.content.is_empty() {
                            ui.text(&msg.content)
                                .text_size(14.0)
                                .w_fill()
                                .selectable();
                        }
                    });

                // Subtle action row below user bubble
                if !is_editing {
                    ui.row().gap(4).items_center().children(|ui| {
                        if ui
                            .button(t(lang, "Edit & Resend"))
                            .ghost()
                            .small()
                            .icon(IconName::Edit)
                            .disabled(state.chat.streaming)
                            .clicked()
                        {
                            let initial = msg.content.clone();
                            CHAT_LOCAL.with(|cell| {
                                cell.borrow_mut().editing_turn = Some((idx, initial));
                            });
                        }
                        if !msg.content.is_empty()
                            && ui
                                .button(t(lang, "Copy"))
                                .ghost()
                                .small()
                                .icon(IconName::Copy)
                                .clicked()
                        {
                            ui.copy_text(&msg.content);
                            ui.toast(t(lang, "Copied"));
                        }
                        if ui
                            .button(t(lang, "Delete"))
                            .ghost()
                            .small()
                            .icon(IconName::Trash)
                            .icon_only()
                            .disabled(state.chat.streaming)
                            .tooltip(t(lang, "Delete message"))
                            .clicked()
                        {
                            *action = Some(ChatAction::DeleteMessage(idx));
                        }
                    });
                }
            });
    });
}

#[allow(clippy::too_many_arguments)]
fn render_assistant_bubble(
    ui: &mut Ui<'_>,
    state: &AppState,
    palette: FlyxPalette,
    scope_key: &str,
    idx: usize,
    is_streaming_this: bool,
    is_last_asst: bool,
    can_send: bool,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let msg = &state.chat.messages[idx];
    let model_name = msg.model.as_deref().unwrap_or("Assistant");

    // Gather tool calls from matched request log entry OR inline `<tool_call>` blocks.
    let logged_calls = msg.id.as_deref().and_then(|id| {
        state
            .requests
            .entries
            .iter()
            .find(|e| e.id == id && !e.tool_calls.is_empty())
            .map(|e| e.tool_calls.as_slice())
    });
    let (cleaned_content, tool_calls) = collect_tool_calls(&msg.content, logged_calls);

    // Parse thinking + Markdown blocks via `crate::markdown::parse_assistant_message`.
    let reasoning_opt = (!msg.thinking.is_empty()).then_some(msg.thinking.as_str());
    let blocks = parse_assistant_message(&cleaned_content, reasoning_opt, is_streaming_this);

    let mut think_blocks: Vec<(&str, usize, bool)> = Vec::new();
    let mut md_blocks: Vec<Block> = Vec::new();
    for blk in &blocks {
        match blk {
            Block::Think {
                content,
                char_count,
                complete,
            } => think_blocks.push((content.as_str(), *char_count, *complete)),
            other => md_blocks.push(other.clone()),
        }
    }

    let live_think_secs = CHAT_LOCAL.with(|cell| {
        let local = cell.borrow();
        if is_streaming_this && local.active_think.stream_id == state.chat.active_stream_id {
            local
                .active_think
                .finished_s
                .or_else(|| local.active_think.started_at.map(|t0| t0.elapsed().as_secs_f64()))
        } else {
            local
                .think_durations
                .get(&(scope_key.to_owned(), idx))
                .copied()
        }
    });

    ui.row().w_fill().gap(10).items_start().children(|ui| {
        // Circular FLYX assistant avatar
        ui.row()
            .size(28, 28)
            .bg(palette.primary)
            .rounded_full()
            .center()
            .children(|ui| {
                ui.text("x")
                    .font_bold()
                    .text_size(13.0)
                    .text_color(palette.on_primary);
            });

        ui.column().w_fill().gap(8).children(|ui| {
            // Header row: model name + streaming status pill
            ui.row().w_fill().gap(8).items_center().children(|ui| {
                ui.text(model_name).font_semibold().text_size(13.0);
                if is_streaming_this {
                    let is_thinking_now = think_blocks.iter().any(|(_, _, done)| !done);
                    ui.badge(if is_thinking_now {
                        t(lang, "Thinking…")
                    } else {
                        t(lang, "Streaming")
                    })
                    .primary();
                } else if msg.stopped {
                    ui.badge(t(lang, "Stopped")).warning();
                }
            });

            // 1. Thinking / Reasoning collapsible blocks (auto-expanded while streaming!)
            for (t_idx, (think_text, char_count, complete)) in think_blocks.iter().enumerate() {
                ui.key(("think", scope_key, idx, t_idx), |ui| {
                    let header = if !complete {
                        match live_think_secs.filter(|&s| s >= 0.1) {
                            Some(s) => format!("{} ({})", t(lang, "Thinking…"), secs(Some(s))),
                            None => t(lang, "Thinking…").into_owned(),
                        }
                    } else if let Some(dur) = live_think_secs.filter(|&s| s > 0.0) {
                        format!(
                            "{} {} · {} {}",
                            t(lang, "Thought for"),
                            secs(Some(dur)),
                            fmt_u64(*char_count as u64),
                            t(lang, "chars")
                        )
                    } else {
                        format!(
                            "{} · {} {}",
                            t(lang, "Reasoning"),
                            fmt_u64(*char_count as u64),
                            t(lang, "chars")
                        )
                    };

                    let key = (scope_key.to_owned(), idx, t_idx);
                    let mut is_open = CHAT_LOCAL.with(|cell| {
                        let local = cell.borrow();
                        match local.think_open.get(&key) {
                            Some(&(open, true)) => open,
                            _ => !complete,
                        }
                    });
                    let prev_open = is_open;

                    let rail_col = if !complete {
                        palette.accent
                    } else {
                        palette.border
                    };

                    ui.column()
                        .w_fill()
                        .px(10)
                        .py(6)
                        .bg(palette.bg)
                        .border(1, palette.border)
                        .rounded(6)
                        .children(|ui| {
                            ui.collapsible(header).open(&mut is_open).children(|ui| {
                                ui.row()
                                    .w_fill()
                                    .pt(4)
                                    .gap(10)
                                    .items_stretch()
                                    .children(|ui| {
                                        ui.column()
                                            .w(2)
                                            .h_fill()
                                            .bg(rail_col)
                                            .children(|_| {});
                                        ui.column().w_fill().py(2).children(|ui| {
                                            ui.text(*think_text)
                                                .mono()
                                                .text_sm()
                                                .muted()
                                                .w_fill()
                                                .selectable();
                                        });
                                    });
                            });
                        });

                    if is_open != prev_open {
                        CHAT_LOCAL.with(|cell| {
                            cell.borrow_mut().think_open.insert(key, (is_open, true));
                        });
                    }
                });
            }

            // 2. Markdown response body (via shared components::markdown_view)
            if !md_blocks.is_empty() {
                render_blocks(ui, lang, &md_blocks);
            }

            // 3. Structured Tool Calls cards (when non-empty)
            if !tool_calls.is_empty() {
                ui.column().w_fill().gap(8).children(|ui| {
                    for (tc_idx, tc) in tool_calls.iter().enumerate() {
                        ui.key(("tc", scope_key, idx, tc_idx), |ui| {
                            render_tool_call_card(ui, lang, palette, tc);
                        });
                    }
                });
            }

            // 4. Live streaming cursor & live engine speed readout
            if is_streaming_this {
                render_live_streaming_line(ui, state, palette, msg);
            }

            // 5. Error banner if this turn failed
            if let Some(ref err_msg) = msg.error {
                ui.row()
                    .w_fill()
                    .px(10)
                    .py(8)
                    .gap(8)
                    .bg(palette.bad_bg())
                    .border(1, palette.hint_bad_border())
                    .rounded(6)
                    .items_center()
                    .children(|ui| {
                        ui.icon(IconName::Alert).size(15).text_color(palette.bad);
                        ui.text(format!("{}: {err_msg}", t(lang, "Error")))
                            .text_sm()
                            .text_color(palette.bad)
                            .w_fill()
                            .selectable();
                    });
            }

            // 6. Per-turn Performance Footer + Message Actions
            if !is_streaming_this {
                render_assistant_footer(
                    ui,
                    state,
                    palette,
                    msg,
                    idx,
                    is_last_asst,
                    can_send,
                    action,
                );
            }
        });
    });
}

fn render_tool_call_card(
    ui: &mut Ui<'_>,
    lang: Lang,
    palette: FlyxPalette,
    tc: &ToolCallCard,
) {
    ui.column()
        .w_fill()
        .bg(palette.bg)
        .border(1, palette.border)
        .rounded(6)
        .overflow_hidden()
        .children(|ui| {
            ui.row()
                .w_fill()
                .px(10)
                .py(5)
                .gap(8)
                .bg(palette.surface_2)
                .items_center()
                .children(|ui| {
                    ui.icon(IconName::Wrench).size(14).text_color(palette.info);
                    ui.text(&tc.name).mono().font_semibold().text_size(12.5);
                    if let Some(ref call_id) = tc.id {
                        ui.text(call_id).mono().text_size(11.0).muted().truncate();
                    }
                    ui.spacer();
                    if ui
                        .button(t(lang, "Copy"))
                        .ghost()
                        .small()
                        .icon(IconName::Copy)
                        .clicked()
                    {
                        ui.copy_text(&tc.arguments);
                        ui.toast(t(lang, "Copied"));
                    }
                });
            ui.column().w_fill().p(10).children(|ui| {
                ui.text(&tc.arguments)
                    .mono()
                    .text_size(12.0)
                    .w_fill()
                    .selectable();
            });
        });
}

fn render_live_streaming_line(
    ui: &mut Ui<'_>,
    state: &AppState,
    palette: FlyxPalette,
    msg: &ChatMessage,
) {
    let lang = state.lang;
    let live_text = format_live_stream_status(state.telemetry.as_ref(), msg, lang);

    ui.row().w_fill().gap(8).items_center().children(|ui| {
        ui.spinner().size(13);
        ui.canvas(7, 7).pointer_events_none().paint(move |p| {
            p.rounded(Rect::new(0.0, 0.0, 7.0, 7.0), 3.5, palette.jade);
        });
        ui.text(live_text)
            .text_sm()
            .mono()
            .muted()
            .tabular_nums(true)
            .w_fill();
    });
}

#[allow(clippy::too_many_arguments)]
fn render_assistant_footer(
    ui: &mut Ui<'_>,
    state: &AppState,
    palette: FlyxPalette,
    msg: &ChatMessage,
    idx: usize,
    is_last_asst: bool,
    can_send: bool,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let matched_recent = msg.id.as_deref().and_then(|id| {
        state
            .telemetry
            .as_ref()
            .and_then(|tm| tm.recent.iter().find(|r| r.id.as_deref() == Some(id)))
            .cloned()
            .or_else(|| CHAT_LOCAL.with(|c| c.borrow().recent_cache.get(id).cloned()))
    });

    let metrics = build_perf_metrics(msg, matched_recent.as_ref());
    let img_cap: Option<ImageRows> = msg
        .usage
        .as_ref()
        .and_then(|u| u.images.clone())
        .or_else(|| matched_recent.as_ref().and_then(|r| r.images.clone()))
        .filter(|ir| ir.capped > 0);

    ui.column().w_fill().gap(4).children(|ui| {
        if !metrics.is_empty() {
            ui.text(metrics.join(" · "))
                .text_size(11.5)
                .mono()
                .muted()
                .tabular_nums(true)
                .w_fill();
        }

        if let Some(ir) = img_cap {
            ui.row().w_fill().gap(6).items_center().children(|ui| {
                ui.icon(IconName::Warning).size(13).text_color(palette.warn);
                ui.text(format!(
                    "{}: {} / {} {} ({}/{} {})",
                    t(lang, "Image tokens capped"),
                    fmt_u64(ir.tokens as u64),
                    fmt_u64(ir.tokens_uncapped as u64),
                    t(lang, "tok"),
                    ir.capped,
                    ir.count,
                    t(lang, "images")
                ))
                .text_size(11.5)
                .mono()
                .text_color(palette.warn)
                .w_fill();
            });
        }

        // Message actions: Copy raw Markdown, Regenerate (for last assistant turn), Delete
        ui.row().gap(4).items_center().children(|ui| {
            if !msg.content.is_empty()
                && ui
                    .button(t(lang, "Copy"))
                    .ghost()
                    .small()
                    .icon(IconName::Copy)
                    .tooltip(t(lang, "Copy raw Markdown"))
                    .clicked()
            {
                ui.copy_text(&msg.content);
                ui.toast(t(lang, "Copied"));
            }
            if is_last_asst
                && ui
                    .button(t(lang, "Regenerate"))
                    .ghost()
                    .small()
                    .icon(IconName::Refresh)
                    .disabled(!can_send)
                    .clicked()
            {
                *action = Some(ChatAction::Regenerate(idx));
            }
            if ui
                .button(t(lang, "Delete"))
                .ghost()
                .small()
                .icon(IconName::Trash)
                .icon_only()
                .disabled(state.chat.streaming)
                .tooltip(t(lang, "Delete turn"))
                .clicked()
            {
                *action = Some(ChatAction::DeleteMessage(idx));
            }
        });
    });
}

// ============================================================================
// Bottom Multimodal IME-Safe Composer
// ============================================================================

fn render_composer(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    palette: FlyxPalette,
    has_vision: bool,
    can_send: bool,
    files_hovering: bool,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let has_input = !state.chat.draft.trim().is_empty() || !state.chat.attachments.is_empty();
    let server_thinks = state
        .telemetry
        .as_ref()
        .and_then(|tm| tm.server.enable_thinking)
        .unwrap_or(true);
    let mut thinking_checked = state.chat.params.enable_thinking.unwrap_or(server_thinks);

    // IME-safe Enter-to-send vs Shift+Enter newline (Gotcha #2).
    let send_by_enter = state.chat.composer_focused
        && !ui.input().shift
        && ui.input().preedit.is_empty()
        && ui.take_key(Key::Enter);

    let editing_active = CHAT_LOCAL.with(|c| c.borrow().editing_turn.is_some());
    let paste_shortcut_unfocused = !state.chat.streaming
        && !state.chat.composer_focused
        && !editing_active
        && ui.shortcut_pressed(Shortcut::command('v'));

    let mut paste_from_button = false;
    let mut paste_from_shortcut = false;
    let mut trigger_open_dialog = false;

    ui.column()
        .w_fill()
        .items_center()
        .px(16)
        .py(12)
        .bg(palette.surface)
        .children(|ui| {
            let border_col = if files_hovering {
                palette.accent
            } else {
                palette.border
            };
            let border_w = if files_hovering { 2 } else { 1 };

            ui.column()
                .w_fill()
                .max_w(800)
                .p(10)
                .gap(8)
                .bg(palette.bg)
                .border(border_w, border_col)
                .rounded(10)
                .children(|ui| {
                    // Drag-and-drop visual cue
                    if files_hovering {
                        ui.row().w_fill().gap(6).items_center().children(|ui| {
                            ui.icon(IconName::Upload)
                                .size(14)
                                .text_color(palette.accent);
                            ui.text(t(lang, "Drop image files to attach"))
                                .text_sm()
                                .text_color(palette.accent);
                        });
                    }

                    // Attached image preview strip
                    if !state.chat.attachments.is_empty() {
                        ui.flow().w_fill().gap(8).children(|ui| {
                            for (att_idx, att) in state.chat.attachments.iter().enumerate() {
                                ui.key(("comp-att", att_idx, &att.name), |ui| {
                                    ui.row()
                                        .p(5)
                                        .gap(8)
                                        .bg(palette.surface)
                                        .border(1, palette.border)
                                        .rounded(6)
                                        .items_center()
                                        .children(|ui| {
                                            render_attachment_thumbnail(
                                                ui, att, palette, 52.0, 40.0,
                                            );
                                            ui.column().gap(1).max_w(130).children(|ui| {
                                                ui.text(&att.name)
                                                    .text_size(12.0)
                                                    .font_medium()
                                                    .truncate();
                                                ui.text(fmt_bytes_short(att.byte_len))
                                                    .text_size(10.5)
                                                    .mono()
                                                    .muted();
                                            });
                                            if ui
                                                .button(t(lang, "Remove"))
                                                .ghost()
                                                .small()
                                                .icon(IconName::Close)
                                                .icon_only()
                                                .tooltip(t(lang, "Remove image"))
                                                .clicked()
                                            {
                                                *action = Some(ChatAction::RemoveAttachment(att_idx));
                                            }
                                        });
                                });
                            }
                        });
                    }

                    // Helpful vision note or attachment error
                    if let Some(ref err) = state.chat.attachment_error {
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            ui.icon(IconName::Alert).size(14).text_color(palette.bad);
                            ui.text(err).text_sm().text_color(palette.bad).w_fill();
                        });
                    } else if !has_vision && !state.chat.attachments.is_empty() {
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            ui.icon(IconName::Info).size(14).text_color(palette.warn);
                            ui.text(t(lang, NO_VISION_NOTE))
                                .text_sm()
                                .text_color(palette.warn)
                                .w_fill();
                            if ui
                                .button(t(lang, "Model settings"))
                                .link()
                                .small()
                                .clicked()
                            {
                                *action = Some(ChatAction::GoToModelCurrent);
                            }
                        });
                    }

                    // Multiline auto-growing textarea
                    let placeholder = if has_vision {
                        t(
                            lang,
                            "Message FLYX, or paste / drop an image. Enter sends, Shift+Enter for a new line.",
                        )
                    } else {
                        t(
                            lang,
                            "Message FLYX. Enter sends, Shift+Enter for a new line.",
                        )
                    };
                    let composer_resp = ui
                        .textarea(&mut state.chat.draft)
                        .multiline(1)
                        .max_rows(6)
                        .placeholder(placeholder)
                        .w_fill()
                        .response();
                    state.chat.composer_focused = composer_resp.focused();

                    if (!state.chat.streaming && composer_resp.pasted()) || paste_shortcut_unfocused {
                        paste_from_shortcut = true;
                    }

                    // Composer action bar: Attach Image, Paste Image, Thinking quick toggle, Send / Stop
                    ui.row()
                        .w_fill()
                        .gap(8)
                        .items_center()
                        .children(|ui| {
                            let attach_tip = if has_vision {
                                t(lang, "Attach PNG, JPEG, or WebP images")
                            } else {
                                t(lang, NO_VISION_NOTE)
                            };
                            if ui
                                .button(t(lang, "Attach Image"))
                                .ghost()
                                .small()
                                .icon(IconName::Paperclip)
                                .disabled(state.chat.streaming)
                                .tooltip(attach_tip)
                                .clicked()
                            {
                                trigger_open_dialog = true;
                            }

                            if ui
                                .button(t(lang, "Paste Image"))
                                .ghost()
                                .small()
                                .icon(IconName::Clipboard)
                                .disabled(state.chat.streaming)
                                .tooltip(t(lang, "Paste image from clipboard (Ctrl+V)"))
                                .clicked()
                            {
                                paste_from_button = true;
                            }

                            if ui
                                .checkbox(&mut thinking_checked, t(lang, "Thinking"))
                                .changed()
                            {
                                state.chat.params.enable_thinking = Some(thinking_checked);
                                state.persist_store();
                            }

                            ui.spacer();

                            if state.chat.streaming {
                                if ui
                                    .button(t(lang, "Stop"))
                                    .danger()
                                    .small()
                                    .icon(IconName::Stop)
                                    .tooltip(t(lang, "Stop streaming reply"))
                                    .clicked()
                                {
                                    *action = Some(ChatAction::StopStream);
                                }
                            } else if ui
                                .button(t(lang, "Send"))
                                .primary()
                                .small()
                                .icon(IconName::Send)
                                .disabled(!can_send || !has_input)
                                .tooltip(t(lang, "Send message (Enter)"))
                                .clicked()
                            {
                                *action = Some(ChatAction::SendDraft);
                            }
                        });
                });
        });

    if trigger_open_dialog {
        ui.show_file_dialog(
            ATTACH_DIALOG_KEY,
            FileDialog::open_files()
                .title(t(lang, "Attach images"))
                .filter("Images", &["png", "jpg", "jpeg", "webp", "bmp", "gif"]),
        );
    }

    if paste_from_button || paste_from_shortcut {
        // Only called on explicit Paste button click or Ctrl+V paste event.
        if let Some(clip_img) = ui.clipboard_image() {
            attach_clipboard_image(state, clip_img);
            ui.toast(t(lang, "Image pasted")).success();
        } else if paste_from_button {
            ui.toast(t(lang, "No image in clipboard"));
        }
    }

    if send_by_enter && can_send && has_input {
        *action = Some(ChatAction::SendDraft);
    }
}

// ============================================================================
// Right Pane: Collapsible Parameters Drawer (~268px)
// ============================================================================

fn render_params_drawer(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    palette: FlyxPalette,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let server_thinks = state
        .telemetry
        .as_ref()
        .and_then(|tm| tm.server.enable_thinking)
        .unwrap_or(true);
    let thinking_active = state.chat.params.enable_thinking.unwrap_or(server_thinks);
    let has_images = !state.chat.attachments.is_empty();

    let resolved_defaults = state
        .telemetry
        .as_ref()
        .and_then(|tm| tm.sampling_defaults.as_ref())
        .map(|sd| pick_sampling_defaults(sd, thinking_active, has_images));

    let def_temp = resolved_defaults
        .map(|d| d.temperature.value)
        .filter(|v| v.is_finite())
        .unwrap_or(0.7);
    let def_top_p = resolved_defaults
        .map(|d| d.top_p.value)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.95);
    let def_top_k = resolved_defaults
        .map(|d| d.top_k.value.max(0))
        .unwrap_or(20);
    let def_pres = resolved_defaults
        .map(|d| d.presence_penalty.value)
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let def_freq = resolved_defaults
        .map(|d| d.frequency_penalty.value)
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let max_ctx_tokens = state
        .telemetry
        .as_ref()
        .and_then(|tm| tm.model.context)
        .unwrap_or(131_072)
        .max(4096);
    let profile_label = state
        .telemetry
        .as_ref()
        .and_then(|tm| tm.sampling_defaults.as_ref())
        .map(|sd| sd.thinking_profile.clone())
        .filter(|s| !s.is_empty());

    let mut mark_dirty = false;

    ui.column()
        .w(RIGHT_DRAWER_W)
        .h_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .overflow_hidden()
        .children(|ui| {
            // Drawer header
            ui.row()
                .w_fill()
                .px(12)
                .py(8)
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.row().gap(6).items_center().children(|ui| {
                        ui.icon(IconName::Settings)
                            .size(15)
                            .text_color(palette.muted);
                        ui.text(t(lang, "Parameters"))
                            .font_semibold()
                            .text_size(14.0);
                    });
                    if ui
                        .button(t(lang, "Close"))
                        .ghost()
                        .small()
                        .icon(IconName::Close)
                        .icon_only()
                        .tooltip(t(lang, "Close parameters drawer"))
                        .clicked()
                    {
                        state.chat.params_open = false;
                    }
                });

            ui.separator();

            ui.scroll().fill().children(|ui| {
                ui.column().w_fill().p(12).gap(14).children(|ui| {
                    // 1. Thinking / Reasoning toggle
                    ui.column().w_fill().gap(4).children(|ui| {
                        let mut th = thinking_active;
                        if ui
                            .switch(&mut th, t(lang, "Thinking / Reasoning"))
                            .changed()
                        {
                            state.chat.params.enable_thinking = Some(th);
                            mark_dirty = true;
                        }
                        let sub = match state.chat.params.enable_thinking {
                            None => format!(
                                "{} ({})",
                                t(lang, "Using server default"),
                                if server_thinks {
                                    t(lang, "on")
                                } else {
                                    t(lang, "off")
                                }
                            ),
                            Some(true) => t(lang, "Explicitly enabled for this chat").into_owned(),
                            Some(false) => {
                                t(lang, "Explicitly disabled for this chat").into_owned()
                            }
                        };
                        ui.text(sub).text_size(11.0).muted().w_fill();
                    });

                    ui.separator();

                    // 2. System Prompt
                    ui.column().w_fill().gap(4).children(|ui| {
                        ui.row()
                            .w_fill()
                            .justify_between()
                            .items_center()
                            .children(|ui| {
                                ui.text(t(lang, "System prompt"))
                                    .font_medium()
                                    .text_size(12.5);
                                if !state.chat.params.system_prompt.is_empty()
                                    && ui.button(t(lang, "Clear")).link().small().clicked()
                                {
                                    state.chat.params.system_prompt.clear();
                                    mark_dirty = true;
                                }
                            });
                        if ui
                            .textarea(&mut state.chat.params.system_prompt)
                            .multiline(3)
                            .max_rows(7)
                            .placeholder(t(lang, "Optional system instructions…"))
                            .w_fill()
                            .changed()
                        {
                            mark_dirty = true;
                        }
                    });

                    ui.separator();

                    // 3. Temperature (0.0 ..= 2.0)
                    {
                        let is_default = state.chat.params.temperature.is_none();
                        let mut val = state
                            .chat
                            .params
                            .temperature
                            .unwrap_or(def_temp)
                            .clamp(0.0, 2.0);
                        if render_float_param(
                            ui,
                            lang,
                            "Temperature",
                            &mut val,
                            0.0..=2.0,
                            0.05,
                            2,
                            is_default,
                        ) {
                            state.chat.params.temperature = Some(round_2(val));
                            mark_dirty = true;
                        }
                    }

                    // 4. Top-P (0.0 ..= 1.0)
                    {
                        let is_default = state.chat.params.top_p.is_none();
                        let mut val = state
                            .chat
                            .params
                            .top_p
                            .unwrap_or(def_top_p)
                            .clamp(0.0, 1.0);
                        if render_float_param(
                            ui,
                            lang,
                            "Top-P",
                            &mut val,
                            0.0..=1.0,
                            0.01,
                            2,
                            is_default,
                        ) {
                            state.chat.params.top_p = Some(round_2(val));
                            mark_dirty = true;
                        }
                    }

                    // 5. Top-K (0 = disabled / server default)
                    ui.column().w_fill().gap(4).children(|ui| {
                        let is_default = state.chat.params.top_k.is_none();
                        let mut top_k = state.chat.params.top_k.unwrap_or(def_top_k).clamp(0, 500);
                        param_label_row(
                            ui,
                            lang,
                            "Top-K",
                            if is_default {
                                Some(format!("default: {def_top_k}"))
                            } else {
                                None
                            },
                        );
                        if ui
                            .number_input(&mut top_k, 0..=500)
                            .step(1)
                            .small()
                            .w_fill()
                            .changed()
                        {
                            state.chat.params.top_k = Some(top_k);
                            mark_dirty = true;
                        }
                        ui.text(t(lang, "0 disables top-K filtering (greedy if Top-P = 0)"))
                            .text_size(10.5)
                            .muted()
                            .w_fill();
                    });

                    // 6. Max tokens (0 = model / context default)
                    ui.column().w_fill().gap(4).children(|ui| {
                        let mut max_tok = state.chat.params.max_tokens.unwrap_or(0);
                        param_label_row(
                            ui,
                            lang,
                            "Max tokens",
                            if max_tok == 0 {
                                Some(t(lang, "auto").into_owned())
                            } else {
                                None
                            },
                        );
                        if ui
                            .number_input(&mut max_tok, 0..=max_ctx_tokens)
                            .step(128)
                            .small()
                            .w_fill()
                            .changed()
                        {
                            state.chat.params.max_tokens = (max_tok > 0).then_some(max_tok);
                            mark_dirty = true;
                        }
                        ui.text(t(lang, "0 = model / context default"))
                            .text_size(10.5)
                            .muted()
                            .w_fill();
                    });

                    // 7. Seed (optional unsigned integer)
                    ui.column().w_fill().gap(4).children(|ui| {
                        let (mut seed_text, has_err) = CHAT_LOCAL.with(|cell| {
                            let local = cell.borrow();
                            (local.seed_draft.clone(), local.seed_error)
                        });
                        param_label_row(
                            ui,
                            lang,
                            "Seed",
                            state
                                .chat
                                .params
                                .seed
                                .is_none()
                                .then(|| t(lang, "random").into_owned()),
                        );
                        let resp = ui
                            .text_input(&mut seed_text)
                            .placeholder(t(lang, "Random (optional integer)"))
                            .small()
                            .clearable()
                            .w_fill()
                            .response();
                        if resp.changed() {
                            let trimmed = seed_text.trim();
                            if trimmed.is_empty() {
                                state.chat.params.seed = None;
                                CHAT_LOCAL.with(|cell| {
                                    let mut local = cell.borrow_mut();
                                    local.seed_draft.clear();
                                    local.seed_synced = None;
                                    local.seed_error = false;
                                });
                                mark_dirty = true;
                            } else if let Ok(parsed) = trimmed.parse::<u64>() {
                                state.chat.params.seed = Some(parsed);
                                CHAT_LOCAL.with(|cell| {
                                    let mut local = cell.borrow_mut();
                                    local.seed_draft = seed_text;
                                    local.seed_synced = Some(parsed);
                                    local.seed_error = false;
                                });
                                mark_dirty = true;
                            } else {
                                CHAT_LOCAL.with(|cell| {
                                    let mut local = cell.borrow_mut();
                                    local.seed_draft = seed_text;
                                    local.seed_error = true;
                                });
                            }
                        }
                        if has_err {
                            ui.text(t(lang, "Enter a non-negative integer."))
                                .text_size(10.5)
                                .text_color(palette.bad)
                                .w_fill();
                        }
                    });

                    // 8. Presence penalty (-2.0 ..= 2.0)
                    {
                        let is_default = state.chat.params.presence_penalty.is_none();
                        let mut val = state
                            .chat
                            .params
                            .presence_penalty
                            .unwrap_or(def_pres)
                            .clamp(-2.0, 2.0);
                        if render_float_param(
                            ui,
                            lang,
                            "Presence penalty",
                            &mut val,
                            -2.0..=2.0,
                            0.05,
                            2,
                            is_default,
                        ) {
                            state.chat.params.presence_penalty = Some(round_2(val));
                            mark_dirty = true;
                        }
                    }

                    // 9. Frequency penalty (-2.0 ..= 2.0)
                    {
                        let is_default = state.chat.params.frequency_penalty.is_none();
                        let mut val = state
                            .chat
                            .params
                            .frequency_penalty
                            .unwrap_or(def_freq)
                            .clamp(-2.0, 2.0);
                        if render_float_param(
                            ui,
                            lang,
                            "Frequency penalty",
                            &mut val,
                            -2.0..=2.0,
                            0.05,
                            2,
                            is_default,
                        ) {
                            state.chat.params.frequency_penalty = Some(round_2(val));
                            mark_dirty = true;
                        }
                    }

                    ui.separator();

                    // Server sampling_defaults info & Reset button
                    if let Some(ref prof) = profile_label {
                        ui.text(format!("{}: {prof}", t(lang, "Server profile")))
                            .text_size(11.0)
                            .mono()
                            .muted()
                            .w_fill();
                    }

                    if ui
                        .button(t(lang, "Reset to server defaults"))
                        .outline()
                        .small()
                        .icon(IconName::Refresh)
                        .w_fill()
                        .clicked()
                    {
                        *action = Some(ChatAction::ResetParams);
                    }
                });
            });
        });

    if mark_dirty {
        CHAT_LOCAL.with(|cell| {
            cell.borrow_mut().params_dirty = true;
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn render_float_param(
    ui: &mut Ui<'_>,
    lang: Lang,
    label: &str,
    val: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    step: f64,
    decimals: usize,
    is_default: bool,
) -> bool {
    let mut changed = false;
    ui.column().w_fill().gap(4).children(|ui| {
        param_label_row(
            ui,
            lang,
            label,
            is_default.then(|| t(lang, "server default").into_owned()),
        );
        ui.row().w_fill().gap(8).items_center().children(|ui| {
            if ui.slider(val, range.clone()).step(step).w_fill().changed() {
                changed = true;
            }
            if ui
                .number_input(val, range)
                .step(step)
                .decimals(decimals)
                .no_steppers()
                .small()
                .w(58)
                .changed()
            {
                changed = true;
            }
        });
    });
    changed
}

fn param_label_row(ui: &mut Ui<'_>, lang: Lang, label: &str, badge: Option<String>) {
    ui.row()
        .w_fill()
        .justify_between()
        .items_center()
        .children(|ui| {
            ui.text(t(lang, label)).font_medium().text_size(12.5);
            if let Some(b) = badge {
                ui.text(b).text_size(10.5).mono().muted();
            }
        });
}

fn round_2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn pick_sampling_defaults(
    sd: &SamplingDefaultsInfo,
    thinking: bool,
    vision: bool,
) -> &ResolvedSamplingInfo {
    if thinking {
        if vision {
            sd.thinking_vision.as_ref().unwrap_or(&sd.thinking)
        } else {
            &sd.thinking
        }
    } else if vision {
        sd.non_thinking_vision.as_ref().unwrap_or(&sd.non_thinking)
    } else {
        &sd.non_thinking
    }
}

// ============================================================================
// Action Execution & Stream Dispatch
// ============================================================================

fn handle_chat_action(ui: &mut Ui<'_>, state: &mut AppState, action: ChatAction) {
    let lang = state.lang;
    match action {
        ChatAction::NewChat | ChatAction::ClearChat => {
            cancel_active_stream(state);
            state.chat.messages.clear();
            state.chat.attachments.clear();
            state.chat.attachment_error = None;
            state.chat.active_chat_id = None;
            clear_transient_chat_ui();
            state.persist_store();
        }

        ChatAction::OpenChat(chat_id) => {
            if state.chat.active_chat_id.as_deref() == Some(chat_id.as_str()) {
                return;
            }
            cancel_active_stream(state);
            if let Some(saved) = state.chat.chats.iter().find(|c| c.id == chat_id).cloned() {
                state.chat.messages = saved.msgs.iter().map(saved_to_chat_message).collect();
                state.chat.active_chat_id = Some(saved.id);
                state.chat.attachments.clear();
                state.chat.attachment_error = None;
                clear_transient_chat_ui();
                state.persist_store();
            }
        }

        ChatAction::DeleteChat(chat_id) => {
            if let Some(pos) = state.chat.chats.iter().position(|c| c.id == chat_id) {
                let removed = state.chat.chats.remove(pos);
                let deleted_title = truncate_chat_title(&removed.title, 48);
                let was_active = state.chat.active_chat_id.as_deref() == Some(chat_id.as_str());
                let prev_messages = if was_active {
                    cancel_active_stream(state);
                    state.chat.active_chat_id = None;
                    state.chat.attachments.clear();
                    state.chat.attachment_error = None;
                    clear_transient_chat_ui();
                    std::mem::take(&mut state.chat.messages)
                } else {
                    Vec::new()
                };
                CHAT_LOCAL.with(|cell| {
                    cell.borrow_mut().undo_deleted = Some(DeletedChatUndo {
                        index: pos,
                        chat: removed,
                        was_active,
                        prev_messages,
                    });
                });
                state.persist_store();
                ui.toast(t(lang, "Conversation deleted"))
                    .description(deleted_title)
                    .action(t(lang, "Undo"), ChatToastAction::UndoDeleteChat);
            }
        }

        ChatAction::ClearAllChats => {
            if !state.chat.chats.is_empty() {
                state.confirm_action = Some(ConfirmAction::ClearAllChats(state.chat.chats.len()));
            }
        }

        ChatAction::SendDraft => {
            start_send_from_draft(ui, state);
        }

        ChatAction::SendPrompt(prompt_text) => {
            let model_loaded = state.telemetry.as_ref().is_some_and(|tm| {
                tm.model.loaded && tm.model.id.as_deref().is_some_and(|s| !s.is_empty())
            });
            if state.offline || !model_loaded {
                state.chat.draft = prompt_text;
                ui.toast(t(lang, "Load a model first to send.")).warning();
            } else if !state.chat.streaming {
                state.chat.draft = prompt_text;
                start_send_from_draft(ui, state);
            }
        }

        ChatAction::StopStream => {
            if state.chat.streaming {
                state.send_cmd(WorkerCommand::CancelChat {
                    stream_id: state.chat.active_stream_id,
                });
            }
        }

        ChatAction::EditSave(idx, new_text) => {
            if state.chat.streaming {
                return;
            }
            if truncate_for_edit(&mut state.chat.messages, idx, new_text) {
                let scope_key = state
                    .chat
                    .active_chat_id
                    .clone()
                    .unwrap_or_else(|| "unsaved".to_owned());
                prune_think_state_from(&scope_key, idx);
                state.sync_active_chat_to_store();
                dispatch_stream_for_current_messages(ui, state);
            }
        }

        ChatAction::Regenerate(idx) => {
            if state.chat.streaming {
                return;
            }
            if truncate_for_regenerate(&mut state.chat.messages, idx) {
                let scope_key = state
                    .chat
                    .active_chat_id
                    .clone()
                    .unwrap_or_else(|| "unsaved".to_owned());
                prune_think_state_from(&scope_key, idx);
                dispatch_stream_for_current_messages(ui, state);
            }
        }

        ChatAction::DeleteMessage(idx) => {
            if state.chat.streaming || idx >= state.chat.messages.len() {
                return;
            }
            state.chat.messages.remove(idx);
            if state.chat.messages.is_empty() {
                if let Some(active_id) = state.chat.active_chat_id.take() {
                    state.chat.chats.retain(|c| c.id != active_id);
                }
                state.persist_store();
            } else {
                state.sync_active_chat_to_store();
            }
            clear_transient_chat_ui();
        }

        ChatAction::RemoveAttachment(att_idx) => {
            if att_idx < state.chat.attachments.len() {
                state.chat.attachments.remove(att_idx);
            }
            if state.chat.attachments.is_empty() {
                state.chat.attachment_error = None;
            }
        }

        ChatAction::ResetParams => {
            state.chat.params.enable_thinking = None;
            state.chat.params.temperature = None;
            state.chat.params.top_p = None;
            state.chat.params.top_k = None;
            state.chat.params.max_tokens = None;
            state.chat.params.presence_penalty = None;
            state.chat.params.frequency_penalty = None;
            state.chat.params.seed = None;
            CHAT_LOCAL.with(|cell| {
                let mut local = cell.borrow_mut();
                local.seed_draft.clear();
                local.seed_synced = None;
                local.seed_error = false;
                local.params_dirty = false;
            });
            state.persist_store();
            ui.toast(t(lang, "Parameters reset to server defaults"));
        }

        ChatAction::GoToModelLibrary => state.open_model_library(),
        ChatAction::GoToModelCurrent => state.open_model_current(),
    }
}

fn start_send_from_draft(ui: &mut Ui<'_>, state: &mut AppState) {
    if state.chat.streaming {
        return;
    }
    let content = state.chat.draft.trim().to_owned();
    let attachments = std::mem::take(&mut state.chat.attachments);
    if content.is_empty() && attachments.is_empty() {
        return;
    }
    state.chat.draft.clear();
    state.chat.attachment_error = None;

    if state.chat.active_chat_id.is_none() {
        state.chat.active_chat_id = Some(new_chat_id());
    }

    let user_msg = ChatMessage {
        role: "user".to_owned(),
        content,
        image_count: attachments.len() as u32,
        attachments,
        ..Default::default()
    };
    state.chat.messages.push(user_msg);
    // Persist immediately so closing mid-stream keeps the user's prompt.
    state.sync_active_chat_to_store();

    dispatch_stream_for_current_messages(ui, state);
}

fn dispatch_stream_for_current_messages(ui: &mut Ui<'_>, state: &mut AppState) {
    let lang = state.lang;
    let model_id = state
        .telemetry
        .as_ref()
        .and_then(|tm| tm.model.id.clone())
        .filter(|s| !s.is_empty());
    let Some(model_id) = model_id else {
        ui.toast(t(lang, "No model loaded")).warning();
        return;
    };

    let chat_id = state
        .chat
        .active_chat_id
        .get_or_insert_with(new_chat_id)
        .clone();

    let request = build_chat_request(
        &model_id,
        &state.chat.messages,
        &state.chat.params,
        Some(&chat_id),
    );

    state.chat.messages.push(ChatMessage {
        role: "assistant".to_owned(),
        model: Some(model_id),
        ..Default::default()
    });

    let stream_id = state.chat.next_stream_id.max(1);
    state.chat.next_stream_id = stream_id.wrapping_add(1).max(1);
    state.chat.active_stream_id = stream_id;
    state.chat.streaming = true;

    CHAT_LOCAL.with(|cell| {
        let mut local = cell.borrow_mut();
        local.editing_turn = None;
        local.active_think = ThinkTiming {
            stream_id,
            started_at: None,
            finished_s: None,
        };
    });

    state.send_cmd(WorkerCommand::StartChat {
        stream_id,
        session_id: chat_id,
        request,
    });
}

fn cancel_active_stream(state: &mut AppState) {
    if state.chat.streaming {
        let old_id = state.chat.active_stream_id;
        state.send_cmd(WorkerCommand::CancelChat { stream_id: old_id });
        // Bump active_stream_id so late deltas/done from the cancelled stream are ignored.
        let next_id = state.chat.next_stream_id.max(old_id.wrapping_add(1)).max(1);
        state.chat.active_stream_id = next_id;
        state.chat.next_stream_id = next_id.wrapping_add(1).max(1);
        state.chat.streaming = false;
    }
}

fn clear_transient_chat_ui() {
    CHAT_LOCAL.with(|cell| {
        let mut local = cell.borrow_mut();
        local.editing_turn = None;
    });
}

fn prune_think_state_from(scope_key: &str, min_idx: usize) {
    CHAT_LOCAL.with(|cell| {
        let mut local = cell.borrow_mut();
        local
            .think_open
            .retain(|(s, idx, _), _| s != scope_key || *idx < min_idx);
        local
            .think_durations
            .retain(|(s, idx), _| s != scope_key || *idx < min_idx);
    });
}

fn update_think_timing(local: &mut ChatLocalUi, state: &AppState) {
    let Some(last) = state.chat.messages.last() else {
        return;
    };
    if last.role != "assistant" {
        return;
    }
    let scope_key = state
        .chat
        .active_chat_id
        .clone()
        .unwrap_or_else(|| "unsaved".to_owned());
    let last_idx = state.chat.messages.len() - 1;

    if state.chat.streaming && local.active_think.stream_id == state.chat.active_stream_id {
        let has_thinking = !last.thinking.is_empty() || last.content.contains("<think>");
        if has_thinking && local.active_think.started_at.is_none() {
            local.active_think.started_at = Some(Instant::now());
        }
        let think_closed = (!last.thinking.is_empty() && !last.content.is_empty())
            || last.content.contains("</think>");
        if think_closed
            && local.active_think.finished_s.is_none()
            && let Some(t0) = local.active_think.started_at
        {
            let dur = t0.elapsed().as_secs_f64();
            local.active_think.finished_s = Some(dur);
            local.think_durations.insert((scope_key, last_idx), dur);
        }
    } else if !state.chat.streaming
        && local.active_think.stream_id == state.chat.active_stream_id
        && local.active_think.finished_s.is_none()
        && let Some(t0) = local.active_think.started_at
    {
        let dur = t0.elapsed().as_secs_f64();
        local.active_think.finished_s = Some(dur);
        local.think_durations.insert((scope_key, last_idx), dur);
    }
}

// ============================================================================
// Vision Image Attachments & Lazy `cpui::Bitmap` Cache
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageFormatKind {
    Png,
    Jpeg,
    Webp,
    Gif,
    Bmp,
    OtherNative(&'static str),
}

fn sniff_image_format(bytes: &[u8], ext: Option<&str>) -> Option<ImageFormatKind> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        return Some(ImageFormatKind::Png);
    }
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return Some(ImageFormatKind::Jpeg);
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some(ImageFormatKind::Webp);
    }
    if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        return Some(ImageFormatKind::Gif);
    }
    if bytes.len() >= 2 && &bytes[..2] == b"BM" {
        return Some(ImageFormatKind::Bmp);
    }
    match ext.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("png") => Some(ImageFormatKind::Png),
        Some("jpg" | "jpeg") => Some(ImageFormatKind::Jpeg),
        Some("webp") => Some(ImageFormatKind::Webp),
        Some("gif") => Some(ImageFormatKind::Gif),
        Some("bmp") => Some(ImageFormatKind::Bmp),
        Some("tga") => Some(ImageFormatKind::OtherNative("image/x-tga")),
        Some("psd") => Some(ImageFormatKind::OtherNative("image/vnd.adobe.photoshop")),
        Some("ppm") => Some(ImageFormatKind::OtherNative("image/x-portable-pixmap")),
        Some("pgm") => Some(ImageFormatKind::OtherNative("image/x-portable-graymap")),
        _ => None,
    }
}

fn attach_image_paths(state: &mut AppState, paths: &[PathBuf]) {
    let mut last_err: Option<String> = None;
    for path in paths {
        match load_attachment_from_path(path) {
            Ok((att, maybe_bmp)) => {
                if let Some(bmp) = maybe_bmp {
                    cache_bitmap_for_data_url(&att.data_url, Some(bmp));
                }
                state.chat.attachments.push(att);
            }
            Err(err) => {
                last_err = Some(err);
            }
        }
    }
    state.chat.attachment_error = last_err;
}

fn load_attachment_from_path(path: &Path) -> Result<(ChatAttachment, Option<Bitmap>), String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Could not read {}: {e}", path.display()))?;
    if meta.len() == 0 {
        return Err("Image file is empty.".to_owned());
    }
    if meta.len() > MAX_IMAGE_BYTES as u64 {
        return Err("Image exceeds the 32 MiB size limit.".to_owned());
    }
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Could not read {}: {e}", path.display()))?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err("Image exceeds the 32 MiB size limit.".to_owned());
    }

    let ext = path.extension().and_then(|s| s.to_str());
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("image")
        .to_owned();

    let Some(fmt) = sniff_image_format(&bytes, ext) else {
        return Err(format!(
            "Unsupported image format for {name} (use PNG, JPEG, WebP, BMP, or GIF)."
        ));
    };

    match fmt {
        ImageFormatKind::Webp => {
            // Transcode WebP -> PNG so `flyx-server`'s `stb_image` decoder accepts it natively.
            let bmp = Bitmap::from_webp(&bytes)
                .map_err(|e| format!("Failed to decode WebP {name}: {e}"))?;
            let png_bytes = ClipboardImage::from_bitmap(&bmp)
                .ok_or_else(|| format!("Failed to transcode WebP {name} to PNG."))?
                .into_png();
            if png_bytes.len() > MAX_IMAGE_BYTES {
                return Err("Transcoded image exceeds the 32 MiB size limit.".to_owned());
            }
            let b64 = BASE64_STANDARD.encode(&png_bytes);
            let att = ChatAttachment {
                name,
                mime: "image/png".to_owned(),
                data_url: format!("data:image/png;base64,{b64}"),
                byte_len: png_bytes.len(),
            };
            Ok((att, Some(bmp)))
        }
        ImageFormatKind::Png => {
            let bmp = Bitmap::from_png(&bytes).ok();
            let b64 = BASE64_STANDARD.encode(&bytes);
            let att = ChatAttachment {
                name,
                mime: "image/png".to_owned(),
                data_url: format!("data:image/png;base64,{b64}"),
                byte_len: bytes.len(),
            };
            Ok((att, bmp))
        }
        ImageFormatKind::Jpeg => {
            let bmp = Bitmap::from_jpeg(&bytes).ok();
            let b64 = BASE64_STANDARD.encode(&bytes);
            let att = ChatAttachment {
                name,
                mime: "image/jpeg".to_owned(),
                data_url: format!("data:image/jpeg;base64,{b64}"),
                byte_len: bytes.len(),
            };
            Ok((att, bmp))
        }
        ImageFormatKind::Gif => {
            let b64 = BASE64_STANDARD.encode(&bytes);
            let att = ChatAttachment {
                name,
                mime: "image/gif".to_owned(),
                data_url: format!("data:image/gif;base64,{b64}"),
                byte_len: bytes.len(),
            };
            Ok((att, None))
        }
        ImageFormatKind::Bmp => {
            let b64 = BASE64_STANDARD.encode(&bytes);
            let att = ChatAttachment {
                name,
                mime: "image/bmp".to_owned(),
                data_url: format!("data:image/bmp;base64,{b64}"),
                byte_len: bytes.len(),
            };
            Ok((att, None))
        }
        ImageFormatKind::OtherNative(mime) => {
            let b64 = BASE64_STANDARD.encode(&bytes);
            let att = ChatAttachment {
                name,
                mime: mime.to_owned(),
                data_url: format!("data:{mime};base64,{b64}"),
                byte_len: bytes.len(),
            };
            Ok((att, None))
        }
    }
}

fn attach_clipboard_image(state: &mut AppState, clip_img: ClipboardImage) {
    let png_bytes = clip_img.into_png();
    if png_bytes.is_empty() {
        state.chat.attachment_error = Some("Clipboard image was empty.".to_owned());
        return;
    }
    if png_bytes.len() > MAX_IMAGE_BYTES {
        state.chat.attachment_error = Some("Image exceeds the 32 MiB size limit.".to_owned());
        return;
    }
    let bmp = Bitmap::from_png(&png_bytes).ok();
    let seq = CHAT_LOCAL.with(|cell| {
        let mut local = cell.borrow_mut();
        local.paste_seq = local.paste_seq.wrapping_add(1);
        local.paste_seq
    });
    let b64 = BASE64_STANDARD.encode(&png_bytes);
    let data_url = format!("data:image/png;base64,{b64}");
    if let Some(bmp) = bmp {
        cache_bitmap_for_data_url(&data_url, Some(bmp));
    }
    state.chat.attachments.push(ChatAttachment {
        name: format!("clipboard-{seq}.png"),
        mime: "image/png".to_owned(),
        data_url,
        byte_len: png_bytes.len(),
    });
    state.chat.attachment_error = None;
}

/// Constant-time fingerprint over up to 256 sampled bytes + length so cache
/// lookups never scan multi-megabyte base64 strings on every frame.
fn data_url_cache_key(data_url: &str) -> (u64, usize) {
    let bytes = data_url.as_bytes();
    let len = bytes.len();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let feed = |h: &mut u64, slice: &[u8]| {
        for &b in slice {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    if len <= 256 {
        feed(&mut hash, bytes);
    } else {
        feed(&mut hash, &bytes[..64]);
        let third = len / 3;
        feed(&mut hash, &bytes[third..third + 64]);
        let two_thirds = (len * 2) / 3;
        feed(&mut hash, &bytes[two_thirds..two_thirds + 64]);
        feed(&mut hash, &bytes[len - 64..]);
    }
    (hash, len)
}

fn cache_bitmap_for_data_url(data_url: &str, bmp: Option<Bitmap>) {
    let key = data_url_cache_key(data_url);
    CHAT_LOCAL.with(|cell| {
        let mut local = cell.borrow_mut();
        if local.bitmap_cache.len() >= MAX_BITMAP_CACHE && !local.bitmap_cache.contains_key(&key) {
            local.bitmap_cache.clear();
        }
        local.bitmap_cache.insert(key, bmp);
    });
}

fn get_or_decode_bitmap(att: &ChatAttachment) -> Option<Bitmap> {
    let key = data_url_cache_key(&att.data_url);
    let cached = CHAT_LOCAL.with(|cell| cell.borrow().bitmap_cache.get(&key).cloned());
    if let Some(hit) = cached {
        return hit;
    }

    let decoded = decode_data_url_bytes(&att.data_url).and_then(|(mime, raw)| {
        let mime_lower = mime.to_ascii_lowercase();
        if mime_lower.contains("png") {
            Bitmap::from_png(&raw).ok()
        } else if mime_lower.contains("jpeg") || mime_lower.contains("jpg") {
            Bitmap::from_jpeg(&raw).ok()
        } else if mime_lower.contains("webp") {
            Bitmap::from_webp(&raw).ok()
        } else {
            Bitmap::from_png(&raw)
                .or_else(|_| Bitmap::from_jpeg(&raw))
                .or_else(|_| Bitmap::from_webp(&raw))
                .ok()
        }
    });

    cache_bitmap_for_data_url(&att.data_url, decoded.clone());
    decoded
}

fn decode_data_url_bytes(data_url: &str) -> Option<(&str, Vec<u8>)> {
    let rest = data_url.strip_prefix("data:")?;
    let (header, payload) = rest.split_once(',')?;
    let mime = header.split(';').next().unwrap_or("");
    let raw = BASE64_STANDARD.decode(payload.trim()).ok()?;
    Some((mime, raw))
}

fn render_attachment_thumbnail(
    ui: &mut Ui<'_>,
    att: &ChatAttachment,
    palette: FlyxPalette,
    max_w: f32,
    max_h: f32,
) {
    if let Some(bmp) = get_or_decode_bitmap(att) {
        let (bw, bh) = bmp.size();
        let (tw, th) = fit_thumbnail_size(bw, bh, max_w, max_h);
        ui.column()
            .rounded(6)
            .border(1, palette.border)
            .overflow_hidden()
            .children(|ui| {
                ui.image(&bmp)
                    .size(tw, th)
                    .alt(&att.name)
                    .tooltip(format!("{} ({})", att.name, fmt_bytes_short(att.byte_len)));
            });
    } else {
        ui.row()
            .px(8)
            .py(6)
            .gap(6)
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(6)
            .items_center()
            .children(|ui| {
                ui.icon(IconName::FileImage)
                    .size(16)
                    .text_color(palette.muted);
                ui.text(&att.name).text_sm().truncate();
            });
    }
}

pub fn fit_thumbnail_size(w: u32, h: u32, max_w: f32, max_h: f32) -> (f32, f32) {
    if w == 0 || h == 0 {
        return (max_w.min(48.0), max_h.min(48.0));
    }
    let wf = w as f32;
    let hf = h as f32;
    let scale = (max_w / wf).min(max_h / hf).min(1.0);
    ((wf * scale).max(24.0).round(), (hf * scale).max(24.0).round())
}

// ============================================================================
// Pure Helpers (Tested in Unit Tests Below)
// ============================================================================

/// Generates a compact base-36 unique chat identifier matching `dashboard/lib/chats.js`.
pub fn new_chat_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = CHAT_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{}{}", to_base36(ms), to_base36(seq.wrapping_add(0x1000)))
}

fn to_base36(mut n: u64) -> String {
    const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    if n == 0 {
        return "0".to_owned();
    }
    let mut buf = Vec::new();
    while n > 0 {
        buf.push(DIGITS[(n % 36) as usize] as char);
        n /= 36;
    }
    buf.into_iter().rev().collect()
}

/// Normalizes whitespace and truncates a conversation title to at most `max_chars`
/// Unicode scalar values (appending `"…"` when shortened).
pub fn truncate_chat_title(raw: &str, max_chars: usize) -> String {
    let compact = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.is_empty() {
        return String::new();
    }
    if max_chars == 0 {
        return String::new();
    }
    let count = compact.chars().count();
    if count <= max_chars {
        return compact;
    }
    if max_chars == 1 {
        return "…".to_owned();
    }
    let mut out: String = compact.chars().take(max_chars - 1).collect();
    let trimmed = out.trim_end().len();
    out.truncate(trimmed);
    out.push('…');
    out
}

/// Computes a display title for a conversation from its first user message.
pub fn conversation_title_from_messages(messages: &[ChatMessage], max_chars: usize) -> String {
    let Some(first_user) = messages.iter().find(|m| m.role == "user") else {
        return String::new();
    };
    let title = truncate_chat_title(&first_user.content, max_chars);
    if !title.is_empty() {
        title
    } else if first_user.image_count > 0 || !first_user.attachments.is_empty() {
        "[Image]".to_owned()
    } else {
        String::new()
    }
}

/// Converts an in-memory user [`ChatMessage`] to an OpenAI-compatible wire message,
/// emitting multimodal `image_url` parts when base64 image attachments are present.
pub fn build_user_wire_message(msg: &ChatMessage) -> ChatWireMessage {
    if !msg.attachments.is_empty() {
        let mut parts: Vec<ChatContentPart> = msg
            .attachments
            .iter()
            .map(|att| ChatContentPart::ImageUrl {
                image_url: ImageUrlPart {
                    url: att.data_url.clone(),
                    detail: None,
                },
            })
            .collect();
        if !msg.content.is_empty() {
            parts.push(ChatContentPart::Text {
                text: msg.content.clone(),
            });
        }
        return ChatWireMessage {
            role: "user".to_owned(),
            content: ChatMessageContent::Parts(parts),
        };
    }
    if msg.content.is_empty() && msg.image_count > 0 {
        return ChatWireMessage {
            role: "user".to_owned(),
            content: ChatMessageContent::Text("[Image]".to_owned()),
        };
    }
    ChatWireMessage {
        role: "user".to_owned(),
        content: ChatMessageContent::Text(msg.content.clone()),
    }
}

/// Builds the full `POST /v1/chat/completions` streaming request payload from
/// conversation history and sampling parameters.
///
/// Mirrors `dashboard/pages/chat.js` history rules:
/// - Prepends the system prompt when non-empty.
/// - Failed assistant turns drop both the failed assistant message and its preceding user turn.
/// - Stopped assistant turns with non-empty content stay in history.
/// - Unfinished empty assistant placeholders are excluded.
pub fn build_chat_request(
    model: &str,
    messages: &[ChatMessage],
    params: &ChatParams,
    prompt_cache_key: Option<&str>,
) -> ChatCompletionRequest {
    let mut wire_messages: Vec<ChatWireMessage> = Vec::new();
    let sys = params.system_prompt.trim();
    if !sys.is_empty() {
        wire_messages.push(ChatWireMessage {
            role: "system".to_owned(),
            content: ChatMessageContent::Text(sys.to_owned()),
        });
    }

    for msg in messages {
        if msg.role == "user" {
            wire_messages.push(build_user_wire_message(msg));
        } else if msg.role == "assistant" {
            if msg.error.is_some() {
                if wire_messages.last().is_some_and(|m| m.role == "user") {
                    wire_messages.pop();
                }
            } else if msg.done || (msg.stopped && !msg.content.is_empty()) {
                wire_messages.push(ChatWireMessage {
                    role: "assistant".to_owned(),
                    content: ChatMessageContent::Text(msg.content.clone()),
                });
            }
        }
    }

    let chat_template_kwargs = params.enable_thinking.map(|enabled| {
        let mut map = BTreeMap::new();
        map.insert("enable_thinking".to_owned(), Value::Bool(enabled));
        map
    });

    ChatCompletionRequest {
        model: model.to_owned(),
        messages: wire_messages,
        stream: true,
        stream_options: Some(StreamOptions {
            include_usage: true,
        }),
        chat_template_kwargs,
        enable_thinking: params.enable_thinking,
        reasoning_effort: None,
        temperature: params.temperature,
        top_p: params.top_p,
        top_k: params.top_k,
        presence_penalty: params.presence_penalty,
        frequency_penalty: params.frequency_penalty,
        max_completion_tokens: params.max_tokens.filter(|&n| n > 0),
        seed: params.seed,
        stop: None,
        prompt_cache_key: prompt_cache_key
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
    }
}

/// Applies an Edit & Resend operation on user turn `idx`: updates the user's
/// text while preserving its attachments, and truncates all subsequent turns.
pub fn truncate_for_edit(messages: &mut Vec<ChatMessage>, idx: usize, new_content: String) -> bool {
    let Some(target) = messages.get_mut(idx) else {
        return false;
    };
    if target.role != "user" {
        return false;
    }
    let trimmed = new_content.trim().to_owned();
    if trimmed.is_empty() && target.attachments.is_empty() && target.image_count == 0 {
        return false;
    }
    target.content = trimmed;
    messages.truncate(idx + 1);
    true
}

/// Prepares `messages` to regenerate the assistant turn at `idx` by truncating
/// from `idx` onward, ensuring the preceding turn is a user message.
pub fn truncate_for_regenerate(messages: &mut Vec<ChatMessage>, idx: usize) -> bool {
    if idx == 0 || idx >= messages.len() {
        return false;
    }
    if messages[idx].role != "assistant" {
        return false;
    }
    if messages[idx - 1].role != "user" {
        return false;
    }
    messages.truncate(idx);
    true
}

/// Extracts structured tool calls from matched request logs or inline
/// `<tool_call>{...}</tool_call>` XML/JSON blocks outside fenced code blocks.
pub fn collect_tool_calls(
    content: &str,
    logged: Option<&[LoggedToolCall]>,
) -> (String, Vec<ToolCallCard>) {
    let mut cards = Vec::new();
    if let Some(entries) = logged {
        for (i, tc) in entries.iter().enumerate() {
            let pretty = pretty_json_value(&tc.arguments);
            cards.push(ToolCallCard {
                id: Some(format!("call_{}", i + 1)),
                name: tc.name.clone(),
                arguments: pretty,
            });
        }
    }

    if !content.contains("<tool_call>") {
        return (content.to_owned(), cards);
    }

    let mut cleaned = String::with_capacity(content.len());
    let mut in_fence = false;
    let mut in_call = false;
    let mut call_buf = String::new();

    for chunk in content.split_inclusive('\n') {
        let line_no_nl = chunk.strip_suffix('\n').unwrap_or(chunk);
        if !in_call && line_no_nl.trim_start().starts_with("```") {
            in_fence = !in_fence;
            cleaned.push_str(chunk);
            continue;
        }
        if in_fence {
            cleaned.push_str(chunk);
            continue;
        }

        let mut rest = chunk;
        while !rest.is_empty() {
            if !in_call {
                if let Some(pos) = rest.find("<tool_call>") {
                    cleaned.push_str(&rest[..pos]);
                    rest = &rest[pos + "<tool_call>".len()..];
                    in_call = true;
                } else {
                    cleaned.push_str(rest);
                    break;
                }
            } else if let Some(pos) = rest.find("</tool_call>") {
                call_buf.push_str(&rest[..pos]);
                if let Some(card) = parse_tool_call_json(call_buf.trim()) {
                    if logged.is_none() {
                        cards.push(card);
                    }
                } else {
                    cleaned.push_str("<tool_call>");
                    cleaned.push_str(&call_buf);
                    cleaned.push_str("</tool_call>");
                }
                call_buf.clear();
                rest = &rest[pos + "</tool_call>".len()..];
                in_call = false;
            } else {
                call_buf.push_str(rest);
                break;
            }
        }
    }

    if in_call {
        cleaned.push_str("<tool_call>");
        cleaned.push_str(&call_buf);
    }

    (cleaned.trim().to_owned(), cards)
}

fn parse_tool_call_json(raw: &str) -> Option<ToolCallCard> {
    let v: Value = serde_json::from_str(raw).ok()?;
    let obj = v.as_object()?;
    let func_obj = obj.get("function").and_then(Value::as_object).unwrap_or(obj);
    let name = func_obj.get("name")?.as_str()?.to_owned();
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let args_val = func_obj
        .get("arguments")
        .or_else(|| obj.get("arguments"))
        .cloned()
        .unwrap_or(Value::Object(serde_json::Map::new()));
    let arguments = pretty_json_value(&args_val);
    Some(ToolCallCard {
        id,
        name,
        arguments,
    })
}

fn pretty_json_value(val: &Value) -> String {
    if let Value::String(s) = val
        && let Ok(parsed) = serde_json::from_str::<Value>(s)
    {
        return serde_json::to_string_pretty(&parsed).unwrap_or_else(|_| s.clone());
    }
    serde_json::to_string_pretty(val).unwrap_or_else(|_| val.to_string())
}

fn active_conversation_title(state: &AppState, lang: Lang) -> String {
    if let Some(active_id) = state.chat.active_chat_id.as_deref()
        && let Some(saved) = state.chat.chats.iter().find(|c| c.id == active_id)
        && !saved.title.is_empty()
    {
        return if saved.title == "[Image]" {
            t(lang, "[Image]").into_owned()
        } else {
            truncate_chat_title(&saved.title, MAX_TITLE_CHARS)
        };
    }
    let derived = conversation_title_from_messages(&state.chat.messages, MAX_TITLE_CHARS);
    if derived.is_empty() {
        t(lang, "New conversation").into_owned()
    } else if derived == "[Image]" {
        t(lang, "[Image]").into_owned()
    } else {
        derived
    }
}

fn has_non_default_params(p: &ChatParams) -> bool {
    !p.system_prompt.trim().is_empty()
        || p.enable_thinking.is_some()
        || p.temperature.is_some()
        || p.top_p.is_some()
        || p.top_k.is_some()
        || p.max_tokens.is_some()
        || p.presence_penalty.is_some()
        || p.frequency_penalty.is_some()
        || p.seed.is_some()
}

fn build_chat_hint_strip(state: &AppState, lang: Lang) -> Option<String> {
    let tm = state.telemetry.as_ref()?;
    let mut parts = Vec::new();
    if let Some(ctx) = tm.model.context {
        let used = tm
            .memory
            .sessions
            .first()
            .map(|s| s.tokens)
            .unwrap_or(0);
        parts.push(format!(
            "{} {} / {}",
            t(lang, "context"),
            ktok(used as u64),
            ktok(ctx as u64)
        ));
    }
    if let Some(lr) = tm
        .recent
        .iter()
        .find(|r| r.label == "chat" && r.decode_tok_s > 0.0)
    {
        parts.push(format!(
            "{} {} tok/s",
            t(lang, "last reply"),
            fmt_num(Some(lr.decode_tok_s), 1)
        ));
    }
    if let Some(drafter) = tm.model.active_drafter() {
        parts.push(format!("{} {drafter}", t(lang, "drafter")));
    }
    if tm.model.vision {
        let dev = match tm.model.vision_device.as_deref() {
            Some("host" | "cpu") => "host",
            Some("gpu") => "gpu",
            Some("auto") => "auto",
            _ => "disk",
        };
        let quant = match tm.model.vision_quant.as_deref() {
            Some("exact" | "bf16") => "exact",
            Some("nvfp4" | "fp4") => "nvfp4",
            _ => "q8",
        };
        parts.push(format!("{} {dev} · {quant}", t(lang, "vision")));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("   ·   "))
    }
}

fn format_live_stream_status(
    tm: Option<&TelemetrySnapshot>,
    msg: &ChatMessage,
    lang: Lang,
) -> String {
    if let Some(tm) = tm
        && msg.id.is_some()
        && tm.state.id == msg.id
    {
        match tm.state.phase {
            EnginePhase::Prefill => {
                if let Some(pt) = tm.state.prompt_tokens {
                    let pf = tm.state.prefilled.unwrap_or(0);
                    return format!(
                        "{} {} / {} {}",
                        t(lang, "Reading prompt:"),
                        fmt_u64(pf as u64),
                        fmt_u64(pt as u64),
                        t(lang, "tokens")
                    );
                }
            }
            EnginePhase::Decode => {
                let mut parts = Vec::new();
                if let Some(tps) = tm.state.decode_tok_s.filter(|v| v.is_finite() && *v > 0.0) {
                    parts.push(format!("{} tok/s", fmt_num(Some(tps), 1)));
                }
                if let Some(tpr) = tm
                    .state
                    .tokens_per_round
                    .filter(|v| v.is_finite() && *v > 0.0)
                {
                    parts.push(format!("{} tok/round", fmt_num(Some(tpr), 2)));
                }
                if let Some(generated) = tm.state.generated {
                    parts.push(format!("{} {}", fmt_u64(generated as u64), t(lang, "tokens")));
                }
                if let Some(el) = tm.state.elapsed_s.filter(|v| v.is_finite() && *v > 0.0) {
                    parts.push(secs(Some(el)));
                }
                if !parts.is_empty() {
                    return parts.join(" · ");
                }
            }
            _ => return t(lang, "Starting…").into_owned(),
        }
    }
    if !msg.content.is_empty() || !msg.thinking.is_empty() {
        t(lang, "Streaming…").into_owned()
    } else {
        t(lang, "Waiting for a reply…").into_owned()
    }
}

fn build_perf_metrics(msg: &ChatMessage, recent: Option<&RecentRequest>) -> Vec<String> {
    if !msg.done && msg.usage.is_none() && recent.is_none() {
        return Vec::new();
    }
    let mut parts = Vec::new();

    if let Some(ttft_s) = msg.client_ttft.or_else(|| recent.and_then(ttft_seconds)) {
        parts.push(format!("TTFT {}", secs(Some(ttft_s))));
    }
    if let Some(tps) = recent.map(|r| r.decode_tok_s).filter(|&v| v.is_finite() && v > 0.0) {
        parts.push(format!("{} tok/s", fmt_num(Some(tps), 1)));
    }
    if let Some(tpr) = recent
        .map(|r| r.tokens_per_round)
        .filter(|&v| v.is_finite() && v > 0.0)
    {
        parts.push(format!("{} tok/round", fmt_num(Some(tpr), 2)));
    }

    let prompt_tok = msg
        .usage
        .as_ref()
        .map(|u| u.prompt_tokens)
        .filter(|&n| n > 0)
        .or_else(|| recent.map(|r| r.prompt_tokens).filter(|&n| n > 0));
    let cached_tok = msg
        .usage
        .as_ref()
        .and_then(|u| u.prompt_tokens_details.as_ref())
        .map(|d| d.cached_tokens)
        .filter(|&n| n > 0)
        .or_else(|| recent.map(|r| r.reused_tokens).filter(|&n| n > 0))
        .unwrap_or(0);
    if let Some(pt) = prompt_tok {
        if cached_tok > 0 {
            parts.push(format!(
                "{} prompt ({} cached)",
                fmt_u64(pt as u64),
                fmt_u64(cached_tok as u64)
            ));
        } else {
            parts.push(format!("{} prompt", fmt_u64(pt as u64)));
        }
    }

    let comp_tok = msg
        .usage
        .as_ref()
        .map(|u| u.completion_tokens)
        .or_else(|| recent.map(|r| r.output_tokens));
    if let Some(ct) = comp_tok {
        parts.push(format!("{} completion", fmt_u64(ct as u64)));
    }

    if let Some(el) = msg.elapsed.filter(|&v| v.is_finite() && v >= 0.0) {
        parts.push(format!("total {}", secs(Some(el))));
    }

    parts
}

fn fmt_bytes_short(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{} KiB", (bytes as f64 / 1024.0).round() as usize)
    } else {
        format!("{bytes} B")
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncates_chat_titles_cleanly_including_utf8_and_images() {
        assert_eq!(truncate_chat_title("   hello   world\n\t ", 80), "hello world");
        assert_eq!(truncate_chat_title("short", 10), "short");
        assert_eq!(truncate_chat_title("abcdefghij", 5), "abcd…");
        assert_eq!(truncate_chat_title("hello world again", 7), "hello…");
        assert_eq!(truncate_chat_title("你好世界测试标题", 5), "你好世界…");
        assert_eq!(truncate_chat_title("   ", 20), "");

        let image_only = vec![ChatMessage {
            role: "user".into(),
            content: String::new(),
            image_count: 2,
            ..Default::default()
        }];
        assert_eq!(conversation_title_from_messages(&image_only, 40), "[Image]");

        let text_turn = vec![ChatMessage {
            role: "user".into(),
            content: "  Explain   KV   cache   paging  in detail ".into(),
            ..Default::default()
        }];
        assert_eq!(
            conversation_title_from_messages(&text_turn, 20),
            "Explain KV cache pa…"
        );
    }

    #[test]
    fn builds_multimodal_and_history_filtered_chat_payload() {
        let params = ChatParams {
            system_prompt: "  You are concise.  ".into(),
            enable_thinking: Some(true),
            temperature: Some(0.6),
            top_p: Some(0.9),
            top_k: Some(40),
            max_tokens: Some(1024),
            presence_penalty: Some(0.2),
            frequency_penalty: Some(0.1),
            seed: Some(42),
        };

        let messages = vec![
            // Turn 1: failed assistant turn -> both user & assistant must be dropped
            ChatMessage {
                role: "user".into(),
                content: "This one failed".into(),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                error: Some("503 busy".into()),
                ..Default::default()
            },
            // Turn 2: persisted image-only user turn + stopped partial assistant reply
            ChatMessage {
                role: "user".into(),
                content: String::new(),
                image_count: 1,
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Partial answer".into(),
                stopped: true,
                ..Default::default()
            },
            // Turn 3: live multimodal user turn with base64 image + text
            ChatMessage {
                role: "user".into(),
                content: "What is in this screenshot?".into(),
                attachments: vec![ChatAttachment {
                    name: "shot.png".into(),
                    mime: "image/png".into(),
                    data_url: "data:image/png;base64,iVBORw0KGgo=".into(),
                    byte_len: 8,
                }],
                image_count: 1,
                ..Default::default()
            },
        ];

        let req = build_chat_request("qwen3-vl", &messages, &params, Some("chat-123"));
        assert_eq!(req.model, "qwen3-vl");
        assert!(req.stream);
        assert_eq!(req.temperature, Some(0.6));
        assert_eq!(req.top_p, Some(0.9));
        assert_eq!(req.top_k, Some(40));
        assert_eq!(req.max_completion_tokens, Some(1024));
        assert_eq!(req.presence_penalty, Some(0.2));
        assert_eq!(req.frequency_penalty, Some(0.1));
        assert_eq!(req.seed, Some(42));
        assert_eq!(req.enable_thinking, Some(true));
        assert_eq!(req.prompt_cache_key.as_deref(), Some("chat-123"));
        assert_eq!(
            req.chat_template_kwargs
                .as_ref()
                .and_then(|m| m.get("enable_thinking")),
            Some(&Value::Bool(true))
        );

        // Expected messages: system, user("[Image]"), assistant("Partial answer"), user(Parts[image_url, text])
        assert_eq!(req.messages.len(), 4);
        let serialized = serde_json::to_value(&req).unwrap();
        let msgs_json = serialized["messages"].as_array().unwrap();
        assert_eq!(msgs_json[0]["role"], "system");
        assert_eq!(msgs_json[0]["content"], "You are concise.");
        assert_eq!(msgs_json[1]["role"], "user");
        assert_eq!(msgs_json[1]["content"], "[Image]");
        assert_eq!(msgs_json[2]["role"], "assistant");
        assert_eq!(msgs_json[2]["content"], "Partial answer");
        assert_eq!(msgs_json[3]["role"], "user");

        let parts = msgs_json[3]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "image_url");
        assert_eq!(
            parts[0]["image_url"]["url"],
            "data:image/png;base64,iVBORw0KGgo="
        );
        assert_eq!(parts[1]["type"], "text");
        assert_eq!(parts[1]["text"], "What is in this screenshot?");
    }

    #[test]
    fn default_params_omit_optional_sampling_overrides() {
        let params = ChatParams::default();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "Hi".into(),
            ..Default::default()
        }];
        let req = build_chat_request("demo", &msgs, &params, None);
        let v = serde_json::to_value(&req).unwrap();
        assert!(v.get("temperature").is_none());
        assert!(v.get("top_p").is_none());
        assert!(v.get("top_k").is_none());
        assert!(v.get("max_completion_tokens").is_none());
        assert!(v.get("seed").is_none());
        assert!(v.get("enable_thinking").is_none());
        assert!(v.get("chat_template_kwargs").is_none());
        assert_eq!(v["messages"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn edit_and_regenerate_truncate_conversation_accurately() {
        let att = ChatAttachment {
            name: "diagram.png".into(),
            mime: "image/png".into(),
            data_url: "data:image/png;base64,AAAA".into(),
            byte_len: 3,
        };
        let mut msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "First question".into(),
                attachments: vec![att.clone()],
                image_count: 1,
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                content: "First reply".into(),
                done: true,
                ..Default::default()
            },
            ChatMessage {
                role: "user".into(),
                content: "Follow up".into(),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Second reply".into(),
                done: true,
                ..Default::default()
            },
        ];

        // Regenerating invalid indices returns false and leaves messages untouched.
        assert!(!truncate_for_regenerate(&mut msgs, 0));
        assert!(!truncate_for_regenerate(&mut msgs, 2));
        assert_eq!(msgs.len(), 4);

        // Regenerating last assistant turn removes index 3, leaving user "Follow up".
        assert!(truncate_for_regenerate(&mut msgs, 3));
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs.last().unwrap().role, "user");
        assert_eq!(msgs.last().unwrap().content, "Follow up");

        // Editing assistant index fails; editing user index 0 updates text, keeps attachment, truncates rest.
        assert!(!truncate_for_edit(&mut msgs, 1, "nope".into()));
        assert!(truncate_for_edit(
            &mut msgs,
            0,
            "  Revised first question  ".into()
        ));
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].content, "Revised first question");
        assert_eq!(msgs[0].attachments, vec![att]);
    }

    #[test]
    fn extracts_inline_tool_calls_outside_code_fences() {
        let raw = "Sure, checking now.\n\
<tool_call>{\"id\":\"call_42\",\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>\n\
```xml\n\
<tool_call>{\"name\":\"ignored_inside_code\"}</tool_call>\n\
```";
        let (cleaned, calls) = collect_tool_calls(raw, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id.as_deref(), Some("call_42"));
        assert_eq!(calls[0].name, "get_weather");
        assert!(calls[0].arguments.contains("\"city\": \"Tokyo\""));
        assert!(cleaned.contains("Sure, checking now."));
        assert!(cleaned.contains("ignored_inside_code"));
        assert!(!cleaned.contains("get_weather"));
    }

    #[test]
    fn sniffs_image_magic_bytes_and_fits_thumbnails() {
        assert_eq!(
            sniff_image_format(b"\x89PNG\r\n\x1a\nrest", None),
            Some(ImageFormatKind::Png)
        );
        assert_eq!(
            sniff_image_format(b"\xFF\xD8\xFF\xE0rest", None),
            Some(ImageFormatKind::Jpeg)
        );
        assert_eq!(
            sniff_image_format(b"RIFF1234WEBPVP8 ", Some("png")),
            Some(ImageFormatKind::Webp)
        );
        assert_eq!(sniff_image_format(b"plain text", Some("txt")), None);

        assert_eq!(fit_thumbnail_size(1000, 500, 200.0, 160.0), (200.0, 100.0));
        assert_eq!(fit_thumbnail_size(500, 1000, 200.0, 160.0), (80.0, 160.0));
        assert_eq!(fit_thumbnail_size(80, 60, 200.0, 160.0), (80.0, 60.0));
    }
}
