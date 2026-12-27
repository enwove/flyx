// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The Chat page: the conversation in one column over its composer. Saved conversations and the
//! sampling parameters open from the top right corner.
//!
//! Images come from the file dialog, the clipboard or a drop; WebP ones are sent as PNG, which
//! the server can decode.

use crate::api::types::{
    ChatAttachment, ChatCompletionRequest, ChatContentPart, ChatMessage, ChatMessageContent,
    ChatWireMessage, EnginePhase, ImageRows, ImageUrlPart, LoadStateKind, LoggedToolCall,
    RecentRequest, ResolvedSamplingInfo, SamplingDefaultsInfo, StreamOptions, TelemetrySnapshot,
};
use crate::api::worker::WorkerCommand;
use crate::components::kit;
use crate::components::markdown_view::{code_block, render_blocks, thinking};
use crate::format::{ago, fmt_num, fmt_u64, ktok, now_unix_s, secs};
use crate::i18n::{Lang, t, t_err};
use crate::markdown::{Block, parse_assistant_message};
use crate::state::{AppState, ConfirmAction, saved_to_chat_message};
use crate::storage::{ChatParams, SavedChat};
use crate::telemetry::{DisplayPhase, display_phase, ttft_seconds};
use crate::theme::FlyxPalette;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use cpui::{
    Align, Bitmap, BoxShadow, ClipboardImage, Container, FileDialog, Gradient, IconName, Key,
    Response, Shortcut, Sizing, Ui,
};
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
/// The conversation's and the composer's width.
const COLUMN_W: f32 = 760.0;
/// The height the page's tools take at its top; the conversation scrolls away under it.
const TOOLS_H: f32 = 56.0;
const BUBBLE_LINE_H: f32 = 23.0;

const NO_VISION_NOTE: &str = "Load a vision projector (mmproj) in Model settings to attach images.";

static CHAT_ID_SEQ: AtomicU64 = AtomicU64::new(1);

cpui::actions! {
    enum ChatToastAction {
        UndoDeleteChat = "flyx-chat-undo-delete",
    }
}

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
    bitmap_cache: HashMap<(u64, usize), Option<Bitmap>>,
    recent_cache: HashMap<String, RecentRequest>,
    editing_turn: Option<(usize, String)>,
    params_dirty: bool,
    undo_deleted: Option<DeletedChatUndo>,
    /// Per `(chat_scope, msg_idx, think_idx)`, once the user opened or folded it.
    think_open: HashMap<(String, usize, usize), bool>,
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
    OpenChat(String),
    DeleteChat(String),
    ClearAllChats,
    SendDraft,
    StopStream,
    EditSave(usize, String),
    Regenerate(usize),
    DeleteMessage(usize),
    RemoveAttachment(usize),
    ResetParams,
    GoToModelCurrent,
}

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let lang = state.lang;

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

    CHAT_LOCAL.with(|cell| {
        let mut local = cell.borrow_mut();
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
        update_think_timing(&mut local, state);
    });

    let picked_files: Option<Vec<PathBuf>> = ui
        .file_dialog_result(ATTACH_DIALOG_KEY)
        .map(|paths| paths.to_vec());
    let dropped_files: Vec<PathBuf> = ui.dropped_files().to_vec();
    if let Some(paths) = picked_files {
        attach_image_paths(state, &paths);
    }
    if !dropped_files.is_empty() && !state.chat.streaming {
        attach_image_paths(state, &dropped_files);
    }

    let model_loaded = state
        .telemetry
        .as_ref()
        .is_some_and(|tm| tm.model.loaded && tm.model.id.as_deref().is_some_and(|s| !s.is_empty()));
    let can_send = !state.offline && model_loaded && !state.chat.streaming;

    let mut action: Option<ChatAction> = None;
    let empty = state.chat.messages.is_empty();
    kit::panel(ui).fill().children(|ui| {
        if empty {
            let palette = FlyxPalette::from_ui(ui);
            ui.column()
                .w_fill()
                .h(Sizing::Grow(0.9))
                .justify_end()
                .items_center()
                .pb(22)
                .children(|ui| {
                    ui.text(t(lang, "What can I help with?"))
                        .text_size(20)
                        .text_color(palette.muted);
                });
        } else {
            // Per conversation, so each opens at its end.
            ui.key(("transcript", chat_scope(state)), |ui| {
                render_transcript(ui, state, can_send, &mut action);
            });
        }
        // The same key in both layouts, so the text field keeps its focus on the first send.
        ui.key("composer", |ui| {
            render_composer(ui, state, model_loaded, can_send, &mut action);
        });
        if empty {
            ui.column().h(Sizing::Grow(1.1)).children(|_| {});
        }
        ui.key("tools", |ui| {
            render_tools(ui, state, &mut action);
        });
    });

    // A slider writes once, when it is let go.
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

    if let Some(act) = action {
        handle_chat_action(ui, state, act);
    }
}

// ============================================================================
// The tools at the top right: new conversation, history, parameters
// ============================================================================

fn render_tools(ui: &mut Ui<'_>, state: &mut AppState, action: &mut Option<ChatAction>) {
    let lang = state.lang;
    let palette = FlyxPalette::from_ui(ui);
    let mut theme = ui.theme();
    theme.foreground = palette.muted;
    ui.row().absolute().top(12).right(12).gap(4).items_center().children(|ui| {
        if !state.chat.messages.is_empty() {
            ui.with_theme(theme, |ui| {
                if ui
                    .button(t(lang, "New conversation"))
                    .ghost()
                    .small()
                    .icon(IconName::Plus)
                    .clicked()
                {
                    *action = Some(ChatAction::NewChat);
                }
            });
        }
        // Keyed, so a popover stays open when the button before it comes or goes.
        ui.key("history", |ui| {
            let history = kit::quiet_icon(ui, IconName::History, &t(lang, "History"), true);
            ui.popover(&history).align(Align::End).w(320).children(|ui| {
                render_history(ui, state, action);
            });
        });
        ui.key("params", |ui| {
            if has_non_default_params(&state.chat.params) {
                theme.foreground = palette.accent;
            }
            let params = ui.with_theme(theme, |ui| {
                ui.button(t(lang, "Parameters"))
                    .ghost()
                    .small()
                    .icon(IconName::Settings)
                    .icon_only()
                    .tooltip(t(lang, "Parameters"))
                    .response()
            });
            ui.popover(&params).align(Align::End).w(380).children(|ui| {
                render_params(ui, state, action);
            });
        });
    });
}

fn render_history(ui: &mut Ui<'_>, state: &AppState, action: &mut Option<ChatAction>) {
    let lang = state.lang;
    let palette = FlyxPalette::from_ui(ui);
    if state.chat.chats.is_empty() {
        ui.text(t(lang, "No conversations yet. They are kept here as you chat."))
            .text_size(12.5)
            .muted()
            .w_fill();
        return;
    }
    kit::panel_head(ui, &t(lang, "History"), |ui| {
        let mut theme = ui.theme();
        theme.foreground = palette.muted;
        let clicked = ui.with_theme(theme, |ui| {
            ui.button(t(lang, "Delete all"))
                .ghost()
                .small()
                .disabled(state.chat.streaming)
                .offset(8, 0)
                .clicked()
        });
        if clicked {
            *action = Some(ChatAction::ClearAllChats);
            ui.close_popover();
        }
    });
    let now_s = now_unix_s();
    // Rows reach past the popover's padding, so their text lines up with the title.
    ui.column().w_fill().mx(-10).gap(2).children(|ui| {
        for chat in &state.chat.chats {
            let is_active = state.chat.active_chat_id.as_deref() == Some(chat.id.as_str());
            let title = if chat.title == "[Image]" {
                t(lang, "[Image]").into_owned()
            } else {
                truncate_chat_title(&chat.title, MAX_TITLE_CHARS)
            };
            let count = match chat.msgs.len() {
                1 => t(lang, "1 message").into_owned(),
                n => t(lang, &format!("{n} messages")).into_owned(),
            };
            let age = ago((chat.at as f64) / 1000.0, now_s);
            let meta = if age.is_empty() {
                count
            } else {
                format!("{} · {count}", t(lang, &age))
            };
            ui.key(&chat.id, |ui| {
                ui.row()
                    .w_fill()
                    .pl(10)
                    .pr(6)
                    .py(7)
                    .gap(6)
                    .rounded(8)
                    .items_center()
                    .when(is_active, |row| row.bg(palette.primary_soft))
                    .hover(|s| if is_active { s } else { s.bg(palette.surface_2) })
                    .children(|ui| {
                        let (_, opened) =
                            ui.column().w_fill().gap(1).children_with_response(|ui| {
                                ui.text(&title).text_size(13).truncate().w_fill();
                                ui.text(&meta)
                                    .text_size(12)
                                    .text_color(palette.faint)
                                    .truncate()
                                    .w_fill();
                            });
                        if opened.clicked() {
                            *action = Some(ChatAction::OpenChat(chat.id.clone()));
                            ui.close_popover();
                        }
                        if kit::quiet_icon(ui, IconName::Trash, &t(lang, "Delete"), true).clicked()
                        {
                            *action = Some(ChatAction::DeleteChat(chat.id.clone()));
                        }
                    });
            });
        }
    });
}

fn render_params(ui: &mut Ui<'_>, state: &mut AppState, action: &mut Option<ChatAction>) {
    let lang = state.lang;
    let has_images = !state.chat.attachments.is_empty();
    let thinking_active = thinking_enabled(state);
    let telemetry = state.telemetry.as_ref();
    let defaults = telemetry
        .and_then(|tm| tm.sampling_defaults.as_ref())
        .map(|sd| pick_sampling_defaults(sd, thinking_active, has_images));
    let default_of = |pick: fn(&ResolvedSamplingInfo) -> f64, otherwise: f64| {
        defaults.map(pick).filter(|v| v.is_finite()).unwrap_or(otherwise)
    };
    let temperature = default_of(|d| d.temperature.value, 0.7);
    let top_p = default_of(|d| d.top_p.value, 0.95);
    let presence = default_of(|d| d.presence_penalty.value, 0.0);
    let frequency = default_of(|d| d.frequency_penalty.value, 0.0);
    let top_k = defaults.map_or(20, |d| d.top_k.value.max(0));
    let max_context = telemetry.and_then(|tm| tm.model.context).unwrap_or(131_072).max(4096);

    kit::panel_head(ui, &t(lang, "Parameters"), |ui| {
        // Its padding aside, the icon ends where the fields do.
        ui.row().offset(6, 0).children(|ui| {
            let reset = t(lang, "Reset to the defaults");
            if kit::quiet_icon(ui, IconName::RotateCcw, &reset, true).clicked() {
                *action = Some(ChatAction::ResetParams);
            }
        });
    });

    let params = &mut state.chat.params;
    let mut changed = false;
    kit::field(ui, &t(lang, "System prompt"), "", |ui| {
        changed |= ui
            .textarea(&mut params.system_prompt)
            .multiline(3)
            .max_rows(6)
            .placeholder(t(lang, "Optional"))
            .w_fill()
            .changed();
    });
    ui.column().w_fill().pt(4).gap(8).children(|ui| {
        for (label, value, default, range) in [
            ("Temperature", &mut params.temperature, temperature, 0.0..=2.0),
            ("Top-P", &mut params.top_p, top_p, 0.0..=1.0),
            ("Presence penalty", &mut params.presence_penalty, presence, -2.0..=2.0),
            ("Frequency penalty", &mut params.frequency_penalty, frequency, -2.0..=2.0),
        ] {
            param_row(ui, &t(lang, label), |ui| {
                changed |= optional_decimal(ui, value, default, range);
            });
        }
        param_row(ui, "Top-K", |ui| {
            let mut value = params.top_k.map(|k| k.max(0) as u64);
            if optional_number(ui, &mut value, 500, &top_k.to_string()) {
                params.top_k = value.map(|k| k as i32);
                changed = true;
            }
        });
        param_row(ui, &t(lang, "Max tokens"), |ui| {
            let mut value = params.max_tokens.map(u64::from);
            if optional_number(ui, &mut value, u64::from(max_context), &t(lang, "Auto")) {
                params.max_tokens = value.filter(|n| *n > 0).map(|n| n as u32);
                changed = true;
            }
        });
        param_row(ui, &t(lang, "Seed"), |ui| {
            changed |= optional_number(ui, &mut params.seed, u64::MAX, &t(lang, "Random"));
        });
    });
    if changed {
        CHAT_LOCAL.with(|cell| cell.borrow_mut().params_dirty = true);
    }
}

fn param_row(ui: &mut Ui<'_>, label: &str, control: impl FnOnce(&mut Ui<'_>)) {
    ui.key(label, |ui| {
        ui.row().w_fill().h(30).gap(12).items_center().children(|ui| {
            ui.text(label).text_size(12.5).w(142).truncate();
            control(ui);
        });
    });
}

/// A slider and its figure; muted while the server's default holds.
fn optional_decimal(
    ui: &mut Ui<'_>,
    value: &mut Option<f64>,
    default: f64,
    range: std::ops::RangeInclusive<f64>,
) -> bool {
    let mut shown = value.unwrap_or(default).clamp(*range.start(), *range.end());
    let mut theme = ui.theme();
    if value.is_none() {
        theme.foreground = theme.muted_foreground;
    }
    let moved = ui.slider(&mut shown, range.clone()).step(0.05).w_fill().changed();
    let typed = ui.with_theme(theme, |ui| {
        ui.number_input(&mut shown, range)
            .step(0.05)
            .decimals(2)
            .no_steppers()
            .small()
            .w(56)
            .changed()
    });
    if moved || typed {
        *value = Some(round_2(shown));
    }
    moved || typed
}

/// A whole number typed as digits; left empty, the server's `default` holds.
fn optional_number(ui: &mut Ui<'_>, value: &mut Option<u64>, max: u64, default: &str) -> bool {
    let mut draft = ui.local("draft", String::new);
    if draft.parse::<u64>().ok() != *value {
        draft = value.map(|v| v.to_string()).unwrap_or_default();
    }
    // 19 digits always fit a u64.
    let changed = ui
        .text_input(&mut draft)
        .placeholder(default)
        .max_length(19)
        .small()
        .w_fill()
        .changed();
    if changed {
        draft.retain(|c| c.is_ascii_digit());
        *value = draft.parse::<u64>().ok().map(|v| v.min(max));
    }
    ui.local_mut("draft", String::new, |kept| *kept = draft);
    changed
}

fn round_2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Whether the next reply thinks first: the user's choice, else the server's setting.
fn thinking_enabled(state: &AppState) -> bool {
    state.chat.params.enable_thinking.unwrap_or_else(|| {
        state
            .telemetry
            .as_ref()
            .and_then(|tm| tm.server.enable_thinking)
            .unwrap_or(true)
    })
}

// ============================================================================
// The conversation
// ============================================================================

fn render_transcript(
    ui: &mut Ui<'_>,
    state: &AppState,
    can_send: bool,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let palette = FlyxPalette::from_ui(ui);
    let scope_key = chat_scope(state);
    ui.column().fill().children(|ui| {
        let (_, area) = ui.scroll().fill().stick_to_end().children_with_response(|ui| {
            ui.column().w_fill().items_center().px(24).pt(TOOLS_H).pb(20).children(|ui| {
                ui.column().w_fill().max_w(COLUMN_W).children(|ui| {
                    let last = state.chat.messages.len() - 1;
                    for (idx, msg) in state.chat.messages.iter().enumerate() {
                        let is_user = msg.role == "user";
                        ui.key(idx, |ui| {
                            ui.column()
                                .w_fill()
                                .pt(if idx == 0 {
                                    8
                                } else if is_user {
                                    26
                                } else {
                                    20
                                })
                                .children(|ui| {
                                    if is_user {
                                        render_user_message(ui, state, idx, can_send, action);
                                    } else {
                                        render_reply(
                                            ui,
                                            state,
                                            &scope_key,
                                            idx,
                                            idx == last,
                                            can_send,
                                            action,
                                        );
                                    }
                                });
                        });
                    }
                });
            });
        });

        // The text fades out under the tools and over the composer, clear of the scrollbar.
        let fade = |angle, solid| {
            Gradient::linear(angle, palette.surface, palette.surface.alpha(0.0)).from_at(solid)
        };
        ui.column()
            .absolute()
            .top(0)
            .left(0)
            .right(14)
            .h(TOOLS_H)
            .rounded_tl(12)
            .bg_gradient(fade(180.0, 0.74))
            .children(|_| {});
        ui.column()
            .absolute()
            .bottom(0)
            .left(0)
            .right(14)
            .h(20)
            .bg_gradient(fade(0.0, 0.1))
            .children(|_| {});

        if !ui.is_scrolled_to_end(&area) {
            ui.row().absolute().bottom(12).inset_x(0).justify_center().children(|ui| {
                let mut theme = ui.theme();
                theme.radius = 16.0;
                theme.control_height_sm = 32.0;
                theme.foreground = palette.muted;
                let clicked = ui.with_theme(theme, |ui| {
                    ui.button(t(lang, "Scroll to the end"))
                        .outline()
                        .small()
                        .icon(IconName::ArrowDown)
                        .icon_only()
                        .tooltip(t(lang, "Scroll to the end"))
                        .clicked()
                });
                if clicked {
                    ui.scroll_to_end(&area);
                }
            });
        }
    });
}

/// A message's icons, shown while the pointer is `over` the message or the keyboard on them.
fn message_tools(ui: &mut Ui<'_>, over: bool, f: impl FnOnce(&mut Ui<'_>)) {
    let seen = ui.animate("seen", if over { 1.0 } else { 0.0 });
    ui.row()
        .gap(2)
        .items_center()
        .opacity(seen)
        .focus_within(|s| s.opacity(1.0))
        .children(f);
}

fn render_user_message(
    ui: &mut Ui<'_>,
    state: &AppState,
    idx: usize,
    can_send: bool,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let palette = FlyxPalette::from_ui(ui);
    let msg = &state.chat.messages[idx];
    let editing = CHAT_LOCAL.with(|cell| {
        cell.borrow()
            .editing_turn
            .as_ref()
            .filter(|(turn, _)| *turn == idx)
            .map(|(_, text)| text.clone())
    });

    let over = ui.local("over", || false);
    let (_, area) = ui.column().w_fill().gap(6).items_end().children_with_response(|ui| {
        if !msg.attachments.is_empty() {
            ui.flow().w_fill().gap(8).justify_end().items_end().children(|ui| {
                for (i, att) in msg.attachments.iter().enumerate() {
                    ui.key(("image", i), |ui| {
                        render_thumbnail(ui, att, 240.0, 150.0);
                    });
                }
            });
        } else if msg.image_count > 0 {
            let label = if msg.image_count == 1 {
                "[1 image attached]".to_owned()
            } else {
                format!("[{} images attached]", msg.image_count)
            };
            ui.text(t(lang, &label)).text_size(12.5).text_color(palette.faint);
        }

        if let Some(text) = editing {
            render_edit(ui, lang, idx, text, can_send, !msg.attachments.is_empty(), action);
            return;
        }
        // The icons stand before the bubble, centred on its last line.
        const TOOLS_W: f32 = 3.0 * 30.0 + 8.0;
        let widest = (ui.available_width() - TOOLS_W).min(560.0);
        ui.row().gap(6).items_end().children(|ui| {
            ui.row().h(BUBBLE_LINE_H + 18.0).items_center().children(|ui| {
                message_tools(ui, over, |ui| {
                    let idle = !state.chat.streaming;
                    if kit::quiet_icon(ui, IconName::Edit, &t(lang, "Edit"), idle).clicked() {
                        CHAT_LOCAL.with(|cell| {
                            cell.borrow_mut().editing_turn = Some((idx, msg.content.clone()));
                        });
                    }
                    copy_tool(ui, lang, &msg.content);
                    if kit::quiet_icon(ui, IconName::Trash, &t(lang, "Delete"), idle).clicked() {
                        *action = Some(ChatAction::DeleteMessage(idx));
                    }
                });
            });
            if !msg.content.is_empty() {
                ui.column()
                    .max_w(widest)
                    .px(14)
                    .py(9)
                    .bg(palette.primary_soft)
                    .rounded(12)
                    .children(|ui| {
                        ui.text(&msg.content)
                            .text_size(14)
                            .line_height(BUBBLE_LINE_H)
                            .selectable();
                    });
            }
        });
    });
    let over = area.hovered();
    ui.local_mut("over", || false, |seen| *seen = over);
}

fn copy_tool(ui: &mut Ui<'_>, lang: Lang, text: &str) {
    if !text.is_empty() && kit::quiet_icon(ui, IconName::Copy, &t(lang, "Copy"), true).clicked() {
        ui.copy_text(text);
        ui.toast(t(lang, "Copied"));
    }
}

/// The sent message in a composer of its own; sending it drops what followed.
fn render_edit(
    ui: &mut Ui<'_>,
    lang: Lang,
    idx: usize,
    mut text: String,
    can_send: bool,
    has_images: bool,
    action: &mut Option<ChatAction>,
) {
    let (mut cancel, mut send) = (false, false);
    composer_box(ui, false).children(|ui| {
        ui.column().w_fill().px(8).pt(6).children(|ui| {
            growing_text(ui, &mut text, "");
        });
        ui.row().w_fill().gap(8).justify_end().children(|ui| {
            cancel = ui.button(t(lang, "Cancel")).ghost().small().clicked();
            send = ui
                .button(t(lang, "Send"))
                .primary()
                .small()
                .disabled(!can_send || (text.trim().is_empty() && !has_images))
                .clicked();
        });
    });
    if send {
        *action = Some(ChatAction::EditSave(idx, text.trim().to_owned()));
    }
    CHAT_LOCAL.with(|cell| {
        cell.borrow_mut().editing_turn = (!cancel && !send).then_some((idx, text));
    });
}

fn render_reply(
    ui: &mut Ui<'_>,
    state: &AppState,
    scope_key: &str,
    idx: usize,
    is_last: bool,
    can_send: bool,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let palette = FlyxPalette::from_ui(ui);
    let msg = &state.chat.messages[idx];
    let streaming = state.chat.streaming && is_last;

    let logged_calls = msg.id.as_deref().and_then(|id| {
        state
            .requests
            .entries
            .iter()
            .find(|e| e.id == id && !e.tool_calls.is_empty())
            .map(|e| e.tool_calls.as_slice())
    });
    let (content, tool_calls) = collect_tool_calls(&msg.content, logged_calls);
    let reasoning = (!msg.thinking.is_empty()).then_some(msg.thinking.as_str());
    let (thoughts, body): (Vec<Block>, Vec<Block>) =
        parse_assistant_message(&content, reasoning, streaming)
            .into_iter()
            .partition(|b| matches!(b, Block::Think { .. }));

    let over = ui.local("over", || false);
    let (_, area) = ui.column().w_fill().gap(10).children_with_response(|ui| {
        for (i, block) in thoughts.iter().enumerate() {
            if let Block::Think {
                content, complete, ..
            } = block
            {
                ui.key(("think", i), |ui| {
                    render_thought(ui, state, (scope_key, idx, i), content, *complete, streaming);
                });
            }
        }
        if !body.is_empty() {
            ui.column().w_fill().text_size(14).line_height(24).children(|ui| {
                render_blocks(ui, lang, &body);
            });
        }
        for (i, call) in tool_calls.iter().enumerate() {
            ui.key(("tool-call", i), |ui| {
                code_block(ui, lang, Some(&call.name), &call.arguments);
            });
        }
        if let Some(error) = &msg.error {
            ui.row().w_fill().gap(8).items_start().children(|ui| {
                ui.row().h(22).items_center().children(|ui| {
                    ui.icon(IconName::Alert).size(15).text_color(palette.bad);
                });
                ui.text(t_err(lang, error))
                    .line_height(22)
                    .text_color(palette.bad)
                    .w_fill()
                    .selectable();
            });
        }
        if streaming {
            ui.row().h(28).gap(8).items_center().children(|ui| {
                ui.spinner().size(13);
                ui.text(format_live_stream_status(state.telemetry.as_ref(), msg, lang))
                    .text_size(12)
                    .text_color(palette.faint)
                    .tabular_nums(true);
            });
        } else {
            render_reply_footer(ui, state, idx, is_last, over, can_send, action);
        }
    });
    let over = area.hovered();
    ui.local_mut("over", || false, |seen| *seen = over);
}

/// Reasoning: open while it is written, then folded, unless the user chose otherwise.
fn render_thought(
    ui: &mut Ui<'_>,
    state: &AppState,
    (scope_key, idx, nth): (&str, usize, usize),
    text: &str,
    complete: bool,
    streaming: bool,
) {
    let lang = state.lang;
    let key = (scope_key.to_owned(), idx, nth);
    let (seconds, chosen) = CHAT_LOCAL.with(|cell| {
        let local = cell.borrow();
        let live = &local.active_think;
        let seconds = if streaming && live.stream_id == state.chat.active_stream_id {
            live.finished_s
                .or_else(|| live.started_at.map(|t0| t0.elapsed().as_secs_f64()))
        } else {
            local.think_durations.get(&(scope_key.to_owned(), idx)).copied()
        };
        (seconds, local.think_open.get(&key).copied())
    });
    let word = t(lang, if complete { "Thought" } else { "Thinking" });
    let title = match seconds.filter(|s| *s >= 0.1) {
        Some(s) => format!("{word} · {}", secs(Some(s))),
        None => word.into_owned(),
    };
    let open = chosen.unwrap_or(!complete);
    if thinking(ui, &title, open, text) {
        CHAT_LOCAL.with(|cell| cell.borrow_mut().think_open.insert(key, !open));
    }
}

fn render_reply_footer(
    ui: &mut Ui<'_>,
    state: &AppState,
    idx: usize,
    is_last: bool,
    over: bool,
    can_send: bool,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let palette = FlyxPalette::from_ui(ui);
    let msg = &state.chat.messages[idx];
    let recent = msg.id.as_deref().and_then(|id| {
        state
            .telemetry
            .as_ref()
            .and_then(|tm| tm.recent.iter().find(|r| r.id.as_deref() == Some(id)))
            .cloned()
            .or_else(|| CHAT_LOCAL.with(|c| c.borrow().recent_cache.get(id).cloned()))
    });
    let (mut figures, details) = reply_figures(msg, recent.as_ref(), lang);
    if msg.stopped {
        figures.insert(0, t(lang, "stopped").into_owned());
    }
    let capped: Option<ImageRows> = msg
        .usage
        .as_ref()
        .and_then(|u| u.images.clone())
        .or_else(|| recent.as_ref().and_then(|r| r.images.clone()))
        .filter(|ir| ir.capped > 0);

    if let Some(ir) = capped {
        ui.text(format!(
            "{} · {} / {}",
            t(lang, "Image tokens capped"),
            fmt_u64(ir.tokens as u64),
            fmt_u64(ir.tokens_uncapped as u64),
        ))
        .text_size(12)
        .text_color(palette.warn)
        .tabular_nums(true)
        .w_fill();
    }
    ui.row().w_fill().h(28).gap(8).items_center().children(|ui| {
        if !figures.is_empty() {
            let line = ui
                .text(figures.join(" · "))
                .text_size(12)
                .text_color(palette.faint)
                .tabular_nums(true);
            line.when(!details.is_empty(), |line| line.tooltip(details.join("\n")));
        }
        // Past the first icon's own padding when it starts the row, so it meets the text's edge.
        let shift = if figures.is_empty() { -7 } else { 0 };
        ui.row().offset(shift, 0).children(|ui| {
            message_tools(ui, is_last || over || figures.is_empty(), |ui| {
                copy_tool(ui, lang, &msg.content);
                if is_last
                    && kit::quiet_icon(ui, IconName::Refresh, &t(lang, "Regenerate"), can_send)
                        .clicked()
                {
                    *action = Some(ChatAction::Regenerate(idx));
                }
                let idle = !state.chat.streaming;
                if kit::quiet_icon(ui, IconName::Trash, &t(lang, "Delete"), idle).clicked() {
                    *action = Some(ChatAction::DeleteMessage(idx));
                }
            });
        });
    });
}

fn render_thumbnail(ui: &mut Ui<'_>, att: &ChatAttachment, max_w: f32, max_h: f32) {
    let palette = FlyxPalette::from_ui(ui);
    if let Some(bmp) = get_or_decode_bitmap(att) {
        let (bw, bh) = bmp.size();
        let (tw, th) = fit_thumbnail_size(bw, bh, max_w, max_h);
        // Sized, for a container that clips takes no room from what it holds.
        ui.column()
            .size(tw, th)
            .rounded(8)
            .border(1, palette.border)
            .overflow_hidden()
            .children(|ui| {
                ui.image(&bmp).size(tw, th).alt(&att.name).tooltip(&att.name);
            });
    } else {
        ui.row()
            .h(40)
            .max_w(200)
            .px(12)
            .gap(8)
            .bg(palette.bg)
            .rounded(8)
            .items_center()
            .children(|ui| {
                ui.icon(IconName::FileImage).size(16).text_color(palette.faint);
                ui.text(&att.name).text_size(12.5).truncate();
            });
    }
}

// ============================================================================
// The composer
// ============================================================================

/// The rounded box text is written in; `lit` while files hover over the window.
fn composer_box<'u, 'a>(ui: &'u mut Ui<'a>, lit: bool) -> Container<'u, 'a> {
    let p = FlyxPalette::from_ui(ui);
    let edge = if lit { p.accent } else { p.border };
    let ground = if p.is_dark { p.surface.mix(p.text, 0.035) } else { p.surface };
    ui.column()
        .w_fill()
        .p(8)
        .gap(6)
        .bg(ground)
        .border(1, edge)
        .rounded(12)
        .box_shadow(BoxShadow::new(16, p.text.alpha(if p.is_dark { 0.0 } else { 0.06 })).offset(0, 3))
        .focus_within(|s| s.border(1, p.accent.alpha(0.55)).ring(3, p.ring.alpha(p.ring.a * 0.4)))
}

/// A text area as tall as its text, up to eight lines. By its own `max_rows` it stays a few pixels
/// short of its lines and shows a scrollbar, so unseen text of the same shape gives the height.
fn growing_text(ui: &mut Ui<'_>, text: &mut String, placeholder: &str) -> Response {
    let palette = FlyxPalette::from_ui(ui);
    let line = (ui.theme().font_size * 1.5).round();
    let most = line * 8.0;
    ui.column()
        .w_fill()
        .min_h(line)
        .max_h(most)
        .children(|ui| {
            // The space keeps the line a final break opens.
            ui.text(format_args!("{text}\u{200b}"))
                .line_height(line)
                .text_color(palette.text.alpha(0.0))
                .w_fill();
            let area = ui
                .column()
                .absolute()
                .inset(0)
                .children(|ui| {
                    ui.textarea(text)
                        .h_fill()
                        .unframed()
                        .autofocus()
                        .placeholder(placeholder)
                        .w_fill()
                        .response()
                });
            // A line just added scrolls the area before it has grown.
            let fits = ui
                .scroll_metrics(&area)
                .is_some_and(|m| m.max_offset() <= 0.0 && m.extent < most);
            if fits {
                ui.set_scroll_offset(&area, 0.0);
            }
            area
        })
}

/// Why nothing can be sent now.
fn blocked_reason(state: &AppState, model_loaded: bool) -> Option<&'static str> {
    if state.offline {
        return Some("The server does not answer.");
    }
    if model_loaded {
        return None;
    }
    Some(match display_phase(state.telemetry.as_ref()) {
        DisplayPhase::Connecting => "Connecting",
        DisplayPhase::Fetching => "The model is being downloaded.",
        DisplayPhase::Loading => "The model is loading.",
        _ if state
            .telemetry
            .as_ref()
            .is_some_and(|tm| tm.load.state == LoadStateKind::Failed) =>
        {
            "The last load failed. See Model."
        }
        _ => "No model loaded",
    })
}

fn render_composer(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    model_loaded: bool,
    can_send: bool,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let palette = FlyxPalette::from_ui(ui);
    let has_vision = state.telemetry.as_ref().is_some_and(|tm| tm.model.vision);
    // A reply under way can be stopped whatever became of the server.
    let blocked = blocked_reason(state, model_loaded).filter(|_| !state.chat.streaming);
    let has_input = !state.chat.draft.trim().is_empty() || !state.chat.attachments.is_empty();
    let files_hovering = ui.files_hovering() && !state.chat.streaming;

    // Enter while an input method composes picks its candidate.
    let send_by_enter = state.chat.composer_focused
        && !ui.input().shift
        && ui.input().preedit.is_empty()
        && ui.take_key(Key::Enter);
    let editing_active = CHAT_LOCAL.with(|c| c.borrow().editing_turn.is_some());
    let mut paste_image = !state.chat.streaming
        && !state.chat.composer_focused
        && !editing_active
        && ui.shortcut_pressed(Shortcut::command('v'));
    let mut attach = false;

    ui.column().w_fill().items_center().px(24).pb(20).children(|ui| {
        ui.column().w_fill().max_w(COLUMN_W).gap(10).children(|ui| {
            composer_box(ui, files_hovering)
                .disabled(blocked.is_some())
                .children(|ui| {
                    render_attachments(ui, state, has_vision, action);
                    let placeholder = if files_hovering {
                        "Drop image files to attach"
                    } else if has_vision {
                        "Message FLYX, or paste / drop an image. Enter sends, Shift+Enter for a new line."
                    } else {
                        "Message FLYX. Enter sends, Shift+Enter for a new line."
                    };
                    ui.column().w_fill().px(8).pt(6).children(|ui| {
                        let text = growing_text(ui, &mut state.chat.draft, &t(lang, placeholder));
                        state.chat.composer_focused = text.focused();
                        paste_image |= !state.chat.streaming && text.pasted();
                    });
                    attach = render_composer_bar(ui, state, has_vision, can_send && has_input, action);
                });
            if let Some(reason) = blocked {
                ui.text(t(lang, reason))
                    .text_size(12.5)
                    .text_color(palette.muted)
                    .text_align(Align::Center)
                    .w_fill();
            }
        });
    });

    if attach {
        ui.show_file_dialog(
            ATTACH_DIALOG_KEY,
            FileDialog::open_files()
                .title(t(lang, "Attach image"))
                .filter("Images", &["png", "jpg", "jpeg", "webp", "bmp", "gif"]),
        );
    }
    if paste_image && let Some(clip_img) = ui.clipboard_image() {
        attach_clipboard_image(state, clip_img);
    }
    if send_by_enter && can_send && has_input {
        *action = Some(ChatAction::SendDraft);
    }
}

/// The images to send, and what is wrong with them.
fn render_attachments(
    ui: &mut Ui<'_>,
    state: &AppState,
    has_vision: bool,
    action: &mut Option<ChatAction>,
) {
    let lang = state.lang;
    let palette = FlyxPalette::from_ui(ui);
    let mut remove = ui.theme();
    remove.secondary = palette.muted;
    remove.secondary_foreground = palette.surface;
    remove.radius = 9.0;
    remove.control_height_sm = 18.0;
    remove.font_size_sm = 9.0;
    if !state.chat.attachments.is_empty() {
        ui.flow().w_fill().px(8).pt(8).gap(14).children(|ui| {
            for (i, att) in state.chat.attachments.iter().enumerate() {
                ui.key(("attachment", i, &att.name), |ui| {
                    ui.column().children(|ui| {
                        render_thumbnail(ui, att, 112.0, 60.0);
                        ui.row().absolute().top(-7).right(-7).children(|ui| {
                            let clicked = ui.with_theme(remove, |ui| {
                                ui.button(t(lang, "Remove"))
                                    .small()
                                    .icon(IconName::Close)
                                    .icon_only()
                                    .tooltip(t(lang, "Remove"))
                                    .clicked()
                            });
                            if clicked {
                                *action = Some(ChatAction::RemoveAttachment(i));
                            }
                        });
                    });
                });
            }
        });
    }
    if let Some(error) = &state.chat.attachment_error {
        ui.column().w_fill().px(8).pt(4).children(|ui| {
            ui.text(t_err(lang, error))
                .text_size(12.5)
                .text_color(palette.bad)
                .w_fill();
        });
    } else if !has_vision && !state.chat.attachments.is_empty() {
        ui.row().w_fill().px(8).pt(4).gap(8).items_center().children(|ui| {
            ui.text(t(lang, NO_VISION_NOTE))
                .text_size(12.5)
                .text_color(palette.warn)
                .w_fill();
            if ui.button(t(lang, "Model settings")).link().small().clicked() {
                *action = Some(ChatAction::GoToModelCurrent);
            }
        });
    }
}

/// Attach, thinking, the context in use and send, on one centre line. True to pick files.
fn render_composer_bar(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    has_vision: bool,
    sendable: bool,
    action: &mut Option<ChatAction>,
) -> bool {
    let lang = state.lang;
    let palette = FlyxPalette::from_ui(ui);
    let streaming = state.chat.streaming;
    let mut attach = false;
    // Every control here is 32 high and fully round.
    let mut theme = ui.theme();
    theme.control_height_sm = 32.0;
    theme.radius = 16.0;
    ui.row().w_fill().gap(4).items_center().children(|ui| {
        let mut quiet = theme;
        quiet.foreground = palette.muted;
        quiet.font_size_sm = 14.0;
        attach = ui.with_theme(quiet, |ui| {
            ui.button(t(lang, "Attach image"))
                .ghost()
                .small()
                .icon(IconName::Image)
                .icon_only()
                .disabled(streaming)
                .tooltip(t(lang, if has_vision { "Attach image" } else { NO_VISION_NOTE }))
                .clicked()
        });

        let mut on = thinking_enabled(state);
        let mut chip = theme;
        chip.secondary = palette.primary_soft;
        if on {
            chip.foreground = palette.accent;
        }
        let changed = ui.with_theme(chip, |ui| {
            ui.toggle(&mut on, t(lang, "Thinking"))
                .small()
                .icon(IconName::Lightbulb)
                .changed()
        });
        if changed {
            state.chat.params.enable_thinking = Some(on);
            state.persist_store();
        }
        ui.spacer();

        let window = state.telemetry.as_ref().and_then(|tm| tm.model.context);
        if let (Some(used), Some(window)) = (context_used(&state.chat.messages), window) {
            ui.row().pr(8).children(|ui| {
                ui.text(format!("{} / {}", ktok(used), ktok(u64::from(window))))
                    .text_size(12)
                    .text_color(palette.faint)
                    .tabular_nums(true)
                    .tooltip(t(lang, "Context"));
            });
        }
        theme.font_size_sm = 15.0;
        if !streaming && !sendable {
            theme.accent = palette.faint;
        }
        ui.with_theme(theme, |ui| {
            if streaming {
                if ui
                    .button(t(lang, "Stop"))
                    .primary()
                    .small()
                    .icon(IconName::Stop)
                    .icon_only()
                    .tooltip(t(lang, "Stop the reply"))
                    .clicked()
                {
                    *action = Some(ChatAction::StopStream);
                }
            } else if ui
                .button(t(lang, "Send"))
                .primary()
                .small()
                .icon(IconName::ArrowUp)
                .icon_only()
                .disabled(!sendable)
                .tooltip(t(lang, "Send (Enter)"))
                .clicked()
            {
                *action = Some(ChatAction::SendDraft);
            }
        });
    });
    attach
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
        ChatAction::NewChat => {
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
                prune_think_state_from(&chat_scope(state), idx);
                state.sync_active_chat_to_store();
                dispatch_stream_for_current_messages(ui, state);
            }
        }

        ChatAction::Regenerate(idx) => {
            if state.chat.streaming {
                return;
            }
            if truncate_for_regenerate(&mut state.chat.messages, idx) {
                prune_think_state_from(&chat_scope(state), idx);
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
            state.persist_store();
        }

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

/// Names the open conversation in the page's own state; one not sent yet has no id.
fn chat_scope(state: &AppState) -> String {
    state
        .chat
        .active_chat_id
        .clone()
        .unwrap_or_else(|| "unsaved".to_owned())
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
    let scope_key = chat_scope(state);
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
        return Err("Unsupported image format (use PNG, JPEG, BMP, GIF, or WebP).".to_owned());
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

/// Generates a compact base-36 unique chat identifier.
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
/// History rules:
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

/// Whether the parameters popover holds a choice; thinking shows its own, in the composer.
fn has_non_default_params(p: &ChatParams) -> bool {
    !p.system_prompt.trim().is_empty()
        || p.temperature.is_some()
        || p.top_p.is_some()
        || p.top_k.is_some()
        || p.max_tokens.is_some()
        || p.presence_penalty.is_some()
        || p.frequency_penalty.is_some()
        || p.seed.is_some()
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
                let reading = t(lang, "reading the prompt");
                return match tm.state.prompt_tokens {
                    Some(prompt) => format!(
                        "{reading} · {} / {}",
                        fmt_u64(tm.state.prefilled.unwrap_or(0) as u64),
                        fmt_u64(prompt as u64),
                    ),
                    None => reading.into_owned(),
                };
            }
            EnginePhase::Decode => {
                let speed = tm.state.decode_tok_s.filter(|v| v.is_finite() && *v > 0.0);
                let parts: Vec<String> = speed
                    .map(|v| format!("{} tok/s", fmt_num(Some(v), 1)))
                    .into_iter()
                    .chain(tm.state.generated.map(|n| tokens(lang, n as u64)))
                    .collect();
                if !parts.is_empty() {
                    return parts.join(" · ");
                }
            }
            _ => return t(lang, "starting").into_owned(),
        }
    }
    if !msg.content.is_empty() || !msg.thinking.is_empty() {
        t(lang, "Streaming").into_owned()
    } else {
        t(lang, "Waiting for a reply").into_owned()
    }
}

/// `"1,234 tokens"` in `lang`.
fn tokens(lang: Lang, n: u64) -> String {
    t(lang, &format!("{} tokens", fmt_u64(n))).into_owned()
}

/// What a finished reply shows under it, and what its tooltip adds.
fn reply_figures(
    msg: &ChatMessage,
    recent: Option<&RecentRequest>,
    lang: Lang,
) -> (Vec<String>, Vec<String>) {
    let measured = |v: f64| v.is_finite() && v > 0.0;
    let mut figures = Vec::new();
    if let Some(speed) = recent.map(|r| r.decode_tok_s).filter(|v| measured(*v)) {
        figures.push(format!("{} tok/s", fmt_num(Some(speed), 1)));
    }
    let output = msg
        .usage
        .as_ref()
        .map(|u| u.completion_tokens)
        .or_else(|| recent.map(|r| r.output_tokens));
    if let Some(n) = output {
        figures.push(tokens(lang, n as u64));
    }
    if let Some(elapsed) = msg.elapsed.filter(|v| measured(*v)) {
        figures.push(secs(Some(elapsed)));
    }

    let mut details: Vec<String> = msg.model.iter().cloned().collect();
    if let Some(ttft) = msg.client_ttft.or_else(|| recent.and_then(ttft_seconds)) {
        details.push(format!("TTFT {}", secs(Some(ttft))));
    }
    if let Some(n) = recent.map(|r| r.tokens_per_round).filter(|v| measured(*v)) {
        details.push(format!("{} tok/round", fmt_num(Some(n), 2)));
    }
    let prompt = msg
        .usage
        .as_ref()
        .map(|u| u.prompt_tokens)
        .filter(|n| *n > 0)
        .or_else(|| recent.map(|r| r.prompt_tokens).filter(|n| *n > 0));
    if let Some(prompt) = prompt {
        let reused = msg
            .usage
            .as_ref()
            .and_then(|u| u.prompt_tokens_details.as_ref())
            .map(|d| d.cached_tokens)
            .filter(|n| *n > 0)
            .or_else(|| recent.map(|r| r.reused_tokens))
            .unwrap_or(0);
        let reused = format!(
            "{} of {} prompt tokens reused",
            fmt_u64(reused as u64),
            fmt_u64(prompt as u64)
        );
        details.push(t(lang, &reused).into_owned());
    }
    (figures, details)
}

/// The tokens the conversation holds after its last finished reply.
fn context_used(messages: &[ChatMessage]) -> Option<u64> {
    messages
        .iter()
        .rev()
        .find_map(|m| m.usage.as_ref())
        .map(|u| u.prompt_tokens as u64 + u.completion_tokens as u64)
        .filter(|n| *n > 0)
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
    fn context_in_use_comes_from_the_last_reply_with_usage() {
        let reply = |prompt, completion| ChatMessage {
            role: "assistant".into(),
            usage: Some(crate::api::types::ChatUsage {
                prompt_tokens: prompt,
                completion_tokens: completion,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(context_used(&[]), None);
        let mut messages = vec![reply(100, 20), reply(300, 50)];
        assert_eq!(context_used(&messages), Some(350));
        messages.push(ChatMessage {
            role: "user".into(),
            ..Default::default()
        });
        assert_eq!(context_used(&messages), Some(350));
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
