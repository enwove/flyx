// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The Requests page: the last requests (`GET /v1/requests?limit=50`, or telemetry's figures
//! where the server keeps no log) as a table, and one of them in full beside it.

use crate::api::types::{
    EnginePhase, RecentPlanInfo, RecentRequest, RequestLogEntry, TelemetrySnapshot,
};
use crate::api::worker::{RequestLogPollState, WorkerCommand};
use crate::components::kit::{Tone, badge, dot, figures, on_well, panel, snippet};
use crate::components::markdown_view::render_assistant_markdown;
use crate::format::{clock_hms, fmt_num, fmt_u64, secs};
use crate::i18n::{Lang, t, t_err};
use crate::state::{AppState, RequestReaderTab};
use crate::telemetry::{acceptance_pct, ttft_seconds};
use crate::theme::FlyxPalette;
use cpui::{Align, Color, CursorIcon, Element, IconName, Key, Text, Ui};
use serde_json::Value;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

thread_local! {
    static STATUS_FILTER: Cell<RequestStatusFilter> = const { Cell::new(RequestStatusFilter::All) };
    static SPLIT_WIDTH: Cell<f32> = const { Cell::new(360.0) };
    /// The arrow keys moved the open request: the table scrolls to it.
    static FOLLOW_SELECTED: Cell<bool> = const { Cell::new(false) };
    static PREVIEWS: RefCell<HashMap<String, Rc<(String, String)>>> = RefCell::default();
    static OPENED: RefCell<Option<Rc<Opened>>> = const { RefCell::new(None) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RequestStatusFilter {
    #[default]
    All,
    Ok,
    Error,
    Streaming,
}

impl RequestStatusFilter {
    pub const ALL: [Self; 4] = [Self::All, Self::Ok, Self::Error, Self::Streaming];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Ok => "Done",
            Self::Error => "Error",
            Self::Streaming => "Streaming",
        }
    }

    pub fn matches(self, entry: &RequestLogEntry) -> bool {
        match self {
            Self::All => true,
            Self::Ok => {
                entry.error.is_none()
                    && matches!(entry.status.as_str(), "stop" | "tool_calls" | "length")
            }
            Self::Error => entry.status == "error" || entry.error.is_some(),
            Self::Streaming => entry.stream,
        }
    }

    pub fn matches_recent(self, recent: &RecentRequest) -> bool {
        match self {
            Self::All => true,
            Self::Ok => {
                recent.error.is_none()
                    && matches!(recent.status.as_str(), "stop" | "tool_calls" | "length")
            }
            Self::Error => recent.status == "error" || recent.error.is_some(),
            Self::Streaming => true,
        }
    }
}

/// Maps short API tags from `/v1/requests` to HTTP endpoint paths.
pub fn endpoint_path(api: &str) -> &'static str {
    match api {
        "chat" => "/v1/chat/completions",
        "messages" => "/v1/messages",
        "responses" => "/v1/responses",
        "completions" => "/v1/completions",
        _ => "/v1/chat/completions",
    }
}

/// Short API display name for the requests table.
pub fn api_short_name(api: &str) -> &str {
    match api {
        "completions" => "text",
        "" => "chat",
        other => other,
    }
}

/// Human-readable request status label.
pub fn status_label(status: &str, cancel_reason: Option<&str>) -> &'static str {
    match status {
        "stop" => "Done",
        "tool_calls" => "Tool calls",
        "length" => "Length",
        "cancelled" => {
            if cancel_reason == Some("superseded") {
                "Replaced by a newer request"
            } else {
                "Cancelled"
            }
        }
        "error" => "Error",
        _ => "Unknown",
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum AssistantPart {
    Think(String),
    Text(String),
    Call { name: String, args: Value },
}

#[derive(Debug, Clone, PartialEq)]
pub enum ConversationStep {
    System(String),
    User { text: String, code: bool },
    Assistant(Vec<AssistantPart>),
    ToolResult { name: Option<String>, text: String },
}

fn value_parts_text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|item| match item {
                Value::String(s) if !s.is_empty() => Some(s.clone()),
                Value::Object(map) => {
                    if let Some(txt) = map.get("text").and_then(Value::as_str)
                        && !txt.is_empty()
                    {
                        return Some(txt.to_owned());
                    }
                    let ty = map.get("type").and_then(Value::as_str).unwrap_or("");
                    if matches!(ty, "image" | "image_url" | "input_image") {
                        Some("[image]".to_owned())
                    } else {
                        None
                    }
                }
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        other => other.to_string(),
    }
}

/// Normalizes Chat Completions, Messages, Responses, and Completions request payloads
/// into ordered conversation steps.
pub fn steps_of(entry: &RequestLogEntry) -> Vec<ConversationStep> {
    let q = &entry.request;
    let mut out: Vec<ConversationStep> = Vec::new();
    let mut names: HashMap<String, String> = HashMap::new();

    let push_asst = |out: &mut Vec<ConversationStep>, part: AssistantPart| {
        if let Some(ConversationStep::Assistant(parts)) = out.last_mut() {
            parts.push(part);
        } else {
            out.push(ConversationStep::Assistant(vec![part]));
        }
    };

    match entry.api.as_str() {
        "messages" => {
            if let Some(sys) = q.get("system") {
                let text = value_parts_text(sys);
                if !text.is_empty() {
                    out.push(ConversationStep::System(text));
                }
            }
            if let Some(msgs) = q.get("messages").and_then(Value::as_array) {
                for m in msgs {
                    let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
                    let content = m.get("content").unwrap_or(&Value::Null);
                    let blocks: Vec<Value> = match content {
                        Value::String(s) => {
                            vec![serde_json::json!({ "type": "text", "text": s })]
                        }
                        Value::Array(arr) => arr.clone(),
                        _ => Vec::new(),
                    };
                    for b in blocks {
                        let btype = b.get("type").and_then(Value::as_str).unwrap_or("");
                        if role == "assistant" {
                            match btype {
                                "thinking" => {
                                    let txt = b
                                        .get("thinking")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_owned();
                                    push_asst(&mut out, AssistantPart::Think(txt));
                                }
                                "tool_use" => {
                                    let id = b.get("id").and_then(Value::as_str).unwrap_or("");
                                    let name = b
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .unwrap_or("tool")
                                        .to_owned();
                                    if !id.is_empty() {
                                        names.insert(id.to_owned(), name.clone());
                                    }
                                    let args = b.get("input").cloned().unwrap_or(Value::Null);
                                    push_asst(&mut out, AssistantPart::Call { name, args });
                                }
                                "text" => {
                                    let txt = b
                                        .get("text")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_owned();
                                    push_asst(&mut out, AssistantPart::Text(txt));
                                }
                                _ => {}
                            }
                        } else if btype == "tool_result" {
                            let use_id = b
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let text =
                                value_parts_text(b.get("content").unwrap_or(&Value::Null));
                            out.push(ConversationStep::ToolResult {
                                name: names.get(use_id).cloned(),
                                text,
                            });
                        } else if btype == "text" {
                            let txt = b
                                .get("text")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_owned();
                            out.push(ConversationStep::User {
                                text: txt,
                                code: false,
                            });
                        } else {
                            out.push(ConversationStep::User {
                                text: format!("[{btype}]"),
                                code: false,
                            });
                        }
                    }
                }
            }
        }
        "responses" => {
            if let Some(instr) = q.get("instructions").and_then(Value::as_str)
                && !instr.is_empty()
            {
                out.push(ConversationStep::System(instr.to_owned()));
            }
            match q.get("input") {
                Some(Value::String(s)) => {
                    out.push(ConversationStep::User {
                        text: s.clone(),
                        code: false,
                    });
                }
                Some(Value::Array(items)) => {
                    for it in items {
                        let ty = it.get("type").and_then(Value::as_str).unwrap_or("");
                        let role = it.get("role").and_then(Value::as_str).unwrap_or("");
                        if ty == "function_call" {
                            let call_id =
                                it.get("call_id").and_then(Value::as_str).unwrap_or("");
                            let name = it
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("tool")
                                .to_owned();
                            if !call_id.is_empty() {
                                names.insert(call_id.to_owned(), name.clone());
                            }
                            let args = it.get("arguments").cloned().unwrap_or(Value::Null);
                            push_asst(&mut out, AssistantPart::Call { name, args });
                        } else if ty == "function_call_output" {
                            let call_id =
                                it.get("call_id").and_then(Value::as_str).unwrap_or("");
                            let text =
                                value_parts_text(it.get("output").unwrap_or(&Value::Null));
                            out.push(ConversationStep::ToolResult {
                                name: names.get(call_id).cloned(),
                                text,
                            });
                        } else if ty == "reasoning" {
                            let val = it
                                .get("content")
                                .or_else(|| it.get("summary"))
                                .unwrap_or(&Value::Null);
                            push_asst(&mut out, AssistantPart::Think(value_parts_text(val)));
                        } else if role == "assistant" {
                            let txt =
                                value_parts_text(it.get("content").unwrap_or(&Value::Null));
                            push_asst(&mut out, AssistantPart::Text(txt));
                        } else if matches!(role, "system" | "developer") {
                            let txt =
                                value_parts_text(it.get("content").unwrap_or(&Value::Null));
                            out.push(ConversationStep::System(txt));
                        } else {
                            let txt =
                                value_parts_text(it.get("content").unwrap_or(&Value::Null));
                            out.push(ConversationStep::User {
                                text: txt,
                                code: false,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        "completions" => {
            let text = value_parts_text(q.get("prompt").unwrap_or(&Value::Null));
            out.push(ConversationStep::User { text, code: true });
        }
        _ => {
            if let Some(msgs) = q.get("messages").and_then(Value::as_array) {
                for m in msgs {
                    let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
                    if matches!(role, "system" | "developer") {
                        let txt = value_parts_text(m.get("content").unwrap_or(&Value::Null));
                        out.push(ConversationStep::System(txt));
                    } else if role == "assistant" {
                        if let Some(rc) = m.get("reasoning_content").and_then(Value::as_str)
                            && !rc.is_empty()
                        {
                            push_asst(&mut out, AssistantPart::Think(rc.to_owned()));
                        }
                        let txt = value_parts_text(m.get("content").unwrap_or(&Value::Null));
                        if !txt.is_empty() {
                            push_asst(&mut out, AssistantPart::Text(txt));
                        }
                        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                            for c in calls {
                                let cid = c.get("id").and_then(Value::as_str).unwrap_or("");
                                let func = c.get("function");
                                let name = func
                                    .and_then(|f| f.get("name"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("tool")
                                    .to_owned();
                                if !cid.is_empty() {
                                    names.insert(cid.to_owned(), name.clone());
                                }
                                let args = func
                                    .and_then(|f| f.get("arguments"))
                                    .cloned()
                                    .unwrap_or(Value::Null);
                                push_asst(&mut out, AssistantPart::Call { name, args });
                            }
                        }
                    } else if role == "tool" {
                        let name = m
                            .get("name")
                            .and_then(Value::as_str)
                            .map(ToOwned::to_owned)
                            .or_else(|| {
                                m.get("tool_call_id")
                                    .and_then(Value::as_str)
                                    .and_then(|id| names.get(id).cloned())
                            });
                        let txt = value_parts_text(m.get("content").unwrap_or(&Value::Null));
                        out.push(ConversationStep::ToolResult { name, text: txt });
                    } else {
                        let txt = value_parts_text(m.get("content").unwrap_or(&Value::Null));
                        out.push(ConversationStep::User {
                            text: txt,
                            code: false,
                        });
                    }
                }
            }
        }
    }

    out
}

/// Extracts a single-line preview of the last user prompt in the request.
pub fn last_user_prompt(entry: &RequestLogEntry) -> String {
    for step in steps_of(entry).into_iter().rev() {
        if let ConversationStep::User { text, .. } = step {
            let compact = text.split_whitespace().collect::<Vec<_>>().join(" ");
            if !compact.is_empty() {
                return compact;
            }
        }
    }
    String::new()
}

/// Filters a request entry by API tag, status filter, and case-insensitive search query
/// (matching request ID, model, endpoint/API, prompt, response content, reasoning, tool names, error).
pub fn matches_request_filter(
    entry: &RequestLogEntry,
    api_filter: &str,
    status_filter: RequestStatusFilter,
    query: &str,
) -> bool {
    if !api_filter.is_empty() && entry.api != api_filter {
        return false;
    }
    if !status_filter.matches(entry) {
        return false;
    }
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return true;
    }
    if entry.id.to_ascii_lowercase().contains(&q)
        || entry.model.to_ascii_lowercase().contains(&q)
        || entry.api.to_ascii_lowercase().contains(&q)
        || endpoint_path(&entry.api).to_ascii_lowercase().contains(&q)
        || entry.content.to_ascii_lowercase().contains(&q)
        || entry.reasoning.to_ascii_lowercase().contains(&q)
        || entry
            .error
            .as_deref()
            .is_some_and(|e| e.to_ascii_lowercase().contains(&q))
        || entry
            .tool_calls
            .iter()
            .any(|tc| tc.name.to_ascii_lowercase().contains(&q))
    {
        return true;
    }
    last_user_prompt(entry).to_ascii_lowercase().contains(&q)
}

/// Filters a slice of requests returning matching indices in original order (capped to 50).
pub fn filter_request_indices(
    entries: &[RequestLogEntry],
    api_filter: &str,
    status_filter: RequestStatusFilter,
    query: &str,
) -> Vec<usize> {
    entries
        .iter()
        .take(50)
        .enumerate()
        .filter(|(_, e)| matches_request_filter(e, api_filter, status_filter, query))
        .map(|(i, _)| i)
        .collect()
}

/// Prefill throughput in tok/s for fresh (non-cached) prompt tokens.
pub fn entry_prefill_tok_s(entry: &RequestLogEntry) -> Option<f64> {
    let prefill_ms = entry.timing.as_ref()?.prefill_ms;
    if !prefill_ms.is_finite() || prefill_ms <= 0.0 {
        return None;
    }
    let fresh = entry
        .usage
        .prompt_tokens
        .saturating_sub(entry.usage.cached_tokens);
    if fresh == 0 {
        return None;
    }
    Some((fresh as f64 / prefill_ms) * 1000.0)
}

/// Prompt KV cache hit percentage (`0.0..=100.0`).
pub fn entry_cache_hit_pct(entry: &RequestLogEntry) -> Option<f64> {
    if entry.usage.prompt_tokens == 0 {
        return None;
    }
    let frac = (entry.usage.cached_tokens as f64 / entry.usage.prompt_tokens as f64)
        .clamp(0.0, 1.0);
    Some(frac * 100.0)
}

fn status_tone(status: &str) -> Tone {
    match status {
        "stop" => Tone::Ok,
        "tool_calls" => Tone::Info,
        "length" => Tone::Warn,
        "error" => Tone::Bad,
        _ => Tone::Neutral,
    }
}

fn status_lamp(p: &FlyxPalette, status: &str) -> Color {
    match status_tone(status) {
        Tone::Neutral => p.mem_other,
        tone => tone.colors(p).0,
    }
}

/// How a request ended: a lamp and a word.
pub fn render_status(ui: &mut Ui<'_>, lang: Lang, status: &str, cancel_reason: Option<&str>) {
    let p = FlyxPalette::from_ui(ui);
    let word = t(lang, status_label(status, cancel_reason));
    let lamp = status_lamp(&p, status);
    ui.row().w_fill().gap(7).items_center().children(|ui| {
        dot(ui, 6.0, lamp);
        let text = ui.text(&*word).text_size(13).truncate();
        if status == "error" {
            text.text_color(p.bad);
        }
    });
}

fn format_tool_args(args: &Value) -> String {
    if let Some(raw) = args.as_str() {
        if let Ok(parsed) = serde_json::from_str::<Value>(raw) {
            return serde_json::to_string_pretty(&parsed).unwrap_or_else(|_| raw.to_owned());
        }
        return raw.to_owned();
    }
    serde_json::to_string_pretty(args).unwrap_or_else(|_| args.to_string())
}

fn response_only_json(entry: &RequestLogEntry) -> Value {
    let timing = entry.timing.as_ref().map(|t| {
        serde_json::json!({
            "queue_ms": t.queue_ms,
            "prefill_ms": t.prefill_ms,
            "decode_ms": t.decode_ms,
            "grammar_ms": t.grammar_ms,
            "grammar_cached": t.grammar_cached,
            "decode_tok_s": t.decode_tok_s,
            "tokens_per_round": t.tokens_per_round,
        })
    });
    let calls: Vec<Value> = entry
        .tool_calls
        .iter()
        .map(|c| serde_json::json!({ "name": c.name, "arguments": c.arguments }))
        .collect();
    let hints = entry.client_hints.as_ref().map(|h| {
        serde_json::json!({
            "request_class": h.request_class,
            "compaction": h.compaction,
            "context_compacted": h.context_compacted,
        })
    });
    serde_json::json!({
        "id": entry.id,
        "api": entry.api,
        "model": entry.model,
        "started_at": entry.started_at,
        "finished_at": entry.finished_at,
        "stream": entry.stream,
        "status": entry.status,
        "error": entry.error,
        "cancel_reason": entry.cancel_reason,
        "ttft_ms": entry.ttft_ms,
        "usage": {
            "prompt_tokens": entry.usage.prompt_tokens,
            "cached_tokens": entry.usage.cached_tokens,
            "output_tokens": entry.usage.output_tokens,
            "images": entry.usage.images,
        },
        "timing": timing,
        "reasoning": entry.reasoning,
        "content": entry.content,
        "tool_calls": calls,
        "client_hints": hints,
    })
}

fn collect_parameter_chips(entry: &RequestLogEntry, lang: Lang) -> Vec<String> {
    let mut chips = Vec::new();
    let q = &entry.request;

    if let Some(hints) = &entry.client_hints {
        if let Some(cls) = hints.request_class.as_deref() {
            let label = match cls {
                "main" => Some("Main conversation"),
                "subagent" => Some("Subagent"),
                "workflow" => Some("Workflow"),
                "compaction" => Some("Conversation summary"),
                "auxiliary" => Some("Auxiliary request"),
                _ => None,
            };
            if let Some(l) = label {
                chips.push(format!("Claude Code · {}", t(lang, l)));
            }
        }
        let trigger_label = |v: &str| match v {
            "manual" => Some("Manual compaction"),
            "auto" => Some("Automatic compaction"),
            "reactive" => Some("Prompt exceeded the context"),
            _ => None,
        };
        if let Some(c) = hints.compaction.as_deref().and_then(trigger_label) {
            chips.push(t(lang, c).into_owned());
        }
        if let Some(c) = hints.context_compacted.as_deref().and_then(trigger_label) {
            chips.push(format!(
                "{} · {}",
                t(lang, "First turn after compaction"),
                t(lang, c)
            ));
        }
    }

    if let Some(temp) = q.get("temperature").and_then(Value::as_f64) {
        chips.push(format!("temperature {temp}"));
    }
    if let Some(mt) = q
        .get("max_tokens")
        .or_else(|| q.get("max_completion_tokens"))
        .or_else(|| q.get("max_output_tokens"))
        .and_then(Value::as_u64)
        && mt > 0
    {
        chips.push(format!("max_tokens {}", fmt_u64(mt)));
    }
    if entry.stream || q.get("stream").and_then(Value::as_bool) == Some(true) {
        chips.push(t(lang, "stream").into_owned());
    }

    let kwargs = q.get("chat_template_kwargs").and_then(Value::as_object);
    let effort = kwargs
        .and_then(|k| k.get("reasoning_effort"))
        .and_then(Value::as_str)
        .or_else(|| q.get("reasoning_effort").and_then(Value::as_str))
        .or_else(|| {
            q.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            q.get("output_config")
                .and_then(|o| o.get("effort"))
                .and_then(Value::as_str)
        });

    let thinking_off = q
        .get("thinking")
        .and_then(|t| t.get("type"))
        .and_then(Value::as_str)
        == Some("disabled")
        || kwargs
            .and_then(|k| k.get("enable_thinking"))
            .and_then(Value::as_bool)
            == Some(false)
        || q.get("enable_thinking").and_then(Value::as_bool) == Some(false)
        || effort == Some("none");

    if thinking_off {
        chips.push(t(lang, "thinking off").into_owned());
    }
    if let Some(eff) = effort
        && eff != "none"
    {
        chips.push(format!("effort {eff}"));
    }
    if q.get("response_format").is_some()
        || q.get("text").and_then(|t| t.get("format")).is_some()
        || q.get("output_config").and_then(|o| o.get("format")).is_some()
    {
        chips.push(t(lang, "JSON answer").into_owned());
    }

    chips
}

/// What the page's own code asks of its state once everything is drawn.
#[derive(Default)]
struct Asked {
    select: Option<String>,
    close: bool,
    step: isize,
    refresh: bool,
}

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let lang = state.lang;
    let p = FlyxPalette::from_ui(ui);
    let status_filter = STATUS_FILTER.get();
    // Nothing is written to the entries while they are drawn: they come back below.
    let entries = std::mem::take(&mut state.requests.entries);
    let has_log = matches!(state.requests.poll_state, Some(RequestLogPollState::Enabled(_)) | None);
    let recent = state.telemetry.as_ref().map_or(&[][..], |tm| &tm.recent[..]);
    let (api, query) = (&state.requests.api_filter, &state.requests.search);
    let shown = if has_log {
        filter_request_indices(&entries, api, status_filter, query)
    } else {
        let hits = |r: &RecentRequest| matches_recent_filter(r, api, status_filter, query);
        (0..recent.len()).filter(|&i| hits(&recent[i])).collect()
    };
    let filtered = status_filter != RequestStatusFilter::All || !api.is_empty() || !query.is_empty();
    let live = state.telemetry.as_ref().filter(|_| !filtered).and_then(live_line);

    let selected = (state.requests.selected_id.as_deref())
        .filter(|_| has_log)
        .and_then(|id| entries.iter().find(|e| e.id == id));
    let position = selected.and_then(|e| shown.iter().position(|&i| entries[i].id == e.id));
    let mut asked = Asked::default();
    if selected.is_some() {
        asked.close = ui.key_pressed(Key::Escape);
        asked.step = isize::from(ui.key_pressed(Key::Down)) - isize::from(ui.key_pressed(Key::Up));
    }

    let can_split = ui.available_width() >= 760.0;
    let alone = selected.is_some() && (state.requests.reader_wide || !can_split);
    let mut reader = selected.map(|entry| Reader {
        entry,
        recent: recent.iter().find(|r| r.id.as_deref() == Some(&*entry.id)),
        server_url: &state.server_url,
        lang,
        tab: &mut state.requests.reader_tab,
        wide: can_split.then_some(&mut state.requests.reader_wide),
    });
    panel(ui).fill().children(|ui| {
        if alone && let Some(reader) = &mut reader {
            reader.render(ui, &mut asked);
            return;
        }
        let total = if has_log { entries.len().min(50) } else { recent.len() };
        let count = if shown.len() < total {
            format!("{} / {total}", shown.len())
        } else if has_log {
            t(lang, &format!("{total} kept in memory")).into_owned()
        } else {
            let served = state.telemetry.as_ref().map_or(0, |tm| tm.totals.requests);
            t(lang, &format!("the last {total} of {}", fmt_u64(served))).into_owned()
        };
        let filters = (&mut state.requests.search, &mut state.requests.api_filter);
        render_toolbar(ui, lang, filters, &count, &mut asked);
        rule(ui, p.border);
        if let Some(note) = state.requests.poll_state.as_ref().and_then(poll_note) {
            ui.row().w_fill().px(24).pt(14).gap(8).items_center().children(|ui| {
                ui.icon(IconName::Info).size(15).text_color(p.faint);
                ui.text(t(lang, note)).text_size(12.5).muted().w_fill();
            });
        }

        let table = Table { lang, entries: &entries, recent, has_log, shown: &shown, live, position };
        let Some(reader) = &mut reader else {
            table.render(ui, &mut asked);
            return;
        };
        let mut width = SPLIT_WIDTH.get();
        ui.resizable(&mut width)
            .min(280)
            .max(560)
            .min_rest(420)
            .first(|ui| table.render(ui, &mut asked))
            .second(|ui| reader.render(ui, &mut asked));
        SPLIT_WIDTH.set(width);
    });

    if asked.step != 0 {
        let next = position.and_then(|at| at.checked_add_signed(asked.step));
        if let Some(&i) = next.and_then(|at| shown.get(at)) {
            asked.select = Some(entries[i].id.clone());
            FOLLOW_SELECTED.set(true);
        }
    }
    state.requests.entries = entries;
    if asked.close {
        state.requests.selected_id = None;
        state.requests.reader_wide = false;
    } else if asked.select.is_some() {
        state.requests.selected_id = asked.select;
    }
    if asked.refresh {
        state.send_cmd(WorkerCommand::NudgeTelemetry);
    }
}

/// Why there is no request log to read.
fn poll_note(poll: &RequestLogPollState) -> Option<&'static str> {
    match poll {
        RequestLogPollState::Disabled => Some(
            "Prompts and answers are not kept: the server runs with --no-request-log. Figures come from telemetry.",
        ),
        RequestLogPollState::Absent => Some(
            "This server keeps no request log (GET /v1/requests). Figures come from telemetry.",
        ),
        RequestLogPollState::Denied => Some(
            "The request log is readable from this machine, with --api-key, or with --no-auth on a trusted LAN.",
        ),
        RequestLogPollState::Enabled(_) => None,
    }
}

fn matches_recent_filter(
    recent: &RecentRequest,
    api_filter: &str,
    status_filter: RequestStatusFilter,
    query: &str,
) -> bool {
    let query = query.trim().to_ascii_lowercase();
    let has = |text: &str| text.to_ascii_lowercase().contains(&query);
    (api_filter.is_empty() || recent.label == api_filter)
        && status_filter.matches_recent(recent)
        && (has(&recent.label)
            || recent.id.as_deref().is_some_and(has)
            || recent.error.as_deref().is_some_and(has))
}

fn rule(ui: &mut Ui<'_>, color: Color) {
    ui.column().w_fill().h(1).bg(color).children(|_| {});
}

fn render_toolbar(
    ui: &mut Ui<'_>,
    lang: Lang,
    (search, api): (&mut String, &mut String),
    count: &str,
    asked: &mut Asked,
) {
    let width = ui.available_width();
    ui.row().w_fill().pl(24).pr(18).h(56).gap(10).items_center().children(|ui| {
        let hint = if width < 720.0 { "Search" } else { "Search prompts and answers" };
        ui.text_input(search)
            .placeholder(t(lang, hint))
            .icon(IconName::Search)
            .clearable()
            .small()
            .w((width - 500.0).clamp(130.0, 280.0));
        let mut status = STATUS_FILTER.get();
        on_well(ui, |ui| {
            ui.segmented(&mut status).small().children(|g| {
                for filter in RequestStatusFilter::ALL {
                    g.item(filter, t(lang, filter.label()));
                }
            });
        });
        STATUS_FILTER.set(status);
        let apis = [
            (String::new(), t(lang, "All APIs")),
            ("chat".to_owned(), "Chat".into()),
            ("messages".to_owned(), "Messages".into()),
            ("responses".to_owned(), "Responses".into()),
            ("completions".to_owned(), "Completions".into()),
        ];
        ui.select(api, &apis).small();
        ui.spacer();
        if width >= 680.0 {
            ui.text(count).text_size(12.5).muted().tabular_nums(true).truncate();
        }
        let refresh = ui.button(t(lang, "Refresh")).ghost().small().icon(IconName::Refresh);
        asked.refresh |= refresh.icon_only().tooltip(t(lang, "Refresh")).clicked();
    });
}

/// One line of the table: a request that ended, or the one being answered.
struct Line<'e> {
    /// The word for a request still running; what follows of a status is then empty.
    live: Option<&'static str>,
    status: &'e str,
    cancel_reason: Option<&'e str>,
    error: Option<&'e str>,
    finished_at: f64,
    api: &'e str,
    prompt: u32,
    output: u32,
    ttft: Option<f64>,
    tok_s: Option<f64>,
    tok_round: Option<f64>,
}

fn live_line(tm: &TelemetrySnapshot) -> Option<Line<'_>> {
    let st = &tm.state;
    let live = match st.phase {
        EnginePhase::Prefill => "Prefill",
        EnginePhase::Decode => "Decoding",
        _ => return None,
    };
    Some(Line {
        live: Some(live),
        status: "",
        cancel_reason: None,
        error: None,
        finished_at: 0.0,
        api: st.label.as_deref().unwrap_or(""),
        prompt: st.prompt_tokens.unwrap_or(0),
        output: st.generated.unwrap_or(0),
        ttft: None,
        tok_s: st.decode_tok_s,
        tok_round: None,
    })
}

fn entry_line(e: &RequestLogEntry) -> Line<'_> {
    let timing = e.timing.as_ref();
    Line {
        live: None,
        status: &e.status,
        cancel_reason: e.cancel_reason.as_deref(),
        error: e.error.as_deref(),
        finished_at: e.finished_at,
        api: api_short_name(&e.api),
        prompt: e.usage.prompt_tokens,
        output: e.usage.output_tokens,
        ttft: e.ttft_ms.map(|ms| ms / 1000.0),
        tok_s: timing.and_then(|tm| tm.decode_tok_s),
        tok_round: timing.and_then(|tm| tm.tokens_per_round),
    }
}

fn recent_line(r: &RecentRequest) -> Line<'_> {
    Line {
        live: None,
        status: &r.status,
        cancel_reason: r.cancel_reason.as_deref(),
        error: r.error.as_deref(),
        finished_at: r.finished_at,
        api: &r.label,
        prompt: r.prompt_tokens,
        output: r.output_tokens,
        ttft: ttft_seconds(r),
        tok_s: Some(r.decode_tok_s),
        tok_round: Some(r.tokens_per_round),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Column {
    /// The time, with the lamp of the state before it where the state has no column.
    LampTime,
    Time,
    Status,
    Input,
    Reply,
    Api,
    Prompt,
    Output,
    Ttft,
    TokS,
    TokRound,
}

impl Column {
    fn label(self) -> &'static str {
        match self {
            Self::LampTime | Self::Time => "Time",
            Self::Status => "Status",
            Self::Input => "Input",
            Self::Reply => "Reply",
            Self::Api => "API",
            Self::Prompt => "Prompt",
            Self::Output => "Output",
            Self::Ttft => "TTFT",
            Self::TokS => "Tok/s",
            Self::TokRound => "Tok/round",
        }
    }

    /// Its width, or `None` for what is left.
    fn width(self) -> Option<f32> {
        match self {
            Self::Input | Self::Reply => None,
            Self::Time | Self::Ttft | Self::TokS | Self::TokRound => Some(72.0),
            Self::LampTime => Some(78.0),
            Self::Status => Some(120.0),
            Self::Api => Some(88.0),
            Self::Prompt | Self::Output => Some(64.0),
        }
    }

    fn is_figure(self) -> bool {
        use Column::*;
        matches!(self, Prompt | Output | Ttft | TokS | TokRound)
    }

    /// What fits a table this wide.
    fn fitting(width: f32, has_text: bool) -> &'static [Column] {
        use Column::*;
        match width {
            _ if !has_text && width < 700.0 => &[Time, Status, Api, Prompt, Output, TokS],
            _ if !has_text => &[Time, Status, Api, Prompt, Output, Ttft, TokS, TokRound],
            w if w < 480.0 => &[LampTime, Input],
            w if w < 820.0 => &[LampTime, Input, Api, Output, Ttft, TokS],
            w if w < 1160.0 => &[Time, Status, Input, Api, Prompt, Output, Ttft, TokS],
            _ => &[Time, Status, Input, Reply, Api, Prompt, Output, Ttft, TokS, TokRound],
        }
    }
}

struct Table<'e> {
    lang: Lang,
    entries: &'e [RequestLogEntry],
    recent: &'e [RecentRequest],
    has_log: bool,
    shown: &'e [usize],
    live: Option<Line<'e>>,
    /// Where the open request stands in `shown`.
    position: Option<usize>,
}

impl Table<'_> {
    fn render(&self, ui: &mut Ui<'_>, asked: &mut Asked) {
        let p = FlyxPalette::from_ui(ui);
        let columns = Column::fitting(ui.available_width(), self.has_log);
        ui.column().fill().children(|ui| {
            if self.shown.is_empty() && self.live.is_none() {
                let none = if self.has_log { self.entries.is_empty() } else { self.recent.is_empty() };
                let said = if none { "No requests yet." } else { "Nothing matches." };
                ui.column().fill().center().children(|ui| {
                    ui.text(t(self.lang, said)).text_size(13).muted();
                });
                return;
            }
            ui.row().w_fill().px(24).h(36).gap(16).items_center().children(|ui| {
                for column in columns {
                    let label = ui.text(t(self.lang, column.label())).text_size(12);
                    fit(label.text_color(p.faint), *column);
                }
            });
            ui.column().w_fill().px(24).children(|ui| rule(ui, p.border));

            let lives = usize::from(self.live.is_some());
            let rows = lives + self.shown.len();
            let list = ui.list(rows).row_height(40).fill().show(|ui, row| {
                let open = row >= lives && self.position == Some(row - lives);
                // An entry of the log opens; what went wrong shows under the pointer.
                let index = row.checked_sub(lives).map(|at| self.shown[at]);
                let entry = index.filter(|_| self.has_log).map(|i| &self.entries[i]);
                let texts = entry.map(previews).unwrap_or_default();
                let recent = index.filter(|_| !self.has_log).map(|i| recent_line(&self.recent[i]));
                let line = entry.map(entry_line).or(recent);
                let Some(line) = line.as_ref().or(self.live.as_ref()) else { return };
                ui.row().fill().px(8).children(|ui| {
                    let cells = ui.row().fill().px(16).gap(16).items_center().rounded(8);
                    let cells = if open {
                        cells.bg(p.primary_soft)
                    } else {
                        cells.hover(|s| s.bg(p.bg))
                    };
                    let (_, response) = cells.children_with_response(|ui| {
                        self.render_line(ui, columns, line, (&texts.0, &texts.1));
                    });
                    if let Some(error) = line.error.filter(|e| !e.is_empty()) {
                        ui.tooltip(&response, t_err(self.lang, error));
                    }
                    if let Some(entry) = entry {
                        if response.hovered() {
                            ui.set_cursor(CursorIcon::Pointer);
                        }
                        if response.clicked() {
                            asked.select = Some(entry.id.clone());
                        }
                    }
                });
            });
            if FOLLOW_SELECTED.take()
                && let Some(at) = self.position
            {
                ui.scroll_to_row(&list, lives + at);
            }
        });
    }

    fn time(&self, line: &Line<'_>) -> String {
        match line.live {
            Some(_) => t(self.lang, "now").into_owned(),
            None => clock_hms(line.finished_at),
        }
    }

    fn render_line(
        &self,
        ui: &mut Ui<'_>,
        columns: &[Column],
        line: &Line<'_>,
        (input, reply): (&str, &str),
    ) {
        let p = FlyxPalette::from_ui(ui);
        let above_zero = |v: Option<f64>, decimals| fmt_num(v.filter(|&v| v > 0.0), decimals);
        for &column in columns {
            let said = match column {
                Column::LampTime => {
                    let lamp = if line.live.is_some() { p.jade } else { status_lamp(&p, line.status) };
                    ui.row().w(column.width().unwrap_or(0.0)).gap(8).items_center().children(|ui| {
                        dot(ui, 6.0, lamp);
                        ui.text(self.time(line)).text_size(13).muted().tabular_nums(true);
                    });
                    continue;
                }
                Column::Status => {
                    ui.row().w(column.width().unwrap_or(0.0)).children(|ui| match line.live {
                        Some(live) => {
                            ui.row().w_fill().gap(7).items_center().children(|ui| {
                                dot(ui, 6.0, p.jade);
                                ui.text(t(self.lang, live)).text_size(13).truncate();
                            });
                        }
                        None => {
                            render_status(ui, self.lang, line.status, line.cancel_reason);
                        }
                    });
                    continue;
                }
                Column::Time => self.time(line),
                Column::Input => match line.live {
                    Some(live) if columns[0] == Column::LampTime => t(self.lang, live).into_owned(),
                    _ => input.to_owned(),
                },
                Column::Reply => reply.to_owned(),
                Column::Api => line.api.to_owned(),
                Column::Prompt => fmt_u64(line.prompt.into()),
                Column::Output => fmt_u64(line.output.into()),
                Column::Ttft => secs(line.ttft.filter(|v| v.is_finite())),
                Column::TokS => above_zero(line.tok_s, 1),
                Column::TokRound => above_zero(line.tok_round, 2),
            };
            let quiet = matches!(column, Column::Time | Column::Reply | Column::Api);
            let cell = ui.text(said).text_size(13).tabular_nums(true);
            fit(if quiet { cell.muted() } else { cell }, column);
        }
    }
}

/// Gives a cell its column's width and side.
fn fit(cell: Element<'_, '_, Text>, column: Column) {
    let cell = match column.width() {
        Some(width) => cell.w(width),
        None => cell.w_fill(),
    };
    let align = if column.is_figure() { Align::End } else { Align::Start };
    cell.text_align(align).truncate();
}

/// The start of a request's last prompt and of its answer. A request in the log no longer
/// changes, so each is read once.
fn previews(entry: &RequestLogEntry) -> Rc<(String, String)> {
    let start = |text: &str| -> String {
        let words = text.split_whitespace().flat_map(|w| w.chars().chain([' ']));
        words.take(240).collect()
    };
    PREVIEWS.with_borrow_mut(|kept| {
        if kept.len() > 200 {
            kept.clear();
        }
        let read = || {
            let reply = match (&*entry.content, entry.tool_calls.first()) {
                ("", Some(call)) => &call.name,
                (content, _) => content,
            };
            Rc::new((start(&last_user_prompt(entry)), start(reply)))
        };
        kept.entry(entry.id.clone()).or_insert_with(read).clone()
    })
}

/// What the reader shows of the open request, laid out once.
struct Opened {
    id: String,
    steps: Vec<ConversationStep>,
    request_json: String,
    response_json: String,
}

fn opened(entry: &RequestLogEntry) -> Rc<Opened> {
    OPENED.with_borrow_mut(|kept| match kept {
        Some(open) if open.id == entry.id => open.clone(),
        _ => {
            let pretty = |v: &Value| serde_json::to_string_pretty(v).unwrap_or_default();
            let open = Rc::new(Opened {
                id: entry.id.clone(),
                steps: steps_of(entry),
                request_json: pretty(&entry.request),
                response_json: pretty(&response_only_json(entry)),
            });
            *kept = Some(open.clone());
            open
        }
    })
}

/// One request in full, beside the table or in its place.
struct Reader<'e> {
    entry: &'e RequestLogEntry,
    /// What telemetry says of the same request.
    recent: Option<&'e RecentRequest>,
    server_url: &'e str,
    lang: Lang,
    tab: &'e mut RequestReaderTab,
    /// Whether it takes the table's place, where the window leaves the choice.
    wide: Option<&'e mut bool>,
}

impl Reader<'_> {
    fn render(&mut self, ui: &mut Ui<'_>, asked: &mut Asked) {
        let p = FlyxPalette::from_ui(ui);
        let (lang, entry) = (self.lang, self.entry);
        ui.column().fill().children(|ui| {
            self.render_head(ui, asked);
            // A tab is padded by 12: its word stands under the title.
            ui.row().w_fill().px(12).children(|ui| {
                let tabs = [
                    (RequestReaderTab::Conversation, t(lang, "Conversation")),
                    (RequestReaderTab::Details, t(lang, "Details")),
                    (RequestReaderTab::RequestJson, t(lang, "Request JSON")),
                    (RequestReaderTab::ResponseJson, t(lang, "Response JSON")),
                ];
                ui.tabs(self.tab, &tabs).line();
            });
            rule(ui, p.border);
            let open = opened(entry);
            ui.key(("reader", &entry.id, *self.tab as u8), |ui| {
                ui.scroll().fill().children(|ui| {
                    let page = ui.column().w_fill().max_w(920).px(24).pt(20).pb(28);
                    page.children(|ui| match *self.tab {
                        RequestReaderTab::Conversation => self.render_conversation(ui, &open.steps),
                        RequestReaderTab::Details => self.render_details(ui),
                        RequestReaderTab::RequestJson => snippet(ui, lang, &open.request_json),
                        RequestReaderTab::ResponseJson => snippet(ui, lang, &open.response_json),
                    });
                });
            });
        });
    }

    fn render_head(&mut self, ui: &mut Ui<'_>, asked: &mut Asked) {
        let (lang, entry) = (self.lang, self.entry);
        let p = FlyxPalette::from_ui(ui);
        ui.row().w_fill().pl(24).pr(14).h(56).gap(10).items_center().children(|ui| {
            ui.text(clock_hms(entry.finished_at)).text_size(15).font_semibold().tabular_nums(true);
            ui.text(api_short_name(&entry.api)).text_size(13).muted();
            let word = t(lang, status_label(&entry.status, entry.cancel_reason.as_deref()));
            badge(ui, status_tone(&entry.status), true, &word);
            ui.spacer();
            ui.row().gap(2).items_center().layout_priority(1.0).children(|ui| {
                let tool = |ui: &mut Ui<'_>, icon, label: &str, tip: &str| {
                    let button = ui.button(t(lang, label)).ghost().small().icon(icon);
                    button.icon_only().tooltip(t(lang, tip)).clicked()
                };
                asked.step -= isize::from(tool(ui, IconName::ArrowUp, "Previous", "Previous"));
                asked.step += isize::from(tool(ui, IconName::ArrowDown, "Next", "Next"));
                ui.column().w(1).h(16).mx(6).bg(p.border).children(|_| {});
                if tool(ui, IconName::Link, "Copy link", "Copy a link to this request") {
                    ui.copy_text(format!("{}/#requests:{}", self.server_url, entry.id));
                    ui.toast(t(lang, "Copied"));
                }
                if let Some(wide) = &mut self.wide {
                    let (icon, tip) = if **wide {
                        (IconName::Shrink, "Show the list")
                    } else {
                        (IconName::Expand, "Fill the page")
                    };
                    **wide ^= tool(ui, icon, tip, tip);
                }
                asked.close |= tool(ui, IconName::Close, "Close", "Close (Esc)");
            });
        });
    }

    /// The figures of the request that telemetry or the log has.
    fn figures(&self) -> Vec<(&'static str, String)> {
        let (entry, recent) = (self.entry, self.recent);
        let timing = entry.timing.as_ref();
        let above_zero = |v: &f64| *v > 0.0;
        let decode = (timing.and_then(|tm| tm.decode_tok_s).filter(above_zero))
            .or(recent.map(|r| r.decode_tok_s).filter(above_zero));
        let round = (timing.and_then(|tm| tm.tokens_per_round).filter(above_zero))
            .or(recent.map(|r| r.tokens_per_round).filter(above_zero));
        let tok_s = |v: f64, decimals| format!("{} tok/s", fmt_num(Some(v), decimals));
        let total = (entry.finished_at - entry.started_at).max(0.0);
        [
            ("TTFT", entry.ttft_ms.filter(|v| v.is_finite()).map(|ms| secs(Some(ms / 1000.0)))),
            ("Prefill speed", entry_prefill_tok_s(entry).map(|v| tok_s(v, 0))),
            ("Decode speed", decode.map(|v| tok_s(v, 1))),
            ("Tok/round", round.map(|v| fmt_num(Some(v), 2))),
            ("Cache hit", entry_cache_hit_pct(entry).map(|v| format!("{v:.1}%"))),
            ("Total", Some(secs(Some(total)))),
        ]
        .into_iter()
        .filter_map(|(label, value)| Some((label, value?)))
        .collect()
    }

    fn render_conversation(&self, ui: &mut Ui<'_>, steps: &[ConversationStep]) {
        let (lang, entry) = (self.lang, self.entry);
        let p = FlyxPalette::from_ui(ui);
        let said: Vec<_> = self.figures().into_iter().map(|(l, v)| (t(lang, l), v)).collect();
        let said: Vec<(&str, &str)> = said.iter().map(|(l, v)| (&**l, &**v)).collect();
        ui.column().w_fill().gap(20).children(|ui| {
            figures(ui, &said);
            if let Some(error) = entry.error.as_deref().filter(|e| !e.is_empty()) {
                render_error(ui, lang, error);
            }
            rule(ui, p.border);

            let tools = entry.request.get("tools").and_then(Value::as_array);
            if let Some(tools) = tools.filter(|tools| !tools.is_empty()) {
                let names: Vec<&str> = tools.iter().filter_map(tool_name).collect();
                let count = format!("{} tool{}", tools.len(), if tools.len() == 1 { "" } else { "s" });
                turn(ui, "", |ui| {
                    fold(ui, &t(lang, &count), &names.join(", "), |ui| {
                        let json = serde_json::to_string_pretty(tools).unwrap_or_default();
                        ui.text(json).mono().text_size(12).line_height(19).w_fill().selectable();
                    });
                });
            }
            // A long conversation starts at what was asked last; the rest is one press away.
            let asked = steps.iter().rposition(|s| matches!(s, ConversationStep::User { .. }));
            let system = steps.iter().take_while(|s| matches!(s, ConversationStep::System(_))).count();
            let earlier = system..asked.unwrap_or(system);
            render_steps(ui, lang, &steps[..system], 0);
            if earlier.len() > 1 {
                let rest = earlier.len().to_string();
                turn(ui, "", |ui| {
                    fold(ui, &t(lang, "Earlier messages"), &rest, |ui| {
                        ui.column().w_fill().gap(20).children(|ui| {
                            render_steps(ui, lang, &steps[earlier.clone()], earlier.start);
                        });
                    });
                });
                render_steps(ui, lang, &steps[earlier.end..], earlier.end);
            } else {
                render_steps(ui, lang, &steps[system..], system);
            }
            self.render_reply(ui);
        });
    }

    fn render_reply(&self, ui: &mut Ui<'_>) {
        let (lang, entry) = (self.lang, self.entry);
        turn(ui, &t(lang, "Reply"), |ui| {
            if !entry.reasoning.is_empty() {
                render_thought(ui, lang, &entry.reasoning);
            }
            if !entry.content.is_empty() {
                ui.key("reply", |ui| {
                    render_assistant_markdown(ui, lang, &entry.content, None, false);
                });
            }
            for (i, call) in entry.tool_calls.iter().enumerate() {
                ui.key(("reply-call", i), |ui| render_call(ui, lang, &call.name, &call.arguments));
            }
            if entry.content.is_empty() && entry.tool_calls.is_empty() && entry.error.is_none() {
                let note = match (&*entry.status, entry.reasoning.is_empty()) {
                    ("length", true) => "Stopped at the token limit.",
                    ("length", false) => "Stopped at the token limit while thinking: no answer yet.",
                    _ => "No output.",
                };
                ui.text(t(lang, note)).text_size(13).muted().w_fill();
            }
            if !entry.content.is_empty() {
                ui.row().mx(-11).children(|ui| {
                    let copy = ui.button(t(lang, "Copy")).ghost().small().icon(IconName::Copy);
                    if copy.clicked() {
                        ui.copy_text(&entry.content);
                        ui.toast(t(lang, "Copied"));
                    }
                });
            }
        });
    }

    /// Everything about the request that is not what was said, a line each.
    fn facts(&self) -> Vec<(&'static str, String)> {
        let (lang, entry) = (self.lang, self.entry);
        let ms = |v: f64| secs(Some(v / 1000.0));
        let count = |n: u32| fmt_u64(n.into());
        let mut facts = vec![
            ("Model", entry.model.clone()),
            ("Endpoint", format!("POST {}", endpoint_path(&entry.api))),
            ("Time", format!("{} – {}", clock_hms(entry.started_at), clock_hms(entry.finished_at))),
            ("Prompt", format!("{} {}", count(entry.usage.prompt_tokens), t(lang, "tokens"))),
            ("Prompt reused", format!("{} {}", count(entry.usage.cached_tokens), t(lang, "tokens"))),
            ("Output", format!("{} {}", count(entry.usage.output_tokens), t(lang, "tokens"))),
        ];
        if let Some(images) = &entry.usage.images {
            let whole = if images.capped > 0 {
                format!(" / {}", count(images.tokens_uncapped))
            } else {
                String::new()
            };
            facts.push(("Image tokens", format!("{}{whole}", count(images.tokens))));
        }
        if let Some(tm) = &entry.timing {
            facts.push(("Queue time", ms(tm.queue_ms)));
            facts.push(("Prefill time", ms(tm.prefill_ms)));
            facts.push(("Decode time", ms(tm.decode_ms)));
            if tm.grammar_cached {
                facts.push(("Grammar", t(lang, "from the cache").into_owned()));
            } else if tm.grammar_ms > 0.0 {
                facts.push(("Grammar", ms(tm.grammar_ms)));
            }
        }
        if let Some(r) = self.recent
            && let Some(rate) = acceptance_pct(r.accepted_drafts, r.drafted)
        {
            let (accepted, drafted) = (count(r.accepted_drafts), count(r.drafted));
            facts.push(("Drafts accepted", format!("{accepted} / {drafted} ({rate:.0}%)")));
        }
        let parameters = collect_parameter_chips(entry, lang);
        if !parameters.is_empty() {
            facts.push(("Parameters", parameters.join(" · ")));
        }
        if let Some(plan) = self.recent.and_then(|r| r.plan.as_ref()) {
            facts.push(("Memory plan", format_recent_plan(plan)));
        }
        facts
    }

    fn render_details(&self, ui: &mut Ui<'_>) {
        let lang = self.lang;
        ui.column().w_fill().gap(12).children(|ui| {
            let line = |ui: &mut Ui<'_>, name: &str, value: &mut dyn FnMut(&mut Ui<'_>)| {
                ui.row().w_fill().gap(16).items_start().children(|ui| {
                    ui.text(t(lang, name)).text_size(13).line_height(20).muted().w(170);
                    ui.row().w_fill().gap(4).items_center().children(|ui| value(ui));
                });
            };
            line(ui, "Request ID", &mut |ui| {
                ui.text(&self.entry.id).mono().text_size(12.5).line_height(20).selectable();
                ui.row().my(-4).children(|ui| {
                    let copy = ui.button(t(lang, "Copy")).ghost().small().icon(IconName::Copy);
                    if copy.icon_only().tooltip(t(lang, "Copy")).clicked() {
                        ui.copy_text(&self.entry.id);
                        ui.toast(t(lang, "Copied"));
                    }
                });
            });
            for (name, value) in self.facts().iter().filter(|(_, value)| !value.is_empty()) {
                line(ui, name, &mut |ui| {
                    let text = ui.text(value).line_height(20).w_fill().selectable();
                    if matches!(*name, "Model" | "Endpoint") {
                        text.mono().text_size(12.5);
                    } else {
                        text.text_size(13).tabular_nums(true);
                    }
                });
            }
        });
    }
}

fn tool_name(tool: &Value) -> Option<&str> {
    let function = tool.get("function").unwrap_or(tool);
    function.get("name").or_else(|| tool.get("name")).and_then(Value::as_str)
}

fn render_error(ui: &mut Ui<'_>, lang: Lang, error: &str) {
    let p = FlyxPalette::from_ui(ui);
    ui.row().w_fill().pl(14).pr(8).py(8).gap(10).rounded(8).bg(p.bad_bg()).children(|ui| {
        ui.row().h(28).items_center().children(|ui| {
            ui.icon(IconName::Alert).size(16).text_color(p.bad);
        });
        ui.column().w_fill().py(4).children(|ui| {
            ui.text(t_err(lang, error)).text_size(13).line_height(20).w_fill().selectable();
        });
        let copy = ui.button(t(lang, "Copy")).ghost().small().icon(IconName::Copy);
        if copy.icon_only().tooltip(t(lang, "Copy")).clicked() {
            ui.copy_text(error);
            ui.toast(t(lang, "Copied"));
        }
    });
}

/// One turn of the conversation: who, in a column of their own, and what was said.
fn turn(ui: &mut Ui<'_>, who: &str, said: impl FnOnce(&mut Ui<'_>)) {
    let p = FlyxPalette::from_ui(ui);
    ui.row().w_fill().gap(16).items_start().children(|ui| {
        ui.text(who).text_size(12.5).line_height(22).font_medium().text_color(p.faint).w(84);
        ui.column().w_fill().gap(8).children(said);
    });
}

/// A line to press that opens what is under it, flush with the text around it.
fn fold(ui: &mut Ui<'_>, title: &str, aside: &str, body: impl FnOnce(&mut Ui<'_>)) {
    let title = if aside.is_empty() { title.to_owned() } else { format!("{title} · {aside}") };
    ui.column().w_fill().children(|ui| {
        ui.column().mx(-8).my(-4).children(|ui| {
            ui.collapsible(title).children(body);
        });
    });
}

fn characters(lang: Lang, text: &str) -> String {
    let count = format!("{} characters", fmt_u64(text.chars().count() as u64));
    t(lang, &count).into_owned()
}

fn render_thought(ui: &mut Ui<'_>, lang: Lang, thought: &str) {
    let title = format!("Thought · {} characters", fmt_u64(thought.chars().count() as u64));
    fold(ui, &t(lang, &title), "", |ui| {
        ui.text(thought).text_size(13).line_height(21).muted().w_fill().selectable();
    });
}

fn render_call(ui: &mut Ui<'_>, lang: Lang, name: &str, args: &Value) {
    let p = FlyxPalette::from_ui(ui);
    ui.column().w_fill().gap(8).children(|ui| {
        ui.row().h(22).gap(7).items_center().children(|ui| {
            ui.icon(IconName::Wrench).size(14).text_color(p.muted);
            ui.text(if name.is_empty() { "tool" } else { name }).mono().text_size(12.5);
        });
        snippet(ui, lang, &format_tool_args(args));
    });
}

/// `steps`, the first being the conversation's `first`.
fn render_steps(ui: &mut Ui<'_>, lang: Lang, steps: &[ConversationStep], first: usize) {
    for (i, step) in steps.iter().enumerate() {
        ui.key(("step", first + i), |ui| match step {
            ConversationStep::System(text) => turn(ui, &t(lang, "System"), |ui| {
                fold(ui, &t(lang, "System prompt"), &characters(lang, text), |ui| {
                    ui.text(text).text_size(13).line_height(21).w_fill().selectable();
                });
            }),
            ConversationStep::User { text, code } => turn(ui, &t(lang, "User"), |ui| {
                let text = ui.text(if text.is_empty() { "-" } else { text }).w_fill().selectable();
                if *code {
                    text.mono().text_size(12.5).line_height(20);
                } else {
                    text.text_size(14).line_height(22);
                }
            }),
            ConversationStep::Assistant(parts) => turn(ui, &t(lang, "Assistant"), |ui| {
                for (i, part) in parts.iter().enumerate() {
                    ui.key(("part", i), |ui| match part {
                        AssistantPart::Think(thought) if !thought.is_empty() => {
                            render_thought(ui, lang, thought);
                        }
                        AssistantPart::Text(text) if !text.is_empty() => {
                            render_assistant_markdown(ui, lang, text, None, false);
                        }
                        AssistantPart::Call { name, args } => render_call(ui, lang, name, args),
                        _ => {}
                    });
                }
            }),
            ConversationStep::ToolResult { name, text } => turn(ui, "", |ui| {
                let size = characters(lang, text);
                let aside = name.as_ref().map_or_else(|| size.clone(), |n| format!("{n} · {size}"));
                fold(ui, &t(lang, "Tool result"), &aside, |ui| {
                    ui.text(text).mono().text_size(12).line_height(19).w_fill().selectable();
                });
            }),
        });
    }
}

fn format_recent_plan(plan: &RecentPlanInfo) -> String {
    let mut parts = vec![format!("Plan epoch {}", plan.epoch)];
    if let Some(dp) = plan.device_positions {
        parts.push(format!("gpu_pos={dp}"));
    }
    if let Some(pr) = plan.prefill_rows {
        parts.push(format!("prefill_rows={pr}"));
    }
    if let Some(ch) = plan.copies_host {
        parts.push(format!("copies_host={ch}"));
    }
    if let Some(ref note) = plan.note
        && !note.is_empty()
    {
        parts.push(note.clone());
    }
    parts.join(" · ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::{LoggedToolCall, RequestLogUsage, RequestTiming};

    fn sample_entry(
        id: &str,
        api: &str,
        status: &str,
        stream: bool,
        model: &str,
        content: &str,
        error: Option<&str>,
    ) -> RequestLogEntry {
        let request = match api {
            "responses" => serde_json::json!({
                "model": model,
                "instructions": "You are helpful.",
                "input": "Explain speculative decoding."
            }),
            "completions" => serde_json::json!({
                "model": model,
                "prompt": "Explain speculative decoding."
            }),
            _ => serde_json::json!({
                "model": model,
                "messages": [
                    { "role": "system", "content": "You are helpful." },
                    { "role": "user", "content": "Explain speculative decoding." }
                ]
            }),
        };
        RequestLogEntry {
            id: id.to_owned(),
            api: api.to_owned(),
            model: model.to_owned(),
            started_at: 1000.0,
            finished_at: 1002.5,
            stream,
            request,
            status: status.to_owned(),
            error: error.map(ToOwned::to_owned),
            cancel_reason: None,
            usage: RequestLogUsage {
                prompt_tokens: 1000,
                cached_tokens: 600,
                output_tokens: 200,
                images: None,
            },
            ttft_ms: Some(120.0),
            timing: Some(RequestTiming {
                queue_ms: 5.0,
                prefill_ms: 200.0,
                decode_ms: 1000.0,
                grammar_ms: 0.0,
                grammar_cached: false,
                decode_tok_s: Some(200.0),
                tokens_per_round: Some(3.25),
            }),
            reasoning: "Let me think.".to_owned(),
            content: content.to_owned(),
            tool_calls: vec![LoggedToolCall {
                name: "read_file".to_owned(),
                arguments: serde_json::json!({"path": "README.md"}),
            }],
            client_hints: None,
        }
    }

    #[test]
    fn filters_requests_by_status_api_and_search() {
        let entries = vec![
            sample_entry("req-1", "chat", "stop", true, "qwen3-32b", "Draft tokens.", None),
            sample_entry(
                "req-2",
                "messages",
                "error",
                false,
                "llama-8b",
                "",
                Some("Not enough VRAM"),
            ),
            sample_entry(
                "req-3",
                "responses",
                "tool_calls",
                true,
                "qwen3-32b",
                "Calling tool.",
                None,
            ),
        ];

        assert_eq!(
            filter_request_indices(&entries, "", RequestStatusFilter::All, ""),
            vec![0, 1, 2]
        );
        assert_eq!(
            filter_request_indices(&entries, "", RequestStatusFilter::Ok, ""),
            vec![0, 2]
        );
        assert_eq!(
            filter_request_indices(&entries, "", RequestStatusFilter::Error, ""),
            vec![1]
        );
        assert_eq!(
            filter_request_indices(&entries, "", RequestStatusFilter::Streaming, ""),
            vec![0, 2]
        );
        assert_eq!(
            filter_request_indices(&entries, "messages", RequestStatusFilter::All, ""),
            vec![1]
        );
        // Matches endpoint path
        assert_eq!(
            filter_request_indices(&entries, "", RequestStatusFilter::All, "/v1/responses"),
            vec![2]
        );
        // Matches model name
        assert_eq!(
            filter_request_indices(&entries, "", RequestStatusFilter::All, "LLAMA-8B"),
            vec![1]
        );
        // Matches request ID
        assert_eq!(
            filter_request_indices(&entries, "", RequestStatusFilter::All, "req-3"),
            vec![2]
        );
        // Matches prompt content
        assert_eq!(
            filter_request_indices(&entries, "", RequestStatusFilter::All, "speculative"),
            vec![0, 1, 2]
        );
        // Matches error text
        assert_eq!(
            filter_request_indices(&entries, "", RequestStatusFilter::All, "vram"),
            vec![1]
        );
        // Matches tool call name
        assert_eq!(
            filter_request_indices(&entries, "", RequestStatusFilter::Ok, "read_file"),
            vec![0, 2]
        );
    }

    #[test]
    fn parses_steps_across_all_four_api_shapes() {
        let chat = sample_entry("c1", "chat", "stop", false, "m", "ok", None);
        let chat_steps = steps_of(&chat);
        assert_eq!(chat_steps.len(), 2);
        assert!(matches!(&chat_steps[0], ConversationStep::System(s) if s == "You are helpful."));
        assert_eq!(last_user_prompt(&chat), "Explain speculative decoding.");

        let mut msg = sample_entry("m1", "messages", "stop", false, "m", "ok", None);
        msg.request = serde_json::json!({
            "system": "Sys prompt",
            "messages": [
                { "role": "user", "content": [{ "type": "text", "text": "Run tests" }] },
                { "role": "assistant", "content": [
                    { "type": "thinking", "thinking": "Plan" },
                    { "type": "tool_use", "id": "t1", "name": "bash", "input": {"cmd": "cargo test"} }
                ]},
                { "role": "user", "content": [
                    { "type": "tool_result", "tool_use_id": "t1", "content": "ok" }
                ]}
            ]
        });
        let msg_steps = steps_of(&msg);
        assert_eq!(msg_steps.len(), 4);
        assert!(matches!(
            &msg_steps[3],
            ConversationStep::ToolResult { name: Some(n), text } if n == "bash" && text == "ok"
        ));

        let mut resp = sample_entry("r1", "responses", "stop", false, "m", "ok", None);
        resp.request = serde_json::json!({
            "instructions": "Be terse.",
            "input": "Hello Responses"
        });
        let resp_steps = steps_of(&resp);
        assert_eq!(resp_steps.len(), 2);
        assert_eq!(last_user_prompt(&resp), "Hello Responses");

        let mut comp = sample_entry("p1", "completions", "stop", false, "m", "ok", None);
        comp.request = serde_json::json!({ "prompt": "fn main() {" });
        let comp_steps = steps_of(&comp);
        assert!(matches!(
            &comp_steps[0],
            ConversationStep::User { text, code: true } if text == "fn main() {"
        ));
    }

    #[test]
    fn computes_prefill_and_kv_cache_metrics() {
        let e = sample_entry("e1", "chat", "stop", true, "m", "hi", None);
        // 400 fresh tokens / 200 ms = 2000 tok/s
        assert!((entry_prefill_tok_s(&e).unwrap() - 2000.0).abs() < 1e-6);
        // 600 / 1000 = 60%
        assert!((entry_cache_hit_pct(&e).unwrap() - 60.0).abs() < 1e-6);
        assert_eq!(endpoint_path("chat"), "/v1/chat/completions");
        assert_eq!(endpoint_path("messages"), "/v1/messages");
        assert_eq!(endpoint_path("responses"), "/v1/responses");
        assert_eq!(endpoint_path("completions"), "/v1/completions");
    }
}
