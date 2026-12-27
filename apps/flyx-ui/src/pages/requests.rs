// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Full-height split-pane Requests inspector (`GET /v1/requests?limit=50`) with
//! telemetry fallback, multi-API conversation decoding, timing & speculation
//! metrics, active plan metadata, and raw JSON inspection.

use crate::api::types::{
    EnginePhase, LoggedToolCall, RecentPlanInfo, RecentRequest, RequestLogEntry,
};
use crate::api::worker::{RequestLogPollState, WorkerCommand};
use crate::components::kit::{Tone, dot};
use crate::components::markdown_view::render_assistant_markdown;
use crate::format::{clock_hms, fmt_num, fmt_u64, secs};
use crate::i18n::{Lang, t, t_err};
use crate::state::{AppState, RequestReaderTab};
use crate::telemetry::{acceptance_pct, ttft_seconds};
use crate::theme::FlyxPalette;
use cpui::{IconName, Key, Rect, Ui};
use serde_json::Value;
use std::cell::Cell;
use std::collections::HashMap;

thread_local! {
    static STATUS_FILTER: Cell<RequestStatusFilter> = const { Cell::new(RequestStatusFilter::All) };
    static SPLIT_WIDTH: Cell<f32> = const { Cell::new(410.0) };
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
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Ok => "OK",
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

/// How a request ended: a lamp and a word, with what went wrong under the pointer.
pub fn render_status(
    ui: &mut Ui<'_>,
    lang: Lang,
    status: &str,
    cancel_reason: Option<&str>,
    error: Option<&str>,
) {
    let p = FlyxPalette::from_ui(ui);
    let word = t(lang, status_label(status, cancel_reason));
    let lamp = match status_tone(status) {
        Tone::Neutral => p.mem_other,
        tone => tone.colors(&p).0,
    };
    let (_, response) = ui.row().w_fill().gap(7).items_center().children_with_response(|ui| {
        dot(ui, 6.0, lamp);
        let text = ui.text(&*word).text_size(13).truncate();
        if status == "error" {
            text.text_color(p.bad);
        }
    });
    if let Some(error) = error.filter(|e| !e.is_empty()) {
        ui.tooltip(&response, t_err(lang, error));
    }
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
        chips.push(format!("max {} tokens", fmt_u64(mt)));
    }
    if entry.stream || q.get("stream").and_then(Value::as_bool) == Some(true) {
        chips.push("stream".to_owned());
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
        chips.push("thinking off".to_owned());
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
        chips.push("JSON answer".to_owned());
    }

    chips
}

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    let mut status_filter = STATUS_FILTER.with(Cell::get);
    let log_available = matches!(
        state.requests.poll_state,
        Some(RequestLogPollState::Enabled(_)) | None
    );

    let filtered_indices = filter_request_indices(
        &state.requests.entries,
        &state.requests.api_filter,
        status_filter,
        &state.requests.search,
    );

    // Keyboard navigation when detail pane is open (matches requests.js)
    if let Some(ref open_id) = state.requests.selected_id.clone()
        && log_available
    {
        if ui.key_pressed(Key::Escape) {
            state.requests.selected_id = None;
            state.requests.reader_wide = false;
        } else if ui.key_pressed(Key::Down) {
            if let Some(pos) = filtered_indices
                .iter()
                .position(|&idx| state.requests.entries[idx].id == *open_id)
                && let Some(&next_idx) = filtered_indices.get(pos + 1)
            {
                state.requests.selected_id = Some(state.requests.entries[next_idx].id.clone());
            }
        } else if ui.key_pressed(Key::Up)
            && let Some(pos) = filtered_indices
                .iter()
                .position(|&idx| state.requests.entries[idx].id == *open_id)
            && pos > 0
        {
            let prev_idx = filtered_indices[pos - 1];
            state.requests.selected_id = Some(state.requests.entries[prev_idx].id.clone());
        }
    }

    let selected_entry: Option<RequestLogEntry> = if log_available {
        state.requests.selected_id.as_deref().and_then(|id| {
            state
                .requests
                .entries
                .iter()
                .find(|e| e.id == id)
                .cloned()
        })
    } else {
        None
    };

    let mut select_id: Option<Option<String>> = None;
    let mut refresh_requested = false;
    let mut step_delta: isize = 0;

    let poll_note = match &state.requests.poll_state {
        Some(RequestLogPollState::Disabled) => Some(
            "Prompts and answers are not kept: the server runs with --no-request-log. Figures come from telemetry.",
        ),
        Some(RequestLogPollState::Absent) => Some(
            "This server keeps no request log (GET /v1/requests). Figures come from telemetry.",
        ),
        Some(RequestLogPollState::Denied) => Some(
            "The request log is readable from this machine, with --api-key, or with --no-auth on a trusted LAN.",
        ),
        _ => None,
    };

    let active_in_flight = state.telemetry.as_ref().and_then(|tm| {
        if matches!(tm.state.phase, EnginePhase::Prefill | EnginePhase::Decode) {
            Some((
                tm.state.phase,
                tm.state.label.clone().unwrap_or_else(|| "request".to_owned()),
                tm.state.id.clone(),
                tm.state.prompt_tokens.unwrap_or(0),
                tm.state.prefilled.unwrap_or(0),
                tm.state.generated.unwrap_or(0),
                tm.state.decode_tok_s,
            ))
        } else {
            None
        }
    });

    ui.column().fill().gap(10).children(|ui| {
        // Top toolbar
        ui.row()
            .w_fill()
            .px(14)
            .py(10)
            .gap(10)
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .flex_wrap()
            .items_center()
            .children(|ui| {
                ui.heading(t(lang, "Requests"));

                // Search input
                ui.text_input(&mut state.requests.search)
                    .placeholder(t(lang, "Search prompts and answers"))
                    .icon(IconName::Search)
                    .clearable()
                    .small()
                    .w(240);

                // Status filter pills (All / OK / Error / Streaming)
                ui.segmented(&mut status_filter).small().children(|g| {
                    g.item(RequestStatusFilter::All, t(lang, "All"));
                    g.item(RequestStatusFilter::Ok, t(lang, "OK"));
                    g.item(RequestStatusFilter::Error, t(lang, "Error"));
                    g.item(RequestStatusFilter::Streaming, t(lang, "Streaming"));
                });

                // API endpoint filter (All / Chat / Messages / Responses)
                let api_options: Vec<(String, &str)> = vec![
                    (String::new(), "All APIs"),
                    ("chat".to_owned(), "Chat"),
                    ("messages".to_owned(), "Messages"),
                    ("responses".to_owned(), "Responses"),
                ];
                ui.select(&mut state.requests.api_filter, &api_options)
                    .small();

                ui.spacer();

                let count_text = if log_available {
                    let total = state.requests.entries.len().min(50);
                    let shown = filtered_indices.len();
                    if shown == total {
                        format!("{} {}", fmt_u64(total as u64), t(lang, "kept in memory"))
                    } else {
                        format!(
                            "{} / {} {}",
                            fmt_u64(shown as u64),
                            fmt_u64(total as u64),
                            t(lang, "kept in memory")
                        )
                    }
                } else {
                    let recent_len = state
                        .telemetry
                        .as_ref()
                        .map_or(0, |tm| tm.recent.len());
                    let total_req = state
                        .telemetry
                        .as_ref()
                        .map_or(0, |tm| tm.totals.requests);
                    format!(
                        "{} {} / {}",
                        t(lang, "Recent"),
                        fmt_u64(recent_len as u64),
                        fmt_u64(total_req)
                    )
                };
                ui.text(count_text).text_sm().muted();

                if ui
                    .button(t(lang, "Refresh"))
                    .outline()
                    .small()
                    .icon(IconName::Refresh)
                    .clicked()
                {
                    refresh_requested = true;
                }
            });

        if let Some(note) = poll_note {
            ui.alert(t(lang, note)).warning();
        }

        // Active in-flight streaming indicator
        if let Some((phase, label, id, prompt_tok, prefilled, generated, tps)) = &active_in_flight
        {
            ui.row()
                .w_fill()
                .px(12)
                .py(7)
                .gap(10)
                .bg(palette.ok_bg())
                .border(1, palette.hint_ok_border())
                .rounded(6)
                .items_center()
                .children(|ui| {
                    ui.canvas(8, 8).pointer_events_none().paint(move |p| {
                        p.rounded(Rect::new(0.0, 0.0, 8.0, 8.0), 4.0, palette.jade);
                    });
                    let phase_str = match phase {
                        EnginePhase::Prefill => format!(
                            "Streaming in progress ({label}): prefill {prefilled} / {prompt_tok} tokens"
                        ),
                        _ => format!(
                            "Streaming in progress ({label}): {generated} tokens{}",
                            tps.map(|v| format!(" · {} tok/s", fmt_num(Some(v), 1)))
                                .unwrap_or_default()
                        ),
                    };
                    ui.text(phase_str).text_sm().font_medium();
                    if let Some(rid) = id {
                        ui.spacer();
                        ui.text(rid).text_sm().mono().muted();
                    }
                });
        }

        // Main content: full list, split pane, or wide detail inspector
        if let Some(ref entry) = selected_entry {
            let matched_recent = state
                .telemetry
                .as_ref()
                .and_then(|tm| tm.recent.iter().find(|r| r.id.as_deref() == Some(&entry.id)))
                .cloned();
            let global_plan_epoch = state
                .telemetry
                .as_ref()
                .and_then(|tm| tm.plan.as_ref())
                .map(|p| (p.dynamic, p.epoch, p.off.clone()));
            let entries_snapshot = state.requests.entries.clone();
            let open_id = entry.id.clone();

            if state.requests.reader_wide {
                render_detail_inspector(
                    ui,
                    palette,
                    lang,
                    entry,
                    matched_recent.as_ref(),
                    global_plan_epoch.as_ref(),
                    &state.server_url,
                    &mut state.requests.reader_tab,
                    &mut state.requests.reader_wide,
                    &mut select_id,
                    &mut step_delta,
                );
            } else {
                let mut split_w = SPLIT_WIDTH.with(Cell::get);
                ui.resizable(&mut split_w)
                    .min(280)
                    .max(660)
                    .min_rest(380)
                    .first(|ui| {
                        render_request_list_pane(
                            ui,
                            palette,
                            lang,
                            &entries_snapshot,
                            &filtered_indices,
                            Some(open_id.as_str()),
                            true,
                            &mut select_id,
                        );
                    })
                    .second(|ui| {
                        render_detail_inspector(
                            ui,
                            palette,
                            lang,
                            entry,
                            matched_recent.as_ref(),
                            global_plan_epoch.as_ref(),
                            &state.server_url,
                            &mut state.requests.reader_tab,
                            &mut state.requests.reader_wide,
                            &mut select_id,
                            &mut step_delta,
                        );
                    });
                SPLIT_WIDTH.with(|c| c.set(split_w));
            }
        } else if log_available {
            let entries_snapshot = state.requests.entries.clone();
            render_request_list_pane(
                ui,
                palette,
                lang,
                &entries_snapshot,
                &filtered_indices,
                None,
                false,
                &mut select_id,
            );
        } else {
            let recent: Vec<RecentRequest> = state
                .telemetry
                .as_ref()
                .map(|tm| tm.recent.clone())
                .unwrap_or_default();
            render_telemetry_fallback_list(
                ui,
                palette,
                lang,
                &recent,
                &state.requests.api_filter,
                status_filter,
                &state.requests.search,
            );
        }
    });

    STATUS_FILTER.with(|c| c.set(status_filter));

    if refresh_requested {
        state.send_cmd(WorkerCommand::NudgeTelemetry);
    }
    if let Some(next_sel) = select_id {
        if next_sel.is_none() {
            state.requests.reader_wide = false;
        }
        state.requests.selected_id = next_sel;
    } else if step_delta != 0
        && let Some(ref cur_id) = state.requests.selected_id
        && let Some(pos) = filtered_indices
            .iter()
            .position(|&idx| state.requests.entries[idx].id == *cur_id)
    {
        let next_pos = pos as isize + step_delta;
        if next_pos >= 0
            && (next_pos as usize) < filtered_indices.len()
        {
            let idx = filtered_indices[next_pos as usize];
            state.requests.selected_id = Some(state.requests.entries[idx].id.clone());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_request_list_pane(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    entries: &[RequestLogEntry],
    filtered_indices: &[usize],
    selected_id: Option<&str>,
    compact: bool,
    select_id: &mut Option<Option<String>>,
) {
    ui.column()
        .fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .overflow_hidden()
        .children(|ui| {
            // Header strip
            ui.row()
                .w_fill()
                .px(12)
                .py(7)
                .gap(8)
                .bg(palette.surface_2)
                .items_center()
                .children(|ui| {
                    ui.text(t(lang, "Time")).text_sm().font_medium().muted().w(74);
                    ui.text(t(lang, "Endpoint")).text_sm().font_medium().muted().w(if compact { 126 } else { 150 });
                    ui.text(t(lang, "Status")).text_sm().font_medium().muted().w(76);
                    if !compact {
                        ui.text(t(lang, "Input")).text_sm().font_medium().muted().w_fill();
                    }
                    ui.text(t(lang, "Tokens")).text_sm().font_medium().muted().w(96);
                    ui.text(t(lang, "Speed")).text_sm().font_medium().muted().w(72);
                });
            ui.separator();

            if filtered_indices.is_empty() {
                ui.column().fill().center().p(24).children(|ui| {
                    let msg = if entries.is_empty() {
                        t(lang, "No requests yet.")
                    } else {
                        t(lang, "Nothing matches.")
                    };
                    ui.empty(msg).icon(IconName::List);
                });
                return;
            }

            ui.scroll().fill().children(|ui| {
                ui.column().w_fill().children(|ui| {
                    for &idx in filtered_indices {
                        let e = &entries[idx];
                        let is_selected = selected_id == Some(e.id.as_str());
                        let dot_col = status_tone(&e.status).colors(&palette).0;
                        let badge_bg = status_tone(&e.status).colors(&palette).1;
                        let row_bg = if is_selected {
                            palette.primary_soft
                        } else if e.status == "error" {
                            palette.error_row_bg()
                        } else {
                            palette.surface
                        };
                        let hover_bg = if is_selected {
                            palette.primary_soft
                        } else {
                            palette.surface_2.alpha(0.55)
                        };
                        let prompt_preview = last_user_prompt(e);
                        let output_preview = if !e.content.is_empty() {
                            e.content.split_whitespace().collect::<Vec<_>>().join(" ")
                        } else if !e.tool_calls.is_empty() {
                            format!(
                                "→ {}",
                                e.tool_calls
                                    .iter()
                                    .map(|c| c.name.as_str())
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            )
                        } else if let Some(ref err) = e.error {
                            err.clone()
                        } else {
                            "—".to_owned()
                        };
                        let tps = e
                            .timing
                            .as_ref()
                            .and_then(|tm| tm.decode_tok_s)
                            .filter(|v| *v > 0.0);

                        ui.key(("req-row", &e.id), |ui| {
                            let (_, resp) = ui
                                .column()
                                .w_fill()
                                .px(12)
                                .py(8)
                                .gap(4)
                                .bg(row_bg)
                                .hover(|s| s.bg(hover_bg))
                                .children_with_response(|ui| {
                                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                                        // Time + status dot
                                        ui.row().w(74).gap(6).items_center().children(|ui| {
                                            ui.canvas(7, 7).pointer_events_none().paint(move |p| {
                                                p.rounded(Rect::new(0.0, 0.0, 7.0, 7.0), 3.5, dot_col);
                                            });
                                            ui.text(clock_hms(e.finished_at))
                                                .mono()
                                                .text_size(12.0)
                                                .muted();
                                        });

                                        // Endpoint pill
                                        ui.row()
                                            .w(if compact { 126 } else { 150 })
                                            .items_center()
                                            .children(|ui| {
                                                let ep_label = if compact {
                                                    endpoint_path(&e.api)
                                                        .strip_prefix("/v1")
                                                        .unwrap_or(endpoint_path(&e.api))
                                                } else {
                                                    endpoint_path(&e.api)
                                                };
                                                ui.row()
                                                    .px(6)
                                                    .py(2)
                                                    .bg(palette.surface_2)
                                                    .rounded(4)
                                                    .children(|ui| {
                                                        ui.text(ep_label)
                                                            .mono()
                                                            .text_size(11.0)
                                                            .truncate();
                                                    });
                                            });

                                        // Status badge
                                        ui.row().w(76).items_center().children(|ui| {
                                            let st_lbl = match e.status.as_str() {
                                                "stop" => "OK",
                                                "tool_calls" => "Tools",
                                                "length" => "Length",
                                                "cancelled" => "Cancel",
                                                "error" => "Error",
                                                _ => "Other",
                                            };
                                            ui.row()
                                                .px(6)
                                                .py(2)
                                                .bg(badge_bg)
                                                .rounded(4)
                                                .children(|ui| {
                                                    ui.text(st_lbl)
                                                        .text_size(11.0)
                                                        .font_medium()
                                                        .text_color(dot_col);
                                                });
                                        });

                                        // Input preview in full-width mode
                                        if !compact {
                                            let preview = if prompt_preview.is_empty() {
                                                "—".to_owned()
                                            } else {
                                                prompt_preview.clone()
                                            };
                                            ui.text(preview)
                                                .text_size(12.5)
                                                .truncate()
                                                .w_fill();
                                        }

                                        // Tokens
                                        ui.text(format!(
                                            "{}→{}",
                                            fmt_u64(e.usage.prompt_tokens as u64),
                                            fmt_u64(e.usage.output_tokens as u64)
                                        ))
                                        .mono()
                                        .text_size(12.0)
                                        .muted()
                                        .w(96);

                                        // Decode tok/s
                                        ui.text(
                                            tps.map(|v| format!("{} t/s", fmt_num(Some(v), 1)))
                                                .unwrap_or_else(|| "-".to_owned()),
                                        )
                                        .mono()
                                        .text_size(12.0)
                                        .text_color(if tps.is_some() {
                                            palette.text
                                        } else {
                                            palette.faint
                                        })
                                        .w(72);
                                    });

                                    // Compact subline: prompt / reply preview
                                    if compact {
                                        let sub = if !prompt_preview.is_empty() {
                                            prompt_preview
                                        } else {
                                            output_preview
                                        };
                                        ui.text(sub)
                                            .text_size(12.0)
                                            .muted()
                                            .truncate()
                                            .w_fill();
                                    }
                                });
                            if resp.clicked() {
                                *select_id = Some(Some(e.id.clone()));
                            }
                            ui.separator();
                        });
                    }
                });
            });
        });
}

fn render_telemetry_fallback_list(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    recent: &[RecentRequest],
    api_filter: &str,
    status_filter: RequestStatusFilter,
    query: &str,
) {
    let q = query.trim().to_ascii_lowercase();
    let filtered: Vec<&RecentRequest> = recent
        .iter()
        .filter(|r| {
            if !api_filter.is_empty() && r.label != api_filter {
                return false;
            }
            if !status_filter.matches_recent(r) {
                return false;
            }
            if q.is_empty() {
                return true;
            }
            r.label.to_ascii_lowercase().contains(&q)
                || r.id
                    .as_deref()
                    .is_some_and(|id| id.to_ascii_lowercase().contains(&q))
                || r.error
                    .as_deref()
                    .is_some_and(|e| e.to_ascii_lowercase().contains(&q))
        })
        .collect();

    ui.column()
        .fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .overflow_hidden()
        .children(|ui| {
            ui.row()
                .w_fill()
                .px(12)
                .py(7)
                .gap(8)
                .bg(palette.surface_2)
                .items_center()
                .children(|ui| {
                    ui.text(t(lang, "Time")).text_sm().font_medium().muted().w(84);
                    ui.text(t(lang, "API")).text_sm().font_medium().muted().w(100);
                    ui.text(t(lang, "Status")).text_sm().font_medium().muted().w(110);
                    ui.text(t(lang, "Tokens")).text_sm().font_medium().muted().w(120);
                    ui.text(t(lang, "TTFT")).text_sm().font_medium().muted().w(84);
                    ui.text(t(lang, "Speed")).text_sm().font_medium().muted().w(96);
                    ui.text(t(lang, "Tok/round")).text_sm().font_medium().muted().w_fill();
                });
            ui.separator();

            if filtered.is_empty() {
                ui.column().fill().center().p(24).children(|ui| {
                    ui.empty(t(lang, "No requests yet.")).icon(IconName::List);
                });
                return;
            }

            ui.scroll().fill().children(|ui| {
                ui.column().w_fill().children(|ui| {
                    for (idx, r) in filtered.iter().enumerate() {
                        let dot_col = status_tone(&r.status).colors(&palette).0;
                        ui.key(("recent-row", idx), |ui| {
                            ui.row()
                                .w_fill()
                                .px(12)
                                .py(8)
                                .gap(8)
                                .items_center()
                                .children(|ui| {
                                    ui.row().w(84).gap(6).items_center().children(|ui| {
                                        ui.canvas(7, 7).pointer_events_none().paint(move |p| {
                                            p.rounded(Rect::new(0.0, 0.0, 7.0, 7.0), 3.5, dot_col);
                                        });
                                        ui.text(clock_hms(r.finished_at)).mono().text_sm();
                                    });
                                    ui.text(&r.label).mono().text_sm().w(100);
                                    ui.text(t(
                                        lang,
                                        status_label(&r.status, r.cancel_reason.as_deref()),
                                    ))
                                    .text_sm()
                                    .text_color(dot_col)
                                    .w(110);
                                    ui.text(format!(
                                        "{} → {}",
                                        fmt_u64(r.prompt_tokens as u64),
                                        fmt_u64(r.output_tokens as u64)
                                    ))
                                    .mono()
                                    .text_sm()
                                    .w(120);
                                    ui.text(secs(ttft_seconds(r))).mono().text_sm().w(84);
                                    ui.text(if r.decode_tok_s > 0.0 {
                                        format!("{} tok/s", fmt_num(Some(r.decode_tok_s), 1))
                                    } else {
                                        "-".to_owned()
                                    })
                                    .mono()
                                    .text_sm()
                                    .w(96);
                                    ui.text(if r.tokens_per_round > 0.0 {
                                        fmt_num(Some(r.tokens_per_round), 2)
                                    } else {
                                        "-".to_owned()
                                    })
                                    .mono()
                                    .text_sm()
                                    .w_fill();
                                });
                            ui.separator();
                        });
                    }
                });
            });
        });
}

#[allow(clippy::too_many_arguments)]
fn render_detail_inspector(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    entry: &RequestLogEntry,
    matched_recent: Option<&RecentRequest>,
    global_plan: Option<&(bool, u64, String)>,
    server_url: &str,
    reader_tab: &mut RequestReaderTab,
    reader_wide: &mut bool,
    select_id: &mut Option<Option<String>>,
    step_delta: &mut isize,
) {
    let total_s = (entry.finished_at - entry.started_at).max(0.0);
    let ttft_s = entry
        .ttft_ms
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|ms| ms / 1000.0);
    let decode_tps = entry
        .timing
        .as_ref()
        .and_then(|t| t.decode_tok_s)
        .filter(|v| *v > 0.0)
        .or_else(|| matched_recent.map(|r| r.decode_tok_s).filter(|v| *v > 0.0));
    let prefill_tps = entry_prefill_tok_s(entry);
    let tpr = entry
        .timing
        .as_ref()
        .and_then(|t| t.tokens_per_round)
        .filter(|v| *v > 0.0)
        .or_else(|| {
            matched_recent
                .map(|r| r.tokens_per_round)
                .filter(|v| *v > 0.0)
        });
    let cache_pct = entry_cache_hit_pct(entry);
    let st_col = status_tone(&entry.status).colors(&palette).0;
    let st_bg = status_tone(&entry.status).colors(&palette).1;
    let st_name = status_label(&entry.status, entry.cancel_reason.as_deref());

    ui.column()
        .fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .overflow_hidden()
        .children(|ui| {
            // Top reader bar
            ui.row()
                .w_fill()
                .px(12)
                .py(8)
                .gap(8)
                .bg(palette.surface_2)
                .items_center()
                .children(|ui| {
                    if ui
                        .button(t(lang, "Previous"))
                        .ghost()
                        .small()
                        .icon(IconName::ArrowUp)
                        .icon_only()
                        .tooltip(t(lang, "Previous (↑)"))
                        .clicked()
                    {
                        *step_delta = -1;
                    }
                    if ui
                        .button(t(lang, "Next"))
                        .ghost()
                        .small()
                        .icon(IconName::ArrowDown)
                        .icon_only()
                        .tooltip(t(lang, "Next (↓)"))
                        .clicked()
                    {
                        *step_delta = 1;
                    }

                    ui.text(format!(
                        "{}  ·  {}",
                        api_short_name(&entry.api),
                        clock_hms(entry.finished_at)
                    ))
                    .font_semibold();

                    ui.row().px(6).py(2).bg(st_bg).rounded(4).children(|ui| {
                        ui.text(t(lang, st_name))
                            .text_size(11.5)
                            .font_medium()
                            .text_color(st_col);
                    });

                    ui.spacer();

                    if ui
                        .button(t(lang, "Copy link"))
                        .ghost()
                        .small()
                        .icon(IconName::Link)
                        .icon_only()
                        .tooltip(t(lang, "Copy a link to this request"))
                        .clicked()
                    {
                        let link = format!("{server_url}/#requests:{}", entry.id);
                        ui.copy_text(&link);
                        ui.toast(t(lang, "Copied"));
                    }

                    if ui
                        .button(t(lang, "Fill the page"))
                        .ghost()
                        .small()
                        .icon(IconName::Expand)
                        .icon_only()
                        .tooltip(if *reader_wide {
                            t(lang, "Show request list")
                        } else {
                            t(lang, "Fill the page")
                        })
                        .clicked()
                    {
                        *reader_wide = !*reader_wide;
                    }

                    if ui
                        .button(t(lang, "Close"))
                        .ghost()
                        .small()
                        .icon(IconName::Close)
                        .icon_only()
                        .tooltip(t(lang, "Close (Esc)"))
                        .clicked()
                    {
                        *select_id = Some(None);
                    }
                });

            ui.separator();

            // Tab selector (Conversation / Request JSON / Response JSON)
            ui.row().w_fill().px(14).pt(6).children(|ui| {
                let tabs = [
                    (RequestReaderTab::Conversation, t(lang, "Conversation")),
                    (RequestReaderTab::RequestJson, t(lang, "Request JSON")),
                    (RequestReaderTab::ResponseJson, t(lang, "Response JSON")),
                ];
                ui.tabs(reader_tab, &tabs).line();
            });
            ui.separator();

            // Scrollable inspector body
            ui.key(("req-detail-body", &entry.id, *reader_tab as u8), |ui| {
                ui.scroll().fill().children(|ui| {
                    ui.column().w_fill().p(14).gap(12).children(|ui| {
                        // 1. Header metadata card (ID + Copy, model, endpoint, timestamps, client hints)
                        render_header_metadata(ui, palette, lang, entry);

                        // 2. Timing, KV Cache, Speculation & Active Plan metrics strip
                        render_metrics_strip(
                            ui,
                            palette,
                            lang,
                            entry,
                            matched_recent,
                            global_plan,
                            total_s,
                            ttft_s,
                            prefill_tps,
                            decode_tps,
                            tpr,
                            cache_pct,
                        );

                        // 3. Error card (if failed)
                        if let Some(ref err) = entry.error {
                            ui.column()
                                .w_fill()
                                .p(12)
                                .gap(6)
                                .bg(palette.hint_bad_bg())
                                .border(1, palette.hint_bad_border())
                                .rounded(6)
                                .children(|ui| {
                                    ui.row()
                                        .w_fill()
                                        .justify_between()
                                        .items_center()
                                        .children(|ui| {
                                            ui.row().gap(6).items_center().children(|ui| {
                                                ui.icon(IconName::Alert)
                                                    .size(16)
                                                    .text_color(palette.bad);
                                                ui.text(t(lang, "Request failed"))
                                                    .font_semibold()
                                                    .text_color(palette.bad);
                                            });
                                            if ui
                                                .button(t(lang, "Copy"))
                                                .ghost()
                                                .small()
                                                .icon(IconName::Copy)
                                                .clicked()
                                            {
                                                ui.copy_text(err);
                                                ui.toast(t(lang, "Copied"));
                                            }
                                        });
                                    ui.text(t_err(lang, err))
                                        .text_sm()
                                        .text_color(palette.bad)
                                        .w_fill()
                                        .selectable();
                                });
                        }

                        // 4. Tab content
                        match *reader_tab {
                            RequestReaderTab::Conversation => {
                                render_conversation_view(ui, palette, lang, entry);
                            }
                            RequestReaderTab::RequestJson => {
                                let pretty = serde_json::to_string_pretty(&entry.request)
                                    .unwrap_or_else(|_| entry.request.to_string());
                                render_json_block(
                                    ui,
                                    palette,
                                    lang,
                                    "Request JSON",
                                    &pretty,
                                );
                            }
                            RequestReaderTab::ResponseJson => {
                                let res_val = response_only_json(entry);
                                let pretty = serde_json::to_string_pretty(&res_val)
                                    .unwrap_or_else(|_| res_val.to_string());
                                render_json_block(
                                    ui,
                                    palette,
                                    lang,
                                    "Response JSON",
                                    &pretty,
                                );
                            }
                        }
                    });
                });
            });
        });
}

fn render_header_metadata(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    entry: &RequestLogEntry,
) {
    let chips = collect_parameter_chips(entry, lang);
    let http_hint = if entry.status == "error" {
        "Error"
    } else {
        "200 OK"
    };

    ui.column()
        .w_fill()
        .p(12)
        .gap(8)
        .bg(palette.bg)
        .border(1, palette.border)
        .rounded(6)
        .children(|ui| {
            // Row 1: Request ID + Copy + Endpoint + Model
            ui.row()
                .w_fill()
                .gap(8)
                .flex_wrap()
                .items_center()
                .justify_between()
                .children(|ui| {
                    ui.row().gap(6).items_center().children(|ui| {
                        ui.text("ID").text_sm().muted();
                        ui.text(&entry.id)
                            .mono()
                            .text_size(12.5)
                            .font_medium()
                            .selectable();
                        if ui
                            .button(t(lang, "Copy"))
                            .ghost()
                            .small()
                            .icon(IconName::Copy)
                            .icon_only()
                            .tooltip(t(lang, "Copy request ID"))
                            .clicked()
                        {
                            ui.copy_text(&entry.id);
                            ui.toast(t(lang, "Copied"));
                        }
                    });

                    ui.row().gap(8).items_center().children(|ui| {
                        ui.row()
                            .px(7)
                            .py(2)
                            .bg(palette.surface_2)
                            .rounded(4)
                            .children(|ui| {
                                ui.text(format!("POST {}", endpoint_path(&entry.api)))
                                    .mono()
                                    .text_size(11.5);
                            });
                        ui.text(http_hint)
                            .mono()
                            .text_size(11.5)
                            .text_color(if entry.status == "error" {
                                palette.bad
                            } else {
                                palette.ok
                            });
                    });
                });

            // Row 2: Model & timestamps
            ui.row()
                .w_fill()
                .gap(14)
                .flex_wrap()
                .items_center()
                .children(|ui| {
                    ui.row().gap(5).items_center().children(|ui| {
                        ui.text(t(lang, "Model")).text_sm().muted();
                        ui.text(if entry.model.is_empty() {
                            "-"
                        } else {
                            entry.model.as_str()
                        })
                        .mono()
                        .text_size(12.5)
                        .selectable();
                    });
                    ui.row().gap(5).items_center().children(|ui| {
                        ui.text(t(lang, "Time")).text_sm().muted();
                        ui.text(format!(
                            "{} → {}",
                            clock_hms(entry.started_at),
                            clock_hms(entry.finished_at)
                        ))
                        .mono()
                        .text_size(12.0);
                    });
                });

            // Row 3: Parameter chips & Claude Code client hints
            if !chips.is_empty() {
                ui.flow().w_fill().gap(6).children(|ui| {
                    for chip in &chips {
                        ui.row()
                            .px(7)
                            .py(2)
                            .bg(palette.surface)
                            .border(1, palette.border)
                            .rounded(4)
                            .children(|ui| {
                                ui.text(chip).text_size(11.5).muted();
                            });
                    }
                });
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn render_metrics_strip(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    entry: &RequestLogEntry,
    matched_recent: Option<&RecentRequest>,
    global_plan: Option<&(bool, u64, String)>,
    total_s: f64,
    ttft_s: Option<f64>,
    prefill_tps: Option<f64>,
    decode_tps: Option<f64>,
    tpr: Option<f64>,
    cache_pct: Option<f64>,
) {
    let drafted = matched_recent.map(|r| r.drafted).unwrap_or(0);
    let accepted = matched_recent.map(|r| r.accepted_drafts).unwrap_or(0);
    let acc_pct = acceptance_pct(accepted, drafted);

    ui.column().w_fill().gap(8).children(|ui| {
        // Primary metric tiles
        ui.grid(130).w_fill().gap(8).children(|ui| {
            metric_tile(ui, palette, t(lang, "TTFT").as_ref(), &secs(ttft_s), None);
            metric_tile(
                ui,
                palette,
                t(lang, "Prefill").as_ref(),
                &prefill_tps
                    .map(|v| format!("{} tok/s", fmt_num(Some(v), 0)))
                    .unwrap_or_else(|| "-".to_owned()),
                entry
                    .timing
                    .as_ref()
                    .map(|tm| secs(Some(tm.prefill_ms / 1000.0))),
            );
            metric_tile(
                ui,
                palette,
                t(lang, "Decode").as_ref(),
                &decode_tps
                    .map(|v| format!("{} tok/s", fmt_num(Some(v), 1)))
                    .unwrap_or_else(|| "-".to_owned()),
                entry
                    .timing
                    .as_ref()
                    .map(|tm| secs(Some(tm.decode_ms / 1000.0))),
            );
            metric_tile(
                ui,
                palette,
                t(lang, "Total").as_ref(),
                &secs(Some(total_s)),
                entry
                    .timing
                    .as_ref()
                    .filter(|tm| tm.queue_ms > 0.5)
                    .map(|tm| format!("queue {}", secs(Some(tm.queue_ms / 1000.0)))),
            );
            metric_tile(
                ui,
                palette,
                t(lang, "KV cache hit").as_ref(),
                &cache_pct
                    .map(|p| format!("{}%", fmt_num(Some(p), 1)))
                    .unwrap_or_else(|| "-".to_owned()),
                Some(format!(
                    "{} / {}",
                    fmt_u64(entry.usage.cached_tokens as u64),
                    fmt_u64(entry.usage.prompt_tokens as u64)
                )),
            );
            let spec_val = match (tpr, acc_pct) {
                (Some(r), Some(a)) => format!("{} t/r · {}%", fmt_num(Some(r), 2), fmt_num(Some(a), 0)),
                (Some(r), None) => format!("{} tok/round", fmt_num(Some(r), 2)),
                (None, Some(a)) => format!("{}% acc", fmt_num(Some(a), 0)),
                (None, None) => "-".to_owned(),
            };
            let spec_sub = if drafted > 0 {
                Some(format!(
                    "{} / {} drafts",
                    fmt_u64(accepted as u64),
                    fmt_u64(drafted as u64)
                ))
            } else {
                Some(format!(
                    "{} out tok",
                    fmt_u64(entry.usage.output_tokens as u64)
                ))
            };
            metric_tile(
                ui,
                palette,
                t(lang, "Speculation").as_ref(),
                &spec_val,
                spec_sub,
            );
        });

        // Secondary details row: timing breakdown, image tokens, grammar, active plan metadata
        let mut meta_pills: Vec<String> = Vec::new();
        if let Some(tm) = &entry.timing {
            meta_pills.push(format!(
                "{}: {}",
                t(lang, "Queue time"),
                secs(Some(tm.queue_ms / 1000.0))
            ));
            if tm.grammar_ms > 0.0 || tm.grammar_cached {
                meta_pills.push(format!(
                    "Grammar: {}{}",
                    secs(Some(tm.grammar_ms / 1000.0)),
                    if tm.grammar_cached { " (cached)" } else { "" }
                ));
            }
        }
        if let Some(imgs) = &entry.usage.images {
            let cap_str = if imgs.capped > 0 {
                format!(" / {} uncapped", fmt_u64(imgs.tokens_uncapped as u64))
            } else {
                String::new()
            };
            meta_pills.push(format!(
                "Image tokens: {}{cap_str}",
                fmt_u64(imgs.tokens as u64)
            ));
        }
        if let Some(plan) = matched_recent.and_then(|r| r.plan.as_ref()) {
            meta_pills.push(format_recent_plan(plan));
        } else if let Some((dynamic, epoch, off)) = global_plan {
            let mode = if *dynamic {
                format!("dynamic (epoch {epoch})")
            } else if !off.is_empty() {
                format!("static ({off})")
            } else {
                format!("static (epoch {epoch})")
            };
            meta_pills.push(format!("Plan: {mode}"));
        }

        if !meta_pills.is_empty() {
            ui.flow().w_fill().gap(8).children(|ui| {
                for pill in &meta_pills {
                    ui.text(pill).text_size(11.5).mono().muted();
                }
            });
        }
    });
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

fn metric_tile(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    label: &str,
    value: &str,
    sub: Option<String>,
) {
    ui.column()
        .w_fill()
        .px(10)
        .py(8)
        .gap(2)
        .bg(palette.bg)
        .border(1, palette.border)
        .rounded(6)
        .children(|ui| {
            ui.text(label).text_size(11.0).muted();
            ui.text(value).mono().text_size(13.5).font_semibold();
            if let Some(s) = sub {
                ui.text(s).mono().text_size(11.0).text_color(palette.faint);
            }
        });
}

fn render_conversation_view(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    entry: &RequestLogEntry,
) {
    let steps = steps_of(entry);
    let tools = entry
        .request
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let req_pretty = serde_json::to_string_pretty(&entry.request)
        .unwrap_or_else(|_| entry.request.to_string());

    // 1. Collapsible Request Payload (messages / system / tools / params + Copy JSON)
    ui.column()
        .w_fill()
        .p(12)
        .gap(8)
        .bg(palette.bg)
        .border(1, palette.border)
        .rounded(6)
        .children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.text(format!(
                        "{} ({} {})",
                        t(lang, "Request Payload"),
                        steps.len(),
                        if steps.len() == 1 { "step" } else { "steps" }
                    ))
                    .font_semibold()
                    .text_size(13.5);
                    if ui
                        .button(t(lang, "Copy JSON"))
                        .outline()
                        .small()
                        .icon(IconName::Copy)
                        .clicked()
                    {
                        ui.copy_text(&req_pretty);
                        ui.toast(t(lang, "Copied"));
                    }
                });

            ui.collapsible(t(lang, "Show request messages & parameters"))
                .default_open(true)
                .children(|ui| {
                    ui.column().w_fill().gap(8).pt(6).children(|ui| {
                        if !tools.is_empty() {
                            let tool_names: Vec<&str> = tools
                                .iter()
                                .filter_map(|x| {
                                    x.get("function")
                                        .and_then(|f| f.get("name"))
                                        .or_else(|| x.get("name"))
                                        .and_then(Value::as_str)
                                })
                                .collect();
                            let title = format!(
                                "{} {} · {}",
                                tools.len(),
                                if tools.len() == 1 { "tool" } else { "tools" },
                                tool_names.join(", ")
                            );
                            ui.collapsible(title).default_open(false).children(|ui| {
                                let json = serde_json::to_string_pretty(&tools)
                                    .unwrap_or_default();
                                ui.text(json)
                                    .mono()
                                    .text_size(12.0)
                                    .w_fill()
                                    .selectable();
                            });
                        }

                        for (idx, step) in steps.iter().enumerate() {
                            ui.key(("conv-step", idx), |ui| match step {
                                ConversationStep::System(txt) => {
                                    let title = format!(
                                        "{} · {} {}",
                                        t(lang, "System prompt"),
                                        fmt_u64(txt.chars().count() as u64),
                                        t(lang, "characters")
                                    );
                                    ui.collapsible(title).default_open(false).children(|ui| {
                                        ui.column()
                                            .w_fill()
                                            .p(8)
                                            .bg(palette.surface)
                                            .border(1, palette.border)
                                            .rounded(5)
                                            .children(|ui| {
                                                ui.text(txt)
                                                    .text_sm()
                                                    .w_fill()
                                                    .selectable();
                                            });
                                    });
                                }
                                ConversationStep::User { text, code } => {
                                    ui.column()
                                        .w_fill()
                                        .p(10)
                                        .gap(4)
                                        .bg(palette.primary_soft)
                                        .rounded(6)
                                        .children(|ui| {
                                            ui.text(t(lang, "User"))
                                                .text_size(11.0)
                                                .font_semibold()
                                                .muted();
                                            let shown = if text.is_empty() { "—" } else { text.as_str() };
                                            let el = ui.text(shown).w_fill().selectable();
                                            if *code {
                                                el.mono().text_size(12.5);
                                            }
                                        });
                                }
                                ConversationStep::Assistant(parts) => {
                                    ui.column()
                                        .w_fill()
                                        .p(10)
                                        .gap(6)
                                        .bg(palette.surface)
                                        .border(1, palette.border)
                                        .rounded(6)
                                        .children(|ui| {
                                            ui.text(t(lang, "Assistant"))
                                                .text_size(11.0)
                                                .font_semibold()
                                                .muted();
                                            for (pi, part) in parts.iter().enumerate() {
                                                ui.key(("asst-p", pi), |ui| match part {
                                                    AssistantPart::Think(th) if !th.is_empty() => {
                                                        let title = format!(
                                                            "{} · {} {}",
                                                            t(lang, "Thought"),
                                                            fmt_u64(th.chars().count() as u64),
                                                            t(lang, "characters")
                                                        );
                                                        ui.collapsible(title)
                                                            .default_open(false)
                                                            .children(|ui| {
                                                                ui.text(th)
                                                                    .text_sm()
                                                                    .muted()
                                                                    .w_fill()
                                                                    .selectable();
                                                            });
                                                    }
                                                    AssistantPart::Text(txt) if !txt.is_empty() => {
                                                        render_assistant_markdown(
                                                            ui, lang, txt, None, false,
                                                        );
                                                    }
                                                    AssistantPart::Call { name, args } => {
                                                        render_tool_call_card(
                                                            ui, palette, lang, name, args,
                                                        );
                                                    }
                                                    _ => {}
                                                });
                                            }
                                        });
                                }
                                ConversationStep::ToolResult { name, text } => {
                                    let head = match name {
                                        Some(n) => format!(
                                            "{} · {n} · {} {}",
                                            t(lang, "Tool result"),
                                            fmt_u64(text.chars().count() as u64),
                                            t(lang, "characters")
                                        ),
                                        None => format!(
                                            "{} · {} {}",
                                            t(lang, "Tool result"),
                                            fmt_u64(text.chars().count() as u64),
                                            t(lang, "characters")
                                        ),
                                    };
                                    ui.collapsible(head).default_open(false).children(|ui| {
                                        ui.column()
                                            .w_fill()
                                            .p(8)
                                            .bg(palette.surface)
                                            .border(1, palette.border)
                                            .rounded(5)
                                            .children(|ui| {
                                                ui.text(text)
                                                    .mono()
                                                    .text_size(12.0)
                                                    .w_fill()
                                                    .selectable();
                                            });
                                    });
                                }
                            });
                        }

                        ui.collapsible(t(lang, "Raw request JSON"))
                            .default_open(false)
                            .children(|ui| {
                                ui.text(&req_pretty)
                                    .mono()
                                    .text_size(12.0)
                                    .w_fill()
                                    .selectable();
                            });
                    });
                });
        });

    // 2. Collapsible Reasoning / Thinking (if present)
    if !entry.reasoning.is_empty() {
        let chars = entry.reasoning.chars().count();
        ui.column()
            .w_fill()
            .p(12)
            .gap(6)
            .bg(palette.bg)
            .border(1, palette.border)
            .rounded(6)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .children(|ui| {
                        ui.text(format!(
                            "{} · {} {}",
                            t(lang, "Reasoning / Thinking"),
                            fmt_u64(chars as u64),
                            t(lang, "characters")
                        ))
                        .font_semibold()
                        .text_size(13.5);
                        if ui
                            .button(t(lang, "Copy"))
                            .ghost()
                            .small()
                            .icon(IconName::Copy)
                            .clicked()
                        {
                            ui.copy_text(&entry.reasoning);
                            ui.toast(t(lang, "Copied"));
                        }
                    });
                ui.collapsible(t(lang, "Show reasoning"))
                    .default_open(false)
                    .children(|ui| {
                        ui.row().w_fill().gap(10).items_stretch().children(|ui| {
                            ui.column()
                                .w(2)
                                .h_fill()
                                .bg(palette.border)
                                .children(|_| {});
                            ui.column().w_fill().py(4).children(|ui| {
                                ui.text(&entry.reasoning)
                                    .text_sm()
                                    .muted()
                                    .w_fill()
                                    .selectable();
                            });
                        });
                    });
            });
    }

    // 3. Response Content (Markdown + Copy raw)
    ui.column()
        .w_fill()
        .p(12)
        .gap(8)
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(6)
        .children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.text(t(lang, "Response Content"))
                        .font_semibold()
                        .text_size(13.5);
                    if !entry.content.is_empty()
                        && ui
                            .button(t(lang, "Copy raw"))
                            .outline()
                            .small()
                            .icon(IconName::Copy)
                            .clicked()
                    {
                        ui.copy_text(&entry.content);
                        ui.toast(t(lang, "Copied"));
                    }
                });

            if !entry.content.is_empty() {
                render_assistant_markdown(ui, lang, &entry.content, None, false);
            } else if entry.status == "length" && entry.tool_calls.is_empty() {
                let note = if !entry.reasoning.is_empty() {
                    "Stopped at the token limit while thinking: no answer yet."
                } else {
                    "Stopped at the token limit."
                };
                ui.text(t(lang, note)).muted().italic();
            } else if entry.tool_calls.is_empty() && entry.error.is_none() {
                ui.text(t(lang, "No output.")).muted().italic();
            } else if !entry.tool_calls.is_empty() {
                ui.text(t(lang, "Assistant invoked tool call(s) below."))
                    .text_sm()
                    .muted();
            }
        });

    // 4. Tool Calls (if present)
    if !entry.tool_calls.is_empty() {
        ui.column()
            .w_fill()
            .p(12)
            .gap(8)
            .bg(palette.bg)
            .border(1, palette.border)
            .rounded(6)
            .children(|ui| {
                ui.text(format!(
                    "{} ({})",
                    t(lang, "Tool Calls"),
                    entry.tool_calls.len()
                ))
                .font_semibold()
                .text_size(13.5);
                for (idx, tc) in entry.tool_calls.iter().enumerate() {
                    ui.key(("resp-tc", idx), |ui| {
                        render_logged_tool_call(ui, palette, lang, tc);
                    });
                }
            });
    }
}

fn render_logged_tool_call(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    tc: &LoggedToolCall,
) {
    render_tool_call_card(ui, palette, lang, &tc.name, &tc.arguments);
}

fn render_tool_call_card(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    name: &str,
    args: &Value,
) {
    let pretty = format_tool_args(args);
    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(6)
        .overflow_hidden()
        .children(|ui| {
            ui.row()
                .w_fill()
                .px(10)
                .py(5)
                .bg(palette.surface_2)
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.row().gap(6).items_center().children(|ui| {
                        ui.icon(IconName::Wrench).size(14).text_color(palette.info);
                        ui.text(if name.is_empty() { "tool" } else { name })
                            .mono()
                            .font_semibold()
                            .text_size(12.5);
                    });
                    if ui
                        .button(t(lang, "Copy"))
                        .ghost()
                        .small()
                        .icon(IconName::Copy)
                        .clicked()
                    {
                        ui.copy_text(&pretty);
                        ui.toast(t(lang, "Copied"));
                    }
                });
            ui.column().w_fill().p(10).children(|ui| {
                ui.text(&pretty)
                    .mono()
                    .text_size(12.0)
                    .w_fill()
                    .selectable();
            });
        });
}

fn render_json_block(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    title: &str,
    json: &str,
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
                .px(12)
                .py(6)
                .bg(palette.surface_2)
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.text(t(lang, title)).text_sm().font_medium().muted();
                    if ui
                        .button(t(lang, "Copy JSON"))
                        .ghost()
                        .small()
                        .icon(IconName::Copy)
                        .clicked()
                    {
                        ui.copy_text(json);
                        ui.toast(t(lang, "Copied"));
                    }
                });
            ui.column().w_fill().p(12).children(|ui| {
                ui.text(json)
                    .mono()
                    .text_size(12.0)
                    .w_fill()
                    .selectable();
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::{RequestLogUsage, RequestTiming};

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
