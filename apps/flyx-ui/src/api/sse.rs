// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Streaming SSE client for `POST /v1/chat/completions` with instant socket-level
//! cancellation (`ureq::Agent::shutdown`) and ~60 Hz token delta coalescing.

use crate::api::client::{
    ApiError, extract_error_from_response, map_transport_error, normalize_base_url,
};
use crate::api::types::*;
use crate::api::worker::{RepaintSignal, UiEvent};
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use ureq::Agent;

const DELTA_FLUSH_INTERVAL: Duration = Duration::from_millis(16);

/// Shared handle allowing the UI thread to cancel an in-flight SSE stream in <1 ms
/// by shutting down the dedicated `ureq::Agent` pool socket.
#[derive(Clone, Default)]
pub struct CancelHandle {
    cancelled: Arc<AtomicBool>,
    agent: Arc<Mutex<Option<Agent>>>,
}

impl CancelHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub(crate) fn attach_agent(&self, agent: Agent) {
        let mut guard = self.agent.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_cancelled() {
            agent.shutdown();
        } else {
            *guard = Some(agent);
        }
    }

    /// Immediately shuts down the active TCP/TLS socket and marks the stream cancelled.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        if let Some(agent) = self.agent.lock().unwrap_or_else(|e| e.into_inner()).take() {
            agent.shutdown();
        }
    }
}

/// Parses one `data:` payload line from an OpenAI-compatible SSE stream.
pub fn parse_sse_data(payload: &str) -> Result<ChatSseFrame, ApiError> {
    let trimmed = payload.trim();
    if trimmed == "[DONE]" {
        return Ok(ChatSseFrame::Done);
    }
    if trimmed.contains("\"error\"")
        && let Ok(env) = serde_json::from_str::<ApiErrorEnvelope>(trimmed)
        && !env.error.message.is_empty()
    {
        return Ok(ChatSseFrame::Error(env.error));
    }
    let chunk: ChatCompletionChunk = serde_json::from_str(trimmed).map_err(|e| ApiError {
        status: 0,
        error_type: Some("sse_parse_error".to_owned()),
        message: format!("Malformed SSE chunk: {e}"),
        retry_after: None,
    })?;
    Ok(ChatSseFrame::Chunk(chunk))
}

/// Runs a streaming chat completion request on the caller thread, emitting coalesced
/// `UiEvent::ChatDelta` / `ChatDone` / `ChatCancelled` / `ChatError` events.
#[allow(clippy::too_many_arguments)]
pub fn run_chat_stream(
    base_url: &str,
    api_key: Option<&str>,
    stream_id: u64,
    session_id: &str,
    request: &ChatCompletionRequest,
    cancel: CancelHandle,
    event_tx: &Sender<UiEvent>,
    repaint: &Arc<dyn RepaintSignal>,
) {
    let started = Instant::now();
    let agent = Agent::new_with_config(
        Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(5)))
            .timeout_recv_response(Some(Duration::from_secs(30)))
            .build(),
    );
    cancel.attach_agent(agent.clone());

    if cancel.is_cancelled() {
        let _ = event_tx.send(UiEvent::ChatCancelled { stream_id });
        repaint.request_repaint();
        return;
    }

    let body_bytes = match serde_json::to_vec(request) {
        Ok(b) => b,
        Err(e) => {
            let _ = event_tx.send(UiEvent::ChatError {
                stream_id,
                error: ApiError::transport(format!("Failed to encode chat request: {e}")),
            });
            repaint.request_repaint();
            return;
        }
    };

    let url = format!("{}/v1/chat/completions", normalize_base_url(base_url));
    let mut req = agent
        .post(&url)
        .header("Accept", "text/event-stream")
        .header("Content-Type", "application/json");
    if !session_id.is_empty() {
        req = req.header("x-flyx-session-id", session_id);
    }
    if let Some(key) = api_key.map(str::trim).filter(|s| !s.is_empty()) {
        req = req.header("Authorization", &format!("Bearer {key}"));
    }

    let mut resp = match req.send(&body_bytes[..]) {
        Ok(r) => r,
        Err(err) => {
            if cancel.is_cancelled() {
                let _ = event_tx.send(UiEvent::ChatCancelled { stream_id });
            } else {
                let _ = event_tx.send(UiEvent::ChatError {
                    stream_id,
                    error: map_transport_error(err),
                });
            }
            repaint.request_repaint();
            return;
        }
    };

    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        if cancel.is_cancelled() {
            let _ = event_tx.send(UiEvent::ChatCancelled { stream_id });
            repaint.request_repaint();
            return;
        }
        let retry_after = resp
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .map(ToOwned::to_owned);
        let text = resp
            .body_mut()
            .read_to_string()
            .unwrap_or_default();
        if cancel.is_cancelled() {
            let _ = event_tx.send(UiEvent::ChatCancelled { stream_id });
        } else {
            let _ = event_tx.send(UiEvent::ChatError {
                stream_id,
                error: extract_error_from_response(status, retry_after, &text),
            });
        }
        repaint.request_repaint();
        return;
    }

    let mut reader = BufReader::new(resp.into_body().into_reader());
    let mut line = String::new();
    let mut pending_content = String::new();
    let mut pending_reasoning = String::new();
    let mut response_id: Option<String> = None;
    let mut response_id_emitted = false;
    let mut finish_reason: Option<String> = None;
    let mut usage: Option<ChatUsage> = None;
    let mut client_ttft_s: Option<f64> = None;
    let mut done_seen = false;
    let mut last_flush = Instant::now();

    let flush_pending = |content: &mut String,
                         reasoning: &mut String,
                         tool_calls: Vec<ToolCallDelta>,
                         response_id: &Option<String>,
                         response_id_emitted: &mut bool,
                         client_ttft_s: Option<f64>,
                         last_flush: &mut Instant| {
        let new_id = response_id.is_some() && !*response_id_emitted;
        if content.is_empty() && reasoning.is_empty() && tool_calls.is_empty() && !new_id {
            return;
        }
        if response_id.is_some() {
            *response_id_emitted = true;
        }
        let _ = event_tx.send(UiEvent::ChatDelta {
            stream_id,
            response_id: response_id.clone(),
            content_delta: std::mem::take(content),
            reasoning_delta: std::mem::take(reasoning),
            tool_call_deltas: tool_calls,
            client_ttft_s,
        });
        repaint.request_repaint();
        *last_flush = Instant::now();
    };

    loop {
        if cancel.is_cancelled() {
            flush_pending(
                &mut pending_content,
                &mut pending_reasoning,
                Vec::new(),
                &response_id,
                &mut response_id_emitted,
                client_ttft_s,
                &mut last_flush,
            );
            let _ = event_tx.send(UiEvent::ChatCancelled { stream_id });
            repaint.request_repaint();
            return;
        }

        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => {
                if cancel.is_cancelled() {
                    flush_pending(
                        &mut pending_content,
                        &mut pending_reasoning,
                        Vec::new(),
                        &response_id,
                        &mut response_id_emitted,
                        client_ttft_s,
                        &mut last_flush,
                    );
                    let _ = event_tx.send(UiEvent::ChatCancelled { stream_id });
                } else {
                    flush_pending(
                        &mut pending_content,
                        &mut pending_reasoning,
                        Vec::new(),
                        &response_id,
                        &mut response_id_emitted,
                        client_ttft_s,
                        &mut last_flush,
                    );
                    let _ = event_tx.send(UiEvent::ChatError {
                        stream_id,
                        error: ApiError::transport(format!("Stream interrupted: {err}")),
                    });
                }
                repaint.request_repaint();
                return;
            }
        }

        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() || trimmed.starts_with(':') {
            continue;
        }
        let Some(rest) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let data = rest.strip_prefix(' ').unwrap_or(rest);

        match parse_sse_data(data) {
            Ok(ChatSseFrame::Done) => {
                done_seen = true;
                break;
            }
            Ok(ChatSseFrame::Error(err_body)) => {
                flush_pending(
                    &mut pending_content,
                    &mut pending_reasoning,
                    Vec::new(),
                    &response_id,
                    &mut response_id_emitted,
                    client_ttft_s,
                    &mut last_flush,
                );
                if cancel.is_cancelled() {
                    let _ = event_tx.send(UiEvent::ChatCancelled { stream_id });
                } else {
                    let _ = event_tx.send(UiEvent::ChatError {
                        stream_id,
                        error: ApiError {
                            status: 200,
                            error_type: err_body.error_type,
                            message: err_body.message,
                            retry_after: None,
                        },
                    });
                }
                repaint.request_repaint();
                return;
            }
            Ok(ChatSseFrame::Chunk(chunk)) => {
                let mut saw_new_response_id = false;
                if !chunk.id.is_empty() && response_id.is_none() {
                    response_id = Some(chunk.id);
                    saw_new_response_id = true;
                }
                if let Some(u) = chunk.usage {
                    usage = Some(u);
                }
                let mut saw_first_token = false;
                let mut tool_calls = Vec::new();
                if let Some(choice) = chunk.choices.into_iter().next() {
                    if let Some(fr) = choice.finish_reason {
                        finish_reason = Some(fr);
                    }
                    if let Some(r) = choice.delta.reasoning_content
                        && !r.is_empty()
                    {
                        if client_ttft_s.is_none() {
                            client_ttft_s = Some(started.elapsed().as_secs_f64());
                            saw_first_token = true;
                        }
                        pending_reasoning.push_str(&r);
                    }
                    if let Some(c) = choice.delta.content
                        && !c.is_empty()
                    {
                        if client_ttft_s.is_none() {
                            client_ttft_s = Some(started.elapsed().as_secs_f64());
                            saw_first_token = true;
                        }
                        pending_content.push_str(&c);
                    }
                    if !choice.delta.tool_calls.is_empty() {
                        tool_calls = choice.delta.tool_calls;
                    }
                }
                if saw_new_response_id
                    || saw_first_token
                    || !tool_calls.is_empty()
                    || last_flush.elapsed() >= DELTA_FLUSH_INTERVAL
                {
                    flush_pending(
                        &mut pending_content,
                        &mut pending_reasoning,
                        tool_calls,
                        &response_id,
                        &mut response_id_emitted,
                        client_ttft_s,
                        &mut last_flush,
                    );
                }
            }
            Err(err) => {
                if cancel.is_cancelled() {
                    let _ = event_tx.send(UiEvent::ChatCancelled { stream_id });
                } else {
                    let _ = event_tx.send(UiEvent::ChatError {
                        stream_id,
                        error: err,
                    });
                }
                repaint.request_repaint();
                return;
            }
        }
    }

    flush_pending(
        &mut pending_content,
        &mut pending_reasoning,
        Vec::new(),
        &response_id,
        &mut response_id_emitted,
        client_ttft_s,
        &mut last_flush,
    );

    if cancel.is_cancelled() {
        let _ = event_tx.send(UiEvent::ChatCancelled { stream_id });
    } else if !done_seen {
        let _ = event_tx.send(UiEvent::ChatError {
            stream_id,
            error: ApiError::transport("Reply stream ended early."),
        });
    } else {
        let _ = event_tx.send(UiEvent::ChatDone {
            stream_id,
            response_id,
            finish_reason,
            usage,
            client_ttft_s,
            elapsed_s: started.elapsed().as_secs_f64(),
        });
    }
    repaint.request_repaint();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_done_error_and_delta_frames() {
        assert_eq!(parse_sse_data("[DONE]").unwrap(), ChatSseFrame::Done);

        let err = parse_sse_data(r#"{"error":{"message":"Queue full","type":"rate_limit_error"}}"#)
            .unwrap();
        assert!(matches!(err, ChatSseFrame::Error(b) if b.message == "Queue full"));

        let chunk = parse_sse_data(
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"qwen","choices":[{"index":0,"delta":{"reasoning_content":"hmm","content":"hi"},"finish_reason":null}]}"#,
        )
        .unwrap();
        match chunk {
            ChatSseFrame::Chunk(c) => {
                assert_eq!(c.id, "chatcmpl-1");
                assert_eq!(c.choices[0].delta.reasoning_content.as_deref(), Some("hmm"));
                assert_eq!(c.choices[0].delta.content.as_deref(), Some("hi"));
            }
            other => panic!("unexpected frame: {other:?}"),
        }
    }

    #[test]
    fn cancel_handle_sets_flag() {
        let h = CancelHandle::new();
        assert!(!h.is_cancelled());
        h.cancel();
        assert!(h.is_cancelled());
    }
}
