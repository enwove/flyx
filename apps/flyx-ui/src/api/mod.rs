// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! HTTP API types, client, streaming SSE reader, and background worker thread.

pub mod client;
pub mod sse;
pub mod types;
pub mod worker;

pub use client::{ApiClient, ApiError, RequestsFetchOutcome, normalize_base_url, url_encode};
pub use sse::CancelHandle;
pub use types::*;
pub use worker::{
    ActiveTab, BackendWorker, ConnectionConfig, ConnectionNotice, RepaintSignal,
    RequestLogPollState, RequestSeq, TelemetryPollDelta, UiEvent, WorkerCommand,
};
