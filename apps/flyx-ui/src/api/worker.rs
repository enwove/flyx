// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Background thread worker driving 1 Hz telemetry polling, conditional
//! Requests/Logs polling, on-demand REST actions, and streaming chat without
//! ever blocking the CPUI render thread or busy-spinning.

use crate::api::client::{ApiClient, ApiError, RequestsFetchOutcome, normalize_base_url};
use crate::api::sse::{CancelHandle, run_chat_stream};
use crate::api::types::*;
use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Zero-UI-dependency wakeup hook implemented by the CPUI host via `cpui::Waker`.
pub trait RepaintSignal: Send + Sync + 'static {
    fn request_repaint(&self);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActiveTab {
    Overview,
    Model,
    Requests,
    Chat,
    Logs,
    Integration,
    Settings,
}

#[derive(Clone, PartialEq, Eq)]
pub struct ConnectionConfig {
    pub base_url: String,
    pub api_key: Option<String>,
}

impl std::fmt::Debug for ConnectionConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConnectionConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl ConnectionConfig {
    pub fn new(base_url: impl AsRef<str>, api_key: Option<String>) -> Self {
        Self {
            base_url: normalize_base_url(base_url.as_ref()),
            api_key: api_key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned),
        }
    }
}

pub type RequestSeq = u64;

#[derive(Debug, Clone)]
pub enum WorkerCommand {
    SetConnection(ConnectionConfig),
    SetActiveTab(ActiveTab),
    SetWindowVisible(bool),
    NudgeTelemetry,
    Shutdown,

    // Model lifecycle
    LoadModel { want: LoadWant },
    CancelFetch,
    UnloadModel,

    // Hub & local library
    GetHubConfig,
    SetHubEndpoint { endpoint: String },
    HubSearch {
        seq: RequestSeq,
        query: String,
        sort: String,
        arch: String,
        limit: u32,
        cursor: String,
    },
    HubFiles {
        seq: RequestSeq,
        repo_spec: String,
    },
    HubDrafterProbe {
        seq: RequestSeq,
        name: String,
    },
    HubCached {
        seq: RequestSeq,
    },
    DeleteCached {
        name: String,
    },
    HubDir {
        seq: RequestSeq,
        path: String,
    },
    PickHubDir {
        title: Option<String>,
        start: Option<String>,
    },
    HubLoras {
        seq: RequestSeq,
        base: Option<String>,
        model: Option<String>,
        cursor: String,
    },
    HubLoraInspect {
        seq: RequestSeq,
        repo_spec: String,
    },

    // Device processes
    ListDeviceProcesses {
        seq: RequestSeq,
        kind: DeviceMemKind,
    },
    CloseDeviceApp {
        req: CloseDeviceAppRequest,
    },

    // Server settings & coding agent launch
    GetNetworkSettings,
    UpdateNetworkSettings(UpdateNetworkSettingsRequest),
    GetStartupSettings,
    UpdateStartupSettings(StartupSettings),
    LaunchAgent(AgentLaunchRequest),

    // Streaming chat
    StartChat {
        stream_id: u64,
        session_id: String,
        request: ChatCompletionRequest,
    },
    CancelChat {
        stream_id: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectionNotice {
    pub message: String,
    pub needs_api_key: bool,
    pub offline: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RequestLogPollState {
    Enabled(Vec<RequestLogEntry>),
    Disabled,
    Denied,
    Absent,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TelemetryPollDelta {
    pub proc_cpu_pct: Option<f64>,
    pub sys_cpu_pct: Option<f64>,
    pub disk_read_bytes_s: Option<f64>,
    pub disk_write_bytes_s: Option<f64>,
    pub state_changed: bool,
}

#[derive(Debug, Clone)]
pub enum UiEvent {
    Telemetry {
        snapshot: Box<TelemetrySnapshot>,
        derived: TelemetryPollDelta,
    },
    ConnectionNotice(Option<ConnectionNotice>),

    RequestsUpdated(RequestLogPollState),
    LogsAppended {
        enabled: bool,
        reset: bool,
        lines: Vec<SystemLogLine>,
        missed: u64,
    },
    LogsError {
        status: u16,
        message: String,
    },

    ActionResult {
        action: &'static str,
        result: Result<(), ApiError>,
    },
    LoadStatusUpdated(Result<Box<LoadStatus>, ApiError>),
    HubConfigLoaded(Result<HubConfig, ApiError>),
    HubSearchResult {
        seq: RequestSeq,
        result: Result<HubSearchResponse, ApiError>,
    },
    HubFilesResult {
        seq: RequestSeq,
        result: Result<Box<HubRepoFiles>, ApiError>,
    },
    HubDrafterProbeResult {
        seq: RequestSeq,
        result: Result<HubDrafterProbe, ApiError>,
    },
    HubCachedResult {
        seq: RequestSeq,
        result: Result<HubCachedResponse, ApiError>,
    },
    DeleteCachedResult {
        name: String,
        result: Result<DeleteCachedResponse, ApiError>,
    },
    HubDirResult {
        seq: RequestSeq,
        result: Result<HubDirResponse, ApiError>,
    },
    PickHubDirResult(Result<HubDirResponse, ApiError>),
    HubLorasResult {
        seq: RequestSeq,
        result: Result<HubLorasResponse, ApiError>,
    },
    HubLoraInspectResult {
        seq: RequestSeq,
        result: Result<HubLoraInspectResponse, ApiError>,
    },
    DeviceProcessesResult {
        seq: RequestSeq,
        kind: DeviceMemKind,
        result: Result<DeviceProcessesSnapshot, ApiError>,
    },
    DeviceCloseResult {
        id: String,
        result: Result<CloseDeviceAppResponse, ApiError>,
    },
    NetworkSettingsResult(Result<NetworkSettings, ApiError>),
    StartupSettingsResult(Result<StartupSettings, ApiError>),
    AgentLaunchResult(Result<AgentLaunchResponse, ApiError>),

    ChatDelta {
        stream_id: u64,
        response_id: Option<String>,
        content_delta: String,
        reasoning_delta: String,
        tool_call_deltas: Vec<ToolCallDelta>,
        client_ttft_s: Option<f64>,
    },
    ChatDone {
        stream_id: u64,
        response_id: Option<String>,
        finish_reason: Option<String>,
        usage: Option<ChatUsage>,
        client_ttft_s: Option<f64>,
        elapsed_s: f64,
    },
    ChatCancelled {
        stream_id: u64,
    },
    ChatError {
        stream_id: u64,
        error: ApiError,
    },
}

struct SharedPollState {
    config: ConnectionConfig,
    client: ApiClient,
    active_tab: ActiveTab,
    window_visible: bool,
    config_generation: u64,
    reset_req_poll: bool,
    nudge: bool,
    shutdown: bool,
}

type LatestTelemetrySlot = Arc<Mutex<Option<(Box<TelemetrySnapshot>, TelemetryPollDelta)>>>;

/// What passed between two polls: the shares of the CPU, the disks' rates.
#[derive(Default)]
pub(crate) struct PollDiffState {
    prev_proc_cpu: Option<(f64, f64)>,
    prev_sys_cpu: Option<(f64, f64)>,
    prev_disk_read: Option<(f64, u64)>,
    prev_disk_write: Option<(f64, u64)>,
    last_state_fingerprint: Option<StateFingerprint>,
}

#[derive(PartialEq)]
struct StateFingerprint {
    model_id: Option<String>,
    loaded: bool,
    phase: EnginePhase,
    queued: u32,
    running: u32,
    load_state: LoadStateKind,
    load_error: Option<String>,
    health_status: String,
    total_requests: u64,
    recent_len: usize,
}

impl PollDiffState {
    pub(crate) fn compute(&mut self, snap: &TelemetrySnapshot) -> TelemetryPollDelta {
        let t = snap.sampled_at;

        let proc_cpu_pct = self.prev_proc_cpu.and_then(|(pt, pc)| {
            let dt = t - pt;
            if dt > 0.05 && snap.process.cpu_s >= pc {
                Some(((snap.process.cpu_s - pc) / dt) * 100.0)
            } else {
                None
            }
        });
        self.prev_proc_cpu = Some((t, snap.process.cpu_s));

        let sys_cpu_pct = self.prev_sys_cpu.and_then(|(pt, pc)| {
            let dt = t - pt;
            let cpus = snap.system.cpus.max(1) as f64;
            if dt > 0.05 && snap.system.cpu_s >= pc {
                Some((((snap.system.cpu_s - pc) / dt) / cpus * 100.0).clamp(0.0, 100.0))
            } else {
                None
            }
        });
        self.prev_sys_cpu = Some((t, snap.system.cpu_s));

        let disk_read_bytes_s = match (self.prev_disk_read, snap.system.disk_read_bytes) {
            (Some((pt, prev)), Some(cur)) if t - pt > 0.05 && cur >= prev => {
                Some((cur - prev) as f64 / (t - pt))
            }
            _ => None,
        };
        self.prev_disk_read = snap.system.disk_read_bytes.map(|v| (t, v));

        let disk_write_bytes_s = match (self.prev_disk_write, snap.system.disk_written_bytes) {
            (Some((pt, prev)), Some(cur)) if t - pt > 0.05 && cur >= prev => {
                Some((cur - prev) as f64 / (t - pt))
            }
            _ => None,
        };
        self.prev_disk_write = snap.system.disk_written_bytes.map(|v| (t, v));

        let fp = StateFingerprint {
            model_id: snap.model.id.clone(),
            loaded: snap.model.loaded,
            phase: snap.state.phase,
            queued: snap.state.queued,
            running: snap.state.running,
            load_state: snap.load.state,
            load_error: snap.load.error.clone(),
            health_status: snap.health.status.clone(),
            total_requests: snap.totals.requests,
            recent_len: snap.recent.len(),
        };
        let state_changed = self.last_state_fingerprint.as_ref() != Some(&fp);
        self.last_state_fingerprint = Some(fp);

        TelemetryPollDelta {
            proc_cpu_pct,
            sys_cpu_pct,
            disk_read_bytes_s,
            disk_write_bytes_s,
            state_changed,
        }
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

pub struct BackendWorker {
    cmd_tx: Sender<WorkerCommand>,
    event_rx: Receiver<UiEvent>,
    latest_telemetry: LatestTelemetrySlot,
    shared: Arc<(Mutex<SharedPollState>, Condvar)>,
    active_chats: Arc<Mutex<HashMap<u64, CancelHandle>>>,
    poller_handle: Option<JoinHandle<()>>,
    action_handle: Option<JoinHandle<()>>,
}

impl BackendWorker {
    pub fn spawn(initial: ConnectionConfig, repaint: Arc<dyn RepaintSignal>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (event_tx, event_rx) = mpsc::channel::<UiEvent>();
        let latest_telemetry: LatestTelemetrySlot = Arc::new(Mutex::new(None));

        let initial_client = ApiClient::new(&initial.base_url, initial.api_key.clone());
        let shared = Arc::new((
            Mutex::new(SharedPollState {
                config: initial,
                client: initial_client,
                active_tab: ActiveTab::Overview,
                window_visible: true,
                config_generation: 0,
                reset_req_poll: true,
                nudge: true,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let active_chats: Arc<Mutex<HashMap<u64, CancelHandle>>> =
            Arc::new(Mutex::new(HashMap::new()));

        let poller_shared = Arc::clone(&shared);
        let poller_tx = event_tx.clone();
        let poller_latest = Arc::clone(&latest_telemetry);
        let poller_repaint = Arc::clone(&repaint);
        let poller_handle = thread::Builder::new()
            .name("flyx-poller".to_owned())
            .spawn(move || poller_loop(poller_shared, poller_tx, poller_latest, poller_repaint))
            .ok();

        let action_shared = Arc::clone(&shared);
        let action_chats = Arc::clone(&active_chats);
        let action_handle = thread::Builder::new()
            .name("flyx-actions".to_owned())
            .spawn(move || action_loop(cmd_rx, action_shared, action_chats, event_tx, repaint))
            .ok();

        Self {
            cmd_tx,
            event_rx,
            latest_telemetry,
            shared,
            active_chats,
            poller_handle,
            action_handle,
        }
    }

    pub fn send(&self, cmd: WorkerCommand) {
        match cmd {
            WorkerCommand::CancelChat { stream_id } => {
                if let Ok(mut map) = self.active_chats.lock()
                    && let Some(handle) = map.remove(&stream_id)
                {
                    handle.cancel();
                }
            }
            WorkerCommand::SetActiveTab(tab) => {
                let (lock, cvar) = &*self.shared;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let changed = guard.active_tab != tab;
                guard.active_tab = tab;
                if changed {
                    if tab == ActiveTab::Requests {
                        guard.reset_req_poll = true;
                    }
                    if matches!(tab, ActiveTab::Requests | ActiveTab::Logs) {
                        guard.nudge = true;
                        cvar.notify_all();
                    }
                }
            }
            WorkerCommand::SetWindowVisible(visible) => {
                let (lock, cvar) = &*self.shared;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let became_visible = !guard.window_visible && visible;
                guard.window_visible = visible;
                if became_visible {
                    guard.nudge = true;
                    cvar.notify_all();
                }
            }
            WorkerCommand::NudgeTelemetry => wake_poller(&self.shared),
            WorkerCommand::SetConnection(cfg) => {
                apply_connection_change(&self.shared, cfg);
            }
            other => {
                let _ = self.cmd_tx.send(other);
            }
        }
    }

    pub fn drain_events(&self) -> Vec<UiEvent> {
        let mut out = Vec::new();
        if let Some((snapshot, derived)) = self
            .latest_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            out.push(UiEvent::Telemetry { snapshot, derived });
        }
        while let Ok(ev) = self.event_rx.try_recv() {
            out.push(ev);
        }
        out
    }

    fn shutdown_inner(&mut self) {
        if let Ok(mut chats) = self.active_chats.lock() {
            for (_, handle) in chats.drain() {
                handle.cancel();
            }
        }
        let client_to_close = {
            let (lock, cvar) = &*self.shared;
            if let Ok(mut guard) = lock.lock() {
                let already = guard.shutdown;
                guard.shutdown = true;
                cvar.notify_all();
                if already {
                    None
                } else {
                    Some(guard.client.clone())
                }
            } else {
                None
            }
        };
        if let Some(client) = client_to_close {
            client.shutdown_connections();
        }
        let _ = self.cmd_tx.send(WorkerCommand::Shutdown);
        if let Some(h) = self.poller_handle.take() {
            let _ = h.join();
        }
        if let Some(h) = self.action_handle.take() {
            let _ = h.join();
        }
    }

    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }
}

impl Drop for BackendWorker {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

fn apply_connection_change(shared: &(Mutex<SharedPollState>, Condvar), cfg: ConnectionConfig) {
    let old_client = {
        let (lock, cvar) = shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let old = if guard.config != cfg {
            let next = ApiClient::new(&cfg.base_url, cfg.api_key.clone());
            let prev = std::mem::replace(&mut guard.client, next);
            guard.config = cfg;
            guard.config_generation = guard.config_generation.wrapping_add(1);
            guard.reset_req_poll = true;
            Some(prev)
        } else {
            None
        };
        guard.nudge = true;
        cvar.notify_all();
        old
    };
    if let Some(old) = old_client {
        old.shutdown_connections();
    }
}

fn wake_poller(shared: &(Mutex<SharedPollState>, Condvar)) {
    let (lock, cvar) = shared;
    if let Ok(mut guard) = lock.lock() {
        guard.nudge = true;
        cvar.notify_all();
    }
}

fn poller_loop(
    shared: Arc<(Mutex<SharedPollState>, Condvar)>,
    event_tx: Sender<UiEvent>,
    latest_telemetry: LatestTelemetrySlot,
    repaint: Arc<dyn RepaintSignal>,
) {
    let mut diff = PollDiffState::default();
    let mut consecutive_failures: u32 = 0;
    let mut last_notice: Option<ConnectionNotice> = None;
    let mut last_gen: u64 = u64::MAX;
    let mut last_started_at: Option<f64> = None;
    let mut last_req_etag: Option<String> = None;
    let mut last_req_poll = Instant::now() - Duration::from_secs(10);
    let mut last_req_state: Option<RequestLogPollState> = None;
    let mut log_cursor: u64 = 0;
    let mut logs_need_reset = false;
    let mut prev_logs_enabled: Option<bool> = None;
    let mut last_logs_error: Option<(u16, String)> = None;

    loop {
        let (client, active_tab, window_visible, config_gen, reset_req_poll) = {
            let (lock, _) = &*shared;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if guard.shutdown {
                return;
            }
            guard.nudge = false;
            let reset_req = std::mem::take(&mut guard.reset_req_poll);
            (
                guard.client.clone(),
                guard.active_tab,
                guard.window_visible,
                guard.config_generation,
                reset_req,
            )
        };

        if config_gen != last_gen {
            last_gen = config_gen;
            diff.reset();
            consecutive_failures = 0;
            last_req_etag = None;
            last_req_poll = Instant::now() - Duration::from_secs(10);
            last_req_state = None;
            log_cursor = 0;
            logs_need_reset = true;
            prev_logs_enabled = None;
            last_logs_error = None;
            last_started_at = None;
        } else if reset_req_poll {
            last_req_poll = Instant::now() - Duration::from_secs(10);
        }

        // 1. Telemetry poll
        match client.telemetry(40, true) {
            Ok(snap) if snap.schema_version == 1 => {
                consecutive_failures = 0;
                if last_notice.is_some() {
                    last_notice = None;
                    let _ = event_tx.send(UiEvent::ConnectionNotice(None));
                    repaint.request_repaint();
                }

                if last_started_at.is_some_and(|prev| (prev - snap.server.started_at).abs() > 0.5) {
                    last_req_etag = None;
                    last_req_poll = Instant::now() - Duration::from_secs(10);
                    log_cursor = 0;
                    logs_need_reset = true;
                    last_logs_error = None;
                    diff.reset();
                }
                last_started_at = Some(snap.server.started_at);

                let derived = diff.compute(&snap);
                let should_repaint = window_visible || derived.state_changed;
                // Overwrite latest telemetry slot so overnight minimization uses O(1) memory.
                {
                    let mut slot = latest_telemetry.lock().unwrap_or_else(|e| e.into_inner());
                    *slot = Some((Box::new(snap), derived));
                }
                if should_repaint {
                    repaint.request_repaint();
                }

                // 2. Conditional Requests poll (2 s cadence while on Requests tab)
                if active_tab == ActiveTab::Requests
                    && last_req_poll.elapsed() >= Duration::from_millis(1900)
                {
                    last_req_poll = Instant::now();
                    match client.requests(50, last_req_etag.as_deref()) {
                        Ok(RequestsFetchOutcome::NotModified) => {}
                        Ok(RequestsFetchOutcome::Updated { etag, response }) => {
                            last_req_etag = etag;
                            let next_state = if response.enabled {
                                RequestLogPollState::Enabled(response.requests)
                            } else {
                                RequestLogPollState::Disabled
                            };
                            if last_req_state.as_ref() != Some(&next_state) {
                                last_req_state = Some(next_state.clone());
                                let _ = event_tx.send(UiEvent::RequestsUpdated(next_state));
                                repaint.request_repaint();
                            }
                        }
                        Err(err) => {
                            let next_state = match err.status {
                                401 | 403 => Some(RequestLogPollState::Denied),
                                404 => Some(RequestLogPollState::Absent),
                                _ => None,
                            };
                            if let Some(st) = next_state
                                && last_req_state.as_ref() != Some(&st)
                            {
                                last_req_state = Some(st.clone());
                                let _ = event_tx.send(UiEvent::RequestsUpdated(st));
                                repaint.request_repaint();
                            }
                        }
                    }
                }

                // 3. Conditional Logs poll (1 Hz while on Logs tab)
                if active_tab == ActiveTab::Logs {
                    match client.logs(log_cursor, 2000) {
                        Ok(resp) => {
                            last_logs_error = None;
                            let restarted = resp.next < log_cursor;
                            if restarted {
                                log_cursor = 0;
                                logs_need_reset = true;
                                if let Ok(fresh) = client.logs(0, 2000) {
                                    log_cursor = fresh.next;
                                    prev_logs_enabled = Some(fresh.enabled);
                                    let reset = restarted || logs_need_reset;
                                    let _ = event_tx.send(UiEvent::LogsAppended {
                                        enabled: fresh.enabled,
                                        reset,
                                        lines: fresh.lines,
                                        missed: fresh.missed,
                                    });
                                    logs_need_reset = false;
                                    repaint.request_repaint();
                                }
                            } else {
                                let enabled_changed = prev_logs_enabled != Some(resp.enabled);
                                log_cursor = resp.next;
                                prev_logs_enabled = Some(resp.enabled);
                                if logs_need_reset
                                    || !resp.lines.is_empty()
                                    || resp.missed > 0
                                    || enabled_changed
                                {
                                    let reset = restarted || logs_need_reset;
                                    let _ = event_tx.send(UiEvent::LogsAppended {
                                        enabled: resp.enabled,
                                        reset,
                                        lines: resp.lines,
                                        missed: resp.missed,
                                    });
                                    logs_need_reset = false;
                                    repaint.request_repaint();
                                }
                            }
                        }
                        Err(err) if matches!(err.status, 401 | 403 | 404) => {
                            let pair = (err.status, err.message);
                            if last_logs_error.as_ref() != Some(&pair) {
                                last_logs_error = Some(pair.clone());
                                let _ = event_tx.send(UiEvent::LogsError {
                                    status: pair.0,
                                    message: pair.1,
                                });
                                repaint.request_repaint();
                            }
                        }
                        Err(_) => {}
                    }
                }
            }
            Ok(bad_schema) => {
                consecutive_failures = consecutive_failures.saturating_add(1);
                if consecutive_failures >= 2 {
                    let notice = Some(ConnectionNotice {
                        message: format!(
                            "Unsupported telemetry schema_version {}",
                            bad_schema.schema_version
                        ),
                        needs_api_key: false,
                        offline: true,
                    });
                    if notice != last_notice {
                        last_notice = notice.clone();
                        let _ = event_tx.send(UiEvent::ConnectionNotice(notice));
                        repaint.request_repaint();
                    }
                }
            }
            Err(err) if err.is_auth() => {
                consecutive_failures = 0;
                let notice = Some(ConnectionNotice {
                    message: "The server wants its API key.".to_owned(),
                    needs_api_key: true,
                    offline: false,
                });
                if notice != last_notice {
                    last_notice = notice.clone();
                    let _ = event_tx.send(UiEvent::ConnectionNotice(notice));
                    repaint.request_repaint();
                }
            }
            Err(err) if err.status == 403 => {
                consecutive_failures = 0;
                let msg = if err.message.trim().is_empty() {
                    "Access denied (HTTP 403). Enable LAN management or configure an API key."
                        .to_owned()
                } else {
                    err.message
                };
                let notice = Some(ConnectionNotice {
                    message: msg,
                    needs_api_key: false,
                    offline: false,
                });
                if notice != last_notice {
                    last_notice = notice.clone();
                    let _ = event_tx.send(UiEvent::ConnectionNotice(notice));
                    repaint.request_repaint();
                }
            }
            Err(err) => {
                consecutive_failures = consecutive_failures.saturating_add(1);
                if consecutive_failures >= 2 {
                    let notice = Some(ConnectionNotice {
                        message: err.message,
                        needs_api_key: false,
                        offline: true,
                    });
                    if notice != last_notice {
                        last_notice = notice.clone();
                        let _ = event_tx.send(UiEvent::ConnectionNotice(notice));
                        repaint.request_repaint();
                    }
                }
            }
        }

        // Gentle backoff while offline (1 s -> 2 s -> 3 s max), waking immediately on nudge.
        let wait_dur = if consecutive_failures >= 8 {
            Duration::from_secs(3)
        } else if consecutive_failures >= 5 {
            Duration::from_secs(2)
        } else {
            Duration::from_secs(1)
        };

        let (lock, cvar) = &*shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.shutdown {
            return;
        }
        if !guard.nudge {
            let (g, _) = cvar
                .wait_timeout(guard, wait_dur)
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        }
        if guard.shutdown {
            return;
        }
    }
}

fn action_loop(
    cmd_rx: Receiver<WorkerCommand>,
    shared: Arc<(Mutex<SharedPollState>, Condvar)>,
    active_chats: Arc<Mutex<HashMap<u64, CancelHandle>>>,
    event_tx: Sender<UiEvent>,
    repaint: Arc<dyn RepaintSignal>,
) {
    let get_client = |shared: &Arc<(Mutex<SharedPollState>, Condvar)>| -> ApiClient {
        let (lock, _) = &**shared;
        lock.lock()
            .unwrap_or_else(|e| e.into_inner())
            .client
            .clone()
    };

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            WorkerCommand::Shutdown => break,

            WorkerCommand::SetConnection(cfg) => {
                apply_connection_change(&shared, cfg);
            }

            WorkerCommand::SetActiveTab(tab) => {
                let (lock, cvar) = &*shared;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let changed = guard.active_tab != tab;
                guard.active_tab = tab;
                if changed {
                    if tab == ActiveTab::Requests {
                        guard.reset_req_poll = true;
                    }
                    if matches!(tab, ActiveTab::Requests | ActiveTab::Logs) {
                        guard.nudge = true;
                        cvar.notify_all();
                    }
                }
            }

            WorkerCommand::SetWindowVisible(visible) => {
                let (lock, cvar) = &*shared;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let became_visible = !guard.window_visible && visible;
                guard.window_visible = visible;
                if became_visible {
                    guard.nudge = true;
                    cvar.notify_all();
                }
            }

            WorkerCommand::NudgeTelemetry => wake_poller(&shared),

            WorkerCommand::LoadModel { want } => {
                let res = get_client(&shared).load_model(&want).map(Box::new);
                let _ = event_tx.send(UiEvent::LoadStatusUpdated(res));
                repaint.request_repaint();
                wake_poller(&shared);
            }

            WorkerCommand::CancelFetch => {
                let res = get_client(&shared).cancel_fetch().map(Box::new);
                let _ = event_tx.send(UiEvent::LoadStatusUpdated(res));
                repaint.request_repaint();
                wake_poller(&shared);
            }

            WorkerCommand::UnloadModel => {
                let res = get_client(&shared).unload_model().map(Box::new);
                let _ = event_tx.send(UiEvent::LoadStatusUpdated(res));
                repaint.request_repaint();
                wake_poller(&shared);
            }

            WorkerCommand::GetHubConfig => {
                let res = get_client(&shared).hub_config();
                let _ = event_tx.send(UiEvent::HubConfigLoaded(res));
                repaint.request_repaint();
            }

            WorkerCommand::SetHubEndpoint { endpoint } => {
                let res = get_client(&shared).set_hub_config(&endpoint);
                let _ = event_tx.send(UiEvent::HubConfigLoaded(res));
                repaint.request_repaint();
            }

            WorkerCommand::HubSearch {
                seq,
                query,
                sort,
                arch,
                limit,
                cursor,
            } => {
                let res = get_client(&shared).hub_search(&query, &sort, &arch, limit, &cursor);
                let _ = event_tx.send(UiEvent::HubSearchResult { seq, result: res });
                repaint.request_repaint();
            }

            WorkerCommand::HubFiles { seq, repo_spec } => {
                let res = get_client(&shared).hub_files(&repo_spec).map(Box::new);
                let _ = event_tx.send(UiEvent::HubFilesResult { seq, result: res });
                repaint.request_repaint();
            }

            WorkerCommand::HubDrafterProbe { seq, name } => {
                let res = get_client(&shared).hub_drafter_probe(&name);
                let _ = event_tx.send(UiEvent::HubDrafterProbeResult { seq, result: res });
                repaint.request_repaint();
            }

            WorkerCommand::HubCached { seq } => {
                let res = get_client(&shared).hub_cached();
                let _ = event_tx.send(UiEvent::HubCachedResult { seq, result: res });
                repaint.request_repaint();
            }

            WorkerCommand::DeleteCached { name } => {
                let res = get_client(&shared).delete_cached(&name);
                let _ = event_tx.send(UiEvent::DeleteCachedResult { name, result: res });
                repaint.request_repaint();
            }

            WorkerCommand::HubDir { seq, path } => {
                let res = get_client(&shared).hub_dir(&path);
                let _ = event_tx.send(UiEvent::HubDirResult { seq, result: res });
                repaint.request_repaint();
            }

            WorkerCommand::PickHubDir { title, start } => {
                let client = get_client(&shared);
                let tx = event_tx.clone();
                let rp = Arc::clone(&repaint);
                let _ = thread::Builder::new()
                    .name("flyx-dir-dialog".to_owned())
                    .spawn(move || {
                        let res = client.pick_hub_dir(&PickDirRequest { title, start });
                        let _ = tx.send(UiEvent::PickHubDirResult(res));
                        rp.request_repaint();
                    });
            }

            WorkerCommand::HubLoras {
                seq,
                base,
                model,
                cursor,
            } => {
                let res = get_client(&shared).hub_loras(
                    base.as_deref(),
                    model.as_deref(),
                    30,
                    &cursor,
                );
                let _ = event_tx.send(UiEvent::HubLorasResult { seq, result: res });
                repaint.request_repaint();
            }

            WorkerCommand::HubLoraInspect { seq, repo_spec } => {
                let res = get_client(&shared).hub_lora_inspect(&repo_spec);
                let _ = event_tx.send(UiEvent::HubLoraInspectResult { seq, result: res });
                repaint.request_repaint();
            }

            WorkerCommand::ListDeviceProcesses { seq, kind } => {
                let res = get_client(&shared).device_processes(kind);
                let _ = event_tx.send(UiEvent::DeviceProcessesResult {
                    seq,
                    kind,
                    result: res,
                });
                repaint.request_repaint();
            }

            WorkerCommand::CloseDeviceApp { req } => {
                let id = req.id.clone();
                let res = get_client(&shared).close_device_app(&req);
                let _ = event_tx.send(UiEvent::DeviceCloseResult { id, result: res });
                repaint.request_repaint();
                wake_poller(&shared);
            }

            WorkerCommand::GetNetworkSettings => {
                let res = get_client(&shared).network_settings();
                let _ = event_tx.send(UiEvent::NetworkSettingsResult(res));
                repaint.request_repaint();
            }

            WorkerCommand::UpdateNetworkSettings(req) => {
                let res = get_client(&shared).update_network_settings(&req);
                let _ = event_tx.send(UiEvent::NetworkSettingsResult(res));
                repaint.request_repaint();
            }

            WorkerCommand::GetStartupSettings => {
                let res = get_client(&shared).startup_settings();
                let _ = event_tx.send(UiEvent::StartupSettingsResult(res));
                repaint.request_repaint();
            }

            WorkerCommand::UpdateStartupSettings(req) => {
                let res = get_client(&shared).update_startup_settings(&req);
                let _ = event_tx.send(UiEvent::StartupSettingsResult(res));
                repaint.request_repaint();
            }

            WorkerCommand::LaunchAgent(req) => {
                let client = get_client(&shared);
                let tx = event_tx.clone();
                let rp = Arc::clone(&repaint);
                if req.dir.is_none() {
                    let _ = thread::Builder::new()
                        .name("flyx-agent-launch".to_owned())
                        .spawn(move || {
                            let res = client.launch_agent(&req);
                            let _ = tx.send(UiEvent::AgentLaunchResult(res));
                            rp.request_repaint();
                        });
                } else {
                    let res = client.launch_agent(&req);
                    let _ = tx.send(UiEvent::AgentLaunchResult(res));
                    rp.request_repaint();
                }
            }

            WorkerCommand::StartChat {
                stream_id,
                session_id,
                request,
            } => {
                // Cancel any prior stream cleanly.
                let cancel = CancelHandle::new();
                if let Ok(mut map) = active_chats.lock() {
                    for (_, old) in map.drain() {
                        old.cancel();
                    }
                    map.insert(stream_id, cancel.clone());
                }
                let cfg = {
                    let (lock, _) = &*shared;
                    lock.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .config
                        .clone()
                };
                let tx = event_tx.clone();
                let rp = Arc::clone(&repaint);
                let chats_map = Arc::clone(&active_chats);
                let poller_shared = Arc::clone(&shared);
                let _ = thread::Builder::new()
                    .name(format!("flyx-chat-{stream_id}"))
                    .spawn(move || {
                        run_chat_stream(
                            &cfg.base_url,
                            cfg.api_key.as_deref(),
                            stream_id,
                            &session_id,
                            &request,
                            cancel,
                            &tx,
                            &rp,
                        );
                        if let Ok(mut map) = chats_map.lock() {
                            map.remove(&stream_id);
                        }
                        // Nudge telemetry 300 ms later so recent[] picks up engine timings.
                        thread::sleep(Duration::from_millis(300));
                        wake_poller(&poller_shared);
                    });
            }

            WorkerCommand::CancelChat { stream_id } => {
                if let Ok(mut map) = active_chats.lock()
                    && let Some(handle) = map.remove(&stream_id)
                {
                    handle.cancel();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connection_config_debug_redacts_api_key() {
        let cfg = ConnectionConfig::new("http://127.0.0.1:8080", Some("sk-super-secret".into()));
        let dbg = format!("{cfg:?}");
        assert!(dbg.contains("127.0.0.1:8080"));
        assert!(dbg.contains("<redacted>"));
        assert!(!dbg.contains("sk-super-secret"));
    }
}
