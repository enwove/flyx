// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Central modular application state (`AppState`) with isolated per-page state
//! structs so parallel page implementations never conflict on state ownership.

use crate::api::client::normalize_base_url;
use crate::api::types::*;
use crate::api::worker::{
    ActiveTab, BackendWorker, ConnectionConfig, ConnectionNotice, RequestLogPollState, RequestSeq,
    TelemetryPollDelta, UiEvent, WorkerCommand,
};
use crate::components::closing::Closing;
use crate::format::{is_vram_error, parse_vram_needed_bytes};
use crate::i18n::{Lang, t};
use crate::storage::{
    ChatParams, ModelsTab, SavedChat, SavedMessage, UiStore, load_store, prune_chats, save_store,
};
use crate::telemetry::TelemetryHistory;
use crate::theme::ThemeMode;
use cpui::Ui;
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_LOG_LINES: usize = 4000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Tab {
    #[default]
    Overview,
    Model,
    Chat,
    Requests,
    Logs,
    Integration,
    Settings,
}

impl Tab {
    /// Sidebar navigation order.
    pub const SIDEBAR_ORDER: &'static [Tab] = &[
        Tab::Overview,
        Tab::Model,
        Tab::Requests,
        Tab::Chat,
        Tab::Logs,
        Tab::Integration,
        Tab::Settings,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Overview => "overview",
            Self::Model => "model",
            Self::Chat => "chat",
            Self::Requests => "requests",
            Self::Logs => "logs",
            Self::Integration => "integration",
            Self::Settings => "settings",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Model => "Model",
            Self::Chat => "Chat",
            Self::Requests => "Requests",
            Self::Logs => "Logs",
            Self::Integration => "Integration",
            Self::Settings => "Server settings",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "overview" => Some(Self::Overview),
            "model" | "models" => Some(Self::Model),
            "chat" => Some(Self::Chat),
            "requests" | "request" => Some(Self::Requests),
            "logs" | "log" => Some(Self::Logs),
            "integration" | "docs" | "connect" => Some(Self::Integration),
            "settings" | "server" => Some(Self::Settings),
            _ => None,
        }
    }

    pub fn to_active_tab(self) -> ActiveTab {
        match self {
            Self::Overview => ActiveTab::Overview,
            Self::Model => ActiveTab::Model,
            Self::Chat => ActiveTab::Chat,
            Self::Requests => ActiveTab::Requests,
            Self::Logs => ActiveTab::Logs,
            Self::Integration => ActiveTab::Integration,
            Self::Settings => ActiveTab::Settings,
        }
    }

    pub fn from_shortcut_digit(d: usize) -> Option<Self> {
        Self::SIDEBAR_ORDER.get(d.checked_sub(1)?).copied()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShellKind {
    #[cfg_attr(windows, default)]
    PowerShell,
    #[cfg_attr(not(windows), default)]
    Bash,
}

impl ShellKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::PowerShell => "Windows PowerShell",
            Self::Bash => "Bash / zsh",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VramRowStatus {
    Closing,
    StillRunning,
    NoWindow,
    Error(String),
}

#[derive(Debug, Clone)]
pub enum ConfirmAction {
    ReloadModel(Box<LoadWant>),
    UnloadModel(String),
    ForceQuitApp {
        id: String,
        name: String,
        kind: DeviceMemKind,
    },
    DeleteCached {
        name: String,
        size_bytes: u64,
    },
    ClearAllChats(usize),
}

// ============================================================================
// Modular Per-Page State Structs (isolated for Wave 3 parallel page builders)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelView {
    #[default]
    Current,
    Library,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelSettingsTab {
    #[default]
    General,
    Speculative,
    Vision,
    Lora,
}

#[derive(Debug, Clone)]
pub enum ModelGearMode {
    Library,
    /// The remembered load or failed attempt whose settings the dialog opened.
    Again(Box<LoadWant>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftSourceMode {
    #[default]
    Default,
    Custom,
    Saved,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VisionSourceMode {
    #[default]
    Default,
    Custom,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoadFormState {
    pub ctx: String,
    pub auto: String,
    pub kv: String,
    pub kv_ram: String,
    pub kv_gpu: String,
    pub vram_reserve: String,
    pub ram_reserve: String,
    pub workload: String,
    pub first_output_weight: String,
    pub name: String,
    pub prefer: Option<String>,
    pub shards: Vec<String>,
    pub spec: bool,
    pub draft_source: DraftSourceMode,
    pub drafter: String,
    pub drafter_kind: String,
    pub draft_auto: bool,
    pub saved_drafter: Option<String>,
    pub saved_drafters: Vec<String>,
    pub width: String,
    pub draft_head: String,
    pub draft_weights: String,
    pub lookup: bool,
    pub draft_trees: String,
    pub vision: bool,
    pub vision_source: VisionSourceMode,
    pub mmproj: String,
    pub vision_device: String,
    pub vision_quant: String,
    pub vision_max_tokens: String,
    pub lora: String,
}

impl Default for LoadFormState {
    fn default() -> Self {
        Self {
            ctx: String::new(),
            auto: String::new(),
            kv: String::new(),
            kv_ram: String::new(),
            kv_gpu: String::new(),
            vram_reserve: String::new(),
            ram_reserve: String::new(),
            workload: String::new(),
            first_output_weight: String::new(),
            name: String::new(),
            prefer: None,
            shards: Vec::new(),
            spec: true,
            draft_source: DraftSourceMode::Default,
            drafter: String::new(),
            drafter_kind: String::new(),
            draft_auto: false,
            saved_drafter: None,
            saved_drafters: Vec::new(),
            width: String::new(),
            draft_head: String::new(),
            draft_weights: String::new(),
            lookup: true,
            draft_trees: String::new(),
            vision: true,
            vision_source: VisionSourceMode::Default,
            mmproj: String::new(),
            vision_device: "disk".to_owned(),
            vision_quant: "q8".to_owned(),
            vision_max_tokens: String::new(),
            lora: String::new(),
        }
    }
}

#[derive(Debug, Default)]
pub struct ModelPageState {
    pub view: ModelView,
    pub initial_view_decided: bool,
    pub library_tab: ModelsTab,
    pub settings_tab: ModelSettingsTab,
    pub gear_modal: Option<ModelGearMode>,
    pub form: LoadFormState,
    pub synced_loaded_key: Option<String>,
    pub action_error: Option<String>,
    pub vram_inline_open: bool,
    pub last_attempt: Option<LoadWant>,
    pub was_busy: bool,
    pub shell: ShellKind,

    // Hub search & repo browser
    pub hub_config: Option<HubConfig>,
    pub hub_endpoint_open: bool,
    pub hub_endpoint_draft: String,
    pub hub_endpoint_error: Option<String>,
    pub hub_query: String,
    pub hub_sort: String,
    pub hub_arch: String,
    pub hub_cursors: Vec<String>,
    pub hub_page: usize,
    pub hub_search_seq: RequestSeq,
    pub hub_searching: bool,
    pub hub_search_error: Option<String>,
    pub hub_results: Option<HubSearchResponse>,
    pub selected_repo: Option<String>,
    pub repo_seq: RequestSeq,
    pub repo_loading: bool,
    pub repo_error: Option<String>,
    pub repo_files: Option<HubRepoFiles>,
    pub selected_file: Option<String>,
    pub selected_drafter_companion: Option<String>,
    pub selected_vision_companion: Option<String>,

    // Local library & folder browser
    pub cached_seq: RequestSeq,
    pub cached_loading: bool,
    pub cached_error: Option<String>,
    pub cached: Option<HubCachedResponse>,
    pub local_filter: String,
    pub selected_local_path: Option<String>,
    pub dir_seq: RequestSeq,
    pub dir_loading: bool,
    pub dir_error: Option<String>,
    pub dir_path_input: String,
    pub dir_listing: Option<HubDirResponse>,
    pub picking_dir: bool,

    // LoRA discovery & inspection
    pub lora_base_input: String,
    pub lora_seq: RequestSeq,
    pub lora_loading: bool,
    pub lora_error: Option<String>,
    pub loras: Option<HubLorasResponse>,
    pub expanded_lora_repo: Option<String>,
    pub lora_detail_seq: RequestSeq,
    pub lora_detail_loading: bool,
    pub lora_detail: Option<HubLoraInspectResponse>,

    // Drafter probe
    pub drafter_probe_seq: RequestSeq,
    pub drafter_probing: bool,
}

#[derive(Debug, Default)]
pub struct ChatPageState {
    pub chats: Vec<SavedChat>,
    pub active_chat_id: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub draft: String,
    pub attachments: Vec<ChatAttachment>,
    pub attachment_error: Option<String>,
    pub composer_focused: bool,
    pub streaming: bool,
    pub active_stream_id: u64,
    pub next_stream_id: u64,
    pub params: ChatParams,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RequestReaderTab {
    #[default]
    Conversation,
    Details,
    RequestJson,
    ResponseJson,
}

#[derive(Debug, Default)]
pub struct RequestsPageState {
    pub poll_state: Option<RequestLogPollState>,
    pub entries: Vec<RequestLogEntry>,
    pub selected_id: Option<String>,
    pub search: String,
    pub api_filter: String,
    pub reader_tab: RequestReaderTab,
    pub reader_wide: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogLevelFilter {
    #[default]
    All,
    Info,
    Warn,
    Error,
}

#[derive(Debug)]
pub struct LogsPageState {
    pub enabled: bool,
    pub entries: Vec<SystemLogLine>,
    pub paused_buffer: Vec<SystemLogLine>,
    pub missed: u64,
    pub error: Option<(u16, String)>,
    pub level_filter: LogLevelFilter,
    pub search: String,
    pub paused: bool,
}

impl Default for LogsPageState {
    fn default() -> Self {
        Self {
            enabled: true,
            entries: Vec::new(),
            paused_buffer: Vec::new(),
            missed: 0,
            error: None,
            level_filter: LogLevelFilter::All,
            search: String::new(),
            paused: false,
        }
    }
}

impl LogsPageState {
    /// Resumes streaming and flushes any log lines buffered while paused.
    pub fn resume(&mut self) {
        self.paused = false;
        if !self.paused_buffer.is_empty() {
            self.entries.append(&mut self.paused_buffer);
            if self.entries.len() > MAX_LOG_LINES {
                let excess = self.entries.len() - MAX_LOG_LINES;
                self.entries.drain(0..excess);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AgentKind {
    #[default]
    Claude,
    Codex,
    DeepSeek,
    OpenCode,
    Pi,
    Other,
}

impl AgentKind {
    pub const ALL: &'static [AgentKind] = &[
        AgentKind::Claude,
        AgentKind::Codex,
        AgentKind::DeepSeek,
        AgentKind::OpenCode,
        AgentKind::Pi,
        AgentKind::Other,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::DeepSeek => "deepseek",
            Self::OpenCode => "opencode",
            Self::Pi => "pi",
            Self::Other => "other",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Claude => "Claude Code",
            Self::Codex => "Codex CLI",
            Self::DeepSeek => "DeepSeek Harness",
            Self::OpenCode => "OpenCode",
            Self::Pi => "Pi",
            Self::Other => "Others",
        }
    }

    pub fn launch_agent(self) -> Option<LaunchAgent> {
        match self {
            Self::Claude => Some(LaunchAgent::Claude),
            Self::Codex => Some(LaunchAgent::Codex),
            _ => None,
        }
    }
}

/// Clients with settings of their own among the agents without a guide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OtherClient {
    #[default]
    Any,
    Cursor,
    Cline,
    Continue,
}

/// The language of the API examples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExampleLanguage {
    #[cfg_attr(windows, default)]
    PowerShell,
    #[cfg_attr(not(windows), default)]
    Curl,
    Python,
    JavaScript,
}

/// The call the API examples make.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExampleCall {
    #[default]
    Chat,
    ChatStream,
    Responses,
    Messages,
}

/// The part of the API reference shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReferencePart {
    #[default]
    Endpoints,
    Fields,
    Sampling,
    Sessions,
    Flags,
    Telemetry,
}

#[derive(Debug)]
pub struct IntegrationPageState {
    pub selected_agent: AgentKind,
    pub other_client: OtherClient,
    pub claude_permission: Option<ClaudePermissionMode>,
    pub shell: ShellKind,
    pub example_language: ExampleLanguage,
    pub example_call: ExampleCall,
    pub reference: ReferencePart,
    pub launch_dialog_open: bool,
    pub launch_dir: String,
    pub picking_dir: bool,
    pub launching: bool,
    pub launch_error: Option<String>,
}

impl Default for IntegrationPageState {
    fn default() -> Self {
        Self {
            selected_agent: AgentKind::Claude,
            other_client: OtherClient::default(),
            claude_permission: Some(ClaudePermissionMode::BypassPermissions),
            shell: ShellKind::default(),
            example_language: ExampleLanguage::default(),
            example_call: ExampleCall::default(),
            reference: ReferencePart::default(),
            launch_dialog_open: false,
            launch_dir: String::new(),
            picking_dir: false,
            launching: false,
            launch_error: None,
        }
    }
}

#[derive(Debug, Default)]
pub struct SettingsPageState {
    pub network: Option<NetworkSettings>,
    pub network_loading: bool,
    pub network_saving: bool,
    pub network_error: Option<String>,
    pub startup: Option<StartupSettings>,
    pub startup_loading: bool,
    pub startup_saving: bool,
    pub startup_error: Option<String>,
    pub loaded_once: bool,
}

// ============================================================================
// Root AppState
// ============================================================================

pub struct AppState {
    // Connection & global preferences
    pub server_url: String,
    pub server_url_draft: String,
    pub api_key: Option<String>,
    pub api_key_draft: String,
    pub tab: Tab,
    pub explicit_tab_given: bool,
    pub lang: Lang,
    pub theme_mode: ThemeMode,
    pub sidebar_collapsed: bool,

    // Live telemetry & status
    pub telemetry: Option<TelemetrySnapshot>,
    pub last_poll_delta: TelemetryPollDelta,
    pub history: TelemetryHistory,
    pub offline: bool,
    pub auth_required: bool,
    pub notice: Option<ConnectionNotice>,
    /// The notice was read and closed; the next one shows again.
    pub notice_closed: bool,
    // VRAM / RAM process inspector modal
    pub vram_modal_kind: Option<DeviceMemKind>,
    pub vram_apps: Option<DeviceProcessesSnapshot>,
    pub vram_loading: bool,
    pub vram_error: Option<String>,
    pub vram_needed_bytes: u64,
    pub vram_base_free: Option<u64>,
    pub vram_show_all: bool,
    pub vram_row_status: BTreeMap<String, VramRowStatus>,
    pub vram_seq: RequestSeq,

    // Global confirmation modal
    pub confirm_action: Option<ConfirmAction>,
    pub closing: Option<Closing>,
    pub close_remember: bool,

    // Persisted viewer data
    pub visited_hints: BTreeSet<String>,
    pub hints_closed: BTreeSet<String>,
    pub folders: Vec<String>,
    pub last_project_dir: Option<String>,
    pub store: UiStore,

    // Standalone local `flyx serve` spawn state (wired in main.rs)
    pub server_spawn_status: Option<String>,
    pub local_server_running: bool,
    pub start_local_server_requested: bool,
    pub stop_local_server_requested: bool,

    // Background worker & monotonic request sequence
    pub worker: Option<BackendWorker>,
    pub next_seq: RequestSeq,
    pub first_telemetry_handled: bool,

    // Modular per-page states
    /// The time pointed at in a chart of the overview.
    pub overview_mark: Option<f64>,
    pub model: ModelPageState,
    pub chat: ChatPageState,
    pub requests: RequestsPageState,
    pub logs: LogsPageState,
    pub integration: IntegrationPageState,
    pub settings: SettingsPageState,
}

impl AppState {
    pub fn from_store_and_overrides(
        url_override: Option<String>,
        tab_override: Option<Tab>,
        lang_override: Option<Lang>,
        theme_override: Option<ThemeMode>,
        env_api_key: Option<String>,
    ) -> Self {
        let store = load_store();
        let server_url = normalize_base_url(url_override.as_deref().unwrap_or(&store.server_url));
        let api_key = env_api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let tab = tab_override
            .or_else(|| Tab::from_str_opt(&store.tab))
            .unwrap_or(Tab::Overview);
        let lang = lang_override
            .or(store.lang)
            .unwrap_or_else(Lang::detect_system);
        let theme_mode = theme_override.unwrap_or(store.theme);

        let mut model = ModelPageState {
            library_tab: store.models_tab,
            hub_sort: "trending".to_owned(),
            ..Default::default()
        };
        if let Some(first_folder) = store.folders.first() {
            model.dir_path_input = first_folder.clone();
        }

        let mut chat = ChatPageState {
            chats: store.chats.clone(),
            active_chat_id: store.active_chat_id.clone(),
            params: store.chat_params.clone(),
            next_stream_id: 1,
            ..Default::default()
        };
        if let Some(active_id) = chat.active_chat_id.as_deref()
            && let Some(saved) = chat.chats.iter().find(|c| c.id == active_id)
        {
            chat.messages = saved.msgs.iter().map(saved_to_chat_message).collect();
        }

        let mut integration = IntegrationPageState::default();
        if let Some(dir) = &store.last_project_dir {
            integration.launch_dir = dir.clone();
        }

        let mut visited_hints = store.visited_hints.clone();
        visited_hints.insert(tab.id().to_owned());

        Self {
            server_url_draft: server_url.clone(),
            server_url,
            api_key_draft: String::new(),
            api_key,
            tab,
            explicit_tab_given: tab_override.is_some(),
            lang,
            theme_mode,
            sidebar_collapsed: store.sidebar_collapsed,
            telemetry: None,
            last_poll_delta: TelemetryPollDelta::default(),
            history: TelemetryHistory::default(),
            offline: false,
            auth_required: false,
            notice: None,
            notice_closed: false,
            vram_modal_kind: None,
            vram_apps: None,
            vram_loading: false,
            vram_error: None,
            vram_needed_bytes: 0,
            vram_base_free: None,
            vram_show_all: false,
            vram_row_status: BTreeMap::new(),
            vram_seq: 0,
            confirm_action: None,
            closing: None,
            close_remember: false,
            visited_hints,
            hints_closed: store.hints_closed.clone(),
            folders: store.folders.clone(),
            last_project_dir: store.last_project_dir.clone(),
            store,
            server_spawn_status: None,
            local_server_running: false,
            start_local_server_requested: false,
            stop_local_server_requested: false,
            worker: None,
            next_seq: 1,
            first_telemetry_handled: false,
            overview_mark: None,
            model,
            chat,
            requests: RequestsPageState::default(),
            logs: LogsPageState::default(),
            integration,
            settings: SettingsPageState::default(),
        }
    }

    pub fn next_request_seq(&mut self) -> RequestSeq {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        seq
    }

    pub fn send_cmd(&self, cmd: WorkerCommand) {
        if let Some(worker) = &self.worker {
            worker.send(cmd);
        }
    }

    pub fn connection_config(&self) -> ConnectionConfig {
        ConnectionConfig::new(&self.server_url, self.api_key.clone())
    }

    pub fn switch_tab(&mut self, tab: Tab) {
        if self.tab != tab {
            self.tab = tab;
            self.visited_hints.insert(tab.id().to_owned());
            self.send_cmd(WorkerCommand::SetActiveTab(tab.to_active_tab()));
            if tab == Tab::Settings && !self.settings.loaded_once {
                self.refresh_settings();
            }
            if tab == Tab::Model && self.model.cached.is_none() && !self.model.cached_loading {
                self.refresh_cached_models();
            }
            self.persist_store();
        }
    }

    pub fn open_model_library(&mut self) {
        self.model.view = ModelView::Library;
        self.switch_tab(Tab::Model);
    }

    pub fn open_model_current(&mut self) {
        self.model.view = ModelView::Current;
        self.switch_tab(Tab::Model);
    }

    pub fn open_request_detail(&mut self, request_id: String) {
        self.requests.selected_id = Some(request_id);
        self.requests.reader_tab = RequestReaderTab::Conversation;
        self.switch_tab(Tab::Requests);
    }

    pub fn set_lang(&mut self, lang: Lang) {
        if self.lang != lang {
            self.lang = lang;
            self.persist_store();
        }
    }

    pub fn set_theme_mode(&mut self, mode: ThemeMode) {
        if self.theme_mode != mode {
            self.theme_mode = mode;
            self.persist_store();
        }
    }

    pub fn set_sidebar_collapsed(&mut self, collapsed: bool) {
        if self.sidebar_collapsed != collapsed {
            self.sidebar_collapsed = collapsed;
            self.persist_store();
        }
    }

    pub fn apply_api_key(&mut self, key: String) {
        let trimmed = key.trim();
        self.api_key = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        };
        self.api_key_draft.clear();
        self.notice = None;
        self.auth_required = false;
        self.settings.loaded_once = false;
        self.send_cmd(WorkerCommand::SetConnection(self.connection_config()));
    }

    pub fn apply_server_url(&mut self, url: String) {
        let normalized = normalize_base_url(&url);
        self.server_url = normalized.clone();
        self.server_url_draft = normalized;
        self.history.clear();
        self.telemetry = None;
        self.offline = false;
        self.notice = None;
        self.settings.loaded_once = false;
        self.logs.entries.clear();
        self.logs.paused_buffer.clear();
        self.logs.missed = 0;
        self.logs.error = None;
        self.requests.entries.clear();
        self.requests.selected_id = None;
        self.requests.poll_state = None;
        self.send_cmd(WorkerCommand::SetConnection(self.connection_config()));
        self.persist_store();
    }

    pub fn dismiss_hint(&mut self, key: String) {
        self.hints_closed.insert(key);
        self.persist_store();
    }

    pub fn open_vram_modal(&mut self, kind: DeviceMemKind, needed_bytes: u64) {
        self.vram_modal_kind = Some(kind);
        self.vram_needed_bytes = needed_bytes;
        self.vram_base_free = None;
        self.vram_show_all = false;
        self.vram_row_status.clear();
        self.vram_error = None;
        self.vram_apps = None;
        self.refresh_vram_apps(kind);
    }

    pub fn close_vram_modal(&mut self) {
        self.vram_modal_kind = None;
    }

    pub fn refresh_vram_apps(&mut self, kind: DeviceMemKind) {
        let seq = self.next_request_seq();
        self.vram_seq = seq;
        self.vram_loading = true;
        self.vram_error = None;
        self.send_cmd(WorkerCommand::ListDeviceProcesses { seq, kind });
    }

    pub fn refresh_settings(&mut self) {
        self.settings.network_loading = true;
        self.settings.startup_loading = true;
        self.settings.network_error = None;
        self.settings.startup_error = None;
        self.send_cmd(WorkerCommand::GetNetworkSettings);
        self.send_cmd(WorkerCommand::GetStartupSettings);
    }

    pub fn refresh_cached_models(&mut self) {
        let seq = self.next_request_seq();
        self.model.cached_seq = seq;
        self.model.cached_loading = true;
        self.model.cached_error = None;
        self.send_cmd(WorkerCommand::HubCached { seq });
    }

    pub fn is_loopback_server(&self) -> bool {
        is_loopback_url(&self.server_url)
    }

    pub fn persist_store(&mut self) {
        self.store.tab = self.tab.id().to_owned();
        self.store.lang = Some(self.lang);
        self.store.theme = self.theme_mode;
        self.store.sidebar_collapsed = self.sidebar_collapsed;
        self.store.server_url = self.server_url.clone();
        self.store.models_tab = self.model.library_tab;
        self.store.folders = self.folders.clone();
        self.store.last_project_dir = self.last_project_dir.clone();
        self.store.visited_hints = self.visited_hints.clone();
        self.store.hints_closed = self.hints_closed.clone();
        prune_chats(&mut self.chat.chats);
        self.store.chats = self.chat.chats.clone();
        self.store.active_chat_id = self.chat.active_chat_id.clone();
        self.store.chat_params = self.chat.params.clone();
        let _ = save_store(&mut self.store);
    }

    /// Drains all queued `UiEvent`s from the background worker and applies them to `AppState`.
    pub fn poll_events(&mut self, ui: &mut Ui<'_>) {
        let events = match &self.worker {
            Some(worker) => worker.drain_events(),
            None => return,
        };

        for ev in events {
            match ev {
                UiEvent::Telemetry { snapshot, derived } => {
                    self.offline = false;
                    self.auth_required = false;
                    self.server_spawn_status = None;
                    self.history.push(&snapshot, &derived);
                    self.last_poll_delta = derived;

                    let busy = snapshot.load.state.is_busy();
                    if self.model.was_busy && !busy && self.tab == Tab::Model {
                        self.refresh_cached_models();
                    }
                    self.model.was_busy = busy;

                    if !self.first_telemetry_handled {
                        self.first_telemetry_handled = true;
                        let no_model = snapshot.model.id.as_deref().is_none_or(str::is_empty);
                        if !self.explicit_tab_given
                            && self.tab == Tab::Overview
                            && no_model
                            && !busy
                        {
                            self.switch_tab(Tab::Model);
                        }
                        if !self.model.initial_view_decided {
                            self.model.initial_view_decided = true;
                            // A model to load again is offered on the Current view.
                            let load = &snapshot.load;
                            if no_model && !busy && load.error.is_none() && load.remembered.is_none() {
                                self.model.view = ModelView::Library;
                            }
                        }
                    }

                    if !busy && is_vram_error(snapshot.load.error.as_deref()) {
                        let need = parse_vram_needed_bytes(snapshot.load.error.as_deref());
                        if !self.model.vram_inline_open {
                            self.model.vram_inline_open = true;
                            self.vram_needed_bytes = need;
                            self.refresh_vram_apps(DeviceMemKind::Vram);
                        }
                    }

                    self.telemetry = Some(*snapshot);
                }

                UiEvent::ConnectionNotice(notice) => {
                    match &notice {
                        Some(n) => {
                            self.offline = n.offline;
                            self.auth_required = n.needs_api_key;
                        }
                        None => {
                            self.offline = false;
                            self.auth_required = false;
                        }
                    }
                    self.notice = notice;
                    self.notice_closed = false;
                }

                UiEvent::RequestsUpdated(poll_state) => {
                    if let RequestLogPollState::Enabled(ref list) = poll_state {
                        self.requests.entries = list.clone();
                    }
                    self.requests.poll_state = Some(poll_state);
                }

                UiEvent::LogsAppended {
                    enabled,
                    reset,
                    lines,
                    missed,
                } => {
                    self.logs.enabled = enabled;
                    self.logs.error = None;
                    if reset {
                        self.logs.entries.clear();
                        self.logs.paused_buffer.clear();
                        self.logs.missed = 0;
                    }
                    self.logs.missed = self.logs.missed.saturating_add(missed);
                    let target = if self.logs.paused {
                        &mut self.logs.paused_buffer
                    } else {
                        &mut self.logs.entries
                    };
                    target.extend(lines);
                    if target.len() > MAX_LOG_LINES {
                        let excess = target.len() - MAX_LOG_LINES;
                        target.drain(0..excess);
                    }
                }

                UiEvent::LogsError { status, message } => {
                    self.logs.error = Some((status, message));
                }

                UiEvent::ActionResult { action, result } => {
                    if let Err(err) = result {
                        ui.toast(format!("{action} failed"))
                            .description(err.message)
                            .danger();
                    }
                }

                UiEvent::LoadStatusUpdated(res) => match res {
                    Ok(status) => {
                        self.model.action_error = None;
                        if let Some(tm) = &mut self.telemetry {
                            tm.load = *status;
                        }
                    }
                    Err(err) => {
                        self.model.action_error = Some(err.message.clone());
                        ui.toast("Model action failed")
                            .description(err.message)
                            .danger();
                    }
                },

                UiEvent::HubConfigLoaded(res) => match res {
                    Ok(cfg) => {
                        self.model.hub_endpoint_draft = cfg.endpoint.clone();
                        self.model.hub_endpoint_error = None;
                        self.model.hub_config = Some(cfg);
                    }
                    Err(err) => {
                        self.model.hub_endpoint_error = Some(err.message);
                    }
                },

                UiEvent::HubSearchResult { seq, result } => {
                    if seq == self.model.hub_search_seq {
                        self.model.hub_searching = false;
                        match result {
                            Ok(resp) => {
                                self.model.hub_search_error = None;
                                self.model.hub_results = Some(resp);
                            }
                            Err(err) => {
                                self.model.hub_search_error = Some(err.message);
                            }
                        }
                    }
                }

                UiEvent::HubFilesResult { seq, result } => {
                    if seq == self.model.repo_seq {
                        self.model.repo_loading = false;
                        match result {
                            Ok(files) => {
                                self.model.repo_error = None;
                                self.model.repo_files = Some(*files);
                            }
                            Err(err) => {
                                self.model.repo_error = Some(err.message);
                            }
                        }
                    }
                }

                UiEvent::HubDrafterProbeResult { seq, result } => {
                    if seq == self.model.drafter_probe_seq {
                        self.model.drafter_probing = false;
                        if let Ok(probe) = result
                            && let Some(kind) = probe.kind
                            && !self.model.form.draft_auto
                        {
                            self.model.form.drafter_kind = kind;
                        }
                    }
                }

                UiEvent::HubCachedResult { seq, result } => {
                    if seq == self.model.cached_seq {
                        self.model.cached_loading = false;
                        match result {
                            Ok(resp) => {
                                self.model.cached_error = None;
                                self.model.cached = Some(resp);
                            }
                            Err(err) => {
                                self.model.cached_error = Some(err.message);
                            }
                        }
                    }
                }

                UiEvent::DeleteCachedResult { name, result } => match result {
                    Ok(del) => {
                        ui.toast("Removed from cache")
                            .description(format!(
                                "{} ({} freed)",
                                del.deleted,
                                crate::format::gb_bytes(del.freed)
                            ))
                            .success();
                        self.refresh_cached_models();
                    }
                    Err(err) => {
                        ui.toast(format!("Failed to delete {name}"))
                            .description(err.message)
                            .danger();
                    }
                },

                UiEvent::HubDirResult { seq, result } => {
                    if seq == self.model.dir_seq {
                        self.model.dir_loading = false;
                        match result {
                            Ok(dir) => {
                                self.model.dir_error = None;
                                if let Some(ref p) = dir.path {
                                    self.model.dir_path_input = p.clone();
                                }
                                self.model.dir_listing = Some(dir);
                            }
                            Err(err) => {
                                self.model.dir_error = Some(err.message);
                            }
                        }
                    }
                }

                UiEvent::PickHubDirResult(res) => {
                    let was_agent = self.integration.picking_dir;
                    self.integration.picking_dir = false;
                    self.model.picking_dir = false;
                    match res {
                        Ok(dir) => {
                            if let Some(chosen) = dir.path.clone() {
                                if was_agent {
                                    self.integration.launch_dir = chosen.clone();
                                    self.last_project_dir = Some(chosen);
                                    self.persist_store();
                                } else {
                                    self.model.dir_path_input = chosen.clone();
                                    if !self.folders.contains(&chosen) {
                                        self.folders.push(chosen);
                                        self.persist_store();
                                    }
                                    self.model.dir_listing = Some(dir);
                                }
                            }
                        }
                        Err(err) => {
                            if was_agent {
                                self.integration.launch_error = Some(err.message);
                            } else {
                                self.model.dir_error = Some(err.message);
                            }
                        }
                    }
                }

                UiEvent::HubLorasResult { seq, result } => {
                    if seq == self.model.lora_seq {
                        self.model.lora_loading = false;
                        match result {
                            Ok(resp) => {
                                self.model.lora_error = None;
                                self.model.loras = Some(resp);
                            }
                            Err(err) => {
                                self.model.lora_error = Some(err.message);
                            }
                        }
                    }
                }

                UiEvent::HubLoraInspectResult { seq, result } => {
                    if seq == self.model.lora_detail_seq {
                        self.model.lora_detail_loading = false;
                        if let Ok(detail) = result {
                            self.model.lora_detail = Some(detail);
                        }
                    }
                }

                UiEvent::DeviceProcessesResult { seq, kind: _, result } => {
                    if seq == self.vram_seq {
                        self.vram_loading = false;
                        match result {
                            Ok(snap) => {
                                if self.vram_base_free.is_none() {
                                    self.vram_base_free = Some(snap.mem_free);
                                }
                                self.vram_error = None;
                                self.vram_apps = Some(snap);
                            }
                            Err(err) => {
                                self.vram_error = Some(err.message);
                            }
                        }
                    }
                }

                UiEvent::DeviceCloseResult { id, result } => match result {
                    Ok(resp) => {
                        match resp.status {
                            DeviceCloseStatus::Closed => {
                                self.vram_row_status.remove(&id);
                            }
                            DeviceCloseStatus::StillRunning => {
                                self.vram_row_status.insert(id, VramRowStatus::StillRunning);
                            }
                            DeviceCloseStatus::NoWindow => {
                                self.vram_row_status.insert(id, VramRowStatus::NoWindow);
                            }
                        }
                        self.vram_apps = Some(resp.snapshot);
                    }
                    Err(err) => {
                        if err.status == 404 {
                            self.vram_row_status.remove(&id);
                            if let Some(kind) = self.vram_modal_kind {
                                self.refresh_vram_apps(kind);
                            }
                        } else {
                            self.vram_row_status
                                .insert(id, VramRowStatus::Error(err.message));
                        }
                    }
                },

                UiEvent::NetworkSettingsResult(res) => {
                    self.settings.network_loading = false;
                    self.settings.network_saving = false;
                    self.settings.loaded_once = true;
                    match res {
                        Ok(net) => {
                            self.settings.network_error = None;
                            self.settings.network = Some(net);
                        }
                        Err(err) => {
                            self.settings.network_error = Some(err.message);
                        }
                    }
                }

                UiEvent::StartupSettingsResult(res) => {
                    self.settings.startup_loading = false;
                    self.settings.startup_saving = false;
                    self.settings.loaded_once = true;
                    match res {
                        Ok(st) => {
                            self.settings.startup_error = None;
                            self.settings.startup = Some(st);
                        }
                        Err(err) => {
                            self.settings.startup_error = Some(err.message);
                        }
                    }
                }

                UiEvent::AgentLaunchResult(res) => {
                    self.integration.launching = false;
                    match res {
                        Ok(resp) => {
                            self.integration.launch_error = None;
                            if resp.launched {
                                if let Some(dir) = resp.dir {
                                    self.integration.launch_dir = dir.clone();
                                    self.last_project_dir = Some(dir);
                                    self.persist_store();
                                }
                                self.integration.launch_dialog_open = false;
                                ui.toast(t(self.lang, "Started in a new PowerShell window."))
                                    .success();
                            }
                        }
                        Err(err) => {
                            self.integration.launch_error = Some(err.message);
                        }
                    }
                }

                UiEvent::ChatDelta {
                    stream_id,
                    response_id,
                    content_delta,
                    reasoning_delta,
                    tool_call_deltas: _,
                    client_ttft_s,
                } => {
                    if stream_id == self.chat.active_stream_id
                        && let Some(msg) = self.chat.messages.last_mut()
                        && msg.role == "assistant"
                    {
                        if response_id.is_some() && msg.id.is_none() {
                            msg.id = response_id;
                        }
                        if client_ttft_s.is_some() && msg.client_ttft.is_none() {
                            msg.client_ttft = client_ttft_s;
                        }
                        msg.thinking.push_str(&reasoning_delta);
                        msg.content.push_str(&content_delta);
                    }
                }

                UiEvent::ChatDone {
                    stream_id,
                    response_id,
                    finish_reason: _,
                    usage,
                    client_ttft_s,
                    elapsed_s,
                } => {
                    if stream_id == self.chat.active_stream_id {
                        self.chat.streaming = false;
                        if let Some(msg) = self.chat.messages.last_mut()
                            && msg.role == "assistant"
                        {
                            if response_id.is_some() && msg.id.is_none() {
                                msg.id = response_id;
                            }
                            if usage.is_some() {
                                msg.usage = usage;
                            }
                            if client_ttft_s.is_some() && msg.client_ttft.is_none() {
                                msg.client_ttft = client_ttft_s;
                            }
                            msg.elapsed = Some(elapsed_s);
                            msg.done = true;
                        }
                        self.sync_active_chat_to_store();
                    }
                }

                UiEvent::ChatCancelled { stream_id } => {
                    if stream_id == self.chat.active_stream_id {
                        self.chat.streaming = false;
                        if let Some(msg) = self.chat.messages.last_mut()
                            && msg.role == "assistant"
                        {
                            msg.stopped = true;
                        }
                        self.sync_active_chat_to_store();
                    }
                }

                UiEvent::ChatError { stream_id, error } => {
                    if stream_id == self.chat.active_stream_id {
                        self.chat.streaming = false;
                        if let Some(msg) = self.chat.messages.last_mut()
                            && msg.role == "assistant"
                        {
                            msg.error = Some(error.message);
                        }
                        self.sync_active_chat_to_store();
                    }
                }
            }
        }
    }

    pub fn sync_active_chat_to_store(&mut self) {
        let Some(active_id) = self.chat.active_chat_id.clone() else {
            return;
        };
        if self.chat.messages.is_empty() {
            return;
        }
        let saved_msgs: Vec<SavedMessage> = self
            .chat
            .messages
            .iter()
            .map(chat_to_saved_message)
            .collect();
        let title = self
            .chat
            .messages
            .iter()
            .find(|m| m.role == "user")
            .map(|m| {
                let compact = m.content.split_whitespace().collect::<Vec<_>>().join(" ");
                if compact.is_empty() {
                    "[Image]".to_owned()
                } else {
                    compact.chars().take(80).collect()
                }
            })
            .unwrap_or_else(|| "Conversation".to_owned());

        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        if let Some(pos) = self.chat.chats.iter().position(|c| c.id == active_id) {
            self.chat.chats[pos].msgs = saved_msgs;
            self.chat.chats[pos].title = title;
            self.chat.chats[pos].at = now_ms;
            let entry = self.chat.chats.remove(pos);
            self.chat.chats.insert(0, entry);
        } else {
            self.chat.chats.insert(
                0,
                SavedChat {
                    id: active_id,
                    at: now_ms,
                    title,
                    msgs: saved_msgs,
                },
            );
        }
        self.persist_store();
    }
}

pub fn saved_to_chat_message(saved: &SavedMessage) -> ChatMessage {
    match saved {
        SavedMessage::User {
            content,
            image_count,
        } => ChatMessage {
            role: "user".to_owned(),
            content: content.clone(),
            image_count: *image_count,
            ..Default::default()
        },
        SavedMessage::Assistant {
            content,
            thinking,
            model,
            id,
            usage,
            elapsed,
            client_ttft,
            error,
            done,
            stopped,
        } => ChatMessage {
            role: "assistant".to_owned(),
            content: content.clone(),
            thinking: thinking.clone(),
            model: model.clone(),
            id: id.clone(),
            usage: usage.clone(),
            elapsed: *elapsed,
            client_ttft: *client_ttft,
            error: error.clone(),
            done: *done,
            stopped: *stopped,
            ..Default::default()
        },
    }
}

pub fn chat_to_saved_message(msg: &ChatMessage) -> SavedMessage {
    if msg.role == "user" {
        SavedMessage::User {
            content: msg.content.clone(),
            image_count: msg.image_count.max(msg.attachments.len() as u32),
        }
    } else {
        SavedMessage::Assistant {
            content: msg.content.clone(),
            thinking: msg.thinking.clone(),
            model: msg.model.clone(),
            id: msg.id.clone(),
            usage: msg.usage.clone(),
            elapsed: msg.elapsed,
            client_ttft: msg.client_ttft,
            error: msg.error.clone(),
            done: msg.done,
            stopped: msg.stopped || (!msg.done && msg.error.is_none()),
        }
    }
}

/// Returns `true` only when `url`'s exact authority host is `localhost`, a loopback IPv4
/// address (`127.0.0.0/8`), or a loopback IPv6 address (`[::1]`).
pub fn is_loopback_url(url: &str) -> bool {
    let trimmed = url.trim();
    let after_scheme = trimmed
        .split_once("://")
        .map_or(trimmed, |(_, rest)| rest);
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    let host_port = authority
        .rsplit_once('@')
        .map_or(authority, |(_, hp)| hp);
    if host_port.is_empty() {
        return false;
    }
    if let Some(rest) = host_port.strip_prefix('[') {
        let Some((ipv6_str, after)) = rest.split_once(']') else {
            return false;
        };
        if !after.is_empty() && !after.starts_with(':') {
            return false;
        }
        return ipv6_str
            .parse::<std::net::Ipv6Addr>()
            .is_ok_and(|ip| ip.is_loopback());
    }
    let host = match host_port.split_once(':') {
        Some((h, port)) => {
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
            h
        }
        None => host_port,
    };
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<std::net::Ipv4Addr>()
        .is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_exact_loopback_hosts() {
        assert!(is_loopback_url("http://127.0.0.1:8080"));
        assert!(is_loopback_url("http://127.0.1.5:9000/v1"));
        assert!(is_loopback_url("http://localhost:8080"));
        assert!(is_loopback_url("https://LOCALHOST"));
        assert!(is_loopback_url("http://[::1]:8080"));
        assert!(is_loopback_url("http://[::1]"));
        assert!(!is_loopback_url("http://localhost.evil.com:8080"));
        assert!(!is_loopback_url("http://127.evil.com:8080"));
        assert!(!is_loopback_url("http://192.168.1.5:8080"));
        assert!(!is_loopback_url("http://[::1].evil.com:8080"));
        assert!(!is_loopback_url(""));
    }
}
