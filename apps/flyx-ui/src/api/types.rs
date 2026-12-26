// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Complete serde wire types for every `flyx-server` JSON and SSE payload.
//!
//! All optional and forward-evolving fields carry `#[serde(default)]` so partial
//! snapshots (unloaded models, idle state, startup device probe fallback) always
//! deserialize cleanly.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

// ============================================================================
// 1. Common Error Envelopes, Health & Discovery
// ============================================================================

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ApiErrorEnvelope {
    #[serde(default, rename = "type")]
    pub envelope_type: Option<String>,
    #[serde(default)]
    pub error: ApiErrorBody,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ApiErrorBody {
    #[serde(default)]
    pub message: String,
    #[serde(default, rename = "type")]
    pub error_type: Option<String>,
    #[serde(default)]
    pub param: Option<Value>,
    #[serde(default)]
    pub code: Option<Value>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ServerDiscovery {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub endpoints: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HealthResponse {
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub queued: u32,
    #[serde(default)]
    pub loaded: bool,
    #[serde(default)]
    pub load: LoadStateKind,
    #[serde(default)]
    pub error: Option<String>,
}

// ============================================================================
// 2. Telemetry Snapshot — GET /v1/telemetry?recent=N&pcie=0|1
// ============================================================================

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct TelemetrySnapshot {
    #[serde(default)]
    pub schema_version: u32,
    #[serde(default)]
    pub sampled_at: f64,
    #[serde(default)]
    pub server: ServerInfo,
    #[serde(default)]
    pub health: HealthInfo,
    #[serde(default)]
    pub model: TelemetryModelInfo,
    #[serde(default)]
    pub plan: Option<PlanInfo>,
    #[serde(default)]
    pub sampling_defaults: Option<SamplingDefaultsInfo>,
    #[serde(default)]
    pub state: EngineStateInfo,
    #[serde(default)]
    pub rates: RatesInfo,
    #[serde(default)]
    pub memory: MemoryInfo,
    #[serde(default)]
    pub device: Option<DeviceStats>,
    #[serde(default)]
    pub process: ProcessInfo,
    #[serde(default)]
    pub system: SystemInfo,
    #[serde(default)]
    pub totals: TotalsInfo,
    #[serde(default)]
    pub recent: Vec<RecentRequest>,
    #[serde(default)]
    pub load: LoadStatus,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ServerInfo {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub pid: u32,
    #[serde(default)]
    pub started_at: f64,
    #[serde(default)]
    pub uptime_s: f64,
    #[serde(default)]
    pub api_key_required: bool,
    #[serde(default)]
    pub agent_launch: Vec<String>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub cors: Option<CorsInfo>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct CorsInfo {
    #[serde(default)]
    pub loopback: bool,
    #[serde(default)]
    pub any: bool,
    #[serde(default)]
    pub origins: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HealthInfo {
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct TelemetryModelInfo {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub loaded: bool,
    #[serde(default)]
    pub context: Option<u32>,
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub drafter: Option<String>,
    #[serde(default)]
    pub draft_weights: Option<String>,
    #[serde(default)]
    pub max_width: Option<u32>,
    #[serde(default)]
    pub workload: Option<String>,
    #[serde(default)]
    pub first_output_weight: Option<f64>,
    #[serde(default)]
    pub chat_format: Option<String>,
    #[serde(default)]
    pub vision: bool,
    #[serde(default)]
    pub vision_device: Option<String>,
    #[serde(default)]
    pub vision_quant: Option<String>,
    #[serde(default)]
    pub vision_max_tokens: Option<u32>,
    #[serde(default)]
    pub max_sessions: Option<u32>,
    #[serde(default)]
    pub full_context_sessions: Option<u32>,
    #[serde(default)]
    pub memory: Option<String>,
    #[serde(default)]
    pub load_s: Option<f64>,
    #[serde(default)]
    pub loaded_at: Option<f64>,
    #[serde(default)]
    pub degraded: Vec<DegradedAdjustment>,
    #[serde(default)]
    pub context_limit: Option<ContextLimitInfo>,
}

impl TelemetryModelInfo {
    pub fn active_drafter(&self) -> Option<&str> {
        self.drafter
            .as_deref()
            .filter(|s| !s.is_empty() && *s != "none")
    }
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct DegradedAdjustment {
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub to: String,
    #[serde(default)]
    pub detail: String,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ContextLimitInfo {
    #[serde(default)]
    pub by: String,
    #[serde(default)]
    pub wanted: u32,
    #[serde(default)]
    pub short: bool,
    #[serde(default)]
    pub left: u64,
    #[serde(default)]
    pub need_more: Option<u64>,
    #[serde(default)]
    pub gpu_tokens: u32,
    #[serde(default)]
    pub others: Option<u64>,
    #[serde(default)]
    pub closable: bool,
    #[serde(default)]
    pub runtime: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct PlanInfo {
    #[serde(default)]
    pub dynamic: bool,
    #[serde(default)]
    pub off: String,
    #[serde(default)]
    pub epoch: u64,
    #[serde(default)]
    pub changes: Vec<Value>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct SamplingDefaultsInfo {
    #[serde(default)]
    pub thinking_profile: String,
    #[serde(default)]
    pub profile_model: Option<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub thinking: ResolvedSamplingInfo,
    #[serde(default)]
    pub non_thinking: ResolvedSamplingInfo,
    #[serde(default)]
    pub thinking_coding: ResolvedSamplingInfo,
    #[serde(default)]
    pub thinking_vision: Option<ResolvedSamplingInfo>,
    #[serde(default)]
    pub non_thinking_vision: Option<ResolvedSamplingInfo>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ResolvedSamplingInfo {
    #[serde(default)]
    pub temperature: SamplingField<f64>,
    #[serde(default)]
    pub top_k: SamplingField<i32>,
    #[serde(default)]
    pub top_p: SamplingField<f64>,
    #[serde(default)]
    pub presence_penalty: SamplingField<f64>,
    #[serde(default)]
    pub frequency_penalty: SamplingField<f64>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct SamplingField<T> {
    #[serde(default)]
    pub value: T,
    #[serde(default)]
    pub origin: String,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EnginePhase {
    #[default]
    Unloaded,
    Loading,
    Idle,
    Prefill,
    Decode,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct EngineStateInfo {
    #[serde(default)]
    pub phase: EnginePhase,
    #[serde(default)]
    pub queued: u32,
    #[serde(default)]
    pub running: u32,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub session: Option<i32>,
    #[serde(default)]
    pub prompt_tokens: Option<u32>,
    #[serde(default)]
    pub reused_tokens: Option<u32>,
    #[serde(default)]
    pub prefilled: Option<u32>,
    #[serde(default)]
    pub generated: Option<u32>,
    #[serde(default)]
    pub tokens_per_round: Option<f64>,
    #[serde(default)]
    pub rounds: Option<u32>,
    #[serde(default)]
    pub drafted: Option<u32>,
    #[serde(default)]
    pub accepted: Option<u32>,
    #[serde(default)]
    pub decode_tok_s: Option<f64>,
    #[serde(default)]
    pub prefill_tok_s: Option<f64>,
    #[serde(default)]
    pub max_new_tokens: Option<u32>,
    #[serde(default)]
    pub elapsed_s: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct RatesInfo {
    #[serde(default)]
    pub decode_tok_s: f64,
    #[serde(default)]
    pub tokens_per_round: Option<f64>,
    #[serde(default)]
    pub acceptance: Option<f64>,
    #[serde(default)]
    pub output_per_second: Vec<u32>,
    #[serde(default)]
    pub prefill_per_second: Vec<u32>,
    #[serde(default)]
    pub rounds_per_second: Vec<u32>,
    #[serde(default)]
    pub drafted_per_second: Vec<u32>,
    #[serde(default)]
    pub accepted_per_second: Vec<u32>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct MemoryInfo {
    #[serde(default)]
    pub ledger_used: u64,
    #[serde(default)]
    pub ledger_budget: Option<u64>,
    #[serde(default)]
    pub device_reserve: Option<u64>,
    #[serde(default)]
    pub runtime: Option<u64>,
    #[serde(default)]
    pub host_mapped: u64,
    #[serde(default)]
    pub sessions: Vec<SessionSlotInfo>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct SessionSlotInfo {
    #[serde(default)]
    pub id: i32,
    #[serde(default)]
    pub tokens: u32,
    #[serde(default)]
    pub capacity: u32,
    #[serde(default)]
    pub device_bytes: u64,
    #[serde(default)]
    pub host_bytes: u64,
    #[serde(default)]
    pub session_key: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct DeviceStats {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub util: Option<f64>,
    #[serde(default)]
    pub mem_util: Option<f64>,
    #[serde(default)]
    pub mem_used: Option<u64>,
    #[serde(default)]
    pub mem_total: Option<u64>,
    #[serde(default)]
    pub temp_c: Option<f64>,
    #[serde(default)]
    pub power_w: Option<f64>,
    #[serde(default)]
    pub power_limit_w: Option<f64>,
    #[serde(default)]
    pub sm_clock_mhz: Option<i32>,
    #[serde(default)]
    pub pcie_gen: Option<i32>,
    #[serde(default)]
    pub pcie_width: Option<i32>,
    #[serde(default)]
    pub fan: Option<i32>,
    #[serde(default)]
    pub mem_clock_mhz: Option<i32>,
    #[serde(default)]
    pub clock_limits: Option<String>,
    #[serde(default)]
    pub process_host: Option<u64>,
    #[serde(default)]
    pub pcie_to_gpu_bytes_s: Option<f64>,
    #[serde(default)]
    pub pcie_from_gpu_bytes_s: Option<f64>,
    #[serde(default)]
    pub bus_bill: Option<BusBillInfo>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct BusBillInfo {
    #[serde(default)]
    pub rounds: u64,
    #[serde(default)]
    pub committed_tokens: u64,
    #[serde(default)]
    pub sampled_rounds: u64,
    #[serde(default)]
    pub decode: BusInterval,
    #[serde(default)]
    pub reference_rounds: u64,
    #[serde(default)]
    pub reference: BusInterval,
    #[serde(default)]
    pub per_sampled_round: BTreeMap<String, BusClassSample>,
    #[serde(default)]
    pub estimated_bytes_per_round: BTreeMap<String, BusEstimate>,
    #[serde(default)]
    pub hosted_scan_payload_bytes: u64,
    #[serde(default)]
    pub exact_scan_payload_bytes: u64,
    #[serde(default)]
    pub copy_transitions: BusInterval,
    #[serde(default)]
    pub copy_transitions_per_round: BusInterval,
    #[serde(default)]
    pub reference_transitions: BusInterval,
    #[serde(default)]
    pub maintenance: BusInterval,
    #[serde(default)]
    pub maintenance_per_round: BusInterval,
    #[serde(default)]
    pub overlapping_requests: bool,
    #[serde(default)]
    pub hosted_copy_count: u64,
    #[serde(default)]
    pub max_scanned_prefix: u64,
    #[serde(default)]
    pub cpu_ms_per_token: Option<f64>,
    #[serde(default)]
    pub owner_paths: Vec<String>,
    #[serde(default)]
    pub hybrid: bool,
    #[serde(default)]
    pub epoch: u64,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct BusInterval {
    #[serde(default)]
    pub rx_bytes: Option<f64>,
    #[serde(default)]
    pub tx_bytes: Option<f64>,
    #[serde(default)]
    pub seconds: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct BusClassSample {
    #[serde(default)]
    pub rx_bytes: Option<f64>,
    #[serde(default)]
    pub tx_bytes: Option<f64>,
    #[serde(default)]
    pub seconds: Option<f64>,
    #[serde(default)]
    pub observed_visits: u64,
    #[serde(default)]
    pub represented_visits: u64,
    #[serde(default)]
    pub observed: BusInterval,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct BusEstimate {
    #[serde(default)]
    pub rx_bytes: Option<f64>,
    #[serde(default)]
    pub tx_bytes: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ProcessInfo {
    #[serde(default)]
    pub cpu_s: f64,
    #[serde(default)]
    pub rss: u64,
    #[serde(default)]
    pub ram: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct SystemInfo {
    #[serde(default)]
    pub ram_total: u64,
    #[serde(default)]
    pub ram_available: u64,
    #[serde(default)]
    pub cpus: u32,
    #[serde(default)]
    pub cpu_s: f64,
    #[serde(default)]
    pub disk_read_bytes: Option<u64>,
    #[serde(default)]
    pub disk_written_bytes: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct TotalsInfo {
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub errors: u64,
    #[serde(default)]
    pub cancelled: u64,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub reused_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub tool_calls: u64,
    #[serde(default)]
    pub grammar_fixes: u64,
    #[serde(default)]
    pub images: Option<ImageTotals>,
    #[serde(default)]
    pub session_keys: Option<SessionKeyTotals>,
    #[serde(default)]
    pub documents: Option<DocumentTotals>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ImageTotals {
    #[serde(default)]
    pub count: u64,
    #[serde(default)]
    pub capped: u64,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct SessionKeyTotals {
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub own: u64,
    #[serde(default)]
    pub adopted: u64,
    #[serde(default)]
    pub other: u64,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct DocumentTotals {
    #[serde(default)]
    pub read: u64,
    #[serde(default)]
    pub cache_hits: u64,
    #[serde(default)]
    pub cached: u64,
    #[serde(default)]
    pub cached_bytes: u64,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
pub struct ImageRows {
    #[serde(default)]
    pub count: u32,
    #[serde(default)]
    pub capped: u32,
    #[serde(default)]
    pub tokens: u32,
    #[serde(default)]
    pub tokens_uncapped: u32,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct RecentRequest {
    #[serde(default)]
    pub finished_at: f64,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub session: i32,
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub reused_tokens: u32,
    #[serde(default)]
    pub output_tokens: u32,
    #[serde(default)]
    pub queue_ms: f64,
    #[serde(default)]
    pub grammar_ms: f64,
    #[serde(default)]
    pub grammar_cached: bool,
    #[serde(default)]
    pub ttft_ms: Option<f64>,
    #[serde(default)]
    pub prefill_ms: f64,
    #[serde(default)]
    pub decode_ms: f64,
    #[serde(default)]
    pub decode_tok_s: f64,
    #[serde(default)]
    pub tokens_per_round: f64,
    #[serde(default)]
    pub drafted: u32,
    #[serde(default)]
    pub accepted_drafts: u32,
    #[serde(default)]
    pub tool_calls: u32,
    #[serde(default)]
    pub grammar_fixes: u32,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub images: Option<ImageRows>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub cancel_reason: Option<String>,
    #[serde(default)]
    pub session_key: Option<String>,
    #[serde(default)]
    pub session_slot: Option<String>,
    #[serde(default)]
    pub plan: Option<RecentPlanInfo>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct RecentPlanInfo {
    #[serde(default)]
    pub epoch: u64,
    #[serde(default)]
    pub experts: Option<Value>,
    #[serde(default)]
    pub device_positions: Option<i32>,
    #[serde(default)]
    pub prefill_rows: Option<i32>,
    #[serde(default)]
    pub copies_host: Option<i32>,
    #[serde(default)]
    pub note: Option<String>,
}

// ============================================================================
// 3. Model Load / Fetch / Unload / Reload — /v1/load, /v1/unload
// ============================================================================

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LoadStateKind {
    #[default]
    None,
    Fetching,
    Loading,
    Ready,
    Failed,
}

impl LoadStateKind {
    pub fn is_busy(self) -> bool {
        matches!(self, Self::Fetching | Self::Loading)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CtxSetting {
    Max,
    Tokens(u32),
}

impl Serialize for CtxSetting {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Max => s.serialize_str("max"),
            Self::Tokens(n) => s.serialize_u32(*n),
        }
    }
}

impl<'de> Deserialize<'de> for CtxSetting {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = CtxSetting;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("\"max\" or integer token count")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.eq_ignore_ascii_case("max") {
                    Ok(CtxSetting::Max)
                } else {
                    Err(E::custom("expected \"max\""))
                }
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .map(CtxSetting::Tokens)
                    .map_err(|_| E::custom("ctx overflow"))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .map(CtxSetting::Tokens)
                    .map_err(|_| E::custom("negative ctx"))
            }
        }
        d.deserialize_any(V)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AutoOrF64 {
    Auto,
    Value(f64),
}

impl Serialize for AutoOrF64 {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => s.serialize_str("auto"),
            Self::Value(v) => s.serialize_f64(*v),
        }
    }
}

impl<'de> Deserialize<'de> for AutoOrF64 {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = AutoOrF64;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("\"auto\" or numeric GB")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.eq_ignore_ascii_case("auto") {
                    Ok(AutoOrF64::Auto)
                } else {
                    Err(E::custom("expected \"auto\""))
                }
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(AutoOrF64::Value(v))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(AutoOrF64::Value(v as f64))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(AutoOrF64::Value(v as f64))
            }
        }
        d.deserialize_any(V)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoOrU32 {
    Auto,
    Value(u32),
}

impl Serialize for AutoOrU32 {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => s.serialize_str("auto"),
            Self::Value(v) => s.serialize_u32(*v),
        }
    }
}

impl<'de> Deserialize<'de> for AutoOrU32 {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = AutoOrU32;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("\"auto\" or integer token count")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.eq_ignore_ascii_case("auto") {
                    Ok(AutoOrU32::Auto)
                } else {
                    Err(E::custom("expected \"auto\""))
                }
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .map(AutoOrU32::Value)
                    .map_err(|_| E::custom("kv_gpu overflow"))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .map(AutoOrU32::Value)
                    .map_err(|_| E::custom("negative kv_gpu"))
            }
        }
        d.deserialize_any(V)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LoadWant {
    #[serde(default)]
    pub model: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub drafters: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx: Option<CtxSetting>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefer: Option<String>,
    /// `--auto`'s level for this load, `default` or `aggressive`; absent or null keeps the server's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto: Option<String>,
    /// `--workload` for this load: `auto`, `chat`, `agent` or `batch`; absent or null keeps the server's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workload: Option<String>,
    /// `--first-output-weight` for this load; `auto`: none, the workload's own; absent or null keeps the server's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_output_weight: Option<AutoOrF64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_ram: Option<AutoOrF64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_gpu: Option<AutoOrU32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_reserve: Option<AutoOrF64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_reserve: Option<AutoOrF64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_trees: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lookup: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_head: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_weights: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shards: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_device: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_quant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct LoadStatus {
    #[serde(default)]
    pub state: LoadStateKind,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub notes: Vec<String>,
    #[serde(default)]
    pub fallback: Option<String>,
    #[serde(default)]
    pub degraded: Vec<DegradedAdjustment>,
    #[serde(default)]
    pub drafters: Vec<ActiveDrafterSource>,
    #[serde(default)]
    pub suggested: Vec<KnownDrafter>,
    #[serde(default)]
    pub vision_projector: Option<VisionProjectorSource>,
    #[serde(default)]
    pub elapsed_s: Option<f64>,
    #[serde(default)]
    pub progress: Option<FetchProgress>,
    #[serde(default)]
    pub loaded: Option<LoadWant>,
    #[serde(default)]
    pub loaded_file: Option<String>,
    #[serde(default)]
    pub remembered: Option<LoadWant>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ActiveDrafterSource {
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub from: String,
    #[serde(default)]
    pub size: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct VisionProjectorSource {
    #[serde(default)]
    pub from: String,
    #[serde(default)]
    pub size: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct FetchProgress {
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub done: u64,
    #[serde(default)]
    pub total: u64,
    #[serde(default)]
    pub bytes_per_s: f64,
    #[serde(default)]
    pub checking: bool,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct KnownDrafter {
    #[serde(default)]
    pub repo: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub base: String,
    #[serde(default)]
    pub exact: bool,
    #[serde(default)]
    pub relation: Option<String>,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub tok_s: Option<f64>,
}

// ============================================================================
// 4. Hub Config, Search, Repo Files, Cache, Dir Browser, LoRA, Drafter Probe
// ============================================================================

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubConfig {
    #[serde(default)]
    pub endpoint: String,
    #[serde(default)]
    pub default_endpoint: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub offline: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SetHubConfigRequest {
    pub endpoint: String,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FileFitKind {
    Gpu,
    Host,
    TooBig,
    #[default]
    Unknown,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct FileFit {
    #[serde(default)]
    pub kind: FileFitKind,
    #[serde(default)]
    pub gpu_bytes: u64,
    #[serde(default)]
    pub host_bytes: u64,
    #[serde(default)]
    pub disk_bytes: u64,
    #[serde(default)]
    pub gpu_room: u64,
    #[serde(default)]
    pub host_room: u64,
    #[serde(default)]
    pub pinned_room: Option<u64>,
    #[serde(default)]
    pub past_pinned: bool,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubSearchResponse {
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub family: bool,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub arch: Option<String>,
    #[serde(default)]
    pub endpoint: String,
    #[serde(default)]
    pub next_cursor: Option<String>,
    #[serde(default)]
    pub models: Vec<HubSearchItem>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubSearchItem {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default)]
    pub updated: Option<String>,
    #[serde(default)]
    pub created: Option<String>,
    #[serde(default)]
    pub pipeline: Option<String>,
    #[serde(default)]
    pub gated: bool,
    #[serde(default)]
    pub cached: bool,
    #[serde(default)]
    pub architecture: Option<String>,
    #[serde(default)]
    pub runs: Option<bool>,
    #[serde(default)]
    pub drafter: bool,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubRepoFiles {
    #[serde(default)]
    pub repo: String,
    #[serde(default)]
    pub revision: String,
    #[serde(default)]
    pub commit: String,
    #[serde(default)]
    pub from_cache: bool,
    #[serde(default)]
    pub base_models: Vec<String>,
    #[serde(default)]
    pub ggufs: Vec<HubGgufFile>,
    #[serde(default)]
    pub flyx: Vec<HubFlyxTier>,
    #[serde(default)]
    pub mtp: Option<HubDefaultCompanion>,
    #[serde(default)]
    pub mmproj: Option<HubDefaultCompanion>,
    #[serde(default)]
    pub companions: Vec<HubCompanionFile>,
    #[serde(default)]
    pub drafter: Option<HubStandaloneDrafter>,
    #[serde(default)]
    pub drafter_repo: bool,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub known_drafters: Vec<KnownDrafter>,
    #[serde(default)]
    pub info: Option<HubRepoInfo>,
    #[serde(default)]
    pub runs: Option<bool>,
    #[serde(default)]
    pub build_architectures: Vec<String>,
    #[serde(default)]
    pub endpoint: String,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubGgufFile {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub quant: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub split: bool,
    #[serde(default)]
    pub parts: u32,
    #[serde(default)]
    pub complete: bool,
    #[serde(default)]
    pub cached: bool,
    #[serde(default)]
    pub disk: Option<String>,
    #[serde(default)]
    pub table_size: Option<u64>,
    #[serde(default)]
    pub fit: Option<FileFit>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubFlyxTier {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub cached: bool,
    #[serde(default)]
    pub disk: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubDefaultCompanion {
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub cached: bool,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubCompanionFile {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub drafter_kind: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub cached: bool,
    #[serde(default)]
    pub default: bool,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubStandaloneDrafter {
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub kind: String,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubRepoInfo {
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default)]
    pub updated: Option<String>,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default)]
    pub pipeline: Option<String>,
    #[serde(default)]
    pub gated: bool,
    #[serde(default)]
    pub architecture: Option<String>,
    #[serde(default)]
    pub context: Option<u64>,
    #[serde(default)]
    pub parameters: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubDrafterProbe {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub kind: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubCachedResponse {
    #[serde(default)]
    pub cache: String,
    #[serde(default)]
    pub cache_from: String,
    #[serde(default)]
    pub dirs: Vec<String>,
    #[serde(default)]
    pub win_paths: bool,
    #[serde(default)]
    pub models: Vec<LocalModelEntry>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct LocalModelEntry {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub root: Option<String>,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub modified: f64,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub current: bool,
    #[serde(default)]
    pub mtp: Option<String>,
    #[serde(default)]
    pub mmproj: Option<String>,
    #[serde(default)]
    pub dflash2: Option<String>,
    #[serde(default)]
    pub drafter_kind: Option<String>,
    #[serde(default)]
    pub drafter_mode: Option<String>,
    #[serde(default)]
    pub parts: Option<u32>,
    #[serde(default)]
    pub table_size: Option<u64>,
    #[serde(default)]
    pub fit: Option<FileFit>,
    #[serde(default)]
    pub vision: Option<bool>,
    #[serde(default)]
    pub known_drafters: Vec<KnownDrafter>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct DeleteCachedResponse {
    #[serde(default)]
    pub deleted: String,
    #[serde(default)]
    pub freed: u64,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubDirResponse {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub dirs: Vec<DirEntry>,
    #[serde(default)]
    pub models: Vec<LocalModelEntry>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct DirEntry {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub path: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct PickDirRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubLorasResponse {
    #[serde(default)]
    pub base: Option<String>,
    #[serde(default)]
    pub from: Option<String>,
    #[serde(default)]
    pub models: Vec<HubLoraRepoItem>,
    #[serde(default)]
    pub next_cursor: Option<String>,
    #[serde(default)]
    pub endpoint: String,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubLoraRepoItem {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default)]
    pub updated: Option<String>,
    #[serde(default)]
    pub gated: bool,
    #[serde(default)]
    pub cached: bool,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubLoraInspectResponse {
    #[serde(default)]
    pub repo: String,
    #[serde(default)]
    pub revision: String,
    #[serde(default)]
    pub adapters: Vec<HubLoraAdapter>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct HubLoraAdapter {
    #[serde(default)]
    pub folder: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub rank: Option<u32>,
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub base: Option<String>,
    #[serde(default)]
    pub targets: Vec<String>,
    #[serde(default)]
    pub linears: Vec<String>,
    #[serde(default)]
    pub layers: u32,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub why: Option<String>,
}

// ============================================================================
// 5. Request Log — GET /v1/requests?limit=N
// ============================================================================

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct RequestLogResponse {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub requests: Vec<RequestLogEntry>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct RequestLogEntry {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub api: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub started_at: f64,
    #[serde(default)]
    pub finished_at: f64,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub request: Value,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub cancel_reason: Option<String>,
    #[serde(default)]
    pub usage: RequestLogUsage,
    #[serde(default)]
    pub ttft_ms: Option<f64>,
    #[serde(default)]
    pub timing: Option<RequestTiming>,
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub tool_calls: Vec<LoggedToolCall>,
    #[serde(default)]
    pub client_hints: Option<ClientHints>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct RequestLogUsage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub cached_tokens: u32,
    #[serde(default)]
    pub output_tokens: u32,
    #[serde(default)]
    pub images: Option<ImageRows>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct RequestTiming {
    #[serde(default)]
    pub queue_ms: f64,
    #[serde(default)]
    pub prefill_ms: f64,
    #[serde(default)]
    pub decode_ms: f64,
    #[serde(default)]
    pub grammar_ms: f64,
    #[serde(default)]
    pub grammar_cached: bool,
    #[serde(default)]
    pub decode_tok_s: Option<f64>,
    #[serde(default)]
    pub tokens_per_round: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct LoggedToolCall {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ClientHints {
    #[serde(default)]
    pub request_class: Option<String>,
    #[serde(default)]
    pub compaction: Option<String>,
    #[serde(default)]
    pub context_compacted: Option<String>,
}

// ============================================================================
// 6. System Logs — GET /v1/logs?after=SEQ&limit=N
// ============================================================================

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct SystemLogsResponse {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub lines: Vec<SystemLogLine>,
    #[serde(default)]
    pub next: u64,
    #[serde(default)]
    pub missed: u64,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct SystemLogLine {
    #[serde(default)]
    pub seq: u64,
    #[serde(default)]
    pub t: f64,
    #[serde(default)]
    pub text: String,
}

// ============================================================================
// 7. GPU / RAM Processes — GET /v1/device/processes, POST /v1/device/close
// ============================================================================

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DeviceMemKind {
    #[default]
    Vram,
    Ram,
}

impl DeviceMemKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vram => "vram",
            Self::Ram => "ram",
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct DeviceProcessesSnapshot {
    #[serde(default)]
    pub kind: DeviceMemKind,
    #[serde(default)]
    pub supported: bool,
    #[serde(default)]
    pub can_close: bool,
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default)]
    pub mem_total: u64,
    #[serde(default)]
    pub mem_used: u64,
    #[serde(default)]
    pub mem_free: u64,
    #[serde(default)]
    pub own_bytes: u64,
    #[serde(default)]
    pub others_bytes: u64,
    #[serde(default)]
    pub system_bytes: u64,
    #[serde(default)]
    pub idle_igpu: Option<String>,
    #[serde(default)]
    pub apps: Vec<DeviceProcessApp>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct DeviceProcessApp {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub process: String,
    #[serde(default)]
    pub bytes: u64,
    #[serde(default)]
    pub local_bytes: u64,
    #[serde(default)]
    pub processes: u32,
    #[serde(default)]
    pub closable: bool,
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CloseDeviceAppRequest {
    pub id: String,
    pub force: bool,
    pub kind: DeviceMemKind,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DeviceCloseStatus {
    #[default]
    Closed,
    NoWindow,
    StillRunning,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct CloseDeviceAppResponse {
    #[serde(default)]
    pub status: DeviceCloseStatus,
    #[serde(default)]
    pub windows_signaled: i32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub snapshot: DeviceProcessesSnapshot,
}

// ============================================================================
// 8. Network & Startup Settings
// ============================================================================

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct NetworkSettings {
    #[serde(default)]
    pub lan_access: bool,
    #[serde(default)]
    pub listen_host: String,
    #[serde(default)]
    pub port: u16,
    #[serde(default)]
    pub host_from_cli: bool,
    #[serde(default)]
    pub serving_lan: bool,
    #[serde(default)]
    pub restart_required: bool,
    #[serde(default)]
    pub remote_manage: bool,
    #[serde(default)]
    pub remote_manage_effective: bool,
    #[serde(default)]
    pub no_auth_from_cli: bool,
    #[serde(default)]
    pub api_key_set: bool,
    #[serde(default)]
    pub api_urls: Vec<String>,
    #[serde(default)]
    pub settings_error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct UpdateNetworkSettingsRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lan_access: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote_manage: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct StartupSettings {
    #[serde(default)]
    pub load_last: bool,
}

// ============================================================================
// 9. Coding Agent Launch — POST /v1/agents/launch
// ============================================================================

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LaunchAgent {
    Claude,
    Codex,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum ClaudePermissionMode {
    #[serde(rename = "default")]
    Default,
    #[serde(rename = "acceptEdits")]
    AcceptEdits,
    #[serde(rename = "auto")]
    Auto,
    #[default]
    #[serde(rename = "bypassPermissions")]
    BypassPermissions,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentLaunchRequest {
    pub agent: LaunchAgent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub permission_mode: Option<ClaudePermissionMode>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
pub struct AgentLaunchResponse {
    #[serde(default)]
    pub launched: bool,
    #[serde(default)]
    pub dir: Option<String>,
}

// ============================================================================
// 10. OpenAI Chat Completions (Request, UI Chat Types & Streaming SSE)
// ============================================================================

/// In-memory chat image attachment (kept out of `ui.json` persistence).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatAttachment {
    pub name: String,
    pub mime: String,
    pub data_url: String,
    pub byte_len: usize,
}

/// In-memory chat message used by `ChatPageState` and converted to `ChatWireMessage`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub thinking: String,
    pub attachments: Vec<ChatAttachment>,
    pub image_count: u32,
    pub model: Option<String>,
    pub id: Option<String>,
    pub usage: Option<ChatUsage>,
    pub elapsed: Option<f64>,
    pub client_ttft: Option<f64>,
    pub error: Option<String>,
    pub done: bool,
    pub stopped: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatWireMessage>,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<BTreeMap<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamOptions {
    pub include_usage: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatWireMessage {
    pub role: String,
    pub content: ChatMessageContent,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum ChatMessageContent {
    Text(String),
    Parts(Vec<ChatContentPart>),
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrlPart },
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageUrlPart {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ChatSseFrame {
    Chunk(ChatCompletionChunk),
    Error(ApiErrorBody),
    Done,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ChatCompletionChunk {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub object: String,
    #[serde(default)]
    pub created: i64,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub choices: Vec<ChatChunkChoice>,
    #[serde(default)]
    pub usage: Option<ChatUsage>,
    #[serde(default)]
    pub timings: Option<ChatCompletionTimings>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ChatChunkChoice {
    #[serde(default)]
    pub index: u32,
    #[serde(default)]
    pub delta: ChatDelta,
    #[serde(default)]
    pub logprobs: Option<Value>,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ChatDelta {
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCallDelta>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ToolCallDelta {
    #[serde(default)]
    pub index: u32,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default, rename = "type")]
    pub call_type: Option<String>,
    #[serde(default)]
    pub function: Option<ToolCallFunctionDelta>,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ToolCallFunctionDelta {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
pub struct ChatUsage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
    #[serde(default)]
    pub total_tokens: u32,
    #[serde(default)]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default)]
    pub images: Option<ImageRows>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
pub struct PromptTokensDetails {
    #[serde(default)]
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ChatCompletionTimings {
    #[serde(default)]
    pub prompt_ms: Option<f64>,
    #[serde(default)]
    pub predicted_ms: Option<f64>,
    #[serde(default)]
    pub predicted_per_second: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserializes_polymorphic_load_want_and_minimal_telemetry() {
        let want_json = r#"{
            "model": "org/qwen:Q4_K_M",
            "ctx": "max",
            "auto": "aggressive",
            "kv_ram": "auto",
            "kv_gpu": 32768,
            "vram_reserve": 1.5,
            "workload": null,
            "first_output_weight": "auto",
            "speculative": true
        }"#;
        let want: LoadWant = serde_json::from_str(want_json).unwrap();
        assert_eq!(want.ctx, Some(CtxSetting::Max));
        assert_eq!(want.auto.as_deref(), Some("aggressive"));
        assert_eq!(want.kv_ram, Some(AutoOrF64::Auto));
        assert_eq!(want.kv_gpu, Some(AutoOrU32::Value(32768)));
        assert_eq!(want.vram_reserve, Some(AutoOrF64::Value(1.5)));
        assert_eq!(want.workload, None);
        assert_eq!(want.first_output_weight, Some(AutoOrF64::Auto));

        let re_ser = serde_json::to_string(&want).unwrap();
        let re_de: LoadWant = serde_json::from_str(&re_ser).unwrap();
        assert_eq!(re_de, want);

        let given: LoadWant = serde_json::from_str(
            r#"{"model": "m", "workload": "chat", "first_output_weight": 2.5}"#,
        )
        .unwrap();
        assert_eq!(given.workload.as_deref(), Some("chat"));
        assert_eq!(given.first_output_weight, Some(AutoOrF64::Value(2.5)));

        let model: TelemetryModelInfo = serde_json::from_str(
            r#"{"id": "m", "loaded": true, "workload": "auto", "first_output_weight": 10.0}"#,
        )
        .unwrap();
        assert_eq!(model.workload.as_deref(), Some("auto"));
        assert_eq!(model.first_output_weight, Some(10.0));

        let snap_json = r#"{
            "schema_version": 1,
            "sampled_at": 1700000000.5,
            "server": {"name": "flyx-server", "version": "0.4.3", "pid": 42, "started_at": 1700000000.0, "uptime_s": 0.5, "api_key_required": false},
            "health": {"status": "ok"},
            "model": {"id": null, "loaded": false, "context": null},
            "state": {"phase": "unloaded", "queued": 0, "running": 0},
            "rates": {"decode_tok_s": 0.0},
            "memory": {"ledger_used": 0, "host_mapped": 0},
            "process": {"cpu_s": 0.1, "rss": 1000},
            "system": {"ram_total": 32000000000, "ram_available": 16000000000, "cpus": 16, "cpu_s": 10.0},
            "totals": {"requests": 0},
            "load": {"state": "none"}
        }"#;
        let snap: TelemetrySnapshot = serde_json::from_str(snap_json).unwrap();
        assert_eq!(snap.schema_version, 1);
        assert_eq!(snap.state.phase, EnginePhase::Unloaded);
        assert_eq!(snap.load.state, LoadStateKind::None);
    }

    #[test]
    fn minimal_load_want_omits_unset_fields_without_nulls() {
        let minimal = LoadWant {
            model: "org/qwen:Q4_K_M".into(),
            ..Default::default()
        };
        let serialized = serde_json::to_string(&minimal).unwrap();
        assert_eq!(serialized, r#"{"model":"org/qwen:Q4_K_M"}"#);
        assert!(!serialized.contains("null"));
    }
}
