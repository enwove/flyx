// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Synchronous `ureq` HTTP client covering every `flyx-server` endpoint.

use crate::api::types::*;
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::fmt;
use std::time::Duration;
use ureq::Agent;
use ureq::config::ConfigBuilder;
use ureq::typestate::AgentScope;

const MAX_BODY_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    /// HTTP status code, or `0` for transport / connection / decode errors.
    pub status: u16,
    pub error_type: Option<String>,
    pub message: String,
    pub retry_after: Option<String>,
}

impl ApiError {
    pub fn transport(msg: impl Into<String>) -> Self {
        Self {
            status: 0,
            error_type: None,
            message: msg.into(),
            retry_after: None,
        }
    }

    pub fn is_auth(&self) -> bool {
        self.status == 401
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ApiError {}

#[derive(Debug, Clone, PartialEq)]
pub enum RequestsFetchOutcome {
    NotModified,
    Updated {
        etag: Option<String>,
        response: RequestLogResponse,
    },
}

/// Normalizes a server base URL by trimming whitespace and trailing slashes.
pub fn normalize_base_url(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        "http://127.0.0.1:8080".to_owned()
    } else if !trimmed.contains("://") {
        format!("http://{trimmed}")
    } else {
        trimmed.to_owned()
    }
}

/// RFC 3986 percent-encoding for URL query parameter values.
pub fn url_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write;
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// What every agent starts from: a status code is an answer, not an error, and https goes through the system's own TLS
/// and certificates on Windows and macOS (rustls elsewhere).
pub(crate) fn agent_config() -> ConfigBuilder<AgentScope> {
    let config = Agent::config_builder().http_status_as_error(false);
    #[cfg(any(windows, target_os = "macos"))]
    let config = {
        use ureq::tls::{RootCerts, TlsConfig, TlsProvider};
        config.tls_config(
            TlsConfig::builder()
                .provider(TlsProvider::NativeTls)
                .root_certs(RootCerts::PlatformVerifier)
                .build(),
        )
    };
    config
}

#[derive(Clone)]
pub struct ApiClient {
    base_url: String,
    api_key: Option<String>,
    fast_agent: Agent,
    slow_agent: Agent,
    dialog_agent: Agent,
}

impl ApiClient {
    pub fn new(base_url: impl AsRef<str>, api_key: Option<String>) -> Self {
        let fast_agent = Agent::new_with_config(
            agent_config()
                .timeout_connect(Some(Duration::from_secs(2)))
                .timeout_recv_response(Some(Duration::from_secs(5)))
                .timeout_recv_body(Some(Duration::from_secs(10)))
                .build(),
        );
        let slow_agent = Agent::new_with_config(
            agent_config()
                .timeout_connect(Some(Duration::from_secs(5)))
                .timeout_recv_response(Some(Duration::from_secs(30)))
                .timeout_recv_body(Some(Duration::from_secs(60)))
                .build(),
        );
        let dialog_agent = Agent::new_with_config(
            agent_config()
                .timeout_connect(Some(Duration::from_secs(5)))
                .build(),
        );
        Self {
            base_url: normalize_base_url(base_url.as_ref()),
            api_key: api_key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned),
            fast_agent,
            slow_agent,
            dialog_agent,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    /// Shuts down all pooled connections immediately so background threads exit cleanly.
    pub fn shutdown_connections(&self) {
        self.fast_agent.clone().shutdown();
        self.slow_agent.clone().shutdown();
        self.dialog_agent.clone().shutdown();
    }

    fn url(&self, path_and_query: &str) -> String {
        format!("{}{}", self.base_url, path_and_query)
    }

    fn auth_header(&self) -> Option<String> {
        self.api_key.as_ref().map(|k| format!("Bearer {k}"))
    }

    fn get_json<T: DeserializeOwned>(&self, agent: &Agent, path: &str) -> Result<T, ApiError> {
        let mut req = agent
            .get(self.url(path))
            .header("Accept", "application/json")
            .header("Cache-Control", "no-store");
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", &auth);
        }
        let resp = req.call().map_err(map_transport_error)?;
        parse_json_response(resp)
    }

    fn post_json<B: Serialize, T: DeserializeOwned>(
        &self,
        agent: &Agent,
        path: &str,
        body: &B,
    ) -> Result<T, ApiError> {
        let bytes = serde_json::to_vec(body)
            .map_err(|e| ApiError::transport(format!("Serialize error: {e}")))?;
        let mut req = agent
            .post(self.url(path))
            .header("Accept", "application/json")
            .header("Content-Type", "application/json");
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", &auth);
        }
        let resp = req.send(&bytes[..]).map_err(map_transport_error)?;
        parse_json_response(resp)
    }

    fn post_empty<T: DeserializeOwned>(&self, agent: &Agent, path: &str) -> Result<T, ApiError> {
        let mut req = agent
            .post(self.url(path))
            .header("Accept", "application/json");
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", &auth);
        }
        let resp = req.send_empty().map_err(map_transport_error)?;
        parse_json_response(resp)
    }

    fn delete_json<T: DeserializeOwned>(&self, agent: &Agent, path: &str) -> Result<T, ApiError> {
        let mut req = agent
            .delete(self.url(path))
            .header("Accept", "application/json");
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", &auth);
        }
        let resp = req.call().map_err(map_transport_error)?;
        parse_json_response(resp)
    }

    // ---- Discovery & Health ----

    pub fn discovery(&self) -> Result<ServerDiscovery, ApiError> {
        self.get_json(&self.fast_agent, "/")
    }

    pub fn health(&self) -> Result<HealthResponse, ApiError> {
        let mut req = self
            .fast_agent
            .get(self.url("/health"))
            .header("Accept", "application/json")
            .header("Cache-Control", "no-store");
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", &auth);
        }
        let mut resp = req.call().map_err(map_transport_error)?;
        let status = resp.status().as_u16();
        let retry_after = resp
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .map(ToOwned::to_owned);
        let body_text = resp
            .body_mut()
            .with_config()
            .limit(MAX_BODY_BYTES)
            .read_to_string()
            .map_err(map_transport_error)?;
        if (200..300).contains(&status) || status == 503 {
            if let Ok(parsed) = serde_json::from_str::<HealthResponse>(&body_text) {
                return Ok(parsed);
            }
            if status == 503 {
                return Err(extract_error_from_response(status, retry_after, &body_text));
            }
            return serde_json::from_str::<HealthResponse>(&body_text).map_err(|e| ApiError {
                status,
                error_type: Some("decode_error".to_owned()),
                message: format!("Invalid JSON response: {e}"),
                retry_after: None,
            });
        }
        Err(extract_error_from_response(status, retry_after, &body_text))
    }

    // ---- Telemetry ----

    pub fn telemetry(&self, recent: u32, pcie: bool) -> Result<TelemetrySnapshot, ApiError> {
        let p = if pcie { 1 } else { 0 };
        self.get_json(&self.fast_agent, &format!("/v1/telemetry?recent={recent}&pcie={p}"))
    }

    // ---- Model lifecycle ----

    pub fn load_model(&self, want: &LoadWant) -> Result<LoadStatus, ApiError> {
        self.post_json(&self.slow_agent, "/v1/load", want)
    }

    pub fn cancel_fetch(&self) -> Result<LoadStatus, ApiError> {
        self.delete_json(&self.fast_agent, "/v1/load")
    }

    pub fn unload_model(&self) -> Result<LoadStatus, ApiError> {
        self.post_empty(&self.slow_agent, "/v1/unload")
    }

    /// Ends the server, which only one on this machine lets happen.
    pub fn stop_server(&self) -> Result<serde_json::Value, ApiError> {
        self.post_empty(&self.fast_agent, "/v1/shutdown")
    }

    // ---- Hub & Local Library ----

    pub fn hub_config(&self) -> Result<HubConfig, ApiError> {
        self.get_json(&self.fast_agent, "/v1/hub/config")
    }

    pub fn set_hub_config(&self, endpoint: &str) -> Result<HubConfig, ApiError> {
        let body = SetHubConfigRequest {
            endpoint: endpoint.to_owned(),
        };
        self.post_json(&self.fast_agent, "/v1/hub/config", &body)
    }

    pub fn hub_search(
        &self,
        query: &str,
        sort: &str,
        arch: &str,
        limit: u32,
        cursor: &str,
    ) -> Result<HubSearchResponse, ApiError> {
        let mut path = format!("/v1/hub/search?limit={limit}");
        if !query.is_empty() {
            path.push_str("&q=");
            path.push_str(&url_encode(query));
        }
        if !sort.is_empty() {
            path.push_str("&sort=");
            path.push_str(&url_encode(sort));
        }
        if query.is_empty() && !arch.is_empty() {
            path.push_str("&arch=");
            path.push_str(&url_encode(arch));
        }
        if !cursor.is_empty() {
            path.push_str("&cursor=");
            path.push_str(&url_encode(cursor));
        }
        self.get_json(&self.slow_agent, &path)
    }

    pub fn hub_files(&self, repo_spec: &str) -> Result<HubRepoFiles, ApiError> {
        self.get_json(
            &self.slow_agent,
            &format!("/v1/hub/files?repo={}", url_encode(repo_spec)),
        )
    }

    pub fn hub_drafter_probe(&self, name: &str) -> Result<HubDrafterProbe, ApiError> {
        self.get_json(
            &self.slow_agent,
            &format!("/v1/hub/drafter?name={}", url_encode(name)),
        )
    }

    pub fn hub_cached(&self) -> Result<HubCachedResponse, ApiError> {
        self.get_json(&self.slow_agent, "/v1/hub/cached")
    }

    pub fn delete_cached(&self, name: &str) -> Result<DeleteCachedResponse, ApiError> {
        self.delete_json(
            &self.slow_agent,
            &format!("/v1/hub/cached?name={}", url_encode(name)),
        )
    }

    pub fn hub_dir(&self, path: &str) -> Result<HubDirResponse, ApiError> {
        let q = if path.is_empty() {
            "/v1/hub/dir".to_owned()
        } else {
            format!("/v1/hub/dir?path={}", url_encode(path))
        };
        self.get_json(&self.slow_agent, &q)
    }

    pub fn pick_hub_dir(&self, req: &PickDirRequest) -> Result<HubDirResponse, ApiError> {
        self.post_json(&self.dialog_agent, "/v1/hub/dir", req)
    }

    pub fn hub_loras(
        &self,
        base: Option<&str>,
        model: Option<&str>,
        limit: u32,
        cursor: &str,
    ) -> Result<HubLorasResponse, ApiError> {
        let mut path = format!("/v1/hub/loras?limit={limit}");
        if let Some(b) = base.filter(|s| !s.is_empty()) {
            path.push_str("&base=");
            path.push_str(&url_encode(b));
        } else if let Some(m) = model.filter(|s| !s.is_empty()) {
            path.push_str("&model=");
            path.push_str(&url_encode(m));
        }
        if !cursor.is_empty() {
            path.push_str("&cursor=");
            path.push_str(&url_encode(cursor));
        }
        self.get_json(&self.slow_agent, &path)
    }

    pub fn hub_lora_inspect(&self, repo_spec: &str) -> Result<HubLoraInspectResponse, ApiError> {
        self.get_json(
            &self.slow_agent,
            &format!("/v1/hub/lora?repo={}", url_encode(repo_spec)),
        )
    }

    // ---- Requests & Logs ----

    pub fn requests(
        &self,
        limit: u32,
        if_none_match: Option<&str>,
    ) -> Result<RequestsFetchOutcome, ApiError> {
        let mut req = self
            .fast_agent
            .get(self.url(&format!("/v1/requests?limit={limit}")))
            .header("Accept", "application/json")
            .header("Cache-Control", "no-store");
        if let Some(auth) = self.auth_header() {
            req = req.header("Authorization", &auth);
        }
        if let Some(etag) = if_none_match.filter(|s| !s.is_empty()) {
            req = req.header("If-None-Match", etag);
        }
        let resp = req.call().map_err(map_transport_error)?;
        let status = resp.status().as_u16();
        if status == 304 {
            return Ok(RequestsFetchOutcome::NotModified);
        }
        let etag = resp
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .map(ToOwned::to_owned);
        let parsed: RequestLogResponse = parse_json_response(resp)?;
        Ok(RequestsFetchOutcome::Updated {
            etag,
            response: parsed,
        })
    }

    pub fn logs(&self, after: u64, limit: u32) -> Result<SystemLogsResponse, ApiError> {
        self.get_json(
            &self.fast_agent,
            &format!("/v1/logs?after={after}&limit={limit}"),
        )
    }

    // ---- GPU / RAM Processes ----

    pub fn device_processes(&self, kind: DeviceMemKind) -> Result<DeviceProcessesSnapshot, ApiError> {
        self.get_json(
            &self.slow_agent,
            &format!("/v1/device/processes?kind={}", kind.as_str()),
        )
    }

    pub fn close_device_app(
        &self,
        req: &CloseDeviceAppRequest,
    ) -> Result<CloseDeviceAppResponse, ApiError> {
        self.post_json(&self.slow_agent, "/v1/device/close", req)
    }

    // ---- Network & Startup Settings ----

    pub fn network_settings(&self) -> Result<NetworkSettings, ApiError> {
        self.get_json(&self.fast_agent, "/v1/settings/network")
    }

    pub fn update_network_settings(
        &self,
        req: &UpdateNetworkSettingsRequest,
    ) -> Result<NetworkSettings, ApiError> {
        self.post_json(&self.fast_agent, "/v1/settings/network", req)
    }

    pub fn startup_settings(&self) -> Result<StartupSettings, ApiError> {
        self.get_json(&self.fast_agent, "/v1/settings/startup")
    }

    pub fn update_startup_settings(&self, req: &StartupSettings) -> Result<StartupSettings, ApiError> {
        self.post_json(&self.fast_agent, "/v1/settings/startup", req)
    }

    // ---- Coding Agent Launch ----

    pub fn launch_agent(&self, req: &AgentLaunchRequest) -> Result<AgentLaunchResponse, ApiError> {
        let agent = if req.dir.is_none() {
            &self.dialog_agent
        } else {
            &self.slow_agent
        };
        self.post_json(agent, "/v1/agents/launch", req)
    }
}

pub(crate) fn map_transport_error(err: ureq::Error) -> ApiError {
    ApiError {
        status: 0,
        error_type: Some("transport_error".to_owned()),
        message: format!("The server does not answer. ({err})"),
        retry_after: None,
    }
}

pub(crate) fn extract_error_from_response(
    status: u16,
    retry_after: Option<String>,
    body_text: &str,
) -> ApiError {
    if let Ok(env) = serde_json::from_str::<ApiErrorEnvelope>(body_text)
        && !env.error.message.is_empty()
    {
        return ApiError {
            status,
            error_type: env.error.error_type,
            message: env.error.message,
            retry_after,
        };
    }
    let fallback = if body_text.trim().is_empty() {
        format!("HTTP {status}")
    } else {
        format!("HTTP {status}: {}", body_text.trim())
    };
    ApiError {
        status,
        error_type: None,
        message: fallback,
        retry_after,
    }
}

fn parse_json_response<T: DeserializeOwned>(
    mut resp: ureq::http::Response<ureq::Body>,
) -> Result<T, ApiError> {
    let status = resp.status().as_u16();
    let retry_after = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(ToOwned::to_owned);
    let body_text = resp
        .body_mut()
        .with_config()
        .limit(MAX_BODY_BYTES)
        .read_to_string()
        .map_err(map_transport_error)?;
    if !(200..300).contains(&status) {
        return Err(extract_error_from_response(status, retry_after, &body_text));
    }
    serde_json::from_str::<T>(&body_text).map_err(|e| ApiError {
        status,
        error_type: Some("decode_error".to_owned()),
        message: format!("Invalid JSON response: {e}"),
        retry_after: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_urls_and_encodes_query_params() {
        assert_eq!(normalize_base_url("http://127.0.0.1:8080/"), "http://127.0.0.1:8080");
        assert_eq!(normalize_base_url("localhost:9000"), "http://localhost:9000");
        assert_eq!(normalize_base_url(""), "http://127.0.0.1:8080");
        assert_eq!(url_encode("org/model:Q4_K_M@main"), "org%2Fmodel%3AQ4_K_M%40main");
        assert_eq!(url_encode("a b+c"), "a%20b%2Bc");
    }

    #[test]
    fn parses_error_envelopes() {
        let err = extract_error_from_response(
            409,
            None,
            r#"{"error":{"message":"Another load is in progress","type":"conflict"}}"#,
        );
        assert_eq!(err.status, 409);
        assert_eq!(err.error_type.as_deref(), Some("conflict"));
        assert_eq!(err.message, "Another load is in progress");

        let bare = extract_error_from_response(503, Some("5".into()), "");
        assert_eq!(bare.message, "HTTP 503");
        assert_eq!(bare.retry_after.as_deref(), Some("5"));
    }
}
