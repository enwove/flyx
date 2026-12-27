// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Persistent viewer state stored in `%APPDATA%\flyx\ui.json` (Windows) or
//! `$XDG_CONFIG_HOME/flyx/ui.json` (Linux/Unix), using atomic temp+rename writes.

use crate::api::types::ChatUsage;
use crate::i18n::Lang;
use crate::theme::ThemeMode;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const STORE_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_SERVER_URL: &str = "http://127.0.0.1:8080";
pub const MAX_STORED_CHATS: usize = 100;
pub const MAX_CHATS_JSON_BYTES: usize = 3_000_000;
pub const MAX_STORE_READ_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_HINT_ENTRIES: usize = 50;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelsTab {
    #[default]
    Hub,
    Local,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ChatParams {
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SavedChat {
    pub id: String,
    pub at: u64,
    pub title: String,
    #[serde(default)]
    pub msgs: Vec<SavedMessage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum SavedMessage {
    User {
        content: String,
        #[serde(default, skip_serializing_if = "is_zero_u32", rename = "imageCount")]
        image_count: u32,
    },
    Assistant {
        content: String,
        #[serde(default)]
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<ChatUsage>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        elapsed: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none", rename = "clientTtft")]
        client_ttft: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        done: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        stopped: bool,
    },
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn default_version() -> u32 {
    STORE_SCHEMA_VERSION
}

fn default_server_url() -> String {
    DEFAULT_SERVER_URL.to_owned()
}

fn default_tab() -> String {
    "overview".to_owned()
}

/// What closing the window does while a server on this machine answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnClose {
    #[default]
    Ask,
    /// The window goes, the console waits in the tray and the server keeps answering.
    Background,
    /// The console ends and the server with it.
    Quit,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UiStore {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default = "default_tab")]
    pub tab: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang: Option<Lang>,
    #[serde(default)]
    pub theme: ThemeMode,
    #[serde(default)]
    pub sidebar_collapsed: bool,
    #[serde(default)]
    pub on_close: OnClose,
    #[serde(default = "default_server_url")]
    pub server_url: String,
    #[serde(default)]
    pub models_tab: ModelsTab,
    #[serde(default)]
    pub folders: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_project_dir: Option<String>,
    #[serde(default)]
    pub visited_hints: BTreeSet<String>,
    #[serde(default)]
    pub hints_closed: BTreeSet<String>,
    #[serde(default)]
    pub chats: Vec<SavedChat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_chat_id: Option<String>,
    #[serde(default)]
    pub chat_params: ChatParams,
}

impl Default for UiStore {
    fn default() -> Self {
        Self {
            version: STORE_SCHEMA_VERSION,
            tab: default_tab(),
            lang: None,
            theme: ThemeMode::System,
            sidebar_collapsed: false,
            on_close: OnClose::Ask,
            server_url: default_server_url(),
            models_tab: ModelsTab::Hub,
            folders: Vec::new(),
            last_project_dir: None,
            visited_hints: BTreeSet::new(),
            hints_closed: BTreeSet::new(),
            chats: Vec::new(),
            active_chat_id: None,
            chat_params: ChatParams::default(),
        }
    }
}

/// Resolves `<config_dir>/flyx/ui.json`, matching `core/os/env.h::config_dir()`.
pub fn config_file_path() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if let Some(appdata) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(appdata).join("flyx").join("ui.json"));
        }
        std::env::var_os("USERPROFILE")
            .filter(|v| !v.is_empty())
            .map(|home| {
                PathBuf::from(home)
                    .join("AppData")
                    .join("Roaming")
                    .join("flyx")
                    .join("ui.json")
            })
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("flyx").join("ui.json"));
        }
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|home| PathBuf::from(home).join(".config").join("flyx").join("ui.json"))
    }
}

/// Loads `UiStore` from the default config path. Never panics.
pub fn load_store() -> UiStore {
    let Some(path) = config_file_path() else {
        return UiStore::default();
    };
    load_store_from(&path)
}

/// Loads `UiStore` from an explicit path. Preserves corrupt files aside before returning defaults.
pub fn load_store_from(path: &Path) -> UiStore {
    let Ok(meta) = fs::metadata(path) else {
        return UiStore::default();
    };
    if meta.len() > MAX_STORE_READ_BYTES as u64 {
        backup_corrupt(path);
        return UiStore::default();
    }
    let Ok(bytes) = fs::read(path) else {
        return UiStore::default();
    };
    match serde_json::from_slice::<UiStore>(&bytes) {
        Ok(mut store) => {
            normalize_store(&mut store);
            store
        }
        Err(_) => {
            backup_corrupt(path);
            UiStore::default()
        }
    }
}

/// Enforces stored chat count and serialized byte quotas.
pub fn prune_chats(chats: &mut Vec<SavedChat>) {
    chats.retain(|c| !c.msgs.is_empty());
    if chats.len() > MAX_STORED_CHATS {
        chats.truncate(MAX_STORED_CHATS);
    }
    while chats.len() > 1 {
        let size = serde_json::to_vec(chats).map_or(0, |v| v.len());
        if size <= MAX_CHATS_JSON_BYTES {
            break;
        }
        let drop_n = (chats.len() >> 2).max(1);
        let new_len = chats.len().saturating_sub(drop_n).max(1);
        chats.truncate(new_len);
    }
}

fn normalize_store(store: &mut UiStore) {
    store.version = STORE_SCHEMA_VERSION;
    if store.server_url.trim().is_empty() {
        store.server_url = DEFAULT_SERVER_URL.to_owned();
    }
    if store.tab == "docs" || store.tab == "connect" {
        store.tab = "integration".to_owned();
    }
    while store.visited_hints.len() > MAX_HINT_ENTRIES {
        if let Some(first) = store.visited_hints.iter().next().cloned() {
            store.visited_hints.remove(&first);
        } else {
            break;
        }
    }
    while store.hints_closed.len() > MAX_HINT_ENTRIES {
        if let Some(first) = store.hints_closed.iter().next().cloned() {
            store.hints_closed.remove(&first);
        } else {
            break;
        }
    }
    prune_chats(&mut store.chats);
}

/// Atomically writes `UiStore` to the default config path.
pub fn save_store(store: &mut UiStore) -> std::io::Result<()> {
    let Some(path) = config_file_path() else {
        return Ok(());
    };
    save_store_to(&path, store)
}

/// Atomically writes `UiStore` to `path` via sibling temp file + rename (with Windows retry).
pub fn save_store_to(path: &Path, store: &mut UiStore) -> std::io::Result<()> {
    normalize_store(store);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let payload = serde_json::to_vec_pretty(store)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("ui.json");
    let tmp_path = path.with_file_name(format!("{file_name}.{pid}.{seq}.tmp"));

    let write_res = (|| -> std::io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(&payload)?;
        file.sync_all()?;
        drop(file);
        rename_with_retry(&tmp_path, path)
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

fn rename_with_retry(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut attempt = 0u32;
    loop {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(err) => {
                #[cfg(windows)]
                let retryable = matches!(err.raw_os_error(), Some(5) | Some(32))
                    || err.kind() == std::io::ErrorKind::PermissionDenied;
                #[cfg(not(windows))]
                let retryable = false;

                if retryable && attempt < 8 {
                    let delay_ms = 1u64 << attempt.min(4);
                    std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                    attempt += 1;
                    continue;
                }
                return Err(err);
            }
        }
    }
}

fn backup_corrupt(path: &Path) {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("ui.json");
    let backup = path.with_file_name(format!("{name}.corrupt.{ts}"));
    let _ = fs::copy(path, backup);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "flyx-ui-storage-test-{}-{}-{}",
            std::process::id(),
            tag,
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        dir.join("ui.json")
    }

    #[test]
    fn roundtrips_atomic_save_and_load_without_api_key() {
        let path = temp_store_path("roundtrip");
        let mut store = UiStore {
            tab: "chat".into(),
            lang: Some(Lang::Zh),
            theme: ThemeMode::Dark,
            sidebar_collapsed: true,
            server_url: "http://127.0.0.1:9090".into(),
            folders: vec![r"C:\models".into()],
            visited_hints: BTreeSet::from(["integration".into()]),
            chats: vec![SavedChat {
                id: "c1".into(),
                at: 1_700_000_000_000,
                title: "Hello".into(),
                msgs: vec![SavedMessage::User {
                    content: "Hello".into(),
                    image_count: 1,
                }],
            }],
            active_chat_id: Some("c1".into()),
            chat_params: ChatParams {
                system_prompt: "Be brief.".into(),
                temperature: Some(0.5),
                ..Default::default()
            },
            ..Default::default()
        };

        save_store_to(&path, &mut store).unwrap();
        let raw_json = fs::read_to_string(&path).unwrap();
        assert!(!raw_json.contains("api_key"), "ui.json must never contain api_key");

        let loaded = load_store_from(&path);
        assert_eq!(loaded.tab, "chat");
        assert_eq!(loaded.lang, Some(Lang::Zh));
        assert_eq!(loaded.theme, ThemeMode::Dark);
        assert!(loaded.sidebar_collapsed);
        assert_eq!(loaded.server_url, "http://127.0.0.1:9090");
        assert_eq!(loaded.folders, vec![r"C:\models"]);
        assert!(loaded.visited_hints.contains("integration"));
        assert_eq!(loaded.chats.len(), 1);
        assert_eq!(loaded.active_chat_id.as_deref(), Some("c1"));
        assert_eq!(loaded.chat_params.system_prompt, "Be brief.");

        // Legacy ui.json containing an api_key field still parses cleanly and resaving strips it.
        fs::write(
            &path,
            r#"{"version":1,"tab":"overview","api_key":"super-secret-token","server_url":"http://127.0.0.1:8080"}"#,
        )
        .unwrap();
        let mut migrated = load_store_from(&path);
        save_store_to(&path, &mut migrated).unwrap();
        let rewritten = fs::read_to_string(&path).unwrap();
        assert!(!rewritten.contains("api_key"));
        assert!(!rewritten.contains("super-secret-token"));

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn backs_up_corrupt_json_without_panicking() {
        let path = temp_store_path("corrupt");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "{not valid json").unwrap();
        let loaded = load_store_from(&path);
        assert_eq!(loaded.server_url, DEFAULT_SERVER_URL);
        let backups: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".corrupt."))
            .collect();
        assert_eq!(backups.len(), 1);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn prunes_empty_and_excess_chats() {
        let mut chats: Vec<SavedChat> = (0..120)
            .map(|i| SavedChat {
                id: format!("c{i}"),
                at: i as u64,
                title: format!("Chat {i}"),
                msgs: if i == 0 {
                    vec![]
                } else {
                    vec![SavedMessage::User {
                        content: "hi".into(),
                        image_count: 0,
                    }]
                },
            })
            .collect();
        prune_chats(&mut chats);
        assert_eq!(chats.len(), MAX_STORED_CHATS);
        assert_eq!(chats[0].id, "c1");
    }
}
