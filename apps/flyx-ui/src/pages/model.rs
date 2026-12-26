// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Model management page: active served model card, live fetch/load progress &
//! VRAM recovery, full load configuration panel with live CLI command preview,
//! local model library ("On this machine"), local folder browser, Hugging Face
//! Hub delegation, and local/HF LoRA adapter management.

use crate::api::types::{
    ActiveDrafterSource, AutoOrF64, AutoOrU32, CtxSetting, DeviceMemKind, FileFit, FileFitKind,
    HubDirResponse, KnownDrafter, LoadStateKind, LoadWant, LocalModelEntry, TelemetrySnapshot,
};
use crate::api::worker::WorkerCommand;
use crate::components::charts::render_mem_bar;
use crate::components::vram_modal::render_vram_apps;
use crate::format::{
    ago, base_name, compact_count, context_limit_summary, fetch_eta_secs, fmt_num, fmt_u64, gb,
    gb_bytes, gib, gib_of, is_vram_error, mem, now_unix_s, parse_vram_needed_bytes, ps_arg,
    ps_quote, secs, sh_arg, short_device,
};
use crate::i18n::{t, t_err};
use crate::pages::model_hub;
use crate::state::{
    AppState, ConfirmAction, DraftSourceMode, LoadFormState, ModelGearMode, ModelSettingsTab,
    ModelView, ShellKind, Tab, VisionSourceMode,
};
use crate::storage::ModelsTab;
use crate::telemetry::memory_of;
use crate::theme::FlyxPalette;
use cpui::{FileDialog, FileDialogOutcome, IconName, Ui};
use std::cell::RefCell;
use std::collections::BTreeMap;

const MODEL_HINT_KEY: &str = "model";
const GEAR_DIALOG_KEY: &str = "flyx-model-gear";
const FILE_DIALOG_MODEL: &str = "flyx-model-browse-file";
const FILE_DIALOG_FOLDER: &str = "flyx-model-browse-folder";
const FILE_DIALOG_DRAFTER: &str = "flyx-model-browse-drafter";
const FILE_DIALOG_MMPROJ: &str = "flyx-model-browse-mmproj";
const FILE_DIALOG_LORA: &str = "flyx-model-browse-lora";

const FILE_DRAFTER_KINDS: &[&str] = &["mtp", "dflash2", "dflash", "dspark", "dspine", "eagle4"];

const CONTEXT_PRESETS: &[(&str, &str)] = &[
    ("auto", ""),
    ("4K", "4096"),
    ("8K", "8192"),
    ("16K", "16384"),
    ("32K", "32768"),
    ("64K", "65536"),
    ("128K", "131072"),
    ("max", "max"),
];

const DRAFT_WIDTH_PRESETS: &[(&str, &str)] = &[
    ("", "Auto"),
    ("1", "1"),
    ("2", "2"),
    ("3", "3"),
    ("4", "4"),
    ("6", "6"),
    ("8", "8"),
    ("12", "12"),
    ("16", "16"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum LibrarySubTab {
    #[default]
    Local,
    Hub,
    Lora,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum LocalTypeFilter {
    #[default]
    All,
    Models,
    Drafters,
    Lora,
    Vision,
}

impl LocalTypeFilter {
    fn matches(self, entry: &LocalModelEntry) -> bool {
        match self {
            Self::All => true,
            Self::Models => is_standalone(entry),
            Self::Drafters => entry.kind == "drafter",
            Self::Lora => entry.kind == "lora",
            Self::Vision => entry.kind == "mmproj",
        }
    }
}

/// Optional local LoRA attachment row shown in the LoRA editor.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoraAttachment {
    pub path: String,
    pub scale: String,
}

/// Additional CLI flags exposed in the Load Configuration Panel and reflected in
/// the live `flyx serve` command preview (on top of `POST /v1/load` fields).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtraCliOptions {
    /// `""` (auto) | `"exact"` | `"strata"`
    pub kv_method: String,
    /// `""` (auto) | `"thinking"` | `"thinking_coding"`
    pub sampling_profile: String,
    /// Raw JSON for `--chat-template-kwargs`
    pub chat_template_kwargs: String,
    /// Comma- or space-separated extra `--backend-opt key=value` entries
    pub backend_opts: String,
    /// `""` (auto) | `"cuda"` | `"cpu_ref"`
    pub backend: String,
    /// Staged LoRA entries (first entry syncs with `state.model.form.lora`)
    pub lora_entries: Vec<LoraAttachment>,
}

#[derive(Debug, Default)]
struct ModelUiLocal {
    subtab: LibrarySubTab,
    subtab_initialized: bool,
    last_models_tab: Option<ModelsTab>,
    last_view: Option<ModelView>,
    configure_open: bool,
    configure_initialized: bool,
    advanced_open: bool,
    type_filter: LocalTypeFilter,
    model_path_input: String,
    new_lora_path: String,
    new_lora_scale: String,
    extra: ExtraCliOptions,
    confirm_delete_name: Option<String>,
    last_drafter_probed: String,
    last_lora_query_key: String,
    dir_initialized: bool,
    gear_stash: Option<LoadFormState>,
}

thread_local! {
    static LOCAL_UI: RefCell<Option<ModelUiLocal>> = const { RefCell::new(None) };
}

// ============================================================================
// Pure Model / LoadWant / CLI / Path Helpers (unit-tested below)
// ============================================================================

pub fn drafter_label(kind: &str) -> &str {
    match kind {
        "mtp" => "MTP",
        "dflash2" => "DFlash2",
        "dflash" => "DFlash",
        "dspark" => "DSpark",
        "dspine" => "DSpine",
        "eagle4" => "EAGLE-4",
        "" => "auto",
        other => other,
    }
}

pub fn norm_vision_device(v: Option<&str>) -> &'static str {
    match v.unwrap_or("") {
        "host" | "cpu" => "host",
        "gpu" => "gpu",
        "auto" => "auto",
        _ => "disk",
    }
}

pub fn norm_vision_quant(v: Option<&str>) -> &'static str {
    match v.unwrap_or("") {
        "exact" | "bf16" => "exact",
        "nvfp4" | "fp4" => "nvfp4",
        _ => "q8",
    }
}

pub fn norm_draft_weights(v: Option<&str>) -> &'static str {
    match v.unwrap_or("") {
        "nvfp4" | "fp4" => "nvfp4",
        "q8" | "q8_0" => "q8",
        "exact" | "bf16" => "exact",
        _ => "",
    }
}

pub fn is_standalone(m: &LocalModelEntry) -> bool {
    !matches!(m.kind.as_str(), "drafter" | "mmproj" | "lora")
}

pub fn is_win_path(p: &str) -> bool {
    let bytes = p.as_bytes();
    let has_drive = bytes.len() >= 2
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes.len() == 2 || matches!(bytes[2], b'\\' | b'/'));
    has_drive || p.starts_with(r"\\") || p.contains('\\')
}

pub fn trim_trailing_sep(p: &str, win_paths: bool) -> &str {
    if !win_paths {
        if !p.is_empty() && p.bytes().all(|b| b == b'/') {
            return "/";
        }
        return p.trim_end_matches('/');
    }
    if p == "/" {
        return "/";
    }
    let bytes = p.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && bytes[2..].iter().all(|&b| b == b'\\' || b == b'/')
    {
        return &p[..3];
    }
    p.trim_end_matches(['\\', '/'])
}

pub fn norm_path(p: &str, win_paths: bool) -> String {
    if p.is_empty() {
        return String::new();
    }
    if win_paths && is_win_path(p) {
        let fwd = p.replace('\\', "/");
        let bytes = fwd.as_bytes();
        if bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && bytes[2..].iter().all(|&b| b == b'/')
        {
            return format!("{}:/", (bytes[0] as char).to_ascii_lowercase());
        }
        return fwd.trim_end_matches('/').to_ascii_lowercase();
    }
    if p.bytes().all(|b| b == b'/') {
        return "/".to_owned();
    }
    p.trim_end_matches('/').to_owned()
}

pub fn same_path(a: &str, b: &str, win_paths: bool) -> bool {
    let na = norm_path(a, win_paths);
    !na.is_empty() && na == norm_path(b, win_paths)
}

pub fn path_under(path: &str, dir: &str, win_paths: bool) -> bool {
    let a = norm_path(path, win_paths);
    let b = norm_path(dir, win_paths);
    if b.is_empty() {
        return false;
    }
    if a == b {
        return true;
    }
    if b.ends_with('/') {
        a.starts_with(&b)
    } else {
        a.len() > b.len() && a.starts_with(&b) && a.as_bytes()[b.len()] == b'/'
    }
}

pub fn rel_under(path: &str, base: &str, win_paths: bool) -> String {
    if !path_under(path, base, win_paths) {
        return String::new();
    }
    let a = norm_path(path, win_paths);
    let b = norm_path(base, win_paths);
    if a == b {
        return String::new();
    }
    let raw = if win_paths {
        path.replace('\\', "/")
    } else {
        path.to_owned()
    };
    let trimmed = raw.trim_end_matches('/');
    let base_len = if b.ends_with('/') { b.len() } else { b.len() + 1 };
    trimmed
        .get(base_len..)
        .unwrap_or("")
        .trim_start_matches('/')
        .to_owned()
}

pub fn parent_dir(path: &str, win_paths: bool) -> Option<String> {
    let trimmed = trim_trailing_sep(path, win_paths);
    if trimmed.is_empty() || trimmed == "/" {
        return None;
    }
    let bytes = trimmed.as_bytes();
    if win_paths
        && bytes.len() == 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/')
    {
        return None;
    }
    let idx = if win_paths {
        trimmed.rfind(['\\', '/'])
    } else {
        trimmed.rfind('/')
    }?;
    if idx == 0 {
        return Some("/".to_owned());
    }
    if win_paths && idx == 2 && bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
    {
        return Some(trimmed[..3].to_owned());
    }
    Some(trimmed[..idx].to_owned())
}

/// Splits a directory path into clickable `(label, full_path)` breadcrumb segments.
pub fn path_breadcrumbs(path: &str, win_paths: bool) -> Vec<(String, String)> {
    let trimmed = trim_trailing_sep(path, win_paths);
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let bytes = trimmed.as_bytes();
    if win_paths && bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let drive = format!("{}\\", &trimmed[..2]);
        out.push((drive.clone(), drive.clone()));
        let rest = trimmed[2..].trim_start_matches(['\\', '/']);
        let mut acc = trimmed[..2].to_owned();
        for seg in rest.split(['\\', '/']).filter(|s| !s.is_empty()) {
            acc.push('\\');
            acc.push_str(seg);
            out.push((seg.to_owned(), acc.clone()));
        }
        return out;
    }

    if trimmed.starts_with('/') {
        out.push(("/".to_owned(), "/".to_owned()));
        let mut acc = String::new();
        for seg in trimmed.trim_start_matches('/').split('/').filter(|s| !s.is_empty()) {
            acc.push('/');
            acc.push_str(seg);
            out.push((seg.to_owned(), acc.clone()));
        }
        return out;
    }

    let sep = if win_paths && trimmed.contains('\\') {
        '\\'
    } else {
        '/'
    };
    let mut acc = String::new();
    for seg in trimmed.split(['\\', '/']).filter(|s| !s.is_empty()) {
        if !acc.is_empty() {
            acc.push(sep);
        }
        acc.push_str(seg);
        out.push((seg.to_owned(), acc.clone()));
    }
    out
}

/// True when `s` looks like a Hugging Face spec `org/name[:quant][@rev]` (not a local path).
pub fn is_hub_spec(s: &str) -> bool {
    let v = s.trim();
    if v.is_empty() || v.contains('\\') || v.starts_with('/') || v.starts_with('.') {
        return false;
    }
    let Some((org, rest)) = v.split_once('/') else {
        return false;
    };
    if org.is_empty() || rest.is_empty() || rest.contains('/') {
        return false;
    }
    let ok_char = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':' | '@');
    if !org.chars().all(ok_char) || !rest.chars().all(ok_char) {
        return false;
    }
    let lower = v.to_ascii_lowercase();
    v.contains(':') || !(lower.ends_with(".gguf") || lower.ends_with(".flyx"))
}

/// Converts a server `LoadWant` snapshot into the editable `LoadFormState` (matches `model.js::formOf`).
pub fn form_of(w: &LoadWant) -> LoadFormState {
    let v_on = w.vision != Some(false);
    let mode = w.drafter.as_deref().unwrap_or("").trim();
    let files = &w.drafters;
    let own = if files.len() == 1 {
        files[0].as_str()
    } else {
        ""
    };
    let custom = w.speculative != Some(false)
        && files.len() == 1
        && own == own.trim()
        && (mode.is_empty() || FILE_DRAFTER_KINDS.contains(&mode));
    let saved_complex = !custom && (!mode.is_empty() || !files.is_empty());

    let (draft_source, saved_drafter, saved_drafters, drafter, drafter_kind, draft_auto) =
        if saved_complex {
            if files.is_empty() && FILE_DRAFTER_KINDS.contains(&mode) {
                (
                    DraftSourceMode::Default,
                    None,
                    Vec::new(),
                    String::new(),
                    mode.to_owned(),
                    false,
                )
            } else {
                (
                    DraftSourceMode::Saved,
                    if mode.is_empty() {
                        None
                    } else {
                        Some(mode.to_owned())
                    },
                    files.clone(),
                    String::new(),
                    String::new(),
                    false,
                )
            }
        } else if custom {
            (
                DraftSourceMode::Custom,
                None,
                Vec::new(),
                own.to_owned(),
                mode.to_owned(),
                mode.is_empty(),
            )
        } else {
            (
                DraftSourceMode::Default,
                None,
                Vec::new(),
                String::new(),
                String::new(),
                false,
            )
        };

    let ctx = match &w.ctx {
        Some(CtxSetting::Max) => "max".to_owned(),
        Some(CtxSetting::Tokens(n)) if *n > 0 => n.to_string(),
        _ => String::new(),
    };
    let kv = match w.kv.as_deref() {
        Some("16" | "fp8" | "nvfp4") => w.kv.clone().unwrap_or_default(),
        _ => String::new(),
    };
    let kv_ram = match w.kv_ram {
        Some(AutoOrF64::Value(v)) if v.is_finite() && v >= 0.0 => format_clean_f64(v),
        _ => String::new(),
    };
    let kv_gpu = match w.kv_gpu {
        Some(AutoOrU32::Value(n)) => n.to_string(),
        _ => String::new(),
    };
    let vram_reserve = match w.vram_reserve {
        Some(AutoOrF64::Value(v)) if v.is_finite() && v >= 0.0 => format_clean_f64(v),
        _ => String::new(),
    };
    let ram_reserve = match w.ram_reserve {
        Some(AutoOrF64::Value(v)) if v.is_finite() && v >= 0.0 => format_clean_f64(v),
        _ => String::new(),
    };
    let prefer = match w.prefer.as_deref() {
        Some("quality" | "context") => w.prefer.clone(),
        _ => None,
    };
    let draft_trees = match w.draft_trees {
        Some(true) => "on".to_owned(),
        Some(false) => "off".to_owned(),
        None => String::new(),
    };
    let mmproj = if v_on {
        w.mmproj.clone().unwrap_or_default()
    } else {
        String::new()
    };
    let vision_source = if v_on && !mmproj.trim().is_empty() {
        VisionSourceMode::Custom
    } else {
        VisionSourceMode::Default
    };

    LoadFormState {
        ctx,
        kv,
        kv_ram,
        kv_gpu,
        vram_reserve,
        ram_reserve,
        name: w.name.clone().unwrap_or_default(),
        prefer,
        shards: w.shards.iter().filter(|s| !s.is_empty()).cloned().collect(),
        spec: w.speculative != Some(false),
        draft_source,
        drafter,
        drafter_kind,
        draft_auto,
        saved_drafter,
        saved_drafters,
        width: w.width.map(|n| n.to_string()).unwrap_or_default(),
        draft_head: if w.draft_head.as_deref() == Some("full") {
            "full".to_owned()
        } else {
            String::new()
        },
        draft_weights: norm_draft_weights(w.draft_weights.as_deref()).to_owned(),
        lookup: w.lookup != Some(false),
        draft_trees,
        vision: v_on,
        vision_source,
        mmproj,
        vision_device: norm_vision_device(w.vision_device.as_deref()).to_owned(),
        vision_quant: norm_vision_quant(w.vision_quant.as_deref()).to_owned(),
        vision_max_tokens: w
            .vision_max_tokens
            .filter(|&n| n > 0)
            .map(|n| n.to_string())
            .unwrap_or_default(),
        lora: w.lora.clone().unwrap_or_default(),
    }
}

fn format_clean_f64(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

/// Builds a `POST /v1/load` request body from the form state (matches `model.js::loadBody`).
pub fn build_load_want(model: &str, f: &LoadFormState, has_loaded: bool) -> LoadWant {
    let ctx_raw = f.ctx.trim();
    let ctx = if ctx_raw.eq_ignore_ascii_case("max") {
        Some(CtxSetting::Max)
    } else if let Ok(tokens) = ctx_raw.parse::<u32>()
        && tokens > 0
    {
        Some(CtxSetting::Tokens(tokens))
    } else {
        None
    };

    let kv = match f.kv.trim() {
        "fp8" => Some("fp8".to_owned()),
        "nvfp4" => Some("nvfp4".to_owned()),
        "16" => Some("16".to_owned()),
        _ => Some("auto".to_owned()),
    };

    let kv_ram = match f.kv_ram.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Some(AutoOrF64::Value(v)),
        _ => Some(AutoOrF64::Auto),
    };

    let kv_gpu = match f.kv_gpu.trim().parse::<u32>() {
        Ok(n) => Some(AutoOrU32::Value(n)),
        Err(_) => has_loaded.then_some(AutoOrU32::Auto),
    };

    let vram_reserve = match f.vram_reserve.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Some(AutoOrF64::Value(v)),
        _ => has_loaded.then_some(AutoOrF64::Auto),
    };

    let ram_reserve = match f.ram_reserve.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Some(AutoOrF64::Value(v)),
        _ => has_loaded.then_some(AutoOrF64::Auto),
    };

    let (drafter, drafters) = if !f.spec {
        (Some(String::new()), Vec::new())
    } else if f.draft_source == DraftSourceMode::Saved {
        (
            Some(f.saved_drafter.clone().unwrap_or_default()),
            f.saved_drafters.clone(),
        )
    } else {
        let own = if f.draft_source == DraftSourceMode::Custom {
            f.drafter.trim()
        } else {
            ""
        };
        let kind = f.drafter_kind.trim();
        let valid_kind = if FILE_DRAFTER_KINDS.contains(&kind) {
            kind
        } else {
            ""
        };
        if !own.is_empty() {
            (Some(valid_kind.to_owned()), vec![own.to_owned()])
        } else if !valid_kind.is_empty() {
            (Some(valid_kind.to_owned()), Vec::new())
        } else {
            (Some(String::new()), Vec::new())
        }
    };

    let width = f
        .width
        .trim()
        .parse::<u32>()
        .ok()
        .filter(|&n| n <= 64);

    let draft_trees = match f.draft_trees.trim() {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    };

    let draft_head = match f.draft_head.trim() {
        "full" => Some("full".to_owned()),
        _ => None,
    };

    let draft_weights = match norm_draft_weights(Some(f.draft_weights.trim())) {
        "" => None,
        valid => Some(valid.to_owned()),
    };

    let mmproj = if f.vision && f.vision_source == VisionSourceMode::Custom {
        let m = f.mmproj.trim();
        if m.is_empty() {
            None
        } else {
            Some(m.to_owned())
        }
    } else {
        None
    };

    let vision_max_tokens = f
        .vision_max_tokens
        .trim()
        .parse::<u32>()
        .ok()
        .filter(|&n| n >= 16);

    let lora = {
        let l = f.lora.trim();
        if l.is_empty() {
            None
        } else {
            Some(l.to_owned())
        }
    };

    let name = {
        let n = f.name.trim();
        if n.is_empty() {
            None
        } else {
            Some(n.to_owned())
        }
    };

    LoadWant {
        model: model.trim().to_owned(),
        drafters,
        ctx,
        drafter,
        speculative: Some(f.spec),
        prefer: f.prefer.clone().filter(|s| !s.is_empty()),
        kv,
        kv_ram,
        kv_gpu,
        vram_reserve,
        ram_reserve,
        width,
        draft_trees,
        lookup: Some(f.lookup),
        draft_head,
        draft_weights,
        mmproj,
        lora,
        shards: f.shards.iter().filter(|s| !s.is_empty()).cloned().collect(),
        vision: Some(f.vision),
        vision_device: Some(norm_vision_device(Some(f.vision_device.trim())).to_owned()),
        vision_quant: Some(norm_vision_quant(Some(f.vision_quant.trim())).to_owned()),
        vision_max_tokens,
        name,
    }
}

/// Builds a `LoadWant` for `target_model`, isolating model-specific settings
/// (`shards`, `prefer`, and unedited `drafter`/`mmproj`/`lora`/`name`) when
/// switching away from `loaded_want` (matches `model.js::settingsFor`).
pub fn build_load_want_for_target(
    target_model: &str,
    loaded_want: Option<&LoadWant>,
    form: &LoadFormState,
) -> LoadWant {
    let Some(base) = loaded_want else {
        return build_load_want(target_model, form, false);
    };
    if target_model.trim().is_empty() || target_model.trim() == base.model {
        return build_load_want(target_model, form, true);
    }

    let mut adjusted = form.clone();
    let base_form = form_of(base);
    adjusted.prefer = None;
    adjusted.shards.clear();
    if adjusted.name == base_form.name {
        adjusted.name.clear();
    }
    if adjusted.draft_source == base_form.draft_source
        && adjusted.drafter == base_form.drafter
        && adjusted.drafter_kind == base_form.drafter_kind
        && adjusted.saved_drafter == base_form.saved_drafter
        && adjusted.saved_drafters == base_form.saved_drafters
    {
        adjusted.draft_source = DraftSourceMode::Default;
        adjusted.saved_drafter = None;
        adjusted.saved_drafters.clear();
        adjusted.drafter.clear();
        adjusted.drafter_kind.clear();
        adjusted.draft_auto = false;
    }
    if adjusted.vision_source == base_form.vision_source && adjusted.mmproj == base_form.mmproj {
        adjusted.vision_source = VisionSourceMode::Default;
        adjusted.mmproj.clear();
    }
    if adjusted.lora == base_form.lora {
        adjusted.lora.clear();
    }
    build_load_want(target_model, &adjusted, true)
}

/// Per-category dirty change counts comparing `current` against `base` (or defaults).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FormDiffCounts {
    pub general: usize,
    pub spec: usize,
    pub vision: usize,
    pub lora: usize,
}

impl FormDiffCounts {
    pub fn total(self) -> usize {
        self.general + self.spec + self.vision + self.lora
    }
}

pub fn count_form_changes(base: Option<&LoadWant>, current: &LoadFormState) -> FormDiffCounts {
    let default_want = build_load_want("", &LoadFormState::default(), false);
    let before = base.unwrap_or(&default_want);
    let after = build_load_want(&before.model, current, base.is_some());

    let mut diff = FormDiffCounts::default();
    if before.ctx != after.ctx {
        diff.general += 1;
    }
    let norm_kv = |v: Option<&str>| match v {
        Some("16") => "16",
        Some("fp8") => "fp8",
        Some("nvfp4") => "nvfp4",
        _ => "auto",
    };
    if norm_kv(before.kv.as_deref()) != norm_kv(after.kv.as_deref()) {
        diff.general += 1;
    }
    let norm_f64 = |v: Option<AutoOrF64>| match v {
        Some(AutoOrF64::Value(x)) => Some((x * 1000.0).round() as i64),
        _ => None,
    };
    let norm_u32 = |v: Option<AutoOrU32>| match v {
        Some(AutoOrU32::Value(x)) => Some(x),
        _ => None,
    };
    if norm_f64(before.kv_ram) != norm_f64(after.kv_ram) {
        diff.general += 1;
    }
    if norm_u32(before.kv_gpu) != norm_u32(after.kv_gpu) {
        diff.general += 1;
    }
    if norm_f64(before.vram_reserve) != norm_f64(after.vram_reserve) {
        diff.general += 1;
    }
    if norm_f64(before.ram_reserve) != norm_f64(after.ram_reserve) {
        diff.general += 1;
    }
    if before.name.as_deref().unwrap_or("") != after.name.as_deref().unwrap_or("") {
        diff.general += 1;
    }

    if (before.speculative != Some(false)) != (after.speculative != Some(false)) {
        diff.spec += 1;
    }
    if before.drafter.as_deref().unwrap_or("") != after.drafter.as_deref().unwrap_or("")
        || before.drafters != after.drafters
    {
        diff.spec += 1;
    }
    if before.width != after.width {
        diff.spec += 1;
    }
    if before.draft_head.as_deref().unwrap_or("") != after.draft_head.as_deref().unwrap_or("") {
        diff.spec += 1;
    }
    if norm_draft_weights(before.draft_weights.as_deref())
        != norm_draft_weights(after.draft_weights.as_deref())
    {
        diff.spec += 1;
    }
    if (before.lookup != Some(false)) != (after.lookup != Some(false)) {
        diff.spec += 1;
    }
    if before.draft_trees != after.draft_trees {
        diff.spec += 1;
    }

    let b_vis = before.vision != Some(false);
    let a_vis = after.vision != Some(false);
    if b_vis != a_vis {
        diff.vision += 1;
    }
    let b_mm = if b_vis {
        before.mmproj.as_deref().unwrap_or("")
    } else {
        ""
    };
    let a_mm = if a_vis {
        after.mmproj.as_deref().unwrap_or("")
    } else {
        ""
    };
    if b_mm != a_mm {
        diff.vision += 1;
    }
    if norm_vision_device(before.vision_device.as_deref())
        != norm_vision_device(after.vision_device.as_deref())
    {
        diff.vision += 1;
    }
    if norm_vision_quant(before.vision_quant.as_deref())
        != norm_vision_quant(after.vision_quant.as_deref())
    {
        diff.vision += 1;
    }
    if before.vision_max_tokens.filter(|&n| n > 0) != after.vision_max_tokens.filter(|&n| n > 0) {
        diff.vision += 1;
    }

    if before.lora.as_deref().unwrap_or("") != after.lora.as_deref().unwrap_or("") {
        diff.lora += 1;
    }

    diff
}

/// Extracts an explicit non-default port from a server URL (`http://host:9000` -> `Some(9000)`).
pub fn extract_port(server_url: &str) -> Option<u16> {
    let lower = server_url.trim().to_ascii_lowercase();
    let (default_port, rest) = if let Some(r) = lower.strip_prefix("https://") {
        (443u16, r)
    } else if let Some(r) = lower.strip_prefix("http://") {
        (80u16, r)
    } else {
        (80u16, lower.as_str())
    };
    let authority = rest.split('/').next().unwrap_or("");
    let port_str = if authority.starts_with('[') {
        authority.split("]:").nth(1)
    } else {
        authority.rsplit_once(':').map(|(_, p)| p)
    };
    match port_str.and_then(|p| p.parse::<u16>().ok()) {
        Some(p) => Some(p),
        None if !authority.is_empty() => Some(default_port),
        None => None,
    }
}

fn win32_native_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in s.chars() {
        match ch {
            '\\' => backslashes += 1,
            '"' => {
                for _ in 0..(backslashes * 2 + 1) {
                    out.push('\\');
                }
                out.push('"');
                backslashes = 0;
            }
            other => {
                for _ in 0..backslashes {
                    out.push('\\');
                }
                backslashes = 0;
                out.push(other);
            }
        }
    }
    for _ in 0..(backslashes * 2) {
        out.push('\\');
    }
    out.push('"');
    out
}

/// Generates a reproducible `flyx serve ...` CLI command matching `model.js::commandOf`.
pub fn build_cli_command(
    want: &LoadWant,
    extra: &ExtraCliOptions,
    shell: ShellKind,
    server_url: &str,
) -> String {
    let ps = shell == ShellKind::PowerShell;

    let mut string_args: Vec<&str> = Vec::new();
    if !want.model.is_empty() {
        string_args.push(&want.model);
    }
    if let Some(ref n) = want.name {
        string_args.push(n);
    }
    if let Some(ref m) = want.mmproj {
        string_args.push(m);
    }
    if let Some(ref l) = want.lora {
        string_args.push(l);
    }
    for d in &want.drafters {
        string_args.push(d);
    }
    for s in &want.shards {
        string_args.push(s);
    }
    let ctk = extra.chat_template_kwargs.trim();
    if !ctk.is_empty() {
        string_args.push(ctk);
    }

    let needs_native = ps
        && string_args.iter().any(|s| {
            s.contains('"') || (s.chars().any(char::is_whitespace) && s.ends_with('\\'))
        });

    let quote = |s: &str| -> String {
        if needs_native {
            win32_native_quote(s)
        } else if ps {
            ps_arg(s)
        } else {
            sh_arg(s)
        }
    };

    let mut parts: Vec<String> = Vec::new();
    parts.push(if want.model.trim().is_empty() {
        "MODEL".to_owned()
    } else {
        quote(want.model.trim())
    });

    for shard in &want.shards {
        if !shard.trim().is_empty() {
            parts.push(format!("--shard {}", quote(shard.trim())));
        }
    }

    match &want.ctx {
        Some(CtxSetting::Max) => parts.push("--ctx max".to_owned()),
        Some(CtxSetting::Tokens(n)) if *n > 0 => parts.push(format!("--ctx {n}")),
        _ => {}
    }

    if let Some(kv) = want.kv.as_deref()
        && !kv.is_empty()
        && kv != "auto"
    {
        parts.push(format!("--kv {kv}"));
    }

    if let Some(AutoOrF64::Value(v)) = want.kv_ram {
        parts.push(format!("--kv-ram {}", format_clean_f64(v)));
    }

    if let Some(AutoOrU32::Value(n)) = want.kv_gpu {
        parts.push(format!("--kv-gpu {n}"));
    }

    let kv_method = extra.kv_method.trim();
    if matches!(kv_method, "exact" | "strata") {
        parts.push(format!("--kv-method {kv_method}"));
    }

    if let Some(AutoOrF64::Value(v)) = want.vram_reserve {
        parts.push(format!("--vram-reserve {}", format_clean_f64(v)));
    }

    if let Some(AutoOrF64::Value(v)) = want.ram_reserve {
        parts.push(format!("--ram-reserve {}", format_clean_f64(v)));
    }

    if let Some(prefer) = want.prefer.as_deref()
        && !prefer.is_empty()
    {
        parts.push(format!("--prefer {prefer}"));
    }

    if want.speculative == Some(false) {
        parts.push("--no-spec".to_owned());
    }
    if let Some(dr) = want.drafter.as_deref()
        && !dr.is_empty()
    {
        parts.push(format!("--drafter {dr}"));
    }
    for d in &want.drafters {
        if !d.trim().is_empty() {
            parts.push(format!("--drafter-file {}", quote(d.trim())));
        }
    }
    if let Some(w) = want.width {
        parts.push(format!("--width {w}"));
    }
    if want.draft_trees == Some(true) {
        parts.push("--draft-trees".to_owned());
    } else if want.draft_trees == Some(false) {
        parts.push("--no-draft-trees".to_owned());
    }
    if want.lookup == Some(false) {
        parts.push("--no-lookup".to_owned());
    }
    if let Some(head) = want.draft_head.as_deref()
        && !head.is_empty()
    {
        parts.push(format!("--backend-opt draft_head={head}"));
    }
    if let Some(weights) = want.draft_weights.as_deref()
        && !weights.is_empty()
    {
        parts.push(format!("--backend-opt draft_weights={weights}"));
    }

    if let Some(lora) = want.lora.as_deref()
        && !lora.trim().is_empty()
    {
        parts.push(format!("--lora {}", quote(lora.trim())));
    }

    let vision_on = want.vision != Some(false);
    if !vision_on {
        parts.push("--no-vision".to_owned());
    }
    if let Some(mm) = want.mmproj.as_deref()
        && !mm.trim().is_empty()
    {
        parts.push(format!("--mmproj {}", quote(mm.trim())));
    }
    if vision_on {
        if let Some(dev) = want.vision_device.as_deref()
            && !dev.is_empty()
            && dev != "disk"
        {
            parts.push(format!("--vision-device {dev}"));
        }
        if let Some(q) = want.vision_quant.as_deref()
            && !q.is_empty()
            && q != "q8"
        {
            parts.push(format!("--vision-quant {q}"));
        }
        if let Some(max_tok) = want.vision_max_tokens
            && max_tok > 0
        {
            parts.push(format!("--vision-max-tokens {max_tok}"));
        }
    }

    let profile = extra.sampling_profile.trim();
    if matches!(profile, "thinking" | "thinking_coding") {
        parts.push(format!("--sampling-profile {profile}"));
    }
    if !ctk.is_empty() {
        parts.push(format!("--chat-template-kwargs {}", quote(ctk)));
    }
    let backend = extra.backend.trim();
    if matches!(backend, "cuda" | "cpu_ref") {
        parts.push(format!("--backend {backend}"));
    }
    for token in extra
        .backend_opts
        .split([',', ' ', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        parts.push(format!("--backend-opt {}", quote(token)));
    }

    if let Some(name) = want.name.as_deref()
        && !name.trim().is_empty()
    {
        parts.push(format!("--name {}", quote(name.trim())));
    }

    if let Some(port) = extract_port(server_url)
        && port != 8080
    {
        parts.push(format!("--port {port}"));
    }

    if needs_native {
        return format!(
            "Start-Process flyx -NoNewWindow -Wait -ArgumentList {}",
            ps_quote(&format!("serve {}", parts.join(" ")))
        );
    }

    let continuation = if ps { " `\n    " } else { " \\\n    " };
    let mut out = format!("flyx serve {}", parts[0]);
    for part in &parts[1..] {
        let line_len = out
            .rfind('\n')
            .map_or(out.len(), |idx| out.len().saturating_sub(idx + 1));
        if line_len + part.len() > 60 {
            out.push_str(continuation);
        } else {
            out.push(' ');
        }
        out.push_str(part);
    }
    out
}

fn model_budget(tm: &TelemetrySnapshot) -> Option<(u64, Option<u64>)> {
    if let Some(budget) = tm.memory.ledger_budget.filter(|&b| b > 0) {
        return Some((budget, tm.memory.device_reserve));
    }
    let dev = tm.device.as_ref()?;
    let total = dev.mem_total.filter(|&t| t > 0)?;
    let used = dev.mem_used?;
    let reserve = tm.memory.device_reserve?;
    Some((total.saturating_sub(used).saturating_sub(reserve), Some(reserve)))
}

fn is_served_entry(
    entry_name: &str,
    entry_path: Option<&str>,
    tm: Option<&TelemetrySnapshot>,
    win_paths: bool,
) -> bool {
    let Some(tm) = tm else {
        return false;
    };
    if !tm.model.loaded || tm.model.id.as_deref().is_none_or(str::is_empty) {
        return false;
    }
    if let (Some(loaded_file), Some(disk)) = (
        tm.load.loaded_file.as_deref().filter(|s| !s.is_empty()),
        entry_path.filter(|s| !s.is_empty()),
    ) {
        return same_path(disk, loaded_file, win_paths);
    }
    tm.load
        .loaded
        .as_ref()
        .is_some_and(|lw| lw.model == entry_name)
}

fn entry_title(m: &LocalModelEntry, cached_all: &[LocalModelEntry], win_paths: bool) -> String {
    if m.source == "hub"
        && let Some(repo) = m.repo.as_deref().filter(|s| !s.is_empty())
    {
        let short = repo.split('/').nth(1).unwrap_or(repo);
        let twin_flyx = m.kind == "flyx"
            && m.quant.is_some()
            && cached_all
                .iter()
                .filter(|x| {
                    x.kind == "flyx"
                        && x.source == "hub"
                        && x.repo == m.repo
                        && x.quant == m.quant
                })
                .count()
                > 1;
        let q = if twin_flyx {
            Some(m.file.as_str()).filter(|s| !s.is_empty())
        } else {
            m.quant.as_deref().filter(|s| !s.is_empty())
        };
        return match q {
            Some(tag) => format!("{short} · {tag}"),
            None => short.to_owned(),
        };
    }
    if !m.file.is_empty() {
        m.file.clone()
    } else if !m.path.is_empty() {
        base_name(&m.path, win_paths).to_owned()
    } else {
        base_name(&m.name, win_paths).to_owned()
    }
}

fn kind_badge_text(m: &LocalModelEntry) -> String {
    match m.kind.as_str() {
        "drafter" => m
            .drafter_kind
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|k| drafter_label(k).to_owned())
            .unwrap_or_else(|| "drafter".to_owned()),
        "mmproj" => "mmproj".to_owned(),
        "lora" => "LoRA".to_owned(),
        "flyx" => ".flyx".to_owned(),
        _ => "GGUF".to_owned(),
    }
}

fn entry_icon(m: &LocalModelEntry) -> IconName {
    match m.kind.as_str() {
        "drafter" => IconName::Zap,
        "mmproj" => IconName::Image,
        "lora" => IconName::Sparkle,
        _ => IconName::Layers,
    }
}

fn infer_format_tag(path_or_name: &str) -> Option<&'static str> {
    let lower = path_or_name.to_ascii_lowercase();
    if lower.ends_with(".flyx") {
        Some(".flyx")
    } else if lower.ends_with(".gguf") {
        Some("GGUF")
    } else {
        None
    }
}

fn infer_quant_tag(spec: &str) -> Option<&str> {
    let before_rev = spec.split('@').next().unwrap_or(spec);
    let (_, quant) = before_rev.split_once(':')?;
    if quant.is_empty() || quant.contains(['/', '\\']) {
        None
    } else {
        Some(quant)
    }
}

// ============================================================================
// Top-Level Page Entrypoint
// ============================================================================

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let mut local = LOCAL_UI
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default();

    poll_file_dialogs(ui, state, &mut local);
    sync_state(state, &mut local);

    let palette = FlyxPalette::from_ui(ui);

    ui.column().w_fill().gap(14).children(|ui| {
        // 1. First-visit dismissible hint banner
        render_model_hint_banner(ui, state, palette);

        // 2. Active / Served Model Card (always visible at top)
        render_active_model_card(ui, state, &mut local, palette);

        // 3. Full Load Configuration Panel (expandable via Configure toggle)
        if local.configure_open && state.model.gear_modal.is_none() {
            render_load_config_panel(ui, state, &mut local, palette, false);
        }

        // 4. Library Sub-Tab Bar (On this machine | Hugging Face | LoRA)
        render_library_section(ui, state, &mut local, palette);
    });

    // Optional gear modal (used by "Configure last" or model_hub.rs gear triggers)
    render_gear_modal(ui, state, &mut local, palette);

    LOCAL_UI.with(|cell| {
        *cell.borrow_mut() = Some(local);
    });
}

fn poll_file_dialogs(ui: &mut Ui<'_>, state: &mut AppState, local: &mut ModelUiLocal) {
    if let Some(outcome) = ui.file_dialog_outcome(FILE_DIALOG_MODEL) {
        let chosen = match outcome {
            FileDialogOutcome::Chosen(paths) => paths.first().cloned(),
            _ => None,
        };
        if let Some(path) = chosen {
            let s = path.to_string_lossy().into_owned();
            local.model_path_input = s.clone();
            state.model.selected_local_path = Some(s);
            local.configure_open = true;
        }
    }

    if let Some(outcome) = ui.file_dialog_outcome(FILE_DIALOG_FOLDER) {
        match outcome {
            FileDialogOutcome::Chosen(paths) => {
                if let Some(path) = paths.first().cloned() {
                    let folder = path.to_string_lossy().into_owned();
                    let win_paths = state
                        .model
                        .cached
                        .as_ref()
                        .map_or(cfg!(windows), |c| c.win_paths);
                    if !state.folders.iter().any(|f| same_path(f, &folder, win_paths)) {
                        state.folders.push(folder.clone());
                        state.persist_store();
                    }
                    open_dir_path(state, folder);
                    ui.toast("Folder added").success();
                }
            }
            FileDialogOutcome::Unavailable => {
                // Fall back to server-side native folder picker (POST /v1/hub/dir).
                state.model.picking_dir = true;
                state.send_cmd(WorkerCommand::PickHubDir {
                    title: Some("Choose a model folder".to_owned()),
                    start: (!state.model.dir_path_input.trim().is_empty())
                        .then(|| state.model.dir_path_input.clone()),
                });
            }
            FileDialogOutcome::Cancelled | _ => {}
        }
    }

    if let Some(outcome) = ui.file_dialog_outcome(FILE_DIALOG_DRAFTER) {
        let chosen = match outcome {
            FileDialogOutcome::Chosen(paths) => paths.first().cloned(),
            _ => None,
        };
        if let Some(path) = chosen {
            let s = path.to_string_lossy().into_owned();
            state.model.form.spec = true;
            state.model.form.draft_source = DraftSourceMode::Custom;
            state.model.form.drafter = s.clone();
            state.model.form.drafter_kind.clear();
            state.model.form.draft_auto = false;
            trigger_drafter_probe(state, local, &s);
        }
    }

    if let Some(outcome) = ui.file_dialog_outcome(FILE_DIALOG_MMPROJ) {
        let chosen = match outcome {
            FileDialogOutcome::Chosen(paths) => paths.first().cloned(),
            _ => None,
        };
        if let Some(path) = chosen {
            let s = path.to_string_lossy().into_owned();
            state.model.form.vision = true;
            state.model.form.vision_source = VisionSourceMode::Custom;
            state.model.form.mmproj = s;
        }
    }

    if let Some(outcome) = ui.file_dialog_outcome(FILE_DIALOG_LORA) {
        let chosen = match outcome {
            FileDialogOutcome::Chosen(paths) => paths.first().cloned(),
            _ => None,
        };
        if let Some(path) = chosen {
            let s = path.to_string_lossy().into_owned();
            attach_lora(state, local, s, String::new());
        }
    }
}

fn sync_state(state: &mut AppState, local: &mut ModelUiLocal) {
    // 1. Initialize & synchronize library sub-tab with persisted `state.model.library_tab`
    if !local.subtab_initialized {
        local.subtab_initialized = true;
        local.subtab = match state.model.library_tab {
            ModelsTab::Local => LibrarySubTab::Local,
            ModelsTab::Hub => LibrarySubTab::Hub,
        };
        local.last_models_tab = Some(state.model.library_tab);
    } else if local.last_models_tab != Some(state.model.library_tab) {
        local.last_models_tab = Some(state.model.library_tab);
        local.subtab = match state.model.library_tab {
            ModelsTab::Local => LibrarySubTab::Local,
            ModelsTab::Hub => LibrarySubTab::Hub,
        };
    }

    // 2. React to external `ModelView` transitions (e.g. from hints or model_hub.rs)
    if local.last_view != Some(state.model.view) {
        let prev = local.last_view;
        local.last_view = Some(state.model.view);
        if prev.is_some() {
            match state.model.view {
                ModelView::Current => local.configure_open = true,
                ModelView::Library => local.configure_open = false,
            }
        }
    }

    // 3. Auto-sync `state.model.form` from `telemetry.load.loaded` when not busy
    let (loaded_want, busy, has_model) = match state.telemetry.as_ref() {
        Some(tm) => {
            let has_id = tm.model.id.as_deref().is_some_and(|s| !s.is_empty());
            let lw = if has_id { tm.load.loaded.clone() } else { None };
            (lw, tm.load.state.is_busy(), has_id)
        }
        None => (None, false, false),
    };

    if !local.configure_initialized && state.telemetry.is_some() {
        local.configure_initialized = true;
        local.configure_open = has_model && state.model.view == ModelView::Current;
    }

    if !busy {
        match loaded_want {
            Some(ref lw) => {
                let key = serde_json::to_string(lw).unwrap_or_default();
                if state.model.synced_loaded_key.as_deref() != Some(key.as_str()) {
                    state.model.form = form_of(lw);
                    state.model.synced_loaded_key = Some(key);
                    local.model_path_input = lw.model.clone();
                    sync_lora_entries_from_form(&state.model.form, &mut local.extra);
                }
            }
            None => {
                if state.model.synced_loaded_key.is_some() {
                    state.model.form = LoadFormState::default();
                    state.model.synced_loaded_key = None;
                    sync_lora_entries_from_form(&state.model.form, &mut local.extra);
                }
            }
        }
    }

    if local.model_path_input.is_empty()
        && let Some(rem) = state
            .telemetry
            .as_ref()
            .and_then(|tm| tm.load.remembered.as_ref())
    {
        local.model_path_input = rem.model.clone();
    }

    // 4. Sync LoRA entries whenever `state.model.form.lora` changed externally
    sync_lora_entries_from_form(&state.model.form, &mut local.extra);

    // 5. Auto-fetch local cached catalog on first open
    if state.model.cached.is_none()
        && !state.model.cached_loading
        && state.model.cached_error.is_none()
        && state.telemetry.is_some()
    {
        state.refresh_cached_models();
    }

    // 6. Auto-open start points or first local folder once catalog arrives
    if !local.dir_initialized
        && state.model.dir_listing.is_none()
        && !state.model.dir_loading
        && let Some(cached) = state.model.cached.as_ref()
    {
        local.dir_initialized = true;
        let initial_dir = state
            .folders
            .first()
            .cloned()
            .or_else(|| cached.dirs.first().cloned())
            .unwrap_or_default();
        open_dir_path(state, initial_dir);
    }

    // 7. Auto-fetch HF LoRAs when LoRA library tab or LoRA settings sub-tab is active
    let lora_visible = local.subtab == LibrarySubTab::Lora
        || (local.configure_open && state.model.settings_tab == ModelSettingsTab::Lora);
    if lora_visible && state.telemetry.is_some() {
        let model_for_lora = active_or_staged_model(state, local);
        let key = if !state.model.lora_base_input.trim().is_empty() {
            format!("base:{}", state.model.lora_base_input.trim())
        } else {
            format!("model:{model_for_lora}")
        };
        if !model_for_lora.is_empty() && local.last_lora_query_key != key {
            local.last_lora_query_key = key;
            fetch_hub_loras(state, &model_for_lora);
        }
    }
}

fn sync_lora_entries_from_form(form: &LoadFormState, extra: &mut ExtraCliOptions) {
    let trimmed = form.lora.trim();
    if trimmed.is_empty() {
        if !extra.lora_entries.is_empty() && extra.lora_entries.len() == 1 {
            extra.lora_entries.clear();
        }
    } else if !extra.lora_entries.iter().any(|e| e.path.trim() == trimmed) {
        extra.lora_entries.insert(
            0,
            LoraAttachment {
                path: trimmed.to_owned(),
                scale: String::new(),
            },
        );
    }
}

fn attach_lora(state: &mut AppState, local: &mut ModelUiLocal, path: String, scale: String) {
    let trimmed = path.trim().to_owned();
    if trimmed.is_empty() {
        return;
    }
    state.model.form.lora = trimmed.clone();
    if let Some(existing) = local
        .extra
        .lora_entries
        .iter_mut()
        .find(|e| e.path.trim() == trimmed)
    {
        if !scale.trim().is_empty() {
            existing.scale = scale.trim().to_owned();
        }
    } else {
        local.extra.lora_entries.insert(
            0,
            LoraAttachment {
                path: trimmed,
                scale: scale.trim().to_owned(),
            },
        );
    }
}

fn active_or_staged_model(state: &AppState, local: &ModelUiLocal) -> String {
    if !local.model_path_input.trim().is_empty() {
        return local.model_path_input.trim().to_owned();
    }
    if let Some(tm) = state.telemetry.as_ref() {
        if let Some(lw) = tm.load.loaded.as_ref()
            && !lw.model.is_empty()
        {
            return lw.model.clone();
        }
        if let Some(rem) = tm.load.remembered.as_ref()
            && !rem.model.is_empty()
        {
            return rem.model.clone();
        }
    }
    String::new()
}

fn open_dir_path(state: &mut AppState, path: String) {
    let seq = state.next_request_seq();
    state.model.dir_seq = seq;
    state.model.dir_loading = true;
    state.model.dir_error = None;
    state.model.dir_path_input = path.clone();
    state.send_cmd(WorkerCommand::HubDir { seq, path });
}

fn trigger_drafter_probe(state: &mut AppState, local: &mut ModelUiLocal, name: &str) {
    let trimmed = name.trim();
    if trimmed.is_empty() || local.last_drafter_probed == trimmed {
        return;
    }
    local.last_drafter_probed = trimmed.to_owned();
    let seq = state.next_request_seq();
    state.model.drafter_probe_seq = seq;
    state.model.drafter_probing = true;
    state.send_cmd(WorkerCommand::HubDrafterProbe {
        seq,
        name: trimmed.to_owned(),
    });
}

fn fetch_hub_loras(state: &mut AppState, model_name: &str) {
    let seq = state.next_request_seq();
    state.model.lora_seq = seq;
    state.model.lora_loading = true;
    state.model.lora_error = None;
    let base_trimmed = state.model.lora_base_input.trim();
    let (base, model) = if !base_trimmed.is_empty() {
        (Some(base_trimmed.to_owned()), None)
    } else if !model_name.trim().is_empty() {
        (None, Some(model_name.trim().to_owned()))
    } else {
        (None, None)
    };
    state.send_cmd(WorkerCommand::HubLoras {
        seq,
        base,
        model,
        cursor: String::new(),
    });
}

fn dispatch_load_request(state: &mut AppState, want: LoadWant, confirm_if_served: bool) {
    if want.model.trim().is_empty() {
        state.model.action_error = Some("Choose a model first.".to_owned());
        return;
    }
    state.model.action_error = None;
    state.model.last_attempt = Some(want.clone());

    let served = state
        .telemetry
        .as_ref()
        .is_some_and(|tm| tm.model.loaded && tm.model.id.as_deref().is_some_and(|s| !s.is_empty()));

    if served && confirm_if_served {
        state.confirm_action = Some(ConfirmAction::ReloadModel(want));
    } else {
        state.send_cmd(WorkerCommand::LoadModel { want });
    }
}

fn apply_drafter_pick(
    state: &mut AppState,
    local: &mut ModelUiLocal,
    spec: String,
    kind: Option<&str>,
) {
    state.model.form.spec = true;
    state.model.form.draft_source = DraftSourceMode::Custom;
    state.model.form.saved_drafter = None;
    state.model.form.saved_drafters.clear();
    state.model.form.drafter = spec.clone();
    state.model.form.drafter_kind = kind
        .filter(|k| FILE_DRAFTER_KINDS.contains(k))
        .unwrap_or("")
        .to_owned();
    state.model.form.draft_auto = false;
    state.model.settings_tab = ModelSettingsTab::Speculative;
    local.configure_open = true;
    if state.model.form.drafter_kind.is_empty() {
        trigger_drafter_probe(state, local, &spec);
    }
}

fn apply_vision_pick(state: &mut AppState, local: &mut ModelUiLocal, path: String) {
    state.model.form.vision = true;
    state.model.form.vision_source = VisionSourceMode::Custom;
    state.model.form.mmproj = path;
    state.model.settings_tab = ModelSettingsTab::Vision;
    local.configure_open = true;
}

// ============================================================================
// 1. First-Visit Hint Banner
// ============================================================================

fn render_model_hint_banner(ui: &mut Ui<'_>, state: &mut AppState, palette: FlyxPalette) {
    if state.hints_closed.contains(MODEL_HINT_KEY) {
        return;
    }
    let lang = state.lang;
    let mut dismiss = false;

    ui.row()
        .w_fill()
        .px(14)
        .py(10)
        .gap(12)
        .bg(palette.info_bg())
        .border(1, palette.info.alpha(0.28))
        .rounded(8)
        .items_center()
        .children(|ui| {
            ui.icon(IconName::Info).size(18).text_color(palette.info);
            ui.column().w_fill().gap(2).children(|ui| {
                ui.text(t(lang, "Model management & local library"))
                    .font_semibold()
                    .w_fill();
                ui.text(t(
                    lang,
                    "Monitor the active model at top, tune context/KV/speculative/vision/LoRA load options with a live CLI preview, and browse local folders, Hugging Face, or LoRA adapters below.",
                ))
                .text_sm()
                .muted()
                .w_fill();
            });
            if ui
                .button(t(lang, "Dismiss"))
                .ghost()
                .small()
                .icon(IconName::Close)
                .icon_only()
                .tooltip(t(lang, "Dismiss"))
                .clicked()
            {
                dismiss = true;
            }
        });

    if dismiss {
        state.dismiss_hint(MODEL_HINT_KEY.to_owned());
    }
}

// ============================================================================
// 2. Active / Served Model Card (Always visible at top)
// ============================================================================

fn render_active_model_card(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut ModelUiLocal,
    palette: FlyxPalette,
) {
    let lang = state.lang;
    let tm_opt = state.telemetry.clone();
    let cached_models = state
        .model
        .cached
        .as_ref()
        .map(|c| c.models.clone())
        .unwrap_or_default();
    let win_paths = state
        .model
        .cached
        .as_ref()
        .map_or(cfg!(windows), |c| c.win_paths);

    let load = tm_opt
        .as_ref()
        .map(|tm| tm.load.clone())
        .unwrap_or_default();
    let model = tm_opt
        .as_ref()
        .map(|tm| tm.model.clone())
        .unwrap_or_default();
    let busy = load.state.is_busy();
    let model_id = model.id.clone().filter(|s| !s.is_empty());
    let served = model.loaded && model_id.is_some();
    let loaded_want = if model_id.is_some() {
        load.loaded.clone()
    } else {
        None
    };

    let diff_counts = count_form_changes(loaded_want.as_ref(), &state.model.form);
    let dirty_total = diff_counts.total();

    // Deferred actions collected during render to avoid borrow conflicts
    let mut do_cancel_fetch = false;
    let mut do_reload: Option<LoadWant> = None;
    let mut do_unload: Option<String> = None;
    let mut do_open_chat = false;
    let mut do_load_remembered: Option<LoadWant> = None;
    let mut do_configure_remembered: Option<LoadWant> = None;
    let mut do_open_vram: Option<(DeviceMemKind, u64)> = None;
    let mut do_retry: Option<LoadWant> = None;

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(12)
        .children(|ui| {
            // --- Header row: status badge, title, subtitle, quick actions ---
            ui.row()
                .w_fill()
                .justify_between()
                .items_start()
                .gap(12)
                .children(|ui| {
                    ui.column().w_fill().gap(4).children(|ui| {
                        ui.row().gap(8).items_center().children(|ui| {
                            ui.icon(IconName::Layers)
                                .size(18)
                                .text_color(if served {
                                    palette.ok
                                } else if busy {
                                    palette.warn
                                } else if load.state == LoadStateKind::Failed {
                                    palette.bad
                                } else {
                                    palette.muted
                                });

                            match load.state {
                                LoadStateKind::Ready => {
                                    ui.badge(t(lang, "Serving")).success();
                                }
                                LoadStateKind::Fetching => {
                                    ui.badge(t(lang, "Fetching")).warning();
                                }
                                LoadStateKind::Loading => {
                                    ui.badge(t(lang, "Loading")).warning();
                                }
                                LoadStateKind::Failed => {
                                    ui.badge(t(lang, "Failed")).danger();
                                }
                                LoadStateKind::None => {
                                    if served {
                                        ui.badge(t(lang, "Serving")).success();
                                    } else {
                                        ui.badge(t(lang, "Nothing loaded"));
                                    }
                                }
                            }

                            if let Some(ref lw) = loaded_want {
                                if let Some(fmt_tag) = load
                                    .loaded_file
                                    .as_deref()
                                    .and_then(infer_format_tag)
                                    .or_else(|| infer_format_tag(&lw.model))
                                {
                                    ui.badge(fmt_tag);
                                }
                                if let Some(q) = infer_quant_tag(&lw.model) {
                                    ui.badge(q);
                                }
                            }
                            if let Some(ref fmt) = model.chat_format
                                && !fmt.is_empty()
                            {
                                ui.badge(fmt);
                            }
                        });

                        let headline = if busy {
                            load.target
                                .clone()
                                .filter(|s| !s.is_empty())
                                .unwrap_or_else(|| t(lang, "Loading model…").into_owned())
                        } else if let Some(ref id) = model_id {
                            id.clone()
                        } else {
                            t(lang, "No model loaded").into_owned()
                        };
                        ui.heading(&headline).w_fill();

                        if !busy {
                            if let Some(ref lw) = loaded_want
                                && model_id.as_deref() != Some(lw.model.as_str())
                            {
                                ui.text(&lw.model).text_sm().mono().muted().w_fill();
                            } else if let Some(ref lf) = load.loaded_file
                                && !lf.is_empty()
                                && served
                            {
                                ui.text(lf).text_sm().mono().muted().truncate().w_fill();
                            } else if !served {
                                ui.text(t(
                                    lang,
                                    "Pick a model below from this machine or Hugging Face, or open Configure to load a file path.",
                                ))
                                .text_sm()
                                .muted()
                                .w_fill();
                            }
                        }
                    });

                    // Quick action buttons
                    ui.row().gap(6).items_center().children(|ui| {
                        if load.state == LoadStateKind::Fetching
                            && ui
                                .button(t(lang, "Cancel"))
                                .danger()
                                .small()
                                .icon(IconName::Stop)
                                .clicked()
                        {
                            do_cancel_fetch = true;
                        }

                        if served && !busy {
                            if ui
                                .button(t(lang, "Open Chat"))
                                .outline()
                                .small()
                                .icon(IconName::MessageSquare)
                                .clicked()
                            {
                                do_open_chat = true;
                            }

                            if let Some(ref lw) = loaded_want {
                                let reload_label = if dirty_total > 0 {
                                    format!("{} ({dirty_total})", t(lang, "Reload"))
                                } else {
                                    t(lang, "Reload").into_owned()
                                };
                                let reload_btn = if dirty_total > 0 {
                                    ui.button(reload_label)
                                        .primary()
                                        .small()
                                        .icon(IconName::Refresh)
                                } else {
                                    ui.button(reload_label)
                                        .outline()
                                        .small()
                                        .icon(IconName::Refresh)
                                };
                                if reload_btn.clicked() {
                                    let target_model = if !local.model_path_input.trim().is_empty()
                                    {
                                        local.model_path_input.trim()
                                    } else {
                                        lw.model.as_str()
                                    };
                                    let want = if dirty_total > 0 || target_model != lw.model {
                                        build_load_want_for_target(
                                            target_model,
                                            Some(lw),
                                            &state.model.form,
                                        )
                                    } else {
                                        lw.clone()
                                    };
                                    do_reload = Some(want);
                                }
                            }

                            if let Some(ref id) = model_id
                                && ui
                                    .button(t(lang, "Unload"))
                                    .danger()
                                    .small()
                                    .icon(IconName::Power)
                                    .clicked()
                            {
                                do_unload = Some(id.clone());
                            }
                        }

                        let cfg_label = if local.configure_open {
                            t(lang, "Hide config")
                        } else {
                            t(lang, "Configure")
                        };
                        let cfg_btn = if local.configure_open {
                            ui.button(cfg_label)
                                .primary()
                                .small()
                                .icon(IconName::Settings)
                        } else {
                            ui.button(cfg_label)
                                .outline()
                                .small()
                                .icon(IconName::Settings)
                        };
                        if cfg_btn.clicked() {
                            local.configure_open = !local.configure_open;
                        }
                    });
                });

            // --- Live Fetching / Loading Progress Bar ---
            if busy {
                ui.column()
                    .w_fill()
                    .p(12)
                    .gap(6)
                    .bg(palette.bg)
                    .border(1, palette.border)
                    .rounded(6)
                    .children(|ui| {
                        if load.state == LoadStateKind::Fetching {
                            if let Some(ref prog) = load.progress
                                && prog.total > 0
                            {
                                let frac = (prog.done as f64 / prog.total as f64).clamp(0.0, 1.0);
                                let pct = (frac * 100.0).round() as u32;
                                ui.progress(Some(frac)).w_fill();

                                let mut parts = vec![format!(
                                    "{}  ·  {} / {} GB ({pct}%)",
                                    if prog.file.is_empty() {
                                        "Downloading"
                                    } else {
                                        prog.file.as_str()
                                    },
                                    gb(prog.done),
                                    gb(prog.total)
                                )];
                                if prog.bytes_per_s.is_finite() && prog.bytes_per_s > 0.0 {
                                    parts.push(format!(
                                        "{} MB/s",
                                        fmt_num(Some(prog.bytes_per_s / 1e6), 1)
                                    ));
                                }
                                if let Some(eta) = fetch_eta_secs(prog) {
                                    parts.push(format!("{} left", secs(Some(eta))));
                                }
                                if prog.checking {
                                    parts.push(t(lang, "checking sha256").into_owned());
                                }
                                if let Some(ref id) = model_id {
                                    parts.push(format!("{id} keeps serving meanwhile"));
                                }
                                ui.text(parts.join("  ·  "))
                                    .text_sm()
                                    .mono()
                                    .muted()
                                    .w_fill();
                            } else {
                                ui.progress(None::<f64>).w_fill();
                                ui.text(t(lang, "Asking Hugging Face which files it needs…"))
                                    .text_sm()
                                    .muted();
                            }
                        } else {
                            ui.progress(None::<f64>).w_fill();
                            let elapsed = secs(load.elapsed_s);
                            ui.text(format!(
                                "{} · {}",
                                t(lang, "Loading onto the GPU"),
                                elapsed
                            ))
                            .text_sm()
                            .mono()
                            .muted();
                        }

                        if !load.notes.is_empty() {
                            for note in &load.notes {
                                ui.text(note).text_sm().muted().w_fill();
                            }
                        }
                    });
            }

            // --- Idle "Load last model again" quick bar ---
            if !served && !busy
                && let Some(ref rem) = load.remembered
            {
                ui.row()
                    .w_fill()
                    .p(10)
                    .gap(10)
                    .bg(palette.bg)
                    .border(1, palette.border)
                    .rounded(6)
                    .items_center()
                    .justify_between()
                    .children(|ui| {
                        ui.row().gap(6).items_center().children(|ui| {
                            ui.text(t(lang, "Loaded last:")).text_sm().muted();
                            ui.text(&rem.model).text_sm().mono().font_semibold();
                        });
                        ui.row().gap(6).items_center().children(|ui| {
                            if ui
                                .button(t(lang, "Load last model again"))
                                .primary()
                                .small()
                                .icon(IconName::Play)
                                .clicked()
                            {
                                do_load_remembered = Some(rem.clone());
                            }
                            if ui
                                .button(t(lang, "Configure last"))
                                .outline()
                                .small()
                                .icon(IconName::Gear)
                                .icon_only()
                                .tooltip(t(lang, "Configure last loaded model"))
                                .clicked()
                            {
                                do_configure_remembered = Some(rem.clone());
                            }
                        });
                    });
            }

            // --- Served Model Details, Memory Breakdown & Active Capability Pills ---
            if served && !busy {
                let matched_cached = cached_models.iter().find(|m| {
                    is_served_entry(
                        &m.name,
                        Some(m.path.as_str()),
                        tm_opt.as_ref(),
                        win_paths,
                    )
                });

                // Metadata facts grid
                ui.grid_cols(4).w_fill().gap(10).children(|ui| {
                    // 1. Backend & Device
                    let dev_str = model
                        .device
                        .as_deref()
                        .map(short_device)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("-");
                    let backend_str = model.backend.as_deref().unwrap_or("");
                    let dev_val = if backend_str.is_empty() {
                        dev_str.to_owned()
                    } else {
                        format!("{dev_str} · {backend_str}")
                    };
                    render_fact_cell(ui, palette, &t(lang, "Device / Backend"), &dev_val, None);

                    // 2. Context & Sessions
                    let ctx_val = model
                        .context
                        .map(|c| fmt_u64(c as u64))
                        .unwrap_or_else(|| "-".to_owned());
                    let sess_sub = model.max_sessions.map(|s| {
                        if let Some(full) = model.full_context_sessions {
                            format!("{s} sessions ({full} full ctx)")
                        } else {
                            format!("{s} sessions")
                        }
                    });
                    render_fact_cell(
                        ui,
                        palette,
                        &t(lang, "Active Context"),
                        &ctx_val,
                        sess_sub.as_deref(),
                    );

                    // 3. KV Cache & Load time
                    let kv_label = match loaded_want.as_ref().and_then(|w| w.kv.as_deref()) {
                        Some("16") => "16-bit",
                        Some("nvfp4") => "NVFP4 (4-bit)",
                        Some("fp8") => "FP8",
                        _ => "auto",
                    };
                    let kv_sub = model.load_s.map(|s| format!("loaded in {}", secs(Some(s))));
                    render_fact_cell(
                        ui,
                        palette,
                        &t(lang, "KV Format"),
                        kv_label,
                        kv_sub.as_deref(),
                    );

                    // 4. File Size / Format / Arch
                    let size_val = matched_cached
                        .filter(|m| m.size > 0)
                        .map(|m| gb_bytes(m.size))
                        .or_else(|| model.memory.clone())
                        .unwrap_or_else(|| "-".to_owned());
                    let fmt_sub = matched_cached.map(|m| {
                        let k = kind_badge_text(m);
                        match m.parts.filter(|&p| p > 1) {
                            Some(p) => format!("{k} · {p} parts"),
                            None => k,
                        }
                    });
                    render_fact_cell(
                        ui,
                        palette,
                        &t(lang, "Model / Memory Mode"),
                        &size_val,
                        fmt_sub.as_deref().or(model.memory.as_deref()),
                    );
                });

                // Resident vs Paged memory breakdown strip
                if let Some(ref tm) = tm_opt {
                    let ledger_used = tm.memory.ledger_used;
                    let ledger_budget = tm.memory.ledger_budget.unwrap_or(0);
                    let host_mapped = tm.memory.host_mapped;
                    let runtime_bytes = tm.memory.runtime.unwrap_or(0);
                    let mem_split = memory_of(tm);

                    ui.column()
                        .w_fill()
                        .p(10)
                        .gap(6)
                        .bg(palette.bg)
                        .border(1, palette.border)
                        .rounded(6)
                        .children(|ui| {
                            ui.row()
                                .w_fill()
                                .justify_between()
                                .items_center()
                                .gap(12)
                                .children(|ui| {
                                    ui.flow().gap(14).items_center().children(|ui| {
                                        let resident_txt = if ledger_budget > 0 {
                                            format!(
                                                "{}: {} / {} GiB",
                                                t(lang, "Resident (GPU)"),
                                                mem(ledger_used),
                                                gib(ledger_budget)
                                            )
                                        } else {
                                            format!(
                                                "{}: {}",
                                                t(lang, "Resident (GPU)"),
                                                mem(ledger_used)
                                            )
                                        };
                                        ui.text(resident_txt)
                                            .text_sm()
                                            .mono()
                                            .font_medium()
                                            .tabular_nums(true);

                                        let paged_txt = if host_mapped > 0 {
                                            format!(
                                                "{}: {}",
                                                t(lang, "Paged / Host"),
                                                mem(host_mapped)
                                            )
                                        } else {
                                            format!("{}: 0 MiB (all resident)", t(lang, "Paged / Host"))
                                        };
                                        ui.text(paged_txt)
                                            .text_sm()
                                            .mono()
                                            .muted()
                                            .tabular_nums(true);

                                        if runtime_bytes > 0 {
                                            ui.text(format!(
                                                "{}: {}",
                                                t(lang, "Runtime"),
                                                mem(runtime_bytes)
                                            ))
                                            .text_sm()
                                            .mono()
                                            .muted()
                                            .tabular_nums(true);
                                        }
                                    });

                                    if ui
                                        .button(t(lang, "Manage VRAM"))
                                        .ghost()
                                        .small()
                                        .icon(IconName::Cpu)
                                        .clicked()
                                    {
                                        do_open_vram = Some((DeviceMemKind::Vram, 0));
                                    }
                                });

                            if let Some(vram) = mem_split.vram {
                                render_mem_bar(ui, palette, vram, 6.0);
                            }
                        });
                }

                // Active capability pills: Drafter, Vision, LoRA, KV badges
                ui.flow().w_fill().gap(8).items_center().children(|ui| {
                    // Drafter pill
                    let mut active_drafters = load.drafters.clone();
                    if let Some(ad) = model.active_drafter() {
                        if ad.contains("mtp")
                            && !active_drafters.iter().any(|d| d.kind == "mtp")
                        {
                            active_drafters.insert(
                                0,
                                ActiveDrafterSource {
                                    kind: "mtp".to_owned(),
                                    from: "model file".to_owned(),
                                    size: None,
                                },
                            );
                        }
                        let mut label = format!("Drafting: {ad}");
                        if let Some(ref dw) = model.draft_weights
                            && !dw.is_empty()
                        {
                            label.push_str(&format!(" · {dw}"));
                        }
                        if let Some(mw) = model.max_width {
                            label.push_str(&format!(" (≤{mw})"));
                        }
                        let tip = active_drafters
                            .iter()
                            .map(|d| {
                                let sz = d
                                    .size
                                    .filter(|&s| s > 0)
                                    .map(|s| format!(" · {} GB", gb(s)))
                                    .unwrap_or_default();
                                format!("{}: {}{}", drafter_label(&d.kind), d.from, sz)
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        let b = ui.badge(label).success().icon(IconName::Zap);
                        if !tip.is_empty() {
                            let _ = b.tooltip(tip);
                        }
                    } else {
                        ui.badge(t(lang, "Drafting: off"));
                    }

                    // Vision pill
                    if model.vision {
                        let vdev = norm_vision_device(model.vision_device.as_deref());
                        let vq = norm_vision_quant(model.vision_quant.as_deref());
                        let mut label = format!("Vision: {vdev} · {vq}");
                        if let Some(mt) = model.vision_max_tokens.filter(|&n| n > 0) {
                            label.push_str(&format!(" · ≤{mt} tok/img"));
                        }
                        let tip = match load.vision_projector.as_ref() {
                            Some(vp) => {
                                let sz = vp
                                    .size
                                    .filter(|&s| s > 0)
                                    .map(|s| format!(" · {} GB", gb(s)))
                                    .unwrap_or_default();
                                format!("{}{}", vp.from, sz)
                            }
                            None => "model file".to_owned(),
                        };
                        ui.badge(label)
                            .primary()
                            .icon(IconName::Image)
                            .tooltip(tip);
                    } else {
                        ui.badge(t(lang, "Vision: off"));
                    }

                    // LoRA pill
                    if let Some(lora_spec) = loaded_want
                        .as_ref()
                        .and_then(|w| w.lora.as_deref())
                        .filter(|s| !s.is_empty())
                    {
                        let short = base_name(trim_trailing_sep(lora_spec, win_paths), win_paths);
                        ui.badge(format!("LoRA: {short}"))
                            .success()
                            .icon(IconName::Sparkle)
                            .tooltip(lora_spec);
                    } else {
                        ui.badge(t(lang, "LoRA: none"));
                    }

                    // KV cache spill pill if non-auto
                    if let Some(ref lw) = loaded_want {
                        if let Some(AutoOrF64::Value(gb_ram)) = lw.kv_ram {
                            ui.badge(format!("KV RAM: {} GB", format_clean_f64(gb_ram)));
                        }
                        if let Some(AutoOrU32::Value(tok_gpu)) = lw.kv_gpu {
                            ui.badge(format!("KV GPU: {}", fmt_u64(tok_gpu as u64)));
                        }
                    }
                });
            }

            // --- VRAM Degradation Banner ---
            let degraded = if !load.degraded.is_empty() {
                &load.degraded
            } else {
                &model.degraded
            };
            if served && !busy && !degraded.is_empty() {
                ui.row()
                    .w_fill()
                    .p(12)
                    .gap(10)
                    .bg(palette.hint_warn_bg())
                    .border(1, palette.warn_line)
                    .rounded(6)
                    .items_center()
                    .justify_between()
                    .children(|ui| {
                        ui.column().w_fill().gap(3).children(|ui| {
                            ui.text(t(lang, "Loaded with VRAM adjustments"))
                                .font_semibold()
                                .text_color(palette.warn);
                            for item in degraded {
                                if !item.detail.is_empty() {
                                    ui.text(t(lang, &item.detail)).text_sm().w_fill();
                                }
                            }
                        });
                        ui.row().gap(6).items_center().children(|ui| {
                            if ui
                                .button(t(lang, "Manage VRAM"))
                                .outline()
                                .small()
                                .clicked()
                            {
                                do_open_vram = Some((DeviceMemKind::Vram, 0));
                            }
                            if let Some(ref lw) = loaded_want
                                && ui
                                    .button(t(lang, "Restore full settings"))
                                    .primary()
                                    .small()
                                    .clicked()
                            {
                                do_reload = Some(lw.clone());
                            }
                        });
                    });
            }

            // --- Context Limit Summary Banner ---
            if served && !busy
                && let Some(summary) = context_limit_summary(&model)
            {
                let cl = model.context_limit.as_ref();
                let mem_kind = cl.and_then(|c| {
                    if c.by == "host" {
                        Some((DeviceMemKind::Ram, c.need_more.unwrap_or(0)))
                    } else if c.by == "gpu" && c.closable {
                        Some((DeviceMemKind::Vram, c.need_more.unwrap_or(0)))
                    } else {
                        None
                    }
                });
                let (bg, border, icon_col) = if summary.short {
                    (palette.hint_warn_bg(), palette.warn_line, palette.warn)
                } else {
                    (palette.bg, palette.border, palette.muted)
                };
                ui.row()
                    .w_fill()
                    .p(10)
                    .gap(10)
                    .bg(bg)
                    .border(1, border)
                    .rounded(6)
                    .items_center()
                    .justify_between()
                    .children(|ui| {
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            ui.icon(IconName::Warning).size(16).text_color(icon_col);
                            ui.text(summary.parts.join(" ")).text_sm().w_fill();
                        });
                        if let Some((kind, need)) = mem_kind {
                            let label = match kind {
                                DeviceMemKind::Ram => t(lang, "Manage RAM"),
                                DeviceMemKind::Vram => t(lang, "Manage VRAM"),
                            };
                            if ui.button(label).outline().small().clicked() {
                                do_open_vram = Some((kind, need));
                            }
                        }
                    });
            }

            // --- Load-Failed / Action Error Banner + VRAM OOM Recovery ---
            let err_text: Option<String> = load
                .error
                .as_deref()
                .filter(|s| !s.is_empty())
                .or(state.model.action_error.as_deref().filter(|s| !s.is_empty()))
                .map(ToOwned::to_owned);

            if let Some(ref raw_err) = err_text {
                let vram_err = !busy && is_vram_error(Some(raw_err.as_str()));
                let need_bytes = parse_vram_needed_bytes(Some(raw_err.as_str()));
                let retry_want = load
                    .target
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|target| {
                        if let Some(last) = state
                            .model
                            .last_attempt
                            .as_ref()
                            .filter(|w| w.model == target)
                        {
                            last.clone()
                        } else if let Some(rem) =
                            load.remembered.as_ref().filter(|w| w.model == target)
                        {
                            rem.clone()
                        } else {
                            LoadWant {
                                model: target.to_owned(),
                                ..Default::default()
                            }
                        }
                    })
                    .or_else(|| load.remembered.clone())
                    .or_else(|| state.model.last_attempt.clone());

                ui.column()
                    .w_fill()
                    .p(12)
                    .gap(10)
                    .bg(palette.hint_bad_bg())
                    .border(1, palette.hint_bad_border())
                    .rounded(6)
                    .children(|ui| {
                        ui.row()
                            .w_fill()
                            .justify_between()
                            .items_center()
                            .gap(10)
                            .children(|ui| {
                                ui.row().w_fill().gap(8).items_start().children(|ui| {
                                    ui.icon(IconName::Alert)
                                        .size(18)
                                        .text_color(palette.bad);
                                    ui.column().w_fill().gap(2).children(|ui| {
                                        let title = match load.fallback.as_deref() {
                                            Some(fb) if !fb.is_empty() => format!(
                                                "{} (reverted to {fb})",
                                                t(lang, "Model load failed")
                                            ),
                                            _ => t(lang, "Model load failed").into_owned(),
                                        };
                                        ui.text(title)
                                            .font_semibold()
                                            .text_color(palette.bad);
                                        ui.text(t_err(lang, raw_err)).text_sm().w_fill();
                                    });
                                });

                                ui.row().gap(6).items_center().children(|ui| {
                                    if vram_err
                                        && ui
                                            .button(t(lang, "Free GPU memory"))
                                            .primary()
                                            .small()
                                            .icon(IconName::Cpu)
                                            .clicked()
                                    {
                                        do_open_vram = Some((DeviceMemKind::Vram, need_bytes));
                                    }
                                    if let Some(ref rw) = retry_want
                                        && ui
                                            .button(t(lang, "Retry loading"))
                                            .outline()
                                            .small()
                                            .icon(IconName::Refresh)
                                            .clicked()
                                    {
                                        do_retry = Some(rw.clone());
                                    }
                                    if vram_err {
                                        let toggle_lbl = if state.model.vram_inline_open {
                                            t(lang, "Hide apps")
                                        } else {
                                            t(lang, "Show apps inline")
                                        };
                                        if ui.button(toggle_lbl).ghost().small().clicked() {
                                            state.model.vram_inline_open =
                                                !state.model.vram_inline_open;
                                            if state.model.vram_inline_open {
                                                state.vram_needed_bytes = need_bytes;
                                                state.refresh_vram_apps(DeviceMemKind::Vram);
                                            }
                                        }
                                    }
                                });
                            });

                        if vram_err && state.model.vram_inline_open {
                            ui.separator();
                            render_vram_apps(ui, state, DeviceMemKind::Vram, false);
                        }
                    });
            }
        });

    // Execute deferred actions
    if do_cancel_fetch {
        state.send_cmd(WorkerCommand::CancelFetch);
    }
    if let Some(want) = do_reload {
        dispatch_load_request(state, want, true);
    }
    if let Some(id) = do_unload {
        state.confirm_action = Some(ConfirmAction::UnloadModel(id));
    }
    if do_open_chat {
        state.switch_tab(Tab::Chat);
    }
    if let Some(rem) = do_load_remembered {
        dispatch_load_request(state, rem, false);
    }
    if let Some(rem) = do_configure_remembered {
        local.gear_stash = Some(state.model.form.clone());
        state.model.form = form_of(&rem);
        local.model_path_input = rem.model;
        state.model.gear_modal = Some(ModelGearMode::Again);
    }
    if let Some((kind, need)) = do_open_vram {
        state.open_vram_modal(kind, need);
    }
    if let Some(want) = do_retry {
        dispatch_load_request(state, want, false);
    }
}

fn render_fact_cell(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    label: &str,
    value: &str,
    sub: Option<&str>,
) {
    ui.column()
        .w_fill()
        .p(10)
        .gap(2)
        .bg(palette.bg)
        .border(1, palette.border)
        .rounded(6)
        .children(|ui| {
            ui.text(label).text_size(11.5).muted();
            ui.text(value)
                .font_semibold()
                .mono()
                .tabular_nums(true)
                .truncate()
                .w_fill();
            if let Some(s) = sub
                && !s.is_empty()
            {
                ui.text(s).text_size(11.0).muted().truncate().w_fill();
            }
        });
}

// ============================================================================
// 3. Full Load Configuration Panel
// ============================================================================

fn render_load_config_panel(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut ModelUiLocal,
    palette: FlyxPalette,
    in_modal: bool,
) {
    let lang = state.lang;
    let tm = state.telemetry.clone();
    let busy = tm.as_ref().is_some_and(|t| t.load.state.is_busy());
    let served = tm
        .as_ref()
        .is_some_and(|t| t.model.loaded && t.model.id.as_deref().is_some_and(|s| !s.is_empty()));
    let loaded_want = tm
        .as_ref()
        .filter(|t| t.model.id.as_deref().is_some_and(|s| !s.is_empty()))
        .and_then(|t| t.load.loaded.clone());
    let base_want = loaded_want
        .as_ref()
        .or_else(|| {
            (state.model.gear_modal == Some(ModelGearMode::Again))
                .then(|| tm.as_ref().and_then(|t| t.load.remembered.as_ref()))
                .flatten()
        });

    let diff = count_form_changes(base_want, &state.model.form);
    let total_changed = diff.total();

    let mut do_reset = false;
    let mut do_load: Option<LoadWant> = None;
    let mut do_probe_drafter: Option<String> = None;
    let mut do_browse_model = false;
    let mut do_browse_drafter = false;
    let mut do_browse_mmproj = false;
    let mut do_browse_lora = false;
    let mut copy_cli_cmd: Option<String> = None;

    let model_name_for_load = active_or_staged_model(state, local);
    let preview_want = build_load_want_for_target(&model_name_for_load, base_want, &state.model.form);
    let cli_preview = build_cli_command(
        &preview_want,
        &local.extra,
        state.model.shell,
        &state.server_url,
    );

    let wrapper = if in_modal {
        ui.column().w_fill().gap(12)
    } else {
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(16)
            .gap(12)
    };

    wrapper.children(|ui| {
        // --- Header ---
        ui.row()
            .w_fill()
            .justify_between()
            .items_center()
            .gap(8)
            .children(|ui| {
                ui.column().w_fill().gap(2).children(|ui| {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.text(t(lang, "Load configuration"))
                            .text_size(15.0)
                            .font_semibold();
                        if total_changed > 0 {
                            ui.badge(format!("{total_changed} changed")).warning();
                        }
                    });
                    ui.text(t(
                        lang,
                        "Configure model source, context, KV cache, speculative decoding, vision, LoRA, and advanced flags.",
                    ))
                    .text_sm()
                    .muted();
                });

                ui.row().gap(6).items_center().children(|ui| {
                    if total_changed > 0
                        && ui
                            .button(t(lang, "Reset"))
                            .ghost()
                            .small()
                            .icon(IconName::Undo)
                            .clicked()
                    {
                        do_reset = true;
                    }
                    if !in_modal {
                        let primary_lbl = if served
                            && loaded_want
                                .as_ref()
                                .is_some_and(|lw| lw.model == model_name_for_load)
                        {
                            t(lang, "Apply & Reload")
                        } else if served {
                            t(lang, "Switch & Load")
                        } else {
                            t(lang, "Load model")
                        };
                        if ui
                            .button(primary_lbl)
                            .primary()
                            .small()
                            .icon(IconName::Play)
                            .disabled(busy || model_name_for_load.is_empty())
                            .clicked()
                        {
                            do_load = Some(preview_want.clone());
                        }
                    }
                });
            });

        // --- Model source / file path input ---
        ui.column().w_fill().gap(4).children(|ui| {
            ui.text(t(lang, "Model path or Hugging Face source"))
                .text_sm()
                .font_medium();
            ui.row().w_fill().gap(8).items_center().children(|ui| {
                ui.text_input(&mut local.model_path_input)
                    .placeholder(t(
                        lang,
                        "org/model:Q4_K_M  or  path/to/model.gguf (.flyx)",
                    ))
                    .mono()
                    .clearable()
                    .w_fill();
                if ui
                    .button(t(lang, "Browse file…"))
                    .outline()
                    .small()
                    .icon(IconName::FolderOpen)
                    .clicked()
                {
                    do_browse_model = true;
                }
            });
        });

        // --- Settings sub-tab bar (General | Speculative | Vision | LoRA) ---
        let tab_items = [
            (
                ModelSettingsTab::General,
                tab_label_with_diff(&t(lang, "Context & KV"), diff.general),
            ),
            (
                ModelSettingsTab::Speculative,
                tab_label_with_diff(&t(lang, "Speculative"), diff.spec),
            ),
            (
                ModelSettingsTab::Vision,
                tab_label_with_diff(&t(lang, "Vision"), diff.vision),
            ),
            (
                ModelSettingsTab::Lora,
                tab_label_with_diff(&t(lang, "LoRA"), diff.lora),
            ),
        ];
        ui.tabs(&mut state.model.settings_tab, &tab_items).line();

        // --- Active settings sub-panel ---
        match state.model.settings_tab {
            ModelSettingsTab::General => {
                render_config_general(ui, state, local, palette);
            }
            ModelSettingsTab::Speculative => {
                render_config_speculative(
                    ui,
                    state,
                    &tm,
                    palette,
                    &mut do_browse_drafter,
                    &mut do_probe_drafter,
                );
            }
            ModelSettingsTab::Vision => {
                render_config_vision(ui, state, &tm, palette, &mut do_browse_mmproj);
            }
            ModelSettingsTab::Lora => {
                render_config_lora(ui, state, local, palette, &mut do_browse_lora);
            }
        }

        // --- Collapsible Advanced Options ---
        ui.collapsible(t(lang, "Advanced options"))
            .open(&mut local.advanced_open)
            .children(|ui| {
                render_config_advanced(ui, state, &mut local.extra, palette);
            });

        ui.separator();

        // --- Live Copyable CLI Command Preview ---
        ui.column().w_fill().gap(6).children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .gap(8)
                .children(|ui| {
                    ui.row().gap(6).items_center().children(|ui| {
                        ui.icon(IconName::Terminal)
                            .size(15)
                            .text_color(palette.muted);
                        ui.text(t(lang, "CLI command preview"))
                            .text_sm()
                            .font_semibold();
                    });
                    ui.row().gap(6).items_center().children(|ui| {
                        ui.segmented(&mut state.model.shell).small().children(|g| {
                            g.item(ShellKind::PowerShell, "PowerShell");
                            g.item(ShellKind::Bash, "Bash / zsh");
                        });
                        if ui
                            .button(t(lang, "Copy"))
                            .outline()
                            .small()
                            .icon(IconName::Copy)
                            .clicked()
                        {
                            copy_cli_cmd = Some(cli_preview.clone());
                        }
                    });
                });

            ui.column()
                .w_fill()
                .p(10)
                .bg(palette.bg)
                .border(1, palette.border)
                .rounded(6)
                .children(|ui| {
                    ui.text(&cli_preview)
                        .mono()
                        .text_sm()
                        .selectable()
                        .w_fill();
                });
        });

        // --- Bottom Load / Apply Footer ---
        if !in_modal {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .gap(8)
                .children(|ui| {
                    ui.text(t(
                        lang,
                        "Auto fields are sized when the model loads from free GPU and host memory.",
                    ))
                    .text_sm()
                    .muted();

                    let primary_lbl = if served
                        && loaded_want
                            .as_ref()
                            .is_some_and(|lw| lw.model == model_name_for_load)
                    {
                        t(lang, "Apply & Reload")
                    } else if served {
                        t(lang, "Switch & Load")
                    } else {
                        t(lang, "Load model")
                    };
                    if ui
                        .button(primary_lbl)
                        .primary()
                        .icon(IconName::Play)
                        .disabled(busy || model_name_for_load.is_empty())
                        .clicked()
                    {
                        do_load = Some(preview_want.clone());
                    }
                });
        }
    });

    if do_reset {
        state.model.form = base_want.map(form_of).unwrap_or_default();
        if let Some(bw) = base_want {
            local.model_path_input = bw.model.clone();
        }
        local.extra = ExtraCliOptions::default();
        sync_lora_entries_from_form(&state.model.form, &mut local.extra);
        state.model.action_error = None;
    }
    if let Some(want) = do_load {
        dispatch_load_request(state, want, true);
    }
    if let Some(name) = do_probe_drafter {
        local.last_drafter_probed.clear();
        trigger_drafter_probe(state, local, &name);
    }
    if do_browse_model {
        ui.show_file_dialog(
            FILE_DIALOG_MODEL,
            FileDialog::open_file()
                .title("Select model file (.gguf or .flyx)")
                .filter("FLYX / GGUF Models", &["gguf", "flyx"]),
        );
    }
    if do_browse_drafter {
        ui.show_file_dialog(
            FILE_DIALOG_DRAFTER,
            FileDialog::open_file()
                .title("Select companion drafter file")
                .filter("Drafters", &["gguf", "flyx", "safetensors"]),
        );
    }
    if do_browse_mmproj {
        ui.show_file_dialog(
            FILE_DIALOG_MMPROJ,
            FileDialog::open_file()
                .title("Select vision projector (mmproj-*.gguf)")
                .filter("Vision Projector", &["gguf"]),
        );
    }
    if do_browse_lora {
        ui.show_file_dialog(
            FILE_DIALOG_LORA,
            FileDialog::open_folder().title("Select PEFT LoRA adapter folder"),
        );
    }
    if let Some(cmd) = copy_cli_cmd {
        ui.copy_text(&cmd);
        ui.toast("Command copied").success();
    }
}

fn tab_label_with_diff(base: &str, diff: usize) -> String {
    if diff > 0 {
        format!("{base} (+{diff})")
    } else {
        base.to_owned()
    }
}

fn render_config_general(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut ModelUiLocal,
    _palette: FlyxPalette,
) {
    let lang = state.lang;

    ui.column().w_fill().gap(12).children(|ui| {
        // Context length presets + custom numeric input
        ui.column().w_fill().gap(6).children(|ui| {
            ui.text(t(lang, "Context length")).text_sm().font_medium();
            ui.flow().w_fill().gap(6).items_center().children(|ui| {
                for &(label, val) in CONTEXT_PRESETS {
                    let active = state.model.form.ctx.trim().eq_ignore_ascii_case(val);
                    let btn = if active {
                        ui.button(label).primary().small()
                    } else {
                        ui.button(label).outline().small()
                    };
                    if btn.clicked() {
                        state.model.form.ctx = val.to_owned();
                    }
                }
                ui.text_input(&mut state.model.form.ctx)
                    .placeholder(t(lang, "auto or tokens"))
                    .mono()
                    .small()
                    .w(140);
            });
            ui.text(t(
                lang,
                "Tokens, \"max\", or empty (auto) for the model's full context or the longest memory holds.",
            ))
            .text_size(11.5)
            .muted();
        });

        // KV cache format, KV RAM spill, KV GPU tokens, KV method
        ui.grid_cols(2).w_fill().gap(12).children(|ui| {
            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "KV cache format")).text_sm().font_medium();
                let kv_opts = [
                    (String::new(), t(lang, "auto").into_owned()),
                    ("fp8".to_owned(), "fp8".to_owned()),
                    (
                        "nvfp4".to_owned(),
                        t(lang, "nvfp4 (4-bit, opt-in)").into_owned(),
                    ),
                    ("16".to_owned(), t(lang, "16-bit").into_owned()),
                ];
                ui.select(&mut state.model.form.kv, &kv_opts).w_fill();
                ui.text(t(
                    lang,
                    "fp8 holds twice the context; nvfp4 is ~0.58x fp8.",
                ))
                .text_size(11.5)
                .muted();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "KV in host RAM (GB)"))
                    .text_sm()
                    .font_medium();
                ui.row().w_fill().gap(6).items_center().children(|ui| {
                    let is_auto = state.model.form.kv_ram.trim().is_empty();
                    let is_zero = state.model.form.kv_ram.trim() == "0";
                    if (if is_auto {
                        ui.button("auto").primary().small()
                    } else {
                        ui.button("auto").outline().small()
                    })
                    .clicked()
                    {
                        state.model.form.kv_ram.clear();
                    }
                    if (if is_zero {
                        ui.button("0").primary().small()
                    } else {
                        ui.button("0").outline().small()
                    })
                    .clicked()
                    {
                        state.model.form.kv_ram = "0".to_owned();
                    }
                    ui.text_input(&mut state.model.form.kv_ram)
                        .placeholder(t(lang, "auto (GB)"))
                        .mono()
                        .small()
                        .w_fill();
                });
                ui.text(t(lang, "Host RAM spill for context beyond GPU VRAM."))
                    .text_size(11.5)
                    .muted();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "KV on GPU (max tokens)"))
                    .text_sm()
                    .font_medium();
                ui.text_input(&mut state.model.form.kv_gpu)
                    .placeholder(t(lang, "as many as fit"))
                    .mono()
                    .small()
                    .w_fill();
                ui.text(t(lang, "Maximum KV token positions kept on the GPU."))
                    .text_size(11.5)
                    .muted();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "KV method (CLI)")).text_sm().font_medium();
                let method_opts = [
                    (String::new(), t(lang, "auto").into_owned()),
                    ("exact".to_owned(), "exact".to_owned()),
                    ("strata".to_owned(), "strata".to_owned()),
                ];
                ui.select(&mut local.extra.kv_method, &method_opts).w_fill();
                ui.text(t(
                    lang,
                    "Attention KV method flag (--kv-method) for CLI startup.",
                ))
                .text_size(11.5)
                .muted();
            });
        });
    });
}

fn render_config_speculative(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    tm: &Option<TelemetrySnapshot>,
    palette: FlyxPalette,
    do_browse_drafter: &mut bool,
    do_probe_drafter: &mut Option<String>,
) {
    let lang = state.lang;
    let spec_off = !state.model.form.spec;

    ui.column().w_fill().gap(12).children(|ui| {
        // Master speculative switch + drafter mode dropdown
        ui.row()
            .w_fill()
            .justify_between()
            .items_center()
            .gap(12)
            .children(|ui| {
                ui.switch(
                    &mut state.model.form.spec,
                    t(lang, "Enable speculative decoding"),
                );

                // Drafter mode selector (`auto`, `none`, `mtp`, `dflash2`, `dflash`, `dspark`, `dspine`, `eagle4`)
                let mut mode_val = if !state.model.form.spec {
                    "none".to_owned()
                } else if state.model.form.drafter_kind.is_empty() {
                    "auto".to_owned()
                } else {
                    state.model.form.drafter_kind.clone()
                };
                let mode_opts = [
                    ("auto".to_owned(), "auto".to_owned()),
                    ("none".to_owned(), "none (plain)".to_owned()),
                    ("mtp".to_owned(), "MTP (mtp)".to_owned()),
                    ("dflash2".to_owned(), "DFlash2 (dflash2)".to_owned()),
                    ("dflash".to_owned(), "DFlash (dflash)".to_owned()),
                    ("dspark".to_owned(), "DSpark (dspark)".to_owned()),
                    ("dspine".to_owned(), "DSpine (dspine)".to_owned()),
                    ("eagle4".to_owned(), "EAGLE-4 (eagle4)".to_owned()),
                ];
                let prev_mode = mode_val.clone();
                ui.row().gap(6).items_center().children(|ui| {
                    ui.text(t(lang, "Drafter mode")).text_sm().muted();
                    ui.select(&mut mode_val, &mode_opts).small().w(180);
                });
                if mode_val != prev_mode {
                    if mode_val == "none" {
                        state.model.form.spec = false;
                        state.model.form.drafter_kind.clear();
                    } else if mode_val == "auto" {
                        state.model.form.spec = true;
                        state.model.form.drafter_kind.clear();
                        state.model.form.draft_auto = false;
                    } else {
                        state.model.form.spec = true;
                        state.model.form.drafter_kind = mode_val;
                        state.model.form.draft_auto = false;
                        if !state.model.form.drafter.trim().is_empty() {
                            state.model.form.draft_source = DraftSourceMode::Custom;
                        }
                    }
                }
            });

        if spec_off {
            ui.text(t(lang, "Plain decoding: one token per step."))
                .text_sm()
                .muted();
            return;
        }

        // Active drafters currently loaded (with status + Remove/Keep controls matching model.js)
        if let Some(tm_ref) = tm.as_ref()
            && tm_ref.model.loaded
            && !tm_ref.load.state.is_busy()
            && !tm_ref.load.drafters.is_empty()
        {
            let mut active_list = tm_ref.load.drafters.clone();
            if let Some(ad) = tm_ref.model.active_drafter()
                && ad.contains("mtp")
                && !active_list.iter().any(|d| d.kind == "mtp")
            {
                active_list.insert(
                    0,
                    ActiveDrafterSource {
                        kind: "mtp".to_owned(),
                        from: "model file".to_owned(),
                        size: None,
                    },
                );
            }
            let pend_want = build_load_want("", &state.model.form, true);
            let keeps_drafter = |d: &ActiveDrafterSource| -> bool {
                if pend_want.speculative == Some(false) {
                    return false;
                }
                let mode_str = pend_want.drafter.as_deref().unwrap_or("");
                let named = |k: &str| {
                    mode_str.is_empty()
                        || mode_str.split('+').any(|m| m == k || m == "all")
                };
                if d.from == "model file" {
                    named("mtp")
                } else {
                    !pend_want.drafters.is_empty() && named(&d.kind)
                }
            };
            let mut drop_other: Option<ActiveDrafterSource> = None;
            let mut restore_loaded_draft = false;

            ui.column()
                .w_fill()
                .p(10)
                .gap(6)
                .bg(palette.bg)
                .border(1, palette.border)
                .rounded(6)
                .children(|ui| {
                    ui.text(t(lang, "Active drafters in served model"))
                        .text_size(12.0)
                        .font_semibold();
                    for (idx, dr) in active_list.iter().enumerate() {
                        let kept = keeps_drafter(dr);
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            if kept {
                                ui.badge(t(lang, "in use")).success();
                            } else {
                                ui.badge(t(lang, "off after reload"));
                            }
                            ui.badge(drafter_label(&dr.kind));
                            let desc = if dr.from == "model file" {
                                t(lang, "the model file's own layer").into_owned()
                            } else {
                                dr.from.clone()
                            };
                            ui.text(desc).text_sm().mono().w_fill().truncate();
                            if let Some(sz) = dr.size.filter(|&s| s > 0) {
                                ui.text(gb_bytes(sz)).text_sm().mono().muted();
                            }
                            if kept && active_list.len() == 2 {
                                let other = &active_list[1 - idx];
                                if (other.from == "model file"
                                    || FILE_DRAFTER_KINDS.contains(&other.kind.as_str()))
                                    && ui.button(t(lang, "Remove")).ghost().small().clicked()
                                {
                                    drop_other = Some(other.clone());
                                }
                            } else if !kept
                                && tm_ref.load.loaded.is_some()
                                && ui.button(t(lang, "Keep")).ghost().small().clicked()
                            {
                                restore_loaded_draft = true;
                            }
                        });
                    }
                    if active_list.len() > 1 {
                        ui.text(t(
                            lang,
                            "Each round, FLYX drafts with whichever of these it expects to be faster.",
                        ))
                        .text_size(11.5)
                        .muted();
                    }
                });

            if let Some(other) = drop_other {
                state.model.form.spec = true;
                state.model.form.saved_drafter = None;
                state.model.form.saved_drafters.clear();
                state.model.form.draft_auto = false;
                if other.from == "model file" {
                    state.model.form.draft_source = DraftSourceMode::Default;
                    state.model.form.drafter.clear();
                    state.model.form.drafter_kind.clear();
                } else {
                    let loaded_files = tm_ref
                        .load
                        .loaded
                        .as_ref()
                        .map(|w| w.drafters.as_slice())
                        .unwrap_or(&[]);
                    let file = if loaded_files.len() == 1 {
                        loaded_files[0].clone()
                    } else {
                        other.from
                    };
                    state.model.form.draft_source = DraftSourceMode::Custom;
                    state.model.form.drafter = file;
                    state.model.form.drafter_kind = other.kind;
                }
            } else if restore_loaded_draft
                && let Some(lw) = tm_ref.load.loaded.as_ref()
            {
                let restored = form_of(lw);
                state.model.form.spec = restored.spec;
                state.model.form.draft_source = restored.draft_source;
                state.model.form.saved_drafter = restored.saved_drafter;
                state.model.form.saved_drafters = restored.saved_drafters;
                state.model.form.drafter = restored.drafter;
                state.model.form.drafter_kind = restored.drafter_kind;
                state.model.form.draft_auto = restored.draft_auto;
            }
        }

        // Companion drafter file input + Browse + Probe + Clear
        ui.column().w_fill().gap(4).children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.text(t(lang, "Companion drafter file or Hugging Face repo"))
                        .text_sm()
                        .font_medium();
                    ui.row().gap(6).items_center().children(|ui| {
                        if state.model.drafter_probing {
                            ui.spinner().size(13);
                            ui.text(t(lang, "Probing…")).text_size(11.5).muted();
                        } else if !state.model.form.drafter.trim().is_empty() {
                            let tag = if is_hub_spec(&state.model.form.drafter) {
                                "Hugging Face"
                            } else {
                                "Local file"
                            };
                            ui.badge(tag);
                        }
                    });
                });

            let prev_drafter = state.model.form.drafter.clone();
            let mut auto_probe_trigger = false;
            ui.row().w_fill().gap(6).items_center().children(|ui| {
                let dr_resp = ui
                    .text_input(&mut state.model.form.drafter)
                    .placeholder(t(
                        lang,
                        "org/drafter-repo  or  path/to/drafter.gguf (empty = model default)",
                    ))
                    .mono()
                    .small()
                    .w_fill()
                    .response();
                if dr_resp.submitted() || dr_resp.lost_focus() {
                    auto_probe_trigger = true;
                }
                if ui
                    .button(t(lang, "Browse…"))
                    .outline()
                    .small()
                    .icon(IconName::FolderOpen)
                    .clicked()
                {
                    *do_browse_drafter = true;
                }
                if ui
                    .button(t(lang, "Probe"))
                    .outline()
                    .small()
                    .icon(IconName::Search)
                    .disabled(
                        state.model.form.drafter.trim().is_empty() || state.model.drafter_probing,
                    )
                    .clicked()
                {
                    *do_probe_drafter = Some(state.model.form.drafter.trim().to_owned());
                }
                if !state.model.form.drafter.is_empty()
                    && ui
                        .button(t(lang, "Clear"))
                        .ghost()
                        .small()
                        .icon(IconName::Close)
                        .icon_only()
                        .tooltip(t(lang, "Clear companion drafter"))
                        .clicked()
                {
                    state.model.form.drafter.clear();
                    state.model.form.drafter_kind.clear();
                    state.model.form.draft_source = DraftSourceMode::Default;
                    state.model.form.draft_auto = false;
                }
            });
            if state.model.form.drafter != prev_drafter {
                if state.model.form.drafter.trim().is_empty() {
                    state.model.form.draft_source = DraftSourceMode::Default;
                } else {
                    state.model.form.draft_source = DraftSourceMode::Custom;
                    state.model.form.drafter_kind.clear();
                    state.model.form.draft_auto = false;
                }
            }
            if auto_probe_trigger
                && do_probe_drafter.is_none()
                && !state.model.form.drafter.trim().is_empty()
                && state.model.form.drafter_kind.is_empty()
                && !state.model.form.draft_auto
                && !state.model.drafter_probing
            {
                *do_probe_drafter = Some(state.model.form.drafter.trim().to_owned());
            }
        });

        // Suggested verified drafters (from telemetry.load.suggested or repo_files.known_drafters)
        let mut suggested: Vec<KnownDrafter> = tm
            .as_ref()
            .map(|t| t.load.suggested.clone())
            .unwrap_or_default();
        if suggested.is_empty()
            && let Some(rf) = state.model.repo_files.as_ref()
        {
            suggested = rf.known_drafters.clone();
        }
        if !suggested.is_empty() {
            ui.column().w_fill().gap(6).children(|ui| {
                ui.text(t(lang, "Verified drafters for this model"))
                    .text_sm()
                    .font_medium();
                ui.flow().w_fill().gap(6).children(|ui| {
                    for k in &suggested {
                        let selected = state.model.form.draft_source == DraftSourceMode::Custom
                            && state.model.form.drafter.trim() == k.repo;
                        let speed = k
                            .tok_s
                            .map(|s| format!(" · {} tok/s", s.round() as u64))
                            .unwrap_or_default();
                        let label = format!("{} · {}{}", drafter_label(&k.kind), k.repo, speed);
                        let btn = if selected {
                            ui.button(label).primary().small().icon(IconName::Zap)
                        } else {
                            ui.button(label).outline().small().icon(IconName::Zap)
                        };
                        if btn.clicked() {
                            state.model.form.spec = true;
                            state.model.form.draft_source = DraftSourceMode::Custom;
                            state.model.form.drafter = k.repo.clone();
                            state.model.form.drafter_kind = k.kind.clone();
                            state.model.form.draft_auto = false;
                        }
                    }
                });
            });
        }

        // Draft width, draft trees, draft head, drafter weights, lookup
        ui.grid_cols(2).w_fill().gap(12).children(|ui| {
            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "Draft width (tokens / round)"))
                    .text_sm()
                    .font_medium();
                ui.flow().w_fill().gap(4).items_center().children(|ui| {
                    for &(val, label) in DRAFT_WIDTH_PRESETS {
                        let active = state.model.form.width.trim() == val;
                        let btn = if active {
                            ui.button(label).primary().small()
                        } else {
                            ui.button(label).outline().small()
                        };
                        if btn.clicked() {
                            state.model.form.width = val.to_owned();
                        }
                    }
                    ui.text_input(&mut state.model.form.width)
                        .placeholder("auto")
                        .mono()
                        .small()
                        .w(72);
                });
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "Draft trees (--draft-trees)"))
                    .text_sm()
                    .font_medium();
                let tree_opts = [
                    (String::new(), t(lang, "Default").into_owned()),
                    ("on".to_owned(), t(lang, "On (--draft-trees)").into_owned()),
                    (
                        "off".to_owned(),
                        t(lang, "Off (--no-draft-trees)").into_owned(),
                    ),
                ];
                ui.select(&mut state.model.form.draft_trees, &tree_opts)
                    .w_fill();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "Draft head")).text_sm().font_medium();
                let head_opts = [
                    (
                        String::new(),
                        t(lang, "1-bit pick (default)").into_owned(),
                    ),
                    ("full".to_owned(), t(lang, "Full head").into_owned()),
                ];
                ui.select(&mut state.model.form.draft_head, &head_opts)
                    .w_fill();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "Drafter weights")).text_sm().font_medium();
                let weight_opts = [
                    (String::new(), t(lang, "Auto (default)").into_owned()),
                    ("nvfp4".to_owned(), "NVFP4 (4-bit)".to_owned()),
                    ("q8".to_owned(), "Q8_0 (8-bit)".to_owned()),
                    ("exact".to_owned(), t(lang, "Exact").into_owned()),
                ];
                ui.select(&mut state.model.form.draft_weights, &weight_opts)
                    .w_fill();
            });
        });

        ui.switch(
            &mut state.model.form.lookup,
            t(lang, "Draft from repeated text (n-gram lookup)"),
        );
    });
}

fn render_config_vision(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    tm: &Option<TelemetrySnapshot>,
    palette: FlyxPalette,
    do_browse_mmproj: &mut bool,
) {
    let lang = state.lang;
    let vis_off = !state.model.form.vision;

    ui.column().w_fill().gap(12).children(|ui| {
        ui.switch(
            &mut state.model.form.vision,
            t(lang, "Enable vision encoder (multimodal)"),
        );

        if vis_off {
            ui.text(t(lang, "Vision disabled: text-only decoding."))
                .text_sm()
                .muted();
            return;
        }

        if let Some(tm_ref) = tm.as_ref()
            && tm_ref.model.loaded
            && tm_ref.model.vision
        {
            let from = tm_ref
                .load
                .vision_projector
                .as_ref()
                .map(|v| v.from.as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("model file");
            ui.row()
                .w_fill()
                .p(8)
                .gap(8)
                .bg(palette.bg)
                .border(1, palette.border)
                .rounded(6)
                .items_center()
                .children(|ui| {
                    ui.badge(t(lang, "in use")).success();
                    ui.text(from).text_sm().mono().w_fill().truncate();
                });
        }

        // mmproj path input
        ui.column().w_fill().gap(4).children(|ui| {
            ui.text(t(lang, "Vision projector (mmproj path)"))
                .text_sm()
                .font_medium();
            let prev = state.model.form.mmproj.clone();
            ui.row().w_fill().gap(6).items_center().children(|ui| {
                ui.text_input(&mut state.model.form.mmproj)
                    .placeholder(t(lang, "auto-detected, or path to mmproj-*.gguf"))
                    .mono()
                    .small()
                    .w_fill();
                if ui
                    .button(t(lang, "Browse…"))
                    .outline()
                    .small()
                    .icon(IconName::FolderOpen)
                    .clicked()
                {
                    *do_browse_mmproj = true;
                }
                if !state.model.form.mmproj.is_empty()
                    && ui
                        .button(t(lang, "Clear"))
                        .ghost()
                        .small()
                        .icon(IconName::Close)
                        .icon_only()
                        .tooltip(t(lang, "Clear mmproj"))
                        .clicked()
                {
                    state.model.form.mmproj.clear();
                    state.model.form.vision_source = VisionSourceMode::Default;
                }
            });
            if state.model.form.mmproj != prev {
                state.model.form.vision_source = if state.model.form.mmproj.trim().is_empty() {
                    VisionSourceMode::Default
                } else {
                    VisionSourceMode::Custom
                };
            }
        });

        ui.grid_cols(3).w_fill().gap(12).children(|ui| {
            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "Vision device (--vision-device)"))
                    .text_sm()
                    .font_medium();
                let dev_opts = [
                    (
                        "disk".to_owned(),
                        t(lang, "disk (0 VRAM, 0 RAM)").into_owned(),
                    ),
                    ("host".to_owned(), t(lang, "host (RAM, 0 VRAM)").into_owned()),
                    ("gpu".to_owned(), t(lang, "gpu (VRAM)").into_owned()),
                    (
                        "auto".to_owned(),
                        t(lang, "auto (GPU if >= 8 GB free)").into_owned(),
                    ),
                ];
                ui.select(&mut state.model.form.vision_device, &dev_opts)
                    .w_fill();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "Vision precision (--vision-quant)"))
                    .text_sm()
                    .font_medium();
                let q_opts = [
                    ("q8".to_owned(), t(lang, "q8 (Q8_0 default)").into_owned()),
                    ("exact".to_owned(), t(lang, "exact (file precision)").into_owned()),
                    ("nvfp4".to_owned(), t(lang, "nvfp4 (compact)").into_owned()),
                ];
                ui.select(&mut state.model.form.vision_quant, &q_opts)
                    .w_fill();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "Max tokens / image"))
                    .text_sm()
                    .font_medium();
                ui.text_input(&mut state.model.form.vision_max_tokens)
                    .placeholder(t(lang, "auto (>= 16)"))
                    .mono()
                    .small()
                    .w_fill();
            });
        });
    });
}

fn render_config_lora(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut ModelUiLocal,
    palette: FlyxPalette,
    do_browse_lora: &mut bool,
) {
    let lang = state.lang;
    let mut remove_idx: Option<usize> = None;
    let mut make_active_idx: Option<usize> = None;
    let mut add_entry = false;

    ui.column().w_fill().gap(10).children(|ui| {
        ui.text(t(
            lang,
            "Attach a PEFT adapter folder, patch-packed-1 .safetensors file, or Hugging Face adapter repo. Scale defaults to adapter_config.json.",
        ))
        .text_sm()
        .muted()
        .w_fill();

        // Add adapter row
        ui.row().w_fill().gap(6).items_center().children(|ui| {
            let inp = ui
                .text_input(&mut local.new_lora_path)
                .placeholder(t(lang, "Adapter path or org/lora-repo[:folder]"))
                .mono()
                .small()
                .w_fill()
                .response();
            if inp.submitted() {
                add_entry = true;
            }
            ui.text_input(&mut local.new_lora_scale)
                .placeholder(t(lang, "scale (auto)"))
                .mono()
                .small()
                .w(105);
            if ui
                .button(t(lang, "Browse…"))
                .outline()
                .small()
                .icon(IconName::FolderOpen)
                .clicked()
            {
                *do_browse_lora = true;
            }
            if ui
                .button(t(lang, "Add"))
                .primary()
                .small()
                .icon(IconName::Plus)
                .disabled(local.new_lora_path.trim().is_empty())
                .clicked()
            {
                add_entry = true;
            }
        });

        // Attached LoRA adapters list
        if local.extra.lora_entries.is_empty() {
            ui.text(t(
                lang,
                "No LoRA adapter attached. Add one above or pick one from the LoRA library tab below.",
            ))
            .text_sm()
            .muted();
        } else {
            ui.column()
                .w_fill()
                .bg(palette.bg)
                .border(1, palette.border)
                .rounded(6)
                .children(|ui| {
                    for (idx, entry) in local.extra.lora_entries.iter_mut().enumerate() {
                        if idx > 0 {
                            ui.separator();
                        }
                        let is_primary = state.model.form.lora.trim() == entry.path.trim();
                        ui.key(("cfg-lora", idx), |ui| {
                            ui.row()
                                .w_fill()
                                .px(10)
                                .py(8)
                                .gap(8)
                                .items_center()
                                .children(|ui| {
                                    ui.icon(IconName::Sparkle)
                                        .size(14)
                                        .text_color(if is_primary {
                                            palette.ok
                                        } else {
                                            palette.muted
                                        });
                                    ui.text(&entry.path)
                                        .text_sm()
                                        .mono()
                                        .truncate()
                                        .w_fill();
                                    if is_primary {
                                        ui.badge(t(lang, "active")).success();
                                    } else if ui
                                        .button(t(lang, "Use"))
                                        .outline()
                                        .small()
                                        .clicked()
                                    {
                                        make_active_idx = Some(idx);
                                    }
                                    ui.text_input(&mut entry.scale)
                                        .placeholder("scale")
                                        .mono()
                                        .small()
                                        .w(80);
                                    if ui
                                        .button(t(lang, "Remove"))
                                        .ghost()
                                        .small()
                                        .icon(IconName::Trash)
                                        .icon_only()
                                        .tooltip(t(lang, "Remove adapter"))
                                        .clicked()
                                    {
                                        remove_idx = Some(idx);
                                    }
                                });
                        });
                    }
                });
        }
    });

    if add_entry {
        let path = std::mem::take(&mut local.new_lora_path);
        let scale = std::mem::take(&mut local.new_lora_scale);
        attach_lora(state, local, path, scale);
    }
    if let Some(idx) = make_active_idx
        && let Some(e) = local.extra.lora_entries.get(idx)
    {
        state.model.form.lora = e.path.clone();
    }
    if let Some(idx) = remove_idx
        && idx < local.extra.lora_entries.len()
    {
        let removed = local.extra.lora_entries.remove(idx);
        if state.model.form.lora.trim() == removed.path.trim() {
            state.model.form.lora = local
                .extra
                .lora_entries
                .first()
                .map(|e| e.path.clone())
                .unwrap_or_default();
        }
    }
}

fn render_config_advanced(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    extra: &mut ExtraCliOptions,
    _palette: FlyxPalette,
) {
    let lang = state.lang;

    ui.column().w_fill().pt(8).gap(12).children(|ui| {
        ui.grid_cols(3).w_fill().gap(12).children(|ui| {
            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "VRAM reserve (GB)"))
                    .text_sm()
                    .font_medium();
                ui.text_input(&mut state.model.form.vram_reserve)
                    .placeholder(t(lang, "auto"))
                    .mono()
                    .small()
                    .w_fill();
                ui.text(t(lang, "GB left free on the GPU (--vram-reserve)."))
                    .text_size(11.0)
                    .muted();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "RAM reserve (GB)"))
                    .text_sm()
                    .font_medium();
                ui.text_input(&mut state.model.form.ram_reserve)
                    .placeholder(t(lang, "auto"))
                    .mono()
                    .small()
                    .w_fill();
                ui.text(t(lang, "GB kept free in host RAM (--ram-reserve)."))
                    .text_size(11.0)
                    .muted();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "API model ID (--name)"))
                    .text_sm()
                    .font_medium();
                ui.text_input(&mut state.model.form.name)
                    .placeholder(t(lang, "the file's name"))
                    .mono()
                    .small()
                    .w_fill();
                ui.text(t(lang, "Exposed id in /v1/models and API requests."))
                    .text_size(11.0)
                    .muted();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "Sampling profile (CLI)"))
                    .text_sm()
                    .font_medium();
                let sp_opts = [
                    (String::new(), t(lang, "auto").into_owned()),
                    ("thinking".to_owned(), "thinking".to_owned()),
                    ("thinking_coding".to_owned(), "thinking_coding".to_owned()),
                ];
                ui.select(&mut extra.sampling_profile, &sp_opts).w_fill();
                ui.text(t(lang, "--sampling-profile for CLI launch."))
                    .text_size(11.0)
                    .muted();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "Backend (CLI)")).text_sm().font_medium();
                let be_opts = [
                    (String::new(), t(lang, "auto (GPU default)").into_owned()),
                    ("cuda".to_owned(), "cuda (GPU)".to_owned()),
                    ("cpu_ref".to_owned(), "cpu_ref (CPU)".to_owned()),
                ];
                ui.select(&mut extra.backend, &be_opts).w_fill();
                ui.text(t(lang, "GPU/CPU backend override (--backend)."))
                    .text_size(11.0)
                    .muted();
            });

            ui.column().w_fill().gap(4).children(|ui| {
                ui.text(t(lang, "Extra --backend-opt (CLI)"))
                    .text_sm()
                    .font_medium();
                ui.text_input(&mut extra.backend_opts)
                    .placeholder("key=value, ...")
                    .mono()
                    .small()
                    .w_fill();
                ui.text(t(lang, "Additional backend key=value pairs."))
                    .text_size(11.0)
                    .muted();
            });
        });

        ui.column().w_fill().gap(4).children(|ui| {
            ui.text(t(lang, "Chat template kwargs (--chat-template-kwargs, CLI)"))
                .text_sm()
                .font_medium();
            ui.text_input(&mut extra.chat_template_kwargs)
                .placeholder(r#"{"enable_thinking":false}"#)
                .mono()
                .small()
                .w_fill();
        });
    });
}

// ============================================================================
// Gear Modal Dialog (for "Configure last" or `model_hub.rs` gear triggers)
// ============================================================================

fn render_gear_modal(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut ModelUiLocal,
    palette: FlyxPalette,
) {
    let want_open = state.model.gear_modal.is_some();
    let is_open = ui.is_dialog_open(GEAR_DIALOG_KEY);
    if want_open && !is_open {
        ui.open_dialog(GEAR_DIALOG_KEY);
    } else if !want_open && is_open {
        ui.close_dialog(GEAR_DIALOG_KEY);
    }

    if ui.dialog_dismissed(GEAR_DIALOG_KEY) {
        close_gear_modal(state, local);
        return;
    }

    let Some(mode) = state.model.gear_modal else {
        return;
    };
    let lang = state.lang;
    let target_model = if mode == ModelGearMode::Library {
        state
            .model
            .selected_file
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| active_or_staged_model(state, local))
    } else {
        active_or_staged_model(state, local)
    };
    if !target_model.is_empty() && local.model_path_input != target_model {
        local.model_path_input = target_model.clone();
    }

    if mode == ModelGearMode::Library {
        if let Some(dr) = state.model.selected_drafter_companion.take()
            && !dr.trim().is_empty()
        {
            state.model.form.spec = true;
            state.model.form.draft_source = DraftSourceMode::Custom;
            state.model.form.drafter = dr;
            state.model.form.drafter_kind.clear();
            state.model.form.draft_auto = false;
        }
        if let Some(mm) = state.model.selected_vision_companion.take()
            && !mm.trim().is_empty()
        {
            state.model.form.vision = true;
            state.model.form.vision_source = VisionSourceMode::Custom;
            state.model.form.mmproj = mm;
        }
    }

    let mut do_close = false;
    let mut do_load: Option<LoadWant> = None;

    ui.dialog(GEAR_DIALOG_KEY)
        .title(t(lang, "Load settings"))
        .children(|ui| {
            ui.column()
                .min_w(680)
                .max_w(820)
                .gap(12)
                .children(|ui| {
                    ui.scroll().w_fill().max_h(520).children(|ui| {
                        render_load_config_panel(ui, state, local, palette, true);
                    });

                    ui.separator();
                    ui.row()
                        .w_fill()
                        .justify_end()
                        .gap(8)
                        .children(|ui| {
                            if ui.button(t(lang, "Cancel")).outline().small().clicked() {
                                do_close = true;
                            }
                            let m = active_or_staged_model(state, local);
                            let busy = state
                                .telemetry
                                .as_ref()
                                .is_some_and(|t| t.load.state.is_busy());
                            if ui
                                .button(t(lang, "Load model"))
                                .primary()
                                .small()
                                .icon(IconName::Play)
                                .disabled(busy || m.is_empty())
                                .clicked()
                            {
                                let loaded_want = state
                                    .telemetry
                                    .as_ref()
                                    .and_then(|t| t.load.loaded.as_ref());
                                do_load = Some(build_load_want_for_target(
                                    &m,
                                    loaded_want,
                                    &state.model.form,
                                ));
                            }
                        });
                });
        });

    if do_close {
        close_gear_modal(state, local);
        ui.close_dialog(GEAR_DIALOG_KEY);
    } else if let Some(want) = do_load {
        local.gear_stash = None;
        state.model.gear_modal = None;
        ui.close_dialog(GEAR_DIALOG_KEY);
        dispatch_load_request(state, want, true);
    }
}

fn close_gear_modal(state: &mut AppState, local: &mut ModelUiLocal) {
    if state.model.gear_modal == Some(ModelGearMode::Again)
        && let Some(stashed) = local.gear_stash.take()
        && state
            .telemetry
            .as_ref()
            .and_then(|t| t.load.loaded.as_ref())
            .is_none()
    {
        state.model.form = stashed;
    }
    state.model.gear_modal = None;
}

// ============================================================================
// 4. Library Sub-Tab Bar (On this machine | Hugging Face | LoRA)
// ============================================================================

fn render_library_section(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut ModelUiLocal,
    palette: FlyxPalette,
) {
    let lang = state.lang;
    let standalone_count = state
        .model
        .cached
        .as_ref()
        .map(|c| c.models.iter().filter(|m| is_standalone(m)).count())
        .unwrap_or(0);
    let local_lora_count = state
        .model
        .cached
        .as_ref()
        .map(|c| c.models.iter().filter(|m| m.kind == "lora").count())
        .unwrap_or(0);

    let prev_subtab = local.subtab;

    ui.column().w_fill().gap(12).children(|ui| {
        ui.row()
            .w_fill()
            .justify_between()
            .items_center()
            .gap(10)
            .children(|ui| {
                ui.segmented(&mut local.subtab).children(|g| {
                    if standalone_count > 0 {
                        g.item(LibrarySubTab::Local, t(lang, "On this machine"))
                            .icon(IconName::HardDrive)
                            .badge(standalone_count);
                    } else {
                        g.item(LibrarySubTab::Local, t(lang, "On this machine"))
                            .icon(IconName::HardDrive);
                    }
                    g.item(LibrarySubTab::Hub, "Hugging Face")
                        .icon(IconName::Globe);
                    if local_lora_count > 0 {
                        g.item(LibrarySubTab::Lora, "LoRA")
                            .icon(IconName::Sparkle)
                            .badge(local_lora_count);
                    } else {
                        g.item(LibrarySubTab::Lora, "LoRA")
                            .icon(IconName::Sparkle);
                    }
                });
            });

        if local.subtab != prev_subtab {
            match local.subtab {
                LibrarySubTab::Local => {
                    state.model.library_tab = ModelsTab::Local;
                    local.last_models_tab = Some(ModelsTab::Local);
                    state.persist_store();
                }
                LibrarySubTab::Hub => {
                    state.model.library_tab = ModelsTab::Hub;
                    local.last_models_tab = Some(ModelsTab::Hub);
                    state.persist_store();
                }
                LibrarySubTab::Lora => {}
            }
        }

        match local.subtab {
            LibrarySubTab::Local => {
                render_local_library(ui, state, local, palette);
            }
            LibrarySubTab::Hub => {
                model_hub::render(ui, state);
            }
            LibrarySubTab::Lora => {
                render_lora_tab(ui, state, local, palette);
            }
        }
    });
}

// ============================================================================
// 4A. Local Library ("On this machine") + Folder Browser
// ============================================================================

fn render_local_library(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut ModelUiLocal,
    palette: FlyxPalette,
) {
    let lang = state.lang;
    let tm = state.telemetry.clone();
    let busy = tm.as_ref().is_some_and(|t| t.load.state.is_busy());
    let cached_opt = state.model.cached.clone();
    let win_paths = cached_opt.as_ref().map_or(cfg!(windows), |c| c.win_paths);
    let now_s = tm
        .as_ref()
        .map(|t| t.sampled_at)
        .unwrap_or_else(now_unix_s);

    let mut do_refresh = false;
    let mut do_add_folder = false;
    let mut do_pick_server_folder = false;
    let mut do_remove_user_folder: Option<String> = None;
    let mut do_open_dir: Option<String> = None;
    let mut do_load_entry: Option<(String, bool)> = None; // (name, immediate)
    let mut do_draft_entry: Option<(String, Option<String>)> = None;
    let mut do_vision_entry: Option<String> = None;
    let mut do_lora_entry: Option<String> = None;
    let mut do_delete_cached: Option<String> = None;
    let mut do_open_hub_repo: Option<String> = None;

    // --- Toolbar: Refresh, Add folder, Search filter, Type filter ---
    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(14)
        .gap(10)
        .children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .gap(8)
                .children(|ui| {
                    ui.row().gap(6).items_center().children(|ui| {
                        if ui
                            .button(t(lang, "Refresh"))
                            .outline()
                            .small()
                            .icon(IconName::Refresh)
                            .loading(state.model.cached_loading)
                            .clicked()
                        {
                            do_refresh = true;
                        }
                        if ui
                            .button(t(lang, "Add folder"))
                            .primary()
                            .small()
                            .icon(IconName::FolderOpen)
                            .loading(state.model.picking_dir)
                            .clicked()
                        {
                            do_add_folder = true;
                        }
                        if !state.is_loopback_server()
                            && ui
                                .button(t(lang, "Server picker"))
                                .outline()
                                .small()
                                .icon(IconName::Server)
                                .loading(state.model.picking_dir)
                                .clicked()
                        {
                            do_pick_server_folder = true;
                        }
                    });

                    ui.row().gap(8).items_center().children(|ui| {
                        ui.text_input(&mut state.model.local_filter)
                            .placeholder(t(lang, "Filter by name, repo, or quant…"))
                            .icon(IconName::Search)
                            .clearable()
                            .small()
                            .w(240);
                    });
                });

            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .gap(8)
                .children(|ui| {
                    ui.segmented(&mut local.type_filter).small().children(|g| {
                        g.item(LocalTypeFilter::All, t(lang, "All"));
                        g.item(LocalTypeFilter::Models, t(lang, "Models"));
                        g.item(LocalTypeFilter::Drafters, t(lang, "Drafters"));
                        g.item(LocalTypeFilter::Lora, "LoRA");
                        g.item(LocalTypeFilter::Vision, t(lang, "Vision"));
                    });

                    if let Some(ref c) = cached_opt {
                        let total_bytes: u64 = c.models.iter().map(|m| m.size).sum();
                        ui.text(format!(
                            "{} items · {}",
                            c.models.len(),
                            gb_bytes(total_bytes)
                        ))
                        .text_sm()
                        .mono()
                        .muted();
                    }
                });

            // --- Known & User-added Folders strip ---
            let cache_dir = cached_opt
                .as_ref()
                .map(|c| c.cache.as_str())
                .unwrap_or("");
            let config_dirs: Vec<String> = cached_opt
                .as_ref()
                .map(|c| c.dirs.iter().filter(|d| !d.is_empty()).cloned().collect())
                .unwrap_or_default();
            let user_folders = state.folders.clone();

            ui.flow().w_fill().gap(6).items_center().children(|ui| {
                ui.text(t(lang, "Folders:")).text_sm().muted();

                if !cache_dir.is_empty() {
                    let active = state
                        .model
                        .dir_listing
                        .as_ref()
                        .and_then(|d| d.path.as_deref())
                        .is_some_and(|p| same_path(p, cache_dir, win_paths));
                    let btn = if active {
                        ui.button(t(lang, "HF Cache"))
                            .primary()
                            .small()
                            .icon(IconName::Database)
                            .tooltip(cache_dir)
                    } else {
                        ui.button(t(lang, "HF Cache"))
                            .outline()
                            .small()
                            .icon(IconName::Database)
                            .tooltip(cache_dir)
                    };
                    if btn.clicked() {
                        do_open_dir = Some(cache_dir.to_owned());
                    }
                }

                for dir in &config_dirs {
                    let lbl = base_name(trim_trailing_sep(dir, win_paths), win_paths);
                    let active = state
                        .model
                        .dir_listing
                        .as_ref()
                        .and_then(|d| d.path.as_deref())
                        .is_some_and(|p| same_path(p, dir, win_paths));
                    let btn = if active {
                        ui.button(lbl)
                            .primary()
                            .small()
                            .icon(IconName::Folder)
                            .tooltip(dir)
                    } else {
                        ui.button(lbl)
                            .outline()
                            .small()
                            .icon(IconName::Folder)
                            .tooltip(dir)
                    };
                    if btn.clicked() {
                        do_open_dir = Some(dir.clone());
                    }
                }

                for uf in &user_folders {
                    if same_path(uf, cache_dir, win_paths)
                        || config_dirs.iter().any(|d| same_path(d, uf, win_paths))
                    {
                        continue;
                    }
                    let lbl = base_name(trim_trailing_sep(uf, win_paths), win_paths);
                    let active = state
                        .model
                        .dir_listing
                        .as_ref()
                        .and_then(|d| d.path.as_deref())
                        .is_some_and(|p| same_path(p, uf, win_paths));
                    ui.key(("user-folder", uf), |ui| {
                        ui.row().gap(2).items_center().children(|ui| {
                            let btn = if active {
                                ui.button(lbl)
                                    .primary()
                                    .small()
                                    .icon(IconName::FolderOpen)
                                    .tooltip(uf)
                            } else {
                                ui.button(lbl)
                                    .outline()
                                    .small()
                                    .icon(IconName::FolderOpen)
                                    .tooltip(uf)
                            };
                            if btn.clicked() {
                                do_open_dir = Some(uf.clone());
                            }
                            if ui
                                .button(t(lang, "Remove"))
                                .ghost()
                                .small()
                                .icon(IconName::Close)
                                .icon_only()
                                .tooltip(format!("Remove {uf} from folder list"))
                                .clicked()
                            {
                                do_remove_user_folder = Some(uf.clone());
                            }
                        });
                    });
                }

                if ui
                    .button(t(lang, "Start points"))
                    .ghost()
                    .small()
                    .icon(IconName::Home)
                    .clicked()
                {
                    do_open_dir = Some(String::new());
                }
            });
        });

    // --- Cached HF & `--models-dir` Models List ---
    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(14)
        .gap(10)
        .children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.text(t(lang, "Cached Hugging Face & model directories"))
                        .font_semibold();
                    if state.model.cached_loading {
                        ui.row().gap(6).items_center().children(|ui| {
                            ui.spinner().size(14);
                            ui.text(t(lang, "Scanning…")).text_sm().muted();
                        });
                    }
                });

            if let Some(ref err) = state.model.cached_error {
                ui.alert(t_err(lang, err)).danger();
            }

            if let Some(ref cached) = cached_opt {
                let filter_q = state.model.local_filter.trim().to_ascii_lowercase();
                let matches_filter = |m: &LocalModelEntry| -> bool {
                    if !local.type_filter.matches(m) {
                        return false;
                    }
                    if filter_q.is_empty() {
                        return true;
                    }
                    let title = entry_title(m, &cached.models, win_paths);
                    title.to_ascii_lowercase().contains(&filter_q)
                        || m.name.to_ascii_lowercase().contains(&filter_q)
                        || m.file.to_ascii_lowercase().contains(&filter_q)
                        || m.repo
                            .as_deref()
                            .is_some_and(|r| r.to_ascii_lowercase().contains(&filter_q))
                        || m.quant
                            .as_deref()
                            .is_some_and(|q| q.to_ascii_lowercase().contains(&filter_q))
                };

                // Group HF cache entries by repository, and local `--models-dir` entries by root folder.
                let mut hub_groups: BTreeMap<String, Vec<&LocalModelEntry>> = BTreeMap::new();
                let mut dir_groups: BTreeMap<String, Vec<&LocalModelEntry>> = BTreeMap::new();
                for m in cached.models.iter().filter(|m| matches_filter(m)) {
                    if m.source == "hub" {
                        let key = m
                            .repo
                            .clone()
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| {
                                m.name
                                    .split('@')
                                    .next()
                                    .unwrap_or(&m.name)
                                    .split(':')
                                    .next()
                                    .unwrap_or(&m.name)
                                    .to_owned()
                            });
                        hub_groups.entry(key).or_default().push(m);
                    } else {
                        let root = m
                            .root
                            .clone()
                            .filter(|s| !s.is_empty())
                            .or_else(|| parent_dir(&m.path, win_paths))
                            .unwrap_or_else(|| "Local files".to_owned());
                        dir_groups.entry(root).or_default().push(m);
                    }
                }

                if hub_groups.is_empty() && dir_groups.is_empty() {
                    let msg = if cached.models.is_empty() {
                        t(
                            lang,
                            "No downloaded or configured models found yet. Add a folder or browse Hugging Face.",
                        )
                    } else {
                        t(lang, "No local items match your filter.")
                    };
                    ui.text(msg).text_sm().muted();
                } else {
                    // Render HF Cache repository groups
                    for (repo, mut entries) in hub_groups {
                        entries.sort_by_key(|m| m.size);
                        let repo_size: u64 = entries.iter().map(|m| m.size).sum();
                        ui.key(("hf-group", &repo), |ui| {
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
                                        .py(8)
                                        .bg(palette.surface_2)
                                        .justify_between()
                                        .items_center()
                                        .children(|ui| {
                                            ui.row().gap(8).items_center().children(|ui| {
                                                ui.icon(IconName::Database)
                                                    .size(14)
                                                    .text_color(palette.muted);
                                                ui.text(&repo).font_semibold().text_sm();
                                                ui.text(gb_bytes(repo_size))
                                                    .text_sm()
                                                    .mono()
                                                    .muted();
                                            });
                                            if ui
                                                .button(t(lang, "All quantizations"))
                                                .ghost()
                                                .small()
                                                .icon(IconName::Globe)
                                                .clicked()
                                            {
                                                do_open_hub_repo = Some(repo.clone());
                                            }
                                        });

                                    for (idx, m) in entries.iter().enumerate() {
                                        if idx > 0 {
                                            ui.separator();
                                        }
                                        render_local_model_row(
                                            ui,
                                            m,
                                            &cached.models,
                                            tm.as_ref(),
                                            palette,
                                            lang,
                                            win_paths,
                                            now_s,
                                            busy,
                                            true,
                                            &mut local.confirm_delete_name,
                                            &mut do_load_entry,
                                            &mut do_draft_entry,
                                            &mut do_vision_entry,
                                            &mut do_lora_entry,
                                            &mut do_delete_cached,
                                        );
                                    }
                                });
                        });
                    }

                    // Render `--models-dir` folder groups
                    for (root, mut entries) in dir_groups {
                        entries.sort_by(|a, b| a.file.cmp(&b.file));
                        let group_size: u64 = entries.iter().map(|m| m.size).sum();
                        ui.key(("dir-group", &root), |ui| {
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
                                        .py(8)
                                        .bg(palette.surface_2)
                                        .justify_between()
                                        .items_center()
                                        .children(|ui| {
                                            ui.row().gap(8).items_center().children(|ui| {
                                                ui.icon(IconName::Folder)
                                                    .size(14)
                                                    .text_color(palette.muted);
                                                ui.text(&root)
                                                    .font_semibold()
                                                    .text_sm()
                                                    .mono()
                                                    .truncate();
                                                ui.text(gb_bytes(group_size))
                                                    .text_sm()
                                                    .mono()
                                                    .muted();
                                            });
                                            if ui
                                                .button(t(lang, "Open folder"))
                                                .ghost()
                                                .small()
                                                .icon(IconName::FolderOpen)
                                                .clicked()
                                            {
                                                do_open_dir = Some(root.clone());
                                            }
                                        });

                                    for (idx, m) in entries.iter().enumerate() {
                                        if idx > 0 {
                                            ui.separator();
                                        }
                                        render_local_model_row(
                                            ui,
                                            m,
                                            &cached.models,
                                            tm.as_ref(),
                                            palette,
                                            lang,
                                            win_paths,
                                            now_s,
                                            busy,
                                            false,
                                            &mut local.confirm_delete_name,
                                            &mut do_load_entry,
                                            &mut do_draft_entry,
                                            &mut do_vision_entry,
                                            &mut do_lora_entry,
                                            &mut do_delete_cached,
                                        );
                                    }
                                });
                        });
                    }
                }
            } else if !state.model.cached_loading {
                ui.text(t(lang, "Connect to a FLYX server to inspect local models."))
                    .text_sm()
                    .muted();
            }
        });

    // --- Local Folder Browser (`GET /v1/hub/dir?path=...`) ---
    render_folder_browser(
        ui,
        state,
        local,
        tm.as_ref(),
        palette,
        win_paths,
        now_s,
        busy,
        &mut do_open_dir,
        &mut do_load_entry,
        &mut do_draft_entry,
        &mut do_vision_entry,
        &mut do_lora_entry,
    );

    // Execute deferred actions
    if do_refresh {
        state.refresh_cached_models();
        if let Some(cur_path) = state
            .model
            .dir_listing
            .as_ref()
            .and_then(|d| d.path.clone())
        {
            open_dir_path(state, cur_path);
        }
    }
    if do_add_folder {
        if state.is_loopback_server() {
            ui.show_file_dialog(
                FILE_DIALOG_FOLDER,
                FileDialog::open_folder().title("Add local model folder"),
            );
        } else {
            state.model.picking_dir = true;
            state.send_cmd(WorkerCommand::PickHubDir {
                title: Some("Add local model folder".to_owned()),
                start: (!state.model.dir_path_input.trim().is_empty())
                    .then(|| state.model.dir_path_input.clone()),
            });
        }
    }
    if do_pick_server_folder {
        state.model.picking_dir = true;
        state.send_cmd(WorkerCommand::PickHubDir {
            title: Some("Choose folder on server".to_owned()),
            start: (!state.model.dir_path_input.trim().is_empty())
                .then(|| state.model.dir_path_input.clone()),
        });
    }
    if let Some(folder) = do_remove_user_folder {
        state
            .folders
            .retain(|f| !same_path(f, &folder, win_paths));
        state.persist_store();
    }
    if let Some(path) = do_open_dir {
        open_dir_path(state, path);
    }
    if let Some((spec, immediate)) = do_load_entry {
        local.model_path_input = spec.clone();
        state.model.selected_local_path = Some(spec.clone());
        if immediate {
            let loaded_want = state
                .telemetry
                .as_ref()
                .and_then(|t| t.load.loaded.as_ref());
            let want = build_load_want_for_target(&spec, loaded_want, &state.model.form);
            dispatch_load_request(state, want, true);
        } else {
            local.configure_open = true;
            state.model.settings_tab = ModelSettingsTab::General;
        }
    }
    if let Some((spec, kind)) = do_draft_entry {
        apply_drafter_pick(state, local, spec.clone(), kind.as_deref());
        ui.toast("Drafter selected")
            .description(spec)
            .success();
    }
    if let Some(path) = do_vision_entry {
        apply_vision_pick(state, local, path.clone());
        ui.toast("Vision projector attached")
            .description(path)
            .success();
    }
    if let Some(path) = do_lora_entry {
        attach_lora(state, local, path.clone(), String::new());
        state.model.settings_tab = ModelSettingsTab::Lora;
        local.configure_open = true;
        ui.toast("LoRA attached").description(path).success();
    }
    if let Some(name) = do_delete_cached {
        local.confirm_delete_name = None;
        state.send_cmd(WorkerCommand::DeleteCached { name });
    }
    if let Some(repo) = do_open_hub_repo {
        state.model.selected_repo = Some(repo.clone());
        state.model.library_tab = ModelsTab::Hub;
        local.subtab = LibrarySubTab::Hub;
        local.last_models_tab = Some(ModelsTab::Hub);
        state.persist_store();
        let seq = state.next_request_seq();
        state.model.repo_seq = seq;
        state.model.repo_loading = true;
        state.model.repo_error = None;
        state.send_cmd(WorkerCommand::HubFiles {
            seq,
            repo_spec: repo,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn render_local_model_row(
    ui: &mut Ui<'_>,
    m: &LocalModelEntry,
    all_cached: &[LocalModelEntry],
    tm: Option<&TelemetrySnapshot>,
    palette: FlyxPalette,
    lang: crate::i18n::Lang,
    win_paths: bool,
    now_s: f64,
    busy: bool,
    deletable: bool,
    confirm_delete_name: &mut Option<String>,
    do_load_entry: &mut Option<(String, bool)>,
    do_draft_entry: &mut Option<(String, Option<String>)>,
    do_vision_entry: &mut Option<String>,
    do_lora_entry: &mut Option<String>,
    do_delete_cached: &mut Option<String>,
) {
    let title = entry_title(m, all_cached, win_paths);
    let serving = is_served_entry(&m.name, Some(m.path.as_str()), tm, win_paths);
    let spec_for_load = if m.source == "hub" {
        m.name.clone()
    } else if !m.path.is_empty() {
        m.path.clone()
    } else {
        m.name.clone()
    };
    let confirming = confirm_delete_name.as_deref() == Some(m.name.as_str());

    ui.key(("local-row", &m.name, &m.path), |ui| {
        ui.column().w_fill().px(12).py(9).gap(6).children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .gap(10)
                .children(|ui| {
                    // Left: icon + title + badges + subtitle
                    ui.row().w_fill().gap(10).items_start().children(|ui| {
                        ui.icon(entry_icon(m)).size(16).text_color(match m.kind.as_str() {
                            "drafter" => palette.ok,
                            "mmproj" => palette.info,
                            "lora" => palette.accent,
                            _ => palette.muted,
                        });

                        ui.column().w_fill().gap(3).children(|ui| {
                            ui.flow().w_fill().gap(6).items_center().children(|ui| {
                                ui.text(&title).font_medium();
                                if serving {
                                    ui.badge(t(lang, "serving")).success();
                                }
                                let kind_txt = kind_badge_text(m);
                                match m.kind.as_str() {
                                    "flyx" => {
                                        ui.badge(kind_txt).primary();
                                    }
                                    "drafter" => {
                                        ui.badge(kind_txt).success();
                                    }
                                    "mmproj" => {
                                        ui.badge(kind_txt).primary();
                                    }
                                    _ => {
                                        ui.badge(kind_txt);
                                    }
                                }
                                if m.mtp.as_deref() == Some("in-file") {
                                    ui.badge(t(lang, "MTP inside")).success();
                                } else if m.mtp.as_deref() == Some("in-repo") {
                                    ui.badge("+ MTP").success();
                                }
                                if m.dflash2.as_deref() == Some("in-repo") {
                                    ui.badge("+ DFlash2").success();
                                }
                                if m.mmproj.as_deref() == Some("in-repo") {
                                    ui.badge(t(lang, "+ Vision")).primary();
                                }
                                if let Some(parts) = m.parts.filter(|&p| p > 1) {
                                    ui.badge(format!("{parts} parts"));
                                }
                                if m.source == "hub" && !m.current {
                                    ui.badge(t(lang, "older revision"));
                                }
                                if is_standalone(m) {
                                    render_fit_badge(ui, m.size, m.fit.as_ref(), serving, tm, lang);
                                }
                            });

                            let mut meta_parts = Vec::new();
                            if m.size > 0 {
                                meta_parts.push(gb_bytes(m.size));
                            }
                            if m.modified > 0.0 {
                                let a = ago(m.modified, now_s);
                                if !a.is_empty() {
                                    meta_parts.push(a);
                                }
                            }
                            if let Some(ref root) = m.root
                                && !m.path.is_empty()
                            {
                                let rel = rel_under(&m.path, root, win_paths);
                                if !rel.is_empty() && rel != title {
                                    meta_parts.push(rel);
                                }
                            } else if !m.path.is_empty() {
                                meta_parts.push(m.path.clone());
                            }
                            if !meta_parts.is_empty() {
                                ui.text(meta_parts.join("  ·  "))
                                    .text_size(11.5)
                                    .mono()
                                    .muted()
                                    .truncate()
                                    .w_fill();
                            }
                        });
                    });

                    // Right: contextual action buttons + inline delete confirmation
                    ui.row().gap(6).items_center().children(|ui| {
                        match m.kind.as_str() {
                            "drafter" => {
                                if ui
                                    .button(t(lang, "Draft with it"))
                                    .outline()
                                    .small()
                                    .icon(IconName::Zap)
                                    .clicked()
                                {
                                    let target = if !m.path.is_empty() {
                                        m.path.clone()
                                    } else {
                                        m.name.clone()
                                    };
                                    *do_draft_entry = Some((target, m.drafter_mode.clone()));
                                }
                            }
                            "mmproj" => {
                                if ui
                                    .button(t(lang, "Attach Vision"))
                                    .outline()
                                    .small()
                                    .icon(IconName::Image)
                                    .clicked()
                                {
                                    let target = if !m.path.is_empty() {
                                        m.path.clone()
                                    } else {
                                        m.name.clone()
                                    };
                                    *do_vision_entry = Some(target);
                                }
                            }
                            "lora" => {
                                if ui
                                    .button(t(lang, "Use LoRA"))
                                    .outline()
                                    .small()
                                    .icon(IconName::Sparkle)
                                    .clicked()
                                {
                                    let target = if m.source == "hub" {
                                        m.name.clone()
                                    } else if !m.path.is_empty() {
                                        m.path.clone()
                                    } else {
                                        m.name.clone()
                                    };
                                    *do_lora_entry = Some(target);
                                }
                            }
                            _ => {
                                if ui
                                    .button(t(lang, "Configure"))
                                    .ghost()
                                    .small()
                                    .icon(IconName::Settings)
                                    .icon_only()
                                    .tooltip(t(lang, "Fill load configuration form"))
                                    .clicked()
                                {
                                    *do_load_entry = Some((spec_for_load.clone(), false));
                                }
                                let load_btn = if serving {
                                    ui.button(t(lang, "Reload"))
                                        .outline()
                                        .small()
                                        .icon(IconName::Refresh)
                                        .disabled(busy)
                                } else {
                                    ui.button(t(lang, "Load"))
                                        .primary()
                                        .small()
                                        .icon(IconName::Play)
                                        .disabled(busy)
                                };
                                if load_btn.clicked() {
                                    *do_load_entry = Some((spec_for_load, true));
                                }
                            }
                        }

                        if deletable {
                            if confirming {
                                if ui
                                    .button(t(lang, "Confirm delete"))
                                    .danger()
                                    .small()
                                    .clicked()
                                {
                                    *do_delete_cached = Some(m.name.clone());
                                }
                                if ui.button(t(lang, "Cancel")).ghost().small().clicked() {
                                    *confirm_delete_name = None;
                                }
                            } else if ui
                                .button(t(lang, "Delete"))
                                .ghost()
                                .small()
                                .icon(IconName::Trash)
                                .icon_only()
                                .tooltip(t(lang, "Delete from Hugging Face cache"))
                                .disabled(serving || busy)
                                .clicked()
                            {
                                *confirm_delete_name = Some(m.name.clone());
                            }
                        }
                    });
                });

            // Known drafters & measured tok/s speeds (if present on this model)
            if !m.known_drafters.is_empty() {
                ui.flow().w_fill().pl(26).gap(6).items_center().children(|ui| {
                    ui.text(t(lang, "Known drafters:"))
                        .text_size(11.5)
                        .muted();
                    for kd in &m.known_drafters {
                        let speed = match kd.tok_s {
                            Some(v) if v.is_finite() && v > 0.0 => {
                                format!(" · {} tok/s", v.round() as u64)
                            }
                            _ => " · N/A".to_owned(),
                        };
                        let lbl = format!("{}{}", drafter_label(&kd.kind), speed);
                        if ui
                            .button(lbl)
                            .outline()
                            .small()
                            .icon(IconName::Zap)
                            .tooltip(format!("Draft with {} ({})", kd.repo, kd.base))
                            .clicked()
                        {
                            *do_draft_entry = Some((kd.repo.clone(), Some(kd.kind.clone())));
                        }
                    }
                });
            }
        });
    });
}

fn render_fit_badge(
    ui: &mut Ui<'_>,
    size: u64,
    fit: Option<&FileFit>,
    serving: bool,
    tm: Option<&TelemetrySnapshot>,
    lang: crate::i18n::Lang,
) {
    if serving
        && let Some(tm_ref) = tm
        && let Some(budget) = tm_ref.memory.ledger_budget.filter(|&b| b > 0)
        && tm_ref.memory.ledger_used > 0
    {
        ui.badge(t(lang, "fits")).success().tooltip(format!(
            "Loaded: {} of {} GiB",
            gib_of(tm_ref.memory.ledger_used),
            gib_of(budget)
        ));
        return;
    }

    if let Some(f) = fit {
        match f.kind {
            FileFitKind::Unknown => {
                ui.badge("?").tooltip(t(
                    lang,
                    "Not known: unread split part header may contain off-GPU table.",
                ));
            }
            FileFitKind::TooBig => {
                let extra = if f.past_pinned
                    && let Some(pr) = f.pinned_room
                {
                    format!(
                        " Needs more page-locked RAM than available ({} GiB).",
                        gib_of(pr)
                    )
                } else {
                    " Host RAM cannot hold remaining weights.".to_owned()
                };
                ui.badge(t(lang, "file too big")).danger().tooltip(format!(
                    "GPU {} GB / {} GiB, Host {} GB / {} GiB.{extra}",
                    gb(f.gpu_bytes),
                    gib_of(f.gpu_room),
                    gb(f.host_bytes),
                    gib_of(f.host_room)
                ));
            }
            FileFitKind::Gpu => {
                ui.badge(t(lang, "fits")).success().tooltip(format!(
                    "Weights: {} GB on GPU ({} GiB budget).",
                    gb(f.gpu_bytes),
                    gib_of(f.gpu_room)
                ));
            }
            FileFitKind::Host => {
                ui.badge(t(lang, "fits with RAM")).success().tooltip(format!(
                    "Weights: {} GB GPU + {} GB host RAM.",
                    gb(f.gpu_bytes),
                    gb(f.host_bytes)
                ));
            }
        }
        return;
    }

    if let Some((budget, reserve)) = tm.and_then(model_budget)
        && size > 0
    {
        let fits = size <= budget;
        let tip = match reserve {
            Some(r) => format!(
                "File: {} GB vs {} GiB GPU budget (after {} GiB reserve).",
                gb(size),
                gib_of(budget),
                gib_of(r)
            ),
            None => format!("File: {} GB vs {} GiB GPU budget.", gb(size), gib_of(budget)),
        };
        if fits {
            ui.badge(t(lang, "file fits")).success().tooltip(tip);
        } else {
            ui.badge(t(lang, "file too big")).danger().tooltip(tip);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_folder_browser(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut ModelUiLocal,
    tm: Option<&TelemetrySnapshot>,
    palette: FlyxPalette,
    win_paths: bool,
    now_s: f64,
    busy: bool,
    do_open_dir: &mut Option<String>,
    do_load_entry: &mut Option<(String, bool)>,
    do_draft_entry: &mut Option<(String, Option<String>)>,
    do_vision_entry: &mut Option<String>,
    do_lora_entry: &mut Option<String>,
) {
    let lang = state.lang;
    let dir_opt: Option<HubDirResponse> = state.model.dir_listing.clone();
    let cur_path = dir_opt
        .as_ref()
        .and_then(|d| d.path.clone())
        .unwrap_or_default();
    let is_start = dir_opt
        .as_ref()
        .is_some_and(|d| d.kind.as_deref() == Some("start"));
    let parent_opt = dir_opt
        .as_ref()
        .and_then(|d| d.parent.clone())
        .filter(|p| !p.is_empty())
        .or_else(|| parent_dir(&cur_path, win_paths));
    let pinned = !cur_path.is_empty()
        && state
            .folders
            .iter()
            .any(|f| same_path(f, &cur_path, win_paths));
    let mut toggle_pin = false;

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(14)
        .gap(10)
        .children(|ui| {
            // Header
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.icon(IconName::FolderOpen)
                            .size(16)
                            .text_color(palette.accent);
                        ui.text(t(lang, "Local folder browser")).font_semibold();
                        if state.model.dir_loading {
                            ui.spinner().size(14);
                        }
                    });
                    if !cur_path.is_empty() && !is_start {
                        let pin_lbl = if pinned {
                            t(lang, "Remove from folders")
                        } else {
                            t(lang, "Keep in folders")
                        };
                        if ui
                            .button(pin_lbl)
                            .outline()
                            .small()
                            .icon(IconName::Pin)
                            .clicked()
                        {
                            toggle_pin = true;
                        }
                    }
                });

            // Navigation bar: Up (`..`), Start points, editable path input, Open
            ui.row().w_fill().gap(6).items_center().children(|ui| {
                if ui
                    .button("..")
                    .outline()
                    .small()
                    .icon(IconName::ArrowUp)
                    .disabled(parent_opt.is_none() && cur_path.is_empty())
                    .tooltip(t(lang, "Parent folder"))
                    .clicked()
                {
                    *do_open_dir = Some(parent_opt.clone().unwrap_or_default());
                }
                if ui
                    .button(t(lang, "Home"))
                    .outline()
                    .small()
                    .icon(IconName::Home)
                    .icon_only()
                    .tooltip(t(lang, "Server start points"))
                    .clicked()
                {
                    *do_open_dir = Some(String::new());
                }
                let inp = ui
                    .text_input(&mut state.model.dir_path_input)
                    .placeholder(t(lang, "Folder or model file path on server…"))
                    .mono()
                    .small()
                    .w_fill()
                    .response();
                if inp.submitted() {
                    *do_open_dir = Some(state.model.dir_path_input.trim().to_owned());
                }
                if ui.button(t(lang, "Open")).outline().small().clicked() {
                    *do_open_dir = Some(state.model.dir_path_input.trim().to_owned());
                }
            });

            // Clickable breadcrumb navigation
            let crumbs = path_breadcrumbs(&cur_path, win_paths);
            if !crumbs.is_empty() {
                ui.flow().w_fill().gap(4).items_center().children(|ui| {
                    for (idx, (label, full_path)) in crumbs.iter().enumerate() {
                        if idx > 0 {
                            ui.text("›").text_sm().muted();
                        }
                        let is_last = idx + 1 == crumbs.len();
                        let btn = if is_last {
                            ui.button(label).ghost().small().disabled(true)
                        } else {
                            ui.button(label).ghost().small()
                        };
                        if btn.clicked() {
                            *do_open_dir = Some(full_path.clone());
                        }
                    }
                });
            }

            if let Some(ref err) = state.model.dir_error {
                ui.alert(t_err(lang, err)).danger();
            }

            if let Some(ref dir) = dir_opt {
                // Subdirectories / start points
                if !dir.dirs.is_empty() {
                    ui.text(if is_start {
                        t(lang, "Start points")
                    } else {
                        t(lang, "Subdirectories")
                    })
                    .text_sm()
                    .font_medium()
                    .muted();

                    ui.flow().w_fill().gap(6).children(|ui| {
                        for d in &dir.dirs {
                            if ui
                                .button(&d.name)
                                .outline()
                                .small()
                                .icon(IconName::Folder)
                                .tooltip(&d.path)
                                .clicked()
                            {
                                *do_open_dir = Some(d.path.clone());
                            }
                        }
                    });
                }

                // Discovered model / drafter / LoRA / mmproj files
                if !is_start {
                    let filter_q = state.model.local_filter.trim().to_ascii_lowercase();
                    let filtered: Vec<&LocalModelEntry> = dir
                        .models
                        .iter()
                        .filter(|m| {
                            local.type_filter.matches(m)
                                && (filter_q.is_empty()
                                    || m.file.to_ascii_lowercase().contains(&filter_q)
                                    || m.name.to_ascii_lowercase().contains(&filter_q)
                                    || m.path.to_ascii_lowercase().contains(&filter_q))
                        })
                        .collect();

                    ui.row()
                        .w_fill()
                        .justify_between()
                        .items_center()
                        .children(|ui| {
                            ui.text(t(lang, "Discovered files"))
                                .text_sm()
                                .font_medium()
                                .muted();
                            ui.text(format!("{} files", filtered.len()))
                                .text_size(11.5)
                                .mono()
                                .muted();
                        });

                    if filtered.is_empty() {
                        ui.text(if dir.models.is_empty() {
                            t(lang, "No .gguf, .flyx, drafter, mmproj, or LoRA files here.")
                        } else {
                            t(lang, "No discovered files match the active filter.")
                        })
                        .text_sm()
                        .muted();
                    } else {
                        let mut dummy_confirm: Option<String> = None;
                        let mut dummy_del: Option<String> = None;
                        ui.column()
                            .w_fill()
                            .bg(palette.bg)
                            .border(1, palette.border)
                            .rounded(6)
                            .children(|ui| {
                                for (idx, m) in filtered.iter().enumerate() {
                                    if idx > 0 {
                                        ui.separator();
                                    }
                                    render_local_model_row(
                                        ui,
                                        m,
                                        &dir.models,
                                        tm,
                                        palette,
                                        lang,
                                        win_paths,
                                        now_s,
                                        busy,
                                        false,
                                        &mut dummy_confirm,
                                        do_load_entry,
                                        do_draft_entry,
                                        do_vision_entry,
                                        do_lora_entry,
                                        &mut dummy_del,
                                    );
                                }
                            });
                    }
                }
            } else if !state.model.dir_loading {
                ui.row().gap(8).items_center().children(|ui| {
                    ui.text(t(
                        lang,
                        "Select a folder above or open server start points to browse files.",
                    ))
                    .text_sm()
                    .muted();
                    if ui
                        .button(t(lang, "Browse start points"))
                        .outline()
                        .small()
                        .clicked()
                    {
                        *do_open_dir = Some(String::new());
                    }
                });
            }
        });

    if toggle_pin && !cur_path.is_empty() {
        if pinned {
            state
                .folders
                .retain(|f| !same_path(f, &cur_path, win_paths));
        } else {
            state.folders.push(cur_path);
        }
        state.persist_store();
    }
}

// ============================================================================
// 4C. LoRA Library Sub-Tab (Local discovered LoRAs + Attached Editor + HF LoRAs)
// ============================================================================

fn render_lora_tab(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut ModelUiLocal,
    palette: FlyxPalette,
) {
    let lang = state.lang;
    let tm = state.telemetry.clone();
    let busy = tm.as_ref().is_some_and(|t| t.load.state.is_busy());
    let win_paths = state
        .model
        .cached
        .as_ref()
        .map_or(cfg!(windows), |c| c.win_paths);

    // Collect local/cached LoRA entries (deduped by path/name)
    let mut local_loras: Vec<LocalModelEntry> = Vec::new();
    if let Some(ref c) = state.model.cached {
        for m in c.models.iter().filter(|m| m.kind == "lora") {
            local_loras.push(m.clone());
        }
    }
    if let Some(ref d) = state.model.dir_listing {
        for m in d.models.iter().filter(|m| m.kind == "lora") {
            if !local_loras
                .iter()
                .any(|x| x.name == m.name || (!m.path.is_empty() && same_path(&x.path, &m.path, win_paths)))
            {
                local_loras.push(m.clone());
            }
        }
    }

    let mut do_browse_lora = false;
    let mut do_apply_reload = false;
    let mut do_find_hf_loras = false;
    let mut do_inspect_repo: Option<String> = None;
    let mut do_use_lora: Option<String> = None;
    let mut do_clear_lora = false;
    let mut do_delete_cached: Option<String> = None;
    let mut do_jump_hub = false;

    ui.column().w_fill().gap(12).children(|ui| {
        // 1. Attached LoRA Editor Card
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(14)
            .gap(10)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .gap(8)
                    .children(|ui| {
                        ui.row().gap(8).items_center().children(|ui| {
                            ui.icon(IconName::Sparkle)
                                .size(16)
                                .text_color(palette.accent);
                            ui.text(t(lang, "Attached LoRA adapters")).font_semibold();
                        });

                        ui.row().gap(6).items_center().children(|ui| {
                            if !state.model.form.lora.trim().is_empty()
                                && ui.button(t(lang, "Detach")).ghost().small().clicked()
                            {
                                do_clear_lora = true;
                            }
                            let target_model = active_or_staged_model(state, local);
                            if !target_model.is_empty()
                                && ui
                                    .button(t(lang, "Apply & Reload"))
                                    .primary()
                                    .small()
                                    .icon(IconName::Refresh)
                                    .disabled(busy)
                                    .clicked()
                            {
                                do_apply_reload = true;
                            }
                        });
                    });

                if let Some(active_lora) = tm
                    .as_ref()
                    .and_then(|t| t.load.loaded.as_ref())
                    .and_then(|w| w.lora.as_deref())
                    .filter(|s| !s.is_empty())
                {
                    ui.row()
                        .w_fill()
                        .p(8)
                        .gap(8)
                        .bg(palette.bg)
                        .border(1, palette.border)
                        .rounded(6)
                        .items_center()
                        .children(|ui| {
                            ui.badge(t(lang, "serving")).success();
                            ui.text(active_lora).text_sm().mono().w_fill().truncate();
                        });
                }

                render_config_lora(ui, state, local, palette, &mut do_browse_lora);
            });

        // 2. Local Discovered LoRA Adapters Card
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(14)
            .gap(10)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .children(|ui| {
                        ui.text(t(lang, "Local discovered LoRA adapters"))
                            .font_semibold();
                        ui.text(format!("{} found", local_loras.len()))
                            .text_sm()
                            .mono()
                            .muted();
                    });

                if local_loras.is_empty() {
                    ui.text(t(
                        lang,
                        "No LoRA adapters discovered in cached or local model folders yet.",
                    ))
                    .text_sm()
                    .muted();
                } else {
                    ui.column()
                        .w_fill()
                        .bg(palette.bg)
                        .border(1, palette.border)
                        .rounded(6)
                        .children(|ui| {
                            for (idx, m) in local_loras.iter().enumerate() {
                                if idx > 0 {
                                    ui.separator();
                                }
                                let spec = if m.source == "hub" {
                                    m.name.clone()
                                } else if !m.path.is_empty() {
                                    m.path.clone()
                                } else {
                                    m.name.clone()
                                };
                                let attached = state.model.form.lora.trim() == spec.trim();
                                let confirming =
                                    local.confirm_delete_name.as_deref() == Some(m.name.as_str());
                                ui.key(("lora-local", &m.name, idx), |ui| {
                                    ui.row()
                                        .w_fill()
                                        .px(12)
                                        .py(8)
                                        .gap(8)
                                        .items_center()
                                        .children(|ui| {
                                            ui.column().w_fill().gap(2).children(|ui| {
                                                ui.row().gap(6).items_center().children(|ui| {
                                                    ui.text(if m.source == "hub" {
                                                        m.name.as_str()
                                                    } else {
                                                        base_name(
                                                            trim_trailing_sep(&spec, win_paths),
                                                            win_paths,
                                                        )
                                                    })
                                                    .font_medium();
                                                    if m.source == "hub" {
                                                        ui.badge(t(lang, "cached")).success();
                                                    } else {
                                                        ui.badge(t(lang, "local"));
                                                    }
                                                    if m.size > 0 {
                                                        ui.text(gb_bytes(m.size))
                                                            .text_sm()
                                                            .mono()
                                                            .muted();
                                                    }
                                                });
                                                ui.text(&spec)
                                                    .text_size(11.5)
                                                    .mono()
                                                    .muted()
                                                    .truncate()
                                                    .w_fill();
                                            });

                                            ui.row().gap(6).items_center().children(|ui| {
                                                if attached {
                                                    ui.badge(t(lang, "Attached")).success();
                                                } else if ui
                                                    .button(t(lang, "Attach"))
                                                    .primary()
                                                    .small()
                                                    .clicked()
                                                {
                                                    do_use_lora = Some(spec);
                                                }

                                                if m.source == "hub" {
                                                    if confirming {
                                                        if ui
                                                            .button(t(lang, "Confirm"))
                                                            .danger()
                                                            .small()
                                                            .clicked()
                                                        {
                                                            do_delete_cached = Some(m.name.clone());
                                                        }
                                                        if ui
                                                            .button(t(lang, "Cancel"))
                                                            .ghost()
                                                            .small()
                                                            .clicked()
                                                        {
                                                            local.confirm_delete_name = None;
                                                        }
                                                    } else if ui
                                                        .button(t(lang, "Delete"))
                                                        .ghost()
                                                        .small()
                                                        .icon(IconName::Trash)
                                                        .icon_only()
                                                        .tooltip(t(
                                                            lang,
                                                            "Delete from Hugging Face cache",
                                                        ))
                                                        .clicked()
                                                    {
                                                        local.confirm_delete_name =
                                                            Some(m.name.clone());
                                                    }
                                                }
                                            });
                                        });
                                });
                            }
                        });
                }
            });

        // 3. Hugging Face LoRA Discovery (`GET /v1/hub/loras` + `/v1/hub/lora?repo=...`)
        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(14)
            .gap(10)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .gap(8)
                    .children(|ui| {
                        ui.row().gap(8).items_center().children(|ui| {
                            ui.icon(IconName::Globe)
                                .size(16)
                                .text_color(palette.accent);
                            ui.text(t(lang, "LoRA adapters on Hugging Face"))
                                .font_semibold();
                            if state.model.lora_loading {
                                ui.spinner().size(14);
                            }
                        });
                        if ui
                            .button(t(lang, "Browse Hugging Face Hub →"))
                            .ghost()
                            .small()
                            .clicked()
                        {
                            do_jump_hub = true;
                        }
                    });

                ui.row().w_fill().gap(6).items_center().children(|ui| {
                    let inp = ui
                        .text_input(&mut state.model.lora_base_input)
                        .placeholder(t(lang, "Base model (org/name), or leave empty to auto-detect"))
                        .mono()
                        .small()
                        .w_fill()
                        .response();
                    if inp.submitted() {
                        do_find_hf_loras = true;
                    }
                    if ui
                        .button(t(lang, "Find adapters"))
                        .outline()
                        .small()
                        .icon(IconName::Search)
                        .loading(state.model.lora_loading)
                        .clicked()
                    {
                        do_find_hf_loras = true;
                    }
                });

                if let Some(ref err) = state.model.lora_error {
                    ui.alert(t_err(lang, err)).danger();
                }

                if let Some(ref loras_resp) = state.model.loras {
                    if let Some(ref base) = loras_resp.base
                        && !base.is_empty()
                    {
                        let from_note = loras_resp
                            .from
                            .as_deref()
                            .map(|f| format!(" ({f})"))
                            .unwrap_or_default();
                        ui.text(format!("Base model: {base}{from_note}"))
                            .text_sm()
                            .mono()
                            .muted();
                    }

                    if loras_resp.models.is_empty() {
                        let empty_txt = if loras_resp.base.as_deref().is_none_or(str::is_empty) {
                            t(
                                lang,
                                "Base model not detected. Type a Hugging Face base model (org/name) above.",
                            )
                        } else {
                            t(lang, "Hugging Face lists no LoRA adapters for this base model.")
                        };
                        ui.text(empty_txt).text_sm().muted();
                    } else {
                        let expanded = state.model.expanded_lora_repo.clone();
                        let detail_loading = state.model.lora_detail_loading;
                        let detail = state.model.lora_detail.clone();

                        ui.column()
                            .w_fill()
                            .bg(palette.bg)
                            .border(1, palette.border)
                            .rounded(6)
                            .children(|ui| {
                                for (idx, repo) in loras_resp.models.iter().enumerate() {
                                    if idx > 0 {
                                        ui.separator();
                                    }
                                    let is_open = expanded.as_deref() == Some(repo.id.as_str());
                                    ui.key(("hf-lora-repo", &repo.id), |ui| {
                                        ui.column().w_fill().children(|ui| {
                                            ui.row()
                                                .w_fill()
                                                .px(12)
                                                .py(8)
                                                .gap(8)
                                                .items_center()
                                                .justify_between()
                                                .children(|ui| {
                                                    ui.row().gap(6).items_center().children(|ui| {
                                                        if ui
                                                            .button(&repo.id)
                                                            .ghost()
                                                            .small()
                                                            .icon(if is_open {
                                                                IconName::ChevronDown
                                                            } else {
                                                                IconName::ChevronRight
                                                            })
                                                            .clicked()
                                                        {
                                                            do_inspect_repo = Some(repo.id.clone());
                                                        }
                                                        if repo.cached {
                                                            ui.badge(t(lang, "downloaded")).success();
                                                        }
                                                        if repo.gated {
                                                            ui.badge(t(lang, "gated")).warning();
                                                        }
                                                    });

                                                    ui.text(format!(
                                                        "♥ {}  ·  ↓ {}",
                                                        compact_count(Some(repo.likes)),
                                                        compact_count(Some(repo.downloads))
                                                    ))
                                                    .text_sm()
                                                    .mono()
                                                    .muted();
                                                });

                                            if is_open {
                                                ui.column()
                                                    .w_fill()
                                                    .px(24)
                                                    .pb(10)
                                                    .gap(6)
                                                    .children(|ui| {
                                                        if detail_loading {
                                                            ui.row().gap(6).items_center().children(|ui| {
                                                                ui.spinner().size(13);
                                                                ui.text(t(lang, "Inspecting adapters…"))
                                                                    .text_sm()
                                                                    .muted();
                                                            });
                                                        } else if let Some(ref det) = detail
                                                            && det.repo == repo.id
                                                        {
                                                            if det.adapters.is_empty() {
                                                                ui.text(t(
                                                                    lang,
                                                                    "No adapter_config.json found in this repository.",
                                                                ))
                                                                .text_sm()
                                                                .muted();
                                                            }
                                                            for ad in &det.adapters {
                                                                let chosen =
                                                                    state.model.form.lora.trim()
                                                                        == ad.name.trim();
                                                                ui.row()
                                                                    .w_fill()
                                                                    .p(8)
                                                                    .gap(8)
                                                                    .bg(palette.surface)
                                                                    .border(1, palette.border)
                                                                    .rounded(5)
                                                                    .items_center()
                                                                    .justify_between()
                                                                    .children(|ui| {
                                                                        ui.column().w_fill().gap(2).children(|ui| {
                                                                            ui.row().gap(6).items_center().children(|ui| {
                                                                                ui.text(if ad.folder.is_empty() {
                                                                                    "(top folder)"
                                                                                } else {
                                                                                    ad.folder.as_str()
                                                                                })
                                                                                .font_medium()
                                                                                .text_sm();
                                                                                if let Some(r) = ad.rank {
                                                                                    ui.badge(format!("r{r}"));
                                                                                }
                                                                                if let Some(sz) = ad.size.filter(|&s| s > 0) {
                                                                                    ui.badge(gb_bytes(sz));
                                                                                }
                                                                            });
                                                                            let desc = if let Some(ref why) = ad.why {
                                                                                format!("Cannot load: {why}")
                                                                            } else {
                                                                                let mut ps = Vec::new();
                                                                                if ad.layers > 0 {
                                                                                    ps.push(format!("{} layers", ad.layers));
                                                                                }
                                                                                if !ad.linears.is_empty() {
                                                                                    ps.push(ad.linears.join(", "));
                                                                                }
                                                                                if let Some(ref b) = ad.base {
                                                                                    ps.push(format!("trained on {b}"));
                                                                                }
                                                                                ps.join(" · ")
                                                                            };
                                                                            if !desc.is_empty() {
                                                                                ui.text(desc)
                                                                                    .text_size(11.5)
                                                                                    .muted()
                                                                                    .w_fill();
                                                                            }
                                                                        });

                                                                        if ad.why.is_none() {
                                                                            if chosen {
                                                                                ui.badge(t(lang, "Chosen")).success();
                                                                            } else if ui
                                                                                .button(t(lang, "Use"))
                                                                                .primary()
                                                                                .small()
                                                                                .clicked()
                                                                            {
                                                                                do_use_lora = Some(ad.name.clone());
                                                                            }
                                                                        }
                                                                    });
                                                            }
                                                        }
                                                    });
                                            }
                                        });
                                    });
                                }
                            });
                    }
                }
            });
    });

    if do_browse_lora {
        ui.show_file_dialog(
            FILE_DIALOG_LORA,
            FileDialog::open_folder().title("Select PEFT LoRA adapter folder"),
        );
    }
    if do_clear_lora {
        state.model.form.lora.clear();
        local.extra.lora_entries.clear();
    }
    if let Some(lora_spec) = do_use_lora {
        attach_lora(state, local, lora_spec.clone(), String::new());
        ui.toast("LoRA attached")
            .description(lora_spec)
            .success();
    }
    if do_apply_reload {
        let model_name = active_or_staged_model(state, local);
        let loaded_want = state
            .telemetry
            .as_ref()
            .and_then(|t| t.load.loaded.as_ref());
        let want = build_load_want_for_target(&model_name, loaded_want, &state.model.form);
        dispatch_load_request(state, want, true);
    }
    if do_find_hf_loras {
        let model_name = active_or_staged_model(state, local);
        local.last_lora_query_key = format!(
            "manual:{}:{}",
            state.model.lora_base_input.trim(),
            model_name
        );
        state.model.expanded_lora_repo = None;
        state.model.lora_detail = None;
        fetch_hub_loras(state, &model_name);
    }
    if let Some(repo_id) = do_inspect_repo {
        if state.model.expanded_lora_repo.as_deref() == Some(repo_id.as_str()) {
            state.model.expanded_lora_repo = None;
        } else {
            state.model.expanded_lora_repo = Some(repo_id.clone());
            let seq = state.next_request_seq();
            state.model.lora_detail_seq = seq;
            state.model.lora_detail_loading = true;
            state.model.lora_detail = None;
            state.send_cmd(WorkerCommand::HubLoraInspect {
                seq,
                repo_spec: repo_id,
            });
        }
    }
    if let Some(name) = do_delete_cached {
        local.confirm_delete_name = None;
        state.send_cmd(WorkerCommand::DeleteCached { name });
    }
    if do_jump_hub {
        state.model.library_tab = ModelsTab::Hub;
        local.subtab = LibrarySubTab::Hub;
        local.last_models_tab = Some(ModelsTab::Hub);
        state.persist_store();
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_load_want_defaults_and_reserves_respect_has_loaded() {
        let form = LoadFormState::default();

        let fresh = build_load_want("org/qwen:Q4_K_M", &form, false);
        assert_eq!(fresh.model, "org/qwen:Q4_K_M");
        assert_eq!(fresh.ctx, None);
        assert_eq!(fresh.kv.as_deref(), Some("auto"));
        assert_eq!(fresh.kv_ram, Some(AutoOrF64::Auto));
        assert_eq!(fresh.kv_gpu, None);
        assert_eq!(fresh.vram_reserve, None);
        assert_eq!(fresh.ram_reserve, None);
        assert_eq!(fresh.speculative, Some(true));
        assert_eq!(fresh.lookup, Some(true));
        assert_eq!(fresh.vision, Some(true));
        assert_eq!(fresh.vision_device.as_deref(), Some("disk"));
        assert_eq!(fresh.vision_quant.as_deref(), Some("q8"));

        let reload = build_load_want("org/qwen:Q4_K_M", &form, true);
        assert_eq!(reload.kv_gpu, Some(AutoOrU32::Auto));
        assert_eq!(reload.vram_reserve, Some(AutoOrF64::Auto));
        assert_eq!(reload.ram_reserve, Some(AutoOrF64::Auto));
    }

    #[test]
    fn form_of_and_build_load_want_roundtrip_all_options() {
        let form = LoadFormState {
            ctx: "32768".into(),
            kv: "nvfp4".into(),
            kv_ram: "8.5".into(),
            kv_gpu: "16384".into(),
            vram_reserve: "1.25".into(),
            ram_reserve: "4".into(),
            name: "my-qwen".into(),
            prefer: Some("quality".into()),
            shards: vec!["/models/part2.gguf".into()],
            spec: true,
            draft_source: DraftSourceMode::Custom,
            drafter: "org/dflash2-draft".into(),
            drafter_kind: "dflash2".into(),
            draft_auto: false,
            saved_drafter: None,
            saved_drafters: Vec::new(),
            width: "8".into(),
            draft_head: "full".into(),
            draft_weights: "q8".into(),
            lookup: false,
            draft_trees: "on".into(),
            vision: true,
            vision_source: VisionSourceMode::Custom,
            mmproj: "/models/mmproj.gguf".into(),
            vision_device: "host".into(),
            vision_quant: "exact".into(),
            vision_max_tokens: "512".into(),
            lora: "/loras/coding".into(),
        };

        let want = build_load_want("/models/qwen.gguf", &form, true);
        assert_eq!(want.ctx, Some(CtxSetting::Tokens(32768)));
        assert_eq!(want.kv.as_deref(), Some("nvfp4"));
        assert_eq!(want.kv_ram, Some(AutoOrF64::Value(8.5)));
        assert_eq!(want.kv_gpu, Some(AutoOrU32::Value(16384)));
        assert_eq!(want.vram_reserve, Some(AutoOrF64::Value(1.25)));
        assert_eq!(want.ram_reserve, Some(AutoOrF64::Value(4.0)));
        assert_eq!(want.drafter.as_deref(), Some("dflash2"));
        assert_eq!(want.drafters, vec!["org/dflash2-draft"]);
        assert_eq!(want.width, Some(8));
        assert_eq!(want.draft_trees, Some(true));
        assert_eq!(want.lookup, Some(false));
        assert_eq!(want.draft_head.as_deref(), Some("full"));
        assert_eq!(want.draft_weights.as_deref(), Some("q8"));
        assert_eq!(want.mmproj.as_deref(), Some("/models/mmproj.gguf"));
        assert_eq!(want.vision_device.as_deref(), Some("host"));
        assert_eq!(want.vision_quant.as_deref(), Some("exact"));
        assert_eq!(want.vision_max_tokens, Some(512));
        assert_eq!(want.lora.as_deref(), Some("/loras/coding"));
        assert_eq!(want.name.as_deref(), Some("my-qwen"));

        let roundtripped = form_of(&want);
        assert_eq!(count_form_changes(Some(&want), &roundtripped).total(), 0);

        let mut modified = roundtripped.clone();
        modified.ctx = "max".into();
        modified.lora = String::new();
        let diff = count_form_changes(Some(&want), &modified);
        assert_eq!(diff.general, 1);
        assert_eq!(diff.lora, 1);
        assert_eq!(diff.total(), 2);
    }

    #[test]
    fn cli_command_preview_minimal_and_full_flags() {
        let default_want = build_load_want("org/qwen:Q4_K_M", &LoadFormState::default(), false);
        let extra = ExtraCliOptions::default();

        let sh_min = build_cli_command(
            &default_want,
            &extra,
            ShellKind::Bash,
            "http://127.0.0.1:8080",
        );
        assert_eq!(sh_min, "flyx serve org/qwen:Q4_K_M");

        let ps_min = build_cli_command(
            &default_want,
            &extra,
            ShellKind::PowerShell,
            "http://127.0.0.1:9090",
        );
        assert_eq!(ps_min, "flyx serve org/qwen:Q4_K_M --port 9090");

        let full_form = LoadFormState {
            ctx: "max".into(),
            kv: "fp8".into(),
            kv_ram: "4".into(),
            kv_gpu: "8192".into(),
            vram_reserve: "1.5".into(),
            ram_reserve: "2".into(),
            name: "qwen-coder".into(),
            spec: true,
            draft_source: DraftSourceMode::Custom,
            drafter: "org/draft-model".into(),
            drafter_kind: "dflash2".into(),
            width: "6".into(),
            draft_head: "full".into(),
            draft_weights: "nvfp4".into(),
            lookup: false,
            draft_trees: "on".into(),
            vision: true,
            vision_source: VisionSourceMode::Custom,
            mmproj: "/path/with space/mmproj.gguf".into(),
            vision_device: "gpu".into(),
            vision_quant: "nvfp4".into(),
            vision_max_tokens: "256".into(),
            lora: "/loras/my adapter".into(),
            ..Default::default()
        };
        let full_want = build_load_want("/models/my model.gguf", &full_form, true);
        let full_extra = ExtraCliOptions {
            kv_method: "strata".into(),
            sampling_profile: "thinking_coding".into(),
            chat_template_kwargs: r#"{"enable_thinking":false}"#.into(),
            backend_opts: "foo=bar".into(),
            backend: "cuda".into(),
            lora_entries: Vec::new(),
        };

        let sh_full = build_cli_command(
            &full_want,
            &full_extra,
            ShellKind::Bash,
            "http://127.0.0.1:8080",
        );
        assert!(sh_full.contains("flyx serve '/models/my model.gguf'"));
        assert!(sh_full.contains("--ctx max"));
        assert!(sh_full.contains("--kv fp8"));
        assert!(sh_full.contains("--kv-ram 4"));
        assert!(sh_full.contains("--kv-gpu 8192"));
        assert!(sh_full.contains("--kv-method strata"));
        assert!(sh_full.contains("--vram-reserve 1.5"));
        assert!(sh_full.contains("--ram-reserve 2"));
        assert!(sh_full.contains("--drafter dflash2"));
        assert!(sh_full.contains("--drafter-file org/draft-model"));
        assert!(sh_full.contains("--width 6"));
        assert!(sh_full.contains("--draft-trees"));
        assert!(sh_full.contains("--no-lookup"));
        assert!(sh_full.contains("--backend-opt draft_head=full"));
        assert!(sh_full.contains("--backend-opt draft_weights=nvfp4"));
        assert!(sh_full.contains("--lora '/loras/my adapter'"));
        assert!(sh_full.contains("--mmproj '/path/with space/mmproj.gguf'"));
        assert!(sh_full.contains("--vision-device gpu"));
        assert!(sh_full.contains("--vision-quant nvfp4"));
        assert!(sh_full.contains("--vision-max-tokens 256"));
        assert!(sh_full.contains("--sampling-profile thinking_coding"));
        assert!(sh_full.contains("--chat-template-kwargs '{\"enable_thinking\":false}'"));
        assert!(sh_full.contains("--backend cuda"));
        assert!(sh_full.contains("--backend-opt foo=bar"));
        assert!(sh_full.contains("--name qwen-coder"));
        assert!(!sh_full.contains("--port"));
    }

    #[test]
    fn cli_command_handles_disabled_spec_vision_and_ps51_quoting() {
        let form = LoadFormState {
            spec: false,
            vision: false,
            draft_trees: "off".into(),
            ..Default::default()
        };
        let want = build_load_want(r"C:\models\my folder\", &form, false);

        let ps_cmd = build_cli_command(
            &want,
            &ExtraCliOptions::default(),
            ShellKind::PowerShell,
            "http://127.0.0.1:8080",
        );
        assert!(ps_cmd.starts_with("Start-Process flyx -NoNewWindow -Wait -ArgumentList "));
        assert!(ps_cmd.contains("--no-spec"));
        assert!(ps_cmd.contains("--no-vision"));
        assert!(ps_cmd.contains("--no-draft-trees"));
    }

    #[test]
    fn path_breadcrumbs_parent_and_hub_detection() {
        assert_eq!(
            path_breadcrumbs(r"C:\models\qwen\v2", true),
            vec![
                (r"C:\".into(), r"C:\".into()),
                ("models".into(), r"C:\models".into()),
                ("qwen".into(), r"C:\models\qwen".into()),
                ("v2".into(), r"C:\models\qwen\v2".into()),
            ]
        );
        assert_eq!(
            path_breadcrumbs("/home/user/models", false),
            vec![
                ("/".into(), "/".into()),
                ("home".into(), "/home".into()),
                ("user".into(), "/home/user".into()),
                ("models".into(), "/home/user/models".into()),
            ]
        );
        assert_eq!(
            parent_dir(r"C:\models\qwen", true).as_deref(),
            Some(r"C:\models")
        );
        assert_eq!(parent_dir(r"C:\models", true).as_deref(), Some(r"C:\"));
        assert_eq!(parent_dir(r"C:\", true), None);
        assert_eq!(parent_dir("/home/user", false).as_deref(), Some("/home"));
        assert_eq!(parent_dir("/", false), None);

        assert!(is_hub_spec("Qwen/Qwen3-8B:Q4_K_M"));
        assert!(is_hub_spec("org/repo@main"));
        assert!(!is_hub_spec("sub/model.gguf"));
        assert!(!is_hub_spec(r"C:\models\a.gguf"));
        assert!(!is_hub_spec("/abs/path/a.gguf"));
    }

    #[test]
    fn switching_models_isolates_prior_model_companions_and_shards() {
        let served = LoadWant {
            model: "org/model-a:Q4_K_M".into(),
            ctx: Some(CtxSetting::Tokens(32768)),
            kv: Some("fp8".into()),
            drafter: Some("dflash2".into()),
            drafters: vec!["org/model-a-draft".into()],
            mmproj: Some("/models/model-a-mmproj.gguf".into()),
            lora: Some("/loras/model-a-lora".into()),
            name: Some("model-a-api".into()),
            prefer: Some("quality".into()),
            shards: vec!["/models/a-part2.gguf".into()],
            speculative: Some(true),
            vision: Some(true),
            ..Default::default()
        };
        let mut form = form_of(&served);

        // Reloading the same model preserves shards, prefer, companions, and API name.
        let same_reload = build_load_want_for_target("org/model-a:Q4_K_M", Some(&served), &form);
        assert_eq!(same_reload.shards, vec!["/models/a-part2.gguf"]);
        assert_eq!(same_reload.prefer.as_deref(), Some("quality"));
        assert_eq!(same_reload.drafters, vec!["org/model-a-draft"]);
        assert_eq!(same_reload.mmproj.as_deref(), Some("/models/model-a-mmproj.gguf"));
        assert_eq!(same_reload.lora.as_deref(), Some("/loras/model-a-lora"));
        assert_eq!(same_reload.name.as_deref(), Some("model-a-api"));

        // Switching to a different model keeps general settings (ctx/kv) but drops model-a companions/shards/prefer.
        let switch_clean = build_load_want_for_target("org/model-b:Q4_K_M", Some(&served), &form);
        assert_eq!(switch_clean.ctx, Some(CtxSetting::Tokens(32768)));
        assert_eq!(switch_clean.kv.as_deref(), Some("fp8"));
        assert!(switch_clean.shards.is_empty());
        assert_eq!(switch_clean.prefer, None);
        assert!(switch_clean.drafters.is_empty());
        assert_eq!(switch_clean.mmproj, None);
        assert_eq!(switch_clean.lora, None);
        assert_eq!(switch_clean.name, None);

        // Explicitly picking a new drafter or LoRA before switching carries the new pick onto model-b.
        form.draft_source = DraftSourceMode::Custom;
        form.drafter = "org/model-b-draft".into();
        form.drafter_kind = "eagle4".into();
        form.lora = "/loras/model-b-lora".into();
        let switch_with_picks =
            build_load_want_for_target("org/model-b:Q4_K_M", Some(&served), &form);
        assert_eq!(switch_with_picks.drafters, vec!["org/model-b-draft"]);
        assert_eq!(switch_with_picks.drafter.as_deref(), Some("eagle4"));
        assert_eq!(switch_with_picks.lora.as_deref(), Some("/loras/model-b-lora"));
        assert_eq!(switch_with_picks.mmproj, None);
    }
}
