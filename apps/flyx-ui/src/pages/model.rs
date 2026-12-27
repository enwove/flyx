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
use crate::components::vram_modal::render_vram_apps;
use crate::format::{
    ago, base_name, context_limit_summary, fetch_eta_secs, fmt_u64, gb,
    gb_bytes, gib_of, is_vram_error, mem, now_unix_s, parse_vram_needed_bytes, ps_arg,
    ps_quote, secs, sh_arg, short_device,
};
use crate::i18n::{t, t_err};
use crate::pages::model_hub;
use crate::state::{
    AppState, ConfirmAction, DraftSourceMode, LoadFormState, ModelGearMode, ModelSettingsTab,
    ModelView, ShellKind, VisionSourceMode,
};
use crate::storage::ModelsTab;
use crate::theme::FlyxPalette;
use cpui::{FileDialog, FileDialogOutcome, IconName, Ui};
use std::cell::RefCell;
use std::collections::BTreeMap;

mod lora;
mod served;
mod settings;

const GEAR_DIALOG_KEY: &str = "flyx-model-gear";
const FILE_DIALOG_MODEL: &str = "flyx-model-browse-file";
const FILE_DIALOG_FOLDER: &str = "flyx-model-browse-folder";
const FILE_DIALOG_DRAFTER: &str = "flyx-model-browse-drafter";
const FILE_DIALOG_MMPROJ: &str = "flyx-model-browse-mmproj";
const FILE_DIALOG_LORA: &str = "flyx-model-browse-lora";

const FILE_DRAFTER_KINDS: &[&str] = &["mtp", "dflash2", "dflash", "dspark", "dspine", "eagle4"];

/// What a load says a drafter came from when it is a layer of the model's own.
const MODEL_FILE: &str = "model file";

const DRAFT_WIDTHS: &[(&str, &str)] = &[
    ("", "Auto (chosen each round)"),
    ("1", "1"),
    ("2", "2"),
    ("3", "3"),
    ("4", "4"),
    ("5", "5"),
    ("6", "6"),
    ("7", "7"),
    ("8", "8"),
    ("12", "12"),
    ("16", "16"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum LibrarySubTab {
    #[default]
    Local,
    Hub,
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

#[derive(Debug, Default)]
struct ModelUiLocal {
    subtab: LibrarySubTab,
    subtab_initialized: bool,
    last_models_tab: Option<ModelsTab>,
    /// Not said until shown first: then open if a setting in it is not the default.
    advanced_open: Option<bool>,
    draft_advanced_open: bool,
    command_open: bool,
    type_filter: LocalTypeFilter,
    model_path_input: String,
    lora_hub: lora::LoraHub,
    confirm_delete_name: Option<String>,
    last_drafter_probed: String,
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

/// The `--auto` level a form field or a load holds: `aggressive`, else `default` (blank, null and unknown alike).
pub fn auto_level(v: Option<&str>) -> &'static str {
    if v.map(str::trim) == Some("aggressive") {
        "aggressive"
    } else {
        "default"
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
    let auto = if auto_level(w.auto.as_deref()) == "aggressive" {
        "aggressive".to_owned()
    } else {
        String::new()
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
        auto,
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
        has_loaded.then_some(CtxSetting::Tokens(0))
    };

    // "default" for a blank field, as the form shows it: null would keep the server's --auto
    let auto = Some(auto_level(Some(&f.auto)).to_owned());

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
        _ => has_loaded.then(|| "pick".to_owned()),
    };

    let draft_weights = match norm_draft_weights(Some(f.draft_weights.trim())) {
        "" => has_loaded.then(|| "auto".to_owned()),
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
        .filter(|&n| n >= 16)
        .or_else(|| has_loaded.then_some(0));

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
        auto,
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
    fn norm_ctx(c: Option<&CtxSetting>) -> Option<&CtxSetting> {
        match c {
            Some(CtxSetting::Tokens(0)) => None,
            other => other,
        }
    }
    if norm_ctx(before.ctx.as_ref()) != norm_ctx(after.ctx.as_ref()) {
        diff.general += 1;
    }
    if auto_level(before.auto.as_deref()) != auto_level(after.auto.as_deref()) {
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
    let norm_head = |v: Option<&str>| if v == Some("full") { "full" } else { "" };
    if norm_head(before.draft_head.as_deref()) != norm_head(after.draft_head.as_deref()) {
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

    if auto_level(want.auto.as_deref()) == "aggressive" {
        parts.push("--auto aggressive".to_owned());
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
        && head != "pick"
    {
        parts.push(format!("--backend-opt draft_head={head}"));
    }
    if let Some(weights) = want.draft_weights.as_deref()
        && !weights.is_empty()
        && weights != "auto"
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

    let library = state.model.view == ModelView::Library;
    let page = ui.column().w_fill().gap(16);
    let page = if library { page.h_fill() } else { page };
    page.children(|ui| {
        let lang = state.lang;
        let views = [
            (ModelView::Current, t(lang, "Current model")),
            (ModelView::Library, t(lang, "Model library")),
        ];
        ui.tabs(&mut state.model.view, &views).line();

        if library {
            render_library_section(ui, state, &mut local, palette);
        } else {
            served::render(ui, state, &mut local);
            // One at a time: both change the same settings.
            if state.model.gear_modal.is_none() {
                settings::render(ui, state, &mut local);
            }
        }
    });

    settings::render_dialog(ui, state, &mut local);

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
            state.model.selected_local_path = Some(s.clone());
            state.model.selected_file = Some(s);
            state.model.gear_modal = Some(ModelGearMode::Library);
        }
    }

    if let Some(outcome) = ui.file_dialog_outcome(FILE_DIALOG_FOLDER) {
        let chosen = match outcome {
            FileDialogOutcome::Chosen(paths) => paths.first().cloned(),
            FileDialogOutcome::Unavailable => {
                // Fall back to server-side native folder picker (POST /v1/hub/dir).
                state.model.picking_dir = true;
                state.send_cmd(WorkerCommand::PickHubDir {
                    title: Some("Choose a model folder".to_owned()),
                    start: (!state.model.dir_path_input.trim().is_empty())
                        .then(|| state.model.dir_path_input.clone()),
                });
                None
            }
            _ => None,
        };
        if let Some(path) = chosen {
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
            state.model.form.lora = s;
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

    // 2. Auto-sync `state.model.form` from `telemetry.load.loaded` when not busy
    let (loaded_want, busy) = match state.telemetry.as_ref() {
        Some(tm) => {
            let has_id = tm.model.id.as_deref().is_some_and(|s| !s.is_empty());
            let lw = if has_id { tm.load.loaded.clone() } else { None };
            (lw, tm.load.state.is_busy())
        }
        None => (None, false),
    };

    if !busy {
        match loaded_want {
            Some(ref lw) => {
                let key = serde_json::to_string(lw).unwrap_or_default();
                if state.model.synced_loaded_key.as_deref() != Some(key.as_str()) {
                    state.model.form = form_of(lw);
                    state.model.synced_loaded_key = Some(key);
                    local.model_path_input = lw.model.clone();
                    local.advanced_open = None;
                }
            }
            None => {
                if state.model.synced_loaded_key.is_some() {
                    state.model.form = LoadFormState::default();
                    state.model.synced_loaded_key = None;
                    local.advanced_open = None;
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

    // 3. Auto-fetch local cached catalog on first open
    if state.model.cached.is_none()
        && !state.model.cached_loading
        && state.model.cached_error.is_none()
        && state.telemetry.is_some()
    {
        state.refresh_cached_models();
    }

    // 4. Auto-open start points or first local folder once catalog arrives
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
        state.confirm_action = Some(ConfirmAction::ReloadModel(Box::new(want)));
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
    show_settings(state, ModelSettingsTab::Speculative);
    if state.model.form.drafter_kind.is_empty() {
        trigger_drafter_probe(state, local, &spec);
    }
}

fn apply_vision_pick(state: &mut AppState, path: String) {
    state.model.form.vision = true;
    state.model.form.vision_source = VisionSourceMode::Custom;
    state.model.form.mmproj = path;
    show_settings(state, ModelSettingsTab::Vision);
}

/// Turns to `tab` of the served model's settings; with none served they wait for the next load's.
fn show_settings(state: &mut AppState, tab: ModelSettingsTab) {
    state.model.settings_tab = tab;
    if state.telemetry.as_ref().is_some_and(|t| t.model.id.is_some()) {
        state.model.view = ModelView::Current;
    }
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
            }
        }

        match local.subtab {
            LibrarySubTab::Local => {
                render_local_library(ui, state, local, palette);
            }
            LibrarySubTab::Hub => {
                model_hub::render(ui, state);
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
            state.model.selected_file = Some(spec);
            state.model.settings_tab = ModelSettingsTab::General;
            state.model.gear_modal = Some(ModelGearMode::Library);
        }
    }
    if let Some((spec, kind)) = do_draft_entry {
        apply_drafter_pick(state, local, spec.clone(), kind.as_deref());
        ui.toast("Drafter selected")
            .description(spec)
            .success();
    }
    if let Some(path) = do_vision_entry {
        apply_vision_pick(state, path.clone());
        ui.toast("Vision projector attached")
            .description(path)
            .success();
    }
    if let Some(path) = do_lora_entry {
        state.model.form.lora.clone_from(&path);
        show_settings(state, ModelSettingsTab::Lora);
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
        assert_eq!(fresh.auto.as_deref(), Some("default"));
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
        assert_eq!(reload.ctx, Some(CtxSetting::Tokens(0)));
        assert_eq!(reload.kv_gpu, Some(AutoOrU32::Auto));
        assert_eq!(reload.vram_reserve, Some(AutoOrF64::Auto));
        assert_eq!(reload.ram_reserve, Some(AutoOrF64::Auto));
        assert_eq!(reload.draft_head.as_deref(), Some("pick"));
        assert_eq!(reload.draft_weights.as_deref(), Some("auto"));
        assert_eq!(reload.vision_max_tokens, Some(0));
    }

    #[test]
    fn form_of_and_build_load_want_roundtrip_all_options() {
        let form = LoadFormState {
            ctx: "32768".into(),
            auto: "aggressive".into(),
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
        assert_eq!(want.auto.as_deref(), Some("aggressive"));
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
        assert_eq!(roundtripped.auto, "aggressive");
        assert_eq!(count_form_changes(Some(&want), &roundtripped).total(), 0);

        let mut modified = roundtripped.clone();
        modified.ctx = "max".into();
        modified.auto = String::new();
        modified.lora = String::new();
        let diff = count_form_changes(Some(&want), &modified);
        assert_eq!(diff.general, 2);
        assert_eq!(diff.lora, 1);
        assert_eq!(diff.total(), 3);

        // The server names the level of every load it reports: "default" is the blank field.
        let served_default = LoadWant {
            auto: Some("default".into()),
            ..want.clone()
        };
        assert_eq!(form_of(&served_default).auto, "");
        assert_eq!(count_form_changes(Some(&served_default), &modified).general, 1);
    }

    #[test]
    fn cli_command_preview_minimal_and_full_flags() {
        let default_want = build_load_want("org/qwen:Q4_K_M", &LoadFormState::default(), false);

        let sh_min = build_cli_command(
            &default_want,
            ShellKind::Bash,
            "http://127.0.0.1:8080",
        );
        assert_eq!(sh_min, "flyx serve org/qwen:Q4_K_M");

        let ps_min = build_cli_command(
            &default_want,
            ShellKind::PowerShell,
            "http://127.0.0.1:9090",
        );
        assert_eq!(ps_min, "flyx serve org/qwen:Q4_K_M --port 9090");

        let full_form = LoadFormState {
            ctx: "max".into(),
            auto: "aggressive".into(),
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

        let sh_full = build_cli_command(
            &full_want,
            ShellKind::Bash,
            "http://127.0.0.1:8080",
        );
        assert!(sh_full.contains("flyx serve '/models/my model.gguf'"));
        assert!(sh_full.contains("--ctx max"));
        assert!(sh_full.contains("--auto aggressive"));
        assert!(sh_full.contains("--kv fp8"));
        assert!(sh_full.contains("--kv-ram 4"));
        assert!(sh_full.contains("--kv-gpu 8192"));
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
