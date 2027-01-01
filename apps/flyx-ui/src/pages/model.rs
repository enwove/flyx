// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The Model page: the model served, its load and its settings, or the library to choose one from;
//! and what a load asks the server for, with the command line that says the same.

use crate::api::types::{
    ActiveDrafterSource, AutoOrF64, AutoOrU32, CtxSetting, DeviceMemKind, KnownDrafter, LoadStateKind, LoadWant, LocalModelEntry, TelemetrySnapshot,
};
use crate::api::worker::WorkerCommand;
use crate::components::vram_modal::render_vram_apps;
use crate::format::{
    base_name, context_limit_summary, fetch_eta_secs, fmt_u64, gb,
    gb_bytes, is_vram_error, mem, parse_vram_needed_bytes, ps_arg,
    ps_quote, secs, sh_arg, short_device,
};
use crate::i18n::{t, t_err};
use crate::state::{
    AppState, ConfirmAction, DraftSourceMode, LoadFormState, ModelGearMode, ModelSettingsTab,
    ModelView, ShellKind, VisionSourceMode,
};
use crate::theme::FlyxPalette;
use cpui::{FileDialog, FileDialogOutcome, IconName, Ui};
use std::cell::RefCell;

mod hub;
mod library;
mod lora;
mod served;
mod settings;

const GEAR_DIALOG_KEY: &str = "flyx-model-gear";
const FILE_DIALOG_MODEL: &str = "flyx-model-browse-file";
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

#[derive(Debug, Default)]
struct ModelUiLocal {
    /// Not said until shown first: then open if a setting in it is not the default.
    advanced_open: Option<bool>,
    draft_advanced_open: bool,
    command_open: bool,
    model_path_input: String,
    lora_hub: lora::LoraHub,
    last_drafter_probed: String,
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
        "" => "Drafter",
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

/// The `--workload` a form field or a load names; `auto`, blank and null alike name none.
fn named_workload(v: Option<&str>) -> Option<&str> {
    v.map(str::trim).filter(|kind| !matches!(*kind, "" | "auto"))
}

/// The `--first-output-weight` a load gives; `auto` and null alike give none.
fn given_weight(v: Option<AutoOrF64>) -> Option<f64> {
    match v {
        Some(AutoOrF64::Value(weight)) => Some(weight),
        _ => None,
    }
}

/// The `workload` and `first_output_weight` a load posts for the form. A blank field posts `auto` beside a loaded
/// model, which clears the setting whatever the server's flags say, and nothing before any load, which keeps them.
pub fn posted_objective(
    f: &LoadFormState,
    has_loaded: bool,
) -> (Option<String>, Option<AutoOrF64>) {
    let workload = named_workload(Some(&f.workload))
        .or_else(|| has_loaded.then_some("auto"))
        .map(str::to_owned);
    // A number goes as typed: the server says why it refuses one.
    let first_output_weight = match f.first_output_weight.trim().parse::<f64>() {
        Ok(v) if v.is_finite() => Some(AutoOrF64::Value(v)),
        _ => has_loaded.then_some(AutoOrF64::Auto),
    };
    (workload, first_output_weight)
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
        workload: named_workload(w.workload.as_deref())
            .unwrap_or_default()
            .to_owned(),
        // Every digit: a rounded weight would load as another one.
        first_output_weight: given_weight(w.first_output_weight)
            .map(|v| v.to_string())
            .unwrap_or_default(),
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

    let (workload, first_output_weight) = posted_objective(f, has_loaded);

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
        workload,
        first_output_weight,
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
        let mut want = build_load_want(target_model, form, true);
        // A failed first load may have left either field to the server. Retry it that way while the field
        // stays blank. A remembered "auto", on the other hand, must still override the server's flag.
        if base.workload.is_none() && want.workload.as_deref() == Some("auto") {
            want.workload = None;
        }
        if base.first_output_weight.is_none() && want.first_output_weight == Some(AutoOrF64::Auto) {
            want.first_output_weight = None;
        }
        return want;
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
    if named_workload(before.workload.as_deref()) != named_workload(after.workload.as_deref()) {
        diff.general += 1;
    }
    if given_weight(before.first_output_weight) != given_weight(after.first_output_weight) {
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

    if let Some(workload) = named_workload(want.workload.as_deref()) {
        parts.push(format!("--workload {workload}"));
    }
    if let Some(weight) = given_weight(want.first_output_weight) {
        parts.push(format!("--first-output-weight {weight}"));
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

pub(super) fn is_served_entry(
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

// ============================================================================
// Top-Level Page Entrypoint
// ============================================================================

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let mut local = LOCAL_UI
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default();

    poll_file_dialogs(ui, state, &mut local);
    sync_state(state, &mut local);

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
            library::render(ui, state);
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
    // Auto-sync `state.model.form` from `telemetry.load.loaded` when not busy
    let (loaded_want, busy) = match state.telemetry.as_ref() {
        Some(tm) => {
            let has_id = tm.model.id.as_deref().is_some_and(|s| !s.is_empty());
            let lw = if has_id { tm.load.loaded.clone() } else { None };
            (lw, tm.load.state.is_busy())
        }
        None => (None, false),
    };

    if !busy {
        // A retry edits its own request. Keep the served form current behind the dialog.
        let form = local.gear_stash.as_mut().unwrap_or(&mut state.model.form);
        match loaded_want {
            Some(ref lw) => {
                let key = serde_json::to_string(lw).unwrap_or_default();
                if state.model.synced_loaded_key.as_deref() != Some(key.as_str()) {
                    *form = form_of(lw);
                    state.model.synced_loaded_key = Some(key);
                    local.model_path_input = lw.model.clone();
                    local.advanced_open = None;
                }
            }
            None => {
                if state.model.synced_loaded_key.is_some() {
                    *form = LoadFormState::default();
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

    // Auto-fetch local cached catalog on first open
    if state.model.cached.is_none()
        && !state.model.cached_loading
        && state.model.cached_error.is_none()
        && state.telemetry.is_some()
    {
        state.refresh_cached_models();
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

pub(super) fn dispatch_load_request(state: &mut AppState, want: LoadWant, confirm_if_served: bool) {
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
        assert_eq!(fresh.workload, None);
        assert_eq!(fresh.first_output_weight, None);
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
        assert_eq!(reload.workload.as_deref(), Some("auto"));
        assert_eq!(reload.first_output_weight, Some(AutoOrF64::Auto));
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
            workload: "agent".into(),
            first_output_weight: "2.5".into(),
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
        assert_eq!(want.workload.as_deref(), Some("agent"));
        assert_eq!(want.first_output_weight, Some(AutoOrF64::Value(2.5)));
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
        assert_eq!(roundtripped.workload, "agent");
        assert_eq!(roundtripped.first_output_weight, "2.5");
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
            workload: "batch".into(),
            first_output_weight: "2.5".into(),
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
        assert!(sh_full.contains("--workload batch"));
        assert!(sh_full.contains("--first-output-weight 2.5"));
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
    fn parent_dir_and_hub_detection() {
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
            workload: Some("chat".into()),
            first_output_weight: Some(AutoOrF64::Value(0.5)),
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
        assert_eq!(same_reload.workload.as_deref(), Some("chat"));
        assert_eq!(same_reload.first_output_weight, Some(AutoOrF64::Value(0.5)));

        // Switching to a different model keeps general settings (ctx/kv/workload/weight) but drops model-a companions/shards/prefer.
        let switch_clean = build_load_want_for_target("org/model-b:Q4_K_M", Some(&served), &form);
        assert_eq!(switch_clean.ctx, Some(CtxSetting::Tokens(32768)));
        assert_eq!(switch_clean.kv.as_deref(), Some("fp8"));
        assert_eq!(switch_clean.workload.as_deref(), Some("chat"));
        assert_eq!(switch_clean.first_output_weight, Some(AutoOrF64::Value(0.5)));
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

    #[test]
    fn workload_and_first_output_weight_are_posted_read_back_and_cleared() {
        let with = |workload: &str, weight: &str| LoadFormState {
            workload: workload.into(),
            first_output_weight: weight.into(),
            ..Default::default()
        };
        let body = |workload: &str, weight: &str, has_loaded: bool| {
            serde_json::to_value(build_load_want("m", &with(workload, weight), has_loaded)).unwrap()
        };

        // Blank: absent before any load (the server's flags hold), "auto" beside a loaded model.
        let fresh = body("", "", false);
        assert_eq!(fresh.get("workload"), None);
        assert_eq!(fresh.get("first_output_weight"), None);
        let cleared = body("", "", true);
        assert_eq!(cleared["workload"], "auto");
        assert_eq!(cleared["first_output_weight"], "auto");

        // A number goes as typed, one the server refuses too; what is no number is blank.
        let given = body("agent", "0", false);
        assert_eq!(given["workload"], "agent");
        assert_eq!(given["first_output_weight"], 0.0);
        assert_eq!(body("", " 2.5 ", true)["first_output_weight"], 2.5);
        assert_eq!(body("", "-1", true)["first_output_weight"], -1.0);
        assert_eq!(body("", "abc", false).get("first_output_weight"), None);
        assert_eq!(body("", "abc", true)["first_output_weight"], "auto");
        assert_eq!(body("", "inf", true)["first_output_weight"], "auto");

        // GET /v1/load's "loaded": a workload or a weight not given is "auto", both blank here.
        let read = |json: &str| form_of(&serde_json::from_str::<LoadWant>(json).unwrap());
        let none = read(r#"{"model": "m", "workload": "auto", "first_output_weight": "auto"}"#);
        assert_eq!((none.workload.as_str(), none.first_output_weight.as_str()), ("", ""));
        let auto = read(r#"{"model": "m", "workload": "auto", "first_output_weight": 10}"#);
        assert_eq!((auto.workload.as_str(), auto.first_output_weight.as_str()), ("", "10"));
        let batch = read(r#"{"model": "m", "workload": "batch", "first_output_weight": 1e-4}"#);
        assert_eq!((batch.workload.as_str(), batch.first_output_weight.as_str()), ("batch", "0.0001"));

        // Each is one change of the General settings, set or cleared; a blank beside a load that gave none is none.
        let plain: LoadWant =
            serde_json::from_str(r#"{"model": "m", "workload": "auto", "first_output_weight": "auto"}"#)
                .unwrap();
        assert_eq!(count_form_changes(Some(&plain), &none).total(), 0);
        let edited = with("chat", "0.0001");
        assert_eq!(count_form_changes(Some(&plain), &edited).general, 2);
        let served = build_load_want("m", &edited, true);
        assert_eq!(count_form_changes(Some(&served), &edited).total(), 0);
        assert_eq!(count_form_changes(Some(&served), &with("chat", "0.0002")).general, 1);
        assert_eq!(count_form_changes(Some(&served), &with("", "")).general, 2);

        // The preview names what is given, and nothing once both are cleared.
        let preview = |form: &LoadFormState| {
            build_cli_command(
                &build_load_want("m", form, true),
                ShellKind::Bash,
                "http://127.0.0.1:8080",
            )
        };
        assert_eq!(preview(&edited), "flyx serve m --workload chat --first-output-weight 0.0001");
        assert_eq!(preview(&with("", "")), "flyx serve m");
    }
}
