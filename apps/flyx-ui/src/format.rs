// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Human-readable formatting, shell quoting, VRAM OOM parsing, and telemetry
//! summary helpers.

use crate::api::types::{FetchProgress, TelemetryModelInfo};

pub const GIB: f64 = 1_073_741_824.0;
pub const MIB: f64 = 1_048_576.0;

/// Inserts ASCII thousands commas into an unsigned integer string.
pub fn fmt_u64(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len <= 3 {
        return s;
    }
    let mut out = String::with_capacity(len + (len - 1) / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

/// Grouped en-US decimal (`1,234.5`); returns `"-"` for `None` or non-finite values.
pub fn fmt_num(v: Option<f64>, decimals: usize) -> String {
    let Some(v) = v.filter(|x| x.is_finite()) else {
        return "-".to_owned();
    };
    let negative = v < 0.0 && format!("{:.*}", decimals, v.abs()) != format!("{:.*}", decimals, 0.0);
    let formatted = format!("{:.*}", decimals, v.abs());
    let (int_part, frac_part) = match formatted.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (formatted.as_str(), None),
    };
    let mut grouped = String::with_capacity(formatted.len() + int_part.len() / 3 + 1);
    if negative {
        grouped.push('-');
    }
    let bytes = int_part.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(b as char);
    }
    if let Some(frac) = frac_part {
        grouped.push('.');
        grouped.push_str(frac);
    }
    grouped
}

/// Binary GiB: `"-"` for 0; 0 decimals if `bytes >= 1e11`, else 1 decimal (`format.js:6`).
pub fn gib(bytes: u64) -> String {
    if bytes == 0 {
        return "-".to_owned();
    }
    let decimals = if (bytes as f64) >= 1e11 { 0 } else { 1 };
    fmt_num(Some(bytes as f64 / GIB), decimals)
}

/// Binary GiB where `0` formats as `"0.0"` (`model.js:90`).
pub fn gib_of(bytes: u64) -> String {
    if bytes == 0 {
        return "0.0".to_owned();
    }
    gib(bytes)
}

/// Decimal GB with 1 decimal (`format.js:7`).
pub fn gb(bytes: u64) -> String {
    if bytes == 0 {
        return "0.0".to_owned();
    }
    fmt_num(Some(bytes as f64 / 1e9), 1)
}

/// Decimal GB with 2 decimals (`format.js:25`).
pub fn gb2(bytes: u64) -> String {
    fmt_num(Some(bytes as f64 / 1e9), 2)
}

/// Formats bytes as human-readable GB/MB (`gb_bytes` helper: `>= 1e8` -> `"X.Y GB"`, else `"N MB"`).
pub fn gb_bytes(bytes: u64) -> String {
    if bytes == 0 {
        return "0 MB".to_owned();
    }
    if (bytes as f64) >= 1e8 {
        format!("{} GB", gb(bytes))
    } else {
        let mb = ((bytes as f64) / 1e6).round().max(1.0) as u64;
        format!("{} MB", fmt_u64(mb))
    }
}

/// Binary MiB formatted as integer (`"N MiB"`).
pub fn mib(bytes: u64) -> String {
    let m = (bytes as f64 / MIB).round() as u64;
    format!("{} MiB", fmt_u64(m))
}

/// Binary memory with unit: `"N MiB"` under 1 GiB, else `"X.Y GiB"` (`format.js:9`).
pub fn mem(bytes: u64) -> String {
    if (bytes as f64) < GIB {
        mib(bytes)
    } else {
        format!("{} GiB", gib(bytes))
    }
}

/// Process VRAM/RAM display: `"0 MB"`, `< 1e9` => `"N MB"` (min 1), `>= 1e9` => `"X.Y GB"` (`vram_apps.js:13`).
pub fn fmt_vram(bytes: u64) -> String {
    if bytes == 0 {
        return "0 MB".to_owned();
    }
    if (bytes as f64) < 1e9 {
        let mb = ((bytes as f64) / 1e6).round().max(1.0) as u64;
        format!("{} MB", fmt_u64(mb))
    } else {
        format!("{} GB", gb(bytes))
    }
}

/// Transfer rate `(value, unit)` in `MB/s` or `GB/s`.
pub fn rate_bytes_s(bytes_per_s: Option<f64>) -> (String, &'static str) {
    match bytes_per_s.filter(|v| v.is_finite() && *v >= 0.0) {
        None => ("-".to_owned(), "MB/s"),
        Some(v) if v >= 1e9 => (short_rate(v / 1e9), "GB/s"),
        Some(v) => (short_rate(v / 1e6), "MB/s"),
    }
}

/// Two rates in the larger one's unit.
pub fn rate_pair_bytes_s(a: f64, b: f64) -> (String, String, &'static str) {
    if a.max(b) >= 1e9 {
        (fmt_num(Some(a / 1e9), 1), fmt_num(Some(b / 1e9), 1), "GB/s")
    } else {
        (short_rate(a / 1e6), short_rate(b / 1e6), "MB/s")
    }
}

/// With a decimal only below 10.
fn short_rate(v: f64) -> String {
    fmt_num(Some(v), if v < 9.95 { 1 } else { 0 })
}

/// Token count: `< 10_000` => grouped integer, `10_000..100_000` => `"X.Yk"`, `>= 100_000` => `"Xk"`.
pub fn ktok(n: u64) -> String {
    if n < 10_000 {
        fmt_u64(n)
    } else if n < 100_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        format!("{}k", (n as f64 / 1_000.0).round() as u64)
    }
}

/// Throughput helper: `"123.4 tok/s"` or `"-"`.
pub fn tok_s(v: Option<f64>, decimals: usize) -> String {
    match v.filter(|x| x.is_finite()) {
        Some(val) => format!("{} tok/s", fmt_num(Some(val), decimals)),
        None => "-".to_owned(),
    }
}

/// Compact number for collapsed sidebar rail (`>= 100` -> 0 decimals, `< 100` -> 1 decimal).
pub fn short_num(v: Option<f64>) -> String {
    let Some(val) = v.filter(|x| x.is_finite()) else {
        return "-".to_owned();
    };
    let decimals = if val.abs() >= 100.0 { 0 } else { 1 };
    fmt_num(Some(val), decimals)
}

/// Hub counts: `1.2K`, `56.8K`, `3.4M`, `1.2B` (`format.js:58-59`).
pub fn compact_count(n: Option<u64>) -> String {
    let Some(n) = n else {
        return "-".to_owned();
    };
    let f = n as f64;
    if n >= 1_000_000_000 {
        format!("{:.1}B", f / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.1}M", f / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}K", f / 1e3)
    } else {
        n.to_string()
    }
}

/// Human duration matching `format.js:11-18`.
pub fn secs(s: Option<f64>) -> String {
    let Some(s) = s.filter(|v| v.is_finite() && *v >= 0.0) else {
        return "-".to_owned();
    };
    if s < 1.0 {
        format!("{} ms", (s * 1000.0).round() as u64)
    } else if s < 10.0 {
        format!("{s:.2} s")
    } else if s < 100.0 {
        format!("{s:.1} s")
    } else if s < 3600.0 {
        let total = s.floor() as u64;
        format!("{}m {}s", total / 60, total % 60)
    } else {
        let total = s.floor() as u64;
        format!("{}h {}m", total / 3600, (total % 3600) / 60)
    }
}

/// Download ETA in seconds from `FetchProgress`.
pub fn fetch_eta_secs(p: &FetchProgress) -> Option<f64> {
    if p.checking || !p.bytes_per_s.is_finite() || p.bytes_per_s <= 0.0 || p.done >= p.total {
        return None;
    }
    Some((p.total - p.done) as f64 / p.bytes_per_s)
}

/// Local/UTC 24-hour `HH:MM:SS` clock string from Unix seconds (`format.js:19`).
pub fn clock_hms(unix_s: f64) -> String {
    if !unix_s.is_finite() || unix_s < 0.0 || unix_s > (i64::MAX as f64 / 2.0) {
        return "-".to_owned();
    }
    let secs = unix_s.floor() as i64;
    let offset = local_utc_offset_secs();
    let day_secs = secs.saturating_add(offset).rem_euclid(86_400);
    let h = day_secs / 3600;
    let m = (day_secs % 3600) / 60;
    let s = day_secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

/// Current wall-clock Unix timestamp in seconds.
pub fn now_unix_s() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn local_utc_offset_secs() -> i64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemTime {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            milliseconds: u16,
        }
        #[repr(C)]
        struct TimeZoneInformation {
            bias: i32,
            standard_name: [u16; 32],
            standard_date: SystemTime,
            standard_bias: i32,
            daylight_name: [u16; 32],
            daylight_date: SystemTime,
            daylight_bias: i32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetTimeZoneInformation(lp: *mut TimeZoneInformation) -> u32;
        }
        let mut tzi = std::mem::MaybeUninit::<TimeZoneInformation>::zeroed();
        // SAFETY: `tzi` is valid for writes of `TimeZoneInformation`.
        let mode = unsafe { GetTimeZoneInformation(tzi.as_mut_ptr()) };
        if mode != u32::MAX {
            // SAFETY: initialized by `GetTimeZoneInformation`.
            let info = unsafe { tzi.assume_init() };
            let bias_min = match mode {
                1 => info.bias + info.standard_bias,
                2 => info.bias + info.daylight_bias,
                _ => info.bias,
            };
            return -(bias_min as i64) * 60;
        }
        0
    }
    #[cfg(not(windows))]
    {
        // On POSIX without pulling in libc/chrono, fall back to UTC unless TZ offset is trivial.
        0
    }
}

/// Relative age (`"5m ago"`, `"6h ago"`, `"12d ago"`, `"3mo ago"`, `"2y ago"`; `""` if invalid).
pub fn ago(unix_s: f64, now_s: f64) -> String {
    if !unix_s.is_finite() || !now_s.is_finite() || unix_s <= 0.0 {
        return String::new();
    }
    let diff = (now_s - unix_s).max(0.0);
    let mins = (diff / 60.0).floor() as u64;
    if mins < 1 {
        return "just now".to_owned();
    }
    if mins < 60 {
        return format!("{mins}m ago");
    }
    let hours = mins / 60;
    if hours < 24 {
        return format!("{hours}h ago");
    }
    let days = hours / 24;
    if days < 30 {
        return format!("{days}d ago");
    }
    let months = days / 30;
    if months < 12 {
        return format!("{months}mo ago");
    }
    let years = days / 365;
    format!("{}y ago", years.max(1))
}

/// Parses an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SS...`) and returns `ago()`.
pub fn ago_iso(iso8601: &str, now_s: f64) -> String {
    let Some(ts) = parse_iso8601_utc(iso8601) else {
        return String::new();
    };
    ago(ts, now_s)
}

/// Lightweight parser for ISO-8601 timestamps like `2026-04-10T15:23:01.000Z`.
pub fn parse_iso8601_utc(s: &str) -> Option<f64> {
    let s = s.trim();
    if s.len() < 10 {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    if s.as_bytes().get(4).copied()? != b'-' {
        return None;
    }
    let month: u32 = s.get(5..7)?.parse().ok()?;
    if s.as_bytes().get(7).copied()? != b'-' {
        return None;
    }
    let day: u32 = s.get(8..10)?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }

    let (hour, min, sec) = if s.len() >= 19 && matches!(s.as_bytes()[10], b'T' | b't' | b' ') {
        let h: u32 = s.get(11..13)?.parse().ok()?;
        let m: u32 = s.get(14..16)?.parse().ok()?;
        let sc: u32 = s.get(17..19)?.parse().ok()?;
        if h > 23 || m > 59 || sc > 60 {
            return None;
        }
        (h as i64, m as i64, sc as i64)
    } else {
        (0, 0, 0)
    };

    // Howard Hinnant's civil-from-days inverse algorithm (days since 1970-01-01).
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let mp = if month > 2 { month - 3 } else { month + 9 } as u64;
    let doy = (153 * mp + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    Some((days * 86_400 + hour * 3600 + min * 60 + sec) as f64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeterLevel {
    Normal,
    Warn,
    Hot,
}

/// Utilization meter severity: `> 0.95` Hot, `> 0.85` Warn, else Normal (`format.js:40`).
pub fn meter_level(frac: f64) -> MeterLevel {
    if frac > 0.95 {
        MeterLevel::Hot
    } else if frac > 0.85 {
        MeterLevel::Warn
    } else {
        MeterLevel::Normal
    }
}

/// Strips `"NVIDIA GeForce "` or `"NVIDIA "` prefix (`format.js:42`).
pub fn short_device(device: &str) -> &str {
    let trimmed = device.trim();
    if let Some(rest) = trimmed.strip_prefix("NVIDIA GeForce ") {
        rest
    } else if let Some(rest) = trimmed.strip_prefix("NVIDIA ") {
        rest
    } else {
        trimmed
    }
}

/// File/folder basename respecting Windows or POSIX separators (`format.js:43`).
pub fn base_name(path: &str, win_paths: bool) -> &str {
    let trimmed = if win_paths {
        path.trim_end_matches(['\\', '/'])
    } else {
        path.trim_end_matches('/')
    };
    if trimmed.is_empty() {
        return path;
    }
    let idx = if win_paths {
        trimmed.rfind(['\\', '/'])
    } else {
        trimmed.rfind('/')
    };
    match idx {
        Some(i) => &trimmed[i + 1..],
        None => trimmed,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextLimitSummary {
    pub parts: Vec<String>,
    pub short: bool,
}

/// Context limit human-readable explanation (`format.js:22-38`).
pub fn context_limit_summary(model: &TelemetryModelInfo) -> Option<ContextLimitSummary> {
    let cl = model.context_limit.as_ref()?;
    let ctx = model.context?;
    if cl.wanted <= ctx {
        return None;
    }
    let mut parts = Vec::new();
    parts.push(format!(
        "Limited context window {} / {}.",
        fmt_u64(ctx as u64),
        fmt_u64(cl.wanted as u64)
    ));
    if cl.by == "host" {
        parts.push(format!(
            "Not enough free RAM ({} GB available for KV). Free RAM or raise \"KV in host RAM\" for a longer context.",
            gb2(cl.left)
        ));
    } else if cl.closable && cl.others.unwrap_or(0) > 0 {
        parts.push(format!(
            "Not enough VRAM left ({} GB used by other apps). Close other apps and reload for a longer context.",
            gb2(cl.others.unwrap_or(0))
        ));
    } else {
        parts.push(
            "Not enough VRAM left. Disable speculative decoding or use a smaller quantization for a longer context."
                .to_owned(),
        );
    }
    if let Some(need) = cl.need_more.filter(|&n| n > 0) {
        if cl.by == "host" {
            parts.push(format!("Needs {} GB more RAM for max context.", gb2(need)));
        } else {
            parts.push(format!("Needs {} GB more VRAM for max context.", gb2(need)));
        }
    }
    Some(ContextLimitSummary {
        parts,
        short: cl.short,
    })
}

/// Detects VRAM OOM error strings (`vram_apps.js:30`: `/(?:^|:\s)Not enough VRAM/`).
pub fn is_vram_error(err: Option<&str>) -> bool {
    let Some(s) = err else {
        return false;
    };
    if s.starts_with("Not enough VRAM") {
        return true;
    }
    let bytes = s.as_bytes();
    let needle = b"Not enough VRAM";
    let mut i = 0;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle
            && i >= 2
            && bytes[i - 2] == b':'
            && bytes[i - 1].is_ascii_whitespace()
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Extracts needed VRAM bytes from server OOM error (`vram_apps.js:33-39`):
/// matches `"free at least <X> GB VRAM"` or `"<X> GB short"`.
pub fn parse_vram_needed_bytes(err: Option<&str>) -> u64 {
    let Some(s) = err else {
        return 0;
    };
    if let Some(idx) = s.find("free at least ") {
        let rest = &s[idx + "free at least ".len()..];
        if let Some(val) = parse_leading_f64_before(rest, " GB VRAM") {
            return (val * 1e9).round().max(0.0) as u64;
        }
    }
    if let Some(idx) = s.find(" GB short") {
        let prefix = &s[..idx];
        let num_start = prefix
            .char_indices()
            .rev()
            .find(|&(_, c)| !(c.is_ascii_digit() || c == '.'))
            .map(|(p, c)| p + c.len_utf8())
            .unwrap_or(0);
        if let Ok(val) = prefix[num_start..].parse::<f64>()
            && val.is_finite()
            && val > 0.0
        {
            return (val * 1e9).round() as u64;
        }
    }
    0
}

fn parse_leading_f64_before(rest: &str, suffix: &str) -> Option<f64> {
    let end = rest.find(suffix)?;
    let token = &rest[..end];
    if token.is_empty() || !token.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return None;
    }
    token.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

/// A JSON string literal: also one of TOML, YAML, Python and JavaScript.
pub fn json_quote(s: &str) -> String {
    serde_json::Value::from(s).to_string()
}

/// POSIX single-quote escaping (`format.js:45`).
pub fn sh_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// PowerShell single-quote escaping; doubles ASCII `'` and smart quotes U+2018..=U+201B (`format.js:47`).
pub fn ps_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if matches!(ch, '\'' | '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}') {
            out.push(ch);
            out.push(ch);
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn is_safe_bare_arg(s: &str) -> bool {
    !s.is_empty()
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'_' | b'-' | b'.' | b'/' | b':' | b'@' | b'+' | b'=')
        })
}

/// Quotes a POSIX shell argument only when needed (`format.js:51`).
pub fn sh_arg(s: &str) -> String {
    if is_safe_bare_arg(s) {
        s.to_owned()
    } else {
        sh_quote(s)
    }
}

/// Quotes a PowerShell argument only when needed (`format.js:53`).
pub fn ps_arg(s: &str) -> String {
    let safe = !s.is_empty()
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'_' | b'-' | b'.' | b'/' | b'\\' | b':' | b'+' | b'=')
        });
    if safe { s.to_owned() } else { ps_quote(s) }
}

/// Computes a "nice" rounded chart top (1, 2, 2.5, 5 × 10^k) matching `charts.js`.
pub fn nice_top(raw_max: f64, floor: f64) -> f64 {
    let target = raw_max.max(floor);
    if !target.is_finite() || target <= 0.0 {
        return floor.max(1.0);
    }
    let exp = target.log10().floor();
    let base = 10f64.powf(exp);
    let norm = target / base;
    let nice = if norm <= 1.0 {
        1.0
    } else if norm <= 2.0 {
        2.0
    } else if norm <= 2.5 {
        2.5
    } else if norm <= 5.0 {
        5.0
    } else {
        10.0
    };
    nice * base
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::ContextLimitInfo;

    #[test]
    fn numeric_and_byte_formatting() {
        assert_eq!(fmt_u64(0), "0");
        assert_eq!(fmt_u64(999), "999");
        assert_eq!(fmt_u64(1_234_567), "1,234,567");
        assert_eq!(fmt_num(Some(1234.56), 1), "1,234.6");
        assert_eq!(fmt_num(None, 1), "-");
        assert_eq!(fmt_num(Some(f64::NAN), 2), "-");
        assert_eq!(gib(0), "-");
        assert_eq!(gib_of(0), "0.0");
        assert_eq!(gib(24 * 1_073_741_824), "24.0");
        assert_eq!(gb(4_500_000_000), "4.5");
        assert_eq!(gb_bytes(4_500_000_000), "4.5 GB");
        assert_eq!(gb_bytes(50_000_000), "50 MB");
        assert_eq!(mib(512 * 1_048_576), "512 MiB");
        assert_eq!(mem(512 * 1_048_576), "512 MiB");
        assert_eq!(mem(2 * 1_073_741_824), "2.0 GiB");
        assert_eq!(ktok(8_192), "8,192");
        assert_eq!(ktok(32_768), "32.8k");
        assert_eq!(ktok(131_072), "131k");
        assert_eq!(compact_count(Some(42)), "42");
        assert_eq!(compact_count(Some(12_345)), "12.3K");
        assert_eq!(compact_count(Some(3_450_000)), "3.5M");
        assert_eq!(compact_count(None), "-");
    }

    #[test]
    fn durations_eta_and_relative_age() {
        assert_eq!(secs(None), "-");
        assert_eq!(secs(Some(0.25)), "250 ms");
        assert_eq!(secs(Some(3.456)), "3.46 s");
        assert_eq!(secs(Some(42.34)), "42.3 s");
        assert_eq!(secs(Some(125.0)), "2m 5s");
        assert_eq!(secs(Some(3665.0)), "1h 1m");

        let p = FetchProgress {
            file: "model.gguf".into(),
            done: 2_000_000_000,
            total: 6_000_000_000,
            bytes_per_s: 100_000_000.0,
            checking: false,
        };
        assert_eq!(fetch_eta_secs(&p), Some(40.0));

        let now = 1_700_000_000.0;
        assert_eq!(ago(now - 300.0, now), "5m ago");
        assert_eq!(ago(now - 7200.0, now), "2h ago");
        assert_eq!(ago(now - 5.0 * 86400.0, now), "5d ago");
        assert_eq!(ago(now - 90.0 * 86400.0, now), "3mo ago");
        assert_eq!(ago(now - 730.0 * 86400.0, now), "2y ago");

        let iso_ts = parse_iso8601_utc("2023-11-14T22:13:20Z").unwrap();
        assert!((iso_ts - 1_700_000_000.0).abs() < 1.0);
        assert_eq!(ago_iso("2023-11-14T21:13:20Z", 1_700_000_000.0), "1h ago");
        assert_eq!(clock_hms(1_700_000_000.0).len(), 8);
    }

    #[test]
    fn device_paths_vram_and_shell_quoting() {
        assert_eq!(meter_level(0.5), MeterLevel::Normal);
        assert_eq!(meter_level(0.9), MeterLevel::Warn);
        assert_eq!(meter_level(0.96), MeterLevel::Hot);

        assert_eq!(short_device("NVIDIA GeForce RTX 5090"), "RTX 5090");
        assert_eq!(short_device("NVIDIA H100 PCIe"), "H100 PCIe");
        assert_eq!(short_device("RTX A6000"), "RTX A6000");

        assert_eq!(base_name(r"C:\models\qwen\model.gguf", true), "model.gguf");
        assert_eq!(base_name("/home/user/models/", false), "models");

        assert!(is_vram_error(Some("Not enough VRAM: 2.0 GB short.")));
        assert!(is_vram_error(Some("cuda: Not enough VRAM while loading")));
        assert!(!is_vram_error(Some("File not found")));
        assert_eq!(
            parse_vram_needed_bytes(Some("Close other apps to free at least 3.5 GB VRAM.")),
            3_500_000_000
        );
        assert_eq!(
            parse_vram_needed_bytes(Some("Not enough VRAM: 1.25 GB short.")),
            1_250_000_000
        );
        assert_eq!(
            parse_vram_needed_bytes(Some("显存不足：3.5 GB short")),
            3_500_000_000
        );
        assert_eq!(
            parse_vram_needed_bytes(Some("メモリ不足：1.25 GB short")),
            1_250_000_000
        );
        assert_eq!(clock_hms(f64::MAX), "-");

        assert_eq!(rate_bytes_s(Some(8.72e6)), ("8.7".to_owned(), "MB/s"));
        assert_eq!(rate_bytes_s(Some(41.2e9)), ("41".to_owned(), "GB/s"));
        assert_eq!(rate_pair_bytes_s(35.1e9, 5.9e9), ("35.1".to_owned(), "5.9".to_owned(), "GB/s"));
        assert_eq!(rate_pair_bytes_s(50e6, 0.3e6), ("50".to_owned(), "0.3".to_owned(), "MB/s"));

        assert_eq!(sh_quote("a'b"), "'a'\\''b'");
        assert_eq!(ps_quote("a'b\u{2019}c"), "'a''b\u{2019}\u{2019}c'");
        assert_eq!(sh_arg("org/model:Q4_K_M"), "org/model:Q4_K_M");
        assert_eq!(sh_arg("my folder/a.gguf"), "'my folder/a.gguf'");
        assert_eq!(ps_arg(r"C:\models\a.gguf"), r"C:\models\a.gguf");
        assert_eq!(ps_arg("org/model@main"), "'org/model@main'");
    }

    #[test]
    fn context_limit_summary_formats_host_and_gpu() {
        let model = TelemetryModelInfo {
            id: Some("test".into()),
            loaded: true,
            context: Some(32768),
            context_limit: Some(ContextLimitInfo {
                by: "gpu".into(),
                wanted: 131072,
                short: true,
                left: 500_000_000,
                need_more: Some(2_500_000_000),
                gpu_tokens: 32768,
                others: Some(3_000_000_000),
                closable: true,
                runtime: None,
            }),
            ..Default::default()
        };
        let summary = context_limit_summary(&model).unwrap();
        assert!(summary.short);
        assert_eq!(summary.parts.len(), 3);
        assert!(summary.parts[0].contains("32,768 / 131,072"));
        assert!(summary.parts[1].contains("3.00 GB"));
        assert!(summary.parts[2].contains("2.50 GB"));
    }
}
