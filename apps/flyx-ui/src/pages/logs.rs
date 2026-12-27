// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The Logs page: what the server writes to standard error (`GET /v1/logs`), following the
//! newest line.

use crate::api::types::SystemLogLine;
use crate::api::worker::WorkerCommand;
use crate::components::kit::{note, on_well, panel};
use crate::format::{clock_hms, fmt_u64};
use crate::i18n::{Lang, t, t_err};
use crate::state::{AppState, LogLevelFilter, LogsPageState};
use crate::theme::FlyxPalette;
use cpui::{Align, FileDialog, IconName, Ui};

const LOGS_SAVE_DIALOG_KEY: &str = "flyx-logs-save";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Warn,
    Error,
}

impl LogLevel {
    pub fn pill_label(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
        }
    }
}

impl LogLevelFilter {
    pub fn matches(self, level: LogLevel) -> bool {
        match self {
            Self::All => true,
            Self::Info => level == LogLevel::Info,
            Self::Warn => level == LogLevel::Warn,
            Self::Error => level == LogLevel::Error,
        }
    }
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_word_ci(haystack_lower: &str, needle_lower: &str) -> bool {
    let h = haystack_lower.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = haystack_lower[start..].find(needle_lower) {
        let pos = start + rel;
        let left_ok = pos == 0 || !is_word_byte(h[pos - 1]);
        let right_idx = pos + n.len();
        let right_ok = right_idx >= h.len() || !is_word_byte(h[right_idx]);
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Infers log severity:
/// - `Error`: `/\b(error|failed|fatal)\b|did not load|cannot /i`
/// - `Warn`: `/\bwarn(ing)?\b/i`
/// - `Info`: everything else
pub fn infer_log_level(text: &str) -> LogLevel {
    let lower = text.to_ascii_lowercase();
    if contains_word_ci(&lower, "error")
        || contains_word_ci(&lower, "failed")
        || contains_word_ci(&lower, "fatal")
        || lower.contains("did not load")
        || lower.contains("cannot ")
    {
        LogLevel::Error
    } else if contains_word_ci(&lower, "warn") || contains_word_ci(&lower, "warning") {
        LogLevel::Warn
    } else {
        LogLevel::Info
    }
}

/// Extracts `(source, body)` from a prefixed log line.
pub fn parse_log_source(text: &str) -> (&str, &str) {
    if let Some((prefix, body)) = text.split_once(": ")
        && !prefix.is_empty()
        && prefix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    {
        let who = match prefix {
            "flyx-server" => "server",
            "flyx" => "engine",
            other => other,
        };
        return (who, body);
    }
    ("", text)
}

/// Filters log lines by severity choice and case-insensitive substring query.
pub fn filter_log_indices(
    entries: &[SystemLogLine],
    level: LogLevelFilter,
    query: &str,
) -> Vec<usize> {
    let q = query.trim().to_ascii_lowercase();
    entries
        .iter()
        .enumerate()
        .filter(|(_, line)| {
            if level != LogLevelFilter::All && !level.matches(infer_log_level(&line.text)) {
                return false;
            }
            if !q.is_empty() && !line.text.to_ascii_lowercase().contains(&q) {
                return false;
            }
            true
        })
        .map(|(idx, _)| idx)
        .collect()
}

/// Formats visible log lines for clipboard copy or `.log` export.
pub fn format_visible_logs(entries: &[SystemLogLine], indices: &[usize]) -> String {
    let mut out = String::new();
    for &idx in indices {
        if let Some(line) = entries.get(idx) {
            let lv = infer_log_level(&line.text).pill_label();
            out.push_str(&clock_hms(line.t));
            out.push_str(" [");
            out.push_str(lv);
            out.push_str("] ");
            out.push_str(&line.text);
            out.push('\n');
        }
    }
    out
}

/// What the toolbar was asked for.
#[derive(Default)]
struct Asked {
    copy: bool,
    save: bool,
    clear: bool,
    refresh: bool,
}

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let lang = state.lang;
    let p = FlyxPalette::from_ui(ui);
    let shown = filter_log_indices(&state.logs.entries, state.logs.level_filter, &state.logs.search);
    save_chosen(ui, state, &shown);

    let mut asked = Asked::default();
    panel(ui).fill().children(|ui| {
        render_toolbar(ui, lang, &mut state.logs, shown.len(), &mut asked);
        ui.column().w_fill().h(1).bg(p.border).children(|_| {});

        let logs = &state.logs;
        let said = match &logs.error {
            Some((401 | 403, _)) => Some(t(
                lang,
                "The log is for this machine, with --api-key, or with --no-auth on a trusted LAN.",
            )),
            Some((404, _)) => Some(t(lang, "This server keeps no system log.")),
            Some((_, error)) => Some(t_err(lang, error).into()),
            None if !logs.enabled => Some(t(
                lang,
                "The system log is off: flyx serve was started with --no-system-log.",
            )),
            None => None,
        };
        if shown.is_empty() {
            let nothing = if logs.entries.is_empty() { "Nothing logged yet." } else { "Nothing matches." };
            ui.column().fill().center().px(24).gap(14).children(|ui| {
                let text = said.clone().unwrap_or_else(|| t(lang, nothing));
                ui.text(text).text_size(13).muted().text_align(Align::Center);
                if logs.error.is_some() {
                    asked.refresh |= ui.button(t(lang, "Retry")).outline().small().clicked();
                }
            });
            return;
        }
        let dropped = "Older lines were dropped: the server keeps the last 2,000.";
        if let Some(said) = said.or_else(|| (logs.missed > 0).then(|| t(lang, dropped))) {
            note(ui, &said);
        }
        render_lines(ui, lang, &logs.entries, &shown);
    });

    if asked.copy {
        ui.copy_text(format_visible_logs(&state.logs.entries, &shown));
        ui.toast(t(lang, "Copied"));
    }
    if asked.save {
        let file = FileDialog::save_file().title(&*t(lang, "Download")).file_name("flyx.log");
        ui.show_file_dialog(LOGS_SAVE_DIALOG_KEY, file.filter("*.log", &["log", "txt"]));
    }
    if asked.clear {
        state.logs.entries.clear();
        state.logs.paused_buffer.clear();
        state.logs.missed = 0;
    }
    if asked.refresh {
        state.send_cmd(WorkerCommand::NudgeTelemetry);
    }
}

/// Writes the lines shown to the file picked in the dialog that [`Asked::save`] opened.
fn save_chosen(ui: &mut Ui<'_>, state: &AppState, shown: &[usize]) {
    let picked = ui.file_dialog_result(LOGS_SAVE_DIALOG_KEY).and_then(|paths| paths.first());
    let Some(path) = picked.cloned() else { return };
    match std::fs::write(&path, format_visible_logs(&state.logs.entries, shown)) {
        Ok(()) => {
            ui.toast(t(state.lang, "Log saved")).description(path.display().to_string()).success();
        }
        Err(error) => {
            ui.toast(t(state.lang, "The log was not saved")).description(error.to_string()).danger();
        }
    }
}

fn render_toolbar(
    ui: &mut Ui<'_>,
    lang: Lang,
    logs: &mut LogsPageState,
    shown: usize,
    asked: &mut Asked,
) {
    let p = FlyxPalette::from_ui(ui);
    let width = ui.available_width();
    ui.row().w_fill().pl(24).pr(18).h(56).gap(10).items_center().children(|ui| {
        ui.text_input(&mut logs.search)
            .placeholder(t(lang, "Filter the log"))
            .icon(IconName::Search)
            .clearable()
            .small()
            .w((width - 480.0).clamp(140.0, 280.0));
        on_well(ui, |ui| {
            ui.segmented(&mut logs.level_filter).small().children(|g| {
                g.item(LogLevelFilter::All, t(lang, "All"));
                g.item(LogLevelFilter::Info, t(lang, "Info"));
                g.item(LogLevelFilter::Warn, t(lang, "Warnings"));
                g.item(LogLevelFilter::Error, t(lang, "Errors"));
            });
        });
        ui.spacer();
        if logs.paused {
            let held = logs.paused_buffer.len();
            let held = if held > 0 { format!(" · +{}", fmt_u64(held as u64)) } else { String::new() };
            let text = format!("{}{held}", t(lang, "Paused"));
            ui.text(text).text_size(12.5).text_color(p.warn).tabular_nums(true);
        } else if width >= 720.0 {
            let total = logs.entries.len();
            let of = if shown == total { String::new() } else { format!(" / {}", fmt_u64(total as u64)) };
            let count = format!("{}{of} {}", fmt_u64(shown as u64), t(lang, "lines"));
            ui.text(count).text_size(12.5).muted().tabular_nums(true).tooltip(t(
                lang,
                "Lines shown. The server keeps the last 2,000 lines, in memory.",
            ));
        }
        ui.row().gap(2).items_center().children(|ui| {
            let tool = |ui: &mut Ui<'_>, icon, label: &str, empty: bool| {
                let button = ui.button(t(lang, label)).ghost().small().icon(icon).icon_only();
                button.tooltip(t(lang, label)).disabled(empty).clicked()
            };
            if logs.paused {
                if tool(ui, IconName::Play, "Resume", false) {
                    logs.resume();
                    asked.refresh = true;
                }
            } else {
                logs.paused = tool(ui, IconName::Pause, "Pause", false);
            }
            asked.copy = tool(ui, IconName::Copy, "Copy", shown == 0);
            asked.save = tool(ui, IconName::Download, "Download", shown == 0);
            asked.clear = tool(ui, IconName::Trash, "Clear", logs.entries.is_empty());
        });
    });
}

const COLUMNS: [(&str, f32); 3] = [("Time", 68.0), ("Level", 64.0), ("Source", 72.0)];

fn render_lines(ui: &mut Ui<'_>, lang: Lang, entries: &[SystemLogLine], shown: &[usize]) {
    let p = FlyxPalette::from_ui(ui);
    ui.row().w_fill().px(24).h(36).gap(16).items_center().children(|ui| {
        for (name, width) in COLUMNS {
            ui.text(t(lang, name)).text_size(12).text_color(p.faint).w(width).truncate();
        }
        ui.text(t(lang, "Message")).text_size(12).text_color(p.faint);
    });
    ui.column().w_fill().px(24).children(|ui| {
        ui.column().w_fill().h(1).bg(p.border).children(|_| {});
    });
    ui.stack().fill().children(|ui| {
        // At its end the list follows the newest line; scrolled up, it stays where the reader is.
        let list = ui.list(shown.len()).estimated_row_height(24).fill().stick_to_end();
        let list = list.row_key(|row| entries[shown[row]].seq).show(|ui, row| {
            render_line(ui, lang, &entries[shown[row]]);
            if row + 1 == shown.len() {
                ui.column().h(12).children(|_| {});
            }
        });
        if !ui.is_scrolled_to_end(&list) {
            ui.row().self_end().justify_self_center().pb(16).children(|ui| {
                let follow = ui.button(t(lang, "Follow")).outline().small();
                if follow.icon(IconName::ArrowDown).clicked() {
                    ui.scroll_to_end(&list);
                }
            });
        }
    });
}

fn render_line(ui: &mut Ui<'_>, lang: Lang, line: &SystemLogLine) {
    let p = FlyxPalette::from_ui(ui);
    let (word, ink) = match infer_log_level(&line.text) {
        LogLevel::Info => ("Info", p.faint),
        LogLevel::Warn => ("Warning", p.warn),
        LogLevel::Error => ("Error", p.bad),
    };
    let (source, body) = parse_log_source(&line.text);
    // A line that starts with its level says it once.
    let source = if source.eq_ignore_ascii_case(word) { "" } else { source };
    ui.row().w_fill().px(24).py(2).gap(16).items_start().hover(|s| s.bg(p.bg)).children(|ui| {
        let [(_, time), (_, level), (_, from)] = COLUMNS;
        let cell = |ui: &mut Ui<'_>, text: &str, width: f32, ink| {
            ui.text(text).mono().text_size(12).line_height(20).text_color(ink).w(width).truncate();
        };
        cell(ui, &clock_hms(line.t), time, p.faint);
        ui.text(t(lang, word)).text_size(12).line_height(20).text_color(ink).w(level).truncate();
        cell(ui, source, from, p.muted);
        // The engine's summaries are fields joined by " | ".
        let message = ui.rich_text::<()>(|rt| {
            for (i, field) in body.split(" | ").enumerate() {
                if i > 0 {
                    rt.text("  |  ").mono().text_color(p.faint);
                }
                rt.text(field).mono();
            }
        });
        message.text_size(12).line_height(20).w_fill().selectable();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_line(seq: u64, t: f64, text: &str) -> SystemLogLine {
        SystemLogLine {
            seq,
            t,
            text: text.to_owned(),
        }
    }

    #[test]
    fn infers_log_levels() {
        assert_eq!(
            infer_log_level("flyx-server: listening on http://127.0.0.1:8080"),
            LogLevel::Info
        );
        assert_eq!(
            infer_log_level("flyx: warning: context shortened to fit VRAM"),
            LogLevel::Warn
        );
        assert_eq!(infer_log_level("cuda: WARN fallback kernel"), LogLevel::Warn);
        assert_eq!(
            infer_log_level("flyx-server: error: port 8080 in use"),
            LogLevel::Error
        );
        assert_eq!(
            infer_log_level("cuda: model load failed with OOM"),
            LogLevel::Error
        );
        assert_eq!(infer_log_level("FATAL: device lost"), LogLevel::Error);
        assert_eq!(
            infer_log_level("mmproj did not load cleanly"),
            LogLevel::Error
        );
        assert_eq!(
            infer_log_level("Cannot open model file"),
            LogLevel::Error
        );
        // Word-boundary check: "errors" or "warned" should not falsely trigger
        assert_eq!(infer_log_level("0 errors reported"), LogLevel::Info);
        assert_eq!(infer_log_level("client warned upstream"), LogLevel::Info);
    }

    #[test]
    fn extracts_sources_and_filters_by_level_and_search() {
        assert_eq!(
            parse_log_source("flyx-server: listening on 127.0.0.1:8080"),
            ("server", "listening on 127.0.0.1:8080")
        );
        assert_eq!(
            parse_log_source("flyx: req=1 | tok/s=142.3"),
            ("engine", "req=1 | tok/s=142.3")
        );
        assert_eq!(
            parse_log_source("cuda: sm_120 selected"),
            ("cuda", "sm_120 selected")
        );
        assert_eq!(parse_log_source("plain line without source"), ("", "plain line without source"));

        let lines = vec![
            mk_line(1, 100.0, "flyx-server: listening on 127.0.0.1:8080"),
            mk_line(2, 101.0, "flyx: WARN low host RAM"),
            mk_line(3, 102.0, "cuda: failed to allocate KV cache"),
            mk_line(4, 103.0, "flyx: req=7 | decode=185.0 tok/s"),
        ];

        assert_eq!(filter_log_indices(&lines, LogLevelFilter::All, ""), vec![0, 1, 2, 3]);
        assert_eq!(filter_log_indices(&lines, LogLevelFilter::Info, ""), vec![0, 3]);
        assert_eq!(filter_log_indices(&lines, LogLevelFilter::Warn, ""), vec![1]);
        assert_eq!(filter_log_indices(&lines, LogLevelFilter::Error, ""), vec![2]);
        assert_eq!(filter_log_indices(&lines, LogLevelFilter::All, "kv cache"), vec![2]);
        assert_eq!(filter_log_indices(&lines, LogLevelFilter::Info, "185.0"), vec![3]);

        let formatted = format_visible_logs(&lines, &[1, 2]);
        assert!(formatted.contains("[WARN] flyx: WARN low host RAM"));
        assert!(formatted.contains("[ERROR] cuda: failed to allocate KV cache"));
    }
}
