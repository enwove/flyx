// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Full-height live system log viewer (`GET /v1/logs?after=SEQ&limit=2000`)
//! with client-side level classification, source extraction, virtualized
//! auto-scrolling list, pause/resume, copy visible, export, and clear controls.

use crate::api::types::SystemLogLine;
use crate::api::worker::WorkerCommand;
use crate::format::{clock_hms, fmt_u64};
use crate::i18n::{t, t_err};
use crate::state::{AppState, LogLevelFilter};
use crate::theme::FlyxPalette;
use cpui::{FileDialog, IconName, Ui};
use std::cell::Cell;

const LOGS_SAVE_DIALOG_KEY: &str = "flyx-logs-save";

thread_local! {
    /// Distinguishes `Info`-only filtering while preserving `AppState::logs.level_filter`.
    static INFO_ONLY_FILTER: Cell<bool> = const { Cell::new(false) };
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LevelChoice {
    #[default]
    All,
    Info,
    Warn,
    Error,
}

impl LevelChoice {
    pub fn matches(self, level: LogLevel) -> bool {
        match self {
            Self::All => true,
            Self::Info => level == LogLevel::Info,
            Self::Warn => level == LogLevel::Warn,
            Self::Error => level == LogLevel::Error,
        }
    }

    fn from_state(filter: LogLevelFilter, info_only: bool) -> Self {
        match filter {
            LogLevelFilter::Error => Self::Error,
            LogLevelFilter::Warn => Self::Warn,
            LogLevelFilter::All => {
                if info_only {
                    Self::Info
                } else {
                    Self::All
                }
            }
        }
    }

    fn write_to_state(self, filter: &mut LogLevelFilter) {
        match self {
            Self::All => {
                *filter = LogLevelFilter::All;
                INFO_ONLY_FILTER.with(|c| c.set(false));
            }
            Self::Info => {
                *filter = LogLevelFilter::All;
                INFO_ONLY_FILTER.with(|c| c.set(true));
            }
            Self::Warn => {
                *filter = LogLevelFilter::Warn;
                INFO_ONLY_FILTER.with(|c| c.set(false));
            }
            Self::Error => {
                *filter = LogLevelFilter::Error;
                INFO_ONLY_FILTER.with(|c| c.set(false));
            }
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

/// Infers log severity matching `dashboard/pages/logs.js::levelOf`:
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

/// Extracts `(source, body)` matching `dashboard/pages/logs.js::sourceOf`.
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
    level: LevelChoice,
    query: &str,
) -> Vec<usize> {
    let q = query.trim().to_ascii_lowercase();
    entries
        .iter()
        .enumerate()
        .filter(|(_, line)| {
            if !level.matches(infer_log_level(&line.text)) {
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

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    let info_only = INFO_ONLY_FILTER.with(Cell::get);
    let mut level_choice = LevelChoice::from_state(state.logs.level_filter, info_only);
    let filtered = filter_log_indices(&state.logs.entries, level_choice, &state.logs.search);

    // Handle pending file-save dialog result (clone path before mutating UI)
    if let Some(save_path) = ui
        .file_dialog_result(LOGS_SAVE_DIALOG_KEY)
        .and_then(|paths| paths.first())
        .cloned()
    {
        let payload = format_visible_logs(&state.logs.entries, &filtered);
        match std::fs::write(&save_path, payload) {
            Ok(()) => {
                ui.toast(t(lang, "Saved log file"))
                    .description(save_path.display().to_string())
                    .success();
            }
            Err(err) => {
                ui.toast(t(lang, "Failed to save log"))
                    .description(err.to_string())
                    .danger();
            }
        }
    }

    let mut clear_requested = false;
    let mut resume_requested = false;
    let mut refresh_requested = false;
    let mut copy_requested = false;
    let mut save_requested = false;

    let total_count = state.logs.entries.len();
    let shown_count = filtered.len();

    let banner_msg: Option<(bool, String)> = if let Some((status, ref msg)) = state.logs.error {
        let text = match status {
            401 | 403 => t(
                lang,
                "The log is for this machine, with --api-key, or with --no-auth on a trusted LAN.",
            )
            .into_owned(),
            404 => t(lang, "This server keeps no system log.").into_owned(),
            _ => t_err(lang, msg),
        };
        Some((true, text))
    } else if !state.logs.enabled {
        Some((
            false,
            t(
                lang,
                "The system log is off: flyx serve was started with --no-system-log.",
            )
            .into_owned(),
        ))
    } else if state.logs.missed > 0 {
        Some((
            false,
            t(
                lang,
                "Older lines were dropped: the server keeps the last 2,000.",
            )
            .into_owned(),
        ))
    } else {
        None
    };

    ui.column().fill().gap(10).children(|ui| {
        // Top toolbar
        ui.row()
            .w_fill()
            .px(14)
            .py(10)
            .gap(8)
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .flex_wrap()
            .items_center()
            .children(|ui| {
                ui.heading(t(lang, "Logs"));

                // Level filter pills: All / Info / Warn / Error
                ui.segmented(&mut level_choice).small().children(|g| {
                    g.item(LevelChoice::All, t(lang, "All"));
                    g.item(LevelChoice::Info, t(lang, "Info"));
                    g.item(LevelChoice::Warn, t(lang, "Warn"));
                    g.item(LevelChoice::Error, t(lang, "Error"));
                });

                // Search input
                ui.text_input(&mut state.logs.search)
                    .placeholder(t(lang, "Filter the log"))
                    .icon(IconName::Search)
                    .clearable()
                    .small()
                    .w(210);

                ui.spacer();

                // Line count
                let count_label = if shown_count == total_count {
                    format!("{} {}", fmt_u64(shown_count as u64), t(lang, "lines"))
                } else {
                    format!(
                        "{} / {} {}",
                        fmt_u64(shown_count as u64),
                        fmt_u64(total_count as u64),
                        t(lang, "lines")
                    )
                };
                ui.text(count_label)
                    .text_sm()
                    .mono()
                    .muted()
                    .tooltip(t(
                        lang,
                        "Lines shown. The server keeps the last 2,000 lines, in memory.",
                    ));

                // Pause / Resume auto-refresh toggle
                let pause_btn = if state.logs.paused {
                    ui.button(t(lang, "Resume"))
                        .primary()
                        .small()
                        .icon(IconName::Play)
                } else {
                    ui.button(t(lang, "Pause"))
                        .outline()
                        .small()
                        .icon(IconName::Pause)
                };
                if pause_btn.clicked() {
                    if state.logs.paused {
                        resume_requested = true;
                        refresh_requested = true;
                    } else {
                        state.logs.paused = true;
                    }
                }

                // Auto-scroll (stick_to_end) toggle
                ui.toggle(&mut state.logs.stick_to_end, t(lang, "Auto-scroll"))
                    .outline()
                    .small()
                    .icon(IconName::ArrowDown);

                // Copy visible
                if ui
                    .button(t(lang, "Copy visible"))
                    .outline()
                    .small()
                    .icon(IconName::Copy)
                    .disabled(filtered.is_empty())
                    .clicked()
                {
                    copy_requested = true;
                }

                // Export .log
                if ui
                    .button(t(lang, "Download"))
                    .outline()
                    .small()
                    .icon(IconName::Download)
                    .icon_only()
                    .tooltip(t(lang, "Download visible lines (.log)"))
                    .disabled(filtered.is_empty())
                    .clicked()
                {
                    save_requested = true;
                }

                // Clear view
                if ui
                    .button(t(lang, "Clear view"))
                    .outline()
                    .small()
                    .icon(IconName::Trash)
                    .disabled(state.logs.entries.is_empty())
                    .clicked()
                {
                    clear_requested = true;
                }

                // Refresh
                if ui
                    .button(t(lang, "Refresh"))
                    .outline()
                    .small()
                    .icon(IconName::Refresh)
                    .icon_only()
                    .tooltip(t(lang, "Refresh logs"))
                    .clicked()
                {
                    refresh_requested = true;
                }
            });

        // Diagnostic / paused notices
        if let Some((is_err, text)) = banner_msg {
            if is_err {
                ui.alert(text).danger();
            } else {
                ui.alert(text).warning();
            }
        }
        if state.logs.paused {
            let buffered = state.logs.paused_buffer.len();
            let paused_msg = if buffered > 0 {
                format!(
                    "{} ({} {})",
                    t(
                        lang,
                        "Log streaming is paused. Click Resume to append incoming server lines.",
                    ),
                    fmt_u64(buffered as u64),
                    t(lang, "buffered")
                )
            } else {
                t(
                    lang,
                    "Log streaming is paused. Click Resume to append incoming server lines.",
                )
                .into_owned()
            };
            ui.alert(paused_msg).primary();
        }

        // Full-height log console panel
        ui.column()
            .fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .overflow_hidden()
            .children(|ui| {
                // Table header
                ui.row()
                    .w_fill()
                    .px(12)
                    .py(7)
                    .gap(10)
                    .bg(palette.surface_2)
                    .items_center()
                    .children(|ui| {
                        ui.text(t(lang, "Time")).text_sm().font_medium().muted().w(74);
                        ui.text(t(lang, "Level")).text_sm().font_medium().muted().w(66);
                        ui.text(t(lang, "Source")).text_sm().font_medium().muted().w(82);
                        ui.text(t(lang, "Message"))
                            .text_sm()
                            .font_medium()
                            .muted()
                            .w_fill();
                    });
                ui.separator();

                if filtered.is_empty() {
                    ui.column().fill().center().p(28).children(|ui| {
                        let empty_msg = if state.logs.entries.is_empty() {
                            t(lang, "Nothing logged yet.")
                        } else {
                            t(lang, "Nothing matches.")
                        };
                        ui.empty(empty_msg).icon(IconName::Terminal);
                    });
                    return;
                }

                // Virtualized full-height monospace viewer with stick_to_end support
                let entries = &state.logs.entries;
                let mut list = ui.list(filtered.len()).estimated_row_height(26.0).fill();
                if state.logs.stick_to_end {
                    list = list.stick_to_end();
                }
                list.row_key(|row| entries[filtered[row]].seq)
                    .show(|ui, row| {
                        let line = &entries[filtered[row]];
                        let lv = infer_log_level(&line.text);
                        let (src, body) = parse_log_source(&line.text);

                        let (row_bg, pill_bg, pill_fg, msg_col) = match lv {
                            LogLevel::Error => (
                                palette.error_row_bg(),
                                palette.bad_bg(),
                                palette.bad,
                                palette.bad,
                            ),
                            LogLevel::Warn => (
                                palette.warn_tone.alpha(0.04),
                                palette.warn_bg(),
                                palette.warn,
                                palette.text,
                            ),
                            LogLevel::Info => (
                                palette.surface,
                                palette.surface_2,
                                palette.accent,
                                palette.text,
                            ),
                        };

                        ui.column().w_fill().bg(row_bg).children(|ui| {
                            ui.row()
                                .w_fill()
                                .px(12)
                                .py(4)
                                .gap(10)
                                .items_start()
                                .hover(|s| s.bg(palette.surface_2.alpha(0.55)))
                                .children(|ui| {
                                    // Timestamp (muted monospace)
                                    ui.text(clock_hms(line.t))
                                        .mono()
                                        .text_size(11.5)
                                        .text_color(palette.faint)
                                        .w(74);

                                    // Level badge
                                    ui.row().w(66).items_center().children(|ui| {
                                        ui.row()
                                            .px(6)
                                            .py(1)
                                            .bg(pill_bg)
                                            .rounded(3)
                                            .children(|ui| {
                                                ui.text(lv.pill_label())
                                                    .mono()
                                                    .text_size(10.5)
                                                    .font_semibold()
                                                    .text_color(pill_fg);
                                            });
                                    });

                                    // Source
                                    ui.text(src)
                                        .mono()
                                        .text_size(11.5)
                                        .muted()
                                        .truncate()
                                        .w(82);

                                    // Message with dimmed " | " field separators
                                    ui.column().w_fill().children(|ui| {
                                        ui.rich_text::<()>(|rt| {
                                            for (i, seg) in body.split(" | ").enumerate() {
                                                if i > 0 {
                                                    rt.text("  |  ")
                                                        .mono()
                                                        .text_color(palette.faint);
                                                }
                                                rt.text(seg).mono().text_color(msg_col);
                                            }
                                        })
                                        .text_size(12.0)
                                        .w_fill()
                                        .selectable();
                                    });
                                });
                            ui.separator();
                        });
                    });
            });
    });

    level_choice.write_to_state(&mut state.logs.level_filter);

    if copy_requested {
        let text = format_visible_logs(&state.logs.entries, &filtered);
        ui.copy_text(&text);
        ui.toast(format!(
            "{} ({} {})",
            t(lang, "Copied"),
            fmt_u64(filtered.len() as u64),
            t(lang, "lines")
        ));
    }
    if save_requested {
        ui.show_file_dialog(
            LOGS_SAVE_DIALOG_KEY,
            FileDialog::save_file()
                .title("Save FLYX logs")
                .file_name("flyx.log")
                .filter("Log files", &["log", "txt"]),
        );
    }
    if resume_requested {
        state.logs.resume();
    }
    if clear_requested {
        state.logs.entries.clear();
        state.logs.paused_buffer.clear();
        state.logs.missed = 0;
        ui.toast(t(lang, "Cleared log view"));
    }
    if refresh_requested {
        state.send_cmd(WorkerCommand::NudgeTelemetry);
    }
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
    fn infers_log_levels_matching_dashboard_rules() {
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

        assert_eq!(filter_log_indices(&lines, LevelChoice::All, ""), vec![0, 1, 2, 3]);
        assert_eq!(filter_log_indices(&lines, LevelChoice::Info, ""), vec![0, 3]);
        assert_eq!(filter_log_indices(&lines, LevelChoice::Warn, ""), vec![1]);
        assert_eq!(filter_log_indices(&lines, LevelChoice::Error, ""), vec![2]);
        assert_eq!(filter_log_indices(&lines, LevelChoice::All, "kv cache"), vec![2]);
        assert_eq!(filter_log_indices(&lines, LevelChoice::Info, "185.0"), vec![3]);

        let formatted = format_visible_logs(&lines, &[1, 2]);
        assert!(formatted.contains("[WARN] flyx: WARN low host RAM"));
        assert!(formatted.contains("[ERROR] cuda: failed to allocate KV cache"));
    }
}
