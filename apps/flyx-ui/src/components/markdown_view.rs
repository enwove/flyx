// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Replies on screen: Markdown, foldable reasoning, and code to copy.

use crate::components::kit::quiet_icon;
use crate::format::fmt_u64;
use crate::i18n::{Lang, t};
use crate::markdown::{Block, ColumnAlign, InlineRun, parse_assistant_message};
use crate::theme::FlyxPalette;
use cpui::{Align, Color, FontWeight, IconName, Ui};

/// Validates that an external URL is an `http://` or `https://` URL without ASCII control
/// characters, double quotes, or whitespace.
pub fn validate_external_url(url: &str) -> bool {
    (url.starts_with("http://") || url.starts_with("https://"))
        && !url.bytes().any(|b| b < 0x20 || b == 0x7f || b == b'"')
        && !url.chars().any(char::is_whitespace)
}

/// Safely opens an `http://` or `https://` URL in the user's default browser without
/// invoking a command shell (`ShellExecuteW` on Windows, `open` on macOS, `xdg-open` on Unix).
pub fn open_external_url(url: &str) -> Result<(), String> {
    if !validate_external_url(url) {
        return Err("Refused to open invalid URL; copied to clipboard instead.".to_owned());
    }
    #[cfg(target_os = "windows")]
    {
        #[link(name = "shell32")]
        unsafe extern "system" {
            fn ShellExecuteW(
                hwnd: *mut std::ffi::c_void,
                lp_operation: *const u16,
                lp_file: *const u16,
                lp_parameters: *const u16,
                lp_directory: *const u16,
                n_show_cmd: i32,
            ) -> isize;
        }
        const SW_SHOWNORMAL: i32 = 1;
        let verb: Vec<u16> = "open\0".encode_utf16().collect();
        let target: Vec<u16> = url.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: `verb` and `target` are NUL-terminated UTF-16 buffers valid for this FFI call.
        let rc = unsafe {
            ShellExecuteW(
                std::ptr::null_mut(),
                verb.as_ptr(),
                target.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                SW_SHOWNORMAL,
            )
        };
        if rc > 32 {
            Ok(())
        } else {
            Err(format!(
                "Could not launch browser (ShellExecuteW code {rc}); URL copied to clipboard."
            ))
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        use std::process::{Command, Stdio};
        let opener = if cfg!(target_os = "macos") {
            "open"
        } else {
            "xdg-open"
        };
        let mut child = Command::new(opener)
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not launch browser ({e}); URL copied to clipboard."))?;
        let _ = std::thread::Builder::new()
            .name("url-open".into())
            .spawn(move || {
                let _ = child.wait();
            });
        Ok(())
    }
}

/// Renders an assistant reply (optional structured `reasoning_content` + Markdown body).
pub fn render_assistant_markdown(
    ui: &mut Ui<'_>,
    lang: Lang,
    content: &str,
    reasoning: Option<&str>,
    is_streaming: bool,
) {
    let blocks = parse_assistant_message(content, reasoning, is_streaming);
    ui.column().w_fill().text_size(13.5).line_height(22).children(|ui| {
        render_blocks(ui, lang, &blocks);
    });
}

/// Renders a pre-parsed slice of Markdown [`Block`]s in the container's text size.
pub fn render_blocks(ui: &mut Ui<'_>, lang: Lang, blocks: &[Block]) {
    ui.column().w_fill().children(|ui| {
        for (idx, block) in blocks.iter().enumerate() {
            let above = if idx == 0 {
                0.0
            } else {
                gap_above(&blocks[idx - 1], block)
            };
            ui.key(("md-blk", idx), |ui| {
                ui.column().w_fill().pt(above).children(|ui| {
                    render_block(ui, lang, block, marker_width(blocks, idx));
                });
            });
        }
    });
}

/// The space between two blocks: a list's items stand close, a heading opens its section.
fn gap_above(prev: &Block, block: &Block) -> f32 {
    let is_framed = |b: &Block| matches!(b, Block::CodeBlock { .. } | Block::Table { .. });
    match (prev, block) {
        (Block::Heading { .. }, _) => 8.0,
        (_, Block::Heading { level: 1 | 2, .. }) => 26.0,
        (_, Block::Heading { .. }) | (_, Block::Rule) | (Block::Rule, _) => 20.0,
        _ if is_item(prev) && is_item(block) => 5.0,
        _ if is_framed(prev) || is_framed(block) => 16.0,
        _ => 12.0,
    }
}

fn is_item(block: &Block) -> bool {
    matches!(block, Block::BulletItem { .. } | Block::OrderedItem { .. })
}

/// The room for markers in the list around `blocks[idx]`, so all its items' text starts alike.
fn marker_width(blocks: &[Block], idx: usize) -> f32 {
    let before = blocks[..idx].iter().rev().take_while(|b| is_item(b));
    let after = blocks[idx..].iter().take_while(|b| is_item(b));
    let highest = before
        .chain(after)
        .filter_map(|b| match b {
            Block::OrderedItem { number, .. } => Some(*number),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    18.0 + 9.0 * highest.max(1).ilog10() as f32
}

fn render_block(ui: &mut Ui<'_>, lang: Lang, block: &Block, marker_w: f32) {
    let palette = FlyxPalette::from_ui(ui);
    match block {
        Block::Think {
            content,
            char_count,
            complete,
        } => {
            let title = if *complete {
                t(lang, &format!("Thought · {} characters", fmt_u64(*char_count as u64))).into_owned()
            } else {
                t(lang, "Thinking").into_owned()
            };
            let open = ui.local("open", || false);
            if thinking(ui, &title, open, content) {
                ui.local_mut("open", || false, |v| *v = !open);
            }
        }

        Block::Heading { level, runs } => {
            let (size, line) = match level {
                1 => (19.0, 28.0),
                2 => (17.0, 26.0),
                3 => (15.0, 24.0),
                _ => (14.0, 24.0),
            };
            let clicked = ui
                .rich_text::<String>(|rt| push_inline_runs(rt, runs, true, palette.accent))
                .text_size(size)
                .line_height(line)
                .w_fill()
                .selectable()
                .clicked_key();
            open_clicked(ui, lang, clicked);
        }

        Block::Paragraph(runs) => render_inlines(ui, lang, runs),

        Block::BulletItem { depth, runs } => {
            let bullet = if depth % 2 == 0 { "•" } else { "◦" };
            render_item(ui, lang, *depth, (bullet, marker_w), runs);
        }

        Block::OrderedItem {
            depth,
            number,
            runs,
        } => render_item(ui, lang, *depth, (&format!("{number}."), marker_w), runs),

        Block::BlockQuote(runs) => {
            ui.row().w_fill().gap(14).items_stretch().children(|ui| {
                rail(ui, palette.border);
                ui.column().w_fill().text_color(palette.muted).children(|ui| {
                    render_inlines(ui, lang, runs);
                });
            });
        }

        Block::CodeBlock {
            id,
            lang: code_lang,
            code,
            ..
        } => {
            ui.key(("code", *id), |ui| {
                code_block(ui, lang, code_lang.as_deref(), code);
            });
        }

        Block::Rule => {
            ui.separator();
        }

        Block::Table {
            align,
            headers,
            rows,
        } => render_table(ui, lang, align, headers, rows),
    }
}

/// The upright line beside text set apart from the reply.
fn rail(ui: &mut Ui<'_>, color: Color) {
    ui.column().w(2).h_fill().bg(color).rounded(1).children(|_| {});
}

/// Reasoning under a quiet heading, folded unless `open`; true when the heading was clicked.
pub fn thinking(ui: &mut Ui<'_>, title: &str, open: bool, text: &str) -> bool {
    let palette = FlyxPalette::from_ui(ui);
    let mut theme = ui.theme();
    theme.accent = palette.muted;
    theme.accent_hover = palette.text;
    let mut clicked = false;
    ui.column().w_fill().gap(6).children(|ui| {
        clicked = ui.with_theme(theme, |ui| {
            // Moved back by the button's own padding, onto the text's edge.
            ui.button(title)
                .link()
                .small()
                .icon_end(if open {
                    IconName::ChevronDown
                } else {
                    IconName::ChevronRight
                })
                .offset(-2, 0)
                .clicked()
        });
        if open {
            ui.row().w_fill().gap(14).items_stretch().children(|ui| {
                rail(ui, palette.border);
                ui.text(text)
                    .text_size(13)
                    .line_height(21)
                    .text_color(palette.muted)
                    .w_fill()
                    .selectable();
            });
        }
    });
    clicked
}

/// Code on a well under its `label`; long lines scroll sideways instead of wrapping.
pub fn code_block(ui: &mut Ui<'_>, lang: Lang, label: Option<&str>, code: &str) {
    let palette = FlyxPalette::from_ui(ui);
    ui.column()
        .w_fill()
        .bg(palette.bg)
        .border(1, palette.border.alpha(palette.border.a * 0.7))
        .rounded(8)
        .children(|ui| {
            if let Some(label) = label {
                ui.row().w_fill().h(34).pl(16).items_center().children(|ui| {
                    ui.text(label).text_size(12).text_color(palette.faint);
                });
            }
            ui.scroll().flex_row().w_fill().children(|ui| {
                ui.column()
                    .px(16)
                    .pt(if label.is_some() { 0 } else { 12 })
                    .pb(14)
                    .children(|ui| {
                        ui.text(code.trim_end()).mono().text_size(12.5).line_height(20).selectable();
                    });
            });
            ui.row().absolute().top(3).right(4).children(|ui| {
                if quiet_icon(ui, IconName::Copy, &t(lang, "Copy"), true).clicked() {
                    ui.copy_text(code);
                    ui.toast(t(lang, "Copied"));
                }
            });
        });
}

fn render_item(
    ui: &mut Ui<'_>,
    lang: Lang,
    depth: usize,
    (marker, marker_w): (&str, f32),
    runs: &[InlineRun],
) {
    let palette = FlyxPalette::from_ui(ui);
    ui.row()
        .w_fill()
        .pl(depth as f32 * 24.0)
        .gap(6)
        .items_start()
        .children(|ui| {
            ui.text(marker).w(marker_w).tabular_nums(true).text_color(palette.faint);
            ui.column().w_fill().children(|ui| render_inlines(ui, lang, runs));
        });
}

/// About how wide `runs` are on one line in a table's text size.
fn text_width(runs: &[InlineRun]) -> f32 {
    runs.iter()
        .map(|run| match run {
            InlineRun::Text(s)
            | InlineRun::Bold(s)
            | InlineRun::Italic(s)
            | InlineRun::Code(s)
            | InlineRun::Strike(s)
            | InlineRun::Link { label: s, .. } => s
                .chars()
                .map(|c| match c {
                    '\u{1100}'.. => 14.0,
                    'A'..='Z' => 9.5,
                    _ => 8.0,
                })
                .sum(),
            InlineRun::LineBreak => 0.0,
        })
        .sum()
}

/// Column widths for `room`: a column keeps what one line of it takes, up to `LEAST`, and those
/// that want more share what is left. They exceed `room` when it does not hold every column.
fn column_widths(wanted: &[f32], room: f32) -> Vec<f32> {
    const LEAST: f32 = 96.0;
    let least: Vec<f32> = wanted.iter().map(|w| w.clamp(24.0, LEAST)).collect();
    let left = (room - least.iter().sum::<f32>()).max(0.0);
    let short: f32 = wanted.iter().map(|w| (w - LEAST).max(0.0)).sum();
    let spare = (left - short).max(0.0) / wanted.len() as f32;
    let scale = if short > 0.0 { (left / short).min(1.0) } else { 0.0 };
    wanted
        .iter()
        .zip(least)
        .map(|(w, least)| least + (w - LEAST).max(0.0) * scale + spare)
        .collect()
}

/// Rows parted by hairlines; a table too wide for the page scrolls sideways.
fn render_table(
    ui: &mut Ui<'_>,
    lang: Lang,
    align: &[ColumnAlign],
    headers: &[Vec<InlineRun>],
    rows: &[Vec<Vec<InlineRun>>],
) {
    const GAP: f32 = 20.0;
    let palette = FlyxPalette::from_ui(ui);
    let wanted: Vec<f32> = (0..headers.len().max(1))
        .map(|col| {
            std::iter::once(headers)
                .chain(rows.iter().map(Vec::as_slice))
                .filter_map(|row| row.get(col))
                .map(|cell| text_width(cell))
                .fold(0.0, f32::max)
        })
        .collect();
    let gaps = GAP * (wanted.len() - 1) as f32;
    let widths = column_widths(&wanted, ui.available_width() - gaps);
    let width = widths.iter().sum::<f32>() + gaps;

    let row = |ui: &mut Ui<'_>, cells: &[Vec<InlineRun>], head: bool| {
        ui.grid_cols(widths.len() as u32)
            .col_weights(&widths)
            .w_fill()
            .py(if head { 6 } else { 8 })
            .gap(GAP)
            .children(|ui| {
                for col in 0..widths.len() {
                    let cell = cells.get(col).map_or(&[][..], Vec::as_slice);
                    let text = ui
                        .rich_text::<String>(|rt| push_inline_runs(rt, cell, head, palette.accent))
                        .text_align(match align.get(col).copied().unwrap_or_default() {
                            ColumnAlign::Start => Align::Start,
                            ColumnAlign::Center => Align::Center,
                            ColumnAlign::End => Align::End,
                        })
                        .text_size(if head { 12.5 } else { 13.5 })
                        .line_height(20)
                        .tabular_nums(true)
                        .w_fill()
                        .selectable();
                    let clicked = if head {
                        text.text_color(palette.muted).clicked_key()
                    } else {
                        text.clicked_key()
                    };
                    open_clicked(ui, lang, clicked);
                }
            });
    };
    ui.scroll().flex_row().w_fill().children(|ui| {
        ui.column().w(width).children(|ui| {
            row(ui, headers, true);
            for (i, cells) in rows.iter().enumerate() {
                ui.separator();
                ui.key(("tr", i), |ui| row(ui, cells, false));
            }
        });
    });
}

fn open_clicked(ui: &mut Ui<'_>, lang: Lang, url: Option<String>) {
    if let Some(url) = url
        && let Err(msg) = open_external_url(&url)
    {
        ui.copy_text(&url);
        ui.toast(t(lang, "Copied link")).description(msg).warning();
    }
}

fn render_inlines(ui: &mut Ui<'_>, lang: Lang, runs: &[InlineRun]) {
    let palette = FlyxPalette::from_ui(ui);
    let clicked = ui
        .rich_text::<String>(|rt| push_inline_runs(rt, runs, false, palette.accent))
        .w_fill()
        .selectable()
        .clicked_key();
    open_clicked(ui, lang, clicked);
}

fn push_inline_runs(rt: &mut cpui::RichTextUi<'_, '_, String>, runs: &[InlineRun], strong: bool, link: Color) {
    for run in runs {
        match run {
            InlineRun::Text(s) if !strong => {
                rt.text(s);
            }
            InlineRun::Text(s) | InlineRun::Bold(s) => {
                rt.text(s).font_weight(FontWeight::SEMIBOLD);
            }
            InlineRun::Italic(s) => {
                rt.italic(s);
            }
            InlineRun::Code(s) => {
                rt.code(s);
            }
            InlineRun::Strike(s) => {
                rt.text(s).line_through().muted();
            }
            InlineRun::Link { label, url } => {
                rt.link(label, url.clone()).text_color(link);
            }
            InlineRun::LineBreak => {
                rt.text("\n");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_table_columns_keep_their_width() {
        // Room for all: the spare is shared alike.
        assert_eq!(column_widths(&[50.0, 90.0], 160.0), vec![60.0, 100.0]);
        // Only the long column gives way.
        assert_eq!(column_widths(&[50.0, 600.0], 350.0), vec![50.0, 300.0]);
        // Too little room: wider than it, to be scrolled.
        assert_eq!(column_widths(&[200.0, 200.0], 100.0), vec![96.0, 96.0]);
    }

    #[test]
    fn validates_external_urls_strictly() {
        assert!(validate_external_url("https://huggingface.co/Qwen/Qwen3-8B"));
        assert!(validate_external_url("http://127.0.0.1:8080/v1/models?a=1#top"));
        assert!(!validate_external_url("javascript:alert(1)"));
        assert!(!validate_external_url("file:///C:/Windows/system32/calc.exe"));
        assert!(!validate_external_url("https://example.com/a\"b"));
        assert!(!validate_external_url("https://example.com/a b"));
        assert!(!validate_external_url("https://example.com/\ncalc"));
        assert!(!validate_external_url("https://example.com/\x00foo"));
        assert!(!validate_external_url("https://example.com/\x7ffoo"));
        assert!(open_external_url("javascript:alert(1)").is_err());
    }
}
