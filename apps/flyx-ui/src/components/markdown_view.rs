// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Native CPUI Markdown + `<think>` collapsible + copyable code block renderer.

use crate::format::fmt_u64;
use crate::i18n::{Lang, t};
use crate::markdown::{Block, InlineRun, parse_assistant_message};
use crate::theme::FlyxPalette;
use cpui::{IconName, Ui};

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
    render_blocks(ui, lang, &blocks);
}

/// Renders a pre-parsed slice of Markdown [`Block`]s.
pub fn render_blocks(ui: &mut Ui<'_>, lang: Lang, blocks: &[Block]) {
    let palette = FlyxPalette::from_ui(ui);
    ui.column().w_fill().gap(8).children(|ui| {
        for (idx, block) in blocks.iter().enumerate() {
            ui.key(("md-blk", idx), |ui| match block {
                Block::Think {
                    content,
                    char_count,
                    complete,
                } => {
                    let title = if *complete {
                        format!(
                            "{} · {} {}",
                            t(lang, "Thought"),
                            fmt_u64(*char_count as u64),
                            t(lang, "characters")
                        )
                    } else {
                        t(lang, "Thinking").into_owned()
                    };
                    ui.collapsible(title).default_open(false).children(|ui| {
                        ui.row().w_fill().gap(10).items_stretch().children(|ui| {
                            ui.column()
                                .w(2)
                                .h_fill()
                                .bg(palette.border)
                                .children(|_| {});
                            ui.column().w_fill().py(4).children(|ui| {
                                ui.text(content).text_sm().muted().w_fill().selectable();
                            });
                        });
                    });
                }

                Block::Heading { level, runs } => {
                    let size = match level {
                        1 => 20.0,
                        2 => 17.5,
                        3 => 15.5,
                        _ => 14.5,
                    };
                    let clicked = ui
                        .rich_text::<String>(|rt| push_inline_runs(rt, runs, true))
                        .text_size(size)
                        .w_fill()
                        .selectable()
                        .clicked_key();
                    if let Some(url) = clicked {
                        open_or_copy_url(ui, lang, &url);
                    }
                }

                Block::Paragraph(runs) => {
                    render_inline_paragraph(ui, lang, runs);
                }

                Block::BulletItem(runs) => {
                    ui.row().w_fill().gap(8).items_start().children(|ui| {
                        ui.text("•").muted();
                        ui.column().w_fill().children(|ui| {
                            render_inline_paragraph(ui, lang, runs);
                        });
                    });
                }

                Block::OrderedItem { number, runs } => {
                    ui.row().w_fill().gap(8).items_start().children(|ui| {
                        ui.text(format!("{number}.")).mono().muted();
                        ui.column().w_fill().children(|ui| {
                            render_inline_paragraph(ui, lang, runs);
                        });
                    });
                }

                Block::BlockQuote(runs) => {
                    ui.row().w_fill().gap(10).items_stretch().children(|ui| {
                        ui.column()
                            .w(3)
                            .h_fill()
                            .bg(palette.accent.alpha(0.55))
                            .rounded(2)
                            .children(|_| {});
                        ui.column().w_fill().py(2).children(|ui| {
                            let clicked = ui
                                .rich_text::<String>(|rt| push_inline_runs(rt, runs, false))
                                .muted()
                                .w_fill()
                                .selectable()
                                .clicked_key();
                            if let Some(url) = clicked {
                                open_or_copy_url(ui, lang, &url);
                            }
                        });
                    });
                }

                Block::CodeBlock { id, lang: code_lang, code, .. } => {
                    ui.key(("code", *id), |ui| {
                        ui.column()
                            .w_fill()
                            .bg(palette.bg)
                            .border(1, palette.border)
                            .rounded(6)
                            .overflow_hidden()
                            .children(|ui| {
                                ui.row()
                                    .w_fill()
                                    .px(10)
                                    .py(4)
                                    .bg(palette.surface_2)
                                    .justify_between()
                                    .items_center()
                                    .children(|ui| {
                                        let label = code_lang.as_deref().unwrap_or("code");
                                        ui.text(label).text_sm().mono().muted();
                                        if ui
                                            .button(t(lang, "Copy"))
                                            .ghost()
                                            .small()
                                            .icon(IconName::Copy)
                                            .clicked()
                                        {
                                            ui.copy_text(code);
                                            ui.toast(t(lang, "Copied"));
                                        }
                                    });
                                ui.column().w_fill().p(10).children(|ui| {
                                    ui.text(code)
                                        .mono()
                                        .text_size(12.5)
                                        .w_fill()
                                        .selectable();
                                });
                            });
                    });
                }

                Block::Rule => {
                    ui.separator();
                }

                Block::Table { headers, rows } => {
                    let cols = headers.len().max(1);
                    ui.column()
                        .w_fill()
                        .border(1, palette.border)
                        .rounded(6)
                        .overflow_hidden()
                        .children(|ui| {
                            ui.grid_cols(cols as u32)
                                .w_fill()
                                .bg(palette.surface_2)
                                .px(8)
                                .py(6)
                                .gap(8)
                                .children(|ui| {
                                    for cell in headers {
                                        let clicked = ui
                                            .rich_text::<String>(|rt| {
                                                push_inline_runs(rt, cell, true);
                                            })
                                            .text_sm()
                                            .w_fill()
                                            .selectable()
                                            .clicked_key();
                                        if let Some(url) = clicked {
                                            open_or_copy_url(ui, lang, &url);
                                        }
                                    }
                                });
                            for (ri, row) in rows.iter().enumerate() {
                                ui.separator();
                                ui.key(("tr", ri), |ui| {
                                    ui.grid_cols(cols as u32)
                                        .w_fill()
                                        .px(8)
                                        .py(5)
                                        .gap(8)
                                        .children(|ui| {
                                            for ci in 0..cols {
                                                if let Some(cell) = row.get(ci) {
                                                    render_inline_paragraph(ui, lang, cell);
                                                } else {
                                                    ui.text("");
                                                }
                                            }
                                        });
                                });
                            }
                        });
                }
            });
        }
    });
}

fn open_or_copy_url(ui: &mut Ui<'_>, lang: Lang, url: &str) {
    if let Err(msg) = open_external_url(url) {
        ui.copy_text(url);
        ui.toast(t(lang, "Copied link"))
            .description(msg)
            .warning();
    }
}

fn render_inline_paragraph(ui: &mut Ui<'_>, lang: Lang, runs: &[InlineRun]) {
    let clicked = ui
        .rich_text::<String>(|rt| push_inline_runs(rt, runs, false))
        .w_fill()
        .selectable()
        .clicked_key();
    if let Some(url) = clicked {
        open_or_copy_url(ui, lang, &url);
    }
}

fn push_inline_runs(rt: &mut cpui::RichTextUi<'_, '_, String>, runs: &[InlineRun], bold_base: bool) {
    for run in runs {
        match run {
            InlineRun::Text(s) => {
                if bold_base {
                    rt.bold(s);
                } else {
                    rt.text(s);
                }
            }
            InlineRun::Bold(s) => {
                rt.bold(s);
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
                rt.link(label, url.clone());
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
