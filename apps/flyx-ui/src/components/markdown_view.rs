// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Native CPUI Markdown + `<think>` collapsible + copyable code block renderer.

use crate::format::fmt_u64;
use crate::i18n::{Lang, t};
use crate::markdown::{Block, InlineRun, parse_assistant_message};
use crate::theme::FlyxPalette;
use cpui::{IconName, Ui};

/// Safely opens an `http://` or `https://` URL in the user's default browser.
pub fn open_external_url(url: &str) {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return;
    }
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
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
                        open_external_url(&url);
                    }
                }

                Block::Paragraph(runs) => {
                    render_inline_paragraph(ui, runs);
                }

                Block::BulletItem(runs) => {
                    ui.row().w_fill().gap(8).items_start().children(|ui| {
                        ui.text("•").muted();
                        ui.column().w_fill().children(|ui| {
                            render_inline_paragraph(ui, runs);
                        });
                    });
                }

                Block::OrderedItem { number, runs } => {
                    ui.row().w_fill().gap(8).items_start().children(|ui| {
                        ui.text(format!("{number}.")).mono().muted();
                        ui.column().w_fill().children(|ui| {
                            render_inline_paragraph(ui, runs);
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
                                open_external_url(&url);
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
                                        ui.rich_text::<String>(|rt| {
                                            push_inline_runs(rt, cell, true);
                                        })
                                        .text_sm()
                                        .w_fill()
                                        .selectable();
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
                                                    render_inline_paragraph(ui, cell);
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

fn render_inline_paragraph(ui: &mut Ui<'_>, runs: &[InlineRun]) {
    let clicked = ui
        .rich_text::<String>(|rt| push_inline_runs(rt, runs, false))
        .w_fill()
        .selectable()
        .clicked_key();
    if let Some(url) = clicked {
        open_external_url(&url);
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
