// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Chat page stub (full implementation owned by Wave 3).

use crate::components::markdown_view::render_assistant_markdown;
use crate::i18n::t;
use crate::state::AppState;
use crate::theme::FlyxPalette;
use cpui::Ui;

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(10)
        .children(|ui| {
            ui.heading(t(lang, "Chat"));
            if state.chat.messages.is_empty() {
                ui.text(t(lang, "Start a conversation with the served model."))
                    .muted();
            } else {
                for (idx, msg) in state.chat.messages.iter().enumerate() {
                    ui.key(("chat-stub", idx), |ui| {
                        render_assistant_markdown(
                            ui,
                            lang,
                            &msg.content,
                            (!msg.thinking.is_empty()).then_some(msg.thinking.as_str()),
                            false,
                        );
                    });
                }
            }
        });
}
