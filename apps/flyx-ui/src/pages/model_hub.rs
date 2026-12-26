// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Model library & Hugging Face Hub browser stub (full implementation owned by Wave 3).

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
        .gap(8)
        .children(|ui| {
            ui.heading(t(lang, "Model library"));
            ui.text(t(
                lang,
                "Hugging Face Hub search, quantization/tier inspection, and local model folders.",
            ))
            .muted();
        });
}
