// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Model management page stub (full implementation owned by Wave 3).

use crate::i18n::t;
use crate::pages::model_hub;
use crate::state::{AppState, ModelView};
use crate::theme::FlyxPalette;
use cpui::Ui;

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    ui.column().w_fill().gap(12).children(|ui| {
        let views = [
            (ModelView::Current, t(lang, "Current model").into_owned()),
            (ModelView::Library, t(lang, "Model library").into_owned()),
        ];
        ui.tabs(&mut state.model.view, &views).line();

        match state.model.view {
            ModelView::Current => {
                ui.column()
                    .w_fill()
                    .bg(palette.surface)
                    .border(1, palette.border)
                    .rounded(8)
                    .p(16)
                    .gap(8)
                    .children(|ui| {
                        let model_name = state
                            .telemetry
                            .as_ref()
                            .and_then(|tm| tm.model.id.as_deref())
                            .unwrap_or("No model loaded");
                        ui.heading(model_name);
                        ui.text(t(
                            lang,
                            "Active model card, KV/speculative/vision/LoRA settings, and reload controls.",
                        ))
                        .muted();
                    });
            }
            ModelView::Library => {
                model_hub::render(ui, state);
            }
        }
    });
}
