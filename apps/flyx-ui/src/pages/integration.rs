// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The Integration page: a coding agent to connect, the API's address with an example to copy, and the
//! API's reference.

mod examples;
mod reference;

use crate::api::types::CorsInfo;
use crate::components::agent_setup::{Served, render_agent_setup};
use crate::components::kit::{self, Fact};
use crate::components::rich_html::rich_html;
use crate::i18n::{Lang, para, t};
use crate::state::{AppState, ExampleCall, ExampleLanguage, ReferencePart, Tab};
use crate::theme::FlyxPalette;
use cpui::Ui;

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let served = Served::of(state);
    let lang = state.lang;
    ui.column().w_fill().max_w(1120).gap(16).children(|ui| {
        render_agent_setup(ui, state, &served);
        render_api(ui, state, &served);
        reference::render(ui, state, &served);
        ui.column().w_fill().px(24).children(|ui| {
            let faint = FlyxPalette::from_ui(ui).faint;
            rich_html(ui, para(lang, "more"), 12.0, faint);
        });
    });
}

fn render_api(ui: &mut Ui<'_>, state: &mut AppState, served: &Served) {
    let lang = state.lang;
    kit::panel(ui).p(24).gap(20).children(|ui| {
        kit::panel_head(ui, &t(lang, "SDKs and HTTP"), |_| {});
        let key = t(
            lang,
            if served.keyed {
                "required: Authorization: Bearer KEY, or x-api-key"
            } else {
                "none set: any value works"
            },
        );
        let none = t(lang, "No model");
        let cors = cors_note(
            lang,
            state.telemetry.as_ref().and_then(|t| t.server.cors.as_ref()),
        );
        kit::facts(
            ui,
            lang,
            &[
                (&t(lang, "OpenAI SDKs and compatible tools"), Fact::Copy(&served.openai_base())),
                (&t(lang, "Anthropic SDKs, Claude Code"), Fact::Copy(&served.origin)),
                (
                    &t(lang, "Model id"),
                    served.model.as_deref().map_or(Fact::Text(&none), Fact::Copy),
                ),
                (&t(lang, "API key"), Fact::Text(&key)),
                (&t(lang, "Web pages"), Fact::Text(&cors)),
            ],
        );
        ui.separator();
        render_example(ui, state, served);
    });
}

fn render_example(ui: &mut Ui<'_>, state: &mut AppState, served: &Served) {
    let lang = state.lang;
    let page = &mut state.integration;
    let faint = FlyxPalette::from_ui(ui).faint;
    ui.column().w_fill().gap(12).children(|ui| {
        ui.row().w_fill().flex_wrap().gap(12).items_center().children(|ui| {
            kit::on_well(ui, |ui| {
                ui.segmented(&mut page.example_language).children(|g| {
                    for (language, name) in examples::LANGUAGES {
                        g.item(language, name);
                    }
                });
            });
            let calls = [
                ExampleCall::Chat,
                ExampleCall::ChatStream,
                ExampleCall::Responses,
                ExampleCall::Messages,
            ]
            .map(|call| {
                let path = examples::path(call);
                let name = match call {
                    ExampleCall::ChatStream => format!("{path} · {}", t(lang, "Streaming")),
                    _ => path.to_owned(),
                };
                (call, name)
            });
            ui.select(&mut page.example_call, &calls).w(250);
        });
        let (language, call) = (page.example_language, page.example_call);
        if served.keyed {
            let powershell = language == ExampleLanguage::PowerShell;
            ui.text(t(
                lang,
                if powershell {
                    "Set $env:FLYX_KEY to the server API key first."
                } else {
                    "Set the FLYX_KEY environment variable to the server API key before launching."
                },
            ))
            .text_size(12.5)
            .muted()
            .w_fill();
        }
        ui.key((language as u8, call as u8), |ui| {
            kit::code(ui, lang, &examples::example(served, language, call));
            if let Some(install) = examples::install(language, call) {
                ui.text(install).mono().text_size(12).text_color(faint).selectable();
            }
        });
    });
}

/// Which pages a browser lets call the API from another origin: the server's `--cors`, as its telemetry
/// tells it (a server that does not tell is one with the default).
fn cors_note(lang: Lang, cors: Option<&CorsInfo>) -> String {
    if cors.is_some_and(|c| c.any) {
        return t(lang, "Any web page may call the API from a browser (--cors '*').").into_owned();
    }
    let own = if cors.is_some_and(|c| !c.loopback) {
        t(
            lang,
            "Pages on this machine may not call the API from a browser (--cors none); another site's pages need --cors ORIGIN.",
        )
    } else {
        t(
            lang,
            "Pages on this machine (localhost) may call the API from a browser; another site's pages need --cors ORIGIN.",
        )
    };
    match cors {
        Some(c) if !c.origins.is_empty() => {
            format!("{own} {} {}.", t(lang, "Also allowed:"), c.origins.join(", "))
        }
        _ => own.into_owned(),
    }
}

/// A link in the reference's text: a page of the console, or a part of the reference.
fn follow(state: &mut AppState, href: &str) {
    match href {
        "#requests" => state.switch_tab(Tab::Requests),
        "#d-telemetry" => state.integration.reference = ReferencePart::Telemetry,
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cors_note_tells_which_pages_may_call() {
        let note = |loopback, any, origins: &[&str]| {
            let origins = origins.iter().map(|o| (*o).to_owned()).collect();
            cors_note(Lang::En, Some(&CorsInfo { loopback, any, origins }))
        };
        assert_eq!(cors_note(Lang::En, None), note(true, false, &[]));
        assert!(note(true, false, &[]).starts_with("Pages on this machine (localhost) may call"));
        assert!(note(false, false, &[]).starts_with("Pages on this machine may not call"));
        assert!(note(true, true, &[]).starts_with("Any web page may call"));
        let named = note(true, false, &["https://a.example", "null"]);
        assert!(named.ends_with(" Also allowed: https://a.example, null."), "{named}");
    }
}
