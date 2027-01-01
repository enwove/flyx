// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The API's reference, a part at a time. Its sentences are translated whole with their code in place
//! (`i18n::tx`).

use super::{examples, follow};
use crate::api::types::ResolvedSamplingInfo;
use crate::components::agent_setup::Served;
use crate::components::kit;
use crate::components::rich_html::rich_html;
use crate::i18n::{Lang, para, t, tx};
use crate::state::{AppState, ReferencePart};
use crate::theme::FlyxPalette;
use cpui::{Align, IconName, Ui};
use std::borrow::Cow;

/// `(names, what it is)`.
type Rows = &'static [(&'static str, &'static str)];

struct Group {
    title: &'static str,
    endpoints: &'static [Endpoint],
}

struct Endpoint {
    method: &'static str,
    path: &'static str,
    what: &'static str,
    notes: &'static [&'static str],
}

pub fn render(ui: &mut Ui<'_>, state: &mut AppState, served: &Served) {
    let lang = state.lang;
    let mut link = None;
    // The tabs and the endpoints' rows reach past the text's edge, for the fill under the pointer.
    kit::panel(ui).px(12).py(20).gap(20).children(|ui| {
        ui.column().w_fill().children(|ui| {
            let parts = [
                (ReferencePart::Endpoints, t(lang, "Endpoints")),
                (ReferencePart::Fields, t(lang, "Request fields")),
                (ReferencePart::Sampling, t(lang, "Sampling defaults")),
                (ReferencePart::Sessions, t(lang, "Sessions")),
                (ReferencePart::Flags, t(lang, "flyx serve flags")),
                (ReferencePart::Telemetry, t(lang, "Telemetry")),
            ];
            ui.tabs(&mut state.integration.reference, &parts).line();
        });
        let part = state.integration.reference;
        ui.key(part as u8, |ui| match part {
            ReferencePart::Endpoints => render_endpoints(ui, lang, &mut link),
            _ => {
                ui.column().w_fill().px(12).gap(20).children(|ui| match part {
                    ReferencePart::Endpoints => {}
                    ReferencePart::Fields => render_fields(ui, lang, &mut link),
                    ReferencePart::Sampling => render_sampling(ui, state),
                    ReferencePart::Sessions => {
                        for key in ["sessions1", "sessionsCompact", "sessionsDisk", "sessions2", "sessionsInspect"] {
                            paragraph(ui, para(lang, key), &mut link);
                        }
                    }
                    ReferencePart::Flags => {
                        lead(ui, lang, "<code>flyx serve [MODEL] [flags]</code>. MODEL is a <code>.gguf</code> or <code>.flyx</code> path, or <code>org/name:QUANT</code>. Without one, the model served last, or none.", &mut link);
                        for (title, rows) in FLAGS {
                            ui.column().w_fill().gap(8).children(|ui| {
                                caption(ui, &t(lang, title));
                                let width = names_width(ui);
                                render_rows(ui, lang, rows, width, &mut link);
                            });
                        }
                    }
                    ReferencePart::Telemetry => {
                        lead(ui, lang, "<code>GET /v1/telemetry</code>, JSON, <code>schema_version: 1</code>. This page reads it once a second, at no measurable cost to decoding. <code>flyx monitor URL</code> draws the same in a terminal.", &mut link);
                        kit::code(ui, lang, &examples::telemetry(served, state.integration.shell));
                        let width = names_width(ui);
                        render_rows(ui, lang, TELEMETRY, width, &mut link);
                    }
                });
            }
        });
    });
    if let Some(href) = link {
        follow(state, &href);
    }
}

/// A sentence of the reference: most are whole translations with their code, some plain strings.
fn sentence(lang: Lang, en: &'static str) -> Cow<'static, str> {
    match tx(lang, en) {
        same if same == en => t(lang, en),
        translated => translated,
    }
}

fn caption(ui: &mut Ui<'_>, text: &str) {
    ui.text(text).text_size(12.5).font_semibold();
}

fn paragraph(ui: &mut Ui<'_>, html: &str, link: &mut Option<String>) {
    let text = FlyxPalette::from_ui(ui).text;
    ui.column().w_fill().max_w(800).children(|ui| {
        *link = rich_html(ui, html, 13.5, text).or(link.take());
    });
}

fn lead(ui: &mut Ui<'_>, lang: Lang, en: &'static str, link: &mut Option<String>) {
    let muted = FlyxPalette::from_ui(ui).muted;
    *link = rich_html(ui, &sentence(lang, en), 12.5, muted).or(link.take());
}

fn names(ui: &mut Ui<'_>, text: &str, width: f32) {
    ui.text(text).mono().text_size(12).line_height(20).w(width).selectable();
}

/// A width for a table's names: they wrap in their column before they squeeze the text.
fn names_width(ui: &mut Ui<'_>) -> f32 {
    (ui.available_width() * 0.32).clamp(150.0, 260.0)
}

fn render_rows(ui: &mut Ui<'_>, lang: Lang, rows: Rows, width: f32, link: &mut Option<String>) {
    ui.column().w_fill().gap(8).children(|ui| {
        for (i, (name, what)) in rows.iter().enumerate() {
            ui.key(i, |ui| {
                ui.row().w_fill().gap(16).items_start().children(|ui| {
                    names(ui, name, width);
                    lead(ui, lang, what, link);
                });
            });
        }
    });
}

fn render_endpoints(ui: &mut Ui<'_>, lang: Lang, link: &mut Option<String>) {
    for group in ENDPOINTS {
        ui.key(group.title, |ui| {
            ui.column().w_fill().children(|ui| {
                ui.column().w_fill().px(12).pb(6).gap(2).children(|ui| {
                    caption(ui, &t(lang, group.title));
                    if group.title == "Model management" {
                        lead(ui, lang, "From this machine only, with <code>--api-key</code> for the key's holder, or with <code>--no-auth</code>.", link);
                    }
                });
                for (i, endpoint) in group.endpoints.iter().enumerate() {
                    ui.key(i, |ui| render_endpoint(ui, lang, endpoint, link));
                }
            });
        });
    }
}

fn render_endpoint(ui: &mut Ui<'_>, lang: Lang, endpoint: &'static Endpoint, link: &mut Option<String>) {
    const METHOD: f32 = 78.0;
    const PATH: f32 = 220.0;
    let p = FlyxPalette::from_ui(ui);
    let what = t(lang, endpoint.what);
    let more = !endpoint.notes.is_empty();
    let mut open = ui.local("open", || false);
    let mut toggled = false;
    let row = ui.row().w_fill().min_h(34).px(12).gap(12).rounded(6).items_center();
    let (_, row) = row.when(more, |r| r.hover(|s| s.bg(p.bg))).children_with_response(|ui| {
        ui.text(endpoint.method).mono().text_size(11.5).text_color(p.faint).w(METHOD);
        ui.text(endpoint.path).mono().text_size(12.5).w(PATH);
        ui.text(&what).text_size(12.5).muted().w_fill();
        if more {
            let icon = if open { IconName::ChevronDown } else { IconName::ChevronRight };
            let button = ui.button(&what).ghost().small().icon(icon).icon_only();
            // The chevron, not its hover fill, ends at the text's edge.
            toggled = button.tooltip(t(lang, "View details")).mr(-10).clicked();
        }
    });
    if more && (toggled || row.clicked()) {
        open = !open;
        ui.local_mut("open", || false, |v| *v = open);
    }
    if !open {
        return;
    }
    ui.column().w_fill().pl(12.0 + METHOD + 12.0).pr(12).pt(4).pb(16).gap(8).children(|ui| {
        let load = (endpoint.method, endpoint.path) == ("POST", "/v1/load");
        if load {
            kit::code(ui, lang, LOAD_BODY);
            // What a field is stands under what the endpoint is.
            render_rows(ui, lang, LOAD_FIELDS, PATH - 4.0, link);
        }
        for (i, note) in endpoint.notes.iter().enumerate() {
            ui.key(("note", i), |ui| lead(ui, lang, note, link));
        }
    });
}

fn render_fields(ui: &mut Ui<'_>, lang: Lang, link: &mut Option<String>) {
    let width = names_width(ui);
    ui.column().w_fill().gap(8).children(|ui| {
        ui.row().w_fill().gap(16).children(|ui| {
            let faint = FlyxPalette::from_ui(ui).faint;
            ui.text(t(lang, "Field")).text_size(12).text_color(faint).w(width);
            ui.text(t(lang, "API")).text_size(12).text_color(faint).w(80);
            ui.text(t(lang, "Effect")).text_size(12).text_color(faint).w_fill();
        });
        for (i, (field, api, effect)) in FIELDS.iter().enumerate() {
            ui.key(i, |ui| {
                ui.row().w_fill().gap(16).items_start().children(|ui| {
                    names(ui, field, width);
                    let api = if *api == "all" { t(lang, api) } else { (*api).into() };
                    ui.text(api).text_size(12.5).line_height(20).muted().w(80);
                    lead(ui, lang, effect, link);
                });
            });
        }
    });
    lead(ui, lang, "Not supported: <code>repetition_penalty</code>; audio, video, and remote image URLs get a 400 (send images as base64 data URIs or Anthropic base64 blocks with a vision model).", link);
}

fn render_sampling(ui: &mut Ui<'_>, state: &AppState) {
    let lang = state.lang;
    let p = FlyxPalette::from_ui(ui);
    let defaults = state.telemetry.as_ref().and_then(|t| t.sampling_defaults.as_ref());
    let columns = [
        ("Thinking on", defaults.map(|d| sampling_cells(&d.thinking))),
        ("Thinking off", defaults.map(|d| sampling_cells(&d.non_thinking))),
    ];
    ui.column().w_fill().max_w(480).gap(10).children(|ui| {
        ui.row().w_fill().gap(16).children(|ui| {
            ui.spacer();
            for (name, _) in &columns {
                ui.text(t(lang, name)).text_size(12).text_color(p.faint).text_align(Align::End).w(110);
            }
        });
        for (i, name) in ["temperature", "top_p", "top_k", "presence_penalty", "frequency_penalty"]
            .into_iter()
            .enumerate()
        {
            ui.row().w_fill().gap(16).items_center().children(|ui| {
                ui.text(name).mono().text_size(12.5).w_fill();
                for (_, cells) in &columns {
                    let (value, origin) = cells.as_ref().map_or(("–", ""), |c| (&c[i].0, c[i].1));
                    let cell = ui.text(value).tabular_nums(true).text_align(Align::End).w(110);
                    if !origin.is_empty() {
                        cell.tooltip(origin);
                    }
                }
            });
        }
    });
    ui.text("GET /v1/telemetry · sampling_defaults").mono().text_size(12).text_color(p.faint).selectable();
}

/// The five fields' values, each with where it is from.
fn sampling_cells(s: &ResolvedSamplingInfo) -> [(String, &str); 5] {
    [
        (sampling_value(s.temperature.value), &s.temperature.origin),
        (sampling_value(s.top_p.value), &s.top_p.origin),
        (s.top_k.value.to_string(), &s.top_k.origin),
        (sampling_value(s.presence_penalty.value), &s.presence_penalty.origin),
        (sampling_value(s.frequency_penalty.value), &s.frequency_penalty.origin),
    ]
}

/// Six decimals hide what a float32 adds to a value such as 0.95.
fn sampling_value(v: f64) -> String {
    let v = (v * 1e6).round() / 1e6;
    if v.is_finite() { (v + 0.0).to_string() } else { "–".to_owned() }
}

const LOAD_BODY: &str = r#"{"model": "unsloth/Qwen3.8-27B-GGUF:UD-IQ2_S",
 "drafters": ["z-lab/Qwen3.8-27B-DFlash2"],
 "ctx": 32768, "drafter": "all", "kv": "fp8", "kv_ram": "auto"}"#;

const ENDPOINTS: &[Group] = &[
    Group {
        title: "OpenAI-compatible",
        endpoints: &[
            Endpoint {
                method: "POST",
                path: "/v1/chat/completions",
                what: "Chat",
                notes: &[
                    "<code>messages</code>, <code>tools</code> (<code>strict: false</code> lets a tool's arguments be any object), <code>tool_choice</code> (<code>auto</code>, <code>required</code>, <code>none</code>, or a named function), <code>parallel_tool_calls</code>",
                    "<code>response_format</code>: <code>json_object</code> or <code>json_schema</code>; with <code>tool_choice</code> <code>required</code> or a named function, a 400",
                    "<code>stream</code>, <code>stream_options.include_usage</code>",
                    "<code>max_tokens</code> / <code>max_completion_tokens</code>, <code>stop</code>, <code>seed</code>",
                    "<code>temperature</code>, <code>top_p</code>, <code>top_k</code>, <code>presence_penalty</code>, <code>frequency_penalty</code> (-2 to 2)",
                    "<code>reasoning_effort</code> (<code>none</code>, <code>minimal</code>, <code>low</code>, <code>medium</code>, <code>high</code>, <code>xhigh</code>), <code>enable_thinking</code>, and <code>chat_template_kwargs</code> (every key reaches the template)",
                    "Thinking comes back as <code>reasoning_content</code>, calls as <code>tool_calls</code> (streamed incrementally as deltas); <code>usage.prompt_tokens_details.cached_tokens</code> counts prompt tokens reused from the session.",
                ],
            },
            Endpoint {
                method: "POST",
                path: "/v1/responses",
                what: "Responses",
                notes: &[
                    "<code>input</code> (a string, or items: messages, <code>reasoning</code>, <code>function_call</code>, <code>function_call_output</code>), <code>instructions</code>",
                    "<code>previous_response_id</code>, <code>store</code>, function <code>tools</code> (standalone or in a <code>namespace</code>), <code>tool_choice</code>, <code>parallel_tool_calls</code>. Calls to a namespaced function carry its <code>namespace</code> and <code>name</code>.",
                    "<code>text.format</code> (<code>json_object</code>, <code>json_schema</code>; with <code>tool_choice</code> <code>required</code> or a named function, a 400), <code>reasoning.effort</code> (<code>none</code>: no thinking)",
                    "<code>max_output_tokens</code>, <code>temperature</code>, <code>top_p</code>, <code>top_k</code>, <code>seed</code>, <code>stream</code>",
                    "A retry that replaces an active response leaves its partial output and usage under <code>status: incomplete</code>. The stream ends with <code>response.incomplete</code>.",
                    "Refused with a 400: built-in and custom tool types, <code>background</code>, <code>conversation</code>, <code>prompt</code>.",
                    "Stored responses: <code>GET</code> and <code>DELETE /v1/responses/{id}</code>, <code>GET /v1/responses/{id}/input_items</code>; in memory, 256 MB, oldest dropped first.",
                ],
            },
            Endpoint {
                method: "POST",
                path: "/v1/completions",
                what: "Raw text completion",
                notes: &[
                    "Send <code>prompt</code> as a string. Sampling fields are the same as for chat. <code>max_tokens</code> defaults to 16 when omitted or null.",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/v1/models",
                what: "The loaded model",
                notes: &[
                    "Empty while no model is loaded.",
                    "<code>GET /v1/models/{id}</code> returns the loaded model object, or 404 (<code>model_not_found</code>) when unloaded or unknown.",
                ],
            },
        ],
    },
    Group {
        title: "Anthropic-compatible",
        endpoints: &[
            Endpoint {
                method: "POST",
                path: "/v1/messages",
                what: "Messages",
                notes: &[
                    "<code>system</code>, text / <code>tool_use</code> / <code>tool_result</code> / <code>thinking</code> blocks, <code>tools</code>",
                    "<code>tool_choice</code> (<code>auto</code>, <code>any</code>, <code>tool</code>, <code>none</code>; <code>disable_parallel_tool_use</code>), <code>thinking</code> (<code>enabled</code> / <code>adaptive</code> / <code>disabled</code>), <code>stop_sequences</code>, <code>stream</code>",
                    "A 400 for <code>thinking</code> <code>enabled</code> on a model whose chat template has no thinking markers this build reads, unless <code>chat_template_kwargs</code> turn thinking off; <code>adaptive</code> and <code>disabled</code> are taken there.",
                    "<code>output_config.format</code> (<code>json_schema</code>; with <code>tool_choice</code> <code>any</code> or <code>tool</code>, a 400), <code>output_config.effort</code> (<code>low</code>, <code>medium</code>, <code>high</code>, <code>max</code>)",
                    "<code>cache_control</code> marks stable prefixes in system blocks, tool definitions and messages. FLYX can reuse a checkpoint when its rendered tokens match the new prompt exactly.",
                    "<code>max_tokens: 0</code> prewarms a prompt without generating output. Send a non-streaming request. An edited prefix can reuse only an earlier matching checkpoint.",
                    "<code>cache_read_input_tokens</code> reports how many input tokens were actually reused.",
                    "Claude Code's <code>x-anthropic-billing-header</code> line is left out of the system prompt: it changes on every request and would defeat prompt reuse. <code>--keep-billing-header</code> keeps it.",
                ],
            },
            Endpoint {
                method: "POST",
                path: "/v1/messages/count_tokens",
                what: "Prompt size of a Messages request",
                notes: &[
                    "The same body as <code>/v1/messages</code>, read and rendered as there, with the same 400s. Not checked here: <code>stream</code>, the rules of <code>max_tokens: 0</code>, and what is checked as a reply is prepared: the context length; a JSON answer, or a tool call <code>tool_choice</code> <code>any</code> or <code>tool</code> requires, that the model's reply format cannot constrain (gpt-oss's: a 400 from <code>/v1/messages</code>, a count here); a schema or tools that compile to no grammar where the reply needs one.",
                ],
            },
        ],
    },
    Group {
        title: "Model management",
        endpoints: &[
            Endpoint {
                method: "GET",
                path: "/v1/load",
                what: "Load state",
                notes: &[
                    "<code>state</code>: <code>none</code>, <code>fetching</code>, <code>loading</code>, <code>ready</code>, <code>failed</code>",
                    "<code>progress</code> (file, bytes done and in all, bytes a second), <code>error</code>, <code>notes</code>, what was loaded and what the settings file remembers",
                ],
            },
            Endpoint {
                method: "POST",
                path: "/v1/load",
                what: "Load a model",
                notes: &[
                    "202 and the state; 409 while another load runs. The current model keeps answering while the new one is fetched.",
                    "If the new model fails to load, no model is served until another is loaded (<code>\"state\": \"failed\"</code>).",
                ],
            },
            Endpoint {
                method: "DELETE",
                path: "/v1/load",
                what: "Stop a fetch",
                notes: &[
                    "What came stays in the cache; loading the same name again goes on from there.",
                ],
            },
            Endpoint {
                method: "GET / POST",
                path: "/v1/settings/network",
                what: "Serve on local network",
                notes: &[
                    "<code>{\"lan_access\": true, \"remote_manage\": false}</code>",
                    "lan_access applies on restart; remote_manage applies immediately.",
                ],
            },
            Endpoint {
                method: "GET / POST",
                path: "/v1/settings/startup",
                what: "Load the last model when flyx starts",
                notes: &[
                    "<code>{\"load_last\": true}</code>",
                    "Started without a model, flyx loads the one it served last.",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/v1/hub/config",
                what: "Hub mirror setting",
                notes: &[
                    "Active Hugging Face endpoint (<code>endpoint</code>), default endpoint, <code>source</code> (<code>setting</code>, <code>HF_ENDPOINT</code>, or <code>default</code>), and <code>offline</code> flag.",
                ],
            },
            Endpoint {
                method: "POST",
                path: "/v1/hub/config",
                what: "Set the Hub mirror",
                notes: &[
                    "Sets or resets the Hugging Face endpoint (<code>{\"endpoint\": \"https://hf-mirror.com\"}</code>, or <code>\"\"</code> to reset) and persists it in <code>serve.json</code>.",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/v1/hub/search?q=TEXT",
                what: "Repositories on Hugging Face",
                notes: &[
                    "GGUF repositories matching <code>q</code> (an exact <code>org/name</code> looked up too), then the matching drafters whose files are safetensors: two lists, each in the order of <code>sort</code> (<code>trending</code>, <code>downloads</code>, <code>likes</code>, <code>updated</code>, <code>created</code>) and up to <code>limit</code> long, so a page can hold twice <code>limit</code>; <code>cursor</code> (a page's <code>next_cursor</code>) resumes both; without <code>q</code>, supported architectures (optionally narrowed by <code>arch</code>).",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/v1/hub/files?repo=ORG/NAME",
                what: "A repository's models",
                notes: &[
                    "Its GGUFs by quantization with their sizes and whether cached, its companion files (<code>companions</code>: drafters and <code>mmproj</code> projectors), the drafters verified with FLYX for it; what Hugging Face says of it, and whether this build runs its architecture.",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/v1/hub/drafter?name=NAME",
                what: "A drafter's kind",
                notes: &[
                    "The drafter a path or a Hugging Face name holds, as its own fields say (<code>mtp</code>, <code>dflash2</code>, <code>dflash</code>, <code>dspark</code>, <code>dspine</code>, <code>eagle4</code>; <code>null</code> when they say none); nothing is fetched to the cache. 400 for a <code>name</code> that is neither, 404 for a Hub name Hugging Face does not have.",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/v1/hub/loras?base=ORG/NAME",
                what: "LoRA adapters for a model",
                notes: &[
                    "The LoRA adapters Hugging Face lists as made for <code>base</code>, most downloaded first, each with whether it is cached; with <code>model</code> instead (a Hub name or a file of the cache), the base its model card names. <code>\"base\": null</code> when it is not known; 502 when the Hub cannot be asked.",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/v1/hub/lora?repo=ORG/NAME",
                what: "A repository's LoRA adapters",
                notes: &[
                    "Its adapters, one a folder with an <code>adapter_config.json</code> (at most 32): rank, scale, the linears and layers they adapt, and the name <code>\"lora\"</code> takes. <code>why</code> is <code>null</code> for one that loads, else the reason a load would give; only each config and safetensors header is read, into memory.",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/v1/hub/cached",
                what: "Models on this machine",
                notes: &[
                    "Every snapshot in the Hugging Face cache, and the folders of <code>--models-dir</code> / <code>FLYX_MODELS_DIR</code>: models, <code>mmproj</code> projectors, LoRA adapters (<code>\"kind\": \"lora\"</code>) and local drafters, each by the name that loads it, with its quantization, size, revision and whether it carries an MTP layer.",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/v1/hub/dir?path=PATH",
                what: "A folder's model files",
                notes: &[
                    "A folder of the server's machine: its subfolders, and the <code>.gguf</code> and <code>.flyx</code> model files in it and two folders down, each by the name that loads it. Without <code>path</code>: where to start from.",
                ],
            },
            Endpoint {
                method: "POST",
                path: "/v1/hub/dir",
                what: "Choose a folder with the system's dialog",
                notes: &[
                    "Opens the desktop's folder dialog on the server's machine and answers with the folder chosen, as the GET does; <code>{\"path\": null}</code> when cancelled. From that machine's browser only (403); 501 where no dialog can be shown.",
                ],
            },
            Endpoint {
                method: "DELETE",
                path: "/v1/hub/cached?name=NAME",
                what: "Delete a downloaded model",
                notes: &[
                    "From the Hugging Face cache only (never a <code>--models-dir</code> file); 409 for the model being served or while one loads.",
                ],
            },
            Endpoint {
                method: "POST",
                path: "/v1/unload",
                what: "Unload the model",
                notes: &[
                    "Its requests end and its memory is freed; requests get 503 until a model is loaded. The settings file still remembers it.",
                ],
            },
            Endpoint {
                method: "POST",
                path: "/v1/shutdown",
                what: "Stop the server",
                notes: &["As Ctrl-C does. From this machine only."],
            },
        ],
    },
    Group {
        title: "Monitoring",
        endpoints: &[
            Endpoint {
                method: "GET",
                path: "/v1/telemetry",
                what: "Live state and history",
                notes: &[
                    "<code>?recent=N</code> finished requests (default 20). Fields under <a href=\"#d-telemetry\">Telemetry</a>.",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/v1/requests",
                what: "Recent prompts and answers",
                notes: &[
                    "The last 50 finished requests, newest first (<code>?limit=N</code>): the request body as sent, the thinking, the answer, tool calls, usage and time to first token.",
                    "Kept in the server's memory only; readable from this machine, with the API key, or over direct LAN when <code>--no-auth</code> or <code>remote_manage</code> is enabled. <code>--no-request-log</code> keeps none (<code>\"enabled\": false</code>).",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/v1/logs",
                what: "The server's log lines",
                notes: &[
                    "What the server process wrote to standard error, numbered: <code>?after=SEQ</code> gives the lines after one already seen, oldest first (<code>?limit=N</code>, default 500). Answers <code>lines</code> (<code>seq</code>, <code>t</code>, <code>text</code>), <code>next</code> and <code>missed</code>.",
                    "The last 2,000 lines, in memory only; readable from this machine, with the API key, or over direct LAN when <code>--no-auth</code> or <code>remote_manage</code> is enabled. <code>--no-system-log</code> keeps none.",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/health",
                what: "Status, model, queue length",
                notes: &[
                    "<code>{\"status\": \"ok\", \"model\": ..., \"queued\": 0, \"loaded\": true}</code>",
                ],
            },
            Endpoint {
                method: "GET",
                path: "/",
                what: "The endpoints, as JSON",
                notes: &[],
            },
        ],
    },
];

/// `POST /v1/load`'s body, a field a row.
const LOAD_FIELDS: Rows = &[
    ("model", "required: a path or <code>org/name:QUANT</code>"),
    ("drafters", "more drafters, paths or Hub names (as <code>--drafter-file</code>)"),
    ("ctx", "context per session, or <code>\"max\"</code>; left out (auto): the model's own, or the longest the GPU and host memory hold"),
    ("drafter, speculative", "<code>mtp</code> | <code>dflash2</code> | <code>dflash</code> | <code>dspark</code> | <code>dspine</code> | <code>eagle4</code> | <code>all</code> | <code>none</code>; <code>false</code> for plain decoding"),
    ("kv, kv_ram, kv_gpu", "as <code>--kv</code>, <code>--kv-ram</code> (GB or <code>\"auto\"</code>), <code>--kv-gpu</code> (positions, or <code>\"auto\"</code>: as many as fit, whatever the server's flag; left out or <code>null</code>: the server's own)"),
    ("vram_reserve, ram_reserve", "as <code>--vram-reserve</code>, <code>--ram-reserve</code> (GB to leave free, <code>0</code> for minimum/all, or <code>\"auto\"</code>)"),
    ("workload, first_output_weight", "as <code>--workload</code>, <code>--first-output-weight</code> (a number, or <code>\"auto\"</code>: the workload's own, whatever the server's flag); left out or <code>null</code>: the server's own"),
    ("name", "the model id the API reports"),
    ("lora", "a LoRA adapter beside the model, as <code>--lora</code>: a PEFT folder or a Hub name (<code>org/name</code>, <code>org/name:FOLDER</code>); <code>null</code> for none"),
];

/// Fields worth knowing, with the API that takes each.
const FIELDS: &[(&str, &str, &str)] = &[
    ("reasoning_effort, enable_thinking, chat_template_kwargs", "chat", "thinking effort (<code>none</code>..<code>xhigh</code>) or toggle for this request"),
    ("reasoning.effort", "responses", "thinking effort (<code>none</code> disables thinking)"),
    ("thinking.type, output_config.effort", "messages", "<code>enabled</code> / <code>adaptive</code> / <code>disabled</code>; effort <code>low</code>..<code>max</code>"),
    ("tool_choice", "all", "calls are held to the tools' JSON schemas whenever tools are offered"),
    ("response_format, text.format, output_config.format", "all", "a JSON object, or JSON that matches a schema; with a tool call required (<code>tool_choice</code> <code>required</code>, <code>any</code>, <code>tool</code> or a named function), a 400"),
    ("accept_min_p, accept_typical", "chat", "FLYX's own, 0 to 1: relaxed acceptance of drafts. Lossy, off by default."),
    ("workload, first_output_weight", "all", "who reads this reply, and what the wait for its first output weighs, as <code>--workload</code> and <code>--first-output-weight</code> say it for the load"),
    ("seed", "all", "one seed, the same tokens, with a drafter or without"),
];

const FLAGS: &[(&str, Rows)] = &[
    ("Server", &[
        ("--host H, --port P", "where it listens, default <code>127.0.0.1:8080</code>"),
        ("--name NAME", "the model id the API reports (default: the file's name)"),
        ("--api-key KEY", "require <code>Authorization: Bearer KEY</code> or <code>x-api-key</code>"),
        ("--no-auth", "allow LAN dashboard and management without an API key (trusted networks only; ignores <code>FLYX_API_KEY</code>)"),
        ("--cors ORIGIN", "let the pages of ORIGIN (<code>https://host[:port]</code>, an extension's origin, <code>null</code>) call the inference API from a browser; repeatable; <code>'*'</code>: any page; <code>none</code>: not even this machine's own pages, which may by default. The model panel, the request log and the logs are never another origin's"),
        ("--threads N", "HTTP worker threads (64): one per request in flight, queued or running"),
        ("--models-dir DIR", "also list the <code>.gguf</code> / <code>.flyx</code> files under DIR on the Model page (repeatable; also <code>FLYX_MODELS_DIR</code>)"),
        ("--no-request-log", "keep no prompts or answers for the Requests page (kept by default: the last 50, in memory)"),
        ("--no-system-log", "keep no log lines for the Logs page (kept by default: the last 2,000, in memory)"),
        ("--no-monitor", "no dashboard on the terminal, the log lines as they come"),
        ("--ui auto|native|none", "the console opened once flyx serves: this one where there is a desktop (auto), or none"),
        ("-v", "log every request"),
    ]),
    ("Sessions and memory", &[
        ("--sessions N", "Maximum GPU sessions that fit. The default allows up to 8 while keeping AUTO's resident exact KV prefix on GPU before its Strata switch."),
        ("--host-cache GB", "RAM budget for saved checkpoints, including system prompts shared across sessions (default 8 GB, limited by memory left after live KV). Set to 0 to disable this RAM cache."),
        ("--kv-disk DIR[:GB]", "Enable incremental checkpoints and spill older RAM checkpoints to this directory. Omitting GB uses up to 64 GB, capped at half the available space."),
        ("--queue N, --queue-timeout S", "requests allowed to wait (16); the longest wait (600 s)"),
        ("--idle-unload S", "free the sessions after S idle seconds (0: never)"),
        ("--keep-alive S", "unload the model after S idle seconds, load it again on demand (0: never)"),
        ("--no-batch", "requests running at once take turns instead of sharing rounds"),
    ]),
    ("Sampling defaults", &[
        ("--temperature T, --top-p P, --top-k K", "for requests that do not set them"),
        ("--presence-penalty P, --frequency-penalty F", "-2 to 2"),
        ("--no-think", "no thinking unless a request asks for it"),
        ("--chat-template-kwargs JSON", "default variables for the chat template (a JSON object such as <code>enable_thinking</code> or <code>reasoning_effort</code>); a request's own come first"),
        ("--keep-billing-header", "keep Claude Code's billing line in the system prompt"),
    ]),
    ("Engine", &[
        ("--ctx N|max", "context per session (default: <code>max</code> — the model's own, or the longest the GPU and host memory hold)"),
        ("--auto default|aggressive", "the precision flyx may give for speed or context where no setting below is named: only what was verified on this model at this context, or any small measured loss"),
        ("--workload auto|chat|agent|batch", "who reads the replies: <code>chat</code>, a person reading the stream (the wait for the first output weighs 10 beside the whole reply's time); <code>agent</code>, a program that takes the whole reply; <code>batch</code>, work run for its throughput (the wait in the queue not counted); <code>auto</code> (default), a streamed reply as <code>chat</code>, one returned whole as <code>agent</code>"),
        ("--first-output-weight X", "what the wait for the first output weighs beside the whole reply's time, 0 to 1e6 (default: the workload's own)"),
        ("--kv fp8|nvfp4|16", "the K/V cache: fp8 holds twice the context of 16, llama.cpp's binary16; nvfp4 is 4-bit K/V (about 0.58x fp8, CUDA standard attention only); --auto's choice where it is not named"),
        ("--kv-ram GB|auto", "host memory for the K/V past the GPU's part (auto; 0: the context shrinks to fit the GPU)"),
        ("--kv-gpu N", "at most N tokens' K/V on the GPU, the rest in host memory"),
        ("--vram-reserve GB|auto", "GPU memory kept free outside FLYX (auto; 0: minimum allowed by the backend/OS)"),
        ("--ram-reserve GB|auto", "host RAM kept free outside KV (auto; 0: use all available RAM)"),
        ("--kv-method M", "<code>auto</code> = <code>auto:2</code> (default), <code>exact</code>, <code>strata</code> = <code>strata:2</code>. <code>auto:3</code> uses a 3-bit scan after the switch."),
        ("--drafter D", "<code>mtp</code> | <code>dflash2</code> | <code>dflash</code> | <code>dspark</code> | <code>dspine</code> | <code>eagle4</code> | <code>all</code> | <code>none</code>"),
        ("--drafter-file F", "a drafter in a file or Hub repository of its own (repeatable): an MTP GGUF, Gemma 4's assistant, DFlash2, DFlash, DSpark, DSpine or EAGLE-4"),
        ("--no-spec, --no-lookup", "plain decoding; no drafts from the text where it repeats"),
        ("--width N", "fix the model drafter's width at N, up to its maximum (default: chosen per round). Prompt lookup can still verify 15 drafts from earlier text. Use <code>--no-lookup</code> to disable it."),
        ("--draft-trees, --no-draft-trees", "drafters also propose trees"),
        ("--prefill-chunk N", "prompt rows per prefill pass (automatic when omitted, adjusted for backend alignment)"),
        ("--backend cuda|cpu_ref", "the GPU, or the float64 reference; <code>CUDA_VISIBLE_DEVICES</code> picks the GPU"),
        ("--backend-opt K=V", "a backend option, repeatable (also <code>FLYX_BACKEND_OPTIONS</code>)"),
        ("--activations PREFILL[/DECODE]", "the inputs of prefill passes, then of decoding rounds (the same where /DECODE is left out): q8 (GGML blocks, their default: llama.cpp's); bf16, mxfp8, mxfp8/q8 (gpt-oss's MXFP4 experts: as vLLM, as SGLang (sm_120), or SGLang's prefill with llama.cpp's decoding); nvfp4/bf16 or nvfp4 (NVFP4 weights' NVFP4 prefill whatever the file says); exact (every format's own rounding)"),
        ("--chat-template F", "a Jinja template file instead of the model's"),
    ]),
];

const TELEMETRY: Rows = &[
    ("server", "name, version, pid, started_at, uptime_s, api_key_required, agent_launch, enable_thinking, cors"),
    ("model", "id, loaded, device, backend, drafter, max_width, context, chat_format, max_sessions, memory, load_s"),
    ("state", "phase, running, queued. The oldest running request supplies label, session, prompt_tokens, prefilled, reused_tokens, generated, tokens_per_round, rounds, drafted, accepted, decode_tok_s, prefill_tok_s and elapsed_s. Chat completions also supply id."),
    ("rates", "decode_tok_s, tokens_per_round and acceptance (0..1) over the recent window across running requests, plus output_per_second, prefill_per_second (prompt tokens computed), rounds_per_second, drafted_per_second and accepted_per_second over the last 60 seconds"),
    ("device", "util, mem_used, mem_total, power_w, power_limit_w, temp_c, fan, sm_clock_mhz, pcie_gen, pcie_width, clock_limits, process_host (the process's page-locked host memory, where the system counts it)"),
    ("memory", "ledger_used, ledger_budget, device_reserve (the GPU memory the planner keeps free, in bytes; null without a device reading), runtime (FLYX's CUDA runtime beside the ledger, where the system counts it), host_mapped (the K/V's host memory the resident figure misses), sessions (id, tokens)"),
    ("recent", "finished requests: label, status, prompt, reused and output tokens, queue_ms, ttft_ms (arrival to first output event, null without output), prefill_ms, decode_ms, decode_tok_s, tokens_per_round, drafted, accepted_drafts, tool_calls"),
    ("totals", "requests, errors, cancelled, prompt, reused and output tokens, tool_calls, grammar_fixes"),
    ("load", "as <code>GET /v1/load</code>"),
    ("server, process, system", "pid, uptime; cpu_s, rss, ram (all the host memory FLYX holds); ram_total, ram_available, cpus, cpu_s (the machine's busy seconds, all processors added up)"),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every sentence of the reference, with what it stands beside.
    fn sentences() -> Vec<&'static str> {
        let rows = |rows: Rows| rows.iter().map(|(_, what)| *what);
        let mut all: Vec<_> = rows(LOAD_FIELDS).chain(rows(TELEMETRY)).collect();
        all.extend(FIELDS.iter().map(|(_, _, effect)| *effect));
        for (title, flags) in FLAGS {
            all.push(title);
            all.extend(rows(flags));
        }
        for group in ENDPOINTS {
            all.push(group.title);
            for endpoint in group.endpoints {
                all.push(endpoint.what);
                all.extend(endpoint.notes);
            }
        }
        all
    }

    /// Whether there are words to translate beside the code and the field names.
    fn has_prose(sentence: &str) -> bool {
        let plain: String = sentence
            .split("<code>")
            .map(|part| part.split_once("</code>").map_or(part, |(_, after)| after))
            .collect();
        let words: Vec<_> = plain.split(' ').collect();
        words.windows(2).any(|pair| {
            pair.iter().all(|w| !w.is_empty() && w.chars().all(|c| c.is_ascii_alphabetic()))
        })
    }

    #[test]
    fn every_sentence_is_translated() {
        assert!(has_prose("as many as fit") && !has_prose("<code>a b</code>, id, loaded"));
        for &lang in Lang::ALL.iter().filter(|&&lang| lang != Lang::En) {
            let left: Vec<_> = sentences()
                .into_iter()
                .filter(|s| has_prose(s) && sentence(lang, s) == *s)
                .collect();
            assert!(left.is_empty(), "{lang:?}: {left:#?}");
        }
    }
}
