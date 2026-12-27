// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Setup of the coding agents (Claude Code, Codex CLI, DeepSeek Harness, OpenCode, Pi, any other):
//! the server starts the ones it can in a project folder; for all of them there are the settings and
//! commands to copy. Keyed ones refer to `FLYX_KEY`, never to the key.

use crate::api::types::{AgentLaunchRequest, ClaudePermissionMode};
use crate::api::worker::WorkerCommand;
use crate::components::kit::{self, Fact};
use crate::components::markdown_view::open_external_url;
use crate::components::marks::{Mark, mark_icon};
use crate::components::rich_html::rich_html;
use crate::format::{json_quote, ps_quote, sh_quote};
use crate::i18n::{Lang, t, t_err};
use crate::state::{AgentKind, AppState, OtherClient, ShellKind};
use crate::theme::FlyxPalette;
use cpui::{Align, IconName, IconSource, Ui};

const LAUNCH_DIALOG_KEY: &str = "flyx-agent-launch-dir";

/// What a client is set up with: the server's address and the model it serves.
#[derive(Debug, Clone, PartialEq)]
pub struct Served {
    pub origin: String,
    pub model: Option<String>,
    pub context: u32,
    /// Whether the server wants an API key.
    pub keyed: bool,
    /// Whether a model of a known context answers.
    pub ready: bool,
}

impl Served {
    pub fn of(state: &AppState) -> Self {
        let tm = state.telemetry.as_ref();
        let model = tm.and_then(|t| t.model.id.clone()).filter(|id| !id.is_empty());
        let context = tm.and_then(|t| t.model.context).unwrap_or(0);
        Self {
            origin: state.server_url.trim_end_matches('/').to_owned(),
            keyed: state.auth_required
                || tm.map_or(state.api_key.is_some(), |t| t.server.api_key_required),
            ready: tm.is_some_and(|t| t.model.loaded)
                && model.is_some()
                && context > 0
                && state.notice.is_none(),
            model,
            context,
        }
    }

    pub fn openai_base(&self) -> String {
        format!("{}/v1", self.origin)
    }

    pub fn model(&self) -> &str {
        self.model.as_deref().unwrap_or("MODEL")
    }

    /// The most Claude Code asks for in a reply: half the context, at most 128,000, the cap it keeps for
    /// a model it does not know. `apps/flyx-server/agent_launch.cpp` sets the same.
    fn claude_output(&self) -> u32 {
        (self.context / 2).clamp(1, 128_000)
    }

    /// The other clients reserve room for a reply; a small context still needs room for the input.
    fn output_limit(&self) -> u32 {
        (self.context / 2).clamp(1, 4096)
    }
}

/// The panel that connects a coding agent, and the dialog that asks where to start it.
pub fn render_agent_setup(ui: &mut Ui<'_>, state: &mut AppState, served: &Served) {
    let lang = state.lang;
    let agent = state.integration.selected_agent;
    kit::panel(ui).p(24).gap(20).children(|ui| {
        kit::panel_head(ui, &t(lang, "Coding agents"), |ui| {
            // The link's text, not its hover fill, ends at the panel's edge; the row keeps its height
            // for the agents without one.
            ui.row().h(28).mr(-10).children(|ui| {
                if let Some(url) = docs_url(agent) {
                    doc_link(ui, lang, &t(lang, "Client documentation"), url);
                }
            });
        });
        ui.flow().w_fill().gap(8).children(|ui| {
            for &kind in AgentKind::ALL {
                let label = match kind {
                    AgentKind::Other => t(lang, kind.label()),
                    _ => kind.label().into(),
                };
                let icon = agent_icon(ui, kind);
                if kit::choice(ui, kind == agent, &label, Some(icon)) {
                    state.integration.selected_agent = kind;
                }
            }
        });
        if !served.ready {
            render_not_ready(ui, lang);
            return;
        }
        if agent == AgentKind::Claude {
            render_permission_mode(ui, state);
        }
        ui.key(agent.id(), |ui| {
            if !launchable(state, agent) || render_launch(ui, state, served) {
                render_steps(ui, state, served);
            }
        });
    });
    render_launch_dialog(ui, state);
}

fn docs_url(agent: AgentKind) -> Option<&'static str> {
    Some(match agent {
        AgentKind::Claude => "https://code.claude.com/docs/en/llm-gateway-connect",
        AgentKind::Codex => "https://developers.openai.com/codex/config-reference/",
        AgentKind::DeepSeek => "https://github.com/deepseek-ai/deepseek-harness",
        AgentKind::OpenCode => {
            "https://github.com/anomalyco/opencode/blob/v1.19.6/packages/web/src/content/docs/providers.mdx#custom-provider"
        }
        AgentKind::Pi => "https://docs.pi.dev/latest/models-configuration",
        AgentKind::Other => return None,
    })
}

fn doc_link(ui: &mut Ui<'_>, lang: Lang, label: &str, url: &str) {
    let link = ui.button(label).ghost().small().icon_end(IconName::ExternalLink);
    if link.clicked() && open_external_url(url).is_err() {
        ui.copy_text(url);
        ui.toast(t(lang, "Copied"));
    }
}

fn agent_icon(ui: &Ui<'_>, agent: AgentKind) -> IconSource {
    let mark = match agent {
        AgentKind::Claude => Mark::Claude,
        AgentKind::Codex => Mark::Codex,
        AgentKind::DeepSeek => Mark::DeepSeek,
        AgentKind::OpenCode => Mark::OpenCode,
        AgentKind::Pi => Mark::Pi,
        AgentKind::Other => return IconName::More.into(),
    };
    let color = mark.color(FlyxPalette::from_ui(ui).text);
    (&mark_icon(ui, mark, color)).into()
}

/// The server starts agents in a window on its own machine: this one, or it is no use here.
fn launchable(state: &AppState, agent: AgentKind) -> bool {
    agent.launch_agent().is_some()
        && state.is_loopback_server()
        && state
            .telemetry
            .as_ref()
            .is_some_and(|t| t.server.agent_launch.iter().any(|a| a == agent.id()))
}

fn render_not_ready(ui: &mut Ui<'_>, lang: Lang) {
    // The notice above the page has the action.
    ui.text(t(lang, "Load a model and connect the dashboard to see its launch command."))
        .muted()
        .text_align(Align::Center)
        .my(20)
        .w_fill();
}

/// Returns whether to show how to set the agent up by hand.
fn render_launch(ui: &mut Ui<'_>, state: &mut AppState, served: &Served) -> bool {
    let lang = state.lang;
    let mut by_hand = false;
    ui.row().w_fill().flex_wrap().gap(8).items_center().children(|ui| {
        if ui
            .button(t(lang, "Open in PowerShell"))
            .primary()
            .icon(IconName::Terminal)
            .clicked()
        {
            state.integration.launch_error = None;
            state.integration.launch_dialog_open = true;
        }
        // The others take a file before their command.
        if state.integration.selected_agent == AgentKind::Claude
            && ui.button(t(lang, "Copy command")).outline().icon(IconName::Copy).clicked()
        {
            let page = &state.integration;
            ui.copy_text(claude_command(served, page.shell, page.claude_permission));
            ui.toast(t(lang, "Copied"));
        }
        by_hand = fold(ui, &t(lang, "Or set it up yourself"));
    });
    by_hand
}

/// A quiet button that says whether what is under it shows.
fn fold(ui: &mut Ui<'_>, title: &str) -> bool {
    let mut open = ui.local("open", || false);
    let icon = if open { IconName::ChevronDown } else { IconName::ChevronRight };
    if ui.button(title).ghost().icon_end(icon).clicked() {
        open = !open;
        ui.local_mut("open", || false, |v| *v = open);
    }
    open
}

fn render_permission_mode(ui: &mut Ui<'_>, state: &mut AppState) {
    use ClaudePermissionMode as Mode;
    let lang = state.lang;
    let options = [
        (Some(Mode::BypassPermissions), t(lang, "Skip permission prompts")),
        (Some(Mode::AcceptEdits), t(lang, "Accept project edits and ask about other commands")),
        (Some(Mode::Default), t(lang, "Ask for permission")),
        (Some(Mode::Auto), t(lang, "Review commands with a model")),
        (None, t(lang, "Use Claude Code settings")),
    ];
    let help = match state.integration.claude_permission {
        Some(Mode::Auto) => t(
            lang,
            "Model review can cause a single-slot server to process the conversation again after a command.",
        ),
        _ => "".into(),
    };
    ui.column().w_fill().max_w(420).children(|ui| {
        kit::field(ui, &t(lang, "Permission mode"), &help, |ui| {
            ui.select(&mut state.integration.claude_permission, &options).w_fill();
        });
    });
}

fn render_shell(ui: &mut Ui<'_>, state: &mut AppState) {
    kit::field(ui, &t(state.lang, "Shell"), "", |ui| {
        kit::on_well(ui, |ui| {
            ui.segmented(&mut state.integration.shell).children(|g| {
                for shell in [ShellKind::PowerShell, ShellKind::Bash] {
                    g.item(shell, shell.label());
                }
            });
        });
    });
}

/// What to do, then the text to do it with.
fn step(ui: &mut Ui<'_>, lang: Lang, what: &str, code: &str) {
    ui.key(code.len(), |ui| {
        ui.column().w_fill().gap(8).children(|ui| {
            let text = FlyxPalette::from_ui(ui).text;
            rich_html(ui, what, 13.5, text);
            kit::code(ui, lang, code);
        });
    });
}

fn note(ui: &mut Ui<'_>, html: &str) {
    let faint = FlyxPalette::from_ui(ui).faint;
    rich_html(ui, html, 12.0, faint);
}

fn render_steps(ui: &mut Ui<'_>, state: &mut AppState, served: &Served) {
    let lang = state.lang;
    let agent = state.integration.selected_agent;
    let start = t(lang, "Start the agent in your project.");
    // A file, by what to do with it and where it goes when a variable moves it.
    let file = |what: &str, path: &str, moved: &str| {
        let moved = if moved.is_empty() { "".into() } else { t(lang, moved) };
        format!("{} <code>{path}</code> {moved}", t(lang, what))
    };
    if agent == AgentKind::Claude || (agent == AgentKind::DeepSeek && !served.keyed) {
        render_shell(ui, state);
    }
    let shell = state.integration.shell;
    if served.keyed && !matches!(agent, AgentKind::Claude | AgentKind::Other) {
        ui.text(t(
            lang,
            "Set the FLYX_KEY environment variable to the server API key before launching.",
        ))
        .w_fill();
    }
    match agent {
        AgentKind::Claude => {
            let mut what = t(
                lang,
                "Run this in your project directory. It uses the model and context shown by FLYX for this Claude Code session.",
            )
            .into_owned();
            if served.keyed {
                what += " ";
                what += &t(
                    lang,
                    match shell {
                        ShellKind::PowerShell => "Set $env:FLYX_KEY to the server API key first.",
                        ShellKind::Bash => {
                            "Export FLYX_KEY with the server API key first. This command uses jq."
                        }
                    },
                );
            }
            step(ui, lang, &what, &claude_command(served, shell, state.integration.claude_permission));
            ui.column().w_fill().gap(6).children(|ui| {
                note(ui, &t(
                    lang,
                    "Seeing 401 Invalid bearer token? Type /exit in Claude Code, then run the command above. For this launch, --settings overrides the Anthropic URL and token saved in Claude Code.",
                ));
                note(ui, &format!(
                    "<code>CLAUDE_CODE_MAX_OUTPUT_TOKENS</code> {}",
                    t(lang, "caps each reply: half the context, at most 128,000. Lower it if long replies tie up the server."),
                ));
            });
        }
        AgentKind::Codex => {
            let what = file(
                "Save this profile as",
                "~/.codex/flyx.config.toml",
                "If CODEX_HOME is set, save flyx.config.toml in that directory.",
            );
            step(ui, lang, &what, &codex_profile(served));
            step(ui, lang, &start, "codex --profile flyx");
            ui.key("mxc", |ui| {
                let title = t(lang, "Windows shell access");
                let mut open = false;
                ui.row().mx(-14).children(|ui| open = fold(ui, &title));
                if !open {
                    return;
                }
                let what = t(
                    lang,
                    "If the read-only shell reports access denied, compatible Windows 11 devices can use MXC for this session.",
                );
                step(ui, lang, &what, "codex --profile flyx -c windows.sandbox=mxc");
                ui.row().mx(-10).children(|ui| {
                    let label = format!("OpenAI · {title}");
                    doc_link(ui, lang, &label, "https://developers.openai.com/codex/windows");
                });
            });
        }
        AgentKind::DeepSeek => {
            let what = file(
                "Merge these plugin settings into your DeepSeek Harness headless profile.",
                "~/.dsh/profiles/headless/cordis.patch.yml",
                "If DSH_HOME is set, look under that directory for profiles/headless/.",
            );
            step(ui, lang, &what, &deepseek_profile(served));
            let run = t(lang, "Run a task in your project. Replace the example prompt with your own.");
            step(ui, lang, &run, deepseek_run(served.keyed, shell));
        }
        AgentKind::OpenCode => {
            let what = file(
                "For OpenCode 1.x, merge these settings into the project configuration file.",
                "opencode.json",
                "",
            );
            step(ui, lang, &what, &opencode_config(served));
            step(ui, lang, &start, "opencode");
        }
        AgentKind::Pi => {
            let what = file(
                "Add the flyx provider to your Pi model configuration.",
                "~/.pi/agent/models.json",
                "If PI_CODING_AGENT_DIR is set, use models.json in that directory.",
            );
            step(ui, lang, &what, &pi_config(served));
            step(ui, lang, &start, "pi --provider flyx --model flyx-local");
        }
        AgentKind::Other => render_other(ui, state, served),
    }
    if matches!(agent, AgentKind::OpenCode | AgentKind::Pi | AgentKind::DeepSeek) {
        note(ui, &t(lang, "Adjust the output limit in the example to allow longer replies."));
    }
}

fn render_other(ui: &mut Ui<'_>, state: &mut AppState, served: &Served) {
    let lang = state.lang;
    kit::on_well(ui, |ui| {
        ui.segmented(&mut state.integration.other_client).children(|g| {
            g.item(OtherClient::Any, t(lang, "Any agent"));
            g.item(OtherClient::Cursor, "Cursor");
            g.item(OtherClient::Cline, "Cline");
            g.item(OtherClient::Continue, "Continue");
        });
    });
    match state.integration.other_client {
        OtherClient::Any => {
            ui.column().w_fill().gap(8).children(|ui| {
                ui.text(t(
                    lang,
                    "Using another coding agent? Copy this to it: it says what the agent needs to set itself up for this server.",
                ))
                .w_fill();
                kit::snippet(ui, lang, &other_prompt(served));
            });
            note(ui, &t(
                lang,
                "The text is in English, which the agents read whatever language you work in. It names the model and the context being served now.",
            ));
        }
        OtherClient::Continue => {
            let what = format!(
                "{} <code>~/.continue/config.yaml</code>",
                t(lang, "Add the model to your Continue configuration.")
            );
            step(ui, lang, &what, &continue_config(served));
        }
        client => {
            let cursor = client == OtherClient::Cursor;
            ui.text(t(
                lang,
                if cursor {
                    "In Cursor's settings, under Models, override the OpenAI base URL and add the model."
                } else {
                    "In Cline's settings, choose the API provider OpenAI Compatible."
                },
            ))
            .w_fill();
            let base = served.openai_base();
            let key = t(lang, "the server API key");
            let mut facts = vec![
                ("Base URL", Fact::Copy(&base)),
                ("API Key", if served.keyed { Fact::Text(&key) } else { Fact::Copy("flyx") }),
                ("Model ID", Fact::Copy(served.model())),
            ];
            let (context, output) = (served.context.to_string(), served.output_limit().to_string());
            if !cursor {
                facts.push(("Context Window Size", Fact::Copy(&context)));
                facts.push(("Max Output Tokens", Fact::Copy(&output)));
            }
            kit::facts(ui, lang, &facts);
            if cursor {
                note(ui, &t(
                    lang,
                    "Cursor calls the model from its own servers: it needs an HTTPS address they can reach, not one of this machine or network.",
                ));
            }
        }
    }
}

fn render_launch_dialog(ui: &mut Ui<'_>, state: &mut AppState) {
    let want_open = state.integration.launch_dialog_open;
    match (want_open, ui.is_dialog_open(LAUNCH_DIALOG_KEY)) {
        (true, false) => ui.open_dialog(LAUNCH_DIALOG_KEY),
        (false, true) => ui.close_dialog(LAUNCH_DIALOG_KEY),
        _ => {}
    }
    if !want_open {
        return;
    }

    let lang = state.lang;
    let agent = state.integration.selected_agent;
    let bad = FlyxPalette::from_ui(ui).bad;
    let mut pick_folder = false;
    let mut launch_now = false;
    let mut cancel = false;

    ui.dialog(LAUNCH_DIALOG_KEY)
        .title(t(lang, "Choose a project folder"))
        .children(|ui| {
            ui.column().w_fill().gap(16).children(|ui| {
                ui.text(t(lang, "The agent starts there in a new PowerShell window.")).muted().w_fill();
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    ui.text_input(&mut state.integration.launch_dir)
                        .placeholder(r"C:\path\to\project")
                        .w_fill();
                    pick_folder = ui
                        .button(t(lang, "Choose a folder…"))
                        .outline()
                        .icon(IconName::FolderOpen)
                        .loading(state.integration.picking_dir)
                        .clicked();
                });
                if let Some(ref err) = state.integration.launch_error {
                    ui.text(t_err(lang, err)).text_size(12.5).text_color(bad).w_fill();
                }
                ui.row().w_fill().justify_end().gap(8).children(|ui| {
                    cancel = ui.button(t(lang, "Cancel")).outline().clicked();
                    let dir_ready = !state.integration.launch_dir.trim().is_empty();
                    launch_now = ui
                        .button(t(lang, "Open in PowerShell"))
                        .primary()
                        .icon(IconName::Terminal)
                        .disabled(!dir_ready || state.integration.picking_dir)
                        .loading(state.integration.launching)
                        .clicked();
                });
            });
        });

    let dir = state.integration.launch_dir.trim().to_owned();
    if ui.dialog_dismissed(LAUNCH_DIALOG_KEY) {
        if !state.integration.picking_dir {
            state.integration.launch_dialog_open = false;
        }
    } else if cancel {
        state.integration.launch_dialog_open = false;
        ui.close_dialog(LAUNCH_DIALOG_KEY);
    } else if pick_folder {
        state.integration.picking_dir = true;
        state.integration.launch_error = None;
        state.send_cmd(WorkerCommand::PickHubDir {
            title: Some(t(lang, "Choose a project folder").into_owned()),
            start: (!dir.is_empty()).then_some(dir),
        });
    } else if launch_now
        && let Some(launch_agent) = agent.launch_agent()
    {
        state.integration.launching = true;
        state.integration.launch_error = None;
        let permission_mode = match agent {
            AgentKind::Claude => state.integration.claude_permission,
            _ => None,
        };
        state.send_cmd(WorkerCommand::LaunchAgent(AgentLaunchRequest {
            agent: launch_agent,
            dir: Some(dir),
            permission_mode,
        }));
    }
}

fn claude_command(
    served: &Served,
    shell: ShellKind,
    permission: Option<ClaudePermissionMode>,
) -> String {
    let Served { origin, context, keyed, .. } = served;
    let (model, output) = (served.model(), served.claude_output());
    let permission = match permission {
        None => "",
        Some(ClaudePermissionMode::Default) => " --permission-mode default",
        Some(ClaudePermissionMode::AcceptEdits) => " --permission-mode acceptEdits",
        Some(ClaudePermissionMode::Auto) => " --permission-mode auto",
        Some(ClaudePermissionMode::BypassPermissions) => " --permission-mode bypassPermissions",
    };
    if shell == ShellKind::PowerShell {
        // PowerShell 5.1 can strip literal quotes from native arguments: model and key travel in the file.
        let (check, token) = if *keyed {
            (
                "\n  if (!$env:FLYX_KEY) { throw 'Set $env:FLYX_KEY to the FLYX API key.' }",
                "$env:FLYX_KEY",
            )
        } else {
            ("", "'flyx'")
        };
        return format!(
            "& {{
  $ErrorActionPreference = 'Stop'{check}
  $modelName = {}
  $settings = @{{ model = $modelName; env = @{{
    ANTHROPIC_MODEL = $modelName
    ANTHROPIC_BASE_URL = {}
    ANTHROPIC_AUTH_TOKEN = {token}
    API_TIMEOUT_MS = '600000'
    CLAUDE_CODE_MAX_CONTEXT_TOKENS = '{context}'
    CLAUDE_CODE_MAX_OUTPUT_TOKENS = '{output}'
    CLAUDE_CODE_MODEL_CAPABILITIES = '-mid_conv_system'
    CLAUDE_CODE_GATEWAY_HINT_HEADERS = '1'
  }} }}
  $file = [IO.Path]::GetTempFileName()
  try {{
    [IO.File]::WriteAllText($file, ($settings | ConvertTo-Json))
    claude --settings $file{permission}
  }} finally {{ [IO.File]::Delete($file) }}
}}",
            ps_quote(model),
            ps_quote(origin),
        );
    }
    let token = if *keyed { "" } else { "\n    \"ANTHROPIC_AUTH_TOKEN\": \"flyx\"," };
    let settings = format!(
        r#"{{
  "model": {model},
  "env": {{
    "ANTHROPIC_MODEL": {model},
    "ANTHROPIC_BASE_URL": {origin},{token}
    "API_TIMEOUT_MS": "600000",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "{context}",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "{output}",
    "CLAUDE_CODE_MODEL_CAPABILITIES": "-mid_conv_system",
    "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1"
  }}
}}"#,
        model = json_quote(model),
        origin = json_quote(origin),
    );
    if !keyed {
        return format!("claude --settings {}{permission}", sh_quote(&settings));
    }
    // The key stays out of the clipboard and of the client's command line.
    format!(
        r#"(
  set -e
  : "${{FLYX_KEY:?Export FLYX_KEY with the FLYX API key}}"
  export FLYX_KEY
  file=$(mktemp)
  trap 'rm -f "$file"' EXIT
  jq '.env.ANTHROPIC_AUTH_TOKEN = env.FLYX_KEY' > "$file" <<'FLYX_JSON'
{settings}
FLYX_JSON
  claude --settings "$file"{permission}
)"#
    )
}

fn codex_profile(served: &Served) -> String {
    format!(
        r#"model_provider = "flyx"
model = {}
model_context_window = {}
web_search = "disabled"

[model_providers.flyx]
name = "flyx"
base_url = {}
wire_api = "responses"{}"#,
        json_quote(served.model()),
        served.context,
        json_quote(&served.openai_base()),
        if served.keyed { "\nenv_key = \"FLYX_KEY\"" } else { "" },
    )
}

fn deepseek_profile(served: &Served) -> String {
    format!(
        "- id: llm-pi-ai
  config:
    providers:
      flyx:
        api: openai-completions
        apiKeyEnv: {}
        baseURL: {}
        models:
          - id: {model}
            contextWindow: {}
            maxTokens: {}
- id: agent-default-model
  config:
    provider: flyx
    model: {model}",
        if served.keyed { "FLYX_KEY" } else { "FLYX_LOCAL_KEY" },
        json_quote(&served.openai_base()),
        served.context,
        served.output_limit(),
        model = json_quote(served.model()),
    )
}

fn deepseek_run(keyed: bool, shell: ShellKind) -> &'static str {
    match (keyed, shell) {
        (true, _) => "dsh headless \"Say hello.\"",
        (false, ShellKind::PowerShell) => {
            "$env:FLYX_LOCAL_KEY = 'flyx'\ndsh headless \"Say hello.\""
        }
        (false, ShellKind::Bash) => "FLYX_LOCAL_KEY=flyx dsh headless \"Say hello.\"",
    }
}

fn opencode_config(served: &Served) -> String {
    // OpenCode reads a provider's key from `env` after parsing its configuration.
    let (env, key) = if served.keyed {
        ("\n      \"env\": [\n        \"FLYX_KEY\"\n      ],", "")
    } else {
        ("", ",\n        \"apiKey\": \"flyx\"")
    };
    format!(
        r#"{{
  "model": {qualified},
  "small_model": {qualified},
  "provider": {{
    "flyx": {{
      "npm": "@ai-sdk/openai-compatible",
      "name": "flyx",{env}
      "options": {{
        "baseURL": {base}{key}
      }},
      "models": {{
        {model}: {{
          "name": {model},
          "limit": {{
            "context": {context},
            "output": {output}
          }}
        }}
      }}
    }}
  }}
}}"#,
        qualified = json_quote(&format!("flyx/{}", served.model())),
        base = json_quote(&served.openai_base()),
        model = json_quote(served.model()),
        context = served.context,
        output = served.output_limit(),
    )
}

fn pi_config(served: &Served) -> String {
    format!(
        r#"{{
  "providers": {{
    "flyx": {{
      "baseUrl": {},
      "api": "openai-completions",
      "apiKey": "{}",
      "authHeader": true,
      "models": [
        {{
          "id": {},
          "name": "flyx-local",
          "contextWindow": {},
          "maxTokens": {}
        }}
      ]
    }}
  }}
}}"#,
        json_quote(&served.openai_base()),
        if served.keyed { "$FLYX_KEY" } else { "flyx" },
        json_quote(served.model()),
        served.context,
        served.output_limit(),
    )
}

/// What any agent needs to know to make this server its model, as a text to paste to it. In English
/// whatever the console's language, as the agents read it.
fn other_prompt(served: &Served) -> String {
    let Served { origin, context, .. } = served;
    let key = if served.keyed {
        "- API key: required, as a Bearer token. It is in the FLYX_KEY environment variable: refer to that variable, never write the key itself into a file"
    } else {
        "- API key: none is needed; where a key cannot be left empty, any text will do (use \"flyx\")"
    };
    format!(
        "Set yourself up to use the model served by FLYX, a local server that speaks the OpenAI and the Anthropic APIs.

The server
- OpenAI-compatible base URL: {origin}/v1  (POST /chat/completions, POST /responses, GET /models)
- Anthropic-compatible base URL: {origin}  (POST /v1/messages)
- Model ID: {}
- Context window: {context} tokens, shared by the prompt and the reply; keep the maximum output at or under {} tokens
{key}
- Streaming (SSE) and tool calls are supported; there is no web search or other hosted tool

What to do
1. Look up, in your own documentation or configuration reference, how you take a custom or OpenAI-compatible provider. Do not guess the file or its fields.
2. Add a provider named \"flyx\" with the base URL and the model above, and use it for this project (not for all my projects, unless I say so).
3. Leave my other providers, keys and settings as they are. Show me the change to any configuration file before you write it.
4. Check it: GET {origin}/v1/models lists the model ID, and a one-line request to the model gets a reply.
5. Tell me how to switch to this model and back.",
        served.model(),
        served.output_limit(),
    )
}

fn continue_config(served: &Served) -> String {
    format!(
        "name: FLYX Local
version: 1.0.0
schema: v1
models:
  - name: {model}
    provider: openai
    apiBase: {}
    apiKey: {}
    model: {model}
    defaultCompletionOptions:
      contextLength: {}
      maxTokens: {}",
        json_quote(&served.openai_base()),
        if served.keyed { "${{ secrets.FLYX_KEY }}" } else { "flyx" },
        served.context,
        served.output_limit(),
        model = json_quote(served.model()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    const TRICKY: &str = "org/it's: \"v1\"\ninjected: true";

    fn served(model: &str, keyed: bool) -> Served {
        Served {
            origin: "http://127.0.0.1:8080".to_owned(),
            model: Some(model.to_owned()),
            context: 32768,
            keyed,
            ready: true,
        }
    }

    #[test]
    fn claude_powershell_command_is_whole() {
        let command = claude_command(
            &served("org/it's", false),
            ShellKind::PowerShell,
            Some(ClaudePermissionMode::BypassPermissions),
        );
        assert_eq!(
            command,
            "& {
  $ErrorActionPreference = 'Stop'
  $modelName = 'org/it''s'
  $settings = @{ model = $modelName; env = @{
    ANTHROPIC_MODEL = $modelName
    ANTHROPIC_BASE_URL = 'http://127.0.0.1:8080'
    ANTHROPIC_AUTH_TOKEN = 'flyx'
    API_TIMEOUT_MS = '600000'
    CLAUDE_CODE_MAX_CONTEXT_TOKENS = '32768'
    CLAUDE_CODE_MAX_OUTPUT_TOKENS = '16384'
    CLAUDE_CODE_MODEL_CAPABILITIES = '-mid_conv_system'
    CLAUDE_CODE_GATEWAY_HINT_HEADERS = '1'
  } }
  $file = [IO.Path]::GetTempFileName()
  try {
    [IO.File]::WriteAllText($file, ($settings | ConvertTo-Json))
    claude --settings $file --permission-mode bypassPermissions
  } finally { [IO.File]::Delete($file) }
}"
        );
        let keyed = claude_command(&served("m", true), ShellKind::PowerShell, None);
        assert!(keyed.contains("ANTHROPIC_AUTH_TOKEN = $env:FLYX_KEY\n"));
        assert!(keyed.contains("if (!$env:FLYX_KEY) { throw "));
        assert!(keyed.contains("claude --settings $file\n"));
    }

    #[test]
    fn claude_bash_command_carries_valid_settings() {
        let settings = |text: &str| -> Value { serde_json::from_str(text).unwrap() };

        let open = claude_command(&served(TRICKY, false), ShellKind::Bash, None);
        let quoted = open.strip_prefix("claude --settings '").unwrap().strip_suffix('\'').unwrap();
        let parsed = settings(&quoted.replace(r"'\''", "'"));
        assert_eq!(parsed["model"], TRICKY);
        assert_eq!(parsed["env"]["ANTHROPIC_MODEL"], TRICKY);
        assert_eq!(parsed["env"]["ANTHROPIC_AUTH_TOKEN"], "flyx");

        let keyed = claude_command(
            &served(TRICKY, true),
            ShellKind::Bash,
            Some(ClaudePermissionMode::AcceptEdits),
        );
        let (_, rest) = keyed.split_once("<<'FLYX_JSON'\n").unwrap();
        let (text, rest) = rest.split_once("\nFLYX_JSON\n").unwrap();
        let parsed = settings(text);
        assert_eq!(parsed["model"], TRICKY);
        // jq adds it from the variable.
        assert!(parsed["env"]["ANTHROPIC_AUTH_TOKEN"].is_null());
        assert_eq!(rest, "  claude --settings \"$file\" --permission-mode acceptEdits\n)");
    }

    #[test]
    fn claude_permission_modes_are_flags() {
        use ClaudePermissionMode as Mode;
        for (mode, flag) in [
            (Mode::Default, "default"),
            (Mode::AcceptEdits, "acceptEdits"),
            (Mode::Auto, "auto"),
            (Mode::BypassPermissions, "bypassPermissions"),
        ] {
            for shell in [ShellKind::PowerShell, ShellKind::Bash] {
                let command = claude_command(&served("m", false), shell, Some(mode));
                assert!(command.contains(&format!(" --permission-mode {flag}")), "{command}");
            }
        }
    }

    #[test]
    fn output_limits_follow_the_context() {
        let with = |context| Served { context, ..served("m", false) };
        assert_eq!((with(1_000_000).claude_output(), with(1_000_000).output_limit()), (128_000, 4096));
        assert_eq!((with(4096).claude_output(), with(4096).output_limit()), (2048, 2048));
    }

    #[test]
    fn json_configurations_hold_any_model_name() {
        let config: Value = serde_json::from_str(&opencode_config(&served(TRICKY, false))).unwrap();
        assert_eq!(config["model"], format!("flyx/{TRICKY}"));
        assert_eq!(
            config["provider"]["flyx"],
            json!({
                "npm": "@ai-sdk/openai-compatible",
                "name": "flyx",
                "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "flyx" },
                "models": { TRICKY: { "name": TRICKY, "limit": { "context": 32768, "output": 4096 } } },
            })
        );
        let config: Value = serde_json::from_str(&opencode_config(&served("m", true))).unwrap();
        assert_eq!(config["provider"]["flyx"]["env"], json!(["FLYX_KEY"]));
        assert!(config["provider"]["flyx"]["options"]["apiKey"].is_null());

        let config: Value = serde_json::from_str(&pi_config(&served(TRICKY, true))).unwrap();
        assert_eq!(
            config["providers"]["flyx"],
            json!({
                "baseUrl": "http://127.0.0.1:8080/v1",
                "api": "openai-completions",
                "apiKey": "$FLYX_KEY",
                "authHeader": true,
                "models": [{
                    "id": TRICKY, "name": "flyx-local", "contextWindow": 32768, "maxTokens": 4096,
                }],
            })
        );
    }

    #[test]
    fn toml_and_yaml_configurations_quote_the_model_name() {
        let served = served(TRICKY, false);
        let name = r#""org/it's: \"v1\"\ninjected: true""#;
        assert!(codex_profile(&served).contains(&format!("\nmodel = {name}\n")));
        assert!(deepseek_profile(&served).contains(&format!("          - id: {name}\n")));
        assert!(deepseek_profile(&served).ends_with(&format!("\n    model: {name}")));
        assert!(continue_config(&served).contains(&format!("  - name: {name}\n")));
        assert!(continue_config(&served).contains(&format!("\n    model: {name}\n")));
    }

    #[test]
    fn only_a_keyed_server_asks_for_the_key() {
        let texts = |keyed| {
            let served = served("m", keyed);
            [
                claude_command(&served, ShellKind::PowerShell, None),
                claude_command(&served, ShellKind::Bash, None),
                codex_profile(&served),
                deepseek_profile(&served),
                opencode_config(&served),
                pi_config(&served),
                other_prompt(&served),
                continue_config(&served),
            ]
        };
        for (open, keyed) in texts(false).iter().zip(&texts(true)) {
            assert!(!open.contains("FLYX_KEY"), "{open}");
            assert!(keyed.contains("FLYX_KEY"), "{keyed}");
        }
        assert_eq!(deepseek_run(true, ShellKind::PowerShell), deepseek_run(true, ShellKind::Bash));
        for shell in [ShellKind::PowerShell, ShellKind::Bash] {
            assert!(deepseek_run(false, shell).contains("FLYX_LOCAL_KEY"));
        }
    }
}
