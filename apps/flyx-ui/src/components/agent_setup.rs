// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Reusable Coding Agents setup panel (Claude Code, Codex CLI, DeepSeek Harness,
//! OpenCode, Pi, Others) with one-click PowerShell launcher, working directory
//! picker, and copyable snippets matching `dashboard/components/agent_setup.js`.

use crate::api::types::{AgentLaunchRequest, ClaudePermissionMode};
use crate::api::worker::WorkerCommand;
use crate::format::{ps_quote, sh_quote};
use crate::i18n::{Lang, t};
use crate::state::{AgentKind, AppState, ShellKind};
use crate::theme::FlyxPalette;
use cpui::{IconName, Ui};

const LAUNCH_DIALOG_KEY: &str = "flyx-agent-launch-dir";

/// Renders the coding-agent setup panel and its project-folder launch dialog.
pub fn render_agent_setup(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    let origin = state.server_url.clone();
    let tm = state.telemetry.as_ref();
    let model = tm
        .and_then(|t| t.model.id.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "MODEL".to_owned());
    let context = tm.and_then(|t| t.model.context).unwrap_or(0);
    let ready = tm.is_some_and(|t| t.model.loaded && context > 0) && state.notice.is_none();
    let keyed = state.auth_required
        || tm.is_some_and(|t| t.server.api_key_required)
        || state.api_key.is_some();
    let launch_agents: Vec<String> = tm
        .map(|t| t.server.agent_launch.clone())
        .unwrap_or_default();
    let can_launch = ready
        && state.is_loopback_server()
        && launch_agents
            .iter()
            .any(|a| a == state.integration.selected_agent.id());

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(12)
        .children(|ui| {
            // Agent selector tabs
            let tab_items: Vec<(AgentKind, &str)> = AgentKind::ALL
                .iter()
                .map(|&a| (a, a.label()))
                .collect();
            ui.tabs(&mut state.integration.selected_agent, &tab_items)
                .line();

            if !ready {
                ui.alert(t(
                    lang,
                    "Load a model and connect the dashboard to see its launch command.",
                ))
                .warning();
                return;
            }

            let agent = state.integration.selected_agent;

            // Controls bar: Claude permission mode + Shell picker + One-click launch
            ui.row()
                .w_fill()
                .gap(10)
                .flex_wrap()
                .items_center()
                .justify_between()
                .children(|ui| {
                    ui.row().gap(10).flex_wrap().items_center().children(|ui| {
                        if agent == AgentKind::Claude {
                            ui.text(t(lang, "Permission mode")).text_sm().muted();
                            let perm_options: Vec<(Option<ClaudePermissionMode>, &str)> = vec![
                                (
                                    Some(ClaudePermissionMode::BypassPermissions),
                                    "Skip permission prompts",
                                ),
                                (
                                    Some(ClaudePermissionMode::AcceptEdits),
                                    "Accept project edits",
                                ),
                                (Some(ClaudePermissionMode::Default), "Ask for permission"),
                                (Some(ClaudePermissionMode::Auto), "Review with model"),
                                (None, "Use Claude Code settings"),
                            ];
                            ui.select(&mut state.integration.claude_permission, &perm_options)
                                .small();
                        }

                        if agent == AgentKind::Claude
                            || (agent == AgentKind::DeepSeek && !keyed)
                        {
                            let shells = [
                                (ShellKind::PowerShell, ShellKind::PowerShell.label()),
                                (ShellKind::Bash, ShellKind::Bash.label()),
                            ];
                            ui.select(&mut state.integration.shell, &shells).small();
                        }
                    });

                    if can_launch {
                        ui.row().gap(8).items_center().children(|ui| {
                            if let Some(ref msg) = state.integration.launch_status {
                                ui.text(msg).text_sm().text_color(palette.ok);
                            }
                            if ui
                                .button(t(lang, "Open in PowerShell"))
                                .primary()
                                .small()
                                .icon(IconName::Terminal)
                                .clicked()
                            {
                                state.integration.launch_error = None;
                                state.integration.launch_dialog_open = true;
                                ui.open_dialog(LAUNCH_DIALOG_KEY);
                            }
                        });
                    }
                });

            if agent == AgentKind::Claude
                && state.integration.claude_permission == Some(ClaudePermissionMode::Auto)
            {
                ui.alert(t(
                    lang,
                    "Model-based command review sends extra requests that can evict the single-slot prompt cache.",
                ))
                .warning();
            }

            if keyed && !matches!(agent, AgentKind::Claude | AgentKind::Other) {
                ui.alert(t(
                    lang,
                    "Set FLYX_KEY in your shell environment before running this agent; the API key is never written into copied snippets.",
                ))
                .primary();
            }

            // Generated snippet(s)
            let snippets = build_agent_snippets(
                agent,
                &origin,
                &model,
                context,
                keyed,
                state.integration.shell,
                state.integration.claude_permission,
            );
            for (idx, (heading, code)) in snippets.into_iter().enumerate() {
                ui.key(("agent-snip", agent.id(), idx), |ui| {
                    render_copyable_snippet(ui, palette, lang, &heading, &code);
                });
            }
        });

    render_launch_dialog(ui, state);
}

fn render_copyable_snippet(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    heading: &str,
    code: &str,
) {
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
                .py(5)
                .bg(palette.surface_2)
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.text(heading).text_sm().font_medium().muted();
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
                ui.text(code).mono().text_size(12.5).w_fill().selectable();
            });
        });
}

fn render_launch_dialog(ui: &mut Ui<'_>, state: &mut AppState) {
    let want_open = state.integration.launch_dialog_open;
    let is_open = ui.is_dialog_open(LAUNCH_DIALOG_KEY);
    if want_open && !is_open {
        ui.open_dialog(LAUNCH_DIALOG_KEY);
    } else if !want_open && is_open {
        ui.close_dialog(LAUNCH_DIALOG_KEY);
    }

    if !want_open {
        return;
    }

    let lang = state.lang;
    let agent = state.integration.selected_agent;
    let mut pick_folder = false;
    let mut launch_now = false;
    let mut cancel = false;

    ui.dialog(LAUNCH_DIALOG_KEY)
        .title(format!("{} — {}", t(lang, "Launch"), agent.label()))
        .children(|ui| {
            ui.column().min_w(440).gap(12).children(|ui| {
                ui.text(t(lang, "Choose the project folder to open in PowerShell:"))
                    .text_sm()
                    .muted();

                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    ui.text_input(&mut state.integration.launch_dir)
                        .placeholder(r"C:\path\to\project")
                        .w_fill();
                    if ui
                        .button(if state.integration.launch_dir.is_empty() {
                            t(lang, "Choose a folder…")
                        } else {
                            t(lang, "Change…")
                        })
                        .outline()
                        .small()
                        .icon(IconName::FolderOpen)
                        .loading(state.integration.picking_dir)
                        .clicked()
                    {
                        pick_folder = true;
                    }
                });

                if let Some(ref err) = state.integration.launch_error {
                    ui.alert(err).danger();
                }

                ui.row().w_fill().justify_end().gap(8).children(|ui| {
                    if ui.button(t(lang, "Cancel")).outline().small().clicked() {
                        cancel = true;
                    }
                    let dir_ready = !state.integration.launch_dir.trim().is_empty();
                    if ui
                        .button(t(lang, "Open in PowerShell"))
                        .primary()
                        .small()
                        .icon(IconName::Terminal)
                        .disabled(!dir_ready || state.integration.picking_dir)
                        .loading(state.integration.launching)
                        .clicked()
                    {
                        launch_now = true;
                    }
                });
            });
        });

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
        let start = (!state.integration.launch_dir.trim().is_empty())
            .then(|| state.integration.launch_dir.trim().to_owned());
        state.send_cmd(WorkerCommand::PickHubDir {
            title: Some("Choose a project folder".to_owned()),
            start,
        });
    } else if launch_now
        && let Some(launch_agent) = agent.launch_agent()
    {
        state.integration.launching = true;
        state.integration.launch_error = None;
        let dir = state.integration.launch_dir.trim().to_owned();
        let permission_mode = if agent == AgentKind::Claude {
            state.integration.claude_permission
        } else {
            None
        };
        state.send_cmd(WorkerCommand::LaunchAgent(AgentLaunchRequest {
            agent: launch_agent,
            dir: Some(dir),
            permission_mode,
        }));
    }
}

fn claude_output_limit(context: u32) -> u32 {
    (context / 2).clamp(1, 128_000)
}

fn agent_output_limit(context: u32) -> u32 {
    (context / 2).clamp(1, 4096)
}

fn build_agent_snippets(
    agent: AgentKind,
    origin: &str,
    model: &str,
    context: u32,
    keyed: bool,
    shell: ShellKind,
    claude_perm: Option<ClaudePermissionMode>,
) -> Vec<(String, String)> {
    match agent {
        AgentKind::Claude => {
            let max_out = claude_output_limit(context);
            let perm_str = claude_perm.map(|p| match p {
                ClaudePermissionMode::Default => "default",
                ClaudePermissionMode::AcceptEdits => "acceptEdits",
                ClaudePermissionMode::Auto => "auto",
                ClaudePermissionMode::BypassPermissions => "bypassPermissions",
            });
            let cmd = match shell {
                ShellKind::PowerShell => {
                    let token_expr = if keyed { "$env:FLYX_KEY" } else { "'flyx'" };
                    let perm_arg = perm_str
                        .map(|p| format!(" --permission-mode {p}"))
                        .unwrap_or_default();
                    format!(
                        "$file = [System.IO.Path]::GetTempFileName()\n\
                         @{{ env = @{{\n\
                         \x20 ANTHROPIC_MODEL = {}\n\
                         \x20 ANTHROPIC_BASE_URL = {}\n\
                         \x20 ANTHROPIC_AUTH_TOKEN = {token_expr}\n\
                         \x20 API_TIMEOUT_MS = '600000'\n\
                         \x20 CLAUDE_CODE_MAX_CONTEXT_TOKENS = '{context}'\n\
                         \x20 CLAUDE_CODE_MAX_OUTPUT_TOKENS = '{max_out}'\n\
                         \x20 CLAUDE_CODE_MODEL_CAPABILITIES = '-mid_conv_system'\n\
                         \x20 CLAUDE_CODE_GATEWAY_HINT_HEADERS = '1'\n\
                         }} }} | ConvertTo-Json -Depth 3 | Set-Content -Encoding UTF8 $file\n\
                         try {{ claude --settings $file{perm_arg} }} finally {{ Remove-Item $file -ErrorAction SilentlyContinue }}",
                        ps_quote(model),
                        ps_quote(origin)
                    )
                }
                ShellKind::Bash => {
                    let perm_arg = perm_str
                        .map(|p| format!(" --permission-mode {p}"))
                        .unwrap_or_default();
                    let json = serde_json::json!({
                        "env": {
                            "ANTHROPIC_MODEL": model,
                            "ANTHROPIC_BASE_URL": origin,
                            "ANTHROPIC_AUTH_TOKEN": if keyed { "" } else { "flyx" },
                            "API_TIMEOUT_MS": "600000",
                            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": context.to_string(),
                            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": max_out.to_string(),
                            "CLAUDE_CODE_MODEL_CAPABILITIES": "-mid_conv_system",
                            "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1",
                        }
                    });
                    if keyed {
                        format!(
                            "f=$(mktemp); trap 'rm -f \"$f\"' EXIT\n\
                             jq -n --argjson base {} '$base | .env.ANTHROPIC_AUTH_TOKEN = env.FLYX_KEY' > \"$f\"\n\
                             claude --settings \"$f\"{perm_arg}",
                            sh_quote(&json.to_string())
                        )
                    } else {
                        format!("claude --settings {}{perm_arg}", sh_quote(&json.to_string()))
                    }
                }
            };
            vec![("Launch command".to_owned(), cmd)]
        }

        AgentKind::Codex => {
            let base_url = format!("{}/v1", origin.trim_end_matches('/'));
            let mut toml = format!(
                "model_provider = \"flyx\"\n\
                 model = {}\n\
                 model_context_window = {context}\n\
                 web_search = \"disabled\"\n\n\
                 [model_providers.flyx]\n\
                 name = \"flyx\"\n\
                 base_url = {}\n\
                 wire_api = \"responses\"\n",
                serde_json::to_string(model).unwrap_or_else(|_| format!("\"{model}\"")),
                serde_json::to_string(&base_url).unwrap_or_else(|_| format!("\"{base_url}\"")),
            );
            if keyed {
                toml.push_str("env_key = \"FLYX_KEY\"\n");
            }
            vec![
                ("~/.codex/flyx.config.toml".to_owned(), toml),
                ("Run".to_owned(), "codex --profile flyx".to_owned()),
            ]
        }

        AgentKind::DeepSeek => {
            let max_out = agent_output_limit(context);
            let env_key = if keyed { "FLYX_KEY" } else { "FLYX_LOCAL_KEY" };
            let base_url = format!("{}/v1", origin.trim_end_matches('/'));
            let base_yaml =
                serde_json::to_string(&base_url).unwrap_or_else(|_| format!("\"{base_url}\""));
            let model_yaml =
                serde_json::to_string(model).unwrap_or_else(|_| format!("\"{model}\""));
            let yml = format!(
                "llm-pi-ai:\n\
                 \x20 api: openai-completions\n\
                 \x20 apiKeyEnv: {env_key}\n\
                 \x20 baseURL: {base_yaml}\n\
                 \x20 model: {model_yaml}\n\
                 \x20 contextWindow: {context}\n\
                 \x20 maxTokens: {max_out}\n"
            );
            let run = if keyed {
                "dsh headless \"Say hello.\"".to_owned()
            } else if shell == ShellKind::PowerShell {
                "$env:FLYX_LOCAL_KEY = 'flyx'; dsh headless \"Say hello.\"".to_owned()
            } else {
                "FLYX_LOCAL_KEY=flyx dsh headless \"Say hello.\"".to_owned()
            };
            vec![
                (
                    "~/.dsh/profiles/headless/cordis.patch.yml".to_owned(),
                    yml,
                ),
                ("Run".to_owned(), run),
            ]
        }

        AgentKind::OpenCode => {
            let max_out = agent_output_limit(context);
            let mut provider = serde_json::json!({
                "npm": "@ai-sdk/openai-compatible",
                "options": {
                    "baseURL": format!("{origin}/v1"),
                },
                "models": {
                    model: {
                        "limit": { "context": context, "output": max_out }
                    }
                }
            });
            if keyed {
                provider["env"] = serde_json::json!(["FLYX_KEY"]);
            } else {
                provider["options"]["apiKey"] = serde_json::json!("flyx");
            }
            let cfg = serde_json::json!({
                "model": format!("flyx/{model}"),
                "small_model": format!("flyx/{model}"),
                "provider": { "flyx": provider }
            });
            vec![
                (
                    "opencode.json".to_owned(),
                    serde_json::to_string_pretty(&cfg).unwrap_or_default(),
                ),
                ("Run".to_owned(), "opencode".to_owned()),
            ]
        }

        AgentKind::Pi => {
            let max_out = agent_output_limit(context);
            let cfg = serde_json::json!({
                "providers": {
                    "flyx": {
                        "baseUrl": format!("{origin}/v1"),
                        "api": "openai-completions",
                        "apiKey": if keyed { "$FLYX_KEY" } else { "flyx" },
                        "authHeader": true,
                        "models": [{
                            "id": model,
                            "name": "flyx-local",
                            "contextWindow": context,
                            "maxTokens": max_out
                        }]
                    }
                }
            });
            vec![
                (
                    "~/.pi/agent/models.json".to_owned(),
                    serde_json::to_string_pretty(&cfg).unwrap_or_default(),
                ),
                (
                    "Run".to_owned(),
                    "pi --provider flyx --model flyx-local".to_owned(),
                ),
            ]
        }

        AgentKind::Other => {
            let max_out = agent_output_limit(context);
            let auth_line = if keyed {
                "Auth: use the FLYX_KEY environment variable in `Authorization: Bearer $FLYX_KEY`."
            } else {
                "Auth: no API key required (use placeholder key `flyx` if the client insists)."
            };
            let prompt = format!(
                "Configure yourself to use my local FLYX inference server:\n\
                 - OpenAI-compatible base URL: {origin}/v1\n\
                 - Anthropic-compatible base URL: {origin}\n\
                 - Model ID: {model}\n\
                 - Context window: {context} tokens (default max output: {max_out})\n\
                 - {auth_line}\n\
                 - Supports SSE streaming and tool calling.\n\
                 After updating your config, verify with a short test request."
            );
            vec![("Self-setup prompt".to_owned(), prompt)]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_model_and_origin_in_toml_and_yaml_snippets() {
        let origin = "http://127.0.0.1:8080/a\"b";
        let model = "org/model: \"v1\"\ninjected: true";

        let codex = build_agent_snippets(
            AgentKind::Codex,
            origin,
            model,
            32768,
            false,
            ShellKind::Bash,
            None,
        );
        assert!(codex[0].1.contains(r#"model = "org/model: \"v1\"\ninjected: true""#));
        assert!(codex[0].1.contains(r#"base_url = "http://127.0.0.1:8080/a\"b/v1""#));

        let deepseek = build_agent_snippets(
            AgentKind::DeepSeek,
            origin,
            model,
            32768,
            false,
            ShellKind::Bash,
            None,
        );
        assert!(deepseek[0].1.contains(r#"baseURL: "http://127.0.0.1:8080/a\"b/v1""#));
        assert!(deepseek[0].1.contains(r#"model: "org/model: \"v1\"\ninjected: true""#));
    }
}
