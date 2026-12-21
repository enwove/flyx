// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Integration guide page:
//! live connection summary, Coding Agents setup & one-click launch, multi-client
//! PowerShell / Bash / SDK snippets, localized API reference (`i18n::tx` & `para`),
//! live sampling defaults table, CLI flags, and telemetry reference.

use crate::api::types::{CorsInfo, ResolvedSamplingInfo, SamplingDefaultsInfo};
use crate::components::agent_setup::render_agent_setup;
use crate::format::{ps_arg, ps_quote, sh_arg, sh_quote};
use crate::i18n::{Lang, para, t, tx};
use crate::state::{AppState, ShellKind, SnippetKind, Tab};
use crate::theme::FlyxPalette;
use cpui::{IconName, Ui};
use std::cell::Cell;

thread_local! {
    static SELECTED_CLIENT: Cell<ClientSnippet> = const { Cell::new(ClientSnippet::OpenAiCurl) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClientSnippet {
    OpenAiCurl,
    OpenAiStream,
    ResponsesCurl,
    AnthropicCurl,
    OpenAiPython,
    AnthropicPython,
    OpenAiNode,
    ClaudeCode,
    CodexCli,
    OpenCode,
    Cursor,
    Cline,
    Continue,
}

impl ClientSnippet {
    pub const ALL: &'static [ClientSnippet] = &[
        ClientSnippet::OpenAiCurl,
        ClientSnippet::OpenAiStream,
        ClientSnippet::ResponsesCurl,
        ClientSnippet::AnthropicCurl,
        ClientSnippet::OpenAiPython,
        ClientSnippet::AnthropicPython,
        ClientSnippet::OpenAiNode,
        ClientSnippet::ClaudeCode,
        ClientSnippet::CodexCli,
        ClientSnippet::OpenCode,
        ClientSnippet::Cursor,
        ClientSnippet::Cline,
        ClientSnippet::Continue,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::OpenAiCurl => "OpenAI curl",
            Self::OpenAiStream => "SSE Stream",
            Self::ResponsesCurl => "Responses API",
            Self::AnthropicCurl => "Anthropic curl",
            Self::OpenAiPython => "OpenAI Python",
            Self::AnthropicPython => "Anthropic Python",
            Self::OpenAiNode => "OpenAI Node/TS",
            Self::ClaudeCode => "Claude Code",
            Self::CodexCli => "Codex CLI",
            Self::OpenCode => "OpenCode",
            Self::Cursor => "Cursor",
            Self::Cline => "Cline",
            Self::Continue => "Continue",
        }
    }

    pub fn uses_shell_toggle(self) -> bool {
        matches!(
            self,
            Self::OpenAiCurl
                | Self::OpenAiStream
                | Self::ResponsesCurl
                | Self::AnthropicCurl
                | Self::ClaudeCode
                | Self::CodexCli
        )
    }

    pub fn subtitle(self, shell: ShellKind) -> &'static str {
        match self {
            Self::OpenAiCurl => match shell {
                ShellKind::PowerShell => "POST /v1/chat/completions · PowerShell",
                ShellKind::Bash => "POST /v1/chat/completions · curl (Bash / zsh)",
            },
            Self::OpenAiStream => match shell {
                ShellKind::PowerShell => "Streaming SSE · PowerShell",
                ShellKind::Bash => "Streaming SSE · curl -N (Bash / zsh)",
            },
            Self::ResponsesCurl => match shell {
                ShellKind::PowerShell => "POST /v1/responses · PowerShell",
                ShellKind::Bash => "POST /v1/responses · curl (Bash / zsh)",
            },
            Self::AnthropicCurl => match shell {
                ShellKind::PowerShell => "POST /v1/messages · PowerShell",
                ShellKind::Bash => "POST /v1/messages · curl (Bash / zsh)",
            },
            Self::OpenAiPython => "pip install openai",
            Self::AnthropicPython => "pip install anthropic",
            Self::OpenAiNode => "npm install openai",
            Self::ClaudeCode => match shell {
                ShellKind::PowerShell => "Claude Code CLI · PowerShell",
                ShellKind::Bash => "Claude Code CLI · Bash / zsh",
            },
            Self::CodexCli => "~/.codex/flyx.config.toml + launch",
            Self::OpenCode => "opencode.json",
            Self::Cursor => "Cursor → Settings → Models → OpenAI API",
            Self::Cline => "Cline / Roo Code → API Provider: OpenAI Compatible",
            Self::Continue => "~/.continue/config.yaml",
        }
    }

    fn sync_to_snippet_kind(self, shell: ShellKind, dst: &mut SnippetKind) {
        match self {
            Self::OpenAiCurl => {
                *dst = match shell {
                    ShellKind::PowerShell => SnippetKind::PowerShell,
                    ShellKind::Bash => SnippetKind::Curl,
                };
            }
            Self::OpenAiPython => *dst = SnippetKind::Python,
            Self::AnthropicPython => *dst = SnippetKind::Anthropic,
            Self::OpenAiStream => *dst = SnippetKind::Stream,
            _ => {}
        }
    }
}

/// Generates a dynamically interpolated, properly shell-quoted client/SDK snippet.
/// Never interpolates a raw secret key; always references `$FLYX_KEY` / `$env:FLYX_KEY`.
pub fn build_client_snippet(
    client: ClientSnippet,
    origin: &str,
    model: &str,
    context: u32,
    keyed: bool,
    shell: ShellKind,
) -> String {
    let origin = origin.trim_end_matches('/');
    let ctx = if context > 0 { context } else { 32768 };
    let max_out_claude = (ctx / 2).clamp(1, 128_000);
    let max_out_agent = (ctx / 2).clamp(1, 4096);
    let openai_base = format!("{origin}/v1");
    let chat_url = format!("{origin}/v1/chat/completions");
    let responses_url = format!("{origin}/v1/responses");
    let messages_url = format!("{origin}/v1/messages");

    match client {
        ClientSnippet::OpenAiCurl => {
            let payload = serde_json::json!({
                "model": model,
                "messages": [{ "role": "user", "content": "Hello" }],
                "chat_template_kwargs": { "enable_thinking": false }
            });
            let body_json = serde_json::to_string_pretty(&payload).unwrap_or_default();
            match shell {
                ShellKind::PowerShell => {
                    let mut lines = vec![
                        format!("$flyxBody = {}", ps_quote(&body_json)),
                        "$flyxRequest = @{".to_owned(),
                        "  Method = 'Post'".to_owned(),
                        format!("  Uri = {}", ps_quote(&chat_url)),
                        "  ContentType = 'application/json; charset=utf-8'".to_owned(),
                    ];
                    if keyed {
                        lines.push(
                            "  Headers = @{ Authorization = \"Bearer $env:FLYX_KEY\" }".to_owned(),
                        );
                    }
                    lines.push("  Body = [Text.Encoding]::UTF8.GetBytes($flyxBody)".to_owned());
                    lines.push("}".to_owned());
                    lines.push("(Invoke-RestMethod @flyxRequest).choices[0].message.content".to_owned());
                    lines.join("\n")
                }
                ShellKind::Bash => {
                    let auth = if keyed {
                        " \\\n  -H \"Authorization: Bearer $FLYX_KEY\""
                    } else {
                        ""
                    };
                    format!(
                        "curl {}{auth} \\\n  -H \"Content-Type: application/json\" --data-binary @- <<'JSON'\n{body_json}\nJSON",
                        sh_arg(&chat_url)
                    )
                }
            }
        }

        ClientSnippet::OpenAiStream => {
            let payload = serde_json::json!({
                "model": model,
                "messages": [{ "role": "user", "content": "Hello" }],
                "stream": true,
                "stream_options": { "include_usage": true }
            });
            let body_json = serde_json::to_string_pretty(&payload).unwrap_or_default();
            match shell {
                ShellKind::PowerShell => {
                    let auth = if keyed {
                        " `\n  -H \"Authorization: Bearer $env:FLYX_KEY\""
                    } else {
                        ""
                    };
                    format!(
                        "$flyxBody = {}\n\
                         $flyxBody | curl.exe -N {}{auth} `\n  -H 'Content-Type: application/json' --data-binary '@-'",
                        ps_quote(&body_json),
                        ps_arg(&chat_url)
                    )
                }
                ShellKind::Bash => {
                    let auth = if keyed {
                        " \\\n  -H \"Authorization: Bearer $FLYX_KEY\""
                    } else {
                        ""
                    };
                    format!(
                        "curl -N {}{auth} \\\n  -H \"Content-Type: application/json\" --data-binary @- <<'JSON'\n{body_json}\nJSON",
                        sh_arg(&chat_url)
                    )
                }
            }
        }

        ClientSnippet::ResponsesCurl => {
            let payload = serde_json::json!({
                "model": model,
                "input": "Hello",
                "reasoning": { "effort": "none" }
            });
            let body_json = serde_json::to_string_pretty(&payload).unwrap_or_default();
            match shell {
                ShellKind::PowerShell => {
                    let mut lines = vec![
                        format!("$flyxBody = {}", ps_quote(&body_json)),
                        "$flyxRequest = @{".to_owned(),
                        "  Method = 'Post'".to_owned(),
                        format!("  Uri = {}", ps_quote(&responses_url)),
                        "  ContentType = 'application/json; charset=utf-8'".to_owned(),
                    ];
                    if keyed {
                        lines.push(
                            "  Headers = @{ Authorization = \"Bearer $env:FLYX_KEY\" }".to_owned(),
                        );
                    }
                    lines.push("  Body = [Text.Encoding]::UTF8.GetBytes($flyxBody)".to_owned());
                    lines.push("}".to_owned());
                    lines.push("(Invoke-RestMethod @flyxRequest).output_text".to_owned());
                    lines.join("\n")
                }
                ShellKind::Bash => {
                    let auth = if keyed {
                        " \\\n  -H \"Authorization: Bearer $FLYX_KEY\""
                    } else {
                        ""
                    };
                    format!(
                        "curl {}{auth} \\\n  -H \"Content-Type: application/json\" --data-binary @- <<'JSON'\n{body_json}\nJSON",
                        sh_arg(&responses_url)
                    )
                }
            }
        }

        ClientSnippet::AnthropicCurl => {
            let payload = serde_json::json!({
                "model": model,
                "max_tokens": 1024,
                "messages": [{ "role": "user", "content": "Hello" }]
            });
            let body_json = serde_json::to_string_pretty(&payload).unwrap_or_default();
            match shell {
                ShellKind::PowerShell => {
                    let key_expr = if keyed { "$env:FLYX_KEY" } else { "'flyx'" };
                    format!(
                        "$flyxBody = {}\n\
                         $flyxRequest = @{{\n\
                         \x20 Method = 'Post'\n\
                         \x20 Uri = {}\n\
                         \x20 ContentType = 'application/json; charset=utf-8'\n\
                         \x20 Headers = @{{ 'x-api-key' = {key_expr}; 'anthropic-version' = '2023-06-01' }}\n\
                         \x20 Body = [Text.Encoding]::UTF8.GetBytes($flyxBody)\n\
                         }}\n\
                         (Invoke-RestMethod @flyxRequest).content",
                        ps_quote(&body_json),
                        ps_quote(&messages_url)
                    )
                }
                ShellKind::Bash => {
                    let key_hdr = if keyed {
                        "-H \"x-api-key: $FLYX_KEY\""
                    } else {
                        "-H \"x-api-key: flyx\""
                    };
                    format!(
                        "curl {} \\\n  {key_hdr} \\\n  -H \"anthropic-version: 2023-06-01\" \\\n  -H \"Content-Type: application/json\" --data-binary @- <<'JSON'\n{body_json}\nJSON",
                        sh_arg(&messages_url)
                    )
                }
            }
        }

        ClientSnippet::OpenAiPython => {
            let py_import = if keyed { "import os\n" } else { "" };
            let py_key = if keyed {
                "os.environ[\"FLYX_KEY\"]"
            } else {
                "\"flyx\""
            };
            format!(
                "{py_import}from openai import OpenAI\n\n\
                 client = OpenAI(base_url={}, api_key={py_key})\n\
                 reply = client.chat.completions.create(\n\
                 \x20   model={},\n\
                 \x20   messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}],\n\
                 )\n\
                 print(reply.choices[0].message.content)",
                serde_json::to_string(&openai_base).unwrap_or_else(|_| format!("\"{openai_base}\"")),
                serde_json::to_string(model).unwrap_or_else(|_| format!("\"{model}\"")),
            )
        }

        ClientSnippet::AnthropicPython => {
            let py_import = if keyed { "import os\n" } else { "" };
            let py_key = if keyed {
                "os.environ[\"FLYX_KEY\"]"
            } else {
                "\"flyx\""
            };
            format!(
                "{py_import}import anthropic\n\n\
                 client = anthropic.Anthropic(base_url={}, api_key={py_key})\n\
                 msg = client.messages.create(\n\
                 \x20   model={},\n\
                 \x20   max_tokens=1024,\n\
                 \x20   messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}],\n\
                 )\n\
                 for block in msg.content:\n\
                 \x20   if block.type == \"text\":\n\
                 \x20       print(block.text)",
                serde_json::to_string(origin).unwrap_or_else(|_| format!("\"{origin}\"")),
                serde_json::to_string(model).unwrap_or_else(|_| format!("\"{model}\"")),
            )
        }

        ClientSnippet::OpenAiNode => {
            let js_key = if keyed {
                "process.env.FLYX_KEY"
            } else {
                "\"flyx\""
            };
            format!(
                "import OpenAI from \"openai\";\n\n\
                 const client = new OpenAI({{\n\
                 \x20 baseURL: {},\n\
                 \x20 apiKey: {js_key},\n\
                 }});\n\n\
                 const reply = await client.chat.completions.create({{\n\
                 \x20 model: {},\n\
                 \x20 messages: [{{ role: \"user\", content: \"Hello\" }}],\n\
                 }});\n\
                 console.log(reply.choices[0].message.content);",
                serde_json::to_string(&openai_base).unwrap_or_else(|_| format!("\"{openai_base}\"")),
                serde_json::to_string(model).unwrap_or_else(|_| format!("\"{model}\"")),
            )
        }

        ClientSnippet::ClaudeCode => match shell {
            ShellKind::PowerShell => {
                let token_expr = if keyed { "$env:FLYX_KEY" } else { "'flyx'" };
                format!(
                    "$file = [System.IO.Path]::GetTempFileName()\n\
                     @{{ env = @{{\n\
                     \x20 ANTHROPIC_MODEL = {}\n\
                     \x20 ANTHROPIC_BASE_URL = {}\n\
                     \x20 ANTHROPIC_AUTH_TOKEN = {token_expr}\n\
                     \x20 API_TIMEOUT_MS = '600000'\n\
                     \x20 CLAUDE_CODE_MAX_CONTEXT_TOKENS = '{ctx}'\n\
                     \x20 CLAUDE_CODE_MAX_OUTPUT_TOKENS = '{max_out_claude}'\n\
                     \x20 CLAUDE_CODE_MODEL_CAPABILITIES = '-mid_conv_system'\n\
                     \x20 CLAUDE_CODE_GATEWAY_HINT_HEADERS = '1'\n\
                     }} }} | ConvertTo-Json -Depth 3 | Set-Content -Encoding UTF8 $file\n\
                     try {{ claude --settings $file }} finally {{ Remove-Item $file -ErrorAction SilentlyContinue }}",
                    ps_quote(model),
                    ps_quote(origin),
                )
            }
            ShellKind::Bash => {
                let json = serde_json::json!({
                    "env": {
                        "ANTHROPIC_MODEL": model,
                        "ANTHROPIC_BASE_URL": origin,
                        "ANTHROPIC_AUTH_TOKEN": if keyed { "" } else { "flyx" },
                        "API_TIMEOUT_MS": "600000",
                        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": ctx.to_string(),
                        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": max_out_claude.to_string(),
                        "CLAUDE_CODE_MODEL_CAPABILITIES": "-mid_conv_system",
                        "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1",
                    }
                });
                if keyed {
                    format!(
                        "f=$(mktemp); trap 'rm -f \"$f\"' EXIT\n\
                         jq -n --argjson base {} '$base | .env.ANTHROPIC_AUTH_TOKEN = env.FLYX_KEY' > \"$f\"\n\
                         claude --settings \"$f\"",
                        sh_quote(&json.to_string())
                    )
                } else {
                    format!("claude --settings {}", sh_quote(&json.to_string()))
                }
            }
        },

        ClientSnippet::CodexCli => {
            let mut toml = format!(
                "# Save as ~/.codex/flyx.config.toml\n\
                 model_provider = \"flyx\"\n\
                 model = {}\n\
                 model_context_window = {ctx}\n\
                 web_search = \"disabled\"\n\n\
                 [model_providers.flyx]\n\
                 name = \"flyx\"\n\
                 base_url = {}\n\
                 wire_api = \"responses\"\n",
                serde_json::to_string(model).unwrap_or_else(|_| format!("\"{model}\"")),
                serde_json::to_string(&openai_base).unwrap_or_else(|_| format!("\"{openai_base}\"")),
            );
            if keyed {
                toml.push_str("env_key = \"FLYX_KEY\"\n");
            }
            let run_cmd = match shell {
                ShellKind::PowerShell => format!("codex --profile {}", ps_arg("flyx")),
                ShellKind::Bash => format!("codex --profile {}", sh_arg("flyx")),
            };
            format!("{toml}\n# Launch in your project:\n{run_cmd}")
        }

        ClientSnippet::OpenCode => {
            let mut provider = serde_json::json!({
                "npm": "@ai-sdk/openai-compatible",
                "options": {
                    "baseURL": openai_base,
                },
                "models": {
                    model: {
                        "limit": { "context": ctx, "output": max_out_agent }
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
            serde_json::to_string_pretty(&cfg).unwrap_or_default()
        }

        ClientSnippet::Cursor => {
            let key_note = if keyed {
                "Your FLYX API key (same value as FLYX_KEY)"
            } else {
                "flyx (any non-empty placeholder)"
            };
            format!(
                "# Cursor → Settings → Models → OpenAI API\n\
                 Override OpenAI Base URL: {openai_base}\n\
                 OpenAI API Key:           {key_note}\n\
                 Custom Model Name:        {model}\n\
                 # Tip: turn off built-in OpenAI models and enable only `{model}`."
            )
        }

        ClientSnippet::Cline => {
            let cfg = serde_json::json!({
                "apiProvider": "openai",
                "openAiBaseUrl": openai_base,
                "openAiApiKey": if keyed { "${env:FLYX_KEY}" } else { "flyx" },
                "openAiModelId": model,
                "openAiModelInfo": {
                    "contextWindow": ctx,
                    "maxTokens": max_out_agent,
                    "supportsImages": true,
                    "supportsPromptCache": true
                }
            });
            serde_json::to_string_pretty(&cfg).unwrap_or_default()
        }

        ClientSnippet::Continue => {
            let key_val = if keyed { "${{ secrets.FLYX_KEY }}" } else { "flyx" };
            let model_yaml =
                serde_json::to_string(model).unwrap_or_else(|_| format!("\"{model}\""));
            let base_yaml = serde_json::to_string(&openai_base)
                .unwrap_or_else(|_| format!("\"{openai_base}\""));
            format!(
                "# ~/.continue/config.yaml\n\
                 name: FLYX Local\n\
                 version: 1.0.0\n\
                 schema: v1\n\
                 models:\n\
                 \x20 - name: {model_yaml}\n\
                 \x20   provider: openai\n\
                 \x20   apiBase: {base_yaml}\n\
                 \x20   apiKey: {key_val}\n\
                 \x20   model: {model_yaml}\n\
                 \x20   defaultCompletionOptions:\n\
                 \x20     contextLength: {ctx}\n\
                 \x20     maxTokens: {max_out_agent}"
            )
        }
    }
}

/// Builds the copyable telemetry CLI snippet respecting shell quoting.
pub fn build_telemetry_snippet(origin: &str, keyed: bool, shell: ShellKind) -> String {
    let origin = origin.trim_end_matches('/');
    let url = format!("{origin}/v1/telemetry");
    match shell {
        ShellKind::PowerShell => {
            let curl_auth = if keyed {
                " -Headers @{ Authorization = \"Bearer $env:FLYX_KEY\" }"
            } else {
                ""
            };
            let mon_auth = if keyed { " --key $env:FLYX_KEY" } else { "" };
            format!(
                "Invoke-RestMethod {}{curl_auth}\nflyx monitor {}{mon_auth}",
                ps_arg(&url),
                ps_arg(origin),
            )
        }
        ShellKind::Bash => {
            let curl_auth = if keyed {
                " -H \"Authorization: Bearer $FLYX_KEY\""
            } else {
                ""
            };
            let mon_auth = if keyed { " --key \"$FLYX_KEY\"" } else { "" };
            format!(
                "curl -s {}{curl_auth}\nflyx monitor {}{mon_auth}",
                sh_arg(&url),
                sh_arg(origin),
            )
        }
    }
}

/// Formats the browser CORS policy note.
pub fn cors_note(lang: Lang, cors: Option<&CorsInfo>) -> String {
    if let Some(c) = cors
        && c.any
    {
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
    if let Some(c) = cors
        && !c.origins.is_empty()
    {
        format!("{} {} {}.", own, t(lang, "Also allowed:"), c.origins.join(", "))
    } else {
        own.into_owned()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HtmlSegment {
    Text(String),
    Code(String),
    Link { label: String, href: String },
}

/// Parses lightweight inline HTML emitted by `i18n::tx` and `i18n::para`
/// (`<code>...</code>` and `<a href="...">...</a>`) into styled segments.
pub fn parse_tx_segments(html: &str) -> Vec<HtmlSegment> {
    let mut out = Vec::new();
    let mut rest = html;

    let push_text = |out: &mut Vec<HtmlSegment>, s: &str| {
        if s.is_empty() {
            return;
        }
        let unescaped = s
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&")
            .replace("&quot;", "\"");
        if let Some(HtmlSegment::Text(prev)) = out.last_mut() {
            prev.push_str(&unescaped);
        } else {
            out.push(HtmlSegment::Text(unescaped));
        }
    };

    while !rest.is_empty() {
        let Some(lt) = rest.find('<') else {
            push_text(&mut out, rest);
            break;
        };
        if lt > 0 {
            push_text(&mut out, &rest[..lt]);
        }
        let after_lt = &rest[lt..];

        if let Some(body) = after_lt.strip_prefix("<code>")
            && let Some(end) = body.find("</code>")
        {
            let code = body[..end]
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&");
            out.push(HtmlSegment::Code(code));
            rest = &body[end + "</code>".len()..];
            continue;
        }

        if let Some(after_a) = after_lt.strip_prefix("<a ")
            && let Some(gt) = after_a.find('>')
            && let Some(close) = after_a[gt + 1..].find("</a>")
        {
            let attrs = &after_a[..gt];
            let href = extract_href(attrs).unwrap_or_default();
            let label = after_a[gt + 1..gt + 1 + close].to_owned();
            out.push(HtmlSegment::Link { label, href });
            rest = &after_a[gt + 1 + close + "</a>".len()..];
            continue;
        }

        if let Some(gt) = after_lt.find('>') {
            rest = &after_lt[gt + 1..];
        } else {
            push_text(&mut out, after_lt);
            break;
        }
    }
    out
}

fn extract_href(attrs: &str) -> Option<String> {
    let idx = attrs.find("href=")?;
    let rest = &attrs[idx + "href=".len()..];
    let quote = rest.chars().next()?;
    if quote == '"' || quote == '\'' {
        let inner = &rest[1..];
        let end = inner.find(quote)?;
        Some(inner[..end].to_owned())
    } else {
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        Some(rest[..end].to_owned())
    }
}

fn render_tx_rich(ui: &mut Ui<'_>, text: &str, nav_target: &mut Option<Tab>) {
    let segments = parse_tx_segments(text);
    let clicked = ui
        .rich_text::<String>(|rt| {
            for seg in &segments {
                match seg {
                    HtmlSegment::Text(s) => {
                        rt.text(s);
                    }
                    HtmlSegment::Code(c) => {
                        rt.code(c);
                    }
                    HtmlSegment::Link { label, href } => {
                        rt.link(label, href.clone());
                    }
                }
            }
        })
        .text_sm()
        .w_fill()
        .selectable()
        .clicked_key();

    if let Some(href) = clicked
        && href == "#requests"
    {
        *nav_target = Some(Tab::Requests);
    }
}

fn format_sampling_val(v: f64) -> String {
    if !v.is_finite() {
        return "-".to_owned();
    }
    let s = format!("{v:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    let origin = state.server_url.trim_end_matches('/').to_owned();
    let openai_url = format!("{origin}/v1");
    let tm = state.telemetry.as_ref();
    let model_loaded = tm.is_some_and(|t| t.model.loaded);
    let model = tm
        .and_then(|t| t.model.id.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "MODEL".to_owned());
    let context = tm.and_then(|t| t.model.context).unwrap_or(0);
    let keyed = state.auth_required
        || tm.is_some_and(|t| t.server.api_key_required)
        || state.api_key.is_some();
    let cors = tm.and_then(|t| t.server.cors.clone());
    let sampling = tm.and_then(|t| t.sampling_defaults.clone());

    let mut selected_client = SELECTED_CLIENT.with(Cell::get);
    let mut nav_target: Option<Tab> = None;

    ui.column().w_fill().gap(16).children(|ui| {
        // 1. Live Connection Summary Bar
        render_connection_summary(
            ui,
            palette,
            lang,
            &origin,
            &openai_url,
            &model,
            model_loaded,
            keyed,
            cors.as_ref(),
        );

        // 2. Quick Agent Setup & One-Click Launch (shared component)
        ui.column().w_fill().gap(8).children(|ui| {
            ui.heading(t(lang, "Coding agents"));
            render_agent_setup(ui, state);
        });

        // 3. Client / SDK Snippets with PowerShell vs Bash/zsh toggle
        render_snippets_card(
            ui,
            palette,
            lang,
            &origin,
            &model,
            context,
            keyed,
            &mut state.integration.shell,
            &mut selected_client,
            &mut state.integration.snippet_tab,
        );

        // 4. Localized API Reference & Endpoints
        render_endpoints_reference(ui, palette, lang, &mut nav_target);

        // 5. Request Fields & Live Sampling Defaults
        render_fields_and_sampling(ui, palette, lang, sampling.as_ref(), &mut nav_target);

        // 6. Sessions & Prompt Reuse (using i18n::para)
        render_sessions_section(ui, palette, lang, &mut nav_target);

        // 7. CLI Flags Reference
        render_cli_flags_section(ui, palette, lang, &mut nav_target);

        // 8. Telemetry Reference + Copyable CLI Snippet
        render_telemetry_section(
            ui,
            palette,
            lang,
            &origin,
            keyed,
            state.integration.shell,
            &mut nav_target,
        );

        // 9. More / Repository docs (using i18n::para)
        render_more_section(ui, palette, lang, &mut nav_target);
    });

    SELECTED_CLIENT.with(|c| c.set(selected_client));
    if let Some(tab) = nav_target {
        state.switch_tab(tab);
    }
}

#[allow(clippy::too_many_arguments)]
fn render_connection_summary(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    origin: &str,
    openai_url: &str,
    model: &str,
    model_loaded: bool,
    keyed: bool,
    cors: Option<&CorsInfo>,
) {
    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(12)
        .children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .flex_wrap()
                .gap(8)
                .children(|ui| {
                    ui.heading(t(lang, "Live connection"));
                    ui.row().gap(6).items_center().children(|ui| {
                        if model_loaded {
                            ui.badge(t(lang, "Serving")).success();
                        } else {
                            ui.badge(t(lang, "No model")).warning();
                        }
                        if keyed {
                            ui.badge(t(lang, "API key required")).warning();
                        } else {
                            ui.badge(t(lang, "No API key")).primary();
                        }
                    });
                });

            ui.grid(260).w_fill().gap(10).children(|ui| {
                copyable_summary_tile(
                    ui,
                    palette,
                    lang,
                    t(lang, "OpenAI Base URL").as_ref(),
                    openai_url,
                );
                copyable_summary_tile(
                    ui,
                    palette,
                    lang,
                    t(lang, "Anthropic Base URL").as_ref(),
                    origin,
                );
                copyable_summary_tile(ui, palette, lang, t(lang, "Model id").as_ref(), model);
                let key_status = if keyed {
                    t(lang, "required: Authorization: Bearer KEY, or x-api-key")
                } else {
                    t(lang, "none set: any value works")
                };
                let key_copy_val = if keyed { "$FLYX_KEY" } else { "flyx" };
                ui.column()
                    .w_fill()
                    .p(10)
                    .gap(4)
                    .bg(palette.bg)
                    .border(1, palette.border)
                    .rounded(6)
                    .children(|ui| {
                        ui.row()
                            .w_fill()
                            .justify_between()
                            .items_center()
                            .children(|ui| {
                                ui.text(t(lang, "API key")).text_size(11.5).muted();
                                if ui
                                    .button(t(lang, "Copy"))
                                    .ghost()
                                    .small()
                                    .icon(IconName::Copy)
                                    .icon_only()
                                    .tooltip(format!("Copy {key_copy_val}"))
                                    .clicked()
                                {
                                    ui.copy_text(key_copy_val);
                                    ui.toast(t(lang, "Copied"));
                                }
                            });
                        ui.text(key_status).text_sm().w_fill();
                    });
            });

            ui.row().w_fill().gap(8).items_start().children(|ui| {
                ui.text(format!("{}:", t(lang, "Web pages")))
                    .text_sm()
                    .font_medium()
                    .muted();
                ui.text(cors_note(lang, cors)).text_sm().muted().w_fill();
            });
        });
}

fn copyable_summary_tile(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    label: &str,
    value: &str,
) {
    ui.column()
        .w_fill()
        .p(10)
        .gap(4)
        .bg(palette.bg)
        .border(1, palette.border)
        .rounded(6)
        .children(|ui| {
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.text(label).text_size(11.5).muted();
                    if ui
                        .button(t(lang, "Copy"))
                        .ghost()
                        .small()
                        .icon(IconName::Copy)
                        .icon_only()
                        .tooltip(t(lang, "Copy"))
                        .clicked()
                    {
                        ui.copy_text(value);
                        ui.toast(t(lang, "Copied"));
                    }
                });
            ui.text(value)
                .mono()
                .text_size(12.5)
                .font_medium()
                .w_fill()
                .selectable();
        });
}

#[allow(clippy::too_many_arguments)]
fn render_snippets_card(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    origin: &str,
    model: &str,
    context: u32,
    keyed: bool,
    shell: &mut ShellKind,
    selected_client: &mut ClientSnippet,
    snippet_tab: &mut SnippetKind,
) {
    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(12)
        .children(|ui| {
            // Header + Shell toggle (PowerShell vs Bash / zsh)
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .flex_wrap()
                .gap(10)
                .children(|ui| {
                    ui.heading(t(lang, "SDKs and HTTP"));
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.text(t(lang, "Shell")).text_sm().muted();
                        ui.segmented(shell).small().children(|g| {
                            g.item(ShellKind::PowerShell, "PowerShell");
                            g.item(ShellKind::Bash, "Bash / zsh");
                        });
                    });
                });

            // Client picker wrapping flow
            ui.flow().w_fill().gap(6).children(|ui| {
                for &client in ClientSnippet::ALL {
                    let active = *selected_client == client;
                    let btn = if active {
                        ui.button(client.label()).primary().small()
                    } else {
                        ui.button(client.label()).outline().small()
                    };
                    if btn.clicked() {
                        *selected_client = client;
                        client.sync_to_snippet_kind(*shell, snippet_tab);
                    }
                }
            });

            if keyed {
                let env_hint = if *shell == ShellKind::PowerShell
                    && selected_client.uses_shell_toggle()
                {
                    "Set $env:FLYX_KEY to the server API key first."
                } else {
                    "Set the FLYX_KEY environment variable to the server API key before launching."
                };
                ui.alert(t(lang, env_hint)).primary();
            }

            let code = build_client_snippet(
                *selected_client,
                origin,
                model,
                context,
                keyed,
                *shell,
            );
            render_code_card(
                ui,
                palette,
                lang,
                selected_client.subtitle(*shell),
                &code,
            );
        });
}

fn render_code_card(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    header: &str,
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
                .px(12)
                .py(6)
                .bg(palette.surface_2)
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.text(header).text_sm().mono().muted();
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
            ui.column().w_fill().p(12).children(|ui| {
                ui.text(code)
                    .mono()
                    .text_size(12.5)
                    .w_fill()
                    .selectable();
            });
        });
}

struct EndpointSpec {
    method: &'static str,
    path: &'static str,
    summary: &'static str,
    bullets: &'static [&'static str],
}

fn render_endpoints_reference(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    nav_target: &mut Option<Tab>,
) {
    const OPENAI_EPS: &[EndpointSpec] = &[
        EndpointSpec {
            method: "POST",
            path: "/v1/chat/completions",
            summary: "Chat",
            bullets: &[
                "<code>messages</code>, <code>tools</code> (<code>strict: false</code> lets a tool's arguments be any object), <code>tool_choice</code> (<code>auto</code>, <code>required</code>, <code>none</code>, or a named function), <code>parallel_tool_calls</code>",
                "<code>response_format</code>: <code>json_object</code> or <code>json_schema</code>; with <code>tool_choice</code> <code>required</code> or a named function, a 400",
                "<code>stream</code>, <code>stream_options.include_usage</code>",
                "<code>max_tokens</code> / <code>max_completion_tokens</code>, <code>stop</code>, <code>seed</code>",
                "<code>temperature</code>, <code>top_p</code>, <code>top_k</code>, <code>presence_penalty</code>, <code>frequency_penalty</code> (-2 to 2)",
                "<code>reasoning_effort</code> (<code>none</code>, <code>minimal</code>, <code>low</code>, <code>medium</code>, <code>high</code>, <code>xhigh</code>), <code>enable_thinking</code>, and <code>chat_template_kwargs</code> (every key reaches the template)",
                "Thinking comes back as <code>reasoning_content</code>, calls as <code>tool_calls</code> (streamed incrementally as deltas); <code>usage.prompt_tokens_details.cached_tokens</code> counts prompt tokens reused from the session.",
            ],
        },
        EndpointSpec {
            method: "POST",
            path: "/v1/responses",
            summary: "Responses",
            bullets: &[
                "<code>input</code> (a string, or items: messages, <code>reasoning</code>, <code>function_call</code>, <code>function_call_output</code>), <code>instructions</code>",
                "<code>previous_response_id</code>, <code>store</code>, function <code>tools</code> (standalone or in a <code>namespace</code>), <code>tool_choice</code>, <code>parallel_tool_calls</code>.",
                "<code>text.format</code> (<code>json_object</code>, <code>json_schema</code>), <code>reasoning.effort</code> (<code>none</code>: no thinking), <code>max_output_tokens</code>, <code>stream</code>",
                "Stored responses: <code>GET</code> and <code>DELETE /v1/responses/{id}</code>, <code>GET /v1/responses/{id}/input_items</code>; in memory, 256 MB, oldest dropped first.",
            ],
        },
        EndpointSpec {
            method: "POST",
            path: "/v1/completions",
            summary: "Raw text completion",
            bullets: &[
                "Send <code>prompt</code> as a string. Sampling fields are the same as for chat. <code>max_tokens</code> defaults to 16 when omitted or null.",
            ],
        },
        EndpointSpec {
            method: "GET",
            path: "/v1/models",
            summary: "The loaded model",
            bullets: &[
                "Empty while no model is loaded.",
                "<code>GET /v1/models/{id}</code> returns the loaded model object, or 404 (<code>model_not_found</code>) when unloaded or unknown.",
            ],
        },
    ];

    const ANTHROPIC_EPS: &[EndpointSpec] = &[
        EndpointSpec {
            method: "POST",
            path: "/v1/messages",
            summary: "Messages",
            bullets: &[
                "<code>system</code>, text / <code>tool_use</code> / <code>tool_result</code> / <code>thinking</code> blocks, <code>tools</code>",
                "<code>tool_choice</code> (<code>auto</code>, <code>any</code>, <code>tool</code>, <code>none</code>; <code>disable_parallel_tool_use</code>), <code>thinking</code> (<code>enabled</code> / <code>adaptive</code> / <code>disabled</code>), <code>stop_sequences</code>, <code>stream</code>",
                "<code>output_config.format</code> (<code>json_schema</code>), <code>output_config.effort</code> (<code>low</code>, <code>medium</code>, <code>high</code>, <code>max</code>)",
                "<code>cache_control</code> marks stable prefixes in system blocks, tool definitions and messages. <code>cache_read_input_tokens</code> reports how many input tokens were actually reused.",
                "<code>max_tokens: 0</code> prewarms a prompt without generating output. Send a non-streaming request.",
                "Claude Code's <code>x-anthropic-billing-header</code> line is left out of the system prompt: it changes on every request and would defeat prompt reuse. <code>--keep-billing-header</code> keeps it.",
            ],
        },
        EndpointSpec {
            method: "POST",
            path: "/v1/messages/count_tokens",
            summary: "Prompt size of a Messages request",
            bullets: &[
                "The same body as <code>/v1/messages</code>, read and rendered as there, with the same 400s.",
            ],
        },
    ];

    const MANAGE_EPS: &[EndpointSpec] = &[
        EndpointSpec {
            method: "GET",
            path: "/v1/load",
            summary: "Load state",
            bullets: &[
                "<code>state</code>: <code>none</code>, <code>fetching</code>, <code>loading</code>, <code>ready</code>, <code>failed</code>",
                "<code>progress</code> (file, bytes done and in all, bytes a second), <code>error</code>, <code>notes</code>, what was loaded and what the settings file remembers",
            ],
        },
        EndpointSpec {
            method: "POST",
            path: "/v1/load",
            summary: "Load a model",
            bullets: &[
                "202 and the state; 409 while another load runs. The current model keeps answering while the new one is fetched.",
                "Fields: <code>model</code>, <code>drafters</code>, <code>ctx</code>, <code>drafter</code>, <code>speculative</code>, <code>kv</code>, <code>kv_ram</code>, <code>kv_gpu</code>, <code>vram_reserve</code>, <code>ram_reserve</code>, <code>lora</code>, <code>name</code>.",
            ],
        },
        EndpointSpec {
            method: "DELETE",
            path: "/v1/load",
            summary: "Stop a fetch",
            bullets: &[
                "What came stays in the cache; loading the same name again goes on from there.",
            ],
        },
        EndpointSpec {
            method: "GET / POST",
            path: "/v1/settings/network",
            summary: "Serve on local network",
            bullets: &[
                "<code>lan_access</code> applies on restart; <code>remote_manage</code> applies immediately.",
            ],
        },
        EndpointSpec {
            method: "GET / POST",
            path: "/v1/settings/startup",
            summary: "Load the last model when flyx starts",
            bullets: &[
                "Started without a model, flyx loads the one it served last (<code>load_last</code> in <code>serve.json</code>).",
            ],
        },
        EndpointSpec {
            method: "GET / POST",
            path: "/v1/hub/config",
            summary: "Hub mirror setting",
            bullets: &[
                "Reads or persists the Hugging Face endpoint mirror in <code>serve.json</code>.",
            ],
        },
        EndpointSpec {
            method: "GET",
            path: "/v1/hub/search?q=TEXT",
            summary: "Repositories on Hugging Face",
            bullets: &[
                "GGUF repositories and safetensors drafters matching <code>q</code>, ordered by <code>sort</code> with <code>cursor</code> pagination.",
            ],
        },
        EndpointSpec {
            method: "GET",
            path: "/v1/hub/files?repo=ORG/NAME",
            summary: "A repository's models",
            bullets: &[
                "GGUFs by quantization, <code>.flyx</code> tiers, <code>companions</code> (drafters and <code>mmproj</code>), verified drafters, and memory fit.",
            ],
        },
        EndpointSpec {
            method: "GET",
            path: "/v1/hub/cached",
            summary: "Models on this machine",
            bullets: &[
                "Snapshots in the Hugging Face cache and <code>--models-dir</code> / <code>FLYX_MODELS_DIR</code>. <code>DELETE /v1/hub/cached?name=NAME</code> removes a cached Hub snapshot.",
            ],
        },
        EndpointSpec {
            method: "POST",
            path: "/v1/unload",
            summary: "Unload the model",
            bullets: &[
                "Its requests end and its memory is freed; requests get 503 until a model is loaded. The settings file still remembers it.",
            ],
        },
    ];

    const MONITOR_EPS: &[EndpointSpec] = &[
        EndpointSpec {
            method: "GET",
            path: "/v1/telemetry",
            summary: "Live state and history",
            bullets: &[
                "<code>?recent=N</code> finished requests (default 20), <code>schema_version: 1</code>.",
            ],
        },
        EndpointSpec {
            method: "GET",
            path: "/v1/requests",
            summary: "Recent prompts and answers",
            bullets: &[
                "The last 50 finished requests, newest first (<code>?limit=N</code>): request body, thinking, answer, tool calls, usage and TTFT.",
            ],
        },
        EndpointSpec {
            method: "GET",
            path: "/v1/logs",
            summary: "The server's log lines",
            bullets: &[
                "Server stderr lines, numbered (<code>?after=SEQ&limit=N</code>). Keeps the last 2,000 lines in memory.",
            ],
        },
        EndpointSpec {
            method: "GET",
            path: "/health",
            summary: "Status, model, queue length",
            bullets: &[
                "<code>{\"status\": \"ok\", \"model\": ..., \"queued\": 0, \"loaded\": true}</code>",
            ],
        },
    ];

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(12)
        .children(|ui| {
            ui.heading(t(lang, "Endpoints"));
            ui.text(t(
                lang,
                "Every path is served at this address. Open one for its fields.",
            ))
            .text_sm()
            .muted();

            render_endpoint_group(ui, palette, lang, "OpenAI-compatible", OPENAI_EPS, nav_target);
            render_endpoint_group(ui, palette, lang, "Anthropic-compatible", ANTHROPIC_EPS, nav_target);
            render_endpoint_group(ui, palette, lang, "Model management", MANAGE_EPS, nav_target);
            render_endpoint_group(ui, palette, lang, "Monitoring", MONITOR_EPS, nav_target);
        });
}

fn render_endpoint_group(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    title: &str,
    specs: &[EndpointSpec],
    nav_target: &mut Option<Tab>,
) {
    ui.column().w_fill().gap(6).children(|ui| {
        ui.text(t(lang, title))
            .font_semibold()
            .text_size(13.5)
            .muted();
        for (i, ep) in specs.iter().enumerate() {
            ui.key(("ep", title, i), |ui| {
                let header = format!(
                    "[{}]  {}  —  {}",
                    ep.method,
                    ep.path,
                    t(lang, ep.summary)
                );
                ui.column()
                    .w_fill()
                    .px(10)
                    .py(6)
                    .bg(palette.bg)
                    .border(1, palette.border)
                    .rounded(6)
                    .children(|ui| {
                        ui.collapsible(header).default_open(false).children(|ui| {
                            ui.column().w_fill().gap(4).pt(6).pl(6).children(|ui| {
                                for (bi, bullet) in ep.bullets.iter().enumerate() {
                                    ui.key(("ep-b", bi), |ui| {
                                        let localized = tx(lang, bullet);
                                        ui.row().w_fill().gap(6).items_start().children(|ui| {
                                            ui.text("•").muted();
                                            ui.column().w_fill().children(|ui| {
                                                render_tx_rich(ui, &localized, nav_target);
                                            });
                                        });
                                    });
                                }
                            });
                        });
                    });
            });
        }
    });
}

fn render_fields_and_sampling(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    sampling: Option<&SamplingDefaultsInfo>,
    nav_target: &mut Option<Tab>,
) {
    const FIELDS: &[(&str, &str, &str)] = &[
        (
            "reasoning_effort, enable_thinking, chat_template_kwargs",
            "chat",
            "thinking effort (<code>none</code>..<code>xhigh</code>) or toggle for this request",
        ),
        (
            "reasoning.effort",
            "responses",
            "thinking effort (<code>none</code> disables thinking)",
        ),
        (
            "thinking.type, output_config.effort",
            "messages",
            "<code>enabled</code> / <code>adaptive</code> / <code>disabled</code>; effort <code>low</code>..<code>max</code>",
        ),
        (
            "tool_choice",
            "all",
            "calls are held to the tools' JSON schemas whenever tools are offered",
        ),
        (
            "response_format, text.format, output_config.format",
            "all",
            "a JSON object, or JSON that matches a schema; with a tool call required (<code>tool_choice</code> <code>required</code>, <code>any</code>, <code>tool</code> or a named function), a 400",
        ),
        (
            "accept_min_p, accept_typical",
            "chat",
            "FLYX's own, 0 to 1: relaxed acceptance of drafts. Lossy, off by default.",
        ),
        (
            "seed",
            "all",
            "one seed, the same tokens, with a drafter or without",
        ),
    ];

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(12)
        .children(|ui| {
            ui.heading(t(lang, "Request fields worth knowing"));

            ui.column()
                .w_fill()
                .border(1, palette.border)
                .rounded(6)
                .overflow_hidden()
                .children(|ui| {
                    ui.row()
                        .w_fill()
                        .px(10)
                        .py(6)
                        .gap(10)
                        .bg(palette.surface_2)
                        .children(|ui| {
                            ui.text(t(lang, "Field")).text_sm().font_medium().muted().w(240);
                            ui.text(t(lang, "API")).text_sm().font_medium().muted().w(80);
                            ui.text(t(lang, "Effect")).text_sm().font_medium().muted().w_fill();
                        });
                    for (i, (field, api, desc)) in FIELDS.iter().enumerate() {
                        ui.separator();
                        ui.key(("fld", i), |ui| {
                            let localized = tx(lang, desc);
                            ui.row()
                                .w_fill()
                                .px(10)
                                .py(6)
                                .gap(10)
                                .items_start()
                                .children(|ui| {
                                    ui.text(*field).mono().text_size(12.0).w(240);
                                    ui.text(t(lang, api)).text_sm().muted().w(80);
                                    ui.column().w_fill().children(|ui| {
                                        render_tx_rich(ui, &localized, nav_target);
                                    });
                                });
                        });
                    }
                });

            let not_supported = tx(
                lang,
                "Not supported: <code>repetition_penalty</code>; audio, video, and remote image URLs get a 400 (send images as base64 data URIs or Anthropic base64 blocks with a vision model).",
            );
            render_tx_rich(ui, &not_supported, nav_target);

            ui.separator();

            // Live Sampling defaults table
            ui.row().w_fill().justify_between().items_center().children(|ui| {
                ui.heading(t(lang, "Sampling defaults"));
                ui.text("GET /v1/telemetry · sampling_defaults")
                    .mono()
                    .text_size(11.5)
                    .muted();
            });

            ui.column()
                .w_fill()
                .border(1, palette.border)
                .rounded(6)
                .overflow_hidden()
                .children(|ui| {
                    ui.grid_cols(6)
                        .w_fill()
                        .px(10)
                        .py(6)
                        .gap(8)
                        .bg(palette.surface_2)
                        .children(|ui| {
                            ui.text(t(lang, "Mode")).text_sm().font_medium().muted();
                            ui.text("temperature").mono().text_size(11.5).muted();
                            ui.text("top_p").mono().text_size(11.5).muted();
                            ui.text("top_k").mono().text_size(11.5).muted();
                            ui.text("presence_penalty").mono().text_size(11.5).muted();
                            ui.text("frequency_penalty").mono().text_size(11.5).muted();
                        });
                    render_sampling_row(
                        ui,
                        t(lang, "Thinking on").as_ref(),
                        sampling.map(|s| &s.thinking),
                    );
                    render_sampling_row(
                        ui,
                        t(lang, "Thinking off").as_ref(),
                        sampling.map(|s| &s.non_thinking),
                    );
                });
        });
}

fn render_sampling_cell(ui: &mut Ui<'_>, val: String, origin: &str) {
    if origin.is_empty() {
        ui.text(val).mono().text_sm();
    } else {
        ui.text(val).mono().text_sm().tooltip(origin);
    }
}

fn render_sampling_row(
    ui: &mut Ui<'_>,
    label: &str,
    row: Option<&ResolvedSamplingInfo>,
) {
    ui.separator();
    ui.grid_cols(6)
        .w_fill()
        .px(10)
        .py(6)
        .gap(8)
        .children(|ui| {
            ui.text(label).text_sm().font_medium();
            if let Some(r) = row {
                render_sampling_cell(
                    ui,
                    format_sampling_val(r.temperature.value),
                    &r.temperature.origin,
                );
                render_sampling_cell(
                    ui,
                    format_sampling_val(r.top_p.value),
                    &r.top_p.origin,
                );
                render_sampling_cell(
                    ui,
                    r.top_k.value.to_string(),
                    &r.top_k.origin,
                );
                render_sampling_cell(
                    ui,
                    format_sampling_val(r.presence_penalty.value),
                    &r.presence_penalty.origin,
                );
                render_sampling_cell(
                    ui,
                    format_sampling_val(r.frequency_penalty.value),
                    &r.frequency_penalty.origin,
                );
            } else {
                for _ in 0..5 {
                    ui.text("-").mono().text_sm().muted();
                }
            }
        });
}

fn render_sessions_section(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    nav_target: &mut Option<Tab>,
) {
    const FALLBACKS: &[(&str, &str)] = &[
        (
            "sessions1",
            "FLYX matches requests to conversations by their history. By default, the server plans for two full-context sessions so a title request can run while the main conversation is active. If only one session fits, the next turn can restore a matching checkpoint from host memory or disk.",
        ),
        (
            "sessionsCompact",
            "Claude Code generates a summary during <code>/compact</code>. If a reply reaches its output limit, the client may ask the model to continue. On the next turn, FLYX prefills the rewritten history after the last reusable prefix. If none matches, it prefills the whole prompt.",
        ),
        (
            "sessionsDisk",
            "For a 40 GB disk cache, start <code>flyx serve</code> with <code>--kv-disk ./flyx-cache:40</code>. As a long conversation grows, FLYX captures incremental checkpoints roughly every 10,240 tokens and writes new KV rows in the background.",
        ),
        (
            "sessions2",
            "Available slots limit how many requests run at once. The rest wait according to <code>--queue</code> and <code>--queue-timeout</code>. A new request that repeats or extends a conversation still generating a reply cancels the older request. Disconnecting also cancels that client's request. Claude Code sessions, subagents and Codex threads with different identifiers can send identical prompts without cancelling each other.",
        ),
        (
            "sessionsInspect",
            "Open <a href=\"#requests\">Requests</a> and select the affected turn to see how many input tokens it reused and how long it spent in the queue, in prefill and in decode. The detail also shows when a newer request replaced it. When Claude Code provides the labels, you can also identify the summary and the first turn after compaction.",
        ),
    ];

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(10)
        .children(|ui| {
            ui.heading(t(lang, "Sessions and prompt reuse"));
            for &(key, fallback) in FALLBACKS {
                let localized = para(lang, key);
                let html_str = if localized.is_empty() {
                    fallback
                } else {
                    localized
                };
                render_tx_rich(ui, html_str, nav_target);
            }
        });
}

fn render_cli_flags_section(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    nav_target: &mut Option<Tab>,
) {
    const SERVER_FLAGS: &[(&str, &str)] = &[
        ("--host H, --port P", "where it listens, default <code>127.0.0.1:8080</code>"),
        ("--name NAME", "the model id the API reports (default: the file's name)"),
        ("--api-key KEY", "require <code>Authorization: Bearer KEY</code> or <code>x-api-key</code>"),
        ("--no-auth", "allow LAN dashboard and management without an API key (trusted networks only; ignores <code>FLYX_API_KEY</code>)"),
        ("--cors ORIGIN", "let the pages of ORIGIN call the inference API from a browser; repeatable; <code>'*'</code>: any page; <code>none</code>: disabled"),
        ("--models-dir DIR", "also list the <code>.gguf</code> / <code>.flyx</code> files under DIR on the Model page (repeatable; also <code>FLYX_MODELS_DIR</code>)"),
        ("--no-request-log", "keep no prompts or answers for the Requests page (kept by default: the last 50, in memory)"),
        ("--no-system-log", "keep no log lines for the Logs page (kept by default: the last 2,000, in memory)"),
    ];

    const SESSION_FLAGS: &[(&str, &str)] = &[
        ("--sessions N", "Maximum GPU sessions that fit. The default allows up to 8 while keeping AUTO's resident exact KV prefix on GPU."),
        ("--host-cache GB", "RAM budget for saved checkpoints, including system prompts shared across sessions (default 8 GB). Set to 0 to disable."),
        ("--kv-disk DIR[:GB]", "Enable incremental checkpoints and spill older RAM checkpoints to this directory (default up to 64 GB)."),
        ("--queue N, --queue-timeout S", "requests allowed to wait (16); the longest wait (600 s)"),
        ("--idle-unload S, --keep-alive S", "free sessions or unload the model after S idle seconds (0: never)"),
    ];

    const ENGINE_FLAGS: &[(&str, &str)] = &[
        ("--ctx N|max", "context per session (default: <code>max</code> — the model's own, or the longest the GPU and host memory hold)"),
        ("--auto default|aggressive", "the precision flyx may give for speed or context where no setting below is named: only what was verified on this model at this context, or any small measured loss"),
        ("--kv fp8|nvfp4|16", "the K/V cache: fp8 holds twice the context of 16, llama.cpp's binary16; nvfp4 is 4-bit K/V (about 0.58x fp8, CUDA standard attention only); --auto's choice where it is not named"),
        ("--kv-ram GB|auto, --kv-gpu N", "host memory for K/V past the GPU's part; or cap GPU KV positions"),
        ("--vram-reserve GB|auto, --ram-reserve GB|auto", "GPU / host memory kept free outside FLYX"),
        ("--drafter D, --drafter-file F", "<code>mtp</code> | <code>dflash2</code> | <code>dflash</code> | <code>dspark</code> | <code>dspine</code> | <code>eagle4</code> | <code>all</code> | <code>none</code>"),
        ("--no-spec, --no-lookup, --width N", "plain decoding; disable prompt lookup; or fix drafter width"),
        ("--backend cuda|cpu_ref", "the GPU, or the float64 reference; <code>CUDA_VISIBLE_DEVICES</code> picks the GPU"),
    ];

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(10)
        .children(|ui| {
            ui.heading(t(lang, "flyx serve flags"));
            let lead = tx(
                lang,
                "<code>flyx serve [MODEL] [flags]</code>. MODEL is a <code>.gguf</code> or <code>.flyx</code> path, or <code>org/name:QUANT</code>. Without one, the model served last, or none.",
            );
            render_tx_rich(ui, &lead, nav_target);

            for (group_title, rows) in [
                ("Server", SERVER_FLAGS),
                ("Sessions and memory", SESSION_FLAGS),
                ("Engine", ENGINE_FLAGS),
            ] {
                ui.column()
                    .w_fill()
                    .px(10)
                    .py(6)
                    .bg(palette.bg)
                    .border(1, palette.border)
                    .rounded(6)
                    .children(|ui| {
                        ui.collapsible(t(lang, group_title))
                            .default_open(false)
                            .children(|ui| {
                                ui.column().w_fill().gap(6).pt(6).children(|ui| {
                                    for (i, (flag, desc)) in rows.iter().enumerate() {
                                        ui.key(("flag", group_title, i), |ui| {
                                            let localized = tx(lang, desc);
                                            ui.row()
                                                .w_fill()
                                                .gap(10)
                                                .items_start()
                                                .children(|ui| {
                                                    ui.text(*flag)
                                                        .mono()
                                                        .text_size(12.0)
                                                        .w(230);
                                                    ui.column().w_fill().children(|ui| {
                                                        render_tx_rich(ui, &localized, nav_target);
                                                    });
                                                });
                                        });
                                    }
                                });
                            });
                    });
            }
        });
}

fn render_telemetry_section(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    origin: &str,
    keyed: bool,
    shell: ShellKind,
    nav_target: &mut Option<Tab>,
) {
    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(10)
        .children(|ui| {
            ui.heading(t(lang, "Telemetry"));
            let lead = tx(
                lang,
                "<code>GET /v1/telemetry</code>, JSON, <code>schema_version: 1</code>. This page reads it once a second, at no measurable cost to decoding. <code>flyx monitor URL</code> draws the same in a terminal.",
            );
            render_tx_rich(ui, &lead, nav_target);

            let snip = build_telemetry_snippet(origin, keyed, shell);
            render_code_card(ui, palette, lang, "Telemetry & CLI monitor", &snip);
        });
}

fn render_more_section(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    nav_target: &mut Option<Tab>,
) {
    const MORE_FALLBACK: &str = "<code>docs/server.md</code> has every field, <code>docs/models.md</code> the models and drafters, <code>docs/monitor.md</code> this page and the terminal panel, <code>docs/building.md</code> the build; the C API is <code>include/flyx/flyx.h</code>.";
    let localized = para(lang, "more");
    let html_str = if localized.is_empty() {
        MORE_FALLBACK
    } else {
        localized
    };

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(8)
        .children(|ui| {
            ui.heading(t(lang, "More"));
            render_tx_rich(ui, html_str, nav_target);
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_powershell_and_bash_snippets_for_all_clients() {
        let origin = "http://127.0.0.1:8080";
        let model = "Qwen3-32B:Q4_K_M";

        for &client in ClientSnippet::ALL {
            let ps = build_client_snippet(client, origin, model, 32768, false, ShellKind::PowerShell);
            let sh = build_client_snippet(client, origin, model, 32768, false, ShellKind::Bash);
            assert!(!ps.is_empty(), "empty PS snippet for {:?}", client);
            assert!(!sh.is_empty(), "empty Bash snippet for {:?}", client);
            assert!(
                ps.contains(model) || client == ClientSnippet::CodexCli,
                "PS snippet for {:?} missing model",
                client
            );
            assert!(sh.contains("127.0.0.1:8080"), "Bash snippet for {:?} missing URL", client);
        }

        // OpenAI curl differs cleanly between PowerShell and Bash
        let ps_curl = build_client_snippet(
            ClientSnippet::OpenAiCurl,
            origin,
            model,
            32768,
            true,
            ShellKind::PowerShell,
        );
        assert!(ps_curl.contains("Invoke-RestMethod"));
        assert!(ps_curl.contains("$env:FLYX_KEY"));
        assert!(ps_curl.contains("/v1/chat/completions"));

        let sh_curl = build_client_snippet(
            ClientSnippet::OpenAiCurl,
            origin,
            model,
            32768,
            true,
            ShellKind::Bash,
        );
        assert!(sh_curl.contains("curl "));
        assert!(sh_curl.contains("$FLYX_KEY"));
        assert!(sh_curl.contains("/v1/chat/completions"));

        // Responses & Anthropic curl endpoints
        let resp_sh = build_client_snippet(
            ClientSnippet::ResponsesCurl,
            origin,
            model,
            32768,
            false,
            ShellKind::Bash,
        );
        assert!(resp_sh.contains("/v1/responses"));

        let anth_ps = build_client_snippet(
            ClientSnippet::AnthropicCurl,
            origin,
            model,
            32768,
            true,
            ShellKind::PowerShell,
        );
        assert!(anth_ps.contains("/v1/messages"));
        assert!(anth_ps.contains("x-api-key"));
        assert!(anth_ps.contains("$env:FLYX_KEY"));

        // SDK & editor snippets
        let py = build_client_snippet(
            ClientSnippet::OpenAiPython,
            origin,
            model,
            32768,
            true,
            ShellKind::Bash,
        );
        assert!(py.contains("from openai import OpenAI"));
        assert!(py.contains("os.environ[\"FLYX_KEY\"]"));

        let node = build_client_snippet(
            ClientSnippet::OpenAiNode,
            origin,
            model,
            32768,
            false,
            ShellKind::Bash,
        );
        assert!(node.contains("import OpenAI from \"openai\""));
        assert!(node.contains("http://127.0.0.1:8080/v1"));

        let cont = build_client_snippet(
            ClientSnippet::Continue,
            origin,
            model,
            65536,
            true,
            ShellKind::Bash,
        );
        assert!(cont.contains("secrets.FLYX_KEY"));
        assert!(cont.contains("contextLength: 65536"));
        assert!(cont.contains("name: \"Qwen3-32B:Q4_K_M\""));
        assert!(cont.contains("apiBase: \"http://127.0.0.1:8080/v1\""));

        let cont_tricky = build_client_snippet(
            ClientSnippet::Continue,
            "http://127.0.0.1:8080/a\"b",
            "org/model: \"v1\"\ninjected: true",
            32768,
            false,
            ShellKind::Bash,
        );
        assert!(cont_tricky.contains(r#"name: "org/model: \"v1\"\ninjected: true""#));
        assert!(cont_tricky.contains(r#"apiBase: "http://127.0.0.1:8080/a\"b/v1""#));
    }

    #[test]
    fn safely_shell_quotes_special_characters_and_parses_tx_html() {
        let model_with_quote = "org/it's a model";
        let ps_claude = build_client_snippet(
            ClientSnippet::ClaudeCode,
            "http://192.168.1.5:8080",
            model_with_quote,
            32768,
            false,
            ShellKind::PowerShell,
        );
        // PowerShell doubles single quotes inside single-quoted literals
        assert!(ps_claude.contains("'org/it''s a model'"));

        let sh_claude = build_client_snippet(
            ClientSnippet::ClaudeCode,
            "http://192.168.1.5:8080",
            model_with_quote,
            32768,
            false,
            ShellKind::Bash,
        );
        // POSIX escapes single quotes as '\''
        assert!(sh_claude.contains("it'\\''s a model"));

        let tel_ps = build_telemetry_snippet("http://127.0.0.1:8080", true, ShellKind::PowerShell);
        assert!(tel_ps.contains("Invoke-RestMethod"));
        assert!(tel_ps.contains("$env:FLYX_KEY"));

        let tel_sh = build_telemetry_snippet("http://127.0.0.1:8080", true, ShellKind::Bash);
        assert!(tel_sh.contains("curl -s "));
        assert!(tel_sh.contains("$FLYX_KEY"));

        let segs = parse_tx_segments(
            "Open <a href=\"#requests\">Requests</a> and pass <code>--kv-disk</code>.",
        );
        assert_eq!(
            segs,
            vec![
                HtmlSegment::Text("Open ".to_owned()),
                HtmlSegment::Link {
                    label: "Requests".to_owned(),
                    href: "#requests".to_owned()
                },
                HtmlSegment::Text(" and pass ".to_owned()),
                HtmlSegment::Code("--kv-disk".to_owned()),
                HtmlSegment::Text(".".to_owned()),
            ]
        );
    }
}
