// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The API examples: one call, in one language, for the server's address and model. A key is read from
//! `FLYX_KEY`, never written into the text.

use crate::components::agent_setup::Served;
use crate::format::{json_quote, ps_arg, ps_quote, sh_arg, sh_quote};
use crate::state::{ExampleCall, ExampleLanguage, ShellKind};

pub const LANGUAGES: [(ExampleLanguage, &str); 4] = [
    (ExampleLanguage::PowerShell, "PowerShell"),
    (ExampleLanguage::Curl, "curl"),
    (ExampleLanguage::Python, "Python"),
    (ExampleLanguage::JavaScript, "JavaScript"),
];

pub fn path(call: ExampleCall) -> &'static str {
    match call {
        ExampleCall::Chat | ExampleCall::ChatStream => "/v1/chat/completions",
        ExampleCall::Responses => "/v1/responses",
        ExampleCall::Messages => "/v1/messages",
    }
}

/// What the example needs installed, if anything.
pub fn install(language: ExampleLanguage, call: ExampleCall) -> Option<&'static str> {
    let anthropic = call == ExampleCall::Messages;
    match language {
        ExampleLanguage::PowerShell | ExampleLanguage::Curl => None,
        ExampleLanguage::Python if anthropic => Some("pip install anthropic"),
        ExampleLanguage::Python => Some("pip install openai"),
        ExampleLanguage::JavaScript if anthropic => Some("npm install @anthropic-ai/sdk"),
        ExampleLanguage::JavaScript => Some("npm install openai"),
    }
}

pub fn example(served: &Served, language: ExampleLanguage, call: ExampleCall) -> String {
    match language {
        ExampleLanguage::PowerShell => powershell(served, call),
        ExampleLanguage::Curl => curl(served, call),
        ExampleLanguage::Python => python(served, call),
        ExampleLanguage::JavaScript => javascript(served, call),
    }
}

fn body(served: &Served, call: ExampleCall) -> String {
    let messages = "\"messages\": [
    {
      \"role\": \"user\",
      \"content\": \"Hello\"
    }
  ]";
    let fields = match call {
        ExampleCall::Chat => format!(
            "{messages},
  \"chat_template_kwargs\": {{
    \"enable_thinking\": false
  }}"
        ),
        ExampleCall::ChatStream => format!(
            "{messages},
  \"stream\": true,
  \"stream_options\": {{
    \"include_usage\": true
  }}"
        ),
        ExampleCall::Responses => "\"input\": \"Hello\",
  \"reasoning\": {
    \"effort\": \"none\"
  }"
        .to_owned(),
        ExampleCall::Messages => format!("\"max_tokens\": 1024,\n  {messages}"),
    };
    format!("{{\n  \"model\": {},\n  {fields}\n}}", json_quote(served.model()))
}

fn powershell(served: &Served, call: ExampleCall) -> String {
    let url = format!("{}{}", served.origin, path(call));
    let body = ps_quote(&body(served, call));
    if call == ExampleCall::ChatStream {
        // Invoke-RestMethod gives a reply only once it is whole.
        let auth = if served.keyed { " `\n  -H \"Authorization: Bearer $env:FLYX_KEY\"" } else { "" };
        return format!(
            "$flyxBody = {body}
$flyxBody | curl.exe -N {}{auth} `
  -H 'Content-Type: application/json' --data-binary '@-'",
            ps_arg(&url)
        );
    }
    let headers = match (call, served.keyed) {
        (ExampleCall::Messages, true) => {
            "\n  Headers = @{ 'x-api-key' = $env:FLYX_KEY; 'anthropic-version' = '2023-06-01' }"
        }
        (ExampleCall::Messages, false) => "\n  Headers = @{ 'anthropic-version' = '2023-06-01' }",
        (_, true) => "\n  Headers = @{ Authorization = \"Bearer $env:FLYX_KEY\" }",
        (_, false) => "",
    };
    let text = match call {
        ExampleCall::Responses => "output.content.text",
        ExampleCall::Messages => "content.text",
        _ => "choices[0].message.content",
    };
    format!(
        "$flyxBody = {body}
$flyxRequest = @{{
  Method = 'Post'
  Uri = {}
  ContentType = 'application/json; charset=utf-8'{headers}
  Body = [Text.Encoding]::UTF8.GetBytes($flyxBody)
}}
(Invoke-RestMethod @flyxRequest).{text}",
        ps_quote(&url)
    )
}

fn curl(served: &Served, call: ExampleCall) -> String {
    let url = sh_quote(&format!("{}{}", served.origin, path(call)));
    let options = if call == ExampleCall::ChatStream { "-N " } else { "" };
    let headers = match (call, served.keyed) {
        (ExampleCall::Messages, true) => {
            " \\\n  -H \"x-api-key: $FLYX_KEY\" \\\n  -H \"anthropic-version: 2023-06-01\""
        }
        (ExampleCall::Messages, false) => " \\\n  -H \"anthropic-version: 2023-06-01\"",
        (_, true) => " \\\n  -H \"Authorization: Bearer $FLYX_KEY\"",
        (_, false) => "",
    };
    format!(
        "curl {options}{url}{headers} \\
  -H \"Content-Type: application/json\" --data-binary @- <<'JSON'
{}
JSON",
        body(served, call)
    )
}

fn python(served: &Served, call: ExampleCall) -> String {
    let (import, key) = if served.keyed {
        ("import os\n", "os.environ[\"FLYX_KEY\"]")
    } else {
        ("", "\"flyx\"")
    };
    let model = json_quote(served.model());
    if call == ExampleCall::Messages {
        return format!(
            "{import}import anthropic

client = anthropic.Anthropic(base_url={}, api_key={key})
msg = client.messages.create(
    model={model},
    max_tokens=1024,
    messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}],
)
for block in msg.content:
    if block.type == \"text\":
        print(block.text)",
            json_quote(&served.origin)
        );
    }
    let request = match call {
        ExampleCall::ChatStream => format!(
            "stream = client.chat.completions.create(
    model={model},
    messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}],
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or \"\", end=\"\", flush=True)"
        ),
        ExampleCall::Responses => format!(
            "reply = client.responses.create(model={model}, input=\"Hello\")
print(reply.output_text)"
        ),
        _ => format!(
            "reply = client.chat.completions.create(
    model={model},
    messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}],
)
print(reply.choices[0].message.content)"
        ),
    };
    format!(
        "{import}from openai import OpenAI

client = OpenAI(base_url={}, api_key={key})
{request}",
        json_quote(&served.openai_base())
    )
}

fn javascript(served: &Served, call: ExampleCall) -> String {
    let key = if served.keyed { "process.env.FLYX_KEY" } else { "\"flyx\"" };
    let model = json_quote(served.model());
    let messages = "messages: [{ role: \"user\", content: \"Hello\" }],";
    let (class, package, base) = match call {
        ExampleCall::Messages => ("Anthropic", "@anthropic-ai/sdk", served.origin.clone()),
        _ => ("OpenAI", "openai", served.openai_base()),
    };
    let request = match call {
        ExampleCall::Chat => format!(
            "const reply = await client.chat.completions.create({{
  model: {model},
  {messages}
}});
console.log(reply.choices[0].message.content);"
        ),
        ExampleCall::ChatStream => format!(
            "const stream = await client.chat.completions.create({{
  model: {model},
  {messages}
  stream: true,
}});
for await (const chunk of stream) {{
  process.stdout.write(chunk.choices[0]?.delta?.content ?? \"\");
}}"
        ),
        ExampleCall::Responses => format!(
            "const reply = await client.responses.create({{ model: {model}, input: \"Hello\" }});
console.log(reply.output_text);"
        ),
        ExampleCall::Messages => format!(
            "const msg = await client.messages.create({{
  model: {model},
  max_tokens: 1024,
  {messages}
}});
for (const block of msg.content) {{
  if (block.type === \"text\") console.log(block.text);
}}"
        ),
    };
    format!(
        "import {class} from \"{package}\";

const client = new {class}({{
  baseURL: {},
  apiKey: {key},
}});

{request}",
        json_quote(&base)
    )
}

/// Reads the telemetry once, then draws it in the terminal.
pub fn telemetry(served: &Served, shell: ShellKind) -> String {
    let origin = &served.origin;
    let url = format!("{origin}/v1/telemetry");
    match shell {
        ShellKind::PowerShell => {
            let (auth, key) = if served.keyed {
                (" -Headers @{ Authorization = \"Bearer $env:FLYX_KEY\" }", " --key $env:FLYX_KEY")
            } else {
                ("", "")
            };
            format!("Invoke-RestMethod {}{auth}\nflyx monitor {}{key}", ps_arg(&url), ps_arg(origin))
        }
        ShellKind::Bash => {
            let (auth, key) = if served.keyed {
                (" -H \"Authorization: Bearer $FLYX_KEY\"", " --key \"$FLYX_KEY\"")
            } else {
                ("", "")
            };
            format!("curl -s {}{auth}\nflyx monitor {}{key}", sh_arg(&url), sh_arg(origin))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const CALLS: [ExampleCall; 4] = [
        ExampleCall::Chat,
        ExampleCall::ChatStream,
        ExampleCall::Responses,
        ExampleCall::Messages,
    ];

    fn served(keyed: bool) -> Served {
        Served {
            origin: "http://192.168.1.5:8080".to_owned(),
            model: Some("org/it's \"q\"".to_owned()),
            context: 32768,
            keyed,
            ready: true,
        }
    }

    #[test]
    fn every_example_calls_the_model_at_its_address() {
        for (language, name) in LANGUAGES {
            for call in CALLS {
                let text = example(&served(false), language, call);
                let model = if language == ExampleLanguage::PowerShell {
                    r#""org/it''s \"q\"""#
                } else {
                    r#""org/it's \"q\"""#
                };
                assert!(text.contains(model), "{name}: {text}");
                assert!(!text.contains("FLYX_KEY"), "{name}: {text}");
                // The SDKs add the path; Anthropic's adds the version too.
                let address = match (language, call) {
                    (ExampleLanguage::PowerShell | ExampleLanguage::Curl, _) => {
                        format!("http://192.168.1.5:8080{}", path(call))
                    }
                    (_, ExampleCall::Messages) => "\"http://192.168.1.5:8080\"".to_owned(),
                    _ => "\"http://192.168.1.5:8080/v1\"".to_owned(),
                };
                assert!(text.contains(&address), "{name}: {text}");
                let keyed = example(&served(true), language, call);
                assert!(keyed.contains("FLYX_KEY"), "{name}: {keyed}");
            }
        }
    }

    #[test]
    fn request_bodies_are_json() {
        for call in CALLS {
            let body: Value = serde_json::from_str(&body(&served(false), call)).unwrap();
            assert_eq!(body["model"], "org/it's \"q\"");
            assert_eq!(body["stream"] == true, call == ExampleCall::ChatStream);
            assert_eq!(body["input"].is_string(), call == ExampleCall::Responses);
            assert_eq!(body["messages"].is_array(), call != ExampleCall::Responses);
        }
    }

    #[test]
    fn messages_take_anthropic_headers() {
        for language in [ExampleLanguage::PowerShell, ExampleLanguage::Curl] {
            let text = example(&served(true), language, ExampleCall::Messages);
            assert!(text.contains("anthropic-version") && text.contains("x-api-key"), "{text}");
            assert!(!text.contains("Authorization"), "{text}");
        }
    }

    #[test]
    fn telemetry_is_read_with_the_key() {
        let bash = telemetry(&served(true), ShellKind::Bash);
        assert!(bash.starts_with("curl -s http://192.168.1.5:8080/v1/telemetry -H "));
        assert!(bash.ends_with("\nflyx monitor http://192.168.1.5:8080 --key \"$FLYX_KEY\""));
        let powershell = telemetry(&served(true), ShellKind::PowerShell);
        assert!(powershell.starts_with("Invoke-RestMethod http://192.168.1.5:8080/v1/telemetry"));
        assert!(powershell.ends_with(" --key $env:FLYX_KEY"));
        assert!(!telemetry(&served(false), ShellKind::Bash).contains("KEY"));
    }
}
