# Chat templates the tests render

Real templates, as the model repositories ship them (Apache-2.0: Alibaba
Cloud / the Qwen team, OpenBMB, OpenAI), so the template tests run without
downloading a model:

| file | from | chat format (models/formats) |
|---|---|---|
| `qwen3.5.jinja` | Qwen/Qwen3.5-4B, `chat_template.jinja` (sha256 a4aee8af...) | `qwen35` (its own renderer; XML tool calls) |
| `qwen3.jinja` | Qwen/Qwen3-4B, `tokenizer_config.json` → `chat_template` | `hermes` (JSON tool calls) |
| `minicpm5.jinja` | openbmb/MiniCPM5-1B, `chat_template.jinja` (sha256 7451a05c...) | `plain` (its `<function name=...>` calls are not read: tools refused) |
| `qwen4.jinja` | unsloth/Qwen4-35B-A3B-GGUF at `85a51187`, the GGUFs' `tokenizer.chat_template` (sha256 50383841...) | `qwen3_coder` (the Jinja engine renders it; XML tool calls) |
| `gpt-oss.jinja` | openai/gpt-oss-120b at `b5c939de`, `chat_template.jinja` (sha256 a4c9919c...) | `harmony` (the Jinja engine renders it; replies read as harmony's channels) |

`tests/e2e/make_tiny.py` renders the conversations of `chat_cases.py` with
each of them but `gpt-oss.jinja` through transformers (`apply_chat_template`),
and `chat_test` renders the same with the engine.  `gpt-oss.jinja` reads an
assistant turn's thinking as `thinking`, which transformers hands it only where
the messages carry it: `chat_test` checks what the engine gives it (a call's
turn renders its thinking as the analysis before the call).
