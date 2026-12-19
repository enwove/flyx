// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A small template of Mistral's NemoChonk prompt (Tekken v15), written for the tests: <s>, system prompts, the tools
// and the model settings (the reasoning effort: low, high or max, high unless told; any other raises) before the
// first user turn, user turns in [INST], assistant turns with their thinking in [THINK] and their calls as
// [TOOL_CALLS]NAME[ARGS]{..} before </s>, tool results in [TOOL_RESULTS].  It has no generation prompt and reads no
// enable_thinking, as NemoChonk's own template; the model files carry that one (the real-model checks render it).
#pragma once

namespace flyx::test {

inline constexpr const char* kMistralTemplate = R"jinja(
{{- bos_token -}}
{%- set effort = reasoning_effort if reasoning_effort is defined and reasoning_effort else 'high' -%}
{%- if effort != 'low' and effort != 'high' and effort != 'max' -%}
  {{- raise_exception('this model has no reasoning effort ' + effort) -}}
{%- endif -%}
{%- set ns = namespace(settings_written=false) -%}
{%- for message in messages -%}
  {%- if message.role == 'system' -%}
    {{- '[SYSTEM_PROMPT]' + message.content + '[/SYSTEM_PROMPT]' -}}
  {%- elif message.role == 'user' -%}
    {%- if not ns.settings_written -%}
      {%- if tools -%}
        {{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' -}}
      {%- endif -%}
      {{- '[MODEL_SETTINGS]' + ({'reasoning_effort': effort} | tojson) + '[/MODEL_SETTINGS]' -}}
      {%- set ns.settings_written = true -%}
    {%- endif -%}
    {{- '[INST]' + message.content + '[/INST]' -}}
  {%- elif message.role == 'assistant' -%}
    {%- if message.reasoning_content -%}
      {{- '[THINK]' + message.reasoning_content + '[/THINK]' -}}
    {%- endif -%}
    {%- if message.content -%}
      {{- message.content -}}
    {%- endif -%}
    {%- for call in message.tool_calls or [] -%}
      {{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' + (call.function.arguments | tojson) -}}
    {%- endfor -%}
    {{- eos_token -}}
  {%- elif message.role == 'tool' -%}
    {{- '[TOOL_RESULTS]' + message.content + '[/TOOL_RESULTS]' -}}
  {%- endif -%}
{%- endfor -%}
)jinja";

}  // namespace flyx::test
