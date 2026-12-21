// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A small template of Mistral's NemoChonk prompt (Tekken v15), written for the tests: <s>, system prompts, the tools
// and the model settings (the reasoning effort: low, high or max, high unless told; any other raises) before the
// first user turn, user turns in [INST], assistant turns with their thinking in [THINK] and their calls as
// [TOOL_CALLS]NAME[ARGS]{..} before </s>, tool results in [TOOL_RESULTS], a run of them in the order of the calls they
// answer whatever order they came in, those that answer none of them last; an image of a user turn or a result is
// [IMG].  It has no generation prompt and reads no enable_thinking, as NemoChonk's own template; the model files carry
// that one (the real-model checks render it).
#pragma once

namespace flyx::test {

inline constexpr const char* kMistralTemplate = R"jinja(
{%- macro written(content) -%}
  {%- if content is string -%}
    {{- content -}}
  {%- else -%}
    {%- for part in content -%}
      {%- if part.type == 'image' -%}
        {{- '[IMG]' -}}
      {%- else -%}
        {{- part.text -}}
      {%- endif -%}
    {%- endfor -%}
  {%- endif -%}
{%- endmacro -%}
{{- bos_token -}}
{%- set effort = reasoning_effort if reasoning_effort is defined and reasoning_effort else 'high' -%}
{%- if effort != 'low' and effort != 'high' and effort != 'max' -%}
  {{- raise_exception('this model has no reasoning effort ' + effort) -}}
{%- endif -%}
{%- set ns = namespace(settings_written=false, call_ids=[], results=[]) -%}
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
    {{- '[INST]' + written(message.content) + '[/INST]' -}}
  {%- elif message.role == 'assistant' -%}
    {%- if message.reasoning_content -%}
      {{- '[THINK]' + message.reasoning_content + '[/THINK]' -}}
    {%- endif -%}
    {%- if message.content -%}
      {{- message.content -}}
    {%- endif -%}
    {%- set ns.call_ids = [] -%}
    {%- for call in message.tool_calls or [] -%}
      {{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' + (call.function.arguments | tojson) -}}
      {%- set ns.call_ids = ns.call_ids + [call.id or ''] -%}
    {%- endfor -%}
    {{- eos_token -}}
  {%- elif message.role == 'tool' -%}
    {%- set ns.results = ns.results + [message] -%}
    {%- if loop.last or messages[loop.index].role != 'tool' -%}
      {%- for id in ns.call_ids if id -%}
        {%- for result in ns.results if result.tool_call_id == id -%}
          {{- '[TOOL_RESULTS]' + written(result.content) + '[/TOOL_RESULTS]' -}}
        {%- endfor -%}
      {%- endfor -%}
      {%- for result in ns.results if not result.tool_call_id or result.tool_call_id not in ns.call_ids -%}
        {{- '[TOOL_RESULTS]' + written(result.content) + '[/TOOL_RESULTS]' -}}
      {%- endfor -%}
      {%- set ns.results = [] -%}
    {%- endif -%}
  {%- endif -%}
{%- endfor -%}
)jinja";

}  // namespace flyx::test
