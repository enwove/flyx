// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Tool calls as models write them, one body (what stands between <tool_call>
// and </tool_call>) at a time.  Shared by the chat formats that use them:
//   XML  (Qwen3.5, Qwen3-Coder):  <function=NAME><parameter=P>VALUE</parameter>...</function>
//   JSON (Qwen3, Qwen2.5):        {"name": NAME, "arguments": {...}}
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/chat.h"

namespace flyx::models::formats {

using interfaces::ojson;
using interfaces::OutputEvent;
using interfaces::ToolCall;

// Incrementally parses one tool-call body (what stands between <tool_call> and </tool_call>)
// as tokens arrive: emits kToolCallStart once the function name is known, kToolCallDelta for
// JSON argument fragments, and kToolCall when finished.  If finish() returns false, nothing
// was emitted (started() is false), so the caller can show the raw bytes as content.
class CallStream {
 public:
  virtual ~CallStream() = default;
  virtual bool started() const = 0;
  virtual void feed(std::string_view chunk, std::vector<OutputEvent>* out) = 0;
  virtual bool finish(std::vector<OutputEvent>* out) = 0;
};

// How a call is written: a call to NAME is
//   begin_prefix NAME begin_suffix ARGUMENTS end
// with ARGUMENTS in XGrammar's JSON-schema `style`; free text turns into a
// call at `trigger`.
struct CallSyntax {
  const char* begin_prefix;
  const char* begin_suffix;
  const char* end;
  const char* trigger;
  const char* style;
};
extern const CallSyntax kXmlCallSyntax;   // <tool_call>\n<function=NAME>\n<parameter=P>\nV\n</parameter>\n</function>\n</tool_call>
extern const CallSyntax kJsonCallSyntax;  // <tool_call>\n{"name": NAME, "arguments": {...}}\n</tool_call>

// Opens the streaming parser of the bodies written as `calls`: kXmlCallSyntax or kJsonCallSyntax.
// XML: parameter values are text; each is typed by the tool's JSON schema (integer, number, boolean, object, ... as
// JSON or Python's True/False/None), strings stay strings.
std::unique_ptr<CallStream> open_call_stream(const CallSyntax& calls, const std::vector<ojson>* tools);

// Returns the function descriptor object inside an OpenAI/Anthropic tool definition, or nullptr.
inline const ojson* function_of(const ojson& tool) {
  if (!tool.is_object()) return nullptr;
  if (tool.contains("function") && tool["function"].is_object()) return &tool["function"];
  return tool.contains("name") && tool["name"].is_string() ? &tool : nullptr;
}

// These read one whole call body; false if it is not a well-formed call (shown as text then).
// JSON: arguments as an object, or as an object written as JSON text.
bool read_json_call(const std::string& body, const std::vector<ojson>* tools, ToolCall* out);
// Muse Glimmer's atem block: <atem:invoke name="NAME"><atem:parameter name="P">VALUE</atem:parameter>...</atem:invoke>,
// the names with the XML escapes the template writes them with; a value exactly as written (strings keep their
// whitespace), typed by the tool's JSON schema as an XML call's.
bool read_atem_call(const std::string& body, const std::vector<ojson>* tools, ToolCall* out);

}  // namespace flyx::models::formats
