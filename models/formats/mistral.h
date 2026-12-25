// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Mistral's chat format (NemoChonk's, Tekken v15): a reply is
//   [[THINK]REASONING[/THINK]] TEXT [[TOOL_CALLS]NAME[ARGS]ARGUMENTS]...
// ended by </s> (the model file's eos), the marks control tokens of its vocabulary.  ARGUMENTS is one JSON value with
// no mark after it: a call ends where its value closes, and the next one follows with nothing between.  The model opens
// its thinking itself (the template writes no generation prompt); a call may end a thought left open.  The template
// renders the prompt (its Jinja, from the model file); this reads the replies and constrains them.
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/chat.h"
#include "models/formats/tags.h"

namespace flyx::models::formats {

// The template by its marks: [TOOL_CALLS], [ARGS], [THINK], [/THINK], [SYSTEM_PROMPT] and [MODEL_SETTINGS], and no
// [CALL_ID] (the mark of an earlier Mistral format, whose calls carry ids).
bool is_mistral_template(std::string_view source);

// in_reasoning: the prompt ends inside an open thought (its template never leaves one open).
std::unique_ptr<interfaces::OutputParser> make_mistral_parser(bool in_reasoning,
                                                              const std::vector<interfaces::ojson>* tools);

// Its tag syntax: thinking between [THINK] and [/THINK] with nothing after it, a call [TOOL_CALLS]NAME[ARGS] and its
// JSON arguments, calls back to back (reply grammars; make_mistral_parser reads the replies).
extern const TagSyntax kMistralSyntax;

// The marks a reply is written with, by their text (interfaces::Chat::reply_tokens): [THINK], [/THINK], [TOOL_CALLS]
// and [ARGS], control tokens of its vocabulary that a reply grammar takes as their tokens.
std::vector<std::string> mistral_reply_tokens();

// The template's reasoning_effort for a request that turns thinking off: it has no level that does (low, high or max;
// high unless told), so the least of them rather than its default.
inline constexpr const char* kMistralThinkingOffEffort = "low";

}  // namespace flyx::models::formats
