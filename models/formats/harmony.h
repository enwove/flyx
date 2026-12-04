// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// OpenAI's harmony chat format (gpt-oss): a reply is one or more messages, each
// [<|start|>assistant][<|channel|>CHANNEL][ to=RECIPIENT][<|constrain|>TYPE]<|message|>BODY<|end|>
// (the last one ending <|return|>, or <|call|> for a tool call): the analysis channel is its thinking, final and
// commentary without a recipient its text, a message to functions.NAME a call of that tool with the JSON body as its
// arguments.  The template renders the prompt (its Jinja, from the model file); this reads the replies.
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/chat.h"

namespace flyx::models::formats {

bool is_harmony_template(std::string_view source);

// Whether a generation prompt leaves an analysis message open, one with no recipient (interfaces::Chat::
// opens_reasoning).  gpt-oss's own template ends it at "<|start|>assistant": the reply writes the rest of its first
// message's header itself.
bool harmony_opens_reasoning(std::string_view generation_prompt);

// in_reasoning: the prompt left an analysis message open (harmony_opens_reasoning), the reply starts in its body.
std::unique_ptr<interfaces::OutputParser> make_harmony_parser(bool in_reasoning,
                                                              const std::vector<interfaces::ojson>* tools);

// A reply's thinking as a thinking budget counts and ends it (interfaces::Chat::thinking_markers): an analysis message
// with no recipient, from its header "<|start|>assistant<|channel|>analysis<|message|>" (the generation prompt's
// <|start|>assistant begins the first one's) to its <|end|>.  The reply's next message is the model's.
void harmony_thinking_markers(std::string* open, std::string* close);

// What a spent budget refuses (interfaces::Chat::spent_budget), so that after it the reply is its final message or a
// tool call, on the reply's text as the parser reads it: a header's channel word, as it is typed, only a beginning of
// final or, where the request offers tools (calls), of commentary, and ended only as all of one; a message header may
// end (<|message|>, or a token whose text begins to spell it) only where the parser reads it as the final channel's
// message or as a call, a recipient functions.NAME in its role or after its channel
// ("<|start|>assistant to=functions.NAME<|channel|>commentary json<|message|>",
// "<|start|>assistant<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>"), and nothing that would
// leave a header unable to end so (commentary's recipient only functions.'s beginning until it is a function's); and
// until the reply's first message since the close has begun, no end of the reply (a stop token: <|return|>, <|call|>,
// <|endoftext|>; SpentBudget::may_stop).  A header's other text, <|end|> among it, and a message's text are free.
const interfaces::SpentBudget* harmony_spent_budget(bool calls);

// The control tokens a reply is written with, by their text (interfaces::Chat::reply_tokens).  <|return|> and
// <|call|> end the reply (harmony_stop_tokens), and are not among them.
std::vector<std::string> harmony_reply_tokens();

// The control tokens that end a reply, by their text (interfaces::Chat::stop_tokens): <|return|> after the final
// message, <|call|> after a tool call.
std::vector<std::string> harmony_stop_tokens();

}  // namespace flyx::models::formats
