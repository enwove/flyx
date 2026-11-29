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
// <|start|>assistant begins the first one's) to its <|end|>; after a close of the budget's, the final channel's header
// "<|start|>assistant<|channel|>final<|message|>", so that the reply answers next.
void harmony_thinking_markers(std::string* open, std::string* close, std::string* answer);

// The control tokens a reply is written with, by their text (interfaces::Chat::reply_tokens).  <|return|> and
// <|call|> end the reply (the model file's stop tokens), and are not among them.
std::vector<std::string> harmony_reply_tokens();

}  // namespace flyx::models::formats
