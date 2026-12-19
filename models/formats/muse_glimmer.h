// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Muse Glimmer's chat format: a reply is one or more messages, each
// [<|start|>]assistant to=RECIPIENT<|message|>BODY<|eom|>, the last one ending <|eot|> (a stop token) where the turn
// ends: a message to self is its thinking, to commentary (updates on the way) or user (the answer) its text, and one
// to a tool a call of it, the body an atem block (<atem:function_calls><atem:invoke name="NAME"><atem:parameter
// name="P">V</atem:parameter>...</atem:invoke></atem:function_calls>), one call a message.  The template renders the
// prompt (its Jinja, from the model file); this reads the replies.
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/chat.h"

namespace flyx::models::formats {

bool is_muse_glimmer_template(std::string_view source);

// Whether a generation prompt leaves a message to self open (interfaces::Chat::opens_reasoning).  The model's own
// template ends it at "<|start|>assistant": the reply writes its first message's header itself.
bool muse_glimmer_opens_reasoning(std::string_view generation_prompt);

// in_reasoning: the prompt left a message to self open, the reply starts in its body.
std::unique_ptr<interfaces::OutputParser> make_muse_glimmer_parser(bool in_reasoning,
                                                                   const std::vector<interfaces::ojson>* tools);

// A reply's thinking as a thinking budget counts and ends it (interfaces::Chat::thinking_markers): a message to self,
// from its header "<|start|>assistant to=self<|message|>" (the generation prompt's <|start|>assistant begins the
// first one's) to its <|eom|>.  A message to self the reply begins after a spent budget is closed at once.
void muse_glimmer_thinking_markers(std::string* open, std::string* close);

// The control tokens a reply is written with, by their text (interfaces::Chat::reply_tokens).  <|eot|> ends the
// reply (the model file's stop token), and is not among them.
std::vector<std::string> muse_glimmer_reply_tokens();

}  // namespace flyx::models::formats
