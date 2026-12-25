// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared OpenAI chat request prompt parser used by /v1/chat/completions and /v1/activations so both endpoints
// render identical chat prompts (messages, tools, tool_choice, chat_template_kwargs, enable_thinking,
// reasoning_effort).
#pragma once

#include <string>

#include "apps/flyx-server/server.h"

namespace flyx::server {

bool parse_openai_chat_prompt(Server* s, const ojson& body, Request* in, std::string* err);

}  // namespace flyx::server
