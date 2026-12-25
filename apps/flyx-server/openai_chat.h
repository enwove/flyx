// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared OpenAI chat request prompt parser and logprobs JSON formatters used by /v1/chat/completions,
// /v1/completions, /v1/activations, and /v1/score.
#pragma once

#include <string>
#include <string_view>

#include "apps/flyx-server/server.h"

namespace flyx::server {

bool parse_openai_chat_prompt(Server* s, const ojson& body, Request* in, std::string* err);

// Lossy UTF-8 string conversion (invalid byte sequences replaced with U+FFFD) and unsigned byte array for logprobs.
std::string utf8_lossy(std::string_view raw);
ojson token_bytes_json(std::string_view raw);
ojson format_token_logprob_json(const Tokenizer& tok, const TokenLogprobEntry& entry, bool include_id);

}  // namespace flyx::server
