// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace flyx {
struct Request;

namespace bench {

struct Server {
  std::string url, api = "flyx";
  int warmup = 0, repeat = 1;
};

// Only the token IDs of each prepared input cross the wire. No local engine or tokenizer.
nlohmann::json measure(const Server& server, const std::vector<Request>& prompts, int output_tokens);

}  // namespace bench
}  // namespace flyx
