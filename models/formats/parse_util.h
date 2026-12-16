// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Small streaming-parser helpers shared across models/formats/*.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/chat.h"

namespace flyx::models::formats {

inline std::string dump_safe(const interfaces::ojson& j) {
  return j.dump(-1, ' ', false, interfaces::ojson::error_handler_t::replace);
}

// Length of the longest tail of `s` that is a proper prefix of `tag`.
inline size_t partial_tail(std::string_view s, std::string_view tag) {
  for (size_t l = std::min(s.size(), tag.size() - 1); l > 0; --l)
    if (s.substr(s.size() - l) == tag.substr(0, l)) return l;
  return 0;
}

inline size_t max_partial_tail(std::string_view s, std::initializer_list<std::string_view> tags) {
  size_t best = 0;
  for (std::string_view t : tags) best = std::max(best, partial_tail(s, t));
  return best;
}

inline void push_text(std::vector<interfaces::OutputEvent>* ev, interfaces::OutputEvent::Kind k, std::string_view s) {
  if (s.empty()) return;
  if (!ev->empty() && ev->back().kind == k) ev->back().text.append(s);
  else ev->push_back({k, std::string(s), {}});
}

inline void emit_tool_call(std::vector<interfaces::OutputEvent>* ev, interfaces::ToolCall tc) {
  interfaces::ToolCall start;
  start.name = tc.name;
  ev->push_back({interfaces::OutputEvent::kToolCallStart, {}, std::move(start)});
  const std::string args = dump_safe(tc.arguments);
  if (!args.empty()) ev->push_back({interfaces::OutputEvent::kToolCallDelta, args, {}});
  ev->push_back({interfaces::OutputEvent::kToolCall, {}, std::move(tc)});
}

}  // namespace flyx::models::formats
