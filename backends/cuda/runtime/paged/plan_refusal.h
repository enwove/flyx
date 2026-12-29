// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How the paged runtime refuses a plan it cannot run.
#pragma once

#include <concepts>
#include <string>

namespace flyx::cuda::paged {

namespace refusal {
inline void append(std::string& out, const std::string& part) { out += part; }
inline void append(std::string& out, const char* part) { out += part; }
inline void append(std::string& out, std::integral auto part) { out += std::to_string(part); }
}  // namespace refusal

// Throws an Error that says which plan was refused and why, its parts put together only now.
template <class Error, class... Parts>
[[noreturn]] void refuse_plan(const Parts&... parts) {
  std::string message = "paged PagedRuntime::load_plan: ";
  (refusal::append(message, parts), ...);
  throw Error(message);
}

}  // namespace flyx::cuda::paged
