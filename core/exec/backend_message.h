// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the backend says of the call that just failed (flyx_backend_api::last_error, absent, null or empty where it
// says nothing).
#pragma once

#include <string>

#include "flyx/backend_abi.h"

namespace flyx::exec {

// The message, `otherwise` where there is none.
inline std::string backend_message(const flyx_backend_api* api, const char* otherwise) {
  const char* why = api->last_error ? api->last_error() : nullptr;
  return why && *why ? why : otherwise;
}

// `what`, with ": " and the message after it where there is one.
inline std::string with_backend_message(const flyx_backend_api* api, std::string what) {
  if (const std::string why = backend_message(api, ""); !why.empty()) what += ": " + why;
  return what;
}

}  // namespace flyx::exec
