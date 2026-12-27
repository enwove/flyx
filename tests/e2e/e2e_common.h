// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Small shared helpers for end-to-end test executables under tests/e2e/.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "tests/common/check.h"

namespace flyx::test {

// Compare two generated token sequences and report the first diverging index on mismatch.
inline bool same_tokens(const std::vector<int32_t>& got, const std::vector<int32_t>& want) {
  if (got == want) return true;
  size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
  std::printf("  (tokens diverge at %zu: got len %zu val %d vs want len %zu val %d)\n", i, got.size(),
              i < got.size() ? got[i] : -1, want.size(), i < want.size() ? want[i] : -1);
  return false;
}

// Throw a formatted runtime_error naming the repo-relative source location when `ok` is false.  The message is taken
// by reference: it is often the error string that `ok`'s own call writes (require(e.load(file, opt, &err), err)), and
// arguments may be evaluated right to left.
template <class Text>
inline void require(bool ok, const Text& message,
                    std::source_location where = std::source_location::current()) {
  if (!ok)
    throw std::runtime_error(std::string(repo_path(where.file_name())) + ":" + std::to_string(where.line()) + ": " +
                             std::string(message));
}

// Fail fast with a repo-relative source location when `ok` is false (the message by reference, as above).
template <class Text>
inline void require_or_exit(bool ok, const Text& message,
                            std::source_location where = std::source_location::current()) {
  if (!ok) {
    const std::string_view file = repo_path(where.file_name()), text = message;
    std::fprintf(stderr, "FAIL [%.*s:%u]: %.*s\n", int(file.size()), file.data(), unsigned(where.line()),
                 int(text.size()), text.data());
    std::exit(1);
  }
}

}  // namespace flyx::test
