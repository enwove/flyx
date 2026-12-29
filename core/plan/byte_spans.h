// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Sets of an object's bytes, as spans sorted and apart: each starts past the end of the one before it.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace flyx::plan {

using ByteSpan = std::pair<uint64_t, uint64_t>;  // [begin, end)
using ByteSpans = std::vector<ByteSpan>;

// Adds [begin, end) to the set (nothing where begin >= end).
void add_span(ByteSpans& spans, uint64_t begin, uint64_t end);
// Adds the bytes of [begin, end) that `without` does not hold.
void add_span_outside(ByteSpans& spans, uint64_t begin, uint64_t end, const ByteSpans& without);
// The bytes of `spans` that `without` does not hold.
ByteSpans spans_outside(const ByteSpans& spans, const ByteSpans& without);

}  // namespace flyx::plan
