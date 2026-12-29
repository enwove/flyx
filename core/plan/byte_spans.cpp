// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/byte_spans.h"

#include <algorithm>

namespace flyx::plan {

// One splice in place: the list that sorting every span and merging each into the last (start <= its end) gives.
void add_span(ByteSpans& spans, uint64_t begin, uint64_t end) {
  if (begin >= end) return;
  if (spans.empty() || begin > spans.back().second) {
    spans.push_back({begin, end});
    return;
  }
  // The first span ending at or past `begin`: those before it end before `begin` and stay apart.
  const auto lo = std::lower_bound(spans.begin(), spans.end(), begin,
                                   [](const ByteSpan& x, uint64_t v) { return x.second < v; });
  auto hi = lo;
  for (; hi != spans.end() && hi->first <= end; ++hi) {
    begin = std::min(begin, hi->first);
    end = std::max(end, hi->second);
  }
  if (lo == hi) {
    spans.insert(lo, {begin, end});
  } else {
    *lo = {begin, end};
    spans.erase(lo + 1, hi);
  }
}

void add_span_outside(ByteSpans& spans, uint64_t begin, uint64_t end, const ByteSpans& without) {
  for (const ByteSpan& w : without) {
    if (w.second <= begin) continue;
    if (w.first >= end) break;
    add_span(spans, begin, w.first);
    begin = std::max(begin, w.second);
  }
  add_span(spans, begin, end);
}

ByteSpans spans_outside(const ByteSpans& spans, const ByteSpans& without) {
  ByteSpans out;
  for (const ByteSpan& s : spans) add_span_outside(out, s.first, s.second, without);
  return out;
}

}  // namespace flyx::plan
