// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Exact span-overlap indexes for the paged runtime's CPU-side plan work (pure C++, no CUDA): "does any span overlap
// this one", "does any other object's span overlap this one" and "the latest step whose span overlaps this one", each
// in O(log n) per query instead of a scan over every span.
//
// Every index answers the callers' half-open test `item.lo < q_hi && q_lo < item.hi` (spans_overlap) exactly,
// including what that test says for empty or wrapped spans (lo >= hi): a scan over the items and an index give the
// same answer on any input (tests/backends/cuda/runtime/paged/span_overlap_test.cpp checks them against the scan).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

struct SpanRange {
  size_t lo = 0;
  size_t hi = 0;
};

inline bool spans_overlap(size_t a_lo, size_t a_hi, size_t b_lo, size_t b_hi) { return a_lo < b_hi && b_lo < a_hi; }

// "Does any item of a key overlap [q_lo, q_hi)?"  Items sit sorted by (key, lo) with the running maximum of hi inside
// each key's run: the items with lo < q_hi are a prefix of the run, and one of them overlaps exactly when the largest
// hi in that prefix exceeds q_lo.  No assumption on lo < hi.
template <class Key>
class KeyedSpanAnyIndex {
 public:
  struct Item {
    Key key{};
    size_t lo = 0;
    size_t hi = 0;
  };

  KeyedSpanAnyIndex() = default;
  explicit KeyedSpanAnyIndex(std::vector<Item> items) { build(std::move(items)); }

  void build(std::vector<Item> items) {
    items_ = std::move(items);
    std::sort(items_.begin(), items_.end(), [](const Item& a, const Item& b) {
      return a.key != b.key ? a.key < b.key : a.lo < b.lo;
    });
    max_hi_.resize(items_.size());
    for (size_t i = 0; i < items_.size(); ++i) {
      const bool run_start = (i == 0 || items_[i - 1].key != items_[i].key);
      max_hi_[i] = run_start ? items_[i].hi : std::max(max_hi_[i - 1], items_[i].hi);
    }
  }

  bool any(const Key& key, size_t q_lo, size_t q_hi) const {
    // First item at or past (key, q_hi): the items before it in key's run have lo < q_hi.
    auto end = std::lower_bound(items_.begin(), items_.end(), std::make_pair(key, q_hi),
                                [](const Item& it, const std::pair<Key, size_t>& k) {
                                  return it.key != k.first ? it.key < k.first : it.lo < k.second;
                                });
    if (end == items_.begin()) return false;
    const size_t last = size_t(end - items_.begin()) - 1u;
    if (!(items_[last].key == key)) return false;
    return q_lo < max_hi_[last];
  }

  size_t size() const { return items_.size(); }

 private:
  std::vector<Item> items_;
  std::vector<size_t> max_hi_;
};

// The unkeyed form: "does any span overlap [q_lo, q_hi)?"
class SpanAnyIndex {
 public:
  SpanAnyIndex() = default;
  explicit SpanAnyIndex(const std::vector<SpanRange>& spans) { build(spans); }

  void build(const std::vector<SpanRange>& spans) {
    std::vector<KeyedSpanAnyIndex<int>::Item> items;
    items.reserve(spans.size());
    for (const SpanRange& s : spans) items.push_back({0, s.lo, s.hi});
    index_.build(std::move(items));
  }

  bool any(size_t q_lo, size_t q_hi) const { return index_.any(0, q_lo, q_hi); }

 private:
  KeyedSpanAnyIndex<int> index_;
};

// Counts the spans overlapping [q_lo, q_hi).  For a proper span (lo < hi) and a proper query (q_lo <= q_hi), overlap
// is lo < q_hi && !(hi <= q_lo), and hi <= q_lo already implies lo < q_hi, so the count is
// #{lo < q_hi} - #{hi <= q_lo}: two binary searches.  Improper spans (lo >= hi, rare) are scanned on every query, and
// an improper query scans every span.
class SpanOverlapCounter {
 public:
  SpanOverlapCounter() = default;
  explicit SpanOverlapCounter(const std::vector<SpanRange>& spans) { build(spans); }

  void build(const std::vector<SpanRange>& spans) {
    all_ = spans;
    los_.clear();
    his_.clear();
    improper_.clear();
    los_.reserve(spans.size());
    his_.reserve(spans.size());
    for (const SpanRange& s : spans) {
      if (s.lo < s.hi) {
        los_.push_back(s.lo);
        his_.push_back(s.hi);
      } else {
        improper_.push_back(s);
      }
    }
    std::sort(los_.begin(), los_.end());
    std::sort(his_.begin(), his_.end());
  }

  size_t count(size_t q_lo, size_t q_hi) const {
    if (q_lo > q_hi) {
      size_t n = 0;
      for (const SpanRange& s : all_) n += spans_overlap(s.lo, s.hi, q_lo, q_hi) ? 1u : 0u;
      return n;
    }
    const size_t starts_before_end = size_t(std::lower_bound(los_.begin(), los_.end(), q_hi) - los_.begin());
    const size_t ends_by_start = size_t(std::upper_bound(his_.begin(), his_.end(), q_lo) - his_.begin());
    size_t n = starts_before_end - ends_by_start;
    for (const SpanRange& s : improper_) n += spans_overlap(s.lo, s.hi, q_lo, q_hi) ? 1u : 0u;
    return n;
  }

 private:
  std::vector<SpanRange> all_;
  std::vector<size_t> los_;
  std::vector<size_t> his_;
  std::vector<SpanRange> improper_;
};

// "Does a span overlap [q_lo, q_hi) other than the ones the asking object may skip?"  Spans carry their object's key;
// a query skips only overlapping spans of its own key that `skip` accepts.  Those are a subset of the overlapping
// spans, so some other span overlaps exactly when the overlap count exceeds the skipped count.
class KeyedSpanOverlapExcept {
 public:
  struct Item {
    int64_t key = 0;
    size_t lo = 0;
    size_t hi = 0;
  };

  KeyedSpanOverlapExcept() = default;
  explicit KeyedSpanOverlapExcept(std::vector<Item> items) { build(std::move(items)); }

  void build(std::vector<Item> items) {
    std::vector<SpanRange> spans;
    spans.reserve(items.size());
    for (const Item& it : items) spans.push_back({it.lo, it.hi});
    counter_.build(spans);
    by_key_ = std::move(items);
    std::stable_sort(by_key_.begin(), by_key_.end(), [](const Item& a, const Item& b) { return a.key < b.key; });
  }

  // skip(const Item&) -> bool is asked only of the spans of `key` that overlap the query.
  template <class Skip>
  bool any_other(int64_t key, size_t q_lo, size_t q_hi, Skip&& skip) const {
    const size_t overlapping = counter_.count(q_lo, q_hi);
    if (overlapping == 0) return false;
    auto first = std::lower_bound(by_key_.begin(), by_key_.end(), key,
                                  [](const Item& it, int64_t k) { return it.key < k; });
    size_t skipped = 0;
    for (auto it = first; it != by_key_.end() && it->key == key; ++it) {
      if (spans_overlap(it->lo, it->hi, q_lo, q_hi) && skip(*it)) ++skipped;
    }
    return overlapping > skipped;
  }

 private:
  SpanOverlapCounter counter_;
  std::vector<Item> by_key_;
};

struct StepSpan {
  size_t lo = 0;
  size_t hi = 0;
  int step = -1;
};

// out[i] = max(floor, max{ s.step : spans_overlap(s.lo, s.hi, queries[i].lo, queries[i].hi) }): the same value as
// starting at `floor` and raising it to each overlapping span's step in a scan.  Offline sweep: queries in ascending
// hi take every span with lo < q.hi into a prefix-maximum Fenwick tree keyed by descending span hi, and read the
// maximum step over the spans with hi > q.lo.  O((S + Q) log S); no assumption on lo < hi.
inline std::vector<int> max_overlapping_step(const std::vector<StepSpan>& spans, const std::vector<SpanRange>& queries,
                                             int floor) {
  std::vector<int> out(queries.size(), floor);
  if (spans.empty() || queries.empty()) return out;

  std::vector<size_t> his;
  his.reserve(spans.size());
  for (const StepSpan& s : spans) his.push_back(s.hi);
  std::sort(his.begin(), his.end());
  his.erase(std::unique(his.begin(), his.end()), his.end());
  const size_t m = his.size();
  // Fenwick slot r (1-based) holds span hi his[m - r]: a prefix [1, r] is "hi >= his[m - r]".
  std::vector<int> tree(m + 1, floor);
  auto add = [&](size_t r, int step) {
    for (; r <= m; r += r & (~r + 1u)) tree[r] = std::max(tree[r], step);
  };
  auto prefix_max = [&](size_t r) {
    int v = floor;
    for (; r > 0; r -= r & (~r + 1u)) v = std::max(v, tree[r]);
    return v;
  };

  std::vector<size_t> span_order(spans.size());
  std::iota(span_order.begin(), span_order.end(), size_t(0));
  std::sort(span_order.begin(), span_order.end(), [&](size_t a, size_t b) { return spans[a].lo < spans[b].lo; });
  std::vector<size_t> query_order(queries.size());
  std::iota(query_order.begin(), query_order.end(), size_t(0));
  std::sort(query_order.begin(), query_order.end(),
            [&](size_t a, size_t b) { return queries[a].hi < queries[b].hi; });

  size_t next_span = 0;
  for (const size_t qi : query_order) {
    const SpanRange& q = queries[qi];
    for (; next_span < span_order.size() && spans[span_order[next_span]].lo < q.hi; ++next_span) {
      const StepSpan& s = spans[span_order[next_span]];
      const size_t j = size_t(std::lower_bound(his.begin(), his.end(), s.hi) - his.begin());
      add(m - j, s.step);
    }
    // Spans with hi > q.lo: his[j] for j >= j0, i.e. Fenwick slots [1, m - j0].
    const size_t j0 = size_t(std::upper_bound(his.begin(), his.end(), q.lo) - his.begin());
    out[qi] = prefix_max(m - j0);
  }
  return out;
}

// One prefill step may not release bytes it also pulls for the next step.  For every active release r and active pull
// p (both with bytes > 0) the pairwise check is: when both sit in the stream arena, their arena ranges overlap;
// otherwise (either one outside the arena) they are the same object and their object granules
// [offset / gran, ceil((offset + bytes) / gran)) overlap.  True when some pair does: O((R + P) log P) instead of R x P.
// Piece: object, offset, bytes, arena_offset (no_arena when outside the arena).
template <class Piece, class Active>
bool release_overlaps_pull(const std::vector<Piece>& releases, const std::vector<Piece>& pulls, size_t gran,
                           size_t no_arena, Active&& active) {
  if (releases.empty() || pulls.empty()) return false;
  std::vector<SpanRange> arena_pulls;
  std::vector<typename KeyedSpanAnyIndex<int>::Item> granules_all;
  std::vector<typename KeyedSpanAnyIndex<int>::Item> granules_unarena;
  for (const Piece& p : pulls) {
    if (p.bytes == 0 || !active(p.object)) continue;
    const size_t pg0 = p.offset / gran, pg1 = (p.offset + p.bytes + gran - 1) / gran;
    granules_all.push_back({p.object, pg0, pg1});
    if (p.arena_offset != no_arena) {
      arena_pulls.push_back({p.arena_offset, p.arena_offset + p.bytes});
    } else {
      granules_unarena.push_back({p.object, pg0, pg1});
    }
  }
  if (granules_all.empty()) return false;
  const SpanAnyIndex arena_index(arena_pulls);
  const KeyedSpanAnyIndex<int> all_index(std::move(granules_all));
  const KeyedSpanAnyIndex<int> unarena_index(std::move(granules_unarena));
  for (const Piece& r : releases) {
    if (r.bytes == 0 || !active(r.object)) continue;
    const size_t rg0 = r.offset / gran, rg1 = (r.offset + r.bytes + gran - 1) / gran;
    if (r.arena_offset != no_arena) {
      // Pulls in the arena compare arena ranges; pulls outside it compare the same object's granules.
      if (arena_index.any(r.arena_offset, r.arena_offset + r.bytes)) return true;
      if (unarena_index.any(r.object, rg0, rg1)) return true;
    } else if (all_index.any(r.object, rg0, rg1)) {
      return true;
    }
  }
  return false;
}

// What prepare_tail_decode_preload asks about one decode slot [offset, offset + bytes) it might preload during a
// prefill pass: does a promote-in-place piece land on it, does another active pool-resident object sit on it, and the
// last prefill step that touches (or writes back from) its bytes, -1 when none does.
struct TailSlotSpan {
  int tid = -1;
  size_t offset = 0;
  size_t bytes = 0;
};

struct TailSlotOverlap {
  bool promoted = false;
  bool collides_other_res = false;
  int last_touch = -1;
  int last_wb = -1;
};

// A resident span skips itself (same tid at the same offset), as the scan this replaces did.
inline std::vector<TailSlotOverlap> tail_slot_overlaps(const std::vector<TailSlotSpan>& slots,
                                                       const std::vector<SpanRange>& promoted,
                                                       const std::vector<TailSlotSpan>& residents,
                                                       const std::vector<StepSpan>& touches,
                                                       const std::vector<StepSpan>& wb_touches) {
  std::vector<SpanRange> queries;
  queries.reserve(slots.size());
  for (const TailSlotSpan& s : slots) queries.push_back({s.offset, s.offset + s.bytes});
  const SpanAnyIndex promoted_index(promoted);
  std::vector<KeyedSpanOverlapExcept::Item> res_items;
  res_items.reserve(residents.size());
  for (const TailSlotSpan& r : residents) res_items.push_back({int64_t(r.tid), r.offset, r.offset + r.bytes});
  const KeyedSpanOverlapExcept res_index(std::move(res_items));
  const std::vector<int> last_touch = max_overlapping_step(touches, queries, -1);
  const std::vector<int> last_wb = max_overlapping_step(wb_touches, queries, -1);

  std::vector<TailSlotOverlap> out(slots.size());
  for (size_t i = 0; i < slots.size(); ++i) {
    const TailSlotSpan& s = slots[i];
    const size_t slo = queries[i].lo, shi = queries[i].hi;
    out[i].promoted = promoted_index.any(slo, shi);
    out[i].collides_other_res = res_index.any_other(
        int64_t(s.tid), slo, shi, [&](const KeyedSpanOverlapExcept::Item& r) { return r.lo == s.offset; });
    out[i].last_touch = last_touch[i];
    out[i].last_wb = last_wb[i];
  }
  return out;
}

}  // namespace flyx::cuda::paged
