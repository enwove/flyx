// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/lookup.h"

#include <algorithm>
#include <cstring>
#include <new>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace flyx {
namespace {

constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ull;
constexpr uint64_t kFnvPrime = 0x100000001b3ull;

inline uint64_t hash_step(uint64_t h, int32_t tok) { return (h ^ uint32_t(tok)) * kFnvPrime; }
inline uint64_t finalize_key(uint64_t h, int n) { return (h ^ uint64_t(n)) * kFnvPrime; }

inline void prefetch_slot(const void* p) {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 1, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#else
  (void)p;
#endif
}

}  // namespace

void LookupDrafter::reset() {
  refused_ = false;
  if (++gen_ == 0) {
    std::fill(slots_.begin(), slots_.end(), Slot{});
    gen_ = 1;
  }
  count_ = 0;
  indexed_ = 0;
  prev_local_.clear();
  src_ = left_ = -1;
  at_ = 0;
  copied_ = 0;
}

uint64_t LookupDrafter::key(const int32_t* tokens, int n) {
  uint64_t h = kFnvOffset;
  for (int i = n - 1; i >= 0; --i) h = hash_step(h, tokens[i]);
  return finalize_key(h, n);
}

void LookupDrafter::reserve(size_t additional) {
  const size_t need = count_ + additional;
  if (!slots_.empty() && need * 10 <= slots_.size() * 7) return;
  size_t cap = std::max<size_t>(64, slots_.size() * 2);
  while (need * 10 > cap * 7) cap *= 2;
  std::vector<Slot> grown(cap);
  const size_t mask = cap - 1;
  if (count_ > 0) {
    for (const Slot& s : slots_) {
      if (s.gen != gen_) continue;
      size_t i = bucket(s.key, mask);
      while (grown[i].gen == 1) i = (i + 1) & mask;
      grown[i] = {s.key, s.pos, 1};
    }
  }
  slots_ = std::move(grown);
  gen_ = 1;
}

int32_t LookupDrafter::put(uint64_t k, int32_t pos) {
  const size_t mask = slots_.size() - 1;
  size_t i = bucket(k, mask);
  for (;;) {
    Slot& s = slots_[i];
    if (s.gen != gen_) {
      s = {k, pos, gen_};
      ++count_;
      return -1;
    }
    if (s.key == k) {
      const int32_t prev = s.pos;
      s.pos = pos;
      return prev;
    }
    i = (i + 1) & mask;
  }
}

int32_t LookupDrafter::find(uint64_t k) const {
  if (count_ == 0 || slots_.empty()) return -1;
  const size_t mask = slots_.size() - 1;
  size_t i = bucket(k, mask);
  for (;;) {
    const Slot& s = slots_[i];
    if (s.gen != gen_) return -1;
    if (s.key == k) return s.pos;
    i = (i + 1) & mask;
  }
}

void LookupDrafter::cut(size_t n) {
  if (n < indexed_) {
    reset();
  } else {
    src_ = left_ = -1;
    at_ = 0;
  }
}

void LookupDrafter::sync(const std::vector<int32_t>& seq) {
  // The n-grams ending at the last token stay out: propose() looks for an earlier occurrence of them.
  const size_t end = seq.empty() ? 0 : seq.size() - 1;
  if (end < indexed_) reset();  // cut back without cut(): start over
  if (end <= indexed_ || refused_) return;
  const size_t added = (end - indexed_) * size_t(kMaxN - kMinN + 2);
  try {
    reserve(added);
    prev_local_.resize(end + 1, -1);
  } catch (const std::bad_alloc&) {
    // Host memory refused the index (a long prompt's is 128 MiB at 1M tokens): this sequence drafts no lookup rounds
    // until it starts over, rather than the exception ending the scheduler's thread and every request on it.
    std::vector<Slot>().swap(slots_);
    std::vector<int32_t>().swap(prev_local_);
    count_ = indexed_ = 0;
    gen_ = 1;
    src_ = left_ = -1;
    at_ = 0;
    refused_ = true;
    return;
  }
  static_assert(kLocalN == 4 && kMinN == 6 && kMaxN == 8);
  const int32_t* data = seq.data();
  size_t e = indexed_ + 1;
  const size_t small_end = std::min<size_t>(end, size_t(kMaxN - 1));
  for (; e <= small_end; ++e) {
    uint64_t h = kFnvOffset;
    const int32_t* p = data + e;
    for (int k = 1; k <= int(e); ++k) {
      h = hash_step(h, p[-k]);
      if (k == kLocalN) prev_local_[e] = put(finalize_key(h, kLocalN), int32_t(e));
      else if (k >= kMinN && k <= kMaxN) put(finalize_key(h, k), int32_t(e));
    }
  }
  if (e <= end) {
    const size_t mask = slots_.size() - 1;
    const Slot* slot_base = slots_.data();
    auto compute_keys = [data](size_t pos, uint64_t keys[4]) {
      const int32_t* p = data + pos;
      uint64_t h = hash_step(hash_step(hash_step(hash_step(kFnvOffset, p[-1]), p[-2]), p[-3]), p[-4]);
      keys[0] = finalize_key(h, kLocalN);
      h = hash_step(hash_step(h, p[-5]), p[-6]);
      keys[1] = finalize_key(h, 6);
      h = hash_step(h, p[-7]);
      keys[2] = finalize_key(h, 7);
      h = hash_step(h, p[-8]);
      keys[3] = finalize_key(h, 8);
    };
    const size_t bulk = end - e + 1;
    if (bulk >= 32) {
      constexpr size_t kDist = 8;
      struct Pending {
        uint64_t keys[4];
        int32_t pos;
      };
      Pending ring[kDist];
      for (size_t k = 0; k < kDist; ++k, ++e) {
        ring[k].pos = int32_t(e);
        compute_keys(e, ring[k].keys);
        for (int j = 0; j < 4; ++j) prefetch_slot(slot_base + bucket(ring[k].keys[j], mask));
      }
      size_t head = 0;
      for (; e <= end; ++e) {
        const Pending cur = ring[head];
        ring[head].pos = int32_t(e);
        compute_keys(e, ring[head].keys);
        for (int j = 0; j < 4; ++j) prefetch_slot(slot_base + bucket(ring[head].keys[j], mask));
        head = (head + 1) & (kDist - 1);
        put(cur.keys[1], cur.pos);
        put(cur.keys[2], cur.pos);
        put(cur.keys[3], cur.pos);
        prev_local_[size_t(cur.pos)] = put(cur.keys[0], cur.pos);
      }
      for (size_t k = 0; k < kDist; ++k) {
        const Pending& cur = ring[(head + k) & (kDist - 1)];
        put(cur.keys[1], cur.pos);
        put(cur.keys[2], cur.pos);
        put(cur.keys[3], cur.pos);
        prev_local_[size_t(cur.pos)] = put(cur.keys[0], cur.pos);
      }
    } else {
      for (; e <= end; ++e) {
        uint64_t keys[4];
        compute_keys(e, keys);
        put(keys[1], int32_t(e));
        put(keys[2], int32_t(e));
        put(keys[3], int32_t(e));
        prev_local_[e] = put(keys[0], int32_t(e));
      }
    }
  }
  indexed_ = end;
}

void LookupDrafter::draft_from(const std::vector<int32_t>& seq, int src, int max, std::vector<int32_t>* out) {
  const int size = static_cast<int>(seq.size());
  // a copy that reaches the end of the sequence goes on from its own start (as in LZ77), so a repeat of period
  // size - src is drafted whole
  const int period = size - src;
  for (int j = 0; j < max; ++j) out->push_back(j < period ? seq[size_t(src + j)] : (*out)[size_t(j - period)]);
  src_ = src;
  at_ = seq.size();
  copied_ = 0;
  while (copied_ < kCopyMost && src - 1 - copied_ >= 0 &&
         seq[size_t(src - 1 - copied_)] == seq[size_t(size - 1 - copied_)])
    ++copied_;
}

int LookupDrafter::propose(const std::vector<int32_t>& seq, int max, std::vector<int32_t>* out) {
  out->clear();
  copied_ = 0;
  const int size = static_cast<int>(seq.size());
  // The cursor: the tokens written since it was set still copy the source, and the source goes on before the end.
  if (src_ >= 0 && at_ <= seq.size()) {
    const size_t adv = seq.size() - at_;
    size_t i = 0;
    while (i < adv && size_t(src_) + i < at_ && seq[size_t(src_) + i] == seq[at_ + i]) ++i;
    if (i == adv && size_t(src_) + adv < seq.size()) {
      draft_from(seq, int(src_ + int64_t(adv)), max, out);
      return kMaxN;
    }
    left_ = src_ + int64_t(i);  // the reply left the source there
    src_ = -1;
  }
  // Back to the source near where the reply left it: the nearest place at or after it whose kLocalN tokens are the
  // last ones (an edit's replacement written, the source agrees again).
  if (left_ >= 0 && size > kLocalN && size_t(size - 1) <= prev_local_.size()) {
    const int32_t* tail = seq.data() + size - kLocalN;
    int best = -1;
    for (int e = find(key(tail, kLocalN)), steps = 0; e >= 0 && steps < 512; e = prev_local_[size_t(e)], ++steps) {
      if (e < left_) break;  // the chain runs back in position: none nearer after it
      if (e <= int(left_) + kLocalSpan && e < size &&
          std::memcmp(seq.data() + e - kLocalN, tail, sizeof(int32_t) * size_t(kLocalN)) == 0)
        best = e;
    }
    if (best >= 0) {
      draft_from(seq, best, max, out);
      return kLocalN;
    }
  }
  for (int n = std::min(kMaxN, size - 1); n >= kMinN; --n) {
    const int32_t* tail = seq.data() + size - n;
    const int e = find(key(tail, n));
    if (e < 0) continue;
    if (e >= size || e < n || std::memcmp(seq.data() + e - n, tail, sizeof(int32_t) * size_t(n)) != 0) continue;
    draft_from(seq, e, max, out);  // what followed it there
    return n;
  }
  return 0;
}

}  // namespace flyx
