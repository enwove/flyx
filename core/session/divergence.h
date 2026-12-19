// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// DivergenceTable: bounded LRU table of pure token-ID divergence signatures for multi-turn agent loops.
//
// When consecutive prompts diverge strictly inside the previous prompt (not at a message boundary),
// the opening kSigLen tokens of the replaced/stripped block are remembered. Subsequent prefills scan
// backwards for the last occurrence of each active signature and inject an aligned dynamic checkpoint
// cut there so the following turn resumes right before the recurring edit point.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace flyx {

class DivergenceTable {
 public:
  static constexpr size_t kSigLen = 4;
  static constexpr size_t kMaxEntries = 4;
  // Minimum prefix before a divergence position so short BOS/template headers never pollute the table.
  static constexpr size_t kMinDivergencePos = 8;
  // A signature that sees no divergence for this many requests expires automatically.
  static constexpr uint64_t kMaxIdleTurns = 24;

  using Signature = std::array<int32_t, kSigLen>;

  // Lock-free fast path: zero overhead when no mid-prompt divergence has occurred.
  bool empty() const { return size_.load(std::memory_order_relaxed) == 0; }
  size_t size() const { return static_cast<size_t>(size_.load(std::memory_order_relaxed)); }

  // Advance the request counter and expire idle signatures.
  void advance_turn() {
    if (size_.load(std::memory_order_relaxed) == 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    ++turn_;
    prune_locked();
  }

  // Record or refresh a kSigLen-token signature observed at a mid-prompt divergence.
  void record(const int32_t* tokens) {
    if (!tokens) return;
    Signature sig{};
    for (size_t i = 0; i < kSigLen; ++i) sig[i] = tokens[i];
    std::lock_guard<std::mutex> lock(mu_);
    prune_locked();
    for (auto& e : entries_) {
      if (e.sig == sig) {
        e.last_diverged = turn_;
        e.order = ++order_;
        return;
      }
    }
    if (entries_.size() >= kMaxEntries) {
      auto lru = std::min_element(entries_.begin(), entries_.end(), [](const Entry& a, const Entry& b) {
        return a.last_diverged != b.last_diverged ? a.last_diverged < b.last_diverged : a.order < b.order;
      });
      *lru = Entry{sig, turn_, ++order_};
    } else {
      entries_.push_back(Entry{sig, turn_, ++order_});
    }
    size_.store(static_cast<uint32_t>(entries_.size()), std::memory_order_relaxed);
  }

  bool contains(const int32_t* tokens) const {
    if (!tokens || empty()) return false;
    Signature sig{};
    for (size_t i = 0; i < kSigLen; ++i) sig[i] = tokens[i];
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& e : entries_) {
      if (turn_ - e.last_diverged <= kMaxIdleTurns && e.sig == sig) return true;
    }
    return false;
  }

  // Scan prompt[after + 1 .. end) backwards for the LAST occurrence of each active signature.
  // Returns sorted, deduplicated match start positions in (after, end - kSigLen].
  std::vector<int> find_last_matches(const std::vector<int32_t>& prompt, int after, int end) const {
    if (empty()) return {};
    const int limit = std::min(end, static_cast<int>(prompt.size()));
    const int lo = std::max(0, after + 1);
    if (limit - lo < static_cast<int>(kSigLen)) return {};

    std::array<Signature, kMaxEntries> active{};
    size_t n_active = 0;
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (const auto& e : entries_) {
        if (turn_ - e.last_diverged <= kMaxIdleTurns && n_active < kMaxEntries) active[n_active++] = e.sig;
      }
    }
    if (n_active == 0) return {};

    std::vector<int> matches;
    matches.reserve(n_active);
    const int32_t* p = prompt.data();
    const int hi = limit - static_cast<int>(kSigLen);
    for (size_t s = 0; s < n_active; ++s) {
      const Signature& sig = active[s];
      const int32_t s0 = sig[0], s1 = sig[1], s2 = sig[2], s3 = sig[3];
      for (int i = hi; i >= lo; --i) {
        if (p[i] == s0 && p[i + 1] == s1 && p[i + 2] == s2 && p[i + 3] == s3) {
          matches.push_back(i);
          break;
        }
      }
    }
    std::sort(matches.begin(), matches.end());
    matches.erase(std::unique(matches.begin(), matches.end()), matches.end());
    return matches;
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mu_);
    entries_.clear();
    turn_ = 0;
    order_ = 0;
    size_.store(0, std::memory_order_relaxed);
  }

 private:
  struct Entry {
    Signature sig{};
    uint64_t last_diverged = 0;
    uint64_t order = 0;
  };

  void prune_locked() {
    std::erase_if(entries_, [this](const Entry& e) { return turn_ - e.last_diverged > kMaxIdleTurns; });
    size_.store(static_cast<uint32_t>(entries_.size()), std::memory_order_relaxed);
  }

  mutable std::mutex mu_;
  std::vector<Entry> entries_;
  uint64_t turn_ = 0;
  uint64_t order_ = 0;
  std::atomic<uint32_t> size_{0};
};

}  // namespace flyx
