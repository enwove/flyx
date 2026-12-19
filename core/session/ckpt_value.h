// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Checkpoint kinds and Bayesian smoothed hit-rate tracking for value-aware checkpoint eviction
// across both in-session checkpoint slots (Session) and parked snapshots (SnapshotStore).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace flyx {

enum class CkptKind : uint8_t {
  kOther = 0,       // generic / unspecified snapshot
  kSystem = 1,      // system prompt / shared prefix anchor
  kMessage = 2,     // explicit message boundary, kept question, or cache prefix
  kDivergence = 3,  // learned mid-prompt divergence signature cut
  kPromptEnd = 4,   // prompt-end checkpoint (exact repeat or reply rewrite)
  kCount = 5,
};

// Tracks per-kind checkpoint resume hit rate with a Beta-Binomial (Bayesian smoothed) prior
// and gentle sliding decay so online observations adapt smoothly when workload patterns shift.
class CkptValueStats {
 public:
  static constexpr size_t kKinds = static_cast<size_t>(CkptKind::kCount);
  // Halve accumulated counts once a kind reaches this many observations so recent turns dominate.
  static constexpr double kDecayThreshold = 64.0;

  void note_created(CkptKind kind) {
    const size_t idx = index(kind);
    std::lock_guard<std::mutex> lock(mu_);
    Bucket& b = buckets_[idx];
    b.tries += 1.0;
    if (b.tries >= kDecayThreshold) {
      b.hits *= 0.5;
      b.tries *= 0.5;
    }
  }

  void note_hit(CkptKind kind) {
    const size_t idx = index(kind);
    std::lock_guard<std::mutex> lock(mu_);
    Bucket& b = buckets_[idx];
    b.hits += 1.0;
    if (b.hits > b.tries) b.tries = b.hits;
  }

  double hit_rate(CkptKind kind) const {
    const size_t idx = index(kind);
    const Prior p = prior(kind);
    std::lock_guard<std::mutex> lock(mu_);
    const Bucket& b = buckets_[idx];
    return (p.alpha + b.hits) / (p.alpha + p.beta + b.tries);
  }

  void reset() {
    std::lock_guard<std::mutex> lock(mu_);
    buckets_.fill({});
  }

  // Value score for a checkpoint: (tokens_saved * hit_rate) / bytes.
  // For equal-size slots (Session), pass bytes = 1.
  static double score(size_t tokens_saved, double rate, uint64_t bytes = 1) {
    const double t = static_cast<double>(std::max<size_t>(1, tokens_saved));
    const double b = static_cast<double>(std::max<uint64_t>(1, bytes));
    return (t * rate) / b;
  }

 private:
  struct Bucket {
    double hits = 0.0;
    double tries = 0.0;
  };
  struct Prior {
    double alpha = 2.0;
    double beta = 2.0;
  };

  static constexpr size_t index(CkptKind kind) {
    const size_t i = static_cast<size_t>(kind);
    return i < kKinds ? i : 0;
  }

  // Moderate Beta priors (strength 4) so observed hits/misses quickly dominate within a few turns.
  static constexpr Prior prior(CkptKind kind) {
    switch (kind) {
      case CkptKind::kSystem: return {3.0, 1.0};      // 0.75: shared across turns and branches
      case CkptKind::kDivergence: return {3.0, 1.0};  // 0.75: learned from an observed recurring edit
      case CkptKind::kMessage: return {2.0, 2.0};     // 0.50: neutral prior
      case CkptKind::kPromptEnd: return {1.5, 2.5};   // 0.375: only hits on exact repeat or reply rewrite
      case CkptKind::kOther:
      case CkptKind::kCount:
      default: return {2.0, 2.0};
    }
  }

  mutable std::mutex mu_;
  std::array<Bucket, kKinds> buckets_{};
};

}  // namespace flyx
