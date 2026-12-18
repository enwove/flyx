// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a read-ahead of a request's inputs offers the work that later reads them (plain C++, no vendor headers): the
// one contract a backend's input prefetchers report in (CUDA's PlePrefetcher, backends/cuda/runtime/ple_prefetch.h,
// takes it as its Offer) and the core's input preparation names (core/exec/input_prep.h, flyx_backend_api::
// prefetch_inputs).  MEMORY_SCHEDULE.md section 3: offer(rows_key, positions, io_completion, host_lease).
#pragma once

#include <cstdint>

namespace flyx::interfaces {

// What a read-ahead read: a prompt's token-embedding rows, its PLE n-gram table rows, or the vision encoder's weights.
enum class PrefetchKind : uint8_t { kTokenEmbedding = 0, kPleTable = 1, kVisionWeights = 2 };

// A covering read's completion as the host knows it without waiting: none (no read), reading (issued, not every
// slice yet waited for), complete (every slice waited for, its rows on the host), failed (the read failed; its rows
// are never handed on).
enum class PrefetchIoStatus : uint8_t { kNone = 0, kReading = 1, kComplete = 2, kFailed = 3 };

// How much of a range a read-ahead covers: none of it, a prefix (the consumer reads the rest), or all of it.
enum class PrefetchCover : uint8_t { kMiss = 0, kPrefix = 1, kFull = 2 };

// What a read-ahead offers a consumer of rows [pos0, pos0 + rows): the rows [pos0, pos0 + covered) it holds (all of
// them for kFull, a prefix for kPrefix, none for kMiss), their completion, and the host bytes their reads hold
// (host_lease_bytes: the lease goes with the rows, never a bare pointer).  The read's key: the table (block), the read
// itself (generation, stamped when it was issued: a later read of the same positions is another) and the input it
// read for (content_hash).  A consumer still matches the positions and inputs themselves: the key names, it proves
// nothing.
struct PrefetchOffer {
  PrefetchKind kind = PrefetchKind::kTokenEmbedding;
  int32_t block = -1;
  uint64_t generation = 0;
  uint64_t content_hash = 0;
  PrefetchCover cover = PrefetchCover::kMiss;
  PrefetchIoStatus io = PrefetchIoStatus::kNone;
  int32_t pos0 = 0;
  int32_t rows = 0;
  int32_t covered = 0;
  uint64_t host_lease_bytes = 0;
};

// Whether two offers name the same read (kind, table, issue and input), whatever they cover of a range.
constexpr bool same_read(const PrefetchOffer& a, const PrefetchOffer& b) {
  return a.kind == b.kind && a.block == b.block && a.generation == b.generation && a.content_hash == b.content_hash;
}

}  // namespace flyx::interfaces
