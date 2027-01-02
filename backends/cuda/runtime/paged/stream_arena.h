// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device memory the passes share: one range, its addresses reserved once, mapped from the front as far as the plans
// need.  Objects lie in it for a while, streamed pieces for some steps and residents for a phase, and binding them
// makes no driver call.
//
// Granules the plans no longer need are held, not unmapped: they count as idle in the device pool, which asks for
// them back when it runs short (PagePool::hold), and a plan that needs them again takes them without a mapping call (a
// prompt's arena between two decode layouts).
#pragma once

#include "backends/cuda/runtime/paged/backed_range.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>

namespace flyx::cuda::paged {

class StreamArena {
 public:
  StreamArena(PagePool& device_pool, bool audited);
  StreamArena(const StreamArena&) = delete;
  StreamArena& operator=(const StreamArena&) = delete;
  ~StreamArena();

  // The addresses: `va_bytes` of them, and no fewer than the device has memory, so that the arena never moves once it
  // is mapped.  Throws std::out_of_range where it is and has too few.
  void reserve(size_t va_bytes);
  // At least `bytes` mapped: the held granules first, then new ones.
  void ensure(size_t bytes, VmmStats* stats = nullptr);
  // The granules past `bytes` are held from now on.
  void shrink(size_t bytes) noexcept;
  // Unmaps everything.  No stream uses it any more.
  void release(VmmStats* stats);

  uint8_t* ptr() const noexcept { return range_.ptr(); }
  size_t va_bytes() const noexcept { return range_.va_bytes(); }
  size_t mapped_bytes() const noexcept { return mapped_bytes_; }
  size_t held_bytes() const;
  size_t live_bytes() const noexcept { return live_bytes_; }  // the streamed pieces'

  // What lies in the arena, by where it begins; no two overlap.
  struct Span {
    size_t end = 0;
    int id = -1;
    bool resident = false;
  };
  using Spans = std::map<size_t, Span>;
  const Spans& spans() const noexcept { return spans_; }
  // The first span that holds some of [begin, end), `own`'s left out; spans().end() where none does.
  Spans::const_iterator overlap(size_t begin, size_t end, int own = -1) const;
  void add(size_t begin, const Span& span);
  void remove(size_t begin) noexcept;
  void remove_all(bool resident) noexcept;
  size_t count(bool resident) const noexcept { return count_[resident]; }

 private:
  void give_back_held(size_t need_bytes, VmmStats* stats) noexcept;

  PagePool& pool_;
  bool to_audit_;  // not with the allocation audit yet
  BackedRange range_;  // mapped up to mapped_bytes_ + held_bytes_
  size_t mapped_bytes_ = 0;
  // A publish holds and takes back granules (residency_mu exclusive) where a round's thread may have the device pool
  // ask for them (shared).
  mutable std::mutex held_mu_;
  size_t held_bytes_ = 0;
  Spans spans_;
  size_t count_[2] = {};
  size_t live_bytes_ = 0;
};

}  // namespace flyx::cuda::paged
