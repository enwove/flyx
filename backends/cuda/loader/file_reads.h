// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The core's reads of the model file during open (flyx_file_reads, ABI 84) for the loader's copies: a range's bytes
// from the core's buffer where the core read them from the disk, from the mapping where it declined (the same bytes).
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>

#include "flyx/backend_abi.h"

namespace flyx::cuda {

class FileReads {
 public:
  // One range's bytes while it lives.
  class Range {
   public:
    Range(const flyx_file_reads* r, int64_t ticket, const void* src) : r_(r), ticket_(ticket), src_(src) {}
    Range(Range&& o) noexcept : r_(o.r_), ticket_(std::exchange(o.ticket_, 0)), src_(o.src_), data_(o.data_) {}
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
    Range& operator=(Range&&) = delete;
    ~Range() {
      if (ticket_) r_->end(r_->ctx, ticket_);
    }
    // The core's read, waited for on the first call, or the mapping's bytes where the core declined or failed it.
    const uint8_t* data() {
      if (!data_) {
        const void* p = ticket_ ? r_->wait(r_->ctx, ticket_) : nullptr;
        data_ = static_cast<const uint8_t*>(p ? p : src_);
      }
      return data_;
    }

   private:
    const flyx_file_reads* r_;
    int64_t ticket_;
    const void* src_;
    const uint8_t* data_ = nullptr;
  };

  FileReads() = default;
  FileReads(const FileReads&) = delete;
  FileReads& operator=(const FileReads&) = delete;
  ~FileReads() { clear(); }

  // The core's reads for this open (null: the loader reads the mapping).  Valid until the open returns.
  void reset(const flyx_file_reads* r) {
    clear();
    r_ = r && r->begin && r->wait && r->end ? r : nullptr;
  }
  bool active() const { return r_ != nullptr; }

  // Queues the read of src .. src + bytes, a chunk of the tensor whose bytes start at `tensor`, for a get of the same
  // range later, so that the disk reads it while the loader works on what comes before it.  A range queued already
  // is not queued again.  A tensor's chunks are taken in the order queued; other tensors' may come between them (bind
  // queues every block's experts before the weights between them).
  void ahead(const void* tensor, const void* src, size_t bytes) {
    if (!r_ || !bytes) return;
    for (const Ahead& a : ahead_)
      if (a.src == src && a.bytes == bytes) return;
    if (const int64_t ticket = r_->begin(r_->ctx, src, bytes)) ahead_.push_back({tensor, src, bytes, ticket});
  }

  // src .. src + bytes: the read ahead() queued for it, or one begun now (the core reads a range waited for first).
  // The chunks of its tensor queued before it were passed over: their reads are given back.  Other tensors' stay.
  Range get(const void* src, size_t bytes) {
    if (!r_ || !bytes) return Range(r_, 0, src);
    for (size_t k = 0; k < ahead_.size(); ++k) {
      if (ahead_[k].src != src || ahead_[k].bytes != bytes) continue;
      const Ahead taken = ahead_[k];
      size_t kept = 0;
      for (size_t j = 0; j < ahead_.size(); ++j) {
        if (j == k) continue;
        if (j < k && ahead_[j].tensor == taken.tensor) r_->end(r_->ctx, ahead_[j].ticket);
        else ahead_[kept++] = ahead_[j];
      }
      ahead_.resize(kept);
      return Range(r_, taken.ticket, src);
    }
    return Range(r_, r_->begin(r_->ctx, src, bytes), src);
  }

  // Gives back every read queued ahead and not taken.
  void clear() {
    if (r_)
      for (const Ahead& a : ahead_) r_->end(r_->ctx, a.ticket);
    ahead_.clear();
  }

 private:
  struct Ahead {
    const void* tensor;  // the bytes of the tensor src is a chunk of
    const void* src;
    size_t bytes;
    int64_t ticket;
  };
  const flyx_file_reads* r_ = nullptr;
  std::deque<Ahead> ahead_;  // in the order queued
};

}  // namespace flyx::cuda
