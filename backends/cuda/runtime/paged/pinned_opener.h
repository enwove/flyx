// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The page-locked memory of a load, opened to the CPU and the GPU while the weights are packed (pure C++, no CUDA).
// Opening it (cuMemSetAccess) commits and locks its pages, about 3 GB/s on WDDM: a thread of its own does it, piece by
// piece in the order the weights are packed, and the packing waits for the pieces an object lies on alone.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

struct GranuleRange {
  size_t first_g = 0;
  size_t end_g = 0;
};

// Appends `run` to `pieces`, cut into pieces of at most `most` granules.
inline void cut_pieces(const GranuleRange& run, size_t most, std::vector<GranuleRange>* pieces) {
  for (size_t g = run.first_g; g < run.end_g; g += most) pieces->push_back({g, std::min(run.end_g, g + most)});
}

// How many of `pieces`, opened in order, must be open before the granules of `object` may be written: all up to the
// last that holds one of them.
inline size_t pieces_to_open(std::span<const GranuleRange> pieces, const GranuleRange& object) {
  for (size_t n = pieces.size(); n > 0; --n) {
    if (pieces[n - 1].first_g < object.end_g && pieces[n - 1].end_g > object.first_g) return n;
  }
  return 0;
}

class PinnedOpener {
 public:
  // On the opener's thread: `enter` once, then `open` for each piece in order.
  PinnedOpener(std::vector<GranuleRange> pieces, std::function<void()> enter,
               std::function<void(const GranuleRange&)> open)
      : pieces_(std::move(pieces)), enter_(std::move(enter)), open_piece_(std::move(open)) {
    thread_ = std::thread([this] { run(); });
  }
  // Opens no further piece.
  ~PinnedOpener() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    if (thread_.joinable()) thread_.join();
  }
  PinnedOpener(const PinnedOpener&) = delete;
  PinnedOpener& operator=(const PinnedOpener&) = delete;

  // Until the first `n` pieces are open; throws what stopped the thread.
  void wait(size_t n) {
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return opened_ >= n || error_ != nullptr; });
    if (error_) std::rethrow_exception(error_);
    waited_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  // Until every piece is open and the thread has gone.
  void finish() {
    wait(pieces_.size());
    thread_.join();
  }
  double waited_s() const { return waited_s_; }

 private:
  void run() {
    try {
      enter_();
      for (const GranuleRange& piece : pieces_) {
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (stop_) return;
        }
        open_piece_(piece);
        {
          std::lock_guard<std::mutex> lk(mu_);
          ++opened_;
        }
        cv_.notify_all();
      }
    } catch (...) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        error_ = std::current_exception();
      }
      cv_.notify_all();
    }
  }

  const std::vector<GranuleRange> pieces_;
  const std::function<void()> enter_;
  const std::function<void(const GranuleRange&)> open_piece_;
  std::mutex mu_;
  std::condition_variable cv_;
  size_t opened_ = 0;  // of `pieces_`, the first so many
  bool stop_ = false;
  std::exception_ptr error_;
  double waited_s_ = 0.0;
  std::thread thread_;
};

}  // namespace flyx::cuda::paged
