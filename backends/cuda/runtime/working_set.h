// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The model file's pages a load has copied, out of this process's working set as it goes.  On Windows a page of a
// file mapping the load read stays in the process's working set until the process lets go of it, so a load of a file
// larger than half the RAM leaves the system little available memory, and emptying the working set at the end
// (core's os::release_working_set, before the host memory for K/V is measured) took 1.1 to 1.6 s of one core for
// about 15 GB of a GGUF's pages (Qwen4-35B-A3B, 31 GB of RAM).  A page taken out of the working set this way stays in
// the system's file cache (standby): its contents are the file's, and a later read finds it there.  Elsewhere nothing
// to do: Linux counts clean file pages as available whether a process maps them or not.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>

namespace flyx::cuda {

// Takes the whole pages inside [p, p + bytes) that belong to a read-only view of a file (Windows) out of this
// process's working set, and returns their bytes.  Pages the range covers in part, private memory (the heap,
// page-locked buffers) and an image's pages stay as they are; elsewhere it does nothing and returns 0.  Its cost goes
// with the pages it takes out, not with the view's size.
size_t trim_mapped_pages(const void* p, size_t bytes);

// trim_mapped_pages on a thread of its own, in the order given, so that a load's next reads go on while the pages it
// has finished with leave the working set.  A thread starts at the first range where trimming does something.
class MappedPageTrimmer {
 public:
  MappedPageTrimmer() = default;
  ~MappedPageTrimmer();  // the ranges still queued are dropped (left to the working set's own release)
  MappedPageTrimmer(const MappedPageTrimmer&) = delete;
  MappedPageTrimmer& operator=(const MappedPageTrimmer&) = delete;

  void trim(const void* p, size_t bytes);
  // Trims what is queued, then ends the thread; trim() may start another after.
  void finish();

  struct Totals {
    size_t ranges = 0;
    size_t bytes = 0;      // trim_mapped_pages's
    double busy_s = 0;     // the thread's time in it
    double waited_s = 0;   // finish()'s for what was still queued
  };
  Totals totals() const;

 private:
  void run();
  void stop(bool drain);

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::pair<const void*, size_t>> queue_;
  bool closing_ = false, drain_ = false;
  std::thread thread_;
  Totals totals_;
};

}  // namespace flyx::cuda
