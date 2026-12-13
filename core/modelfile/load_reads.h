// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The core's reads of a model file's bytes while a backend opens the model (flyx_file_reads, ABI 84): from the disk
// past the file cache, two large reads in flight, rather than through the mapping a page fault at a time.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/os/os.h"
#include "flyx/backend_abi.h"

namespace flyx {

// Whether a page read through the file cache in probe_ms came from the cache rather than the disk, judged by this
// machine's own latencies of a disk read (disk_ms) and a cache hit (hit_ms): below their geometric mean.  On the
// 5070 Ti PC's NVMe drive hits took 2-21 us and misses 107-234 us (f3: one 4 KiB read each).  No judgement (false)
// where the disk is not measured slower than a hit.
bool page_resident(double probe_ms, double disk_ms, double hit_ms);

class LoadReads {
 public:
  // How a range is found in the file cache: by the time of one page read through it (timed), or never (tests: every
  // range is read from the disk).  A timed probe is made only with none of these reads in flight: behind one, a read
  // through the cache waits for it, a page in the cache as long as one from the disk (f3: 7.6-16.6 ms behind two
  // 32 MiB reads, 5 us with the disk idle).  So the reader probes a range as it issues it with no read in flight,
  // and the queued ones in turn while it waits for the backend to give buffers back; a range it reaches while reads
  // are in flight is read from the disk untested.
  enum class Probe { timed, none };
  // Reads come from `files` (a model file's mappings, which outlive this).  seed varies the probed pages, so that a
  // later open does not find the pages an earlier one's probes brought into the cache.
  explicit LoadReads(std::vector<const os::MappedFile*> files, Probe probe = Probe::timed, uint64_t seed = 0);
  ~LoadReads();  // waits for the reads in flight
  LoadReads(const LoadReads&) = delete;
  LoadReads& operator=(const LoadReads&) = delete;

  // For flyx_open_options::file_reads and a phase-2 flyx_resource_plan::file_reads (ABI 114; their semantics:
  // include/flyx/backend_abi.h); valid while this lives.
  const flyx_file_reads* abi() const { return &abi_; }
  // The buffers no ticket holds given back to the system: a reader kept from one call to the next (an open whose
  // experts a publish packs) holds no memory between them.  The next reads allocate again.
  void release_idle_buffers();
  int64_t begin(const void* src, uint64_t bytes);
  const void* wait(int64_t ticket);
  void end(int64_t ticket);

  // Two reads in flight: on Windows NTFS serializes unbuffered reads of a mapped file, so the second keeps the drive
  // busy across the first one's completion, and more add nothing measurable.  64 MiB reads of a mapped file from one
  // thread, three runs of each depth interleaved (GB/s): a Crucial P310 1 TB 3.9-4.0 one in flight, 4.0-4.25 two,
  // 4.15-4.4 three or four, 3.7-4.4 eight; an XG7000 2 TB 3.45-4.4 one, 3.8-4.6 two, 3.9-4.6 three or four, 3.85-4.2
  // eight (both PCIe 4.0 NVMe, f3).  SATA, USB, RAID and PCIe 5.0 drives are not measured.
  static constexpr int kInFlight = 2;
  // Buffers that hold bytes: the reads in flight plus ready lookahead cushions so NVMe stays continuously fed across
  // layer setup boundaries.  A ticket waited for is read even past it (the backend holds more than one).
  static constexpr int kHeld = kInFlight + 3;

  struct Report {
    uint64_t read_bytes = 0;      // read from the disk, unbuffered
    uint64_t resident_bytes = 0;  // declined: found in the file cache
    uint64_t declined_bytes = 0;  // declined otherwise: outside the mappings, no unbuffered open, no calibration
    uint64_t failed_bytes = 0;    // a read failed (the backend reads the mapping)
    uint64_t untested_bytes = 0;  // of read_bytes and failed_bytes: read with no probe (reads were in flight)
    uint64_t repeated_bytes = 0;  // of read_bytes: bytes an earlier read had read (a range the backend asked twice)
    uint64_t untaken_bytes = 0;   // tickets ended with no wait: ranges begun (queued ahead) the backend never took
    int reads = 0, resident = 0, declined = 0, failed = 0, untested = 0, repeated = 0, untaken = 0;
    int probes = 0;       // residency probes made (a range probed and then ended unread counts)
    double read_ms = 0;   // wall time with a read in flight
    double probe_ms = 0;  // spent on residency probes and their calibration
    double disk_ms = -1, hit_ms = -1;  // the calibration: a disk read and a cache hit of one page
  };
  Report report() const;
  std::string what() const;  // one line for the load's report

  // What the reads were, kept past them (Engine::load_reads): the report and the bytes the backend took from them (a
  // wait that returned a buffer), as address ranges of the mappings, merged.
  struct Record {
    bool offered = false;  // the open was given these reads
    Report report;
    std::map<uintptr_t, uintptr_t> served;  // first byte -> one past the last
    uint64_t served_within(const void* src, uint64_t bytes) const;  // of src .. src + bytes, the bytes served
  };
  Record record() const;

 private:
  struct Buffer {
    uint8_t* p = nullptr;
    size_t cap = 0;
  };
  enum class State { queued, reading, ready, declined, failed };
  struct Ticket {
    size_t file = 0;      // index into files_
    uint64_t offset = 0;  // in the file
    uint64_t bytes = 0;
    State state = State::queued;
    bool waited = false;  // a wait() is blocked on it: read before the queue
    bool probed = false;  // resident is a probe's answer
    bool resident = false;
    bool served = false;  // a wait returned its buffer (Record::served has its bytes)
    bool taken = false;   // wait() was called on it (Report::untaken counts the tickets ended without)
    Buffer buf;
    size_t lead = 0;  // offset - its page's offset
    std::unique_ptr<os::DirectRead> rd;
  };

  void run();
  // Reader thread, with none of these reads in flight: whether the bytes at offset of file are in the file cache (the
  // calibration on the first call); true where the calibration failed, so that the backend reads the mapping as it
  // would without these reads.
  bool probe(size_t file, uint64_t offset, uint64_t bytes);
  // Reader thread, unlocked: probes ticket id (whose place it copied), then records the answer if it is still queued
  // or the reader's.  Returns whether it probed (an unbuffered open of its file exists).
  bool probe_ticket(std::unique_lock<std::mutex>& lk, int64_t id);
  void calibrate(size_t file, uint64_t offset);
  const os::DirectFile* direct(size_t file);
  Buffer take_buffer(size_t bytes, size_t alignment);  // under mu_
  void give_buffer(Buffer b);                          // under mu_
  uint64_t next_random();
  // Under mu_: adds first .. end to spans, merged; returns the bytes of it spans held before.
  static uint64_t add_span(std::map<uintptr_t, uintptr_t>& spans, uintptr_t first, uintptr_t end);

  std::vector<const os::MappedFile*> files_;
  std::vector<std::unique_ptr<os::DirectFile>> direct_;  // reader thread only
  std::vector<bool> direct_tried_;
  const Probe probe_;
  uint64_t rng_;                     // reader thread only, as are the three below
  bool calibrated_ = false;
  double disk_ms_ = -1, hit_ms_ = -1;  // the calibration (report_ has a copy)

  flyx_file_reads abi_{};
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::map<int64_t, Ticket> tickets_;
  std::deque<int64_t> queue_;     // queued tickets, in the order begun
  std::deque<int64_t> reading_;   // in flight, in the order issued
  int held_ = 0;                  // tickets issued and not ended
  std::vector<Buffer> free_;
  int64_t next_ticket_ = 1;
  bool stop_ = false;
  Report report_;
  std::map<uintptr_t, uintptr_t> read_;    // the bytes read from the disk (Report::repeated_bytes)
  std::map<uintptr_t, uintptr_t> served_;  // Record::served
  double busy_since_ = -1;
  std::thread thread_;
};

}  // namespace flyx
