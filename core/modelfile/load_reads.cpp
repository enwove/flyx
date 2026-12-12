// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/modelfile/load_reads.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iterator>

namespace flyx {

namespace {

uint64_t splitmix64(uint64_t& state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// Differs from one LoadReads to the next in a process and between processes.
uint64_t fresh_seed() {
  static std::atomic<uint64_t> opens{0};
  return uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) ^ (opens.fetch_add(1) << 40);
}

double median3(double a, double b, double c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); }

}  // namespace

bool page_resident(double probe_ms, double disk_ms, double hit_ms) {
  if (!(probe_ms >= 0) || !(hit_ms >= 0) || !(disk_ms > hit_ms)) return false;
  return probe_ms < std::sqrt(disk_ms * hit_ms);
}

LoadReads::LoadReads(std::vector<const os::MappedFile*> files, Probe probe, uint64_t seed)
    : files_(std::move(files)),
      direct_(files_.size()),
      direct_tried_(files_.size(), false),
      probe_(probe),
      rng_(seed ? seed : fresh_seed()) {
  // Nothing throws across the C ABI: a ticket that cannot be made is declined, a wait that fails reads the mapping.
  abi_.ctx = this;
  abi_.begin = [](void* c, const void* src, uint64_t bytes) -> int64_t {
    try {
      return static_cast<LoadReads*>(c)->begin(src, bytes);
    } catch (...) {
      return 0;
    }
  };
  abi_.wait = [](void* c, int64_t ticket) -> const void* {
    try {
      return static_cast<LoadReads*>(c)->wait(ticket);
    } catch (...) {
      return nullptr;
    }
  };
  abi_.end = [](void* c, int64_t ticket) {
    try {
      static_cast<LoadReads*>(c)->end(ticket);
    } catch (...) {
    }
  };
  thread_ = std::thread([this] { run(); });
}

LoadReads::~LoadReads() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  thread_.join();  // the reads in flight are done
  for (auto& [id, t] : tickets_) os::DirectFile::free_aligned(t.buf.p);
  for (Buffer& b : free_) os::DirectFile::free_aligned(b.p);
}

int64_t LoadReads::begin(const void* src, uint64_t bytes) {
  const auto at = reinterpret_cast<uintptr_t>(src);
  for (size_t i = 0; src && bytes && bytes <= FLYX_FILE_READS_MAX_BYTES && i < files_.size(); ++i) {
    const auto base = reinterpret_cast<uintptr_t>(files_[i]->data());
    const uint64_t size = files_[i]->size();
    if (!base || at < base || bytes > size || at - base > size - bytes) continue;
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) break;
    const int64_t id = next_ticket_++;
    Ticket& t = tickets_[id];
    t.file = i;
    t.offset = at - base;
    t.bytes = bytes;
    queue_.push_back(id);
    cv_.notify_all();
    return id;
  }
  std::lock_guard<std::mutex> lk(mu_);
  report_.declined_bytes += bytes;
  ++report_.declined;
  return 0;
}

const void* LoadReads::wait(int64_t ticket) {
  std::unique_lock<std::mutex> lk(mu_);
  const auto it = tickets_.find(ticket);
  if (it == tickets_.end()) return nullptr;
  Ticket& t = it->second;
  t.taken = true;
  auto pending = [&] { return t.state == State::queued || t.state == State::reading; };
  if (pending()) {
    t.waited = true;
    cv_.notify_all();
    cv_.wait(lk, [&] { return !pending(); });
  }
  if (t.state != State::ready) return nullptr;
  if (!t.served) {
    t.served = true;
    const uintptr_t first = reinterpret_cast<uintptr_t>(files_[t.file]->data()) + t.offset;
    add_span(served_, first, first + t.bytes);
  }
  return t.buf.p + t.lead;
}

void LoadReads::end(int64_t ticket) {
  std::unique_lock<std::mutex> lk(mu_);
  const auto it = tickets_.find(ticket);
  if (it == tickets_.end()) return;
  Ticket& t = it->second;
  if (!t.taken) {
    report_.untaken_bytes += t.bytes;
    ++report_.untaken;
  }
  if (t.state == State::queued) {
    queue_.erase(std::find(queue_.begin(), queue_.end(), ticket));
  } else {
    cv_.wait(lk, [&] { return t.state != State::reading; });  // its buffer is the disk's until then
    if (t.state == State::ready) {
      give_buffer(t.buf);
      --held_;
    }
  }
  tickets_.erase(it);
  cv_.notify_all();
}

void LoadReads::release_idle_buffers() {
  std::lock_guard<std::mutex> lk(mu_);
  for (Buffer& b : free_) os::DirectFile::free_aligned(b.p);
  free_.clear();
}

LoadReads::Report LoadReads::report() const {
  std::lock_guard<std::mutex> lk(mu_);
  return report_;
}

LoadReads::Record LoadReads::record() const {
  std::lock_guard<std::mutex> lk(mu_);
  Record r;
  r.offered = true;
  r.report = report_;
  r.served = served_;
  return r;
}

uint64_t LoadReads::Record::served_within(const void* src, uint64_t bytes) const {
  const auto first = reinterpret_cast<uintptr_t>(src), end = first + bytes;
  uint64_t n = 0;
  auto it = served.upper_bound(first);
  if (it != served.begin()) --it;
  for (; it != served.end() && it->first < end; ++it) {
    const uintptr_t a = std::max(it->first, first), b = std::min(it->second, end);
    if (b > a) n += b - a;
  }
  return n;
}

uint64_t LoadReads::add_span(std::map<uintptr_t, uintptr_t>& spans, uintptr_t first, uintptr_t end) {
  uint64_t before = 0;
  uintptr_t lo = first, hi = end;
  auto it = spans.upper_bound(first);
  if (it != spans.begin() && std::prev(it)->second >= first) --it;  // reaches first from below
  while (it != spans.end() && it->first <= end) {
    const uintptr_t a = std::max(it->first, first), b = std::min(it->second, end);
    if (b > a) before += b - a;
    lo = std::min(lo, it->first);
    hi = std::max(hi, it->second);
    it = spans.erase(it);
  }
  spans[lo] = hi;
  return before;
}

std::string LoadReads::what() const {
  const Report r = report();
  auto gb = [](uint64_t b) { return double(b) / 1e9; };
  char line[768];
  std::snprintf(line, sizeof line,
                "%.2f GB read from the disk unbuffered in %d reads (%.2f GB/s while reading), %.2f GB in %d ranges "
                "found in the file cache, %.2f GB in %d ranges declined, %.2f GB in %d failed reads; %d residency "
                "probes with no read in flight, %.0f ms (a page from the disk %.3f ms, from the cache %.3f ms), %.2f GB "
                "in %d ranges read untested while reads were in flight, %.2f GB read again in %d reads, %.2f GB in %d "
                "ranges begun and never taken",
                gb(r.read_bytes), r.reads, r.read_ms > 0 ? gb(r.read_bytes) / (r.read_ms / 1e3) : 0.0,
                gb(r.resident_bytes), r.resident, gb(r.declined_bytes), r.declined, gb(r.failed_bytes), r.failed,
                r.probes, r.probe_ms, r.disk_ms, r.hit_ms, gb(r.untested_bytes), r.untested, gb(r.repeated_bytes),
                r.repeated, gb(r.untaken_bytes), r.untaken);
  return line;
}

uint64_t LoadReads::next_random() { return splitmix64(rng_); }

const os::DirectFile* LoadReads::direct(size_t file) {
  if (!direct_tried_[file]) {
    direct_tried_[file] = true;
    direct_[file] = files_[file]->open_unbuffered();
  }
  return direct_[file].get();
}

void LoadReads::calibrate(size_t file, uint64_t offset) {
  calibrated_ = true;
  const os::DirectFile* df = direct(file);
  const os::MappedFile& m = *files_[file];
  const size_t page = df->alignment();
  const uint64_t pages = (m.size() + page - 1) / page;
  uint8_t* buf = static_cast<uint8_t*>(os::DirectFile::alloc_aligned(page, page));
  if (!buf || !pages) {
    os::DirectFile::free_aligned(buf);
    return;
  }
  double disk[3], hit[3];
  bool ok = true;
  for (int i = 0; i < 3 && ok; ++i) {
    // The first at the range asked for, the others anywhere in the file.
    const uint64_t at = (i == 0 ? offset / page : next_random() % pages) * page;
    const double t0 = os::now_ms();
    ok = df->read_pages(at, buf, page);
    disk[i] = os::now_ms() - t0;
    const double first = m.cached_page_read_ms(at);  // from the disk where the cache lacks it, which brings it there
    hit[i] = m.cached_page_read_ms(at);
    ok = ok && first >= 0 && hit[i] >= 0;
  }
  os::DirectFile::free_aligned(buf);
  if (!ok) return;
  disk_ms_ = median3(disk[0], disk[1], disk[2]);
  hit_ms_ = median3(hit[0], hit[1], hit[2]);
}

bool LoadReads::probe(size_t file, uint64_t offset, uint64_t bytes) {
  if (!calibrated_) calibrate(file, offset);
  if (!(disk_ms_ > hit_ms_ && hit_ms_ >= 0)) return true;  // no judgement: the mapping, as before
  const size_t page = direct_[file]->alignment();
  const uint64_t first = offset / page, last = (offset + bytes - 1) / page;
  const uint64_t at = (first + next_random() % (last - first + 1)) * page;
  return page_resident(files_[file]->cached_page_read_ms(at), disk_ms_, hit_ms_);
}

bool LoadReads::probe_ticket(std::unique_lock<std::mutex>& lk, int64_t id) {
  const Ticket& t = tickets_.at(id);
  const size_t file = t.file;
  const uint64_t offset = t.offset, bytes = t.bytes;
  lk.unlock();
  const os::DirectFile* df = direct(file);
  const double t0 = os::now_ms();
  const bool resident = df && probe(file, offset, bytes);
  const double ms = os::now_ms() - t0;
  lk.lock();
  report_.probe_ms += ms;
  report_.disk_ms = disk_ms_;
  report_.hit_ms = hit_ms_;
  if (!df) return false;
  ++report_.probes;
  if (const auto it = tickets_.find(id); it != tickets_.end()) {  // ended meanwhile: gone
    it->second.probed = true;
    it->second.resident = resident;
  }
  return true;
}

LoadReads::Buffer LoadReads::take_buffer(size_t bytes, size_t alignment) {
  auto best = free_.end();
  for (auto it = free_.begin(); it != free_.end(); ++it)
    if (it->cap >= bytes && reinterpret_cast<uintptr_t>(it->p) % alignment == 0 &&
        (best == free_.end() || it->cap < best->cap))
      best = it;
  if (best != free_.end()) {
    const Buffer b = *best;
    free_.erase(best);
    return b;
  }
  // None fits: drop the largest free one (smaller than this), so that the buffers stay as many as the reads held.
  size_t cap = bytes;
  if (!free_.empty()) {
    auto largest = std::max_element(free_.begin(), free_.end(), [](const Buffer& a, const Buffer& b) {
      return a.cap < b.cap;
    });
    os::DirectFile::free_aligned(largest->p);
    free_.erase(largest);
  }
  Buffer b;  // at the file's own alignment (its volume's sector size where that is larger than a page)
  const size_t align = std::max(alignment, os::DirectFile::kDefaultAlignment);
  b.p = static_cast<uint8_t*>(os::DirectFile::alloc_aligned(cap, align));
  b.cap = b.p ? cap : 0;
  return b;
}

void LoadReads::give_buffer(Buffer b) {
  if (b.p) free_.push_back(b);
}

void LoadReads::run() {
  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    int64_t next = 0;
    if (!stop_ && int(reading_.size()) < kInFlight) {
      for (const int64_t id : queue_)
        if (tickets_.at(id).waited) {
          next = id;
          break;
        }
      if (!next && !queue_.empty() && held_ < kHeld) next = queue_.front();
    }
    if (next) {
      queue_.erase(std::find(queue_.begin(), queue_.end(), next));
      Ticket& t = tickets_.at(next);  // the reader's from here: end() waits while it is reading
      t.state = State::reading;
      ++held_;
      // Probed now only with no read in flight (Probe); behind one it is read untested.
      if (probe_ == Probe::timed && !t.probed && reading_.empty()) probe_ticket(lk, next);
      lk.unlock();
      const os::DirectFile* df = direct(t.file);
      lk.lock();
      // A calibration that found the disk no slower than the cache judges nothing: the mapping, as before.
      const bool judged = !calibrated_ || (disk_ms_ > hit_ms_ && hit_ms_ >= 0);
      const bool resident = probe_ == Probe::timed && ((t.probed && t.resident) || !judged);
      if (!df || resident) {
        t.state = State::declined;
        --held_;
        (resident ? report_.resident_bytes : report_.declined_bytes) += t.bytes;
        ++(resident ? report_.resident : report_.declined);
        cv_.notify_all();
        continue;
      }
      const size_t page = df->alignment();
      const uint64_t at = t.offset / page * page;
      t.lead = size_t(t.offset - at);
      const size_t len = (t.lead + size_t(t.bytes) + page - 1) / page * page;
      t.buf = take_buffer(len, page);
      bool begun = false;
      if (t.buf.p) {
        t.rd = std::make_unique<os::DirectRead>();
        lk.unlock();
        begun = df->begin_read(at, t.buf.p, len, t.rd.get());
        lk.lock();
      }
      if (!begun) {
        give_buffer(t.buf);
        t.buf = {};
        t.rd.reset();
        t.state = State::failed;
        --held_;
        report_.failed_bytes += t.bytes;
        ++report_.failed;
        cv_.notify_all();
        continue;
      }
      if (probe_ == Probe::timed && !t.probed) {
        report_.untested_bytes += t.bytes;
        ++report_.untested;
      }
      if (reading_.empty()) busy_since_ = os::now_ms();
      reading_.push_back(next);
      continue;
    }
    if (!reading_.empty()) {
      const int64_t id = reading_.front();
      Ticket& t = tickets_.at(id);
      const os::DirectFile* df = direct_[t.file].get();
      lk.unlock();
      const bool ok = df->end_read(t.rd.get());
      lk.lock();
      reading_.pop_front();
      t.rd.reset();
      if (ok) {
        t.state = State::ready;
        report_.read_bytes += t.bytes;
        ++report_.reads;
        const uintptr_t first = reinterpret_cast<uintptr_t>(files_[t.file]->data()) + t.offset;
        if (const uint64_t before = add_span(read_, first, first + t.bytes)) {
          report_.repeated_bytes += before;
          ++report_.repeated;
        }
      } else {
        give_buffer(t.buf);
        t.buf = {};
        t.state = State::failed;
        --held_;
        report_.failed_bytes += t.bytes;
        ++report_.failed;
      }
      if (reading_.empty()) report_.read_ms += os::now_ms() - busy_since_;
      cv_.notify_all();
      continue;
    }
    if (stop_) break;
    // Nothing in flight and nothing to issue (the buffers held, or nothing queued): probe the queued tickets in
    // turn while that lasts, one a pass, so that a ticket waited for or a buffer given back is taken up at once.
    if (probe_ == Probe::timed) {
      int64_t unprobed = 0;
      for (const int64_t id : queue_)
        if (!tickets_.at(id).probed) {
          unprobed = id;
          break;
        }
      if (unprobed && probe_ticket(lk, unprobed)) continue;
    }
    cv_.wait(lk);
  }
  for (const int64_t id : queue_) tickets_.at(id).state = State::declined;  // never read: the backend reads the mapping
  queue_.clear();
  cv_.notify_all();
}

}  // namespace flyx
