// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/session/store.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <new>
#include <random>
#include <string_view>

#include "core/interfaces/read_number.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/host_keep.h"
#include "core/resources/ledger.h"
#include "core/vision/media_span.h"

namespace flyx {

namespace {

namespace fs = std::filesystem;
constexpr char kDiskFailed[] = "snapshot disk writes disabled after a write failure";
using os::from_path;
using os::to_path;

int snapshot_owner(std::string_view name) {
  constexpr std::string_view prefix = "flyx-snapshots-";
  if (!name.starts_with(prefix)) return 0;
  name.remove_prefix(prefix.size());
  const size_t dash = name.find('-');
  if (dash == 0 || dash == name.npos || name.front() == '0') return 0;
  const auto nonce = name.substr(dash + 1);
  if (nonce.size() != 16 || nonce.find_first_not_of("0123456789abcdef") != nonce.npos) return 0;
  int pid = 0;
  interfaces::read_number(name.substr(0, dash), &pid);
  return pid;
}

uint64_t mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Fast 4-lane 64-bit checksum for verifying disk snapshot pieces against corruption or torn writes.
uint64_t piece_hash(const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h0 = 0x9e3779b97f4a7c15ull ^ uint64_t(n);
  uint64_t h1 = 0xbf58476d1ce4e5b9ull + uint64_t(n);
  uint64_t h2 = 0x94d049bb133111ebull ^ (uint64_t(n) << 17);
  uint64_t h3 = 0xd6e8feb86659fd93ull - uint64_t(n);
  size_t i = 0;
  while (i + 32 <= n) {
    uint64_t w0, w1, w2, w3;
    std::memcpy(&w0, p + i, 8);
    std::memcpy(&w1, p + i + 8, 8);
    std::memcpy(&w2, p + i + 16, 8);
    std::memcpy(&w3, p + i + 24, 8);
    h0 = (h0 ^ w0) * 0x9e3779b185ebca87ull;
    h0 = (h0 << 31) | (h0 >> 33);
    h1 = (h1 ^ w1) * 0xc2b2ae3d27d4eb4full;
    h1 = (h1 << 29) | (h1 >> 35);
    h2 = (h2 ^ w2) * 0x165667b19e3779f9ull;
    h2 = (h2 << 33) | (h2 >> 31);
    h3 = (h3 ^ w3) * 0x85ebca77c2b2ae63ull;
    h3 = (h3 << 27) | (h3 >> 37);
    i += 32;
  }
  uint64_t h = mix64(h0 ^ (h1 << 1) ^ (h2 << 2) ^ (h3 << 3));
  while (i + 8 <= n) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = mix64(h ^ w);
    i += 8;
  }
  if (i < n) {
    uint64_t tail = 0;
    std::memcpy(&tail, p + i, n - i);
    h = mix64(h ^ tail ^ (uint64_t(n - i) << 56));
  }
  return mix64(h ^ uint64_t(n));
}

uint64_t reclaim_snapshots(const fs::path& dir) {
  uint64_t freed = 0;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code file_error;
    if (!fs::is_regular_file(it->symlink_status(file_error))) continue;
    const std::string name = from_path(it->path().filename());
    const size_t digits = name.find_first_not_of("0123456789");
    const bool is_snap = digits != name.npos && (name.compare(digits, name.npos, ".snapshot") == 0 ||
                                                 name.compare(digits, name.npos, ".snapshot.tmp") == 0);
    if (digits == 0 || name.front() == '0' || !is_snap) continue;
    const auto bytes = it->file_size(file_error);
    if (!file_error && fs::remove(it->path(), file_error)) freed += bytes;
  }
  fs::remove(dir, ec);  // only if empty: unfamiliar files and subdirectories stay
  return freed;
}

}  // namespace

HostBuffer::HostBuffer(const flyx_backend_api* api, uint64_t bytes) {
  if (bytes == 0) return;
  if (api && api->host_alloc) {
    p_ = static_cast<uint8_t*>(api->host_alloc(bytes));
    if (p_) {
      api_ = api;
      cap_ = bytes;
      return;
    }
    // Pinning failed: only fall back to pageable host RAM when live host headroom can absorb it
    // without consuming the last OS commit.
    const os::HostMemory mem = os::host_memory();
    if (mem.total > 0) {
      const uint64_t keep = plan::host_keep(mem, {});
      const uint64_t headroom = mem.available > keep ? mem.available - keep : 0;
      if (headroom < bytes) return;
    }
  }
  p_ = new (std::nothrow) uint8_t[bytes];
  if (p_) cap_ = bytes;
}

HostBuffer& HostBuffer::operator=(HostBuffer&& o) noexcept {
  if (this != &o) {
    reset();
    api_ = std::exchange(o.api_, nullptr);
    p_ = std::exchange(o.p_, nullptr);
    cap_ = std::exchange(o.cap_, 0);
  }
  return *this;
}

void HostBuffer::reset() {
  if (api_) api_->host_free(p_);
  else delete[] p_;
  api_ = nullptr;
  p_ = nullptr;
  cap_ = 0;
}

bool SnapshotStore::Entry::backend_owned() const {
  return std::any_of(pieces.begin(), pieces.end(), [](const HostBuffer& p) { return p.backend_owned(); });
}

SnapshotStore::~SnapshotStore() {
  std::deque<WriteBatch> dropped;
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
    dropped.swap(queue_);  // not begun: their snapshots go with the store
  }
  cv_.notify_all();
  if (writer_.joinable()) writer_.join();
  dropped.clear();
  clear_bounce_pool();
  if (!disk_dir_.empty()) {
    std::error_code ec;
    fs::remove_all(to_path(disk_dir_), ec);
  }
}

bool SnapshotStore::set_disk(const std::string& dir, uint64_t budget, std::string* err) {
  if (!disk_dir_.empty()) return *err = "the store has a disk tier already", false;
  // The directories of processes that ended without removing theirs (killed, crashed: a destructor that did not run)
  // go first, or every such end leaves gigabytes behind.  A directory names its process.
  std::error_code ec;
  for (fs::directory_iterator it(to_path(dir), ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code entry_error;
    if (!fs::is_directory(it->symlink_status(entry_error))) continue;
    const int pid = snapshot_owner(from_path(it->path().filename()));
    if (pid > 0 && pid != os::process_id() && !os::process_running(pid)) stale_freed_ += reclaim_snapshots(it->path());
  }
  std::random_device rd;
  char name[64];
  std::snprintf(name, sizeof(name), "flyx-snapshots-%d-%08x%08x", os::process_id(), rd(), rd());  // this process's own
  const fs::path d = to_path(dir) / name;
  ec.clear();
  fs::create_directories(d, ec);
  if (ec) return *err = "cannot make " + from_path(d) + ": " + ec.message(), false;
  disk_dir_ = from_path(d);
  disk_budget_ = budget;
  writer_ = std::thread([this] { writer(); });
  return true;
}

int SnapshotStore::on_disk() const {
  int n = 0;
  for (const auto& e : entries_) n += !e->file.empty();
  return n;
}

HostBuffer SnapshotStore::acquire_bounce(const flyx_backend_api* api, uint64_t piece) {
  const flyx_backend_api* want_api = (api && api->host_alloc) ? api : nullptr;
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (size_t i = bounce_pool_.size(); i-- > 0;) {
      if (bounce_pool_[i].capacity() == piece && bounce_pool_[i].api() == want_api) {
        HostBuffer b = std::move(bounce_pool_[i]);
        bounce_pool_.erase(bounce_pool_.begin() + static_cast<std::ptrdiff_t>(i));
        return b;
      }
    }
  }
  return HostBuffer(api, piece);
}

void SnapshotStore::recycle_bounce_locked(std::vector<HostBuffer>& bufs, std::vector<HostBuffer>* excess) {
  for (auto& b : bufs) {
    if (!b.get()) continue;
    if (!stop_ && b.capacity() == piece_) {
      if (bounce_pool_.size() < kBounce + 1) {
        bounce_pool_.push_back(std::move(b));
        continue;
      }
      if (b.backend_owned()) {
        auto plain = std::find_if(bounce_pool_.begin(), bounce_pool_.end(),
                                  [](const HostBuffer& x) { return !x.backend_owned(); });
        if (plain != bounce_pool_.end()) {
          excess->push_back(std::move(*plain));
          *plain = std::move(b);
          continue;
        }
      }
    }
    excess->push_back(std::move(b));
  }
  bufs.clear();
}

void SnapshotStore::release_bounce(std::vector<HostBuffer>& bufs) {
  if (bufs.empty()) return;
  std::vector<HostBuffer> excess;
  {
    std::lock_guard<std::mutex> lock(mu_);
    recycle_bounce_locked(bufs, &excess);
  }
  // excess destructs outside mu_ so host_free never runs under the store lock.
}

void SnapshotStore::release_bounce(HostBuffer& buf) {
  if (!buf.get()) return;
  std::vector<HostBuffer> one;
  one.push_back(std::move(buf));
  release_bounce(one);
}

uint64_t SnapshotStore::clear_bounce_pool() {
  std::vector<HostBuffer> discard;
  {
    std::lock_guard<std::mutex> lock(mu_);
    discard.swap(bounce_pool_);
  }
  uint64_t freed = 0;
  for (const HostBuffer& b : discard) freed += b.capacity();
  return freed;
  // discard destructs outside mu_.
}

void SnapshotStore::writer() {
  os::RandomAccessFile active_file;
  std::shared_ptr<Spill> active_spill;
  auto close_active = [&] {
    if (active_spill) {
      active_file.close();
      active_spill.reset();
    }
  };
  std::unique_lock<std::mutex> lock(mu_);
  for (;;) {
    cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
    if (stop_) {
      lock.unlock();
      close_active();
      return;
    }
    WriteBatch batch = std::move(queue_.front());
    queue_.pop_front();
    lock.unlock();
    const auto& s = batch.target;
    const size_t staged = batch.buffers.size();
    const std::string tmp_path = s->path + ".tmp";
    if (batch.cancel) {
      if (active_spill == s) close_active();
      std::error_code ignored;
      fs::remove(to_path(tmp_path), ignored);
      std::vector<HostBuffer> excess;
      lock.lock();
      staged_ -= staged;
      recycle_bounce_locked(batch.buffers, &excess);
      if (batch.last && s->state.load(std::memory_order_relaxed) == 0)
        s->state.store(2, std::memory_order_release);
      cv_.notify_all();
      if (!excess.empty()) {
        lock.unlock();
        excess.clear();
        lock.lock();
      }
      continue;
    }
    if (active_spill && active_spill != s) close_active();
    std::string err;
    const size_t count = staged ? staged : s->at.size();
    if (disk_failed_.load(std::memory_order_acquire)) err = kDiskFailed;
    bool ok = err.empty();
    if (ok && active_spill != s) {
      std::error_code ec;
      if (fs::exists(to_path(s->path), ec) || ec) {
        err = s->path + ": " + (ec ? ec.message() : "target already exists");
        ok = false;
      } else if (!active_file.open(tmp_path, s->bytes, &err)) {
        ok = false;
      } else {
        active_spill = s;
      }
    }
    for (size_t i = 0; ok && i < count; ++i) {
      const size_t piece_idx = batch.first + i;
      const uint64_t off = uint64_t(piece_idx) * s->piece;
      const size_t len = size_t(std::min(s->piece, s->bytes - off));
      const void* data = staged ? batch.buffers[i].get() : s->at[i];
      if (piece_idx < s->piece_hashes.size()) s->piece_hashes[piece_idx] = piece_hash(data, len);
      ok = active_file.write_at(off, data, len, &err);
    }
    if (!ok || batch.last) close_active();
    if (ok && batch.last) {
      std::error_code ec;
      fs::rename(to_path(tmp_path), to_path(s->path), ec);
      if (ec) {
        ok = false;
        err = s->path + ": " + ec.message();
      }
    }
    if (!ok) {
      std::error_code ignored;
      fs::remove(to_path(tmp_path), ignored);
    }
    std::vector<HostBuffer> excess;
    lock.lock();
    staged_ -= staged;
    recycle_bounce_locked(batch.buffers, &excess);
    if (!ok) {
      disk_failed_.store(true, std::memory_order_release);
      if (s->error.empty()) s->error = std::move(err);
    }
    if (batch.last) s->state.store(ok ? 1 : 2, std::memory_order_release);
    cv_.notify_all();
    if (!excess.empty()) {
      lock.unlock();
      excess.clear();
      lock.lock();
    }
  }
}

void SnapshotStore::enqueue(WriteBatch batch) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    staged_ += batch.buffers.size();
    queue_.push_back(std::move(batch));
  }
  cv_.notify_all();
}

bool SnapshotStore::ready(const std::shared_ptr<Spill>& job) {
  if (!job) return true;
  const int st = job->state.load(std::memory_order_acquire);
  if (st != 0) return st == 1;
  std::unique_lock<std::mutex> lock(mu_);
  cv_.wait(lock, [&] { return job->state.load(std::memory_order_acquire) != 0; });
  return job->state.load(std::memory_order_acquire) == 1;
}

bool SnapshotStore::finish_range_write(Entry* e) {
  if (!e->range_write) return true;
  if (!ready(e->range_write)) return false;
  e->piece_hashes = std::move(e->range_write->piece_hashes);
  e->range_write.reset();
  return true;
}

SnapshotStore::Entry* SnapshotStore::by_id(uint64_t id) const {
  if (!id) return nullptr;
  const auto it = by_id_.find(id);
  return it == by_id_.end() ? nullptr : it->second;
}

uint64_t SnapshotStore::ancestor(uint64_t tip, size_t retained) const {
  if (!disk_enabled()) return 0;
  for (Entry* e = by_id(tip); e; e = by_id(e->parent))
    if (e->prefix.size() <= retained) return e->disk_id;
  return 0;
}

namespace {
// Whether capture `e` is the start of a checkpoint of `prefix`, and whether it is all of it, as a checkpoint to resume
// from, with its pre-head vector where one is asked for.
bool starts(const SnapshotStore::Entry& e, const std::vector<int32_t>& prefix,
            const std::vector<interfaces::MediaSpan>& media) {
  return vision::media_prefix_equal(e.prefix, e.media, prefix, media);
}
bool holds(const SnapshotStore::Entry& e, const std::vector<int32_t>& prefix,
           const std::vector<interfaces::MediaSpan>& media, bool staging_only, bool has_head) {
  return e.prefix.size() == prefix.size() && e.media == media && (staging_only || !e.staging_only) &&
         (!has_head || e.has_head);
}
}  // namespace

SnapshotStore::Captured SnapshotStore::captured(uint64_t tip, const std::vector<int32_t>& prefix,
                                                const std::vector<interfaces::MediaSpan>& media, bool has_head) const {
  const Entry* e = by_id(ancestor(tip, prefix.size()));
  while (e && !starts(*e, prefix, media)) e = by_id(e->parent);
  if (!e) return {};
  return {int(e->prefix.size()), holds(*e, prefix, media, /*staging_only=*/false, has_head)};
}

bool SnapshotStore::available(Entry& entry, std::unordered_map<const Entry*, bool>* cache) {
  std::vector<Entry*> visited;
  Entry* e = &entry;
  bool ok = true;
  for (;;) {
    if (cache) {
      if (const auto it = cache->find(e); it != cache->end()) {
        ok = it->second;
        break;
      }
      visited.push_back(e);
    }
    if (!finish_range_write(e)) {
      ok = false;
      break;
    }
    if (!e->file.empty()) {
      std::error_code ec;
      if (fs::file_size(to_path(e->file), ec) != e->bytes || ec) {
        ok = false;
        break;
      }
    }
    if (!e->parent) break;
    e = by_id(e->parent);
    if (!e) {
      ok = false;
      break;
    }
  }
  if (cache)
    for (Entry* v : visited) (*cache)[v] = ok;
  return ok;
}

double SnapshotStore::entry_score(const Entry& e) const {
  if (e.staging_only) return 0.0;
  return CkptValueStats::score(e.prefix.size(), stats_.hit_rate(e.kind), e.bytes);
}

bool SnapshotStore::evict_before(const Entry& a, const Entry& b) const {
  const double sa = entry_score(a), sb = entry_score(b);
  if (sa != sb) return sa < sb;
  return a.used < b.used;
}

bool SnapshotStore::disk_room(uint64_t bytes, const Entry* restore, const Entry* parent) {
  if (!disk_enabled() || bytes > disk_budget_) return false;
  while (disk_bytes_ > disk_budget_ - bytes) {  // evict lowest-value leaves first, preserving lineage
    if (!disk_enabled()) return false;
    size_t victim = entries_.size();
    for (size_t i = 0; i < entries_.size(); ++i) {
      const Entry* x = entries_[i].get();
      if (!x->file.empty() && !x->children && x != restore && x != parent &&
          (victim == entries_.size() || evict_before(*x, *entries_[victim]))) victim = i;
    }
    if (victim == entries_.size()) return false;  // the rest of the disk's budget is being written
    drop(victim);
  }
  return true;
}

void SnapshotStore::recycle_pieces(std::vector<HostBuffer>& pieces) {
  for (auto& p : pieces) spare_.push_back(std::move(p));
  pieces.clear();
}

void SnapshotStore::set_entry_pieces(Entry* e, std::vector<HostBuffer> pieces) {
  e->pieces = std::move(pieces);
  e->at.clear();
  e->at.reserve(e->pieces.size());
  for (auto& p : e->pieces) e->at.push_back(p.get());
}

std::string SnapshotStore::next_snapshot_path() {
  return disk_dir_ + "/" + std::to_string(++files_) + ".snapshot";
}

bool SnapshotStore::start_spill(Entry* e, const Entry* restore) {
  if (disk_dir_.empty() || e->spill || !e->file.empty() || e->pieces.empty() || !disk_room(e->bytes, restore)) return false;
  auto s = std::make_shared<Spill>();
  s->at.assign(e->at.begin(), e->at.end());
  s->piece_hashes.assign(e->at.size(), 0);
  s->bytes = e->bytes;
  s->piece = e->piece;
  s->path = next_snapshot_path();
  disk_bytes_ += e->bytes;
  e->spill = s;
  enqueue({s, {}});
  return true;
}

void SnapshotStore::reap() {
  for (auto& x : entries_) {
    Entry* e = x.get();
    if (e->spill) {
      const int state = e->spill->state.load(std::memory_order_acquire);
      if (state != 0) {
        if (state == 1) {  // on disk: its memory goes back to the spares
          e->file = e->spill->path;
          e->piece_hashes = std::move(e->spill->piece_hashes);
          bytes_ -= e->bytes;
          recycle_pieces(e->pieces);
          e->at.clear();
        } else {  // not written (the disk full?): it stays in memory, and the disk takes no more
          remove_file(e->spill->path, e->bytes);
        }
        e->spill.reset();
      }
    }
    if (e->range_write && e->range_write->state.load(std::memory_order_acquire) == 1) {
      e->piece_hashes = std::move(e->range_write->piece_hashes);
      e->range_write.reset();
    }
  }
}

void SnapshotStore::wait_spill(Entry* e) {
  const std::shared_ptr<Spill> s = e->spill;
  if (!s) return;
  ready(s);
  reap();
}

void SnapshotStore::settle() {
  for (auto& e : entries_) {
    wait_spill(e.get());
    finish_range_write(e.get());
  }
  if (writer_.joinable()) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return queue_.empty() && staged_ == 0; });
  }
  discard_failed_ranges();
}

void SnapshotStore::remove_file(const std::string& path, uint64_t charged) {
  std::error_code ec;
  fs::remove(to_path(path), ec);
  if (!ec) disk_bytes_ -= charged;  // an inaccessible file may still occupy its full reservation
}

void SnapshotStore::discard_failed_ranges() {
  if (!disk_failed_.load(std::memory_order_acquire)) return;
  for (size_t i = entries_.size(); i-- > 0;) {
    const auto& job = entries_[i]->range_write;
    if (!job || job->state.load(std::memory_order_acquire) != 2) continue;
    // A child can only attach after this job succeeds. A failed range is always a leaf.
    drop(i);
  }
}

void SnapshotStore::spill_some(const Entry* restore) {
  if (!disk_enabled()) return;
  // The snapshots staying in memory, past three quarters of its budget: the lowest-value ones start for the
  // disk, keeping the highest-value entries in RAM.
  uint64_t staying = 0;
  int count = 0;
  for (const auto& e : entries_)
    if (e->file.empty() && !e->spill) staying += e->bytes, ++count;
  while (staying > budget_ / 4 * 3 && count > 1) {
    Entry* victim = nullptr;
    for (const auto& e : entries_)
      if (e->file.empty() && !e->spill && e.get() != restore && (!victim || evict_before(*e, *victim)))
        victim = e.get();
    if (!victim || !start_spill(victim, restore)) return;
    staying -= victim->bytes;
    --count;
  }
}

bool SnapshotStore::put(const flyx_backend_api* api, flyx_seq* seq, int slot, const std::vector<int32_t>& prefix,
                        std::string* why, const PutOptions& opts) {
  std::shared_ptr<const History> history = opts.history;
  bool* on_disk = opts.on_disk;
  uint64_t* disk_tip = opts.disk_tip;
  const bool staging_only = opts.staging_only;
  const Entry* restore = opts.restore;
  static const std::vector<interfaces::MediaSpan> kEmptyMedia;
  const auto& media = opts.media ? *opts.media : kEmptyMedia;
  reap();
  discard_failed_ranges();
  if (restore &&
      std::none_of(entries_.begin(), entries_.end(), [restore](const auto& x) { return x.get() == restore; }))
    restore = nullptr;
  if (on_disk) *on_disk = false;
  if (disk_failed_.load() && (!budget_ || (disk_tip && !history))) return *why = kDiskFailed, false;
  if (staging_only && (!disk_enabled() || !disk_tip))
    return *why = "staging decoded rows requires a disk lineage", false;
  Entry* parent = disk_tip ? by_id(ancestor(*disk_tip, prefix.size())) : nullptr;
  // The lineage goes on from its furthest capture: one behind that (a state kept inside a pass that ran on past it) is
  // a branch of it.
  auto lineage_at = [&, tip = disk_tip ? *disk_tip : 0](uint64_t captured) {
    const Entry* const furthest = by_id(tip);
    *disk_tip = furthest && furthest->prefix.size() > prefix.size() ? tip : captured;
  };
  while (parent && (!starts(*parent, prefix, media) || !available(*parent))) {
    if (!disk_enabled()) return *why = kDiskFailed, false;
    parent = by_id(parent->parent);
  }
  if (parent && holds(*parent, prefix, media, staging_only, opts.has_head)) {
    if (history) parent->history = std::move(history);
    if (parent->kind == CkptKind::kOther && opts.kind != CkptKind::kOther) parent->kind = opts.kind;
    parent->in_pass = parent->in_pass || opts.in_pass;
    parent->used = ++clock_;
    ++mutation_epoch_;
    lineage_at(parent->disk_id);
    if (on_disk) *on_disk = true;
    return true;
  }
  int begin = parent ? static_cast<int>(parent->prefix.size()) : 0;
  uint64_t bytes = 0;
  if (api->snapshot_bytes(seq, slot, begin, &bytes) != 0) return *why = api->last_error(), false;
  // Proactive anchors go to disk while a conversation is live. Preserve the RAM-first policy for independent
  // parked checkpoints that already fit there.
  const uint64_t held = restore ? restore->pieces.size() * piece_ : 0;
  const uint64_t ram = (budget_ - std::min(held, budget_)) / piece_ * piece_;
  const bool direct = bytes > ram || parent || (disk_enabled() && disk_tip && !history);
  if (direct && restore && !disk_enabled() && fits_in_memory(bytes))
    return *why = "keeping the incoming conversation's checkpoint", false;
  if (direct && !disk_enabled())
    return *why = "a snapshot of " + gb(bytes) + " does not fit the host cache of " + gb(budget_), false;
  // A snapshot of the same tokens and media goes first: this one replaces it, unless the kept one already holds
  // a prompt-end pre-head vector and this one does not.  Their states are the same bits (numerics.md: K); a restart
  // from either is refused where it is from one (kept_state_serves).
  bool in_pass = opts.in_pass;
  for (size_t i = 0; i < entries_.size(); ++i)
    if (!staging_only && entries_[i].get() != restore && !entries_[i]->disk_id &&
        entries_[i]->prefix == prefix && entries_[i]->media == media) {
      if (entries_[i]->has_head && !opts.has_head) {
        if (history) entries_[i]->history = std::move(history);
        if (entries_[i]->kind == CkptKind::kOther && opts.kind != CkptKind::kOther) entries_[i]->kind = opts.kind;
        entries_[i]->in_pass = entries_[i]->in_pass || in_pass;
        entries_[i]->used = ++clock_;
        ++mutation_epoch_;
        return true;
      }
      in_pass = in_pass || entries_[i]->in_pass;
      drop(i);
      break;
    }
  auto e = std::make_unique<Entry>();
  e->piece = piece_;
  e->kind = opts.kind;
  e->staging_only = staging_only;
  e->has_head = opts.has_head;
  e->in_pass = in_pass;
  if (direct) {
    bool room = disk_room(bytes, restore, parent);
    if (!room && parent && disk_enabled()) {
      // A chain's recurrent checkpoints can fill the disk before the latest full snapshot would. Start a new root.
      begin = 0;
      parent = nullptr;
      if (api->snapshot_bytes(seq, slot, begin, &bytes) != 0) return *why = api->last_error(), false;
      room = disk_room(bytes, restore);
    }
    if (!room) return *why = "no room on disk for a snapshot of " + gb(bytes), false;
    if (!put_on_disk(api, seq, slot, begin, bytes, static_cast<int>(prefix.size()), e.get(), why)) return false;
    if (disk_tip) {
      e->parent = parent ? parent->disk_id : 0;
      if (parent) ++parent->children;
      e->disk_id = ++clock_;
      lineage_at(e->disk_id);
    }
  } else {
    std::vector<HostBuffer> pieces;
    if (!take(api, pieces_for(bytes, piece_), &pieces, restore))
      return *why = "no host memory for a snapshot of " + gb(bytes), false;
    set_entry_pieces(e.get(), std::move(pieces));
    const flyx_host_pieces dst = e->view();
    const int pos = api->snapshot_save(seq, slot, 0, &dst, bytes);
    if (pos < 0 || pos != static_cast<int>(prefix.size())) {
      recycle_pieces(e->pieces);
      return *why = pos < 0 ? api->last_error() : "the checkpoint is not where its tokens end", false;
    }
    bytes_ += bytes;
  }
  e->prefix = prefix;
  e->media = media;
  e->history = std::move(history);
  e->bytes = bytes;
  e->used = ++clock_;
  if (!staging_only) stats_.note_created(e->kind);
  Entry* raw = e.get();
  entries_.push_back(std::move(e));
  if (raw->disk_id) by_id_[raw->disk_id] = raw;
  ++mutation_epoch_;
  if (on_disk) *on_disk = direct;
  spill_some(restore);
  return true;
}

bool SnapshotStore::put_on_disk(const flyx_backend_api* api, flyx_seq* seq, int slot, int begin, uint64_t bytes,
                                int expect, Entry* e, std::string* why) {
  const size_t n = pieces_for(bytes, piece_);
  {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return disk_failed_.load(std::memory_order_acquire) || staged_ <= kBounce; });
    if (disk_failed_.load(std::memory_order_acquire)) return *why = kDiskFailed, false;
  }
  HostBuffer head = acquire_bounce(api, piece_);
  if (!head.get()) return *why = "no host memory for the snapshot header", false;
  auto job = std::make_shared<Spill>();
  job->path = next_snapshot_path();
  job->piece_hashes.assign(n, 0);
  job->bytes = bytes;
  job->piece = piece_;
  disk_bytes_ += bytes;
  // Keep the header for all captures. Transfer ownership of it last, so current model rows may change immediately
  // after the call. Two batches fit in the staging limit, overlapping device capture with the previous write.
  std::vector<void*> at(n, nullptr);
  at[0] = head.get();
  std::string error;
  for (size_t first = 1;;) {
    const size_t count = std::min(n - first, kBounce / 2);
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return disk_failed_.load(std::memory_order_acquire) || staged_ + count <= kBounce; });
      if (!job->error.empty()) error = job->error;
      else if (disk_failed_.load(std::memory_order_acquire)) error = kDiskFailed;
    }
    WriteBatch batch{job, {}, first, false};
    batch.buffers.reserve(count);
    for (size_t i = first; error.empty() && i < first + count; ++i) {
      batch.buffers.push_back(acquire_bounce(api, piece_));
      at[i] = batch.buffers.back().get();
      if (!at[i]) error = "no host memory for snapshot staging";
    }
    if (error.empty()) {
      const flyx_host_pieces dst{at.data(), static_cast<int32_t>(n), 0, piece_};
      const int pos = api->snapshot_save(seq, slot, begin, &dst, bytes);
      if (pos != expect) error = pos < 0 ? api->last_error() : "the checkpoint is not where its tokens end";
    }
    if (!error.empty()) {
      release_bounce(batch.buffers);
      break;
    }
    if (count) enqueue(std::move(batch));
    std::fill(at.begin() + first, at.begin() + first + count, nullptr);
    first += count;
    if (first == n) break;
  }
  WriteBatch last{job, {}, 0, true, !error.empty()};
  if (error.empty()) last.buffers.push_back(std::move(head));
  else release_bounce(head);
  enqueue(std::move(last));
  if (!error.empty()) {
    ready(job);
    remove_file(job->path, bytes);
    return *why = "a snapshot to disk: " + error, false;
  }
  e->file = job->path;
  e->range_write = job;
  return true;
}

int SnapshotStore::load_in_parts(const flyx_backend_api* api, flyx_seq* seq, const Entry& e, int32_t anchor,
                                 std::string* err) {
  const size_t n = pieces_for(e.bytes, e.piece);
  if (n == 0) return *err = "empty snapshot", -1;
  const size_t min_needed = n > 1 ? 2 : 1;
  size_t want_bounce = 0;
  {
    // Share the bounded (kBounce + 1) staging allowance with any unrelated in-flight disk writes
    // without stalling for the entire write queue to drain.
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return staged_ + min_needed <= kBounce + 1; });
    const size_t avail = (kBounce + 1) - staged_ - 1;
    want_bounce = n > 1 ? std::min({kBounce, n - 1, avail}) : 0;
  }
  HostBuffer head = acquire_bounce(api, e.piece);
  std::vector<HostBuffer> bounce;
  bounce.reserve(want_bounce);
  auto release_all = [&] {
    release_bounce(bounce);
    release_bounce(head);
  };
  for (size_t i = 0; head.get() && i < want_bounce; ++i) {
    bounce.push_back(acquire_bounce(api, e.piece));
    if (!bounce.back().get()) {
      release_all();
      return *err = "no host memory to read a snapshot back from disk", FLYX_ERR_HOST_OOM;
    }
  }
  if (!head.get()) {
    release_all();
    return *err = "no host memory to read a snapshot back from disk", FLYX_ERR_HOST_OOM;
  }
  os::RandomAccessFile f;
  if (!f.open(e.file, e.bytes, err, os::RandomAccessFile::kReadExisting)) {
    release_all();
    return -1;
  }
  const std::vector<uint64_t>* hashes = e.range_write ? &e.range_write->piece_hashes : &e.piece_hashes;
  auto read = [&](size_t i, void* p) {
    const uint64_t off = uint64_t(i) * e.piece;
    const size_t len = size_t(std::min(e.piece, e.bytes - off));
    if (!f.read_at(off, p, len, err)) return false;
    if (hashes && i < hashes->size() && piece_hash(p, len) != (*hashes)[i]) {
      *err = e.file + ": snapshot piece failed integrity check";
      return false;
    }
    return true;
  };
  // Each call reads the header and sets the state the pieces it is given hold; the last one completes it.
  std::vector<void*> at(n, nullptr);
  at[0] = head.get();
  bool ok = read(0, head.get());
  int pos = -1;
  for (size_t c0 = 1; ok;) {
    const size_t c1 = std::min(n, c0 + bounce.size());
    for (size_t i = c0; ok && i < c1; ++i) ok = read(i, at[i] = bounce[i - c0].get());
    if (!ok) break;
    const flyx_host_pieces src{at.data(), static_cast<int32_t>(n), 0, e.piece};
    pos = api->snapshot_load(seq, &src, e.bytes, anchor);
    if (pos < 0) {
      *err = api->last_error();
      ok = false;
      break;
    }
    for (size_t i = c0; i < c1; ++i) at[i] = nullptr;
    if (c1 >= n) break;
    c0 = c1;
  }
  f.close();
  release_all();
  return ok ? pos : (pos < 0 ? pos : -1);
}

bool SnapshotStore::take(const flyx_backend_api* api, size_t n, std::vector<HostBuffer>* out, const Entry* restore) {
  if (n > budget_ / piece_) return false;
  while (out->size() < n) {
    if (!spare_.empty()) {
      out->push_back(std::move(spare_.back()));
      spare_.pop_back();
    } else if (reserved_ + piece_ <= budget_) {
      HostBuffer b(api, piece_);
      if (!b.get()) break;
      reserved_ += piece_;
      if (b.backend_owned()) pinned_reserved_ += b.capacity();
      out->push_back(std::move(b));
    } else if (!reclaim_pieces(restore)) {
      break;
    }
  }
  if (out->size() == n) return true;
  recycle_pieces(*out);
  return false;
}

bool SnapshotStore::make_ready(const flyx_backend_api* api, size_t pieces) {
  if (spare_.size() >= pieces || reserved_ + piece_ > budget_) return false;
  HostBuffer b(api, piece_);
  if (!b.get()) return false;
  reserved_ += piece_;
  if (b.backend_owned()) pinned_reserved_ += b.capacity();
  spare_.push_back(std::move(b));
  return true;
}

void SnapshotStore::own_memory() {
  settle();  // a snapshot being written reads its pieces
  clear_bounce_pool();
  for (HostBuffer& b : spare_)
    if (b.backend_owned()) {
      const uint64_t cap = b.capacity();
      reserved_ -= cap;
      pinned_reserved_ -= std::min(pinned_reserved_, cap);
      b.reset();
    }
  spare_.erase(std::remove_if(spare_.begin(), spare_.end(), [](const auto& b) { return !b.get(); }), spare_.end());
  for (auto& e : entries_) {
    for (size_t i = 0; i < e->pieces.size(); ++i) {
      HostBuffer& p = e->pieces[i];
      if (!p.backend_owned()) continue;
      HostBuffer own(nullptr, piece_);
      if (!own.get()) {  // no memory of its own for it: the snapshot goes
        for (const HostBuffer& rem : e->pieces)
          if (rem.backend_owned()) pinned_reserved_ -= std::min(pinned_reserved_, rem.capacity());
        reserved_ -= uint64_t(e->pieces.size()) * piece_;
        e->pieces.clear();
        bytes_ -= e->bytes;
        e->bytes = 0;
        break;
      }
      pinned_reserved_ -= std::min(pinned_reserved_, p.capacity());
      std::copy_n(p.get(), std::min(piece_, e->bytes - i * piece_), own.get());
      p = std::move(own);
      e->at[i] = p.get();
    }
  }
  const size_t before = entries_.size();
  entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                [this](const auto& e) {
                                  if (e->bytes != 0) return false;
                                  if (e->disk_id) by_id_.erase(e->disk_id);
                                  return true;
                                }),
                 entries_.end());
  if (entries_.size() != before) ++mutation_epoch_;
}

void SnapshotStore::clear() {
  settle();
  while (!entries_.empty()) drop(entries_.size() - 1);
  spare_.clear();
  reserved_ = 0;
  pinned_reserved_ = 0;
  clear_bounce_pool();
}

uint64_t SnapshotStore::release_ram() {
  settle();
  for (size_t i = entries_.size(); i-- > 0;) {
    if (!entries_[i]->pieces.empty() || entries_[i]->file.empty()) drop(i);
  }
  uint64_t freed = 0;
  for (const HostBuffer& b : spare_) {
    const uint64_t cap = b.capacity();
    freed += cap;
    reserved_ -= std::min(reserved_, cap);
    if (b.backend_owned()) pinned_reserved_ -= std::min(pinned_reserved_, cap);
  }
  spare_.clear();
  freed += clear_bounce_pool();
  return freed;
}

const SnapshotStore::Entry* SnapshotStore::find(const std::vector<int32_t>& prompt, size_t limit, size_t floor,
                                                const std::vector<interfaces::MediaSpan>* media, bool require_head) {
  ++find_calls_;
  static const std::vector<interfaces::MediaSpan> kEmptyMedia;
  const auto& pm = media ? *media : kEmptyMedia;
  auto eligible = [&](const Entry& e) {
    const size_t n = e.prefix.size();
    return !e.staging_only && (!require_head || e.has_head) && n > floor && n <= limit && n <= prompt.size() &&
           kept_state_serves(e.in_pass, n, prompt.size());
  };
  // Scan newest-to-oldest without disk I/O or lock waits so only the winning candidate checks availability.
  size_t best_idx = entries_.size();
  for (size_t i = entries_.size(); i-- > 0;) {
    const Entry& e = *entries_[i];
    if (!eligible(e)) continue;
    if (best_idx != entries_.size()) {
      const Entry& best = *entries_[best_idx];
      const size_t n = e.prefix.size();
      if (n < best.prefix.size() || (n == best.prefix.size() && (best.has_head || !e.has_head))) continue;
    }
    if (vision::media_prefix_equal(e.prefix, e.media, prompt, pm)) best_idx = i;
  }
  const Entry* result = nullptr;
  if (best_idx != entries_.size()) {
    if (available(*entries_[best_idx])) {
      result = entries_[best_idx].get();
    } else {
      const size_t prev_n = entries_[best_idx]->prefix.size();
      const bool prev_head = entries_[best_idx]->has_head;
      std::vector<size_t> candidates;
      for (size_t i = 0; i < entries_.size(); ++i) {
        if (i == best_idx) continue;
        const Entry& e = *entries_[i];
        if (!eligible(e)) continue;
        const size_t n = e.prefix.size();
        if (n > prev_n) continue;
        if (n == prev_n && (int(e.has_head) > int(prev_head) || (e.has_head == prev_head && i > best_idx))) continue;
        candidates.push_back(i);
      }
      std::sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
        const Entry& ea = *entries_[a];
        const Entry& eb = *entries_[b];
        if (ea.prefix.size() != eb.prefix.size()) return ea.prefix.size() > eb.prefix.size();
        if (ea.has_head != eb.has_head) return ea.has_head > eb.has_head;
        return a > b;
      });
      std::unordered_map<const Entry*, bool> avail_cache;
      avail_cache.emplace(entries_[best_idx].get(), false);
      for (size_t idx : candidates) {
        Entry& e = *entries_[idx];
        if (vision::media_prefix_equal(e.prefix, e.media, prompt, pm) && available(e, &avail_cache)) {
          result = &e;
          break;
        }
      }
    }
  }
  discard_failed_ranges();
  return result;
}

const SnapshotStore::History* SnapshotStore::continued_by(const std::string& text) {
  auto eligible = [&](const Entry& e) {
    return !e.staging_only && e.history && e.history->media.empty() && !e.history->text.empty() &&
           e.history->text.size() <= text.size();
  };
  size_t best_idx = entries_.size();
  size_t best_len = 0;
  for (size_t i = entries_.size(); i-- > 0;) {
    const Entry& e = *entries_[i];
    if (!eligible(e)) continue;
    const std::string& h = e.history->text;
    if (h.size() <= best_len) continue;
    if (text.compare(0, h.size(), h) == 0) {
      best_idx = i;
      best_len = h.size();
    }
  }
  const History* result = nullptr;
  if (best_idx != entries_.size()) {
    if (available(*entries_[best_idx])) {
      result = entries_[best_idx]->history.get();
    } else {
      std::vector<size_t> candidates;
      for (size_t i = 0; i < entries_.size(); ++i) {
        if (i == best_idx) continue;
        const Entry& e = *entries_[i];
        if (!eligible(e)) continue;
        const size_t len = e.history->text.size();
        if (len > best_len || (len == best_len && i > best_idx)) continue;
        candidates.push_back(i);
      }
      std::sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
        const size_t la = entries_[a]->history->text.size();
        const size_t lb = entries_[b]->history->text.size();
        if (la != lb) return la > lb;
        return a > b;
      });
      std::unordered_map<const Entry*, bool> avail_cache;
      avail_cache.emplace(entries_[best_idx].get(), false);
      for (size_t idx : candidates) {
        Entry& e = *entries_[idx];
        const std::string& h = e.history->text;
        if (text.compare(0, h.size(), h) == 0 && available(e, &avail_cache)) {
          result = e.history.get();
          break;
        }
      }
    }
  }
  discard_failed_ranges();
  return result;
}

int SnapshotStore::load(const flyx_backend_api* api, flyx_seq* seq, const Entry& entry, int32_t anchor,
                        std::string* err, size_t* failed_end) {
  Entry* e = nullptr;
  for (auto& x : entries_)
    if (x.get() == &entry) {
      e = x.get();
      break;
    }
  if (!e) return *err = "the snapshot is no longer kept", -1;
  if (failed_end) *failed_end = e->prefix.size();
  reap();
  if (e->staging_only) return *err = "a staging range needs a terminal checkpoint", -1;
  if (!e->file.empty() && (e->disk_id || !fits_in_memory(e->bytes))) {
    std::vector<Entry*> chain{e};
    while (chain.back()->parent) {
      Entry* parent = by_id(chain.back()->parent);
      if (!parent) return *err = "the parent snapshot is no longer kept", -1;
      chain.push_back(parent);
    }
    int pos = -1;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
      Entry& part = **it;
      const size_t end = part.prefix.size();
      if (failed_end) *failed_end = end;
      if (!finish_range_write(&part)) return *err = part.range_write->error, -1;
      pos = load_in_parts(api, seq, part, end < e->prefix.size() ? e->prefix[end] : anchor, err);
      if (pos < 0) return pos;
      if (size_t(pos) != end) return *err = "the restored range did not end at its checkpoint", -1;
      part.used = ++clock_;
    }
    if (!e->ever_hit) {
      e->ever_hit = true;
      stats_.note_hit(e->kind);
    }
    return pos;
  }
  if (!e->file.empty()) {  // back from disk into memory first
    std::vector<HostBuffer> pieces;
    if (!take(api, pieces_for(e->bytes, e->piece), &pieces, e))
      return *err = "no host memory to read a snapshot back from disk", -1;
    os::RandomAccessFile f;
    bool ok = f.open(e->file, e->bytes, err, os::RandomAccessFile::kReadExisting);
    for (size_t i = 0; ok && i < pieces.size(); ++i) {
      const uint64_t off = uint64_t(i) * e->piece;
      const size_t len = size_t(std::min(e->piece, e->bytes - off));
      ok = f.read_at(off, pieces[i].get(), len, err);
      if (ok && i < e->piece_hashes.size() && piece_hash(pieces[i].get(), len) != e->piece_hashes[i]) {
        *err = e->file + ": snapshot piece failed integrity check";
        ok = false;
      }
    }
    f.close();
    if (!ok) {
      recycle_pieces(pieces);
      return -1;
    }
    remove_file(e->file, e->bytes);
    e->file.clear();
    e->piece_hashes.clear();
    bytes_ += e->bytes;
    set_entry_pieces(e, std::move(pieces));
  }
  const flyx_host_pieces src = e->view();
  const int pos = api->snapshot_load(seq, &src, e->bytes, anchor);
  if (pos < 0) return *err = api->last_error(), pos;
  e->used = ++clock_;
  if (!e->ever_hit) {
    e->ever_hit = true;
    stats_.note_hit(e->kind);
  }
  spill_some();
  return pos;
}

bool SnapshotStore::reclaim_pieces(const Entry* restore) {
  // Wait for a pending write, else spill or evict the lowest-value in-memory leaf entry.
  Entry* writing = nullptr;
  size_t victim = entries_.size();
  for (size_t i = 0; i < entries_.size(); ++i) {
    Entry* e = entries_[i].get();
    if (e->spill && (!writing || evict_before(*e, *writing))) writing = e;
    if (!e->pieces.empty() && !e->spill && !e->children && e != restore &&
        (victim == entries_.size() || evict_before(*e, *entries_[victim]))) victim = i;
  }
  if (writing) wait_spill(writing);
  else if (victim == entries_.size()) return false;
  else {
    Entry* e = entries_[victim].get();
    if (start_spill(e, restore)) wait_spill(e);
    else {
      // Trying to make disk room may have removed earlier entries.
      const auto it = std::find_if(entries_.begin(), entries_.end(), [e](const auto& x) { return x.get() == e; });
      drop(static_cast<size_t>(it - entries_.begin()));
    }
  }
  return true;
}

bool SnapshotStore::set_budget(uint64_t budget, const Entry* restore) {
  // Validate restore against entries_ before dereferencing it, and move it first if it cannot coexist in RAM.
  if (restore) {
    auto it = std::find_if(entries_.begin(), entries_.end(), [restore](const auto& e) { return e.get() == restore; });
    if (it == entries_.end()) return false;
    Entry* entry = it->get();
    if (entry->pieces.size() > budget / piece_) {
      if (!entry->spill && !start_spill(entry, restore)) return false;
      wait_spill(entry);
      if (entry->file.empty()) return false;
    }
  }
  while (reserved_ > budget) {
    if (spare_.empty()) {
      if (!reclaim_pieces(restore)) return false;
    } else {
      const uint64_t cap = spare_.back().capacity();
      reserved_ -= cap;
      if (spare_.back().backend_owned()) pinned_reserved_ -= std::min(pinned_reserved_, cap);
      spare_.pop_back();
    }
  }
  budget_ = budget;
  if (budget == 0) {
    if (writer_.joinable()) {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return queue_.empty() && staged_ == 0; });
    }
    clear_bounce_pool();
  }
  return true;
}

void SnapshotStore::drop(size_t i) {
  Entry* e = entries_[i].get();
  if (auto* parent = by_id(e->parent)) --parent->children;
  wait_spill(e);  // its pieces are being read
  ready(e->range_write);  // never remove a file while its writes are queued
  if (!e->file.empty()) {
    remove_file(e->file, e->bytes);
  } else {
    bytes_ -= e->bytes;
  }
  recycle_pieces(e->pieces);
  if (e->disk_id) by_id_.erase(e->disk_id);
  entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
  ++mutation_epoch_;
}

}  // namespace flyx
