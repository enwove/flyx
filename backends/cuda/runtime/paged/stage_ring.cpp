// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/stage_ring.h"

#include "backends/cuda/runtime/paged/host_copy.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace flyx::cuda::paged {

namespace {

bool same_piece(const StepPiece& a, const StepPiece& b) {
  return a.object == b.object && a.slice == b.slice && a.offset == b.offset && a.bytes == b.bytes;
}

}  // namespace

bool StageRing::fits(const StepLists& lists) const {
  if (lists.largest_stage() > lists.stage_ring_bytes)
    throw std::invalid_argument("paged: stage piece exceeds planned ring capacity");
  return bytes() >= lists.stage_ring_bytes;
}

void StageRing::allocate(const StepLists& lists) {
  // The plan's size, byte for byte: core sizes the ring with the slack it prices (kept_stage_ring_bytes keeps the one
  // the passes before used, so that the next prompt's slightly different need reuses it), and a larger one would take
  // page-locked memory the plan gave to weights, to be freed and page-locked again at the next publish.
  double ms = 0.0;
  (void)engine_.allocate_pass_stage_ring(lists.stage_ring_bytes, &ms);
  if (double* const traced = trace_.ms(&StepTrace::Pass::ring_ms)) *traced += ms;
}

void StageRing::finish() {
  {
    std::unique_lock<std::mutex> lock(mu_);
    done_.wait(lock, [this] { return running_.load(std::memory_order_relaxed) == 0; });
    ready_ = 0;
  }
  stats_.stage_ms += double(busy_ns_.exchange(0, std::memory_order_relaxed)) * 1e-6;
  entries_.clear();
  items_.clear();
  objects_.clear();
  next_ = prefetched_ = 0;
}

void StageRing::start(const StepLists& lists) {
  const size_t align = lists.largest_stage() >= 256 ? 256 : 1;
  // What the pass writes back is staged no earlier than the walk says; weights, as early as there is room.
  std::unordered_set<int> written;
  for (const StepEntry& step : lists.steps)
    for (const StepPiece& p : step.write_back)
      if (p.bytes) written.insert(p.object);

  using Key = std::tuple<int, int, size_t, size_t>;
  const auto key = [](const StepPiece& p) { return Key{p.object, p.slice, p.offset, p.bytes}; };
  std::map<Key, std::deque<Item>> staged;
  const auto add = [&](const std::vector<StepPiece>& pieces, int step) {
    for (const StepPiece& p : pieces) {
      if (!p.bytes) continue;
      if (p.object < 0) throw std::invalid_argument("paged StageRing: negative object id");
      const ObjectRecord& rec = table_.get(p.object);
      if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset)
        throw std::out_of_range("paged StageRing: range exceeds VA for " + rec.name);
      Item item{p, (p.bytes + align - 1) / align * align, written.count(p.object) ? step : -1};
      if (item.min_step < 0 && !rec.host_ptr())
        throw std::logic_error("paged StageRing: no host copy to stage for " + rec.name);
      staged[key(p)].push_back(item);
      objects_.insert(p.object);
    }
  };
  add(lists.stage_before_first, -1);
  for (size_t s = 0; s < lists.steps.size(); ++s) add(lists.steps[s].stage, int(s));

  // In the order of the pulls: the ring's room is free again in the order it was given, no later piece takes it ahead
  // of an earlier one, and a pull's pieces lie back to back, for one copy to the GPU.
  size_t batch = 0;
  const auto take = [&](const std::vector<StepPiece>& pulls) {
    for (const StepPiece& p : pulls) {
      const auto it = staged.find(key(p));
      if (it == staged.end() || it->second.empty()) continue;
      items_.push_back(it->second.front());
      items_.back().batch = batch;
      it->second.pop_front();
    }
    ++batch;
  };
  take(lists.pull_before_first);
  for (const StepEntry& step : lists.steps) take(step.pull_for_next);
  // Those no pull reads come last: the pass is refused for them at its end.
  for (auto& [unused, rest] : staged)
    for (Item& item : rest) {
      items_.push_back(item);
      items_.back().batch = batch;
    }
  for (size_t i = items_.size(); i-- > 0;) {
    const bool last = i + 1 == items_.size() || items_[i + 1].batch != items_[i].batch;
    items_[i].batch_left = items_[i].bytes + (last ? 0 : items_[i + 1].batch_left);
  }
  if (!items_.empty()) engine_.ensure_workers();
}

const uint8_t* StageRing::host(const StepPiece& piece) const {
  const uint8_t* const at = table_.get(piece.object).host_ptr();
  return at ? at + piece.offset : nullptr;
}

// The items from `i` on that one copy takes: of one pull, unchanged by the pass, without padding, back to back.
StageRing::Run StageRing::run_at(size_t i) const {
  const Item& first = items_[i];
  Run run{1, first.bytes};
  const uint8_t* const from = host(first.piece);
  if (first.min_step >= 0 || first.piece.bytes != first.bytes || !from) return run;
  const size_t most = std::max(first.bytes, std::min(bytes() / 3, size_t(128) << 20));
  for (size_t j = i + 1; j < items_.size(); ++j) {
    const Item& next = items_[j];
    if (next.batch != first.batch || next.min_step >= 0 || next.piece.bytes != next.bytes) break;
    if (run.bytes + next.bytes > most || host(next.piece) != from + run.bytes) break;
    if (evict_bridge_ && !evict_bridge_->poll_evict_object_ready(next.piece.object)) break;
    run.bytes += next.bytes;
    ++run.items;
  }
  return run;
}

// The next free place for `bytes`, behind the newest entry or, past the ring's end, at its start.  Goes to the start
// early where what is left of the pull's batch then lies back to back.
std::optional<size_t> StageRing::room(size_t bytes, size_t batch_left) const {
  const size_t ring = this->bytes();
  if (bytes > ring) return std::nullopt;
  if (entries_.empty()) return 0;
  const size_t head = entries_.front().at, tail = entries_.back().at + entries_.back().bytes;
  if (tail <= head) return head - tail >= bytes ? std::optional(tail) : std::nullopt;
  const bool split = bytes < batch_left && ring - tail < batch_left;
  if (split && head >= batch_left) return 0;
  if (ring - tail >= bytes) return tail;
  return head >= bytes ? std::optional<size_t>(0) : std::nullopt;
}

// Room for the run at `next_`, for fewer of its items where there is none for all.
std::optional<size_t> StageRing::room_for(Run* run) const {
  for (;;) {
    const std::optional<size_t> at = room(run->bytes, items_[next_].batch_left);
    if (at || run->items == 1) return at;
    run->items /= 2;
    run->bytes = 0;
    for (size_t i = 0; i < run->items; ++i) run->bytes += items_[next_ + i].bytes;
  }
}

void StageRing::stage(const Run& run, size_t at) {
  const Item& first = items_[next_];
  if (first.min_step >= 0) copies_.settle_writes_of(first.piece.object);
  const uint8_t* const from = host(first.piece);
  if (!from)
    throw std::logic_error("paged StageRing: no host copy to stage for " + table_.get(first.piece.object).name);
  const auto copy = std::make_shared<Copy>(Copy{run.items});
  size_t bytes = 0;
  // Each piece has its own entry: the pieces of one copy may be read by different pulls.
  for (size_t i = 0; i < run.items; ++i) {
    const Item& item = items_[next_ + i];
    entries_.push_back({item.piece, at + bytes, item.bytes, copy});
    bytes += item.piece.bytes;
  }
  queue_copy(copy, from, engine_.pass_stage_buf() + at, bytes);
  next_ += run.items;
}

void StageRing::fill(int step) {
  step_ = step;
  if (next_ == items_.size()) return;
  copies_.poll_pulls();
  while (next_ < items_.size()) {
    const Item& item = items_[next_];
    if (item.min_step > step) return;
    if (evict_bridge_ && !evict_bridge_->poll_evict_object_ready(item.piece.object)) return;
    Run run = run_at(next_);
    const std::optional<size_t> at = room_for(&run);
    if (!at) {
      // The ring is full ahead of the GPU: the OS may read the next pages meanwhile.
      if (prefetched_ <= next_ && table_.get(item.piece.object).is_host_pageable()) {
        prefetch_host_range(host(item.piece), run.bytes);
        prefetched_ = next_ + run.items;
      }
      return;
    }
    stage(run, *at);
  }
}

// Stages up to item `last`, which a pull waits for.
void StageRing::stage_through(size_t last, const std::function<void()>& finish_taken) {
  while (next_ <= last) {
    copies_.poll_pulls();
    Run run = run_at(next_);
    std::optional<size_t> at = room_for(&run);
    if (!at && any_taken()) {
      finish_taken();
      at = room_for(&run);
    }
    while (!at) {
      wait_for_oldest();
      at = room_for(&run);
    }
    for (size_t i = 0; evict_bridge_ && i < run.items; ++i)
      evict_bridge_->wait_evict_for_object(items_[next_ + i].piece.object, nullptr, /*host_cpu_read=*/true);
    stage(run, *at);
  }
}

void StageRing::wait_for_oldest() {
  if (entries_.empty()) throw std::runtime_error("paged StageRing: the ring has no room for a piece");
  if (entries_.front().state != Entry::State::read)
    throw std::runtime_error("paged StageRing: the ring is full of pieces no pull has read");
  copies_.settle_pull(entries_.front().slot);
}

StageRing::Entry* StageRing::staged(const StepPiece& piece) {
  const auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) {
    return e.state == Entry::State::staged && same_piece(e.piece, piece);
  });
  return it == entries_.end() ? nullptr : &*it;
}

const uint8_t* StageRing::take(const StepPiece& piece, const std::function<void()>& finish_taken) {
  if (!objects_.count(piece.object)) return nullptr;
  Entry* entry = staged(piece);
  if (!entry) {
    const auto it = std::find_if(items_.begin() + ptrdiff_t(next_), items_.end(),
                                 [&](const Item& item) { return same_piece(item.piece, piece); });
    if (it == items_.end()) return nullptr;
    stage_through(size_t(it - items_.begin()), finish_taken);
    entry = staged(piece);
  }
  wait(*entry->copy);
  entry->state = Entry::State::taken;
  return engine_.pass_stage_buf() + entry->at;
}

bool StageRing::any_taken() const {
  return std::any_of(entries_.begin(), entries_.end(),
                     [](const Entry& e) { return e.state == Entry::State::taken; });
}

void StageRing::read_by(size_t slot) {
  for (Entry& e : entries_)
    if (e.state == Entry::State::taken) {
      e.state = Entry::State::read;
      e.slot = slot;
    }
}

void StageRing::free_taken() {
  for (Entry& e : entries_)
    if (e.state == Entry::State::taken) e.state = Entry::State::free;
  free_front();
}

void StageRing::free_read_by(size_t slot) {
  for (Entry& e : entries_)
    if (e.state == Entry::State::read && e.slot == slot) e.state = Entry::State::free;
  free_front();
}

void StageRing::free_front() {
  while (!entries_.empty() && entries_.front().state == Entry::State::free) entries_.pop_front();
}

std::string StageRing::untaken() const {
  size_t count = items_.size() - next_;
  const StepPiece* first = count ? &items_[next_].piece : nullptr;
  for (auto e = entries_.rbegin(); e != entries_.rend(); ++e) {
    if (e->state != Entry::State::staged) continue;
    ++count;
    first = &e->piece;
  }
  if (!first) return {};
  return std::to_string(count) + " staged piece(s) were never consumed by a pull; first: '" +
         table_.get(first->object).name + "' slice " + std::to_string(first->slice) + " [" +
         std::to_string(first->offset) + ", " + std::to_string(first->offset + first->bytes) + ")";
}

// The worker threads a copy takes: all of them while the link is idle.  The link's copies read the same memory, and
// lose far more than the threads gain where it has no rate to spare: beside them, as many as the machine was measured
// to stand, at least two; one where write-backs run as well and the next pulls have their pieces.
size_t StageRing::copy_threads() {
  const size_t all = engine_.worker_count(), beside = engine_.stripes_beside_dma();
  if (!copies_.busy()) return all;
  if (beside > HostTransferEngine::kContendedStripes) return std::min(all, beside);
  if (copies_.writing()) {
    std::lock_guard<std::mutex> lock(mu_);
    if (ready_ >= 2) return 1;
  }
  return std::min(all, HostTransferEngine::kContendedStripes);
}

void StageRing::queue_copy(std::shared_ptr<Copy> copy, const uint8_t* from, uint8_t* to, size_t bytes) {
  auto task = std::make_shared<HostTransferEngine::AsyncCopyTask>();
  task->src = from;
  task->dst = to;
  task->bytes = bytes;
  task->time_origin = trace_.started();
  const size_t threads = copy_threads();
  engine_.set_async_concurrency_limit(threads);
  task->n_stripes = bytes >= HostTransferEngine::kParallelThreshold ? std::max<size_t>(threads, 1) : 1;
  task->on_complete = [this, copy = std::move(copy), step = step_, bytes, traced = trace_.row(step_) != nullptr](
                          int64_t start_ns, int64_t end_ns, uint64_t busy_ns) {
    busy_ns_.fetch_add(busy_ns, std::memory_order_relaxed);
    if (traced) trace_.staged(step, bytes, start_ns, end_ns, busy_ns);
    // Under the lock to the end: finish() may be followed by this ring's destructor.
    std::lock_guard<std::mutex> lock(mu_);
    copy->done = true;
    ++ready_;
    running_.fetch_sub(1, std::memory_order_release);
    done_.notify_all();
  };
  running_.fetch_add(1, std::memory_order_release);
  engine_.submit_async_copy(std::move(task));
  ++stats_.stage_ops;
  stats_.stage_bytes += bytes;
}

void StageRing::wait(Copy& copy) {
  const auto start = StepTrace::Clock::now();
  {
    std::unique_lock<std::mutex> lock(mu_);
    done_.wait(lock, [&] { return copy.done; });
    if (--copy.pieces == 0) --ready_;
  }
  const double ms = std::chrono::duration<double, std::milli>(StepTrace::Clock::now() - start).count();
  stats_.stage_wait_ms += ms;
  if (double* const traced = trace_.ms(step_, &StepTrace::Row::stage_wait_ms)) *traced += ms;
}

}  // namespace flyx::cuda::paged
