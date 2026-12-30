// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include "backends/cuda/runtime/ple_prefetch.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <variant>

#include "backends/cuda/backend.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/spin.h"
#include "ops/ple/hash.h"

namespace flyx::cuda {
namespace {

// How long the reader watches for a ring without a pause, past the last one it saw: a prompt's pass or a device that
// failed may hold a round's back for long.
constexpr auto kWatchFor = std::chrono::milliseconds(50);

PleWindow window_of(const flyx_seq* s, const PleBlock& b) {
  const auto& sc = s->sconv.at(size_t(b.state));
  return PleWindow{sc.win, sc.replay, sc.w_stride, sc.r_stride};
}

// 2048-row slices refine every power-of-2 layer-major sub-pass width (2048, 4096, 8192, 16384), so materialize()
// waits only for slices up to each sub-pass's end while later slices keep reading in parallel; <= 2048 stays one.
std::vector<int> build_early_ends(int32_t n) {
  constexpr int32_t kEarlySliceRows = 2048;
  std::vector<int> ends;
  if (n > kEarlySliceRows) {
    ends.reserve(size_t((int64_t(n) + kEarlySliceRows - 1) / kEarlySliceRows));
    for (int64_t e = kEarlySliceRows; e < int64_t(n); e += kEarlySliceRows) ends.push_back(int(e));
    ends.push_back(int(n));
  }
  return ends;
}

void build_tail_prev(int32_t pos0, const int32_t* tokens, int32_t prefix_n, const int32_t* prev_tokens, int32_t given,
                     int32_t tail_history, std::vector<int32_t>* out) {
  out->resize(size_t(tail_history));
  const int64_t tail_pos = int64_t(pos0) + int64_t(prefix_n);
  for (int32_t k = 0; k < tail_history; ++k) {
    const int64_t pk = tail_pos - int64_t(tail_history) + k;
    if (pk >= pos0) {
      (*out)[size_t(k)] = tokens[size_t(pk - pos0)];
    } else {
      const int32_t back = int32_t(int64_t(pos0) - pk);
      (*out)[size_t(k)] = prev_tokens[size_t(given - back)];
    }
  }
}

// RowsKey::content: FNV-1a over a read's tokens and the n-gram history before them.
uint64_t input_digest(const std::vector<int32_t>& tokens, const std::vector<int32_t>& prev) noexcept {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&h](const std::vector<int32_t>& v) {
    for (const int32_t t : v) {
      uint32_t u = uint32_t(t);
      for (int k = 0; k < 4; ++k, u >>= 8) h = (h ^ (u & 0xffu)) * 1099511628211ull;
    }
    h = (h ^ 0xffu) * 1099511628211ull;  // the boundary between the two
  };
  mix(prev);
  mix(tokens);
  return h;
}

}  // namespace

void PlePrefetcher::PassRows::reset() noexcept {
  // First the batch: dropping it gives up the pages no reader has started (a pass that threw before its last slice)
  // and waits for the reads in flight into `unique`, which is freed only after.
  batch = {};
  std::vector<int32_t>().swap(local_ids);
  std::vector<int64_t>().swap(slice_ends);
  std::vector<uint8_t>().swap(unique);
  std::vector<int32_t>().swap(prefetched_tokens);
  std::vector<int32_t>().swap(prefetched_prev);
  active = false;
  early_prefetched = false;
  collected = 0;
  pos0 = rows = 0;
  generation = content = 0;
}

void PlePrefetcher::PassRows::move_from(PassRows& src) noexcept {
  if (this == &src) return;
  reset();
  // Swap `unique` first so the buffer address referenced by `src.batch` never moves or reallocates, then transfer
  // `batch` without cancelling or waiting on in-flight readers.
  unique.swap(src.unique);
  batch = std::move(src.batch);
  local_ids.swap(src.local_ids);
  slice_ends.swap(src.slice_ends);
  prefetched_tokens.swap(src.prefetched_tokens);
  prefetched_prev.swap(src.prefetched_prev);
  active = src.active;
  early_prefetched = src.early_prefetched;
  collected = src.collected;
  pos0 = src.pos0;
  rows = src.rows;
  generation = src.generation;
  content = src.content;
  src.active = false;
  src.early_prefetched = false;
  src.collected = 0;
  src.pos0 = src.rows = 0;
  src.generation = src.content = 0;
}

void PlePrefetcher::issue_into(Lane& lane, PassRows& dst, const std::vector<int32_t>& ids, int32_t pos0, int32_t rows,
                               const int* ends, int n_ends) {
  const size_t heads = size_t(lane.heads);
  std::vector<size_t> slot_ends;
  if (n_ends > 1) {
    slot_ends.reserve(size_t(n_ends));
    for (int k = 0; k < n_ends; ++k) slot_ends.push_back(size_t(ends[k]) * heads);
  } else {
    slot_ends.push_back(ids.size());
  }
  auto plan = lane.store->plan_compact(ids.data(), ids.size(), slot_ends.data(), slot_ends.size());
  dst.slice_ends.clear();
  for (const size_t end : slot_ends) dst.slice_ends.push_back(int64_t(pos0) + int64_t(end / heads));
  dst.unique.resize(plan.unique_bytes());
  dst.batch = lane.store->issue(plan, dst.unique.data());
  dst.local_ids = std::move(plan.local_ids);
  dst.collected = 0;
  dst.pos0 = pos0;
  dst.rows = rows;
  dst.active = true;
}

void PlePrefetcher::issue_hashed(Lane& lane, PassRows& dst, const PleBlock& b, int32_t pos0, const int32_t* tokens,
                                 int32_t n, const int32_t* prev_tokens, int32_t given, int32_t history,
                                 const int* ends, int n_ends, bool early) {
  ids_.resize(size_mul(size_t(n), size_t(lane.heads)));
  ops::ple::hash_pass(b.dims, b.host_multipliers.data(), b.host_offsets.data(), b.host_moduli.data(), pos0, tokens, n,
                      prev_tokens, given, ids_.data());
  if (early) {
    dst.prefetched_tokens.assign(tokens, tokens + n);
    if (history > 0) dst.prefetched_prev.assign(prev_tokens + (given - history), prev_tokens + given);
  }
  issue_into(lane, dst, ids_, pos0, n, ends, n_ends);
  dst.generation = ++generation_;
  if (early) {
    dst.early_prefetched = true;
    dst.content = input_digest(dst.prefetched_tokens, dst.prefetched_prev);
  }
}

bool PlePrefetcher::matches_range(const PassRows& p, int32_t history, int32_t pos0, const int32_t* tokens, int32_t n,
                                  const int32_t* prev_tokens, int32_t given) noexcept {
  if (!p.active || !p.early_prefetched || n <= 0 || pos0 < p.pos0) return false;
  if (int64_t(pos0) + int64_t(n) > p.end_pos()) return false;
  const size_t off = size_t(pos0 - p.pos0);
  if (off + size_t(n) > p.prefetched_tokens.size()) return false;
  if (std::memcmp(tokens, p.prefetched_tokens.data() + off, size_t(n) * sizeof(int32_t)) != 0) return false;
  if (history <= 0) return true;
  if (!prev_tokens || given < history) return false;
  for (int32_t k = 0; k < history; ++k) {
    const int64_t pk = int64_t(pos0) - int64_t(history) + k;
    int32_t expected = 0;
    if (pk >= p.pos0) {
      expected = p.prefetched_tokens[size_t(pk - p.pos0)];
    } else {
      const int64_t back = int64_t(p.pos0) - pk;
      if (back <= 0 || size_t(back) > p.prefetched_prev.size()) return false;
      expected = p.prefetched_prev[p.prefetched_prev.size() - size_t(back)];
    }
    if (prev_tokens[size_t(given - history + k)] != expected) return false;
  }
  return true;
}

bool PlePrefetcher::ensure_collected(Lane& lane, PassRows& p, int64_t end) noexcept {
  // Wait for the slices up to the one the last needed row is in: every row it reads is a row of one of them (a row
  // lives in the first slice that uses it).  Each slice is waited for once, by the first sub-pass to need it.
  size_t need = std::max<size_t>(1, p.collected);
  while (need < p.slice_ends.size() && p.slice_ends[need - 1] < end) ++need;
  if (p.collected < need) {
    p.collected = need;
    try {
      lane.store->collect_slices(p.batch, need);
    } catch (...) {
      failed_->store(true, std::memory_order_release);
      // Its rows are not all there: drop it now (waiting for the reads still in flight into it), so no later pass of
      // this prompt, and no later request with the same tokens, takes them as read.
      p.reset();
      ++stats_.dropped_failed;
    }
    ++stats_.consumer_waits;
  }
  return !failed_->load(std::memory_order_acquire);
}

void PlePrefetcher::allocate(flyx_seq* s, const flyx_bmodel* m, std::atomic<bool>* failed) {
  if (allocated_) return;
  allocated_ = true;
  s_ = s;
  failed_ = failed;
  for (size_t i = 0; i < m->blocks.size(); ++i) {
    const auto* p = std::get_if<PleBlock>(&m->blocks[i]);
    if (!p || p->table || !p->store) continue;
    auto lane = std::make_unique<Lane>();
    lane->block = int(i);
    lane->state = p->state;
    lane->store = p->store.get();
    lane->heads = p->heads();
    lane->stride = p->stride;
    const size_t stage = size_mul(size_mul(size_t(kPleStageRows), size_t(lane->heads)), lane->stride);
    for (Slot& slot : lane->slots) {
      slot.host = s->host_alloc<uint8_t>(stage);
      slot.device = s->alloc<uint8_t>(stage);
      if (!s->dry) CK(create_event_flags(&slot.copied, cudaEventDisableTiming));
    }
    const size_t round_ids = size_mul(size_t(kPleRoundRows), size_t(lane->heads));
    lane->round_ids = s->pinned_alloc<int32_t>(round_ids);
    lane->round_packed = s->pinned_alloc<uint8_t>(size_mul(round_ids, lane->stride));
    lane->words = s->pinned_alloc<PleHandover>(1);
    if (!s->dry) lane->words->asked = lane->words->late = lane->words->answered = 0;
    lanes_.push_back(std::move(lane));
  }
  if (!lanes_.empty() && !s->dry) reader_ = std::thread([this] { answer_rounds(); });
}

void PlePrefetcher::release() noexcept {
  if (reader_.joinable()) {
    cudaStreamSynchronize(s_->st);  // a round on it waits for the reader
    {
      std::lock_guard lock(due_mu_);
      stop_ = true;
    }
    due_cv_.notify_one();
    reader_.join();
  }
  for (auto& lane : lanes_) {
    lane->next.reset();
    lane->pass.reset();
    for (Slot& slot : lane->slots)
      if (slot.copied) cudaEventDestroy(slot.copied);
  }
  lanes_.clear();
  std::vector<int32_t>().swap(ids_);
}

void PlePrefetcher::synchronize() {
  if (!reader_.joinable()) return;
  std::lock_guard lock(answer_mu_);
  check_late();
  for (auto& lane : lanes_) {
    lane->drop_round();
    lane->asked_rows = 0;
    lane->words->late = 0;
  }
  due_ = 0;
}

void PlePrefetcher::check_late() noexcept {
  for (auto& lane : lanes_)
    if (lane->words && lane->words->late) failed_->store(true, std::memory_order_release);
}

PlePrefetcher::Lane& PlePrefetcher::lane_of(const PleBlock& b) {
  for (auto& lane : lanes_)
    if (lane->state == b.state) return *lane;
  throw std::logic_error("cuda: a PLE block off the device without its session's staging");
}

// ---- prefill ----------------------------------------------------------------------------------

void PlePrefetcher::promote_next(Lane& lane, int32_t pos0) noexcept {
  if ((!lane.pass.active || int64_t(pos0) >= lane.pass.end_pos()) && lane.next.active && pos0 >= lane.next.pos0 &&
      int64_t(pos0) < lane.next.end_pos()) {
    lane.pass.move_from(lane.next);
  }
}

PlePrefetcher::IoStatus PlePrefetcher::io_of(const PassRows& p) const noexcept {
  if (failed_ && failed_->load(std::memory_order_acquire)) return IoStatus::kFailed;
  if (!p.active) return IoStatus::kNone;
  return p.collected >= p.slice_ends.size() ? IoStatus::kComplete : IoStatus::kReading;
}

PlePrefetcher::Offer PlePrefetcher::lane_offer(const Lane& lane, int32_t history, int32_t ngram, int32_t pos0,
                                               const int32_t* tokens, int32_t n, const int32_t* prev_tokens,
                                               int32_t given) const noexcept {
  Offer o;
  o.kind = interfaces::PrefetchKind::kPleTable;
  o.block = lane.block;
  o.pos0 = pos0;
  o.rows = std::max(n, 0);
  // `pass` before promotion: where it no longer reaches pos0 but a lookahead read does, that read is the offer.
  const PassRows& pass = (!lane.pass.active || int64_t(pos0) >= lane.pass.end_pos()) && lane.next.active &&
                                 pos0 >= lane.next.pos0 && int64_t(pos0) < lane.next.end_pos()
                             ? lane.next
                             : lane.pass;
  auto take = [&](const PassRows& p, int32_t rows) {
    if (o.covered == 0) {
      o.generation = p.generation;
      o.content_hash = p.content;
      o.io = io_of(p);
    } else if (io_of(p) != IoStatus::kComplete && o.io == IoStatus::kComplete) {
      o.io = io_of(p);
    }
    o.covered += rows;
    o.host_lease_bytes += p.unique.size();
  };
  if (matches_range(pass, history, pos0, tokens, n, prev_tokens, given)) {
    take(pass, n);
    o.cover = Cover::kFull;
    return o;
  }
  if (!(pass.active && pass.early_prefetched && pos0 >= pass.pos0 && int64_t(pos0) < pass.end_pos() &&
        pass.end_pos() < int64_t(pos0) + int64_t(n)))
    return o;
  const int32_t prefix_n = int32_t(pass.end_pos() - int64_t(pos0));
  if (!matches_range(pass, history, pos0, tokens, prefix_n, prev_tokens, given)) return o;
  take(pass, prefix_n);
  o.cover = Cover::kPrefix;
  // The lookahead continues it: the tail's history from the prefix's tokens (and the caller's before pos0).
  const PassRows& next = &pass == &lane.next ? lane.pass : lane.next;
  if (&pass == &lane.next || !next.active || pass.end_pos() != int64_t(next.pos0)) return o;
  const int32_t tail_pos = int32_t(pass.end_pos());
  const int32_t tail_n = n - prefix_n;
  const int32_t tail_history = std::min(tail_pos, ngram - 1);
  try {
    std::vector<int32_t> tail_prev;
    build_tail_prev(pos0, tokens, prefix_n, prev_tokens, given, tail_history, &tail_prev);
    if (matches_range(next, tail_history, tail_pos, tokens + prefix_n, tail_n,
                      tail_history > 0 ? tail_prev.data() : nullptr, tail_history)) {
      take(next, tail_n);
      o.cover = Cover::kFull;
    }
  } catch (...) {  // no room for the tail's history: the prefix alone is offered
  }
  return o;
}

void PlePrefetcher::merge_offer(Offer& all, const Offer& o, bool first) noexcept {
  if (first) {
    all.block = o.block;
    all.generation = o.generation;
    all.content_hash = o.content_hash;
    all.cover = o.cover;
    all.io = o.io;
    all.covered = o.covered;
  } else {
    all.cover = std::min(all.cover, o.cover);
    all.covered = std::min(all.covered, o.covered);
    // The furthest behind: failed, then none, then reading, then complete.
    auto rank = [](IoStatus io) {
      return io == IoStatus::kFailed ? 0 : io == IoStatus::kNone ? 1 : io == IoStatus::kReading ? 2 : 3;
    };
    if (rank(o.io) < rank(all.io)) all.io = o.io;
  }
  all.host_lease_bytes += o.host_lease_bytes;
}

PlePrefetcher::Offer PlePrefetcher::offer(const flyx_bmodel* m, int32_t pos0, const int32_t* tokens, int32_t n,
                                          const int32_t* prev_tokens, int32_t n_prev) const noexcept {
  Offer all;
  all.kind = interfaces::PrefetchKind::kPleTable;
  all.pos0 = pos0;
  all.rows = std::max(n, 0);
  if (lanes_.empty() || !m || !tokens || n <= 0 || pos0 < 0) return all;
  const int32_t given = prev_tokens ? std::max(n_prev, 0) : 0;
  bool first = true;
  for (const auto& lp : lanes_) {
    const Lane& lane = *lp;
    const auto& b = std::get<PleBlock>(m->blocks[size_t(lane.block)]);
    const int32_t history = std::min(pos0, b.dims.ngram - 1);
    merge_offer(all, lane_offer(lane, history, b.dims.ngram, pos0, tokens, n, prev_tokens, given), first);
    first = false;
  }
  return all;
}

size_t PlePrefetcher::host_lease_bytes() const noexcept {
  size_t bytes = 0;
  for (const auto& lp : lanes_) bytes += lp->pass.unique.size() + lp->next.unique.size();
  return bytes;
}

void PlePrefetcher::prefetch_prompt(const flyx_bmodel* m, int32_t pos0, const int32_t* tokens, int32_t n,
                                    const int32_t* prev_tokens, int32_t n_prev) noexcept {
  if (lanes_.empty() || !m || !tokens || n <= 0 || pos0 < 0) return;
  std::vector<int> early_ends;
  try {
    early_ends = build_early_ends(n);
  } catch (...) {
    return;
  }
  const int* ends = early_ends.empty() ? nullptr : early_ends.data();
  const int n_ends = int(early_ends.size());
  const int32_t given = prev_tokens ? std::max(n_prev, 0) : 0;
  std::vector<int32_t> tail_prev;
  for (auto& lp : lanes_) {
    Lane& lane = *lp;
    const auto& b = std::get<PleBlock>(m->blocks[size_t(lane.block)]);
    const int32_t history = std::min(pos0, b.dims.ngram - 1);
    if (b.host_multipliers.empty() || given < history) {
      lane.next.reset();
      lane.pass.reset();
      continue;
    }
    promote_next(lane, pos0);
    const Offer o = lane_offer(lane, history, b.dims.ngram, pos0, tokens, n, prev_tokens, given);
    // 1. Full: `pass` (or `pass` and its contiguous lookahead) holds every row: no re-hash, no re-read.
    if (o.cover == Cover::kFull) continue;
    // 2. Prefix: keep `pass` untouched and queue only the uncovered tail [pass.end_pos(), pos0 + n) into `next`.  A
    //    `next` that already holds the tail's first rows stays as it is, nothing more queued, while `pass` and `next`
    //    hold more rows from pos0 than the prompt's widest pass so far: a pass no wider ends before `next` does, `next`
    //    stays until it is promoted, and the rows past it are queued then; dropping it would wait for its reads in
    //    flight only to read its rows again.  Where they hold no more, `next` takes the whole tail: a pass that wide
    //    could run past it (and read the rest at its own start) or end where it ends, leaving nothing to promote.
    if (o.cover == Cover::kPrefix) {
      const int32_t prefix_n = o.covered;
      const int32_t tail_pos = pos0 + prefix_n;
      const int32_t tail_n = n - prefix_n;
      const int32_t tail_history = std::min(tail_pos, b.dims.ngram - 1);
      try {
        build_tail_prev(pos0, tokens, prefix_n, prev_tokens, given, tail_history, &tail_prev);
        if (lane.next.pos0 == tail_pos && lane.next.rows < tail_n && prefix_n + lane.next.rows > widest_pass_ &&
            matches_range(lane.next, tail_history, tail_pos, tokens + prefix_n, lane.next.rows,
                          tail_history > 0 ? tail_prev.data() : nullptr, tail_history))
          continue;
        lane.next.reset();
        const std::vector<int> tail_ends = build_early_ends(tail_n);
        issue_hashed(lane, lane.next, b, tail_pos, tokens + prefix_n, tail_n,
                     tail_history > 0 ? tail_prev.data() : nullptr, tail_history, tail_history,
                     tail_ends.empty() ? nullptr : tail_ends.data(), int(tail_ends.size()), true);
        ++stats_.early_issued;
      } catch (...) {
        lane.next.reset();
      }
      continue;
    }
    // 3. Miss / prompt changed: reset both slots and issue [pos0, pos0 + n) into `pass`.
    lane.next.reset();
    lane.pass.reset();
    try {
      issue_hashed(lane, lane.pass, b, pos0, tokens, n, prev_tokens, given, history, ends, n_ends, true);
      ++stats_.early_issued;
    } catch (...) {
      lane.pass.reset();
    }
  }
}

PlePrefetcher::Offer PlePrefetcher::begin_prefill(const flyx_bmodel* m, int32_t pos0, const int32_t* tokens, int32_t n,
                                                  const int32_t* prev_tokens, int32_t n_prev, const int* sub_bounds,
                                                  int n_subs) {
  Offer taken;  // the lanes' offers merged as offer() merges them, each taken before its lane issues anything
  taken.kind = interfaces::PrefetchKind::kPleTable;
  if (lanes_.empty() || !tokens || n <= 0) return taken;  // no lane: no offer (rows 0)
  widest_pass_ = std::max(widest_pass_, n);
  taken.pos0 = pos0;
  taken.rows = n;
  // The sub-passes' row ends (sub_bounds[1 ..]) where they cut the pass in ascending slices; else one slice.
  bool sliced = sub_bounds && n_subs > 1 && sub_bounds[0] == 0 && sub_bounds[n_subs] == n;
  for (int k = 0; sliced && k < n_subs; ++k) sliced = sub_bounds[k] <= sub_bounds[k + 1];
  const int* ends = sliced ? sub_bounds + 1 : nullptr;
  const int n_ends = sliced ? n_subs : 0;
  std::vector<int32_t> tail_prev;
  for (auto& lp : lanes_) {
    Lane& lane = *lp;
    const auto& b = std::get<PleBlock>(m->blocks[size_t(lane.block)]);
    // The host has the history of the pass's first rows only where the caller gave it: the ngram - 1 tokens before
    // pos0 (fewer only where the sequence starts after fewer).  Else the block hashes on the device from its window.
    const int32_t history = std::min(pos0, b.dims.ngram - 1);
    const int32_t given = prev_tokens ? std::max(n_prev, 0) : 0;
    promote_next(lane, pos0);
    const Offer o = lane_offer(lane, history, b.dims.ngram, pos0, tokens, n, prev_tokens, given);
    merge_offer(taken, o, &lp == &lanes_.front());
    if (o.cover == Cover::kFull) {
      ++stats_.early_full_hits;
      continue;
    }
    // Keep a matching `pass` prefix and issue only the uncovered tail [pass.end_pos(), pos0 + n) into `next` (e.g.,
    // when a single LBL pass grows wider than the early prefetch window).
    if (o.cover == Cover::kPrefix && !b.host_multipliers.empty()) {
      const int32_t prefix_n = o.covered;
      const int32_t tail_pos = pos0 + prefix_n;
      const int32_t tail_n = n - prefix_n;
      const int32_t tail_history = std::min(tail_pos, b.dims.ngram - 1);
      lane.next.reset();
      try {
        build_tail_prev(pos0, tokens, prefix_n, prev_tokens, given, tail_history, &tail_prev);
        std::vector<int> tail_ends;
        if (sliced) {
          for (int k = 0; k < n_ends; ++k) {
            if (ends[k] > prefix_n) tail_ends.push_back(ends[k] - prefix_n);
          }
        }
        if (tail_ends.empty()) tail_ends = build_early_ends(tail_n);
        issue_hashed(lane, lane.next, b, tail_pos, tokens + prefix_n, tail_n,
                     tail_history > 0 ? tail_prev.data() : nullptr, tail_history, tail_history,
                     tail_ends.empty() ? nullptr : tail_ends.data(), int(tail_ends.size()), true);
        ++stats_.early_tail_issues;
        continue;
      } catch (...) {
        lane.next.reset();
      }
    }
    lane.next.reset();
    lane.pass.reset();
    if (b.host_multipliers.empty()) continue;
    if (given < history) continue;
    ++stats_.misses;
    try {
      issue_hashed(lane, lane.pass, b, pos0, tokens, n, prev_tokens, given, history, ends, n_ends, false);
    } catch (...) {
      lane.pass.reset();  // the block fetches its rows itself (materialize), and reports a failure there
    }
  }
  return taken;
}

void PlePrefetcher::finish_prefill_pass(int32_t next_pos) noexcept {
  for (auto& lp : lanes_) {
    Lane& lane = *lp;
    const bool pass_has_tail =
        lane.pass.active && lane.pass.early_prefetched && int64_t(next_pos) < lane.pass.end_pos();
    const bool next_has_tail =
        lane.next.active && lane.next.early_prefetched && int64_t(next_pos) < lane.next.end_pos();
    if (pass_has_tail) {
      if (!next_has_tail && lane.next.has_storage()) lane.next.reset();
      continue;
    }
    if (next_has_tail) {
      lane.pass.move_from(lane.next);
      continue;
    }
    if (lane.next.has_storage()) lane.next.reset();
    if (lane.pass.has_storage()) lane.pass.reset();
  }
  if (!ids_.empty()) std::vector<int32_t>().swap(ids_);
}

void PlePrefetcher::end_prefill() noexcept {
  for (auto& lane : lanes_) {
    if (lane->next.has_storage()) lane->next.reset();
    if (lane->pass.has_storage()) lane->pass.reset();
  }
  if (!ids_.empty()) std::vector<int32_t>().swap(ids_);
  widest_pass_ = 0;
}

// A pass's rows hashed on the device, from its window: copied to the host once the stream reaches them, then read.
// False where the read could not be issued (the latch set).
bool PlePrefetcher::fetch_on_device(const Pass& ps, Lane& lane, const PleBlock& b) {
  flyx_seq* s = ps.s;
  const auto& buf = ps.v.b;
  const cudaStream_t st = ps.v.L.st;
  cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(st, &capturing));
  if (capturing != cudaStreamCaptureStatusNone)
    throw std::logic_error("cuda: a captured prefill pass reads PLE rows it did not fetch ahead");
  const int R = ps.rows;
  ple_hash(b.dims, window_of(s, b), buf.tokens, buf.ple_ids, R, s->P, nullptr, st);
  ids_.resize(size_mul(size_t(R), size_t(lane.heads)));
  CK(cudaMemcpyAsync(ids_.data(), buf.ple_ids, ids_.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  lane.next.reset();
  PassRows& pass = lane.pass;
  pass.reset();
  try {
    issue_into(lane, pass, ids_, s->position, R, nullptr, 0);
  } catch (...) {
    pass.reset();
    failed_->store(true, std::memory_order_release);
    return false;
  }
  return true;
}

// Streams `count` rows starting at `pos` from `seg` into `ps.v.b.ple_embed + dst_row_off * Z`, kPleStageRows at a time
// through the two staging slots: the host fills a slot once the copy two chunks back has read it, while the stream
// copies and decodes the one before.
void PlePrefetcher::stream_segment(const Pass& ps, Lane& lane, const PleBlock& b, PassRows& seg, int32_t pos,
                                   int count, int dst_row_off, int& slot_cursor) {
  const cudaStream_t st = ps.v.L.st;
  const int heads = lane.heads, D = b.dims.row_width;
  const size_t Z = size_t(heads) * size_t(D), stride = lane.stride;
  const int32_t* local = seg.local_ids.data() + size_t(pos - seg.pos0) * size_t(heads);
  const uint8_t* unique = seg.unique.data();
  for (int r = 0; r < count; r += kPleStageRows, ++slot_cursor) {
    const int rows = std::min(kPleStageRows, count - r);
    const size_t n = size_t(rows) * size_t(heads);
    // Only this chunk's I/O must precede the host gather. Later slices can still be
    // reading while the stream uploads and decodes this one, even across a pass split.
    if (!ensure_collected(lane, seg, int64_t(pos) + r + rows)) return;
    Slot& slot = lane.slots[slot_cursor & 1];
    CK(cudaEventSynchronize(slot.copied));  // the last copy that read the slot's host side is done
    const int32_t* at = local + size_t(r) * size_t(heads);
    for (size_t i = 0; i < n; ++i) std::memcpy(slot.host + i * stride, unique + size_t(at[i]) * stride, stride);
    CK(cudaMemcpyAsync(slot.device, slot.host, n * stride, cudaMemcpyHostToDevice, st));
    CK(cudaEventRecord(slot.copied, st));
    ple_decode(slot.device, stride, b.dtype, D, nullptr, int(n), ps.v.b.ple_embed + size_t(dst_row_off + r) * Z, st,
               b.scale, &ps.v.L);
  }
}

void PlePrefetcher::materialize(const Pass& ps, const PleBlock& b) {
  Lane& lane = lane_of(b);
  const flyx_seq* s = ps.s;
  PassRows& pass = lane.pass;
  PassRows& next = lane.next;
  const int32_t p0 = s->position;
  const int64_t p1 = int64_t(p0) + int64_t(ps.rows);
  const bool covered_by_pass = pass.active && p0 >= pass.pos0 && p1 <= pass.end_pos();
  const bool covered_by_next = !covered_by_pass && next.active && p0 >= next.pos0 && p1 <= next.end_pos();
  const bool covered_by_pair = !covered_by_pass && !covered_by_next && pass.active && next.active &&
                               pass.end_pos() == int64_t(next.pos0) && p0 >= pass.pos0 && int64_t(p0) < pass.end_pos() &&
                               p1 > pass.end_pos() && p1 <= next.end_pos();
  if (!covered_by_pass && !covered_by_next && !covered_by_pair) {
    if (!fetch_on_device(ps, lane, b)) return;
  }
  int slot_cursor = 0;
  PassRows& first = covered_by_next ? next : pass;
  const int n = covered_by_pair ? int(pass.end_pos() - p0) : ps.rows;
  stream_segment(ps, lane, b, first, p0, n, 0, slot_cursor);
  if (n < ps.rows && !failed_->load(std::memory_order_acquire))
    stream_segment(ps, lane, b, next, next.pos0, ps.rows - n, n, slot_cursor);
}

// ---- rounds -----------------------------------------------------------------------------------

void PlePrefetcher::ask(const Pass& ps, Lane& lane, int rows, bool last) {
  if (rows < 1 || rows > kPleRoundRows)
    throw std::logic_error("cuda: a round of " + std::to_string(rows) + " PLE rows");
  const auto& b = std::get<PleBlock>(ps.s->m->blocks[size_t(lane.block)]);
  ple_hash(b.dims, window_of(ps.s, b), last ? ps.v.b.tokens : nullptr, lane.round_ids, rows, ps.s->P,
           last ? tree_of(ps) : nullptr, ps.v.L.st, nullptr, {lane.words, last});
  if (!last) return;
  lane.asked_rows = rows;
  cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(ps.v.L.st, &capturing));
  if (capturing == cudaStreamCaptureStatusNone) expect(1);  // a captured one: as its graph goes out (expect_round)
}

void PlePrefetcher::await(const Pass& ps, Lane& lane) {
  ple_await(lane.words, ps.v.L.st);
  lane.asked_rows = 0;
}

void PlePrefetcher::ask_anchor(const Pass& ps) {
  for (auto& lane : lanes_) ask(ps, *lane, 1, false);
}

void PlePrefetcher::begin_round(const Pass& ps) {
  for (auto& lane : lanes_)
    if (!lane->asked_rows) ask(ps, *lane, ps.rows, true);
}

void PlePrefetcher::materialize_round(const Pass& ps, const PleBlock& b) {
  Lane& lane = lane_of(b);
  if (lane.asked_rows && lane.asked_rows != ps.rows) await(ps, lane);
  if (!lane.asked_rows) ask(ps, lane, ps.rows, true);
  await(ps, lane);
  ple_decode(lane.round_packed, lane.stride, b.dtype, b.dims.row_width, nullptr, ps.rows * lane.heads,
             ps.v.b.ple_embed, ps.v.L.st, b.scale, &ps.v.L);
}

void PlePrefetcher::end_pass(const Pass& ps) {
  for (auto& lane : lanes_)
    if (lane->asked_rows) await(ps, *lane);
}

void PlePrefetcher::expect(int asks) {
  {
    std::lock_guard lock(due_mu_);
    due_ += asks;
  }
  due_cv_.notify_one();
}

// The lane's ring, where it asks for more rows than are read: this thread reads them, and answers the last ask.  Rows
// that could not be read are answered too: the round ends, and its caller finds the latch.
bool PlePrefetcher::answer(Lane& lane) noexcept {
  if (!lane.words->asked) return false;
  std::lock_guard lock(answer_mu_);
  const uint32_t word = lane.words->asked;
  std::atomic_thread_fence(std::memory_order_acquire);  // the ids it rang for
  const size_t rows = word & ~kPleLastAsk, heads = size_t(lane.heads), first = lane.read_rows * heads;
  const bool last = word & kPleLastAsk;
  if (!last && rows <= lane.read_rows) return false;
  try {
    if (rows > lane.read_rows && !failed_->load(std::memory_order_acquire))
      lane.store->gather(lane.round_ids + first, rows * heads - first, lane.round_packed + first * lane.stride);
  } catch (...) {
    failed_->store(true, std::memory_order_release);
  }
  lane.read_rows = rows;
  if (last) {
    lane.drop_round();
    --due_;
    std::atomic_thread_fence(std::memory_order_release);  // the rows, and the word taken back, before the answer
    lane.words->answered = 1;
  }
  return true;
}

// The reader's thread.  Nothing wakes it at a ring: it watches the words while a round is out, but sleeps through most
// of the time from a round's answer to the next round's first ask, as the last rounds had it (the shortest at once, a
// longer one a tenth at a time: a prompt's pass between two rounds says nothing of the next).
void PlePrefetcher::answer_rounds() noexcept {
  using Clock = std::chrono::steady_clock;
  auto last = Clock::now();
  double quiet_us = 0;
  bool between = false;  // the last round is answered whole, and the next has not asked
  while (true) {
    if (!due_) {
      std::unique_lock lock(due_mu_);
      due_cv_.wait(lock, [&] { return stop_ || due_; });
      last = Clock::now();
      between = false;
    }
    if (stop_) return;
    const int out = due_;
    const auto now = Clock::now();
    bool rung = false;
    for (auto& lane : lanes_) rung = answer(*lane) || rung;
    if (rung) {
      if (between)
        quiet_us = std::min(1.1 * quiet_us + 100, std::chrono::duration<double, std::micro>(now - last).count());
      last = Clock::now();
      between = due_ < out;
      if (between && due_ && quiet_us > 1000) sleep_us(int64_t(0.8 * quiet_us - 300));
    } else if (now - last < kWatchFor) {
      relax();
    } else {
      sleep_us(500);
    }
  }
}

}  // namespace flyx::cuda
