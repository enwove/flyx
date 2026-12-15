// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include "backends/cuda/runtime/ple_prefetch.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <variant>

#include "backends/cuda/backend.h"
#include "backends/cuda/regions/layers.h"
#include "ops/ple/hash.h"

namespace flyx::cuda {
namespace {

// Host functions of a round's read on the side stream: they run in the order the stream gives them, a capture's too.
void CUDART_CB issue_cb(void* data) noexcept {
  auto& op = *static_cast<PlePrefetcher::Op*>(data);
  if (op.failed->load(std::memory_order_acquire)) return;
  try {
    *op.pending = op.store->issue(op.ids, op.count, op.packed);
  } catch (...) {
    op.failed->store(true, std::memory_order_release);
  }
}

void CUDART_CB collect_cb(void* data) noexcept {
  auto& op = *static_cast<PlePrefetcher::Op*>(data);
  try {
    op.store->collect(*op.pending);
  } catch (...) {
    op.failed->store(true, std::memory_order_release);
  }
}

// An adaptive round's read (fetch_decided): its host function on the round graph's stream, after the copies of the
// decided branch and of the ids; the copy of the rows to the device follows it.
void CUDART_CB read_decided_cb(void* data) noexcept {
  auto& op = *static_cast<PlePrefetcher::DecidedOp*>(data);
  if (op.failed->load(std::memory_order_acquire)) return;
  try {
    const int32_t b = *op.bucket;
    if (b < 0 || size_t(b) >= op.rows.size()) throw std::out_of_range("PLE: an adaptive round decided no branch");
    op.store->gather(op.ids, size_t(op.rows[size_t(b)]) * op.heads, op.packed);
  } catch (...) {
    op.failed->store(true, std::memory_order_release);
  }
}

PleWindow window_of(const flyx_seq* s, const PleBlock& b) {
  const auto& sc = s->sconv.at(size_t(b.state));
  return PleWindow{sc.win, sc.replay, sc.w_stride, sc.r_stride};
}

}  // namespace

void PlePrefetcher::PassRows::reset() noexcept {
  // First the batch: dropping it gives up the pages no reader has started (a pass that threw before its last slice)
  // and waits for the reads in flight into `unique`, which is freed only after.
  batch = {};
  plan = {};
  std::vector<int64_t>().swap(slice_ends);
  std::vector<uint8_t>().swap(unique);
  std::vector<int32_t>().swap(prefetched_tokens);
  std::vector<int32_t>().swap(prefetched_prev);
  active = false;
  early_prefetched = false;
  collected = 0;
  pos0 = rows = 0;
}

void PlePrefetcher::issue_pass(Lane& lane, const std::vector<int32_t>& ids, int32_t pos0, int32_t rows,
                               const int* ends, int n_ends) {
  PassRows& pass = lane.pass;
  const size_t heads = size_t(lane.heads);
  std::vector<size_t> slot_ends;
  if (n_ends > 1) {
    slot_ends.reserve(size_t(n_ends));
    for (int k = 0; k < n_ends; ++k) slot_ends.push_back(size_t(ends[k]) * heads);
  } else {
    slot_ends.push_back(ids.size());
  }
  pass.plan = lane.store->plan_compact_slices(ids.data(), ids.size(), slot_ends.data(), slot_ends.size());
  pass.slice_ends.clear();
  for (const size_t end : slot_ends) pass.slice_ends.push_back(int64_t(pos0) + int64_t(end / heads));
  pass.unique.resize(pass.plan.unique_bytes());
  pass.batch = lane.store->issue_unique_slices(pass.plan, pass.unique.data());
  pass.collected = 0;
  pass.pos0 = pos0;
  pass.rows = rows;
  pass.active = true;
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
    lane->round_ids = s->host_alloc<int32_t>(round_ids);
    lane->round_ids_dev = s->alloc<int32_t>(round_ids);
    if (!s->dry) CK(create_event_flags(&lane->ready, cudaEventDisableTiming));
    lane->ops.resize(size_t(kPleRoundRows) + 1);
    for (int n = 1; n <= kPleRoundRows; ++n)
      lane->ops[size_t(n)] = {lane->store, lane->round_ids, lane->slots[0].host, size_t(n) * size_t(lane->heads),
                              &lane->pending, failed};
    lanes_.push_back(std::move(lane));
  }
  if (!lanes_.empty()) decided_bucket_ = s->host_alloc<int32_t>(1);
  if (lanes_.empty() || s->dry) return;
  CK(create_stream_flags(&side_, cudaStreamNonBlocking));
  CK(create_event_flags(&fork_, cudaEventDisableTiming));
  CK(create_event_flags(&join_, cudaEventDisableTiming));
}

void PlePrefetcher::release() noexcept {
  if (side_) cudaStreamSynchronize(side_);
  for (auto& lane : lanes_) {
    lane->pending = {};
    lane->pass.reset();
    for (Slot& slot : lane->slots)
      if (slot.copied) cudaEventDestroy(slot.copied);
    if (lane->ready) cudaEventDestroy(lane->ready);
  }
  lanes_.clear();
  decided_ops_.clear();
  decided_bucket_ = nullptr;
  std::vector<int32_t>().swap(ids_);
  if (fork_) cudaEventDestroy(fork_);
  if (join_) cudaEventDestroy(join_);
  if (side_) cudaStreamDestroy(side_);
  fork_ = join_ = nullptr;
  side_ = nullptr;
}

void PlePrefetcher::synchronize() {
  if (!side_) return;
  CK(cudaStreamSynchronize(side_));
  for (auto& lane : lanes_) {
    lane->pending = {};
    lane->round_open = false;
  }
}

PlePrefetcher::Lane& PlePrefetcher::lane_of(const PleBlock& b) {
  for (auto& lane : lanes_)
    if (lane->state == b.state) return *lane;
  throw std::logic_error("cuda: a PLE block off the device without its session's staging");
}

// ---- prefill ----------------------------------------------------------------------------------

void PlePrefetcher::prefetch_prompt(const flyx_bmodel* m, int32_t pos0, const int32_t* tokens, int32_t n,
                                    const int32_t* prev_tokens, int32_t n_prev) noexcept {
  if (lanes_.empty() || !m || !tokens || n <= 0 || pos0 < 0) return;
  // 2048-row slices refine every power-of-2 layer-major sub-pass width (2048, 4096, 8192, 16384), so materialize()
  // waits only for slices up to each sub-pass's end while later slices keep reading in parallel; <= 2048 stays one.
  constexpr int32_t kEarlySliceRows = 2048;
  std::vector<int> early_ends;
  try {
    if (n > kEarlySliceRows) {
      early_ends.reserve(size_t((int64_t(n) + kEarlySliceRows - 1) / kEarlySliceRows));
      for (int64_t e = kEarlySliceRows; e < int64_t(n); e += kEarlySliceRows) early_ends.push_back(int(e));
      early_ends.push_back(int(n));
    }
  } catch (...) {
    return;
  }
  const int* ends = early_ends.empty() ? nullptr : early_ends.data();
  const int n_ends = int(early_ends.size());
  for (auto& lp : lanes_) {
    Lane& lane = *lp;
    lane.pass.reset();
    const auto& b = std::get<PleBlock>(m->blocks[size_t(lane.block)]);
    if (b.host_multipliers.empty()) continue;
    const int32_t history = std::min(pos0, b.dims.ngram - 1);
    const int32_t given = prev_tokens ? std::max(n_prev, 0) : 0;
    if (given < history) continue;
    try {
      ids_.resize(size_mul(size_t(n), size_t(lane.heads)));
      ops::ple::hash_pass(b.dims, b.host_multipliers.data(), b.host_offsets.data(), b.host_moduli.data(), pos0, tokens,
                          n, prev_tokens, given, ids_.data());
      lane.pass.prefetched_tokens.assign(tokens, tokens + n);
      if (history > 0) lane.pass.prefetched_prev.assign(prev_tokens + (given - history), prev_tokens + given);
      issue_pass(lane, ids_, pos0, n, ends, n_ends);
      lane.pass.early_prefetched = true;
    } catch (...) {
      lane.pass.reset();
    }
  }
}

void PlePrefetcher::begin_prefill(const flyx_bmodel* m, int32_t pos0, const int32_t* tokens, int32_t n,
                                  const int32_t* prev_tokens, int32_t n_prev, const int* sub_bounds, int n_subs) {
  if (lanes_.empty() || !tokens || n <= 0) return;
  // The sub-passes' row ends (sub_bounds[1 ..]) where they cut the pass in ascending slices; else one slice.
  bool sliced = sub_bounds && n_subs > 1 && sub_bounds[0] == 0 && sub_bounds[n_subs] == n;
  for (int k = 0; sliced && k < n_subs; ++k) sliced = sub_bounds[k] <= sub_bounds[k + 1];
  const int* ends = sliced ? sub_bounds + 1 : nullptr;
  const int n_ends = sliced ? n_subs : 0;
  for (auto& lp : lanes_) {
    Lane& lane = *lp;
    const auto& b = std::get<PleBlock>(m->blocks[size_t(lane.block)]);
    // The host has the history of the pass's first rows only where the caller gave it: the ngram - 1 tokens before
    // pos0 (fewer only where the sequence starts after fewer).  Else the block hashes on the device from its window.
    const int32_t history = std::min(pos0, b.dims.ngram - 1);
    const int32_t given = prev_tokens ? std::max(n_prev, 0) : 0;
    if (lane.pass.active && lane.pass.early_prefetched && lane.pass.pos0 == pos0 && lane.pass.rows >= n &&
        size_t(n) <= lane.pass.prefetched_tokens.size() &&
        std::memcmp(tokens, lane.pass.prefetched_tokens.data(), size_t(n) * sizeof(int32_t)) == 0 &&
        (history <= 0 ||
         (given >= history && lane.pass.prefetched_prev.size() >= size_t(history) &&
          std::memcmp(prev_tokens + (given - history),
                      lane.pass.prefetched_prev.data() + (lane.pass.prefetched_prev.size() - size_t(history)),
                      size_t(history) * sizeof(int32_t)) == 0))) {
      lane.pass.early_prefetched = false;
      std::vector<int32_t>().swap(lane.pass.prefetched_tokens);
      std::vector<int32_t>().swap(lane.pass.prefetched_prev);
      continue;
    }
    lane.pass.reset();
    if (b.host_multipliers.empty()) continue;
    if (given < history) continue;
    try {
      ids_.resize(size_mul(size_t(n), size_t(lane.heads)));
      ops::ple::hash_pass(b.dims, b.host_multipliers.data(), b.host_offsets.data(), b.host_moduli.data(), pos0, tokens,
                          n, prev_tokens, given, ids_.data());
      issue_pass(lane, ids_, pos0, n, ends, n_ends);
    } catch (...) {
      lane.pass.reset();  // the block fetches its rows itself (materialize), and reports a failure there
    }
  }
}

void PlePrefetcher::end_prefill() noexcept {
  for (auto& lane : lanes_) lane->pass.reset();
  std::vector<int32_t>().swap(ids_);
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
  PassRows& pass = lane.pass;
  pass.reset();
  try {
    issue_pass(lane, ids_, s->position, R, nullptr, 0);
  } catch (...) {
    pass.reset();
    failed_->store(true, std::memory_order_release);
    return false;
  }
  return true;
}

// The pass's rows from its distinct rows on the host, kPleStageRows at a time through the two slots: the host fills a
// slot once the copy two chunks back has read it, while the stream copies and decodes the one before.
void PlePrefetcher::stream_rows(const Pass& ps, Lane& lane, const PleBlock& b) {
  const PassRows& pass = lane.pass;
  const cudaStream_t st = ps.v.L.st;
  const int R = ps.rows, heads = lane.heads, D = b.dims.row_width;
  const size_t Z = size_t(heads) * size_t(D), stride = lane.stride;
  const int32_t* local = pass.plan.local_ids.data() + size_t(ps.s->position - pass.pos0) * size_t(heads);
  const uint8_t* unique = pass.unique.data();
  for (int r = 0, c = 0; r < R; r += kPleStageRows, ++c) {
    const int rows = std::min(kPleStageRows, R - r);
    const size_t n = size_t(rows) * size_t(heads);
    Slot& slot = lane.slots[c & 1];
    CK(cudaEventSynchronize(slot.copied));
    const int32_t* at = local + size_t(r) * size_t(heads);
    for (size_t i = 0; i < n; ++i) std::memcpy(slot.host + i * stride, unique + size_t(at[i]) * stride, stride);
    CK(cudaMemcpyAsync(slot.device, slot.host, n * stride, cudaMemcpyHostToDevice, st));
    CK(cudaEventRecord(slot.copied, st));
    ple_decode(slot.device, stride, b.dtype, D, nullptr, int(n), ps.v.b.ple_embed + size_t(r) * Z, st, b.scale);
  }
}

void PlePrefetcher::materialize(const Pass& ps, const PleBlock& b) {
  Lane& lane = lane_of(b);
  const flyx_seq* s = ps.s;
  PassRows& pass = lane.pass;
  const bool covered = pass.active && s->position >= pass.pos0 &&
                       int64_t(s->position) + ps.rows <= int64_t(pass.pos0) + pass.rows;
  if (!covered && !fetch_on_device(ps, lane, b)) return;
  // The (sub-)pass waits for the slices up to the one its last row is in: every row it reads is a row of one of them
  // (a row is in the first slice that uses it).  Each slice is waited for once, by the first sub-pass to need it.
  const int64_t end = int64_t(s->position) + ps.rows;
  size_t need = 1;
  while (need < pass.slice_ends.size() && pass.slice_ends[need - 1] < end) ++need;
  if (pass.collected < need) {
    pass.collected = need;
    try {
      lane.store->collect_slices(pass.batch, need);
    } catch (...) {
      pass.collected = pass.slice_ends.size();
      failed_->store(true, std::memory_order_release);
    }
  }
  if (failed_->load(std::memory_order_acquire)) return;
  stream_rows(ps, lane, b);
}

// ---- rounds -----------------------------------------------------------------------------------

void PlePrefetcher::issue_round(const Pass& ps, Lane& lane, const PleBlock& b) {
  const int R = ps.rows;
  if (R < 1 || R > kPleRoundRows) throw std::logic_error("cuda: a round of " + std::to_string(R) + " PLE rows");
  const cudaStream_t st = ps.v.L.st;
  ple_hash(b.dims, window_of(ps.s, b), ps.v.b.tokens, lane.round_ids_dev, R, ps.s->P, tree_of(ps), st);
  CK(cudaEventRecord(fork_, st));
  CK(cudaStreamWaitEvent(side_, fork_, 0));
  CK(cudaMemcpyAsync(lane.round_ids, lane.round_ids_dev, size_t(R) * size_t(lane.heads) * sizeof(int32_t),
                     cudaMemcpyDeviceToHost, side_));
  CK(cudaLaunchHostFunc(side_, issue_cb, &lane.ops[size_t(R)]));
  lane.round_open = true;
  lane.round_rows = R;
}

void PlePrefetcher::close_round(Lane& lane, cudaStream_t st) {
  CK(cudaLaunchHostFunc(side_, collect_cb, &lane.ops[size_t(lane.round_rows)]));
  CK(cudaEventRecord(join_, side_));
  CK(cudaStreamWaitEvent(st, join_, 0));
  lane.round_open = false;
}

void PlePrefetcher::begin_round(const Pass& ps) {
  for (auto& lane : lanes_)
    if (!lane->round_open) issue_round(ps, *lane, std::get<PleBlock>(ps.s->m->blocks[size_t(lane->block)]));
}

void PlePrefetcher::materialize_round(const Pass& ps, const PleBlock& b) {
  Lane& lane = lane_of(b);
  const cudaStream_t st = ps.v.L.st;
  if (lane.round_open && lane.round_rows != ps.rows) close_round(lane, st);
  if (!lane.round_open) issue_round(ps, lane, b);
  const int R = ps.rows;
  const size_t n = size_t(R) * size_t(lane.heads);
  Slot& slot = lane.slots[0];
  CK(cudaLaunchHostFunc(side_, collect_cb, &lane.ops[size_t(R)]));
  CK(cudaMemcpyAsync(slot.device, slot.host, n * lane.stride, cudaMemcpyHostToDevice, side_));
  CK(cudaEventRecord(lane.ready, side_));
  CK(cudaStreamWaitEvent(st, lane.ready, 0));
  lane.round_open = false;
  ple_decode(slot.device, lane.stride, b.dtype, b.dims.row_width, nullptr, int(n), ps.v.b.ple_embed, st, b.scale);
}

void PlePrefetcher::end_pass(const Pass& ps) {
  for (auto& lane : lanes_)
    if (lane->round_open) close_round(*lane, ps.v.L.st);
}

// ---- adaptive rounds --------------------------------------------------------------------------

// A row's ids read only its own token and those before it (ple_hash): the widest branch's ids hold every narrower
// branch's, and rows past the drafts a stopped step drafted hash stale drafts into ids no branch reads.
void PlePrefetcher::hash_widest(const Pass& ps, int rows) {
  if (rows < 1 || rows > kPleRoundRows) throw std::logic_error("cuda: an adaptive round of " + std::to_string(rows) +
                                                               " PLE rows");
  for (auto& lane : lanes_) {
    const auto& b = std::get<PleBlock>(ps.s->m->blocks[size_t(lane->block)]);
    ple_hash(b.dims, window_of(ps.s, b), ps.v.b.tokens, lane->round_ids_dev, rows, ps.s->P, tree_of(ps), ps.v.L.st);
  }
}

void PlePrefetcher::fetch_decided(const flyx_plan* p, const int32_t* bucket_dev, int rows, cudaStream_t st) {
  if (rows < 1 || rows > kPleRoundRows) throw std::logic_error("cuda: an adaptive round of " + std::to_string(rows) +
                                                               " PLE rows");
  std::vector<int32_t> branch_rows;
  for (const int c : p->checkpoints) {
    if (c < 0 || c + 1 > rows) throw std::logic_error("cuda: an adaptive round's branch past its PLE rows");
    branch_rows.push_back(c + 1);
  }
  CK(cudaMemcpyAsync(decided_bucket_, bucket_dev, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
  for (auto& lp : lanes_) {
    Lane& lane = *lp;
    DecidedOp* op = nullptr;
    for (DecidedOp& o : decided_ops_)
      if (o.ids == lane.round_ids && o.rows == branch_rows) op = &o;
    if (!op) {
      decided_ops_.push_back({lane.store, lane.round_ids, lane.slots[0].host, size_t(lane.heads), decided_bucket_,
                              branch_rows, failed_});
      op = &decided_ops_.back();
    }
    const size_t n = size_t(rows) * size_t(lane.heads);
    CK(cudaMemcpyAsync(lane.round_ids, lane.round_ids_dev, n * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CK(cudaLaunchHostFunc(st, read_decided_cb, op));
    CK(cudaMemcpyAsync(lane.slots[0].device, lane.slots[0].host, n * lane.stride, cudaMemcpyHostToDevice, st));
  }
}

void PlePrefetcher::decode_preloaded(const Pass& ps, const PleBlock& b) {
  Lane& lane = lane_of(b);
  const int R = ps.rows;
  if (R < 1 || R > kPleRoundRows) throw std::logic_error("cuda: a round of " + std::to_string(R) + " PLE rows");
  ple_decode(lane.slots[0].device, lane.stride, b.dtype, b.dims.row_width, nullptr, R * lane.heads, ps.v.b.ple_embed,
             ps.v.L.st, b.scale);
}

}  // namespace flyx::cuda
