// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A pass's transfers as one fence program (backends/cuda/runtime/paged/fence_program.h), the lane arbiter
// (transfer_arbiter.h) and TransferEngine (transfer_engine.h) on random passes, without a GPU:
//   - every compiled program of 10,000+ random passes (pass-by-pass and layer-by-layer with 2, 4 and 8 slices a layer,
//     looped layers, tight arena reuse with pull_ahead 1..3 and stage_ahead 0..2, a bounded staging ring, clobbers
//     with evictions to pinned and pageable host copies, tail restores, external prefetch offers, write-backs under
//     later pulls) passes its cycle and issue-window checks, and an independent brute-force oracle finds every
//     read-after-write, write-after-read and write-after-write overlap of two ops (device bytes, host copies, the
//     physical staging-ring slots) ordered by the program's waits, lane order and ring waits: 0 missing fences;
//   - TransferEngine runs each program on a discrete-event model of the device (four GPU streams with CUDA's event
//     semantics, one shared host-to-device copy engine, host lanes, random op times with 1x..10x jitter and 10x
//     stalls): every op's reads see the values the plan's sequential order gives them at the op's start and end, a
//     write in progress poisons its bytes, the final device and host contents are the plan's: 0 stale reads, 0
//     overwrites, 0 deadlocks, 0 waits on events never recorded;
//   - deliberate cycles (staging-ring capacity, cross-lane waits, random back edges into valid programs) are rejected,
//     every one, with the cycle named;
//   - the arbiter: kH2DCritical before kH2DBackground, background chunks of the 2 ms pacing size with at most two in
//     flight, kCpuStage > kCpuDrain > a restore's host phase, evictions a pull waits for critical and early;
//   - StepExecutor's fences from the program (plan_step_fences) on random step lists, against a byte-level model of
//     its copy and compute streams: every accepted pass runs in its logical order, every refused one has a conflict
//     no fences of the executor can order, and a dropped fence is caught;
//   - online batches (the phase switch's swaps on the kH2DCritical and kD2H streams), on a word-level model of the two
//     streams with 1x..10x jitter: random restores, evictions, bounced moves and moves staged through the D2H stream
//     over overlapping ranges, with pump/wait/sync between them, read the values their issue order gives them (0
//     corrupted words), deferred work runs once each in issue order after its batch, and a failure part-way leaves
//     recover() running only the on_recover work of batches that completed, with no stale waits afterwards; without
//     order_batch the hazards show up;
//   - the background lane (tail restores) on a threaded model of the tail stream: jobs in deadline order, chunks of
//     what the measured link moves in 2 ms with at most two in flight, no copy started while a critical copy is
//     issued, a low-zone stop, cancel, a pageable restore yielding to staging, an error reported by drain, a pass
//     finishing while restores still run;
//   - copies outside the program (run_now on kH2DCritical, submit_d2h on kD2H: what TransferLanes issues for loads,
//     binds, sparse K/V, checkpoints, resident uploads and evictions): issued under CriticalHold, so no restore copy
//     starts meanwhile, after the tokens they name, no token taken by a copy that throws, carried across a program
//     load (a program with its own copies in flight refuses the next), order_after_background after a drain; and
//     1,500+ random interleavings beside random passes on the jittered device model: 0 deadlocks, 0 missing waits,
//     0 waits on tokens never recorded, no background chunk beside a critical copy;
//   - the checks are not vacuous: a wait dropped from a valid program is found by the oracle (unless other edges imply
//     it) and, run on the device model, shows up as stale reads or overwrites.
// No GPU.  An optional argument scales the number of random passes (default 1).
#include "backends/cuda/runtime/paged/fence_program.h"
#include "backends/cuda/runtime/paged/transfer_arbiter.h"
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::cuda::paged;

namespace {

using Rng = std::mt19937_64;
int pick(Rng& rng, int lo, int hi) { return lo + int(rng() % uint64_t(hi - lo + 1)); }
bool chance(Rng& rng, int percent) { return int(rng() % 100) < percent; }

// ---- Random passes ------------------------------------------------------------------------------------------------

struct GenPass {
  PassDescription d;
  std::vector<int> offer_ready;  // the step at whose begin each offer is registered
  std::string shape;
};

GenPass random_pass(Rng& rng, bool large) {
  GenPass g;
  PassDescription& d = g.d;
  const bool layer_by_layer = chance(rng, 50);
  const int slices = layer_by_layer ? (1 << pick(rng, 1, 3)) : 1;
  const int loops = chance(rng, 30) ? pick(rng, 2, 3) : 1;  // looped layers: the same layers again, new steps
  const int layers = large ? pick(rng, 6, 16) : pick(rng, 1, 5);
  d.num_steps = std::min(large ? 192 : 40, layers * slices * loops);
  d.pull_ahead = pick(rng, 1, 3);
  d.stage_ahead = pick(rng, 0, 2);
  d.ring_slots = chance(rng, 25) ? 0 : pick(rng, 1, 4);
  const bool dense = chance(rng, 50);  // offsets anywhere in a small arena; otherwise a wrapping bump allocator
  g.shape = std::string(layer_by_layer ? "layer_by_layer x" + std::to_string(slices) : "pass_by_pass") +
            " loops " + std::to_string(loops) + " steps " + std::to_string(d.num_steps) + " pull_ahead " +
            std::to_string(d.pull_ahead) + " stage_ahead " + std::to_string(d.stage_ahead) + " ring " +
            std::to_string(d.ring_slots) + (dense ? " dense" : " bump");
  const int n = d.num_steps;

  // Device bytes: the arena [0, A), the pool's slots from P0 (overlapping the arena's top: clobbered), the offers' region.
  const size_t arena = size_t(pick(rng, 16, 64));
  const int objects = pick(rng, 1, 5);
  std::vector<std::pair<size_t, size_t>> slot(static_cast<size_t>(objects));
  size_t p0 = arena - size_t(pick(rng, 0, int(arena / 2)));
  for (int o = 0; o < objects; ++o) {
    slot[size_t(o)] = {p0, size_t(pick(rng, 2, 6))};
    p0 += slot[size_t(o)].second;
  }
  size_t offer_at = std::max(p0, arena) + 1;  // above the arena and the slots: no op touches it before its offer
  size_t bump = 0;
  auto place = [&](size_t bytes) -> size_t {
    if (dense) return size_t(rng() % (arena - bytes + 1));
    if (bump + bytes > arena) bump = 0;
    const size_t at = bump;
    bump += bytes;
    return at;
  };

  for (int s = 0; s < n; ++s) {
    for (int k = 0, m = pick(rng, 0, 3); k < m; ++k) {
      PassPiece p;
      p.kind = PassPieceKind::kPull;
      p.step = s;
      p.bytes = size_t(pick(rng, 1, 6));
      p.last_use = std::min(n - 1, s + (chance(rng, 25) ? pick(rng, 1, 3) : 0));
      const int src = pick(rng, 0, 99);
      if (src < 50) {
        p.source = PullSource::kPinned;
      } else if (src < 70) {
        p.source = PullSource::kPageable;
      } else if (src < 85) {
        p.source = PullSource::kDisk;
      } else {
        p.source = PullSource::kExternalOffer;
        p.offer = d.num_offers++;
        p.offset = offer_at;
        offer_at += p.bytes;
        g.offer_ready.push_back(pick(rng, 0, s));
        d.pieces.push_back(p);
        continue;
      }
      p.offset = place(p.bytes);
      d.pieces.push_back(p);
    }
    for (int k = 0, m = pick(rng, 0, 2); k < m; ++k) {
      PassPiece p;
      p.kind = PassPieceKind::kAllocate;
      p.step = s;
      p.bytes = size_t(pick(rng, 1, 4));
      p.offset = place(p.bytes);
      p.last_use = std::min(n - 1, s + pick(rng, 0, 3));
      d.pieces.push_back(p);
    }
    if (chance(rng, 50)) {
      PassPiece p;
      p.kind = PassPieceKind::kWorkspace;
      p.step = s;
      p.bytes = size_t(pick(rng, 1, 6));
      p.offset = place(p.bytes);
      d.pieces.push_back(p);
    }
    for (int k = 0, m = pick(rng, 0, 2); k < m; ++k) {
      const auto& sl = slot[size_t(pick(rng, 0, objects - 1))];
      PassPiece p;
      p.kind = PassPieceKind::kResident;
      p.step = s;
      p.offset = sl.first;
      p.bytes = sl.second;
      d.pieces.push_back(p);
    }
    if (chance(rng, 30)) {
      PassPiece p;
      p.kind = PassPieceKind::kWriteBack;
      p.step = s;
      p.bytes = size_t(pick(rng, 1, 4));
      if (chance(rng, 20)) {  // a write-back of a slot's bytes (K/V written back from its decode slot)
        const auto& sl = slot[size_t(pick(rng, 0, objects - 1))];
        p.offset = sl.first;
        p.bytes = std::min(p.bytes, sl.second);
      } else {
        p.offset = place(p.bytes);
      }
      p.compute_writes = chance(rng, 80);
      d.pieces.push_back(p);
    }
  }
  if (d.num_offers > 0 && chance(rng, 30)) {
    ++d.num_offers;  // an offer no piece names: registered, never waited for
    g.offer_ready.push_back(pick(rng, 0, n - 1));
  }

  // Clobbers: a slot's first write (pulls for s, compute writes at s) makes it one.
  auto overlaps = [](size_t a, size_t ab, size_t b, size_t bb) { return a < b + bb && b < a + ab; };
  std::vector<int> first_write(static_cast<size_t>(objects), -1);
  for (int o = 0; o < objects; ++o) {
    const auto& sl = slot[size_t(o)];
    int best = -1;
    for (const PassPiece& p : d.pieces) {
      const bool writes = p.kind == PassPieceKind::kPull || p.kind == PassPieceKind::kAllocate ||
                          p.kind == PassPieceKind::kWorkspace ||
                          (p.kind == PassPieceKind::kWriteBack && p.compute_writes);
      if (writes && overlaps(p.offset, p.bytes, sl.first, sl.second) && (best < 0 || p.step < best)) best = p.step;
    }
    first_write[size_t(o)] = best;
    if (best >= 0) {
      PassClobber c;
      c.object = o;
      c.first_write_step = best;
      c.offset = sl.first;
      c.bytes = sl.second;
      c.evict = chance(rng, 75);
      c.pageable = chance(rng, 50);
      d.clobbers.push_back(c);
    }
  }
  // Tail restores: an object's slot once the pass released it (at or after its clobber).
  for (int o = 0; o < objects; ++o) {
    if (!chance(rng, 60)) continue;
    PassTailRestore t;
    t.object = o;
    t.release_step = pick(rng, std::max(0, first_write[size_t(o)]), n - 1);
    t.offset = slot[size_t(o)].first;
    t.bytes = slot[size_t(o)].second;
    t.pageable = chance(rng, 50);
    d.tails.push_back(t);
  }
  return g;
}

// ---- The independent oracle ---------------------------------------------------------------------------------------
// The plan's sequential order, derived from the description alone (not from the compiled ops), with the physical
// staging-ring slots: every conflicting pair must be ordered in the program.

constexpr size_t kOracleRing = size_t(1) << 50;
constexpr size_t kOraclePrivate = size_t(1) << 51;

struct OracleOp {
  FenceOpKind kind;
  int source;
  int step;
  std::vector<FenceAccess> acc;
};

std::vector<OracleOp> oracle_ops(const PassDescription& d) {
  std::vector<OracleOp> out;
  size_t priv = 0, staged = 0;
  auto dev = [](size_t lo, size_t b, bool w) { return FenceAccess{AccessSpace::kDevice, lo, lo + b, w}; };
  auto host = [](size_t k, bool w) { return FenceAccess{AccessSpace::kHost, k, k + 1, w}; };
  const int n = d.num_steps;
  for (int s = 0; s < n; ++s) {
    for (size_t i = 0; i < d.clobbers.size(); ++i) {
      const PassClobber& c = d.clobbers[i];
      if (!c.evict || !c.bytes || c.first_write_step != s) continue;
      if (c.pageable) {
        const size_t b = kOraclePrivate + priv++;
        out.push_back({FenceOpKind::kEvict, int(i), s, {dev(c.offset, c.bytes, false), host(b, true)}});
        out.push_back({FenceOpKind::kDrain, int(i), s, {host(b, false), host(size_t(c.object), true)}});
      } else {
        out.push_back({FenceOpKind::kEvict, int(i), s, {dev(c.offset, c.bytes, false), host(size_t(c.object), true)}});
      }
    }
    for (size_t i = 0; i < d.pieces.size(); ++i) {
      const PassPiece& p = d.pieces[i];
      if (p.kind != PassPieceKind::kPull || p.step != s || !p.bytes) continue;
      if (p.source == PullSource::kExternalOffer) {
        out.push_back({FenceOpKind::kOffer, int(i), s, {dev(p.offset, p.bytes, true)}});
        continue;
      }
      if (p.source == PullSource::kPinned) {
        out.push_back({FenceOpKind::kPull, int(i), s, {dev(p.offset, p.bytes, true)}});
        continue;
      }
      const size_t ring = kOracleRing + (d.ring_slots > 0 ? staged % size_t(d.ring_slots) : staged);
      ++staged;
      if (p.source == PullSource::kDisk) {
        const size_t b = kOraclePrivate + priv++;
        out.push_back({FenceOpKind::kDiskRead, int(i), s, {host(b, true)}});
        out.push_back({FenceOpKind::kStage, int(i), s, {host(b, false), host(ring, true)}});
      } else {
        out.push_back({FenceOpKind::kStage, int(i), s, {host(ring, true)}});
      }
      out.push_back({FenceOpKind::kPull, int(i), s, {host(ring, false), dev(p.offset, p.bytes, true)}});
    }
    OracleOp compute{FenceOpKind::kCompute, -1, s, {}};
    for (const PassPiece& p : d.pieces) {
      if (!p.bytes) continue;
      const int last = p.last_use < 0 ? p.step : p.last_use;
      switch (p.kind) {
        case PassPieceKind::kPull:
          if (p.step <= s && s <= last) compute.acc.push_back(dev(p.offset, p.bytes, false));
          break;
        case PassPieceKind::kAllocate:
          if (p.step == s) compute.acc.push_back(dev(p.offset, p.bytes, true));
          else if (p.step < s && s <= last) compute.acc.push_back(dev(p.offset, p.bytes, false));
          break;
        case PassPieceKind::kWorkspace:
          if (p.step == s) compute.acc.push_back(dev(p.offset, p.bytes, true));
          break;
        case PassPieceKind::kResident:
          if (p.step == s) compute.acc.push_back(dev(p.offset, p.bytes, false));
          break;
        case PassPieceKind::kWriteBack:
          if (p.step == s && p.compute_writes) compute.acc.push_back(dev(p.offset, p.bytes, true));
          break;
      }
    }
    out.push_back(std::move(compute));
    for (size_t i = 0; i < d.pieces.size(); ++i) {
      const PassPiece& p = d.pieces[i];
      if (p.kind == PassPieceKind::kWriteBack && p.step == s && p.bytes)
        out.push_back({FenceOpKind::kWriteBack, int(i), s, {dev(p.offset, p.bytes, false)}});
    }
    for (size_t i = 0; i < d.tails.size(); ++i) {
      const PassTailRestore& t = d.tails[i];
      if (t.release_step == s && t.bytes)
        out.push_back({FenceOpKind::kTailRestore, int(i), s,
                       {host(size_t(t.object), false), dev(t.offset, t.bytes, true)}});
    }
  }
  return out;
}

struct OracleResult {
  long pairs = 0;
  long missing = 0;
  bool mapped = true;
  std::string first;
};

OracleResult oracle_check(const PassDescription& d, const FenceProgram& p, const FenceReachability& reach) {
  OracleResult r;
  const std::vector<OracleOp> ops = oracle_ops(d);
  // Map oracle ops to program ops by (kind, source) (compute by step).
  std::map<std::pair<int, int>, uint32_t> by_key;
  for (uint32_t i = 0; i < p.ops.size(); ++i) {
    const FenceOp& o = p.ops[i];
    by_key[{int(o.kind), o.kind == FenceOpKind::kCompute ? o.step : o.source}] = i;
  }
  std::vector<uint32_t> map(ops.size());
  for (size_t i = 0; i < ops.size(); ++i) {
    auto it = by_key.find({int(ops[i].kind), ops[i].kind == FenceOpKind::kCompute ? ops[i].step : ops[i].source});
    if (it == by_key.end()) {
      r.mapped = false;
      r.first = std::string("oracle op ") + op_kind_name(ops[i].kind) + " " + std::to_string(ops[i].source) +
                " has no program op";
      return r;
    }
    map[i] = it->second;
  }
  if (ops.size() != p.ops.size()) {
    r.mapped = false;
    r.first = "oracle has " + std::to_string(ops.size()) + " ops, program " + std::to_string(p.ops.size());
    return r;
  }
  for (size_t j = 0; j < ops.size(); ++j) {
    for (size_t i = 0; i < j; ++i) {
      bool conflict = false;
      for (const FenceAccess& a : ops[i].acc) {
        for (const FenceAccess& b : ops[j].acc) {
          if (a.space == b.space && (a.write || b.write) && a.lo < b.hi && b.lo < a.hi) {
            conflict = true;
            break;
          }
        }
        if (conflict) break;
      }
      if (!conflict) continue;
      ++r.pairs;
      if (!reach.before(map[i], map[j])) {
        if (!r.missing)
          r.first = describe_op(p, map[i]) + " -> " + describe_op(p, map[j]) + " is a hazard the program leaves unordered";
        ++r.missing;
      }
    }
  }
  return r;
}

// ---- The device model ---------------------------------------------------------------------------------------------

constexpr int64_t kPoison = -7;

struct SimStats {
  long stale_reads = 0;     // a read saw a value other than the plan's (an overwrite under it, or a stale value)
  long final_mismatch = 0;  // final contents other than the plan's (a lost or reordered write)
  long unrecorded_waits = 0;
  long lane_overlap = 0;    // two ops of one host lane at once, or more pool ops than slots
  long background_beside_critical = 0;  // a non-critical background chunk enqueued while a critical pull was in flight
  long background_beside_custom = 0;    // ... while a critical copy outside the program (run_now) was on its stream
  long offer_copies = 0;    // copies enqueued for an external offer (must be 0)
  std::string first;
};

class SimDevice final : public TransferBackend {
 public:
  SimDevice(const FenceProgram& p, Rng& rng, int jitter, int pool_slots) : p_(p), rng_(rng), jitter_(jitter),
                                                                           pool_slots_(pool_slots) {
    replay();
    for (FenceStream s : {FenceStream::kH2DCritical, FenceStream::kH2DBackground, FenceStream::kD2H,
                          FenceStream::kCompute})
      streams_[size_t(s)].gpu = true;
  }
  void attach(const TransferEngine* engine) { engine_ = engine; }
  SimStats stats;
  double now = 0;

  // Device and host contents per the plan's order, the reads' expected values.
  void replay() {
    size_t max_dev = 0;
    for (const FenceAccess& a : p_.accesses)
      if (a.space == AccessSpace::kDevice) max_dev = std::max(max_dev, a.hi);
    init_dev_.resize(max_dev);
    for (size_t u = 0; u < max_dev; ++u) init_dev_[u] = -1000 - int64_t(u);
    dev_ = init_dev_;
    std::vector<int64_t> dev = init_dev_;
    std::unordered_map<size_t, int64_t> host;
    expected_.assign(p_.ops.size(), {});
    for (uint32_t i = 0; i < p_.ops.size(); ++i) {
      const FenceAccessSpan acc = p_.accesses_of(i);
      auto& exp = expected_[i];
      exp.resize(acc.size());
      for (size_t k = 0; k < acc.size(); ++k) {
        const FenceAccess& a = acc[k];
        if (a.write) continue;
        for (size_t u = a.lo; u < a.hi; ++u)
          exp[k].push_back(a.space == AccessSpace::kDevice ? dev[u] : (host.count(u) ? host[u] : -1));
      }
      for (const FenceAccess& a : acc) {
        if (!a.write) continue;
        for (size_t u = a.lo; u < a.hi; ++u) (a.space == AccessSpace::kDevice ? dev[u] : host[u]) = int64_t(i);
      }
    }
    final_dev_ = dev;
    final_host_ = host;
  }

  // TransferBackend.
  void stream_wait(FenceStream waiter, FenceRef token) override {
    const int st = token_state(token);
    if (st == 0) {
      ++stats.unrecorded_waits;
      note("a wait on a token never recorded");
      return;  // CUDA: a wait on an event never recorded does nothing
    }
    if (st == 2) return;
    streams_[size_t(waiter)].q.push_back({Item::kWait, token, 0, 0, 0, 0});
    advance();
  }
  void enqueue_copy(const FenceOp& op, size_t lo, size_t bytes, FenceRef token) override {
    const uint32_t idx = index_of(op);
    if (op.kind == FenceOpKind::kOffer) ++stats.offer_copies;
    if (op.stream == FenceStream::kH2DBackground && !op.critical && engine_ &&
        engine_->arbiter().in_flight(FenceStream::kH2DCritical) > 0)
      ++stats.background_beside_critical;
    if (op.stream == FenceStream::kH2DBackground && !op.critical)
      for (const Item& it : streams_[size_t(FenceStream::kH2DCritical)].q)
        if (it.kind == Item::kCustom) {
          ++stats.background_beside_custom;
          note("a background chunk enqueued while a run_now copy was on the critical stream");
          break;
        }
    Stream& s = streams_[size_t(op.stream)];
    s.q.push_back({Item::kWork, {}, idx, lo, bytes, duration(1.0 + 0.5 * double(bytes))});
    s.q.push_back({Item::kRecord, token, 0, 0, 0, 0});
    tokens_[key(token)] = 1;
    advance();
  }
  void start_host(const FenceOp& op, bool host_phase, FenceRef token) override {
    const uint32_t idx = index_of(op);
    tokens_[key(token)] = 1;
    const bool pool = host_phase || op.stream != FenceStream::kDisk;
    int& lane = host_running_[host_phase ? size_t(FenceStream::kExternal) : size_t(op.stream)];
    if (++lane > 1) ++stats.lane_overlap;
    if (pool && ++pool_running_ > pool_slots_) ++stats.lane_overlap;
    begin_access(idx, 0, op.bytes, host_phase ? kPhase : kWhole);
    schedule(duration(2.0 + 0.3 * double(op.bytes)), [this, idx, host_phase, token, pool, &lane] {
      end_access(idx, 0, p_.ops[idx].bytes, host_phase ? kPhase : kWhole);
      --lane;
      if (pool) --pool_running_;
      tokens_[key(token)] = 2;
    });
  }
  void record_compute(FenceRef token) override {
    streams_[size_t(FenceStream::kCompute)].q.push_back({Item::kRecord, token, 0, 0, 0, 0});
    tokens_[key(token)] = 1;
    advance();
  }
  void enqueue_custom(FenceStream stream, const CustomCopy& work, FenceRef token) override {
    work(nullptr);
    Stream& s = streams_[size_t(stream)];
    custom_spans.push_back({-1, -1});
    s.q.push_back({Item::kCustom, token, 0, custom_spans.size() - 1, 0, duration(2.0)});
    s.q.push_back({Item::kRecord, token, 0, 0, 0, 0});
    tokens_[key(token)] = 1;
    advance();
  }
  bool done(FenceRef token) override { return token_state(token) == 2; }
  void wait_progress(FenceRef) override {
    if (events_.empty()) throw std::runtime_error("sim: the engine waits with nothing in flight on the device");
    if (++waits_ > 5'000'000) throw std::runtime_error("sim: too many waits");
    step_event();
  }
  void sync_stream(FenceStream stream) override {
    const Stream& st = streams_[size_t(stream)];
    while (st.busy || !st.q.empty()) {
      if (events_.empty()) throw std::runtime_error("sim: a stream synchronized with work that can never run");
      step_event();
    }
  }

  // The caller's kernels for a step (between wait_critical_for_compute and on_step_end).
  void launch_compute(int step) {
    const uint32_t idx = p_.compute_op[size_t(step)];
    streams_[size_t(FenceStream::kCompute)].q.push_back({Item::kWork, {}, idx, 0, 0, duration(3.0)});
    advance();
  }
  // The host busy elsewhere for `dt`: the device runs on.
  void idle(double dt) {
    const double until = now + dt;
    while (!events_.empty() && events_.top().t <= until) step_event();
    now = std::max(now, until);
  }
  // An external offer's copy landed (its owner's work): its bytes hold its value.
  void land_offer(int offer) {
    const auto& ext = p_.stream_ops[size_t(FenceStream::kExternal)];
    if (size_t(offer) >= ext.size() || ext[size_t(offer)] == ~uint32_t(0)) return;
    const uint32_t idx = ext[size_t(offer)];
    for (const FenceAccess& a : p_.accesses_of(idx))
      if (a.write && a.space == AccessSpace::kDevice)
        for (size_t u = a.lo; u < a.hi; ++u) dev_[u] = int64_t(idx);
  }
  // After the pass: nothing queued, contents as the plan's.
  void check_final() {
    for (const Stream& s : streams_)
      if (!s.q.empty() || s.busy) note("a stream still has work after finish_pass"), ++stats.final_mismatch;
    for (size_t u = 0; u < final_dev_.size(); ++u)
      if (dev_[u] != final_dev_[u]) ++stats.final_mismatch, note("final device byte " + std::to_string(u));
    for (const auto& [k, v] : final_host_) {
      if (k >= kHostStagedBase) continue;  // private buffers
      auto it = host_.find(k);
      if (it == host_.end() || it->second != v) ++stats.final_mismatch, note("final host copy " + std::to_string(k));
    }
  }
  std::vector<std::pair<double, double>> custom_spans;  // [start, end] per custom item, in enqueue order
  double op_end(uint32_t op) const {
    auto it = op_end_.find(op);
    return it == op_end_.end() ? -1 : it->second;
  }

 private:
  struct Item {
    enum Kind : uint8_t { kWait, kWork, kRecord, kCustom } kind;
    FenceRef token;
    uint32_t op;
    size_t lo, bytes;
    double dur;
  };
  struct Stream {
    std::deque<Item> q;
    bool busy = false;
    bool gpu = false;
    double ready_at = -1;
  };
  struct Event {
    double t;
    uint64_t seq;
    std::function<void()> fn;
    bool operator<(const Event& o) const { return t != o.t ? t > o.t : seq > o.seq; }
  };
  enum Part { kWhole, kChunk, kPhase };

  static uint64_t key(FenceRef t) { return uint64_t(t.stream) << 32 | t.seq; }
  int token_state(FenceRef t) const {
    auto it = tokens_.find(key(t));
    return it == tokens_.end() ? 0 : it->second;
  }
  // The engine passes ops of its own copy of the program: ops sit in semantic order, so an op's index is its sem.
  uint32_t index_of(const FenceOp& op) const { return op.sem; }
  void note(const std::string& what) {
    if (stats.first.empty()) stats.first = what;
  }
  double duration(double base) {
    if (!jitter_) return base;
    double f = 1.0 + double(rng_() % 900) / 100.0;  // 1x..10x
    if (chance(rng_, 5)) f *= 10.0;                   // a stall
    return base * f;
  }
  void schedule(double dt, std::function<void()> fn) { events_.push({now + dt, event_seq_++, std::move(fn)}); }
  void step_event() {
    Event e = events_.top();
    events_.pop();
    now = std::max(now, e.t);
    e.fn();
    advance();
  }

  int64_t& cell(AccessSpace sp, size_t u) {
    if (sp == AccessSpace::kDevice) return dev_[u];
    auto it = host_.find(u);
    if (it == host_.end()) it = host_.emplace(u, -1).first;
    return it->second;
  }
  // Which accesses a part of an op touches: a chunk writes its device bytes and reads the host copy (a pinned source);
  // a host phase reads the host copy; a whole op everything.  Plus the physical ring slot of a stage or a pull.
  template <class Visit>
  void for_part(uint32_t idx, size_t lo, size_t bytes, Part part, Visit visit) {
    const FenceOp& o = p_.ops[idx];
    const FenceAccessSpan acc = p_.accesses_of(idx);
    for (size_t k = 0; k < acc.size(); ++k) {
      const FenceAccess& a = acc[k];
      size_t from = a.lo, to = a.hi;
      if (part == kPhase && (a.write || a.space != AccessSpace::kHost)) continue;
      if (part == kChunk) {
        if (a.space == AccessSpace::kDevice) {
          from = a.lo + lo;
          to = std::min(a.hi, from + bytes);
        } else if (o.host_phase) {
          continue;  // read by the host phase, the chunks copy the bounce
        }
      }
      visit(a, k, from, to);
    }
  }
  bool ring_op(const FenceOp& o) const {
    return o.ring_slot >= 0 && (o.kind == FenceOpKind::kStage || o.kind == FenceOpKind::kPull);
  }
  void check_reads(uint32_t idx, size_t lo, size_t bytes, Part part, bool at_end) {
    const FenceOp& o = p_.ops[idx];
    for_part(idx, lo, bytes, part, [&](const FenceAccess& a, size_t k, size_t from, size_t to) {
      if (a.write) return;
      for (size_t u = from; u < to; ++u) {
        if (at_end && writes_unit(idx, a.space, u)) continue;
        const int64_t want = expected_[idx][k][u - a.lo];
        if (cell(a.space, u) != want) {
          ++stats.stale_reads;
          note(describe_op(p_, idx) + (at_end ? " end" : " start") + " read byte " + std::to_string(u) + " saw " +
               std::to_string(cell(a.space, u)) + ", the plan gives " + std::to_string(want));
        }
      }
    });
    if (ring_op(o) && o.kind == FenceOpKind::kPull && part == kWhole) {
      const int64_t want = int64_t(p_.ops[idx].sem) - 1;  // its own stage, right before it
      int64_t& c = ring_[size_t(o.ring_slot)];
      if (c != want) {
        ++stats.stale_reads;
        note(describe_op(p_, idx) + " read staging ring slot " + std::to_string(o.ring_slot) + " holding " +
             std::to_string(c));
      }
    }
  }
  bool writes_unit(uint32_t idx, AccessSpace sp, size_t u) const {
    for (const FenceAccess& a : p_.accesses_of(idx))
      if (a.write && a.space == sp && a.lo <= u && u < a.hi) return true;
    return false;
  }
  void begin_access(uint32_t idx, size_t lo, size_t bytes, Part part) {
    check_reads(idx, lo, bytes, part, false);
    for_part(idx, lo, bytes, part, [&](const FenceAccess& a, size_t, size_t from, size_t to) {
      if (!a.write) return;
      for (size_t u = from; u < to; ++u) cell(a.space, u) = kPoison;
    });
    const FenceOp& o = p_.ops[idx];
    if (ring_op(o) && o.kind == FenceOpKind::kStage) ring_[size_t(o.ring_slot)] = kPoison;
  }
  void end_access(uint32_t idx, size_t lo, size_t bytes, Part part) {
    check_reads(idx, lo, bytes, part, true);
    for_part(idx, lo, bytes, part, [&](const FenceAccess& a, size_t, size_t from, size_t to) {
      if (!a.write) return;
      for (size_t u = from; u < to; ++u) cell(a.space, u) = int64_t(idx);
    });
    const FenceOp& o = p_.ops[idx];
    if (ring_op(o) && o.kind == FenceOpKind::kStage) ring_[size_t(o.ring_slot)] = int64_t(idx);
  }

  bool is_h2d(size_t s) const {
    return s == size_t(FenceStream::kH2DCritical) || s == size_t(FenceStream::kH2DBackground);
  }
  // Run every stream as far as it goes: waits pass once their token completes, records complete their token, work
  // starts when its stream is free (host-to-device work also needs the one copy engine: the longest-ready goes first).
  void advance() {
    bool changed = true;
    while (changed) {
      changed = false;
      for (size_t s = 0; s < streams_.size(); ++s) {
        Stream& st = streams_[s];
        while (!st.busy && !st.q.empty()) {
          Item& it = st.q.front();
          if (it.kind == Item::kWait) {
            if (token_state(it.token) != 2) break;
            st.q.pop_front();
            changed = true;
          } else if (it.kind == Item::kRecord) {
            tokens_[key(it.token)] = 2;
            st.q.pop_front();
            changed = true;
          } else {
            if (st.ready_at < 0) st.ready_at = now;
            break;
          }
        }
      }
      for (size_t s = 0; s < streams_.size(); ++s) {
        Stream& st = streams_[s];
        if (st.busy || st.q.empty() || st.q.front().kind == Item::kWait || st.q.front().kind == Item::kRecord) continue;
        if (is_h2d(s)) {
          if (h2d_busy_) continue;
          const size_t other = s == size_t(FenceStream::kH2DCritical) ? size_t(FenceStream::kH2DBackground)
                                                                      : size_t(FenceStream::kH2DCritical);
          const Stream& ot = streams_[other];
          const bool other_ready = !ot.busy && !ot.q.empty() && ot.q.front().kind != Item::kWait &&
                                   ot.q.front().kind != Item::kRecord && ot.ready_at >= 0;
          if (other_ready && ot.ready_at < st.ready_at) continue;
          h2d_busy_ = true;
        }
        start_item(s);
        changed = true;
      }
    }
  }
  void start_item(size_t s) {
    Stream& st = streams_[s];
    Item it = st.q.front();
    st.busy = true;
    st.ready_at = -1;
    const bool chunk = it.kind == Item::kWork && p_.ops[it.op].kind == FenceOpKind::kTailRestore;
    if (it.kind == Item::kWork) begin_access(it.op, it.lo, it.bytes, chunk ? kChunk : kWhole);
    if (it.kind == Item::kCustom) custom_spans[it.lo].first = now;
    schedule(it.dur, [this, s, it, chunk] {
      if (it.kind == Item::kWork) {
        end_access(it.op, it.lo, it.bytes, chunk ? kChunk : kWhole);
        op_end_[it.op] = now;
      }
      if (it.kind == Item::kCustom) custom_spans[it.lo].second = now;
      Stream& st2 = streams_[s];
      st2.q.pop_front();
      st2.busy = false;
      if (is_h2d(s)) h2d_busy_ = false;
    });
  }

  const FenceProgram& p_;
  Rng& rng_;
  int jitter_;
  int pool_slots_;
  const TransferEngine* engine_ = nullptr;
  std::array<Stream, kFenceStreamCount> streams_;
  std::unordered_map<uint64_t, int> tokens_;  // 1: recorded (enqueued), 2: complete
  std::priority_queue<Event> events_;
  uint64_t event_seq_ = 0;
  long waits_ = 0;
  bool h2d_busy_ = false;
  std::array<int, kFenceStreamCount> host_running_{};
  int pool_running_ = 0;
  std::vector<int64_t> init_dev_, dev_, final_dev_;
  std::unordered_map<size_t, int64_t> host_, final_host_;
  std::unordered_map<size_t, int64_t> ring_;
  std::unordered_map<uint32_t, double> op_end_;
  std::vector<std::vector<std::vector<int64_t>>> expected_;  // [op][access][unit]
};

struct RunResult {
  bool deadlock = false;
  std::string error;
  SimStats sim;
  ArbiterStats arbiter;
};

RunResult run_pass(const GenPass& g, const FenceProgram& program, Rng& rng, int jitter, ArbiterConfig config) {
  RunResult r;
  SimDevice sim(program, rng, jitter, config.cpu_pool_slots);
  TransferEngine engine(sim, config);
  sim.attach(&engine);
  if (!engine.load_program(program)) {
    r.deadlock = true;
    r.error = engine.error();
    return r;
  }
  try {
    for (int s = 0; s < program.num_steps; ++s) {
      for (size_t o = 0; o < g.offer_ready.size(); ++o) {
        if (g.offer_ready[o] != s) continue;
        sim.land_offer(int(o));
        engine.register_external_offer(int(o));
      }
      engine.on_step_begin(s);
      if (jitter && chance(rng, 30)) sim.idle(double(pick(rng, 1, 20)));
      engine.wait_critical_for_compute(s);
      sim.launch_compute(s);
      if (jitter && chance(rng, 30)) sim.idle(double(pick(rng, 1, 20)));
      engine.on_step_end(s);
    }
    engine.finish_pass();
  } catch (const std::exception& e) {
    r.deadlock = true;
    r.error = e.what();
  }
  if (!r.deadlock) sim.check_final();
  r.sim = sim.stats;
  r.arbiter = engine.arbiter().stats();
  return r;
}

// ---- 1. Random passes: oracle + simulator --------------------------------------------------------------------------

void random_passes(int scale) {
  Rng rng(0xF1A5C0DEu);
  const int cases = 10000 * scale;
  long compiled = 0, verified = 0, pairs = 0, missing = 0, unmapped = 0, sims = 0, deadlocks = 0, stale = 0,
       final_bad = 0, unrecorded = 0, overlap = 0, beside = 0, offer_copies = 0, max_bg = 0, waits = 0, ops = 0;
  long critical_evicts = 0, background_critical = 0;
  std::string first, first_deadlock, first_stale;
  auto note = [&](const std::string& shape, const std::string& what) {
    if (first.empty()) first = shape + ": " + what;
  };
  for (int c = 0; c < cases; ++c) {
    const bool large = c % 100 == 99;
    const GenPass g = random_pass(rng, large);
    const FenceCompileResult compiledr = compile_fence_program(g.d);
    if (!compiledr.ok) {
      note(g.shape, compiledr.error);
      continue;
    }
    ++compiled;
    const FenceProgram& p = compiledr.program;
    const FenceVerifyResult v = verify_fence_program(p);
    if (!v.ok) {
      note(g.shape, v.error);
      continue;
    }
    ++verified;
    ops += long(p.ops.size());
    waits += long(p.wait_count());
    for (const FenceOp& o : p.ops) {
      if (o.kind == FenceOpKind::kEvict && o.critical) ++critical_evicts;
      if (o.stream == FenceStream::kH2DBackground && o.critical) ++background_critical;
    }
    const FenceReachability reach(p);
    const OracleResult orc = oracle_check(g.d, p, reach);
    if (!orc.mapped) {
      ++unmapped;
      note(g.shape, orc.first);
    }
    pairs += orc.pairs;
    missing += orc.missing;
    if (orc.missing) note(g.shape, orc.first);

    // Simulate: every case once with jitter; one in four again without (the arbiter's own order) and with chunks.
    for (int run = 0; run < (c % 4 == 0 ? 2 : 1); ++run) {
      ArbiterConfig cfg;
      cfg.background_chunk_bytes = size_t(pick(rng, 0, 3));
      cfg.cpu_pool_slots = chance(rng, 80) ? 1 : 2;
      const RunResult rr = run_pass(g, p, rng, run == 0 ? 1 : 0, cfg);
      ++sims;
      if (rr.deadlock) {
        ++deadlocks;
        if (first_deadlock.empty()) first_deadlock = g.shape + ": " + rr.error;
      }
      if (rr.sim.stale_reads && first_stale.empty()) first_stale = g.shape + ": " + rr.sim.first;
      stale += rr.sim.stale_reads;
      final_bad += rr.sim.final_mismatch;
      unrecorded += rr.sim.unrecorded_waits;
      overlap += rr.sim.lane_overlap;
      beside += rr.sim.background_beside_critical;
      offer_copies += rr.sim.offer_copies;
      max_bg = std::max<long>(max_bg, rr.arbiter.max_background_in_flight);
      if (!rr.sim.first.empty() && (rr.sim.stale_reads || rr.sim.final_mismatch || rr.sim.unrecorded_waits))
        note(g.shape, "sim: " + rr.sim.first);
    }
  }
  std::printf(
      "random passes: %d generated, %ld compiled, %ld verified acyclic with consistent windows, %ld ops, %ld waits\n"
      "  oracle: %ld conflicting op pairs checked, %ld missing fences, %ld unmapped\n"
      "  simulator: %ld runs, %ld deadlocks, %ld stale reads, %ld final mismatches, %ld unrecorded waits, %ld lane "
      "overlaps, %ld background chunks beside critical, %ld offer copies, max background chunks in flight %ld\n"
      "  inheritance: %ld critical evictions, %ld critical background restores\n",
      cases, compiled, verified, ops, waits, pairs, missing, unmapped, sims, deadlocks, stale, final_bad, unrecorded,
      overlap, beside, offer_copies, max_bg, critical_evicts, background_critical);
  if (!first.empty()) std::printf("  first problem: %s\n", first.c_str());
  if (!first_deadlock.empty()) std::printf("  first deadlock: %s\n", first_deadlock.c_str());
  if (!first_stale.empty()) std::printf("  first stale read: %s\n", first_stale.c_str());
  check(compiled == cases, "every random pass compiles");
  check(verified == cases, "every compiled program is acyclic with consistent issue windows");
  check(cases >= 10000, "at least 10,000 random passes");
  check(pairs > 0 && missing == 0 && unmapped == 0, "the brute-force oracle finds every hazard ordered");
  check(deadlocks == 0, "no simulated pass deadlocks");
  check(stale == 0 && final_bad == 0, "no stale read, overwrite or lost write in the simulator");
  check(unrecorded == 0, "no wait on an event never recorded");
  check(overlap == 0, "host lanes run one op at a time, the CPU pool within its slots");
  check(beside == 0, "no background chunk beside a critical pull (unless inherited critical)");
  check(offer_copies == 0, "external offers are never copied again");
  check(max_bg <= 2, "at most two background chunks in flight");
  check(critical_evicts > 0 && background_critical > 0, "the random passes exercise priority inheritance");
}

// ---- 1b. The checks are not vacuous: drop one wait, and the oracle and the simulator see the hazard it ordered --

void mutations() {
  Rng rng(0xBADFE11CEu);
  long dropped = 0, oracle_caught = 0, sim_runs = 0, sim_caught = 0;
  for (int c = 0; c < 1500; ++c) {
    const GenPass g = random_pass(rng, false);
    const FenceCompileResult cr = compile_fence_program(g.d);
    if (!cr.ok) continue;
    FenceProgram p = cr.program;
    std::vector<uint32_t> with_waits;
    for (uint32_t i = 0; i < p.ops.size(); ++i)
      if (!p.ops[i].waits.empty()) with_waits.push_back(i);
    if (with_waits.empty()) continue;
    const uint32_t victim = with_waits[rng() % with_waits.size()];
    auto& w = p.ops[victim].waits;
    w.erase(w.begin() + std::ptrdiff_t(rng() % w.size()));
    ++dropped;
    const FenceReachability reach(p);
    const OracleResult orc = oracle_check(g.d, p, reach);
    if (!orc.missing) continue;  // the wait was implied by others
    ++oracle_caught;
    // Run the weakened program a few times: some interleaving should expose it.
    for (int run = 0; run < 3; ++run) {
      ArbiterConfig cfg;
      cfg.background_chunk_bytes = size_t(pick(rng, 0, 2));
      const RunResult rr = run_pass(g, p, rng, 1, cfg);
      ++sim_runs;
      if (rr.sim.stale_reads || rr.sim.final_mismatch) {
        ++sim_caught;
        break;
      }
    }
  }
  std::printf("mutations: %ld waits dropped, %ld caught by the oracle (the rest implied by other edges), %ld of those "
              "caught by the simulator (%ld runs)\n",
              dropped, oracle_caught, sim_caught, sim_runs);
  check(dropped > 1000 && oracle_caught > dropped / 10, "the oracle catches dropped waits");
  check(sim_caught > oracle_caught / 4, "the simulator exposes many dropped waits as stale reads or overwrites");
}

// ---- 2. Cycles ------------------------------------------------------------------------------------------------------

FenceProgram compile_or_die(const PassDescription& d) {
  FenceCompileResult r = compile_fence_program(d);
  if (!r.ok) throw std::runtime_error("compile: " + r.error);
  return std::move(r.program);
}

uint32_t find_op(const FenceProgram& p, FenceOpKind kind, int source) {
  for (uint32_t i = 0; i < p.ops.size(); ++i)
    if (p.ops[i].kind == kind && p.ops[i].source == source) return i;
  throw std::runtime_error("no such op");
}

void cycles() {
  // A staging ring of one slot: the second stage must wait for the first pull; make the first pull wait for the
  // second stage's pull and the ring deadlocks.
  {
    PassDescription d;
    d.num_steps = 2;
    d.ring_slots = 1;
    d.pieces.push_back({0, 0, 4, PassPieceKind::kPull, -1, PullSource::kPageable});
    d.pieces.push_back({1, 4, 4, PassPieceKind::kPull, -1, PullSource::kPageable});
    FenceProgram p = compile_or_die(d);
    const uint32_t stage1 = find_op(p, FenceOpKind::kStage, 1);
    check(p.ops[stage1].ring_wait.valid(), "a ring of one slot makes the second stage wait for the first pull");
    check(verify_acyclic(p).ok, "the ring program as compiled is acyclic");
    FenceProgram bad = p;
    const uint32_t pull0 = find_op(bad, FenceOpKind::kPull, 0);
    // The first pull waits for the second stage (which waits, by the ring, for the first pull).
    bad.ops[pull0].waits.push_back({FenceStream::kCpuStage, bad.ops[stage1].seq});
    const FenceVerifyResult v = verify_acyclic(bad);
    check(!v.ok && v.error.find("cycle") != std::string::npos && v.error.find("staging ring") != std::string::npos,
          "a staging-ring capacity deadlock is rejected, the ring edge named");
    check(!v.cycle.empty(), "the cycle's ops are listed");
  }
  // Cross-lane waits: a write-back waits for a later pull, which (through compute) waits for the write-back.
  {
    PassDescription d;
    d.num_steps = 3;
    d.pieces.push_back({0, 0, 4, PassPieceKind::kWriteBack});
    d.pieces.push_back({2, 0, 4, PassPieceKind::kPull});
    FenceProgram p = compile_or_die(d);
    const uint32_t wb = find_op(p, FenceOpKind::kWriteBack, 0);
    const uint32_t pull = find_op(p, FenceOpKind::kPull, 1);
    FenceProgram bad = p;
    bad.ops[wb].waits.push_back({FenceStream::kH2DCritical, bad.ops[pull].seq});
    const FenceVerifyResult v = verify_acyclic(bad);
    check(!v.ok && v.error.find("wait") != std::string::npos, "a cross-lane wait cycle is rejected");
    // A wait on its own lane's later op.
    FenceProgram self = p;
    self.ops[p.compute_op[0]].waits.push_back({FenceStream::kCompute, 3});
    check(!verify_acyclic(self).ok, "a compute step waiting for a later step of its own stream is rejected");
    // A wait on no op.
    FenceProgram dangling = p;
    dangling.ops[wb].waits.push_back({FenceStream::kD2H, 99});
    const FenceVerifyResult vd = verify_acyclic(dangling);
    check(!vd.ok && vd.error.find("no op") != std::string::npos, "a wait on no op is rejected");
  }
  // An issue window broken: a pull issued two steps ahead made to wait for the previous step's compute.
  {
    PassDescription d;
    d.num_steps = 4;
    d.pull_ahead = 2;
    d.pieces.push_back({3, 0, 4, PassPieceKind::kPull});
    FenceProgram p = compile_or_die(d);
    check(verify_issue_windows(p).ok, "the compiled windows are consistent");
    const uint32_t pull = find_op(p, FenceOpKind::kPull, 0);
    p.ops[pull].waits.push_back({FenceStream::kCompute, 3});  // compute(2): recorded at window 5 > the pull's 2
    const FenceVerifyResult v = verify_issue_windows(p);
    check(verify_acyclic(p).ok && !v.ok, "a wait for an op of a later window is rejected (acyclic as it is)");
  }
  // Random back edges into valid programs: every one closes a cycle and is rejected.
  Rng rng(0xC1C1Eu);
  long injected = 0, rejected = 0, ring_injected = 0, ring_rejected = 0, named = 0;
  for (int c = 0; c < 2000; ++c) {
    const GenPass g = random_pass(rng, false);
    const FenceCompileResult cr = compile_fence_program(g.d);
    if (!cr.ok) continue;
    const FenceProgram& p = cr.program;
    const FenceReachability reach(p);
    const uint32_t n = uint32_t(p.ops.size());
    for (int t = 0; t < 4; ++t) {
      const uint32_t b = uint32_t(rng() % n);
      std::vector<uint32_t> later;
      for (uint32_t a = 0; a < n; ++a)
        if (reach.before(b, a) && p.ops[a].stream != FenceStream::kExternal) later.push_back(a);
      if (later.empty()) continue;
      const uint32_t a = later[rng() % later.size()];
      FenceProgram bad = p;
      // b waits for a, which already happens after b: a cycle (a ring wait when b is a stage with one).
      const bool ring = bad.ops[b].ring_wait.valid() && chance(rng, 50);
      if (ring) {
        bad.ops[b].ring_wait = bad.ref(a);
        ++ring_injected;
      } else {
        bad.ops[b].waits.push_back(bad.ref(a));
        ++injected;
      }
      const FenceVerifyResult v = verify_acyclic(bad);
      if (!v.ok) (ring ? ring_rejected : rejected)++;
      if (!v.ok && v.error.find("cycle (deadlock)") != std::string::npos && !v.cycle.empty()) ++named;
    }
  }
  std::printf("cycle injection: %ld wait back edges (%ld rejected), %ld ring back edges (%ld rejected), %ld named\n",
              injected, rejected, ring_injected, ring_rejected, named);
  check(injected > 1000 && rejected == injected, "every injected cross-lane wait cycle is rejected");
  check(ring_injected > 0 && ring_rejected == ring_injected, "every injected staging-ring cycle is rejected");
  check(named == injected + ring_injected, "every rejection names the cycle");
}

// ---- 3. The arbiter ------------------------------------------------------------------------------------------------

void arbiter_priorities() {
  // Critical before background; background chunks paced, two at most, never beside a critical pull.
  {
    PassDescription d;
    d.num_steps = 3;
    d.pieces.push_back({1, 0, 4, PassPieceKind::kPull});
    d.pieces.push_back({2, 4, 4, PassPieceKind::kPull});
    d.tails.push_back({0, 0, 100, 8, false});  // object 0, released at step 0, 8 bytes at 100
    const FenceProgram p = compile_or_die(d);
    ArbiterConfig cfg;
    cfg.background_chunk_bytes = 2;
    TransferArbiter arb(&p, cfg);
    const uint32_t pull1 = find_op(p, FenceOpKind::kPull, 0), pull2 = find_op(p, FenceOpKind::kPull, 1);
    const uint32_t tail = find_op(p, FenceOpKind::kTailRestore, 0);
    check(!p.ops[tail].critical, "a tail restore nothing critical waits for stays background");
    arb.open_window(1);  // pull for step 1 (window 0) and the restore (window 1) both open
    ArbiterAction a = arb.next();
    check(a.kind == ArbiterActionKind::kIssue && a.op == pull1, "the critical pull goes first");
    check(!arb.next(), "no background chunk while a critical pull is in flight");
    arb.complete(pull1);
    ArbiterAction c1 = arb.next(), c2 = arb.next();
    check(c1.kind == ArbiterActionKind::kIssueChunk && c1.chunk_bytes == 2 && c1.first_chunk && c2.chunk_lo == 2,
          "background goes in chunks of the configured size");
    check(!arb.next() && arb.background_in_flight() == 2, "at most two background chunks in flight");
    arb.open_window(2);
    a = arb.next();
    check(a.kind == ArbiterActionKind::kIssue && a.op == pull2, "a critical pull is issued beside background chunks");
    arb.chunk_complete(tail, false);
    check(!arb.next(), "a freed chunk slot stays empty while the critical pull is in flight");
    arb.complete(pull2);
    const ArbiterAction c3 = arb.next();
    check(c3.chunk_lo == 4 && !arb.next(), "the restore resumes after the pull, two chunks in flight again");
    arb.chunk_complete(tail, false);
    const ArbiterAction c4 = arb.next();
    check(c4.chunk_lo == 6 && c4.last_chunk && arb.issued(tail), "the restore is issued with its last chunk");
    check(arb.stats().background_beside_critical == 0, "no non-critical chunk beside a critical pull");
  }
  // The pacing chunk: what the link moves in the 2 ms budget, whole granules.
  {
    const size_t granule = size_t(2) << 20;
    const size_t gen5 = background_chunk_bytes(55e6, granule);
    check(gen5 == restore_chunk_bytes(55e6, kRestoreLatencyBudgetMs, restore_chunking(granule)) &&
              gen5 % granule == 0 && gen5 <= size_t(110e6) && gen5 + granule > size_t(110e6),
          "a background chunk is the 2 ms link volume in whole granules");
    check(background_chunk_bytes(0, granule) == 8 * granule, "an unmeasured link takes the fallback chunk");
  }
  // CPU pool: stage > drain > a restore's host phase.
  {
    PassDescription d;
    d.num_steps = 4;
    d.pieces.push_back({3, 0, 2, PassPieceKind::kPull, -1, PullSource::kPageable});  // stage A
    d.pieces.push_back({3, 2, 2, PassPieceKind::kPull, -1, PullSource::kPageable});  // stage B
    d.pieces.push_back({1, 20, 2, PassPieceKind::kPull});                            // clobbers object 1
    d.clobbers.push_back({1, 1, 20, 2, true, true});                                 // pageable eviction: drain
    d.tails.push_back({2, 0, 40, 2, true});                                          // pageable restore: host phase
    const FenceProgram p = compile_or_die(d);
    TransferArbiter arb(&p, ArbiterConfig{});
    arb.open_window(100);
    std::vector<FenceOpKind> grants;
    std::vector<uint32_t> held;
    auto drain_gpu = [&] {
      // Issue and complete everything that is not CPU pool work; record pool grants (held until released).
      for (;;) {
        const ArbiterAction a = arb.next();
        if (!a) return;
        const FenceOp& o = p.ops[a.op];
        if (a.kind == ArbiterActionKind::kStartHostPhase) {
          grants.push_back(FenceOpKind::kTailRestore);
          held.push_back(a.op | 0x80000000u);
        } else if (a.kind == ArbiterActionKind::kStartHost && o.stream != FenceStream::kDisk) {
          grants.push_back(o.kind);
          held.push_back(a.op);
        } else if (a.kind == ArbiterActionKind::kIssueChunk) {
          arb.chunk_complete(a.op, a.last_chunk);
        } else {
          arb.complete(a.op);
        }
      }
    };
    drain_gpu();
    while (!held.empty()) {
      const uint32_t h = held.front();
      held.erase(held.begin());
      if (h & 0x80000000u) arb.host_phase_complete(h & 0x7fffffffu);
      else arb.complete(h);
      drain_gpu();
    }
    for (int s = 0; s < d.num_steps; ++s) {
      arb.compute_issued(s);
      arb.compute_complete(s);
      drain_gpu();
    }
    const std::vector<FenceOpKind> want = {FenceOpKind::kStage, FenceOpKind::kStage, FenceOpKind::kDrain,
                                           FenceOpKind::kTailRestore};
    check(grants == want, "the CPU pool serves stages, then drains, then a restore's host phase");
    check(arb.all_complete(), "the pool scenario completes");
  }
  // Priority inheritance: an eviction a pull overwrites is critical and issued by the pull's window; one only a
  // background restore overwrites stays background and late.
  {
    PassDescription d;
    d.num_steps = 6;
    d.pull_ahead = 2;
    d.pieces.push_back({4, 10, 4, PassPieceKind::kPull});        // overwrites object 0's slot [10, 14) at step 4
    d.pieces.push_back({2, 30, 2, PassPieceKind::kWriteBack});   // a write-back at step 2 (window 5)
    d.clobbers.push_back({0, 4, 10, 4, true, false});            // evict object 0 before step 4
    d.clobbers.push_back({1, 5, 20, 4, true, false});            // evict object 1 before step 5 ...
    d.tails.push_back({2, 5, 20, 4, false});                     // ... whose slot only object 2's restore takes
    const FenceProgram p = compile_or_die(d);
    const uint32_t ev0 = find_op(p, FenceOpKind::kEvict, 0), ev1 = find_op(p, FenceOpKind::kEvict, 1);
    const uint32_t pull = find_op(p, FenceOpKind::kPull, 0), wb = find_op(p, FenceOpKind::kWriteBack, 1);
    check(p.ops[wb].window == 5, "the write-back opens after its step's compute");
    check(p.ops[ev0].critical && p.ops[ev0].window <= p.ops[pull].window,
          "an eviction a pull waits for inherits critical priority and the pull's issue window");
    check(p.ops[ev0].seq < p.ops[wb].seq, "the critical eviction precedes a later-window write-back on the D2H lane");
    check(!p.ops[ev1].critical && p.ops[ev1].window == 2 * 5, "an eviction only background work needs stays late");
    bool pull_waits_evict = false;
    for (const FenceRef& w : p.ops[pull].waits) pull_waits_evict |= w.stream == FenceStream::kD2H;
    check(pull_waits_evict, "the pull waits for the eviction's event");
    // The arbiter issues the critical eviction before the pull can go, both at the pull's window.
    TransferArbiter arb(&p, ArbiterConfig{});
    arb.open_window(p.ops[pull].window);
    std::vector<uint32_t> order;
    for (ArbiterAction a = arb.next(); a; a = arb.next()) order.push_back(a.op);
    check(order.size() >= 2 && order[0] == ev0 && order[1] == pull,
          "the eviction is issued, then the pull waiting on its recorded event");
  }
  // Inheritance through a restore: a pull over a released slot waits for the restore, which turns critical.
  {
    PassDescription d;
    d.num_steps = 4;
    d.tails.push_back({0, 0, 8, 4, false});               // restore object 0 into [8, 12) after step 0
    d.pieces.push_back({2, 8, 4, PassPieceKind::kPull});  // a later pull overwrites it (looped arena)
    const FenceProgram p = compile_or_die(d);
    const uint32_t tail = find_op(p, FenceOpKind::kTailRestore, 0);
    check(p.ops[tail].critical, "a tail restore a later pull overwrites inherits critical priority");
    ArbiterConfig cfg;
    cfg.background_chunk_bytes = 1;
    TransferArbiter arb(&p, cfg);
    arb.open_window(2);
    // The pull is issued once the restore's last chunk is; with the restore critical, chunks go beside the pull.
    int chunks = 0;
    for (ArbiterAction a = arb.next(); a; a = arb.next())
      if (a.kind == ArbiterActionKind::kIssueChunk) ++chunks, arb.chunk_complete(a.op, a.last_chunk);
    check(chunks == 4 && arb.completed(tail), "the inherited-critical restore is chunked through");
  }
}

// ---- 4. TransferEngine API --------------------------------------------------------------------------------------

void engine_api() {
  Rng rng(7);
  // External offers: compute waits for registration; the offer is never copied.
  {
    PassDescription d;
    d.num_steps = 2;
    d.num_offers = 1;
    PassPiece offer{1, 50, 4, PassPieceKind::kPull, -1, PullSource::kExternalOffer, 0};
    d.pieces.push_back(offer);
    const FenceProgram p = compile_or_die(d);
    SimDevice sim(p, rng, 0, 1);
    TransferEngine engine(sim);
    sim.attach(&engine);
    check(engine.load_program(p), "an offer pass loads");
    engine.on_step_begin(0);
    engine.wait_critical_for_compute(0);
    sim.launch_compute(0);
    engine.on_step_end(0);
    engine.on_step_begin(1);
    bool stalled = false;
    try {
      engine.wait_critical_for_compute(1);
    } catch (const std::logic_error& e) {
      stalled = std::string(e.what()).find("stalled") != std::string::npos;
    }
    check(stalled, "a compute waiting for an unregistered offer with nothing in flight reports a stall");
    sim.land_offer(0);
    engine.register_external_offer(0);
    engine.wait_critical_for_compute(1);
    sim.launch_compute(1);
    engine.on_step_end(1);
    engine.finish_pass();
    sim.check_final();
    check(sim.stats.offer_copies == 0 && sim.stats.stale_reads == 0 && sim.stats.final_mismatch == 0,
          "a registered offer releases its compute without a copy");
  }
  // run_now and submit_bounced_d2d: ordered after their tokens, the bounce's H2D after its D2H.
  {
    PassDescription d;
    d.num_steps = 2;
    d.pieces.push_back({1, 0, 4, PassPieceKind::kPull});
    d.tails.push_back({0, 0, 20, 6, false});
    const FenceProgram p = compile_or_die(d);
    SimDevice sim(p, rng, 1, 1);
    TransferEngine engine(sim, ArbiterConfig{2, 2, 1});
    sim.attach(&engine);
    check(engine.load_program(p), "the custom-op pass loads");
    engine.on_step_begin(0);
    const uint32_t pull = find_op(p, FenceOpKind::kPull, 0);
    const FenceRef pull_token = engine.token_of(pull);
    check(pull_token.valid(), "the pull for step 1 was issued at step 0's begin");
    int ran = 0;
    const TransferToken now = engine.run_now({pull_token}, [&](void*) { ++ran; });
    const TransferToken moved =
        engine.submit_bounced_d2d({}, [&](void*) { ++ran; }, [&](void*) { ++ran; });
    check(ran == 3 && now.valid() && moved.valid() && now.lane == TransferLane::kH2DCritical,
          "custom copies are enqueued at once on their lanes");
    engine.wait_critical_for_compute(0);
    sim.launch_compute(0);
    engine.on_step_end(0);
    engine.on_step_begin(1);
    engine.wait_critical_for_compute(1);
    sim.launch_compute(1);
    engine.on_step_end(1);
    engine.finish_pass();
    check(engine.done(now) && engine.done(moved), "custom tokens complete");
    // Custom spans in enqueue order: run_now's H2D, the bounce's D2H, the bounce's H2D.
    check(sim.custom_spans.size() == 3 && sim.custom_spans[2].first >= sim.custom_spans[1].second,
          "a bounced move's H2D starts after its D2H ended");
    check(sim.custom_spans[0].first >= sim.op_end(pull), "run_now's copy starts after the token it waits for");
    sim.check_final();
    check(sim.stats.stale_reads == 0 && sim.stats.final_mismatch == 0 && sim.stats.unrecorded_waits == 0,
          "custom copies leave the compiled pass intact");
    check(engine.stats().custom_ops == 3, "three custom copies counted");
  }
  // A compile error is reported, not thrown.
  {
    PassDescription d;
    d.num_steps = 2;
    d.num_offers = 1;
    d.pieces.push_back({0, 0, 4, PassPieceKind::kAllocate, 1});
    d.pieces.push_back({1, 2, 4, PassPieceKind::kPull, -1, PullSource::kExternalOffer, 0});  // over live bytes
    const FenceCompileResult r = compile_fence_program(d);
    check(!r.ok && r.error.find("offer") != std::string::npos,
          "an offer landing on bytes touched earlier is refused (nothing could order it)");
    PassDescription e;
    e.num_steps = 3;
    e.pieces.push_back({0, 10, 4, PassPieceKind::kAllocate});
    e.clobbers.push_back({0, 2, 10, 4, true, false});  // first write is at step 0, not 2
    const FenceCompileResult re = compile_fence_program(e);
    check(!re.ok && re.error.find("clobber") != std::string::npos, "a clobber written before its first_write_step is refused");
  }
}

// ---- 5. StepExecutor's fences from the program -------------------------------------------------------------------
//
// plan_step_fences against a model of the executor's two streams (step_executor.h): the copy stream runs, in order,
// pull_before_first, then per step i its pull batch P(i) (for step i + pull_ahead) and its write-back batch W(i) (after
// compute(i)); the compute stream runs C(0..n-1); C(s) waits for the pull batch issued pull_ahead steps earlier (or
// pull_before_first), and the plan's fences add P(i) after C(pull_after_compute) and C(s) after
// W(compute_after_writeback).
// The oracle knows each piece's reads from the generator (not from the step lists' releases) and checks byte by byte
// that every conflicting pair of accesses happens in the pass's logical order (pulls for step t just before C(t), a
// write-back right after its compute, pulls for a step past the pass at the end).  A refused pass must have such a
// pair under the strongest fences the executor can take (each pull batch after the previous compute, each compute
// after the previous write-back).  Dropping one fence of an accepted pass must, in some passes, break the order.

constexpr size_t kNoArena = std::numeric_limits<size_t>::max();
struct LPiece {
  int object = 0;
  int slice = 0;
  size_t bytes = 0;
  size_t offset = 0;
  size_t arena_offset = kNoArena;
};
struct LStep {
  size_t workspace_arena_offset = kNoArena;
  size_t workspace_bytes = 0;
  std::vector<LPiece> allocate, pull_for_next, release, write_back;
};
struct LLists {
  int workspace_object = 0;
  int pull_ahead = 1;
  std::vector<LPiece> pull_before_first;
  std::vector<LStep> steps;
};

// A generated pass and the oracle's accesses.  Ops: 0 = pull_before_first, then per step i: 1 + 3i = C(i),
// 2 + 3i = P(i), 3 + 3i = W(i) (creation order is a topological order of the executor's edges).
struct LAccess {
  int op;
  size_t lo, hi;
  bool write;
};
struct LCase {
  LLists lists;
  std::vector<LAccess> accesses;
  std::vector<int> outside_wb;  // steps with a write-back of no arena offset
};
int op_c(int s) { return 1 + 3 * s; }
int op_p(int i) { return i < 0 ? 0 : 2 + 3 * i; }
int op_w(int i) { return 3 + 3 * i; }

LCase random_step_lists(Rng& rng, bool careless) {
  LCase c;
  LLists& l = c.lists;
  l.pull_ahead = pick(rng, 1, 3);
  l.workspace_object = chance(rng, 85) ? 0 : -1;
  const int n = pick(rng, 2, 48);
  l.steps.resize(size_t(n));
  const size_t arena = size_t(pick(rng, 24, 96));
  std::vector<int> busy(arena, -1);  // the latest step whose compute or write-back touches each byte
  int next_object = 1;
  // Pieces' keys: one object each (dense ids), one object each with ids far apart (sparse), or a few objects shared
  // by many pieces at distinct offsets (large groups of releases per object).
  const int keys = pick(rng, 0, 2);
  auto name = [&](LPiece& p) {
    const int id = next_object++;
    p.object = keys == 0 ? id : keys == 1 ? id * 7919 + 1000000 : id % 3;
    p.offset = keys == 2 ? size_t(id) * 64 : 0;
  };
  // A free range for an op at `step`: every byte's last use before it (or anywhere when careless).
  auto range = [&](int step, size_t bytes, bool ignore) -> size_t {
    for (int tries = 0; tries < 12; ++tries) {
      const size_t lo = size_t(rng() % (arena - bytes + 1));
      bool ok = true;
      for (size_t u = lo; u < lo + bytes && ok; ++u) ok = busy[u] < step;
      if (ok || ignore) return lo;
    }
    return kNoArena;
  };
  auto mark = [&](size_t lo, size_t bytes, int through) {
    for (size_t u = lo; u < lo + bytes; ++u) busy[u] = std::max(busy[u], through);
  };
  auto read = [&](int op, const LPiece& p) {
    c.accesses.push_back({op, p.arena_offset, p.arena_offset + p.bytes, false});
  };
  auto write = [&](int op, const LPiece& p) {
    c.accesses.push_back({op, p.arena_offset, p.arena_offset + p.bytes, true});
  };
  // A pull issued at `issuer` (-1: pull_before_first) for `target`, read through `last` (released there or not).
  auto pull = [&](int issuer, int target, std::vector<LPiece>* list) {
    LPiece p;
    name(p);
    p.bytes = size_t(pick(rng, 1, 8));
    const bool sloppy = careless && chance(rng, 6);
    p.arena_offset = chance(rng, 4) ? kNoArena : range(issuer < 0 ? 0 : issuer, p.bytes, sloppy);
    if (p.arena_offset == kNoArena && !chance(rng, 50)) return;
    list->push_back(p);
    if (p.arena_offset == kNoArena) return;
    write(op_p(issuer), p);
    if (target >= n) {
      mark(p.arena_offset, p.bytes, n);
      return;
    }
    int last = target;
    if (chance(rng, 85)) {
      last = std::min(n - 1, target + pick(rng, 0, 3));
      l.steps[size_t(last)].release.push_back(p);
    }
    for (int s = target; s <= last; ++s) read(op_c(s), p);
    mark(p.arena_offset, p.bytes, last);
  };
  for (int k = 0, m = pick(rng, 0, 3); k < m; ++k) pull(-1, 0, &l.pull_before_first);
  for (int s = 0; s < n; ++s) {
    LStep& st = l.steps[size_t(s)];
    const bool sloppy = careless && chance(rng, 8);
    if (chance(rng, 70)) {
      const size_t bytes = size_t(pick(rng, 1, 6));
      const size_t lo = range(s, bytes, sloppy);
      if (lo != kNoArena) {
        st.workspace_arena_offset = lo;
        st.workspace_bytes = bytes;
        if (l.workspace_object >= 0) {
          c.accesses.push_back({op_c(s), lo, lo + bytes, true});
          mark(lo, bytes, s);
        }
      }
    }
    for (int k = 0, m = pick(rng, 0, 2); k < m; ++k) {
      LPiece p;
      name(p);
      p.bytes = size_t(pick(rng, 1, 6));
      p.arena_offset = range(s, p.bytes, careless && chance(rng, 8));
      if (p.arena_offset == kNoArena) continue;
      st.allocate.push_back(p);
      write(op_c(s), p);
      int last = s;
      if (chance(rng, 70)) {
        last = std::min(n - 1, s + pick(rng, 0, 3));
        l.steps[size_t(last)].release.push_back(p);
      }
      for (int r = s + 1; r <= last; ++r) read(op_c(r), p);
      mark(p.arena_offset, p.bytes, last);
    }
    if (chance(rng, 30)) {
      LPiece p;
      name(p);
      p.bytes = size_t(pick(rng, 1, 6));
      if (chance(rng, 6)) {
        p.arena_offset = kNoArena;
        c.outside_wb.push_back(s);
        st.write_back.push_back(p);
      } else {
        p.arena_offset = range(s, p.bytes, careless && chance(rng, 8));
        if (p.arena_offset != kNoArena) {
          st.write_back.push_back(p);
          write(op_c(s), p);
          read(op_w(s), p);
          mark(p.arena_offset, p.bytes, s);
        }
      }
    }
    if (chance(rng, 8)) {  // a VMM release (no arena offset)
      LPiece p;
      name(p);
      p.bytes = 4;
      st.release.push_back(p);
    }
    if (careless && chance(rng, 5)) {  // a release of a resident range: a read at this step
      LPiece p;
      name(p);
      p.bytes = size_t(pick(rng, 1, 6));
      p.arena_offset = size_t(rng() % (arena - p.bytes + 1));
      st.release.push_back(p);
      read(op_c(s), p);
      mark(p.arena_offset, p.bytes, s);
    }
    for (int k = 0, m = pick(rng, 0, 3); k < m; ++k) pull(s, s + l.pull_ahead, &st.pull_for_next);
  }
  return c;
}

// The executor's happens-before relation for a pass and its fences.  `error` names a fence the executor cannot take.
struct LOrder {
  std::vector<std::vector<uint64_t>> reach;  // reach[b] has bit a when op a happens before op b
  std::string error;
  bool before(int a, int b) const { return (reach[size_t(b)][size_t(a) / 64] >> (a % 64) & 1u) != 0; }
};
LOrder executor_order(const LLists& l, const std::vector<StepFences>& f) {
  const int n = int(l.steps.size());
  const int ops = 2 + 3 * n;
  const size_t words = size_t(ops + 63) / 64;
  LOrder o;
  o.reach.assign(size_t(ops), std::vector<uint64_t>(words, 0));
  std::vector<char> exists(size_t(ops), 0);
  exists[0] = 1;
  for (int i = 0; i < n; ++i) {
    exists[size_t(op_c(i))] = 1;
    exists[size_t(op_p(i))] = !l.steps[size_t(i)].pull_for_next.empty();
    exists[size_t(op_w(i))] = !l.steps[size_t(i)].write_back.empty();
  }
  auto edge = [&](int a, int b) {
    if (!exists[size_t(a)] || !exists[size_t(b)]) return;
    auto& r = o.reach[size_t(b)];
    const auto& ra = o.reach[size_t(a)];
    for (size_t w = 0; w < words; ++w) r[w] |= ra[w];
    r[size_t(a) / 64] |= uint64_t(1) << (a % 64);
  };
  int last_copy = 0, last_compute = -1;
  auto copy = [&](int op) {
    if (!exists[size_t(op)]) return;
    edge(last_copy, op);
    last_copy = op;
  };
  for (int i = 0; i < n; ++i) {
    const int c = op_c(i);
    if (last_compute >= 0) edge(last_compute, c);
    last_compute = c;
    const int fed = i < l.pull_ahead ? 0 : op_p(i - l.pull_ahead);
    if (fed == 0 ? !l.pull_before_first.empty() : exists[size_t(fed)]) edge(fed, c);
    const int wb = f[size_t(i)].compute_after_writeback;
    if (wb >= 0) {
      if (wb >= i || !exists[size_t(op_w(wb))]) o.error = "C(" + std::to_string(i) + ") waits for a missing write-back";
      else edge(op_w(wb), c);
    }
    const int pac = f[size_t(i)].pull_after_compute;
    if (pac >= 0) {
      if (pac >= i || !f[size_t(pac)].record_compute)
        o.error = "P(" + std::to_string(i) + ") waits for an unrecorded compute";
      else if (exists[size_t(op_p(i))]) edge(op_c(pac), op_p(i));
    }
    copy(op_p(i));
    if (exists[size_t(op_w(i))]) {
      if (!f[size_t(i)].record_compute) o.error = "W(" + std::to_string(i) + ") without its compute recorded";
      edge(c, op_w(i));
    }
    copy(op_w(i));
  }
  return o;
}

// The pass's logical order: pull_before_first; per step, the pulls for it, its compute, its write-backs; then the pulls
// for a step past the pass.
std::vector<int> logical_position(const LLists& l) {
  const int n = int(l.steps.size());
  std::vector<int> pos(size_t(2 + 3 * n), 0);
  int at = 1;
  for (int s = 0; s < n; ++s) {
    if (s >= l.pull_ahead) pos[size_t(op_p(s - l.pull_ahead))] = at++;
    pos[size_t(op_c(s))] = at++;
    pos[size_t(op_w(s))] = at++;
  }
  for (int i = std::max(0, n - l.pull_ahead); i < n; ++i) pos[size_t(op_p(i))] = at++;
  return pos;
}

// Conflicting pairs out of logical order under `o` (0: none).
long order_violations(const LCase& c, const LOrder& o, std::string* first) {
  const LLists& l = c.lists;
  const std::vector<int> pos = logical_position(l);
  long bad = 0;
  auto note = [&](const std::string& what) {
    ++bad;
    if (first && first->empty()) *first = what;
  };
  for (size_t x = 0; x < c.accesses.size(); ++x)
    for (size_t y = 0; y < c.accesses.size(); ++y) {
      const LAccess& a = c.accesses[x];
      const LAccess& b = c.accesses[y];
      if (a.op == b.op || !(a.write || b.write) || pos[size_t(a.op)] >= pos[size_t(b.op)]) continue;
      if (a.hi <= b.lo || b.hi <= a.lo) continue;
      if (!o.before(a.op, b.op))
        note("op " + std::to_string(a.op) + " must happen before op " + std::to_string(b.op) + " on bytes [" +
             std::to_string(std::max(a.lo, b.lo)) + ", " + std::to_string(std::min(a.hi, b.hi)) + ")");
    }
  // A write-back with no arena offset may read any arena byte: every later compute write follows it.
  for (int s : c.outside_wb)
    for (const LAccess& b : c.accesses)
      if (b.write && b.op % 3 == 1 && (b.op - 1) / 3 > s && !o.before(op_w(s), b.op))
        note("a compute write after the write-back of step " + std::to_string(s) + " with no arena offset");
  return bad;
}

void step_fences() {
  Rng rng(0x5E7F3C2u);
  long cases = 4000, accepted = 0, refused = 0, wrong = 0, spurious = 0, unhonored = 0, mutated = 0, caught = 0;
  long past_end = 0;
  std::string first;
  for (long k = 0; k < cases; ++k) {
    const LCase c = random_step_lists(rng, chance(rng, 35));
    const StepFencePlan plan = plan_step_fences(c.lists);
    past_end += plan.clamped;
    if (plan.ok) {
      ++accepted;
      const LOrder o = executor_order(c.lists, plan.fences);
      if (!o.error.empty()) {
        ++unhonored;
        if (first.empty()) first = o.error;
      }
      if (order_violations(c, o, first.empty() ? &first : nullptr)) ++wrong;
      // Drop one fence; some drops must show up.
      std::vector<StepFences> f = plan.fences;
      std::vector<std::pair<int, int>> fences;
      for (int s = 0; s < int(f.size()); ++s) {
        if (f[size_t(s)].pull_after_compute >= 0) fences.push_back({s, 0});
        if (f[size_t(s)].compute_after_writeback >= 0) fences.push_back({s, 1});
      }
      if (!fences.empty()) {
        const auto [s, which] = fences[rng() % fences.size()];
        (which ? f[size_t(s)].compute_after_writeback : f[size_t(s)].pull_after_compute) = -1;
        ++mutated;
        caught += order_violations(c, executor_order(c.lists, f), nullptr) > 0;
      }
    } else {
      ++refused;
      // The strongest fences the executor can take: each pull batch after the previous compute, each compute after
      // the previous write-back.
      const int n = int(c.lists.steps.size());
      std::vector<StepFences> strong(static_cast<size_t>(n));
      for (int s = 0; s < n; ++s) {
        strong[size_t(s)].record_compute = true;
        if (s > 0) strong[size_t(s)].pull_after_compute = s - 1;
        for (int w = s - 1; w >= 0; --w)
          if (!c.lists.steps[size_t(w)].write_back.empty()) {
            strong[size_t(s)].compute_after_writeback = w;
            break;
          }
      }
      if (order_violations(c, executor_order(c.lists, strong), nullptr) == 0) {
        ++spurious;
        if (first.empty()) first = "refused needlessly: " + plan.error;
      }
    }
  }
  std::printf("step fences: %ld step lists, %ld accepted, %ld refused (%ld needlessly), %ld out of order, %ld with a "
              "fence the executor cannot take, %ld pulls past the pass, %ld of %ld single dropped fences caught\n",
              cases, accepted, refused, spurious, wrong, unhonored, past_end, caught, mutated);
  if (!first.empty()) std::printf("  first problem: %s\n", first.c_str());
  check(accepted > cases / 2 && refused > cases / 20, "the random step lists are both accepted and refused");
  check(wrong == 0 && unhonored == 0, "every accepted pass runs in its logical order on the executor's streams");
  check(spurious == 0, "every refused pass has a conflict no executor fences can order");
  check(past_end > 0, "pulls for a step past the pass are covered");
  check(caught > 0, "a dropped fence is caught (unless other waits imply it)");
}

// The inline compile on a pass of the size of a 32K-token prompt pass (about 6,000 ops): printed, not checked (a
// loaded test machine would make a bound flaky; -v prints each real pass's time).
void step_fences_timing() {
  LLists l;
  l.pull_ahead = 1;
  const int n = 240, pulls = 24;
  l.steps.resize(size_t(n));
  size_t cursor = 0;
  const size_t arena = size_t(2) << 30, ws = size_t(64) << 20;
  int object = 1;
  auto bump = [&](size_t bytes) {
    if (cursor + bytes > arena - ws) cursor = 0;
    const size_t at = ws + cursor;
    cursor += bytes;
    return at;
  };
  for (int s = 0; s < n; ++s) {
    LStep& st = l.steps[size_t(s)];
    st.workspace_arena_offset = 0;
    st.workspace_bytes = ws;
    for (int k = 0; k < pulls && s + 1 < n; ++k) {
      LPiece p;
      p.object = object++;
      p.bytes = size_t(1 + (k * 7 + s) % 6) << 20;
      p.arena_offset = bump(p.bytes);
      st.pull_for_next.push_back(p);
      l.steps[size_t(s + 1)].release.push_back(p);
    }
    for (int k = 0; k < 2; ++k) {
      LPiece p;
      p.object = object++;
      p.bytes = size_t(1) << 20;
      p.arena_offset = bump(p.bytes);
      st.allocate.push_back(p);
      l.steps[size_t(std::min(n - 1, s + 1))].release.push_back(p);
    }
    if (s % 4 == 3) {
      LPiece p;
      p.object = object++;
      p.bytes = size_t(2) << 20;
      p.arena_offset = bump(p.bytes);
      st.write_back.push_back(p);
    }
  }
  double best = 1e9;
  StepFencePlan plan;
  for (int r = 0; r < 10; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    plan = plan_step_fences(l);
    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::printf("step fences timing: %d steps, %zu ops, %zu waits: %.3f ms (best of 10)\n", n, plan.ops, plan.waits,
              best);
  check(plan.ok, "the timing pass is accepted");
}

// ---- Online batches (phase-switch swaps) -------------------------------------------------------------------------
// The kH2DCritical and kD2H streams of a phase switch at word level: copies the caller enqueues between order_batch
// and close_batch (what phase_switch.cpp's cudaMemcpyAsync calls do), the engine's waits and records, each copy
// reading its source when it starts and again when it ends (a write in progress poisons its bytes) against the values
// the issue order gives it.  A stream can break (a device failure): it starts nothing more.

class BatchSim final : public TransferBackend {
 public:
  enum class Space : uint8_t { kDev, kHost };
  struct Copy {
    Space src_space, dst_space;
    size_t src, dst, n;
    std::vector<int64_t> want;  // the source's values in the issue order
  };
  BatchSim(Rng& rng, size_t dev_words, size_t host_words, bool jitter)
      : dev(dev_words, 0), host(host_words, 0), rng_(rng), jitter_(jitter) {}
  std::vector<int64_t> dev, host;
  long corrupted = 0, unrecorded = 0, discarded = 0;
  std::string first;

  void copy(FenceStream s, Copy c) {
    copies_.push_back(std::move(c));
    streams_[idx(s)].q.push_back({Item::kCopy, {}, copies_.size() - 1});
    advance();
  }
  // The host busy elsewhere: the device runs for `dt`.
  void idle(double dt) {
    const double until = now_ + dt;
    while (!events_.empty() && events_.top().t <= until) step_event();
    now_ = std::max(now_, until);
  }
  void break_stream(FenceStream s) { streams_[idx(s)].broken = true; }
  // After a failure, the streams drained (what runs finishes, the rest never starts).
  void drain() {
    while (!events_.empty()) step_event();
  }
  // The streams work again, with nothing queued (a new context's streams).
  void heal() {
    for (Stream& st : streams_) {
      st.q.clear();
      st.broken = false;
    }
  }
  bool idle_now() const {
    for (const Stream& st : streams_)
      if (st.busy || !st.q.empty()) return false;
    return true;
  }
  bool completed(FenceRef t) const { return state(t) == 2; }

  // TransferBackend.
  void stream_wait(FenceStream waiter, FenceRef token) override {
    const int st = state(token);
    if (st == 0) {
      ++unrecorded;
      note("a wait on a token never recorded");
      return;
    }
    if (st == 2) return;
    streams_[idx(waiter)].q.push_back({Item::kWait, token, 0});
    advance();
  }
  void enqueue_copy(const FenceOp&, size_t, size_t, FenceRef) override { throw std::logic_error("batch sim: no ops"); }
  void start_host(const FenceOp&, bool, FenceRef) override { throw std::logic_error("batch sim: no host ops"); }
  void record_compute(FenceRef) override { throw std::logic_error("batch sim: no compute"); }
  void enqueue_custom(FenceStream stream, const CustomCopy& work, FenceRef token) override {
    if (work) throw std::logic_error("batch sim: a batch's record carries no work");
    streams_[idx(stream)].q.push_back({Item::kRecord, token, 0});
    tokens_[key(token)] = 1;
    advance();
  }
  bool done(FenceRef token) override { return state(token) == 2; }
  void wait_progress(FenceRef) override {
    if (events_.empty()) throw std::runtime_error("batch sim: the engine waits with nothing in flight");
    step_event();
  }
  void sync_stream(FenceStream s) override {
    const Stream& st = streams_[idx(s)];
    while ((st.busy || !st.q.empty()) && !st.broken) {
      if (events_.empty()) throw std::runtime_error("batch sim: a stream synchronized with work that can never run");
      step_event();
    }
  }
  void discard(FenceRef) noexcept override { ++discarded; }

 private:
  struct Item {
    enum Kind : uint8_t { kWait, kCopy, kRecord } kind;
    FenceRef token;
    size_t copy;
  };
  struct Stream {
    std::deque<Item> q;
    bool busy = false;
    bool broken = false;
  };
  struct Event {
    double t;
    uint64_t seq;
    std::function<void()> fn;
    bool operator<(const Event& o) const { return t != o.t ? t > o.t : seq > o.seq; }
  };
  static size_t idx(FenceStream s) {
    if (s == FenceStream::kH2DCritical) return 0;
    if (s == FenceStream::kD2H) return 1;
    throw std::logic_error("batch sim: only the two swap streams");
  }
  static uint64_t key(FenceRef t) { return uint64_t(t.stream) << 32 | t.seq; }
  int state(FenceRef t) const {
    auto it = tokens_.find(key(t));
    return it == tokens_.end() ? 0 : it->second;
  }
  void note(const std::string& what) {
    if (first.empty()) first = what;
  }
  int64_t& cell(Space sp, size_t u) { return sp == Space::kDev ? dev[u] : host[u]; }
  double duration() {
    double d = 1.0;
    if (jitter_) {
      d *= 1.0 + double(rng_() % 900) / 100.0;
      if (chance(rng_, 5)) d *= 10.0;
    }
    return d;
  }
  void check_source(const Copy& c, const char* when) {
    for (size_t u = 0; u < c.n; ++u) {
      if (cell(c.src_space, c.src + u) == c.want[u]) continue;
      ++corrupted;
      note(std::string("a copy's source word ") + std::to_string(c.src + u) + " at its " + when + " held " +
           std::to_string(cell(c.src_space, c.src + u)) + ", the issue order gives " + std::to_string(c.want[u]));
    }
  }
  void step_event() {
    Event e = events_.top();
    events_.pop();
    now_ = std::max(now_, e.t);
    e.fn();
    advance();
  }
  void advance() {
    for (bool changed = true; changed;) {
      changed = false;
      for (size_t s = 0; s < streams_.size(); ++s) {
        Stream& st = streams_[s];
        while (!st.busy && !st.broken && !st.q.empty()) {
          const Item it = st.q.front();
          if (it.kind == Item::kWait) {
            if (state(it.token) != 2) break;
            st.q.pop_front();
          } else if (it.kind == Item::kRecord) {
            tokens_[key(it.token)] = 2;
            st.q.pop_front();
          } else {
            st.busy = true;
            const Copy& c = copies_[it.copy];
            check_source(c, "start");
            for (size_t u = 0; u < c.n; ++u) cell(c.dst_space, c.dst + u) = kPoison;
            events_.push({now_ + duration(), seq_++, [this, s, it] {
                            const Copy& c2 = copies_[it.copy];
                            check_source(c2, "end");
                            for (size_t u = 0; u < c2.n; ++u) cell(c2.dst_space, c2.dst + u) = c2.want[u];
                            streams_[s].q.pop_front();
                            streams_[s].busy = false;
                          }});
          }
          changed = true;
        }
      }
    }
  }

  Rng& rng_;
  bool jitter_;
  double now_ = 0;
  uint64_t seq_ = 0;
  std::array<Stream, 2> streams_;
  std::vector<Copy> copies_;
  std::unordered_map<uint64_t, int> tokens_;  // 1: enqueued, 2: complete
  std::priority_queue<Event> events_;
};

struct SwapRoundStats {
  long batches = 0, copies = 0, corrupted = 0, unrecorded = 0, order_errors = 0, lost_work = 0, final_bad = 0;
  long deferred_ran = 0, recovered = 0, waits = 0;
  std::string first;
};

// One phase switch's swaps: random restores (host to device), evictions (device to a fresh host copy, published by
// deferred work that checks the copy), bounced moves on the H2D stream (device to a bounce, bounce to device) and
// moves staged through the D2H stream (device to a bounce there, then to device on the H2D stream once the host waited
// for it), over overlapping device ranges, with pump/wait/sync between them; then settle (or, with `fail`, a failure
// part-way and recover(), then more swaps on the healed streams).  `drop_order`: no order_batch (the mutation).
void swap_round(Rng& rng, bool jitter, bool fail, bool drop_order, SwapRoundStats& out) {
  constexpr size_t kDev = 256, kStore = 512, kHost = 1 << 14;
  BatchSim sim(rng, kDev, kHost, jitter);
  TransferEngine lanes(sim);
  const FenceStream kH2d = FenceStream::kH2DCritical, kD2h = FenceStream::kD2H;
  // Host: [0, kStore) the restores' sources, never written; then the bounces, then the evictions' copies (bump).
  for (size_t u = 0; u < kStore; ++u) sim.host[u] = 1'000'000 + int64_t(u);
  for (size_t u = 0; u < kDev; ++u) sim.dev[u] = 2'000'000 + int64_t(u);
  std::vector<int64_t> ref_dev = sim.dev, ref_host = sim.host;
  size_t host_top = kStore;
  auto host_alloc = [&](size_t n) -> size_t {
    if (host_top + n > kHost) return ~size_t(0);
    const size_t at = host_top;
    host_top += n;
    return at;
  };
  auto read_ref = [&](BatchSim::Space sp, size_t at, size_t n) {
    const auto& m = sp == BatchSim::Space::kDev ? ref_dev : ref_host;
    return std::vector<int64_t>(m.begin() + std::ptrdiff_t(at), m.begin() + std::ptrdiff_t(at + n));
  };
  auto enqueue = [&](FenceStream s, BatchSim::Space ss, size_t src, BatchSim::Space ds, size_t dst, size_t n) {
    BatchSim::Copy c{ss, ds, src, dst, n, read_ref(ss, src, n)};
    auto& m = ds == BatchSim::Space::kDev ? ref_dev : ref_host;
    std::copy(c.want.begin(), c.want.end(), m.begin() + std::ptrdiff_t(dst));
    sim.copy(s, std::move(c));
    ++out.copies;
  };
  // Deferred work: one record a lane, in the order it ran; each runs once.
  std::array<std::vector<uint32_t>, 2> ran;
  std::map<std::pair<int, uint32_t>, int> expected;  // (lane, batch) -> deferred items
  long ran_count = 0;
  auto lane_of = [&](FenceStream s) { return s == kH2d ? 0 : 1; };
  auto defer = [&](FenceRef batch, std::function<void()> check_fn, bool on_recover) {
    const int l = lane_of(batch.stream);
    ++expected[{l, batch.seq}];
    lanes.defer(batch, [&, l, seq = batch.seq, check_fn] {
      ran[size_t(l)].push_back(seq);
      ++ran_count;
      if (check_fn) check_fn();
    }, on_recover);
  };
  auto range = [&](size_t max_n) {
    const size_t n = size_t(pick(rng, 1, int(max_n)));
    return std::pair<size_t, size_t>(size_t(pick(rng, 0, int(kDev - n))), n);
  };
  auto order = [&](FenceStream s, const std::vector<ArenaAccess>& acc) {
    if (!drop_order) lanes.order_batch(s, acc);
  };
  const size_t bounce = host_alloc(64);
  const int ops = pick(rng, 4, 40);
  const int fail_at = fail ? pick(rng, 1, ops) : -1;
  for (int op = 0; op < ops; ++op) {
    if (op == fail_at) {
      // A device failure: one or both streams stop part-way; the caller drains them and recovers.
      if (chance(rng, 70)) sim.break_stream(kH2d);
      if (chance(rng, 70)) sim.break_stream(kD2h);
      sim.idle(double(pick(rng, 0, 20)));
      sim.drain();
      const long before = ran_count;
      lanes.recover();
      out.recovered += ran_count - before;
      if (lanes.deferred_count() != 0) {
        ++out.lost_work;
        if (out.first.empty()) out.first = "deferred work left after recover";
      }
      sim.heal();
      // After a failure the device's contents are what they are: the model restarts from them.
      ref_dev = sim.dev;
      ref_host = sim.host;
      for (auto& r : ran) r.clear();
      expected.clear();
    }
    const int kind = pick(rng, 0, 99);
    if (kind < 35) {  // restore: host source -> device, one to three copies a batch
      std::vector<ArenaAccess> acc;
      std::vector<std::pair<size_t, size_t>> parts;
      for (int k = pick(rng, 1, 3); k-- > 0;) {
        const auto [lo, n] = range(24);
        acc.push_back({lo, n, true});
        parts.push_back({lo, n});
      }
      order(kH2d, acc);
      for (const auto& [lo, n] : parts) enqueue(kH2d, BatchSim::Space::kHost, size_t(pick(rng, 0, int(kStore - n))),
                                                BatchSim::Space::kDev, lo, n);
      const FenceRef b = lanes.close_batch(kH2d, acc);
      ++out.batches;
      if (chance(rng, 40)) defer(b, nullptr, false);
    } else if (kind < 70) {  // eviction: device -> a fresh host copy, published (checked) once the batch completed
      const auto [lo, n] = range(24);
      const size_t at = host_alloc(n);
      if (at == ~size_t(0)) continue;
      const std::vector<ArenaAccess> acc = {{lo, n, false}};
      order(kD2h, acc);
      const std::vector<int64_t> want = read_ref(BatchSim::Space::kDev, lo, n);
      enqueue(kD2h, BatchSim::Space::kDev, lo, BatchSim::Space::kHost, at, n);
      const FenceRef b = lanes.close_batch(kD2h, acc);
      ++out.batches;
      defer(b, [&sim, &out, at, want] {
        for (size_t u = 0; u < want.size(); ++u) {
          if (sim.host[at + u] == want[u]) continue;
          ++out.corrupted;
          if (out.first.empty()) out.first = "an eviction published a host copy its batch had not finished";
        }
      }, true);
    } else if (kind < 85) {  // bounced move on the H2D stream: device -> bounce -> device
      const auto [src, n] = range(24);
      const size_t dst = size_t(pick(rng, 0, int(kDev - n)));
      const std::vector<ArenaAccess> acc = {{src, n, false}, {dst, n, true}};
      order(kH2d, acc);
      enqueue(kH2d, BatchSim::Space::kDev, src, BatchSim::Space::kHost, bounce, n);
      enqueue(kH2d, BatchSim::Space::kHost, bounce, BatchSim::Space::kDev, dst, n);
      (void)lanes.close_batch(kH2d, acc);
      ++out.batches;
    } else {  // a move staged through the D2H stream: the host waits for the staging before the H2D half
      const auto [src, n] = range(24);
      const size_t dst = size_t(pick(rng, 0, int(kDev - n)));
      const size_t at = host_alloc(n);
      if (at == ~size_t(0)) continue;
      const std::vector<ArenaAccess> out_acc = {{src, n, false}};
      order(kD2h, out_acc);
      enqueue(kD2h, BatchSim::Space::kDev, src, BatchSim::Space::kHost, at, n);
      const FenceRef staged = lanes.close_batch(kD2h, out_acc);
      if (chance(rng, 50)) lanes.wait(staged);
      else lanes.sync(kD2h);
      ++out.waits;
      const std::vector<ArenaAccess> in_acc = {{dst, n, true}};
      order(kH2d, in_acc);
      enqueue(kH2d, BatchSim::Space::kHost, at, BatchSim::Space::kDev, dst, n);
      (void)lanes.close_batch(kH2d, in_acc);
      out.batches += 2;
    }
    const int poke = pick(rng, 0, 99);
    if (poke < 30) {
      lanes.pump();
    } else if (poke < 40) {
      // phase_switch's pattern: the deferred work of the H2D batches so far before the next wave's evictions.
      lanes.wait(lanes.deferred_through(kH2d, lanes.last_batch(kH2d)));
      ++out.waits;
    } else if (poke < 45) {
      lanes.sync(chance(rng, 50) ? kH2d : kD2h);
      ++out.waits;
    }
    if (chance(rng, 30)) sim.idle(double(pick(rng, 0, 8)));
  }
  lanes.settle();
  if (!sim.idle_now()) {
    ++out.final_bad;
    if (out.first.empty()) out.first = "settle returned with copies still queued";
  }
  if (lanes.deferred_count() != 0) {
    ++out.lost_work;
    if (out.first.empty()) out.first = "deferred work left after settle";
  }
  // Every deferred item after the failure (if any) ran once, each lane's in issue order.
  for (int l = 0; l < 2; ++l) {
    if (!std::is_sorted(ran[size_t(l)].begin(), ran[size_t(l)].end())) {
      ++out.order_errors;
      if (out.first.empty()) out.first = "deferred work ran out of issue order";
    }
    std::map<uint32_t, int> seen;
    for (uint32_t seq : ran[size_t(l)]) ++seen[seq];
    for (const auto& [k, v] : expected) {
      if (k.first != l) continue;
      if (seen[k.second] != v) {
        ++out.lost_work;
        if (out.first.empty()) out.first = "deferred work lost or run twice";
      }
    }
  }
  for (size_t u = 0; u < kDev; ++u)
    if (sim.dev[u] != ref_dev[u]) {
      ++out.final_bad;
      if (out.first.empty()) out.first = "final device word " + std::to_string(u) + " not the issue order's";
    }
  for (size_t u = 0; u < kHost; ++u)
    if (sim.host[u] != ref_host[u] && u >= bounce + 64) {
      ++out.final_bad;
      if (out.first.empty()) out.first = "final host word " + std::to_string(u) + " not the issue order's";
    }
  out.corrupted += sim.corrupted;
  out.unrecorded += sim.unrecorded;
  out.deferred_ran += ran_count;
  if (out.first.empty() && !sim.first.empty()) out.first = sim.first;
}

void online_batches(int scale) {
  Rng rng(0x5A9B47u);
  // Random switches, with and without jitter: 0 corrupted words, waits only on recorded tokens, deferred work in issue
  // order, each once, after its batch.
  for (bool jitter : {false, true}) {
    SwapRoundStats st;
    for (int r = 0; r < 600 * scale; ++r) swap_round(rng, jitter, false, false, st);
    std::printf("online batches%s: %ld rounds' %ld batches, %ld copies, %ld host waits, %ld deferred items: %ld "
                "corrupted words, %ld unrecorded waits, %ld order errors, %ld lost, %ld final mismatches%s%s\n",
                jitter ? " (1x..10x jitter, stalls)" : "", long(600 * scale), st.batches, st.copies, st.waits,
                st.deferred_ran, st.corrupted, st.unrecorded, st.order_errors, st.lost_work, st.final_bad,
                st.first.empty() ? "" : ": ", st.first.c_str());
    check(st.corrupted == 0 && st.unrecorded == 0 && st.order_errors == 0 && st.lost_work == 0 && st.final_bad == 0,
          "online batches: every copy sees the issue order's values, deferred work runs once in order");
  }
  // A failure part-way: recover() runs the on_recover work of the batches that verifiably completed and drops the
  // rest; later batches on the healed streams wait for nothing recover forgot.
  {
    SwapRoundStats st;
    for (int r = 0; r < 600 * scale; ++r) swap_round(rng, true, true, false, st);
    std::printf("online batches with a failure: %ld batches, %ld recovered items: %ld corrupted words, %ld unrecorded "
                "waits, %ld order errors, %ld lost, %ld final mismatches%s%s\n",
                st.batches, st.recovered, st.corrupted, st.unrecorded, st.order_errors, st.lost_work, st.final_bad,
                st.first.empty() ? "" : ": ", st.first.c_str());
    check(st.corrupted == 0 && st.unrecorded == 0 && st.order_errors == 0 && st.lost_work == 0 && st.final_bad == 0,
          "online batches: recover leaves no deferred work and no stale waits");
    check(st.recovered > 0, "online batches: recover published evictions that completed");
  }
  // The mutation: without order_batch, the cross-lane hazards show up as corrupted words.
  {
    SwapRoundStats st;
    for (int r = 0; r < 300; ++r) swap_round(rng, true, false, true, st);
    std::printf("online batches without order_batch: %ld corrupted words, %ld final mismatches (must be caught)\n",
                st.corrupted, st.final_bad);
    check(st.corrupted + st.final_bad > 0, "online batches: dropped cross-lane waits are caught");
  }
  // Edges: a defer to a completed or unissued batch, and a batch on another lane, are refused.
  {
    BatchSim sim(rng, 16, 16, false);
    TransferEngine lanes(sim);
    bool threw = false;
    try {
      lanes.order_batch(FenceStream::kH2DBackground, {});
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "online batches: only the H2D and D2H lanes take batches");
    const FenceRef b = lanes.close_batch(FenceStream::kD2H, {{0, 4, false}});
    lanes.settle();
    threw = false;
    try {
      lanes.defer(b, [] {});
    } catch (const std::logic_error&) {
      threw = true;
    }
    check(threw, "online batches: work deferred to a completed batch is refused");
    threw = false;
    try {
      lanes.defer({FenceStream::kD2H, b.seq + 5}, [] {});
    } catch (const std::logic_error&) {
      threw = true;
    }
    check(threw, "online batches: work deferred to an unissued batch is refused");
    check(lanes.stats().batches == 1, "online batches: counted");
  }
}

// ---- The background lane ----------------------------------------------------------------------------------------
// A model of the tail stream for BackgroundLane: copies land at once (memcpy), a chunk's time is its bytes over a
// fixed link rate, and the model records what the lane did, from the lane's thread (atomics; the checks run on the
// test's thread once the lane is idle).

class SimBackground final : public BackgroundDevice {
 public:
  SimBackground(size_t granule, double bytes_per_ms) : granule_(granule), rate_(bytes_per_ms) {}
  std::function<void(size_t)> on_copy;  // before each copy, with its bytes (on the lane's thread)
  const BackgroundLane* lane = nullptr;
  std::atomic<long> copies{0}, copies_while_held{0}, third_in_flight{0}, waits{0}, threads{0};
  std::atomic<size_t> bytes{0}, max_chunk{0};
  std::atomic<bool> fail_next{false}, host_busy{false};
  // Each job's first copy, in order (the jobs named by their destination).
  std::vector<int> started;
  std::vector<void*> waited;

  void name_job(const uint8_t* dst, int tid) {
    std::lock_guard<std::mutex> lock(mu_);
    names_[dst] = tid;
  }
  std::vector<int> started_jobs() {
    std::lock_guard<std::mutex> lock(mu_);
    return started;
  }
  // The lane forgets its two slots when it goes idle (their copies are on the stream): so does the model.
  void lane_idle() {
    std::lock_guard<std::mutex> lock(mu_);
    armed_[0] = armed_[1] = false;
  }

  void bg_thread_start() override { threads.fetch_add(1); }
  void bg_wait(const std::vector<void*>& events) override {
    std::lock_guard<std::mutex> lock(mu_);
    waited.insert(waited.end(), events.begin(), events.end());
    waits.fetch_add(1);
  }
  void bg_chunk_start(int slot) override {
    std::lock_guard<std::mutex> lock(mu_);
    slot_ = size_t(slot);
    open_[slot_] = 0;
  }
  void bg_copy(uint8_t* dst, const uint8_t* src, size_t n) override { do_copy(dst, src, n, true); }
  void bg_chunk_end(int slot) override {
    std::lock_guard<std::mutex> lock(mu_);
    const size_t s = size_t(slot);
    if (armed_[s]) third_in_flight.fetch_add(1);  // its previous chunk was never waited for
    armed_[s] = true;
    closed_[s] = open_[s];
    if (closed_[s] > max_chunk.load()) max_chunk.store(closed_[s]);
  }
  double bg_chunk_finish(int slot, bool timed) override {
    std::lock_guard<std::mutex> lock(mu_);
    armed_[size_t(slot)] = false;
    return timed ? double(closed_[size_t(slot)]) / rate_ : -1.0;
  }
  void bg_copy_pageable(uint8_t* dst, const uint8_t* src, size_t n,
                        const std::function<bool()>& before_chunk) override {
    for (size_t off = 0; off < n;) {
      if (!before_chunk()) return;
      const size_t k = std::min(granule_, n - off);
      do_copy(dst + off, src + off, k, false);
      off += k;
    }
  }
  size_t bg_granule() override { return granule_; }
  bool bg_host_busy() override { return host_busy.load(); }
  void bg_sync() override {}
  // order_after: how often, for which waiter, and how many copies the lane had made by then (all of them, if drained).
  std::atomic<long> order_afters{0}, copies_at_order{-1};
  std::atomic<int> order_waiter{-1};
  void bg_order_after(FenceStream waiter) override {
    order_afters.fetch_add(1);
    order_waiter.store(int(waiter));
    copies_at_order.store(copies.load());
  }

 private:
  void do_copy(uint8_t* dst, const uint8_t* src, size_t n, bool chunked) {
    if (fail_next.exchange(false)) throw std::runtime_error("sim background: a copy failed");
    if (on_copy) on_copy(n);
    if (lane && lane->critical_held()) copies_while_held.fetch_add(1);
    std::memcpy(dst, src, n);
    copies.fetch_add(1);
    bytes.fetch_add(n);
    std::lock_guard<std::mutex> lock(mu_);
    if (chunked) open_[slot_] += n;
    auto it = names_.find(dst);
    if (it != names_.end()) started.push_back(it->second);
  }
  size_t granule_;
  double rate_;
  std::mutex mu_;
  size_t slot_ = 0;
  bool armed_[2] = {false, false};
  size_t open_[2] = {0, 0}, closed_[2] = {0, 0};
  std::map<const uint8_t*, int> names_;
};

struct BgJobs {
  std::vector<std::vector<uint8_t>> src, dst;
  std::vector<RestoreJob> jobs;
  // `n` jobs of 1..max_granules granules (plus a ragged tail), deadlines a random permutation.
  BgJobs(Rng& rng, SimBackground& sim, int n, size_t granule, int max_granules, int first_tid = 0) {
    std::vector<int> deadlines(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) deadlines[size_t(i)] = i;
    std::shuffle(deadlines.begin(), deadlines.end(), rng);
    for (int i = 0; i < n; ++i) {
      const size_t bytes = size_t(pick(rng, 1, max_granules)) * granule + size_t(pick(rng, 0, 3)) * 97;
      src.emplace_back(bytes);
      dst.emplace_back(bytes, 0);
      for (size_t u = 0; u < bytes; ++u) src.back()[u] = uint8_t(rng());
    }
    for (int i = 0; i < n; ++i) {
      RestoreJob j;
      j.tid = first_tid + i;
      j.dst = dst[size_t(i)].data();
      j.src = src[size_t(i)].data();
      j.bytes = src[size_t(i)].size();
      j.pool_offset = size_t(i) * 4096;
      j.ticket.deadline_step = deadlines[size_t(i)];
      j.ticket.seq = uint64_t(i);
      sim.name_job(j.dst, j.tid);
      jobs.push_back(std::move(j));
    }
  }
  bool landed(size_t i) const { return dst[i] == src[i]; }
  bool untouched(size_t i) const {
    for (uint8_t b : dst[i])
      if (b) return false;
    return true;
  }
};

void background_lane() {
  Rng rng(0xBAC4u);
  constexpr size_t kGranule = 4096;
  // The link moves a little over 5 granules a millisecond: 10 granules a 2 ms chunk (clear of rounding down).
  const double rate = double(kGranule) * 5.0 + 100.0;
  // Drain: every job lands, in deadline order, in chunks of what the link moves in the budget, two in flight.
  {
    SimBackground sim(kGranule, rate);
    BackgroundLane lane(&sim);
    sim.lane = &lane;
    lane.arm();
    BgJobs jobs(rng, sim, 40, kGranule, 30);
    std::vector<int> deadline_order(jobs.jobs.size());
    for (size_t i = 0; i < jobs.jobs.size(); ++i) deadline_order[size_t(jobs.jobs[i].ticket.deadline_step)] = int(i);
    void* const ev = reinterpret_cast<void*>(uintptr_t(0x1234));
    jobs.jobs[3].after = {ev};
    jobs.jobs[7].pinned = false;  // a pageable source: through the host
    lane.submit(jobs.jobs);
    std::vector<RestoreDone> done;
    const std::exception_ptr err = lane.drain(false, &done);
    check(!err, "background lane: drained without an error");
    std::vector<int> tids;
    for (const RestoreDone& d : done) tids.push_back(d.tid);
    std::sort(tids.begin(), tids.end());
    bool all = tids.size() == jobs.jobs.size();
    for (size_t i = 0; all && i < tids.size(); ++i) all = tids[i] == int(i);
    check(all, "background lane: drain returns every job once");
    bool landed = true;
    for (size_t i = 0; i < jobs.jobs.size(); ++i) landed = landed && jobs.landed(i);
    check(landed, "background lane: every job's bytes landed");
    check(sim.started_jobs() == deadline_order, "background lane: jobs start in deadline order");
    check(sim.waits.load() == 1 && sim.waited.size() == 1 && sim.waited[0] == ev,
          "background lane: a job's events are waited for before its copies");
    check(sim.third_in_flight.load() == 0, "background lane: at most two chunks in flight");
    const RestoreChunking chunking = restore_chunking(kGranule);
    const size_t want_chunk = restore_chunk_bytes(rate, kRestoreLatencyBudgetMs, chunking);
    check(want_chunk == 10 * kGranule, "background lane: a 2 ms chunk is 10 granules at this link");
    const double measured = double(lane.telemetry().link_bytes_per_ms.load());
    check(lane.telemetry().chunk_bytes.load() == want_chunk && measured > rate - 2 && measured < rate + 2,
          "background lane: chunks sized from the measured link");
    check(sim.max_chunk.load() <= chunking.max_chunk && sim.max_chunk.load() >= want_chunk,
          "background lane: no chunk past the fallback or the cap");
    check(sim.copies_while_held.load() == 0 && sim.threads.load() == 1, "background lane: one thread");
    std::printf("background lane: %zu jobs, %ld copies in %llu chunks (%zu bytes each at %.0f bytes/ms), %llu pacing "
                "waits\n",
                jobs.jobs.size(), sim.copies.load(), (unsigned long long)lane.telemetry().chunks.load(), want_chunk,
                rate, (unsigned long long)lane.telemetry().pace_waits.load());
    sim.lane_idle();
    // A second schedule on the same thread (the next pass's restores): cross-pass state survives drain.
    lane.arm();
    BgJobs more(rng, sim, 8, kGranule, 12, 100);
    lane.submit(more.jobs);
    done.clear();
    check(!lane.drain(false, &done) && done.size() == 8 && sim.threads.load() == 1,
          "background lane: a later schedule runs on the same thread");
  }
  // Unreported copies (the decode dense ring's layer copies, decode_dense_ring.cpp): wait_idle waits for them, pinned
  // and pageable, after their events, and leaves drain's completions (reported restores queued beside them) to drain.
  {
    SimBackground sim(kGranule, rate);
    BackgroundLane lane(&sim);
    sim.lane = &lane;
    lane.arm();
    BgJobs restores(rng, sim, 3, kGranule, 6);
    BgJobs ring(rng, sim, 6, kGranule, 24, 200);
    void* const slot_freed = reinterpret_cast<void*>(uintptr_t(0x51));
    void* const round_end = reinterpret_cast<void*>(uintptr_t(0x52));
    size_t ring_bytes = 0;
    for (size_t i = 0; i < ring.jobs.size(); ++i) {
      RestoreJob& j = ring.jobs[i];
      j.report = false;
      j.pinned = i % 2 == 0;  // a pageable layer every other one: staged through the host on the lane's thread
      j.after = {slot_freed, round_end};
      ring_bytes += j.bytes;
    }
    lane.submit(restores.jobs);
    bool one_at_a_time = true;
    for (size_t i = 0; i < ring.jobs.size(); ++i) {
      lane.submit({ring.jobs[i]});  // the ring keeps one copy in flight: queued, waited for, the next queued
      one_at_a_time = !lane.wait_idle() && ring.landed(i) && one_at_a_time;
    }
    check(one_at_a_time, "background lane: wait_idle returns once an unreported copy's bytes, pinned or pageable, landed");
    long ring_waits = 0;
    for (void* ev : sim.waited) ring_waits += ev == slot_freed || ev == round_end;
    check(ring_waits == long(2 * ring.jobs.size()), "background lane: an unreported copy follows its events");
    check(sim.bytes.load() >= ring_bytes, "background lane: the lane moved every byte of the unreported copies");
    std::vector<RestoreDone> done;
    check(!lane.drain(false, &done) && done.size() == restores.jobs.size() &&
              std::all_of(done.begin(), done.end(), [](const RestoreDone& d) { return d.tid < 200; }),
          "background lane: drain lists the reported restores, none of the unreported copies (wait_idle left them)");
    sim.fail_next.store(true);
    lane.arm();
    lane.submit({ring.jobs[0]});
    check(lane.wait_idle() != nullptr, "background lane: wait_idle returns the error an unreported copy met");
    check(!lane.wait_idle(), "background lane: the error is returned once");
  }
  // Critical first: no background copy starts while a critical copy is being issued; the hold is waited out.
  {
    SimBackground sim(kGranule, rate);
    BackgroundLane lane(&sim);
    sim.lane = &lane;
    lane.arm();
    std::unique_ptr<BackgroundLane::CriticalHold> hold;
    std::thread releaser;
    std::atomic<bool> taken{false};
    sim.on_copy = [&](size_t) {
      if (taken.exchange(true)) return;
      // A critical pull being issued from now on (taken on the lane's thread itself: no race with the check).
      hold = std::make_unique<BackgroundLane::CriticalHold>(&lane);
      releaser = std::thread([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        hold.reset();
      });
    };
    BgJobs jobs(rng, sim, 6, kGranule, 30);
    lane.submit(jobs.jobs);
    std::vector<RestoreDone> done;
    const std::exception_ptr err = lane.drain(false, &done);
    if (releaser.joinable()) releaser.join();
    check(!err && done.size() == jobs.jobs.size(), "background lane: held back, then done");
    // The copy that took the hold ran (it had passed its check); every later one waited for the release.
    check(sim.copies_while_held.load() == 1, "background lane: no copy starts while a critical copy is issued");
    check(lane.telemetry().critical_waits.load() >= 1 && lane.telemetry().critical_wait_ns.load() >= 5'000'000,
          "background lane: the wait behind the critical copy is counted");
  }
  // A hold taken before the jobs arrive: nothing moves until it is released.
  {
    SimBackground sim(kGranule, rate);
    BackgroundLane lane(&sim);
    lane.arm();
    BgJobs jobs(rng, sim, 4, kGranule, 8);
    {
      const auto hold = lane.hold_critical();
      lane.submit(jobs.jobs);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      check(sim.copies.load() == 0 && !lane.idle(), "background lane: nothing copied under a critical hold");
    }
    std::vector<RestoreDone> done;
    check(!lane.drain(false, &done) && done.size() == 4, "background lane: released, the jobs complete");
  }
  // Low-zone stop: queued low-zone jobs are taken back, high-zone ones and the job in progress complete.
  {
    SimBackground sim(kGranule, rate);
    BackgroundLane lane(&sim);
    lane.arm();
    BgJobs jobs(rng, sim, 6, kGranule, 8);
    for (size_t i = 0; i < jobs.jobs.size(); ++i) {
      jobs.jobs[i].ticket.deadline_step = int(i);
      jobs.jobs[i].low_zone = i == 1 || i == 2 || i == 4;
    }
    std::vector<RestoreDone> done;
    std::exception_ptr err;
    {
      auto hold = std::make_unique<BackgroundLane::CriticalHold>(&lane);
      lane.submit(jobs.jobs);
      // Job 0 (high zone) waits behind the hold until the stop has reached the lane, however late the thread starts.
      std::thread drainer([&] { err = lane.drain(true, &done); });
      while (!lane.low_zone_stopped()) std::this_thread::yield();
      hold.reset();
      drainer.join();
    }
    std::vector<int> tids;
    for (const RestoreDone& d : done) tids.push_back(d.tid);
    std::sort(tids.begin(), tids.end());
    check(!err && tids == std::vector<int>({0, 3, 5}), "background lane: a low-zone stop keeps the high-zone jobs");
    check(jobs.untouched(1) && jobs.untouched(2) && jobs.untouched(4) && jobs.landed(0) && jobs.landed(3) &&
              jobs.landed(5),
          "background lane: the low-zone jobs taken back copied nothing");
    // A low-zone job already copying when the stop comes: a pinned one runs to its end and counts (as before the
    // engine took the lane over); a pageable one cut between its chunks does not count.
    for (const bool pinned : {true, false}) {
      sim.lane_idle();
      lane.arm();
      BgJobs begun(rng, sim, 2, kGranule, 1, 200);
      begun.src[0].assign(40 * kGranule, 0x5A);  // several chunks (or pageable pieces)
      begun.dst[0].assign(40 * kGranule, 0);
      begun.jobs[0].src = begun.src[0].data();
      begun.jobs[0].dst = begun.dst[0].data();
      begun.jobs[0].bytes = begun.src[0].size();
      begun.jobs[0].pinned = pinned;
      for (size_t i = 0; i < 2; ++i) {
        begun.jobs[i].low_zone = true;
        begun.jobs[i].ticket.deadline_step = int(i);
      }
      sim.name_job(begun.jobs[0].dst, 200);
      std::vector<RestoreDone> got;
      std::exception_ptr e2;
      std::thread drainer;
      std::atomic<bool> fired{false}, started{false};
      sim.on_copy = [&](size_t) {
        if (fired.exchange(true)) return;
        drainer = std::thread([&] { e2 = lane.drain(true, &got); });  // the stop, mid-job
        started = true;
        while (!lane.low_zone_stopped()) std::this_thread::yield();  // the first copy ends once the stop is in
      };
      lane.submit(begun.jobs);
      while (!started.load()) std::this_thread::yield();
      drainer.join();
      sim.on_copy = nullptr;
      const bool reported = got.size() == 1 && got[0].tid == 200;
      if (pinned) {
        check(!e2 && reported && begun.landed(0) && begun.untouched(1),
              "background lane: a pinned low-zone job begun before the stop completes and counts");
      } else {
        check(!e2 && got.empty() && !begun.landed(0) && begun.untouched(1),
              "background lane: a pageable low-zone job cut by the stop does not count");
      }
    }
    // The next schedule (arm) runs low-zone jobs again.
    sim.lane_idle();
    lane.arm();
    BgJobs more(rng, sim, 3, kGranule, 4, 50);
    for (RestoreJob& j : more.jobs) j.low_zone = true;
    lane.submit(more.jobs);
    done.clear();
    check(!lane.drain(false, &done) && done.size() == 3, "background lane: arm clears the low-zone stop");
  }
  // Cancel: the queue dropped, what runs stops between chunks, nothing reported; a pageable job waits for staging.
  {
    SimBackground sim(kGranule, rate);
    BackgroundLane lane(&sim);
    lane.arm();
    std::atomic<int> copies{0};
    sim.on_copy = [&](size_t) {
      ++copies;
      std::this_thread::sleep_for(std::chrono::microseconds(300));
    };
    BgJobs jobs(rng, sim, 20, kGranule, 30);
    lane.submit(jobs.jobs);
    while (copies.load() < 3) std::this_thread::yield();
    lane.cancel();
    check(lane.idle(), "background lane: cancel waits until the lane is idle");
    const size_t moved = sim.bytes.load();
    size_t total = 0;
    for (const RestoreJob& j : jobs.jobs) total += j.bytes;
    check(moved < total, "background lane: cancel stops the copies part-way");
    std::vector<RestoreDone> done;
    check(!lane.drain(false, &done) && done.empty(), "background lane: a cancelled schedule reports nothing");
    sim.on_copy = nullptr;
    sim.lane_idle();
    // A pageable job yields to staging (bg_host_busy) until the lane is flushed.
    lane.arm();
    BgJobs pageable(rng, sim, 1, kGranule, 4, 70);
    pageable.jobs[0].pinned = false;
    sim.host_busy = true;
    const size_t before = sim.bytes.load();
    lane.submit(pageable.jobs);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    check(sim.bytes.load() == before, "background lane: a pageable restore waits while staging is busy");
    done.clear();
    check(!lane.drain(false, &done) && done.size() == 1 && pageable.landed(0),
          "background lane: a flush lets the pageable restore go");
    sim.host_busy = false;
  }
  // An error on the lane's thread reaches drain; the lane keeps working after it.
  {
    SimBackground sim(kGranule, rate);
    BackgroundLane lane(&sim);
    lane.arm();
    BgJobs jobs(rng, sim, 3, kGranule, 4);
    for (size_t i = 0; i < jobs.jobs.size(); ++i) jobs.jobs[i].ticket.deadline_step = int(i);
    sim.fail_next = true;
    lane.submit(jobs.jobs);
    std::vector<RestoreDone> done;
    const std::exception_ptr err = lane.drain(false, &done);
    check(err != nullptr && done.size() == 2, "background lane: a failed job is reported as the error, not done");
    sim.lane_idle();
    lane.arm();
    BgJobs more(rng, sim, 2, kGranule, 4, 10);
    lane.submit(more.jobs);
    done.clear();
    check(!lane.drain(false, &done) && done.size() == 2, "background lane: works after an error");
  }
  // No device: the lane is unavailable and refuses jobs.
  {
    BackgroundLane lane(nullptr);
    check(!lane.available(), "background lane: unavailable without a device");
    std::vector<RestoreDone> done;
    check(!lane.drain(true, &done) && done.empty(), "background lane: draining an unused lane is a no-op");
    bool threw = false;
    try {
      lane.submit({RestoreJob{}});
    } catch (const std::logic_error&) {
      threw = true;
    }
    check(threw, "background lane: a job without a device is refused");
  }
}

// Restores across passes: the engine's pass finishes (finish_pass) while the lane still copies; the next phase drains
// it.  And the engine's critical copies (run_now) hold the lane back while they are issued.
void background_across_passes() {
  Rng rng(0xC0FFu);
  constexpr size_t kGranule = 4096;
  PassDescription d;
  d.num_steps = 3;
  d.pieces.push_back({1, 0, 4, PassPieceKind::kPull});
  d.pieces.push_back({2, 8, 4, PassPieceKind::kPull});
  const FenceProgram p = compile_or_die(d);
  SimDevice dev(p, rng, 1, 1);
  SimBackground bg(kGranule, double(kGranule) * 5.0 + 100.0);
  TransferEngine engine(dev, ArbiterConfig{}, &bg);
  dev.attach(&engine);
  BackgroundLane& lane = engine.background();
  bg.lane = &lane;
  check(lane.available(), "engine: the background lane has its device");
  lane.arm();
  std::atomic<bool> release{false};
  std::atomic<int> copies{0};
  bg.on_copy = [&](size_t) {
    if (++copies == 2)
      while (!release.load()) std::this_thread::yield();  // a slow restore: still copying when the pass ends
  };
  BgJobs jobs(rng, bg, 5, kGranule, 30);
  lane.submit(jobs.jobs);
  while (copies.load() < 2) std::this_thread::yield();
  check(engine.load_program(p), "engine: the pass loads beside the background lane");
  for (int s = 0; s < d.num_steps; ++s) {
    engine.on_step_begin(s);
    engine.wait_critical_for_compute(s);
    dev.launch_compute(s);
    engine.on_step_end(s);
  }
  engine.finish_pass();
  check(!lane.idle(), "engine: finish_pass does not wait for the background lane");
  dev.check_final();
  check(dev.stats.stale_reads == 0 && dev.stats.final_mismatch == 0, "engine: the pass ran beside the lane intact");
  int ran = 0;
  (void)engine.run_now({}, [&](void*) {
    ++ran;
    if (!lane.critical_held()) ++ran;  // run_now issues under a critical hold
  });
  check(ran == 1, "engine: run_now issues its copy under a critical hold");
  release = true;
  std::vector<RestoreDone> done;
  check(!lane.drain(true, &done) && done.size() == jobs.jobs.size(), "engine: the next phase drains the restores");
  bool landed = true;
  for (size_t i = 0; i < jobs.jobs.size(); ++i) landed = landed && jobs.landed(i);
  check(landed, "engine: the restores landed");
}

// ---- Copies outside the program ---------------------------------------------------------------------------------
// run_now (kH2DCritical) and submit_d2h (kD2H): what TransferLanes issues for loads, binds, sparse K/V, checkpoints,
// resident uploads and evictions (cuda_transfer_backend.h).  Each issues under CriticalHold, after its tokens, takes
// the next token of its lane only once its copy is enqueued, and outlives a program load.

FenceProgram one_pull_program() {
  PassDescription d;
  d.num_steps = 2;
  d.pieces.push_back({1, 0, 4, PassPieceKind::kPull});
  d.tails.push_back({0, 0, 20, 6, false});
  return compile_or_die(d);
}

void run_program(TransferEngine& engine, SimDevice& sim, const FenceProgram& p) {
  for (int s = 0; s < p.num_steps; ++s) {
    engine.on_step_begin(s);
    engine.wait_critical_for_compute(s);
    sim.launch_compute(s);
    engine.on_step_end(s);
  }
  engine.finish_pass();
}

void out_of_program_copies() {
  Rng rng(0x0C0Fu);
  constexpr size_t kGranule = 4096;
  const double rate = double(kGranule) * 5.0 + 100.0;
  const FenceProgram p = one_pull_program();
  // Lanes, holds and order: an H2D, then a D2H after it.
  {
    SimDevice sim(p, rng, 1, 1);
    SimBackground bg(kGranule, rate);
    TransferEngine engine(sim, ArbiterConfig{}, &bg);
    sim.attach(&engine);
    const BackgroundLane& lane = engine.background();
    bool held_up = false, held_down = false;
    const TransferToken up = engine.run_now({}, [&](void*) { held_up = lane.critical_held(); });
    const TransferToken down = engine.submit_d2h({fence_ref(up)}, [&](void*) { held_down = lane.critical_held(); });
    check(up.valid() && up.lane == TransferLane::kH2DCritical && down.valid() && down.lane == TransferLane::kD2H,
          "outside the program: run_now on kH2DCritical, submit_d2h on kD2H");
    check(held_up && held_down && !lane.critical_held(), "outside the program: each copy issues under a critical hold");
    engine.settle();
    check(engine.done(up) && engine.done(down), "outside the program: settle completes both lanes");
    check(sim.custom_spans.size() == 2 && sim.custom_spans[1].first >= sim.custom_spans[0].second,
          "outside the program: a D2H after an H2D's token starts after it ended");
    check(sim.stats.unrecorded_waits == 0 && engine.stats().custom_ops == 2, "outside the program: no stray waits");
  }
  // A copy that throws takes no token and leaves no hold: the next copy's token follows the last one.
  for (const bool d2h : {false, true}) {
    SimDevice sim(p, rng, 1, 1);
    SimBackground bg(kGranule, rate);
    TransferEngine engine(sim, ArbiterConfig{}, &bg);
    sim.attach(&engine);
    auto issue = [&](const std::vector<FenceRef>& after, const CustomCopy& copy) {
      return d2h ? engine.submit_d2h(after, copy) : engine.run_now(after, copy);
    };
    const TransferToken a = issue({}, [](void*) {});
    bool threw = false;
    try {
      (void)issue({fence_ref(a)}, [](void*) { throw std::runtime_error("sim: a copy failed"); });
    } catch (const std::runtime_error&) {
      threw = true;
    }
    const TransferToken b = issue({fence_ref(a)}, [](void*) {});
    check(threw && b.seq == a.seq + 1 && !engine.background().critical_held(),
          d2h ? "submit_d2h: a copy that throws takes no token and no hold"
              : "run_now: a copy that throws takes no token and no hold");
    engine.settle();
    check(engine.done(b) && sim.stats.unrecorded_waits == 0 && engine.stats().custom_ops == 2,
          "outside the program: after a failed copy the lane settles (no wait on a token never recorded)");
  }
  // A program loads while copies outside it are still in flight; one with its own copies in flight is refused.  The
  // critical copies in flight keep the new program's background chunks back.
  {
    SimDevice sim(p, rng, 1, 1);
    TransferEngine engine(sim, ArbiterConfig{});
    sim.attach(&engine);
    std::vector<TransferToken> before;
    for (int i = 0; i < 4; ++i)
      before.push_back(i % 2 ? engine.submit_d2h({}, [](void*) {}) : engine.run_now({}, [](void*) {}));
    bool open = false;
    for (const TransferToken& t : before) open = open || !engine.done(t);
    check(open, "outside the program: the copies are still in flight");
    check(engine.load_program(p), "a program loads while copies outside it are in flight");
    engine.on_step_begin(0);
    check(!engine.load_program(p), "a program with its own copies in flight refuses the next load");
    engine.wait_critical_for_compute(0);
    sim.launch_compute(0);
    engine.on_step_end(0);
    engine.on_step_begin(1);
    engine.wait_critical_for_compute(1);
    sim.launch_compute(1);
    engine.on_step_end(1);
    engine.finish_pass();
    engine.settle();
    sim.check_final();
    bool all = true;
    for (const TransferToken& t : before) all = all && engine.done(t);
    check(all && sim.stats.stale_reads == 0 && sim.stats.final_mismatch == 0 && sim.stats.unrecorded_waits == 0,
          "outside the program: the pass beside them runs intact");
    check(sim.stats.background_beside_custom == 0,
          "outside the program: no background chunk beside a critical copy carried across the load");
    check(engine.load_program(p), "after finish_pass the next program loads");
  }
  // order_after_background: nothing to order before the lane ran; after a drain, ordered after all its copies.
  {
    SimDevice sim(p, rng, 1, 1);
    SimBackground bg(kGranule, rate);
    TransferEngine engine(sim, ArbiterConfig{}, &bg);
    sim.attach(&engine);
    BackgroundLane& lane = engine.background();
    engine.order_after_background(FenceStream::kH2DCritical);
    check(bg.order_afters.load() == 0, "order_after_background: a lane that never ran orders nothing");
    lane.arm();
    BgJobs jobs(rng, bg, 6, kGranule, 8);
    lane.submit(jobs.jobs);
    std::vector<RestoreDone> done;
    check(!lane.drain(false, &done) && done.size() == jobs.jobs.size(), "order_after_background: the lane drained");
    engine.order_after_background(FenceStream::kH2DCritical);
    check(bg.order_afters.load() == 1 && bg.order_waiter.load() == int(FenceStream::kH2DCritical) &&
              bg.copies_at_order.load() == bg.copies.load() && bg.copies.load() > 0,
          "order_after_background: after a drain, the critical lane follows every copy the lane made");
    TransferEngine bare(sim, ArbiterConfig{});
    bare.order_after_background(FenceStream::kD2H);  // no background device: nothing to order
    check(!bare.background().available(), "order_after_background: a no-op without a background device");
  }
  // Critical copies preempt restores: while a run_now or submit_d2h copy is issued the lane starts no copy (the one
  // that had passed its check may finish), and the lane goes on afterwards.
  for (const bool d2h : {false, true}) {
    SimDevice sim(p, rng, 0, 1);
    SimBackground bg(kGranule, rate);
    TransferEngine engine(sim, ArbiterConfig{}, &bg);
    sim.attach(&engine);
    BackgroundLane& lane = engine.background();
    bg.lane = &lane;
    std::atomic<long> started{0};
    bg.on_copy = [&](size_t) {
      ++started;
      std::this_thread::sleep_for(std::chrono::microseconds(300));
    };
    lane.arm();
    BgJobs jobs(rng, bg, 12, kGranule, 30);
    lane.submit(jobs.jobs);
    while (started.load() < 3) std::this_thread::yield();
    long during = -1;
    const CustomCopy copy = [&](void*) {
      const long at = started.load();
      // The copy already running when the hold came finishes first (a 300 us sleep can take a timer tick or more on
      // Windows); then the lane's next copy meets the hold.
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (bg.copies.load() < at && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
      std::this_thread::sleep_for(std::chrono::milliseconds(6));  // ~20 copies' time
      during = started.load() - at;
    };
    const TransferToken t = d2h ? engine.submit_d2h({}, copy) : engine.run_now({}, copy);
    check(during >= 0 && during <= 1, d2h ? "submit_d2h: no restore copy starts while it is issued"
                                          : "run_now: no restore copy starts while it is issued");
    std::vector<RestoreDone> done;
    check(!lane.drain(false, &done) && done.size() == jobs.jobs.size(), "the restores complete after the hold");
    bool landed = true;
    for (size_t i = 0; i < jobs.jobs.size(); ++i) landed = landed && jobs.landed(i);
    check(landed && lane.telemetry().critical_waits.load() >= 1, "the restores waited behind the critical copy");
    engine.settle();
    check(engine.done(t), "the critical copy completed");
  }
}

// Random interleavings on the jittered device model (1x..10x op times, 10x stalls): copies outside the program on
// both lanes, each after random earlier tokens of either lane, before, between the steps of and after random passes,
// with syncs, waits, idle host time and failing copies among them.  Every copy starts after the copies it waits for
// ended, the passes run intact, no background chunk goes beside a critical copy, nothing deadlocks and no wait is on
// a token never recorded.
void out_of_program_random(int scale) {
  Rng rng(0xD15C0u);
  const int cases = 1500 * scale;
  long runs = 0, deadlocks = 0, missing = 0, stale = 0, final_bad = 0, unrecorded = 0, beside = 0, customs = 0,
       failed = 0, unfinished = 0;
  std::string first;
  for (int c = 0; c < cases; ++c) {
    GenPass g = random_pass(rng, false);
    const FenceCompileResult compiled = compile_fence_program(g.d);
    if (!compiled.ok || !verify_fence_program(compiled.program).ok) continue;
    const FenceProgram& p = compiled.program;
    ++runs;
    const ArbiterConfig config{};
    SimDevice sim(p, rng, 1, config.cpu_pool_slots);
    TransferEngine engine(sim, config);
    sim.attach(&engine);
    struct Issued {
      TransferToken token;
      size_t span;
      std::vector<size_t> after;  // indices into issued
    };
    std::vector<Issued> issued;
    auto custom = [&] {
      const bool d2h = chance(rng, 45);
      std::vector<size_t> after;
      std::vector<FenceRef> refs;
      const int n_after = issued.empty() ? 0 : pick(rng, 0, 3);
      for (int k = 0; k < n_after; ++k) {
        const size_t i = size_t(rng() % issued.size());
        after.push_back(i);
        refs.push_back(fence_ref(issued[i].token));
      }
      const bool fail = chance(rng, 4);
      const CustomCopy copy = [fail](void*) {
        if (fail) throw std::runtime_error("sim: a copy failed");
      };
      try {
        const TransferToken t = d2h ? engine.submit_d2h(refs, copy) : engine.run_now(refs, copy);
        issued.push_back({t, sim.custom_spans.size() - 1, std::move(after)});
      } catch (const std::runtime_error&) {
        if (!fail) throw;
        ++failed;
      }
    };
    auto between = [&] {
      const int n = pick(rng, 0, 3);
      for (int k = 0; k < n; ++k) custom();
      if (chance(rng, 20)) sim.idle(double(pick(rng, 1, 30)));
      if (!issued.empty() && chance(rng, 10)) engine.wait(fence_ref(issued[rng() % issued.size()].token));
      if (chance(rng, 5)) engine.sync(chance(rng, 50) ? FenceStream::kD2H : FenceStream::kH2DCritical);
    };
    bool dead = false;
    try {
      between();
      if (!engine.load_program(p)) throw std::runtime_error(engine.error());
      for (int s = 0; s < p.num_steps; ++s) {
        for (size_t o = 0; o < g.offer_ready.size(); ++o) {
          if (g.offer_ready[o] != s) continue;
          sim.land_offer(int(o));
          engine.register_external_offer(int(o));
        }
        engine.on_step_begin(s);
        between();
        engine.wait_critical_for_compute(s);
        sim.launch_compute(s);
        between();
        engine.on_step_end(s);
      }
      engine.finish_pass();
      between();
      engine.settle();
    } catch (const std::exception& e) {
      dead = true;
      ++deadlocks;
      if (first.empty()) first = g.shape + ": " + e.what();
    }
    if (dead) continue;
    sim.check_final();
    for (const Issued& is : issued) {
      customs++;
      if (!engine.done(is.token)) ++unfinished;
      const auto& span = sim.custom_spans[is.span];
      for (size_t a : is.after)
        if (span.first < sim.custom_spans[issued[a].span].second) {
          ++missing;
          if (first.empty()) first = g.shape + ": a copy started before a copy it waits for ended";
        }
    }
    stale += sim.stats.stale_reads;
    final_bad += sim.stats.final_mismatch;
    unrecorded += sim.stats.unrecorded_waits;
    beside += sim.stats.background_beside_custom;
    if (first.empty() && !sim.stats.first.empty()) first = g.shape + ": " + sim.stats.first;
  }
  std::printf("outside the program: %ld passes, %ld copies (%ld failed), %ld deadlocks, %ld missing waits, %ld stale "
              "reads, %ld final mismatches, %ld unrecorded waits, %ld background chunks beside a critical copy, %ld "
              "unfinished%s%s\n",
              runs, customs, failed, deadlocks, missing, stale, final_bad, unrecorded, beside, unfinished,
              first.empty() ? "" : "; first: ", first.c_str());
  check(runs >= cases / 2, "outside the program: most random passes compiled");
  check(customs > 10 * runs && failed > 0, "outside the program: copies on both lanes, some failing");
  check(deadlocks == 0, "outside the program: 0 deadlocks");
  check(missing == 0, "outside the program: 0 missing waits (every copy after the copies it waits for)");
  check(stale == 0 && final_bad == 0, "outside the program: the passes beside them run intact");
  check(unrecorded == 0, "outside the program: 0 waits on tokens never recorded");
  check(beside == 0, "outside the program: 0 background chunks beside a critical copy");
  check(unfinished == 0, "outside the program: settle completes every copy");
}

}  // namespace

int main(int argc, char** argv) {
  const int scale = argc > 1 ? std::max(1, std::atoi(argv[1])) : 1;
  try {
    cycles();
    arbiter_priorities();
    engine_api();
    step_fences();
    step_fences_timing();
    random_passes(scale);
    mutations();
    online_batches(scale);
    background_lane();
    background_across_passes();
    out_of_program_copies();
    out_of_program_random(scale);
  } catch (const std::exception& e) {
    std::printf("exception: %s\n", e.what());
    ++flyx::test::failures;
  }
  return flyx::test::finish("fence_program_test");
}
