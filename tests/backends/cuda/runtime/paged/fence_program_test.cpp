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
//   - the checks are not vacuous: a wait dropped from a valid program is found by the oracle (unless other edges imply
//     it) and, run on the device model, shows up as stale reads or overwrites.
// No GPU.  An optional argument scales the number of random passes (default 1).
#include "backends/cuda/runtime/paged/fence_program.h"
#include "backends/cuda/runtime/paged/transfer_arbiter.h"
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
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
  } catch (const std::exception& e) {
    std::printf("exception: %s\n", e.what());
    ++flyx::test::failures;
  }
  return flyx::test::finish("fence_program_test");
}
