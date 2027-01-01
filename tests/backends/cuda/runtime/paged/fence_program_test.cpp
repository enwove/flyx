// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A pass's copies as one fence program (backends/cuda/runtime/paged/fence_program.h) and TransferEngine
// (transfer_engine.h) on random inputs, without a GPU:
//   - every compiled program of 10,000+ random passes (pass-by-pass and layer-by-layer with 2, 4 and 8 slices a layer,
//     looped layers, tight arena reuse with pull_ahead 1..3, resident slots under the arena's top, write-backs under
//     later pulls) passes its cycle and issue-window checks, and an independent brute-force oracle finds every
//     read-after-write, write-after-read and write-after-write overlap of two ops ordered by the program's waits and
//     lane order: 0 missing fences; a wait dropped from a valid program is found (unless other edges imply it);
//   - deliberate cycles (cross-lane waits, random back edges into valid programs) are rejected, every one, with the
//     cycle named;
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
//     issued, a low-zone stop, cancel, a pageable restore yielding to staging, an error reported by drain, the
//     engine's own copies settling while restores still run;
//   - single copies (run_now on kH2DCritical, submit_d2h on kD2H: what TransferLanes issues for loads, binds, sparse
//     K/V, checkpoints, resident uploads and evictions): issued under CriticalHold, so no restore copy starts
//     meanwhile, after the tokens they name, no token taken by a copy that throws, order_after_background after a
//     drain; and 1,500+ random interleavings with online batches on the jittered stream model: 0 deadlocks, 0 missing
//     waits, 0 waits on tokens never recorded.
// No GPU.  An optional argument scales the number of random cases (default 1).
#include "backends/cuda/runtime/paged/fence_program.h"
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <algorithm>
#include <array>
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
#include <utility>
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
  const bool dense = chance(rng, 50);  // offsets anywhere in a small arena; otherwise a wrapping bump allocator
  g.shape = std::string(layer_by_layer ? "layer_by_layer x" + std::to_string(slices) : "pass_by_pass") +
            " loops " + std::to_string(loops) + " steps " + std::to_string(d.num_steps) + " pull_ahead " +
            std::to_string(d.pull_ahead) + (dense ? " dense" : " bump");
  const int n = d.num_steps;

  // Device bytes: the arena [0, A) and the pool's slots from P0, overlapping the arena's top.
  const size_t arena = size_t(pick(rng, 16, 64));
  const int objects = pick(rng, 1, 5);
  std::vector<std::pair<size_t, size_t>> slot(static_cast<size_t>(objects));
  size_t p0 = arena - size_t(pick(rng, 0, int(arena / 2)));
  for (int o = 0; o < objects; ++o) {
    slot[size_t(o)] = {p0, size_t(pick(rng, 2, 6))};
    p0 += slot[size_t(o)].second;
  }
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
      d.pieces.push_back(p);
    }
  }
  return g;
}

// ---- The independent oracle ---------------------------------------------------------------------------------------

// before(a, b): op a completes before op b starts, by the program's waits and lane order (transitively).  Bitsets over
// a topological order: O(V * E / 64).
class FenceReachability {
 public:
  explicit FenceReachability(const FenceProgram& p) : words_((p.ops.size() + 63) / 64) {
    const FenceVerifyResult v = verify_acyclic(p);
    if (!v.ok) throw std::logic_error("reachability of a cyclic program: " + v.error);
    bits_.assign(p.ops.size() * words_, 0);
    for (uint32_t b : v.order) {
      uint64_t* row = &bits_[size_t(b) * words_];
      for_each_fence_edge_into(p, b, [&](uint32_t a, int) {
        const uint64_t* arow = &bits_[size_t(a) * words_];
        for (size_t w = 0; w < words_; ++w) row[w] |= arow[w];
        row[a / 64] |= uint64_t(1) << (a % 64);
      });
    }
  }
  bool before(uint32_t a, uint32_t b) const { return (bits_[size_t(b) * words_ + a / 64] >> (a % 64) & 1u) != 0; }

 private:
  size_t words_ = 0;
  std::vector<uint64_t> bits_;
};

// The plan's sequential order, derived from the description alone (not from the compiled ops): every conflicting pair
// must be ordered in the program.
struct OracleOp {
  FenceOpKind kind;
  int source;
  int step;
  std::vector<FenceAccess> acc;
};

std::vector<OracleOp> oracle_ops(const PassDescription& d) {
  std::vector<OracleOp> out;
  auto dev = [](const PassPiece& p, bool w) { return FenceAccess{p.offset, p.offset + p.bytes, w}; };
  for (int s = 0; s < d.num_steps; ++s) {
    for (size_t i = 0; i < d.pieces.size(); ++i) {
      const PassPiece& p = d.pieces[i];
      if (p.kind == PassPieceKind::kPull && p.step == s && p.bytes)
        out.push_back({FenceOpKind::kPull, int(i), s, {dev(p, true)}});
    }
    OracleOp compute{FenceOpKind::kCompute, -1, s, {}};
    for (const PassPiece& p : d.pieces) {
      if (!p.bytes) continue;
      const int last = p.last_use < 0 ? p.step : p.last_use;
      switch (p.kind) {
        case PassPieceKind::kPull:
          if (p.step <= s && s <= last) compute.acc.push_back(dev(p, false));
          break;
        case PassPieceKind::kAllocate:
          if (p.step == s) compute.acc.push_back(dev(p, true));
          else if (p.step < s && s <= last) compute.acc.push_back(dev(p, false));
          break;
        case PassPieceKind::kWorkspace:
        case PassPieceKind::kWriteBack:
          if (p.step == s) compute.acc.push_back(dev(p, true));
          break;
        case PassPieceKind::kResident:
          if (p.step == s) compute.acc.push_back(dev(p, false));
          break;
      }
    }
    out.push_back(std::move(compute));
    for (size_t i = 0; i < d.pieces.size(); ++i) {
      const PassPiece& p = d.pieces[i];
      if (p.kind == PassPieceKind::kWriteBack && p.step == s && p.bytes)
        out.push_back({FenceOpKind::kWriteBack, int(i), s, {dev(p, false)}});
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
          if ((a.write || b.write) && a.lo < b.hi && b.lo < a.hi) {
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

// ---- 1. Random passes against the oracle ---------------------------------------------------------------------------

void random_passes(int scale) {
  Rng rng(0xF1A5C0DEu);
  const int cases = 10000 * scale;
  long compiled = 0, verified = 0, pairs = 0, missing = 0, unmapped = 0, waits = 0, ops = 0;
  std::string first;
  auto note = [&](const std::string& shape, const std::string& what) {
    if (first.empty()) first = shape + ": " + what;
  };
  for (int c = 0; c < cases; ++c) {
    const GenPass g = random_pass(rng, c % 100 == 99);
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
    const OracleResult orc = oracle_check(g.d, p, FenceReachability(p));
    if (!orc.mapped) ++unmapped;
    pairs += orc.pairs;
    missing += orc.missing;
    if (!orc.mapped || orc.missing) note(g.shape, orc.first);
  }
  std::printf(
      "random passes: %d generated, %ld compiled, %ld verified acyclic with consistent windows, %ld ops, %ld waits\n"
      "  oracle: %ld conflicting op pairs checked, %ld missing fences, %ld unmapped\n",
      cases, compiled, verified, ops, waits, pairs, missing, unmapped);
  if (!first.empty()) std::printf("  first problem: %s\n", first.c_str());
  check(compiled == cases, "every random pass compiles");
  check(verified == cases, "every compiled program is acyclic with consistent issue windows");
  check(cases >= 10000, "at least 10,000 random passes");
  check(pairs > 0 && missing == 0 && unmapped == 0, "the brute-force oracle finds every hazard ordered");
}

// The oracle is not vacuous: drop one wait, and it sees the hazard the wait ordered (unless other edges imply it).
void mutations() {
  Rng rng(0xBADFE11CEu);
  long dropped = 0, caught = 0;
  for (int c = 0; c < 1500; ++c) {
    const GenPass g = random_pass(rng, false);
    const FenceCompileResult cr = compile_fence_program(g.d);
    if (!cr.ok) continue;
    FenceProgram p = cr.program;
    std::vector<uint32_t> with_waits;
    for (uint32_t i = 0; i < p.ops.size(); ++i)
      if (!p.ops[i].waits.empty()) with_waits.push_back(i);
    if (with_waits.empty()) continue;
    auto& w = p.ops[with_waits[rng() % with_waits.size()]].waits;
    w.erase(w.begin() + std::ptrdiff_t(rng() % w.size()));
    ++dropped;
    caught += oracle_check(g.d, p, FenceReachability(p)).missing > 0;
  }
  std::printf("mutations: %ld waits dropped, %ld caught by the oracle (the rest implied by other edges)\n", dropped,
              caught);
  check(dropped > 1000 && caught > dropped / 10, "the oracle catches dropped waits");
}

// ---- 2. Cycles and refusals -----------------------------------------------------------------------------------------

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
  // Cross-lane waits: a write-back waits for a later pull, which (through compute) waits for the write-back.
  {
    PassDescription d;
    d.num_steps = 3;
    d.pieces.push_back({0, 0, 4, PassPieceKind::kWriteBack});
    d.pieces.push_back({2, 0, 4, PassPieceKind::kPull});
    const FenceProgram p = compile_or_die(d);
    const uint32_t wb = find_op(p, FenceOpKind::kWriteBack, 0);
    const uint32_t pull = find_op(p, FenceOpKind::kPull, 1);
    FenceProgram bad = p;
    bad.ops[wb].waits.push_back({FenceStream::kH2DCritical, bad.ops[pull].seq});
    const FenceVerifyResult v = verify_acyclic(bad);
    check(!v.ok && v.error.find("wait") != std::string::npos, "a cross-lane wait cycle is rejected");
    check(!v.cycle.empty(), "the cycle's ops are listed");
    // A wait on its own lane's later op.
    FenceProgram self = p;
    self.ops[self.index({FenceStream::kCompute, 1})].waits.push_back({FenceStream::kCompute, 3});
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
  long injected = 0, rejected = 0, named = 0;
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
        if (reach.before(b, a)) later.push_back(a);
      if (later.empty()) continue;
      const uint32_t a = later[rng() % later.size()];
      FenceProgram bad = p;
      bad.ops[b].waits.push_back({p.ops[a].stream, p.ops[a].seq});  // b waits for a, which already happens after b
      ++injected;
      const FenceVerifyResult v = verify_acyclic(bad);
      if (!v.ok) ++rejected;
      if (!v.ok && v.error.find("cycle (deadlock)") != std::string::npos && !v.cycle.empty()) ++named;
    }
  }
  std::printf("cycle injection: %ld wait back edges (%ld rejected), %ld named\n", injected, rejected, named);
  check(injected > 1000 && rejected == injected, "every injected wait cycle is rejected");
  check(named == injected, "every rejection names the cycle");
}

// A malformed description is refused with its reason, not thrown.
void refusals() {
  auto refused = [](int num_steps, int pull_ahead, const PassPiece& piece, const char* why) {
    PassDescription d;
    d.num_steps = num_steps;
    d.pull_ahead = pull_ahead;
    d.pieces.push_back(piece);
    const FenceCompileResult r = compile_fence_program(d);
    return !r.ok && r.error.find(why) != std::string::npos;
  };
  const PassPiece ok{0, 0, 4, PassPieceKind::kPull};
  check(refused(0, 1, ok, "at least one step"), "a pass of no steps is refused");
  check(refused(1, 0, ok, "pull_ahead"), "pull_ahead 0 is refused");
  check(refused(2, 1, {2, 0, 4, PassPieceKind::kPull}, "outside [0, 2)"), "a piece past the last step is refused");
  check(refused(2, 1, {1, ~size_t(0) - 2, 4, PassPieceKind::kPull}, "overflows"), "a wrapped range is refused");
  check(refused(2, 1, {1, 0, 4, PassPieceKind::kAllocate, 0}, "last_use"), "a last use before its step is refused");
}

// ---- 3. StepExecutor's fences from the program -------------------------------------------------------------------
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

constexpr int64_t kPoison = -7;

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
  std::vector<std::pair<double, double>> spans;  // [start, end] per copy, in enqueue order (-1: not yet)
  long corrupted = 0, unrecorded = 0, discarded = 0;
  std::string first;

  void copy(FenceStream s, Copy c) {
    copies_.push_back(std::move(c));
    spans.push_back({-1, -1});
    streams_[idx(s)].q.push_back({Item::kCopy, {}, copies_.size() - 1});
    advance();
  }
  // A copy of no words: it takes its time on the stream (a single copy whose order alone is checked).
  void mark(FenceStream s) { copy(s, {Space::kHost, Space::kHost, 0, 0, 0, {}}); }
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
  void enqueue_custom(FenceStream stream, const CustomCopy& work, FenceRef token) override {
    if (work) work(nullptr);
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
            spans[it.copy].first = now_;
            check_source(c, "start");
            for (size_t u = 0; u < c.n; ++u) cell(c.dst_space, c.dst + u) = kPoison;
            events_.push({now_ + duration(), seq_++, [this, s, it] {
                            const Copy& c2 = copies_[it.copy];
                            spans[it.copy].second = now_;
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
  auto work_left = [&] {
    return lanes.deferred_through(kH2d, {kH2d, ~uint32_t(0)}).valid() ||
           lanes.deferred_through(kD2h, {kD2h, ~uint32_t(0)}).valid();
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
      if (work_left()) {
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
  if (work_left()) {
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
  // The events the lane recorded, each with the bytes it had copied by then.
  std::vector<std::pair<void*, size_t>> marks() {
    std::lock_guard<std::mutex> lock(mu_);
    return marked_;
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
  void bg_mark(void* event) override {
    std::lock_guard<std::mutex> lock(mu_);
    marked_.emplace_back(event, bytes.load());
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
  std::vector<std::pair<void*, size_t>> marked_;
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
    // Two in flight: each is waited for by its own id, its event recorded behind its last byte and no later one's.
    lane.arm();
    void* const landed[2] = {reinterpret_cast<void*>(uintptr_t(0x61)), reinterpret_cast<void*>(uintptr_t(0x62))};
    const size_t before = sim.bytes.load();
    uint64_t ids[2];
    for (size_t i : {size_t(0), size_t(1)}) {
      RestoreJob job = ring.jobs[i];
      job.ticket = {};
      job.issued = landed[i];
      ids[i] = lane.submit({job});
    }
    for (size_t i : {size_t(0), size_t(1)}) {
      check(ids[i] != 0 && !lane.wait_issued(ids[i]), "background lane: wait_issued returns once its copy is issued");
      const auto marks = sim.marks();
      check(marks.size() > i && marks[i].first == landed[i], "background lane: with its event recorded");
    }
    const auto marks = sim.marks();
    check(marks.size() == 2 && marks[0].second == before + ring.jobs[0].bytes &&
              marks[1].second == before + ring.jobs[0].bytes + ring.jobs[1].bytes,
          "background lane: a copy's event follows its bytes and no later copy's");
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
      check(sim.copies.load() == 0, "background lane: nothing copied under a critical hold");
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
      if (++copies == 3)
        while (!lane.low_zone_stopped()) std::this_thread::yield();  // still copying when the cancel comes
    };
    BgJobs jobs(rng, sim, 20, kGranule, 30);
    lane.submit(jobs.jobs);
    while (copies.load() < 3) std::this_thread::yield();
    lane.cancel();
    check(sim.copies.load() == copies.load(), "background lane: cancel waits for the copy in progress");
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

// The engine's own copies beside restores that outlive them: settle completes the copies while the lane still runs (the
// next phase drains it), and run_now holds the lane back while it issues.
void background_beside_engine() {
  Rng rng(0xC0FFu);
  constexpr size_t kGranule = 4096;
  BatchSim dev(rng, 0, 0, true);
  SimBackground bg(kGranule, double(kGranule) * 5.0 + 100.0);
  TransferEngine engine(dev, &bg);
  BackgroundLane& lane = engine.background();
  bg.lane = &lane;
  check(lane.available(), "engine: the background lane has its device");
  lane.arm();
  std::atomic<bool> release{false};
  std::atomic<int> started{0};
  bg.on_copy = [&](size_t) {
    if (++started == 2)
      while (!release.load()) std::this_thread::yield();  // a slow restore: still copying when settle returns
  };
  BgJobs jobs(rng, bg, 5, kGranule, 30);
  lane.submit(jobs.jobs);
  while (started.load() < 2) std::this_thread::yield();
  int ran = 0;
  const FenceRef up = engine.run_now({}, [&](void*) {
    dev.mark(FenceStream::kH2DCritical);
    ++ran;
    if (!lane.critical_held()) ++ran;  // run_now issues under a critical hold
  });
  check(ran == 1, "engine: run_now issues its copy under a critical hold");
  engine.settle();
  check(engine.done(up) && bg.copies.load() == 1, "engine: settle does not wait for the background lane");
  release = true;
  std::vector<RestoreDone> done;
  check(!lane.drain(true, &done) && done.size() == jobs.jobs.size(), "engine: the next phase drains the restores");
  bool landed = true;
  for (size_t i = 0; i < jobs.jobs.size(); ++i) landed = landed && jobs.landed(i);
  check(landed, "engine: the restores landed");
}

// ---- Single copies ------------------------------------------------------------------------------------------------
// run_now (kH2DCritical) and submit_d2h (kD2H): what TransferLanes issues for loads, binds, sparse K/V, checkpoints,
// resident uploads and evictions (cuda_transfer_backend.h).  Each issues under CriticalHold, after its tokens, and
// takes the next token of its lane only once its copy is enqueued.

void single_copies() {
  Rng rng(0x0C0Fu);
  constexpr size_t kGranule = 4096;
  constexpr FenceStream kH2d = FenceStream::kH2DCritical, kD2h = FenceStream::kD2H;
  const double rate = double(kGranule) * 5.0 + 100.0;
  // Lanes, holds and order: an H2D, then a D2H after it.
  {
    BatchSim sim(rng, 0, 0, true);
    SimBackground bg(kGranule, rate);
    TransferEngine engine(sim, &bg);
    const BackgroundLane& lane = engine.background();
    bool held_up = false, held_down = false;
    const FenceRef up = engine.run_now({}, [&](void*) {
      held_up = lane.critical_held();
      sim.mark(kH2d);
    });
    const FenceRef down = engine.submit_d2h({up}, [&](void*) {
      held_down = lane.critical_held();
      sim.mark(kD2h);
    });
    check(up.valid() && up.stream == kH2d && down.valid() && down.stream == kD2h,
          "single copies: run_now on kH2DCritical, submit_d2h on kD2H");
    check(held_up && held_down && !lane.critical_held(), "single copies: each issues under a critical hold");
    engine.settle();
    check(engine.done(up) && engine.done(down), "single copies: settle completes both lanes");
    check(sim.spans.size() == 2 && sim.spans[1].first >= sim.spans[0].second,
          "single copies: a D2H after an H2D's token starts after it ended");
    check(sim.unrecorded == 0 && engine.stats().custom_ops == 2, "single copies: no stray waits");
  }
  // A copy that throws takes no token and leaves no hold: the next copy's token follows the last one.
  for (const bool d2h : {false, true}) {
    BatchSim sim(rng, 0, 0, true);
    SimBackground bg(kGranule, rate);
    TransferEngine engine(sim, &bg);
    auto issue = [&](const std::vector<FenceRef>& after, const CustomCopy& copy) {
      return d2h ? engine.submit_d2h(after, copy) : engine.run_now(after, copy);
    };
    const CustomCopy copy = [&](void*) { sim.mark(d2h ? kD2h : kH2d); };
    const FenceRef a = issue({}, copy);
    bool threw = false;
    try {
      (void)issue({a}, [](void*) { throw std::runtime_error("sim: a copy failed"); });
    } catch (const std::runtime_error&) {
      threw = true;
    }
    const FenceRef b = issue({a}, copy);
    check(threw && b.seq == a.seq + 1 && !engine.background().critical_held(),
          d2h ? "submit_d2h: a copy that throws takes no token and no hold"
              : "run_now: a copy that throws takes no token and no hold");
    engine.settle();
    check(engine.done(b) && sim.unrecorded == 0 && engine.stats().custom_ops == 2,
          "single copies: after a failed copy the lane settles (no wait on a token never recorded)");
  }
  // An online batch on a lane with single copies still in flight takes the lane's next token; its completion covers
  // them and runs its deferred work.
  {
    BatchSim sim(rng, 16, 16, true);
    TransferEngine engine(sim);
    std::vector<FenceRef> before;
    for (int i = 0; i < 4; ++i)
      before.push_back(i % 2 ? engine.submit_d2h({}, [&](void*) { sim.mark(kD2h); })
                             : engine.run_now({}, [&](void*) { sim.mark(kH2d); }));
    bool open = false;
    for (const FenceRef& t : before) open = open || !engine.done(t);
    check(open, "single copies: still in flight when the batch is issued");
    engine.order_batch(kH2d, {{0, 4, true}});
    const FenceRef batch = engine.close_batch(kH2d, {{0, 4, true}});
    bool freed = false;
    engine.defer(batch, [&] { freed = true; });
    check(batch.seq == before[2].seq + 1 && !freed, "a batch takes the token after its lane's single copies");
    engine.wait(batch);
    check(freed && engine.done(before[0]) && engine.done(before[2]),
          "a batch's completion covers the copies before it");
    engine.settle();
    check(engine.done(before[1]) && engine.done(before[3]) && sim.unrecorded == 0,
          "single copies: settle completes the other lane's");
    bool refused = false;
    try {
      engine.wait({kH2d, batch.seq + 5});
    } catch (const std::logic_error&) {
      refused = true;
    }
    check(refused, "a wait for a token never issued is refused");
  }
  // order_after_background: nothing to order before the lane ran; after a drain, ordered after all its copies.
  {
    BatchSim sim(rng, 0, 0, true);
    SimBackground bg(kGranule, rate);
    TransferEngine engine(sim, &bg);
    BackgroundLane& lane = engine.background();
    engine.order_after_background(kH2d);
    check(bg.order_afters.load() == 0, "order_after_background: a lane that never ran orders nothing");
    lane.arm();
    BgJobs jobs(rng, bg, 6, kGranule, 8);
    lane.submit(jobs.jobs);
    std::vector<RestoreDone> done;
    check(!lane.drain(false, &done) && done.size() == jobs.jobs.size(), "order_after_background: the lane drained");
    engine.order_after_background(kH2d);
    check(bg.order_afters.load() == 1 && bg.order_waiter.load() == int(kH2d) &&
              bg.copies_at_order.load() == bg.copies.load() && bg.copies.load() > 0,
          "order_after_background: after a drain, the critical lane follows every copy the lane made");
    TransferEngine bare(sim);
    bare.order_after_background(kD2h);  // no background device: nothing to order
    check(!bare.background().available(), "order_after_background: a no-op without a background device");
  }
  // Critical copies preempt restores: while a run_now or submit_d2h copy is issued the lane starts no copy (the one
  // that had passed its check may finish), and the lane goes on afterwards.
  for (const bool d2h : {false, true}) {
    BatchSim sim(rng, 0, 0, false);
    SimBackground bg(kGranule, rate);
    TransferEngine engine(sim, &bg);
    BackgroundLane& lane = engine.background();
    bg.lane = &lane;
    std::atomic<long> started{0};
    std::atomic<bool> critical{false};
    bg.on_copy = [&](size_t) {
      if (++started == 3)
        while (!critical.load()) std::this_thread::yield();  // still copying when the critical copy comes
      std::this_thread::sleep_for(std::chrono::microseconds(300));
    };
    lane.arm();
    BgJobs jobs(rng, bg, 12, kGranule, 30);
    lane.submit(jobs.jobs);
    while (started.load() < 3) std::this_thread::yield();
    long during = -1;
    const CustomCopy copy = [&](void*) {
      const long at = started.load();
      critical = true;
      // The copy already running when the hold came finishes first, then the lane's next copy meets the hold, however
      // late a busy machine runs the lane's thread; then ~20 copies' time.
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (lane.telemetry().critical_waits.load() < 1 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
      std::this_thread::sleep_for(std::chrono::milliseconds(6));
      during = started.load() - at;
    };
    const FenceRef t = d2h ? engine.submit_d2h({}, copy) : engine.run_now({}, copy);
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

// Random interleavings on the jittered stream model (1x..10x copy times, 10x stalls): single copies on both lanes,
// each after random earlier tokens of either lane, among online batches over overlapping ranges, with pumps, syncs,
// waits, idle host time and failing copies.  Every copy starts after the copies it waits for ended, the batches read
// their issue order's values and run their deferred work, nothing deadlocks and no wait is on a token never recorded.
void single_copies_random(int scale) {
  Rng rng(0xD15C0u);
  constexpr size_t kDev = 64, kHost = 128;  // host: [0, 64) the restores' sources, [64, 128) the evictions' copies
  constexpr FenceStream kH2d = FenceStream::kH2DCritical, kD2h = FenceStream::kD2H;
  const int cases = 1500 * scale;
  long deadlocks = 0, missing = 0, corrupted = 0, unrecorded = 0, singles = 0, batches = 0, failed = 0, unfinished = 0,
       lost_work = 0;
  std::string first;
  auto note = [&](const std::string& what) {
    if (first.empty()) first = what;
  };
  for (int c = 0; c < cases; ++c) {
    BatchSim sim(rng, kDev, kHost, true);
    for (size_t u = 0; u < kHost; ++u) sim.host[u] = 1'000'000 + int64_t(u);
    std::vector<int64_t> ref = sim.dev;  // the device's words in the issue order
    TransferEngine engine(sim);
    struct Issued {
      FenceRef token;
      size_t span;
      std::vector<size_t> after;  // indices into issued
    };
    std::vector<Issued> issued;
    long deferred = 0, ran = 0;
    auto single = [&] {
      const bool d2h = chance(rng, 45);
      std::vector<size_t> after;
      std::vector<FenceRef> refs;
      for (int k = issued.empty() ? 0 : pick(rng, 0, 3); k-- > 0;) {
        after.push_back(size_t(rng() % issued.size()));
        refs.push_back(issued[after.back()].token);
      }
      const bool fail = chance(rng, 4);
      const CustomCopy copy = [&sim, d2h, fail](void*) {
        if (fail) throw std::runtime_error("sim: a copy failed");
        sim.mark(d2h ? FenceStream::kD2H : FenceStream::kH2DCritical);
      };
      try {
        const FenceRef t = d2h ? engine.submit_d2h(refs, copy) : engine.run_now(refs, copy);
        issued.push_back({t, sim.spans.size() - 1, std::move(after)});
        ++singles;
      } catch (const std::runtime_error&) {
        if (!fail) throw;
        ++failed;
      }
    };
    auto batch = [&] {
      const bool d2h = chance(rng, 50);
      const FenceStream lane = d2h ? kD2h : kH2d;
      const size_t n = size_t(pick(rng, 1, 16)), lo = size_t(pick(rng, 0, int(kDev - n)));
      const std::vector<ArenaAccess> acc = {{lo, n, !d2h}};
      engine.order_batch(lane, acc);
      size_t src = 0;
      if (!d2h) {
        src = size_t(pick(rng, 0, int(kDev - n)));
        for (size_t u = 0; u < n; ++u) ref[lo + u] = 1'000'000 + int64_t(src + u);
      }
      std::vector<int64_t> want(ref.begin() + std::ptrdiff_t(lo), ref.begin() + std::ptrdiff_t(lo + n));
      if (d2h) {
        sim.copy(lane, {BatchSim::Space::kDev, BatchSim::Space::kHost, lo, kDev + lo, n, std::move(want)});
      } else {
        sim.copy(lane, {BatchSim::Space::kHost, BatchSim::Space::kDev, src, lo, n, std::move(want)});
      }
      const FenceRef t = engine.close_batch(lane, acc);
      issued.push_back({t, sim.spans.size() - 1, {}});
      ++batches;
      if (chance(rng, 50)) {
        ++deferred;
        engine.defer(t, [&ran] { ++ran; });
      }
    };
    try {
      for (int op = pick(rng, 5, 40); op-- > 0;) {
        if (chance(rng, 65)) single();
        else batch();
        if (chance(rng, 20)) engine.pump();
        if (chance(rng, 20)) sim.idle(double(pick(rng, 1, 30)));
        if (!issued.empty() && chance(rng, 10)) engine.wait(issued[rng() % issued.size()].token);
        if (chance(rng, 5)) engine.sync(chance(rng, 50) ? kD2h : kH2d);
      }
      engine.settle();
    } catch (const std::exception& e) {
      ++deadlocks;
      note(e.what());
      continue;
    }
    for (const Issued& is : issued) {
      if (!engine.done(is.token)) ++unfinished;
      for (size_t a : is.after)
        if (sim.spans[is.span].first < sim.spans[issued[a].span].second) {
          ++missing;
          note("a copy started before a copy it waits for ended");
        }
    }
    if (ran != deferred) ++lost_work;
    corrupted += sim.corrupted + (sim.dev != ref);
    unrecorded += sim.unrecorded;
    if (!sim.first.empty()) note(sim.first);
  }
  std::printf("single copies: %d cases, %ld copies (%ld failed) among %ld batches, %ld deadlocks, %ld missing waits, "
              "%ld corrupted words, %ld unrecorded waits, %ld unfinished, %ld cases with deferred work lost%s%s\n",
              cases, singles, failed, batches, deadlocks, missing, corrupted, unrecorded, unfinished, lost_work,
              first.empty() ? "" : "; first: ", first.c_str());
  check(singles > 10 * cases && batches > 5 * cases && failed > 0, "single copies: many among batches, some failing");
  check(deadlocks == 0, "single copies: 0 deadlocks");
  check(missing == 0, "single copies: 0 missing waits (every copy after the copies it waits for)");
  check(corrupted == 0 && lost_work == 0, "single copies: the batches beside them run intact");
  check(unrecorded == 0, "single copies: 0 waits on tokens never recorded");
  check(unfinished == 0, "single copies: settle completes every copy");
}

}  // namespace

int main(int argc, char** argv) {
  const int scale = argc > 1 ? std::max(1, std::atoi(argv[1])) : 1;
  try {
    cycles();
    refusals();
    step_fences();
    step_fences_timing();
    random_passes(scale);
    mutations();
    online_batches(scale);
    background_lane();
    background_beside_engine();
    single_copies();
    single_copies_random(scale);
  } catch (const std::exception& e) {
    std::printf("exception: %s\n", e.what());
    ++flyx::test::failures;
  }
  return flyx::test::finish("fence_program_test");
}
