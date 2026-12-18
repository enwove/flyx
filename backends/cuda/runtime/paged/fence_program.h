// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A pass's transfers as one bind-time fence program, in plain C++ (no CUDA; tested without a GPU:
// tests/backends/cuda/runtime/paged/fence_program_test.cpp).
//
// Six strict-FIFO transfer lanes (the lanes core/plan/formula/time.cpp prices, with the host-to-device lane split in a
// critical and a background one and the CPU work split in staging and draining) plus the compute stream:
//
//   kDisk          file reads into pageable buffers               host
//   kCpuStage      pageable -> pinned staging ring copies          host
//   kH2DCritical   pulls a step's compute reads                    GPU (copy_stream)
//   kH2DBackground the tail-of-pass decode restores               GPU (tail_stream; chunked, paced)
//   kD2H           write-backs and evictions of clobbered slots    GPU (d2h_stream)
//   kCpuDrain      pinned bounce -> pageable host copies           host
//
// A lane runs its ops one at a time in its order, never reordered; a wait on (lane, seq) therefore covers every earlier
// op of the lane.  compile_fence_program turns a step-indexed pass description (the pieces of ABI 131's
// flyx_res_pass_plan: pulls, allocations, workspaces, write-backs, resident reads, clobbers, tail restores, external
// prefetch offers) into ops and the waits between them:
//
// - Semantic order.  The plan's meaning is one sequential order of accesses: for each step s, the evictions whose
//   first write is s, the pulls (and their disk reads and stages) and offers s reads, compute(s), its write-backs, then
//   the tail restores released at s.  Every read-after-write, write-after-read and write-after-write overlap of byte
//   ranges (device arena bytes; host copies of objects, staged buffers) between two ops is a hazard: the later op in
//   semantic order may start only after the earlier one completed.
// - Issue windows.  Ops are issued (enqueued, or started for host lanes) at step boundaries: window 2s opens at
//   on_step_begin(s), 2s+1 at on_step_end(s).  An op's preferred window is as early as the plan wants it (pull_ahead,
//   stage_ahead), raised to what its dependencies allow and lowered to what its dependents need (priority inheritance
//   of issue time: nothing a step's compute waits for is issued after that step's begin).  An op may be issued only
//   once every GPU op it waits for was issued (a wait on an event not yet recorded would be a silent no-op) and every
//   host op it waits for completed.
// - Lanes.  Each lane holds its ops in (window, semantic) order; every edge then goes forward in that order, so the
//   graph of waits, lane FIFO edges and staging-ring capacity edges is acyclic by construction (verify_acyclic checks
//   it anyway, with Kahn's algorithm, before a pass runs).
// - Waits.  Per op, at most one wait per other stream: the latest op of that stream it depends on (intra-lane FIFO
//   pruning; never across lanes).  A dependency on the op's own lane is implied by the lane's order.
// - Criticality.  Pulls and compute are critical, and so is every op they transitively depend on (an eviction whose
//   first write is a pull, a tail restore a later pull overwrites): the arbiter never defers those behind background
//   work.
#pragma once

#include "backends/cuda/runtime/paged/transfer_schedule.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

// ---- Lanes, streams, tokens ---------------------------------------------------------------------------------------

enum class TransferLane : uint8_t { kDisk = 0, kCpuStage, kH2DCritical, kH2DBackground, kD2H, kCpuDrain, kCount };
inline constexpr size_t kTransferLaneCount = size_t(TransferLane::kCount);

// A completion: op `seq` (1-based, monotonic within `lane`) and with it every earlier op of the lane.
struct TransferToken {
  TransferLane lane = TransferLane::kCount;
  uint32_t seq = 0;  // 0 = none (already ready)
  bool valid() const { return lane != TransferLane::kCount && seq > 0; }
};

// The fence graph's streams: the six lanes, the compute stream (seq = step + 1) and external prefetch offers
// (seq = offer + 1; registered by their owner, not a FIFO).
enum class FenceStream : uint8_t {
  kDisk = 0, kCpuStage, kH2DCritical, kH2DBackground, kD2H, kCpuDrain, kCompute, kExternal, kCount
};
inline constexpr size_t kFenceStreamCount = size_t(FenceStream::kCount);

constexpr FenceStream stream_of(TransferLane lane) { return FenceStream(uint8_t(lane)); }
constexpr bool stream_is_lane(FenceStream s) { return uint8_t(s) < kTransferLaneCount; }
constexpr TransferLane lane_of(FenceStream s) { return stream_is_lane(s) ? TransferLane(uint8_t(s)) : TransferLane::kCount; }
// Host streams complete on the CPU (a GPU op waits for their completion before it is issued); the others are GPU
// streams (a GPU op waits for them with an event wait once they were issued).
constexpr bool stream_on_host(FenceStream s) {
  return s == FenceStream::kDisk || s == FenceStream::kCpuStage || s == FenceStream::kCpuDrain ||
         s == FenceStream::kExternal;
}
constexpr bool stream_is_fifo(FenceStream s) { return s != FenceStream::kExternal && s != FenceStream::kCount; }

inline const char* stream_name(FenceStream s) {
  switch (s) {
    case FenceStream::kDisk: return "disk";
    case FenceStream::kCpuStage: return "cpu_stage";
    case FenceStream::kH2DCritical: return "h2d_critical";
    case FenceStream::kH2DBackground: return "h2d_background";
    case FenceStream::kD2H: return "d2h";
    case FenceStream::kCpuDrain: return "cpu_drain";
    case FenceStream::kCompute: return "compute";
    case FenceStream::kExternal: return "external";
    default: return "none";
  }
}

struct FenceRef {
  FenceStream stream = FenceStream::kCount;
  uint32_t seq = 0;
  bool valid() const { return stream != FenceStream::kCount && seq > 0; }
  friend bool operator==(const FenceRef& a, const FenceRef& b) { return a.stream == b.stream && a.seq == b.seq; }
};

inline FenceRef fence_ref(TransferToken t) { return t.valid() ? FenceRef{stream_of(t.lane), t.seq} : FenceRef{}; }

// ---- The pass description (step-indexed, as ABI 131's flyx_res_pass_plan) ----------------------------------------

enum class PassPieceKind : uint8_t {
  kPull,       // H2D into [offset, offset+bytes) before compute(step); compute(step..last_use) read it
  kAllocate,   // compute(step) writes it; compute(step+1..last_use) read it
  kWriteBack,  // compute(step) writes it (unless !compute_writes), then a D2H reads it
  kWorkspace,  // compute(step) reads and writes it
  kResident,   // compute(step) reads it (a resident slot, or an arena range released at `step`)
};

enum class PullSource : uint8_t {
  kPinned,         // a pinned host span: H2D directly
  kPageable,       // a pageable span: a CPU stage into the pinned staging ring first
  kDisk,           // a file range: a disk read into a pageable buffer, a stage, then the H2D
  kExternalOffer,  // a PrefetchOffer already issued by its owner: no copy, a wait for its registration
};

struct PassPiece {
  int step = 0;
  size_t offset = 0;  // device bytes (one space for the streaming arena and the pool's slots)
  size_t bytes = 0;
  PassPieceKind kind = PassPieceKind::kPull;
  int last_use = -1;                  // kPull / kAllocate: the last step whose compute reads it (-1: `step`)
  PullSource source = PullSource::kPinned;  // kPull only
  int offer = -1;                     // kExternalOffer: the offer's index (< PassDescription::num_offers)
  bool compute_writes = true;         // kWriteBack: compute(step) produces it
};

// A pool slot the pass overwrites (flyx_res_clobber with its slot range).  An eviction (evict) copies the slot to the
// object's host copy before the first write: pinned straight into it, pageable through a pinned bounce and a drain.
struct PassClobber {
  int object = -1;
  int first_write_step = 0;
  size_t offset = 0, bytes = 0;
  bool evict = true;
  bool pageable = false;
};

// A decode slot preloaded once the pass released it (the tail preload): an H2D from the object's host copy after
// compute(release_step); a pageable host copy is first copied by the CPU into a pinned bounce (the restore's host
// phase).
struct PassTailRestore {
  int object = -1;
  int release_step = 0;
  size_t offset = 0, bytes = 0;
  bool pageable = false;
};

struct PassDescription {
  int num_steps = 0;
  int pull_ahead = 1;   // a pull for step s is issued at step s - pull_ahead
  int stage_ahead = 0;  // its stage stage_ahead steps earlier
  int ring_slots = 0;   // pinned staging ring slots (0: unbounded)
  int num_offers = 0;
  std::vector<PassPiece> pieces;
  std::vector<PassClobber> clobbers;
  std::vector<PassTailRestore> tails;
};

// ---- The program --------------------------------------------------------------------------------------------------

enum class FenceOpKind : uint8_t { kDiskRead, kStage, kPull, kOffer, kCompute, kWriteBack, kEvict, kDrain, kTailRestore };

inline const char* op_kind_name(FenceOpKind k) {
  switch (k) {
    case FenceOpKind::kDiskRead: return "disk_read";
    case FenceOpKind::kStage: return "stage";
    case FenceOpKind::kPull: return "pull";
    case FenceOpKind::kOffer: return "offer";
    case FenceOpKind::kCompute: return "compute";
    case FenceOpKind::kWriteBack: return "write_back";
    case FenceOpKind::kEvict: return "evict";
    case FenceOpKind::kDrain: return "drain";
    case FenceOpKind::kTailRestore: return "tail_restore";
  }
  return "?";
}

enum class AccessSpace : uint8_t { kDevice, kHost };

// Host keys: an object's host copy is `object`; private buffers (a disk read's pageable buffer, a staged copy, an
// eviction's bounce) sit above every object id.
inline constexpr size_t kHostStagedBase = size_t(1) << 40;   // + staged use index (the staged copy of one pull)
inline constexpr size_t kHostPrivateBase = size_t(1) << 41;  // + private buffer index

struct FenceAccess {
  AccessSpace space = AccessSpace::kDevice;
  size_t lo = 0, hi = 0;
  bool write = false;
};

struct FenceOp {
  FenceOpKind kind = FenceOpKind::kCompute;
  FenceStream stream = FenceStream::kCount;
  uint32_t seq = 0;      // 1-based position in its stream
  uint32_t sem = 0;      // position in the semantic order
  int step = -1;         // pull/offer/stage/disk: the step it is for; compute/write_back: its step; evict: first write;
                         // tail restore: release step
  int window = 0;        // the issue window (2s: on_step_begin(s), 2s+1: on_step_end(s))
  bool critical = false;
  int source = -1;       // index into pieces / clobbers / tails (compute: -1)
  size_t bytes = 0;      // bytes moved (copies), for chunking
  bool host_phase = false;  // a tail restore from a pageable host copy: a CPU copy before its H2D
  int ring_slot = -1;    // staging ring slot written (stage, disk-sourced stage) or read (pull)
  std::vector<FenceAccess> accesses;
  std::vector<uint32_t> deps;  // every op it must follow (hazards), before pruning
  std::vector<FenceRef> waits;  // at most one per other stream: the latest op of that stream it depends on
  FenceRef ring_wait;           // the op that last read the ring slot this op writes (staging-ring capacity)
};

struct FenceProgram {
  int num_steps = 0;
  int ring_slots = 0;
  int num_offers = 0;
  std::vector<FenceOp> ops;  // in semantic order
  std::array<std::vector<uint32_t>, kFenceStreamCount> stream_ops;  // op indices in stream order: [seq - 1]
  std::vector<uint32_t> compute_op;  // step -> op index

  uint32_t index(FenceRef r) const { return stream_ops[size_t(r.stream)][r.seq - 1]; }
  const FenceOp& at(FenceRef r) const { return ops[index(r)]; }
  FenceRef ref(uint32_t op) const { return {ops[op].stream, ops[op].seq}; }
  size_t wait_count() const {
    size_t n = 0;
    for (const FenceOp& op : ops) n += op.waits.size() + (op.ring_wait.valid() ? 1u : 0u);
    return n;
  }
};

inline std::string describe_op(const FenceProgram& p, uint32_t i) {
  const FenceOp& op = p.ops[i];
  return std::string(stream_name(op.stream)) + "#" + std::to_string(op.seq) + " (" + op_kind_name(op.kind) +
         " step " + std::to_string(op.step) + ")";
}

struct FenceCompileResult {
  bool ok = false;
  std::string error;
  FenceProgram program;
};

namespace fence_detail {

// Who touched each byte last: the latest writer and the readers since.  Compute readers keep only the latest (the
// compute stream runs in step order, which is semantic order).
class AccessMap {
 public:
  // The ops a new access must follow, then the access recorded.
  void access(size_t lo, size_t hi, bool write, uint32_t op, bool compute_reader, const std::vector<FenceOp>& ops,
              std::vector<uint32_t>& deps) {
    if (lo >= hi) return;
    split(lo);
    split(hi);
    auto it = segs_.lower_bound(lo);
    size_t at = lo;
    // Fill gaps so every byte of [lo, hi) is one segment.
    while (at < hi) {
      if (it == segs_.end() || it->first > at) {
        const size_t end = it == segs_.end() ? hi : std::min(hi, it->first);
        it = segs_.emplace_hint(it, at, Seg{end, kNone, {}});
      }
      Seg& s = it->second;
      if (s.writer != kNone && s.writer != op) deps.push_back(s.writer);
      if (write) {
        for (uint32_t r : s.readers)
          if (r != op) deps.push_back(r);
        s.readers.clear();
        s.writer = op;
      } else if (s.writer != op) {
        if (compute_reader) {
          s.readers.erase(std::remove_if(s.readers.begin(), s.readers.end(),
                                         [&](uint32_t r) { return ops[r].stream == FenceStream::kCompute; }),
                          s.readers.end());
        }
        if (s.readers.empty() || s.readers.back() != op) s.readers.push_back(op);
      }
      at = s.hi;
      ++it;
    }
  }

 private:
  static constexpr uint32_t kNone = ~uint32_t(0);
  struct Seg {
    size_t hi = 0;
    uint32_t writer = kNone;
    std::vector<uint32_t> readers;
  };
  void split(size_t at) {
    auto it = segs_.upper_bound(at);
    if (it == segs_.begin()) return;
    --it;
    if (it->first < at && at < it->second.hi) {
      Seg tail = it->second;
      it->second.hi = at;
      segs_.emplace(at, std::move(tail));
    }
  }
  std::map<size_t, Seg> segs_;
};

inline bool fail(FenceCompileResult& r, std::string why) {
  r.ok = false;
  r.error = std::move(why);
  return false;
}

}  // namespace fence_detail

// ---- The compiler -------------------------------------------------------------------------------------------------

inline FenceCompileResult compile_fence_program(const PassDescription& d) {
  using fence_detail::fail;
  FenceCompileResult result;
  FenceProgram& p = result.program;
  const int n = d.num_steps;
  p.num_steps = n;
  p.ring_slots = d.ring_slots;
  p.num_offers = d.num_offers;
  if (n <= 0) {
    fail(result, "fence program: a pass needs at least one step");
    return result;
  }
  if (d.pull_ahead < 1 || d.stage_ahead < 0 || d.ring_slots < 0 || d.num_offers < 0) {
    fail(result, "fence program: pull_ahead >= 1, stage_ahead >= 0, ring_slots >= 0, num_offers >= 0");
    return result;
  }

  // Validate and bucket the description by step.
  const size_t steps = static_cast<size_t>(n);
  std::vector<std::vector<int>> pulls_at(steps), clobbers_at(steps), tails_at(steps);
  std::vector<std::vector<int>> computes_read(steps), computes_write(steps), writebacks_at(steps);
  std::vector<char> offer_used(static_cast<size_t>(d.num_offers), 0);
  for (size_t i = 0; i < d.pieces.size(); ++i) {
    const PassPiece& pc = d.pieces[i];
    const std::string where = "fence program: piece " + std::to_string(i);
    if (pc.step < 0 || pc.step >= n) {
      fail(result, where + " has step " + std::to_string(pc.step) + " outside [0, " + std::to_string(n) + ")");
      return result;
    }
    if (pc.bytes > std::numeric_limits<size_t>::max() - pc.offset) {
      fail(result, where + " overflows the address space");
      return result;
    }
    const int last = pc.last_use < 0 ? pc.step : pc.last_use;
    if ((pc.kind == PassPieceKind::kPull || pc.kind == PassPieceKind::kAllocate) && (last < pc.step || last >= n)) {
      fail(result, where + " has last_use " + std::to_string(pc.last_use) + " outside [step, num_steps)");
      return result;
    }
    if (!pc.bytes) continue;
    switch (pc.kind) {
      case PassPieceKind::kPull:
        if (pc.source == PullSource::kExternalOffer) {
          if (pc.offer < 0 || pc.offer >= d.num_offers || offer_used[size_t(pc.offer)]) {
            fail(result, where + " names offer " + std::to_string(pc.offer) + " (missing or used twice)");
            return result;
          }
          offer_used[size_t(pc.offer)] = 1;
        }
        pulls_at[size_t(pc.step)].push_back(int(i));
        for (int s = pc.step; s <= last; ++s) computes_read[size_t(s)].push_back(int(i));
        break;
      case PassPieceKind::kAllocate:
        computes_write[size_t(pc.step)].push_back(int(i));
        for (int s = pc.step + 1; s <= last; ++s) computes_read[size_t(s)].push_back(int(i));
        break;
      case PassPieceKind::kWriteBack:
        if (pc.compute_writes) computes_write[size_t(pc.step)].push_back(int(i));
        writebacks_at[size_t(pc.step)].push_back(int(i));
        break;
      case PassPieceKind::kWorkspace: computes_write[size_t(pc.step)].push_back(int(i)); break;
      case PassPieceKind::kResident: computes_read[size_t(pc.step)].push_back(int(i)); break;
    }
  }
  for (size_t i = 0; i < d.clobbers.size(); ++i) {
    const PassClobber& c = d.clobbers[i];
    if (c.first_write_step < 0 || c.first_write_step >= n || c.object < 0) {
      fail(result, "fence program: clobber " + std::to_string(i) + " has first_write_step " +
                       std::to_string(c.first_write_step) + " outside [0, num_steps) or no object");
      return result;
    }
    if (c.evict && c.bytes) clobbers_at[size_t(c.first_write_step)].push_back(int(i));
  }
  for (size_t i = 0; i < d.tails.size(); ++i) {
    const PassTailRestore& t = d.tails[i];
    if (t.release_step < 0 || t.release_step >= n || t.object < 0) {
      fail(result, "fence program: tail restore " + std::to_string(i) + " has release_step " +
                       std::to_string(t.release_step) + " outside [0, num_steps) or no object");
      return result;
    }
    if (t.bytes) tails_at[size_t(t.release_step)].push_back(int(i));
  }

  // 1. Ops in semantic order.
  size_t next_private = 0, next_staged = 0;
  std::vector<uint32_t> staged_pulls;  // the pulls reading the ring, in ring order
  auto add = [&](FenceOpKind kind, FenceStream stream, int step, int source, size_t bytes) -> FenceOp& {
    FenceOp op;
    op.kind = kind;
    op.stream = stream;
    op.step = step;
    op.source = source;
    op.bytes = bytes;
    op.sem = uint32_t(p.ops.size());
    p.ops.push_back(std::move(op));
    return p.ops.back();
  };
  auto dev = [](size_t lo, size_t bytes, bool write) { return FenceAccess{AccessSpace::kDevice, lo, lo + bytes, write}; };
  auto host = [](size_t key, bool write) { return FenceAccess{AccessSpace::kHost, key, key + 1, write}; };
  p.compute_op.assign(size_t(n), 0);
  for (int s = 0; s < n; ++s) {
    for (int ci : clobbers_at[size_t(s)]) {
      const PassClobber& c = d.clobbers[size_t(ci)];
      FenceOp& ev = add(FenceOpKind::kEvict, FenceStream::kD2H, s, ci, c.bytes);
      ev.accesses.push_back(dev(c.offset, c.bytes, false));
      if (c.pageable) {
        const size_t bounce = kHostPrivateBase + next_private++;
        ev.accesses.push_back(host(bounce, true));
        FenceOp& dr = add(FenceOpKind::kDrain, FenceStream::kCpuDrain, s, ci, c.bytes);
        dr.accesses.push_back(host(bounce, false));
        dr.accesses.push_back(host(size_t(c.object), true));
      } else {
        ev.accesses.push_back(host(size_t(c.object), true));
      }
    }
    for (int pi : pulls_at[size_t(s)]) {
      const PassPiece& pc = d.pieces[size_t(pi)];
      if (pc.source == PullSource::kExternalOffer) {
        FenceOp& of = add(FenceOpKind::kOffer, FenceStream::kExternal, s, pi, pc.bytes);
        of.seq = uint32_t(pc.offer) + 1;
        of.accesses.push_back(dev(pc.offset, pc.bytes, true));
        continue;
      }
      const bool staged = pc.source != PullSource::kPinned;
      const size_t staged_key = kHostStagedBase + next_staged;
      if (pc.source == PullSource::kDisk) {
        const size_t buf = kHostPrivateBase + next_private++;
        FenceOp& dk = add(FenceOpKind::kDiskRead, FenceStream::kDisk, s, pi, pc.bytes);
        dk.accesses.push_back(host(buf, true));
        FenceOp& st = add(FenceOpKind::kStage, FenceStream::kCpuStage, s, pi, pc.bytes);
        st.accesses.push_back(host(buf, false));
        st.accesses.push_back(host(staged_key, true));
      } else if (staged) {
        FenceOp& st = add(FenceOpKind::kStage, FenceStream::kCpuStage, s, pi, pc.bytes);
        st.accesses.push_back(host(staged_key, true));
      }
      FenceOp& pl = add(FenceOpKind::kPull, FenceStream::kH2DCritical, s, pi, pc.bytes);
      if (staged) {
        pl.accesses.push_back(host(staged_key, false));
        const int slot = d.ring_slots > 0 ? int(next_staged % size_t(d.ring_slots)) : int(next_staged);
        pl.ring_slot = slot;
        p.ops[p.ops.size() - 2].ring_slot = slot;
        staged_pulls.push_back(uint32_t(p.ops.size() - 1));
        ++next_staged;
      }
      pl.accesses.push_back(dev(pc.offset, pc.bytes, true));
    }
    {
      FenceOp& co = add(FenceOpKind::kCompute, FenceStream::kCompute, s, -1, 0);
      co.seq = uint32_t(s) + 1;
      p.compute_op[size_t(s)] = co.sem;
      for (int pi : computes_read[size_t(s)]) {
        const PassPiece& pc = d.pieces[size_t(pi)];
        co.accesses.push_back(dev(pc.offset, pc.bytes, false));
      }
      for (int pi : computes_write[size_t(s)]) {
        const PassPiece& pc = d.pieces[size_t(pi)];
        co.accesses.push_back(dev(pc.offset, pc.bytes, true));
      }
    }
    for (int pi : writebacks_at[size_t(s)]) {
      const PassPiece& pc = d.pieces[size_t(pi)];
      FenceOp& wb = add(FenceOpKind::kWriteBack, FenceStream::kD2H, s, pi, pc.bytes);
      wb.accesses.push_back(dev(pc.offset, pc.bytes, false));
    }
    for (int ti : tails_at[size_t(s)]) {
      const PassTailRestore& t = d.tails[size_t(ti)];
      FenceOp& tr = add(FenceOpKind::kTailRestore, FenceStream::kH2DBackground, s, ti, t.bytes);
      tr.host_phase = t.pageable;
      tr.accesses.push_back(host(size_t(t.object), false));
      tr.accesses.push_back(dev(t.offset, t.bytes, true));
    }
  }
  const size_t nops = p.ops.size();

  // 2. Hazards: every op follows each earlier op that touched its bytes in a conflicting way.
  {
    fence_detail::AccessMap device, hostmap;
    for (uint32_t i = 0; i < nops; ++i) {
      FenceOp& op = p.ops[i];
      std::vector<uint32_t> deps;
      for (const FenceAccess& a : op.accesses) {
        auto& m = a.space == AccessSpace::kDevice ? device : hostmap;
        m.access(a.lo, a.hi, a.write, i, op.stream == FenceStream::kCompute, p.ops, deps);
      }
      std::sort(deps.begin(), deps.end());
      deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
      if (op.kind == FenceOpKind::kOffer && !deps.empty()) {
        fail(result, "fence program: external offer " + std::to_string(op.seq - 1) + " for step " +
                         std::to_string(op.step) + " lands on bytes " + describe_op(p, deps.front()) +
                         " touches earlier (an offer is ordered after nothing)");
        return result;
      }
      if (op.kind == FenceOpKind::kEvict) {
        for (uint32_t dep : deps) {
          if (p.ops[dep].kind == FenceOpKind::kEvict || p.ops[dep].kind == FenceOpKind::kDrain) continue;
          fail(result, "fence program: clobber " + std::to_string(op.source) + " (first_write_step " +
                           std::to_string(op.step) + ") has bytes touched earlier by " + describe_op(p, dep));
          return result;
        }
      }
      op.deps = std::move(deps);
    }
  }
  // Staging-ring capacity: a staged copy reuses the slot the pull `ring_slots` earlier read.
  if (d.ring_slots > 0) {
    for (size_t k = size_t(d.ring_slots); k < staged_pulls.size(); ++k) {
      const uint32_t writer = staged_pulls[k] - 1;  // the stage right before its pull
      p.ops[writer].ring_wait.seq = staged_pulls[k - size_t(d.ring_slots)];  // op index for now; a ref below
      p.ops[writer].ring_wait.stream = FenceStream::kH2DCritical;
    }
  }
  auto ring_dep = [&](const FenceOp& op) -> int64_t { return op.ring_wait.valid() ? int64_t(op.ring_wait.seq) : -1; };

  // 3. Issue windows: preferred, raised to what the dependencies allow (forward), lowered to what the dependents need
  // (backward).  A compute is issued at 2s and its token recorded at 2s+1.
  auto ready_after = [&](uint32_t dep) {
    const FenceOp& o = p.ops[dep];
    return o.stream == FenceStream::kCompute ? o.window + 1 : o.window;
  };
  for (uint32_t i = 0; i < nops; ++i) {
    FenceOp& op = p.ops[i];
    const int s = op.step;
    switch (op.kind) {
      case FenceOpKind::kPull: op.window = 2 * std::max(0, s - d.pull_ahead); break;
      case FenceOpKind::kStage: op.window = 2 * std::max(0, s - d.pull_ahead - d.stage_ahead); break;
      case FenceOpKind::kDiskRead: op.window = 2 * std::max(0, s - d.pull_ahead - d.stage_ahead - 1); break;
      case FenceOpKind::kOffer: op.window = 0; break;
      case FenceOpKind::kCompute: op.window = 2 * s; break;
      case FenceOpKind::kWriteBack: op.window = 2 * s + 1; break;
      case FenceOpKind::kEvict: op.window = 0; break;  // placed as late as its dependents allow below
      case FenceOpKind::kDrain: op.window = 0; break;
      case FenceOpKind::kTailRestore: op.window = 2 * s + 1; break;
    }
    if (op.kind == FenceOpKind::kOffer) continue;
    int earliest = op.window;
    for (uint32_t dep : op.deps) earliest = std::max(earliest, ready_after(dep));
    if (ring_dep(op) >= 0) earliest = std::max(earliest, ready_after(uint32_t(ring_dep(op))));
    if (op.kind == FenceOpKind::kCompute) {
      if (earliest > op.window) {
        fail(result, "fence program: compute step " + std::to_string(s) + " depends on an op issued after it");
        return result;
      }
    } else {
      op.window = earliest;
    }
  }
  // Backward: no op is issued after an op that waits for it.  Evictions and drains (forward: window 0, so they never
  // hold a dependent back) then move as late as their dependents allow (an eviction nothing urgent needs stays out of
  // the way of the D2H lane's write-backs): their first-write step, or the earliest dependent's window.
  std::vector<int> dependent_window(nops, std::numeric_limits<int>::max());
  for (uint32_t i = uint32_t(nops); i-- > 0;) {
    FenceOp& op = p.ops[i];
    if (op.kind == FenceOpKind::kEvict || op.kind == FenceOpKind::kDrain) {
      int late = std::min(op.kind == FenceOpKind::kEvict ? 2 * op.step : 2 * op.step + 1, dependent_window[i]);
      for (uint32_t dep : op.deps) late = std::max(late, ready_after(dep));
      op.window = std::max(op.window, late);
    }
    auto lower = [&](uint32_t dep) {
      dependent_window[dep] = std::min(dependent_window[dep], op.window);
      FenceOp& o = p.ops[dep];
      if (o.kind == FenceOpKind::kCompute || o.kind == FenceOpKind::kOffer) return;
      o.window = std::min(o.window, op.window);
    };
    for (uint32_t dep : op.deps) lower(dep);
    if (ring_dep(op) >= 0) lower(uint32_t(ring_dep(op)));
  }

  // 4. Lanes: (window, semantic) order; sequence numbers.
  for (uint32_t i = 0; i < nops; ++i) {
    const FenceOp& op = p.ops[i];
    if (op.stream != FenceStream::kExternal) p.stream_ops[size_t(op.stream)].push_back(i);
  }
  for (size_t s = 0; s < kFenceStreamCount; ++s) {
    auto& v = p.stream_ops[s];
    if (FenceStream(s) == FenceStream::kExternal) continue;
    std::stable_sort(v.begin(), v.end(), [&](uint32_t a, uint32_t b) { return p.ops[a].window < p.ops[b].window; });
    for (size_t k = 0; k < v.size(); ++k) p.ops[v[k]].seq = uint32_t(k) + 1;
  }
  {
    auto& ext = p.stream_ops[size_t(FenceStream::kExternal)];
    ext.assign(size_t(d.num_offers), ~uint32_t(0));
    for (uint32_t i = 0; i < nops; ++i)
      if (p.ops[i].kind == FenceOpKind::kOffer) ext[p.ops[i].seq - 1] = i;
    // Offers no piece names still occupy their index (registration is accepted, nothing waits on them).
  }
  for (uint32_t i = 0; i < nops; ++i) {
    FenceOp& op = p.ops[i];
    if (op.ring_wait.valid()) op.ring_wait = p.ref(op.ring_wait.seq);
  }

  // 5. Criticality: pulls and compute, and everything they depend on (waits, ring, earlier ops of the same lane).
  {
    std::vector<uint32_t> work;
    for (uint32_t i = 0; i < nops; ++i) {
      FenceOp& op = p.ops[i];
      if (op.stream == FenceStream::kH2DCritical || op.stream == FenceStream::kCompute) {
        op.critical = true;
        work.push_back(i);
      }
    }
    auto mark = [&](uint32_t j) {
      if (!p.ops[j].critical) {
        p.ops[j].critical = true;
        work.push_back(j);
      }
    };
    while (!work.empty()) {
      const uint32_t i = work.back();
      work.pop_back();
      const FenceOp& op = p.ops[i];
      for (uint32_t dep : op.deps) mark(dep);
      if (op.ring_wait.valid()) mark(p.index(op.ring_wait));
      if (stream_is_fifo(op.stream) && op.seq > 1) mark(p.stream_ops[size_t(op.stream)][op.seq - 2]);
    }
  }

  // 6. Waits: the latest op per other stream; own-stream dependencies are the lane's order.
  for (uint32_t i = 0; i < nops; ++i) {
    FenceOp& op = p.ops[i];
    std::array<uint32_t, kFenceStreamCount> latest{};
    for (uint32_t dep : op.deps) {
      const FenceOp& o = p.ops[dep];
      if (o.stream == op.stream && stream_is_fifo(op.stream)) {
        if (o.seq >= op.seq) {
          fail(result, "fence program: " + describe_op(p, i) + " depends on later " + describe_op(p, dep) +
                           " of its own lane");
          return result;
        }
        continue;
      }
      if (o.stream == FenceStream::kExternal) {
        op.waits.push_back({o.stream, o.seq});  // offers are not a FIFO: each one is its own wait
        continue;
      }
      latest[size_t(o.stream)] = std::max(latest[size_t(o.stream)], o.seq);
    }
    for (size_t s = 0; s < kFenceStreamCount; ++s)
      if (latest[s]) op.waits.push_back({FenceStream(s), latest[s]});
  }
  result.ok = true;
  return result;
}

// ---- Verification -------------------------------------------------------------------------------------------------

struct FenceVerifyResult {
  bool ok = true;
  std::string error;
  std::vector<uint32_t> cycle;  // op indices along a cycle, when one was found
  std::vector<uint32_t> order;  // a topological order of the ops (when acyclic)
};

// The predecessors of op i in the fence graph: its waits (class 1), the previous op of its lane (class 2) and its
// staging-ring wait (class 3).
template <class Visit>
void for_each_fence_edge_into(const FenceProgram& p, uint32_t i, Visit visit) {
  const FenceOp& op = p.ops[i];
  for (const FenceRef& w : op.waits) {
    const auto& v = p.stream_ops[size_t(w.stream)];
    if (w.seq >= 1 && w.seq <= v.size() && v[w.seq - 1] != ~uint32_t(0)) visit(v[w.seq - 1], 1);
  }
  if (stream_is_fifo(op.stream) && op.seq > 1) visit(p.stream_ops[size_t(op.stream)][op.seq - 2], 2);
  if (op.ring_wait.valid()) {
    const auto& v = p.stream_ops[size_t(op.ring_wait.stream)];
    if (op.ring_wait.seq <= v.size()) visit(v[op.ring_wait.seq - 1], 3);
  }
}

// Kahn's algorithm over all three edge classes.  A cycle is a deadlock: no op on it can ever start.
inline FenceVerifyResult verify_acyclic(const FenceProgram& p) {
  FenceVerifyResult r;
  const size_t n = p.ops.size();
  // Structural checks first: every reference names an op.
  for (uint32_t i = 0; i < n; ++i) {
    const FenceOp& op = p.ops[i];
    auto bad_ref = [&](const FenceRef& w) {
      if (!w.valid()) return true;
      const auto& v = p.stream_ops[size_t(w.stream)];
      return w.seq > v.size() || v[w.seq - 1] == ~uint32_t(0);
    };
    for (const FenceRef& w : op.waits) {
      if (bad_ref(w)) {
        r.ok = false;
        r.error = "fence program: " + describe_op(p, i) + " waits for " + stream_name(w.stream) + "#" +
                  std::to_string(w.seq) + ", which is no op";
        return r;
      }
    }
    if (op.ring_wait.valid() && bad_ref(op.ring_wait)) {
      r.ok = false;
      r.error = "fence program: " + describe_op(p, i) + " has a ring wait on no op";
      return r;
    }
  }
  std::vector<std::vector<std::pair<uint32_t, int>>> succ(n);
  std::vector<uint32_t> indeg(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    for_each_fence_edge_into(p, i, [&](uint32_t from, int cls) {
      succ[from].push_back({i, cls});
      ++indeg[i];
    });
  }
  std::deque<uint32_t> ready;
  for (uint32_t i = 0; i < n; ++i)
    if (!indeg[i]) ready.push_back(i);
  r.order.reserve(n);
  while (!ready.empty()) {
    const uint32_t u = ready.front();
    ready.pop_front();
    r.order.push_back(u);
    for (auto [v, cls] : succ[u])
      if (--indeg[v] == 0) ready.push_back(v);
  }
  if (r.order.size() == n) return r;

  // A cycle among the ops left: walk predecessors that are also left until one repeats.
  r.ok = false;
  std::vector<char> left(n, 0);
  for (uint32_t i = 0; i < n; ++i) left[i] = indeg[i] > 0;
  uint32_t at = 0;
  while (!left[at]) ++at;
  std::vector<int> seen_at(n, -1);
  std::vector<std::pair<uint32_t, int>> path;  // (op, class of the edge into the next one)
  while (seen_at[at] < 0) {
    seen_at[at] = int(path.size());
    uint32_t pred = at;
    int pred_cls = 0;
    for_each_fence_edge_into(p, at, [&](uint32_t from, int cls) {
      if (pred == at && left[from]) {
        pred = from;
        pred_cls = cls;
      }
    });
    path.push_back({at, pred_cls});
    at = pred;
  }
  // path[seen_at[at] ..] is the cycle, walked backwards (each op's predecessor follows it).
  std::vector<std::pair<uint32_t, int>> cyc(path.begin() + seen_at[at], path.end());
  std::reverse(cyc.begin(), cyc.end());
  static const char* kEdge[] = {"?", "wait", "lane order", "staging ring"};
  std::string text = "fence program: cycle (deadlock) through " + std::to_string(cyc.size()) + " ops: ";
  // cyc[k + 1].second is the class of the edge cyc[k] -> cyc[k + 1] (each entry carries the edge into it from the
  // next one walked); the last edge closes the cycle into cyc[0].
  for (size_t k = 0; k < cyc.size(); ++k) {
    r.cycle.push_back(cyc[k].first);
    const int cls = cyc[(k + 1) % cyc.size()].second;
    text += describe_op(p, cyc[k].first) + " -[" + kEdge[cls] + "]-> ";
  }
  text += describe_op(p, cyc.front().first);
  r.error = std::move(text);
  r.order.clear();
  return r;
}

// Issue windows: every op an op waits for opens no later (a compute's token: before it), so the dispatcher never
// waits for something it has not reached yet.
inline FenceVerifyResult verify_issue_windows(const FenceProgram& p) {
  FenceVerifyResult r;
  for (uint32_t i = 0; i < p.ops.size(); ++i) {
    const FenceOp& op = p.ops[i];
    if (op.kind == FenceOpKind::kOffer) continue;
    bool bad = false;
    uint32_t culprit = 0;
    for_each_fence_edge_into(p, i, [&](uint32_t from, int) {
      const FenceOp& o = p.ops[from];
      if (o.kind == FenceOpKind::kOffer) return;
      if (o.stream == FenceStream::kCompute && op.stream == FenceStream::kCompute) return;  // the stream's own order
      const int ready = o.stream == FenceStream::kCompute ? o.window + 1 : o.window;
      if (ready > op.window && !bad) {
        bad = true;
        culprit = from;
      }
    });
    if (bad) {
      r.ok = false;
      r.error = "fence program: " + describe_op(p, i) + " (window " + std::to_string(op.window) + ") waits for " +
                describe_op(p, culprit) + " (window " + std::to_string(p.ops[culprit].window) + ")";
      return r;
    }
  }
  return r;
}

// Both checks.
inline FenceVerifyResult verify_fence_program(const FenceProgram& p) {
  FenceVerifyResult a = verify_acyclic(p);
  if (!a.ok) return a;
  FenceVerifyResult w = verify_issue_windows(p);
  if (!w.ok) return w;
  return a;
}

// ---- Happens-before -------------------------------------------------------------------------------------------------

// before(a, b): op a completes before op b starts, by the program's waits, lane order and ring waits (transitively).
// Bitsets over a topological order: O(V * E / 64).  For checks and tests, not for the hot path.
class FenceReachability {
 public:
  explicit FenceReachability(const FenceProgram& p) : n_(p.ops.size()), words_((n_ + 63) / 64) {
    const FenceVerifyResult v = verify_acyclic(p);
    ok_ = v.ok;
    if (!ok_) return;
    bits_.assign(n_ * words_, 0);
    for (uint32_t b : v.order) {
      uint64_t* row = &bits_[size_t(b) * words_];
      for_each_fence_edge_into(p, b, [&](uint32_t a, int) {
        const uint64_t* arow = &bits_[size_t(a) * words_];
        for (size_t w = 0; w < words_; ++w) row[w] |= arow[w];
        row[a / 64] |= uint64_t(1) << (a % 64);
      });
    }
  }
  bool ok() const { return ok_; }
  bool before(uint32_t a, uint32_t b) const {
    return ok_ && (bits_[size_t(b) * words_ + a / 64] >> (a % 64) & 1u) != 0;
  }

 private:
  size_t n_ = 0, words_ = 0;
  bool ok_ = false;
  std::vector<uint64_t> bits_;
};

// ---- The executor's step lists as a pass description, and the legacy fences against the program -----------------

// Where each StepLists piece went: (step list index, piece index within it) -> PassDescription piece.
struct StepListsMapping {
  std::vector<std::vector<int>> pull_piece;  // [issuing step][k] -> piece index (-1: dropped)
  std::vector<int> before_first_piece;
  int dropped = 0;  // pulls past the last step, pieces outside the arena
};

// The step lists' arena pieces as a pass description: a pull issued at step i is for step i + pull_ahead and read
// until the step that releases it; an allocation likewise; workspaces; write-backs of data already in place (the
// compute does not write it); a release not matching a pull or allocation is a read at its step.
template <class Lists>
PassDescription pass_from_step_lists(const Lists& lists, StepListsMapping* mapping = nullptr) {
  constexpr size_t outside = std::numeric_limits<size_t>::max();
  PassDescription d;
  const int n = int(lists.steps.size());
  d.num_steps = n;
  d.pull_ahead = std::max(1, int(lists.pull_ahead));
  StepListsMapping map;
  map.pull_piece.resize(static_cast<size_t>(n));
  // Releases of each (object, offset, arena_offset, bytes), in step order: the first one at or after a given step ends a
  // piece's reads.
  using Key = std::tuple<int, size_t, size_t, size_t>;
  std::map<Key, std::vector<std::pair<int, size_t>>> releases;  // -> (step, index in that step's release list)
  std::vector<std::vector<char>> release_matched(static_cast<size_t>(n));
  for (int s = 0; s < n; ++s) {
    const auto& rel = lists.steps[size_t(s)].release;
    release_matched[size_t(s)].assign(rel.size(), 0);
    for (size_t k = 0; k < rel.size(); ++k)
      releases[Key{int(rel[k].object), size_t(rel[k].offset), size_t(rel[k].arena_offset), size_t(rel[k].bytes)}]
          .push_back({s, k});
  }
  auto release_after = [&](const auto& pc, int from) {
    auto it = releases.find(Key{int(pc.object), size_t(pc.offset), size_t(pc.arena_offset), size_t(pc.bytes)});
    if (it == releases.end()) return -1;
    for (const auto& [s, k] : it->second)
      if (s >= from) return s;
    return -1;
  };
  auto mark_release = [&](const auto& pc, int at) {
    if (at < 0) return;
    for (const auto& [s, k] : releases[Key{int(pc.object), size_t(pc.offset), size_t(pc.arena_offset), size_t(pc.bytes)}])
      if (s == at) release_matched[size_t(s)][k] = 1;
  };
  auto add_pull = [&](const auto& pc, int target) -> int {
    if (pc.arena_offset == outside || !pc.bytes || target >= n) {
      ++map.dropped;
      return -1;
    }
    const int rel = release_after(pc, target);
    mark_release(pc, rel);
    PassPiece piece;
    piece.kind = PassPieceKind::kPull;
    piece.step = target;
    piece.offset = pc.arena_offset;
    piece.bytes = pc.bytes;
    piece.last_use = rel >= 0 ? rel : target;
    d.pieces.push_back(piece);
    return int(d.pieces.size()) - 1;
  };
  for (const auto& pc : lists.pull_before_first) map.before_first_piece.push_back(add_pull(pc, 0));
  for (int s = 0; s < n; ++s) {
    const auto& st = lists.steps[size_t(s)];
    for (const auto& pc : st.pull_for_next) map.pull_piece[size_t(s)].push_back(add_pull(pc, s + d.pull_ahead));
    for (const auto& pc : st.allocate) {
      if (pc.arena_offset == outside || !pc.bytes) continue;
      const int rel = release_after(pc, s);
      mark_release(pc, rel);
      PassPiece piece;
      piece.kind = PassPieceKind::kAllocate;
      piece.step = s;
      piece.offset = pc.arena_offset;
      piece.bytes = pc.bytes;
      piece.last_use = rel >= 0 ? rel : s;
      d.pieces.push_back(piece);
    }
    if (lists.workspace_object >= 0 && st.workspace_arena_offset != outside && st.workspace_bytes) {
      PassPiece piece;
      piece.kind = PassPieceKind::kWorkspace;
      piece.step = s;
      piece.offset = st.workspace_arena_offset;
      piece.bytes = st.workspace_bytes;
      d.pieces.push_back(piece);
    }
    for (const auto& pc : st.write_back) {
      if (pc.arena_offset == outside || !pc.bytes) continue;
      PassPiece piece;
      piece.kind = PassPieceKind::kWriteBack;
      piece.step = s;
      piece.offset = pc.arena_offset;
      piece.bytes = pc.bytes;
      piece.compute_writes = false;
      d.pieces.push_back(piece);
    }
  }
  for (int s = 0; s < n; ++s) {
    const auto& rel = lists.steps[size_t(s)].release;
    for (size_t k = 0; k < rel.size(); ++k) {
      if (release_matched[size_t(s)][k] || rel[k].arena_offset == outside || !rel[k].bytes) continue;
      PassPiece piece;
      piece.kind = PassPieceKind::kResident;
      piece.step = s;
      piece.offset = rel[k].arena_offset;
      piece.bytes = rel[k].bytes;
      d.pieces.push_back(piece);
    }
  }
  if (mapping) *mapping = std::move(map);
  return d;
}

// The legacy fences (compile_arena_fences: one copy stream for pulls and write-backs, waits on compute events and
// write-back events) against a fence program compiled from the same lists.  Every hazard the legacy fences order
// (a pull over bytes an earlier compute read; a compute write over bytes an earlier write-back read; a pull over bytes
// an earlier write-back read, which the legacy's shared copy stream orders) must be ordered by the program too.
struct LegacyFenceDiff {
  bool ok = true;
  int hazards = 0;          // hazards the legacy fences order
  int program_missing = 0;  // ... that the program leaves unordered (must be 0)
  int legacy_missing = 0;   // hazards the legacy fences themselves leave unordered (must be 0)
  int tighter = 0;          // pulls whose program wait names an earlier compute than the legacy fence of their step
  int dropped = 0;          // pieces outside the arena or past the last step (not compared)
  std::vector<std::string> notes;
};

template <class Lists>
LegacyFenceDiff compare_with_legacy_fences(const Lists& lists, const std::vector<StepFences>& legacy,
                                           const PassDescription& pass, const StepListsMapping& mapping,
                                           const FenceProgram& program) {
  constexpr size_t outside = std::numeric_limits<size_t>::max();
  LegacyFenceDiff diff;
  diff.dropped = mapping.dropped;
  const int n = int(lists.steps.size());
  const FenceReachability reach(program);
  if (!reach.ok() || int(legacy.size()) != n) {
    diff.ok = false;
    diff.notes.push_back(!reach.ok() ? "program is not acyclic" : "legacy fence count differs from the step count");
    return diff;
  }
  // The program's op for a piece of a kind.
  std::vector<int> pull_op(pass.pieces.size(), -1), wb_op(pass.pieces.size(), -1);
  for (uint32_t i = 0; i < program.ops.size(); ++i) {
    const FenceOp& op = program.ops[i];
    if (op.kind == FenceOpKind::kPull) pull_op[size_t(op.source)] = int(i);
    if (op.kind == FenceOpKind::kWriteBack) wb_op[size_t(op.source)] = int(i);
  }
  auto overlap = [](size_t a, size_t ab, size_t b, size_t bb) { return a < b + bb && b < a + ab; };
  // Legacy reads per step: compute reads (workspace, release) and write-back reads, as compile_arena_fences records.
  struct Span {
    size_t lo, bytes;
    int step;
    int wb_piece;  // pass piece of a write-back read (-1: compute read)
  };
  std::vector<Span> compute_reads, copy_reads;
  // A legacy pull at step i is ordered after compute r by a fence on the copy stream at a step k <= i naming r or
  // later, or by a write-back of a step k < i (it waits for compute k on the copy stream, ahead of later pulls).
  int max_pull_fence = -1, max_wb_fence = -1, last_wb_step = -1;
  // Write-back pieces in pass order, to map lists' write-backs to pass pieces.
  std::vector<int> wb_pieces;
  for (size_t k = 0; k < pass.pieces.size(); ++k)
    if (pass.pieces[k].kind == PassPieceKind::kWriteBack) wb_pieces.push_back(int(k));
  size_t next_wb = 0;
  for (int i = 0; i < n; ++i) {
    const auto& st = lists.steps[size_t(i)];
    const StepFences& f = legacy[size_t(i)];
    max_pull_fence = std::max(max_pull_fence, f.pull_after_compute);
    max_wb_fence = std::max(max_wb_fence, f.compute_after_writeback);
    const bool workspace = lists.workspace_object >= 0 && st.workspace_arena_offset != outside;
    // Compute writes over earlier write-back reads.
    for_each_compute_write(st, workspace, [&](size_t off, size_t bytes) {
      for (const Span& r : copy_reads) {
        if (!overlap(off, bytes, r.lo, r.bytes)) continue;
        ++diff.hazards;
        if (r.step > max_wb_fence) ++diff.legacy_missing;
        if (r.wb_piece < 0 || wb_op[size_t(r.wb_piece)] < 0 ||
            !reach.before(uint32_t(wb_op[size_t(r.wb_piece)]), program.compute_op[size_t(i)])) {
          ++diff.program_missing;
          if (diff.notes.size() < 8)
            diff.notes.push_back("compute " + std::to_string(i) + " writes bytes write-back of step " +
                                 std::to_string(r.step) + " reads, unordered in the program");
        }
      }
    });
    // Pulls issued at i over earlier compute reads (steps before i) and write-back reads (any earlier step).
    for (size_t k = 0; k < st.pull_for_next.size(); ++k) {
      const auto& pc = st.pull_for_next[k];
      if (pc.arena_offset == outside) continue;
      const int piece = k < mapping.pull_piece[size_t(i)].size() ? mapping.pull_piece[size_t(i)][k] : -1;
      const int op = piece >= 0 ? pull_op[size_t(piece)] : -1;
      int program_latest_wait = -1;
      if (op >= 0)
        for (const FenceRef& w : program.ops[size_t(op)].waits)
          if (w.stream == FenceStream::kCompute) program_latest_wait = int(w.seq) - 1;
      if (op >= 0 && f.pull_after_compute >= 0 && program_latest_wait < f.pull_after_compute) ++diff.tighter;
      for (const Span& r : compute_reads) {
        if (!overlap(pc.arena_offset, pc.bytes, r.lo, r.bytes)) continue;
        ++diff.hazards;
        if (r.step > std::max(max_pull_fence, last_wb_step)) ++diff.legacy_missing;
        if (op < 0) continue;  // dropped (past the last step)
        if (!reach.before(program.compute_op[size_t(r.step)], uint32_t(op))) {
          ++diff.program_missing;
          if (diff.notes.size() < 8)
            diff.notes.push_back("pull issued at step " + std::to_string(i) + " overwrites bytes compute " +
                                 std::to_string(r.step) + " read, unordered in the program");
        }
      }
      for (const Span& r : copy_reads) {
        if (!overlap(pc.arena_offset, pc.bytes, r.lo, r.bytes)) continue;
        ++diff.hazards;  // the legacy's copy stream orders it (FIFO)
        if (op < 0 || r.wb_piece < 0 || wb_op[size_t(r.wb_piece)] < 0) continue;
        if (!reach.before(uint32_t(wb_op[size_t(r.wb_piece)]), uint32_t(op))) {
          ++diff.program_missing;
          if (diff.notes.size() < 8)
            diff.notes.push_back("pull issued at step " + std::to_string(i) + " overwrites bytes write-back of step " +
                                 std::to_string(r.step) + " reads, unordered in the program");
        }
      }
    }
    if (workspace && st.workspace_bytes) compute_reads.push_back({st.workspace_arena_offset, st.workspace_bytes, i, -1});
    for (const auto& r : st.release)
      if (r.arena_offset != outside && r.bytes) compute_reads.push_back({r.arena_offset, r.bytes, i, -1});
    if (!st.write_back.empty()) last_wb_step = i;
    for (const auto& w : st.write_back) {
      if (w.arena_offset == outside || !w.bytes) continue;
      const int piece = next_wb < wb_pieces.size() ? wb_pieces[next_wb++] : -1;
      copy_reads.push_back({w.arena_offset, w.bytes, i, piece});
    }
  }
  diff.ok = diff.program_missing == 0 && diff.legacy_missing == 0;
  return diff;
}

// Convenience: convert, compile, verify and compare in one call.
template <class Lists>
LegacyFenceDiff compare_with_legacy_fences(const Lists& lists, const std::vector<StepFences>& legacy) {
  StepListsMapping mapping;
  const PassDescription pass = pass_from_step_lists(lists, &mapping);
  const FenceCompileResult compiled = compile_fence_program(pass);
  if (!compiled.ok) {
    LegacyFenceDiff diff;
    diff.ok = false;
    diff.notes.push_back(compiled.error);
    return diff;
  }
  return compare_with_legacy_fences(lists, legacy, pass, mapping, compiled.program);
}

}  // namespace flyx::cuda::paged
