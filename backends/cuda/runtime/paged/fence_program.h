// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A pass's copies as one fence program, in plain C++ (no CUDA; tested without a GPU:
// tests/backends/cuda/runtime/paged/fence_program_test.cpp).
//
// Two strict-FIFO transfer lanes, kH2DCritical (the pulls a step's compute reads) and kD2H (write-backs), and the
// compute stream (one compute a step).  A stream runs its ops one at a time in its order, never reordered; a wait on
// (stream, seq) therefore covers every earlier op of the stream.  compile_fence_program turns a step-indexed pass
// description (pulls, allocations, workspaces, write-backs, resident reads) into ops and the waits between them:
//
// - Semantic order.  The plan's meaning is one sequential order of accesses: for each step s, the pulls s reads,
//   compute(s), then its write-backs.  Every read-after-write, write-after-read and write-after-write overlap of device
//   byte ranges between two ops is a hazard: the later op in semantic order may start only after the earlier one
//   completed.
// - Issue windows.  Ops are issued at step boundaries: window 2s opens as step s begins, 2s+1 as it ends.  A pull's
//   window is as early as the plan wants it (pull_ahead), a compute's its step's begin, a write-back's its step's end,
//   each raised to what its dependencies allow: an op may be issued only once every op it waits for was issued (a wait
//   on an event not yet recorded would be a silent no-op).
// - Lanes.  Each stream holds its ops in (window, semantic) order; every edge then goes forward in that order, so the
//   graph of waits and FIFO edges is acyclic by construction (verify_acyclic checks it anyway, with Kahn's algorithm,
//   before a pass runs).
// - Waits.  Per op, at most one wait per other stream: the latest op of that stream it depends on (FIFO pruning within
//   a stream; never across streams).  A dependency on the op's own stream is implied by the stream's order.
//
// The compiler runs inline at the start of every paged pass (StepExecutor::start_pass: plan_step_fences below), so it
// is linear in the pass apart from one radix sort: device bytes are coordinate-compressed (every access's endpoints
// are known before the first hazard, so the bytes between two consecutive endpoints share one state, a flat array of
// intervals), and dependency and access arrays are flat (no allocation per op beyond its waits).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

// ---- Streams, tokens ----------------------------------------------------------------------------------------------

// TransferEngine's three copy streams (kH2DBackground: the tail stream, the background lane's, no op of a fence
// program) and the compute stream (seq = step + 1 in a fence program).
enum class FenceStream : uint8_t { kH2DCritical = 0, kH2DBackground, kD2H, kCompute, kCount };
inline constexpr size_t kFenceStreamCount = size_t(FenceStream::kCount);

inline const char* stream_name(FenceStream s) {
  switch (s) {
    case FenceStream::kH2DCritical: return "h2d_critical";
    case FenceStream::kH2DBackground: return "h2d_background";
    case FenceStream::kD2H: return "d2h";
    case FenceStream::kCompute: return "compute";
    default: return "none";
  }
}

// A completion: op `seq` (1-based, monotonic within `stream`) and with it every earlier op of the stream.
struct FenceRef {
  FenceStream stream = FenceStream::kCount;
  uint32_t seq = 0;
  bool valid() const { return stream != FenceStream::kCount && seq > 0; }
};

// ---- The pass description (step-indexed) --------------------------------------------------------------------------

enum class PassPieceKind : uint8_t {
  kPull,       // H2D into [offset, offset+bytes) before compute(step); compute(step..last_use) read it
  kAllocate,   // compute(step) writes it; compute(step+1..last_use) read it
  kWriteBack,  // compute(step) writes it, then a D2H reads it
  kWorkspace,  // compute(step) reads and writes it
  kResident,   // compute(step) reads it (a resident slot, or an arena range released at `step`)
};

struct PassPiece {
  int step = 0;
  size_t offset = 0;  // device bytes (one space for the streaming arena and the pool's slots)
  size_t bytes = 0;
  PassPieceKind kind = PassPieceKind::kPull;
  int last_use = -1;  // kPull / kAllocate: the last step whose compute reads it (-1: `step`)
};

struct PassDescription {
  int num_steps = 0;
  int pull_ahead = 1;  // a pull for step s is issued at step s - pull_ahead
  std::vector<PassPiece> pieces;
};

// ---- The program --------------------------------------------------------------------------------------------------

enum class FenceOpKind : uint8_t { kPull, kCompute, kWriteBack };

inline const char* op_kind_name(FenceOpKind k) {
  switch (k) {
    case FenceOpKind::kPull: return "pull";
    case FenceOpKind::kCompute: return "compute";
    case FenceOpKind::kWriteBack: return "write_back";
  }
  return "?";
}

struct FenceAccess {  // device bytes [lo, hi)
  size_t lo = 0, hi = 0;
  bool write = false;
};

struct FenceOp {
  FenceOpKind kind = FenceOpKind::kCompute;
  FenceStream stream = FenceStream::kCount;
  uint32_t seq = 0;  // 1-based position in its stream
  int step = -1;     // pull: the step it is for; compute, write-back: its step
  int window = 0;    // the issue window (2s: step s begins, 2s+1: it ends)
  int source = -1;   // index into the description's pieces (compute: -1)
  uint32_t access_begin = 0, access_count = 0;  // its accesses: FenceProgram::accesses[access_begin, + access_count)
  std::vector<FenceRef> waits;  // at most one per other stream: the latest op of that stream it depends on
};

struct FenceProgram {
  std::vector<FenceOp> ops;  // in semantic order
  std::array<std::vector<uint32_t>, kFenceStreamCount> stream_ops;  // op indices in stream order: [seq - 1]
  std::vector<FenceAccess> accesses;  // every op's accesses, op after op

  uint32_t index(FenceRef r) const { return stream_ops[size_t(r.stream)][r.seq - 1]; }
  const FenceOp& at(FenceRef r) const { return ops[index(r)]; }
  size_t wait_count() const {
    size_t n = 0;
    for (const FenceOp& op : ops) n += op.waits.size();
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

inline constexpr uint32_t kNone = ~uint32_t(0);

// The non-compute readers of a byte range since its last write, newest first, as persistent lists: a node is never
// changed once made, so ranges share them.
struct ReaderNode {
  uint32_t op = kNone;
  uint32_t next = kNone;
};

struct AccessSeg {
  uint32_t writer = kNone;
  uint32_t compute = kNone;  // the latest compute reader since the write (compute runs in step order, semantic order)
  uint32_t readers = kNone;  // head of the other readers' list (kNone: none)
};

// Who touched a range last: the latest writer, the latest compute reader and the other readers since.  The ops a new
// access must follow go to `deps`.
inline void touch(AccessSeg& s, bool write, uint32_t op, bool compute_reader, std::vector<ReaderNode>& nodes,
                  std::vector<uint32_t>& deps) {
  if (s.writer != kNone && s.writer != op) deps.push_back(s.writer);
  if (write) {
    if (s.compute != kNone && s.compute != op) deps.push_back(s.compute);
    for (uint32_t r = s.readers; r != kNone; r = nodes[r].next)
      if (nodes[r].op != op) deps.push_back(nodes[r].op);
    s = AccessSeg{op, kNone, kNone};
    return;
  }
  if (s.writer == op) return;
  if (compute_reader) {
    s.compute = op;
  } else if (s.readers == kNone || nodes[s.readers].op != op) {
    nodes.push_back({op, s.readers});
    s.readers = uint32_t(nodes.size() - 1);
  }
}

// Device bytes, coordinate-compressed: the distinct endpoints of all accesses (an LSD radix sort, 11 bits a pass, as
// many passes as the largest endpoint needs) cut the address space into intervals whose bytes every access covers whole
// or not at all.  Access k covers intervals [first[k], last[k]).
struct DeviceIntervals {
  std::vector<uint32_t> first, last;
  std::vector<AccessSeg> segs;

  void build(const std::vector<FenceAccess>& accesses) {
    struct End {
      uint64_t at;
      uint32_t tag;  // access index * 2 + (1: its end)
    };
    std::vector<End> ends, other;
    ends.reserve(accesses.size() * 2);
    uint64_t top = 0;
    for (size_t k = 0; k < accesses.size(); ++k) {
      const FenceAccess& a = accesses[k];
      if (a.lo >= a.hi) continue;
      ends.push_back({uint64_t(a.lo), uint32_t(2 * k)});
      ends.push_back({uint64_t(a.hi), uint32_t(2 * k + 1)});
      top = std::max<uint64_t>(top, a.hi);
    }
    other.resize(ends.size());
    constexpr int kBits = 11;
    for (int shift = 0; shift < 64 && (top >> shift) != 0; shift += kBits) {
      std::array<uint32_t, (1u << kBits) + 1> count{};
      for (const End& e : ends) ++count[((e.at >> shift) & ((1u << kBits) - 1)) + 1];
      for (size_t d = 1; d < count.size(); ++d) count[d] += count[d - 1];
      for (const End& e : ends) other[count[(e.at >> shift) & ((1u << kBits) - 1)]++] = e;
      ends.swap(other);
    }
    first.assign(accesses.size(), 0);
    last.assign(accesses.size(), 0);
    uint32_t rank = 0;
    for (size_t i = 0; i < ends.size(); ++i) {
      if (i > 0 && ends[i].at != ends[i - 1].at) ++rank;
      (ends[i].tag & 1u ? last : first)[ends[i].tag >> 1] = rank;
    }
    segs.assign(rank, AccessSeg{});
  }
  void access(uint32_t k, bool write, uint32_t op, bool compute_reader, std::vector<ReaderNode>& nodes,
              std::vector<uint32_t>& deps) {
    for (uint32_t j = first[k]; j < last[k]; ++j) touch(segs[j], write, op, compute_reader, nodes, deps);
  }
};

// Per-step lists of indices in index order (counting sort): bucket s is data[off[s], off[s + 1]).
struct StepBuckets {
  std::vector<uint32_t> off;
  std::vector<int> data;
  void reset(size_t steps) { off.assign(steps + 2, 0); }
  void count(int s, uint32_t n = 1) { off[size_t(s) + 2] += n; }
  void prefix() {
    for (size_t s = 2; s < off.size(); ++s) off[s] += off[s - 1];
    data.resize(off.back());
  }
  void put(int s, int value) { data[off[size_t(s) + 1]++] = value; }  // after prefix(): off[s+1] is s's fill cursor
  const int* begin(int s) const { return data.data() + off[size_t(s)]; }
  const int* end(int s) const { return data.data() + off[size_t(s) + 1]; }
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
  if (n <= 0) {
    fail(result, "fence program: a pass needs at least one step");
    return result;
  }
  if (d.pull_ahead < 1) {
    fail(result, "fence program: pull_ahead >= 1");
    return result;
  }

  // Validate and bucket the description by step (counting sorts: each bucket in piece order).
  const size_t steps = static_cast<size_t>(n);
  fence_detail::StepBuckets pulls_at, computes_read, computes_write, writebacks_at;
  for (auto* b : {&pulls_at, &computes_read, &computes_write, &writebacks_at}) b->reset(steps);
  size_t nops = steps, naccesses = 0;
  for (size_t i = 0; i < d.pieces.size(); ++i) {
    const PassPiece& pc = d.pieces[i];
    if (pc.step < 0 || pc.step >= n) {
      fail(result, "fence program: piece " + std::to_string(i) + " has step " + std::to_string(pc.step) +
                       " outside [0, " + std::to_string(n) + ")");
      return result;
    }
    if (pc.bytes > std::numeric_limits<size_t>::max() - pc.offset) {
      fail(result, "fence program: piece " + std::to_string(i) + " overflows the address space");
      return result;
    }
    const int last = pc.last_use < 0 ? pc.step : pc.last_use;
    if ((pc.kind == PassPieceKind::kPull || pc.kind == PassPieceKind::kAllocate) && (last < pc.step || last >= n)) {
      fail(result, "fence program: piece " + std::to_string(i) + " has last_use " + std::to_string(pc.last_use) +
                       " outside [step, num_steps)");
      return result;
    }
    if (!pc.bytes) continue;
    switch (pc.kind) {
      case PassPieceKind::kPull:
        nops += 1;
        pulls_at.count(pc.step);
        for (int s = pc.step; s <= last; ++s) computes_read.count(s);
        naccesses += 1 + size_t(last - pc.step + 1);
        break;
      case PassPieceKind::kAllocate:
        computes_write.count(pc.step);
        for (int s = pc.step + 1; s <= last; ++s) computes_read.count(s);
        naccesses += size_t(last - pc.step + 1);
        break;
      case PassPieceKind::kWriteBack:
        computes_write.count(pc.step);
        writebacks_at.count(pc.step);
        nops += 1;
        naccesses += 2;
        break;
      case PassPieceKind::kWorkspace:
        computes_write.count(pc.step);
        naccesses += 1;
        break;
      case PassPieceKind::kResident:
        computes_read.count(pc.step);
        naccesses += 1;
        break;
    }
  }
  for (auto* b : {&pulls_at, &computes_read, &computes_write, &writebacks_at}) b->prefix();
  for (size_t i = 0; i < d.pieces.size(); ++i) {
    const PassPiece& pc = d.pieces[i];
    if (!pc.bytes) continue;
    const int last = pc.last_use < 0 ? pc.step : pc.last_use;
    switch (pc.kind) {
      case PassPieceKind::kPull:
        pulls_at.put(pc.step, int(i));
        for (int s = pc.step; s <= last; ++s) computes_read.put(s, int(i));
        break;
      case PassPieceKind::kAllocate:
        computes_write.put(pc.step, int(i));
        for (int s = pc.step + 1; s <= last; ++s) computes_read.put(s, int(i));
        break;
      case PassPieceKind::kWriteBack:
        computes_write.put(pc.step, int(i));
        writebacks_at.put(pc.step, int(i));
        break;
      case PassPieceKind::kWorkspace: computes_write.put(pc.step, int(i)); break;
      case PassPieceKind::kResident: computes_read.put(pc.step, int(i)); break;
    }
  }

  // 1. Ops in semantic order; each op's accesses appended before the next op is made.
  p.ops.reserve(nops);
  p.accesses.reserve(naccesses);
  std::vector<std::pair<size_t, size_t>> spans;
  auto add = [&](FenceOpKind kind, FenceStream stream, int step, int source) -> uint32_t {
    FenceOp op;
    op.kind = kind;
    op.stream = stream;
    op.step = step;
    op.source = source;
    op.access_begin = uint32_t(p.accesses.size());
    p.ops.push_back(std::move(op));
    return uint32_t(p.ops.size() - 1);
  };
  auto access = [&](uint32_t op, size_t lo, size_t hi, bool write) {
    p.accesses.push_back({lo, hi, write});
    ++p.ops[op].access_count;
  };
  for (int s = 0; s < n; ++s) {
    for (const int* pi = pulls_at.begin(s); pi != pulls_at.end(s); ++pi) {
      const PassPiece& pc = d.pieces[size_t(*pi)];
      const uint32_t pl = add(FenceOpKind::kPull, FenceStream::kH2DCritical, s, *pi);
      access(pl, pc.offset, pc.offset + pc.bytes, true);
    }
    {
      const uint32_t co = add(FenceOpKind::kCompute, FenceStream::kCompute, s, -1);
      // A compute's reads (then its writes) as few ranges as cover the same bytes: the pieces a step reads sit
      // side by side in the arena, and one range per run of them keeps the hazard map's work per step small.
      auto covered = [&](const int* first, const int* last, bool write) {
        spans.clear();
        for (const int* pi = first; pi != last; ++pi) {
          const PassPiece& pc = d.pieces[size_t(*pi)];
          spans.push_back({pc.offset, pc.offset + pc.bytes});
        }
        std::sort(spans.begin(), spans.end());
        for (size_t k = 0; k < spans.size();) {
          size_t lo = spans[k].first, hi = spans[k].second;
          for (++k; k < spans.size() && spans[k].first <= hi; ++k) hi = std::max(hi, spans[k].second);
          access(co, lo, hi, write);
        }
      };
      covered(computes_read.begin(s), computes_read.end(s), false);
      covered(computes_write.begin(s), computes_write.end(s), true);
    }
    for (const int* pi = writebacks_at.begin(s); pi != writebacks_at.end(s); ++pi) {
      const PassPiece& pc = d.pieces[size_t(*pi)];
      const uint32_t wb = add(FenceOpKind::kWriteBack, FenceStream::kD2H, s, *pi);
      access(wb, pc.offset, pc.offset + pc.bytes, false);
    }
  }
  nops = p.ops.size();

  // 2. Hazards: every op follows each earlier op that touched its bytes in a conflicting way.  deps of op i:
  // dep_data[dep_off[i], dep_off[i + 1]), sorted.
  std::vector<uint32_t> dep_off(nops + 1, 0), dep_data;
  dep_data.reserve(p.accesses.size() * 2);
  {
    fence_detail::DeviceIntervals device;
    device.build(p.accesses);
    std::vector<fence_detail::ReaderNode> nodes;
    nodes.reserve(p.accesses.size() * 2);
    std::vector<uint32_t> deps;
    for (uint32_t i = 0; i < nops; ++i) {
      const FenceOp& op = p.ops[i];
      const bool compute = op.stream == FenceStream::kCompute;
      deps.clear();
      for (uint32_t k = op.access_begin; k < op.access_begin + op.access_count; ++k)
        device.access(k, p.accesses[k].write, i, compute, nodes, deps);
      std::sort(deps.begin(), deps.end());
      deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
      dep_data.insert(dep_data.end(), deps.begin(), deps.end());
      dep_off[i + 1] = uint32_t(dep_data.size());
    }
  }
  auto deps_of = [&](uint32_t i) {
    return std::pair<const uint32_t*, const uint32_t*>{dep_data.data() + dep_off[i], dep_data.data() + dep_off[i + 1]};
  };

  // 3. Issue windows: preferred, raised to what the dependencies allow (so no op's window is before one it waits for).
  // A compute is issued at 2s and its token recorded at 2s+1.
  auto ready_after = [&](uint32_t dep) {
    const FenceOp& o = p.ops[dep];
    return o.stream == FenceStream::kCompute ? o.window + 1 : o.window;
  };
  for (uint32_t i = 0; i < nops; ++i) {
    FenceOp& op = p.ops[i];
    const int s = op.step;
    switch (op.kind) {
      case FenceOpKind::kPull: op.window = 2 * std::max(0, s - d.pull_ahead); break;
      case FenceOpKind::kCompute: op.window = 2 * s; break;
      case FenceOpKind::kWriteBack: op.window = 2 * s + 1; break;
    }
    int earliest = op.window;
    const auto [db, de] = deps_of(i);
    for (const uint32_t* dp = db; dp != de; ++dp) earliest = std::max(earliest, ready_after(*dp));
    if (op.kind == FenceOpKind::kCompute && earliest > op.window) {
      fail(result, "fence program: compute step " + std::to_string(s) + " depends on an op issued after it");
      return result;
    }
    op.window = earliest;
  }

  // 4. Lanes: (window, semantic) order; sequence numbers.
  for (uint32_t i = 0; i < nops; ++i) p.stream_ops[size_t(p.ops[i].stream)].push_back(i);
  for (auto& v : p.stream_ops) {
    if (!std::is_sorted(v.begin(), v.end(), [&](uint32_t a, uint32_t b) { return p.ops[a].window < p.ops[b].window; }))
      std::stable_sort(v.begin(), v.end(), [&](uint32_t a, uint32_t b) { return p.ops[a].window < p.ops[b].window; });
    for (size_t k = 0; k < v.size(); ++k) p.ops[v[k]].seq = uint32_t(k) + 1;
  }

  // 5. Waits: the latest op per other stream; own-stream dependencies are the stream's order.
  for (uint32_t i = 0; i < nops; ++i) {
    FenceOp& op = p.ops[i];
    std::array<uint32_t, kFenceStreamCount> latest{};
    size_t count = 0;
    const auto [db, de] = deps_of(i);
    for (const uint32_t* dp = db; dp != de; ++dp) {
      const FenceOp& o = p.ops[*dp];
      if (o.stream == op.stream) {
        if (o.seq >= op.seq) {
          fail(result, "fence program: " + describe_op(p, i) + " depends on later " + describe_op(p, *dp) +
                           " of its own lane");
          return result;
        }
        continue;
      }
      if (!latest[size_t(o.stream)]) ++count;
      latest[size_t(o.stream)] = std::max(latest[size_t(o.stream)], o.seq);
    }
    if (!count) continue;
    op.waits.reserve(count);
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

// The predecessors of op i in the fence graph: its waits (class 1) and the previous op of its stream (class 2).
template <class Visit>
void for_each_fence_edge_into(const FenceProgram& p, uint32_t i, Visit visit) {
  const FenceOp& op = p.ops[i];
  for (const FenceRef& w : op.waits) {
    const auto& v = p.stream_ops[size_t(w.stream)];
    if (w.seq >= 1 && w.seq <= v.size()) visit(v[w.seq - 1], 1);
  }
  if (op.seq > 1) visit(p.stream_ops[size_t(op.stream)][op.seq - 2], 2);
}

// Kahn's algorithm over both edge classes.  A cycle is a deadlock: no op on it can ever start.
inline FenceVerifyResult verify_acyclic(const FenceProgram& p) {
  FenceVerifyResult r;
  const size_t n = p.ops.size();
  // Structural checks first: every reference names an op.
  for (uint32_t i = 0; i < n; ++i) {
    for (const FenceRef& w : p.ops[i].waits) {
      if (!w.valid() || w.seq > p.stream_ops[size_t(w.stream)].size()) {
        r.ok = false;
        r.error = "fence program: " + describe_op(p, i) + " waits for " + stream_name(w.stream) + "#" +
                  std::to_string(w.seq) + ", which is no op";
        return r;
      }
    }
  }
  // Successors as flat arrays (two passes: count, fill).
  std::vector<uint32_t> succ_off(n + 1, 0), indeg(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    for_each_fence_edge_into(p, i, [&](uint32_t from, int) {
      ++succ_off[from + 1];
      ++indeg[i];
    });
  }
  for (size_t i = 0; i < n; ++i) succ_off[i + 1] += succ_off[i];
  std::vector<uint32_t> succ(succ_off[n]), fill(succ_off.begin(), succ_off.end() - 1);
  for (uint32_t i = 0; i < n; ++i)
    for_each_fence_edge_into(p, i, [&](uint32_t from, int) { succ[fill[from]++] = i; });
  r.order.reserve(n);
  for (uint32_t i = 0; i < n; ++i)
    if (!indeg[i]) r.order.push_back(i);
  for (size_t head = 0; head < r.order.size(); ++head) {
    const uint32_t u = r.order[head];
    for (uint32_t k = succ_off[u]; k < succ_off[u + 1]; ++k)
      if (--indeg[succ[k]] == 0) r.order.push_back(succ[k]);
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
  static const char* kEdge[] = {"?", "wait", "lane order"};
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
    bool bad = false;
    uint32_t culprit = 0;
    for_each_fence_edge_into(p, i, [&](uint32_t from, int) {
      const FenceOp& o = p.ops[from];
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

// ---- StepExecutor's step lists as a pass description, and its stream waits from the program ---------------------
//
// StepExecutor (step_executor.h) runs a pass on two CUDA streams: the compute stream (steps in order) and one copy
// stream carrying, in issue order, pull_before_first (at start_pass), then per step i its pull_for_next (issued while
// step i runs, for step i + pull_ahead) and at end_step(i) its write-backs (each batch after compute(i)).  A pull batch
// waits for nothing on the copy stream but its order; compute(i) waits for the batch issued pull_ahead steps earlier
// (pull_before_first for the first pull_ahead steps).  Its other cross-stream waits come from the fence program of the
// pass (plan_step_fences): the latest compute a pull batch overwrites the reads of, the latest write-back a compute
// overwrites the bytes of.  An order the program needs that this issue order cannot give (a pull issued at step i
// over bytes compute(k >= i) still reads, a compute that would wait for a write-back not yet issued) refuses the pass.

// The executor's waits for step i.
struct StepFences {
  int pull_after_compute = -1;       // the copy stream waits for compute(this) before step i's pull_for_next
  int compute_after_writeback = -1;  // compute(i) waits for the write-backs of step (this)
  bool record_compute = false;       // compute(i)'s completion is recorded (a later pull or write-back waits for it)
};

// Where the step lists' pieces went.
struct StepListsMapping {
  std::vector<int> pull_issuer;  // per pass piece: the step that issues it (-1: pull_before_first; -2: not a pull)
  std::vector<char> outside_write_back;  // per step: a write-back with no arena offset (it may read any arena byte)
  int clamped = 0;  // pulls for a step past the last one (read by the virtual step)
};

// The step lists' arena pieces as a pass description: a pull issued at step i is for step i + pull_ahead and read until
// the step that releases it; an allocation likewise; workspaces; write-backs (compute(i) writes them, a D2H reads
// them); a release not matching a pull or allocation is a read at its step.  A pull issued in the last pull_ahead
// steps is for a step past the pass: the description gets one virtual step after the last, whose compute reads those
// pulls and nothing else and which the executor does not run (nothing in the pass reads those bytes).  Each such pull
// is still ordered after every real compute that reads or writes its bytes.  Pieces with no arena offset (lent
// fixed-VA ranges) touch no arena byte and are left out.
template <class Lists>
PassDescription pass_from_step_lists(const Lists& lists, StepListsMapping* mapping = nullptr) {
  constexpr size_t outside = std::numeric_limits<size_t>::max();
  PassDescription d;
  const int n = int(lists.steps.size());
  d.pull_ahead = std::max(1, int(lists.pull_ahead));
  bool past_end = false;
  for (int s = std::max(0, n - d.pull_ahead); s < n; ++s)
    for (const auto& pc : lists.steps[size_t(s)].pull_for_next)
      past_end = past_end || (pc.arena_offset != outside && pc.bytes);
  d.num_steps = past_end ? n + 1 : n;
  StepListsMapping map;
  map.outside_write_back.assign(static_cast<size_t>(n), 0);
  // Releases grouped by object (a counting sort over the objects' range, or their sorted distinct ids when sparse; each
  // group in step order), large groups sorted by the rest of the key: the first release of a piece's (object, offset,
  // arena_offset, bytes) at or after a given step ends its reads.
  struct ReleaseKey {
    size_t offset, arena, bytes;
    int step;
  };
  std::vector<ReleaseKey> release_keys;
  std::vector<int> release_objects;
  int min_object = std::numeric_limits<int>::max(), max_object = std::numeric_limits<int>::min();
  {
    size_t count = 0;
    for (int s = 0; s < n; ++s) count += lists.steps[size_t(s)].release.size();
    release_keys.reserve(count);
    release_objects.reserve(count);
  }
  for (int s = 0; s < n; ++s)
    for (const auto& r : lists.steps[size_t(s)].release) {
      release_keys.push_back({size_t(r.offset), size_t(r.arena_offset), size_t(r.bytes), s});
      release_objects.push_back(int(r.object));
      min_object = std::min(min_object, int(r.object));
      max_object = std::max(max_object, int(r.object));
    }
  const size_t nrel = release_keys.size();
  const bool dense = nrel == 0 || int64_t(max_object) - min_object <= int64_t(4 * nrel + 4096);
  std::vector<int> distinct;
  if (!dense) {
    distinct = release_objects;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
  }
  auto group_of = [&](int object) -> int64_t {  // -1: no release of the object
    if (nrel == 0) return -1;
    if (dense) return object < min_object || object > max_object ? -1 : int64_t(object) - min_object;
    const auto it = std::lower_bound(distinct.begin(), distinct.end(), object);
    return it == distinct.end() || *it != object ? -1 : int64_t(it - distinct.begin());
  };
  const size_t groups = nrel == 0 ? 0 : dense ? size_t(int64_t(max_object) - min_object + 1) : distinct.size();
  std::vector<uint32_t> group_off(groups + 1, 0), releases(nrel);  // releases: flat indices grouped by object
  for (size_t k = 0; k < nrel; ++k) ++group_off[size_t(group_of(release_objects[k])) + 1];
  for (size_t g = 0; g < groups; ++g) group_off[g + 1] += group_off[g];
  {
    std::vector<uint32_t> cursor(group_off.begin(), group_off.end() - (groups ? 1 : 0));
    for (size_t k = 0; k < nrel; ++k) releases[cursor[size_t(group_of(release_objects[k]))]++] = uint32_t(k);
  }
  constexpr size_t kScan = 16;  // groups up to this size are scanned; larger ones are sorted by key and searched
  auto key_less = [&](uint32_t x, uint32_t y) {
    const ReleaseKey& a = release_keys[x];
    const ReleaseKey& b = release_keys[y];
    if (a.offset != b.offset) return a.offset < b.offset;
    if (a.arena != b.arena) return a.arena < b.arena;
    if (a.bytes != b.bytes) return a.bytes < b.bytes;
    return x < y;
  };
  for (size_t g = 0; g < groups; ++g)
    if (group_off[g + 1] - group_off[g] > kScan)
      std::sort(releases.begin() + group_off[g], releases.begin() + group_off[g + 1], key_less);
  std::vector<char> release_matched(nrel, 0);  // by flat index
  // The first release of `pc` at or after `from`, every release of it at that step marked matched; -1 when none.
  auto take_release = [&](const auto& pc, int from) -> int {
    const int64_t g = group_of(int(pc.object));
    if (g < 0) return -1;
    auto it = releases.begin() + group_off[size_t(g)];
    const auto last = releases.begin() + group_off[size_t(g) + 1];
    const bool sorted = size_t(last - it) > kScan;
    if (sorted) {  // by (offset, arena, bytes), then in step order: start at the key's first release
      it = std::partition_point(it, last, [&](uint32_t e) {
        const ReleaseKey& k = release_keys[e];
        if (k.offset != size_t(pc.offset)) return k.offset < size_t(pc.offset);
        if (k.arena != size_t(pc.arena_offset)) return k.arena < size_t(pc.arena_offset);
        return k.bytes < size_t(pc.bytes);
      });
    }
    int at = -1;
    for (; it != last; ++it) {
      const ReleaseKey& k = release_keys[*it];
      if (k.offset != size_t(pc.offset) || k.arena != size_t(pc.arena_offset) || k.bytes != size_t(pc.bytes)) {
        if (sorted) break;
        continue;
      }
      if (k.step < from) continue;
      if (at >= 0 && k.step != at) break;
      at = k.step;
      release_matched[*it] = 1;
    }
    return at;
  };
  auto add_pull = [&](const auto& pc, int target, int issuer) {
    if (pc.arena_offset == outside || !pc.bytes) return;
    if (target >= n) {
      target = n;  // the virtual step
      ++map.clamped;
    }
    const int rel = target < n ? take_release(pc, target) : -1;
    PassPiece piece;
    piece.kind = PassPieceKind::kPull;
    piece.step = target;
    piece.offset = pc.arena_offset;
    piece.bytes = pc.bytes;
    piece.last_use = rel >= 0 ? rel : target;
    d.pieces.push_back(piece);
    map.pull_issuer.push_back(issuer);
  };
  auto add = [&](PassPiece piece) {
    d.pieces.push_back(piece);
    map.pull_issuer.push_back(-2);
  };
  for (const auto& pc : lists.pull_before_first) add_pull(pc, 0, -1);
  for (int s = 0; s < n; ++s) {
    const auto& st = lists.steps[size_t(s)];
    for (const auto& pc : st.pull_for_next) add_pull(pc, s + d.pull_ahead, s);
    for (const auto& pc : st.allocate) {
      if (pc.arena_offset == outside || !pc.bytes) continue;
      const int rel = take_release(pc, s);
      PassPiece piece;
      piece.kind = PassPieceKind::kAllocate;
      piece.step = s;
      piece.offset = pc.arena_offset;
      piece.bytes = pc.bytes;
      piece.last_use = rel >= 0 ? rel : s;
      add(piece);
    }
    if (lists.workspace_object >= 0 && st.workspace_arena_offset != outside && st.workspace_bytes) {
      PassPiece piece;
      piece.kind = PassPieceKind::kWorkspace;
      piece.step = s;
      piece.offset = st.workspace_arena_offset;
      piece.bytes = st.workspace_bytes;
      add(piece);
    }
    for (const auto& pc : st.write_back) {
      if (!pc.bytes) continue;
      if (pc.arena_offset == outside) {
        map.outside_write_back[size_t(s)] = 1;
        continue;
      }
      PassPiece piece;
      piece.kind = PassPieceKind::kWriteBack;
      piece.step = s;
      piece.offset = pc.arena_offset;
      piece.bytes = pc.bytes;
      add(piece);
    }
  }
  size_t flat = 0;  // flat release index (steps in order)
  for (int s = 0; s < n; ++s) {
    const auto& rel = lists.steps[size_t(s)].release;
    for (size_t k = 0; k < rel.size(); ++k, ++flat) {
      if (release_matched[flat] || rel[k].arena_offset == outside || !rel[k].bytes) continue;
      PassPiece piece;
      piece.kind = PassPieceKind::kResident;
      piece.step = s;
      piece.offset = rel[k].arena_offset;
      piece.bytes = rel[k].bytes;
      add(piece);
    }
  }
  if (mapping) *mapping = std::move(map);
  return d;
}

struct StepFencePlan {
  bool ok = false;
  std::string error;
  std::vector<StepFences> fences;  // per step
  size_t ops = 0, waits = 0;       // the program's
  int clamped = 0;                 // pulls for a step past the last one (read by a virtual step)
};

// The fence program of `lists` and the executor's waits from it (see above).
template <class Lists>
StepFencePlan plan_step_fences(const Lists& lists) {
  constexpr size_t outside = std::numeric_limits<size_t>::max();
  StepFencePlan plan;
  const int n = int(lists.steps.size());
  plan.fences.assign(static_cast<size_t>(n), StepFences{});
  if (n == 0) {
    plan.ok = true;
    return plan;
  }
  StepListsMapping map;
  const PassDescription d = pass_from_step_lists(lists, &map);
  plan.clamped = map.clamped;
  FenceCompileResult compiled = compile_fence_program(d);
  if (!compiled.ok) {
    plan.error = compiled.error;
    return plan;
  }
  const FenceProgram& p = compiled.program;
  const FenceVerifyResult verified = verify_fence_program(p);
  if (!verified.ok) {
    plan.error = verified.error;
    return plan;
  }
  plan.ops = p.ops.size();
  plan.waits = p.wait_count();
  const int pa = d.pull_ahead;
  auto refuse = [&](std::string why) {
    plan.error = "fence program: " + why;
    return plan;
  };
  auto issuer_of = [&](const FenceOp& op) { return map.pull_issuer[size_t(op.source)]; };
  std::vector<int> pull_need(static_cast<size_t>(n), -1), wb_need(static_cast<size_t>(n), -1);
  for (uint32_t i = 0; i < p.ops.size(); ++i) {
    const FenceOp& op = p.ops[i];
    switch (op.kind) {
      case FenceOpKind::kPull: {
        const int issuer = issuer_of(op);
        for (const FenceRef& w : op.waits) {
          const FenceOp& o = p.at(w);
          if (w.stream == FenceStream::kCompute) {
            if (o.step >= issuer)
              return refuse("the pull for step " + std::to_string(op.step) + " issued at step " +
                            std::to_string(issuer) + " overwrites bytes compute(" + std::to_string(o.step) +
                            ") still reads");
            pull_need[size_t(issuer)] = std::max(pull_need[size_t(issuer)], o.step);
          } else if (o.step >= issuer) {
            return refuse("the pull for step " + std::to_string(op.step) + " issued at step " +
                          std::to_string(issuer) + " overwrites bytes the write-back of step " +
                          std::to_string(o.step) + " reads");
          }
        }
        break;
      }
      case FenceOpKind::kCompute: {
        const int s = op.step;
        if (s >= n) break;  // a virtual step (see pass_from_step_lists)
        const int fed_by = s < pa ? -1 : s - pa;  // the latest pull batch compute(s) waits for
        for (const FenceRef& w : op.waits) {
          const FenceOp& o = p.at(w);
          if (w.stream == FenceStream::kD2H) {
            if (o.step >= s) return refuse("compute(" + std::to_string(s) + ") waits for a later write-back");
            wb_need[size_t(s)] = std::max(wb_need[size_t(s)], o.step);
          } else if (issuer_of(o) > fed_by) {
            return refuse("compute(" + std::to_string(s) + ") needs a pull issued at step " +
                          std::to_string(issuer_of(o)) + ", after the batch it waits for");
          }
        }
        break;
      }
      case FenceOpKind::kWriteBack: {
        for (const FenceRef& w : op.waits) {
          const FenceOp& o = p.at(w);
          const bool ordered = w.stream == FenceStream::kCompute ? o.step <= op.step : issuer_of(o) <= op.step;
          if (!ordered) return refuse("the write-back of step " + std::to_string(op.step) + " needs " +
                                      describe_op(p, p.index(w)) + ", issued after it");
        }
        break;
      }
    }
  }
  // A write-back with no arena offset may read any arena byte: every later compute write waits for it.
  int outside_wb = -1;
  int compute_ordered = -1;  // the latest compute the copy stream already waits for
  int copy_ordered = -1;     // the latest write-back the compute stream already waits for
  for (int s = 0; s < n; ++s) {
    const auto& st = lists.steps[size_t(s)];
    StepFences& f = plan.fences[size_t(s)];
    if (outside_wb >= 0) {
      bool writes = lists.workspace_object >= 0 && st.workspace_arena_offset != outside && st.workspace_bytes;
      for (const auto& pc : st.allocate) writes = writes || (pc.arena_offset != outside && pc.bytes);
      for (const auto& pc : st.write_back) writes = writes || (pc.arena_offset != outside && pc.bytes);
      if (writes) wb_need[size_t(s)] = std::max(wb_need[size_t(s)], outside_wb);
    }
    if (wb_need[size_t(s)] > copy_ordered) f.compute_after_writeback = copy_ordered = wb_need[size_t(s)];
    if (pull_need[size_t(s)] > compute_ordered) {
      f.pull_after_compute = compute_ordered = pull_need[size_t(s)];
      plan.fences[size_t(compute_ordered)].record_compute = true;
    }
    for (const auto& pc : st.release)
      if (pc.arena_offset == outside && pc.bytes) f.record_compute = true;  // a VMM release syncs on it
    if (!st.write_back.empty()) {
      f.record_compute = true;
      compute_ordered = s;  // the write-backs wait for compute(s) on the copy stream, ahead of later pulls
    }
    if (map.outside_write_back[size_t(s)]) outside_wb = s;
  }
  plan.ok = true;
  return plan;
}

}  // namespace flyx::cuda::paged
