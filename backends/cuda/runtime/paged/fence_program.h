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
// The compiler runs inline at the start of every paged pass (StepExecutor::start_pass: step_fences.h), so it
// is linear in the pass apart from one radix sort: device bytes are coordinate-compressed (every access's endpoints
// are known before the first hazard, so the bytes between two consecutive endpoints share one state, a flat array of
// intervals), and dependency and access arrays are flat (no allocation per op beyond its waits).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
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

// The program of a pass, or why there is none (a malformed description, an op that would wait for a later one).
FenceCompileResult compile_fence_program(const PassDescription& d);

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

// Kahn's algorithm over the waits and the streams' orders.  A cycle is a deadlock: no op on it can ever start.
FenceVerifyResult verify_acyclic(const FenceProgram& p);
// Issue windows: every op an op waits for opens no later (a compute's token: before it), so the dispatcher never
// waits for something it has not reached yet.
FenceVerifyResult verify_issue_windows(const FenceProgram& p);
// Both checks.
FenceVerifyResult verify_fence_program(const FenceProgram& p);

}  // namespace flyx::cuda::paged
