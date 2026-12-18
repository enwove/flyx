// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One engine for a pass's transfers: the bind-time FenceProgram (fence_program.h), the lane arbiter
// (transfer_arbiter.h) and the device it drives, behind TransferBackend.  The engine is plain C++: the CUDA backend
// (cuda_transfer_backend.h: copy_stream, tail_stream, d2h_stream, event pools, host workers) is one implementation, a
// discrete-event simulator in tests/backends/cuda/runtime/paged/fence_program_test.cpp is another.
//
// A pass, driven by the thread that launches compute:
//
//   engine.compile_pass(pass);           // FenceProgram + cycle check + issue-window check
//   for (int s = 0; s < n; ++s) {
//     engine.on_step_begin(s);           // opens window 2s, issues what may go
//     engine.wait_critical_for_compute(s);  // blocks until compute(s)'s inputs are issued or done; compute waits
//     ... launch step s's kernels on the compute stream ...
//     engine.on_step_end(s);             // records compute(s), opens window 2s+1 (write-backs, restores)
//   }
//   engine.finish_pass();                // everything issued and complete
//
// Outside the program: run_now (a critical H2D issued at once, e.g. a prefill's sparse K/V materialization),
// submit_bounced_d2d (a device-to-device move through a pinned bounce, e.g. a phase switch's relocation),
// register_external_offer (a PrefetchOffer's copy finished: compute waiting for it may go; nothing is re-issued).
//
// Events: the engine waits for a token only while it is in flight (never one it saw complete), so a backend may reuse
// a token's event as soon as done(token) reported it.
#pragma once

#include "backends/cuda/runtime/paged/fence_program.h"
#include "backends/cuda/runtime/paged/transfer_arbiter.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>

namespace flyx::cuda::paged {

// The work a custom op enqueues on its stream (the backend's native stream handle, e.g. a cudaStream_t).
using CustomCopy = std::function<void(void* stream)>;

// Tokens are runtime ones: (stream, n) for the n-th thing the engine put on that stream (compiled ops, chunks, custom
// ops, compute steps).  Host streams' tokens complete on a worker; GPU streams' are events.  A background restore's
// host phase takes a token of the kExternal stream (offers themselves have no runtime tokens).
class TransferBackend {
 public:
  virtual ~TransferBackend() = default;
  // Later work on GPU stream `waiter` waits for GPU token `token` (issued, not seen complete).
  virtual void stream_wait(FenceStream waiter, FenceRef token) = 0;
  // Enqueue bytes [chunk_lo, chunk_lo + chunk_bytes) of `op`'s copy on its GPU stream, then record `token`.
  virtual void enqueue_copy(const FenceOp& op, size_t chunk_lo, size_t chunk_bytes, FenceRef token) = 0;
  // Start host op `op` (or a background op's host phase) on a worker; `token` completes when it is done.
  virtual void start_host(const FenceOp& op, bool host_phase, FenceRef token) = 0;
  // Record `token` on the compute stream, after the step's kernels.
  virtual void record_compute(FenceRef token) = 0;
  // Enqueue custom work on GPU stream `stream`, then record `token`.
  virtual void enqueue_custom(FenceStream stream, const CustomCopy& work, FenceRef token) = 0;
  virtual bool done(FenceRef token) = 0;
  // Block until something in flight may have completed; `hint` names the token the engine needs most (may be none).
  virtual void wait_progress(FenceRef hint) = 0;
};

struct TransferEngineStats {
  uint64_t stream_waits = 0;        // GPU event waits made
  uint64_t skipped_waits = 0;       // waits not needed (already complete)
  uint64_t custom_ops = 0;
  uint64_t blocked_waits = 0;       // wait_progress calls
};

class TransferEngine {
 public:
  explicit TransferEngine(TransferBackend& backend, ArbiterConfig config = {});

  // Compiles `pass`, checks the program is acyclic and its issue windows consistent; false (and error()) otherwise.
  bool compile_pass(const PassDescription& pass);
  // A program compiled elsewhere (checked the same way).
  bool load_program(FenceProgram program);
  const std::string& error() const { return error_; }
  const FenceProgram& program() const { return program_; }
  const TransferArbiter& arbiter() const { return arbiter_; }
  const TransferEngineStats& stats() const { return stats_; }

  void on_step_begin(int step);
  void wait_critical_for_compute(int step);
  void on_step_end(int step);
  void finish_pass();
  // Polls completions and issues what the arbiter allows; true when anything changed.
  bool pump();

  void register_external_offer(int offer);
  // A critical host-to-device copy issued now (ahead of compiled pulls not yet issued), after `after` (runtime tokens).
  TransferToken run_now(const std::vector<FenceRef>& after, const CustomCopy& copy);
  // A device-to-device move through a pinned bounce: `d2h` on the D2H lane, then `h2d` on the critical lane.
  TransferToken submit_bounced_d2d(const std::vector<FenceRef>& after, const CustomCopy& d2h, const CustomCopy& h2d);
  bool done(TransferToken token);
  bool done(FenceRef runtime_token);

  // The runtime token of a compiled op once issued (a background op: its last chunk); invalid before.
  FenceRef token_of(uint32_t op) const { return op < tokens_.size() ? tokens_[op] : FenceRef{}; }

 private:
  struct InFlight {
    FenceRef token;
    uint32_t op = ~uint32_t(0);  // ~0: a custom op
    enum Kind : uint8_t { kOp, kChunk, kLastChunk, kHostPhase, kCompute, kCustom } kind = kOp;
  };
  FenceRef next_token(FenceStream s);
  void perform(const ArbiterAction& a);
  void make_waits(FenceStream waiter, uint32_t op);
  void await_tokens(FenceStream waiter, const std::vector<FenceRef>& after);
  bool poll();
  void retire(const InFlight& f);
  FenceRef hint() const;
  bool anything_in_flight() const;
  void block(FenceRef hint, const char* where);
  bool reset_program(FenceProgram program);

  TransferBackend& backend_;
  ArbiterConfig config_;
  FenceProgram program_;
  TransferArbiter arbiter_;
  std::string error_;
  std::vector<FenceRef> tokens_;
  std::array<uint32_t, kFenceStreamCount> next_seq_{};
  std::array<std::deque<InFlight>, kFenceStreamCount> gpu_in_flight_;  // per GPU stream, issue order
  std::vector<InFlight> host_in_flight_;
  // The latest runtime token per stream seen complete: every stream completes in its order (GPU streams are FIFO, a
  // host lane runs one op at a time, and background host phases, which take the kExternal stream's runtime tokens,
  // one at a time).
  std::array<uint32_t, kFenceStreamCount> completed_through_{};
  std::vector<char> compute_waited_;
  TransferEngineStats stats_;
};

}  // namespace flyx::cuda::paged
