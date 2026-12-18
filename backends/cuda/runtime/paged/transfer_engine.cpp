// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace flyx::cuda::paged {

TransferEngine::TransferEngine(TransferBackend& backend, ArbiterConfig config) : backend_(backend), config_(config) {}

bool TransferEngine::compile_pass(const PassDescription& pass) {
  FenceCompileResult compiled = compile_fence_program(pass);
  if (!compiled.ok) {
    error_ = compiled.error;
    return false;
  }
  return reset_program(std::move(compiled.program));
}

bool TransferEngine::load_program(FenceProgram program) { return reset_program(std::move(program)); }

bool TransferEngine::reset_program(FenceProgram program) {
  if (anything_in_flight()) {
    error_ = "transfer engine: the previous pass still has transfers in flight (finish_pass first)";
    return false;
  }
  const FenceVerifyResult verified = verify_fence_program(program);
  if (!verified.ok) {
    error_ = verified.error;
    return false;
  }
  program_ = std::move(program);
  arbiter_.reset(&program_, config_);
  tokens_.assign(program_.ops.size(), FenceRef{});
  compute_waited_.assign(size_t(program_.num_steps), 0);
  error_.clear();
  return true;
}

FenceRef TransferEngine::next_token(FenceStream s) { return {s, ++next_seq_[size_t(s)]}; }

bool TransferEngine::done(FenceRef t) {
  if (!t.valid()) return true;
  return t.seq <= completed_through_[size_t(t.stream)];
}

bool TransferEngine::done(TransferToken t) {
  if (!t.valid()) return true;
  pump();
  return done(fence_ref(t));
}

bool TransferEngine::anything_in_flight() const {
  if (!host_in_flight_.empty()) return true;
  for (const auto& q : gpu_in_flight_)
    if (!q.empty()) return true;
  return false;
}

FenceRef TransferEngine::hint() const {
  if (!host_in_flight_.empty()) return host_in_flight_.front().token;
  for (FenceStream s : {FenceStream::kH2DCritical, FenceStream::kD2H, FenceStream::kCompute,
                        FenceStream::kH2DBackground}) {
    const auto& q = gpu_in_flight_[size_t(s)];
    if (!q.empty()) return q.front().token;
  }
  return {};
}

void TransferEngine::block(FenceRef wanted, const char* where) {
  if (!anything_in_flight()) {
    throw std::logic_error(std::string("transfer engine: stalled in ") + where +
                           ": nothing is in flight and nothing may be issued (window " +
                           std::to_string(arbiter_.window()) + ")");
  }
  ++stats_.blocked_waits;
  backend_.wait_progress(wanted.valid() ? wanted : hint());
}

void TransferEngine::retire(const InFlight& f) {
  uint32_t& through = completed_through_[size_t(f.token.stream)];
  through = std::max(through, f.token.seq);
  switch (f.kind) {
    case InFlight::kOp:
    case InFlight::kCompute: arbiter_.complete(f.op); break;
    case InFlight::kChunk: arbiter_.chunk_complete(f.op, false); break;
    case InFlight::kLastChunk: arbiter_.chunk_complete(f.op, true); break;
    case InFlight::kHostPhase: arbiter_.host_phase_complete(f.op); break;
    case InFlight::kCustom:
      if (f.token.stream == FenceStream::kH2DCritical) arbiter_.custom_critical(-1);
      break;
  }
}

bool TransferEngine::poll() {
  bool changed = false;
  for (auto& q : gpu_in_flight_) {
    while (!q.empty() && backend_.done(q.front().token)) {
      const InFlight f = q.front();
      q.pop_front();
      retire(f);
      changed = true;
    }
  }
  for (size_t i = 0; i < host_in_flight_.size();) {
    if (backend_.done(host_in_flight_[i].token)) {
      const InFlight f = host_in_flight_[i];
      host_in_flight_.erase(host_in_flight_.begin() + std::ptrdiff_t(i));
      retire(f);
      changed = true;
    } else {
      ++i;
    }
  }
  return changed;
}

bool TransferEngine::pump() {
  if (program_.ops.empty() && !anything_in_flight()) return false;
  bool any = false;
  for (;;) {
    bool changed = poll();
    while (const ArbiterAction a = arbiter_.next()) {
      perform(a);
      changed = true;
    }
    if (!changed) break;
    any = true;
  }
  return any;
}

// GPU waits for `op` on `waiter`: one per stream it depends on, skipped when that op already completed.  The arbiter
// issued `op` only once every GPU op it waits for was issued and every host op completed.
void TransferEngine::make_waits(FenceStream waiter, uint32_t op) {
  for (const FenceRef& w : program_.ops[op].waits) {
    const uint32_t target = program_.index(w);
    if (stream_on_host(w.stream) || arbiter_.completed(target)) {
      ++stats_.skipped_waits;
      continue;
    }
    const FenceRef token = tokens_[target];
    if (!token.valid()) {
      throw std::logic_error("transfer engine: " + describe_op(program_, op) + " would wait for " +
                             describe_op(program_, target) + ", which was not issued");
    }
    if (done(token)) {
      ++stats_.skipped_waits;
      continue;
    }
    backend_.stream_wait(waiter, token);
    ++stats_.stream_waits;
  }
}

void TransferEngine::perform(const ArbiterAction& a) {
  const FenceOp& op = program_.ops[a.op];
  switch (a.kind) {
    case ArbiterActionKind::kIssue: {
      make_waits(op.stream, a.op);
      const FenceRef t = next_token(op.stream);
      tokens_[a.op] = t;
      backend_.enqueue_copy(op, 0, op.bytes, t);
      gpu_in_flight_[size_t(op.stream)].push_back({t, a.op, InFlight::kOp});
      break;
    }
    case ArbiterActionKind::kIssueChunk: {
      if (a.first_chunk) make_waits(op.stream, a.op);
      const FenceRef t = next_token(op.stream);
      if (a.last_chunk) tokens_[a.op] = t;
      backend_.enqueue_copy(op, a.chunk_lo, a.chunk_bytes, t);
      gpu_in_flight_[size_t(op.stream)].push_back({t, a.op, a.last_chunk ? InFlight::kLastChunk : InFlight::kChunk});
      break;
    }
    case ArbiterActionKind::kStartHost: {
      const FenceRef t = next_token(op.stream);
      tokens_[a.op] = t;
      host_in_flight_.push_back({t, a.op, InFlight::kOp});
      backend_.start_host(op, false, t);
      break;
    }
    case ArbiterActionKind::kStartHostPhase: {
      const FenceRef t = next_token(FenceStream::kExternal);
      host_in_flight_.push_back({t, a.op, InFlight::kHostPhase});
      backend_.start_host(op, true, t);
      break;
    }
    case ArbiterActionKind::kNone: break;
  }
}

void TransferEngine::on_step_begin(int step) {
  if (step < 0 || step >= program_.num_steps) throw std::out_of_range("transfer engine: on_step_begin step");
  arbiter_.open_window(2 * step);
  pump();
}

void TransferEngine::wait_critical_for_compute(int step) {
  if (step < 0 || step >= program_.num_steps) throw std::out_of_range("transfer engine: wait_critical step");
  if (compute_waited_[size_t(step)]) return;
  arbiter_.open_window(2 * step);
  for (;;) {
    pump();
    if (arbiter_.compute_ready(step)) break;
    block({}, "wait_critical_for_compute");
  }
  make_waits(FenceStream::kCompute, program_.compute_op[size_t(step)]);
  compute_waited_[size_t(step)] = 1;
}

void TransferEngine::on_step_end(int step) {
  if (step < 0 || step >= program_.num_steps) throw std::out_of_range("transfer engine: on_step_end step");
  if (!compute_waited_[size_t(step)]) wait_critical_for_compute(step);
  const uint32_t op = program_.compute_op[size_t(step)];
  const FenceRef t = next_token(FenceStream::kCompute);
  tokens_[op] = t;
  backend_.record_compute(t);
  arbiter_.compute_issued(step);
  gpu_in_flight_[size_t(FenceStream::kCompute)].push_back({t, op, InFlight::kCompute});
  arbiter_.open_window(2 * step + 1);
  pump();
}

void TransferEngine::finish_pass() {
  arbiter_.open_window(std::numeric_limits<int>::max());
  for (;;) {
    pump();
    if ((program_.ops.empty() || arbiter_.all_complete()) && !anything_in_flight()) break;
    block({}, "finish_pass");
  }
}

void TransferEngine::register_external_offer(int offer) {
  arbiter_.register_external_offer(offer);
  pump();
}

void TransferEngine::await_tokens(FenceStream waiter, const std::vector<FenceRef>& after) {
  for (const FenceRef& a : after) {
    if (!a.valid() || done(a)) continue;
    if (a.seq > next_seq_[size_t(a.stream)])
      throw std::logic_error(std::string("transfer engine: a wait for a token not issued on ") + stream_name(a.stream));
    if (stream_on_host(a.stream)) {
      while (!done(a)) {
        if (!pump()) block(a, "a custom op's host dependency");
      }
      continue;
    }
    backend_.stream_wait(waiter, a);
    ++stats_.stream_waits;
  }
}

TransferToken TransferEngine::run_now(const std::vector<FenceRef>& after, const CustomCopy& copy) {
  await_tokens(FenceStream::kH2DCritical, after);
  const FenceRef t = next_token(FenceStream::kH2DCritical);
  backend_.enqueue_custom(FenceStream::kH2DCritical, copy, t);
  arbiter_.custom_critical(+1);
  gpu_in_flight_[size_t(FenceStream::kH2DCritical)].push_back({t, ~uint32_t(0), InFlight::kCustom});
  ++stats_.custom_ops;
  return {TransferLane::kH2DCritical, t.seq};
}

TransferToken TransferEngine::submit_bounced_d2d(const std::vector<FenceRef>& after, const CustomCopy& d2h,
                                                 const CustomCopy& h2d) {
  await_tokens(FenceStream::kD2H, after);
  const FenceRef out = next_token(FenceStream::kD2H);
  backend_.enqueue_custom(FenceStream::kD2H, d2h, out);
  gpu_in_flight_[size_t(FenceStream::kD2H)].push_back({out, ~uint32_t(0), InFlight::kCustom});
  const FenceRef in = next_token(FenceStream::kH2DCritical);
  backend_.stream_wait(FenceStream::kH2DCritical, out);
  ++stats_.stream_waits;
  backend_.enqueue_custom(FenceStream::kH2DCritical, h2d, in);
  arbiter_.custom_critical(+1);
  gpu_in_flight_[size_t(FenceStream::kH2DCritical)].push_back({in, ~uint32_t(0), InFlight::kCustom});
  stats_.custom_ops += 2;
  return {TransferLane::kH2DCritical, in.seq};
}

}  // namespace flyx::cuda::paged
