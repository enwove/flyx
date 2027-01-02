// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/step_trace.h"

#include "backends/cuda/runtime/working_set.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <type_traits>

namespace flyx::cuda::paged {

namespace {

double span_ms(const StepTrace::Span& span) {
  float ms = 0.0f;
  if (span.recorded) CK(cudaEventElapsedTime(&ms, span.start, span.end));
  return double(ms);
}

// The fields of one JSON object.
class Fields {
 public:
  template <class T>
  Fields& add(const char* name, T value) {
    char number[48];
    if constexpr (std::is_floating_point_v<T>) std::snprintf(number, sizeof(number), "%.4f", double(value));
    else std::snprintf(number, sizeof(number), "%lld", static_cast<long long>(value));
    if (!text_.empty()) text_ += ", ";
    text_ += '"';
    text_ += name;
    text_ += "\": ";
    text_ += number;
    return *this;
  }
  const std::string& text() const { return text_; }

 private:
  std::string text_;
};

}  // namespace

StepTrace::Span::Span() {
  start.create(cudaEventDefault);
  end.create(cudaEventDefault);
}

void StepTrace::start(const StepLists& lists, bool timed) {
  started_ = Clock::now();
  steps_ = lists.steps.size();
  traced_ = !path_.empty();
  timed_ = timed || traced_;
  if (!timed_) return;
  if (spans_.size() < steps_ + 1) spans_.resize(steps_ + 1);
  for (Spans& s : spans_) s.pull.recorded = s.write_back.recorded = s.compute.recorded = s.wait.recorded = false;
  if (!traced_) return;
  if (pass_span_.empty()) pass_span_.resize(1);
  pass_span_[0].recorded = false;
  rows_.assign(steps_ + 1, {});
  pass_ = {};
  const ProcessMemorySample memory = sample_process_memory();
  working_set_before_ = memory.working_set_bytes;
  page_faults_before_ = memory.page_faults;
}

void StepTrace::staged(int step, size_t bytes, int64_t start_ns, int64_t end_ns, uint64_t busy_ns) {
  const double start = double(start_ns) * 1e-6, end = double(end_ns) * 1e-6;
  std::lock_guard<std::mutex> lock(staged_mu_);
  Row& r = rows_[size_t(step + 1)];
  r.stage_bytes += bytes;
  ++r.stage_jobs;
  r.stage_cpu_ms += double(busy_ns) * 1e-6;
  if (r.stage_t0_ms < 0.0 || start < r.stage_t0_ms) r.stage_t0_ms = start;
  r.stage_t1_ms = std::max(r.stage_t1_ms, end);
}

void StepTrace::add_times(StepExecStats* stats) const {
  if (!timed_) return;
  for (size_t i = 0; i <= steps_; ++i) {
    stats->h2d_ms += span_ms(spans_[i].pull);
    stats->d2h_ms += span_ms(spans_[i].write_back);
    stats->compute_ms += span_ms(spans_[i].compute);
  }
}

double StepTrace::since_start(const CudaEvent& event) const {
  float ms = 0.0f;
  return cudaEventElapsedTime(&ms, pass_span_[0].start, event) == cudaSuccess ? double(ms) : -1.0;
}

std::string StepTrace::step_text(const StepLists& lists, int step) const {
  const Row& r = rows_[size_t(step + 1)];
  const Spans& s = spans_[size_t(step + 1)];
  Fields f;
  f.add("index", step);
  if (step >= 0) {
    const StepEntry& entry = lists.steps[size_t(step)];
    f.add("kind", entry.kind).add("visit", entry.visit).add("physical_layer", entry.physical_layer);
    f.add("slice", entry.slice).add("rows", entry.rows).add("ws_bytes", entry.workspace_bytes);
  }
  const auto span = [&](const Span& of, const char* from, const char* to, const char* ms) {
    f.add(from, of.recorded ? since_start(of.start) : -1.0).add(to, of.recorded ? since_start(of.end) : -1.0);
    f.add(ms, span_ms(of));
  };
  span(s.wait, "wait_t0_ms", "wait_t1_ms", "pull_wait_gpu_ms");
  span(s.compute, "comp_t0_ms", "comp_t1_ms", "comp_ms");
  span(s.pull, "h2d_t0_ms", "h2d_t1_ms", "h2d_ms");
  f.add("h2d_bytes", r.h2d_bytes).add("h2d_ops", r.h2d_ops).add("h2d_pieces", r.h2d_pieces);
  span(s.write_back, "d2h_t0_ms", "d2h_t1_ms", "d2h_ms");
  f.add("d2h_bytes", r.d2h_bytes).add("d2h_ops", r.d2h_ops);
  f.add("stage_bytes", r.stage_bytes).add("stage_jobs", r.stage_jobs).add("stage_cpu_ms", r.stage_cpu_ms);
  f.add("stage_t0_ms", r.stage_t0_ms).add("stage_t1_ms", r.stage_t1_ms);
  f.add("begin_wall_ms", r.begin_wall_ms).add("end_wall_ms", r.end_wall_ms).add("wb_sync_ms", r.wb_sync_ms);
  f.add("ws_alloc_ms", r.ws_alloc_ms).add("pull_clear_sync_ms", r.pull_clear_sync_ms);
  f.add("stage_issue_ms", r.stage_issue_ms).add("stage_wait_ms", r.stage_wait_ms);
  f.add("pull_enqueue_ms", r.pull_enqueue_ms).add("rebind_ms", r.rebind_ms);
  f.add("end_host_alloc_ms", r.end_host_alloc_ms).add("end_vmm_rel_ms", r.end_vmm_rel_ms);
  f.add("end_hrel_ms", r.end_hrel_ms);
  f.add("end_other_ms", std::max(0.0, r.end_wall_ms - r.end_host_alloc_ms - r.end_vmm_rel_ms - r.end_hrel_ms));
  return "{" + f.text() + "}";
}

std::string StepTrace::text(const StepLists& lists, size_t stage_threads, size_t stage_ring_bytes,
                            double wall_ms) const {
  const ProcessMemorySample memory = sample_process_memory();
  Fields f;
  f.add("pass_index", passes_).add("pull_ahead", lists.pull_ahead).add("stage_ahead", lists.stage_ahead);
  f.add("stage_threads", stage_threads).add("stage_cap_bytes", stage_ring_bytes).add("n_steps", steps_);
  f.add("pass_wall_ms", wall_ms).add("pass_gpu_ms", span_ms(pass_span_[0])).add("start_pass_wall_ms", pass_.start_ms);
  f.add("stage_pool_alloc_ms", pass_.ring_ms).add("finish_drain_ms", pass_.drain_ms);
  f.add("ws_before_bytes", working_set_before_).add("ws_after_bytes", memory.working_set_bytes);
  f.add("private_after_bytes", memory.private_bytes);
  f.add("page_faults_delta", memory.page_faults - std::min(memory.page_faults, page_faults_before_));
  std::string out = "{" + f.text() + ",\n  \"before_first\": " + step_text(lists, -1) + ",\n  \"steps\": [";
  for (size_t i = 0; i < steps_; ++i) out += (i ? ",\n    " : "\n    ") + step_text(lists, int(i));
  return out + "\n  ]\n}\n";
}

void StepTrace::write(const StepLists& lists, size_t stage_threads, size_t stage_ring_bytes) {
  if (!traced_) return;
  const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - started_).count();
  const std::string trace = text(lists, stage_threads, stage_ring_bytes, wall_ms);
  const size_t dot = std::min(path_.find_last_of('.'), path_.size());
  const std::string numbered = path_.substr(0, dot) + ".pass" + std::to_string(passes_++) + path_.substr(dot);
  for (const std::string& path : {path_, numbered}) std::ofstream(path, std::ios::binary | std::ios::trunc) << trace;
}

}  // namespace flyx::cuda::paged
