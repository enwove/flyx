// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/step_workspaces.h"

#include <algorithm>

#include "core/exec/backend_message.h"

namespace flyx::exec {

using interfaces::ManifestPhase;
using interfaces::ResourceManifest;
using interfaces::ResourceStep;
using interfaces::StepKind;

namespace {

bool runs_in_workspace(const ResourceStep& st) {
  return st.phase == ManifestPhase::prefill && st.kind != StepKind::drafter_round && st.rows > 0;
}

// The rows of each chunk of `m`, a pass: its slices', each as wide as its widest step (a drafter's context may run on
// fewer).
std::vector<int32_t> rows_of_passes(const ResourceManifest& m) {
  std::map<std::pair<int, int>, int> slices;
  for (const ResourceStep& st : m.steps) {
    if (!runs_in_workspace(st)) continue;
    int& rows = slices[{st.chunk, st.slice}];
    rows = std::max(rows, st.rows);
  }
  std::vector<int32_t> out;
  for (const auto& [at, rows] : slices) {
    out.resize(std::max(out.size(), size_t(at.first) + 1), 0);
    out[size_t(at.first)] += rows;
  }
  return out;
}

void take(std::vector<uint64_t>* sizes, int32_t i, uint64_t bytes) {
  if (i < 0) return;
  if (sizes->size() <= size_t(i)) sizes->resize(size_t(i) + 1, 0);
  (*sizes)[size_t(i)] = std::max((*sizes)[size_t(i)], bytes);
}

}  // namespace

StepWorkspaces::Ask StepWorkspaces::of_backend(const flyx_backend_api* api, flyx_bmodel* m,
                                               std::vector<flyx_node> prefill_program) {
  if (!flyx_backend_has_prefill_step_workspaces(api)) return nullptr;
  return [api, m, nodes = std::move(prefill_program)](int32_t rows, int32_t pass_rows,
                                                      std::vector<flyx_step_workspace>* steps) {
    int32_t n = 0;
    steps->resize(nodes.size());
    if (api->prefill_step_workspaces(m, nodes.data(), int32_t(nodes.size()), rows, pass_rows, steps->data(), &n) != 0)
      return backend_message(api, "the backend gave no reason");
    steps->resize(size_t(n));
    return std::string();
  };
}

void StepWorkspaces::open(Ask ask) {
  std::lock_guard<std::mutex> lock(mu_);
  ask_ = std::move(ask);
  widths_.clear();
}

uint64_t StepWorkspaces::Width::of(const ResourceStep& step) const {
  const bool layer = step.kind == StepKind::layer;
  const std::vector<uint64_t>& sizes = layer ? visit : kind;
  const int i = layer ? step.visit : int(step.kind);
  return i >= 0 && size_t(i) < sizes.size() ? sizes[size_t(i)] : 0;
}

const StepWorkspaces::Width* StepWorkspaces::at(int32_t rows, int32_t pass_rows, std::string* err) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto known = widths_.find({rows, pass_rows});
  if (known != widths_.end()) return &known->second;
  std::vector<flyx_step_workspace> steps;
  if (const std::string why = ask_(rows, pass_rows, &steps); !why.empty()) {
    if (err)
      *err = "the workspaces of a pass's steps (" + std::to_string(rows) + " of " + std::to_string(pass_rows) +
             " rows): " + why;
    return nullptr;
  }
  Width w;
  // StepKind's values are flyx_res_step_kind's.
  for (const flyx_step_workspace& s : steps)
    s.kind == FLYX_RES_STEP_LAYER ? take(&w.visit, s.visit, s.bytes) : take(&w.kind, s.kind, s.bytes);
  return &widths_.emplace(std::pair{rows, pass_rows}, std::move(w)).first->second;
}

bool StepWorkspaces::state(ResourceManifest* m, std::string* err) const {
  if (!ask_) return true;
  const std::vector<int32_t> pass_rows = rows_of_passes(*m);
  std::vector<uint64_t> bytes(m->steps.size(), 0);
  std::pair<int32_t, int32_t> last{};
  const Width* w = nullptr;
  for (size_t i = 0; i < m->steps.size(); ++i) {
    const ResourceStep& st = m->steps[i];
    if (!runs_in_workspace(st)) continue;
    const std::pair<int32_t, int32_t> width{st.rows, pass_rows[size_t(st.chunk)]};
    if (!w || width != last) w = at(width.first, width.second, err);
    if (!w) return false;
    last = width;
    bytes[i] = w->of(st);
  }
  for (size_t i = 0; i < bytes.size(); ++i)
    if (runs_in_workspace(m->steps[i])) m->steps[i].workspace_bytes = bytes[i];
  return true;
}

}  // namespace flyx::exec
