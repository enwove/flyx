// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The one statement of a prefill step's temporary memory (core/exec/step_workspaces.h) over a mock backend: a layer's
// by its visit and another step's by its kind, each width of a pass asked once, a sliced pass's rows, the steps that
// have none, and a refusal that leaves the manifest as it was.  CPU only.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/step_workspaces.h"
#include "core/interfaces/resource_manifest.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::ManifestPhase;
using interfaces::ResourceManifest;
using interfaces::ResourceStep;
using interfaces::StepKind;

namespace {

// A backend whose embedding carves nothing, whose layer visit v carves 1000 (v + 1) bytes a row and one a row of the
// pass, and whose head carves 7.  A width of `refused` rows it does not run.
struct Backend {
  std::vector<std::pair<int, int>> asked;
  int refused = 0;

  static uint64_t layer(int visit, int rows, int pass_rows) { return uint64_t(1000 * (visit + 1) * rows + pass_rows); }

  exec::StepWorkspaces::Ask ask() {
    return [this](int32_t rows, int32_t pass_rows, std::vector<flyx_step_workspace>* steps) -> std::string {
      asked.emplace_back(rows, pass_rows);
      if (rows == refused) return "no room";
      *steps = {{FLYX_RES_STEP_EMBED, -1, 0},
                {FLYX_RES_STEP_LAYER, 0, layer(0, rows, pass_rows)},
                {FLYX_RES_STEP_LAYER, 1, layer(1, rows, pass_rows)},
                {FLYX_RES_STEP_HEAD, -1, 7}};
      return {};
    };
  }
};

ResourceStep step(StepKind kind, int visit, int rows, int chunk = 0, int slice = 0) {
  ResourceStep st;
  st.kind = kind;
  st.visit = visit;
  st.rows = rows;
  st.chunk = chunk;
  st.slice = slice;
  return st;
}

// A pass of each of `chunks`, its rows the sum of its slices': two layer visits over the slices, and a head at the end.
ResourceManifest passes(const std::vector<std::vector<int>>& chunks) {
  ResourceManifest m;
  for (int c = 0; c < int(chunks.size()); ++c) {
    const std::vector<int>& slices = chunks[size_t(c)];
    for (int j = 0; j < int(slices.size()); ++j) m.steps.push_back(step(StepKind::embed, -1, slices[size_t(j)], c, j));
    for (int v = 0; v < 2; ++v)
      for (int j = 0; j < int(slices.size()); ++j)
        m.steps.push_back(step(StepKind::layer, v, slices[size_t(j)], c, j));
  }
  m.steps.push_back(step(StepKind::head, -1, chunks.back().back(), int(chunks.size()) - 1,
                         int(chunks.back().size()) - 1));
  return m;
}

void test_states_each_step() {
  Backend backend;
  exec::StepWorkspaces workspaces;
  workspaces.open(backend.ask());
  ResourceManifest m = passes({{8192}, {65}});
  m.steps[1].workspace_bytes = 5;  // whatever a step held
  std::string err;
  check(workspaces.state(&m, &err) && err.empty(), "stated (" + err + ")");
  for (const ResourceStep& st : m.steps) {
    const uint64_t want = st.kind == StepKind::layer  ? Backend::layer(st.visit, st.rows, st.rows)
                          : st.kind == StepKind::head ? 7
                                                      : 0;
    check(st.workspace_bytes == want, "a step of " + std::to_string(st.rows) + " rows states what the backend carves");
  }
  const std::vector<std::pair<int, int>> once{{8192, 8192}, {65, 65}};
  check(backend.asked == once, "each width is asked once");
  check(workspaces.state(&m, &err) && backend.asked == once, "and never again");
  workspaces.open(backend.ask());
  check(workspaces.state(&m, &err) && backend.asked.size() == 4, "a new open asks anew");
}

void test_sliced_passes() {
  Backend backend;
  exec::StepWorkspaces workspaces;
  workspaces.open(backend.ask());
  // The tail is a pass of its own rows, not of the first one's.
  ResourceManifest m = passes({{8192, 8192}, {8192, 74}});
  std::string err;
  check(workspaces.state(&m, &err), "stated (" + err + ")");
  for (const ResourceStep& st : m.steps)
    if (st.kind == StepKind::layer)
      check(st.workspace_bytes == Backend::layer(st.visit, st.rows, st.chunk == 0 ? 16384 : 8266),
            "a slice's step is stated in the pass of its chunk's rows");
  check(backend.asked == std::vector<std::pair<int, int>>{{8192, 16384}, {8192, 8266}, {74, 8266}},
        "one question for each width in each pass");
}

// A drafter's context runs on the rows its ring keeps, which leave the pass its own.
void test_narrower_context() {
  Backend backend;
  exec::StepWorkspaces workspaces;
  workspaces.open(backend.ask());
  ResourceManifest m = passes({{4096}});
  m.steps.push_back(step(StepKind::drafter_context, -1, 512));
  std::string err;
  check(workspaces.state(&m, &err), "stated (" + err + ")");
  check(backend.asked == std::vector<std::pair<int, int>>{{4096, 4096}, {512, 4096}},
        "the context's rows are asked in the pass of the steps beside it");
  check(m.steps.back().workspace_bytes == 0, "a step the backend does not open has no workspace");
}

void test_steps_without() {
  Backend backend;
  exec::StepWorkspaces workspaces;
  ResourceManifest m = passes({{256}});
  std::string err;
  check(workspaces.state(&m, &err) && m.steps[1].workspace_bytes == 0, "no backend to ask: none");
  workspaces.open(backend.ask());
  for (ResourceStep& st : m.steps) st.phase = ManifestPhase::decode;
  m.steps.push_back(step(StepKind::drafter_round, -1, 8));
  ResourceManifest empty;
  empty.refusal = "the model says no";
  check(workspaces.state(&m, &err) && workspaces.state(&empty, &err) && backend.asked.empty(),
        "a round's steps and a refused manifest's are not asked");
}

void test_refusal_moves_nothing() {
  Backend backend;
  backend.refused = 74;
  exec::StepWorkspaces workspaces;
  workspaces.open(backend.ask());
  ResourceManifest m = passes({{64}, {74}});
  for (ResourceStep& st : m.steps) st.workspace_bytes = 5;
  std::string err;
  check(!workspaces.state(&m, &err), "a refused width refuses the manifest");
  check(err.find("74 of 74 rows") != std::string::npos && err.find("no room") != std::string::npos,
        "the error names the width and the backend's reason: " + err);
  for (const ResourceStep& st : m.steps) check(st.workspace_bytes == 5, "no step of a refused manifest is changed");
}

}  // namespace

int main() {
  test_states_each_step();
  test_sliced_passes();
  test_narrower_context();
  test_steps_without();
  test_refusal_moves_nothing();
  return flyx::test::finish("step_workspaces_test");
}
