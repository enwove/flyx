// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Exercise real request-time layout changes without the retired placement or trace switches.
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/session/session.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {
const flyx_backend_api* cpu;
flyx_backend_api probe;
const flyx_backend_api* entry() { return &probe; }
std::vector<int> phases;
int reject_phase = -1;
int opens = 0;
int prefill_calls = 0;
bool rejected = false;

int publish_prefill(flyx_bmodel* m, const flyx_res_pass_plan* plan) {
  if (plan) {
    phases.push_back(0);
    if (reject_phase == 0) {
      rejected = true;
      return -1;
    }
  }
  return cpu->enter_prefill(m, plan);
}
int publish_decode(flyx_bmodel* m, const flyx_res_pass_plan* plan) {
  if (plan) {
    phases.push_back(1);
    if (reject_phase == 1) {
      rejected = true;
      return -1;
    }
  }
  return cpu->enter_decode(m, plan);
}

void run(const char* path, const EngineOptions& options, int refuse) {
  Engine engine;
  std::string err;
  opens = 0;
  reject_phase = -1;
  rejected = false;
  if (!engine.load(path, options, &err)) return check(false, "load tiny model: " + err);
  check(engine.unified_loop_available(), "use the unified execution loop");
  const auto* model = engine.bmodel();
  reject_phase = refuse;
  std::vector<int32_t> baseline;
  for (const int rows : {85, 17, 85}) {
    Session session(&engine);
    if (!session.init(&err)) return check(false, "init session: " + err);
    phases.clear();
    prefill_calls = 0;
    exec::PrefillPreview preview;
    const auto step = Generation::preview_prefill(engine, rows, preview);
    check(step.ok && step.passes && phases.empty(), "preview leaves the current layout intact: " + step.error);
    GenerateRequest request;
    request.prompt.assign(rows, 7);
    request.max_new_tokens = 4;
    request.ignore_eos = true;
    std::vector<int32_t> ids;
    GenerateResult result;
    const int rc = generate(session, request, [&](std::string_view, const int32_t* t, int n) {
      ids.insert(ids.end(), t, t + n);
      return true;
    }, &result, &err);
    check(opens == 1 && engine.bmodel() == model, "changing placement never reopens the model");
    if (refuse >= 0) {
      check(rejected && rc != 0 && err.find("injected") != std::string::npos,
            "surface the backend rejection: " + err);
      check(!phases.empty() && phases.back() == refuse && std::count(phases.begin(), phases.end(), refuse) == 1,
            "no retry after a failed publication");
      if (refuse == 0) check(prefill_calls == 0 && ids.empty(), "never prefill with stale placement");
      return;
    }
    check(rc == 0 && ids.size() == 4, "decode after switching layout: " + err);
    check(phases.size() >= 2 && phases.front() == 0 && phases.back() == 1,
          "prefill publishes first and returns to decode");
    check(step.passes && step.passes->passes() == prefill_calls, "execution uses the previewed split");
    if (rows == 85) {
      if (baseline.empty()) baseline = ids;
      else check(ids == baseline, "an intervening short request preserves long-request tokens");
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  EngineOptions options;
  options.backend = "cpu_ref";
  options.max_ctx = 128;
  options.ctx_given = true;
  options.prefill_chunk = 32;
  options.speculative = false;
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(options, &lib, &cpu, &device, &err)) {
    check(false, err);
    return test::finish("new_planner_replace_test");
  }
  probe = *cpu;
  probe.open = [](const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
    ++opens;
    return cpu->open(desc, opts, out);
  };
  probe.enter_prefill = publish_prefill;
  probe.enter_decode = publish_decode;
  probe.last_error = []() { return rejected ? "injected plan rejection" : cpu->last_error(); };
  probe.prefill_ex = [](flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
    ++prefill_calls;
    return cpu->prefill_ex(p, s, in, g);
  };
  register_builtin_backend("test-publication", entry);
  options.backend = "test-publication";
  for (int phase : {-1, 0, 1}) run(argv[1], options, phase);
  return test::finish("new_planner_replace_test");
}
