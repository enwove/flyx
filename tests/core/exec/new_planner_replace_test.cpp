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
int reject_rc = -1;
int reject_remaining = 0;  // <= 0: always reject when reject_phase matches; > 0: reject that many times
const char* reject_msg = "injected plan rejection";
int opens = 0;
int prefill_calls = 0;
bool rejected = false;

int publish_prefill(flyx_bmodel* m, const flyx_res_pass_plan* plan) {
  if (plan) {
    phases.push_back(0);
    if (reject_phase == 0 && reject_remaining != 0) {
      if (reject_remaining > 0) --reject_remaining;
      rejected = true;
      return reject_rc;
    }
  }
  return cpu->enter_prefill(m, plan);
}
int publish_decode(flyx_bmodel* m, const flyx_res_pass_plan* plan) {
  if (plan) {
    phases.push_back(1);
    if (reject_phase == 1 && reject_remaining != 0) {
      if (reject_remaining > 0) --reject_remaining;
      rejected = true;
      return reject_rc;
    }
  }
  return cpu->enter_decode(m, plan);
}

void run(const char* path, const EngineOptions& options, int refuse) {
  Engine engine;
  std::string err;
  opens = 0;
  reject_phase = -1;
  reject_rc = -1;
  reject_remaining = -1;
  reject_msg = "injected plan rejection";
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

void run_typed_oom_retry(const char* path, const EngineOptions& options) {
  Engine engine;
  std::string err;
  reject_phase = -1;
  reject_remaining = 0;
  rejected = false;
  if (!engine.load(path, options, &err)) return check(false, "load tiny model for OOM retry: " + err);

  auto run_once = [&](int rc_code, int fail_count, const char* msg, std::vector<int32_t>* out_ids,
                      int* out_enter_prefills) {
    Session session(&engine);
    if (!session.init(&err)) {
      check(false, "init session for OOM retry: " + err);
      return -1;
    }
    phases.clear();
    prefill_calls = 0;
    rejected = false;
    reject_phase = 0;
    reject_rc = rc_code;
    reject_remaining = fail_count;
    reject_msg = msg;
    GenerateRequest request;
    request.prompt.assign(32, 7);
    request.max_new_tokens = 4;
    request.ignore_eos = true;
    out_ids->clear();
    GenerateResult result;
    const int rc = generate(session, request, [&](std::string_view, const int32_t* t, int n) {
      out_ids->insert(out_ids->end(), t, t + n);
      return true;
    }, &result, &err);
    *out_enter_prefills = int(std::count(phases.begin(), phases.end(), 0));
    reject_phase = -1;
    reject_remaining = 0;
    return rc;
  };

  std::vector<int32_t> base_ids, ids;
  int pcalls = 0;
  check(run_once(0, 0, "", &base_ids, &pcalls) == 0 && base_ids.size() == 4, "OOM retry baseline succeeds");

  // Single FLYX_ERR_HOST_OOM with generic message retries once and reproduces baseline tokens.
  check(run_once(FLYX_ERR_HOST_OOM, 1, "pinned budget short", &ids, &pcalls) == 0 && ids == base_ids && pcalls == 2,
        "FLYX_ERR_HOST_OOM retries enter_prefill once regardless of message text");

  // Single FLYX_ERR_OOM with generic message retries once and reproduces baseline tokens.
  check(run_once(FLYX_ERR_OOM, 1, "device short", &ids, &pcalls) == 0 && ids == base_ids && pcalls == 2,
        "FLYX_ERR_OOM retries enter_prefill once regardless of message text");

  // Persistent FLYX_ERR_HOST_OOM retries at most once (2 total enter_prefill calls) and fails cleanly.
  check(run_once(FLYX_ERR_HOST_OOM, 5, "persistent host oom", &ids, &pcalls) != 0 && pcalls == 2,
        "persistent FLYX_ERR_HOST_OOM stops after a single retry");

  // Generic -1 with legacy OOM substrings does NOT retry (proves substring matching is removed).
  check(run_once(-1, 1, "out of memory: setting host+device access: pinned allocation refused", &ids, &pcalls) != 0 &&
            pcalls == 1,
        "generic -1 with OOM substrings never triggers OOM retry");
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
  probe.last_error = []() { return rejected ? reject_msg : cpu->last_error(); };
  probe.prefill_ex = [](flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
    ++prefill_calls;
    return cpu->prefill_ex(p, s, in, g);
  };
  register_builtin_backend("test-publication", entry);
  options.backend = "test-publication";
  for (int phase : {-1, 0, 1}) run(argv[1], options, phase);
  run_typed_oom_retry(argv[1], options);
  return test::finish("new_planner_replace_test");
}
