// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A CUDA-shaped backend with cpu_ref storage, no exact-open ABI and observable failure points.
#include <cstdlib>
#include <memory>
#include <string>

#include "core/exec/engine.h"
#include "core/interfaces/options.h"
#include "core/os/env.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {
const flyx_backend_api* host;
flyx_backend_api probe;
int opens, closes, reserves, publishes;
int reject_phase;
bool skeleton;
const flyx_backend_api* entry() { return &probe; }

void planner_env(bool on) {
#ifdef _WIN32
  _putenv_s(env::kUseNewPlanner, on ? "1" : "");
#else
  if (on) setenv(env::kUseNewPlanner, "1", 1);
  else unsetenv(env::kUseNewPlanner);
#endif
}
}  // namespace

int main(int argc, char** argv) {
  const bool cuda = argc == 2 && std::string(argv[1]) == "--cuda";
  if (!cuda && argc != 3) return 2;
  EngineOptions o;
  o.backend = cuda ? "cuda" : "cpu_ref";
  o.max_ctx = 512;
  o.speculative = false;
  o.drafter = "none";
  std::unique_ptr<os::DynLib> lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(o, &lib, &host, &device, &err)) {
    check(false, err);
    return test::finish("unified_load");
  }
  if (cuda) {
    check(!host->open_layout && !host->open_layout_with_pinned_room, "CUDA exposes no legacy open hooks");
    flyx_model_desc desc{};
    for (const char* options : {"", "paged_skeleton=0", "paged_skeleton=1,gpu_layers=1",
                                "paged_skeleton=1,expert_path=cpu"}) {
      flyx_open_options oo{};
      oo.options = options;
      flyx_bmodel* m = nullptr;
      const int rc = host->open(&desc, &oo, &m);
      check(rc != 0 && !m && std::string(host->last_error()).find("CUDA") != std::string::npos,
            std::string("production CUDA rejects legacy open with ") + options);
      if (m) host->close(m);
    }
    return test::finish("cuda_unified_load");
  }
  probe = *host;
  probe.name = "cuda";
  probe.open = [](const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
    ++opens;
    skeleton = opts && opts->options && interfaces::backend_opt_get(opts->options, "paged_skeleton") == "1";
    if (reject_phase == -1) return -1;
    auto copy = *opts;
    copy.options = nullptr;
    return host->open(desc, &copy, out);
  };
  probe.close = [](flyx_bmodel* m) { ++closes; host->close(m); };
  probe.seq_kv_geometry = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* size,
                             int32_t* homes, int32_t n) {
    int rc = host->seq_kv_geometry(m, layout, size, homes, n);
    if (!rc) size->kv_cap += 2 * FLYX_MAX_ROWS;
    return rc;
  };
  probe.last_error = []() { return "injected plan rejection"; };
  probe.set_resource_plan = [](flyx_bmodel* m, const flyx_resource_plan* plan) {
    if (plan && plan->phase == 3) ++reserves;
    if (plan && plan->phase == 2) ++publishes;
    if (plan && int(plan->phase) == reject_phase) return -1;
    return host->set_resource_plan(m, plan);
  };
  register_builtin_backend("unified-probe", entry);
  check(!flyx_backend_has_exact_load(&probe), "fixture has no legacy exact-open hooks");
  bool without_tree = false;
  for (const auto path : {argv[1], argv[2]}) {
    auto e = std::make_unique<Engine>();
    const bool ok = e->load(path, o, &err);
    check(ok && !e->new_planner_active(), "host materialization through unified load: " + err);
    if (ok && path == argv[2]) without_tree = !e->model().model_tree();
  }

  // The 4096-token fixture has a known per-position footprint. Give two sessions room
  // for exactly 1537 positions each, including the fixed state. No 1K rounding.
  {
    auto e = std::make_unique<Engine>();
    auto automatic = o;
    automatic.max_ctx = 0;
    if (!e->load(argv[1], automatic, &err)) {
      check(false, err);
      return test::finish("unified_load");
    }
    check(e->options().max_ctx == 4096, "an omitted context is capped by the training length");
    auto layout = e->full_session().layout;
    layout.max_ctx = 1537;
    flyx_seq_size size{};
    check(host->seq_size(e->bmodel(), &layout, &size) == 0 && size.host > 0, "host cache has a physical bill");
    automatic.kv_ram = 2 * size.host;
    for (bool explicit_max : {false, true}) {
      auto fitted = std::make_unique<Engine>();
      automatic.ctx_given = automatic.ctx_max = explicit_max;
      const bool ok = fitted->load(argv[1], automatic, &err, 2);
      check(ok && fitted->options().max_ctx == 1537 && fitted->full_session().layout.max_ctx == 1537 &&
                fitted->budget().layout.max_ctx == 1537 && fitted->full_session().size.host == size.host,
            "automatic context fits two sessions at the exact host boundary: " + err);
    }
    auto exact = std::make_unique<Engine>();
    automatic.ctx_max = false;
    automatic.max_ctx = 1538;
    const bool loaded = exact->load(argv[1], automatic, &err, 2);
    check(!loaded && !exact->bmodel() && err.find("--ctx 1538") != std::string::npos,
          "one more token must fail without shrinking: " + err);
    automatic.max_ctx = 5000;
    automatic.kv_ram = 0;
    check(exact->load(argv[1], automatic, &err) && exact->options().max_ctx == 5000,
          "an explicit length can exceed the training length when it fits: " + err);
  }

  o.backend = "unified-probe";
  auto reject = [&](const char* model, EngineOptions options, std::string why) {
    auto e = std::make_unique<Engine>();
    err.clear();
    const bool ok = e->load(model, options, &err);
    check(!ok && !e->bmodel() && err.find(why) != std::string::npos, "expected " + why + ", got " + err);
  };
  if (without_tree) reject(argv[2], o, "ModelTree");
  for (const char* opt : {"gpu_layers=0", "gpu_experts=1", "expert_direct=0", "expert_profile=auto",
                          "cost_fit=on", "cost_switch=on", "cost_fit_long=1", "expert_path=cpu",
                          "expert_pack=legacy", "paged_skeleton=0", "prefill_layer_major=1"}) {
    auto options = o;
    options.backend_options = opt;
    reject(argv[1], options, std::string(opt).substr(0, std::string(opt).find('=')));
  }
  auto cap = o;
  cap.gpu_layers = 0;
  reject(argv[1], cap, "--gpu-layers");
  cap = o;
  cap.gpu_experts = 0;
  reject(argv[1], cap, "--gpu-experts");
  cap = o;
  cap.joint_fit = "on";
  reject(argv[1], cap, "--joint-fit");
  cap = o;
  cap.plan_switch = "off";
  reject(argv[1], cap, "--plan-switch");
  cap = o;
  cap.plan_live = true;
  reject(argv[1], cap, "FLYX_PLAN");
  cap = o;
  cap.plan_trace_path = "retired.trace";
  reject(argv[1], cap, "--plan-trace");
  planner_env(true);
  reject(argv[1], o, "FLYX_USE_NEW_PLANNER");
  planner_env(false);
  const auto publish = probe.set_resource_plan;
  probe.set_resource_plan = nullptr;
  reject(argv[1], o, "set_resource_plan");
  check(opens == 0, "unsupported inputs are refused before backend open");
  probe.set_resource_plan = publish;
  for (const char* name : {"", "all", "dflash2", "mtp"}) {
    auto drafted = o;
    drafted.drafter = name;
    drafted.speculative = true;
    opens = closes = reserves = publishes = 0;
    reject_phase = -1;
    reject(argv[1], drafted, "injected plan rejection");
    check(opens == 1 && !closes && !reserves && !publishes, "open failure cannot replace or drop a drafter");
  }
  for (int phase : {3, 2}) {
    opens = closes = reserves = publishes = 0;
    skeleton = false;
    reject_phase = phase;
    reject(argv[1], o, "injected plan rejection");
    check(opens == 1 && skeleton && closes == 1, "one skeleton open, one close, no fallback");
    check(reserves == 1 && publishes == (phase == 2 ? 1 : 0), "stop at the failed publish");
  }
  return test::finish("unified_load");
}
