// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Retired trace options must fail before any file is created.
#include <cstdlib>
#include <filesystem>
#include <string>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/os/env.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
namespace fs = std::filesystem;

namespace {

struct ScopedEnv {
  std::string key;
  bool had = false;
  std::string prev;
  ScopedEnv(const char* k, const char* v) : key(k) {
    if (const char* cur = std::getenv(k)) {
      had = true;
      prev = cur;
    }
    set(v);
  }
  ~ScopedEnv() { set(had ? prev.c_str() : nullptr); }
  void set(const char* v) {
#ifdef _WIN32
    _putenv_s(key.c_str(), v ? v : "");
#else
    if (v) setenv(key.c_str(), v, 1);
    else unsetenv(key.c_str());
#endif
  }
};

void test_retired_trace_and_preview(const std::string& model_path) {
  const fs::path tmp_dir = fs::temp_directory_path() / "flyx-plan-trace-real-e2e";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir, ec);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code e;
      fs::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const auto trace = tmp_dir / "retired.jsonl";
  EngineOptions options;
  options.backend = "cpu_ref";
  options.max_ctx = 128;
  options.prefill_chunk = 32;
  options.speculative = false;
  options.plan_trace_path = trace.string();
  ScopedEnv off(env::kUseNewPlanner, nullptr);
  Engine engine;
  std::string err;
  const bool accepted = engine.load(model_path, options, &err);
  check(!accepted && !engine.bmodel() && err.find("--plan-trace") != std::string::npos &&
            err.find("solve-plan") != std::string::npos, "trace refusal names the replacement: " + err);
  check(!fs::exists(trace), "refusing the retired option creates no file");
  options.plan_trace_path.clear();
  if (!engine.load(model_path, options, &err)) return check(false, "load after trace refusal: " + err);
  exec::PrefillPreview preview;
  const auto step = Generation::preview_prefill(engine, 72, preview);
  check(step.ok && step.passes && step.passes->passes() == 3 && step.plan.manifest && !step.allocated.ok,
        "a preview returns the split and placement before publication: " + step.error);
  check(!fs::exists(trace), "the next load and preview never write the retired trace");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  test_retired_trace_and_preview(argv[1]);
  return flyx::test::finish("plan_trace_test");
}
