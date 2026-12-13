// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Retired trace options must fail before any file is created. The startup cache remains independently testable.
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <string>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/startup_measurement.h"
#include "core/os/env.h"
#include "core/plan/speed_table.h"
#include "core/plan/time_source.h"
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

void test_row_buffer_cache_roundtrip() {
  const auto dir = std::filesystem::temp_directory_path() /
                   ("flyx_rb_cache_test_" + std::to_string(std::hash<std::string>{}(__FILE__)));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);

  exec::StartupCacheIdentity id;
  id.gpu_name = "TestGPU";
  id.mem_total = 16ull << 30;
  id.driver_version = "580.0";
  id.backend_name = "cuda";
  id.backend_build = "test_build";
  id.model_id = "qwen38_test";

  plan::SpeedTable sp;
  std::string diag;
  constexpr double kMiB = 1024.0 * 1024.0;
  check(plan::record_row_buffer_point(sp, false, 170.0 * kMiB, 4.6, 5.1, 3, &diag), "record rb alloc lo");
  check(plan::record_row_buffer_point(sp, false, 1188.0 * kMiB, 22.6, 25.4, 3, &diag), "record rb alloc hi");
  check(plan::record_row_buffer_point(sp, true, 170.0 * kMiB, 2.1, 2.3, 3, &diag), "record rb free lo");
  check(plan::record_row_buffer_point(sp, true, 1188.0 * kMiB, 18.4, 19.3, 3, &diag), "record rb free hi");

  const std::string gpu_key = exec::startup_cache_key(id);
  const std::string model_key = exec::model_startup_cache_key(id);
  std::string err;
  check(exec::save_startup_measurements(dir.string(), gpu_key, sp, 0.01, &err), "save gpu startup cache");
  check(exec::save_model_startup_measurements(dir.string(), model_key, sp, &err), "save model startup cache");

  plan::SpeedTable reloaded;
  double ev_ov = 0.0;
  check(exec::load_model_startup_measurements(dir.string(), model_key, &reloaded, &err),
        "load model startup cache restores row_buffer points");
  // Loading shared GPU cache afterwards must preserve model-specific row_buffer points.
  check(exec::load_startup_measurements(dir.string(), gpu_key, &reloaded, &ev_ov, &err),
        "load shared gpu startup cache preserves row_buffer points");

  const plan::TimeSource ts(reloaded, plan::BatchKind::single);
  const auto a_hi = ts.row_buffer_alloc_ms(1188.0 * kMiB);
  const auto f_hi = ts.row_buffer_free_ms(1188.0 * kMiB);
  check(a_hi.ok && std::fabs(a_hi.ms - 25.4) < 1e-6 && a_hi.sample_count == 3,
        "reloaded row_buffer_alloc_ms matches saved measurement");
  check(f_hi.ok && std::fabs(f_hi.ms - 19.3) < 1e-6 && f_hi.sample_count == 3,
        "reloaded row_buffer_free_ms matches saved measurement");

  std::filesystem::remove_all(dir, ec);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  test_retired_trace_and_preview(argv[1]);
  test_row_buffer_cache_roundtrip();
  return flyx::test::finish("plan_trace_test");
}
