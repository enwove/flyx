// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Real-path plan trace acceptance test (offload-plan.md Section 8, Blocking 8):
// drives actual Engine::load() with FLYX_USE_NEW_PLANNER=1 across:
//   (1) --plan-trace off -> zero file created;
//   (2) valid Engine::load -> choose_residency, load_admission, opened_placement emitted (0 refusals);
//   (3) refused Engine::load (post-lower opened_placement error) -> ONLY load_refusal emitted (0 admissions/placements).
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/interfaces/model.h"
#include "core/interfaces/options.h"
#include "core/modelfile/modelfile.h"
#include "core/os/env.h"
#include "core/plan/offload_plan.h"
#include "core/plan/plan_prices.h"
#include "core/plan/speed_table.h"
#include "core/speculation/batch_schedule.h"
#include "tests/common/check.h"
#include "tests/core/modelfile/write_flyx.h"
#include "third_party/nlohmann/json.hpp"

using namespace flyx;
using flyx::test::check;
namespace fs = std::filesystem;
using json = nlohmann::json;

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

std::string build_tiny_llama_flyx(int n_layers = 1) {
  constexpr int H = 16, I = 32, NH = 2, NKV = 2, HD = 8, V = 257;
  std::string data;
  json tensors = json::object();
  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, uint16_t fill_bf16) {
    int64_t elems = 1;
    for (int64_t d : shape) elems *= d;
    const uint64_t off = data.size();
    const uint64_t nb = uint64_t(elems) * 2;
    for (int64_t k = 0; k < elems; ++k) {
      data.push_back(char(fill_bf16 & 0xff));
      data.push_back(char((fill_bf16 >> 8) & 0xff));
    }
    tensors[name] = {{"dtype", "bf16"}, {"shape", shape}, {"offset", off}, {"nbytes", nb}};
  };
  add_bf16("target.embed", {V, H}, 0x3c00);
  add_bf16("target.norm", {H}, 0x3f80);
  add_bf16("target.lm_head", {V, H}, 0x3c00);
  for (int l = 0; l < n_layers; ++l) {
    const std::string p = "target.L" + std::to_string(l) + ".";
    add_bf16(p + "in_norm", {H}, 0x3f80);
    add_bf16(p + "attn.q", {NH * HD, H}, 0x3c00);
    add_bf16(p + "attn.k", {NKV * HD, H}, 0x3c00);
    add_bf16(p + "attn.v", {NKV * HD, H}, 0x3c00);
    add_bf16(p + "attn.o", {H, NH * HD}, 0x3c00);
    add_bf16(p + "post_norm", {H}, 0x3f80);
    add_bf16(p + "mlp.gate", {I, H}, 0x3c00);
    add_bf16(p + "mlp.up", {I, H}, 0x3c00);
    add_bf16(p + "mlp.down", {H, I}, 0x3c00);
  }
  std::string vocab_blob((V + 1) * 4, '\0');
  std::string strings;
  auto put_u32 = [&](size_t idx, uint32_t val) { std::memcpy(&vocab_blob[idx * 4], &val, 4); };
  for (int b = 0; b < 256; ++b) {
    put_u32(size_t(b), uint32_t(strings.size()));
    strings.push_back(char(b));
  }
  put_u32(256, uint32_t(strings.size()));
  strings += "<|endoftext|>";
  put_u32(257, uint32_t(strings.size()));
  vocab_blob += strings;
  const std::string added_blob = R"([{"id":256,"content":"<|endoftext|>","special":true}])";
  json blobs = json::object();
  auto add_blob = [&](const std::string& name, const std::string& bytes) {
    const uint64_t off = data.size();
    data += bytes;
    blobs[name] = {{"offset", off}, {"nbytes", uint64_t(bytes.size())}};
  };
  add_blob("tokenizer.vocab", vocab_blob);
  add_blob("tokenizer.added", added_blob);
  add_blob("tokenizer.merges", "");
  json header = {
      {"arch", "llama"},
      {"config",
       {{"hidden", H}, {"layers", n_layers}, {"vocab", V}, {"inter", I},
        {"n_heads", NH}, {"n_kv", NKV}, {"head_dim", HD}, {"rope_theta", 10000.0}, {"eps", 1e-6}}},
      {"tokenizer",
       {{"pretokenizer", "qwen35"}, {"normalizer", "none"}, {"n_tokens", V}, {"eos_ids", {256}}}},
      {"tensors", tensors},
      {"blobs", blobs},
  };
  return flyx::testing::flyx_file(header.dump(), data);
}

plan::SpeedTable build_real_speed_table(const std::string& model_path, int n_layers, int rows_per_pass, int max_ctx,
                                        const std::vector<std::pair<std::string, std::string>>& stage_kernels) {
  plan::SpeedTable speed;
  speed.version = 1;
  std::string diag;
  auto add_xfer = [&](interfaces::WorkStage::Device dev, plan::HostMemoryClass mc) {
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::bytes;
    s.device = dev;
    s.host_memory_class = mc;
    s.cpu_threads = 1;
    s.points = {{0, 0, 0, 1.0, 1e-9, 1e-9, 4, 0.0},
                {0, 0, 0, 1e18, 1e18 * 1e-9, 1e18 * 1e-9, 4, 0.0}};
    check(plan::insert_measurement_series(speed, s, &diag),
          "plan_trace helper: insert transfer series (" + diag + ")");
  };
  add_xfer(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned);
  add_xfer(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pageable);
  add_xfer(interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pinned);
  add_xfer(interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pageable);
  add_xfer(interfaces::WorkStage::Device::disk, plan::HostMemoryClass::pinned);
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::shrink, 1ull << 20, 0.1, 0.1, 4, &diag),
        "plan_trace helper: shrink 1 (" + diag + ")");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::shrink, 16ull << 30, 1.0, 1.0, 4, &diag),
        "plan_trace helper: shrink 2 (" + diag + ")");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::grow, 1ull << 20, 0.1, 0.1, 4, &diag),
        "plan_trace helper: grow 1 (" + diag + ")");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::grow, 16ull << 30, 1.0, 1.0, 4, &diag),
        "plan_trace helper: grow 2 (" + diag + ")");
  speed.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};
  speed.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy_start", false};
  speed.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

  ModelFile mf;
  std::string merr;
  check(mf.open(model_path, &merr), "plan_trace helper: open ModelFile (" + merr + ")");
  interfaces::ModelOptions mo;
  mo.speculative = false;
  mo.drafter = "none";
  auto m = interfaces::open_model(mf, mo, &merr);
  check(m != nullptr, "plan_trace helper: open Model (" + merr + ")");
  if (!m) return speed;

  for (int l = 0; l < n_layers; ++l) {
    for (int ctx = 0; ctx <= max_ctx; ++ctx) {
      interfaces::LayerWorkInput in;
      in.layer_index = l;
      in.shape.rows = rows_per_pass;
      in.shape.context_pos = ctx;
      in.shape.rows_per_pass = rows_per_pass;
      in.shape.cpu_threads = 1;
      in.shape.weight_dtype = FLYX_DT_BF16;
      in.shape.compute_dtype = FLYX_DT_BF16;
      in.shape.kv_dtype = FLYX_DT_BF16;
      in.stage_kernels = stage_kernels;
      in.placement.gpu_kv_positions = max_ctx;
      in.placement.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      interfaces::LayerWorkInput in_lo = in;
      in_lo.shape.rows = 1;
      in_lo.shape.rows_per_pass = 1;
      const interfaces::LayerWork lw_lo = m->layer_work(in_lo);
      const interfaces::LayerWork lw = m->layer_work(in);
      for (const auto& st : lw.stages) {
        if (st.device != interfaces::WorkStage::Device::gpu && st.device != interfaces::WorkStage::Device::cpu)
          continue;
        plan::MeasurementSeries s;
        s.varies = plan::MeasurementSeries::Varies::rows;
        s.precision = st.precision;
        s.device = st.device;
        s.kernel = st.kernel;
        s.dims = st.dims;
        s.cpu_threads = 1;
        s.fixed_context_pos = ctx;
        const int r_hi = std::max(2, rows_per_pass);
        const auto stage_w = [](const interfaces::WorkStage& ws, int r) {
          return ws.flops > 0.0 ? ws.flops : (ws.bytes > 0.0 ? ws.bytes : double(r));
        };
        const double f_hi = stage_w(st, r_hi);
        double f_lo = std::max(1.0, f_hi / double(r_hi));
        for (const auto& slo : lw_lo.stages) {
          if (slo.stage_id == st.stage_id && slo.device == st.device) {
            f_lo = std::min(f_hi, std::max(1.0, stage_w(slo, 1)));
            break;
          }
        }
        const double ms_lo = std::max(1e-4, f_lo * 1e-6);
        const double ms_hi = std::max(ms_lo, f_hi * 1e-6);
        s.points = {
            plan::MeasurementSeries::Point{1, ctx, ctx, f_lo, ms_lo, ms_lo, 4, 0.0},
            plan::MeasurementSeries::Point{r_hi, ctx, ctx, f_hi, ms_hi, ms_hi, 4, 0.0},
        };
        check(plan::insert_measurement_series(speed, s, &diag),
              "plan_trace helper: insert stage series (" + diag + ")");
      }
    }
  }
  return speed;
}

struct TraceDelegateState {
  const flyx_backend_api* base = nullptr;
  flyx_backend_api api{};
  int placement_calls = 0;
} g_trace_del;

const flyx_backend_api* trace_del_entry() { return &g_trace_del.api; }

void real_load_trace_success_and_off() {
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

  const std::string model_path = (tmp_dir / "tiny_trace.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_llama_flyx(1)), "plan trace: write tiny .flyx");
  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed = build_real_speed_table(model_path, 1, 64, 128, stage_kernels);

  // (1) --plan-trace OFF (empty path): real Engine::load writes no file.
  {
    const fs::path trace_off = tmp_dir / "should-not-exist.jsonl";
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    EngineOptions eo;
    eo.backend = "cpu_ref";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.ram_reserve = 0;
    check(eo.plan_trace_path.empty(), "plan trace OFF by default");
    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    check(e.load(model_path, eo, &err), "plan trace OFF: real Engine::load succeeds (" + err + ")");
    check(!fs::exists(trace_off), "plan trace OFF: no trace file written");
  }

  // (2) Valid real Engine::load with --plan-trace ON -> choose_residency + load_admission + opened_placement.
  {
    const fs::path trace_on = tmp_dir / "real-load-ok.jsonl";
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    EngineOptions eo;
    eo.backend = "cpu_ref";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.ram_reserve = 0;
    eo.plan_trace_path = trace_on.string();
    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    check(e.load(model_path, eo, &err), "plan trace ON: real Engine::load succeeds (" + err + ")");
    check(fs::exists(trace_on), "plan trace ON: trace file created by Engine::load");
    std::ifstream f(trace_on);
    check(!!f, "plan trace ON: trace file opens");
    int lines = 0;
    bool saw_table_built = false, saw_lookup = false, saw_residency = false, saw_admission = false,
         saw_placement = false, saw_load_cap = false, saw_refusal = false;
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      ++lines;
      const json j = json::parse(line);
      const std::string t = j.at("type").get<std::string>();
      if (t == "prices_built") {
        saw_table_built = true;
      } else if (t == "lookup") {
        saw_lookup = true;
      } else if (t == "decode_layout") {
        saw_residency = true;
        check(!j.at("seam").get<std::string>().empty(), "residency: seam filled");
        check(j.at("ok").get<bool>(), "residency: ok true");
        check(j.at("n_layers").get<int>() == 1, "residency: n_layers filled from real model");
        check(j.at("layers").is_array() && j.at("layers").size() == 1, "residency: layers filled");
        check(j.contains("first_load"), "residency: first_load filled");
      } else if (t == "load_admission") {
        saw_admission = true;
        for (const char* k : {"quote_id", "candidate_id", "gpu_layers", "gpu_experts_per_layer",
                              "rows_per_pass", "device_positions", "max_ctx"}) {
          check(j.contains(k), std::string("admission: ") + k + " filled");
        }
      } else if (t == "opened_placement") {
        saw_placement = true;
        for (const char* k : {"prefill_align", "prefill_order", "cold_path", "gpu_layers",
                              "model_device_weights", "applied_quote_id", "applied_epoch"}) {
          check(j.contains(k), std::string("placement: ") + k + " filled");
        }
      } else if (t == "load_capabilities") {
        saw_load_cap = true;
        check(j.contains("layer_by_layer_offered") && j.at("layer_by_layer_offered").get<bool>() == false,
              "load_capabilities: layer_by_layer_offered=false");
        check(j.contains("layer_by_layer_not_offered_reason") &&
                  !j.at("layer_by_layer_not_offered_reason").get<std::string>().empty(),
              "load_capabilities: layer_by_layer_not_offered_reason non-empty");
        check(j.value("opened_cold_path", std::string()) == "gpu_reads_ram",
              "load_capabilities: opened_cold_path=gpu_reads_ram");
        check(j.value("opened_cold_path_source", std::string()) == "pick",
              "load_capabilities: opened_cold_path_source=pick");
      } else if (t == "load_refusal") {
        saw_refusal = true;
      }
    }
    check(lines == 6 && saw_table_built && saw_lookup && saw_residency && saw_admission && saw_placement &&
              saw_load_cap && !saw_refusal,
          "plan trace ON: real Engine::load emits table_built, lookup, decode_layout, load_admission, "
          "opened_placement, load_capabilities");
  }

  // (3) Refused real Engine::load (post-lower opened_placement error) -> ONLY load_refusal (0 admission/placement).
  {
    EngineOptions probe_eo;
    probe_eo.backend = "cpu_ref";
    std::unique_ptr<os::DynLib> lib;
    const flyx_backend_api* cpu_api = nullptr;
    flyx_device_info dinfo{};
    std::string perr;
    check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
          "plan trace refusal: open cpu_ref delegate (" + perr + ")");
    if (!cpu_api) return;
    g_trace_del = TraceDelegateState{};
    g_trace_del.base = cpu_api;
    g_trace_del.api = *cpu_api;
    g_trace_del.api.name = "test-trace-delegate";
    g_trace_del.api.opened_placement = [](flyx_bmodel* m, flyx_opened_placement* out) -> int {
      ++g_trace_del.placement_calls;
      if (g_trace_del.placement_calls >= 2) return -1;
      return g_trace_del.base->opened_placement(m, out);
    };
    register_builtin_backend("test-trace-delegate", trace_del_entry);

    const fs::path trace_ref = tmp_dir / "real-load-refuse.jsonl";
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    EngineOptions eo;
    eo.backend = "test-trace-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.ram_reserve = 0;
    eo.plan_trace_path = trace_ref.string();
    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok, "plan trace refusal: post-lower error refuses real Engine::load");
    check(fs::exists(trace_ref), "plan trace refusal: trace file created");
    std::ifstream f(trace_ref);
    bool saw_admission = false, saw_placement = false, saw_refusal = false;
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const json j = json::parse(line);
      const std::string t = j.at("type").get<std::string>();
      if (t == "load_admission") saw_admission = true;
      else if (t == "opened_placement") saw_placement = true;
      else if (t == "load_refusal") {
        saw_refusal = true;
        check(!j.at("reason").get<std::string>().empty(), "plan trace refusal: reason non-empty");
      }
    }
    check(saw_refusal && !saw_admission && !saw_placement,
          "plan trace refusal: refused Engine::load emits load_refusal and NEVER load_admission/opened_placement");
  }

  // (4) Early refusal when SpeedTable is empty -> emits load_refusal with unmeasured_scope.
  {
    const fs::path trace_empty = tmp_dir / "empty-speed-refuse.jsonl";
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    EngineOptions eo;
    eo.backend = "cpu_ref";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.ram_reserve = 0;
    eo.plan_trace_path = trace_empty.string();
    Engine e;
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok, "empty SpeedTable: Engine::load refuses");
    check(fs::exists(trace_empty), "empty SpeedTable: trace file created");
    std::ifstream f(trace_empty);
    int lines = 0;
    bool saw_refusal = false, saw_admission = false, saw_placement = false, saw_table_built = false,
         saw_lookup = false;
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      ++lines;
      const json j = json::parse(line);
      const std::string t = j.at("type").get<std::string>();
      if (t == "load_refusal") {
        saw_refusal = true;
        const std::string reason = j.at("reason").get<std::string>();
        check(reason.find("unmeasured_scope") != std::string::npos,
              "empty SpeedTable: load_refusal reason cites unmeasured_scope");
      } else if (t == "load_admission") {
        saw_admission = true;
      } else if (t == "opened_placement") {
        saw_placement = true;
      } else if (t == "table_built") {
        saw_table_built = true;
      } else if (t == "lookup") {
        saw_lookup = true;
      }
    }
    check(lines >= 1 && saw_refusal && !saw_admission && !saw_placement && !saw_table_built && !saw_lookup,
          "empty SpeedTable: emits load_refusal and zero table/admission/placement");
  }

  // (5) End-to-end Generation with FLYX_USE_NEW_PLANNER=1:
  //     - prefill looks up once;
  //     - decode looks up each width ONCE on first occurrence and reuses on later rounds;
  //     - --plan-trace records first lookup + decode_width_reuse (reuse_count > 0) + implementation=plain;
  //     - default-off (FLYX_USE_NEW_PLANNER unset) produces identical tokens with zero trace file.
  {
    const fs::path trace_e2e = tmp_dir / "real-gen-e2e.jsonl";
    std::vector<int32_t> tokens_on, tokens_off;
    {
      ScopedEnv on_guard(env::kUseNewPlanner, "1");
      EngineOptions eo;
      eo.backend = "cpu_ref";
      eo.max_ctx = 128;
      eo.ctx_given = true;
      eo.prefill_chunk = 64;
      eo.speculative = false;
      eo.ram_reserve = 0;
      eo.plan_trace_path = trace_e2e.string();
      Engine e;
      e.set_speed_table_for_test(speed, stage_kernels);
      std::string err;
      check(e.load(model_path, eo, &err), "e2e gen ON: Engine::load succeeds (" + err + ")");
      check(e.plan_prices_manager() != nullptr &&
                e.plan_prices_manager()->current_prices(plan::BatchKind::single) != nullptr,
            "e2e gen ON: PlanPricesManager published single PlanPrices");
      Session s(&e);
      check(s.init(&err), "e2e gen ON: Session::init succeeds (" + err + ")");
      GenerateRequest req;
      req.prompt = {1, 2, 3, 4};
      req.max_new_tokens = 6;
      req.ignore_eos = true;
      req.sampling.temperature = 0.0f;
      GenerateResult res;
      const int rc = generate(
          s, req,
          [&](std::string_view, const int32_t* toks, int n) {
            for (int i = 0; i < n; ++i) tokens_on.push_back(toks[i]);
            return true;
          },
          &res, &err);
      check(rc == 0 && tokens_on.size() == 6, "e2e gen ON: generated 6 greedy tokens (" + err + ")");
    }
    check(fs::exists(trace_e2e), "e2e gen ON: trace file written");
    {
      std::ifstream f(trace_e2e);
      int unit_prefill = 0, unit_decode = 0, reuse_records = 0;
      uint64_t total_reuses = 0;
      bool saw_expected_impl = false;
      std::string line;
      while (std::getline(f, line)) {
        if (line.empty()) continue;
        const json j = json::parse(line);
        const std::string t = j.at("type").get<std::string>();
        if (t == "unit") {
          const int rows = j.value("rows", 0);
          const std::string impl = j.value("implementation", std::string{});
          if (rows > FLYX_MAX_ROWS ? (impl == "plain") : (impl == "compiled")) saw_expected_impl = true;
          if (rows > 1) ++unit_prefill;
          else if (rows == 1) ++unit_decode;
        } else if (t == "decode_width_reuse") {
          ++reuse_records;
          total_reuses += j.value("reuse_count", uint64_t{0});
        }
      }
      check(saw_expected_impl, "e2e gen ON: runtime unit lookup uses compiled decode / plain wide prefill");
      check(unit_prefill == 1, "e2e gen ON: prefill looked up exactly once (got " + std::to_string(unit_prefill) + ")");
      check(unit_decode == 1 || unit_decode == 2,
            "e2e gen ON: decode looked up width=1 on first seen (plus at most 1 after graph_captured rebuild, got " +
                std::to_string(unit_decode) + ")");
      check(reuse_records >= 1 && total_reuses >= 3,
            "e2e gen ON: decode_width_reuse recorded >=3 reused rounds (got " + std::to_string(total_reuses) + ")");
    }
    {
      ScopedEnv off_guard(env::kUseNewPlanner, nullptr);
      EngineOptions eo;
      eo.backend = "cpu_ref";
      eo.max_ctx = 128;
      eo.ctx_given = true;
      eo.prefill_chunk = 64;
      eo.speculative = false;
      eo.ram_reserve = 0;
      Engine e;
      std::string err;
      check(e.load(model_path, eo, &err), "e2e gen OFF: Engine::load succeeds (" + err + ")");
      check(!e.new_planner_active() && e.plan_prices_manager() == nullptr,
            "e2e gen OFF: new planner completely inactive by default");
      Session s(&e);
      check(s.init(&err), "e2e gen OFF: Session::init succeeds (" + err + ")");
      GenerateRequest req;
      req.prompt = {1, 2, 3, 4};
      req.max_new_tokens = 6;
      req.ignore_eos = true;
      req.sampling.temperature = 0.0f;
      GenerateResult res;
      const int rc = generate(
          s, req,
          [&](std::string_view, const int32_t* toks, int n) {
            for (int i = 0; i < n; ++i) tokens_off.push_back(toks[i]);
            return true;
          },
          &res, &err);
      check(rc == 0 && tokens_off == tokens_on, "e2e gen OFF vs ON: greedy tokens match identically");
    }
  }

  // (6) FLYX_USE_NEW_PLANNER=1 on cpu_ref WITHOUT startup measurement support and WITHOUT injected SpeedTable
  //     MUST refuse Engine::load explicitly naming the missing scope (never silently generate).
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    EngineOptions eo;
    eo.backend = "cpu_ref";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.ram_reserve = 0;
    Engine e;
    std::string err;
    const bool loaded = e.load(model_path, eo, &err);
    check(!loaded && !err.empty(),
          "cpu_ref with FLYX_USE_NEW_PLANNER=1 and no startup probe refuses load (" + err + ")");
  }

  // (7) Executed winner_split matches planned pass widths (including multi-pass split),
  //     and captured-graph notification rebuilds PlanPrices (clearing decode reuse cache) + charges 0.0 ms capture.
  {
    const fs::path trace_split = tmp_dir / "real-gen-split.jsonl";
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    EngineOptions eo;
    eo.backend = "cpu_ref";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 32;
    eo.speculative = false;
    eo.ram_reserve = 0;
    eo.plan_trace_path = trace_split.string();
    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    check(e.load(model_path, eo, &err), "split test: Engine::load succeeds (" + err + ")");
    const uint64_t gen_before = e.step4_prices_generation();
    Session s(&e);
    check(s.init(&err), "split test: Session::init succeeds (" + err + ")");
    GenerateRequest req;
    req.prompt.assign(40, 1);  // > 32 -> must execute multi-pass winner_split
    req.max_new_tokens = 4;
    req.ignore_eos = true;
    req.sampling.temperature = 0.0f;
    std::vector<int> executed_pass_widths;
    int prev_done = 0;
    req.on_prefill = [&](int done, int /*total*/) {
      if (done > prev_done) {
        executed_pass_widths.push_back(done - prev_done);
        prev_done = done;
      }
    };
    GenerateResult res;
    std::vector<int32_t> toks;
    const int rc = generate(
        s, req,
        [&](std::string_view, const int32_t* t, int n) {
          for (int i = 0; i < n; ++i) toks.push_back(t[i]);
          return true;
        },
        &res, &err);
    check(rc == 0 && toks.size() == 4, "split test: generate succeeds (" + err + ")");
    // F7: background trace worker (solve + JSON off decode thread) — flush before
    // reading trace files, otherwise unit traces (Optimal, priced passes) are missing.
    e.trace_bg_flush_for_test();
    // Wait briefly for debounced graph_captured rebuild (25 ms debounce) and verify generation advanced.
    for (int i = 0; i < 40 && e.step4_prices_generation() == gen_before; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const uint64_t gen_after = e.step4_prices_generation();
    check(gen_after > gen_before, "captured graph triggers debounced PlanPrices rebuild (gen " +
                                      std::to_string(gen_before) + " -> " + std::to_string(gen_after) + ")");
    const auto rebuilt_prices = e.plan_prices_manager()->current_prices(plan::BatchKind::single);
    check(rebuilt_prices && !rebuilt_prices->baked.cached_graph_plans.empty(),
          "rebuilt PlanPrices records captured graph plans for 0.0 ms graph capture");

    // Verify executed prefill pass widths match winner_split recorded in the unit trace,
    // AND verify Section 8 measured actual timings & per-pass outcomes are populated (Item 2).
    std::ifstream f(trace_split);
    std::vector<int> traced_pass_widths;
    std::vector<int> traced_outcome_rows;
    bool saw_prefill_unit = false;
    bool prefill_actual_ok = false;
    bool saw_decode_unit = false;
    bool decode_actual_ok = false;
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const json j = json::parse(line);
      if (j.at("type") == "unit" && j.value("rows", 0) == 40) {
        saw_prefill_unit = true;
        if (j.contains("split_runs") && j["split_runs"].is_array()) {
          for (const auto& run : j["split_runs"]) {
            const int w = run.value("width", 0);
            const int c = run.value("count", 0);
            for (int k = 0; k < c; ++k) traced_pass_widths.push_back(w);
          }
        }
        if (j.contains("passes") && j["passes"].is_array()) {
          for (const auto& po : j["passes"]) {
            traced_outcome_rows.push_back(po.value("rows", 0));
          }
        }
        const double act_pass = j["actual"].value("pass_ms", -1.0);
        const double act_tot = j["actual"].value("total_ms", -1.0);
        const bool priced_list_ok = j.contains("priced") && j["priced"].contains("passes_ms") &&
                                    j["priced"]["passes_ms"].size() == traced_pass_widths.size();
        prefill_actual_ok = (act_pass >= 0.0 && act_tot >= act_pass && priced_list_ok);
      } else if (j.at("type") == "unit" && j.value("rows", 0) == 1 && j.value("hit", false)) {
        saw_decode_unit = true;
        const bool has_pass = j.contains("passes") && j["passes"].is_array() && j["passes"].size() == 1 &&
                              j["passes"][0].value("backend_call", "") == "launch";
        const double act_pass = j["actual"].value("pass_ms", -1.0);
        const double act_tot = j["actual"].value("total_ms", -1.0);
        decode_actual_ok = has_pass && act_pass >= 0.0 && act_tot >= act_pass;
      }
    }
    check(saw_prefill_unit && executed_pass_widths.size() >= 2 && executed_pass_widths == traced_pass_widths,
          "executed prefill pass widths match picked winner_split exactly");
    check(traced_outcome_rows == executed_pass_widths && prefill_actual_ok,
          "prefill unit trace records per-pass actual outcomes and priced passes_ms");
    check(saw_decode_unit && decode_actual_ok,
          "decode unit trace records actual round timing and launch pass outcome");

    // Verify own_row_buffers=true temporary prefill plans are lowered fresh (not leaked in engine cache, Item 1).
    {
      plan::OffloadPlan temp_p =
          plan::make_uniform_plan(1, true, 0, 64, interfaces::ColdExpertPath::gpu_reads_ram,
                                  interfaces::PrefillOrder::pass_by_pass);
      temp_p.own_row_buffers = true;
      std::string low_err;
      flyx_plan* h1 = e.step4_get_or_lower_prefill_plan(temp_p, 64, &low_err);
      flyx_plan* h2 = e.step4_get_or_lower_prefill_plan(temp_p, 64, &low_err);
      check(h1 != nullptr && h2 != nullptr && h1 != h2,
            "own_row_buffers=true prefill plans are caller-owned temporary handles, never cached");
      if (h1) e.api()->plan_free(h1);
      if (h2) e.api()->plan_free(h2);
    }

    // (8) Unpriceable runtime unit (exceeding measured rows domain / max_ctx) refuses cleanly with zero fallback.
    // Force a lookup past the built domain via pick_step4_unit_plan and verify refusal names reason.
    plan::PickScratch ref_scratch;
    const auto ref_res = e.pick_step4_unit_plan(plan::make_single_key(9999), ref_scratch, 999);
    check(!ref_res.picked.plan && ref_res.picked.no_plan == plan::NoPlanReason::rows_out_of_range,
          "runtime out-of-range unit refuses explicitly with rows_out_of_range (zero fallback)");
  }

  // (9) BatchCostModel / plan_batches under FLYX_USE_NEW_PLANNER (require_fused_plan_prices):
  //     - missing fused PlanPrices MUST refuse with NoPlanReason::no_table (never fall back to old batch_ms);
  //     - attached fused PlanPrices MUST populate ScheduledBatch::picked_plan for every batch;
  //     - format_prices_built_trace for fused_decode MUST serialize non-empty merged_candidates (Item 5).
  {
    BatchCostModel bcm;
    bcm.build({0}, {-1}, {1.0}, {}, {});
    bcm.set_require_fused_plan_prices(true);

    RoundCandidate c0;
    c0.choice = RoundChoice{false, 0, 0, -1, false};
    c0.expected_tokens = 1.0;
    c0.solo_ms = 1.0;
    c0.batchable = true;
    c0.preferred = true;
    c0.context_length = 4;
    c0.session = 0;
    RoundCandidate c1 = c0;
    c1.session = 0;

    std::vector<std::vector<RoundCandidate>> sessions = {{c0}, {c1}};
    plan::PickScratch bscratch;
    plan::NoPlanReason refusal = plan::NoPlanReason::none;
    const auto empty_batches = plan_batches(bcm, sessions, &bscratch, &refusal);
    check(empty_batches.empty() && refusal == plan::NoPlanReason::no_table,
          "BatchCostModel refuses fused batch with no_table when fused PlanPrices missing (zero fallback)");

    // Build real fused_decode PlanPrices from a fused SpeedTable and verify picked_plan is returned.
    plan::SpeedTable fused_speed = speed;
    for (const auto& s_in : speed.measurement_series) {
      plan::MeasurementSeries fs = s_in;
      fs.batch = plan::BatchKind::fused_decode;
      std::string diag;
      plan::insert_measurement_series(fused_speed, fs, &diag);
    }
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    EngineOptions eo;
    eo.backend = "cpu_ref";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 32;
    eo.speculative = false;
    eo.ram_reserve = 0;
    Engine e;
    e.set_speed_table_for_test(fused_speed, stage_kernels);
    std::string err;
    check(e.load(model_path, eo, &err), "fused batch test: Engine::load succeeds (" + err + ")");
    const auto fused_prices = e.plan_prices_manager()->current_prices(plan::BatchKind::fused_decode);
    check(fused_prices && fused_prices->valid, "fused batch test: fused_decode PlanPrices published");
    if (fused_prices && fused_prices->valid) {
      const json fj = json::parse(plan::format_prices_built_trace(*fused_prices, 1.25));
      check(fj.at("kind") == "fused_decode" && fj.contains("merged_candidates") &&
                fj["merged_candidates"].is_array() && fj["merged_candidates"].size() == size_t(FLYX_MAX_ROWS),
            "prices_built(fused_decode) serializes all 1..FLYX_MAX_ROWS fused candidates (got " +
                std::to_string(fj["merged_candidates"].size()) + ")");
      bool all_valid_fused = true;
      for (const auto& mc : fj["merged_candidates"]) {
        if (mc["plan"].value("own_row_buffers", true) || mc["plan"].value("order", -1) != 0) {
          all_valid_fused = false;
        }
      }
      check(all_valid_fused, "all fused_decode candidates use own_row_buffers=false and pass_by_pass");

      bcm.attach_fused_plan_prices(fused_prices);
      refusal = plan::NoPlanReason::none;
      const auto batches = plan_batches(bcm, sessions, &bscratch, &refusal);
      std::string miss;
      for (const auto& ev : bscratch.evaluated) {
        if (!ev.ok && !ev.missing.empty()) {
          miss = ev.missing;
          break;
        }
      }
      check(refusal == plan::NoPlanReason::none && !batches.empty() && batches[0].picked_plan.has_value(),
            "BatchCostModel populates ScheduledBatch::picked_plan from fused_decode PlanPrices (refusal=" +
                std::string(plan::no_plan_reason_name(refusal)) + ", miss=" + miss + ")");
    }
  }
}

  std::string build_tiny_moe_flyx() {
  constexpr int H = 2048, V = 257;
  std::string data;
  json tensors = json::object();
  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, uint16_t fill_bf16) {
    int64_t elems = 1;
    for (int64_t d : shape) elems *= d;
    const uint64_t off = data.size();
    const uint64_t nb = uint64_t(elems) * 2;
    for (int64_t k = 0; k < elems; ++k) {
      data.push_back(char(fill_bf16 & 0xff));
      data.push_back(char((fill_bf16 >> 8) & 0xff));
    }
    tensors[name] = {{"dtype", "bf16"}, {"shape", shape}, {"offset", off}, {"nbytes", nb}};
  };
  add_bf16("token_embd.weight", {V, H}, 0x3c00);
  add_bf16("output_norm.weight", {H}, 0x3f80);
  add_bf16("blk.0.attn_norm.weight", {H}, 0x3f80);
  add_bf16("blk.0.attn_q.weight", {64, H}, 0x3c00);
  add_bf16("blk.0.attn_k.weight", {16, H}, 0x3c00);
  add_bf16("blk.0.attn_v.weight", {16, H}, 0x3c00);
  add_bf16("blk.0.attn_output.weight", {H, 32}, 0x3c00);
  add_bf16("blk.0.attn_q_norm.weight", {8}, 0x3f80);
  add_bf16("blk.0.attn_k_norm.weight", {8}, 0x3f80);
  add_bf16("blk.0.post_attention_norm.weight", {H}, 0x3f80);
  add_bf16("blk.0.ffn_gate_inp.weight", {8, H}, 0x3c00);
  add_bf16("blk.0.ffn_gate_exps.weight", {8, 16, H}, 0x3c00);
  add_bf16("blk.0.ffn_up_exps.weight", {8, 16, H}, 0x3c00);
  add_bf16("blk.0.ffn_down_exps.weight", {8, H, 16}, 0x3c00);

  std::string vocab_blob((V + 1) * 4, '\0');
  std::string strings;
  auto put_u32 = [&](size_t idx, uint32_t val) { std::memcpy(&vocab_blob[idx * 4], &val, 4); };
  for (int b = 0; b < 256; ++b) {
    put_u32(size_t(b), uint32_t(strings.size()));
    strings.push_back(char(b));
  }
  put_u32(256, uint32_t(strings.size()));
  strings += "<|endoftext|>";
  put_u32(257, uint32_t(strings.size()));
  vocab_blob += strings;
  const std::string added_blob = R"([{"id":256,"content":"<|endoftext|>","special":true}])";
  json blobs = json::object();
  auto add_blob = [&](const std::string& name, const std::string& bytes) {
    const uint64_t off = data.size();
    data += bytes;
    blobs[name] = {{"offset", off}, {"nbytes", uint64_t(bytes.size())}};
  };
  add_blob("tokenizer.vocab", vocab_blob);
  add_blob("tokenizer.added", added_blob);
  add_blob("tokenizer.merges", "");

  json header = {
      {"arch", "qwen4exp"},
      {"gguf",
       {{"qwen4exp.embedding_length", H},
        {"qwen4exp.block_count", 1},
        {"qwen4exp.context_length", 128},
        {"qwen4exp.attention.head_count", 4},
        {"qwen4exp.attention.head_count_kv", 2},
        {"qwen4exp.attention.key_length", 8},
        {"qwen4exp.attention.value_length", 8},
        {"qwen4exp.rope.dimension_count", 8},
        {"qwen4exp.rope.dimension_sections", {2, 1, 1, 0}},
        {"qwen4exp.attention.layer_norm_rms_epsilon", 1e-6},
        {"qwen4exp.attention.recurrent_layers", {false}},
        {"qwen4exp.attention.compress_ratios", {0}},
        {"qwen4exp.feed_forward_length", 64},
        {"qwen4exp.expert_count", 8},
        {"qwen4exp.expert_used_count", 2},
        {"qwen4exp.expert_feed_forward_length", 16}}},
      {"tokenizer",
       {{"pretokenizer", "qwen35"}, {"normalizer", "none"}, {"n_tokens", V}, {"eos_ids", {256}}}},
      {"tensors", tensors},
      {"blobs", blobs},
  };
  return flyx::testing::flyx_file(header.dump(), data);
}

struct PostOpenProbeDelegate {
  const flyx_backend_api* base = nullptr;
  flyx_backend_api api{};
  int32_t cold_path = FLYX_OBSERVED_COLD_GPU_READS_RAM;
  int32_t gpu_layers = 1;
  int32_t gpu_experts = 4;
  std::vector<int32_t> bound_experts{4};
  std::vector<int32_t> block_kinds;
  uint64_t epoch = 1;
  uint64_t mem_total = 4ull << 30;
  uint64_t mem_used = 1ull << 30;
} g_probe_del;

const flyx_backend_api* probe_del_entry() { return &g_probe_del.api; }

void test_post_open_filter_and_trace_provenance() {
  const fs::path tmp_dir = fs::temp_directory_path() / "flyx-plan-trace-post-open-filter";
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

  const fs::path strata_dir = tmp_dir / "strata";
  fs::create_directories(strata_dir, ec);
  ScopedEnv strata_guard(env::kStrataProfileDir, strata_dir.string().c_str());

  const std::string moe_path = (tmp_dir / "tiny_moe.flyx").string();
  check(flyx::testing::write_file(moe_path, build_tiny_moe_flyx()), "post-open filter: write tiny MoE .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
        "post-open filter: open cpu_ref delegate (" + perr + ")");
  if (!cpu_api) return;
  register_builtin_backend("test-post-open-probe", probe_del_entry);

  struct Scenario {
    const char* name;
    const char* backend_opts;
    int32_t observed_cold;
    interfaces::ColdExpertPath expected_cp;
    const char* expected_cp_str;
    const char* expected_source;
  };
  const Scenario scenarios[] = {
      {"pick_default", "", FLYX_OBSERVED_COLD_GPU_READS_RAM, interfaces::ColdExpertPath::gpu_reads_ram,
       "gpu_reads_ram", "pick"},
      {"option_expert_hybrid_1", "expert_hybrid=1", FLYX_OBSERVED_COLD_GPU_AND_CPU,
       interfaces::ColdExpertPath::gpu_and_cpu, "gpu_and_cpu", "option"},
      {"option_expert_path_cpu", "expert_path=cpu", FLYX_OBSERVED_COLD_CPU, interfaces::ColdExpertPath::cpu,
       "cpu", "option"},
      {"option_expert_hybrid_0", "expert_hybrid=0", FLYX_OBSERVED_COLD_GPU_READS_RAM,
       interfaces::ColdExpertPath::gpu_reads_ram, "gpu_reads_ram", "option"},
  };

  for (const auto& sc : scenarios) {
    g_probe_del = PostOpenProbeDelegate{};
    g_probe_del.base = cpu_api;
    g_probe_del.api = *cpu_api;
    g_probe_del.api.abi_version = std::max(uint32_t{90}, cpu_api->abi_version);
    g_probe_del.api.struct_size = sizeof(flyx_backend_api);
    g_probe_del.api.name = "test-post-open-probe";
    g_probe_del.cold_path = sc.observed_cold;
    g_probe_del.bound_experts = {4};

    g_probe_del.api.probe = [](flyx_device_info* out) -> int {
      const int rc = g_probe_del.base->probe(out);
      if (rc != 0) return rc;
      out->mem_total = g_probe_del.mem_total;
      out->mem_free = g_probe_del.mem_total - g_probe_del.mem_used;
      out->reserve_floor = 0;
      return 0;
    };
    g_probe_del.api.device_stats = [](flyx_device_stats* out) -> int {
      *out = {};
      out->mem_total = g_probe_del.mem_total;
      out->mem_used = g_probe_del.mem_used;
      return 0;
    };
    g_probe_del.api.free_pinned_ram_bytes = [](uint64_t* out_room) -> int {
      *out_room = 16ull << 30;
      return 0;
    };
    g_probe_del.api.estimate_load = [](const flyx_model_desc*, const flyx_open_options* oo, uint64_t, uint64_t,
                                       flyx_load_estimate* out) -> int {
      *out = {};
      const int gl = oo ? flyx_decode_cap(oo->gpu_layers_plus_one) : 1;
      const int ge = oo ? flyx_decode_cap(oo->gpu_experts_plus_one) : 4;
      out->dense_layers = 1;
      out->experts_per_layer = 8;
      out->weights_bytes = (gl > 0 ? (16ull << 20) : 0) + uint64_t(std::max(0, ge)) * (8ull << 20);
      out->offload_pinned_bytes = (gl == 0 ? (16ull << 20) : 0) + uint64_t(std::max(0, 8 - ge)) * (8ull << 20);
      out->session_bytes = 4ull << 20;
      out->prefill_fixed_bytes = 4ull << 20;
      out->prefill_row_bytes = 4096;
      return 0;
    };
    g_probe_del.api.estimate_load_layout = [](const flyx_model_desc*, const flyx_open_layout_options* lo, uint64_t,
                                              uint64_t, flyx_load_estimate* out,
                                              flyx_dense_stream_estimate* dense) -> int {
      *out = {};
      *dense = {};
      const int gl = flyx_decode_cap(lo->open.gpu_layers_plus_one);
      const int ge = lo->n_layer_gpu_experts > 0 ? lo->layer_gpu_experts[0] : 4;
      out->dense_layers = 1;
      out->experts_per_layer = 8;
      out->weights_bytes = (gl > 0 ? (16ull << 20) : 0) + uint64_t(std::max(0, ge)) * (8ull << 20);
      dense->pinned_weight_bytes = (gl == 0 ? (16ull << 20) : 0);
      out->offload_pinned_bytes = dense->pinned_weight_bytes + uint64_t(std::max(0, 8 - ge)) * (8ull << 20);
      out->session_bytes = 4ull << 20;
      out->prefill_fixed_bytes = 4ull << 20;
      out->prefill_row_bytes = 4096;
      return 0;
    };
    g_probe_del.api.estimate_load_layout_with_pinned_room = [](const flyx_model_desc* d,
                                                               const flyx_open_layout_options* lo, uint64_t fv,
                                                               uint64_t tv, uint64_t, flyx_load_estimate* out,
                                                               flyx_dense_stream_estimate* dense) -> int {
      return g_probe_del.api.estimate_load_layout(d, lo, fv, tv, out, dense);
    };
    g_probe_del.api.open_layout = [](const flyx_model_desc* d, const flyx_open_layout_options* lo,
                                     flyx_bmodel** out) -> int {
      g_probe_del.gpu_layers = flyx_decode_cap(lo->open.gpu_layers_plus_one);
      g_probe_del.gpu_experts = lo->n_layer_gpu_experts > 0 ? lo->layer_gpu_experts[0] : 4;
      g_probe_del.bound_experts = {g_probe_del.gpu_experts};
      g_probe_del.block_kinds.clear();
      if (d && d->blocks) {
        for (int32_t bi = 0; bi < d->n_blocks; ++bi) g_probe_del.block_kinds.push_back(d->blocks[bi].kind);
      }
      ++g_probe_del.epoch;
      flyx_open_options base_oo = lo->open;
      std::string stripped = lo->open.options ? lo->open.options : "";
      stripped = interfaces::backend_opt_strip(stripped, "expert_path");
      stripped = interfaces::backend_opt_strip(stripped, "expert_hybrid");
      stripped = interfaces::backend_opt_strip(stripped, "expert_direct");
      base_oo.options = stripped.c_str();
      return g_probe_del.base->open(d, &base_oo, out);
    };
    g_probe_del.api.open_layout_with_pinned_room = [](const flyx_model_desc* d, const flyx_open_layout_options* lo,
                                                       uint64_t, flyx_bmodel** out) -> int {
      return g_probe_del.api.open_layout(d, lo, out);
    };
    g_probe_del.api.opened_expert_split = [](flyx_bmodel*, int32_t* out, uint32_t count) -> int {
      if (count != 1) return -1;
      out[0] = g_probe_del.gpu_experts;
      return 0;
    };
    g_probe_del.api.opened_placement = [](flyx_bmodel*, flyx_opened_placement* out) -> int {
      *out = {};
      out->gpu_layers = g_probe_del.gpu_layers;
      out->gpu_experts_per_layer = g_probe_del.gpu_experts;
      out->prefill_order = FLYX_OBSERVED_ORDER_PASS_BY_PASS;
      out->cold_path = g_probe_del.cold_path;
      out->device_weight_bytes = (16ull << 20) + uint64_t(g_probe_del.gpu_experts) * (8ull << 20);
      out->placement_epoch = g_probe_del.epoch;
      return 0;
    };
    g_probe_del.api.memory = [](flyx_bmodel*, flyx_memory_info* out) -> int {
      *out = {};
      out->total = g_probe_del.mem_total;
      out->weights = (16ull << 20) + uint64_t(g_probe_del.gpu_experts) * (8ull << 20);
      out->workspace = 4ull << 20;
      const uint64_t used = g_probe_del.mem_used + out->weights + out->workspace;
      out->free = g_probe_del.mem_total > used ? g_probe_del.mem_total - used : 0;
      return 0;
    };
    g_probe_del.api.seq_size = [](flyx_bmodel*, const flyx_seq_layout* lay, flyx_seq_size* out) -> int {
      *out = {};
      out->device = 4ull << 20;
      out->device_positions = lay ? lay->device_positions : 128;
      out->strata_from = lay ? lay->strata_from : 128;
      return 0;
    };
    g_probe_del.api.startup_query_switches = [](flyx_bmodel*, flyx_startup_switch_info* out) -> int {
      *out = {};
      out->moe_prefill_min_rows = 8;
      out->gdn_round_max_rows = 16;
      return 0;
    };
    g_probe_del.api.startup_measure_event_overhead = [](int32_t repeats, flyx_startup_point_result* out) -> int {
      *out = {};
      out->ok = 1;
      out->min_ms = 0.002;
      out->max_ms = 0.003;
      out->sample_count = std::max(1, repeats);
      return 0;
    };
    g_probe_del.api.startup_measure_pcie = [](int32_t, int32_t, uint64_t bytes, int32_t repeats,
                                              flyx_startup_point_result* out) -> int {
      *out = {};
      out->ok = 1;
      out->min_ms = 0.01 + double(bytes) / 2e7;
      out->max_ms = out->min_ms * 1.05;
      out->sample_count = std::max(1, repeats);
      return 0;
    };
    g_probe_del.api.startup_measure_stages = [](flyx_bmodel*, const flyx_startup_stage_req* req,
                                                flyx_startup_stages_result* out) -> int {
      *out = {};
      if (!req) return -1;
      const double r = double(std::max(1, req->rows));
      const double c = double(std::max(0, req->context_pos));
      const int reps = std::max(1, req->repeats);
      const int32_t bkind =
          (req->block_index >= 0 && size_t(req->block_index) < g_probe_del.block_kinds.size())
              ? g_probe_del.block_kinds[size_t(req->block_index)]
              : -1;
      std::vector<const char*> ids;
      if (bkind == FLYX_BLOCK_ATTN || bkind == FLYX_BLOCK_REL_ATTN) {
        ids = {"attn_qkv", "attn_gpu", "attn_gpu_decode", "attn_gpu_prefill", "attn_o"};
      } else if (req->bypass_cold_cpu == 2) {
        ids = {"moe_merge"};
      } else if (req->bypass_cold_cpu == 3) {
        ids = {"moe_gpu_act"};
      } else if (req->bypass_cold_cpu >= 10) {
        ids = {"moe_gpu"};
      } else {
        ids = {"moe_router", "moe_router_decode", "moe_router_prefill", "moe_gpu", "moe_gpu_decode",
               "moe_gpu_prefill", "moe_shared", "moe_merge", "moe_gpu_act"};
      }
      out->ok = 1;
      out->sample_count = reps;
      out->event_overhead_ms = 0.002;
      double sum_min = 0.0;
      for (const char* sid : ids) {
        if (out->n_stages >= 16) break;
        auto& st = out->stages[out->n_stages++];
        std::snprintf(st.stage_id, sizeof(st.stage_id), "%s", sid);
        st.min_ms = 0.05 * r + 0.0005 * c;
        st.max_ms = st.min_ms * 1.05;
        st.sample_count = reps;
        sum_min += st.min_ms;
      }
      out->block_min_ms = out->sum_min_ms = sum_min;
      out->block_max_ms = out->sum_max_ms = sum_min * 1.05;
      return 0;
    };
    g_probe_del.api.startup_measure_cpu_moe = [](flyx_bmodel*, int32_t, int32_t rows, int32_t, int32_t repeats,
                                                 flyx_startup_point_result* out) -> int {
      *out = {};
      out->ok = 1;
      out->min_ms = 0.2 * double(std::max(1, rows));
      out->max_ms = out->min_ms * 1.05;
      out->sample_count = std::max(1, repeats);
      return 0;
    };
    g_probe_del.api.startup_measure_graph_capture = [](flyx_bmodel*, int32_t repeats,
                                                       flyx_startup_point_result* out) -> int {
      *out = {};
      out->ok = 1;
      out->min_ms = 0.5;
      out->max_ms = 0.6;
      out->sample_count = std::max(1, repeats);
      return 0;
    };
    g_probe_del.api.startup_measure_concurrent_ram = [](int32_t, uint64_t bytes, int32_t cpu_threads, int32_t repeats,
                                                        flyx_startup_concurrent_ram_result* out) -> int {
      *out = {};
      out->ok = 1;
      out->sample_count = std::max(1, repeats);
      out->cpu_threads = cpu_threads;
      out->probe_bytes = bytes;
      const double b_ms = 0.02 + double(bytes) / 1e7;
      out->cpu_solo_ms = 0.2;
      out->dma_h2d_solo_ms = b_ms;
      out->dma_d2h_solo_ms = b_ms;
      out->concurrent_cpu_h2d_cpu_ms = 0.25;
      out->concurrent_cpu_h2d_dma_ms = b_ms * 1.1;
      out->concurrent_cpu_d2h_cpu_ms = 0.25;
      out->concurrent_cpu_d2h_dma_ms = b_ms * 1.1;
      out->concurrent_h2d_d2h_h2d_ms = b_ms * 1.1;
      out->concurrent_h2d_d2h_d2h_ms = b_ms * 1.1;
      return 0;
    };

    const fs::path trace_file = tmp_dir / (std::string(sc.name) + ".jsonl");
    std::remove(trace_file.string().c_str());
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    EngineOptions eo;
    eo.backend = "test-post-open-probe";
    eo.backend_options = sc.backend_opts;
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.gpu_layers = 1;
    eo.gpu_experts = 4;
    eo.prefill_chunk = 32;
    eo.speculative = false;
    eo.ram_reserve = 0;
    eo.vram_reserve = 0;
    eo.plan_trace_path = trace_file.string();

    Engine e;
    std::string err;
    const bool loaded = e.load(moe_path, eo, &err);
    check(loaded,
          std::string("post-open filter (") + sc.name + "): Engine::load succeeds (" + err + ")");

    // Verify Engine post-open candidate sets in PlanPrices ONLY contain {pass_by_pass} and {opened_cold_path}.
    const auto* pm = e.plan_prices_manager();
    check(pm != nullptr, std::string("post-open filter (") + sc.name + "): PlanPricesManager present");
    if (pm) {
      for (const auto kind : {plan::BatchKind::single, plan::BatchKind::fused_decode}) {
        const auto prices = pm->current_prices(kind);
        check(prices && prices->valid,
              std::string("post-open filter (") + sc.name + "): prices valid for kind");
        if (prices) {
          check(!prices->candidates.empty(),
                std::string("post-open filter (") + sc.name + "): non-empty candidates");
          for (const auto& qc : prices->candidates) {
            check(qc.order == interfaces::PrefillOrder::pass_by_pass,
                  std::string("post-open filter (") + sc.name + "): candidate order == pass_by_pass only");
            check(plan::plan_cold_path(qc) == sc.expected_cp,
                  std::string("post-open filter (") + sc.name + "): candidate cold_path == opened_cold_path only");
          }
          for (const auto& mc : prices->merged_candidates) {
            check(mc.plan.order == interfaces::PrefillOrder::pass_by_pass &&
                      plan::plan_cold_path(mc.plan) == sc.expected_cp,
                  std::string("post-open filter (") + sc.name + "): merged candidate matches {pass_by_pass, opened}");
          }
        }
      }
    }

    // Verify --plan-trace emitted load_capabilities once with exact provenance and prices_built matches.
    std::ifstream tf(trace_file);
    int load_cap_count = 0;
    bool prices_built_ok = false;
    std::string tline;
    while (std::getline(tf, tline)) {
      if (tline.empty()) continue;
      const json j = json::parse(tline);
      const std::string t = j.at("type").get<std::string>();
      if (t == "load_capabilities") {
        ++load_cap_count;
        check(j.at("layer_by_layer_offered").get<bool>() == false,
              std::string("trace provenance (") + sc.name + "): layer_by_layer_offered=false");
        check(!j.at("layer_by_layer_not_offered_reason").get<std::string>().empty(),
              std::string("trace provenance (") + sc.name + "): layer_by_layer_not_offered_reason non-empty");
        check(j.at("opened_cold_path").get<std::string>() == sc.expected_cp_str,
              std::string("trace provenance (") + sc.name + "): opened_cold_path==" + sc.expected_cp_str);
        check(j.at("opened_cold_path_source").get<std::string>() == sc.expected_source,
              std::string("trace provenance (") + sc.name + "): opened_cold_path_source==" + sc.expected_source);
      } else if (t == "prices_built") {
        prices_built_ok = true;
        for (const auto& mc : j.at("merged_candidates")) {
          check(mc["plan"].at("order").get<int>() == int(interfaces::PrefillOrder::pass_by_pass),
                std::string("trace prices_built (") + sc.name + "): only pass_by_pass");
          check(mc["plan"].at("cold_path").get<int>() == int(sc.expected_cp),
                std::string("trace prices_built (") + sc.name + "): only opened_cold_path");
        }
      }
    }
    check(load_cap_count == 1 && prices_built_ok,
          std::string("trace provenance (") + sc.name + "): emitted 1 load_capabilities + prices_built");
  }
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

struct PreOpenOrderingDelegate {
  const flyx_backend_api* base = nullptr;
  flyx_backend_api api{};
  uint64_t mem_total = 16ull << 30;
  uint64_t mem_used = 32ull << 20;
  uint64_t pinned_room = 16ull << 30;
  int seq = 0;
  int pcie_calls = 0;
  int post_open_pcie_calls = 0;
  int open_calls = 0;
  int stage_calls = 0;
  int graph_calls = 0;
  int last_pcie_seq = -1;
  int first_open_seq = -1;
  int first_stage_seq = -1;
  int first_graph_seq = -1;
  uint64_t admitted_free_vram = 0;
  uint64_t admitted_pinned_room = 0;
  uint64_t open_pinned_room = 0;
  int gpu_layers = 1;
  int gpu_experts = 4;
  uint64_t epoch = 10;
  std::vector<int32_t> block_kinds;
};

PreOpenOrderingDelegate g_pre_del;

const flyx_backend_api* pre_del_entry() { return &g_pre_del.api; }

void test_pre_open_pcie_engine_ordering_and_cache() {
  const fs::path tmp_dir = fs::temp_directory_path() / "flyx-pre-open-pcie-engine-test";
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

  const fs::path strata_dir = tmp_dir / "strata";
  fs::create_directories(strata_dir, ec);
  ScopedEnv strata_guard(env::kStrataProfileDir, strata_dir.string().c_str());

  const std::string moe_path = (tmp_dir / "tiny_moe.flyx").string();
  check(flyx::testing::write_file(moe_path, build_tiny_moe_flyx()), "pre-open test: write tiny MoE .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
        "pre-open test: open cpu_ref delegate (" + perr + ")");
  if (!cpu_api) return;
  register_builtin_backend("test-preopen-pcie-probe", pre_del_entry);

  auto setup_delegate = [&](uint64_t init_used, uint64_t init_pinned) {
    g_pre_del = PreOpenOrderingDelegate{};
    g_pre_del.base = cpu_api;
    g_pre_del.api = *cpu_api;
    g_pre_del.api.abi_version = std::max(uint32_t{90}, cpu_api->abi_version);
    g_pre_del.api.struct_size = sizeof(flyx_backend_api);
    g_pre_del.api.name = "test-preopen-pcie-probe";
    g_pre_del.mem_used = init_used;
    g_pre_del.pinned_room = init_pinned;

    g_pre_del.api.probe = [](flyx_device_info* out) -> int {
      const int rc = g_pre_del.base->probe(out);
      if (rc != 0) return rc;
      out->mem_total = g_pre_del.mem_total;
      out->mem_free = g_pre_del.mem_total - g_pre_del.mem_used;
      out->reserve_floor = 0;
      return 0;
    };
    g_pre_del.api.device_stats = [](flyx_device_stats* out) -> int {
      *out = {};
      out->mem_total = g_pre_del.mem_total;
      out->mem_used = g_pre_del.mem_used;
      return 0;
    };
    g_pre_del.api.free_pinned_ram_bytes = [](uint64_t* out_room) -> int {
      *out_room = g_pre_del.pinned_room;
      return 0;
    };
    g_pre_del.api.estimate_load = [](const flyx_model_desc*, const flyx_open_options* oo, uint64_t, uint64_t,
                                       flyx_load_estimate* out) -> int {
      *out = {};
      const int gl = oo ? flyx_decode_cap(oo->gpu_layers_plus_one) : 1;
      const int ge = oo ? flyx_decode_cap(oo->gpu_experts_plus_one) : 4;
      out->dense_layers = 1;
      out->experts_per_layer = 8;
      out->weights_bytes = (gl > 0 ? (64ull << 10) : 0) + uint64_t(std::max(0, ge)) * (32ull << 10);
      out->offload_pinned_bytes = (gl == 0 ? (64ull << 10) : 0) + uint64_t(std::max(0, 8 - ge)) * (32ull << 10);
      out->session_bytes = 256ull << 10;
      out->prefill_fixed_bytes = 256ull << 10;
      out->prefill_row_bytes = 1024;
      return 0;
    };
    g_pre_del.api.estimate_load_layout = [](const flyx_model_desc*, const flyx_open_layout_options* lo, uint64_t,
                                              uint64_t, flyx_load_estimate* out,
                                              flyx_dense_stream_estimate* dense) -> int {
      *out = {};
      *dense = {};
      const int gl = flyx_decode_cap(lo->open.gpu_layers_plus_one);
      const int ge = lo->n_layer_gpu_experts > 0 ? lo->layer_gpu_experts[0] : 4;
      out->dense_layers = 1;
      out->experts_per_layer = 8;
      out->weights_bytes = (gl > 0 ? (64ull << 10) : 0) + uint64_t(std::max(0, ge)) * (32ull << 10);
      dense->pinned_weight_bytes = (gl == 0 ? (64ull << 10) : 0);
      out->offload_pinned_bytes = dense->pinned_weight_bytes + uint64_t(std::max(0, 8 - ge)) * (32ull << 10);
      out->session_bytes = 256ull << 10;
      out->prefill_fixed_bytes = 256ull << 10;
      out->prefill_row_bytes = 1024;
      return 0;
    };
    g_pre_del.api.estimate_load_layout_with_pinned_room = [](const flyx_model_desc* d,
                                                               const flyx_open_layout_options* lo, uint64_t fv,
                                                               uint64_t tv, uint64_t pinned_room,
                                                               flyx_load_estimate* out,
                                                               flyx_dense_stream_estimate* dense) -> int {
      if (g_pre_del.open_calls == 0) {
        g_pre_del.admitted_free_vram = fv;
        g_pre_del.admitted_pinned_room = pinned_room;
      }
      return g_pre_del.api.estimate_load_layout(d, lo, fv, tv, out, dense);
    };
    g_pre_del.api.open_layout = [](const flyx_model_desc* d, const flyx_open_layout_options* lo,
                                     flyx_bmodel** out) -> int {
      ++g_pre_del.seq;
      if (g_pre_del.first_open_seq < 0) g_pre_del.first_open_seq = g_pre_del.seq;
      ++g_pre_del.open_calls;
      g_pre_del.gpu_layers = flyx_decode_cap(lo->open.gpu_layers_plus_one);
      g_pre_del.gpu_experts = lo->n_layer_gpu_experts > 0 ? lo->layer_gpu_experts[0] : 4;
      g_pre_del.block_kinds.clear();
      if (d && d->blocks) {
        for (int32_t bi = 0; bi < d->n_blocks; ++bi) g_pre_del.block_kinds.push_back(d->blocks[bi].kind);
      }
      ++g_pre_del.epoch;
      return g_pre_del.base->open(d, &lo->open, out);
    };
    g_pre_del.api.open_layout_with_pinned_room = [](const flyx_model_desc* d, const flyx_open_layout_options* lo,
                                                       uint64_t pinned_room, flyx_bmodel** out) -> int {
      g_pre_del.open_pinned_room = pinned_room;
      return g_pre_del.api.open_layout(d, lo, out);
    };
    g_pre_del.api.opened_expert_split = [](flyx_bmodel*, int32_t* out, uint32_t count) -> int {
      if (count != 1) return -1;
      out[0] = g_pre_del.gpu_experts;
      return 0;
    };
    g_pre_del.api.opened_placement = [](flyx_bmodel*, flyx_opened_placement* out) -> int {
      *out = {};
      out->gpu_layers = g_pre_del.gpu_layers;
      out->gpu_experts_per_layer = g_pre_del.gpu_experts;
      out->prefill_order = FLYX_OBSERVED_ORDER_PASS_BY_PASS;
      out->cold_path = FLYX_OBSERVED_COLD_GPU_READS_RAM;
      out->device_weight_bytes = (64ull << 10) + uint64_t(g_pre_del.gpu_experts) * (32ull << 10);
      out->placement_epoch = g_pre_del.epoch;
      return 0;
    };
    g_pre_del.api.memory = [](flyx_bmodel*, flyx_memory_info* out) -> int {
      *out = {};
      out->total = g_pre_del.mem_total;
      out->weights = (64ull << 10) + uint64_t(g_pre_del.gpu_experts) * (32ull << 10);
      out->workspace = 64ull << 10;
      const uint64_t used = g_pre_del.mem_used + out->weights + out->workspace;
      out->free = g_pre_del.mem_total > used ? g_pre_del.mem_total - used : 0;
      return 0;
    };
    g_pre_del.api.seq_size = [](flyx_bmodel*, const flyx_seq_layout* lay, flyx_seq_size* out) -> int {
      *out = {};
      out->device = 256ull << 10;
      out->device_positions = lay ? lay->device_positions : 128;
      out->strata_from = lay ? lay->strata_from : 128;
      return 0;
    };
    g_pre_del.api.startup_query_switches = [](flyx_bmodel*, flyx_startup_switch_info* out) -> int {
      *out = {};
      out->moe_prefill_min_rows = 8;
      out->gdn_round_max_rows = 16;
      return 0;
    };
    g_pre_del.api.startup_measure_event_overhead = [](int32_t repeats, flyx_startup_point_result* out) -> int {
      *out = {};
      out->ok = 1;
      out->min_ms = 0.002;
      out->max_ms = 0.003;
      out->sample_count = std::max(1, repeats);
      return 0;
    };
    g_pre_del.api.startup_measure_pcie = [](int32_t, int32_t, uint64_t bytes, int32_t repeats,
                                              flyx_startup_point_result* out) -> int {
      ++g_pre_del.seq;
      g_pre_del.last_pcie_seq = g_pre_del.seq;
      ++g_pre_del.pcie_calls;
      if (g_pre_del.open_calls > 0) ++g_pre_del.post_open_pcie_calls;
      g_pre_del.mem_used = 64ull << 20;
      g_pre_del.pinned_room = 15ull << 30;
      *out = {};
      out->ok = 1;
      out->min_ms = 0.01 + double(bytes) / 2e7;
      out->max_ms = out->min_ms * 1.05;
      out->sample_count = std::max(1, repeats);
      return 0;
    };
    g_pre_del.api.startup_measure_stages = [](flyx_bmodel*, const flyx_startup_stage_req* req,
                                                flyx_startup_stages_result* out) -> int {
      ++g_pre_del.seq;
      if (g_pre_del.first_stage_seq < 0) g_pre_del.first_stage_seq = g_pre_del.seq;
      ++g_pre_del.stage_calls;
      *out = {};
      if (!req) return -1;
      const double r = double(std::max(1, req->rows));
      const double c = double(std::max(0, req->context_pos));
      const int reps = std::max(1, req->repeats);
      const int32_t bkind =
          (req->block_index >= 0 && size_t(req->block_index) < g_pre_del.block_kinds.size())
              ? g_pre_del.block_kinds[size_t(req->block_index)]
              : -1;
      std::vector<const char*> ids;
      if (bkind == FLYX_BLOCK_ATTN || bkind == FLYX_BLOCK_REL_ATTN) {
        ids = {"attn_qkv", "attn_gpu", "attn_gpu_decode", "attn_gpu_prefill", "attn_o"};
      } else if (req->bypass_cold_cpu == 2) {
        ids = {"moe_merge"};
      } else if (req->bypass_cold_cpu == 3) {
        ids = {"moe_gpu_act"};
      } else if (req->bypass_cold_cpu >= 10) {
        ids = {"moe_gpu"};
      } else {
        ids = {"moe_router", "moe_router_decode", "moe_router_prefill", "moe_gpu", "moe_gpu_decode",
               "moe_gpu_prefill", "moe_shared", "moe_merge", "moe_gpu_act"};
      }
      out->ok = 1;
      out->sample_count = reps;
      out->event_overhead_ms = 0.002;
      double sum_min = 0.0;
      for (const char* sid : ids) {
        if (out->n_stages >= 16) break;
        auto& st = out->stages[out->n_stages++];
        std::snprintf(st.stage_id, sizeof(st.stage_id), "%s", sid);
        st.min_ms = 0.05 * r + 0.0005 * c;
        st.max_ms = st.min_ms * 1.05;
        st.sample_count = reps;
        sum_min += st.min_ms;
      }
      out->block_min_ms = out->sum_min_ms = sum_min;
      out->block_max_ms = out->sum_max_ms = sum_min * 1.05;
      return 0;
    };
    g_pre_del.api.startup_measure_cpu_moe = [](flyx_bmodel*, int32_t, int32_t rows, int32_t, int32_t repeats,
                                                 flyx_startup_point_result* out) -> int {
      *out = {};
      out->ok = 1;
      out->min_ms = 0.2 * double(std::max(1, rows));
      out->max_ms = out->min_ms * 1.05;
      out->sample_count = std::max(1, repeats);
      return 0;
    };
    g_pre_del.api.startup_measure_graph_capture = [](flyx_bmodel*, int32_t repeats,
                                                       flyx_startup_point_result* out) -> int {
      ++g_pre_del.seq;
      if (g_pre_del.first_graph_seq < 0) g_pre_del.first_graph_seq = g_pre_del.seq;
      ++g_pre_del.graph_calls;
      *out = {};
      out->ok = 1;
      out->min_ms = 0.5;
      out->max_ms = 0.6;
      out->sample_count = std::max(1, repeats);
      return 0;
    };
    g_pre_del.api.startup_measure_concurrent_ram = [](int32_t, uint64_t bytes, int32_t cpu_threads, int32_t repeats,
                                                        flyx_startup_concurrent_ram_result* out) -> int {
      *out = {};
      out->ok = 1;
      out->sample_count = std::max(1, repeats);
      out->cpu_threads = cpu_threads;
      out->probe_bytes = bytes;
      const double b_ms = 0.02 + double(bytes) / 1e7;
      out->cpu_solo_ms = 0.2;
      out->dma_h2d_solo_ms = b_ms;
      out->dma_d2h_solo_ms = b_ms;
      out->concurrent_cpu_h2d_cpu_ms = 0.25;
      out->concurrent_cpu_h2d_dma_ms = b_ms * 1.1;
      out->concurrent_cpu_d2h_cpu_ms = 0.25;
      out->concurrent_cpu_d2h_dma_ms = b_ms * 1.1;
      out->concurrent_h2d_d2h_h2d_ms = b_ms * 1.1;
      out->concurrent_h2d_d2h_d2h_ms = b_ms * 1.1;
      return 0;
    };
  };

  EngineOptions eo;
  eo.backend = "test-preopen-pcie-probe";
  eo.max_ctx = 128;
  eo.ctx_given = true;
  eo.gpu_layers = 1;
  eo.gpu_experts = 4;
  eo.prefill_chunk = 32;
  eo.speculative = false;
  eo.ram_reserve = 0;
  eo.vram_reserve = 0;

  // 1. Default-OFF: FLYX_USE_NEW_PLANNER=0 NEVER runs pre-open PCIe measurement.
  {
    setup_delegate(32ull << 20, 16ull << 30);
    ScopedEnv off_guard(env::kUseNewPlanner, "0");
    Engine e;
    std::string err;
    (void)e.load(moe_path, eo, &err);
    check(g_pre_del.pcie_calls == 0, "FLYX_USE_NEW_PLANNER=0 never calls startup_measure_pcie");
  }

  // 2. FLYX_USE_NEW_PLANNER=1 (cold): runs pre-open PCIe strictly BEFORE open().
  const fs::path cold_trace = tmp_dir / "cold_preopen.jsonl";
  std::remove(cold_trace.string().c_str());
  {
    setup_delegate(32ull << 20, 16ull << 30);
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    eo.plan_trace_path = cold_trace.string();
    Engine e;
    std::string err;
    const bool loaded = e.load(moe_path, eo, &err);
    check(loaded, "Rule 12 cold Engine::load succeeds (" + err + ")");
    check(g_pre_del.pcie_calls > 0, "Rule 12 cold load probes PCIe");
    check(g_pre_del.post_open_pcie_calls == 0, "Rule 12 post-open run_startup_measurement makes 0 PCIe calls");
    check(g_pre_del.last_pcie_seq >= 0 && g_pre_del.first_open_seq > g_pre_del.last_pcie_seq,
          "Rule 12 pre-open PCIe finishes strictly BEFORE open()");
    check(g_pre_del.first_stage_seq > g_pre_del.first_open_seq &&
              g_pre_del.first_graph_seq > g_pre_del.first_open_seq,
          "Rule 12 kernel and graph-capture probes stay strictly AFTER open()");
    check(g_pre_del.admitted_free_vram == g_pre_del.mem_total - (64ull << 20),
          "Rule 12 open() admission reads live free VRAM AFTER pre-open PCIe returns");
    check(g_pre_del.admitted_pinned_room == (15ull << 30) && g_pre_del.open_pinned_room == (15ull << 30),
          "Rule 12 open() admission reads live free pinned RAM AFTER pre-open PCIe returns");

    std::ifstream tf(cold_trace);
    int pre_idx = -1, open_idx = -1, idx = 0;
    bool pre_ok = false;
    std::string tline;
    while (std::getline(tf, tline)) {
      if (tline.empty()) continue;
      const json j = json::parse(tline);
      const std::string t = j.at("type").get<std::string>();
      if (t == "pre_open_pcie_measurement") {
        pre_idx = idx;
        const uint64_t vb = j.at("free_vram_before").get<uint64_t>();
        const uint64_t va = j.at("free_vram_after").get<uint64_t>();
        const int64_t vd = j.at("free_vram_delta").get<int64_t>();
        pre_ok = (vb == g_pre_del.mem_total - (32ull << 20)) &&
                 (va == g_pre_del.mem_total - (64ull << 20)) &&
                 (vd == static_cast<int64_t>(va) - static_cast<int64_t>(vb)) &&
                 (j.at("cache_hit").get<bool>() == false) &&
                 (j.at("top_bytes").get<uint64_t>() > 0) &&
                 (j.at("scopes_measured").get<int>() == g_pre_del.pcie_calls) &&
                 j.at("scopes_skipped_for_budget").is_array() &&
                 j.at("scopes_skipped_for_vram").is_array();
      } else if (t == "opened_placement") {
        open_idx = idx;
      }
      ++idx;
    }
    check(pre_ok && pre_idx >= 0 && open_idx > pre_idx,
          "Rule 12 cold --plan-trace emits pre_open_pcie_measurement with before/after/delta before opened_placement");
  }

  // 3. Second load with same cache: 0 startup_measure_pcie calls (cache_hit = true).
  const fs::path warm_trace = tmp_dir / "warm_preopen.jsonl";
  std::remove(warm_trace.string().c_str());
  {
    setup_delegate(32ull << 20, 16ull << 30);
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    eo.plan_trace_path = warm_trace.string();
    Engine e;
    std::string err;
    const bool loaded = e.load(moe_path, eo, &err);
    check(loaded, "Rule 12 warm Engine::load succeeds (" + err + ")");
    check(g_pre_del.pcie_calls == 0, "Rule 12 warm second load issues 0 startup_measure_pcie calls");

    std::ifstream tf(warm_trace);
    bool warm_pre_ok = false;
    std::string tline;
    while (std::getline(tf, tline)) {
      if (tline.empty()) continue;
      const json j = json::parse(tline);
      if (j.at("type").get<std::string>() == "pre_open_pcie_measurement") {
        warm_pre_ok = (j.at("cache_hit").get<bool>() == true) &&
                      (j.at("scopes_measured").get<int>() == 0) &&
                      (j.at("top_bytes").get<uint64_t>() > 0);
      }
    }
    check(warm_pre_ok, "Rule 12 warm --plan-trace records cache_hit=true and scopes_measured=0");
  }
}

}  // namespace

int main() {
  real_load_trace_success_and_off();
  test_post_open_filter_and_trace_provenance();
  test_row_buffer_cache_roundtrip();
  test_pre_open_pcie_engine_ordering_and_cache();
  return flyx::test::finish("plan_trace_test");
}
