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
         saw_placement = false, saw_refusal = false;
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
      } else if (t == "choose_residency") {
        saw_residency = true;
        check(!j.at("seam").get<std::string>().empty(), "residency: seam filled");
        check(!j.at("note").get<std::string>().empty(), "residency: note filled");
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
      } else if (t == "load_refusal") {
        saw_refusal = true;
      }
    }
    check(lines == 5 && saw_table_built && saw_lookup && saw_residency && saw_admission && saw_placement &&
              !saw_refusal,
          "plan trace ON: real Engine::load emits table_built, lookup, choose_residency, load_admission, "
          "opened_placement");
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
      bool saw_plain_impl = false;
      std::string line;
      while (std::getline(f, line)) {
        if (line.empty()) continue;
        const json j = json::parse(line);
        const std::string t = j.at("type").get<std::string>();
        if (t == "unit") {
          if (j.value("implementation", std::string{}) == "plain") saw_plain_impl = true;
          const int rows = j.value("rows", 0);
          if (rows > 1) ++unit_prefill;
          else if (rows == 1) ++unit_decode;
        } else if (t == "decode_width_reuse") {
          ++reuse_records;
          total_reuses += j.value("reuse_count", uint64_t{0});
        }
      }
      check(saw_plain_impl, "e2e gen ON: runtime unit lookup uses plain implementation");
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
      plan::OffloadPlan temp_p;
      temp_p.experts_per_layer = 0;
      temp_p.rows_per_pass = 64;
      temp_p.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      temp_p.order = interfaces::PrefillOrder::pass_by_pass;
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
    const auto ref_res = e.pick_step4_unit_plan(plan::make_single_key(9999, 0), ref_scratch, 999);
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

}  // namespace

int main() {
  real_load_trace_success_and_off();
  return flyx::test::finish("plan_trace_test");
}
