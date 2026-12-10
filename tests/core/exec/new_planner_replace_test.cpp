// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PR 4 Step B Part 2 (P7) in-place placement replacement tests behind FLYX_USE_NEW_PLANNER=1:
// - Validation-only pass-boundary pre-check strictly via MemoryTable::check_plan
// - Move-time execution and re-validation strictly via MemoryTable::apply_plan / apply_candidate -> L4
// - All 4 L4 outcomes: applied, rejected, return_later (+ settle_replace_return), isolated (+ discard_after_isolation)
// - Post-move & rollback residency verification, --plan-trace JSONL records, Session::relayout untouched, default-off parity
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/os/env.h"
#include "core/plan/memory_table.h"
#include "core/plan/offload_plan.h"
#include "core/plan/plan_prices.h"
#include "core/plan/speed_table.h"
#include "core/session/session.h"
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

std::string build_tiny_moe_flyx(int n_layers = 2) {
  constexpr int V = 257;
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
  add_bf16("token_embd.weight", {V, 32}, 0x3c00);
  add_bf16("output_norm.weight", {32}, 0x3f80);
  for (int layer = 0; layer < n_layers; ++layer) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    add_bf16(p + "attn_norm.weight", {32}, 0x3f80);
    add_bf16(p + "attn_q.weight", {64, 32}, 0x3c00);
    add_bf16(p + "attn_k.weight", {16, 32}, 0x3c00);
    add_bf16(p + "attn_v.weight", {16, 32}, 0x3c00);
    add_bf16(p + "attn_output.weight", {32, 32}, 0x3c00);
    add_bf16(p + "attn_q_norm.weight", {8}, 0x3f80);
    add_bf16(p + "attn_k_norm.weight", {8}, 0x3f80);
    add_bf16(p + "post_attention_norm.weight", {32}, 0x3f80);
    add_bf16(p + "ffn_gate_inp.weight", {8, 32}, 0x3c00);
    add_bf16(p + "ffn_gate_exps.weight", {8, 16, 32}, 0x3c00);
    add_bf16(p + "ffn_up_exps.weight", {8, 16, 32}, 0x3c00);
    add_bf16(p + "ffn_down_exps.weight", {8, 32, 16}, 0x3c00);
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
      {"arch", "qwen4exp"},
      {"gguf",
       {{"qwen4exp.embedding_length", 32},
        {"qwen4exp.block_count", n_layers},
        {"qwen4exp.context_length", 128},
        {"qwen4exp.attention.head_count", 4},
        {"qwen4exp.attention.head_count_kv", 2},
        {"qwen4exp.attention.key_length", 8},
        {"qwen4exp.attention.value_length", 8},
        {"qwen4exp.rope.dimension_count", 8},
        {"qwen4exp.rope.dimension_sections", {2, 1, 1, 0}},
        {"qwen4exp.attention.layer_norm_rms_epsilon", 1e-6},
        {"qwen4exp.attention.recurrent_layers", std::vector<bool>(size_t(n_layers), false)},
        {"qwen4exp.attention.compress_ratios", std::vector<int>(size_t(n_layers), 0)},
        {"qwen4exp.feed_forward_length", 64},
        {"qwen4exp.expert_count", 8},
        {"qwen4exp.expert_used_count", 2},
        {"qwen4exp.expert_feed_forward_length", 16}}},
      {"tokenizer", {{"pretokenizer", "qwen35"}, {"normalizer", "none"}, {"n_tokens", V}, {"eos_ids", {256}}}},
      {"tensors", tensors},
      {"blobs", blobs},
  };
  return flyx::testing::flyx_file(header.dump(), data);
}

plan::SpeedTable build_moe_speed_table(const std::string& model_path, int n_layers, int rows_per_pass, int max_ctx,
                                       const std::vector<std::pair<std::string, std::string>>& stage_kernels,
                                       int gpu_layers, const std::vector<int32_t>& layer_experts) {
  (void)gpu_layers;
  plan::SpeedTable speed;
  speed.version = 1;
  std::string diag;
  auto add_xfer = [&](interfaces::WorkStage::Device dev) {
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::bytes;
    s.device = dev;
    s.cpu_threads = 1;
    s.points = {{0, 0, 0, 1.0, 1e-9, 1e-9, 4, 0.0},
                {0, 0, 0, 1e18, 1e18 * 1e-9, 1e18 * 1e-9, 4, 0.0}};
    check(plan::insert_measurement_series(speed, s, &diag),
          "replace helper: insert transfer series (" + diag + ")");
  };
  add_xfer(interfaces::WorkStage::Device::pcie_h2d);
  add_xfer(interfaces::WorkStage::Device::pcie_d2h);
  add_xfer(interfaces::WorkStage::Device::disk);
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::shrink, 1ull << 20, 0.1, 0.1, 4, &diag),
        "replace helper: shrink 1 (" + diag + ")");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::shrink, 16ull << 30, 1.0, 1.0, 4, &diag),
        "replace helper: shrink 2 (" + diag + ")");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::grow, 1ull << 20, 0.1, 0.1, 4, &diag),
        "replace helper: grow 1 (" + diag + ")");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::grow, 16ull << 30, 1.0, 1.0, 4, &diag),
        "replace helper: grow 2 (" + diag + ")");
  speed.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};

  ModelFile mf;
  std::string merr;
  check(mf.open(model_path, &merr), "replace helper: open ModelFile (" + merr + ")");
  interfaces::ModelOptions mo;
  mo.speculative = false;
  mo.drafter = "none";
  auto m = interfaces::open_model(mf, mo, &merr);
  check(m != nullptr, "replace helper: open Model (" + merr + ")");
  if (!m) return speed;

  interfaces::ExpertRowCounts routes;
  routes.counted_by = interfaces::BytesCountedBy::backend_formula;
  routes.rows_per_expert.resize(size_t(n_layers), std::vector<double>(8, 0.0));
  for (int l = 0; l < n_layers; ++l) {
    const int exp = l < int(layer_experts.size()) ? layer_experts[size_t(l)] : 0;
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
      for (int e = 0; e < exp; ++e) in.placement.gpu_experts.push_back(e);
      for (int e = exp; e < 8; ++e) in.placement.cold_expert_indices.push_back(e);
      in.expert_rows = &routes;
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
              "replace helper: insert stage series (" + diag + ")");
      }
    }
  }
  return speed;
}

struct ReplaceDelegateState {
  const flyx_backend_api* base = nullptr;
  flyx_backend_api api{};
  uint64_t mem_total = 256ull << 20;
  uint64_t mem_free = 160ull << 20;
  uint64_t size_query_device_tick = 0;
  uint64_t weights_per_expert = 4ull << 20;
  uint64_t base_dense_bytes = 8ull << 20;
  uint64_t ws_bytes = 16ull << 20;
  uint64_t seq_device_bytes = 1ull << 20;
  int gpu_layers = 2;
  int gpu_experts = 6;
  std::vector<int32_t> bound_experts = {6, 6};
  uint64_t epoch = 1;
  int move_calls = 0;
  int barrier_probes = 0;
  bool fail_forward_with_oom = false;
  bool fail_rollback = false;
  bool contradict_post_move = false;
  bool refuse_open_request = false;
  bool refuse_residency_retryable = false;
  bool ignore_residency_moves = false;
  std::optional<int> opened_gpu_layers_override;
  std::optional<int> opened_order_override;
  std::optional<int> opened_cold_path_override;
  std::optional<int> opened_experts_override;
} g_rep;

const flyx_backend_api* replace_delegate_entry() { return &g_rep.api; }

uint64_t weights_for_cap(int cap) {
  return uint64_t(g_rep.gpu_layers) * g_rep.base_dense_bytes + uint64_t(cap) * 2ull * g_rep.weights_per_expert;
}

void reset_replace_delegate(const flyx_backend_api* base) {
  g_rep = ReplaceDelegateState{};
  g_rep.base = base;
  g_rep.api = *base;
  g_rep.api.set_resource_plan = nullptr;
  g_rep.api.name = "test-p7-replace";
  g_rep.api.abi_version = FLYX_BACKEND_ABI_VERSION;
  g_rep.api.struct_size = sizeof(flyx_backend_api);
  g_rep.api.probe = [](flyx_device_info* out) -> int {
    const int rc = g_rep.base->probe(out);
    if (rc != 0) return rc;
    out->mem_total = g_rep.mem_total;
    out->mem_free = g_rep.mem_free;
    out->reserve_floor = 0;
    return 0;
  };
  g_rep.api.device_stats = [](flyx_device_stats* out) -> int {
    *out = {};
    out->mem_total = g_rep.mem_total;
    out->mem_used = g_rep.mem_total > g_rep.mem_free ? g_rep.mem_total - g_rep.mem_free : g_rep.mem_total;
    return 0;
  };
  g_rep.api.free_pinned_ram_bytes = [](uint64_t* out) -> int {
    *out = 16ull << 30;
    return 0;
  };
  g_rep.api.estimate_load_layout_with_pinned_room =
      [](const flyx_model_desc*, const flyx_open_layout_options* layout, uint64_t, uint64_t, uint64_t,
         flyx_load_estimate* out, flyx_dense_stream_estimate* dense) -> int {
    if (!layout || layout->n_layer_gpu_experts != 2) return -1;
    const int32_t* counts = layout->layer_gpu_experts;
    const int cap = std::max(counts[0], counts[1]);
    *out = {};
    *dense = {};
    out->weights_bytes = uint64_t(g_rep.gpu_layers) * g_rep.base_dense_bytes +
                         uint64_t(counts[0] + counts[1]) * g_rep.weights_per_expert;
    out->offload_pinned_bytes = uint64_t(16 - counts[0] - counts[1]) * g_rep.weights_per_expert;
    out->experts_per_layer = cap;
    out->dense_layers = g_rep.gpu_layers;
    out->session_bytes = g_rep.seq_device_bytes;
    out->prefill_fixed_bytes = g_rep.ws_bytes;
    return 0;
  };
  g_rep.api.estimate_load_layout =
      [](const flyx_model_desc* d, const flyx_open_layout_options* layout, uint64_t fv, uint64_t tv,
         flyx_load_estimate* out, flyx_dense_stream_estimate* dense) -> int {
    return g_rep.api.estimate_load_layout_with_pinned_room(d, layout, fv, tv, UINT64_MAX, out, dense);
  };
  g_rep.api.estimate_load = [](const flyx_model_desc*, const flyx_open_options* oo, uint64_t, uint64_t,
                               flyx_load_estimate* out) -> int {
    const int cap = flyx_decode_cap(oo ? oo->gpu_experts_plus_one : 0);
    const int eff = cap >= 0 ? cap : g_rep.gpu_experts;
    *out = {};
    out->weights_bytes = weights_for_cap(eff);
    out->offload_pinned_bytes = uint64_t(16 - 2 * eff) * g_rep.weights_per_expert;
    out->experts_per_layer = eff;
    out->dense_layers = g_rep.gpu_layers;
    out->session_bytes = g_rep.seq_device_bytes;
    out->prefill_fixed_bytes = g_rep.ws_bytes;
    return 0;
  };
  g_rep.api.open_layout_with_pinned_room = [](const flyx_model_desc* d, const flyx_open_layout_options* layout,
                                              uint64_t, flyx_bmodel** out) -> int {
    g_rep.bound_experts.assign(layout->layer_gpu_experts,
                               layout->layer_gpu_experts + layout->n_layer_gpu_experts);
    g_rep.gpu_experts = *std::max_element(g_rep.bound_experts.begin(), g_rep.bound_experts.end());
    ++g_rep.epoch;
    return g_rep.base->open(d, &layout->open, out);
  };
  g_rep.api.open_layout = [](const flyx_model_desc* d, const flyx_open_layout_options* layout,
                             flyx_bmodel** out) -> int {
    return g_rep.api.open_layout_with_pinned_room(d, layout, UINT64_MAX, out);
  };
  g_rep.api.opened_expert_split = [](flyx_bmodel*, int32_t* out, uint32_t count) -> int {
    if (count != g_rep.bound_experts.size()) return -1;
    std::copy(g_rep.bound_experts.begin(), g_rep.bound_experts.end(), out);
    return 0;
  };
  g_rep.api.opened_placement = [](flyx_bmodel*, flyx_opened_placement* out) -> int {
    *out = {};
    out->gpu_layers = g_rep.opened_gpu_layers_override.value_or(g_rep.gpu_layers);
    out->gpu_experts_per_layer = g_rep.opened_experts_override.value_or(g_rep.gpu_experts);
    out->prefill_order = g_rep.opened_order_override.value_or(FLYX_OBSERVED_ORDER_PASS_BY_PASS);
    out->cold_path = g_rep.opened_cold_path_override.value_or(FLYX_OBSERVED_COLD_GPU_READS_RAM);
    out->device_weight_bytes = weights_for_cap(g_rep.gpu_experts);
    out->placement_epoch = g_rep.epoch;
    return 0;
  };
  g_rep.api.layer_ready = [](flyx_bmodel*, int32_t) -> int { return 1; };
  g_rep.api.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) -> int {
    g_rep.mem_free -= std::min(g_rep.mem_free, g_rep.size_query_device_tick);
    g_rep.size_query_device_tick = 0;
    const int rc = g_rep.base->seq_size(m, layout, out);
    if (rc == 0) {
      out->device = g_rep.seq_device_bytes;
      out->device_positions = layout->device_positions;
      out->strata_from = layout->strata_from;
    }
    return rc;
  };
  g_rep.api.memory = [](flyx_bmodel*, flyx_memory_info* out) -> int {
    *out = {};
    out->total = g_rep.mem_total;
    out->weights = weights_for_cap(g_rep.gpu_experts);
    out->workspace = g_rep.ws_bytes;
    out->free = g_rep.mem_free;
    return 0;
  };
  g_rep.api.set_expert_residency = [](flyx_bmodel*, int32_t experts, flyx_residency_cost* cost) -> int {
    if (cost) *cost = {};
    if (experts < 0) {
      ++g_rep.barrier_probes;
      return g_rep.refuse_open_request ? 1 : 0;
    }
    ++g_rep.move_calls;
    if (experts != g_rep.gpu_experts) {
      if (std::exchange(g_rep.refuse_residency_retryable, false)) {
        return 1;
      }
      if (g_rep.ignore_residency_moves) {
        return 0;
      }
      if (std::exchange(g_rep.fail_forward_with_oom, false)) {
        return FLYX_ERR_OOM;
      }
      if (experts > g_rep.gpu_experts && std::exchange(g_rep.fail_rollback, false)) {
        // Simulate failed rollback after forward partial/contradictory move.
        return -1;
      }
      const uint64_t old_w = weights_for_cap(g_rep.gpu_experts);
      if (g_rep.contradict_post_move) {
        g_rep.bound_experts = {experts, std::max(0, experts - 1)};
      } else {
        g_rep.bound_experts = {experts, experts};
      }
      g_rep.gpu_experts = experts;
      ++g_rep.epoch;
      if (cost) {
        const uint64_t new_w = weights_for_cap(experts);
        cost->bytes = old_w > new_w ? old_w - new_w : new_w - old_w;
        cost->pages = std::max<uint32_t>(1, uint32_t(cost->bytes >> 20));
        cost->ms = 1.0;
      }
    }
    return 0;
  };
}

std::vector<json> read_trace_events(const fs::path& trace_path) {
  std::vector<json> events;
  std::ifstream in(trace_path);
  for (std::string line; std::getline(in, line);) {
    if (!line.empty()) events.push_back(json::parse(line));
  }
  return events;
}

}  // namespace

int main() {
  const fs::path tmp_dir = fs::temp_directory_path() / "flyx-new-planner-replace-test";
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

  const std::string model_path = (tmp_dir / "tiny_moe_replace.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_moe_flyx(2)), "write 2-layer MoE .flyx");

  EngineOptions cpu_probe;
  cpu_probe.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info device{};
  std::string err;
  check(open_backend(cpu_probe, &lib, &cpu_api, &device, &err) && cpu_api, "open cpu_ref delegate (" + err + ")");
  if (!cpu_api) return 1;
  register_builtin_backend("test-p7-replace", replace_delegate_entry);

  const std::vector<std::pair<std::string, std::string>> kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"moe_router", "cpu_ref"}, {"moe_gpu", "cpu_ref"},
  };
  os::HostMemory host{};
  host.total = host.host_total = 32ull << 30;
  host.available = host.host_available = 16ull << 30;
  os::ScopedHostMemoryForTest host_guard([host] { return host; });

  auto make_opts = [&](const fs::path& trace_path) {
    EngineOptions eo;
    eo.backend = "test-p7-replace";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.ram_reserve = 0;
    eo.vram_reserve = 0;
    eo.gpu_layers = 2;
    eo.plan_trace_path = trace_path.string();
    return eo;
  };

  // (1) L4 applied + check_plan precheck + post-move split verification + plan_move routing + Session::relayout untouched.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    const fs::path trace_path = tmp_dir / "trace_applied.jsonl";
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(trace_path), &err);
    check(loaded, "P7 applied: Engine::load succeeds (" + err + ")");
    if (loaded) {
      check(e.new_planner_active() && e.plan_dynamic(), "P7 applied: new planner placement & dyn_.on initialized");
      const uint64_t initial_epoch = e.new_planner_epoch();
      const int initial_experts = plan::plan_min_resident_experts(e.new_planner_active_candidate().placement);

      Session s(&e);
      const bool s_ok = s.init(&err);
      check(s_ok && s.seq() != nullptr, "P7 applied: Session initialized (" + err + ")");
      if (s_ok) {
        // Pass-boundary refusal (another_request_open=true with move_requested=true) goes through check_plan, 0 moves.
        const int moves_before_refuse = g_rep.move_calls;
        Engine::NewPlannerReplaceRequest busy_req;
        busy_req.gpu_experts_per_layer = std::max(1, initial_experts - 2);
        busy_req.another_request_open = true;
        busy_req.move_requested = true;
        const auto refused = e.plan_replace(s, busy_req);
        check(refused.checked_before_move && refused.status == plan::ApplyStatus::rejected && !refused.moved &&
                  g_rep.move_calls == moves_before_refuse,
              "P7 pass-boundary check_plan refuses open request without invoking move");
        check(e.new_planner_epoch() == initial_epoch &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == initial_experts &&
                  e.plan_dynamic(),
              "P7 rejected preserves prior split, epoch, and keeps dyn_.on active");

        // Clean in-place move via check_plan -> apply_plan -> L4 applied.
        Engine::NewPlannerReplaceRequest apply_req;
        apply_req.gpu_experts_per_layer = std::max(1, initial_experts - 2);
        apply_req.in_place = true;
        apply_req.move_requested = true;
        apply_req.why = "test in-place shrink";
        const auto applied = e.plan_replace(s, apply_req);
        check(applied.checked_before_move && applied.applied_via_l4 && applied.status == plan::ApplyStatus::applied &&
                  applied.moved && applied.published_epoch > initial_epoch,
              "P7 applied moves through check_plan -> apply_plan and advances epoch (" + applied.reason + ")");
        check(plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) ==
                      apply_req.gpu_experts_per_layer &&
                  e.loaded_layer_residency().size() == 2 &&
                  e.loaded_layer_residency()[0].resident_experts == apply_req.gpu_experts_per_layer &&
                  g_rep.bound_experts ==
                      std::vector<int32_t>{apply_req.gpu_experts_per_layer, apply_req.gpu_experts_per_layer},
              "P7 applied verifies and publishes updated per-layer split");

        // Engine::plan_move routes cleanly through L4 plan_replace under FLYX_USE_NEW_PLANNER=1.
        Engine::PlanEstimate grow_est;
        grow_est.ok = true;
        grow_est.experts = initial_experts;
        grow_est.rows = 64;
        grow_est.device_positions = s.plan().layout.device_positions;
        grow_est.copies_host = s.plan().layout.copy_host;
        grow_est.strata_from = s.plan().layout.strata_from;
        grow_est.in_place = true;
        Engine::PlanChange change;
        const uint64_t epoch_before_grow = e.new_planner_epoch();
        const bool pm_ok = e.plan_move(s, grow_est, {}, "test plan_move route", &change);
        check(pm_ok && change.epoch > 0 && e.new_planner_epoch() > epoch_before_grow &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == initial_experts,
              "P7 plan_move routes through check_plan -> apply_plan (" + change.why + ")");

        // Session::relayout remains intact and usable alongside P7.
        Session::Relayout rel;
        std::string rel_err;
        const bool rel_ok = s.relayout(s.plan(), {}, &rel, &rel_err);
        check(rel_ok && s.seq() != nullptr, "P7 Session::relayout stays intact (" + rel_err + ")");

        const auto events = read_trace_events(trace_path);
        bool saw_move = false, saw_refusal = false, saw_distinct_move = false;
        for (const auto& ev : events) {
          if (ev.value("type", "") == "plan_move") {
            saw_move = true;
            const std::string from_s = ev.value("from", "");
            const std::string to_s = ev.value("to", "");
            if (!from_s.empty() && !to_s.empty() && from_s != to_s) saw_distinct_move = true;
          }
          if (ev.value("type", "") == "plan_refusal") saw_refusal = true;
        }
        check(saw_move && saw_distinct_move && saw_refusal,
              "P7 --plan-trace records plan_move with distinct from/to and plan_refusal JSONL entries");
      }
    }
  }

  // (2) L4 rejected after OOM + verified rollback keeps old split intact and keeps dyn_.on active.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    const fs::path trace_path = tmp_dir / "trace_rollback.jsonl";
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(trace_path), &err);
    check(loaded, "P7 rollback: load succeeds (" + err + ")");
    if (loaded) {
      Session s(&e);
      const bool s_ok = s.init(&err);
      check(s_ok, "P7 rollback: session init (" + err + ")");
      if (s_ok) {
        const uint64_t ep0 = e.new_planner_epoch();
        const int exp0 = plan::plan_min_resident_experts(e.new_planner_active_candidate().placement);

        g_rep.fail_forward_with_oom = true;
        Engine::NewPlannerReplaceRequest req;
        req.gpu_experts_per_layer = std::max(1, exp0 - 2);
        req.move_requested = true;
        const auto r = e.plan_replace(s, req);
        check(r.status == plan::ApplyStatus::rejected && !r.moved && !e.borrow_isolated(nullptr) &&
                  e.plan_dynamic() && s.seq() != nullptr &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == exp0 &&
                  e.new_planner_epoch() == ep0,
              "P7 clean backend OOM refusal preserves prior split, epoch, dyn_.on, and session (" + r.reason + ")");
      }
    }
  }

  // (3) L4 return_later -> settle_replace_return -> applied.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    const fs::path trace_path = tmp_dir / "trace_return_later.jsonl";
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(trace_path), &err);
    check(loaded, "P7 return_later: load succeeds (" + err + ")");
    if (loaded) {
      Session s(&e);
      const bool s_ok = s.init(&err);
      check(s_ok, "P7 return_later: session init (" + err + ")");
      if (s_ok) {
        const uint64_t ep0 = e.new_planner_epoch();

        Engine::NewPlannerReplaceRequest defer_req;
        defer_req.gpu_experts_per_layer =
            plan::plan_min_resident_experts(e.new_planner_active_candidate().placement);
        defer_req.move_requested = false;
        defer_req.another_request_open = true;
        defer_req.return_bytes = 1ull << 20;
        const auto deferred = e.plan_replace(s, defer_req);
        check(deferred.status == plan::ApplyStatus::return_later && deferred.return_reserved && !deferred.moved &&
                  e.new_planner_deferred_return().has_value() && e.new_planner_epoch() == ep0,
              "P7 return_later defers without corrupting split or epoch (" + deferred.reason + ")");

        const auto still_open = e.settle_replace_return(/*another_request_open=*/true);
        check(still_open.status == plan::ApplyStatus::return_later && e.new_planner_deferred_return().has_value(),
              "P7 settle_replace_return remains return_later while another request is open");

        const auto settled = e.settle_replace_return(/*another_request_open=*/false);
        check(settled.status == plan::ApplyStatus::applied && !e.new_planner_deferred_return().has_value() &&
                  settled.published_epoch > ep0,
              "P7 settle_replace_return applies cleanly once quiescent (" + settled.reason + ")");

        const auto events = read_trace_events(trace_path);
        bool saw_defer = false, saw_settle = false;
        for (const auto& ev : events) {
          if (ev.value("type", "") == "plan_defer") saw_defer = true;
          if (ev.value("type", "") == "plan_settle") saw_settle = true;
        }
        check(saw_defer && saw_settle, "P7 --plan-trace emits plan_defer and plan_settle records");
      }
    }
  }

  // (4) L4 isolated + Session::discard_after_isolation on torn move / contradictory post-move placement.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    const fs::path trace_path = tmp_dir / "trace_isolated.jsonl";
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(trace_path), &err);
    check(loaded, "P7 isolated: load succeeds (" + err + ")");
    if (loaded) {
      Session s(&e);
      const bool s_ok = s.init(&err);
      check(s_ok, "P7 isolated: session init (" + err + ")");
      if (s_ok) {
        g_rep.contradict_post_move = true;
        g_rep.fail_rollback = true;
        Engine::NewPlannerReplaceRequest tear_req;
        tear_req.gpu_experts_per_layer =
            std::max(1, plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) - 2);
        tear_req.move_requested = true;
        const auto iso = e.plan_replace(s, tear_req);
        std::string iso_why;
        check(iso.status == plan::ApplyStatus::isolated && e.borrow_isolated(&iso_why) && s.seq() == nullptr &&
                  !e.new_planner_active_candidate().present,
              "P7 torn move isolates residency and calls Session::discard_after_isolation (" + iso.reason + ")");

        // Torn session cannot serve any further replacement or tokens.
        Engine::NewPlannerReplaceRequest follow_req;
        follow_req.gpu_experts_per_layer = 4;
        follow_req.move_requested = true;
        const auto after_iso = e.plan_replace(s, follow_req);
        check(after_iso.status == plan::ApplyStatus::isolated && s.seq() == nullptr,
              "P7 subsequent calls stay isolated and refuse without emitting tokens");

        GenerateRequest greq;
        greq.prompt = {1, 2, 3, 4};
        greq.max_new_tokens = 4;
        Generation gen(&s, greq, nullptr);
        while (gen.advance(true) != Generation::Progress::kDone) {
        }
        check(gen.failed() && gen.result().usage.new_tokens == 0,
              "P7 isolated engine/session fails Generation with 0 emitted tokens (" + gen.error() + ")");

        const auto events = read_trace_events(trace_path);
        bool saw_iso = false;
        for (const auto& ev : events) {
          if (ev.value("type", "") == "plan_isolated") saw_iso = true;
        }
        check(saw_iso, "P7 --plan-trace emits plan_isolated record");
      }
    }
  }

  // (5) Non-in-place (!in_place) replacement updates state_bytes_per_ms / relayout_ms and preserves session state.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    const fs::path trace_path = tmp_dir / "trace_relayout.jsonl";
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(trace_path), &err);
    check(loaded, "P7 non-in-place: load succeeds (" + err + ")");
    if (loaded) {
      Session s(&e);
      const bool s_ok = s.init(&err);
      check(s_ok, "P7 non-in-place: session init (" + err + ")");
      if (s_ok) {
        Engine::NewPlannerReplaceRequest rel_req;
        rel_req.gpu_experts_per_layer =
            std::max(1, plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) - 2);
        rel_req.in_place = false;
        rel_req.move_requested = true;
        const auto moved = e.plan_replace(s, rel_req);
        check(moved.status == plan::ApplyStatus::applied && moved.moved && s.seq() != nullptr,
              "P7 non-in-place replacement succeeds and keeps session alive (" + moved.reason + ")");
      }
    }
  }

  // (6) Default-off baseline: FLYX_USE_NEW_PLANNER unset keeps new_planner_active() false.
  {
    ScopedEnv off(env::kUseNewPlanner, nullptr);
    reset_replace_delegate(cpu_api);
    Engine e;
    EngineOptions eo = make_opts({});
    eo.backend = "cpu_ref";
    err.clear();
    const bool loaded = e.load(model_path, eo, &err);
    check(loaded, "P7 default-off load succeeds (" + err + ")");
    check(!e.new_planner_active(), "P7 default-off leaves new_planner_active() false");
  }

  // (7) Blocking 1 regressions:
  //   - unsupported axis changes (gpu_layers, order, cold_path, dense_on_device, scalar/per-cache KV diffs under
  //     in_place) refuse cleanly with 0 set_expert_residency calls;
  //   - post-move snapshot builds strictly from backend readback (opened_placement / memory) and refuses if any axis
  //     did not land instead of copying desired.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(tmp_dir / "trace_b1.jsonl"), &err);
    check(loaded, "Blocking 1: load succeeds (" + err + ")");
    if (loaded) {
      Session s(&e);
      check(s.init(&err), "Blocking 1: session init (" + err + ")");
      if (s.seq()) {
        const int exp0 = plan::plan_min_resident_experts(e.new_planner_active_candidate().placement);
        const int moves0 = g_rep.move_calls;

        // 1a. gpu_layers=1 refuses before move.
        {
          Engine::NewPlannerReplaceRequest req;
          req.gpu_layers = 1;
          req.gpu_experts_per_layer = std::max(1, exp0 - 2);
          req.in_place = false;
          req.move_requested = true;
          const auto r = e.plan_replace(s, req);
          check(r.status == plan::ApplyStatus::rejected && g_rep.move_calls == moves0,
                "Blocking 1: gpu_layers=1 refuses before calling set_expert_residency (" + r.reason + ")");
        }
        // 1b. order=layer_by_layer refuses before move.
        {
          Engine::NewPlannerReplaceRequest req;
          req.order = interfaces::PrefillOrder::layer_by_layer;
          req.has_order = true;
          req.gpu_experts_per_layer = std::max(1, exp0 - 2);
          req.move_requested = true;
          const auto r = e.plan_replace(s, req);
          check(r.status == plan::ApplyStatus::rejected && g_rep.move_calls == moves0,
                "Blocking 1: order=layer_by_layer refuses before calling set_expert_residency (" + r.reason + ")");
        }
        // 1c. cold_path=cpu refuses before move.
        {
          Engine::NewPlannerReplaceRequest req;
          req.cold_path = interfaces::ColdExpertPath::cpu;
          req.has_cold_path = true;
          req.gpu_experts_per_layer = std::max(1, exp0 - 2);
          req.move_requested = true;
          const auto r = e.plan_replace(s, req);
          check(r.status == plan::ApplyStatus::rejected && g_rep.move_calls == moves0,
                "Blocking 1: cold_path=cpu refuses before calling set_expert_residency (" + r.reason + ")");
        }
        // 1d. per-layer dense_on_device change refuses before move.
        {
          Engine::NewPlannerReplaceRequest req;
          req.gpu_experts_per_layer = std::max(1, exp0 - 2);
          req.layer_residency = e.loaded_layer_residency();
          req.layer_residency[1].dense_on_device = !req.layer_residency[1].dense_on_device;
          req.move_requested = true;
          const auto r = e.plan_replace(s, req);
          check(r.status == plan::ApplyStatus::rejected && g_rep.move_calls == moves0,
                "Blocking 1: dense_on_device change refuses before calling set_expert_residency (" + r.reason + ")");
        }
        // 1e. scalar KV change under in_place=true refuses before move (no silent relayout).
        {
          Engine::NewPlannerReplaceRequest req;
          req.gpu_experts_per_layer = exp0;
          req.layout = s.plan().layout;
          req.layout.device_positions = std::max(32, s.plan().layout.device_positions / 2);
          req.has_layout = true;
          req.in_place = true;
          req.move_requested = true;
          const auto r = e.plan_replace(s, req);
          check(r.status == plan::ApplyStatus::rejected && g_rep.move_calls == moves0,
                "Blocking 1: scalar KV diff under in_place=true refuses before moving (" + r.reason + ")");
        }
        // 1f. per-cache KV array change (device_positions_per_cache & copy_host_per_cache) under in_place=true refuses.
        {
          std::vector<int32_t> dev_arr = {64, 128};
          std::vector<int32_t> ch_arr = {1, 0};
          Engine::NewPlannerReplaceRequest req;
          req.gpu_experts_per_layer = exp0;
          req.layout = s.plan().layout;
          req.layout.device_positions_per_cache = dev_arr.data();
          req.layout.n_device_positions = int32_t(dev_arr.size());
          req.layout.copy_host_per_cache = ch_arr.data();
          req.layout.n_copy_host = int32_t(ch_arr.size());
          req.has_layout = true;
          req.in_place = true;
          req.move_requested = true;
          const auto r = e.plan_replace(s, req);
          check(r.status == plan::ApplyStatus::rejected && g_rep.move_calls == moves0,
                "Blocking 1: per-cache KV array diff under in_place=true refuses before moving (" + r.reason + ")");
        }

        // 1g. Post-move readback mismatch (opened_placement contradicts desired) never publishes desired.
        g_rep.opened_gpu_layers_override = 1;
        Engine::NewPlannerReplaceRequest mismatch_req;
        mismatch_req.gpu_experts_per_layer = std::max(1, exp0 - 2);
        mismatch_req.in_place = true;
        mismatch_req.move_requested = true;
        const auto bad = e.plan_replace(s, mismatch_req);
        check(bad.status != plan::ApplyStatus::applied &&
                  e.loaded_layer_residency().size() == 2 &&
                  e.loaded_layer_residency()[0].dense_on_device &&
                  e.loaded_layer_residency()[1].dense_on_device &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) !=
                      mismatch_req.gpu_experts_per_layer,
              "Blocking 1: post-move snapshot builds from backend readback and refuses contradicting axis (" +
                  bad.reason + ")");
      }
    }
  }

  // (8) Blocking 2 + Backlog 6 regressions:
  //   - 8 -> 6 -> defer(8) -> s2 blocked by P7 return fence -> retryable settle refusal holds fence
  //     -> settle(8) moves backend 6 -> 8, verifies 8 landed, emits plan_settle with from != to, releases fence
  //     -> s2 now admits cleanly;
  //   - second run: settle(8) when backend silently stays at 6 refuses/isolates and keeps fence held.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    // Use 192 MiB total / 160 MiB free -> ~180 MiB ledger (~83 MiB free after s1 at 8, ~99 MiB at 6).
    // With return_bytes = 48 MiB, unfenced room at 6 is ~51 MiB, so 64 MiB s2 is fenced out before settle,
    // and fits comfortably inside ~83 MiB once settle(8) completes and releases the fence.
    g_rep.mem_total = 192ull << 20;
    g_rep.mem_free = 160ull << 20;
    g_rep.seq_device_bytes = 1ull << 20;
    const fs::path trace_path = tmp_dir / "trace_b2.jsonl";
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(trace_path), &err);
    check(loaded, "Blocking 2: load succeeds (" + err + ")");
    if (loaded) {
      Session s(&e);
      check(s.init(&err), "Blocking 2: session s1 init (" + err + ")");
      if (s.seq()) {
        // Step 1: move 8 -> 6.
        Engine::NewPlannerReplaceRequest shrink_req;
        shrink_req.gpu_experts_per_layer = 6;
        shrink_req.in_place = true;
        shrink_req.move_requested = true;
        const auto shrunk = e.plan_replace(s, shrink_req);
        check(shrunk.status == plan::ApplyStatus::applied && shrunk.moved && g_rep.gpu_experts == 6 &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == 6,
              "Blocking 2: 8 -> 6 applies cleanly (" + shrunk.reason + ")");

        // Step 2: defer move to 8 with 64 MiB return fence.
        Engine::NewPlannerReplaceRequest defer_to_8;
        defer_to_8.gpu_experts_per_layer = 8;
        defer_to_8.in_place = true;
        defer_to_8.move_requested = false;
        defer_to_8.another_request_open = true;
        defer_to_8.return_bytes = 64ull << 20;
        const auto deferred = e.plan_replace(s, defer_to_8);
        check(deferred.status == plan::ApplyStatus::return_later && deferred.return_reserved &&
                  e.new_planner_deferred_return().has_value() &&
                  e.new_planner_deferred_return_fence_bytes() == (64ull << 20),
              "Blocking 2: defer(8) stores owned DeferredReturn & 64 MiB fence (" + deferred.reason + ")");

        // Step 3: Session s2 requiring 64 MiB fits raw ~101 MiB ledger at 6, but exceeds ~37 MiB unfenced room
        // (101 MiB - 64 MiB fence), so reserve_session MUST refuse s2 while fence is held.
        g_rep.seq_device_bytes = 64ull << 20;
        plan::SessionPlan s2_plan;
        check(e.session_plan(s.plan().layout, &s2_plan, &err), "Blocking 2: price s2 64 MiB session_plan (" + err + ")");
        {
          Session s2_blocked(&e);
          std::string s2_err;
          const bool s2_ok = s2_blocked.init(s2_plan, &s2_err);
          check(!s2_ok && s2_err.find("return space fenced") != std::string::npos,
                "Blocking 2: reserve_session refuses s2 while P7 return fence is held (" + s2_err + ")");
        }

        // Step 4: retryable backend refusal during settle keeps fence held and backend at 6.
        g_rep.seq_device_bytes = 1ull << 20;
        g_rep.refuse_residency_retryable = true;
        const auto retry_settle = e.settle_replace_return(/*another_request_open=*/false);
        check(retry_settle.status == plan::ApplyStatus::return_later && !retry_settle.moved &&
                  g_rep.gpu_experts == 6 && e.new_planner_deferred_return().has_value() &&
                  e.new_planner_deferred_return_fence_bytes() == (64ull << 20),
              "Blocking 2: failed/refused settle(8) keeps backend at 6 and holds fence (" + retry_settle.reason + ")");

        // Step 5: quiescent settle(8) succeeds -> moves backend 6 -> 8 and releases fence.
        const auto settled = e.settle_replace_return(/*another_request_open=*/false);
        check(settled.status == plan::ApplyStatus::applied && settled.moved && g_rep.gpu_experts == 8 &&
                  g_rep.bound_experts == std::vector<int32_t>{8, 8} &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == 8 &&
                  !e.new_planner_deferred_return().has_value() &&
                  e.new_planner_deferred_return_fence_bytes() == 0,
              "Blocking 2: settle_replace_return moves backend 6 -> 8, verifies 8, and releases fence (" +
                  settled.reason + ")");

        // Step 6: after settle(8) releases the 64 MiB fence (~85 MiB ledger free at 8), 64 MiB s2 now admits!
        g_rep.seq_device_bytes = 64ull << 20;
        {
          Session s2_ok_sess(&e);
          std::string s2_err;
          check(s2_ok_sess.init(s2_plan, &s2_err) && s2_ok_sess.seq() != nullptr,
                "Blocking 2: reserve_session admits s2 after settle released P7 fence (" + s2_err + ")");
        }

        const auto events = read_trace_events(trace_path);
        bool saw_settle_distinct = false;
        for (const auto& ev : events) {
          if (ev.value("type", "") == "plan_settle") {
            const std::string from_s = ev.value("from", "");
            const std::string to_s = ev.value("to", "");
            if (from_s.find("/E6/") != std::string::npos && to_s.find("/E8/") != std::string::npos && from_s != to_s) {
              saw_settle_distinct = true;
            }
          }
        }
        check(saw_settle_distinct,
              "Backlog 6: --plan-trace emits plan_settle with distinct from=/E6/ and to=/E8/");
      }
    }
  }

  // Blocking 2 negative probe: backend stays at 6 silently -> settle(8) refuses/isolates and holds fence.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(tmp_dir / "trace_b2_stuck.jsonl"), &err);
    check(loaded, "Blocking 2 stuck: load succeeds (" + err + ")");
    if (loaded) {
      Session s(&e);
      check(s.init(&err), "Blocking 2 stuck: session init (" + err + ")");
      if (s.seq()) {
        Engine::NewPlannerReplaceRequest shrink_req;
        shrink_req.gpu_experts_per_layer = 6;
        shrink_req.in_place = true;
        shrink_req.move_requested = true;
        check(e.plan_replace(s, shrink_req).status == plan::ApplyStatus::applied, "Blocking 2 stuck: 8 -> 6");

        Engine::NewPlannerReplaceRequest defer_to_8;
        defer_to_8.gpu_experts_per_layer = 8;
        defer_to_8.in_place = true;
        defer_to_8.move_requested = false;
        defer_to_8.another_request_open = true;
        defer_to_8.return_bytes = 8ull << 20;
        check(e.plan_replace(s, defer_to_8).status == plan::ApplyStatus::return_later, "Blocking 2 stuck: defer(8)");

        g_rep.ignore_residency_moves = true;
        const auto bad_settle = e.settle_replace_return(/*another_request_open=*/false);
        check(bad_settle.status != plan::ApplyStatus::applied && !bad_settle.moved && g_rep.gpu_experts == 6 &&
                  e.new_planner_deferred_return().has_value() && e.new_planner_deferred_return_fence_bytes() > 0,
              "Blocking 2 stuck: settle(8) staying at 6 refuses/isolates without releasing fence (" +
                  bad_settle.reason + ")");
      }
    }
  }

  // (9) Round 2 Blocking 1 regression (return_probe_diff.txt change_kv = false):
  //   - Apply 8 -> 6, defer return to 8 (1 MiB fence);
  //   - Competing replacement to 7 MUST be rejected with 0 backend moves, keeping bound residency at 6,
  //     original deferred target 8, and original 1 MiB fence intact;
  //   - Second deferral targeting 7 MUST also be rejected without overwriting original target 8 or fence;
  //   - Quiescent settle_replace_return() restores and verifies 8 and clears fence to 0.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(tmp_dir / "trace_r2_b1.jsonl"), &err);
    check(loaded, "Round 2 Blocking 1: load succeeds (" + err + ")");
    if (loaded) {
      Session s(&e);
      check(s.init(&err), "Round 2 Blocking 1: session init (" + err + ")");
      if (s.seq()) {
        // Apply 8 -> 6.
        Engine::NewPlannerReplaceRequest shrink_req;
        shrink_req.gpu_experts_per_layer = 6;
        shrink_req.in_place = true;
        shrink_req.move_requested = true;
        const auto shrunk = e.plan_replace(s, shrink_req);
        check(shrunk.status == plan::ApplyStatus::applied && shrunk.moved && g_rep.gpu_experts == 6 &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == 6,
              "Round 2 Blocking 1: 8 -> 6 applies cleanly (" + shrunk.reason + ")");

        // Defer return to 8 with 1 MiB fence.
        Engine::NewPlannerReplaceRequest defer_8;
        defer_8.gpu_experts_per_layer = 8;
        defer_8.in_place = true;
        defer_8.move_requested = false;
        defer_8.another_request_open = true;
        defer_8.return_bytes = 1ull << 20;
        const auto def_res = e.plan_replace(s, defer_8);
        check(def_res.status == plan::ApplyStatus::return_later && def_res.return_reserved &&
                  e.new_planner_deferred_return().has_value() &&
                  e.new_planner_deferred_return()->candidate_id.find("/E8/") != std::string::npos &&
                  e.new_planner_deferred_return_fence_bytes() == (1ull << 20),
              "Round 2 Blocking 1: defer(8) records E8 target and 1 MiB fence (" + def_res.reason + ")");

        // Competing replacement requesting 7 must be refused with 0 backend moves, leaving 6 bound and E8 fence held.
        const int moves_before_compete = g_rep.move_calls;
        Engine::NewPlannerReplaceRequest compete_7;
        compete_7.gpu_experts_per_layer = 7;
        compete_7.in_place = true;
        compete_7.move_requested = true;
        const auto comp_res = e.plan_replace(s, compete_7);
        check(comp_res.status == plan::ApplyStatus::rejected && !comp_res.moved &&
                  g_rep.move_calls == moves_before_compete && g_rep.gpu_experts == 6 &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == 6 &&
                  e.new_planner_deferred_return().has_value() &&
                  e.new_planner_deferred_return()->candidate_id.find("/E8/") != std::string::npos &&
                  e.new_planner_deferred_return_fence_bytes() == (1ull << 20),
              "Round 2 Blocking 1: competing replace(7) refused with 0 moves, keeping 6 bound and E8/1MiB fence (" +
                  comp_res.reason + ")");

        // Second deferral targeting 7 must also be refused without overwriting E8 target or 1 MiB fence.
        Engine::NewPlannerReplaceRequest second_defer_7;
        second_defer_7.gpu_experts_per_layer = 7;
        second_defer_7.in_place = true;
        second_defer_7.move_requested = false;
        second_defer_7.another_request_open = true;
        second_defer_7.return_bytes = 2ull << 20;
        const auto second_res = e.plan_replace(s, second_defer_7);
        check(second_res.status == plan::ApplyStatus::rejected && !second_res.moved &&
                  g_rep.move_calls == moves_before_compete && g_rep.gpu_experts == 6 &&
                  e.new_planner_deferred_return().has_value() &&
                  e.new_planner_deferred_return()->candidate_id.find("/E8/") != std::string::npos &&
                  e.new_planner_deferred_return_fence_bytes() == (1ull << 20),
              "Round 2 Blocking 1: second defer(7) refused without overwriting E8 target or 1 MiB fence (" +
                  second_res.reason + ")");

        // Once quiescent, settle_replace_return restores and verifies 8 and clears fence to 0.
        const auto settled = e.settle_replace_return(/*another_request_open=*/false);
        check(settled.status == plan::ApplyStatus::applied && settled.moved && g_rep.gpu_experts == 8 &&
                  g_rep.bound_experts == std::vector<int32_t>{8, 8} &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == 8 &&
                  !e.new_planner_deferred_return().has_value() &&
                  e.new_planner_deferred_return_fence_bytes() == 0,
              "Round 2 Blocking 1: settle_replace_return restores 8 and clears fence to 0 (" + settled.reason + ")");
      }
    }
  }

  // (10) Round 2 Blocking 2 regression (return_probe_diff.txt change_kv = true):
  //   - Apply 8 -> 6, then request deferred return to 8 with in_place = false and KV device_positions = 64
  //     (half of live 128) + per-cache dev_pos array -> MUST be rejected at defer time (fence == 0, 0 moves,
  //     active KV remains 128, live sequence still holds 128, settle_replace_return does NOT publish 64).
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(tmp_dir / "trace_r2_b2.jsonl"), &err);
    check(loaded, "Round 2 Blocking 2: load succeeds (" + err + ")");
    if (loaded) {
      Session s(&e);
      check(s.init(&err), "Round 2 Blocking 2: session init (" + err + ")");
      if (s.seq()) {
        Engine::NewPlannerReplaceRequest shrink_req;
        shrink_req.gpu_experts_per_layer = 6;
        shrink_req.in_place = true;
        shrink_req.move_requested = true;
        check(e.plan_replace(s, shrink_req).status == plan::ApplyStatus::applied, "Round 2 Blocking 2: 8 -> 6");
        const int moves_before = g_rep.move_calls;
        const int live_kv = s.plan().layout.device_positions;
        check(live_kv == 128 && !e.loaded_layer_residency().empty() &&
                  e.loaded_layer_residency()[0].kv_device_positions == 128 &&
                  e.full_session().layout.device_positions == 128,
              "Round 2 Blocking 2: live sequence and active candidate hold 128 KV device positions");

        std::vector<int32_t> dev_pos_64 = {64, 64};
        Engine::NewPlannerReplaceRequest defer_kv_non_in_place;
        defer_kv_non_in_place.gpu_experts_per_layer = 8;
        defer_kv_non_in_place.in_place = false;
        defer_kv_non_in_place.move_requested = false;
        defer_kv_non_in_place.another_request_open = true;
        defer_kv_non_in_place.return_bytes = 1ull << 20;
        defer_kv_non_in_place.layout = s.plan().layout;
        defer_kv_non_in_place.layout.device_positions = 64;
        defer_kv_non_in_place.layout.device_positions_per_cache = dev_pos_64.data();
        defer_kv_non_in_place.layout.n_device_positions = int32_t(dev_pos_64.size());
        defer_kv_non_in_place.has_layout = true;
        const auto later = e.plan_replace(s, defer_kv_non_in_place);
        check(later.status == plan::ApplyStatus::rejected && !later.moved && g_rep.move_calls == moves_before &&
                  !e.new_planner_deferred_return().has_value() && e.new_planner_deferred_return_fence_bytes() == 0 &&
                  !e.loaded_layer_residency().empty() &&
                  e.loaded_layer_residency()[0].kv_device_positions == 128 &&
                  s.plan().layout.device_positions == 128,
              "Round 2 Blocking 2: non-in-place KV change (128 -> 64) refused at defer time with fence==0 (" +
                  later.reason + ")");

        // Also verify in_place=true deferred KV change (scalar or per-cache) is refused at defer time.
        Engine::NewPlannerReplaceRequest defer_kv_in_place = defer_kv_non_in_place;
        defer_kv_in_place.in_place = true;
        const auto later_ip = e.plan_replace(s, defer_kv_in_place);
        check(later_ip.status == plan::ApplyStatus::rejected && !later_ip.moved && g_rep.move_calls == moves_before &&
                  !e.new_planner_deferred_return().has_value() && e.new_planner_deferred_return_fence_bytes() == 0,
              "Round 2 Blocking 2: in_place KV change refused at defer time with fence==0 (" + later_ip.reason + ")");

        // Calling settle_replace_return must NOT publish 64.
        const auto settle_none = e.settle_replace_return(/*another_request_open=*/false);
        check(settle_none.status == plan::ApplyStatus::rejected &&
                  !e.loaded_layer_residency().empty() &&
                  e.loaded_layer_residency()[0].kv_device_positions == 128 &&
                  s.plan().layout.device_positions == 128,
              "Round 2 Blocking 2: settle_replace_return does not publish 64 (" + settle_none.reason + ")");
      }
    }
  }

  // (11) Round 3 Sole Blocker regression (alternate_session_probe_diff.txt):
  //   - Load engine at 128 KV device positions, shrink 8 -> 6;
  //   - Open valid alternate Session `active` with device_positions = 64 (scalar + per-cache array);
  //   - Request in-place deferred return to 8 with layout = 128 (e.full_session().layout) -> MUST be rejected at
  //     defer time with fence == 0, 0 backend moves, active.plan().layout.device_positions == 64, active.seq() intact,
  //     and settle_replace_return() must NOT publish 128;
  //   - Also verify immediate (move_requested = true) in-place replace on `active` (64 vs 128) is refused with 0 moves,
  //     and deferred replace with has_layout = false on `active` (64 vs engine 128) is also refused without publishing 128.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(tmp_dir / "trace_r3_alt_session.jsonl"), &err);
    check(loaded, "Round 3 Sole Blocker: load succeeds (" + err + ")");
    if (loaded) {
      Session s0(&e);
      check(s0.init(&err), "Round 3 Sole Blocker: baseline session init (" + err + ")");
      if (s0.seq()) {
        Engine::NewPlannerReplaceRequest shrink_req;
        shrink_req.gpu_experts_per_layer = 6;
        shrink_req.in_place = true;
        shrink_req.move_requested = true;
        check(e.plan_replace(s0, shrink_req).status == plan::ApplyStatus::applied && g_rep.gpu_experts == 6,
              "Round 3 Sole Blocker: shrink 8 -> 6 succeeds");

        std::vector<int32_t> alt_dev_pos = {64, 64};
        flyx_seq_layout alt_layout = e.full_session().layout;
        alt_layout.device_positions = 64;
        alt_layout.device_positions_per_cache = alt_dev_pos.data();
        alt_layout.n_device_positions = int32_t(alt_dev_pos.size());
        plan::SessionPlan alt_plan;
        check(e.session_plan(alt_layout, &alt_plan, &err),
              "Round 3 Sole Blocker: session_plan(64) succeeds (" + err + ")");
        Session active(&e);
        check(active.init(alt_plan, &err) && active.seq() != nullptr,
              "Round 3 Sole Blocker: alternate session(64) init succeeds (" + err + ")");
        if (active.seq()) {
          const flyx_seq* const active_seq_before = active.seq();
          const int moves_before = g_rep.move_calls;
          check(active.plan().layout.device_positions == 64 &&
                    e.full_session().layout.device_positions == 128,
                "Round 3 Sole Blocker: alternate session holds 64 while engine full_session holds 128");

          // (a) In-place deferred return to 8 with layout = 128 on alternate session holding 64 -> rejected, fence == 0.
          Engine::NewPlannerReplaceRequest defer;
          defer.gpu_experts_per_layer = 8;
          defer.in_place = true;
          defer.move_requested = false;
          defer.another_request_open = true;
          defer.return_bytes = 1ull << 20;
          defer.has_layout = true;
          defer.layout = e.full_session().layout;
          const auto deferred = e.plan_replace(active, defer);
          check(deferred.status == plan::ApplyStatus::rejected && !deferred.moved &&
                    g_rep.move_calls == moves_before && !e.new_planner_deferred_return().has_value() &&
                    e.new_planner_deferred_return_fence_bytes() == 0 &&
                    active.plan().layout.device_positions == 64 && active.seq() == active_seq_before &&
                    g_rep.gpu_experts == 6,
                "Round 3 Sole Blocker: deferred in-place return to 128 on live 64 session refused with fence==0 (" +
                    deferred.reason + ")");

          const auto settle_try = e.settle_replace_return(/*another_request_open=*/false);
          check(settle_try.status == plan::ApplyStatus::rejected && !settle_try.moved &&
                    g_rep.gpu_experts == 6 && active.plan().layout.device_positions == 64 &&
                    active.seq() == active_seq_before,
                "Round 3 Sole Blocker: settle_replace_return does not move or publish 128 over live 64 session (" +
                    settle_try.reason + ")");

          // (b) Immediate in-place replace (move_requested = true) to 8 with layout = 128 on live 64 session -> 0 moves.
          Engine::NewPlannerReplaceRequest immediate_128 = defer;
          immediate_128.move_requested = true;
          immediate_128.another_request_open = false;
          immediate_128.return_bytes = 0;
          const auto imm_res = e.plan_replace(active, immediate_128);
          check(imm_res.status == plan::ApplyStatus::rejected && !imm_res.moved &&
                    g_rep.move_calls == moves_before && g_rep.gpu_experts == 6 &&
                    active.plan().layout.device_positions == 64 && active.seq() == active_seq_before,
                "Round 3 Sole Blocker: immediate in-place replace(128) on live 64 session refused with 0 moves (" +
                    imm_res.reason + ")");

          // (c) Deferred in-place replace with has_layout = false on live 64 session -> never publishes 128 over 64.
          Engine::NewPlannerReplaceRequest defer_no_layout;
          defer_no_layout.gpu_experts_per_layer = 8;
          defer_no_layout.in_place = true;
          defer_no_layout.move_requested = false;
          defer_no_layout.another_request_open = true;
          defer_no_layout.return_bytes = 1ull << 20;
          defer_no_layout.has_layout = false;
          const auto no_layout_res = e.plan_replace(active, defer_no_layout);
          check(no_layout_res.status == plan::ApplyStatus::rejected && !no_layout_res.moved &&
                    g_rep.move_calls == moves_before && !e.new_planner_deferred_return().has_value() &&
                    e.new_planner_deferred_return_fence_bytes() == 0 &&
                    active.plan().layout.device_positions == 64 && active.seq() == active_seq_before,
                "Round 3 Sole Blocker: has_layout=false deferred replace on live 64 session refused with fence==0 (" +
                    no_layout_res.reason + ")");
        }
      }
    }
  }

  // (12) P7 PlanTable lookup via target.pick_key populates picked_plan and drives move via pick_offload_plan.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(tmp_dir / "trace_pick_key.jsonl"), &err);
    check(loaded, "P7 pick_key: load succeeds (" + err + ")");
    if (loaded) {
      check(e.new_planner_single_plan_prices() != nullptr && e.new_planner_single_plan_prices()->valid,
            "P7 pick_key: engine built single_plan_prices at load");
      Session s(&e);
      check(s.init(&err), "P7 pick_key: session init (" + err + ")");
      if (s.seq()) {
        Engine::NewPlannerReplaceRequest pick_req;
        pick_req.pick_key = plan::make_single_key(32);
        pick_req.in_place = true;
        pick_req.move_requested = true;
        const auto res = e.plan_replace(s, pick_req);
        check(res.status == plan::ApplyStatus::applied && res.picked_plan.has_value() &&
                  plan::plan_min_resident_experts(*res.picked_plan) ==
                      plan::plan_min_resident_experts(res.active.placement) &&
                  res.active.placement == e.new_planner_active_candidate().placement,
              "P7 pick_key: plan_replace looks up PlanTable and populates picked_plan (" + res.reason + ")");
      }
    }
  }

  // (13) item:373 scalar source broadcast: when Engine holds non-empty per-cache kv_dev_pos from load
  // and plan_replace observes a scalar Session layout (n_device_positions == 0 && ptr == nullptr),
  // prior_rq passed to api_->seq_size MUST keep (n_device_positions == 0, device_positions_per_cache == nullptr)
  // rather than falling back to loaded per-cache kv_dev_pos.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    std::vector<flyx_seq_layout> recorded_seq_layouts;
    bool record_seq_calls = false;
    static std::vector<flyx_seq_layout>* s_rec_ptr = nullptr;
    static bool* s_rec_flag = nullptr;
    s_rec_ptr = &recorded_seq_layouts;
    s_rec_flag = &record_seq_calls;
    auto orig_seq_size = g_rep.api.seq_size;
    static decltype(orig_seq_size) s_orig_seq_size = nullptr;
    s_orig_seq_size = orig_seq_size;
    g_rep.api.seq_size = [](flyx_bmodel* bm, const flyx_seq_layout* lay, flyx_seq_size* out) -> int {
      if (s_rec_flag && *s_rec_flag && s_rec_ptr && lay) s_rec_ptr->push_back(*lay);
      return s_orig_seq_size ? s_orig_seq_size(bm, lay, out) : g_rep.base->seq_size(bm, lay, out);
    };
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(tmp_dir / "trace_item373.jsonl"), &err);
    check(loaded, "item:373: load succeeds (" + err + ")");
    if (loaded) {
      flyx_seq_layout scalar_layout = e.full_session().layout;
      scalar_layout.device_positions = 64;
      scalar_layout.device_positions_per_cache = nullptr;
      scalar_layout.n_device_positions = 0;
      scalar_layout.copy_host_per_cache = nullptr;
      scalar_layout.n_copy_host = 0;
      plan::SessionPlan scalar_plan;
      check(e.session_plan(scalar_layout, &scalar_plan, &err),
            "item:373: session_plan(scalar 64) succeeds (" + err + ")");
      Session scalar_sess(&e);
      check(scalar_sess.init(scalar_plan, &err) && scalar_sess.seq() != nullptr,
            "item:373: scalar session init succeeds (" + err + ")");
      if (scalar_sess.seq()) {
        recorded_seq_layouts.clear();
        record_seq_calls = true;
        Engine::NewPlannerReplaceRequest req;
        req.gpu_experts_per_layer =
            std::max(1, plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) - 2);
        req.in_place = false;
        req.move_requested = true;
        req.has_layout = true;
        req.layout = scalar_layout;
        const auto res = e.plan_replace(scalar_sess, req);
        record_seq_calls = false;
        check(res.status == plan::ApplyStatus::applied && !recorded_seq_layouts.empty(),
              "item:373: plan_replace on scalar session applied and observed seq_size (" + res.reason + ")");
        bool saw_non_scalar_leak = false;
        for (const auto& seen : recorded_seq_layouts) {
          if (seen.n_device_positions != 0 || seen.device_positions_per_cache != nullptr ||
              seen.n_copy_host != 0 || seen.copy_host_per_cache != nullptr || seen.device_positions != 64) {
            saw_non_scalar_leak = true;
          }
        }
        check(!saw_non_scalar_leak,
              "item:373: scalar source_layout broadcast (0, nullptr) preserved across seq_size calls");
      }
    }
  }

  // (14) Blocking 3 regression: picked PlanTable plan MUST reject conflicting explicit overrides
  // (e.g., evidence only for E8 -> lookup picks E8 -> gpu_experts_per_layer=6 MUST refuse with
  // 0 backend moves and unchanged E8 placement).
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(tmp_dir / "trace_pick_override.jsonl"), &err);
    check(loaded, "Blocking 3 override: load succeeds with evidence only for E8 (" + err + ")");
    if (loaded) {
      Session s(&e);
      check(s.init(&err) && s.seq() != nullptr, "Blocking 3 override: session init (" + err + ")");
      if (s.seq()) {
        const int moves_before = g_rep.move_calls;
        Engine::NewPlannerReplaceRequest override_req;
        override_req.pick_key = plan::make_single_key(32);
        override_req.gpu_experts_per_layer = 6;
        override_req.in_place = true;
        override_req.move_requested = true;
        const auto res = e.plan_replace(s, override_req);
        check(res.status == plan::ApplyStatus::rejected && !res.moved && g_rep.move_calls == moves_before &&
                  g_rep.gpu_experts == 8 &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == 8 &&
                  res.reason.find("conflicts with picked PlanPrices") != std::string::npos,
              "Blocking 3 override: conflicting gpu_experts_per_layer=6 against E8 pick rejects with 0 moves (" +
                  res.reason + ")");

        Engine::NewPlannerReplaceRequest row_override;
        row_override.pick_key = plan::make_single_key(32);
        row_override.rows_per_pass = 32;
        row_override.in_place = true;
        row_override.move_requested = true;
        const auto res_rows = e.plan_replace(s, row_override);
        check(res_rows.status == plan::ApplyStatus::rejected && !res_rows.moved &&
                  g_rep.move_calls == moves_before,
              "Blocking 3 override: conflicting rows_per_pass against picked plan rejects with 0 moves (" +
                  res_rows.reason + ")");
      }
    }
  }

  // (15) Section 3 loan round-trip (shrink -> temporary wide plan via apply_candidate ->
  //      defer on another_request_open -> grow-back via settle_return).
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    Engine e;
    e.set_speed_table_for_test(build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {8, 8}), kernels);
    err.clear();
    const bool loaded = e.load(model_path, make_opts(tmp_dir / "trace_section3_loan.jsonl"), &err);
    check(loaded, "Section 3 loan: load succeeds (" + err + ")");
    if (loaded) {
      Session s(&e);
      check(s.init(&err) && s.seq() != nullptr, "Section 3 loan: session init (" + err + ")");
      if (s.seq()) {
        const int moves_before = g_rep.move_calls;
        // 15a: malformed empty borrow_target refuses before moving.
        Engine::NewPlannerReplaceRequest bad_loan;
        bad_loan.gpu_experts_per_layer = 4;
        bad_loan.rows_per_pass = 128;
        bad_loan.own_row_buffers = true;
        bad_loan.borrow_target = std::string("");
        bad_loan.in_place = true;
        bad_loan.move_requested = true;
        const auto bad_res = e.plan_replace(s, bad_loan);
        check(bad_res.status == plan::ApplyStatus::rejected && !bad_res.moved && g_rep.move_calls == moves_before &&
                  bad_res.reason.find("borrow_target") != std::string::npos,
              "Section 3 loan: empty borrow_target refuses with 0 moves (" + bad_res.reason + ")");

        // 15b: valid outward loan (E8 -> E4, R128 > shared_w, own_row_buffers=true) applies via L4
        // apply_candidate, returns non-null temporary wide plan, and arms deferred_return to R0.
        Engine::NewPlannerReplaceRequest loan_req;
        loan_req.gpu_experts_per_layer = 4;
        loan_req.rows_per_pass = 128;
        loan_req.own_row_buffers = true;
        loan_req.borrow_target = std::string("borrow");
        loan_req.return_bytes = 1ull << 20;
        loan_req.in_place = true;
        loan_req.move_requested = true;
        loan_req.why = "section3 loan test";
        const auto loan_res = e.plan_replace(s, loan_req);
        check(loan_res.status == plan::ApplyStatus::applied && loan_res.applied_via_l4 && loan_res.moved &&
                  loan_res.loan_plan != nullptr && loan_res.return_reserved && g_rep.gpu_experts == 4 &&
                  g_rep.bound_experts == std::vector<int32_t>{4, 4} &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == 4 &&
                  e.new_planner_active_candidate().candidate_id.find("/Bborrow/R128") != std::string::npos &&
                  e.new_planner_deferred_return().has_value() && e.new_planner_deferred_return_fence_bytes() >= (1ull << 20),
              "Section 3 loan: outward loan shrinks 8 -> 4 via apply_candidate, lowers temp wide plan, arms fence (" +
                  loan_res.reason + ")");

        // 15c: settle while another request is open returns return_later with fence still armed.
        const auto busy_settle = e.settle_replace_return(/*another_request_open=*/true);
        check(busy_settle.status == plan::ApplyStatus::return_later && busy_settle.applied_via_l4 &&
                  busy_settle.return_reserved && g_rep.gpu_experts == 4 &&
                  e.new_planner_deferred_return().has_value() && e.new_planner_deferred_return_fence_bytes() > 0,
              "Section 3 loan: settle while another request is open defers (return_later) (" + busy_settle.reason + ")");

        // 15d: settle at quiescence grows back 4 -> 8 via settle_return and clears deferred_return + fence.
        g_rep.size_query_device_tick = 4096;
        const auto done_settle = e.settle_replace_return(/*another_request_open=*/false);
        check(done_settle.status == plan::ApplyStatus::applied && done_settle.applied_via_l4 && done_settle.moved &&
                  !done_settle.return_reserved && g_rep.gpu_experts == 8 &&
                  g_rep.bound_experts == std::vector<int32_t>{8, 8} &&
                  plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == 8 &&
                  e.new_planner_active_candidate().candidate_id.find("/Bborrow") == std::string::npos &&
                  !e.new_planner_deferred_return().has_value() && e.new_planner_deferred_return_fence_bytes() == 0,
              "Section 3 loan: quiescent settle_return restores R0 (E8) and clears fence to 0 (" + done_settle.reason +
                  ")");

        g_rep.api.set_expert_residency_layers = [](flyx_bmodel*, const int32_t* counts, uint32_t count,
                                                  flyx_residency_cost* cost) {
          if (count != 2) return -1;
          g_rep.bound_experts.assign(counts, counts + count);
          g_rep.gpu_experts = std::max(counts[0], counts[1]);
          ++g_rep.epoch;
          if (cost) *cost = {};
          return 0;
        };
        auto uneven = loan_req;
        uneven.gpu_experts_per_layer = 6;
        uneven.layer_residency = e.loaded_layer_residency();
        uneven.layer_residency.at(0).resident_experts = 4;
        uneven.layer_residency.at(1).resident_experts = 6;
        for (int request = 1; request <= 2; ++request) {
          if (request == 2) {
            // Reproduce a boundary promotion that redistributed the same total across layers.
            g_rep.bound_experts = {7, 9};
            const auto drift = e.plan_replace(s, uneven);
            check(drift.status == plan::ApplyStatus::rejected && !drift.moved &&
                      drift.reason.find("split") != std::string::npos &&
                      drift.reason.find("stale quote epoch") == std::string::npos,
                  "A second request reports the exact placement mismatch (" + drift.reason + ")");
            g_rep.bound_experts = {8, 8};
          }
          const auto uneven_res = e.plan_replace(s, uneven);
          check(uneven_res.status == plan::ApplyStatus::applied &&
                    g_rep.bound_experts == std::vector<int32_t>{4, 6} &&
                    plan::plan_min_resident_experts(uneven_res.active.placement) == 4 &&
                    plan::plan_max_resident_experts(uneven_res.active.placement) == 6,
                "Each sequential wide loan publishes the verified uneven split (" + uneven_res.reason + ")");
          if (uneven_res.status != plan::ApplyStatus::applied) break;
          const auto settled = e.settle_replace_return(false);
          check(settled.status == plan::ApplyStatus::applied && g_rep.bound_experts == std::vector<int32_t>{8, 8},
                "Each wide loan restores the initial expert placement before the next request");
        }
      }
    }
  }

  // (16) MoE auto gpu_layers + VMM-aligned auto gpu_experts regression (qwen4 / inkling2):
  //   - Positive PCIe launch overhead (alpha > 0) makes small expert blocks have a higher ms/byte
  //     ratio than large dense layers; dense layers must STILL stay on GPU (gpu_layers == n_layers,
  //     never 0) whenever all dense layers fit in live VRAM.
  //   - When exact_load rejects non-VMM-aligned expert counts (here only multiples of 4 are valid)
  //     and 8 experts exceed live VRAM, load must pick the largest VMM-valid fitting uniform count (4)
  //     instead of OOMing or picking gpu_layers=0.
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    reset_replace_delegate(cpu_api);
    constexpr uint64_t mib = 1ull << 20;
    // Live VRAM = 85 MiB: 2 dense layers (2*16 = 32 MiB) + 4 experts/layer (2*4*4 = 32 MiB) +
    // ws (16 MiB) + sess (1 MiB) + return fence (1 MiB) = 82 MiB <= 85 MiB; 8 experts = 114 MiB > 85 MiB.
    g_rep.mem_total = 256 * mib;
    g_rep.mem_free = 85 * mib;
    g_rep.base_dense_bytes = 32 * mib;
    g_rep.weights_per_expert = 4 * mib;
    g_rep.api.estimate_load_layout = [](const flyx_model_desc*, const flyx_open_layout_options* layout, uint64_t,
                                        uint64_t, flyx_load_estimate* out, flyx_dense_stream_estimate* dense) {
      if (layout->n_layer_gpu_experts != 2) return -1;
      const int c0 = layout->layer_gpu_experts[0];
      const int c1 = layout->layer_gpu_experts[1];
      // Simulate CUDA VMM granularity alignment: only 0, 4, 8 are VMM-aligned per layer.
      if ((c0 % 4) != 0 || (c1 % 4) != 0) return -1;
      *out = {};
      *dense = {};
      const int gl = flyx_decode_cap(layout->open.gpu_layers_plus_one);
      out->weights_bytes = uint64_t(gl) * (16 * mib) + uint64_t(c0 + c1) * (4 * mib);
      dense->pinned_weight_bytes = uint64_t(2 - gl) * (16 * mib);
      out->offload_pinned_bytes = dense->pinned_weight_bytes + uint64_t((8 - c0) + (8 - c1)) * (4 * mib);
      out->session_bytes = 1 * mib;
      out->prefill_fixed_bytes = 16 * mib;
      return 0;
    };
    g_rep.api.estimate_load_layout_with_pinned_room = [](const flyx_model_desc* desc,
                                                         const flyx_open_layout_options* layout, uint64_t f, uint64_t t,
                                                         uint64_t, flyx_load_estimate* out,
                                                         flyx_dense_stream_estimate* dense) {
      return g_rep.api.estimate_load_layout(desc, layout, f, t, out, dense);
    };
    auto speed = build_moe_speed_table(model_path, 2, 64, 128, kernels, 2, {4, 4});
    // Replace H2D pinned series with positive alpha (0.05 ms fixed launch overhead + 1 GB/s):
    // small blocks have strictly larger ms/byte than large dense blocks!
    speed.measurement_series.erase(
        std::remove_if(speed.measurement_series.begin(), speed.measurement_series.end(),
                       [](const plan::MeasurementSeries& ms) {
                         return ms.varies == plan::MeasurementSeries::Varies::bytes &&
                                ms.device == interfaces::WorkStage::Device::pcie_h2d &&
                                ms.host_memory_class == plan::HostMemoryClass::pinned;
                       }),
        speed.measurement_series.end());
    plan::MeasurementSeries h2d_alpha;
    h2d_alpha.varies = plan::MeasurementSeries::Varies::bytes;
    h2d_alpha.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d_alpha.host_memory_class = plan::HostMemoryClass::pinned;
    h2d_alpha.points = {
        plan::MeasurementSeries::Point{0, 0, 0, 4096.0, 0.05, 0.05, 4, 4096.0},
        plan::MeasurementSeries::Point{0, 0, 0, double(64 * mib), 0.05 + 64.0, 0.05 + 64.0, 4, double(64 * mib)},
    };
    std::string diag;
    check(plan::insert_measurement_series(speed, h2d_alpha, &diag), "MoE auto R0: insert alpha H2D series (" + diag + ")");
    speed.copy_start_ms = {0.01, plan::TimeCountedBy::measurement, 4, "copy_start", false};
    speed.sync_ms = {0.01, plan::TimeCountedBy::measurement, 4, "sync", false};
    EngineOptions auto_opts = make_opts(tmp_dir / "trace_moe_auto_r0.jsonl");
    auto_opts.gpu_layers = -1;
    auto_opts.gpu_experts = -1;
    Engine e;
    e.set_speed_table_for_test(speed, kernels);
    err.clear();
    const bool loaded = e.load(model_path, auto_opts, &err);
    check(loaded && g_rep.gpu_layers == 2 && g_rep.gpu_experts == 4 &&
              g_rep.bound_experts == std::vector<int32_t>{4, 4} &&
              plan::plan_min_resident_experts(e.new_planner_active_candidate().placement) == 4,
          "MoE auto R0: keeps all dense layers (gpu_layers=2, never 0) and picks largest VMM-valid fitting experts (4) (" +
              err + ")");
  }

  return flyx::test::finish("new_planner_replace_test");
}
