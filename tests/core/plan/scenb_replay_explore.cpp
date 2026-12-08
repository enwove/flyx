// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// EXPLORATION ONLY (not registered with ctest): replays the Qwen3.8 300K decode price.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/plan/baked_state.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/speed_table.h"
#include "core/plan/stage_schedule.h"
#include "models/layer_work.h"
#include "nlohmann/json.hpp"

using namespace flyx;
using nlohmann::json;

static interfaces::LayerDims dims_from_json(const json& j) {
  interfaces::LayerDims d;
  d.hidden = j.value("hidden", 0);
  d.inter = j.value("inter", 0);
  d.n_heads = j.value("n_heads", 0);
  d.n_kv = j.value("n_kv", 0);
  d.head_dim = j.value("head_dim", 0);
  d.sliding_window = j.value("sliding_window", 0);
  d.attn_gate = j.value("attn_gate", int(FLYX_GATE_NONE));
  d.recurrent = j.value("recurrent", false);
  d.gdn_nk = j.value("gdn_nk", 0);
  d.gdn_nv = j.value("gdn_nv", 0);
  d.gdn_dk = j.value("gdn_dk", 0);
  d.gdn_dv = j.value("gdn_dv", 0);
  d.gdn_conv = j.value("gdn_conv", 0);
  d.attn_qkv_bytes = j.value("attn_qkv_bytes", -1.0);
  d.attn_o_bytes = j.value("attn_o_bytes", -1.0);
  d.dense_ffn_bytes = j.value("dense_ffn_bytes", -1.0);
  d.gdn_proj_bytes = j.value("gdn_proj_bytes", -1.0);
  d.gdn_conv_bytes = j.value("gdn_conv_bytes", -1.0);
  d.gdn_out_bytes = j.value("gdn_out_bytes", -1.0);
  d.weight_storage_block = j.value("weight_storage_block", -1);
  return d;
}

static int real_main(int argc, char** argv);
int main(int argc, char** argv) {
  try { return real_main(argc, argv); } catch (const std::exception& e) { std::fflush(stdout); std::fprintf(stderr, "EXC: %s\n", e.what()); return 3; }
}
static int real_main(int argc, char** argv) {
  const char* path = std::getenv("SCENB_SPEED_JSON");
  if (!path) { std::puts("set SCENB_SPEED_JSON"); return 2; }
  const char* mode = std::getenv("SCENB_MODE");  // r0 | copy_in | dense_out
  const std::string m = mode ? mode : "r0";
  // Series come from the R3 home trace's `prices_built` (kind single) record;
  // dims are synthetic (kernel series index) because the trace has no dims.
  std::ifstream f(path);
  json j;
  {
    std::string line;
    int ln = 0;
    while (std::getline(f, line)) {
      if (ln++ == 5) { j = json::parse(line); break; }
    }
  }
  const char* kind_env = std::getenv("SCENB_KIND_LINE");
  (void)kind_env;
  plan::SpeedTable speed;
  speed.copy_start_ms.value = 0.0394;
  speed.copy_start_ms.counted_by = plan::TimeCountedBy::measurement;
  speed.copy_start_ms.sample_count = 3;
  speed.sync_ms.value = 0.0046;
  speed.sync_ms.counted_by = plan::TimeCountedBy::measurement;
  speed.sync_ms.sample_count = 3;
  speed.graph_capture_ms.value = 2.5;
  speed.graph_capture_ms.counted_by = plan::TimeCountedBy::measurement;
  speed.graph_capture_ms.sample_count = 3;
  // base dims (Qwen3.8-27B): attn 24 heads x 256, kv 4, hidden 5120, gate 2, ffn inter 17408; GDN dims from the local table.
  interfaces::LayerDims attn_base, gdn_base;
  attn_base.hidden = 5120; attn_base.inter = 17408; attn_base.n_heads = 24; attn_base.n_kv = 4; attn_base.head_dim = 256;
  attn_base.attn_gate = 2;
  gdn_base = attn_base;
  gdn_base.recurrent = true; gdn_base.n_heads = 1; gdn_base.n_kv = 1; gdn_base.attn_gate = 0;
  {
    // GDN dims from the local table (nk, nv, dk, dv, conv)
    std::ifstream lf(std::getenv("SCENB_LOCAL_JSON"));
    json lj = json::parse(lf);
    for (const auto& s : lj["measurement_series"]) {
      if (s.value("kernel", std::string{}) == "cuda_gdn_recur") { auto d = dims_from_json(s["dims"]); gdn_base = d; break; }
    }
    for (const auto& s : lj["measurement_series"]) {
      if (s.value("kernel", std::string{}) == "cuda_attn_gpu_decode") { auto d = dims_from_json(s["dims"]); attn_base = d; break; }
    }
  }
  std::map<std::string, std::vector<json>> by_kernel;
  for (const auto& s : j["series"]) {
    const std::string scope = s["scope"].get<std::string>();
    by_kernel[scope.substr(0, scope.find('/'))].push_back(s);
  }
  auto parse_dev = [](const std::string& scope) {
    return scope.find("pcie_h2d") != std::string::npos ? interfaces::WorkStage::Device::pcie_h2d
                                                       : interfaces::WorkStage::Device::pcie_d2h;
  };
  std::string diag;
  {
    int n_h2d = 0, n_d2h = 0;
    for (const auto& s : by_kernel["<transfer>"]) {
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::bytes;
      ms.batch = plan::BatchKind::single;
      ms.device = parse_dev(s["scope"].get<std::string>());
      int& cnt = ms.device == interfaces::WorkStage::Device::pcie_h2d ? n_h2d : n_d2h;
      // first of each direction is pageable (slow), second pinned
      ms.host_memory_class = cnt == 0 ? plan::HostMemoryClass::pageable : plan::HostMemoryClass::pinned;
      ++cnt;
      for (const auto& jp : s["points"]) {
        plan::MeasurementSeries::Point p;
        p.work = jp["work"].get<double>();
        p.bytes = p.work;
        p.min_ms = jp["min_ms"].get<double>();
        p.max_ms = jp["max_ms"].get<double>();
        p.sample_count = jp.value("samples", 3);
        ms.points.push_back(p);
      }
      if (const char* cm = std::getenv("SCENB_CHUNK_MS"); cm && ms.device == interfaces::WorkStage::Device::pcie_h2d &&
                                                          ms.host_memory_class == plan::HostMemoryClass::pinned) {
        plan::MeasurementSeries::Point p;
        p.work = 9824334.0; p.bytes = p.work; p.min_ms = std::atof(cm); p.max_ms = std::atof(cm); p.sample_count = 3;
        ms.points.insert(std::find_if(ms.points.begin(), ms.points.end(), [&](const auto& q) { return q.work > p.work; }), p);
      }
      plan::insert_measurement_series(speed, ms, &diag);
    }
  }
  // compute series: synthetic dims = base + weight_storage_block = series index
  std::map<std::string, std::vector<interfaces::LayerDims>> kdims;
  auto add_rows_series = [&](const std::string& kernel, const interfaces::LayerDims& base, double w1) {
    auto& v = by_kernel[kernel];
    if (!v.empty()) {
      // drop wide-pass series (first point work far above the 1-row work of the per-layer series)
      double mn = 1e300;
      for (const auto& s : v) mn = std::min(mn, s["points"][0]["work"].get<double>());
      v.erase(std::remove_if(v.begin(), v.end(), [&](const json& s) { return s["points"][0]["work"].get<double>() > 4.0 * mn; }), v.end());
      w1 = mn;
    }
    for (size_t i = 0; i < v.size(); ++i) {
      interfaces::LayerDims d = base;
      d.weight_storage_block = int(i) + 1000;
      kdims[kernel].push_back(d);
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::rows;
      ms.batch = plan::BatchKind::single;
      ms.device = interfaces::WorkStage::Device::gpu;
      ms.kernel = kernel;
      ms.cpu_threads = 8;
      ms.dims = d;
      ms.context_independent = true;
      for (const auto& jp : v[i]["points"]) {
        plan::MeasurementSeries::Point p;
        p.work = jp["work"].get<double>();
        p.rows = std::max(1, int(std::llround(p.work / w1)));
        p.work *= 0.99999;  // trace work is rounded to 6 digits; stage work may sit just below the first point
        p.min_ms = jp["min_ms"].get<double>();
        p.max_ms = jp["max_ms"].get<double>();
        p.sample_count = jp.value("samples", 3);
        ms.points.push_back(p);
      }
      plan::insert_measurement_series(speed, ms, &diag);
    }
  };
  // work per row at rows=1 (decode): derive from the first point of each series' first entry
  auto first_work = [&](const std::string& kernel) {
    auto& v = by_kernel[kernel];
    return v.empty() ? 1.0 : v[0]["points"][0]["work"].get<double>();
  };
  add_rows_series("cuda_ffn", attn_base, first_work("cuda_ffn"));
  add_rows_series("cuda_attn_qkv", attn_base, first_work("cuda_attn_qkv"));
  add_rows_series("cuda_attn_o", attn_base, first_work("cuda_attn_o"));
  add_rows_series("cuda_gdn_o", gdn_base, first_work("cuda_gdn_o"));
  add_rows_series("cuda_gdn_conv", gdn_base, first_work("cuda_gdn_conv"));
  add_rows_series("cuda_gdn_recur", gdn_base, first_work("cuda_gdn_recur"));
  add_rows_series("cuda_gdn_round", gdn_base, first_work("cuda_gdn_round"));
  {
    // gdn_qkv has rows 256.. only: rows = work / (per-row work)
    {
      auto& q = by_kernel["cuda_gdn_qkv"];
      // keep only per-layer series that start at the 1-row work; the wide-pass series is not decode
      q.erase(std::remove_if(q.begin(), q.end(), [](const json& s) { return s["points"][0]["work"].get<double>() > 1e9; }), q.end());
      std::printf("gdn_qkv decode series: %zu\n", q.size());
    }
    add_rows_series("cuda_gdn_qkv", gdn_base, 168755000.0);
    // rows <= L2 max resolve to the _l2 bucket: one shared series replayed under each GDN layer's dims
    auto& l2 = by_kernel["cuda_gdn_qkv_l2"];
    if (!l2.empty()) {
      auto& nonl2 = by_kernel["cuda_gdn_qkv"];
      const size_t n = nonl2.size();
      const json l2_first = l2[0];
      by_kernel["cuda_gdn_qkv_l2"].assign(n, l2_first);
      add_rows_series("cuda_gdn_qkv_l2", gdn_base, 168755000.0);
      // keep dims lookup identical to the main kernel
      kdims["cuda_gdn_qkv"] = kdims["cuda_gdn_qkv"];
    }
  }
  {
    auto& v = by_kernel["cuda_attn_gpu_decode"];
    for (size_t i = 0; i < v.size(); ++i) {
      const int layer_j = int(i / 16), rows = int(i % 16) + 1;
      interfaces::LayerDims d = attn_base;
      d.weight_storage_block = layer_j + 2000;
      if (rows == 1) kdims["cuda_attn_gpu_decode"].push_back(d);
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::context_length;
      ms.batch = plan::BatchKind::single;
      ms.device = interfaces::WorkStage::Device::gpu;
      ms.kernel = "cuda_attn_gpu_decode";
      ms.cpu_threads = 8;
      ms.dims = d;
      ms.fixed_rows = rows;
      for (const auto& jp : v[i]["points"]) {
        plan::MeasurementSeries::Point p;
        p.work = jp["work"].get<double>();
        p.rows = rows;
        const double pos = (p.work / 24576.0 - rows * (rows + 1) / 2.0) / rows;
        p.context_pos = std::max(0, int(std::llround(pos)));
        p.context_length = p.context_pos;
        p.min_ms = jp["min_ms"].get<double>();
        p.max_ms = jp["max_ms"].get<double>();
        p.sample_count = jp.value("samples", 3);
        ms.points.push_back(p);
      }
      plan::insert_measurement_series(speed, ms, &diag);
    }
  }
  for (const auto& cp : json::array()) (void)cp;
  {
    plan::ConcurrentRamProfile c;
    c.memory_class = plan::HostMemoryClass::pinned;
    c.cpu_threads = 8;
    c.probe_bytes = 67108864.0;
    c.cpu_solo_bytes_per_ms = 242445317.0;
    c.dma_h2d_solo_bytes_per_ms = 56761089.0;
    c.dma_d2h_solo_bytes_per_ms = 56821067.0;
    c.concurrent_cpu_bytes_per_ms = 185434827.0;
    c.concurrent_dma_h2d_bytes_per_ms = 57728255.0;
    c.concurrent_dma_d2h_bytes_per_ms = 57200775.0;
    c.concurrent_h2d_with_d2h_bytes_per_ms = 56696640.0;
    c.concurrent_d2h_with_h2d_bytes_per_ms = 57213256.0;
    c.sample_count = 3;
    c.scope = "concurrent_ram_pinned_t8";
    speed.concurrent_ram_profiles.push_back(c);
    c.memory_class = plan::HostMemoryClass::pageable;
    c.dma_h2d_solo_bytes_per_ms = 19383076.0;
    c.dma_d2h_solo_bytes_per_ms = 17313948.0;
    c.concurrent_dma_h2d_bytes_per_ms = 15967352.0;
    c.concurrent_dma_d2h_bytes_per_ms = 14270514.0;
    c.concurrent_h2d_with_d2h_bytes_per_ms = 10812012.0;
    c.concurrent_d2h_with_h2d_bytes_per_ms = 11199683.0;
    c.scope = "concurrent_ram_pageable_t8";
    speed.concurrent_ram_profiles.push_back(c);
  }
  std::printf("series: ffn %zu attn_qkv %zu gdn_o %zu\n", kdims["cuda_ffn"].size(), kdims["cuda_attn_qkv"].size(), kdims["cuda_gdn_o"].size());

  const int kLayers = 64;
  const std::vector<std::pair<std::string, std::string>> kernels = {
      {"attn_qkv", "cuda_attn_qkv"}, {"attn_gpu", "cuda_attn_gpu"}, {"attn_gpu_decode", "cuda_attn_gpu_decode"},
      {"attn_gpu_prefill", "cuda_attn_gpu_prefill"}, {"attn_o", "cuda_attn_o"}, {"gdn_qkv", "cuda_gdn_qkv"},
      {"gdn_round", "cuda_gdn_round"}, {"gdn_conv", "cuda_gdn_conv"}, {"gdn_recur", "cuda_gdn_recur"},
      {"gdn_o", "cuda_gdn_o"}, {"ffn", "cuda_ffn"}, {"attn_merge", "cuda_attn_merge"}, {"attn_cpu", "cpu_attn"}};

  plan::BakedState baked;
  baked.cpu_threads = 8;
  baked.kv_full_precision_rows = 45056;
  const std::vector<int> d_pos_r0 = {110560, 110560, 110560, 110560, 110560, 110560, 110560, 110560,
                                     75776,  75776,  75776,  75776,  75776,  75776,  75776,  75776};
  int attn_i = 0;
  int n_copy_on_dev = 0;
  if (m == "copy_in") n_copy_on_dev = 1;
  for (int l = 0; l <= kLayers + 1; ++l) {
    plan::LayerResidency res;
    plan::LayerStatic st;
    const bool xf = l >= 1 && l <= kLayers;
    res.dense_on_device = true;
    if (m == "dense_out" && l == kLayers) res.dense_on_device = false;
    if (xf && l % 4 == 0) {
      res.kv_device_positions = d_pos_r0[size_t(attn_i)];
      res.copy_on_device = attn_i < n_copy_on_dev;
      st.kv_bytes_per_pos = 2048;
      st.has_host_kv_copy = true;
      st.host_kv_copy_bytes_per_pos = 544;
      st.refine_selection = {16, 32, 0, 256, 4};
      st.copy_chunks = 16;
      st.copy_ring_slots = 2;
      st.write_kv_to_host = true;
      ++attn_i;
    }
    if (xf && !res.dense_on_device) {
      st.stream_weight_bytes = 222619590.0;
    }
    st.kind = xf ? interfaces::LayerKind::transformer : (l == 0 ? interfaces::LayerKind::embed : interfaces::LayerKind::head);
    baked.residency.push_back(res);
    baked.layer_static.push_back(st);
  }
  const int n_all = int(baked.residency.size());
  // drop embed/head: pricing only transformer layers
  baked.residency.erase(baked.residency.begin());
  baked.layer_static.erase(baked.layer_static.begin());
  baked.residency.pop_back();
  baked.layer_static.pop_back();
  (void)n_all;
  attn_i = 0;
  auto fn = [&](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    const int l = layer + 1;  // 1-based transformer ordinal
    const bool is_attn = (l % 4 == 0);
    const int attn_j = l / 4 - 1;
    const int gdn_g = (l - 1) - (l / 4);  // 0-based GDN ordinal
    interfaces::LayerDims dims = is_attn ? attn_base : gdn_base;
    interfaces::LayerWorkInput input = in;
    static const std::vector<std::pair<std::string, std::string>> ks = kernels;
    input.stage_kernels_ref = &ks;
    input.shape.gdn_round_max_rows = 16;
    auto w = models::build_layer_work(input, dims);
    auto pick = [&](const std::string& k, int idx) -> const interfaces::LayerDims* {
      auto it = kdims.find(k);
      if (it == kdims.end() || it->second.empty()) return nullptr;
      return &it->second[size_t(idx) % it->second.size()];
    };
    for (auto& st : w.stages) {
      const interfaces::LayerDims* d = nullptr;
      if (st.kernel == "cuda_ffn") d = pick(st.kernel, l - 1);
      else if (st.kernel == "cuda_attn_qkv" || st.kernel == "cuda_attn_o") d = pick(st.kernel, attn_j);
      else if (st.kernel == "cuda_attn_gpu_decode") d = pick(st.kernel, attn_j);
      else if (st.kernel.rfind("cuda_gdn", 0) == 0) d = pick(st.kernel, gdn_g);
      if (d) st.dims = *d;
      if (std::getenv("SCENB_DBG") && (l == 1 || l == 4)) {
        std::printf("dbg l=%d stage=%s kernel=%s bytes=%.0f flops=%.0f axis=%d rows=%d\n", l, st.stage_id.c_str(), st.kernel.c_str(),
                    st.bytes, st.flops, int(st.work_axis), st.measurement_rows);
      }
    }
    return w;
  };
  plan::PassPricer pricer(baked, speed, plan::BatchKind::single, fn, std::optional<int>(2));
  pricer.set_stage_kernels(kernels);
  plan::OffloadPlan p = plan::make_uniform_plan(kLayers, true, 0, 512);
  if (m == "dense_out") p.layers[size_t(kLayers - 1)].dense_on_device = false;
  plan::PassShape ps;
  ps.context_pos = 288951;
  ps.rows = 1;
  ps.phase = plan::WorkPhase::decode;
  ps.emit_head = false;
  const auto t = pricer.pass_time(p, ps);
  std::printf("mode=%s pass_time ok=%d ms=%.4f missing=%s\n", m.c_str(), t.ok, t.ms, t.missing.c_str());
  {
    std::vector<plan::StageTimeBound> sb;
    const auto t2 = pricer.pass_time(p, ps, &sb, nullptr);
    std::printf("pass_time(bounds) ok=%d ms=%.4f n_bounds=%zu missing=%s\n", t2.ok, t2.ms, sb.size(), t2.missing.c_str());
    double tr = 0;
    for (const auto& b : sb) if (b.stage_id.find("copy_stage") != std::string::npos) tr += b.bound_ms;
    std::printf("  copy_stage bound sum=%.4f\n", tr);
  }
  std::vector<std::vector<interfaces::LayerWork>> work;
  if (!pricer.build_passes_work(p, {&ps, 1}, nullptr, work)) { std::puts("build work failed"); return 1; }
  std::vector<plan::ChunkView> chunks;
  chunks.push_back({ps.context_pos, ps.context_pos + ps.rows, ps.rows, &work[0], 0});
  plan::ScheduleScratch scratch;
  scratch.reserve(4096, 4096, 4);
  const auto priced = plan::price_chunks(chunks, p, 2, pricer.filtered_speed(), pricer.series_index(), nullptr,
                                         plan::WorkPhase::decode, "u", "u", 8, nullptr, &pricer.time_source(),
                                         &scratch, false, nullptr, std::getenv("SCENB_TRACE0") == nullptr, baked.require_joint_h2d_d2h);
  std::printf("price_chunks ok=%d ms=%.4f h2d_finish=%.4f gpu_finish=%.4f ram_mode=%d slotwait=%.3f reason=%s\n",
              priced.ok, priced.ms, priced.h2d_finish_ms, priced.gpu_finish_ms, int(priced.ram_contention_mode),
              priced.copy_slot_wait_ms, priced.reason.c_str());
  std::map<std::string, std::pair<double, int>> by_stage;
  std::map<std::string, std::pair<double, int>> by_dev;
  for (const auto& ev : priced.events) {
    std::string id = ev.stage_id;
    // collapse per-chunk suffixes
    while (!id.empty() && (std::isdigit((unsigned char)id.back()))) id.pop_back();
    if (!id.empty() && id.back() == '_') id.pop_back();
    const std::string key = std::to_string(int(ev.device)) + ":" + id;
    by_stage[key].first += ev.end_ms - ev.start_ms;
    by_stage[key].second++;
    by_dev[std::to_string(int(ev.device))].first += ev.end_ms - ev.start_ms;
    by_dev[std::to_string(int(ev.device))].second++;
  }
  for (const auto& [k, v] : by_stage) std::printf("  stage %-28s total %9.4f ms  n=%d  mean %.5f\n", k.c_str(), v.first, v.second, v.first / v.second);
  for (const auto& [k, v] : by_dev) std::printf("  device %s busy %9.4f ms n=%d\n", k.c_str(), v.first, v.second);
  (void)argc; (void)argv;
  return 0;
}
