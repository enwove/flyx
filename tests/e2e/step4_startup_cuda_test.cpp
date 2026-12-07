// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// GPU integration test for ABI 90 Section 11b startup measurement probes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/startup_measurement.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

int find_first_block_of_kind(const interfaces::Model& model, flyx_block_kind kind) {
  const auto& d = model.desc();
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind == kind) return i;
  }
  return -1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <qwen3.gguf> <moe.gguf>\n", argv[0]);
    return 2;
  }
  const std::string qwen3_path = argv[1];
  const std::string moe_path = argv[2];

  // 1. Test ABI 90 event overhead, PCIe ladder, device-event block stages, and graph capture on tiny Qwen3 GGUF.
  {
    EngineOptions eo;
    eo.backend = "cuda";
    eo.max_ctx = 256;
    std::string err;
    Engine engine;
    check(engine.load(qwen3_path, eo, &err), "load tiny qwen3 cuda ok: " + err);
    const auto* api = engine.api();
    flyx_bmodel* bm = engine.bmodel();
    check(flyx_backend_has_startup_probe(api), "cuda backend exposes ABI 90 startup probe");

    flyx_startup_switch_info sw{};
    check(api->startup_query_switches(bm, &sw) == 0, "startup_query_switches ok");
    flyx_device_info di{};
    if (api->probe) api->probe(&di);
    const int expected_gdn_round_max = (di.sm_major >= 9) ? 3 : 0;
    check(sw.gdn_round_max_rows == expected_gdn_round_max && sw.attn_decode_max_rows == FLYX_MAX_ROWS,
          "switch thresholds match backend kernel limits (gdn_round<=8 on SM90+, attn_decode<=FLYX_MAX_ROWS)");
    check(sw.gpu_l2_cache_bytes > 0, "startup_query_switches reports real GPU L2 cache size");

    flyx_startup_point_result ev{};
    check(api->startup_measure_event_overhead(10, &ev) == 0 && ev.ok && ev.sample_count >= 10,
          "empty-stream cudaEvent overhead measured");

    for (int32_t dir : {0, 1}) {
      for (int32_t pinned : {1, 0}) {
        double prev_bytes = 0;
        for (uint64_t bytes : {uint64_t(256u << 10), uint64_t(1u << 20), uint64_t(4u << 20)}) {
          flyx_startup_point_result pt{};
          check(api->startup_measure_pcie(dir, pinned, bytes, 3, &pt) == 0 && pt.ok && pt.min_ms > 0.0 &&
                    pt.max_ms >= pt.min_ms && pt.sample_count >= 3,
                "PCIe probe ok");
          check(double(bytes) > prev_bytes, "PCIe ladder strictly increasing bytes");
          prev_bytes = double(bytes);
        }
      }
    }

    const int attn_bi = find_first_block_of_kind(engine.model(), FLYX_BLOCK_ATTN);
    check(attn_bi >= 0, "tiny qwen3 has AttnBlock");
    if (attn_bi >= 0) {
      for (int rows : {1, 32}) {
        flyx_startup_stage_req req{};
        req.block_index = attn_bi;
        req.rows = rows;
        req.context_pos = 32;
        req.repeats = 3;
        req.force_round = (rows <= FLYX_MAX_ROWS) ? 1 : 0;
        req.fused = 1;
        req.bypass_cold_cpu = 1;
        req.probe_max_ctx = 128;

        flyx_startup_stages_result out{};
        const int rc = api->startup_measure_stages(bm, &req, &out);
        check(rc == 0 && out.ok,
              "attn r=" + std::to_string(rows) + " stages failed (rc=" + std::to_string(rc) +
                  "): " + (out.error[0] ? out.error : (api->last_error ? api->last_error() : "")));
        check(out.crossed_kv_boundary == 0, "Rule 5 keeps representative KV on device");
        check(out.n_stages == 3, "AttnBlock reports 3 stages");
        bool has_attn_gpu = false;
        for (int si = 0; si < out.n_stages; ++si) {
          if (std::string(out.stages[si].stage_id) == "attn_gpu") has_attn_gpu = true;
        }
        check(has_attn_gpu, "AttnBlock preserves canonical stage_id 'attn_gpu'");
        const double tol = 5.0 * std::max(0.0, ev.max_ms) + 0.05;
        check(out.max_sum_diff_ms <= tol, "Rule 1 block stage sum matches block total within tolerance");
      }
    }

    const int mlp_bi = find_first_block_of_kind(engine.model(), FLYX_BLOCK_MLP);
    if (mlp_bi >= 0) {
      flyx_startup_stage_req req{};
      req.block_index = mlp_bi;
      req.rows = 32;
      req.context_pos = 0;
      req.repeats = 3;
      req.fused = 1;
      flyx_startup_stages_result out{};
      const int rc = api->startup_measure_stages(bm, &req, &out);
      check(rc == 0 && out.ok && out.n_stages == 1,
            "MlpBlock stages failed (rc=" + std::to_string(rc) +
                "): " + (out.error[0] ? out.error : (api->last_error ? api->last_error() : "")));
    }

    flyx_startup_point_result gr{};
    check(api->startup_measure_graph_capture(bm, 3, &gr) == 0 && gr.ok && gr.min_ms > 0.0 && gr.sample_count >= 3,
          "full-model graph_capture_ms measured cleanly across fresh sequences");

    check(flyx_backend_has_concurrent_ram_probe(api) != 0, "CUDA backend exports ABI 91 concurrent RAM probe");
    if (flyx_backend_has_concurrent_ram_probe(api)) {
      flyx_startup_concurrent_ram_result cram{};
      const int rc = api->startup_measure_concurrent_ram(1, 16ull << 20, 4, 3, &cram);
      check(rc == 0 && cram.ok && cram.sample_count >= 3 && cram.cpu_solo_ms > 0.0 &&
                cram.dma_h2d_solo_ms > 0.0 && cram.dma_d2h_solo_ms > 0.0 &&
                cram.concurrent_cpu_h2d_cpu_ms > 0.0 && cram.concurrent_cpu_h2d_dma_ms > 0.0 &&
                cram.concurrent_cpu_d2h_cpu_ms > 0.0 && cram.concurrent_cpu_d2h_dma_ms > 0.0 &&
                cram.concurrent_h2d_d2h_h2d_ms > 0.0 && cram.concurrent_h2d_d2h_d2h_ms > 0.0,
            "ABI 91 concurrent CPU+DMA and H2D+D2H RAM probe measures all solo and concurrent branches cleanly");
    }
  }

  // The same FP8 attention block exposes the active SKU's decode ranges and the defaults' single range.
  for (bool defaults : {false, true}) {
    EngineOptions eo;
    eo.backend = "cuda";
    eo.max_ctx = 256;
    eo.kv = FLYX_KV_FP8;
    eo.backend_options = defaults ? "tuning=defaults" : "tuning=table";
    std::string err;
    Engine engine;
    const bool loaded = engine.load(qwen3_path, eo, &err);
    check(loaded, "load tiny qwen3 with FP8 KV and " + eo.backend_options + ": " + err);
    if (!loaded) continue;
    const auto* api = engine.api();
    flyx_device_info di{};
    check(api->probe && api->probe(&di) == 0, "query GPU for FP8 attention rows");
    flyx_startup_switch_info sw{};
    check(api->startup_query_switches(engine.bmodel(), &sw) == 0, "query FP8 attention rows switch ranges");
    std::vector<std::string> ranges;
    for (int i = 0; i < sw.n_stage_ranges; ++i) {
      const auto& r = sw.stage_ranges[i];
      if (std::string(r.stage_id) == "attn_gpu" && r.row_hi <= FLYX_MAX_ROWS)
        ranges.push_back(std::to_string(r.row_lo) + ".." + std::to_string(r.row_hi) + " " + r.kernel_name);
    }
    if (!defaults && std::string(di.name) == "NVIDIA GeForce RTX 5070 Ti") {
      check(ranges == std::vector<std::string>{"1..4 cuda_attn_gpu_decode", "5..6 cuda_attn_gpu_decode_w6_2",
                                              "7..8 cuda_attn_gpu_decode_lb2", "9..12 cuda_attn_gpu_decode_w6_2",
                                              "13..16 cuda_attn_gpu_decode_lb2"},
            "RTX 5070 Ti reports its measured FP8 decode ranges");
    } else {
      check(ranges == std::vector<std::string>{"1..16 cuda_attn_gpu_decode"},
            "a table without attention rows rules reports the original decode range");
    }
  }

  // 2. Test MoE GPU stages + real ColdPool startup_measure_cpu_moe on tiny MoE model.
  {
    EngineOptions eo;
    eo.backend = "cuda";
    eo.max_ctx = 256;
    std::string err;
    Engine engine;
    check(engine.load(moe_path, eo, &err), "load tiny moe cuda ok: " + err);
    const auto* api = engine.api();
    flyx_bmodel* bm = engine.bmodel();
    const int moe_bi = find_first_block_of_kind(engine.model(), FLYX_BLOCK_MOE);
    check(moe_bi >= 0, "moe model has MoeBlock");
    if (moe_bi >= 0) {
      flyx_startup_point_result cpu1{}, cpu4{};
      check(api->startup_measure_cpu_moe(bm, moe_bi, 1, 2, 3, &cpu1) == 0 && cpu1.ok && cpu1.min_ms > 0.0,
            "CPU MoE r=1 real ColdPool probe ok");
      check(api->startup_measure_cpu_moe(bm, moe_bi, 4, 2, 3, &cpu4) == 0 && cpu4.ok && cpu4.min_ms > 0.0,
            "CPU MoE r=4 real ColdPool probe ok");

      flyx_startup_stage_req req{};
      req.block_index = moe_bi;
      req.rows = 1;
      req.context_pos = 0;
      req.repeats = 3;
      req.force_round = 1;
      req.fused = 1;
      req.bypass_cold_cpu = 1;
      flyx_startup_stages_result out{};
      check(api->startup_measure_stages(bm, &req, &out) == 0 && out.ok && out.n_stages >= 2,
            "MoeBlock GPU stages measured");

      req.bypass_cold_cpu = 2;
      flyx_startup_stages_result merge_out{};
      check(api->startup_measure_stages(bm, &req, &merge_out) == 0 && merge_out.ok && merge_out.n_stages == 1 &&
                std::string(merge_out.stages[0].stage_id) == "moe_merge",
            "MoeBlock moe_merge stage measured cleanly");
    }
  }

  return flyx::test::finish("step4_startup_cuda_test");
}
