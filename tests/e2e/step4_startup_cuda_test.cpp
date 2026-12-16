// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// GPU integration test for CUDA backend abilities, event overhead, and PCIe/HBM transfer probes.
#include <cstdio>
#include <memory>
#include <string>

#include "core/exec/engine.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

using namespace flyx;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <qwen3.gguf> [moe.gguf]\n", argv[0]);
    return 2;
  }
  const std::string qwen3_path = argv[1];

  EngineOptions eo;
  eo.backend = "cuda";
  eo.max_ctx = 256;
  eo.prefill_chunk = 32;
  std::string err;
  Engine engine;
  const bool loaded = engine.load(qwen3_path, eo, &err);
  check(loaded, "load tiny qwen3 cuda ok: " + err);
  if (!loaded) return flyx::test::finish("step4_startup_cuda_test");

  const auto* api = engine.api();
  flyx_bmodel* bm = engine.bmodel();
  check(flyx_backend_abi_compatible(api) && api->startup_measure_event_overhead && api->startup_measure_pcie,
        "cuda backend exposes event overhead and PCIe/HBM probes");
  check(flyx_backend_has_abilities(api), "cuda backend exposes backend_abilities");

  flyx_backend_abilities abilities{};
  check(api->backend_abilities(bm, &abilities) == 0 && abilities.prefill_launch_rows > 0 &&
            abilities.n_prefill_widths > 0,
        "backend_abilities reports valid prefill widths");
  for (int32_t i = 1; i < abilities.n_prefill_widths; ++i) {
    check(abilities.prefill_widths[i] > abilities.prefill_widths[i - 1],
          "backend_abilities prefill_widths strictly ascending");
  }

  flyx_plan* round_plan = engine.round_plan(0);
  auto capture_round = [&] {
    flyx_graph_stats stats{};
    flyx_seq* raw = nullptr;
    check(api->seq_new(bm, 64, &raw) == 0 && raw, "allocate all-device sequence for graph comparison");
    if (!raw) return stats;
    const std::unique_ptr<flyx_seq, decltype(api->seq_free)> seq(raw, api->seq_free);
    const flyx_gen_params greedy{};
    if (api->launch(round_plan, raw, &greedy) == 0) {
      flyx_round_result result{};
      check(api->read(raw, &result) == 0, "read round used for graph comparison");
    } else {
      check(false, "launch round used for graph comparison");
    }
    check(api->graph_stats(raw, &stats) == 0 && stats.captured == 1 && stats.from_graph == 1 && stats.held > 0,
          "round captured exactly one graph");
    return stats;
  };
  const auto graph_before = capture_round();
  flyx_memory_info before{}, after{};
  check(api->memory(bm, &before) == 0, "read model memory before probes");

  flyx_startup_point_result ev{};
  check(api->startup_measure_event_overhead(10, &ev) == 0 && ev.ok && ev.sample_count >= 10,
        "empty-stream cudaEvent overhead measured");

  for (int32_t dir : {0, 1, 2}) {
    for (int32_t pinned : {1, 0}) {
      if (dir == 2 && pinned == 0) continue;
      double prev_bytes = 0;
      for (uint64_t bytes : {uint64_t(256u << 10), uint64_t(1u << 20), uint64_t(4u << 20)}) {
        flyx_startup_point_result pt{};
        check(api->startup_measure_pcie(dir, pinned, bytes, 3, &pt) == 0 && pt.ok && pt.min_ms > 0.0 &&
                  pt.max_ms >= pt.min_ms && pt.sample_count >= 3,
              "PCIe/HBM probe ok");
        check(double(bytes) > prev_bytes, "PCIe ladder strictly increasing bytes");
        prev_bytes = double(bytes);
      }
    }
  }

  check(api->memory(bm, &after) == 0 && before.workspace == after.workspace &&
            before.workspace_kept == after.workspace_kept && before.weights == after.weights,
        "probes preserve live model memory");
  const auto graph_after = capture_round();
  check(graph_after.held == graph_before.held && graph_after.params_most == graph_before.params_most &&
            graph_after.params_unknown == graph_before.params_unknown,
        "probes preserve the live single-row graph footprint");

  return flyx::test::finish("step4_startup_cuda_test");
}
