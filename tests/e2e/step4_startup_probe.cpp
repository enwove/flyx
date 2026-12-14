// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Keep the warm and timed generation probe for the unified runtime.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/os/os.h"
#include "core/session/session.h"

int main(int argc, char** argv) {
  using namespace flyx;
  if ((argc != 4 && argc != 5) || std::string_view(argv[1]) != "--overhead" ||
      (std::string_view(argv[3]) != "off" && std::string_view(argv[3]) != "0")) {
    std::fprintf(stderr, "usage: %s --overhead <model.gguf> off [seed]\n"
                         "The legacy planner was retired. Use flyx solve-plan for a placement preview.\n", argv[0]);
    return 2;
  }
  const std::string model_path = argv[2];
  const uint64_t seed = argc == 5 ? std::strtoull(argv[4], nullptr, 10) : 42ull;
  EngineOptions eo;
  eo.backend = "cuda";
  eo.verbose = 0;
  eo.max_ctx = 8192;

  Engine engine;
  std::string err;
  if (!engine.load(model_path, eo, &err)) {
    std::fprintf(stderr, "overhead Engine::load failed: %s\n", err.c_str());
    return 1;
  }
  const int vocab = std::max(256, engine.model().desc().vocab);
  std::vector<int32_t> prompt(128);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t((i * 17 + 42) % (vocab - 10) + 5);

  {
    Session s(&engine);
    if (!s.init(&err)) {
      std::fprintf(stderr, "overhead Session::init failed: %s\n", err.c_str());
      return 1;
    }
    for (int w = 0; w < 2; ++w) {
      GenerateRequest warm_req;
      warm_req.prompt.assign(prompt.begin() + w, prompt.begin() + w + 32);
      warm_req.max_new_tokens = 32;
      warm_req.ignore_eos = true;
      warm_req.sampling.temperature = 0.0f;
      warm_req.sampling.seed = seed;
      GenerateResult warm_res;
      if (generate(s, warm_req, TextSink(), &warm_res, &err) != 0) {
        std::fprintf(stderr, "overhead warmup generate failed: %s\n", err.c_str());
        return 1;
      }
    }
  }

  Session s2(&engine);
  if (!s2.init(&err)) {
    std::fprintf(stderr, "overhead Session2::init failed: %s\n", err.c_str());
    return 1;
  }
  GenerateRequest req;
  req.prompt = prompt;
  req.max_new_tokens = 256;
  req.ignore_eos = true;
  req.sampling.temperature = 0.0f;
  req.sampling.seed = seed;

  std::vector<int32_t> out_tokens;
  TextSink sink = [&](std::string_view, const int32_t* tok, int n_tok) {
    for (int i = 0; i < n_tok; ++i) out_tokens.push_back(tok[i]);
    return true;
  };
  GenerateResult res;
  const double t0 = os::now_ms();
  if (generate(s2, req, sink, &res, &err) != 0) {
    std::fprintf(stderr, "overhead timed generate failed: %s\n", err.c_str());
    return 1;
  }
  const double wall_ms = os::now_ms() - t0;
  const double dec_ms = res.usage.decode_ms > 0 ? res.usage.decode_ms : wall_ms;
  const double dec_tps = dec_ms > 0 ? (1000.0 * double(res.usage.new_tokens) / dec_ms) : 0.0;

  flyx_plan_facts pf{};
  if (engine.api() && engine.api()->plan_facts && engine.bmodel()) {
    engine.api()->plan_facts(engine.bmodel(), &pf);
  }
  std::printf("OVERHEAD mode=OFF seed=%llu wall_ms=%.3f prompt_ms=%.3f decode_ms=%.3f decode_tokens=%d "
              "decode_tps=%.3f first_tok=%d last_tok=%d decode_pairs=%llu decode_cold=%llu\n",
              static_cast<unsigned long long>(seed), wall_ms, res.usage.prefill_ms,
              dec_ms, res.usage.new_tokens, dec_tps, out_tokens.empty() ? -1 : out_tokens.front(),
              out_tokens.empty() ? -1 : out_tokens.back(),
              static_cast<unsigned long long>(pf.decode_pairs), static_cast<unsigned long long>(pf.decode_cold));
  return 0;
}
