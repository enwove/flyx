// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The default fixture verifies that unified loading never substitutes a cheaper configuration.
// Width, QSA and request-plan checks use real backend execution and never depend on simulated fit retries.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/modelfile/readers.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/session/session.h"
#include "tests/common/check.h"

using namespace flyx;

extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {
int open_calls = 0;
const flyx_backend_api* backend = nullptr;

int refuse_dflash(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  ++open_calls;
  for (int i = 0; i < desc->n_blocks; ++i) {
    if (desc->blocks[i].kind == FLYX_BLOCK_DFLASH2) {
      *out = nullptr;
      return FLYX_ERR_OOM;
    }
  }
  return backend->open(desc, opts, out);
}

std::vector<int32_t> tokens(Engine& e, int prompt_length = 0, bool sampled = false) {
  Session s(&e);
  std::string err;
  if (!s.init(&err)) return {};
  GenerateRequest rq;
  rq.prompt = e.tokenizer().encode("The quick brown fox");
  if (prompt_length > 0) rq.prompt.resize(size_t(prompt_length), rq.prompt.back());
  if (sampled) {
    rq.sampling.seed = 142;
    rq.sampling.temperature = 0.8f;
  }
  rq.max_new_tokens = 12;
  rq.ignore_eos = true;
  std::vector<int32_t> out;
  GenerateResult res;
  TextSink sink = [&](std::string_view, const int32_t* toks, int n) {
    out.insert(out.end(), toks, toks + n);
    return true;
  };
  if (generate(s, rq, sink, &res, &err) != 0) return {};
  return out;
}

int fixed_load_tests(const std::string& model, EngineOptions options) {
  std::string err;
  std::vector<int32_t> greedy, sampled;
  for (const char* drafter : {"none", "mtp"}) {
    options.drafter = drafter;
    options.max_ctx = 128;
    options.ctx_given = true;
    Engine engine;
    if (!engine.load(model, options, &err)) {
      check(false, err);
      return 1;
    }
    check(engine.drafter() == options.drafter && engine.options().max_ctx == 128, "the requested model and context are unchanged");
    auto g = tokens(engine);
    auto s = tokens(engine, 0, true);
    check(g.size() == 12 && s.size() == 12, "the selected model generates both sequences");
    if (greedy.empty()) {
      greedy = g;
      sampled = s;
    } else {
      check(g == greedy && s == sampled, "MTP preserves greedy and fixed-seed sampled tokens");
    }
  }

  const auto assets = std::filesystem::path(model).parent_path();
  const auto packed = std::filesystem::temp_directory_path() /
                      ("fixed_load-" + std::to_string(os::process_id()) + ".flyx");
  ModelFile two;
  if (!two.open((assets / "tiny_gguf.gguf").string(), &err) ||
      !two.add((assets / "tiny_draft_q8.gguf").string(), &err, {}, ModelFile::CompanionRole::Drafter) ||
      !modelfile::write_packed(two, {{"recommended", {{"drafter", {"dflash2", "mtp"}}}}}, packed.string(), &err)) {
    check(false, err);
    return 1;
  }
  // Only the DFlash2 open is refused. MTP or plain decoding would be a silent substitution.
  for (const char* drafter : {"", "dflash2", "all"}) {
    open_calls = 0;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.drafter = drafter;
    Engine engine;
    err.clear();
    const bool ok = engine.load(packed.string(), eo, &err);
    check(!ok && open_calls == 1 && !engine.bmodel() && err.find("VRAM") != std::string::npos,
          std::string("no OOM retry for ") + (*drafter ? drafter : "the first recommendation") + ": " + err);
  }
  std::error_code ec;
  std::filesystem::remove(packed, ec);
  return flyx::test::finish("fixed_load");
}

// Exercise the actual model and sequence layouts. The former fixtures removed experts or
// changed placement until they fit, so a rejected load could leave no engine to run.
int request_layout_tests(const std::string& path, EngineOptions options, bool moe, bool qsa) {
  options.max_ctx = 512;
  options.ctx_given = true;
  options.drafter = "none";
  options.speculative = false;
  options.kv_method = "exact";
  options.kv_ram = 0;
  std::string err;
  auto rejects = [&](EngineOptions bad, const char* reason) {
    Engine engine;
    err.clear();
    const bool ok = engine.load(path, bad, &err);
    check(!ok && !engine.bmodel() && err.find(reason) != std::string::npos,
          std::string("reject before opening: ") + reason + " (" + err + ")");
  };
  auto bad = options;
  if (moe) {
    bad.backend_options = "cost_fit=on";
    rejects(bad, "cost_fit");
    bad.backend_options = "cost_switch=on";
    rejects(bad, "cost_switch");
  } else if (qsa) {
    bad.backend_options = "expert_path=cpu,qsa_stage=0";
    rejects(bad, "expert_path=cpu");
  } else {
    bad.gpu_experts = 20;
    rejects(bad, "--gpu-experts");
  }

  std::vector<int32_t> greedy, sampled;
  for (const int width : {32, 64}) {
    Engine engine;
    options.prefill_chunk = width;
    err.clear();
    if (!engine.load(path, options, &err)) {
      check(false, "load at width " + std::to_string(width) + ": " + err);
      return test::finish("request layouts");
    }
    check(engine.options().max_ctx == 512 && engine.prefill_chunk() == width, "load keeps explicit context and prefill width");
    if (qsa) {
      const auto& d = engine.model().desc();
      int indexers = 0;
      for (int i = 0; i < d.n_states; ++i) indexers += d.states[i].kind == FLYX_STATE_INDEXER;
      check(indexers > 0, "sparse fixture exercises indexer state");
      auto layout = engine.full_session().layout;
      flyx_seq_size short_size{}, full{};
      const auto quote = [&](int ctx, flyx_seq_size* size) {
        layout.max_ctx = ctx;
        return engine.api()->seq_size(engine.bmodel(), &layout, size) == 0;
      };
      check(quote(128, &short_size) && quote(512, &full) && short_size.host > 0 && full.host > short_size.host,
            "reference KV and indexer storage grows with the requested capacity");
    }
    if (moe) {
      for (const int rows : {17, 193, 17}) {
        exec::PrefillPreview preview;
        const auto step = Generation::preview_prefill(engine, rows, preview);
        check(step.ok && step.passes && step.passes->passes() == (rows + width - 1) / width &&
                  step.plan.manifest && step.plan.walk_result.valid && !step.allocated.ok,
              "a short or long request gets its own valid split without publication: " + step.error);
      }
    }

    // The tail crosses a pass boundary and, on QSA, an incomplete index group.
    auto g = tokens(engine, 193);
    auto sampled_now = tokens(engine, 193, true);
    check(g.size() == 12 && sampled_now.size() == 12, "generate after planning");
    check(tokens(engine, 17).size() == 12 && tokens(engine, 193) == g, "long-short-long preserves tokens");
    if (width == 32) {
      greedy = std::move(g);
      sampled = std::move(sampled_now);
    } else {
      check(g == greedy && sampled_now == sampled, "pass width preserves greedy and fixed-seed tokens");
    }
  }
  return test::finish(moe ? "request plans" : qsa ? "QSA load plans" : "pass widths");
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 2) {
    std::fprintf(stderr, "usage: elastic_load_test [--plans|--widths|--qsa] MODEL [BACKEND]\n");
    return 2;
  }
  const std::string_view mode = argv[1];
  const bool layout = mode == "--plans" || mode == "--widths" || mode == "--qsa";
  if (mode.substr(0, 2) == "--" && !layout) return 2;
  const int model_arg = layout ? 2 : 1;
  if (argc <= model_arg || argc > model_arg + 2) return 2;
#if defined(_WIN32)
  _putenv_s(env::kStrataProfileDir, "off");
#else
  setenv(env::kStrataProfileDir, "off", 1);
#endif
  const std::string model = argv[model_arg];
  EngineOptions options;
  options.backend = argc > model_arg + 1 ? argv[model_arg + 1] : "cpu_ref";
  if (layout) return request_layout_tests(model, options, mode == "--plans", mode == "--qsa");

  std::unique_ptr<os::DynLib> lib;
  flyx_device_info info{};
  std::string err;
  if (!open_backend(options, &lib, &backend, &info, &err)) {
    std::fprintf(stderr, "cannot open delegate backend: %s\n", err.c_str());
    return 1;
  }
  flyx_backend_api delegated = *backend;
  delegated.name = "test_gpu";
  delegated.reserve_resources = nullptr;
  delegated.place_weights = nullptr;
  delegated.enter_prefill = nullptr;
  delegated.enter_decode = nullptr;
  delegated.clear_resources = nullptr;
  delegated.open = refuse_dflash;
  delegated.last_error = [] { return "Not enough VRAM for DFlash2"; };
  flyx_test_delegate(&delegated);
  return fixed_load_tests(model, options);
}
