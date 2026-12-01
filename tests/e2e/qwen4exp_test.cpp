// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/exec/generation.h"
#include "core/exec/request.h"
#include "core/modelfile/readers.h"
#include "core/os/os.h"
#include "core/session/session.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
namespace {
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}
void check_rounds(Engine& engine, const std::vector<int32_t>& prompt, bool sampled,
                  std::vector<float>* decode_trace) {
  const auto* api = engine.api();
  const int at = int(prompt.size());
  std::string error;
  Session plain(&engine), spec(&engine), loaded(&engine);
  for (auto* s : {&plain, &spec, &loaded}) require(s->init(&error), error);
  flyx_gen_params g{};
  g.temperature = sampled ? .8f : 0.f;
  g.top_p = 1;
  g.seed = 1123;
  auto read = [&](Session& s) {
    flyx_round_result r{};
    require(api->read(s.seq(), &r) == 0, api->last_error());
    return r;
  };
  auto round = [&](Session& s, flyx_plan* plan, const flyx_gen_params& gen) {
    require(api->launch(plan, s.seq(), &gen) == 0, api->last_error());
    return read(s);
  };
  auto plain_plan = engine.round_plan(0);
  std::vector<int> want;
  int anchor = -1;
  for (auto* s : {&plain, &spec}) {
    require(api->prefill(engine.prefill_plan(), s->seq(), prompt.data(), at, &g) == 0, api->last_error());
    auto r = read(*s);
    require(r.n_tokens == 1, "prefill returns an anchor");
    if (anchor >= 0) require(r.tokens[0] == anchor, "same prefix anchor");
    anchor = r.tokens[0];
  }
  require(api->checkpoint(spec.seq(), 0) == at, "checkpoint position");
  uint64_t bytes = 0;
  require(api->snapshot_bytes(spec.seq(), 0, 0, &bytes) == 0, api->last_error());
  std::vector<uint8_t> storage(static_cast<size_t>(bytes));
  void* data = storage.data();
  flyx_host_pieces pieces{&data, 1, 0, std::max<uint64_t>(4096, bytes)};
  require(api->snapshot_save(spec.seq(), 0, 0, &pieces, bytes) == at, api->last_error());
  require(api->snapshot_load(loaded.seq(), &pieces, bytes, anchor) == at, api->last_error());
  for (int j = 0; j < 14; ++j) {
    want.push_back(round(plain, plain_plan, g).tokens[0]);
    if (decode_trace) {
      const auto start = decode_trace->size();
      decode_trace->resize(start + engine.model().desc().vocab);
      require(api->logits(plain.seq(), 0, decode_trace->data() + start) == 0, api->last_error());
    }
  }
  if (decode_trace) {
    flyx_graph_stats stats{};
    require(api->graph_stats && api->graph_stats(plain.seq(), &stats) == 0, "CUDA graph statistics");
    require(stats.captured > 0 && stats.from_graph == 14 && stats.captured < stats.from_graph,
            "plain decode captures and replays its CUDA graph");
    std::printf("decode graph launches %llu, captures %llu\n", (unsigned long long)stats.from_graph,
                (unsigned long long)stats.captured);
  }
  for (int j = 0; j < 3; ++j)
    require(round(loaded, plain_plan, g).tokens[0] == want[j], "snapshot preserves sampled anchor");
  auto plan_for = [&](bool tree) {
    const auto& widths = tree ? engine.tree_widths() : engine.lookup_widths();
    auto it = std::find_if(widths.begin(), widths.end(), [](int n) { return n >= 3 && n <= 15; });
    require(it != widths.end(), "missing given-draft verification plan");
    const size_t i = size_t(it - widths.begin());
    return std::make_pair(*it, tree ? engine.tree_plan(i) : engine.lookup_plan(i));
  };
  for (bool tree : {false, true}) {
    const auto [width, plan] = plan_for(tree);
    for (bool reject : {false, true}) {
      require(api->restore(spec.seq(), 0, anchor) == at, "restore prefix");
      std::vector<int32_t> drafts(width, (want[0] + 1) % engine.model().desc().vocab), parents(width, -1);
      if (!reject) {
        const int first = tree ? 1 : 0;
        drafts[first] = want[0];
        drafts[first + 1] = want[1];
        parents[first + 1] = first;
        if (!tree && width >= 3) drafts[2] = (want[2] + 1) % engine.model().desc().vocab;
      }
      auto oracle = g;
      oracle.drafts = drafts.data();
      oracle.n_drafts = width;
      oracle.drafts_at = at + 1;
      oracle.parents = tree ? parents.data() : nullptr;
      auto r = round(spec, plan, oracle);
      require(r.n_accepted == (reject ? 0 : 2), "accepted path length");
      require(r.n_tokens == r.n_accepted + 1 && std::equal(r.tokens, r.tokens + r.n_tokens, want.begin()),
              "verified path agrees with plain");
      const int n = r.n_tokens;
      require(round(spec, plain_plan, g).tokens[0] == want[n], "post-commit continuation");
      require(api->rewind(spec.seq(), at + 1, want[0]) == 1, "rewind inside verified round");
      require(round(spec, plain_plan, g).tokens[0] == want[1], "rewound continuation");
    }
  }
}

std::vector<float> reference_trace(const std::string& stem, const std::vector<int32_t>& prompt) {
  EngineOptions opt;
  opt.backend = "cpu_ref";
  opt.max_ctx = 128;
  opt.ple_placement = FLYX_PLE_HOST;
  Engine engine;
  std::string error;
  require(engine.load(stem + ".gguf", opt, &error), error);
  Session session(&engine);
  require(session.init(&error), error);
  const auto* api = engine.api();
  const int vocab = engine.model().desc().vocab;
  std::vector<float> trace(prompt.size() * vocab);
  flyx_gen_params gen{};
  for (size_t i = 0; i < prompt.size(); ++i) {
    flyx_round_result result{};
    require(api->prefill(engine.prefill_plan(), session.seq(), &prompt[i], 1, &gen) == 0, api->last_error());
    require(api->read(session.seq(), &result) == 0, api->last_error());
    require(api->logits(session.seq(), 0, trace.data() + i * vocab) == 0, api->last_error());
  }
  return trace;
}

// `file`: the model file run (stem.gguf when empty), stem.json the logits it gives; `extra`: more backend
// options.
void fixture(const std::string& stem, bool parent, const std::string& backend, bool fused,
             const std::string& file = "", const std::string& extra = "") {
  const auto golden = nlohmann::json::parse(std::ifstream(stem + ".json"));
  const auto prompt = golden.at("prompt").get<std::vector<int32_t>>();
  const auto wanted = golden.at("logits").get<std::vector<std::vector<float>>>();
  const auto precise =
      golden.at("reference64").get<std::vector<std::vector<double>>>();
  const auto cpu_logits = backend == "cuda" ? reference_trace(stem, prompt) : std::vector<float>();
  std::vector<float> baseline, decode_baseline;
  for (int tier : {FLYX_PLE_GPU, FLYX_PLE_HOST, FLYX_PLE_DISK, FLYX_PLE_HYBRID}) {
    if (!parent && tier != FLYX_PLE_GPU) continue;
    EngineOptions opt;
    opt.backend = backend;
    if (backend == "cuda")
      opt.backend_options = std::string(fused ? "head_cert=0" : "head_cert=0,fusion=0") + extra;
    opt.prefill_chunk = 32;
    opt.max_ctx = 128;
    opt.ple_placement = tier;
    opt.ple_hot_bytes = 1024;
    Engine engine;
    std::string err;
    require(engine.load(file.empty() ? stem + ".gguf" : file, opt, &err), err);
    const auto& desc = engine.model().desc();
    const auto states_of = [&](int kind) {
      return std::count_if(desc.states, desc.states + desc.n_states, [kind](const flyx_state& s) { return s.kind == kind; });
    };
    check(states_of(FLYX_STATE_PLE) == int(parent), "PLE state exists exactly when a table is present");
    check(states_of(FLYX_STATE_INDEXER) == int(parent), "dense attention reserves no indexer state");
    check(engine.tokenizer().prefix().empty(), "a GGUF BOS ID alone adds no prefix");
    const int text_end = desc.vocab - 1;
    check(engine.model_file().eos_ids() == std::vector<int32_t>{text_end - 1, text_end}, "both named stop tokens");
    std::vector<float> decoded;
    check_rounds(engine, prompt, false, backend == "cuda" ? &decoded : nullptr);
    check_rounds(engine, prompt, true, backend == "cuda" ? &decoded : nullptr);
    if (decode_baseline.empty()) decode_baseline = decoded;
    else check(same_bits(decoded, decode_baseline), "graph-replayed logits match across every placement");
    const auto* api = engine.api();
    std::vector<float> trace;
    double maximum = 0, max_double_error = 0, max_cpu_error = 0;
    for (int chunk : {1, 5, 32}) {
      Session s(&engine);
      require(s.init(&err), err);
      flyx_gen_params gen{};
      for (int i = 0; i < int(prompt.size()); i += chunk) {
        int n = std::min(chunk, int(prompt.size()) - i);
        require(api->prefill(engine.prefill_plan(), s.seq(), prompt.data() + i, n, &gen) == 0, api->last_error());
        flyx_round_result result{};
        require(api->read(s.seq(), &result) == 0, api->last_error());
        std::vector<float> logits(wanted.back().size());
        // CUDA projects only the final prefill row and places its logits in
        // slot zero.
        require(api->logits(s.seq(), backend == "cuda" ? 0 : n - 1,
                            logits.data()) == 0,
                api->last_error());
        const auto& ref = wanted[i + n - 1];
        for (size_t j = 0; j < logits.size(); ++j) {
          require(std::isfinite(logits[j]), "finite output logits");
          if (!cpu_logits.empty())
            max_cpu_error = std::max(max_cpu_error, std::abs(double(logits[j]) - cpu_logits[(i + n - 1) * logits.size() + j]));
          maximum = std::max(maximum, std::abs(double(logits[j]) - ref[j]));
          max_double_error =
              std::max(max_double_error,
                       std::abs(double(logits[j]) - precise[i + n - 1][j]));
        }
        if (chunk == 1)
          trace.insert(trace.end(), logits.begin(), logits.end());
        else if (backend == "cpu_ref")
          check(std::equal(logits.begin(), logits.end(), trace.begin() + size_t(i + n - 1) * logits.size()),
                "chunk and step logits match exactly");
      }
    }
    std::printf("%s tier %d max absolute logits error %.8g\n", stem.c_str(), tier, maximum);
    std::printf("  float64 reference logits max absolute error %.8g\n", max_double_error);
    if (!cpu_logits.empty()) {
      std::printf("  cpu_ref logits max absolute error %.8g\n", max_cpu_error);
      check(max_cpu_error < 0.04, "CUDA logits versus cpu_ref");
    }
    if (backend == "cpu_ref") {
      check(max_double_error < 5e-6, "float64 reference logits");
    }
    // CUDA stores attention K/V in binary16 and wide prefill GEMMs round their inputs.
    check(maximum < (backend == "cpu_ref" ? 0.0002 : 0.04), "eager Transformers logits");
    if (baseline.empty())
      baseline = trace;
    else
      check(same_bits(trace, baseline), "placement preserves every logit at every position");
  }
}

EngineOptions base_opts(const std::string& backend, bool fused) {
  EngineOptions opt;
  opt.backend = backend;
  if (backend == "cuda") opt.backend_options = fused ? "head_cert=0" : "head_cert=0,fusion=0";
  opt.prefill_chunk = 32;
  opt.max_ctx = 128;
  opt.drafter = "none";
  return opt;
}

std::vector<int32_t> run_generate(Engine& engine, Session& session, const GenerateRequest& req,
                                  GenerateResult* out_res = nullptr) {
  GenerateResult local{};
  GenerateResult* res = out_res ? out_res : &local;
  std::vector<int32_t> tokens;
  std::string err;
  int rc = generate(session, req,
                    [&](std::string_view, const int32_t* ids, int count) {
                      tokens.insert(tokens.end(), ids, ids + count);
                      return true;
                    },
                    res, &err);
  require(rc == 0, "generate failed: " + err);
  return tokens;
}

std::vector<int32_t> fresh_generate(Engine& engine, const GenerateRequest& req) {
  Session s(&engine);
  std::string err;
  require(s.init(&err), err);
  return run_generate(engine, s, req);
}

GenerateRequest make_text_req(const std::vector<int32_t>& prompt, int n_tokens, bool sampled) {
  GenerateRequest req;
  req.prompt = prompt;
  req.max_new_tokens = n_tokens;
  req.ignore_eos = true;
  if (sampled) {
    req.sampling.temperature = 0.8f;
    req.sampling.top_p = 0.9f;
    req.sampling.seed = 4242;
    req.sampling.presence_penalty = 0.2f;
  }
  return req;
}

std::shared_ptr<interfaces::ImageInput> make_test_ppm(int w, int h, uint8_t bias = 0) {
  const std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
  std::vector<uint8_t> bytes(hdr.begin(), hdr.end());
  bytes.reserve(bytes.size() + size_t(w) * size_t(h) * 3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      bytes.push_back(uint8_t((x * 7 + y * 3 + bias) & 255));
      bytes.push_back(uint8_t((x * 5 + y * 11 + bias) & 255));
      bytes.push_back(uint8_t((x * 13 + y * 2 + bias) & 255));
    }
  }
  auto img = std::make_shared<interfaces::ImageInput>();
  std::string err;
  require(vision::make_image_from_bytes(std::move(bytes), "image/x-portable-pixmap", "", img.get(), &err), err);
  return img;
}

GenerateRequest make_multimodal_req(Engine& engine, const interfaces::ImageInput& img, int n_tokens, bool sampled,
                                    std::vector<float>* out_embeds = nullptr) {
  require(engine.has_vision(), "expected vision encoder on engine");
  const auto* vis = engine.model().vision();
  require(vis != nullptr, "expected vision adapter");
  std::shared_ptr<const vision::CachedVision> cached;
  std::string err;
  require(engine.encode_image(img, 4, &cached, &err), "encode_image: " + err);
  require(cached->n_embeds == 4, "64x64 image with max_tokens=4 yields 4 vision tokens");
  const int H = vis->out_hidden();
  require(cached->embeds.size() == size_t(cached->n_embeds) * size_t(H), "vision embed byte size");
  for (float v : cached->embeds) require(std::isfinite(v), "finite vision embeddings");
  if (out_embeds) *out_embeds = cached->embeds;

  const int32_t img_pad = vis->placeholder_token();
  const int32_t vis_start = img_pad - 1;
  const int32_t vis_end = img_pad + 1;
  GenerateRequest req;
  req.prompt = {10, 20, 30, vis_start};
  const int32_t span_start = int32_t(req.prompt.size());
  for (int i = 0; i < cached->n_embeds; ++i) req.prompt.push_back(img_pad);
  req.prompt.push_back(vis_end);
  req.prompt.insert(req.prompt.end(), {42, 43, 44, 57, 8, 11, 32});

  interfaces::MediaSpan span{};
  span.token_pos = span_start;
  span.n_tokens = cached->n_embeds;
  span.sha256 = img.sha256;
  span.grid_thw[0] = cached->grid_thw[0];
  span.grid_thw[1] = cached->grid_thw[1];
  span.grid_thw[2] = cached->grid_thw[2];
  span.n_embeds = cached->n_embeds;
  req.media_spans.push_back(span);

  req.prompt_embeds = cached->embeds;
  for (int i = 0; i < cached->n_embeds; ++i) req.prompt_embed_rows.push_back(span_start + i);

  auto pos = vis->build_positions(req.prompt, req.media_spans);
  require(pos.is_3d, "qwen4exp vision uses 3D mRoPE positions");
  req.has_mrope = true;
  req.pos_3d = std::move(pos.pos_3d);
  req.pos_rope_deltas = std::move(pos.pos_rope_deltas);
  req.rope_delta = pos.rope_delta;

  req.max_new_tokens = n_tokens;
  req.ignore_eos = true;
  if (sampled) {
    req.sampling.temperature = 0.8f;
    req.sampling.top_p = 0.9f;
    req.sampling.seed = 4242;
    req.sampling.presence_penalty = 0.2f;
  }
  return req;
}

void load_or_throw(Engine& eng, const std::string& path, const EngineOptions& opt, const std::string& ctx) {
  std::string err;
  if (!eng.load(path, opt, &err)) throw std::runtime_error(ctx + ": " + err);
}

void test_drafters(const std::string& dir, const std::string& backend, bool fused) {
  const auto golden = nlohmann::json::parse(std::ifstream(dir + "/qwen4exp_parent.json"));
  const auto prompt = golden.at("prompt").get<std::vector<int32_t>>();
  std::vector<int32_t> extended = prompt;
  extended.insert(extended.end(), {5, 6, 7});

  // Invalid MTP companion (mismatched block_count) must be rejected cleanly.
  {
    Engine bad;
    auto opt = base_opts(backend, fused);
    opt.drafter = "mtp";
    opt.drafter_files = {dir + "/qwen4exp_mtp_bad.gguf"};
    std::string err;
    check(!bad.load(dir + "/qwen4exp_parent.gguf", opt, &err),
          "reject MTP companion with mismatched block_count");
  }

  struct DrafterCase {
    std::string name;
    std::string model_override;
    std::string drafter;
    std::vector<std::string> files;
    bool trees = false;
    bool parent_only = false;
  };
  const std::vector<DrafterCase> cases = {
      {"mtp_full", "", "mtp", {dir + "/qwen4exp_mtp_full.gguf"}, false, false},
      {"mtp_shared", "", "mtp", {dir + "/qwen4exp_mtp_shared.gguf"}, false, false},
      {"mtp_embedded", dir + "/qwen4exp_embedded_mtp.gguf", "mtp", {}, false, true},
      {"dflash2_gguf", "", "dflash2", {dir + "/qwen4exp_dflash2.gguf"}, false, false},
      {"dflash2_hf", "", "dflash2", {dir + "/qwen4exp_dflash2_hf"}, false, false},
      {"dspark_gguf", "", "dspark", {dir + "/qwen4exp_dspark.gguf"}, false, false},
      {"dspark_hf", "", "dspark", {dir + "/qwen4exp_dspark_hf"}, false, false},
      {"dspine_hf", "", "dspine", {dir + "/qwen4exp_dspine_hf"}, false, false},
      {"eagle4_chain", "", "eagle4", {dir + "/qwen4exp_eagle4_hf"}, false, false},
      {"eagle4_tree", "", "eagle4", {dir + "/qwen4exp_eagle4_hf"}, true, false},
      {"coexist_mtp_full_dflash2", "", "all",
       {dir + "/qwen4exp_mtp_full.gguf", dir + "/qwen4exp_dflash2.gguf"}, false, true},
      {"coexist_mtp_shared_dspark", "", "all",
       {dir + "/qwen4exp_mtp_shared.gguf", dir + "/qwen4exp_dspark_hf"}, false, true},
      {"auto_mtp_dflash2", "", "",
       {dir + "/qwen4exp_mtp_full.gguf", dir + "/qwen4exp_dflash2.gguf"}, false, true},
  };

  for (bool parent : {false, true}) {
    const std::string model_path = dir + (parent ? "/qwen4exp_parent.gguf" : "/qwen4exp_coder.gguf");
    const std::string tag = parent ? "parent" : "coder";

    Engine plain;
    load_or_throw(plain, model_path, base_opts(backend, fused), tag + "/plain load");
    const auto want_greedy = fresh_generate(plain, make_text_req(prompt, 12, false));
    const auto want_sampled = fresh_generate(plain, make_text_req(prompt, 12, true));
    const auto want_ext = fresh_generate(plain, make_text_req(extended, 8, false));
    require(want_greedy.size() == 12 && want_sampled.size() == 12 && want_ext.size() == 8, "plain token counts");

    for (const auto& dc : cases) {
      if (dc.parent_only && !parent) continue;
      auto opt = base_opts(backend, fused);
      opt.drafter = dc.drafter;
      opt.drafter_files = dc.files;
      opt.draft_trees = dc.trees;
      Engine eng;
      const std::string path = dc.model_override.empty() ? model_path : dc.model_override;
      load_or_throw(eng, path, opt, tag + "/" + dc.name + " load");
      if (dc.drafter == "all" || dc.drafter.empty())
        check(eng.model().drafters() == 2, tag + "/" + dc.name + " loaded 2 drafters");

      // Gate 4: greedy and fixed-seed sampled parity.
      const auto got_greedy = fresh_generate(eng, make_text_req(prompt, 12, false));
      check(got_greedy == want_greedy, tag + "/" + dc.name + " greedy == plain (Gate 4)");
      const auto got_sampled = fresh_generate(eng, make_text_req(prompt, 12, true));
      check(got_sampled == want_sampled, tag + "/" + dc.name + " sampled == plain (Gate 4)");

      // Checkpoint / prompt-end replay + prefix extension on the same session.
      Session sess(&eng);
      std::string err;
      require(sess.init(&err), err);
      GenerateResult r0{}, r1{}, r2{};
      const auto t0 = run_generate(eng, sess, make_text_req(prompt, 8, false), &r0);
      check(std::equal(t0.begin(), t0.end(), want_greedy.begin()), tag + "/" + dc.name + " turn 0");
      const auto t1 = run_generate(eng, sess, make_text_req(prompt, 12, true), &r1);
      check(r1.usage.reused_tokens == int(prompt.size()) && t1 == want_sampled,
            tag + "/" + dc.name + " prompt-end replay under new sampling");
      const auto t2 = run_generate(eng, sess, make_text_req(extended, 8, false), &r2);
      check(r2.usage.reused_tokens > 0 && t2 == want_ext,
            tag + "/" + dc.name + " prefix-reused extension == plain");
    }

    // The drafters beside offloaded target weights (CUDA): the coder's stacked layer-1 experts mapped over host pages
    // (2 of 4 resident), and its layers past the first streamed through VRAM slots.  Placement changes no bit on the
    // mapped path and streamed layers keep their packed bits, so each drafter still gives plain decoding's tokens; the
    // MTP drafter's own experts (gate and up stored apart) stay resident.
    if (!parent && backend == "cuda") {
      struct Placed {
        std::string name, drafter, file;
      };
      for (const Placed& p : {Placed{"mtp_full", "mtp", dir + "/qwen4exp_mtp_full.gguf"},
                              Placed{"dflash2_gguf", "dflash2", dir + "/qwen4exp_dflash2.gguf"},
                              Placed{"dspark_gguf", "dspark", dir + "/qwen4exp_dspark.gguf"},
                              Placed{"eagle4_chain", "eagle4", dir + "/qwen4exp_eagle4_hf"}})
        for (const std::string placement : {"gpu_experts=2", "gpu_layers=1"}) {
          auto opt = base_opts(backend, fused);
          opt.drafter = p.drafter;
          opt.drafter_files = {p.file};
          opt.backend_options += "," + placement + ",expert_profile=0";
          Engine eng;
          const std::string what = tag + "/" + p.name + " beside " + placement;
          load_or_throw(eng, model_path, opt, what + " load");
          check(fresh_generate(eng, make_text_req(prompt, 12, false)) == want_greedy &&
                    fresh_generate(eng, make_text_req(prompt, 12, true)) == want_sampled,
                what + ": greedy and sampled == plain (Gate 4)");
        }
    }

    // Verify all 4 PLE tiers produce identical drafted tokens with standalone MTP.
    if (parent) {
      for (int tier : {FLYX_PLE_GPU, FLYX_PLE_HOST, FLYX_PLE_DISK, FLYX_PLE_HYBRID}) {
        auto opt = base_opts(backend, fused);
        opt.drafter = "mtp";
        opt.drafter_files = {dir + "/qwen4exp_mtp_full.gguf"};
        opt.ple_placement = tier;
        opt.ple_hot_bytes = 1024;
        Engine eng;
        load_or_throw(eng, model_path, opt, "mtp PLE tier " + std::to_string(tier));
        check(fresh_generate(eng, make_text_req(prompt, 12, false)) == want_greedy,
              "mtp_full PLE tier " + std::to_string(tier) + " greedy == plain");
      }

      // M2(c): choose_drafters excludes MTP when llama.cpp DSpark GGUF is selected (single FLYX_STATE_RING).
      for (const std::string& mtp_name : {"qwen4exp_mtp_full.gguf", "qwen4exp_mtp_shared.gguf"}) {
        auto opt = base_opts(backend, fused);
        opt.drafter = "all";
        opt.drafter_files = {dir + "/" + mtp_name, dir + "/qwen4exp_dspark.gguf"};
        Engine eng;
        load_or_throw(eng, model_path, opt, "ring-excl all (" + mtp_name + "+dspark_gguf)");
        check(eng.model().drafters() == 1,
              "dspark_gguf excludes " + mtp_name + " under --drafter all (single FLYX_STATE_RING)");
        check(fresh_generate(eng, make_text_req(prompt, 12, false)) == want_greedy,
              "dspark_gguf ring-excl (" + mtp_name + ") greedy == plain (Gate 4)");
        check(fresh_generate(eng, make_text_req(prompt, 12, true)) == want_sampled,
              "dspark_gguf ring-excl (" + mtp_name + ") sampled == plain (Gate 4)");
      }

      // H1 + M2(a): direct HC-MTP draft-level checks (width prefix consistency, segmented adaptive vs unsegmented on
      // CUDA, and CUDA vs cpu_ref draft parity).
      struct DraftTrace {
        std::vector<int32_t> tokens;
        std::vector<std::vector<int32_t>> drafts;
      };
      auto run_draft_rounds = [&](Engine& eng, flyx_plan* plan, int n_rounds) -> DraftTrace {
        const auto* api = eng.api();
        Session s(&eng);
        std::string serr;
        require(s.init(&serr), serr);
        flyx_gen_params g{};
        g.temperature = 0.f;
        g.top_p = 1.f;
        g.stop_policy = nullptr;  // full width across all adaptive segments
        require(api->prefill(eng.prefill_plan(), s.seq(), prompt.data(), int32_t(prompt.size()), &g) == 0,
                api->last_error());
        flyx_round_result r{};
        require(api->read(s.seq(), &r) == 0, api->last_error());
        DraftTrace out;
        out.tokens.insert(out.tokens.end(), r.tokens, r.tokens + r.n_tokens);
        for (int k = 0; k < n_rounds; ++k) {
          require(api->launch(plan, s.seq(), &g) == 0, api->last_error());
          require(api->read(s.seq(), &r) == 0, api->last_error());
          out.tokens.insert(out.tokens.end(), r.tokens, r.tokens + r.n_tokens);
          out.drafts.emplace_back(r.drafts, r.drafts + r.n_drafts);
        }
        return out;
      };
      for (const auto& [mname, mfile] :
           std::vector<std::pair<std::string, std::string>>{{"mtp_full", dir + "/qwen4exp_mtp_full.gguf"},
                                                            {"mtp_shared", dir + "/qwen4exp_mtp_shared.gguf"}}) {
        auto opt15 = base_opts(backend, fused);
        opt15.drafter = "mtp";
        opt15.drafter_files = {mfile};
        if (backend == "cuda") opt15.backend_options += ",draft_weights=exact";
        opt15.lookup = false;
        opt15.lookup_given = true;
        opt15.adaptive = false;
        opt15.adaptive_given = true;
        opt15.width = 15;
        Engine e15;
        load_or_throw(e15, model_path, opt15, mname + " fixed w=15");
        const auto tr15 = run_draft_rounds(e15, e15.round_plan(0), 4);
        require(tr15.drafts.size() == 4 && tr15.drafts[0].size() == 15, mname + " fixed w=15 draft count");

        auto opt5 = opt15;
        opt5.width = 5;
        Engine e5;
        load_or_throw(e5, model_path, opt5, mname + " fixed w=5");
        const auto tr5 = run_draft_rounds(e5, e5.round_plan(0), 1);
        check(tr5.drafts[0].size() == 5 &&
                  std::equal(tr5.drafts[0].begin(), tr5.drafts[0].end(), tr15.drafts[0].begin()),
              mname + " HC-MTP draft prefix invariance (w=5 vs w=15)");

        if (backend == "cuda") {
          auto opt_adapt = opt15;
          opt_adapt.adaptive = true;
          opt_adapt.width = -1;
          Engine e_adapt;
          load_or_throw(e_adapt, model_path, opt_adapt, mname + " adaptive");
          flyx_plan* ap = e_adapt.adaptive_plan(0);
          check(ap != nullptr && !e_adapt.adaptive_checkpoints().empty() &&
                    e_adapt.adaptive_checkpoints()[0].size() >= 2,
                mname + " CUDA builds segmented adaptive HC-MTP plan");
          if (ap) {
            const auto tr_adapt = run_draft_rounds(e_adapt, ap, 4);
            check(tr_adapt.tokens == tr15.tokens && tr_adapt.drafts == tr15.drafts,
                  mname + " segmented adaptive HC-MTP drafts == unsegmented w=15 (H1 regression)");
          }
          check(fresh_generate(e_adapt, make_text_req(prompt, 12, false)) == want_greedy &&
                    fresh_generate(e_adapt, make_text_req(prompt, 12, true)) == want_sampled,
                mname + " adaptive HC-MTP online stop_policy greedy+sampled == plain");

          // Compare exact CUDA HC-MTP drafts directly against cpu_ref.
          auto opt_cpu = opt15;
          opt_cpu.backend = "cpu_ref";
          opt_cpu.backend_options.clear();
          Engine e_cpu;
          load_or_throw(e_cpu, model_path, opt_cpu, mname + " cpu_ref w=15");
          const auto tr_cpu = run_draft_rounds(e_cpu, e_cpu.round_plan(0), 4);
          int same = 0, total = 0;
          for (size_t ri = 0; ri < tr15.drafts.size() && ri < tr_cpu.drafts.size(); ++ri) {
            for (size_t di = 0; di < tr15.drafts[ri].size() && di < tr_cpu.drafts[ri].size(); ++di) {
              ++total;
              if (tr15.drafts[ri][di] == tr_cpu.drafts[ri][di]) ++same;
            }
          }
          check(total == 60 && same * 10 >= total * 9,
                mname + " CUDA vs cpu_ref HC-MTP draft parity (" + std::to_string(same) + "/" + std::to_string(total) +
                    ")");
        }
      }

      // M2(b): set_oracle forced long-acceptance runs, wide-ring snapshot restore, and rewind after multi-token accept.
      const auto want24 = fresh_generate(plain, make_text_req(prompt, 24, false));
      require(want24.size() == 24, "plain 24-token reference");
      std::vector<int32_t> oracle = prompt;
      oracle.insert(oracle.end(), want24.begin(), want24.end());
      for (const auto& [mname, mfile] :
           std::vector<std::pair<std::string, std::string>>{{"mtp_full", dir + "/qwen4exp_mtp_full.gguf"},
                                                            {"mtp_shared", dir + "/qwen4exp_mtp_shared.gguf"}}) {
        auto opt = base_opts(backend, fused);
        opt.drafter = "mtp";
        opt.drafter_files = {mfile};
        if (backend == "cuda") opt.backend_options += ",draft_weights=exact";
        opt.lookup = false;
        opt.lookup_given = true;
        opt.adaptive = false;
        opt.adaptive_given = true;
        opt.width = 7;
        Engine eng;
        load_or_throw(eng, model_path, opt, mname + " oracle w=7");
        const auto* api = eng.api();

        Session so(&eng);
        std::string serr;
        require(so.init(&serr), serr);
        require(api->set_oracle(so.seq(), oracle.data(), int32_t(oracle.size())) == 0, api->last_error());
        GenerateResult r_long{};
        const auto got24 = run_generate(eng, so, make_text_req(prompt, 24, false), &r_long);
        check(got24 == want24 && r_long.usage.accepted_drafts >= 16 && r_long.usage.rounds <= 5,
              mname + " set_oracle forced long acceptance (accepted=" + std::to_string(r_long.usage.accepted_drafts) +
                  ", rounds=" + std::to_string(r_long.usage.rounds) + ")");

        // Rewind inside the multi-token accepted span and continue with oracle cleared (real HC-MTP drafts).
        require(api->set_oracle(so.seq(), nullptr, 0) == 0, api->last_error());
        std::vector<int32_t> p_mid = prompt;
        p_mid.insert(p_mid.end(), want24.begin(), want24.begin() + 16);
        GenerateResult r_rew{};
        const auto tail8 = run_generate(eng, so, make_text_req(p_mid, 8, false), &r_rew);
        check(r_rew.usage.reused_tokens >= int(prompt.size()) &&
                  tail8 == std::vector<int32_t>(want24.begin() + 16, want24.end()),
              mname + " rewind after multi-token acceptance (reused=" + std::to_string(r_rew.usage.reused_tokens) +
                  ")");

        // Wide-ring snapshot save & restore after a forced 7-token accepted round: restored session must emit the
        // exact same tokens AND identical HC-MTP drafts as an unrestored session at the same position.
        Session s_src(&eng), s_dst(&eng);
        require(s_src.init(&serr) && s_dst.init(&serr), serr);
        flyx_gen_params g{};
        g.temperature = 0.f;
        g.top_p = 1.f;
        require(api->set_oracle(s_src.seq(), oracle.data(), int32_t(oracle.size())) == 0, api->last_error());
        require(api->prefill(eng.prefill_plan(), s_src.seq(), prompt.data(), int32_t(prompt.size()), &g) == 0,
                api->last_error());
        flyx_round_result r0{}, r1{};
        require(api->read(s_src.seq(), &r0) == 0, api->last_error());
        require(api->launch(eng.round_plan(0), s_src.seq(), &g) == 0, api->last_error());
        require(api->read(s_src.seq(), &r1) == 0, api->last_error());
        require(r1.n_accepted == 7 && r1.n_tokens == 8, mname + " oracle round accepted 7 drafts");
        require(api->set_oracle(s_src.seq(), nullptr, 0) == 0, api->last_error());

        const int snap_pos = int(prompt.size()) + r1.n_tokens;
        require(api->checkpoint(s_src.seq(), 0) == snap_pos, api->last_error());
        uint64_t snap_n = 0;
        require(api->snapshot_bytes(s_src.seq(), 0, 0, &snap_n) == 0 && snap_n > 0, api->last_error());
        const uint64_t piece_bytes = std::max<uint64_t>(snap_n, 4096);
        std::vector<uint8_t> snap(size_t(piece_bytes), 0);
        void* ptr = snap.data();
        const flyx_host_pieces hp{&ptr, 1, 0, piece_bytes};
        require(api->snapshot_save(s_src.seq(), 0, 0, &hp, snap_n) == snap_pos, api->last_error());
        require(api->snapshot_load(s_dst.seq(), &hp, snap_n, r1.tokens[r1.n_tokens - 1]) == snap_pos, api->last_error());

        flyx_round_result rs{}, rd{};
        require(api->launch(eng.round_plan(0), s_src.seq(), &g) == 0, api->last_error());
        require(api->read(s_src.seq(), &rs) == 0, api->last_error());
        require(api->launch(eng.round_plan(0), s_dst.seq(), &g) == 0, api->last_error());
        require(api->read(s_dst.seq(), &rd) == 0, api->last_error());
        check(rs.n_tokens == rd.n_tokens && std::equal(rs.tokens, rs.tokens + rs.n_tokens, rd.tokens) &&
                  rs.n_drafts == rd.n_drafts && std::equal(rs.drafts, rs.drafts + rs.n_drafts, rd.drafts),
              mname + " wide-ring snapshot restore reproduces exact tokens and HC-MTP drafts");
      }
    }
  }
}

void test_vision(const std::string& dir, const std::string& backend, bool fused) {
  const std::string mmproj = dir + "/qwen4exp_mmproj.gguf";
  const std::string mmproj_bad = dir + "/qwen4exp_mmproj_bad.gguf";

  // Mismatched mmproj projection_dim must be rejected cleanly.
  {
    Engine bad;
    auto opt = base_opts(backend, fused);
    opt.mmproj_file = mmproj_bad;
    std::string err;
    check(!bad.load(dir + "/qwen4exp_parent.gguf", opt, &err) && err.find("projection_dim") != std::string::npos,
          "reject mmproj with mismatched projection_dim");
  }

  const auto img = make_test_ppm(64, 64, 0);
  const auto img2 = make_test_ppm(64, 64, 77);

  // Reference cpu_ref vision embeddings for CUDA cosine check.
  std::vector<float> ref_embeds;
  if (backend == "cuda") {
    Engine cpu;
    auto opt = base_opts("cpu_ref", true);
    opt.mmproj_file = mmproj;
    load_or_throw(cpu, dir + "/qwen4exp_parent.gguf", opt, "cpu_ref vision ref");
    make_multimodal_req(cpu, *img, 6, false, &ref_embeds);
  }

  for (bool parent : {false, true}) {
    const std::string model_path = dir + (parent ? "/qwen4exp_parent.gguf" : "/qwen4exp_coder.gguf");
    const std::string tag = parent ? "parent" : "coder";
    std::string err;

    auto opt = base_opts(backend, fused);
    opt.mmproj_file = mmproj;
    Engine plain;
    load_or_throw(plain, model_path, opt, tag + " vision load");
    check(plain.has_vision(), tag + " has_vision");
    check(plain.model().vision()->out_hidden() == 64, tag + " vision out_hidden");

    std::vector<float> embeds;
    const auto req_greedy = make_multimodal_req(plain, *img, 10, false, &embeds);
    const auto req_sampled = make_multimodal_req(plain, *img, 10, true);
    const auto req_other = make_multimodal_req(plain, *img2, 10, false);

    if (!ref_embeds.empty()) {
      double dot = 0, xx = 0, yy = 0, max_abs = 0;
      for (size_t i = 0; i < embeds.size(); ++i) {
        dot += double(embeds[i]) * double(ref_embeds[i]);
        xx += double(embeds[i]) * double(embeds[i]);
        yy += double(ref_embeds[i]) * double(ref_embeds[i]);
        max_abs = std::max(max_abs, std::abs(double(embeds[i]) - double(ref_embeds[i])));
      }
      const double cos_sim = dot / std::sqrt(xx * yy);
      check(cos_sim > 0.9999 && max_abs < 1e-2,
            tag + " CUDA vs cpu_ref vision embeddings (cos=" + std::to_string(cos_sim) +
                ", max_abs=" + std::to_string(max_abs) + ")");
    }

    const auto want_greedy = fresh_generate(plain, req_greedy);
    const auto want_sampled = fresh_generate(plain, req_sampled);
    const auto want_other = fresh_generate(plain, req_other);
    require(want_greedy.size() == 10 && want_sampled.size() == 10 && want_other.size() == 10, "vision token counts");

    // Chunk-size invariance and PLE tier invariance under multimodal prefill.
    for (int chunk : {1, 5}) {
      auto copt = opt;
      copt.prefill_chunk = chunk;
      Engine ce;
      load_or_throw(ce, model_path, copt, tag + " vision chunk=" + std::to_string(chunk));
      check(fresh_generate(ce, req_greedy) == want_greedy,
            tag + " vision chunk=" + std::to_string(chunk) + " matches chunk=32");
    }
    if (parent) {
      for (int tier : {FLYX_PLE_HOST, FLYX_PLE_DISK, FLYX_PLE_HYBRID}) {
        auto topt = opt;
        topt.ple_placement = tier;
        topt.ple_hot_bytes = 1024;
        Engine te;
        load_or_throw(te, model_path, topt, "parent vision PLE tier " + std::to_string(tier));
        check(fresh_generate(te, req_greedy) == want_greedy,
              "parent vision PLE tier " + std::to_string(tier) + " matches GPU tier");
      }
    }

    // Multimodal prefix-cache replay + image-hash invalidation.
    {
      Session reuse(&plain);
      require(reuse.init(&err), err);
      GenerateResult r0{}, r1{}, r2{};
      check(run_generate(plain, reuse, req_greedy, &r0) == want_greedy, tag + " vision reuse turn 0");
      const auto t1 = run_generate(plain, reuse, req_sampled, &r1);
      check(r1.usage.reused_tokens == int(req_sampled.prompt.size()) && t1 == want_sampled,
            tag + " multimodal prompt-end replay under new sampling");
      const auto t2 = run_generate(plain, reuse, req_other, &r2);
      check(r2.usage.reused_tokens < int(req_other.prompt.size()) && t2 == want_other,
            tag + " changed image hash invalidates multimodal prefix cache");
    }

    // Multimodal prompt + ALL speculative drafter families (Gate 4).
    struct MmDrafter {
      std::string name;
      std::string drafter;
      std::string file;
      bool trees = false;
    };
    const std::vector<MmDrafter> mm_drafters = {
        {"mtp_full", "mtp", dir + "/qwen4exp_mtp_full.gguf", false},
        {"mtp_shared", "mtp", dir + "/qwen4exp_mtp_shared.gguf", false},
        {"dflash2_gguf", "dflash2", dir + "/qwen4exp_dflash2.gguf", false},
        {"dspark_gguf", "dspark", dir + "/qwen4exp_dspark.gguf", false},
        {"dspine_hf", "dspine", dir + "/qwen4exp_dspine_hf", false},
        {"eagle4_tree", "eagle4", dir + "/qwen4exp_eagle4_hf", true},
    };
    for (const auto& md : mm_drafters) {
      auto dopt = opt;
      dopt.drafter = md.drafter;
      dopt.drafter_files = {md.file};
      dopt.draft_trees = md.trees;
      Engine eng;
      load_or_throw(eng, model_path, dopt, tag + " vision+" + md.name + " load");
      check(fresh_generate(eng, req_greedy) == want_greedy,
            tag + " vision+" + md.name + " greedy == plain (Gate 4)");
      check(fresh_generate(eng, req_sampled) == want_sampled,
            tag + " vision+" + md.name + " sampled == plain (Gate 4)");
    }
  }
}

// Gate and up stored apart on mapped expert pages (qwen4exp_wide: two layers of 32 experts, top 4, whose gate, up
// and down planes each pass the driver's 2 MiB mapping granularity, layer 0's up in Q4_0 beside a Q8_0 gate): at every
// split, with prompt passes staged or read in place, verification rounds gathered or not, and residency moved at
// quiescence, the tokens of full residency, greedy and sampled.  Off the mapped path (expert_direct=0) those layers
// keep every expert on the device, the CPU path's kernels taking only stacked gate|up.
void test_mapped_separate(const std::string& dir, bool fused) {
  const std::string path = dir + "/qwen4exp_wide.gguf";
  const std::string base = std::string(fused ? "head_cert=0" : "head_cert=0,fusion=0") + ",expert_profile=0";
  std::vector<int32_t> prompt;
  for (int i = 0; i < 45; ++i) prompt.push_back((i * 37 + 11) % 250);
  auto load = [&](Engine& e, const std::string& options) {
    EngineOptions opt;
    opt.backend = "cuda";
    opt.backend_options = base + options;
    opt.prefill_chunk = 32;
    opt.max_ctx = 128;
    load_or_throw(e, path, opt, "qwen4exp_wide" + options);
  };
  auto estimate = [&](Engine& e, const std::string& options) {
    const std::string all = base + options;
    flyx_open_options oo{};
    oo.options = all.c_str();
    flyx_load_estimate est{};
    require(e.api()->estimate_load && e.api()->estimate_load(&e.model().desc(), &oo, 8ull << 30, 16ull << 30, &est) == 0,
            "estimate_load (" + options + ")");
    return est;
  };
  auto weights = [](Engine& e) {
    flyx_memory_info info{};
    require(e.api()->memory(e.bmodel(), &info) == 0, "memory()");
    return info.weights;
  };
  const auto greedy = make_text_req(prompt, 24, false), sampled = make_text_req(prompt, 24, true);
  std::vector<int32_t> want, want_sampled;
  uint64_t full_weights = 0;
  {
    Engine full;
    load(full, "");
    want = fresh_generate(full, greedy);
    want_sampled = fresh_generate(full, sampled);
    full_weights = weights(full);
    const auto est = estimate(full, "");
    check(est.experts_per_layer == 32 && !est.cpu_experts,
          "the estimate counts the separately stored experts (" + std::to_string(est.experts_per_layer) + " a layer)");
  }
  // At up to 8 of 32 resident the cold experts' pages outweigh the prompt staging slots the split adds (two of 6 and
  // 4 MiB); at 16 and 24 they come to about as much.
  for (const auto& [split, smaller] : std::vector<std::pair<std::string, bool>>{
           {",gpu_experts=0", true}, {",gpu_experts=8", true}, {",gpu_experts=16,expert_prefill_min=2", false},
           {",gpu_experts=24,expert_gather=0", false}, {",gpu_experts=4,expert_overlap=0", true}}) {
    Engine e;
    load(e, split);
    const auto est = estimate(e, split);
    check(est.experts_per_layer == 32 && !est.cpu_experts, "mapped pages, not the CPU path (" + split + ")");
    if (smaller) check(weights(e) < full_weights, "cold experts leave the device (" + split + ")");
    check(fresh_generate(e, greedy) == want, "full residency's greedy tokens (" + split + ")");
    check(fresh_generate(e, sampled) == want_sampled, "full residency's sampled tokens (" + split + ")");
    // Given-draft chain and tree rounds of 3 to 15 rows, accepted and rejected, against this engine's plain rounds
    // (check_rounds prefills its prompt in one call: one prefill chunk of it).
    check_rounds(e, std::vector<int32_t>(prompt.begin(), prompt.begin() + 24), false, nullptr);
  }
  {  // residency moved at quiescence: every count, full residency's tokens; a count and back, the bytes exactly.  At
     // 16 a layer's Q8_0 gate and down keep a page each (2 MiB of their 4.5 MB), its Q4_0 up none.
    Engine e;
    load(e, ",gpu_experts=16");
    const auto* api = e.api();
    require(api->set_expert_residency, "the CUDA backend moves mapped residency (set_expert_residency)");
    const uint64_t at_load = weights(e);
    int from = 16;
    for (int n : {0, 32, 8, 16}) {
      const uint64_t before = weights(e);
      flyx_residency_cost cost{};
      const int rc = api->set_expert_residency(e.bmodel(), n, &cost);
      const int64_t moved = int64_t(weights(e)) - int64_t(before);
      check(rc == 0 && cost.pages > 0 && uint64_t(std::llabs(moved)) == cost.bytes && (n > from) == (moved > 0),
            "from " + std::to_string(from) + " to " + std::to_string(n) + " resident: rc " + std::to_string(rc) + ", " +
                std::to_string(cost.pages) + " pages, the device bytes moved by " + std::to_string(moved));
      check(fresh_generate(e, greedy) == want, std::to_string(n) + " of 32 resident: full residency's tokens");
      from = n;
    }
    check(weights(e) == at_load, "a count and back returns the load's device bytes exactly");
  }
  {  // off the mapped path: every expert of these layers stays on the device, full residency's tokens and bytes
    Engine e;
    const std::string cpu = ",gpu_experts=8,expert_direct=0";
    load(e, cpu);
    const auto est = estimate(e, cpu);
    check(!est.cpu_experts && est.experts_per_layer == 0, "expert_direct=0 leaves no cold expert to the CPU");
    check(weights(e) == full_weights, "expert_direct=0 keeps every separately stored expert on the device");
    check(fresh_generate(e, greedy) == want, "expert_direct=0: full residency's tokens");
  }
}
}  // namespace
int main(int argc, char** argv) {
  if (argc < 2 || argc > 4) return 2;
  const std::string backend = argc >= 3 ? argv[2] : "cpu_ref";
  if (argc == 4 && std::string(argv[3]) != "unfused") return 2;
  const bool fused = argc < 4;
  try {
    const std::string dir = argv[1];
    fixture(dir + "/qwen4exp_coder", false, backend, fused);
    fixture(dir + "/qwen4exp_parent", true, backend, fused);
    {  // the parent packed (flyx pack): its table read through the .flyx file in every placement, disk's too
      const std::filesystem::path pdir = std::filesystem::temp_directory_path() /
                                         ("flyx-qwen4exp-packed-" + backend + "-" + std::to_string(os::process_id()));
      std::filesystem::create_directories(pdir);
      const std::string packed = (pdir / "qwen4exp_parent.flyx").string();
      ModelFile gguf;
      std::string err;
      require(gguf.open(dir + "/qwen4exp_parent.gguf", &err) &&
                  modelfile::write_packed(gguf, {}, packed, &err),
              "the parent packed: " + err);
      fixture(dir + "/qwen4exp_parent", true, backend, fused, packed);
      std::error_code ignored;
      std::filesystem::remove_all(pdir, ignored);
    }
    fixture(dir + "/qwen4exp_mixed", true, backend, fused);
    // Separately stored gate and up in MXFP4: the prompt pass takes the 64-row kernel, and with moe_mmq=0 the 16-row.
    fixture(dir + "/qwen4exp_mmq", true, backend, fused);
    if (backend == "cuda") fixture(dir + "/qwen4exp_mmq", true, backend, fused, "", ",moe_mmq=0");
    test_drafters(dir, backend, fused);
    test_vision(dir, backend, fused);
    if (backend == "cuda") test_mapped_separate(dir, fused);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    return 1;
  }
  return flyx::test::finish("qwen4exp");
}
