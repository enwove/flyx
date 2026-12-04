// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include "backends/common/snapshot_format.h"
#include "core/exec/generation.h"
#include "core/exec/request.h"
#include "core/exec/scheduler.h"
#include "core/grammar/grammar.h"
#include "core/modelfile/readers.h"
#include "core/os/os.h"
#include "core/plan/joint_fit.h"
#include "core/plan/plans.h"
#include "core/session/session.h"
#include "models/qwen4exp/qwen4exp.h"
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
// trees: given-draft trees too (cpu_ref verifies them on a hyper-connected trunk only).
void check_rounds(Engine& engine, const std::vector<int32_t>& prompt, bool sampled,
                  std::vector<float>* decode_trace, bool trees = true) {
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
    if (tree && !trees) continue;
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

// `file`: the model file run (stem.gguf when empty), stem.json the logits it gives; `shards` beside it (--shard).
// parent: the model has PLE (and, unless index_states says otherwise, one QSA layer); trees: check_rounds';
// `extra`: more backend options.
void fixture(const std::string& stem, bool parent, const std::string& backend, bool fused,
             const std::string& file = "", const std::vector<std::string>& shards = {},
             const std::string& drafter = "", int index_states = -1, bool trees = true,
             const std::string& extra = "") {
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
      opt.backend_options =
          std::string(fused ? "head_cert=0,index_prec=fp32" : "head_cert=0,index_prec=fp32,fusion=0") + extra;
    opt.prefill_chunk = 32;
    opt.max_ctx = 128;
    opt.ple_placement = tier;
    opt.ple_hot_bytes = 1024;
    opt.shards = shards;
    opt.drafter = drafter;
    Engine engine;
    std::string err;
    require(engine.load(file.empty() ? stem + ".gguf" : file, opt, &err), err);
    const auto& desc = engine.model().desc();
    const auto states_of = [&](int kind) {
      return std::count_if(desc.states, desc.states + desc.n_states, [kind](const flyx_state& s) { return s.kind == kind; });
    };
    check(states_of(FLYX_STATE_PLE) == int(parent), "PLE state exists exactly when a table is present");
    check(states_of(FLYX_STATE_INDEXER) == (index_states < 0 ? int(parent) : index_states),
          "dense attention reserves no indexer state");
    check(engine.tokenizer().prefix().empty(), "a GGUF BOS ID alone adds no prefix");
    const int text_end = desc.vocab - 1;
    check(engine.model_file().eos_ids() == std::vector<int32_t>{text_end - 1, text_end}, "both named stop tokens");
    std::vector<float> decoded;
    check_rounds(engine, prompt, false, backend == "cuda" ? &decoded : nullptr, trees);
    check_rounds(engine, prompt, true, backend == "cuda" ? &decoded : nullptr, trees);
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

// The tapped drafter's (DFlash2's block, DSpine, EAGLE-4) taps of the layers before the last read the next layer's
// block input, as SGLang's Qwen4 capture trains them (RadixArk's DFlash2): a plain copy right after a layer's
// attention-side read (its MIX) and before its mixer, never the streams' mean.  Returns the taps that do.
int block_input_taps(const interfaces::Model& m, std::string* bad) {
  const flyx_model_desc& d = m.desc();
  const std::vector<flyx_node> prog = m.prefill_program();
  const auto run_of = [&](size_t j, int kind) {
    return j < prog.size() && prog[j].kind == FLYX_NODE_RUN && d.blocks[prog[j].block].kind == kind;
  };
  int taps = 0;
  for (size_t i = 0; i < prog.size(); ++i) {
    const flyx_node& n = prog[i];
    if (n.kind != FLYX_NODE_TAP || n.arg1 == FLYX_TAP_NORMED) continue;
    const int kind = d.blocks[n.block].kind;
    if (kind != FLYX_BLOCK_DFLASH2 && kind != FLYX_BLOCK_DSPINE && kind != FLYX_BLOCK_EAGLE4) continue;
    size_t first = i, last = i;  // the taps beside it
    while (first > 0 && prog[first - 1].kind == FLYX_NODE_TAP) --first;
    while (last + 1 < prog.size() && prog[last + 1].kind == FLYX_NODE_TAP) ++last;
    const bool after_read = first > 0 && run_of(first - 1, FLYX_BLOCK_HC) &&
                            d.blocks[prog[first - 1].block].hc.phase == FLYX_HC_MIX;
    const bool before_mixer = run_of(last + 1, FLYX_BLOCK_ATTN) || run_of(last + 1, FLYX_BLOCK_GDN);
    if (n.arg1 != 0 || !after_read || !before_mixer)
      *bad += " node " + std::to_string(i) + " (flag " + std::to_string(n.arg1) + ")";
    else
      ++taps;
  }
  return taps;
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
      if (dc.drafter == "dflash2" || dc.drafter == "dspine" || dc.drafter == "eagle4" || dc.name == "dspark_hf") {
        std::string bad;
        const int taps = block_input_taps(eng.model(), &bad);
        check(taps > 0 && bad.empty(), tag + "/" + dc.name + ": " + std::to_string(taps) +
                                           " taps read the next layer's block input" +
                                           (bad.empty() ? "" : ", not at" + bad));
      }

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

      // An adaptive MTP round beside a PLE table off the GPU verifies the checkpoint its policy rates best.  Where the
      // table is a store (disk, hybrid), host calls gather its rows, and no conditional graph body may hold one: the
      // round runs flat at the checkpoint the policy picks before any draft.  Before, such a round drafted and verified
      // the widest checkpoint every time (Qwen4-35B-A3B UD-IQ4_XS on an RTX 5070 Ti 16 GB under Windows, its table a
      // store: 16 rows a round for 2.2 tokens, 45 tok/s against plain's 124).  A policy whose lambda prices every draft
      // past the first checkpoint above what it can give stops there; one at 0, at the last.  Either way the tokens
      // are plain decoding's.
      if (backend == "cuda") {
        const auto want48 = fresh_generate(plain, make_text_req(prompt, 48, false));
        require(want48.size() == 48, "plain 48-token reference");
        for (int tier : {FLYX_PLE_HOST, FLYX_PLE_DISK, FLYX_PLE_HYBRID}) {
          auto opt = base_opts(backend, fused);
          opt.drafter = "mtp";
          opt.drafter_files = {dir + "/qwen4exp_mtp_full.gguf"};
          opt.ple_placement = tier;
          opt.ple_hot_bytes = 1024;
          opt.lookup = false;
          opt.lookup_given = true;
          opt.adaptive = true;
          opt.adaptive_given = true;
          Engine eng;
          const std::string what = "mtp adaptive beside PLE tier " + std::to_string(tier);
          load_or_throw(eng, model_path, opt, what);
          flyx_plan* ap = eng.adaptive_plan(0);
          require(ap && eng.adaptive_checkpoints().size() == 1 && eng.adaptive_checkpoints()[0].size() >= 2,
                  what + ": an adaptive plan");
          const std::vector<int> cps = eng.adaptive_checkpoints()[0];
          const auto* api = eng.api();
          for (const bool first : {true, false}) {
            flyx_stop_policy pol{};
            pol.enabled = 1;
            pol.n_buckets = int(cps.size());
            for (size_t b = 0; b < cps.size(); ++b) {
              pol.widths[b] = cps[b];
              pol.costs[b] = 1.f + float(b);
            }
            for (float& p : pol.p_pos) p = 0.9f;
            pol.lambda = first ? 1e6f : 0.f;
            Session s(&eng);
            std::string serr;
            require(s.init(&serr), serr);
            flyx_gen_params g{};
            g.temperature = 0.f;
            g.top_p = 1.f;
            require(api->prefill(eng.prefill_plan(), s.seq(), prompt.data(), int32_t(prompt.size()), &g) == 0,
                    api->last_error());
            flyx_round_result r{};
            require(api->read(s.seq(), &r) == 0, api->last_error());
            std::vector<int32_t> tokens(r.tokens, r.tokens + r.n_tokens);
            g.stop_policy = &pol;
            bool widths_ok = true;
            for (int k = 0; k < 3; ++k) {
              require(api->launch(ap, s.seq(), &g) == 0, api->last_error());
              require(api->read(s.seq(), &r) == 0, api->last_error());
              widths_ok = widths_ok && r.n_drafts == (first ? cps.front() : cps.back());
              tokens.insert(tokens.end(), r.tokens, r.tokens + r.n_tokens);
            }
            const std::string how = what + (first ? " stopped at its first checkpoint" : " run to its last");
            check(widths_ok, how + ": the drafts each round verified");
            const size_t n = std::min(tokens.size(), want48.size());
            check(n > 3 && std::equal(tokens.begin(), tokens.begin() + long(n), want48.begin()),
                  how + ": tokens == plain (Gate 4)");
          }
          check(fresh_generate(eng, make_text_req(prompt, 12, false)) == want_greedy &&
                    fresh_generate(eng, make_text_req(prompt, 12, true)) == want_sampled,
                what + ": greedy and sampled == plain (Gate 4)");
        }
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
      // EAGLE-4 and the DSpark GGUF both given: each keeps a sequence's one hidden ring, so a load drafts with the one
      // the caller names, and without a name (auto, all) it says to name one instead of asking for two rings.
      for (const std::string& mode : {"", "all", "eagle4", "dspark"}) {
        auto opt = base_opts(backend, fused);
        opt.drafter = mode;
        opt.drafter_files = {dir + "/qwen4exp_eagle4_hf", dir + "/qwen4exp_dspark.gguf"};
        Engine eng;
        std::string err;
        const bool loaded = eng.load(model_path, opt, &err);
        const std::string what = "EAGLE-4 beside the DSpark GGUF, drafter '" + mode + "'";
        if (mode.empty() || mode == "all") {
          check(!loaded && err.find("name one drafter") != std::string::npos, what + ": refused, naming both: " + err);
          continue;
        }
        check(loaded && eng.model().drafters() == 1 && std::string(eng.drafter()) == mode,
              what + ": loads and drafts with it (" + err + ")");
        if (loaded)
          check(fresh_generate(eng, make_text_req(prompt, 12, false)) == want_greedy, what + ": greedy == plain");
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
        if (backend == "cuda") opt15.backend_options += ",draft_weights=exact,index_prec=fp32";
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

// A backend whose vision encoder holds `room` patches (vision_room) and refuses, for memory, an encode of more than
// `refuse_above`, around cpu_ref's encoder.
struct VisionRoomMock {
  const flyx_backend_api* cpu = nullptr;
  int32_t room = INT32_MAX, refuse_above = INT32_MAX;
  int encodes = 0, refused = 0;
};
VisionRoomMock g_vroom;
flyx_backend_api g_vroom_api;
void (*g_vroom_refuse_hook)() = nullptr;  // run at each refusal: memory taken meanwhile

int vroom_room(flyx_plan*, int32_t* out_patches) {
  *out_patches = g_vroom.room;
  return 0;
}

int vroom_encode(flyx_plan* p, const flyx_vision_input* in, float* out, int32_t cap_rows, int32_t* out_rows) {
  ++g_vroom.encodes;
  if (in->n_patches > g_vroom.refuse_above) {
    ++g_vroom.refused;
    if (g_vroom_refuse_hook) g_vroom_refuse_hook();
    return FLYX_ERR_OOM;
  }
  return g_vroom.cpu->encode_vision(p, in, out, cap_rows, out_rows);
}

const flyx_backend_api* vroom_entry() { return &g_vroom_api; }

// An image takes no more patches than the encoder holds (vision_room), nor than an encode refused for memory leaves:
// it is encoded at fewer tokens, exactly as at a budget of those tokens, and the request is not refused.
void test_vision_room(const std::string& dir) {
  const std::string model_path = dir + "/qwen4exp_parent.gguf";
  auto opt = base_opts("cpu_ref", true);
  opt.mmproj_file = dir + "/qwen4exp_mmproj.gguf";
  Engine ref;
  load_or_throw(ref, model_path, opt, "vision room reference load");
  g_vroom.cpu = ref.api();
  g_vroom_api = *g_vroom.cpu;
  g_vroom_api.name = "test-vision-room";
  g_vroom_api.vision_room = vroom_room;
  g_vroom_api.encode_vision = vroom_encode;
  register_builtin_backend("test-vision-room", vroom_entry);
  auto room_opt = opt;
  room_opt.backend = "test-vision-room";
  Engine roomy;
  load_or_throw(roomy, model_path, room_opt, "vision room mock load");

  using Cached = std::shared_ptr<const vision::CachedVision>;
  auto encode = [](Engine& e, const interfaces::ImageInput& img, int budget) {
    Cached cv;
    std::string err;
    require(e.encode_image(img, budget, &cv, &err), "encode_image: " + err);
    return cv;
  };
  auto patches = [](const Cached& cv) {
    int64_t n = 0;
    for (size_t g = 0; g + 2 < cv->grid_thw.size(); g += 3)
      n += int64_t(cv->grid_thw[g]) * cv->grid_thw[g + 1] * cv->grid_thw[g + 2];
    return n;
  };
  auto same = [](const Cached& a, const Cached& b) {
    return a->n_embeds == b->n_embeds && a->tokens == b->tokens && a->grid_thw == b->grid_thw &&
           a->embeds.size() == b->embeds.size() &&
           std::memcmp(a->embeds.data(), b->embeds.data(), a->embeds.size() * sizeof(float)) == 0;
  };
  const int budget = 64;
  const auto img_full = make_test_ppm(256, 256, 3);
  const Cached full = encode(ref, *img_full, budget);
  const int64_t full_patches = patches(full);
  require(full->n_embeds > 16 && full_patches > full->n_embeds, "a 256x256 image takes more than 16 tokens");

  // Room for all its patches: as without a bound.
  g_vroom = {g_vroom.cpu, int32_t(full_patches), INT32_MAX, 0, 0};
  check(same(encode(roomy, *img_full, budget), full) && g_vroom.encodes == 1,
        "an image within the encoder's room is encoded as asked");

  // Room for a third: fewer tokens, the same as asking for them.
  const auto img_room = make_test_ppm(256, 256, 41);
  g_vroom = {g_vroom.cpu, int32_t(full_patches / 3), INT32_MAX, 0, 0};
  const Cached capped = encode(roomy, *img_room, budget);
  check(capped->n_embeds < full->n_embeds && patches(capped) <= full_patches / 3 && g_vroom.encodes == 1,
        "an image past the encoder's room is encoded at fewer tokens (" + std::to_string(capped->n_embeds) + " of " +
            std::to_string(full->n_embeds) + "), once");
  check(same(capped, encode(ref, *img_room, capped->n_embeds)),
        "the capped image is encoded as at a budget of its tokens");
  check(same(encode(roomy, *img_room, budget), capped) && g_vroom.encodes == 1,
        "the capped image is cached under the budget asked");
  check(capped->full_embeds == full->n_embeds && full->full_embeds == full->n_embeds,
        "a capped image records the tokens it takes uncapped");

  // Evicted from the cache and encoded again where the encoder holds every patch: the budget it got, not more, so a
  // conversation holding it keeps its tokens.  Another budget asked for the same image is its own.
  g_vroom = {g_vroom.cpu, int32_t(full_patches), INT32_MAX, 0, 0};
  roomy.drop_encoded_images_for_test();
  const Cached again = encode(roomy, *img_room, budget);
  check(same(again, capped) && again->full_embeds == full->n_embeds && g_vroom.encodes == 1,
        "an image capped before is encoded again, after the cache evicts it, at the tokens it got (" +
            std::to_string(again->n_embeds) + ")");
  check(encode(roomy, *img_room, budget - 8)->n_embeds > capped->n_embeds,
        "another budget for the capped image is not held to its grant");

  // Room said, the encode refused for memory all the same: measured again, and 7/8 of the patches refused at most
  // until one is not refused.  Refused only above the image's own patches less one, it loses one step, not half.
  const auto img_once = make_test_ppm(256, 256, 63);
  g_vroom = {g_vroom.cpu, INT32_MAX, int32_t(full_patches - 1), 0, 0};
  const Cached once = encode(roomy, *img_once, budget);
  check(g_vroom.refused == 1 && g_vroom.encodes == 2 && patches(once) < full_patches &&
            patches(once) > full_patches / 2,
        "an encode refused once for memory is encoded again at 7/8 of its patches at most, not half (" +
            std::to_string(patches(once)) + " of " + std::to_string(full_patches) + ")");
  check(same(once, encode(ref, *img_once, once->n_embeds)), "and as at a budget of its tokens");
  const auto img_refused = make_test_ppm(256, 256, 87);
  g_vroom = {g_vroom.cpu, INT32_MAX, int32_t(full_patches / 3), 0, 0};
  const Cached after = encode(roomy, *img_refused, budget);
  check(after->n_embeds < full->n_embeds && patches(after) <= full_patches / 3 && g_vroom.refused >= 1 &&
            g_vroom.encodes == g_vroom.refused + 1,
        "an encode refused for memory is encoded again at fewer tokens (" + std::to_string(after->n_embeds) +
            " after " + std::to_string(g_vroom.refused) + " refused)");
  check(same(after, encode(ref, *img_refused, after->n_embeds)),
        "the image encoded after a refusal is as at a budget of its tokens");
  // A room measured after the refusal that is below 7/8 of the patches refused is taken.
  const auto img_measured = make_test_ppm(256, 256, 101);
  g_vroom = {g_vroom.cpu, INT32_MAX, int32_t(full_patches - 1), 0, 0};
  g_vroom_refuse_hook = [] { g_vroom.room = g_vroom.refuse_above / 4; };
  const Cached measured = encode(roomy, *img_measured, budget);
  g_vroom_refuse_hook = nullptr;
  check(g_vroom.refused == 1 && patches(measured) <= (full_patches - 1) / 4,
        "an encode refused for memory takes the room measured after it (" + std::to_string(patches(measured)) +
            " patches)");

  // No room at all: one token, not a refused request.
  const auto img_none = make_test_ppm(256, 256, 129);
  g_vroom = {g_vroom.cpu, 0, INT32_MAX, 0, 0};
  const Cached one = encode(roomy, *img_none, budget);
  check(one->n_embeds == 1 && same(one, encode(ref, *img_none, 1)), "an encoder with no room encodes one token");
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
    // s->oracle lives in mapped host memory rather than GPU VRAM: on qwen4exp_wide (one dense KV layer,
    // nkv=1, hd=32, bf16 -> 128 B/pos, no QSA indexer), growing max_ctx from 4K to 1M with all KV on GPU
    // adds 128 MiB of KV to device bytes (2 MiB VMM aligned) and moves the ~4 MiB oracle buffer to host bytes.
    flyx_seq_layout l4{}, l1m{};
    l4.max_ctx = 4096;
    l4.device_positions = INT32_MAX;
    l1m.max_ctx = 1048576;
    l1m.device_positions = INT32_MAX;
    flyx_seq_size sz4{}, sz1m{};
    require(full.api()->seq_size(full.bmodel(), &l4, &sz4) == 0 &&
                full.api()->seq_size(full.bmodel(), &l1m, &sz1m) == 0,
            "seq_size (qwen4exp_wide, 4K vs 1M)");
    const uint64_t oracle_delta = (1048576ull - 4096ull) * sizeof(int32_t);
    const uint64_t kv_1m_aligned = 128ull << 20;
    check(sz1m.device >= sz4.device && (sz1m.device - sz4.device) <= kv_1m_aligned &&
              sz1m.host >= sz4.host + oracle_delta,
          "s->oracle in mapped host memory: 1M-4K device delta " +
              std::to_string(sz1m.device - sz4.device) + " B <= " + std::to_string(kv_1m_aligned) +
              " B, host delta " + std::to_string(sz1m.host - sz4.host) + " B >= " +
              std::to_string(oracle_delta) + " B");
    full_weights = weights(full);
    const auto est = estimate(full, "");
    check(est.experts_per_layer == 32 && !est.cpu_experts,
          "the estimate counts the separately stored experts (" + std::to_string(est.experts_per_layer) + " a layer)");
    // Non-NVFP4 Q8_0-down MoE GGUF (I=256, R=32 > 16): default moe_pairs_f16=auto stays off so prompt-pass logits
    // match moe_pairs_f16=0 (float32 pairs) bit for bit, while explicit moe_pairs_f16=1 rounds down pairs to binary16.
    auto pass_logits = [&](Engine& e) {
      Session s(&e);
      std::string err;
      require(s.init(&err), err);
      const auto* api = e.api();
      flyx_gen_params gen{};
      flyx_round_result res{};
      require(api->prefill(e.prefill_plan(), s.seq(), prompt.data(), 32, &gen) == 0, api->last_error());
      require(api->read(s.seq(), &res) == 0, api->last_error());
      std::vector<float> logits(e.model().desc().vocab);
      require(api->logits(s.seq(), 0, logits.data()) == 0, api->last_error());
      return logits;
    };
    const auto full_logits = pass_logits(full);
    Engine f32, f16;
    load(f32, ",moe_pairs_f16=0");
    load(f16, ",moe_pairs_f16=1");
    const auto f32_logits = pass_logits(f32);
    const auto f16_logits = pass_logits(f16);
    check(same_bits(full_logits, f32_logits),
          "qwen4exp_wide (Q8_0-down MoE): default moe_pairs_f16=auto == moe_pairs_f16=0 bit for bit");
    check(!same_bits(full_logits, f16_logits) && f16_logits.size() == full_logits.size(),
          "qwen4exp_wide (Q8_0-down MoE): explicit moe_pairs_f16=1 exercises binary16 down pairs");
  }
  // At up to 8 of 32 resident the cold experts' pages outweigh the prompt staging slots the split adds (two of 6 and
  // 4 MiB); at 16 and 24 they come to about as much.
  for (const auto& [split, smaller] : std::vector<std::pair<std::string, bool>>{
           {",gpu_experts=0", true}, {",gpu_experts=0,expert_adapt=0", true}, {",gpu_experts=8", true},
           {",gpu_experts=16,expert_prefill_min=2", false}, {",gpu_experts=24,expert_gather=0", false},
           {",gpu_experts=4,expert_overlap=0", true}}) {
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
     // 16 a layer's Q8_0 gate and down keep a page each (2 MiB of their 4.5 MB), and its Q4_0 up keeps its page too so
     // all 16 resident slots are complete across every plane.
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
  // Hybrid cold experts on qwen4exp_wide (layer 0: Q8_0 gate + Q4_0 up; layer 1: Q8_0 gate + Q8_0 up + Q8_0 down):
  // layer 1 takes hybrid=1 (and hybrid=2 under moe_situ=exact), matching full residency bit-for-bit.
  for (const std::string& hopt : std::vector<std::string>{
           ",gpu_experts=8,expert_hybrid=1,expert_hybrid_share=100",
           ",gpu_experts=0,expert_hybrid=1,expert_hybrid_share=100,expert_hybrid_wait_us=0",
           ",gpu_experts=8,expert_hybrid=2,expert_hybrid_share=100,moe_situ=exact"}) {
    Engine e;
    load(e, hopt);
    check(weights(e) < full_weights, "hybrid offloads separate gate/up (" + hopt + ")");
    if (hopt.find("moe_situ=exact") == std::string::npos) {
      check(fresh_generate(e, greedy) == want, "hybrid greedy tokens == full residency (" + hopt + ")");
      check(fresh_generate(e, sampled) == want_sampled, "hybrid sampled tokens == full residency (" + hopt + ")");
    }
    check_rounds(e, std::vector<int32_t>(prompt.begin(), prompt.begin() + 24), false, nullptr);
  }
  // CPU cold-expert path on qwen4exp_wide (mixed Q8_0+Q4_0 and Q8_0+Q8_0): cold experts actually offload,
  // AVX-512 == AVX2, and spec == plain (Gate 4).
  {
    std::vector<int32_t> cpu8_512;
    for (const std::string& copt : std::vector<std::string>{
             ",gpu_experts=8,expert_direct=0,expert_simd=512",
             ",gpu_experts=8,expert_direct=0,expert_simd=256",
             ",gpu_experts=8,expert_direct=0,expert_cpu_driver=0",
             ",gpu_experts=0,expert_direct=0"}) {
      Engine e;
      load(e, copt);
      const auto est = estimate(e, copt);
      check(est.experts_per_layer == 32 && est.cpu_experts > 0, "CPU path offloads separate gate/up (" + copt + ")");
      check(weights(e) < full_weights, "CPU path reduces device weights (" + copt + ")");
      const auto tok = fresh_generate(e, greedy);
      if (copt == ",gpu_experts=8,expert_direct=0,expert_simd=512") cpu8_512 = tok;
      if (copt == ",gpu_experts=8,expert_direct=0,expert_simd=256")
        check(tok == cpu8_512, "qwen4exp_wide CPU path: AVX-512 == AVX2");
      check_rounds(e, std::vector<int32_t>(prompt.begin(), prompt.begin() + 24), false, nullptr);
    }
  }
  // NVFP4 + Q8_0 separate gate/up (qwen4exp_nvfp4): resolves to q8x automatically, so full residency == mapped ==
  // hybrid=1 == hybrid=2 == CPU path (expert_cpu_order=gpu) bit-for-bit across splits and SIMD widths, and spec == plain.
  {
    const std::string nv_path = dir + "/qwen4exp_nvfp4.gguf";
    auto load_nv = [&](Engine& e, const std::string& options) {
      EngineOptions opt;
      opt.backend = "cuda";
      opt.backend_options = base + options;
      opt.prefill_chunk = 32;
      opt.max_ctx = 128;
      load_or_throw(e, nv_path, opt, "qwen4exp_nvfp4" + options);
    };
    auto est_nv = [&](Engine& e, const std::string& options) {
      const std::string all = base + options;
      flyx_open_options oo{};
      oo.options = all.c_str();
      flyx_load_estimate est{};
      require(e.api()->estimate_load && e.api()->estimate_load(&e.model().desc(), &oo, 8ull << 30, 16ull << 30, &est) == 0,
              "estimate_load nvfp4 (" + options + ")");
      return est;
    };
    std::vector<int32_t> nv_want, nv_want_sampled;
    uint64_t nv_full_weights = 0;
    {
      Engine full;
      load_nv(full, "");
      nv_want = fresh_generate(full, greedy);
      nv_want_sampled = fresh_generate(full, sampled);
      nv_full_weights = weights(full);
      const auto est = est_nv(full, "");
      check(est.experts_per_layer == 64 && !est.cpu_experts, "qwen4exp_nvfp4: 64 separate experts per layer");
    }
    for (const auto& [opt, smaller] : std::vector<std::pair<std::string, bool>>{
             {",gpu_experts=0,expert_path=mapped", true},
             {",gpu_experts=16,expert_path=mapped", true},
             {",gpu_experts=32,expert_path=mapped,expert_gather=0", false},
             {",gpu_experts=0,expert_hybrid=1,expert_hybrid_share=100", true},
             {",gpu_experts=32,expert_hybrid=1,expert_hybrid_share=100", false},
             {",gpu_experts=32,expert_hybrid=1,expert_hybrid_share=100,expert_hybrid_wait_us=0", false},
             {",gpu_experts=0,expert_hybrid=2,expert_hybrid_share=100", true},
             {",gpu_experts=32,expert_hybrid=2,expert_hybrid_share=100", false},
             {",gpu_experts=32,expert_hybrid=2,expert_hybrid_share=100,expert_hybrid_wait_us=0", false},
             {",gpu_experts=0,expert_direct=0,expert_cpu_planes=0,expert_simd=512", true},
             {",gpu_experts=0,expert_direct=0,expert_cpu_planes=1,expert_simd=512", true},
             {",gpu_experts=0,expert_direct=0,expert_cpu_planes=1,expert_simd=256", true},
             {",gpu_experts=16,expert_direct=0,expert_cpu_planes=0,expert_simd=512", true},
             {",gpu_experts=16,expert_direct=0,expert_cpu_planes=1,expert_simd=512", true},
             {",gpu_experts=32,expert_direct=0,expert_cpu_planes=1,expert_simd=512", true},
             {",gpu_experts=32,expert_direct=0,expert_cpu_planes=1,expert_simd=256", true},
             {",gpu_experts=16,expert_direct=0,expert_cpu_planes=1,expert_cpu_driver=0", true}}) {
      Engine e;
      load_nv(e, opt);
      const auto est = est_nv(e, opt);
      check(est.experts_per_layer == 64 && !est.cpu_experts, "qwen4exp_nvfp4 q8x gpu-identical (" + opt + ")");
      if (smaller) check(weights(e) < nv_full_weights, "qwen4exp_nvfp4 cold experts leave device (" + opt + ")");
      check(fresh_generate(e, greedy) == nv_want, "qwen4exp_nvfp4 q8x greedy == full residency (" + opt + ")");
      check(fresh_generate(e, sampled) == nv_want_sampled, "qwen4exp_nvfp4 q8x sampled == full residency (" + opt + ")");
      check_rounds(e, std::vector<int32_t>(prompt.begin(), prompt.begin() + 24), false, nullptr);
    }
    // Explicit ggml order on qwen4exp_nvfp4 CPU path: AVX-512 == AVX2 and spec == plain.
    std::vector<int32_t> ggml_512;
    for (const std::string& opt : std::vector<std::string>{
             ",gpu_experts=16,expert_direct=0,expert_cpu_order=ggml,expert_simd=512",
             ",gpu_experts=16,expert_direct=0,expert_cpu_order=ggml,expert_simd=256"}) {
      Engine e;
      load_nv(e, opt);
      const auto est = est_nv(e, opt);
      check(est.cpu_experts > 0, "qwen4exp_nvfp4 ggml order reports cpu_experts > 0 (" + opt + ")");
      const auto tok = fresh_generate(e, greedy);
      if (ggml_512.empty())
        ggml_512 = tok;
      else
        check(tok == ggml_512, "qwen4exp_nvfp4 CPU ggml order: AVX-512 == AVX2");
      check_rounds(e, std::vector<int32_t>(prompt.begin(), prompt.begin() + 24), false, nullptr);
    }
  }
}
// Every prompt position's logits, a row a pass, as `backend` gives them for `file` (and `shards` beside it).
std::vector<float> trace_of(const std::string& file, const std::vector<std::string>& shards, const std::string& backend,
                            bool fused, int tier, const std::vector<int32_t>& prompt, const std::string& extra = "",
                            uint64_t* weights = nullptr, flyx_load_estimate* out_est = nullptr) {
  EngineOptions opt = base_opts(backend, fused);
  if (!extra.empty()) opt.backend_options += "," + extra;
  opt.ple_placement = tier;
  opt.ple_hot_bytes = 1024;
  opt.shards = shards;
  Engine engine;
  load_or_throw(engine, file, opt, file);
  if (weights || out_est) {  // the device bytes the load keeps (memory().weights) and its load estimate
    flyx_memory_info info{};
    require(engine.api()->memory(engine.bmodel(), &info) == 0, "memory()");
    if (weights) *weights = info.weights;
    if (out_est) {
      flyx_device_info di{};
      flyx_open_options oo{};
      oo.max_ctx = opt.max_ctx;
      oo.options = opt.backend_options.c_str();
      oo.ple_placement = tier;
      oo.ple_hot_bytes = 1024;
      require(engine.api()->probe(&di) == 0 && engine.api()->estimate_load &&
                  engine.api()->estimate_load(&engine.model().desc(), &oo, di.mem_free, di.mem_total, out_est) == 0,
              "estimate_load()");
    }
  }
  Session session(&engine);
  std::string error;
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

std::string load_error(const std::string& file, const std::vector<std::string>& shards, const std::string& backend) {
  EngineOptions opt = base_opts(backend, true);
  opt.shards = shards;
  Engine engine;
  std::string err;
  return engine.load(file, opt, &err) ? std::string() : err;
}

// Qwen4-35B-A3B's shape (make_qwen4exp.py write_qwen4) as llama.cpp writes its GGUF: under its own architecture name
// (qwen4moe, read as qwen4exp) with the matrices that read one input merged, against Transformers in every PLE
// placement; the same weights under qwen4exp's name with them apart giving the same bits; the GDN gate's SiLU
// (output_gate_type); llama.cpp's PLE-less and PLE-only files (--shard) and a split whose table is a file of its own,
// the same bits as the whole file in every placement; and its MTP layer drafting what plain decoding gives (Gate 4).
void test_qwen4(const std::string& dir, const std::string& backend, bool fused) {
  const std::string moe = dir + "/qwen4_moe", table = dir + "/ple-qwen4_moe.gguf";
  const std::string split = dir + "/qwen4_split/qwen4_moe-00001-of-00003.gguf";
  const std::string partial = dir + "/qwen4_split_partial/qwen4_moe-00001-of-00003.gguf";
  {
    ModelFile f;
    std::string err;
    require(f.open(moe + ".gguf", &err), err);
    check(f.arch() == "qwen4moe" && f.tensor("blk.0.attn_qkv_gate.weight") && !f.tensor("blk.0.attn_qkv.weight") &&
              f.tensor("blk.4.hc_attn_down_inject.weight"),
          "the Qwen4 fixture is llama.cpp's layout: its architecture name, merged matrices (the MTP layer's too)");
  }
  fixture(moe, true, backend, fused, "", {}, "none");
  fixture(moe, true, backend, fused, dir + "/qwen4_exp.gguf", {}, "none");
  fixture(dir + "/qwen4_silu", true, backend, fused, "", {}, "none");
  fixture(dir + "/qwen4_yarn", true, backend, fused, "", {}, "none");
  fixture(dir + "/qwen4_yarn_notrunc", true, backend, fused, "", {}, "none");

  const auto prompt = nlohmann::json::parse(std::ifstream(moe + ".json")).at("prompt").get<std::vector<int32_t>>();
  const auto whole = trace_of(moe + ".gguf", {}, backend, fused, FLYX_PLE_GPU, prompt);
  const auto yarn_trunc = trace_of(dir + "/qwen4_yarn.gguf", {}, backend, fused, FLYX_PLE_GPU, prompt);
  const auto yarn_notrunc = trace_of(dir + "/qwen4_yarn_notrunc.gguf", {}, backend, fused, FLYX_PLE_GPU, prompt);
  check(!same_bits(yarn_trunc, whole),
        "YaRN scaling changes the logits relative to unscaled RoPE (" + backend + ")");
  check(!same_bits(yarn_notrunc, yarn_trunc),
        "rope.scaling.yarn_truncate=false changes the logits relative to truncated YaRN (" + backend + ")");
  check(same_bits(trace_of(dir + "/qwen4_exp.gguf", {}, backend, fused, FLYX_PLE_GPU, prompt), whole),
        "qwen4moe with merged matrices == qwen4exp with them apart, bit for bit (" + backend + ")");
  for (int tier : {FLYX_PLE_GPU, FLYX_PLE_HOST, FLYX_PLE_DISK, FLYX_PLE_HYBRID}) {
    const std::string at = " (" + backend + ", PLE placement " + std::to_string(tier) + ")";
    check(same_bits(trace_of(moe + "-no-ple.gguf", {table}, backend, fused, tier, prompt), whole),
          "the PLE-less file with the PLE-only one beside it (--shard) == the whole file" + at);
    check(same_bits(trace_of(split, {}, backend, fused, tier, prompt), whole),
          "the split, its table's file in it" + at);
    check(same_bits(trace_of(partial, {table}, backend, fused, tier, prompt), whole),
          "the split without its table's file, the table given (--shard)" + at);
    check(same_bits(trace_of(split, {table}, backend, fused, tier, prompt), whole),
          "the table given takes the place of the split's own" + at);
  }
  if (backend == "cpu_ref") {
    const std::string none = load_error(moe + "-no-ple.gguf", {}, backend);
    check(none.find("--shard") != std::string::npos, "the PLE-less file alone is refused, naming --shard: " + none);
    for (const auto& [file, why] : std::vector<std::pair<std::string, std::string>>{
             {"qwen4_bad_both", "also holds its parts apart"},
             {"qwen4_bad_rows", "rows"},
             {"qwen4_bad_rope", "rotary scaling"},
             {"qwen4_bad_yarn_factor", "YaRN requires"},
             {"qwen4_bad_gate", "ssm.output_gate_type"}}) {
      const std::string err = load_error(dir + "/" + file + ".gguf", {}, backend);
      check(err.find(why) != std::string::npos, file + " is refused: " + err);
    }
    const std::string again = load_error(moe + "-no-ple.gguf", {table, table}, backend);
    check(again.find("is in") != std::string::npos, "an extra file's tensor another extra file holds: " + again);
    const std::string twice_ple = load_error(moe + ".gguf", {table, table}, backend);
    check(twice_ple.find("is in") != std::string::npos,
          "a second extra PLE file overriding a built-in table is refused: " + twice_ple);
    {  // a split not named as one: its other files given in order
      const auto tmp =
          std::filesystem::temp_directory_path() / ("flyx-qwen4-split-" + std::to_string(os::process_id()));
      std::filesystem::create_directories(tmp);
      const std::string names[3] = {"a.gguf", "b.gguf", "c.gguf"};
      for (int i = 0; i < 3; ++i)
        std::filesystem::copy_file(dir + "/qwen4_split/qwen4_moe-0000" + std::to_string(i + 1) + "-of-00003.gguf",
                                   tmp / names[i], std::filesystem::copy_options::overwrite_existing);
      const std::string a = (tmp / names[0]).string(), b = (tmp / names[1]).string(), c = (tmp / names[2]).string();
      check(same_bits(trace_of(a, {b, c}, backend, fused, FLYX_PLE_GPU, prompt), whole),
            "a split not named as one, its other files given in order");
      const std::string few = load_error(a, {b}, backend);
      check(few.find("in order (--shard)") != std::string::npos, "... and refused with one of them missing: " + few);
      std::error_code ignored;
      std::filesystem::remove_all(tmp, ignored);
    }
    {  // the server's scheduler opens the model file itself, with the files given beside it
      EngineOptions eo = base_opts(backend, fused);
      SchedulerOptions so;
      so.max_sessions = 1;
      std::string err;
      eo.shards = {table};
      Scheduler with(partial, eo, so);
      check(with.ok(&err), "a scheduler opens the split without its table's file, the table given: " + err);
      eo.shards.clear();
      Scheduler without(partial, eo, so);
      check(!without.ok(&err) && err.find("missing split GGUF shard 3 of 3") != std::string::npos,
            "... and without it is refused: " + err);
    }
    const std::string missing = load_error(partial, {}, backend);
    check(missing.find("missing split GGUF shard 3 of 3") != std::string::npos,
          "a split's missing file without the table beside it is refused: " + missing);
    const std::string twice = load_error(moe + ".gguf", {moe + "-no-ple.gguf"}, backend);
    check(twice.find("is in") != std::string::npos, "an extra file of tensors the model has is refused: " + twice);
    const std::string moved = std::filesystem::path(split).filename().string();
    check(load_error(dir + "/qwen4_split_partial/" + moved, {dir + "/qwen4_split/qwen4_moe-00003-of-00003.gguf"},
                     backend)
              .empty(),
          "a split's file given from another directory is that file");
  }

  // Gate 4: the file's MTP layer drafts what plain decoding gives, greedy and sampled.
  auto opt = base_opts(backend, fused);
  Engine plain;
  load_or_throw(plain, moe + ".gguf", opt, "qwen4 plain");
  const auto want_greedy = fresh_generate(plain, make_text_req(prompt, 12, false));
  const auto want_sampled = fresh_generate(plain, make_text_req(prompt, 12, true));
  opt.drafter = "mtp";
  Engine mtp;
  load_or_throw(mtp, moe + ".gguf", opt, "qwen4 mtp");
  check(mtp.model().drafters() == 1, "the Qwen4 file's MTP layer drafts");
  check(fresh_generate(mtp, make_text_req(prompt, 12, false)) == want_greedy, "qwen4 MTP greedy == plain (Gate 4)");
  check(fresh_generate(mtp, make_text_req(prompt, 12, true)) == want_sampled, "qwen4 MTP sampled == plain (Gate 4)");
  // The target without its MTP layer (qwen4moe) beside that layer in a file under qwen4exp's name: one model.
  opt.drafter_files = {dir + "/mtp-qwen4_moe.gguf"};
  Engine beside;
  load_or_throw(beside, moe + "-no-mtp.gguf", opt, "qwen4 mtp beside");
  check(beside.model().drafters() == 1, "an MTP layer's qwen4exp file drafts beside a qwen4moe target");
  check(fresh_generate(beside, make_text_req(prompt, 12, false)) == want_greedy &&
            fresh_generate(beside, make_text_req(prompt, 12, true)) == want_sampled,
        "... the tokens plain decoding gives (Gate 4)");

  // Gate 4 with YaRN enabled on both target attention/QSA and MTP attention.
  {
    Engine yplain, ymtp;
    auto yopt = base_opts(backend, fused);
    load_or_throw(yplain, dir + "/qwen4_yarn.gguf", yopt, "qwen4_yarn plain");
    const auto ywant_g = fresh_generate(yplain, make_text_req(prompt, 12, false));
    const auto ywant_s = fresh_generate(yplain, make_text_req(prompt, 12, true));
    yopt.drafter = "mtp";
    load_or_throw(ymtp, dir + "/qwen4_yarn.gguf", yopt, "qwen4_yarn mtp");
    check(ymtp.model().drafters() == 1, "qwen4_yarn MTP layer drafts");
    check(fresh_generate(ymtp, make_text_req(prompt, 12, false)) == ywant_g,
          "qwen4_yarn MTP greedy == plain (Gate 4)");
    check(fresh_generate(ymtp, make_text_req(prompt, 12, true)) == ywant_s,
          "qwen4_yarn MTP sampled == plain (Gate 4)");
  }

  // GGML blocks: the merged matrices' rows as views of Q8_0 blocks, the bits of the separate ones'.
  check(same_bits(trace_of(dir + "/qwen4_q8.gguf", {}, backend, fused, FLYX_PLE_GPU, prompt),
                  trace_of(dir + "/qwen4_q8_exp.gguf", {}, backend, fused, FLYX_PLE_GPU, prompt)),
        "Q8_0 merged matrices == Q8_0 parts, bit for bit (" + backend + ")");

  // The offload paths over the merged matrices' views.  gpu_layers=1 streams the attention and GDN layers past the
  // first through VRAM, including the GDN layers' qkv|gate and beta|alpha views and HC down|inject views, keeping
  // the whole model's bits.  gpu_experts=2 asks experts off the device;
  // when the fixture's small expert planes (<= 64 KiB) are below the driver's VMM mapping granularity they fall back
  // to the CPU cold-expert path (est.gather_row_bytes == 0, est.cpu_experts != 0, logits match within CPU-order
  // tolerance), whereas on a driver with granularity <= plane size they map directly (est.gather_row_bytes > 0,
  // est.cpu_experts == 0, exact bits).
  if (backend == "cuda")
    for (const std::string& file : {moe + ".gguf", dir + "/qwen4_q8.gguf"}) {
      uint64_t whole = 0;
      flyx_load_estimate whole_est{};
      const auto at = trace_of(file, {}, backend, fused, FLYX_PLE_GPU, prompt, "", &whole, &whole_est);
      check(whole >= whole_est.weights_bytes && whole - whole_est.weights_bytes < (1ull << 20),
            file + ": resident weight bytes " + std::to_string(whole) + " match estimate " +
                std::to_string(whole_est.weights_bytes));
      for (const auto& [place, expert_offload] : std::vector<std::pair<std::string, bool>>{
               {"gpu_layers=1", false}, {"gpu_experts=2", true}, {"gpu_layers=1,gpu_experts=2", true}}) {
        uint64_t weights = 0;
        flyx_load_estimate est{};
        const auto got = trace_of(file, {}, backend, fused, FLYX_PLE_GPU, prompt, place, &weights, &est);
        const bool mapped_planes = expert_offload && est.gather_row_bytes > 0;
        if (!expert_offload || mapped_planes) {
          check(same_bits(got, at) && est.cpu_experts == 0, file + " with " + place + ": the whole model's bits");
        } else {
          double max_diff = 0.0;
          require(got.size() == at.size(), file + " with " + place + ": trace size");
          for (size_t i = 0; i < got.size(); ++i) {
            require(std::isfinite(got[i]), file + " with " + place + ": finite logits");
            max_diff = std::max(max_diff, std::abs(double(got[i]) - double(at[i])));
          }
          check(max_diff < 0.05 && est.cpu_experts != 0,
                file + " with " + place + ": CPU cold-expert offload max diff " + std::to_string(max_diff));
        }
        const uint64_t offloaded = est.offload_pinned_bytes + est.offload_pageable_bytes;
        check(weights >= est.weights_bytes && weights - est.weights_bytes < (1ull << 20) && offloaded > 0,
              file + " with " + place + ": the device keeps " + std::to_string(weights) +
                  " weight bytes against the whole model's " + std::to_string(whole) + " (estimated " +
                  std::to_string(est.weights_bytes) + ", host offload " + std::to_string(offloaded) + ")");
      }
    }
  if (backend == "cuda") {
    // End-to-end Q8_0 hyper-connections dispatch (hc_quant=1 -> hc_down_silu_q8 + hc_up_mix_q8):
    // fused matches unfused tightly and Gate 4 holds for MTP greedy and sampled decoding.
    const auto q_fused = trace_of(moe + ".gguf", {}, backend, true, FLYX_PLE_GPU, prompt, "hc_quant=1");
    const auto q_unfused = trace_of(moe + ".gguf", {}, backend, false, FLYX_PLE_GPU, prompt, "hc_quant=1");
    double max_fu = 0.0;
    for (size_t i = 0; i < q_fused.size(); ++i) {
      require(std::isfinite(q_fused[i]) && std::isfinite(q_unfused[i]), "hc_quant=1 logits finite");
      max_fu = std::max(max_fu, std::abs(double(q_fused[i]) - double(q_unfused[i])));
    }
    check(max_fu < 1e-2, "hc_quant=1 fused vs unfused max diff " + std::to_string(max_fu));
    EngineOptions hopt = base_opts(backend, fused);
    if (!hopt.backend_options.empty()) hopt.backend_options += ',';
    hopt.backend_options += "hc_quant=1";
    Engine hplain;
    load_or_throw(hplain, moe + ".gguf", hopt, "qwen4 hc_quant=1 plain");
    const auto h_greedy = fresh_generate(hplain, make_text_req(prompt, 12, false));
    const auto h_sampled = fresh_generate(hplain, make_text_req(prompt, 12, true));
    hopt.drafter = "mtp";
    Engine hmtp;
    load_or_throw(hmtp, moe + ".gguf", hopt, "qwen4 hc_quant=1 mtp");
    check(fresh_generate(hmtp, make_text_req(prompt, 12, false)) == h_greedy,
          "qwen4 hc_quant=1 MTP greedy == plain (Gate 4)");
    check(fresh_generate(hmtp, make_text_req(prompt, 12, true)) == h_sampled,
          "qwen4 hc_quant=1 MTP sampled == plain (Gate 4)");
  }
}

// The Qwen4 sizes' networks (make_qwen4exp.py write_qwen4_family), each under a name a converter gives it, against
// Transformers (its dense FFN a Qwen4ExpTextMLP) or, without hyper-connections, the float64 reference: Qwen4-4B's
// (dense FFN as hyper-connections' body, tied embeddings, QSA, gated delta nets, PLE), Qwen4-27B's (dense, untied,
// an MTP layer of a dense FFN), Qwen4-35B-A3B's (256 routed experts, 8 kept, a shared one, PLE, an MTP layer), a
// dense model of one residual stream (QSA, gated delta nets, a plain MTP layer, tied) and one of attention alone; the
// description each reads as; gate and up as one matrix giving the same bits; every MTP layer drafting what plain
// decoding gives (Gate 4); routing without normalized weights (expert_weights_norm); and the files a load refuses.
void test_qwen4_family(const std::string& dir, const std::string& backend, bool fused) {
  struct Size {
    const char* stem;
    const char* arch;
    bool hc, ple, tied, mtp;
    int experts;  // 0: a dense FFN
    int index_states;
    const char* variant;
  };
  const Size sizes[] = {
      {"qwen4_4b", "qwen4", true, true, true, false, 0, 1, nullptr},
      {"qwen4_27b", "qwen4dense", true, false, false, true, 0, 1, "gate_up"},
      {"qwen4_35b", "qwen4_moe", true, true, false, true, 256, 1, "gate_up_exps"},
      {"qwen4_plain", "qwen4_dense", false, false, true, true, 0, 1, nullptr},
      {"qwen4_attn", "qwen4", false, false, false, false, 0, 0, nullptr},
      {"qwen4_plain_moe", "qwen4moe", false, false, false, false, 16, 0, nullptr},
      {"qwen4_unnormed", "qwen4moe", true, false, false, false, 16, 1, nullptr},
      {"qwen4_recurrent", "qwen4", true, true, false, false, 0, 1, nullptr},
      {"qwen4_idx16", "qwen4", true, false, false, false, 0, 1, nullptr},
  };
  for (const Size& z : sizes) {
    const std::string stem = dir + "/" + z.stem, tag = std::string(z.stem) + " (" + backend + ")";
    {
      ModelFile f;
      std::string err;
      require(f.open(stem + ".gguf", &err), err);
      check(f.arch() == z.arch && bool(f.tensor("output.weight")) == !z.tied &&
                bool(f.tensor("blk.0.ffn_gate_inp.weight")) == (z.experts > 0) &&
                bool(f.tensor("blk.0.ffn_gate.weight")) == (z.experts == 0) &&
                bool(f.tensor("output_hc_down.weight")) == z.hc,
            tag + ": the fixture's architecture name and layout");
      if (std::string_view(z.stem) == "qwen4_35b") {
        const flyx_tensor_view* sr0 = f.tensor("blk.0.ffn_gate_inp_shexp.weight");
        const flyx_tensor_view* sr_mtp = f.tensor("blk.4.ffn_gate_inp_shexp.weight");
        check(sr0 && sr0->ndim == 2 && sr0->shape[0] == 1 && sr_mtp && sr_mtp->ndim == 2 && sr_mtp->shape[0] == 1,
              tag + ": fixture writes 2D [1, H] ffn_gate_inp_shexp.weight on decoder and MTP blocks");
      } else if (std::string_view(z.stem) == "qwen4_plain_moe") {
        const flyx_tensor_view* sr0 = f.tensor("blk.0.ffn_gate_inp_shexp.weight");
        check(sr0 && sr0->ndim == 1, tag + ": fixture writes 1D [H] ffn_gate_inp_shexp.weight");
      }
    }
    fixture(stem, z.ple, backend, fused, "", {}, "none", z.index_states, z.hc || backend == "cuda");

    EngineOptions opt = base_opts(backend, fused);
    Engine plain;
    load_or_throw(plain, stem + ".gguf", opt, tag);
    const flyx_model_desc& d = plain.model().desc();
    int hc = 0, mlp = 0, bodies = 0, moe = 0, head = -1, embed = -1;
    for (int i = 0; i < d.n_blocks; ++i) {
      const flyx_block& b = d.blocks[i];
      hc += b.kind == FLYX_BLOCK_HC;
      mlp += b.kind == FLYX_BLOCK_MLP;
      bodies += b.kind == FLYX_BLOCK_MLP && b.mlp.body_only && b.mlp.norm.w < 0;
      moe += b.kind == FLYX_BLOCK_MOE && b.moe.body_only == int(z.hc) && b.moe.n_experts == z.experts &&
             b.moe.top_k == 8 && b.moe.norm_weights == int(std::string(z.stem) != "qwen4_unnormed");
      if (b.kind == FLYX_BLOCK_HEAD && head < 0) head = i;
      if (b.kind == FLYX_BLOCK_EMBED && embed < 0) embed = i;
    }
    const int layers = 4;
    check(hc == (z.hc ? 2 + 4 * layers : 0), tag + ": hyper-connections exactly when the file has them");
    check(z.experts ? moe == layers && mlp == 0 : mlp == layers && bodies == (z.hc ? layers : 0),
          tag + ": routed experts or a dense MLP, a body inside hyper-connections (MLP body_only, ABI 61)");
    check(head >= 0 && embed >= 0 &&
              (d.blocks[head].head.w == d.blocks[embed].embed.table) == z.tied &&
              (d.blocks[head].head.norm.w >= 0) == !z.hc,
          tag + ": the head reads the embedding's table exactly when tied, its norm output_norm without HC");

    const auto prompt = nlohmann::json::parse(std::ifstream(stem + ".json")).at("prompt").get<std::vector<int32_t>>();
    if (z.variant)
      check(same_bits(trace_of(stem + "_" + z.variant + ".gguf", {}, backend, fused, FLYX_PLE_GPU, prompt),
                      trace_of(stem + ".gguf", {}, backend, fused, FLYX_PLE_GPU, prompt)),
            tag + ": gate and up as one matrix (" + z.variant + ") == apart, bit for bit");
    if (backend == "cuda" && std::string_view(z.stem) == "qwen4_27b") {
      const auto req = make_text_req(prompt, 12, false);
      auto resident_opts = opt;
      resident_opts.backend_options += ",qsa_host=0";
      Engine resident;
      load_or_throw(resident, stem + ".gguf", resident_opts, tag + " resident");
      Engine streamed;
      auto stream_opts = resident_opts;
      stream_opts.gpu_layers = 0;
      load_or_throw(streamed, stem + ".gguf", stream_opts, tag + " gpu_layers=0");
      check(fresh_generate(streamed, req) == fresh_generate(resident, req),
            tag + ": streaming HC and QSA projections preserves greedy tokens");
    }
    if (z.mtp) {  // Gate 4: the file's MTP layer drafts what plain decoding gives
      const auto want_greedy = fresh_generate(plain, make_text_req(prompt, 12, false));
      const auto want_sampled = fresh_generate(plain, make_text_req(prompt, 12, true));
      opt.drafter = "mtp";
      Engine mtp;
      load_or_throw(mtp, stem + ".gguf", opt, tag + " mtp");
      check(mtp.model().drafters() == 1, tag + ": the file's MTP layer drafts");
      check(fresh_generate(mtp, make_text_req(prompt, 12, false)) == want_greedy, tag + ": MTP greedy == plain");
      check(fresh_generate(mtp, make_text_req(prompt, 12, true)) == want_sampled, tag + ": MTP sampled == plain");
    }
    if (std::string_view(z.stem) == "qwen4_plain") {
      // Its MTP layer in a file of its own beside its trunk, with an embedding and an output head of its own: a head
      // with no norm (models/qwen4exp), whose rows the MTP layer reads as they are, as the reference reads them.
      Engine trunk, own;
      load_or_throw(trunk, stem + "-no-mtp.gguf", base_opts(backend, fused), tag + " trunk");
      auto own_opt = base_opts(backend, fused);
      own_opt.drafter = "mtp";
      own_opt.drafter_files = {dir + "/mtp-qwen4_plain-own-head.gguf"};
      load_or_throw(own, stem + "-no-mtp.gguf", own_opt, tag + " + an MTP file with its own head");
      const flyx_model_desc& od = own.model().desc();
      bool normless = false;
      for (int i = 0; i < od.n_blocks; ++i)
        if (od.blocks[i].kind == FLYX_BLOCK_MTP) normless = od.blocks[od.blocks[i].mtp.head].head.norm.w < 0;
      check(own.model().drafters() == 1 && normless, tag + ": the MTP file's own head, without a norm, drafts");
      for (const bool sampled : {false, true})
        check(fresh_generate(own, make_text_req(prompt, 12, sampled)) ==
                  fresh_generate(trunk, make_text_req(prompt, 12, sampled)),
              tag + ": an MTP file with its own head, " + (sampled ? "sampled" : "greedy") + " == plain (Gate 4)");
    }
  }
  if (backend == "cpu_ref") {
    for (const auto& [file, why] : std::vector<std::pair<std::string, std::string>>{
             {"qwen4_bad_ple", "without hyper-connections"},
             {"qwen4_bad_norms", "which norms the FFN's input"},
             {"qwen4_bad_experts", "routed experts in a file without expert_count"},
             {"qwen4_bad_dense_no_ffn", "feed_forward_length"},
             {"qwen4_bad_shexp_gate", "shape 2x64, the config says 64"}}) {
      const std::string err = load_error(dir + "/" + file + ".gguf", {}, backend);
      check(err.find(why) != std::string::npos, file + " is refused: " + err);
      if (file == "qwen4_bad_experts" || file == "qwen4_bad_dense_no_ffn")
        check(err.find("'qwen4' is read as qwen4exp") != std::string::npos,
              file + " explains the architecture alias: " + err);
    }
    fixture(dir + "/qwen4_bad_hc_rank", false, backend, fused, "", {}, "none", 1, true);
  } else {
    const std::string err = load_error(dir + "/qwen4_bad_hc_rank.gguf", {}, backend);
    check(err.find("multiples of 8") != std::string::npos,
          "CUDA refuses hyper-connection rank not a multiple of 8 cleanly: " + err);
  }
}

// A prompt across the boundary of a QSA layer's rows that attend to every position before them (qwen4_wide: 16 groups
// kept, positions 0 to 66 dense, interval=2 so layer 1's QSA outputs feed layer 2's GDN+PLE, layer 3's QSA, and the
// loaded MTP draft head) in passes laid out two ways, every one longer than a round's rows: fresh (64 + 56 rows: 3
// dense rows in the second pass) and resumed at 32 (32 + 64 + 24: 35 dense rows in the second).  A row's result does
// not depend on its pass (numerics.md: K): the same state byte for byte, the same last logits, those against
// Transformers, and MTP drafting matches plain decoding (Gate 4).
// On CUDA, the QSA K/V in host memory must also reproduce full residency's state and logits.
void test_qwen4_passes(const std::string& dir, const std::string& backend, bool fused) {
  const auto golden = nlohmann::json::parse(std::ifstream(dir + "/qwen4_wide.json"));
  const auto prompt = golden.at("prompt").get<std::vector<int32_t>>();
  const auto wanted = golden.at("logits").back().get<std::vector<double>>();
  EngineOptions opt = base_opts(backend, fused);
  opt.max_ctx = 256;
  opt.prefill_chunk = 64;
  if (backend == "cuda") opt.backend_options += ",qsa_host=0";
  Engine plain, engine, hosted;
  load_or_throw(plain, dir + "/qwen4_wide.gguf", opt, "qwen4_wide plain");
  opt.drafter = "mtp";
  load_or_throw(engine, dir + "/qwen4_wide.gguf", opt, "qwen4_wide mtp");
  check(engine.model().drafters() == 1, "qwen4_wide loads its MTP draft head");
  const auto* api = engine.api();
  const int vocab = engine.model().desc().vocab;
  auto state_of = [&](Engine& engine, const std::vector<int>& passes, std::vector<float>* last) {
    Session s(&engine);
    std::string err;
    require(s.init(&err), err);
    flyx_gen_params gen{};
    int at = 0;
    for (int n : passes) {
      require(api->prefill(engine.prefill_plan(), s.seq(), prompt.data() + at, n, &gen) == 0, api->last_error());
      flyx_round_result r{};
      require(api->read(s.seq(), &r) == 0, api->last_error());
      at += n;
    }
    require(at == int(prompt.size()), "the passes cover the prompt");
    last->resize(size_t(vocab));
    require(api->logits(s.seq(), backend == "cuda" ? 0 : passes.back() - 1, last->data()) == 0, api->last_error());
    require(api->checkpoint(s.seq(), 0) == at, "checkpoint at the prompt's end");
    uint64_t bytes = 0;
    require(api->snapshot_bytes(s.seq(), 0, 0, &bytes) == 0, api->last_error());
    std::vector<uint8_t> out(static_cast<size_t>(bytes));
    void* data = out.data();
    const flyx_host_pieces pieces{&data, 1, 0, std::max<uint64_t>(4096, bytes)};
    require(api->snapshot_save(s.seq(), 0, 0, &pieces, bytes) == at, api->last_error());
    return out;
  };
  auto state = [&](const std::vector<int>& passes, std::vector<float>* last) { return state_of(engine, passes, last); };
  std::vector<float> fresh_last, resumed_last;
  const auto fresh = state({64, 56}, &fresh_last), resumed = state({32, 64, 24}, &resumed_last);
  check(fresh == resumed, "a prompt's state across the dense/QSA boundary does not depend on its passes (" + backend +
                              ")");
  check(same_bits(fresh_last, resumed_last), "... nor its last logits");
  if (backend == "cuda") {
    // An FP8 cache of a shape the causal kernels do not take (attention=head takes none): every row through the
    // indexed path, in any pass, the same state across the two layouts.  The MTP draft block uses dense attention
    // without a QSA indexer (index_state < 0), so attention=head with FP8 K/V applies to QSA layers only.
    EngineOptions head = opt;
    head.drafter = "none";
    head.kv = FLYX_KV_FP8;
    head.backend_options += ",attention=head";
    Engine any_shape;
    load_or_throw(any_shape, dir + "/qwen4_wide.gguf", head, "qwen4_wide, FP8 K/V, attention=head");
    std::vector<float> a_last, b_last;
    const auto a = state_of(any_shape, {64, 56}, &a_last), b = state_of(any_shape, {32, 64, 24}, &b_last);
    check(a == b && same_bits(a_last, b_last),
          "FP8 K/V the causal kernels do not take: a prompt's state does not depend on its passes");
    EngineOptions host_opts = opt;
    host_opts.backend_options = base_opts(backend, fused).backend_options + ",qsa_host=1,qsa_window=4,qsa_host_store=exact";
    load_or_throw(hosted, dir + "/qwen4_wide.gguf", host_opts, "qwen4_wide, K/V in host memory");
    for (const auto& passes : std::vector<std::vector<int>>{{64, 56}, {32, 64, 24}}) {
      std::vector<float> last;
      const auto host = state_of(hosted, passes, &last);
      check(host == fresh && same_bits(last, fresh_last),
            "the K/V in host memory: full residency's state byte for byte, its last logits (" +
                std::to_string(passes.size()) + " passes)");
    }
  }
  double maximum = 0;
  for (int j = 0; j < vocab; ++j)
    maximum = std::max(maximum, std::abs(double(fresh_last[size_t(j)]) - wanted[size_t(j)]));
  std::printf("qwen4_wide last logits max absolute error %.8g\n", maximum);
  check(maximum < (backend == "cpu_ref" ? 0.0002 : 0.04), "qwen4_wide against Transformers");
  check(fresh_generate(engine, make_text_req(prompt, 12, false)) ==
            fresh_generate(plain, make_text_req(prompt, 12, false)),
        "qwen4_wide MTP greedy == plain (Gate 4)");
  check(fresh_generate(engine, make_text_req(prompt, 12, true)) ==
            fresh_generate(plain, make_text_req(prompt, 12, true)),
        "qwen4_wide MTP sampled == plain (Gate 4)");
}

// Prompt passes of more than two n-gram chunks (kPleStage rows each): read from the file (disk, hybrid), their rows go
// through the side stream's two staging buffers in turn, each chunk read while the one before it decodes.  The same
// last logits, bit for bit, as from the table on the device, for each way of passing the prompt (passes that split
// chunks too).
void test_ple_long_passes(const std::string& dir, bool fused) {
  const std::string file = dir + "/qwen4exp_parent.gguf";
  std::vector<int32_t> prompt(320);
  const std::vector<std::vector<int>> splits{{320}, {200, 120}, {97, 223}};
  std::vector<std::vector<float>> want(splits.size());
  for (int tier : {FLYX_PLE_GPU, FLYX_PLE_DISK, FLYX_PLE_HYBRID}) {
    EngineOptions opt;
    opt.backend = "cuda";
    opt.backend_options = fused ? "head_cert=0,index_prec=fp32" : "head_cert=0,index_prec=fp32,fusion=0";
    opt.prefill_chunk = int(prompt.size());
    opt.max_ctx = 512;
    opt.ple_placement = tier;
    opt.ple_hot_bytes = 1024;
    opt.drafter = "none";
    Engine engine;
    load_or_throw(engine, file, opt, "qwen4exp_parent, PLE tier " + std::to_string(tier));
    const auto* api = engine.api();
    const int vocab = engine.model().desc().vocab;
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t((i * 7919 + 13) % size_t(vocab - 2));
    for (size_t k = 0; k < splits.size(); ++k) {
      const auto& passes = splits[k];
      Session s(&engine);
      std::string err;
      require(s.init(&err), err);
      flyx_gen_params gen{};
      int at = 0;
      for (int n : passes) {
        require(api->prefill(engine.prefill_plan(), s.seq(), prompt.data() + at, n, &gen) == 0, api->last_error());
        flyx_round_result r{};
        require(api->read(s.seq(), &r) == 0, api->last_error());
        at += n;
      }
      std::vector<float> last(static_cast<size_t>(vocab));
      require(api->logits(s.seq(), 0, last.data()) == 0, api->last_error());
      if (tier == FLYX_PLE_GPU) want[k] = last;
      else
        check(same_bits(last, want[k]), "PLE tier " + std::to_string(tier) + ", " + std::to_string(passes.size()) +
                                            " passes: the device table's last logits bit for bit");
    }
  }
}

// Two concurrent sessions launched together through api->launch_batch (exercising runner.cpp's MoE/QSA/PLE/HC
// serialization path) produce the exact tokens single-session execution produces (Gate 4).
void test_qwen4_batch(const std::string& dir, const std::string& backend, bool fused) {
  for (const char* name : {"qwen4_plain_moe", "qwen4_plain", "qwen4_moe"}) {
    const std::string stem = dir + "/" + name;
    const auto prompt_a = nlohmann::json::parse(std::ifstream(stem + ".json")).at("prompt").get<std::vector<int32_t>>();
    std::vector<int32_t> prompt_b(prompt_a.rbegin(), prompt_a.rend());
    if (prompt_b.size() > 16) prompt_b.resize(16);
    EngineOptions opt = base_opts(backend, fused);
    Engine engine;
    load_or_throw(engine, stem + ".gguf", opt, std::string(name) + " batch");
    for (bool sampled : {false, true}) {
      GenerateRequest ra = make_text_req(prompt_a, 14, sampled);
      GenerateRequest rb = make_text_req(prompt_b, 10, sampled);
      if (sampled) rb.sampling.seed = 9001;
      const auto want_a = fresh_generate(engine, ra);
      const auto want_b = fresh_generate(engine, rb);

      Session sa(&engine), sb(&engine);
      std::string err;
      require(sa.init(&err) && sb.init(&err), err);
      std::vector<int32_t> out_a, out_b;
      Generation ga(&sa, ra, [&](std::string_view, const int32_t* ids, int cnt) {
        out_a.insert(out_a.end(), ids, ids + cnt);
        return true;
      });
      Generation gb(&sb, rb, [&](std::string_view, const int32_t* ids, int cnt) {
        out_b.insert(out_b.end(), ids, ids + cnt);
        return true;
      });
      ga.set_batched(true);
      gb.set_batched(true);
      int paired = 0;
      while (!ga.done() || !gb.done()) {
        if (!ga.done()) ga.advance(false);
        if (!gb.done()) gb.advance(false);
        std::vector<Generation*> ready;
        std::vector<Generation::NextRound> nr;
        for (Generation* g : {&ga, &gb}) {
          Generation::NextRound r;
          if (!g->done() && g->next_round(&r)) {
            ready.push_back(g);
            nr.push_back(r);
          }
        }
        if (!ready.empty()) {
          std::vector<flyx_plan*> plans(ready.size());
          std::vector<flyx_seq*> seqs(ready.size());
          std::vector<const flyx_gen_params*> gens(ready.size());
          for (size_t i = 0; i < ready.size(); ++i) {
            plans[i] = nr[i].plan;
            seqs[i] = ready[i]->session()->seq();
            gens[i] = &nr[i].g;
          }
          require(engine.api()->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(ready.size())) == 0,
                  engine.api()->last_error());
          for (size_t i = 0; i < ready.size(); ++i) ready[i]->launched(nr[i]);
          if (ready.size() == 2) ++paired;
        } else {
          if (!ga.done()) ga.advance(true);
          if (!gb.done()) gb.advance(true);
        }
      }
      check(!ga.failed() && !gb.failed() && paired > 0 && out_a == want_a && out_b == want_b,
            std::string(name) + " dual launch_batch (" + (sampled ? "sampled" : "greedy") + ", " + backend + ", " +
                std::to_string(paired) + " paired rounds) == single-session (Gate 4)");
    }
  }
}

// Compare the pre-open layout charges with the allocator on the opened model.
void test_joint_cache_bills(const flyx_backend_api* api, const flyx_model_desc& desc, int wide, bool mixed = false) {
  const auto opt = [wide](const char* host, const char* store) {
    return "wide=" + std::to_string(wide) + ",pageable_kv=off,qsa_stage=0,qsa_host=" + host + ",qsa_host_store=" + store;
  };
  const auto open = [&](const std::string& options, flyx_load_estimate* est) {
    flyx_open_options oo{};
    oo.max_ctx = 128;
    oo.options = options.c_str();
    if (est) require(api->estimate_load(&desc, &oo, 0, 0, est) == 0, api->last_error());
    flyx_bmodel* model = nullptr;
    require(api->open(&desc, &oo, &model) == 0, api->last_error());
    return std::unique_ptr<flyx_bmodel, decltype(api->close)>(model, api->close);
  };
  const auto size = [&](flyx_bmodel* model, const flyx_seq_layout& layout) {
    flyx_seq_size s{};
    require(api->seq_size(model, &layout, &s) == 0, api->last_error());
    return s;
  };
  const auto resident = open(opt("0", "exact"), nullptr);
  for (const char* host : {"0", "1", "auto"}) {
    for (const char* store : {"exact", "q4_0"}) {
      if (mixed && (std::string_view(host) != "0" || std::string_view(store) != "exact")) continue;
      const auto options = opt(host, store);
      flyx_load_estimate est{};
      const auto model = open(options, &est);
      for (int method : {FLYX_KV_READ_ALL, FLYX_KV_STRATA}) {
        const int bits = method == FLYX_KV_STRATA ? 2 : 0;
        const auto shape = plan::joint_cache_shape(desc, est, method, bits, false, options);
        if (!mixed) require(shape.qsa_sink() == 12, "the host bill fixture has a 12-position QSA sink");
        for (int ctx : {11, 12, 13, 128}) {
          for (int device : {0, ctx}) {
            if (mixed && (ctx != 128 || device != 0)) continue;
            const flyx_seq_layout probe{ctx, device, method, bits, INT32_MAX};
            const int copies = size(model.get(), probe).copies;
            if (mixed && method == FLYX_KV_STRATA)
              require(copies == 2, "only the two dense caches in the mixed fixture have Strata copies");
            for (int cap : {0, 1}) {
              plan::JointRequest req;
              req.ctx = ctx;
              req.room = UINT64_MAX;
              req.max_positions = device;
              req.max_device_copies = cap;
              const auto candidate = plan::joint_candidate(shape, req, 0, {});
              auto layout = probe;
              layout.copy_host = std::max(0, copies - cap);
              const auto actual = size(model.get(), layout);
              const auto base = size(resident.get(), {ctx, device, FLYX_KV_READ_ALL});
              const auto bill = plan::joint_host_bill(shape, est, ctx, candidate);
              const std::string name = options + ", context " + std::to_string(ctx) + ", device " +
                  std::to_string(device) + ", method " + std::to_string(method) + ", copy cap " + std::to_string(cap);
              check(candidate.fits && candidate.copies_gpu + candidate.copies_host == copies &&
                        candidate.copies_host == layout.copy_host,
                    name + ": pre-open copy count agrees with CUDA");
              // Remove mapped K/V and the fixed checkpoints and buffers. With every copy hosted, there is no
              // optional host backing for a resident copy that overlaps the prefill slab or the staging pool.
              if (!mixed || cap == 0) {
                const auto extra = int64_t(actual.host - actual.host_mapped) - int64_t(base.host - base.host_mapped);
                check(extra == int64_t(bill.qsa + bill.copies),
                      name + ": host storage pre-open " + std::to_string(bill.qsa + bill.copies) +
                          " bytes, CUDA " + std::to_string(extra));
              }
            }
          }
        }
      }
    }
  }
}

void test_qsa_layout_and_lag(const std::string& dir, bool fused) {
  const std::string moe = dir + "/qwen4_moe.gguf";
  auto opt = base_opts("cuda", fused);
  opt.max_ctx = 8192;
  opt.kv = FLYX_KV_16;
  opt.kv_gpu = 6144;
  opt.speculative = false;
  opt.backend_options += ",qsa_window=4";
  Engine plain;
  load_or_throw(plain, moe, opt, "QSA: binary16 with automatic hosting and a device split");
  for (int wide : {0, 1}) test_joint_cache_bills(plain.api(), plain.model().desc(), wide);
  const auto small = plain.plan_for_capacity(5120);
  check(plain.full_session().size.qsa_prompt_bytes > 0 && small.size.qsa_prompt_bytes > 0,
        "shortening below the device split keeps the full plan's rounded QSA reads");
  std::vector<int32_t> prompt(80);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 37 + 11) % 250;
  auto drafted_opt = opt;
  drafted_opt.drafter = "mtp";
  drafted_opt.speculative = true;
  Engine drafted;
  load_or_throw(drafted, moe, drafted_opt, "QSA: the same device split beside MTP");
  for (const bool sampled : {false, true}) {
    const auto req = make_text_req(prompt, 16, sampled);
    Session s(&plain);
    std::string err;
    require(s.init(small, &err), err);
    const auto want = fresh_generate(plain, req);
    check(run_generate(plain, s, req) == want && fresh_generate(drafted, req) == want,
          std::string("short-capacity and drafted QSA preserve the full session's ") + (sampled ? "sampled" : "greedy") +
              " tokens");
  }
  {
    auto rounded = opt, exact = opt;
    rounded.backend_options += ",qsa_host=1,qsa_host_store=sym4,index_prec=fp32";
    exact.backend_options += ",qsa_host=1,qsa_host_store=exact,index_prec=fp32";
    rounded.kv_method = exact.kv_method = "exact";
    const std::string fixture = dir + "/qwen4_qsa_snapshot.gguf";
    Engine emulated, unrounded;
    load_or_throw(emulated, fixture, rounded, "QSA snapshot: emulated rounding");
    load_or_throw(unrounded, fixture, exact, "QSA snapshot: exact host store");
    Session from(&emulated), to(&unrounded);
    std::string err;
    require(from.init(&err) && to.init(&err), err);
    run_generate(emulated, from, make_text_req(prompt, 1, false));
    const auto* api = emulated.api();
    const int at = api->checkpoint(from.seq(), 0);
    uint64_t bytes = 0;
    require(at > 0 && api->snapshot_bytes(from.seq(), 0, 0, &bytes) == 0, api->last_error());
    std::vector<uint8_t> blob(size_t(bytes), 0);
    void* data = blob.data();
    const flyx_host_pieces pieces{&data, 1, 0, std::max<uint64_t>(4096, bytes)};
    require(api->snapshot_save(from.seq(), 0, 0, &pieces, bytes) == at, api->last_error());
    check(api->snapshot_load(to.seq(), &pieces, bytes, 0) < 0,
          "an exact hosted QSA sequence refuses a snapshot from an emulated rounded store");

    Session same(&emulated);
    require(same.init(&err) && api->snapshot_load(same.seq(), &pieces, bytes, 0) == at,
            "the sym4 snapshot loads with the same exact window");
    auto desc = emulated.model().desc();
    std::vector<flyx_block> blocks(desc.blocks, desc.blocks + desc.n_blocks);
    for (auto& b : blocks) {
      if (b.kind == FLYX_BLOCK_ATTN && b.attn.has_indexer) {
        require(b.attn.group_size == 4 && b.attn.token_budget == 8, "an 8-position QSA exact window");
        b.attn.token_budget = 24;  // both windows produced the same legacy hash tag
      }
    }
    desc.blocks = blocks.data();
    flyx_open_options oo{};
    oo.max_ctx = from.capacity();
    oo.options = "qsa_host=1,qsa_host_store=sym4,index_prec=fp32";
    flyx_bmodel* wide_window = nullptr;
    require(api->open(&desc, &oo, &wide_window) == 0, api->last_error());
    const std::unique_ptr<flyx_bmodel, decltype(api->close)> owner(wide_window, api->close);
    flyx_seq* seq = nullptr;
    require(api->seq_new_in(wide_window, &from.plan().layout, &seq) == 0, api->last_error());
    const std::unique_ptr<flyx_seq, decltype(api->seq_free)> destination(seq, api->seq_free);
    check(api->snapshot_load(seq, &pieces, bytes, 0) < 0,
          "sym4 snapshots with exact windows of 8 and 24 are incompatible");

    // f9098dec used the same binary16 payload for sym4 and exact. Its layout hash for this fixture omitted
    // both store tags. The final mix records the position to which exact attention applied.
    uint64_t legacy = 0x4a3fdddb731445d6ull;
    flyx::backends::fnv1a64_mix(&legacy, (0x5357ull << 48) | uint64_t(at));
    std::memcpy(blob.data() + offsetof(flyx::backends::SnapshotHeader, layout), &legacy, sizeof legacy);
    check(api->snapshot_load(to.seq(), &pieces, bytes, 0) < 0,
          "an exact hosted QSA sequence refuses an untagged legacy sym4 snapshot");

    const flyx_seq_layout at_sink{12, INT32_MAX, FLYX_KV_READ_ALL};
    auto host_at_sink = [&](const char* options) {
      flyx_open_options sizing{};
      sizing.max_ctx = at_sink.max_ctx;
      sizing.options = options;
      flyx_bmodel* model = nullptr;
      require(api->open(&emulated.model().desc(), &sizing, &model) == 0, api->last_error());
      const std::unique_ptr<flyx_bmodel, decltype(api->close)> cleanup(model, api->close);
      flyx_seq_size size{};
      require(api->seq_size(model, &at_sink, &size) == 0, api->last_error());
      return size.host;
    };
    check(host_at_sink("qsa_host=1,qsa_host_store=exact") == host_at_sink("qsa_host=0"),
          "forced QSA at the logical sink needs no host arena");
  }

  // Give the existing model an index group larger than GDN's alignment. Group size changes no weight shapes.
  const auto* api = plain.api();
  Engine chunked;
  load_or_throw(chunked, dir + "/qwen4_qsa_snapshot.gguf", base_opts("cuda", fused), "QSA: chunked GDN fixture");
  auto desc = chunked.model().desc();
  std::vector<flyx_block> blocks(desc.blocks, desc.blocks + desc.n_blocks);
  constexpr int group = 128, base_rows = 256, wide_rows = 1024, capacity = 2048;
  for (auto& b : blocks) {
    if (b.kind != FLYX_BLOCK_ATTN || !b.attn.has_indexer) continue;
    b.attn.group_size = group;
    b.attn.token_budget = 2 * group;
  }
  desc.blocks = blocks.data();
  flyx_open_options oo{};
  oo.max_ctx = capacity;
  oo.options = "qsa_host=0,head_cert=0,graphs=0";
  flyx_bmodel* bm = nullptr;
  require(api->open(&desc, &oo, &bm) == 0, api->last_error());
  const std::unique_ptr<flyx_bmodel, decltype(api->close)> model(bm, api->close);
  auto lower = [&](int rows, bool temporary) {
    flyx_plan* p = nullptr;
    require(plan::lower_prefill(api, bm, chunked.model(), rows, &p, temporary) == 0, api->last_error());
    return std::unique_ptr<flyx_plan, decltype(api->plan_free)>(p, api->plan_free);
  };
  const auto base = lower(base_rows, false), wide = lower(wide_rows, true);
  const flyx_seq_layout layout{capacity, capacity, FLYX_KV_READ_ALL};
  auto make_seq = [&] {
    flyx_seq* s = nullptr;
    require(api->seq_new_in(bm, &layout, &s) == 0, api->last_error());
    return std::unique_ptr<flyx_seq, decltype(api->seq_free)>(s, api->seq_free);
  };
  const auto a = make_seq(), b = make_seq();
  const int align = api->prefill_align(bm);
  const int pos = 2 * align;
  flyx_seq_limits lim{};
  require(api->seq_limits(a.get(), &lim) == 0, api->last_error());
  check(lim.max_rows >= wide_rows && lim.max_snap_lag >= base_rows && lim.max_snap_lag < wide_rows - pos,
        "resident QSA caps snapshot lag at the raw index ring while allowing wide passes");
  if (align > 1) {
    require(pos < group, "a GDN-aligned position inside the first QSA group");
    prompt.resize(wide_rows);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 37 + 11) % 250;
    auto pass = [&](flyx_plan* p, flyx_seq* s, int at, int n) {
      flyx_gen_params g{};
      require(api->prefill(p, s, prompt.data() + at, n, &g) == 0, api->last_error());
      flyx_round_result r{};
      require(api->read(s, &r) == 0, api->last_error());
      return r.tokens[0];
    };
    require(api->prefill_snapshot(a.get(), pos) == 0, api->last_error());
    const int rc = api->prefill(wide.get(), a.get(), prompt.data(), wide_rows, nullptr);
    check(rc != 0 && std::string(api->last_error()).find("seq_limits") != std::string::npos,
          "a wide pass refuses a snapshot whose partial index group would be overwritten");
    if (rc != 0 && lim.max_snap_lag < wide_rows - pos) {
      const int anchor = pass(base.get(), b.get(), 0, pos);
      require(api->prefill_snapshot(a.get(), pos) == 0, api->last_error());
      pass(wide.get(), a.get(), 0, pos + lim.max_snap_lag);
      require(api->checkpoint(a.get(), 0) == pos && api->restore(a.get(), 0, anchor) == pos, api->last_error());
      pass(base.get(), a.get(), pos, base_rows);
      pass(base.get(), b.get(), pos, base_rows);
      const int continued = pos + base_rows;
      check(pass(base.get(), a.get(), continued, base_rows) == pass(base.get(), b.get(), continued, base_rows),
            "restoring an in-range partial index group reproduces the continuation of a pass ending at the snapshot");
      const int vocab = desc.vocab;
      std::vector<float> got(vocab), want(vocab);
      require(api->logits(a.get(), 0, got.data()) == 0 && api->logits(b.get(), 0, want.data()) == 0,
              api->last_error());
      check(same_bits(got, want), "the restored QSA index yields the same continuation logits bit for bit");
    }
  }

  // Add two ordinary global attention caches beside QSA. Only seq_size is needed, so reuse the existing projections.
  Engine parent;
  load_or_throw(parent, dir + "/qwen4exp_parent.gguf", base_opts("cuda", fused), "QSA: mixed cache fixture");
  auto mixed = parent.model().desc();
  std::vector<flyx_state> states(mixed.states, mixed.states + mixed.n_states);
  std::vector<flyx_block> mixed_blocks(mixed.blocks, mixed.blocks + mixed.n_blocks);
  const auto qsa = std::find_if(mixed_blocks.begin(), mixed_blocks.end(), [](const flyx_block& b) {
    return b.kind == FLYX_BLOCK_ATTN && b.attn.has_indexer;
  });
  require(qsa != mixed_blocks.end(), "the mixed layout has a QSA layer");
  flyx_block ordinary = *qsa;
  flyx_state state = states[size_t(ordinary.attn.kv)];
  ordinary.attn.has_indexer = 0;
  ordinary.attn.group_size = ordinary.attn.token_budget = 0;
  ordinary.attn.index_state = -1;
  for (int i = 0; i < 2; ++i) {
    ordinary.attn.kv = int(states.size());
    states.push_back(state);
    mixed_blocks.push_back(ordinary);
  }
  mixed.states = states.data();
  mixed.n_states = int(states.size());
  mixed.blocks = mixed_blocks.data();
  mixed.n_blocks = int(mixed_blocks.size());
  for (int wide : {0, 1}) test_joint_cache_bills(api, mixed, wide, true);
  auto size = [&](const std::string& options) {
    flyx_open_options open{};
    open.max_ctx = 32768;
    open.options = options.c_str();
    flyx_bmodel* m = nullptr;
    require(api->open(&mixed, &open, &m) == 0, api->last_error());
    const std::unique_ptr<flyx_bmodel, decltype(api->close)> owned(m, api->close);
    const flyx_seq_layout l{open.max_ctx, 0, FLYX_KV_STRATA, 2};
    flyx_seq_size bill{};
    require(api->seq_size(m, &l, &bill) == 0, api->last_error());
    return bill;
  };
  const auto pinned = size("pageable_kv=off,qsa_host=0");
  const auto pageable = size("pageable_kv=on,qsa_host=0");
  require(pinned.host_mapped > pageable.host_mapped, "the mixed layout can spill its ordinary K/V");
  // Find the smallest whole-MiB room in which both ordinary caches stay pinned.
  const std::string automatic = "pageable_kv=auto,pinned_host_mb=";
  int lo = 0, hi = int((pinned.host >> 20) + 64);
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (size(automatic + std::to_string(mid) + ",qsa_host=0").host_mapped == pinned.host_mapped) hi = mid;
    else lo = mid;
  }
  const auto packed = size(automatic + std::to_string(hi) + ",qsa_host=1");
  check(packed.host_mapped < pinned.host_mapped,
        "the packed QSA arena makes pageable_kv=auto spill ordinary K/V at the same pinned budget");
}

// A QSA layer's K/V in host memory through the device cache: the tokens, checkpoints and restores of full residency,
// bit for bit, with greedy and sampled decoding, MTP, and given-draft chain and tree rounds.
void test_qsa_host(const std::string& dir, bool fused) {
  const std::string moe = dir + "/qwen4_moe.gguf";
  std::vector<int32_t> prompt;
  for (int i = 0; i < 45; ++i) prompt.push_back((i * 37 + 11) % 250);
  auto opts = [&](const std::string& extra, const char* drafter = "none") {
    EngineOptions o = base_opts("cuda", fused);
    o.backend_options += extra;
    o.max_ctx = 512;
    o.drafter = drafter;
    return o;
  };
  const auto greedy = make_text_req(prompt, 360, false), sampled = make_text_req(prompt, 360, true);
  Engine full;
  load_or_throw(full, moe, opts(",qsa_host=0"), "qwen4_moe, full residency");
  {
    const auto* api = full.api();
    const auto& desc = full.model().desc();
    auto est_prec = [&](const char* opt_str) {
      flyx_open_options oo{};
      oo.max_ctx = 512;
      oo.options = opt_str;
      flyx_load_estimate est{};
      require(api->estimate_load(&desc, &oo, 0, 0, &est) == 0, api->last_error());
      return est.target_kv_bytes_per_position;
    };
    const uint64_t def_b = est_prec(""), fp8_b = est_prec("index_prec=fp8"), fp32_b = est_prec("index_prec=fp32");
    check(def_b == fp8_b && def_b < fp32_b,
          "default QSA group-key precision is fp8 (estimate " + std::to_string(def_b) + " B/pos == fp8 " +
              std::to_string(fp8_b) + " < fp32 " + std::to_string(fp32_b) + ")");
  }
  const auto want = fresh_generate(full, greedy), want_sampled = fresh_generate(full, sampled);
  {
    Engine fp8_full;
    load_or_throw(fp8_full, moe, opts(",qsa_host=0,index_prec=fp8"), "qwen4_moe, index_prec=fp8");
    check(fresh_generate(fp8_full, greedy) == want, "default index_prec matches explicit index_prec=fp8 tokens");
  }
  const std::string small = ",qsa_host=1,qsa_host_store=exact,qsa_window=4";
  for (const std::string& host :
       {small, std::string(",qsa_host=1,qsa_host_store=exact"), small + ",qsa_protect=3", small + ",qsa_slots=40"}) {
    Engine e;
    load_or_throw(e, moe, opts(host), "qwen4_moe" + host);
    check(fresh_generate(e, greedy) == want, "K/V in host memory: full residency's greedy tokens (" + host + ")");
    check(fresh_generate(e, sampled) == want_sampled,
          "K/V in host memory: full residency's sampled tokens (" + host + ")");
    check_rounds(e, std::vector<int32_t>(prompt.begin(), prompt.begin() + 24), false, nullptr);
  }
  {
    Engine e;
    load_or_throw(e, moe, opts(small, "mtp"), "qwen4_moe, K/V in host memory, MTP");
    check(e.model().drafters() == 1, "qwen4_moe's MTP layer drafts");
    check(fresh_generate(e, greedy) == want && fresh_generate(e, sampled) == want_sampled,
          "K/V in host memory, the MTP layer drafting: plain full residency's tokens (Gate 4)");
  }
  Engine host;
  load_or_throw(host, moe, opts(small), "qwen4_moe, K/V in host memory");
  flyx_gen_params g{};
  auto read = [](Engine& e, Session& s) {
    flyx_round_result r{};
    require(e.api()->read(s.seq(), &r) == 0, e.api()->last_error());
    return r;
  };
  auto start = [&](Engine& e, Session& s) {  // the prompt in passes of the plan's 32 rows
    std::string err;
    require(s.init(&err), err);
    int anchor = -1;
    for (int at = 0; at < int(prompt.size()); at += 32) {
      const int n = std::min(32, int(prompt.size()) - at);
      require(e.api()->prefill(e.prefill_plan(), s.seq(), prompt.data() + at, n, &g) == 0, e.api()->last_error());
      anchor = read(e, s).tokens[0];
    }
    return anchor;
  };
  auto decode = [&](Engine& e, Session& s, int n) {
    std::vector<int32_t> out;
    auto plan = e.round_plan(0);
    for (int i = 0; i < n; ++i) {
      require(e.api()->launch(plan, s.seq(), &g) == 0, e.api()->last_error());
      out.push_back(read(e, s).tokens[0]);
    }
    return out;
  };
  auto snapshot = [&](Engine& e, Session& s, int begin = 0) {
    const int pos = e.api()->checkpoint(s.seq(), 1);
    require(pos > 0, "checkpoint");
    uint64_t bytes = 0;
    require(e.api()->snapshot_bytes(s.seq(), 1, begin, &bytes) == 0, e.api()->last_error());
    std::vector<uint8_t> out(static_cast<size_t>(bytes));
    void* data = out.data();
    const flyx_host_pieces pieces{&data, 1, 0, std::max<uint64_t>(4096, bytes)};
    require(e.api()->snapshot_save(s.seq(), 1, begin, &pieces, bytes) == pos, e.api()->last_error());
    return out;
  };
  auto load = [&](Engine& e, Session& s, std::vector<uint8_t>& snap, int anchor, bool init_first = true) {
    if (init_first) {
      std::string err;
      require(s.init(&err), err);
    }
    void* data = snap.data();
    const flyx_host_pieces pieces{&data, 1, 0, std::max<uint64_t>(4096, snap.size())};
    require(e.api()->snapshot_load(s.seq(), &pieces, snap.size(), anchor) > 0, e.api()->last_error());
  };
  Session a(&full), b(&host);
  const int anchor = start(full, a);
  check(start(host, b) == anchor, "K/V in host memory: the prompt's anchor");
  require(host.api()->checkpoint(b.seq(), 0) == int(prompt.size()), "checkpoint at the prompt's end");
  const auto ta = decode(full, a, 300), tb = decode(host, b, 300);
  check(tb == ta, "300 rounds with the K/V in host memory: full residency's tokens");
  auto sa = snapshot(full, a), sb = snapshot(host, b);
  check(sa == sb, "... and the state after them byte for byte (a snapshot of each)");
  const auto more = decode(full, a, 40);
  {
    Session c(&host);
    load(host, c, sa, ta.back());
    check(decode(host, c, 40) == more, "full residency's snapshot loaded with the K/V in host memory goes on as it did");
  }
  {
    Session c(&full);
    load(full, c, sb, tb.back());
    check(decode(full, c, 40) == more, "a snapshot with the K/V in host memory loaded into full residency goes on");
  }
  require(host.api()->restore(b.seq(), 0, anchor) == int(prompt.size()), host.api()->last_error());
  check(decode(host, b, 300) == ta, "the prompt's checkpoint restored after 300 rounds: the same 300 tokens again");
  // A prompt pass of the plan's rows right after a round that wrote as many rows as a round can (given drafts, all of
  // them accepted: 16 rows, and 64 with wide rows, the ring then 72 cells): together more than the ring holds, so the
  // round's rows must reach host memory before the pass's rows take their cells (a chat's next turn after a reply).
  for (const std::string wide : {std::string(), std::string(",wide=1")}) {
    Engine wf, wh;
    load_or_throw(wf, moe, opts(",qsa_host=0" + wide), "qwen4_moe, full residency" + wide);
    load_or_throw(wh, moe, opts(small + wide), "qwen4_moe, K/V in host memory" + wide);
    const auto& widths = wf.lookup_widths();
    require(!widths.empty() && widths == wh.lookup_widths(), "given-draft plans");
    const size_t widest = size_t(std::max_element(widths.begin(), widths.end()) - widths.begin());
    const int width = widths[widest];
    require(width == (wide.empty() ? FLYX_MAX_ROWS : FLYX_MAX_WIDE_ROWS) - 1 && width < int(ta.size()),
            "a given-draft round of as many rows as a round takes" + wide);
    auto turn = [&](Engine& e, Session& s) {
      start(e, s);
      auto given = g;
      given.drafts = ta.data();
      given.n_drafts = width;
      given.drafts_at = int(prompt.size()) + 1;
      require(e.api()->launch(e.lookup_plan(widest), s.seq(), &given) == 0, e.api()->last_error());
      const auto r = read(e, s);
      require(r.n_accepted == width && r.n_tokens == width + 1, "every given draft accepted");
      std::vector<int32_t> next{r.tokens[width]};
      for (int i = 0; next.size() < 32; ++i) next.push_back((i * 53 + 7) % 250);
      require(e.api()->prefill(e.prefill_plan(), s.seq(), next.data(), int(next.size()), &g) == 0,
              e.api()->last_error());
      read(e, s);
      return decode(e, s, 60);
    };
    Session c(&wf), d(&wh);
    const auto tc = turn(wf, c), td = turn(wh, d);
    check(td == tc, "a prompt pass right after a round of " + std::to_string(width + 1) +
                        " rows, the K/V in host memory: full residency's tokens");
    check(snapshot(wf, c) == snapshot(wh, d), "... and the state after them byte for byte (" +
                                                  std::to_string(width + 1) + " rows)");
  }
  // Query-relative exact window qsa_host_store rule (p < sink || q - W <= p <= q exact, sink <= p < q - W packed/rounded):
  // Default qsa_host_store=auto resolves to packed q4_0 over binary16 K/V (exact over FP8); each store below is set
  // explicitly: verify host RAM reduction, checkpoint/restore, rewind,
  // full + delta snapshots, Gate 4 (MTP + given-draft chain/tree rounds + wide=1 rounds with R > W), prompt chunk splits
  // (32 vs 64, both > W), window ablation (qsa_window=4 vs default), and cache-slot vs spill placement (qsa_slots=2).
  std::vector<int32_t> long_prompt;
  for (int i = 0; i < 120; ++i) long_prompt.push_back((i * 37 + 11) % 250);
  const auto long_greedy = make_text_req(long_prompt, 120, false),
             long_sampled = make_text_req(long_prompt, 120, true);
  auto check_store = [&](int kv, const char* store, bool with_mtp, const std::string& tag) {
    auto s_opts = [&](const std::string& extra, int chunk = 32, const char* drafter = "none") {
      EngineOptions o = opts(std::string(",qsa_host=1,qsa_host_store=") + store + extra, drafter);
      o.kv = kv;
      o.prefill_chunk = chunk;
      return o;
    };
    const std::string pfx = std::string("qsa_host_store=") + store + " (" + tag + "): ";
    Engine st_small, st_def, st_spill, st_chunk, st_wide, st_mtp, exact_kv;
    load_or_throw(st_small, moe, s_opts(",qsa_window=4", 32), pfx + "small window");
    load_or_throw(st_def, moe, s_opts("", 32), pfx + "default window");
    load_or_throw(st_spill, moe, s_opts(",qsa_slots=2", 32), pfx + "spill slots=2");
    load_or_throw(st_chunk, moe, s_opts(",qsa_window=4", 64), pfx + "chunk=64");
    load_or_throw(st_wide, moe, s_opts(",qsa_window=4,wide=1", 32), pfx + "wide=1");
    if (with_mtp) load_or_throw(st_mtp, moe, s_opts(",qsa_window=4", 32, "mtp"), pfx + "MTP");
    {
      EngineOptions eo = opts(",qsa_host=1,qsa_host_store=exact,qsa_window=4");
      eo.kv = kv;
      eo.prefill_chunk = 32;
      load_or_throw(exact_kv, moe, eo, "qwen4_moe " + tag + " exact");
    }
    // Packed host store actually reduces host RAM (both seq_size::host and estimate_load::qsa_host_bytes_per_position).
    {
      const flyx_seq_layout lay{2048, 0, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
      flyx_seq_size sz_pk{}, sz_ex{};
      require(st_def.api()->seq_size(st_def.bmodel(), &lay, &sz_pk) == 0, st_def.api()->last_error());
      require(exact_kv.api()->seq_size(exact_kv.bmodel(), &lay, &sz_ex) == 0, exact_kv.api()->last_error());
      check(sz_pk.host < sz_ex.host,
            pfx + "packed host store reduces seq_size::host (" + std::to_string(sz_pk.host) + " < " +
                std::to_string(sz_ex.host) + ")");
      flyx_open_options oo_pk{}, oo_ex{};
      const std::string opt_pk = std::string("qsa_host=1,qsa_host_store=") + store;
      const std::string opt_ex = "qsa_host=1,qsa_host_store=exact";
      oo_pk.max_ctx = oo_ex.max_ctx = 2048;
      oo_pk.kv_fp8 = oo_ex.kv_fp8 = kv == FLYX_KV_FP8 ? 1 : 0;
      oo_pk.options = opt_pk.c_str();
      oo_ex.options = opt_ex.c_str();
      flyx_load_estimate e_pk{}, e_ex{};
      require(st_def.api()->estimate_load(&st_def.model().desc(), &oo_pk, 0, 0, &e_pk) == 0, st_def.api()->last_error());
      require(exact_kv.api()->estimate_load(&exact_kv.model().desc(), &oo_ex, 0, 0, &e_ex) == 0,
              exact_kv.api()->last_error());
      check(e_pk.qsa_host_bytes_per_position > 0 && e_pk.qsa_host_bytes_per_position < e_ex.qsa_host_bytes_per_position,
            pfx + "estimate_load reports smaller qsa_host_bytes_per_position (" +
                std::to_string(e_pk.qsa_host_bytes_per_position) + " < " +
                std::to_string(e_ex.qsa_host_bytes_per_position) + ")");
    }
    const auto g_small = fresh_generate(st_small, greedy), s_small = fresh_generate(st_small, sampled);
    check(fresh_generate(st_def, greedy) == g_small && fresh_generate(st_def, sampled) == s_small,
          pfx + "window=4 vs default window give identical greedy and sampled tokens");
    check(fresh_generate(st_spill, greedy) == g_small && fresh_generate(st_spill, sampled) == s_small,
          pfx + "qsa_slots=2 (spill) vs default slots give identical greedy and sampled tokens");
    check(fresh_generate(st_chunk, long_greedy) == fresh_generate(st_small, long_greedy) &&
              fresh_generate(st_chunk, long_sampled) == fresh_generate(st_small, long_sampled),
          pfx + "chunk=64 vs chunk=32 give identical greedy and sampled tokens");
    if (with_mtp)
      check(fresh_generate(st_mtp, greedy) == g_small && fresh_generate(st_mtp, sampled) == s_small,
            pfx + "MTP drafting matches plain decoding (Gate 4)");
    check_rounds(st_small, std::vector<int32_t>(prompt.begin(), prompt.begin() + 24), false, nullptr);
    // Checkpoint/restore, rewind, and full + delta snapshot round-trip with packed host store.
    {
      Session s1(&st_small);
      const int anc = start(st_small, s1);
      require(st_small.api()->checkpoint(s1.seq(), 0) == int(prompt.size()), "packed checkpoint 0");
      auto t_first = decode(st_small, s1, 40);
      auto snap_full = snapshot(st_small, s1, 0);
      const int mid_pos = int(prompt.size()) + 40;
      auto t_mid = decode(st_small, s1, 40);
      auto snap_delta = snapshot(st_small, s1, mid_pos);
      auto t_tail = decode(st_small, s1, 40);
      // Restore checkpoint 0 (well past exact_window) and reproduce t_first + t_mid.
      require(st_small.api()->restore(s1.seq(), 0, anc) == int(prompt.size()), st_small.api()->last_error());
      auto t_rep = decode(st_small, s1, 40);
      check(t_rep == t_first, pfx + "checkpoint restore after 120 rounds reproduces tokens");
      // Rewind 2 tokens inside the rollback window (FLYX_ROUND_SLOTS = 4) and reproduce the same 2 tokens.
      const int rw_pos = mid_pos - 2;
      require(st_small.api()->rewind(s1.seq(), rw_pos, t_first[37]) == 1, pfx + "rewind inside rollback window");
      auto t_rw = decode(st_small, s1, 2);
      check(t_rw == std::vector<int32_t>(t_first.begin() + 38, t_first.end()),
            pfx + "rewind inside rollback window reproduces tokens");
      // Load full snapshot, then delta snapshot on top, and reproduce t_tail.
      Session s2(&st_small);
      load(st_small, s2, snap_full, t_first.back(), true);
      check(decode(st_small, s2, 40) == t_mid, pfx + "full snapshot load reproduces next 40 tokens");
      Session s3(&st_small);
      load(st_small, s3, snap_full, t_first.back(), true);
      load(st_small, s3, snap_delta, t_mid.back(), false);
      check(decode(st_small, s3, 40) == t_tail, pfx + "delta snapshot load reproduces next 40 tokens");
    }
    // Wide given-draft round (32 rows > W=8 on qwen4_moe): exercises decode on-the-fly rounding fallback vs plain.
    {
      const auto& widths = st_wide.lookup_widths();
      const size_t widest = size_t(std::max_element(widths.begin(), widths.end()) - widths.begin());
      const int width = widths[widest];
      Session s_plain(&st_small), s_w(&st_wide);
      start(st_small, s_plain);
      const auto plain_toks = decode(st_small, s_plain, width + 1);
      start(st_wide, s_w);
      auto given = g;
      given.drafts = plain_toks.data();
      given.n_drafts = width;
      given.drafts_at = int(prompt.size()) + 1;
      require(st_wide.api()->launch(st_wide.lookup_plan(widest), s_w.seq(), &given) == 0,
              st_wide.api()->last_error());
      const auto r = read(st_wide, s_w);
      const std::vector<int32_t> wide_toks(r.tokens, r.tokens + r.n_tokens);
      check(r.n_accepted == width && wide_toks == plain_toks && snapshot(st_wide, s_w) == snapshot(st_small, s_plain),
            pfx + "wide=1 given-draft round (" + std::to_string(width + 1) + " rows > W) matches plain bit for bit");
    }
    auto snap_of = [&](Engine& e, const std::vector<int32_t>& p, int chunk) {
      Session s(&e);
      std::string err;
      require(s.init(&err), err);
      for (int at = 0; at < int(p.size()); at += chunk) {
        const int n = std::min(chunk, int(p.size()) - at);
        require(e.api()->prefill(e.prefill_plan(), s.seq(), p.data() + at, n, &g) == 0, e.api()->last_error());
        read(e, s);
      }
      decode(e, s, 60);
      std::vector<float> lg(static_cast<size_t>(e.model().desc().vocab));
      require(e.api()->logits(s.seq(), 0, lg.data()) == 0, e.api()->last_error());
      return std::make_pair(snapshot(e, s), std::move(lg));
    };
    const auto [sn_small, lg_small] = snap_of(st_small, prompt, 32);
    const auto [sn_def, lg_def] = snap_of(st_def, prompt, 32);
    const auto [sn_spill, lg_spill] = snap_of(st_spill, prompt, 32);
    const auto [sn_exact, lg_exact] = snap_of(exact_kv, prompt, 32);
    check(sn_small == sn_def && sn_small == sn_spill && same_bits(lg_small, lg_def) && same_bits(lg_small, lg_spill),
          pfx + "window/slot/spill placement states and logits match byte for byte");
    const auto [sn_c32, lg_c32] = snap_of(st_small, long_prompt, 32);
    const auto [sn_c64, lg_c64] = snap_of(st_chunk, long_prompt, 64);
    check(sn_c32 == sn_c64 && same_bits(lg_c32, lg_c64), pfx + "chunk=64 vs chunk=32 state and logits byte for byte");
    check(!same_bits(lg_small, lg_exact), pfx + "actually rounds K/V past exact window (logits differ from exact)");
  };
  check_store(FLYX_KV_16, "q4_0", true, "bf16");
  check_store(FLYX_KV_16, "k8v4", true, "bf16");
  check_store(FLYX_KV_FP8, "q4_0", false, "fp8");
  check_store(FLYX_KV_FP8, "k8v4", false, "fp8");
  // The default qsa_host_store (auto) is q4_0 over a binary16 cache and exact over an FP8 one (qsa_store_resolve:
  // the 4-bit store on top of FP8's rounding measured past the KL bar, numerics.md): the same tokens bit for bit and
  // the same host bytes as the explicit store.
  for (int kv_mode : {FLYX_KV_16, FLYX_KV_FP8}) {
    const char* want = kv_mode == FLYX_KV_FP8 ? "exact" : "q4_0";
    Engine e_auto, e_want;
    EngineOptions oa = opts(",qsa_host=1"), ow = opts(std::string(",qsa_host=1,qsa_host_store=") + want);
    oa.kv = ow.kv = kv_mode;
    load_or_throw(e_auto, moe, oa, "qwen4_moe default qsa_host_store (auto)");
    load_or_throw(e_want, moe, ow, std::string("qwen4_moe explicit qsa_host_store=") + want);
    const std::string kv_name = kv_mode == FLYX_KV_FP8 ? "FP8" : "binary16";
    check(fresh_generate(e_auto, long_greedy) == fresh_generate(e_want, long_greedy),
          "default qsa_host_store=auto matches explicit " + std::string(want) + " over a " + kv_name + " cache");
    flyx_open_options o_auto{}, o_want{};
    const std::string s_want = std::string("qsa_host=1,qsa_host_store=") + want;
    o_auto.max_ctx = o_want.max_ctx = 2048;
    o_auto.kv_fp8 = o_want.kv_fp8 = kv_mode == FLYX_KV_FP8 ? 1 : 0;
    o_auto.options = "qsa_host=1";
    o_want.options = s_want.c_str();
    flyx_load_estimate est_auto{}, est_want{};
    require(e_auto.api()->estimate_load(&e_auto.model().desc(), &o_auto, 0, 0, &est_auto) == 0,
            e_auto.api()->last_error());
    require(e_want.api()->estimate_load(&e_want.model().desc(), &o_want, 0, 0, &est_want) == 0,
            e_want.api()->last_error());
    check(est_auto.qsa_host_bytes_per_position > 0 &&
              est_auto.qsa_host_bytes_per_position == est_want.qsa_host_bytes_per_position,
          "auto's host bytes a position are " + std::string(want) + "'s over a " + kv_name + " cache (" +
              std::to_string(est_auto.qsa_host_bytes_per_position) + ")");
    // The unstaged fetch's pricing comes from the backend: its scoring tile and its measured rate (ABI 74).
    double fetch = 0;
    const int fetched = e_auto.api()->qsa_fetch_rate
                            ? e_auto.api()->qsa_fetch_rate(&e_auto.model().desc(), &o_auto, &fetch)
                            : -1;
    check(est_auto.qsa_tile_rows > 0 && fetched == 0 && fetch > 0,
          "estimate_load reports the QSA fetch's tile (" + std::to_string(est_auto.qsa_tile_rows) +
              " rows) and qsa_fetch_rate measures it (" + std::to_string(fetch / 1e6) + " GB/s, " + kv_name + ")");
  }
  // Unified transient scratch pool: own.gathered, index_scores/select_scratch, qsa_spill+own.part, and logits/cz/ci
  // share one pool (not summed). On qwen4_moe (group=4, nh=16, hd=64 -> own.part ~4.1 MiB), growing ctx from 4K to
  // 64K grows index_scores alone by 128 * (65536/4 - 4096/4) * 4 = 7.50 MiB; without pooling, session_bytes must
  // grow by strictly more than 7.50 MiB, while with pooling own.part already covers the first ~4.1 MiB of the pool.
  {
    auto est_ctx = [&](int ctx) {
      flyx_open_options oo{};
      oo.max_ctx = ctx;
      oo.kv_fp8 = 1;
      flyx_load_estimate est{};
      require(full.api()->estimate_load(&full.model().desc(), &oo, 0, 0, &est) == 0, full.api()->last_error());
      return est.session_bytes;
    };
    const uint64_t s4 = est_ctx(4096), s64 = est_ctx(65536);
    const uint64_t idx_score_delta = 128ull * ((65536 - 4096) / 4) * sizeof(float);
    check(s64 > s4 && (s64 - s4) < idx_score_delta,
          "transient scratch pool aliases own.part with index_scores on qwen4_moe (64K - 4K = " +
              std::to_string(s64 - s4) + " B < index_scores delta " + std::to_string(idx_score_delta) + " B)");
  }
  {
    // qwen4_moe's separate gate/up BF16 expert planes are 64 KiB (0.06 MiB): when the driver's VMM mapping granularity
    // exceeds 64 KiB (e.g. 2 MiB), expert_path=mapped falls back to the CPU cold-expert path (split-dependent BF16 CPU
    // dots: est.gather_row_bytes == 0, est.cpu_experts != 0); on a driver with granularity <= 64 KiB the planes map
    // directly (est.gather_row_bytes > 0, est.cpu_experts == 0) and match full residency.  Pin expert_path=mapped on
    // both aliased (MTP) and ref_logits (plain) so drafter-aware auto cannot split their paths on small-granularity
    // drivers, and keep expert_adapt=0 so check_rounds does not promote a different hot expert between sessions.
    EngineOptions mo = opts(small + ",head_cert=0,expert_adapt=0,expert_path=mapped", "mtp");
    mo.gpu_experts = 1;
    Engine aliased;
    load_or_throw(aliased, moe, mo, "qwen4_moe, QSA host + cold experts + MTP");
    EngineOptions fo = opts(",qsa_host=0,head_cert=0,expert_adapt=0,expert_path=mapped");
    fo.gpu_experts = 1;
    Engine ref_logits;
    load_or_throw(ref_logits, moe, fo, "qwen4_moe, cold experts head_cert=0");
    bool mapped_planes = false;
    {
      flyx_open_options oo{};
      oo.max_ctx = mo.max_ctx;
      oo.gpu_experts_plus_one = 2;
      oo.options = mo.backend_options.c_str();
      flyx_load_estimate est{};
      require(aliased.api()->estimate_load(&aliased.model().desc(), &oo, 0, 0, &est) == 0, aliased.api()->last_error());
      const uint64_t offloaded = est.offload_pinned_bytes + est.offload_pageable_bytes;
      mapped_planes = est.gather_row_bytes > 0;
      check(offloaded > 0 && (mapped_planes ? est.cpu_experts == 0 : est.cpu_experts != 0),
            std::string("QSA host + cold experts + MTP: estimate matches driver granularity (") +
                (mapped_planes ? "mapped" : "CPU fallback") + ")");
    }
    const auto aliased_greedy = fresh_generate(aliased, greedy);
    const auto aliased_sampled = fresh_generate(aliased, sampled);
    check(aliased_greedy == fresh_generate(ref_logits, greedy) &&
              aliased_sampled == fresh_generate(ref_logits, sampled),
          "QSA host + cold experts + MTP: same-split greedy and sampled tokens");
    if (mapped_planes)
      check(aliased_greedy == want && aliased_sampled == want_sampled,
            "QSA host + mapped cold experts + MTP: full residency's greedy and sampled tokens");
    check_rounds(aliased, std::vector<int32_t>(prompt.begin(), prompt.begin() + 24), false, nullptr);
    Session sr(&ref_logits), sa(&aliased);
    start(ref_logits, sr);
    start(aliased, sa);
    require(ref_logits.api()->launch(ref_logits.round_plan(0), sr.seq(), &g) == 0, ref_logits.api()->last_error());
    require(aliased.api()->launch(aliased.round_plan(0), sa.seq(), &g) == 0, aliased.api()->last_error());
    read(ref_logits, sr);
    read(aliased, sa);
    const size_t V = static_cast<size_t>(ref_logits.model().desc().vocab);
    std::vector<float> lr(V), la(V);
    require(ref_logits.api()->logits(sr.seq(), 0, lr.data()) == 0, ref_logits.api()->last_error());
    require(aliased.api()->logits(sa.seq(), 0, la.data()) == 0, aliased.api()->last_error());
    check(lr == la, "QSA host + cold experts + MTP: post-round logits intact bit for bit");
  }
  // QSA prefill staging (qsa_stage=1): bit-identical to full residency and unstaged across BF16 and FP8 K/V,
  // multi-turn prefill after decode rounds straddling base % group != 0 (dirty-round flush + partial group),
  // staging VRAM released on decode rounds and re-acquired on Turn 2 wide prefill, and parity with qsa_host_store.
  auto check_stage = [&](int kv, const std::string& extra, const std::string& tag) {
    auto mk = [&](const std::string& opt) {
      EngineOptions o = opts(opt + extra);
      o.kv = kv;
      o.prefill_chunk = 32;
      return o;
    };
    Engine ref_e, stg_e;
    load_or_throw(ref_e, moe, mk(",qsa_host=1,qsa_window=4,qsa_stage=0"), "qwen4_moe " + tag + " unstaged");
    load_or_throw(stg_e, moe, mk(",qsa_host=1,qsa_window=4,qsa_stage=1"), "qwen4_moe " + tag + " staged");
    auto ws_of = [](Engine& e) {
      flyx_memory_info mi{};
      require(e.api()->memory(e.bmodel(), &mi) == 0, e.api()->last_error());
      return mi.workspace;
    };
    const uint64_t ws_ref = ws_of(ref_e);
    check(fresh_generate(stg_e, long_greedy) == fresh_generate(ref_e, long_greedy) &&
              fresh_generate(stg_e, long_sampled) == fresh_generate(ref_e, long_sampled),
          "qsa_stage=1 (" + tag + "): bit-identical greedy and sampled tokens vs unstaged");
    auto multi_turn = [&](Engine& e, uint64_t* ws_after_p1, uint64_t* ws_after_d1, uint64_t* ws_after_p2,
                          uint64_t* ws_after_d2, std::vector<float>* logits_out, std::vector<uint8_t>* snap_out) {
      const size_t V = static_cast<size_t>(e.model().desc().vocab);
      auto append_logits = [&](Session& s) {
        const size_t at = logits_out->size();
        logits_out->resize(at + V);
        require(e.api()->logits(s.seq(), 0, logits_out->data() + at) == 0, e.api()->last_error());
      };
      Session s(&e);
      std::string err;
      require(s.init(&err), err);
      // Turn 1: 16 tokens (> sink=12) followed by 3 decode rounds (position=19, 19 % 4 != 0, pos 18 unflushed in ring).
      // Turn 2 (32 tokens) runs staged prefill with only 5 groups so group 4 / pos 18 is selected and must be flushed
      // before staging DMA reads [sink, 19) from host memory.
      require(e.api()->prefill(e.prefill_plan(), s.seq(), long_prompt.data(), 16, &g) == 0, e.api()->last_error());
      read(e, s);
      auto d0 = decode(e, s, 3);
      std::vector<int32_t> turn1b{d0.back()};
      for (int i = 0; turn1b.size() < 32; ++i) turn1b.push_back((i * 29 + 7) % 250);
      require(e.api()->prefill(e.prefill_plan(), s.seq(), turn1b.data(), int(turn1b.size()), &g) == 0,
              e.api()->last_error());
      read(e, s);
      append_logits(s);
      if (ws_after_p1) *ws_after_p1 = ws_of(e);
      auto d1 = decode(e, s, 3);  // position becomes 54 (54 % 4 != 0, qsa_round_dirty = true)
      if (ws_after_d1) *ws_after_d1 = ws_of(e);
      std::vector<int32_t> turn2{d1.back()};
      for (int i = 0; turn2.size() < 32; ++i) turn2.push_back((i * 41 + 19) % 250);
      require(e.api()->prefill(e.prefill_plan(), s.seq(), turn2.data(), int(turn2.size()), &g) == 0,
              e.api()->last_error());
      read(e, s);
      append_logits(s);
      if (ws_after_p2) *ws_after_p2 = ws_of(e);
      auto d2 = decode(e, s, 30);
      if (ws_after_d2) *ws_after_d2 = ws_of(e);
      *snap_out = snapshot(e, s);
      d0.insert(d0.end(), d1.begin(), d1.end());
      d0.insert(d0.end(), d2.begin(), d2.end());
      return d0;
    };
    uint64_t ws_p1 = 0, ws_d1 = 0, ws_p2 = 0, ws_d2 = 0;
    std::vector<float> lg_ref, lg_stg;
    std::vector<uint8_t> sn_ref, sn_stg;
    const auto t_ref = multi_turn(ref_e, nullptr, nullptr, nullptr, nullptr, &lg_ref, &sn_ref);
    const auto t_stg = multi_turn(stg_e, &ws_p1, &ws_d1, &ws_p2, &ws_d2, &lg_stg, &sn_stg);
    check(t_stg == t_ref && lg_stg == lg_ref && sn_stg == sn_ref,
          "qsa_stage=1 (" + tag + "): multi-turn post-round partial-group prefill matches unstaged bit for bit");
    check(ws_p1 > ws_ref && ws_d1 == ws_ref && ws_p2 == ws_p1 && ws_d2 == ws_ref,
          "qsa_stage=1 (" + tag + "): staging workspace held on prefill, released on decode, re-acquired on Turn 2 (" +
              std::to_string(ws_ref) + " ref; " + std::to_string(ws_p1) + " -> " + std::to_string(ws_d1) + " -> " +
              std::to_string(ws_p2) + " -> " + std::to_string(ws_d2) + ")");
  };
  check_stage(FLYX_KV_16, ",qsa_host_store=exact", "bf16+exact");
  check_stage(FLYX_KV_16, "", "bf16+auto");
  check_stage(FLYX_KV_FP8, ",qsa_host_store=exact", "fp8+exact");
  check_stage(FLYX_KV_FP8, "", "fp8+auto");
  check_stage(FLYX_KV_FP8, ",qsa_host_store=q4_0", "fp8+q4_0");
}

// A conversation of one user message.
std::vector<ChatMessage> user_says(const std::string& text) {
  ChatMessage m;
  m.role = "user";
  m.content = text;
  return {m};
}

// A small ChatML template of Qwen's tagged replies (thinking, XML tool calls), standing in for the one a Qwen4 GGUF
// lacks (--chat-template): Qwen4Tokenizer renders in code and is not public.
constexpr const char* kTaggedTemplate = R"({%- if tools %}<|im_start|>system
<tools>{% for t in tools %}{{ t | tojson }}{% endfor %}</tools>
<tool_call>
<function=NAME>
<parameter=NAME>
VALUE
</parameter>
</function>
</tool_call><|im_end|>
{% endif %}{%- for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor %}{%- if add_generation_prompt %}<|im_start|>assistant
{% if enable_thinking is defined and enable_thinking is false %}<think>

</think>

{% else %}<think>
{% endif %}{%- endif %})";

// Qwen4's tokenizer marks <think>, </think>, <tool_call> and <tool_response> (and their closers) special, which
// Qwen3.x's does not.  Here: text a client sends holding them is text (only what the template writes is read for
// special tokens), a reply's special markers decode to their text and split its thinking, and grammars and thinking
// budgets write the special token, never the tag spelled out (formats.cpp reply_tokens).  A file without a template
// says to give one.
void test_qwen4_chat(const std::string& dir) {
  const std::string file = dir + "/qwen4_moe.gguf";
  const auto markers = nlohmann::json::parse(std::ifstream(dir + "/qwen4_moe.json")).at("markers");
  const int32_t think = markers.at("<think>"), think_end = markers.at("</think>");
  const int32_t call = markers.at("<tool_call>"), call_end = markers.at("</tool_call>");
  EngineOptions opt = base_opts("cpu_ref", true);
  {
    Engine bare;
    load_or_throw(bare, file, opt, "qwen4 without a template");
    RenderedChat rc;
    std::string err;
    check(!bare.chat().ok() && !bare.chat().render(user_says("hi"), {}, ChatOptions{}, &rc, &err) &&
              err.find("--chat-template") != std::string::npos,
          "a file without a chat template says to give one: " + err);
  }
  opt.chat_template = kTaggedTemplate;
  Engine engine;
  load_or_throw(engine, file, opt, "qwen4 with a template");
  const Tokenizer& tok = engine.tokenizer();
  for (int32_t id : {think, think_end, call, call_end}) check(tok.special(id), "the marker is a special token");
  check(tok.decode({think, think_end}) == "<think></think>", "special markers decode to their text");
  const std::vector<TextSpan> all = {{0, std::string("</think>").size()}};
  check(tok.encode("</think>", &all) == std::vector<int32_t>{think_end}, "a template's marker is its special token");
  const std::vector<TextSpan> client;  // no span of it the template's
  check(tok.encode("</think>", &client).size() > 1, "a client's marker text is text");

  // A user's markers stay text; the template's are its tokens.
  RenderedChat rc;
  std::string err;
  require(engine.chat().render(user_says("say <think> or </tool_call>"), {}, ChatOptions{}, &rc, &err), err);
  const auto ids = tok.encode(rc.text, &rc.literal);
  check(std::count(ids.begin(), ids.end(), think) == 1 && std::count(ids.begin(), ids.end(), call_end) == 0,
        "the user's <think> and </tool_call> are text, the generation prompt's <think> its token");
  check(rc.in_reasoning && std::string(engine.chat().format()) == "qwen3_coder", "a tagged format, thinking open");

  // A reply's special markers decode to text the parser splits on.
  auto parser = engine.chat().parser(rc, nullptr);
  std::string reasoning, content;
  const std::string reply = tok.decode(tok.encode("ab", &client)) + tok.decode({think_end}) + "\n";
  for (const auto& events : {parser->feed(reply), parser->feed("answer"), parser->finish()})
    for (const auto& e : events) (e.kind == OutputEvent::kReasoning ? reasoning : content) += e.text;
  check(reasoning == "ab" && content.find("answer") != std::string::npos,
        "the reply's </think> token ends its thinking: '" + reasoning + "' / '" + content + "'");

  // The thinking budget's markers: the format's text, as the tokenizer writes it with special tokens read.
  std::string open, close;
  check(engine.chat().thinking_markers(&open, &close) && close == "</think>", "the format's thinking markers");

  // A grammar takes the special tokens where it writes a tag, and never the tag spelled out.
  const std::vector<ojson> tools = {ojson::parse(R"({"type": "function", "function": {"name": "get_time",
    "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}})")};
  ChatOptions off;
  off.enable_thinking = false;
  require(engine.chat().render(user_says("time?"), tools, off, &rc, &err), err);
  ReplyRules rules;
  rules.tools = ReplyRules::kForced;
  rules.forced = "get_time";
  const std::string tag = engine.chat().reply_grammar(tools, rules, rc);
  require(!tag.empty(), "a forced call's grammar");
  Grammar& g = engine.grammar();
  auto admits = [&](const std::vector<int32_t>& reply) {
    std::string why;
    auto m = g.matcher(tag, &why);
    require(m != nullptr, why);
    for (int32_t t : reply)
      if (!m->accept(t)) return false;
    return m->can_end();
  };
  const std::string body = "\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n";
  std::vector<int32_t> with_tokens{call};
  for (int32_t t : tok.encode(body, &client)) with_tokens.push_back(t);
  with_tokens.push_back(call_end);
  check(admits(with_tokens), "a forced call written with the special <tool_call> and </tool_call>");
  check(!admits(tok.encode("<tool_call>" + body + "</tool_call>", &client)), "never the tags spelled out in text");

  // Official Qwen4-35B-A3B.jinja (ggml-org/llama.cpp PR #33626): strict reasoning_effort validation, compact
  // <think></think> without blank lines, <|im_start|>tool\n results, adjacent </tool_call><tool_call>, and atomic
  // special-token XGrammar across kAuto, kRequired, kForced, JSON schema, and JSON+tools.
  static constexpr const char* kOfficialQwen4Template = R"QWEN4_JINJA({%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') == 'text' -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- elif item.get('type') in ('image', 'image_url') -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('video', 'video_url') -%}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('audio', 'audio_url') -%}
                {{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}
            {%- else -%}
                {{- raise_exception('Unexpected content part type ' ~ item.get('type') ~ '. Supported types are text, image, image_url, video, video_url, audio and audio_url.') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is not none -%}
        {{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_reasoning(reasoning) -%}
    {%- if reasoning is string -%}
        {{- reasoning -}}
    {%- elif reasoning is iterable and reasoning is not mapping -%}
        {%- for item in reasoning -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') in (none, 'text') -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- else -%}
                {{- item | tojson -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif reasoning is not none -%}
        {{- reasoning | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tools(tools) -%}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
    {%- for tool in tools -%}
        {%- if tool is not mapping -%}
            {{- raise_exception('Unexpected tool spec ' ~ tool ~ '. Expected a function schema dict.') -}}
        {%- elif tool.get('type') == 'function' and 'function' in tool -%}
            {{- tool | tojson -}}
        {%- elif 'function' in tool -%}
            {{- ({'type': 'function', 'function': tool['function']}) | tojson -}}
        {%- else -%}
            {{- ({'type': 'function', 'function': tool}) | tojson -}}
        {%- endif -%}
        {{- '\n' -}}
    {%- endfor -%}
    {{- '</tools>\n\nIf you choose to call a function, use exactly this format:\n' -}}
    {{- '<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>' -}}
{%- endmacro -%}
{%- macro render_tool_calls(tool_calls) -%}
    {%- for tool_call in tool_calls -%}
        {%- if tool_call.function is mapping -%}
            {%- set name = tool_call.function.get('name', '') -%}
            {%- set arguments = tool_call.function.get('arguments') -%}
        {%- else -%}
            {%- set name = tool_call.get('name', '') -%}
            {%- set arguments = tool_call.get('arguments') -%}
        {%- endif -%}
        {{- '<tool_call>\n<function=' ~ name ~ '>\n' -}}
        {%- if arguments is mapping -%}
            {%- for arg_name, arg_value in arguments | items -%}
                {{- '<parameter=' ~ (arg_name if arg_name is string else arg_name | tojson) ~ '>\n' -}}
                {{- arg_value if arg_value is string else arg_value | tojson -}}
                {{- '\n</parameter>\n' -}}
            {%- endfor -%}
        {%- elif arguments is not none and (arguments is not string or (arguments | trim) != '')  -%}
            {{- raise_exception('Unexpected argument types. Expected dict.') -}}
        {%- endif -%}
        {{- '</function>\n</tool_call>' -}}
    {%- endfor -%}
{%- endmacro -%}
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{%- set preserve_thinking = preserve_thinking | default(true) -%}
{%- if preserve_thinking is not none and preserve_thinking is not boolean -%}
    {{- raise_exception('Unexpected preserve_thinking ' ~ preserve_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set preserve_thinking = true if preserve_thinking is none else preserve_thinking -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}
    {{- '\n\n' -}}
    {{- render_tools(tools) -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}
{%- for message in messages + [none] -%}
    {%- if message is none or message.get('role') != 'tool' -%}
        {%- if not order.unresolved -%}
            {%- set order.pending = order.pending | sort(attribute='position') -%}
        {%- endif -%}
        {%- for item in order.pending -%}
            {%- set order.messages = order.messages + [item.message] -%}
        {%- endfor -%}
        {%- set order.pending = [] -%}
        {%- set order.unresolved = false -%}
        {%- if message is not none -%}
            {%- if message.get('role') == 'assistant' -%}
                {%- set order.call_ids = [] -%}
                {%- for call in message.get('tool_calls') or [] -%}
                    {%- if call is mapping and call.get('id') is not none -%}
                        {%- set order.call_ids = order.call_ids + [call.id | string] -%}
                    {%- endif -%}
                {%- endfor -%}
            {%- endif -%}
            {%- set order.messages = order.messages + [message] -%}
        {%- endif -%}
    {%- else -%}
        {%- set content = message.get('content') -%}
        {%- if content is iterable and content is not string and content is not mapping -%}
            {%- for part in content -%}
                {%- if part is not string and (part is not mapping or part.get('type') != 'text') -%}
                    {%- set order.unresolved = true -%}
                {%- endif -%}
            {%- endfor -%}
        {%- elif content is not none and content is not string -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set cid = message.get('tool_call_id') -%}
        {%- set match = namespace(position=none) -%}
        {%- for call_id in order.call_ids -%}
            {%- if cid is not none and call_id == (cid | string) and match.position is none -%}
                {%- set match.position = loop.index0 -%}
            {%- endif -%}
        {%- endfor -%}
        {%- if match.position is none -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set order.pending = order.pending + [{'position': match.position, 'message': message}] -%}
    {%- endif -%}
{%- endfor -%}
{%- set messages = order.messages -%}
{%- set ns = namespace(last_user=-1) -%}
{%- if not preserve_thinking -%}
    {%- for message in messages -%}
        {%- if message.get('role') == 'user' -%}
            {%- set ns.last_user = loop.index0 -%}
        {%- endif -%}
    {%- endfor -%}
{%- endif -%}
{%- for message in messages -%}
    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
    {%- if role in ('system', 'user') -%}
        {{- '<|im_start|>' + role + '\n' + render_content(message.get('content')) + '<|im_end|>\n' -}}
    {%- elif role == 'assistant' -%}
        {%- if not preserve_thinking and loop.index0 < ns.last_user -%}
            {%- set reasoning = '' -%}
        {%- elif 'reasoning_content' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning_content']) | trim -%}
        {%- elif 'reasoning' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning']) | trim -%}
        {%- else -%}
            {%- set reasoning = '' -%}
        {%- endif -%}
        {%- set content = render_content(message.get('content')) | trim -%}
        {{- '<|im_start|>assistant\n' -}}
        {%- generation -%}
        {{- '<think>' + reasoning + '</think>' + content -}}
        {%- if message.get('tool_calls') -%}
            {{- render_tool_calls(message['tool_calls']) -}}
        {%- endif -%}
        {{- '<|im_end|>' -}}
        {%- endgeneration -%}
        {{- '\n' -}}
    {%- elif role == 'tool' -%}
        {{- '<|im_start|>tool\n' + render_content(message.get('content')) + '\n<|im_end|>\n' -}}
    {%- else -%}
        {{- raise_exception('Unexpected message role ' ~ message.get('role') ~ '. Supported roles are system, developer, user, assistant and tool.') -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {{- '<think>' -}}
    {%- if effort == 'off' -%}
        {{- '</think>' -}}
    {%- endif -%}
{%- endif -%})QWEN4_JINJA";

  EngineOptions q4_opt = base_opts("cpu_ref", true);
  q4_opt.chat_template = kOfficialQwen4Template;
  Engine q4;
  load_or_throw(q4, file, q4_opt, "qwen4 with official Qwen4-35B-A3B.jinja");
  const Tokenizer& q4_tok = q4.tokenizer();
  check(q4.chat().ok() && std::string(q4.chat().format()) == "qwen3_coder",
        "official Qwen4 template loads as qwen3_coder");

  // Thinking on / off and reasoning_effort normalization against strict Qwen4 effort levels.
  struct EffortCase {
    bool enable_thinking;
    const char* effort;
    const char* want_effort;
    bool want_in_reasoning;
  };
  const EffortCase cases[] = {
      {true, nullptr, "high", true},
      {false, nullptr, "off", false},
      {false, "off", "off", false},
      {false, "none", "off", false},
      {true, "minimal", "low", true},
      {true, "low", "low", true},
      {true, "medium", "high", true},
      {true, "high", "high", true},
      {true, "xhigh", "xhigh", true},
      {true, "max", "xhigh", true},
      {false, "high", "off", false},
      {true, "off", "high", true},
  };
  for (const EffortCase& tc : cases) {
    ChatOptions co;
    co.enable_thinking = tc.enable_thinking;
    if (tc.effort) co.kwargs["reasoning_effort"] = tc.effort;
    RenderedChat r;
    err.clear();
    const bool ok = q4.chat().render(user_says("hi"), {}, co, &r, &err);
    const std::string want_sys = std::string("Reasoning effort is set to ") + tc.want_effort + ".";
    const std::string want_tail = tc.want_in_reasoning ? "<|im_start|>assistant\n<think>"
                                                       : "<|im_start|>assistant\n<think></think>";
    check(ok && r.in_reasoning == tc.want_in_reasoning && r.text.find(want_sys) != std::string::npos &&
              r.text.ends_with(want_tail),
          std::string("official Qwen4 effort case (think=") + (tc.enable_thinking ? "1" : "0") +
              ", effort=" + (tc.effort ? tc.effort : "<none>") + "): " + err);
  }
  {
    ChatOptions bad;
    bad.kwargs["reasoning_effort"] = "bogus";
    RenderedChat r;
    err.clear();
    check(!q4.chat().render(user_says("hi"), {}, bad, &r, &err) && !err.empty(),
          "official Qwen4 template still rejects unknown reasoning_effort strings");
  }

  // Tool-call and <|im_start|>tool\n round trip with tool_call_id reordering.
  {
    std::vector<ChatMessage> msgs = user_says("check");
    ChatMessage asst;
    asst.role = "assistant";
    asst.reasoning = "plan";
    asst.tool_calls = {{"c1", "get_time", {{"tz", "UTC"}}}, {"c2", "get_weather", {{"city", "Paris"}}}};
    msgs.push_back(asst);
    ChatMessage t2;
    t2.role = "tool";
    t2.tool_call_id = "c2";
    t2.content = "sunny";
    ChatMessage t1;
    t1.role = "tool";
    t1.tool_call_id = "c1";
    t1.content = "12:00";
    msgs.push_back(t2);
    msgs.push_back(t1);
    RenderedChat r;
    err.clear();
    require(q4.chat().render(msgs, tools, ChatOptions{}, &r, &err), err);
    const size_t p1 = r.text.find("<|im_start|>tool\n12:00\n<|im_end|>\n");
    const size_t p2 = r.text.find("<|im_start|>tool\nsunny\n<|im_end|>\n");
    check(p1 != std::string::npos && p2 != std::string::npos && p1 < p2 &&
              r.text.find("<think>plan</think><tool_call>\n<function=get_time>") != std::string::npos &&
              r.text.find("</tool_call><tool_call>\n<function=get_weather>") != std::string::npos,
          "official Qwen4 template renders compact think, adjacent calls, and reordered <|im_start|>tool\\n blocks");
  }

  // Compact reply parsing (0 newlines after </think>, adjacent </tool_call><tool_call>).
  const std::vector<ojson> two_tools = {
      tools[0],
      ojson::parse(R"({"type": "function", "function": {"name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})")};
  {
    RenderedChat r;
    require(q4.chat().render(user_says("both?"), two_tools, ChatOptions{}, &r, &err), err);
    check(r.in_reasoning, "official Qwen4 default prompt leaves <think> open");
    auto p = q4.chat().parser(r, &two_tools);
    const std::string reply_text =
        "plan</think><tool_call>\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    std::string got_r, got_c;
    std::vector<std::string> got_calls;
    for (const auto& evs : {p->feed(reply_text), p->finish()})
      for (const auto& e : evs) {
        if (e.kind == OutputEvent::kReasoning) got_r += e.text;
        else if (e.kind == OutputEvent::kContent) got_c += e.text;
        else if (e.kind == OutputEvent::kToolCall) got_calls.push_back(e.call.name);
      }
    check(got_r == "plan" && got_c.empty() && got_calls == std::vector<std::string>{"get_time", "get_weather"},
          "compact </think> + adjacent </tool_call><tool_call> parse cleanly");
  }

  // Atomic special-token XGrammar across kAuto, kRequired (parallel on/off), kForced, JSON, and JSON+tools.
  {
    RenderedChat r;
    require(q4.chat().render(user_says("go"), two_tools, ChatOptions{}, &r, &err), err);
    Grammar& q4_g = q4.grammar();
    auto append_text = [&](std::vector<int32_t>* dst, const std::string& s) {
      for (int32_t id : q4_tok.encode(s, &client)) dst->push_back(id);
    };
    auto build_call = [&](const std::string& inner) {
      std::vector<int32_t> v{call};
      append_text(&v, inner);
      v.push_back(call_end);
      return v;
    };
    auto concat = [](std::initializer_list<std::vector<int32_t>> parts) {
      std::vector<int32_t> out;
      for (const auto& part : parts) out.insert(out.end(), part.begin(), part.end());
      return out;
    };
    auto check_grammar = [&](const char* label, const ReplyRules& rr, const std::vector<ojson>& tlist,
                             const std::vector<int32_t>& seq, bool want) {
      const std::string gr = q4.chat().reply_grammar(tlist, rr, r);
      require(!gr.empty(), std::string(label) + ": non-empty grammar");
      std::string why;
      auto m = q4_g.matcher(gr, &why);
      require(m != nullptr, std::string(label) + ": compile failed: " + why);
      bool ok = true;
      for (int32_t id : seq) {
        if (!m->accept(id)) {
          ok = false;
          break;
        }
      }
      if (ok) ok = m->can_end();
      check(ok == want, std::string("official Qwen4 atomic grammar ") + label);
    };
    std::vector<int32_t> plan_end;
    append_text(&plan_end, "plan");
    plan_end.push_back(think_end);
    const auto call_time = build_call("\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n");
    const auto call_weather =
        build_call("\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n");
    const auto plain_hi = q4_tok.encode("hello", &client);
    const auto nl = q4_tok.encode("\n", &client);
    const auto json_ok = q4_tok.encode(R"({"tz":"UTC"})", &client);
    const auto spelled_call =
        q4_tok.encode("<tool_call>\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n</tool_call>",
                      &client);

    ReplyRules r_auto;
    r_auto.tools = ReplyRules::kAuto;
    check_grammar("kAuto: compact text", r_auto, two_tools, concat({plan_end, plain_hi}), true);
    check_grammar("kAuto: compact atomic call", r_auto, two_tools, concat({plan_end, call_time}), true);
    check_grammar("kAuto: adjacent atomic calls", r_auto, two_tools, concat({plan_end, call_time, call_weather}), true);
    check_grammar("kAuto: rejects spelled-out <tool_call>", r_auto, two_tools, concat({plan_end, spelled_call}), false);

    ReplyRules r_req;
    r_req.tools = ReplyRules::kRequired;
    check_grammar("kRequired: adjacent atomic calls", r_req, two_tools, concat({plan_end, call_time, call_weather}),
                  true);
    check_grammar("kRequired: rejects text only", r_req, two_tools, concat({plan_end, plain_hi}), false);

    ReplyRules r_req_single = r_req;
    r_req_single.parallel = false;
    check_grammar("kRequired single: one atomic call", r_req_single, two_tools, concat({plan_end, call_time}), true);
    check_grammar("kRequired single: rejects two adjacent calls", r_req_single, two_tools,
                  concat({plan_end, call_time, call_weather}), false);

    ReplyRules r_forced;
    r_forced.tools = ReplyRules::kForced;
    r_forced.forced = "get_time";
    check_grammar("kForced: compact atomic call", r_forced, two_tools, concat({plan_end, call_time}), true);
    check_grammar("kForced: rejects other tool", r_forced, two_tools, concat({plan_end, call_weather}), false);

    ReplyRules r_json;
    r_json.json = true;
    r_json.schema = ojson::parse(
        R"({"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"],"additionalProperties":false})");
    check_grammar("JSON: compact 0-newline after </think>", r_json, {}, concat({plan_end, json_ok}), true);
    check_grammar("JSON: newline after </think>", r_json, {}, concat({plan_end, nl, json_ok}), true);

    ReplyRules r_both = r_json;
    r_both.tools = ReplyRules::kAuto;
    r_both.parallel = true;
    check_grammar("JSON+tools: compact JSON answer", r_both, two_tools, concat({plan_end, json_ok}), true);
    check_grammar("JSON+tools: adjacent atomic calls", r_both, two_tools, concat({plan_end, call_time, call_weather}),
                  true);
    check_grammar("JSON+tools: newline atomic calls", r_both, two_tools,
                  concat({plan_end, call_time, nl, call_weather}), true);
    check_grammar("JSON+tools: rejects plain text", r_both, two_tools, concat({plan_end, plain_hi}), false);
  }
}

void test_official_moe(const std::string& dir, const std::string& backend, bool fused) {
  const std::string path = dir + "/qwen4exp_official_moe.gguf";
  std::vector<int32_t> prompt;
  for (int i = 0; i < 24; ++i) prompt.push_back((i * 37 + 11) % 250);
  struct Trace {
    std::vector<int32_t> tokens;
    std::vector<std::vector<int32_t>> drafts;
    std::vector<int32_t> accepted;
    bool operator==(const Trace&) const = default;
  };
  for (const bool sampled : {false, true}) {
    auto run = [&](bool draft, bool graphs, bool adapt) {
      auto options = base_opts(backend, fused);
      options.drafter = draft ? "mtp" : "none";
      options.width = draft ? 3 : 0;
      options.kv_method = "exact";
      options.lookup = options.adaptive = false;
      options.lookup_given = options.adaptive_given = true;
      if (backend == "cuda") {
        options.gpu_experts = 128;
        options.backend_options += ",expert_path=cpu,expert_profile=0,qsa_host=0";
        if (!adapt) options.backend_options += ",expert_adapt=0";
        if (!graphs) options.backend_options += ",graphs=0";
      }
      Engine engine;
      load_or_throw(engine, path, options, "official Qwen4 MoE");
      Session session(&engine);
      std::string error;
      require(session.init(&error), error);
      const auto* api = engine.api();
      flyx_gen_params gen{};
      gen.temperature = sampled ? .8f : 0.f;
      gen.top_p = 1.f;
      gen.seed = 4242;
      flyx_round_result result{};
      require(api->prefill(engine.prefill_plan(), session.seq(), prompt.data(), int(prompt.size()), &gen) == 0,
              api->last_error());
      require(api->read(session.seq(), &result) == 0 && result.n_tokens == 1, "read the MoE prompt anchor");
      Trace trace;
      trace.tokens.push_back(result.tokens[0]);
      for (int i = 0, rounds = draft ? 6 : 24; i < rounds; ++i) {
        require(api->launch(engine.round_plan(0), session.seq(), &gen) == 0, api->last_error());
        require(api->read(session.seq(), &result) == 0, api->last_error());
        require(!draft || result.n_drafts == 3, "the MoE MTP executed three draft steps");
        trace.tokens.insert(trace.tokens.end(), result.tokens, result.tokens + result.n_tokens);
        if (draft) {
          trace.drafts.emplace_back(result.drafts, result.drafts + result.n_drafts);
          trace.accepted.push_back(result.n_accepted);
        }
      }
      if (backend == "cuda" && draft && graphs) {
        flyx_graph_stats stats{};
        require(api->graph_stats && api->graph_stats(session.seq(), &stats) == 0, "read SplitRound statistics");
        check(stats.captured > 0 && stats.from_graph == 6 && stats.without_graph == 0,
              "CPU cold experts in the Qwen4 MTP draft capture and replay split graphs");
      }
      return trace;
    };
    const auto plain = run(false, false, false).tokens;
    for (bool adapt : {false, true}) {
      if (adapt && backend != "cuda") continue;
      const auto eager = run(true, false, adapt);
      check(plain.size() >= eager.tokens.size() && std::equal(eager.tokens.begin(), eager.tokens.end(), plain.begin()),
            "official Qwen4 MoE MTP reproduces plain decoding");
      if (backend == "cuda")
        check(run(true, true, adapt) == eager,
              adapt ? "MTP split graphs with adaptation reproduce eager drafts, acceptance and output"
                    : "MTP split graphs without adaptation reproduce eager drafts, acceptance and output");
    }
  }
}

void test_default_expert_prior(const std::string& dir) {
  // Model-owned Qwen3.8-Flash-Next routing prior table (ABI 66 flyx_moe_block::expert_prior).
  constexpr uint64_t known_router_first = 0x03ce13aa144af275ull;
  constexpr uint64_t known_router_last = 0xa6591a8e98ccf275ull;
  for (uint64_t fp : {known_router_first, known_router_last}) {
    const auto prior = models::qwen4exp::default_expert_scores(fp, 512);
    check(prior.size() == 512 && std::any_of(prior.begin(), prior.end(), [](uint16_t n) { return n > 0; }),
          "Flash-Next router has trained routing count prior in models/qwen4exp/");
  }
  check(models::qwen4exp::default_expert_scores(known_router_first + 1, 512).empty() &&
            models::qwen4exp::default_expert_scores(known_router_first, 256).empty(),
        "unrecognized router or expert count returns empty prior");
  // Qwen4-35B-A3B's table: layer 0's router and the MTP layer's (unsloth's UD-IQ4_XS, UD-Q4_K_XL and UD-Q5_K_XL store
  // the routers as the same F32 bytes, so one row set covers them).
  constexpr uint64_t qwen4_35b_first = 0xf8fd99ce409b9975ull;
  constexpr uint64_t qwen4_35b_mtp = 0xde6ec50937659975ull;
  for (uint64_t fp : {qwen4_35b_first, qwen4_35b_mtp}) {
    const auto prior = models::qwen4exp::default_expert_scores(fp, 256);
    check(prior.size() == 256 && std::any_of(prior.begin(), prior.end(), [](uint16_t n) { return n > 0; }),
          "Qwen4-35B-A3B router has trained routing count prior in models/qwen4exp/");
  }
  check(models::qwen4exp::default_expert_scores(qwen4_35b_first, 512).empty() &&
            models::qwen4exp::default_expert_scores(qwen4_35b_first + 1, 256).empty(),
        "a Qwen4-35B-A3B router at another expert count, or an unknown 256-expert router, returns empty prior");

  // Synthetic tiny Qwen4Exp model must not spuriously match a bundled router.
  ModelFile mf;
  std::string err;
  require(mf.open(dir + "/qwen4exp_parent.gguf", &err), "open tiny qwen4exp_parent ModelFile: " + err);
  interfaces::ModelOptions mo;
  auto mod = models::qwen4exp::open(mf, mo, &err);
  require(mod != nullptr, "open tiny qwen4exp_parent model: " + err);
  int moe_blocks = 0;
  bool all_null = true;
  const auto& desc = mod->desc();
  for (int i = 0; i < desc.n_blocks; ++i)
    if (desc.blocks[i].kind == FLYX_BLOCK_MOE) {
      ++moe_blocks;
      if (desc.blocks[i].moe.expert_prior != nullptr) all_null = false;
    }
  check(moe_blocks > 0 && all_null, "synthetic tiny qwen4exp leaves flyx_moe_block::expert_prior NULL");
}

// The core's reads of the file at load (EngineOptions::load_reads = 1, as FLYX_LOAD_READS=on: every range from the
// disk) on MoE experts, where expert_ahead queues expert_mat's chunks before pass 1 and expert_mat takes them: the
// separately stored GGML-block experts of qwen4exp_wide at full residency and on the mapped path (planes of a 2 MiB
// page and more: no CPU path, so no host-commit guard), and qwen4exp_nvfp4's NVFP4 experts at full residency.  Every
// expert tensor's bytes come from the core's reads and no byte is read twice (a chunk queued ahead and then asked
// otherwise is read again), with the mapping's tokens.  Where the model file does not open unbuffered: skipped.
void test_load_reads(const std::string& dir) {
  std::vector<int32_t> prompt;
  for (int i = 0; i < 45; ++i) prompt.push_back((i * 37 + 11) % 250);
  const auto greedy = make_text_req(prompt, 24, false);
  struct Case {
    std::string file, options;
    bool mapped;  // the split leaves experts on mapped host pages
  };
  const std::vector<Case> cases = {{"qwen4exp_wide", "", false},
                                   {"qwen4exp_wide", ",gpu_experts=8", true},
                                   {"qwen4exp_wide", ",gpu_experts=0", true},
                                   {"qwen4exp_nvfp4", "", false}};
  std::string want_file;
  std::vector<int32_t> want;
  for (const Case& c : cases) {
    const std::string path = dir + "/" + c.file + ".gguf";
    {
      os::MappedFile f;
      std::string err;
      require(f.open(path, &err), c.file + " maps: " + err);
      if (!f.open_unbuffered()) {
        std::printf("  --   load reads: %s does not open unbuffered here\n", path.c_str());
        continue;
      }
    }
    auto load = [&](Engine& e, int reads) {
      EngineOptions opt;
      opt.backend = "cuda";
      opt.backend_options = "head_cert=0,expert_profile=0" + c.options;
      opt.prefill_chunk = 32;
      opt.max_ctx = 128;
      opt.load_reads = reads;
      load_or_throw(e, path, opt, c.file + c.options + (reads > 0 ? ", the core's reads" : ", the mapping"));
    };
    if (want_file != c.file) {  // the mapping's tokens at full residency
      Engine plain;
      load(plain, -1);
      check(!plain.load_reads().offered, c.file + ": load_reads=-1 reads the mapping");
      want = fresh_generate(plain, greedy);
      want_file = c.file;
    }
    Engine e;
    load(e, 1);
    const std::string what = c.file + (c.options.empty() ? " at full residency" : c.options);
    if (c.mapped) {
      flyx_open_options oo{};
      const std::string all = "head_cert=0,expert_profile=0" + c.options;
      oo.options = all.c_str();
      flyx_load_estimate est{};
      require(e.api()->estimate_load && e.api()->estimate_load(&e.model().desc(), &oo, 8ull << 30, 16ull << 30,
                                                               &est) == 0,
              "estimate_load (" + what + ")");
      check(est.experts_per_layer > 0 && !est.cpu_experts, what + ": mapped pages, not the CPU path");
    }
    const LoadReads::Record& rec = e.load_reads();
    const flyx_model_desc& d = e.model().desc();
    std::set<int> experts;
    for (int i = 0; i < d.n_blocks; ++i) {
      if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
      const flyx_moe_block& m = d.blocks[i].moe;
      for (const int w : {m.gate, m.up, m.down, m.gate_up})
        if (w >= 0 && w < d.n_weights && d.weights[w].t) experts.insert(w);
    }
    uint64_t bytes = 0, read = 0;
    for (const int w : experts) {
      const flyx_tensor_view* v = d.weights[w].t;
      bytes += uint64_t(v->nbytes);
      read += rec.served_within(v->data, uint64_t(v->nbytes));
    }
    const LoadReads::Report& r = rec.report;
    check(rec.offered && r.reads > 0 && r.failed == 0,
          what + ": the core read " + std::to_string(r.reads) + " ranges, " + std::to_string(r.read_bytes) + " bytes (" +
              std::to_string(r.failed) + " failed, " + std::to_string(r.declined) + " declined)");
    check(!experts.empty() && read == bytes, what + ": every byte of its " + std::to_string(experts.size()) +
                                                 " expert tensors from the core's reads (" + std::to_string(read) +
                                                 " of " + std::to_string(bytes) + ")");
    check(r.repeated == 0, what + ": no byte read twice (" + std::to_string(r.repeated_bytes) + " bytes in " +
                               std::to_string(r.repeated) + " reads)");
    // A range queued ahead that no copy takes (the two of expert_ahead and expert_mat disagreeing) is given back
    // unwaited: a get of another range misses it, whatever the reader got to by then.
    check(r.untaken == 0, what + ": every range begun was taken (" + std::to_string(r.untaken) + " ranges, " +
                              std::to_string(r.untaken_bytes) + " bytes, never taken)");
    check(fresh_generate(e, greedy) == want, what + ": the mapping's greedy tokens");
  }
}

// ---- rounds of several sequences on a stack of hyper-connections (regions/batch_hc.cpp) ---------------------------

// stderr into a file while it lives (the backend's report as a model closes).
class StderrCapture {
 public:
  explicit StderrCapture(const std::filesystem::path& file) : file_(file) {
    std::fflush(stderr);
#ifdef _WIN32
    saved_ = _dup(2);
    const int fd = _open(file.string().c_str(), _O_CREAT | _O_TRUNC | _O_WRONLY, 0644);
    _dup2(fd, 2);
    _close(fd);
#else
    saved_ = dup(2);
    const int fd = open(file.string().c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    dup2(fd, 2);
    close(fd);
#endif
  }
  ~StderrCapture() { finish(); }
  std::string finish() {
    if (saved_ >= 0) {
      std::fflush(stderr);
#ifdef _WIN32
      _dup2(saved_, 2);
      _close(saved_);
#else
      dup2(saved_, 2);
      close(saved_);
#endif
      saved_ = -1;
    }
    std::ifstream in(file_);
    return std::string(std::istreambuf_iterator<char>(in), {});
  }

 private:
  std::filesystem::path file_;
  int saved_ = -1;
};

// The rounds of several sequences a model ran with their rows together, by the backend's own report as its model
// closes (verbose), summed over the report's lines: 0 where it says none.
long shared_rounds_reported(const std::string& log) {
  const std::string key = " rounds of several sequences";
  long total = 0;
  for (size_t at = log.find(key); at != std::string::npos; at = log.find(key, at + 1)) {
    size_t b = at;
    while (b > 0 && log[b - 1] >= '0' && log[b - 1] <= '9') --b;
    if (b < at) total += std::stol(log.substr(b, at - b));
  }
  return total;
}

// A sequence of a round several sequences run together: its prompt, its rounds' plan (plain decoding, the MTP
// layer's width, or a lookup plan with the drafts each round is given) and its request.
struct RoundMember {
  std::vector<int32_t> prompt;
  flyx_plan* plan = nullptr;
  int given = 0;        // a lookup plan's drafts a round
  flyx_gen_params g{};  // sampling, penalties, limit
  bool masked = false;  // each round's first row chooses among the even tokens only
  bool oracle = false;  // its drafter drafts the tokens plain greedy decoding gives it, one in seven of them changed
};

flyx_gen_params greedy_params() {
  flyx_gen_params g{};
  g.top_p = 1.f;
  return g;
}

std::vector<int32_t> seeded_prompt(int n, int first, int step) {
  std::vector<int32_t> p(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) p[size_t(i)] = first + (i * step) % 150;
  return p;
}

flyx_plan* round_plan_of(Engine& e, int drafts) {
  for (size_t i = 0; i < e.widths().size(); ++i)
    if (e.widths()[i] == drafts) return e.round_plan(i);
  throw std::runtime_error("no round of " + std::to_string(drafts) + " drafts");
}

flyx_plan* lookup_plan_of(Engine& e, int drafts) {
  for (size_t i = 0; i < e.lookup_widths().size(); ++i)
    if (e.lookup_widths()[i] == drafts) return e.lookup_plan(i);
  throw std::runtime_error("no lookup round of " + std::to_string(drafts) + " drafts");
}

// Two ring entries of one round: the same tokens, drafts, accepted count, position and stop.
bool same_entry(const flyx_round_result& x, const flyx_round_result& y) {
  return x.n_tokens == y.n_tokens && x.n_accepted == y.n_accepted && x.position == y.position &&
         x.stopped == y.stopped && x.n_drafts == y.n_drafts &&
         std::equal(x.tokens, x.tokens + x.n_tokens, y.tokens) &&
         std::equal(x.drafts, x.drafts + x.n_drafts, y.drafts);
}

// A sequence's state as a checkpoint of it saves it (its K/V, index keys and groups, gated delta nets, PLE window,
// the MTP layer's cache and ring): the bytes into `out`; the checkpoint's position, or -1.
int saved_state(const flyx_backend_api* api, flyx_seq* s, std::vector<uint8_t>* out) {
  const int pos = api->checkpoint(s, 0);
  uint64_t bytes = 0;
  if (pos < 0 || api->snapshot_bytes(s, 0, 0, &bytes) != 0) return -1;
  out->resize(size_t(bytes));
  void* at = out->data();
  const flyx_host_pieces pieces{&at, 1, 0, std::max<uint64_t>(4096, bytes)};
  return api->snapshot_save(s, 0, 0, &pieces, bytes) == pos ? pos : -1;
}

// A session at the end of `prompt` (passes of 32 rows at most, the last one choosing the first token by g): its
// position and that token into *position and *next.
std::unique_ptr<Session> prompted_session(Engine* e, const std::vector<int32_t>& prompt, const flyx_gen_params& g,
                                          const std::string& what, int* position, int32_t* next) {
  const auto* api = e->api();
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  auto s = std::make_unique<Session>(e);
  std::string err;
  if (!s->init(&err)) throw std::runtime_error(what + ": session: " + err);
  if (g.presence_penalty != 0.f || g.frequency_penalty != 0.f)
    must(api->set_reply(s->seq(), nullptr, 0) == 0, "set_reply");
  const int P = int(prompt.size());
  for (int done = 0; done < P;) {
    const int k = std::min(32, P - done);
    must(api->prefill(e->prefill_plan(), s->seq(), prompt.data() + done, k, done + k == P ? &g : nullptr) == 0,
         "prefill");
    done += k;
  }
  flyx_round_result r{};
  must(api->read(s->seq(), &r) == 0, "the first token");
  *position = r.position;
  *next = r.tokens[0];
  return s;
}

// Rounds of several sequences (launch_batch): the sequences, each at the end of its own prompt, run `rounds` rounds
// together, each by its own plan and request, and each gets, round after round, the ring entry (tokens, drafts, how
// many accepted, position, stopped) the same rounds give it alone, and is left in the state they leave it in alone:
// the bytes a checkpoint of it saves.  rewind_at: before that round every sequence goes back to where its last
// round started, with another anchor; checkpoint_at and restore_at: the state every sequence keeps before the one
// round, it takes back before the other.  Returns the rounds launched together.
int shared_rounds(Engine* e, const std::vector<RoundMember>& members, const std::string& what, int rounds = 12,
                  int rewind_at = -1, int checkpoint_at = -1, int restore_at = -1) {
  const auto* api = e->api();
  const size_t n = members.size();
  const int vocab = e->model().desc().vocab;
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  struct Seq {
    std::unique_ptr<Session> s;
    int position = 0, before = 0;  // the tokens in its state, and before its last round
    int32_t next = 0, anchor = 0;  // its next input, and its last round's
    int kept = -1;                 // its checkpoint's position and next input
    int32_t kept_next = 0;
    std::vector<int32_t> drafts;   // a lookup round's
  };
  auto start = [&](Seq& q, const RoundMember& m, const flyx_gen_params& g) {
    q.s = prompted_session(e, m.prompt, g, what, &q.position, &q.next);
  };
  // A lookup sequence's reply by plain greedy rounds: its rounds are given those tokens as drafts, one in five of
  // them changed, so that a round accepts some of its drafts and rejects the rest.  A sequence with an oracle: its
  // drafter's drafts are that reply's tokens, one in seven changed.
  std::vector<std::vector<int32_t>> reply(n), oracle(n);
  std::vector<std::vector<uint32_t>> mask(n);
  for (size_t i = 0; i < n; ++i) {
    if (members[i].masked) mask[i].assign(size_t(vocab + 31) / 32, 0x55555555u);
    if (members[i].given <= 0 && !members[i].oracle) continue;
    must(e->widths()[0] == 0, "the engine's first round is plain decoding");
    const flyx_gen_params g = greedy_params();
    Seq q;
    start(q, members[i], g);
    reply[i].push_back(q.next);
    const int each = members[i].oracle ? 8 : members[i].given + 1;  // a round's tokens at most
    for (int t = 0; t < (rounds + 2) * each; ++t) {
      flyx_round_result r{};
      must(api->launch(e->round_plan(0), q.s->seq(), &g) == 0 && api->read(q.s->seq(), &r) == 0, "a plain round");
      reply[i].push_back(r.tokens[0]);
    }
    if (!members[i].oracle) continue;
    oracle[i] = members[i].prompt;  // a draft for position p is oracle[p]
    for (const int32_t t : reply[i]) oracle[i].push_back(oracle[i].size() % 7 == 3 ? (t + 1) % 240 : t);
  }
  auto params = [&](Seq& q, size_t i) {
    flyx_gen_params g = members[i].g;
    if (members[i].masked) g.mask = mask[i].data();
    if (members[i].given > 0) {
      const int P = int(members[i].prompt.size());
      q.drafts.assign(size_t(members[i].given), 0);
      for (int j = 0; j < members[i].given; ++j) {
        const int at = q.position + 1 + j;  // the position the draft is for
        const size_t k = size_t(at - P);
        int32_t d = k < reply[i].size() ? reply[i][k] : 0;
        if (at % 5 == 2) d = (d + 1) % 240;
        q.drafts[size_t(j)] = d;
      }
      g.drafts = q.drafts.data();
      g.n_drafts = members[i].given;
      g.drafts_at = q.position + 1;
    }
    return g;
  };
  std::vector<Seq> alone(n), together(n);
  std::vector<flyx_plan*> plans(n);
  std::vector<flyx_seq*> seqs(n);
  for (size_t i = 0; i < n; ++i) {
    start(alone[i], members[i], members[i].g);
    start(together[i], members[i], members[i].g);
    plans[i] = members[i].plan;
    seqs[i] = together[i].s->seq();
    if (members[i].oracle)
      for (Seq* q : {&alone[i], &together[i]})
        must(api->set_oracle(q->s->seq(), oracle[i].data(), int32_t(oracle[i].size())) == 0, "set_oracle");
  }
  int launched = 0, same = 0, total = 0, accepted = 0, stopped = 0;
  for (int r = 0; r < rounds; ++r) {
    for (auto* set : {&alone, &together})
      for (Seq& q : *set) {
        flyx_seq* s = q.s->seq();
        if (r == rewind_at) {
          const int32_t anchor = (q.anchor + 1) % 240;
          must(api->rewind(s, q.before, anchor) == 1, "a rewind into the last round");
          q.position = q.before;
          q.next = anchor;
        }
        if (r == checkpoint_at) {
          q.kept = api->checkpoint(s, 0);
          must(q.kept == q.position, "a checkpoint between rounds");
          q.kept_next = q.next;
        }
        if (r == restore_at) {
          must(api->restore(s, 0, q.kept_next) == q.kept, "the checkpoint restored");
          q.position = q.kept;
          q.next = q.kept_next;
        }
      }
    std::vector<flyx_gen_params> ga(n), gb(n);
    std::vector<const flyx_gen_params*> gens(n);
    std::vector<flyx_round_result> a(n), b(n);
    for (size_t i = 0; i < n; ++i) {
      ga[i] = params(alone[i], i);
      must(api->launch(plans[i], alone[i].s->seq(), &ga[i]) == 0 && api->read(alone[i].s->seq(), &a[i]) == 0,
           "a round alone");
      gb[i] = params(together[i], i);
      gens[i] = &gb[i];
    }
    must(api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(n)) == 0, "launch_batch");
    ++launched;
    for (size_t i = 0; i < n; ++i) must(api->read(seqs[i], &b[i]) == 0, "a round's entry");
    for (size_t i = 0; i < n; ++i, ++total) {
      const flyx_round_result &x = a[i], &y = b[i];
      same += same_entry(x, y);
      accepted += x.n_accepted;
      stopped += x.stopped;
      const std::pair<Seq*, const flyx_round_result*> ends[2] = {{&alone[i], &x}, {&together[i], &y}};
      for (const auto& [q, res] : ends) {
        q->before = q->position;
        q->anchor = q->next;
        q->position = res->position;
        if (res->n_tokens > 0) q->next = res->tokens[res->n_tokens - 1];
      }
    }
  }
  bool rooms = true;
  for (size_t i = 0; i < n; ++i) {
    flyx_graph_stats st{};
    if (api->graph_stats && api->graph_stats(seqs[i], &st) == 0) rooms = rooms && st.held <= st.room;
  }
  // Each sequence's state after its rounds: a checkpoint of it saved, byte for byte the one of the sequence that ran
  // the rounds alone (equal tokens alone would not show a cache row, a state or a window written amiss).
  int states = 0;
  for (size_t i = 0; i < n; ++i) {
    std::vector<uint8_t> x, y;
    const int px = saved_state(api, alone[i].s->seq(), &x), py = saved_state(api, together[i].s->seq(), &y);
    must(px >= 0 && py >= 0, "a checkpoint's bytes");
    states += px == py && x == y;
  }
  check(total > 0 && same == total && rooms,
        what + ": each sequence gets what it gets alone (" + std::to_string(same) + " of " + std::to_string(total) +
            " ring entries, " + std::to_string(accepted) + " drafts accepted, " + std::to_string(stopped) +
            " stopped), its graphs within its room");
  check(states == int(n), what + ": each sequence's state is the one its rounds alone leave (" +
                              std::to_string(states) + " of " + std::to_string(n) + " checkpoints, byte for byte)");
  return launched;
}

// Rounds of several sequences whose members change from round to round (launch_batch): each round a seeded choice
// of the sequences that run it together (two of them to all), their order, the plan each runs it by (FLYX_MAX_ROWS
// rows in all at most), and of the others the ones that run a round alone meanwhile.  Every sequence gets, round
// after round, the ring entry the same rounds give its twin, whose rounds all run alone, and ends in its twin's
// state (a checkpoint's bytes).  widths: the plans to choose among, by their drafts (Engine::widths), plain
// decoding (0) among them.  Returns the rounds launched together.
int mixed_rounds(Engine* e, const std::vector<std::vector<int32_t>>& prompts, const std::vector<int>& widths,
                 const std::string& what, int rounds, uint32_t seed) {
  const auto* api = e->api();
  const size_t n = prompts.size();
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  std::vector<flyx_plan*> plan_of;
  for (const int w : widths) plan_of.push_back(round_plan_of(*e, w));
  flyx_gen_params seeded = greedy_params();
  seeded.temperature = 1.f;
  seeded.seed = 11;
  struct Seq {
    std::unique_ptr<Session> s;
    int position = 0;
    int32_t next = 0;
    flyx_gen_params g{};
  };
  std::vector<Seq> alone(n), together(n);
  for (size_t i = 0; i < n; ++i)
    for (Seq* q : {&alone[i], &together[i]}) {
      q->g = i % 3 == 2 ? seeded : greedy_params();  // every third sequence samples, with its seed
      q->s = prompted_session(e, prompts[i], q->g, what, &q->position, &q->next);
    }
  std::mt19937 rng(seed);
  auto pick = [&](uint32_t below) { return uint32_t(rng() % below); };
  int launched = 0, same = 0, total = 0;
  for (int r = 0; r < rounds; ++r) {
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    for (size_t i = n; i > 1; --i) std::swap(order[i - 1], order[pick(uint32_t(i))]);
    const size_t shared = 2 + pick(uint32_t(n - 1));
    std::vector<size_t> who;       // the sequences that run this round
    std::vector<flyx_plan*> plan;  // each one's plan
    int rows = 0;
    for (size_t k = 0; k < n; ++k) {
      if (k >= shared && pick(2) == 0) continue;  // (idle this round)
      size_t w = pick(uint32_t(widths.size()));
      // Together: FLYX_MAX_ROWS rows at most, a row for each of the sequences still to come.
      while (k < shared && rows + widths[w] + 1 + int(shared - k - 1) > FLYX_MAX_ROWS)
        w = pick(uint32_t(widths.size()));  // (plain decoding, among the widths, always fits)
      if (k < shared) rows += widths[w] + 1;
      who.push_back(order[k]);
      plan.push_back(plan_of[w]);
    }
    std::vector<flyx_round_result> a(who.size()), b(who.size());
    for (size_t k = 0; k < who.size(); ++k)
      must(api->launch(plan[k], alone[who[k]].s->seq(), &alone[who[k]].g) == 0 &&
               api->read(alone[who[k]].s->seq(), &a[k]) == 0,
           "a round alone");
    std::vector<flyx_seq*> seqs;
    std::vector<const flyx_gen_params*> gens;
    for (size_t k = 0; k < shared; ++k) {
      seqs.push_back(together[who[k]].s->seq());
      gens.push_back(&together[who[k]].g);
    }
    must(api->launch_batch(plan.data(), seqs.data(), gens.data(), int32_t(shared)) == 0, "launch_batch");
    ++launched;
    for (size_t k = shared; k < who.size(); ++k)
      must(api->launch(plan[k], together[who[k]].s->seq(), &together[who[k]].g) == 0, "a round alone, meanwhile");
    for (size_t k = 0; k < who.size(); ++k) must(api->read(together[who[k]].s->seq(), &b[k]) == 0, "a round's entry");
    for (size_t k = 0; k < who.size(); ++k, ++total) {
      const flyx_round_result &x = a[k], &y = b[k];
      same += same_entry(x, y);
      const std::pair<Seq*, const flyx_round_result*> ends[2] = {{&alone[who[k]], &x}, {&together[who[k]], &y}};
      for (const auto& [q, res] : ends) {
        q->position = res->position;
        if (res->n_tokens > 0) q->next = res->tokens[res->n_tokens - 1];
      }
    }
  }
  int states = 0;
  for (size_t i = 0; i < n; ++i) {
    std::vector<uint8_t> x, y;
    const int px = saved_state(api, alone[i].s->seq(), &x), py = saved_state(api, together[i].s->seq(), &y);
    must(px >= 0 && py >= 0, "a checkpoint's bytes");
    states += px == py && x == y;
  }
  check(total > 0 && same == total,
        what + ": each sequence gets what it gets alone (" + std::to_string(same) + " of " + std::to_string(total) +
            " ring entries over " + std::to_string(launched) + " rounds)");
  check(states == int(n), what + ": each sequence's state is the one its rounds alone leave (" +
                              std::to_string(states) + " of " + std::to_string(n) + " checkpoints, byte for byte)");
  return launched;
}

// Rounds of several sequences in flight together, as a scheduler keeps two rounds of a session in flight: every
// group's round launched `depth` times over before an entry is read, then each sequence's entries read in the order
// its rounds were launched.  Each sequence gets the entries the same rounds give its twin, launched alone as many at
// a time, and ends in its twin's state.  Returns the rounds launched together.
int rounds_in_flight(Engine* e, const std::vector<RoundMember>& members, size_t group, int depth,
                     const std::string& what, int steps) {
  const auto* api = e->api();
  const size_t n = members.size();
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  struct Seq {
    std::unique_ptr<Session> s;
    int position = 0;
    int32_t next = 0;
  };
  std::vector<Seq> alone(n), together(n);
  for (size_t i = 0; i < n; ++i)
    for (Seq* q : {&alone[i], &together[i]})
      q->s = prompted_session(e, members[i].prompt, members[i].g, what, &q->position, &q->next);
  int launched = 0, same = 0, total = 0;
  for (int step = 0; step < steps; ++step) {
    for (size_t i = 0; i < n; ++i)
      for (int d = 0; d < depth; ++d)
        must(api->launch(members[i].plan, alone[i].s->seq(), &members[i].g) == 0, "a round alone");
    for (int d = 0; d < depth; ++d)
      for (size_t at = 0; at < n; at += group) {
        std::vector<flyx_plan*> plans;
        std::vector<flyx_seq*> seqs;
        std::vector<const flyx_gen_params*> gens;
        for (size_t i = at; i < std::min(n, at + group); ++i) {
          plans.push_back(members[i].plan);
          seqs.push_back(together[i].s->seq());
          gens.push_back(&members[i].g);
        }
        must(api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(seqs.size())) == 0, "launch_batch");
        ++launched;
      }
    for (int d = 0; d < depth; ++d)
      for (size_t i = 0; i < n; ++i, ++total) {
        flyx_round_result x{}, y{};
        must(api->read(alone[i].s->seq(), &x) == 0 && api->read(together[i].s->seq(), &y) == 0, "a round's entry");
        same += same_entry(x, y);
      }
  }
  int states = 0;
  for (size_t i = 0; i < n; ++i) {
    std::vector<uint8_t> x, y;
    const int px = saved_state(api, alone[i].s->seq(), &x), py = saved_state(api, together[i].s->seq(), &y);
    must(px >= 0 && py >= 0, "a checkpoint's bytes");
    states += px == py && x == y;
  }
  check(total > 0 && same == total,
        what + ": each sequence gets what it gets alone (" + std::to_string(same) + " of " + std::to_string(total) +
            " ring entries, " + std::to_string(launched) + " rounds of several sequences)");
  check(states == int(n), what + ": each sequence's state is the one its rounds alone leave (" +
                              std::to_string(states) + " of " + std::to_string(n) + " checkpoints, byte for byte)");
  return launched;
}

// Sequences of a stack of hyper-connections share rounds (regions/batch_hc.cpp).  Qwen4-35B-A3B's shape (routed
// experts and a shared one, gated delta nets, a QSA layer, PLE, an MTP layer of the same experts) and
// Qwen4-27B's (a dense FFN and MTP layer): plain decoding and lookup rounds together; requests that sample, with
// penalties, under a mask; after a rewind and a restored checkpoint; one sequence stopping while the others go on;
// members that come and go from round to round; two rounds in flight; then with the MTP layer drafting, its rounds
// of 1, 3 and 5 drafts beside plain and lookup rounds, drafts accepted in runs (an oracle's) and rejected.  With the
// fused layers and the generic ones, with and without graphs.  The backend's report says every one of those rounds
// ran its sequences' rows together, with the PLE table in mapped host memory too; a round with an adaptive plan
// among its sequences', of more than FLYX_MAX_ROWS rows, or of a model whose PLE table is on disk runs them one after
// the other, each what it is alone.
void test_qwen4_shared(const std::string& dir, bool fused) {
  flyx_gen_params sampled = greedy_params();
  sampled.temperature = 0.8f;
  sampled.top_p = 0.9f;
  sampled.top_k = 20;
  sampled.seed = 42;
  sampled.presence_penalty = 0.4f;
  sampled.frequency_penalty = 0.15f;
  flyx_gen_params seeded = greedy_params();
  seeded.temperature = 1.f;
  seeded.seed = 7;
  const flyx_gen_params greedy = greedy_params();
  const std::filesystem::path tmp =
      std::filesystem::temp_directory_path() / ("flyx-qwen4-shared-" + std::to_string(os::process_id()));
  std::filesystem::create_directories(tmp);
  auto options = [&](const std::string& how, bool mtp, int ple) {
    EngineOptions opt = base_opts("cuda", fused);
    if (!how.empty()) opt.backend_options += "," + how;
    opt.max_ctx = 256;
    opt.verbose = 1;
    opt.ple_placement = ple;
    opt.lookup = opt.lookup_given = true;
    opt.drafter = mtp ? "mtp" : "none";
    return opt;
  };
  for (const char* name : {"qwen4_35b", "qwen4_27b"}) {
    const std::string model = dir + "/" + name + ".gguf";
    for (const std::string how : {"", "graphs=0"}) {
      const std::string tag = std::string(name) + (fused ? "" : ", fusion=0") + (how.empty() ? "" : ", " + how);
      const int rounds = how.empty() ? 12 : 9;  // past the eighth, which captures the batch's graph
      {
        StderrCapture log(tmp / "plain.log");
        int together = 0;
        {
          Engine e;
          load_or_throw(e, model, options(how, false, FLYX_PLE_GPU), tag + " plain");
          flyx_plan* plain = e.round_plan(0);
          together += shared_rounds(&e,
                                    {{seeded_prompt(20, 10, 7), plain, 0, greedy},
                                     {seeded_prompt(16, 30, 11), plain, 0, greedy},
                                     {seeded_prompt(9, 50, 13), plain, 0, greedy}},
                                    tag + ": three plain sequences", rounds);
          std::vector<RoundMember> eight;
          for (int i = 0; i < 8; ++i)
            eight.push_back({seeded_prompt(6 + 2 * i, 20 + 9 * i, 5 + 2 * i), plain, 0, greedy});
          together += shared_rounds(&e, eight, tag + ": eight plain sequences", rounds);
          together += shared_rounds(&e,
                                    {{seeded_prompt(20, 10, 7), plain, 0, greedy},
                                     {seeded_prompt(16, 30, 11), plain, 0, sampled},
                                     {seeded_prompt(12, 50, 13), plain, 0, greedy, true},
                                     {seeded_prompt(18, 70, 17), plain, 0, seeded}},
                                    tag + ": plain sequences that sample, with penalties, under a mask", rounds);
          together += shared_rounds(&e,
                                    {{seeded_prompt(20, 10, 7), plain, 0, greedy},
                                     {seeded_prompt(16, 30, 11), plain, 0, seeded},
                                     {seeded_prompt(9, 50, 13), plain, 0, greedy}},
                                    tag + ": plain sequences after a rewind and a restored checkpoint", rounds + 2, 5,
                                    2, 8);
          flyx_gen_params limited = greedy;
          limited.limit = 16 + 4;  // its prompt's 16 tokens and 4 more
          together += shared_rounds(&e,
                                    {{seeded_prompt(20, 10, 7), plain, 0, greedy},
                                     {seeded_prompt(16, 30, 11), plain, 0, limited},
                                     {seeded_prompt(9, 50, 13), plain, 0, seeded}},
                                    tag + ": a plain sequence stopping among others", rounds);
          together += shared_rounds(&e,
                                    {{seeded_prompt(20, 10, 7), lookup_plan_of(e, 7), 7, greedy},
                                     {seeded_prompt(16, 30, 11), plain, 0, greedy},
                                     {seeded_prompt(9, 50, 13), lookup_plan_of(e, 3), 3, seeded},
                                     {seeded_prompt(14, 70, 17), plain, 0, greedy, true}},
                                    tag + ": lookup rounds of 7 and 3 beside plain ones (14 rows)",
                                    std::min(rounds, 10));  // (the context holds 128 tokens)
          together += mixed_rounds(&e,
                                   {seeded_prompt(20, 10, 7), seeded_prompt(16, 30, 11), seeded_prompt(9, 50, 13),
                                    seeded_prompt(14, 70, 17), seeded_prompt(18, 90, 19)},
                                   {0}, tag + ": plain sequences that come and go from round to round", 40,
                                   20261204u);
          std::vector<RoundMember> six;
          for (int i = 0; i < 6; ++i)
            six.push_back({seeded_prompt(8 + 3 * i, 15 + 11 * i, 7 + 2 * i), plain, 0, i % 2 ? seeded : greedy});
          together += rounds_in_flight(&e, six, 6, 2, tag + ": six plain sequences, two rounds in flight", 6);
          // More rows than a round of several sequences holds: one after the other, each what it is alone.
          (void)shared_rounds(&e,
                              {{seeded_prompt(20, 10, 7), lookup_plan_of(e, 15), 15, greedy},
                               {seeded_prompt(16, 30, 11), plain, 0, greedy}},
                              tag + ": a lookup round of 15 beside a plain one (17 rows), one after the other", 4);
        }
        const long ran = shared_rounds_reported(log.finish());
        check(ran == together, tag + ": every round of several plain or lookup sequences ran their rows together (" +
                                   std::to_string(ran) + " of " + std::to_string(together) + ")");
      }
      {
        StderrCapture log(tmp / "mtp.log");
        int together = 0;
        {
          Engine e;
          load_or_throw(e, model, options(how, true, FLYX_PLE_GPU), tag + " MTP");
          auto width = [&](int w) { return round_plan_of(e, w); };
          together += shared_rounds(&e,
                                    {{seeded_prompt(20, 10, 7), width(0), 0, greedy},
                                     {seeded_prompt(16, 30, 11), width(1), 0, greedy},
                                     {seeded_prompt(9, 50, 13), width(3), 0, greedy},
                                     {seeded_prompt(14, 70, 17), width(1), 0, greedy},
                                     {seeded_prompt(18, 90, 19), lookup_plan_of(e, 3), 3, greedy}},
                                    tag + ": plain, MTP 1, 3 and 1 and a lookup round of 3 (13 rows)", rounds);
          together += shared_rounds(&e,
                                    {{seeded_prompt(20, 10, 7), width(3), 0, sampled},
                                     {seeded_prompt(16, 30, 11), width(1), 0, greedy, true},
                                     {seeded_prompt(12, 50, 13), width(0), 0, seeded},
                                     {seeded_prompt(18, 70, 17), width(1), 0, seeded}},
                                    tag + ": drafted sequences that sample, with penalties, under a mask", rounds);
          together += shared_rounds(&e,
                                    {{seeded_prompt(20, 10, 7), width(1), 0, greedy},
                                     {seeded_prompt(16, 30, 11), width(3), 0, seeded},
                                     {seeded_prompt(9, 50, 13), width(0), 0, greedy}},
                                    tag + ": drafted sequences after a rewind and a restored checkpoint", rounds + 2,
                                    5, 2, 8);
          flyx_gen_params limited = greedy;
          limited.limit = 16 + 6;
          together += shared_rounds(&e,
                                    {{seeded_prompt(20, 10, 7), width(1), 0, greedy},
                                     {seeded_prompt(16, 30, 11), width(3), 0, limited},
                                     {seeded_prompt(9, 50, 13), width(0), 0, seeded}},
                                    tag + ": a drafted sequence stopping among others", rounds);
          together += shared_rounds(&e,
                                    {{seeded_prompt(20, 10, 7), width(5), 0, greedy, false, true},
                                     {seeded_prompt(16, 30, 11), width(1), 0, greedy},
                                     {seeded_prompt(9, 50, 13), width(3), 0, greedy, false, true},
                                     {seeded_prompt(14, 70, 17), width(1), 0, seeded}},
                                    tag + ": sequences whose drafts are accepted in runs beside ones whose drafts " +
                                        "are rejected (14 rows), and after a rewind",
                                    std::min(rounds, 10), 5);
          together += mixed_rounds(&e,
                                   {seeded_prompt(20, 10, 7), seeded_prompt(16, 30, 11), seeded_prompt(9, 50, 13),
                                    seeded_prompt(14, 70, 17), seeded_prompt(18, 90, 19), seeded_prompt(12, 40, 23)},
                                   {0, 1, 3}, tag + ": sequences that come and go, by another plan each round", 24,
                                   20261205u);
          std::vector<RoundMember> four;
          for (int i = 0; i < 4; ++i)
            four.push_back({seeded_prompt(8 + 3 * i, 15 + 11 * i, 7 + 2 * i), width(i % 3 == 2 ? 3 : i % 3), 0,
                            i % 2 ? seeded : greedy});
          together += rounds_in_flight(&e, four, 4, 2, tag + ": four drafted sequences, two rounds in flight", 6);
          // An adaptive plan's round stops drafting on the device: its sequence's rows are not known at the launch,
          // so such a round's sequences run one after the other (as they do alone).
          if (flyx_plan* adaptive = e.adaptive_plan(0))
            (void)shared_rounds(&e,
                                {{seeded_prompt(20, 10, 7), adaptive, 0, greedy},
                                 {seeded_prompt(16, 30, 11), width(0), 0, greedy}},
                                tag + ": an adaptive round beside a plain one, one after the other", 4);
        }
        const long ran = shared_rounds_reported(log.finish());
        check(ran == together, tag + ": every round of several sequences with the MTP layer's fixed widths ran " +
                                   "their rows together (" + std::to_string(ran) + " of " + std::to_string(together) +
                                   ")");
      }
    }
    // The PLE table in mapped host memory, which the kernels read where it is: together, as on the device.  On disk
    // (its rows fetched through a sequence's own stage): one after the other, each what it is alone.
    if (std::string(name) == "qwen4_35b") {
      for (const int placement : {FLYX_PLE_HOST, FLYX_PLE_DISK}) {
        const std::string where =
            std::string(name) + (placement == FLYX_PLE_HOST ? ", PLE in host memory" : ", PLE on disk");
        StderrCapture log(tmp / "ple.log");
        int together = 0;
        {
          Engine e;
          load_or_throw(e, model, options("", false, placement), where);
          flyx_plan* plain = e.round_plan(0);
          together += shared_rounds(&e,
                                    {{seeded_prompt(20, 10, 7), plain, 0, greedy},
                                     {seeded_prompt(16, 30, 11), plain, 0, seeded},
                                     {seeded_prompt(9, 50, 13), plain, 0, greedy}},
                                    where + ": three plain sequences", 6);
        }
        const long ran = shared_rounds_reported(log.finish());
        check(ran == (placement == FLYX_PLE_HOST ? together : 0),
              where + ": its rounds of several sequences that ran their rows together (" + std::to_string(ran) +
                  " of " + std::to_string(together) + ")");
      }
    }
  }
  std::error_code ignored;
  std::filesystem::remove_all(tmp, ignored);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 4) return 2;
  const std::string backend = argc >= 3 ? argv[2] : "cpu_ref";
  const bool qsa_only = argc == 4 && std::string(argv[3]) == "qsa-layout";
  const bool reads_only = argc == 4 && std::string(argv[3]) == "load-reads";
  const bool shared_only = argc == 4 && std::string(argv[3]) == "shared";
  if (argc == 4 && std::string(argv[3]) != "unfused" && !qsa_only && !reads_only && !shared_only) return 2;
  const bool fused = argc < 4;
  try {
    const std::string dir = argv[1];
    if (qsa_only) {
      test_qsa_layout_and_lag(dir, true);
      return flyx::test::finish("qsa-layout");
    }
    if (reads_only) {
      if (backend != "cuda") return 2;
      test_load_reads(dir);
      return flyx::test::finish("qwen4exp load reads");
    }
    if (shared_only) {  // rounds of several sequences (CUDA): the fused layers, then the generic ones
      test_qwen4_shared(dir, true);
      test_qwen4_shared(dir, false);
      return flyx::test::finish("qwen4exp shared rounds");
    }
    if (backend == "cpu_ref") test_default_expert_prior(dir);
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
    if (backend == "cuda") fixture(dir + "/qwen4exp_mmq", true, backend, fused, "", {}, "", -1, true, ",moe_mmq=0");
    test_qwen4(dir, backend, fused);
    test_qwen4_passes(dir, backend, fused);
    if (backend == "cuda") {
      test_qsa_layout_and_lag(dir, fused);
      test_qsa_host(dir, fused);
      test_ple_long_passes(dir, fused);
    }
    test_qwen4_family(dir, backend, fused);
    test_qwen4_batch(dir, backend, fused);
    test_official_moe(dir, backend, fused);
    if (backend == "cpu_ref") test_qwen4_chat(dir);
    test_drafters(dir, backend, fused);
    test_vision(dir, backend, fused);
    if (backend == "cpu_ref") test_vision_room(dir);
    if (backend == "cuda") test_mapped_separate(dir, fused);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    return 1;
  }
  return flyx::test::finish("qwen4exp");
}
