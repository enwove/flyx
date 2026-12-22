// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prompt passes that copy their experts off the device to it before their GEMMs read them
// (backends/cuda/regions/paged_pass_gather.h), end to end: MoE models whose layouts leave most experts in host memory,
// read in place through the group tables, their prompt passes of more than 16 rows with the option pass_gather=1
// against pass_gather=0.  Every token is the same, greedy and sampled, in prompts of one pass and of several, and the
// backend's verbose report says the passes of the model whose experts a pass copies (one gate|up GEMM on GGML blocks
// without biases) did copy them, none with 0, the host never waiting for a slice's count of copies where one wave holds
// every expert off the device (the fixture's ring holds all 16 of a layer).  A layout that streams some of a layer's
// experts through the arena and reads the others in place copies the others.  A sequence reserves the copies' ring
// wherever a layer's passes can copy (paged_pass_gather_layer, the report's ring of the last sequence built), also
// where the decode layout keeps every expert on the device, for a prompt's layout may move them off it; none for
// experts no pass copies (gate and up apart, NVFP4, biased).  The planner is told the same at load
// (cold_layer_caps' FLYX_COLD_CAP_PASS_GATHER, ABI 142): the layers whose passes copy, and the rate at which the others'
// passes read their experts in place, measured where one runs the prompt MMQ kernel (gate and up apart; every layer
// with pass_gather=0).
//   pass_gather_test <qwen4exp dir> <gguf assets dir> <nemochonk dir>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/session/session.h"
#include "tests/common/check.h"
#include "tests/common/placement_plan.h"
#include "tests/common/shared_rounds.h"
#include "tests/common/stderr_capture.h"
#include "tests/e2e/e2e_common.h"

using namespace flyx;
using flyx::test::check;
using flyx::test::require;
using flyx::test::same_tokens;

namespace {

struct Model {
  std::string file, name;
  int experts;  // the most of a layer's experts its decode layout keeps on the device in the cold case
  bool copies;  // its prompt passes copy their experts off the device (paged_pass_gathers)
  bool mmq;     // its prompt passes run the prompt MMQ kernel (moe_pass_mmq_weights): their in-place read measured
};

EngineOptions options(bool gather, int experts) {
  EngineOptions o;
  o.backend = "cuda";
  o.backend_options = std::string("expert_cache_mb=0,pass_gather=") + (gather ? "1" : "0");
  o.prefill_chunk = 32;
  o.max_ctx = 512;
  o.decode_experts = experts;
  o.drafter = "none";
  o.adaptive = false;
  o.adaptive_given = true;
  o.verbose = 1;
  return o;
}

GenerateRequest request(const std::vector<int32_t>& prompt, int n, bool sampled) {
  GenerateRequest r;
  r.prompt = prompt;
  r.max_new_tokens = n;
  r.ignore_eos = true;
  if (sampled) {
    r.sampling.temperature = 0.8f;
    r.sampling.top_p = 0.9f;
    r.sampling.seed = 4242;
  }
  return r;
}

std::vector<int32_t> reply(Engine& e, const GenerateRequest& r) {
  Session s(&e);
  std::string err;
  require(s.init(&err), err);
  std::vector<int32_t> tokens;
  GenerateResult res{};
  const int rc = generate(s, r,
                          [&](std::string_view, const int32_t* ids, int count) {
                            tokens.insert(tokens.end(), ids, ids + count);
                            return true;
                          },
                          &res, &err);
  require(rc == 0, "generate: " + err);
  return tokens;
}

// One load's replies, its sequences' bytes, the slices its passes copied and the ring of the last sequence it built
// (the verbose report as the model closes).
struct Run {
  std::vector<std::vector<int32_t>> replies;
  uint64_t session_bytes = 0;
  long copied = -1;  // -1: the report has no pass gather line (no slice copied nor refused, no ring)
  long waited = -1;  // of those, the slices whose host waited for their count of copies
  long long ring = 0;
  int copying_layers = -1;  // the load's report: layers whose prompt passes copy their experts (-1: no report)
  double pass_rate = -1;    // the others' in-place read, GB/s (0: unmeasured)
};

// mixed: the prompt passes' layout streams two of a layer's experts through the arena and reads the others in place.
Run run(const Model& m, bool gather, bool cold, const std::string& what, bool mixed = false) {
  const std::filesystem::path log_file =
      std::filesystem::temp_directory_path() /
      ("pass_gather_test_" + m.name + (mixed ? "_mixed_" : cold ? "_cold_" : "_resident_") + (gather ? "1" : "0") +
       ".log");
  Run out;
  test::StderrCapture log(log_file);
  {
    EngineOptions o = options(gather, cold ? m.experts : -1);
    // Cold: the prompt passes' layout leaves every expert in host memory, read in place (a pass of prefill_chunk rows).
    using Json = test::PlacementPlan::Json;
    Json rules = Json::array({{{"kind", "expert_group"}, {"keep", "host_read"}}});
    if (mixed) rules.push_back({{"kind", "expert_group"}, {"parts", {0, 1}}, {"keep", "streamed"}});
    const test::PlacementPlan plan(o.prefill_chunk, rules, 1);
    if (cold) o.resource_plan_file = plan.path();
    auto e = std::make_unique<Engine>();
    std::string err;
    if (!e->load(m.file, o, &err)) {
      log.finish();
      throw std::runtime_error(what + ": " + err);
    }
    out.session_bytes = e->session_bytes();
    // Prompts of one pass of more than 16 rows, of several, and of a pass and a round's rows.
    for (const bool sampled : {false, true})
      for (const auto& p : {test::seeded_prompt(30, 10, 7, 150), test::seeded_prompt(100, 30, 11, 150),
                            test::seeded_prompt(41, 90, 13, 150)})
        out.replies.push_back(reply(*e, request(p, 16, sampled)));
  }
  const std::string text = log.finish();
  const std::string layers_key = "flyx: prompt passes copy the cold experts of ";
  if (const size_t at = text.find(layers_key); at != std::string::npos) {
    out.copying_layers = std::stoi(text.substr(at + layers_key.size()));
    const std::string rate_key = "read in place at ";
    if (const size_t r = text.find(rate_key, at); r != std::string::npos)
      out.pass_rate = std::stod(text.substr(r + rate_key.size()));
  }
  const std::string key = "flyx-cuda: paged pass gather: ";
  if (const size_t at = text.find(key); at != std::string::npos) {
    out.copied = std::stol(text.substr(at + key.size()));
    const std::string waited_key = "the host waited for ";
    if (const size_t w = text.find(waited_key, at); w != std::string::npos)
      out.waited = std::stol(text.substr(w + waited_key.size()));
    const std::string ring_key = "ring ";
    if (const size_t r = text.find(ring_key, at); r != std::string::npos)
      out.ring = std::stoll(text.substr(r + ring_key.size()));
  }
  return out;
}

void model_cases(const Model& m) {
  for (const bool cold : {false, true}) {
    const std::string what = m.name + (cold ? ", experts in host memory" : ", every expert on the device");
    const Run off = run(m, false, cold, what + ", pass_gather=0");
    const Run on = run(m, true, cold, what + ", pass_gather=1");
    bool same = on.replies.size() == off.replies.size();
    for (size_t i = 0; same && i < on.replies.size(); ++i) same = same_tokens(on.replies[i], off.replies[i]);
    check(same, what + ": pass_gather=1 gives pass_gather=0's tokens");
    check(off.copied <= 0, what + ": no slice copied with pass_gather=0");
    const bool copies = cold && m.copies;
    std::printf("%s: %ld slices copied, a ring of %lld bytes, a sequence %.2f MiB (pass_gather=0: %.2f MiB)\n",
                what.c_str(), on.copied, on.ring, double(on.session_bytes) / double(1 << 20),
                double(off.session_bytes) / double(1 << 20));
    check(off.ring == 0, what + ": no ring with pass_gather=0");
    std::printf("%s: the passes of %d layers copy their experts, the others read in place at %.1f GB/s "
                "(pass_gather=0: %d layers, %.1f GB/s)\n",
                what.c_str(), on.copying_layers, on.pass_rate, off.copying_layers, off.pass_rate);
    check(off.copying_layers == 0, what + ": pass_gather=0: the planner knows no layer's passes copy");
    check(m.copies ? on.copying_layers > 0 : on.copying_layers == 0,
          what + ": the planner knows which layers' passes copy (" + std::to_string(on.copying_layers) + ")");
    if (m.mmq) {
      check(off.pass_rate > 0, what + ": pass_gather=0: the in-place pass read is measured");
      if (!m.copies) check(on.pass_rate > 0, what + ": the in-place pass read is measured");
    }
    if (copies) {
      check(on.copied > 0, what + ": the prompt passes copied their experts (" + std::to_string(on.copied) + ")");
      check(on.waited == 0, what + ": one wave holds every expert off the device, so the host waited for no count (" +
                                std::to_string(on.waited) + ")");
    } else {
      check(on.copied <= 0, what + ": no slice copied");
    }
    if (m.copies) check(on.ring > 0, what + ": a sequence reserves the ring");
    else check(on.ring == 0, what + ": a sequence reserves no ring (" + std::to_string(on.ring) + " bytes)");
  }
}

// A layer whose prompt layout streams some of its experts and reads the others in place: the steps put the streamed
// ones on the device before the layer runs, so its passes copy the others (bind_paged_weights counts the streamed
// experts as the device's), with pass_gather=0's tokens.
void mixed_case(const Model& m) {
  if (!m.copies) return;
  const std::string what = m.name + ", two experts a layer streamed, the others in host memory";
  const Run off = run(m, false, true, what + ", pass_gather=0", /*mixed=*/true);
  const Run on = run(m, true, true, what + ", pass_gather=1", /*mixed=*/true);
  bool same = on.replies.size() == off.replies.size();
  for (size_t i = 0; same && i < on.replies.size(); ++i) same = same_tokens(on.replies[i], off.replies[i]);
  check(same, what + ": pass_gather=1 gives pass_gather=0's tokens");
  std::printf("%s: %ld slices copied (pass_gather=0: %ld)\n", what.c_str(), on.copied, off.copied);
  check(off.copied <= 0, what + ": no slice copied with pass_gather=0");
  check(on.copied > 0, what + ": the prompt passes copied the experts they read in place (" +
                           std::to_string(on.copied) + ")");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: pass_gather_test <qwen4exp dir> <gguf assets dir> <nemochonk dir>\n");
    return 2;
  }
  const std::string qwen = argv[1], gguf = argv[2], nemo = argv[3];
  test::print_passes = true;
  try {
    const std::vector<Model> models = {
        {qwen + "/qwen4_35b_q8.gguf", "qwen4_35b_q8", 24, false, true},          // gate and up apart
        {nemo + "/nemochonk-nano-MXFP4.gguf", "nemochonk_nano", 6, true, true},  // MXFP4 up, squared ReLU, latent
        {qwen + "/qwen4exp_nvfp4.gguf", "qwen4exp_nvfp4", 8, false, false},      // NVFP4: not the prompt MMQ kernel
        {gguf + "/tiny_gpt_oss.gguf", "tiny_gpt_oss", 3, false, false},          // expert biases
    };
    for (const Model& m : models) model_cases(m);
    for (const Model& m : models) mixed_case(m);
  } catch (const std::exception& e) {
    check(false, e.what());
  }
  return test::finish("pass_gather_test");
}
