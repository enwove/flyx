// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A model from its GGUF file is the model.
//   gguf_e2e_test ASSETS BACKEND [BACKEND_OPTIONS]
//   gguf_e2e_test ASSETS cuda load-reads
//   gguf_e2e_test ASSETS cuda q8-fusion
// * The tiny Qwen3.5 as GGUF (float32 weights in llama.cpp's layout) gives the
//   golden outputs of the float64 reference, with and without the MTP
//   drafter; seeded sampling and edited prompts as from its .flyx file.
// * Attention dimensions the 27B family has (hidden not a multiple of heads).
// * Packed block weights (a backend other than cpu_ref): a tiny Qwen3 per GGML
//   block type and the tiny Qwen3.5 with its matrices quantized give the
//   tokens the float64 backend gives from the same file (8-bit inputs in
//   every pass, per type teacher forced, where a
//   near tie may part), through short prefill passes (the rounds' kernels)
//   and long ones; drafting changes nothing.
// * Drafters in files of their own: the MTP layer from a GGUF of its own, and
//   a DFlash2 drafter file; each packed in one .flyx file with its model.
// * NVFP4 weights whose inputs are NVFP4 in passes of more than 16 rows (the
//   W4A4 kernels, tiny_w4a4.flyx, a Qwen3.5 128 wide): the
//   float64 backend's tokens, teacher forced, with the same prefill passes
//   (the rounding depends on a pass's rows); asked for by name
//   (--activations nvfp4/bf16, or nvfp4 alone) in a file that says bf16 inputs, the same tokens.
// * gpt-oss's thinking budget through the request path: its analysis closed, the model's own tokens after the
//   close; what a spent budget refuses, as the tokenizer writes it, and a refusal held there in the model's reply.
// * gpt-oss's experts on mapped expert pages (CUDA): a split's tokens full residency's.
// * load-reads (CUDA): gpt-oss's experts copied from the core's reads of the file, at full residency and at 8 of 16
//   experts on mapped pages: every expert byte from those reads, once, the mapping's tokens.
// * q8-fusion (CUDA): one prompt pass of 700 rows on the tiny models' Q8_0 weights, which the per-row INT8 GEMM takes
//   under i8_row=2, gives fusion=0's last-row logits bit for bit.
// * Gemma 4 (tests/core/modelfile/tiny_gemma4.py): dense, its experts in
//   Q8_0, float32 and GGML's NVFP4, E2B's and E4B's layers, its assistant from
//   its directory and from its GGUF (and the models it is refused beside), and
//   the same weights through python/convert as .flyx files; two sessions
//   decoding at once, and a session's continuation and edited prompt; a
//   prompt's last row the same logits, bit for bit, whichever passes of more
//   than 16 rows prefill it; replay_head's pre-head vector after a pass that
//   samples nothing (none where it skipped E2B's shared-K/V layers).
// * Gemma 4's layers placed by a prompt pass's plan (CUDA): experts read from host memory beside the dense MLP, the
//   dense weights streamed, E2B's and E4B's K/V read from host memory (the layers reading another's use its planes
//   there), full residency's tokens.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/exec/generation.h"
#include "core/exec/request.h"
#include "core/modelfile/readers.h"
#include "core/os/os.h"
#include "core/exec/plans.h"
#include "core/plan/plans.h"
#include "core/vision/image.h"
#include "flyx/backend_abi.h"
#include "nlohmann/json.hpp"
#include "ops/dtype/ref.h"
#include "tests/common/batched_pair.h"
#include "tests/common/check.h"
#include "tests/common/decode_home.h"
#include "tests/common/gpu.h"
#include "tests/common/placement_plan.h"
#include "tests/common/unified_pass.h"
#include "tests/common/wide_rounds.h"
#include "tests/e2e/e2e_common.h"
#include "tests/e2e/shared_preamble.h"

using namespace flyx;
using flyx::test::same_tokens;
using flyx::test::shared_preamble;
using json = nlohmann::json;

namespace {
std::string tested, tested_options;  // the backend under test and its options (the float64 backend takes none)

// How a check loads its engine.
struct Load {
  bool speculative = false;
  int prefill_chunk = 16;
  int max_ctx = 256;
  std::string drafter = "mtp";  // when speculative
  std::vector<std::string> drafter_files{};
  std::string options{};  // backend options, after the tested backend's own
  std::string activations{};  // EngineOptions::activations ("": as the file has it)
  std::string lora_file{};  // EngineOptions::lora_file
  std::string mmproj_file{};  // EngineOptions::mmproj_file
  std::string vision_quant{};  // EngineOptions::vision_quant ("": its default)
  int kv = FLYX_KV_16;  // the golden tokens and drafts are binary16 K/V's
  std::string kv_method{};  // EngineOptions::kv_method ("": default)
  bool lookup = false;  // prompt lookup's rounds (speculative, drafter "none")
  std::string chat_template{};  // EngineOptions::chat_template ("": the file's)
  int load_reads = 0;  // EngineOptions::load_reads (1: the core's reads of the file, -1: the mapping)
  std::string resource_plan_file{};  // EngineOptions::resource_plan_file (a prompt pass's placement)
  int width = -2;  // EngineOptions::width when speculative (-2: the reference's rounds; -1: chosen every round)
  bool draft_trees = false;  // EngineOptions::draft_trees given (--draft-trees); else the drafter's default
};

// The engine; a load that fails throws, or with `failed` says why there.
std::unique_ptr<Engine> engine(const std::string& path, const std::string& backend, const Load& how = {},
                               std::string* failed = nullptr) {
  EngineOptions options;
  options.backend = backend;
  if (backend == tested) options.backend_options = tested_options;
  if (!how.options.empty()) options.backend_options += (options.backend_options.empty() ? "" : ",") + how.options;
  options.max_ctx = how.max_ctx;
  options.prefill_chunk = how.prefill_chunk;
  options.lookup = how.lookup;
  // the reference's rounds (MTP 3, a block drafter 15) unless a width is given
  options.width = !how.speculative ? 0 : how.width != -2 ? how.width : how.drafter == "mtp" ? 3 : 15;
  if (how.draft_trees) options.draft_trees = options.draft_trees_given = true;
  options.speculative = how.speculative;
  options.drafter = how.speculative ? how.drafter : "none";
  options.drafter_files = how.drafter_files;
  options.activations = how.activations;
  options.lora_file = how.lora_file;
  options.mmproj_file = how.mmproj_file;
  if (!how.vision_quant.empty()) options.vision_quant = how.vision_quant;
  options.kv = how.kv;
  if (!how.kv_method.empty()) options.kv_method = how.kv_method;
  options.chat_template = how.chat_template;
  options.load_reads = how.load_reads;
  options.resource_plan_file = how.resource_plan_file;
  auto result = std::make_unique<Engine>();
  std::string error;
  if (!result->load(path, options, &error)) {
    if (failed) return *failed = error, nullptr;
    throw std::runtime_error(error);
  }
  return result;
}

// Why a load is refused ("" when it is not).
std::string refusal(const std::string& path, const std::string& backend, const Load& how) {
  std::string why;
  if (engine(path, backend, how, &why)) return "";
  return why.empty() ? "refused, no reason given" : why;
}

// The inputs a file's NVFP4 matrices take here, for the float64 backend to round its the same way: the default ("":
// on FP4 tensor cores NVFP4 ones in passes of more than 16 rows for each matrix whose K is a multiple of 128), or, on
// a GPU without FP4 tensor cores (before sm_120), where the engine gives them bf16 inputs by itself, bf16 ones
// ("exact", --activations exact). The file loads either way.
std::string fp4_inputs_here(const std::string& path, const std::string& backend, const std::string& what) {
  std::string why;
  const auto e = engine(path, backend, {.prefill_chunk = 64}, &why);
  check(e != nullptr, what + ": loads on this device" + (why.empty() ? "" : " (" + why + ")"));
  return e && e->device().fp4_inputs ? "" : "exact";
}

// The seeded sampler of the checks' sampled requests, with penalties; and the same without them (its drafted rounds
// choose from the logits, in the graph greedy requests run too: head_screen).
const SamplingParams kSeeded = {0.7f, 0.9f, 20, 123, 0.5f, 0.1f}, kSeededPlain = {0.7f, 0.9f, 20, 123};

std::vector<int32_t> generate_tokens(Session& session, const std::vector<int32_t>& prompt, int n,
                                     const SamplingParams& sampling) {
  GenerateRequest request;
  request.prompt = prompt;
  request.max_new_tokens = n;
  request.ignore_eos = true;
  request.checkpoints = {int32_t(prompt.size())};
  request.sampling = sampling;
  std::string error;
  GenerateResult result;
  std::vector<int32_t> tokens;
  if (generate(session, request,
               [&](std::string_view, const int32_t* ids, int count) {
                 tokens.insert(tokens.end(), ids, ids + count);
                 return true;
               },
               &result, &error) != 0)
    throw std::runtime_error(error);
  return tokens;
}
std::vector<int32_t> generate_tokens(Session& session, const std::vector<int32_t>& prompt, int n, bool sampling = false) {
  return generate_tokens(session, prompt, n, sampling ? kSeeded : SamplingParams{});
}

// A fresh session of the engine on this prompt.
std::vector<int32_t> tokens_of(Engine& e, const std::vector<int32_t>& prompt, int n, const SamplingParams& sampling) {
  Session s(&e);
  std::string error;
  if (!s.init(&error)) throw std::runtime_error(error);
  return generate_tokens(s, prompt, n, sampling);
}
std::vector<int32_t> tokens_of(Engine& e, const std::vector<int32_t>& prompt, int n, bool sampling = false) {
  return tokens_of(e, prompt, n, sampling ? kSeeded : SamplingParams{});
}

// The round graphs a fresh session captures in a request after it took its rounds' graphs ahead (seq_commit, which
// captures them as a greedy request's), as a server's next session has them: 0 where it took every one.
uint64_t captured_in_request(Engine& e, const std::vector<int32_t>& prompt, int n, const SamplingParams& sampling) {
  Session s(&e);
  std::string error;
  if (!s.init(&error)) throw std::runtime_error(error);
  while (s.commit(0, 0)) {
  }
  flyx_graph_stats before{}, after{};
  if (!e.api()->graph_stats || e.api()->graph_stats(s.seq(), &before) != 0) return 0;
  generate_tokens(s, prompt, n, sampling);
  if (e.api()->graph_stats(s.seq(), &after) != 0) return 0;
  return after.captured - before.captured;
}

// Two sessions of one engine generating at once, their rounds launched together (launch_batch, as the scheduler
// launches concurrent requests' rounds): each one's tokens, greedy or sampled, and how many rounds ran as a pair.
std::pair<std::vector<int32_t>, std::vector<int32_t>> dual_batched(Engine& e, const std::vector<int32_t>& pa,
                                                                   const std::vector<int32_t>& pb, int n,
                                                                   int* paired, bool sampling = false) {
  Session sa(&e), sb(&e);
  std::string err;
  if (!sa.init(&err) || !sb.init(&err)) throw std::runtime_error("dual session init: " + err);
  std::vector<int32_t> out_a, out_b;
  GenerateRequest ra, rb;
  ra.prompt = pa, rb.prompt = pb;
  ra.max_new_tokens = rb.max_new_tokens = n;
  ra.ignore_eos = rb.ignore_eos = true;
  if (sampling) ra.sampling = rb.sampling = {0.7f, 0.9f, 20, 123, 0.5f, 0.1f};
  Generation ga(&sa, ra, [&](std::string_view, const int32_t* ids, int cnt) {
    out_a.insert(out_a.end(), ids, ids + cnt);
    return true;
  });
  Generation gb(&sb, rb, [&](std::string_view, const int32_t* ids, int cnt) {
    out_b.insert(out_b.end(), ids, ids + cnt);
    return true;
  });
  *paired = flyx::test::run_batched_pair(e, ga, gb);
  return {out_a, out_b};
}

// The same, greedy, with every result the device gave (the prefill's, then a round's each).
std::vector<flyx_round_result> traced(Engine& e, const std::vector<int32_t>& prompt, int n,
                                      std::vector<int32_t>* tokens, bool sampling = false) {
  Session s(&e);
  std::string error;
  if (!s.init(&error)) throw std::runtime_error(error);
  std::vector<flyx_round_result> trace;
  s.trace = &trace;
  *tokens = generate_tokens(s, prompt, n, sampling);
  s.trace = nullptr;
  return trace;
}

// The state one prefill pass of the prompt leaves (snapshot bytes: every K/V position and the recurrent state), the
// rows `at` taking `embeds` in place of their tokens' embeddings (an image's rows).
std::vector<uint8_t> pass_state(Engine& e, const std::vector<int32_t>& prompt, const std::vector<int32_t>& at = {},
                                const std::vector<float>& embeds = {}) {
  Session s(&e);
  std::string error;
  if (!s.init(&error)) throw std::runtime_error(error);
  if (!test::publish_session_decode_home(s, &error)) throw std::runtime_error(error);
  const auto* api = e.api();
  flyx_prefill_input in{};
  in.tokens = prompt.data();
  in.n = int32_t(prompt.size());
  in.embeds = embeds.empty() ? nullptr : embeds.data();
  in.embed_rows = at.empty() ? nullptr : at.data();
  in.n_embeds = int32_t(at.size());
  uint64_t bytes = 0;
  if (api->prefill_ex(e.prefill_plan(), s.seq(), &in, nullptr) != 0 || api->checkpoint(s.seq(), 0) != in.n ||
      api->snapshot_bytes(s.seq(), 0, 0, &bytes) != 0)
    throw std::runtime_error(std::string("a prefill pass's state: ") + api->last_error());
  std::vector<uint8_t> out(static_cast<size_t>(bytes));
  void* p = out.data();
  const flyx_host_pieces pieces{&p, 1, 0, std::max<uint64_t>(4096, bytes)};
  if (api->snapshot_save(s.seq(), 0, 0, &pieces, bytes) != in.n)
    throw std::runtime_error(std::string("a prefill pass's state: ") + api->last_error());
  return out;
}

// Teacher forced: at how many of the reference's tokens the engine, given the reference's tokens before it, picks
// the same one.
int forced_agreement(Engine& e, const std::vector<int32_t>& prompt, const std::vector<int32_t>& want) {
  int agree = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    std::vector<int32_t> p = prompt;
    p.insert(p.end(), want.begin(), want.begin() + std::ptrdiff_t(i));
    agree += tokens_of(e, p, 1)[0] == want[i];
  }
  return agree;
}

// The engine's own tokens so: each picked by a prompt pass over all the tokens before it, never by a round.
std::vector<int32_t> forced_tokens(Engine& e, const std::vector<int32_t>& prompt, int n) {
  std::vector<int32_t> p = prompt;
  for (int i = 0; i < n; ++i) p.push_back(tokens_of(e, p, 1)[0]);
  return {p.begin() + std::ptrdiff_t(prompt.size()), p.end()};
}

// golden()'s sequence in one session of e, against fresh sessions of `fresh` (e itself, or plain decoding's engine
// beside a drafter's): 48 tokens; in the same session the prompt and their first 24 give the other 24, then the prompt
// with its last token edited gives a fresh session's tokens (the session's state rolled back, restored at a checkpoint
// or recomputed, as the backend can).
void one_session(Engine& e, Engine& fresh, const std::vector<int32_t>& prompt, const std::string& what) {
  Session s(&e);
  std::string error;
  if (!s.init(&error)) throw std::runtime_error(error);
  const auto want = tokens_of(fresh, prompt, 48);
  check(same_tokens(generate_tokens(s, prompt, 48), want), what + ": 48 tokens in a session, a fresh session's");
  auto continued = prompt;
  continued.insert(continued.end(), want.begin(), want.begin() + 24);
  check(same_tokens(generate_tokens(s, continued, 24), std::vector<int32_t>(want.begin() + 24, want.end())),
        what + ": in that session, the prompt and their first 24 give the other 24");
  auto edit = prompt;
  edit.back() = (edit.back() + 1) % 256;  // another byte token
  check(same_tokens(generate_tokens(s, edit, 24), tokens_of(fresh, edit, 24)),
        what + ": then the prompt with its last token edited, a fresh session's tokens");
}

// Two requests decoding at once, their rounds launched together (dual_batched): the prompt and its reverse, each the
// tokens a fresh session of `plain` gives it (e itself, or plain decoding's engine beside a drafter's).
void two_sessions(Engine& e, Engine& plain, const std::vector<int32_t>& p, const std::string& what,
                  bool sampling = false) {
  const std::vector<int32_t> q(p.rbegin(), p.rend());
  int paired = 0;
  const auto [ta, tb] = dual_batched(e, p, q, 24, &paired, sampling);
  check(paired > 0 && ta == tokens_of(plain, p, 24, sampling) && tb == tokens_of(plain, q, 24, sampling),
        what + ": two sessions' rounds launched together (" + std::to_string(paired) +
            " paired) give each session's own tokens");
}

void golden(const std::string& dir, const std::string& backend) {
  auto canonical = engine(dir + "/tiny.flyx", backend);
  auto plain = engine(dir + "/tiny_gguf.gguf", backend);
  auto speculative = engine(dir + "/tiny_gguf.gguf", backend, {.speculative = true});
  std::ifstream f(dir + "/golden.json");
  const auto golden = json::parse(f);
  for (const auto& item : golden.at("cases")) {
    const auto prompt = item.at("prompt").get<std::vector<int32_t>>();
    const auto expected = item.at("tokens").get<std::vector<int32_t>>();
    Session a(canonical.get()), b(plain.get()), c(speculative.get());
    std::string error;
    if (!a.init(&error) || !b.init(&error) || !c.init(&error)) throw std::runtime_error(error);
    check(generate_tokens(b, prompt, 48) == expected, "GGUF plain output equals float64 golden");
    check(generate_tokens(c, prompt, 48) == expected, "GGUF MTP output equals float64 golden");
    check(generate_tokens(a, prompt, 32, true) == generate_tokens(b, prompt, 32, true),
          "sampling with one seed equals the .flyx model");
    check(generate_tokens(b, prompt, 32, true) == generate_tokens(c, prompt, 32, true),
          "MTP preserves seeded sampling and penalties");
    auto continued = prompt;
    continued.insert(continued.end(), expected.begin(), expected.begin() + 24);
    check(generate_tokens(b, continued, 24) == std::vector<int32_t>(expected.begin() + 24, expected.end()),
          "GGUF session continuation/rewind");
    auto edit = prompt;
    edit.back() = (edit.back() + 1) % 300;
    check(generate_tokens(a, edit, 24) == generate_tokens(b, edit, 24), "GGUF edited prompt equals the .flyx model");
  }
}

void explicit_head_dim(const std::string& dir, const std::string& backend) {
  auto native = engine(dir + "/tiny_explicit_hd.flyx", backend);
  auto imported = engine(dir + "/tiny_explicit_hd.gguf", backend);
  auto spec = engine(dir + "/tiny_explicit_hd.gguf", backend, {.speculative = true});
  const std::vector<int32_t> prompt = {20, 41, 89, 100};
  for (bool sampling : {false, true}) {
    const auto expected = tokens_of(*native, prompt, 32, sampling);
    check(tokens_of(*imported, prompt, 32, sampling) == expected,
          "explicit head dimension: GGUF equals native with hidden % heads != 0");
    check(tokens_of(*spec, prompt, 32, sampling) == expected, "explicit head dimension: MTP preserves greedy/sampled output");
  }
}

// Packed block weights against the float64 backend on the same file.
void packed(const std::string& dir, const std::string& backend) {
  std::vector<int32_t> prompt;
  for (int i = 0; i < 80; ++i) prompt.push_back(i + 20);
  for (const char* kind : {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
                           "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_NL", "IQ4_XS",
                           "NVFP4"}) {
    const std::string path = dir + "/quant_" + kind + ".gguf";
    // Every pass takes its inputs in 8 bits, the reference's too. A group of 32 values is
    // scaled by its largest, so one bf16 step upstream (the float32 norm against the float64 one) can move a whole
    // group: where the reference's two best tokens nearly tie the backend may pick the other one, and from there
    // the replies part (Q5_K's, IQ3_XXS's and IQ4_XS's tiny models do, once each).  So the reply is compared
    // teacher forced: given the reference's tokens so far, the backend picks the reference's next one at all but at
    // most two of 32 places, through short prefill passes (the rounds' kernels) and long ones.  Where long ones round
    // k- and i-quants and their inputs by 256 values (i8_block), the reference does too, and picks its tokens by such
    // passes: its rounds keep the rounding of 32.
    const std::string act = std::string(kind) == "NVFP4" ? fp4_inputs_here(path, backend, kind) : "";
    const auto rounds = tokens_of(*engine(path, "cpu_ref", {.activations = act}), prompt, 32);
    for (int chunk : {16, 64}) {
      const auto e = engine(path, backend, {.prefill_chunk = chunk, .activations = act});
      const bool by_256 = chunk > 16 && act.empty() && test::i8_block_device(e->device());
      const auto want = !by_256 ? rounds
                                : forced_tokens(*engine(path, "cpu_ref", {.prefill_chunk = chunk, .options = "i8_block=1"}),
                                                prompt, 32);
      const int agree = forced_agreement(*e, prompt, want);
      check(agree >= 30, std::string(kind) + ": teacher forced, the float64 backend's tokens at " + std::to_string(agree) +
                             " of 32 places, prefill in passes of up to " + std::to_string(chunk) + " rows");
    }
  }
  // The tiny Qwen3.5 quantized: gated delta nets, gated attention, a tied head, the MTP layer, mixed types in a stack.
  const std::string q8 = dir + "/tiny_q8.gguf";
  auto ref = engine(q8, "cpu_ref"), ref_long = engine(q8, "cpu_ref", {.prefill_chunk = 64});
  auto plain = engine(q8, backend), plain_long = engine(q8, backend, {.prefill_chunk = 64});
  auto spec = engine(q8, backend, {.speculative = true});
  std::ifstream f(dir + "/golden.json");
  const json golden = json::parse(f);  // named: a loop over json::parse(f).at(...) reads a destroyed temporary
  for (const auto& item : golden.at("cases")) {
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    const auto want = tokens_of(*ref, p, 48);
    check(same_tokens(tokens_of(*plain, p, 48), want), "quantized Qwen3.5: the float64 backend's tokens");
    check(same_tokens(tokens_of(*spec, p, 48), want), "quantized Qwen3.5: the same with the MTP drafter");
    check(tokens_of(*plain, p, 32, true) == tokens_of(*spec, p, 32, true), "quantized Qwen3.5: MTP preserves seeded sampling");
    auto longer = p;
    for (int i = 0; i < 70; ++i) longer.push_back(want[size_t(i) % want.size()]);
    check(tokens_of(*plain, longer, 24) == tokens_of(*ref, longer, 24),
          "quantized Qwen3.5: a long prompt, prefill in passes of up to 16 rows");
    check(tokens_of(*plain_long, longer, 24) == tokens_of(*ref_long, longer, 24),
          "quantized Qwen3.5: a long prompt, prefill in passes of up to 64 rows (8-bit inputs)");
  }
  // The tiny Qwen3.5 with every matrix in GGML's NVFP4: repacked into the NVFP4 planes, gated
  // attention's q | gate rows reordered as they go, the MTP layer's too.
  const std::string nv = dir + "/tiny_nvfp4.gguf";
  const std::string act = fp4_inputs_here(nv, backend, "GGML NVFP4 Qwen3.5");
  // Passes of up to 64 rows are held to the float64 backend's tokens with bf16 inputs (W4A16; the W4A4 kernels read the
  // same planes). By default, on FP4 tensor cores, its 128-wide matrices (attention's out projection, the MLP's down,
  // the MTP layer's eh_proj) take NVFP4 inputs in passes of more than 16 rows, and this file's long prompts sit on
  // their 4-bit boundaries: on the float64 backend alone, rounding K/V to FP8 instead of 16 bits parts 17 of the first
  // case's 24 places teacher forced with NVFP4 inputs by K (each place whose prompt's last pass has more than 16 rows)
  // and none with bf16 inputs; tiny_nvfp4.flyx (the same layers, other values) parts none either way. So the float64
  // backend's tokens cannot hold this file's NVFP4 inputs: nvfp4_inputs holds those of tiny_nvfp4.flyx teacher forced,
  // and here the default is held to plain decoding with the MTP drafter (rule 4). Passes of up to 16 rows take bf16
  // inputs either way.
  const std::string act_long = act.empty() ? "bf16" : act;
  auto nref = engine(nv, "cpu_ref", {.activations = act});
  auto nref_long = engine(nv, "cpu_ref", {.prefill_chunk = 64, .activations = act_long});
  auto nplain = engine(nv, backend, {.activations = act});
  auto nplain_long = engine(nv, backend, {.prefill_chunk = 64, .activations = act_long});
  auto nspec = engine(nv, backend, {.speculative = true, .activations = act});
  std::unique_ptr<Engine> by_k_long, by_k_spec_long;  // the default on FP4 tensor cores: NVFP4 inputs by K
  if (act.empty()) {
    by_k_long = engine(nv, backend, {.prefill_chunk = 64});
    by_k_spec_long = engine(nv, backend, {.speculative = true, .prefill_chunk = 64});
  }
  for (const auto& item : golden.at("cases")) {
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    const auto want = tokens_of(*nref, p, 48);
    check(same_tokens(tokens_of(*nplain, p, 48), want), "GGML NVFP4 Qwen3.5: the float64 backend's tokens");
    check(same_tokens(tokens_of(*nspec, p, 48), want), "GGML NVFP4 Qwen3.5: the same with the MTP drafter");
    auto longer = p;
    for (int i = 0; i < 70; ++i) longer.push_back(want[size_t(i) % want.size()]);
    check(tokens_of(*nplain_long, longer, 24) == tokens_of(*nref_long, longer, 24),
          "GGML NVFP4 Qwen3.5: a long prompt, prefill in passes of up to 64 rows (" + act_long + " inputs)");
    if (by_k_long) {
      check(tokens_of(*by_k_spec_long, longer, 24) == tokens_of(*by_k_long, longer, 24),
            "GGML NVFP4 Qwen3.5: a long prompt in passes of up to 64 rows, NVFP4 inputs by K: the MTP drafter changes "
            "nothing");
      check(tokens_of(*by_k_spec_long, longer, 24, true) == tokens_of(*by_k_long, longer, 24, true),
            "  the same, seeded sampling");
    }
  }
}

// gpt-oss (tests/core/modelfile/tiny_gpt_oss.py): the tiny model as llama.cpp lays it out, with its experts in MXFP4
// and its attention in Q8_0, the same in float32, and the same at gpt-oss's head dimension (64).  With exact inputs
// (every linear's input rounded as its format does, binary16 pairs for GGML blocks) each gives transformers' tokens on
// every golden case (cases far from a tie in the next token and in every router's k-th expert): its biases, sinks,
// sliding windows (8 positions, a ring past them), YaRN rotary, routing and clamped expert activation, through
// prefill passes of up to 16 and 64 rows.  The file as the real model ships it, with the default 8-bit inputs (a
// coarser rounding than the golden cases' margins absorb): prompt lookup's rounds give plain decoding's tokens,
// greedy and seeded, and on CUDA the unfused kernels the fused ones' and, teacher forced, the float64 backend's next
// token at all but at most four of 24 places.
void check_exact_stems(const std::string& dir, const std::string& backend,
                       std::initializer_list<const char*> stems, const std::string& options = "") {
  for (const char* s : stems) {
    const std::string stem = s;
    std::ifstream f(dir + "/golden_" + stem + ".json");
    const json golden = json::parse(f);
    const std::string path = dir + "/tiny_" + stem + ".gguf";
    const std::string with = options.empty() ? "" : " (" + options + ")";
    auto exact = engine(path, backend, {.options = options, .activations = "exact"});
    auto exact_long = engine(path, backend, {.prefill_chunk = 64, .options = options, .activations = "exact"});
    for (const auto& item : golden.at("cases")) {
      const auto p = item.at("prompt").get<std::vector<int32_t>>();
      const auto want = item.at("tokens").get<std::vector<int32_t>>();
      check(same_tokens(tokens_of(*exact, p, int(want.size())), want),
            "tiny " + stem + ": transformers' tokens" + with);
      check(same_tokens(tokens_of(*exact_long, p, int(want.size())), want),
            "tiny " + stem + ": transformers' tokens, prefill in passes of up to 64 rows" + with);
    }
  }
}

std::vector<std::vector<int32_t>> make_repeated_prompts(int base, int mod) {
  std::vector<std::vector<int32_t>> prompts;
  for (const int n : {40, 90}) {
    std::vector<int32_t> p;
    for (int i = 0; i < n; ++i) p.push_back(int32_t(base + (i * 37 + n) % mod));
    for (int i = 0; i < n; ++i) p.push_back(p[size_t(i)]);  // twice over: lookup drafts
    prompts.push_back(std::move(p));
  }
  return prompts;
}

std::vector<int32_t> tokens_for_prompts(Engine& e, const std::vector<std::vector<int32_t>>& prompts, int n = 24) {
  std::vector<int32_t> all;
  for (const auto& p : prompts) {
    const auto t = tokens_of(e, p, n);
    all.insert(all.end(), t.begin(), t.end());
  }
  return all;
}

void count_draft_matches(const std::vector<flyx_round_result>& trace, const json& rounds, int* same, int* total) {
  *same = *total = 0;
  for (size_t i = 1; i < trace.size() && i - 1 < rounds.size(); ++i) {
    const auto d = rounds[i - 1].at("drafts").get<std::vector<int32_t>>();
    for (int j = 0; j < trace[i].n_drafts && j < int(d.size()); ++j, ++(*total))
      *same += trace[i].drafts[j] == d[size_t(j)];
  }
}

void gpt_oss(const std::string& dir, const std::string& backend) {
  check_exact_stems(dir, backend, {"gpt_oss", "gpt_oss_f32", "gpt_oss_hd64"});
  const std::string path = dir + "/tiny_gpt_oss.gguf";
  std::ifstream f(dir + "/golden_gpt_oss.json");
  const json golden = json::parse(f);
  auto plain = engine(path, backend), lookup = engine(path, backend, {.speculative = true, .drafter = "none",
                                                                      .lookup = true});
  {
    auto def = engine(path, backend, {.kv = FLYX_KV_DEFAULT});
    check(def->model().default_kv_format() == kv_storage::KvFormat::fp8 && def->options().kv == FLYX_KV_FP8,
          "tiny gpt_oss: default K/V cache resolves to FP8");
  }
  auto plain_bf16 = engine(path, backend, {.activations = "bf16"});
  auto lookup_bf16 = engine(path, backend, {.speculative = true, .drafter = "none", .activations = "bf16",
                                            .lookup = true});
  // MXFP8 inputs where the backend computes them (CUDA: sm_120's block-scaled tensor cores)
  std::string no_mxfp8;
  auto plain_mxfp8 = engine(path, backend, {.activations = "mxfp8"}, &no_mxfp8);
  auto lookup_mxfp8 = plain_mxfp8 ? engine(path, backend, {.speculative = true, .drafter = "none",
                                                       .activations = "mxfp8", .lookup = true})
                              : nullptr;
  if (!plain_mxfp8) std::printf("  skip MXFP8 inputs on %s: %s\n", backend.c_str(), no_mxfp8.c_str());
  // MXFP8 in prefill passes, 8 bits in rounds
  auto plain_mxfp8_q8 = plain_mxfp8 ? engine(path, backend, {.activations = "mxfp8/q8"}) : nullptr;
  auto lookup_mxfp8_q8 = plain_mxfp8 ? engine(path, backend, {.speculative = true, .drafter = "none",
                                                        .activations = "mxfp8/q8", .lookup = true})
                               : nullptr;
  std::unique_ptr<Engine> unfused, ref, ref_bf16, ref_mxfp8, ref_mxfp8_q8;
  if (backend != "cpu_ref") {
    unfused = engine(path, backend, {.options = "fusion=0"});
    ref = engine(path, "cpu_ref");
    ref_bf16 = engine(path, "cpu_ref", {.activations = "bf16"});
    ref_mxfp8 = engine(path, "cpu_ref", {.activations = "mxfp8"});
    ref_mxfp8_q8 = engine(path, "cpu_ref", {.activations = "mxfp8/q8"});
  }
  for (const auto& item : golden.at("cases")) {
    auto p = item.at("prompt").get<std::vector<int32_t>>();
    const size_t n = p.size();
    for (size_t i = 0; i < 2 * n; ++i) p.push_back(p[i % n]);  // the prompt three times over: lookup drafts
    const auto want = tokens_of(*plain, p, 24);
    check(tokens_of(*lookup, p, 24) == want, "tiny gpt_oss: prompt lookup's rounds give plain decoding's tokens");
    check(tokens_of(*lookup, p, 24, true) == tokens_of(*plain, p, 24, true),
          "tiny gpt_oss: prompt lookup preserves seeded sampling");
    check(tokens_of(*lookup_bf16, p, 24) == tokens_of(*plain_bf16, p, 24),
          "tiny gpt_oss, the experts' inputs in bf16: prompt lookup's rounds give plain decoding's tokens");
    if (plain_mxfp8)
      check(tokens_of(*lookup_mxfp8, p, 24) == tokens_of(*plain_mxfp8, p, 24),
            "tiny gpt_oss, the experts' inputs in MXFP8: prompt lookup's rounds give plain decoding's tokens");
    {  // two requests decoding at once (truly batched in launch_batch: attention with biases/sinks/window + GPU MoE),
       // each its own tokens, past the window's ring (greedy, sampled, bf16, MXFP8, and fusion=0)
      two_sessions(*plain, *plain, p, "tiny gpt_oss");
      two_sessions(*plain, *plain, p, "tiny gpt_oss (sampled)", true);
      two_sessions(*plain_bf16, *plain_bf16, p, "tiny gpt_oss, bf16 inputs");
      if (plain_mxfp8) two_sessions(*plain_mxfp8, *plain_mxfp8, p, "tiny gpt_oss, MXFP8 inputs");
      if (unfused) two_sessions(*unfused, *plain, p, "tiny gpt_oss (fusion=0)");
    }
    if (plain_mxfp8_q8)
      check(tokens_of(*lookup_mxfp8_q8, p, 24) == tokens_of(*plain_mxfp8_q8, p, 24),
            "tiny gpt_oss, the experts' inputs in MXFP8 in prefill, 8 bits in rounds: prompt lookup's rounds give "
            "plain decoding's tokens");
    if (unfused) {
      check(tokens_of(*unfused, p, 24) == want, "tiny gpt_oss: fusion=0 gives the fused kernels' tokens");
      const auto ref_tokens = tokens_of(*ref, p, 24);
      const int agree = forced_agreement(*plain, p, ref_tokens);
      // these prompts are not the golden cases' (no margin kept): where the reference's two best nearly tie
      check(agree >= 20, "tiny gpt_oss: teacher forced, the float64 backend's tokens at " + std::to_string(agree) +
                             " of 24 places (8-bit inputs)");
      const int agree_bf16 = forced_agreement(*plain_bf16, p, tokens_of(*ref_bf16, p, 24));
      check(agree_bf16 >= 20, "tiny gpt_oss, the experts' inputs in bf16: teacher forced, the float64 backend's "
                              "tokens at " + std::to_string(agree_bf16) + " of 24 places");
      if (plain_mxfp8) {
        const int agree_mxfp8 = forced_agreement(*plain_mxfp8, p, tokens_of(*ref_mxfp8, p, 24));
        check(agree_mxfp8 >= 20, "tiny gpt_oss, the experts' inputs in MXFP8: teacher forced, the float64 backend's "
                               "tokens at " + std::to_string(agree_mxfp8) + " of 24 places");
        const int agree_mxfp8_q8 = forced_agreement(*plain_mxfp8_q8, p, tokens_of(*ref_mxfp8_q8, p, 24));
        check(agree_mxfp8_q8 >= 20, "tiny gpt_oss, the experts' inputs in MXFP8 in prefill, 8 bits in rounds: teacher "
                                "forced, the float64 backend's tokens at " + std::to_string(agree_mxfp8_q8) +
                                " of 24 places");
      }
    }
  }
  if (backend != "cpu_ref") {
    // seq_limits: attention writes a pass's rows into a sliding window's ring before it attends.  The session's ring is
    // 128 slots here (round64(8 + max(3 * 16 + wide_rows, 16)): the window of 8 beside the rounds' rows or the session's
    // 16-row passes, wide_rows 16 or 64 alike), so it holds 120 rows past the window.  A wider pass (a temporary plan's,
    // a layer-major one's, a request's published pass) runs through a ring of its own for the pass (the backend's pass
    // ring: round64(8 + rows) slots in the plan's own prefill buffers), so the window caps no pass: max_rows is the
    // backend's launch width, while max_snap_lag stays the ring's 120 (a checkpoint copies its window from the
    // session's ring).  A pass of three session rings from position 16 then gives its last row, and a 16-row pass after
    // it on the engine's own plan (the window the pass ring copied back), the logits of an engine whose session ring
    // holds the whole pass (passes of 384 rows: 448 slots), bit for bit; so does a layer-major pass of sub-passes of up
    // to 192 rows (past the 120 where the alignment cuts them no shorter).  A cache the pass ring does not take (a
    // relative attention's, a ring with sinks, a drafter's, an indexed or pageable one) keeps the ring's room as its cap
    // (window_ring_pass_rows: window_ring_test's pass_rows; inkling2_test's 5f a pageable ring's); none of this model's
    // does.  The engines hold 1024 positions (the passes take 416), their passes the defaults' 16 rows (the ring of 128).
    constexpr int kWide = 384, kAfter = 16;  // three session rings; a pass of the engine's own after it
    auto narrow = engine(path, backend, {.max_ctx = 1024});
    const auto* api = narrow->api();
    Session s(narrow.get());
    std::string err;
    check(s.init(&err), "tiny gpt_oss: seq_limits: Session::init: " + err);
    flyx_seq_limits lim{};
    check(api->seq_limits && api->seq_limits(s.seq(), 0, &lim) == 0, "tiny gpt_oss: seq_limits: the backend reports them");
    // Queried before the check: a call's arguments are evaluated in no set order, and MSVC built the message (reading
    // the abilities) before the condition (the query) ran, printing the zero-initialized "launch 0".
    flyx_backend_abilities abilities{};
    const bool queried = flyx_backend_query_abilities(api, narrow->bmodel(), &abilities) == 0;
    check(queried && abilities.prefill_launch_rows > kWide,
          "tiny gpt_oss: seq_limits: the backend reports a launch width past the pass (" +
              std::to_string(abilities.prefill_launch_rows) + ")");
    check(lim.max_rows > 120 && lim.max_rows >= abilities.prefill_launch_rows,
          "tiny gpt_oss: seq_limits: the window's ring caps no pass, max_rows the launch width (" +
              std::to_string(lim.max_rows) + ", launch " + std::to_string(abilities.prefill_launch_rows) + ")");
    check(lim.max_snap_lag == 120, "tiny gpt_oss: seq_limits: a checkpoint lags the pass end by the ring's 120 rows at "
                                   "most (" + std::to_string(lim.max_snap_lag) + ")");
    flyx_plan* wide = nullptr;
    check(plan::lower_prefill(api, narrow->bmodel(), narrow->model(), kWide, &wide, /*temporary=*/true) == 0,
          "tiny gpt_oss: seq_limits: a temporary plan " + std::to_string(kWide) + " rows wide lowers");
    const auto prompt = golden.at("cases").at(0).at("prompt").get<std::vector<int32_t>>();
    std::vector<int32_t> toks(16 + static_cast<size_t>(kWide) + kAfter);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = prompt[i % prompt.size()];
    // The last row's logits, greedy, after 16 rows on the engine's own plan, `rows` rows on `pass`, then `after` rows
    // on the engine's own plan again.
    auto last_logits = [&](Engine& e, flyx_plan* pass, int rows, int after) {
      Session t(&e);
      flyx_gen_params g{};
      g.top_p = 1.f;
      flyx_round_result rr{};
      std::vector<float> z(size_t(e.model().desc().vocab));
      bool ok = pass && t.init(&err) && api->prefill(e.prefill_plan(), t.seq(), toks.data(), 16, nullptr) == 0 &&
                api->prefill(pass, t.seq(), toks.data() + 16, rows, after > 0 ? nullptr : &g) == 0;
      if (ok && after > 0) ok = api->prefill(e.prefill_plan(), t.seq(), toks.data() + 16 + rows, after, &g) == 0;
      ok = ok && api->read(t.seq(), &rr) == 0 && api->logits(t.seq(), 0, z.data()) == 0;
      if (!ok) z.clear();
      return z;
    };
    auto roomy = engine(path, backend, {.prefill_chunk = kWide, .max_ctx = 1024});
    auto same_bits = [](const std::vector<float>& a, const std::vector<float>& b) {
      return !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    check(same_bits(last_logits(*narrow, wide, kWide, 0), last_logits(*roomy, roomy->prefill_plan(), kWide, 0)),
          "tiny gpt_oss: seq_limits: a pass of three rings from position 16 gives its last row the logits of a ring "
          "that holds it, bit for bit");
    check(same_bits(last_logits(*narrow, wide, kWide, kAfter), last_logits(*roomy, roomy->prefill_plan(), kWide, kAfter)),
          "tiny gpt_oss: seq_limits: a 16-row pass after it reads the window the pass ring left in the session's ring");
    if (wide) api->plan_free(wide);

    const auto nodes = narrow->model().prefill_program();
    flyx_program split{FLYX_PHASE_PREFILL, 0, kWide, int32_t(nodes.size()), nodes.data()};
    split.temporary = 1;
    split.order = FLYX_PROGRAM_ORDER_LAYER_BY_LAYER;
    split.sub_rows = kWide / 2;
    flyx_plan* layered = nullptr;
    check(api->lower(narrow->bmodel(), &split, &layered) == 0,
          "tiny gpt_oss: a layer-major temporary plan of 192-row sub-passes lowers");
    check(same_bits(last_logits(*narrow, layered, kWide, kAfter),
                    last_logits(*roomy, roomy->prefill_plan(), kWide, kAfter)),
          "tiny gpt_oss: window and sinks over sub-passes past the ring's room match one pass in a ring that holds it");
    if (layered) api->plan_free(layered);
  }
}

// Nemotron-H with experts (tests/core/modelfile/tiny_nemotron_h.py): Mamba-2 mixers, attention without a rotary,
// gateless experts beside a shared one, and mixers with no experts after them.  With exact inputs the file in the real
// files' block types, the same in float32 and a wider one in GGML's NVFP4 give transformers' tokens on every golden
// case, through passes of up to 16 and 64 rows (the NVFP4 experts' inputs, which the option moe_nvfp4 chooses and not
// the activations, in bf16 and in two FP4 terms: the default's one term is coarse enough to move a random model's
// tokens).  As the real models run (8-bit inputs; one FP4 term in the NVFP4 file's passes of more than 16 rows):
// prompt lookup's rounds, which roll the SSM's state back to the rows accepted, give plain decoding's tokens, greedy
// and seeded, so do two sessions' rounds launched together, a session that goes on from a checkpoint or an edited
// prompt gives a fresh one's, and on CUDA fusion=0 the fused kernels' and, teacher forced (NVFP4 experts with bf16
// inputs in rounds, moe_nvfp4_rounds=mma: the float64 backend rounds no NVFP4 expert's inputs to 8 bits), the float64
// backend's next token at all but at most four of 24 places.  In passes of up to 64 rows, where the NVFP4 experts take
// FP4 inputs, fusion=0 gives the fused kernels' tokens both with the default bf16 activations (moe_act16=1) and with
// float32 activations (moe_act16=0).
void nemotron_h_as_run(const std::string& dir, const std::string& backend, const std::string& stem) {
  const std::string what = "tiny " + stem, path = dir + "/tiny_" + stem + ".gguf";
  std::ifstream f(dir + "/golden_" + stem + ".json");
  const json golden = json::parse(f);
  auto plain = engine(path, backend), lookup = engine(path, backend, {.speculative = true, .drafter = "none",
                                                                      .lookup = true});
  std::unique_ptr<Engine> unfused, ref, finer, fused_long, unfused_long, fused_long_act16, unfused_long_act16;
  if (backend != "cpu_ref") {
    unfused = engine(path, backend, {.options = "fusion=0"});
    ref = engine(path, "cpu_ref");
    if (stem.ends_with("nvfp4")) finer = engine(path, backend, {.options = "moe_nvfp4_rounds=mma"});
    fused_long = engine(path, backend, {.prefill_chunk = 64, .options = "moe_act16=0"});
    unfused_long = engine(path, backend, {.prefill_chunk = 64, .options = "fusion=0,moe_act16=0"});
    fused_long_act16 = engine(path, backend, {.prefill_chunk = 64});
    unfused_long_act16 = engine(path, backend, {.prefill_chunk = 64, .options = "fusion=0"});
  }
  for (const auto& item : golden.at("cases")) {
    auto p = item.at("prompt").get<std::vector<int32_t>>();
    const size_t n = p.size();
    for (size_t i = 0; i < 2 * n; ++i) p.push_back(p[i % n]);  // the prompt three times over: lookup drafts
    const auto want = tokens_of(*plain, p, 24);
    check(tokens_of(*lookup, p, 24) == want, what + ": prompt lookup's rounds give plain decoding's tokens");
    check(tokens_of(*lookup, p, 24, true) == tokens_of(*plain, p, 24, true),
          what + ": prompt lookup preserves seeded sampling");
    two_sessions(*plain, *plain, p, what);
    two_sessions(*plain, *plain, p, what + " (sampled)", true);
    two_sessions(*lookup, *plain, p, what + ", prompt lookup's rounds");
    if (unfused) two_sessions(*unfused, *plain, p, what + " (fusion=0)");
    {  // one session: the reply, the conversation gone on with, then a prompt edited past its middle
      Session s(lookup.get());
      std::string err;
      check(s.init(&err), what + ": Session::init: " + err);
      check(generate_tokens(s, p, 24) == want, what + ": a session's first reply");
      std::vector<int32_t> on = p;
      on.insert(on.end(), want.begin(), want.end());
      on.insert(on.end(), {65, 66, 67});
      check(generate_tokens(s, on, 16) == tokens_of(*lookup, on, 16),
            what + ": a session that goes on gives a fresh one's tokens");
      std::vector<int32_t> edited = p;
      edited[p.size() * 3 / 4] = (edited[p.size() * 3 / 4] + 1) % 256;
      check(generate_tokens(s, edited, 16) == tokens_of(*lookup, edited, 16),
            what + ": an edited prompt gives a fresh session's tokens");
    }
    if (unfused) {
      check(tokens_of(*unfused, p, 24) == want, what + ": fusion=0 gives the fused kernels' tokens");
      check(tokens_of(*unfused_long, p, 24) == tokens_of(*fused_long, p, 24),
            what + ": fusion=0 gives the fused kernels' tokens, prefill in passes of up to 64 rows (moe_act16=0)");
      check(tokens_of(*unfused_long_act16, p, 24) == tokens_of(*fused_long_act16, p, 24),
            what + ": fusion=0 gives the fused kernels' tokens, prefill in passes of up to 64 rows (moe_act16=1)");
      const int agree = forced_agreement(finer ? *finer : *plain, p, tokens_of(*ref, p, 24));
      check(agree >= 20, what + ": teacher forced, the float64 backend's tokens at " + std::to_string(agree) +
                             " of 24 places (8-bit inputs)");
    }
  }
}

void nemotron_h(const std::string& dir, const std::string& backend) {
  check_exact_stems(dir, backend, {"nemotron_h", "nemotron_h_f32"});
  if (backend == "cpu_ref") {
    check_exact_stems(dir, backend, {"nemotron_h_nvfp4"});
  } else {
    for (const char* inputs : {"moe_nvfp4=1", "moe_a4_gu_terms=2,moe_a4_dn_terms=2"})
      check_exact_stems(dir, backend, {"nemotron_h_nvfp4"}, inputs);
  }
  for (const char* stem : {"nemotron_h", "nemotron_h_nvfp4"}) nemotron_h_as_run(dir, backend, stem);
}

// gpt-oss's thinking budget through the request path (core/exec/request.h: the prompt the template renders, the
// budget's markers, what a spent budget refuses and the reply's parser from the format, harmony's), on the tiny gpt-oss
// with a template whose generation prompt leaves an analysis message open (a random model opens none itself).  Under a
// budget of 6 the reply is the reply without one for its first 6 tokens, then <|end|>, then the model's own tokens,
// nothing written for it; its parser reads the 6 as thinking.  On the float64 backend the tokens after <|end|> are what
// the model writes after the prompt, the 6 and <|end|> with no budget.  Prompt lookup's rounds give plain decoding's
// reply under the budget.  The question is the first of a few whose reply thinks past the budget without one and goes
// on after the close, the spent budget refusing none of its tokens (the random model may end a message or the reply
// anywhere).  What a spent budget refuses is harmony's rule, made at load, asked about the tokens a refusal may name
// (the tiny tokenizer's: its words bytes but for two merges): the a that begins analysis and the c that begins
// commentary (no tools offered), <|message|> and the < that would begin to spell it.  A refusal of harmony's own held
// in the reply: replies sampled nearly uniformly, the seed the first whose reply, cut by the budget with nothing
// refused, has a token after the cut that the rule refuses (in the header after the <|end|>, which ends only as the
// final channel's: < and <|message|> refused until then); under the rule the reply to that token, then another token in
// its place that the rule allows, the budget's refusal counted, prompt lookup's reply plain decoding's.  A reply that
// ends its analysis itself, its own <|end|> as the budget runs out (a budget of its analysis's length; sampled), has
// that close its own, nothing written for it; the budget is spent all the same, and the rule holds after the close: the
// reply with no budget where the rule refuses none of what follows, else that reply up to the first token it refuses.
void gpt_oss_thinking_budget(const std::string& dir, const std::string& backend) {
  constexpr int kBudget = 6, kAfter = 4, kLook = 48;
  Load harmony{.chat_template =
                   "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endfor %}"
                   "{% if add_generation_prompt %}<|start|>assistant<|channel|>analysis<|message|>{% endif %}"};
  Load lookup = harmony;
  lookup.speculative = true, lookup.drafter = "none", lookup.lookup = true;
  const std::string path = dir + "/tiny_gpt_oss.gguf";
  auto plain = engine(path, backend, harmony), drafted = engine(path, backend, lookup);
  const Tokenizer& tok = plain->tokenizer();
  struct Reply {
    std::vector<int32_t> prompt, tokens, close;
    std::shared_ptr<const ThinkingBudget::Refusals> refusals;
    std::string reasoning, content;
    int fixes = 0;  // tokens the budget refused
  };
  // temperature above 0: sampled with that seed; refusing false: the budget's close alone, nothing refused once it is
  // spent.
  auto reply = [](Engine& e, const std::string& question, int budget, int n, float temperature = 0.f,
                  uint64_t seed = 1, bool refusing = true) {
    Session s(&e);
    std::string err;
    Request rq;
    rq.messages.emplace_back();
    rq.messages.back().role = "user";
    rq.messages.back().content = question;
    rq.thinking_budget = budget;
    rq.gen.max_new_tokens = n;
    rq.gen.sampling.temperature = temperature;
    rq.gen.sampling.seed = seed;
    RenderedChat rc;
    PreparedRequest p;
    if (!s.init(&err) || !render_request(e.chat(), e.tokenizer(), rq, &rc, &err) ||
        !prepare_request(e, s, rq, rc, &p, &err) || !p.parser)
      throw std::runtime_error("a chat request on the tiny gpt-oss: " + err);
    Reply r;
    r.refusals = p.gen.thinking_refusals;
    if (!refusing) p.gen.thinking_refusals = nullptr;
    auto take = [&](const std::vector<OutputEvent>& ev) {
      for (const auto& x : ev) {
        if (x.kind == OutputEvent::kReasoning) r.reasoning += x.text;
        if (x.kind == OutputEvent::kContent) r.content += x.text;
      }
    };
    GenerateResult res;
    if (generate(s, p.gen,
                 [&](std::string_view text, const int32_t* ids, int count) {
                   r.tokens.insert(r.tokens.end(), ids, ids + count);
                   take(p.parser->feed(text));
                   return true;
                 },
                 &res, &err) != 0)
      throw std::runtime_error("generate: " + err);
    take(p.parser->finish());
    r.prompt = p.gen.prompt, r.close = p.gen.thinking_close, r.fixes = res.thinking_fixes;
    return r;
  };
  const int32_t end = tok.added_id("<|end|>"), message = tok.added_id("<|message|>");
  auto no_end = [&](const std::vector<int32_t>& t, size_t from, size_t to) {
    return t.size() >= to && std::find(t.begin() + std::ptrdiff_t(from), t.begin() + std::ptrdiff_t(to), end) ==
                                 t.begin() + std::ptrdiff_t(to);
  };
  const Reply marks = reply(*plain, "Hi.", kBudget, 1);  // the markers and the rule the request takes
  const std::vector<int32_t> a = tok.encode("a"), c = tok.encode("c"), less = tok.encode("<");
  const auto& rule = marks.refusals;
  auto asked = [&](const std::vector<int32_t>& t) {
    return rule && t.size() == 1 && std::find(rule->asked.begin(), rule->asked.end(), t[0]) != rule->asked.end();
  };
  check(marks.close == std::vector<int32_t>{end} && rule && rule == plain->thinking_refusals(false) && asked(less) &&
            asked({message}) && !asked(a) && !asked(c) && !asked(tok.encode("f")),
        "tiny gpt_oss: a request's budget closes with <|end|>, and once spent holds the reply to harmony's rule (no "
        "tools offered), asked one by one where it holds tokens free about <|message|> and <, as the tokenizer writes "
        "them, not a letter");
  if (!rule) return;
  // Where the rule first refuses one of the reply's tokens after its close at `close` (none: npos), a stop token (the
  // model file's) where the rule says the reply may not end there.
  const std::vector<int32_t>& stops = plain->eos();
  auto first_refused = [&](const std::vector<int32_t>& t, size_t close) {
    std::string after;
    for (size_t k = close + 1; k < t.size(); ++k) {
      const bool stop = std::find(stops.begin(), stops.end(), t[k]) != stops.end();
      if (stop ? !rule->rule.may_stop(after) : rule->rule.refuses(after, rule->text(t[k]))) return k;
      rule->rule.follow(&after, rule->text(t[k]));
    }
    return std::string::npos;
  };
  const int capped_n = kBudget + 1 + kAfter;  // the thinking, <|end|>, and the model's own tokens after it
  std::string question;
  Reply unbudgeted, capped;
  for (const char* q : {"Name the third planet.", "Count to five, slowly.", "What is two and two?",
                        "Say hello in French.", "Which is larger, 7 or 9?", "Spell the word cat."}) {
    unbudgeted = reply(*plain, q, -1, kBudget + 2);
    if (!no_end(unbudgeted.tokens, 0, kBudget + 1)) continue;  // it ends its analysis (or the reply) itself in time
    capped = reply(*plain, q, kBudget, capped_n);
    if (capped.tokens.size() < size_t(capped_n) || capped.fixes != 1) continue;  // ends soon, or the rule refuses
    question = q;
    break;
  }
  check(!question.empty(), "tiny gpt_oss: a question whose reply thinks past the budget and goes on after the close, "
                           "nothing refused");
  if (question.empty()) return;
  const std::vector<int32_t> thought(capped.tokens.begin(), capped.tokens.begin() + kBudget);
  const std::vector<int32_t> after(capped.tokens.begin() + kBudget + 1, capped.tokens.end());
  check(std::equal(thought.begin(), thought.end(), unbudgeted.tokens.begin()) && capped.tokens[kBudget] == end,
        "tiny gpt_oss, budget 6 (\"" + question + "\"): the unbudgeted reply's first 6 tokens, then <|end|>");
  check(capped.reasoning == tok.decode(thought), "  its parser reads the 6 as thinking (\"" + capped.reasoning + "\")");
  if (backend == "cpu_ref") {
    std::vector<int32_t> head = capped.prompt;
    head.insert(head.end(), capped.tokens.begin(), capped.tokens.begin() + kBudget + 1);
    check(tokens_of(*plain, head, int(after.size())) == after,
          "  after <|end|>, the model's own tokens: what it writes there with no budget, nothing written for it");
  }
  check(reply(*drafted, question, kBudget, capped_n).tokens == capped.tokens,
        "  prompt lookup's rounds under the budget give plain decoding's reply");

  // A refusal of harmony's own: the first seed whose sampled reply, cut at the budget with nothing refused, has after
  // its <|end|> a token the rule refuses.
  constexpr float kHot = 8.f;
  uint64_t seed = 0;
  size_t at = std::string::npos;
  Reply free;
  for (uint64_t s = 1; s <= 128 && at == std::string::npos; ++s) {
    free = reply(*plain, question, kBudget, kLook, kHot, s, false);
    if (free.tokens.size() <= size_t(kBudget) || free.tokens[kBudget] != end || !no_end(free.tokens, 0, kBudget))
      continue;  // the model ends its analysis (or the reply) itself before the budget does
    at = first_refused(free.tokens, kBudget), seed = s;
  }
  check(at != std::string::npos, "tiny gpt_oss, sampled: a seed whose reply has, after the budget's <|end|>, a token "
                                 "harmony's rule refuses");
  if (at != std::string::npos) {
    const Reply held = reply(*plain, question, kBudget, kLook, kHot, seed),
                held_looked = reply(*drafted, question, kBudget, kLook, kHot, seed);
    std::string after_close;
    for (size_t k = kBudget + 1; k < at; ++k) rule->rule.follow(&after_close, rule->text(held.tokens[k]));
    check(held.tokens.size() > at &&
              std::equal(free.tokens.begin(), free.tokens.begin() + long(at), held.tokens.begin()) &&
              held.tokens[at] != free.tokens[at] && !rule->rule.refuses(after_close, rule->text(held.tokens[at])) &&
              held.fixes > free.fixes,
          "  seed " + std::to_string(seed) + ": under the rule, the reply to its token " + std::to_string(at) + " (\"" +
              std::string(rule->text(free.tokens[at])) + "\", refused), then \"" +
              (held.tokens.size() > at ? std::string(rule->text(held.tokens[at])) : std::string()) +
              "\" in its place, which the rule allows (" + std::to_string(held.fixes) + " refused by the budget, " +
              std::to_string(free.fixes) + " without the rule)");
    check(held_looked.tokens == held.tokens, "    prompt lookup's rounds give plain decoding's reply");
  }

  // The model's own <|end|> as the budget runs out, under a budget of its analysis's length: replies sampled nearly
  // uniformly (the random model's greedy ones seldom write <|end|>), the seed the first of a few dozen whose reply with
  // no budget ends its analysis itself, about once in a vocabulary of 512 tokens.  The seed, not the question, is
  // what varies: the noise is keyed on the seed, the position and the token, so that at one seed nearly uniform
  // replies to different questions are nearly one reply.
  int analysis = -1;
  seed = 0;
  for (uint64_t s = 1; s <= 128 && analysis < 0; ++s) {
    const std::vector<int32_t> t = reply(*plain, question, -1, kLook, kHot, s).tokens;
    const auto end_at = std::find(t.begin(), t.end(), end);
    if (end_at != t.end() && end_at != t.begin()) analysis = int(end_at - t.begin()), seed = s;
  }
  check(analysis > 0, "tiny gpt_oss, sampled: a seed whose reply ends its analysis itself within " +
                          std::to_string(kLook) + " tokens");
  if (analysis < 0) return;
  const int n = analysis + 1 + kAfter + 1;
  const Reply natural = reply(*plain, question, -1, n, kHot, seed),
              at_end = reply(*plain, question, analysis, n, kHot, seed),
              looked = reply(*drafted, question, analysis, n, kHot, seed);
  const size_t refused = first_refused(natural.tokens, size_t(analysis));
  const size_t same = refused == std::string::npos ? natural.tokens.size() : refused;
  check(at_end.tokens.size() > size_t(analysis) &&
            std::equal(natural.tokens.begin(), natural.tokens.begin() + long(same), at_end.tokens.begin()) &&
            (refused == std::string::npos ? at_end.tokens == natural.tokens && at_end.fixes == 0 &&
                                                at_end.reasoning == natural.reasoning &&
                                                at_end.content == natural.content
                                          : at_end.tokens[refused] != natural.tokens[refused] && at_end.fixes >= 1),
        "tiny gpt_oss, sampled (seed " + std::to_string(seed) + "), budget " + std::to_string(analysis) + ": its "
        "analysis that long, its own <|end|> the close, nothing written for it; the budget spent, " +
            (refused == std::string::npos ? std::string("the rule refusing none of what follows: the reply with no "
                                                        "budget")
                                          : "the reply with no budget up to its token " + std::to_string(refused) +
                                                ", which the rule refuses") +
            " (" + std::to_string(at_end.tokens.size()) + " tokens)");
  check(looked.tokens == at_end.tokens, "  prompt lookup's rounds give it too");
}

// Gemma 4 (tests/core/modelfile/tiny_gemma4.py): the tiny model as llama.cpp lays it out, its linears and embedding in
// Q8_0, the same in float32, and in float32 with global heads of 512 as every real Gemma 4's (tiny_gemma4_hd512_f32:
// the CUDA backend's kernels for heads of 512, v k's projection).  With exact inputs all give transformers' tokens
// on every golden case: sliding
// windows of 8 (a ring past them) beside global layers of wider heads whose v is k's projection, proportional rotary
// on a quarter of those heads, per-head q, k and (weightless) v norms with q.k unscaled, norms after attention and the
// MLP, GELU (tanh) MLPs, each layer's scalar, the scaled embedding tied to the softcapped head, through prefill passes
// of up to 16 and 64 rows.  The file with its default 8-bit inputs: prompt lookup's rounds give plain decoding's
// tokens, greedy and seeded; two sessions whose rounds are launched together each their own, past the window's ring;
// golden()'s sequence in one session (a continuation, an edited prompt) a fresh session's; on CUDA the unfused kernels
// the fused ones' and, teacher forced, the float64 backend's next token at all but at most four of 24 places (CUDA's
// heads of 512 further: gemma4_head_dim_512).
void gemma4_dense(const std::string& dir, const std::string& backend) {
  check_exact_stems(dir, backend, {"gemma4", "gemma4_f32", "gemma4_hd512_f32"});
  const std::string path = dir + "/tiny_gemma4.gguf";
  std::ifstream f(dir + "/golden_gemma4.json");
  const json golden = json::parse(f);
  auto plain = engine(path, backend), lookup = engine(path, backend, {.speculative = true, .drafter = "none",
                                                                      .lookup = true});
  {
    auto def = engine(path, backend, {.kv = FLYX_KV_DEFAULT});
    check(def->model().default_kv_format() == kv_storage::KvFormat::binary16 && def->options().kv == FLYX_KV_16,
          "tiny gemma4: default K/V cache stays binary16 (no head-dim-512 scaled kernels yet)");
  }
  std::unique_ptr<Engine> unfused, ref;
  if (backend != "cpu_ref") {
    unfused = engine(path, backend, {.options = "fusion=0"});
    ref = engine(path, "cpu_ref");
  }
  for (const auto& item : golden.at("cases")) {
    auto p = item.at("prompt").get<std::vector<int32_t>>();
    const size_t n = p.size();
    for (size_t i = 0; i < 2 * n; ++i) p.push_back(p[i % n]);  // the prompt three times over: lookup drafts
    const auto want = tokens_of(*plain, p, 24);
    check(tokens_of(*lookup, p, 24) == want, "tiny gemma4: prompt lookup's rounds give plain decoding's tokens");
    check(tokens_of(*lookup, p, 24, true) == tokens_of(*plain, p, 24, true),
          "tiny gemma4: prompt lookup preserves seeded sampling");
    two_sessions(*plain, *plain, p, "tiny gemma4");
    two_sessions(*plain, *plain, p, "tiny gemma4 (sampled)", true);
    one_session(*plain, *plain, p, "tiny gemma4");
    if (unfused) {
      check(tokens_of(*unfused, p, 24) == want, "tiny gemma4: fusion=0 gives the fused kernels' tokens");
      two_sessions(*unfused, *plain, p, "tiny gemma4 (fusion=0)");
      const int agree = forced_agreement(*plain, p, tokens_of(*ref, p, 24));
      check(agree >= 20, "tiny gemma4: teacher forced, the float64 backend's tokens at " + std::to_string(agree) +
                             " of 24 places (8-bit inputs)");
    }
  }
}

// Gemma 4 with experts beside every MLP (26B-A4B's layers, tiny_gemma4_moe.gguf): transformers' tokens on float32
// weights, from the GGUF file and from transformers' layout through python/convert (tiny_gemma4_moe_f32.flyx: its MoE
// rules, models/gemma4's .flyx names of the experts), and its tokens teacher forced in passes of 64 rows (bf16 tensor
// cores) and on Q8_0 weights (half-precision inputs).  A row's experts are the router's two best of eight: of the
// hundreds of choices a case makes some nearly tie, and the rounding of an input moves an expert there, which can move
// a token.  Prompt lookup's rounds and the unfused kernels give plain decoding's tokens; the float64 backend's,
// teacher forced, at 8-bit inputs.  On CUDA, wide lookup rounds (wide=1: the generic MoE layer on every row, the MLP
// beside the experts included) give plain decoding's tokens, and drafts that go wrong part way are rejected there
// (wide_lookup_walk), on the Q8_0 file and the float32 one.
void gemma4_moe(const std::string& dir, const std::string& backend) {
  const std::string moe = dir + "/tiny_gemma4_moe.gguf", moe32 = dir + "/tiny_gemma4_moe_f32.gguf";
  std::ifstream fm(dir + "/golden_gemma4_moe.json"), fm32(dir + "/golden_gemma4_moe_f32.json");
  const json gm = json::parse(fm), gm32 = json::parse(fm32);
  auto f32_exact = engine(moe32, backend, {.activations = "exact"});
  auto f32_long = engine(moe32, backend, {.prefill_chunk = 64, .activations = "exact"});
  auto flyx32_exact = engine(dir + "/tiny_gemma4_moe_f32.flyx", backend, {.activations = "exact"});
  auto q8_exact = engine(moe, backend, {.activations = "exact"});
  const std::pair<Engine*, std::string> f32_files[] = {
      {f32_exact.get(), "tiny gemma4_moe_f32"}, {flyx32_exact.get(), "tiny gemma4_moe_f32 .flyx (python/convert)"}};
  for (const auto& item : gm32.at("cases")) {
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    const auto want = item.at("tokens").get<std::vector<int32_t>>();
    for (const auto& [e, what] : f32_files) {
      if (backend == "cpu_ref") {
        check(same_tokens(tokens_of(*e, p, int(want.size())), want), what + ": transformers' tokens");
      } else {  // a pass's 1..16-row GEMMs read float32 inputs as two bf16 halves: a closer routing tie moves
        const int short_agree = forced_agreement(*e, p, want);
        check(short_agree + 1 >= int(want.size()), what + ": transformers' tokens teacher forced, at " +
                                                       std::to_string(short_agree) + " of " +
                                                       std::to_string(want.size()));
      }
    }
    const int agree = forced_agreement(*f32_long, p, want);
    check(agree + 1 >= int(want.size()), "tiny gemma4_moe_f32: transformers' tokens teacher forced in passes of up "
                                         "to 64 rows, at " + std::to_string(agree) + " of " +
                                         std::to_string(want.size()));
  }
  for (const auto& item : gm.at("cases")) {
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    const auto want = item.at("tokens").get<std::vector<int32_t>>();
    const int agree = forced_agreement(*q8_exact, p, want);
    check(agree + 2 >= int(want.size()), "tiny gemma4_moe: transformers' tokens teacher forced, at " +
                                         std::to_string(agree) + " of " + std::to_string(want.size()));
  }
  if (backend != "cpu_ref") {
    const auto p = gm.at("cases")[0].at("prompt").get<std::vector<int32_t>>();
    for (const std::string& file : {moe, moe32}) {
      auto plain = engine(file, backend);
      auto wide = engine(file, backend, {.speculative = true, .drafter = "none", .options = "wide=1", .lookup = true});
      const std::vector<int32_t> ref = tokens_of(*plain, p, 200);
      Session s(wide.get());
      std::string error;
      if (!s.init(&error)) throw std::runtime_error(error);
      generate_tokens(s, p, 1);  // the prompt and ref[0], the next round's anchor
      const WideWalk walk = wide_lookup_walk(*wide, s, p, ref);
      check(walk.launched && walk.same && walk.rounds >= 4 && walk.longest == FLYX_MAX_WIDE_ROWS - 1 && walk.cut > 0,
            "tiny gemma4 MoE (" + std::filesystem::path(file).filename().string() +
                "): wide lookup rounds of 31 to 63 drafts give plain decoding's tokens (" +
                std::to_string(walk.rounds) + " rounds; " + std::to_string(walk.longest) + " accepted at most, " +
                std::to_string(walk.cut) + " cut at a wrong draft)");
    }
  }
  auto m_plain = engine(moe, backend);
  auto m_lookup = engine(moe, backend, {.speculative = true, .drafter = "none", .lookup = true});
  std::unique_ptr<Engine> m_unfused, m_ref;
  if (backend != "cpu_ref") {
    m_unfused = engine(moe, backend, {.options = "fusion=0"});
    m_ref = engine(moe, "cpu_ref");
  }
  for (const auto& item : gm.at("cases")) {
    auto p = item.at("prompt").get<std::vector<int32_t>>();
    const size_t n = p.size();
    for (size_t i = 0; i < 2 * n; ++i) p.push_back(p[i % n]);
    const auto want = tokens_of(*m_plain, p, 24);
    check(tokens_of(*m_lookup, p, 24) == want, "tiny gemma4 MoE: prompt lookup's rounds give plain decoding's");
    two_sessions(*m_plain, *m_plain, p, "tiny gemma4 MoE");
    two_sessions(*m_plain, *m_plain, p, "tiny gemma4 MoE (sampled)", true);
    if (m_unfused) {
      check(tokens_of(*m_unfused, p, 24) == want, "tiny gemma4 MoE: fusion=0 gives the fused kernels' tokens");
      two_sessions(*m_unfused, *m_plain, p, "tiny gemma4 MoE (fusion=0)");
      const int agree = forced_agreement(*m_plain, p, tokens_of(*m_ref, p, 24));
      check(agree >= 18, "tiny gemma4 MoE: teacher forced, the float64 backend's tokens at " +
                             std::to_string(agree) + " of 24 places (8-bit inputs)");
    }
  }
}

// Gemma 4's experts in GGML's NVFP4 (tiny_gemma4_moe_nvfp4.gguf) as llama.cpp writes NVIDIA's 26B-A4B: gate and up
// apart, each over scales of its own (CUDA stacks them under gate's and takes up's ratio to it into the expert's
// weight).  Transformers' tokens on the values they hold: on the float64 backend, and teacher forced where the experts
// take bf16 inputs.
void gemma4_moe_nvfp4(const std::string& dir, const std::string& backend) {
  std::ifstream fn(dir + "/golden_gemma4_moe_nvfp4.json");
  const json gn = json::parse(fn);
  auto nv = engine(dir + "/tiny_gemma4_moe_nvfp4.gguf", backend, {.activations = "exact"});
  for (const auto& item : gn.at("cases")) {
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    const auto want = item.at("tokens").get<std::vector<int32_t>>();
    if (backend == "cpu_ref") {
      check(same_tokens(tokens_of(*nv, p, int(want.size())), want), "tiny gemma4_moe_nvfp4: transformers' tokens");
    } else {
      const int agree = forced_agreement(*nv, p, want);
      check(agree + 1 >= int(want.size()), "tiny gemma4_moe_nvfp4: transformers' tokens teacher forced, at " +
                                           std::to_string(agree) + " of " + std::to_string(want.size()));
    }
    two_sessions(*nv, *nv, p, "tiny gemma4_moe_nvfp4");
  }
}

// Gemma 4's assistant beside the tiny model (models/gemma4/assistant.h): the first round drafts what transformers'
// assistant drafts on the same K/V (its drafts of a clear margin), and its rounds give plain decoding's tokens, greedy
// and seeded, also in two sessions whose rounds are launched together and through golden()'s sequence in one session;
// under draft_weights=auto it keeps its linears as stored (it is narrow).  An assistant is refused beside a model whose
// K/V heads its layers do not read, or of another architecture, a second one beside a model, and one whose query
// heads are no multiple of those K/V heads.
void gemma4_assistant(const std::string& dir, const std::string& backend) {
  const std::string path = dir + "/tiny_gemma4.gguf", assistant = dir + "/tiny_gemma4_assistant";
  std::ifstream f(dir + "/golden_gemma4.json");
  const json golden = json::parse(f);
  auto plain = engine(path, backend);
  auto mtp = engine(path, backend, {.speculative = true, .drafter = "mtp", .drafter_files = {assistant}});
  auto mtp_exact = engine(path, backend, {.speculative = true, .drafter = "mtp", .drafter_files = {assistant},
                                          .options = "draft_weights=exact", .activations = "exact"});
  // the same assistant as llama.cpp's GGUF of it (unsloth's MTP/mtp-*.gguf)
  auto mtp_gguf = engine(path, backend, {.speculative = true, .drafter = "mtp",
                                         .drafter_files = {assistant + ".gguf"}, .options = "draft_weights=exact",
                                         .activations = "exact"});
  // under auto a narrow assistant's (32 wide) linears as stored, as the CUDA backend holds them
  if (backend == "cuda")
    check(mtp->draft_weights() == "exact",
          "tiny gemma4: its assistant, 32 wide, holds its linears as stored under auto (" + mtp->draft_weights() + ")");
  size_t compared = 0;
  for (const auto& item : golden.at("cases")) {
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    const auto drafts = item.at("drafts").get<std::vector<int32_t>>();
    const auto want = tokens_of(*plain, p, 24);
    std::vector<int32_t> got;
    check(tokens_of(*mtp, p, 24) == want, "tiny gemma4: its assistant's rounds give plain decoding's tokens");
    check(tokens_of(*mtp, p, 24, true) == tokens_of(*plain, p, 24, true),
          "tiny gemma4: its assistant's rounds preserve seeded sampling");
    two_sessions(*mtp, *plain, p, "tiny gemma4, its assistant's rounds");
    one_session(*mtp, *plain, p, "tiny gemma4, its assistant's rounds");
    const auto trace = traced(*mtp_exact, p, 24, &got);  // its inputs as transformers' float64 model reads them
    const flyx_round_result* first = trace.size() > 1 ? &trace[1] : nullptr;
    const size_t n = first ? std::min(size_t(first->n_drafts), drafts.size()) : 0;
    check(first && first->n_drafts > 0 && std::equal(drafts.begin(), drafts.begin() + std::ptrdiff_t(n), first->drafts),
          "tiny gemma4: its assistant's first drafts are transformers'");
    compared += n;
    std::vector<int32_t> got_gguf;
    const auto trace_gguf = traced(*mtp_gguf, p, 24, &got_gguf);
    check(got_gguf == got && trace_gguf.size() > 1 && trace_gguf[1].n_drafts == first->n_drafts &&
              std::equal(first->drafts, first->drafts + first->n_drafts, trace_gguf[1].drafts),
          "tiny gemma4: its assistant's GGUF drafts as its directory does");
  }
  check(compared >= 10, "tiny gemma4: " + std::to_string(compared) + " of its assistant's drafts compared");
  // Refused: an assistant beside a model whose K/V heads its layers do not read (the dense model's global layers and
  // E2B's and E4B's differ, both ways), beside another architecture's model, and a second one.
  const auto refused = [&](const char* model, const std::vector<std::string>& files) {
    return refusal(dir + "/" + model, backend, {.speculative = true, .drafter = "mtp", .drafter_files = files});
  };
  std::string why = refused("tiny_gemma4_e.gguf", {assistant});
  check(why.find("K/V heads are not its target's") != std::string::npos,
        "tiny gemma4's assistant beside E2B's and E4B's layers: refused (" + why + ")");
  why = refused("tiny_gemma4.gguf", {dir + "/tiny_gemma4_e_assistant"});
  check(why.find("K/V heads are not its target's") != std::string::npos,
        "tiny gemma4_e's assistant beside the dense model: refused (" + why + ")");
  why = refused("tiny_qwen3_gguf.gguf", {assistant});
  check(why.find("which a qwen3 model does not run") != std::string::npos,
        "Gemma 4's assistant beside a Qwen3: refused (" + why + ")");
  why = refused("tiny_gemma4.gguf", {assistant, assistant + ".gguf"});
  check(why.find("has its MTP drafter already") != std::string::npos,
        "the assistant twice (its directory and its GGUF): refused (" + why + ")");
  // Its query heads no multiple of the K/V heads its layers read (the directory with its config.json's count edited:
  // 3 over the sliding layers' 2): refused at load, where a draft step would have no K/V head for the third.
  const auto edited = std::filesystem::temp_directory_path() /
                      ("flyx-gguf-assistant-heads-" + backend + "-" + std::to_string(flyx::os::process_id()));
  std::filesystem::create_directories(edited);
  std::ifstream own(assistant + "/config.json");
  json config = json::parse(own);
  config["text_config"]["num_attention_heads"] = 3;
  std::ofstream(edited / "config.json") << config.dump();
  std::error_code ignored;
  std::filesystem::copy_file(assistant + "/model.safetensors", edited / "model.safetensors",
                             std::filesystem::copy_options::overwrite_existing, ignored);
  why = refused("tiny_gemma4.gguf", {edited.string()});
  check(why.find("query heads (3) are not a multiple") != std::string::npos,
        "tiny gemma4's assistant with 3 query heads over 2 K/V heads: refused (" + why + ")");
  std::filesystem::remove_all(edited, ignored);
}

// The tiny Gemma 4's weights from transformers' layout through python/convert (tiny_gemma4.flyx: float32, the blocks'
// values) give transformers' tokens; its MLPs in NVFP4 as NVIDIA's checkpoints (tiny_gemma4_nvfp4.flyx) decode as
// their own plain decoding under prompt lookup, the assistant and, on CUDA, wide lookup rounds of 31 to 63 drafts
// (wide=1), and the float64 backend's tokens teacher forced.
void gemma4_flyx(const std::string& dir, const std::string& backend) {
  std::ifstream f(dir + "/golden_gemma4.json");
  const json golden = json::parse(f);
  auto flyx_exact = engine(dir + "/tiny_gemma4.flyx", backend, {.activations = "exact"});
  for (const auto& item : golden.at("cases")) {
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    const auto want = item.at("tokens").get<std::vector<int32_t>>();
    check(same_tokens(tokens_of(*flyx_exact, p, int(want.size())), want),
          "tiny gemma4 .flyx (python/convert): transformers' tokens");
  }
  // bf16 inputs: its K of 64 is under the W4A4 kernels' tile of 128 (tiny_w4a4.flyx tests NVFP4 inputs)
  const std::string fp4 = dir + "/tiny_gemma4_nvfp4.flyx", assistant = dir + "/tiny_gemma4_assistant";
  auto fp4_plain = engine(fp4, backend, {.activations = "exact"});
  auto fp4_lookup = engine(fp4, backend, {.speculative = true, .drafter = "none", .activations = "exact",
                                          .lookup = true});
  auto fp4_mtp =
      engine(fp4, backend, {.speculative = true, .drafter = "mtp", .drafter_files = {assistant}, .activations = "exact"});
  std::unique_ptr<Engine> fp4_ref = backend != "cpu_ref" ? engine(fp4, "cpu_ref") : nullptr;
  for (const auto& item : golden.at("cases")) {
    auto p = item.at("prompt").get<std::vector<int32_t>>();
    const size_t n = p.size();
    for (size_t i = 0; i < 2 * n; ++i) p.push_back(p[i % n]);
    const auto want = tokens_of(*fp4_plain, p, 24);
    check(tokens_of(*fp4_lookup, p, 24) == want, "tiny gemma4 NVFP4: prompt lookup's rounds give plain decoding's");
    check(tokens_of(*fp4_mtp, p, 24) == want, "tiny gemma4 NVFP4: its assistant's rounds give plain decoding's");
    if (fp4_ref) {
      const int agree = forced_agreement(*fp4_plain, p, tokens_of(*fp4_ref, p, 24));
      check(agree >= 20, "tiny gemma4 NVFP4: teacher forced, the float64 backend's tokens at " +
                             std::to_string(agree) + " of 24 places");
    }
  }
  if (backend != "cpu_ref") {
    // Wide lookup rounds (wide_lookup_walk): the MLPs' down projections read 96 inputs, a K the 1..16-row NVFP4
    // configurations do not take.
    const auto p = golden.at("cases")[0].at("prompt").get<std::vector<int32_t>>();
    auto fp4_wide = engine(fp4, backend, {.speculative = true, .drafter = "none", .options = "wide=1",
                                          .activations = "exact", .lookup = true});
    const std::vector<int32_t> ref = tokens_of(*fp4_plain, p, 200);
    Session s(fp4_wide.get());
    std::string error;
    if (!s.init(&error)) throw std::runtime_error(error);
    generate_tokens(s, p, 1);  // the prompt and ref[0], the next round's anchor
    const WideWalk walk = wide_lookup_walk(*fp4_wide, s, p, ref);
    check(walk.launched && walk.same && walk.rounds >= 4 && walk.longest == FLYX_MAX_WIDE_ROWS - 1 && walk.cut > 0,
          "tiny gemma4 NVFP4: wide lookup rounds of 31 to 63 drafts give plain decoding's tokens (" +
              std::to_string(walk.rounds) + " rounds; " + std::to_string(walk.longest) + " accepted at most, " +
              std::to_string(walk.cut) + " cut at a wrong draft)");
  }
}

// Gemma 4's E2B and E4B layers (tiny_gemma4_e.gguf): an input of its own for every layer through a stage after each
// MLP, global layers of heads of 512 as every real Gemma 4's, the last layers reading the K/V of the last of their
// kind before them.  Transformers' tokens, prefill in passes of up to 16 and 64 rows; prompt lookup's rounds, the
// unfused kernels and two sessions whose rounds are launched together give plain decoding's, golden()'s sequence in
// one session a fresh session's; its assistant, its head clustered as E4B's, drafts as transformers' does after each
// prompt (from its directory: its GGUF, as llama.cpp's converter writes one, has no clusters and scores every token)
// and its rounds give plain decoding's tokens, also two sessions' at once and through golden()'s sequence.
void gemma4_e(const std::string& dir, const std::string& backend) {
  const std::string path = dir + "/tiny_gemma4_e.gguf", assistant = dir + "/tiny_gemma4_e_assistant";
  std::ifstream f(dir + "/golden_gemma4_e.json");
  const json golden = json::parse(f);
  auto exact = engine(path, backend, {.activations = "exact"});
  auto exact_long = engine(path, backend, {.prefill_chunk = 64, .activations = "exact"});
  auto flyx_exact = engine(dir + "/tiny_gemma4_e.flyx", backend, {.activations = "exact"});
  auto plain = engine(path, backend);
  auto lookup = engine(path, backend, {.speculative = true, .drafter = "none", .lookup = true});
  auto mtp = engine(path, backend, {.speculative = true, .drafter = "mtp", .drafter_files = {assistant}});
  auto mtp_exact = engine(path, backend, {.speculative = true, .drafter = "mtp", .drafter_files = {assistant},
                                          .options = "draft_weights=exact", .activations = "exact"});
  auto mtp_gguf = engine(path, backend, {.speculative = true, .drafter = "mtp",
                                         .drafter_files = {assistant + ".gguf"}});
  std::unique_ptr<Engine> unfused = backend != "cpu_ref" ? engine(path, backend, {.options = "fusion=0"}) : nullptr;
  size_t compared = 0;
  for (const auto& item : golden.at("cases")) {
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    const auto want = item.at("tokens").get<std::vector<int32_t>>();
    check(same_tokens(tokens_of(*exact, p, int(want.size())), want), "tiny gemma4_e: transformers' tokens");
    check(same_tokens(tokens_of(*exact_long, p, int(want.size())), want),
          "tiny gemma4_e: transformers' tokens, prefill in passes of up to 64 rows");
    check(same_tokens(tokens_of(*flyx_exact, p, int(want.size())), want),
          "tiny gemma4_e .flyx (python/convert): transformers' tokens");
    auto q = p;
    const size_t n = q.size();
    for (size_t i = 0; i < 2 * n; ++i) q.push_back(q[i % n]);  // the prompt three times over: lookup drafts
    const auto plain_q = tokens_of(*plain, q, 24);
    check(tokens_of(*lookup, q, 24) == plain_q, "tiny gemma4_e: prompt lookup's rounds give plain decoding's tokens");
    if (unfused) {
      check(tokens_of(*unfused, q, 24) == plain_q, "tiny gemma4_e: fusion=0 gives the fused kernels' tokens");
      two_sessions(*unfused, *plain, q, "tiny gemma4_e (fusion=0)");
    }
    two_sessions(*plain, *plain, q, "tiny gemma4_e");
    two_sessions(*plain, *plain, q, "tiny gemma4_e (sampled)", true);
    one_session(*plain, *plain, q, "tiny gemma4_e");
    const auto plain_p = tokens_of(*plain, p, 24);
    check(tokens_of(*mtp, p, 24) == plain_p, "tiny gemma4_e: its assistant's rounds give plain decoding's tokens");
    check(tokens_of(*mtp, p, 24, true) == tokens_of(*plain, p, 24, true),
          "tiny gemma4_e: its assistant's rounds preserve seeded sampling");
    two_sessions(*mtp, *plain, p, "tiny gemma4_e, its assistant's rounds");
    one_session(*mtp, *plain, p, "tiny gemma4_e, its assistant's rounds");
    check(tokens_of(*mtp_gguf, p, 24) == plain_p,
          "tiny gemma4_e: its assistant's GGUF (every token scored) rounds give plain decoding's tokens");
    const auto drafts = item.at("drafts").get<std::vector<int32_t>>();
    if (drafts.empty()) continue;
    std::vector<int32_t> got;
    const auto trace = traced(*mtp_exact, p, 24, &got);
    const flyx_round_result* first = trace.size() > 1 ? &trace[1] : nullptr;
    const size_t k = first ? std::min(size_t(first->n_drafts), drafts.size()) : 0;
    check(first && first->n_drafts > 0 && std::equal(drafts.begin(), drafts.begin() + std::ptrdiff_t(k), first->drafts),
          "tiny gemma4_e: its clustered assistant's first drafts are transformers'");
    compared += k;
  }
  check(compared >= 4, "tiny gemma4_e: " + std::to_string(compared) + " of its assistant's drafts compared");
}

// CUDA at head dim 512, as every real Gemma 4's global layers (one K/V head, v k's projection): the dense model in
// float32 (tiny_gemma4_hd512_f32.gguf) and the model with experts beside its MLPs (26B-A4B's layers,
// tiny_gemma4_moe_hd512.gguf).  A round's rows of rows_attention_from keys or more take the tensor-core kernel and the
// others the per-head one, both launched and joined by the combine; by default the cut is at 16384 / nh keys, past
// these contexts.  At 16 keys, the rounds after a prompt's first four tokens (and after those three times over, for
// lookup's drafts) have rows on both sides of it, the rounds after the prompts three times over rows past it, after
// prefill passes of up to 64 rows (k_flash_prefill512 past 16).  Lookup's rounds give plain decoding's tokens and the
// unfused kernels the fused ones', with the file's inputs and with exact ones (the attention then writes o's input
// itself, at head dim 512 in the passes of more than 16 rows on k_flash_prefill512 too).  attention=split leaves a
// pass of more than 16 rows to the rounds' kernels, 16 rows at a time into float32 rows: transformers' tokens.
void gemma4_head_dim_512(const std::string& dir, const std::string& backend) {
  if (backend != "cuda") return;
  const std::string cut = "rows_attention_from=16";
  for (const std::string stem : {"gemma4_hd512_f32", "gemma4_moe_hd512"}) {
    const std::string path = dir + "/tiny_" + stem + ".gguf";
    std::ifstream f(dir + "/golden_" + stem + ".json");
    const json golden = json::parse(f);
    for (const std::string act : {"", "exact"}) {
      auto plain = engine(path, backend, {.prefill_chunk = 64, .options = cut, .activations = act});
      auto unfused = engine(path, backend, {.prefill_chunk = 64, .options = cut + ",fusion=0", .activations = act});
      auto lookup = engine(path, backend, {.speculative = true, .prefill_chunk = 64, .drafter = "none",
                                           .options = cut, .activations = act, .lookup = true});
      const std::string what = "tiny " + stem + ", " + cut + (act.empty() ? "" : ", exact inputs");
      for (const auto& item : golden.at("cases")) {
        const auto p = item.at("prompt").get<std::vector<int32_t>>();
        const std::vector<int32_t> start(p.begin(), p.begin() + std::ptrdiff_t(std::min<size_t>(4, p.size())));
        for (const auto& s : {start, p}) {
          auto q = s;
          for (size_t i = 0; i < 2 * s.size(); ++i) q.push_back(s[i % s.size()]);  // three times over: lookup drafts
          const auto want = tokens_of(*plain, q, 24);
          check(tokens_of(*lookup, q, 24) == want, what + ": prompt lookup's rounds give plain decoding's tokens");
          check(tokens_of(*unfused, q, 24) == want, what + ": fusion=0 gives the fused kernels' tokens");
          two_sessions(*plain, *plain, q, what);
          two_sessions(*unfused, *plain, q, what + " (fusion=0)");
        }
      }
    }
    if (stem != "gemma4_hd512_f32") continue;  // the experts' Q8_0 rounds apart from transformers' float32
    auto split_long = engine(path, backend, {.prefill_chunk = 64, .options = "attention=split", .activations = "exact"});
    for (const auto& item : golden.at("cases")) {
      const auto p = item.at("prompt").get<std::vector<int32_t>>();
      const auto want = item.at("tokens").get<std::vector<int32_t>>();
      check(same_tokens(tokens_of(*split_long, p, int(want.size())), want),
            "tiny " + stem + ", attention=split: transformers' tokens, prefill in passes of up to 64 rows");
    }
  }
}

// Gemma 4's assistant on CUDA beside a target of global heads of 512 (every real Gemma 4's: their own kernels), the
// dense Q8_0 model (tiny_gemma4_hd512.gguf): its rounds give plain decoding's tokens, greedy and seeded, in two
// sessions at once and over a session's continuation, its linears as stored (auto) and in NVFP4; with exact inputs
// and its linears as stored, its first drafts transformers'.
void gemma4_head_dim_512_assistant(const std::string& dir, const std::string& backend) {
  if (backend != "cuda") return;
  const std::string path = dir + "/tiny_gemma4_hd512.gguf", assistant = dir + "/tiny_gemma4_hd512_assistant";
  std::ifstream f(dir + "/golden_gemma4_hd512.json");
  const json golden = json::parse(f);
  auto plain = engine(path, backend);
  for (const std::string weights : {"", "draft_weights=nvfp4"}) {
    auto mtp = engine(path, backend, {.speculative = true, .drafter = "mtp", .drafter_files = {assistant},
                                      .options = weights});
    const std::string what = "tiny gemma4_hd512, its assistant" + (weights.empty() ? "" : " (" + weights + ")");
    for (const auto& item : golden.at("cases")) {
      const auto p = item.at("prompt").get<std::vector<int32_t>>();
      check(tokens_of(*mtp, p, 24) == tokens_of(*plain, p, 24), what + ": its rounds give plain decoding's tokens");
      check(tokens_of(*mtp, p, 24, true) == tokens_of(*plain, p, 24, true), what + ": its rounds keep seeded sampling");
      two_sessions(*mtp, *plain, p, what + "'s rounds");
      one_session(*mtp, *plain, p, what + "'s rounds");
    }
  }
  auto exact = engine(path, backend, {.speculative = true, .drafter = "mtp", .drafter_files = {assistant},
                                      .options = "draft_weights=exact", .activations = "exact"});
  size_t compared = 0;
  for (const auto& item : golden.at("cases")) {
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    const auto drafts = item.at("drafts").get<std::vector<int32_t>>();
    std::vector<int32_t> got;
    const auto trace = traced(*exact, p, 24, &got);
    const flyx_round_result* first = trace.size() > 1 ? &trace[1] : nullptr;
    const size_t n = first ? std::min(size_t(first->n_drafts), drafts.size()) : 0;
    check(first && first->n_drafts > 0 && std::equal(drafts.begin(), drafts.begin() + std::ptrdiff_t(n), first->drafts),
          "tiny gemma4_hd512: its assistant's first drafts are transformers'");
    compared += n;
  }
  check(compared >= 10, "tiny gemma4_hd512: " + std::to_string(compared) + " of its assistant's drafts compared");
}

// Gemma 4's layers placed by a prompt pass's plan (--resource-plan-file) through its tree: the experts beside the
// dense MLP (26B-A4B's layers, tiny_gemma4_moe.gguf) in groups of two, a quarter of each layer's read in place from
// host memory, the dense weights (the attention whose v is k's projection, the MLP beside the experts and the norms
// around both) streamed, and both; the dense model's (tiny_gemma4.gguf) dense weights streamed; E2B's and E4B's layers
// (tiny_gemma4_e.gguf) with their dense weights streamed, their K/V read in place from host memory (a layer that
// reads another's K/V uses that layer's planes there), and both.  Every placement gives full residency's tokens, also
// under prompt lookup's rounds.
void gemma4_placed(const std::string& dir) {
  const auto prompts = make_repeated_prompts(32, 200);
  auto tokens = [&](Engine& e) { return tokens_for_prompts(e, prompts); };
  const json host_experts = {{"kind", "expert_group"}, {"parts", {1}}, {"keep", "host_read"}};
  const json streamed = {{"kind", "dense_weights"}, {"keep", "streamed"}};
  const json host_kv = {{"kind", "kv_exact"}, {"keep", "host_read"}};
  struct Case {
    const char* stem;
    json rules;
    const char* what;
  };
  const Case cases[] = {
      {"gemma4_moe", json::array({host_experts}), "2 of 8 experts a layer read from host memory"},
      {"gemma4_moe", json::array({streamed}), "its dense weights streamed"},
      {"gemma4_moe", json::array({streamed, host_experts}), "its dense weights streamed, 2 of 8 experts on the host"},
      {"gemma4", json::array({streamed}), "its dense weights streamed"},
      {"gemma4_e", json::array({streamed}), "its dense weights streamed"},
      {"gemma4_e", json::array({host_kv}), "its K/V read from host memory"},
      {"gemma4_e", json::array({streamed, host_kv}), "its dense weights streamed, its K/V read from host memory"},
  };
  // The load's prompt-pass layout (the allocator's layers, prepared at load from the plan): the plan applied, not only
  // its tokens kept.
  struct Placed {
    int streamed_layers = 0, host_expert_layers = 0;
  };
  auto placed_of = [](Engine& e) {
    Placed out;
    for (const auto& l : e.plan_allocator().active_layers()) {
      out.streamed_layers += !l.dense_on_device;
      out.host_expert_layers += l.total_experts > 0 && l.resident_experts < l.total_experts;
    }
    return out;
  };
  for (const Case& c : cases) {
    const std::string path = dir + "/tiny_" + c.stem + ".gguf", what = std::string("tiny ") + c.stem + ", " + c.what;
    auto resident = engine(path, "cuda", {.prefill_chunk = 64});
    const auto want = tokens(*resident);
    const std::string rules = c.rules.dump();
    const bool host_rule = rules.find("expert_group") != std::string::npos,
               streamed_rule = rules.find("dense_weights") != std::string::npos;
    for (const bool lookup : {false, true}) {
      flyx::test::PlacementPlan plan(64, c.rules, /*group=*/2);
      Load how{.prefill_chunk = 64, .resource_plan_file = plan.path()};
      if (lookup) how.speculative = true, how.drafter = "none", how.lookup = true;
      auto placed = engine(path, "cuda", how);
      const Placed got = placed_of(*placed);
      const int layers = int(placed->plan_allocator().active_layers().size());
      // The rules name every layer; the load's walk may keep a few whole (6 of 8 placed on the tiny models).
      check(layers > 0 && (got.streamed_layers > 0) == streamed_rule && (got.host_expert_layers > 0) == host_rule,
            what + ": the plan applied (of " + std::to_string(layers) + " layers " +
                std::to_string(got.streamed_layers) + " streamed, " + std::to_string(got.host_expert_layers) +
                " with experts on the host)");
      check(tokens(*placed) == want, what + (lookup ? ", prompt lookup's rounds" : "") + ": full residency's tokens");
      if (host_rule && !streamed_rule)
        two_sessions(*placed, *resident, prompts[0],
                     what + (lookup ? ", prompt lookup's rounds" : "") + " (batched mapped MoE)");
    }
  }
}

// The MTP layer in a file of its own (EngineOptions::drafter_files; unsloth ships the 27B's so): the quantized tiny
// Qwen3.5 from the two files gives what the one file gives, every round's drafts included; the model without the
// file has no MTP layer, and a file whose model has one takes no second.
void split_mtp(const std::string& dir, const std::string& backend) {
  const std::string whole = dir + "/tiny_q8.gguf", target = dir + "/tiny_q8_target.gguf", mtp = dir + "/tiny_q8_mtp.gguf";
  auto one = engine(whole, backend, {.speculative = true});
  auto two = engine(target, backend, {.speculative = true, .drafter_files = {mtp}});
  auto rounds_of = [](Engine& e, const std::vector<int32_t>& prompt, std::vector<int32_t>* tokens) {
    std::vector<std::vector<int32_t>> drafts;
    for (const auto& r : traced(e, prompt, 40, tokens)) drafts.emplace_back(r.drafts, r.drafts + r.n_drafts);
    return drafts;
  };
  std::ifstream f(dir + "/golden.json");
  const json golden = json::parse(f);
  for (const auto& item : golden.at("cases")) {
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    std::vector<int32_t> ta, tb;
    const auto da = rounds_of(*one, p, &ta), db = rounds_of(*two, p, &tb);
    size_t drafted = 0;
    for (const auto& d : da) drafted += d.size();
    check(ta == tb && da == db && drafted > 0, "the MTP layer from a file of its own: the tokens and every round's drafts "
                                               "of the one file (" + std::to_string(drafted) + " drafts)");
  }
  std::string why = refusal(target, backend, {.speculative = true});
  check(why.find("no MTP layer") != std::string::npos, "the model without its MTP file has no MTP layer (" + why + ")");
  why = refusal(whole, backend, {.speculative = true, .drafter_files = {mtp}});
  check(why.find("has its MTP layer") != std::string::npos, "a model with its MTP layer takes no drafter file (" + why + ")");
}

// A GGUF model and its drafter packed in one .flyx file (flyx pack, core/modelfile/flyx_pack.cpp): the drafter bundled
// drafts with nothing beside the file, and the one file gives the two files' tokens and every round's drafts: the MTP
// layer of a file of its own beside the quantized tiny Qwen3.5, and a Q8_0 DFlash2 GGUF drafter beside the tiny one.
void one_file(const std::string& dir, const std::string& backend) {
  struct Pair {
    std::string model, drafter, kind;
  };
  const Pair pairs[] = {{"tiny_q8_target.gguf", "tiny_q8_mtp.gguf", "mtp"},
                        {"tiny_gguf.gguf", "tiny_draft_q8.gguf", "dflash2"}};
  // The packed files in a directory of this run's own (the backends' runs of this test may run at once), removed
  // once every engine reading them is gone: declared first, destroyed last.
  struct Scratch {
    std::filesystem::path path;
    ~Scratch() {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  } scratch{std::filesystem::temp_directory_path() /
            ("flyx-gguf-one-file-" + backend + "-" + std::to_string(flyx::os::process_id()))};
  std::filesystem::create_directories(scratch.path);
  const std::string out = scratch.path.string();
  std::ifstream f(dir + "/golden.json");
  const json golden = json::parse(f);
  for (const Pair& pair : pairs) {
    ModelFile two_files;
    std::string err;
    const std::string packed = out + "/one_file_" + pair.kind + ".flyx";
    check(two_files.open(dir + "/" + pair.model, &err) &&
              two_files.add(dir + "/" + pair.drafter, &err, {}, ModelFile::CompanionRole::Drafter) &&
              modelfile::write_packed(two_files, {}, packed, &err),
          pair.model + " and " + pair.drafter + " packed in one file: " + err);
    auto one = engine(packed, backend, {.speculative = true, .drafter = pair.kind});
    auto two = engine(dir + "/" + pair.model, backend,
                      {.speculative = true, .drafter = pair.kind, .drafter_files = {dir + "/" + pair.drafter}});
    for (const auto& item : golden.at("cases")) {
      const auto p = item.at("prompt").get<std::vector<int32_t>>();
      std::vector<int32_t> ta, tb;
      const auto ra = traced(*one, p, 40, &ta), rb = traced(*two, p, 40, &tb);
      size_t drafted = 0;
      bool same = ra.size() == rb.size();
      for (size_t i = 0; same && i < ra.size(); ++i) {
        drafted += size_t(ra[i].n_drafts);
        same = std::equal(ra[i].drafts, ra[i].drafts + ra[i].n_drafts, rb[i].drafts, rb[i].drafts + rb[i].n_drafts);
      }
      check(same_tokens(ta, tb) && same && drafted > 0,
            pair.kind + " packed in the model's file: the two files' tokens and every round's drafts (" +
                std::to_string(drafted) + " drafts)");
    }
  }
  // The drafter the file recommends (its header's "recommended") is the one it drafts with when none is named (the
  // tiny model's own MTP layer and the bundled DFlash2 drafter both there), and a drafter named is the one named.
  ModelFile two_files;
  std::string err;
  const std::string recommending = out + "/one_file_recommended.flyx";
  check(two_files.open(dir + "/tiny_gguf.gguf", &err) &&
            two_files.add(dir + "/tiny_draft_q8.gguf", &err, {}, ModelFile::CompanionRole::Drafter) &&
            modelfile::write_packed(two_files, {{"recommended", {{"drafter", "dflash2"}}}}, recommending, &err),
        "a packed file recommending DFlash2: " + err);
  auto drafts_of = [&](Engine& e, const std::vector<int32_t>& p) {
    std::vector<int32_t> tokens;
    std::vector<int32_t> all;
    for (const auto& r : traced(e, p, 40, &tokens)) all.insert(all.end(), r.drafts, r.drafts + r.n_drafts);
    all.insert(all.end(), tokens.begin(), tokens.end());
    return all;
  };
  const std::string gguf = dir + "/tiny_gguf.gguf", drafter = dir + "/tiny_draft_q8.gguf";
  auto recommended = engine(recommending, backend, {.speculative = true, .drafter = ""});
  auto dflash2 = engine(gguf, backend, {.speculative = true, .drafter = "dflash2", .drafter_files = {drafter}});
  auto named = engine(recommending, backend, {.speculative = true, .drafter = "mtp"});
  auto mtp = engine(gguf, backend, {.speculative = true, .drafter = "mtp"});
  const auto p = golden.at("cases")[0].at("prompt").get<std::vector<int32_t>>();
  check(drafts_of(*recommended, p) == drafts_of(*dflash2, p),
        "no drafter named: the file's recommended DFlash2, its drafts and tokens");
  check(drafts_of(*named, p) == drafts_of(*mtp, p), "a drafter named (mtp): the one named, not the file's");
}

// Prefill tokens [from, to) of t at the sequence's position, in passes of up to `rows` rows that choose no token.
bool prefill_span(Engine& e, Session& s, const std::vector<int32_t>& t, size_t from, size_t to, size_t rows = 64) {
  {
    std::lock_guard<std::recursive_mutex> hold(e.resource_plan_mu());
    std::string err;
    if (!test::publish_session_decode_home(s, &err)) return false;
  }
  for (size_t off = from; off < to; off += rows) {
    const int32_t n = int32_t(std::min<size_t>(rows, to - off));
    if (e.api()->prefill(e.prefill_plan(), s.seq(), t.data() + off, n, nullptr) != 0) return false;
  }
  return true;
}

// From the sequence's position: `first` prefilled, choosing the token after it, then greedy rounds of the widest plan,
// one at a time, until n tokens are out: every token, every round's drafts, and the last result.
bool decode_from(Engine& e, Session& s, int32_t first, size_t n, std::vector<int32_t>* tokens,
                 std::vector<int32_t>* drafts, flyx_round_result* last = nullptr) {
  const auto* api = e.api();
  flyx_gen_params g{};
  g.top_p = 1.f;
  flyx_round_result rr{};
  {
    std::lock_guard<std::recursive_mutex> hold(e.resource_plan_mu());
    std::string err;
    if (!test::publish_session_decode_home(s, &err)) return false;
  }
  if (api->prefill(e.prefill_plan(), s.seq(), &first, 1, &g) != 0 || api->read(s.seq(), &rr) != 0 || rr.n_tokens != 1)
    return false;
  tokens->push_back(rr.tokens[0]);
  while (tokens->size() < n) {
    {
      std::lock_guard<std::recursive_mutex> hold(e.resource_plan_mu());
      std::string err;
      if (!test::publish_session_decode_home(s, &err)) return false;
      if (api->launch(e.round_plan(e.widths().size() - 1), s.seq(), &g) != 0) return false;
    }
    if (api->read(s.seq(), &rr) != 0 || rr.n_tokens <= 0) return false;
    drafts->insert(drafts->end(), rr.drafts, rr.drafts + rr.n_drafts);
    tokens->insert(tokens->end(), rr.tokens, rr.tokens + rr.n_tokens);
  }
  if (last) *last = rr;
  return true;
}

// gpt-oss's experts and attention layers placed by a prompt pass's plan (--resource-plan-file; tiny_gpt_oss_wide.gguf:
// tiny_gpt_oss.py's layout with experts wide enough to page): gate and up stacked at load as one gate|up the gate
// names, the experts' biases in the MoE block's memory in expert order, read by the expert's own id wherever its group
// is.  Every placement gives full residency's tokens: half the experts read in place from
// host memory in the prompts' passes (then prompt lookup's rounds, decode returning to the solved layout), and the
// attention layers streamed beside every expert on the GPU (the prompt passes in which Pass::next_fused_attn leaves a
// streamed attention its own norm; the norm the MoE layer would compute gives the same bits, so this holds the
// tokens, not which of the two ran) and beside the host experts.
void gpt_oss_placed(const std::string& dir) {
  const std::string path = dir + "/tiny_gpt_oss_wide.gguf";
  const auto prompts = make_repeated_prompts(0, 256);
  auto tokens = [&](Engine& e) { return tokens_for_prompts(e, prompts); };
  // A load whose prompt passes keep the objects `rules` name as they say (the rest resident), in passes of `how`'s rows.
  auto placed = [&](const json& rules, Load how) {
    flyx::test::PlacementPlan plan(how.prefill_chunk, rules);
    how.resource_plan_file = plan.path();
    std::string why;
    auto e = engine(path, "cuda", how, &why);
    if (!e) throw std::runtime_error("tiny gpt_oss wide, placed by " + rules.dump() + ": " + why);
    return e;
  };
  const auto want = tokens(*engine(path, "cuda", {.prefill_chunk = 64}));
  // A hand plan's expert groups are of 8 experts (Engine::default_expert_group_size): part 1 is experts 8 to 15.
  const json host_experts = {{"kind", "expert_group"}, {"parts", {1}}, {"keep", "host_read"}};
  const json streamed_layers = {{"kind", "dense_weights"}, {"keep", "streamed"}};
  {
    auto e = placed(json::array({host_experts}), {.prefill_chunk = 64});
    check(tokens(*e) == want,
          "tiny gpt_oss wide, 8 of 16 experts read from host memory in its prompt passes: full residency's tokens");
  }
  check(tokens(*placed(json::array({host_experts}),
                       {.speculative = true, .prefill_chunk = 64, .drafter = "none", .lookup = true})) == want,
        "tiny gpt_oss wide, 8 of 16 experts read from host memory in its prompt passes: prompt lookup's rounds give "
        "full residency's tokens");
  for (const bool host : {false, true}) {
    const std::string what = std::string("tiny gpt_oss wide, its attention layers streamed beside ") +
                             (host ? "8 of 16 experts on the GPU" : "every expert on the GPU");
    auto e = placed(host ? json::array({streamed_layers, host_experts}) : json::array({streamed_layers}),
                    {.prefill_chunk = 64});
    check(tokens(*e) == want, what + ": full residency's tokens");
  }
}

// gpt-oss's experts from the core's reads of the file at load (EngineOptions::load_reads = 1, as FLYX_LOAD_READS=on:
// every range from the disk): gate and up stored apart and stacked at load are one expert copy, each staging chunk of
// it one run of each part's rows in the file (WeightLoader::ExpertCopy::parts), queued ahead with the down (bind's
// moe_ahead) and taken in that order; the tiny gpt-oss's MXFP4 experts and the wide one's.  Every expert tensor's
// bytes come from the core's reads, none is read twice and every range begun is taken, with the mapping's tokens.  Where the model file does not open
// unbuffered: skipped.
void gpt_oss_load_reads(const std::string& dir) {
  std::vector<int32_t> prompt;
  for (int i = 0; i < 45; ++i) prompt.push_back(int32_t((i * 37 + 11) % 250));
  for (const std::string file : {"tiny_gpt_oss", "tiny_gpt_oss_wide"}) {
    const std::string path = dir + "/" + file + ".gguf";
    {
      flyx::os::MappedFile f;
      std::string err;
      if (!f.open(path, &err)) throw std::runtime_error(path + ": " + err);
      if (!f.open_unbuffered()) {
        std::printf("  --   load reads: %s does not open unbuffered here\n", path.c_str());
        continue;
      }
    }
    const std::string what = file;
    auto plain = engine(path, "cuda", {.prefill_chunk = 32, .load_reads = -1});
    check(!plain->load_reads().offered, what + ": load_reads=-1 reads the mapping");
    const auto want = tokens_of(*plain, prompt, 24);
    auto e = engine(path, "cuda", {.prefill_chunk = 32, .load_reads = 1});
    const LoadReads::Record& rec = e->load_reads();
    const flyx_model_desc& d = e->model().desc();
    std::vector<int> experts;
    for (int i = 0; i < d.n_blocks; ++i) {
      if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
      const flyx_moe_block& m = d.blocks[i].moe;
      if (m.gate_up >= 0 || m.separate_gate_up) throw std::runtime_error(what + ": gate and up not stacked at load");
      for (const int w : {m.gate, m.up, m.down}) experts.push_back(w);
    }
    uint64_t bytes = 0, read = 0;
    for (const int w : experts) {
      const flyx_tensor_view* v = d.weights[w].t;
      bytes += uint64_t(v->nbytes);
      read += rec.served_within(v->data, uint64_t(v->nbytes));
    }
    const LoadReads::Report& r = rec.report;
    check(rec.offered && r.reads > 0 && r.failed == 0,
          what + ": the core read " + std::to_string(r.reads) + " ranges (" + std::to_string(r.failed) + " failed)");
    check(!experts.empty() && read == bytes, what + ": every byte of its " + std::to_string(experts.size()) +
                                                 " expert tensors from the core's reads (" + std::to_string(read) +
                                                 " of " + std::to_string(bytes) + ")");
    check(r.repeated == 0 && r.untaken == 0, what + ": no byte read twice (" + std::to_string(r.repeated) +
                                                 " reads) and every range begun taken (" + std::to_string(r.untaken) +
                                                 " never taken)");
    check(same_tokens(tokens_of(*e, prompt, 24), want), what + ": the mapping's greedy tokens");
  }
}

// A prompt's last row's logits: its first `split` rows prefilled as passes of their own (0: none), the rest as one
// pass.  Empty where a call failed.
std::vector<float> last_row_logits(Engine& en, const std::vector<int32_t>& prompt, size_t split) {
  const auto* api = en.api();
  Session s(&en);
  std::string err;
  flyx_gen_params g{};
  g.top_p = 1.f;
  flyx_round_result rr{};
  std::vector<float> z(size_t(en.model().desc().vocab));
  const bool ok = s.init(&err) && (split == 0 || prefill_span(en, s, prompt, 0, split, split)) &&
                  api->prefill(en.prefill_plan(), s.seq(), prompt.data() + split, int32_t(prompt.size() - split),
                               &g) == 0 &&
                  api->read(s.seq(), &rr) == 0 && api->logits(s.seq(), 0, z.data()) == 0;
  if (!ok) z.clear();
  return z;
}

// numerics.md K and F: a prompt's last row gets the same logits, bit for bit, whichever passes of more than 16 rows
// prefilled it (prefill_align 1: starting anywhere), and with fusion=0: one pass of 700 rows, 300 then 400, 37 then 663
// (the sliding window's key tiles off its pass's start), and one pass of the generic regions, with each of
// `activations` (--activations; "": as the file has it, and on CUDA also with every Q8_0 layer on the per-row INT8
// kernels, i8_row=2: the files' are narrower than the default's rule).  A pass's rows go through the experts in one
// chunk (moe_pass: MXFP4, GGML-block and bf16 experts), so an expert takes as many rows as the pass routes to it.
void prefill_passes(const std::string& path, const std::string& name, const std::vector<std::string>& activations,
                    const std::string& backend) {
  std::vector<int32_t> prompt(700);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t(32 + (i * 37 + i / 7) % 200);  // byte tokens
  for (const std::string& act : activations)
    for (const std::string i8 : {"", "i8_row=2"}) {
      if (!i8.empty() && (!act.empty() || backend == "cpu_ref")) continue;
      std::string why;
      auto e = engine(path, backend, {.prefill_chunk = 1024, .max_ctx = 1024, .options = i8, .activations = act}, &why);
      const std::string what =
          name + (act.empty() ? std::string() : ", activations " + act) + (i8.empty() ? std::string() : ", " + i8);
      if (!e) {
        std::printf("  skip %s passes: %s\n", what.c_str(), why.c_str());
        continue;
      }
      auto unfused = backend == "cpu_ref"
                         ? nullptr
                         : engine(path, backend, {.prefill_chunk = 1024, .max_ctx = 1024,
                                                  .options = i8.empty() ? "fusion=0" : i8 + ",fusion=0",
                                                  .activations = act});
      auto last_logits = [&](Engine& en, size_t split) { return last_row_logits(en, prompt, split); };
      const auto one = last_logits(*e, 0);
      auto same = [&](const std::vector<float>& z) {
        return !one.empty() && z.size() == one.size() && std::memcmp(z.data(), one.data(), one.size() * 4) == 0;
      };
      for (size_t split : {size_t(300), size_t(37)})
        check(same(last_logits(*e, split)), what + ": prefill as passes of " + std::to_string(split) + " and " +
                                                std::to_string(prompt.size() - split) +
                                                " rows, the last row's logits are one pass's bits");
      if (unfused)
        check(same(last_logits(*unfused, 0)), what + ": prefill with fusion=0, the last row's logits are the fused "
                                                     "regions' bits");
    }
}

// Gate 2 on GGML blocks with 8-bit inputs (numerics.md F): one prompt pass of 700 rows on a file's Q8_0 weights gives
// its last row's logits bit for bit with fusion=0, the per-row INT8 GEMM on every Q8_0 layer (i8_row=2: the files'
// are narrower than the default's rule), which takes a GEMM's float32 rows (gemm_blocks_i8_rows) as fusion=0's
// GEMMs read them:
// the tiny Qwen3 (attention and a SwiGLU MLP, every matrix Q8_0; and with an MLP narrower than the attention's output,
// whose activation rows lie wider apart than its width), the tiny Qwen3.5 quantized (gated delta nets, gated
// attention), Gemma 4 dense and with experts, gpt-oss (Q8_0 attention with biases; its experts on MXFP8 inputs, which
// no group holds, so that they stay resident: their weighted sum's norm for that attention's in-projection,
// MoeRun::resident_down's then_norm; and float32 experts, as rows of bf16 in groups), Nemotron-H and Muse Glimmer.
void q8_fusion(const std::string& dir, const std::string& backend) {
  std::vector<int32_t> prompt(700);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t(32 + (i * 37 + i / 7) % 200);  // byte tokens
  struct File {
    std::string stem, activations = {};
  };
  for (const auto& [file, activations] :
       {File{"quant_Q8_0"}, File{"quant_Q8_0_narrow_mlp"}, File{"tiny_q8"}, File{"tiny_gemma4"},
        File{"tiny_gemma4_moe"}, File{"tiny_gpt_oss"}, File{"tiny_gpt_oss", "mxfp8"}, File{"tiny_gpt_oss_f32_experts"},
        File{"tiny_nemotron_h"}, File{"tiny_muse_glimmer"}}) {
    const std::string path = dir + "/" + file + ".gguf";
    const std::string stem = file + (activations.empty() ? "" : ", " + activations + " inputs");
    std::string why;
    auto fused = engine(path, backend, {.prefill_chunk = 1024, .max_ctx = 1024, .options = "i8_row=2",
                                        .activations = activations}, &why);
    if (!fused && activations == "mxfp8") {  // sm_120 alone
      std::printf("  skip %s: %s\n", stem.c_str(), why.c_str());
      continue;
    }
    auto unfused = engine(path, backend, {.prefill_chunk = 1024, .max_ctx = 1024, .options = "i8_row=2,fusion=0",
                                          .activations = activations});
    check(fused && unfused, stem + ": loads (" + why + ")");
    if (!fused || !unfused) continue;
    const auto want = last_row_logits(*unfused, prompt, 0), got = last_row_logits(*fused, prompt, 0);
    size_t differ = got.size() == want.size() ? 0 : want.size();
    for (size_t i = 0; i < want.size() && got.size() == want.size(); ++i)
      differ += std::memcmp(&got[i], &want[i], 4) != 0;
    check(!want.empty() && differ == 0, stem + ": a pass of 700 rows, the last row's logits fusion=0's bits (" +
                                            std::to_string(differ) + " of " + std::to_string(want.size()) + " differ)");
  }
}

// gpt-oss's: its MXFP4 experts in each mode of their inputs, on the tiny gpt-oss and on the one of heads of 64, whose
// passes take the CUDA backend's kernels for gpt-oss's heads (the attention making q from the rows' rotary factors
// attn_prep's pass kernel leaves, and the out projection's 8-bit rows).
void gpt_oss_passes(const std::string& dir, const std::string& backend) {
  for (const std::string stem : {"gpt_oss", "gpt_oss_hd64"})
    prefill_passes(dir + "/tiny_" + stem + ".gguf", "tiny " + stem, {"", "bf16", "mxfp8", "mxfp8/q8"}, backend);
}

// The pre-head vector replay_head keeps after a prefill pass that samples nothing (its query, the backend API's): the
// pass's end on the dense model; none on E2B's and E4B's layers, where that pass skipped the layers that read
// another's K/V (FLYX_RUN_SAMPLED), so its last row is not the head's input and a repeat of that prompt runs its last
// pass again.
void gemma4_replay_after_skip(const std::string& dir, const std::string& backend) {
  std::vector<int32_t> prompt(100);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t(32 + (i * 37 + i / 7) % 200);  // byte tokens
  for (const auto& [stem, skips] : {std::pair{"gemma4", false}, std::pair{"gemma4_e", true}}) {
    std::string why;
    auto e = engine(dir + "/tiny_" + stem + ".gguf", backend, {.prefill_chunk = 1024, .max_ctx = 1024}, &why);
    if (!e || !e->api()->replay_head) {
      std::printf("  skip tiny %s replay_head: %s\n", stem, e ? "not in this backend" : why.c_str());
      continue;
    }
    Session s(e.get());
    std::string err;
    const bool ok = s.init(&err) && prefill_span(*e, s, prompt, 0, prompt.size(), prompt.size());
    const int held = ok ? e->api()->replay_head(e->prefill_plan(), s.seq(), nullptr) : -1;
    check(held == (skips ? 0 : int(prompt.size())),
          std::string("tiny ") + stem + ": a pass that samples nothing leaves replay_head " +
              (skips ? "no pre-head vector, its shared-K/V layers skipped" : "its end's pre-head vector") + " (" +
              std::to_string(held) + ")");
  }
}

// E2B's and E4B's layers on another's K/V write no cache, and nothing but the head reads their rows: a pass runs them
// on its last rows alone, for the row it samples, and one that samples nothing skips them, whether or not it keeps a
// checkpoint inside it (a checkpoint of a sequence without a drafter is its K/V).  So the sampled row's logits are the
// bits option sampled_last=0 gives, those layers on every row of a pass that samples, and the same bits with a
// checkpoint kept anywhere in the pass that samples, or in the pass before it, as with none.  (Passes of fewer than 512
// rows, whose rows the Q8_0 weights' pass kernels compute alike whatever the pass's: prefill_passes has the others.)
void gemma4_sampled_rows(const std::string& dir, const std::string& backend) {
  std::vector<int32_t> prompt(400);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t(32 + (i * 37 + i / 7) % 200);  // byte tokens
  const std::string path = dir + "/tiny_gemma4_e.gguf";
  std::string why;
  auto e = engine(path, backend, {.prefill_chunk = 1024, .max_ctx = 1024}, &why);
  if (!e || !e->api()->prefill_snapshot) {
    std::printf("  skip tiny gemma4_e sampled rows: %s\n", e ? "no prefill_snapshot in this backend" : why.c_str());
    return;
  }
  auto every = backend == "cpu_ref"
                   ? nullptr
                   : engine(path, backend, {.prefill_chunk = 1024, .max_ctx = 1024, .options = "sampled_last=0"});
  int lag = 0;
  // The prompt as one pass that samples, or as a pass that samples nothing and one of `tail` rows that samples; the
  // first pass keeping the state `back` rows before its end (0: none).
  auto last_logits = [&](Engine& en, int back, int tail) {
    const auto* api = en.api();
    Session s(&en);
    std::string err;
    flyx_gen_params g{};
    g.top_p = 1.f;
    flyx_round_result rr{};
    std::vector<float> z(size_t(en.model().desc().vocab));
    const int first = int(prompt.size()) - tail;
    bool ok = s.init(&err);
    if (ok) lag = en.pass_limits(s, first).max_snap_lag;
    if (ok && back > 0) ok = back <= lag && api->prefill_snapshot(s.seq(), first - back) == 0;
    auto kept = [&] { return back == 0 || api->checkpoint(s.seq(), 0) == first - back; };  // the pass kept it
    ok = ok && api->prefill(en.prefill_plan(), s.seq(), prompt.data(), first, tail ? nullptr : &g) == 0;
    if (tail) ok = ok && kept() && api->prefill(en.prefill_plan(), s.seq(), prompt.data() + first, tail, &g) == 0;
    ok = ok && api->read(s.seq(), &rr) == 0 && api->logits(s.seq(), 0, z.data()) == 0;
    if (!tail) ok = ok && kept();
    if (!ok) z.clear();
    return z;
  };
  for (int tail : {0, 100}) {
    const auto none = last_logits(*e, 0, tail);
    auto same = [&](const std::vector<float>& z) {
      return !none.empty() && z.size() == none.size() && std::memcmp(z.data(), none.data(), none.size() * 4) == 0;
    };
    const std::string what = tail ? "tiny gemma4_e: a pass that samples nothing, then one that samples"
                                  : "tiny gemma4_e: a pass that samples";
    check(!none.empty(), what);
    if (every)
      check(same(last_logits(*every, 0, tail)),
            what + ": the last row's logits are the bits with its shared-K/V layers on every row (sampled_last=0)");
    if (lag < 1) {
      std::printf("  skip tiny gemma4_e sampled rows: no checkpoint kept inside a pass\n");
      return;
    }
    for (int back : {1, std::min(lag, 5)})
      check(same(last_logits(*e, back, tail)),
            what + ": with a checkpoint kept " + std::to_string(back) +
                " rows before the first pass's end, the last row's logits are the bits without one");
  }
}

// Gemma 4's assistant on CUDA, through the model's tree: one --drafter auto chose (the companion `flyx pack` bundles
// or the Hub gives) stays beside the model, its rounds plain decoding's tokens (gemma4_assistant checks it named).
void gemma4_cuda_auto_assistant(const std::string& dir) {
  const std::string assistant = dir + "/tiny_gemma4_assistant";
  for (const std::string file : {assistant, assistant + ".gguf"}) {
    std::string failed;
    auto chosen = engine(dir + "/tiny_gemma4.gguf", "cuda",
                         {.speculative = true, .drafter = "", .drafter_files = {file}}, &failed);
    check(chosen && chosen->model().drafters() == 1,
          "tiny gemma4 with its assistant, drafter auto: loads on CUDA with it (" + failed + ")");
    if (chosen) {
      auto plain = engine(dir + "/tiny_gemma4.gguf", "cuda");
      const std::vector<int32_t> p = {5, 17, 99, 3, 250, 41, 7, 12};
      check(tokens_of(*chosen, p, 16) == tokens_of(*plain, p, 16),
            "tiny gemma4, its assistant chosen by auto: plain decoding's tokens");
    }
  }
}

// Gemma 4's: its experts in GGML blocks (Q8_0, 8-bit inputs) and in bf16 (the float32 file's in a pass, on bf16 tensor
// cores, beside dense GEMMs whose configuration a pass's rows choose: a short pass's at 37 rows, a long one's at the
// others); E2B's and E4B's layers, where a pass that samples nothing (the first of two) skips the layers that read
// another's K/V and keeps no pre-head vector for replay_head, and one that samples runs them on its last rows alone.
void gemma4_passes(const std::string& dir, const std::string& backend) {
  prefill_passes(dir + "/tiny_gemma4_moe.gguf", "tiny gemma4_moe", {""}, backend);
  prefill_passes(dir + "/tiny_gemma4_moe_f32.gguf", "tiny gemma4_moe_f32", {""}, backend);
  prefill_passes(dir + "/tiny_gemma4_e.gguf", "tiny gemma4_e", {""}, backend);
  gemma4_replay_after_skip(dir, backend);
  gemma4_sampled_rows(dir, backend);
}

// Greedy through a session, the prompt checkpointed at `checkpoints`: the tokens, every result the device gave, and
// how many of the prompt's tokens the session's state already held (and how it got them).
std::vector<int32_t> generate_traced(Session& s, const std::vector<int32_t>& prompt, int n,
                                     const std::vector<int32_t>& checkpoints, std::vector<flyx_round_result>* trace,
                                     int* reused = nullptr, std::string* how = nullptr) {
  GenerateRequest request;
  request.prompt = prompt;
  request.max_new_tokens = n;
  request.ignore_eos = true;
  request.checkpoints = checkpoints;
  std::string error;
  GenerateResult result;
  std::vector<int32_t> tokens;
  s.trace = trace;
  const int failed = generate(s, request,
                              [&](std::string_view, const int32_t* ids, int count) {
                                tokens.insert(tokens.end(), ids, ids + count);
                                return true;
                              },
                              &result, &error);
  s.trace = nullptr;
  if (failed) throw std::runtime_error(error);
  if (reused) *reused = result.usage.reused_tokens;
  if (how) *how = result.reuse;
  return tokens;
}

// The same results, round by round: tokens and drafts.
bool same_rounds(const std::vector<flyx_round_result>& a, const std::vector<flyx_round_result>& b) {
  if (a.size() != b.size() || a.size() < 2) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i].n_tokens != b[i].n_tokens || !std::equal(a[i].tokens, a[i].tokens + a[i].n_tokens, b[i].tokens) ||
        a[i].n_drafts != b[i].n_drafts || !std::equal(a[i].drafts, a[i].drafts + a[i].n_drafts, b[i].drafts))
      return false;
  return true;
}

// Size both rings at a context where even the tiny FP8 MTP cache saves more than a 2 MiB VMM allocation granule.
constexpr int ring_sizing_ctx = 32768;

// The fixture reserves slots for 512 tokens. Compare the same independent allocation at each hypothetical
// context length, including lengths beyond that reservation, and report a refused quote directly.
flyx_seq_size ring_session_size(Engine& e, int ctx) {
  flyx_seq_layout layout{ctx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  layout.paged_kv = FLYX_PAGED_KV_OFF;
  flyx_seq_size size{};
  if (e.api()->seq_size(e.bmodel(), &layout, &size) != 0)
    throw std::runtime_error(std::string("ring seq_size: ") + e.api()->last_error());
  return size;
}

// A sliding-window DFlash2 drafter's context cache as a ring of slots (backend option dflash_ring, on by default)
// beside the same cache a slot a position (dflash_ring=0): at max_ctx 512, prefill passes of 64 rows and rounds of 16,
// the window of 8 in a ring of 128 slots (256 with wide rounds) that a 300-token prompt and its reply wrap around.
// * Fewer bytes, and none fewer where the ring would hold no fewer positions than the cache.
// * The flat cache's tokens and drafts across the wraps, and from a snapshot of the ring loaded elsewhere; plain
//   decoding's tokens.  The same with the drafter cut to one layer beside FP8 caches and with the stacked ring
//   following FP8 and NVFP4 caches (including draft_replay across ring wraps); and with the drafter whose block
//   attends causally.
// * Only the latest replayable prompt end has a host copy. Other overwritten windows cannot be restored
//   or saved. A rewind past prefill passes that overwrote the window there is refused
//   (the state reset, as outside the rollback window); a session then recomputes, with a fresh session's tokens and
//   drafts.  A checkpoint or round the ring still holds is restored, saved after more rows, or rewound to, with the
//   flat cache's tokens and drafts.
void dflash_ring(const std::string& dir, const std::string& backend, const std::vector<int32_t>& p) {
  const std::string model = dir + "/tiny_gguf.gguf";
  std::vector<int32_t> wrap_p, filler;
  while (wrap_p.size() < 300) wrap_p.insert(wrap_p.end(), p.begin(), p.end());
  wrap_p.resize(300);
  while (filler.size() < 320) filler.insert(filler.end(), p.rbegin(), p.rend());
  filler.resize(320);
  // Ring and flat side by side: what they take, the tokens and drafts across the wraps, a snapshot of the ring.
  auto against_flat = [&](const std::string& drafter, int kv, const std::string& which) {
    const Load ring_load = {.speculative = true,
                            .prefill_chunk = 64,
                            .max_ctx = 512,
                            .drafter = "dflash2",
                            .drafter_files = {drafter},
                            .kv = kv};
    Load flat_load = ring_load;
    flat_load.options = "dflash_ring=0";
    auto ring_eng = engine(model, backend, ring_load);
    auto flat_eng = engine(model, backend, flat_load);
    const auto ring = ring_session_size(*ring_eng, ring_sizing_ctx);
    const auto flat = ring_session_size(*flat_eng, ring_sizing_ctx);
    check(ring.draft_ring_slots > 0 && flat.draft_ring_slots == 0 && ring.device > 0 && ring.device < flat.device,
          which + ": only the smaller device cache reports ring slots");
    check(ring.host > flat.host && ring.pinned == flat.pinned,
          which + ": the replay window is charged to pageable memory");
    // The cache's max_ctx + 32 positions: at 96 no more than the ring's 128 slots, at 64 fewer.
    for (int ctx : {64, 96}) {
      const auto a = ring_session_size(*ring_eng, ctx);
      const auto b = ring_session_size(*flat_eng, ctx);
      check(a.draft_ring_slots == 0 && a.device > 0 && a.device == b.device && a.host == b.host,
            "  at max_ctx " + std::to_string(ctx) + ", a cache no longer than the ring: no ring, the flat bytes");
    }
    std::vector<int32_t> tr_toks, fl_toks;
    const auto tr = traced(*ring_eng, wrap_p, 48, &tr_toks);
    const auto fl = traced(*flat_eng, wrap_p, 48, &fl_toks);
    check(same_tokens(tr_toks, fl_toks) && same_rounds(tr, fl),
          which + ": across the ring's wraps, the flat cache's tokens and drafts");
    {
      Load plain_load = ring_load;
      plain_load.speculative = false;
      check(same_tokens(tr_toks, tokens_of(*engine(model, backend, plain_load), wrap_p, 48)),
            "  plain decoding's tokens");
    }
    const auto* api = ring_eng->api();
    Session src(ring_eng.get()), dst(ring_eng.get()), fresh(flat_eng.get());
    std::string err;
    bool ok = src.init(&err) && dst.init(&err) && fresh.init(&err) && prefill_span(*ring_eng, src, wrap_p, 0, 300);
    const int32_t at = ok ? api->checkpoint(src.seq(), 0) : -1;  // 300, or a chunk boundary the last pass crossed
    uint64_t sb = 0;
    ok = ok && at > 0 && at <= 300 && api->snapshot_bytes(src.seq(), 0, 0, &sb) == 0 && sb > 0;
    std::vector<uint8_t> buf(size_t(std::max<uint64_t>(1, sb)));
    void* q = buf.data();
    flyx_host_pieces pieces{&q, 1, 0, sb};
    const int32_t next = at > 0 && at < 300 ? wrap_p[size_t(at)] : p.front();
    ok = ok && api->snapshot_save(src.seq(), 0, 0, &pieces, sb) == at &&
         api->snapshot_load(dst.seq(), &pieces, sb, next) == at &&
         prefill_span(*flat_eng, fresh, wrap_p, 0, size_t(at));
    std::vector<int32_t> got, want, got_dr, want_dr;
    ok = ok && decode_from(*ring_eng, dst, next, 24, &got, &got_dr) &&
         decode_from(*flat_eng, fresh, next, 24, &want, &want_dr);
    check(ok && same_tokens(got, want) && !got_dr.empty() && got_dr == want_dr,
          which + ": a snapshot of the ring after its wraps, loaded elsewhere: the flat cache's tokens and drafts");
    return std::make_pair(std::move(ring_eng), std::move(flat_eng));
  };
  // A reply longer than the whole draft ring. Replaying the exact same input must restore
  // both the target head and the draft window (data and scales), including a window split across the ring boundary.
  auto check_long_reply_retry = [&](Engine& ring_eng, Engine& flat_eng, const std::string& which) {
    Session rs(&ring_eng), fresh(&flat_eng);
    std::string err;
    if (!rs.init(&err) || !fresh.init(&err)) throw std::runtime_error(err);
    std::vector<int32_t> prompt(wrap_p.begin(), wrap_p.begin() + 132);
    std::vector<flyx_round_result> first, retry, ref;
    const auto reply = generate_traced(rs, prompt, 290, {}, &first);
    int reused = -1;
    std::string how;
    const auto got = generate_traced(rs, prompt, 24, {}, &retry, &reused, &how);
    const auto want = generate_traced(fresh, prompt, 24, {}, &ref);
    check(reply.size() == 290 && reused == int(prompt.size()) && same_tokens(got, want) && same_rounds(retry, ref),
          which + ": long reply then exact retry: restored prompt, flat cache tokens and drafts (" + how + ")");
  };
  {
    auto [ring_eng, flat_eng] =
        against_flat(dir + "/tiny_draft_window.gguf", FLYX_KV_16, "sliding-window DFlash2 ring");
    const auto* api = ring_eng->api();
    check_long_reply_retry(*ring_eng, *flat_eng, "  binary16");
    // A checkpoint after the first pass, and one after the prompt; then 16 rows more.  The first one's window's slots
    // hold later positions by then; the second's still hold its window.
    {
      Session src(ring_eng.get()), dst(ring_eng.get()), fresh(flat_eng.get());
      std::string err;
      bool ok = src.init(&err) && dst.init(&err) && fresh.init(&err) && prefill_span(*ring_eng, src, wrap_p, 0, 64);
      ok = ok && api->checkpoint(src.seq(), 0) == 64 && prefill_span(*ring_eng, src, wrap_p, 64, 300);
      const int32_t at = ok ? api->checkpoint(src.seq(), 1) : -1;  // 300, or a chunk boundary the last pass crossed
      ok = ok && at > 0 && at <= 300 && prefill_span(*ring_eng, src, filler, 0, 16);
      uint64_t sb = 0;
      check(ok && api->restore(src.seq(), 0, wrap_p[64]) < 0 && api->snapshot_bytes(src.seq(), 0, 0, &sb) != 0,
            "  a checkpoint whose window later positions overwrote in the ring: neither restored nor saved");
      // The one the ring still holds, saved and restored after the rows past it: the flat cache's continuation.
      ok = ok && api->snapshot_bytes(src.seq(), 1, 0, &sb) == 0 && sb > 0;
      std::vector<uint8_t> buf(size_t(std::max<uint64_t>(1, sb)));
      void* q = buf.data();
      flyx_host_pieces pieces{&q, 1, 0, sb};
      const int32_t next = at > 0 && at < 300 ? wrap_p[size_t(at)] : p.front();
      ok = ok && api->snapshot_save(src.seq(), 1, 0, &pieces, sb) == at &&
           api->snapshot_load(dst.seq(), &pieces, sb, next) == at && api->restore(src.seq(), 1, next) == at &&
           prefill_span(*flat_eng, fresh, wrap_p, 0, size_t(at));
      std::vector<int32_t> want, want_dr, restored, restored_dr, loaded, loaded_dr;
      ok = ok && decode_from(*flat_eng, fresh, next, 24, &want, &want_dr) &&
           decode_from(*ring_eng, src, next, 24, &restored, &restored_dr) &&
           decode_from(*ring_eng, dst, next, 24, &loaded, &loaded_dr);
      check(ok && !want_dr.empty() && same_tokens(restored, want) && restored_dr == want_dr &&
                same_tokens(loaded, want) && loaded_dr == want_dr,
            "  one the ring still holds, restored, and saved after more rows: the flat cache's tokens and drafts");
    }
    // Rounds after a prompt, prefill passes past them (the next turn's prompt, its reply not asked for), then a rewind
    // into the last round: past one pass the ring still holds the window there, past five it does not.
    auto rounds_then_passes = [&](Engine& e, Session& s, size_t passes, std::vector<int32_t>* history, int32_t* pos) {
      std::vector<int32_t> tokens, drafts;
      flyx_round_result last{};
      if (!prefill_span(e, s, wrap_p, 0, 63) || !decode_from(e, s, wrap_p[63], 8, &tokens, &drafts, &last))
        return false;
      history->assign(wrap_p.begin(), wrap_p.begin() + 64);  // position 64 + i: tokens[i], the last the anchor
      history->insert(history->end(), tokens.begin(), tokens.end());
      *pos = last.position - 1;  // inside the last round: [position - n_tokens, position]
      return last.n_tokens >= 1 && prefill_span(e, s, filler, 0, passes * 64);
    };
    for (size_t passes : {size_t(1), size_t(5)}) {
      Session rs(ring_eng.get()), fs(flat_eng.get()), fresh(flat_eng.get());
      std::string err;
      std::vector<int32_t> hist_r, hist_f;
      int32_t pos_r = -1, pos_f = -1;
      bool ok = rs.init(&err) && fs.init(&err) && fresh.init(&err) &&
                rounds_then_passes(*ring_eng, rs, passes, &hist_r, &pos_r) &&
                rounds_then_passes(*flat_eng, fs, passes, &hist_f, &pos_f) && hist_r == hist_f && pos_r == pos_f &&
                pos_r >= 64;
      const int32_t anchor = ok ? hist_r[size_t(pos_r)] : 0;
      const int ring_rewind = ok ? api->rewind(rs.seq(), pos_r, anchor) : -1;
      const int flat_rewind = ok ? flat_eng->api()->rewind(fs.seq(), pos_r, anchor) : -1;
      std::vector<int32_t> got, got_dr, want, want_dr;
      if (passes == 1) {
        ok = ok && ring_rewind == 1 && flat_rewind == 1 && decode_from(*ring_eng, rs, anchor, 24, &got, &got_dr) &&
             decode_from(*flat_eng, fs, anchor, 24, &want, &want_dr);
        check(ok && same_tokens(got, want) && !want_dr.empty() && got_dr == want_dr,
              "  a rewind into the last round past one prefill pass: done, the flat cache's tokens and drafts");
      } else {
        // The ring's state reset: the sequence again from its start, as a fresh session of the flat cache.
        ok = ok && ring_rewind == 0 && flat_rewind == 1 && prefill_span(*ring_eng, rs, hist_r, 0, size_t(pos_r)) &&
             prefill_span(*flat_eng, fresh, hist_r, 0, size_t(pos_r)) &&
             decode_from(*ring_eng, rs, anchor, 24, &got, &got_dr) &&
             decode_from(*flat_eng, fresh, anchor, 24, &want, &want_dr);
        check(ok && same_tokens(got, want) && !want_dr.empty() && got_dr == want_dr,
              "  past five prefill passes that overwrote its window: refused (" + std::to_string(ring_rewind) +
                  ", flat " + std::to_string(flat_rewind) + "); recomputed, a fresh prefill's tokens and drafts");
      }
    }
    // Through sessions: a 300-token prompt checkpointed at 64, and its reply; then the prompt cut at 64 and three
    // other tokens, whose rounds draft from the window before 64.  The flat cache restores the checkpoint; the ring,
    // whose window there later positions overwrote, recomputes; both give a fresh session's tokens and drafts.
    {
      std::vector<int32_t> edited(wrap_p.begin(), wrap_p.begin() + 64);
      edited.insert(edited.end(), {wrap_p[64] == 5 ? 6 : 5, 17, 33});
      Session rs(ring_eng.get()), fs(flat_eng.get()), fresh(flat_eng.get());
      std::string err;
      if (!rs.init(&err) || !fs.init(&err) || !fresh.init(&err)) throw std::runtime_error(err);
      std::vector<flyx_round_result> first, tr, tf, tn;
      generate_traced(rs, wrap_p, 48, {64}, &first);
      generate_traced(fs, wrap_p, 48, {64}, &first);
      int reused_r = -1, reused_f = -1;
      std::string how_r, how_f;
      const auto got_r = generate_traced(rs, edited, 24, {}, &tr, &reused_r, &how_r);
      const auto got_f = generate_traced(fs, edited, 24, {}, &tf, &reused_f, &how_f);
      const auto want = generate_traced(fresh, edited, 24, {}, &tn);
      check(reused_r == 0 && reused_f == 64 && same_tokens(got_r, want) && same_tokens(got_f, want) &&
                same_rounds(tr, tn) && same_rounds(tf, tn),
            "  a prompt edited at a checkpoint whose window the ring lost: recomputed (" + how_r +
                "), the flat cache's restored (" + how_f + "); both a fresh session's tokens and drafts");
    }
  }
  // The engines above given back before these load (dflash_file: no more alive at a time than in its loop).
  for (const auto& [kv, name] :
       {std::pair<int, const char*>{FLYX_KV_FP8, "sliding-window DFlash2 ring (FP8)"},
        std::pair<int, const char*>{FLYX_KV_NVFP4, "sliding-window DFlash2 ring (NVFP4)"}}) {
    auto [ring_eng, flat_eng] = against_flat(dir + "/tiny_draft_window.gguf", kv, name);
    check_long_reply_retry(*ring_eng, *flat_eng, std::string("  ") + name);
  }
  against_flat(dir + "/tiny_draft_1layer.flyx", FLYX_KV_FP8, "a DFlash2 drafter of one layer beside FP8 caches");
  against_flat(dir + "/tiny_draft_causal.gguf", FLYX_KV_16, "sliding-window causal DFlash2 ring");
}

// The MTP layer's cache past 8 of its windows as a ring of slots (backend option mtp_ring, on by default) beside the
// same cache a slot a position (mtp_ring=0), on the tiny Qwen3.5 whose GDN heads of 128 let a pass keep its state at a
// boundary inside it (prefill_align > 1): mtp_window=96 at max_ctx 800 and prefill passes of 128 rows, the ring its
// window, a pass and its first 16 positions (mtp_copy=0, binary16) or none (beside a 2-bit copy of every position,
// mtp_copy=2, FP8).  The ring goes to host memory with every checkpoint, as a sliding-window layer's does: the rows
// past a checkpoint overwrite the window its restore, its snapshot or a rewind reads (the ring once handed them over
// as they were).  Each gives the tokens and drafts of a fresh prefill there:
// * a checkpoint after a pass, restored before the rows past it went round the ring; one kept inside a pass
//   (prefill_snapshot), whose rows past it overwrote the window it reads; both restored, the newer then the older, and
//   saved, after rows that went round the ring;
// * a rewind into the last round past one short prefill pass: done; past passes that went round its window: refused
//   (the state reset, as outside the rollback window), then recomputed;
// * through sessions: a prompt edited at a checkpoint the reply went round restores it.
void mtp_ring(const std::string& dir, const std::string& backend, const std::vector<int32_t>& p) {
  const std::string model = dir + "/tiny_gdn128.flyx";
  std::vector<int32_t> prompt, filler;
  while (prompt.size() < 384) prompt.insert(prompt.end(), p.begin(), p.end());
  prompt.resize(384);
  while (filler.size() < 384) filler.insert(filler.end(), p.rbegin(), p.rend());
  filler.resize(384);
  {
    auto plain = engine(model, backend, {.speculative = false, .prefill_chunk = 192, .max_ctx = 800});
    const auto* api = plain->api();
    if (api->prefill_align(plain->bmodel()) > 1) {
      const auto nodes = plain->model().prefill_program();
      flyx_program split{FLYX_PHASE_PREFILL, 0, 192, int32_t(nodes.size()), nodes.data()};
      split.order = FLYX_PROGRAM_ORDER_LAYER_BY_LAYER;
      split.sub_rows = 64;
      flyx_plan* layered = nullptr;
      check(api->lower(plain->bmodel(), &split, &layered) == 0, "GDN layer-major prefill lowers");
      if (layered) {
        // The first checkpoint is the start state of a sub-pass. The second is an interior chunk boundary.
        for (int at : {64, 96}) {
          Session src(plain.get()), fresh(plain.get());
          std::string err;
          std::vector<int32_t> got, want, got_drafts, want_drafts;
          const bool ok = src.init(&err) && fresh.init(&err) &&
                          api->prefill_snapshot(src.seq(), at) == 0 &&
                          api->prefill(layered, src.seq(), prompt.data(), 192, nullptr) == 0 &&
                          api->checkpoint(src.seq(), 0) == at && api->restore(src.seq(), 0, prompt[at]) == at &&
                          prefill_span(*plain, fresh, prompt, 0, at, 192) &&
                          decode_from(*plain, src, prompt[at], 24, &got, &got_drafts) &&
                          decode_from(*plain, fresh, prompt[at], 24, &want, &want_drafts);
          check(ok && same_tokens(got, want),
                "GDN layer-major snapshot at " + std::to_string(at) +
                    (ok ? "" : std::string(" (") + (err.empty() ? api->last_error() : err.c_str()) + ")"));
        }
        api->plan_free(layered);
      }
    }
  }
  struct Case {
    const char* options;
    int kv;
    const char* what;
  };
  const Case cases[] = {
      {"mtp_window=96,mtp_sink=16,mtp_copy=0", FLYX_KV_16, "MTP ring, its first 16 and last 96 positions"},
      {"mtp_window=96,mtp_copy=2", FLYX_KV_FP8, "MTP ring, its last 96 beside a 2-bit copy, FP8"}};
  for (const Case& c : cases) {
    const std::string which = c.what;
    const Load ring_load = {.speculative = true,
                            .prefill_chunk = 128,
                            .max_ctx = 800,
                            .drafter = "mtp",
                            .options = c.options,
                            .kv = c.kv};
    Load flat_load = ring_load;
    flat_load.options += ",mtp_ring=0";
    auto ring_eng = engine(model, backend, ring_load);
    auto flat_eng = engine(model, backend, flat_load);
    const auto* api = ring_eng->api();
    const uint64_t ring_bytes = ring_session_size(*ring_eng, ring_sizing_ctx).device;
    const uint64_t flat_bytes = ring_session_size(*flat_eng, ring_sizing_ctx).device;
    check(ring_bytes > 0 && ring_bytes < flat_bytes,
          which + ": a ring of slots (" + std::to_string(ring_bytes) + " < " + std::to_string(flat_bytes) + " bytes)");
    // The flat cache's continuation of a fresh prefill of the prompt to `at`, in the same passes.
    auto fresh_from = [&](size_t at, std::vector<int32_t>* tokens, std::vector<int32_t>* drafts) {
      Session fresh(flat_eng.get());
      std::string err;
      return fresh.init(&err) && prefill_span(*flat_eng, fresh, prompt, 0, at, 128) &&
             decode_from(*flat_eng, fresh, prompt[at], 24, tokens, drafts);
    };
    auto same = [](const std::vector<int32_t>& got, const std::vector<int32_t>& got_dr,
                   const std::vector<int32_t>& want, const std::vector<int32_t>& want_dr) {
      return same_tokens(got, want) && !want_dr.empty() && got_dr == want_dr;
    };
    std::vector<int32_t> want128, want128_dr;
    const bool fresh_ok = fresh_from(128, &want128, &want128_dr);
    {
      Session src(ring_eng.get()), dst(ring_eng.get());
      std::string err;
      // A checkpoint after the first pass; 16 rows past it, none round the ring yet: restored.
      bool ok = fresh_ok && src.init(&err) && dst.init(&err) && prefill_span(*ring_eng, src, prompt, 0, 128, 128) &&
                api->checkpoint(src.seq(), 0) == 128 && prefill_span(*ring_eng, src, prompt, 128, 144, 128) &&
                api->restore(src.seq(), 0, prompt[128]) == 128;
      std::vector<int32_t> got, got_dr;
      ok = ok && decode_from(*ring_eng, src, prompt[128], 24, &got, &got_dr);
      check(ok && same(got, got_dr, want128, want128_dr),
            "  a checkpoint restored before the rows past it went round the ring: a fresh prefill's tokens and drafts");
      // From it again, a pass of 128 rows keeping the state at 192 inside it (prefill_snapshot), then 384 rows: the
      // ring gone round since either checkpoint.
      // Where the device's GDN prefill is chunked (gdn_chunked_device) a pass keeps a state inside it; elsewhere
      // (prefill_align 1) the checkpoint is the pass's end.
      const int align = ring_eng->prefill_align();
      const bool inside = align > 1 && 192 % align == 0 && api->prefill_snapshot;
      check(inside == flyx::test::gdn_chunked_device(api),
            "  passes that keep a state inside them where the device's GDN prefill is chunked (prefill_align " +
                std::to_string(align) + ")");
      ok = ok && api->restore(src.seq(), 0, prompt[128]) == 128 &&
           (!inside || api->prefill_snapshot(src.seq(), 192) == 0) &&
           prefill_span(*ring_eng, src, prompt, 128, 256, 128);
      const int32_t at = ok ? api->checkpoint(src.seq(), 1) : -1;
      ok = ok && at == (inside ? 192 : 256) && prefill_span(*ring_eng, src, filler, 0, 384, 128);
      std::vector<int32_t> want_at, want_at_dr;
      ok = ok && fresh_from(size_t(at), &want_at, &want_at_dr);
      // Saved now (from its copy, not from the ring as it is), before the sequence goes back before it.
      uint64_t sb = 0;
      ok = ok && api->snapshot_bytes(src.seq(), 1, 0, &sb) == 0 && sb > 0;
      std::vector<uint8_t> buf(size_t(std::max<uint64_t>(1, sb)));
      void* q = buf.data();
      flyx_host_pieces pieces{&q, 1, 0, sb};
      ok = ok && api->snapshot_save(src.seq(), 1, 0, &pieces, sb) == at;
      std::vector<int32_t> newer, newer_dr, older, older_dr;
      ok = ok && api->restore(src.seq(), 1, prompt[size_t(at)]) == at &&
           decode_from(*ring_eng, src, prompt[size_t(at)], 24, &newer, &newer_dr) &&
           api->restore(src.seq(), 0, prompt[128]) == 128 &&
           decode_from(*ring_eng, src, prompt[128], 24, &older, &older_dr);
      check(ok && same(newer, newer_dr, want_at, want_at_dr) && same(older, older_dr, want128, want128_dr),
            "  after the ring went round: one kept inside a pass (" + std::to_string(at) +
                ") restored, then the older one: each a fresh prefill's tokens and drafts");
      std::vector<int32_t> loaded, loaded_dr;
      ok = ok && api->snapshot_load(dst.seq(), &pieces, sb, prompt[size_t(at)]) == at &&
           decode_from(*ring_eng, dst, prompt[size_t(at)], 24, &loaded, &loaded_dr);
      check(ok && same(loaded, loaded_dr, want_at, want_at_dr),
            "  saved after the ring went round and loaded elsewhere: a fresh prefill's tokens and drafts");
      // The same bytes in a session whose passes take 64 rows: its ring has other slots, and a snapshot holds the
      // ring's sink and window by position, of as many bytes at either pass size (a checkpoint where a pass ends
      // holds the head's input vector too, one kept inside a pass none).
      Load small_load = ring_load;
      small_load.prefill_chunk = 64;
      auto small_eng = engine(model, backend, small_load);
      Session small_dst(small_eng.get()), sized_at(small_eng.get());
      const auto* small_api = small_eng->api();
      const uint64_t head_bytes = inside ? uint64_t(ring_eng->model().desc().hidden) * sizeof(float) : 0;
      uint64_t small_sb = 0;
      const bool same_size = ok && sized_at.init(&err) &&
                             prefill_span(*small_eng, sized_at, prompt, 0, size_t(at), 64) &&
                             small_api->checkpoint(sized_at.seq(), 0) == at &&
                             small_api->snapshot_bytes(sized_at.seq(), 0, 0, &small_sb) == 0 &&
                             small_sb == sb + head_bytes;
      std::vector<int32_t> other, other_dr;
      ok = ok && small_dst.init(&err) &&
           small_api->snapshot_load(small_dst.seq(), &pieces, sb, prompt[size_t(at)]) == at &&
           decode_from(*small_eng, small_dst, prompt[size_t(at)], 24, &other, &other_dr);
      check(ok && same_size && same(other, other_dr, want_at, want_at_dr),
            "  loaded into a session of passes of 64 rows (a ring of other slots; a checkpoint's " +
                std::to_string(small_sb) + " bytes there, " + std::to_string(sb) +
                " here): a fresh prefill's tokens and drafts");
    }
    // Rounds after a prompt, then prefill passes past them (the next turn's prompt, its reply not asked for), then a
    // rewind into the last round: past one pass of 64 rows the ring still holds the window there, past three not.
    auto rounds_then_passes = [&](Engine& e, Session& s, size_t rows, std::vector<int32_t>* history, int32_t* pos) {
      std::vector<int32_t> tokens, drafts;
      flyx_round_result last{};
      if (!prefill_span(e, s, prompt, 0, 255, 128) || !decode_from(e, s, prompt[255], 8, &tokens, &drafts, &last))
        return false;
      history->assign(prompt.begin(), prompt.begin() + 256);  // position 256 + i: tokens[i], the last the anchor
      history->insert(history->end(), tokens.begin(), tokens.end());
      *pos = last.position - 1;  // inside the last round: [position - n_tokens, position]
      return last.n_tokens >= 1 && prefill_span(e, s, filler, 0, rows, 64);
    };
    for (size_t rows : {size_t(64), size_t(192)}) {
      Session rs(ring_eng.get()), fs(flat_eng.get()), fresh(flat_eng.get());
      std::string err;
      std::vector<int32_t> hist_r, hist_f;
      int32_t pos_r = -1, pos_f = -1;
      bool ok = rs.init(&err) && fs.init(&err) && fresh.init(&err) &&
                rounds_then_passes(*ring_eng, rs, rows, &hist_r, &pos_r) &&
                rounds_then_passes(*flat_eng, fs, rows, &hist_f, &pos_f) && hist_r == hist_f && pos_r == pos_f &&
                pos_r >= 256;
      const int32_t anchor = ok ? hist_r[size_t(pos_r)] : 0;
      const int ring_rewind = ok ? api->rewind(rs.seq(), pos_r, anchor) : -1;
      const int flat_rewind = ok ? flat_eng->api()->rewind(fs.seq(), pos_r, anchor) : -1;
      std::vector<int32_t> got, got_dr, want, want_dr;
      if (rows == 64) {
        ok = ok && ring_rewind == 1 && flat_rewind == 1 && decode_from(*ring_eng, rs, anchor, 24, &got, &got_dr) &&
             decode_from(*flat_eng, fs, anchor, 24, &want, &want_dr);
        check(ok && same(got, got_dr, want, want_dr),
              "  a rewind into the last round past one pass of 64 rows: done, the flat cache's tokens and drafts");
      } else {
        ok = ok && ring_rewind == 0 && flat_rewind == 1 && prefill_span(*ring_eng, rs, hist_r, 0, size_t(pos_r)) &&
             prefill_span(*flat_eng, fresh, hist_r, 0, size_t(pos_r)) &&
             decode_from(*ring_eng, rs, anchor, 24, &got, &got_dr) &&
             decode_from(*flat_eng, fresh, anchor, 24, &want, &want_dr);
        check(ok && same(got, got_dr, want, want_dr),
              "  past 192 rows that went round its window: refused (" + std::to_string(ring_rewind) + ", flat " +
                  std::to_string(flat_rewind) + "); recomputed, a fresh prefill's tokens and drafts");
      }
    }
    // Through sessions: a 300-token prompt checkpointed at 256, and its reply; then the prompt cut at 256 and three
    // other tokens, whose rounds draft from the window before 256, which the reply's rows went round.  Both caches
    // restore the checkpoint, with a fresh session's tokens and drafts.
    {
      const std::vector<int32_t> first(prompt.begin(), prompt.begin() + 300);
      std::vector<int32_t> edited(prompt.begin(), prompt.begin() + 256);
      edited.insert(edited.end(), {prompt[256] == 5 ? 6 : 5, 17, 33});
      Session rs(ring_eng.get()), fs(flat_eng.get()), fresh(flat_eng.get());
      std::string err;
      if (!rs.init(&err) || !fs.init(&err) || !fresh.init(&err)) throw std::runtime_error(err);
      std::vector<flyx_round_result> ignored, tr, tf, tn;
      generate_traced(rs, first, 48, {256}, &ignored);
      generate_traced(fs, first, 48, {256}, &ignored);
      int reused_r = -1, reused_f = -1;
      std::string how_r, how_f;
      const auto got_r = generate_traced(rs, edited, 24, {}, &tr, &reused_r, &how_r);
      const auto got_f = generate_traced(fs, edited, 24, {}, &tf, &reused_f, &how_f);
      const auto want = generate_traced(fresh, edited, 24, {}, &tn);
      check(reused_r == 256 && reused_f == 256 && same_tokens(got_r, want) && same_tokens(got_f, want) &&
                same_rounds(tr, tn) && same_rounds(tf, tn),
            "  a prompt edited at a checkpoint the reply went round: restored (" + how_r +
                "), a fresh session's tokens and drafts");
    }
  }
}

// A DSpine drafter in a file of its own (tencent publishes them so), and the directory tencent publishes it as
// (hf_dspine), beside a GGUF model:
// * beside the tiny Qwen3.5 as GGUF (float32): the golden tokens (golden_dspine.json's), and its drafts the
//   reference's, round by round (on the float64 backend all of them);
// * beside the quantized GGUF (a packed embedding and head, the rows its walk gathers; its layers' copies Q8_0 beside
//   GGML block weights): it drafts, and the tokens are plain decoding's, greedy and seeded sampling's.
void dspine_file(const std::string& dir, const std::string& backend) {
  std::ifstream f(dir + "/golden_dspine.json");
  const json golden = json::parse(f);
  const std::string q8 = dir + "/tiny_q8_target.gguf";
  auto plain = engine(q8, backend);
  for (const char* file : {"tiny_draft_dspine.flyx", "hf_dspine"}) {
    std::printf("  the DSpine drafter from %s\n", file);
    // Its drafts from its exact weights (beside a float target CUDA's default is NVFP4 copies), as the reference's.
    auto spec = engine(dir + "/tiny_gguf.gguf", backend,
                       {.speculative = true, .drafter = "dspine", .drafter_files = {dir + "/" + file},
                        .options = "draft_weights=exact"});
    for (const auto& item : golden.at("cases")) {
      const auto p = item.at("prompt").get<std::vector<int32_t>>();
      const auto want = item.at("tokens").get<std::vector<int32_t>>();
      std::vector<int32_t> got;
      const auto trace = traced(*spec, p, 48, &got);
      int same = 0, total = 0;
      count_draft_matches(trace, item.at("rounds"), &same, &total);
      check(same_tokens(got, want) && total > 0 && (backend == "cpu_ref" ? same == total : same * 10 >= total * 9),
            std::string(file) + " beside a GGUF model: the golden tokens; drafts equal to the reference's " +
                std::to_string(same) + " / " + std::to_string(total));
    }
    auto packed = engine(q8, backend, {.speculative = true, .drafter = "dspine", .drafter_files = {dir + "/" + file}});
    for (const auto& item : golden.at("cases")) {
      const auto p = item.at("prompt").get<std::vector<int32_t>>();
      for (bool sampling : {false, true}) {
        std::vector<int32_t> got;
        const auto rounds = traced(*packed, p, 32, &got, sampling);
        const bool drafted = std::any_of(rounds.begin(), rounds.end(), [](const auto& r) { return r.n_drafts > 0; });
        check(drafted && same_tokens(got, tokens_of(*plain, p, 32, sampling)),
              std::string(file) + " beside the quantized GGUF: it drafts, and plain decoding's tokens (" +
                  (sampling ? "seeded sampling" : "greedy") + ")");
      }
    }
  }
}

// A DFlash2 drafter in a file of its own (z-lab publishes them so), beside a model of either format.
// * tiny.flyx's drafter alone (tiny_draft.flyx, converted from z-lab's layout) beside the tiny Qwen3.5 as GGUF
//   (float32, no drafter): the golden tokens, and on the float64 backend the reference's drafts, round by round;
//   with the GGUF's MTP layer beside it, either drafter as asked.
// * The quantized GGUF without its MTP layer (a packed embedding and head, which the drafter reads): plain
//   decoding's tokens, greedy and sampled, with the drafter, with its copy that attends a sliding window of 8 and
//   with that copy attending causally within its block (RadixArk's Qwen4-35B-A3B drafter's); on another backend, from exact weights and binary16 inputs, nearly all of the float64 backend's drafts on the
//   same files.  (With 8-bit inputs, a group of 32 scaled by its largest, one float32 step can move the target's
//   features enough to turn a near tie among the drafts, and the walk through the block carries a turned draft
//   on to every later one.)
// * A drafter file is no model; a drafter made for another model is refused; a model takes one block drafter.
void dflash_file(const std::string& dir, const std::string& backend) {
  const std::string drafter = dir + "/tiny_draft.flyx", window = dir + "/tiny_draft_window.flyx";
  const std::string drafter_gguf = dir + "/tiny_draft.gguf", window_gguf = dir + "/tiny_draft_window.gguf";
  // The GGUF drafter in Q8_0, and with the block types mixed as a Q4_K_M file mixes them: its stacked q|k|v and its
  // context k|v are then runs of more than one type.
  const std::string drafter_q8 = dir + "/tiny_draft_q8.gguf", drafter_mixed = dir + "/tiny_draft_mixed.gguf";
  std::ifstream f(dir + "/golden.json");
  const json golden = json::parse(f);
  // The drafter file (.flyx), the directory z-lab publishes it as, and the arch="dflash" GGUF.
  for (const std::string& source : {drafter, dir + "/hf_draft_zlab", drafter_gguf}) {
    std::printf("  the drafter from %s\n", source.substr(dir.size() + 1).c_str());
    auto dflash = engine(dir + "/tiny_gguf.gguf", backend,
                         {.speculative = true, .drafter = "dflash2", .drafter_files = {source}});
    auto mtp = engine(dir + "/tiny_gguf.gguf", backend, {.speculative = true, .drafter_files = {drafter}});
    for (const auto& item : golden.at("cases")) {
      const auto p = item.at("prompt").get<std::vector<int32_t>>();
      const auto want = item.at("tokens").get<std::vector<int32_t>>();
      std::vector<int32_t> got;
      const auto trace = traced(*dflash, p, 48, &got);
      int same = 0, total = 0;
      count_draft_matches(trace, item.at("rounds"), &same, &total);
      check(same_tokens(got, want) && total > 0 && (backend != "cpu_ref" || same == total),
            "DFlash2 from a drafter file beside a GGUF model: the golden tokens; drafts equal to the reference's " +
                std::to_string(same) + " / " + std::to_string(total));
      check(same_tokens(tokens_of(*mtp, p, 48), want), "  the GGUF's MTP layer beside it, when asked for");
    }
  }
  const std::string q8 = dir + "/tiny_q8_target.gguf";
  auto plain = engine(q8, backend);
  for (const std::string& file : {drafter, window, dir + "/hf_draft_zlab", dir + "/hf_draft_window", drafter_gguf,
                                  window_gguf, drafter_q8, drafter_mixed, dir + "/tiny_draft_causal.flyx",
                                  dir + "/hf_draft_causal", dir + "/tiny_draft_causal.gguf"}) {
    const std::string which = std::string(file.find("causal") != std::string::npos ? "a causal DFlash2 drafter"
                                          : file.find("window") != std::string::npos ? "a DFlash2 drafter with a sliding window"
                                          : file.find("_q8") != std::string::npos  ? "a Q8_0 DFlash2 GGUF drafter"
                                          : file.find("_mixed") != std::string::npos
                                              ? "a DFlash2 GGUF drafter of mixed block types"
                                              : "a DFlash2 drafter") +
                              (file.find("/hf_") != std::string::npos ? " (its directory)"
                               : file.ends_with(".gguf")              ? " (GGUF)"
                                                                      : "");
    const Load drafted = {.speculative = true, .drafter = "dflash2", .drafter_files = {file}};
    Load in16 = drafted, exact = drafted;
    in16.activations = exact.activations = "exact";
    exact.options = "draft_weights=exact";
    auto spec = engine(q8, backend, drafted);
    auto ref = backend == "cpu_ref" ? nullptr : engine(q8, "cpu_ref", in16);
    auto spec_exact = backend == "cpu_ref" ? nullptr : engine(q8, backend, exact);
    for (const auto& item : golden.at("cases")) {
      const auto p = item.at("prompt").get<std::vector<int32_t>>();
      std::vector<int32_t> got;
      int accepted = 0;
      for (const auto& r : traced(*spec, p, 48, &got)) accepted += r.n_accepted;
      check(same_tokens(got, tokens_of(*plain, p, 48)),
            which + " beside the quantized GGUF: plain decoding's tokens (" + std::to_string(accepted) +
                " drafts accepted)");
      check(tokens_of(*plain, p, 32, true) == tokens_of(*spec, p, 32, true), "  and seeded sampling's");
      if (!ref) continue;
      std::vector<int32_t> ta, tb;
      const auto a = traced(*spec_exact, p, 48, &ta), b = traced(*ref, p, 48, &tb);
      int same = 0, total = 0;
      for (size_t i = 1; i < a.size() && i < b.size(); ++i)
        for (int j = 0; j < a[i].n_drafts && j < b[i].n_drafts; ++j, ++total) same += a[i].drafts[j] == b[i].drafts[j];
      check(ta == tb && total > 0 && same * 10 >= total * 9,
            "  from exact weights and binary16 inputs, the float64 backend's drafts on the same files: " +
                std::to_string(same) + " / " + std::to_string(total));
    }
  }
  // This test runs four times at once (ctest -j: fused, generic, PDL on and off) beside the golden tests, all on one
  // device: from here on an engine is given back before the next ones load, so that no more are alive at a time
  // than in the loop above.
  plain.reset();
  // The packed drafters beside a BF16 target (packed GGML weights inside DFlash2 when the target itself is
  // non-quantized), plus fusion=0 parity and draft_weights=nvfp4/q8 regressions on CUDA.
  {
    const auto p = golden.at("cases").at(0).at("prompt").get<std::vector<int32_t>>();
    const auto want = tokens_of(*engine(dir + "/tiny_gguf.gguf", backend), p, 32);
    for (const std::string& packed : {drafter_q8, drafter_mixed}) {
      const std::string which = packed.substr(dir.size() + 1);
      const Load drafted = {.speculative = true, .drafter = "dflash2", .drafter_files = {packed}};
      auto fused = engine(dir + "/tiny_gguf.gguf", backend, drafted);
      check(same_tokens(tokens_of(*fused, p, 32), want), which + " beside BF16 target: plain decoding's tokens");
      if (backend == "cpu_ref") continue;
      Load generic_load = drafted;
      generic_load.options = "fusion=0";
      auto generic = engine(dir + "/tiny_gguf.gguf", backend, generic_load);
      std::vector<int32_t> ta, tb;
      const auto a = traced(*fused, p, 32, &ta), b = traced(*generic, p, 32, &tb);
      bool same_drafts = ta == tb && a.size() == b.size();
      for (size_t i = 1; same_drafts && i < a.size(); ++i)
        same_drafts = a[i].n_drafts == b[i].n_drafts &&
                      std::equal(a[i].drafts, a[i].drafts + a[i].n_drafts, b[i].drafts);
      check(same_drafts, which + ": fused == generic (fusion=0) tokens and drafts");
      fused.reset();
      generic.reset();
      // A round's context step on the rows kept beside its drafting (context_beside=1, kept_context_rows on the side
      // stream) and ahead of it: the same tokens and drafts.
      Load beside_load = drafted, ahead_load = drafted;
      beside_load.options = "context_beside=1";
      ahead_load.options = "context_beside=0";
      auto beside = engine(dir + "/tiny_gguf.gguf", backend, beside_load);
      auto ahead = engine(dir + "/tiny_gguf.gguf", backend, ahead_load);
      std::vector<int32_t> tc, td;
      const auto c = traced(*beside, p, 32, &tc), d = traced(*ahead, p, 32, &td);
      bool same_beside = same_tokens(tc, want) && tc == td && c.size() == d.size();
      for (size_t i = 1; same_beside && i < c.size(); ++i)
        same_beside = c[i].n_drafts == d[i].n_drafts &&
                      std::equal(c[i].drafts, c[i].drafts + c[i].n_drafts, d[i].drafts);
      check(same_beside, which + ": the context step beside the drafting == ahead of it, tokens and drafts");
      beside.reset();
      ahead.reset();
      // Streaming GGML->NVFP4 conversion on Q8_0 and mixed Q4_0+Q8_0 stacks (where attn.v is shared across
      // layer w_qkv and context ctx): must never release shared WeightLoader::packs_ entries and must preserve output.
      Load fp4_load = drafted;
      fp4_load.prefill_chunk = 64;
      fp4_load.options = "draft_weights=nvfp4";
      auto fp4 = engine(dir + "/tiny_gguf.gguf", backend, fp4_load);
      Load fp4_gen = fp4_load;
      fp4_gen.options = "draft_weights=nvfp4,fusion=0";
      auto fp4_g = engine(dir + "/tiny_gguf.gguf", backend, fp4_gen);
      std::vector<int32_t> tfa, tfb;
      const auto fa = traced(*fp4, p, 32, &tfa), fb = traced(*fp4_g, p, 32, &tfb);
      bool same_fp4 = same_tokens(tfa, want) && tfa == tfb && fa.size() == fb.size();
      for (size_t i = 1; same_fp4 && i < fa.size(); ++i)
        same_fp4 = fa[i].n_drafts == fb[i].n_drafts &&
                   std::equal(fa[i].drafts, fa[i].drafts + fa[i].n_drafts, fb[i].drafts);
      check(same_fp4, which + " draft_weights=nvfp4: exact target tokens and fused == generic drafts");
    }
    // On-the-fly Q8_0 drafter weights beside a BF16 target (desc has no FLYX_ACT_Q8 weights) with >16-row prefill:
    // exercises RowNeeds::q8 propagation from bound drafter blocks so q8_parts/round_parts scratch is allocated.
    if (backend != "cpu_ref") {
      std::vector<int32_t> long_p = p;
      while (long_p.size() < 48) long_p.insert(long_p.end(), p.begin(), p.end());
      long_p.resize(48);
      const auto want_long = tokens_of(*engine(dir + "/tiny_gguf.gguf", backend, {.prefill_chunk = 64}), long_p, 24);
      auto bf16_q8_draft = engine(dir + "/tiny_gguf.gguf", backend,
                                  {.speculative = true,
                                   .prefill_chunk = 64,
                                   .drafter = "dflash2",
                                   .drafter_files = {drafter},
                                   .options = "draft_weights=q8"});
      check(same_tokens(tokens_of(*bf16_q8_draft, long_p, 24), want_long),
            "BF16 target + DFlash2 draft_weights=q8 with >16-row prefill: plain decoding's tokens");
    }
    // The sliding-window drafter's context cache as a ring of slots (dflash_ring), and the MTP layer's (mtp_ring).
    if (backend != "cpu_ref") dflash_ring(dir, backend, p);
    if (backend != "cpu_ref") mtp_ring(dir, backend, p);
  }
  // The dense targets with a DFlash2 GGUF drafter made for them: Qwen3 (GGUF, its Q8_0 copy and .flyx) and Llama
  // (plain and with its own adapters, a V-LoRA).  The Q8_0 copy's head is one the CUDA backend holds as planes
  // (head_screen=1), whose rounds with drafts of up to 8 rows screen it where the request chooses greedily: with the
  // head as the file lays it out, the same tokens, and one graph a round for greedy and sampled requests.
  {
    struct Dense {
      const char* model;
      const char* drafter;
    };
    const std::vector<int32_t> prompt = {12, 37, 81, 104};
    for (const Dense& t : {Dense{"tiny_qwen3_gguf.gguf", "tiny_qwen3_draft.gguf"},
                           Dense{"tiny_qwen3_q8.gguf", "tiny_qwen3_draft.gguf"},
                           Dense{"tiny_qwen3.flyx", "tiny_qwen3_draft.gguf"},
                           Dense{"tiny_llama.flyx", "tiny_llama_draft.gguf"},
                           Dense{"tiny_llama_lora.flyx", "tiny_llama_draft.gguf"}}) {
      const std::string model = dir + "/" + t.model;
      auto plain_dense = engine(model, backend);
      const auto want_g = tokens_of(*plain_dense, prompt, 32, false);
      const auto want_s = tokens_of(*plain_dense, prompt, 24, true);
      const bool planes = backend == "cuda" && std::string(t.model) == "tiny_qwen3_q8.gguf";
      const auto want_u = planes ? tokens_of(*plain_dense, prompt, 24, kSeededPlain) : std::vector<int32_t>{};
      plain_dense.reset();
      if (planes) {
        auto file_layout = engine(model, backend, {.options = "head_screen=0"});
        check(same_tokens(tokens_of(*file_layout, prompt, 32, false), want_g) &&
                  tokens_of(*file_layout, prompt, 24, true) == want_s &&
                  tokens_of(*file_layout, prompt, 24, kSeededPlain) == want_u,
              std::string(t.model) + ", head_screen=0: the tokens of the engine's own, greedy and seeded");
        auto drafted = engine(model, backend, {.speculative = true, .drafter = "dflash2",
                                               .drafter_files = {dir + "/" + t.drafter}, .options = "head_screen=0"});
        check(same_tokens(tokens_of(*drafted, prompt, 32, false), want_g),
              std::string(t.model) + " + DFlash2 GGUF, head_screen=0: greedy matches plain");
        drafted.reset();
        // Rounds of 8 rows, which the screen takes (kHeadScreenRows); the reference's 16 below take the GEMM.
        auto screened = engine(model, backend,
                               {.speculative = true, .drafter = "dflash2", .drafter_files = {dir + "/" + t.drafter},
                                .options = "head_screen=1", .width = 7});
        check(same_tokens(tokens_of(*screened, prompt, 32, false), want_g) &&
                  tokens_of(*screened, prompt, 24, true) == want_s &&
                  tokens_of(*screened, prompt, 24, kSeededPlain) == want_u,
              std::string(t.model) + " + DFlash2 GGUF, head_screen=1, --width 7 (rounds the screen takes): plain "
                                     "decoding's tokens, greedy and seeded with penalties and without");
        // Greedy and sampled requests run the same round graphs: a sampled one captures no more than a greedy one
        // in a session that took its rounds' graphs ahead (which it takes as a greedy request's).
        const uint64_t greedy_new = captured_in_request(*screened, prompt, 24, SamplingParams{});
        const uint64_t sampled_new = captured_in_request(*screened, prompt, 24, kSeededPlain);
        check(sampled_new <= greedy_new,
              std::string(t.model) + " + DFlash2 GGUF, head_screen=1, --width 7: round graphs captured in a request "
                                     "after seq_commit, greedy " + std::to_string(greedy_new) + ", sampled " +
                  std::to_string(sampled_new));
      }
      auto spec_dense = engine(model, backend,
                               {.speculative = true, .drafter = "dflash2", .drafter_files = {dir + "/" + t.drafter}});
      std::vector<int32_t> got_g;
      int total_drafts = 0;
      for (const auto& r : traced(*spec_dense, prompt, 32, &got_g)) total_drafts += r.n_drafts;
      check(same_tokens(got_g, want_g) && total_drafts > 0,
            std::string(t.model) + " + DFlash2 GGUF: greedy matches plain (" + std::to_string(total_drafts) +
                " drafts)");
      check(tokens_of(*spec_dense, prompt, 24, true) == want_s,
            std::string(t.model) + " + DFlash2 GGUF: seeded sampling matches plain");
      spec_dense.reset();
      // The width chosen every round: DFlash2's trees beside its chains by default on these attention-only targets
      // (Model::draft_trees_by_default; the reference backend has no tree rounds and drafts its chains); and with
      // --width 11 --draft-trees a tree of 11 drafts in its chain's place. Plain decoding's tokens, greedy and seeded.
      auto trees_of = [](const Engine& e) {
        int n = 0;
        for (size_t i = 0; i < e.widths().size(); ++i) n += e.round_trees()[i] && e.widths()[i] > 0;
        return n;
      };
      const std::string drafter_file = dir + "/" + t.drafter;
      auto chosen = engine(model, backend,
                           {.speculative = true, .drafter = "dflash2", .drafter_files = {drafter_file}, .width = -1});
      const bool by_default = chosen->model().draft_trees_by_default() && chosen->options().draft_trees;
      check(by_default && (backend == "cpu_ref" || trees_of(*chosen) > 0) &&
                same_tokens(tokens_of(*chosen, prompt, 32, false), want_g) &&
                tokens_of(*chosen, prompt, 24, true) == want_s,
            std::string(t.model) + " + DFlash2 GGUF, width chosen every round: trees by default (" +
                std::to_string(trees_of(*chosen)) + " tree rounds), plain decoding's tokens, greedy and seeded");
      chosen.reset();
      auto tree = engine(model, backend,
                         {.speculative = true, .drafter = "dflash2", .drafter_files = {drafter_file}, .width = 11,
                          .draft_trees = true});
      bool one_tree = backend == "cpu_ref" || trees_of(*tree) == 1;
      for (size_t i = 0; i < tree->widths().size(); ++i)
        one_tree = one_tree && (tree->widths()[i] == 0 || tree->widths()[i] == 11);
      check(one_tree && same_tokens(tokens_of(*tree, prompt, 32, false), want_g) &&
                tokens_of(*tree, prompt, 24, true) == want_s,
            std::string(t.model) + " + DFlash2 GGUF, --width 11 --draft-trees: " +
                (backend == "cpu_ref" ? "its chain of 11 (no tree rounds here)" : "a tree of 11 drafts") +
                ", plain decoding's tokens, greedy and seeded");
    }
  }
  {  // The drafters a model holds unless one is named (models/model.h: choose_drafters).  Where the load searches
     // setups, --auto keeps a block drafter beside the MTP layer only where the rounds of both were measured on the
     // model (plan::SetupSearch), never on these tiny ones: the MTP layer drafts alone there.
    auto own = engine(dir + "/tiny.flyx", backend, {.speculative = true, .drafter = ""});
    auto all = engine(dir + "/tiny.flyx", backend, {.speculative = true, .drafter = "all"});
    auto beside = engine(dir + "/tiny_gguf.gguf", backend, {.speculative = true, .drafter = "", .drafter_files = {drafter}});
    const std::string a = own->drafter(), b = all->drafter(), c = beside->drafter();
    const bool weighed = beside->unified_manifest_load();
    check(a == "mtp" && b == "mtp+dflash2" && c == (weighed ? "mtp" : "mtp+dflash2"),
          "the drafters held unless named: the model file's MTP layer of its two (" + a + "), all (" + b +
              "), and with a drafter file beside it, " +
              (weighed ? "the MTP layer alone, their rounds not measured (" : "its drafter too (") + c + ")");
    // --auto's setups without the block drafters nobody named: the MTP layer drafts alone.
    ModelFile both;
    std::string err;
    std::unique_ptr<interfaces::Model> without;
    if (both.open(dir + "/tiny_gguf.gguf", &err) && both.add(drafter, &err, {}, ModelFile::CompanionRole::Drafter))
      without = interfaces::open_model(both, {.drafter = "", .block_drafters = false}, &err);
    const std::string held = without ? std::string(without->drafter()) : err;
    check(held == "mtp", "without its block drafters, the MTP layer alone (" + held + ")");
    // And without the MTP layer beside them: the model opened as naming its block drafter opens it.
    std::unique_ptr<interfaces::Model> alone;
    if (without) alone = interfaces::open_model(both, {.drafter = "dflash2"}, &err);
    const std::string blocks = alone ? std::string(alone->drafter()) : err;
    check(blocks == "dflash2", "without the MTP layer, the block drafter alone (" + blocks + ")");
  }
  std::string why = refusal(drafter, backend, {});
  check(why.find("a drafter alone, not a model") != std::string::npos, "a drafter file alone is no model (" + why + ")");
  why = refusal(drafter_gguf, backend, {});
  check(why.find("a drafter alone, not a model") != std::string::npos,
        "a DFlash2 GGUF alone is no model (" + why + ")");
  why = refusal(dir + "/tiny_w4a4.flyx", backend, {.speculative = true, .drafter = "dflash2", .drafter_files = {drafter}});
  check(why.find("another model") != std::string::npos,
        "a drafter made for another model (twice as wide) is refused (" + why + ")");
  why = refusal(dir + "/tiny_gguf.gguf", backend,
                {.speculative = true, .drafter = "dflash2", .drafter_files = {drafter, window}});
  check(why.find("block drafter already") != std::string::npos, "a model takes one block drafter (" + why + ")");
}

// NVFP4 weights with NVFP4 inputs in passes of more than 16 rows against the float64 backend, which rounds the same
// inputs the same way in passes of the same rows: so the reference prefills in the same passes as the backend.  A
// pass of 64 rows rounds its inputs to 4 bits, and one step upstream (a float32 norm against a float64 one) can move
// a value across a rounding boundary: where the reference's two best tokens nearly tie the backend may pick the other,
// so the reply is compared teacher forced, as the packed types are.
void nvfp4_inputs(const std::string& dir, const std::string& backend) {
  const std::string path = dir + "/tiny_w4a4.flyx";
  if (!fp4_inputs_here(path, backend, "NVFP4 inputs").empty()) {  // what this checks needs FP4 tensor cores
    // Asked for by name where the device cannot compute them: refused at open, not bf16 inputs instead.
    for (const char* asked : {"nvfp4/bf16", "nvfp4"}) {
      const std::string why = refusal(dir + "/tiny_w4a4_a16.flyx", backend, {.activations = asked});
      check(why.find("cannot compute") != std::string::npos,
            "NVFP4 inputs asked for as " + std::string(asked) + " without FP4 tensor cores: refused (" + why + ")");
    }
    return;
  }
  std::vector<int32_t> prompt;
  for (int i = 0; i < 80; ++i) prompt.push_back((7 * i + 20) % 700);
  for (int chunk : {16, 64}) {
    const auto want = tokens_of(*engine(path, "cpu_ref", {.prefill_chunk = chunk}), prompt, 32);
    const int agree = forced_agreement(*engine(path, backend, {.prefill_chunk = chunk}), prompt, want);
    check(agree >= 30, "NVFP4 inputs: teacher forced, the float64 backend's tokens at " + std::to_string(agree) +
                           " of 32 places, prefill in passes of up to " + std::to_string(chunk) + " rows");
  }
  auto plain = engine(path, backend, {.prefill_chunk = 64});
  {  // the generic regions (fusion=0, gate 2) keep the fused path's bf16 rows: the same state, bit for bit, also
     // with rows of float32 embeddings injected (prefill_ex), which the fused path stores in bf16
    auto generic = engine(path, backend, {.prefill_chunk = 64, .options = "fusion=0"});
    const std::vector<int32_t> pass(prompt.begin(), prompt.begin() + 64), at = {3, 4, 5, 6};
    std::vector<float> embeds(at.size() * size_t(plain->model().desc().hidden));
    for (size_t i = 0; i < embeds.size(); ++i) embeds[i] = float(0.3 * std::sin(0.7 * double(i) + 0.1));
    check(pass_state(*generic, pass) == pass_state(*plain, pass),
          "NVFP4 inputs, a pass of 64 rows: fusion=0 leaves the fused path's state, bit for bit");
    check(pass_state(*generic, pass, at, embeds) == pass_state(*plain, pass, at, embeds),
          "  with 4 rows of float32 embeddings injected: the fused path's state");
    // Injected rows are stored as the residual is, in bf16: their bf16 values leave the same state, here and on the
    // float64 backend, which keeps the residual so in such a pass.
    std::vector<float> rounded(embeds.size());
    for (size_t i = 0; i < embeds.size(); ++i) rounded[i] = float(ops::round_bf16(embeds[i]));
    auto reference = engine(path, "cpu_ref", {.prefill_chunk = 64});
    for (Engine* e : {plain.get(), reference.get()})
      check(pass_state(*e, pass, at, embeds) == pass_state(*e, pass, at, rounded),
            "  " + e->backend_name() + ": the embeddings' bf16 values leave the same state (bf16 residual rows)");
  }
  auto spec = engine(path, backend, {.speculative = true, .prefill_chunk = 64});
  check(tokens_of(*plain, prompt, 32) == tokens_of(*spec, prompt, 32), "NVFP4 inputs: the MTP drafter changes nothing");
  // A file of the same weights that says bf16 inputs: NVFP4 ones by default on FP4 tensor cores (whatever the file
  // says), and asked for by name (--activations nvfp4/bf16, or nvfp4 alone), the tokens of the file that says NVFP4,
  // greedy and sampled; any other word (bf16, exact) gives bf16 inputs, that file's tokens with --activations exact.
  const std::string a16 = dir + "/tiny_w4a4_a16.flyx";
  auto asked = engine(a16, backend, {.prefill_chunk = 64, .activations = "nvfp4/bf16"});
  auto asked_bare = engine(a16, backend, {.prefill_chunk = 64, .activations = "nvfp4"});
  auto as_said = engine(a16, backend, {.prefill_chunk = 64});
  auto bf16_asked = engine(a16, backend, {.prefill_chunk = 64, .activations = "bf16"});
  auto exact = engine(path, backend, {.prefill_chunk = 64, .activations = "exact"});
  auto exact_a16 = engine(a16, backend, {.prefill_chunk = 64, .activations = "exact"});
  for (bool sampling : {false, true}) {
    const std::string how = sampling ? "sampled" : "greedy";
    const std::vector<int32_t> said_nvfp4 = tokens_of(*plain, prompt, 32, sampling);
    const std::vector<int32_t> bf16_inputs = tokens_of(*exact, prompt, 32, sampling);
    check(tokens_of(*asked, prompt, 32, sampling) == said_nvfp4,
          "NVFP4 inputs asked for in a file that says bf16: the tokens of the file that says NVFP4 (" + how + ")");
    check(tokens_of(*asked_bare, prompt, 32, sampling) == said_nvfp4,
          "  asked for as nvfp4 alone: the same tokens (" + how + ")");
    check(tokens_of(*as_said, prompt, 32, sampling) == said_nvfp4,
          "  not asked for: the same tokens, NVFP4 inputs by default on FP4 tensor cores (" + how + ")");
    check(tokens_of(*bf16_asked, prompt, 32, sampling) == bf16_inputs &&
              tokens_of(*exact_a16, prompt, 32, sampling) == bf16_inputs,
          "  --activations bf16 or exact: bf16 inputs, the tokens of the file that says NVFP4 with exact (" + how + ")");
  }
  // 64-wide NVFP4 weights beside 128-wide ones (the tiny Qwen3.5: its attention's out projection and its MLP's down
  // 128 wide): by default NVFP4 inputs for the 128-wide ones alone (the W4A4 kernels' tile of K is 128), the float64
  // backend's tokens teacher forced; asked for by name, refused (the 64-wide ones cannot take them here). A model
  // without NVFP4 weights gives what it gives without the word.
  const std::string narrow = dir + "/tiny_nvfp4.flyx";
  for (int chunk : {16, 64}) {
    const auto want = tokens_of(*engine(narrow, "cpu_ref", {.prefill_chunk = chunk}), prompt, 32);
    const int agree = forced_agreement(*engine(narrow, backend, {.prefill_chunk = chunk}), prompt, want);
    check(agree >= 30, "NVFP4 inputs by K (64-wide beside 128-wide matrices): teacher forced, the float64 backend's "
                       "tokens at " + std::to_string(agree) + " of 32 places, prefill in passes of up to " +
                       std::to_string(chunk) + " rows");
  }
  const std::string why = refusal(narrow, backend, {.activations = "nvfp4/bf16"});
  check(why.find("a multiple of 128") != std::string::npos,
        "NVFP4 inputs asked for with K = 64: refused (" + why + ")");
  const std::vector<int32_t> short_prompt(prompt.begin(), prompt.begin() + 40);
  auto no_nvfp4 = engine(dir + "/tiny.flyx", backend, {.prefill_chunk = 64, .activations = "nvfp4/bf16"});
  check(tokens_of(*no_nvfp4, short_prompt, 16) ==
            tokens_of(*engine(dir + "/tiny.flyx", backend, {.prefill_chunk = 64}), short_prompt, 16),
        "NVFP4 inputs asked for without NVFP4 weights: the tokens without the word");
  // PREFILL/DECODE: NVFP4 rounds are no mode of its (refused, naming the modes)
  const std::string rounds = refusal(path, backend, {.activations = "nvfp4/nvfp4"});
  check(rounds.find("nvfp4/bf16") != std::string::npos,
        "--activations nvfp4/nvfp4 (NVFP4 rounds too): refused (" + rounds + ")");
}
void split_shards(const std::string& dir, const std::string& backend) {
  auto single = engine(dir + "/tiny_gguf.gguf", backend);
  auto split_plain = engine(dir + "/tiny_split-00001-of-00003.gguf", backend);
  auto split_spec = engine(dir + "/tiny_split-00001-of-00003.gguf", backend, {.speculative = true});
  std::ifstream f(dir + "/golden.json");
  const auto g = json::parse(f);
  const auto prompt = g.at("cases").at(0).at("prompt").get<std::vector<int32_t>>();
  const auto want = tokens_of(*single, prompt, 24);
  check(same_tokens(tokens_of(*split_plain, prompt, 24), want),
        "3-shard split GGUF gives the single GGUF's tokens (plain)");
  check(same_tokens(tokens_of(*split_spec, prompt, 24), want),
        "3-shard split GGUF gives the single GGUF's tokens (MTP)");
  auto qsingle = engine(dir + "/tiny_q8.gguf", backend);
  auto qsplit = engine(dir + "/tiny_q8_split-00001-of-00002.gguf", backend);
  check(same_tokens(tokens_of(*qsplit, prompt, 24), tokens_of(*qsingle, prompt, 24)),
        "2-shard quantized split GGUF gives the single quantized GGUF's tokens");
}

// Packed block weights beside a PEFT LoRA adapter (--lora: peft_quant/, on some of the linears) against the float64
// backend on the same file and adapter, as packed() holds them alone: the adapters' GEMMs read the float32 rows the
// block GEMMs round to 8 bits (backends/cuda/regions/layers.cpp attn_layer).  The adapter changes the tokens.
void packed_lora(const std::string& dir, const std::string& backend) {
  std::vector<int32_t> prompt;
  for (int i = 0; i < 80; ++i) prompt.push_back(i + 20);
  const Load adapted{.lora_file = dir + "/peft_quant"};
  for (const char* kind : {"Q8_0", "Q4_K", "Q6_K", "IQ4_XS"}) {
    const std::string path = dir + "/quant_" + kind + ".gguf";
    const auto want = tokens_of(*engine(path, "cpu_ref", adapted), prompt, 32);
    check(want != tokens_of(*engine(path, "cpu_ref"), prompt, 32),
          std::string(kind) + " with a LoRA adapter: the float64 backend's tokens are not the plain model's");
    for (int chunk : {16, 64}) {
      Load how = adapted;
      how.prefill_chunk = chunk;
      const int agree = forced_agreement(*engine(path, backend, how), prompt, want);
      check(agree >= 30, std::string(kind) + " with a LoRA adapter: teacher forced, the float64 backend's tokens at " +
                             std::to_string(agree) + " of 32 places, prefill in passes of up to " +
                             std::to_string(chunk) + " rows");
    }
  }
}

}  // namespace

// The 27B's GGUF quantizations other than unsloth's, on the tiny model (make_gguf.py tier_mixes): a gated delta
// net's two gate projections in another format than its other in-projections (GSQ-RCO's BF16 beside blocks,
// cdiamond's NVFP4 beside Q5_K, waseigo's BF16 beside NVFP4), NVFP4 and F8_E4M3 matrices whose per-tensor scales
// (NAME.scale) hold them 64 and 512 times smaller, and PrismML's Hadamard-rotated basis, refused.
void tier_mixes(const std::string& dir, const std::string& backend) {
  std::ifstream f(dir + "/golden.json");
  const json golden = json::parse(f);
  const auto prompt = golden.at("cases")[0].at("prompt").get<std::vector<int32_t>>();
  // The model's own tokens (its float32 weights): read without their scales the matrices are far off them.
  const auto model = tokens_of(*engine(dir + "/tiny_gguf.gguf", "cpu_ref"), prompt, 32);
  for (const char* name : {"tiny_gates_bf16", "tiny_gates_nvfp4", "tiny_nvfp4_gates_bf16", "tiny_fp8"}) {
    const std::string path = dir + "/" + name + ".gguf";
    const std::string act = fp4_inputs_here(path, backend, name);
    auto ref = engine(path, "cpu_ref", {.activations = act});
    const int near = forced_agreement(*ref, prompt, model);  // 27 to 29 (unscaled: 0)
    check(near >= 24, std::string(name) + ": teacher forced, the float32 model's tokens at " + std::to_string(near) +
                          " of 32 places");
    // The gates quantized into their stack's format, by both backends alike (cpu_ref as lin_stack): teacher forced as
    // the quantization cases above, where an 8-bit group's rounding may part near ties.
    const auto want = tokens_of(*ref, prompt, 32);
    for (int chunk : {16, 64}) {
      const int agree =
          forced_agreement(*engine(path, backend, {.prefill_chunk = chunk, .activations = act}), prompt, want);
      check(agree >= 30, std::string(name) + ": teacher forced, the float64 backend's tokens at " +
                             std::to_string(agree) + " of 32 places, prefill in passes of up to " +
                             std::to_string(chunk) + " rows");
    }
  }
  const std::string why = refusal(dir + "/tiny_hadamard.gguf", backend, {});
  check(why.find("Hadamard-rotated basis") != std::string::npos, "PrismML's Hadamard-rotated weights refused: " + why);
  const std::string mtp = refusal(dir + "/tiny_q8_target.gguf", backend,
                                  {.speculative = true, .drafter_files = {dir + "/tiny_mtp_hadamard.gguf"}});
  check(mtp.find("companion 1") != std::string::npos && mtp.find("Hadamard-rotated basis") != std::string::npos,
        "a Hadamard-rotated MTP file beside a plain model refused, the file named: " + mtp);
  const std::string nan = refusal(dir + "/tiny_fp8_nan_scale.gguf", backend, {});
  check(nan.find("not a positive finite number") != std::string::npos, "a NaN NAME.scale refused: " + nan);
}

// A prefill chunk of the backend's pass limit -- the opened model's reported
// flyx_backend_abilities::prefill_launch_rows, the widest pass-by-pass pass lower() takes -- loads and one past it is
// refused at load, the message naming the limit; a backend reporting no finite limit (the cpu_ref fallback's
// sentinel) has nothing to check.
void prefill_chunk_range(const std::string& dir, const std::string& backend) {
  const std::string path = dir + "/tiny_gguf.gguf";
  std::string why;
  auto opened = engine(path, backend, {.prefill_chunk = 16, .max_ctx = 1024}, &why);
  if (!opened) return check(false, "load tiny_gguf for its prefill launch limit: " + why);
  flyx_backend_abilities abilities{};
  if (flyx_backend_query_abilities(opened->api(), opened->bmodel(), &abilities) != 0)
    return check(false, "query backend abilities for the prefill launch limit");
  const int cap = abilities.prefill_launch_rows;
  if (cap <= 0 || cap >= INT32_MAX - FLYX_MAX_ROWS) return;
  opened.reset();
  const bool most = engine(path, backend, {.prefill_chunk = cap, .max_ctx = 1024}, &why) != nullptr;
  const std::string loaded = why;
  const bool past = !engine(path, backend, {.prefill_chunk = cap + 1, .max_ctx = 1024}, &why) &&
                    why.find(std::to_string(cap)) != std::string::npos &&
                    why.find("--prefill-chunk") != std::string::npos;
  check(most && past, "--prefill-chunk " + std::to_string(cap) + " (the backend's pass limit) loads" +
                          (most ? std::string() : " (" + loaded + ")") + ", " + std::to_string(cap + 1) +
                          " refused at load (" + why + ")");
}

// The greedy tokens a fresh session of e gives after `prompt`, the rows `at` taking `embeds` in place of their tokens'
// embeddings (an image's rows).
std::vector<int32_t> tokens_with_rows(Engine& e, const std::vector<int32_t>& prompt, const std::vector<int32_t>& at,
                                      const std::vector<float>& embeds, int n) {
  Session s(&e);
  std::string error;
  if (!s.init(&error)) throw std::runtime_error(error);
  GenerateRequest request;
  request.prompt = prompt;
  request.prompt_embed_rows = at;
  request.prompt_embeds = embeds;
  request.max_new_tokens = n;
  request.ignore_eos = true;
  GenerateResult result;
  std::vector<int32_t> tokens;
  if (generate(s, request,
               [&](std::string_view, const int32_t* ids, int count) {
                 tokens.insert(tokens.end(), ids, ids + count);
                 return true;
               },
               &result, &error) != 0)
    throw std::runtime_error(error);
  return tokens;
}

// An image file as the request path reads it.
std::shared_ptr<interfaces::ImageInput> image_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  auto image = std::make_shared<interfaces::ImageInput>();
  std::string why;
  if (bytes.empty() || !vision::make_image_from_bytes(std::move(bytes), "image/x-portable-pixmap", "", image.get(), &why))
    throw std::runtime_error(path + ": " + why);
  return image;
}

// Muse Glimmer 1.5 (tiny_muse_glimmer.gguf, tests/core/modelfile/tiny_muse_glimmer.py): sliding windows of 8 beside a
// full layer without rotary, q and k RMS-normed without a weight and q then scaled (the file's q norm weight), the
// attention's output gated by the sigmoid of a projection of the layer's normed input, centered norms before and after
// attention and the MLP, a weightless norm on the embedding, the head's logits scaled and softcapped; q's and k's rows
// in ggml's interleaved rotary order.  With exact inputs transformers' tokens on every golden case, prefill in passes
// of up to 16 and 64 rows.  A raw prompt and a chat each begin with one <|begin_of_text|> (the file's add_bos_token;
// its template writes the token itself).  Its default 8-bit inputs: prompt lookup's rounds and a DFlash2 drafter's
// (tiny_muse_glimmer_draft.gguf, random weights) give plain decoding's tokens, greedy and seeded; two sessions whose
// rounds are launched together each their own, past the window's ring; golden()'s sequence in one session a fresh
// session's; on CUDA the unfused kernels the fused ones' and, teacher forced, the float64 backend's next token at all
// but at most three of 24 places with exact inputs, six with 8-bit ones.
void muse_glimmer(const std::string& dir, const std::string& backend) {
  const std::string path = dir + "/tiny_muse_glimmer.gguf";
  std::ifstream f(dir + "/golden_muse_glimmer.json");
  const json golden = json::parse(f);
  auto exact = engine(path, backend, {.activations = "exact"});
  auto exact_long = engine(path, backend, {.prefill_chunk = 64, .activations = "exact"});
  shared_preamble(*exact_long, golden.at("cases").at(0).at("prompt").get<std::vector<int32_t>>(), 160,
                  "tiny muse_glimmer, passes of up to 64 rows");
  for (const auto& item : golden.at("cases")) {
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    const auto want = item.at("tokens").get<std::vector<int32_t>>();
    check(same_tokens(tokens_of(*exact, p, int(want.size())), want), "tiny muse_glimmer: transformers' tokens");
    check(same_tokens(tokens_of(*exact_long, p, int(want.size())), want),
          "tiny muse_glimmer: transformers' tokens, prefill in passes of up to 64 rows");
  }
  auto plain = engine(path, backend), lookup = engine(path, backend, {.speculative = true, .drafter = "none",
                                                                      .lookup = true});
  {
    auto def = engine(path, backend, {.kv = FLYX_KV_DEFAULT});
    check(def->model().default_kv_format() == kv_storage::KvFormat::nvfp4 && def->options().kv == FLYX_KV_NVFP4,
          "tiny muse_glimmer: default K/V cache resolves to NVFP4");
    const auto p0 = golden.at("cases").at(0).at("prompt").get<std::vector<int32_t>>();
    check(tokens_of(*def, p0, 8).size() == 8, "tiny muse_glimmer: default NVFP4 K/V decodes");
    if (backend == "cpu_ref") {
      // Verify default cascade nvfp4 -> fp8 -> binary16 and explicit --kv nvfp4 refusal on CPU without a GPU.
      static const flyx_backend_api* s_host = nullptr;
      static flyx_backend_api s_probe{};
      static int s_opens = 0, s_refuse_mask = 0;
      std::unique_ptr<os::DynLib> lib;
      flyx_device_info dev{};
      EngineOptions bo;
      bo.backend = "cpu_ref";
      std::string berr;
      if (open_backend(bo, &lib, &s_host, &dev, &berr)) {
        s_probe = *s_host;
        s_probe.name = "muse-kv-probe";
        s_probe.open = [](const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
          ++s_opens;
          const int fmt = opts ? opts->kv_format : 0;
          if ((s_refuse_mask & (1 << fmt)) != 0) return -1;
          return s_host->open(desc, opts, out);
        };
        s_probe.last_error = []() { return "injected scaled K/V refusal"; };
        register_builtin_backend("muse-kv-probe", []() -> const flyx_backend_api* { return &s_probe; });
        s_opens = 0;
        s_refuse_mask = 1 << int(kv_storage::KvFormat::nvfp4);
        auto to_fp8 = engine(path, "muse-kv-probe", {.kv = FLYX_KV_DEFAULT});
        check(to_fp8->options().kv == FLYX_KV_FP8 && s_opens == 2,
              "tiny muse_glimmer: default K/V cascades nvfp4 -> fp8 on plain refusal (2 opens)");
        s_opens = 0;
        s_refuse_mask = (1 << int(kv_storage::KvFormat::nvfp4)) | (1 << int(kv_storage::KvFormat::fp8));
        auto to_f16 = engine(path, "muse-kv-probe", {.kv = FLYX_KV_DEFAULT});
        check(to_f16->options().kv == FLYX_KV_16 && s_opens == 3,
              "tiny muse_glimmer: default K/V cascades nvfp4 -> fp8 -> binary16 on plain refusal (3 opens)");
        s_opens = 0;
        std::string refused;
        auto expl = engine(path, "muse-kv-probe", {.kv = FLYX_KV_NVFP4}, &refused);
        check(!expl && s_opens == 1 && refused.find("injected scaled K/V refusal") != std::string::npos,
              "tiny muse_glimmer: explicit --kv nvfp4 refuses in 1 open with no cascade");
      } else {
        check(false, "tiny muse_glimmer: open cpu_ref for cascade probe: " + berr);
      }
    } else {
      // On CUDA, attention=head refuses both NVFP4 and FP8: default cascades cleanly to binary16, while explicit
      // --kv nvfp4 refuses immediately.
      auto head_def = engine(path, backend, {.options = "attention=head", .kv = FLYX_KV_DEFAULT});
      check(head_def->options().kv == FLYX_KV_16,
            "tiny muse_glimmer: default K/V with attention=head cascades cleanly to binary16");
      std::string head_err;
      auto head_nvfp4 = engine(path, backend, {.options = "attention=head", .kv = FLYX_KV_NVFP4}, &head_err);
      check(!head_nvfp4 && head_err.find("attention=head") != std::string::npos,
            "tiny muse_glimmer: explicit --kv nvfp4 with attention=head is refused: " + head_err);
    }
  }
  auto drafted = engine(path, backend, {.speculative = true, .drafter = "dflash2",
                                        .drafter_files = {dir + "/tiny_muse_glimmer_draft.gguf"}});
  {
    const int32_t bos = plain->tokenizer().added_id("<|begin_of_text|>");
    const auto raw = plain->tokenizer().encode_prompt("the weather");
    Request request;
    request.messages.push_back(ChatMessage{.role = "user", .content = "the weather"});
    Session session(plain.get());
    RenderedChat rendered;
    PreparedRequest prepared;
    std::string why;
    if (!session.init(&why) || !render_request(plain->chat(), plain->tokenizer(), request, &rendered, &why) ||
        !prepare_request(*plain, session, request, rendered, &prepared, &why))
      throw std::runtime_error("tiny muse_glimmer: a chat: " + why);
    const auto& chat = prepared.gen.prompt;
    check(bos >= 0 && raw.size() > 1 && raw[0] == bos && raw[1] != bos && chat.size() > 1 && chat[0] == bos &&
              chat[1] != bos,
          "tiny muse_glimmer: a raw prompt and a chat each begin with one <|begin_of_text|>");
  }
  std::unique_ptr<Engine> unfused, ref, ref_exact;
  if (backend != "cpu_ref") {
    unfused = engine(path, backend, {.options = "fusion=0"});
    ref = engine(path, "cpu_ref");
    ref_exact = engine(path, "cpu_ref", {.activations = "exact"});
  }
  for (const auto& item : golden.at("cases")) {
    auto p = item.at("prompt").get<std::vector<int32_t>>();
    const size_t n = p.size();
    for (size_t i = 0; i < 2 * n; ++i) p.push_back(p[i % n]);  // the prompt three times over: lookup drafts
    const auto want = tokens_of(*plain, p, 24);
    check(tokens_of(*lookup, p, 24) == want, "tiny muse_glimmer: prompt lookup's rounds give plain decoding's tokens");
    const auto seeded = tokens_of(*plain, p, 24, true);
    check(tokens_of(*lookup, p, 24, true) == seeded, "tiny muse_glimmer: prompt lookup preserves seeded sampling");
    std::vector<int32_t> got;
    int drafts = 0;
    for (const auto& r : traced(*drafted, p, 24, &got)) drafts += r.n_drafts;
    check(same_tokens(got, want) && drafts > 0,
          "tiny muse_glimmer + DFlash2 GGUF: greedy matches plain (" + std::to_string(drafts) + " drafts)");
    check(tokens_of(*drafted, p, 24, true) == seeded, "tiny muse_glimmer + DFlash2 GGUF: seeded sampling matches plain");
    two_sessions(*plain, *plain, p, "tiny muse_glimmer");
    one_session(*plain, *plain, p, "tiny muse_glimmer");
    shared_preamble(*plain, p, 160, "tiny muse_glimmer");
    shared_preamble(*lookup, p, 160, "tiny muse_glimmer, prompt lookup");
    shared_preamble(*drafted, p, 160, "tiny muse_glimmer + DFlash2");
    if (unfused) {
      check(tokens_of(*unfused, p, 24) == want, "tiny muse_glimmer: fusion=0 gives the fused kernels' tokens");
      // These prompts keep no margin: where the reference's two best nearly tie, a rounding parts them.  Its
      // attention (q times 3.87 over unit-RMS q and k) is sharp: an 8-bit input that rounds the other way moves a
      // key's weight further than in other models, so 8-bit inputs part more places.
      const int exact_agree = forced_agreement(*exact, p, tokens_of(*ref_exact, p, 24));
      check(exact_agree >= 21, "tiny muse_glimmer: teacher forced, the float64 backend's tokens at " +
                                   std::to_string(exact_agree) + " of 24 places (exact inputs)");
      const int agree = forced_agreement(*plain, p, tokens_of(*ref, p, 24));
      check(agree >= 18, "tiny muse_glimmer: teacher forced, the float64 backend's tokens at " +
                             std::to_string(agree) + " of 24 places (8-bit inputs)");
    }
  }
  // A prompt pass wider than the session's sliding-window ring holds past its window (128 slots, 120 rows: the pass
  // runs through its pass ring) and than DFlash2's context ring, published the way a request's is (the planner's solve
  // and the allocator's publish, then the backend's step preflight against the plan's steps): the drafter's context
  // step is priced, packed and carved for the ring's last rows alone (op_sizing::ring_context_rows; a carve of the
  // whole pass past the plan's bytes refused every such pass with drafter_context "carves ... past ... its plan
  // packed"), and the pass chooses plain decoding's token.
  if (backend != "cpu_ref") {
    constexpr int kWide = 640;
    const std::string draft_file = dir + "/tiny_muse_glimmer_draft.gguf";
    auto narrow_plain = engine(path, backend, {.max_ctx = 1024});
    auto narrow_drafted =
        engine(path, backend, {.speculative = true, .max_ctx = 1024, .drafter = "dflash2", .drafter_files = {draft_file}});
    std::vector<int32_t> wide_prompt;
    for (size_t c = 0; wide_prompt.size() < size_t(kWide); ++c) {
      const auto p = golden.at("cases").at(c % golden.at("cases").size()).at("prompt").get<std::vector<int32_t>>();
      wide_prompt.insert(wide_prompt.end(), p.begin(), p.end());
    }
    wide_prompt.resize(size_t(kWide));
    struct WidePass {
      int token = -1;
      std::string error;
    };
    auto wide_pass = [&](Engine& e, const char* what) {
      WidePass out;
      const auto* api = e.api();
      Session t(&e);
      std::string err;
      if (!t.init(&err)) return out.error = what + std::string(": Session::init: ") + err, out;
      flyx_seq_limits lim{};
      flyx_seq_size sz{};
      if (!api->seq_limits || api->seq_limits(t.seq(), 0, &lim) != 0 || lim.max_rows < kWide ||
          api->seq_size(e.bmodel(), &e.kv_layout(), &sz) != 0 || sz.rows_cap >= kWide)
        return out.error = what + std::string(": a session whose passes are narrower than its max_rows (") +
                           std::to_string(lim.max_rows) + ", rows_cap " + std::to_string(sz.rows_cap) + ")",
               out;
      if (e.has_drafter() && !(sz.draft_ring_slots > 0 && sz.draft_ring_slots < kWide))
        return out.error = what + std::string(": the drafter's context ring of ") +
                           std::to_string(sz.draft_ring_slots) + " slots is not narrower than the pass",
               out;
      try {
        std::lock_guard<std::recursive_mutex> rlock(e.resource_plan_mu());
        flyx_plan* pass = test::publish_unified_pass(e, t, 0, kWide, std::string("tiny muse_glimmer ") + what, kWide);
        flyx_gen_params g{};
        g.top_p = 1.f;
        flyx_round_result rr{};
        if (api->prefill(pass, t.seq(), wide_prompt.data(), kWide, &g) != 0 || api->read(t.seq(), &rr) != 0 ||
            rr.n_tokens < 1)
          return out.error = what + std::string(": the wide pass: ") + api->last_error(), out;
        out.token = rr.tokens[0];
      } catch (const std::exception& ex) {
        out.error = ex.what();
      }
      return out;
    };
    const WidePass plain_wide = wide_pass(*narrow_plain, "plain");
    const WidePass drafted_wide = wide_pass(*narrow_drafted, "DFlash2");
    check(plain_wide.error.empty() && plain_wide.token >= 0,
          "tiny muse_glimmer: a published 640-row pass past the sliding window's ring room runs (" + plain_wide.error +
              ")");
    check(drafted_wide.error.empty() && drafted_wide.token == plain_wide.token,
          "tiny muse_glimmer + DFlash2: a published 640-row pass past the window's ring room and the context ring "
          "runs, and chooses plain decoding's token (" + drafted_wide.error + ")");
  }
  // Global layer Strata KV support (like Qwen3.5/3.8): verify FLYX_KV_AUTO switches at strata_from=0 on CUDA,
  // paged kv_draft is declared for global layers, and Gate 4 holds between plain and DFlash2 under Strata
  // for both binary16 and the model's default NVFP4 K/V cache.
  if (backend != "cpu_ref") {
    const std::string strata_opts = "strata_from=0,strata_denom=8,strata_least=1";
    auto p0 = golden.at("cases").at(0).at("prompt").get<std::vector<int32_t>>();
    const size_t n0 = p0.size();
    for (size_t i = 0; i < 2 * n0; ++i) p0.push_back(p0[i % n0]);
    for (const int kv_mode : {FLYX_KV_16, FLYX_KV_DEFAULT}) {
      const std::string label = kv_mode == FLYX_KV_DEFAULT ? "default NVFP4" : "binary16";
      auto s_plain = engine(path, backend, {.options = strata_opts, .kv = kv_mode, .kv_method = "auto"});
      auto s_draft = engine(path, backend,
                            {.speculative = true,
                             .drafter = "dflash2",
                             .drafter_files = {dir + "/tiny_muse_glimmer_draft.gguf"},
                             .options = strata_opts,
                             .kv = kv_mode,
                             .kv_method = "auto"});
      if (kv_mode == FLYX_KV_DEFAULT)
        check(s_plain->options().kv == FLYX_KV_NVFP4 && s_draft->options().kv == FLYX_KV_NVFP4,
              "tiny muse_glimmer Strata: default K/V resolves to NVFP4");
      flyx_seq_size sz{};
      const bool switched =
          s_plain->api()->seq_size(s_plain->bmodel(), &s_plain->kv_layout(), &sz) == 0 && sz.strata_from == 0;
      check(switched, "tiny muse_glimmer (" + label + "): Strata KV auto-switch engages at strata_from=0");
      const auto swant = tokens_of(*s_plain, p0, 24);
      const auto sseeded = tokens_of(*s_plain, p0, 24, true);
      check(same_tokens(tokens_of(*s_draft, p0, 24), swant),
            "tiny muse_glimmer Strata (" + label + ") + DFlash2: greedy matches Strata plain");
      check(same_tokens(tokens_of(*s_draft, p0, 24, true), sseeded),
            "tiny muse_glimmer Strata (" + label + ") + DFlash2: seeded sampling matches Strata plain");
      shared_preamble(*s_plain, p0, 160, "tiny muse_glimmer Strata (" + label + ")");
      shared_preamble(*s_draft, p0, 160, "tiny muse_glimmer Strata (" + label + ") + DFlash2");
    }
  }
}

// Muse Glimmer PEFT LoRA (--lora, unmerged on GGUF Q8_0):
// * Full 8-projection adapter across all 4 layers (sliding layers 0..2 + global NoPE layer 3) vs float64 HF ref.
// * Dedicated RoPE permutation tests: sliding layers q/k AND global-NoPE-only layer 3 q/k match HF ref tightly and
//   diverge strongly (> 0.05) from the wrongly-unpermuted reference.
// * self_attn.gate_proj-only adapter (gate_lora standalone with q/k/v/o rank 0) and lm_head adapter vs float64 HF ref.
// * Zero-lora_B (all 8 projections present with non-zero lora_A and all-zero lora_B): exact 0.0f bit-identical logits
//   and identical greedy + seeded sampled tokens vs base without --lora, both plain and with DFlash2.
// * Gate 2 (CUDA): fusion=0 vs fusion=1 bit-identical logits and greedy tokens.
// * Gate 4 (cpu_ref + CUDA): DFlash2 drafter + LoRA reproduces plain greedy and seeded sampled tokens, and dual
//   batched sessions match solo decode.
// * Negative validation (cpu_ref + CUDA): gate_lora is refused on non-FLYX_GATE_SEPARATE attention blocks.
void muse_glimmer_lora(const std::string& dir, const std::string& backend) {
  const std::string path = dir + "/tiny_muse_glimmer.gguf";
  const std::string draft_path = dir + "/tiny_muse_glimmer_draft.gguf";
  std::ifstream f(dir + "/golden_muse_glimmer_lora.json");
  if (!f) throw std::runtime_error("missing golden_muse_glimmer_lora.json in " + dir);
  const json golden = json::parse(f);
  const auto prompt = golden.at("prompt").get<std::vector<int32_t>>();
  const auto base_ref_logits = golden.at("base_logits").get<std::vector<float>>();

  auto last_logits = [&](Engine& e, const std::vector<int32_t>& p, int chunk) {
    Session s(&e);
    std::string err;
    if (!s.init(&err)) throw std::runtime_error("muse_glimmer_lora Session::init: " + err);
    GenerateRequest req;
    req.prompt = p;
    req.max_new_tokens = 1;
    req.ignore_eos = true;
    GenerateResult res;
    if (generate(s, req, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
      throw std::runtime_error("muse_glimmer_lora prefill: " + err);
    const int last_pass = int((p.size() - 1) % size_t(chunk)) + 1;
    const int row = backend == "cuda" ? 0 : last_pass - 1;
    std::vector<float> z(static_cast<size_t>(e.model().desc().vocab));
    if (e.api()->logits(s.seq(), row, z.data()) != 0)
      throw std::runtime_error(std::string("muse_glimmer_lora logits: ") + e.api()->last_error());
    return z;
  };
  auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
      worst = std::max(worst, double(std::fabs(double(a[i]) - double(b[i]))));
    return worst;
  };
  auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) return 0.0;
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      const double x = double(a[i]), y = double(b[i]);
      dot += x * y;
      aa += x * x;
      bb += y * y;
    }
    return (aa > 0.0 && bb > 0.0) ? dot / (std::sqrt(aa) * std::sqrt(bb)) : 0.0;
  };
  auto same_bits = [](const std::vector<float>& a, const std::vector<float>& b) {
    return !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  };

  // cpu_ref runs float64 and matches the float64 HF reference tightly. On CUDA, tiny_muse_glimmer's sharp attention
  // (QK_SCALE ~= 3.87) with +-25 logits amplifies bf16/Q8_0/fp16-KV accumulation differences to ~0.08-0.27 (while a
  // wrong RoPE permutation shifts logits by 3.2-15.6), so check both a 0.40 abs bound and >= 0.9995 cosine similarity.
  const double logit_bound = backend == "cpu_ref" ? 1e-4 : 0.40;
  const double cos_bound = 0.9995;

  // 1-4. Full 8-projection, sliding q/k permutation, global-NoPE layer 3 q/k permutation, gate_proj-only, and lm_head.
  struct Case {
    const char* key;
    const char* label;
    bool check_wrong;
  };
  for (const Case& c : {Case{"full", "full 8-proj LoRA", false},
                        Case{"qk_sliding", "sliding q/k RoPE permutation LoRA", true},
                        Case{"qk_nope", "global-NoPE layer 3 q/k permutation LoRA", true},
                        Case{"gate_only", "self_attn.gate_proj-only LoRA", false},
                        Case{"head", "lm_head + gate_proj LoRA", false}}) {
    const auto& entry = golden.at(c.key);
    const std::string lora_dir = dir + "/" + entry.at("dir").get<std::string>();
    const auto want_logits = entry.at("logits").get<std::vector<float>>();
    const auto want_tokens = entry.at("tokens").get<std::vector<int32_t>>();
    for (int chunk : {16, 64}) {
      auto eng = engine(path, backend, {.prefill_chunk = chunk, .activations = "exact", .lora_file = lora_dir});
      const auto got_logits = last_logits(*eng, prompt, chunk);
      const double err_hf = max_abs_diff(got_logits, want_logits);
      const double cos_hf = cosine_sim(got_logits, want_logits);
      const double shift_base = max_abs_diff(got_logits, base_ref_logits);
      std::printf("  muse_glimmer %s (%s, chunk=%d): max_abs_err=%.3g, cos=%.6f, shift_vs_base=%.3g\n", c.label,
                  backend.c_str(), chunk, err_hf, cos_hf, shift_base);
      check(err_hf <= logit_bound, std::string("tiny muse_glimmer ") + c.label + " (chunk " + std::to_string(chunk) +
                                       "): logits match float64 HF ref within " + std::to_string(logit_bound) +
                                       " (got " + std::to_string(err_hf) + ")");
      check(cos_hf >= cos_bound, std::string("tiny muse_glimmer ") + c.label + " (chunk " + std::to_string(chunk) +
                                     "): logit cosine similarity >= " + std::to_string(cos_bound) + " (got " +
                                     std::to_string(cos_hf) + ")");
      check(shift_base > 0.05, std::string("tiny muse_glimmer ") + c.label + " (chunk " + std::to_string(chunk) +
                                   "): adapter shifts logits vs base (got " + std::to_string(shift_base) + ")");
      if (c.check_wrong) {
        const auto wrong_logits = entry.at("wrong_logits").get<std::vector<float>>();
        const double diff_wrong = max_abs_diff(got_logits, wrong_logits);
        std::printf("  muse_glimmer %s (%s, chunk=%d): diff_vs_unpermuted=%.3g\n", c.label, backend.c_str(), chunk,
                    diff_wrong);
        check(diff_wrong > 0.05, std::string("tiny muse_glimmer ") + c.label + " (chunk " + std::to_string(chunk) +
                                     "): diverges from wrongly-unpermuted ref (> 0.05, got " +
                                     std::to_string(diff_wrong) + ")");
      }
      if (chunk == 16) {
        const auto got_tokens = tokens_of(*eng, prompt, int(want_tokens.size()));
        if (backend == "cpu_ref") {
          check(same_tokens(got_tokens, want_tokens),
                std::string("tiny muse_glimmer ") + c.label + ": greedy tokens match float64 HF ref");
        } else {
          const int agree = forced_agreement(*eng, prompt, want_tokens);
          check(agree >= int(want_tokens.size()) - 2,
                std::string("tiny muse_glimmer ") + c.label + ": teacher-forced agreement " + std::to_string(agree) +
                    "/" + std::to_string(want_tokens.size()) + " vs float64 HF ref");
        }
      }
    }
  }

  // 5. Zero-lora_B (all 8 target projections present with valid non-zero lora_A and all-zero lora_B):
  //    exact 0.0f bit-identical logits and identical greedy + seeded sampled tokens vs base without --lora,
  //    both plain and with DFlash2 drafter.
  {
    const std::string zero_dir = dir + "/" + golden.at("zero_b").at("dir").get<std::string>();
    for (const std::string& act : {std::string(""), std::string("exact")}) {
      const std::string tag = act.empty() ? "default 8-bit" : "exact";
      auto base_plain = engine(path, backend, {.prefill_chunk = 64, .activations = act});
      auto zero_plain = engine(path, backend, {.prefill_chunk = 64, .activations = act, .lora_file = zero_dir});
      const auto base_z = last_logits(*base_plain, prompt, 64);
      const auto zero_z = last_logits(*zero_plain, prompt, 64);
      double base_mag = 0.0;
      for (float v : base_z) base_mag = std::max(base_mag, double(std::fabs(v)));
      const double diff = max_abs_diff(base_z, zero_z);
      std::printf("  muse_glimmer zero-lora_B (%s, %s): base_max_abs=%.3g, max_abs_diff=%.3g, bit_identical=%d\n",
                  backend.c_str(), tag.c_str(), base_mag, diff, same_bits(base_z, zero_z) ? 1 : 0);
      check(base_mag > 1.0 && diff == 0.0 && same_bits(base_z, zero_z),
            "tiny muse_glimmer zero-lora_B (" + tag + "): logits are bit-identical to base without --lora (max diff " +
                std::to_string(diff) + ")");
      const auto base_greedy = tokens_of(*base_plain, prompt, 16);
      const auto zero_greedy = tokens_of(*zero_plain, prompt, 16);
      const auto base_seeded = tokens_of(*base_plain, prompt, 16, true);
      const auto zero_seeded = tokens_of(*zero_plain, prompt, 16, true);
      check(zero_greedy == base_greedy,
            "tiny muse_glimmer zero-lora_B (" + tag + "): plain greedy tokens match base bit-for-bit");
      check(zero_seeded == base_seeded,
            "tiny muse_glimmer zero-lora_B (" + tag + "): plain seeded tokens match base bit-for-bit");
      if (act.empty()) {
        auto base_draft = engine(path, backend,
                                 {.speculative = true, .prefill_chunk = 64, .drafter = "dflash2",
                                  .drafter_files = {draft_path}});
        auto zero_draft = engine(path, backend,
                                 {.speculative = true, .prefill_chunk = 64, .drafter = "dflash2",
                                  .drafter_files = {draft_path}, .lora_file = zero_dir});
        std::vector<int32_t> base_dg, zero_dg;
        int base_drafts = 0, zero_drafts = 0;
        for (const auto& r : traced(*base_draft, prompt, 16, &base_dg)) base_drafts += r.n_drafts;
        for (const auto& r : traced(*zero_draft, prompt, 16, &zero_dg)) zero_drafts += r.n_drafts;
        check(zero_dg == base_greedy && base_dg == base_greedy && base_drafts > 0 && zero_drafts > 0,
              "tiny muse_glimmer zero-lora_B + DFlash2: greedy tokens match base bit-for-bit (" +
                  std::to_string(zero_drafts) + " drafts)");
        check(tokens_of(*zero_draft, prompt, 16, true) == base_seeded,
              "tiny muse_glimmer zero-lora_B + DFlash2: seeded tokens match base bit-for-bit");
      }
    }
  }

  // 6-7. Gate 2 (CUDA fusion=0 vs fusion=1) and Gate 4 (DFlash2 + LoRA, batched dual sessions).
  {
    const std::string full_dir = dir + "/" + golden.at("full").at("dir").get<std::string>();
    const std::string gate_dir = dir + "/" + golden.at("gate_only").at("dir").get<std::string>();
    auto plain = engine(path, backend, {.prefill_chunk = 64, .lora_file = full_dir});
    auto drafted = engine(path, backend,
                          {.speculative = true, .prefill_chunk = 64, .drafter = "dflash2",
                           .drafter_files = {draft_path}, .lora_file = full_dir});
    const auto want = tokens_of(*plain, prompt, 20);
    const auto seeded = tokens_of(*plain, prompt, 20, true);
    std::vector<int32_t> got;
    int drafts = 0;
    for (const auto& r : traced(*drafted, prompt, 20, &got)) drafts += r.n_drafts;
    check(same_tokens(got, want) && drafts > 0,
          "tiny muse_glimmer full LoRA + DFlash2: greedy matches plain (" + std::to_string(drafts) + " drafts)");
    check(tokens_of(*drafted, prompt, 20, true) == seeded,
          "tiny muse_glimmer full LoRA + DFlash2: seeded sampling matches plain");
    two_sessions(*plain, *plain, prompt, "tiny muse_glimmer full LoRA");
    if (backend != "cpu_ref") {
      for (const auto& [label, ldir] : {std::pair{"full LoRA", full_dir}, std::pair{"gate_only LoRA", gate_dir}}) {
        auto fused_e = engine(path, backend, {.prefill_chunk = 64, .lora_file = ldir});
        auto unfused_e = engine(path, backend, {.prefill_chunk = 64, .options = "fusion=0", .lora_file = ldir});
        const auto fz = last_logits(*fused_e, prompt, 64);
        const auto uz = last_logits(*unfused_e, prompt, 64);
        check(same_bits(fz, uz), std::string("tiny muse_glimmer ") + label + ": fusion=0 logits == fusion=1 bit-for-bit");
        check(tokens_of(*unfused_e, prompt, 20) == tokens_of(*fused_e, prompt, 20),
              std::string("tiny muse_glimmer ") + label + ": fusion=0 greedy tokens == fusion=1");
      }
    }
  }

  // 8. Negative validation: gate_lora rejected on non-FLYX_GATE_SEPARATE blocks (both cpu_ref and CUDA).
  {
    std::unique_ptr<os::DynLib> lib;
    const flyx_backend_api* api = nullptr;
    flyx_device_info dev{};
    EngineOptions eo;
    eo.backend = backend;
    std::string berr;
    if (open_backend(eo, &lib, &api, &dev, &berr)) {
      constexpr int kH = 64, kNH = 2, kNKV = 1, kHD = 32, kR = 4;
      for (int bad_gate : {int(FLYX_GATE_NONE), int(FLYX_GATE_AFTER_Q)}) {
        std::vector<std::vector<float>> bufs;
        std::vector<flyx_tensor_view> views;
        std::vector<flyx_weight> weights;
        auto add_t = [&](int64_t r, int64_t c = 0) {
          bufs.emplace_back(size_t(r * (c ? c : 1)), 0.01f);
          flyx_tensor_view v{};
          v.name = "w";
          v.dtype = FLYX_DT_F32;
          v.ndim = c ? 2 : 1;
          v.shape[0] = r;
          v.shape[1] = c;
          views.push_back(v);
          return int(views.size()) - 1;
        };
        flyx_block blk{};
        blk.kind = FLYX_BLOCK_ATTN;
        auto& a = blk.attn;
        a.hidden = kH, a.n_heads = kNH, a.n_kv = kNKV, a.head_dim = kHD, a.rot_dim = kHD;
        a.gate = bad_gate;
        a.theta = 10000.0;
        a.norm = flyx_norm{add_t(kH), 0, 0.0, 1e-6};
        a.q_norm = a.k_norm = flyx_norm{-1, 0, 0.0, 1e-6};
        const int q_rows = (bad_gate == FLYX_GATE_NONE ? 1 : 2) * kNH * kHD;
        a.q = add_t(q_rows, kH);
        a.k = add_t(kNKV * kHD, kH);
        a.v = add_t(kNKV * kHD, kH);
        a.o = add_t(kH, kNH * kHD);
        a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = a.gate_w = -1;
        a.kv = 0;
        a.gate_lora = flyx_lora{add_t(kR, kH), add_t(kNH * kHD, kR), kR, 1.0f, -1, -1, 0, 0};
        for (size_t i = 0; i < views.size(); ++i) {
          views[i].data = bufs[i].data();
          views[i].nbytes = bufs[i].size() * sizeof(float);
          weights.push_back(flyx_weight{&views[i], nullptr, nullptr, FLYX_ACT_FORMAT, 0});
        }
        flyx_state kv{};
        kv.kind = FLYX_STATE_KV;
        kv.layers = 1, kv.n_kv = kNKV, kv.head_dim = kHD;
        flyx_model_desc desc{};
        desc.hidden = kH, desc.vocab = 16;
        desc.n_weights = int32_t(weights.size()), desc.weights = weights.data();
        desc.n_states = 1, desc.states = &kv;
        desc.n_blocks = 1, desc.blocks = &blk;
        flyx_open_options opts{};
        flyx_bmodel* bm = nullptr;
        const int rc = api->open(&desc, &opts, &bm);
        const std::string why = rc != 0 ? std::string(api->last_error()) : "(opened!)";
        if (rc == 0 && bm) api->close(bm);
        check(rc != 0 && why.find("FLYX_GATE_SEPARATE") != std::string::npos,
              "tiny muse_glimmer negative (" + backend + ", gate=" + std::to_string(bad_gate) +
                  "): gate_lora refused (" + why + ")");
      }
    } else {
      check(false, "tiny muse_glimmer negative: open backend " + backend + ": " + berr);
    }
  }
}

// Muse Glimmer's projector (mmproj-tiny_muse_glimmer.gguf): each image's rows transformers' features (close on the
// float64 backend, within the inputs' rounding elsewhere), and transformers' tokens after a prompt that holds them; in
// a chat the image becomes <|image_start|>, a <|patch|> per row and <|image_end|>, the rows its encoding's.
void muse_glimmer_vision(const std::string& dir, const std::string& backend) {
  const std::string path = dir + "/tiny_muse_glimmer.gguf", proj = dir + "/mmproj-tiny_muse_glimmer.gguf";
  std::ifstream f(dir + "/golden_muse_glimmer.json");
  const json golden = json::parse(f);
  // exact: the projector's linears as the file holds them, their inputs unrounded
  auto exact = engine(path, backend, {.max_ctx = 512, .activations = "exact", .mmproj_file = proj,
                                      .vision_quant = "exact"});
  auto plain = engine(path, backend, {.max_ctx = 512, .mmproj_file = proj});
  for (const auto& item : golden.at("images")) {
    const std::string name = item.at("file").get<std::string>();
    const auto features = item.at("features").get<std::vector<float>>();
    const int rows = item.at("rows").get<int>();
    const auto image = image_file(dir + "/" + name);
    for (Engine* e : {exact.get(), plain.get()}) {
      const bool exact_inputs = e == exact.get();
      std::shared_ptr<const vision::CachedVision> out;
      std::string why;
      check(e->encode_image(*image, 0, &out, &why), "tiny muse_glimmer: " + name + " encodes (" + why + ")");
      if (!out) continue;
      check(out->n_embeds == rows && out->grid_thw == item.at("grid").get<std::vector<int32_t>>() &&
                out->embeds.size() == features.size(),
            "tiny muse_glimmer: " + name + ": transformers' grid and rows (" + std::to_string(out->n_embeds) + ")");
      if (out->embeds.size() != features.size()) continue;
      double worst = 0;
      for (size_t i = 0; i < features.size(); ++i) worst = std::max(worst, double(std::fabs(out->embeds[i] - features[i])));
      // the rows leave an RMS norm: each about 1 in size; transformers' features take the inputs the float64
      // backend's exact linears take (the fixture's blocks_bf16)
      const double bound = backend == "cpu_ref" && exact_inputs ? 1e-5 : exact_inputs ? 0.05 : 0.15;
      std::printf("  muse_glimmer %s %s inputs: worst feature difference %.3g\n", name.c_str(),
                  exact_inputs ? "exact" : "default", worst);
      check(worst <= bound, "tiny muse_glimmer: " + name + ": transformers' features within " +
                                std::to_string(bound) + " (" + std::to_string(worst) + ", " +
                                (exact_inputs ? "exact" : "default") + " inputs)");
      if (!exact_inputs) continue;
      const auto p = item.at("prompt").get<std::vector<int32_t>>();
      const auto at = item.at("embed_rows").get<std::vector<int32_t>>();
      const auto want = item.at("tokens").get<std::vector<int32_t>>();
      check(same_tokens(tokens_with_rows(*e, p, at, out->embeds, int(want.size())), want),
            "tiny muse_glimmer: " + name + ": transformers' tokens after a prompt that holds its rows");
    }
    // A chat's image: its placeholders between the image's start and end tokens, a row each, the rows its encoding's
    const auto p = item.at("prompt").get<std::vector<int32_t>>();
    const auto at = item.at("embed_rows").get<std::vector<int32_t>>();
    const int32_t start = p[size_t(at.front()) - 1], patch = p[size_t(at.front())], end = p[size_t(at.back()) + 1];
    Request request;
    ChatMessage message;
    message.role = "user";
    message.parts = {interfaces::ContentPart::make_image(image), interfaces::ContentPart::make_text("describe")};
    request.messages.push_back(message);
    request.gen.max_new_tokens = 4;
    Session session(plain.get());
    RenderedChat rendered;
    PreparedRequest prepared;
    std::string why;
    if (!session.init(&why) || !render_request(plain->chat(), plain->tokenizer(), request, &rendered, &why) ||
        !prepare_request(*plain, session, request, rendered, &prepared, &why))
      throw std::runtime_error("tiny muse_glimmer: a chat with " + name + ": " + why);
    const auto& gen = prepared.gen;
    bool placed = gen.media_spans.size() == 1 && gen.prompt_embed_rows.size() == size_t(rows) &&
                  gen.prompt_embeds.size() == features.size();
    if (placed) {  // the span: the image's start, its rows, its end
      const auto& span = gen.media_spans.front();
      const auto first = gen.prompt.begin() + span.token_pos, last = first + span.n_tokens - 1;
      placed = span.n_tokens == rows + 2 && *first == start && *last == end &&
               std::all_of(first + 1, last, [&](int32_t id) { return id == patch; }) &&
               gen.prompt_embed_rows.front() == span.token_pos + 1 && gen.prompt_embed_rows.back() == span.token_pos + rows;
    }
    check(placed, "tiny muse_glimmer: a chat with " + name + ": <|image_start|>, " + std::to_string(rows) +
                      " <|patch|> rows, <|image_end|> (" + std::to_string(gen.media_spans.size()) + " spans, " +
                      std::to_string(gen.prompt_embed_rows.size()) + " rows)");
  }
}

// 4-bit (+ 8-bit anchor) patch-packed-1 LoRA end-to-end (ABI 146):
// * Builds matched (patch-packed-1 .safetensors file, single-file directory, and exact float32 unpacked PEFT dir)
//   covering unpadded ranks (1, 3+1, 5, 7, 37+1 > old 32 cap), 8-bit-only, out=4 single-block GDN permutation,
//   custom scales, and negative/subnormal BF16 scales.
// * cpu_ref: standalone file and single-file dir match exact unpacked F32 PEFT logits (<1e-5) and greedy/sampled tokens
//   on Qwen3 GGUF (quant_Q8_0.gguf), Qwen3.5 GGUF (tiny_q8.gguf, incl. GROUPED->TILED intra-block permutation on
//   gdn.{a,b}), and Qwen3.5 .flyx (tiny_gdn128.flyx, all 12 Qwen3.5 linear types).
// * CUDA: matches cpu_ref, Gate 2 fusion=1 == fusion=0 bit-identical logits & tokens (R <= 64 LoraGlu and R > 64 tiled
//   prefill), Gate 4 DFlash2 speculative decoding parity on tiny_gdn128.flyx, and clean refusal when a GGUF layout
//   permutation crosses 64-element blocks (tiny_q8.gguf hd=32 q_proj).
void packed_patch_lora_e2e(const std::string& dir, const std::string& backend) {
  namespace fs = std::filesystem;
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path work = fs::temp_directory_path() / ("flyx_packed_lora_e2e_" + backend + "_" + std::to_string(stamp));
  struct Clean {
    fs::path p;
    ~Clean() {
      std::error_code ec;
      fs::remove_all(p, ec);
    }
  } clean{work};
  fs::create_directories(work);

  struct ModSpec {
    std::string raw_mod;
    int in_dim, out_dim, r4, r8;
    double scale;
  };
  auto to_bf16_u16 = [](float f) -> uint16_t {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
  };
  auto write_st = [](const fs::path& path, const json& meta,
                     const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>&
                         tensors) {
    fs::create_directories(path.parent_path());
    json h = json::object();
    size_t at = 0;
    std::vector<uint8_t> payload;
    for (const auto& [name, dt, sh, bytes] : tensors) {
      h[name] = {{"dtype", dt}, {"shape", sh}, {"data_offsets", {at, at + bytes.size()}}};
      payload.insert(payload.end(), bytes.begin(), bytes.end());
      at += bytes.size();
    }
    h["__metadata__"] = meta;
    const std::string hs = h.dump();
    const uint64_t hlen = hs.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hs.data(), std::streamsize(hs.size()));
    if (!payload.empty()) f.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
  };
  auto make_pair = [&](const std::string& tag, const std::vector<ModSpec>& mods, uint32_t seed_val,
                       bool pow2_scales = true)
      -> std::tuple<fs::path, fs::path, fs::path> {
    std::mt19937 rng(seed_val);
    std::uniform_int_distribution<int> q4d(-8, 7), q8d(-128, 127);
    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> p_tensors, f_tensors;
    json shapes = json::object(), scales = json::object(), rank_pat = json::object(), alpha_pat = json::object();
    auto pack_mat = [&](int rows, int cols, int32_t dt, float mag, bool edge) -> std::vector<uint8_t> {
      const int nb = int(flyx_lora_packed_scale_blocks(cols));
      const int rb = int(flyx_lora_packed_row_bytes(dt, cols));
      std::vector<uint8_t> out(size_t(rows) * size_t(rb), 0);
      std::uniform_real_distribution<float> sd(mag * 0.4f, mag);
      const int base_e = std::clamp(int(std::floor(std::log2(double(mag)))), -110, 10);
      std::uniform_int_distribution<int> ed(-1, 1);
      for (int r = 0; r < rows; ++r) {
        uint8_t* dst = out.data() + size_t(r) * size_t(rb);
        for (int b = 0; b < nb; ++b) {
          const float sign = (r + b) % 2 == 0 ? 1.0f : -1.0f;
          // Power-of-2 scales (+/- 2^e, plus subnormal 2^-127) make q * scale exact in BF16 for all q4/q8, so
          // cpu_ref packed exact float64 dequant matches cpu_ref F32 PEFT (which rounds weights to BF16) to <1e-5.
          uint16_t sv = pow2_scales ? to_bf16_u16(std::ldexp(sign, base_e + ed(rng))) : to_bf16_u16(sign * sd(rng));
          if (edge && r == 0 && b == nb - 1 && nb > 1) sv = 0x0040u;  // subnormal BF16 scale (2^-127)
          std::memcpy(dst + size_t(b) * 2, &sv, 2);
        }
        uint8_t* codes = dst + size_t(nb) * 2;
        if (dt == FLYX_DT_LORA_Q4_64) {
          for (int c = 0; c < cols; ++c) {
            const uint8_t nib = uint8_t(q4d(rng) & 0x0F);
            codes[c >> 1] |= uint8_t(nib << ((c & 1) * 4));
          }
        } else {
          for (int c = 0; c < cols; ++c) codes[c] = uint8_t(int8_t(q8d(rng)));
        }
      }
      return out;
    };
    auto decode_f32 = [](const std::vector<uint8_t>& raw, int rows, int cols, int32_t dt) {
      flyx_tensor_view tv{};
      tv.data = raw.data();
      tv.nbytes = raw.size();
      tv.dtype = dt;
      tv.ndim = 2;
      tv.shape[0] = rows;
      tv.shape[1] = cols;
      const std::vector<double> d = ops::dequant_lora_packed(&tv);
      std::vector<float> f(d.size());
      for (size_t i = 0; i < d.size(); ++i) f[i] = float(d[i]);
      return f;
    };
    for (const auto& m : mods) {
      shapes[m.raw_mod] = {m.out_dim, m.in_dim};
      if (m.scale != 1.0) scales[m.raw_mod] = m.scale;
      const int r_tot = m.r4 + m.r8;
      rank_pat[m.raw_mod] = r_tot;
      alpha_pat[m.raw_mod] = double(r_tot) * m.scale;
      const float a_mag = 0.08f / std::sqrt(float(m.in_dim));
      const float b_mag = 0.12f / std::sqrt(float(r_tot));
      std::vector<float> a_full(size_t(r_tot) * size_t(m.in_dim), 0.f);
      std::vector<float> bt_full(size_t(r_tot) * size_t(m.out_dim), 0.f);
      if (m.r4 > 0) {
        auto a4 = pack_mat(m.r4, m.in_dim, FLYX_DT_LORA_Q4_64, a_mag, true);
        auto b4 = pack_mat(m.r4, m.out_dim, FLYX_DT_LORA_Q4_64, b_mag, false);
        const auto a4f = decode_f32(a4, m.r4, m.in_dim, FLYX_DT_LORA_Q4_64);
        const auto b4f = decode_f32(b4, m.r4, m.out_dim, FLYX_DT_LORA_Q4_64);
        std::copy(a4f.begin(), a4f.end(), a_full.begin());
        std::copy(b4f.begin(), b4f.end(), bt_full.begin());
        p_tensors.emplace_back(m.raw_mod + ".A4", "U8",
                               std::vector<int64_t>{m.r4, flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q4_64, m.in_dim)},
                               std::move(a4));
        p_tensors.emplace_back(m.raw_mod + ".B4", "U8",
                               std::vector<int64_t>{m.r4, flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q4_64, m.out_dim)},
                               std::move(b4));
      }
      if (m.r8 > 0) {
        auto a8 = pack_mat(m.r8, m.in_dim, FLYX_DT_LORA_Q8_64, a_mag * 0.08f, true);
        auto b8 = pack_mat(m.r8, m.out_dim, FLYX_DT_LORA_Q8_64, b_mag * 0.08f, false);
        const auto a8f = decode_f32(a8, m.r8, m.in_dim, FLYX_DT_LORA_Q8_64);
        const auto b8f = decode_f32(b8, m.r8, m.out_dim, FLYX_DT_LORA_Q8_64);
        std::copy(a8f.begin(), a8f.end(), a_full.begin() + size_t(m.r4) * size_t(m.in_dim));
        std::copy(b8f.begin(), b8f.end(), bt_full.begin() + size_t(m.r4) * size_t(m.out_dim));
        p_tensors.emplace_back(m.raw_mod + ".A8", "U8",
                               std::vector<int64_t>{m.r8, flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q8_64, m.in_dim)},
                               std::move(a8));
        p_tensors.emplace_back(m.raw_mod + ".B8", "U8",
                               std::vector<int64_t>{m.r8, flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q8_64, m.out_dim)},
                               std::move(b8));
      }
      std::vector<float> b_full(size_t(m.out_dim) * size_t(r_tot), 0.f);
      for (int k = 0; k < r_tot; ++k)
        for (int o = 0; o < m.out_dim; ++o)
          b_full[size_t(o) * size_t(r_tot) + size_t(k)] = bt_full[size_t(k) * size_t(m.out_dim) + size_t(o)];
      auto to_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * sizeof(float));
        std::memcpy(b.data(), v.data(), b.size());
        return b;
      };
      const std::string pfx = "base_model.model.model." + m.raw_mod;
      f_tensors.emplace_back(pfx + ".lora_A.weight", "F32", std::vector<int64_t>{r_tot, m.in_dim}, to_bytes(a_full));
      f_tensors.emplace_back(pfx + ".lora_B.weight", "F32", std::vector<int64_t>{m.out_dim, r_tot}, to_bytes(b_full));
    }
    json pmeta = {{"format", "patch-packed-1"}, {"block", "64"}, {"shapes", shapes.dump()}};
    if (!scales.empty()) pmeta["scales"] = scales.dump();
    const fs::path pfile = work / (tag + ".patch.safetensors");
    const fs::path pdir = work / (tag + "_dir");
    const fs::path peft = work / (tag + "_peft");
    write_st(pfile, pmeta, p_tensors);
    write_st(pdir / "adapter.patch.safetensors", pmeta, p_tensors);
    write_st(peft / "adapter_model.safetensors", {{"format", "pt"}}, f_tensors);
    const json cfg = {{"peft_type", "LORA"}, {"r", 1}, {"lora_alpha", 1.0}, {"use_rslora", false},
                      {"rank_pattern", rank_pat}, {"alpha_pattern", alpha_pat}};
    std::ofstream(peft / "adapter_config.json") << cfg.dump();
    return {pfile, pdir, peft};
  };
  auto last_logits = [&](Engine& e, const std::vector<int32_t>& p, int chunk) {
    Session s(&e);
    std::string err;
    if (!s.init(&err)) throw std::runtime_error("packed_patch_lora_e2e Session::init: " + err);
    GenerateRequest req;
    req.prompt = p;
    req.max_new_tokens = 1;
    req.ignore_eos = true;
    GenerateResult res;
    if (generate(s, req, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
      throw std::runtime_error("packed_patch_lora_e2e prefill: " + err);
    const int last_pass = int((p.size() - 1) % size_t(chunk)) + 1;
    const int row = backend == "cuda" ? 0 : last_pass - 1;
    std::vector<float> z(static_cast<size_t>(e.model().desc().vocab));
    if (e.api()->logits(s.seq(), row, z.data()) != 0)
      throw std::runtime_error(std::string("packed_patch_lora_e2e logits: ") + e.api()->last_error());
    return z;
  };
  auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
      worst = std::max(worst, double(std::fabs(double(a[i]) - double(b[i]))));
    return worst;
  };
  auto same_bits = [](const std::vector<float>& a, const std::vector<float>& b) {
    return !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  };

  // 1. Qwen3 Q8_0 GGUF (quant_Q8_0.gguf): mixed 4+8, 8-bit-only, 4-bit-only, high-rank 37+1=38 > 32 on MLP gate.
  {
    const std::string model = dir + "/quant_Q8_0.gguf";
    const std::vector<ModSpec> qwen3_mods = {{"layers.0.self_attn.q_proj", 256, 256, 3, 1, 1.0},
                                             {"layers.0.self_attn.v_proj", 256, 64, 0, 2, 0.5},
                                             {"layers.0.self_attn.o_proj", 256, 256, 5, 0, 1.0},
                                             {"layers.0.mlp.gate_proj", 256, 256, 37, 1, 0.25},
                                             {"layers.0.mlp.down_proj", 256, 256, 7, 1, 0.5}};
    const auto [pfile, pdir, peft] = make_pair("qwen3_q8", qwen3_mods, 15901u, /*pow2_scales=*/true);
    const auto [arb_file, arb_dir, arb_peft] = make_pair("qwen3_q8_arb", qwen3_mods, 15905u, /*pow2_scales=*/false);
    (void)arb_peft;
    std::vector<int32_t> prompt;
    for (int i = 0; i < 70; ++i) prompt.push_back(20 + i);
    if (backend == "cpu_ref") {
      auto ref_peft = engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = peft.string()});
      auto ref_file = engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = pfile.string()});
      auto ref_dir = engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = pdir.string()});
      const auto z_peft = last_logits(*ref_peft, prompt, 64);
      const auto z_file = last_logits(*ref_file, prompt, 64);
      const auto z_dir = last_logits(*ref_dir, prompt, 64);
      check(max_abs_diff(z_file, z_peft) < 1e-5,
            "patch-packed-1 quant_Q8_0 (cpu_ref file): matches exact unpacked F32 PEFT (diff=" +
                std::to_string(max_abs_diff(z_file, z_peft)) + ")");
      check(same_bits(z_file, z_dir), "patch-packed-1 quant_Q8_0 (cpu_ref): file and single-file dir bit-identical");
      const auto tok_peft = tokens_of(*ref_peft, prompt, 12);
      const auto tok_file = tokens_of(*ref_file, prompt, 12);
      check(same_tokens(tok_file, tok_peft), "patch-packed-1 quant_Q8_0 (cpu_ref): greedy tokens match unpacked F32 PEFT");
      check(same_tokens(tokens_of(*ref_file, prompt, 12, true), tokens_of(*ref_peft, prompt, 12, true)),
            "patch-packed-1 quant_Q8_0 (cpu_ref): seeded sampled tokens match unpacked F32 PEFT");
      // Non-power-of-2 arbitrary BF16 mantissa scales: file and single-file dir match bit-for-bit on cpu_ref.
      auto ref_arb_f = engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = arb_file.string()});
      auto ref_arb_d = engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = arb_dir.string()});
      check(same_bits(last_logits(*ref_arb_f, prompt, 64), last_logits(*ref_arb_d, prompt, 64)),
            "patch-packed-1 quant_Q8_0 arbitrary BF16 scales (cpu_ref): file and dir bit-identical");
    } else {
      for (const auto& [label, pf] :
           std::vector<std::pair<std::string, fs::path>>{{"pow2", pfile}, {"arbitrary-bf16", arb_file}}) {
        const auto want = tokens_of(*engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = pf.string()}),
                                    prompt, 24);
        for (const int chunk : {16, 128}) {  // chunk=16 exercises R<=16 LoraGlu; chunk=128 exercises R=70>64 tiled up
          auto fused_e = engine(model, backend, {.prefill_chunk = chunk, .options = "fusion=1", .lora_file = pf.string()});
          auto unfused_e = engine(model, backend, {.prefill_chunk = chunk, .options = "fusion=0", .lora_file = pf.string()});
          const auto fz = last_logits(*fused_e, prompt, chunk);
          const auto uz = last_logits(*unfused_e, prompt, chunk);
          check(same_bits(fz, uz), "patch-packed-1 quant_Q8_0 (" + label + ", " + backend + ", chunk=" +
                                       std::to_string(chunk) + "): fusion=1 == fusion=0 bit-identical logits (diff=" +
                                       std::to_string(max_abs_diff(fz, uz)) + ")");
          check(same_tokens(tokens_of(*fused_e, prompt, 12), tokens_of(*unfused_e, prompt, 12)),
                "patch-packed-1 quant_Q8_0 (" + label + ", " + backend + ", chunk=" + std::to_string(chunk) +
                    "): fusion=1 == fusion=0 greedy tokens");
          const int agree = forced_agreement(*fused_e, prompt, want);
          check(agree >= 22, "patch-packed-1 quant_Q8_0 (" + label + ", " + backend + ", chunk=" +
                                 std::to_string(chunk) + "): teacher-forced agreement with cpu_ref (" +
                                 std::to_string(agree) + "/24)");
        }
      }
    }
  }

  // 2. Qwen3.5 GGUF (tiny_q8.gguf): intra-block GROUPED->TILED nibble/byte permutation on gdn.{a,b} (out=4 <= 64)
  //    + MLP + Attn.{v,o}, plus clean block-crossing refusal on CUDA for hd=32 q_proj (FLYX_GATE_PER_HEAD -> AFTER_Q).
  {
    const std::string model = dir + "/tiny_q8.gguf";
    const std::vector<int32_t> prompt = {3, 17, 42, 7, 19, 55, 11, 23, 31, 9, 14, 28, 37, 45, 51, 60, 12, 24, 33, 48};
    const auto [pfile, pdir, peft] = make_pair("qwen35_gguf",
                                               {{"layers.0.linear_attn.in_proj_a", 64, 4, 3, 1, 1.0},
                                                {"layers.0.linear_attn.in_proj_b", 64, 4, 0, 2, 0.75},
                                                {"layers.0.mlp.gate_proj", 64, 128, 5, 1, 0.5},
                                                {"layers.0.mlp.up_proj", 64, 128, 0, 3, 0.5},
                                                {"layers.0.mlp.down_proj", 128, 64, 7, 0, 0.5},
                                                {"layers.3.self_attn.v_proj", 64, 64, 3, 1, 0.5},
                                                {"layers.3.self_attn.o_proj", 128, 64, 1, 1, 0.5}},
                                               15902u);
    if (backend == "cpu_ref") {
      auto ref_peft = engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = peft.string()});
      auto ref_file = engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = pfile.string()});
      const auto z_peft = last_logits(*ref_peft, prompt, 64);
      const auto z_file = last_logits(*ref_file, prompt, 64);
      check(max_abs_diff(z_file, z_peft) < 1e-5,
            "patch-packed-1 tiny_q8 Qwen3.5 GGUF (cpu_ref): matches unpacked F32 PEFT incl. GDN permutation (diff=" +
                std::to_string(max_abs_diff(z_file, z_peft)) + ")");
      check(same_tokens(tokens_of(*ref_file, prompt, 12), tokens_of(*ref_peft, prompt, 12)),
            "patch-packed-1 tiny_q8 Qwen3.5 GGUF (cpu_ref): greedy tokens match unpacked F32 PEFT");
    } else {
      auto fused_e = engine(model, backend, {.prefill_chunk = 16, .options = "fusion=1", .lora_file = pfile.string()});
      auto unfused_e = engine(model, backend, {.prefill_chunk = 16, .options = "fusion=0", .lora_file = pfile.string()});
      check(same_bits(last_logits(*fused_e, prompt, 16), last_logits(*unfused_e, prompt, 16)),
            "patch-packed-1 tiny_q8 Qwen3.5 GGUF (" + backend + "): fusion=1 == fusion=0 bit-identical logits");
      const auto want = tokens_of(*engine(model, "cpu_ref", {.prefill_chunk = 16, .lora_file = pfile.string()}),
                                  prompt, 16);
      const int agree = forced_agreement(*fused_e, prompt, want);
      check(agree >= 14, "patch-packed-1 tiny_q8 Qwen3.5 GGUF (" + backend +
                             "): teacher-forced agreement with cpu_ref (" + std::to_string(agree) + "/16)");
    }

    // Block-crossing GGUF permutation (hd=32 FLYX_GATE_PER_HEAD -> AFTER_Q): cpu_ref decodes exact; CUDA refuses cleanly.
    const auto [cross_file, cross_dir, cross_peft] =
        make_pair("qwen35_cross", {{"layers.3.self_attn.q_proj", 64, 256, 3, 1, 1.0}}, 15903u);
    (void)cross_dir;
    if (backend == "cpu_ref") {
      auto r_peft = engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = cross_peft.string()});
      auto r_file = engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = cross_file.string()});
      check(max_abs_diff(last_logits(*r_file, prompt, 64), last_logits(*r_peft, prompt, 64)) < 1e-5,
            "patch-packed-1 tiny_q8 hd=32 q_proj (cpu_ref): matches unpacked F32 PEFT");
    } else {
      const std::string why = refusal(model, backend, {.lora_file = cross_file.string()});
      check(why.find("64-element quantization blocks") != std::string::npos,
            "patch-packed-1 tiny_q8 hd=32 q_proj (" + backend + "): block-crossing permutation refused (" + why + ")");
    }
  }

  // 3. Qwen3.5 .flyx (tiny_gdn128.flyx): full GDN (qkv/z/a/out, dv=128) + Attn (k/v/o; hd=32 q_proj block-crossing
  //    refusal is checked in case 2) + high-rank MLP (gate r=36, down) + Gate 4 DFlash2 speculative decoding parity.
  {
    const std::string model = dir + "/tiny_gdn128.flyx";
    const std::vector<int32_t> prompt = {3, 17, 42, 7, 19, 55, 11, 23, 31, 9, 14, 28, 37, 45, 51, 60, 12, 24, 33, 48};
    const auto [pfile, pdir, peft] = make_pair("qwen35_gdn128",
                                               {{"layers.0.linear_attn.in_proj_qkv", 64, 512, 5, 1, 0.5},
                                                {"layers.0.linear_attn.in_proj_z", 64, 256, 3, 0, 0.5},
                                                {"layers.0.linear_attn.in_proj_a", 64, 2, 1, 1, 0.5},
                                                {"layers.0.linear_attn.out_proj", 256, 64, 3, 1, 0.5},
                                                {"layers.3.self_attn.k_proj", 64, 64, 5, 1, 0.5},
                                                {"layers.3.self_attn.v_proj", 64, 64, 0, 3, 0.5},
                                                {"layers.3.self_attn.o_proj", 128, 64, 7, 1, 0.5},
                                                {"layers.3.mlp.gate_proj", 64, 128, 35, 1, 0.25},
                                                {"layers.3.mlp.down_proj", 128, 64, 3, 1, 0.5}},
                                               15904u);
    (void)pdir;
    if (backend == "cpu_ref") {
      auto ref_peft = engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = peft.string()});
      auto ref_file = engine(model, "cpu_ref", {.prefill_chunk = 64, .lora_file = pfile.string()});
      check(max_abs_diff(last_logits(*ref_file, prompt, 64), last_logits(*ref_peft, prompt, 64)) < 1e-5,
            "patch-packed-1 tiny_gdn128 (cpu_ref): matches unpacked F32 PEFT across all Qwen3.5 block kinds");
      check(same_tokens(tokens_of(*ref_file, prompt, 12), tokens_of(*ref_peft, prompt, 12)),
            "patch-packed-1 tiny_gdn128 (cpu_ref): greedy tokens match unpacked F32 PEFT");
    } else {
      auto plain = engine(model, backend, {.prefill_chunk = 64, .options = "fusion=1", .lora_file = pfile.string()});
      auto unfused = engine(model, backend, {.prefill_chunk = 64, .options = "fusion=0", .lora_file = pfile.string()});
      auto drafted = engine(model, backend,
                            {.speculative = true, .prefill_chunk = 64, .drafter = "dflash2",
                             .lora_file = pfile.string()});
      check(same_bits(last_logits(*plain, prompt, 64), last_logits(*unfused, prompt, 64)),
            "patch-packed-1 tiny_gdn128 (" + backend + "): fusion=1 == fusion=0 bit-identical logits");
      check(same_tokens(tokens_of(*drafted, prompt, 16), tokens_of(*plain, prompt, 16)),
            "patch-packed-1 tiny_gdn128 (" + backend + "): Gate 4 DFlash2 greedy matches plain");
      check(same_tokens(tokens_of(*drafted, prompt, 16, true), tokens_of(*plain, prompt, 16, true)),
            "patch-packed-1 tiny_gdn128 (" + backend + "): Gate 4 DFlash2 seeded sampling matches plain");
    }
  }
}

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc != 3 && argc != 4) return 2;
  const std::string dir = argv[1], backend = argv[2];
  tested = backend;
  if (argc > 3 && std::string(argv[3]) == "load-reads") {  // gguf_cuda_load_reads
    if (backend != "cuda") return 2;
    try {
      gpt_oss_load_reads(dir);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 1;
    }
    return flyx::test::finish("gguf_e2e_test load reads");
  }
  if (argc > 3 && std::string(argv[3]) == "q8-fusion") {  // gguf_cuda_q8_fusion
    if (backend == "cpu_ref") return 2;
    try {
      q8_fusion(dir, backend);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 1;
    }
    return flyx::test::finish("gguf_e2e_test q8-fusion");
  }
  if (argc > 3 && std::string(argv[3]) == "nemotron-h") {  // this model alone (gguf_nemotron_h_*)
    try {
      nemotron_h(dir, backend);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 1;
    }
    return flyx::test::finish("gguf_e2e_test nemotron-h");
  }
  if (argc > 3) tested_options = argv[3];
  try {
    golden(dir, backend);
    split_shards(dir, backend);
    explicit_head_dim(dir, backend);
    split_mtp(dir, backend);
    one_file(dir, backend);
    dflash_file(dir, backend);
    dspine_file(dir, backend);
    tier_mixes(dir, backend);
    prefill_chunk_range(dir, backend);
    gpt_oss(dir, backend);
    gpt_oss_passes(dir, backend);
    gpt_oss_thinking_budget(dir, backend);
    if (backend == "cuda") gpt_oss_placed(dir);
    gemma4_dense(dir, backend);
    gemma4_moe(dir, backend);
    gemma4_moe_nvfp4(dir, backend);
    gemma4_flyx(dir, backend);
    gemma4_passes(dir, backend);
    gemma4_assistant(dir, backend);
    {  // A projector beside a model whose vision this build does not read: said before the file is opened as one.
      const auto why = refusal(dir + "/tiny_gemma4.gguf", backend, {.mmproj_file = dir + "/mmproj-tiny.gguf"});
      check(why.find("reads no vision projector beside a gemma4 model") != std::string::npos,
            "tiny gemma4: --mmproj refused, as a projector (" + why + ")");
    }
    muse_glimmer(dir, backend);
    muse_glimmer_lora(dir, backend);
    muse_glimmer_vision(dir, backend);
    gemma4_e(dir, backend);
    if (backend == "cuda") {
      gemma4_placed(dir);
      gemma4_cuda_auto_assistant(dir);
      gemma4_head_dim_512(dir, backend);
      gemma4_head_dim_512_assistant(dir, backend);
    }
    if (backend != "cpu_ref") packed(dir, backend);
    if (backend != "cpu_ref") packed_lora(dir, backend);
    packed_patch_lora_e2e(dir, backend);
    if (backend != "cpu_ref") nvfp4_inputs(dir, backend);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return flyx::test::finish("gguf_e2e_test");
}
