// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How far one setting's next-token distributions are from another's, position by position, on texts fed to the model
// token by token (teacher forcing): KL divergence, top-1 agreement, perplexity.
//
//   kld MODEL --text FILE [--text FILE ...] [--tokens N] [--start S] [--backend-options O] [--activations exact]
//       [-v | --verbose]       show backend diagnostics, including CPU expert visits
//       [--shard F[,F...]]      more files of a GGUF model, as flyx run takes them (repeatable; also --ple-file)
//       [--kv fp8|nvfp4|16]     the K/V cache's format (what the load takes otherwise)
//       [--kv-method M]         how rounds read it (exact, strata[:BITS])
//       [--kv-gpu N]            positions of K/V the GPU keeps (the engine's choice otherwise)
//       [--kv-ram GB]           host memory for K/V the GPU does not hold (the engine's default otherwise)
//       [--ctx N]               context length (default: auto)
//       [--prefill-chunk N]     prefill chunk size (default: auto)
//       [--prefill-sub-rows N]  compare both explicit CUDA orders at each --start depth, without --save or --ref
//       [--prefill-ref-width N] the pass_by_pass reference arm's pass rows (default: the width, at most 16384)
//       [--workspace-csv FILE]  quote every width through --ctx in the layer-major comparison
//       [--mmproj FILE]         multimodal vision projector GGUF
//       [--lora DIR]            a LoRA adapter as Hugging Face PEFT saves it (EngineOptions::lora_file)
//       [--image FILE ...]      pair each --text (assistant reply) 1:1 with an image prompt
//       [--prompt TEXT]         user prompt sent with each --image (default: "Describe this image in detail.")
//       [--chat-template FILE]  a Jinja chat template in place of the model file's (for --image)
//       [--no-think]            disable thinking in multimodal chat template
//       [--vision-device D]     disk | host | gpu | auto (default: disk)
//       [--vision-quant Q]      q8 | exact | nvfp4 (default: q8)
//       --save REF.bin          the distributions, for comparisons against them
//       --ref REF.bin           compare with a file --save wrote (the same model's vocabulary, texts and tokens)
//       --ref-llama-cpp FILE    compare with llama.cpp's distributions: a file `llama-perplexity -f TEXT -c N
//                               --kl-divergence-base FILE` wrote (repeatable; its tokens and positions in place of
//                               --text, --start and --tokens)
//
// Each text is read as a document from its start (Engine::document_tokens: the bos token first where the model's
// chat template opens every conversation with it).  A fresh session prefills its first S tokens, then every position
// up to S + N is one plain round (one row: the kernels plain decoding runs, and by rule 4 every round's rows, bit for
// bit) whose input is the text's token, whatever the model chose (rewind() puts the text's token in).  --save writes,
// per position, the log-probabilities over the vocabulary (float32) after a header with the texts' tokens; --ref
// prints, per text and in all: the mean KL divergence D(ref || this) and its 90th / 99th percentiles, how often both
// put the same token first, and each one's perplexity on the text.
//
// --ref-llama-cpp teacher forces the file's tokens at llama.cpp's positions (bench/quality/llama_kld_base.h): each
// chunk of N tokens is read as above from position 0 by a fresh session (the bos in place of its first token where
// llama.cpp's vocabulary added one: the file then starts with it, a special token), its first N/2 prefilled, then a
// plain round at each position N/2 .. N-2, held to llama.cpp's record of that position.  It prints, per chunk and in
// all: the mean KL divergence D(llama.cpp || this) over the entries above log-probability -16, llama.cpp's
// --kl-divergence cut (its own sum takes the same ones), its 90th / 99th percentiles, how often both put the same token
// first, and each one's perplexity on the chunks' second halves (llama.cpp's read from the file as its --kl-divergence
// reads it: a next token below the floor counts as the floor).  The two engines run the same model file at their own
// defaults unless told otherwise; a KL number goes with llama.cpp's commit and both command lines.
//
// --image prints a line an image: its tokens in the prompt, its tokens at its own size (the model's resize rule with no
// budget) and the prompt's length.  It takes fewer where its budget shrank it: the GPU's memory's, or the context's
// (--ctx): an image gets at most half of what the context leaves a prompt (Engine::image_token_budget_for), so at the
// default context, 2048 up to 1024 --tokens, one of more than 888 tokens is shrunk.  A comparison with an engine that
// took it whole would then compare two images.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <memory>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>
#include <vector>

#include "apps/common/engine_flags.h"
#include "bench/quality/llama_kld_base.h"
#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/request.h"
#include "core/interfaces/vision.h"
#include "core/session/session.h"
#include "core/vision/image.h"

using namespace flyx;

namespace {

constexpr char kMagic[8] = {'F', 'L', 'Y', 'X', 'K', 'L', 'D', '1'};

// log-softmax in double, written as float
void log_softmax(const std::vector<float>& z, std::vector<float>* out) {
  double m = -INFINITY;
  for (float v : z) m = std::max(m, double(v));
  double sum = 0;
  for (float v : z) sum += std::exp(double(v) - m);
  const double lse = m + std::log(sum);
  out->resize(z.size());
  for (size_t i = 0; i < z.size(); ++i) (*out)[i] = float(double(z[i]) - lse);
}

double percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, size_t(q * double(v.size())))];
}

// The tokens an image takes at its own size: the model's resize rule with no budget (the vision adapter's default).  The
// engine has vision (Engine::has_vision, which main requires of --image).
bool image_tokens_at_own_size(const Engine& e, const interfaces::ImageInput& img, int* tokens, std::string* err) {
  const interfaces::VisionAdapter* vis = e.model().vision();
  interfaces::RgbImage rgb;
  interfaces::PreparedMedia own;
  if (!vision::decode_image_bytes(img.bytes.data(), img.bytes.size(), &rgb, err, vis->alpha_background()) ||
      !vis->preprocess(rgb, 0, &own, err))
    return false;
  *tokens = int(own.tokens.size());
  return true;
}

// A fresh session's first n tokens of t, prefilled as generation prefills a prompt (the token it chooses after them
// is replaced by the first forced position's).
bool prefill(Session& s, const std::vector<int32_t>& t, int n, std::string* err) {
  GenerateRequest rq;
  rq.prompt.assign(t.begin(), t.begin() + n);
  rq.max_new_tokens = 1;
  rq.ignore_eos = true;
  GenerateResult res;
  return generate(s, rq, TextSink{}, &res, err) == 0;
}

// One teacher-forced position: the text's token as the input at pos, whatever the model chose there (rewind puts it
// in), through a plain round; the head's logits into *z and their log-probabilities into *lp.
bool forced_position(const flyx_backend_api* api, flyx_plan* plain, flyx_seq* seq, int pos, int32_t token,
                     std::vector<float>* z, std::vector<float>* lp) {
  flyx_gen_params g{};
  g.top_p = 1.f;
  flyx_round_result r{};
  if (api->rewind(seq, pos, token) != 1 || api->launch(plain, seq, &g) != 0 || api->read(seq, &r) != 0 ||
      api->logits(seq, 0, z->data()) != 0)
    return false;
  log_softmax(*z, lp);
  return true;
}

// Run both orders on the same open model, so each expert and dense layer keeps the same placement.
int compare_prefill(Engine& e, const std::vector<std::string>& texts, const std::vector<int>& depths, int width,
                    int sub_rows, int ref_width, int ctx, int tokens, const std::string& workspace_csv) {
  const auto* api = e.api();
  if (!api->prefill_carried_workspace) throw std::runtime_error("backend cannot quote a prefill's row buffers");
  const auto nodes = e.model().prefill_program();
  flyx_program prog{FLYX_PHASE_PREFILL, 0, width, int32_t(nodes.size()), nodes.data()};
  prog.order = FLYX_PROGRAM_ORDER_LAYER_BY_LAYER;
  prog.sub_rows = sub_rows;
  if (!workspace_csv.empty()) {
    std::ofstream csv(workspace_csv);
    if (!csv) throw std::runtime_error("cannot open workspace CSV: " + workspace_csv);
    csv << "rows,sub_rows,carried_bytes,carried_bytes_per_row\n";
    for (int rows = 1; rows <= ctx; ++rows) {
      prog.max_rows = rows;
      uint64_t bytes = 0, carry = 0;
      if (api->prefill_carried_workspace(e.bmodel(), &prog, &bytes, &carry))
        throw std::runtime_error(api->last_error());
      csv << rows << ',' << sub_rows << ',' << bytes << ',' << carry << '\n';
    }
    if (!csv) throw std::runtime_error("cannot write workspace CSV: " + workspace_csv);
  }
  prog.max_rows = width;
  auto lower = [&] {
    flyx_plan* p = nullptr;
    if (api->lower(e.bmodel(), &prog, &p)) throw std::runtime_error(api->last_error());
    return std::unique_ptr<flyx_plan, decltype(api->plan_free)>(p, api->plan_free);
  };
  auto layer = lower();
  // The CUDA per-launch cap (16,384 rows) bounds a sub-pass and a pass_by_pass pass, not a layer_by_layer pass, which
  // may be as wide as the context: the reference arm takes the widest pass_by_pass pass there is, the same bits.
  const int pass_width = ref_width > 0 ? ref_width : std::min(width, 16384);
  prog.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  prog.sub_rows = 0;
  prog.max_rows = pass_width;
  auto pass = lower();
  flyx_plan* round = nullptr;
  for (size_t i = 0; i < e.widths().size(); ++i)
    if (e.widths()[i] == 0) round = e.round_plan(i);
  if (!round) throw std::runtime_error("no plain round plan");
  struct Result {
    double ms;
    int64_t start_epoch_ms;
    std::vector<int32_t> ids;
    std::vector<std::vector<float>> logits;
  };
  using Clock = std::chrono::steady_clock;
  auto run = [&](flyx_plan* plan, int arm_width, const std::vector<int32_t>& prompt, int depth) {
    Session s(&e);
    std::string err;
    if (!s.init(&err)) throw std::runtime_error("session: " + err);
    const auto begin = Clock::now();
    const int64_t start_epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    flyx_gen_params g{};
    g.top_p = 1.f;
    g.limit = ctx;
    flyx_round_result reply{};
    for (int at = 0; at < depth;) {
      const int rows = std::min(arm_width, depth - at);
      if (api->prefill(plan, s.seq(), prompt.data() + at, rows, at + rows == depth ? &g : nullptr))
        throw std::runtime_error(api->last_error());
      at += rows;
    }
    if (api->read(s.seq(), &reply)) throw std::runtime_error(api->last_error());
    Result out{std::chrono::duration<double, std::milli>(Clock::now() - begin).count(), start_epoch_ms};
    for (int i = 0; i < tokens; ++i) {
      if (i && (api->launch(round, s.seq(), &g) || api->read(s.seq(), &reply)))
        throw std::runtime_error(api->last_error());
      out.ids.push_back(reply.tokens[0]);
      auto& row = out.logits.emplace_back(size_t(e.model().desc().vocab));
      if (api->logits(s.seq(), 0, row.data())) throw std::runtime_error(api->last_error());
    }
    return out;
  };
  int failed = 0;
  for (const auto& path : texts) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open prompt: " + path);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const auto prompt = e.document_tokens(text);
    for (int depth : depths) {
      if (depth < 1 || int(prompt.size()) < depth || int64_t(depth) + tokens + FLYX_MAX_ROWS > ctx)
        throw std::runtime_error("prompt or context too short for " + std::to_string(depth) + " rows");
      const Result base = run(pass.get(), pass_width, prompt, depth),
                   candidate = run(layer.get(), width, prompt, depth);
      double total_kl = 0, max_logit_diff = 0;
      int exact = 0, same_tokens = 0;
      std::vector<float> ref, lp;
      for (int i = 0; i < tokens; ++i) {
        const auto& a = base.logits[i];
        const auto& b = candidate.logits[i];
        exact += std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        same_tokens += base.ids[i] == candidate.ids[i];
        log_softmax(a, &ref);
        log_softmax(b, &lp);
        double kl = 0;
        for (size_t j = 0; j < a.size(); ++j) {
          kl += std::exp(double(ref[j])) * (double(ref[j]) - lp[j]);
          max_logit_diff = std::max(max_logit_diff, std::abs(double(a[j]) - b[j]));
        }
        total_kl += std::max(0., kl);
      }
      std::printf("prefill_compare text=%s depth=%d width=%d sub_rows=%d pass_by_pass_width=%d pass_by_pass_ms=%.3f layer_by_layer_ms=%.3f "
                  "kl_mean=%.17g max_logit_diff=%.17g exact_logits=%d/%d greedy_tokens=%d/%d "
                  "pass_by_pass_start_epoch_ms=%lld layer_by_layer_start_epoch_ms=%lld\n",
                  path.c_str(), depth, width, sub_rows, pass_width, base.ms, candidate.ms, total_kl / tokens, max_logit_diff,
                  exact, tokens, same_tokens, tokens, static_cast<long long>(base.start_epoch_ms),
                  static_cast<long long>(candidate.start_epoch_ms));
      for (const auto* result : {&base, &candidate}) {
        std::printf("%s_ids", result == &base ? "pass_by_pass" : "layer_by_layer");
        for (int id : result->ids) std::printf(" %d", id);
        std::puts("");
      }
      std::fflush(stdout);
      failed |= exact != tokens || same_tokens != tokens;
    }
  }
  return failed;
}

struct Totals {
  std::vector<double> kl;
  long same_top = 0, n = 0;
  double nll = 0, nll_ref = 0;
  void add(const Totals& o) {
    kl.insert(kl.end(), o.kl.begin(), o.kl.end());
    same_top += o.same_top;
    nll += o.nll;
    nll_ref += o.nll_ref;
    n += o.n;
  }
  void print(const std::string& name, const char* ref_name = "ref") const {
    double mean = 0;
    for (double k : kl) mean += k;
    mean /= std::max<size_t>(1, kl.size());
    std::printf("%-28s %6ld positions  KL mean %.5f  p90 %.5f  p99 %.5f  same top-1 %6.2f%%  ppl %.4f (%s %.4f)\n",
                name.c_str(), n, mean, percentile(kl, 0.9), percentile(kl, 0.99),
                100.0 * double(same_top) / double(n), std::exp(nll / double(n)), ref_name,
                std::exp(nll_ref / double(n)));
  }
};

// --ref-llama-cpp: every chunk of every file, teacher forced at llama.cpp's positions and held to its records there.
int compare_llama_cpp(Engine& e, flyx_plan* plain, std::vector<bench::LlamaKldBase>& bases) {
  const auto* api = e.api();
  const int V = e.model().desc().vocab;
  Totals all;
  std::vector<float> z(size_t(V), 0.f), lp;
  bench::LlamaKldRecord record;
  std::string err;
  for (auto& base : bases) {
    if (base.n_vocab() != V) {
      std::fprintf(stderr, "kld: %s holds distributions over %d tokens; the model's vocabulary has %d\n",
                   base.path().c_str(), base.n_vocab(), V);
      return 1;
    }
    // llama-perplexity reads special tokens in its text as text: a special token first is the bos its vocabulary
    // adds, which it puts in place of every chunk's first token.
    const int32_t bos = e.tokenizer().special(base.first_token()) ? base.first_token() : -1;
    const std::string start = bos >= 0 ? "from token " + std::to_string(bos) + ", the bos" : "as the file holds it";
    std::printf("%s: llama.cpp's distributions on %d chunks of %d tokens, positions %d..%d of each; each chunk read "
                "%s\n",
                base.path().c_str(), base.n_chunk(), base.n_ctx(), base.first(), base.first() + base.positions() - 1,
                start.c_str());
    for (int32_t c = 0; c < base.n_chunk(); ++c) {
      const auto t = base.chunk_tokens(c, bos);
      Session s(&e);
      if (!s.init(&err) || !prefill(s, t, base.first(), &err)) {
        std::fprintf(stderr, "kld: %s chunk %d: %s\n", base.path().c_str(), c, err.c_str());
        return 1;
      }
      Totals one;
      for (int32_t i = 0; i < base.positions(); ++i) {
        const int32_t pos = base.first() + i;
        if (!forced_position(api, plain, s.seq(), pos, t[size_t(pos)], &z, &lp)) {
          std::fprintf(stderr, "kld: %s chunk %d, position %d: %s\n", base.path().c_str(), c, pos, api->last_error());
          return 1;
        }
        if (!base.next(&record, &err)) {
          std::fprintf(stderr, "kld: %s\n", err.c_str());
          return 1;
        }
        const auto at = bench::compare_position(record, lp.data(), t[size_t(pos) + 1]);
        one.kl.push_back(at.kl);
        one.same_top += at.same_top;
        one.nll += at.nll;
        one.nll_ref += at.nll_base;
        ++one.n;
      }
      one.print(base.path() + " #" + std::to_string(c), "llama.cpp");
      all.add(one);
      std::fflush(stdout);
    }
  }
  all.print("all", "llama.cpp");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: kld MODEL --text FILE [--text FILE ...] [--tokens N] [--start S] [--backend-options O] "
                         "[--activations exact] [-v] (--save REF.bin | --ref REF.bin)\n"
                         "       kld MODEL --ref-llama-cpp FILE [--ref-llama-cpp FILE ...] [--backend-options O] "
                         "[-v]\n");
    return 2;
  }
  const std::string model = argv[1];
  std::vector<std::string> texts, images, llama_refs, shards;
  bool positions_given = false;
  std::string save, ref, activations, backend_options, kv, kv_method;
  std::string mmproj, lora, vision_device, vision_quant, chat_template, prompt_text = "Describe this image in detail.";
  int kv_gpu = -1;
  double kv_ram = -1;
  int tokens = 1024, start = 32, ctx = 0, prefill_chunk = 0, sub_rows = 0, ref_width = 0;
  int verbose = 0;
  std::vector<int> depths;
  std::string workspace_csv;
  bool enable_thinking = true;
  for (int i = 2; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "-v" || k == "--verbose") {
      ++verbose;
      continue;
    }
    if (k == "--no-think") {
      enable_thinking = false;
      continue;
    }
    if (i + 1 >= argc) {
      std::fprintf(stderr, "kld: missing value for %s\n", k.c_str());
      return 2;
    }
    const std::string v = argv[++i];
    if (k == "--text") texts.push_back(v);
    else if (k == "--image") images.push_back(v);
    else if (k == "--prompt") prompt_text = v;
    else if (k == "--mmproj") mmproj = v;
    else if (k == "--chat-template") chat_template = v;
    else if (k == "--lora") lora = v;
    else if (k == "--vision-device") vision_device = v;
    else if (k == "--vision-quant") vision_quant = v;
    else if (k == "--tokens") {
      tokens = std::atoi(v.c_str());
      positions_given = true;
    } else if (k == "--start") {
      start = std::atoi(v.c_str());
      depths.push_back(start);
      positions_given = true;
    }
    else if (k == "--ctx") ctx = std::atoi(v.c_str());
    else if (k == "--prefill-chunk") prefill_chunk = std::atoi(v.c_str());
    else if (k == "--prefill-sub-rows") sub_rows = std::atoi(v.c_str());
    else if (k == "--prefill-ref-width") ref_width = std::atoi(v.c_str());
    else if (k == "--workspace-csv") workspace_csv = v;
    else if (k == "--save") save = v;
    else if (k == "--ref") ref = v;
    else if (k == "--ref-llama-cpp") llama_refs.push_back(v);
    else if (k == "--activations") activations = v;
    else if (k == "--backend-options") backend_options = v;
    else if (k == "--shard" || k == "--ple-file") apps::add_shard_files(v, &shards);
    else if (k == "--kv") kv = v;
    else if (k == "--kv-method") kv_method = v;
    else if (k == "--kv-gpu") {
      const auto parsed = std::from_chars(v.data(), v.data() + v.size(), kv_gpu);
      if (parsed.ec != std::errc{} || parsed.ptr != v.data() + v.size() || kv_gpu < 0) {
        std::fprintf(stderr, "kld: --kv-gpu takes a count of K/V positions, 0 or more (got %s)\n", v.c_str());
        return 2;
      }
    }
    else if (k == "--kv-ram") kv_ram = std::atof(v.c_str());
    else {
      std::fprintf(stderr, "kld: unknown flag %s\n", k.c_str());
      return 2;
    }
  }
  if (sub_rows != 0 && (sub_rows < 1 || depths.empty() || ctx <= 0 || prefill_chunk < 1 ||
                        tokens < 1 || !images.empty() || !save.empty() || !ref.empty())) {
    std::fprintf(stderr, "kld: prefill comparison requires text, --start, --ctx, --tokens and --prefill-chunk (sub_rows <= width; "
                         "sub_rows == width runs one sub-pass per layer)\n");
    return 2;
  }
  const bool llama = !llama_refs.empty();
  if (llama && (!texts.empty() || !images.empty() || positions_given || !save.empty() || !ref.empty() ||
                sub_rows != 0)) {
    std::fprintf(stderr, "kld: --ref-llama-cpp takes its tokens and positions from the file: no --text, --image, "
                         "--start, --tokens, --save, --ref or --prefill-sub-rows beside it\n");
    return 2;
  }
  if (!llama && (texts.empty() || (sub_rows == 0 && save.empty() == ref.empty()))) {
    std::fprintf(stderr, "kld: one --text at least, and --save or --ref (or --ref-llama-cpp alone)\n");
    return 2;
  }
  if (!images.empty() && images.size() != texts.size()) {
    std::fprintf(stderr, "kld: --image count (%zu) must match --text count (%zu)\n", images.size(), texts.size());
    return 2;
  }
  std::string err;
  // Each file's header and tokens are read (and its size checked) before the model loads.
  std::vector<bench::LlamaKldBase> bases(llama_refs.size());
  int llama_ctx = 0;
  for (size_t i = 0; i < llama_refs.size(); ++i) {
    if (!bases[i].open(llama_refs[i], &err)) {
      std::fprintf(stderr, "kld: %s\n", err.c_str());
      return 1;
    }
    llama_ctx = std::max(llama_ctx, int(bases[i].n_ctx()));
  }
  EngineOptions o;
  o.shards = shards;
  o.verbose = verbose;
  o.speculative = false;
  o.lookup = false;
  o.max_ctx = ctx > 0           ? ctx
              : llama           ? llama_ctx + 64
              : !images.empty() ? std::max(2048, tokens + 1024)
                                : start + tokens + 64;
  o.ctx_given = true;
  // A prefill comparison loads at a pass the backend takes whole; the layer_by_layer arm lowers its own wider one.
  if (prefill_chunk > 0)
    o.prefill_chunk = sub_rows != 0 ? (ref_width > 0 ? ref_width : std::min(prefill_chunk, 16384)) : prefill_chunk;
  o.activations = activations;
  if (!kv.empty()) {
    if (kv == "fp8") o.kv = FLYX_KV_FP8;
    else if (kv == "nvfp4") o.kv = FLYX_KV_NVFP4;
    else if (kv == "16") o.kv = FLYX_KV_16;
    else {
      std::fprintf(stderr, "kld: --kv fp8, nvfp4 or 16 (got %s)\n", kv.c_str());
      return 2;
    }
  }
  if (!kv_method.empty()) o.kv_method = kv_method;
  o.kv_gpu = kv_gpu;
  if (kv_ram >= 0) o.kv_ram = int64_t(kv_ram * 1e9);
  if (!mmproj.empty()) o.mmproj_file = mmproj;
  if (!chat_template.empty()) {
    std::ifstream f(chat_template, std::ios::binary);
    if (!f) {
      std::fprintf(stderr, "kld: cannot read %s\n", chat_template.c_str());
      return 1;
    }
    o.chat_template.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  }
  o.lora_file = lora;
  if (!vision_device.empty()) o.vision_device = vision_device;
  if (!vision_quant.empty()) o.vision_quant = vision_quant;
  if (images.empty() && mmproj.empty()) o.vision = false;
  o.backend_options = backend_options;
  Engine e;
  const auto load_begin = std::chrono::steady_clock::now();
  if (!e.load(model, o, &err)) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  if (sub_rows != 0) {
    std::printf("load_ms=%.3f\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_begin).count());
    try {
      return compare_prefill(e, texts, depths, prefill_chunk, sub_rows, ref_width, ctx, tokens, workspace_csv);
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "kld: %s\n", ex.what());
      return 1;
    }
  }
  if (!images.empty() && (!e.has_vision() || !e.chat().ok())) {
    std::fprintf(stderr, "kld: --image requires a model with a chat template and a loaded vision encoder\n");
    return 1;
  }
  const auto* api = e.api();
  const int V = e.model().desc().vocab;
  flyx_plan* plain = nullptr;
  for (size_t i = 0; i < e.widths().size(); ++i)
    if (e.widths()[i] == 0) plain = e.round_plan(i);
  if (!plain) {
    std::fprintf(stderr, "kld: no plain round plan\n");
    return 1;
  }
  if (llama) return compare_llama_cpp(e, plain, bases);

  // Tokenize texts: text-only mode needs start + tokens + 1; multimodal mode teacher-forces tokens + 1 reply tokens.
  const bool multimodal = !images.empty();
  const int need = multimodal ? (tokens + 1) : (start + tokens + 1);
  std::vector<std::vector<int32_t>> toks;
  for (const auto& path : texts) {
    std::ifstream f(path, std::ios::binary);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto t = multimodal ? e.tokenizer().encode(s) : e.document_tokens(s);
    if (t.size() < size_t(need)) {
      std::fprintf(stderr, "kld: %s has %zu tokens, fewer than %d\n", path.c_str(), t.size(), need);
      return 1;
    }
    t.resize(size_t(need));
    toks.push_back(std::move(t));
  }

  std::FILE* out = nullptr;
  std::FILE* in = nullptr;
  if (!save.empty()) {
    out = std::fopen(save.c_str(), "wb");
    if (!out) {
      std::fprintf(stderr, "kld: cannot write %s\n", save.c_str());
      return 1;
    }
    const int32_t head[3] = {V, int32_t(toks.size()), int32_t(toks[0].size())};
    std::fwrite(kMagic, 1, 8, out);
    std::fwrite(head, sizeof(int32_t), 3, out);
    for (const auto& t : toks) std::fwrite(t.data(), sizeof(int32_t), t.size(), out);
  } else {
    in = std::fopen(ref.c_str(), "rb");
    char magic[8] = {};
    int32_t head[3] = {};
    if (!in || std::fread(magic, 1, 8, in) != 8 || std::memcmp(magic, kMagic, 8) != 0 ||
        std::fread(head, sizeof(int32_t), 3, in) != 3 || head[0] != V || head[1] != int32_t(toks.size()) ||
        head[2] != int32_t(toks[0].size())) {
      std::fprintf(stderr, "kld: %s is not a file of these texts and this vocabulary\n", ref.c_str());
      return 1;
    }
    for (const auto& t : toks) {
      std::vector<int32_t> r(t.size());
      if (std::fread(r.data(), sizeof(int32_t), r.size(), in) != r.size() || r != t) {
        std::fprintf(stderr, "kld: %s holds other tokens\n", ref.c_str());
        return 1;
      }
    }
  }

  Totals all;
  std::vector<float> z(size_t(V), 0.f), lp, lr(size_t(V), 0.f);
  for (size_t ti = 0; ti < toks.size(); ++ti) {
    const auto& t = toks[ti];
    Session s(&e);
    if (!s.init(&err)) {
      std::fprintf(stderr, "session: %s\n", err.c_str());
      return 1;
    }
    int base_pos = start;
    int t_start = start;
    if (multimodal) {
      auto img = std::make_shared<interfaces::ImageInput>();
      if (!vision::load_image_file(images[ti], img.get(), &err)) {
        std::fprintf(stderr, "image %s: %s\n", images[ti].c_str(), err.c_str());
        return 1;
      }
      Request req;
      req.chat = true;
      req.chat_options.enable_thinking = enable_thinking;
      ChatMessage msg;
      msg.role = "user";
      msg.parts.push_back(interfaces::ContentPart::make_image(img));
      msg.parts.push_back(interfaces::ContentPart::make_text(prompt_text));
      req.messages.push_back(std::move(msg));
      RenderedChat rc;
      if (!render_request(e.chat(), e.tokenizer(), req, &rc, &err, false)) {
        std::fprintf(stderr, "render: %s\n", err.c_str());
        return 1;
      }
      PreparedRequest pr;
      if (!prepare_request(e, s, req, rc, &pr, &err)) {
        std::fprintf(stderr, "prepare: %s\n", err.c_str());
        return 1;
      }
      base_pos = int(pr.gen.prompt.size());
      t_start = 0;
      int own_tokens = 0;
      if (!image_tokens_at_own_size(e, *img, &own_tokens, &err)) {
        std::fprintf(stderr, "image %s: %s\n", images[ti].c_str(), err.c_str());
        return 1;
      }
      if (pr.gen.media_spans.size() != 1) {
        std::fprintf(stderr, "image %s: the prompt holds %zu images\n", images[ti].c_str(), pr.gen.media_spans.size());
        return 1;
      }
      std::printf("image %s: %d tokens (%d at its own size), prompt %d tokens\n", images[ti].c_str(),
                  pr.gen.media_spans[0].n_tokens, own_tokens, base_pos);
      pr.gen.max_new_tokens = 1;
      pr.gen.ignore_eos = true;
      GenerateResult res;
      if (generate(s, pr.gen, TextSink{}, &res, &err) != 0) {
        std::fprintf(stderr, "prefill: %s\n", err.c_str());
        return 1;
      }
    } else if (!prefill(s, t, start, &err)) {
      std::fprintf(stderr, "prefill: %s\n", err.c_str());
      return 1;
    }
    Totals one;
    for (int step = 0; step < tokens; ++step) {
      const int seq_pos = base_pos + step;
      const size_t ti_pos = size_t(t_start + step);
      if (!forced_position(api, plain, s.seq(), seq_pos, t[ti_pos], &z, &lp)) {
        std::fprintf(stderr, "kld: position %d: %s\n", seq_pos, api->last_error());
        return 1;
      }
      const int32_t next = t[ti_pos + 1];
      if (out) {
        std::fwrite(lp.data(), sizeof(float), lp.size(), out);
        one.nll -= lp[size_t(next)];
        ++one.n;
        continue;
      }
      if (std::fread(lr.data(), sizeof(float), lr.size(), in) != lr.size()) {
        std::fprintf(stderr, "kld: %s ends early\n", ref.c_str());
        return 1;
      }
      double kl = 0;
      for (int i = 0; i < V; ++i) kl += std::exp(double(lr[size_t(i)])) * (double(lr[size_t(i)]) - double(lp[size_t(i)]));
      one.kl.push_back(std::max(0.0, kl));
      const auto top = std::max_element(lp.begin(), lp.end()) - lp.begin();
      const auto top_ref = std::max_element(lr.begin(), lr.end()) - lr.begin();
      one.same_top += top == top_ref;
      one.nll -= lp[size_t(next)];
      one.nll_ref -= lr[size_t(next)];
      ++one.n;
    }
    if (out) {
      std::printf("%-28s %6ld positions  ppl %.4f\n", texts[ti].c_str(), one.n, std::exp(one.nll / double(one.n)));
    } else {
      one.print(texts[ti]);
      all.add(one);
    }
    std::fflush(stdout);
  }
  if (in) all.print("all");
  if (out) std::fclose(out);
  if (in) std::fclose(in);
  return 0;
}
