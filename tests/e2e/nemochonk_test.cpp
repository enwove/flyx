// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk (Mistral 5) end to end against the float64 reference (python/reference/flyx_ref/nemochonk.py): both
// flavours of tests/e2e/make_nemochonk.py's tiny model, each on its three file sets (F32 with the MTP layer inside;
// BF16 and ggml-org's MXFP4 types, each with its mtp-*.gguf beside), against golden_nemochonk_<flavour>.json.  The
// golden holds the reference twice over: as float64 computes it (reference64, the cases' tokens and rounds) and, for
// each file set, as the engine computes that set (its "engine" copy: 8-bit inputs for the weights the set stores in
// GGML blocks, binary16 index keys), which cpu_ref computes exactly.  One function an area:
//   test_logits    every logits entry's rows, from prompt passes of 1, 5, 16 and 32 rows and from plain rounds: within
//                  5e-6 of the set's engine copy and bit-equal to one another on cpu_ref; within max(4 coarse_max_abs,
//                  1e-3 max|reference64|) of reference64 (beside what the set's 8-bit inputs alone move, where that is
//                  more), however close the entry's indexer and router choices (the least gap is printed).  CUDA's
//                  plain rounds within 0.04 of cpu_ref's on the same file (the MXFP4 set's: within what its 8-bit
//                  inputs move);
//   test_passes    CUDA: the entries' passes of 1, 5 and 16 rows and the long prompts' of 5, 16 and 32, each size
//                  counted apart, near the golden's CUDA copy, which rounds what CUDA's passes do and cpu_ref does not
//                  (pass_rule);
//   test_alone     CUDA: tokens each alone in a sequence, from a plain round and from a pass, within 0.04 of the CUDA
//                  copy (the MXFP4 set's: half or more of them);
//   test_decode    every case's tokens (every set's: the cases are those every engine copy decodes alike); with its
//                  penalties, theirs; CUDA's on the MXFP4 set may part from them where cpu_ref, given CUDA's own
//                  tokens, puts every one of them near its best, printed;
//                  the MTP's drafts and accepted counts the set's engine copy's, round by round (CUDA's: most of its
//                  drafts, their margins near the copy's: mtp_rule); the oracle's accepted counts; gate 4: the MTP's
//                  tokens are plain decoding's, greedy, sampled (three seeds) and after reuse; after reuse its rounds
//                  are bit for bit a fresh session's (CUDA's after a rewind: a session's that stopped there); two
//                  sessions launched together each give what they give alone; CUDA's with mtp_window=16, past 8 of its
//                  windows, the default load's bit for bit (a DSA MTP layer keeps its cache whole);
//   test_state     rounds of given drafts accepted to each depth, chains and trees, then rewound, the MTP's round after
//                  each the one after plain rounds; a checkpoint kept mid-prompt, at a prefill chunk's boundary and
//                  inside one, and restored; continuing from an earlier point; an edited prompt; prompts below and past
//                  the indexer's top_k, extended; stop strings;
//   test_fusion    CUDA, gate 2: the generic regions (fusion=0) give the fused regions' logits bit for bit, in prompt
//                  passes and in plain rounds, and so their tokens; and the MTP's rounds, their drafts' margins too,
//                  also after a prompt of more than 1,024 tokens in one pass;
//   test_offload   CUDA, gate 4 across residency, in a run of its own: the experts read in place from host memory
//                  (expert_path=mapped) and in paged groups, and the dense and head weights streamed, in prompt passes
//                  and in rounds, give the resident ones' tokens, the logits of each pass's last row and of the rounds,
//                  and the MTP rounds bit for bit, each pass placed as its rules ask; with an expert an object and a
//                  few of a layer's in rounds, the decode expert cache's rounds too, and the same with the cache off;
//   test_prompt_mxfp8  CUDA, the nano's MXFP4 set with its prompt passes' experts on MXFP8 inputs (moe_pass_mxfp8=1):
//                  its passes give other bits than 8-bit inputs do where the GPU has the kernels (sm_120), and the
//                  same bits elsewhere and with moe_mmq=0; the MTP's tokens plain decoding's, greedy and sampled;
//                  fusion=0 and paged groups the bits of the resident fused passes and of the rounds after them;
//   test_vision    the image case, the flavour's mmproj beside each file set: the tower's rows transformers'; the
//                  tokens of a prompt that holds the image, in one pass and in passes of 16 that part inside it, the
//                  golden's, plain and with the MTP (on cpu_ref its rounds from the golden's own rows the set's
//                  engine copy's), and the MTP's sampled ones plain decoding's; a prompt that spells [IMG] with no
//                  image takes none of its rows; a chat's images, a user turn's beside text that spells [IMG] and
//                  those of parallel calls' results in any order, each where its own message is written;
//   test_refusals  --lora and --drafter dflash2 through Engine; binary16 K/V by default.
//   test_hybrid_options  CUDA, forced hybrid execution on latent experts, accepted for MXFP4 and refused for F32.
// The file-level refusals are nemochonk_open's (tests/models/nemochonk_open_test.cpp).
//
//   nemochonk_e2e_test <nemochonk assets dir> [cpu_ref [nano|flash [F32|BF16|MXFP4]] | cuda [unfused|offload]]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/execution_loop.h"
#include "core/exec/generation.h"
#include "core/exec/plans.h"
#include "core/exec/request.h"
#include "core/exec/unified_session_capacity.h"
#include "core/interfaces/options.h"
#include "core/os/os.h"
#include "core/plan/unified_planner.h"
#include "core/session/session.h"
#include "core/vision/image.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"
#include "tests/common/decode_home.h"
#include "tests/common/placement_plan.h"
#include "tests/common/stderr_capture.h"
#include "tests/common/unified_pass.h"
#include "tests/e2e/e2e_common.h"
#include "tests/common/mistral_template.h"

using namespace flyx;
using flyx::test::check;
using flyx::test::publish_batch_decode_home;
using flyx::test::publish_session_decode_home;
using flyx::test::require;

namespace {

using Json = nlohmann::json;

// One file set of a flavour, as its golden file lists it.
struct FileSet {
  std::string flavour, name;  // "nano", "F32"
  std::string model;
  std::vector<std::string> sidecars;  // its mtp-*.gguf (none: the MTP is in the model file)
  std::string mmproj, image;          // the flavour's vision tower, and the image case's image
  std::shared_ptr<const Json> golden;
  std::string label() const { return flavour + " " + name; }
};

std::vector<FileSet> file_sets(const std::string& dir, std::string_view only) {
  std::vector<FileSet> sets;
  for (const char* flavour : {"nano", "flash"}) {
    if (!only.empty() && only != flavour) continue;
    const std::string path = dir + "/golden_nemochonk_" + flavour + ".json";
    std::ifstream f(path, std::ios::binary);
    require(bool(f), "cannot open " + path);
    auto golden = std::make_shared<const Json>(Json::parse(f));
    for (const auto& [name, files] : golden->at("files").items()) {
      const Json& image = golden->at("image");
      FileSet s{flavour, name, dir + "/" + files.at(0).get<std::string>(), {},
                dir + "/" + image.at("mmproj").get<std::string>(), dir + "/" + image.at("file").get<std::string>(),
                golden};
      for (size_t i = 1; i < files.size(); ++i) s.sidecars.push_back(dir + "/" + files.at(i).get<std::string>());
      sets.push_back(std::move(s));
    }
  }
  require(!sets.empty(), "no matching NemoChonk file sets");
  return sets;
}

// Plain decoding; the MTP, 3 drafts a round, with its weights as the files hold them (kMtp) or as a CUDA load takes a
// float drafter's by default, rounded to 4 or 8 bits (kMtpRounded: other drafts, the same tokens); given drafts
// (lookup's plans), without a drafter and beside the MTP.
enum class Mode { kPlain, kMtp, kMtpRounded, kGiven, kGivenMtp };

EngineOptions options(const FileSet& set, const std::string& backend, bool fused, Mode mode) {
  EngineOptions o;
  o.backend = backend;
  if (backend == "cuda" && !fused) o.backend_options = "fusion=0";
  if (backend == "cuda" && mode == Mode::kMtp)
    o.backend_options += std::string(o.backend_options.empty() ? "" : ",") + "draft_weights=exact";
  o.prefill_chunk = 32;
  o.max_ctx = 256;
  o.kv = FLYX_KV_16;
  o.drafter_files = set.sidecars;
  const bool own = mode == Mode::kMtp || mode == Mode::kMtpRounded;  // the MTP's own drafts alone
  const bool mtp = own || mode == Mode::kGivenMtp;
  o.speculative = mode != Mode::kPlain;
  o.drafter = mtp ? "mtp" : mode == Mode::kGiven ? "none" : "";
  // the reference's rounds: 3 drafts; beside given drafts every width, plain rounds among them
  o.width = own ? 3 : mode == Mode::kPlain ? 0 : -1;
  o.lookup = mode == Mode::kGiven || mode == Mode::kGivenMtp;
  return o;
}

std::unique_ptr<Engine> load(const FileSet& set, const EngineOptions& o) {
  auto e = std::make_unique<Engine>();
  std::string err;
  const bool loaded = e->load(set.model, o, &err);
  require(loaded, set.label() + ": load: " + err);
  return e;
}

struct Out {
  std::vector<int32_t> tokens;
  std::string text;
  GenerateResult result;
};

// What request `rq` gives on session s; `trace`: the prefill's result, then each round's.
Out run(Session& s, const GenerateRequest& rq, std::vector<flyx_round_result>* trace = nullptr) {
  Out o;
  std::string err;
  s.trace = trace;
  const int rc = generate(
      s, rq,
      [&](std::string_view text, const int32_t* ids, int count) {
        o.text += text;
        o.tokens.insert(o.tokens.end(), ids, ids + count);
        return true;
      },
      &o.result, &err);
  s.trace = nullptr;
  check(rc == 0, "generate: " + err);
  return o;
}

// n tokens after `prompt` on session s (greedy unless `sp` samples), past any end of sequence.
Out gen(Session& s, const std::vector<int32_t>& prompt, int n, const SamplingParams& sp = {},
        std::vector<flyx_round_result>* trace = nullptr, const std::vector<std::string>& stop = {},
        const std::vector<int32_t>& checkpoints = {}) {
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = n;
  rq.ignore_eos = true;
  rq.sampling = sp;
  rq.stop = stop;
  rq.checkpoints = checkpoints;
  return run(s, rq, trace);
}

void init(Session& s) {
  std::string err;
  const bool made = s.init(&err);
  require(made, "a session: " + err);
}

// A backend call that returns 0, held to it with the error the call left: read after it returns, which a require()
// whose message calls last_error() does not promise (MSVC builds its arguments right to left, the message first).
void succeeded(const flyx_backend_api* api, int rc) {
  if (rc != 0) require(false, api->last_error());
}

Out fresh(Engine* e, const std::vector<int32_t>& prompt, int n, const SamplingParams& sp = {},
          std::vector<flyx_round_result>* trace = nullptr) {
  Session s(e);
  init(s);
  return gen(s, prompt, n, sp, trace);
}

bool launch_on(Engine* e, flyx_plan* p, Session& s, const flyx_gen_params* g, std::string* why) {
  std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
  if (!publish_session_decode_home(s, why)) return false;
  if (e->api()->launch(p, s.seq(), g) == 0) return true;
  *why = e->api()->last_error();
  return false;
}

std::vector<int32_t> ints(const Json& j) { return j.get<std::vector<int32_t>>(); }

std::string str(const std::vector<int32_t>& v) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) s += (i ? " " : "") + std::to_string(v[i]);
  return s;
}

// The case the state checks run on: the first whose prompt runs past a prefill pass of 32 and the indexer's top_k.
const Json& long_case(const FileSet& set) {
  for (const Json& c : set.golden->at("cases"))
    if (c.at("prompt").size() > 40) return c;
  throw std::runtime_error(set.label() + ": no case of more than 40 tokens");
}

// ---- logits

// The least of an entry's selection gaps (its indexer's and its router's; +inf where neither chose from more), printed
// beside its logits' distance: a rounding can turn a close selection, and the rows that read it move further.
double least_gap(const Json& entry) {
  double gap = std::numeric_limits<double>::infinity();
  for (const char* key : {"index_gap_min", "expert_gap_min"})
    if (entry.contains(key) && !entry.at(key).is_null()) gap = std::min(gap, entry.at(key).get<double>());
  return gap;
}

// How far cpu_ref's logits may lie from the engine copy's, which computes as it does in float64 but for the order of
// its sums and the float32 it hands its logits back in (qwen4exp_test's bound against its float64 reference).
constexpr double kSameArithmetic = 5e-6;

// max(4 coarse_max_abs, 1e-3 max|reference64|): how far the backend's logits may lie from the reference's.
double entry_bound(const Json& entry) {
  double largest = 0;
  for (const auto& row : entry.at("reference64"))
    for (const auto& v : row) largest = std::max(largest, std::abs(v.get<double>()));
  return std::max(4 * entry.at("coarse_max_abs").get<double>(), 1e-3 * largest);
}

// How far CUDA's logits may lie from the same arithmetic in float64 (qwen4exp's bound): from cpu_ref's on the same file
// in plain rounds, where CUDA keeps its K/V in binary16 and sums in float32, and from the golden's CUDA copy
// (make_nemochonk.py's CudaCopy) of a token alone in a sequence.
constexpr double kCudaFromFloat64 = 0.04;

// Whether every linear of the set rounds its inputs to 8 bits.  Its logits step where an input crosses from one 8-bit
// value to the next, so that a difference of one part in a million (K/V in binary16 rather than float64) moves them by
// tenths: such a set is held to what its roundings themselves move, and to the CUDA copy where a token stands alone.
bool steps(const FileSet& set) { return set.name == "MXFP4"; }

// The most a row's logits lie apart from `want`'s.
template <class A, class B>
double apart(const A* row, const std::vector<B>& want) {
  double most = 0;
  for (size_t j = 0; j < want.size(); ++j) most = std::max(most, std::abs(double(row[j]) - double(want[j])));
  return most;
}

// How far the set's own roundings (its engine copy's) move each row of an entry's logits from reference64.
std::vector<double> copy_moves(const FileSet& set, const Json& entry) {
  const auto copy = entry.at("engine").at(set.name).at("logits").get<std::vector<std::vector<double>>>();
  const auto ref = entry.at("reference64").get<std::vector<std::vector<double>>>();
  std::vector<double> rows;
  for (size_t t = 0; t < ref.size(); ++t) rows.push_back(apart(copy[t].data(), ref[t]));
  return rows;
}

// How far they move a typical row: the median over every entry's rows.
double typical_move(const FileSet& set) {
  std::vector<double> rows;
  for (const Json& entry : set.golden->at("logits"))
    for (double moved : copy_moves(set, entry)) rows.push_back(moved);
  std::sort(rows.begin(), rows.end());
  return rows[rows.size() / 2];
}

// How many of CUDA's rows (or drafts' margins) lie within `within` of a copy's, and the furthest one.
struct Near {
  double within = kCudaFromFloat64;
  int rows = 0, near = 0;
  double furthest = 0;
  void add(double distance) {
    ++rows;
    near += distance <= within;
    furthest = std::max(furthest, distance);
  }
  std::string text(const char* copy = "the CUDA copy", const char* what = "rows") const {
    char s[96];
    std::snprintf(s, sizeof(s), "%d of %d %s within %.2g of %s, the furthest %.3g", near, rows, what, within, copy,
                  furthest);
    return s;
  }
};

// The logits of the last row of each of `prompt`'s passes of `rows` tokens, on a session of their own.
std::vector<std::vector<float>> pass_ends(Engine* e, const std::vector<int32_t>& prompt, int rows) {
  const auto* api = e->api();
  const int T = int(prompt.size());
  Session s(e);
  init(s);
  flyx_gen_params g{};
  std::vector<std::vector<float>> ends;
  for (int i = 0; i < T; i += rows) {
    const int n = std::min(rows, T - i);
    succeeded(api, api->prefill(e->prefill_plan(), s.seq(), prompt.data() + i, n, &g));
    flyx_round_result r{};
    succeeded(api, api->read(s.seq(), &r));
    std::vector<float> logits(size_t(e->model().desc().vocab));
    // CUDA gives a pass's last row alone, cpu_ref every row
    succeeded(api, api->logits(s.seq(), e->options().backend == "cuda" ? 0 : n - 1, logits.data()));
    ends.push_back(std::move(logits));
  }
  return ends;
}

flyx_plan* plain_round(Engine* e) {
  for (size_t i = 0; i < e->widths().size(); ++i)
    if (e->widths()[i] == 0) return e->round_plan(i);
  throw std::runtime_error("no plain round");
}

// The round the MTP drafts, null without one.
flyx_plan* mtp_round(Engine* e) {
  for (size_t i = 0; i < e->widths().size(); ++i)
    if (e->round_drafters()[i] >= 0) return e->round_plan(i);
  return nullptr;
}

// Whether two rounds are one: their tokens, drafts, accepted counts and positions, and the drafts' margins bit for bit
// (cpu_ref reports none).
bool same_round(const flyx_round_result& x, const flyx_round_result& y) {
  const int margins = std::min(x.n_drafts, FLYX_MAX_ROWS);
  return x.n_tokens == y.n_tokens && x.n_accepted == y.n_accepted && x.position == y.position &&
         x.n_drafts == y.n_drafts && std::equal(x.tokens, x.tokens + x.n_tokens, y.tokens) &&
         std::equal(x.drafts, x.drafts + x.n_drafts, y.drafts) &&
         std::memcmp(x.draft_margin, y.draft_margin, sizeof(float) * size_t(margins)) == 0;
}

// Every row's logits of `prompt` from plain rounds (decoding's path) from an empty sequence, each round's input the
// prompt's token whatever the round before it chose.
std::vector<float> round_rows(Engine* e, const std::vector<int32_t>& prompt) {
  const auto* api = e->api();
  const size_t V = size_t(e->model().desc().vocab);
  Session s(e);
  init(s);
  flyx_gen_params g{};
  g.top_p = 1;
  flyx_plan* plain = plain_round(e);
  std::vector<float> rows(prompt.size() * V);
  for (size_t t = 0; t < prompt.size(); ++t) {
    require(api->rewind(s.seq(), int32_t(t), prompt[t]) == 1, "the prompt's token as a round's input");
    std::string err;
    const bool launched = launch_on(e, plain, s, &g, &err);
    require(launched, err);
    flyx_round_result r{};
    succeeded(api, api->read(s.seq(), &r));
    succeeded(api, api->logits(s.seq(), 0, rows.data() + t * V));
  }
  return rows;
}

void test_logits(const FileSet& set, const std::string& backend, bool fused) {
  auto engine = load(set, options(set, backend, fused, Mode::kPlain));
  // CUDA's logits are held to cpu_ref's on the same file too.
  const auto cpu = backend == "cuda" ? load(set, options(set, "cpu_ref", true, Mode::kPlain)) : nullptr;
  const int V = engine->model().desc().vocab;
  int e = 0;
  for (const Json& entry : set.golden->at("logits")) {
    const auto prompt = ints(entry.at("prompt"));
    const auto ref = entry.at("reference64").get<std::vector<std::vector<double>>>();
    const int T = int(prompt.size());
    const std::string what = set.label() + " logits " + std::to_string(e++) + " (" + std::to_string(T) + " tokens)";
    std::map<int, std::vector<std::vector<float>>> passes;  // rows a pass: each pass's last row
    for (int rows : {1, 5, 16, 32}) passes[rows] = pass_ends(engine.get(), prompt, rows);
    const std::vector<float> rounds = round_rows(engine.get(), prompt);
    // The rows checked, each with its position: every pass's last one, then every row again, from plain rounds.
    std::vector<std::pair<int, const float*>> checked;
    bool same_bits = true;
    for (const auto& [rows, ends] : passes)
      for (size_t i = 0; i < ends.size(); ++i) {
        const int t = std::min(int(i + 1) * rows, T) - 1;
        checked.emplace_back(t, ends[i].data());
        same_bits = same_bits && std::memcmp(ends[i].data(), rounds.data() + size_t(t) * V, sizeof(float) * V) == 0;
      }
    if (backend == "cpu_ref") check(same_bits, what + ": passes of 1, 5, 16 and 32 rows give the plain rounds' bits");
    for (int t = 0; t < T; ++t) checked.emplace_back(t, rounds.data() + size_t(t) * V);
    const auto copy = entry.at("engine").at(set.name).at("logits").get<std::vector<std::vector<double>>>();
    const std::vector<double> moves = copy_moves(set, entry);
    const double copy_moved = *std::max_element(moves.begin(), moves.end()), gap = least_gap(entry);
    // Where the set's 8-bit inputs alone move its logits past the entry's bound, the bound is beside what they move.
    const double bound = entry_bound(entry) + (copy_moved > entry_bound(entry) ? copy_moved : 0);
    double worst = 0, from_copy = 0;
    for (const auto& [t, row] : checked) {
      worst = std::max(worst, apart(row, ref[size_t(t)]));
      from_copy = std::max(from_copy, apart(row, copy[size_t(t)]));
    }
    std::printf("%s: max |logit - engine copy| %.3g; max |logit - reference64| %.4g, bound %.4g (the copy's %.4g); "
                "least selection gap %.3g\n",
                what.c_str(), from_copy, worst, bound, copy_moved, gap);
    if (backend == "cpu_ref") check(from_copy <= kSameArithmetic, what + ": every row the engine copy's");
    check(worst <= bound, what + ": every row within the bound of reference64");
    if (!cpu) continue;
    const std::vector<float> theirs = round_rows(cpu.get(), prompt);
    double from_cpu = 0;
    for (size_t i = 0; i < rounds.size(); ++i) from_cpu = std::max(from_cpu, std::abs(double(rounds[i]) - theirs[i]));
    const double cpu_bound = steps(set) ? std::max(kCudaFromFloat64, copy_moved) : kCudaFromFloat64;
    std::printf("  %s: rounds' max |logit - cpu_ref| %.4g, bound %.4g\n", what.c_str(), from_cpu, cpu_bound);
    check(from_cpu <= cpu_bound, what + ": every round's row within the bound of cpu_ref's");
  }
}

// What a pass's rows are held to: `share` of them within `within` of the CUDA copy's.
struct PassRule {
  double within, share;
};

// A prompt pass runs its gated delta products on gdn_chunk's bf16 products (numerics.md), and one of more than 16 rows
// its linears and its attention on bf16 and binary16 inputs.  They move these models' logits by 0.1, and by more than 1
// after a selection they turn: cpu_ref's distance from a pass says little, the CUDA copy's, which rounds as the pass
// does, whether the rounding is all there is.  Not every row's: where the order of CUDA's float32 sums turns a
// rounding, and that one of the closest selections, the rows that read it lie further off.
PassRule pass_rule(const FileSet& set, int rows) {
  // Every linear's 8-bit inputs step in a sequence: what those steps move a typical row.
  if (steps(set)) return {typical_move(set), 1. / 2};
  // So many values rounded that float32's order alone moves a row by 0.1 (make_nemochonk.py's Nudged).
  if (rows > FLYX_MAX_ROWS) return {0.2, 2. / 3};
  // The BF16 set's MXFP4 experts take 8-bit inputs too.  Once one has stepped, the state keeps the rows after it 0.02
  // to 0.06 off: two thirds of the passes of 1 and 5 rows are within 0.04 all the same, of 16 rows within 0.06.
  if (set.name == "BF16" && rows == FLYX_MAX_ROWS) return {0.06, 2. / 3};
  return {kCudaFromFloat64, 2. / 3};
}

// CUDA's prompt passes against the golden's CUDA copy, each pass's last row: the logits entries' prompts in passes of
// 1, 5 and 16 rows, the long prompts in passes of 5, 16 and 32 (each of these of more than 16 rows, 6 of the 13 after
// another one).  The passes of each size are held to pass_rule by themselves: they run different kernels, and the
// one-row passes are many.
//
// Of the F32 and BF16 sets, the passes of 5 rows and those of 16 each refuse a pass wrong in one way: the recurrence in
// float32 or its chunks counted from the pass's start instead of position 0, the streams' or the convolution's state
// not read, a query 1.02 times itself, a block's output 1.05 times itself.  Those of more than 16 rows refuse these in
// one flavour or both, but for the chunks' start (theirs is a multiple of 32) and, in the BF16 set, the float32
// recurrence.  The MXFP4 set's, as wide as its 8-bit steps, refuse at 5 and 16 rows the state not read, a query 1.02
// times itself and a GDP's or an MLP's output 1.05 times itself, not an attention's or the latent experts'.
void test_passes(const FileSet& set, bool fused) {
  auto engine = load(set, options(set, "cuda", fused, Mode::kPlain));
  const char* how = engine->prefill_align() > 1 ? "chunked" : "rowwise";  // whether the GPU runs gdn_chunk
  std::map<int, Near> sizes;  // rows a pass
  auto hold = [&](const Json& prompt, const Json& copies) {
    for (const auto& [size, copy] : copies.at(how).items()) {
      const int rows = std::stoi(size);
      const auto ends = pass_ends(engine.get(), ints(prompt), rows);
      require(ends.size() == copy.size(), set.label() + ": the golden's passes of " + size + " rows");
      Near& near = sizes.try_emplace(rows, Near{pass_rule(set, rows).within}).first->second;
      for (size_t i = 0; i < ends.size(); ++i) near.add(apart(ends[i].data(), copy[i].get<std::vector<double>>()));
    }
  };
  for (const Json& entry : set.golden->at("logits"))
    hold(entry.at("prompt"), entry.at("engine").at(set.name).at("cuda_passes"));
  for (const Json& entry : set.golden->at("long_passes"))
    hold(entry.at("prompt"), entry.at("cuda_passes").at(set.name));
  for (const auto& [rows, near] : sizes) {
    const std::string what = set.label() + " passes of " + std::to_string(rows) + (rows == 1 ? " row" : " rows");
    std::printf("%s: %s\n", what.c_str(), near.text().c_str());
    check(near.near >= pass_rule(set, rows).share * near.rows, what + ": near the CUDA copy's");
  }
}

// CUDA: tokens each alone in a sequence, from a plain round and from a pass of one row, against the golden's CUDA copy.
// What a step of the MXFP4 set's 8-bit inputs moves reaches nothing after it here, so this is where its formats (Q8_0
// and MXFP4 on 8-bit inputs) are held to float64: most tokens meet no step.
void test_alone(const FileSet& set, bool fused) {
  auto engine = load(set, options(set, "cuda", fused, Mode::kPlain));
  const Json& alone = set.golden->at("alone");
  const auto tokens = ints(alone.at("tokens"));
  const Json& copies = alone.at("cuda").at(set.name);
  const bool chunked = engine->prefill_align() > 1;
  for (const bool pass : {false, true}) {
    const Json& want = copies.at(pass && chunked ? "pass" : "round");
    Near near;
    for (size_t i = 0; i < tokens.size(); ++i) {
      const std::vector<float> row =
          pass ? pass_ends(engine.get(), {tokens[i]}, 1).front() : round_rows(engine.get(), {tokens[i]});
      near.add(apart(row.data(), want.at(i).get<std::vector<double>>()));
    }
    const std::string what = set.label() + " tokens alone, " + (pass ? "a pass" : "a plain round") + " each";
    std::printf("%s: %s\n", what.c_str(), near.text().c_str());
    check(steps(set) ? 2 * near.near >= near.rows : near.near == near.rows, what + ": the CUDA copy's logits");
  }
}

// ---- greedy decoding

// Positions of a prompt whose embeddings are given (an image's), and those embeddings, a row each.
struct Embeds {
  std::vector<int32_t> at;
  std::vector<float> rows;
};

// Every row's logits of `sequence`, whose first positions are a prompt's with `given`, on cpu_ref: a pass there keeps
// each of its rows', and passes of any length give the rounds' bits (test_logits).
std::vector<float> given_rows(Engine* cpu, const std::vector<int32_t>& sequence, const Embeds& given) {
  const auto* api = cpu->api();
  const size_t V = size_t(cpu->model().desc().vocab), D = size_t(cpu->model().desc().hidden);
  const int T = int(sequence.size()), most = cpu->options().prefill_chunk;
  Session s(cpu);
  init(s);
  flyx_gen_params g{};
  g.top_p = 1;
  std::vector<float> logits(sequence.size() * V);
  size_t next = 0;  // of the given rows, the first past the passes before
  for (int i = 0; i < T; i += most) {
    flyx_prefill_input in{};
    in.tokens = sequence.data() + i;
    in.n = std::min(most, T - i);
    std::vector<int32_t> rows;
    const size_t first = next;
    for (; next < given.at.size() && given.at[next] < i + in.n; ++next) rows.push_back(given.at[next] - i);
    in.embeds = given.rows.data() + first * D;
    in.embed_rows = rows.data();
    in.n_embeds = int32_t(rows.size());
    succeeded(api, api->prefill_ex(cpu->prefill_plan(), s.seq(), &in, &g));
    flyx_round_result r{};
    succeeded(api, api->read(s.seq(), &r));
    for (int j = 0; j < in.n; ++j)
      succeeded(api, api->logits(s.seq(), j, logits.data() + size_t(i + j) * V));
  }
  return logits;
}

// `got` against the case's tokens `want`.  With `cpu` (cpu_ref on a set that steps()), tokens that part from them are
// right where cpu_ref, given the prompt (its image's embeddings `given`) and the tokens got before it, puts each token
// got no further than `near` below its best one.
void check_greedy(Engine* cpu, double near, const std::vector<int32_t>& prompt, const SamplingParams& sp,
                  const std::vector<int32_t>& got, const std::vector<int32_t>& want, const std::string& what,
                  const Embeds& given = {}) {
  if (!cpu || got.size() != want.size() || got == want) {
    check(flyx::test::same_tokens(got, want), what);
    return;
  }
  auto sequence = prompt;
  sequence.insert(sequence.end(), got.begin(), got.end() - 1);
  const std::vector<float> rows = given.at.empty() ? round_rows(cpu, sequence) : given_rows(cpu, sequence, given);
  const size_t V = rows.size() / sequence.size();
  double furthest = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const float* z = rows.data() + (prompt.size() - 1 + i) * V;
    std::vector<double> scored(z, z + V);
    for (size_t j = 0; j < V; ++j)
      if (const auto n = std::count(got.begin(), got.begin() + std::ptrdiff_t(i), int32_t(j)); n > 0)
        scored[j] -= sp.presence_penalty + sp.frequency_penalty * double(n);
    furthest = std::max(furthest, *std::max_element(scored.begin(), scored.end()) - scored[size_t(got[i])]);
  }
  const size_t at = size_t(std::mismatch(got.begin(), got.end(), want.begin()).first - got.begin());
  std::printf("  %s: parts from the case's at token %zu; its tokens at most %.3g below cpu_ref's best, near: %.3g\n",
              what.c_str(), at, furthest, near);
  check(furthest <= near, what + ": the case's, or each near cpu_ref's best");
}

// ---- MTP

bool launch_together(Engine* e, const std::vector<flyx_plan*>& plans, const std::vector<Session*>& sessions,
                     const flyx_gen_params* g, std::string* why) {
  std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
  if (!publish_batch_decode_home(sessions.data(), sessions.size(), why)) return false;
  std::vector<flyx_seq*> seqs;
  for (Session* s : sessions) seqs.push_back(s->seq());
  const std::vector<const flyx_gen_params*> gens(sessions.size(), g);
  if (e->api()->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(seqs.size())) == 0) return true;
  *why = e->api()->last_error();
  return false;
}

// Two sessions' MTP rounds launched together (launch_batch) give, ring entry by ring entry, what each gives launched
// alone.
void two_at_once(Engine* e, const std::vector<int32_t>& a, const std::vector<int32_t>& b, const std::string& what) {
  flyx_plan* plan = mtp_round(e);
  if (!plan) {
    check(false, what + ": an MTP round");
    return;
  }
  const auto* api = e->api();
  std::vector<std::unique_ptr<Session>> alone, together;
  std::vector<Session*> members;
  for (const auto* prompt : {&a, &b}) {
    alone.push_back(std::make_unique<Session>(e));
    together.push_back(std::make_unique<Session>(e));
    init(*alone.back());
    init(*together.back());
    gen(*alone.back(), *prompt, 1);  // at the end of its prompt, its first token the next input
    gen(*together.back(), *prompt, 1);
    members.push_back(together.back().get());
  }
  const std::vector<flyx_plan*> plans(2, plan);
  flyx_gen_params g{};
  g.top_p = 1.f;
  std::string why;
  int same = 0, total = 0;
  bool ok = true;
  for (int r = 0; r < 6 && ok; ++r) {
    flyx_round_result x[2]{}, y[2]{};
    for (int i = 0; i < 2 && ok; ++i)
      ok = launch_on(e, plans[size_t(i)], *alone[size_t(i)], &g, &why) &&
           api->read(alone[size_t(i)]->seq(), &x[i]) == 0;
    ok = ok && launch_together(e, plans, members, &g, &why);
    for (int i = 0; i < 2 && ok; ++i) ok = api->read(members[size_t(i)]->seq(), &y[i]) == 0;
    for (int i = 0; i < 2 && ok; ++i, ++total) same += same_round(x[i], y[i]);
  }
  check(ok && total == 12 && same == total, what + ": two sessions launched together each get what they get alone (" +
                                                std::to_string(same) + " of " + std::to_string(total) +
                                                " ring entries" + (ok ? "" : ", " + why) + ")");
}

// How the MTP's rounds compare with the engine copy's.
struct RoundTally {
  int rounds = 0, drafts = 0, same = 0;  // compared; the drafts that are the copy's
  Near margins;                          // CUDA's margins of those over their runners-up (cpu_ref reports none)
  std::string differs;                   // the first round that differs, as a check's message says it
};

// How near the engine copy's CUDA's drafts are: the least share of them that are the copy's, and how far from the
// copy's a draft's margin may lie for it to be near.  Half of all the drafts compared are the copy's and near.
//
// CUDA rounds what the engine copy does not (the CUDA copy's roundings: make_nemochonk.py) in the prompt's passes and
// in the rounds.  Where one turns a close selection of the MTP's indexer or router, that draft's logits move by whole
// units, however far the draft led.  No more than those roundings is seen: the CUDA copy's own MTP rounds, given CUDA's
// tokens, hold 0.94 to 0.98 of CUDA's drafts on the float sets and 0.79 to 0.83 on the MXFP4 ones, where the copy with
// every linear a float32 rounding off (Nudged) holds 0.91 to 0.96 and 0.82; and they agree with the engine copy as
// often as CUDA's do (0.87 to 0.92 of the drafts, the MXFP4 sets' 0.70 to 0.75).
//
// 0.88 to 0.90 of CUDA's drafts are the copy's on the float sets and 0.61 to 0.69 near too, on the MXFP4 ones 0.68 and
// 0.76, 0.59 and 0.62 near.  The rule refuses, on every set, index keys written one position off (0.15 to 0.44, at most
// 0.26 near) and, on each of Nano's, whose MTP layer has a side norm, side rows taken after the attention (the float
// sets' 0.63 and 0.64, 0.11 near; the MXFP4 set's 0.55, 0.37 near).
struct MtpRule {
  double share, within;
};

MtpRule mtp_rule(const FileSet& set) {
  // (a margin is two logits: each as far as 8-bit inputs move a typical row's; else pass_rule's bound of a long pass)
  return steps(set) ? MtpRule{3. / 5, 2 * typical_move(set)} : MtpRule{4. / 5, 0.2};
}

// Adds the MTP's rounds (`trace`: the prefill's result, then each round's) against the engine copy's (`rounds`): each
// round's anchor and position, its drafts and its accepted count the copy's.  Not exact (CUDA): another draft than the
// copy's is counted alone (mtp_rule), and the rest of that round, which follows from it, is not compared.  Compared up
// to position `end`, where the backend's tokens part from the copy's.
void compare_rounds(const std::vector<flyx_round_result>& trace, const Json& rounds, bool exact, int end,
                    RoundTally* tally) {
  RoundTally& t = *tally;
  size_t at = 0;
  for (size_t i = 1; i < trace.size() && t.differs.empty(); ++i) {
    const flyx_round_result& x = trace[i];
    const flyx_round_result& before = trace[i - 1];
    const int32_t anchor = before.tokens[before.n_tokens - 1];
    // (a draft of its own accepted, a round starts inside one of the copy's)
    while (!exact && at < rounds.size() && rounds[at].at("pos").get<int>() < before.position) ++at;
    if (at == rounds.size() || before.position >= end) return;
    const Json& r = rounds[at];
    if (!exact && r.at("pos").get<int>() > before.position) continue;
    ++at;
    const std::string round = "round " + std::to_string(i - 1);
    if (before.position != r.at("pos").get<int>() || anchor != r.at("anchor").get<int>()) {
      t.differs = round + ": anchor " + std::to_string(anchor) + " at " + std::to_string(before.position) +
                  ", the copy's " + r.at("anchor").dump() + " at " + r.at("pos").dump();
      return;
    }
    ++t.rounds;
    const auto drafts = ints(r.at("drafts"));
    const auto margins = r.at("margins").get<std::vector<double>>();
    if (x.n_drafts != int(drafts.size())) {
      t.differs = round + ": " + std::to_string(x.n_drafts) + " drafts, the copy's " + std::to_string(drafts.size());
      return;
    }
    bool whole = true;
    for (size_t j = 0; j < drafts.size() && whole; ++j) {
      ++t.drafts;
      whole = x.drafts[j] == drafts[j];
      if (whole) {
        ++t.same;
        if (!exact) t.margins.add(std::abs(double(x.draft_margin[j]) - margins[j]));
      } else if (exact) {
        t.differs = round + " draft " + std::to_string(j) + ": " + std::to_string(x.drafts[j]) + ", the copy's " +
                    std::to_string(drafts[j]) + " by a margin of " + std::to_string(margins[j]);
      }
    }
    if (whole && x.position < end && x.n_accepted != r.at("n").get<int>())
      t.differs = round + ": " + std::to_string(x.n_accepted) + " drafts accepted, the copy's " + r.at("n").dump();
  }
}

void test_decode(const FileSet& set, const std::string& backend, bool fused) {
  auto plain = load(set, options(set, backend, fused, Mode::kPlain));
  const auto cpu =
      backend == "cuda" && steps(set) ? load(set, options(set, "cpu_ref", true, Mode::kPlain)) : nullptr;
  const double near = 2 * typical_move(set);  // each of two tokens' logits as far as a typical row's move
  auto mtp = load(set, options(set, backend, fused, Mode::kMtp));
  check(std::string(mtp->drafter()) == "mtp" && mtp->width() == 3, set.label() + ": the MTP drafts 3 a round");
  const bool exact = backend != "cuda";
  const auto rounded = exact ? nullptr : load(set, options(set, backend, fused, Mode::kMtpRounded));
  // A context past 8 of mtp_window's windows (256 positions, windows of 16): the MTP layer's DSA attention keeps its
  // cache whole (kv_cache_rules.h mtp_part), its selection reading any position, so its rounds are the default load's.
  std::unique_ptr<Engine> windowed;
  if (!exact) {
    EngineOptions o = options(set, backend, fused, Mode::kMtp);
    o.backend_options += ",mtp_window=16";
    windowed = load(set, o);
  }
  int k = 0;
  RoundTally all;
  all.margins.within = mtp_rule(set).within;
  for (const Json& c : set.golden->at("cases")) {
    const auto prompt = ints(c.at("prompt")), theirs = ints(c.at("tokens"));
    const int N = int(theirs.size()), P = int(prompt.size()), V = plain->model().desc().vocab;
    const std::string what = set.label() + " case " + std::to_string(k++) + " (" + std::to_string(P) + " tokens)";
    // Check the plain session against the golden, compare the MTP to its actual tokens, then rewind both sessions.
    Session p(plain.get());
    init(p);
    const auto want = gen(p, prompt, N).tokens;
    check_greedy(cpu.get(), near, prompt, {}, want, theirs, what + ": greedy tokens");
    if (const Json& pen = c.at("penalty"); !pen.is_null()) {
      SamplingParams sp;
      sp.presence_penalty = pen.at("presence").get<float>();
      sp.frequency_penalty = pen.at("frequency").get<float>();
      check_greedy(cpu.get(), near, prompt, sp, fresh(plain.get(), prompt, N, sp).tokens, ints(pen.at("tokens")),
                   what + ": greedy tokens with penalties" +
                       (pen.at("differs").get<bool>() ? " (not those without)" : ""));
    }
    // What follows takes plain decoding's tokens by position (the oracle writes N of them past the prompt): a request
    // that gave fewer (one refused) fails the case here.
    check(int(want.size()) == N, what + ": plain decoding's " + std::to_string(N) + " tokens");
    if (int(want.size()) != N) continue;
    Session s(mtp.get());
    init(s);
    std::vector<flyx_round_result> trace;
    check(flyx::test::same_tokens(gen(s, prompt, N, {}, &trace).tokens, want),
          what + ": the MTP's greedy tokens plain decoding's");
    const int common = int(std::mismatch(want.begin(), want.end(), theirs.begin(), theirs.end()).first - want.begin());
    all.differs.clear();
    const int before = all.rounds;
    compare_rounds(trace, c.at("engine").at(set.name).at("mtp_rounds"), exact, P + common, &all);
    check(all.differs.empty() && (all.rounds > before || common == 0),
          what + ": the MTP's rounds the engine copy's (" + all.differs + ")");
    if (windowed) {
      Session w(windowed.get());
      init(w);
      std::vector<flyx_round_result> windowed_trace;
      gen(w, prompt, N, {}, &windowed_trace);
      check(windowed_trace.size() == trace.size() &&
                std::equal(trace.begin(), trace.end(), windowed_trace.begin(), same_round),
            what + ": with mtp_window=16, the MTP's rounds, margins included, the default load's bit for bit");
    }
    // Oracle drafts (plain decoding's tokens, wrong at positions 3 mod 7): the accepted counts, which follow from the
    // positions, are the reference's.
    {
      auto oracle = prompt;
      oracle.insert(oracle.end(), want.begin(), want.end());
      for (int i = P; i < P + N; ++i)
        if (i % 7 == 3) oracle[size_t(i)] = (oracle[size_t(i)] + 1) % V;
      check(want != theirs || oracle == ints(c.at("oracle")), what + ": the golden's oracle");
      Session o(mtp.get());
      init(o);
      mtp->api()->set_oracle(o.seq(), oracle.data(), int32_t(oracle.size()));
      std::vector<flyx_round_result> forced;
      check(flyx::test::same_tokens(gen(o, prompt, N, {}, &forced).tokens, want), what + ": oracle drafts, tokens");
      std::vector<int> n;
      for (size_t i = 1; i < forced.size(); ++i) n.push_back(forced[i].n_accepted);
      const auto want_n = c.at("mtp_oracle_n").get<std::vector<int>>();
      n.resize(std::min(n.size(), want_n.size()));
      check(n == want_n, what + ": oracle drafts, accepted a round as the reference's");
    }
    // Gate 4, sampled: the MTP's tokens are plain decoding's for each seed.
    for (uint64_t seed : {11u, 12u, 13u}) {
      SamplingParams sp;
      sp.temperature = 0.8f;
      sp.top_p = 0.95f;
      sp.seed = seed;
      const auto a = fresh(plain.get(), prompt, N, sp).tokens, b = fresh(mtp.get(), prompt, N, sp).tokens;
      check(int(a.size()) == N && flyx::test::same_tokens(b, a),
            what + ": sampled (seed " + std::to_string(seed) + "), the MTP's tokens plain decoding's");
      if (rounded && seed == 11u)
        check(flyx::test::same_tokens(fresh(rounded.get(), prompt, N, sp).tokens, a) &&
                  flyx::test::same_tokens(fresh(rounded.get(), prompt, N).tokens, want),
              what + ": with the MTP's weights rounded as a load does by default, plain decoding's tokens");
    }
    // Reused (a rewind inside the last rounds, a checkpoint further back): plain decoding's tokens after the same
    // reuse, and a fresh session's rounds, bit for bit: from a checkpoint at a prefill chunk's end the passes are the
    // fresh session's.  Rewound, CUDA has from rounds what a fresh session takes from passes, which round otherwise:
    // its rounds are those of a session that had decoded no further than `upto`.
    for (int back : {2, 8}) {
      auto upto = prompt;
      upto.insert(upto.end(), want.begin(), want.end() - back);
      std::vector<flyx_round_result> reused, anew;
      const Out a = gen(s, upto, back, {}, &reused), b = fresh(mtp.get(), upto, back, {}, &anew);
      const std::string how = what + ": after reuse (" + std::to_string(a.result.usage.reused_tokens) + " of " +
                              std::to_string(upto.size()) + " reused), ";
      // Eight tokens back the last rounds are gone: a checkpoint of the prompt's, on CUDA at a prefill chunk's end.
      const bool kept = back == 2 || P >= plain->prefill_align();
      check((a.result.usage.reused_tokens > 0) == kept, how + (kept ? "some" : "none") + " to reuse");
      check(flyx::test::same_tokens(a.tokens, gen(p, upto, back).tokens), how + "plain decoding's tokens");
      if (!steps(set) || exact)
        check(std::equal(a.tokens.begin(), a.tokens.end(), want.end() - back) && b.tokens == a.tokens,
              how + "the tokens it gave before, and a fresh session's");
      const bool stopped = !exact && back == 2;
      if (stopped) {
        Session t(mtp.get());
        init(t);
        gen(t, prompt, N - back);
        anew.clear();
        gen(t, upto, back, {}, &anew);
      }
      check(reused.size() > 1 && reused.size() == anew.size() &&
                std::equal(reused.begin() + 1, reused.end(), anew.begin() + 1, same_round),
            how + (stopped ? "the rounds of a session that stopped there" : "a fresh session's rounds"));
    }
  }
  std::printf("%s: the MTP's drafts %d of %d the engine copy's, over %d rounds%s\n", set.label().c_str(), all.same,
              all.drafts, all.rounds,
              exact ? "" : ("; margins: " + all.margins.text("the copy's", "drafts")).c_str());
  if (!exact)
    check(all.same >= mtp_rule(set).share * all.drafts && 2 * all.margins.near >= all.drafts,
          set.label() + ": the MTP's drafts and their margins near the engine copy's");
  const auto& cases = set.golden->at("cases");
  two_at_once(mtp.get(), ints(cases.at(0).at("prompt")), ints(long_case(set).at("prompt")), set.label());
}

// ---- state

// Rounds of given drafts (`e` lowers them: lookup's plans) from the end of `prompt`, plain decoding's tokens after it
// `seq` (its first the prefill's): a chain accepting k of its drafts for k = 0 to 3 and a tree whose accepted path is
// two deep, each from the prompt's checkpoint; the round's tokens are plain decoding's, a plain round after it
// continues them, and rewound into the round, plain decoding's again.  Where `e` has the MTP, its own round after the
// round of given drafts is the one it drafts after as many plain rounds, bit for bit: a tree's accepted path leaves the
// MTP layer's context (its K/V and index keys) as a chain and as rounds of one row do.
void given_rounds(Engine* e, const std::vector<int32_t>& prompt, const std::vector<int32_t>& seq,
                  const std::string& what) {
  const auto* api = e->api();
  const int at = int(prompt.size()), V = e->model().desc().vocab;
  Session s(e);
  init(s);
  flyx_gen_params g{};
  g.top_p = 1;
  auto read = [&]() {
    flyx_round_result r{};
    succeeded(api, api->read(s.seq(), &r));
    return r;
  };
  {
    std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
    std::string err;
    const bool home = publish_session_decode_home(s, &err);
    require(home, err);
  }
  // Passes of the load's prefill chunk from position `from` to the prompt's end, the last one's token the prefill's.
  auto prefill = [&](int from) {
    flyx_round_result last{};
    for (int i = from; i < at; i += 32) {
      {
        std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
        succeeded(api, api->prefill(e->prefill_plan(), s.seq(), prompt.data() + i, std::min(32, at - i), &g));
      }
      last = read();
    }
    check(last.tokens[0] == seq[0], what + ": the prefill's token (from " + std::to_string(from) + ")");
  };
  prefill(0);
  // The checkpoint: at the prompt's end, or where the backend keeps a recurrence at a prefill chunk's boundary alone,
  // at the last one before it, from which a session prefills the rest again.
  const int kept = api->checkpoint(s.seq(), 0);
  std::printf("%s: a checkpoint at %d of %d\n", what.c_str(), kept, at);
  require(kept == at / e->prefill_align() * e->prefill_align(), "a checkpoint at the last boundary");
  auto from_checkpoint = [&]() {
    require(api->restore(s.seq(), 0, kept == at ? seq[0] : prompt[size_t(kept)]) == kept,
            "restore the prompt's checkpoint");
    if (kept < at) prefill(kept);
  };
  flyx_plan* plain = plain_round(e);
  auto round = [&](flyx_plan* plan, const flyx_gen_params& gp) {
    std::string err;
    const bool launched = launch_on(e, plan, s, &gp, &err);
    require(launched, err);
    return read();
  };
  flyx_plan* const mtp = mtp_round(e);
  std::vector<flyx_round_result> after;  // the MTP's round after k + 1 plain rounds
  for (int k = 0; mtp && k <= 3; ++k) {
    from_checkpoint();
    for (int j = 0; j <= k; ++j) round(plain, g);
    after.push_back(round(mtp, g));
  }
  for (bool tree : {false, true}) {
    const auto& widths = tree ? e->tree_widths() : e->lookup_widths();
    size_t pick = widths.size();
    for (size_t i = 0; i < widths.size() && pick == widths.size(); ++i)
      if (widths[i] >= 3 && widths[i] <= 15) pick = i;
    if (pick == widths.size()) {  // (cpu_ref verifies no tree beside a drafter with a context of its own)
      check(tree && mtp && e->options().backend == "cpu_ref",
            what + (tree ? ": a tree of given drafts" : ": a chain of given drafts"));
      continue;
    }
    const int W = widths[pick];
    flyx_plan* plan = tree ? e->tree_plan(pick) : e->lookup_plan(pick);
    for (int k : tree ? std::vector<int>{0, 2} : std::vector<int>{0, 1, 2, 3}) {
      if (k > W) continue;
      from_checkpoint();
      std::vector<int32_t> drafts(static_cast<size_t>(W)), parents(static_cast<size_t>(W), -1);
      for (int j = 0; j < W; ++j) drafts[size_t(j)] = (seq[size_t(1 + std::min(j, 3))] + 1 + j) % V;  // none chosen
      if (tree) {  // node 0 a wrong child of the anchor; nodes 1 -> 2 the path
        if (k == 2) {
          drafts[1] = seq[1];
          drafts[2] = seq[2];
          parents[2] = 1;
        }
      } else {
        for (int j = 0; j < k; ++j) drafts[size_t(j)] = seq[size_t(1 + j)];
        for (int j = 1; j < W; ++j) parents[size_t(j)] = j - 1;
      }
      flyx_gen_params given = g;
      given.drafts = drafts.data();
      given.n_drafts = W;
      given.drafts_at = at + 1;
      given.parents = tree ? parents.data() : nullptr;
      const flyx_round_result r = round(plan, given);
      const std::string how = what + (tree ? ": a tree of " : ": a chain of ") + std::to_string(W) +
                              " given drafts accepting " + std::to_string(k);
      check(r.n_accepted == k && r.n_tokens == k + 1 && std::equal(r.tokens, r.tokens + r.n_tokens, seq.begin() + 1),
            how + ": plain decoding's tokens");
      check(round(plain, g).tokens[0] == seq[size_t(k + 2)], how + ": the plain round after it continues them");
      require(api->rewind(s.seq(), at + 1, seq[1]) == 1, "rewind into the round");
      check(round(plain, g).tokens[0] == seq[2], how + ": rewound into the round, plain decoding's token");
      if (!mtp) continue;
      from_checkpoint();
      round(plan, given);
      check(same_round(round(mtp, g), after[size_t(k)]), how + ": the MTP's round after it, as after plain rounds");
    }
  }
}

void test_state(const FileSet& set, const std::string& backend, bool fused) {
  auto plain = load(set, options(set, backend, fused, Mode::kPlain));
  auto mtp = load(set, options(set, backend, fused, Mode::kMtp));
  const Json& c = long_case(set);
  const auto prompt = ints(c.at("prompt"));
  const int N = int(c.at("tokens").size()), V = plain->model().desc().vocab;
  const auto want = fresh(plain.get(), prompt, N).tokens;  // plain decoding's (test_decode holds them to the case's)
  const std::string what = set.label() + " state";
  // What follows reads plain decoding's tokens by position: a request that gave fewer (one refused) ends here.
  check(int(want.size()) == N, what + ": plain decoding's " + std::to_string(N) + " tokens");
  if (int(want.size()) != N) return;
  for (const Mode mode : {Mode::kGiven, Mode::kGivenMtp}) {
    auto given = load(set, options(set, backend, fused, mode));
    given_rounds(given.get(), prompt, want, what + (mode == Mode::kGivenMtp ? " (beside the MTP)" : ""));
  }
  // A checkpoint kept mid-prompt (a message boundary), then a prompt that leaves the first one there: restored (from
  // the last boundary of the backend's prefill chunks before it: every position's on cpu_ref), the rest prefilled,
  // decoding as a fresh session does.
  for (const int cut : {32, int(prompt.size()) / 2, int(prompt.size()) - 4}) {
    auto edited = prompt;
    edited[size_t(cut)] = edited[size_t(cut)] == 100 ? 101 : 100;
    const auto expected = fresh(plain.get(), edited, N).tokens;
    for (Engine* e : {plain.get(), mtp.get()}) {
      Session s(e);
      init(s);
      gen(s, prompt, 2, {}, nullptr, {}, {cut});
      const Out o = gen(s, edited, N);
      check(o.result.usage.reused_tokens == cut / e->prefill_align() * e->prefill_align() && o.tokens == expected,
            what + (e == mtp.get() ? " (MTP)" : "") + ": a checkpoint kept at " + std::to_string(cut) +
                " restored (" + std::to_string(o.result.usage.reused_tokens) +
                " reused), then decoding as a fresh session");
    }
  }
  // Continuing from an earlier point of the reply, and an edited last token.
  auto further = prompt;
  further.insert(further.end(), want.begin(), want.begin() + N / 2);
  auto last = prompt;
  last.back() = (last.back() + 1) % V;
  const auto edited_reply = fresh(plain.get(), last, N).tokens;
  for (Engine* e : {plain.get(), mtp.get()}) {
    const std::string who = what + (e == mtp.get() ? " (MTP)" : "");
    Session r(e);
    init(r);
    gen(r, prompt, N);
    const Out f = gen(r, further, N - N / 2);
    check(f.result.usage.reused_tokens > 0 && std::equal(f.tokens.begin(), f.tokens.end(), want.begin() + N / 2) &&
              int(f.tokens.size()) == N - N / 2,
          who + ": continued from inside the reply (" + std::to_string(f.result.usage.reused_tokens) + " of " +
              std::to_string(further.size()) + " reused)");
    check(gen(r, last, N).tokens == edited_reply, who + ": an edited last token, as a fresh session");
  }
  // Prompts below the indexer's top_k (dense attention), extended past it (sparse): as a fresh session.
  const int top_k = set.golden->at("top_k").get<int>();
  for (int len : {top_k - 3, top_k, top_k + 1}) {
    Session s(mtp.get());
    init(s);
    const std::vector<int32_t> head(prompt.begin(), prompt.begin() + len);
    const std::vector<int32_t> longer(prompt.begin(), prompt.begin() + len + 12);
    const Out a = gen(s, head, 6), b = gen(s, longer, 8);
    check(a.tokens == fresh(plain.get(), head, 6).tokens && b.tokens == fresh(plain.get(), longer, 8).tokens,
          what + ": " + std::to_string(len) + " tokens decoded past top_k " + std::to_string(top_k) + ", then " +
              std::to_string(longer.size()) + ", the MTP's tokens a fresh plain session's");
  }
  // A stop string: the output ends before its first occurrence, plain and speculative.
  const std::string full = plain->tokenizer().decode(want);
  const std::string stop = plain->tokenizer().decode({want.begin() + 10, want.begin() + 12});
  for (Engine* e : {plain.get(), mtp.get()}) {
    Session s(e);
    init(s);
    const Out o = gen(s, prompt, N, {}, nullptr, {stop});
    check(!stop.empty() && o.text == full.substr(0, full.find(stop)) && o.result.stop_string == stop &&
              o.result.usage.finish_reason == FLYX_FINISH_STOP,
          what + (e == mtp.get() ? " (MTP)" : "") + ": a stop string ends the output before it");
  }
}

// ---- fusion (CUDA, gate 2)

// What one engine gives on `prompt`: each prefill pass of `pass` rows (up to the load's chunk) and then each of
// `rounds` plain rounds, its tokens and its last row's logits.
struct Trail {
  std::vector<int32_t> tokens;
  std::vector<float> logits;
};

Trail trail(Engine* e, const std::vector<int32_t>& prompt, int rounds, int pass = 32) {
  const auto* api = e->api();
  const int V = e->model().desc().vocab, T = int(prompt.size());
  Session s(e);
  init(s);
  flyx_gen_params g{};
  g.top_p = 1;
  Trail t;
  auto keep = [&]() {
    flyx_round_result r{};
    succeeded(api, api->read(s.seq(), &r));
    t.tokens.insert(t.tokens.end(), r.tokens, r.tokens + r.n_tokens);
    const size_t at = t.logits.size();
    t.logits.resize(at + size_t(V));
    succeeded(api, api->logits(s.seq(), 0, t.logits.data() + at));
  };
  {
    std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
    std::string err;
    const bool home = publish_session_decode_home(s, &err);
    require(home, err);
  }
  for (int i = 0; i < T; i += pass) {
    {
      std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
      succeeded(api, api->prefill(e->prefill_plan(), s.seq(), prompt.data() + i, std::min(pass, T - i), &g));
    }
    keep();
  }
  flyx_plan* plain = plain_round(e);
  for (int r = 0; r < rounds; ++r) {
    std::string err;
    const bool launched = launch_on(e, plain, s, &g, &err);
    require(launched, err);
    keep();
  }
  return t;
}

// Gate 2: the generic regions (fusion=0: hc_read and hc_write apart, the gated delta product's token set spread into
// its pseudo-rows, the MLP's and moe_layer's unfused launches) give the fused regions' bits, on the first case's
// prompt and the long one's (past a pass and the indexer's top_k), and that one over and over past 1,024 tokens in one
// pass under i8_row=2 (sm_120 takes every Q8_0 projection's rows to per-row INT8, the files' being narrower than the
// default's rule: the fused producers leave them as fusion=0's GEMMs read them), and so their tokens; and the MTP's
// rounds, whose drafts' margins are the only numbers of theirs a round gives, after those prompts too (past 1,024
// tokens: the MTP's context, its norm for its attention, in that one pass).
void test_fusion(const FileSet& set) {
  const auto& cases = set.golden->at("cases");
  const auto long_prompt = ints(long_case(set).at("prompt"));
  std::vector<int32_t> wide;
  while (wide.size() <= 1024) wide.insert(wide.end(), long_prompt.begin(), long_prompt.end());
  auto same_trail = [&](Engine* f, Engine* g, const std::vector<int32_t>& prompt, int pass) {
    const Trail a = trail(f, prompt, 12, pass), b = trail(g, prompt, 12, pass);
    size_t differ = 0;
    for (size_t i = 0; i < a.logits.size() && i < b.logits.size(); ++i)
      differ += std::memcmp(&a.logits[i], &b.logits[i], sizeof(float)) != 0;
    check(a.tokens == b.tokens && a.logits.size() == b.logits.size() && differ == 0,
          set.label() + " fusion (" + std::to_string(prompt.size()) + " tokens): fusion=0 gives the fused passes' " +
              "and rounds' tokens and logits bit for bit (" + std::to_string(differ) + " of " +
              std::to_string(a.logits.size()) + " logits differ)");
  };
  auto fused = load(set, options(set, "cuda", true, Mode::kPlain));
  auto generic = load(set, options(set, "cuda", false, Mode::kPlain));
  for (const Json* c : {&cases.at(0), &long_case(set)})
    same_trail(fused.get(), generic.get(), ints(c->at("prompt")), 32);
  auto in_one_pass = [](EngineOptions* o) {
    o->prefill_chunk = o->max_ctx = 2048;
    o->backend_options += std::string(o->backend_options.empty() ? "" : ",") + "i8_row=2";
  };
  EngineOptions wf = options(set, "cuda", true, Mode::kPlain), wg = options(set, "cuda", false, Mode::kPlain);
  for (EngineOptions* o : {&wf, &wg}) in_one_pass(o);
  fused = load(set, wf);
  generic = load(set, wg);
  same_trail(fused.get(), generic.get(), wide, int(wide.size()));
  auto same_rounds = [&](Engine* f, Engine* g, const std::vector<int32_t>& prompt) {
    std::vector<flyx_round_result> a, b;
    const auto tokens = fresh(f, prompt, 24, {}, &a).tokens;
    const bool as_fused = fresh(g, prompt, 24, {}, &b).tokens == tokens;
    size_t same = 0;
    for (size_t i = 1; i < a.size() && i < b.size(); ++i) same += same_round(a[i], b[i]);
    check(as_fused && a.size() > 1 && a.size() == b.size() && same == a.size() - 1,
          set.label() + " fusion (" + std::to_string(prompt.size()) + " tokens): fusion=0 gives the MTP's rounds, " +
              "their drafts' margins bit for bit (" + std::to_string(same) + " of " + std::to_string(a.size()) +
              " less the prefill)");
  };
  fused = load(set, options(set, "cuda", true, Mode::kMtp));
  generic = load(set, options(set, "cuda", false, Mode::kMtp));
  for (const Json* c : {&cases.at(0), &long_case(set)}) same_rounds(fused.get(), generic.get(), ints(c->at("prompt")));
  EngineOptions mf = options(set, "cuda", true, Mode::kMtp), mg = options(set, "cuda", false, Mode::kMtp);
  for (EngineOptions* o : {&mf, &mg}) in_one_pass(o);
  fused = load(set, mf);
  generic = load(set, mg);
  same_rounds(fused.get(), generic.get(), wide);
}

// ---- expert offload (CUDA, gate 4 across residency)

// Where an engine keeps the target's routed experts in its prompt passes: a hand plan's rules (experts in groups of
// `group`: 1, an expert an object, the decode expert cache's layers) and the backend options beside the set's own;
// `few`: its rounds keep a few of a layer's experts on the device (EngineOptions::decode_experts).
struct Residency {
  std::string name, options;
  Json rules = Json::array();
  int group = 8;
  bool few = false;
  bool per_group = false;  // the passes run a bank at a time without the experts' group table
};

// A prompt and its passes: `rows` each, run whole, or layer by layer in sub-batches of `sub_rows`.
struct Passes {
  int prompt = 0, rows = 0, sub_rows = 0;
};

// The layers of a published plan with experts off the device.
int cold_layers(const std::vector<plan::LayerResidency2D>& layers) {
  int cold = 0;
  for (const auto& l : layers) cold += l.resident_experts < l.total_experts;
  return cold;
}

// Whether a placement's rules put experts off the device.
bool cold_layers_asked(const Json& rules) {
  for (const Json& r : rules)
    if (r.at("kind") == "expert_group" && r.at("keep") != "resident") return true;
  return false;
}

constexpr uint64_t kGranule = 2u << 20;  // the pages the device's pool maps
constexpr uint64_t kBudgetStep = kGranule / 8;  // less than a page: the pool's pages and the stage beside it both count
constexpr uint64_t kRoomy = 1u << 30;  // holds the tiny model whole, whatever else is on the device

// The budgets home_within raised past: those the planner fit no decode layout in, and those whose layout it fit but
// the backend's enter_decode refused (the planner's peak below the device pool's).
struct Refused {
  int planner = 0, backend = 0;
};

// publish_session_decode_home for rounds of session s up to position `at`, as a request's decode home is published
// (Generation::ensure_decode_home: the prompt's prefill plans released first), the decode layout solved for
// `*device_bytes` of device memory: raised, kBudgetStep at a time, to the least above it that a layout fits in, each
// budget refused on the way counted in `refused`.
exec::PreparedStep home_within(Session& s, int at, uint64_t* device_bytes, Refused* refused) {
  Engine& e = *s.engine();
  if (e.generations() <= 1) e.release_unified_prefill_plans();
  exec::LoopContext ctx = e.make_unified_loop_context(s.plan_session_id());
  ctx.snapshot_state = [live = ctx.snapshot_state, device_bytes](const plan::WorkBatch& work) {
    plan::RuntimeStateSnapshot state = live(work);
    state.budgets.device_bytes = *device_bytes;
    if (state.decode_budgets) state.decode_budgets->device_bytes = *device_bytes;
    return state;
  };
  exec::UnifiedExecutionLoop loop;
  loop.bind(ctx, unified_session_binding(e, s, at));
  const plan::WorkBatch work =
      unified_session_work_batch(e.make_unified_work_batch(1, at, /*is_decode_round=*/true, s.plan_session_id()),
                                 loop.bound_model().session.kv_geometry.get(), s.capacity());
  exec::PreparedStep step = loop.prepare_step(work);
  for (; !step.ok && *device_bytes < kRoomy; step = loop.prepare_step(work)) {
    ++(step.failure == exec::PrepareFailure::rejected ? refused->planner : refused->backend);
    *device_bytes += kBudgetStep;
  }
  if (step.ok) e.note_resource_phase(step.allocated.phase);
  return step;
}

// What one engine gives from a prompt: the logits of its passes' last rows, of plain rounds and of every row of a round
// of given drafts, the tokens of all of them, and the MTP's rounds.
struct Placed {
  std::vector<int32_t> tokens;
  std::vector<float> logits;
  std::vector<flyx_round_result> drafted;
  size_t last_pass_tokens = 0, last_pass_logits = 0;  // where the last prompt pass's tokens and logits begin
  int cold_in_passes = std::numeric_limits<int>::max(), cold_in_rounds = 0;  // layers with experts off the device
  uint64_t held = 0;                                                         // what the rounds' layout holds on it
  std::string home;  // the rounds' layout for the messages: the experts resident a layer, * its dense weights are not
  plan::UnifiedPlan first_pass;  // the plan the first pass ran under
  Refused refused;               // the budgets the rounds' layout was raised past
};

// The passes under the engine's hand plan, then the rounds under the first decode layout from `device_bytes` up
// (home_within).
Placed placed(Engine* e, const std::vector<int32_t>& prompt, const Passes& passes, uint64_t device_bytes,
              const std::string& what) {
  const auto* api = e->api();
  const int T = int(prompt.size()), V = e->model().desc().vocab;
  Placed out;
  Session s(e);
  init(s);
  flyx_gen_params g{};
  g.top_p = 1;
  auto read = [&](int logit_rows) {
    flyx_round_result r{};
    succeeded(api, api->read(s.seq(), &r));
    out.tokens.insert(out.tokens.end(), r.tokens, r.tokens + r.n_tokens);
    for (int row = 0; row < logit_rows; ++row) {
      const size_t at = out.logits.size();
      out.logits.resize(at + size_t(V));
      succeeded(api, api->logits(s.seq(), row, out.logits.data() + at));
    }
    return r;
  };
  for (int at = 0; at < T; at += passes.rows) {
    {
      std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
      exec::PreparedStep published;
      flyx_plan* pass = test::publish_unified_pass(*e, s, at, passes.rows, what, -1, &published);
      if (at == 0) out.first_pass = published.plan;
      out.cold_in_passes = std::min(out.cold_in_passes, cold_layers(e->plan_allocator().active_layers()));
      succeeded(api, api->prefill(pass, s.seq(), prompt.data() + at, passes.rows, &g));
    }
    out.last_pass_tokens = out.tokens.size();
    out.last_pass_logits = out.logits.size();
    read(1);
  }
  require(api->checkpoint(s.seq(), 0) == T, "a checkpoint at the prompt's end");
  auto round = [&](flyx_plan* plan, const flyx_gen_params& gen, int logit_rows) {
    {
      std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
      const exec::PreparedStep home = home_within(s, T + 64, &device_bytes, &out.refused);
      require(home.ok, "the rounds' home: " + home.error);
      if (out.home.empty()) {
        out.cold_in_rounds = cold_layers(home.plan.layers);
        out.held = home.plan.held_peak_bytes;
        for (const auto& l : home.plan.layers)
          out.home += " " + std::to_string(l.resident_experts) + "/" + std::to_string(l.total_experts) +
                      (l.dense_on_device ? "" : "*");
      }
      succeeded(api, api->launch(plan, s.seq(), &gen));
    }
    return read(logit_rows);
  };
  // Plain rounds, then their tokens given as the drafts of one round, its last one wrong, and a plain round after it.
  const auto& widths = e->lookup_widths();
  size_t pick = widths.size();
  for (size_t i = 0; i < widths.size(); ++i)
    if (widths[i] <= 15 && (pick == widths.size() || widths[i] > widths[pick])) pick = i;
  require(pick < widths.size(), "a round of given drafts");
  const int W = widths[pick];
  flyx_plan* const plain = plain_round(e);
  std::vector<int32_t> chain{out.tokens.back()};
  for (int i = 0; i <= W; ++i) chain.push_back(round(plain, g, 1).tokens[0]);
  auto back = [&]() { require(api->restore(s.seq(), 0, chain[0]) == T, "restore the prompt's checkpoint"); };
  back();
  std::vector<int32_t> drafts(chain.begin() + 1, chain.begin() + 1 + W);
  drafts.back() = (drafts.back() + 1) % V;
  flyx_gen_params given = g;
  given.drafts = drafts.data();
  given.n_drafts = W;
  given.drafts_at = T + 1;
  const flyx_round_result r = round(e->lookup_plan(pick), given, W + 1);
  check(r.n_accepted == W - 1 && r.n_tokens == W && std::equal(r.tokens, r.tokens + W, chain.begin() + 1),
        what + ": " + std::to_string(W) + " given drafts, all but the last accepted: plain decoding's tokens");
  round(plain, g, 1);
  if (flyx_plan* const mtp = mtp_round(e)) {
    back();
    for (int i = 0; i < 8; ++i) out.drafted.push_back(round(mtp, g, 0));
    round(plain, g, 1);
  }
  return out;
}

// What a placement's rules (test::PlacementPlan's: experts in groups of `group`, a later rule over an earlier one)
// make of the plan its first pass runs under, empty where it holds: the hand plan, layer by layer where asked; each
// MoE layer's experts all resident, none, or the one group kept; each layer's dense weights and the head's on the
// device or streamed; experts off the device read in place from host memory (mapped: host_read) or streamed (paged).
std::string placement_refusal(const Json& rules, const plan::UnifiedPlan& p, bool layer_by_layer, int group) {
  bool experts_off = false, one_group = false, mapped = false, dense = false, head = false;
  for (const Json& r : rules) {
    const std::string kind = r.at("kind"), keep = r.at("keep");
    if (kind == "expert_group" && keep == "resident") {
      one_group = true;
    } else if (kind == "expert_group") {
      experts_off = true;
      mapped = keep == "host_read";
    }
    dense = dense || kind == "dense_weights";
    head = head || kind == "head_weights";
  }
  if (!p.manual_origin) return "not the hand plan";
  if ((p.shape.order == interfaces::ManifestOrder::layer_by_layer) != layer_by_layer)
    return layer_by_layer ? "pass by pass" : "layer by layer";
  if (p.layers.size() < 3) return "no layers";
  if (p.layers.back().dense_on_device == head) return head ? "the head on the device" : "the head streamed";
  for (size_t i = 1; i + 1 < p.layers.size(); ++i) {  // layers[0]: the embedding; the last: the head
    const plan::LayerResidency2D& l = p.layers[i];
    const std::string layer = "layer " + std::to_string(i - 1) + ": ";
    if (l.dense_on_device == dense) return layer + "its dense weights " + (dense ? "on the device" : "streamed");
    const int want = l.total_experts == 0 || !experts_off ? l.total_experts : one_group ? group : 0;
    if (l.resident_experts != want)
      return layer + std::to_string(l.resident_experts) + " of " + std::to_string(l.total_experts) +
             " experts resident, not " + std::to_string(want);
  }
  if (mapped == p.host_read_keys.empty()) return mapped ? "no object read in place" : "objects read in place";
  return {};
}

// Gate 4 across residency: with the routed experts mapped (expert_path=mapped: read in place from host memory) and in
// paged groups that the prompt's passes stream, and with the dense and head weights streamed beside resident experts,
// the tokens and one chunking's logits (each pass's last row, every round's rows) are the resident experts' bit for
// bit, in passes and in rounds, and so are the MTP's rounds.  Each first pass runs under its hand plan, placed as its
// rules ask (placement_refusal).  Pass by pass and layer by layer, beside the MTP; the rounds under the decode layouts
// found from budgets that hold every expert (whose rounds then keep every expert on the device), from about half of the
// device memory those take (the bits alone), and from as little as a layout can (experts off the device where the
// passes put them off).  Experts in pageable memory (the plan's host tier for the passes, as pinned_host_mb=0 does not
// change a plan file's; pinned_host_mb=0 for the rounds' layouts) leave a layout little to save beside the stage its
// rounds copy them through: their rounds find experts off the device in some of a storage type's layouts, not in each
// (none where the experts fit in what the pool's last page leaves, as Nano's MXFP4 ones), which are counted in
// `pageable_cold`.  The budgets each layout was raised past are printed: those the planner found no layout in, and
// those whose layout the backend's enter_decode refused.  With the experts mapped an expert an object (groups of 1) and
// rounds that keep a few of a layer's experts on the device (decode_experts: 6 of Nano's 16, 8 of Flash's 24, as
// expert_cache_test's; the budgets' layouts alone may leave a layer fewer than a round routes to), every layout's
// rounds leave experts off the device, and every set's layers (MXFP4 experts, or the F32 sets' as rows of bf16, which
// rounds read through the layer's group tables) take the decode expert cache: its rounds copy the cold experts they
// route to over resident ones, and give the same bits, and so do the same placements with the cache off
// (expert_cache=0), whose rounds copy none.
// On the MXFP4 experts the CPU also computes part of the cache's misses (expert_path=hybrid), in time or late, as
// checked in the backend's verbose report.  The F32 sets refuse this option (test_hybrid_options).
void test_offload(const FileSet& set, int* pageable_cold) {
  const Json host = {{"kind", "expert_group"}, {"keep", "host_read"}};
  const Json streamed = {{"kind", "expert_group"}, {"keep", "streamed"}};
  const Json pageable = {{"kind", "expert_group"}, {"keep", "streamed"}, {"host", "pageable"}};
  const Json one = {{"kind", "expert_group"}, {"parts", {0}}, {"keep", "resident"}};
  const Json dense = {{"kind", "dense_weights"}, {"keep", "streamed"}};
  const Json head = {{"kind", "head_weights"}, {"keep", "streamed"}};
  const Residency placements[] = {
      {"resident", ""},
      {"resident, moe_tables=0", "moe_tables=0", Json::array(), 8, false, true},
      {"resident, the dense and head weights streamed", "", Json::array({dense, head})},
      {"mapped", "expert_path=mapped", Json::array({host})},
      {"mapped but for a group a layer, the dense weights streamed", "expert_path=mapped",
       Json::array({dense, host, one})},
      {"paged", "", Json::array({streamed})},
      {"paged but for a group a layer", "", Json::array({streamed, one})},
      {"paged, fusion=0", "fusion=0", Json::array({streamed})},
      {"paged, moe_tables=0", "moe_tables=0", Json::array({streamed}), 8, false, true},
      {"paged, a layer's last group smaller (no group table)", "", Json::array({streamed}), 5, false, true},
      {"paged from pageable memory", "pinned_host_mb=0", Json::array({pageable})},
      {"mapped, an expert an object, a few in rounds (the decode expert cache)", "expert_path=mapped",
       Json::array({host}), 1, true},
      {"mapped, an expert an object, a few in rounds, the cache off", "expert_path=mapped,expert_cache=0",
       Json::array({host}), 1, true},
      {"hybrid, an expert an object, a few in rounds, the CPU computing part of the misses", "expert_path=hybrid",
       Json::array({host}), 1, true},
      {"hybrid, an expert an object, a few in rounds, the CPU computing misses, its answers late",
       "expert_path=hybrid,expert_cache_cpu_share=1000,expert_hybrid_wait_us=0", Json::array({host}), 1, true},
  };
  const int few = set.flavour == "nano" ? 6 : 8;  // of 16 and 24 experts, 4 and 6 of them a token's
  const auto start = ints(long_case(set).at("prompt"));
  SamplingParams sampling;
  sampling.temperature = 0.8f;
  sampling.top_p = 0.95f;
  sampling.seed = 11;
  for (const Passes& passes : {Passes{64, 32}, Passes{320, 320, 160}}) {
    std::vector<int32_t> prompt;
    for (size_t i = 0; i < size_t(passes.prompt); ++i) prompt.push_back(start[i % start.size()]);
    Placed resident, bank_resident;
    std::vector<int32_t> greedy, sampled;
    for (const Residency& r : placements) {
      // The F32 sets store the experts in bf16. A bank keeps its inputs in float32, while
      // a pass through the table rounds them to bf16 (moe_bf16_pass). Match arithmetic
      // across placements. MXFP4 always has the same reference, with or without a table.
      const bool bank_inputs = r.per_group && set.name == "F32";
      if (r.rules.empty() && r.per_group && !bank_inputs) continue;
      Placed& want = bank_inputs ? bank_resident : resident;
      const std::string what = set.label() + ", " + (passes.sub_rows ? "layer by layer, " : "") + "experts " + r.name;
      const bool from_pageable = r.options.find("pinned_host_mb") != std::string::npos;
      const bool split = interfaces::backend_opt_get(r.options, "expert_path") == "hybrid";
      if (split && set.name == "F32") continue;
      std::unique_ptr<flyx::test::StderrCapture> log;
      if (split)
        log = std::make_unique<flyx::test::StderrCapture>(std::filesystem::temp_directory_path() /
                                                          "nemochonk_test_split.log");
      try {
        test::PlacementPlan plan(passes.rows, r.rules, r.group, passes.sub_rows);
        EngineOptions o = options(set, "cuda", true, Mode::kGivenMtp);
        o.backend_options = r.options;
        o.prefill_chunk = passes.rows;
        o.max_ctx = 512;
        o.resource_plan_file = plan.path();
        if (r.few) o.decode_experts = few;
        if (split) o.verbose = 1;
        auto e = load(set, o);
        check(mtp_round(e.get()) != nullptr, what + ": the MTP's rounds");
        const auto g = fresh(e.get(), prompt, 24).tokens, p = fresh(e.get(), prompt, 24, sampling).tokens;
        if (r.rules.empty() && !r.per_group) {
          greedy = g;
          sampled = p;
        } else {
          check(g == greedy && p == sampled, what + ": the resident experts' greedy and sampled tokens");
        }
        if (r.rules.empty()) {
          want = placed(e.get(), prompt, passes, kRoomy, what);
          check(want.cold_in_passes == 0 && want.cold_in_rounds == 0, what + ": every expert on the device");
          continue;
        }
        const bool experts_off = cold_layers_asked(r.rules);
        std::string homes;
        for (const uint64_t from : {kRoomy, want.held / 2, kGranule}) {
          const Placed got = placed(e.get(), prompt, passes, from, what);
          const std::string home = what + ", rounds on" + got.home;
          homes += " [" + got.home.substr(1) + "]";
          if (got.refused.planner + got.refused.backend > 0)
            std::printf("%s: from %llu bytes, %d budgets without a layout, %d layouts enter_decode refused\n",
                        home.c_str(), static_cast<unsigned long long>(from), got.refused.planner,
                        got.refused.backend);
          const std::string placement = placement_refusal(r.rules, got.first_pass, passes.sub_rows > 0, r.group);
          check(placement.empty(), home + ": its passes placed as its rules ask" +
                                       (placement.empty() ? "" : " (" + placement + ")"));
          size_t differ = got.logits.size() != want.logits.size(), rounds = 0;
          for (size_t i = 0; i < got.logits.size() && i < want.logits.size(); ++i)
            differ += std::memcmp(&got.logits[i], &want.logits[i], sizeof(float)) != 0;
          for (size_t i = 0; i < got.drafted.size() && i < want.drafted.size(); ++i)
            rounds += same_round(got.drafted[i], want.drafted[i]);
          *pageable_cold += from_pageable && got.cold_in_rounds > 0;
          // Its rounds: every expert on the device given room for them (with a few kept, some off it from any room);
          // from a granule, some off it (but where they are pageable: see above); from half the room, wherever the
          // layout found puts them.
          check((got.cold_in_passes > 0) == experts_off &&
                    (r.few              ? got.cold_in_rounds > 0
                     : from == kRoomy   ? got.cold_in_rounds == 0
                     : from == kGranule ? got.cold_in_rounds > 0 || from_pageable || !experts_off
                                        : true),
                home + ": placed as asked (" + std::to_string(got.cold_in_passes) +
                    " layers with experts off the device in its passes, " + std::to_string(got.cold_in_rounds) +
                    " in its rounds)");
          check(got.tokens == want.tokens && differ == 0 && got.drafted.size() == want.drafted.size() &&
                    rounds == want.drafted.size(),
                home + ": the resident experts' tokens, logits (" + std::to_string(differ) + " of " +
                    std::to_string(want.logits.size()) + " differ) and MTP rounds (" + std::to_string(rounds) +
                    " of " + std::to_string(want.drafted.size()) + ") bit for bit");
        }
        std::printf("%s: the resident experts' bits, the rounds on (resident of each layer's experts, * its dense "
                    "weights not)%s\n",
                    what.c_str(), homes.c_str());
        if (r.few) {
          // The layers the backend names for the cache (expert_cache_layers): with it on, the MoE layers; off, none.
          // The rounds since the load (expert_cache_stats waits for them): where layers take it, experts copied into
          // its slots; elsewhere, none found or copied.
          uint32_t named = 0;
          require(e->api()->expert_cache_layers &&
                      e->api()->expert_cache_layers(e->bmodel(), nullptr, 0, &named) == 0,
                  "expert_cache_layers");
          flyx_expert_cache_stats cache{};
          require(e->api()->expert_cache_stats && e->api()->expert_cache_stats(e->bmodel(), &cache) == 0,
                  "expert_cache_stats");
          const bool on = r.options.find("expert_cache=0") == std::string::npos;
          std::printf("%s: %u layers take the decode expert cache; it found %llu experts and copied %llu\n",
                      what.c_str(), named, static_cast<unsigned long long>(cache.hits),
                      static_cast<unsigned long long>(cache.fills));
          check((named > 0) == on, what + ": " + std::to_string(named) + " layers take the cache");
          const bool all_misses = r.options.find("expert_cache_cpu_share=1000") != std::string::npos;
          const bool served = cache.fills > 0 || (all_misses && cache.mapped > 0);
          check(named > 0 ? served : cache.hits + cache.fills == 0,
                what + (named > 0 ? ": its rounds served cache misses"
                                  : ": no round found or copied an expert in a cache"));
        }
        if (split) {
          e.reset();
          const std::string said = log->finish();
          const long cpu = flyx::test::reported_before(said, " experts taken by the CPU");
          const long missed = flyx::test::reported_before(said, " of them late or refused");
          check(cpu > 0 && (r.options.find("wait_us=0") == std::string::npos || missed > 0),
                what + ": the CPU took " + std::to_string(cpu) + " missing experts, " + std::to_string(missed) +
                    " late or refused");
        }
      } catch (const std::exception& err) {
        check(false, what + ": " + err.what());
      }
    }
  }
}

// The prompt passes' experts on MXFP8 inputs (moe_pass_mxfp8=1), the rounds' on 8-bit ones: taken where the GPU has the
// kernels, and speculation, fusion and residency change no bit.
void test_prompt_mxfp8(const FileSet& set) {
  const std::string who = set.label() + " moe_pass_mxfp8";
  const Passes passes{64, 32};
  const auto start = ints(long_case(set).at("prompt"));
  std::vector<int32_t> prompt;
  for (size_t i = 0; i < size_t(passes.prompt); ++i) prompt.push_back(start[i % start.size()]);
  auto run_of = [&](const std::string& backend_options, const Json& rules) {
    test::PlacementPlan plan(passes.rows, rules, 8, passes.sub_rows);
    EngineOptions o = options(set, "cuda", true, Mode::kGivenMtp);
    o.backend_options = backend_options;
    o.prefill_chunk = passes.rows;
    o.max_ctx = 512;
    o.resource_plan_file = plan.path();
    auto e = load(set, o);
    return placed(e.get(), prompt, passes, kRoomy, who + " (" + backend_options + ")");
  };
  auto same = [](const Placed& a, const Placed& b) {
    bool rounds = a.drafted.size() == b.drafted.size();
    for (size_t i = 0; rounds && i < a.drafted.size(); ++i) rounds = same_round(a.drafted[i], b.drafted[i]);
    return rounds && a.tokens == b.tokens && a.logits.size() == b.logits.size() &&
           std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)) == 0;
  };
  const Json none = Json::array(), streamed = {{"kind", "expert_group"}, {"keep", "streamed"}};
  flyx_device_info device{};
  require(load(set, options(set, "cuda", true, Mode::kPlain))->api()->probe(&device) == 0, who + ": the device");
  const bool kernels = device.fp4_inputs != 0;  // sm_120's block-scaled tensor cores, in a build with their kernels
  const Placed q8 = run_of("", none), mxfp8 = run_of("moe_pass_mxfp8=1", none);
  check(same(q8, mxfp8) != kernels, who + (kernels ? ": other bits than 8-bit inputs give, on a GPU with the kernels"
                                                   : ": the 8-bit inputs' bits, on a GPU without the kernels"));
  check(same(run_of("moe_mmq=0", none), run_of("moe_mmq=0,moe_pass_mxfp8=1", none)),
        who + ": with moe_mmq=0 the bits of moe_mmq=0 alone");
  check(same(mxfp8, run_of("moe_pass_mxfp8=1,fusion=0", none)), who + ": fusion=0 gives the fused bits");
  check(same(mxfp8, run_of("moe_pass_mxfp8=1", Json::array({streamed}))), who + ": paged experts give the resident ones' bits");

  SamplingParams sampling;
  sampling.temperature = 0.8f;
  sampling.top_p = 0.95f;
  sampling.seed = 11;
  auto tokens = [&](Mode mode) {
    EngineOptions o = options(set, "cuda", true, mode);
    o.backend_options += std::string(o.backend_options.empty() ? "" : ",") + "moe_pass_mxfp8=1";
    auto e = load(set, o);
    return std::pair(fresh(e.get(), prompt, 24).tokens, fresh(e.get(), prompt, 24, sampling).tokens);
  };
  check(tokens(Mode::kMtp) == tokens(Mode::kPlain), who + ": the MTP's tokens are plain decoding's, greedy and sampled");
}

// Gate 4 for a layer-major pass beside the MTP: a prompt of 320 rows in one pass layer by layer, its sub-passes of 160
// rows, and in two passes of 160 rows each, both under their hand plans with every weight on the device.  The MTP's
// context of the prompt (its K/V, index keys and ring) is what its rounds draft from: its rounds after the prompt, their
// drafts' margins included, are bit for bit the same, and so are the last row's logits, the tokens and the logits of
// the plain rounds and of every row of a round of given drafts.
void test_layer_major_mtp(const FileSet& set) {
  const auto start = ints(long_case(set).at("prompt"));
  std::vector<int32_t> prompt;
  for (size_t i = 0; i < 320; ++i) prompt.push_back(start[i % start.size()]);
  Placed by[2];
  for (const bool layer_major : {false, true}) {
    const Passes passes = layer_major ? Passes{320, 320, 160} : Passes{320, 160};
    const std::string what = set.label() + (layer_major ? ", layer by layer" : ", pass by pass") + " beside the MTP";
    test::PlacementPlan plan(passes.rows, Json::array(), 8, passes.sub_rows);
    EngineOptions o = options(set, "cuda", true, Mode::kGivenMtp);
    o.prefill_chunk = passes.rows;
    o.max_ctx = 512;
    o.resource_plan_file = plan.path();
    auto e = load(set, o);
    require(mtp_round(e.get()) != nullptr, what + ": the MTP's rounds");
    if (layer_major) {
      // The planner offers the layer-major shape: its budgets callback answers it (a shape the backend runs no pass of
      // has no workspace quote, so no budgets, and the planner never ranks it).
      plan::HandPlanShape sh;
      sh.rows = sh.pass_rows = passes.rows;
      sh.order = interfaces::ManifestOrder::layer_by_layer;
      sh.sub_rows = passes.sub_rows;
      Session s(e.get());
      init(s);
      const exec::LoopContext ctx = e->make_unified_loop_context(s.plan_session_id());
      check(ctx.budget_for_shape && ctx.budget_for_shape(sh).has_value(),
            what + ": the planner's budgets of the layer-major shape");
    }
    Placed& got = by[layer_major];
    got = placed(e.get(), prompt, passes, kRoomy, what);
    const std::string placement = placement_refusal(Json::array(), got.first_pass, layer_major, 8);
    check(placement.empty(), what + ": its passes as its plan asks" + (placement.empty() ? "" : " (" + placement + ")"));
  }
  const Placed &pass = by[0], &layer = by[1];
  const std::string what = set.label() + ", a layer-major pass beside the MTP against passes of its sub-passes' rows";
  const bool tokens = std::equal(pass.tokens.begin() + std::ptrdiff_t(pass.last_pass_tokens), pass.tokens.end(),
                                 layer.tokens.begin() + std::ptrdiff_t(layer.last_pass_tokens), layer.tokens.end());
  const size_t logits = pass.logits.size() - pass.last_pass_logits;
  const bool same_logits =
      logits == layer.logits.size() - layer.last_pass_logits &&
      std::memcmp(pass.logits.data() + pass.last_pass_logits, layer.logits.data() + layer.last_pass_logits,
                  logits * sizeof(float)) == 0;
  size_t rounds = 0;
  for (size_t i = 0; i < pass.drafted.size() && i < layer.drafted.size(); ++i)
    rounds += same_round(pass.drafted[i], layer.drafted[i]);
  check(!pass.drafted.empty() && pass.drafted.size() == layer.drafted.size() && rounds == pass.drafted.size(),
        what + ": the MTP's rounds bit for bit (" + std::to_string(rounds) + " of " +
            std::to_string(pass.drafted.size()) + ")");
  check(tokens && same_logits, what + ": the tokens and logits after the prompt bit for bit");
}

// ---- the image case

// The image case's request on `e`: its prompt with the image encoded by e's tower, as a chat's is prepared (its span,
// its rows on the [IMG] tokens).  The tower's tokens and rows are the golden's.
GenerateRequest image_request(const FileSet& set, Engine* e, const std::string& what) {
  const Json& c = set.golden->at("image");
  interfaces::ImageInput img;
  std::shared_ptr<const vision::CachedVision> cv;
  std::string err;
  const bool read = vision::load_image_file(set.image, &img, &err);
  require(read, err);
  require(e->has_vision(), what + ": no vision tower");
  const bool encoded = e->encode_image(img, e->image_token_budget(img.detail, 1), &cv, &err);
  require(encoded, what + ": the image: " + err);
  const auto want = c.at("embeds64").get<std::vector<std::vector<double>>>();
  const size_t D = size_t(e->model().desc().hidden);
  require(cv->tokens == ints(c.at("image_tokens")) && cv->embed_offsets == ints(c.at("embed_offsets")) &&
              cv->n_embeds == int(want.size()) && cv->embeds.size() == want.size() * D,
          what + ": the image's tokens and the offsets of its rows");
  double off = 0, all = 0;
  for (size_t i = 0; i < want.size(); ++i)
    for (size_t j = 0; j < D; ++j) {
      off += (cv->embeds[i * D + j] - want[i][j]) * (cv->embeds[i * D + j] - want[i][j]);
      all += want[i][j] * want[i][j];
    }
  std::printf("%s: the tower's rows %.2g from transformers' (RMS relative)\n", what.c_str(), std::sqrt(off / all));
  // pixtral_oracle.py's bound for the float32 rows, which 16 patches take on CUDA too
  check(std::sqrt(off / all) < 1e-5, what + ": the tower's rows are transformers'");

  GenerateRequest rq;
  rq.prompt = ints(c.at("prompt"));
  rq.max_new_tokens = int(c.at("tokens").size());
  rq.ignore_eos = true;
  interfaces::MediaSpan span;
  span.token_pos = c.at("at").get<int>();
  span.n_tokens = int32_t(cv->tokens.size());
  span.sha256 = img.sha256;
  std::copy_n(cv->grid_thw.begin(), 3, span.grid_thw);
  span.n_embeds = cv->n_embeds;
  span.embed_offsets = cv->embed_offsets;
  rq.media_spans = {span};
  rq.prompt_embeds = cv->embeds;
  for (int32_t offset : cv->embed_offsets) rq.prompt_embed_rows.push_back(span.token_pos + offset);
  return rq;
}

// A text that spells [IMG] where no image is: read as the token where a caller writes a raw prompt, as plain bytes in a
// chat message's text, and never given a row of the tower's.
void image_spelled(const FileSet& set, Engine* e, const std::string& what) {
  Request text;
  text.chat = false;
  text.text = "a[IMG]b";
  RenderedChat rendered;
  PreparedRequest prepared;
  std::string err;
  Session s(e);
  init(s);
  const bool prepared_ok = render_request(e->chat(), e->tokenizer(), text, &rendered, &err) &&
                           prepare_request(*e, s, text, rendered, &prepared, &err);
  require(prepared_ok, what + ": a raw prompt that spells [IMG]: " + err);
  const int32_t img = e->model().vision()->placeholder_token();
  const auto& p = prepared.gen;
  check(std::count(p.prompt.begin(), p.prompt.end(), img) == 1 && p.media_spans.empty() && p.prompt_embeds.empty() &&
            p.prompt_embed_rows.empty(),
        what + ": a raw prompt that spells [IMG] has the token, and no image's rows");
  const std::vector<TextSpan> none;  // no span of a chat message's text is read for control tokens
  const auto user = e->tokenizer().encode(text.text, &none);
  check(!user.empty() && std::count(user.begin(), user.end(), img) == 0 && e->tokenizer().decode(user) == text.text,
        what + ": [IMG] in a message's text stays text");
}

// An image of w x h pixels, and what e's tower makes of it (one of a prompt's three).
struct Encoded {
  std::shared_ptr<interfaces::ImageInput> image = std::make_shared<interfaces::ImageInput>();
  std::shared_ptr<const vision::CachedVision> rows;
};
Encoded encoded(Engine* e, int w, int h, const std::string& what) {
  const std::string head = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
  std::vector<uint8_t> bytes(head.begin(), head.end());
  for (int i = 0; i < 3 * w * h; ++i) bytes.push_back(uint8_t(i * 7 + w));
  Encoded out;
  std::string err;
  const bool encoded =
      vision::make_image_from_bytes(std::move(bytes), "image/x-portable-pixmap", "", out.image.get(), &err) &&
      e->encode_image(*out.image, e->image_token_budget(out.image->detail, 3), &out.rows, &err);
  require(encoded, what + ": an image of " + std::to_string(w) + " x " + std::to_string(h) + ": " + err);
  return out;
}

// A chat's images as its request is prepared, by a template that writes the results of parallel calls in the calls'
// order (as NemoChonk's does): a user turn's image beside text that spells [IMG], and a result's image each, the
// results in the calls' order and in the other.  Every image's tokens and rows are its own, right after its text.
void image_chat(const FileSet& set, Engine* e, const std::string& what) {
  const Encoded user = encoded(e, 56, 56, what), wide = encoded(e, 112, 28, what), tall = encoded(e, 28, 56, what);
  auto message = [](const std::string& role, const std::string& text, const Encoded& image, const std::string& call) {
    ChatMessage m;
    m.role = role;
    m.tool_call_id = call;
    m.parts = {interfaces::ContentPart::make_text(text), interfaces::ContentPart::make_image(image.image)};
    return m;
  };
  ChatMessage calls;
  calls.role = "assistant";
  calls.tool_calls = {{"a", "wide", interfaces::ojson::object()}, {"b", "tall", interfaces::ojson::object()}};
  const ChatMessage asked = message("user", "a[IMG]b", user, ""), first = message("tool", "W", wide, "a"),
                    second = message("tool", "T", tall, "b");
  struct Place {
    const Encoded* image;
    std::string before, after;  // the prompt's text up to the image from the one before it, and what follows it
  };
  std::vector<int32_t> in_order;
  for (const bool swapped : {false, true}) {
    const std::string how = what + ", a chat's images, the results " + (swapped ? "swapped" : "in the calls' order");
    Request rq;
    rq.messages = {asked, calls, swapped ? second : first, swapped ? first : second};
    RenderedChat rendered;
    PreparedRequest prepared;
    std::string err;
    Session s(e);
    init(s);
    const bool prepared_ok = render_request(e->chat(), e->tokenizer(), rq, &rendered, &err) &&
                             prepare_request(*e, s, rq, rendered, &prepared, &err);
    require(prepared_ok, how + ": " + err);
    const auto& p = prepared.gen;
    const std::vector<Place> places = {{&user, "[INST]a[IMG]b", "[/INST]"},
                                       {&wide, "[TOOL_RESULTS]W", "[/TOOL_RESULTS]"},
                                       {&tall, "[TOOL_RESULTS]T", "[/TOOL_RESULTS]"}};
    bool placed = p.media_spans.size() == places.size();
    std::vector<int32_t> row_tokens;
    std::vector<float> rows;
    for (size_t i = 0, done = 0; placed && i < places.size(); ++i) {
      const auto& span = p.media_spans[i];
      const vision::CachedVision& own = *places[i].image->rows;
      const size_t at = size_t(span.token_pos), end = at + own.tokens.size();
      placed = span.sha256 == places[i].image->image->sha256 && size_t(span.n_tokens) == own.tokens.size() &&
               done <= at && end <= p.prompt.size() &&
               std::equal(own.tokens.begin(), own.tokens.end(), p.prompt.begin() + at) &&
               e->tokenizer().decode({p.prompt.begin() + done, p.prompt.begin() + at}).ends_with(places[i].before) &&
               e->tokenizer().decode({p.prompt.begin() + end, p.prompt.end()}).starts_with(places[i].after);
      for (const int32_t offset : own.embed_offsets) row_tokens.push_back(span.token_pos + offset);
      rows.insert(rows.end(), own.embeds.begin(), own.embeds.end());
      done = end;
    }
    check(placed, how + ": each after its own message's text:\n" + e->tokenizer().decode(p.prompt));
    check(p.prompt_embed_rows == row_tokens && p.prompt_embeds == rows, how + ": each with its own rows");
    const int32_t img = e->model().vision()->placeholder_token();
    check(size_t(std::count(p.prompt.begin(), p.prompt.end(), img)) == row_tokens.size(),
          how + ": no [IMG] but the images'");
    if (swapped) check(p.prompt == in_order, how + ": the prompt of the calls' order");
    else in_order = p.prompt;
  }
}

// The image case, its prompt in one pass and in passes that part inside the image, plain and with the MTP.  The
// prompt's 44 rows hold the image at [28, 34): passes of 16 rows end one at 32, inside it, where the passes of no wider
// width do (plan::FreshPasses' split: at 32 rows, 27 and 17).
void test_vision(const std::vector<FileSet>& sets, const std::string& backend, bool fused) {
  for (const FileSet& set : sets) {
    const Json& c = set.golden->at("image");
    const auto prompt = ints(c.at("prompt")), want = ints(c.at("tokens")), without = ints(c.at("without"));
    const int at = c.at("at").get<int>(), end = at + int(c.at("image_tokens").size()), T = int(prompt.size());
    const auto cpu =
        backend == "cuda" && steps(set) ? load(set, options(set, "cpu_ref", true, Mode::kPlain)) : nullptr;
    const double near = 2 * typical_move(set);
    for (const int chunk : {64, 16}) {
      const std::string what = set.label() + " image, passes of " + std::to_string(chunk);
      std::vector<int32_t> sampled;  // plain decoding's
      for (const Mode mode : {Mode::kPlain, Mode::kMtp}) {
        const std::string how = what + (mode == Mode::kMtp ? ", the MTP" : "");
        EngineOptions o = options(set, backend, fused, mode);
        o.prefill_chunk = chunk;
        o.mmproj_file = set.mmproj;
        o.vision_quant = "exact";  // the file's weights, as the golden's tower has them
        o.chat_template = flyx::test::kMistralTemplate;
        auto e = load(set, o);
        GenerateRequest rq = image_request(set, e.get(), how);
        const Embeds given{rq.prompt_embed_rows, rq.prompt_embeds};
        std::vector<int> ends;  // the prompt's tokens done before its first pass and after each
        rq.on_prefill = [&](int done, int) {
          if (ends.empty() || ends.back() != done) ends.push_back(done);
        };
        Session s(e.get());
        init(s);
        const Out greedy = run(s, rq);
        const bool split = std::any_of(ends.begin(), ends.end(), [&](int i) { return at < i && i < end; });
        check(ends.back() == T && split == (chunk < T), how + ": the prompt parted inside the image where it should");
        check_greedy(cpu.get(), near, prompt, {}, greedy.tokens, want, how + ": greedy tokens", given);
        rq.on_prefill = nullptr;
        if (mode == Mode::kMtp && backend == "cpu_ref") {
          // From the very rows the copy decoded: the tower's differ from them by float32's rounding, which can step an
          // 8-bit input of the MXFP4 set and so a draft (a token's lead is MIN_MARGIN, a draft's may be anything).
          GenerateRequest golden = rq;
          golden.prompt_embeds.clear();
          for (const auto& row : c.at("embeds64").get<std::vector<std::vector<double>>>())
            for (const double x : row) golden.prompt_embeds.push_back(float(x));
          std::vector<flyx_round_result> trace;
          Session g(e.get());
          init(g);
          check(flyx::test::same_tokens(run(g, golden, &trace).tokens, want), how + ": the golden's rows, tokens");
          RoundTally t;
          compare_rounds(trace, c.at("engine").at(set.name).at("mtp_rounds"), true, std::numeric_limits<int>::max(),
                         &t);
          check(t.differs.empty() && t.rounds > 0, how + ": its rounds the engine copy's (" + t.differs + ")");
        }
        rq.sampling.temperature = 0.8f;
        rq.sampling.top_p = 0.95f;
        rq.sampling.seed = 11;
        Session other(e.get());
        init(other);
        const auto tokens = run(other, rq).tokens;
        if (mode == Mode::kPlain) sampled = tokens;
        else check(flyx::test::same_tokens(tokens, sampled), how + ": sampled, the tokens plain decoding's");
        // The same tokens with no image: the model's own rows of [IMG].
        check_greedy(cpu.get(), near, prompt, {}, fresh(e.get(), prompt, int(without.size())).tokens, without,
                     how + ": the prompt spelled without its image, greedy tokens");
        if (mode == Mode::kPlain) {
          image_spelled(set, e.get(), how);
          image_chat(set, e.get(), how);
        }
      }
    }
  }
}

// ---- refusals

void test_refusals(const FileSet& set, const std::string& backend, bool fused) {
  {  // binary16 K/V unless asked: scaled K/V kernels at head dim 256 take 8 query heads a K/V head at most
    EngineOptions o = options(set, backend, fused, Mode::kPlain);
    o.kv = FLYX_KV_DEFAULT;
    auto e = load(set, o);
    check(e->model().default_kv_format() == kv_storage::KvFormat::binary16 && e->options().kv == FLYX_KV_16,
          set.label() + ": binary16 K/V by default");
  }
  auto refused = [&](const EngineOptions& o, const std::string& reason, const std::string& what) {
    Engine e;
    std::string err;
    const bool loaded = e.load(set.model, o, &err);
    std::printf("%s: %s\n", what.c_str(), loaded ? "loaded" : err.c_str());
    check(!loaded && err.find(reason) != std::string::npos, what + ": refused, naming " + reason);
  };
  {  // a PEFT adapter (--lora): NemoChonk runs none
    const std::filesystem::path dir = std::filesystem::temp_directory_path() /
                                      ("flyx-nemochonk-lora-" + std::to_string(os::process_id()));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "adapter_config.json") << R"({"peft_type": "LORA", "r": 1, "lora_alpha": 1})";
    const std::string header =
        R"({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": {"dtype": "F32", "shape": [1, 256], )"
        R"("data_offsets": [0, 1024]}, "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": {"dtype": )"
        R"("F32", "shape": [256, 1], "data_offsets": [1024, 2048]}})";
    {
      std::ofstream f(dir / "adapter_model.safetensors", std::ios::binary);
      const uint64_t n = header.size();
      f.write(reinterpret_cast<const char*>(&n), 8);
      f.write(header.data(), std::streamsize(n));
      const std::vector<float> zeros(512, 0.f);
      f.write(reinterpret_cast<const char*>(zeros.data()), std::streamsize(zeros.size() * sizeof(float)));
    }
    EngineOptions o = options(set, backend, fused, Mode::kPlain);
    o.lora_file = dir.string();
    refused(o, "a LoRA adapter (--lora): nemochonk models run none", "--lora");
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
  }
  {
    EngineOptions o = options(set, backend, fused, Mode::kMtp);
    o.drafter = "dflash2";
    refused(o, "the model file has no DFlash2 drafter", "--drafter dflash2");
  }
}

void test_hybrid_options(const FileSet& s, bool fused) {
  if (s.flavour != "nano" || s.name == "BF16") return;
  EngineOptions o = options(s, "cuda", fused, Mode::kPlain);
  if (!o.backend_options.empty()) o.backend_options += ",";
  o.backend_options += "expert_path=hybrid";
  if (s.name == "F32") {
    Engine e;
    std::string err;
    const bool loaded = e.load(s.model, o, &err);
    check(!loaded && err.find("Use expert_path=mapped instead of expert_path=hybrid.") != std::string::npos,
          s.label() + ", expert_path=hybrid: refused, naming expert_path=mapped (" + err + ")");
  } else {
    check(load(s, o) != nullptr, s.label() + ", expert_path=hybrid: loads");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string backend = argc >= 3 ? argv[2] : "cpu_ref";
  const std::string variant = argc >= 4 ? argv[3] : "";
  if (argc < 2 || argc > (backend == "cpu_ref" ? 5 : 4) || (backend != "cpu_ref" && backend != "cuda") ||
      (backend == "cuda" && !variant.empty() && variant != "unfused" && variant != "offload")) {
    std::fprintf(stderr, "usage: nemochonk_e2e_test <nemochonk assets dir> "
                         "[cpu_ref [nano|flash [F32|BF16|MXFP4]] | cuda [unfused|offload]]\n");
    return 2;
  }
  const bool fused = variant != "unfused";
  try {
    std::vector<FileSet> sets = file_sets(argv[1], backend == "cpu_ref" ? variant : "");
    // Select the shared refusal cases before filtering so they still run once, on the first Nano set.
    const bool refusals = sets.front().flavour == "nano" && (argc < 5 || sets.front().name == argv[4]);
    if (argc == 5) {
      require(sets.size() == FLYX_TEST_NEMOCHONK_SETS, "register every NemoChonk file set with CTest");
      std::erase_if(sets, [&](const FileSet& set) { return set.name != argv[4]; });
      require(!sets.empty(), "no matching NemoChonk storage type");
    }
    if (variant == "offload") {
      std::map<std::string, int> pageable_cold;  // by storage type: see test_offload
      for (const FileSet& set : sets) {
        test_layer_major_mtp(set);
        test_offload(set, &pageable_cold[set.name]);
      }
      for (const auto& [name, layouts] : pageable_cold)
        check(layouts > 0, name + ": experts in pageable memory off the device in rounds (" + std::to_string(layouts) +
                               " layouts)");
      return flyx::test::finish("nemochonk");
    }
    for (const FileSet& set : sets) {
      test_logits(set, backend, fused);
      if (backend == "cuda") {
        test_hybrid_options(set, fused);
        test_passes(set, fused);
        test_alone(set, fused);
      }
      test_decode(set, backend, fused);
      test_state(set, backend, fused);
      if (backend == "cuda" && fused) test_fusion(set);
      if (backend == "cuda" && fused && set.flavour == "nano" && set.name == "MXFP4") test_prompt_mxfp8(set);
    }
    test_vision(sets, backend, fused);
    if (refusals) test_refusals(sets.front(), backend, fused);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return flyx::test::finish("nemochonk");
}
