// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The head of a wide round (the backend option wide=1: 17 to FLYX_MAX_WIDE_ROWS rows of one sequence, the anchor's
// and a lookup round's given drafts') scored for all of the round's rows at once (regions/layers.cpp head,
// flyx_bmodel::head_once_rows), on the CUDA backend linked into this program: the session's logits are read where
// they lie on the device.
//   - Every row's logits are, bit for bit, the row's in a round of its own (numerics.md: R): rounds of 17, 32, 33, 40,
//     48, 49 and 64 rows given plain decoding's own continuation, and a round of 48 rows with one draft wrong past its
//     first 16 rows, whose rows up to that draft's keep their bits.  A round of 16 rows is held to the same rounds of
//     one row first: a row's bits in a round of 1 to 16 rows are the ones a wide round's row is held to.
//   - The ABI's logits after such a round reads the round's first FLYX_MAX_ROWS rows, row 0 the anchor's.
//   - The round's tokens and its accepted count are plain decoding's.
// The heads: bf16 rows tied to the embedding (the tiny Qwen3.5) and of their own (the tiny Qwen3; the tiny Llama's
// NVFP4 copy, a stack of NVFP4 linears), and packed GGML blocks with inputs in 8 bits (a tiny Qwen3 of Q8_0 blocks).
// The same blocks with binary16 inputs (--activations exact) keep 16 rows at a time: their round kernel takes 16
// rows, and a prompt pass's, which takes more, adds a row's products in another order.  Their wide rounds give plain
// decoding's tokens.
//   wide_head_test <the tiny models' directory>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "backends/cuda/backend.h"
#include "core/exec/engine.h"
#include "tests/common/shared_rounds.h"

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

using namespace flyx;

namespace {

// A model file and how its engines open it; the head its rounds score, as the backend holds it (head_format), and
// whether that head scores a wide round's rows at once.
struct HeadCase {
  std::string what;
  std::string file;         // in the tiny models' directory
  std::string activations;  // EngineOptions::activations ("": as the file has it)
  std::string head;
  bool once = true;
};

// A wide engine's lookup round: its rows (the anchor's and its given drafts'), and the draft that is not plain
// decoding's token (-1: none), where the round is cut.
struct WideRound {
  int rows = 0;
  int wrong = -1;
};

// The engine of a model file on the CUDA backend linked into this program (the sessions' logits are read through that
// backend's own structures), its K/V binary16 on the device, every position read.  wide: wide rows and lookup rounds
// alone; else plain decoding, a round 16 rows at most.
std::unique_ptr<Engine> load(const std::string& dir, const HeadCase& c, bool wide) {
  EngineOptions opt;
  opt.backend = "cuda";
  opt.backend_options = wide ? "wide=1" : "wide=0";
  opt.activations = c.activations;
  opt.max_ctx = 256;
  opt.prefill_chunk = 16;
  opt.kv = FLYX_KV_16;
  opt.kv_ram = 0;
  opt.kv_method = "exact";
  opt.speculative = wide;
  opt.drafter = "none";
  opt.lookup = wide;
  opt.width = wide ? FLYX_MAX_ROWS - 1 : 0;
  auto e = std::make_unique<Engine>();
  std::string err;
  if (!e->load(dir + "/" + c.file, opt, &err)) throw std::runtime_error(c.what + ": load: " + err);
  if (e->api() != flyx_backend_get_api())
    throw std::runtime_error(c.what + ": the engine took another CUDA backend than the one linked into this test");
  return e;
}

// How the backend holds the weights of the head a plan's round scores (head_gemm's order): packed GGML blocks by
// their inputs, the file's NVFP4 planes, or bf16 rows.
std::string head_format(const flyx_plan* p) {
  for (const cuda::Block* b : p->block) {
    const auto* h = b ? std::get_if<cuda::HeadBlock>(b) : nullptr;
    if (!h) continue;
    if (h->wb.data) return h->wb.q8 ? "packed blocks, 8-bit inputs" : "packed blocks, binary16 inputs";
    return h->wn.q ? "NVFP4 planes" : "bf16 rows";
  }
  return "no head";
}

// The plans of an engine's lookup rounds by their rows: the engine's own (core/plan/plans.h: 16, 32, 48 and 64 rows
// on wide rows) and, lowered here, chains of given drafts of the other row counts asked for, which no engine lowers.
// Those are freed with this: the sessions that ran them go first.
class ChainPlans {
 public:
  ChainPlans(Engine* e, const std::vector<WideRound>& rounds) {
    const auto* api = e->api();
    const auto& widths = e->lookup_widths();
    for (const WideRound& rd : rounds) {
      const int drafts = rd.rows - 1;
      if (of(rd.rows)) continue;
      if (const auto it = std::find(widths.begin(), widths.end(), drafts); it != widths.end()) {
        plans_.emplace_back(rd.rows, e->lookup_plan(size_t(it - widths.begin())));
        continue;
      }
      const std::vector<flyx_node> nodes = e->model().round_program(drafts, -1, /*given=*/true);
      const flyx_program program{FLYX_PHASE_ROUND, drafts, rd.rows, int32_t(nodes.size()), nodes.data()};
      flyx_plan* p = nullptr;
      if (api->lower(e->bmodel(), &program, &p) != 0 || !p)
        throw std::runtime_error("a lookup round of " + std::to_string(rd.rows) + " rows: " + api->last_error());
      own_.emplace_back(p, api->plan_free);
      plans_.emplace_back(rd.rows, p);
    }
  }
  // The plan of a round of `rows` rows (null: none).
  flyx_plan* of(int rows) const {
    for (const auto& [n, p] : plans_)
      if (n == rows) return p;
    return nullptr;
  }

 private:
  std::vector<std::pair<int, flyx_plan*>> plans_;
  std::vector<std::unique_ptr<flyx_plan, decltype(flyx_backend_api::plan_free)>> own_;
};

// Plain decoding of a prompt: the token its end chooses, then a round of one row after the other, each one's token
// and its row of the head's logits (the ABI's logits, row 0).
struct Alone {
  std::vector<int32_t> tokens;  // [0]: the prompt's; [1 + i]: round i's
  std::vector<float> logits;    // round i's row at i * vocab
};

Alone plain_decoding(Engine* e, const std::vector<int32_t>& prompt, int rounds, const std::string& what) {
  const auto* api = e->api();
  const flyx_gen_params g = greedy_params();
  const size_t V = size_t(e->model().desc().vocab);
  Alone alone;
  alone.logits.resize(size_t(rounds) * V);
  int position = 0;
  int32_t first = 0;
  auto s = prompted_session(e, prompt, g, what, &position, &first);
  alone.tokens.push_back(first);
  for (int i = 0; i < rounds; ++i) {
    flyx_round_result r{};
    const DecodeHome home(e, *s, what);
    if (api->launch(round_plan_of(*e, 0), s->seq(), &g) != 0 || api->read(s->seq(), &r) != 0 || r.n_tokens != 1 ||
        api->logits(s->seq(), 0, alone.logits.data() + size_t(i) * V) != 0)
      throw std::runtime_error(what + ": a round of one row: " + api->last_error());
    alone.tokens.push_back(r.tokens[0]);
  }
  return alone;
}

// The rows of `got` (vocab floats each) that are, bit for bit, plain decoding's rounds' from its first on.
int same_rows(const std::vector<float>& got, const Alone& alone, size_t V) {
  int same = 0;
  for (size_t r = 0; r * V < got.size(); ++r)
    same += std::memcmp(got.data() + r * V, alone.logits.data() + r * V, V * sizeof(float)) == 0;
  return same;
}

// A lookup round of rd.rows rows on a session of `wide` at the end of the prompt, given plain decoding's own
// continuation (but for the draft rd.wrong): its tokens and accepted count plain decoding's, and, where the head
// scores the round's rows at once (c.once; a round of 16 rows or fewer always), each row whose inputs are plain
// decoding's the logits of that row's round alone, as the ABI reads the first FLYX_MAX_ROWS of them and as the
// session's logits hold every one of them on the device.
void lookup_round(Engine* wide, flyx_plan* plan, const WideRound& rd, const HeadCase& c,
                  const std::vector<int32_t>& prompt, const Alone& alone) {
  const auto* api = wide->api();
  const flyx_gen_params g = greedy_params();
  const size_t V = size_t(wide->model().desc().vocab);
  const std::string what = c.what + ": a round of " + std::to_string(rd.rows) + " rows" +
                           (rd.wrong < 0 ? "" : ", draft " + std::to_string(rd.wrong) + " wrong");
  int position = 0;
  int32_t first = 0;
  auto s = prompted_session(wide, prompt, g, what, &position, &first);
  std::vector<int32_t> drafts(alone.tokens.begin() + 1, alone.tokens.begin() + rd.rows);
  if (rd.wrong >= 0) drafts[size_t(rd.wrong)] = drafts[size_t(rd.wrong)] == 1 ? 2 : 1;
  flyx_gen_params given = g;
  given.drafts = drafts.data();
  given.n_drafts = rd.rows - 1;
  given.drafts_at = position + 1;
  flyx_round_result r{};
  {
    const DecodeHome home(wide, *s, what);
    if (api->launch(plan, s->seq(), &given) != 0 || api->read(s->seq(), &r) != 0)
      throw std::runtime_error(what + ": " + api->last_error());
  }
  // The drafts before the wrong one are accepted; the row after them chooses plain decoding's token in its place.
  const int accepted = rd.wrong < 0 ? rd.rows - 1 : rd.wrong;
  check(first == alone.tokens[0] && r.n_accepted == accepted && r.n_tokens == accepted + 1 &&
            std::equal(r.tokens, r.tokens + r.n_tokens, alone.tokens.begin() + 1),
        what + ": plain decoding's tokens, " + std::to_string(accepted) + " drafts accepted (" +
            std::to_string(r.n_accepted) + " accepted, " + std::to_string(r.n_tokens) + " tokens)");
  if (rd.rows > FLYX_MAX_ROWS && !c.once) return;  // (16 rows at a time: the session's logits hold a round's 16)

  const int valid = accepted + 1;  // the rows whose inputs are plain decoding's
  const int abi_rows = std::min(valid, FLYX_MAX_ROWS);
  std::vector<float> read(size_t(abi_rows) * V);
  for (int row = 0; row < abi_rows; ++row)
    if (api->logits(s->seq(), row, read.data() + size_t(row) * V) != 0)
      throw std::runtime_error(what + ": logits: " + api->last_error());
  const int abi_same = same_rows(read, alone, V);
  check(abi_same == abi_rows, what + ": the ABI's logits read the round's first rows, row 0 the anchor's, each the "
                                  "bits of its round alone (" + std::to_string(abi_same) + " of " +
                                  std::to_string(abi_rows) + ")");

  const flyx_seq* q = s->seq();
  const bool held = q->m->head_once_rows >= rd.rows;
  check(held, what + ": the session's logits hold every row of the round (the head scores " +
                  std::to_string(q->m->head_once_rows) + " rows at once)");
  if (!held) return;
  std::vector<float> rows(size_t(valid) * V);
  CK(cudaStreamSynchronize(q->st));
  CK(cudaMemcpy(rows.data(), q->logits, rows.size() * sizeof(float), cudaMemcpyDeviceToHost));
  const int same = same_rows(rows, alone, V);
  check(same == valid, what + ": every row's logits on the device are the bits of its round alone (" +
                           std::to_string(same) + " of " + std::to_string(valid) + ")");
}

void head_rows(const std::string& dir, const HeadCase& c) {
  // A round of 16 rows, the rows a wide round's are held to; each count of 16-row tiles a wide round has (two, three
  // and four), whole and with a last tile of one row; 40 rows; and a round cut past its first 16 rows.
  const std::vector<WideRound> rounds = {{FLYX_MAX_ROWS}, {17}, {32}, {33}, {40}, {48}, {49},
                                         {FLYX_MAX_WIDE_ROWS}, {48, 29}};
  const std::vector<int32_t> prompt = seeded_prompt(12, 5, 7);
  auto plain = load(dir, c, false), wide = load(dir, c, true);
  const Alone alone = plain_decoding(plain.get(), prompt, FLYX_MAX_WIDE_ROWS, c.what);
  const ChainPlans plans(wide.get(), rounds);
  const flyx_bmodel* m = wide->bmodel();
  const std::string head = head_format(plans.of(FLYX_MAX_WIDE_ROWS));
  check(head == c.head, c.what + ": the head's weights are " + c.head + " (" + head + ")");
  check(m->wide_rows == FLYX_MAX_WIDE_ROWS && m->head_once_rows == (c.once ? FLYX_MAX_WIDE_ROWS : FLYX_MAX_ROWS),
        c.what + (c.once ? ": the head scores a wide round's rows at once ("
                         : ": the head scores a wide round's rows 16 at a time (") +
            std::to_string(m->head_once_rows) + " of the " + std::to_string(m->wide_rows) + " rows a round has at "
            "most)");
  for (const WideRound& rd : rounds) lookup_round(wide.get(), plans.of(rd.rows), rd, c, prompt, alone);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: wide_head_test <the tiny models' directory>\n");
    return 2;
  }
  flyx::test::print_passes = true;
  register_builtin_backend("cuda", flyx_backend_get_api);
  const std::string dir = argv[1];
  const HeadCase cases[] = {
      {"a bf16 head tied to the embedding (the tiny Qwen3.5)", "tiny.flyx", "", "bf16 rows"},
      {"a bf16 head (the tiny Qwen3)", "tiny_qwen3.flyx", "", "bf16 rows"},
      {"a bf16 head on a stack of NVFP4 linears (the tiny Llama's NVFP4 copy)", "tiny_llama_nvfp4.flyx", "",
       "bf16 rows"},
      {"a packed head, 8-bit inputs (the tiny Qwen3 of Q8_0 blocks)", "quant_Q8_0.gguf", "",
       "packed blocks, 8-bit inputs"},
      {"a packed head, binary16 inputs (the tiny Qwen3 of Q8_0 blocks, --activations exact)", "quant_Q8_0.gguf",
       "exact", "packed blocks, binary16 inputs", false},
  };
  for (const HeadCase& c : cases) {
    try {
      head_rows(dir, c);
    } catch (const std::exception& ex) {
      check(false, c.what + ": " + ex.what());
    }
  }
  return flyx::test::finish("wide_head_test");
}
