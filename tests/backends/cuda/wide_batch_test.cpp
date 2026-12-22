// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rounds of several sequences of more than FLYX_MAX_ROWS rows in all (flyx_backend_api::launch_batch on a model with
// wide rows, the backend option wide=1: up to FLYX_MAX_WIDE_ROWS rows, each sequence's own round FLYX_MAX_ROWS at
// most), on the CUDA backend linked into this program: the model's own count of the rounds whose rows it ran together
// is read from its structures (BatchRounds).
//   - Every sequence gets, round after round, what its twin gets, which runs the same rounds alone: its ring entry
//     (tokens, drafts, accepted count, position, stop), every row of the head's logits of a round without a drafter,
//     bit for bit (numerics.md: R), and at the end the bytes of its checkpoint.  All it says is plain decoding's by
//     its request, the request's limit left out (a round of several rows may end past the limit, where plain decoding
//     under it has stopped), and once stopped it gets no token in the rounds after.
//   - The model's count says each batch's rows ran together, and of a batch launched twelve times that rounds came
//     from its graph (BatchRounds::kGraphWarmHits; every model here has a graph that takes its batches).
//   - Every model without a drafter: lookup rounds of 7 and 3 beside two plain ones (14 rows, as on any model); of
//     15, 7, 7 and 3 beside a plain one (37 rows), every fourth round each sequence's own launch between the rounds
//     with the others; four of 15 (64 rows, the most).  Their requests are greedy, sample by a seed, carry a presence
//     penalty, stop at a limit part way (and stay in the rounds after that), and choose each round's first token
//     under a mask.
//   - Every model with a drafter (its narrowest chain is one draft or three): that chain and its widest of 7 drafts
//     at most beside a lookup round of 3 and a plain one (15 rows or 17); those chains, some drafting by an oracle
//     (drafts accepted), beside lookup rounds of 15 and 7 and a plain one (43 rows or 45), every fourth round each
//     sequence's own; sixteen sequences that all draft their narrowest chain (32 rows or 64); and five sequences'
//     rounds launched again while the rounds before are unread, two a sequence in flight (27 rows or 29,
//     rounds_in_flight).
//   - The tiny Qwen3, the tiny Qwen3.5's NVFP4 copy and the tiny Gemma 4's NVFP4 copy besides (WideCase::every):
//     sixteen sequences, three of them lookup rounds of 15 (61 rows).  Two sequences whose own rounds are 32 rows run
//     one after the other, each what it is alone, its tokens plain decoding's.  A batch of more rows than any round
//     holds (80), or of more sequences than a round's tables (17), is refused before any sequence's round went out:
//     nothing is pending, and the rounds launched one by one after it are the twins'.
// The models: bf16 linears (the tiny Qwen3), NVFP4 linears (the tiny Llama's NVFP4 copy), packed GGML blocks with
// inputs in 8 bits (a tiny Qwen3 of Q8_0 blocks; with the MLP's gate|up and down as one exact SwiGLU the tiny Qwen3 of
// Q4_K blocks, and the Q8_0 one under moe_situ=exact), a gated delta net beside attention (the tiny Qwen3.5, its NVFP4
// copy and the one of 128-wide heads), experts beside attention (the tiny gpt-oss at gpt-oss's head dimension), Gemma
// 4 (the tiny Gemma 4 E, the tiny Gemma 4's NVFP4 copy, whose MLPs' down projections read a K that is no multiple of
// 64, and the tiny Gemma 4 MoE), Mamba-2 mixers and gateless experts beside attention without a rotary (the tiny
// Nemotron-H, its mixers' and experts' matrices Q5_0 blocks, and its NVFP4 copy, whose experts' rows take a round's
// kernels however many the round holds), drafters drafting (the tiny Qwen3.5's MTP layer and its DFlash2 drafter,
// EAGLE-4 beside bf16 linears and beside NVFP4 ones, DSpine, DFlash, a DFlash2 drafter of blocks of 8 whose chains
// are drafted in groups, Gemma 4's assistant on the tiny Gemma 4 E and on the NVFP4 copy), and adapters beside the
// linears (a PEFT adapter on the tiny Qwen3.5's attention, MLP and gated delta nets; the tiny Llama's NVFP4 copy with
// the file's own).  A head of packed blocks with binary16 inputs scores 16 rows at a time (wide_head_test.cpp): its
// model's rounds of several sequences hold FLYX_MAX_ROWS rows in all, and a batch of more runs one sequence after the
// other, each what it is alone.  So do an NVFP4 model's without the wide option, whether or not its sequences' own
// rounds are wide (default_rounds, the tiny Qwen3.5's NVFP4 copy).  Each model's backend says those rows
// (flyx_backend_api::batch_rows), and its engine plans by them.
//   wide_batch_test <the tiny models' directory>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/backend.h"
#include "core/exec/engine.h"
#include "tests/backends/cuda/batch_rounds.h"
#include "tests/common/shared_rounds.h"

using namespace flyx;

namespace {

// A model file as its engines open it (ModelCase; model_rounds opens it with wide rows), and the rows its rounds of
// several sequences hold in all.
struct WideCase : ModelCase {
  int batch_rows = FLYX_MAX_WIDE_ROWS;
  // The batches of sixteen sequences, of sequences whose own rounds are wide, and the refused ones too (model_rounds).
  bool every = false;
};

// A model's rounds of several sequences under the backend option wide=1: of 16 rows and fewer, and of more; where the
// case says so (WideCase::every) the batches of sixteen sequences, of sequences whose own rounds are wide, and the
// refused ones too.
void model_rounds(const std::string& dir, const WideCase& c) {
  auto e = load(dir, c, "wide=1");
  const flyx_bmodel* m = e->bmodel();
  const bool wide = c.batch_rows > FLYX_MAX_ROWS;
  check(m->wide_rows == FLYX_MAX_WIDE_ROWS && m->head_once_rows == c.batch_rows,
        c.what + ": a sequence's round holds " + std::to_string(m->wide_rows) + " rows, and its head scores " +
            std::to_string(m->head_once_rows) + " at once");
  const int says = e->api()->batch_rows(e->bmodel());
  check(says == c.batch_rows && e->batch_rows() == c.batch_rows,
        c.what + ": the backend says its rounds of several sequences hold " + std::to_string(says) +
            " rows in all, and the engine plans them of " + std::to_string(e->batch_rows()));
  const std::vector<int32_t> p1 = seeded_prompt(20, 10, 7), p2 = seeded_prompt(16, 30, 11),
                             p3 = seeded_prompt(9, 50, 13), p4 = seeded_prompt(14, 70, 17),
                             p5 = seeded_prompt(18, 90, 19), p6 = seeded_prompt(12, 40, 23);
  const flyx_gen_params greedy = greedy_params(), seeded = seeded_params(7), sampled = sampled_params();
  flyx_gen_params limited = greedy, pressed = greedy;
  limited.limit = int(p3.size()) + 6;  // its prompt's tokens and 6 more
  pressed.presence_penalty = 1.5f;
  const Rounds wide_rounds{12, 0, wide}, mixed_rounds{15, 4, wide};
  if (c.drafter == "none") {
    batch_rounds(e.get(),
                 {{p1, 7, true, greedy},
                  {p2, 3, true, pressed, true},
                  {p3, 0, false, limited},
                  {p4, 0, false, sampled}},
                 Rounds{}, c.what + ": lookup rounds of 7 and 3 beside plain ones (14 rows)");
    batch_rounds(e.get(),
                 {{p1, 15, true, greedy},
                  {p2, 7, true, seeded},
                  {p3, 7, true, limited},
                  {p4, 3, true, pressed, true},
                  {p5, 0, false, sampled}},
                 mixed_rounds, c.what + ": lookup rounds of 15, 7, 7 and 3 beside a plain one (37 rows)");
    batch_rounds(e.get(),
                 {{p1, 15, true, greedy}, {p2, 15, true, seeded}, {p3, 15, true, sampled}, {p4, 15, true, greedy}},
                 wide_rounds, c.what + ": four lookup rounds of 15 (64 rows)");
  } else {
    // The drafter's narrowest chain and its widest of 7 drafts at most.
    int lo = 0, hi = 0;
    for (const int w : e->widths()) {
      if (w <= 0 || w > 7) continue;
      lo = lo == 0 ? w : std::min(lo, w);
      hi = std::max(hi, w);
    }
    if (hi == 0) throw std::runtime_error(c.what + ": no round of the drafter's drafts");
    const std::string a = std::to_string(lo), b = std::to_string(hi);
    batch_rounds(e.get(),
                 {{p1, lo, false, greedy}, {p2, hi, false, seeded}, {p3, 3, true, greedy}, {p4, 0, false, greedy}},
                 Rounds{}, c.what + ": the drafter's rounds of " + a + " and " + b + ", a lookup round of 3 and a "
                               "plain one (" + std::to_string(lo + hi + 7) + " rows)");
    batch_rounds(e.get(),
                 {{p1, hi, false, greedy, false, true},
                  {p2, lo, false, sampled},
                  {p3, hi, false, limited, false, true},
                  {p4, 15, true, greedy},
                  {p5, 7, true, seeded},
                  {p6, 0, false, pressed, true}},
                 mixed_rounds, c.what + ": the drafter's rounds of " + b + ", " + a + " and " + b + ", lookup rounds "
                                   "of 15 and 7 and a plain one (" + std::to_string(2 * hi + lo + 28) + " rows)");
    // As many sequences as a round's tables hold, and the model's rows of the narrowest chain, every one of them
    // drafting: the MTP layer's steps for all of them together, a DFlash2 block's chains in their groups (run_batch).
    const int most = std::min(FLYX_MAX_ROWS, c.batch_rows / (lo + 1));
    std::vector<Member> drafting;
    for (int i = 0; i < most; ++i)
      drafting.push_back({seeded_prompt(5 + i, 10 + 6 * i, 3 + 2 * i), lo, false, i % 5 == 4 ? seeded : greedy, false,
                          i % 3 == 0});
    batch_rounds(e.get(), drafting, Rounds{},
                 c.what + ": " + std::to_string(most) + " sequences, each the drafter's round of " + a + " (" +
                     std::to_string(most * (lo + 1)) + " rows)");
    // A batch launched again while its sequences' rounds before are unread, as a scheduler keeps two rounds of a
    // session in flight: each sequence its twin's entries and state (rounds_in_flight), the model's count as above.
    const std::vector<RoundMember> flight = {{p1, round_plan_of(*e, hi), 0, greedy},
                                             {p2, round_plan_of(*e, lo), 0, seeded},
                                             {p3, round_plan_of(*e, hi), 0, sampled},
                                             {p4, round_plan_of(*e, 0), 0, greedy},
                                             {p5, round_plan_of(*e, hi), 0, greedy}};
    const int flight_rows = 3 * hi + lo + 5;
    const std::string flying = c.what + ": the drafter's rounds of " + b + ", " + a + ", " + b + " and " + b +
                               " and a plain one (" + std::to_string(flight_rows) +
                               " rows), two rounds of every sequence in flight";
    const Shared before = shared_of(e.get());
    const int launched = rounds_in_flight(e.get(), flight, flight.size(), 2, flying, 6);
    counted(before, shared_of(e.get()), launched, flight_rows, wide, flying);
  }
  if (!c.every) return;
  // Sixteen sequences, the most a round's tables hold: three lookup rounds of 15 and thirteen plain ones.
  std::vector<Member> sixteen, eighty, seventeen;
  for (int i = 0; i < FLYX_MAX_ROWS; ++i) {
    const bool looks_up = i < 3;
    sixteen.push_back({seeded_prompt(5 + i, 10 + 6 * i, 3 + 2 * i), looks_up ? 15 : 0, looks_up,
                       i % 5 == 4 ? seeded : greedy});
  }
  batch_rounds(e.get(), sixteen, wide_rounds,
               c.what + ": sixteen sequences, three of them lookup rounds of 15 (61 rows)");
  // A sequence's own round of more than FLYX_MAX_ROWS rows shares none (plans_share): a sequence's choice, its
  // accept and its own state's kernels take a round's rows, not a wide round's.
  batch_rounds(e.get(), {{p1, 31, true, greedy}, {p2, 31, true, seeded}}, Rounds{4, 0, false},
               c.what + ": two lookup rounds of 31 (64 rows, 32 a sequence), one after the other");
  for (int i = 0; i < 5; ++i) eighty.push_back({seeded_prompt(8 + 3 * i, 15 + 11 * i, 7 + 2 * i), 15, true, greedy});
  for (int i = 0; i <= FLYX_MAX_ROWS; ++i) seventeen.push_back({seeded_prompt(5 + i, 10 + 6 * i, 3 + 2 * i)});
  batch_rounds(e.get(), eighty, Rounds{3, 0, false, "FLYX_MAX_WIDE_ROWS rows"},
               c.what + ": five lookup rounds of 15 (80 rows)");
  batch_rounds(e.get(), seventeen, Rounds{3, 0, false, "FLYX_MAX_ROWS sequences"},
               c.what + ": seventeen plain sequences");
}

// The backend's own choice of wide rows (no wide option), on an NVFP4 model: its sequences' own rounds are wide where
// the device has the room for them (settle_rows), and its rounds of several sequences hold FLYX_MAX_ROWS rows in all
// either way (batch_row_limit).  A batch of fewer rows runs them together; a batch of more runs one sequence after
// the other, each what it is alone.
void default_rounds(const std::string& dir) {
  const WideCase c{{.what = "the backend's own choice of wide rows (the tiny Qwen3.5's NVFP4 copy, no wide option)",
                    .file = "tiny_nvfp4.flyx"},
                   FLYX_MAX_ROWS};
  auto e = load(dir, c);
  const int says = e->api()->batch_rows(e->bmodel());
  check(says == c.batch_rows && e->batch_rows() == c.batch_rows,
        c.what + ": the backend says its rounds of several sequences hold " + std::to_string(says) +
            " rows in all, and the engine plans them of " + std::to_string(e->batch_rows()) +
            " (a sequence's own round holds " + std::to_string(e->bmodel()->wide_rows) + " rows)");
  const std::vector<int32_t> p1 = seeded_prompt(20, 10, 7), p2 = seeded_prompt(16, 30, 11),
                             p3 = seeded_prompt(9, 50, 13);
  const flyx_gen_params greedy = greedy_params(), seeded = seeded_params(7);
  batch_rounds(e.get(), {{p1, 7, true, greedy}, {p2, 3, true, seeded}, {p3, 0, false, greedy}}, Rounds{},
               c.what + ": lookup rounds of 7 and 3 beside a plain one (13 rows)");
  batch_rounds(e.get(), {{p1, 15, true, greedy}, {p2, 7, true, seeded}, {p3, 0, false, greedy}}, Rounds{4, 0, false},
               c.what + ": lookup rounds of 15 and 7 beside a plain one (25 rows), one after the other");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: wide_batch_test <the tiny models' directory>\n");
    return 2;
  }
  flyx::test::print_passes = true;
  register_builtin_backend("cuda", flyx_backend_get_api);
  const std::string dir = argv[1];
  const WideCase cases[] = {
      {{.what = "bf16 linears (the tiny Qwen3)", .file = "tiny_qwen3.flyx"}, FLYX_MAX_WIDE_ROWS, true},
      {{.what = "NVFP4 linears (the tiny Llama's NVFP4 copy)", .file = "tiny_llama_nvfp4.flyx"}},
      {{.what = "packed blocks, 8-bit inputs (the tiny Qwen3 of Q8_0 blocks)", .file = "quant_Q8_0.gguf"}},
      // (the MLP's gate|up and down as one exact SwiGLU on 8-bit inputs: the default of Q4_K blocks, an option of Q8_0)
      {{.what = "packed blocks, 8-bit inputs, the exact SwiGLU (the tiny Qwen3 of Q4_K blocks)",
        .file = "quant_Q4_K.gguf"}},
      {{.what = "packed blocks, 8-bit inputs, the exact SwiGLU (the tiny Qwen3 of Q8_0 blocks, moe_situ=exact)",
        .file = "quant_Q8_0.gguf",
        .options = "moe_situ=exact"}},
      {{.what = "a gated delta net beside attention (the tiny Qwen3.5)", .file = "tiny.flyx"}},
      {{.what = "a gated delta net of NVFP4 linears (the tiny Qwen3.5's NVFP4 copy)", .file = "tiny_nvfp4.flyx"},
       FLYX_MAX_WIDE_ROWS, true},
      {{.what = "a gated delta net of 128-wide heads", .file = "tiny_gdn128.flyx"}},
      {{.what = "experts beside attention (the tiny gpt-oss at gpt-oss's head dimension)",
        .file = "tiny_gpt_oss_hd64.gguf"}},
      {{.what = "the MTP layer drafting (the tiny Qwen3.5)", .file = "tiny.flyx", .drafter = "mtp"}},
      {{.what = "the DFlash2 drafter drafting (the tiny Qwen3.5)", .file = "tiny.flyx", .drafter = "dflash2"}},
      {{.what = "an EAGLE-4 drafter", .file = "tiny_eagle4.flyx", .drafter = "eagle4"}},
      {{.what = "an EAGLE-4 drafter beside NVFP4 linears", .file = "tiny_eagle4_nvfp4.flyx", .drafter = "eagle4"}},
      {{.what = "a DSpine drafter", .file = "tiny_dspine.flyx", .drafter = "dspine"}},
      {{.what = "a DFlash drafter", .file = "tiny_dflash.flyx", .drafter = "dflash"}},
      {{.what = "a DFlash2 drafter of blocks of 8, its chains drafted in groups",
        .file = "tiny_block8.flyx",
        .drafter = "dflash2"}},
      {{.what = "a PEFT adapter on attention, MLP and gated delta net linears (the tiny Qwen3.5)",
        .file = "tiny.flyx",
        .lora = "peft_qwen35"}},
      {{.what = "NVFP4 linears with the file's own adapters (the tiny Llama's NVFP4 copy)",
        .file = "tiny_llama_nvfp4_lora.flyx"}},
      // Gemma 4 (tests/e2e/gguf_test.cpp loads the files so): sliding and global layers, the head's logits capped.
      {{.what = "Gemma 4's E2B and E4B layers, an input of its own for every layer (the tiny Gemma 4 E)",
        .file = "tiny_gemma4_e.gguf"}},
      {{.what = "Gemma 4's assistant drafting, its head clustered (the tiny Gemma 4 E)",
        .file = "tiny_gemma4_e.gguf",
        .drafter = "mtp",
        .drafter_file = "tiny_gemma4_e_assistant"}},
      // (its MLPs' down projections read 96 inputs: NVFP4 rows whose K is no multiple of 64, gemm_fp4_rows)
      {{.what = "Gemma 4 with NVFP4 MLPs (the tiny Gemma 4's NVFP4 copy)",
        .file = "tiny_gemma4_nvfp4.flyx",
        .activations = "exact"},
       FLYX_MAX_WIDE_ROWS, true},
      {{.what = "Gemma 4's assistant drafting (the tiny Gemma 4's NVFP4 copy)",
        .file = "tiny_gemma4_nvfp4.flyx",
        .drafter = "mtp",
        .drafter_file = "tiny_gemma4_assistant",
        .activations = "exact"}},
      {{.what = "Gemma 4 with experts beside every MLP (the tiny Gemma 4 MoE)", .file = "tiny_gemma4_moe.gguf"}},
      // Nemotron-H (tests/e2e/gguf_test.cpp loads the file so): its mixers' and experts' matrices Q5_0 blocks.
      {{.what = "Mamba-2 mixers and gateless experts beside attention without a rotary (the tiny Nemotron-H)",
        .file = "tiny_nemotron_h.gguf"}},
      // (its mixers' and experts' matrices NVFP4: the experts' FP4 inputs are a prompt pass's of more than 16 rows, a
      // round's rows keep the rounds' inputs however many it holds, moe_nvfp4_rounds_kind)
      {{.what = "Mamba-2 mixers and gateless experts of NVFP4 matrices (the tiny Nemotron-H's NVFP4 copy)",
        .file = "tiny_nemotron_h_nvfp4.gguf"}},
      {{.what = "a packed head, binary16 inputs (the tiny Qwen3 of Q8_0 blocks, --activations exact)",
        .file = "quant_Q8_0.gguf",
        .activations = "exact"},
       FLYX_MAX_ROWS},
  };
  for (const WideCase& c : cases) {
    try {
      model_rounds(dir, c);
    } catch (const std::exception& ex) {
      check(false, c.what + ": " + ex.what());
    }
  }
  try {
    default_rounds(dir);
  } catch (const std::exception& ex) {
    check(false, std::string("the backend's own choice of wide rows: ") + ex.what());
  }
  return flyx::test::finish("wide_batch_test");
}
