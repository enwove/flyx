// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// prefill_chunk_for (core/exec/engine.h): the rows of a prefill pass of an automatic size, by the device memory the
// weights leave and the model's sparse MoE blocks.  4096 from 16 GB, 2048 from 8 GB, else 1024; a model with an MoE
// block whose experts (gate|up, or gate apart, and down) are MXFP4 8192 from 48 GB, and where they get fewer than 256
// rows of a 4096-row pass on average (4096 top_k / n_experts: gpt-oss-120b's 128 experts, 4 a token, 128 rows) from 24
// GB, on a Hopper GPU (sm_90) from 16 GB.  Experts in other formats (Qwen3.8-Flash-Next's GGML experts, 512, 10 a
// token: 80 rows; Inkling-2-Mini's; Qwen3.8-Flash-Coder's Q8_0), one MXFP4 weight of two, dense models and blocks of
// other kinds whatever their fields read as an MoE block's keep the memory's rule; MXFP4 experts at 256 rows (128
// experts, 8 a token; 160, 10 a token) or more (gpt-oss-20b's 32, 4 a token) take 8192 from 48 GB alone; one MoE block
// of MXFP4 experts among others is enough, and one starved one among others.  mxfp4_experts (the models the load's
// prefill warm-up runs for) on the same descriptions.  Descriptions of blocks and weights alone (no model file, no
// backend).
#include <cstdint>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "tests/common/check.h"

using flyx::test::check;

namespace {

// The weights' formats: index 0 MXFP4, 1 Q3_K, 2 Q8_0 (only their dtypes are read).
flyx_tensor_view views[3] = {};
flyx_weight weights[3] = {};

enum : int32_t { kMxfp4 = 0, kQ3K = 1, kQ8 = 2 };

flyx_block block(int kind) {
  flyx_block b{};
  b.kind = kind;
  return b;
}

// An MoE block of experts stored as experts (gate|up and down), or as gate_up and down apart from each other.
flyx_block moe(int n_experts, int top_k, int32_t experts = kMxfp4, int32_t down = -2) {
  flyx_block b = block(FLYX_BLOCK_MOE);
  b.moe.n_experts = n_experts;
  b.moe.top_k = top_k;
  b.moe.gate_up = experts;
  b.moe.down = down == -2 ? experts : down;
  return b;
}

// gate and up apart (gate_up -1), each of format w, down of format w.
flyx_block moe_apart(int n_experts, int top_k, int32_t w) {
  flyx_block b = moe(n_experts, top_k, -1, w);
  b.moe.gate = b.moe.up = w;
  return b;
}

// A block of another kind whose bytes read as a starved MXFP4 MoE block's (the fields of the union in place).
flyx_block like_moe(int kind) {
  flyx_block b = moe(128, 4);
  b.kind = kind;
  return b;
}

// A model of these MoE blocks between an embedding and a head, each after an attention block.
std::vector<flyx_block> model_of(const std::vector<flyx_block>& moes) {
  std::vector<flyx_block> blocks = {block(FLYX_BLOCK_EMBED)};
  for (const flyx_block& m : moes) {
    blocks.push_back(block(FLYX_BLOCK_ATTN));
    blocks.push_back(m);
  }
  blocks.push_back(block(FLYX_BLOCK_HEAD));
  return blocks;
}

flyx_model_desc desc_of(const std::vector<flyx_block>& blocks) {
  flyx_model_desc d{};
  d.n_blocks = int(blocks.size());
  d.blocks = blocks.empty() ? nullptr : blocks.data();
  d.n_weights = 3;
  d.weights = weights;
  return d;
}

int rows(double free_gb, const std::vector<flyx_block>& blocks, int sm_major = 12) {
  return flyx::prefill_chunk_for(uint64_t(free_gb * 1e9), desc_of(blocks), sm_major);
}

}  // namespace

int main() {
  views[kMxfp4].dtype = FLYX_DT_GGML_MXFP4;
  views[kQ3K].dtype = FLYX_DT_GGML_Q3_K;
  views[kQ8].dtype = FLYX_DT_GGML_Q8_0;
  for (int i = 0; i < 3; ++i) weights[i].t = &views[i];
  const std::vector<flyx_block> dense = {block(FLYX_BLOCK_EMBED), block(FLYX_BLOCK_ATTN), block(FLYX_BLOCK_MLP),
                                         block(FLYX_BLOCK_GDN),   block(FLYX_BLOCK_MLP),  block(FLYX_BLOCK_HEAD)};
  const std::vector<flyx_block> nothing;
  const auto oss120 = model_of({moe(128, 4), moe(128, 4)});
  const auto next = model_of({moe(512, 10, kQ3K), moe(512, 10, kQ3K)});
  const auto next_mxfp4 = model_of({moe(512, 10), moe(512, 10)});
  const auto oss20 = model_of({moe(32, 4), moe(32, 4)});
  const auto inkling = model_of({moe(128, 8, kQ3K), moe(128, 8, kQ3K)});
  const auto inkling_mxfp4 = model_of({moe(128, 8), moe(128, 8)});
  const auto coder = model_of({moe(160, 10, kQ8), moe(160, 10, kQ8)});
  const auto coder_mxfp4 = model_of({moe(160, 10), moe(160, 10)});
  const auto one_of_three = model_of({moe(32, 4, kQ8), moe(128, 4), moe(32, 4, kQ8)});
  const auto one_starved = model_of({moe(32, 4), moe(128, 4), moe(32, 4)});
  const auto just_under = model_of({moe(257, 16)});  // 4096 x 16 / 257 = 255.0 rows
  const auto apart = model_of({moe_apart(128, 4, kMxfp4)});
  const auto apart_q8 = model_of({moe_apart(128, 4, kQ8)});
  const auto down_q8 = model_of({moe(128, 4, kMxfp4, kQ8)});
  const auto gate_up_q8 = model_of({moe(128, 4, kQ8, kMxfp4)});
  const auto past_table = model_of({moe(128, 4, 7)});  // weight indices past the description's table
  const std::vector<flyx_block> lookalikes = {like_moe(FLYX_BLOCK_EMBED), like_moe(FLYX_BLOCK_ATTN),
                                              like_moe(FLYX_BLOCK_MLP),   like_moe(FLYX_BLOCK_GDN),
                                              like_moe(FLYX_BLOCK_HEAD)};

  struct Case {
    const char* name;
    const std::vector<flyx_block>* blocks;
    bool mxfp4;     // an MoE block of MXFP4 experts
    bool few_rows;  // ... whose experts get under 256 rows a 4096-row pass
  };
  const Case cases[] = {{"a dense model", &dense, false, false},
                        {"no blocks", &nothing, false, false},
                        {"gpt-oss-120b (MXFP4 experts, 128, 4 a token)", &oss120, true, true},
                        {"Qwen3.8-Flash-Next (Q3_K experts, 512, 10 a token)", &next, false, false},
                        {"512 MXFP4 experts, 10 a token", &next_mxfp4, true, true},
                        {"gpt-oss-20b (MXFP4 experts, 32, 4 a token)", &oss20, true, false},
                        {"Inkling-2-Mini's shape (Q3_K experts, 128, 8 a token)", &inkling, false, false},
                        {"128 MXFP4 experts, 8 a token (256 rows)", &inkling_mxfp4, true, false},
                        {"Qwen3.8-Flash-Coder's shape (Q8_0 experts, 160, 10 a token)", &coder, false, false},
                        {"160 MXFP4 experts, 10 a token (256 rows)", &coder_mxfp4, true, false},
                        {"one MoE block of MXFP4 experts (128 rows) among three", &one_of_three, true, true},
                        {"one MoE block of three under 256 rows", &one_starved, true, true},
                        {"257 MXFP4 experts, 16 a token (255 rows)", &just_under, true, true},
                        {"MXFP4 gate and up apart", &apart, true, true},
                        {"Q8_0 gate and up apart", &apart_q8, false, false},
                        {"MXFP4 gate|up, Q8_0 down", &down_q8, false, false},
                        {"Q8_0 gate|up, MXFP4 down", &gate_up_q8, false, false},
                        {"experts past the weight table", &past_table, false, false},
                        {"blocks of other kinds that read as a starved MXFP4 MoE", &lookalikes, false, false}};
  for (const Case& c : cases) {
    const std::string n = c.name;
    check(flyx::mxfp4_experts(desc_of(*c.blocks)) == c.mxfp4,
          n + (c.mxfp4 ? ": MXFP4 experts (the load's prefill warm-up)" : ": no MXFP4 experts (no prefill warm-up)"));
    const int roomy = c.mxfp4 ? 8192 : 4096, starved = c.few_rows ? 8192 : 4096;
    check(rows(96, *c.blocks) == roomy && rows(48, *c.blocks) == roomy,
          n + (c.mxfp4 ? ": 8192 rows from 48 GB" : ": 4096 rows from 48 GB too"));
    check(rows(47.99, *c.blocks) == starved && rows(24, *c.blocks) == starved,
          n + (c.few_rows ? ": 8192 rows from 24 GB" : ": 4096 rows at 24 to 48 GB"));
    check(rows(23.99, *c.blocks) == 4096 && rows(16, *c.blocks) == 4096, n + ": 4096 rows from 16 GB, under 24");
    check(rows(15.99, *c.blocks) == 2048 && rows(8, *c.blocks) == 2048, n + ": 2048 rows from 8 GB");
    check(rows(7.99, *c.blocks) == 1024 && rows(0, *c.blocks) == 1024, n + ": 1024 rows under 8 GB");
    // A Hopper GPU (sm_90): a starved model's 8192 from 16 GB (gpt-oss-120b on an H100 80 GB: 17.75 GB left), the
    // rest as anywhere; Ampere, Ada, Blackwell (8, 10, 12) and a CPU (0) at 24
    check(rows(17.75, *c.blocks, 9) == starved && rows(16, *c.blocks, 9) == starved,
          n + (c.few_rows ? ": 8192 rows from 16 GB on sm_90" : ": 4096 rows at 16 to 48 GB on sm_90"));
    check(rows(15.99, *c.blocks, 9) == 2048 && rows(48, *c.blocks, 9) == roomy && rows(24, *c.blocks, 9) == starved,
          n + ": sm_90 under 16 GB and from 24 GB as anywhere");
    bool elsewhere = true;
    for (int sm : {0, 8, 10, 12})
      elsewhere = elsewhere && rows(17.75, *c.blocks, sm) == 4096 && rows(23.99, *c.blocks, sm) == 4096 &&
                  rows(48, *c.blocks, sm) == roomy;
    check(elsewhere, n + ": 4096 rows at 16 to 24 GB on sm 0, 8, 10 and 12, and from 48 GB as on sm 12");
  }
  return flyx::test::finish("prefill_chunk_test");
}
