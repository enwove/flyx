// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// prefill_chunk_for (core/exec/engine.h): the rows of a prefill pass of an automatic size, by the device memory the
// weights leave and the model's sparse MoE blocks.  8192 from 48 GB, 4096 from 16 GB, 2048 from 8 GB, else 1024; a
// model with an MoE block whose MXFP4 experts (gate|up, or gate apart, and down) get fewer than 256 rows of a 4096-row
// pass on average (4096 top_k / n_experts: gpt-oss-120b's 128 experts, 4 a token, 128 rows) 8192 from 24 GB, on a
// Hopper GPU (sm_90) from 16 GB.  Experts
// in other formats (Qwen3.8-Flash-Next's GGML experts, 512, 10 a token: 80 rows), models at 256 rows (Inkling-2-Mini's
// 128 experts, 8 a token; Qwen3.8-Flash-Coder's 160, 10 a token), at more (gpt-oss-20b's 32, 4 a token), dense ones,
// and blocks of other kinds whatever their fields read as an MoE block's keep the memory's rule; one starved MoE block
// among others is enough.  Descriptions of blocks and weights alone (no model file, no backend).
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

int rows(double free_gb, const std::vector<flyx_block>& blocks, int sm_major = 12) {
  flyx_model_desc d{};
  d.n_blocks = int(blocks.size());
  d.blocks = blocks.empty() ? nullptr : blocks.data();
  d.n_weights = 3;
  d.weights = weights;
  return flyx::prefill_chunk_for(uint64_t(free_gb * 1e9), d, sm_major);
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
  const auto inkling = model_of({moe(128, 8), moe(128, 8)});
  const auto coder = model_of({moe(160, 10), moe(160, 10)});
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
    bool few_rows;  // an MoE block's experts under 256 rows a 4096-row pass
  };
  const Case cases[] = {{"a dense model", &dense, false},
                        {"no blocks", &nothing, false},
                        {"gpt-oss-120b (MXFP4 experts, 128, 4 a token)", &oss120, true},
                        {"Qwen3.8-Flash-Next (Q3_K experts, 512, 10 a token)", &next, false},
                        {"512 MXFP4 experts, 10 a token", &next_mxfp4, true},
                        {"gpt-oss-20b (MXFP4 experts, 32, 4 a token)", &oss20, false},
                        {"128 MXFP4 experts, 8 a token (256 rows)", &inkling, false},
                        {"160 MXFP4 experts, 10 a token (256 rows)", &coder, false},
                        {"one MoE block of three under 256 rows", &one_starved, true},
                        {"257 MXFP4 experts, 16 a token (255 rows)", &just_under, true},
                        {"MXFP4 gate and up apart", &apart, true},
                        {"Q8_0 gate and up apart", &apart_q8, false},
                        {"MXFP4 gate|up, Q8_0 down", &down_q8, false},
                        {"Q8_0 gate|up, MXFP4 down", &gate_up_q8, false},
                        {"experts past the weight table", &past_table, false},
                        {"blocks of other kinds that read as a starved MXFP4 MoE", &lookalikes, false}};
  for (const Case& c : cases) {
    const std::string n = c.name;
    check(rows(96, *c.blocks) == 8192 && rows(48, *c.blocks) == 8192, n + ": 8192 rows from 48 GB");
    check(rows(47.99, *c.blocks) == (c.few_rows ? 8192 : 4096) && rows(24, *c.blocks) == (c.few_rows ? 8192 : 4096),
          n + (c.few_rows ? ": 8192 rows from 24 GB" : ": 4096 rows at 24 to 48 GB"));
    check(rows(23.99, *c.blocks) == 4096 && rows(16, *c.blocks) == 4096, n + ": 4096 rows from 16 GB, under 24");
    check(rows(15.99, *c.blocks) == 2048 && rows(8, *c.blocks) == 2048, n + ": 2048 rows from 8 GB");
    check(rows(7.99, *c.blocks) == 1024 && rows(0, *c.blocks) == 1024, n + ": 1024 rows under 8 GB");
    // A Hopper GPU (sm_90): a starved model's 8192 from 16 GB (gpt-oss-120b on an H100 80 GB: 17.75 GB left), the
    // rest as anywhere; Ampere, Ada, Blackwell (8, 10, 12) and a CPU (0) at 24
    const int hopper = c.few_rows ? 8192 : 4096;
    check(rows(17.75, *c.blocks, 9) == hopper && rows(16, *c.blocks, 9) == hopper,
          n + (c.few_rows ? ": 8192 rows from 16 GB on sm_90" : ": 4096 rows at 16 to 48 GB on sm_90"));
    check(rows(15.99, *c.blocks, 9) == 2048 && rows(48, *c.blocks, 9) == 8192 && rows(24, *c.blocks, 9) == hopper,
          n + ": sm_90 under 16 GB and from 24 GB as anywhere");
    bool elsewhere = true;
    for (int sm : {0, 8, 10, 12})
      elsewhere = elsewhere && rows(17.75, *c.blocks, sm) == 4096 && rows(23.99, *c.blocks, sm) == 4096;
    check(elsewhere, n + ": 4096 rows at 16 to 24 GB on sm 0, 8, 10 and 12");
  }
  return flyx::test::finish("prefill_chunk_test");
}
