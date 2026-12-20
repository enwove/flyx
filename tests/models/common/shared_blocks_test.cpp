// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What architectures share to build their descriptions, on tables made here (no file):
//  * DecoderTreeModel's programs: embed, each layer's mixer then FFN, head (a prompt pass's on its last row); a round
//    first drafts (DRAFT of the drafter's block) or takes given drafts (GIVEN), then ACCEPT and COMMIT after the
//    head; plain decoding has neither.
#include <stdexcept>
#include <string>
#include <vector>

#include "core/modelfile/modelfile.h"
#include "models/common/decoder_tree_model.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using models::Tables;

namespace {

// A bf16 tensor of this shape whose data no one reads.
void add_view(Tables& T, const std::string& name, std::vector<int64_t> shape) {
  flyx_tensor_view t{};
  t.dtype = FLYX_DT_BF16;
  uint64_t n = 1;
  for (int64_t s : shape) n *= uint64_t(t.shape[t.ndim++] = s);
  t.nbytes = 2 * n;
  T.add_view(name, t);
}

constexpr int kH = 32, kV = 64;

// Embed, two layers (an attention block and an MLP block each), head; drafter blocks of kind `drafter` beside them.
class TinyDecoder final : public models::common::DecoderTreeModel {
 public:
  explicit TinyDecoder(const ModelFile& file) : DecoderTreeModel(file) {
    add_view(tables_, "target.embed", {kV, kH});
    add_view(tables_, "target.norm", {kH});
    const Tables::NameFn same = [](const std::string& n) { return n; };
    embed_ = tables_.embed_block(kH, kV, same);
    head_ = tables_.head_block(kH, kV, embed_, 0.0, 1e-6, same);
    for (int l = 0; l < 2; ++l) {
      flyx_block attn{}, mlp{};
      attn.kind = FLYX_BLOCK_ATTN;
      mlp.kind = FLYX_BLOCK_MLP;
      mixers_.push_back(tables_.block(attn));
      ffns_.push_back(tables_.block(mlp));
    }
    flyx_block drafter{};
    drafter.kind = FLYX_BLOCK_DFLASH2;
    drafter_ = tables_.block(drafter);
    add_drafter(models::Drafter::kDFlash2, drafter_, {7, false});
    finish(kH, kV);
    init_decoder_tree("tiny", embed_, head_, mixers_, ffns_);
  }
  std::vector<flyx_node> prefill_program() const override { return decoder_prefill_program(reg_); }
  std::vector<flyx_node> round_program(int width, int d, bool given) const override {
    return decoder_round_program(reg_, width, d, given);
  }

  int embed_ = -1, head_ = -1, drafter_ = -1;
  std::vector<int> mixers_, ffns_;
  models::drafters::DrafterRegistry reg_;  // none attached: no taps or contexts
};

bool same_nodes(const std::vector<flyx_node>& got, const std::vector<flyx_node>& want) {
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); ++i)
    if (got[i].kind != want[i].kind || got[i].block != want[i].block || got[i].arg0 != want[i].arg0 ||
        got[i].arg1 != want[i].arg1)
      return false;
  return true;
}

void decoder_programs() {
  const ModelFile none;
  const TinyDecoder m(none);
  const int e = m.embed_, h = m.head_, a0 = m.mixers_[0], f0 = m.ffns_[0], a1 = m.mixers_[1], f1 = m.ffns_[1];
  const std::vector<flyx_node> layers = {
      {FLYX_NODE_RUN, a0, 0, 0}, {FLYX_NODE_RUN, f0, 0, 0}, {FLYX_NODE_RUN, a1, 0, 0}, {FLYX_NODE_RUN, f1, 0, 0}};
  auto with = [&](std::vector<flyx_node> head, std::vector<flyx_node> tail) {
    head.insert(head.end(), layers.begin(), layers.end());
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
  };
  check(same_nodes(m.prefill_program(), with({{FLYX_NODE_RUN, e, 0, 0}}, {{FLYX_NODE_RUN, h, 1, 0}})),
        "a prompt pass: embed, each layer's mixer then FFN, the head on its last row");
  const std::vector<flyx_node> verify_tail = {
      {FLYX_NODE_RUN, h, 0, 0}, {FLYX_NODE_ACCEPT, -1, 3, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
  check(same_nodes(m.round_program(3, 0, false),
                   with({{FLYX_NODE_DRAFT, m.drafter_, 3, 0}, {FLYX_NODE_RUN, e, 0, 0}}, verify_tail)),
        "a drafted round: the drafter's block drafts 3, the layers verify, ACCEPT 3 and COMMIT after the head");
  check(same_nodes(m.round_program(3, 0, true),
                   with({{FLYX_NODE_GIVEN, -1, 3, 0}, {FLYX_NODE_RUN, e, 0, 0}}, verify_tail)),
        "a round of given drafts: GIVEN 3 in the drafter's place");
  check(same_nodes(m.round_program(0, 0, false),
                   with({{FLYX_NODE_RUN, e, 0, 0}},
                        {{FLYX_NODE_RUN, h, 0, 0}, {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}})),
        "plain decoding: no draft, ACCEPT 0");
  std::string what;
  try {
    m.round_program(3, 1, false);
  } catch (const std::out_of_range& ex) {
    what = "out of range";
  }
  check(what == "out of range", "a drafter the model does not hold refused");
}

}  // namespace

int main() {
  decoder_programs();
  return flyx::test::finish("shared_blocks_test");
}
