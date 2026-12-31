// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CUDA backend's production drafters by paradigm.  Step drafters (MTP, KV-shared MTP, EAGLE-4) draft one token a
// step through their layer, the step's output the next step's input (regions/drafters.cpp mtp_draft, eagle4_draft,
// kv_shared_mtp_draft); block drafters (DFlash2, DSpark, DSpine) draft a block of rows in one pass over their layers
// (draft_block, dspark_draft, dspine_block).  ModelDrafters is the model's table of their head blocks
// (flyx_bmodel::drafters, filled by loader/bind_skeleton.cpp bind_unplaced), SeqDrafterState a sequence's scratch for
// them (flyx_seq::drafter, sized by runtime/state.cpp build_seq).
#pragma once

#include <algorithm>
#include <cstdint>
#include <variant>
#include <vector>

#include "backends/cuda/blocks.h"

namespace flyx::cuda {

enum class DrafterParadigm { kNone, kStep, kBlock };

// The drafters a model's blocks may hold, at most one head block of each.  DFlash2 and DSpine bind the same block type
// (DFlashBlock; DSpine's carries the code bridge).
enum class DrafterKind : int { kMtp, kKvSharedMtp, kEagle4, kDFlash, kDSpark, kDSpine };
inline constexpr int kDrafterCount = 6;
inline constexpr DrafterKind kAllDrafters[kDrafterCount] = {DrafterKind::kMtp,    DrafterKind::kKvSharedMtp,
                                                            DrafterKind::kEagle4, DrafterKind::kDFlash,
                                                            DrafterKind::kDSpark, DrafterKind::kDSpine};

struct DrafterTraits {
  DrafterKind kind;
  DrafterParadigm paradigm;
  const char* name;
  bool has_tree;          // its draft node may draft a tree (regions/plan.cpp lower; DFlash2's: of 2+ candidates a row)
  bool shares_target_kv;  // its layers read the target's K/V and write none of their own
};

inline constexpr DrafterTraits kDrafterTraits[kDrafterCount] = {
    {DrafterKind::kMtp, DrafterParadigm::kStep, "mtp", false, false},
    {DrafterKind::kKvSharedMtp, DrafterParadigm::kStep, "kv-shared mtp", false, true},
    {DrafterKind::kEagle4, DrafterParadigm::kStep, "eagle4", true, false},
    {DrafterKind::kDFlash, DrafterParadigm::kBlock, "dflash2", true, false},
    {DrafterKind::kDSpark, DrafterParadigm::kBlock, "dspark", false, false},
    {DrafterKind::kDSpine, DrafterParadigm::kBlock, "dspine", false, false},
};

constexpr const DrafterTraits& drafter_traits(DrafterKind k) { return kDrafterTraits[int(k)]; }

// The drafter whose head block `b` is: null for a drafter's layer blocks and every target block.
inline const DrafterTraits* drafter_of(const Block& b) {
  if (std::holds_alternative<MtpBlock>(b)) return &drafter_traits(DrafterKind::kMtp);
  if (std::holds_alternative<KvSharedMtpBlock>(b)) return &drafter_traits(DrafterKind::kKvSharedMtp);
  if (std::holds_alternative<Eagle4Block>(b)) return &drafter_traits(DrafterKind::kEagle4);
  if (std::holds_alternative<DSparkBlock>(b)) return &drafter_traits(DrafterKind::kDSpark);
  if (const auto* d = std::get_if<DFlashBlock>(&b))
    return &drafter_traits(d->dspine ? DrafterKind::kDSpine : DrafterKind::kDFlash);
  return nullptr;
}
inline DrafterParadigm drafter_paradigm(const Block& b) {
  const DrafterTraits* t = drafter_of(b);
  return t ? t->paradigm : DrafterParadigm::kNone;
}

// The model's drafter head blocks by kind (-1: none of that kind).
struct ModelDrafters {
  int block[kDrafterCount] = {-1, -1, -1, -1, -1, -1};

  void set(DrafterKind k, int i) { block[int(k)] = i; }
  int block_of(DrafterKind k) const { return block[int(k)]; }
  bool has(DrafterKind k) const { return block_of(k) >= 0; }
  bool has_paradigm(DrafterParadigm p) const {
    for (DrafterKind k : kAllDrafters)
      if (has(k) && drafter_traits(k).paradigm == p) return true;
    return false;
  }
  int active_count() const {
    int n = 0;
    for (DrafterKind k : kAllDrafters) n += has(k) ? 1 : 0;
    return n;
  }
  bool any() const { return active_count() > 0; }
  // fn(const DrafterTraits&, int block) for every drafter the model holds, in kAllDrafters' order.
  template <class Fn>
  void for_each_active(Fn&& fn) const {
    for (DrafterKind k : kAllDrafters)
      if (has(k)) fn(drafter_traits(k), block_of(k));
  }
  // The K/V slots past the context a round's draft tree writes (EAGLE-4's nodes, at P->position - 1 + node), else 0.
  int tree_slots() const { return has(DrafterKind::kEagle4) ? kEagleSlots : 0; }
  // The DFlashBlock DFlash2 and DSpine bind alike (-1: neither); of both, the later block, as binding them in block
  // order left it.
  int dflash_block() const { return std::max(block_of(DrafterKind::kDFlash), block_of(DrafterKind::kDSpine)); }
};

// Each tap-reading drafter's offset into a pass's feature rows (RowBufs::feats), in block order, disjoint: DFlash2's
// and DSpine's and EAGLE-4's n_taps rows of their target's hidden, DSpark's of the model's (target_hidden).
inline void assign_feature_taps(std::vector<Block>& blocks, int target_hidden) {
  int64_t off = 0;
  for (Block& blk : blocks) {
    if (auto* df = std::get_if<DFlashBlock>(&blk)) {
      df->feats_offset = int(off);
      off += int64_t(df->n_taps) * df->target_hidden;
    } else if (auto* ds = std::get_if<DSparkBlock>(&blk)) {
      ds->feats_offset = int(off);
      off += int64_t(ds->n_taps) * target_hidden;
    } else if (auto* e = std::get_if<Eagle4Block>(&blk)) {
      e->feats_offset = int(off);
      off += int64_t(e->n_taps) * e->target_hidden;
    }
  }
}

// ---- a sequence's drafter scratch, by paradigm ---------------------------------------------------------------------

// The step drafters' (MTP's step loop, which EAGLE-4 and KV-shared MTP run too): the step's normed output (the next
// step's h), [anchor, d1, ..., dK], a step's kMtpCands candidates and their logits (mtp_choose).  EAGLE-4's draft
// trees: cand_down g (its candidate head's low-rank code, kEagleBeamMax rows), the tree, every frontier node's normed
// output by K/V slot [kEagleSlots][hidden], a step's rows' hidden inputs [kEagleBeamMax][hidden], their candidates
// (eagle4_tree_cands each), and the best's probability.  The MTP layer's last positions a draft step attends to,
// gathered in order, the parameters that make its attention read exactly them, and strata attention over its copy.
struct StepDrafterScratch {
  float* mg = nullptr;
  int* mtok = nullptr;
  int* mcand = nullptr;
  float* mval = nullptr;
  float* ez = nullptr;
  EagleTree* etree = nullptr;
  float *egnode = nullptr, *ehbuf = nullptr, *eval = nullptr, *eprob = nullptr;
  int* ecand = nullptr;
  KvRef mtp_window{};
  DevParams* P_window = nullptr;
  StrataScratch mtp_strata;
};

// A block drafter's layer pass over its block's rows (DFlash2's and DSpine's block_layer): the residual, its norm, the
// convolutions' input and the projections' outputs, the convolutions' coefficient deltas, the queries.  A sequence's
// (its block's rows) and a batch's (BatchDFlash: up to FLYX_MAX_ROWS rows of grouped sequences) alike.
struct DFlashLayerScratch {
  float *dx = nullptr, *dh = nullptr, *dhc = nullptr, *dtmp = nullptr;
  float *dproj = nullptr, *dact = nullptr, *ddelta = nullptr, *dq = nullptr;
  int ld_dproj = 0, ld_dact = 0;

  // `rows` rows of block b's layers, each buffer from alloc_floats(count) in the order above.
  template <class AllocFloats>
  void alloc(const DFlashBlock& b, size_t rows, AllocFloats&& alloc_floats) {
    const size_t DH = size_t(b.hidden);
    dx = alloc_floats(rows * DH);
    dh = alloc_floats(rows * DH);
    dhc = alloc_floats(rows * DH);
    dtmp = alloc_floats(rows * DH);
    ld_dproj = std::max((b.nh + 2 * b.nkv) * b.hd, 2 * b.inter);
    ld_dact = std::max(b.nh * b.hd, b.inter);
    dproj = alloc_floats(rows * size_t(ld_dproj));
    dact = alloc_floats(rows * size_t(ld_dact));
    ddelta = alloc_floats(rows * 2 * size_t(b.conv_cols()));
    dq = alloc_floats(rows * size_t(b.nh) * size_t(b.hd));
  }
};

// DSpine's bridge and walk (regions/drafters.cpp dspine_block); null without a DSpine drafter.  n = the block's rows,
// c = topk of the walk's candidates a row, senders = 1 + (n - 2) c (the anchor, then each candidate of a row but
// the last's).
struct DSpineRows {
  float* codes = nullptr;   // the rows' codes [n][code]; the walk's senders' [senders][code]
  float* gates = nullptr;   // their gate | pred | prev [n][3 rank]; the senders' pred | prev [senders][2 rank]
  float* msg = nullptr;     // the rows' messages [n][rank]
  float* rms = nullptr;     // the rows' rms before the write [n] (the last layer's after the block)
  float* before = nullptr;  // the last layer's rows before its write [n][hidden]
  float* g = nullptr;       // and their gate projections [n][rank]
  float* heads = nullptr;   // the candidates' head rows times the final norm's weight [(n - 1) c][hidden]
  float* tg = nullptr;      // those through the last write [(n - 1) c][rank]
  float* base = nullptr;    // each candidate's score from its row alone [(n - 1) c]
  int* pick = nullptr;      // each sender's best candidate of the row after it [senders]

  template <class AllocFloats, class AllocInts>
  void alloc(const DFlashBlock& b, AllocFloats&& alloc_floats, AllocInts&& alloc_ints) {
    const DSpineBridge& br = b.dspine;
    const size_t n = size_t(b.block), c = size_t(b.sel_topk), DH = size_t(b.hidden);
    const size_t code = size_t(br.code), rank = size_t(br.rank);
    const size_t cands = (n - 1) * c, senders = 1 + (n - 2) * c;
    codes = alloc_floats(std::max(n, senders) * code);
    gates = alloc_floats(std::max(n * 3 * rank, senders * 2 * rank));
    msg = alloc_floats(n * rank);
    rms = alloc_floats(n);
    before = alloc_floats(n * DH);
    g = alloc_floats(n * rank);
    heads = alloc_floats(cands * DH);
    tg = alloc_floats(cands * rank);
    base = alloc_floats(cands);
    pick = alloc_ints(senders);
  }
};

// DSpark's block pass and its Markov head (regions/drafters.cpp dspark_draft), a sequence's or a batch's (BatchDSpark);
// null without a DSpark drafter.
struct DSparkRows {
  float *x = nullptr, *h = nullptr, *proj = nullptr, *act = nullptr, *q = nullptr;
  float *hn = nullptr, *state = nullptr, *joint = nullptr, *jout = nullptr, *markov = nullptr, *bias = nullptr;
  int* prev = nullptr;
  int ld_proj = 0, ld_act = 0;

  // `rows` rows of block b's layers and, for `seqs` sequences, a row of the Markov head and its bias of `cands`
  // candidates.
  template <class AllocFloats, class AllocInts>
  void alloc(const DSparkBlock& b, size_t rows, size_t seqs, size_t cands, AllocFloats&& alloc_floats,
             AllocInts&& alloc_ints) {
    const size_t DH = size_t(b.hidden), rank = size_t(b.markov_rank);
    ld_proj = std::max((b.nh + 2 * b.nkv) * b.hd, 2 * b.inter);
    ld_act = std::max(b.nh * b.hd, b.inter);
    x = alloc_floats(rows * DH);
    h = alloc_floats(rows * DH);
    proj = alloc_floats(rows * size_t(ld_proj));
    act = alloc_floats(rows * size_t(ld_act));
    q = alloc_floats(rows * size_t(b.nh) * size_t(b.hd));
    hn = alloc_floats(rows * DH);
    state = alloc_floats(seqs * rank);
    joint = alloc_floats(seqs * (2 * rank + 2 * DH));
    jout = alloc_floats(seqs * 3 * rank);
    markov = alloc_floats(seqs * rank);
    bias = alloc_floats(seqs * cands);
    prev = alloc_ints(seqs);
  }
};

struct BlockDrafterScratch {
  DFlashLayerScratch dflash;  // DFlash2's and DSpine's layers
  DSpineRows dspine;          // DSpine's bridge and walk
  DSparkRows dspark;
};

struct SeqDrafterState {
  StepDrafterScratch step;
  BlockDrafterScratch block;
};

}  // namespace flyx::cuda
