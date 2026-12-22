// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The host's reading of a round's table of sequences (RelSeq), which the launchers of several sequences' rows share.
#pragma once

#include <stdexcept>
#include <string>

#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/rel_attention.cuh"

namespace flyx::cuda {

// Whether entry r of a round's table (entry r the sequence of row r) is a whole sequence's: the sequence's rows lie
// in the round's, row r among them, and every one of them names the same sequence, with the same fields as `same`
// compares them.
template <class Same>
bool whole_seq_rows(const RelSeq* seqs, int rows, int r, Same same) {
  const RelSeq& e = seqs[r];
  bool whole = e.first >= 0 && e.first <= r && r < e.first + e.rows && e.first + e.rows <= rows;
  for (int i = 0; whole && i < e.rows; ++i) {
    const RelSeq& o = seqs[e.first + i];
    whole = o.first == e.first && o.rows == e.rows && same(o, e);
  }
  return whole;
}

// What the host's copy of a launch's table says of its sequences (entry r the sequence of row r; RelSeq::rows 0:
// none): whether there is one, their caches' kind, and whether they differ in what picks a kernel (FP8 or binary16;
// the low-bit copies' layout).  Throws where the entries are not whole sequences' rows.
// rel_attn_prep_seqs and rel_attention_seqs read the host's table for this and for RelSeqsRound, and decide by
// their fields alone which kernels they launch for it and with which launch parameters; rel_seqs_kernels gives the
// two as one number (number(): every such field a bit of it), by which a caller keeps the launches for other tables.
struct RelSeqsKind {
  bool any = false, fp8 = false, copy = false, compact = false, mixed_fp8 = false, mixed_copy = false;
  static constexpr int kBits = 4;  // number()'s
  int number() const { return int(any) | int(fp8) << 1 | int(copy) << 2 | int(compact) << 3; }
};
inline RelSeqsKind rel_seqs_kind(const RelSeq* seqs, int rows, int hd, const char* what) {
  if (!seqs || rows < 1) throw std::invalid_argument(std::string(what) + ": no rows");
  RelSeqsKind k;
  for (int r = 0; r < rows; ++r) {
    const RelSeq& e = seqs[r];
    if (e.rows <= 0) continue;
    const auto same_cache = [](const RelSeq& o, const RelSeq& s) {
      return o.P == s.P && o.kv.k == s.kv.k && o.kv.v == s.kv.v;
    };
    if (!e.P || !whole_seq_rows(seqs, rows, r, same_cache))
      throw std::invalid_argument(std::string(what) + ": the table's entries are not whole sequences' rows");
    if (e.kv.nvfp4()) throw std::logic_error("flyx-cuda: relative attention does not support NVFP4 K/V caches");
    const bool fp8 = e.kv.fp8(), copy = e.kv.kq != nullptr;
    const bool compact = copy && e.kv.compact(hd);
    if (k.any && fp8 != k.fp8) k.mixed_fp8 = true;
    if (copy && k.copy && compact != k.compact) k.mixed_copy = true;
    k.any = true;
    k.fp8 = fp8;
    if (copy) k.copy = true, k.compact = compact;
  }
  return k;
}

}  // namespace flyx::cuda
