// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Choosing tokens: the head's rows, sampling, acceptance, and a round's stop inside its graph (sampling.cu,
// stop_decide.cu).
#pragma once

#include <cstdint>

#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/backend_types.h"

namespace flyx::cuda {

// out[r] = argmax_v logits[r, v] (lowest index on ties).
void argmax_rows(const float* logits, int ld, int V, int* out, int rows, float* scratch, int* iscratch,
                 cudaStream_t st);
// Which of choose_rows' two ways a launch queues: both (each of their kernels returns early where G chooses the other
// way: a graph that serves greedy and sampled requests alike), or the one a round's graph serves (its key says which:
// the argmax where G->temperature <= 0, the sampling where it is above).
enum class ChooseBy : uint8_t { either, greedy, sampled };
// Token choice per row as defined in ops/sampling/sampling.h, with the parameters in G
// (greedy when G->temperature <= 0).  Row r's token goes to position
// P->position + base_add + r.  When G->mask, row 0 chooses among the tokens set
// in mask (ceil(V / 32) words).  cz/ci: scratch of rows * V floats / ints.  screened: the head's screen
// (head_screen_pick with HeadPick::G) wrote out where G screens (screens(G)), which is left as it is.  dependent
// (KernelOptions::pdl): each kernel a programmatic dependent of the one before it (launch_dependent_if), so a kernel
// that returns at once costs its wait on the one before, not a launch; the same bits.
void choose_rows(const float* logits, int ld, int V, int rows, const DevParams* P, int base_add, const DevGen* G,
                 const uint32_t* mask, float* cz, int* ci, float* scratch, int* iscratch, int* out, cudaStream_t st,
                 const TreeRows* tree = nullptr, int tree_from = 0, ChooseBy by = ChooseBy::either,
                 bool screened = false, bool dependent = false);
// Sampling-only half of choose_rows (no-op when G->temperature <= 0; used by DSpark's full-vocab fallback path).
void sample_rows(const float* logits, int ld, int V, int rows, const DevParams* P, int base_add, const DevGen* G,
                 const uint32_t* mask, float* cz, int* ci, int* out, cudaStream_t st,
                 const TreeRows* tree = nullptr, int tree_from = 0);
// tree: row r samples position P->position + base_add + depth - tree_from, its depth the tree's row tree_from + r's
// (a wide round's 16 rows at a time from row tree_from, base_add = tree_from + 1).
// The penalties of ops/sampling/sampling.h, in place and before choose_rows:
// logits[r][v] -= penalty(count of v), for the tokens the reply has.  drafts
// (a round; null for the pass that chooses a reply's first token): row r also
// counts drafts[0..r), the tokens it was given after the reply's.  Does
// nothing when G has no penalty.
void penalize_rows(float* logits, int ld, int V, int rows, const DevGen* G, Reply reply, const int* drafts,
                   cudaStream_t st, const TreeRows* tree = nullptr, int tree_from = 0);
// tree: a row's drafts before it: its ancestors.  tree_from: logits row r is the round's row tree_from + r (a wide
// round's 16 rows at a time).
// Top-k per row, sorted high to low (lowest index on ties).  k <= kWalkMax.  k <= 16: with part buffers of
// kTopkParts * 16 entries a row for up to part_rows rows, each row's slices in parallel, then their candidates merged
// (the same top-k: the order is total); else one block a row.  k > 16: a radix select a block a row.
constexpr int kTopkParts = 24;
void topk_rows(const float* logits, int ld, int V, int k, int* idx, float* val, int rows, cudaStream_t st,
               float* part_v = nullptr, int* part_i = nullptr, int part_rows = 0, float* prob = nullptr,
               float* margin = nullptr);
// Compare drafts with choices, advance P, write the ring entry.  With a
// penalty in G the tokens emitted are counted in `reply`.  fold_due: what a
// round that does something (its sequence not stopped) leaves in P->fold_due
// (set: its gated delta nets' fold left to the next round's start,
// gdn_fold_due).  dependent: as choose_rows'.
void accept(DevParams* P, const DevGen* G, const int* drafts, const int* choice, int width,
            flyx_round_result* ring, Reply reply, cudaStream_t st, const float* draft_prob = nullptr,
            const float* draft_margin = nullptr, bool fold_due = false, bool dependent = false);
// accept of several sequences in one launch (a round of several sequences on a stack of relative-position attention,
// regions/batch_rel.cpp, whose sequences hold no gated delta net): an entry a sequence, accept's operands for it,
// which a launch takes by value; each sequence's parameters, ring entry and reply counts what accept gives it.
// kRoundSeqs sequences at most (more: refused).
struct AcceptSeq {
  DevParams* P;
  const DevGen* G;
  const int* drafts;
  const int* choice;
  flyx_round_result* ring;
  Reply reply;
  const float* draft_prob;  // null: not kept
  const float* draft_margin;
  int width;
};
struct AcceptSeqs {
  AcceptSeq e[kRoundSeqs];  // 1.4 KB of parameters
};
void accept_seqs(const AcceptSeq* seqs, int n, cudaStream_t st);
// A round's accept by ops::accept_tree: the rows of a tree (tree non-null; writes tree->taken), else a chain; with
// the request's relaxed rules when logits and stats (row_stats) are given, else exact matching.  The same ring entry
// and position bookkeeping as accept().  ld 0: logits holds each draft's logit in its parent's row (child_logits: a
// wide round's, whose head keeps 16 rows of logits at a time).  The tokens emitted stop at the context's end
// (G->max_ctx): a round past 16 rows started where flyx_room holds leaves the sequence there at most, so the round in
// flight behind it writes inside the K/V cap.
void accept_tree(DevParams* P, const DevGen* G, const int* drafts, const int* choice, int width,
                 flyx_round_result* ring, Reply reply, TreeRows* tree, const float* logits, int ld,
                 const float* stats, cudaStream_t st, const float* draft_prob = nullptr,
                 const float* draft_margin = nullptr);
// Each row's distribution for the relaxed acceptance rules: stats[3 r ..] = {max logit, Z, entropy} (k_row_stats);
// nothing when the request has none.
void row_stats(const float* logits, int ld, int V, int rows, const DevGen* G, float* stats, cudaStream_t st);
// z[c - 1] = logits[(parent(c) - from) * ld + drafts[c - 1]] for every draft c (1..width) whose parent row (tree,
// else c - 1) is one of the rows from .. from + rows - 1 the logits hold: what accept_tree's relaxed rules read of a
// wide round's logits, gathered as its choice goes 16 rows at a time.
void child_logits(const float* logits, int ld, int from, int rows, const int* drafts, int width, const TreeRows* tree,
                  float* z, cudaStream_t st);

// After a prefill chunk: advance the position; optionally set the anchor from
// choice[0] and emit it (counted in `reply` when G has a penalty).
void prefill_done(DevParams* P, int n, const int* choice, int sample, flyx_round_result* ring, const DevGen* G,
                  Reply reply, cudaStream_t st);

// Exact row-wise log_softmax + deterministic top-K extraction without modifying `logits` (ABI 145).
// When G != nullptr: returns immediately if !G->want_logprobs and reads top_k from G->top_logprobs.
// When G == nullptr && target_ids != nullptr: skips rows where target_ids[r] < 0 (teacher-forcing scoring).
void logprobs_rows(const float* logits, int ld, int V, int rows, const int32_t* target_ids, int top_k,
                   flyx_token_logprob* out, cudaStream_t st, const DevGen* G = nullptr);

// Copy the accepted rows' logprobs for P->seq_no % kRing into both ring_lp_dev and mapped pinned
// ring_lp_host_dev (fenced via __threadfence_system, matching ring_publish).
void gather_accepted_logprobs(const DevParams* P, const DevGen* G, const flyx_round_result* ring_dev,
                              const TreeRows* tree, const flyx_token_logprob* row_lp,
                              flyx_token_logprob* ring_lp_dev, flyx_token_logprob* ring_lp_host_dev, int stride,
                              bool single_row, cudaStream_t st);

// ---- Device-side intra-round confidence stopping (CUDA conditional graphs) ----
struct DevStopState {
  float survival;
  int32_t decision;
  int32_t verify_bucket;
};
// h[j]: verify branch j's conditional (0: none).  tail[j]: the same branch's second part where the round's target pass
// runs in two parts (adaptive_graph.cpp: around a PLE block whose rows are read between them), set with h[j].
struct StopCondHandles {
  unsigned long long h[FLYX_MAX_STOP_BUCKETS];
  unsigned long long tail[FLYX_MAX_STOP_BUCKETS];
};
void stop_decide_step(const float* prob, const float* margin, const flyx_stop_policy* pol, DevStopState* state,
                      int bucket, int cur_w, unsigned long long h_next_draft, StopCondHandles h_ver,
                      bool earlier_prefix, cudaStream_t st);
void stop_decide_block(const float* prob, const float* margin, const flyx_stop_policy* pol, DevStopState* state,
                       StopCondHandles h_ver, cudaStream_t st);

}  // namespace flyx::cuda
