// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A sequence as cpu_ref keeps it: its caches and recurrent states, its round slots and checkpoints, what the pass that
// runs holds, and what a round's outcome changes of them.
#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

#include "backends/cpu_ref/model.h"
#include "flyx/backend_abi.h"

namespace flyx::backends::cpu_ref {

struct RefPlan {
  RefModel* m;
  int phase, width, max_rows;
  bool given_tree = false;
  std::vector<flyx_node> nodes;
};

// Per state of the description (empty where the state is of another kind).
struct Slot {
  std::vector<Vec> S, conv;                  // GDN
  std::vector<Vec> sc;                       // SHORTCONV: [(conv - 1) * channels]
  bool replay_valid = false;                 // replay below describes the round that started here
  int start_pos = 0, rows = 0;               // committed rows of that round
  int rope_delta = 0;                        // decode rope_delta when this round ran
  std::vector<Vec> k, v, beta, g, mixed;     // GDN, [max_rows * ...]
  std::vector<Vec> sc_in;                    // SHORTCONV, [rows * channels]
};

struct Ckpt {
  bool valid = false;
  int pos = 0;
  int rope_delta = 0;
  std::vector<Vec> S, conv;
  std::vector<Vec> sc;
  Vec ring_h;  // the ring's vector at pos - 1 (the MTP / DSpark drafter's next input)
  bool has_head = false;
  Vec head_h;  // post-norm pre-head hidden vector at pos (for replay_head)
};

struct RefSeq {
  RefModel* m;
  int max_ctx;
  std::vector<std::vector<Vec>> K, V;  // per KV state: per layer, by position
  Vec hidden_at;                       // the ring: per-position vector (MTP hidden or DSpark f_rnn)
  Slot slot[FLYX_ROUND_SLOTS];
  Ckpt ck[FLYX_CHECKPOINTS];
  int position = 0, anchor = 0, round = 0;
  int rope_delta = 0;                  // ABI 44: scalar MRoPE decode offset (0 for text-only)
  int32_t prev_pos3d[3] = {0, 0, 0};   // last prefill token's 3D pos (for cross-chunk MTP row 0)
  int prev_pos3d_at = -1;              // sequence position that prev_pos3d corresponds to (-1: none)
  Vec head_h;                          // saved post-norm pre-head hidden vector at head_pos
  int head_pos = -1;                   // sequence position head_h was captured for (-1: none)
  Vec head_logits;  // the head's rows of the last pass, vocab each (logits())
  bool stopped = false;
  std::deque<flyx_round_result> ring;
  void published() {
    using namespace std::chrono;
    ring.back().completed_ns = uint64_t(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
  }
  // A launch_batch member's failure after a member before it ran: read from it where its round's result would be,
  // after the results queued when it failed (failed_launch_after: the last one's seq_no) and before any queued since.
  std::string failed_launch;
  uint64_t failed_launch_after = 0;
  uint64_t seq_no = 0;
  std::vector<int32_t> oracle;
  std::vector<int> counts;   // how often each token was chosen in this reply (set_reply; for the penalties)
  flyx_gen_params gen{};  // gen.mask is the caller's, valid during prefill() / launch() only
  // per-run scratch
  int rows = 0, start = 0;
  bool noop = false, sample_last = false;
  std::vector<int32_t> tok, drafts, choice;
  // ABI 44: optional external embeddings & 3D positions for the current prefill pass only
  std::unordered_map<int, const float*> embed_override;
  const int32_t* pos_3d = nullptr;
  const flyx_activation_capture* capture = nullptr;  // ABI 144: active during prefill_ex only
  const flyx_score_spec* score = nullptr;            // ABI 145: active during prefill_ex only
  std::vector<flyx_token_logprob> row_logprobs;      // per-row logprobs from head_rows / head_sample_one
  std::unordered_map<uint64_t, std::vector<flyx_token_logprob>> ring_logprobs;  // keyed by seq_no (bounded)
  Vec x, feats;
  Vec streams, inject;  // Hyper-connection residuals [rows, streams, hidden] and per-stream injection gains.
  // The pass's side rows [rows, hidden], an HC READ's second read (has_side), which an MoE with
  // routed_from_side reads later in the layer.  Pass scratch: never saved, never rolled back.
  Vec side;
  Vec pli;  // ABI 91: the pass's per-layer inputs (FLYX_BLOCK_PER_LAYER_INPUT), rows x layers x dim
  // Pass-local depth-residual and looped-pass scratch (ABI 45).
  std::vector<Vec> res_bank, prelude_blocks, loop_bank;
  Vec prelude_cur, loop_bank_out, loop_msg;
  int last_n = 0, last_slot = 0;
};

inline int cur_slot(const RefSeq* s) { return flyx_round_slot(s->round); }

inline int cdim_of(const flyx_state& g) { return flyx_gdn_state_channels(&g); }

void reset_state(RefSeq* s);

void accept(RefSeq* s, int width);

// New state = old slot state advanced by `rows` replayed rows, for every GDN and SHORTCONV state.
void fold_into(RefSeq* s, int from, int to, int rows);

void commit(RefSeq* s);

void ensure_slot_buffers(RefSeq* s);

inline RefModel* as_m(flyx_bmodel* p) { return reinterpret_cast<RefModel*>(p); }
inline const RefModel* as_m(const flyx_bmodel* p) { return reinterpret_cast<const RefModel*>(p); }
inline RefPlan* as_p(flyx_plan* p) { return reinterpret_cast<RefPlan*>(p); }
inline RefSeq* as_s(flyx_seq* p) { return reinterpret_cast<RefSeq*>(p); }
inline const RefSeq* as_s(const flyx_seq* p) { return reinterpret_cast<const RefSeq*>(p); }

}  // namespace flyx::backends::cpu_ref
