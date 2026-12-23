// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The checkpoints a prompt's prefill takes, as a table: a row a pass, with those taken before it runs (of the state the
// pass before it left), and one row at the prompt's end.  Decided from the request's marks and the passes' ends alone,
// with no backend call and no session state, so a whole prompt's table is checked without either; Generation runs it.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "core/interfaces/vision.h"
#include "core/plan/prefill_passes.h"
#include "core/session/ckpt_value.h"
#include "core/session/session.h"

namespace flyx {

// Tokens between two anchors of a long prompt, where a session with a disk cache or a client's cache marks keeps a
// checkpoint of its own.
inline constexpr int kAnchorTokens = 10 * 1024;

// One checkpoint: what Session::take_checkpoint is given for it.
struct CheckpointTake {
  // >= 0: of the state the backend still holds at this position inside the passes that ran (prefill_snapshot names it
  // first), none where it no longer does.
  int inside = -1;
  bool keep = false;
  Session::Anchor anchor = Session::Anchor::None;
  bool share = false;
  CkptKind kind = CkptKind::kMessage;
  bool optional = false;  // the prompt is checkpointed without it
  bool operator==(const CheckpointTake&) const = default;
};

// What the backend is told of the state to keep inside a pass (prefill_snapshot), and where that state then is.
struct PassSnapshot {
  std::optional<int> tell;  // unset: nothing to tell
  int at = -1;              // -1: none inside the pass
  bool operator==(const PassSnapshot&) const = default;
};

// The message boundaries a prefill of prompt [from, n) takes a checkpoint at: the last two inside it, at multiples of
// the backend's prefill alignment and outside any image, ascending.
std::vector<int> message_cuts(std::span<const int32_t> boundaries, int from, int n, int align,
                              const std::vector<interfaces::MediaSpan>& media);

// Where earlier prompts of the session parted from what it held (DivergenceSignatures::find_last_matches), as cuts
// beside `cuts`: at most as many as a prefill takes more of (the last ones), each leaving every pass around it longer
// than a round's rows where passes of `base` rows are.  `floor`: the first position a checkpoint outlives the prompt
// at (flyx_seq_limits::checkpoint_floor).
std::vector<int> divergence_cuts(std::span<const int> matches, std::span<const int> cuts, int from, int n, int align,
                                 int base, int floor, const std::vector<interfaces::MediaSpan>& media);

struct PrefillCheckpoints {
  int reused = 0, n = 0;        // the prefill's rows: prompt [reused, n)
  int align = 1;                // the backend's prefill alignment
  bool keeps_inside = false;    // the backend takes prefill_snapshot
  bool replays_head = false;    // ... and replay_head
  std::vector<int> cuts;        // the positions to take one at, ascending: message boundaries and learned divergences
  std::vector<int> divergences;  // those of them that are divergences
  int keep = -1;                // the one the session keeps (-1: none)
  int system_end = 0;           // what the template opens every conversation with ends here
  int share_system_prefix = 0;  // the client's system prompt: a checkpoint in it is shared at once
  std::span<const int32_t> cache_prefixes;  // the client's cache marks, ascending
  const std::vector<interfaces::MediaSpan>* media = nullptr;  // the prompt's images; no checkpoint inside one
  bool disk_cache = false;      // the session's checkpoints go to disk
  // The last pass's start is kept too: a prompt that only prefills, or whose conversation ends where it does.  An exact
  // repeat replays from the prompt's end, a prompt edited near it (or a backend without replay_head) resumes here.
  bool keeps_last_start = false;

  // Before `next` runs, `ran` the pass before it (none is taken before a prefill's first pass: the state it reuses can
  // be a decode's, no restore point).  Without `next`, the prefill was cancelled there.  `tail`: where the round tail
  // `next` ends starts (Session::round_tail), -1 where it ends none.
  std::vector<CheckpointTake> before(const plan::PrefillPass& ran, const plan::PrefillPass* next, int tail) const;
  // At the cuts inside `ran`, whose states the backend holds after it (alignment 1), ascending.
  std::vector<CheckpointTake> crossed(const plan::PrefillPass& ran) const;
  // At the prompt's end, after crossed()'s.  `ran`: the last pass, null where the whole prompt was reused.
  // `system_checkpoint`: where the session's system checkpoint is (-1: none).
  std::vector<CheckpointTake> at_end(const plan::PrefillPass* ran, int tail, int system_checkpoint) const;
  // `max_snap_lag`: how far a pass may run past the state it keeps (flyx_seq_limits), asked only where it matters.
  PassSnapshot inside(const plan::PrefillPass& pass, const std::function<int()>& max_snap_lag) const;

  bool in_media(int at) const;
};

}  // namespace flyx
