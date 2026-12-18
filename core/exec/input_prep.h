// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Input preparation: what the core asks a backend to read ahead of a request's inputs (flyx_backend_api::
// prefetch_inputs), so that the host and disk reads behind them run beside the CPU and planning work that comes
// before the inputs are used, never in its way.
//
//   beat 0  an image's encoder weights (FLYX_PREFETCH_VISION), before the CPU decodes and preprocesses the image
//           (Engine::encode_image, on a cache miss): a vision encoder kept on disk pages in while the CPU works;
//   beat 1  the image's encode, as before: the prompt's tokens and embedding rows final;
//   beat 2  a prefill pass's token tables (FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED: PLE n-gram rows, embedding rows),
//           before its planning and publish (Generation::prefill), for a text prompt or one with images alike: the
//           backend reads what the tokens of the coming passes will look up while the core plans them.
//
// Every call is a hint: the backend reads only what it keeps off the device, the later work takes what was read only
// where it asks for exactly those rows, and nothing here changes what a request computes.
#pragma once

#include <cstdint>
#include <span>

#include "flyx/backend_abi.h"

namespace flyx::input_prep {

// The most prompt rows one call reads ahead: two 32K passes, so that a 32K pass's successor reads beside it (at most
// about 40 MiB of distinct PLE rows on the models that have them).
constexpr int kEarlyPrefetchCap = 65536;
// The tokens before the range the backend is given for its n-gram rows (the orders models use).
constexpr int kMaxPrevTokens = 8;

// Where the next prefill pass at `pos` of an `n`-token prompt may end, as Generation::prefill cuts its passes.
struct PassWindow {
  int pos = 0;
  int n = 0;
  int align = 1;               // the backend's prefill alignment (prefill_align)
  int explicit_chunk = 0;      // the request's or the load's prefill_chunk; 0: automatic
  bool unified = false;        // the unified loop's passes (else the engine's own chunks)
  int active_chunk = 0;        // outside the unified loop: the engine's chunk for the session (0: none)
  int planned_next_rows = 0;   // the unified split schedule's next pass at pos, where it has one (0: none)
  std::span<const int> cuts;   // the prompt's checkpoint cuts, ascending
  size_t cut = 0;              // the first of them past pos
};

// The rows from w.pos to read ahead: up to kEarlyPrefetchCap, never past an explicit chunk (aligned); with automatic
// passes in the unified loop, across passes and cuts to the prompt's end, else the next pass (the schedule's, or up to
// the cut it stops at: with an alignment above 1 a pass may cross one cut, never a second).  0 at or past the end.
int lookahead_rows(const PassWindow& w);

// Beat 0: FLYX_PREFETCH_VISION.  Nothing where the backend has no prefetch_inputs or there is no model.
void prefetch_vision(const flyx_backend_api* api, const flyx_bmodel* m);

// Beat 2: FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED for prompt[pos, pos + rows), with the kMaxPrevTokens tokens before
// it (fewer at the prompt's start).  Nothing without prefetch_inputs, a model, a session, or rows in the prompt.
void prefetch_prompt_tables(const flyx_backend_api* api, const flyx_bmodel* m, flyx_seq* seq,
                            std::span<const int32_t> prompt, int pos, int rows);

}  // namespace flyx::input_prep
