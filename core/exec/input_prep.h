// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Input preparation: what the core asks a backend to read ahead of a request's inputs (flyx_backend_api::
// prefetch_inputs), so that the host and disk reads behind them run beside the CPU and planning work that comes
// before the inputs are used, never in its way.
//
//   beat 0  an image's encoder weights (FLYX_PREFETCH_VISION), before the CPU decodes and preprocesses the image
//           (Engine::encode_image, on a cache miss): a vision encoder kept on disk pages in while the CPU works;
//   beat 1  the image's encode, as before: the prompt's tokens and embedding rows final;
//   beat 2  a prefill pass's token tables (FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED: PLE n-gram rows, embedding rows),
//           before its planning and publish (Generation::read_ahead), for a text prompt or one with images alike: the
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

// Beat 0: FLYX_PREFETCH_VISION.  Nothing where the backend has no prefetch_inputs or there is no model.
void prefetch_vision(const flyx_backend_api* api, const flyx_bmodel* m);

// Beat 2: FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED for the prompt's rows from `pos`, with the kMaxPrevTokens tokens
// before them (fewer at the prompt's start): one pass of `chunk` rows where the passes were asked for at that width,
// else (0) on through passes and cuts, so that the reads stream across the passes' boundaries; kEarlyPrefetchCap rows
// at most either way.  Nothing without prefetch_inputs, a model, a session, or rows of the prompt past `pos`.
void prefetch_prompt_tables(const flyx_backend_api* api, const flyx_bmodel* m, flyx_seq* seq,
                            std::span<const int32_t> prompt, int pos, int chunk);

}  // namespace flyx::input_prep
