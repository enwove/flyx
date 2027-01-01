// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The drafters: those that draft a block at a time (draft_blocks.cpp: DFlash2, DSpine, DSpark), those that take a step
// for each token (draft_steps.cpp: MTP, EAGLE-4, Gemma 4's assistant), and what they share (drafters.cpp).
#pragma once

#include <cstdint>

#include "backends/cpu_ref/model.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"

namespace flyx::backends::cpu_ref {

// Drafts that replace the drafter's: this launch's (gen.drafts), else the test oracle's.
inline bool forced_drafts(const RefSeq* s) { return (s->gen.drafts && s->gen.n_drafts > 0) || !s->oracle.empty(); }

int32_t forced_draft(const RefSeq* s, int pos);

// A sequential drafter's draft at step `step` of its round (MTP's, EAGLE-4's, Gemma 4's assistant's), from n
// candidates `ids` and their scores, float as the CUDA backend ranks them: their best kMtpCands (the higher score, the
// lower id on ties), the draft as ops::draft_choice takes it over those (the reply's penalties: its counts and this
// round's drafts before it; the sampling and the noise at its position), as the CUDA backend's mtp_choose.  A forced
// draft (forced_drafts) in its place.
int32_t choose_draft(const RefSeq* s, const int32_t* ids, const float* score, int n, int step, int vocab);

// Drafts `width` tokens from the anchor with the drafter `b` holds.
void draft(RefSeq* s, const flyx_block& b, int width);

// What the drafter `b` holds keeps of a pass of `rows` rows.
void draft_context(RefSeq* s, const flyx_block& b, int rows);

// Each drafter's own.
void dflash2_draft(RefSeq* s, const flyx_dflash2_block& d, int width);

void dflash2_context(RefSeq* s, const flyx_dflash2_block& d, int rows);

void dspark_context(RefSeq* s, const flyx_dspark_block& d, int rows);

void dspark_draft(RefSeq* s, const flyx_dspark_block& d, int width);

// The block of the rows the round's drafts need (no row reads a row after it), its layers attending causally (within
// the window), each layer's write, then the head's candidates and the walk.
void dspine_draft(RefSeq* s, const flyx_dspine_block& d, int width);

void dspine_context(RefSeq* s, const flyx_dspine_block& d, int rows);

// Drafts `width` tokens from the anchor, one MTP step each.  A DSA indexer on the layer's attention picks the
// positions a step attends to as attn_mixer's does (all of them while there are no more than its budget).  An MoE adds
// the MLP beside its experts to theirs, as moe_ffn does; with has_side (no hyper-connections) its experts route from
// side_norm(x0), x0 the step's rows after fc.
void mtp_draft(RefSeq* s, const flyx_mtp_block& B, int width);

// After a pass over `rows` rows starting at position base: keep their
// normalised hidden (or uncollapsed HC streams when B.has_hc) and write the MTP
// K/V entries base-1 .. base+rows-2 from (hidden at j, token at j+1).
void mtp_context(RefSeq* s, const flyx_mtp_block& B, int rows);

// Drafts `width` tokens from the anchor, one step each (MTP's timing, mtp_draft): step i at position p - 1 + i from
// (h, the token before), h the ring's at p - 1 for the first step and the step before's normed output after it.
void eagle4_draft(RefSeq* s, const flyx_eagle4_block& B, int width);

// After a pass over `rows` rows starting at position base: keep each row's h (fc of its taps) and write the K/V
// entries base-1 .. base+rows-2 from (h at j, token at j+1), as mtp_context.
void eagle4_context(RefSeq* s, const flyx_eagle4_block& B, int rows);

// Drafts `width` tokens from the anchor at position p, a step each (backend_abi.h): step 1 from the target's
// final-normed hidden at p - 1, step i from the step before's h' and draft.
void kv_shared_mtp_draft(RefSeq* s, const flyx_kv_shared_mtp_block& B, int width);

// After a pass over `rows` rows from position base: each row's final-normed hidden into the ring (the assistant's
// layers read the target's own K/V, which the pass wrote).
void kv_shared_mtp_context(RefSeq* s, const flyx_kv_shared_mtp_block& B, int rows);

}  // namespace flyx::backends::cpu_ref
