// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What kind of cache each K/V cache of a session is: in tiers, a ring of slots, a QSA layer's in host memory, the
// paged slots'.  The session's allocation, its checkpoints' size and its method all ask here, so they agree.
#pragma once

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/sparse_kv_plan.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace flyx::cuda {

// The bytes a position's K takes (and its V).
size_t kv_row_bytes(const KvSpec& k);

// Caches in tiers: the target's, one layer's each, of a size two or more share, since the caches of a size share
// stagings on the device (as large as one's host part): a cache alone of its size would save no device memory.  A
// drafter's stays on the device, and so does every cache a drafter's steps read (drafter_read_caches): Gemma 4's
// global caches (head dim 512) beside its assistant, which stage-ahead's copies of a pass's own rows do not serve.
// Without the assistant they are in tiers as any other: the attentions read the staged view (KvBuf::staged) at every
// head dim they take, 512 on the per-head kernel, attention_rows_mma and k_flash_prefill512 (whose windows of keys,
// FlashWindow, op_test checks), and strata attention, which has no kernels of 512 (strata_supported), keeps no copy
// of such a model's caches: auto reads its every position exactly, an explicit strata is refused (check_strata).
bool tiered_cache(const flyx_bmodel* m, const KvSpec& k);

// A QSA layer's cache (KvSpec::sparse): its group and the groups its rows keep, from the attention block that reads it,
// as the planner's spec gives them (paged::qsa_group_keep: grouped_indexer_of_budget).
using QsaShape = paged::QsaGroupKeep;
QsaShape qsa_shape(const flyx_bmodel* m, int kv);

// Whether an attention block reads cache kv through a sliding window (AttnBlock::window: gpt-oss's).  attn_layer
// writes a pass's rows into the window's ring before it attends, in one piece (rel_attn_layer and the drafters'
// contexts write a wide pass's rows in sub-chunks), so a pass takes no more rows than the ring holds past the window,
// or, where a pass ring takes the cache (window_pass_ring_caches), a wider one writes and attends through that.
bool attn_window_ring(const flyx_bmodel* m, int kv);

// Whether that cache goes to host memory (BackendOptions::qsa_host): asked for, or (auto) where the layout puts
// positions in host memory, for a context past the positions below sink.  The layout's device part sets nothing
// else: a QSA layer's device cells are as many at any split (KvBuf::qsa).
bool qsa_hosted(const flyx_bmodel* m, const flyx_seq* s, const QsaShape& q, int dev_pos_override = -1);

// In auto mode (qsa_host != 1), a single-layer target QSA cache covered by paged ObjectTable kv_exact objects
// stays on paged KV slots so UnifiedPlanner places it in Keep::resident or pinned Keep::host_read with demand paging,
// avoiding the legacy upfront full-cap QsaCache host allocation. Explicit qsa_host=1 keeps the legacy QsaCache path.
bool qsa_uses_paged(const flyx_bmodel* m, const flyx_seq* s, int kv_idx, int paged_v);

// The MTP layer's part of the state table's cache i past 8 of option mtp_window's windows (a whole cache of fewer is
// small, and its every position read exactly anyway): its draft steps read its last `window` positions exactly and
// the others through a copy of mtp_copy bits where strata attention is compiled for its heads (`copy`), else its first
// `sink` positions only, at most what the window leaves of the context.  `on` false: no such part (another cache, a
// shorter context, or a layer with a DSA indexer, whose rows read the few positions its selection picks anywhere in the
// context: the whole cache).
struct MtpPart {
  bool on = false, copy = false;
  int window = 0, sink = 0;
};
MtpPart mtp_part(const flyx_bmodel* m, const flyx_seq* s, size_t i);

// The ring of the state table's cache i (KvBuf::swa_ring: a sliding-window layer, the target's or DSpark's, and past 8
// of option mtp_window's windows a DSpark Full layer and the MTP layer, with option mtp_ring): the sink and the window
// its rows read, and its slots, which hold them and one prefill chunk or rollback span (window_ring_slots); 0 slots
// where that is not fewer than the context's positions (a slot a position).  The cache's allocation takes the slots,
// every checkpoint's copy of it (checkpoint_slot_bytes) the sink and the window.
struct SwaRing {
  int slots = 0, sink = 0;
  int64_t window = 0;
};
SwaRing swa_ring_of(const flyx_bmodel* m, const flyx_seq* s, size_t i);
int swa_ring_slots(const flyx_bmodel* m, const flyx_seq* s, size_t i);

// The ring a LIVE quote of the state table's cache i takes from the manifest (bind_kv.h paged_kv_slots: the slots the
// record declares, the layout the walk maps for it), or -1 where swa_ring_slots' own ring stands: an OWNER session (its
// manifests state its own ring, op_sizing::window_ring_slots of its kv_cap, rows_cap and wide_rows: kv_plane_fit.h), a
// sequence that binds no slots (every OFF one and every LIVE build, a capture's too: its ring in its own memory, sized
// by nothing another session published), the MTP layer's cache, a drafter's.  Only a target sliding-window cache of one
// layer.  alloc_state's allocation and checkpoint_slot_bytes' copy of it both read it here, so they take one count.
int64_t live_manifest_ring(const flyx_bmodel* m, const flyx_seq* s, size_t i, int visit);

// The execution visit of each target K/V cache across the target's mixer blocks (RelAttn, Attn, GDN; a drafter's
// are no visit): ModelTreeBuilder's {OwnerKind::visit, v}, even on hybrid GDN+Attention architectures (Qwen3.5/3.8);
// -1 for a drafter's cache or one no block writes.  A block reading another's K/V (kv_shared: Gemma 4's E2B / E4B)
// is a visit that holds none: `readers` names it under the cache it reads.
struct TargetKvVisits {
  std::vector<int> owner;                 // per cache: the visit that writes it
  std::vector<std::vector<int>> readers;  // per cache: the visits that read it and hold none
  int of(size_t kv, int otherwise) const { return owner[kv] >= 0 ? owner[kv] : otherwise; }
};
TargetKvVisits target_kv_visits(const flyx_bmodel* m);

// By block: whether a drafter binds it (runtime/state.cpp).
std::vector<char> drafter_owned_blocks(const flyx_bmodel* m);

// A checkpoint's slot in host memory (runtime/state.cpp).
size_t checkpoint_slot_bytes(const flyx_bmodel* m, const flyx_seq* s);

// The state the model's table declares, for positions [0, s->cap): allocated, or counted where s->dry
// (runtime/session_state.cpp).
void alloc_state(const flyx_bmodel* m, flyx_seq* s);

}  // namespace flyx::cuda
