// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Class 2 (K/V planes and the ShortConv recurrent window) paged binding: find a visit's plane objects
// in the ObjectTable and hand their fixed device VAs to the sequence allocator, and fill decode's
// resident pins from the host write-backs. The executor makes no decisions here: the walk's lists map
// and copy these ranges, and this binding only names where the kernels' pointers live.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

struct flyx_bmodel;
struct flyx_seq;

namespace flyx::cuda::paged {

// The visit's K/V object slot count (logical bytes / bytes a slot), or -1 when the visit is not
// covered. A window cache's ring is sized by this count, not by the backend's sequence-width
// formula: the manifest's ring is the layout the walk maps, so the kernels' slot_of must walk it
// (the backend formula varies with the widest permanent plan lowered before sequence creation).
int64_t paged_kv_slots(const flyx_bmodel* m, int visit, size_t plane_row, bool fp8, size_t scale_row);

struct PagedKvPlanes {
  uint8_t* k = nullptr;
  uint8_t* v = nullptr;
  float* ks = nullptr;
  float* vs = nullptr;
  int k_id = -1;
  int v_id = -1;
  size_t k_scale_off = 0;
  size_t v_scale_off = 0;
  bool bound = false;  // the visit's planes are ObjectTable objects (false: the old per-visit allocation)
};

// The visit's K/V plane VAs for `positions` slots of `plane_row` bytes (and `scale_row` per slot when
// fp8). Unbound (bound=false) when the model published no K/V objects for the visit. Throws when the
// objects exist but cannot hold the cache the sequence sized (a ring whose slots disagree with the
// manifest is a loud refusal at sequence creation, never a fault inside a kernel).
PagedKvPlanes paged_kv_planes(const flyx_bmodel* m, int visit, int64_t positions, size_t plane_row, bool fp8,
                              size_t scale_row, bool ring);

struct PagedKvDraft {
  int id = -1;
  int words = 0;
  size_t vq_off = 0;
  size_t kqs_off = 0;
  size_t vqs_off = 0;
  bool bound = false;
};

// True when ObjectTable holds at least one ObjectClass::kv_draft object (e.g. Inkling-2 Strata 2-bit indexer).
bool has_paged_kv_draft(const flyx_bmodel* m);

// Look up a visit's packed ObjectClass::kv_draft object and validate its 256-byte-aligned sub-plane layout
// [kq][vq][kqs][vqs] against op_sizing::kv_draft_layout(cap, nkv, hd, bits). Leaves device pointers unbound (0 bytes)
// until sync_paged_kv_pointers activates them under an Indexed decode plan.
PagedKvDraft paged_kv_draft(const flyx_bmodel* m, int visit, int64_t cap, int nkv, int hd, int bits = 2);

// The visit's ShortConv window VA (win_bytes the backend's win allocation takes), or nullptr when the
// visit is not covered. Throws on a size disagreement, as above. When out_id is non-null, writes the table id.
uint8_t* paged_recurrent_win(const flyx_bmodel* m, int visit, size_t win_bytes, int* out_id = nullptr);

// Rebind one visit's paged K/V and ShortConv pointers on `s` to their current addresses in ObjectTable (streaming
// arena offset during streamed prefill, fixed VA when resident). Called from PagedPassScope::begin_step.
void rebind_step_kv_pointers(const flyx_bmodel* m, flyx_seq* s, int visit);

// Restore every paged K/V and ShortConv pointer on `s` back to its resident/fixed VA in ObjectTable at pass exit
// (for decode, checkpoints, reset, and direct calibration).
void restore_fixed_kv_pointers(const flyx_bmodel* m, flyx_seq* s);

// Synchronize every paged K/V, KV draft, and ShortConv pointer on `s` to its live ObjectTable base address
// (shared phase pool offset when decode-pool-resident, fixed VA when session-resident, or pinned host_ptr when
// Keep::host_read). When `materialize_draft` is true and any paged kv_draft is active, lazily allocates standalone
// s->strata scratch and materializes [paged_draft_valid_pos, s->position) from exact K/V on s->st.
void sync_paged_kv_pointers(const flyx_bmodel* m, flyx_seq* s, bool materialize_draft = false, int want_rows = 0);

// Whether [ptr, ptr+bytes) is currently mapped in its object (a direct hold or a resident pin), so a
// reset may zero it in place; unmapped ranges are zeroed by the next pass's allocate binding instead.
bool paged_range_mapped(const flyx_bmodel* m, const uint8_t* ptr, size_t bytes);

// Map (and hold) the ranges a bound sequence's caches touch, for a pass that runs without a matching
// published plan (load calibration's scratch sequence: its prefill passes and rounds run directly on
// the fixed VAs). Ranges grow to the sequence's cache sizes and stay held until the next load_plan
// releases them; a recurrent window is zeroed when first mapped. Returns true when any range is held.
bool ensure_direct_kv_mapped(const flyx_bmodel* m, const flyx_seq* s, cudaStream_t stream);

// Called after every load_plan (class_bindings.h). A decode plan (phase 1) pins the visit K/V planes
// and ShortConv windows resident whole; this fills the pinned ranges from the host ranges the prefill
// write-backs committed, so the rounds read the prompt's K/V. No-op when nothing of this class is
// pinned (load and prefill publishes). When async_stream is non-null, enqueues on *async_stream without
// synchronizing so the caller can overlap it with bind_paged_weights and synchronize afterward.
void bind_paged_kv(const flyx_bmodel* m, cudaStream_t* async_stream = nullptr);

}  // namespace flyx::cuda::paged
