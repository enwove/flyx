// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Class 2 (K/V planes and the ShortConv recurrent window) paged binding: find a visit's plane objects
// in the ObjectTable and hand their fixed device VAs to the sequence allocator, and fill decode's
// resident pins from the host write-backs. The executor makes no decisions here: the walk's lists map
// and copy these ranges, and this binding only names where the kernels' pointers live.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "backends/cuda/runtime/paged/paged_home.h"

struct flyx_bmodel;
struct flyx_seq;

namespace flyx::cuda::paged {

// ---- Where a paged K/V plane or ShortConv window range lives between passes: paged_home.h's rules, on the table ----

// Where the object `tid`'s range [offset, offset + bytes) lives now.  The caller holds residency_mu shared, outside a
// pass.
PagedHome paged_range_home(const flyx_bmodel* m, int tid, size_t offset, size_t bytes);

// One copy between `host` (any host memory) and the object's range, on the runtime's lanes ordered on `stream` as if
// issued there (TransferLanes::issue): a save reads its home (throws
// std::logic_error when none: the caller refuses first, paged_range_home), a restore writes paged_load_targets (host
// backing ensured, the range added to host_valid).
void paged_move(const flyx_bmodel* m, int tid, size_t offset, void* host, size_t bytes, bool save, cudaStream_t stream);

// Host backing for a restore's host target, before any byte of the restore moves (it may refuse, throwing, for want of
// host pages: nothing written then).  The object's own backing, from the table's pools (what a streamed pass's
// write-back takes for it), never a buffer of its own.
void paged_ensure_host(const flyx_bmodel* m, int tid, size_t offset, size_t bytes);

// A recurrent window restored into host memory while unmapped: the pass after it pulls the whole window, so every part of
// [lo, hi) no write-back committed is the zero state (the other round slots, which nothing reads before a round writes
// them) and the window is host-valid.  Host backing ensured; a CPU memset of uncovered ranges only (no stream writes
// them: a range is valid from its copy's enqueue on).
void paged_fill_host_window(const flyx_bmodel* m, int tid, size_t lo, size_t hi);

// A reset recurrent window: its committed host copy in [lo, hi) becomes the zero state too, so no checkpoint, pull or
// publish replays an earlier sequence's (or position's) history.  No backing made, validity unchanged.  The caller has
// synchronized the session's stream (nothing in flight reads or writes those host bytes).
void paged_zero_host_valid(const flyx_bmodel* m, int tid, size_t lo, size_t hi);

// Whether a rewind may fold the ShortConv window `win` (win_bytes, every round slot; its recurrent_state object `tid`)
// in its committed host copy: no device page behind any byte of it (a pool slot, an arena binding or one mapped granule
// would hold its value: paged_home.h, device first), not read from host by the kernels (host_read: the kernel folds it
// there), `win` the object's fixed VA (the window's offsets the object's), and the whole window host-valid (a pass's or
// a publish's later read of the window takes all of it, and the fold reads its input slot there).  What an OWNER's
// window is after a plan published for another session kept its state (load_plan's write-back).  Reads table state
// only.  The caller holds residency_mu shared, outside a pass.
bool paged_window_host_foldable(const flyx_bmodel* m, int tid, const void* win, size_t win_bytes);

// k_shortconv_fold's copy (kernels/shortconv.cu) on a window paged_window_host_foldable accepted, byte for byte in its
// host copy: out_slot's hist = conv - 1 rows are in_slot's rows [min(rows, hist), hist) followed by the last
// min(rows, hist) of the round's `rows` replay rows (`replay`: the round's replay slot, the sequence's own device
// memory, `channels` floats a row).  slot_floats: floats a round slot (w_stride).  Enqueued on `stream` (a host-to-host
// and a device-to-host copy, no other memory), after the stream's writes of the replay rows; the caller synchronizes
// it before any other reader of the host copy.  host_valid is left as it is: the window was wholly valid and stays so.
// Throws std::logic_error on arguments the window cannot hold (nothing enqueued).
void paged_fold_host_window(const flyx_bmodel* m, int tid, size_t slot_floats, int in_slot, int out_slot, int channels,
                            int conv, int rows, const float* replay, cudaStream_t stream);

// True when ObjectTable holds both K and V ObjectClass::kv_exact objects for `visit`.
bool has_paged_kv_visit(const flyx_bmodel* m, int visit);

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
// own_layout (an OWNER session, ABI 113): `positions` are the session's own slots (its kv_cap, or its ring), the layout
// every manifest of its requests states; bound when the objects' VA holds them, whatever the record declares now (the
// load's reservation, a plan published without a session).  Its passes and rounds then refuse a live record laying the
// planes out otherwise (rebind_step_kv_pointers, sync_paged_kv_pointers): no kernel addresses them under another
// layout.
PagedKvPlanes paged_kv_planes(const flyx_bmodel* m, int visit, int64_t positions, size_t plane_row, bool fp8,
                              size_t scale_row, bool ring, bool own_layout = false, uint64_t session_id = 0);

// A drafter cache's K and V plane objects (FLYX_RES_OWNER_DRAFTER, owner index its drafter ordinal `drafter`, parts
// core/interfaces/drafter_kv.h drafter_kv_part), bound in an OWNER session's own layout: `slots` its layers' positions
// all together (layers x positions, layer l's data from slot l x positions, and when `scaled` layer l's scales from
// slots x plane_row + l x positions x scale_row).  Unbound where the manifest declares none; throws where their VA
// cannot hold the cache (kv_plane_fit.h fit_kv_planes_own).
PagedKvPlanes paged_drafter_kv_planes(const flyx_bmodel* m, int drafter, int64_t slots, size_t plane_row, bool scaled,
                                      size_t scale_row, uint64_t session_id);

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

// Look up a visit's packed ObjectClass::kv_draft object and bind the sequence's own 256-byte-aligned sub-plane layout
// [kq][vq][kqs][vqs], op_sizing::kv_draft_layout(cap, nkv, hd, bits), to it. Throws when the object cannot hold that
// layout: VA short of it, bytes that are no layout of this shape, or a layout of fewer positions (kv_draft_fit.h; one
// of more positions binds, the offsets still cap's). Leaves device pointers unbound (0 bytes) until
// sync_paged_kv_pointers activates them under an Indexed decode plan.
// own_layout (an OWNER session): bound when the VA holds cap's layout, the record's bytes unread; its activation refuses
// a live record whose whole hold does not contain it (kv_draft_fit.h fit_kv_draft_own, kv_draft_live).
PagedKvDraft paged_kv_draft(const flyx_bmodel* m, int visit, int64_t cap, int nkv, int hd, int bits = 2,
                            bool own_layout = false, uint64_t session_id = 0);

// The visit's ShortConv window VA (win_bytes the backend's win allocation takes), or nullptr when the
// visit is not covered. Throws on a size disagreement, as above. When out_id is non-null, writes the table id.
uint8_t* paged_recurrent_win(const flyx_bmodel* m, int visit, size_t win_bytes, int* out_id = nullptr, uint64_t session_id = 0);

// Rebind one visit's paged K/V and ShortConv pointers on `s` to their current addresses in ObjectTable (streaming
// arena offset during streamed prefill, fixed VA when resident). Called from PagedPassScope::begin_step.  An OWNER
// session's own-layout planes (and an activated copy) throw when the live record lays them out otherwise.
void rebind_step_kv_pointers(const flyx_bmodel* m, flyx_seq* s, int visit);

// The same for the drafter caches bound to their drafter's planes (KvBuf::paged_drafter): called from
// PagedPassScope::begin_step at a drafter's context and round steps.
void rebind_step_drafter_kv_pointers(const flyx_bmodel* m, flyx_seq* s);

// Restore every paged K/V and ShortConv pointer on `s` back to its resident/fixed VA in ObjectTable at pass exit
// (for decode, checkpoints, reset, and direct calibration).
void restore_fixed_kv_pointers(const flyx_bmodel* m, flyx_seq* s);

// Synchronize every paged K/V, KV draft, and ShortConv pointer on `s` to its live ObjectTable base address
// (shared phase pool offset when decode-pool-resident, fixed VA when session-resident, or pinned host_ptr when
// Keep::host_read; an OWNER session's own-layout planes and copies the live plan activates throw when it lays them out
// otherwise). When `materialize_draft` is true and any paged kv_draft is active, lazily allocates standalone
// s->strata scratch and materializes [paged_draft_valid_pos, s->position) from exact K/V on s->st.
void sync_paged_kv_pointers(const flyx_bmodel* m, flyx_seq* s, bool materialize_draft = false, int want_rows = 0);

// Whether [ptr, ptr+bytes) is currently mapped in its object (a direct hold or a resident pin), so a
// reset may zero it in place; unmapped ranges are zeroed by the next pass's allocate binding instead.
bool paged_range_mapped(const flyx_bmodel* m, const uint8_t* ptr, size_t bytes);

// Whether [ptr, ptr+bytes) lies in a paged object's device VA (its fixed VA or its shared pool slot) without device
// pages behind all of it: a copy through it would address unmapped VA (an OWNER session before its own plan is
// published, or a plan that keeps its planes off the device).  False for a pointer outside every object (its own
// memory, host memory, a host_read object's host pages) and for zero bytes.  The caller holds residency_mu shared.
bool paged_range_unmapped(const flyx_bmodel* m, const uint8_t* ptr, size_t bytes);

// Whether a round of `s` may go out under the live plan: every paged K/V plane (data and fp8 scales, its slots: its ring
// or its cap), packed copy and ShortConv window the round's kernels address through sync_paged_kv_pointers is device
// pages (a resident pin, a pool slot, a direct hold) or host reads, and no own-layout plane or copy the plan activates
// is laid out otherwise (what sync_paged_kv_pointers would throw on, after its first sequence's side effects).  A plane
// the plan neither maps nor reads from host (an OWNER's planes under a plan published for another session) is refused
// with *why naming it, where the round would address unmapped VA (cudaErrorIllegalAddress, the context lost).
// Reads table state only: no stream work, no synchronization, nothing changed but the sequence's remembered epoch
// and backed position (a positive answer is kept per PagedRuntime::backing_epoch and active_end <= paged_backed_pos,
// so a launch pays two comparisons once its plan is checked).
// Never throws.  The caller holds residency_mu shared.
bool paged_round_backed(const flyx_bmodel* m, flyx_seq* s, std::string* why, int rows = 1) noexcept;

// Demand-page active granules for [0, active_end) on any resident or host_read paged K/V / draft / ShortConv objects
// owned by `s`. O(1) lock-free no-op when already backed for `active_end` under the current backing_epoch.
// Returns true if any new device or host granules were mapped.
bool ensure_active_paged_kv(const flyx_bmodel* m, flyx_seq* s, int64_t active_end, cudaStream_t stream,
                            bool lock_prefill = false);

// Maps device pages for the first `positions` positions of the K/V planes of a sequence no plan was published for yet:
// the first plan of its own finds them held, and a snapshot loaded before it goes there rather than to host memory.  At
// most about `granules` a call; true while more are to be mapped.
bool commit_paged_kv(const flyx_bmodel* m, const flyx_seq* s, int64_t positions, size_t granules);

// After the caller has synchronized every GPU stream touching `s` (reset, rewind, restore, seq_free), unmap any
// resident or host tail granules strictly past `max(active_pos, 1)` slots (preserving granule 0 on active objects).
bool trim_paged_kv_tail(const flyx_bmodel* m, flyx_seq* s, int64_t active_pos);

// Map (and hold) the active ranges [0, active_end) a bound sequence's caches touch, for a pass that runs without a
// matching published plan (load calibration's scratch sequence: its prefill passes and rounds run directly on
// the fixed VAs). Ranges grow on demand and stay held until the next load_plan releases them; a recurrent window is
// zeroed when first mapped. Returns true when any range is held.
bool ensure_direct_kv_mapped(const flyx_bmodel* m, const flyx_seq* s, cudaStream_t stream, int64_t active_end = -1);

// Called after every load_plan (class_bindings.h). A decode plan (phase 1) pins the visit K/V planes
// and ShortConv windows resident whole; this fills the pinned ranges from the host ranges the prefill
// write-backs committed, so the rounds read the prompt's K/V. No-op when nothing of this class is
// pinned (load and prefill publishes). The copies go on the runtime's critical lane; with `copies_pending`, they are
// left in flight (*copies_pending: any were) so the caller can overlap them with bind_paged_weights and synchronize
// the lane afterward, else they landed on return.
void bind_paged_kv(const flyx_bmodel* m, bool* copies_pending = nullptr);

}  // namespace flyx::cuda::paged
