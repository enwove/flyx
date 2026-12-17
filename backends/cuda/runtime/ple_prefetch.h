// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include "backends/common/packed_rows.h"
#include "flyx/backend_abi.h"

struct flyx_seq;
struct flyx_bmodel;
struct flyx_plan;

namespace flyx::cuda {

struct Pass;
struct PleBlock;

// Rows a PLE staging slot holds: a prefill pass's rows go to the device this many at a time through a session's two
// slots, the host gathering one while the other copies and decodes; a round's rows fit in the first slot.  Heuristic:
// 512 rows of a 16-head, 72-byte-row table are 576 KiB a slot, a copy long enough to hide its launch, small enough
// that two slots on the host and two on the device stay a fixed few MiB a session.
constexpr int kPleStageRows = 512;
// The most rows a round fetches: its own rows, a wide round's included.
constexpr int kPleRoundRows = FLYX_MAX_WIDE_ROWS;
static_assert(kPleRoundRows <= kPleStageRows, "a round's rows stage in the first slot");

// The rows of the PLE blocks whose n-gram table is off the device (PleBlock::store: host memory or the model file), for
// one session (flyx_seq::ple_prefetch).  Every buffer it stages through is the session's (flyx_seq::alloc and
// host_alloc, priced by seq_size's dry build), made once at the session's start.
//
// A prefill pass (begin_prefill .. end_prefill, around the pass) hashes its rows on the host before any of its work,
// from the tokens and the n-gram history the caller gives (flyx_prefill_input::prev_tokens), and reads each distinct
// table row the whole pass needs once, in one batch, while the embedding and the layers before the PLE block run.  A
// layer-major pass's batch is read sub-pass by sub-pass (PackedRows::issue: a row in the first sub-pass
// that uses it): at the block, a sub-pass waits only for the rows of the sub-passes up to its own, the later ones'
// still read beside it.  At the block (materialize), the pass's or a layer-major sub-pass's rows are gathered on the
// host from those distinct rows into the staging slots and copied and decoded on the pass's stream: no host function
// on the stream, no read after the pass starts.  A pass whose history the host does not have (a position past 0
// without prev_tokens) or that began no fetch (a probe) hashes on the device and reads its rows at the block, waiting
// for them there.
//
// A round (begin_round at the embedding, materialize_round at the block, end_pass at the pass's end) hashes its rows on
// the device and reads them on a side stream through host functions, a capture of the round included: the read runs
// beside the layers before the block, the round's stream waits for the rows only at the block.
//
// An adaptive round's graph (adaptive_graph.cpp), whose device picks the rows it verifies, reads them in its root, not
// in a verify branch (a conditional body holds no host function): after its drafting and stop decision, hash_widest
// hashes the widest branch's rows; fetch_decided, a branch of the root beside the target's nodes before the first PLE
// block, copies the ids to the host, reads the decided branch's rows there and copies them to the device; that
// branch's PLE blocks decode them (decode_preloaded).
//
// Completion rules (the same as HostTransferEngine's staging): a read-ahead batch is handed to a pass only when its
// range, tokens and n-gram history match the pass's (matches_range), and a pass waits only for the slices its rows lie
// in; a batch dropped (a changed prompt, end_prefill, a new session) first waits for its reads in flight; a batch
// whose read failed is dropped at once, never handed to a later pass or request; a staging slot's host side is
// written again only after every DMA that read it has completed (slot.copied for a pass's copies, the side stream for
// a round's).
class PlePrefetcher {
 public:
  PlePrefetcher() = default;
  ~PlePrefetcher() { release(); }
  PlePrefetcher(const PlePrefetcher&) = delete;
  PlePrefetcher& operator=(const PlePrefetcher&) = delete;

  // A lane for each PLE block of m whose table is off the device; nothing for a model with none.  `failed`: the
  // session's latch a failed read sets (flyx_seq::ple_failed).  Once a session: a later call does nothing.
  void allocate(flyx_seq* s, const flyx_bmodel* m, std::atomic<bool>* failed);
  // Waits for the side stream and every read in flight, then gives back the events and the stream (the session's
  // buffers are its own to free, after this).
  void release() noexcept;
  bool empty() const { return lanes_.empty(); }
  cudaStream_t side() const { return side_; }
  // Waits for the side stream and drops what its reads left (the session's stream is idle: sync_stream).
  void synchronize();

  // Early prefill prefetch (ABI 125): hashes and issues off-device table reads for [pos0, pos0 + n) in 2048-row
  // slices (single slice for n <= 2048) before prefill planning and enter_prefill.  When an earlier prefetch already
  // covers a prefix of [pos0, pos0 + n), that prefix stays in flight and only the remaining tail is queued into a
  // second lookahead slot so multi-pass prompts overlap SSD reads with GPU compute across pass boundaries.
  // begin_prefill reuses matching batches with zero re-hash or re-read.  Best-effort: never throws.
  void prefetch_prompt(const flyx_bmodel* m, int32_t pos0, const int32_t* tokens, int32_t n,
                       const int32_t* prev_tokens, int32_t n_prev) noexcept;

  // ---- The offer a read-ahead makes a consumer (MEMORY_SCHEDULE.md §3: offer(rows_key, positions, io_completion,
  // host_lease)) ----
  // Which rows a read holds: the table (a lane's block), the read (a generation stamped when it was issued: a later
  // read of the same positions is another) and the input it hashed (its tokens and n-gram history, FNV-1a).  Matching
  // still compares the positions, tokens and history themselves (matches_range): the key names, it proves nothing.
  struct RowsKey {
    int block = -1;
    uint64_t generation = 0;
    uint64_t content = 0;
    bool operator==(const RowsKey&) const = default;
  };
  // A covering read's completion as the host knows it without waiting: none (no read), reading (issued, not every
  // slice yet waited for), complete (every slice waited for, rows on the host), failed (the session's latch is set).
  enum class IoStatus : uint8_t { none = 0, reading = 1, complete = 2, failed = 3 };
  // How much of a range a read-ahead covers: none of it, a prefix (the consumer reads the rest), or all of it.
  enum class Cover : uint8_t { miss = 0, prefix = 1, full = 2 };
  // What the read-ahead offers a prefill range [pos0, pos0 + rows): the rows [pos0, pos0 + covered) it holds (all of
  // them for full, a prefix for prefix, none for a miss), their completion, and the host bytes their reads hold
  // (host_lease_bytes: the lease goes with the rows, never a bare pointer; a dropped offer still waits for its reads
  // in flight before those bytes are given back: PassRows::reset).  Over several lanes: the least cover and the
  // furthest-behind completion of any lane, their leases summed, the first lane's key.
  struct Offer {
    RowsKey key;
    Cover cover = Cover::miss;
    IoStatus io = IoStatus::none;
    int32_t pos0 = 0, rows = 0, covered = 0;
    size_t host_lease_bytes = 0;
  };
  // The offer for a prefill of n rows at pos0 (tokens, prev_tokens as begin_prefill takes them), without changing
  // anything: a lookahead read not yet promoted counts where it continues the current one.  Never throws.
  Offer offer(const flyx_bmodel* m, int32_t pos0, const int32_t* tokens, int32_t n, const int32_t* prev_tokens,
              int32_t n_prev) const noexcept;
  // The host bytes every read the prefetcher holds takes (a pass's and its lookahead's, every lane).
  size_t host_lease_bytes() const noexcept;
  // A prefill pass of n rows at pos0: tokens[0 .. n), prev_tokens the n_prev tokens right before pos0 (the last at
  // pos0 - 1; may be null).  A lane whose rows the host cannot hash (pos0 > 0 with fewer than its n-gram history) is
  // left to materialize's device hash.  sub_bounds: a layer-major pass's sub-passes, n_subs + 1 row offsets from 0 to n
  // (layer_major_boundaries), its rows then read sub-pass by sub-pass; null (or bounds that are not) reads them as one.
  // Where the reads are cut changes only when a sub-pass waits for its rows, never which rows it gets.
  // Returns the offer it took (offer(), before any read it issued itself): what the read-ahead gave the pass.
  Offer begin_prefill(const flyx_bmodel* m, int32_t pos0, const int32_t* tokens, int32_t n, const int32_t* prev_tokens,
                      int32_t n_prev, const int* sub_bounds = nullptr, int n_subs = 0);
  // The PLE rows of a prefill pass or sub-pass (ps.rows at the session's position) into ps.v.b.ple_embed.  A failed
  // read sets the session's latch and leaves the rows as they were: the pass's caller reports it.
  void materialize(const Pass& ps, const PleBlock& b);
  // Keeps any early-prefetched tail past `next_pos` alive for the next prefill pass of the same prompt (promoting a
  // lookahead batch if the current batch ended at or before `next_pos`), releasing everything else.  Never throws.
  void finish_prefill_pass(int32_t next_pos) noexcept;
  // Waits for any prefill read still in flight and gives back the pass's host memory.  Never throws.
  void end_prefill() noexcept;

  // A round's reads, from its embedding on (its rows' tokens built), of every lane.
  void begin_round(const Pass& ps);
  // The round's rows of block b into ps.v.b.ple_embed (begun here where begin_round did not).
  void materialize_round(const Pass& ps, const PleBlock& b);
  // The round's stream waits for every read the pass began and did not use (a capture must end joined).
  void end_pass(const Pass& ps);

  // An adaptive round's graph: pre-hashes row 0 (P->anchor, already known before drafting) and issues its off-device
  // table read asynchronously on st so row 0's I/O overlaps the drafting branch; fetch_decided collects it alongside
  // rows 1 .. decided - 1.
  void prefetch_anchor(const Pass& ps, cudaStream_t st);
  // An adaptive round's graph: the ids of its first `rows` rows (ps.v.b.tokens built) of every lane, on ps.v.L.st.
  void hash_widest(const Pass& ps, int rows);
  // Queued on st, in a capture of the round graph's root: the decided branch (*bucket_dev, an index of p's
  // checkpoints, as stop_decide wrote it) and the ids of `rows` rows (or rows 1..rows-1 when anchor_prefetched) to the
  // host, the branch's checkpoint + 1 rows of every lane read there into its first slot (a host function), and `rows`
  // rows of the slot to the device.  A read that fails sets the session's latch and leaves the slot as it was.
  void fetch_decided(const flyx_plan* p, const int32_t* bucket_dev, int rows, cudaStream_t st,
                     bool anchor_prefetched = false);
  // The rows fetch_decided read for block b into ps.v.b.ple_embed (ps.rows of them): kernels only.
  void decode_preloaded(const Pass& ps, const PleBlock& b);

  // What the read-ahead did for the passes since the last reset_stats (a session's; read on its thread).
  struct Stats {
    uint64_t early_issued = 0;        // lane ranges read ahead of planning (prefetch_prompt)
    uint64_t early_full_hits = 0;     // lane passes served wholly by rows already read ahead
    uint64_t early_tail_issues = 0;   // lane passes that kept a read-ahead prefix and read only their tail
    uint64_t misses = 0;              // lane passes that read their rows anew (range, tokens or history changed)
    uint64_t dropped_failed = 0;      // batches dropped after a failed read
    uint64_t consumer_waits = 0;      // slice waits by the PLE block (each slice is waited for once)
    uint64_t consumer_wait_ns = 0;
    uint64_t offered_rows = 0;        // lane rows passes took from read-ahead offers (begin_prefill)
    uint64_t offered_lease_bytes = 0; // the host bytes those offers' reads held when taken
  };
  const Stats& stats() const noexcept { return stats_; }
  void reset_stats() noexcept { stats_ = {}; }

  // A round's read for a host function on the side stream (a capture keeps its address): `count` ids into `packed`.
  struct Op {
    backends::PackedRows* store = nullptr;
    const int32_t* ids = nullptr;
    uint8_t* packed = nullptr;
    size_t count = 0;
    backends::PackedRows::AsyncBatch* pending = nullptr;
    std::atomic<bool>* failed = nullptr;
  };
  // fetch_decided's host function (a captured graph keeps its address): the rows of the branch *bucket decided, by
  // rows[*bucket] rows of `heads` ids each, from `ids` into `packed`.  When `pending` is non-null, row 0 was already
  // issued asynchronously into `packed[0 .. heads * stride)` by prefetch_anchor(), so only rows 1..rows[*bucket]-1 are
  // issued here before collecting both batches.
  struct DecidedOp {
    backends::PackedRows* store = nullptr;
    const int32_t* ids = nullptr;
    uint8_t* packed = nullptr;
    size_t heads = 0;
    size_t stride = 0;
    const int32_t* bucket = nullptr;
    std::vector<int32_t> rows;
    backends::PackedRows::AsyncBatch* pending = nullptr;
    std::atomic<bool>* failed = nullptr;
  };

 private:
  struct Slot {
    uint8_t* host = nullptr;    // kPleStageRows rows of packed rows, page-locked
    uint8_t* device = nullptr;  // the same on the device
    cudaEvent_t copied = nullptr;  // the copy from `host` has been made (the host may write it again)
  };
  // A pass keeps its packed rows and slot mapping. Read order and per-row deadlines die at issue time.
  struct PassRows {
    bool active = false;
    bool early_prefetched = false;
    int32_t pos0 = 0, rows = 0;
    uint64_t generation = 0;  // stamped at issue (RowsKey)
    uint64_t content = 0;     // the hashed input's digest, early reads only (RowsKey)
    std::vector<int32_t> prefetched_tokens;  // tokens [pos0, pos0 + rows) hashed by prefetch_prompt
    std::vector<int32_t> prefetched_prev;    // last min(pos0, ngram - 1) preceding tokens hashed by prefetch_prompt
    std::vector<int32_t> local_ids;
    std::vector<int64_t> slice_ends;  // the position each slice ends at
    size_t collected = 0;             // slices waited for (collect_slices), from the first
    std::vector<uint8_t> unique;
    // After `unique`, so that it is destroyed first: dropping a batch waits for its reads in flight into `unique`.
    backends::PackedRows::AsyncBatch batch;
    int64_t end_pos() const noexcept { return int64_t(pos0) + int64_t(rows); }
    bool has_storage() const noexcept { return active || batch.pending() || !unique.empty(); }
    void reset() noexcept;
    void move_from(PassRows& src) noexcept;
  };
  struct Lane {
    int block = -1;  // flyx_bmodel::blocks index
    int state = -1;  // the block's sconv state, which names it
    backends::PackedRows* store = nullptr;
    int heads = 0;
    size_t stride = 0;
    Slot slots[2];
    int32_t* round_ids = nullptr;      // kPleRoundRows rows of ids, page-locked: the round's, copied from the device
    int32_t* round_ids_dev = nullptr;  // the round's ids as the device hashes them
    cudaEvent_t ready = nullptr;       // recorded on the side stream after the round's rows are on the device
    backends::PackedRows::AsyncBatch pending;  // the round's read, issued and collected by host functions
    std::vector<Op> ops;               // ops[R]: a round of R rows
    bool round_open = false;
    int round_rows = 0;
    PassRows pass;
    PassRows next;  // lookahead tail past pass.end_pos() for multi-pass prefill overlap
  };
  Lane& lane_of(const PleBlock& b);
  void issue_round(const Pass& ps, Lane& lane, const PleBlock& b);
  void close_round(Lane& lane, cudaStream_t st);
  bool fetch_on_device(const Pass& ps, Lane& lane, const PleBlock& b);
  // ids (rows rows at pos0) compacted by the slices that end at the rows `ends` gives (n_ends of them, the last
  // `rows`; one slice where none), and their read issued into `dst`.
  static void issue_into(Lane& lane, PassRows& dst, const std::vector<int32_t>& ids, int32_t pos0, int32_t rows,
                         const int* ends, int n_ends);
  static bool matches_range(const PassRows& p, int32_t history, int32_t pos0, const int32_t* tokens, int32_t n,
                            const int32_t* prev_tokens, int32_t given) noexcept;
  // One lane's offer for [pos0, pos0 + n) (history: the n-gram history its rows need, given: what the caller gave):
  // `pass` alone, or `pass`'s prefix continued by `next` (contiguous), or `pass`'s prefix only.  Changes nothing.
  Offer lane_offer(const Lane& lane, int32_t history, int32_t ngram, int32_t pos0, const int32_t* tokens, int32_t n,
                   const int32_t* prev_tokens, int32_t given) const noexcept;
  IoStatus io_of(const PassRows& p) const noexcept;
  // Folds one lane's offer into `all` (first: the first lane's): the least cover and covered rows, the furthest-behind
  // completion, the leases summed, the first lane's key.
  static void merge_offer(Offer& all, const Offer& o, bool first) noexcept;
  // Promotes `next` to `pass` where `pass` no longer reaches pos0 and `next` does.
  static void promote_next(Lane& lane, int32_t pos0) noexcept;
  // Waits for the slices of `p` up to the one row end - 1 lies in. False (the session's latch set, `p` dropped so no
  // later pass can take its rows) when a read failed.
  bool ensure_collected(Lane& lane, PassRows& p, int64_t end) noexcept;
  // Before the host writes a staging slot for a pass: the side stream's round copies (which read slot 0) are done.
  void wait_side_idle();
  void stream_segment(const Pass& ps, Lane& lane, const PleBlock& b, PassRows& seg, int32_t pos, int count,
                      int dst_row_off, int& slot_cursor);

  std::vector<std::unique_ptr<Lane>> lanes_;  // stable addresses: the ops point into them
  // fetch_decided's ops, one a lane and checkpoint list (a recapture finds its own): the graphs captured with them keep
  // their addresses, so they stay until release.
  std::deque<DecidedOp> decided_ops_;
  int32_t* decided_bucket_ = nullptr;  // page-locked: the decided branch, copied from the device
  flyx_seq* s_ = nullptr;
  std::atomic<bool>* failed_ = nullptr;
  bool allocated_ = false;
  cudaStream_t side_ = nullptr;
  cudaEvent_t fork_ = nullptr, join_ = nullptr;
  bool side_queued_ = false;  // round work queued directly on side_ since it was last drained
  Stats stats_;
  uint64_t generation_ = 0;   // the last read's RowsKey::generation
  std::vector<int32_t> ids_;  // a pass's ids on the host (n * heads), reused
};

}  // namespace flyx::cuda
