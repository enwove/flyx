// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "backends/common/packed_rows.h"
#include "backends/cuda/kernels/launchers/hyper_connection.cuh"
#include "core/interfaces/prefetch_offer.h"
#include "flyx/backend_abi.h"

struct flyx_seq;
struct flyx_bmodel;
struct flyx_plan;

namespace flyx::cuda {

struct Pass;
struct PleBlock;

// Rows a PLE staging slot holds: a prefill pass's rows go to the device this many at a time through a session's two
// slots, the host gathering one while the other copies and decodes.  Heuristic: 512 rows of a 16-head, 72-byte-row
// table are 576 KiB a slot, a copy long enough to hide its launch, small enough that two slots on the host and two on
// the device stay a fixed few MiB a session.
constexpr int kPleStageRows = 512;
// The most rows a round fetches: its own rows, a wide round's included.
constexpr int kPleRoundRows = FLYX_MAX_WIDE_ROWS;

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
// the device; a thread of the prefetcher's reads them, beside the layers before the block, and the round's stream waits
// for them only at the block.  The two sides talk through words in page-locked memory (PleHandover), in a capture as
// outside one and in a conditional body of an adaptive round's graph as in any: no host function, whose way through the
// driver costs Windows more than the reads.  Row 0's token is there before the round drafts (ask_anchor): its read
// goes out first.  The rows' few KiB are decoded where the reader put them, in page-locked memory: a copy each way would
// cost the round two more waits of the host and the device for one another than its bytes take.
//
// Completion rules (the same as HostTransferEngine's staging): a read-ahead batch is handed to a pass only when its
// range, tokens and n-gram history match the pass's (matches_range), and a pass waits only for the slices its rows lie
// in; a batch dropped (a changed prompt, end_prefill, a new session) first waits for its reads in flight; a batch
// whose read failed is dropped at once, never handed to a later pass or request; a staging slot's host side is
// written again only after every DMA that read it has completed (slot.copied); a round's rows are written only after
// the round before it has decoded its own (its ids are hashed on the stream that decodes them); a read that failed is
// answered as any, the session's latch set before.
class PlePrefetcher {
 public:
  PlePrefetcher() = default;
  ~PlePrefetcher() { release(); }
  PlePrefetcher(const PlePrefetcher&) = delete;
  PlePrefetcher& operator=(const PlePrefetcher&) = delete;

  // A lane for each PLE block of m whose table is off the device; nothing for a model with none.  `failed`: the
  // session's latch a failed read sets (flyx_seq::ple_failed).  Once a session: a later call does nothing.
  void allocate(flyx_seq* s, const flyx_bmodel* m, std::atomic<bool>* failed);
  // Waits for the session's stream, whose rounds may wait for the reader, and every read in flight, then ends the
  // reader and gives back the events (the session's buffers are its own to free, after this).
  void release() noexcept;
  bool empty() const { return lanes_.empty(); }
  // Drops what rounds that did not run to their end left (the session's stream is idle: sync_stream).
  void synchronize();
  // Sets the session's latch where a round went on without its rows (PleHandover::late).
  void check_late() noexcept;

  // Early prefill prefetch (flyx_backend_api::prefetch_inputs, FLYX_PREFETCH_PLE): hashes and issues off-device table reads for [pos0, pos0 + n) in 2048-row
  // slices (single slice for n <= 2048) before prefill planning and enter_prefill.  When an earlier prefetch already
  // covers a prefix of [pos0, pos0 + n), that prefix stays in flight and only the remaining tail is queued into a
  // second lookahead slot so multi-pass prompts overlap SSD reads with GPU compute across pass boundaries; where that
  // slot already holds the tail's first rows and the two slots hold more rows from pos0 than the prompt's widest pass
  // so far, it stays too and the rest waits until it is promoted.
  // begin_prefill reuses matching batches with zero re-hash or re-read.  Best-effort: never throws.
  void prefetch_prompt(const flyx_bmodel* m, int32_t pos0, const int32_t* tokens, int32_t n,
                       const int32_t* prev_tokens, int32_t n_prev) noexcept;

  // The offer a read-ahead makes a consumer: interfaces::PrefetchOffer (core/interfaces/prefetch_offer.h), kind
  // kPleTable, block a lane's block, content_hash FNV-1a over the tokens and n-gram history it hashed.  Matching still
  // compares the positions, tokens and history themselves (matches_range).  Over several lanes: the least cover and
  // the furthest-behind completion of any lane, their leases summed, the first lane's key.  A dropped offer still
  // waits for its reads in flight before its lease's bytes are given back (PassRows::reset).
  using Offer = interfaces::PrefetchOffer;
  using Cover = interfaces::PrefetchCover;
  using IoStatus = interfaces::PrefetchIoStatus;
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

  // Row 0's rows asked for ahead of the round's others (its token, P->anchor, is known before the round drafts).
  void ask_anchor(const Pass& ps);
  // A round's reads, from its embedding on (its rows' tokens built), of every lane.
  void begin_round(const Pass& ps);
  // The round's rows of block b into ps.v.b.ple_embed (begun here where begin_round did not).
  void materialize_round(const Pass& ps, const PleBlock& b);
  // The round's stream waits for every read the pass began and did not use: the next round's take their place.
  void end_pass(const Pass& ps);
  // A captured round goes out (before its launch: the launch may wait for its parts): the reader watches for its asks.
  void expect_round() { expect(int(lanes_.size())); }

  // What the read-ahead did for the passes since the last reset_stats (a session's; read on its thread).
  struct Stats {
    uint64_t early_issued = 0;        // lane ranges read ahead of planning (prefetch_prompt)
    uint64_t early_full_hits = 0;     // lane passes served wholly by rows already read ahead
    uint64_t early_tail_issues = 0;   // lane passes that kept a read-ahead prefix and read only their tail
    uint64_t misses = 0;              // lane passes that read their rows anew (range, tokens or history changed)
    uint64_t dropped_failed = 0;      // batches dropped after a failed read
    uint64_t consumer_waits = 0;      // slice waits by the PLE block (each slice is waited for once)
  };
  const Stats& stats() const noexcept { return stats_; }
  void reset_stats() noexcept { stats_ = {}; }

 private:
  struct Slot {  // a prefill pass's staging
    uint8_t* host = nullptr;    // kPleStageRows rows of packed rows, page-locked
    uint8_t* device = nullptr;  // the same on the device
    cudaEvent_t copied = nullptr;  // the copy from `host` has been made (the host may write it again)
  };
  // A pass keeps its packed rows and slot mapping. Read order and per-row deadlines die at issue time.
  struct PassRows {
    bool active = false;
    bool early_prefetched = false;
    int32_t pos0 = 0, rows = 0;
    uint64_t generation = 0;  // stamped at issue (Offer::generation)
    uint64_t content = 0;     // the hashed input's digest, early reads only (Offer::content_hash)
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
    int32_t* round_ids = nullptr;       // kPleRoundRows rows of ids, page-locked: the round's, as the device hashes them
    uint8_t* round_packed = nullptr;    // the packed rows read for them, page-locked: the device decodes them there
    PleHandover* words = nullptr;       // page-locked: the round's asks and the reader's answer
    int asked_rows = 0;                 // the rows the round being queued asked for and does not wait for yet
    size_t read_rows = 0;               // the reader's (answer_mu_): the round's first rows that are read
    void drop_round() noexcept {
      read_rows = 0;
      if (words) words->asked = 0;
    }
    PassRows pass;
    PassRows next;  // lookahead tail past pass.end_pos() for multi-pass prefill overlap
  };
  Lane& lane_of(const PleBlock& b);
  // The first `rows` rows' ids hashed on the round's stream, and the ring for them.
  void ask(const Pass& ps, Lane& lane, int rows, bool last);
  void await(const Pass& ps, Lane& lane);
  void expect(int asks);  // so many last asks more will ring
  bool answer(Lane& lane) noexcept;
  void answer_rounds() noexcept;
  bool fetch_on_device(const Pass& ps, Lane& lane, const PleBlock& b);
  // ids (rows rows at pos0) compacted by the slices that end at the rows `ends` gives (n_ends of them, the last
  // `rows`; one slice where none), and their read issued into `dst`.
  static void issue_into(Lane& lane, PassRows& dst, const std::vector<int32_t>& ids, int32_t pos0, int32_t rows,
                         const int* ends, int n_ends);
  // Hashes [pos0, pos0 + n) on the host, issues the read into `dst`, stamps `generation`, and (when `early`) keeps
  // the hashed tokens/history and digest for read-ahead matching.
  void issue_hashed(Lane& lane, PassRows& dst, const PleBlock& b, int32_t pos0, const int32_t* tokens, int32_t n,
                    const int32_t* prev_tokens, int32_t given, int32_t history, const int* ends, int n_ends,
                    bool early);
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
  void stream_segment(const Pass& ps, Lane& lane, const PleBlock& b, PassRows& seg, int32_t pos, int count,
                      int dst_row_off, int& slot_cursor);

  std::vector<std::unique_ptr<Lane>> lanes_;
  flyx_seq* s_ = nullptr;
  std::atomic<bool>* failed_ = nullptr;
  bool allocated_ = false;
  std::thread reader_;
  std::mutex answer_mu_;  // a lane's reads: the reader's, and synchronize's
  std::mutex due_mu_;     // due_ and stop_ change under it, for the reader's sleep on due_cv_
  std::condition_variable due_cv_;
  std::atomic<int> due_{0};  // the last asks that will ring, or rang, and have no answer yet
  std::atomic<bool> stop_{false};
  Stats stats_;
  int32_t widest_pass_ = 0;   // the widest pass begin_prefill took since end_prefill (prefetch_prompt's rule)
  uint64_t generation_ = 0;   // the last read's Offer::generation
  std::vector<int32_t> ids_;  // a pass's ids on the host (n * heads), reused
};

}  // namespace flyx::cuda
