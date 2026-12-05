// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/calibrate.h"

#include <algorithm>
#include <cstdio>
#include <memory>

#include "core/os/log.h"
#include "core/os/os.h"
#include "core/session/store.h"

namespace flyx::spec {

namespace {

// A scratch sequence brought to the end of `prompt` before each round: prefilled once and checkpointed there, then
// restored (a copy of the state on the device, where a prefill of the 27B's 64 tokens takes 57 ms on a 5070 Ti), or
// prefilled again where the backend's checkpoint lies before the prompt's end or it keeps none.
class Scratch {
 public:
  // Room past the prompt: the rounds a calibration runs (four, of up to FLYX_MAX_WIDE_ROWS tokens each) and a round's.
  static constexpr int kRoom = 512;
  // layout (where given): the sequence's placement and read method (its max_ctx the prompt's and the room's), as
  // seq_new_in makes it; else seq_new's.
  Scratch(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
          const std::vector<int32_t>& prompt, uint64_t keep_free, uint64_t* short_by,
          const flyx_seq_layout* layout = nullptr)
      : api_(api), prefill_(prefill), chunk_(std::max(1, chunk)), prompt_(prompt) {
    const int32_t ctx = static_cast<int32_t>(prompt.size()) + kRoom;
    flyx_seq_layout l{};
    if (layout) {
      l = *layout;
      l.max_ctx = ctx;
    }
    if ((rc_ = layout ? (api_->seq_new_in ? api_->seq_new_in(bm, &l, &seq_) : -1) : api_->seq_new(bm, ctx, &seq_)) !=
        0) {
      seq_ = nullptr;
      // Refused for want of memory: what it asked (seq_new's layout: every position on the device, read exactly) and
      // the reserve, past the device's free memory, is what it lacks.
      const flyx_seq_layout all{ctx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
      flyx_seq_size size{};
      flyx_memory_info mi{};
      if (rc_ == FLYX_ERR_OOM && short_by && api_->seq_size && api_->memory && api_->seq_size(bm, &all, &size) == 0 &&
          api_->memory(bm, &mi) == 0 && mi.total && size.device + keep_free > mi.free)
        *short_by = size.device + keep_free - mi.free;
      return;
    }
    // A sequence that leaves the device less than `keep_free` is refused as out of memory before any kernel runs:
    // the driver's own allocations (a kernel's module, loaded at its first launch) then find no room and fault the
    // context.  An NVFP4 load at 105 experts a layer whose scratch sequence fitted with a few MiB to spare stopped with
    // "unknown error", every later call with it, where a load short of the same room otherwise retries smaller.
    flyx_memory_info mi{};
    if (keep_free && api_->memory && api_->memory(bm, &mi) == 0 && mi.total && mi.free < keep_free) {
      if (short_by) *short_by = keep_free - mi.free;
      api_->seq_free(seq_);
      seq_ = nullptr;
      rc_ = FLYX_ERR_OOM;
    }
  }
  ~Scratch() {
    if (seq_) api_->seq_free(seq_);
  }
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  flyx_seq* seq() const { return seq_; }
  // The status of the last call that failed (0: none, or a call whose failure gave no status).
  int rc() const { return rc_; }

  // The sequence at the prompt's end with nothing in flight; false on an error.
  bool start(const flyx_gen_params& g) {
    const int n = static_cast<int>(prompt_.size());
    if (!seq_) return false;
    if (anchor_ >= 0) return api_->restore(seq_, kSlot, anchor_) == n;
    flyx_round_result r{};
    if (api_->rewind(seq_, 0, 0) < 0) return false;
    for (int at = 0; at < n; at += chunk_) {  // in passes of the prefill plan's rows, the last choosing the anchor
      const int len = std::min(chunk_, n - at);
      if ((rc_ = api_->prefill(prefill_, seq_, prompt_.data() + at, len, at + len == n ? &g : nullptr)) != 0)
        return false;
    }
    if ((rc_ = api_->read(seq_, &r)) != 0) return false;
    if (r.n_tokens > 0 && api_->checkpoint(seq_, kSlot) == n) anchor_ = r.tokens[0];
    return true;
  }

  // The prompt's state to host memory and back as a relayout takes a session's (Session::detach, attach): its
  // checkpoint's snapshot saved to pieces of the backend's host memory, allocated then, and loaded into the sequence
  // again; timed (wall clock).  false where the backend keeps no checkpoint at the prompt's end or a call failed.
  bool timed_state(ScratchTimes* out) {
    const int n = static_cast<int>(prompt_.size());
    if (!seq_ || anchor_ < 0 || !api_->snapshot_bytes || !api_->snapshot_save || !api_->snapshot_load ||
        api_->restore(seq_, kSlot, anchor_) != n)
      return false;
    constexpr uint64_t kPiece = SnapshotStore::kPieceBytes;
    uint64_t bytes = 0;
    if (api_->checkpoint(seq_, kSlot) != n || api_->snapshot_bytes(seq_, kSlot, 0, &bytes) != 0 || bytes == 0)
      return false;
    const double t0 = os::now_ms();
    std::vector<HostBuffer> pieces;
    std::vector<void*> at;
    for (uint64_t off = 0; off < bytes; off += kPiece) {
      pieces.emplace_back(api_, std::min(kPiece, bytes - off));
      if (!pieces.back().get()) return false;
      at.push_back(pieces.back().get());
    }
    const flyx_host_pieces src{at.data(), static_cast<int32_t>(at.size()), 0, kPiece};
    if (api_->snapshot_save(seq_, kSlot, 0, &src, bytes) != n || api_->snapshot_load(seq_, &src, bytes, anchor_) != n)
      return false;
    out->state_ms = os::now_ms() - t0;
    out->state_bytes = bytes;
    return true;
  }

  // The prompt's prefill again from position 0, its passes and the read of their result timed (ms, wall clock): its
  // kernels' modules loaded and the clocks up by then.  0 on an error.  The checkpoint start() restores stays.
  double timed_prefill(const flyx_gen_params& g) {
    const int n = static_cast<int>(prompt_.size());
    if (!seq_ || api_->rewind(seq_, 0, 0) < 0) return 0;
    flyx_round_result r{};
    const double t0 = os::now_ms();
    for (int at = 0; at < n; at += chunk_) {
      const int len = std::min(chunk_, n - at);
      if ((rc_ = api_->prefill(prefill_, seq_, prompt_.data() + at, len, at + len == n ? &g : nullptr)) != 0) return 0;
    }
    if ((rc_ = api_->read(seq_, &r)) != 0) return 0;
    return os::now_ms() - t0;
  }

 private:
  static constexpr int32_t kSlot = 0;
  const flyx_backend_api* api_;
  flyx_plan* prefill_;
  int chunk_;
  const std::vector<int32_t>& prompt_;
  flyx_seq* seq_ = nullptr;
  int32_t anchor_ = -1;  // the token the prompt's prefill chose, once its state is checkpointed
  int rc_ = 0;
};

}  // namespace

int time_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<int32_t>& prompt, const std::vector<TimedGroup>& groups, int verbose, size_t plain,
                uint64_t keep_free, uint64_t* short_by, double* prefill_ms, const flyx_seq_layout* layout,
                ScratchTimes* times) {
  if (prefill_ms) *prefill_ms = 0;
  if (times) *times = {};
  for (const TimedGroup& grp : groups) {
    grp.out->assign(grp.rounds->size(), 1.0);
    if (grp.timed) grp.timed->assign(grp.rounds->size(), false);
  }
  Scratch scratch(api, bm, prefill, chunk, prompt, keep_free, short_by, layout);
  flyx_seq* seq = scratch.seq();
  if (!seq) return scratch.rc() ? scratch.rc() : -1;
  flyx_gen_params g{};
  g.limit = 0;
  bool ok = true;
  bool clocks_warm = false;
  flyx_round_result r{};
  int rc = 0;     // the last failing call's status
  int fatal = 0;  // the prompt's prefill's failure, or plain decoding's round's
  bool start_failed = false;
  auto call = [&](int status) {
    if (status != 0) rc = status;
    return status == 0;
  };
  auto start = [&] {
    if (scratch.start(g)) return true;
    rc = scratch.rc() ? scratch.rc() : -1;
    start_failed = true;
    return false;
  };
  // The load fails on the prompt's prefill or plain decoding's round failing, and on any round that finds the device's
  // context failed (FLYX_ERR_DEVICE): nothing more runs on it.  Qwen4-35B on a 16 GB card under WDDM: a lookup round
  // ran out of memory at its first launch and the context with it; taken as a drafter's round that failed, the load
  // went on with every later call failing.
  auto failed = [&](const TimedGroup& grp, size_t i) {
    const bool plain_failed = &grp == &groups.front() && i == plain;
    if (!fatal && (start_failed || rc == FLYX_ERR_DEVICE || plain_failed)) fatal = rc ? rc : -1;
  };

  for (const TimedGroup& grp : groups) {
    const auto& rounds = *grp.rounds;
    const auto& labels = *grp.labels;
    auto& ms = *grp.out;
    for (size_t i = 0; ok && i < rounds.size(); ++i) {
      // On the very first round after model load, GPUs often sit in an idle P-state while weights streamed from disk.
      // Run a short untimed burst (up to ~200 ms / 12 launches) so clocks settle before timing width 0.
      if (!clocks_warm) {
        ok = start();
        if (ok) ok = call(api->launch(rounds[i], seq, &g)) && call(api->read(seq, &r));  // capture graph / load modules
        const double wake_t0 = os::now_ms();
        int in_flight = 0;
        for (int w = 0; ok && w < 12; ++w) {
          if (w >= 2 && os::now_ms() - wake_t0 >= 200.0) break;
          ok = call(api->launch(rounds[i], seq, &g));
          if (++in_flight == FLYX_MAX_IN_FLIGHT && ok) {
            ok = call(api->read(seq, &r));
            --in_flight;
          }
        }
        while (ok && in_flight > 0) {  // a read that fails ends the timing: ok says so
          ok = call(api->read(seq, &r));
          if (ok) --in_flight;
        }
        clocks_warm = true;
        if (!ok) {
          if (verbose) log::warn("flyx: calibrating %s failed: %s", labels[i].c_str(), api->last_error());
          failed(grp, i);
          break;
        }
      }
      // One round untimed (its graph captured, its kernels' modules loaded), then three timed: the device takes the
      // same time for the same work, to well under the 2 ms one more draft row costs the 27B.  The group's repeats,
      // the fastest kept.
      const int warm = 1, timed = 3;
      double best = 0;
      for (int rep = 0; ok && rep < std::max(1, grp.repeats); ++rep) {
        ok = start();
        double t0 = 0;
        int in_flight = 0;
        for (int k = 0; ok && k < warm + timed; ++k) {
          if (k == warm) {
            while (ok && in_flight > 0) {
              ok = call(api->read(seq, &r));
              if (ok) --in_flight;
            }
            if (!ok) break;
            t0 = os::now_ms();
          }
          ok = call(api->launch(rounds[i], seq, &g));
          if (++in_flight == FLYX_MAX_IN_FLIGHT && ok) {
            ok = call(api->read(seq, &r));
            --in_flight;
          }
        }
        while (ok && in_flight > 0) {
          ok = call(api->read(seq, &r));
          if (ok) --in_flight;
        }
        const double t = (os::now_ms() - t0) / timed;
        if (ok && (rep == 0 || t < best)) best = t;
      }
      if (ok) {
        ms[i] = best;
        if (grp.timed) (*grp.timed)[i] = true;
      } else {
        if (verbose) log::warn("flyx: calibrating %s failed: %s", labels[i].c_str(), api->last_error());
        failed(grp, i);
      }
    }
    if (verbose && !rounds.empty()) {
      std::string line = std::string("flyx: ") + grp.what + " cost:";
      for (size_t i = 0; i < rounds.size(); ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), " %s=%.2f ms", labels[i].c_str(), ms[i]);
        line += buf;
      }
      log::info("%s", line.c_str());
    }
  }
  if (prefill_ms && !fatal) *prefill_ms = scratch.timed_prefill(g);
  if (times && !fatal && !scratch.timed_state(times)) *times = {};
  return fatal;
}

bool costs_plausible(const std::vector<double>& at_short, const std::vector<double>& at_long, size_t plain,
                     double tolerance) {
  if (at_short.size() != at_long.size() || plain >= at_short.size()) return false;
  for (size_t i = 0; i < at_short.size(); ++i)
    if (at_long[i] < at_short[i] * (1 - tolerance) || at_short[plain] > at_short[i] * (1 + tolerance) ||
        at_long[plain] > at_long[i] * (1 + tolerance))
      return false;
  return true;
}

struct BatchTimer::Seqs {
  std::vector<std::unique_ptr<Scratch>> scratch;
  std::vector<flyx_seq*> seqs;
};

BatchTimer::BatchTimer(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                       const std::vector<int32_t>& prompt, int n, uint64_t keep_free)
    : api_(api), seqs_(std::make_unique<Seqs>()) {
  if (!api->launch_batch) return;
  for (int i = 0; i < n; ++i) {
    seqs_->scratch.push_back(std::make_unique<Scratch>(api, bm, prefill, chunk, prompt, keep_free, nullptr));
    if (!seqs_->scratch.back()->seq()) {
      lost(seqs_->scratch.back()->rc());
      seqs_->scratch.pop_back();
      break;
    }
    seqs_->seqs.push_back(seqs_->scratch.back()->seq());
  }
}

BatchTimer::~BatchTimer() = default;

int BatchTimer::size() const { return static_cast<int>(seqs_->seqs.size()); }

bool BatchTimer::lost(int rc) {
  if (rc == FLYX_ERR_DEVICE) stopped_ = context_failed_ = true;
  return context_failed_;
}

double BatchTimer::time(const std::vector<flyx_plan*>& plans) {
  const int n = static_cast<int>(plans.size());
  if (n < 1 || n > size() || stopped_) return 0;
  flyx_gen_params g{};
  g.limit = 0;
  const std::vector<const flyx_gen_params*> gens(size_t(n), &g);
  flyx_seq* const* seqs = seqs_->seqs.data();
  flyx_round_result r{};
  // Each sequence's rounds launched and not read, counted apart: a read that fails leaves its round in flight (the
  // CUDA backend's), so after one the sequences hold different numbers of them.
  std::vector<int> unread(size_t(n), 0);
  // Every sequence's round of the oldest batch read back.
  auto read_oldest = [&] {
    bool ok = true;
    for (int i = 0; i < n && !context_failed_; ++i)
      if (const int rc = api_->read(seqs[i], &r); rc == 0) {
        --unread[size_t(i)];
      } else {
        ok = false;
        lost(rc);
      }
    return ok;
  };
  // Every sequence's rounds read back, each till one of its reads fails; one left with a round in flight stops the
  // timer (the next timing would restore it with that round unread).
  auto drain = [&] {
    bool ok = true;
    for (int i = 0; i < n && !context_failed_; ++i)
      for (; unread[size_t(i)] > 0; --unread[size_t(i)])
        if (const int rc = api_->read(seqs[i], &r); rc != 0) {
          ok = false;
          lost(rc);
          break;
        }
    for (const int u : unread) stopped_ = stopped_ || u > 0;
    return ok;
  };
  // As time_rounds' rounds: from the prompt's end, untimed batches (modules loaded, the batch's graph captured), then
  // three timed (time_rounds' three), two in flight.  Two untimed where time_rounds has one: a batch's graph is
  // captured behind a batch still running (the CUDA backend's BatchRounds: the second time its key comes there,
  // kGraphHitsBehind), so the first untimed batch, out onto the idle device, runs without one and the second, behind
  // it, captures it; the timed ones run from it as most of a server's batches do and as time_rounds' rounds run from
  // theirs, the capture outside the timing.  The restores take most of a timing (the 27B's sequences: 48 ms each on an
  // RTX PRO 6000 Server Edition, a batch about 45).
  const int warm = 2, timed = 3;
  for (int i = 0; i < n; ++i)
    if (Scratch& s = *seqs_->scratch[size_t(i)]; !s.start(g)) {
      lost(s.rc());
      return 0;
    }
  double t0 = os::now_ms();
  for (int k = 0; k < warm + timed; ++k) {
    if (k == warm) {
      if (!drain()) return 0;
      t0 = os::now_ms();
    }
    // A batch refused runs nothing: the rounds in flight read back, none left for the next timing's restores.
    if (const int rc = api_->launch_batch(plans.data(), seqs, gens.data(), n); rc != 0) {
      if (!lost(rc)) drain();
      return 0;
    }
    for (int& u : unread) ++u;
    if (unread[0] == FLYX_MAX_IN_FLIGHT && !read_oldest()) {
      drain();
      return 0;
    }
  }
  if (!drain()) return 0;
  return (os::now_ms() - t0) / timed;
}

int warm_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<flyx_plan*>& rounds, const std::vector<int32_t>& prompt, size_t plain,
                uint64_t keep_free, uint64_t* short_by, double* prefill_ms, ScratchTimes* times) {
  if (prefill_ms) *prefill_ms = 0;
  if (times) *times = {};
  if (rounds.empty()) return 0;
  Scratch scratch(api, bm, prefill, chunk, prompt, keep_free, short_by);
  if (!scratch.seq()) return scratch.rc() ? scratch.rc() : -1;
  flyx_gen_params g{};
  g.limit = 0;
  flyx_round_result r{};
  for (size_t i = 0; i < rounds.size(); ++i) {
    if (!scratch.start(g)) return scratch.rc() ? scratch.rc() : -1;  // the prompt's prefill: a device that cannot serve
    int rc = api->launch(rounds[i], scratch.seq(), &g);
    if (rc == 0) rc = api->read(scratch.seq(), &r);
    // A warm-up only, but for plain decoding's round (a request that fails the same way says so) and a device whose
    // context failed.
    if (rc != 0) return i == plain || rc == FLYX_ERR_DEVICE ? rc : 0;
  }
  if (prefill_ms) *prefill_ms = scratch.timed_prefill(g);
  if (times && !scratch.timed_state(times)) *times = {};
  return 0;
}

}  // namespace flyx::spec
