// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/calibrate.h"

#include <algorithm>
#include <cstdio>

#include "core/os/log.h"
#include "core/os/os.h"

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
                uint64_t keep_free, uint64_t* short_by, double* prefill_ms, const flyx_seq_layout* layout) {
  if (prefill_ms) *prefill_ms = 0;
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
  auto failed = [&](const TimedGroup& grp, size_t i) {
    if (!fatal && (start_failed || (&grp == &groups.front() && i == plain))) fatal = rc ? rc : -1;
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

int warm_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<flyx_plan*>& rounds, const std::vector<int32_t>& prompt, size_t plain,
                uint64_t keep_free, uint64_t* short_by, double* prefill_ms) {
  if (prefill_ms) *prefill_ms = 0;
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
    // A warm-up only, but for plain decoding's round: a request that fails the same way says so.
    if (rc != 0) return i == plain ? rc : 0;
  }
  if (prefill_ms) *prefill_ms = scratch.timed_prefill(g);
  return 0;
}

}  // namespace flyx::spec
