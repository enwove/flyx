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
  Scratch(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
          const std::vector<int32_t>& prompt, uint64_t keep_free, uint64_t* short_by)
      : api_(api),
        prefill_(prefill),
        chunk_(std::max(1, std::min(static_cast<int>(prompt.size()), chunk))),
        prompt_(prompt) {
    // seq_new's layout (every position the device reads, READ_ALL, behind it), but never the model's single-sequence
    // paged K/V slots (FLYX_PAGED_KV_OFF): the prompt and the rounds are sized from this context alone, not against
    // the manifest's slots (a 512-slot tiny model refused the 64-token prompt over 544 slots: 64 + 512 + 32 positions
    // needed).
    constexpr int kRoom = 512;  // four wide rounds and another after the prompt
    const int32_t ctx = static_cast<int32_t>(prompt.size()) + kRoom;
    flyx_seq_layout l{ctx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
    l.paged_kv = FLYX_PAGED_KV_OFF;
    if ((rc_ = api_->seq_new_in ? api_->seq_new_in(bm, &l, &seq_) : api_->seq_new(bm, ctx, &seq_)) != 0) {
      seq_ = nullptr;
      // Refused for want of memory: what it asked (the same layout the build was asked for, OFF included) and the
      // reserve, past the device's free memory, is what it lacks.
      flyx_seq_size size{};
      flyx_memory_info mi{};
      if (rc_ == FLYX_ERR_OOM && short_by && api_->seq_size && api_->memory && api_->seq_size(bm, &l, &size) == 0 &&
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

 private:
  static constexpr int32_t kSlot = 0;
  const flyx_backend_api* api_;
  flyx_plan* prefill_;
  const int chunk_;
  const std::vector<int32_t>& prompt_;
  flyx_seq* seq_ = nullptr;
  int32_t anchor_ = -1;  // the token the prompt's prefill chose, once its state is checkpointed
  int rc_ = 0;
};

}  // namespace

int time_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<int32_t>& prompt, const std::vector<TimedGroup>& groups, int verbose, size_t plain,
                uint64_t keep_free, uint64_t* short_by) {
  for (const TimedGroup& grp : groups) {
    grp.out->assign(grp.rounds->size(), 1.0);
    if (grp.timed) grp.timed->assign(grp.rounds->size(), false);
  }
  Scratch scratch(api, bm, prefill, chunk, prompt, keep_free, short_by);
  flyx_seq* seq = scratch.seq();
  if (!seq) return scratch.rc() ? scratch.rc() : -1;
  flyx_gen_params g{};
  g.limit = 0;
  bool ok = true;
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
      // One round untimed (its graph captured, its kernels' modules loaded), then three timed: the device takes the
      // same time for the same work, to well under the 2 ms one more draft row costs the 27B.
      const int warm = 1, timed = 3;
      ok = start();
      double t0 = 0;
      int in_flight = 0;
      const auto drain = [&] {  // a read that fails ends the timing: ok says so
        while (ok && in_flight > 0) {
          ok = call(api->read(seq, &r));
          if (ok) --in_flight;
        }
      };
      for (int k = 0; ok && k < warm + timed; ++k) {
        if (k == warm) {
          drain();
          if (!ok) break;
          t0 = os::now_ms();
        }
        ok = call(api->launch(rounds[i], seq, &g));
        if (++in_flight == FLYX_MAX_IN_FLIGHT && ok) {
          ok = call(api->read(seq, &r));
          --in_flight;
        }
      }
      drain();
      if (ok) {
        ms[i] = (os::now_ms() - t0) / timed;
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
  return fatal;
}

int warm_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<flyx_plan*>& rounds, const std::vector<int32_t>& prompt, size_t plain,
                uint64_t keep_free, uint64_t* short_by) {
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
  return 0;
}

}  // namespace flyx::spec
