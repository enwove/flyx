// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/calibrate.h"

#include <algorithm>
#include <cstdio>

#include "core/os/log.h"
#include "core/os/os.h"
#include "core/session/store.h"

namespace flyx::spec {

namespace {

// A temporary sequence's layout: it never takes the model's single-sequence paged K/V slots (ABI 113
// FLYX_PAGED_KV_OFF), so its prompt and rounds are sized from its own `ctx` and never against the manifest's
// slots (a 512-slot tiny model refused the 64-token calibration prompt over 544 slots: 64 + 512 + 32 positions
// needed).  A given layout keeps its placement and read method (per-cache arrays included); only max_ctx is this
// sequence's and paged_kv is OFF.  No layout: seq_new's (every position the device reads, READ_ALL, behind it),
// with OFF in place of its LIVE.
flyx_seq_layout scratch_layout(int32_t ctx, const flyx_seq_layout* layout) {
  flyx_seq_layout l =
      layout ? *layout : flyx_seq_layout{ctx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  l.max_ctx = ctx;
  l.paged_kv = FLYX_PAGED_KV_OFF;
  return l;
}

}  // namespace

CalibrationStart calibration_start(int prompt_rows, int chunk, const flyx_seq_layout* layout) {
  // Space for four wide rounds and another round after the timing prompt.
  constexpr int room = 512;
  return {scratch_layout(prompt_rows + room, layout), std::min(prompt_rows, std::max(1, chunk))};
}

namespace {

// A scratch sequence brought to the end of `prompt` before each round: prefilled once and checkpointed there, then
// restored (a copy of the state on the device, where a prefill of the 27B's 64 tokens takes 57 ms on a 5070 Ti), or
// prefilled again where the backend's checkpoint lies before the prompt's end or it keeps none.
class Scratch {
 public:
  // layout (where given): the sequence's placement and read method kept, its max_ctx the prompt's and the room's,
  // and paged_kv OFF (scratch_layout): as seq_new_in makes it; no layout: seq_new's layout with OFF; no seq_new_in
  // (an older backend API table): seq_new, as before (it cannot be asked for OFF).
  // bindings (where given): CalibrationBindings, handed first_.layout (the layout the build was asked for).
  Scratch(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
          const std::vector<int32_t>& prompt, uint64_t keep_free, uint64_t* short_by,
          const flyx_seq_layout* layout = nullptr, const CalibrationBindings* bindings = nullptr)
      : api_(api),
        prefill_(prefill),
        first_(calibration_start(int(prompt.size()), chunk, layout)),
        chunk_(std::max(1, first_.rows)),
        prompt_(prompt),
        bindings_(bindings) {
    const int32_t ctx = first_.layout.max_ctx;
    const flyx_seq_layout& l = first_.layout;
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
  // Whether a binding refused (CalibrationBindings): the timing failed, whatever the backend said.
  bool binding_failed() const { return binding_failed_; }

  // The sequence at the prompt's end with nothing in flight; false on an error.
  bool start(const flyx_gen_params& g) {
    const int n = static_cast<int>(prompt_.size());
    if (!seq_) return false;
    if (anchor_ >= 0) {  // what the last start published stays, unless a prefill was published since
      if (api_->restore(seq_, kSlot, anchor_) != n) return false;
      return decode_published_ || publish_decode();
    }
    flyx_round_result r{};
    if (api_->rewind(seq_, 0, 0) < 0) return false;
    for (int at = 0; at < n; at += chunk_) {  // in passes of the prefill plan's rows, the last choosing the anchor
      const int len = std::min(chunk_, n - at);
      flyx_plan* plan = pass_plan(at, len);
      if (binding_failed_ || (rc_ = api_->prefill(plan, seq_, prompt_.data() + at, len, at + len == n ? &g : nullptr)) != 0)
        return false;
    }
    if ((rc_ = api_->read(seq_, &r)) != 0) return false;
    if (r.n_tokens > 0 && api_->checkpoint(seq_, kSlot) == n) anchor_ = r.tokens[0];
    // The rounds' weights published before any round: a restore later keeps them (nothing runs on the sequence
    // between a start's rounds and the next start's restore but rounds).
    return publish_decode();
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
  // kernels' modules loaded and the clocks up by then.  0 on an error (a binding's: binding_failed()).  The checkpoint
  // start() restores stays.  Bindings: each pass's plan published before it, the first before the clock starts and
  // the later ones' publishing (host wall clock) taken out of the time; no round follows (nothing switched back).
  double timed_prefill(const flyx_gen_params& g) {
    const int n = static_cast<int>(prompt_.size());
    if (!seq_ || api_->rewind(seq_, 0, 0) < 0) return 0;
    flyx_round_result r{};
    flyx_plan* plan = n > 0 ? pass_plan(0, std::min(chunk_, n)) : prefill_;
    if (binding_failed_) return 0;
    double publishing = 0;  // the later passes' bindings, inside the timed span
    const double t0 = os::now_ms();
    for (int at = 0; at < n; at += chunk_) {
      const int len = std::min(chunk_, n - at);
      if (at > 0 && has_prefill_binding()) {
        const double p0 = os::now_ms();
        plan = pass_plan(at, len);
        publishing += os::now_ms() - p0;
        if (binding_failed_) return 0;
      }
      if ((rc_ = api_->prefill(plan, seq_, prompt_.data() + at, len, at + len == n ? &g : nullptr)) != 0) return 0;
    }
    if ((rc_ = api_->read(seq_, &r)) != 0) return 0;
    return os::now_ms() - t0 - publishing;
  }

 private:
  bool has_prefill_binding() const { return bindings_ && bindings_->prefill; }
  // The plan the pass at `at` of `rows` runs: the binding's (nullptr: refused, binding_failed_, the backend not
  // called), or prefill_ (as given, whatever it is).
  flyx_plan* pass_plan(int at, int rows) {
    if (!has_prefill_binding()) return prefill_;
    decode_published_ = false;
    flyx_plan* plan = bindings_->prefill(first_.layout, at, rows);
    if (!plan) refuse();
    return plan;
  }
  bool publish_decode() {
    if (!bindings_ || !bindings_->decode) return true;
    if (!bindings_->decode()) return refuse();
    decode_published_ = true;
    return true;
  }
  bool refuse() {
    binding_failed_ = true;
    rc_ = -1;
    return false;
  }

  static constexpr int32_t kSlot = 0;
  const flyx_backend_api* api_;
  flyx_plan* prefill_;
  const CalibrationStart first_;
  const int chunk_;
  const std::vector<int32_t>& prompt_;
  const CalibrationBindings* bindings_;
  flyx_seq* seq_ = nullptr;
  int32_t anchor_ = -1;  // the token the prompt's prefill chose, once its state is checkpointed
  int rc_ = 0;
  bool binding_failed_ = false;
  bool decode_published_ = false;  // bindings' decode the last thing published (a restore need not publish it again)
};

}  // namespace

int time_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<int32_t>& prompt, const std::vector<TimedGroup>& groups, int verbose, size_t plain,
                uint64_t keep_free, uint64_t* short_by, double* prefill_ms, const flyx_seq_layout* layout,
                ScratchTimes* times, const CalibrationBindings* bindings) {
  if (prefill_ms) *prefill_ms = 0;
  if (times) *times = {};
  for (const TimedGroup& grp : groups) {
    grp.out->assign(grp.rounds->size(), 1.0);
    if (grp.timed) grp.timed->assign(grp.rounds->size(), false);
  }
  Scratch scratch(api, bm, prefill, chunk, prompt, keep_free, short_by, layout, bindings);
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
  // A binding's refusal keeps its own account (CalibrationBindings): the backend's last error is not its.
  auto why = [&] { return scratch.binding_failed() ? "a binding refused to publish" : api->last_error(); };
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
          if (verbose) log::warn("flyx: calibrating %s failed: %s", labels[i].c_str(), why());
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
        if (verbose) log::warn("flyx: calibrating %s failed: %s", labels[i].c_str(), why());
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
  // A binding that refused the timed prefill fails the timing (the backend's own failure there: prefill_ms 0 alone,
  // as before), and nothing more runs on the sequence.
  if (scratch.binding_failed()) return fatal ? fatal : -1;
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

std::string warm_prefill(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill,
                         const std::vector<int>& lengths, const std::vector<int32_t>& prompt,
                         const flyx_seq_layout* layout) {
  int most = 0;
  for (int n : lengths) most = std::max(most, n);
  if (most <= 0 || prompt.empty()) return "";
  flyx_seq* seq = nullptr;
  const int32_t ctx = most + 64;
  const flyx_seq_layout l = scratch_layout(ctx, layout);
  if ((api->seq_new_in ? api->seq_new_in(bm, &l, &seq) : api->seq_new(bm, ctx, &seq)) != 0)
    return std::string("a sequence of ") + std::to_string(most) + " tokens: " + api->last_error();
  std::vector<int32_t> tokens;
  tokens.reserve(static_cast<size_t>(most) + prompt.size());
  while (static_cast<int>(tokens.size()) < most) tokens.insert(tokens.end(), prompt.begin(), prompt.end());
  std::string why;
  for (int n : lengths)  // no token chosen (no sampling parameters): nothing to read
    if (api->rewind(seq, 0, 0) < 0 || api->prefill(prefill, seq, tokens.data(), n, nullptr) != 0) {
      why = "a pass of " + std::to_string(n) + " tokens: " + api->last_error();
      break;
    }
  api->seq_free(seq);
  return why;
}

int warm_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<flyx_plan*>& rounds, const std::vector<int32_t>& prompt, size_t plain,
                uint64_t keep_free, uint64_t* short_by, double* prefill_ms, ScratchTimes* times,
                const flyx_seq_layout* layout, const CalibrationBindings* bindings) {
  if (prefill_ms) *prefill_ms = 0;
  if (times) *times = {};
  if (rounds.empty()) return 0;
  Scratch scratch(api, bm, prefill, chunk, prompt, keep_free, short_by, layout, bindings);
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
  if (scratch.binding_failed()) return -1;  // as time_rounds'
  if (times && !scratch.timed_state(times)) *times = {};
  return 0;
}

}  // namespace flyx::spec
