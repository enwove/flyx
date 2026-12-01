// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/calibrate.h"

#include <algorithm>
#include <cstdio>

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
  Scratch(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
          const std::vector<int32_t>& prompt, uint64_t keep_free, uint64_t* short_by)
      : api_(api), prefill_(prefill), chunk_(std::max(1, chunk)), prompt_(prompt) {
    const int32_t ctx = static_cast<int32_t>(prompt.size()) + kRoom;
    if ((rc_ = api_->seq_new(bm, ctx, &seq_)) != 0) {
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
                uint64_t keep_free, uint64_t* short_by, ScratchTimes* times) {
  if (times) *times = {};
  for (const TimedGroup& grp : groups) {
    grp.out->assign(grp.rounds->size(), 1.0);
    if (grp.timed) grp.timed->assign(grp.rounds->size(), false);
    if (grp.accept) grp.accept->assign(grp.rounds->size(), {});
  }
  Scratch scratch(api, bm, prefill, chunk, prompt, keep_free, short_by);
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
        bool in_timed = false;
        auto read_one = [&] {
          if (!call(api->read(seq, &r))) return false;
          if (in_timed && rep == 0 && grp.accept && grp.widths && i < grp.widths->size()) {
            const int w = (*grp.widths)[i];
            if (w > 0 && r.n_tokens > 0) {
              const int acc = std::clamp(r.n_tokens - 1, 0, w);
              (*grp.accept)[i].accepted += double(acc);
              (*grp.accept)[i].trials += double(acc < w ? acc + 1 : w);
            }
          }
          return true;
        };
        for (int k = 0; ok && k < warm + timed; ++k) {
          if (k == warm) {
            while (ok && in_flight > 0) {
              ok = read_one();
              if (ok) --in_flight;
            }
            if (!ok) break;
            in_timed = true;
            t0 = os::now_ms();
          }
          ok = call(api->launch(rounds[i], seq, &g));
          if (++in_flight == FLYX_MAX_IN_FLIGHT && ok) {
            ok = read_one();
            --in_flight;
          }
        }
        while (ok && in_flight > 0) {
          ok = read_one();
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

double cold_expert_bytes_delta(const flyx_model_desc& desc, const std::vector<flyx_node>& plain_nodes,
                               int resident_now, int resident_plain) {
  if (resident_plain <= resident_now) return 0.0;
  auto visit_block = [&](const flyx_moe_block& f) -> double {
    if (f.n_experts <= 0 || f.top_k <= 0) return 0.0;
    const int E = f.n_experts;
    const int n0 = std::clamp(resident_now, 0, E);
    const int n1 = std::clamp(resident_plain, 0, E);
    if (n1 <= n0) return 0.0;
    double bytes = 0.0;
    for (int w : {f.gate_up, f.down, f.separate_gate_up ? f.gate : -1, f.separate_gate_up ? f.up : -1}) {
      if (w < 0 || w >= desc.n_weights) continue;
      if (desc.weights[w].t) bytes += double(desc.weights[w].t->nbytes);
      if (desc.weights[w].scale) bytes += double(desc.weights[w].scale->nbytes);
      if (desc.weights[w].scale2) bytes += double(desc.weights[w].scale2->nbytes);
    }
    if (bytes <= 0.0) return 0.0;
    double miss_delta = double(n1 - n0) / double(E);
    if (f.expert_prior) {
      std::vector<uint16_t> prior(f.expert_prior, f.expert_prior + E);
      std::sort(prior.begin(), prior.end(), std::greater<uint16_t>());
      double total = 0.0, displaced = 0.0;
      for (int e = 0; e < E; ++e) {
        total += double(prior[size_t(e)]);
        if (e >= n0 && e < n1) displaced += double(prior[size_t(e)]);
      }
      if (total > 0.0) miss_delta = displaced / total;
    }
    return double(f.top_k) * (bytes / double(E)) * miss_delta;
  };
  double delta = 0.0;
  if (!plain_nodes.empty()) {
    for (const flyx_node& n : plain_nodes) {
      if (n.block < 0 || n.block >= desc.n_blocks || desc.blocks[n.block].kind != FLYX_BLOCK_MOE) continue;
      delta += visit_block(desc.blocks[n.block].moe);
    }
  } else {
    for (int i = 0; i < desc.n_blocks; ++i)
      if (desc.blocks[i].kind == FLYX_BLOCK_MOE) delta += visit_block(desc.blocks[i].moe);
  }
  return delta;
}

OffloadDrafterEval evaluate_offload_drafter(const std::vector<int>& widths, const std::vector<int>& drafters,
                                            const std::vector<bool>& drafter_trees, const std::vector<double>& round_ms,
                                            const std::vector<bool>& timed, const std::vector<CalibAccept>& accept,
                                            size_t plain_idx, double plain_ms_est) {
  OffloadDrafterEval out;
  const size_t n = widths.size();
  if (n == 0 || drafters.size() != n || drafter_trees.size() != n || round_ms.size() != n || timed.size() != n ||
      accept.size() != n || plain_idx >= n || !timed[plain_idx] || round_ms[plain_idx] <= 0.0 || plain_ms_est <= 0.0)
    return out;
  out.plain_ms = std::min(plain_ms_est, round_ms[plain_idx]);
  double chain_acc = 0.0, chain_trials = 0.0;
  double all_acc = 0.0, all_trials = 0.0;
  bool any_drafted = false;
  for (size_t i = 0; i < n; ++i) {
    if (drafters[i] >= 0 && widths[i] > 0 && timed[i]) {
      any_drafted = true;
      all_acc += accept[i].accepted;
      all_trials += accept[i].trials;
      if (!drafter_trees[i]) {
        chain_acc += accept[i].accepted;
        chain_trials += accept[i].trials;
      }
    }
  }
  const double total_acc = chain_trials > 0.0 ? chain_acc : all_acc;
  const double total_trials = chain_trials > 0.0 ? chain_trials : all_trials;
  if (!any_drafted || total_trials <= 0.0) return out;
  out.accept_rate = std::clamp(total_acc / total_trials, 0.0, 1.0);
  out.keep.assign(n, false);
  bool have_best = false;
  for (size_t i = 0; i < n; ++i) {
    if (drafters[i] < 0 || widths[i] <= 0) {
      out.keep[i] = true;
      continue;
    }
    if (!timed[i] || round_ms[i] <= 0.0) continue;
    double expected_tokens = 1.0, pk = 1.0;
    for (int k = 1; k <= widths[i]; ++k) {
      pk *= out.accept_rate;
      expected_tokens += pk;
    }
    const double ms_per_tok = round_ms[i] / expected_tokens;
    if (!have_best || ms_per_tok < out.best_draft_ms) {
      have_best = true;
      out.best_draft_ms = ms_per_tok;
      out.best_width = widths[i];
    }
    if (ms_per_tok < out.plain_ms) {
      out.keep[i] = true;
      out.widest_beneficial = std::max(out.widest_beneficial, widths[i]);
    }
  }
  out.valid = have_best;
  return out;
}

int warm_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<flyx_plan*>& rounds, const std::vector<int32_t>& prompt, size_t plain,
                uint64_t keep_free, uint64_t* short_by, ScratchTimes* times) {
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
    // A warm-up only, but for plain decoding's round: a request that fails the same way says so.
    if (rc != 0) return i == plain ? rc : 0;
  }
  if (times && !scratch.timed_state(times)) *times = {};
  return 0;
}

}  // namespace flyx::spec
