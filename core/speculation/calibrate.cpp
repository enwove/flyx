// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/calibrate.h"

#include <algorithm>
#include <cmath>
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
  // Room past the prompt: the rounds a calibration runs (up to several rounds of FLYX_MAX_WIDE_ROWS tokens each).
  static constexpr int kRoom = 512;
  // layout (where given): the sequence's placement and read method (its max_ctx the prompt's and the room's), as
  // seq_new_in makes it; else seq_new's.
  Scratch(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
          const std::vector<int32_t>& prompt, uint64_t keep_free, uint64_t* short_by,
          const flyx_seq_layout* layout = nullptr, size_t max_prompt_len = 0)
      : api_(api), prefill_(prefill), chunk_(std::max(1, chunk)), prompt_(&prompt) {
    const int32_t ctx = static_cast<int32_t>(std::max(prompt.size(), max_prompt_len)) + kRoom;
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
  void set_prompt(const std::vector<int32_t>& prompt) {
    prompt_ = &prompt;
    anchor_ = -1;
  }

  // The sequence at the prompt's end with nothing in flight; false on an error.
  bool start(const flyx_gen_params& g) {
    const int n = static_cast<int>(prompt_->size());
    if (!seq_) return false;
    if (anchor_ >= 0) return api_->restore(seq_, kSlot, anchor_) == n;
    flyx_round_result r{};
    if (api_->rewind(seq_, 0, 0) < 0) return false;
    for (int at = 0; at < n; at += chunk_) {  // in passes of the prefill plan's rows, the last choosing the anchor
      const int len = std::min(chunk_, n - at);
      if ((rc_ = api_->prefill(prefill_, seq_, prompt_->data() + at, len, at + len == n ? &g : nullptr)) != 0)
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
    const int n = static_cast<int>(prompt_->size());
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
    const int n = static_cast<int>(prompt_->size());
    if (!seq_ || api_->rewind(seq_, 0, 0) < 0) return 0;
    flyx_round_result r{};
    const double t0 = os::now_ms();
    for (int at = 0; at < n; at += chunk_) {
      const int len = std::min(chunk_, n - at);
      if ((rc_ = api_->prefill(prefill_, seq_, prompt_->data() + at, len, at + len == n ? &g : nullptr)) != 0)
        return 0;
    }
    if ((rc_ = api_->read(seq_, &r)) != 0) return 0;
    return os::now_ms() - t0;
  }

 private:
  static constexpr int32_t kSlot = 0;
  const flyx_backend_api* api_;
  flyx_plan* prefill_;
  int chunk_;
  const std::vector<int32_t>* prompt_;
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
    if (grp.se) grp.se->assign(grp.rounds->size(), 0.0);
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
      // One round untimed (its graph captured, its kernels' modules loaded), then `timed` timed rounds per repetition.
      // When grp.se is requested, keep the sample mean across repetitions paired with its sample-mean SE so the
      // Student-t guard uses matching estimators; otherwise keep the fastest repetition as before.
      const int warm = 1, timed = std::max(1, grp.timed_rounds);
      const bool own_reps = grp.round_repeats && i < grp.round_repeats->size() && (*grp.round_repeats)[i] > 0;
      const int reps = own_reps ? (*grp.round_repeats)[i] : std::max(1, grp.repeats);
      const bool with_se = grp.se && !own_reps;
      const bool use_given_drafts = grp.draft_tokens && !grp.draft_tokens->empty() && grp.widths &&
                                    i < grp.widths->size() && (*grp.widths)[i] > 0;
      const int seq_cap = static_cast<int>(prompt.size()) + Scratch::kRoom;
      double best = 0;
      std::vector<double> rep_samples;
      if (with_se) rep_samples.reserve(static_cast<size_t>(reps));
      for (int rep = 0; ok && rep < reps; ++rep) {
        ok = start();
        int seq_pos = static_cast<int>(prompt.size());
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
          if (use_given_drafts) {
            // ABI contract: gen.drafts is passed only with no other round in flight.
            flyx_gen_params lg = g;
            const int n_d = std::min((*grp.widths)[i], static_cast<int>(grp.draft_tokens->size()));
            if (seq_pos + 1 + n_d <= seq_cap) {
              lg.drafts = grp.draft_tokens->data();
              lg.n_drafts = n_d;
              lg.drafts_at = seq_pos + 1;
            }
            ok = call(api->launch(rounds[i], seq, &lg)) && call(api->read(seq, &r));
            if (ok) seq_pos += std::max(1, int(r.n_tokens));
          } else {
            ok = call(api->launch(rounds[i], seq, &g));
            if (++in_flight == FLYX_MAX_IN_FLIGHT && ok) {
              ok = call(api->read(seq, &r));
              --in_flight;
            }
          }
        }
        while (ok && in_flight > 0) {
          ok = call(api->read(seq, &r));
          if (ok) --in_flight;
        }
        const double t = (os::now_ms() - t0) / timed;
        if (ok) {
          if (rep == 0 || t < best) best = t;
          if (with_se) rep_samples.push_back(t);
        }
      }
      if (ok) {
        if (with_se && !rep_samples.empty()) {
          const size_t n = rep_samples.size();
          double mean = 0.0;
          for (double v : rep_samples) mean += v;
          mean /= double(n);
          ms[i] = mean;
          if (n >= 2) {
            double ss = 0.0;
            for (double v : rep_samples) {
              const double d = v - mean;
              ss += d * d;
            }
            (*grp.se)[i] = std::sqrt(ss / (double(n - 1) * double(n)));
          }
        } else {
          ms[i] = best;
        }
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

bool time_rounds_at_long_context(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                                 const std::vector<flyx_plan*>& rounds, const std::vector<std::string>& labels,
                                 const std::vector<int32_t>& prompt, const std::vector<int32_t>& context, size_t plain,
                                 int reps, int verbose, uint64_t keep_free, std::vector<double>* round_ms,
                                 std::vector<double>* round_ms_se, std::vector<bool>* round_timed,
                                 std::vector<double>* round_ms_per_token) {
  const int longer = static_cast<int>(context.size());
  const int at_short = static_cast<int>(prompt.size());
  const std::string what = "round at " + std::to_string(longer) + " tokens";
  const bool with_se = round_ms_se != nullptr;
  const int eff_reps = with_se ? std::max(2, reps) : 2;
  std::vector<bool> timed_again;
  auto time_at = [&](const std::vector<int32_t>& tokens, const std::string& label, std::vector<double>* se_out) {
    std::vector<double> ms;
    time_rounds(api, bm, prefill, chunk, tokens,
                {{&rounds, &labels, label.c_str(), &ms, eff_reps, &timed_again, se_out}}, verbose, SIZE_MAX, keep_free);
    return ms;
  };
  std::vector<double> far_se;
  std::vector<double> at = time_at(context, what, with_se ? &far_se : nullptr);
  std::vector<bool> at_timed = timed_again;
  auto all_measured = [&] {
    if (round_timed->size() != at.size() || at_timed.size() != at.size()) return false;
    for (size_t i = 0; i < at.size(); ++i)
      if (!(*round_timed)[i] || !at_timed[i]) return false;
    return true;
  };
  bool plausible = plain >= round_ms->size() || (all_measured() && costs_plausible(*round_ms, at, plain));
  for (int again = 0; again < 2 && !plausible; ++again) {
    // A timing that failed again is no measurement (time_rounds' 1.0): the round keeps the one it has.
    // When SE tracking is active, update cost and SE together from the same timing group so they never mix.
    std::vector<double> near_se;
    const std::vector<double> near = time_at(prompt, "round (again)", with_se ? &near_se : nullptr);
    const std::vector<bool> near_timed = timed_again;
    std::vector<double> retry_far_se;
    const std::vector<double> far = time_at(context, what + " (again)", with_se ? &retry_far_se : nullptr);
    for (size_t i = 0; i < at.size(); ++i) {
      if (near_timed[i]) {
        const bool take_near = !(*round_timed)[i] || near[i] < (*round_ms)[i];
        if (take_near) {
          (*round_ms)[i] = near[i];
          if (with_se && i < round_ms_se->size() && i < near_se.size()) (*round_ms_se)[i] = near_se[i];
        }
      }
      (*round_timed)[i] = (*round_timed)[i] || near_timed[i];
      if (timed_again[i]) {
        at[i] = at_timed[i] ? std::min(at[i], far[i]) : far[i];
        at_timed[i] = true;
      }
    }
    plausible = all_measured() && costs_plausible(*round_ms, at, plain);
  }
  if (round_ms_per_token && longer > at_short) {
    round_ms_per_token->assign(at.size(), 0.0);
    for (size_t i = 0; i < at.size(); ++i)
      if (i < round_timed->size() && (*round_timed)[i] && i < at_timed.size() && at_timed[i])
        (*round_ms_per_token)[i] = std::max(0.0, (at[i] - (*round_ms)[i]) / double(longer - at_short));
  }
  return plausible;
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

int tree_depth(const int32_t* parents, int n_drafts) {
  int best = 0;
  for (int i = 0; i < n_drafts; ++i) {
    int depth = 1;
    int p = parents[i];
    for (int hops = 0; p >= 0 && p < i && hops < n_drafts; ++hops) {
      ++depth;
      p = parents[p];
    }
    if (depth > best) best = depth;
  }
  return best;
}

bool measure_drafter_acceptance(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                                const std::vector<std::vector<int32_t>>& prompts, const plan::Plans& plans,
                                int n_drafters, uint64_t keep_free, OffloadAcceptStats* out,
                                int chain_rounds_per_prompt, int tree_rounds_per_prompt) {
  *out = {};
  if (n_drafters <= 0 || prompts.empty() || plans.rounds.empty()) return false;
  out->chain_accepted.assign(static_cast<size_t>(n_drafters), 0);
  out->chain_trials.assign(static_cast<size_t>(n_drafters), 0);
  out->round_tok_sum.assign(plans.rounds.size(), 0.0);
  out->round_tok_sq_sum.assign(plans.rounds.size(), 0.0);
  out->round_samples.assign(plans.rounds.size(), 0);
  out->tree_depth.assign(plans.rounds.size(), 0);

  // Pick one representative chain plan per drafter (widest <= 4, else narrowest chain) and note warm-up rounds.
  std::vector<size_t> chain_probe(static_cast<size_t>(n_drafters), plans.rounds.size());
  std::vector<size_t> warmup_plan(static_cast<size_t>(n_drafters), plans.rounds.size());
  std::vector<size_t> tree_plans;
  for (size_t i = 0; i < plans.rounds.size(); ++i) {
    const int d = plans.drafters[i];
    if (d < 0 || d >= n_drafters) continue;
    const int w = plans.widths[i];
    if (w == 0) {
      warmup_plan[static_cast<size_t>(d)] = i;
      continue;
    }
    if (plans.drafter_trees[i]) {
      tree_plans.push_back(i);
      continue;
    }
    size_t& cur = chain_probe[static_cast<size_t>(d)];
    if (cur == plans.rounds.size()) {
      cur = i;
    } else {
      const int cw = plans.widths[cur];
      // Prefer the widest chain width <= 4 (more Bernoulli trials per round without excessive cold-expert overhead);
      // if all available chain widths exceed 4, pick the narrowest.
      const bool cur_ok = cw <= 4, cand_ok = w <= 4;
      if ((cand_ok && (!cur_ok || w > cw)) || (!cand_ok && !cur_ok && w < cw)) cur = i;
    }
  }

  size_t max_prompt = 0;
  size_t first_nonempty = prompts.size();
  for (size_t p = 0; p < prompts.size(); ++p) {
    if (!prompts[p].empty()) {
      if (first_nonempty == prompts.size()) first_nonempty = p;
      max_prompt = std::max(max_prompt, prompts[p].size());
    }
  }
  if (first_nonempty == prompts.size()) return false;

  Scratch scratch(api, bm, prefill, chunk, prompts[first_nonempty], keep_free, nullptr, nullptr, max_prompt);
  flyx_seq* seq = scratch.seq();
  if (!seq) return false;

  flyx_gen_params g{};
  g.limit = 0;
  flyx_round_result r{};
  int prompts_run = 0;

  for (size_t p = first_nonempty; p < prompts.size(); ++p) {
    if (prompts[p].empty()) continue;
    scratch.set_prompt(prompts[p]);
    if (!scratch.start(g)) continue;
    ++prompts_run;

    // Chain probes: one per active drafter.
    for (int d = 0; d < n_drafters; ++d) {
      const size_t idx = chain_probe[static_cast<size_t>(d)];
      if (idx >= plans.rounds.size()) continue;
      if (!scratch.start(g)) break;
      const size_t wu = warmup_plan[static_cast<size_t>(d)];
      if (wu < plans.rounds.size()) {
        if (api->launch(plans.rounds[wu], seq, &g) != 0 || api->read(seq, &r) != 0) continue;
      }
      for (int step = 0; step < std::max(1, chain_rounds_per_prompt); ++step) {
        if (api->launch(plans.rounds[idx], seq, &g) != 0 || api->read(seq, &r) != 0) break;
        const int w = r.n_drafts > 0 ? int(r.n_drafts) : plans.widths[idx];
        const int acc = std::clamp(int(r.n_accepted), 0, w);
        out->chain_accepted[static_cast<size_t>(d)] += acc;
        out->chain_trials[static_cast<size_t>(d)] += acc + (acc < w ? 1 : 0);
        if (r.stopped) break;
      }
    }

    // Tree plans: empirically measure tokens/round and tree depth directly on each tree plan.
    for (const size_t idx : tree_plans) {
      const int d = plans.drafters[idx];
      if (!scratch.start(g)) break;
      const size_t wu = warmup_plan[static_cast<size_t>(d)];
      if (wu < plans.rounds.size()) {
        if (api->launch(plans.rounds[wu], seq, &g) != 0 || api->read(seq, &r) != 0) continue;
      }
      for (int step = 0; step < std::max(1, tree_rounds_per_prompt); ++step) {
        if (api->launch(plans.rounds[idx], seq, &g) != 0 || api->read(seq, &r) != 0) break;
        const double tok = double(std::max(1, int(r.n_tokens)));
        out->round_tok_sum[idx] += tok;
        out->round_tok_sq_sum[idx] += tok * tok;
        out->round_samples[idx] += 1;
        if (r.n_drafts > 0)
          out->tree_depth[idx] = std::max(out->tree_depth[idx], tree_depth(r.parents, int(r.n_drafts)));
        if (r.stopped) break;
      }
    }
  }
  return prompts_run > 0;
}

double offload_t_crit(int timing_reps) {
  // One-sided 95% Student-t critical values for df = max(1, timing_reps - 1).
  static constexpr double kTable[] = {6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833};
  const int df = std::max(1, timing_reps - 1);
  if (df <= 9) return kTable[df - 1];
  return 1.645 + 1.67 / double(df);
}

OffloadDrafterEval evaluate_offload_drafter(const std::vector<int>& widths, const std::vector<int>& drafters,
                                            const std::vector<bool>& drafter_trees,
                                            const std::vector<int>& round_trunks, const std::vector<double>& round_ms,
                                            const std::vector<double>& round_se, const std::vector<bool>& round_timed,
                                            size_t plain_idx, double plain_ms_est, int n_drafters,
                                            const OffloadAcceptStats& stats, int timing_reps) {
  OffloadDrafterEval ev;
  const size_t n = widths.size();
  ev.keep_round.assign(n, true);
  ev.beats_reclaimed.assign(n, false);
  const int nd = std::max(0, n_drafters);
  ev.widest_kept_per_drafter.assign(static_cast<size_t>(nd), 0);
  ev.best_ms_per_tok_per_drafter.assign(static_cast<size_t>(nd), 0.0);
  ev.best_se_per_drafter.assign(static_cast<size_t>(nd), 0.0);

  if (plain_idx >= n || !round_timed[plain_idx] || round_ms[plain_idx] <= 0.0) {
    for (size_t i = 0; i < n; ++i) {
      if (drafters[i] >= 0 && drafters[i] < nd && widths[i] > 0) {
        ev.beats_reclaimed[i] = true;
        ev.widest_kept_per_drafter[static_cast<size_t>(drafters[i])] =
            std::max(ev.widest_kept_per_drafter[static_cast<size_t>(drafters[i])], widths[i]);
      }
    }
    for (int d = 0; d < nd; ++d)
      if (ev.widest_kept_per_drafter[static_cast<size_t>(d)] > 0) {
        ++ev.drafters_beating_reclaimed;
        ++ev.drafters_kept;
      }
    return ev;
  }

  const double plain_ms = round_ms[plain_idx];
  const double se_plain = (plain_idx < round_se.size() && round_se[plain_idx] > 0.0) ? round_se[plain_idx] : 0.0;
  const double t_crit = offload_t_crit(timing_reps);
  std::vector<bool> drafter_beats_reclaimed(static_cast<size_t>(nd), false);

  auto geom_tokens = [](int depth, int64_t accepted, int64_t trials, double* out_e, double* out_se) {
    const double p = std::clamp(double(accepted) / double(trials), 0.0, 1.0);
    double e = 1.0, p_pow = 1.0, de_dp = 0.0;
    for (int k = 1; k <= depth; ++k) {
      de_dp += double(k) * p_pow;
      p_pow *= p;
      e += p_pow;
    }
    // Jeffreys-smoothed binomial variance keeps a realistic SE even at boundary p=0 or p=1.
    const double nf = double(trials);
    const double var_p =
        ((double(accepted) + 0.5) * (double(trials - accepted) + 0.5)) / ((nf + 1.0) * (nf + 1.0) * (nf + 2.0));
    *out_e = e;
    *out_se = de_dp * std::sqrt(std::max(0.0, var_p));
  };

  for (size_t i = 0; i < n; ++i) {
    const int d = drafters[i];
    const int w = widths[i];
    if (d < 0 || d >= nd || w <= 0) continue;

    // Untimed or invalid timing: cannot prove slower, keep conservatively.
    if (!round_timed[i] || round_ms[i] <= 0.0) {
      ev.beats_reclaimed[i] = true;
      drafter_beats_reclaimed[static_cast<size_t>(d)] = true;
      ev.widest_kept_per_drafter[static_cast<size_t>(d)] =
          std::max(ev.widest_kept_per_drafter[static_cast<size_t>(d)], w);
      continue;
    }

    double exp_tok = 0.0, se_tok = 0.0;
    bool have_tok = false;
    const bool is_tree = i < drafter_trees.size() && drafter_trees[i];
    if (is_tree) {
      if (i < stats.round_samples.size() && stats.round_samples[i] >= 2) {
        const int m = stats.round_samples[i];
        exp_tok = std::max(1.0, stats.round_tok_sum[i] / double(m));
        const double var = std::max(0.0, (stats.round_tok_sq_sum[i] - double(m) * exp_tok * exp_tok) / double(m - 1));
        se_tok = std::sqrt(var / double(m));
        have_tok = true;
      } else {
        // Fallback when tree plan was not directly sampled: use trunk length or observed tree depth (never node count w).
        const int trunk = (i < round_trunks.size() && round_trunks[i] > 0) ? round_trunks[i] : 0;
        const int depth = trunk > 0 ? trunk : (i < stats.tree_depth.size() ? stats.tree_depth[i] : 0);
        if (depth > 0 && static_cast<size_t>(d) < stats.chain_trials.size() &&
            stats.chain_trials[static_cast<size_t>(d)] > 0) {
          geom_tokens(depth, stats.chain_accepted[static_cast<size_t>(d)], stats.chain_trials[static_cast<size_t>(d)],
                      &exp_tok, &se_tok);
          have_tok = true;
        }
      }
    } else if (static_cast<size_t>(d) < stats.chain_trials.size() && stats.chain_trials[static_cast<size_t>(d)] > 0) {
      geom_tokens(w, stats.chain_accepted[static_cast<size_t>(d)], stats.chain_trials[static_cast<size_t>(d)], &exp_tok,
                  &se_tok);
      have_tok = true;
    }

    if (!have_tok || exp_tok <= 0.0) {
      ev.beats_reclaimed[i] = true;
      drafter_beats_reclaimed[static_cast<size_t>(d)] = true;
      ev.widest_kept_per_drafter[static_cast<size_t>(d)] =
          std::max(ev.widest_kept_per_drafter[static_cast<size_t>(d)], w);
      continue;
    }

    const double ms_per_tok = round_ms[i] / exp_tok;
    const double se_t = (i < round_se.size() && round_se[i] > 0.0) ? round_se[i] : 0.0;
    const double sigma_draft = std::hypot(se_t / exp_tok, (round_ms[i] * se_tok) / (exp_tok * exp_tok));
    const double sigma_delta = std::hypot(sigma_draft, se_plain);

    auto& best_ms = ev.best_ms_per_tok_per_drafter[static_cast<size_t>(d)];
    if (best_ms == 0.0 || ms_per_tok < best_ms) {
      best_ms = ms_per_tok;
      ev.best_se_per_drafter[static_cast<size_t>(d)] = sigma_delta;
    }

    const double margin = t_crit * sigma_delta;
    const bool slower_than_reclaimed = ms_per_tok > plain_ms_est + margin && (ms_per_tok - plain_ms_est) > 1e-6;
    const bool slower_than_current = ms_per_tok > plain_ms + margin && (ms_per_tok - plain_ms) > 1e-6;

    if (!slower_than_reclaimed) {
      ev.beats_reclaimed[i] = true;
      drafter_beats_reclaimed[static_cast<size_t>(d)] = true;
    }
    if (!slower_than_current) {
      ev.widest_kept_per_drafter[static_cast<size_t>(d)] =
          std::max(ev.widest_kept_per_drafter[static_cast<size_t>(d)], w);
    } else {
      ev.keep_round[i] = false;
      ev.dropped_any = true;
    }
  }

  // Drop warm-up (width 0) rounds belonging to a drafter that lost all its drafting rounds.
  for (size_t i = 0; i < n; ++i) {
    const int d = drafters[i];
    if (d >= 0 && d < nd && widths[i] == 0 && ev.widest_kept_per_drafter[static_cast<size_t>(d)] == 0) {
      ev.keep_round[i] = false;
      ev.dropped_any = true;
    }
  }

  for (int d = 0; d < nd; ++d) {
    if (drafter_beats_reclaimed[static_cast<size_t>(d)]) ++ev.drafters_beating_reclaimed;
    if (ev.widest_kept_per_drafter[static_cast<size_t>(d)] > 0) ++ev.drafters_kept;
  }
  return ev;
}

OffloadLookupEval evaluate_offload_lookup(const std::vector<int>& given_widths, const std::vector<double>& lookup_ms,
                                          const std::vector<double>& lookup_se, const std::vector<bool>& lookup_timed,
                                          double plain_ms, double plain_se, bool plain_timed,
                                          double plain_ms_no_lookup, const std::vector<double>& plain_ms_at_cap,
                                          double hit_rate, int timing_reps) {
  OffloadLookupEval ev;
  const size_t n = given_widths.size();
  ev.keep_width.assign(n, false);
  if (n == 0) return ev;

  auto geom_expected = [](int w, double p) -> double {
    double e = 1.0, p_pow = 1.0;
    for (int k = 1; k <= w; ++k) {
      p_pow *= p;
      e += p_pow;
    }
    return e;
  };

  if (!plain_timed || plain_ms <= 0.0) {
    ev.keep_width.assign(n, true);
    ev.keep_any = true;
    for (int w : given_widths)
      if (w <= FLYX_MAX_ROWS - 1) ev.max_narrow_width = std::max(ev.max_narrow_width, w);
    return ev;
  }

  constexpr double kNarrowPrior = 0.75;           // accepted fraction of width, matching RoundChooser::lookup_accept_
  constexpr double kWidePrior = 1.0 - 0.25 / 16;  // matches RoundChooser::kLookPriorMisses / kLookPriorDrafts
  const double h = std::clamp(hit_rate, 1e-3, 1.0);
  const double se_plain = plain_se > 0.0 ? plain_se : 0.0;
  const double t_crit = offload_t_crit(timing_reps);
  const double t_plain_0 = std::clamp(plain_ms_no_lookup, 0.0, plain_ms);

  // First pass: evaluate narrow widths (<= FLYX_MAX_ROWS - 1) to find the passing narrow cap with the lowest
  // blended cost per token (accounting for both per-hit speed and permanent gather/graph VRAM displacement on misses).
  size_t best_narrow_idx = n;
  double best_passing_blend = std::numeric_limits<double>::infinity();
  bool have_timed_winner = false;
  for (size_t i = 0; i < n; ++i) {
    const int w = given_widths[i];
    if (w <= 0 || w > FLYX_MAX_ROWS - 1) continue;
    const bool timed = i < lookup_timed.size() && lookup_timed[i] && i < lookup_ms.size() && lookup_ms[i] > 0.0;
    if (!timed) {
      // Untimed width cannot be proven slower; keep conservatively only if no timed narrow width won.
      if (!have_timed_winner && w > ev.max_narrow_width) {
        ev.max_narrow_width = w;
        best_narrow_idx = i;
      }
      continue;
    }
    const double t_plain_cap =
        (i < plain_ms_at_cap.size() && plain_ms_at_cap[i] > 0.0) ? std::min(plain_ms, plain_ms_at_cap[i]) : plain_ms;
    const double scale = t_plain_cap / plain_ms;
    const double l_est = lookup_ms[i] * scale;
    const double se_l = (i < lookup_se.size() && lookup_se[i] > 0.0) ? lookup_se[i] * scale : 0.0;
    // Matches RoundChooser::candidates(): narrow lookup expects 1 + lookup_accept_ * w tokens per hit.
    const double exp_tok = 1.0 + kNarrowPrior * double(w);
    const double hit_ms_tok = l_est / exp_tok;
    const double sigma_delta_hit = std::hypot(se_l / exp_tok, se_plain);
    const bool slower_on_hit =
        hit_ms_tok > t_plain_cap + t_crit * sigma_delta_hit && (hit_ms_tok - t_plain_cap) > 1e-6;

    // Blend by token share h so the assumed copied-token fraction of the workload does not grow with width w.
    const double blend_ms_tok = h * hit_ms_tok + (1.0 - h) * t_plain_cap;
    const double penalty = std::max(0.0, t_plain_cap - t_plain_0);
    const double delta = h * (hit_ms_tok - t_plain_cap) + penalty;
    const double sigma_delta = h * sigma_delta_hit;
    const bool slower_than_disabled = delta > t_crit * sigma_delta && delta > 1e-6;

    if (ev.best_hit_ms_per_tok == 0.0 || hit_ms_tok < ev.best_hit_ms_per_tok) ev.best_hit_ms_per_tok = hit_ms_tok;
    if (ev.best_blended_ms_per_tok == 0.0 || blend_ms_tok < ev.best_blended_ms_per_tok)
      ev.best_blended_ms_per_tok = blend_ms_tok;

    if (!slower_on_hit && !slower_than_disabled) {
      const bool strictly_better = !have_timed_winner || blend_ms_tok + 1e-6 < best_passing_blend;
      const bool tie_narrower =
          have_timed_winner && std::abs(blend_ms_tok - best_passing_blend) <= 1e-6 && w < ev.max_narrow_width;
      if (strictly_better || tie_narrower) {
        have_timed_winner = true;
        best_passing_blend = blend_ms_tok;
        ev.max_narrow_width = w;
        best_narrow_idx = i;
      }
    }
  }

  if (ev.max_narrow_width == 0) {
    ev.keep_any = false;
    ev.dropped_any = true;
    return ev;
  }

  // Second pass: under the selected narrow cap (max_narrow_width), keep every narrow width <= max_narrow_width
  // that is not proven slower than plain decoding on a hit (narrower widths add zero extra gather rows), and keep
  // wide widths (> FLYX_MAX_ROWS - 1) only if FLYX_MAX_ROWS - 1 survived and they beat plain decoding at kWidePrior.
  const double t_plain_kept =
      (best_narrow_idx < plain_ms_at_cap.size() && plain_ms_at_cap[best_narrow_idx] > 0.0)
          ? std::min(plain_ms, plain_ms_at_cap[best_narrow_idx])
          : plain_ms;
  const double scale_kept = t_plain_kept / plain_ms;

  for (size_t i = 0; i < n; ++i) {
    const int w = given_widths[i];
    if (w <= 0) continue;
    if (w <= FLYX_MAX_ROWS - 1) {
      if (w > ev.max_narrow_width) {
        ev.dropped_any = true;
        continue;
      }
      const bool timed = i < lookup_timed.size() && lookup_timed[i] && i < lookup_ms.size() && lookup_ms[i] > 0.0;
      if (!timed) {
        ev.keep_width[i] = true;
        ev.keep_any = true;
        continue;
      }
      const double l_est = lookup_ms[i] * scale_kept;
      const double se_l = (i < lookup_se.size() && lookup_se[i] > 0.0) ? lookup_se[i] * scale_kept : 0.0;
      const double exp_tok = 1.0 + kNarrowPrior * double(w);
      const double hit_ms_tok = l_est / exp_tok;
      const double sigma_delta_hit = std::hypot(se_l / exp_tok, se_plain);
      const bool slower_on_hit =
          hit_ms_tok > t_plain_kept + t_crit * sigma_delta_hit && (hit_ms_tok - t_plain_kept) > 1e-6;
      if (!slower_on_hit) {
        ev.keep_width[i] = true;
        ev.keep_any = true;
      } else {
        ev.dropped_any = true;
      }
    } else {
      // Wide lookup rounds (> FLYX_MAX_ROWS - 1) only fire after full runs of FLYX_MAX_ROWS - 1.
      if (ev.max_narrow_width < FLYX_MAX_ROWS - 1) {
        ev.dropped_any = true;
        continue;
      }
      const bool timed = i < lookup_timed.size() && lookup_timed[i] && i < lookup_ms.size() && lookup_ms[i] > 0.0;
      if (!timed) {
        ev.keep_width[i] = true;
        ev.keep_any = true;
        continue;
      }
      const double l_est = lookup_ms[i] * scale_kept;
      const double se_l = (i < lookup_se.size() && lookup_se[i] > 0.0) ? lookup_se[i] * scale_kept : 0.0;
      const double exp_tok = geom_expected(w, kWidePrior);
      const double hit_ms_tok = l_est / exp_tok;
      const double sigma_delta_hit = std::hypot(se_l / exp_tok, se_plain);
      const bool slower_on_hit =
          hit_ms_tok > t_plain_kept + t_crit * sigma_delta_hit && (hit_ms_tok - t_plain_kept) > 1e-6;
      if (!slower_on_hit) {
        ev.keep_width[i] = true;
        ev.keep_any = true;
      } else {
        ev.dropped_any = true;
      }
    }
  }
  return ev;
}

}  // namespace flyx::spec
