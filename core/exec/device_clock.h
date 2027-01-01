// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The time of each job on the device, told from when the host launched it and when it found it done.
#pragma once

#include <algorithm>
#include <limits>
#include <mutex>
#include <optional>

namespace flyx::exec {

// One for each device, told of every round and prompt pass launched on it and of those found done, by any thread, in
// os::now_ms() milliseconds.  A job begins at its launch or as the one launched before it ends, whichever is later, so
// jobs beside each other share the wall time, none of it counted twice. A prompt can run concurrently with rounds of
// another session, even ones launched before it. No round gets a time while a prompt pass could share that interval.
//
// The host finds a job done some time after it ended: at the most the time since it last watched it, in which it did
// something else (a prompt's plan, a request admitted, another session's tokens).  That doubt about a job's end is one
// about the next one's start too.  A job has a time of its own where the job before it was found done and the doubt is
// no more than half of that time; whatever held the host up, or ran on the device unseen, leaves it without one.
class DeviceClock {
 public:
  struct Job {
    long place = 0;            // in the order of the launches; jobs launched together have one
    double launched_ms = 0.0;
    // The host watched it until then: it was launched, or a look at the device found it at work (kept_pace too).
    double watched_ms = 0.0;
    bool captured = false;  // a graph capture obscured the start of device work
  };
  struct Pass : Job {
    bool pending = false;
  };
  // Launched at `launched_ms`, the launch over now.
  Job launched(double launched_ms, double now_ms) {
    std::lock_guard<std::mutex> lock(mu_);
    return {.place = ++launched_, .launched_ms = launched_ms, .watched_ms = now_ms};
  }
  // Register before entering the backend: another thread may read a round during the call. A generation's successive
  // passes on the same session occupy one slot until the last is observed, even if it never polls between launches.
  void begin_pass(Pass* pass, double launched_ms) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!pass->pending) ++pending_;
    pass->pending = true;
    pass->place = ++launched_;
    pass->launched_ms = launched_ms;
  }
  // A generation can finish without reading its last pass (prefill only, scoring, cancellation or failure).
  void abandon(Pass* pass, double now_ms) {
    std::lock_guard<std::mutex> lock(mu_);
    end_pass(pass, now_ms);
  }
  // A launch immediately behind this job can account for time the host spent keeping pace with it.
  // An intervening prompt pass or another session's round could have held up the launch instead.
  void kept_pace(Job* job, const Job& behind) {
    // A look after the launch may already have found the job at work.
    if (behind.place != job->place + 1 || job->watched_ms >= behind.watched_ms) return;
    const double ms = behind.captured ? 0.0 : behind.watched_ms - behind.launched_ms;
    std::lock_guard<std::mutex> lock(mu_);
    job->watched_ms = std::min(behind.watched_ms, std::max(job->watched_ms, found_ms_) + ms);
  }
  // `job` is found done now by a host that turned to it at `asked_ms`, waiting from then on where it had to: the time
  // it took, if that is known.  Of jobs launched together the first found done has their time.
  // Each time a job is found done, by a batch's next session or as a pass's token is read, adds to how late.
  std::optional<double> found_done(const Job& job, double asked_ms, double now_ms) {
    std::lock_guard<std::mutex> lock(mu_);
    return found(job, asked_ms, now_ms, false);
  }
  std::optional<double> found_done(Pass& pass, double asked_ms, double now_ms) {
    std::lock_guard<std::mutex> lock(mu_);
    end_pass(&pass, now_ms);
    return found(pass, asked_ms, now_ms, true);
  }

 private:
  void end_pass(Pass* pass, double now_ms) {
    if (!pass->pending) return;
    pass->pending = false;
    --pending_;
    // A pass may finish after rounds launched behind it, leaving found_ms_ at the end of one of those rounds.
    last_pass_ms_ = std::max(last_pass_ms_, now_ms);
  }
  std::optional<double> found(const Job& job, double asked_ms, double now_ms, bool pass) {
    if (job.place < found_) return std::nullopt;  // it ended before one already found done
    const double from = std::max(job.launched_ms, found_ms_);
    const double took = std::max(0.0, now_ms - from);
    const double late = std::max(0.0, asked_ms - std::max(job.watched_ms, found_ms_));
    if (job.place > found_) {
      took_ms_ = 0.0;
      doubt_ms_ = job.place > found_ + 1 ? std::numeric_limits<double>::infinity()
                  : found_ms_ > job.launched_ms ? late_ms_
                                                : 0.0;
      late_ms_ = 0.0;
    }
    if (!pass && (pending_ || from < last_pass_ms_)) doubt_ms_ = std::numeric_limits<double>::infinity();
    took_ms_ += took;
    doubt_ms_ += late;
    found_ = job.place;
    found_ms_ = std::max(found_ms_, now_ms);
    late_ms_ += late;
    // A captured batch still marks the start of work behind it. None of its members has a known duration.
    return !job.captured && doubt_ms_ <= took_ms_ / 2.0 ? std::optional<double>(took) : std::nullopt;
  }

  std::mutex mu_;  // a leaf
  int pending_ = 0;            // sessions with a pass outstanding, independent of launch order
  double last_pass_ms_ = 0.0;  // the last time one of them finished
  long launched_ = 0;
  long found_ = 0;                      // the last job found done, ...
  double found_ms_ = 0.0;               // ... when, ...
  double late_ms_ = 0.0;                // ... at the most how long after it ended, ...
  double took_ms_ = 0.0, doubt_ms_ = 0.0;  // ... and the time of those launched with it, and the doubt about it
};

}  // namespace flyx::exec
