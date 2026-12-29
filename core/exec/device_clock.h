// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The time the device took for each of the jobs it runs one after another, told from when the host launched them and
// when it found them done.
#pragma once

#include <algorithm>
#include <limits>
#include <mutex>
#include <optional>

namespace flyx::exec {

// One for each device, told of every round and prompt pass launched on it and of those found done, by any thread, in
// os::now_ms() milliseconds.  A job begins at its launch or as the one launched before it ends, whichever is later, so
// jobs beside each other share the wall time, none of it counted twice.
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
  };
  // Launched at `launched_ms`, the launch over now.
  Job launched(double launched_ms, double now_ms) {
    std::lock_guard<std::mutex> lock(mu_);
    return {.place = ++launched_, .launched_ms = launched_ms, .watched_ms = now_ms};
  }
  // A launch immediately behind this job can account for time the host spent keeping pace with it.
  // An intervening prompt pass or another session's round could have held up the launch instead.
  void kept_pace(Job* job, const Job& behind, double ms) {
    // A look after the launch may already have found the job at work.
    if (behind.place != job->place + 1 || job->watched_ms >= behind.watched_ms) return;
    std::lock_guard<std::mutex> lock(mu_);
    job->watched_ms = std::min(behind.watched_ms, std::max(job->watched_ms, found_ms_) + ms);
  }
  // `job` is found done now by a host that turned to it at `asked_ms`, waiting from then on where it had to: the time
  // it took, if that is known.  Of jobs launched together the first found done has their time.
  // Each time a job is found done, by a batch's next session or as a pass's token is read, adds to how late.
  std::optional<double> found_done(const Job& job, double asked_ms, double now_ms) {
    std::lock_guard<std::mutex> lock(mu_);
    if (job.place < found_) return std::nullopt;  // it ended before one already found done
    const double took = std::max(0.0, now_ms - std::max(job.launched_ms, found_ms_));
    const double late = std::max(0.0, asked_ms - std::max(job.watched_ms, found_ms_));
    if (job.place > found_) {
      took_ms_ = 0.0;
      doubt_ms_ = job.place > found_ + 1 ? std::numeric_limits<double>::infinity()
                  : found_ms_ > job.launched_ms ? late_ms_
                                                : 0.0;
      late_ms_ = 0.0;
    }
    took_ms_ += took;
    doubt_ms_ += late;
    found_ = job.place;
    found_ms_ = std::max(found_ms_, now_ms);
    late_ms_ += late;
    return doubt_ms_ <= took_ms_ / 2.0 ? std::optional<double>(took) : std::nullopt;
  }

 private:
  std::mutex mu_;  // a leaf
  long launched_ = 0;
  long found_ = 0;                      // the last job found done, ...
  double found_ms_ = 0.0;               // ... when, ...
  double late_ms_ = 0.0;                // ... at the most how long after it ended, ...
  double took_ms_ = 0.0, doubt_ms_ = 0.0;  // ... and the time of those launched with it, and the doubt about it
};

}  // namespace flyx::exec
