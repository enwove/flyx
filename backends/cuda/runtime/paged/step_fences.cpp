// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/step_fences.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "backends/cuda/runtime/paged/fence_program.h"

namespace flyx::cuda::paged {
namespace {

// The step lists' releases, found by the piece they release.  They are grouped by object (a counting sort over the
// objects' range, or over their distinct ids where those are far apart), each group in step order; a large group is
// sorted by the rest of the key and searched.
class Releases {
 public:
  explicit Releases(const StepLists& lists) {
    for (int s = 0; s < int(lists.steps.size()); ++s)
      for (const StepPiece& pc : lists.steps[size_t(s)].release) all_.push_back({&pc, s, false});
    if (all_.empty()) return;
    std::vector<int>& ids = sparse_ids_;
    for (const Release& r : all_) ids.push_back(r.piece->object);
    const auto [low, high] = std::minmax_element(ids.begin(), ids.end());
    first_id_ = *low;
    size_t groups = size_t(int64_t(*high) - *low) + 1;
    if (groups <= 4 * all_.size() + 4096) {
      ids.clear();
    } else {
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      groups = ids.size();
    }
    group_off_.assign(groups + 2, 0);
    for (const Release& r : all_) ++group_off_[size_t(group_of(r.piece->object)) + 2];
    for (size_t g = 2; g < group_off_.size(); ++g) group_off_[g] += group_off_[g - 1];
    grouped_.resize(all_.size());
    for (uint32_t k = 0; k < all_.size(); ++k) grouped_[group_off_[size_t(group_of(all_[k].piece->object)) + 1]++] = k;
    for (size_t g = 0; g < groups; ++g)
      if (const auto group = members(int64_t(g)); group.size() > kScanned)
        std::sort(group.begin(), group.end(), [&](uint32_t a, uint32_t b) {
          return std::pair(key(*all_[a].piece), a) < std::pair(key(*all_[b].piece), b);
        });
  }

  // The first step at or after `from` that releases `pc`, every release of it at that step taken; -1: none.
  int take(const StepPiece& pc, int from) {
    const int64_t g = group_of(pc.object);
    if (g < 0) return -1;
    const auto group = members(g);
    const bool sorted = group.size() > kScanned;
    auto it = group.begin();
    if (sorted)
      it = std::partition_point(it, group.end(), [&](uint32_t k) { return key(*all_[k].piece) < key(pc); });
    int at = -1;
    for (; it != group.end(); ++it) {
      Release& r = all_[*it];
      if (key(*r.piece) != key(pc)) {
        if (sorted) break;
        continue;
      }
      if (r.step < from) continue;
      if (at >= 0 && r.step != at) break;
      at = r.step;
      r.taken = true;
    }
    return at;
  }

  // The releases no piece took, in the steps' order: visit(piece, step).
  template <class Visit>
  void each_left(Visit visit) const {
    for (const Release& r : all_)
      if (!r.taken) visit(*r.piece, r.step);
  }

 private:
  static constexpr size_t kScanned = 16;  // a group of more is sorted
  struct Release {
    const StepPiece* piece;
    int step;
    bool taken;
  };

  static std::tuple<size_t, size_t, size_t> key(const StepPiece& pc) { return {pc.offset, pc.arena_offset, pc.bytes}; }

  int64_t group_of(int object) const {  // -1: no release of it
    if (!sparse_ids_.empty()) {
      const auto it = std::lower_bound(sparse_ids_.begin(), sparse_ids_.end(), object);
      return it != sparse_ids_.end() && *it == object ? it - sparse_ids_.begin() : -1;
    }
    const int64_t g = int64_t(object) - first_id_;
    return g >= 0 && g + 2 < int64_t(group_off_.size()) ? g : -1;
  }
  std::span<uint32_t> members(int64_t g) {
    return {grouped_.data() + group_off_[size_t(g)], grouped_.data() + group_off_[size_t(g) + 1]};
  }

  std::vector<Release> all_;       // in the steps' order
  std::vector<uint32_t> grouped_;  // all_'s indices: group g's are [group_off_[g], group_off_[g + 1])
  std::vector<uint32_t> group_off_;
  std::vector<int> sparse_ids_;  // each group's object, sorted; empty: group g is object first_id_ + g
  int first_id_ = 0;
};

// The step lists' arena pieces as a pass description: a pull issued at step i is for step i + pull_ahead and read until
// the step that releases it; an allocation likewise; workspaces; write-backs (compute(i) writes them, a D2H reads
// them); a release not matching a pull or allocation is a read at its step.  A pull issued in the last pull_ahead
// steps is for a step past the pass: the description gets one virtual step after the last, whose compute reads those
// pulls and nothing else and which the executor does not run (nothing in the pass reads those bytes).  Each such pull
// is still ordered after every real compute that reads or writes its bytes.  Pieces with no arena offset (lent
// fixed-VA ranges) touch no arena byte and are left out.
struct PassReader {
  explicit PassReader(const StepLists& lists) : releases(lists), steps(int(lists.steps.size())) {
    pass.num_steps = steps;
    pass.pull_ahead = std::max(1, lists.pull_ahead);
    for (const StepPiece& pc : lists.pull_before_first) pull(pc, 0, -1);
    for (int s = 0; s < steps; ++s) {
      const StepEntry& st = lists.steps[size_t(s)];
      for (const StepPiece& pc : st.pull_for_next) pull(pc, s + pass.pull_ahead, s);
      for (const StepPiece& pc : st.allocate) {
        if (!pc.in_arena()) continue;
        const int released = releases.take(pc, s);
        add({s, pc.arena_offset, pc.bytes, PassPieceKind::kAllocate, std::max(s, released)});
      }
      if (lists.workspace_object >= 0 && st.has_workspace())
        add({s, st.workspace_arena_offset, st.workspace_bytes, PassPieceKind::kWorkspace});
      for (const StepPiece& pc : st.write_back)
        if (pc.in_arena()) add({s, pc.arena_offset, pc.bytes, PassPieceKind::kWriteBack});
    }
    releases.each_left([&](const StepPiece& pc, int s) {
      if (pc.in_arena()) add({s, pc.arena_offset, pc.bytes, PassPieceKind::kResident});
    });
  }

  void pull(const StepPiece& pc, int step, int issued_at) {
    if (!pc.in_arena()) return;
    if (step >= steps) {
      step = steps;  // the virtual one
      pass.num_steps = steps + 1;
      ++past_end;
    }
    const int released = step < steps ? releases.take(pc, step) : -1;
    add({step, pc.arena_offset, pc.bytes, PassPieceKind::kPull, std::max(step, released)}, issued_at);
  }
  void add(const PassPiece& piece, int issued_at = -1) {
    pass.pieces.push_back(piece);
    issuer.push_back(issued_at);
  }

  Releases releases;
  const int steps;
  PassDescription pass;
  std::vector<int> issuer;  // per piece, a pull's: the step that issues it (-1: pull_before_first)
  int past_end = 0;         // pulls for a step past the last one
};

class StepFencePlanner {
 public:
  explicit StepFencePlanner(const StepLists& lists)
      : lists_(lists), read_(lists), pull_after_(lists.steps.size(), -1), compute_after_(lists.steps.size(), -1) {}

  StepFencePlan plan() {
    StepFencePlan out;
    const FenceCompileResult compiled = compile_fence_program(read_.pass);
    if (!compiled.ok) throw std::runtime_error(compiled.error);
    const FenceProgram& p = compiled.program;
    const FenceVerifyResult verified = verify_fence_program(p);
    if (!verified.ok) throw std::runtime_error(verified.error);
    for (const FenceOp& op : p.ops)
      for (const FenceRef& wait : op.waits) {
        switch (op.kind) {
          case FenceOpKind::kPull: pull_waits(op, p.at(wait)); break;
          case FenceOpKind::kCompute: compute_waits(op, p.at(wait)); break;
          case FenceOpKind::kWriteBack: write_back_waits(p, op, p.index(wait)); break;
        }
      }
    out.fences = fences();
    out.ops = p.ops.size();
    out.waits = p.wait_count();
    out.clamped = read_.past_end;
    out.ok = true;
    return out;
  }

 private:
  [[noreturn]] static void refuse(const std::string& why) { throw std::runtime_error("fence program: " + why); }
  static std::string compute(int step) { return "compute(" + std::to_string(step) + ")"; }
  int issued_at(const FenceOp& pull) const { return read_.issuer[size_t(pull.source)]; }

  // A pull's batch is issued before its step: what it waits for must be over by then.
  void pull_waits(const FenceOp& pull, const FenceOp& before) {
    const int issued = issued_at(pull);
    const bool after_compute = before.kind == FenceOpKind::kCompute;
    if (before.step >= issued)
      refuse("the pull for step " + std::to_string(pull.step) + " issued at step " + std::to_string(issued) +
             " overwrites bytes " +
             (after_compute ? compute(before.step) + " still reads"
                            : "the write-back of step " + std::to_string(before.step) + " reads"));
    if (after_compute) pull_after_[size_t(issued)] = std::max(pull_after_[size_t(issued)], before.step);
  }

  void compute_waits(const FenceOp& op, const FenceOp& before) {
    if (op.step >= read_.steps) return;  // the virtual step
    if (before.kind == FenceOpKind::kWriteBack) {
      if (before.step >= op.step) refuse(compute(op.step) + " waits for a later write-back");
      compute_after_[size_t(op.step)] = std::max(compute_after_[size_t(op.step)], before.step);
    } else if (issued_at(before) > std::max(-1, op.step - read_.pass.pull_ahead)) {  // the latest batch it waits for
      refuse(compute(op.step) + " needs a pull issued at step " + std::to_string(issued_at(before)) +
             ", after the batch it waits for");
    }
  }

  void write_back_waits(const FenceProgram& p, const FenceOp& op, uint32_t i) const {
    const FenceOp& before = p.ops[i];
    if ((before.kind == FenceOpKind::kCompute ? before.step : issued_at(before)) > op.step)
      refuse("the write-back of step " + std::to_string(op.step) + " needs " + describe_op(p, i) + ", issued after it");
  }

  // Each step's waits, those an earlier one already implies left out.
  std::vector<StepFences> fences() {
    std::vector<StepFences> out(lists_.steps.size());
    int anywhere = -1;         // the latest write-back with no arena offset: it may read any byte of the arena
    int compute_ordered = -1;  // the latest compute the copy stream already waits for
    int copy_ordered = -1;     // the latest write-back the compute stream already waits for
    for (int s = 0; s < read_.steps; ++s) {
      const StepEntry& st = lists_.steps[size_t(s)];
      StepFences& f = out[size_t(s)];
      if (anywhere >= 0 && writes_arena(st)) compute_after_[size_t(s)] = std::max(compute_after_[size_t(s)], anywhere);
      if (compute_after_[size_t(s)] > copy_ordered)
        f.compute_after_writeback = copy_ordered = compute_after_[size_t(s)];
      if (pull_after_[size_t(s)] > compute_ordered) {
        f.pull_after_compute = compute_ordered = pull_after_[size_t(s)];
        out[size_t(compute_ordered)].record_compute = true;
      }
      const auto outside = [](const StepPiece& pc) { return pc.bytes && pc.arena_offset == kNoArenaOffset; };
      // A VMM release syncs on the compute.
      if (std::any_of(st.release.begin(), st.release.end(), outside)) f.record_compute = true;
      if (!st.write_back.empty()) {
        f.record_compute = true;
        compute_ordered = s;  // the write-backs wait for compute(s) on the copy stream, ahead of later pulls
      }
      if (std::any_of(st.write_back.begin(), st.write_back.end(), outside)) anywhere = s;
    }
    return out;
  }
  bool writes_arena(const StepEntry& st) const {
    const auto in_arena = [](const StepPiece& pc) { return pc.in_arena(); };
    return (lists_.workspace_object >= 0 && st.has_workspace()) ||
           std::any_of(st.allocate.begin(), st.allocate.end(), in_arena) ||
           std::any_of(st.write_back.begin(), st.write_back.end(), in_arena);
  }

  const StepLists& lists_;
  const PassReader read_;
  std::vector<int> pull_after_;     // per issuing step: the latest compute its pulls wait for
  std::vector<int> compute_after_;  // per step: the latest step whose write-backs its compute waits for
};

}  // namespace

StepFencePlan plan_step_fences(const StepLists& lists) {
  StepFencePlan plan;
  if (lists.steps.empty()) {
    plan.ok = true;
    return plan;
  }
  try {
    return StepFencePlanner(lists).plan();
  } catch (const std::runtime_error& why) {
    plan.error = why.what();
    return plan;
  }
}

}  // namespace flyx::cuda::paged
