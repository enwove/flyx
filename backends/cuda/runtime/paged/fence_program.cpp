// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/fence_program.h"

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace flyx::cuda::paged {
namespace {

constexpr uint32_t kNone = ~uint32_t(0);

// The non-compute readers of a byte range since its last write, newest first, as persistent lists: a node is never
// changed once made, so ranges share them.
struct ReaderNode {
  uint32_t op = kNone;
  uint32_t next = kNone;
};

struct AccessSeg {
  uint32_t writer = kNone;
  uint32_t compute = kNone;  // the latest compute reader since the write (compute runs in step order, semantic order)
  uint32_t readers = kNone;  // head of the other readers' list (kNone: none)
};

// Who touched a range last: the latest writer, the latest compute reader and the other readers since.  The ops a new
// access must follow go to `deps`.
void touch(AccessSeg& s, bool write, uint32_t op, bool compute_reader, std::vector<ReaderNode>& nodes,
                  std::vector<uint32_t>& deps) {
  if (s.writer != kNone && s.writer != op) deps.push_back(s.writer);
  if (write) {
    if (s.compute != kNone && s.compute != op) deps.push_back(s.compute);
    for (uint32_t r = s.readers; r != kNone; r = nodes[r].next)
      if (nodes[r].op != op) deps.push_back(nodes[r].op);
    s = AccessSeg{op, kNone, kNone};
    return;
  }
  if (s.writer == op) return;
  if (compute_reader) {
    s.compute = op;
  } else if (s.readers == kNone || nodes[s.readers].op != op) {
    nodes.push_back({op, s.readers});
    s.readers = uint32_t(nodes.size() - 1);
  }
}

// Device bytes, coordinate-compressed: the distinct endpoints of all accesses (an LSD radix sort, 11 bits a pass, as
// many passes as the largest endpoint needs) cut the address space into intervals whose bytes every access covers whole
// or not at all.  Access k covers intervals [first[k], last[k]).
struct DeviceIntervals {
  std::vector<uint32_t> first, last;
  std::vector<AccessSeg> segs;

  void build(const std::vector<FenceAccess>& accesses) {
    struct End {
      uint64_t at;
      uint32_t tag;  // access index * 2 + (1: its end)
    };
    std::vector<End> ends, other;
    ends.reserve(accesses.size() * 2);
    uint64_t top = 0;
    for (size_t k = 0; k < accesses.size(); ++k) {
      const FenceAccess& a = accesses[k];
      if (a.lo >= a.hi) continue;
      ends.push_back({uint64_t(a.lo), uint32_t(2 * k)});
      ends.push_back({uint64_t(a.hi), uint32_t(2 * k + 1)});
      top = std::max<uint64_t>(top, a.hi);
    }
    other.resize(ends.size());
    constexpr int kBits = 11;
    for (int shift = 0; shift < 64 && (top >> shift) != 0; shift += kBits) {
      std::array<uint32_t, (1u << kBits) + 1> count{};
      for (const End& e : ends) ++count[((e.at >> shift) & ((1u << kBits) - 1)) + 1];
      for (size_t d = 1; d < count.size(); ++d) count[d] += count[d - 1];
      for (const End& e : ends) other[count[(e.at >> shift) & ((1u << kBits) - 1)]++] = e;
      ends.swap(other);
    }
    first.assign(accesses.size(), 0);
    last.assign(accesses.size(), 0);
    uint32_t rank = 0;
    for (size_t i = 0; i < ends.size(); ++i) {
      if (i > 0 && ends[i].at != ends[i - 1].at) ++rank;
      (ends[i].tag & 1u ? last : first)[ends[i].tag >> 1] = rank;
    }
    segs.assign(rank, AccessSeg{});
  }
  void access(uint32_t k, bool write, uint32_t op, bool compute_reader, std::vector<ReaderNode>& nodes,
              std::vector<uint32_t>& deps) {
    for (uint32_t j = first[k]; j < last[k]; ++j) touch(segs[j], write, op, compute_reader, nodes, deps);
  }
};

// Per-step lists of indices in index order (counting sort): bucket s is data[off[s], off[s + 1]).
struct StepBuckets {
  std::vector<uint32_t> off;
  std::vector<int> data;
  void reset(size_t steps) { off.assign(steps + 2, 0); }
  void count(int s, uint32_t n = 1) { off[size_t(s) + 2] += n; }
  void prefix() {
    for (size_t s = 2; s < off.size(); ++s) off[s] += off[s - 1];
    data.resize(off.back());
  }
  void put(int s, int value) { data[off[size_t(s) + 1]++] = value; }  // after prefix(): off[s+1] is s's fill cursor
  std::span<const int> of(int s) const { return {data.data() + off[size_t(s)], data.data() + off[size_t(s) + 1]}; }
};

// Why a description has no program.
struct Refused : std::runtime_error {
  explicit Refused(const std::string& why) : std::runtime_error("fence program: " + why) {}
};

class FenceCompiler {
 public:
  explicit FenceCompiler(const PassDescription& d) : d_(d) {}

  FenceProgram compile() {
    check();
    sort_pieces();
    make_ops();
    find_hazards();
    open_windows();
    order_streams();
    take_waits();
    return std::move(p_);
  }

 private:
  // The pieces of each step, by what they are to it.
  enum List { kPulled, kRead, kWritten, kWrittenBack, kLists };  // kRead, kWritten: by the step's compute

  static int last_use(const PassPiece& pc) { return pc.last_use < 0 ? pc.step : pc.last_use; }

  // The lists `pc` is in: visit(list, step).
  template <class Visit>
  static void each_use(const PassPiece& pc, Visit visit) {
    if (!pc.bytes) return;
    switch (pc.kind) {
      case PassPieceKind::kPull:
        visit(kPulled, pc.step);
        for (int s = pc.step; s <= last_use(pc); ++s) visit(kRead, s);
        break;
      case PassPieceKind::kAllocate:
        visit(kWritten, pc.step);
        for (int s = pc.step + 1; s <= last_use(pc); ++s) visit(kRead, s);
        break;
      case PassPieceKind::kWriteBack:
        visit(kWritten, pc.step);
        visit(kWrittenBack, pc.step);
        break;
      case PassPieceKind::kWorkspace: visit(kWritten, pc.step); break;
      case PassPieceKind::kResident: visit(kRead, pc.step); break;
    }
  }

  void check() const {
    if (d_.num_steps <= 0) throw Refused("a pass needs at least one step");
    if (d_.pull_ahead < 1) throw Refused("pull_ahead >= 1");
    for (size_t i = 0; i < d_.pieces.size(); ++i) {
      const PassPiece& pc = d_.pieces[i];
      const auto refuse = [&](const std::string& why) { throw Refused("piece " + std::to_string(i) + " " + why); };
      if (pc.step < 0 || pc.step >= d_.num_steps)
        refuse("has step " + std::to_string(pc.step) + " outside [0, " + std::to_string(d_.num_steps) + ")");
      if (pc.bytes > std::numeric_limits<size_t>::max() - pc.offset) refuse("overflows the address space");
      const bool kept = pc.kind == PassPieceKind::kPull || pc.kind == PassPieceKind::kAllocate;
      if (kept && (last_use(pc) < pc.step || last_use(pc) >= d_.num_steps))
        refuse("has last_use " + std::to_string(pc.last_use) + " outside [step, num_steps)");
    }
  }

  // Counting sorts: each step's lists in piece order.
  void sort_pieces() {
    for (StepBuckets& list : lists_) list.reset(size_t(d_.num_steps));
    for (const PassPiece& pc : d_.pieces) each_use(pc, [&](List list, int s) { lists_[list].count(s); });
    for (StepBuckets& list : lists_) list.prefix();
    for (size_t i = 0; i < d_.pieces.size(); ++i)
      each_use(d_.pieces[i], [&](List list, int s) { lists_[list].put(s, int(i)); });
  }

  // The ops in semantic order, each one's accesses appended before the next op is made.
  void make_ops() {
    size_t accesses = 0;
    for (const StepBuckets& list : lists_) accesses += list.data.size();
    p_.ops.reserve(size_t(d_.num_steps) + lists_[kPulled].data.size() + lists_[kWrittenBack].data.size());
    p_.accesses.reserve(accesses);
    for (int s = 0; s < d_.num_steps; ++s) {
      for (const int i : lists_[kPulled].of(s)) copy_op(FenceOpKind::kPull, FenceStream::kH2DCritical, s, i);
      begin_op(FenceOpKind::kCompute, FenceStream::kCompute, s, -1);
      cover(lists_[kRead].of(s), false);
      cover(lists_[kWritten].of(s), true);
      for (const int i : lists_[kWrittenBack].of(s)) copy_op(FenceOpKind::kWriteBack, FenceStream::kD2H, s, i);
    }
  }

  void begin_op(FenceOpKind kind, FenceStream stream, int step, int source) {
    FenceOp& op = p_.ops.emplace_back();
    op.kind = kind;
    op.stream = stream;
    op.step = step;
    op.source = source;
    op.access_begin = uint32_t(p_.accesses.size());
  }
  void access(size_t lo, size_t hi, bool write) {  // the last op's
    p_.accesses.push_back({lo, hi, write});
    ++p_.ops.back().access_count;
  }
  void copy_op(FenceOpKind kind, FenceStream stream, int step, int piece) {
    const PassPiece& pc = d_.pieces[size_t(piece)];
    begin_op(kind, stream, step, piece);
    access(pc.offset, pc.offset + pc.bytes, /*write=*/kind == FenceOpKind::kPull);
  }
  // A compute's reads (then its writes) as few ranges as cover the same bytes: the pieces a step reads sit side by
  // side in the arena, and one range per run of them keeps the hazard map's work per step small.
  void cover(std::span<const int> pieces, bool write) {
    spans_.clear();
    for (const int i : pieces) spans_.push_back({d_.pieces[size_t(i)].offset, d_.pieces[size_t(i)].bytes});
    std::sort(spans_.begin(), spans_.end());
    for (size_t k = 0; k < spans_.size();) {
      const size_t lo = spans_[k].first;
      size_t hi = lo;
      for (; k < spans_.size() && spans_[k].first <= hi; ++k) hi = std::max(hi, spans_[k].first + spans_[k].second);
      access(lo, hi, write);
    }
  }

  // Every op follows each earlier op that touched its bytes in a conflicting way: deps_of.
  void find_hazards() {
    DeviceIntervals device;
    device.build(p_.accesses);
    std::vector<ReaderNode> nodes;
    nodes.reserve(p_.accesses.size() * 2);
    dep_data_.reserve(p_.accesses.size() * 2);
    dep_off_.assign(p_.ops.size() + 1, 0);
    std::vector<uint32_t> deps;
    for (uint32_t i = 0; i < p_.ops.size(); ++i) {
      const FenceOp& op = p_.ops[i];
      deps.clear();
      for (uint32_t k = op.access_begin; k < op.access_begin + op.access_count; ++k)
        device.access(k, p_.accesses[k].write, i, op.stream == FenceStream::kCompute, nodes, deps);
      std::sort(deps.begin(), deps.end());
      deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
      dep_data_.insert(dep_data_.end(), deps.begin(), deps.end());
      dep_off_[i + 1] = uint32_t(dep_data_.size());
    }
  }
  std::span<const uint32_t> deps_of(uint32_t i) const {
    return {dep_data_.data() + dep_off_[i], dep_data_.data() + dep_off_[i + 1]};
  }

  // Each op's preferred window, raised to what its dependencies allow (so none is before one it waits for).  A compute
  // is issued at 2s and its token recorded at 2s+1.
  void open_windows() {
    for (uint32_t i = 0; i < p_.ops.size(); ++i) {
      FenceOp& op = p_.ops[i];
      const int preferred = op.kind == FenceOpKind::kPull        ? 2 * std::max(0, op.step - d_.pull_ahead)
                            : op.kind == FenceOpKind::kWriteBack ? 2 * op.step + 1
                                                                 : 2 * op.step;
      op.window = preferred;
      for (const uint32_t dep : deps_of(i)) {
        const FenceOp& o = p_.ops[dep];
        op.window = std::max(op.window, o.stream == FenceStream::kCompute ? o.window + 1 : o.window);
      }
      if (op.kind == FenceOpKind::kCompute && op.window > preferred)
        throw Refused("compute step " + std::to_string(op.step) + " depends on an op issued after it");
    }
  }

  // Each stream's ops in (window, semantic) order, and their sequence numbers.
  void order_streams() {
    for (uint32_t i = 0; i < p_.ops.size(); ++i) p_.stream_ops[size_t(p_.ops[i].stream)].push_back(i);
    const auto earlier = [&](uint32_t a, uint32_t b) { return p_.ops[a].window < p_.ops[b].window; };
    for (std::vector<uint32_t>& ops : p_.stream_ops) {
      if (!std::is_sorted(ops.begin(), ops.end(), earlier)) std::stable_sort(ops.begin(), ops.end(), earlier);
      for (size_t k = 0; k < ops.size(); ++k) p_.ops[ops[k]].seq = uint32_t(k) + 1;
    }
  }

  // The latest dependency on each other stream; those on its own are the stream's order.
  void take_waits() {
    for (uint32_t i = 0; i < p_.ops.size(); ++i) {
      FenceOp& op = p_.ops[i];
      std::array<uint32_t, kFenceStreamCount> latest{};
      for (const uint32_t dep : deps_of(i)) {
        const FenceOp& o = p_.ops[dep];
        if (o.stream == op.stream && o.seq >= op.seq)
          throw Refused(describe_op(p_, i) + " depends on later " + describe_op(p_, dep) + " of its own lane");
        if (o.stream != op.stream) latest[size_t(o.stream)] = std::max(latest[size_t(o.stream)], o.seq);
      }
      op.waits.reserve(size_t(std::count_if(latest.begin(), latest.end(), [](uint32_t seq) { return seq > 0; })));
      for (size_t s = 0; s < kFenceStreamCount; ++s)
        if (latest[s]) op.waits.push_back({FenceStream(s), latest[s]});
    }
  }

  const PassDescription& d_;
  FenceProgram p_;
  std::array<StepBuckets, kLists> lists_;
  std::vector<std::pair<size_t, size_t>> spans_;  // cover's: (offset, bytes)
  std::vector<uint32_t> dep_off_, dep_data_;  // op i's dependencies, sorted: dep_data_[dep_off_[i], dep_off_[i + 1])
};

}  // namespace

FenceCompileResult compile_fence_program(const PassDescription& d) {
  FenceCompileResult r;
  try {
    r.program = FenceCompiler(d).compile();
    r.ok = true;
  } catch (const Refused& why) {
    r.error = why.what();
  }
  return r;
}

FenceVerifyResult verify_acyclic(const FenceProgram& p) {
  FenceVerifyResult r;
  const size_t n = p.ops.size();
  // Structural checks first: every reference names an op.
  for (uint32_t i = 0; i < n; ++i) {
    for (const FenceRef& w : p.ops[i].waits) {
      if (!w.valid() || w.seq > p.stream_ops[size_t(w.stream)].size()) {
        r.ok = false;
        r.error = "fence program: " + describe_op(p, i) + " waits for " + stream_name(w.stream) + "#" +
                  std::to_string(w.seq) + ", which is no op";
        return r;
      }
    }
  }
  // Successors as flat arrays (two passes: count, fill).
  std::vector<uint32_t> succ_off(n + 1, 0), indeg(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    for_each_fence_edge_into(p, i, [&](uint32_t from, int) {
      ++succ_off[from + 1];
      ++indeg[i];
    });
  }
  for (size_t i = 0; i < n; ++i) succ_off[i + 1] += succ_off[i];
  std::vector<uint32_t> succ(succ_off[n]), fill(succ_off.begin(), succ_off.end() - 1);
  for (uint32_t i = 0; i < n; ++i)
    for_each_fence_edge_into(p, i, [&](uint32_t from, int) { succ[fill[from]++] = i; });
  r.order.reserve(n);
  for (uint32_t i = 0; i < n; ++i)
    if (!indeg[i]) r.order.push_back(i);
  for (size_t head = 0; head < r.order.size(); ++head) {
    const uint32_t u = r.order[head];
    for (uint32_t k = succ_off[u]; k < succ_off[u + 1]; ++k)
      if (--indeg[succ[k]] == 0) r.order.push_back(succ[k]);
  }
  if (r.order.size() == n) return r;

  // A cycle among the ops left: walk predecessors that are also left until one repeats.
  r.ok = false;
  std::vector<char> left(n, 0);
  for (uint32_t i = 0; i < n; ++i) left[i] = indeg[i] > 0;
  uint32_t at = 0;
  while (!left[at]) ++at;
  std::vector<int> seen_at(n, -1);
  std::vector<std::pair<uint32_t, int>> path;  // (op, class of the edge into the next one)
  while (seen_at[at] < 0) {
    seen_at[at] = int(path.size());
    uint32_t pred = at;
    int pred_cls = 0;
    for_each_fence_edge_into(p, at, [&](uint32_t from, int cls) {
      if (pred == at && left[from]) {
        pred = from;
        pred_cls = cls;
      }
    });
    path.push_back({at, pred_cls});
    at = pred;
  }
  // path[seen_at[at] ..] is the cycle, walked backwards (each op's predecessor follows it).
  std::vector<std::pair<uint32_t, int>> cyc(path.begin() + seen_at[at], path.end());
  std::reverse(cyc.begin(), cyc.end());
  static const char* kEdge[] = {"?", "wait", "lane order"};
  std::string text = "fence program: cycle (deadlock) through " + std::to_string(cyc.size()) + " ops: ";
  // cyc[k + 1].second is the class of the edge cyc[k] -> cyc[k + 1] (each entry carries the edge into it from the
  // next one walked); the last edge closes the cycle into cyc[0].
  for (size_t k = 0; k < cyc.size(); ++k) {
    r.cycle.push_back(cyc[k].first);
    const int cls = cyc[(k + 1) % cyc.size()].second;
    text += describe_op(p, cyc[k].first) + " -[" + kEdge[cls] + "]-> ";
  }
  text += describe_op(p, cyc.front().first);
  r.error = std::move(text);
  r.order.clear();
  return r;
}

FenceVerifyResult verify_issue_windows(const FenceProgram& p) {
  FenceVerifyResult r;
  for (uint32_t i = 0; i < p.ops.size(); ++i) {
    const FenceOp& op = p.ops[i];
    bool bad = false;
    uint32_t culprit = 0;
    for_each_fence_edge_into(p, i, [&](uint32_t from, int) {
      const FenceOp& o = p.ops[from];
      if (o.stream == FenceStream::kCompute && op.stream == FenceStream::kCompute) return;  // the stream's own order
      const int ready = o.stream == FenceStream::kCompute ? o.window + 1 : o.window;
      if (ready > op.window && !bad) {
        bad = true;
        culprit = from;
      }
    });
    if (bad) {
      r.ok = false;
      r.error = "fence program: " + describe_op(p, i) + " (window " + std::to_string(op.window) + ") waits for " +
                describe_op(p, culprit) + " (window " + std::to_string(p.ops[culprit].window) + ")";
      return r;
    }
  }
  return r;
}

FenceVerifyResult verify_fence_program(const FenceProgram& p) {
  FenceVerifyResult a = verify_acyclic(p);
  if (!a.ok) return a;
  FenceVerifyResult w = verify_issue_windows(p);
  if (!w.ok) return w;
  return a;
}

}  // namespace flyx::cuda::paged
