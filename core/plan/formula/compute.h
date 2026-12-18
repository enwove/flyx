// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Compute: how long one leaf's work takes on one compute device (the CPU or any GPU, all described alike), and the
// calibrator that fits those devices' throughput curves to measured execution.
//
// Per leaf i on device d at slice rows s and context position u (a roofline, continuous in s and u):
//   c_i(d, s, u) = l_i + max( F_i(s, u) / v(d, op_i, q_i, s, u),  B_local(s, u) / v_mem(d) )
// l_i the op's launch overhead, F its flops, v the device's effective throughput for the op kind and weight dtype bucket
// (a piecewise-linear curve in rows, times a piecewise-linear factor in context), B_local the bytes it reads from the
// device's own memory and v_mem that memory's bandwidth.  Bytes a GPU reads in place from host memory are not here:
// they cross a link and are billed there (bandwidth.h, the tree timeline).
//
// Nothing in this header names a device model, a phase or a row threshold: which device wins for a given width falls out
// of the curves.  Plain C++; no search.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/plan/formula/topology.h"

namespace flyx::plan::formula {

enum class OpKind : uint8_t { kDense = 0, kMoe, kAttn, kRecurrent, kEmbedHead };
inline constexpr int kOpKinds = 5;

// A weight dtype's throughput class: 16 bits or wider, 8-bit, 4-bit or narrower.
enum class DtypeBucket : uint8_t { kWide = 0, k8Bit, k4Bit };
inline constexpr int kDtypeBuckets = 3;

// A piecewise-linear curve: linear between knots, flat beyond the ends.  Knots ascending in x.
struct PiecewiseLinear {
  std::vector<std::pair<double, double>> knots;  // (x, y)
  double at(double x, double empty_value) const;
};

// The effective flops per millisecond of one (op kind, dtype bucket) on one device: v(s) * f(u).
struct OpThroughput {
  bool set = false;
  PiecewiseLinear rows_curve;  // (slice rows, flops per ms)
  PiecewiseLinear ctx_factor;  // (context position, multiplier); no knots: 1
  double launch_ms = 0.0;      // l: the op's fixed overhead
  double flops_per_ms(double slice_rows, double ctx_pos) const;
};

struct ComputeDevice {
  std::string name;
  bool is_cpu = false;
  NodeId home_node = 0;      // the memory node it computes from (a GPU's device memory, host memory for the CPU)
  CopySet local_nodes = 0;   // every node it reads at v_mem without a link (the CPU: pinned and pageable host memory)
  double mem_bw_bps = 0.0;   // v_mem
  OpThroughput ops[kOpKinds][kDtypeBuckets];
  uint64_t version = 0;      // bumped each time a calibration is applied

  // The op's throughput; a bucket never set falls back to kWide, then to any set bucket of the op.
  const OpThroughput& op(OpKind kind, DtypeBucket dtype) const;
  bool reads_locally(NodeId node) const { return node < 32 && ((local_nodes >> node) & 1u); }
  // Every (op, bucket) gets the same flat throughput and launch overhead (a starting point before calibration).
  void set_flat(double flops_per_ms, double launch_ms);
};

struct LeafWork {
  OpKind op = OpKind::kDense;
  DtypeBucket dtype = DtypeBucket::kWide;
  double flops = 0.0;        // F(s, u)
  double local_bytes = 0.0;  // B_local(s, u): weights, K/V and activations read from the device's own memory
  double slice_rows = 1.0;
  double ctx_pos = 0.0;
};

// The roofline time c_i(d, s, u) in milliseconds.  No flops and no bytes: 0 (no launch either).  A throughput of 0 with
// flops to do: +inf.
double leaf_compute_ms(const ComputeDevice& device, const LeafWork& work);

// ---- calibration ----
//
// Measured windows come in two kinds: pure compute (the device ran kernels on local data, nothing else on its links)
// and mixed (host reads in place or copies contending on the same memory ran alongside).  Only pure windows fit the
// throughput curves; a mixed window's slowdown is the links' to explain, so it is counted apart and never folded into a
// curve.  Updates are staged and applied by commit(); a commit with hold_version set (a captured graph is being
// replayed) applies nothing and keeps every device's version, so a steady graph is never invalidated mid-run.

struct ExecTelemetry {
  int device = 0;  // index into the devices commit() is given
  OpKind op = OpKind::kDense;
  DtypeBucket dtype = DtypeBucket::kWide;
  double slice_rows = 1.0;
  double ctx_pos = 0.0;
  double flops = 0.0;
  double local_bytes = 0.0;
  double measured_ms = 0.0;
  bool mixed_window = false;  // host reads or transfers overlapped the window
};

class ComputeCalibrator {
 public:
  // alpha: the weight a new sample takes in a knot's running value (0 < alpha <= 1).
  explicit ComputeCalibrator(double alpha = 0.25) : alpha_(alpha) {}

  // Stages a pure, compute-bound sample (true); a mixed window, a sample without flops or time, or one the device's
  // memory bound explains (B_local / v_mem above the flops term) is not staged (false).
  bool ingest(const ExecTelemetry& sample, const std::vector<ComputeDevice>& devices);

  // Applies the staged samples to `devices` and bumps each changed device's version; returns the number applied.
  // hold_version: applies none, keeps them staged (0).
  int commit(std::vector<ComputeDevice>& devices, bool hold_version);

  size_t staged() const { return staged_.size(); }
  size_t mixed_windows() const { return mixed_; }
  // The running ratio measured / predicted over mixed windows (1: no contention seen).
  double mixed_slowdown() const { return mixed_ ? mixed_slowdown_ : 1.0; }

 private:
  struct Sample {
    int device;
    OpKind op;
    DtypeBucket dtype;
    double rows;
    double flops_per_ms;
  };
  double alpha_;
  std::vector<Sample> staged_;
  size_t mixed_ = 0;
  double mixed_slowdown_ = 1.0;
};

}  // namespace flyx::plan::formula
