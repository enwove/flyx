// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Compute: how long one leaf's work takes on one compute device (the CPU or any GPU, all described alike).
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
  // Gate 4 contract (speculation never changes output): automatic CPU offload requires bit-exact arithmetic with the
  // GPU kernel (HardwareSpeeds::cpu_cold_bit_exact_with_gpu).  Defaults true for synthetic devices in unit tests.
  bool bit_exact_with_gpu = true;
  NodeId home_node = 0;      // the memory node it computes from (a GPU's device memory, host memory for the CPU)
  CopySet local_nodes = 0;   // every node it reads at v_mem without a link (the CPU: pinned and pageable host memory)
  double mem_bw_bps = 0.0;   // v_mem
  OpThroughput ops[kOpKinds][kDtypeBuckets];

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

}  // namespace flyx::plan::formula
