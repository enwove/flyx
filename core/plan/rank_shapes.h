// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The 2D offload shape selector's first cut (P0): ShapeInputs -> ordered ShapePoints.
//
// A pure function: deterministic, no backend, no VMM. The caller measures the
// physics (per-row compute, link bandwidth, per-residency device/host bytes)
// and passes them in; the selector never sums weights itself, so the same
// ledger type later holds MTP tail layers, K/V and PLE rows. This cut only
// needs the existing model to be expressible: residency levels vary resident
// experts at a fixed layer count, and the link model prices their bytes.
//
// Objective (whole session time):
//   whole_ms = prefill_ms + switch_ms + decode_ms
//   prefill_ms = sum over passes max(compute_ms(pass_rows), link_bytes(pass)/rate)
//   decode_ms  = request_cost(shape, point, span, link).decode_ms
//   switch_ms  = pages_ms(|device - incumbent|, way) with an incumbent, else 0.
// The balance rule (free bytes a row = compute_ms(row) * rate) is the overlap
// above, not a filter: `covered` says whether every pass's link fit its free
// budget. Per-row compute is an input (PassCompute); nothing hardcodes it.
//
// Decode hard bound (where target_tok_s > 0):
//   round_link_bytes(at)/tokens_per_round <= rate/target_tok_s
// at the interval's ends and either side of the strata/device/QSA breaks
// (round_link_bytes is piecewise linear there). It is monotone in experts,
// so it acts as experts >= f(rows): infeasible candidates are dropped, then
// prefill speed is maximized among the feasible.
//
// Rows grid: multiples of the Class K quantum step = align rounded up from
// max(align, base_rows/4), capped at min(max_rows, prompt rounded up to step)
// (plus aligned PassCompute widths thereunder); every row satisfies align and
// the cap. Ranking: feasible only, cheapest whole_ms first; within
// (1+tie) of the cheapest the most layers/experts win, then the narrowest
// rows (kJointTie's rule); the rest follow by whole_ms with the same
// deterministic breaks. The list order is the fallback order: a rejected
// point's caller takes the next one.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/joint_fit.h"
#include "core/plan/pass_width.h"
#include "core/plan/request_plan.h"

namespace flyx::plan {

// One ranked shape: resident layers x experts per layer, and prefill rows.
struct ShapePoint {
  int layers = 0;
  int experts = 0;
  int rows = 0;
  double whole_ms = 0;
  double prefill_ms = 0;
  double decode_ms = 0;
  double switch_ms = 0;
  double link_bytes = 0;  // prefill link bytes the balance covers
  bool covered = true;    // every pass's link fit its free budget (or no compute)
  bool operator==(const ShapePoint&) const = default;
};
std::string shape_point_name(const ShapePoint& p);

// One residency level as the caller measured it (backend seq_size): the
// layer x expert matrix's bytes at this level, and the K/V placement the
// level was sized with. Future MTP tail layers, K/V and PLE rows share this
// ledger type; this cut varies experts at a fixed layer count.
struct ResidencyLevel {
  int layers = 0;             // MoE layers this level covers (constant today)
  int experts = 0;            // resident experts per layer
  uint64_t device_bytes = 0;  // weights + runtime on the device
  uint64_t host_bytes = 0;    // weights + runtime in host memory
  int device_positions = 0;   // exact K/V positions on the device
  int hosted_copies = 0;      // low-bit copies in host memory
  int strata_from = 0;        // AUTO switch (the context or past: all exact)
};

// One session's bill at the workload's context (backend seq_size).
struct SessionBill {
  uint64_t device_bytes = 0;
  uint64_t host_bytes = 0;
};

struct ShapeWorkload {
  int ctx = 0;                 // session context (placement's capacity)
  int prompt_start = 0;        // reused prefix before the fresh prompt
  int prompt_rows = 0;         // fresh prompt rows to prefill
  int decode_tokens = 0;       // expected output tokens
  int decode_rows = 1;         // decode rows a round (1 + drafts)
  double tokens_per_round = 1.0;
  double target_tok_s = 0;  // 0: no decode hard bound
};

struct ShapeInputs {
  JointShape shape;  // model: visits, routing, expert/KV bytes (uniform today)
  std::vector<ResidencyLevel> residency;  // caller-measured, any order
  uint64_t free_vram = 0;                 // device room for weights + session
  uint64_t host_budget = UINT64_MAX;      // host room for weights + session
  SessionBill session;
  struct Workspace {
    int rows = 0;
    uint64_t bytes = 0;
  };
  std::vector<Workspace> workspace;  // plan workspace by rows; missing: 0
  ShapeWorkload wl;
  LinkModel link;      // measured bandwidth and cold/other costs
  PassCompute compute;  // measured per-row compute curve (never hardcoded)
  int align = 1;        // backend prefill alignment (Class K)
  int base_rows = 0;    // load's prefill base (0: no base beyond align)
  int max_rows = 0;     // backend/session pass cap
  double tie = kJointTie;  // within (1+tie) of cheapest: more experts, narrower
  bool has_incumbent = false;
  int incumbent_layers = 0;
  int incumbent_experts = 0;
  uint64_t incumbent_device_bytes = 0;
};

// The rows grid rank_shapes prices (deterministic, sorted ascending).
std::vector<int> shape_row_grid(const ShapeInputs& in);

// All feasible shapes, cheapest first (winner + deterministic fallbacks).
// Empty where nothing is feasible or the inputs are degenerate.
std::vector<ShapePoint> rank_shapes(const ShapeInputs& in);

}  // namespace flyx::plan
