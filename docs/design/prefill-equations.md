<!-- Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0 -->

# Prefill equations

[The equations](../../core/plan/prefill_equations.h) use bytes, FLOPs and milliseconds.
[The planner](../../core/plan/unified_planner.cpp) supplies the width and rates.
[The placement code](../../core/plan/residency_solver.cpp) supplies the actual waits.
[The quote](../../core/plan/prefill_pricing.cpp) checks all passes including a short tail.

| Input | Source |
| --- | --- |
| Row count, starting position, split, active KV ranges | Request and pass manifests |
| GEMM and attention work, weight and activation traffic, launch count | Model step estimates at the requested geometry |
| Workspace and live row bytes | Intercept and slope from two manifests for ranking, actual step bytes for admission |
| GEMM rate at kernel width, attention rate, HBM, H2D, D2H, mapped reads, CPU staging and mapping costs | HardwareSpeeds including available online updates. Attention falls back to the GEMM rate when absent. |
| Resident objects, ownership, host tiers and three budgets | Current layout, decode layout and runtime snapshot |

Context length is known at each pass. Put it directly into the attention work and KV byte counts.
[Online measurements](../../core/plan/hardware_speeds.cpp) update the effective rates from completed work.
Isolated copies update link and staging bandwidth. Decode samples update HBM bandwidth.
Eligible prefill samples update the GEMM curve after subtracting modeled attention, held HBM time and the time of what
their kernels read in place from host memory, where those reads have the link to themselves (no copy or staging in the
window). A sample whose in-place reads, as priced, take longer than its GEMMs updates the mapped-read rate in their
place.
The attention coefficient remains an input to this fit. A missing sample leaves the previous rate in place.

## Width

For each supported width let G and A be GEMM and attention FLOPs, H the device bytes
read or written, B the H2D bytes, P the pageable subset, and s the streamed fraction of
weights. F and R are effective rates. L is launch time. A pass costs

    C = max(G / F_gemm(width) + A / F_attn, H / R_hbm) + L
    I = max(B / R_h2d, P / R_stage)
    E = C + max(0, I - s C)

When I <= s C there is no estimated stall. Otherwise exactly I - s C is exposed.
Missing stage throughput omits the staging estimate. Context enters the estimate through
the pass midpoint for KV bytes. The full quote uses per-step work at each actual position.

A pass after the first waits for its own publish: its bind maps the K granules of KV
its rows add, then binds its walk,

    U = U_fix + u K

A pass that shares its prompt's bind pays u K alone, and so does the first pass, whose
bind is the plan's allocation (every split pays for each granule once): one of the
shape's width after another shares where every K/V and recurrent state object stays on
the device (for the ranking, also where the prompt's KV fits beside the decode layout;
the quote counts K from each pass's own walk plan), but for the second pass after a
first bound under the plan's own shape, which binds the shared manifest itself.
U_fix is the running mean of measured later-pass publishes beyond their granules; u is the
backend's measured VMM map and access of a granule (a prior where the backend reports none).

A layout holding D bytes in budget V displaces clamp(D + arena - V, 0, D) bytes.
Use the current layout for retirement and the decode layout for reload. Transition time
includes copy and VMM costs. Let X = sum(E + U) and Y = entry + X + return.
Over the widths that appear to fit, minimize max(X / min(X), Y / min(Y)).
The minima belong to the same request. This minimizes the larger relative slowdown
across execution and end-to-end latency. Break ties by X, then Y. Verify one width; a layer-major one is quoted beside
the best pass-major width, as the ranking does not see what a layer-major pass repeats on every sub-pass (in-place
reads of cold weights, a drafter's context), and the better quote wins. A refused plan can require a narrower
or differently ordered pass. A short request below the minimum wide width first reuses the
decode layout if the complete plan fits.

A pass's arena is placed in the decode pool as it is bound (`RuntimeStateSnapshot::decode_pool`, the holes its updates
left included), and every candidate is priced there as its manifest names it (`plan::bound_pool_on`), the
projection `PlanAllocator::prepare` places the arena by: a fresh layout of the decode plan can show room past the
pool's end that the bound pool lacks.  Where the arena finds no range the kept slots leave, the plan gives up the layers
that open one, which the pass streams or reads in place and the decode after it copies in again, before the arena moves
the slots it keeps, which repacks the pool and copies every weight it moves twice.

## What is reused

A short prefill may use the published decode placement if its layout hash, resident keys,
KV mode, context bucket and budgets still agree. It builds the real prefill at the new
position and checks the whole split. Failure returns to the regular solver. The first
decode round still prices the current heat and rates. Measure its planning time separately.
Heat and the layout before it only order weights that compete for room. A decode layout
that holds every weight answers the same request from any later session, at any position of
its context bucket and under any larger device budget, with that session's keys in place of
the solved one's. It keeps the round price of the position that solved it, as the decode
cache keeps one price for a bucket. A smaller budget, another context bucket, host tier or
held weight, a position that reads a low-bit KV copy, and a native indexer's KV that the
previous layout hosted, or that a link faster than device memory could host, are solved.

For a tree whose session ID only stamps keys, equal manifest requests share metadata.
Changing only the session ID copies the metadata and recomputes every session key,
including fixed objects. A custom key forces a fresh build. Geometry, position, width
or indexing changes require a matching manifest. No cache contains KV values.

After a decode publish that leaves every weight in its pool slot, the CUDA backend publishes
a later plan without its weights if the plan keeps each one it names in that slot, puts its
arena over none and releases no host copy of one (`weights=stay` in the verbose publish line).
Bindings, contents and host tiers stay. The arena, KV, state and budgets are handled as in
any publish. Any other plan, a budget that cuts the pool below the slots, or a change to a
weight object since then takes the whole publish.

For a whole read-only weight of size B, consecutive uses at steps i and j share a binding
if the weight is held or j - pull_ahead <= i. Otherwise release it at i and pull B bytes
again for j. The cost of holding the gap is B * (j - i - 1) byte-steps. A host read
charges its mapped bytes at each use. Partial ranges and writes use interval accounting.

The staging FIFO records the oldest live allocation f[i] before each allocation i.
The byte cursor resets when f[i] = i. Otherwise the head is offset[f[i]]. Reclaim
order depends only on the transfer schedule, so checking ring capacity only needs
aligned sizes and these indices. Contiguous wrap can require more than the peak
live byte count. The capacity check remains necessary.

## Placement

For step i the streamed plan gives W[i] = max(0, ready[i] - deadline[i]) in ms.
For a weight of b bytes, let t = b / R_h2d for pinned memory or b / min(R_h2d, R_stage)
for pageable memory with a known rate. For N passes the estimated benefit is

    delta_move = new load - avoided retirement - avoided exposed decode reload
    gain = N sum_over_pull_jobs(min(t, W[i])) - delta_move
    priority = gain / b

Startup pulls share a single wait. Subtract each chosen copy from its remaining wait.
First cover mandatory host deficits, then keep positive gains in descending order.
For equal priorities, keep the object that avoids more pull jobs per byte of residency.
A break-even move may reduce execution time. Held rows share capacity across disjoint
lifetimes. Packing, shared bandwidth and tail preload make these estimates approximate.
Keep the proposed mask over a feasible streamed plan only if it wins the full quote
and does not increase the estimated pass time at the same width and depth.

Before load fixes the host tiers, a weight with zero time benefit can still free
host memory for a spilled weight. Let D be the decode pool peak, H the streamed
peak, R the extra live row bytes and B the bytes already selected. With a known
decode peak, the remaining space for this purpose is

    slack = max(0, D - H - R - B)

Only weights that release their host backing qualify. Stop when their bytes cover
the spill or no remaining weight fits. The full quote must show fewer pageable
bytes and stay within D when set. Once tiers are fixed, skip this rule.

## Depth and verification

Let S[u] be compute time before step u. For a transfer of t ms due at u,

    depth(u,t) = u - max{j <= u | S[j] <= S[u] - t}

Clip to the start if the prefix is too short. Account for pending write-backs and
startup mapping. Apply the same inverse to staging before the pull. Replay the derived
depths on the FIFO, then verify at most one deeper pair against the full quote.
Initial disk placement keeps the base ring. Its pool coexists with decode weights
before session allocation, and there is no pending pass to hide a transfer for yet.

Ordinary automatic planning never enumerates residency subsets. One fixed feasible
shape and depth with fixed tiers requires the streamed plan and at most one placement.
A staging ring or KV ownership change may require additional budget checks.
A diagnostic domain of up to 12 indivisible decisions can request subset certification.
The analytical plan makes no global
optimality or wall-clock guarantee.

## Reusing a placement

The [execution loop](../../core/exec/execution_loop.cpp) reads the live budget at
launch. An active decode plan is usable only when its complete solver key still
matches, including session, KV geometry and bucket, round width, routing version,
cost coefficients and memory limits. The allocator independently checks the
compiled binding. Successful publication records the hash of the previous
resident set once. Failure or invalidation prevents a stale active hit.

Short prompts can borrow the current weight decisions when the model tree and
geometry match. A session-scoped key is translated only for the placement lookup.
The actual pass uses its own KV, offsets, state and session ID. Custom keys require
a fresh solve. Within a solve, the price of a shape uses one budget reading.
Each published pass still checks live limits. Pricing and execution run the same
lifetime packer. Only execution needs copy commands and write-back overlap tuning.

## Uniform decode experts

For group g, let G[g,m] be the reduction in cold-access time in milliseconds
after keeping its first m experts. The existing per-layer cost model includes
the routed rows, bandwidth, host compute and gather overhead. Let V be available
device bytes after fixed charges, b the aligned bytes of one expert, and E the
number of eligible experts.

    delta[g,m] = G[g,m] - G[g,m-1]
    N          = min(E, floor(V / b))
    saved(V)   = sum of the N largest positive deltas
    KV cost(d) = saved(V) - saved(V - d)        for 0 <= d <= V

The [allocator](../../core/plan/steady_knapsack_dp.cpp) uses this rule only for
a full prefix curve with equal aligned sizes and decreasing or equal positive
marginal gains. Each prefix and the final capacity must round consistently on
the KV pricing grid. Stable order gives an exact tie to the earlier layer.
The curve is accumulated in layer order to preserve floating-point results.
A discontinuous gain, an ambiguous near tie, a sampled curve or a mixed cost
retains the grouped dynamic program and residual placement.

## Gated delta product rows

A gated delta product takes u = 3 delta steps a token. Its prefill pass
runs the chunked GDN recurrence on pseudo-rows: token t becomes rows 3t, 3t + 1
and 3t + 2 of one update each. Row 3t + j holds the token's key k_j, value v_j and
beta b_j. Row 3t holds its decay g, the others 0. Row 3t + 2 holds its q, the others 0.

    S = exp(g) S                        row 3t
    S = S + b_j (v_j - S k_j) k_j^T     row 3t + j, j = 0, 1, 2
    o = S q                             row 3t + 2

This is the token's step: one decay, then the three updates in order. A pass of R
tokens from position p runs 3R rows from position 3p. Class K (numerics.md) needs
chunk starts at multiples of 32. 3p is one exactly when p is, since 3 and 32 are
coprime. A snapshot at token s is the one at row 3s under the same condition. So
the prefill alignment and the checkpoints stay at 32 tokens.

With Rg = max(R, 64), the pass's scratch is the set at one update for 3 Rg rows,
then their outputs, 3 Rg nv dv floats (op_sizing::gdn_prefill_floats). The fused
pass writes the rows from the in-projection (gdp_conv_prep). A fusion=0 pass
spreads the token set of gdn_conv and gdn_prep into them (gdp_spread), which CUDA's
prefill_workspace_minimum reports beyond the models' sizing. Where gdn_chunk does
not run (gdn_chunk_device, other dims) the three-update recurrence runs token by
token on the token set.
