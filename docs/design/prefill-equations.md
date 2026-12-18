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
Eligible prefill samples update the GEMM curve after subtracting modeled attention and held HBM time.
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

A layout holding D bytes in budget V displaces clamp(D + arena - V, 0, D) bytes.
Use the current layout for retirement and the decode layout for reload. Transition time
includes copy and VMM costs. Let X = sum(E) and Y = entry + X + return.
Over the widths that appear to fit, minimize max(X / min(X), Y / min(Y)).
The minima belong to the same request. This minimizes the larger relative slowdown
across execution and end-to-end latency. Break ties by X, then Y. Verify one width. A refused plan can require a narrower
or differently ordered pass. A short request below the minimum wide width first reuses the
decode layout if the complete plan fits.

## What is reused

A short prefill may use the published decode placement if its layout hash, resident keys,
KV mode, context bucket and budgets still agree. It builds the real prefill at the new
position and checks the whole split. Failure returns to the regular solver. The first
decode round still prices the current heat and rates. Measure its planning time separately.

For a tree whose session ID only stamps keys, equal manifest requests share metadata.
Changing only the session ID copies the metadata and recomputes every session key,
including fixed objects. A custom key forces a fresh build. Geometry, position, width
or indexing changes require a matching manifest. No cache contains KV values.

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

The steady decode layout no longer runs this allocator by default: the tree
planner ([live bridge](../../core/plan/planner/live_bridge.cpp)) chooses its
residency by touch chance per byte, and KV cost(d) is read from the same value
order (the least valuable residents worth d bytes). The dynamic program stays
for a forced CPU expert split and for a planner refusal.
