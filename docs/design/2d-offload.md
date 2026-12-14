# 2D offload: speed-table placement

> This document records the earlier speed-table design. See [unified loading and request planning](weight-offload.md)
> for the current runtime and CLI. Its implementation (the L2 memory table, L3 pricing, L4 apply, the prefill borrow and
> the startup measurement) has been removed from the tree; the file and symbol names below are the code as it was.

Status: final, owner-approved 2026-12-05. This revision supersedes every
earlier revision of this document: the selector is speed-table based from end
to end, following the owner's confirmed `speed-table.md` v3 design note with
Round 3 amendments (2026-12-05; the canonical rules live there, this document
is the repo-side specification).

Design specification for the "2D offload" refactor. It changes no runtime
behavior: every new speed-table, layer-work, ranking, and lookup structure is
CPU-only in PR 1, and default output plus default telemetry stay
byte-identical.

Related documents: [offload-plan](offload-plan.md), [architecture](architecture.md),
[weight offload](https://github.com/enwove/flyx/blob/7672238f71cdd9bcd7590d9fd7bbd1231f5fb1ed/docs/design/weight-offload.md#prefill-loans), [numerics](numerics.md).

> Note: [offload-plan](offload-plan.md) specifies the `OffloadPlan`, `PlanPrices`
> (Section 5 fifth revision: direct pricing with interned programs, certified
> affine pieces, residue-indexed prefix sums, exact lower-bound pruning, and
> `SplitInput` — no 2D table), `pick_offload_plan`, `PickedPlan`,
> `NoPlanReason`, `OptimalityStatus`, `PickScratch`, `BakedState`, `CandidateSource`, `PassPricer`,
> `MoveCost`, `WorkKey`, `BatchKind`, and `ExpertTouchSource` model that
> supersedes the earlier request-level `Placement` / `BestCandidateTable` /
> `PlanTable` / `pick_candidate` / `PlacementChangeQuote` / `RequestWork` / `uniform_estimate`
> draft types below. [Section 15](#15-owner-approved-planner-interface-contract-2026-12-05) stays the outer
> L2/L3/L4 contract.

---

## 0. Summary

Weights form one matrix: layers on the height axis, experts on the width
axis. "Layer offload" and "expert offload" are the two directions of the
same matrix, and candidates move both at once: which layer groups go to
which tier, with which experts of those layers resident.

Each layer kind's arithmetic lives next to its model code (`layer_work` in
`models/`, taking L2 placement plus execution shape plus routing data through
one shared interface in `core/interfaces/`), and outputs an ordered list of
dependent stages. Measured transfer rates, fixed costs, and scoped measured
stage times live in `SpeedTable` (L1, `core/plan/speed_table.h`); optional
nominal peak rates live separately in `DiagnosticPeakRates` on `RankInputs`
solely for `MeasuredTimeDiff` diagnosis (zero effect on timing, ranking, gates,
authorization, or lookup keys). L3 takes work and `SpeedTable` and schedules
dependent stages in execution order. L2 quotes bytes, fit, and move
feasibility per candidate (`MemoryTable` issues `CandidateQuote`, enumerated
into `QuotedCandidate` via `CandidateSource`). L3 combines work with `SpeedTable`
through dependency-ordered stage scheduling (`PassPricer::pass_time` /
`passes_time` + `MoveCost::ms`), refuses any unmeasured compute stage scope
(no roofline fallback), builds the precompiled direct pricer (`PlanPrices`), and
serves microsecond zero-alloc lookups via `pick_offload_plan`. L4 applies the winning
quote. Only measurements (or provable conservative bounds) authorize execution.

Every executed pass used to need its own complete scoped timing; now complete
model inputs (`Model::layer_work` + scoped pass/interval quotes + scoped
`SpeedTable`) plus separate execution proof (measured elapsed time or proven
conservative bound + issued quote reference) guarantee it. Every pass prices its
own complete nonempty stage work: a layer covered by a pass with missing or
empty stages refuses, never ranks at 0 ms.

Standing rule (owner): reason from first principles. A measurement that
contradicts the physical model is a defect to root-cause and fix, never a
reason to fall back. `MeasuredTimeDiff` (`compared_with = narrower_pass` for
monotone/amortization violations within one scope, `compared_with = formula` for
measured versus formula at the same work, and `compared_with = combined_steps`
[pending owner confirmation] for whole-pass measurements outside the measured
spread against scheduled step sums) is that defect signal. A measured time faster
than the physical bus allows (`measured_ms < bytes / bus_rate`, or zero time
for nonzero work) contradicts physics: the candidate refuses, never authorizes.
Between measured exact points `(w_lo, t_lo)` and `(w_hi, t_hi)` inside ONE typed
`MeasurementSeries` (fixing `kernel` variant, device, precision, `cpu_threads`,
layer/stage, placement, and either exact `fixed_context_pos` or `fixed_rows`
while varying only `rows` or `context_length`) on the step's work axis `w`
(FLOPs where present, else bytes), two physical rules give a proven
conservative upper bound for authorization, gates, and ranking: rule (a)
`w1 < w2 => t(w1) <= t(w2)` (so `w < w_min => t(w) <= t(w_min)` and
`t(w) <= t(w_hi)`), and rule (b) `w1 < w2 => t(w2)/w2 <= t(w1)/w1` (so
`t(w) <= t(w_lo) * w / w_lo` and `w > w_max => t(w) <= t(w_max) * w / w_max`).
Equal FLOPs never transfer across different shapes/scopes/series, and a flat
`MeasuredStageSample` authorizes ONLY its exact observed point (the legacy
`is_proven_conservative_bound` path is deleted); beyond an exact observed point,
ONLY a typed `StageTimeBound` derived from a `MeasurementSeries` can authorize.
All `MeasurementSeries` entries sharing identical scope keys merge into ONE
logical series and are validated together (both during table indexing and during
ranking/lookup): if ANY pair across the logical series violates rule (a) or
rule (b), the whole series produces NO inferred bounds (exact observed points in
that series remain usable, and `MeasuredTimeDiff` stays emitted); unknown or
differing `kernel` variants never match or cross-bound.

Wait-less wall truth: a matching whole-pass wall measurement covering the exact
pass interval (exact context span and rows — never a sub-interval repricing a
wider interval) and the complete stage signature (every stage's device and
non-empty kernel declared and matching; incomplete signatures match nothing)
replaces that pass's scheduled steps once (whether slower or faster than the
step sum — measured truth wins), unless it is shorter than the pass's measured
transfer-bus floor (`bytes / measured_rate` on PCIe H2D/D2H, disk, shared RAM,
which rejects the wall sample, records `MeasuredTimeDiff`, and refuses as a
physics contradiction), while still recording the `combined_steps`
`MeasuredTimeDiff` diagnostic when beyond spread.

---

## 1. Four layers

| Layer | Decides | Never |
|---|---|---|
| Per-layer work `layer_work` (model code, `models/`) | Given L2 placement, rows `r`, context position `p`, and per-expert rows: the ordered dependent stages, each with device, precision, kernel, bytes, flops, and explicit cross-pass flags | Hardware rates; placement decisions |
| L1 `SpeedTable` (`core/plan/speed_table.h`) | Scoped measured stage times (`measured_stage_ms` with threads, devices, kernels, spread) plus measured transfer rates (`pcie`, `disk_read_bytes_per_ms`, `shared_ram_bytes_per_ms`) and fixed costs (`copy_start_ms`, `sync_ms`, `graph_capture_ms`) | Fit; choices; peak-rate roofline guesses |
| L2 MemoryTable (`core/plan/memory_table.h`, `CandidateSource`) | Bytes, fit, per-layer upload quotes (`LayerUploadQuote`), and residency move bytes per candidate (`CandidateQuote` / `QuotedCandidate`) | Speed |
| L3 pricing (`core/plan/pass_pricer.h`, `core/plan/move_cost.h`, `core/plan/plan_prices.h`) | Dependency-ordered pricing (time from measurement only; optional `DiagnosticPeakRates` for `MeasuredTimeDiff` only), unit pricing, compiled direct pricing (`PlanPrices`), `pick_offload_plan` | Layer-kind branches (zero `if kind` in L3); device access; roofline fallbacks |
| L4 `apply_candidate` | Applies the chosen `OffloadPlan` under its L2 quote | Re-ranking |

L1 (`SpeedTable`) and L2 are parallel inputs that never depend on each other;
only L3 combines them. Optional `DiagnosticPeakRates` (`diagnostic_peaks` on
`RankInputs`) is diagnostic-only and never enters `SpeedTable` or
`PlanPrices` / `WorkKey` keys. Routing statistics (`ExpertRowCounts`,
`rows_per_expert`) are not time and live outside both, filled while running and
bounded conservatively by the Section-6 physical upper bound (`ExpertTouchSource::physical_bound`,
tightened for pricing by >=2-unit mean series). The old `StartupMeasurements` is
replaced by `SpeedTable` and is gone.

### What each removed rule guaranteed, and what guarantees it now

- Old per-width compute/wall timing quotes priced passes directly, and old
  roofline heuristics estimated compute times from hardware peaks. Now
  every compute stage (`gpu` / `cpu`) takes time **only from measurement**
  (`measured_stage_ms` or proven conservative bound in `stage_time_bounds`); any
  unmeasured scope refuses and names the missing scope. Adding a layer kind
  touches only its model code; L1 and L3 do not change.
- The old cover inequality (`max(GPU, PCIe, CPU)`) was a lower bound. Now
  the pass price is the finish of the last scheduled stage, which the old
  bound can only undercut: first-layer upload and compute never overlap, and
  same-direction copies queue.
- Old overlap credit came from per-entry flags. Now overlap falls out of the
  schedule: independent stages share a timeline only where the resources are
  really shared, and host-RAM users serialize strictly while the concurrent
  rate is unknown.
- Old wall samples could price whole passes. Now whole-pass measurements never
  split into per-layer GPU time; a matching whole-pass wall sample covering
  the exact interval and complete stage signature replaces its scheduled steps
  once unless rejected by the pass's measured transfer-bus floor, and
  `measured_stage_ms` replaces exactly its declared stages, counted once.

---

## 2. One candidate: prefill + decode + the switches

`OffloadCandidate` names the execution identity and carries BOTH priced
placements (`prefill` and `decode`, kept distinct) plus the priced totals.
PR 2 owns `MemoryTable`, which will issue `CandidateQuote`. PR 1 defines the
minimal pricing input `CandidateQuote`: its one immutable `(epoch, quote_id)`
(string `quote_id`) binding every edge that will actually execute:

1. `current_to_prefill` (present whenever the current placement differs from
   prefill's),
2. `prefill`,
3. `prefill_to_decode` (present whenever prefill's placement differs from
   decode's),
4. `decode`.

Zero rate fields live on the workload, the phase quotes, the switch edges,
or the quote: measured stage times, transfer rates, and fixed costs live solely
in `SpeedTable` (optional peak rates live in `DiagnosticPeakRates` for
diagnostics only).

An `OffloadPlan` fixes `experts_per_layer`, `rows_per_pass`, `order`
(`PrefillOrder`: `pass_by_pass` / `layer_by_layer`), `cold_path`
(`ColdExpertPath`: `gpu_reads_ram` / `gpu_and_cpu` / `cpu`), and
`own_row_buffers`, while per-layer whole-layer residency (`gpu_layers`) and
KV boundaries (`kv_device_positions`) live in `BakedState::residency`
(`LayerResidency`).

Unit pricing (`price` / `price_detailed` in `core/plan/price.h`) prices one unit
for a `WorkKey` (rows and session for `single`, or a `std::span<const RequestShape>` for `fused_decode`)
with the filled KV lengths from `PlanState` via
`split_passes` + `PassPricer::passes_time` + `MoveCost::ms` around the unit's
complete pass list, including hot resident expert GEMMs (`r * top_k - T`) and
cold non-resident expert work (`D, T`).

Move cost (`MoveCost` in `core/plan/move_cost.h`) prices `move(R0 -> P)` and
`move(P -> R0)` using `residency_change_ms` on L2's `evict_bytes` and
`reload_bytes`, charging `graph_capture_ms` once when the destination plan
lacks a cached graph or the move invalidates graphs (never double-charged on
same-residency return).
Weight streaming waits on an L2-quoted `buffer_count` (`std::optional<int>`):
a missing or zero count refuses where any stage waits for a buffer.

---

## 3. Work: dependency-ordered stages

One pass runs `r` rows from context position `p`. Each layer emits its
`LayerWork.stages` in order; every stage waits for its `depends_on` and its
hardware timeline. L3 validates every stage (complete nonempty work, non-empty unique
`stage_id` and kernel, in-range non-self dependencies, finite non-negative
bytes and flops), builds the explicit cross-layer/cross-pass DAG, and runs
Kahn's topological sort: a cycle refuses the candidate, and an unfinished
dependency is never priced as `t = 0`. Cross-pass KV visibility uses explicit
typed flags on `WorkStage` (`reads_prior_pass_kv`, `writes_kv_for_next_pass`,
`is_weight_upload_group`): in pass `k > 0`, stages flagged as reading prior KV
wait for the previous pass's flagged write-back of the same layer. L3 never
interprets stage-name strings.

| Stage | Waits for |
|---|---|
| Weight upload (host to device) | A free weight-buffer slot (`buffer_count` from L2) |
| GPU front (attention QKV, GDN projections, router: produces the query/activations for CPU) | Weights arrived, previous layer's GPU work |
| QSA indexer scoring (sparse select) | GPU front |
| D2H (query/activations to host) | GPU front |
| CPU compute (cold experts, CPU attention segment) | D2H |
| GPU independent (GPU attention segment, GDN state update, hot experts) | GPU front; runs beside CPU compute |
| H2D (partial results to device, with merge state) | CPU compute |
| H2D (host-mapped KV the GPU reads) | GPU front |
| GPU merge (attention segments, cold results) | H2D plus the GPU-independent part |
| GPU rest (FFN/MoE tail, output) | Merge |
| KV write-back (new rows, counted ONCE) | This layer's new KV |

Rules the scheduler enforces, never a second lower bound:

- Layer 0's upload and GPU compute never overlap (compute depends on the
  upload); later uploads prefetch beside compute where a buffer slot is free.
- Same-direction copies queue on one timeline.
- CPU compute, PCIe copies, disk, and host staging all touch host RAM: while
  the concurrent rate is `unknown` they serialize on one shared host-RAM
  timeline; where `shared_ram_bytes_per_ms` is numerically known, RAM
  users reserve available bandwidth (full overlap where the combined demand
  fits, smooth contention slowdown below it, and never beating the physical
  bus limit `total_ram_bytes / shared_ram_bytes_per_ms`).
- Cross-pass KV visibility: pass `k > 0` attention waits for pass `k - 1`
  `kv_writeback` of the same layer (where present).
- Vertical streaming (`layer_by_layer`): across `K` prompt passes, a layer
  uploads weights ONCE (from pass 0's quote), runs all `K` passes' own
  compute (each pass's own chunk KV reads/writes included), then releases its
  buffer. `pass_by_pass` uploads per pass.
- Attention split late: the CPU segment's stage holds CPU compute ONLY
  (bytes, flops); delivery, partial return (with logsumexp/max merge state),
  host-mapped KV reads, and merge are separate stages, never added twice.
- Attention traffic and compute: attention pairs (`r*p + r*(r+1)/2` full causal,
  window, or sparse range where they apply) set `flops` (`4 * pairs * n_heads *
  head_dim`). `models/layer_work.cpp` keeps Q/O activation bytes (`2 * r *
  hidden * compute_bytes`), stage kernel identity, host-PCIe reads (`gpu_pcie_kv_bytes`
  / `gpu_pcie_kv_counted_by`), and CPU KV reads (`cpu_ram_kv_bytes` /
  `cpu_ram_kv_counted_by`), while omitting GPU VRAM KV read modeling (GPU compute
  times come solely from kernel-scoped measurements in `SpeedTable`, not VRAM
  bandwidth division).
- Disk-backed weights hop disk to host to device, each hop priced and spaced
  on its own timeline. Transfer sizes are L2's and never synthesized; missing
  quotes refuse.

Pass time is the finish of the last scheduled stage (or the matching whole-pass
wall sample where measured for that pass's full execution — measured truth
wins over step sums, replaced once). Decode is priced per interval from its own
round: `(round_ms / tokens_per_round)` times the interval length, summed. TTFT
is the first-token event per `core/exec/generation.cpp:247,256,644`: whether
a request emits a first token is decided independently of whether steady decode
rounds follow. TTFT prices the transition into prefill (`current_to_prefill`, if
any), plus the uncached prompt passes (or replay/tail recomputation for a
cached reply, even on a 1-token / first-token-only reply), plus any
pre-delivery transition (`prefill_to_decode` with `runs_before_first_token =
true`, such as pre-delivery borrow return) into both `ttft_ms` and `whole_ms`
even when zero steady decode rounds follow. Post-delivery transitions and
steady decode rounds stay excluded from TTFT.

### Stage duration

A compute stage (`gpu` / `cpu`) takes its duration **only from measurement**:
either via `measured_stage_ms` matching `phase` (prefill sample never prices a
decode round), device, precision, kernel, placement key, exact observed point
(`observed_*` where specified, else `min == max` on both context and rows — no
range proof flag), execution shape (`rows`, `cpu_threads`, dtype, kernel),
covered devices and kernels, a NON-EMPTY timing boundary naming exactly the
stage, and the exact layer; OR via a typed `MeasurementSeries` whose fixed inputs
and non-varying size axis match the query (`varies = rows` fixes
`fixed_context_pos`; `varies = context_length` fixes `fixed_rows`). Empty
timing boundaries and empty kernels never match anything. A matching
single-stage sample or series point prices directly; a matching whole-layer
sample (non-empty boundary and block kernel, at least two stages all present in
one layer with no duplicates, every covered stage's device/kernel/dtype/threads/
rows verified, convex dependency-safe subgraph) replaces its declared stages
ONCE collectively, scheduled only when ALL of the unioned footprint resources
and all external inputs are ready (never double-counted, honoring the
reservation finish on the measured-block path). A matching whole-pass wall
sample covering the exact pass interval (exact context span and rows — never a
sub-interval repricing a wider interval) and the complete stage signature (every
covered stage's device and non-empty kernel declared and matching; incomplete
signatures match nothing) replaces the pass's scheduled steps once (both when
slower and when faster than the step sum), unless it is shorter than the pass's
measured transfer-bus floor (which rejects the sample, records
`MeasuredTimeDiff`, and refuses as a physics contradiction). All
`MeasurementSeries` entries sharing identical scope keys merge into ONE logical
series: if any pair breaks rule (a) or rule (b), the whole logical series gives
NO inferred bounds (`StageTimeBound` is refused, exact points still work, and
`MeasuredTimeDiff` is emitted).

If a compute stage (`gpu` / `cpu`) has NO matching measurement or proven bound,
the candidate **refuses** as `"unmeasured scope"` naming `stage`, `layer`,
`device`, `precision`, `kernel`, `cpu_threads`, `phase`, and `placement` — there
is NO peak-rate roofline fallback.

Optional `diagnostic_peaks` (`DiagnosticPeakRates`) may be supplied alongside
`RankInputs` to compute a diagnostic roofline reference formula (`formula` /
`max(bytes / rate, flops / flops_per_ms)`) ONLY to emit `MeasuredTimeDiff`
(`compared_with = formula`) with the measured spread as bound (no fixed
percentage): with fewer than 2 samples only the ratio is reported with no
verdict, with 2 or more outside the spread a verdict is emitted (rank order
unchanged), inside the spread nothing is emitted. `diagnostic_peaks` NEVER
ranks, filters gates, authorizes, vetoes measured stage times, or keys lookup
tables; removing or scaling `diagnostic_peaks` leaves candidate times, order,
gates, and authorization strictly unchanged.

Transfer and barrier stages (`pcie_h2d`, `pcie_d2h`, `disk_read`, `host_ram`
sync) use the **same `MeasurementSeries` machinery** (`varies = bytes`), scoped
by transfer direction (`device`: `pcie_h2d`, `pcie_d2h`, `disk`,
`host_ram_stage`), `host_memory_class` (`pinned` or `pageable`), and optional
`link_id` (plus `PcieRates` measurement points merged into the corresponding
logical transfer series, and measured fallback `disk_read_bytes_per_ms` /
`shared_ram_bytes_per_ms`, plus measured fixed costs `copy_start_ms` /
`sync_ms` — each requiring `TimeCountedBy::measurement`; missing or
non-measurement refuses as an `unmeasured scope`). Copy time = `latency +
bytes / bandwidth`, so the exact same two physical rules apply on `bytes`:
rule (a) `b1 < b2 => t(b1) <= t(b2)`, rule (b) `b1 < b2 => t(b2)/b2 <= t(b1)/b1`,
yielding `t(b) <= min(t(b_hi), t(b_lo) * b / b_lo)` between measured neighbours,
`t(b) <= t(b_max) * b / b_max` above `b_max`, and `t(b) <= t(b_min)` below
`b_min`. A transfer size reached only by bounding or extrapolation (e.g.,
`100 MB` from a `1 MB` point) is a **typed bound** carrying its
`StageTimeBound` + `bound_from_samples`, **NEVER** tagged or reported as
`"measured"` (`TimeCountedBy::measurement` applies to exact observed sizes
only). Contradictions violating rule (a) or rule (b) anywhere across a logical
transfer series (including split entries with identical scope keys) disable
inferred bounds for the whole transfer series and emit `MeasuredTimeDiff`.
**PR 3 requirement:** the boot probe must measure transfers at the real sizes
used (one expert, one layer, the largest batch copy).

Zero time for nonzero work, or measured time faster than a measured physical bus
floor (`measured_ms < bytes / measured_bus_rate`), refuses as a `"physics
contradiction"`, never authorizes.

---

## 4. Hardware rates, scoped times, and routing statistics

`SpeedTable` records scoped measured stage times (`measured_stage_ms` with
threads, devices, kernels, `sample_count` and `spread_ms`, empty in PR 1,
filled while running in PR 3) together with measured transfer rates and fixed
costs (`PcieRates pcie`, `SpeedTableValue disk_read_bytes_per_ms`,
`shared_ram_bytes_per_ms`, `copy_start_ms`, `sync_ms`, `graph_capture_ms`).
`DiagnosticPeakRates` (`diagnostic_peaks` on `RankInputs`, optional) carries
nominal `vram_bytes_per_ms`, `gpu_flops_per_ms` (at `gpu_flops_dtype`),
`ram_bytes_per_ms`, and `cpu_flops_per_ms` (at `cpu_flops_dtype`) solely for
`DiagnosticPeakRates` diagnosis. `ExpertTouchSource::physical_bound` provides
the sole upper bound for fit/buffers/workspace (`uniform_estimate` is deleted),
while `expert_touch` prices from >=2-unit router means clipped by `physical_bound`.

`measured_stage_ms` matching: same phase, device, precision, kernel, placement
key, exact observed context/rows point, execution shape (`cpu_threads`, dtype,
kernel), covered devices and kernels, non-empty timing boundary and block
kernel, and exact layer; empty boundary or empty kernel never matches; a
short-context sample never replaces a long-context stage; a whole-layer sample
declares every stage it covers with per-stage devices/kernels and counts them
once; a matching whole-pass wall sample (exact interval and complete stage
signature with every covered stage's device and non-empty kernel) replaces its
scheduled steps once unless rejected by the pass's measured transfer-bus floor
(recording `combined_steps` `MeasuredTimeDiff` when beyond the measured spread
or contradicting the floor). Gaps are diagnostics to locate, never a reason to
edit the arithmetic, never veto valid measurements, and never drive retreat or
fallback.

Estimates rank labeled `has_estimates = true`. Capacity, move, return, and KV
bytes are L2's: estimates never fill them, and unknown capacity/move/return
refuses. Unknown required transfer/launch/sync/capture cost refuses. Host-PCIe
and CPU KV access partitions carry independent counts (`gpu_pcie_kv_counted_by`,
`cpu_ram_kv_counted_by`): observing one partition never tags the other or the
whole pattern measured; either partition estimated blocks authorization. Execution
gates (`min_tokens_per_second`, chat decode at most 1% slower, chat TTFT at most
5% slower against the same chat baseline) filter and key the lookup; every gate
input is validated (negative or non-finite refuses everything), and the TTFT
bar binds even with a cached (empty) prompt. `authorized_for_execution` holds
only where ALL of these prove it: an issued quote reference (`epoch > 0`,
non-empty `quote_id`), non-estimated bytes/routing/host/cpu access, every
executed stage and switch edge priced by matched elapsed-time samples or an
explicit zero move (a proven conservative bound certifies a measured time; zero
time for nonzero work or faster than a measured bus floor refuses as a physics
contradiction), and all gates passing.

---

## 5. Switching and the lookup table

A `PlacementChangeQuote` proves feasibility directionally: coexistence peak,
download/upload bytes, return bytes, drain/rebuild/graph-capture needs, and
— where KV does not stay in place — the KV download, KV upload, and KV
staging sizes; unknown capacity, peak, move, return, or KV refuses. Switch
time is move bytes over their directional `SpeedTable` PCIe rates plus
drain/rebuild capture, or the edge's measured elapsed time where L2 measured
it (zero time for nonzero moves, or faster than the measured bus floor, refuses
as a physics contradiction). Whole-session time is `prefill + switch + decode +
future requests`, with the return priced beside the plan that incurs it.
Post-prefill requote needs a bound L2-issued `(quote_id, epoch)` for the new
edge (`prefill -> new decode`) and decode scope: missing, unbound, wrong
epoch, or mismatched refuses. `IssuedQuote` binds the `HostMemoryClass`
(`pinned` or `pageable`) of EVERY transfer — both in `prefill_to_decode`
(`download_memory_class`, `upload_memory_class`, `kv_download_memory_class`,
`kv_upload_memory_class`) and in every decode stage (`BoundStageBill::host_memory_class`)
— so any pinned <-> pageable change invalidates the quote and refuses the
replacement.

Anti-flap (`evaluate_switch`, returning `SwitchSaving`): "next stretch" is the explicit remaining
stretch (`remaining_tokens > 0`) from this legal switch point to the next
reselection boundary or request end; with no workload distribution, the
shortest justified remaining work, never the output cap. Switch only where
`conservative_net_saving = (stay - switch_plan) - switch - incremental_return - estimate_error > 0`,
where `incremental_return` excludes any return already inside `switch_ms`
(zero double deduction). Every numeric input is validated: any negative or
non-finite input (in particular a negative `estimate_error_ms`) invalidates
instead of passing. Nailed by three cases: short requests never switch,
mid-request bucket crossings switch once, no switch back afterwards.

`PlanPrices` (`core/plan/plan_prices.h`) is the immutable background-built
direct pricer (replacing the retired `PlanTable` 2D cell-bisection table) for
`BatchKind::single` (one instance per distinct per-layer KV split among the open
sessions), invalidating whenever `BakedState` (`R0` per-layer residency, open
session KV layouts, `MemoryTable` version, `SpeedTable` version, `cpu_threads`,
drafter config, `cached_graph_plans`) changes. `PlanPrices::build` merges
equivalent candidates, interns bare programs preserving layer order, compiles
per-width run profiles as certified affine pieces (when fixed DAG + affine
primitives + single critical witness path hold) or residue-indexed prefix sums,
precompiles hot decode scalar profiles (`1..FLYX_MAX_ROWS`), declares per-segment
tail coverage under strict two-rule non-extrapolation, and precomputes move and
graph-capture costs. `BatchKind::fused_decode` has no `(R, A)` summary key:
`pick_offload_plan(prices, key, split_input, scratch)` prices the stay cold paths
(width equal to launch rows, never split) and any move candidate whose round-trip
move cost is below the best stay price directly from `WorkKey::requests`
(`std::span<const RequestShape>`) into caller-owned `PickScratch` with zero
allocation. `pick_offload_plan` returns `PickedPlan { plan, no_plan, optimality }`,
with explicit `NoPlanReason` refusal and zero clamping or fallback.

---

## 6. PR plan

- **PR 1 (this PR):** the spec rewritten around the speed table;
  `SpeedTable`, `LayerWork` plus per-layer `layer_work` beside QSA, GQA,
  dense FFN, and MoE model code; `ExpertRowCounts`; dependency-ordered L3
  pricing; `BestCandidateTable` / `pick_candidate`; anti-flap; fake-quote
  CPU tests; the local lookup benchmark. CPU-only, zero runtime behavior
  change.
- **PR 2:** `MemoryTable` issuing `CandidateQuote` (bytes, fit, and switch
  feasibility per candidate from the target-bound matrix); the disk read
  rate moves into `SpeedTable`; estimates rank labeled while capacity,
  return, and execution gates keep their rules.
- **PR 3:** boot measurement (measuring transfers at the real sizes used: one
  expert, one layer, the largest batch copy), fill-while-running
  (`measured_stage_ms`, router counts), cold experts on CPU, borrow/return
  between prefill and decode, then CPU attention.

---

## 7. Names

Types are `CamelCase`; fields, functions, and files are `snake_case`. No
`source`/`evidence`/`provenance` in public names; PCIe traffic uses `pcie`.

| Type (CamelCase) | Meaning |
|---|---|
| `SpeedTable` | Scoped measured stage times (`measured_stage_ms`), typed 1D `measurement_series` (`MeasurementSeries`), plus measured transfer rates and fixed costs (`pcie`, `disk_read_bytes_per_ms`, `shared_ram_bytes_per_ms`, `copy_start_ms`, `sync_ms`, `graph_capture_ms`); replaces `StartupMeasurements` |
| `MeasurementSeries` | Typed 1D series fixing every timing input except one size axis (`varies`: `rows`, `context_length`, or `bytes`); entries with identical scope keys merge into one logical series and invalidate all inferred bounds if any pair violates rule (a) or (b) |
| `LogicalMeasurementSeries` / `SeriesContradiction` / `TwoRuleSeriesBound` | Merged per-scope-key series index (`build_measurement_series_index`) and shared two-rule bound evaluator (`evaluate_two_rule_series_bound`) |
| `HostMemoryClass` (`pinned` / `pageable`) | Host memory class scoping transfer series (`MeasurementSeries::host_memory_class`), `LayerUploadQuote::weight_pageable_host`, and `LayerPlacementInput::weight_pageable_host` |
| `QuoteIssuer` / `QuoteIssuerTestAccess` | Sealed (`final`, private ctor/methods) L2 quote authority in `MemoryTable`; apply-time authority comes from L2's live re-validation in `check_plan` / `apply_plan` |
| `DiagnosticPeakRates` | Optional nominal peak rates for `MeasuredTimeDiff(formula)` diagnosis only |
| `TimeCountedBy` (`measurement` / `physics_estimate` / `unknown`) | How a scoped value was established |
| `SpeedTableValue` | One labeled scoped value |
| `BytesCountedBy` (`backend_formula` / `measurement` / `estimate` / `bound`) | How bytes, routing, or access counts were established (`bound` proves physical / two-rule bounds) |
| `WorkPhase` (`prefill` / `decode`) | Which phase a sample or quote prices |
| `ColdExpertPath` (`gpu_reads_ram` / `gpu_and_cpu` / `cpu`) | Which device computes an offloaded expert's work |
| `PrefillOrder` (`pass_by_pass` / `layer_by_layer`) | Which order a candidate's passes run in |
| `OffloadPlan` | One unit execution plan (`experts_per_layer`, `rows_per_pass`, `cold_path`, `order`, `own_row_buffers`); replaces `Placement` |
| `BakedState` | State baked into a `PlanPrices` build (`residency`, `session_kv_layouts`, versions, `cpu_threads`, `drafter_config`, `split_rules`, `layer_static`, `layer_upload_quotes`, `move_bytes`, `cached_graph_plans`) |
| `LayerResidency` | Per-layer residency (`dense_on_device`, `resident_experts`, `kv_device_positions`) |
| `BatchKind` (`single` / `fused_decode`) | Discrete batch kind on `WorkKey`, `MeasurementSeries`, `TimeSource`, `PassPricer`, and `PlanPrices` |
| `WorkKey` / `RequestShape` / `SplitInput` | Unit lookup key (`kind`, `rows`, `session` for `single`, `std::span<const RequestShape>` for `fused_decode`) and caller-supplied pass-split rules plus message cuts |
| `CandidateSource` / `QuotedCandidate` | Enumerates unit candidates (`OffloadPlan`, `fits`, `evict_bytes`, `reload_bytes`, return move quotes, per-layer `LayerTrafficOverlay`) from `BakedState` and `MemoryTable` |
| `PassRules` / `PassShape` / `PassList` / `PassStep` | Hard pass-splitting rules, branch points, and outputs shared by `split_passes` / `next_prefill_pass` between pricing and executor |
| `PassPricer` / `PricedTime` / `MoveCost` | Pure unit pass-list and residency-move pricers (`passes_time`, `pass_time`, `ms`, `proven`) |
| `ExpertTouchSource` / `ExpertTouch` / `ExpertTouchPoint` | Physical bound (`physical_bound`), >=2-unit exact-width mean series (`expert_touch`), and `bound_rows_per_expert` (hot + cold expert rows) |
| `PlanPrices` / `CompiledWidthProfile` / `InternedProgram` | Compiled direct pricer (`single` + `fused_decode`) with certified affine pieces, residue-indexed prefix sums, hot decode scalars, and exact lower-bound pruning built by `PlanPrices::build` |
| `PickedPlan` / `NoPlanReason` / `OptimalityStatus` / `PickScratch` | Refusal-capable lookup return (`pick_offload_plan`), explicit refusal enum (`none`, `no_table`, `wrong_batch_kind`, `rows_out_of_range`, `context_out_of_range`, `launch_too_wide`), optimality status (`certified_minimum`, `cheapest_priceable`), and caller-owned zero-alloc scratch |
| `CandidateQuote` | L2 candidate quote under one `(epoch, quote_id)` |
| `ExpertRowCounts` | Routing: rows per expert per layer |
| `LayerWork` / `LayerDims` | One layer's ordered dependent stages and shared geometry |

| Field / function (snake_case) | Meaning |
|---|---|
| `layer_work` / `build_layer_work` | Each layer kind's formula (`models/layer_work.h`) |
| `layer_inputs_for` | Maps `(OffloadPlan, BakedState, layer)` into `LayerPlacementInput` |
| `split_passes` / `next_prefill_pass` | Shared prefill & unit pass splitter |
| `pass_time` / `passes_time` / `price` / `price_detailed` / `price_fused` | Pass-list and unit composition pricers |
| `stage_ms` / `pcie_transfer_ms` / `residency_change_ms` | L1 series lookups on `TimeSource` |
| `pick_offload_plan` | Microsecond zero-alloc `PlanPrices` lookup (replaces `pick_candidate`) |
| `shared_ram_bytes_per_ms` / `copy_start_ms` / `sync_ms` / `graph_capture_ms` | Concurrent host-RAM bandwidth and fixed costs |
| `measured_stage_ms` / `measurement_series` | Staged exact/block samples and typed 1D measurement series |
| `build_measurement_series_index` / `evaluate_two_rule_series_bound` | Merges identically-keyed series and computes two-rule bounds |
| `rows_per_expert` | Rows each expert serves in one pass |
| `measured_time_diff` | Measured versus baseline diagnostic with spread bound |

Kept: `pcie_bytes_per_ms`, `disk_read_bytes_per_ms`, `BytesCountedBy`
(`backend_formula` / `measurement` / `estimate` / `bound`), `CandidateQuote`,
`RejectedCandidate`. Removed: `Placement`, `pick_candidate`, `PlacementChangeQuote`,
`RequestWork` request fields, `uniform_estimate`, `WorkPhase` as a key,
`BestCandidateTable`, `PickQuery`, `PickResult`, `picked_candidate`, `kPickMaxSteps`.

---

## Restored pre-speed-table sections (PR 2 / L4 / migration)

The sections below are restored verbatim from `274cfd79b` (the revision
before the speed-table rewrite) so nothing required by PR 2, L4, or
migration was lost. Only their top-level numbers moved to fit this
document (old -> new: 5 -> 8, 7 -> 9, 8 -> 10, 9 -> 11, 10 -> 12,
11 -> 13, 13 -> 14); inner subsection numbers and cross-references keep
their original numbers.


## 8. Acceptance: token contract and KL

### 5.1 What is no longer guaranteed; what still holds

No longer guaranteed: bit-identical tokens across paths, splits, drafters,
batch mates, or cache hits; prompt-pass vs round identity where the
contract already excludes it. Still holds: every kernel within its float64
row (gate 1); fused == generic (gate 2); determinism on identical inputs at
one placement, from fixed orders and no float atomics; no rounding coarser
than `llama.cpp` without measured justification (gate 5); reproducible
sampling per placement. Gate 4's speculation rule is replaced by the KL
gate below; gates 1-3 and 5 and the fixed-arithmetic regressions stay
exact (`AGENTS.md:24-29`).

### 5.2 CPU CI: executable acceptance

CPU CI verifies three things executably: the borrow/return state machine,
the fixed arithmetic, and the fault injection. `cpu_ref` (whose offload entries are null:
`backends/cpu_ref/cpu_ref.cpp:3253-3274`) runs fixed arithmetic with
same-order replay, comparing logits, snapshots, sequence positions, and
accepted tokens. The fake-backend fixture injects, per stage: cancels,
partial moves, return refusals, late results, and device loss — asserting
exact page IDs and ownership, lease balances, apply counts, slot
generation, and the next request's result. Different sentinel pages or
session data per test single-step wrong-page reads and double applies, the
small-KL bugs a threshold cannot see. CUDA same-path equivalence and
mailbox race tests migrate too; the CPU fixture does not cover the GPU.
There is no automated hosted GPU check, so the KL gate never runs as one:
manual or nightly GPU runs are the prerequisite for enabling any arithmetic
change and for exiting any old test.

### 5.3 GPU KL gate

Same model, same token history, same positions, full-vocabulary logits;
fixed reference version, corpus, and layered statistics. Each group covers
drafter on/off, both switch sides, cache hit/miss, batch composition, and
CPU/GPU completion plus fallback, reporting mean, p99, and anomaly
positions per group. Each group records the execution path it actually
took: a draft-on group confirms draft verification really happened, a
fallback group confirms a real timeout or refusal — groups that all
silently ran plain prove nothing. The `kld` tool stays the probability comparator
(teacher-forced single-row plain rounds, per-position full-vocab
log-probs, mean/p90/p99/top-1/perplexity:
`bench/quality/kld.cpp:21-28`); its execution driver is extended to the
groups above. top-2 gap is a diagnostic, not the gate. Existing
cross-placement KL tests (`inkling2_test.cpp:1584-1678`, resident-vs-CPU
`kl_limit`/`cpu_kl_limit`) become the template. Threshold, corpus, and
pre-enable acceptance: D2. The gate runs on GPU only (manual or nightly;
no hosted CI runner has a GPU: `.github/workflows/cuda-compile.yml:4`) —
no automated hosted GPU check exists, so PR CI runs the section 5.2 exact
tests instead.

### 5.4 External promise changes

`README.md:56` ("same tokens on every path") becomes same-values-on-one-
placement, KL-bounded across placements; localized READMEs mirror it.
`check_real_model.py`: drafted-vs-plain identity (`:246-251`) and penalties
identity (`:257-262`) become KL/top-1 checks; plain-vs-transformers stays
exact with its top-2-gap diagnostic (`:228-245`); the template segment
(`:138-174`) is untouched. `bench/tiers`: `mismatches.txt must be empty`
(`bench/tiers/README.md:68`) becomes the KL gate; the drafted-match rules
(`tiers_table.py:157,176,788`), the load-sentence regexes (`:231-247`),
and the run script's mismatch-is-a-bug rule (`run_tiers.sh:37`) move with
it, as does the publicity copy (`bench/tiers/texts/en.txt:50,83`).
`docs/server.md`: the live-share ("never changes a value", `:166`),
`expert_cpu_driver` ("same results", `:213`), and the q8x bit account
(`:241`) are rewritten to the KL contract. `AGENTS.md` gate 4
("Speculation never changes output", `AGENTS.md:27`) and gate 3's
"confirms all drafters reproduce plain decoding" (`AGENTS.md:26`) are
rewritten the same way at merge (by the reviewer; this spec touches no
other file).

### 5.5 Invariant verdicts (A1-A4)

Exact-equality assertions that fail move to the KL pair tests (5.3);
state-machine and memory-safety coverage in the same files stays, with
mixed-in token assertions cut out. Failing: split guards
(`elastic_load_test.cpp:8821-8935,9243-9660,2564-2665,2773-2830`;
`loader_test.cpp:5146-5341`; `inkling2_test.cpp:4540-4673`);
CPU/GPU-bit tests (`op_test_hybrid.cu` bit-identity ranges;
`cpu_gate_up_test.cpp`; `cold_dot_test.cpp:1368-1760`); width/chunk
equality (`elastic_load_test.cpp:1453,1571,2173-2178`;
`inkling2_test.cpp:1711,1885-1891`); plain-vs-drafted, checkpoint,
multi-session, post-borrow equality (`inkling2_test.cpp:4566,4625-4633,
1259-1295,2467-2478,3542`; `golden_test.cpp:894,1323,5161-5366,4120-5130`).
Kept exact and re-homed: borrow/return states, session and reserve
guarantees, OOM taxonomy, drafter ladder, fast-fail discipline, and the
anti-jitter tests except "same input gives the same split", which relaxes
to "the same KL-equivalent split". `cpu_gate_up_test.cpp` is deleted with
its code (ISA coverage for the kept fastest kernel moves to
`cold_dot_test.cpp`); `prefill_resources_test.cpp` stays;
`strata_profile_test.cpp` is deleted with its code (ABI 121).

---


## 9. Execution (L4): borrow/return as verifiable states

Four states, no others. No mid-way preemption (owner-decided): admission waits for the
pass/batch boundary, and a cancelled borrow settles when the last request
closes.

| State (`ApplyStatus`) | Physical candidate | What may run | Next action |
|---|---|---|---|
| applied | new candidate wholly moved, leases re-based, budget published together | new-candidate work | serve on the new candidate |
| rejected | nothing moved, reason named, old candidate and MemoryTable verified | work fitting the unchanged candidate | take the next candidate; transient refusals deduped per round |
| return_later | borrowed pages still out at the recorded split (`borrow_.current_experts`, while `dyn_.experts` tracks what the device holds until the return is made: `request_plans.cpp:2097-2111`) | all work, including new admissions after the yield, fits the recorded borrowed split and keeps the return reservation intact; decode needing the restored residency waits | two distinct returns: at the sole-request barrier the borrow returns in place (`request_boundary(s, 2)`), otherwise the return stays due with `ws_lease` retained and settles only after the last request closes (`settle_borrow_return`: `request_plans.cpp:2134-2147`); the lease releases only after the physical return and the MemoryTable update |
| isolated | possibly partially moved, unverifiable (device loss is one example; any negative ABI return may leave moved pages standing) | nothing to apply | fail the load cleanly; reset or discard the partial sequence |

Rules, all verified in current code and preserved before the old fallback
branches are deleted: drain submitted prefill work first
(`request_plans.cpp:2076-2080`); the sole-request barrier lets one
request's own return through (`request_boundary(s, 2)` at `:2100`), pages
stay borrowed while another request is open (`:2097-2111`); waiting requests
are admitted only after the yield at the next pass boundary
(`generation.cpp:333-339`; `scheduler.cpp:699-700`); return-page memory
is retained (`KeepLentPages` at `:2083`, `ws_lease` at `:2106-2110`); lock
order is borrow-then-session: `open_request` at `:2053-2069`,
`end_prefill_borrow` at `:2072-2074`, `settle_borrow_return` at `:2134-2147`
settles at the last request's close); admission never spends return space
(`ledger_.reserve` for workspace and restore at `:1912-1929`);
split-unknown and torn moves land in the old `split_known=false` /
`plans_off` paths (`:2041-2049`) and must become unreachable before those
branches are deleted; refused copies stop the move with pages as the tables
say (`tiers.cpp:494-506`). The next candidate is tried only after the old
candidate and the MemoryTable verify. Transient refusals are deduped per round.
Address preservation covers existing expert VMM moves only; width, order,
or graph-capacity changes re-verify or rebuild graphs.

---


## 10. Load: memory_needed first, readiness second (decided)

Step A (behind `FLYX_USE_NEW_PLANNER`, default OFF) implements the
straight-line load flow; the old reopen loop, old disk caches
(`session-room-*`, `costfit-*`, `pass-compute-*`, `plain-probe-*`), old fit
orchestration, and `plan_shadow` stay intact as the default-off GPU A/B
baseline until Step C. The new path never reads the old caches, never reopens,
and never steps in-place `set_expert_residency` during load. Live GPU A/B
fills the `SpeedTable` from PR 3's boot measurement (same-shape
scratch tensors before placement, no weights needed); Step A CPU tests inject
fake measured samples so the entire straight-line path is proven end-to-end
on CPU. Default behavior and default telemetry JSON stay 100% identical with
the flag off.

The straight-line flow, in order: initial residency R0 from `choose_residency`,
single up-front feasible-set quote via `MemoryTable::quote_for_load` (the
entire feasible candidate set including single-axis degradations, optional-drafter
candidates, and the whole legal width grid up front, once; no post-placement
`widen_prefill`), measurement-only evaluation via `PlanTable::build` /
`pick_offload_plan` over the supplied `SpeedTable` (time comes only from
measurement; unmeasured scopes refuse cleanly), single admission
(`memory_to_reserve` / `apply_candidate` / `MemoryTable::apply_plan`) and
single backend open via `open_from_quote` (exactly one open call; zero
`reopen` / `retry_prefill` / `refit` / `joint_placed` / `cost_placed` /
`cost_check` / `cost_drafted` / `probe == plain` reopens), then readiness
second via `MemoryTable::check_layer_ready` (verifies each layer the first
request touches is resident or staged; never infers from row counts). A miss
at any stage fails cleanly with a real resource limit and named reason via
`fit_refusal_reason` (VRAM / host / combined / staging / unmeasured-scope /
unknown-room); never a retry that hides an estimate miss. The drafter-list
ladder (`advance()` / `Drafted`) stays intact: trying the next recommended
drafter on refusal is not a placement reopen; refused drafters are recorded
with their named reason. Any post-load residency change belongs to Step B
(`check_plan` / `apply_plan` / L4).

The load publishes the decode-steady-state context cap and defers only
weight upload. Before publishing it quotes as memory_needed and reserves the full context,
the committed session count, and the return space
(`engine.cpp:5556,6114-6116`; the workspace-plus-restore reservation
pattern at `request_plans.cpp:1912-1929`). The first request waits for the
layers and weights it actually accesses — readiness is per accessed layer,
never inferred from row counts. Where the first request may take a new
switch, the initial memory_needed covers the allowed layouts. Three timestamps are
new telemetry fields, recorded separately: load-complete, weights-ready,
first-request TTFT. Tier tooling keeps parsing the existing fit logs
(`tiers_table.py:398-420` reads context, GPU positions, dropped flags, and
layers per load) — related but distinct; the new fields need their own
stable names before any consumer reads them. Deferred upload is billed to
the cold-start latency it causes; it is
not free.

Typed outcomes (what the ranked-candidate list absorbs): the feasible set
is quoted up front — the ranked candidate plus single-axis and optional-drafter
candidates wherever genuinely resource-feasible. Changed resources get a
new epoch and a requote: estimate-miss before open, pass floor + split
step-down, context-for-VRAM trades, and the default-off joint fit go to
the next candidate; a VRAM/host shortfall (including PLE moves off device,
`engine.cpp:5746-5757`) requotes under the new epoch where the backend can
migrate within the existing layout, else refuses cleanly with the feasible
alternative — never a silent target change. An unchanged-epoch violation
(a reserved, valid memory_needed refused at the same allocator epoch) reports the
defect and keeps safe state: same-resource retries after `session_extra`
(`engine.cpp:2498`), `widen_prefill` refusal (`engine.cpp:1041`), or
PLE/open failures are removed, not retried. Estimate-passed-but-open-OOM,
dense session-over-estimate, the drafter ladder, and device failure stay
opens or clean failures; pass-compute repricing disappears with L1 probes;
cost switches, plain probes, CPU-arithmetic binds, and split guards are
deleted with their guarantees (G1/G2); the host-RAM cap is already in
place; the reserve change is two mechanisms (`budget.cpp:459-464` replay,
`engine.cpp:1332-1335` retry).

---


## 11. Cannot-delete list

Each entry: what it guarantees, and who guarantees it after.

1. **GDN checkpoint grid.** Passes start at alignment multiples; the
   layer-major path refuses GDN models (`load_layout.cpp:326-328`).
2. **Short-tail rule, in two kept parts.** (a) Tails of 16 rows or fewer
   compute as rounds (`FLYX_MAX_ROWS`, `backend_abi.h:70`). (b) Real
   checkpoint geometry: passes start at alignment multiples, snapshot
   positions clamp to what the session rings keep (`max_snap_lag`,
   `generation.cpp:423-424`), and `max_rows` / `max_snap_lag` are
   session-safety caps (`backend_abi.h:1360-1369`): prefill past them fails
   instead of corrupting state. Class K tail parity moves to item 13.
3. **Switch identity and compatible reuse.** The snapshot hash mixes in
   the exact-row count at the saved position (`snapshot_exact_rows`,
   `strata_snapshot.h:12-19`): different switch values may
   reuse a snapshot only where their exact-row counts agree at its saved
   position, else the restore fails cleanly, never silently (section 3.3).
4. **MemoryTable invariants.** Leases before allocation, never shrunk silently
   (`ledger.h:6-8`); recompute-from-load-values (`engine.h:617`); host
   pinned/pageable ceilings; the process-kill ceiling.
5. **`host_keep` OS facts.** CMA, cgroup v2, WDDM commit, driver-pool
   accounting, read-only and decoupled from planning loops.
6. **WDDM placement floors and refused-remap recovery.** Probed per load,
   never a startup-only check.
7. **Session guarantees and full-context room.** Caps (`engine.h:55-60`),
   never-without-sequence, plans never consuming session room, admission in
   the MemoryTable.
8. **Elastic drafter ladder.** `refused_drafter` with reasons
   (`plans.h:35-38`); named drafters never silently dropped; non-OOM errors never retried as OOM.
9. **OOM taxonomy.** Host-vs-device wording, feasible-context reporting,
   zero/retry open discipline.
10. **Fake-backend fault hooks.** Re-homed to `apply_candidate`; the fixture
    from section 12 lands before track D.
11. **QSA staging as a backend option.** Chosen by options, never toggled
    per request.
12. **Round-buffer and graph room.** Per-session graph budgets, batch-graph
    shares, pooled-copy mechanics.
13. **`unmerged_chunk_` / `prefill_base`, per consumer only.** Kept where a
    specific consumer needs whole-prompt reassembly. The Class K tail
    parity — the join preserving each original short tail
    (`engine.cpp:1205-1210`) and the round-tail machinery
    (`generation.cpp:340-404`) forcing old chunking for same-token — goes
    to deletable evaluation: keep it only where a consumer proves it needs
    that parity, otherwise delete.
14. **Layer-major full refusal.** GDN, special drafters, HC/PLE/indexer,
    and adapters refused whole (`load_layout.cpp:326-339`); PLE failure
    drain and CPU host-commit guard stay with it.
15. **Split-round path.** Stays usable until the in-graph mailbox proves
    coverage of the original dtypes, topologies, low row counts, and
    late/refused paths (`hybrid_moe.cpp:360,548-551`; `hybrid.cu:172-200`;
    mailbox race ranges in `op_test_hybrid.cu`); ticket/generation, timeout
    GPU self-compute, and same-slot reuse protection stay, and late
    double-compute: commit one result per visit (ticket/generation).

---


## 12. Deletable scope

For each code to change: what it guarantees today, and who guarantees it
after. No line counts, no totals.

### Track A: planning convergence (`plan_shadow` deleted last)

Step A status: the straight-line load flow is implemented behind
`FLYX_USE_NEW_PLANNER` (default OFF) and proven on CPU with fake backends
and injected fake measured `SpeedTable` samples. The old reopen loop, old
disk caches, old fit orchestration, and `plan_shadow` stay intact as the
default-off GPU A/B baseline; they are deleted only in Step C after backlog
fixes, GPU A/B evidence, and the flag flip. Default behavior and default
telemetry JSON stay 100% identical with the flag off.

| File | Guarantees today | New owner |
|---|---|---|
| `core/exec/request_plans.cpp` | per-request moves, borrow orchestration, measured price bounds | planner + L4 entry; bounds stay in `PassPrice` |
| `core/exec/engine.cpp` + `engine.h` | probe fits, width ladder, cost/joint fits, reopen loop, pass-compute probe | rank-ordered selector, sections 4/8, L4 entry; `unmerged_chunk_` restore kept per item 13 |
| `core/plan/chooser.h` + `chooser.cpp` | shadow selection, hybrid seeding, calibration I/O | selector; hybrid seeding moves to section 6 load logic |
| `tests/core/exec/plan_shadow.h` + `plan_shadow.cpp` | old-vs-new per-request comparison | nothing (tooling); deleted last |
| `tools/plan_calibrate.py` | offline 19-parameter fit | nothing; replaced by L1 probes |
| `core/plan/prefill_borrow.h` + `prefill_borrow.cpp` | borrow candidate grid + measured bounds | selector `borrowed` branch; bounds kept |
| `core/plan/request_plan.h` + `request_plan.cpp` | per-request cost, EWMA/dwell/guards | section 4 objective (constraints only; old policy math runs in shadow) |
| `core/plan/joint_fit.h` + `joint_fit.cpp` | decode-steady-state split | section 4 floor + margins |
| retired load_fit module | load-time chat/long blend | section 4 prior (same blend, one caller) |
| `core/plan/pass_width.h` + `pass_width.cpp` | width candidates | section 4 grid |
| `core/plan/residency_fitter.h` | host-room trial fits | track B: MemoryTable + byte truth |
| `core/plan/budget.h` + `budget.cpp` | fit orchestration | selector; freeze deleted, clean failure kept (section 9 item 3) |
| `core/plan/host_keep.h` + `host_keep.cpp` | keep (item 5) | facts interface |
| `core/plan/plans.h` + `plans.cpp` | keep | program lowering container |

### Track C: cold-path encapsulation (Gate G1; G3 rows below)

| File | Guarantees today | New owner |
|---|---|---|
| `offload/cpu_gate_up.h` + `cpu_gate_up.cpp` | bit-exact CPU whole-expert | deleted; fastest whole-expert SIMD kernel kept per block type. Dependency first: hybrid CPU side converges to that kernel (`hybrid_pool.cpp:250,305,329` call it today) |
| `offload/cold_q8.cpp` (q8x portion) | GPU-order 8-bit rounds under q8x | deleted under q8x default; `cold_dot.cpp` float32 dots kept |
| `offload/expert_path.h` + `expert_path.cpp` + `expert_path_rates.cpp` | path resolution + rate probes | small probe + per-layer share table (section 6) |
| `offload/hybrid_pool.h` + `hybrid_pool.cpp` | slot controller, teams, pools, online tuner | tuner keeps measuring; per-round publish path deleted (section 6) |
| `offload/hybrid_cache.h` + `hybrid_cache.cpp` | takes calibration | deleted; rates come from L1 probes |
| `kernels/hybrid_mailbox.h` + `kernels/hybrid.cu` | in-graph handoff | kept and simplified as the single handoff; fallback kernels delete only after the coverage premise in section 9 item 15 |
| `offload/expert_order.h` | routing heat order | slimmed to ranking only |
| `runtime/plan_facts.cpp` | chooser/shadow/hybrid facts | deleted with its consumers; `plan_facts` ABI entry kept |
| `runtime/strata_probe.h` + `strata_probe.cpp` + `strata_profile.h` + `strata_profile.cpp` | switch probing + `.strata` cache | deleted (ABI 121): the switch is the backend's rule, nothing probed |

Third Gate layer (G3): the freeze (`budget.cpp:926-1070` region,
`engine.cpp:1321,1327`), hybrid seeding/restart/mode-prior
(`hybrid_pool.h` tuner comments, seeding and `plan_apply` call sites),
split-guard call sites, and KV/width guard relaxations — deleted or
relaxed per sections 3.3, 6, and 9; the tuner body, the graph machinery,
and `FLYX_MAX_ROWS` as a kernel-feasibility shape are not Gate 4
deletions.

Kept as is: `expert_store.*`, `cold_dot.*`, `offload_runtime.*`,
`graphs.*`, `bus_bill.*`, `copy_calendar.*`, `draft_ring.*`,
`window_ring.*`, `row_pool.*`, `ple_io.*`, `commit_room.*`,
`working_set.*`, `device_stats.*`, `packed_rows.*`, `vision_disk.*`,
`ddr_envelope.*`, `ddr_scan.*`, `layer_ring.*`, `staging_ring.*`,
`cold_pool.*`, `expert_profile.*`. `load_layout.cpp` rewritten, not
deleted. `mapped_experts.*` shrinks to the VMM cell mapper behind the L4
entry. `tiers.cpp` keeps KV tiering, prefill slab, and strata pools; loses
expert-page policy to the planner.

### Track D: borrow/return atomicity

Section 7 states; verified before the old fallback branches are deleted.
No line target: deletion is measured by unreachable-branch removal,
verified by the re-homed fault tests.

### Track E: tests (migrate by invariant, 5.5)

Whole-file deletes: the four fit/width/plan test files, the borrow, chooser,
calibration, hybrid-cache, `cpu_gate_up`, and hybrid op-test files (the
hybrid op test replaced by a small single-executor test;
`op_test.cu:63,288` updated in the same PR). The elastic, loader,
inkling2, and golden suites shrink by invariant migration. Kept:
`budget_test`, `packed_rows_test`, `cold_dot_test` (plus the kept
kernel's ISA coverage), `prefill_resources_test`. `strata_profile_test`
deleted with its code (ABI 121). `qwen4exp_test` and `file_fit_test` migrate with their includes;
`tests/CMakeLists.txt` entries move in the same PRs.

---


## 13. External migration

### 11.1 Options (D5)

Only explicitly listed old keys are translated or deprecated. Each row
states the old hard semantics first, then the new handling. Misspelled
kernel keys still fail the load.

| Old key | Old hard semantics | New handling |
|---|---|---|
| `gpu_layers` / `gpu_experts` | pin resident layers / experts per layer | selector hint (upper bound), never a placement |
| `prefill_layer_major` | pass order mode | selector order input, subject to the refusal rules |
| `expert_path`, `expert_hybrid*` | compute-path mode | path shortlist for the selector; online share publishing deleted (section 6) |
| `strata_from` | pinned AUTO switch | `kv_full_precision_rows` quote-time switch per new sequence (old `strata_from` user option keeps working per this row); existing sequences keep theirs (section 3.3) |
| `qsa_host` / `qsa_stage`, `pageable_kv` | KV tiering | MemoryTable tier inputs |
| `draft_weights` / `draft_experts` | drafter arithmetic | drafter matrix inputs |
| `wide` | verification width | round-shape input to path pricing |
| `expert_cpu_order`, `moe_situ`, `expert_path_cache`, `expert_hybrid_cache`, `expert_profile`, `strata_profile` | bit-exact CPU alignment, cached rates/switches | deleted with their code; rates come from L1 probes, switches from memory_needed |

### 11.2 Caches (D6)

Only retired prefixes and versions of flyx-managed files are cleaned —
identified by name and version, never by age or size. Still in use means:
a prefix or version another supported release still writes, a lock file
with a live holder, or a custom directory the user configured. Everything
unidentifiable is left alone. The profile path is user-specifiable and
guarded by the existing cross-process lock
(`expert_profile.cpp:37-53,143-159`). Rate sources after deletion: L1
probes (replacing the path/takes tables) and the L4 MemoryTable (replacing the
move-time records). `drafter_speeds.json` and `serve.json` are untouched
except for the key migration in 11.1.

### 11.3 Telemetry, dashboard, i18n (D7)

Machine-readable fields stabilize first (`plan`/`plan_chooser` epoch,
`bus_bill`, load adjustments, degraded vocabulary). The log-sentence
regexes live with their consumers — `bench/tiers` and the dashboard's
model view rendering load, degraded, and drafter fields — which migrate on
a schedule; display sentences and the six locales move last, with the
producer-change-fails-the-test rule.

### 11.4 Artifacts (D8)

Three separate items, confirmed separately: (a) tier recommendations
regenerate after the planner lands, format kept; (b) `.flyx` pack metadata
re-emitted on repack, never rewritten in place; (c) built-in routing priors
are statistics, not constants — removal is decided by a cold-boot
comparison where both groups run with no local profile and only the
built-in prior is toggled (`bench/expert_profiles/generate.py:115-138`;
`weight-offload.md:130` records the prior then in force).

---


## 14. Defects and measurement backlog

Five anomaly entries. Each states what physics predicts, what was
observed, where to look, and how to confirm once GPU measurement resumes.
Until an entry is confirmed and fixed, the affected performance memory_needed is
withheld from production (section 4); the raw evidence stays for shadow.

1. **Compute-probe bias (~3x gap).** Subtraction cannot separate compute
   out of an overlapped pass: where `wall = max(compute, link)`,
   `wall - estimated link` can report zero with compute still running.
   Observed: the old probe (`engine.cpp:4815-4819`) against samples taken
   near position 0 while the bench mixes deeper attention, estimated
   transfers, and possibly another split (`measure_method_267.md:7-17,
   36-38`) — ~186 vs 62-67 µs/row unexplained, with no basis yet to blame
   a kernel. Confirm: pair actual-token intervals on the same build, model,
   placement, and depth; time compute-only; instrument the DMA/compute
   timeline; reconcile bench wall time phase by phase; exclude incompatible
   cache records.
2. **512→1024 scaling.** Physics (section 4): the per-row average must not
   worsen on comparable compute. Observed: 60-62 vs 62-67 µs/row bands
   (~0-12% worse at 1024); the 256-row 90-104 band is slower than both, so
   it does not show the owner's 256→1024 failure. Treat 512→1024 as a
   suspected performance defect. Look: equal token intervals and causal
   work per row, fixed routing/precision, workspace, clock/thermal state,
   transfer-free execution; attention vs MoE, dispatch/tile changes,
   workspace spills, occupancy, sync. Confirm with paired warmed repeats;
   the historic 4096→8192 regression (`weight-offload.md:96`) gets the same
   controlled check.
3. **Selector timing proxies.** Overlap credit needs both rates and
   schedule support; serial phases sum. Observed: max-overlap credited
   universally with link-only partial totals, and net device bytes priced
   as moved pages — yet a same-size page exchange still moves data.
   (`rank_candidates.cpp:203-242`, `:223-229` on branch `pmzzs/2d-p0-rank-
   shapes`.) Look: scope-tagged predictions against event traces and
   directional transfer counters, including unknown tails, contended
   copies, and zero-net-byte swaps. Fix the memory_needed fields and the pricing,
   not the width grid.
4. **memory_needed/apply_candidate mismatch.** A reserved, valid memory_needed at an unchanged
   allocator epoch must cover peak allocation. Observed: same-resource
   retries after `session_extra`, widen refusal, and PLE/open failures.
   Look: graph capture, scratch/temporary plans, page rounding, driver
   reserves, concurrent use. Confirm: rerun memory_needed→reserve→apply_candidate at
   identical and deliberately changed headroom; require a match or a typed,
   explained resource transition. Retries that conceal underbilling are
   removed (section 8).
5. **Recurring hybrid misses.** A share quoted to finish before the
   consumer reads it finishes within its measured envelope. Observed:
   repeated lateness in the supported envelope, or a permanently slow
   handoff path. Look: record refused, unavailable, and late separately;
   replay fixed routing at controlled CPU/DDR load; check queue wait,
   mailbox publication, kernel handoff, and GPU recompute time. Keep
   single-result safety while fixing lateness; never recover normal
   throughput by retuning timeouts or shares.

**UNVERIFIED** (still open; no GPU needed to close): (a) the missing
arithmetic-identity check on the restore paths that lack it — a common
compatibility check across all four restore paths is a design
requirement, not what the code has today: the live and rewind paths use
token/media prefix and head/checkpoint checks
(`core/session/session.cpp:736-783`), while only the CUDA snapshot
restore checks the layout hash
(`backends/cuda/runtime/runner.cpp:3189-3192`) — this is implementation
work; (b) the concurrency proof for the four restore paths under
concurrent requests (settler: `borrow_test_helpers.h` combination faults, e.g.
partial return during deferral, plus a targeted concurrency test — the
fixture verifies transaction semantics); the in-flight `rank_candidates`
path/order/borrowed axes and the real apply/refuse protocol (settler: read
the landing PR — align on landing). Closed in stage 0c by reading:
recheck-attributed test line ranges, `expert_order` fitter internals,
cache writer sites, `tunables`/probe bodies, `tests/CMakeLists.txt`
entries, per-point estimate cost (corrected below), and the fixture
contents (`tests/common/borrow_test_helpers.h` on `pmzzs/2d-borrow-fixture`,
`97c3af01`). A cap memory_needed can call `estimate_load` once at the caller,
but the CUDA estimate is neither generally CPU-only nor linear: it calls
`plan_offload` (`backends/cuda/loader/bind.cpp:2633-2635`), which sorts
expert groups (`backends/cuda/runtime/offload/load_layout.cpp:420-447`)
and can probe the CUDA driver (`load_layout.cpp:381-386`;
`backends/cuda/runtime/tiers.cpp:803-812`). Record the warmed-cache cost
and the cold-probe cost separately.

**TO-BE-MEASURED** (GPU-deferred remainder): the KL threshold validation
(D2), and GPU coverage of the four divergence paths with real device
timing. (Compute-only `t_row` / link-rate measurement now lives in defect
entries 1-3 above.) Until then: given samples for P0/shadow,
end-to-end ranking only, every transfer priced serial.

---

## 15. Owner-approved planner interface contract (2026-12-05)

Shared interface contract for `pr3-measure`, Step 4, and PR 4. Where
current code or a plan disagrees, the plan states how it moves to this
contract. Authoritative detail (types, functions, algorithms, seams):
[offload-plan.md](offload-plan.md).

### 15.1 One line

Current state + this round (`context_length`, `rows`) -> `core/plan` looks
up the table -> `OffloadPlan` -> `core/exec` hands it to the backend -> the
backend executes it.

### 15.2 Each layer does one job

| Layer | Does only | Never |
|---|---|---|
| `models` (via `core/interfaces`) | Per block kind: bytes read/written, flops, stage order, `depends_on_context`. One shared `LayerDims`. | Measure time; call a backend |
| `backend` (via `include/flyx/backend_abi.h`) | Answers "how much": bytes, measured times, counters. Executes a given plan. | Decide anything; substitute a default for an unmeasured number |
| `core/plan` (pure C++) | Builds the best-plan table from `SpeedTable` + `MemoryTable` + model formulas; looks up `(context_length, rows) -> OffloadPlan` | Call the backend; read a clock |
| `core/exec` | The only layer that talks to the backend. Holds the current state; feeds measurements into the `SpeedTable`; triggers background rebuilds; per round looks up and executes; borrow/return goes through L4 (`apply_plan`) | Choose a plan itself; fall back silently |

### 15.3 Exactly three cross-layer interfaces

1. Backend -> core: byte quotes, measurements (kernel times, PCIe times,
   expert hit counters), device state.
2. Inside `core/plan`: build the table (slow path, background), then look up
   with a `WorkKey` and caller-owned `PickScratch` (fast path, zero-alloc,
   bounded steps, explicit refusal on domain/kind/geometry mismatch):
   `pick_offload_plan(table, key, scratch) -> PickedPlan`.
3. Core -> backend: the `OffloadPlan` plus borrow/return commands.
   `OffloadPlan` crosses the C ABI, so it is plain data, and the ABI version
   bumps.

### 15.4 `OffloadPlan` (the 2D shape)

- Per layer, where its weights come from for this work: resident on GPU,
  streamed whole to the GPU, or experts computed on the CPU.
- Pass width (rows per pass).
- Moves from the current placement before the work, and moves back after a
  prefill.

Its price is:

- the move from the current placement to the plan's layout;
- plus the passes;
- for a prefill, plus the move back to the decode placement.

Rules for pricing it:

- A move costs `residency_change_ms(shrink, evict_bytes)` plus
  `residency_change_ms(grow, reload_bytes)` from L1 (measured from
  `set_expert_residency` / `flyx_residency_cost`, not raw PCIe) on L2's
  `evict_bytes` and `reload_bytes`, plus `graph_capture_ms` where the
  destination graph is not cached or the move invalidates graphs.
- A plan equal to the current residency has no residency move term (it still
  pays `graph_capture_ms` once if its graph is not cached).
- Decode rounds stay on `R0` by price (the round-trip move exceeds a single
  round's saving), with no decode special case.
- A prefill segment prices "stay" vs "switch and switch back" over its known
  passes (taking start and end residency as table-build inputs).
- Streaming that overlaps compute is part of the pass time, as the
  dependency schedule allows.

### 15.5 Information the table needs (and who provides it)

1. Distinct experts activated vs rows. The backend counts router hits; exec
   feeds the counts into L1 next to the timings. The same counts rank hot
   experts for load-time residency. Never assume a uniform router.
2. Workspace VRAM vs pass width. The backend quotes bytes per row count; L2
   drops plans that do not fit.
3. Whether each resident weight has a host copy. The backend tells L2. With
   a copy, eviction moves 0 bytes and only the reload counts. Without one,
   eviction is a GPU-to-RAM copy.
4. KV layout per session (VRAM and RAM, how much of each). It is state; it
   affects attention time and room. KV for a session's context limit is
   reserved at admission, so per-token growth never changes the
   `MemoryTable` version; only session open/close does.
5. CUDA graphs. Changing the plan or shape may need a re-capture, priced by
   `graph_capture_ms` from L1. Whether the current plan has a captured graph
   is state.
6. RAM bandwidth shared between CPU expert compute and PCIe DMA:
   `shared_ram_bytes_per_ms`, measured, used by the schedule when both run
   at once.
7. Drafter. Its passes are lookups too, with its own `LayerDims`: its own
   table or part of the same plan. Its memory is in L2.
8. Several requests in one pass (`BatchKind::fused_decode`). There is no table
   and no `(R, A)` summary key: `WorkKey` carries `std::span<const RequestShape>`
   (each request's `rows` and `session`). Filled KV lengths and per-layer layouts
   come from the state. A fused launch runs all `R` rows in one
   pass (never split; narrower candidates are excluded; `R > FLYX_MAX_ROWS`
   refuses with `NoPlanReason::launch_too_wide`). Candidates are the stay cold
   paths (at most 3) plus any move candidate whose round-trip move cost alone is
   below the best stay price (checked by physical bound, never assumed), priced
   exactly from the real launch geometry into `PickScratch` with zero allocation.
9. Startup measurements are persisted, keyed by GPU + driver + build. The
   next start reuses them and measures only what is missing. Owned by
   `core/exec`.

### 15.6 Review checklist for the refactor review (add to every reviewer brief)

- No decision or default value inside backends. Backend reserve margins
  (`commit_room`, `wddm_budget_reserve`) must be derivable from physics or
  resource limits; flag any constant that is not.
- `core/plan` has no backend call and no clock.
- The lookup path touches only the table.

---

## Appendix: merge-time notes

This spec touches no other file. At merge, the reviewer adds the `llms.txt`
index link (`tools/check_docs.py:190-203` requires it; the check runs in CI
at `.github/workflows/ci.yml:64-68`). `tools/check_docs.py` is static-only
and was run against this file: the sole failure is that missing link.
