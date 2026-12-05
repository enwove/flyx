# 2D offload: speed-table placement

Status: final, owner-approved 2026-12-05. This revision supersedes every
earlier revision of this document: the selector is speed-table based from end
to end, following the owner's confirmed `speed-table.md` v3 design note with
Round 3 amendments (2026-12-05; the canonical rules live there, this document
is the repo-side specification).

Design specification for the "2D offload" refactor. It changes no runtime
behavior: every new speed-table, layer-work, ranking, and lookup structure is
CPU-only in PR 1, and default output plus default telemetry stay
byte-identical.

Related documents: [architecture](architecture.md),
[weight offload](weight-offload.md#prefill-loans), [numerics](numerics.md).

---

## 0. Summary

Weights form one matrix: layers on the height axis, experts on the width
axis. "Layer offload" and "expert offload" are the two directions of the
same matrix, and candidates move both at once: which layer groups go to
which tier, with which experts of those layers resident.

Each layer kind's arithmetic lives next to its model code (`layer_work` in
`models/`, taking L2 placement plus execution shape plus routing data through
one shared interface in `core/interfaces/`), and outputs an ordered list of
dependent stages. A background hardware table (`SpeedTable`, L1) records only
uniformly measured rates and fixed costs, each labeled how it was established
(`TimeCountedBy`: `measurement`, `physics_estimate`, `unknown`). L2 quotes
bytes, fit, and switch feasibility per candidate (fake in PR 1; PR 2 owns
`MemoryTable` and `CandidateQuote`). L3 combines work with rates through dependency-ordered stage
scheduling, ranks, and serves microsecond lookups from an immutable
`BestCandidateTable` via `pick_candidate`. L4 applies the winning quote.
Estimates rank labeled; only measurements (or provable conservative bounds)
authorize execution.

Standing rule (owner): reason from first principles. A measurement that
contradicts the physical model is a defect to root-cause and fix, never a
reason to fall back. `WiderIsSlower` pairs are that defect signal.

---

## 1. Four layers

| Layer | Decides | Never |
|---|---|---|
| Per-layer work `layer_work` (model code, `models/`) | Given L2 placement, rows `r`, context position `p`, and per-expert rows: the ordered dependent stages, each with device, precision, bytes, and flops | Hardware rates; placement decisions |
| L1 `SpeedTable` (`core/plan/speed_table.h`) | Uniform hardware rates and fixed costs, each labeled `measurement` / `physics_estimate` / `unknown`; staged samples `measured_stage_ms` | Fit; choices |
| L2 MemoryTable (PR 2 owns it and `CandidateQuote`) | Bytes, fit, and switch feasibility per candidate; one immutable `(epoch, quote_id)` binding every executed edge (PR 1's minimal pricing input `RankCandidateQuote`) | Speed |
| L3 ranking (`core/plan/rank_candidates.h`) | Dependency-ordered pricing, ordering, anti-flap, `BestCandidateTable` / `pick_candidate` | Layer-kind branches (zero `if kind` in L3); device access |
| L4 `apply_candidate` | Applies the chosen candidate under its quote | Re-ranking |

L1 and L2 are parallel inputs that never depend on each other; only L3
combines them. Routing statistics (`ExpertRowCounts`, `rows_per_expert`) are
not time and live outside `SpeedTable`, filled while running and estimated
uniformly before any sample exists. The old `StartupMeasurements` is replaced
by `SpeedTable` and is gone.

### What each removed rule guaranteed, and what guarantees it now

- Old per-width compute/wall timing quotes priced passes directly. Now every
  layer's work is divided by uniform hardware rates, so adding a layer kind
  touches only its model code; L1 and L3 do not change.
- The old cover inequality (`max(GPU, PCIe, CPU)`) was a lower bound. Now
  the pass price is the finish of the last scheduled stage, which the old
  bound can only undercut: first-layer upload and compute never overlap, and
  same-direction copies queue.
- Old overlap credit came from per-entry flags. Now overlap falls out of the
  schedule: independent stages share a timeline only where the resources are
  really shared, and host-RAM users serialize strictly while the concurrent
  rate is unknown.
- Old wall samples could price whole passes. Now whole-pass measurements
  only cross-check the formula and never split into per-layer GPU time;
  `measured_stage_ms` replaces exactly its declared stages, counted once.

---

## 2. One candidate: prefill + decode + the switches

`OffloadCandidate` names the execution identity and carries BOTH priced
placements (`prefill` and `decode`, kept distinct) plus the priced totals.
PR 2 owns `CandidateQuote` and `MemoryTable`. PR 1 defines the minimal
pricing input `RankCandidateQuote`: its one immutable `(epoch, quote_id)`
(string `quote_id`) binding every edge that will actually execute:

1. `current_to_prefill` (present whenever the current placement differs from
   prefill's),
2. `prefill`,
3. `prefill_to_decode` (present whenever prefill's placement differs from
   decode's),
4. `decode`.

Zero rate fields live on the workload, the phase quotes, the switch edges,
or the quote: all rates live solely in `SpeedTable`.

A `Placement` fixes `gpu_layers`, `gpu_experts_per_layer`, `rows_per_pass`,
`order` (`pass_by_pass` / `layer_by_layer`), `cold_path`
(`gpu_reads_ram` / `gpu_and_cpu` / `cpu`), `gpu_kv_positions`,
`cpu_attention_positions`, `device_positions`, `hosted_copies`, and
`kv_full_precision_rows`.

Post-prefill change re-quotes: if resources or the source placement move
after prefill, L2 issues a NEW `(epoch, quote_id)` re-pricing remaining
decode, the switch peak, and the return reservation, and re-checking the
gates. The old quote is never rewritten in place (`requote_decode_after_prefill`).

---

## 3. Work: dependency-ordered stages

One pass runs `r` rows from context position `p`. Each layer emits its
`LayerWork.stages` in order; every stage waits for its `depends_on` and its
hardware timeline:

| Stage | Waits for |
|---|---|
| Weight upload (host to device) | A free weight-buffer slot (`buffer_count` from L2) |
| GPU front (attention QKV, router: produces the query/activations for CPU) | Weights arrived, previous layer's GPU work |
| D2H (query/activations to host) | GPU front |
| CPU compute (cold experts, CPU attention segment) | D2H |
| GPU independent (GPU attention segment, hot experts) | GPU front; runs beside CPU compute |
| H2D (partial results to device) | CPU compute |
| GPU merge (attention segments, cold results) | H2D plus the GPU-independent part |
| GPU rest (FFN/MoE tail, output) | Merge |
| KV write-back (new rows, counted ONCE) | This layer's new KV |

Rules the scheduler enforces, never a second lower bound:

- Layer 0's upload and GPU compute never overlap (compute depends on the
  upload); later uploads prefetch beside compute where a buffer slot is free.
- Same-direction copies queue on one timeline.
- CPU compute, PCIe copies, and host staging share one host-RAM timeline
  while the concurrent rate is `unknown` (serialized); separate timelines
  once it is measured.
- Vertical streaming (`layer_by_layer`): across `K` prompt chunks of width
  `r`, a layer uploads weights ONCE, runs all `K` chunks (chunk KV
  reads/writes included), then releases its buffer. `pass_by_pass` uploads
  per pass.
- Attention split late: the CPU segment's stage holds CPU compute ONLY
  (bytes, flops); delivery, return, and merge are separate stages, never
  added twice.
- Tiled VRAM estimate: attention pairs (`r*p + r*(r+1)/2` full causal, window
  or sparse range where they apply) set FLOPs only. VRAM traffic comes from
  the kernel's tiled reads (`ceil(r / q_tile)` over the reused KV positions)
  plus Q/O reads/writes and projection weights, never pairs times a logical
  pair size.
- Disk-backed weights hop disk to host to device, each hop priced and spaced
  on its own timeline.

Pass time is the last stage's finish. Decode is priced per round by actual
executed rows divided by `tokens_per_round`. TTFT follows the real path
(current switch, prefill, prefill-to-decode switch where before first token).

### Stage duration

A stage first checks `measured_stage_ms` for an exact match (device, kernel,
placement key, context range covering `[p, p + r]`, rows range, timing
boundary, covered stages). A matching single- or whole-layer sample replaces
its declared stages ONCE collectively (never double-counted); the formula
still runs beside it, and a large gap is recorded as a `WiderIsSlower`
formula-gap anomaly while the ranking uses the measurement. Otherwise the
formula applies:

- GPU: `max(bytes / vram_bytes_per_ms, flops / gpu_flops_per_ms)`.
- CPU: each `cpu_items` entry takes
  `max(bytes / ram_bytes_per_ms, flops / cpu_flops_per_ms)`, scheduled across
  `cpu_threads`.
- PCIe: `bytes / pcie_bytes_per_ms(dir, pinned, bytes)` plus `copy_start_ms`
  where the stage starts a copy.
- Disk / host staging: bytes over their rates; `sync_ms` where the stage
  joins at a barrier/merge.

Any required rate or fixed cost still `unknown` makes the candidate an
`incomplete estimate`: reported in `refused`, never ranked.

---

## 4. SpeedTable and routing statistics

`SpeedTable` records hardware only: `vram_bytes_per_ms`,
`gpu_flops_per_ms` (by dtype), `ram_bytes_per_ms`, `cpu_flops_per_ms` (by
dtype and threads), `pcie_bytes_per_ms` (by direction, pinned vs pageable,
copy size with monotonic interpolation labeled `interpolated = true`),
`disk_read_bytes_per_ms`, `copy_start_ms`, `sync_ms`, `graph_capture_ms`
(`unknown` until boot measurement proves them), staged
`measured_stage_ms` (empty in PR 1, filled while running in PR 3), and the
optional concurrent host-RAM rate (default `unknown`: serialize).
`SpeedTable::nominal_estimate` builds the physics-estimate table from device
nominals, leaving fixed costs `unknown` unless explicitly given.
`ExpertRowCounts::uniform_estimate` (outside the table) spreads
`rows * top_k / experts` per expert until router samples arrive.

`measured_stage_ms` matching: same device, kernel, placement key, context
range covering the stage, rows range, and timing boundary; a short-context
sample never replaces a long-context stage; a whole-layer sample declares
every stage it covers and counts them once; a multi-layer whole-pass sample
only cross-checks the formula. Formula-vs-measurement gaps are anomalies to
locate, never a reason to edit the arithmetic.

Estimates rank labeled `has_estimates = true`. Capacity, move, and return
bytes are L2's: estimates never fill them, and unknown capacity/move/return
refuses. Unknown required launch/sync/capture cost refuses as an incomplete
estimate. Execution gates (`min_tokens_per_second`, chat decode at most 1%
slower, chat TTFT at most 5% slower against the same chat baseline) filter
and key the lookup; `authorized_for_execution` holds only where measurement
(or a provable conservative bound) proves them.

---

## 5. Switching and the lookup table

A `SwitchEdgeQuote` proves feasibility directionally: coexistence peak, KV
stay/move bytes plus staging, download/upload bytes, return bytes, and
drain/rebuild/graph-capture needs; unknown capacity, peak, move, or return
refuses. Switch time is move bytes over their directional PCIe rates plus
drain/rebuild/capture. Whole-session time is
`prefill + switch + decode + future requests`, with the return priced beside
the plan that incurs it.

Anti-flap (`evaluate_switch`): "next stretch" is the planned work from this
legal switch point to the next reselection boundary or request end; with no
workload distribution, the shortest justified remaining work, never the
output cap. Switch only where
`conservative_net_saving = (stay - switch_plan) - switch - incremental_return - estimate_error > 0`,
where `incremental_return` excludes any return already inside `switch_ms`
(zero double deduction). Nailed by three cases: short requests never switch,
mid-request bucket crossings switch once, no switch back afterwards.

`BestCandidateTable` is the immutable background table keyed by
`speed_table_version`, `quote_epoch`, `current_placement`, workload
(`prompt_rows`, `reused_prefix`, `remaining_decode`), and ALL THREE gates
(`min_tokens_per_second` plus both relative bars): a lower floor never serves
a higher one. A bucketed grid holds bounded short lists (at most 4
candidates per bucket) with fixed/per-row cost models, evaluated inline at
lookup where rankings cross inside a bucket. `pick_candidate` returns the
winner with its `(epoch, quote_id)`, a valid flag or invalidation reason,
and a bounded `steps_taken` (`<= kPickMaxSteps`): full-key invalidation, no
full scan, zero heap allocations.

---

## 6. PR plan

- **PR 1 (this PR):** the spec rewritten around the speed table;
  `SpeedTable`, `LayerWork` plus per-layer `layer_work` beside QSA, GQA,
  dense FFN, and MoE model code; `ExpertRowCounts`; dependency-ordered L3
  pricing; `BestCandidateTable` / `pick_candidate`; anti-flap; fake-quote
  CPU tests; the local lookup benchmark. CPU-only, zero runtime behavior
  change.
- **PR 2:** `CandidateQuote` from one target-bound quote to the split
  prefill/switch/decode quote under one `(epoch, quote_id)`; the disk read
  rate moves into `SpeedTable`; estimates rank labeled while capacity,
  return, and execution gates keep their rules.
- **PR 3:** boot measurement, fill-while-running (`measured_stage_ms`,
  router counts), cold experts on CPU, borrow/return between prefill and
  decode, then CPU attention.

---

## 7. Names

Types are `CamelCase`; fields, functions, and files are `snake_case`. No
`source`/`evidence`/`provenance` in public names; PCIe traffic uses `pcie`.

| Type (CamelCase) | Meaning |
|---|---|
| `SpeedTable` | Uniform hardware rates and fixed costs; replaces `StartupMeasurements` |
| `TimeCountedBy` (`measurement` / `physics_estimate` / `unknown`) | How a value was established |
| `Placement` | One phase's placement (`prefill` / `decode` per candidate) |
| `BestCandidateTable` | Immutable background lookup table |
| `ExpertRowCounts` | Routing: rows per expert per layer |
| `LayerWork` | One layer's ordered dependent stages plus inspectable accounting |

| Field / function (snake_case) | Meaning |
|---|---|
| `layer_work` | Each layer kind's formula in its model code |
| `vram_bytes_per_ms` | Device memory bandwidth |
| `gpu_flops_per_ms` | GPU compute by dtype |
| `ram_bytes_per_ms` | Host memory bandwidth |
| `cpu_flops_per_ms` | CPU compute by dtype and threads |
| `copy_start_ms` / `sync_ms` / `graph_capture_ms` | Launch / join / graph-recapture fixed costs |
| `measured_stage_ms` | Staged samples collected while running |
| `rows_per_expert` | Rows each expert serves in one pass |
| `pick_candidate` | Microsecond winning-candidate lookup |

Kept: `pcie_bytes_per_ms`, `disk_read_bytes_per_ms`, `BytesCountedBy`
(`backend_formula` / `measurement` / `estimate`), `RankCandidateQuote`
(PR 1's minimal pricing input; PR 2 owns `CandidateQuote`),
`min_tokens_per_second`, `OffloadCandidate` (carrying `prefill` and `decode`
placements), `RejectedCandidate`, `WiderIsSlower`.
