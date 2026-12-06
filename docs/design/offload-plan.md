# OffloadPlan design: one rule from rows to plan to execution

Owner-directed design (2026-12-05; revised 2026-12-06 after review: lookup key, pass splitting, graph capture, KV, R0 per committed token, expert counts, name clash, K-survivor cell closure, refusal-capable lookup, and router counts that price without bounding). [Section 15 of 2d-offload.md](2d-offload.md#15-owner-approved-planner-interface-contract-2026-12-05) stays the outer contract; this document fills in the types, functions, and algorithms.

## 0. Owner rules this design follows

- Input is the current state plus the length of the next work; the table lookup returns the best plan; the executor runs it. L3 does not distinguish prefill from decode.
- Whether to move weights depends only on rows. Few rows (short prefill, decode): mostly MoE offload. One row: all-MoE offload or none. Tens of thousands of rows: all experts active, transfer covered by compute, vertical offload.
- Moving weights is part of the current state; the time to move them comes from measurement and is part of the plan's price.
- Time comes only from measurement (two-rule bounds between measured points). Nothing guessed; unmeasured refuses. No fallback logic. Every rule derives from physics or a resource limit.
- Layers: models give formulas; the backend answers how much and executes; `core/plan` is pure; `core/exec` is the only caller of the backend.

## 1. One pricing rule for every unit of work

A unit of work is what runs next without interruption:
- a prompt (or the rest of one): `rows` = tokens left to prefill, `context_length` = KV already present;
- one decode round: `rows = 1 + drafts`, known when the round is formed;
- one fused decode launch (`launch_batch`): several requests in one launch.

Lookup key (revised 2026-12-06): batch kind + total rows `R` + `attention_work` `A` (plus `context_length` for `single`).
- `A = sum over requests of (r_i * c_i + r_i * (r_i + 1) / 2)`: attention over the KV already present plus the causal pairs among the new rows. A rows-weighted mean context drops the `r_i^2` term, so `1+3` rows and `2+2` rows at the same context would collide (`7` vs `6` new causal pairs at `c = 0`).
- Batch kind is discrete: `single` (one request: a prompt or one decode round) or `fused_decode` (`launch_batch`, at most `FLYX_MAX_ROWS` rows). Each kind is priced only from measurements of that kind; single-request timings are never applied to fused batches.
- For `single`, `A` is a function of `(c, r)`, so callers pass `(context_length, rows)`.
- KV layout is session state, identical for every candidate of a unit, so attention time does not change which candidate wins; it changes only the absolute price. The choice between candidates is driven by expert and weight work and by moves.

Prefill passes are strictly single-request today (`core/exec/generation.cpp`), so only decode launches fuse.

For a unit `(context_length c, rows r)` and a candidate plan `P`, under the current residency `R0`:

    price(P, c, r) = move(R0 -> P.residency)
                   + sum over passes i of pass_time(P, c + i*w, rows_i)
                   + move(P.residency -> R0)

with `w = P.rows_per_pass`. The passes come from one function, `split_passes`, used by both the price and the executor, so what is priced is what runs. It applies every hard rule that exists today: `prefill_align`, the session's `seq_limits` `max_rows` and `max_snap_lag`, `FLYX_MAX_ROWS`, and the long-pass rules in `fresh_passes` / `first_long_pass`. The tail pass and the return that must finish before the first token are both in the price. Message-boundary cuts (`cuts_`) add passes equally to candidates and are honoured by the executor via the shared step helper `next_prefill_pass`, while fill-as-run records the real passes.

The best plan for `(c, r)` is the candidate with the lowest price. There is no special case for decode. A decode round saves milliseconds, while a residency round trip costs hundreds of milliseconds, so `R0` wins on its own. A long prompt picks a different residency only when the saving over its known passes beats the round trip. Nothing about future work is guessed, and the state always returns to `R0` after a unit.

Start and end state are inputs (2026-12-06, for Section 15). In the formula above, `R0` stands for two baked inputs: `start_residency` (the residency the unit starts from) and `end_residency` (the residency it must leave behind). Both default to `R0` today. `PlanTable::build` takes them as parameters so Section 15 can add other start states without changing an interface.

## 2. OffloadPlan

One type in `core/plan` (replacing `Placement`; one type, no copy):

    struct OffloadPlan {
      // Residency for this unit (persistent part; a move when it differs from R0).
      int experts_per_layer;                  // resident routed experts per MoE layer (set_expert_residency)
      // Per-pass execution (no move).
      int rows_per_pass;                      // pass width w
      interfaces::ColdExpertPath cold_path;   // non-resident experts: gpu_reads_ram | gpu_and_cpu | cpu
      interfaces::PrefillOrder order;         // pass_by_pass | layer_by_layer
      bool own_row_buffers;                   // w exceeds the load's shared buffers (ABI flyx_program::temporary)
      bool operator==(const OffloadPlan&) const = default;
    };

What is NOT in it, and why:
- Whole-layer residency (`gpu_layers`) is fixed at load; the backend has no runtime hook to change it. It lives in the baked state. Non-resident layers are streamed per pass, priced by their stages. For MoE models vertical offload for tens of thousands of rows is reached by evicting experts plus `layer_by_layer` order.
- KV placement. KV is part of its layer (Section 7): each layer's KV boundary sits in that layer's residency record next to its weights, set at load and admission, so it is state. A prefill's round trip moves experts only, so no plan field changes KV.
- CPU attention. Future extensions add a per-pass field saying which layers or KV ranges compute on CPU; no placeholder field now.
- The per-layer CPU share inside `gpu_and_cpu` (`HybridPool`, `cpu_share_of_255`) is an internal physical balance rule, not a plan choice.
- The CUDA backend's internal load-time struct is `LoadLayout` (`backends/cuda/runtime/offload/load_layout.h`), so `OffloadPlan` has one meaning.
- Which experts are resident is determined by the backend's routing profile (`set_expert_residency`); the plan carries only the count.

The table also stores each cell's survivor prices and price parts (`move_out_ms`, `pass_ms`, `move_back_ms`) for logs, traces, and shadow comparison.

## 3. Candidates (L2, MemoryTable)

L2 enumerates a small, finite set from memory facts only (`CandidateSource::enumerate`):
- Width grid `W = {1, 2, 4, ..., w_max}`. `w_max` is the largest width whose row buffers fit when every routed expert is evicted, derived from workspace bytes vs free VRAM.
- For each `w in W`, `R(w).experts_per_layer` = the largest count such that resident weights + `workspace(w)` + reserved KV fit in the VRAM budget.
- `cold_path` in the paths the backend reports it can run (`plan_facts`); `order` in `{pass_by_pass, layer_by_layer}`; `own_row_buffers = (w > shared buffer width)`.

For each candidate (`QuotedCandidate`), L2 quotes:
- `fits` (yes/no; unknown refuses);
- `workspace_bytes(w)`;
- residency move bytes in each direction: `evict_bytes` and `reload_bytes`;
- `invalidates_graph`;
- per-layer L2 streaming upload quotes (`LayerUploadQuote`: `weight_on_disk`, `weight_pageable_host`, `weight_upload_bytes`, `host_staging_bytes`, `disk_read_bytes`) and `write_kv_to_host`.

## 4. Pricing a candidate (L3, pure)

`pass_time` / `passes_time`:
1. For each layer, build `LayerWorkInput`:
   - `placement` from `layer_inputs_for` (baked `gpu_layers` and KV layout plus `experts_per_layer`, `cold_path`, `write_kv_to_host`, streaming flags) overlaid with L2 per-plan `LayerUploadQuote`s;
   - `shape`: `ExecutionShape{rows, context_pos, rows_per_pass, cpu_threads, dtypes, attention_work}`;
   - `expert_rows` from Section 6 (`bound_rows_per_expert`, populating both hot resident experts `r * top_k - T` and cold experts `D, T`).
2. Schedule the complete pass list in one call to `price_chunks` (`stage_schedule`), resolving compute stages via `KernelScope` and transfers via `TransferScope` (`pcie_h2d`, `pcie_d2h`, `disk`, `host_ram_stage`) using two-rule bounds (`sample_count >= 2` for provenance).
3. `layer_by_layer` order streams each non-resident layer once across all passes (`is_weight_upload_group`, `reads_prior_pass_kv`).

`move(A -> B)`: `residency_change_ms(shrink, evict_bytes) + residency_change_ms(grow, reload_bytes)`, plus `graph_capture_ms` once when the destination plan lacks a cached graph or the move invalidates graphs. Same-residency cached `move(A -> A) = 0`; same-residency uncached pays `graph_capture_ms` once (never twice on return); non-same-residency return checks destination `R0`'s cache state.

Measured functions in L1 (`TimeSource`):
- `pcie_transfer_ms(direction, host_memory_class, bytes)`
- `residency_change_ms(direction, bytes)`
- `stage_ms(scope, axis, query_rows, query_context_pos)`
- `graph_capture_ms()`

Any missing scope or unproven price (`sample_count < 2` or estimate) marks `proven = false` or `ok = false` and refuses with exact diagnostics.

## 5. The table (L3 build, `core/exec` trigger)

Revised 2026-12-06: closing a cell on "same winner at both corners" is unsound (counterexample: `A = 1 + x + 4y` and `B = 2 + 4x + y` on `[0, 2]^2`, where `A` wins `(0, 0)` and `(2, 2)` while `B` wins `(0, 2)`). `PlanTable` uses K-survivor cell closure:

Key and domain:
- `single`: `(context_length c, rows r)` with `1 <= r <= r_max` and `c + r <= context_limit`. `A` is derived from `(c, r)`.
- `fused_decode`: `(total rows R, attention_work A)` with `1 <= R <= FLYX_MAX_ROWS` and `R <= A <= R * context_limit`. It keys on `A` directly, never on a mean context.

Monotonicity inside one cell holds because two-rule series bounds are monotone and `split_passes` is prefix-stable inside every cell (initial edges include measured breakpoints plus `split_passes` non-tail rule boundaries: `prefill_align`, `max_rows`, `max_snap_lag`, `base_chunk`, `fresh_passes` / `first_long_pass`).

Build:
1. Initial edges: measured breakpoints of read series plus `split_passes` rule boundaries (and every integer `1..FLYX_MAX_ROWS` on rows for `fused_decode`).
2. Priceability: candidates priceable & proven at both corners are priceable on the cell; unpriceable at `lo` are out; priceable at `lo` but not at `hi` splits the cell. Cells completely outside the domain diagonal are marked unreachable without failing the build.
3. Deduplication & survivors: deduplicate candidates with identical layer inputs, pass lists, order, buffer flag, and corner prices at both corners (keeping candidate order). Let `best_hi` be the lowest `hi` price among priceable candidates; survivors are all candidates with `price_lo <= best_hi`, sorted by `(price_lo, candidate_index)`.
4. Close cell when `survivors.size() <= K` (`K = max(1, floor(budget / t_price))`, `budget = 1%` of shortest 1-row ctx-0 `R0` unit's priced time, `t_price` caller-supplied).
5. Otherwise bisect on the axis with larger span down to `1x1` (resolved by `chooser` / candidate order).

Lookup:
- `PickedPlan pick_offload_plan(const PlanTable&, const WorkKey&, PickScratch&)`.
- `enum class NoPlanReason { none, no_table, wrong_batch_kind, rows_out_of_range, context_out_of_range, attention_work_out_of_range }`.
- Out-of-domain or batch-kind-mismatched keys return `{nullptr, reason}` with zero clamping and zero fallback.
- Descend binary tree (bounded depth). On 1 survivor: zero-alloc direct return. On `> 1` survivors: price each survivor at the exact key via the table's pricer & move cost into caller-owned `PickScratch` and return the cheapest (ties -> candidate order).

Baked state (a change triggers rebuild): `R0` (`LayerResidency` per layer), open sessions' per-layer KV layouts, `MemoryTable` version, `SpeedTable` version, `cpu_threads`, drafter configuration, `cached_graph_plans`.

## 6. Expert counts (how many experts `r` rows touch)

- Physical upper bound (`physical_bound`), valid for every request: distinct non-resident experts `D <= min(n_non_resident, r * top_k)` and non-resident routed rows `T <= r * top_k`. Sole bound for buffer sizes, workspace sizes, `fits`, and memory quotes.
- Both hot resident expert GEMM rows (`r * top_k - T`) and cold non-resident expert rows (`D, T`) are populated in `bound_rows_per_expert` so both are priced.
- Measured router counts set the price via mean `E[D]`, `E[T]` per `(layer, resident_experts, rows)`, entering pricing ONLY when `sample_count >= 2`, with two-rule bounds between measured row counts clipped by `physical_bound`. A single observation never lowers expectations at other row counts.

## 7. State that must not churn

- KV belongs to its layer (`LayerResidency { bool dense_on_device; int resident_experts; int kv_device_positions; }`).
- Per-session KV layouts stay fixed until explicitly re-split behind `Session::relayout` (`core/session/session.h`); KV is never moved alongside weights during a wide prefill.
- Lowered backend plans (`flyx_plan`) are cached per distinct `OffloadPlan` in `core/exec`.

## 8. Executor (`core/exec`) and backend contract

For each unit:
    picked = pick_offload_plan(table, key, scratch)   // refusal -> fail unit with NoPlanReason
    plan = *picked.plan
    if plan.experts_per_layer != R0: L4 apply (shrink via set_expert_residency)
    run passes with cached flyx_plan for plan
    if moved: L4 return (grow back)

Plan trace (`--plan-trace <file>`, JSON lines; off by default):
- `table_built`: reason, kind, domain, `k_survivors`, `t_price_ms`, `shortest_unit_ms`, `budget_ms`, baked state, seam names, breakpoints, per-cell bounds, `best_hi`, `survivors`, `dropped`, `series`, `value_bases`, `build_ms`.
- `lookup`: kind, input, `work_key` (`rows`, `context_length`, `attention_work`), `cell`, `plan`, `price_parts`, `price`, `survivor_prices` (when multiple survivors), `lookup_us`.
- `refusal`: what refused, missing scope / `NoPlanReason`, invalidated items.

## 9. Load-time residency R0 (PR 4)

Greedy fill (`choose_residency`) reserving decode workspace and committed context state first, then filling remaining VRAM with weight & KV blocks ordered by measured time saved per resident byte per committed token (using fill-as-run `(round width, accepted tokens)` distribution when present, else plain decode `1 row, 1 token`).

## 10. What gets deleted

- Request-level pricing (`RequestWork` request fields, `DecodeIntervalQuote`, `price_decode_span`, `quote_decode_again_after_prefill`, `evaluate_switch`, `SwitchSaving`, `OffloadCandidate` request totals).
- `PlacementChangeQuote`, `Placement`, `pick_candidate`, `PickQuery`, `PickResult`, `picked_candidate`, `CandidateCostPiece`, `RankedRun`, `BestCandidateTable`, `kPickMaxSteps`.
- `KernelScope::phase`, `WorkPhase` as a key, `ExpertRowCounts::uniform_estimate`, `SpeedLimits` gates, `BatchCostModel::batch_ms`.

## 11. Work split

1. Section 6 physical bound & mean routing; delete `uniform_estimate`.
2. `OffloadPlan` (rename `Placement`); delete request-level pricing and `PlacementChangeQuote`.
3. `PassPricer` (`pass_time`, `passes_time`) & `price` on `stage_schedule` + `MoveCost` on `residency_change_ms`.
4. `PlanTable` K-survivor closure + `pick_offload_plan` (`PickedPlan`, `NoPlanReason`, `PickScratch`); delete old table machinery.
5. `CandidateSource` (`MemoryTable`) + `plan_shadow` wiring.
6. Docs sync (`docs/design/offload-plan.md`, `docs/design/2d-offload.md`).

## 12. Acceptance

- Unit tests cover: decode stay vs long prompt move; `fused_decode` isolation & `(R, A)` `1+3` vs `2+2`; shared `split_passes` parity with `Generation::prefill`; single `graph_capture_ms` payment & rebuild drop; single-sample provenance refusal; missing-scope refusal; 1-survivor zero-alloc lookup & bounded steps; `PickScratch` capacity reuse; monotonicity property test (`price(c, r+1) >= price(c, r)` & `price(c+1, r) >= price(c, r)`); Section 5 counterexample (`A = 1 + x + 4y, B = 2 + 4x + y`); every `NoPlanReason` refusal without clamping/fallback; Section 6 `>= 2`-unit router mean rule + hot/cold resident GEMMs + `physical_bound` isolation; L2 `LayerUploadQuote` + `layer_by_layer` multi-pass amortization; plan trace JSON completeness; real-scale cell count, survivor histogram, `K`, `t_price`, build time, and lookup p50/p99.

## 13. Replaceable seams

Every replaceable assumption sits behind one seam recording its `implementation_name()` in `PlanSeamNames`:
- `WorkKey` / `make_work_key`
- `CandidateSource::enumerate`
- `layer_inputs_for`
- `split_passes` / `next_prefill_pass`
- `PassPricer`
- `TimeSource`
- `ExpertTouchSource`
- `MoveCost`
- `choose`
- `PlanTable` / `pick_offload_plan`
- `PlanExecutor` (`core/exec`)
- `MeasurementSink` (`core/exec`)
- `choose_residency` / `resplit`

Lookup reads the built `PlanTable` and in multi-survivor cells invokes only the table's bound `PassPricer`, `MoveCost`, and `chooser` into caller-owned `PickScratch` within the 1% lookup budget.

## 14. Names (decided)

`OffloadPlan`, `pick_offload_plan`, `PickedPlan`, `NoPlanReason`, `PickScratch`, `pass_time`, `residency_change_ms`, `pcie_transfer_ms`, `own_row_buffers`, `experts_per_layer`, `split_passes`, `next_prefill_pass`, `attention_work`, `BatchKind` (`single`, `fused_decode`), `LoadLayout`, `WorkKey`, `make_work_key`, `CandidateSource`, `QuotedCandidate`, `layer_inputs_for`, `PassRules`, `PassList`, `PassShape`, `PassPricer`, `PricedTime`, `stage_ms`, `expert_touch`, `physical_bound`, `MoveCost`, `choose`, `PricedCandidate`, `PlanTable`, `LayerResidency`, `dense_on_device`, `resident_experts`, `kv_device_positions`, `BakedState`.

Removed: `Placement`, `pick_candidate`, `PlacementChangeQuote`, `RequestWork` request fields, `uniform_estimate`, `WorkPhase` as a key.

## 15. Moves off the critical path (performance phase; 2026-12-06)

Two future latency cases beyond the current round-trip baseline:
1. Decode runs narrow and deep (most experts in RAM, most layers in VRAM), while the next prefill (tool result or next turn) runs wide and shallow; moving after decode ends avoids waiting before the prefill's first token.
2. Speculative rounds vary between 1–3 rows and 8–16 rows.

What Sections 1–14 already do:
- Prefill prices outward and return moves and changes residency only when pass savings exceed both moves (only experts move at runtime; whole-layer residency is fixed at load).
- Each round looks up its actual row count (`1 + drafts`) known before launch, and chooses the cold path per pass without moving weights; the decode resident set is chosen at load over the measured round-width distribution.

Design for the performance phase (deferred after the initial refactor):
1. **Price from the actual state**: a unit's `start_residency` (`Section 1`) can be `R0`, a waiting state `R_wait`, or a partially moved per-layer `LayerResidency`.
2. **Waiting state**: when decode ends with nothing queued, a background mover heads toward `R_wait` (chosen by the same greedy ratio over next-unit row distribution); arriving work pauses the mover at the next layer boundary and prices from the state in place.
3. **Overlap return with compute**: after prefill, decode round 1 begins while experts stream back layer by layer.
4. **Backend primitives needed**: asynchronous copy-engine residency changes with graph-safe per-layer pointer publication (no CUDA graph invalidation), plus runtime whole-layer remapping.
5. **Scope**: the initial refactor only keeps `start_residency` and `end_residency` as `PlanTable::build` inputs; background moving and async primitives belong to the performance phase and must be benchmarked end-to-end on target hardware.
