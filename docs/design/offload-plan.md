# OffloadPlan design: one rule from rows to plan to execution

Owner-directed design (2026-12-05; revised 2026-12-06: lookup key, pass splitting, graph capture, KV, R0 per committed token, expert counts, name clash, K-survivor cell closure, refusal-capable lookup, router counts that price without bounding, tableless fused decode pricing from real per-request geometry, per-candidate monotone pieces without global edges, noise-width survivor pruning, per-cell `K(cell)` with a `t_price` rows ladder, and per-segment 2-point startup measurement). [Section 15 of 2d-offload.md](2d-offload.md#15-owner-approved-planner-interface-contract-2026-12-05) stays the outer contract; this document fills in the types, functions, and algorithms.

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

Lookup key:
- `single` (one request: a prompt or one decode round): `(context_length c, rows r)` against that session's table.
- `fused_decode` (`launch_batch`, at most `FLYX_MAX_ROWS` rows): the launch's real geometry (`std::span<const RequestShape>`), meaning each request's `context_length` and `rows` plus its `session` (whose per-layer KV split comes from the baked state). It is priced exactly at lookup (Section 5) and has no table.
- Why fused has no `(R, A)` key: equal `R` and `A` can still be different work. Contexts `[0, 4]` and `[2, 2]` have equal `A`, but when host KV starts at position `2` they read different host bytes. Window attention counts pairs differently too. No short summary of a fused launch is safe, and its candidates are few (Section 5), so it is priced from the real geometry.
- Each kind is priced only from measurements of that kind. Single-request timings are never applied to fused launches.
- KV layout is session state, identical for every candidate of a unit, so attention time does not change which candidate wins; it changes only the absolute price. The choice between candidates is driven by expert and weight work and by moves.

Prefill passes are strictly single-request today (`core/exec/generation.cpp`), so only decode launches fuse.

For a unit `(context_length c, rows r)` and a candidate plan `P`, under the current residency `R0`:

    price(P, c, r) = move(R0 -> P.residency)
                   + sum over passes i of pass_time(P, c + i*w, rows_i)
                   + move(P.residency -> R0)

with `w = P.rows_per_pass`. The passes come from one function, `split_passes`, used by both the price and the executor, so what is priced is what runs. It applies every hard rule that exists today: `prefill_align`, the session's `seq_limits` `max_rows` and `max_snap_lag`, `FLYX_MAX_ROWS`, and the long-pass rules in `fresh_passes` / `first_long_pass`. The tail pass and the return that must finish before the first token are both in the price. Message-boundary cuts (`cuts_`) add passes equally to candidates and are honoured by the executor via `next_prefill_pass`, while fill-as-run records the real passes.

The best plan for `(c, r)` is the candidate with the lowest price. There is no special case for decode. A decode round saves milliseconds, while a residency round trip costs hundreds of milliseconds, so `R0` wins on its own. A long prompt picks a different residency only when the saving over its known passes beats the round trip. Nothing about future work is guessed, and the state always returns to `R0` after a unit.

Start and end state are inputs (for Section 15). In the formula above, `R0` stands for two baked inputs: `start_residency` (the residency the unit starts from) and `end_residency` (the residency it must leave behind). Both default to `R0` today. `PlanTable::build` takes them as parameters so Section 15 can add other start states without changing an interface.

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
- For each `w in W`, `R(w).experts_per_layer` = the largest count such that resident weights + `workspace(w)` + reserved KV fit under L2's shared VRAM admission rule (distinguishing already-loaded stays from cold admission, and enforcing the return fence).
- `cold_path` in the paths the backend reports it can run (`plan_facts`); `order` in `{pass_by_pass, layer_by_layer}`; `own_row_buffers = (w > shared buffer width)`.

For each candidate (`QuotedCandidate`), L2 quotes:
- `fits` (yes/no; unknown refuses);
- `workspace_bytes(w)`;
- residency move bytes in both outward and return directions (`evict_bytes`, `reload_bytes`, `invalidates_graph`, plus return move quotes against `end_residency`);
- per-layer L2 traffic overlays (`LayerTrafficOverlay`: per-layer `write_kv_to_host`, `weight_on_disk`, `weight_pageable_host`, `weight_upload_bytes`, `host_staging_bytes`, `disk_read_bytes`).

## 4. Pricing a candidate (L3, pure)

`pass_time` / `passes_time`:
1. For each layer, build `LayerWorkInput`:
   - `placement` from `layer_inputs_for` (baked `gpu_layers` and KV layout plus `experts_per_layer`, `cold_path`, `write_kv_to_host`, streaming flags) overlaid with that candidate's exact per-layer `LayerTrafficOverlay`;
   - `shape`: `ExecutionShape{rows, context_pos, rows_per_pass, cpu_threads, dtypes, fused_requests}`;
   - `expert_rows` from Section 6 (`bound_rows_per_expert`, populating both hot resident experts `r * top_k - T` and cold experts `D, T`).
2. Schedule the complete pass list in one call to `price_chunks` (`stage_schedule`), resolving compute stages via `KernelScope` and transfers via `TransferScope` (`pcie_h2d`, `pcie_d2h`, `disk`, `host_ram_stage`) through `TimeSource` using two-rule bounds (`sample_count >= 2` for provenance).
3. `layer_by_layer` order streams each non-resident layer once across all passes (`is_weight_upload_group`, `reads_prior_pass_kv`).

`move(A -> B)`: `residency_change_ms(shrink, evict_bytes) + residency_change_ms(grow, reload_bytes)`, plus `graph_capture_ms` once when the destination plan shape lacks a cached graph or the move invalidates graphs. Same-residency cached `move(A -> A) = 0`; same-residency uncached pays `graph_capture_ms` once (never twice on return); non-same-residency return checks the exact destination graph shape at `end_residency`.

Measured functions in L1 (`TimeSource`):
- `pcie_transfer_ms(direction, host_memory_class, bytes)`
- `residency_change_ms(direction, bytes)`
- `stage_ms(scope, axis, query_rows, query_context_pos)`
- `graph_capture_ms()`

Any missing scope or unproven price (`sample_count < 2` or estimate) marks `proven = false` or `ok = false` and refuses with exact diagnostics.

## 5. The table (L3 build, `core/exec` trigger)

Closing a cell on "same winner at both corners" is unsound (counterexample: `A = 1 + x + 4y` and `B = 2 + 4x + y` on `[0, 2]^2`, where `A` wins `(0, 0)` and `(2, 2)` while `B` wins `(0, 2)`). `PlanTable` uses K-survivor cell closure for `single`, and exact tableless pricing for `fused_decode`:

Key and domain:
- `single`: `(context_length c, rows r)` with `1 <= r <= r_max` and `c + r <= context_limit`. One single-request table per distinct per-layer KV split among the open sessions.
- `fused_decode`: NO table and NO `(R, A)` key. Its candidates:
  - Only plans keeping the current residency `R0` with width equal to the launch's rows (one pass, never split; narrower plans are not candidates) — at most the 3 cold paths the backend runs.
  - A move candidate is dropped ONLY when its round-trip move cost alone is `>=` the best no-move candidate's whole price (checked every time by physical bound, never assumed).
  - Each surviving candidate is priced exactly from the real launch geometry (`std::span<const RequestShape>`) into caller-owned `PickScratch` with zero allocation, and the cheapest wins (ties go to candidate order).
  - The same 1% lookup budget applies.

Monotonicity inside one `single` cell holds because:
- more work never takes less time (two-rule bounds);
- inside a cell, passes are pass-wise monotone: when `r` or `c` grows by one, every pass keeps or grows its rows and context, and passes are only appended, never removed or shrunk;
- inside a cell, every candidate uses the same `KernelScope` set, so a candidate is either priceable on the whole cell or nowhere in it.

Edges come from the code that branches:
- `split_passes_branch_points` reports where `split_passes` stops being pass-wise monotone (e.g., `width = 32, fresh_last = 0` splits `33` rows as `[32, 1]` and `34` as `[17, 17]`, so `34` is an edge; balanced splits after it grow pass by pass until `65`) plus `prefill_align`, `max_rows`, `max_snap_lag`, `base_chunk`, and `fresh_passes` / `first_long_pass` thresholds.
- Each model's `layer_work_branch_points` reports the rows and contexts where any stage's `KernelScope` changes, including shifted later-pass scopes.
- Initial edges = union of these branch points with measured breakpoints (and continuous coverage endpoints).

Build (`single`):
1. Start from **one cell** covering the whole domain (`1 <= r <= r_max`, `0 <= c`, `c + r <= context_limit`). There are **no global edges**: each candidate keeps its own branch points (from `split_passes`, `layer_work`, and measured breakpoints of the series it reads), cutting its domain into monotone pieces where its price is monotone and its `KernelScope` set is constant.
2. Priceability, piece by piece: on any cell `[lo, hi]`, consider every piece of candidate `c` meeting the cell, clipped to `[lo, hi]` -> `[p_lo, p_hi]`. `c` is priceable on the cell iff every meeting piece is priceable and proven at both clipped corners with continuous coverage. Unpriceable on every piece -> `c` is out; priceable on some pieces and not others -> split the cell. A single survivor is returned only when priceable on the whole cell.
3. Bounds & noise width: `low_c = min_{piece} price(p_lo)` and `high_c = max_{piece} price(p_hi)` (with one piece meeting the cell, simply `price(lo)` and `price(hi)`). Every priced time carries a **noise width** (`noise_ms`): the sum, over the stages and moves it prices, of the recorded `max_ms - min_ms` spread of the measured points those stages are read from (Section 11b).
4. Deduplication & survivors: deduplicate candidates whose resolved layer inputs, move cost, and pass lists are identical everywhere in the cell (keeping candidate order). Let `best` be the candidate with the lowest `high_c` (`best_high`). Keep priceable candidates with `low_c <= best_high`, then drop every survivor `c != best` with `best_high - low_c <= noise(best_high)` (measurements cannot distinguish them). Sort survivors by `(low_c, candidate_index)`.
5. Per-cell `K(cell)`: measure `t_price` (time to price one candidate) on a rows ladder at startup (plus `fused_decode` at `FLYX_MAX_ROWS`) and read it as a monotone series (`t_price(cell) = t_price(hi)`). Set `budget(cell) = 0.01 * min_possible_price(cell)` (1% of the cell's lowest possible price) and `K(cell) = max(1, floor(budget(cell) / t_price(cell)))`. A cell where `K = 1` because `t_price(hi) > budget(cell)` signals a pricer-speed defect to fix, not a cap on the table.
6. Close cell when `survivors.size() <= K(cell)` or when it is a 1-point cell (exact prices, ties by candidate order / `chooser`). Otherwise bisect on the axis with the larger span.

Lookup:
- `PickedPlan pick_offload_plan(const PlanTable&, const WorkKey&, PickScratch&)`.
- `enum class NoPlanReason { none, no_table, wrong_batch_kind, rows_out_of_range, context_out_of_range, launch_too_wide }`.
- Out-of-domain or batch-kind-mismatched keys return `{nullptr, reason}` with zero clamping and zero fallback.
- Zero allocation on 1-survivor `single`, multi-survivor `single`, and `fused_decode` lookups after `init_scratch(scratch)`.

Baked state (a change triggers rebuild): `R0` (`LayerResidency` per layer), open sessions' per-layer KV layouts, `MemoryTable` version, `SpeedTable` version, `cpu_threads`, drafter configuration, `cached_graph_plans`.

## 6. Expert counts (how many experts `r` rows touch)

- Physical upper bound (`physical_bound`), valid for every request: distinct non-resident experts `D <= min(n_non_resident, r * top_k)` and non-resident routed rows `T <= r * top_k`. Sole bound for buffer sizes, workspace sizes, `fits`, and memory quotes.
- Both hot resident expert GEMM rows (`r * top_k - T`) and cold non-resident expert rows (`D, T`) are populated in `bound_rows_per_expert` so both are priced.
- Measured router counts set the price via mean `E[D]`, `E[T]` per `(layer, resident_experts, rows)`, entering pricing ONLY when `sample_count >= 2` (tagged `ExpertTouchKind::measured_mean`). An eligible measured width returns its own exact mean clipped only by `physical_bound` (never overwritten by another width). Between healthy measured widths, two-rule interpolation applies clipped by `physical_bound`; unmeasured widths fall back to `physical_bound`.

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
- `table_built`: reason, kind, domain, `k_survivors`, `k_histogram`, `k_1_slow_pricer_cells`, `t_price_ms`, `t_price_ladder`, `fused_t_price_ms`, `shortest_unit_ms`, `budget_ms`, baked state, seam names, breakpoints, per-cell bounds, `best_hi`, `best_hi_noise_ms`, `k_budget`, `survivors` (with `noise_lo_ms`/`noise_hi_ms`), `dropped` (including `within_noise_width`), `series`, `value_bases`, `build_ms`.
- `lookup`: kind, input, `work_key` (`rows`, `context_length`, and `requests` for `fused_decode`), `cell`, `plan`, `price_parts`, `price`, `noise_ms`, `survivor_prices` (when multiple survivors), `lookup_us`.
- `refusal`: what refused, missing scope / `NoPlanReason`, invalidated items.

## 9. Load-time residency R0 (PR 4)

Greedy fill (`choose_residency`) reserving decode workspace and committed context state first, then filling remaining VRAM with weight & KV blocks ordered by measured time saved per resident byte per committed token (using fill-as-run `(round width, accepted tokens)` distribution when present, else plain decode `1 row, 1 token`).

## 10. What gets deleted

- Request-level pricing (`RequestWork` request fields, `DecodeIntervalQuote`, `price_decode_span`, `quote_decode_again_after_prefill`, `evaluate_switch`, `SwitchSaving`, `OffloadCandidate` request totals).
- `PlacementChangeQuote`, `Placement`, `pick_candidate`, `PickQuery`, `PickResult`, `picked_candidate`, `CandidateCostPiece`, `RankedRun`, `BestCandidateTable`, `kPickMaxSteps`.
- `KernelScope::phase`, `WorkPhase` as a key, `attention_work` as a key, `ExpertRowCounts::uniform_estimate`, `SpeedLimits` gates, `BatchCostModel::batch_ms`.

## 11. Work split

1. Section 6 physical bound & mean routing; delete `uniform_estimate`.
2. `OffloadPlan` (rename `Placement`); delete request-level pricing and `PlacementChangeQuote`.
3. `PassPricer` (`pass_time`, `passes_time`) & `price` on `stage_schedule` + `MoveCost` on `residency_change_ms`.
4. `PlanTable` K-survivor closure (single) + tableless zero-alloc fused pricing + `pick_offload_plan` (`PickedPlan`, `NoPlanReason`, `PickScratch`); delete old table machinery.
5. `CandidateSource` (`MemoryTable`) + `plan_shadow` wiring.
6. Docs sync (`docs/design/offload-plan.md`, `docs/design/2d-offload.md`).

## 11b. Startup measurement contract

These rules keep every measured speed-table entry honest:
1. **One measured time goes into one series**: a stage in `layer_work` corresponds to a backend event boundary (fused launches are declared as one stage). Block embed or other blocks' work never leaks into a stage's time. Check: stage times of one block run add up to the block's own event time within measured event overhead, else startup refuses.
2. **Device events for GPU, host clock for CPU**: event overhead is measured on an empty stream; CPU stages use the host clock around the real call.
3. **Real kernels only**: every stage runs its real serving kernel, dtype, dims, and thread count (including the real `ColdPool` / `cold_dot` path for CPU experts).
4. **At least two real points per segment**: the two-rule bound only interpolates between measured points. Each segment between two branch points counts as its own series and needs its own two real points: startup measurement places both ends of every queryable segment from the branch points reported by the model and backend (e.g., `gdn_round_max_rows` and `gdn_round_max_rows + 1`, `FLYX_MAX_ROWS` and `FLYX_MAX_ROWS + 1`, `moe_prefill_min_rows - 1` and `moe_prefill_min_rows`, `qsa_token_budget` and `qsa_token_budget + 1`), plus the ladder points inside each segment. PCIe is measured per direction (`H2D`, `D2H`) and host memory class (`pinned`, `pageable`) on a byte ladder; residency change is measured at two real expert deltas; graph capture is a full-model capture on a fresh plan each time.
5. **One axis varies at a time**: attention points along context keep KV placement fixed (all on device for the device-KV series); crossing a KV boundary is refused.
6. **Kernel switches are separate scopes**: where the backend switches kernel by rows or context, each side is its own scope measured on its own side.
7. **Warm-up before timing**: one discarded run per kernel and shape before timed samples, recording `min_ms` and `max_ms` (`spread_ms = max_ms - min_ms`).
8. **Noise and cache-level branches**: a rule pair inside the points' recorded min-max spread is noise, not a violation. A real branch (kernel switch, QSA `token_budget`, GPU L2 or CPU L3 working-set boundary) is an edge that the two rules never reach across. A true rule violation outside the spread with no branch between points is recorded as a kernel defect and applies per-rule invalidation (keeping an upper bound of measured data, never falling back).
9. **Startup time**: large residency deltas take 2 samples (the minimum required per point); warm boots reuse persisted series keyed by GPU, driver, backend build, and model.

## 12. Acceptance

- Unit tests cover: decode stay vs long prompt move; `fused_decode` isolation, no table, real per-request geometry (`1+3` vs `2+2`, `[0, 4]` vs `[2, 2]` with host KV starting at position `2`, per-session KV split, sliding window, narrower plan refusal, physical move bound check); shared `split_passes` parity with `Generation::prefill` (and zero default-off regression); per-candidate pieces without global edges (mixed-priceability split, `[32, 1] -> [17, 17]` at `34`, interior unmeasured scope gap, shifted later-pass scope gap); noise-width propagation and `best_high - low_c <= noise(best_high)` pruning; per-cell `K(cell)` and `t_price` rows ladder; O(log M) multi-pass affine collapse exactness against brute-force pass-by-pass scheduling; per-segment 2-point startup probe placement; single `graph_capture_ms` payment & exact destination graph shape matching; single-sample provenance refusal; missing-scope refusal; strictly zero-alloc lookup on 1-survivor, multi-survivor, and fused paths with bounded steps; monotonicity property test; Section 5 counterexample (`A = 1 + x + 4y, B = 2 + 4x + y`); every `NoPlanReason` refusal without clamping/fallback; Section 6 `>= 2`-unit exact-width router mean rule + hot/cold resident GEMMs + `physical_bound` isolation; single L2-issued `QuotedCandidate` handoff + loaded-stay incremental admission; plan trace JSON completeness; real-scale cell count, survivor histogram, `K` histogram, measured `t_price`, build time, and lookup p50/p99.

## 12b. Optimality verification

Two comparisons for every dry-run unit (across target models and decode/prefill/fused workloads):
1. **Plan optimality**: compare `pick_offload_plan`'s choice against both a hand-computed physics optimum (from per-layer bytes/FLOPs, router hit rates, and hardware peaks assuming perfect overlap) and an offline brute-force search optimum over the same measured speed table across a finer uniform grid plus per-layer refinement.
   - If offline search matches our pick while differing from physics, a measured kernel sits below its physical limit (performance-phase kernel work).
   - If offline search beats our pick beyond measurement noise, the planner lost (candidate grid, uniform experts per layer, or survivor pruning defect).
2. **Execution speed**: after runtime execution lands, compare measured stage times from `--plan-trace` against physical limits (`bytes / peak_bw` or `flops / peak_math`) to rank kernel work, and compare predicted prices against measured times to catch speed-table or formula defects beyond recorded spread.

## 13. Replaceable seams

Every replaceable assumption sits behind one seam recording its `implementation_name()` in `PlanSeamNames`:
- `WorkKey` (`BatchKind`, `rows`, `context_length`, `std::span<const RequestShape> requests`) / `make_work_key`
- `CandidateSource::enumerate`
- `layer_inputs_for`
- `split_passes` / `next_prefill_pass` / `split_passes_branch_points`
- `PassPricer`
- `TimeSource`
- `ExpertTouchSource`
- `MoveCost`
- `choose`
- `PlanTable` / `pick_offload_plan`
- `PlanExecutor` (`core/exec`)
- `MeasurementSink` (`core/exec`)
- `choose_residency` / `resplit`

Lookup reads the built `PlanTable` and in multi-survivor cells (or `fused_decode`) invokes only the bound `PassPricer`, `MoveCost`, and `chooser` into caller-owned `PickScratch` with zero heap allocation within the 1% lookup budget.

## 14. Names (decided)

`OffloadPlan`, `pick_offload_plan`, `PickedPlan`, `NoPlanReason`, `PickScratch`, `RequestShape`, `pass_time`, `residency_change_ms`, `pcie_transfer_ms`, `own_row_buffers`, `experts_per_layer`, `split_passes`, `next_prefill_pass`, `BatchKind` (`single`, `fused_decode`), `LoadLayout`, `WorkKey`, `make_work_key`, `CandidateSource`, `QuotedCandidate`, `layer_inputs_for`, `PassRules`, `PassList`, `PassShape`, `PassPricer`, `PricedTime`, `stage_ms`, `expert_touch`, `physical_bound`, `MoveCost`, `choose`, `PricedCandidate`, `PlanTable`, `LayerResidency`, `dense_on_device`, `resident_experts`, `kv_device_positions`, `BakedState`.

Removed: `Placement`, `pick_candidate`, `PlacementChangeQuote`, `RequestWork` request fields, `uniform_estimate`, `WorkPhase` as a key, `attention_work` as a key.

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
