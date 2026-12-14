# OffloadPlan design: one rule from rows to plan to execution

> This document records the earlier planner design. For the active loader and supported options,
> see [unified loading and request planning](weight-offload.md). Enabling `FLYX_USE_NEW_PLANNER` is an error. The
> files and symbols this document names (`PlanPrices`, `PassPricer`, `MeasurementSink` and the rest) have been removed
> from the tree; they are the code as it was.

Owner-directed design (2026-12-05; revised 2026-12-06: lookup key, pass splitting, graph capture, KV, R0 per committed token, expert counts, name clash, refusal-capable lookup, router counts that price without bounding, tableless fused decode pricing from real per-request geometry, and Section 5 fifth revision: `PlanPrices` with no 2D table, `SplitInput`, executor-model fixes `a-e`, interned programs, certified affine pieces & residue-indexed prefix sums, exact lower-bound pruning, strict two-rule non-extrapolation, and per-segment 2-point startup measurement). [Section 15 of 2d-offload.md](2d-offload.md#15-owner-approved-planner-interface-contract-2026-12-05) stays the outer contract; this document fills in the types, functions, and algorithms.

## 0. Owner rules this design follows

- Input is the current state plus the length of the next work; the table lookup returns the best plan; the executor runs it. L3 does not distinguish prefill from decode.
- Whether to move weights depends only on rows. Few rows (short prefill, decode): mostly MoE offload. One row: all-MoE offload or none. Tens of thousands of rows: all experts active, transfer covered by compute, vertical offload.
- Moving weights is part of the current state; the time to move them comes from measurement and is part of the plan's price.
- Time comes only from measurement (two-rule bounds between measured points). Nothing guessed; unmeasured refuses. No fallback logic. Every rule derives from physics or a resource limit.
- Layers: models give formulas; the backend answers how much and executes; `core/plan` is pure; `core/exec` is the only caller of the backend.

## 1. One pricing rule for every unit of work

A unit of work is what runs next without interruption:
- a prompt (or the rest of one) gives the number of tokens left to prefill;
- one decode round: `rows = 1 + drafts`, known when the round is formed;
- one fused decode launch (`launch_batch`): several requests in one launch.

The lookup takes the current `PlanState` and a `WorkKey`.
- `single` identifies the session and rows to fill.
- `fused_decode` identifies each request's rows and session in a `std::span<const RequestShape>`. The launch runs at most `FLYX_MAX_ROWS` rows and is priced exactly at lookup (Section 5).
- The state supplies each session's filled KV length alongside its per-layer KV layout.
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

Start and end state are inputs (for Section 15). In the formula above, `R0` stands for two baked inputs: `start_residency` (the residency the unit starts from) and `end_residency` (the residency it must leave behind). Both default to `R0` today. `PlanPrices::build` takes them as parameters so Section 15 can add other start states without changing an interface.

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

`PlanPrices` also records candidate evaluations and price parts (`move_out_ms`, `pass_ms`, `move_back_ms`, `noise_ms`) into `PickScratch` for logs, traces, and shadow comparison.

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

## 5. Direct pricing (`PlanPrices`, no table; fifth revision)

There is **no 2D cell-bisection table**, no `PlanTable`, no `survivors`, no `K`, and no noise-width survivor pruning. The fast path prices the unit directly through `PlanPrices` structures built in the background on `BakedState` change and swapped atomically.

### Run first, then tune the math
- The pricing math is one module behind the `PlanPrices` seam (`PlanPrices::build` and `pick_offload_plan`). The engine, the executor, and the plan trace depend only on that interface, so work on the pricing math never touches them.
- The seam has two implementations selected by `PlanDomain::plain_mode`:
  - **Plain (`plain_plan_prices`)**: replays each pass with `PassPricer`, the same replay used as the reference. A run of at most 16 equal-width passes is replayed pass by pass; a longer run replays its first pass, its last pass, and the pass nearest each measured context point inside the run, interpolating straight between neighbors. Tails and irregular passes are replayed directly. No compiled runs, no certificates, and no pruning. The trace labels sampled run prices `"sampled"`.
  - **Compiled (`PlanPrices`)**: the compiled affine/prefix-sum/pruning path described below.
- Decode lookup cadence under `plain`: within one generation, each decode width is looked up the first time it occurs and reused for every later round of the same width in that generation; prefill looks up once at its start. A `PlanPrices` rebuild clears the reuse cache. `--plan-trace` records each first lookup and how many rounds reused it.
- Invariants never relaxed in either mode:
  - the new planner stays off by default (`FLYX_USE_NEW_PLANNER` unset);
  - memory admission is never exceeded;
  - with the flag on, a unit with no priceable candidate refuses with the missing scope named and never falls back to the old planner silently;
  - the executor runs what the picked plan says.
- Every `WorkStage` explicitly declares its single work axis (`WorkAxis::flops`, `WorkAxis::bytes`, or `WorkAxis::attention_work`), and a scope's series only ever holds that one quantity. When GPU MoE has zero GPU expert work (`hot_rows + gpu_cold_rows == 0`) and only moves activations for CPU handoff, it is declared as its own `moe_gpu_act` stage on the `bytes` axis rather than placing a 0-FLOP point on `moe_gpu`'s FLOP series.
- Startup measurement caching shares kernel scopes (by dtype + dims) and raw PCIe/host-RAM/sync measurements by `GPU + driver + build`, while keying model-specific non-kernel measurements (`graph_capture_ms` and `residency_series`) by `GPU + driver + build + model`. Once a plan's graph is captured in `cached_graph_plans`, subsequent lookups charge `0.0 ms` for graph capture.

### Executor-model alignment (`a-e`)
The pricer models the exact executor that runs:
- **a. Dense weight slots**: fixed `LayerRing` slot binding per archived block across intervening resident nodes; prior consumer release is a predecessor of slot reuse alongside copy-stream FIFO, upload-ready, consume, and host bounce wait.
- **b. Order**: prices the real outer calls — node, then balanced sub-pass within one `forward_layer_major` invocation (charging held uploads once per group), while keeping pass-major valid for separate invocations.
- **c. Cold accounting (`gpu_and_cpu`)**: models assigned GPU mapped pairs and CPU pairs separately (mapped/device work, mailbox D2H, CPU compute, return H2D, and stable merge order) using measured conditional shares or priced share law rather than counting `gpu_and_cpu` as all-CPU.
- **d. Mapped projection hold**: distinguishes route-dependent gathers, direct mapped loads, full staged projections (`StagingRing<3>` held across sub-passes before the router runs), and predicted prefetch.
- **e. Shared RAM**: uses joint class-specific service evidence (`ConcurrentRamProfile` measured at matched bytes, threads, and host class for CPU-only, DMA-only, concurrent CPU+DMA, and bidirectional H2D+D2H). Where concurrent profiles are absent, serialized RAM fallback is explicitly labeled as a conservative score.

### Key and domain
- `single`: `(context_length c, rows r)` with `1 <= r <= r_max` and `c + r <= context_limit`, plus caller-supplied `SplitInput` (`PassRules` + `cuts`), against that session's `PlanPrices`.
- `fused_decode`: NO `(R, A)` summary key. Priced directly from real per-request geometry (`std::span<const RequestShape>`) into caller-owned `PickScratch` with zero allocation. Candidates keep current residency `R0` at width equal to launch rows (never split), plus any move candidate whose round-trip move cost alone is strictly below the best stay price.

### Build (`PlanPrices::build` — background, debounced, atomic swap)
1. **Candidates**: enumerate via `CandidateSource`; merge candidates whose lowered program, split, effective residency, graph state, and moves are equal over the domain (keeping earliest canonical ID on ties).
2. **Interned programs**: intern each bare program once preserving layer order; layers sharing an execution signature share leaf handles while keeping layer-specific state numbers (hot expert IDs, KV boundary, neighbors).
3. **Full-width run sums**: for each candidate and full width `w`, compile a fast run sum over pass start context `p` in one of two build-time forms:
   - **Certified affine pieces** on `[p0, p1]` ONLY when (i) every primitive release and service time is affine on `[p0, p1]` in the same proved branch domain, (ii) event set and resource edges are fixed, and (iii) one source-to-sink path attains the makespan across `[p0, p1]` (certified via exact tight-edge intersection `T(p0) ∩ T(p1)` + endpoint witness line crossing + midpoint leaf linearity + straddling-boundary isolation).
   - **Residue-indexed prefix sums** (`P[k] = sum_{j=0}^{k-1} t(p_base + j*w)`) where any affine condition fails (`O(1)` sum per full-width run without certifying linearity).
   - Coupled / `layer_by_layer` / shared-RAM multi-pass regimes use direct schedule evaluation (`RunForm::direct_schedule`).
4. **Hot decode scalar path**: precompile direct scalar profiles for single-pass decode widths `u in 1..FLYX_MAX_ROWS`.
5. **Tail coverage & strict non-extrapolation**: declare per-segment tail coverage (`width_independent_law`, `cross_width_bound`, or `refusal`). The two-rule bound strictly refuses queries `< first_healthy` or `> last_healthy` (zero extrapolation). Cross-width bounds use exact fixed-`p` attention work `U(u,p) = min(U(b,p), U(a,p) * work(u,p)/work(a,p))`.
6. **Moves & graph capture**: precompute `M_out`, `M_back`, and uncached `graph_capture_ms` once per merged candidate, plus `JoinStats` telemetry.

### Lookup (`pick_offload_plan`)
- `PickedPlan pick_offload_plan(const PlanPrices&, const WorkKey&, const SplitInput&, PickScratch&, SessionKvState)` (plus convenience overload using baked `split_rules` and empty cuts).
- `enum class NoPlanReason { none, no_table, wrong_batch_kind, rows_out_of_range, context_out_of_range, launch_too_wide }`.
- `enum class OptimalityStatus { none, certified_minimum, cheapest_priceable }`.
- Compressed pass splitting (`split_passes_compressed_into`) produces identical pass lists to `next_prefill_pass` in `O(cuts)` without expanding every pass.
- Exact lower-bound pruning (`M_out + M_back + sum lower_bounds > best_ms`) prunes provably slower candidates while guaranteeing zero optimality loss. Any feasible unpriceable candidate downgrades optimality to `cheapest_priceable` rather than silently omitting it.
- Out-of-domain or batch-kind-mismatched keys return `{nullptr, reason}` with zero clamping and zero fallback.
- Strictly zero heap allocation in steady state after `init_scratch(scratch)`, within the 1% lookup-overhead target (warm and newly published).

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
- `prices_built`: reason, kind, domain, candidate counts (raw & merged), interned program count, compiled profile summaries (affine piece counts, residue prefix counts, direct schedule flags, tail coverage segments), baked state, seam names, `series`, `value_bases`, `memory_bytes`, `build_ms`.
- `prices_telemetry`: lookup latency (`p50_ns`, `p99_ns`, `worst_ns`), `op_count`, `pruned_count`, `join_stats`.
- `lookup`: kind, input, `work_key` (`rows`, `context_length`, and `requests` for `fused_decode`), `plan`, `optimality`, `price_parts`, `price`, `noise_ms`, `candidates` (including exact `missing` scope for unpriced candidates), `candidates_evaluated`, `candidates_priced` (`ok == true` only), per-cold-path priced/unpriced counts, `op_count`, `pruned_count`, `exposed_transfers`, `hidden_transfers`, `lookup_us`.
- `optimal_picked` / `optimal_from_executable` (in `lookup` and `unit`): the Optimal solve found a winner, and whether that winner is an Executable layout the Optimal generator did not produce (appended to the Optimal set so Optimal is never above Executable; the layout entry carries `from_executable: true`). `true` means the generator offered nothing at or below that price: a gap in it that `Optimal <= Executable` would otherwise hide.
- `generated_layouts[]` (in `lookup` and `unit`): per generated layout its widths, `compute_ms`/`transfer_ms`, `move_out_ms`/`pass_ms`/`move_back_ms`, and `move_out_parts`/`move_back_parts`: the priced lines each move total is the sum of (report only: they come from the same move lists and `TimeSource` the prices were read with, are built once per prices build while tracing, and never feed pricing; an unpriced layout lists none). One line per `(kind, action, series, has_host_copy)`:
  - `kind` is `row_buffer_alloc`/`row_buffer_free` (the workspace; `series` is `serving_row_buffer_alloc`/`_free` over opened weights, `preopen_row_buffer_alloc`/`_free` when the layout moves weights, i.e. `ideal_pcie`), `dense_layer`, `head`, `embed`, `experts`, or `graph_capture`; `action` is `alloc`, `free`, `drop`, `bring_in` or `capture`.
  - `series` for items: `pcie_d2h|pcie_h2d/pinned|pageable`, the batched `residency_shrink`/`residency_grow` (non-ideal expert moves are one lookup per direction), `graph_capture_fixed_cost`, or `none (host copy)` for a drop whose host copy exists (`ms` is exactly `0.0`, `sample` is `host_copy_free`).
  - `count` items (`experts` experts moved, for `experts`), `bytes`, `ms`, `gb_per_s` (`bytes / (ms * 1e6)`, `0` when `ms == 0`; `has_host_copy` on drops).
  - `sample`: the exact sample behind `ms`: `exact point bytes=B max_ms=X (min_ms, max_ms, n)`, `rule(b) over [bytes=lo (ms), bytes=hi (ms)] ray from lo = X ms ...`, or `rule(a) over [...] cap from hi = X ms ...`, with `[rule(b) dropped]` where the bracketing interval lost its rule (b) ray (for example across the serving → pre-open seam of the workspace series). A line that groups several items lists each distinct sample with its count, or, past three, counts per kind and the bytes/ms range.
- `unit` / `decode_width_reuse`: per-unit chosen plan, distinct-passes `runner_up` (cheapest priceable candidate whose actual executed passes differ from the winner's; equal totals labeled `"tie decided by canonical order"`), and per-generation decode-width reuse counts.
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
4. `PlanPrices` direct pricing (interned programs, certified affine pieces + residue prefix sums, hot decode scalars, exact lower-bound pruning, `SplitInput`) + tableless zero-alloc fused pricing + `pick_offload_plan` (`PickedPlan`, `NoPlanReason`, `OptimalityStatus`, `PickScratch`); delete `PlanTable` machinery.
5. `CandidateSource` (`MemoryTable`) + `plan_shadow` wiring.
6. Docs sync (`docs/design/offload-plan.md`, `docs/design/2d-offload.md`).

## 11b. Startup measurement contract

These rules keep every measured speed-table entry honest:
1. **One measured time goes into one series**: a stage in `layer_work` corresponds to a backend event boundary (fused launches are declared as one stage). Block embed or other blocks' work never leaks into a stage's time. Check: stage times of one block run add up to the block's own event time within measured event overhead, else startup refuses.
2. **Device events for GPU, host clock for CPU**: event overhead is measured on an empty stream; CPU stages use the host clock around the real call.
3. **Real kernels only**: every stage runs its real serving kernel, dtype, dims, and thread count (including the real `ColdPool` / `cold_dot` path for CPU experts).
4. **At least two real points per segment (strict non-extrapolation)**: the two-rule bound only interpolates between measured points and strictly refuses `< first_healthy` and `> last_healthy`. Each segment between two branch points counts as its own series and needs its own two real points: startup measurement places both ends of every queryable segment from the branch points reported by the model and backend (including crossover boundaries `8/9`, `16/17`, `31/32`, `gdn_round_max_rows`, `FLYX_MAX_ROWS`, `moe_prefill_min_rows`, and `qsa_token_budget`), plus ladder points inside each segment, probing one representative block per execution-signature class and equal-workload crossover pairs on both sides where legal. PCIe is measured per direction (`H2D`, `D2H`) and host memory class (`pinned`, `pageable`) across at least 3 sizes (tiny activation message, interior linearity-check size, and large page batch); concurrent host RAM contention (`CPU-only`, `DMA-only`, `CPU+DMA`, and `H2D+D2H`) is measured at matched bytes, thread count, and host class (`ConcurrentRamProfile`); residency change is measured at two real expert deltas per direction recording bytes, pages, host mirror presence, remap/publication overhead, and graph invalidations; graph capture is a full-model capture on a fresh plan each time.
5. **One axis varies at a time**: attention points along context keep KV placement fixed (all on device for the device-KV series); crossing a KV boundary is refused.
6. **Kernel switches are separate scopes**: where the backend switches kernel by rows or context, each side is its own scope measured on its own side.
7. **Warm-up before timing**: one discarded run per kernel and shape before timed samples, recording `min_ms` and `max_ms` (`spread_ms = max_ms - min_ms`).
8. **Noise and cache-level branches**: a rule pair inside the points' recorded min-max spread is noise, not a violation. A real branch (kernel switch, QSA `token_budget`, GPU L2 or CPU L3 working-set boundary) is an edge that the two rules never reach across. A true rule violation outside the spread with no branch between points is recorded as a kernel defect and applies per-rule invalidation (keeping an upper bound of measured data, never falling back).
9. **Startup time**: large residency deltas take 2 samples (the minimum required per point); warm boots reuse persisted series keyed by GPU, driver, backend build, and model.
10. **Measured row counts match backend kernel and graph sizes**: the backend reports, per stage, every row size at which it has a dedicated kernel or captured round graph and both ends of every row range each kernel serves (`startup_query_switches`). Startup measurement builds its row list directly from that report (plus power-of-two interior checks of Rule 8) rather than a separate hand-written ladder. Every measured stage sample records the kernel or graph that actually ran (`executed_kernel`), and startup measurement refuses with the scope named if the executed kernel does not match what `layer_work` declared for that row count.

## 12. Acceptance

- Unit tests cover: all five executor-model fixes (`a-e`: finite `LayerRing` slots across resident nodes, `forward_layer_major` group pricing vs pass-major, `gpu_and_cpu` pair conservation & merge, held `StagingRing<3>` projection vs route gather/direct mapped/predicted prefetch, concurrent CPU+DMA host RAM contention); exhaustive Section 12 comparator suite (finite-slot vertical, 31-row tail, KV context-boundary crossing, charged return move + graph capture drop, fixed path with nonlinear leaf falling back to `residue_prefix`, interior third critical path `2-p`/`1.4`/`p`, missing non-anchor tail downgrading to `cheapest_priceable`, tied witnesses collapsing to one affine piece, cross-group cut release, `2*ceil(r/2)` vs `3*ceil(r/3)` parity at every `r`); `fused_decode` isolation and real per-request geometry (`1+3` vs `2+2`, `[0, 4]` vs `[2, 2]` with host KV starting at position `2`, per-session KV split, sliding window, narrower plan refusal, physical move bound check); compressed `split_passes` parity with `Generation::prefill` (and zero default-off regression); two-rule non-extrapolation (`< first_healthy` and `> last_healthy` refuse); 3-size copy linearity checks and `ConcurrentRamProfile` cache persistence; single `graph_capture_ms` payment & exact destination graph shape matching; single-sample provenance refusal; missing-scope refusal; strictly zero-alloc lookup on hot decode, multi-pass prefill, and fused paths; every `NoPlanReason` refusal without clamping/fallback; Section 6 `>= 2`-unit exact-width router mean rule + hot/cold resident GEMMs + `physical_bound` isolation; single L2-issued `QuotedCandidate` handoff + loaded-stay incremental admission; plan trace JSON completeness; real-model CPU lookup benchmark (warm and newly-published `p50`/`p99`/`worst`, `op_count`, unit-price ratio, build time, and memory footprint).

## 12b. Optimality verification

Two comparisons for every dry-run unit (across target models and decode/prefill/fused workloads):
1. **Plan optimality**: compare `pick_offload_plan`'s choice against both a hand-computed physics optimum (from per-layer bytes/FLOPs, router hit rates, and hardware peaks assuming perfect overlap) and an offline brute-force search optimum over the same measured speed table across a finer uniform grid plus per-layer refinement.
   - If offline search matches our pick while differing from physics, a measured kernel sits below its physical limit (performance-phase kernel work).
   - If offline search beats our pick beyond measurement noise, the planner lost (candidate grid, uniform experts per layer, or survivor pruning defect).
2. **Execution speed**: after runtime execution lands, compare measured stage times from `--plan-trace` against physical limits (`bytes / peak_bw` or `flops / peak_math`) to rank kernel work, and compare predicted prices against measured times to catch speed-table or formula defects beyond recorded spread.

## 13. Replaceable seams

Every replaceable assumption sits behind one seam recording its `implementation_name()` in `PlanSeamNames`:
- `WorkKey` (`BatchKind`, `rows`, `session`, `std::span<const RequestShape> requests`) / `make_work_key`. `PlanState` supplies the filled KV length for each session.
- `CandidateSource::enumerate`
- `layer_inputs_for`
- `split_passes` / `next_prefill_pass` / `split_passes_branch_points`
- `PassPricer`
- `TimeSource`
- `ExpertTouchSource`
- `MoveCost`
- `choose`
- `PlanPrices` / `pick_offload_plan`
- `PlanExecutor` (`core/exec`)
- `MeasurementSink` (`core/exec`)
- `choose_residency` / `resplit`

Lookup reads the built `PlanPrices` and invokes compiled full-width profiles, hot decode scalars, or the bound `PassPricer`, `MoveCost`, and `chooser` into caller-owned `PickScratch` with zero heap allocation within the 1% lookup budget.

## 14. Names (decided)

`OffloadPlan`, `pick_offload_plan`, `PickedPlan`, `NoPlanReason`, `OptimalityStatus`, `PickScratch`, `SplitInput`, `RequestShape`, `pass_time`, `residency_change_ms`, `pcie_transfer_ms`, `own_row_buffers`, `experts_per_layer`, `split_passes`, `next_prefill_pass`, `BatchKind` (`single`, `fused_decode`), `LoadLayout`, `WorkKey`, `make_work_key`, `CandidateSource`, `QuotedCandidate`, `layer_inputs_for`, `PassRules`, `PassList`, `PassShape`, `PassPricer`, `PricedTime`, `stage_ms`, `expert_touch`, `physical_bound`, `MoveCost`, `choose`, `PricedCandidate`, `PlanPrices`, `LayerResidency`, `dense_on_device`, `resident_experts`, `kv_device_positions`, `BakedState`, `ConcurrentRamProfile`.

Removed: `PlanTable`, `survivors`, `K`, `cell`, `Placement`, `pick_candidate`, `PlacementChangeQuote`, `RequestWork` request fields, `uniform_estimate`, `WorkPhase` as a key, `attention_work` as a key.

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
5. **Scope**: the initial refactor only keeps `start_residency` and `end_residency` as `PlanPrices::build` inputs; background moving and async primitives belong to the performance phase and must be benchmarked end-to-end on target hardware.
