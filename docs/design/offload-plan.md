# OffloadPlan design: one rule from rows to plan to execution

Owner-directed design (2026-12-05; revised 2026-12-06 after group review: lookup key, pass splitting, graph capture, KV, R0 per committed token, expert counts, name clash). Section 15 of docs/design/2d-offload.md (the interface contract) stays the outer contract; this document fills in the types, functions and algorithms.

## 0. Owner rules this design follows

- Input is the current state plus the length of the next work; the table lookup returns the best plan; the executor runs it. L3 does not distinguish prefill from decode.
- Whether to move weights depends only on rows. Few rows (short prefill, decode): mostly MoE offload. One row: all-MoE offload or none. Tens of thousands of rows: all experts active, transfer covered by compute, vertical offload.
- Moving weights is part of the current state; the time to move them comes from measurement and is part of the plan's price.
- Time comes only from measurement (two-rule bounds between measured points). Nothing guessed; unmeasured refuses. No fallback logic. Every rule derives from physics or a resource limit.
- Layers: models give formulas; the backend answers how much and executes; core/plan is pure; core/exec is the only caller of the backend.

## 1. One pricing rule for every unit of work

A unit of work is what runs next without interruption:
- a prompt (or the rest of one): rows = tokens left to prefill, context_length = KV already present;
- one decode round: rows = 1 + drafts, known when the round is formed;
- one fused decode launch (launch_batch): several requests in one launch.

Lookup key (revised after group review, 2026-12-06): batch kind + total rows R + attention work A.
- A = sum over requests of (r_i x c_i + r_i(r_i+1)/2): attention over the KV already present plus the causal pairs among the new rows. A rows-weighted mean context drops the r_i^2 term, so 1+3 rows and 2+2 rows at the same context would collide (7 vs 6 new causal pairs at c = 0).
- Batch kind is discrete: `single` (one request: a prompt or one decode round) or `fused_decode` (launch_batch, at most FLYX_MAX_ROWS rows). Each kind is priced only from measurements of that kind; single-request timings are never applied to fused batches.
- For `single`, A is a function of (c, r), so callers still look up with (c, r).
- KV layout is session state, identical for every candidate of a unit, so attention time does not change which candidate wins; it changes only the absolute price. The choice between candidates is driven by expert and weight work and by moves.

Prefill passes are strictly single-request today (core/exec/generation.cpp:447, :508), so only decode launches fuse.

For a unit (context_length c, rows r) and a candidate plan P, under the current residency R0:

    price(P, c, r) = move(R0 -> P.residency)
                   + sum over passes i of pass_time(P, c + i*w, rows_i)
                   + move(P.residency -> R0)

with w = P.rows_per_pass. The passes come from one function, split_passes(c, r, w), used by both the price and the executor, so what is priced is what runs. It applies every hard rule that exists today: prefill_align, the session's seq_limits max_rows and max_snap_lag, FLYX_MAX_ROWS, and the long-pass rules in fresh_passes / first_long_pass. The tail pass and the return that must finish before the first token are both in the price. The one thing the key cannot know is a request's message-boundary cuts (cuts_). They add passes equally to every candidate, so they rarely change the winner; the executor still honours them, and fill-as-run records the real passes.

The best plan for (c, r) is the candidate with the lowest price. There is no special case for decode. A decode round saves milliseconds, while a residency round trip costs hundreds of milliseconds, so R0 wins on its own. A long prompt picks a different residency only when the saving over its known passes beats the round trip. Nothing about future work is guessed, and the state always returns to R0 after a unit.

## 2. OffloadPlan

One type in core/plan (rename of Placement; one type, no copy):

    struct OffloadPlan {
      // Residency for this unit (persistent part; a move when it differs from R0).
      int experts_per_layer;        // resident routed experts per MoE layer (set_expert_residency)
      // Per-pass execution (no move).
      int rows_per_pass;            // pass width w
      interfaces::ColdExpertPath cold_path;  // non-resident experts: gpu_reads_ram | gpu_and_cpu | cpu
      interfaces::PrefillOrder order;        // pass_by_pass | layer_by_layer
      bool own_row_buffers;         // w exceeds the load's shared buffers (ABI flyx_program::temporary)
      bool operator==(const OffloadPlan&) const = default;
    };

What is NOT in it, and why:
- Whole-layer residency (gpu_layers) is fixed at load; the backend has no runtime hook to change it. It lives in the baked state. Non-resident layers are streamed per pass, priced by their stages. For MoE models the owner's "vertical offload for tens of thousands of rows" is reached by evicting experts (most of the weight bytes) plus layer_by_layer order. Changing whole-layer residency at runtime (needed for the same effect on dense models) needs a new backend primitive: VMM remap of layer weights, LayerRing attach, graph rebuild. It is out of this design and goes to the performance phase if measurements show dense models need it.
- KV placement. KV is part of its layer (section 7): each layer's KV boundary sits in that layer's residency record next to its weights, set at load and admission, so it is state. A prefill's round trip moves experts only, so no plan field changes KV.
- CPU attention. When that step lands, OffloadPlan gains a per-pass field saying which layers' attention (or which KV ranges of a layer) the CPU computes, with an ABI bump. A layer whose KV is all in host memory is the natural first case: the CPU reads it where it is. Its price then needs slots for the query transfer, the result return, the CPU/GPU softmax merge and the new-KV write-back. No placeholder field now: a field nobody may set is dead interface.
- The per-layer CPU share inside gpu_and_cpu. The backend balances it live so that the GPU and CPU parts finish together (HybridPool, cpu_share_of_255). That is executing a physical balance rule, not choosing a path; the path itself comes from the plan.
- Name clash: the CUDA backend's internal load-time struct flyx::cuda::OffloadPlan (backends/cuda/runtime/offload/offload_plan.h) is renamed to LoadLayout, so OffloadPlan means one thing.
- Which experts are resident is not here. The backend keeps the hottest by its routing profile (set_expert_residency's contract). The plan carries only the count.

The table also stores each entry's price and its parts (moves, passes) next to the plan, for logs and the shadow comparison. They are not part of OffloadPlan.

## 3. Candidates (L2, MemoryTable)

L2 enumerates a small, finite set from memory facts only:
- Width grid W = {1, 2, 4, ..., w_max}. w_max is the largest width whose row buffers fit when every routed expert is evicted. It derives from workspace bytes vs free VRAM, not from a constant.
- For each w in W, R(w).experts_per_layer = the largest count such that resident weights + workspace(w) + reserved KV fit in the VRAM budget. With a fixed shared buffer this is R0.experts_per_layer; larger w evicts experts. When even zero resident experts do not fit, w is dropped.
- cold_path in the paths the backend reports it can run (plan_facts); order in {pass_by_pass, layer_by_layer}; own_row_buffers = (w > shared buffer width).

That is about 10 x 3 x 2 = 60 candidates. For each candidate, L2 quotes:
- fits (yes/no; unknown refuses);
- workspace_bytes(w);
- residency move bytes in each direction: evict (device to host; 0 bytes when the host copy exists, which is the backend's answer, never assumed) and reload (host to device);
- whether the move invalidates captured graphs.

## 4. Pricing a candidate (L3, pure)

pass_time(P, c, r):
1. For each layer, build LayerWorkInput:
   - placement from the baked state (gpu_layers, KV layout) plus P (experts_per_layer, cold_path, and streaming flags for non-resident layers);
   - shape ExecutionShape{rows=r, context_pos=c, rows_per_pass=w, cpu_threads, dtypes};
   - expert_rows from section 6.
   Call the model's build_layer_work.
2. Schedule all stages by their dependencies (stage_schedule). The pass time is the finish of the last stage.
   - Each stage's time is the two-rule bound from its KernelScope series (compute) or TransferScope series (pcie_h2d, pcie_d2h, disk, host_ram_stage).
   - Shared RAM bandwidth applies where CPU expert work and DMA overlap.
3. layer_by_layer order streams each non-resident layer once across all passes. The schedule handles it from the stage flags (is_weight_upload_group, reads_prior_pass_kv); no special case in L3.

move(A -> B): residency_change_ms(shrink, evict_bytes) + residency_change_ms(grow, reload_bytes), plus graph_capture_ms when L2 says the move invalidates graphs. move(A -> A) = 0.

Graph capture also applies without a move: a plan whose cold_path, order or width needs a CUDA graph that is not captured yet pays graph_capture_ms once. The set of plans with a cached graph is baked state; after a capture the table rebuilds without that term. This keeps the table from flapping between plans whose graphs are not cached.

Measured functions in L1, each a thin lookup over the one canonical series store:
- pcie_transfer_ms(direction, host_memory_class, bytes): raw copies inside a pass.
- residency_change_ms(direction, bytes): the backend's set_expert_residency, measured from flyx_residency_cost (bytes and ms per call). This is what actually executes: remaps and publication included, not raw PCIe. Today it measures 1.3-1.8 GB/s against more than 20 GB/s for PCIe; that is a defect for the performance phase, but the price uses what really happens.
- Kernel series via KernelScope (kernel + LayerDims + device + dtype; cpu_threads only for CPU stages). Axis: rows, or context_length for stages whose layer_work says depends_on_context.

Any stage or move without a measured series makes that candidate unpriceable for that cell. If a cell has no priceable candidate, the build reports exactly which scopes are missing. With the new planner on, the engine then refuses to start serving rather than guessing; startup measurement (section 7) exists to make this never happen.

## 5. The table (L3 build, core/exec trigger)

Key: batch kind, then (rows R, attention work A) as defined in section 1. For `single`, callers pass (c, r) with c in [0, context_limit] and r in [1, r_max] (r_max = the largest unit the engine accepts); `fused_decode` has its own small table over R <= FLYX_MAX_ROWS.

Monotonicity: for every candidate, price only rises with r (more passes and more work) and with c (attention work). So the price at a cell's upper corner (c_hi, r_hi) bounds every unit in the cell.

Build:
1. Start from cells whose edges are all measured breakpoints, on rows and on context.
2. In each cell, price every candidate at the upper corner and at the lower corner.
3. If the same candidate is cheapest at both corners, the cell is final. Its plan is that candidate, and its price is the upper-corner price.
4. Otherwise bisect the cell on the axis where the winners differ, and repeat, down to one row and one context position.

Lookup:
- pick_offload_plan(table, c, r) -> const OffloadPlan&: binary search on the row edges, then on the context edges within that row band.
- Zero allocation, a bounded number of steps.
- Every (c, r) in the domain hits a cell, so there is never a rank-on-miss.

Baked state (a change means rebuild): R0 (one LayerResidency per layer: whole layer, experts, KV device part), the open sessions' per-layer KV layouts, MemoryTable version, SpeedTable version, cpu_threads, drafter configuration.
- core/exec rebuilds in the background, debounced, and swaps atomically.
- Lookups keep using the current table until the new one is in place.

Build cost and lookup cost are measured and reported on a real model, not only on toy inputs.

## 6. Expert counts (how many experts r rows touch)

- Physical upper bound, always valid: distinct non-resident experts touched in one MoE layer by r rows <= min(n_non_resident, r x top_k), and non-resident routed rows <= r x top_k. This bound prices and authorizes like any other upper bound. There is no uniform-router estimate; delete uniform_estimate.
- Both numbers matter and both are recorded per layer: distinct experts touched D decides the weight reads, non-resident rows T decides the compute. With expert kernels whose time is a fixed weight-read cost plus a per-row cost, D and T fix the expert stage's time whether the hot rows are concentrated or spread; the two-rule bound on the per-expert series covers the rest.
- Measured: the backend counts router hits. core/exec records, per MoE layer and resident count, points (r, distinct non-resident experts touched, non-resident rows). They form a series with the same two rules: touched experts never fall as rows grow, and touched experts per row never rise. Between points, the same two-rule bound applies. Measured points tighten the physical bound; they never loosen it.

## 7. State that must not churn

- KV (revised 2026-12-06 after the owner pointed out that the current design already moves KV between VRAM and RAM; only the total is fixed. Revised again the same day, owner: handle KV together with its layer, because KV is part of the layer):
  - KV belongs to its layer. A layer's residency is one record: its dense weights, its routed experts, and its sequence state (K/V caches, and for other layer kinds their own state: window caches, GDN recurrent and conv state, indexer caches).
  
        struct LayerResidency {
          bool dense_on_device;      // whole-layer weights (gpu_layers), fixed at load
          int resident_experts;      // routed experts on the device (MoE layers)
          int kv_device_positions;   // this layer's K/V positions [0, n) on the device, for each session admitted at this residency
        };

    The baked state's residency is one LayerResidency per layer. A session keeps the per-layer boundaries it was admitted with (its flyx_seq_layout) until it is re-split.
  - Why one boundary per layer and not one for all layers: when every layer reads every position each round, the bus bytes per round are the total KV minus what is on the device, however the device part is shared among layers, so nothing is lost. But layers differ. A sliding-window layer reads only its window. QSA and strata layers read sparsely. A layer without KV (GDN) has fixed-size state. A layer whose KV is all in host memory can later have its attention computed by the CPU with no bus traffic. The section 9 ratio, computed per layer from that layer's own reads, ranks these correctly; one shared boundary cannot.
  - ABI (PR 4's bump): flyx_seq_layout carries device_positions and copy_host per KV cache instead of one value for all. The CUDA backend already keeps device_positions per cache internally (kv[idx].device_positions, used for pageable layers). The old planner fills every entry with its one boundary; the struct has one meaning.
  - Total: the bytes for a session's committed context (every layer's state) are reserved at admission. Per-token growth then never changes the MemoryTable version; only session open and close do. If the committed context cannot be reserved, admission lowers it or refuses.
  - KV that moves every pass stays as it is and is priced as pass work, not as a residency move:
    - the QSA device slot cache pulling selected groups from host memory (QsaCache, spill cells);
    - positions past a layer's kv_device_positions read over the bus;
    - FLYX_KV_STRATA / FLYX_KV_AUTO low-bit copies refined from the full cache, including copy_host staging;
    - the pageable_kv slot ring.

    These are stages in layer_work, priced per layer by bytes over the measured PCIe series; LayerPlacementInput is already per layer (gpu_kv_positions, cpu_kv_begin/end, write_kv_to_host, kv_bytes_per_pos), and layer_inputs_for fills them from that layer's residency. QSA misses get the same treatment as expert touches: a physical upper bound (misses <= selected groups) tightened by measured counters.
  - Each layer's boundary is chosen with that layer's weights in one greedy fill (section 9), by time saved per byte per committed token. KV is read every round, while a cold expert is read only when routed, so KV positions usually win VRAM over cold experts; the ratio decides, not a rule. Making room for a new session's KV by evicting experts or trimming speed copies is a priced residency move.
  - KV is not part of a prefill's residency round trip: the owner's rule is that KV does not follow weights out during prefill. A wide prefill's workspace comes from experts only. Handling KV with its layer is about one record and one ledger, not about moving KV whenever the layer's weights move.
  - Moving a boundary mid-session sits behind the residency seam's re-split (section 13). Examples are giving a session more VRAM when another closes, or shrinking sessions to admit a new one instead of refusing it.
    - The ABI has no in-place remap: flyx_seq_layout is fixed at seq_create.
    - Core can already move a live session to another layout: Session::relayout (core/session/session.h). detach saves the state's snapshot to host memory and frees the sequence; attach creates a sequence of the new layout and loads the snapshot. It runs only between rounds with nothing in flight. The old planner's request plans use it and measure it: state_bytes_per_ms for the snapshot legs, relayout_ms for the sequence remade and graphs captured.
    - Its price is the whole filled state down and back up plus that fixed part, not only the positions that cross the boundary. It also needs host room for the snapshot while it is parked. A re-split whose snapshot room is not free is not a candidate.
    - First implementation: the boundary is set at admission only.
    - Second implementation, no backend change: re-split through Session::relayout when VRAM frees or tightens, if the move is paid back within the session's committed tokens (section 9 ratio). Its measurements move into L1 as series.
    - A backend in-place remap would make a third, cheaper implementation: only the crossing positions move.
    - No implementation re-splits because of a prefill's width (line above).
- The lowered backend plan (flyx_plan) is cached in core/exec per distinct OffloadPlan. A table has few distinct plans, so per-round lookups never lower a new plan in steady decode.

## 8. Executor (core/exec) and backend contract

For each unit:

    plan = pick_offload_plan(table, c, r)
    if plan.experts_per_layer != R0: L4 apply (shrink via set_expert_residency, under the request_boundary quiescence rule)
    run the passes with the cached flyx_plan for this plan (prefill / prefill_ex / launch / launch_batch)
    if moved: L4 return (grow back), with Track D's four outcomes

- The executor never chooses anything.
- A refusal from L4 or the backend is reported and triggers a rebuild. It never makes the executor try something else.
- Timing of every pass (CUDA events) and router hits feed L1 (fill-as-run).

Plan trace (owner, 2026-12-06: after PR 4, run it once, then explain the execution logic, which tables were looked up and what came out, to check it is the design he means). Off by default; one option (`--plan-trace <file>`, JSON lines) turns it on. The lookup path does not change: the executor writes the record after the lookup, and with the option off nothing is built. Records:
- Table built: why it was (re)built, the baked state (one LayerResidency per layer, the open sessions' per-layer KV layouts, MemoryTable and SpeedTable versions), each seam's implementation name, the breakpoints on each axis, and per cell: bounds, the winning plan, its price parts, and the runner-up's price at both corners (why it lost). Build time.
- Speed table used: for every series a priced stage read, its scope, its measured points (work size, min_ms, max_ms, samples), and for each value priced whether it was a measured point or a two-rule bound between which two points.
- Each unit: the input (batch kind, each request's context length and rows, drafts), the WorkKey (R, A), the cell it hit, the plan picked, its price parts (move out, each pass, move back), what the executor did (set_expert_residency calls with their flyx_residency_cost, each pass's width, cold path and order, the backend call), measured times next to priced ones (each pass, each move), and router counts next to the physical bound (section 6). Lookup time.
- A refusal or rebuild: what refused, and which records it invalidated.

Backend contract changes (PR 4 owns the ABI bump):
- flyx_program gains cold_path (and order where the backend lowers layer_by_layer). The backend runs the path it is given. Under the new planner, expert_path=auto makes no choice: the choosing moves to core/plan, because the backend must not decide.
- The backend reports, per routed expert, whether a host copy exists (for evict bytes), and the router hit counters (section 6).
- flyx_residency_cost already returns bytes and ms per residency change. core/exec feeds it to residency_change_ms.

## 9. Load-time residency R0 (PR 4)

R0 = one LayerResidency per layer (section 7), chosen once at load by choose_residency; admission uses the same function for a new session's KV part:
1. Reserve the decode workspace and the total state for the context limit (every layer's KV, window caches, recurrent state). Where each layer's KV sits is not fixed first: a layer's KV position chunks are blocks in the same greedy fill as its weights, each timed from that layer's own reads (full, window, sparse).
2. Fill the remaining VRAM with weight blocks in order of measured time saved per resident byte per committed token. Time saved per block = what that block costs when non-resident (its stream or CPU stage time from L1, times its measured hit rate), summed over the measured round-width distribution, divided by the tokens those rounds committed, then divided by its bytes. With a drafter, rounds of 1 + d rows commit a measured number of accepted tokens, so time per round alone would mislead.
   - The distribution (round width, accepted tokens) is recorded by fill-as-run and persisted with the startup measurements (GPU + driver + build, plus model and drafter).
   - On the first load there is no distribution. R0 then uses the declared scenario "plain decode: 1 row, 1 token per round" and says so in the load log. The draft-length cap only checks that the workspace fits; it is never used as an average width.
3. Stop when the next block does not fit.

This is a greedy fill by a physical ratio. There is no tuned constant.

## 10. What gets deleted

- Request-level pricing: RequestWork's prompt_rows / reused_prefix / remaining_decode_tokens / decode_rows / tokens_per_round, DecodeIntervalQuote, price_decode_span, prefill_to_decode edges, quote_decode_again_after_prefill and its replacement-quote plumbing, evaluate_switch / SwitchSaving / regret horizons, OffloadCandidate whole-request totals.
- PlacementChangeQuote, replaced by L2's per-candidate move bytes plus residency_change_ms.
- PickQuery / PickResult / picked_candidate / CandidateCostPiece / RankedRun / the three build_best_candidate_table variants / kPickMaxSteps, replaced by section 5.
- KernelScope::phase; WorkPhase as a key.
- ExpertRowCounts::uniform_estimate.
- SpeedLimits gates, unless a gate states a physical, resource or user-contract basis. Choosing the cheapest plan already covers "too slow".
- BatchCostModel::batch_ms (core/speculation), replaced by the same lookup (section 1). One pricing model.

## 11. Work split

pmzzs/2d-offload-pr3-measure (after step 0 rebase and step 1 drop-phase):
1. Section 6 physical bound and delete uniform_estimate.
2. OffloadPlan (rename Placement) with the section 2 fields; delete the request-level pricing and PlacementChangeQuote (section 10).
3. pass_time and price (section 4) on the existing stage_schedule; add residency_change_ms to L1.
4. Table build and lookup (section 5) and pick_offload_plan; delete the old table machinery.
5. L2 candidate enumeration (section 3) on MemoryTable; adapt the plan_shadow call sites to log the picked plan and its price parts.
6. Docs: update docs/design/2d-offload.md to these types and names.

Step 4 (startup measurement and fill-as-run):
- measure every KernelScope that any candidate's LayerWork uses, at rows {1, 2, 4, ..., w_max} and the context points;
- the PCIe series;
- residency_change_ms at two sizes (a small and a large shrink and grow);
- persist all of it keyed by GPU + driver + build;
- fill-as-run timing and router counts;
- the core/exec rebuild trigger;
- lowered-plan cache;
- KV reservation at admission: the total, and the new session's per-layer boundaries from choose_residency;
- BatchCostModel replaced by the lookup.

PR 4: load-time R0 as per-layer residency (sections 7 and 9), the ABI changes (section 8, plus per-cache device_positions and copy_host in flyx_seq_layout, in the same bump), the straight-line load behind the flag, then deletion of the old loop.

Track D: L4 apply/return for the residency round trip with the four outcomes. The seal machinery is deleted once apply_plan re-validates at move time.

## 12. Acceptance

- Unit tests:
  - a decode round never picks a residency change when the measured round trip exceeds the measured saving;
  - a long prompt picks one exactly when the saving over its known passes beats the round trip;
  - fused batches are priced only from fused_decode measurements, and 1+3 vs 2+2 rows at the same context price differently (attention work A);
  - split_passes is the same function in the price and in the executor, and the priced pass list equals the executed one for prompts without message cuts;
  - a plan without a cached graph pays graph_capture_ms once, then the rebuilt table drops it;
  - unmeasured scope refuses with the scope named;
  - lookup is zero-alloc with bounded steps.
- Plan trace (section 8): each PR writes the records for the parts it builds (table and lookup records in pr3-measure steps 4-5, speed-table and unit timing records in step 4, residency and load records in PR 4). A unit test reads a trace from a fake-data run and checks every field is filled.
- On the RTX 5070 Ti, new planner on vs off, Qwen4-35B 16 GB split and Inkling-2-Mini NVFP4 RAM offload:
  - KL vs baseline;
  - 32K TTFT and decode tok/s (median of 3, same seed);
  - table build time and lookup time.

## 13. Replaceable parts (owner, 2026-12-06: design for modularity, because assumptions made now may not hold later; keep interfaces replaceable).

Every assumption in this design that may stop holding sits behind one seam. A seam is one small interface plus exactly one implementation today, and its own unit tests. Replacing an assumption means writing a second implementation of one seam. Callers, other seams and the lookup path do not change.

| Seam | Interface (core/plan unless noted) | Today's implementation | Assumption it isolates, and what might replace it |
|---|---|---|---|
| Work key | `WorkKey {BatchKind kind; int rows; double attention_work;}` and `make_work_key(...)` | sections 1 and 5 | What decides the plan. A new axis (e.g. CPU attention ranges, multi-GPU) adds a field here; the table and the callers keep their shape. |
| Candidate source | `CandidateSource::enumerate(const BakedState&, const MemoryTable&) -> std::vector<QuotedCandidate>` | width grid x expert eviction x cold path x order (section 3) | Which plans exist. Whole-layer runtime residency for dense models, CPU attention or a new backend primitive would add candidates here only. |
| Plan to layer inputs | `layer_inputs_for(const OffloadPlan&, const BakedState&, int layer) -> interfaces::LayerPlacementInput` | section 4 step 1 | The one place a plan field becomes model input. A new OffloadPlan field touches this function, the candidate source and the executor mapping, nothing else. |
| Pass splitting | `split_passes(const WorkKey&, const OffloadPlan&, const PassRules&) -> PassList` | today's hard rules (section 1) | How a unit becomes passes. The price and the executor share it. |
| Pass pricer | `PassPricer::pass_time(const OffloadPlan&, const PassShape&) -> PricedTime` (ms or the missing scopes) | layer_work + stage_schedule + L1 bounds (section 4) | How a pass is priced. Could become direct whole-pass measurements or another model; the table builder does not care. |
| Time source (L1) | `stage_ms(const KernelScope&, double axis)`, `pcie_transfer_ms(...)`, `residency_change_ms(...)` -> bound or missing | two-rule bound over measured series | How measurements turn into a time. Another bound or a denser measurement grid replaces it here. |
| Expert touch source (L1) | `expert_touch(int layer, int resident, int rows) -> {distinct, rows}` bound | physical bound tightened by measured series (section 6) | Router behaviour. A different router model or per-domain stats would replace it here. |
| Move cost | `MoveCost::ms(const BakedState& from, const OffloadPlan& to) -> PricedTime` | residency_change_ms + graph capture (section 4) | What changing residency costs. VMM remap, layer rings or a faster move path would replace it here. |
| Chooser | `choose(std::span<const PricedCandidate>) -> int` | lowest total price | The objective. A latency limit, energy or a TTFT contract would replace it here, if the owner ever asks for one. |
| Table | `PlanTable::build(domain, source, pricer, move_cost, chooser)`, `pick_offload_plan(const PlanTable&, const WorkKey&) -> const OffloadPlan&` | cells + bisection (section 5) | Table layout. A different index (more axes, another refinement rule) replaces it here. The lookup signature stays. |
| Executor mapping (core/exec) | `PlanExecutor::run(const OffloadPlan&, Unit&)` -> backend calls | section 8 | How a plan becomes backend calls. New plan fields and ABI bumps land here. |
| Measurement sinks (core/exec) | `MeasurementSink::record(...)` into L1 | startup probe + fill-as-run | Where numbers come from. New probes plug in here. |
| Residency, per layer (PR 4; admission in step 4) | `choose_residency(const MemoryTable&, const SpeedTable&) -> std::vector<LayerResidency>` at load (R0) and at admission (the new session's KV part); `resplit(...)` when VRAM frees or tightens | greedy over per-layer blocks (experts and KV position chunks) by time saved per byte per committed token (section 9); resplit does nothing | How residency is picked, and whether a live session's KV boundaries move. A second resplit through Session::relayout (whole filled state down and up, sequence remade, graphs captured, all measured) needs no backend change. A backend in-place remap would make a third that moves only the crossing positions. |

Rules for the seams:
- Seams pass only plain data: OffloadPlan, WorkKey, PassShape, PassList, PricedTime, QuotedCandidate, BakedState.
  - No seam reaches into another's internals.
  - No seam calls the backend except the core/exec ones.
- Build-path seams may be virtual or std::function; that is cheap at build time. The lookup path has no seams: it reads the table only.
- Each table records which implementation, by name, built it for every seam, and the logs print it. A second implementation of any seam can run in shadow next to the first, through the existing shadow comparison, before it replaces it.
- No seam without a named assumption. A seam that isolates nothing is extra code, so the list above is the whole list. Adding a seam later is allowed when a new assumption is named.
- Seams are introduced in the same commits that build the parts in section 11, not as a separate abstraction pass.

## 14. Names (decided)

OffloadPlan, pick_offload_plan, pass_time, residency_change_ms, pcie_transfer_ms, own_row_buffers, experts_per_layer, split_passes, attention work (field attention_work), batch kind (enum BatchKind { single, fused_decode }), LoadLayout (the CUDA backend's renamed internal load-time struct). Seam names (section 13): WorkKey, make_work_key, CandidateSource, QuotedCandidate, layer_inputs_for, PassRules, PassList, PassShape, PassPricer, PricedTime, stage_ms, expert_touch, MoveCost, choose, PricedCandidate, PlanTable, PlanExecutor, MeasurementSink, choose_residency, resplit, BakedState. Per-layer residency (section 7): LayerResidency, dense_on_device, resident_experts, kv_device_positions.

Removed: Placement, pick_candidate, PlacementChangeQuote, RequestWork's request fields, uniform_estimate, WorkPhase as a key.
