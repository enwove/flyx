# Weight placement and context capacity

`Engine::load` resolves the files, options and model description and calls `load_unified`.
CUDA requires a `ModelTree`. Missing trees and unsupported placement options fail before any legacy
bind can run. The selected drafters participate in the model's resource budget. The loader cannot
substitute another drafter to make a plan fit. Vision weights default to disk unless the caller
selects another device. See the [load options](../server.md) for the supported choices.

The public backend ABI is version 154. See the [ABI history](architecture.md#backend-abi-history).
The CUDA backend runs exclusively through the unified paged weight and execution runtime
(`PagedRuntime` and `CpuExecution`); the retired legacy binder, `OffloadRuntime`, `LayerRing`,
`MappedExperts`, `WeightPages`, `SplitRound`, and `FLYX_TEST_LEGACY_BIND` test fixtures have been
removed.

## What happens at load

1. Open the backend skeleton and obtain its row limits. Reserve virtual addresses and measure packed
   object sizes (phase 3). This step does not read the weight payload into its final placement.
2. Budget device and host memory for weights, workspace and session state. An explicit `--ctx N`
   must fit. With no length or `--ctx max`, find the largest feasible context for one active session
   (to 1/4096 of its length), bounded by the training length when known and the engine limit of
   16,777,216 tokens. The search (`Engine::settle_context`) uses the session layout and memory budgets
   before the weight sweep, and runs again on the budgets the sweep left where the context no longer fits
   them.
3. Choose the initial weight placement using the decode layout and the available host and device memory.
   The backend can use the file-read interface during the weight sweep (phase 2). The resulting
   layout supplies the starting point for prefill (phase 0) and decode (phase 1).

For phase 2, the engine supplies measured capacities, budgets and the decode layout to
`core/plan/load_placement.cpp`. The planner matches weights across manifests by stable key. It can place whole
expert groups on the device before the first prefill. Where the pinned and RAM budgets hold a pinned host copy
of every weight beside what a prompt pass and the decode layout keep in host memory themselves, the pinned one
with a reserve left for what is pinned before the weights are, and all K/V is on the device, every weight gets
its copy: none is staged, so no staging ring is reserved. Otherwise the copies leave room for that ring, and the
device weights past them have no host copy. Under pinned memory pressure it can move more hot groups to the
device or use pageable memory for streamed weights. Automatic placement checks the resulting memory budgets
before the backend receives the plan. A manual plan keeps its validated placement.

The decode layout solved before packing decides where the weights go. After packing, the load
settles on the memory they left (`Engine::settle_load`). The planner solves the decode layout
again, keeping the experts already packed into the device's pool, and enters it. If scratch
that entry enabled leaves the sessions too little room, this happens once more. The context
and the sessions the load commits to are then checked against what is left. The shared
virtual address range can cover both phases without mapping all of it. A positive
`pinned_host_mb` limits both solves and the weight sweep, even when high-priority decode
weights must move to pageable RAM. Zero selects pageable storage for nonresident weights. Session checkpoints and transfer buffers still require pinned memory.

Without `pinned_host_mb` the pinned budget is what the backend reports it may still pin (`host_pinned`). On Windows
that is WDDM's non-local budget and the commit room. On Linux it is the process's mappings: the paged runtime holds
pinned host memory as one-granule handles (`cuMemCreate`, 2 MiB), and each granule it maps with host access is a
mapping of the process of its own. The kernel refuses mappings past `vm.max_map_count` (65,530 by default), and the
driver then refuses the access as out of memory, however much RAM is free. So CUDA caps the host pools at the granules
the limit leaves once the mappings the process holds at its first query and a reserve for their growth (a sixteenth of
the limit, 4,096 at least: thread stacks, malloc's arenas, `cudaHostAlloc` buffers, sessions opened later) are taken
(`runtime/map_room.h`): about 120 GiB at the default limit, which the weights past it leave for pageable memory. A
machine with a raised `vm.max_map_count` pins more. The host RAM the weights may take, pinned and pageable together,
is the available RAM less what `--ram-reserve` keeps free (automatically `host_keep`: the kernel's watermark band, the
executable's working set and the runtime's growth past its plan), the reserve the host K/V tier and the PLE table
leave too (`compute_prefill_budgets`).

After applying model defaults, loading resolves the KV method, precision, switch and refinement settings
once. The session layout and both planner phases use this configuration. For example, `--kv-method strata:4`
gives the session and planner the same four-bit index. With `auto`, an explicit
`strata_from` sets the switch. Draft trees require exact reads.

On CUDA, sessions have distinct virtual addresses. Physical KV pages come from shared device and host
pools as the prefixes grow. `--sessions` limits the number of resident sessions. It does not multiply
the KV budget by the context length. Admission accounts for the prompt and the requested reply, can
release idle prefixes and can queue work behind running requests. Two sessions may each be within
`--ctx` and still exceed the pool together.

A conversation at rest keeps its state on the device in room the weights do not need. Where a layer or
the head is off the device, admission solves the decode layout again without the conversations at rest
(`Scheduler::make_way`). It parks the number of them, least recently used first, that saves the request
the most time beyond what their states' way to host memory and back costs at the measured rates
(`conversations_to_park`). A new conversation takes the slot of one that leaves over. What it saves is the
time of its rounds on the weights that take the room (at most `DecodeLayoutAmortization::idle_state_rounds`,
64) and of the prompt rows that slot's session already holds and no stored snapshot does.

## Output-head memory

The unified CUDA loader keeps the output projection in its planned layout. It creates no extra W12
or certified FP8 head copies. The legacy Speed Copies policy is retired. Capacity checks use the
available memory without crediting `flyx_memory_info::speed` or `trimmable`. Production CUDA leaves
the optional `trim` callback null. The shared KV pools still reclaim idle pages independently.

The head and the dense layers compete for the device's room by the time a round saves for each byte held there. Off the
device the head is read in place on every round. A dense layer whose MLP the CPU may run costs what that path costs, not
its read over the link, so where layers' MLPs run on the CPU the head stays on the device ahead of them.

## Drafter weights

A drafter's weights are worth their room by the rounds that read them. The parts its context step reads
(`WeightBlock::read_by_context`: DFlash2's shared weights, an MTP's context part) are read by every decode round, a
plain or a lookup round too. The parts its draft step alone reads are read by the rounds that draft: each step of a
sequential drafter, one pass of a block drafter (`WorkBatch::draft_steps`), in the share of rounds that draft
(`WorkBatch::draft_share`). A sparse part (DFlash2's selector codebooks) is worth what its uses say a round of drafts
reads of it. An MTP's own routed experts (`drafters::mtp_routed_experts`: an expert layer past the target's, which
only its draft round reads) are held as a layer's are, hottest per byte first, and save what a layer's would in the
rounds that draft alone (`DecodeStep::draft_share`), at the top_k its MoE node names (`plan::tree_routed_top_k`) in
the search and its knapsack fallback alike. Each draft step is a MoE call of its own: the round priors price what one
step touches of them where they are held, as a layer's groups are priced (pinned ones read in place, a pageable group
copied whole in a step that hits it), once for each draft of the round (`DrafterReadPrice::experts_ms`).

A block drafter's context step (DFlash2's, DSpine's) reads a row's taps alone (`WeightBlock::context_may_wait`). Where
the backend keeps a sequence's taps (`flyx_backend_abilities::context_kept_rows`; CUDA: four of the widest rounds,
`flyx_seq::KeptTaps`), a round of the sequence keeps its rows' taps in place of the step, and the next round that
drafts from the block runs the step on every kept row before it drafts. A round whose rows would overrun the rows
kept, a prompt pass, a checkpoint and a round of several sequences run it on the kept rows first, then their own step
on their rows. The drafter's K and V rows are the bits the step writes a round at a time (`kept_taps_like_each_round`).
Its context part is then read by the rounds that draft and once in `context_read_rows` rows of the others
(`WorkBatch::context_read_rows`; CUDA: 16, the step run on the kept rows 16 at a time): a plain round reads a
sixteenth of it, a lookup round of 15 drafts all of it, and neither reads the drafter's other parts.

Where the device holds the model and its drafters, one decode layout serves every round. Where it cannot, two layouts
differ: with the draft parts held (share 1), solved for the drafters' rounds, the model's layers or experts give up the
room, and every round, a plain one too, reads them from host memory; with the draft parts in host memory (share 0),
solved for the rounds that verify drafts no drafter drafted, lookups of 15 (`Engine::layout_round_width`; plain
decoding's one row where the engine looks none up), whose rows the context part is read for once a round, and a drafted
round reads its drafter's parts in place. Where the held layout keeps on the device all the other keeps there
(`plan::holds_all_of`), as where the device has room for the drafters' parts, it serves every round as well or better
and is the one. Which is faster depends on the text: a chat reply accepts a few drafts a round, code continued or a
passage copied accepts many. Each layout is rated by the tokens a millisecond it would decode what was decoded
(`Engine::layout_rate`, `plan::mixed_rate`): its rounds priced on that placement (`plan::price_drafter_reads` beside
`plan::price_decode_round`), the rounds the sessions ran at its prices of them (lookup rounds by width, the others by
round plan: what a round's drafts kept is in the tokens it gave), and the tokens no round gave (a reply's first) at its
best round's rate, a chain's tokens by the acceptance the engine's sessions saw (`SpecController::layout_tokens`), as
the load rates the two before anything is decoded. The rounds the sessions ran cost a layout no more than its best
round would take for their tokens: its chooser takes that round, so a chat decoded by plain rounds where the drafter
reads host memory rates the held layout at its drafted rounds, not at those plain ones. Before the
load publishes either, each is priced on the layers its solve gave the [expert cache](#decode-expert-cache)
(`UnifiedPlan::expert_cache_layers`); once it publishes one, both are priced again on the layers whose caches went live,
so what the two differ by is where the drafter's weights are. A summary
copied from its document is mostly lookup rounds of many drafts and drafted rounds that keep nearly all of theirs,
which the layout that keeps more of the target on the device runs faster (Muse Glimmer 1.5 30B Q4_K with DFlash2 on an RTX 5090 kept to 15.1 GB: a round of 15 lookup drafts
32 ms with the drafter's weights in host memory, 43 ms with them held); a chat reply is drafted by the drafter, which
the held layout runs faster. The load weighs the two where it decides where the weights go and again once they lie
there (the backend says which dense layers its CPU runs only of weights it holds: `read_backend_facts`), decodes
in the better by the guess a session starts from, and keeps the other one reachable: every weight either layout leaves
off the device gets its host copy, pinned where either reads it in place. In the host-memory layout the sessions
still try their drafters (`SpecController::kRetryShare`), so their acceptance keeps being measured.

A move to the other layout solves it, copies weights, maps device memory for them and captures every round's graph
again (`plan::layout_move_ms`, and the load's own decode solve for the solve). At a session's decode home with no
other generation running (`Generation::ensure_decode_home`: a request's start, or later in it once the others have
ended), the engine adds the time what was decoded since it last looked (`plan::DecodedMix`) lost in the current layout
against the other (`plan::LayoutRental`), moves once that loss, with what the generation about to decode would lose
(`Engine::tokens_per_generation`: the load's generations' mean, within the request's budget), reaches the move's cost,
and forgets the loss when the current layout leads again. Each layout is rated at its prices scaled by what the replies
decoded in it took against them (`plan::LayoutTimes`: a reply's rounds' wall time where no other generation began or
ended and the layout stayed, all its rounds, those the chooser's clock leaves untimed too): the prices miss what the
planner does not model, by layout (rounds that run MLPs on the CPU beside the host's other work), so a layout priced
faster whose replies take longer is rated at what they took. Like renting skis before buying: weighed after every token,
this would spend at most twice what the better of never moving and moving at once would have spent, however long the
other layout leads; weighed only where a move can happen, the tokens until the next weighing are lost or saved whole,
so each weighing counts them, and keeps that bound as far as their count holds. A move installs the new layout's round
prices, so the chooser and the scheduler's batches start from that layout's costs. Its publish queues every copy before
it repacks the MLPs the CPU takes on (`DenseCpuMlpRuntime::sync_layer`), so the copy engines run beside the repacks,
and the move's price takes the longer of the two (the repacks after the CPU's bounce of the pageable copies).

## Per-request plans

The automatic prefill planner considers the uncached rows, pass limits and available memory. It prices the moves into
prefill, the passes themselves and the return to decode. A prompt's layout leaves the decode layout's weights in their
slots of the decode pool and maps its arena in a free range beside them where one fits and it adds no resident of its
own. Otherwise the allocator lays the pool out again around the arena and the added residents, moving the slots in their
way (`build_prefill_resident_slots`). The planner prices that move against the pool the backend holds
(`RuntimeStateSnapshot::decode_pool`: the allocator's slots, which earlier publishes and the decode expert cache's swaps
leave in other places than a fresh layout of the decode plan would). Each slot that moves is copied within the pool, on
the way in and back (`HomePool::repack_ms`); a weight held twice is copied from host memory again only where its
destination stays taken and no free range can hold it meanwhile. The default session starts with a base width of up to
256 rows, subject to context, backend limits and alignment.
`--prefill-chunk` sets a pass width independently of the initial placement hint.

```sh
flyx solve-plan MODEL --rows 4096 --out prefill.json
```

This previews a fresh session using the runtime planner. It stops before publishing the request plan
or executing prompt tokens. To replay it, pass `--resource-plan-file prefill.json` with the same model,
options and prompt shape. The engine checks the plan against the memory budgets and the actual
request shape. An incompatible plan fails. Prefix reuse and other active sessions can change the
automatic choice on a server. See [plan files](../../tools/plans/README.md) for the schema and split controls.

## Routed experts

Leave the expert options unset for automatic routing. Use `expert_path=mapped` or
`expert_hybrid=0` for GPU-only execution. On supported layers `expert_path=hybrid` or
`expert_hybrid=1` / `2` requests CPU work for eligible pinned groups. Conflicting choices
fail at load. No plan gives NemoChonk's experts (squared ReLU, on latent rows) to the CPU:
they are resident, read in place from host memory, or paged in groups. With MXFP4 experts,
automatic placement or `expert_hybrid=1` / `2` can still send individual misses to the CPU
([below](#decode-expert-cache)); with others, `expert_path=hybrid` and `expert_hybrid=1` / `2`
fail at load, naming the layer. Use a prefill plan to control placement. See
[backend options](../server.md).

**Paged CPU work.** The model owns one `CpuExecution` and shares its workers across sessions.
Each session owns its mapped mailbox for inputs, jobs, results and completion tickets. Its host
budget includes the mailbox before the first CPU plan. KV pages hold token history independently.
For mixed placements, the CPU can take eligible pinned groups while the GPU processes resident
groups and groups staged from pageable RAM. Only the GPU address table receives staging pointers.
A session unregisters its mailbox before freeing its buffers.

**Experts held as bf16 rows** (a `BF16` or `F32` file's, or any block type but NVFP4 with `blocks=bf16`; SwiGLU or
SiTU, no biases, no latent experts) are computed on the CPU by a kernel of their own
(`runtime/offload/cold_bf16.cpp`). It takes the round's float32 inputs through the mailbox and does the round
kernels' arithmetic: 32 sums, value k in sum (k / 8) mod 32 by one fused multiply-add after another in ascending k,
then the warp's tree over them, then the expert's gain. AVX2, AVX-512 and the scalar form give those bits. A whole
expert goes on with `situ_exact.h`'s activation and its down on the float32 values, with nothing rounded between. The
round's GPU kernels take the same activation (`moe_situ=exact`, such a file's default: `bf16_expert_file`), so an
expert's rows are the same bits on either side, and automatic routing takes the layer as it does `Q8_0`'s and
`Q4_K`'s. The planner prices the work with rates measured once a machine (`measure_cold_bf16_rates`: the rows' GB/s
from DRAM with one input row, the GFLOP/s with eight). A layer whose gate, up and down are not all held so, or with
an adapter, stays on the GPU.

**Automatic paged decode.** The planner assigns device and host tiers before it prices CPU work.
Pageable expert groups pay for a staged transfer of the whole group when hit, even when several
verification rows hit it. They keep their GPU compute cost. A layer with no eligible pinned
groups publishes no CPU policy. The planner checks which layers can
run whole experts on the CPU with identical GPU results. For each eligible layer it estimates
one-row and verification costs using expected distinct experts and routed rows. A policy must
beat the GPU for one row and stay within 2% of the GPU for the planned verification width.
The plan carries integer nanosecond costs for weight reads, computation per route, transfer and
handoff. Concurrent host reads use the measured DDR sample nearest the worker count.

After routing, the GPU groups rows by expert and ranks eligible jobs by increasing row count,
breaking ties by first occurrence. It compares taking zero through eight jobs from the front of
that list, bounded by availability. Each candidate pays for one weight read per distinct expert
and compute per routed pair. Only the overlapping reads use the shared DDR rates. Once one reader finishes, the other
recovers its solo rate. The slower branch plus handoff determines the choice. Ties favor
fewer CPU jobs. Without concurrent bandwidth data the router skips partial splits. One expert's
rows always stay together. The calculation runs inside the existing publish kernel during graph
replay. Explicit CPU plans keep their fixed take.

Run `cuda_op_test --filter hybrid_split` to compare each fixed job count with the routed choice
on identical Q8_0 inputs at one, four and eight rows. The test supplies fixed cost coefficients
and checks the predicted minimum independently. The timing sweep reports medians without
making correctness depend on clock speed or OS scheduling.

For an end-to-end check on a 16 GiB CUDA device, run the following with Inkling-2-Mini
NVFP4 and its DSpark file. Adjust `--reserve` on other machines to leave enough cold experts
for both host tiers. This is a coverage test. It requires observed CPU handoffs in the mixed
runs and identical greedy token IDs in all seven configurations. The optional long sweep
uses three distinct synthetic prompts per length in one session with prefix reuse disabled.

```sh
python tests/e2e/check_paged_experts.py --flyx build/bin/flyx \
  --model Inkling-2-Mini-NVFP4.gguf --dspark dspark-Inkling-2-Mini-Q8_0.gguf \
  --reserve 6 --out-dir runs/paged-experts --long
```

### Prompt passes over cold experts

A prompt pass whose layer reads cold experts in place through its address table (GGML blocks) copies the ones its router
sends off the device instead (`regions/paged_pass_gather.h`). `pass_gather_plan` lists the distinct cold experts of the
pass's routes and gives each a rank; `pass_gather_copy` copies them a wave at a time on the session's pass lane (a stage
lane, `runtime/stage_lane.h`) into one half of a ring in the session's gather buffer (a wave is what about 32 MiB
holds), while the MMQ kernel runs the pairs of the experts on the device and then those of each wave copied. The plan's
count of copies comes back to the host while the GEMM of the experts on the device runs, and the pass launches only the
waves that hold copies: a short prompt touches few of a layer's experts off the device. The host waits for that count
only where the slice could launch more than one wave, and never while the decode expert cache is live
(`paged::pass_waits_for_counts`): the pass then holds the cache's turn, which every other stream's round waits for.
Without the count every wave that the experts the layout leaves off the device could fill is launched, those past the
count copying and computing nothing; where the layers sharing the cache have taken more of the layer's slots than that,
the experts past those waves are read in place. A half is copied into again once the GEMMs that read it are done. A copy
crosses the link at its rate where the kernel's tiles reading mapped pages do not, so the pass costs about one copy of
the experts it touches. Each pair's sum is the same kernel's over the same rows, and the down pairs are reduced once in
the order of the in-place pass, so the result is the in-place read's bit for bit (op tests "a pass gathered" and
`pass_gather`). `pass_gather=0` keeps the in-place read. A layer whose prompt layout streams some of its groups through
the arena (experts in pageable host memory) gathers the rest: the steps pull a streamed group onto the device before its
layer runs, so the pass reads it there and copies only the pinned experts its router sends off the device
(`bind_paged_weights` counts streamed experts as the device's).

The ring is reserved where a pass can gather (`paged_pass_gather_layer`): a layer whose experts lie in paged groups
of GGML blocks without biases or adapters, which the prompt MMQ kernel reads through the tables with float32 down
pairs (whatever layout a sequence is built under, for a prompt's layout may move the decode's experts off the device:
every such layer). Its halves hold the copies of what 32 MiB holds of the largest such layer's projections, at least
one copy; a model with no such layer, or `pass_gather=0`, reserves none. A wave's GEMM waits for its copies, so
smaller halves mean more waves, each a short copy beside a short GEMM, and less of the copying hidden behind the
GEMMs; once the copies of the experts a short or mid-length prompt touches run beside its GEMMs, a larger ring only
keeps more memory in every sequence (`kPassGatherHalfBytes`).

The planner prices each layer's prompt passes as they run. `cold_layer_caps` marks the layers whose passes copy
(`FLYX_COLD_CAP_PASS_GATHER`, `paged_pass_gather_layer`): their touched cold bytes cost about a copy, at the mapped
rate. The other layers' passes read their experts in place, at the rate `expert_pass_read_rate` measures at load (the
down projection of a 32-row pass over experts in mapped host pages, on the prompt kernel those passes take, kept in the
disk cache for each kernel; `flyx_plan_facts::pass_read_measured`, logged at load as the rate the others' passes read in
place). The manifest
states the bytes; the walk's price reads a prompt step's expert groups at that rate where it is below the mapped one
(`HardwareSpeeds::pass_expert_read_bytes_per_ms`, `PrefillStepSpeeds::pass_expert_read_bytes_per_ms`), the step's
other in-place reads at the mapped rate, and a pass's speed sample counts its reads as the bytes the mapped rate moves
in their time (`mapped_equivalent_host_read_bytes`). A pass of more rows than one MoE slice (`kMoePrefillSliceRows`,
MXFP4 experts apart) reads or copies its experts once a slice (`WeightBlock::read_in_place_bytes`). The marks, the
ring and `moe_layer` take the one rule, so a pass priced as copies has a ring to copy into, and a layer with adapters,
whose GEMMs run without the tables, is priced as the in-place read it runs.

A prompt layout streams the experts it keeps in pageable host memory through the arena: the transfer engine's threads
copy each group into a page-locked ring and the GPU's DMA takes it from there (`StepExecutor::submit_stage_copy`). On a
desktop's two memory channels CPU threads reading beside the DMA slow its reads of host memory, so while a DMA is in
flight the copies take two threads (one beside a write-back). Where the machine's DDR envelope (measured once per
machine, `runtime/offload/ddr_envelope.h`) shows the GPU keeping 95% of its read rate alone beside more threads, as a
server's memory channels do, the copies take that many, up to the engine's workers (`threads_beside_gpu_reads`): two
threads there leave the pass waiting on its copies.

A pass touches fewer of a layer's cold experts than its rows taken as independent draws would (the share
`WeightBlock::read_in_place_bytes` states, which reaches every expert of a large layer at a thousand rows): the rows
of one prompt route alike. After each prompt the engine reads the router's hit counts (`router_hits`), and
`PromptTouchTable` (`core/plan/prompt_touch.h`) keeps, per layer and per power of two of a pass's rows, the share of
that size's passes that touched each expert (the last eight weigh alike); a prompt that ran as one pass is such a
pass, one that ran in several gives no pass's touch and is not kept. The engine's manifest builder bills a prompt
step's expert uses at that share where a pass of the step's size was measured (`price_measured_expert_touch`: the
use's bytes times the share of the group's experts, an expert none of them touched a byte), and at the model's share
where none was: a fresh process, a size not seen yet, a step of more rows than one MoE slice. So a prompt kept on the
decode layout (the stay-home plan) is quoted at the cold experts that pass reads in place or gathers: the host-read
groups' billed bytes at the rate the pass reads them, which for a measured size are the bytes of the cold experts such
prompts touched; every other plan that leaves experts in host memory for a pass is billed the same way, with a drafter
or without. The table's version is `PlanRequest::manifest_revision`: the planner reuses no prompt manifest or wide
plan made at another. It moves at a size's first prompt, when the size's mean share moves by more than two points and
every eight of its prompts, so the first prompt of a size is planned at the model's share and the next ones at the
measured share.

### Prompt passes on the decode layout

Below the first wide kernel width (`min_shape_rows`) the planner keeps the decode layout for a prompt: its prompt
layout holds the decode layout's experts and adds only the pass's workspace. Publishing that layout, solving the
decode layout again after the pass and publishing it back cost host time on every short prompt, and the publishes drop
the session's round graphs. So a prompt of a session whose decode layout is bound runs on it as it is, nothing solved
or published, where `UnifiedPlanner::bound_decode_pass` says the bound layout serves it (the decode request of its
position, the live budgets, the rows below `min_shape_rows` or within the room the session keeps for such passes, no
hand plan), one pass takes the rest of the prompt and the session holds the room for that pass
(`Generation::unified_bound_prefill_pass`). The pass runs the permanent prefill plan, or the bound plan where it is
wider (below), with no published plan matching it; its experts are where the decode layout put them, read or copied
as any prompt pass's. The decode home after it keeps the bound layout through the allocator's fast path
(`UnifiedExecutionLoop::try_bound_decode_launch`), and the planner keeps it as the layout of the heat and prices the
prompt left (`UnifiedPlanner::keep_decode_layout`), so the rounds after it take the steady path too: a prompt's routes
alone do not move experts at once. Keeping a layout for a heat that moved past it is a rent (`KeptDecodeRent`): each
round on it pays what it reads more than the layout of the heat as it now is would (`heat_layout_gap`: each layer's
resident count of the experts the heat ranks first, priced on the heat's own shares, past what the layout's own choice
cost at the heat it was solved for), and once the rounds have paid what the move to that layout costs (its copies, a
publish and the graphs' recapture), the next prompt solves its own layout and the decode layout of the heat after it.
So short replies and batched rounds, which the mid-decode heat check does not see (it runs solo, with 64 tokens or
more to go and the cache off), keep a stale layout no longer than one move's worth of rounds. The mid-decode check
still moves experts within a reply where its own price says the move pays: the move's copies at the measured rates,
plus what the publishes of the moves before it cost past their copies (`exec::PublishOverhead`, the engine's, so a
reply's first move is priced on the replies before it: a publish that unmaps and maps granules costs seconds on a
large model where its copies cost a fraction of one). The layers the layout gives the decode expert cache pay no rent
(their rounds bring in the experts they route to), in the rent and in the layout's own choice alike. A longer prompt
or a position past the layout's K/V bucket solves and publishes its own layout (a session the layout was not walked
for joins it, below). So does a prompt on a decode layout that leaves a weight where a pass would not read it as the
rounds do: experts or dense layers the CPU computes, dense layers streamed through the decode dense ring, which serves
rounds alone. A prompt's own layout streams such weights through its arena. The planner checks the bound layout's
placements, and CUDA's `seq_limits` reports a `bound_rows` of 0 under such a layout. The planner's check is the rule a
short prompt's own layout is solved by (`stay_home_weight_keep`): a prompt takes the bound layout only where every
weight is where its own layout would put it, so a dense layer the rounds read in place from host memory turns away a
pass wider than a round (`FLYX_MAX_ROWS` rows), which would read it once per tile of rows where its own layout streams
it. Cold experts the rounds read in place the pass reads in place too: for a pass wider than a round the planner also
prices a layout that streams them through the arena (their copies beside the compute) and takes it where it is
cheaper, a choice a pass on the bound layout does not make. It prices the in-place read as the backend states each
layer's passes read their cold experts (`cold_layer_caps`, above): once a pass, as a copy where the layer gathers and
at the measured pass rate where it does not. Only a layer the backend states nothing for is taken to read each touched
expert once per tile of rows. A pass on the bound layout then reads every weight as the solved layout that reads cold
experts in place would, keeps the experts that layout might trim for its workspace, and saves the solve and both
publishes: it is never slower than that layout.

Experts the decode layout keeps in pageable host memory have a placeholder in their group tables between rounds, and
a pass on the layout stages them as the rounds do (`paged::stage_pageable_decode_experts`, from `MoeRun`): the
router's ids come back to the host, the groups the rows route to are copied into the decode layout's pageable stage,
and the group table points at them; every GEMM of the layer, and the pass gather's copies of its pinned experts, read
through that table after the copy. The planner takes the bound layout for such a prompt where that costs less than
the prompt's own layout (`core/plan/bound_pass_stage.h`): the routed groups' expected bytes (a group is routed by one
of the rows' pairs with probability `1 - (1 - share)^(rows × top_k)`, as a round's stage prices it, its share from the
expert heat, the prior or an even share) at the pageable copy rate, plus a wait for each layer's router (two
launches), against every pageable group streamed by the prompt's own layout and its two publishes at what a publish
has cost past its copies (`exec::PublishOverhead`). It takes it only where the stage the layout was priced with holds
the groups a pass of those rows can route to: the stage is priced for rounds of the widest of the round rows and the
rows every session keeps room for (`WorkBatch::bound_pass_rows`, the width the load keeps:
`Engine::keep_bound_pass_rows`, so every decode layout from the load's on is priced for such a pass), and the stage a
bound pass grows to stays inside what the plan was admitted with. That stage is device memory the decode layout's
resident experts, and the decode expert cache's slots, do not get: a stage for `bound_rows × top_k` pairs in place of
`round_rows × top_k`, charged in the plan's device need (`walk_device_need`) like the rounds' own. A layer whose
prompt GEMMs do not all read the group tables (`paged_pass_reads_tables`: with adapters, expert biases, NVFP4 inputs
that are no multiple of 64, or where MXFP4 passes take 16-bit inputs) has no table to stage into: `seq_limits` reports
a `bound_rows` of 0 under a layout keeping pageable experts there, and a pass that reaches pageable experts any other
way fails rather than read the placeholders.

The room is the session's own: every sequence keeps it in its memory, counted in its bytes
(`flyx_seq_layout::bound_pass_rows`), and `seq_limits` reports its rows as `bound_rows`. It is the workspace of
a pass of those rows, the most any op of the pass carves (`prefill_pass_workspace_bytes`: the layers', a DFlash or
DSpark drafter's context with its tap stage, and the head's last row), and where the pass is wider than the shared
prefill buffers (`pass_cap`) its row buffers too, laid out as a temporary plan's of one pass with the pass rings its
window caches take (`flyx_seq::bound_bufs`). A pass that wide runs the bound plan (`flyx_program::bound`, lowered once,
`Plans::bound`), which allocates no buffers of its own and runs each pass in its sequence's. Without the room the pass
would map its workspace from the pool, outside what the decode layout and the sequences report.

The engine chooses the rows at load, once the decode layout is solved (`Engine::priced_bound_pass_rows`). For each width
from two rounds' rows (32), doubling, up to one pass of the load (the backend's widest, the context, a hosted ring's
bound), it quotes what the room costs and what it saves: its bytes on the device for every session the decode layouts
are solved for (`seq_size` with and without it); the decode layout solved again with that much less device memory and
with its pageable stage sized for passes of those rows (`WorkBatch::bound_pass_rows`), whose decoded token is what the
room costs decoding; and what one pass of those rows saves on that layout (`plan::bound_pass_saving_ms`): the prompt's
own layout streams every pageable group and publishes twice where the pass stages the groups its rows route to
(`bound_pass_stage.h`; with no pageable groups, the two publishes), a publish at what one has cost past its copies
(`exec::PublishOverhead`; before any has run, half the median of three solves of the prompt's own layout under the
whole budget and the decode layout it returns to, each from nothing, timed at load on a planner of its own
(`plan::publish_from_solves_ms`), and the granules that layout's walk needs past the decode layout's, which its publish
maps and the publish back unmaps: `plan::own_layout_vmm_ms`), the weights the publish back moves into the decode
layout, as the planner prices that layout's move to decode (`UnifiedPlan::move_to_decode_ms`, `plan::OwnLayoutExtras`;
its move in is priced from the weights bound at the time, which the load has not bound yet), and the round graphs the
publish back drops, which the pass keeps (`plan::kLayoutGraphRecaptureMs`, 25 ms, as a swap of experts is priced). It
keeps the
widest width whose pass saves more than the room adds to a decoded token over a conversation's tokens
(`DecodeLayoutAmortization::bound_pass_tokens`, 1,024: the conversation's first prompt is the wide one, its later
prompts read the replies back, and four replies of 256 tokens follow it; `plan::choose_bound_pass_rows`); none where no
width does. Plain decoding's token is the round the solve prices. A drafter's rounds run at the width the speculation
chooser picks and give more than a token each, where the solve prices one round at the expected width (its verify rows
and draft steps): a token is the layout's round plans priced as the chooser starts from them
(`Engine::price_layout_rounds`, the drafters' reads where the layout keeps them), each over the tokens the acceptance a
session starts from expects of it, the round giving the most tokens a millisecond (`plan::decoded_token_price`). The
width chosen so is then priced at the end of the served context, where the K/V has taken the bytes the layout leaves
unused at the start, that outside the manifest too (the MTP layer's, `flyx_seq_size::demand_device`;
`plan::settle_bound_pass_rows`): the decoded token costs the more of the two positions, and a room that narrows the
passes of a prompt that fills the context (`plan::narrower_prompt_passes`) is not kept; the next width that pays is
priced the same way. That prompt's last 262,144 tokens are solved, in a bounded number of walks
(`plan::PrefillSearchPolicy`), so that a load with a 1M context and little host RAM does not search for minutes. The
room never takes what the load promises its sessions (`plan::BoundPassSessionPromise`): where the decode layout holds
every weight, the load holds as many sessions at full context as fit past the weights, up to its session limit
(`kDefaultSessions` without one), and a width is quoted only while those sessions keep their K/V, their arenas and the
room past every weight, whatever the round time; where the
layout keeps weights off the device, the committed sessions are the promise and the room displaces weights, which the
round time prices. The sessions' bills grow by the room and the decode layout is solved again with them.
`EngineOptions::bound_pass_rows` fixes the width (0: none, every prompt publishes its own layout). A backend whose
sessions keep no room for such passes (`seq_size` the same with it) keeps none, whatever the width. A prompt runs on the
bound layout only where the split its own layout would take (`plan::PrefillPassSplit`) leaves it one pass: no wider than
an explicit `prefill_chunk` (the load's or a request's), crossing only the cuts the backend keeps; a load with an
explicit `prefill_chunk` keeps no room wider than it.

What it costs and saves, on one RTX PRO 6000 (96 GB) with 188 GB of RAM, `flyx serve -v --drafter none`. NemoChonk Flash
MXFP4 with its defaults (16,384 positions, the decode layouts solved for two sessions, the load holding one at full
context; the decode layout keeps 41,320 MiB of experts in pageable memory): the room adds 0.05 ms to a 30.34 ms round
at 32 rows (132 MiB for the two sessions), 0.90 ms at 1,024 rows (2,304 MiB) and 23.4 ms at 16,384 (36,868 MiB), and a
pass on the bound layout saves 1.3 to 1.6 s, a publish timed at 43 to 118 ms and the move back priced at 95 to 383 ms.
The engine keeps 1,024 rows: 0.90 ms over 1,024 tokens is 0.92 s against the 1.38 s such a pass saves, where 2,048 rows
would cost 1.9 s for 1.42 s. A 1,003-token prompt runs on the bound layout, staging 4,484 to 12,378 MiB of the
pageable experts it is expected to route to; a 5,577-token one, wider than the room, publishes its own layout. In
conversations (five chat prompts, each followed by two short follow-ups) every follow-up runs on the bound layout.
With its MTP sidecar (`--drafter-file`, the drafter chosen per round) a token costs 29.54 ms, the chooser's round of
one draft giving the 1.80 tokens a session starts from, and 30.50 ms at 1,024 rows, where the solve's round of five
drafts costs 129 ms: the engine keeps 1,024 rows (0.98 s against 1.78 s), and the 1,003-token prompt runs on the
bound layout. What Flash decodes and prefills on that card, and its times to the first token, are in
[benchmarks §7](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#rtx-pro-6000-flash-with-its-experts-in-host-memory).

NemoChonk Nano MXFP4 at 40,960 positions, whose decode layout holds every weight on the device, rounds at 5.33 ms
whatever the room, so the promise sets the width: the load holds eight sessions at full context, and 4,096 rows
(2,610 MiB a session, a session 3.07 GB in all) is the widest whose room leaves all eight their K/V and arenas past the
weights. A 1,003-token prompt runs on the bound layout; a 5,577-token one and a 33,384-token one publish their own
layouts. On an RTX 5090 (32 GB, 16,384 positions, the learned expert profile) the decode layout reads experts from host
memory: the room adds 0.14 ms to an 8.73 ms round at 256 rows against the 184 ms a pass saves (its own layout's move
back priced at 111 ms), and 0.27 ms at 512 against 204 ms, so the engine keeps 256 rows; decode runs at 146 tok/s, where
a load keeping 64 runs at 148 (ten chat prompts, back to back, the same text). With the MTP sidecar a token costs
8.18 ms, the chooser's round of one draft giving 1.80 tokens, where the solve's round of five drafts costs 36.1 ms: 64
rows add 0.054 ms a token against 72 ms saved, 128 rows 0.091 ms against 71 ms, so the engine keeps 64 rows, and the ten
chat prompts run on the bound layout. Nano's speeds end to end are in benchmarks §7
([RTX PRO 6000](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#rtx-pro-6000-nano-with-every-weight-on-the-gpu),
[RTX 5090](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#rtx-5090-nano-with-its-experts-in-host-memory)). The room is device memory every session
holds whether its prompts use it or not: a prompt wider than it publishes its own layout under a budget smaller by the
room (348 MiB on the RTX 5090), and what that costs it is counted only where it narrows the passes of a prompt that
fills the context.

A session the bound layout was not walked for, a new one or one whose walk the planner last replaced with another
session's, joins it with its short prompt (`UnifiedPlanner::join_bound_decode`). The layout's manifest names the K/V
and state objects of the session it was walked for; another session's are its own fixed holds, made with its sequence
and counted in its bytes, and the server sizes a new session to its request (0.75 and 1.67 GB in the sets above), so
its K/V differ in size too. The planner walks the layout again on the session's own manifest
(`decode_layout_for_session`): each object takes the decision the layout made for the object of its key, the
session's objects named as the new session's, so every weight stays where it is and only the session's objects and
the walk's peaks are its own; the walk is checked against the live budgets as any decode layout is. Where that walk
is not bound already, the allocator publishes it as the decode home of the round after the prompt: one decode
publish that keeps every other session's entry (the same weights, pool and layers) and binds the session's objects.
The pass is priced as any prompt on the bound layout, the publish on its side (`bound_pass_stage.h`). Where the walk
does not fit the budgets, or the prompt would not take the bound layout, it solves and publishes its own layout. A
session the layout serves already, whose walk the planner last replaced, is walked again the same way: its own walk
is bound, so nothing is published. On Flash, a server forced to a new session for each conversation (the chat set,
a 1K prompt of another session before each), the join publishes in 0.45 to 0.52 s (no weight moved; most of it
releases idle pool granules), the 35- and 40-row prompts take 1.0 to 1.1 s and their first text arrives in 1.5 to
1.6 s; a first prompt that publishes its own layout takes 11 to 13 s there (an 8 s publish moving the experts the 1K
prompt displaced, then the decode layout again).

### Decode expert cache

Where a decode layout leaves some experts in pinned host memory, the experts it keeps on the device are a cache the
layers share: a round that routes to a cold expert copies it over the one any layer used longest ago, and the layer's
GEMMs read it from the device. The output is that of full residency bit for bit, since every expert's bytes are its own
wherever they lie. The cache takes no memory of its own. Its slots are the pool bytes the plan gave the resident
experts, and an expert that leaves the device with no copy in host memory takes the place there of the one that came in:
every expert needs one home, on the device or in host memory. So the device budget, the host budget and the prompt
passes see what they see without it.

**Which layers.** A layer takes the cache when each of its experts is an object of its own and all are of one size, when
the GPU reads every expert it keeps off the device in place in pinned memory, when its rounds read the experts through
the layer's address table (GGML blocks on 8-bit inputs, MXFP4, NVFP4, `BF16` rows; not with
`moe_tables=0`), and when no adapter is on its experts. The layers whose experts take the same bytes share one cache, of
up to 22,528 experts (`kExpertCacheSlots`: the plan holds an age for each slot in one block's shared memory, of which
every GPU gives 96 KB); past that, the layers start another. Every GEMM of such a layer reads that table, a wide lookup
round's too (`GroupedMoe::wide`), since no address an expert had when the layout was bound is still its own. Other
layers run as [routed experts](#routed-experts) do.

**A round.** After the router, `expert_cache_plan` (one block) looks the round's distinct experts up in the cache's
slots and gives each missing one the slot whose expert was routed to longest ago, whichever layer's it is, never one
routed to within the last round (this plan's own, and those of fewer plans ago than the cache has layers). A round that
routes to more experts than there are slots therefore keeps what the other layers just used and reads the rest in host
memory, where last use alone would have every layer throw out what the next ones are about to read. A layer whose
routes move about so holds more experts than one whose routes keep to a few, and the split follows the text.

The missing expert does not go to that slot at once. It gets a place in the cache's room, a few experts' bytes beside
the slots, and the layer's address table points there from then on; the expert that will leave stays in its slot, and is
read there, until the round ends. Three copies follow, each on the shaders through mapped host memory:

1. `expert_cache_in` brings the missing experts from their host places to the room, on a stream of its own, the gate and
   up planes of all of them first (an expert's object holds them ahead of its down planes).
2. `expert_cache_out`, after the layer's down GEMM and on a third stream, takes the experts that leave, where they have
   no host copy, to the host places the new ones came from.
3. `expert_cache_settle`, once at the round's end, copies the room's experts to their slots and changes the tables of
   every layer that got or gave one.

The layer's GEMMs wait for none of them. They start on the experts that are there, and a block that comes to one still
on its way waits for the part it reads (`expert_group_base` in `kernels/expert_base.cuh`): the copy clears a flag as the
last chunk of a part lands. CUDA does not promise that two launches run at once, and the GEMM that waits may be what
keeps the copy from starting, so the wait has an end: where no chunk of the layer's has landed for 50 us, the block reads
the expert at its host place, whose bytes are the same and stay there until the GEMMs are done. Which of the two a block
reads changes no result.

The plan and the first copy run right after the router, so a latent block (NemoChonk's) runs its `latent_down` and the
MLP beside its experts, which read none of what the copies write, beside them. A block that routes from its layer's side
rows, on a router that reads them as they are (`router_f32`) and a routing that writes nothing the mixer reads, launches
its router, its routing and the plan as soon as those rows are written (the layer's side READ, the MTP layer's side
norm), so that its copies run beside the layer's mixer too. With `expert_overlap=0`, and in a round of several sessions'
rows, the same launches run in line, each layer's settled at once. All are nodes of the round's captured graph, whose
addresses do not change; the room kept for the round graphs counts them, and the branches they add, for every MoE block
whose layer some layout may give the cache, whatever the bound layout leaves its cold experts to, also in a graph counted
before a layout gave its layer one (at load, say).

Experts past the slots or the room, and those of rounds of more than 1,024 (row, expert) pairs, are read from host
memory. A prompt pass moves no expert: it reads those in host memory there, or in the copies it gathers
([above](#prompt-passes-over-cold-experts)). Rounds of one session or of several at once, and prompt passes, follow one
another on the GPU while a cache is live.

**The CPU's part.** On latent MXFP4 experts with 8-bit input rows, a single session can send whole misses
to CPU workers while the GPU copies the rest. With the expert options omitted, the planner first checks
that the target's routed layers share one supported shape. It times the two CPU projections at that shape
and uses the measured GPU read rate and concurrent host bandwidth at the worker count. It enables the
mailbox only if a row missing every expert it routes to could benefit. A missing measurement, an unsupported
layout or unavailable workers leave all misses on the GPU.

The router counts the actual rows of each missing expert. It tries prefixes in ascending row count,
breaking ties by first route. A prefix must reduce the predicted time including contention and handoff,
and the remaining copies at the GPU's solo rate must cover the CPU work. Each hit protects its slot.
Only misses that can fill the remaining slots count as overlap. The GPU reads overflow misses in place
after the copies. A lone miss stays on the GPU.

With `expert_hybrid=1` (or `2`), `expert_cache_cpu_share` instead gives a fixed share in thousandths,
500 by default, rounded to the nearest expert. Both modes take at most 8 experts per layer visit and
none routed to by more than 16 rows. `expert_cache_plan_split` chooses them as it plans the slots. Such
an expert keeps its host address in the table, takes no slot and ages none, so a later round that misses it may copy
it. The round's 8-bit rows go to the hybrid workers' mailbox before the GPU waits for its copies; the workers compute
whole experts (up, squared ReLU, down) from pinned host memory in the GPU kernels' own arithmetic, and their rows
take their pairs' places before the sum, which runs over all pairs in the round's order: the bits are those of a round
without the CPU. Where the answer is later than `expert_hybrid_wait_us`, or the workers refuse the visit, the GPU
computes those experts itself from host memory, to the same bits. The same CUDA graph handles both cases.
For a timely answer each thread copies one output. On fallback each warp computes one column at a time,
stepping through the pairs handed over on this visit. A plan that finds the visit before it still
unanswered leaves the CPU none; a refused visit is an answer. Rounds of several sessions at once, prompt passes, the
MTP layer's own experts and `expert_overlap=0` do not split. With `-v` each reply ends in a line of the experts the
CPU took, those that came late or were refused, the experts copied and the mean time a layer visit waited for the CPU.

**Between rounds.** Before a layout is bound, and before the core solves one that may replace it, the backend waits
for the rounds and brings its object table to what the slots and the host places hold: two experts that changed places
swap names and keys, and keep their addresses (`ObjectTable::exchange_names`), then each host place goes to the expert
the device's table says it holds (`exchange_host_places`). The core learns the same exchanges
(`flyx_backend_api::expert_cache_moves`), an expert's host tier with them, so the next layout is priced from what the
device holds. A decode round's
layout is first solved from the bound layout's own facts, as without the cache: where that gives the bound layout,
the round runs on it, and neither waits for the rounds in flight nor publishes (a server's rounds solve their layout
each round). Only a layout to publish learns the exchanges first, a new session's too, which joins the bound layout
for its first prompt: it takes that layout with each expert that changed places in the other's
(`decode_layout_for_session`), so its publish moves no expert. A layout solved from older names is still correct, and
copies the experts it names back in.

**The plan.** With the cache on, the planner initially gives each layer the same fraction of its experts, within the
bytes the fixed split would have used. Once the experts are packed, these are the layers the backend names
(`flyx_backend_api::expert_cache_layers`), with the slots `expert_cache_mb` leaves each; before, every layer whose
experts qualify. A layer whose part leaves it fewer slots than a row routes to keeps the fixed split, and the others
share the rest.

When slots cost the same across layers, the planner can shift them between layers with measured decode routes.
It reserves one full route per layer. For an expert touched with probability `p` per visit, its chance of
appearing in the last `t` visits is estimated as `1 - (1 - p)^t`. Summing these probabilities estimates
the slots needed. Weighting them by `p` estimates hits on the next visit. The planner gives spare slots
to the layers with the most additional hits per slot per round, counting a drafter's sequential visits
separately. An unmeasured target layer keeps its initial share. Explicit limits
and residents without a host copy disable this redistribution. A fully resident layer needs no
replacement slots. A short prompt that reuses the bound layout also reuses its slot counts.
New measurements affect the next layout solve.

The planner keeps the experts the device holds, so a new reply waits for no
copies but of those the prompt passes overwrote. The first layout takes the hottest experts of the prompt's routes,
of the learned decode expert profile (the `expert_profile` backend option,
[server options](../server.md#execution-fusion-and-profiling)) or of the model's own priors. The order in which a
reply's first rounds give slots up starts from the prompt's routes. The plan keeps these layers' weights
GPU-addressable and passes costs to the router for the per-visit choice above. Every
other layer is planned as it is without the cache. A mid-decode rebalance leaves out the layers the bound layout gives
a cache: their rounds bring in what they route to. The round prices the load seeds once its decode layout is published
(`plan::price_decode_round`) read a cache layer's routed experts from the device where neither expert heat nor the
model's priors say which experts its slots will hold: priced on the layout's residents alone, a drafter's wider rounds
would cost more than plain ones and never run, and the clock corrects only rounds that run. Where the
planner weighs the K/V of a native indexer, or a 2-bit copy's exact K/V, in host memory against the same K/V on the
device, it counts half of these layers' priced misses (`kExpertCacheMissShare`): the price draws each round's experts
anew from the heat, while the slots hold those of the last rounds.

`expert_cache=0` ([server options](../server.md#execution-fusion-and-profiling)) turns the cache off.
`FLYX_DECODE_EXPERTS` bounds the experts a layer keeps, to measure a smaller device. `flyx bench --prompts` prints the
share of the routed experts found on the GPU, those copied and those read in place; with `-v` for each prompt too.

#### Why these defaults

Measured on an RTX 5060 Ti 8 GB (PCIe 5.0 x8, driver 610.88, Windows 11), medians of three interleaved runs of
`flyx bench MODEL --prompts bench/prompts/moe_offload.jsonl --limit N -n 128 --ctx 8192 --no-spec --no-lookup -v`, the
cache on against `--backend-opt expert_cache=0` (the experts a reply's layout places stay, the others are
read from host memory), each layer replacing its own experts alone, as it did then. The replies' tokens are the same.

| Model (prompts) | Experts a layer on the device | Routed experts on the device, off / on | Decode tok/s, off / on |
|---|---:|---:|---:|
| Inkling-2-Mini UD-IQ2_XXS (6) | 66 of 128 | 84.8% / 94.8% | 46.5 / 59.3 |
| gpt-oss-20b MXFP4 (4) | 10 of 32 | 61.3% / 75.9% | 29.8 / 46.8 |
| Gemma 4 26B-A4B UD-Q4_K_XL (4) | 23 of 128 | 37.3% / 71.0% | 38.6 / 61.5 |

On Gemma 4 26B-A4B, never replacing the hottest half of each layer's residents found 66.5% of the routed experts on the
device and decoded 56.6 tok/s, and keeping an expert longer by its routing prior found 71.0% at 61.4 tok/s. So every
resident is a slot, and last use alone orders them. A round copied 0.42, 0.96 and 2.3 experts a layer on the three
models.

The defaults rest on that table. The cache changes the split as well as the misses (**The plan**, above).
`expert_cache_mb=0` turns it off. What Mistral 5 NemoChonk Nano decodes on an RTX 5090 with its experts in host memory, every option at
its default, is in [benchmarks §7](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#rtx-5090-nano-with-its-experts-in-host-memory).

One cache for all layers rests on Qwen4 35B-A3B NVFP4 on an RTX 5070 Ti 16 GB (PCIe 5.0 x16, driver 610.88, Windows
11), with its DFlash2 drafter and 5,831 slots over 40 layers. Three runs of each, taken in turn, the same replies token
for token: advice of 1,200 tokens decoded at 277.7, 280.1 and 276.5 tok/s with a cache a layer and at 286.8, 293.8 and
291.2 with one; an essay of 1,200 at 269.8 to 271.5 and 274.2 to 280.9; 200 JSON records at 634.5 to 657.9 and 649.5 to
680.9. Its slots hold what the last text used, so a prompt pass that moved its experts in ended 15 to 35 ms later
where its subject was another (129 ms where a cache a layer took 113); it moves none now (below).

A latent block's copies beside its mixer take 16 blocks (`kExpertCacheBesideBlocks`), on decodes that ran faster with
them than with 32: Mistral 5 Nano (`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` at `f3fb9c7e`, its MXFP4 file alone,
the rounds drafted from the prompt) after [benchmarks.md](../benchmarks.md#how-these-were-measured)'s 256K request
(259,948 prompt tokens) on an RTX 5080 16 GB (driver 620.70.06), each run from the same saved expert profile, with
`flyx bench MODEL --prompts prompt.jsonl -n 512 --ignore-eos --no-think --ctx 262144 --no-vision -v --auto default`:
36.6 and 36.7 tok/s with 32 blocks, 37.5 and 37.5 with 16, the same reply. Fewer than 16 were not run there.

## Dense layer streaming

A plan can keep dense weights resident or stream them for the steps that need them. A streamed
object still needs device space during use. The plan must fit at peak occupancy, including workspace
and prefetched objects. Use dense-weight rules in a plan for explicit placement.

### What a dense object holds

The loader groups the blocks a step binds together into weight layers (`weight_layers()` in
`backends/cuda/loader/weight_layout.cpp`): the embedding's first, the head's last, and one dense object a layer
between them. A layer holds a mixer (attention, gated delta net or relative attention) and the FFN after it, or an
FFN alone. Each body brings the hyper-connection blocks around it: the MIX right before it or, in a static wide
residual (NemoChonk's), the READ right before it and the WRITE right after it, the WRITE as the tail of the body's
half. A mixer's PLE right before its MIX or READ, and the MLP an MoE runs beside its experts, join the layer too. The
head's object holds the head, the hyper-connection COLLAPSE before it, and the READ whose next block is the head. The
load refuses a WRITE that does not follow its mixer or FFN directly, and a READ whose side rows no single MoE of its
layer reads, in the same words as the reference backend.

A prefill step covers every node of the layer it binds (`backends/cuda/regions/step_spans.h`). A visit opens at the
layer's first node (its PLE, MIX or READ where the mixer has one); a WRITE runs after its body in the body's visit
and never opens another. A plan that gives a layer two steps starts the second at the FFN's READ or MIX, so the
mixer's WRITE stays in the first. The head's READ runs in the head's step, which it opens when the head or a tap
through the head's norm follows it, or opens the drafter contexts' step when they follow it and an MTP's context reads
the head's norm: that step binds the head's object too. A pass that would run it anywhere else is refused, since no
other step binds that object. In a layer-major pass whose head step holds only that READ (or the COLLAPSE) and the last
row's head, both run on the last sub-pass alone. The contexts' step runs on every sub-pass in turn, the READ leading
it: an MTP's context takes the row before a sub-pass from its ring, which the sub-pass before it wrote, as consecutive
passes do.

### Dense weights off the GPU

A dense model larger than the GPU leaves some layers' dense objects (a layer's attention, MLP and norms, one object)
off the device in decode. The decode layout prices three paths for each one at the round's rows `R`, from the
machine's measured rates and no row threshold (`core/plan/dense_offload.h`):

- **read in place** (`Keep::host_read`, pinned memory): `max(bytes / mapped read rate, T_gpu(R))`, where the
  mapped read rate is the backend's own: the model's round GEMV timed on host pages mapped as the weights are
  (`flyx_plan_facts::host_read_measured`, cached per machine and weight shape in `dense-read-v1-*.txt` beside the
  expert path rates), else the generic mapped read. The read holds the link the ring's copies cross: no copy
  advances beside it;
- **streamed** (`Keep::streamed`, on by default; `FLYX_DECODE_STREAM=0` disables): copied into the decode dense
  ring and read from device memory, `T_gpu(R)`, its copy `bytes / H2D rate` (a pageable host copy is also staged at
  `bytes / stage rate`, the copy taking the slower of the two);
- **the layer's MLP on the CPU** (`FLYX_RES_COMPUTE_CPU`):
  `max(MLP bytes / CPU rate, flops(R) / CPU FLOP rate)` plus the activations' round trip and a wake, the rest (its
  attention and norms) copied through the ring and read from device memory: `T_gpu` of the rest, its copy
  `rest bytes / H2D rate`. An automatic choice needs both the layer's and the machine's evidence that the CPU's sums
  are the GPU's bits (Gate 4); `force_host_compute` takes it wherever it runs.

The ring has two device slots, each the size of the largest object it carries. A round starts by copying its first
object; each object waits for its copy before its first node, and the next object's copy then starts into the other
slot, whose last reader, the object before, is done. A copy so runs beside whatever runs from one ring object's start
to the next one's: a CPU layer's MLP hides the next layer's rest, and a whole layer's copy hides only where the layer
before it takes as long. The planner prices a round as that timeline (`dense_ring_round_ms`): the steps' serial times
in order, each ring object waiting for its copy, no copy advancing beside a step that reads weights in place over the
link. It takes the cheapest round: every prefix of the overflow layers sorted by what streaming saves a copy
millisecond is priced, the streamed ones of the group of equal layers at the cut spread evenly through it (each then
copies beside a layer that is not streamed), plus the ring's room, what the least valuable residents of two slots save
a round (two of the largest layer when anything streams, else two of the largest rest). A pinned budget too small for
every overflow copy puts the rest in pageable memory, and a pageable dense copy is always streamed (no kernel reads
pageable memory in place). With nothing dense off the device, or `FLYX_DECODE_STREAM` off and no CPU path, the
layout is the solve's that reads every overflow weight in place. Rounds of a plan whose ring carries anything run
eagerly (no captured graph) and one sequence at a time. A launch issues each object the ring carries once its copy
lands, so it keeps pace with the device's progress through the round ahead, and a round launched behind another holds
the read of the one ahead until it is issued, a round late. A reply's rounds so go out one at a time until the client
has been shown its first output (`PlanAllocator::decode_ring`, `GenerateRequest::shown`); past it two in flight keep the
device busy through the host's turn between rounds. The ring copies the object's own packed bytes, so the tokens are
those of any other placement.

Several sessions' rounds in a layout that reads its overflow weights in place share a launch
(`plan::rounds_share_launch`), as many as a launch of `FLYX_MAX_ROWS` rows holds, the weights read once for all of
them; a layout that streams, runs an MLP on the CPU or stages pageable experts runs each session's round on its own.
So the chooser prices for the sessions decoding together (`RuntimeStateSnapshot::decode_sessions`): read in place,
each round's share of one sweep with the others a launch holds beside it; streamed or on the CPU, a round each. A
block drafter's verify of `FLYX_MAX_ROWS` rows shares its launch with none. The engine solves its layouts for one
session from the load, a lone user's, and measures the sessions decoding together as the scheduler runs them
(`plan::DecodeConcurrency`: the wall time while any decodes, each stretch weighed by how many do). Where they differ,
at a lone session's decode home it prices the current layout and the one solved for the measured count, both for
that many sessions (`Engine::price_layout_rounds`), and moves once decoding in the current one has lost what the move
costs (`plan::LayoutRental`, as for the drafters' layouts), weighing the drafters' two layouts again for the new count.

The ring's copies are the paged runtime's `TransferEngine`'s: restore jobs on its background lane that report no
completion (`RestoreJob::report`), a pinned source in paced chunks on the tail stream and a pageable one staged
through the host's ring on the lane's own thread, so the compute thread launches layer `i` while layer `i + 1`
copies and waits (`BackgroundLane::wait_idle`, then a stream wait) only when it reaches it. Each copy follows the
compute stream's marks of its slot's last reader and of the last round's end (`PassMark::kDecodeRing`), whichever
sequence's stream ran it. On the device the ring takes the walk's arena share of the decode peak (a decode plan
streams nothing else and keeps its workspace out of its arena): `decode_ring_bytes` (`core/plan/dense_offload.h`), two
256-byte strides of the largest object it carries, is inside `held_peak_bytes`, so the device budget holds it. The
ring's slots are the decode plan's stream arena, a span of the shared phase pool that `PlanAllocator` places above
the decode slots, where a prompt's arena lands too when no hole between the slots is as wide: a prompt and the decode
after it take the same mapped granules, and neither publish maps or unmaps the ring. Its first copy after a publish
follows what that publish issued on the critical H2D and D2H lanes (an eviction reading the span, the switch's
scratch copies). A layer whose MLP the CPU computes is priced by its packing's own split, which `place_weights`
reports (`flyx_res_layout::out_object_cpu_mlp_bytes`): the core sizes the span from the bytes the backend's slots
take. The residents that make the ring's room go least valuable first, a drafter's part among them: the rounds of a
layout that seldom drafts read it in place for less than a layer's MLP costs on the CPU, and a move off the device
copies a weight a single-copy load held back to host memory, as it does any weight. A dense layer giving its room up
runs its MLP on the CPU where the plan runs CPU MLPs and its own may run, else it streams. When the pinned budget cannot
hold a weight the ring does not carry (the head, the embed) once no dense copy is left pinned, that weight goes resident
and resident dense layers stream from pageable memory for its room; the bind never has to pin a read-in-place weight
past the budget.

Every layer whose MLP the CPU computes rides the ring. Packing records where its gate|up and down blocks lie in the
object (`DenseObject::cpu_lo`, `cpu_hi`: nothing else a pointer reaches among them); the ring copies the bytes before
and after them, one after the other, into a slot, and binds those blocks to the pinned host copy the CPU reads them
from.

A coalesced stream over host pages is no measure of what a GEMV reading them in place gets. On an RTX 5060 Ti 8 GB
under Windows (driver 610.88, PCIe 26.1 GB/s H2D), Muse Glimmer 1.5 30B INT4 Q4_K's round GEMV reads its layers in
place at 12.6 GB/s where the coalesced read reaches 26.1. The dense chooser and the decode layout's own round price
both take the measured rate, so the layouts compare alike.

## Disk caches

The runtime can reuse measurements and planner data across loads. `FLYX_STRATA_PROFILE_DIR` selects
the profile directory (backend option `strata_profile=off` or `nocache`: none read or written). The automatic planner uses its `plan_cache` subdirectory. A saved prefill plan
is a separate, explicit input. A cache hit cannot override the request's shape and budget checks.

The machine's own rates are kept the same way by the planner and by the CUDA backend (`kept_rate_readings` in
`core/interfaces/atomic_file.h`): the PCIe link, device memory, staging copies and pinned allocation in
`hw_profile_v5_*`; the expert paths, the CPU kernels, reads in place and the memory shared by CPU and GPU in
`expert_paths/<rate>-v8-*` (option `expert_path_cache`). Whatever else the machine does while a rate is measured lowers
it, so no single reading stays: each of the first four loads takes one, later loads one a day, and the best of the last
eight is the rate. A first reading kept for good was once 3.1 GB/s for the staging copy and 2.4 GB/s for the
multi-thread copy of a PC (RTX 5070 Ti, Ryzen 7 9800X3D) that ten other first readings give 13 to 18 and 20 to 27.

## Earlier loader

The [archived loader notes](https://github.com/enwove/flyx/blob/7672238f71cdd9bcd7590d9fd7bbd1231f5fb1ed/docs/design/weight-offload.md#earlier-loader)
explain the retired placement flags, prefill loans and cache layouts behind the historical measurements below.
Use the [CLI reference](../server.md) for current options.

## Architectural references

Basalt's Inkling-2 documentation describes profile-guided placement, dynamic changes as KV grows, and staging experts on GPU for prefill. Its distributed v0.5.7 profile ranks 24 physical layers of 128 experts. Its pool groups routed rows by expert and selects AVX2 or AVX-512 row kernels by format and CPU capability. The GPU checks a per-visit completion ticket. The local runtime log reported seven workers and 1,354 of 3,072 experts in RAM for that pack. [Basalt Inkling-2 placement](https://github.com/jesdga95/basalt/blob/v0.5.7/docs/models/inkling2.md) [CPU row kernels](https://github.com/jesdga95/basalt/blob/v0.5.7/src/kernels/cpu/native_expert.cpp)

Strata's Inkling hybrid dispatcher uses host-visible doorbells, CPU SIMD kernels and a persistent worker pool. It tracks decaying expert hit counts for promotion and can switch prefill to double-buffered DMA feeding GPU GEMMs. On Windows it can store weights in pageable RAM and copy through a small pinned buffer when pinning the arena would exceed its budget. Flyx retains a CUDA event as the bounded-poll fallback and uses stream-ordered events to protect shared staging storage. [Strata hybrid dispatcher](https://github.com/Niko1221/Strata/blob/c234774038d1c9249cb33637d27b895d47b39786/engine/src/inkling2/cuda/ink_hybrid.cuh) [CUDA host programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-host-programming.html)

## Measurements

These results were recorded with the earlier loader. Its command lines include retired options.

`cuda_bench h2d` measures the pinned H2D ceiling with 4, 32 and 256 MiB transfers. Verbose streaming runs report DMA bandwidth during sampled copies, separately for prefill and rounds. Device timestamps exclude the wait for a free slot. For plain decode, multiply the logged streamed bytes per full pass by steady-state passes per second to obtain effective streaming bandwidth. For multirow prefill use the actual number of passes, including the final short pass. Compare on the same prompt, context, GPU, driver, clocks and build. Verbose hybrid runs report the wall time from enqueuing the route copies to observing their event per layer visit, including GPU work ahead of the copies.

### Local decode profiles on RTX 5070 Ti

On Inkling-2-Mini-UD-Q2_K_XL, a locally trained decode prior seeds the single-session prompt-end ranking. One open server handled a 16-token Hello followed by the six suite prompts with 256 output tokens each. The France prompt received a long-form instruction in both builds to reach that length. These engine measurements compare the prefill-kernel baseline `6a55a115` with warm placement on driver 610.88, DSpark width 3, exact KV, context 4096, chunk 1024 and lookup disabled. Each pair used both builds in one order. Four single-session pairs and two default-server pairs per cap alternated the order. Each warm run started from the same profile trained on 17 other prompts.

| Server | Resident cap | Decode tok/s, base / warm | Mean engine ms/request, base / warm | Decode hit %, base / warm | First Hello TTFT ms, base / warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| One reused session | 71/128 | 114.80 / 118.01 | 2661.0 / 2552.8 | 83.21 / 84.64 | 617.4 / 182.0 |
| One reused session | 74/128 | 118.19 / 121.06 | 2593.8 / 2493.8 | 85.12 / 86.07 | 614.9 / 172.1 |
| Default, seven live sessions | 71/128 | 88.57 / 107.07 | 3171.0 / 2682.2 | 68.86 / 77.52 | 613.5 / 177.3 |
| Default, seven live sessions | 74/128 | 89.99 / 110.10 | 3122.6 / 2612.4 | 69.40 / 78.88 | 605.5 / 163.0 |

**The sixth town request at 74/128 took 8.9 ms longer (+0.33%) on one reused session.** Base ranged from 2746.2 to 2749.8 ms and warm from 2756.9 to 2758.4 ms across the four pairs. Mean time over all six requests fell 3.86% at this cap. The total includes prefill, decode and the end-of-request recording or page batch. The default server's word-sequence request also took 6.2% longer at 71/128 and 4.6% longer at 74/128. Its bounded batches took at most 7.8 ms. Empty-cache runs reproduced the base hit counts, with aggregate decode within 0.1% in all four configurations.

An earlier policy used bounded page exchanges after every request, including runs with a single live session. Three of the six CLI prompts decoded more slowly with that policy and a warm profile. The table shows the baseline and warm resident hit rates on `bench/prompts/moe_offload.jsonl`, with 256 output tokens per prompt and DSpark width 3. The local profile learned from 17 other prompts. These three requests routed more often to experts left on host by that profile. The base placement had already adapted to preceding prompts in the suite. The eight-pair limit left many of those experts on host for the next request.

| Prompt in suite order | 71/128 hit, base to warm | Decode change | 74/128 hit, base to warm | Decode change |
| --- | ---: | ---: | ---: | ---: |
| Python ISO 8601 date parser (2nd) | 70.77% to 68.48% | -3.5% | 71.86% to 70.59% | -3.3% |
| Word sequence (5th) | 91.08% to 85.78% | -3.1% | 92.11% to 86.28% | -3.3% |
| Town records (6th) | 82.41% to 81.94% | -2.7% | 85.35% to 82.92% | -3.0% |

The full Inkling-2-Mini-UD-Q2_K_XL suite improved from 113.59 to 122.84 decode tok/s at 71/128 and from 116.81 to 126.19 at 74/128 (driver 610.88, exact KV, context 4096, chunk 1024, greedy and lookup disabled). The CPU-cache explanation and the sea poem contributed the largest gains.

A production HTTP sweep of that earlier policy sent a 16-token Hello followed by the six prompts at 256 output tokens each. The France question received a long-form instruction so it reached the same output length. With a single GPU session reused across requests, aggregate engine decode fell from 118.06 to 111.18 tok/s at 71/128 and from 121.41 to 114.36 at 74/128. In that comparison the base retained higher hit rates by running prompt-end placement for its single session. With the default session limit, the server kept seven sessions open. The base froze placement once multiple sessions were live, and warm placement improved aggregate decode from 90.27 to 105.69 tok/s and from 91.87 to 109.20 tok/s respectively.

### Split graphs and mapped experts on RTX 5070 Ti

Windows 11 build 26300, driver 610.88, RTX 5070 Ti (16,303 MiB), Ryzen 7 9800X3D (8C/16T), 32 GB DDR5-6000. The six prompts, exact K/V, 4,096-token context and reproduction command below match the v2 comparison. Prefill uses 1,024-token chunks. Decode pools prompts two through six, excluding the first generated token. Each timing process starts with idle GPU utilization. The complete placement, DSpark width, accuracy and CPU fallback tables are in [PR #70](https://github.com/enwove/flyx/pull/70).

![Plain decode throughput at measured GPU residency levels for two Inkling quantizations and dense Qwen](../media/weight-offload-scaling.png)

| Inkling Q2_K_XL resident budget | Plain tok/s | 2,897-token prefill tok/s | Decode expert hit rate |
| --- | ---: | ---: | ---: |
| 128/128 | 124.91 | 2,250 | 100% |
| 127/128 | 122.42 | 2,238 | 99.68% |
| 120/128 | 105.64 | 2,179 | 96.61% |
| 96/128 | 98.03 | 1,884 | 94.28% |
| 74/128 | 79.25 | 1,865 | 87.99% |
| 69/128 | 73.78 | 1,850 | 86.25% |
| 64/128 | 70.81 | 1,872 | 83.84% |
| 32/128 | 43.14 | 1,873 | 54.09% |

Every listed placement matched 96/96 full-resident generated IDs and gave zero mean KL and 100% top-1 on the 64 teacher-forced positions. In the 120/128 ablation, selecting prompt staging by the model-wide average produced 1,271 tok/s on the long prompt. Selecting it by each physical layer's cold fraction produced 2,179 tok/s. For Qwen IQ3_XXS, streaming one of 64 layers measured 62.37 tok/s versus 63.26 fully resident. More extensive streaming increases elapsed time with the transferred byte count. Tokens/s is the reciprocal of that time.

On Q2_K_XL with DSpark Q8_0, using the prefill route scores alone to select verification gathers gave 57.58 tok/s at 69/128 and 54.05 at 64/128 with width 3. Using the recent decode observations gave 63.94 and 61.59 tok/s respectively. At 69/128, width 5 gave 51.79 tok/s and width 7 gave 43.50. Every width matched the 96 plain IDs at its placement. Basalt v0.5.7 reported 102.8 to 109.1 tok/s with its NVFP4-MX8 pack and spec 8 on this machine.

The CPU fallback microbenchmark rotates through roughly 256 MiB of compressed weights and reports compressed weight bytes divided by elapsed time. Replace `THREADS` with 1, 8, 12 or 16 and `ROWS` with 1, 4, 8 or 32 (at most 32). The single-row run includes a raw 64-bit read using the same pool, projection-row sharding and expert-sized dispatches. A physical-core affinity mask provides a separate eight-core control. Use the mapped strategy and `--backend-opt expert_direct=0` on the same prompt file to compare end-to-end execution.

```sh
cuda_bench cold_dot 2304 2304 THREADS ROWS
cuda_bench cold_dot 1152 2304 THREADS ROWS
```

At 2,304 columns the raw control read 46.07 GB/s with 16 threads. The same pool gave 15.77 GB/s for Q2_K, 6.79 for Q3_K, 16.97 for IQ3_XXS, 13.10 for Q4_K and 16.23 for Q6_K. Eight unrestricted threads reached 23.53 GB/s for IQ3_XXS, compared with 19.65 using one logical processor per physical core. These controls show that the row pool can move considerably more bytes than the unpack-and-dot kernels consume. Logical work also increases with the number of activation rows served from each compressed weight read.

At Q2 64/128 with two 96-ID inputs, fixed chunks of 4, 8, 16 and 32 rows produced 41.70, 46.39, 52.25 and 51.10 prefill tok/s on CPU, and 14.11, 26.81, 52.22 and 96.46 with GPU staging. Six-prompt CPU fallback profiling measured a 92.42 microsecond route handoff with the ticket and mapped output. Recording its fallback event before resident GEMMs cut that interval to 75.66 microseconds but reduced profiled decode from 31.99 to 29.16 tok/s. The regular mapped-GPU implementation avoids the CPU handoff entirely.

### Inkling-2 on RTX 5070 Ti

The tables in this subsection document v1 and v2 of the CPU expert strategy.

Measured on native Windows 11 build 26300, GeForce RTX 5070 Ti 16,303 MiB, driver 610.88, Ryzen 7 9800X3D (8 cores, 16 logical processors) and 32 GB DDR5-6000. Both Release builds targeted `120-real`. The baseline was PR #70 rebased onto `ab4a4b2b`, with elapsed-time instrumentation. The intermediate optimized build `e7c724e` used a 16-row streaming threshold. The final SKU crossover measurement appears below. The [PR benchmark table](https://github.com/enwove/flyx/pull/70) uses the final default and includes the elastic 8 GiB runs. The six questions in `bench/prompts/moe_offload.jsonl` include p512 and the town-record prompt used in the Strata and Basalt comparisons. They tokenize to 511 and 2,897 tokens with this template. The competitor clients counted 2,899.

| Q2_K_XL residency | v1 prefill 511 / 2,897 | v2 prefill 511 / 2,897, chunk 128 | v2 prefill 511 / 2,897, chunk 1,024 | v1 / v2 decode | v2 cache hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128/128 | 1,694.74 / 1,402.55 | 1,699.09 / 1,399.51 | 2,398.33 / 2,235.46 | 127.45 / 127.39 | 100% resident |
| 96/128 | 38.94 / 41.44 | 693.50 / 667.66 | 1,794.71 / 1,991.58 | 20.40 / 38.20 | 90.47% |
| 64/128 | 21.99 / 20.65 | 346.50 / 342.59 | 1,183.52 / 1,624.28 | 13.25 / 27.88 | 74.85% |
| 32/128 | 11.82 / 14.77 | 232.61 / 233.05 | 878.45 / 1,375.73 | 9.05 / 21.94 | 52.44% |

All throughput values are tokens/s. Decode pools elapsed time and tokens after the first generated token over prompts two through six. Hit rate includes load-time calibration and all six prompts. With 64 resident experts, hits were 73.89% on the first user prompt, 84.85% on p512 and 74.51% on the town-record prompt. Pooling scores across physical layers yielded 57.99% overall, versus 74.85% for per-layer scoring. With 96 experts the corresponding rates were 80.29% and 90.47%.

| Q2_K_XL decode stage, chunk 128 | 64/128 tok/s | 96/128 tok/s |
| --- | ---: | ---: |
| GPU-streamed prompt, original CPU decode | 12.40 | 19.17 |
| Early submission and persistent pool, float AVX2, static placement | 12.16 | 19.55 |
| Integer SIMD and AVX-512 down, static placement | 20.49 | 28.44 |
| Cross-layer scores | 22.15 | 30.79 |
| Per-layer scores | 27.88 | 38.20 |

| Per-layer decode diagnostic, mean µs/visit | Route to host | CPU work | Resident GPU | Cold result H2D | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1 64/128 | 89.64 | 1,435.26 | 103.78 | 55.41 | 31.59 |
| v2 64/128 | 102.42 | 390.07 | 83.89 | 44.46 | 26.91 |
| v1 96/128 | 98.09 | 611.94 | 93.77 | 43.00 | 26.11 |
| v2 96/128 | 103.70 | 196.42 | 85.54 | 29.02 | 19.92 |

The per-layer run uses the first prompt, 12 generated tokens and `--backend-opt profile=1`. Event timing and a synchronization following the reduction change queue depth. In the regular six-prompt run the wall time from copy submission through observing readiness was 176.89 µs at 64/128 and 187.52 µs at 96/128. Cold CPU work read 16.06 and 13.86 GB/s of compressed rows respectively, including activation preparation and pool handoffs in elapsed time. A secondary-stream CUDA host callback took 382.21 µs to hand work to the CPU in a 64/128 probe and reduced five-prompt decode throughput from 26.9 to 24.6 tok/s. The event path remains in use.

These runs predate the unified loader: `--gpu-experts`, the `gpu_experts` backend option and `expert_adapt` are retired, and a resident count is now set with `--resource-plan-file`. Reproduce a throughput run on a build of that time by substituting the checkpoint path and resident count. Repeat with both chunk sizes. For the ablations use `expert_adapt=0` or `expert_adapt=0,expert_integer=0,expert_simd=256` as a single backend option. For the DSpark comparison replace `--no-spec --width 0` with `--drafter dspark --drafter-file DRAFTER --width 3` or width 7.

```sh
flyx bench MODEL --backend cuda --kv-method exact --no-lookup --ctx 4096 --prefill-chunk 1024 -v --prompts bench/prompts/moe_offload.jsonl -n 16 --ignore-eos --json result.json --no-spec --width 0 --gpu-experts N
kld MODEL --text bench/prompts/p512.txt --tokens 64 --start 16 --ctx 1024 --kv-method exact --prefill-chunk 128 --save resident.bin
kld MODEL --text bench/prompts/p512.txt --tokens 64 --start 16 --ctx 1024 --kv-method exact --prefill-chunk 128 --ref resident.bin --backend-options gpu_experts=N
```

A separate crossover test used three 97-token prompts and two generated tokens with static residency. The CPU and staged paths were forced with `expert_prefill_min=0` and `expert_prefill_min=2`. At 96/128, CPU / staged prefill was 82.3 / 43.3 tok/s at eight rows, 91.2 / 86.8 at 16, 89.6 / 168.2 at 32 and 88.9 / 219.9 at 64. At 64/128 the staged path also led at 32 rows (79.8 versus 38.9) and 64 rows (106.3 versus 44.8). The 5070 Ti table then selected 32 rows, and other devices one routed slot per expert on average. The option, `expert_integer` and the table setting are gone since: a pass of more than 16 rows always stages, because the CPU's arithmetic would give its rows other bits than a longer pass gives them (numerics class K).

A host-visible CUDA stream-write ticket also ran slower than the event path. At 64/128 its five-prompt decode and handoff were 26.85 tok/s and 211.55 microseconds, versus 28.21 tok/s and 176.44 microseconds with events. At 96/128 the corresponding figures were 36.19 / 221.75 and 38.99 / 185.50. A VNNI gate/up variant sharing each vector load gave 26.83 versus 26.72 tok/s at 64/128 and 38.20 versus 39.31 at 96/128. The retained CPU path shares activation preparation and scheduling and keeps independent row products. At 64/128, four, seven, eight, twelve and sixteen total CPU threads yielded 15.28, 21.03, 21.99, 27.51 and 27.97 tok/s.
