# Weight placement and context capacity

`Engine::load` resolves the files, options and model description and calls `load_unified`.
CUDA requires a `ModelTree`. Missing trees and unsupported placement options fail before any legacy
bind can run. The selected drafters participate in the model's resource budget. The loader cannot
substitute another drafter to make a plan fit. Vision weights default to disk unless the caller
selects another device. See the [load options](../server.md) for the supported choices.

The public backend ABI is version 162. See the [ABI history](architecture.md#backend-abi-history).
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

In phase 2, `core/plan/load_placement.cpp` matches weights by stable key and places whole expert groups
using the measured capacities and decode layout. With all K/V on the device, the planner tries to pin a
host copy of every weight. This needs no weight staging ring. The copies must fit both the RAM and pinned
budgets alongside each phase's peak host state (load, layer-by-layer prefill and decode), leaving 128 MiB
of pinned headroom by default for allocations made before the weights are pinned.

Otherwise the planner leaves room for staging and mirrors only a prefix of the device pool. It checks
the same phase peaks when shortening the prefix and can spill streamed weights to pageable RAM.
The planner checks the final placement against the budgets. Manual plans keep their validated placement.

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
(`Scheduler::make_way`) and asks the planner how many of them to park
(`UnifiedPlanner::idle_states_to_park`; none where the layout holds every layer): the number, least recently
used first, that pays the most beyond what their states' way out and back costs (`plan::conversations_to_park`).
A new conversation takes the slot of one that leaves over. The request saves (`plan::parking_gain`) the time of its
rounds and of its prompt's passes on the weights that take the room, as many rounds as the load's replies take
(`plan::reply_rounds`: 64 until one is measured) within the tokens it may decode, and the prompt rows that slot's
session already holds and no stored snapshot does. None leaves for a request that saves nothing.

Each side is weighed by [the objective](#the-objective). The passes and the rounds before the first output count at
that output's weight too. The way out is certain and runs before the prompt's first pass: a millisecond of it costs
what it costs the request's first output and the queue. The way back comes before the first output of the request the
conversation returns with, whose weight and queue are taken to be the means of the replies begun and of the queues
behind the requests admitted, and is charged by the chance that it returns.

That chance is measured (`plan::ConversationReturns`). The load's conversations are ranked by how recently a request
came for each, whether their state is on the device or not, and as many are followed as there are sessions for: past
that the next request would have taken the slot anyway. A request passes the conversations ranked before the one it
comes for, or all of them where it begins a new one, so each conversation is counted once at every rank it reaches,
come for or passed; one still at rest is not yet counted at the rank it holds. Before any request the
chances are worth one request of evidence (`plan::kPriorArrivals`): as likely as not a new conversation, else any of
them alike. About the last twenty requests count (`plan::kArrivalKeep`), and a load starts over. A request that goes on
with a prompt the one before it only prepared is one with it.

A conversation kept costs the later requests too, until it returns or its slot goes to another: each loses the room
it holds, and any of them may park it instead. `plan::keeping_ms` is the cheapest of those ways in the mean, by the
same chances, and it counts for parking now. `-v` prints a line for each admission that weighed any.

## The objective

What a reply's time is worth depends on who reads it. A person reading a stream waits for its first output, and
after that it arrives faster than they read. A program that takes the reply whole waits for all of it. One number says
which: `plan::ReplyObjective` (`core/plan/reply_objective.h`) prices a reply at its whole time, and the time until its
first output once more for each unit of `first_output_weight`:

```
cost = (1 + first_output_weight) * (time until the first output) + (time after it)
```

(`ReplyObjective::cost_ms`). At weight 0 a reply costs its whole time and nothing else. The time a request waits in
the queue before its prompt runs is part of the time until its first output where `queue_counts` holds, so a
millisecond that holds up a queued request costs `1 + first_output_weight` of that request's, else nothing
(`plan::queued_weight`).

The planner's run-time choices trade by it: when decoding [moves to another layout](#drafter-weights), the room kept for
[a prompt pass on the decode layout](#prompt-passes-on-the-decode-layout), the
[conversations at rest](#what-happens-at-load) that leave the device, and the [rounds in flight](#rounds-in-flight). At
weight 0 with nothing queued each trades whole milliseconds. A request that shows no output (a prompt only prepared,
scored or captured from) weighs 0 whatever was chosen.

Two arguments choose the objective, each given for the load and for one request:

| | The load (`flyx serve`, `run`, `chat`, `bench`) | A request (the HTTP endpoints) |
|---|---|---|
| Who reads the replies | `--workload` | `"workload"` |
| The weight itself | `--first-output-weight` | `"first_output_weight"` |

The same two are `POST /v1/load`'s `"workload"` and `"first_output_weight"`, fields of `flyx_load_options` and
`flyx_request`, and keywords of `flyx.Engine` and the `flyx.Session` methods.

| Workload | The first output weighs | The queue's wait |
|---|---|---|
| `chat`: a person reading the stream | 10 (`plan::kChatFirstOutputWeight`) | counts |
| `agent`: a program that takes the whole reply (a coding agent's step, a tool call) | 0 | counts |
| `batch`: work run for its throughput | 0 | does not count |
| `auto`, the default: each request as it is read | a streamed reply as `chat`, one returned whole as `agent` | counts |

`plan::reply_objective` takes the first of these that is given: the request's weight, the request's workload, the
load's weight, the load's workload; with none, `auto`. A weight is a number from 0 to 1e6
(`plan::valid_first_output_weight`). The queue's wait is left out only where the workload in force, the request's or
else the load's, is `batch`: a weight given beside a workload replaces the workload's weight and nothing else.

The chat weight is finite so that no choice gives up a reply's whole time without bound for its first output: a stream
slowed below its reader's pace makes them wait again.

A request carries two facts to the engine: its own choice, which the server reads from the two fields and the C API
from `flyx_request`'s, and whether its reply is streamed to its reader (`GenerateRequest::workload`, `streams`).
`plan::reply_objective` holds them against the load's `EngineOptions::workload`, once a request: by the scheduler as it
is submitted, for its wait in the queue, its admission and its reply alike, and by `Engine::reply_objective` for a
reply generated without a scheduler (`flyx run`, `chat`, `bench`, the C API). A request of the command line carries no
choice and is read as a stream: `flyx run` and `chat` hand each token on as it comes, and `flyx bench` measures such a
reply. One of `flyx_generate` is read as a stream unless its `whole_reply` says the caller takes it whole, as the
Python binding says for a call with neither `on_text` nor `on_event`. How a score or an activation capture is read does
not matter: it shows no output (`GenerateRequest::shows_output`). The load says its choice in its log
(`flyx-server: workload ...`, and `-v` on the command line), `flyx bench --json` records it as `workload` and
`first_output_weight` (`plan::reported_objective`), `GET /v1/telemetry` reports it so in `model`, and `flyx monitor`
shows it where its line has room.

A load's setup is chosen before it serves a reply, and the objective does not weigh it: `--auto` chooses the K/V
caches' format, reads through a copy, draft trees, the drafters loaded and how prompt passes round their attention's
inputs by their measured loss, the context each setup holds and quotes of its decode rounds, and keeps the setup for
the load ([automatic settings](../models.md#automatic-settings---auto)). No quote prices a prompt pass or the queue,
the time a first output waits for, so the load's workload and weight leave that choice as it is, and what the load
measures of its replies comes after it. The load's choices after that, beginning with the room sessions keep for
prompt passes, are weighed by the objective.

## The planner decides

`plan::UnifiedPlanner` makes the run-time choices among the layouts it solves, and holds what those choices go by. Its
solves (`solve_decode_layout`, `plan`) say which ways of running exist on this machine and what each costs. Its choices
pick among what the solves prepared and what the callers quote, by those prices: the layouts a load decodes in and when
decoding moves between them (`prepare_load_layouts`, `price_published_layouts`, `weigh_decode_layouts`), the experts
moved within a reply (`heat_check_due`, `check_heat_rebalance`), the prompt pass every session keeps room for
(`bound_pass_room`), the K/V positions `--auto` keeps exact (`exact_kv_positions`), the rounds a reply keeps in flight
(`in_flight_limit`), the batches several sessions' rounds go out in and the host's steps beside them (`plan_batches`,
`host_steps_beside_rounds`), the conversations at rest that leave the device for a request (`idle_states_to_park`).
Those of a load, a heat check or a decode home solve again where an option is not solved yet or a measurement
departs from what the solves assumed (the sessions decoding together, the heat). Generations and the scheduler hand it
what they measured (`reply_begun`, `round_read`, `generation_decoded`, `note_first_shown`, `request_admitted`,
`sessions_decoding`, `requests_queued`, `note_host_turn`, `note_read_late`). The engine carries a choice out: it
publishes the layout, installs the round prices the choice names and writes the log lines from the numbers it returns.
What every round asks, the round a work batch is stamped with (`decode_round`), the rounds in flight, the batches, the
host's steps and whether the layouts are to be weighed (`weighing_due`) or a heat check is due (`heat_check_due`),
solves nothing and takes no lock.

The speculation's choices by tokens a millisecond are pure functions beside the planner (`plan::FastestRound`,
`fastest_lookup`, `lookup_pays`, `wider_paid`, `wide_lookups_lose`), over the rounds `core/speculation` quotes, and so
is the round a reply runs before its first output (`plan::first_output_round`, [rounds in flight](#rounds-in-flight)).

## The workload

A decode layout is solved for what the replies are made of (`plan::Workload`): for each class of replies the drafts a
round of it verifies, and the sessions decoding together. The classes are the kinds of rounds that decode replies
(`plan::ReplyClass`): a drafter's, plain decoding's of one row, and those that verify drafts looked up in the text. A
load starts from the same workload whatever its `--workload` (`plan::workload_prior`): one session; the drafted round
the one the load expects of its drafters; a lookup of the most drafts a launch of `FLYX_MAX_ROWS` rows holds. A load
without a drafter has no drafted replies, one that looks nothing up no lookups. The sessions are then measured as the
scheduler runs them ([dense weights off the GPU](#dense-weights-off-the-gpu): several sessions' rounds in a launch). The
planner prepares the decode layouts for the workload (`UnifiedPlanner::prepare_decode_layouts`): for every class the
load decodes the one solved for its round (`plan::class_round`), so that the layout each kind of round is fastest in is
there to decode in. A load whose every round drafts (`--width N`) has no plain rounds, so no layout for them. One whose
replies another serves as well or better (`plan::holds_all_of`) is left out. The round of the layout decoding is in
(`plan::DecodeLayoutRound`) stamps every work batch with its class's draft share and its drafts, and every runtime
snapshot with its sessions.

A decode layout has the whole decode budget. A prompt pass on a layout of its own runs beside the decode layout's
weights in the shared pool: those whose room its low zone (what it streams, computes and carries) needs leave the device
before its first step and are copied back after the reply's first output.

What the run-time choices assume of the replies is one prior for every load (`plan::kPriorDecodeRounds`, the decode
rounds one takes; `plan::kPriorTokensUntilShown`, the tokens it has given when its first output is shown;
`plan::kPriorPassTokens`, the tokens decoded for each wide prompt pass). The first two give way to what the load
measures of its replies (`plan::reply_estimates`: their mean tokens, rounds, tokens until the first output is shown and
first-output weight). No solve reads them.

The layouts are prepared at load, and again only where the sessions decoding together change. What the replies' text is
decides which of the prepared layouts decoding is in ([drafter weights](#drafter-weights)), not what they are solved
for. Every load starts from the prior, each setup `--auto` opens too: what a load measures ends with that load. The room
every session keeps for a prompt pass on the bound layout (`UnifiedPlanner::bound_pass_room`) sizes the sessions, so it
is chosen at load by the load's own first-output weight (0 where neither a workload nor a weight is named) and follows
no measurement.

## Rounds in flight

A reply launches its next round while one is in flight only where the objective prices that below launching it once the
one ahead is read (`plan::in_flight_choice`, asked through `UnifiedPlanner::in_flight_limit` once a launch and once a
read). The rounds are priced by what `core/speculation` expects of them (`RoundChooser::quote_behind`), and four things
are weighed:

* The host's turn, the time from a read to the next launch, which the round behind hides: up to the round's own time.
* The read of the round ahead, which a launch may hold back: on a dense ring the launch keeps pace with the device's
  progress through the round ahead ([what a dense object holds](#what-a-dense-object-holds)). It counts by the chance
  that the round ahead shows the reply's first output, at the first output's weight.
* A lookup round, which drafts from the tokens read and so goes out with none in flight. Where the read ahead would
  find one due and it gives its tokens faster, the round behind puts it off and hides no turn.
* The reply's end: a round launched behind the reply's last one is read for nothing.

With several sessions in step, a round one of them holds back holds back the others' too, by the host's turn: what a
millisecond of theirs costs is weighed with it (`Generation::set_in_step`). A tie launches nothing. A reply whose every
round's first token is masked keeps one round in flight, whatever the prices.

The turn and the share of a round by which its launch holds the read ahead back are measured as the rounds run, for each
class of the layout decoding is in, the share also with and without a dense ring and a drafter's round
(`UnifiedPlanner::note_host_turn`, `note_read_late`), and forgotten when the load's layouts are chosen again. Until they
are, a launch behind on a dense ring is taken to hold the read a whole round (`plan::kRingLateShare`), any other not at
all, and with no turn timed nothing is hidden, so a load's first two rounds go out one at a time. How often a read finds
a lookup round due is counted over the engine's replies, the read of a reply's first round apart from the later ones.
For a new match later in the reply the planner keeps the lengths of earlier matches in this reply. At each width it
prices them again with the latest acceptance estimates, counting one shortest global match as a prior. The first read,
a probe and a continuing copy still use the yield of a long copy. Once the proposal is in hand its actual match length
sets the expectation. A match that runs into an end token of the source turn counts only the drafts before it and
the verifier's own token. A wider round can still win on the value of that prefix. The next round's forecast
counts what remains of the source if this copy continues. An unrelated match has its own full estimate.
Both verification and the comparison against a model round stop learning about the copy at that boundary.

A launch can hold the host past the end of the round ahead. The reader can then see a long interval followed by
a short one. For a queued round the clock uses the time between the two results' publication on the backend,
at most the wall time since launch. A launch on an idle device uses the wall time to a timely read. If already
done when first observable, as on a synchronous backend, it uses that observation before the host takes its
turn or launches more work. A delayed read without a known start on the backend clock or a timely observation
gives no price. The trace still reports each actual read interval.

A repeated passage can help the model drafter too. When a model round runs where lookup had a new match, the
planner observes what that plan gave at the same position. An adaptive stop counts what it gave, up to the width
quoted for that launch plus one token. The planner uses the mean for that plan across replies, counting
the model's ordinary estimate once when comparing the two rounds there. Before a later read could reveal a new
match it counts one full model round instead. Waiting for every possible match could otherwise leave the model
with no observations there. Each lookup or shadow observation ages the samples even if the model did not draft. Verified
continuations keep their own probes and use the controller's ordinary estimate. A losing probe can
give way to a wider one as the verified copy grows. A missing time pauses these probes until a solo
round gives a reading. Where the load used equations, a chain verifying as many rows as the narrowest
lookup can lower the lookup prices in proportion. Only a device time counts. The first lookup
measurement fixes the prior scale for all widths until the layout changes.

Before the first output the round launched with none in flight is chosen by the objective too
(`plan::first_output_round`): the expected time until a round shows that output, at its weight, against what the round
gives up in tokens a millisecond, the host's turn after each round counted in both. At weight 0 it is the fastest round
a token. None of this changes a token: a round
behind another verifies the same sequence, whichever round it is.

How far off the first output is, both choices, and the layout move that waits for it, take from one estimate
(`plan::tokens_to_show`): what is left of the tokens the load's replies had given when theirs was shown
(`plan::reply_estimates`), but always more than the reply has given itself. It is no more than a scale: a round that
gives `g` tokens where `n` are taken to be left shows the output with chance `g / (n + g)`, and surely with the reply's
last token (`plan::FirstOutputWait::shown_by`). So a reply that shows nothing for long, a tool call shown whole at its
end, soon runs the fastest rounds, whatever the load's other replies do. It gets a second one in flight once the chance
that the round ahead shows the output, times what the launch holds its read back, is worth less than the host's turn: at
once where a launch holds no read back, and on a dense ring the later the shorter the turn is beside a round.

## Output-head memory

The unified CUDA loader keeps the output projection in its planned layout. It creates no extra W12
or certified FP8 head copies. The legacy Speed Copies policy is retired. Capacity checks use the
available memory without crediting `flyx_memory_info::speed` or `trimmable`. Production CUDA leaves
the optional `trim` callback null. The shared KV pools still reclaim idle pages independently.

The head and the dense layers compete for the device's room by the time a round saves for each byte held there. Off the
device the head is read in place on every round. A dense layer whose MLP the CPU may run costs what that path costs, not
its read over the link, so where layers' MLPs run on the CPU the head stays on the device ahead of them.
The CPU reads those weights beside the ring's copies of other layers, so its rate is at most what the machine's DDR
envelope (`runtime/offload/ddr_envelope.h`) shows the CPU reading beside the GPU's reads.

## Drafter weights

A drafter's weights are worth their room by the rounds that read them. The parts its context step reads
(`WeightBlock::read_by_context`: DFlash2's shared weights, an MTP's context part) are read by every decode round, a
plain or a lookup round too. The parts its draft step alone reads are read by the rounds that draft: each step of a
sequential drafter, one pass of a block drafter (`WorkBatch::draft_steps`), in the share of rounds that draft
(`WorkBatch::draft_share`). A sparse part (DFlash2's selector codebooks) is worth what its uses say a round of drafts
reads of it. An MTP's own routed experts (`drafters::mtp_routed_experts`: an expert layer past the target's, which
only its draft round reads) are held as a layer's are, hottest per byte first, and save what a layer's would in the
rounds that draft alone (`DecodeStep::draft_share`), at the top_k its MoE node names (`plan::tree_routed_top_k`). Each
draft step is a MoE call of its own: the round priors price what one step touches of them where they are held, as a
layer's groups are priced (pinned ones read in place, a pageable group copied whole in a step that hits it), once for
each draft of the round (`DrafterReadPrice::experts_ms`).

A block drafter's context step (DFlash2's, DSpine's) reads a row's taps alone (`WeightBlock::context_may_wait`). Where
the backend keeps a sequence's taps (`flyx_backend_abilities::context_kept_rows`; CUDA: four of the widest rounds,
`flyx_seq::KeptTaps`), a round of the sequence keeps its rows' taps in place of the step, and the next round that
drafts from the block runs the step on every kept row before it drafts. A round whose rows would overrun the rows
kept, a prompt pass, a checkpoint and a round of several sequences run it on the kept rows first, then their own step
on their rows. The drafter's K and V rows are the bits the step writes a round at a time (`kept_taps_like_each_round`).
Its context part is then read by the rounds that draft and once in `context_read_rows` rows of the others
(`WorkBatch::context_read_rows`; CUDA: 16, the step run on the kept rows 16 at a time): a plain round reads a
sixteenth of it, a lookup round of 15 drafts all of it, and neither reads the drafter's other parts.

Where the device holds the model and its drafters, one decode layout serves every round. Where it cannot, the layouts of
the three kinds of rounds ([the workload](#the-workload)) differ. With the draft parts held (share 1), solved for the
round the workload states for the replies a drafter drafts (`plan::class_round`), the model's layers or experts give up
the room, and every round, a plain one too, reads them from host memory. With the draft parts in host memory (share 0) a
drafted round reads its drafter's parts in place, and more of the model stays on the device: solved for plain decoding's
one row, the layers left over may run their MLPs on the CPU, which costs a row little and sixteen rows much ([dense
weights off the GPU](#dense-weights-off-the-gpu)); solved for the lookups' drafts (at most 15,
`plan::workload_prior`), whose rows the context part is read for once a round, they are read over the link. Where a
layout keeps on the device all another keeps there and captures its rounds' graphs alike (`plan::holds_all_of`), as the
held one does where the device has room for the drafters' parts, it serves every round as well or better and the other
is left out. Of two alike the first stays, in the order drafted, plain, lookup.

Which is fastest depends on the text: a chat reply accepts a few drafts a round, code continued or a passage copied
accepts many. Each layout is rated by the tokens a millisecond it would decode what was decoded (`plan::layout_rate`,
`plan::mixed_rate`): its rounds priced on that placement (`plan::price_drafter_reads` beside
`plan::price_decode_round`), the rounds the sessions ran at its prices of them (lookup rounds by width, the others by
round plan: what a round's drafts kept is in the tokens it gave; one that stopped with none of its drafter's block
verified at the target's one row and the block, not at the plan's rows); before anything is decoded, its best round's
rate, a chain's tokens by the acceptance the engine's sessions saw (`SpecController::layout_tokens`). The rounds the
sessions ran cost a layout no more than its best round would take for their tokens: its chooser takes that round, so a
chat decoded by plain rounds where the drafter reads host memory rates the held layout at its drafted rounds, not at
those plain ones, and a chat drafted in the held layout rates the plain one at its plain rounds. Before the load
publishes one, each is priced on the layers its solve gave the [expert cache](#decode-expert-cache)
(`UnifiedPlan::expert_cache_layers`); once it publishes one, all are priced again on the layers whose caches went live,
so what they differ by is where the weights are and what runs them. A summary copied from its document is mostly lookup
rounds of many drafts and drafted rounds that keep nearly all of theirs, which a layout that keeps more of the target on
the device runs faster (Muse Glimmer 1.5 30B Q4_K with DFlash2 on an RTX 5090 kept to 15.1 GB: a round of 15 lookup
drafts 32 ms with the drafter's weights in host memory, 43 ms with them held). A chat reply is fastest by the drafter
where the device holds its weights and enough of the model, and by plain rounds in their own layout where it does not,
so that decoding whose drafts give little has the layout it would have without a drafter. A reply whose text differs
from the last one's decodes in that one's layout until a move pays.

The planner prepares them (`UnifiedPlanner::prepare_decode_layouts`: the others solved at the same context, all priced,
each with its moves to the others) where the load decides where the weights go and again once they lie there (the
backend says which dense layers its CPU runs only of weights it holds: `read_backend_facts`); decoding starts in
the one whose best round gives the most tokens a millisecond by the acceptance a session starts from
(`plan::start_layout`, the first of equals), and the load keeps the others reachable: every weight any of them leaves
off the device gets its host copy, pinned where one reads it in place. `--auto` compares its setups by the round the
load expects of its replies, a drafter's where it drafts, whichever layout decoding starts in. In the layouts with the
drafter's weights in host memory the sessions still try their drafters (`SpecController::kRetryShare`), so their
acceptance keeps being measured.

When session or graph memory displaces weights, the planner solves the placements again. It keeps the freshly
solved layout of the previous class if still available and within the usual move margin of the fastest. A small
change in the estimates alone would otherwise switch classes on the way back from a prompt.

Two layouts can decode equally fast yet leave different room for a prompt. For the last 64 replies the planner
keeps the widths of single, uncut prompt passes (`plan::LayoutPrompts`). While a width is still requested it
retains each layout's latest quote for it, including a pass on the bound layout. It compares only equal numbers
of new rows, pricing each layout at the same mix of first-output weights. Moving in and copies exposed
during the pass precede the first output. The return has extra weight only if the first token has not yet been
shown. Shared, replayed, manual and split passes give no comparison. A new set of placements starts fresh.

Only the extra cost over the cheapest layout counts, spread over a mean reply's tokens when comparing past
work and pricing trials. The tokens still to come in this reply pay only for decode. Round timings and the
costs the drafter learns never include prompt transfers.

A move to another layout solves it, copies weights, maps device memory for them and captures every round's graph again
(`plan::layout_move_ms`, and the load's own decode solve for the solve). At a session's decode home
(`Generation::ensure_decode_home`), whatever decodes beside it, the planner (`UnifiedPlanner::weigh_decode_layouts`)
adds the time what was decoded since it last looked (`plan::DecodedMix`) lost in the current layout against each other
(`plan::LayoutRental`, one for each), the layouts rated for the rounds of about the last 16384, so that texts that turn
with every reply do not keep decoding in the layout of the text before; it moves once the loss against one, with what
the generation about to decode would lose (`plan::tokens_ahead`: the mean of the load's replies, within the request's
budget; none for a prompt only prepared or scored), reaches the cost of the move there, to the one that gains most of
several, and forgets the loss against one when the current layout leads it again. Time lost against one layout pays for
no move to another: text that turns from plain to copied and back moves decoding only where one kind has paid. A move
holds up whoever waits, so when it is made is weighed too (`plan::move_timing`). The requests queued and the generations
beside the reply lose the move's time as it does, and gain by the faster layout as it does. Before the reply's first
output is shown it delays that output, at the reply's `first_output_weight`; made once the output is shown, it costs the
reply its whole time alone, and the tokens until then are decoded where the reply is. The planner takes the cheaper:
with a first output that weighs nothing the move is made at the decode home, and with a person reading the stream it
waits for the first output unless the tokens until that output would lose more than the wait is worth (a long reasoning
no one is shown). A move that waits enters nothing and loses no measurement; the planner has it weighed again at a
decode home of its own once the first output is shown (`UnifiedPlanner::weighing_due`), and leaves the move to the next
reply where it ends before that. The wait is a rental too: once decoding has lost, since the move first waited, what
waiting saves, a move that pays at that output's weight waits no more (`LayoutRental::leave`), so replies that end with
their first output, a tool call shown whole, do not keep it waiting without end. Like renting skis before buying:
weighed after every token, this would spend at most twice what the better of never moving and moving at once would have
spent, however long the other layout leads; weighed only where a move can happen, the tokens until the next weighing are
lost or saved whole, so each weighing counts them, and keeps that bound as far as their count holds.

The layouts are rated at their prices, corrected by what rounds took (`plan::LayoutTimes`). Every round read is told the
planner (`UnifiedPlanner::round_read`), with its own time on the device where the host knows it: from its launch, or from
the end of the job launched before it where that is later, to its own end (`exec::DeviceClock`, one for the engine).
A prompt pass on a different session can run concurrently even with rounds launched before it. The clock tracks each
session's outstanding pass from the start of the backend call until the host observes completion. A round whose
measured interval overlaps a pass has no time of its own. A round queued behind a pass can still be timed from the
pass's observed end. A graph capture can run part of the round during the launch. Its remaining time cannot price
the round, but its observed end can still mark the start of the next one. The host finds a job done late where
something held it since it last watched the device: a prompt planned or launched, a layout published, a request admitted,
a graph captured. Only a launch immediately behind the round in device order counts as watching that round
(`DeviceClock::kept_pace`). A launch after an intervening pass can spend time waiting for the pass too.
A round for which that doubt, about its start and its end, is more than half of its time, or behind a job not found done,
is not timed; it counts for what decoding does, and neither pays for a trial nor ends one. The planner keeps for each
prepared layout the rounds timed in it, by the sessions then decoding and by the kind of round (`plan::TimedKind`: one of
a reply's first 16 tokens, whose rounds read back what its prompt's passes displaced, or a later one), those among about
the last 16384 timed in any layout. The prices miss what the planner does not model, and much of that is the machine's,
the count of sessions' or the kind of round's, alike in every layout. Comparing each candidate with the current layout
can lead to a cycle when different pairs have timed different rounds. The planner uses one reference for all candidates.
For each pair it sums the smaller of their two priced times for each kind and session count they both timed. The layout
with the largest sum across its pairs is the reference. If no pair shares a round, the first layout with measurements
sets the scale without adding samples to the others. Each layout's prices are multiplied by the reference's timing
error factor and by its own error relative to the reference on shared rounds. The planner scales all rates together
to match the entered layout's measured rate before pricing a move. Each kind of round has its own two factors, by the
rounds behind them: 32 more of the kind count as if they had been as far off as the rounds of both kinds together, so
that one slow round does not say what its kind costs. Where the layouts share none the prices alone compare them, so a
slow or cold reply moves nothing. A lead of less than 3% (`plan::kUntriedLead`) is not told from none, and
moves nothing either. The rounds are kept as they were read and priced when a layout is rated, so where decoding moves
to the layouts of another count of sessions, at other prices, what is known of a class of layout goes over to the one
prepared for the new count, with what was paid for its next trial. Those layouts are priced when decoding moves, in the
terms of the prices installed (`plan::in_terms_of`): each round by what the entered layout's own was priced over what it
would be now, so that the costs learned beside the installed prices still hold.

Prices can rank two layouts wrongly, and so can times taken while the text changed. A trial needs a way back. A
layout can borrow room for weights from the kinds of graphs it does not use. Trying another layout that captures
those graphs can put the room in the driver's hands for the rest of the load. The planner skips a trial if the room
left would no longer cover the loan of the layout it would return to. At each decode home the planner checks both
the graph room left and the device budget for the layouts it compares. Session arenas and K/V can displace weights
even from a layout that borrowed nothing. If a placement no longer fits, the planner solves and prices the layouts
again, keeping the recent mix of rounds and sessions. Times and trial credit for the old set no longer apply.
A move earned by a layout's rate needs no way back.

The planner sets aside 3% of timed decoding outside trials to learn about other layouts. Each trial competes for
the same time. Starting one spends the credit for all of them, including layouts absent at the current session
count. A trial pays for the moves there and back and the time lost over 64 rounds or two replies, whichever gives
more tokens. Installing each set of prices resets what the chooser learned. For each direction the planner also
reserves the cost of repeating recent speculative work for up to 32 rounds or one average reply, whichever ends
first. A trial can span requests, so a short remaining token budget does not reduce its price. The reserve is
capped at the price of decoding the same text using the layout's best available choices.
Only the original layout gets credit for the return move. Comparing an untried layout's
raw price with the time taken here would make the trial look free apart from the moves when both prices are optimistic.
Instead the planner takes the relative slowdown from the two rates. For a layout with no timings it applies that
slowdown to the lesser of the measured and priced times here, so an unexpectedly slow layout does not hold up its
own replacement. The first 32 rounds in a layout entered capture graphs and are left out. Once
32 more are timed decoding stays or moves back by the rates, the way back being paid. While the layouts still fit,
no move interrupts a trial, and no long reply holds one open: a home of its own is due within a reply once those
32 can have been read, whoever read them
(`UnifiedPlanner::weighing_due`); while what holds the host leaves none of its rounds timed they take less than about
twice that, and the trial goes on. A way back that waits for a reply's first output is weighed again every 32 rounds, so
that the wait ends once it has lost what it saves, however long the reply shows nothing. Each visit to a layout that
timed 32 rounds leaves less to know of it, so the n-th trial earns credit at 1/n² of the initial rate. Trials cost at most about 3%
of the time by the prices, ever less of a longer load, and a layout that is or becomes the faster one is found however
wrong the prices are, in the time its trial takes to pay, which a load of a few replies does not reach. Where texts
differ in which layout is the faster and each lasts for thousands of rounds, decoding stays in the last one's layout
until a trial shows the turn, and such a load can lose several per cent of its time against the best one layout. `-v`
logs a trial as one, and each layout's rate beside the one its prices alone give.

A move names the new layout's round prices, which the engine installs, so the chooser and the scheduler's batches start
from that layout's costs. Its publish queues every copy before it repacks the MLPs the CPU takes on
(`DenseCpuMlpRuntime::sync_layer`), so the copy engines run beside the repacks, and the move's price takes the longer of
the two (the repacks after the CPU's bounce of the pageable copies).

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

The default is `expert_path=auto`. Use `expert_path=mapped` to run experts on the GPU
or `expert_path=hybrid` to request CPU work for eligible pinned groups. Each layer's capabilities
determine which projections the CPU can run.

On NemoChonk's latent experts, `expert_path=exact` resolves to `mapped`.
The CPU can handle individual [decode cache misses](#decode-expert-cache) only for squared ReLU experts
with packed MXFP4 weights and 8-bit inputs. For other latent experts, requesting hybrid execution fails at load
and names the block. Use a prefill plan to control placement. See [backend options](../server.md).

MXFP4 experts with 8-bit inputs use the same layout on the host, in device memory and in the
decode cache. Every 32 weights take 16 bytes of codes and one E8M0 exponent byte in separate planes.
A cache fill copies both planes directly. For example, an up and a down projection between 768 and
4,096 channels together take 3,342,336 bytes before any alignment between planes.

**Paged CPU work.** The model owns one `CpuExecution` and shares its workers across sessions.
Each session owns its mapped mailbox for inputs, jobs, results and completion tickets. Its host
budget includes the mailbox before the first CPU plan. KV pages hold token history independently.
For mixed placements, the CPU can take eligible pinned groups while the GPU processes resident
groups and groups staged from pageable RAM. Only the GPU address table receives staging pointers.
A session unregisters its mailbox before freeing its buffers.

**Experts held as bf16 rows** (a `BF16` or `F32` file's, or any block type but NVFP4 with `blocks=bf16`; SwiGLU,
SiTU or GELU, no biases, no latent experts) are computed on the CPU by a kernel of their own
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

`paged_pass_gather_layer` governs the ring, `moe_layer` and the `FLYX_COLD_CAP_PASS_GATHER` flag in
`cold_layer_caps`. The planner prices gathered bytes at the mapped rate. For in-place expert reads,
including layers with adapters, it uses the lower of that rate and the prompt kernel's measured rate.
At load, `expert_pass_read_rate` times a 32-row down projection over mapped host pages and caches the
result on disk per kernel. The backend reports it in `flyx_plan_facts::pass_read_measured`.

The walk uses `pass_expert_read_bytes_per_ms` in `HardwareSpeeds` and `PrefillStepSpeeds`. Other in-place
reads use the mapped rate. Speed samples convert read time to bytes at that rate
(`mapped_equivalent_host_read_bytes`). Except for MXFP4, a pass reads or copies its experts once per
MoE slice (`kMoePrefillSliceRows`, `WeightBlock::read_in_place_bytes`).

A prompt layout streams the experts it keeps in pageable host memory through the arena: the transfer engine's threads
copy each group into a page-locked ring and the GPU's DMA takes it from there (`StageRing`). On a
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
So short replies and batched rounds, which the mid-decode heat check does not see (`UnifiedPlanner::heat_check_due`: a
reply decoding alone, after 96 tokens and then every two fifths of its tokens so far, 64 to 256, with no token limit or
64 tokens or more of it left; `UnifiedPlanner::check_heat_rebalance` reads no routes where every layer short of experts
has a live expert cache or every expert is on the device), keep a stale layout no longer than one move's worth of
rounds. The mid-decode check still moves experts within a reply where its own price says the move pays: the move's
copies at the measured rates, plus what the publishes of the moves before it cost past their copies
(`exec::PublishOverhead`, the engine's, so a reply's first move is priced on the replies before it: a publish that
unmaps and maps granules costs seconds on a large model where its copies cost a fraction of one). The layers the layout
gives the decode expert cache pay no rent (their rounds bring in the experts they route to), in the rent and in the
layout's own choice alike. A longer prompt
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

When a short prompt needs to trim a layout to fit its workspace, the planner also tries reading the looked-up
embedding rows from a known pinned mirror in place of displacing layers. It keeps the same pass width and
compares the full quotes, including repacking the pool and restoring the table for decode. A table read in
full by a tied head, a pageable copy or a weight without a known mirror gives no such choice.

Experts the decode layout keeps in pageable host memory have a placeholder in their group tables between rounds, and
a pass on the layout stages them as the rounds do (`paged::stage_pageable_decode_experts`, from `MoeRun`): the
router's ids come back to the host, the groups the rows route to are copied into the decode layout's pageable stage,
and the group table points at them; every GEMM of the layer, and the pass gather's copies of its pinned experts, read
through that table after the copy. The planner takes the bound layout for such a prompt where that costs less than
the prompt's own layout (`plan::price_bound_pass_stage`): the routed groups' expected bytes (a group is routed by one
of the rows' pairs with probability `1 - (1 - share)^(rows × top_k)`, as a round's stage prices it, its share from the
expert heat, the prior or an even share) at the pageable copy rate, plus a wait for each layer's router (two
launches), against every pageable group streamed by the prompt's own layout and its two publishes at what a publish
has cost past its copies (`exec::PublishOverhead`). It takes it only where the stage the layout was priced with holds
the groups a pass of those rows can route to: the stage is priced for rounds of the widest of the round rows and the
rows every session keeps room for (`WorkBatch::bound_pass_rows`, the width the load keeps:
`Engine::keep_bound_pass_rows`, so every decode layout from the load's on is priced for such a pass), and the stage a
bound pass grows to stays inside what the plan was admitted with. That stage is device memory the decode layout's
resident experts, and the decode expert cache's slots, do not get: a stage for `bound_rows × top_k` pairs in place of
`round_rows × top_k`, charged in the plan's device need (`walk_device_need`) like the rounds' own. Every expert GEMM
reads the group tables, so a staged expert is found whatever kernel the pass runs; a pass that reaches pageable experts
it has no stage for fails rather than read the placeholders.

The room is the session's own: every sequence keeps it in its memory, counted in its bytes
(`flyx_seq_layout::bound_pass_rows`), and `seq_limits` reports its rows as `bound_rows`. It is the workspace of
a pass of those rows, the most any op of the pass carves (`prefill_pass_workspace_bytes`: the layers', a DFlash or
DSpark drafter's context with its tap stage, and the head's last row), and where the pass is wider than the shared
prefill buffers (`pass_cap`) its row buffers too, laid out as a temporary plan's of one pass with the pass rings its
window caches take (`flyx_seq::bound_bufs`). A pass that wide runs the bound plan (`flyx_program::bound`, lowered once,
`Plans::bound`), which allocates no buffers of its own and runs each pass in its sequence's. Without the room the pass
would map its workspace from the pool, outside what the decode layout and the sequences report.

The planner chooses the rows at load, once the decode layout is solved (`UnifiedPlanner::bound_pass_room`; the engine
reads the sessions' sizes, builds the requests and times the solves it hands back). For each width from two rounds' rows
(32), doubling, up to one pass of the load (the backend's widest, the context, a hosted ring's bound), it quotes what
the room costs and what it saves: its bytes on the device for the full-context sessions the load holds without it or the
sessions that may decode together (`--sessions`, two where that is automatic: `plan::kAutomaticDecodeSessions`),
whichever are more (`seq_size` with and without it); the decode layout
solved again with that much less device memory and with its pageable stage sized for passes of those rows
(`WorkBatch::bound_pass_rows`), whose decoded token is what the room costs decoding; and what one pass of those rows
saves on that layout (`plan::bound_pass_saving_ms`): the prompt's own layout streams every pageable group and publishes
twice where the pass stages the groups its rows route to
(`plan::price_bound_pass_stage`; with no pageable groups, the two publishes), a publish at what one has cost past its
copies (`exec::PublishOverhead`; before any has run, half the median of three solves of the prompt's own layout under
the whole budget and the decode layout it returns to, each from nothing, timed at load on a planner of its own
(`plan::publish_from_solves_ms`), and the granules that layout's walk needs past the decode layout's, which its publish
maps and the publish back unmaps: `plan::own_layout_vmm_ms`), the weights the publish back moves into the decode
layout, as the planner prices that layout's move to decode (`UnifiedPlan::move_to_decode_ms`, `plan::OwnLayoutExtras`;
its move in is priced from the weights bound at the time, which the load has not bound yet), and the round graphs the
publish back drops, which the pass keeps (`plan::kLayoutGraphRecaptureMs`, 25 ms, as a swap of experts is priced). It
keeps the
widest width whose pass saves more, by [the objective](#the-objective), than the room adds to a decoded token over a
conversation's tokens (`plan::kPriorPassTokens`, 1,024: the conversation's first prompt is the wide one, its later
prompts read the replies back, and four replies of 256 tokens follow it; `plan::choose_bound_pass_rows`); none where no
width does. Of what a pass saves, the publish back, the graphs it drops, its move and its unmapping come after the
reply's first token (`plan::after_first_token_ms`) and weigh 1; the rest holds that token up and weighs
`1 + first_output_weight`, at the load's weight. Plain decoding's token is the round the solve prices. A drafter's
rounds run at the width the speculation chooser picks and give more than a token each, where the solve prices one round
at the expected width (its verify rows and draft steps): a token is the layout's round plans priced as the chooser
starts from them (`plan::price_layout_rounds`, the drafters' reads where the layout keeps them), each over the tokens
the acceptance a session starts from expects of it, the round giving the most tokens a millisecond
(`plan::decoded_token_price`). The width chosen so is then priced at the end of the served context, where the K/V has
taken the bytes the layout leaves unused at the start, that outside the manifest too (the MTP layer's,
`flyx_seq_size::demand_device`; `plan::settle_bound_pass_rows`): the decoded token costs the more of the two positions,
and a room that narrows the passes of a prompt that fills the context (`plan::narrower_prompt_passes`) is not kept; the
next width that pays is priced the same way. That prompt's last 262,144 tokens are solved, in a bounded number of walks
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
The pass is priced as any prompt on the bound layout, the publish on its side (`plan::price_bound_pass_stage`). Where
the walk does not fit the budgets, or the prompt would not take the bound layout, it solves and publishes its own
layout. A session the layout serves already, whose walk the planner last replaced, is walked again the same way: its
own walk is bound, so nothing is published. On Flash, a server forced to a new session for each conversation (the chat
set, a 1K prompt of another session before each), the join publishes in 0.45 to 0.52 s (no weight moved; most of it
releases idle pool granules), the 35- and 40-row prompts take 1.0 to 1.1 s and their first text arrives in 1.5 to
1.6 s; a first prompt that publishes its own layout takes 11 to 13 s there (an 8 s publish moving the experts the 1K
prompt displaced, then the decode layout again).

### Decode expert cache

Where a decode layout leaves some experts in pinned host memory, the experts it keeps on the device are a cache the
layers share. When a round routes to a cold expert, the cache can replace a resident of any layer in its pool,
including a drafter the round does not run. The layer's GEMMs read it from the device. The output is that
of full residency bit for bit, since every expert's bytes are its own
wherever they lie. The cache needs no separate pool for resident weights. Its slots are the bytes the plan gave the resident
experts, and an expert that leaves the device with no copy in host memory takes the place there of the one that came in:
every expert needs one home, on the device or in host memory. So the device budget, the host budget and the prompt
passes see what they see without it.

**Returning from prefill.** The decode solve permits demand fills for partially resident cache layers whose
slots retain pinned host copies. The allocator passes those keys on a return from prefill. CUDA accounts for completed
tail transfers and valid pool contents. If a slot lost its contents and the layer can still read the entire expert
from pinned memory, the slot can start vacant. The router fills vacancies before replacing a live expert. A vacant
slot has no outgoing bytes and the host keeps its copy. All other residents still have to be populated.

The bound pool retains the assignments of vacant slots so another plan can reuse the same addresses. Only experts
physically present count as already paid for. The planner still budgets the whole pool and prices the missing
bytes conservatively, since later routes may fill every slot. At the next cache sync a move into a vacancy adds
the slot's bytes to the physical residents, including a fill with no name change.

**Which layers.** A layer takes the cache when each of its experts is an object of its own and all are of one size, when
the GPU reads every expert it keeps off the device in place in pinned memory, and when no adapter is on its experts. The
layers whose experts take the same bytes share one cache, of up to 22,528 experts (`kExpertCacheSlots`: the plan holds
an age for each slot in one block's shared memory, of which every GPU gives 96 KB); past that, the layers start another.
Every GEMM of such a layer reads that table, a wide lookup round's too (`GroupedMoe::wide`), since no address an expert
had when the layout was bound is still its own. Other layers run as [routed experts](#routed-experts) do.

**A round.** After the router, `expert_cache_plan` (one block) looks the round's distinct experts up in the cache's
slots and fills vacancies first. It protects every slot used within the last round (this plan and those of fewer
plans ago than the cache has layers). Among the rest it evicts the expert with the greatest age in layer visits,
breaking ties by lower slot. An expert that has served a hit since admission ages at half speed for this comparison
(rounded up). This gives reused experts more time to serve another hit without pinning them across a change in text.
The cache keeps one byte per slot for reuse and clears it on replacement or reseeding. A round that
routes to more experts than there are slots therefore keeps what the other layers just used and reads the rest in host
memory, where last use alone would have every layer throw out what the next ones are about to read. A layer whose
routes move about so holds more experts than one whose routes keep to a few, and the split follows the text.

An empty slot can receive the incoming bytes directly. These moves come first, so only later moves need a place
in the cache's room, a few experts' bytes beside the slots. The layer's address table points at the incoming
bytes while each outgoing expert remains readable in its slot until the move settles. Three copy steps follow:

1. `expert_cache_in` brings the missing experts to the vacancies or the room, on a stream of its own, the gate and
   up planes of all of them first (an expert's object holds them ahead of its down planes).
2. `expert_cache_out`, after the layer's down GEMM and on a third stream, takes the experts that leave, where they have
   no host copy, to the host places the new ones came from. If every slot was vacant or had a host copy, the
   kernel still marks the moves complete for settlement but skips the walk over chunks and the host write fence.
3. `expert_cache_settle` copies the room's experts to their slots and changes the tables of every layer that got or
   gave one.

The pass batches visits separately for each cache. Before a visit, `ExpertMoves` reserves room for at most one
miss per routed pair, capped by the layer's expert count. This bound holds on every graph replay without reading
routes back from the GPU. If the next visit would exceed the room or revisit a layer, the pass joins the outstanding
copies and settles that cache first. This lets later layers reuse the room even when earlier ones missed often.
A visit wider than the room runs alone. The pass settles all remaining moves at its end.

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
norm), so that its copies run beside the layer's mixer too.

When a fused latent block splits cache misses with the CPU, the side rows can also start the expert computations.
The Q8 projection uses a second group of input rows so the mixer keeps its staged input. Between two layers'
writebacks, the eviction stream hands misses to the CPU and computes the GPU pairs in the round's separate
expert buffers. After the mixer and dense MLP the main stream joins those products, recovers
late CPU pairs and sums all pairs in their original order. If the second group does not fit, only routing and
copies run ahead. Neither path needs additional workspace.

With `expert_overlap=0`, and in a round of several sessions'
rows, the same launches run in line, each layer's settled at once. All are nodes of the round's captured graph, whose
addresses do not change; the room kept for the round graphs counts them, and the branches they add, for every MoE block
whose layer some layout may give the cache, whatever the bound layout leaves its cold experts to, also in a graph counted
before a layout gave its layer one (at load, say).

Experts past the slots or the room, and those of rounds of more than 1,024 (row, expert) pairs, are read from host
memory. A prompt pass moves no expert: it reads those in host memory there, or in the copies it gathers
([above](#prompt-passes-over-cold-experts)). Rounds of one session or of several at once, and prompt passes, follow one
another on the GPU while a cache is live.
**The CPU's part.** Single-session decode can hand up to 8 whole misses per layer visit to CPU workers
for latent MXFP4 experts with 8-bit inputs. Both projections must use `dp4a`. The limit is 16 rows and
256 (row, expert) pairs per visit. An active MTP step can split its own experts under the same rules.
The planner uses the drafter's route dimensions and the latent width of the transferred rows. A drafter
with a side input can start the split before attention. Otherwise, it waits for the attention result.
Prompt passes, batched rounds and `expert_overlap=0` skip the split.

`expert_cache_plan_split` ranks misses by increasing row count. For equal work, automatic splits
give the CPU the expert with fewer recorded decode routes first, leaving the more popular one eligible
for a cache fill. Ties, absent counts and fixed shares use the first route in the round.

- **Automatic.** The target's routed layers must share a supported shape. The planner uses measured CPU
  projection and GPU read rates, plus the shared bandwidth sample nearest the worker count. It enables the
  mailbox only if a row missing all its experts could benefit. Missing rates or workers keep work on the GPU.
  Estimated cache misses help compare layouts. They cannot tell how many experts the GPU copied or the
  CPU computed, so rounds that use this estimate do not update the planner's bandwidth regression.
  This also covers a running drafter's expert cache. A lookup runs no drafter. Uncached CPU handoffs
  also preclude a fit. Even a fixed assignment can leave the down projection on the GPU or fall back
  to it after a timeout. CPU expert bandwidth comes from the hardware probe. Per-visit timings still
  guide the split.
  The router prices prefixes of that order, including contention and handoff. For a prefix with one row
  per expert, the measured one-row rate already includes both projections and the activation. A prefix
  with a repeated expert also pays the arithmetic bound from the multi-row probe. The probes warm up
  their workers before timing and reuse the same workers for each pass.
  The starting split hides the handoff behind the actual fills at the GPU's solo rate. When every miss
  fits, the device also tries the lowest predicted completion time for both readers, even if the CPU
  would finish last. If the choices agree and there are at most eight misses, it can try one more
  single-row job. It times both choices from the split through the wait on the GPU clock.
  Each sequence keeps averages by row and miss count, restarting when either candidate changes.
  Above mailbox capacity, it groups visits by row count and both candidate job counts, so alternating
  splits with the same covered count keep independent timings. After four pairs, the device uses the faster
  split and rechecks a pair every 32 visits. A late or refused trial needs a successful probe before
  it can win again.
  If even the covered prefix times out or is refused, the sequence gives the CPU at least one fewer
  job for that row count, down to zero if necessary. This also applies when there is no larger trial.
  It retries after one completed visit, doubling the interval on repeated failures up to 32 visits.
  A successful retry restores the normal choice. A new pair replaces the old timings only when it
  supplies a sample. Unsent jobs, reduced visits and recovery attempts leave the old timings untouched.
  Only the job displacing the last fill records a deferral. With decode counts, this is
  the most frequently routed of the eligible single-row misses. After that first probe, the clock can
  keep choosing to defer its fill until another CPU visit would cost more in total than one copy.
  The next use then requests a slot.
- **Forced hybrid.** `expert_cache_cpu_share` sets the fraction of misses in thousandths (0 to 1000,
  default 500), rounded to the nearest expert. Setting the share alone disables automatic splitting.
  Zero keeps all misses on the GPU.

CPU jobs leave slots and their ages untouched. Workers read pinned weights and compute the up projection,
squared ReLU and down projection with the GPU's arithmetic. On refusal or timeout (`expert_hybrid_wait_us`),
the same graph recomputes those jobs on the GPU. Both paths restore the original pair order before summing
for bit-identical results. An outstanding visit blocks new handoffs until it completes or is refused.
With `-v`, each reply reports CPU jobs, late or refused jobs, copies and mean wait per layer visit.
It also separates timeout and refusal counts by visit and totals the wait for each outcome, including success.

While a worker reads a host expert, the cache leaves that layer's host addresses intact. Other layers
may continue to move experts. The graph budget includes the extra kernels until the split is counted.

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

**The plan.** Eligible layers share the fixed placement's byte budget. A new reply keeps resident
experts across layers. Only experts overwritten by prompt passes need copying again. Before packing, the
planner considers every qualifying layer. Once packed, `flyx_backend_api::expert_cache_layers` reports
which layers qualify. The fixed split still applies where pinned memory cannot hold the cold experts.
A resident expert without a host copy needs a pinned place only when it leaves.

With route history the planner distributes free slots among equal-sized experts by expected additional
hits per round. An expert with probability `p` of being touched per visit appears in the last `t` independent
visits with probability `1 - (1 - p)^t`. Summing these probabilities estimates the number of slots used.
Weighting each by `p` estimates hits on the next visit. Drafter visits count separately.

The first layout selects hot experts from prompt routes, the learned `expert_profile`
([server options](../server.md#execution-fusion-and-profiling)) or model priors. Prompt routes seed eviction
order. Later replies reuse resident experts unless prefill overwrote them. Mid-decode rebalancing skips
cached layers, whose rounds replace experts directly.

When comparing layouts, the planner uses the measured gain per slot for the round's rows and draft share.
Equal-sized slots cover the largest gains first, wherever the last reply left the experts. The uncovered
fraction of a layer's demand predicts its misses. Without a curve for that round shape, the price uses
the experts' shares at their assigned locations.

`plan::price_decode_round` discounts predicted cache misses because consecutive rounds often revisit
experts. It charges half of them with route history or a prior and a fifth without (`kCacheMissKnown`,
`kCacheMissUniform`). Only cached expert reads receive the discount. A sequential MTP routes to its
own experts once per draft step. Dense reads retain their full cost.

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

The cache also changes how layers share slots (**The plan**, above). `expert_cache=0` disables it.
For Mistral 5 NemoChonk Nano with host experts and default settings on an RTX 5090, see
[benchmarks §7](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#rtx-5090-nano-with-its-experts-in-host-memory).

One cache for all layers rests on Qwen4 35B-A3B NVFP4 on an RTX 5070 Ti 16 GB (PCIe 5.0 x16, driver 610.88, Windows
11), with its DFlash2 drafter and 5,831 slots over 40 layers. Three runs of each, taken in turn, the same replies token
for token: advice of 1,200 tokens decoded at 277.7, 280.1 and 276.5 tok/s with a cache a layer and at 286.8, 293.8 and
291.2 with one; an essay of 1,200 at 269.8 to 271.5 and 274.2 to 280.9; 200 JSON records at 634.5 to 657.9 and 649.5 to
680.9. Its slots hold what the last text used, so a prompt pass that moved its experts in ended 15 to 35 ms later
where its subject was another (129 ms where a cache a layer took 113); it moves none now (below).

That a round never replaces what the last one used rests on the routes of 2,148 of that model's rounds (conversation and
essays, 40 layers, 667 experts a round), played back against caches of other sizes. Taken three rounds as one, as a
round of more rows routes (1,287 experts), 1,000 slots held 42.7% of the routed experts and took 436 copies a round
where last use alone held 5.9% and took 1,211; 2,000 slots held 62.3% against 60.4%, and from 3,000 up the two are the
same.

`cuda_bench expert_cache` times the launches. On that RTX 5070 Ti a layer's plan and its empty copies take 3.5 us where
every routed expert is on the device. With the former 16-bit scale layout, experts of 3.54 MB come in at 48 to 53 GB/s from 8 blocks to 256 alike (4 blocks:
35 to 38) and leave at 47 to 52 from 4 blocks up, where the copy engine moves 53 to 56 either way.

The copies' blocks are the fewest that run at the link's rate or near it, for the rest of the device is the GEMMs': 16 in
and 4 out. In rounds of the model above with its drafter's widths held at 3 and 7, 8, 32 and 64 blocks in were each
slower than 16, and more than 4 out slower than 2 to 4. The room holds three experts for every two layers of the cache:
of 32, 48, 64 and 128 experts for that model's 40 layers, 32 was slower and the others alike, and each is a slot less.

Neither number follows a measurement of the machine, because neither needs to. Half and twice the blocks (8 in and 2 out,
32 and 8) decoded within 2% of 16 and 4 (278, 281 and 283 tok/s). With fewer experts on the device, as on a smaller card,
a larger room decoded no faster though more experts came in: at most 100 of 256 a layer, 60 and 200 experts of room 231
and 231 tok/s, with 0.45 and 0.04 experts a layer's round read in place; Inkling-2-Mini UD-IQ3_XXS with its DSpark
drafter and 20 of 128, 72 and 400 experts 69 and 64 to 69.

That the GEMMs start before the copies are done rests on the same model and GPU, against a round whose gate|up GEMMs
waited for the first part of every copy, its down GEMMs for the rest, and whose experts that leave went last. Three runs
of each, taken in turn, the same replies token for token, the drafter's width held at 1, 3 and 7: 7.03 to 7.55, 8.59 to
8.86 and 11.09 to 11.49 ms a round before, 6.76 to 6.80, 8.02 to 8.05 and 10.07 to 10.11 after. At the widths the engine
chooses (two runs of each, two prompts a run): advice of 1,200 tokens sampled at temperature 0.6 298 to 308 and 320 to
328 tok/s, an essay 272 to 279 and 280 to 288, 7,229 tokens of JSON records 666 to 679 and 729 to 740.

A prompt pass moves no expert because it ends sooner so, and the reply decodes as fast: the same prompts, on a subject the
slots do not hold, took 139 to 143 ms (38 tokens) and 109 to 123 ms (19) where the pass moved its experts in line, and 100
to 103 and 90 to 93 where it read them in host memory; the replies after them ran at 326 to 327 and 279 to 285
tok/s, and at 322 to 326 and 276 to 281.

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

The ring holds the room of about one layer, in two device slots. A layer is copied in two parts, each into a slot of
its own: the weights its first blocks read (its attention, `DenseObject::lead_bytes`) and the rest (its MLP). While a
layer's MLP runs from the one slot, the next streamed layer's attention lands in the other, and its MLP follows once
this one's is done: a slot is filled again as soon as the part it held is read, so whatever runs until the next
streamed layer hides its copies. A slot is the largest part it takes, and a layer lies whole across the two, its
attention ending where the MLP's slot begins, so its blocks keep one address. A layer that cannot be cut (one block, or
blocks that share weights) is copied whole into the slot that the ring's layer before it does not end in, and two such
layers take the room of two.

The planner prices a round as that timeline (`dense_ring_round`): the steps' serial times in order, each part waiting
for its copy, the copies one after the other on the link, none advancing beside a step that reads weights in place over
it. It takes the cheapest round: every prefix of the overflow layers sorted by what streaming saves a copy millisecond
is priced, the streamed ones of the group of equal layers at the cut spread evenly through it (each then copies beside
layers that are not streamed), plus the ring's room, what the least valuable residents of that many bytes save a round
(the streamed layers' slots when anything streams, else those of the CPU layers' rests). A pinned budget too small for
every overflow copy puts the rest in pageable memory, and a pageable dense copy is always streamed (no kernel reads
pageable memory in place). With nothing dense off the device, or `FLYX_DECODE_STREAM` off and no CPU path, the
layout is the solve's that reads every overflow weight in place. Rounds of a plan whose ring carries anything run one
sequence at a time, from their own captured graphs unless a copy stages pageable memory or the plan lent the graphs'
room to weights (`plan::round_graph_bits`). The graph is cut into segments where the ring turns: ahead of each part,
and after one whose slot a later layer takes. A launch issues each part the ring carries once its copy lands, so it
keeps pace with the device's progress through the round ahead, and a round launched behind another holds the read of the
one ahead until it is issued, up to a round late: a cost the planner measures and weighs where that read may bring the
reply's first output ([rounds in flight](#rounds-in-flight)). The ring copies the object's own packed bytes, so the
tokens are those of any other placement.

Several sessions' rounds in a layout that reads its overflow weights in place share a launch
(`plan::rounds_share_launch`), as many as a launch of `FLYX_MAX_ROWS` rows holds, the weights read once for all of them;
a layout that streams, runs an MLP on the CPU or stages pageable experts runs each session's round on its own. So the
chooser prices for the sessions decoding together (`RuntimeStateSnapshot::decode_sessions`): read in place, each round's
share of one sweep with the others a launch holds beside it; streamed or on the CPU, a round each. A block drafter's
verify of `FLYX_MAX_ROWS` rows shares its launch with none. The workload's sessions are one from the load, a lone user's
([the workload](#the-workload)), and the planner measures the sessions decoding together as the scheduler reports them
(`UnifiedPlanner::sessions_decoding`, `plan::DecodeConcurrency`: the wall time while any decodes, each stretch weighed
by how many do). Where they differ, at a lone session's decode home it prices the current layout and the one solved for
the measured count, both for that many sessions (`plan::price_layout_rounds`), and moves once decoding in the current
one has lost what the move costs (`plan::LayoutRental`, timed by who it holds up as for the layouts of the kinds of
rounds); the planner then prepares the layouts again for that count, decoding in the one a load starts in
(`plan::start_layout`).

The ring's copies are the paged runtime's `TransferEngine`'s: restore jobs on its background lane that report no
completion (`RestoreJob::report`), a pinned source in paced chunks on the tail stream and a pageable one staged
through the host's ring on the lane's own thread, so the compute thread launches a layer while the next one's parts
copy and waits (`BackgroundLane::wait_issued`, then a stream wait on the copy's event) only when it reaches one. Each copy follows the
compute stream's marks of its slot's last reader and of the last round's end (`PassMark::kDecodeRing`), whichever
sequence's stream ran it. On the device the ring takes the walk's arena share of the decode peak (a decode plan
streams nothing else and keeps its workspace out of its arena): `decode_ring_bytes` (`core/plan/dense_offload.h`), the
two slots in 256-byte strides, is inside `held_peak_bytes`, so the device budget holds it. The
ring's slots are the decode plan's stream arena, a span of the shared phase pool that `PlanAllocator` places above
the decode slots, where a prompt's arena lands too when no hole between the slots is as wide: a prompt and the decode
after it take the same mapped granules, and neither publish maps or unmaps the ring. Each slot's first copy after a
publish follows what that publish issued on the critical H2D and D2H lanes (an eviction reading the span, the switch's
scratch copies). A layer whose MLP the CPU computes is priced by its packing's own split, which `place_weights`
reports (`flyx_res_layout::out_object_cpu_mlp_bytes`), as are the two parts of a layer (`out_object_lead_bytes`): the
core sizes the span from the bytes the backend's slots take. The residents that make the ring's room go least valuable first, a drafter's part among them: the rounds of a
layout that seldom drafts read it in place for less than a layer's MLP costs on the CPU, and a move off the device
copies a weight a single-copy load held back to host memory, as it does any weight. A dense layer giving its room up
runs its MLP on the CPU where the plan runs CPU MLPs and its own may run, else it streams. When the pinned budget cannot
hold a weight the ring does not carry (the head, the embed) once no dense copy is left pinned, that weight goes resident
and resident dense layers stream from pageable memory for its room; the bind never has to pin a read-in-place weight
past the budget.

Every layer whose MLP the CPU computes rides the ring. Packing records where its gate|up and down blocks lie in the
object (`DenseObject::cpu_lo`, `cpu_hi`: nothing else a pointer reaches among them); the ring copies the bytes before
and after them, one after the other, into its slots, and binds those blocks to the pinned host copy the CPU reads them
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

The microbenchmark of the CPU's expert kernels rotates through roughly 256 MiB of compressed weights and reports compressed weight bytes divided by elapsed time. Replace `THREADS` with 1, 8, 12 or 16 and `ROWS` with 1, 4, 8 or 32 (at most 32). The single-row run includes a raw 64-bit read using the same pool, projection-row sharding and expert-sized dispatches. A physical-core affinity mask provides a separate eight-core control. Use the mapped strategy and `--backend-opt expert_direct=0` on the same prompt file to compare end-to-end execution.

```sh
cuda_bench cold_dot 2304 2304 THREADS ROWS
cuda_bench cold_dot 1152 2304 THREADS ROWS
```

With the kernels of that time, at 2,304 columns the raw control read 46.07 GB/s with 16 threads. The same pool gave 15.77 GB/s for Q2_K, 6.79 for Q3_K, 16.97 for IQ3_XXS, 13.10 for Q4_K and 16.23 for Q6_K. Eight unrestricted threads reached 23.53 GB/s for IQ3_XXS, compared with 19.65 using one logical processor per physical core. These controls show that the row pool can move considerably more bytes than the unpack-and-dot kernels consume. Logical work also increases with the number of activation rows served from each compressed weight read.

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
