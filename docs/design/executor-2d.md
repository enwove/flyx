# The 2D shape executor

The planner names one plan; the executor carries it out and chooses nothing.  This page says what the executor takes,
what it does, and what it reports, so that the planner reads the same facts the executor runs on.

## The shape

A shape is, per layer in execution order (the embedding, the target's layers, the head):

- whether the layer's dense weights are on the device or streamed from host (`LayerShape::dense_on_device`);
- how many routed experts stay on the device (`LayerShape::resident_experts`; the embedding and the head have none);

and per prefill pass the rows (`width`), the order (`pass_by_pass` or `layer_by_layer`) and, for `layer_by_layer`, the
rows of a sub-pass (`sub_rows`).  `pass_by_pass` is the case `sub_rows == width`.  `ForcedShape` (core/exec/shape_executor.h)
holds all of it, and `DecodeLayout` says what the decode rounds run on: `return_to_default` (the residency the shape
started from), `stay_in_prefill`, or `planner_choice` (the caller's own layout, applied by the caller).

## What the executor does

`ShapeExecutor` (core/exec/shape_executor.{h,cpp}) wraps the backend's ABI 93 hooks:

| Step | Hook | Rule |
|---|---|---|
| Facts | `residency_abilities`, `layer_residency` (observe) | what can move at runtime (`dense_layer`, `embed`, `head`, `routed_expert`) and the residency now |
| Check | none | the shape's layer count equals the backend's, every difference from the current residency is a kind the backend moves at runtime, the workspace of the width, order and `sub_rows` quotes; moves nothing |
| Move | `layer_residency` (apply) | every layer lands in one backend call or none does; the residency read back equals the target |
| Quote | `prefill_workspace` | exact device bytes and carried bytes per row for any `(width, order, sub_rows)` |
| Lower | `lower` | an explicit order, width and `sub_rows`, as a temporary plan |
| Measure | `measure_layer_move` | every movable layer's bytes and milliseconds each way, nothing published |

A `layer_by_layer` pass may be as wide as the context; the CUDA 16,384-row launch cap bounds `sub_rows` and a
`pass_by_pass` pass only.  A `sub_rows` wider than the pass is the pass (one sub-pass a layer).  Carried row state
(`carried_bytes_per_row`) is device memory; moving it to host memory is the next lever, not done here.

## A forced request

`Engine::set_forced_shape` names the shape of the requests that follow.  At each request's open (before its request
boundary) the residency moves to the shape, the prefill plan is lowered, and the prefill runs on it.  When the prefill
ends the plan is freed, then, for `return_to_default`, the residency moves back in one more call (deferred to the
request's close where another request is open).  The planner does not run while a shape is forced.  A load can only
move dense weights if it bound them as movable allocations: `EngineOptions::movable_residency` (set by any
`flyx bench --shape-*` flag) opens the model that way.  `Engine::forced_shape_report` has the last request's moves
(bytes and milliseconds each way, dense and experts apart), the workspace quote, the plan's lowering and free times,
the round graphs recaptured and their milliseconds, and the process's device and page-locked host memory at each step.

## `flyx bench` flags

```
--shape-width N  --shape-order pass_by_pass|layer_by_layer  --shape-sub-rows N
--shape-stream LIST | --shape-stream-last N      dense weights streamed (layers 1..n, embed, head)
--shape-experts N                                routed experts a layer kept on the device
--shape-decode return_to_default|stay_in_prefill|planner_choice
--shape-facts[-file F]                           the executor's facts as JSON
```

With `--prompts FILE --json`, every prompt's record has `round_detail_rows_accepted_tokens_round_tookms_intervalms`
(one row per round read), `ids` (every generated token), and `forced_shape` (the report above); the record has `shape`,
`shape_facts` and `memory`.

## Handoff to the planner

The planner reads `ResidencyFacts` (`can_move`), `ShapeExecutor::measure_layer_moves` (per layer, per direction),
`ShapeExecutor::prefill_workspace(width, order, sub_rows)` and `legal_sub_rows`, and gives the executor a `ForcedShape`.
Nothing in the executor ranks, prices or picks.
