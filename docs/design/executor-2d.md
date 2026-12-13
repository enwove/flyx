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

## Benchmarking a plan

By default, `flyx bench` uses the unified planner. To specify the prefill shape and placement,
pass `--resource-plan-file PLAN.json`. The [plan file examples](../../tools/plans/README.md)
show how to set pass rows, order, sub-batch size and the placement of weights.

The former `--shape-*` execution controls now produce a usage error before loading the model.
The internal `ForcedShape` executor remains available to tests. A benchmark's per-prompt
`forced_shape` field remains `null` for compatibility.

## Diagnostics

- `flyx bench MODEL --shape-facts` prints the executor's residency capabilities, measured layer
  movement costs and prefill workspace quotes as JSON.
- `flyx bench MODEL --shape-facts-file FILE` writes those diagnostics to a separate file.
- With `--json`, the benchmark record also contains `shape_facts` when either diagnostic is requested.

With no prompt set and no `--json`, either diagnostic exits after reporting the facts.
