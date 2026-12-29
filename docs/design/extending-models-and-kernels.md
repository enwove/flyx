# Extending Models and Kernels on the Unified Execution Path

This guide shows how to add a new model architecture to the unified execution path (`ModelTree` -> `UnifiedPlanner` -> `PlanAllocator` -> `StepExecutor` / CUDA Graph) and how to add or optimize a CUDA kernel without breaking directory layering or correctness gates.

## 1. Adding a Model Architecture

The unified execution loop runs every request phase (wide prefill, chunked continuation, decode, speculative verification) through one path:

```text
ModelTree (immutable blueprint)
  --bind_session(SessionBinding)--> BoundModelTree (Shared + Session + Pass objects)
  --generate_tree_manifest()------> ResourceManifest (objects, steps, valid spans, provenance)
  --UnifiedPlanner::plan()--------> UnifiedPlan (2D residency, KV mode, compute targets, shape)
  --PlanAllocator::prepare()------> FlatResourcePlan (StreamArena layout, resident diff)
  --StepExecutor / CUDA Graph-----> ExecutionMetrics -> HardwareSpeeds online update
```

### Step 1: Assemble the `ModuleNode` Tree

Use `models::common::ModelTreeBuilder` ([models/common/model_tree_builder.h](../../models/common/model_tree_builder.h)) to declare weights, per-visit persistent states, ports, and scratch sizing in one place:

1. Create the root node with `tb.make_node("<arch>", ModuleKind::model)` and populate `root.dims.hidden`.
2. Add the embedding leaf with `tb.make_embed(...)`.
3. For each physical layer (inside `ModuleKind::sequence`, `ModuleKind::region`, or `ModuleKind::loop` with `iterations > 1`):
   - Create a `ModuleKind::layer` node with `physical_layer = p`.
   - Attach an `attention` (or `gdn`) child leaf:
     - Put its dense projection bytes in `attn.weights` (`ObjectKind::dense_weights`, `part = 0`).
     - Register KV cache states with `ModelTreeBuilder::add_kv_states(attn, kv_spec, /*attach_rebuildable_draft_2bit=*/true)`. Rebuildable 2-bit indexers (`kv_draft`) automatically stay 0-byte empty during prefill and Exact decode and materialize lazily when the planner switches to indexed decode.
     - An attention that reads the K/V of an earlier layer and holds none (Gemma 4's E2B / E4B) registers no K/V state: name that layer's cache as its input with `ModelTreeBuilder::add_kv_source(attn, source_kv, source_layer)`, and its step uses the planes of the layer that holds them.
     - Register any recurrent state (ShortConv, GDN) with `ModelTreeBuilder::add_recurrent_state(...)`.
     - Provide `attn.scratch_fn` using the shared formulas in [core/interfaces/op_sizing.h](../../core/interfaces/op_sizing.h).
   - Attach an `mlp` or `moe` child node:
     - Put router / shared MLP weights in `ffn.weights` (`part = 1`).
     - For MoE layers, call `tb.add_packed_experts(moe, p, lp, n_experts, top_k, total_expert_bytes, expert_dtype)` to emit packed `ModuleKind::expert` leaves (`packed_group_id = p`).
     - Provide `ffn.scratch_fn`.
4. Optionally attach a `ModuleKind::drafter` node (with its weights, KV states, and `ObjectKind::feature_tap` input ports). A block drafter's weights are one `ObjectKind::drafter_weights` weight block per part, `part` = its index: each drafter block's shared weights, then each of its layers, in `models::drafters::drafter_weight_parts` order (the order the CUDA backend binds them, `drafter_part_blocks`). Each part is its own manifest object, so the planner keeps, streams or reads each in place on its own and its bytes are budgeted once; `WeightBlock::read_by_context = false` keeps a part (DFlash2's layers) out of the prefill context step, whose kernel never reads it, while the draft round reads every part. Shared target weights a drafter reads (the embedding and head) stay the target's objects and are never a drafter part. Where a drafter reads the target's one embedding table, its part says how (`WeightBlock::embed_read` for the draft round, `context_embed_read` for the context step: `token_rows` for a token gather, `whole_table` for a pick through a tied head); the generator then names the same `embed_weights` object in that step, once, with no bytes of its own (MTP: its context and draft gather; DFlash2: its draft only, its context reads the taps alone). An MTP layer with hyper-connections that borrows the target's one embedding and head (`drafters::mtp_weight_parts_refusal` empty) is two parts in block order: a context part (the MTP block's norms and `fc`, `hc_attn`, the attention block; read by the prompt context step) and a layer part (`hc_ffn`, `hc_head`, and its MLP or MoE block; read by the draft round alone). An MTP's routed experts stored as 3-D MXFP4 blocks with no scale planes (`drafters::mtp_routed_experts`: NemoChonk's Nano and Flash MTPs) are not in the layer part: they are an expert layer of their own, `ObjectKind::expert_group` objects owned by `{OwnerKind::layer, P}` with `P` one past the target's physical layers, read by the draft round's step alone and placed, cached and counted (`router_hits`, `expert_prior_scores` at index `P`) like a target layer's; the CUDA backend pages them with its resident kernels' arithmetic, so drafts and tokens are the same bits either way. Routed experts of any other type stay in the layer part. An MTP the check refuses keeps every weight in the backend's fixed bill; the backend binds a part's blocks outside the load arena only when it declares the parts (`paged_mtp_part_block`).
5. Attach the LM head leaf with `tb.make_head(...)`. A head tied to the embedding passes `tied` and only its own bytes (its norm, an adapter), never the table: `make_head` then sets its block's `embed_read = EmbedRead::whole_table`, so the head step names the embedding's object rather than a copy, as the backend binds it (the head reads the embed object's slab). The decode layout then values the table as the head's every-row read, not an embedding's few rows; a head object holding the table's bytes as well would keep a copy on the card that nothing reads, and let the planner leave the table, which the head reads every token, in host memory (Qwen3.5-4B on an 8 GB card: 15 tok/s instead of 105).

### Step 2: Emit the `ResourceManifest`

Call `models::common::generate_tree_manifest(tree, request, options, hooks)`. It adds the tree's objects ([models/common/tree_objects.cpp](../../models/common/tree_objects.cpp)), then writes the steps that use them in execution order ([models/common/tree_steps.cpp](../../models/common/tree_steps.cpp)):

- **Standard decoder models (dense or MoE with linear residual chains)**: pass `hooks = nullptr`. `generate_tree_manifest` handles tree unfolding, expert grouping, K/V + FP8 scale + `kv_draft` span slicing, and layer-visit step emission automatically.
- **Architectures with custom cross-layer edges** (such as Inkling-2's AttnRes residual bank, looped core passes, or pending post-convolution carry): supply a small `models::common::ManifestHooks` struct. See [models/inkling2/model_tree.cpp](../../models/inkling2/model_tree.cpp) for the complete reference implementation.
- **CUDA round graphs are not objects**: the session's quote (`flyx_seq_size.unpaged_device`'s graph room) pays them, so `generate_tree_manifest` states no `graph` object for a round and a model's own manifest must not add one (it would be charged twice).
- **Session state the backend keeps at a fixed address** (state allocated with the session, outside the paged slots: Qwen4's GDN, indexer and PLE states, a hosted QSA cache's K and V): name it with `ResourceManifest::add_fixed_object` (`ResourceObject::fixed`, its description `state`, its floor in `bytes`), never with `add_object`. Fixed objects keep the usual keys (`scoped_object_key`) but stay out of `objects`, so no walk, plan, budget or VMM mapping takes them: the session's own quote (`flyx_seq_size.unpaged_device` and `host`) is their one payer. `interfaces::fixed_objects_refusal` checks the list, and `fixed_objects_quote_refusal` holds the floor to the quote the geometry carries (`SessionKvGeometry::own_device_bytes` / `own_host_bytes`). See [models/qwen4exp/model_tree.cpp](../../models/qwen4exp/model_tree.cpp).

### Step 3: Wire `Model::resource_manifest`

Implement `Model::resource_manifest(const ManifestRequest&)` on your model class to cache the built `ModuleNode` tree and forward to `generate_tree_manifest`. Keep all `models/<arch>/` code plain C++ with includes restricted to `core/interfaces/`, `core/modelfile/`, and `models/`.

## 2. Adding or Optimizing a CUDA Kernel

Every backend kernel stays model-agnostic (under `backends/cuda/`) and must pass all five correctness gates in [AGENTS.md](../../AGENTS.md):

1. **Op semantics and float64 reference (`ops/<op>/ref.h`)**: define the exact contract and float64 reference first. If a kernel rounds inputs before accumulation (for example, BF16 or FP4 activations), the reference applies the exact same input rounding so tolerances cover accumulation order only.
2. **Kernel implementation (`backends/cuda/kernels/`)**:
   - Never make a row's numerical result depend on concurrent row count (variable K-splits or row-count-dependent reduction order violate Gate 4: greedy and fixed-seed speculative decoding must be bit-identical).
   - Keep architecture-specific (`sm_120a` TMA/FP4) kernels isolated in `flyx_cuda_sm120a` so builds for older GPUs (`sm_80` / `sm_89`) stay clean.
3. **Tuning variants (`backends/cuda/variants/`)**:
   - Tables may only pick bit-identical configs or fix one K partition per shape.
   - Single-GPU measurements go under `backends/cuda/variants/<arch>/tables/<sku>.toml`, never in `candidates.toml` `[defaults]`.
4. **Gate 1 op test and numerics contract**:
   - Add a seeded float64 comparison test in `tests/backends/cuda/op_test_<family>.cu`.
   - Add or update the kernel's row in [docs/design/numerics.md](numerics.md).
5. **Verification before landing**:

```sh
python tools/check_layering.py
python tools/check_numerics.py
python tools/check_docs.py
ctest --preset quick --output-on-failure
```
