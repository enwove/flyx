# Default expert routing corpus

The flyx authors wrote the 20 short requests and three synthetic workshop logs in
`corpus.py` for these profiles. Each category has its own stable IDs. The project
releases the prompt text, document generator and resulting routing table under
Apache-2.0. The generator uses no external text or model responses as inputs.
`corpus.sha256` hashes each UTF-8 JSONL record including its newline, then the
concatenated file in training order.

The held-out inputs include the six requests in `bench/prompts/moe_offload.jsonl`
(including town), `p512.txt`, and the other benchmark fixtures under
`bench/prompts/`. Keep them outside `corpus.py`. To inspect the complete
training requests, run
`python bench/expert_profiles/corpus.py`.

## Regenerate the table

Use a CUDA build of flyx with unified placement, the ggml-org NVFP4 GGUF and
the unsloth Q8_0 DSpark GGUF. The generator checks both files against their pinned
SHA-256 digests and verifies the corpus manifest before training.

```sh
python bench/expert_profiles/generate.py --flyx build/bin/flyx \
  --model /models/Inkling-2-Mini-NVFP4.gguf \
  --drafter /models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --output models/inkling2/default_expert_scores.inc
```

Each request generates 128 greedy tokens with DSpark width 3 in a fresh session.
The planner selects expert placement. The run uses exact KV, context 4096 and 1024-row prefill
chunks. A separate one-token probe identifies the physical router associated
with each pair of projection handles. The exporter checks the local profile's
version, shape, fingerprint, checksum and count range, then stores the observed
routing counts as unsigned 16-bit integers. The decoder links the resulting
table into the binary.

To regenerate the Qwen3.8-Flash-Next (`qwen4exp`, 48 layers × 512 experts) table
from the same Apache-2.0 corpus and the pinned 3-shard UD-IQ1_S GGUF:

```sh
python bench/expert_profiles/generate.py --preset flash-next \
  --flyx build/bin/flyx \
  --model /models/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf \
  --output models/qwen4exp/default_expert_scores.inc
```

This runs plain greedy decoding (`--no-spec --no-vision`,
context 4096, 1024-row prefill chunks, 128 output tokens per prompt) and embeds
the resulting 48×512 counts in `models/qwen4exp/default_expert_scores.inc`,
matched by each layer's router fingerprint (`ffn_gate_inp.weight`). A
quantization whose router tensors are the same bytes uses the table; any other
falls back to local profiling. Only `UD-IQ1_S` has been checked.

To regenerate the Qwen4-35B-A3B (`qwen4exp`, 40 layers and the file's MTP layer
× 256 experts) table from the same corpus and the pinned UD-Q4_K_XL GGUF
(unsloth revision `85a51187`, both shards in one folder):

```sh
python bench/expert_profiles/generate.py --preset qwen4-35b \
  --flyx build/bin/flyx \
  --model /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --output models/qwen4exp/default_expert_scores_35b_a3b.inc
```

This decodes with the file's MTP drafter at width 3 (`--drafter mtp --width 3
--no-vision`, context 4096, 1024-row prefill chunks, 128
output tokens per prompt). The MTP layer is trained too because the default
16 GB load keeps MTP beside offloaded experts, and the mapped path uses the
shipped prior only when every offloaded layer has one. The 41 rows go in
`models/qwen4exp/default_expert_scores_35b_a3b.inc`.

This table weighs as a single corpus prompt: the generator divides each count by
the corpus' 23 prompts, rounded to nearest (76,129 counts in all, 152,258 slots
at two slots a count). At the whole corpus' weight (3,505,152 slots) it would
outweigh about 30 requests' own routes, and a session's local profile could not
take over: on an RTX 5070 Ti 16 GB (UD-IQ4_XS, default split) the hit rate of
six code requests in a row stayed at 68 to 80% at that weight, against 86 to 92%
from the second request on for the local profile alone. Dividing leaves the
first request's ranking as it is.

The 41 routers (`ffn_gate_inp.weight`, F32) are byte-identical in unsloth's
UD-IQ4_XS, UD-Q4_K_XL and UD-Q5_K_XL files, so this one table covers all three.
On an RTX 5090 (driver 595.112.07), the generator took 76 s, and a rerun gave
the same table byte for byte. Training with 224 resident experts a layer gave
the same counts as with 128: the routes do not depend on the split. Training
on UD-IQ4_XS instead gave a mean per-layer Spearman correlation of 0.980
(minimum 0.971) with the shipped UD-Q4_K_XL table, and on average 120.5 of
the top 128 experts a layer were the same. Of UD-IQ4_XS's own routes, the
shipped table's top 128 experts a layer hold 86.4%. UD-IQ4_XS's own top 128
hold 86.9%, and a uniform split holds 50%.

## Transfer across quantizations

One table serves every quantization of a model whose router tensors are the same
bytes. All 24 router-and-bias fingerprints of Inkling-2-Mini match across
ggml-org NVFP4, unsloth UD-Q2_K_XL and unsloth UD-IQ3_XXS. Tables trained on the
two unsloth files from the same requests have a mean per-layer Spearman
correlation with NVFP4's of 0.973 (Q2) and 0.991 (IQ3), and share on average
66.6 and 68.8 of the top 71 experts a layer.
