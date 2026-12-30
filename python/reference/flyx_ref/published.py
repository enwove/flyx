# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""A block drafter as its authors publish it (config.json, checkpoint names), in the reference's terms.

The reference's own reading, for the files it is given: it checks nothing.  The engine's (models/drafters/*.cpp) is
the one that says what is supported; the golden tests hold the two to the same drafts.
"""
from __future__ import annotations

KINDS = {"DFlash2DraftModel": "dflash2", "DFlashDraftModel": "dflash", "Qwen3DSparkModel": "dspark",
         "DSparkDraftModel": "dspark", "DSpineDraftModel": "dspine", "LlamaForCausalLMEagle4": "eagle4"}

# Parts of the checkpoints' names and the reference's for them, replaced in this order.
RENAMES = (("model.", ""), ("candidate_selector.predecessor_codebook", "sel.pred"),
           ("candidate_selector.successor_codebook", "sel.succ"), ("candidate_selector.hidden_projection", "sel.hid"),
           ("markov_head.markov_w1", "sel.pred"), ("markov_head.markov_w2", "sel.succ"),
           ("selected_prefix_bridge.", "bridge."), ("bridge.gate.bias", "bridge.gate_bias"),
           ("bridge.predecessor_gate", "bridge.pred"), ("efficient_lm_head_down_proj", "cand_down"),
           ("efficient_lm_head", "cand_up"), ("lm_head", "head"), ("attention_conv", "attn_conv"),
           ("kernel_projection", "proj"), ("base_kernel", "base"), ("layers.", "L"), ("self_attn.", "attn."),
           ("post_attention_layernorm", "post_norm"), ("input_layernorm", "in_norm"), ("_proj.", "."), (".weight", ""))


def read_published(sc: dict, tensors: dict) -> tuple[dict, dict]:
    """(the settings the reference's drafters take, with their "kind"; the tensors by their "draft." names)."""
    kind = KINDS[sc["architectures"][0]]
    dc, tl = sc.get("dflash_config", sc), sc.get("transformer_layer_config", sc)
    dc = {**sc, **dc}
    n = tl["num_hidden_layers"]
    sliding = (tl.get("layer_types") or [""])[0] == "sliding_attention"
    d = {"kind": kind, "hidden": tl["hidden_size"], "layers": n, "n_heads": tl["num_attention_heads"],
         "n_kv": tl["num_key_value_heads"], "head_dim": tl["head_dim"], "inter": tl["intermediate_size"],
         "eps": tl["rms_norm_eps"], "rope_theta": float((tl.get("rope_parameters") or tl)["rope_theta"]),
         "window": tl["sliding_window"] if sliding else 0, "target_layers": sc.get("num_target_layers")}
    # The target's state after that many layers: speculators' lists count them so, and one that reaches the target's
    # last; the others name the layer.
    ids = dc.get("target_layer_ids") or sc.get("eagle_config", {}).get("eagle_aux_hidden_state_layer_ids")
    d["taps"] = [i + (d["target_layers"] not in ids) for i in ids] if ids else sc["aux_hidden_state_layer_ids"]
    if kind == "eagle4":
        head = sc["efficient_lm_head_config"]
        d.update(cand_rank=head["rank"], n_cands=head["num_candidates"])
    else:
        d.update(block=dc["block_size"], mask_token=dc["mask_token_id"])
    # DFlash2's block: its convolutions, its selector, the first row that drafts, and whether its rows are causal.
    d.update(conv_taps=0, conv_group=1, sel_rank=0, sel_topk=1, draft_from=1, sel_gate=False)
    if kind == "dflash2":
        d.update(conv_taps=dc["conv_kernel_size"], conv_group=dc["conv_group_size"], sel_rank=dc["selector_rank"],
                 sel_topk=dc["selector_top_k"], sel_gate=True,
                 causal=sc.get("is_causal", tl is sc and d["window"] > 0))
    elif kind == "dspark":  # its walk over the head's best 1024
        d.update(sel_rank=dc["markov_rank"], sel_topk=min(1024, sc["vocab_size"]), draft_from=0)
    elif kind == "dspine":
        bridge = dc["selected_prefix_code_bridge"]
        d.update(code=bridge["code_size"], rank=bridge["rank"], bridge_eps=bridge["eps"],
                 topk=dc["selected_prefix_last_write_refine"]["head_topk"])
    W = {}
    for name, t in tensors.items():
        for theirs, ours in RENAMES:
            name = name.replace(theirs, ours)
        W["draft." + name] = t
    if kind == "dspine":  # one tensor of every layer's writes, one of the reads but the last layer's
        for j in range(n):
            W[f"draft.L{j}.bridge.write"] = W["draft.bridge.feature_write_weights"][j]
            W[f"draft.L{j}.bridge.read"] = (W["draft.bridge.read_weight"] if j == n - 1 else
                                            W["draft.bridge.early_read_weights"][j])
    return d, W
