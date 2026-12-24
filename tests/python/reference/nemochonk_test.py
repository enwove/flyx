# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The NemoChonk float64 reference (python/reference/flyx_ref/nemochonk.py) against itself and the gguf package.

* its block decoders against gguf.quants (Q8_0, MXFP4) and numpy (F16, BF16); an MXFP4 scale of 0xFF refused;
* a GGUF file of every type it reads, written with the gguf package (dims of 1 at the end as llama-quantize writes
  them), read back value for value;
* on random small models of both flavours (score-space router bias, no decay floor, an MTP routing from before its
  attention; logit-space bias, a floor that bites, an MTP routing from its FFN norm): the GDP's three delta rules
  equal one product of Householder factors; a prompt longer than the indexer's top_k computed at once, cut in two
  around top_k, and a token at a time, gives the same logits; the MTP's entries at once and one at a time likewise,
  and its recursive drafts equal their entries written in one pass; greedy decoding with MTP drafts equals plain;
* the tie rules: experts of equal keys go to the lower id, positions of equal scores to the lower position;
* what the model refuses: a stream mix that is not diagonal, a positive decay rate, a tensor of the wrong shape or
  missing, the MTP block read as a trunk block.
"""
import dataclasses
import sys
import tempfile
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "python" / "reference"))
from flyx_ref import nemochonk as nc  # noqa: E402

import gguf  # noqa: E402


def check_decoders(rng):
    x = rng.normal(size=(4, 96)).astype(np.float32)
    for typ, code in ((gguf.GGMLQuantizationType.Q8_0, nc.Q8_0), (gguf.GGMLQuantizationType.MXFP4, nc.MXFP4)):
        blocks = gguf.quants.quantize(x, typ)
        expected = gguf.quants.dequantize(blocks, typ).astype(np.float64).reshape(-1)
        assert np.array_equal(nc.decode(blocks, code, x.size), expected), typ.name
    half = x.astype(np.float16)
    assert np.array_equal(nc.decode(half.view(np.uint8), nc.F16, x.size), half.astype(np.float64).reshape(-1))
    upper = (x.view(np.uint32) >> 16).astype(np.uint16)
    truncated = (upper.astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(-1)
    assert np.array_equal(nc.decode(upper.view(np.uint8), nc.BF16, x.size), truncated)
    rounded = nc.bf16_round(x)
    assert np.array_equal(nc.bf16_round(rounded), rounded) and np.all(np.abs(rounded - x) <= np.abs(x) * 2.0 ** -8)
    assert nc.bf16_round(np.float64(1 + 2 ** -8)) == 1.0 and nc.bf16_round(np.float64(1 + 3 * 2 ** -8)) == 1 + 2 ** -6
    bad = gguf.quants.quantize(x[:1, :32], gguf.GGMLQuantizationType.MXFP4).copy()
    bad[0, 0] = 0xFF
    try:
        nc.decode(bad, nc.MXFP4, 32)
    except ValueError:
        pass
    else:
        raise AssertionError("an MXFP4 scale of 0xFF decoded")


def check_read_gguf(rng, directory):
    path = directory / "types.gguf"
    writer = gguf.GGUFWriter(str(path), "test")
    values = rng.normal(size=(6, 64)).astype(np.float32)
    expected = {}
    writer.add_tensor("f32", values)
    expected["f32"] = values.astype(np.float64)
    writer.add_tensor("f16", values.astype(np.float16))
    expected["f16"] = values.astype(np.float16).astype(np.float64)
    upper = (values.view(np.uint32) >> 16).astype(np.uint16)
    writer.add_tensor("bf16", upper.view(np.uint8).reshape(6, -1), raw_dtype=gguf.GGMLQuantizationType.BF16)
    expected["bf16"] = (upper.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    for typ in (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.MXFP4):
        blocks = gguf.quants.quantize(values, typ)  # written with llama-quantize's four dims, the last two of 1
        writer.add_tensor(typ.name, blocks.reshape(1, 1, *blocks.shape), raw_dtype=typ)
        expected[typ.name] = gguf.quants.dequantize(blocks, typ).astype(np.float64)
    experts = rng.normal(size=(3, 4, 32)).astype(np.float32)
    writer.add_tensor("experts", gguf.quants.quantize(experts, gguf.GGMLQuantizationType.MXFP4),
                      raw_dtype=gguf.GGMLQuantizationType.MXFP4)
    expected["experts"] = gguf.quants.dequantize(gguf.quants.quantize(experts, gguf.GGMLQuantizationType.MXFP4),
                                                 gguf.GGMLQuantizationType.MXFP4).astype(np.float64)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    _, tensors = nc.read_gguf(path)
    assert set(tensors) == set(expected)
    for name, value in expected.items():
        got = tensors[name][0]
        assert got.shape == value.shape and np.array_equal(got, value), name


def random_model(seed, flavour):
    """A small model of every block kind (M-, M, *E, ME, *E and an MTP block), random weights of unit-sized
    activations; nano: router bias on scores, no floor, MTP routing from before its attention; flash: bias on logits,
    a decay floor most heads reach, MTP routing from its FFN norm."""
    rng = np.random.default_rng(seed)
    nano = flavour == "nano"
    cfg = nc.Config(
        n_embd=64, n_vocab=96, n_layer=5, head_count_kv=(0, 0, 1, 0, 1, 1), ffn_length=(48, 0, 0, 0, 0, 0),
        expert_ffn_length=(0, 0, 24, 24, 24, 24), n_head=4, head_dim=16, n_expert=8, n_expert_used=3,
        expert_weights_scale=2.5, expert_weights_norm=True, latent=16, idx_heads=2, idx_dim=8, idx_top_k=4,
        eps_rms=1e-5, eps_ln=1e-6, conv_kernel=4, ssm_heads=2, ssm_dk=16, ssm_dv=8, bias_on_logits=not nano,
        decay_min=0.0 if nano else -2.0, n_stream=3, n_nextn=1)
    weights = {}
    for name, shape in nc.weight_shapes(cfg, mtp_shortcut=nano).items():
        if name.endswith("_mix.weight"):
            value = np.diag(rng.uniform(0.9, 1.0, shape[0]))
        elif name.endswith(("_read.weight",)):
            value = rng.uniform(0.2, 0.8, shape)
        elif name.endswith("_write.weight"):
            value = rng.uniform(0.2, 1.8, shape)
        elif name.endswith("ssm_a.weight"):
            value = -np.exp(rng.uniform(-1.0, 1.0 if nano else 2.5, shape))
        elif name.endswith(("ssm_dt.bias", "exp_probs_b.bias")) or name.endswith("norm.bias"):
            value = rng.uniform(-0.5, 0.5, shape) * (0.1 if "exp_probs" in name else 1.0)
        elif name.endswith("ssm_conv1d.weight"):
            value = rng.normal(0.0, 0.5, shape)
        elif len(shape) == 1:
            value = 1.0 + 0.1 * rng.normal(size=shape)
        elif name == "token_embd.weight":
            value = rng.normal(size=shape)
        else:
            value = rng.normal(0.0, 1.0 / np.sqrt(shape[-1]), shape) * (2.0 if "gate_inp" in name else 1.0)
        weights[name] = value
    return nc.NemoChonk(cfg, weights)


def check_model(flavour):
    model = random_model(1 if flavour == "nano" else 2, flavour)
    rng = np.random.default_rng(3)
    tokens = [int(t) for t in rng.integers(0, model.cfg.n_vocab, 14)]
    top_k = model.cfg.idx_top_k
    report = nc.self_test(model, tokens, splits=(1, top_k - 1, top_k, top_k + 1, 9))
    print(flavour, {k: f"{v:.1e}" for k, v in report.items()})

    trace = nc.Trace()
    model.forward(tokens, model.new_state(), trace)
    attention_blocks = [b for b in range(model.cfg.n_layer) if model.cfg.attention(b)]
    assert len(trace.index) == len(attention_blocks) * (len(tokens) - top_k)
    assert all(len(selected) == top_k for _, _, selected, _ in trace.index)
    assert len(trace.experts) == len(tokens) * sum(model.cfg.moe(b) for b in range(model.cfg.n_layer))
    floored, total = trace.floor
    gdp_blocks = sum(not model.cfg.attention(b) for b in range(model.cfg.n_layer))
    assert (floored > 0) == (flavour == "flash")
    assert total == (len(tokens) * model.cfg.ssm_heads * gdp_blocks if flavour == "flash" else 0)

    prompt = tokens[:6]
    plain, _ = nc.greedy(model, prompt, 16)
    spec, rounds = nc.greedy_spec_mtp(model, prompt, 16)
    assert spec == plain, (spec, plain)
    # the true continuation for drafts, wrong where the position is 3 mod 7: rounds accept 0 to 3 drafts
    sequence = prompt + plain
    forced = [t if i < len(prompt) or i % 7 != 3 else (t + 1) % model.cfg.n_vocab for i, t in enumerate(sequence)]
    spec, forced_rounds = nc.greedy_spec_mtp(model, prompt, 16,
                                             oracle=lambda pos, token: forced[pos] if pos < len(forced) else 0)
    assert spec == plain, (spec, plain)
    accepted = [r["n"] for r in forced_rounds]
    assert max(accepted) == 3 and min(accepted) < 3, accepted
    # every round's first step read the MTP entries (h_j, t_{j+1}) of the tokens verified before it: the entries of
    # the whole sequence in one pass give the same rows
    _, hidden = model.forward(sequence, model.new_state())
    context = model.mtp_forward(model.new_state(), sequence[1:], hidden[:-1])[0]
    for r in rounds + forced_rounds:
        assert sequence[r["pos"]] == r["anchor"]
        nc._close(context[r["pos"] - 1], r["logits"][0], 1e-11, f"the MTP's first step at {r['pos']}")
    print(flavour, "greedy", plain, "accepted", [r["n"] for r in rounds], "forced", accepted)


def check_ties():
    model = random_model(4, "nano")
    w = dict(model.w)
    for b in range(model.cfg.n_layer + 1):
        if model.cfg.moe(b):  # every expert's key the same: the lowest ids, in order
            w[f"blk.{b}.ffn_gate_inp.weight"] = np.zeros_like(w[f"blk.{b}.ffn_gate_inp.weight"])
            w[f"blk.{b}.exp_probs_b.bias"] = np.zeros_like(w[f"blk.{b}.exp_probs_b.bias"])
        if model.cfg.attention(b):  # every score 0: the first top_k positions
            w[f"blk.{b}.indexer.proj.weight"] = np.zeros_like(w[f"blk.{b}.indexer.proj.weight"])
    tied = nc.NemoChonk(model.cfg, w)
    trace = nc.Trace()
    tied.forward(list(range(10)), tied.new_state(), trace)
    K, top_k = model.cfg.n_expert_used, model.cfg.idx_top_k
    assert all(chosen == tuple(range(K)) and gap == 0 for _, _, chosen, gap in trace.experts)
    assert trace.index and all(sel == tuple(range(top_k)) and gap == 0 for _, _, sel, gap in trace.index)


def check_refusals():
    model = random_model(5, "flash")

    def refused(change):
        w = dict(model.w)
        change(w)
        try:
            nc.NemoChonk(model.cfg, w)
        except ValueError:
            return True
        return False

    def mix(w):
        w["blk.0.hc_attn_mix.weight"] = w["blk.0.hc_attn_mix.weight"] + 1e-3
    assert refused(mix), "a stream mix that is not diagonal"

    def decay(w):
        w["blk.0.ssm_a.weight"] = np.abs(w["blk.0.ssm_a.weight"])
    assert refused(decay), "a positive decay rate"

    def shape(w):
        w["blk.2.attn_k.weight"] = w["blk.2.attn_k.weight"][:-1]
    assert refused(shape), "a tensor of the wrong shape"

    def missing(w):
        del w["blk.5.nextn.eh_proj.weight"]
    assert refused(missing), "an MTP block without its projection"
    try:
        nc.NemoChonk(dataclasses.replace(model.cfg, n_nextn=0, n_layer=6), model.w)
    except ValueError:
        pass
    else:
        raise AssertionError("an MTP block read as a trunk block")


def main():
    rng = np.random.default_rng(0)
    check_decoders(rng)
    with tempfile.TemporaryDirectory() as directory:
        check_read_gguf(rng, Path(directory))
    for flavour in ("nano", "flash"):
        check_model(flavour)
    check_ties()
    check_refusals()
    print("ok")


if __name__ == "__main__":
    main()
