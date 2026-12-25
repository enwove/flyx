# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""NemoChonk's goldens against two implementations that are not ours (outside ctest: they need outside code).

    python -I tests/e2e/nemochonk_external.py --llama-cpp LIBDIR DIR [--threads N]
    python -I tests/e2e/nemochonk_external.py --automodel SRC DIR

DIR is make_nemochonk.py's output (the build's `nemochonk/`): both flavours' files and golden_nemochonk_<f>.json, whose
float64 numbers come from python/reference/flyx_ref/nemochonk.py, written from llama.cpp's GGUF layout and the math.
Each check runs both flavours on their F32 files and prints a line a comparison, then ALL OK or SOME CHECKS FAILED.

Both also compare what each block selects (the positions an attention's indexer keeps, the experts a router picks)
with the reference's trace.  The sets must be the same, except where the reference's boundary fell between equal scores
(it takes the lower position or expert): a row there and every row after it read what the other implementation chose,
so they are printed and not held.

--llama-cpp LIBDIR: llama.cpp's shared library (llama.dll / libllama.so / libllama.dylib and its ggml libraries) from
  a build of a commit with NemoChonk (src/models/nemochonk.cpp), loaded through ctypes: no flyx code is built against
  it.  Its C API's structs are declared here as llama.h has them at 80ca635e1 (the first commit with NemoChonk) and
  075e6c75d; the defaults llama.cpp gives them are checked first, so a library of another layout is refused rather
  than misread.  llama.cpp runs on the CPU (no layer offloaded, no op offload) with float32 K/V; the indexer's key
  cache is whatever that llama.cpp keeps.  It is given the F32 file's trunk alone (a copy without the MTP block: the
  first llama.cpp with NemoChonk takes a file with an MTP block for a draft model only), and every `logits` entry's
  prompt twice: in one decode, and a token a decode.  Each run's logits [T][vocab] against `reference64`: the largest
  difference over the largest |reference64| at most 1e-3, and the same argmax in every row.  llama.cpp's MTP is not
  compared.  Where the reference's indexer had a tie and llama.cpp's own indexer_score ties there too, llama.cpp is
  given the reference's positions (see Llama), so those rows stay held.

--automodel SRC: NVIDIA NeMo Automodel's NemoChonk (SRC a checkout of github.com/NVIDIA-NeMo/Automodel; its
  nemo_automodel/components/models/nemochonk), on the CPU in float32 (SRC's requirements installed: torch,
  transformers).  The model is described as the released params.json, which Automodel's config_dict_from_params
  translates, and the F32 file's tensors are loaded into its modules under their own names (automodel_state): not
  through the released checkpoint's state-dict adapter, which reads every tensor but the router biases as bfloat16.
  Held to the goldens within 1e-4 (the largest difference over the largest |reference|) with the same argmax: the
  trunk's logits of every `logits` entry; the MTP layer's logits over the entries (h_j, t_{j+1}) (`mtp64`: Automodel
  routes the MTP's experts from the pre-attention x0 when the layer has a shortcut norm, Nano, and from ffn_norm(x1)
  without, Flash, and has no (t_0, 0) entry); every case's greedy tokens, in one pass over its prompt and tokens; and
  the draft logits of its rounds with `logits64`, the MTP fed its own outputs as greedy_spec_mtp does.  Where the
  reference's indexer had a tie and Automodel's own scores tie there too, Automodel is given the reference's positions
  (see Automodel), so those rows stay held.

Downloads and outside code stay in their own directories; run this with python -I.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FLAVOURS = ("nano", "flash")
LLAMA_BOUND, AUTOMODEL_BOUND = 1e-3, 1e-4


def goldens(directory: Path, flavour: str) -> dict:
    return json.loads((directory / f"golden_nemochonk_{flavour}.json").read_text(encoding="utf-8"))


def relative(got, want) -> float:
    """The largest difference over the largest |want|."""
    want = np.asarray(want, dtype=np.float64)
    return float(np.max(np.abs(np.asarray(got, dtype=np.float64) - want)) / max(float(np.max(np.abs(want))), 1e-30))


def same_argmax(got, want) -> bool:
    return bool(np.array_equal(np.argmax(np.asarray(got), axis=-1), np.argmax(np.asarray(want), axis=-1)))


class Report:
    def __init__(self):
        self.ok = True

    def line(self, what: str, rel: float, bound: float, argmax: bool, note: str = ""):
        good = rel <= bound and argmax
        self.ok &= good
        print(f"  {what:44s} rel {rel:9.2e} (<= {bound:g})  argmax {'same' if argmax else 'DIFFERENT'}  "
              f"{'ok' if good else 'FAIL'}{'  ' + note if note else ''}", flush=True)

    def rows(self, what: str, got, want, bound: float, cut: int | None):
        """got against want [rows][vocab], held over the rows before cut (all of them when None); the rows from cut
        on (after a tie the other implementation resolved otherwise) are printed and not held."""
        got, want = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
        held = len(want) if cut is None else max(0, min(cut, len(want)))
        if held:
            self.line(what + ("" if held == len(want) else f", rows 0-{held - 1}"), relative(got[:held], want[:held]),
                      bound, same_argmax(got[:held], want[:held]))
        if held < len(want):
            print(f"  {what if not held else '':44s} rows {held}-{len(want) - 1} after the tie: rel "
                  f"{relative(got[held:], want[held:]):.2e}, argmax "
                  f"{'same' if same_argmax(got[held:], want[held:]) else 'different'} (not held)", flush=True)


# -- llama.cpp through ctypes


class LlamaModelParams(ctypes.Structure):
    _fields_ = [("devices", ctypes.c_void_p), ("tensor_buft_overrides", ctypes.c_void_p),
                ("n_gpu_layers", ctypes.c_int32), ("split_mode", ctypes.c_int), ("load_mode", ctypes.c_int),
                ("lazy_mode", ctypes.c_int), ("main_gpu", ctypes.c_int32), ("tensor_split", ctypes.c_void_p),
                ("progress_callback", ctypes.c_void_p), ("progress_callback_user_data", ctypes.c_void_p),
                ("kv_overrides", ctypes.c_void_p), ("vocab_only", ctypes.c_bool), ("check_tensors", ctypes.c_bool),
                ("use_extra_bufts", ctypes.c_bool), ("no_host", ctypes.c_bool), ("no_alloc", ctypes.c_bool),
                ("load_mtp", ctypes.c_bool)]


class LlamaContextParams(ctypes.Structure):
    _fields_ = [("n_ctx", ctypes.c_uint32), ("n_batch", ctypes.c_uint32), ("n_ubatch", ctypes.c_uint32),
                ("n_seq_max", ctypes.c_uint32), ("n_rs_seq", ctypes.c_uint32), ("n_outputs_max", ctypes.c_uint32),
                ("n_outputs_max_per_seq", ctypes.c_uint32), ("n_threads", ctypes.c_int32),
                ("n_threads_batch", ctypes.c_int32), ("ctx_type", ctypes.c_int), ("rope_scaling_type", ctypes.c_int),
                ("pooling_type", ctypes.c_int), ("attention_type", ctypes.c_int), ("flash_attn_type", ctypes.c_int),
                ("rope_freq_base", ctypes.c_float), ("rope_freq_scale", ctypes.c_float),
                ("yarn_ext_factor", ctypes.c_float), ("yarn_attn_factor", ctypes.c_float),
                ("yarn_beta_fast", ctypes.c_float), ("yarn_beta_slow", ctypes.c_float),
                ("yarn_orig_ctx", ctypes.c_uint32), ("cb_eval", ctypes.c_void_p),
                ("cb_eval_user_data", ctypes.c_void_p),
                ("type_k", ctypes.c_int), ("type_v", ctypes.c_int), ("moe_cache_size", ctypes.c_size_t),
                ("moe_cache_cpu_share", ctypes.c_float), ("abort_callback", ctypes.c_void_p),
                ("abort_callback_data", ctypes.c_void_p), ("embeddings", ctypes.c_bool),
                ("offload_kqv", ctypes.c_bool), ("no_perf", ctypes.c_bool), ("op_offload", ctypes.c_bool),
                ("swa_full", ctypes.c_bool), ("kv_unified", ctypes.c_bool), ("samplers", ctypes.c_void_p),
                ("n_samplers", ctypes.c_size_t), ("ctx_other", ctypes.c_void_p)]


class LlamaBatch(ctypes.Structure):
    _fields_ = [("n_tokens", ctypes.c_int32), ("token", ctypes.POINTER(ctypes.c_int32)),
                ("embd", ctypes.POINTER(ctypes.c_float)), ("pos", ctypes.POINTER(ctypes.c_int32)),
                ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
                ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))), ("logits", ctypes.POINTER(ctypes.c_int8))]


class TensorHead(ctypes.Structure):
    """The first fields of ggml.h's ggml_tensor: its type, buffer, sizes and strides."""
    _fields_ = [("type", ctypes.c_int), ("buffer", ctypes.c_void_p), ("ne", ctypes.c_int64 * 4),
                ("nb", ctypes.c_size_t * 4)]


GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I32 = 0, 1, 26
LOG_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
EVAL_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_bool, ctypes.c_void_p)
# llama.cpp's names for what a block selects: an attention block's positions and the indexer scores they are the best
# of (nemochonk.cpp), an MoE's experts (llama-graph.cpp's build_moe_ffn)
SELECTION = re.compile(rb"(indexer_top_k|indexer_score|ffn_moe_topk)-(\d+)")


def library(libdir: Path, name: str) -> ctypes.CDLL:
    file = libdir / ({"win32": f"{name}.dll", "darwin": f"lib{name}.dylib"}.get(sys.platform, f"lib{name}.so"))
    if not file.is_file():
        raise SystemExit(f"--llama-cpp: no {file.name} in {libdir}")
    return ctypes.CDLL(str(file))


class Llama:
    """The few llama.cpp calls a whole-prompt evaluation needs, and what each block selects: the positions an
    attention block's indexer keeps and the experts an MoE routes to, read from the graph's `indexer_top_k-<block>`
    and `ffn_moe_topk-<block>` tensors through the scheduler's eval callback.

    Ties, as Automodel's: where the reference's indexer boundary fell between equal scores (`ties`) and llama.cpp kept
    other positions, the callback writes the reference's positions into `indexer_top_k-<block>` before the graph goes
    on when llama.cpp's own `indexer_score-<block>` of every position the two differ in are equal (counted in
    `aligned`): either set is the indexer's answer there, and the rows after stay comparable."""

    def __init__(self, libdir: Path, threads: int):
        if hasattr(os, "add_dll_directory"):
            self._dll_dir = os.add_dll_directory(str(libdir))  # ggml*.dll beside llama.dll
        self.lib = lib = library(libdir, "llama")
        self.ggml = ggml = library(libdir, "ggml-base")
        ggml.ggml_get_name.argtypes = [ctypes.c_void_p]
        ggml.ggml_get_name.restype = ctypes.c_char_p
        ggml.ggml_backend_tensor_get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        ggml.ggml_backend_tensor_set.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        self.threads = threads
        self.log: list[str] = []
        self.selected: dict[tuple[str, int, int], tuple[int, ...]] = {}  # (kind, block, position) -> chosen
        self.ties: dict[tuple[int, int], tuple[int, ...]] = {}  # (block, position) -> the reference's at a tie
        self.aligned = 0
        self._scores: dict[int, np.ndarray] = {}  # block -> the decode's indexer scores [row][cell]
        self._first, self._error = 0, None
        self._log_cb = LOG_CALLBACK(lambda level, text, _: self.log.append(text.decode("utf-8", "replace")))
        self._eval_cb = EVAL_CALLBACK(self._observe)
        lib.llama_log_set.argtypes = [LOG_CALLBACK, ctypes.c_void_p]
        lib.llama_log_set(self._log_cb, None)
        lib.llama_model_default_params.restype = LlamaModelParams
        lib.llama_context_default_params.restype = LlamaContextParams
        lib.llama_model_load_from_file.argtypes = [ctypes.c_char_p, LlamaModelParams]
        lib.llama_model_load_from_file.restype = ctypes.c_void_p
        lib.llama_init_from_model.argtypes = [ctypes.c_void_p, LlamaContextParams]
        lib.llama_init_from_model.restype = ctypes.c_void_p
        lib.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
        lib.llama_model_get_vocab.restype = ctypes.c_void_p
        lib.llama_vocab_n_tokens.argtypes = [ctypes.c_void_p]
        lib.llama_vocab_n_tokens.restype = ctypes.c_int32
        lib.llama_batch_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.llama_batch_init.restype = LlamaBatch
        lib.llama_batch_free.argtypes = [LlamaBatch]
        lib.llama_decode.argtypes = [ctypes.c_void_p, LlamaBatch]
        lib.llama_decode.restype = ctypes.c_int32
        lib.llama_get_logits_ith.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.llama_get_logits_ith.restype = ctypes.POINTER(ctypes.c_float)
        for name in ("llama_free", "llama_model_free"):
            getattr(lib, name).argtypes = [ctypes.c_void_p]
        lib.llama_backend_init()
        self._check_layout()

    def _check_layout(self):
        """The defaults llama.cpp's own functions fill in, read through the structs declared here: a library whose
        structs are laid out otherwise reads as other values and is refused."""
        m, c = self.lib.llama_model_default_params(), self.lib.llama_context_default_params()
        want_m = dict(n_gpu_layers=-1, main_gpu=0, vocab_only=False, check_tensors=False, use_extra_bufts=True,
                      no_host=False, no_alloc=False, load_mtp=False)
        want_c = dict(n_ctx=512, n_batch=2048, n_ubatch=512, n_seq_max=1, n_rs_seq=0, n_outputs_max=0,
                      n_outputs_max_per_seq=1, rope_freq_base=0.0, rope_freq_scale=0.0, yarn_ext_factor=-1.0,
                      yarn_attn_factor=-1.0, yarn_beta_fast=-1.0, yarn_beta_slow=-1.0, yarn_orig_ctx=0,
                      type_k=GGML_TYPE_F16, type_v=GGML_TYPE_F16, moe_cache_size=0, moe_cache_cpu_share=0.0,
                      embeddings=False, offload_kqv=True, no_perf=True, op_offload=True, swa_full=True,
                      kv_unified=False, n_samplers=0)
        bad = [f"{k} {getattr(m, k)!r}" for k, v in want_m.items() if getattr(m, k) != v] + \
              [f"{k} {getattr(c, k)!r}" for k, v in want_c.items() if getattr(c, k) != v]
        if m.devices or m.tensor_split or c.cb_eval or c.samplers or c.ctx_other:
            bad.append("a pointer default that is not NULL")
        if bad:
            raise SystemExit("--llama-cpp: this library's llama_model_params / llama_context_params are not laid out "
                             "as llama.h has them at 80ca635e1 and 075e6c75d (defaults read as: "
                             + ", ".join(bad) + ")")

    def expect(self, trace) -> None:
        """The next run's reference trace: its index ties."""
        self.aligned = 0
        self.ties = {(block, position): tuple(sorted(chosen)) for block, position, chosen, gap in trace.index
                     if gap == 0.0}

    def note(self) -> str:
        return f"{self.aligned} tie(s) at equal llama.cpp scores given the reference's positions" \
            if self.aligned else ""

    def _rows(self, tensor, name: bytes, ggml_type: int, dtype) -> tuple[list[int], np.ndarray]:
        """A tensor's rows (runs along its first dimension, each contiguous) as the backend holds them, and each row's
        byte offset in it."""
        head = TensorHead.from_address(tensor)
        if head.type != ggml_type or head.nb[0] != 4:
            raise ValueError(f"llama.cpp's {name.decode()} is not a {np.dtype(dtype).name} tensor here")
        k, ne, nb = head.ne[0], tuple(head.ne)[1:], tuple(head.nb)[1:]
        size = 4 * k + sum((n - 1) * b for n, b in zip(ne, nb))
        raw = np.empty(size, dtype=np.uint8)
        self.ggml.ggml_backend_tensor_get(tensor, raw.ctypes.data, 0, size)
        offsets = [i3 * nb[2] + i2 * nb[1] + i1 * nb[0]
                   for i3 in range(ne[2]) for i2 in range(ne[1]) for i1 in range(ne[0])]
        return offsets, np.array([raw[o:o + 4 * k].view(dtype) for o in offsets])

    def _kept(self, tensor, block: int, position: int, row: int, offset: int, kept: tuple[int, ...]):
        """What block's indexer keeps at a row: llama.cpp's choice, or at a tie of the reference's where llama.cpp's
        own scores of the positions the two differ in are equal, the reference's, written over llama.cpp's."""
        want, scores = self.ties.get((block, position)), self._scores.get(block)
        if want is None or kept == want or scores is None or len(want) != len(kept):
            return kept
        if len({float(scores[row][i]) for i in set(kept) ^ set(want)}) != 1:
            return kept
        ids = np.array(want, dtype=np.int32)
        self.ggml.ggml_backend_tensor_set(tensor, ids.ctypes.data, offset, ids.nbytes)
        self.aligned += 1
        return want

    def _observe(self, tensor, ask, _):
        name = SELECTION.fullmatch(self.ggml.ggml_get_name(tensor) or b"")
        if ask or not name:
            return bool(name) if ask else True
        try:
            block = int(name[2])
            if name[1] == b"indexer_score":  # before its top_k in the graph
                self._scores[block] = self._rows(tensor, name[0], GGML_TYPE_F32, np.float32)[1]
                return True
            offsets, rows = self._rows(tensor, name[0], GGML_TYPE_I32, np.int32)
            kind = "index" if name[1] == b"indexer_top_k" else "experts"
            for r, ids in enumerate(rows):
                kept, position = tuple(sorted(int(i) for i in ids)), self._first + r
                if kind == "index":
                    kept = self._kept(tensor, block, position, r, offsets[r], kept)
                self.selected[(kind, block, position)] = kept
        except Exception as e:  # an exception cannot cross the C caller: kept, raised after the decode
            self._error = e
        return True

    def load(self, path: Path):
        params = self.lib.llama_model_default_params()
        params.n_gpu_layers = 0
        model = self.lib.llama_model_load_from_file(str(path).encode("utf-8"), params)
        if not model:
            raise SystemExit(f"llama.cpp could not load {path}:\n" + "".join(self.log[-30:]))
        return model

    def logits(self, model, tokens: list[int], step: int) -> np.ndarray:
        """Every position's logits of tokens from a fresh context, `step` tokens a decode (float32 K/V, CPU)."""
        vocab = self.lib.llama_vocab_n_tokens(self.lib.llama_model_get_vocab(model))
        params = self.lib.llama_context_default_params()
        params.n_ctx = max(256, len(tokens))
        params.n_batch = params.n_ubatch = max(64, len(tokens))
        params.n_outputs_max = params.n_outputs_max_per_seq = 0  # every row's logits
        params.n_threads = params.n_threads_batch = self.threads
        params.type_k = params.type_v = GGML_TYPE_F32
        params.offload_kqv = params.op_offload = False
        params.cb_eval = ctypes.cast(self._eval_cb, ctypes.c_void_p)
        self.selected.clear()
        self._scores.clear()
        ctx = self.lib.llama_init_from_model(model, params)
        if not ctx:
            raise SystemExit("llama.cpp could not make a context:\n" + "".join(self.log[-30:]))
        rows = []
        try:
            batch = self.lib.llama_batch_init(step, 0, 1)
            try:
                for first in range(0, len(tokens), step):
                    part = tokens[first:first + step]
                    batch.n_tokens, self._first = len(part), first
                    for i, token in enumerate(part):
                        batch.token[i], batch.pos[i], batch.n_seq_id[i] = token, first + i, 1
                        batch.seq_id[i][0], batch.logits[i] = 0, 1
                    if (code := self.lib.llama_decode(ctx, batch)) != 0:
                        raise SystemExit(f"llama_decode returned {code}:\n" + "".join(self.log[-30:]))
                    if self._error:
                        raise SystemExit(f"reading llama.cpp's selections: {self._error}")
                    for i in range(len(part)):
                        rows.append(np.ctypeslib.as_array(self.lib.llama_get_logits_ith(ctx, i), (vocab,)).copy())
            finally:
                self.lib.llama_batch_free(batch)
        finally:
            self.lib.llama_free(ctx)
        return np.array(rows, dtype=np.float64)


def trunk_copy(src: Path, dst: Path) -> int:
    """src without its MTP block, as a model file llama.cpp loads as one: block_count and the per-block arrays as
    long as the trunk, no nextn_predict_layers, none of the MTP block's tensors.  Returns the trunk's blocks."""
    import gguf

    reader = gguf.GGUFReader(str(src))
    arch = reader.fields["general.architecture"].contents()
    blocks = int(reader.fields[f"{arch}.block_count"].contents())
    nextn = reader.fields.get(f"{arch}.nextn_predict_layers")
    trunk = blocks - (int(nextn.contents()) if nextn else 0)
    writer = gguf.GGUFWriter(str(dst), arch)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name in ("general.architecture", f"{arch}.nextn_predict_layers"):
            continue
        value, kind = field.contents(), field.types[0]
        if name == f"{arch}.block_count":
            value = trunk
        elif kind == gguf.GGUFValueType.ARRAY and name.startswith(arch + ".") and len(value) == blocks:
            value = value[:trunk]
        writer.add_key_value(name, value, kind, field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None)
    for tensor in reader.tensors:
        if tensor.name.startswith("blk.") and int(tensor.name.split(".")[1]) >= trunk:
            continue
        if tensor.tensor_type != gguf.GGMLQuantizationType.F32:
            raise SystemExit(f"{src}: {tensor.name} is not F32")
        writer.add_tensor(tensor.name, np.array(tensor.data))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return trunk


def reference():
    sys.path.insert(0, str(ROOT / "python" / "reference"))
    from flyx_ref import nemochonk

    return nemochonk


def selections(selected: dict, trace, what: str, report: Report, after: int | None = None,
               note: str = "") -> int | None:
    """Another implementation's selections ((kind, block, position) -> the sorted positions or experts) against the
    reference's, row by row and block by block: the positions an attention block's indexer keeps where more than top_k
    are visible, and the experts each MoE routes to.  They must be the same sets, except at a row whose boundary fell
    between equal scores (the reference takes the lower position or expert; ggml's top_k sorts with std::partial_sort
    and torch.topk promises no order, so equal scores fall either way), and from such a row on: every later row reads
    what it changed.  after: the position from which the inputs already differ.  Returns the first position whose rows
    are not held (None: all are)."""
    records = [(kind, *record) for kind, records in (("index", trace.index), ("experts", trace.experts))
               for record in records]

    def other(kind, block, position):
        return selected.get((kind, block, position))

    first_tie = min((position for kind, block, position, chosen, gap in records
                     if gap == 0.0 and other(kind, block, position) not in (None, tuple(sorted(chosen)))), default=None)
    cut = min((c for c in (first_tie, after) if c is not None), default=None)
    wrong, counts = [], {}
    for which in ("index", "experts"):
        same = total = later = 0
        for kind, block, position, chosen, gap in records:
            if kind != which:
                continue
            total += 1
            if other(kind, block, position) == tuple(sorted(chosen)):
                same += 1
            elif cut is not None and position >= cut:
                later += 1
            else:
                wrong.append((kind, block, position, other(kind, block, position), tuple(sorted(chosen))))
        counts[which] = f"{same}/{total}" + (f" ({later} not held)" if later else "")
    good = not wrong
    report.ok &= good
    why = "" if cut is None else f"; from position {cut} not held (" + (
        "a tie resolved otherwise" if cut == first_tie else "its inputs differ") + ")"
    print(f"  {what:44s} selections as the reference's: positions {counts['index']}, experts {counts['experts']}"
          + why + (f"; {note}" if note else "") + ("" if good else f"  FAIL {wrong[:3]}"), flush=True)
    return cut


def check_llama_cpp(libdir: Path, directory: Path, threads: int) -> bool:
    nc = reference()
    llama = Llama(libdir, threads)
    report = Report()
    with tempfile.TemporaryDirectory(prefix="nemochonk_external_") as work:
        for flavour in FLAVOURS:
            golden = goldens(directory, flavour)
            source = directory / golden["files"]["F32"][0]
            model64 = nc.load(source)
            trunk = Path(work) / f"trunk-{source.name}"
            blocks = trunk_copy(source, trunk)
            llama.log.clear()
            model = llama.load(trunk)
            print(f"[llama.cpp] {flavour}: {source.name}'s trunk ({blocks} blocks)", flush=True)
            try:
                for entry in golden["logits"]:
                    prompt, want = entry["prompt"], np.asarray(entry["reference64"])
                    trace = nc.Trace()
                    if relative(model64.forward(prompt, model64.new_state(), trace)[0], want) > 1e-12:
                        raise SystemExit(f"{directory}'s goldens are not this tree's reference's: make them again")
                    for step, how in ((len(prompt), "one decode"), (1, "a token a decode")):
                        what = f"{len(prompt)} tokens, {how}"
                        llama.expect(trace)
                        got = llama.logits(model, prompt, step)
                        cut = selections(llama.selected, trace, what, report, note=llama.note())
                        report.rows(what, got, want, LLAMA_BOUND, cut)
            finally:
                llama.lib.llama_model_free(model)
    return report.ok


# -- NVIDIA NeMo Automodel

# The retention's largest forgetting in Automodel's stream gains (1 - max_forget sigmoid(-logit)): any value above the
# files' largest 1 - rho describes their retentions
MAX_FORGET = 0.25


def automodel_layers(cfg) -> list[tuple[str, int]]:
    """Automodel's layers of the trunk: (sublayer kind, GGUF block) each.  A block `M-` is two of its layers (the GDP
    mixer, then the MLP), `M`, `*E` and `ME` one each; it has no attention without experts."""
    layers = []
    for b in range(cfg.n_layer):
        kind = cfg.kind(b)
        if kind == "M-":
            layers += [("M", b), ("-", b)]
        elif kind in ("M", "*E", "ME"):
            layers.append((kind, b))
        else:
            raise SystemExit(f"--automodel: block {b} is {kind!r}, which Automodel's NemoChonk does not build")
    return layers


def automodel_params(nc, cfg, pattern: str, mtp_shortcut: bool) -> dict:
    """The model described as the released checkpoint's params.json, which Automodel's config_dict_from_params
    translates into its configuration (the vision encoder's entries are required and unused: no tower is built)."""
    dense = {cfg.ffn_length[b] for b in range(cfg.n_layer) if cfg.dense(b)}
    width = {cfg.expert_ffn_length[b] for b in range(cfg.n_layer + cfg.n_nextn) if cfg.moe(b)}
    if len(dense) > 1 or len(width) != 1 or cfg.n_nextn != 1:
        raise SystemExit("--automodel: dense FFNs of different widths, experts of different widths or no MTP block")
    dsa = {"topk": cfg.idx_top_k, "n_heads": cfg.idx_heads, "head_dim": cfg.idx_dim, "rope_head_dim": 0,
           "match_nope": True, "ssmax_scaling": False, "norm_eps": cfg.eps_ln, "sharing": None,
           "fp8_indexer": True, "fp8_kv_cache": False}  # the released value: Automodel scores in its own dtype
    return {
        "dim": cfg.n_embd, "n_layers": len(pattern), "head_dim": cfg.head_dim,
        "hidden_dim": dense.pop() if dense else 0, "n_heads": cfg.n_head, "n_kv_heads": 1, "rope_theta": 10000.0,
        "norm_eps": cfg.eps_rms,
        "vocab_size": cfg.n_vocab, "tied_embeddings": False, "max_position_embeddings": 4096,
        "ragged_attention": None, "nope": "nope", "softmax_tanh_gating": None, "llama_4_scaling": None,
        "q_lora_rank": None, "qk_rope_head_dim": None, "qk_nope_head_dim": None, "kv_lora_rank": None,
        "v_head_dim": None, "ssmax_scaling": False, "lerope": False, "dsa": dsa, "yarn": None, "kv_sharing": None,
        "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 0,
                "num_experts": cfg.n_expert, "num_experts_per_tok": cfg.n_expert_used, "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1, "routed_scale": cfg.expert_weights_scale,
                "expert_hidden_dim": width.pop(), "num_shared_experts": 1, "expert_latent_dim": cfg.latent,
                "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": True,
                "router_bias_space": "logit" if cfg.bias_on_logits else "score"},
        "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
                           "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,
                           "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 64,
                           "num_channels": 3, "image_size": 64, "max_image_size": 64, "patch_size": 4,
                           "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": True, "adapter_bias": False,
                           "projector_gelu_tanh_approximate": True},
        "mtp": {"n_layers": 1, "depth": 1, "ragged_attention": None, "target_activation_layers": "-1",
                "norm_strategy": "megatron", "dspark": None, "is_moe": True, "nope": "nope",
                "shortcut_moe": mtp_shortcut, "dsa": dict(dsa)},
        "hybrid_layer_pattern": pattern, "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": nc.ACT_CLAMP, "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": cfg.ssm_heads, "n_v_heads": cfg.ssm_heads, "qk_head_dim": cfg.ssm_dk,
                "v_head_dim": cfg.ssm_dv, "conv_kernel_size": cfg.conv_kernel, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": cfg.decay_min if cfg.decay_min < 0 else None},
                "num_householder": nc.UPDATES},
        "residual": {"residual_discount": None,
                     "wide_residual": {"num_residuals": cfg.n_stream, "wide_embedding": False, "write_init_scale": 1.0,
                                       "retention": {"init": 0.99, "max_forget": MAX_FORGET}}},
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def _logit(p, name: str):
    p = np.asarray(p, dtype=np.float64)
    if np.any(p <= 0) or np.any(p >= 1):
        raise SystemExit(f"--automodel: {name} is not a sigmoid's value (0 < x < 1): Automodel cannot hold it")
    return np.log(p) - np.log1p(-p)


def automodel_state(nc, w: dict, cfg, layers, mtp_shortcut: bool) -> dict:
    """The GGUF tensors (float64 arrays in the reference's shapes) as Automodel's NemoChonkForCausalLM names and lays
    them out: a GDP mixer's projections in one in_proj (gate | v | k | q | beta | alpha, the k, v and beta rows
    update-major in both), its convolution's channels v | k | q (the GGUF's q | k | v), A_log = log(-ssm_a); a stream
    read r as its logit, a write w as logit(w / 2), a retention rho as -logit((1 - rho) / MAX_FORGET); the experts
    as [expert, in, out]."""
    state = {}
    lm = "model.language_model."
    H, DK, DV, U = cfg.ssm_heads, cfg.ssm_dk, cfg.ssm_dv, nc.UPDATES

    def put(name, value):
        state[name] = np.asarray(value, dtype=np.float64)

    def read(name):
        return _logit(w[name], name)

    def branch(prefix, b, which):
        p = f"blk.{b}.hc_{which}_"
        rho, write = np.diag(w[p + "mix.weight"]), w[p + "write.weight"]
        put(prefix + "read_logit", read(p + "read.weight"))
        put(prefix + "write_logit", _logit(write / 2, p + "write.weight / 2"))
        put(prefix + "retention_logit", -_logit((1 - rho) / MAX_FORGET, f"(1 - {p}mix.weight) / {MAX_FORGET}"))

    def gdp(prefix, b):
        p = f"blk.{b}."
        taps, q, k = w[p + "ssm_conv1d.weight"], H * DK, U * H * DK
        put(prefix + "in_proj.weight", np.concatenate([w[p + n + ".weight"] for n in (
            "attn_gate", "attn_v", "attn_k", "attn_q", "ssm_beta", "ssm_alpha")]))
        put(prefix + "conv1d.weight", np.concatenate([taps[q + k:], taps[q:q + k], taps[:q]])[:, None, :])
        put(prefix + "_fp32_params.dt_bias", w[p + "ssm_dt.bias"])
        put(prefix + "_fp32_params.A_log", np.log(-w[p + "ssm_a.weight"]))
        put(prefix + "norm.weight", w[p + "ssm_norm.weight"])
        put(prefix + "out_proj.weight", w[p + "attn_output.weight"])

    def attention(prefix, b):
        p = f"blk.{b}."
        for ours, theirs in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"),
                             ("attn_output", "o_proj"), ("indexer.attn_q_b", "indexer.wq_b"),
                             ("indexer.attn_k", "indexer.wk"), ("indexer.proj", "indexer.weights_proj")):
            put(f"{prefix}{theirs}.weight", w[f"{p}{ours}.weight"])
        for ours, theirs in (("indexer.q_norm", "indexer.q_input_norm"), ("indexer.k_norm", "indexer.k_norm")):
            put(f"{prefix}{theirs}.weight", w[f"{p}{ours}.weight"])
            put(f"{prefix}{theirs}.bias", w[f"{p}{ours}.bias"])

    def moe(prefix, b):
        p = f"blk.{b}."
        for ours, theirs in (("ffn_gate_inp.weight", "gate.weight"),
                             ("exp_probs_b.bias", "gate.e_score_correction_bias"),
                             ("ffn_latent_down.weight", "fc1_latent_proj.weight"),
                             ("ffn_latent_up.weight", "fc2_latent_proj.weight"),
                             ("ffn_routed_norm.weight", "fc2_norm.weight"),
                             ("ffn_up_shexp.weight", "shared_experts.up_proj.weight"),
                             ("ffn_down_shexp.weight", "shared_experts.down_proj.weight")):
            put(prefix + theirs, w[p + ours])
        put(prefix + "experts.gate_and_up_projs", w[p + "ffn_up_exps.weight"].transpose(0, 2, 1))
        put(prefix + "experts.down_projs", w[p + "ffn_down_exps.weight"].transpose(0, 2, 1))

    for i, (kind, b) in enumerate(layers):
        layer, p = f"{lm}layers.{i}.", f"blk.{b}."
        if kind == "M":
            put(layer + "input_layernorm.weight", w[p + "attn_norm.weight"])
            gdp(layer + "mixer.", b)
            branch(layer + "residual_connection.", b, "attn")
        elif kind == "-":
            put(layer + "input_layernorm.weight", w[p + "ffn_norm.weight"])
            put(layer + "mlp.up_proj.weight", w[p + "ffn_up.weight"])
            put(layer + "mlp.down_proj.weight", w[p + "ffn_down.weight"])
            branch(layer + "residual_connection.", b, "ffn")
        else:  # a mixer and its shortcut MoE
            put(layer + "shortcut_read.logit", read(p + "hc_moe_read.weight"))
            put(layer + "shortcut_input_layernorm.weight", w[p + "ffn_pre_exp_norm.weight"])
            put(layer + "input_layernorm.weight", w[p + "attn_norm.weight"])
            (attention(layer + "self_attn.", b) if kind == "*E" else gdp(layer + "mixer.", b))
            branch(layer + "mixer_residual_connection.", b, "attn")
            put(layer + "pre_moe_layernorm.weight", w[p + "ffn_norm.weight"])
            moe(layer + "moe.", b)
            branch(layer + "moe_residual_connection.", b, "ffn")
    put(lm + "embed_tokens.weight", w["token_embd.weight"])
    put(lm + "residual_readout.logit", read("hc_head_read.weight"))
    put(lm + "norm.weight", w["output_norm.weight"])
    put("lm_head.weight", w["output.weight"])
    layer, p = "mtp.layers.0.", f"blk.{cfg.n_layer}."
    for ours, theirs in (("nextn.enorm", "enorm"), ("nextn.hnorm", "hnorm"), ("nextn.eh_proj", "eh_proj"),
                         ("attn_norm", "input_layernorm"), ("ffn_norm", "pre_moe_layernorm"),
                         ("nextn.shared_head_norm", "final_layernorm")) + \
            ((("ffn_pre_exp_norm", "shortcut_input_layernorm"),) if mtp_shortcut else ()):
        put(f"{layer}{theirs}.weight", w[f"{p}{ours}.weight"])
    attention(layer + "self_attn.", cfg.n_layer)
    moe(layer + "moe.", cfg.n_layer)
    return state


class Automodel:
    """NemoChonkForCausalLM of NVIDIA NeMo Automodel in float32 on the CPU, built from the reference's description of
    a GGUF file and loaded with its tensors; and what each block selects, read with forward hooks: the positions an
    attention's indexer keeps (its output, -1 where unused) and the experts a router picks (its second output).

    Ties: where the reference's indexer boundary fell between equal scores (`ties`, (block, position) -> the positions
    it kept, the lower ones) and Automodel kept others, the hook gives Automodel the reference's positions when its own
    scores of every position the two differ in are equal (counted in `aligned`): either set is the indexer's answer
    there, and the rows after stay comparable.  Anything else is left as Automodel chose it."""

    def __init__(self, src: Path, nc, model64):
        sys.path.insert(0, str(src))
        import torch
        from nemo_automodel.components.models.common import BackendConfig
        from nemo_automodel.components.models.nemochonk.config import NemoChonkConfig, config_dict_from_params
        from nemo_automodel.components.models.nemochonk.model import NemoChonkForCausalLM

        self.torch = torch
        cfg = model64.cfg
        layers = automodel_layers(cfg)
        pattern = "".join(kind for kind, _ in layers)
        config = config_dict_from_params(automodel_params(nc, cfg, pattern, model64.mtp_shortcut))
        config["dtype"] = "float32"
        config = NemoChonkConfig(**config)
        want = ["shortcut_moe_attn" if k == "*E" else "shortcut_moe_gdp" if k == "ME" else
                "linear_attention" if k == "M" else "mlp" for k, _ in layers]
        if list(config.text_config.layer_types) != want:
            raise SystemExit(f"--automodel: Automodel reads the pattern {pattern} as {config.text_config.layer_types}")
        backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", experts="torch", dispatcher="torch",
                                gated_delta_product="torch", enable_hf_state_dict_adapter=False)
        self.model = model = NemoChonkForCausalLM(config, backend).eval()
        weights = automodel_state(nc, model64.w, cfg, layers, model64.mtp_shortcut)
        model.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in weights.items()}, strict=True)
        bad = [k for k, v in model.state_dict().items() if v.dtype != torch.float32]
        if bad:
            raise SystemExit(f"--automodel: tensors not float32 in the built model: {bad[:4]}")
        self.embed = model.model.language_model.embed_tokens
        self.mtp = model.mtp.layers[0]
        self.selected: dict[tuple[str, int, int], tuple[int, ...]] = {}
        self.ties: dict[tuple[int, int], tuple[int, ...]] = {}
        self.aligned = 0
        blocks = [(model.model.language_model.layers[str(i)], b) for i, (kind, b) in enumerate(layers) if "E" in kind]
        for module, block in blocks + [(self.mtp, cfg.n_layer)]:
            if hasattr(module, "self_attn"):
                module.self_attn.indexer.register_forward_hook(self._index_hook(block))
            module.moe.gate.register_forward_hook(self._experts_hook(block))

    def expect(self, trace) -> None:
        """The next pass's reference trace: its index ties, and a fresh record of what Automodel selects."""
        self.selected.clear()
        self.aligned = 0
        self.ties = {(block, position): tuple(sorted(chosen)) for block, position, chosen, gap in trace.index
                     if gap == 0.0}

    def _index_hook(self, block: int):
        def hook(module, inputs, output):
            rows = output[0]  # [sequence, top_k]: one row of positions a query
            for position, ids in enumerate(rows.tolist()):
                kept, want = tuple(sorted(i for i in ids if i >= 0)), self.ties.get((block, position))
                if want is not None and kept != want:
                    query, key = module.project(inputs[0])
                    with self.torch.autocast(device_type="cpu", enabled=False):
                        score = module.scores(query[:, position:position + 1], key.float().transpose(-1, -2))[0, 0]
                    if len({float(score[i]) for i in set(kept) ^ set(want)}) == 1:
                        rows[position] = self.torch.tensor(want, dtype=rows.dtype)
                        kept = want
                        self.aligned += 1
                self.selected[("index", block, position)] = kept
            return output
        return hook

    def _experts_hook(self, block: int):
        def hook(_module, _inputs, output):
            for position, ids in enumerate(output[1].tolist()):
                self.selected[("experts", block, position)] = tuple(sorted(ids))
        return hook

    def note(self) -> str:
        return f"{self.aligned} tie(s) at equal Automodel scores given the reference's positions" \
            if self.aligned else ""

    def forward(self, tokens) -> tuple[np.ndarray, object]:
        """The trunk's logits [T][vocab] (float64) and its hidden (a float32 tensor [T][dim], what the MTP reads)."""
        with self.torch.no_grad():
            out = self.model(self.torch.tensor([list(tokens)]))
        return out.logits[0].double().numpy(), out.hidden_states[0]

    def mtp_rows(self, hiddens, tokens) -> tuple[np.ndarray, object]:
        """The MTP layer over the entries (hiddens[j], tokens[j]) from the first: logits [T][vocab] and outputs g."""
        with self.torch.no_grad():
            g = self.mtp(hiddens[None], embed_input=self.embed(self.torch.tensor([list(tokens)])))
            return self.model.lm_head(g)[0].double().numpy(), g[0]


def check_automodel(src: Path, directory: Path) -> bool:
    nc = reference()
    report = Report()
    for flavour in FLAVOURS:
        golden = goldens(directory, flavour)
        source = directory / golden["files"]["F32"][0]
        model64 = nc.load(source)
        am = Automodel(src, nc, model64)
        print(f"[automodel] {flavour}: {source.name}, the MTP routed from "
              f"{'the pre-attention x0' if model64.mtp_shortcut else 'ffn_norm(x1)'}", flush=True)
        for entry in golden["logits"]:
            prompt, want = entry["prompt"], np.asarray(entry["reference64"])
            trace, mtrace = nc.Trace(), nc.Trace()
            logits64, hidden64 = model64.forward(prompt, model64.new_state(), trace)
            mtp64 = model64.mtp_forward(model64.new_state(), prompt[1:], hidden64[:-1], mtrace)[0]
            if relative(logits64, want) > 1e-12 or relative(mtp64, entry["mtp64"]) > 1e-12:
                raise SystemExit(f"{directory}'s goldens are not this tree's reference's: make them again")
            what = f"{len(prompt)} tokens, trunk"
            am.expect(trace)
            got, hidden = am.forward(prompt)
            cut = selections(am.selected, trace, what, report, note=am.note())
            report.rows(what, got, want, AUTOMODEL_BOUND, cut)
            # the MTP over the entries (h_j, t_{j+1}), j = 0 .. T - 2, and no (t_0, 0) entry before them
            what = f"{len(prompt)} tokens, MTP over (h_j, t_j+1)"
            am.expect(mtrace)
            got = am.mtp_rows(hidden[:-1], prompt[1:])[0]
            report.rows(what, got, entry["mtp64"], AUTOMODEL_BOUND,
                        selections(am.selected, mtrace, what, report, after=cut, note=am.note()))
        for number, case in enumerate(golden["cases"]):
            # the case's prompt and greedy tokens in one pass: the tokens again, and the hiddens the MTP reads
            sequence = list(case["prompt"]) + list(case["tokens"])
            trace = nc.Trace()
            hidden64 = model64.forward(sequence, model64.new_state(), trace)[1]
            what = f"case {number}: {len(case['prompt'])} + {len(case['tokens'])} tokens, trunk"
            am.expect(trace)
            got, hidden = am.forward(sequence)
            cut = selections(am.selected, trace, what, report, note=am.note())
            first = len(case["prompt"]) - 1
            rows = range(first, first + len(case["tokens"]))
            held = [r for r in rows if cut is None or r < cut]
            same = sum(int(np.argmax(got[r])) == sequence[r + 1] for r in held)
            report.ok &= same == len(held)
            print(f"  {what:44s} greedy tokens as the goldens': {same}/{len(held)}"
                  + ("" if len(held) == len(rows) else f" (rows from {cut} not held)")
                  + ("  ok" if same == len(held) else "  FAIL"), flush=True)
            for r in (r for r in case["mtp_rounds"] if "logits64" in r):
                p, steps = r["pos"], len(r["drafts"])
                if r["anchor"] != sequence[p]:
                    raise SystemExit(f"case {number}: the round at {p} has another anchor than the tokens'")
                # the MTP's context entries (h_j, t_{j+1}) for j < p - 1, then the draft steps (h_{p-1}, anchor),
                # (g_1, d_1), (g_2, d_2) at positions p - 1, p, p + 1, each step's output g feeding the next
                mtrace, mstate = nc.Trace(), model64.new_state()
                model64.mtp_forward(mstate, sequence[1:p], hidden64[:p - 1])
                rows64, token, h = [], r["anchor"], hidden64[p - 1]
                for i in range(steps):
                    row, g = model64.mtp_forward(mstate, [token], h[None], mtrace)
                    rows64.append(row[0])
                    token, h = r["drafts"][i], g[0]
                if relative(rows64, r["logits64"]) > 1e-9:
                    raise SystemExit(f"{directory}'s goldens are not this tree's reference's: make them again")
                hiddens, tokens, got = hidden[:p], sequence[1:p] + [r["anchor"]], []
                am.expect(mtrace)
                for i in range(steps):
                    logits, g = am.mtp_rows(hiddens, tokens)
                    got.append(logits[-1])
                    hiddens, tokens = am.torch.cat([hiddens, g[-1:]]), tokens + [r["drafts"][i]]
                what = f"case {number}: draft round at {p}"
                after = p - 1 if cut is not None and cut <= p - 1 else None
                mcut = selections(am.selected, mtrace, what, report, after=after, note=am.note())
                report.rows(what, got, r["logits64"], AUTOMODEL_BOUND, None if mcut is None else max(0, mcut - (p - 1)))
    return report.ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--llama-cpp", metavar=("LIBDIR", "DIR"), nargs=2, type=Path)
    ap.add_argument("--automodel", metavar=("SRC", "DIR"), nargs=2, type=Path)
    ap.add_argument("--threads", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)),
                    help="llama.cpp's threads (default %(default)s)")
    a = ap.parse_args()
    if not (a.llama_cpp or a.automodel):
        ap.error("give --llama-cpp LIBDIR DIR or --automodel SRC DIR")
    ok = True
    if a.llama_cpp:
        ok &= check_llama_cpp(a.llama_cpp[0].resolve(), a.llama_cpp[1].resolve(), a.threads)
    if a.automodel:
        ok &= check_automodel(a.automodel[0].resolve(), a.automodel[1].resolve())
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
