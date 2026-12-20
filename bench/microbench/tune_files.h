// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The matrices of a model file, for the tuner (tune.cu; read in tune_files.cpp).
#pragma once

#include <string>
#include <vector>

namespace flyx::bench {

struct FileMatrix {
  int dtype, N, K;   // flyx_dtype, the matrix's rows (output columns) and K
  std::string name;  // source tensor or stacked-group name (for comments and tests)
};
// The 2-D GEMM matrices of a model or standalone drafter file (GGUF, .flyx, or drafter directory), stacked per layer
// as the CUDA backend executes them (q|[gate]|k|v, gate|up, GDN qkv|z|b|a, shared expert gate|up, QSA indexer q|k,
// DFlash2/DSpine cross-layer context k|v, and conditional stacks when formats agree).  Non-GEMM 2-D tensors (untied
// embeddings, lookup tables, quantization scales, biases, conv kernels) are excluded.
// False and *err: the file could not be read.
bool file_matrices(const std::string& path, std::vector<FileMatrix>* out, std::string* err);

struct FileExperts {
  int dtype, n_experts, N, K, top_k;  // flyx_dtype, experts, an expert's rows (gate and up: 2 x intermediate), K, and
                                      // the experts a token takes
};
// The gate|up expert matrices of a GGUF file's MoE layers (blk.*.ffn_gate_up_exps.weight: experts x 2 intermediate x
// hidden, as models/inkling2 reads them; or ffn_gate_exps and ffn_up_exps apart, gpt-oss's, as the pair the engine
// stacks), the experts a token takes from <arch>.expert_used_count.
// False and *err: the file could not be read, or it has such matrices and not that key.
bool file_experts(const std::string& path, std::vector<FileExperts>* out, std::string* err);

// Parse a CLI GEMM shape token: `NxK` (takes default_fmt: 0 bf16, 1 nvfp4), `bf16:NxK`, or `nvfp4:NxK`
// (case-insensitive prefix).  Returns false if `arg` is not a shape token (e.g., a file path or family list).
// Returns true if `arg` is a shape token; on bad dimensions or K alignment, *err is set non-empty.
bool parse_gemm_shape_arg(const std::string& arg, int default_fmt, int* fmt, int* N, int* K, std::string* err);

// Role label from a tensor or stacked-group name (strips per-layer prefix such as `blk.<n>.`, `target.L<n>.`,
// `draft.L<n>.`, `mtp.L<n>.`, or `...layers.<n>.` and trailing `.weight`).
std::string matrix_role_label(const std::string& name);

}  // namespace flyx::bench
