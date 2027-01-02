# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
# CUDA backend: one loadable module (CUDA settings: the top-level CMakeLists.txt).
#   kernels/       the kernels, one translation unit per op family (static library flyx_cuda_kernels)
#   regions/   host: what each node runs on its block, plans
#   runtime/   host: sequence state, prefill passes, rounds
#   loader/    host: the description bound to blocks, weights onto the device
#   variants/  tuning tables per GPU, turned into dispatch rules by tools/codegen

# Tuning tables -> generated C++ (configurations to compile, dispatch rules per GPU).  --archs: the architectures this
# build compiles, so that a release build (FLYX_TUNE_CANDIDATES off) compiles each cubin only the configurations the
# tables it runs reach, and none that only the tables of an architecture it does not build reach (gen_gemm_tables.py
# bucket_accepts: sm_80's cubin takes sm_89's tables only where there is no sm_89 cubin).
file(GLOB FLYX_TUNING_TABLES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/variants/*/tables/*.toml)
set(FLYX_GEN_DIR ${CMAKE_BINARY_DIR}/generated)
set(FLYX_GEMM_TABLES arch_tables.inc gemm_tables.inc gemm_blocks_tables.inc gdn_tables.inc
                     attention_rows_tables.inc flash_gqa_tables.inc prefill_tables.inc strata_tables.inc)
list(TRANSFORM FLYX_GEMM_TABLES PREPEND "${FLYX_GEN_DIR}/flyx/")
string(REPLACE ";" "," FLYX_CUDA_ARCHS_ARG "${FLYX_CUDA_ARCHS}")
add_custom_command(
  OUTPUT ${FLYX_GEMM_TABLES}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/codegen/gen_gemm_tables.py
          --candidates ${CMAKE_CURRENT_SOURCE_DIR}/variants/candidates.toml --out-dir ${FLYX_GEN_DIR}/flyx
          "--archs=${FLYX_CUDA_ARCHS_ARG}" ${FLYX_TUNING_TABLES}
  DEPENDS ${CMAKE_SOURCE_DIR}/tools/codegen/gen_gemm_tables.py ${CMAKE_CURRENT_SOURCE_DIR}/variants/candidates.toml
          ${FLYX_TUNING_TABLES}
  COMMENT "Generating CUDA tuning tables"
  VERBATIM)
add_custom_target(flyx_gemm_tables DEPENDS ${FLYX_GEMM_TABLES})

# Kernels: one translation unit per op family (kernels/), plus what they share (kernels/common/).  The GEMMs on GGML
# block weights compile as one unit per group of block types (gemm_blocks_<group>.cu, side by side: as one they
# took 100 s of a build's 99) and one for their staging and API (gemm_blocks.cu); so do their rounds in 8 bits
# (gemm_blocks_round_<group>.cu: every configuration the variants compile, for every type, alone and before a run in
# Q8_0; gemm_blocks_round.cu), the dp4a kernel's GLU variant for every type (gemm_blocks_round_glu.cu) and the
# kernels of a group's runs in one launch (gemm_blocks_round_group.cu).
# Non-FP8 heavy kernel units (GGML block GEMMs, strata attention, GDN): they use no sm_86-only instructions, so when
# sm_80 is built its cubin runs on sm_86 via CUDA minor-version binary compatibility.  sm_89 keeps its own: the
# prefill GEMM in 8 bits converts its sums exactly from zero there (kMagic's note), 5% faster prefill on an L4 and an
# L40S than sm_80's code, for 8.6 MB more of the release's libflyx-cuda.so (51.7 -> 60.3 MB).
set(FLYX_CUDA_COMPAT_BLOCK_SOURCES
    kernels/gemm_blocks_legacy.cu kernels/gemm_blocks_k.cu
    kernels/gemm_blocks_iq_low.cu kernels/gemm_blocks_iq_high.cu
    kernels/gemm_blocks_round_legacy.cu kernels/gemm_blocks_round_k.cu
    kernels/gemm_blocks_round_iq_low.cu kernels/gemm_blocks_round_iq_high.cu kernels/gemm_blocks_round_glu.cu
    kernels/gemm_blocks_round_group.cu)
set(FLYX_CUDA_COMPAT_SOURCES ${FLYX_CUDA_COMPAT_BLOCK_SOURCES}
    kernels/moe_blocks_legacy.cu kernels/moe_blocks_k.cu
    kernels/moe_blocks_iq_low.cu kernels/moe_blocks_iq_high.cu kernels/moe_blocks_nvfp4.cu
    kernels/attention_strata.cu kernels/gdn.cu)
set(FLYX_CUDA_KERNEL_SOURCES
    kernels/common/launch.cu runtime/offload/ddr_scan.cu
    kernels/gemm.cu kernels/gemm_decode.cu kernels/gemm_prefill.cu
    kernels/gemm_blocks.cu kernels/gemm_blocks_decode_once.cu kernels/gemm_blocks_round.cu kernels/gemm_blocks_tables.cu kernels/gemm_q8_0_pass.cu
    kernels/attention.cu kernels/attention_flash.cu kernels/attention_flash_fp8.cu kernels/attention_flash_scaled.cu kernels/attention_rows.cu
    kernels/probe_gate.cu kernels/rel_attn_prep.cu kernels/rel_attention.cu kernels/rel_attention_pass.cu
    kernels/shortconv.cu kernels/attn_res.cu kernels/loop_ctrl.cu kernels/linear_f32.cu
    kernels/gdn_chunk.cu kernels/rows.cu kernels/sampling.cu kernels/draft.cu kernels/draft_head.cu kernels/eagle4.cu
    kernels/stop_decide.cu kernels/vision.cu kernels/hyper_connection.cu kernels/hc_prefill.cu kernels/hc_static.cu
    kernels/indexed_attention.cu kernels/qsa_index.cu kernels/qsa_score.cu kernels/qsa_select.cu kernels/indexer_fp8.cu
    kernels/qsa_attend_pass.cu kernels/qsa_attend_union.cu kernels/qsa_cache.cu kernels/ple.cu
    kernels/moe.cu kernels/moe_route.cu kernels/moe_tasks.cu kernels/moe_rows.cu kernels/moe_ahead.cu
    kernels/moe_nvfp4.cu kernels/moe_bf16.cu
    kernels/moe_lora.cu kernels/moe_sum_norm.cu kernels/moe_mxfp4_bf16.cu kernels/moe_mxfp4_q8.cu kernels/hybrid.cu
    kernels/dspark.cu kernels/dspine.cu kernels/expert_cache.cu kernels/head_planes.cu)

# The device code's flags: line tables unless left out, the fatbinary's compression (top-level CMakeLists.txt).
set(FLYX_CUDA_DEVICE_FLAGS "")
if(MSVC)
  # nvcc over MSVC's headers warns where it does not over GCC's: INFINITY is (float)(1e+300 * 1e+300) there, a double
  # that overflows (#221-D, at every use), and a variable that only some instances of a template use (an `if
  # constexpr` drops the use in the others) is "never referenced" or "set but never used" there (#177-D, #550-D).
  # About 4,650 lines a build, none of them in the Linux build of the same code.
  list(APPEND FLYX_CUDA_DEVICE_FLAGS --diag-suppress=177,221,550)
  if(FLYX_STATIC_RUNTIME)
    list(APPEND FLYX_CUDA_DEVICE_FLAGS -Xcompiler=/Gy)
  endif()
else()
  list(APPEND FLYX_CUDA_DEVICE_FLAGS -Xcompiler=-fvisibility=hidden)
  if(FLYX_STATIC_RUNTIME)
    list(APPEND FLYX_CUDA_DEVICE_FLAGS -Xcompiler=-ffunction-sections,-fdata-sections)
  endif()
endif()
if(FLYX_CUDA_LINEINFO)
  list(APPEND FLYX_CUDA_DEVICE_FLAGS -lineinfo)
endif()
if(FLYX_CUDA_COMPRESS)
  list(APPEND FLYX_CUDA_DEVICE_FLAGS --compress-mode=${FLYX_CUDA_COMPRESS})
endif()

function(flyx_configure_cuda_lib target archs)
  cmake_parse_arguments(ARG "USES_TABLES" "" "" ${ARGN})
  set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "${archs}")
  target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${FLYX_CUDA_DEVICE_FLAGS}>")
  # Define uniformly across all CUDA libraries so shared inline helpers (e.g. moe_dp4a_cfg_compiled) see the same value
  # in every translation unit.
  target_compile_definitions(${target} PUBLIC FLYX_TUNE_CANDIDATES=$<IF:$<BOOL:${FLYX_TUNE_CANDIDATES}>,1,0>)
  if(ARG_USES_TABLES)
    # Order the first build, then let compiler depfiles track the headers each source actually includes.
    add_dependencies(${target} flyx_gemm_tables)
    target_include_directories(${target} PUBLIC ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include
                               ${CMAKE_SOURCE_DIR}/third_party ${FLYX_GEN_DIR})
  else()
    target_include_directories(${target} PUBLIC ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
  endif()
endfunction()

add_library(flyx_cuda_kernels STATIC ${FLYX_CUDA_KERNEL_SOURCES})
flyx_configure_cuda_lib(flyx_cuda_kernels "${FLYX_CUDA_ARCHS}" USES_TABLES)

set(flyx_compat_archs ${FLYX_CUDA_ARCHS})
if("80-real" IN_LIST flyx_compat_archs)
  list(REMOVE_ITEM flyx_compat_archs "86-real")
endif()
add_library(flyx_cuda_compat_kernels STATIC ${FLYX_CUDA_COMPAT_SOURCES})
flyx_configure_cuda_lib(flyx_cuda_compat_kernels "${flyx_compat_archs}" USES_TABLES)
target_link_libraries(flyx_cuda_kernels PUBLIC flyx_cuda_compat_kernels)

# Kernels for sm_120a only (block-scaled FP4 tensor cores): their own library, machine code only (an sm_120a kernel
# runs on no other GPU), a stub where sm_120 is not built.  The launchers check the device at run time.
set(flyx_arch_numbers ${FLYX_CUDA_ARCHS})
list(TRANSFORM flyx_arch_numbers REPLACE "-(real|virtual)$" "")
if("120" IN_LIST flyx_arch_numbers)
  add_library(flyx_cuda_sm120a STATIC kernels/gemm_w4a4.cu kernels/moe_w4a4.cu kernels/gemm_q8_tma.cu kernels/gemm_i8_row_tma.cu
              kernels/gemm_i8_block_tma.cu
              kernels/moe_mxfp4_mxfp8.cu kernels/gemm_decode_nvfp4_tma.cu kernels/norm_nvfp4.cu)
  flyx_configure_cuda_lib(flyx_cuda_sm120a "120a-real")
  target_include_directories(flyx_cuda_sm120a PRIVATE ${CMAKE_SOURCE_DIR}/third_party)  # ggml's block tables
  target_link_libraries(flyx_cuda_kernels PUBLIC flyx_cuda_sm120a)
else()
  target_sources(flyx_cuda_kernels PRIVATE kernels/gemm_w4a4_none.cu kernels/moe_mxfp4_mxfp8_none.cu)
endif()

# Host code only: built by the C++ compiler, kernels come from the static library.
set(FLYX_CUDA_HOST_SOURCES
  options.cpp
  runtime/paged/page_pool.cpp runtime/paged/pool_buf.cpp runtime/paged/pageable_pool.cpp runtime/paged/host_span_pool.cpp runtime/paged/backed_range.cpp runtime/paged/va_slabs.cpp runtime/paged/host_arena.cpp runtime/paged/stream_arena.cpp runtime/paged/object_table.cpp runtime/paged/object_host.cpp runtime/paged/object_arena.cpp runtime/paged/host_transfer_engine.cpp runtime/paged/d2h_ring.cpp runtime/paged/sparse_kv_fetcher.cpp runtime/paged/step_executor.cpp runtime/paged/step_copies.cpp runtime/paged/step_trace.cpp runtime/paged/stage_ring.cpp runtime/paged/pass_ranges.cpp runtime/paged/step_pull.cpp runtime/paged/step_end.cpp runtime/paged/plan_translate.cpp runtime/paged/plan_objects.cpp runtime/paged/plan_steps.cpp runtime/paged/plan_residents.cpp runtime/paged/settled_weights.cpp runtime/paged/phase_switch.cpp runtime/paged/phase_retire.cpp runtime/paged/phase_swaps.cpp runtime/paged/paged_runtime.cpp runtime/paged/evictions.cpp runtime/paged/pool_contents.cpp runtime/paged/resident_holds.cpp runtime/paged/session_objects.cpp runtime/paged/vmm_cost.cpp runtime/paged/pass_hooks.cpp runtime/paged/bind_kv.cpp runtime/paged/bind_rows.cpp
  loader/weight_layout.cpp loader/expert_planes.cpp
  loader/draft_experts.cpp loader/weights.cpp loader/expert_weights.cpp
  loader/row_upload.cpp loader/row_format.cpp loader/load_staging.cpp loader/sign_heads.cpp
  runtime/offload/expert_path_rates.cpp
  runtime/module_loading.cpp
  runtime/offload/dense_read.cpp
  runtime/offload/ddr_envelope.cpp
  runtime/offload/dense_cpu_mlp_runtime.cpp
  runtime/cpu_execution.cpp
  runtime/runner.cpp runtime/batch_rounds.cpp runtime/checkpoints.cpp runtime/snapshots.cpp runtime/vision_encode.cpp
  runtime/prompt_pass.cpp runtime/activation_capture.cpp runtime/adaptive_graph.cpp runtime/graphs.cpp runtime/sleep.cpp runtime/working_set.cpp runtime/bus_bill.cpp runtime/stage_lane.cpp runtime/plan_facts.cpp runtime/commit_room.cpp runtime/own_pages.cpp runtime/map_room.cpp runtime/device_stats.cpp runtime/alloc_audit.cpp runtime/alloc_audit_rows.cpp runtime/tiers.cpp
  runtime/vision_disk.cpp runtime/ple_prefetch.cpp
  runtime/session_state.cpp runtime/kv_tier_plan.cpp runtime/kv_cache_rules.cpp runtime/kv_cache_alloc.cpp
  runtime/kv_spill_buffers.cpp runtime/demand_slots.cpp
  regions/adapters.cpp regions/attention.cpp regions/batch.cpp regions/batch_hc.cpp regions/batch_rel.cpp
  regions/drafters.cpp regions/gdn.cpp regions/hc.cpp regions/head.cpp regions/layers.cpp regions/linear.cpp
  regions/mlp.cpp regions/moe.cpp regions/nodes.cpp regions/paged_row_banks.cpp regions/pass.cpp regions/pass_steps.cpp
  regions/plan.cpp regions/rel_attention.cpp regions/supported.cpp)
set(FLYX_CUDA_BIND_SOURCES
  open_model.cpp layouts.cpp loader/bind.cpp loader/bind_layers.cpp loader/bind_drafters.cpp loader/bind_vision.cpp
  loader/bind_skeleton.cpp loader/adapters.cpp
  runtime/state.cpp runtime/row_needs.cpp runtime/row_buffers.cpp runtime/qsa_stage.cpp
  runtime/pass_rings.cpp runtime/startup_probe.cpp
  runtime/paged/paged_weights_state.cpp runtime/paged/cold_cpu_experts.cpp runtime/paged/gather_probe.cpp
  runtime/paged/gather_choice.cpp
  runtime/paged/weight_pack.cpp runtime/paged/weight_objects.cpp runtime/paged/weight_backing.cpp
  runtime/paged/pack_dense.cpp runtime/paged/pack_experts.cpp runtime/paged/pack_sign_heads.cpp
  runtime/paged/packed_bytes.cpp runtime/paged/weight_bind.cpp runtime/paged/weight_retier.cpp
  runtime/paged/publish_dense.cpp runtime/paged/publish_experts.cpp runtime/paged/decode_signature.cpp
  runtime/paged/expert_cache.cpp runtime/paged/phase_copies.cpp
  runtime/paged/weight_rebind.cpp runtime/paged/weight_profile.cpp runtime/paged/decode_dense_ring.cpp)
add_library(flyx_cuda_host STATIC ${FLYX_CUDA_HOST_SOURCES} ${FLYX_CUDA_BIND_SOURCES})
target_link_libraries(flyx_cuda_host PUBLIC flyx_cuda_kernels flyx_cuda_cold_cpu CUDA::cudart_static ${CMAKE_DL_LIBS})
# The paged runtime's transfer engine and its CUDA streams and events.
target_sources(flyx_cuda_host PRIVATE runtime/paged/fence_program.cpp runtime/paged/step_fences.cpp
               runtime/paged/arena_touches.cpp
               runtime/paged/transfer_engine.cpp runtime/paged/cuda_transfer_backend.cpp)
# (fast: what goes over the weights' and the K/V rows' own bytes on the CPU)
flyx_for_size(flyx_cuda_host FAST loader/weights.cpp loader/row_format.cpp loader/row_upload.cpp
              loader/expert_planes.cpp loader/draft_experts.cpp
              runtime/ple_prefetch.cpp runtime/offload/dense_cpu_mlp_runtime.cpp
              runtime/paged/pack_dense.cpp runtime/paged/pack_experts.cpp
              runtime/paged/sparse_kv_fetcher.cpp)
flyx_precompile_headers(flyx_cuda_host PRIVATE
    <cuda.h> <cuda_runtime.h>
    <algorithm> <atomic> <chrono> <cmath> <cstdint> <cstdio> <cstring>
    <filesystem> <functional> <map> <memory> <mutex> <optional> <set>
    <span> <stdexcept> <string> <unordered_map> <unordered_set> <vector>
    ${CMAKE_SOURCE_DIR}/include/flyx/backend_abi.h)
add_library(flyx-cuda MODULE backend.cpp)
flyx_for_size(flyx-cuda)
target_link_libraries(flyx-cuda PRIVATE flyx_cuda_host)
set_target_properties(flyx-cuda PROPERTIES PREFIX "lib" CUDA_ARCHITECTURES "${FLYX_CUDA_ARCHS}")

if(FLYX_STANDALONE_EXE)
  add_library(flyx_cuda_static STATIC backend.cpp)
  target_compile_definitions(flyx_cuda_static PRIVATE FLYX_STATIC_BACKEND)
  target_link_libraries(flyx_cuda_static PUBLIC flyx_cuda_host)
  set_target_properties(flyx_cuda_static PROPERTIES CUDA_ARCHITECTURES "${FLYX_CUDA_ARCHS}")
endif()

# The kernel tests (tests/backends/cuda) and timings (bench/microbench) link flyx_cuda_kernels.
