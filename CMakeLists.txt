# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.24)
project(flyx VERSION 0.4.4 LANGUAGES C CXX)

option(FLYX_CUDA "Build the CUDA backend (needs CUDA 13)" ON)
option(FLYX_TESTS "Build tests" ON)
option(FLYX_COMPILER_CACHE "Compile through sccache or ccache when one is installed" ON)
option(FLYX_STATIC_RUNTIME "Link the C++ runtime statically (release packages need only libc and the driver)" OFF)
option(FLYX_STANDALONE_EXE "Build a single-file executable (flyx-standalone) with backends and builtin flyx-ui linked in" OFF)
set(FLYX_BUILD_UI "AUTO" CACHE STRING "Build native flyx-ui console: AUTO (when Cargo and UI deps are present), ON (require), OFF (skip)")
set_property(CACHE FLYX_BUILD_UI PROPERTY STRINGS AUTO ON OFF)
# The device code's line tables (-lineinfo): which source line each instruction came from, for profilers.  They and
# the PTX text they point into are most of a build's device code bytes; the release package leaves them out.  They
# never change the machine code.
option(FLYX_CUDA_LINEINFO "Line tables in the device code, for profilers" ON)
option(FLYX_TUNE_CANDIDATES "Compile every tuning candidate configuration (needed by cuda_bench tune)" ON)
set(FLYX_CUDA_COMPRESS "" CACHE STRING "nvcc --compress-mode of the device code (empty: nvcc's default)")
option(FLYX_HOST_SIZE "Compile the host code for size, all but the files whose speed counts (MSVC; the release package)" OFF)

include(cmake/compile_cache.cmake)
flyx_configure_compiler_cache()

# CUDA architectures: FLYX_CUDA_ARCHS when given (the release package lists its own), otherwise those of the GPUs in
# this machine as nvidia-smi reports them, so that a build runs where it was built: their machine code only (-real),
# no PTX, which only a GPU without machine code of its own would use; 120 (RTX 50 series) when there is no GPU to
# ask.  Architectures before 8.0 are left out: the backend needs 8.0 or newer.
set(FLYX_CUDA_ARCHS "" CACHE STRING "CUDA architectures for the CUDA backend (empty: this machine's GPUs)")
if(FLYX_CUDA AND FLYX_CUDA_ARCHS STREQUAL "")
  find_program(FLYX_NVIDIA_SMI nvidia-smi HINTS /usr/lib/wsl/lib)
  set(flyx_found_archs "")
  if(FLYX_NVIDIA_SMI)
    execute_process(COMMAND ${FLYX_NVIDIA_SMI} --query-gpu=compute_cap --format=csv,noheader
                    OUTPUT_VARIABLE flyx_caps RESULT_VARIABLE flyx_smi_status ERROR_QUIET)
    if(flyx_smi_status EQUAL 0)
      string(REGEX MATCHALL "[0-9]+\\.[0-9]+" flyx_caps "${flyx_caps}")
      foreach(cap IN LISTS flyx_caps)
        string(REPLACE "." "" arch "${cap}")
        if(arch GREATER_EQUAL 80)
          list(APPEND flyx_found_archs ${arch}-real)
        endif()
      endforeach()
      list(REMOVE_DUPLICATES flyx_found_archs)
    endif()
  endif()
  if(flyx_found_archs)
    set(flyx_archs_from "this machine's GPUs")
  else()
    set(flyx_found_archs 120-real)
    set(flyx_archs_from "no GPU of compute capability 8.0 or newer found")
  endif()
  set(FLYX_CUDA_ARCHS "${flyx_found_archs}" CACHE STRING
      "CUDA architectures for the CUDA backend (empty: this machine's GPUs)" FORCE)
  message(STATUS "CUDA architectures: ${FLYX_CUDA_ARCHS} (${flyx_archs_from}; FLYX_CUDA_ARCHS chooses others)")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(FLYX_STATIC_RUNTIME AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-ffunction-sections> $<$<COMPILE_LANGUAGE:C,CXX>:-fdata-sections>)
  add_link_options(-static-libstdc++ -static-libgcc -Wl,--gc-sections)
endif()
if(FLYX_STATIC_RUNTIME AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")  # the CRT in each binary
  # Every function and every global a section of its own, of which the linker takes the ones used, once: ggml's
  # codebooks (a static table a source that includes them) are 2.2 MB of the single executable otherwise.
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/Gy> $<$<COMPILE_LANGUAGE:C,CXX>:/Gw>)
  add_link_options(/OPT:REF /OPT:ICF)
endif()
if(MSVC)
  # Sources are UTF-8; template-heavy files outgrow the default section count; windows.h's min / max macros
  # would shadow std::min / std::max.  CCCL (CUDA 13.1 and later) refuses cl's traditional preprocessor, and the host
  # half of every CUDA file goes through cl too: the conforming one for both.
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/utf-8> $<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>
                      $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus> $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
                      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/bigobj,/Zc:__cplusplus,/Zc:preprocessor>")
  add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()

# __FILE__ as the path under the repository, not the build machine's: a vendored library's error texts carry it
# (xgrammar's reach API clients), and a release would otherwise say where on someone's disk it was built.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-ffile-prefix-map=${CMAKE_SOURCE_DIR}/=>)
elseif(MSVC)
  file(TO_NATIVE_PATH "${CMAKE_SOURCE_DIR}/" FLYX_SOURCE_PREFIX)
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/d1trimfile:${FLYX_SOURCE_PREFIX}>)
endif()

# Every program on Windows carries core/os/utf8.manifest: its ANSI code page is UTF-8 (Windows 10 1903 and later), so
# the C and C++ runtimes take the engine's UTF-8 strings as file names (std::ifstream, fopen: a prompt file, a
# --prompts list, the Hub's cache under a user folder named in Chinese), not the system's code page (GBK, ...).
function(flyx_program target)
  if(WIN32)
    target_sources(${target} PRIVATE ${CMAKE_SOURCE_DIR}/core/os/utf8.manifest)
  endif()
endfunction()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
                      $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter>)
endif()

# flyx_for_size(TARGET [FAST FILE...]): with FLYX_HOST_SIZE, TARGET's sources compiled for size (/Os after the release
# build's /O2: the same inlining and intrinsics, no unrolled or vectorized loops, a fifth less code), all but the FAST
# files: loops over a prompt, a file's bytes, a picture or a plan's candidates, whose time a user waits for. Such a
# target has no precompiled header: cl would give every file the optimization the header was compiled with.
function(flyx_for_size target)
  cmake_parse_arguments(ARG "" "" "FAST" ${ARGN})
  if(NOT (FLYX_HOST_SIZE AND MSVC))
    return()
  endif()
  get_target_property(sources ${target} SOURCES)
  foreach(source IN LISTS ARG_FAST)
    if(NOT source IN_LIST sources)
      message(FATAL_ERROR "flyx_for_size(${target}): ${source} is not a source of it")
    endif()
  endforeach()
  if(ARG_FAST)
    list(REMOVE_ITEM sources ${ARG_FAST})
  endif()
  list(FILTER sources INCLUDE REGEX "\\.(c|cc|cpp)$")
  set_property(SOURCE ${sources} APPEND PROPERTY COMPILE_OPTIONS /Os)
  set_target_properties(${target} PROPERTIES DISABLE_PRECOMPILE_HEADERS ON)
endfunction()

# ---- third party ------------------------------------------------------------------
add_library(flyx_utf8proc STATIC third_party/utf8proc/utf8proc.c)
target_compile_definitions(flyx_utf8proc PUBLIC UTF8PROC_STATIC)
target_include_directories(flyx_utf8proc PUBLIC third_party/utf8proc)

# llama.cpp's Jinja engine, for chat templates (third_party/jinja/README.flyx.md).
add_library(flyx_jinja STATIC
  third_party/jinja/jinja/caps.cpp
  third_party/jinja/jinja/lexer.cpp
  third_party/jinja/jinja/parser.cpp
  third_party/jinja/jinja/runtime.cpp
  third_party/jinja/jinja/string.cpp
  third_party/jinja/jinja/value.cpp
  third_party/jinja/json.cpp
  third_party/jinja/unicode.cpp)
# Its headers say "json.h" and "jinja/value.h"; only the engine's own sources see the first.
target_include_directories(flyx_jinja PRIVATE third_party/jinja third_party)
target_include_directories(flyx_jinja SYSTEM INTERFACE third_party/jinja)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(flyx_jinja PRIVATE -w)  # third-party code, kept as upstream wrote it
endif()
flyx_for_size(flyx_jinja)

# XGrammar's C++ core, for constrained decoding (third_party/xgrammar/README.flyx.md).
file(GLOB_RECURSE FLYX_XGRAMMAR_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/third_party/xgrammar/cpp/*.cc)
add_library(flyx_xgrammar STATIC ${FLYX_XGRAMMAR_SOURCES})
target_include_directories(flyx_xgrammar SYSTEM PUBLIC third_party/xgrammar/include
                           third_party/xgrammar/3rdparty/picojson third_party/xgrammar/3rdparty/dlpack/include)
target_compile_definitions(flyx_xgrammar PUBLIC XGRAMMAR_ENABLE_CPPTRACE=0)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(flyx_xgrammar PRIVATE -w)  # third-party code, kept as upstream wrote it
endif()
# Compiling a grammar against a vocabulary and masking a token are fast; reading a schema into a grammar is not timed.
set(FLYX_XGRAMMAR_FAST compiled_grammar earley_parser fsm grammar_compiler grammar_functor grammar_matcher
    tokenizer_info)
list(TRANSFORM FLYX_XGRAMMAR_FAST REPLACE "(.+)" "${CMAKE_SOURCE_DIR}/third_party/xgrammar/cpp/\\1.cc")
flyx_for_size(flyx_xgrammar FAST ${FLYX_XGRAMMAR_FAST})

find_package(Threads REQUIRED)

# ---- core (no CUDA allowed) -----------------------------------------------------------
if(WIN32)
  set(FLYX_OS_SOURCE core/os/os_windows.cpp core/os/http_windows.cpp)
else()
  set(FLYX_OS_SOURCE core/os/os_posix.cpp core/os/http_posix.cpp)
endif()
add_library(flyx_core STATIC
  ${FLYX_OS_SOURCE}
  core/os/cgroup_memory.cpp
  core/os/os.cpp
  core/os/disk_bytes.cpp
  core/os/fs_ops.cpp
  core/os/http.cpp
  core/os/log.cpp
  core/hub/hub_names.cpp
  core/hub/hub_cache.cpp
  core/hub/hub_fetch.cpp
  core/hub/sha256.cpp
  core/modelfile/modelfile.cpp
  core/modelfile/load_reads.cpp
  core/modelfile/sampling.cpp
  core/modelfile/flyx_format.cpp
  core/modelfile/flyx_pack.cpp
  core/modelfile/gguf_format.cpp
  core/modelfile/gguf_tokenizer.cpp
  core/modelfile/drafter_dir.cpp
  core/modelfile/lora_adapter.cpp
  core/modelfile/module_pattern.cpp
  core/modelfile/packed_lora.cpp
  core/modelfile/peft_dir.cpp
  core/tokenizer/added_tokens.cpp
  core/tokenizer/piece_cache.cpp
  core/tokenizer/pretokenize.cpp
  core/tokenizer/tokenizer.cpp
  core/tokenizer/tokenizer_load.cpp
  core/grammar/grammar.cpp
  core/render/chat.cpp
  core/render/chat_json.cpp
  core/document/document.cpp
  core/document/inflate.cpp
  core/document/ooxml.cpp
  core/document/pdf.cpp
  core/document/pdf_file.cpp
  core/document/pdf_filters.cpp
  core/document/pdf_fonts.cpp
  core/document/pdf_glyphs.cpp
  core/document/pdf_images.cpp
  core/document/pdf_object.cpp
  core/document/pdf_page.cpp
  core/document/xml.cpp
  core/document/zip.cpp
  core/vision/image.cpp
  core/plan/plans.cpp
  core/plan/budget.cpp
  core/plan/host_keep.cpp
  core/plan/hand_plan.cpp
  core/plan/hardware_speeds.cpp
  core/plan/speed_learning.cpp
  core/plan/step_speeds.cpp
  core/plan/dense_offload.cpp
  core/plan/step_geometry.cpp
  core/plan/step_work.cpp
  core/plan/decode_round_cost.cpp
  core/plan/candidate_shapes.cpp
  core/plan/hand_plan_export.cpp
  core/plan/transfer_lanes.cpp
  core/plan/pass_timing.cpp
  core/plan/decode_return.cpp
  core/plan/deeper_depth.cpp
  core/plan/move_in.cpp
  core/plan/candidate_measure.cpp
  core/plan/tier_demotion.cpp
  core/plan/residency_candidate.cpp
  core/plan/row_holds.cpp
  core/plan/residency_allocation.cpp
  core/plan/shape_search.cpp
  core/plan/residency_solver.cpp
  core/plan/walk_index.cpp
  core/plan/resource_walk.cpp
  core/plan/byte_spans.cpp
  core/plan/piece_runs.cpp
  core/plan/stage_ring.cpp
  core/plan/walk_host.cpp
  core/plan/flat_plan.cpp
  core/plan/pinned_spill.cpp
  core/plan/pool_entries.cpp
  core/plan/pool_gaps.cpp
  core/plan/pool_layout.cpp
  core/plan/prefill_slots.cpp
  core/plan/walk_projection.cpp
  core/plan/arena_blocks.cpp
  core/plan/arena_packer.cpp
  core/plan/arena_promotion.cpp
  core/plan/stream_arena.cpp
  core/plan/stream_arena_check.cpp
  core/plan/expert_heat.cpp
  core/plan/prompt_touch.cpp
  core/plan/batch_schedule.cpp
  core/plan/bound_pass.cpp
  core/plan/heat_check.cpp
  core/plan/idle_states.cpp
  core/plan/in_flight.cpp
  core/plan/layout_choice.cpp
  core/plan/layout_prices.cpp
  core/plan/layout_times.cpp
  core/plan/plan_request.cpp
  core/plan/planner_layouts.cpp
  core/plan/reply_objective.cpp
  core/plan/round_choice.cpp
  core/plan/unified_planner.cpp
  core/plan/load_placement.cpp
  core/plan/prefill_passes.cpp
  core/plan/prefill_pricing.cpp
  core/plan/quote_workers.cpp
  core/plan/file_fit.cpp
  core/plan/decode_placement.cpp
  core/plan/request_walk.cpp
  core/plan/decode_facts.cpp
  core/plan/decode_residency.cpp
  core/plan/decode_host_copies.cpp
  core/plan/decode_dense_paths.cpp
  core/plan/decode_cold_experts.cpp
  core/plan/decode_layout.cpp
  core/plan/decode_search.cpp
  core/plan/move_in_source.cpp
  core/plan/plan_contents.cpp
  core/plan/prefill_pricer.cpp
  core/plan/prefill_by_hand.cpp
  core/plan/prefill_home_pool.cpp
  core/plan/prefill_stay_home.cpp
  core/plan/prefill_shapes.cpp
  core/plan/prefill_search.cpp
  core/plan/prefill_layout.cpp
  core/plan/auto_config.cpp
  core/session/session.cpp
  core/session/prefix_cache.cpp
  core/session/session_acquire.cpp
  core/session/store.cpp
  core/exec/bound_pass_rows.cpp
  core/exec/engine.cpp
  core/exec/engine_images.cpp
  core/exec/engine_load.cpp
  core/exec/engine_passes.cpp
  core/exec/engine_room.cpp
  core/exec/engine_rounds.cpp
  core/exec/committed_sessions.cpp
  core/exec/host_keep_monitor.cpp
  core/exec/placement_options.cpp
  core/exec/round_prices.cpp
  core/exec/execution_loop.cpp
  core/exec/budget.cpp
  core/exec/plans.cpp
  core/exec/step_workspaces.cpp
  core/exec/bound_weights.cpp
  core/exec/plan_allocator.cpp
  core/exec/plan_compile.cpp
  core/exec/plan_publish.cpp
  core/exec/hardware_probe_registry.cpp
  core/exec/generation.cpp
  core/exec/generation_admit.cpp
  core/exec/generation_home.cpp
  core/exec/generation_prompt.cpp
  core/exec/generation_rounds.cpp
  core/exec/generation_score.cpp
  core/exec/activations.cpp
  core/exec/score.cpp
  core/exec/input_prep.cpp
  core/exec/prefill_checkpoints.cpp
  core/exec/request_plans.cpp
  core/exec/image_prompt.cpp
  core/exec/request.cpp
  core/exec/reply_text.cpp
  core/exec/thinking_budget.cpp
  core/exec/scheduler.cpp
  core/exec/telemetry.cpp
  core/exec/decode_cadence.cpp
  core/resources/ledger.cpp
  core/resources/cpu_budget.cpp
  core/resources/core_ledger.cpp
  core/speculation/controller.cpp
  core/speculation/round_costs.cpp
  core/speculation/confidence.cpp
  core/speculation/tree_calibration.cpp
  core/speculation/lookup.cpp
  core/speculation/chooser.cpp
  core/speculation/calibrate.cpp)
target_include_directories(flyx_core PUBLIC ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include
                           ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(flyx_core PUBLIC flyx_utf8proc ${CMAKE_DL_LIBS} Threads::Threads)
target_link_libraries(flyx_core PRIVATE flyx_jinja flyx_xgrammar)
# The planner's arithmetic rounds as written on every toolchain (GCC and Clang fuse a multiply and an add where their
# default is x86-64-v3, here and there by what they inline): a price has the same bits whichever function works it out.
if(NOT MSVC)
  get_target_property(plan_sources flyx_core SOURCES)
  list(FILTER plan_sources INCLUDE REGEX "^core/plan/")
  set_property(SOURCE ${plan_sources} APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()
flyx_for_size(flyx_core FAST
  core/hub/sha256.cpp core/grammar/grammar.cpp core/document/inflate.cpp
  core/tokenizer/added_tokens.cpp core/tokenizer/piece_cache.cpp core/tokenizer/pretokenize.cpp
  core/tokenizer/tokenizer.cpp core/tokenizer/tokenizer_load.cpp
  core/vision/image.cpp core/speculation/lookup.cpp
  core/plan/byte_spans.cpp core/plan/piece_runs.cpp core/plan/stage_ring.cpp core/plan/walk_host.cpp
  core/plan/flat_plan.cpp
  core/plan/transfer_lanes.cpp core/plan/pass_timing.cpp core/plan/decode_return.cpp core/plan/deeper_depth.cpp
  core/plan/move_in.cpp core/plan/candidate_measure.cpp core/plan/tier_demotion.cpp core/plan/residency_candidate.cpp
  core/plan/row_holds.cpp core/plan/residency_allocation.cpp core/plan/shape_search.cpp
  core/plan/residency_solver.cpp core/plan/walk_index.cpp core/plan/resource_walk.cpp
  core/plan/pool_entries.cpp core/plan/pool_gaps.cpp core/plan/pool_layout.cpp core/plan/prefill_slots.cpp
  core/plan/walk_projection.cpp core/plan/arena_blocks.cpp core/plan/arena_packer.cpp
  core/plan/arena_promotion.cpp core/plan/stream_arena.cpp core/plan/stream_arena_check.cpp core/plan/unified_planner.cpp
  core/plan/batch_schedule.cpp core/plan/bound_pass.cpp core/plan/heat_check.cpp core/plan/idle_states.cpp
  core/plan/in_flight.cpp core/plan/layout_choice.cpp core/plan/layout_prices.cpp core/plan/layout_times.cpp
  core/plan/plan_request.cpp core/plan/planner_layouts.cpp core/plan/reply_objective.cpp core/plan/round_choice.cpp
  core/plan/request_walk.cpp core/plan/decode_facts.cpp core/plan/decode_residency.cpp
  core/plan/decode_host_copies.cpp core/plan/decode_dense_paths.cpp core/plan/decode_cold_experts.cpp
  core/plan/decode_layout.cpp core/plan/decode_search.cpp
  core/plan/move_in_source.cpp core/plan/plan_contents.cpp core/plan/prefill_pricer.cpp
  core/plan/prefill_by_hand.cpp core/plan/prefill_home_pool.cpp core/plan/prefill_stay_home.cpp
  core/plan/prefill_shapes.cpp core/plan/prefill_search.cpp core/plan/prefill_layout.cpp
  core/exec/bound_weights.cpp core/exec/plan_allocator.cpp core/exec/plan_compile.cpp core/exec/plan_publish.cpp)

# ---- model definitions and chat formats: core reaches them only through core/interfaces/
# (interfaces::open_model, interfaces::open_chat); their objects go into the core library, so whatever links
# core has them.
add_library(flyx_models OBJECT models/model.cpp models/projections.cpp
            models/common/model_tree_builder.cpp models/common/tree_manifest.cpp
            models/common/tree_objects.cpp models/common/tree_steps.cpp
            models/common/decoder_tree.cpp models/drafters/drafter_tree.cpp
            models/drafters/dflash2.cpp models/drafters/dspark.cpp models/drafters/dspine.cpp
            models/drafters/eagle4.cpp models/adapter.cpp
            models/drafters/registry.cpp models/llama/llama.cpp models/qwen35/qwen35.cpp models/inkling2/inkling2.cpp models/inkling2/model_tree.cpp
            models/qwen4exp/qwen4exp.cpp
            models/gpt_oss/gpt_oss.cpp models/nemotron_h/nemotron_h.cpp
            models/gemma4/gemma4.cpp models/gemma4/assistant.cpp
            models/muse_glimmer/muse_glimmer.cpp
            models/nemochonk/config.cpp models/nemochonk/nemochonk.cpp
            models/vision/preprocess.cpp models/vision/qwen3vl.cpp
            models/vision/mistral_image.cpp models/vision/pixtral.cpp
            models/formats/formats.cpp models/formats/pytext.cpp models/formats/calls.cpp
            models/formats/tags.cpp models/formats/grammar.cpp models/formats/qwen35.cpp models/formats/inkling2.cpp
            models/formats/harmony.cpp models/formats/muse_glimmer.cpp
            models/formats/gemma4.cpp models/formats/mistral.cpp)
target_include_directories(flyx_models PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include
                           ${CMAKE_SOURCE_DIR}/third_party)
# Mistral's image resize gives OpenCV's float32 bits only with its roundings as written (no fused multiply-add).
if(NOT MSVC)
  set_source_files_properties(models/vision/mistral_image.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
target_sources(flyx_core PRIVATE $<TARGET_OBJECTS:flyx_models>)
flyx_for_size(flyx_models FAST models/vision/preprocess.cpp models/vision/mistral_image.cpp)

# C API as a shared library (Python bindings and other embedders link this).
# Compiling capi.cpp directly into the shared target lets the linker pull only the core objects the C API uses
# instead of whole-archiving server/hub code.
add_library(flyx SHARED core/exec/capi.cpp)
target_compile_definitions(flyx PRIVATE FLYX_BUILDING)
target_link_libraries(flyx PRIVATE flyx_core)

# One executable, flyx: the command line and, as `flyx serve`, the HTTP API, so the core is linked into one program,
# not two. flyx-server beside it is a link to it: called by that name it is `flyx serve`.
# Build version header (FLYX_BUILD_VERSION): pure "${PROJECT_VERSION}" on clean tag v${PROJECT_VERSION} or outside git,
# "${PROJECT_VERSION}+<shortsha>[-dirty]" otherwise. Generated once at configure time and refreshed on every build via
# copy_if_different so only version.cpp recompiles when HEAD changes.
set(FLYX_VERSION_H ${CMAKE_BINARY_DIR}/generated/flyx_version.h)
execute_process(COMMAND "${CMAKE_COMMAND}" "-DSRC=${CMAKE_SOURCE_DIR}" "-DVERSION=${PROJECT_VERSION}"
                        "-DOUT=${FLYX_VERSION_H}" -P "${CMAKE_SOURCE_DIR}/cmake/git_version.cmake"
                RESULT_VARIABLE FLYX_VERSION_RC)
if(NOT FLYX_VERSION_RC EQUAL 0)
  message(FATAL_ERROR "git_version.cmake failed (${FLYX_VERSION_RC})")
endif()
add_custom_target(flyx_version
                  COMMAND "${CMAKE_COMMAND}" "-DSRC=${CMAKE_SOURCE_DIR}" "-DVERSION=${PROJECT_VERSION}"
                          "-DOUT=${FLYX_VERSION_H}" -P "${CMAKE_SOURCE_DIR}/cmake/git_version.cmake"
                  BYPRODUCTS "${FLYX_VERSION_H}"
                  VERBATIM)
add_library(flyx_build_version STATIC apps/common/version.cpp)
target_include_directories(flyx_build_version PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_BINARY_DIR}/generated)
add_dependencies(flyx_build_version flyx_version)
# A new commit would otherwise cause a cache miss and a new engine snapshot even on a docs-only change.
if(FLYX_COMPILER_CACHE AND FLYX_CACHE_PROGRAM AND CMAKE_CXX_COMPILER_LAUNCHER STREQUAL FLYX_CACHE_PROGRAM)
  set_property(TARGET flyx_build_version PROPERTY CXX_COMPILER_LAUNCHER "")
endif()

# Reusable app/server support library shared by flyx-cli, flyx-standalone, and app/server unit tests so these
# translation units (which include nlohmann/json and cpp-httplib) compile once with PCH instead of per test target.
add_library(flyx_app_support STATIC
    apps/flyx-server/http_util.cpp apps/flyx-server/model_host.cpp
    apps/flyx-server/request_log.cpp apps/flyx-server/agent_launch.cpp
    apps/flyx-server/ui_launch.cpp
    apps/flyx-server/gpu_apps.cpp apps/flyx-server/drafter_speeds.cpp
    apps/flyx-server/hub_search.cpp
    apps/common/sampling_defaults.cpp apps/common/engine_flags.cpp apps/common/numbers.cpp apps/common/model_source.cpp)
target_link_libraries(flyx_app_support PUBLIC flyx_core Threads::Threads)
set(FLYX_VERSION_DEFS FLYX_VERSION="${PROJECT_VERSION}"
                      FLYX_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
                      FLYX_VERSION_MINOR=${PROJECT_VERSION_MINOR}
                      FLYX_VERSION_PATCH=${PROJECT_VERSION_PATCH})
target_compile_definitions(flyx_app_support PRIVATE ${FLYX_VERSION_DEFS})
flyx_for_size(flyx_app_support)
# Both executables share the commands and server. Only the entry point registers built-in backends.
add_library(flyx_cli_objects OBJECT
    apps/flyx-cli/main.cpp apps/flyx-cli/args.cpp apps/flyx-cli/commands.cpp apps/flyx-cli/chat.cpp
    apps/flyx-cli/bench.cpp apps/flyx-cli/bench_url.cpp apps/flyx-cli/inspect.cpp apps/flyx-cli/solve_plan.cpp
    apps/flyx-cli/monitor.cpp apps/flyx-cli/pack.cpp
    apps/flyx-server/main.cpp apps/flyx-server/openai_chat.cpp apps/flyx-server/activations.cpp
    apps/flyx-server/score.cpp
    apps/flyx-server/openai_responses.cpp apps/flyx-server/anthropic_messages.cpp
    apps/flyx-server/telemetry.cpp apps/flyx-server/manage.cpp apps/flyx-server/library_routes.cpp
    apps/flyx-server/hub_routes.cpp apps/flyx-server/desktop_routes.cpp apps/flyx-server/model_library.cpp
    apps/flyx-server/table_parts.cpp
    apps/flyx-server/system_log.cpp apps/flyx-server/network.cpp)
target_link_libraries(flyx_cli_objects PUBLIC flyx_app_support flyx_build_version)
target_compile_definitions(flyx_cli_objects PRIVATE ${FLYX_VERSION_DEFS})
flyx_for_size(flyx_cli_objects)
if(WIN32)
  target_sources(flyx_cli_objects PRIVATE apps/flyx-cli/flyx.rc)
  target_link_libraries(flyx_cli_objects PUBLIC iphlpapi)
endif()
add_executable(flyx-cli apps/flyx-cli/entry.cpp)
target_link_libraries(flyx-cli PRIVATE flyx_cli_objects)
set_target_properties(flyx-cli PROPERTIES OUTPUT_NAME flyx)
flyx_program(flyx-cli)
if(NOT WIN32)  # Windows: flyx serve (a link there needs the right to make one)
  add_custom_command(TARGET flyx-cli POST_BUILD
                     COMMAND ${CMAKE_COMMAND} -E create_symlink flyx ${CMAKE_BINARY_DIR}/bin/flyx-server
                     VERBATIM)
endif()

# Headers nearly every translation unit of these targets reads, parsed once per target instead of once per file:
# nlohmann/json is about 25,000 lines (core's interfaces carry it everywhere), cpp-httplib about 10,000.
set(FLYX_PCH_JSON ${CMAKE_SOURCE_DIR}/third_party/nlohmann/json.hpp)
set(FLYX_PCH_HTTP ${CMAKE_SOURCE_DIR}/third_party/httplib/httplib.h)
flyx_precompile_headers(flyx_core PRIVATE ${FLYX_PCH_JSON})
flyx_precompile_headers(flyx_models PRIVATE ${FLYX_PCH_JSON})
flyx_precompile_headers(flyx_app_support PRIVATE ${FLYX_PCH_JSON} ${FLYX_PCH_HTTP})
flyx_precompile_headers(flyx_cli_objects REUSE_FROM flyx_app_support)

# ---- backends: one loadable module each ---------------------------------------------
# Pure-CPU SIMD and thread-pool routines shared by the CUDA backend's cold/hybrid expert offload,
# unit tests (cold_dot_test, cuda_op_test), and microbenchmarks (cuda_bench). Built once instead of
# up to 4x across targets (and usable in CPU-only builds without CUDA).
set(FLYX_COLD_AVX2_SOURCES
    backends/cuda/runtime/offload/cold_bf16_avx2.cpp
    backends/cuda/runtime/offload/cold_dot_avx2.cpp
    backends/cuda/runtime/offload/cold_q8_avx2.cpp
    backends/cuda/runtime/offload/cold_q8_avxvnni.cpp
    backends/cuda/runtime/offload/q4k_panel_avx2.cpp
    backends/cuda/runtime/offload/q4k_panel_avxvnni.cpp)
set(FLYX_COLD_AVX512_SOURCES
    backends/cuda/runtime/offload/cold_bf16_avx512.cpp
    backends/cuda/runtime/offload/cold_dot_avx512.cpp
    backends/cuda/runtime/offload/cold_q8_avx512.cpp
    backends/cuda/runtime/offload/cold_q8_avx512vnni.cpp
    backends/cuda/runtime/offload/q4k_panel_avx512.cpp
    backends/cuda/runtime/offload/q4k_panel_avx512vnni.cpp)
# Guard against accidentally adding a baseline dispatcher (e.g. dense_cpu_mlp.cpp) to a per-ISA list, which would
# compile unconditionally executed code with AVX2/AVX-512 flags and trap with SIGILL on CPUs lacking that ISA.
foreach(src IN LISTS FLYX_COLD_AVX2_SOURCES)
  if(NOT src MATCHES "_avx(2|vnni)\\.cpp$")
    message(FATAL_ERROR "FLYX_COLD_AVX2_SOURCES may only contain ISA-gated *_avx2.cpp / *_avxvnni.cpp files (got ${src})")
  endif()
endforeach()
foreach(src IN LISTS FLYX_COLD_AVX512_SOURCES)
  if(NOT src MATCHES "_avx512(vnni)?\\.cpp$")
    message(FATAL_ERROR "FLYX_COLD_AVX512_SOURCES may only contain ISA-gated *_avx512.cpp / *_avx512vnni.cpp files (got ${src})")
  endif()
endforeach()
add_library(flyx_cuda_cold_cpu STATIC
    backends/cuda/runtime/offload/cold_bf16.cpp
    backends/cuda/runtime/offload/cold_dot.cpp
    backends/cuda/runtime/offload/cold_q8.cpp
    backends/cuda/runtime/offload/q4k_panel.cpp
    backends/cuda/runtime/offload/dense_cpu_mlp.cpp
    ${FLYX_COLD_AVX2_SOURCES}
    ${FLYX_COLD_AVX512_SOURCES}
    backends/cuda/runtime/offload/cold_pool.cpp
    backends/cuda/runtime/offload/hybrid_pool.cpp
    backends/cuda/runtime/offload/expert_path.cpp
    backends/cuda/runtime/offload/expert_profile.cpp)
target_include_directories(flyx_cuda_cold_cpu PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include
                           ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(flyx_cuda_cold_cpu PUBLIC Threads::Threads)
# Each instruction set's kernels are built for that set (backends/cuda/runtime/offload/cold_simd.h): every
# instruction in them VEX or EVEX encoded, std::fma one instruction.  cold_dot.cpp, cold_q8.cpp, q4k_panel.cpp, and
# dense_cpu_mlp.cpp stay baseline x86-64 and call into a set only where the CPU has it.  x86-64 only: elsewhere the
# set files compile to nothing.
set(FLYX_COLD_X86 OFF)
if(MSVC)
  if(CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(x64|X64|AMD64|x86_64)$")
    set(FLYX_COLD_X86 ON)
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|X86_64)$")
  set(FLYX_COLD_X86 ON)
endif()
set(FLYX_COLD_Q8_SOURCES
    backends/cuda/runtime/offload/cold_bf16.cpp
    backends/cuda/runtime/offload/cold_bf16_avx2.cpp
    backends/cuda/runtime/offload/cold_bf16_avx512.cpp
    backends/cuda/runtime/offload/cold_q8.cpp
    backends/cuda/runtime/offload/cold_q8_avx2.cpp
    backends/cuda/runtime/offload/cold_q8_avxvnni.cpp
    backends/cuda/runtime/offload/cold_q8_avx512.cpp
    backends/cuda/runtime/offload/cold_q8_avx512vnni.cpp
    backends/cuda/runtime/offload/q4k_panel.cpp
    backends/cuda/runtime/offload/q4k_panel_avx2.cpp
    backends/cuda/runtime/offload/q4k_panel_avxvnni.cpp
    backends/cuda/runtime/offload/q4k_panel_avx512.cpp
    backends/cuda/runtime/offload/q4k_panel_avx512vnni.cpp
    backends/cuda/runtime/offload/dense_cpu_mlp.cpp)
foreach(src IN LISTS FLYX_COLD_AVX2_SOURCES FLYX_COLD_AVX512_SOURCES FLYX_COLD_Q8_SOURCES)
  set(FLYX_COLD_OPTIONS_${src} "")
endforeach()
if(FLYX_COLD_X86)
  include(CheckCXXCompilerFlag)
  if(MSVC)
    # MSVC's /fp:precise (its default) fuses no multiply and add; /arch:AVX2 implies FMA and F16C.
    set(FLYX_COLD_AVX2_FLAGS /arch:AVX2)
    set(FLYX_COLD_AVX512_FLAGS /arch:AVX512)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")  # clang-cl: the other sets by their clang names
      list(APPEND FLYX_COLD_AVX2_FLAGS /clang:-mfma /clang:-mf16c)
      list(APPEND FLYX_COLD_AVX512_FLAGS /clang:-mfma /clang:-mf16c)
      set(FLYX_COLD_AVXVNNI_FLAG /clang:-mavxvnni)
      set(FLYX_COLD_AVX512VNNI_FLAG /clang:-mavx512vnni)
    endif()
  else()
    set(FLYX_COLD_AVX2_FLAGS -mavx2 -mfma -mf16c)
    set(FLYX_COLD_AVX512_FLAGS -mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512dq -mavx512vl)
    check_cxx_compiler_flag(-mavxvnni FLYX_HAVE_MAVXVNNI)
    check_cxx_compiler_flag(-mavx512vnni FLYX_HAVE_MAVX512VNNI)
    if(FLYX_HAVE_MAVXVNNI)
      set(FLYX_COLD_AVXVNNI_FLAG -mavxvnni)
    endif()
    if(FLYX_HAVE_MAVX512VNNI)
      set(FLYX_COLD_AVX512VNNI_FLAG -mavx512vnni)
    endif()
  endif()
  foreach(src IN LISTS FLYX_COLD_AVX2_SOURCES)
    list(APPEND FLYX_COLD_OPTIONS_${src} ${FLYX_COLD_AVX2_FLAGS})
  endforeach()
  foreach(src IN LISTS FLYX_COLD_AVX512_SOURCES)
    list(APPEND FLYX_COLD_OPTIONS_${src} ${FLYX_COLD_AVX512_FLAGS})
  endforeach()
  list(APPEND FLYX_COLD_OPTIONS_backends/cuda/runtime/offload/cold_q8_avxvnni.cpp ${FLYX_COLD_AVXVNNI_FLAG})
  list(APPEND FLYX_COLD_OPTIONS_backends/cuda/runtime/offload/cold_q8_avx512vnni.cpp ${FLYX_COLD_AVX512VNNI_FLAG})
  list(APPEND FLYX_COLD_OPTIONS_backends/cuda/runtime/offload/q4k_panel_avxvnni.cpp ${FLYX_COLD_AVXVNNI_FLAG})
  list(APPEND FLYX_COLD_OPTIONS_backends/cuda/runtime/offload/q4k_panel_avx512vnni.cpp ${FLYX_COLD_AVX512VNNI_FLAG})
endif()
# The CPU path's ggml dots give their scalar form's bits only with their roundings as written:
# GCC and Clang in GNU mode would fuse a multiply and an add into one rounding, even across statements.
if(NOT MSVC)
  foreach(src IN LISTS FLYX_COLD_Q8_SOURCES)
    list(APPEND FLYX_COLD_OPTIONS_${src} -ffp-contract=off)
  endforeach()
endif()
foreach(src IN LISTS FLYX_COLD_AVX2_SOURCES FLYX_COLD_AVX512_SOURCES FLYX_COLD_Q8_SOURCES)
  if(FLYX_COLD_OPTIONS_${src})
    set_source_files_properties(${src} PROPERTIES COMPILE_OPTIONS "${FLYX_COLD_OPTIONS_${src}}")
  endif()
endforeach()

set(FLYX_CPU_REF_SOURCES backends/cpu_ref/cpu_ref.cpp backends/cpu_ref/description.cpp backends/cpu_ref/weights.cpp
                         backends/cpu_ref/adapters.cpp backends/cpu_ref/attention.cpp backends/cpu_ref/draft_blocks.cpp
                         backends/cpu_ref/draft_steps.cpp backends/cpu_ref/drafters.cpp backends/cpu_ref/experts.cpp
                         backends/cpu_ref/head.cpp backends/cpu_ref/parts.cpp backends/cpu_ref/recurrent.cpp
                         backends/cpu_ref/run.cpp backends/cpu_ref/sequence.cpp backends/cpu_ref/snapshots.cpp
                         backends/cpu_ref/streams.cpp backends/cpu_ref/vision.cpp)
add_library(flyx-cpu_ref MODULE ${FLYX_CPU_REF_SOURCES})
target_include_directories(flyx-cpu_ref PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include
                           ${CMAKE_SOURCE_DIR}/third_party)
set_target_properties(flyx-cpu_ref PROPERTIES PREFIX "lib")
flyx_for_size(flyx-cpu_ref)

if(FLYX_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    # For every directory with CUDA sources (the backend, its kernel tests, the
    # microbenchmarks): the CUDA runtime is linked statically, so the only thing
    # a user needs installed is the NVIDIA driver.
    enable_language(CUDA)
    # FindCUDAToolkit looks for some 80 libraries (we link one: cudart_static). Under WSL the PATH carries the
    # Windows PATH, dozens of /mnt/c directories that are slow to search: the look-up took 75 of a 76 s configure.
    # The toolkit is found from the compiler, not from PATH.
    set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH OFF)
    find_package(CUDAToolkit 13.0 REQUIRED)
    unset(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
    find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
    add_subdirectory(backends/cuda)
  else()
    message(WARNING "CUDA compiler not found: building without the CUDA backend")
  endif()
endif()

# The CLI loads backend modules at run time, so building the executable alone can leave a stale backend.
add_custom_target(flyx-runtime)
add_dependencies(flyx-runtime flyx-cli flyx flyx-cpu_ref)
if(TARGET flyx-cuda)
  add_dependencies(flyx-runtime flyx-cuda)
endif()

string(TOUPPER "${FLYX_BUILD_UI}" _flyx_build_ui_upper)
if(_flyx_build_ui_upper MATCHES "^(ON|TRUE|1)$")
  set(_flyx_ui_mode "REQUIRED")
elseif(_flyx_build_ui_upper MATCHES "^(OFF|FALSE|0)$")
  set(_flyx_ui_mode "OFF")
elseif(_flyx_build_ui_upper STREQUAL "AUTO")
  set(_flyx_ui_mode "AUTO")
else()
  message(FATAL_ERROR "Invalid FLYX_BUILD_UI='${FLYX_BUILD_UI}': expected AUTO, ON, or OFF")
endif()

set(_flyx_ui_enabled OFF)
if(NOT _flyx_ui_mode STREQUAL "OFF")
  find_program(FLYX_CARGO cargo)
  set(_flyx_ui_missing "")
  if(NOT FLYX_CARGO)
    list(APPEND _flyx_ui_missing "Rust/Cargo (install via rustup: https://rustup.rs)")
  endif()
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_program(FLYX_PKG_CONFIG pkg-config)
    set(_flyx_ui_linux_rc 1)
    if(FLYX_PKG_CONFIG)
      execute_process(COMMAND ${FLYX_PKG_CONFIG} --exists fontconfig wayland-client
                      RESULT_VARIABLE _flyx_ui_linux_rc
                      OUTPUT_QUIET ERROR_QUIET)
    endif()
    if(NOT _flyx_ui_linux_rc EQUAL 0)
      list(APPEND _flyx_ui_missing
           "Linux UI development libraries (sudo apt-get install pkg-config libfontconfig1-dev libwayland-dev)")
    endif()
  endif()
  if(_flyx_ui_missing)
    string(JOIN "; " _flyx_ui_missing_msg ${_flyx_ui_missing})
    if(_flyx_ui_mode STREQUAL "REQUIRED")
      message(FATAL_ERROR "FLYX_BUILD_UI=ON requires ${_flyx_ui_missing_msg}")
    else()
      message(STATUS "Skipping native flyx-ui console (missing ${_flyx_ui_missing_msg})")
    endif()
  else()
    set(_flyx_ui_enabled ON)
  endif()
endif()

if(_flyx_ui_enabled)
  set(FLYX_UI_TARGET_DIR "${CMAKE_BINARY_DIR}/flyx-ui-target")
  set(FLYX_UI_CARGO_PROFILE "$<IF:$<CONFIG:Debug>,dev,release>")
  set(FLYX_UI_CARGO_OUT
      "${FLYX_UI_TARGET_DIR}/$<IF:$<CONFIG:Debug>,debug,release>/flyx-ui${CMAKE_EXECUTABLE_SUFFIX}")
  get_property(_flyx_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
  if(_flyx_is_multi_config)
    set(FLYX_UI_RUNTIME_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/$<CONFIG>")
  else()
    set(FLYX_UI_RUNTIME_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
  endif()
  set(FLYX_UI_OUT "${FLYX_UI_RUNTIME_DIR}/flyx-ui${CMAKE_EXECUTABLE_SUFFIX}")
  set(_flyx_ui_static_crt OFF)
  if(WIN32 AND FLYX_STATIC_RUNTIME)
    set(_flyx_ui_static_crt ON)
  endif()
  add_custom_target(flyx-ui ALL
    COMMAND "${CMAKE_COMMAND}"
            "-DCARGO=${FLYX_CARGO}"
            "-DMANIFEST=${CMAKE_SOURCE_DIR}/apps/flyx-ui/Cargo.toml"
            "-DTARGET_DIR=${FLYX_UI_TARGET_DIR}"
            "-DPROFILE=${FLYX_UI_CARGO_PROFILE}"
            "-DKIND=bin"
            "-DCARGO_OUT=${FLYX_UI_CARGO_OUT}"
            "-DRUNTIME_OUT=${FLYX_UI_OUT}"
            "-DSTATIC_CRT=${_flyx_ui_static_crt}"
            -P "${CMAKE_SOURCE_DIR}/cmake/build_ui.cmake"
    COMMENT "Building native flyx-ui console"
    VERBATIM)
  install(PROGRAMS "${FLYX_UI_OUT}"
          DESTINATION bin)
endif()

if(FLYX_STANDALONE_EXE)
  add_library(flyx_cpu_ref_static STATIC ${FLYX_CPU_REF_SOURCES})
  target_compile_definitions(flyx_cpu_ref_static PRIVATE FLYX_STATIC_BACKEND)
  target_include_directories(flyx_cpu_ref_static PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include
                             ${CMAKE_SOURCE_DIR}/third_party)
  add_executable(flyx-standalone apps/flyx-cli/entry.cpp)
  target_compile_definitions(flyx-standalone PRIVATE FLYX_STANDALONE_EXE=1)
  target_link_libraries(flyx-standalone PRIVATE flyx_cli_objects flyx_cpu_ref_static)
  if(TARGET flyx_cuda_static)
    target_compile_definitions(flyx-standalone PRIVATE FLYX_HAVE_BUILTIN_CUDA=1)
    target_link_libraries(flyx-standalone PRIVATE flyx_cuda_static)
  endif()
  if(_flyx_ui_enabled)
    if(WIN32)
      set(FLYX_UI_STATIC_NAME "flyx_ui.lib")
    else()
      set(FLYX_UI_STATIC_NAME "libflyx_ui.a")
    endif()
    set(FLYX_UI_STATIC_CARGO_OUT
        "${FLYX_UI_TARGET_DIR}/$<IF:$<CONFIG:Debug>,debug,release>/${FLYX_UI_STATIC_NAME}")
    if(_flyx_is_multi_config)
      set(FLYX_UI_STATIC_DIR "${CMAKE_BINARY_DIR}/flyx-ui-static/$<CONFIG>")
    else()
      set(FLYX_UI_STATIC_DIR "${CMAKE_BINARY_DIR}/flyx-ui-static")
    endif()
    set(FLYX_UI_STATIC_OUT "${FLYX_UI_STATIC_DIR}/${FLYX_UI_STATIC_NAME}")
    add_custom_target(flyx-ui-static
      BYPRODUCTS "${FLYX_UI_STATIC_OUT}"
      COMMAND "${CMAKE_COMMAND}"
              "-DCARGO=${FLYX_CARGO}"
              "-DMANIFEST=${CMAKE_SOURCE_DIR}/apps/flyx-ui/Cargo.toml"
              "-DTARGET_DIR=${FLYX_UI_TARGET_DIR}"
              "-DPROFILE=${FLYX_UI_CARGO_PROFILE}"
              "-DKIND=staticlib"
              "-DCARGO_OUT=${FLYX_UI_STATIC_CARGO_OUT}"
              "-DRUNTIME_OUT=${FLYX_UI_STATIC_OUT}"
              "-DSTATIC_CRT=${_flyx_ui_static_crt}"
              -P "${CMAKE_SOURCE_DIR}/cmake/build_ui.cmake"
      COMMENT "Building builtin flyx-ui static library"
      VERBATIM)
    add_dependencies(flyx-standalone flyx-ui-static)
    target_compile_definitions(flyx-standalone PRIVATE FLYX_HAVE_BUILTIN_UI=1)
    target_link_libraries(flyx-standalone PRIVATE "${FLYX_UI_STATIC_OUT}")
    if(WIN32)
      target_link_libraries(flyx-standalone PRIVATE
        user32 gdi32 shell32 ole32 oleaut32 comctl32 comdlg32 dwmapi imm32 uxtheme
        uiautomationcore ws2_32 bcrypt advapi32 ntdll userenv dbghelp
        synchronization shcore propsys runtimeobject)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      target_link_libraries(flyx-standalone PRIVATE
        fontconfig wayland-client ${CMAKE_DL_LIBS} Threads::Threads m)
    elseif(APPLE)
      target_link_libraries(flyx-standalone PRIVATE
        objc "-framework AppKit" "-framework Carbon" "-framework CoreFoundation" "-framework CoreGraphics"
        "-framework CoreText" "-framework Foundation" "-framework IOSurface" "-framework QuartzCore"
        "-framework Security" "-framework UniformTypeIdentifiers")
    endif()
  endif()
  flyx_program(flyx-standalone)
endif()

# ---- install: the layout of the release package ------------------------------------------
#   bin/flyx, bin/flyx-server (a link)  (find backends in ../lib/flyx; Windows: flyx.exe, no link)
#   lib/libflyx.so                         C API (Windows: flyx.dll, flyx.lib)
#   lib/flyx/libflyx-<backend>.so       backends, loaded at start-up (Windows: .dll)
#   include/flyx/flyx.h, python/flyx (ctypes binding)
install(TARGETS flyx-cli RUNTIME DESTINATION bin)
if(NOT WIN32)
  install(CODE "file(CREATE_LINK flyx \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/flyx-server\" SYMBOLIC)")
endif()
install(TARGETS flyx LIBRARY DESTINATION lib RUNTIME DESTINATION lib ARCHIVE DESTINATION lib)  # Windows: flyx.dll, flyx.lib
install(TARGETS flyx-cpu_ref LIBRARY DESTINATION lib/flyx)
if(TARGET flyx-cuda)
  install(TARGETS flyx-cuda LIBRARY DESTINATION lib/flyx)
endif()
install(FILES include/flyx/flyx.h DESTINATION include/flyx)
install(DIRECTORY python/flyx DESTINATION python PATTERN "__pycache__" EXCLUDE)
install(FILES README.md LICENSE NOTICE DESTINATION .)
install(DIRECTORY third_party/ DESTINATION third_party FILES_MATCHING
        PATTERN "LICENSE*" PATTERN "NOTICE" PATTERN "README.*.md" PATTERN "picojson.h")

# ---- tests and microbenchmarks ------------------------------------------------------------
if(FLYX_TESTS)
  if(NOT Python3_FOUND)
    find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
  endif()
  enable_testing()
  add_subdirectory(tests)
  add_subdirectory(bench)
endif()
