# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
# Tests, laid out like the sources they check:
#   core/tokenizer/      tokenizer vs HuggingFace on recorded cases; its BPE vs the rule on vocabularies made there
#   core/modelfile/      the GGUF reader (the container); make_gguf.py writes the GGUF fixtures with the gguf package;
#                        the .flyx reader on files that are wrong (write_flyx.h writes them)
#   ops/activation/      NemoChonk's squared ReLU vs values worked out apart
#   ops/dtype/           GGML block weights as float64 vs the gguf package's decoder
#                        and float weights to Q4_K and IQ4_XS blocks (draft-only experts) read back through it
#   ops/moe/             the router's bias on its logits vs selections written out, and the bias on its scores
#   ops/rope/            FLYX_ROPE_INTERLEAVED in the halves order the CUDA backend uploads vs the interleaved reference
#   ops/draft/           a drafter's tree (best_first_tree): its trunk the walk's chain, at most 7 drafts, then branches
#                        best first over blocks narrower and wider than the tree
#   ops/hc/              a wide residual's static read and write (HC READ and WRITE) vs rows computed by hand
#   ops/gdn/             the gated delta product (u steps a token) vs its steps written out and gdn_row's pseudo-rows
#   ops/                 the float64 references' sums side by side: each output the bits of its sum alone
#   models/              a model's description from a GGUF file means the one from its .flyx file
#   models/drafters/     the drafters the architectures share: their published configs; DFlash2's config, the dense
#                        targets that take one from a GGUF drafter file, drafter files that are refused
#   models/vision/       Mistral's image preprocessing against OpenCV's resize and mistral_common; Pixtral's tower
#                        from an mmproj's header
#   core/exec/           telemetry (what the server reports to monitors), the request pipeline, a reply's text,
#                        the scheduler (requests taking turns), the C API
#   core/render/         chat templates vs transformers
#   core/speculation/    which round a session launches next (the drafter's widths, lookup rounds)
#   core/plan/           the memory budget (a context shrinks to what fits); the round plans
#   models/formats/      chat formats: reading replies back; renderers written for a template vs the Jinja engine;
#                        reply grammars
#   backends/cuda/       every CUDA kernel vs the float64 ops (ops/); a DFlash2 drafter's context ring (its slots,
#                        the positions it still holds for rewinds, restores and snapshots); the rings checkpoints
#                        copy (sliding-window layers', the MTP layer's: their slots, what they hold for rewinds)
#   backends/cpu_ref/    the MLP and attention blocks the float64 backend refuses at open, as the CUDA backend does at
#                        load; a session's allocation failed back to its caller; a wide residual's rules at open and
#                        its READ and WRITE through prefill passes; NemoChonk's FFN blocks run one by one through
#                        the backend ABI against their composition written out (latent_moe_test.cpp)
#   e2e/                 the whole engine vs the Python reference (golden; make_tiny.py builds the tiny
#                        models and their golden outputs), and a real model vs transformers; Mistral 3's Pixtral
#                        tower on the backends and vs transformers (pixtral_mmproj.py writes its mmproj)
#   apps/flyx-server/    the stored responses and the HTTP API (run against a live server)
#   apps/flyx-cli/       the command line's file paths and flags, flyx bench on a prompt set (the tiny model),
#                        flyx monitor's frame (a stand-in server)
#   apps/common/         numbers given on the command line, the drafters fetched beside a model
#   bench/ab/            two builds' records of one prompt set compared answer for answer, round for round
#                        (same_runs.py)
#   python/reference/    the Python reference vs transformers; NemoChonk's (no transformers model) against itself
#   python/convert/      the converter: configs and tokenizer pipelines it refuses, a post-processor's prefix; a
#                        drafter stored as published; a V-LoRA's export and what is refused of it; a V-LoRA file's
#                        tensors are its sources' (check_lora_convert.py)
#
# Labels (docs/testing.md; the test presets in CMakePresets.json select by them).  Every test has one tier, what it
# needs and so about what it costs:
#   unit    no fixture, no model file: seconds        tiny    the tiny models (make_assets): seconds
#   golden  a whole golden_test or gguf_e2e_test run, or a fixture minutes in the making (make_nemochonk) and the
#           tests on it                               tools   a bench or tools script's own test (not the engine's)
# and any of these aspects: gpu (a CUDA device: every test of the CUDA block below, and the ones above it that take
# the CUDA backend too), gpu_serial (the device's free memory measured: runs alone), smoke (a golden or GPU test the
# quick preset runs anyway), server (starts flyx serve).  The registering functions below label what they know; flyx_finish_test_labels() (each
# directory's end) gives a test without a tier one (tiny with a fixture, else unit), adds quick (unit and tiny tests
# that do not need the GPU, and the smoke ones), unsets the shell's settings the test presets clear, and
# refuses the configure where a test breaks these rules.
# The labels it cannot infer are at this file's end.
# Labels are only ever appended (set_property(TEST ... APPEND PROPERTY LABELS ...)): one set elsewhere stays.

# Each independent generator owns a directory under assets. make_gguf_assets extends make_assets in place.
set(asset_root ${CMAKE_BINARY_DIR}/assets)
set(ASSETS ${asset_root}/core)
set(inkling2_assets ${asset_root}/inkling2)
set(nemochonk_assets ${asset_root}/nemochonk)
set(qwen4exp_assets ${asset_root}/qwen4exp)

# The variables the test presets clear: test-base's environment in CMakePresets.json (the engine's and server's
# settings of core/os/env.h, PYTHONOPTIMIZE), read from there so that a run without a preset clears the same ones.
function(flyx_test_cleared_env out)
  set(file ${CMAKE_SOURCE_DIR}/CMakePresets.json)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${file})
  file(READ ${file} presets)
  string(JSON n LENGTH "${presets}" testPresets)
  math(EXPR last "${n} - 1")
  foreach(i RANGE ${last})
    string(JSON name GET "${presets}" testPresets ${i} name)
    if(name STREQUAL "test-base")
      string(JSON n LENGTH "${presets}" testPresets ${i} environment)
      math(EXPR last "${n} - 1")
      set(names "")
      foreach(j RANGE ${last})
        string(JSON var MEMBER "${presets}" testPresets ${i} environment ${j})
        list(APPEND names ${var})
      endforeach()
      set(${out} ${names} PARENT_SCOPE)
      return()
    endif()
  endforeach()
  message(FATAL_ERROR "${file}: no test preset test-base (the environment the tests run without)")
endfunction()

# After a directory's last test: the tier where none was given, quick, the GPU tests' slot and preflight, the shell's
# settings unset, the rules.
function(flyx_finish_test_labels)
  set(tier_labels unit tiny golden tools)
  set(aspect_labels gpu gpu_serial smoke server)
  flyx_test_cleared_env(cleared_env)
  # The rates and profiles a test measures, beside whatever tests run then, are not the ones the user's flyx plans with.
  set(cache_var XDG_CACHE_HOME)
  if(WIN32)
    set(cache_var LOCALAPPDATA)
  endif()
  get_property(tests DIRECTORY PROPERTY TESTS)
  set(errors "")
  foreach(t IN LISTS tests)
    # A plain ctest as a preset's: the shell's FLYX_BACKEND_DIR, FLYX_BACKEND_OPTIONS, ... unset, but for what the
    # test sets itself (its ENVIRONMENT is applied before ENVIRONMENT_MODIFICATION, which would unset that too).
    get_test_property(${t} ENVIRONMENT own_env)
    set(unset "")
    foreach(var IN LISTS cleared_env)
      if(NOT own_env MATCHES "(^|;)${var}=")
        list(APPEND unset "${var}=unset:")
      endif()
    endforeach()
    set_property(TEST ${t} APPEND PROPERTY ENVIRONMENT_MODIFICATION ${unset}
                 "${cache_var}=set:${CMAKE_BINARY_DIR}/test-cache")
    get_test_property(${t} LABELS labels)
    if(NOT labels)
      set(labels "")
    endif()
    list(REMOVE_DUPLICATES labels)
    get_test_property(${t} FIXTURES_REQUIRED fixtures)
    get_test_property(${t} FIXTURES_SETUP setups)
    get_test_property(${t} RUN_SERIAL serial)
    set(tier ${labels})
    list(FILTER tier INCLUDE REGEX "^(unit|tiny|golden|tools)$")
    list(LENGTH tier n)
    if(n EQUAL 0)
      if(fixtures)
        set(tier tiny)
      else()
        set(tier unit)
      endif()
      set_property(TEST ${t} APPEND PROPERTY LABELS ${tier})
      list(APPEND labels ${tier})
    elseif(n GREATER 1)
      string(APPEND errors "  ${t}: tiers ${tier} (one only)\n")
    endif()
    foreach(l IN LISTS labels)
      if(NOT l IN_LIST tier_labels AND NOT l IN_LIST aspect_labels)
        string(APPEND errors "  ${t}: unknown label ${l} (the tiers: ${tier_labels}; the aspects: ${aspect_labels})\n")
      endif()
    endforeach()
    if(serial AND NOT "gpu_serial" IN_LIST labels)
      string(APPEND errors "  ${t}: RUN_SERIAL is for the tests measuring the device (flyx_add_golden_test SERIAL)\n")
    endif()
    if("gpu_serial" IN_LIST labels AND NOT "gpu" IN_LIST labels)
      string(APPEND errors "  ${t}: gpu_serial outside a GPU test\n")
    endif()
    # A slot of the GPU (tests/gpu_resources.json, the presets' resourceSpecFile): CPU tests run beside the GPU's at
    # any -j, the GPU's bounded on their own.  Without a resource spec (no preset) ctest ignores it.  And
    # gpu_preflight before it (the GPU not already in use by another program), which takes no slot itself.
    if("gpu" IN_LIST labels AND NOT "gpu_preflight" IN_LIST setups)
      set_property(TEST ${t} PROPERTY RESOURCE_GROUPS "gpus:1")
      set_property(TEST ${t} APPEND PROPERTY FIXTURES_REQUIRED gpu_preflight)
    endif()
    # A release build (FLYX_TUNE_CANDIDATES off) refuses the measurement options and the shapes of tiny models that no
    # released model has: a model test that comes to such a refusal is skipped (a build with the candidates runs it).
    if("gpu" IN_LIST labels AND NOT FLYX_TUNE_CANDIDATES AND NOT t MATCHES "^cuda_(ops|loader)")
      set_property(TEST ${t} PROPERTY SKIP_REGULAR_EXPRESSION
                   "this build has the released models' shapes" "is not compiled in this build")
    endif()
    if("smoke" IN_LIST labels OR (tier MATCHES "^(unit|tiny)$" AND NOT "gpu" IN_LIST labels))
      set_property(TEST ${t} APPEND PROPERTY LABELS quick)
    endif()
  endforeach()
  if(errors)
    message(FATAL_ERROR "test labels (tests/CMakeLists.txt, flyx_finish_test_labels):\n${errors}")
  endif()
endfunction()

function(flyx_register_test name target)
  add_test(NAME ${name} COMMAND ${target} ${ARGN})
endfunction()

# Precompile nlohmann/json.hpp once and reuse it across C++ unit tests whose compile flags and
# definitions match flyx_core's public interface, avoiding re-parsing ~25k lines per test target.
add_library(flyx_test_pch STATIC common/pch_anchor.cpp)
target_link_libraries(flyx_test_pch PUBLIC flyx_core)
# GCC rejects a static library's -fPIC header in the -fPIE executables that all reuse it.
if(CMAKE_POSITION_INDEPENDENT_CODE AND CMAKE_CXX_COMPILE_OPTIONS_PIE)
  set_property(TARGET flyx_test_pch PROPERTY POSITION_INDEPENDENT_CODE OFF)
  target_compile_options(flyx_test_pch PRIVATE ${CMAKE_CXX_COMPILE_OPTIONS_PIE})
endif()
flyx_precompile_headers(flyx_test_pch PRIVATE ${FLYX_PCH_JSON})

function(flyx_add_unit_test target source)
  cmake_parse_arguments(ARG "NO_PCH" "" "" ${ARGN})
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE flyx_core ${ARG_UNPARSED_ARGUMENTS})
  if(NOT ARG_NO_PCH AND NOT target STREQUAL "cold_dot_test")
    flyx_precompile_headers(${target} REUSE_FROM flyx_test_pch)
  endif()
endfunction()

function(flyx_add_py_test name script)
  cmake_parse_arguments(ARG "" "TIMEOUT;SKIP_RETURN_CODE" "ARGS;FIXTURES;ENVIRONMENT;PY_FLAGS;LABELS" ${ARGN})
  add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE} ${ARG_PY_FLAGS} ${script} ${ARG_ARGS})
  if(ARG_FIXTURES)
    set_tests_properties(${name} PROPERTIES FIXTURES_REQUIRED "${ARG_FIXTURES}")
  endif()
  if(ARG_TIMEOUT)
    set_tests_properties(${name} PROPERTIES TIMEOUT ${ARG_TIMEOUT})
  endif()
  if(ARG_SKIP_RETURN_CODE)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE ${ARG_SKIP_RETURN_CODE})
  endif()
  if(ARG_ENVIRONMENT)
    set_tests_properties(${name} PROPERTIES ENVIRONMENT "${ARG_ENVIRONMENT}")
  endif()
  set(labels ${ARG_LABELS})
  if(script MATCHES "/bench/")
    list(APPEND labels tools)  # a bench script's own test
  endif()
  if(script MATCHES "/apps/flyx-server/")
    list(APPEND labels server)
  endif()
  if(labels)
    set_property(TEST ${name} APPEND PROPERTY LABELS ${labels})
  endif()
endfunction()

function(flyx_add_golden_test name)
  cmake_parse_arguments(ARG "SERIAL" "ENV" "ARGS;FIXTURES;LABELS" ${ARGN})
  add_test(NAME ${name} COMMAND golden_test ${ASSETS} ${ARG_ARGS})
  set(fixtures ${ARG_FIXTURES})
  if(NOT fixtures)
    set(fixtures assets)
  endif()
  set_tests_properties(${name} PROPERTIES FIXTURES_REQUIRED "${fixtures}")
  if(ARG_ENV)
    set_tests_properties(${name} PROPERTIES ENVIRONMENT "${ARG_ENV}")
  endif()
  set(labels golden ${ARG_LABELS})
  if(ARG_SERIAL)
    set_tests_properties(${name} PROPERTIES RUN_SERIAL TRUE)
    list(APPEND labels gpu_serial)
  endif()
  set_property(TEST ${name} APPEND PROPERTY LABELS ${labels})
endfunction()

flyx_add_unit_test(tokenizer_test core/tokenizer/tokenizer_test.cpp)
flyx_add_unit_test(merge_test core/tokenizer/merge_test.cpp)
flyx_add_unit_test(flyx_format_test core/modelfile/flyx_test.cpp)
flyx_add_unit_test(flyx_pack_test core/modelfile/flyx_pack_test.cpp)
flyx_add_unit_test(drafter_dir_test core/modelfile/drafter_dir_test.cpp)
add_dependencies(drafter_dir_test flyx-cpu_ref)
flyx_add_unit_test(module_pattern_test core/modelfile/module_pattern_test.cpp)
flyx_add_unit_test(peft_dir_test core/modelfile/peft_dir_test.cpp)
flyx_add_unit_test(hub_test core/hub/hub_test.cpp Threads::Threads)
flyx_add_unit_test(chat_test core/render/chat_test.cpp)
flyx_add_unit_test(document_test core/document/document_test.cpp)
add_test(NAME document_reader COMMAND document_test)
flyx_add_unit_test(tags_test models/formats/tags_test.cpp)
flyx_add_unit_test(qwen35_format_test models/formats/qwen35_test.cpp)
flyx_add_unit_test(harmony_format_test models/formats/harmony_test.cpp)
flyx_add_unit_test(gemma4_format_test models/formats/gemma4_test.cpp)
flyx_add_unit_test(muse_glimmer_format_test models/formats/muse_glimmer_test.cpp)
flyx_add_unit_test(mistral_format_test models/formats/mistral_test.cpp)
flyx_add_unit_test(grammar_test models/formats/grammar_test.cpp)
flyx_add_unit_test(xgrammar_local_changes_test third_party/xgrammar/local_changes_test.cpp NO_PCH flyx_xgrammar)
flyx_add_unit_test(jinja_local_changes_test third_party/jinja/local_changes_test.cpp NO_PCH flyx_jinja)
flyx_add_unit_test(telemetry_test core/exec/telemetry_test.cpp)
flyx_add_unit_test(cgroup_memory_test core/os/cgroup_memory_test.cpp)
flyx_add_unit_test(disk_bytes_test core/os/disk_bytes_test.cpp)
flyx_add_unit_test(snapshot_store_test core/session/store_test.cpp)
flyx_add_unit_test(parked_edit_test core/session/parked_edit_test.cpp)
flyx_add_unit_test(divergence_checkpoint_test core/session/divergence_checkpoint_test.cpp flyx-test-host-kv)
add_dependencies(divergence_checkpoint_test flyx-cpu_ref)
flyx_add_unit_test(positional_rewind_test core/session/positional_rewind_test.cpp flyx-test-host-kv)
add_dependencies(positional_rewind_test flyx-cpu_ref)
flyx_add_unit_test(request_test core/exec/request_test.cpp)
flyx_add_unit_test(activations_unit_test core/exec/activations_test.cpp)
flyx_register_test(activations_unit activations_unit_test)
flyx_add_unit_test(score_unit_test core/exec/score_test.cpp)
flyx_add_unit_test(reply_text_test core/exec/reply_text_test.cpp)
flyx_add_unit_test(chooser_test core/speculation/chooser_test.cpp)
flyx_add_unit_test(lookup_memory_test core/speculation/lookup_memory_test.cpp)
flyx_add_unit_test(calibrate_test core/speculation/calibrate_test.cpp)
flyx_add_unit_test(round_costs_test core/speculation/round_costs_test.cpp)
flyx_add_unit_test(confidence_test core/speculation/confidence_test.cpp)
flyx_add_unit_test(tree_calibration_test core/speculation/tree_calibration_test.cpp)
flyx_add_unit_test(decode_round_cost_test core/plan/decode_round_cost_test.cpp)
flyx_add_unit_test(layout_rental_test core/plan/layout_rental_test.cpp)
flyx_add_unit_test(thinking_budget_test core/exec/thinking_budget_test.cpp)
flyx_add_unit_test(image_budget_test core/exec/image_budget_test.cpp)
flyx_add_unit_test(budget_test core/plan/budget_test.cpp)
# The room the end of a unified load leaves its committed sessions, and the device ledger set from it (no model).
flyx_add_unit_test(session_room_test core/plan/session_room_test.cpp)
flyx_register_test(session_room session_room_test)
# A gated delta product's round work at one and three updates a token (no model, no GPU).
flyx_add_unit_test(gdn_step_work_test core/plan/gdn_step_work_test.cpp)
flyx_register_test(gdn_step_work gdn_step_work_test)
flyx_add_unit_test(prefill_passes_test core/plan/prefill_passes_test.cpp)
flyx_add_unit_test(prefill_checkpoints_test core/exec/prefill_checkpoints_test.cpp)
flyx_add_unit_test(prefill_pricing_test core/plan/prefill_pricing_test.cpp)
flyx_add_unit_test(unified_prefill_pricing_test core/plan/unified_prefill_pricing_test.cpp)
flyx_add_unit_test(residency_pricing_test core/plan/residency_pricing_test.cpp)
flyx_add_unit_test(resource_walk_test core/plan/resource_walk_test.cpp)
flyx_add_unit_test(piece_runs_test core/plan/piece_runs_test.cpp)
flyx_add_unit_test(unified_planner_test core/plan/unified_planner_test.cpp)
flyx_add_unit_test(unified_planner_choices_test core/plan/unified_planner_choices_test.cpp)
flyx_add_unit_test(unified_planner_batches_test core/plan/unified_planner_batches_test.cpp)
flyx_add_unit_test(decode_placement_test core/plan/decode_placement_test.cpp)
flyx_add_unit_test(decode_layout_test core/plan/decode_layout_test.cpp)
flyx_add_unit_test(prefill_layout_test core/plan/prefill_layout_test.cpp)
flyx_add_unit_test(key_set_test core/plan/key_set_test.cpp)
flyx_add_unit_test(pool_layout_test core/plan/pool_layout_test.cpp)
flyx_add_unit_test(hand_plan_test core/plan/hand_plan_test.cpp)
flyx_add_unit_test(bound_pass_stage_test core/plan/bound_pass_stage_test.cpp)
flyx_add_unit_test(residency_solver_test core/plan/residency_solver_test.cpp)
flyx_add_unit_test(transfer_lanes_test core/plan/transfer_lanes_test.cpp)
flyx_add_unit_test(tier_demotion_test core/plan/tier_demotion_test.cpp)
flyx_add_unit_test(residency_identity_test core/plan/residency_identity_test.cpp)
flyx_add_unit_test(step_position_pricing_test core/plan/step_position_pricing_test.cpp)
flyx_add_unit_test(host_tier_allocator_test core/plan/host_tier_allocator_test.cpp)
# Overflow dense weights (core/plan/dense_offload.h): the three continuous paths' prices, both extreme hardware ratios and
# the R crossover, Gate 4, and decode layouts of a 30B dense model on 8 GB / 16 GB cards, and a weighing of the sessions
# decoding together between them (pure CPU).
flyx_add_unit_test(dense_offload_test core/plan/dense_offload_test.cpp)
flyx_register_test(dense_offload dense_offload_test)
flyx_register_test(host_tier_allocator host_tier_allocator_test)
flyx_add_unit_test(stream_arena_test core/plan/stream_arena_test.cpp)
flyx_add_unit_test(arena_packer_test core/plan/arena_packer_test.cpp)
flyx_add_unit_test(inkling2_manifest_test models/inkling2_manifest_test.cpp)
flyx_add_unit_test(decoder_tree_test models/common/decoder_tree_test.cpp)
flyx_add_unit_test(model_tree_test models/model_tree_test.cpp)
flyx_add_unit_test(step_position_test models/common/step_position_test.cpp)
flyx_add_unit_test(shared_blocks_test models/common/shared_blocks_test.cpp)
flyx_add_unit_test(cold_layer_caps_test core/plan/cold_layer_caps_test.cpp)
flyx_add_unit_test(prompt_touch_test core/plan/prompt_touch_test.cpp)
flyx_add_unit_test(tied_head_decode_test core/plan/tied_head_decode_test.cpp)
flyx_add_unit_test(decode_cadence_test core/exec/decode_cadence_test.cpp)
flyx_add_unit_test(device_clock_test core/exec/device_clock_test.cpp)
flyx_add_unit_test(unified_execution_loop_test core/exec/unified_execution_loop_test.cpp)
flyx_add_unit_test(plan_allocator_facts_test core/exec/plan_allocator_facts_test.cpp)
flyx_add_unit_test(load_bind_budget_test core/exec/load_bind_budget_test.cpp)
flyx_add_unit_test(prefill_pass_bind_test core/exec/prefill_pass_bind_test.cpp)
flyx_add_unit_test(load_manifests_test core/exec/load_manifests_test.cpp)
flyx_add_unit_test(step_workspaces_test core/exec/step_workspaces_test.cpp)
flyx_add_unit_test(load_placement_test core/plan/load_placement_test.cpp)
flyx_add_unit_test(unified_load_test core/exec/unified_load_test.cpp)
add_dependencies(unified_load_test flyx-cpu_ref)
flyx_add_unit_test(new_planner_replace_test core/exec/new_planner_replace_test.cpp)
add_dependencies(new_planner_replace_test flyx-cpu_ref)
if (MSVC)
  target_link_options(new_planner_replace_test PRIVATE /STACK:8388608)
endif()
flyx_add_unit_test(prefill_preview_test core/exec/prefill_preview_test.cpp)
add_dependencies(prefill_preview_test flyx-cpu_ref)
flyx_add_unit_test(file_fit_test core/plan/file_fit_test.cpp)
flyx_add_unit_test(auto_config_test core/plan/auto_config_test.cpp)
flyx_add_unit_test(bench_per_request_width_test core/exec/bench_per_request_width_test.cpp)
add_dependencies(bench_per_request_width_test flyx-cpu_ref)
flyx_add_unit_test(golden_test e2e/golden_test.cpp)
flyx_add_unit_test(gguf_test core/modelfile/gguf_test.cpp)
flyx_add_unit_test(relu2_test ops/activation/relu2_test.cpp)
add_test(NAME relu2 COMMAND relu2_test)
flyx_add_unit_test(ggml_test ops/dtype/ggml_test.cpp)
flyx_add_unit_test(quantize_test ops/dtype/quantize_test.cpp)
add_test(NAME dtype_quantize COMMAND quantize_test)
flyx_add_unit_test(route_logit_test ops/moe/route_logit_test.cpp)
add_test(NAME route_logit COMMAND route_logit_test)
flyx_add_unit_test(qwen4exp_ops_test ops/ple/qwen4exp_test.cpp)
add_test(NAME qwen4exp_ops COMMAND qwen4exp_ops_test)
# DeepSeek's lightning indexer (DSA) in float64 (ops/qsa/ref.h): its key, its scores and their selection.
flyx_add_unit_test(dsa_ops_test ops/qsa/dsa_test.cpp)
add_test(NAME dsa_ops COMMAND dsa_ops_test)
flyx_add_unit_test(ple_hash_test ops/ple/hash_test.cpp)
add_test(NAME ple_hash COMMAND ple_hash_test)
flyx_add_unit_test(rope_interleaved_test ops/rope/interleaved_test.cpp)
add_test(NAME rope_interleaved COMMAND rope_interleaved_test)
flyx_add_unit_test(kv_nvfp4_test ops/attention/kv_nvfp4_test.cpp)
add_test(NAME kv_nvfp4 COMMAND kv_nvfp4_test)
flyx_add_unit_test(draft_tree_test ops/draft/tree_test.cpp)
add_test(NAME draft_tree COMMAND draft_tree_test)
# A wide residual's static read and write (ops/hc/ref.h, HC READ and WRITE).
flyx_add_unit_test(hc_ops_test ops/hc/hc_test.cpp)
add_test(NAME hc_ops COMMAND hc_ops_test)
# The gated delta product's float64 reference: u steps a token, its pseudo-rows, the floor, the gated norm.
flyx_add_unit_test(gdn_product_test ops/gdn/product_test.cpp)
add_test(NAME gdn_product COMMAND gdn_product_test)
flyx_add_unit_test(direct_file_test core/os/direct_file_test.cpp)
add_test(NAME direct_file COMMAND direct_file_test)
flyx_add_unit_test(load_reads_test core/modelfile/load_reads_test.cpp)
add_test(NAME load_reads COMMAND load_reads_test)
flyx_add_unit_test(packed_rows_test backends/common/packed_rows_test.cpp)
add_test(NAME packed_rows COMMAND packed_rows_test)
# The description rules both backends check at open (backends/common/abi_checks.h): their refusals' form, the side
# writer before routed_from_side.
flyx_add_unit_test(abi_checks_test backends/common/abi_checks_test.cpp)
add_test(NAME abi_checks COMMAND abi_checks_test)
# What a prompt pass may copy of its activations, which both backends read from backends/common.
flyx_add_unit_test(capture_rules_test backends/common/capture_rules_test.cpp)
add_test(NAME capture_rules COMMAND capture_rules_test)
# The residual's precision in prefill passes and the form of a mixed stack, which both backends read from backends/common.
flyx_add_unit_test(residual_rule_test backends/common/residual_rule_test.cpp)
add_test(NAME residual_rule COMMAND residual_rule_test)
flyx_add_unit_test(cpu_ref_open_test backends/cpu_ref/open_test.cpp)
add_dependencies(cpu_ref_open_test flyx-cpu_ref)
add_test(NAME cpu_ref_open COMMAND cpu_ref_open_test)
# The reference's gated delta product through the backend ABI against its formulas: passes, rounds, folds.
flyx_add_unit_test(cpu_ref_gdp_test backends/cpu_ref/gdp_test.cpp)
add_dependencies(cpu_ref_gdp_test flyx-cpu_ref)
add_test(NAME cpu_ref_gdp COMMAND cpu_ref_gdp_test)
# DSA on the reference: an attention block's selected positions, prefilled, as backend_abi.h says.
flyx_add_unit_test(cpu_ref_dsa_test backends/cpu_ref/dsa_test.cpp)
add_dependencies(cpu_ref_dsa_test flyx-cpu_ref)
add_test(NAME cpu_ref_dsa COMMAND cpu_ref_dsa_test)
# NemoChonk's squared-ReLU MLP and latent experts on the reference, each in a layer of a wide residual
# through the backend ABI, the side rows an HC READ's.
flyx_add_unit_test(cpu_ref_latent_moe_test backends/cpu_ref/latent_moe_test.cpp)
add_dependencies(cpu_ref_latent_moe_test flyx-cpu_ref)
add_test(NAME cpu_ref_latent_moe COMMAND cpu_ref_latent_moe_test)
# ABI 113 on the reference: paged_kv modes and seq_kv_geometry from its own facts (no paged slots).
flyx_add_unit_test(cpu_ref_seq_geometry_test backends/cpu_ref/seq_geometry_test.cpp)
add_dependencies(cpu_ref_seq_geometry_test flyx-cpu_ref)
add_test(NAME cpu_ref_seq_geometry COMMAND cpu_ref_seq_geometry_test)
# HC READ and WRITE through the reference's prefill passes, against a forward computed in the test.
flyx_add_unit_test(cpu_ref_wide_residual_test backends/cpu_ref/wide_residual_test.cpp)
add_dependencies(cpu_ref_wide_residual_test flyx-cpu_ref)
add_test(NAME cpu_ref_wide_residual COMMAND cpu_ref_wide_residual_test)
flyx_add_unit_test(qwen4exp_e2e_test e2e/qwen4exp_test.cpp)
add_dependencies(qwen4exp_e2e_test flyx-cpu_ref)
add_test(NAME make_qwen4exp COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/e2e/make_qwen4exp.py ${qwen4exp_assets})
set_tests_properties(make_qwen4exp PROPERTIES FIXTURES_SETUP qwen4exp_models LABELS tiny)
add_test(NAME qwen4exp_cpu_ref COMMAND qwen4exp_e2e_test ${qwen4exp_assets})
set_tests_properties(qwen4exp_cpu_ref PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS golden)
# The tiny NemoChonk (Mistral 5) flavours in llama.cpp's GGUF layout (F32 with the MTP layer inside, BF16 and
# ggml-org's MXFP4 with an mtp-*.gguf beside, a Pixtral mmproj each) and their goldens from the float64 reference (the
# image's rows from transformers).
add_test(NAME make_nemochonk
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/e2e/make_nemochonk.py ${nemochonk_assets})
# Minutes of numpy on one core (more on a busy machine: TIMEOUT) where its stamp is not its inputs' digest: golden, as
# are the tests on its fixture, so that the quick preset never makes it.
set_tests_properties(make_nemochonk PROPERTIES FIXTURES_SETUP nemochonk_models LABELS golden TIMEOUT 3600)
# NemoChonk end to end: both flavours on every file set of the fixture against the float64 goldens; the reference
# backend here, CUDA's cases as their arguments say.
flyx_add_unit_test(nemochonk_e2e_test e2e/nemochonk_test.cpp)
add_dependencies(nemochonk_e2e_test flyx-cpu_ref)
# Each file set reads the same fixture and owns its sessions. Give the longer tests an early start on a fresh tree.
set(nemochonk_storage F32 BF16 MXFP4)
list(LENGTH nemochonk_storage nemochonk_set_count)
target_compile_definitions(nemochonk_e2e_test PRIVATE FLYX_TEST_NEMOCHONK_SETS=${nemochonk_set_count})
foreach(flavour IN ITEMS flash nano)
  foreach(storage IN LISTS nemochonk_storage)
    string(TOLOWER "nemochonk_cpu_ref_${flavour}_${storage}" test_name)
    add_test(NAME ${test_name} COMMAND nemochonk_e2e_test ${nemochonk_assets} cpu_ref ${flavour} ${storage})
    set_tests_properties(${test_name} PROPERTIES FIXTURES_REQUIRED nemochonk_models LABELS golden)
    if(flavour STREQUAL "flash")
      set_property(TEST ${test_name} PROPERTY COST 100)
    else()
      set_property(TEST ${test_name} PROPERTY COST 50)
    endif()
  endforeach()
endforeach()
# NemoChonk's model layer on the fixture: the blocks its arrays give, and the file-level refusals on its bad/ copies.
flyx_add_unit_test(nemochonk_open_test models/nemochonk_open_test.cpp)
add_test(NAME nemochonk_open COMMAND nemochonk_open_test ${nemochonk_assets})
set_tests_properties(nemochonk_open PROPERTIES FIXTURES_REQUIRED nemochonk_models LABELS golden)
# NemoChonk's tree and manifests on the fixture's file sets: every weight in one object, by its name (pure CPU).
flyx_add_unit_test(nemochonk_tree_test models/nemochonk_tree_test.cpp)
add_test(NAME nemochonk_tree COMMAND nemochonk_tree_test ${nemochonk_assets})
set_tests_properties(nemochonk_tree PROPERTIES FIXTURES_REQUIRED nemochonk_models LABELS golden)
# Qwen4's tree and manifests on the tiny files, by the tensors' names, and what the shared tree takes from it alone.
flyx_add_unit_test(qwen4exp_tree_test models/qwen4exp_tree_test.cpp)
add_test(NAME qwen4exp_tree COMMAND qwen4exp_tree_test ${qwen4exp_assets})
set_tests_properties(qwen4exp_tree PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
flyx_add_unit_test(cold_dot_test backends/cuda/cold_dot_test.cpp flyx_cuda_cold_cpu)
flyx_register_test(cold_expert_dot cold_dot_test)
# The cold dots' instruction-set kernels against their scalar bits on every set this CPU has (cold_simd.h).
flyx_add_unit_test(cold_simd_test backends/cuda/cold_simd_test.cpp flyx_cuda_cold_cpu NO_PCH)
flyx_register_test(cold_simd cold_simd_test)
# The cold experts' workers on bf16 rows: visits' sums against the round kernels' arithmetic, refusals, scratch, rates.
flyx_add_unit_test(hybrid_bf16_test backends/cuda/hybrid_bf16_test.cpp flyx_cuda_cold_cpu NO_PCH)
flyx_register_test(hybrid_bf16 hybrid_bf16_test)
# The hybrid workers' MXFP4 projections and gateless experts against the GPU round kernels' operations written out.
flyx_add_unit_test(cold_mxfp4_test backends/cuda/cold_mxfp4_test.cpp flyx_cuda_cold_cpu NO_PCH)
flyx_register_test(cold_mxfp4 cold_mxfp4_test)
# Q4_K 16-row panel SIMD kernels against float64 reference, scalar panel, and CUDA 32-stream oracle (q4k_panel.h).
flyx_add_unit_test(q4k_panel_simd_test backends/cuda/q4k_panel_simd_test.cpp flyx_cuda_cold_cpu NO_PCH)
flyx_register_test(q4k_panel_simd q4k_panel_simd_test)
# Dense Q4_K SwiGLU CPU MLP engine (0-ULP vs scalar 32-stream oracle, stacked & separate, R=1..16, calibration & cache).
flyx_add_unit_test(dense_cpu_mlp_test backends/cuda/dense_cpu_mlp_test.cpp flyx_cuda_cold_cpu NO_PCH)
flyx_register_test(dense_cpu_mlp dense_cpu_mlp_test)
# The tests of the CPU path that compute the reference bits themselves: their roundings as written, as in
# FLYX_COLD_Q8_SOURCES (GCC and Clang fuse a multiply and an add where the toolchain's default is x86-64-v3).
if(NOT MSVC)
  foreach(test cold_dot_test cold_simd_test hybrid_bf16_test cold_mxfp4_test q4k_panel_simd_test dense_cpu_mlp_test)
    target_compile_options(${test} PRIVATE -ffp-contract=off)
  endforeach()
endif()
flyx_add_unit_test(cpu_budget_test core/resources/cpu_budget_test.cpp)
flyx_register_test(cpu_budget cpu_budget_test)
flyx_add_unit_test(prefill_resources_test backends/cuda/prefill_resources_test.cpp Threads::Threads)
flyx_register_test(prefill_resources prefill_resources_test)
flyx_add_unit_test(core_ledger_test core/resources/core_ledger_test.cpp)
flyx_register_test(core_ledger core_ledger_test)
flyx_add_unit_test(commit_room_test backends/cuda/commit_room_test.cpp)
target_sources(commit_room_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/commit_room.cpp)
flyx_register_test(commit_room commit_room_test)
flyx_add_unit_test(map_room_test backends/cuda/map_room_test.cpp)
target_sources(map_room_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/map_room.cpp)
flyx_register_test(map_room map_room_test)
flyx_add_unit_test(ddr_envelope_test backends/cuda/ddr_envelope_test.cpp)
flyx_register_test(ddr_envelope ddr_envelope_test)
flyx_add_unit_test(tune_files_test bench/tune_files_test.cpp)
target_sources(tune_files_test PRIVATE ${CMAKE_SOURCE_DIR}/bench/microbench/tune_files.cpp)
flyx_register_test(tune_files tune_files_test ${ASSETS})
set_tests_properties(tune_files PROPERTIES FIXTURES_REQUIRED assets)
flyx_add_unit_test(scratch_cover_test bench/scratch_cover_test.cpp)
flyx_register_test(scratch_cover scratch_cover_test)
# llama.cpp's KL base file (bench/quality/llama_kld_base.h) on files the test writes in its layout: the header, the
# tokens, every record within half a code, one position's comparison, and the files refused rather than misread.
flyx_add_unit_test(llama_kld_base_test bench/quality/llama_kld_base_test.cpp)
target_sources(llama_kld_base_test PRIVATE ${CMAKE_SOURCE_DIR}/bench/quality/llama_kld_base.cpp)
flyx_register_test(llama_kld_base llama_kld_base_test)
flyx_add_unit_test(paged_group_offsets_test backends/cuda/paged_group_offsets_test.cpp)
flyx_register_test(paged_group_offsets paged_group_offsets_test)
flyx_add_unit_test(expert_destination_test backends/cuda/expert_destination_test.cpp)
flyx_register_test(expert_destination expert_destination_test)
flyx_add_unit_test(step_spans_test backends/cuda/regions/step_spans_test.cpp)
target_sources(step_spans_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/loader/weight_layout.cpp)
flyx_register_test(step_spans step_spans_test)
flyx_add_unit_test(step_preflight_test backends/cuda/runtime/paged/step_preflight_test.cpp)
flyx_register_test(step_preflight step_preflight_test)
# Single-source-of-truth CUDA prefill workspace layout exactness & step floors across all model families (pure CPU).
flyx_add_unit_test(prefill_workspace_layout_test backends/cuda/runtime/prefill_workspace_layout_test.cpp)
flyx_register_test(prefill_workspace_layout prefill_workspace_layout_test)
# What a round's attention reads of a cache with a low-bit copy: the sequence's own method and switch say, never what a
# plan bound, so a drafter's bytes that change the placement change no read (Gate 4) (pure CPU).
flyx_add_unit_test(strata_phase_test backends/cuda/runtime/strata_phase_test.cpp)
flyx_register_test(strata_phase strata_phase_test)
# Which sequences' state a plan's publish keeps, and the residency lock around it (pure CPU).
flyx_add_unit_test(kept_state_test backends/cuda/runtime/paged/kept_state_test.cpp)
flyx_register_test(kept_state kept_state_test)
# A visit's K/V plane objects against the cache a sequence sizes: slots per plane, ring exact (pure CPU, no CUDA).
flyx_add_unit_test(kv_plane_fit_test backends/cuda/runtime/paged/kv_plane_fit_test.cpp)
flyx_register_test(kv_plane_fit kv_plane_fit_test)
# ABI 113 paged_kv: which builds and which dry sizings take the slots, and each cache's home (pure CPU).
flyx_add_unit_test(kv_slot_policy_test backends/cuda/runtime/paged/kv_slot_policy_test.cpp)
flyx_register_test(kv_slot_policy kv_slot_policy_test)
# Which rows of a prompt pass a request embeds, captures or keeps a state at, against counts row by row (pure CPU).
flyx_add_unit_test(prompt_rows_test backends/cuda/runtime/prompt_rows_test.cpp)
flyx_register_test(prompt_rows prompt_rows_test)
# Where a paged K/V plane or ShortConv window range lives between passes, and where a restore writes it (pure CPU).
flyx_add_unit_test(paged_home_test backends/cuda/runtime/paged/paged_home_test.cpp)
flyx_register_test(paged_home paged_home_test)
# Which K/V layers of a session leave pinned host memory for pageable: against every choice of the spread (pure CPU).
flyx_add_unit_test(spill_split_test backends/cuda/runtime/spill_split_test.cpp)
flyx_register_test(spill_split spill_split_test)
# Where a paged weight's bytes are once a plan binds it: resident, host, the pool's high zone (a decode-only part a
# prefill leaves unread there, with no host copy), or refused as lost (pure CPU).
flyx_add_unit_test(weight_home_test backends/cuda/runtime/paged/weight_home_test.cpp)
flyx_register_test(weight_home weight_home_test)
# One span allocator for the pinned and pageable host pools over mock chunk backing: coalescing, budget-bounded
# growth, all-or-nothing batches, trim of empty top chunks, transient vs persistent spans (pure CPU, no CUDA).
flyx_add_unit_test(host_span_pool_test backends/cuda/runtime/paged/host_span_pool_test.cpp)
target_sources(host_span_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/paged/host_span_pool.cpp)
flyx_register_test(host_span_pool host_span_pool_test)
# A pass's eviction segments, their fences checked at translation, and a phase switch's in-place swaps as
# TransferEngine's online batches (pure CPU).
flyx_add_unit_test(evict_schedule_test backends/cuda/runtime/paged/evict_schedule_test.cpp Threads::Threads)
target_sources(evict_schedule_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/paged/transfer_engine.cpp)
flyx_register_test(evict_schedule evict_schedule_test)
# The runtime's span-overlap indexes against the scans they replace: tail preload, release/pull, validity (pure CPU).
flyx_add_unit_test(span_overlap_test backends/cuda/runtime/paged/span_overlap_test.cpp)
flyx_register_test(span_overlap span_overlap_test)
flyx_add_unit_test(arena_touches_test backends/cuda/runtime/paged/arena_touches_test.cpp)
target_sources(arena_touches_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/paged/arena_touches.cpp)
flyx_register_test(arena_touches arena_touches_test)
# The pinned memory of a plan's write-backs against a byte-by-byte model (pure CPU).
flyx_add_unit_test(host_write_backs_test backends/cuda/runtime/paged/host_write_backs_test.cpp)
flyx_register_test(host_write_backs host_write_backs_test)
# The page-locked memory a load opens on a thread of its own while it packs: its pieces, order, failures (pure CPU).
flyx_add_unit_test(pinned_opener_test backends/cuda/runtime/paged/pinned_opener_test.cpp Threads::Threads)
flyx_register_test(pinned_opener pinned_opener_test)
# The tail preload's chunks against critical pulls: link-rate chunk sizes, deadline order (pure CPU).
flyx_add_unit_test(restore_pacing_test backends/cuda/runtime/paged/restore_pacing_test.cpp)
flyx_register_test(restore_pacing restore_pacing_test)
# Flat key and table-id membership sets for per-plan object work against std::unordered_set (pure CPU).
flyx_add_unit_test(flat_key_set_test backends/cuda/runtime/paged/flat_key_set_test.cpp)
flyx_register_test(flat_key_set flat_key_set_test)
# A pass's copies as one fence program: 10,000+ random passes against a brute-force hazard oracle, cycle injection, the
# executor's fences; then TransferEngine's online batches, single copies and background lane on a jittered model of the
# device's streams (pure CPU, no CUDA).
flyx_add_unit_test(fence_program_test backends/cuda/runtime/paged/fence_program_test.cpp Threads::Threads)
target_sources(fence_program_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/paged/fence_program.cpp
               ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/paged/step_fences.cpp
               ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/paged/transfer_engine.cpp)
flyx_register_test(fence_program fence_program_test)
flyx_add_unit_test(sums_test ops/sums_test.cpp)
flyx_add_unit_test(gguf_models_test models/gguf_test.cpp)
flyx_add_unit_test(dflash2_models_test models/drafters/dflash2_test.cpp)
# Block drafters' published configs as the engine reads them, and what it refuses of one.
flyx_add_unit_test(drafter_configs_test models/drafters/directory_test.cpp)
flyx_register_test(drafter_configs drafter_configs_test)
flyx_add_unit_test(drafter_stop_test models/drafter_stop_test.cpp)
flyx_add_unit_test(llama_models_test models/llama/llama_test.cpp NO_PCH)
flyx_add_unit_test(adapter_test models/adapter_test.cpp)
flyx_add_unit_test(mistral_image_test models/vision/mistral_image_test.cpp)
flyx_add_unit_test(pixtral_models_test models/vision/pixtral_test.cpp)
flyx_add_unit_test(gguf_e2e_test e2e/gguf_test.cpp)
flyx_add_unit_test(activations_e2e_test e2e/activations_test.cpp)
add_dependencies(activations_e2e_test flyx-cpu_ref)
flyx_add_unit_test(logprobs_score_test e2e/logprobs_score_test.cpp)
add_dependencies(logprobs_score_test flyx-cpu_ref)
flyx_add_unit_test(vision_test e2e/vision_test.cpp)
add_dependencies(vision_test flyx-cpu_ref)
if(TARGET flyx-cuda)
  add_dependencies(vision_test flyx-cuda)
endif()
flyx_add_unit_test(pixtral_vision_test e2e/pixtral_vision_test.cpp)
add_dependencies(pixtral_vision_test flyx-cpu_ref)
if(TARGET flyx-cuda)
  add_dependencies(pixtral_vision_test flyx-cuda)
endif()
flyx_add_unit_test(inkling2_test e2e/inkling2_test.cpp)
if(MSVC)
  target_link_options(inkling2_test PRIVATE /STACK:8388608)
endif()
flyx_add_unit_test(strata_copy_bytes_test e2e/strata_copy_bytes_test.cpp)  # strata_copy_bytes_cuda: the GPU's tests
add_dependencies(inkling2_test flyx-cpu_ref)
# Each run writes the models it reads: a directory of its own, so the two can run at once (ctest -j).
flyx_register_test(inkling2_cpu_ref inkling2_test ${inkling2_assets}/cpu_ref cpu_ref)
set_tests_properties(inkling2_cpu_ref PROPERTIES FIXTURES_SETUP inkling2_models)
flyx_add_py_test(inkling2_vision_reference ${CMAKE_CURRENT_SOURCE_DIR}/e2e/inkling2_vision.py
                 ARGS ${inkling2_assets}/cpu_ref FIXTURES inkling2_models)

flyx_add_unit_test(sampling_defaults_test apps/common/sampling_defaults_test.cpp flyx_app_support)
flyx_register_test(sampling_defaults sampling_defaults_test)

flyx_add_unit_test(numbers_test apps/common/numbers_test.cpp flyx_app_support)
flyx_add_unit_test(model_source_test apps/common/model_source_test.cpp flyx_app_support)
flyx_add_unit_test(known_drafters_test apps/common/known_drafters_test.cpp flyx_app_support)
flyx_add_unit_test(pick_tier_test apps/common/pick_tier_test.cpp flyx_app_support)
flyx_add_unit_test(drafter_speeds_test apps/flyx-server/drafter_speeds_test.cpp flyx_app_support)
flyx_add_unit_test(hub_search_test apps/flyx-server/hub_search_test.cpp flyx_app_support)
add_executable(strata_snapshot_test backends/cuda/strata_snapshot_test.cpp)
target_include_directories(strata_snapshot_test PRIVATE ${CMAKE_SOURCE_DIR})
add_executable(draft_ring_test backends/cuda/draft_ring_test.cpp)
target_include_directories(draft_ring_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
add_executable(window_ring_test backends/cuda/window_ring_test.cpp)
target_include_directories(window_ring_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
add_executable(moe_pairs16_test backends/cuda/moe_pairs16_test.cpp)
target_include_directories(moe_pairs16_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
add_executable(copy_calendar_test backends/cuda/copy_calendar_test.cpp)
target_include_directories(copy_calendar_test PRIVATE ${CMAKE_SOURCE_DIR})
flyx_add_unit_test(working_set_test backends/cuda/working_set_test.cpp Threads::Threads)
flyx_add_unit_test(file_reads_test backends/cuda/file_reads_test.cpp)
target_sources(working_set_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/working_set.cpp)
add_executable(gemm_q8_tma_probe_test backends/cuda/gemm_q8_tma_probe_test.cpp)
target_include_directories(gemm_q8_tma_probe_test PRIVATE ${CMAKE_SOURCE_DIR})
add_executable(response_store_test apps/flyx-server/response_store_test.cpp)
target_include_directories(response_store_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(response_store_test PRIVATE Threads::Threads)
flyx_add_unit_test(request_log_test apps/flyx-server/request_log_test.cpp flyx_app_support)
flyx_add_unit_test(agent_launch_test apps/flyx-server/agent_launch_test.cpp flyx_app_support)
flyx_add_unit_test(ui_launch_test apps/flyx-server/ui_launch_test.cpp flyx_app_support)
flyx_add_unit_test(gpu_apps_test apps/flyx-server/gpu_apps_test.cpp flyx_app_support)
flyx_add_unit_test(http_util_test apps/flyx-server/http_util_test.cpp flyx_app_support)

add_library(flyx-test-host-kv SHARED core/session/backend_adapter.cpp)
target_include_directories(flyx-test-host-kv PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_target_properties(flyx-test-host-kv PROPERTIES PREFIX "lib")
add_library(flyx-test-fault MODULE apps/flyx-server/fault_backend.cpp)
target_include_directories(flyx-test-fault PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_target_properties(flyx-test-fault PROPERTIES PREFIX "lib")
if(NOT WIN32)
  target_link_libraries(flyx-test-fault PRIVATE ${CMAKE_DL_LIBS})
endif()
add_dependencies(flyx-test-fault flyx-cpu_ref)
flyx_add_unit_test(backend_errors_test core/exec/backend_errors_test.cpp flyx-test-host-kv)
flyx_register_test(backend_errors backend_errors_test)
set_tests_properties(backend_errors PROPERTIES TIMEOUT 30)
flyx_add_unit_test(ple_recovery_test core/session/ple_recovery_test.cpp flyx-test-host-kv)
add_dependencies(ple_recovery_test flyx-cpu_ref)
add_test(NAME ple_recovery_cpu COMMAND ple_recovery_test ${qwen4exp_assets}/qwen4exp_parent.gguf cpu_ref)
set_tests_properties(ple_recovery_cpu PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS golden)
# Input preparation (core/exec/input_prep.h): what prefetch_inputs is asked and when, on the tiny Qwen 4 VLM (cpu_ref,
# its calls recorded): the encoder's weights before an image's decode, each prefill pass's token tables before its
# publish, for text and image prompts alike.
flyx_add_unit_test(input_prep_test core/exec/input_prep_test.cpp)
add_dependencies(input_prep_test flyx-cpu_ref)
add_test(NAME input_prep COMMAND input_prep_test ${qwen4exp_assets})
set_tests_properties(input_prep PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
flyx_add_unit_test(session_budget_test core/session/budget_test.cpp flyx-test-host-kv)
add_dependencies(session_budget_test flyx-cpu_ref)
flyx_add_unit_test(generation_test core/exec/generation_test.cpp flyx-test-host-kv)
add_dependencies(generation_test flyx-cpu_ref)
flyx_add_unit_test(elastic_load_test core/exec/elastic_load_test.cpp flyx-test-host-kv)
add_dependencies(elastic_load_test flyx-cpu_ref)
flyx_add_unit_test(speed_copies_test core/exec/speed_copies_test.cpp flyx-test-host-kv)
add_dependencies(speed_copies_test flyx-cpu_ref)
flyx_add_unit_test(plans_test core/plan/plans_test.cpp)
flyx_add_unit_test(scheduler_test core/exec/scheduler_test.cpp flyx-test-host-kv)
# The backend ABI calls of tiny scenarios, recorded through libflyx-test-host-kv (tests/common/abi_recorder.h).
flyx_add_unit_test(abi_trace_test core/exec/abi_trace_test.cpp flyx-test-host-kv)
add_dependencies(abi_trace_test flyx-cpu_ref)
# A model switch in flyx serve's host: the server's model host and model sources over the tiny model.
flyx_add_unit_test(model_host_test apps/flyx-server/model_host_test.cpp flyx-test-host-kv flyx_app_support)
add_dependencies(model_host_test flyx-cpu_ref)

add_executable(capi_test core/exec/capi_test.cpp ${CMAKE_SOURCE_DIR}/core/exec/capi.cpp)
target_compile_definitions(capi_test PRIVATE FLYX_BUILDING)
target_link_libraries(capi_test PRIVATE flyx_core)

# Tiny random model (BF16 and an NVFP4 copy) + golden outputs from the Python
# reference (needs torch, transformers, tokenizers, safetensors).
flyx_add_py_test(fixture_cache ${CMAKE_CURRENT_SOURCE_DIR}/common/fixture_cache_test.py TIMEOUT 60)
add_test(NAME make_assets
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/e2e/make_tiny.py ${ASSETS})
set_tests_properties(make_assets PROPERTIES FIXTURES_SETUP assets)
# The tiny models again as GGUF files, and random blocks of every GGML block
# type with what the gguf package (a test dependency) decodes them to.
add_test(NAME make_gguf_assets
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/core/modelfile/make_gguf.py ${ASSETS})
set_tests_properties(make_gguf_assets PROPERTIES FIXTURES_REQUIRED assets FIXTURES_SETUP gguf_assets)
set(FLYX_FIXTURE_SHARE "" CACHE PATH "Existing trusted directory for sharing test fixtures across hosts")
if(FLYX_FIXTURE_SHARE)
  set_property(TEST make_assets make_gguf_assets make_nemochonk make_qwen4exp APPEND PROPERTY
               ENVIRONMENT "FLYX_FIXTURE_SHARE=${FLYX_FIXTURE_SHARE}")
endif()

add_test(NAME gguf_reader COMMAND gguf_test ${ASSETS})
# A .flyx file packed from a GGUF (flyx pack) reads as its GGUF and the files beside it: every block type, a split
# file, the MTP layer and drafters of their own; what the writer and the reader refuse.
add_test(NAME flyx_pack COMMAND flyx_pack_test ${ASSETS})
add_test(NAME ggml_blocks COMMAND ggml_test ${ASSETS})
add_test(NAME gguf_models COMMAND gguf_models_test ${ASSETS})
# The DFlash2 drafter the architectures share (models/drafters/): its config checked before a tensor is bound, the
# dense targets that take one from llama.cpp's GGUF layout, and what is refused of a drafter file.
add_test(NAME dflash2_models COMMAND dflash2_models_test ${ASSETS})
# Qwen2's pre-tokenizer split (the published Qwen3 checkpoints), from GGUF vocabularies, against tokenizers.
add_test(NAME gguf_qwen2_nfc COMMAND tokenizer_test ${ASSETS}/qwen2_nfc.gguf ${ASSETS}/qwen2_nfc.json)
add_test(NAME gguf_qwen2_none COMMAND tokenizer_test ${ASSETS}/qwen2_none.gguf ${ASSETS}/qwen2_none.json)
# Gemma 4's kind of tokenizer (SentencePiece's BPE, tokenizer.ggml.model gemma4), against tokenizers; and the same
# from its tokenizer.json through python/convert (tokenizer_export) in a .flyx file.
add_test(NAME gguf_gemma4_tok COMMAND tokenizer_test ${ASSETS}/gemma4_tok.gguf ${ASSETS}/gemma4_tok.json)
add_test(NAME flyx_gemma4_tok COMMAND tokenizer_test ${ASSETS}/gemma4_tok.flyx ${ASSETS}/gemma4_tok.json)
# Mistral's Tekken kind (tiktoken's BPE, tokenizer.ggml.pre tekken-num3, <s> before a raw prompt), against tiktoken.
add_test(NAME gguf_tekken_tok COMMAND tokenizer_test ${ASSETS}/tekken_tok.gguf ${ASSETS}/tekken_tok.json)
# The tiny models from their GGUF files: the golden outputs, drafting, sampling, reuse.
add_test(NAME gguf_cpu_ref COMMAND gguf_e2e_test ${ASSETS} cpu_ref)
add_test(NAME activations_cpu_ref COMMAND activations_e2e_test ${ASSETS} cpu_ref)
set_tests_properties(activations_cpu_ref PROPERTIES FIXTURES_REQUIRED "assets;gguf_assets" LABELS golden)
add_test(NAME logprobs_score_cpu_ref COMMAND logprobs_score_test ${ASSETS} cpu_ref)
set_tests_properties(logprobs_score_cpu_ref PROPERTIES FIXTURES_REQUIRED "assets;gguf_assets" LABELS golden)
add_test(NAME score_unit COMMAND score_unit_test ${ASSETS}/tiny.flyx ${ASSETS}/tiny_llama.flyx)
set_tests_properties(score_unit PROPERTIES FIXTURES_REQUIRED assets)
# The tiny Nemotron-H (Mamba-2, attention and gateless experts) against transformers, lookup's rounds, sessions.
add_test(NAME gguf_nemotron_h_cpu_ref COMMAND gguf_e2e_test ${ASSETS} cpu_ref nemotron-h)
flyx_add_golden_test(golden_cpu_ref_qwen3_gguf ARGS cpu_ref qwen3 ${ASSETS}/tiny_qwen3_gguf.gguf FIXTURES gguf_assets)
# The tiny Qwen3.5 of GGUF (each head's gate rows after its q rows, value heads tiled) with a PEFT LoRA adapter in
# Hugging Face's layout beside it (--lora), against transformers with it merged.
flyx_add_golden_test(golden_cpu_ref_qwen35_gguf_lora ARGS cpu_ref qwen35_lora ${ASSETS}/tiny_gguf.gguf
                     ${ASSETS}/peft_qwen35 FIXTURES gguf_assets)
# An adapter on its head alone (rank 1), which is the embedding table: the logits change, the embeddings do not.
flyx_add_golden_test(golden_cpu_ref_qwen35_gguf_head_lora ARGS cpu_ref qwen35_head_lora ${ASSETS}/tiny_gguf.gguf
                     ${ASSETS}/peft_qwen35_head FIXTURES gguf_assets)
# The same GGUF file with a PEFT LoRA adapter beside it (--lora), against transformers with it merged.
flyx_add_golden_test(golden_cpu_ref_qwen3_gguf_lora ARGS cpu_ref qwen3_lora ${ASSETS}/tiny_qwen3_gguf.gguf
                     ${ASSETS}/peft_qwen3 FIXTURES gguf_assets)
set_tests_properties(gguf_reader flyx_pack ggml_blocks gguf_models dflash2_models gguf_qwen2_nfc gguf_qwen2_none
                     gguf_gemma4_tok flyx_gemma4_tok gguf_tekken_tok gguf_cpu_ref gguf_nemotron_h_cpu_ref
                     PROPERTIES FIXTURES_REQUIRED gguf_assets)

flyx_add_py_test(dspine_reference ${CMAKE_SOURCE_DIR}/tests/python/reference/dspine_test.py ARGS ${ASSETS} FIXTURES assets)
flyx_add_py_test(eagle4_reference ${CMAKE_SOURCE_DIR}/tests/python/reference/eagle4_test.py ARGS ${ASSETS} FIXTURES assets)
flyx_add_py_test(draft_reference ${CMAKE_SOURCE_DIR}/tests/python/reference/draft_test.py ARGS ${ASSETS} FIXTURES assets)
flyx_add_py_test(reference_vs_transformers ${CMAKE_SOURCE_DIR}/tests/python/reference/check_vs_hf.py
                 ARGS ${ASSETS}/hf_target ${ASSETS}/tiny.flyx FIXTURES assets)
# NemoChonk's float64 reference against itself: the GDP's delta rules as one product, prompts cut anywhere, the MTP's
# recursion, greedy with MTP drafts as plain (no model file).
flyx_add_py_test(nemochonk_reference ${CMAKE_SOURCE_DIR}/tests/python/reference/nemochonk_test.py)
add_test(NAME tokenizer COMMAND tokenizer_test ${ASSETS}/tiny.flyx ${ASSETS}/tokenizer_cases.json)
# MiniCPM5's pre-tokenizer (numbers in groups of three first), on the tiny Llama's tokenizer, against tokenizers.
add_test(NAME tokenizer_minicpm5
         COMMAND tokenizer_test ${ASSETS}/tiny_llama.flyx ${ASSETS}/tokenizer_cases_minicpm5.json)
add_test(NAME relative_backend_dir COMMAND flyx-cli run ${ASSETS}/tiny.flyx --backend cpu_ref -p hello -n 1)
set_tests_properties(relative_backend_dir PROPERTIES WORKING_DIRECTORY "$<TARGET_FILE_DIR:flyx-cli>"
                     ENVIRONMENT "FLYX_BACKEND_DIR=." FIXTURES_REQUIRED assets)

flyx_add_py_test(cli_utf8_paths ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-cli/utf8_paths.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets)
flyx_add_py_test(kv_method_flags ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-cli/kv_method.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets)
flyx_add_py_test(cli_solve_plan ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-cli/solve_plan_test.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets)
flyx_add_py_test(cli_usage ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-cli/usage.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets)
flyx_add_py_test(cli_monitor_frame ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-cli/monitor_frame.py
                 ARGS $<TARGET_FILE:flyx-cli> TIMEOUT 120)
flyx_add_py_test(cli_pack ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-cli/pack_cli.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS} FIXTURES gguf_assets)
flyx_add_py_test(server_ephemeral_port ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/ephemeral_port.py
                 ARGS $<TARGET_FILE:flyx-cli> TIMEOUT 45)
flyx_add_py_test(remembered_model ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/remembered_model.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets)
flyx_add_py_test(server_load_options ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/load_options.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(server_lan_access ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/lan_access.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets)
flyx_add_py_test(lora_load ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/lora_load.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny_qwen3_gguf.gguf ${ASSETS}/peft_qwen3 FIXTURES gguf_assets
                 TIMEOUT 120)
flyx_add_py_test(activations_http ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/activations_http.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS} FIXTURES "assets;gguf_assets" TIMEOUT 120)
flyx_add_py_test(logprobs_score_http ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/logprobs_score_http.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS} FIXTURES "assets;gguf_assets" TIMEOUT 180)
flyx_add_py_test(shard_load ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/shard_load.py
                 ARGS $<TARGET_FILE:flyx-cli> ${qwen4exp_assets} FIXTURES qwen4exp_models
                 TIMEOUT 120)
flyx_add_py_test(server_image_usage ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/image_usage.py
                 ARGS $<TARGET_FILE:flyx-cli> ${qwen4exp_assets} FIXTURES qwen4exp_models
                 TIMEOUT 120)
flyx_add_py_test(queued_request_ttft ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/queued_request_ttft.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(streaming_tool_calls ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/streaming_tool_calls.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(api_compat ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/api_compat.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(server_exit_on_device_failure ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/exit_on_device_failure.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(server_hardening ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/hardening.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 120)
flyx_add_py_test(queued_request_log ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/queued_request_log.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(stream_cancel_log ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/stream_cancel_log.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(server_ignore_eos ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/ignore_eos.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(client_conversations ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/client_conversations.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(codex_threads ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/codex_threads.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(session_affinity ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/session_affinity.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(server_documents ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/documents.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 120)
flyx_add_py_test(model_timestamps ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/model_timestamps.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx ${ASSETS}/tiny_draft.flyx ${ASSETS}/tiny_dflash.flyx
                 FIXTURES assets)

add_test(NAME chat COMMAND chat_test ${ASSETS}/tiny.flyx ${ASSETS}/chat_cases.json
                                     ${CMAKE_SOURCE_DIR}/tests/core/render/templates ${ASSETS}/gemma4_tok.gguf
                                     ${ASSETS}/tekken_tok.gguf)
# The tokenizer's BPE against the rule a pass per merge, and the .flyx reader on wrong files: on files the tests
# write themselves (no model, no Python).
add_test(NAME bpe_merges COMMAND merge_test ${CMAKE_BINARY_DIR})
add_test(NAME flyx_reader COMMAND flyx_format_test ${CMAKE_BINARY_DIR})
# Models named as the Hugging Face Hub names them: fetching from a fake Hub on this machine.
add_test(NAME hub COMMAND hub_test)
set_tests_properties(hub PROPERTIES SKIP_RETURN_CODE 77)
flyx_add_py_test(hub_concurrent ${CMAKE_CURRENT_SOURCE_DIR}/core/hub/check_concurrent_fetch.py
                 ARGS $<TARGET_FILE:hub_test> SKIP_RETURN_CODE 77 TIMEOUT 90)
# Every tiny block drafter from its authors' directory, from python/convert's files of it, alone and with its model, and
# as the engine describes it: one drafter.
add_test(NAME drafter_dir COMMAND drafter_dir_test ${ASSETS})
set_tests_properties(drafter_dir PROPERTIES FIXTURES_REQUIRED gguf_assets)
add_test(NAME module_pattern COMMAND module_pattern_test)
add_test(NAME peft_dir COMMAND peft_dir_test)

# Numbers on the command line: all of the text a number, inside what the option takes.
add_test(NAME flag_numbers COMMAND numbers_test)
# The DSpark drafter published beside a model, taken by default: beside a GGUF on disk, and in its repository (a
# Hugging Face cache read offline).
flyx_register_test(model_source model_source_test ${inkling2_assets}/cpu_ref)
set_tests_properties(model_source PROPERTIES FIXTURES_REQUIRED inkling2_models)
flyx_add_py_test(auto_dspark_fetch ${CMAKE_CURRENT_SOURCE_DIR}/apps/common/auto_dspark_fetch.py
                 ARGS $<TARGET_FILE:flyx-cli> ${inkling2_assets}/cpu_ref FIXTURES inkling2_models
                 SKIP_RETURN_CODE 77 TIMEOUT 90)
add_test(NAME known_drafters COMMAND known_drafters_test)
set_tests_properties(known_drafters PROPERTIES ENVIRONMENT "HF_HUB_OFFLINE=1")  # no network
# A repository's flyx-tiers.json choosing its .flyx tier for a card, a display on it or none, and the host's RAM.
add_test(NAME pick_tier COMMAND pick_tier_test)
add_test(NAME drafter_speeds COMMAND drafter_speeds_test)
# GET /v1/hub/search's pages for a query: GGUF repositories and safetensors drafters paged together (a stand-in Hub).
add_test(NAME hub_search COMMAND hub_search_test)
add_test(NAME chat_replies COMMAND tags_test)
add_test(NAME chat_harmony COMMAND harmony_format_test)
# Muse Glimmer's replies read back: messages to self, commentary, user and tools; atem calls typed by their schemas.
add_test(NAME chat_muse_glimmer COMMAND muse_glimmer_format_test)
# Gemma 4's replies read back, and the chat of its own template: its thinking marks, its reply tokens and grammar.
add_test(NAME chat_gemma4 COMMAND gemma4_format_test ${CMAKE_SOURCE_DIR}/tests/core/render/templates/gemma4.jinja)
# Mistral's (NemoChonk's) replies read back at every split of their text, and the chat of a template in its prompt's
# shape: its thinking marks, its reply tokens and grammar, thinking off as its least effort.
add_test(NAME chat_mistral COMMAND mistral_format_test)
# Qwen3.5's own renderer against the Jinja engine on generated conversations, and its calls read back.
add_test(NAME chat_qwen35 COMMAND qwen35_format_test ${ASSETS}/tiny.flyx
                                  ${CMAKE_SOURCE_DIR}/tests/core/render/templates/qwen3.5.jinja)
# Reply grammars (tool_choice, response_format) in both call languages, in Gemma 4's and in Mistral's, on the tiny
# model's tokenizer; Mistral's marks also as the control tokens of the Tekken fixture.
add_test(NAME reply_grammars COMMAND grammar_test ${ASSETS}/tiny.flyx ${ASSETS}/tekken_tok.gguf)
flyx_register_test(xgrammar_local_changes xgrammar_local_changes_test)
flyx_register_test(jinja_local_changes jinja_local_changes_test)
add_test(NAME telemetry COMMAND telemetry_test)
add_test(NAME cgroup_memory COMMAND cgroup_memory_test)
add_test(NAME disk_bytes COMMAND disk_bytes_test)
add_test(NAME snapshot_store COMMAND snapshot_store_test)
add_test(NAME strata_snapshot COMMAND strata_snapshot_test)
flyx_register_test(draft_ring draft_ring_test)
flyx_register_test(window_ring window_ring_test)
flyx_register_test(moe_pairs16 moe_pairs16_test)
flyx_register_test(copy_calendar copy_calendar_test)
flyx_register_test(working_set working_set_test)
flyx_register_test(file_reads file_reads_test)
flyx_register_test(gemm_q8_tma_probe gemm_q8_tma_probe_test)
add_test(NAME parked_edit COMMAND parked_edit_test ${ASSETS}/tiny.flyx)
set_tests_properties(parked_edit PROPERTIES FIXTURES_REQUIRED assets)
add_test(NAME divergence_checkpoint COMMAND divergence_checkpoint_test ${ASSETS}/tiny.flyx)
set_tests_properties(divergence_checkpoint PROPERTIES FIXTURES_REQUIRED assets)
add_test(NAME positional_rewind COMMAND positional_rewind_test ${ASSETS}/tiny_qwen3.flyx)
set_tests_properties(positional_rewind PROPERTIES FIXTURES_REQUIRED assets)
add_test(NAME response_store COMMAND response_store_test)
add_test(NAME request_log COMMAND request_log_test)
add_test(NAME agent_launch COMMAND agent_launch_test)
add_test(NAME ui_launch COMMAND ui_launch_test)
add_test(NAME gpu_apps COMMAND gpu_apps_test)
add_test(NAME http_util COMMAND http_util_test)
# Which round next: the drafter's widths by acceptance, lookup rounds, the rest after a poor one (no model).
add_test(NAME round_chooser COMMAND chooser_test)
# A long prompt's lookup index that host memory refuses: no lookup rounds, nothing thrown to the scheduler (no model).
add_test(NAME lookup_memory COMMAND lookup_memory_test)
# Round costs timed at load: a round counted timed only where every read of its launches succeeded, the scratch
# sequence's layout and the calibration bindings (no model).
add_test(NAME round_calibration COMMAND calibrate_test)
# Round costs learned from the rounds read, and the controller choosing by them at the context (no model).
add_test(NAME round_costs_learned COMMAND round_costs_test)
# A drafter's stopping policy: live round costs in, what it learned kept, a round's real time its throughput (no model).
add_test(NAME confidence_stopper COMMAND confidence_test)
# A drafter's trees' per-depth Platt calibration: from the identity, what verified rounds teach each depth (no model).
add_test(NAME tree_calibration COMMAND tree_calibration_test)
# How each drafter kind's adaptive rounds stop and their checkpoints, a block drafter's from 0 (no model file).
add_test(NAME drafter_stop COMMAND drafter_stop_test)
# A decode round's price over the decode placement, the planner's physics: routed experts by their heat, cold experts
# on the CPU beside the GPU's, a native indexer's sparse K/V (no model, no GPU).
add_test(NAME decode_round_cost COMMAND decode_round_cost_test)
# When decoding leaves its decode layout for another: once the time lost against it pays for the move, which may wait
# for a reply's first output; the sessions decoding together that layouts are priced for (no model, no GPU).
add_test(NAME layout_rental COMMAND layout_rental_test)
# A reply's thinking counted, and closed by the format's marker once the budget is spent (no model).
add_test(NAME thinking_budget COMMAND thinking_budget_test)
# An image's token budget by its detail, the context and the model's own most; the adapters within it (no model).
add_test(NAME image_budget COMMAND image_budget_test)
# The memory budget: a context the caller did not ask for shrinks to what fits (no model, no GPU).
add_test(NAME memory_budget COMMAND budget_test)
# The unified prefill pass list (positions, cuts, limits, first-pass bind once, epoch recompute; pure CPU, no CUDA).
add_test(NAME prefill_passes COMMAND prefill_passes_test)
# The checkpoints a prompt's passes take, whole tables (cuts, anchors, round tails, images; no model, no CUDA).
add_test(NAME prefill_checkpoints COMMAND prefill_checkpoints_test)
# Prefill candidate pricing over a work's real passes (fenced peaks, summed flows, one move-in; pure CPU, no CUDA).
add_test(NAME prefill_pricing COMMAND prefill_pricing_test)
add_test(NAME unified_prefill_pricing COMMAND unified_prefill_pricing_test)
# The residency solver comparing candidates by their quotes over every pass (fence flips, one move-in, refused callbacks; pure CPU).
add_test(NAME residency_pricing COMMAND residency_pricing_test)
add_test(NAME resource_walk COMMAND resource_walk_test)
add_test(NAME piece_runs COMMAND piece_runs_test)
# The planner CPU fast paths: host-tier splits and active-state bytes against the code they replace, walk/price/projection
# against a recorded digest over random manifests, UnifiedPlanner::plan at MoE scale (40 layers x 256 experts) timed (pure CPU).
add_test(NAME unified_planner COMMAND unified_planner_test)
# The planner's run-time choices: layouts weighed at a lone home and when a move is made, rounds in flight and
# the round before a reply's first output, conversations at rest parked, what the load's replies are taken to be (pure
# CPU).
add_test(NAME unified_planner_choices COMMAND unified_planner_choices_test)
# The batches of several sessions' rounds, the host's turn and the host's steps beside the rounds in flight, against the
# rules written out (no model).
add_test(NAME unified_planner_batches COMMAND unified_planner_batches_test)
# The decode placement search: a manifest's movable weights indexed, the index cache, the chosen sets against every subset
# of small manifests, pageable weights, timed at MoE scale (40 layers x 256 experts; pure CPU).
add_test(NAME decode_placement COMMAND decode_placement_test)
# The decode layout's stages (core/plan/decode_layout.h), each on a small synthetic model (pure CPU).
add_test(NAME decode_layout COMMAND decode_layout_test)
# A prompt plan's stages (core/plan/prefill_layout.h), likewise (pure CPU).
add_test(NAME prefill_layout COMMAND prefill_layout_test)
# The object key containers against the standard ones: changes, copies that share, order-free hashes (pure CPU).
add_test(NAME key_set COMMAND key_set_test)
# The decode phase pool's reverse-layer watermark layout, dual-copy tags, clobber list and in-place promotions (pure CPU).
add_test(NAME pool_layout COMMAND pool_layout_test)
add_test(NAME hand_plan COMMAND hand_plan_test ${CMAKE_SOURCE_DIR}/tools/plans)
# A prompt pass on the bound decode layout over pageable expert groups: the routed ones staged, or the prompt's own
# layout, priced (plan::price_bound_pass_stage).
add_test(NAME bound_pass_stage COMMAND bound_pass_stage_test)
add_test(NAME residency_solver COMMAND residency_solver_test ${CMAKE_SOURCE_DIR}/tools/plans)
add_test(NAME transfer_lanes COMMAND transfer_lanes_test)
add_test(NAME tier_demotion COMMAND tier_demotion_test)
add_test(NAME residency_identity COMMAND residency_identity_test)
add_test(NAME step_position_pricing COMMAND step_position_pricing_test)
add_test(NAME stream_arena COMMAND stream_arena_test)
add_test(NAME arena_packer COMMAND arena_packer_test)
add_test(NAME inkling2_manifest COMMAND inkling2_manifest_test)
add_test(NAME decoder_tree COMMAND decoder_tree_test)
add_test(NAME model_tree COMMAND model_tree_test ${CMAKE_SOURCE_DIR}/tools/plans)
add_test(NAME step_position COMMAND step_position_test)
# What architectures share to build their descriptions, on tables made in the test (no file).
add_test(NAME shared_blocks COMMAND shared_blocks_test)
add_test(NAME cold_layer_caps COMMAND cold_layer_caps_test)
# The measured share of experts a prompt pass touches, and the prompt manifests billed at it (pure CPU).
add_test(NAME prompt_touch COMMAND prompt_touch_test)
# A tied head's whole-table read keeps the embedding's table on the card in the decode layout (pure CPU).
add_test(NAME tied_head_decode COMMAND tied_head_decode_test)
add_test(NAME unified_execution_loop COMMAND unified_execution_loop_test)
# PlanAllocator bound-state facts, compile keys, failure classes and the single snapshot producer (pure CPU, no CUDA).
add_test(NAME plan_allocator_facts COMMAND plan_allocator_facts_test)
# The initial-load binding sequence: live-budget check of the load prefill, rejected fallbacks, backend_unknown stops (pure CPU, no CUDA).
add_test(NAME load_bind_budget COMMAND load_bind_budget_test)
# prepare_step binds a prompt's real first pass once; split refusals, epoch recompute (pure CPU, no CUDA).
add_test(NAME prefill_pass_bind COMMAND prefill_pass_bind_test)
# The load's manifests: a tree's required prefill/decode refused or empty fails with its reason, layer-by-layer is
# optional, a one-row round without a drafter, the wide round kept (pure CPU, no CUDA).
add_test(NAME load_manifests COMMAND load_manifests_test)
add_test(NAME step_workspaces COMMAND step_workspaces_test)
add_test(NAME load_placement COMMAND load_placement_test)
add_test(NAME unified_load COMMAND unified_load_test ${ASSETS}/tiny.flyx ${ASSETS}/tiny_qwen3.flyx)
set_tests_properties(unified_load PROPERTIES FIXTURES_REQUIRED assets)
add_test(NAME decode_cadence COMMAND decode_cadence_test)
add_test(NAME device_clock COMMAND device_clock_test)
# Observe actual backend publications and reject a failed transition without retry.
add_test(NAME new_planner_replace COMMAND new_planner_replace_test ${ASSETS}/tiny.flyx)
set_tests_properties(new_planner_replace PROPERTIES FIXTURES_REQUIRED assets)
# Fresh-session prefill preview.
add_test(NAME prefill_preview COMMAND prefill_preview_test ${ASSETS}/tiny.flyx)
set_tests_properties(prefill_preview PROPERTIES FIXTURES_REQUIRED assets)
# The model library's fit for a file not yet fetched: Qwen4-35B-A3B's real split files (its n-gram table found by its
# file's header, kept in host memory or mapped from the disk; the weights past the GPU in host memory) on 16 GB cards
# with 32 and 64 GB of RAM (no model, no GPU).
add_test(NAME file_fit COMMAND file_fit_test)
# --auto's choice of a load's K/V format and draft trees from what each setup would do on a machine (no model, no GPU).
add_test(NAME auto_config COMMAND auto_config_test)
# The round plans: plain decoding's, lookup's and a drafter's where the backend runs them.
add_test(NAME round_plans COMMAND plans_test)
# A reply's text: characters shown whole, stop strings, which tokens count as shown (the tiny model's tokenizer).
add_test(NAME reply_text COMMAND reply_text_test ${ASSETS}/tiny.flyx)
# The request pipeline every entry point shares, on the tiny model (float64 backend) with Qwen3.5's template; a raw
# prompt on the tiny Llama, whose tokenizer puts <s> before a text (MiniCPM5's post-processor); a thinking budget's
# markers on the tiny gpt-oss's tokenizer (harmony's control tokens), and where its replies end: the file's stop
# tokens, and harmony's <|return|> and <|call|> under harmony's template alone, in the file and in a copy of it that
# names <|endoftext|> as its end.
add_test(NAME request COMMAND request_test ${ASSETS}/tiny.flyx
                                 ${CMAKE_SOURCE_DIR}/tests/core/render/templates/qwen3.5.jinja
                                 ${ASSETS}/tiny_llama.flyx ${ASSETS}/tiny_gpt_oss.gguf)
set_tests_properties(request PROPERTIES FIXTURES_REQUIRED "assets;gguf_assets")
# Bench --prompts per-request width and prefix-reuse (CPU-only side lane): the single forced-width path and no
# leak, plus prefix_reuse plumbing, on the tiny model (cpu_ref backend).
add_test(NAME bench_per_request_width COMMAND bench_per_request_width_test ${ASSETS}/tiny.flyx)
set_tests_properties(bench_per_request_width PROPERTIES FIXTURES_REQUIRED assets)
add_test(NAME ref_sums COMMAND sums_test)
# Mistral's image preprocessing (Pixtral's towers): the size rule, a budget's long edge, an image's tokens and
# patches, and the area resize's bits against OpenCV's (models/vision/check_mistral_image.py checks more).
add_test(NAME mistral_image COMMAND mistral_image_test)
# Mistral 3's Pixtral tower from NemoChonk's mmproj headers (llama.cpp's Q8_0 Nano and Flash, unsloth's BF16): its
# program, and the files it refuses with the reason.
add_test(NAME pixtral_models COMMAND pixtral_models_test)
add_test(NAME vision COMMAND vision_test)
set_tests_properties(vision PROPERTIES WORKING_DIRECTORY "$<TARGET_FILE_DIR:vision_test>")
# Mistral 3's Pixtral tower on the backends (a tiny one after the tiny VLM's text model): its images' tokens (one
# over a token budget) and embeddings, cpu_ref and CUDA alike (exact, q8, nvfp4, a Q8_0 file; fusion=0; CUDA's float32
# row GEMMs, gemm=rows, and its tensor cores), two images in one encode, a prompt holding two images decoded with and
# without MTP; and the tower of a tiny mmproj written as llama.cpp's converter writes NemoChonk's, against
# transformers' PixtralVisionModel and Mistral3MultiModalProjector.
add_test(NAME pixtral_vision COMMAND pixtral_vision_test)
set_tests_properties(pixtral_vision PROPERTIES WORKING_DIRECTORY "$<TARGET_FILE_DIR:pixtral_vision_test>")
flyx_add_py_test(pixtral_oracle ${CMAKE_CURRENT_SOURCE_DIR}/e2e/pixtral_oracle.py
                 ARGS $<TARGET_FILE:pixtral_vision_test> ${asset_root}/pixtral_oracle)
# The target's own adapters (a V-LoRA, ABI 43) from the tiny Llama's V-LoRA files (models/llama): on every linear of
# every layer, their rank and scale; headers and tensors that do not fit refused.
add_test(NAME llama_models COMMAND llama_models_test ${ASSETS})
# An adapter given with --lora: what each linear of the model gets of it, and what is refused.
add_test(NAME model_adapter COMMAND adapter_test ${ASSETS} ${CMAKE_CURRENT_BINARY_DIR}/adapter_test)
# A V-LoRA alone (scale 0.5): its tensors are export_vlora.py's (its checkpoint's in bf16, byte for byte), the target's
# the Hugging Face directory's.
flyx_add_py_test(lora_convert ${CMAKE_SOURCE_DIR}/tests/python/convert/check_lora_convert.py PY_FLAGS -I
                 ARGS ${ASSETS}/tiny_llama_lora.flyx ${ASSETS}/vlora_tiny/export_vlora --vlora ${ASSETS}/vlora_tiny/vlora16.pt
                      --hf ${ASSETS}/hf_llama
                 FIXTURES assets)
# The bf16 prefill residual's decision on each backend (-v): taken by an all-W4A4 stack, never with adapters.
# --fp4-kernels: the build has the FP4 tensor cores' kernels (sm_120a), so a device of compute capability 12.0 must
# compute NVFP4 inputs, not refuse them.
if(TARGET flyx-cuda)
  set(FLYX_RESIDUAL_BACKENDS cpu_ref cuda)
  if(TARGET flyx_cuda_sm120a)
    list(PREPEND FLYX_RESIDUAL_BACKENDS --fp4-kernels)
  endif()
else()
  set(FLYX_RESIDUAL_BACKENDS cpu_ref)
endif()
flyx_add_py_test(residual_decision ${CMAKE_SOURCE_DIR}/tests/e2e/residual_decision.py PY_FLAGS -I
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS} ${FLYX_RESIDUAL_BACKENDS} FIXTURES assets)
# What the converter refuses (a scaled rotary in either key's form) and the tokens a post-processor puts before a text.
flyx_add_py_test(converter ${CMAKE_SOURCE_DIR}/tests/python/convert/convert_test.py)
# flyx bench --prompts: each line's prompt, the generated tokens and rounds in the record (an end token accepted as a
# draft marked), drafted answers plain's, bad prompts and output paths refused before anything runs.
flyx_add_py_test(bench_prompts ${CMAKE_SOURCE_DIR}/tests/apps/flyx-cli/bench_prompts_test.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS} ${CMAKE_SOURCE_DIR}/tests/core/render/templates/qwen3.5.jinja
                 FIXTURES assets)
# Client clocks and strict token accounting over fragmented SSE, with no GPU or model files.
flyx_add_py_test(bench_url ${CMAKE_SOURCE_DIR}/tests/apps/flyx-cli/bench_url_test.py ARGS $<TARGET_FILE:flyx-cli>)
flyx_add_py_test(basalt_server ${CMAKE_SOURCE_DIR}/tests/bench/ab/basalt_server_test.py)
# flyx bench --prompts per-request controls (CPU-only side lane): "prefill_chunk" and "prefix_reuse" parsed with
# line numbers, recorded per prompt, bad values refused before anything runs.
flyx_add_py_test(bench_per_request_width_cli ${CMAKE_SOURCE_DIR}/tests/apps/flyx-cli/bench_per_request_width_test.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS} ${CMAKE_SOURCE_DIR}/tests/core/render/templates/qwen3.5.jinja
                 FIXTURES assets)
# The same where a chat without thinking carries a reply grammar (the tiny Inkling-2 model inkling2_cpu_ref writes):
# every prompt of the set keeps its grammar until it runs, and its reply is held to it.
flyx_add_py_test(bench_prompts_grammar ${CMAKE_SOURCE_DIR}/tests/apps/flyx-cli/bench_prompts_grammar_test.py
                 ARGS $<TARGET_FILE:flyx-cli> ${inkling2_assets}/cpu_ref/tiny_inkling2_bf16.gguf
                 FIXTURES inkling2_models)
# Two builds' flyx bench --prompts records of one command: the same answers and rounds over the prompts both hold, and
# what fails (bench/ab/same_runs.py; records made up, no model).
flyx_add_py_test(same_runs ${CMAKE_SOURCE_DIR}/tests/bench/ab/same_runs_test.py)
# Such records' rounds by what they were, their times from the gaps between the host's reads, several runs at the
# costs they share, and the records refused (bench/ab/rounds_by_kind.py; records made up, no model).
flyx_add_py_test(rounds_by_kind ${CMAKE_SOURCE_DIR}/tests/bench/ab/rounds_by_kind_test.py)
# bench/tiers/tiers_table.py on an output directory made up (no model): the tables, each card's picks, what a packed
# file records, the check on a real card and the manifest.
flyx_add_py_test(tiers_table ${CMAKE_SOURCE_DIR}/tests/bench/tiers/tiers_table_test.py)
flyx_add_py_test(bench_inputs ${CMAKE_SOURCE_DIR}/tests/bench/inputs_test.py LABELS tools smoke)
# bench/tiers/host_ram.py on a /proc and cgroup made up: the RAM flyx counts as available, a cgroup's limits (v2 and its
# ancestors, memory.high, v1) included, and the --ram-reserve that leaves fit half of a RAM size.
flyx_add_py_test(host_ram ${CMAKE_SOURCE_DIR}/tests/bench/tiers/host_ram_test.py)
# kld --ref-llama-cpp on the tiny model (cpu_ref): kld --save's distributions written in llama.cpp's KL base layout give
# back the 16-bit codes' rounding alone (each chunk read from the bos at llama.cpp's positions); a first token not
# special or records a position late do not; another vocabulary, a file cut short, the flags its file replaces and a
# --kv-gpu that is not a count of positions refused.
flyx_add_py_test(kld_llama_cpp ${CMAKE_SOURCE_DIR}/tests/bench/quality/kld_llama_cpp_test.py
                 ARGS $<TARGET_FILE:kld> ${ASSETS}/tiny.flyx FIXTURES assets)
# tests/e2e/check_nemochonk.py's vision step on the tiny Qwen4Exp VLM (cpu_ref): kld run as the step runs it
# (llama-server's context) takes a 1024-token image whole, and kld's line an image shows it shrunk at kld's default
# context.
flyx_add_py_test(check_nemochonk_vision ${CMAKE_SOURCE_DIR}/tests/e2e/check_nemochonk_vision_test.py
                 ARGS $<TARGET_FILE:kld> ${qwen4exp_assets} FIXTURES qwen4exp_models)
flyx_add_py_test(layering ${CMAKE_SOURCE_DIR}/tools/check_layering.py ARGS ${CMAKE_SOURCE_DIR})
flyx_add_py_test(numerics ${CMAKE_SOURCE_DIR}/tools/check_numerics.py ARGS ${CMAKE_SOURCE_DIR})
flyx_add_py_test(docs ${CMAKE_SOURCE_DIR}/tools/check_docs.py ARGS ${CMAKE_SOURCE_DIR})
# Every backend ABI callback has a caller in core/ or apps/, and nothing compares abi_version but for equality.
flyx_add_py_test(abi ${CMAKE_SOURCE_DIR}/tools/check_abi.py ARGS ${CMAKE_SOURCE_DIR})
# CUDA runtime hygiene gates: allocators confined to runtime/cuda_alloc.h and pools, VMM driver APIs confined to
# paged/vmm.h, paged stream creation confined to TransferLanes and allowlisted telemetry/probe streams, and a ratchet on
# raw free/copy/sync calls under paged/ (tools/check_cuda_runtime.py).
flyx_add_py_test(cuda_runtime ${CMAKE_SOURCE_DIR}/tools/check_cuda_runtime.py ARGS ${CMAKE_SOURCE_DIR})
flyx_add_py_test(check_glibc ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_glibc_test.py LABELS tools smoke)
# tools/check_ptx.py's scan on PTX the test writes (a read no path has written found, the reads some path has written
# not) and its PTX commands from a build tree's compile command: no toolkit.  The scan of a build is docs/testing.md's.
flyx_add_py_test(check_ptx ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_ptx_test.py LABELS tools smoke)
# tools/compare_bits.py, which compares two `cuda_op_test --bits` runs, on files the test writes.
flyx_add_py_test(compare_bits ${CMAKE_CURRENT_SOURCE_DIR}/tools/compare_bits_test.py LABELS tools smoke)
# The release ZIP, made by the first PowerShell found (Windows PowerShell, which packaging/package_windows.ps1 runs in),
# expands with the Expand-Archive of each one installed.
set(FLYX_POWERSHELLS)
foreach(shell powershell pwsh)
  find_program(FLYX_POWERSHELL_${shell} NAMES ${shell})
  if(FLYX_POWERSHELL_${shell})
    list(APPEND FLYX_POWERSHELLS ${FLYX_POWERSHELL_${shell}})
  endif()
endforeach()
if(FLYX_POWERSHELLS)
  flyx_add_py_test(release_zip ${CMAKE_CURRENT_SOURCE_DIR}/tools/release_zip_test.py ARGS ${FLYX_POWERSHELLS}
                   LABELS tools)
endif()
flyx_add_py_test(agent_replay ${CMAKE_CURRENT_SOURCE_DIR}/bench/replay/agent_replay_test.py)
flyx_add_py_test(trace_layer_roles ${CMAKE_CURRENT_SOURCE_DIR}/bench/trace/layer_roles_test.py)
flyx_add_py_test(two_at_once ${CMAKE_CURRENT_SOURCE_DIR}/bench/replay/two_at_once_test.py TIMEOUT 15)
# bench/replay/record_proxy.py and trace_replay.py against a stand-in Messages server (no model): a stream passed on
# event by event and recorded, replayed requests rewritten to fixed-length streams, reply digests, ABBA runs on
# spawned servers and the comparator's verdicts; fetch_prompts.py's pinned prompt cache without the network.
flyx_add_py_test(record_proxy ${CMAKE_CURRENT_SOURCE_DIR}/bench/replay/record_proxy_test.py TIMEOUT 60)
flyx_add_py_test(trace_replay ${CMAKE_CURRENT_SOURCE_DIR}/bench/replay/trace_replay_test.py TIMEOUT 120)
flyx_add_py_test(fetch_prompts ${CMAKE_CURRENT_SOURCE_DIR}/bench/replay/fetch_prompts_test.py TIMEOUT 30)
if(UNIX)
  flyx_add_py_test(external_comparisons ${CMAKE_CURRENT_SOURCE_DIR}/bench/external_comparisons.py)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  flyx_add_py_test(quickstart_venv ${CMAKE_CURRENT_SOURCE_DIR}/tools/quickstart_venv.py)
  # bench/tiers/run_tiers.sh from speed to manifest with a made-up flyx and nvidia-smi.
  flyx_add_py_test(run_tiers ${CMAKE_CURRENT_SOURCE_DIR}/bench/tiers/run_tiers_test.py TIMEOUT 120)
  flyx_add_py_test(cpu_session_allocation ${CMAKE_CURRENT_SOURCE_DIR}/backends/cpu_ref/allocation_test.py
                   ARGS ${ASSETS}/tiny.flyx $<TARGET_FILE:flyx> FIXTURES assets)
endif()
# Tuning tables: a GPU's own rules for any family, inherited ones, and the tables refused.
flyx_add_py_test(gemm_tables ${CMAKE_SOURCE_DIR}/tests/tools/codegen/gen_gemm_tables_test.py ARGS ${CMAKE_SOURCE_DIR})

# The scheduler: requests at once take turns and give what they give alone; a busy session is waited for.
add_test(NAME scheduler_cpu_ref COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref)
add_test(NAME scheduler_queue COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref queue)
add_test(NAME scheduler_mixed_capacity COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref mixed-capacity)
add_test(NAME scheduler_session_budget COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref session-budget)
add_test(NAME scheduler_prewarmed_history COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref history)
add_test(NAME scheduler_device_failure COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref device-failure)
add_test(NAME scheduler_seq_refused COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref seq-refused)
add_test(NAME scheduler_oom_recovery COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref oom-recovery)
# Raw prompts of different clients (the same text, or one extending another's) each run to their own end; a shared
# conversation id replaces.
flyx_register_test(scheduler_raw_clients scheduler_test ${ASSETS}/tiny.flyx cpu_ref raw-clients)
add_test(NAME scheduler_interrupted_prewarm COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref interrupted-prewarm)
add_test(NAME scheduler_reassigned_prewarm COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref reassigned-prewarm)
add_test(NAME scheduler_repeated_prewarm COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref repeated-prewarm)
add_test(NAME scheduler_marked_system COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref marked-system)
add_test(NAME scheduler_session_keys COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref session-keys)
# Conversations at rest priced off a CUDA-shaped device: what the scheduler and the engine tell the planner.
add_test(NAME scheduler_parking COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref parking)
add_test(NAME session_host_budget COMMAND session_budget_test ${ASSETS}/tiny.flyx)
# A model switch loads the new model once the old one is closed, not once nobody holds it: the last request lets go
# of it on its own thread while the backend's close is held up there, and the backend holds one model at a time.
flyx_register_test(model_host model_host_test ${ASSETS}/tiny.flyx)
add_test(NAME generation_edges COMMAND generation_test ${ASSETS}/tiny.flyx ${qwen4exp_assets}/qwen4exp_coder.gguf
                                       ${qwen4exp_assets}/qwen4exp_dflash2.gguf)
# The calls the core makes of a backend in plain, MTP, DFlash2 and DSpark decoding, two sessions in turns, rollback
# into checkpoints and edited prompts: the lifecycle each must go through, the same in two runs.  With --dump DIR /
# --compare DIR, the evidence that a refactor of the core asks a backend for the same calls.
add_test(NAME abi_trace COMMAND abi_trace_test ${ASSETS})
flyx_register_test(elastic_load elastic_load_test ${ASSETS}/tiny.flyx)
# Unified request splits, placement and token parity on the tiny Inkling-2 MoE model.
add_test(NAME request_plans
         COMMAND elastic_load_test --plans ${inkling2_assets}/cpu_ref/tiny_inkling2_bf16.gguf)
set_tests_properties(request_plans PROPERTIES FIXTURES_REQUIRED inkling2_models)
# Real dense and sparse models at two explicit prefill widths, including partial final passes.
add_test(NAME pass_widths COMMAND elastic_load_test --widths ${qwen4exp_assets}/qwen4exp_wide.gguf)
set_tests_properties(pass_widths PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
add_test(NAME qsa_load_plans COMMAND elastic_load_test --qsa ${qwen4exp_assets}/qwen4_moe.gguf)
set_tests_properties(qsa_load_plans PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
# Legacy speed-copy counters cannot increase the context budget or trigger a trim.
flyx_register_test(speed_copies speed_copies_test ${ASSETS}/tiny.flyx)
# The C API: a chat request with the file's template, and with the one the load options give.
add_test(NAME capi COMMAND capi_test ${ASSETS}/tiny.flyx cpu_ref)
flyx_add_py_test(python_binding ${CMAKE_CURRENT_SOURCE_DIR}/python/flyx/binding_test.py
                 ARGS ${ASSETS}/tiny.flyx $<TARGET_FILE:flyx> FIXTURES assets)
flyx_add_py_test(convert_utf8 ${CMAKE_CURRENT_SOURCE_DIR}/python/convert/utf8_test.py
                 PY_FLAGS -X utf8=0 ARGS ${ASSETS} $<TARGET_FILE:flyx>
                 FIXTURES assets ENVIRONMENT "LC_ALL=C" "PYTHONCOERCECLOCALE=0")
flyx_add_py_test(convert_write ${CMAKE_CURRENT_SOURCE_DIR}/python/convert/write_test.py)
flyx_add_py_test(convert_cli ${CMAKE_CURRENT_SOURCE_DIR}/python/convert/cli_test.py
                 PY_FLAGS -X utf8=1 ARGS ${ASSETS} FIXTURES assets)

flyx_add_golden_test(golden_cpu_ref ARGS cpu_ref)
flyx_add_golden_test(golden_cpu_ref_nvfp4 ARGS cpu_ref nvfp4)
# A second architecture (Qwen3) through models/, against transformers: no backend knows it by name.
flyx_add_golden_test(golden_cpu_ref_qwen3 ARGS cpu_ref qwen3)
# The tiny Qwen3 with a LoRA adapter as Hugging Face PEFT saves one (--lora: on some linears of some layers, float32),
# against transformers with it merged.
flyx_add_golden_test(golden_cpu_ref_qwen3_lora ARGS cpu_ref qwen3_lora ${ASSETS}/tiny_qwen3.flyx ${ASSETS}/peft_qwen3)
# The tiny Qwen3.5 (gated attention, gated delta nets, its drafters) with a PEFT LoRA adapter on attention, GDN and
# MLP linears (--lora), against transformers with it merged; drafting must give the same tokens.
flyx_add_golden_test(golden_cpu_ref_qwen35_lora ARGS cpu_ref qwen35_lora ${ASSETS}/tiny.flyx ${ASSETS}/peft_qwen35)
# One on its head alone, tied to the embeddings (they stay the table's); one of zeros there leaves the plain tokens.
flyx_add_golden_test(golden_cpu_ref_qwen35_head_lora ARGS cpu_ref qwen35_head_lora ${ASSETS}/tiny.flyx
                     ${ASSETS}/peft_qwen35_head)
flyx_add_golden_test(golden_cpu_ref_qwen35_head_zero_lora ARGS cpu_ref qwen35_head_zero_lora ${ASSETS}/tiny.flyx
                     ${ASSETS}/peft_qwen35_head_zero)
# Llama's attention without q/k norms (MiniCPM5's layers), against transformers.
flyx_add_golden_test(golden_cpu_ref_llama ARGS cpu_ref llama)
# The tiny Llama with a V-LoRA of its own (the target's adapters, ABI 43) against transformers with it merged.
flyx_add_golden_test(golden_cpu_ref_llama_lora ARGS cpu_ref llama_lora)
# GDN heads of 128: the CUDA prefill takes the chunked recurrence.
flyx_add_golden_test(golden_cpu_ref_gdn128 ARGS cpu_ref gdn128)
# A DFlash2 drafter whose layers attend a sliding window (z-lab's 27B drafter's), shorter than its block here.
flyx_add_golden_test(golden_cpu_ref_window ARGS cpu_ref window)
# The same window with causal attention within the block (RadixArk's Qwen4-35B-A3B drafter's).
flyx_add_golden_test(golden_cpu_ref_causal ARGS cpu_ref causal)
# A DSpine drafter in place of DFlash2's (the whole battery: its rounds, oracle runs, rollback, sampling, ...), and one
# whose layers attend a causal sliding window of 8 (the 27B's drafter's), shorter than its block.
flyx_add_golden_test(golden_cpu_ref_dspine ARGS cpu_ref dspine)
flyx_add_golden_test(golden_cpu_ref_dspine1 ARGS cpu_ref dspine1)  # a drafter of one layer
flyx_add_golden_test(golden_cpu_ref_dspine_window ARGS cpu_ref dspine_window)
flyx_add_golden_test(golden_cpu_ref_dspine_nvfp4 ARGS cpu_ref dspine_nvfp4)  # beside the NVFP4 copy
flyx_add_golden_test(golden_cpu_ref_dspine8 ARGS cpu_ref dspine8)  # a block of 8
flyx_add_golden_test(golden_cpu_ref_eagle4 ARGS cpu_ref eagle4)
flyx_add_golden_test(golden_cpu_ref_eagle4_window ARGS cpu_ref eagle4_window)  # a window of 24
flyx_add_golden_test(golden_cpu_ref_eagle4_nvfp4 ARGS cpu_ref eagle4_nvfp4)  # beside the NVFP4 copy
flyx_add_golden_test(golden_cpu_ref_qwen3_eagle4 ARGS cpu_ref qwen3 ${ASSETS}/tiny_qwen3_eagle4.flyx - eagle4)
# The tiny Qwen3 with a DSpine drafter (taps and context in a second architecture's programs): transformers' tokens.
flyx_add_golden_test(golden_cpu_ref_qwen3_dspine ARGS cpu_ref qwen3 ${ASSETS}/tiny_qwen3_dspine.flyx - dspine)
flyx_add_golden_test(golden_cpu_ref_qwen3_dspine_lora ARGS cpu_ref qwen3_lora ${ASSETS}/tiny_qwen3_dspine.flyx
                     ${ASSETS}/peft_qwen3 dspine)
# DFlash (z-lab's DFlashDraftModel): DFlash2's block without convolutions or selector, in its place
flyx_add_golden_test(golden_cpu_ref_dflash ARGS cpu_ref dflash)
flyx_add_golden_test(golden_cpu_ref_dflash8 ARGS cpu_ref dflash8)  # a block of 8
flyx_add_golden_test(golden_cpu_ref_qwen3_dflash ARGS cpu_ref qwen3 ${ASSETS}/tiny_qwen3_dflash.flyx - dflash)

set_tests_properties(tokenizer tokenizer_minicpm5 chat chat_qwen35 reply_grammars reply_text
                     scheduler_cpu_ref scheduler_queue scheduler_prewarmed_history scheduler_raw_clients
                     scheduler_interrupted_prewarm scheduler_session_budget scheduler_mixed_capacity
                     scheduler_reassigned_prewarm scheduler_repeated_prewarm scheduler_marked_system scheduler_session_keys
                     scheduler_device_failure scheduler_seq_refused scheduler_oom_recovery scheduler_parking
                     session_host_budget generation_edges abi_trace elastic_load speed_copies capi
                     model_host
                     llama_models model_adapter PROPERTIES FIXTURES_REQUIRED assets)
# chat's document tokens read Gemma 4's tokenizer (gemma4_tok.gguf), chat's Mistral case and reply_grammars' marks the
# Tekken fixture (tekken_tok.gguf).
set_property(TEST chat reply_grammars APPEND PROPERTY FIXTURES_REQUIRED gguf_assets)
# Its rounds that verify no draft are a block drafter's beside a sparse MoE.
set_property(TEST generation_edges APPEND PROPERTY FIXTURES_REQUIRED qwen4exp_models)
# Its section 14 packs a file from the GGUF assets.
set_tests_properties(elastic_load PROPERTIES FIXTURES_REQUIRED "assets;gguf_assets")

# Pull-ahead depth x residency joint search (pure CPU, no CUDA).
flyx_add_unit_test(residency_depth_test core/plan/residency_depth_test.cpp)
add_test(NAME residency_depth COMMAND residency_depth_test)

# The unified path's session admission (ABI 113; pure CPU: scripted ports over real ledgers, no engine).
flyx_add_unit_test(paged_admission_test core/session/paged_admission_test.cpp)
add_test(NAME paged_admission COMMAND paged_admission_test)

# Prefill in-place reads leave device memory: roofline terms and per-object credits (pure CPU).
flyx_add_unit_test(hbm_dedupe_test core/plan/hbm_dedupe_test.cpp NO_PCH)
if(NOT MSVC)  # its reference works a price out again, bit for bit: with the planner's roundings (CMakeLists.txt)
  target_compile_options(hbm_dedupe_test PRIVATE -ffp-contract=off)
endif()
add_test(NAME hbm_dedupe COMMAND hbm_dedupe_test)

# Online speed calibration: provenance and the decode round regression (pure CPU).
flyx_add_unit_test(online_calibration_test core/plan/online_calibration_test.cpp)
add_test(NAME online_calibration COMMAND online_calibration_test)

# A session's hosted K/V fetch (KvHome::hosted_qsa, a model-level quote) on the prefill transfer timeline (pure CPU).
flyx_add_unit_test(hosted_fetch_test core/plan/hosted_fetch_test.cpp)
add_test(NAME hosted_fetch COMMAND hosted_fetch_test)

# A session's K/V geometry from ABI 113's seq_kv_geometry, and adapter carve sizing (pure CPU).
flyx_add_unit_test(seq_geometry_test core/exec/seq_geometry_test.cpp)
add_test(NAME seq_geometry COMMAND seq_geometry_test)
flyx_add_unit_test(adapter_sizing_test core/interfaces/adapter_sizing_test.cpp)
add_test(NAME adapter_sizing COMMAND adapter_sizing_test)
flyx_add_unit_test(byte_scan_test core/interfaces/byte_scan_test.cpp)
add_test(NAME byte_scan COMMAND byte_scan_test)
flyx_add_unit_test(kept_rates_test core/interfaces/kept_rates_test.cpp)
add_test(NAME kept_rates COMMAND kept_rates_test)
flyx_add_unit_test(read_number_test core/interfaces/read_number_test.cpp)
add_test(NAME read_number COMMAND read_number_test)

# The committed sessions' budget (pure CPU, no CUDA).
flyx_add_unit_test(committed_sessions_test core/exec/committed_sessions_test.cpp Threads::Threads)
add_test(NAME committed_sessions COMMAND committed_sessions_test)
flyx_add_unit_test(host_keep_monitor_test core/exec/host_keep_monitor_test.cpp)
add_test(NAME host_keep_monitor COMMAND host_keep_monitor_test)
flyx_add_unit_test(round_prices_test core/exec/round_prices_test.cpp)
add_test(NAME round_prices COMMAND round_prices_test)
flyx_add_unit_test(placement_options_test core/exec/placement_options_test.cpp)
add_test(NAME placement_options COMMAND placement_options_test)

# The bound session's K/V geometry through every runtime plan, projection and cache (pure CPU, no CUDA).
flyx_add_unit_test(kv_geometry_identity_test core/exec/kv_geometry_identity_test.cpp)
add_test(NAME kv_geometry_identity COMMAND kv_geometry_identity_test)
# A load's K/V read config: --kv-method auto's switch, the open's lock and the planner's floor under it, and what the
# planner is told to force (pure CPU).
flyx_add_unit_test(kv_read_config_test core/exec/kv_read_config_test.cpp)
add_test(NAME kv_read_config COMMAND kv_read_config_test)

# A visit's packed Strata copy (kv_draft) against the cache a sequence sizes (pure CPU, no CUDA).
flyx_add_unit_test(kv_draft_fit_test backends/cuda/runtime/paged/kv_draft_fit_test.cpp)
add_test(NAME kv_draft_fit COMMAND kv_draft_fit_test)

# The tests that need the GPU (label gpu): the ones below, and those above that take the CUDA backend too.
get_property(flyx_cpu_tests DIRECTORY PROPERTY TESTS)
if(TARGET flyx-cuda)
  # Before every GPU test (flyx_finish_test_labels: FIXTURES_REQUIRED gpu_preflight): fails, naming who holds it, when
  # another program has more than FLYX_TEST_GPU_MAX_USED_MIB (2560) of the GPU, and on a GPU older than sm_80 (no
  # kernel of the backend runs there); skipped without nvidia-smi.
  add_test(NAME gpu_preflight COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/gpu_preflight.py)
  set_tests_properties(gpu_preflight PROPERTIES FIXTURES_SETUP gpu_preflight SKIP_RETURN_CODE 77)
  # Share compiled backend.cpp objects across the 10 CUDA runtime test executables (8 plain + 2 with
  # FLYX_TEST_DEVICE_ALLOC) instead of recompiling backend.cpp ten times per build.
  add_library(flyx_cuda_backend_test_obj OBJECT ${CMAKE_SOURCE_DIR}/backends/cuda/backend.cpp)
  target_link_libraries(flyx_cuda_backend_test_obj PRIVATE flyx_cuda_host flyx_core)
  add_library(flyx_cuda_backend_test_alloc_obj OBJECT ${CMAKE_SOURCE_DIR}/backends/cuda/backend.cpp)
  target_compile_definitions(flyx_cuda_backend_test_alloc_obj PRIVATE FLYX_TEST_DEVICE_ALLOC)
  target_link_libraries(flyx_cuda_backend_test_alloc_obj PRIVATE flyx_cuda_host flyx_core)
  add_executable(cuda_loader_test backends/cuda/loader_test.cpp $<TARGET_OBJECTS:flyx_cuda_backend_test_alloc_obj>)
  target_link_libraries(cuda_loader_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_loader cuda_loader_test)
  flyx_register_test(cuda_prefill_quote cuda_loader_test prefill-quote)
  # cpu_ref_gdp's gated delta product through the CUDA backend against the same formulas (its weights bf16 values).
  add_dependencies(cpu_ref_gdp_test flyx-cuda)
  flyx_register_test(cuda_gdp cpu_ref_gdp_test cuda)
  # cpu_ref_dsa's DSA attention through the CUDA backend against the same text (its weights bf16 values).
  add_dependencies(cpu_ref_dsa_test flyx-cuda)
  flyx_register_test(cuda_dsa cpu_ref_dsa_test cuda)
  # NemoChonk's FFN regions (moe_layer's latent experts with the squared-ReLU MLP beside them, a body or normed each;
  # a squared-ReLU MLP) through the CUDA backend against cpu_ref on the same description, fused and fusion=0.
  flyx_add_unit_test(cuda_latent_moe_layer_test backends/cuda/regions/latent_moe_layer_test.cpp)
  add_dependencies(cuda_latent_moe_layer_test flyx-cpu_ref flyx-cuda)
  flyx_register_test(cuda_latent_moe_layer cuda_latent_moe_layer_test)
  add_dependencies(unified_load_test flyx-cuda)
  flyx_register_test(cuda_unified_load unified_load_test --cuda ${ASSETS}/tiny.flyx)
  set_tests_properties(cuda_unified_load PROPERTIES FIXTURES_REQUIRED assets)
  add_dependencies(speed_copies_test flyx-cuda)
  flyx_register_test(cuda_speed_copies speed_copies_test ${ASSETS}/tiny.flyx cuda)
  set_tests_properties(cuda_speed_copies PROPERTIES FIXTURES_REQUIRED assets)
  # A session's host arena in registered pages (the driver's mapped allocation refused), read by kernels in place: every
  # position and copy of the tiny model's session in host memory, the tokens of the driver's allocation.
  flyx_register_test(cuda_host_arena_hosted cuda_loader_test host-arena-hosted ${ASSETS}/tiny.flyx)
  set_tests_properties(cuda_host_arena_hosted PROPERTIES FIXTURES_REQUIRED assets)
  # The page-locked room is the smaller of DXGI's borrow and the machine's remaining commit: a session the commit room
  # cannot hold is short of it, so the load places a shorter context instead of reserving one the driver refuses.
  flyx_register_test(cuda_pinned_commit_bound cuda_loader_test pinned-commit)
  # Draft-only experts' description (no device): the weights chosen, their views' sizes, their blocks.
  add_executable(draft_experts_test backends/cuda/draft_experts_test.cpp)
  target_link_libraries(draft_experts_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_draft_experts draft_experts_test)
  # The drafters by paradigm (no device): traits, the model's table of drafter blocks, taps, a block drafter's scratch.
  add_executable(drafter_family_test backends/cuda/drafter_family_test.cpp)
  target_link_libraries(drafter_family_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_drafter_family drafter_family_test)
  # The round graphs' room before the unified load packs the experts (no device): a plan no session counted priced
  # at its ceiling, no capture, the plan left to the first count after the pack; sequences, rounds and passes refused.
  add_executable(cuda_graph_pending_test backends/cuda/graph_pending_test.cpp
                 $<TARGET_OBJECTS:flyx_cuda_backend_test_obj>)
  target_link_libraries(cuda_graph_pending_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_graph_pending cuda_graph_pending_test)
  # Paged VMM pool, fixed-VA object table, and walk-driven step executor.
  add_executable(paged_test backends/cuda/paged_test.cpp backends/cuda/paged_test.cu
                 $<TARGET_OBJECTS:flyx_cuda_backend_test_obj>)
  target_link_libraries(paged_test PRIVATE flyx_cuda_host flyx_core)
  set_target_properties(paged_test PROPERTIES CUDA_ARCHITECTURES "${FLYX_CUDA_ARCHS}")
  flyx_register_test(cuda_paged paged_test)
  # TransferEngine on the device through CudaTransferBackend (copy, tail and d2h streams, pooled events): the phase
  # switch's swaps as online batches (with a failure and recover) and the background lane's restores beside critical
  # copies, every word checked.
  add_executable(cuda_transfer_backend_test backends/cuda/runtime/paged/cuda_transfer_backend_test.cpp
                 backends/cuda/runtime/paged/cuda_transfer_backend_test.cu
                 $<TARGET_OBJECTS:flyx_cuda_backend_test_obj>)
  target_link_libraries(cuda_transfer_backend_test PRIVATE flyx_cuda_host flyx_core)
  set_target_properties(cuda_transfer_backend_test PROPERTIES CUDA_ARCHITECTURES "${FLYX_CUDA_ARCHS}")
  flyx_register_test(cuda_transfer_backend cuda_transfer_backend_test)
  set_tests_properties(cuda_transfer_backend PROPERTIES SKIP_RETURN_CODE 77)
  # StepExecutor on the device with the fences its fence program gives it: random passes over a reused arena with
  # random delays on both streams, every word a compute reads checked, released ranges poisoned, write-backs checked;
  # dropped fences caught.
  add_executable(step_executor_poison_test backends/cuda/runtime/paged/step_executor_poison_test.cpp
                 backends/cuda/runtime/paged/cuda_transfer_backend_test.cu
                 $<TARGET_OBJECTS:flyx_cuda_backend_test_obj>)
  target_link_libraries(step_executor_poison_test PRIVATE flyx_cuda_host flyx_core)
  set_target_properties(step_executor_poison_test PROPERTIES CUDA_ARCHITECTURES "${FLYX_CUDA_ARCHS}")
  flyx_register_test(cuda_step_executor_poison step_executor_poison_test)
  set_tests_properties(cuda_step_executor_poison PROPERTIES SKIP_RETURN_CODE 77)
  # The phase switch's swaps in the mapped pool: random layouts one after the other, every word of every weight checked.
  add_executable(phase_swaps_test backends/cuda/runtime/paged/phase_swaps_test.cpp
                 $<TARGET_OBJECTS:flyx_cuda_backend_test_obj>)
  target_link_libraries(phase_swaps_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_phase_swaps phase_swaps_test)
  set_tests_properties(cuda_phase_swaps PROPERTIES SKIP_RETURN_CODE 77)
  # The per-sequence paged slots on a real PagedRuntime: which passes map them, what a plan's publish keeps.
  add_executable(slot_owner_cuda_test backends/cuda/slot_owner_cuda_test.cpp
                 $<TARGET_OBJECTS:flyx_cuda_backend_test_obj>)
  target_link_libraries(slot_owner_cuda_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_slot_owner slot_owner_cuda_test)
  # ABI 113 on the tiny model: seq_kv_geometry against the real build, paged_kv modes, sessions' own slots.
  add_executable(cuda_seq_geometry_test backends/cuda/seq_geometry_cuda_test.cpp
                 $<TARGET_OBJECTS:flyx_cuda_backend_test_obj>)
  target_link_libraries(cuda_seq_geometry_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_seq_geometry cuda_seq_geometry_test ${ASSETS}/tiny.flyx)
  set_tests_properties(cuda_seq_geometry PROPERTIES FIXTURES_REQUIRED assets)
  # Sessions' own slots raced: seq_new_in from threads one barrier releases, on the tiny model with its own manifest
  # published as the load's VA reservation (real kv_exact slots): two OWNERs each on their session's objects, OFF
  # private, a freed session's set taken over by the next, each build's bindings and arena checked.  Runs alone so
  # its builds overlap on an idle device (the assertions hold in any interleaving); 77 without a device or CUDA VMM.
  # The second file, the tiny Inkling-2 inkling2_cpu_ref writes, has ShortConv layers: an OWNER's rewind under a plan
  # stating none of its planes (its windows folded in their host copies) is tested on it.
  add_executable(cuda_seq_claim_test backends/cuda/seq_claim_test.cpp $<TARGET_OBJECTS:flyx_cuda_backend_test_obj>)
  target_link_libraries(cuda_seq_claim_test PRIVATE flyx_cuda_host flyx_core Threads::Threads)
  flyx_register_test(cuda_seq_claim cuda_seq_claim_test ${ASSETS}/tiny.flyx
                     ${inkling2_assets}/cpu_ref/tiny_inkling2_bf16.gguf)
  set_tests_properties(cuda_seq_claim PROPERTIES FIXTURES_REQUIRED "assets;inkling2_models" SKIP_RETURN_CODE 77
                       RUN_SERIAL TRUE)
  set_property(TEST cuda_seq_claim APPEND PROPERTY LABELS gpu_serial)
  set_tests_properties(cuda_paged PROPERTIES SKIP_RETURN_CODE 77)
  # vision_room against encode_vision's allocations on the tiny VLM, the device's free memory set (the same hooks).
  add_executable(cuda_vision_room_test backends/cuda/vision_room_test.cpp
                 $<TARGET_OBJECTS:flyx_cuda_backend_test_alloc_obj>)
  target_link_libraries(cuda_vision_room_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_vision_room cuda_vision_room_test)
  set_tests_properties(cuda_vision_room PROPERTIES SKIP_RETURN_CODE 77)
  # A session with QSA caches freed while the device refuses its reuse counts' copy: let go, not thrown through
  # seq_free (a destructor's call), and the next session made.
  flyx_register_test(cuda_qsa_free_refused cuda_loader_test qsa-free ${qwen4exp_assets}/qwen4_moe.gguf)
  set_tests_properties(cuda_qsa_free_refused PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
  # A sticky CUDA error told by the device and latched (FLYX_ERR_DEVICE): a process of its own, its context broken.
  # Run serially so the deliberate sticky device fault cannot disrupt concurrent GPU tests under parallel ctest.
  flyx_register_test(cuda_sticky_error cuda_loader_test sticky)
  set_tests_properties(cuda_sticky_error PROPERTIES RUN_SERIAL TRUE)
  set_property(TEST cuda_sticky_error APPEND PROPERTY LABELS gpu_serial)
  # A round of several sequences that fails (launch_batch's contract, by the backend's own fault point): refused whole
  # before anything of it is out, each sequence's own failure after that, on the tiny Inkling-2 (the rows' pass a graph
  # of its own) and the tiny Qwen4Exp (whole rounds).  The backend is linked in: the fault point is its own.  A run a
  # stack (rel, hc), so that one stack's failure does not hide the other's.
  add_executable(cuda_shared_faults_test backends/cuda/shared_faults_test.cpp
                 $<TARGET_OBJECTS:flyx_cuda_backend_test_obj>)
  target_link_libraries(cuda_shared_faults_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_shared_faults_rel cuda_shared_faults_test rel ${inkling2_assets}/cpu_ref)
  set_tests_properties(cuda_shared_faults_rel PROPERTIES FIXTURES_REQUIRED inkling2_models)
  flyx_register_test(cuda_shared_faults_hc cuda_shared_faults_test hc ${qwen4exp_assets})
  set_tests_properties(cuda_shared_faults_hc PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
  flyx_register_test(elastic_load_cuda elastic_load_test ${ASSETS}/tiny.flyx cuda)
  set_tests_properties(elastic_load_cuda PROPERTIES FIXTURES_REQUIRED "assets;gguf_assets")
  # The low-bit copies AUTO's switch prices against what CUDA sessions of the tiny Qwen3.5, Inkling-2 and Qwen4Exp take.
  add_dependencies(strata_copy_bytes_test flyx-cuda)
  flyx_register_test(strata_copy_bytes_cuda strata_copy_bytes_test cuda ${ASSETS}/tiny.flyx
                     ${inkling2_assets}/cpu_ref/tiny_inkling2_bf16.gguf
                     ${qwen4exp_assets}/qwen4exp_coder.gguf)
  set_tests_properties(strata_copy_bytes_cuda PROPERTIES FIXTURES_REQUIRED "assets;inkling2_models;qwen4exp_models")
  # Packed block weights against the float64 backend on the same files; the generic regions too.  Programmatic
  # dependent launch (each kernel starts while the one before finishes) on and off: the same tokens.  Whatever the
  # GPU's table makes the default is one of the two, so neither these nor the golden tests below run it a third time.
  add_test(NAME gguf_cuda_unfused COMMAND gguf_e2e_test ${ASSETS} cuda fusion=0)
  add_dependencies(activations_e2e_test flyx-cuda)
  add_test(NAME activations_cuda COMMAND activations_e2e_test ${ASSETS} cuda)
  set_tests_properties(activations_cuda PROPERTIES FIXTURES_REQUIRED "assets;gguf_assets" LABELS golden)
  add_dependencies(logprobs_score_test flyx-cuda)
  add_test(NAME logprobs_score_cuda COMMAND logprobs_score_test ${ASSETS} cuda)
  set_tests_properties(logprobs_score_cuda PROPERTIES FIXTURES_REQUIRED "assets;gguf_assets" LABELS golden)
  add_test(NAME gguf_cuda_pdl COMMAND gguf_e2e_test ${ASSETS} cuda pdl=1)
  add_test(NAME gguf_cuda_no_pdl COMMAND gguf_e2e_test ${ASSETS} cuda pdl=0)
  # fusion=0 and the float64 backend's next tokens among its checks
  add_test(NAME gguf_nemotron_h_cuda COMMAND gguf_e2e_test ${ASSETS} cuda nemotron-h)
  # Q8_0 weights in a pass of 700 rows, which the per-row INT8 GEMM takes: fusion=0's last-row logits (Gate 2)
  add_test(NAME gguf_cuda_q8_fusion COMMAND gguf_e2e_test ${ASSETS} cuda q8-fusion)
  add_test(NAME ple_recovery_cuda COMMAND ple_recovery_test ${qwen4exp_assets}/qwen4exp_parent.gguf cuda)
  set_tests_properties(ple_recovery_cuda PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
  # Input preparation on CUDA: its prefetch_inputs under the recording (PLE table and encoder on disk), the tokens of
  # CUDA without it, text and image prompts.
  add_dependencies(input_prep_test flyx-cuda)
  add_test(NAME input_prep_cuda COMMAND input_prep_test ${qwen4exp_assets} cuda)
  set_tests_properties(input_prep_cuda PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS gpu)
  add_test(NAME qwen4exp_cuda COMMAND qwen4exp_e2e_test ${qwen4exp_assets} cuda)
  set_tests_properties(qwen4exp_cuda PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
  add_test(NAME qwen4exp_cuda_unfused COMMAND qwen4exp_e2e_test ${qwen4exp_assets} cuda unfused)
  set_tests_properties(qwen4exp_cuda_unfused PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
  # Rounds of several sequences on a stack of hyper-connections (regions/batch_hc.cpp): fused and generic layers.
  add_test(NAME qwen4exp_cuda_shared COMMAND qwen4exp_e2e_test ${qwen4exp_assets} cuda shared)
  set_tests_properties(qwen4exp_cuda_shared PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
  # The decode expert cache: MoE models with most of their experts in host memory, against the same with none there.
  flyx_add_unit_test(expert_cache_test e2e/expert_cache_test.cpp)
  add_dependencies(expert_cache_test flyx-cuda)
  add_test(NAME expert_cache_cuda COMMAND expert_cache_test ${qwen4exp_assets} ${ASSETS} ${nemochonk_assets})
  set_tests_properties(expert_cache_cuda PROPERTIES FIXTURES_REQUIRED "qwen4exp_models;gguf_assets;nemochonk_models"
                       LABELS "gpu;golden")
  # Prompt passes that copy their cold experts to the device: the tokens of pass_gather=0, and the ring only where a
  # pass copies.
  flyx_add_unit_test(pass_gather_test e2e/pass_gather_test.cpp)
  add_dependencies(pass_gather_test flyx-cuda)
  add_test(NAME pass_gather_cuda COMMAND pass_gather_test ${qwen4exp_assets} ${ASSETS} ${nemochonk_assets})
  set_tests_properties(pass_gather_cuda PROPERTIES FIXTURES_REQUIRED "qwen4exp_models;gguf_assets;nemochonk_models"
                       LABELS "gpu;golden")
  # A short prompt in a session whose decode layout is bound runs on it: nothing published, the tokens of its own layout.
  flyx_add_unit_test(bound_pass_test e2e/bound_pass_test.cpp)
  add_dependencies(bound_pass_test flyx-cuda)
  add_test(NAME bound_pass_cuda COMMAND bound_pass_test ${qwen4exp_assets} ${nemochonk_assets})
  set_tests_properties(bound_pass_cuda PROPERTIES FIXTURES_REQUIRED "qwen4exp_models;nemochonk_models"
                       LABELS "gpu;golden")
  # NemoChonk on CUDA: the logits, greedy, MTP and state cases, long prompts among them, with the generic regions
  # (fusion=0) checked to give the fused regions' bits; the same cases on fusion=0; and the experts mapped and in paged
  # groups giving the resident ones' bits.
  add_dependencies(nemochonk_e2e_test flyx-cuda)
  add_test(NAME nemochonk_cuda COMMAND nemochonk_e2e_test ${nemochonk_assets} cuda)
  set_tests_properties(nemochonk_cuda PROPERTIES FIXTURES_REQUIRED nemochonk_models LABELS "gpu;golden")
  add_test(NAME nemochonk_cuda_unfused COMMAND nemochonk_e2e_test ${nemochonk_assets} cuda unfused)
  set_tests_properties(nemochonk_cuda_unfused PROPERTIES FIXTURES_REQUIRED nemochonk_models LABELS "gpu;golden")
  add_test(NAME nemochonk_cuda_offload COMMAND nemochonk_e2e_test ${nemochonk_assets} cuda offload)
  set_tests_properties(nemochonk_cuda_offload PROPERTIES FIXTURES_REQUIRED nemochonk_models LABELS "gpu;golden")
  flyx_add_golden_test(golden_cuda_qwen3_gguf ARGS cuda qwen3 ${ASSETS}/tiny_qwen3_gguf.gguf FIXTURES gguf_assets)
  flyx_add_golden_test(golden_cuda_qwen3_gguf_lora ARGS cuda qwen3_lora ${ASSETS}/tiny_qwen3_gguf.gguf
                       ${ASSETS}/peft_qwen3 FIXTURES gguf_assets)
  # A tiny Qwen3 of GGML block weights (tiny_qwen3_gguf.gguf is float32, read as bf16), held to its own plain
  # decoding (golden_quant.json): tree rounds of more than 16 rows on packed weights, a round's GEMMs with 8-bit
  # inputs a part of the rows a launch and its packed head's rows at once, the first 16 rows of each wide lookup
  # round held to plain decoding's logits bit for bit; Q8_0, and Q4_K for the K types' round kernels and the exact
  # activation a file of Q4_K MLPs takes (moe_situ).
  flyx_add_golden_test(golden_cuda_quant_q8_0 ARGS cuda quant ${ASSETS}/quant_Q8_0.gguf FIXTURES gguf_assets)
  flyx_add_golden_test(golden_cuda_quant_q4_k ARGS cuda quant ${ASSETS}/quant_Q4_K.gguf FIXTURES gguf_assets)
  # The Q8_0 file with the exact activation named: every MLP row of its wide rounds on it, as its rounds of 16.
  flyx_add_golden_test(golden_cuda_quant_q8_0_situ_exact ARGS cuda quant ${ASSETS}/quant_Q8_0.gguf
                       ENV FLYX_BACKEND_OPTIONS=moe_situ=exact FIXTURES gguf_assets)
  # The tiny gpt-oss at gpt-oss's head dimension, 64 (tiny_gpt_oss_hd64.gguf), held to its own plain decoding
  # (golden_gpt_oss_plain.json): tree rounds of up to 63 drafts on wide rows, whose rows attn_prep takes to their
  # depths' positions (not the pass kernel it takes for heads of 64 without a tree).
  flyx_add_golden_test(golden_cuda_gpt_oss_hd64 ARGS cuda gpt_oss_plain ${ASSETS}/tiny_gpt_oss_hd64.gguf
                       FIXTURES gguf_assets)
  set_tests_properties(gguf_cuda_unfused gguf_cuda_pdl gguf_cuda_no_pdl gguf_nemotron_h_cuda gguf_cuda_q8_fusion
                       PROPERTIES FIXTURES_REQUIRED gguf_assets)

  # A family of kernels a file (op_test_*.cu), helpers in op_test.cuh, main() in op_test.cu.
  add_executable(cuda_op_test backends/cuda/op_test.cu backends/cuda/op_test_gemm.cu backends/cuda/op_test_blocks.cu
                 backends/cuda/op_test_attention.cu backends/cuda/op_test_gdn.cu backends/cuda/op_test_nvfp4.cu
                 backends/cuda/op_test_head.cu backends/cuda/op_test_sampling.cu backends/cuda/op_test_layers.cu
                 backends/cuda/op_test_rows.cu backends/cuda/op_test_vision.cu
                 backends/cuda/op_test_inkling2.cu backends/cuda/op_test_dspine.cu backends/cuda/op_test_separate.cu
                 backends/cuda/op_test_hybrid.cu backends/cuda/op_test_gpt_oss.cu backends/cuda/op_test_gemma4.cu
                 backends/cuda/op_test_nemotron.cu backends/cuda/op_test_prefill_shapes.cu
                 backends/cuda/op_test_host.cpp backends/cuda/op_test_regions.cpp
                 backends/cuda/op_test_nemochonk_wr.cu backends/cuda/op_test_nemochonk_gdp.cu
                 backends/cuda/op_test_nemochonk_dsa.cu backends/cuda/op_test_nemochonk_moe.cu
                 backends/cuda/op_test_expert_cache.cu backends/cuda/op_test_bf16_experts.cu
                 backends/cuda/op_test_hybrid_bf16.cu
                 $<TARGET_OBJECTS:flyx_cuda_backend_test_obj>)
  if(MSVC)
    # The MSVC INFINITY macro triggers nvcc's overflow warning at every use, as in flyx_cuda_kernels.
    target_compile_options(cuda_op_test PRIVATE --diag-suppress=221)
  endif()
  # flyx_core: core/os, for what the tests ask of the host (op_test_host.cpp).  flyx_cuda_host and the backend's
  # objects: the regions the tests run (op_test_regions.cpp) and the stage lane a gathered prompt pass copies on
  # (runtime/stage_lane.cpp, op_test_nemochonk_moe.cu).
  target_link_libraries(cuda_op_test PRIVATE flyx_cuda_kernels flyx_cuda_cold_cpu flyx_cuda_host flyx_core)
  add_dependencies(cuda_op_test flyx_gemm_tables)  # op_test_gemm.cu reads the generated tables
  set_target_properties(cuda_op_test PROPERTIES CUDA_ARCHITECTURES "${FLYX_CUDA_ARCHS}")
  foreach(shard IN ITEMS gemm blocks attention models gpt_oss hybrid nemochonk)
    add_test(NAME cuda_ops_${shard} COMMAND cuda_op_test --shard ${shard})
  endforeach()
  # The run's long families (test_inkling2_rounds in op_test.cu), which no part has: not a smoke test.
  add_test(NAME cuda_ops_inkling2_rounds COMMAND cuda_op_test --filter inkling2_rounds)
  add_dependencies(inkling2_test flyx-cuda)
  # The CUDA run in parts for parallel GPU slots (inkling2_cuda_<section>, --section) with programmatic dependent
  # launch on in every CUDA load, and inkling2_cuda_no_pdl the whole run with it off (golden_cuda_pdl's and
  # golden_cuda_no_pdl's pair for this stack's kernels): a kernel that reads what the one before it wrote ahead of its
  # wait fails the run's own checks (fused against generic logits, DSpark against plain decoding, cpu_ref).  Whatever
  # the GPU's table makes the default is one of the two: no third registration.  The runs' own variable, not
  # FLYX_BACKEND_OPTIONS: their float64 loads take none of CUDA's options.
  foreach(section IN ITEMS core strata extended layer_major experts_fused experts_mapped wide)
    flyx_register_test(inkling2_cuda_${section} inkling2_test
                       ${inkling2_assets}/cuda/${section} cuda --section ${section})
    set_tests_properties(inkling2_cuda_${section} PROPERTIES ENVIRONMENT FLYX_TEST_CUDA_OPTIONS=pdl=1)
  endforeach()
  flyx_register_test(inkling2_cuda_no_pdl inkling2_test ${inkling2_assets}/cuda_no_pdl cuda)
  set_tests_properties(inkling2_cuda_no_pdl PROPERTIES ENVIRONMENT FLYX_TEST_CUDA_OPTIONS=pdl=0)
  # inkling2_test's --wide-rounds: one sequence's lookup rounds of a wide round's rows (17 to 64) on the fused layers
  # and the generic ones (test_wide_rounds), then the same with each part of an adapter, and four sequences of three
  # DSpark drafts with it (test_lora_wide_rounds): a run of its own beside the runs above, which quick does not take
  # (inkling2_cuda_wide is the whole run's section of that name).
  flyx_register_test(inkling2_cuda_wide_rounds inkling2_test ${inkling2_assets}/cuda_wide_rounds cuda
                     --wide-rounds)
  # inkling2_test's --q8-fusion: Q8_0 attention projections in a prompt pass of 700 rows, which the per-row INT8 GEMM
  # takes under i8_row=2, over binary16 and FP8 K/V caches, the last row's logits fusion=0's (Gate 2; test_q8_fusion)
  flyx_register_test(inkling2_cuda_q8_fusion inkling2_test ${inkling2_assets}/cuda_q8_fusion cuda
                     --q8-fusion)

  add_test(NAME scheduler_cuda COMMAND scheduler_test ${ASSETS}/tiny.flyx cuda)
  set_tests_properties(scheduler_cuda PROPERTIES FIXTURES_REQUIRED assets)
  add_test(NAME scheduler_made_ahead_cuda COMMAND scheduler_test ${ASSETS}/tiny.flyx cuda made-ahead)
  set_tests_properties(scheduler_made_ahead_cuda PROPERTIES FIXTURES_REQUIRED assets)

  flyx_add_golden_test(golden_cuda_nvfp4 ARGS cuda nvfp4)
  # The weights copied from the core's unbuffered reads of the file (FLYX_LOAD_READS=on: every range from the disk,
  # none tested for the file cache) give the same tokens as through the mapping. Each load reads something, no byte
  # twice, and takes every range it begins. Covered: the GGML blocks the tiny Q4_K model packs, a MoE model's
  # expert planes queued ahead of the weights between them (qwen4exp load-reads: every expert byte from the core's
  # reads, at full residency and on the mapped path), and gpt-oss's gate and up stacked at load, a run of each one's
  # rows a staging chunk (gguf load-reads: the same, on the tiny gpt-oss's MXFP4 experts). The bf16 and NVFP4 tiny
  # models make no read: every tensor of theirs is under upload_staged's 1 MiB cut, copied from the mapping.
  flyx_add_golden_test(golden_cuda_quant_q4_k_load_reads ARGS cuda quant ${ASSETS}/quant_Q4_K.gguf
                       FIXTURES gguf_assets ENV FLYX_LOAD_READS=on)
  add_test(NAME qwen4exp_cuda_expert_publish COMMAND qwen4exp_e2e_test ${qwen4exp_assets} cuda expert-publish)
  set_tests_properties(qwen4exp_cuda_expert_publish PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
  add_test(NAME qwen4exp_cuda_load_reads COMMAND qwen4exp_e2e_test ${qwen4exp_assets} cuda load-reads)
  set_tests_properties(qwen4exp_cuda_load_reads PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
  # Gate 2 on the hyper-connections' Q8_0 prefill kernels: a pass of 700 rows, fused against fusion=0 (test_hc_q8_fusion)
  add_test(NAME qwen4exp_cuda_q8_fusion COMMAND qwen4exp_e2e_test ${qwen4exp_assets} cuda q8-fusion)
  set_tests_properties(qwen4exp_cuda_q8_fusion PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
  add_test(NAME gguf_cuda_load_reads COMMAND gguf_e2e_test ${ASSETS} cuda load-reads)
  set_tests_properties(gguf_cuda_load_reads PROPERTIES FIXTURES_REQUIRED gguf_assets LABELS "gpu;golden")
  # the generic implementation of every region (no fused overrides) must pass as well
  flyx_add_golden_test(golden_cuda_unfused ARGS cuda nvfp4 ENV FLYX_BACKEND_OPTIONS=fusion=0)
  flyx_add_golden_test(golden_cuda_pdl ARGS cuda ENV FLYX_BACKEND_OPTIONS=pdl=1)
  flyx_add_golden_test(golden_cuda_no_pdl ARGS cuda ENV FLYX_BACKEND_OPTIONS=pdl=0)
  flyx_add_golden_test(golden_cuda_qwen3 ARGS cuda qwen3 ENV FLYX_BACKEND_OPTIONS=embed=host)
  flyx_add_golden_test(golden_cuda_qwen3_unfused ARGS cuda qwen3 ENV FLYX_BACKEND_OPTIONS=fusion=0)
  flyx_add_golden_test(golden_cuda_qwen3_lora ARGS cuda qwen3_lora ${ASSETS}/tiny_qwen3.flyx ${ASSETS}/peft_qwen3)
  flyx_add_golden_test(golden_cuda_qwen35_lora ARGS cuda qwen35_lora ${ASSETS}/tiny.flyx ${ASSETS}/peft_qwen35)
  flyx_add_golden_test(golden_cuda_qwen35_lora_unfused ARGS cuda qwen35_lora ${ASSETS}/tiny.flyx ${ASSETS}/peft_qwen35
                       ENV FLYX_BACKEND_OPTIONS=fusion=0)
  flyx_add_golden_test(golden_cuda_qwen35_gguf_lora ARGS cuda qwen35_lora ${ASSETS}/tiny_gguf.gguf
                       ${ASSETS}/peft_qwen35 FIXTURES gguf_assets)
  flyx_add_golden_test(golden_cuda_qwen35_head_lora ARGS cuda qwen35_head_lora ${ASSETS}/tiny.flyx
                       ${ASSETS}/peft_qwen35_head)
  flyx_add_golden_test(golden_cuda_qwen35_head_lora_unfused ARGS cuda qwen35_head_lora ${ASSETS}/tiny.flyx
                       ${ASSETS}/peft_qwen35_head ENV FLYX_BACKEND_OPTIONS=fusion=0)
  flyx_add_golden_test(golden_cuda_qwen35_head_zero_lora ARGS cuda qwen35_head_zero_lora ${ASSETS}/tiny.flyx
                       ${ASSETS}/peft_qwen35_head_zero)
  flyx_add_golden_test(golden_cuda_qwen35_gguf_head_lora ARGS cuda qwen35_head_lora ${ASSETS}/tiny_gguf.gguf
                       ${ASSETS}/peft_qwen35_head FIXTURES gguf_assets)
  flyx_add_golden_test(golden_cuda_qwen3_lora_unfused ARGS cuda qwen3_lora ${ASSETS}/tiny_qwen3.flyx
                       ${ASSETS}/peft_qwen3 ENV FLYX_BACKEND_OPTIONS=fusion=0)
  # Its adapters' rank (6, padded to 8) one lane an output: the SwiGLU takes gate's and up's products by default, here
  # lora_up (the same bits).
  flyx_add_golden_test(golden_cuda_qwen3_lora_no_glu ARGS cuda qwen3_lora ${ASSETS}/tiny_qwen3.flyx
                       ${ASSETS}/peft_qwen3 ENV FLYX_BACKEND_OPTIONS=lora_glu=0)
  # The tiny Qwen3's head is not its embedding: the table in host memory by default, here on the GPU.
  flyx_add_golden_test(golden_cuda_qwen3_embed_gpu ARGS cuda qwen3 ENV FLYX_BACKEND_OPTIONS=embed=gpu)
  # Llama without q/k norms: the generic regions too, and its 16 query heads on 2 KV heads on tensor cores for every
  # row.
  flyx_add_golden_test(golden_cuda_llama ARGS cuda llama)
  flyx_add_golden_test(golden_cuda_llama_unfused ARGS cuda llama ENV FLYX_BACKEND_OPTIONS=fusion=0)
  flyx_add_golden_test(golden_cuda_llama_rows_mma ARGS cuda llama ENV FLYX_BACKEND_OPTIONS=rows_attention_from=0)
  # The tiny Llama's NVFP4 copy, held to its own plain decoding: tree rounds past 16 rows on gemm_fp4_rows. On sm_120a
  # its passes of more than 16 rows take NVFP4 inputs by default (rounds bf16 ones), so a prompt in one such pass is
  # held to that decoding with bf16 inputs (--activations bf16).
  flyx_add_golden_test(golden_cuda_llama_nvfp4 ARGS cuda llama_nvfp4)
  flyx_add_golden_test(golden_cuda_llama_nvfp4_unfused ARGS cuda llama_nvfp4 ENV FLYX_BACKEND_OPTIONS=fusion=0)
  # A V-LoRA (the target's own adapters, ABI 43) on every pass: against transformers with it merged, with the generic
  # regions (gate 2) and the verify rows' attention on tensor cores; tree rounds of 31 to 63 drafts give plain
  # decoding's tokens (gate 4); beside NVFP4 linears, held to its own plain decoding.
  flyx_add_golden_test(golden_cuda_llama_lora ARGS cuda llama_lora)
  flyx_add_golden_test(golden_cuda_llama_lora_unfused ARGS cuda llama_lora ENV FLYX_BACKEND_OPTIONS=fusion=0)
  flyx_add_golden_test(golden_cuda_llama_lora_rows_mma ARGS cuda llama_lora
                       ENV FLYX_BACKEND_OPTIONS=rows_attention_from=0)
  flyx_add_golden_test(golden_cuda_llama_nvfp4_lora ARGS cuda llama_nvfp4_lora)
  flyx_add_golden_test(golden_cuda_llama_nvfp4_lora_unfused ARGS cuda llama_nvfp4_lora
                       ENV FLYX_BACKEND_OPTIONS=fusion=0)
  flyx_add_golden_test(golden_cuda_gdn128 ARGS cuda gdn128)
  flyx_add_golden_test(golden_cuda_gdn128_unfused ARGS cuda gdn128 ENV FLYX_BACKEND_OPTIONS=fusion=0)
  flyx_add_golden_test(golden_cuda_window ARGS cuda window)
  flyx_add_golden_test(golden_cuda_causal ARGS cuda causal)
  flyx_add_golden_test(golden_cuda_causal_unfused ARGS cuda causal ENV FLYX_BACKEND_OPTIONS=fusion=0)
  flyx_add_golden_test(golden_cuda_dspine ARGS cuda dspine)
  flyx_add_golden_test(golden_cuda_dspine_unfused ARGS cuda dspine ENV FLYX_BACKEND_OPTIONS=fusion=0)
  flyx_add_golden_test(golden_cuda_dspine_window ARGS cuda dspine_window)
  flyx_add_golden_test(golden_cuda_dspine_nvfp4 ARGS cuda dspine_nvfp4)  # its layers' copies beside NVFP4 weights
  flyx_add_golden_test(golden_cuda_dspine8 ARGS cuda dspine8)  # a block of 8
  flyx_add_golden_test(golden_cuda_eagle4 ARGS cuda eagle4)
  flyx_add_golden_test(golden_cuda_eagle4_unfused ARGS cuda eagle4 ENV FLYX_BACKEND_OPTIONS=fusion=0)
  flyx_add_golden_test(golden_cuda_eagle4_window ARGS cuda eagle4_window)
  flyx_add_golden_test(golden_cuda_eagle4_nvfp4 ARGS cuda eagle4_nvfp4)
  flyx_add_golden_test(golden_cuda_qwen3_eagle4 ARGS cuda qwen3 ${ASSETS}/tiny_qwen3_eagle4.flyx - eagle4)
  flyx_add_golden_test(golden_cuda_dspine1 ARGS cuda dspine1)  # one layer: its cache binary16 beside fp8 ones
  flyx_add_golden_test(golden_cuda_qwen3_dspine ARGS cuda qwen3 ${ASSETS}/tiny_qwen3_dspine.flyx - dspine)
  flyx_add_golden_test(golden_cuda_qwen3_dspine_lora ARGS cuda qwen3_lora ${ASSETS}/tiny_qwen3_dspine.flyx
                       ${ASSETS}/peft_qwen3 dspine)
  flyx_add_golden_test(golden_cuda_dflash ARGS cuda dflash)
  flyx_add_golden_test(golden_cuda_dflash_unfused ARGS cuda dflash ENV FLYX_BACKEND_OPTIONS=fusion=0)
  # a block of 8: batched rounds of two sequences, each drafted alone (no grouped buffers), each its solo rounds
  flyx_add_golden_test(golden_cuda_dflash8 ARGS cuda dflash8)
  flyx_add_golden_test(golden_cuda_qwen3_dflash ARGS cuda qwen3 ${ASSETS}/tiny_qwen3_dflash.flyx - dflash)
  # decode and verification attention on tensor cores for every row (by default only past rows_attention_from keys)
  flyx_add_golden_test(golden_cuda_rows_mma ARGS cuda nvfp4 ENV FLYX_BACKEND_OPTIONS=rows_attention_from=0)
  flyx_add_golden_test(golden_cuda_qwen3_rows_mma ARGS cuda qwen3 ENV FLYX_BACKEND_OPTIONS=rows_attention_from=0)
  # Strata's copies in host memory through the copy ring at 21,000 to 29,600 positions, two to four chunks a copy:
  # staged by DMA and by the stage kernel, copied inline, whole copies, each drafter's rows, two sessions
  # batched and wide lookup rounds, across rewinds and past 4,096 positions: the tokens of the copies on the GPU.
  flyx_add_golden_test(golden_cuda_copy_ring ARGS cuda --copy-ring)
  # Sessions and engines give their device memory back, measured as the device's free memory: that is the whole
  # GPU's, so these run alone (RUN_SERIAL).  Every other GPU test runs beside the others and the CPU tests (ctest
  # -j, as the presets ask): their outputs do not depend on what else runs.
  flyx_add_golden_test(cuda_device_memory ARGS cuda --device-memory SERIAL)
  flyx_add_golden_test(cuda_device_memory_dspine ARGS cuda dspine --device-memory SERIAL)
  flyx_add_golden_test(cuda_device_memory_nvfp4 ARGS cuda nvfp4 --device-memory SERIAL)
  # The sessions' round graphs inside what they lease with the K/V and the low-bit copies in host
  # memory, across auto's switch: a process of its own (the driver keeps the graphs' memory of the one before).
  flyx_add_golden_test(cuda_device_memory_tiers ARGS cuda --device-memory=tiers SERIAL)
  # tree_bench times every width and shape from the same context, the prompt prefilled again before each timing: it
  # exits 1 when a timing's first round starts elsewhere (every one after the first did, each where the last ended).
  add_test(NAME tree_bench_context COMMAND tree_bench ${ASSETS}/tiny_llama.flyx --ctx-at 40 --widths 1,3,7 --rounds 4)
  set_tests_properties(tree_bench_context PROPERTIES FIXTURES_REQUIRED assets)
  add_executable(step4_startup_cuda_test e2e/step4_startup_cuda_test.cpp)
  target_link_libraries(step4_startup_cuda_test PRIVATE flyx_core)
  target_include_directories(step4_startup_cuda_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include
                                 ${CMAKE_BINARY_DIR}/generated)
  add_dependencies(step4_startup_cuda_test flyx_gemm_tables)
  add_test(NAME step4_startup_cuda
           COMMAND step4_startup_cuda_test ${ASSETS}/tiny_qwen3_gguf.gguf ${qwen4exp_assets}/qwen4exp_official_moe.gguf)
  set_tests_properties(step4_startup_cuda PROPERTIES FIXTURES_REQUIRED "gguf_assets;qwen4exp_models")
  get_property(flyx_gpu_tests DIRECTORY PROPERTY TESTS)
  list(REMOVE_ITEM flyx_gpu_tests ${flyx_cpu_tests})
  set_property(TEST ${flyx_gpu_tests} residual_decision vision pixtral_vision pixtral_oracle APPEND PROPERTY LABELS gpu)
  add_executable(tuning_workspace_test backends/cuda/tuning_workspace_test.cpp)
  target_include_directories(tuning_workspace_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include
                             ${CMAKE_BINARY_DIR}/generated)
  add_dependencies(tuning_workspace_test flyx_gemm_tables)
  flyx_register_test(tuning_workspace tuning_workspace_test)
  # The driver's loader threads, named by the backend's first call unless the environment names them: once a process,
  # so a process each.  The third starts CUDA before it asks for the backend: a GPU test.
  flyx_register_test(cuda_module_loading cuda_loader_test module-loading)
  flyx_register_test(cuda_module_loading_given cuda_loader_test module-loading given)
  flyx_register_test(cuda_module_loading_late cuda_loader_test module-loading late)
  set_property(TEST cuda_module_loading_late APPEND PROPERTY LABELS gpu)
endif()

# On Windows these programs read their files by UTF-8 paths as flyx does (a build tree under a user folder named in
# Chinese): the same manifest (flyx_program).
get_property(flyx_dir_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(t IN LISTS flyx_dir_targets)
  get_target_property(flyx_target_type ${t} TYPE)
  if(flyx_target_type STREQUAL "EXECUTABLE")
    flyx_program(${t})
  endif()
endforeach()

# Labels flyx_finish_test_labels cannot infer (the registering functions give golden, gpu_serial, server and tools;
# the CUDA block gpu).  smoke: the golden and GPU tests quick runs too.  quick takes as long as its longest tests,
# golden_cuda_pdl (24 to 30 s) and the seven cuda_ops_<shard> / inkling2_cuda_{core,strata} suites: the others a few
# seconds each, so that they run beside those (the gguf_cuda runs, as long as them or longer, would set quick's time
# instead).  The second architecture against transformers (gate 3, from its .flyx and its GGUF file), and on the GPU
# every kernel but the long families' against float64 (gate 1, sharded into cuda_ops_<shard>), the tiny Qwen3.5 (MTP,
# DFlash2, sampling: gates 3 and 4), Qwen3 against transformers fused and generic (gates 2 and 3), Llama against
# transformers and its NVFP4 copy (NVFP4 on CUDA: gate 3), packed GGML blocks in tree rounds, Inkling-2 (core gates
# 2/3/4 and FP8/StrataFlux, sharded in inkling2_cuda_core and inkling2_cuda_strata; the wider Inkling-2 suites run in
# dev/gpu) and the loader.
set_property(TEST make_assets APPEND PROPERTY LABELS tiny)          # makes the tiny models (no fixture before it)
set_property(TEST gguf_cpu_ref gguf_nemotron_h_cpu_ref APPEND PROPERTY LABELS golden)  # gguf_e2e_test: from GGUF
set_property(TEST golden_cpu_ref_qwen3 golden_cpu_ref_qwen3_gguf APPEND PROPERTY LABELS smoke)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set_property(TEST quickstart_venv APPEND PROPERTY LABELS tools)   # tools/quickstart.sh's environment
endif()
if(TARGET flyx-cuda)
  set_property(TEST gguf_cuda_unfused gguf_cuda_pdl gguf_cuda_no_pdl gguf_nemotron_h_cuda gguf_cuda_q8_fusion
               APPEND PROPERTY LABELS golden)
  set_property(TEST tree_bench_context APPEND PROPERTY LABELS tools)
  set_property(TEST cuda_ops_gemm cuda_ops_blocks cuda_ops_attention cuda_ops_models cuda_ops_gpt_oss cuda_ops_hybrid
                    cuda_ops_nemochonk
                    golden_cuda_pdl golden_cuda_qwen3 golden_cuda_qwen3_unfused golden_cuda_llama
                    golden_cuda_llama_nvfp4 golden_cuda_quant_q4_k inkling2_cuda_core inkling2_cuda_strata
                    cuda_loader cuda_speed_copies elastic_load_cuda vision pixtral_vision residual_decision
                    APPEND PROPERTY LABELS smoke)
endif()
flyx_finish_test_labels()
