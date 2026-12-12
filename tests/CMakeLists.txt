# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
# Tests, laid out like the sources they check:
#   core/tokenizer/      tokenizer vs HuggingFace on recorded cases; its BPE vs the rule on vocabularies made there
#   core/modelfile/      the GGUF reader (the container); make_gguf.py writes the GGUF fixtures with the gguf package;
#                        the .flyx reader on files that are wrong (write_flyx.h writes them)
#   ops/dtype/           GGML block weights as float64 vs the gguf package's decoder
#                        and float weights to Q4_K and IQ4_XS blocks (draft-only experts) read back through it
#   ops/                 the float64 references' sums side by side: each output the bits of its sum alone; DV's
#                        trees, selector table (ops/draft/) and canvas (ops/canvas/) vs the Python reference
#   models/              a model's description from a GGUF file means the one from its .flyx file; DV's description
#                        (blocks, state, programs, the drafter chosen) from the tiny Llama's DV file
#   models/drafters/     the DFlash2 drafter the architectures share: its config, the dense targets that take one
#                        from a GGUF drafter file, drafter files that are refused
#   core/exec/           telemetry (what the server reports to monitors), the request pipeline, a reply's text,
#                        the scheduler (requests taking turns), the C API
#   core/render/         chat templates vs transformers
#   core/speculation/    which round a session launches next (the drafter's widths, lookup rounds)
#   core/plan/           the memory budget (a context shrinks to what fits); the round plans of a drafter that drafts
#                        alone (DV)
#   models/formats/      chat formats: reading replies back; renderers written for a template vs the Jinja engine;
#                        reply grammars
#   backends/cuda/       every CUDA kernel vs the float64 ops (ops/); a DFlash2 drafter's context ring (its slots,
#                        the positions it still holds for rewinds, restores and snapshots); the rings checkpoints
#                        copy (sliding-window layers', the MTP layer's: their slots, what they hold for rewinds)
#   backends/cpu_ref/    the MLP and attention blocks the float64 backend refuses at open, as the CUDA backend does at
#                        load; a session's allocation failed back to its caller
#   e2e/                 the whole engine vs the Python reference (golden; make_tiny.py builds the tiny
#                        models and their golden outputs), and a real model vs transformers; a drafter on a
#                        prompt set vs plain decoding and bifill-dv's references (check_dv.py: its counting and
#                        scoring, and its rounds against the teacher-forced reference's, tested in check_dv_test.py)
#   apps/flyx-server/    the stored responses and the HTTP API (run against a live server)
#   apps/flyx-cli/       the command line's file paths and flags, flyx bench on a prompt set (the tiny model)
#   apps/common/         numbers given on the command line, the drafters fetched beside a model
#   bench/ab/            two builds' records of one prompt set compared answer for answer, round for round
#                        (same_runs.py)
#   python/reference/    the Python reference vs transformers; its DV drafting emits plain decoding's tokens, its
#                        canvas is transformers', the DV runners' results files keep their settings (free and
#                        teacher-forced)
#   python/convert/      the converter: configs and tokenizer pipelines it refuses, a post-processor's prefix; DV's
#                        export and what is refused of it; a DV file's tensors are its sources' (check_dv_convert.py)
#
# Labels (docs/testing.md; the test presets in CMakePresets.json select by them).  Every test has one tier, what it
# needs and so about what it costs:
#   unit    no fixture, no model file: seconds        tiny    the tiny models (make_assets): seconds
#   golden  a whole golden_test or gguf_e2e_test run  tools   a bench or tools script's own test (not the engine's)
# and any of these aspects: gpu (a CUDA device: every test of the CUDA block below, and the ones above it that take
# the CUDA backend too), gpu_serial (the device's free memory measured: runs alone), smoke (a golden or GPU test the
# quick preset runs anyway), dv (DV's, not in production: tests/dv.cmake's, registered with FLYX_TEST_DV alone), server
# (starts flyx serve).  The registering functions below label what they know; flyx_finish_test_labels() (each
# directory's end) gives a test without a tier one (tiny with a fixture, else unit), adds quick (unit and tiny tests
# that need neither the GPU nor DV, and the smoke ones), unsets the shell's settings the test presets clear, and
# refuses the configure where a test breaks these rules.
# The labels it cannot infer are at this file's end.
# Labels are only ever appended (set_property(TEST ... APPEND PROPERTY LABELS ...)): one set elsewhere stays.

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
  set(aspect_labels gpu gpu_serial smoke dv server)
  flyx_test_cleared_env(cleared_env)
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
    set_property(TEST ${t} APPEND PROPERTY ENVIRONMENT_MODIFICATION ${unset})
    get_test_property(${t} LABELS labels)
    if(NOT labels)
      set(labels "")
    endif()
    list(REMOVE_DUPLICATES labels)
    get_test_property(${t} FIXTURES_REQUIRED fixtures)
    get_test_property(${t} FIXTURES_SETUP setups)
    get_test_property(${t} RUN_SERIAL serial)
    # DV's tests are tests/dv.cmake's (labelled dv there): one named as DV's (dv, _dv, dv31_, ...) or needing DV's
    # assets elsewhere would run without FLYX_TEST_DV and in every preset.
    if(NOT "dv" IN_LIST labels AND (t MATCHES "(^|_)dv([0-9_]|$)" OR "dv_assets" IN_LIST fixtures))
      string(APPEND errors "  ${t}: a DV test (by its name or DV's assets) outside tests/dv.cmake\n")
    endif()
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
    if("smoke" IN_LIST labels AND "dv" IN_LIST labels)
      string(APPEND errors "  ${t}: smoke on a DV test (quick runs no DV)\n")
    endif()
    # A slot of the GPU (tests/gpu_resources.json, the presets' resourceSpecFile): CPU tests run beside the GPU's at
    # any -j, the GPU's bounded on their own.  Without a resource spec (no preset) ctest ignores it.  And
    # gpu_preflight before it (the GPU not already in use by another program), which takes no slot itself.
    if("gpu" IN_LIST labels AND NOT "gpu_preflight" IN_LIST setups)
      set_property(TEST ${t} PROPERTY RESOURCE_GROUPS "gpus:1")
      set_property(TEST ${t} APPEND PROPERTY FIXTURES_REQUIRED gpu_preflight)
    endif()
    if("smoke" IN_LIST labels OR (tier MATCHES "^(unit|tiny)$" AND NOT "gpu" IN_LIST labels
                                  AND NOT "dv" IN_LIST labels))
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

function(flyx_add_unit_test target source)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE flyx_core ${ARGN})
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
flyx_add_unit_test(peft_dir_test core/modelfile/peft_dir_test.cpp)
flyx_add_unit_test(hub_test core/hub/hub_test.cpp Threads::Threads)
flyx_add_unit_test(chat_test core/render/chat_test.cpp)
flyx_add_unit_test(document_test core/document/document_test.cpp)
add_test(NAME document_reader COMMAND document_test)
flyx_add_unit_test(tags_test models/formats/tags_test.cpp)
flyx_add_unit_test(qwen35_format_test models/formats/qwen35_test.cpp)
flyx_add_unit_test(harmony_format_test models/formats/harmony_test.cpp)
flyx_add_unit_test(gemma4_format_test models/formats/gemma4_test.cpp)
flyx_add_unit_test(grammar_test models/formats/grammar_test.cpp)
flyx_add_unit_test(xgrammar_local_changes_test third_party/xgrammar/local_changes_test.cpp flyx_xgrammar)
flyx_add_unit_test(telemetry_test core/exec/telemetry_test.cpp)
flyx_add_unit_test(cgroup_memory_test core/os/cgroup_memory_test.cpp)
flyx_add_unit_test(snapshot_store_test core/session/store_test.cpp)
flyx_add_unit_test(parked_edit_test core/session/parked_edit_test.cpp)
flyx_add_unit_test(request_test core/exec/request_test.cpp)
flyx_add_unit_test(reply_text_test core/exec/reply_text_test.cpp)
flyx_add_unit_test(chooser_test core/speculation/chooser_test.cpp)
flyx_add_unit_test(lookup_memory_test core/speculation/lookup_memory_test.cpp)
flyx_add_unit_test(calibrate_test core/speculation/calibrate_test.cpp)
flyx_add_unit_test(round_costs_test core/speculation/round_costs_test.cpp)
flyx_add_unit_test(thinking_budget_test core/exec/thinking_budget_test.cpp)
flyx_add_unit_test(plan_shadow_json_test core/exec/plan_shadow_json_test.cpp)
flyx_add_unit_test(budget_test core/plan/budget_test.cpp)
# The room the end of a unified load leaves its committed sessions, and the device ledger set from it (no model).
flyx_add_unit_test(session_room_test core/plan/session_room_test.cpp)
flyx_register_test(session_room session_room_test)
flyx_add_unit_test(plan_chooser_test core/plan/chooser_test.cpp)
flyx_add_unit_test(joint_fit_test core/plan/joint_fit_test.cpp)
flyx_add_unit_test(memory_size_calculator_test core/plan/memory_size_calculator_test.cpp)
flyx_add_unit_test(expert_touch_test core/plan/expert_touch_test.cpp)
flyx_add_unit_test(work_key_test core/plan/work_key_test.cpp)
flyx_add_unit_test(layer_inputs_test core/plan/layer_inputs_test.cpp)
flyx_add_unit_test(split_passes_test core/plan/split_passes_test.cpp)
flyx_add_unit_test(prefill_passes_test core/plan/prefill_passes_test.cpp)
flyx_add_unit_test(prefill_pricing_test core/plan/prefill_pricing_test.cpp)
flyx_add_unit_test(unified_prefill_pricing_test core/plan/unified_prefill_pricing_test.cpp)
flyx_add_unit_test(residency_pricing_test core/plan/residency_pricing_test.cpp)
flyx_add_unit_test(time_source_test core/plan/time_source_test.cpp)
flyx_add_unit_test(pass_pricer_test core/plan/pass_pricer_test.cpp)
flyx_add_unit_test(move_cost_test core/plan/move_cost_test.cpp)
flyx_add_unit_test(choose_test core/plan/choose_test.cpp)
flyx_add_unit_test(layout_generator_test core/plan/layout_generator_test.cpp)
flyx_add_unit_test(offload_planner_test core/plan/offload_planner_test.cpp)
flyx_add_unit_test(price_test core/plan/price_test.cpp)
flyx_add_unit_test(residency_test core/plan/residency_test.cpp)
flyx_add_unit_test(resource_walk_test core/plan/resource_walk_test.cpp)
flyx_add_unit_test(hand_plan_test core/plan/hand_plan_test.cpp)
flyx_add_unit_test(residency_solver_test core/plan/residency_solver_test.cpp)
flyx_add_unit_test(residency_identity_test core/plan/residency_identity_test.cpp)
flyx_add_unit_test(step_position_pricing_test core/plan/step_position_pricing_test.cpp)
flyx_add_unit_test(host_tier_allocator_test core/plan/host_tier_allocator_test.cpp)
flyx_register_test(host_tier_allocator host_tier_allocator_test)
flyx_add_unit_test(stream_arena_test core/plan/stream_arena_test.cpp)
flyx_add_unit_test(inkling2_manifest_test models/inkling2_manifest_test.cpp)
flyx_add_unit_test(decoder_tree_test models/common/decoder_tree_test.cpp)
flyx_add_unit_test(model_tree_test models/model_tree_test.cpp)
flyx_add_unit_test(step_position_test models/common/step_position_test.cpp)
flyx_add_unit_test(plan_prices_test core/plan/plan_prices_test.cpp)
flyx_add_unit_test(plan_trace_test core/plan/plan_trace_test.cpp)
flyx_add_unit_test(memory_table_test core/plan/memory_table_test.cpp)
flyx_add_unit_test(cold_layer_caps_test core/plan/cold_layer_caps_test.cpp)
flyx_add_unit_test(apply_candidate_test core/exec/apply_candidate_test.cpp)
flyx_add_unit_test(shape_executor_test core/exec/shape_executor_test.cpp)
flyx_register_test(shape_executor shape_executor_test)
flyx_add_unit_test(borrow_atomicity_test core/exec/borrow_atomicity_test.cpp)
flyx_add_unit_test(startup_measurement_test core/exec/startup_measurement_test.cpp)
flyx_add_unit_test(measurement_sink_test core/exec/measurement_sink_test.cpp)
flyx_add_unit_test(unified_execution_loop_test core/exec/unified_execution_loop_test.cpp)
flyx_add_unit_test(plan_allocator_facts_test core/exec/plan_allocator_facts_test.cpp)
flyx_add_unit_test(load_bind_budget_test core/exec/load_bind_budget_test.cpp)
flyx_add_unit_test(prefill_pass_bind_test core/exec/prefill_pass_bind_test.cpp)
flyx_add_unit_test(load_manifests_test core/exec/load_manifests_test.cpp)
flyx_add_unit_test(plan_runtime_test core/exec/plan_runtime_test.cpp)
flyx_add_unit_test(step4_plan_trace_test core/exec/step4_plan_trace_test.cpp)
flyx_add_unit_test(step4_startup_probe e2e/step4_startup_probe.cpp)
flyx_add_unit_test(step4_offline_optimum e2e/step4_offline_optimum.cpp)
flyx_add_unit_test(new_planner_load_test core/exec/new_planner_load_test.cpp)
add_dependencies(new_planner_load_test flyx-cpu_ref)
flyx_add_unit_test(new_planner_replace_test core/exec/new_planner_replace_test.cpp)
add_dependencies(new_planner_replace_test flyx-cpu_ref)
if (MSVC)
  target_link_options(new_planner_replace_test PRIVATE /STACK:8388608)
endif()
flyx_add_unit_test(exec_plan_trace_test core/exec/plan_trace_test.cpp)
flyx_add_unit_test(request_plan_test core/plan/request_plan_test.cpp)
flyx_add_unit_test(pass_width_test core/plan/pass_width_test.cpp)
flyx_add_unit_test(load_fit_test core/plan/load_fit_test.cpp)
flyx_add_unit_test(file_fit_test core/plan/file_fit_test.cpp)
flyx_add_unit_test(prefill_borrow_test core/plan/prefill_borrow_test.cpp)
flyx_add_unit_test(prefill_chunk_test core/exec/prefill_chunk_test.cpp)
flyx_add_unit_test(bench_per_request_width_test core/exec/bench_per_request_width_test.cpp)
add_dependencies(bench_per_request_width_test flyx-cpu_ref)
flyx_add_unit_test(golden_test e2e/golden_test.cpp)
flyx_add_unit_test(gguf_test core/modelfile/gguf_test.cpp)
flyx_add_unit_test(ggml_test ops/dtype/ggml_test.cpp)
flyx_add_unit_test(quantize_test ops/dtype/quantize_test.cpp)
add_test(NAME dtype_quantize COMMAND quantize_test)
flyx_add_unit_test(qwen4exp_ops_test ops/ple/qwen4exp_test.cpp)
add_test(NAME qwen4exp_ops COMMAND qwen4exp_ops_test)
flyx_add_unit_test(direct_file_test core/os/direct_file_test.cpp)
add_test(NAME direct_file COMMAND direct_file_test)
flyx_add_unit_test(load_reads_test core/modelfile/load_reads_test.cpp)
add_test(NAME load_reads COMMAND load_reads_test)
flyx_add_unit_test(packed_rows_test backends/common/packed_rows_test.cpp)
add_test(NAME packed_rows COMMAND packed_rows_test)
flyx_add_unit_test(cpu_ref_open_test backends/cpu_ref/open_test.cpp)
add_dependencies(cpu_ref_open_test flyx-cpu_ref)
add_test(NAME cpu_ref_open COMMAND cpu_ref_open_test)
# ABI 113 on the reference: paged_kv modes and seq_kv_geometry from its own facts (no paged slots).
flyx_add_unit_test(cpu_ref_seq_geometry_test backends/cpu_ref/seq_geometry_test.cpp)
add_dependencies(cpu_ref_seq_geometry_test flyx-cpu_ref)
add_test(NAME cpu_ref_seq_geometry COMMAND cpu_ref_seq_geometry_test)
flyx_add_unit_test(qwen4exp_e2e_test e2e/qwen4exp_test.cpp)
add_dependencies(qwen4exp_e2e_test flyx-cpu_ref)
set(qwen4exp_assets ${CMAKE_BINARY_DIR}/qwen4exp)
add_test(NAME make_qwen4exp COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/e2e/make_qwen4exp.py ${qwen4exp_assets})
set_tests_properties(make_qwen4exp PROPERTIES FIXTURES_SETUP qwen4exp_models LABELS tiny)
add_test(NAME qwen4exp_cpu_ref COMMAND qwen4exp_e2e_test ${qwen4exp_assets})
set_tests_properties(qwen4exp_cpu_ref PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS golden)
# Qwen4's model-private tree and prefill manifest on the tiny fixtures, no speculation (pure CPU, no CUDA).
flyx_add_unit_test(qwen4exp_tree_test models/qwen4exp_tree_test.cpp)
add_test(NAME qwen4exp_tree COMMAND qwen4exp_tree_test ${qwen4exp_assets})
set_tests_properties(qwen4exp_tree PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
flyx_add_unit_test(cold_dot_test backends/cuda/cold_dot_test.cpp)
target_sources(cold_dot_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/cold_dot.cpp
                                     ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/cold_q8.cpp
                                     ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/cold_pool.cpp
                                     ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/cold_work_executor.cpp
                                     ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/hybrid_pool.cpp
                                     ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/expert_path.cpp
                                     ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/expert_profile.cpp)
if(NOT MSVC)
  set_source_files_properties(${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/cold_q8.cpp
                              PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
flyx_register_test(cold_expert_dot cold_dot_test)
# cpu_gate_up_test was removed with the GPU-bits reproduction kernels in Gate 4 (its still-valid
# assertions - the subnormal q8 truncation regression and float64 accuracy checks - moved into
# cold_dot_test).
flyx_add_unit_test(cpu_budget_test core/resources/cpu_budget_test.cpp)
flyx_register_test(cpu_budget cpu_budget_test)
flyx_add_unit_test(prefill_resources_test backends/cuda/prefill_resources_test.cpp Threads::Threads)
flyx_register_test(prefill_resources prefill_resources_test)
flyx_add_unit_test(core_ledger_test core/resources/core_ledger_test.cpp)
flyx_register_test(core_ledger core_ledger_test)
flyx_add_unit_test(hybrid_cache_test backends/cuda/hybrid_cache_test.cpp)
target_sources(hybrid_cache_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/hybrid_cache.cpp
                                         ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/expert_profile.cpp)
flyx_register_test(hybrid_cache hybrid_cache_test)
flyx_add_unit_test(commit_room_test backends/cuda/commit_room_test.cpp)
target_sources(commit_room_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/commit_room.cpp)
flyx_register_test(commit_room commit_room_test)
flyx_add_unit_test(shared_pool_allocator_test backends/cuda/shared_pool_allocator_test.cpp)
target_sources(shared_pool_allocator_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/paged/shared_pool_allocator.cpp)
flyx_register_test(shared_pool_allocator shared_pool_allocator_test)
flyx_add_unit_test(paged_group_offsets_test backends/cuda/paged_group_offsets_test.cpp)
flyx_register_test(paged_group_offsets paged_group_offsets_test)
flyx_add_unit_test(step_spans_test backends/cuda/regions/step_spans_test.cpp)
flyx_register_test(step_spans step_spans_test)
flyx_add_unit_test(step_preflight_test backends/cuda/runtime/paged/step_preflight_test.cpp)
flyx_register_test(step_preflight step_preflight_test)
flyx_add_unit_test(slot_owner_test backends/cuda/runtime/paged/slot_owner_test.cpp)
flyx_register_test(slot_owner slot_owner_test)
# A visit's K/V plane objects against the cache a sequence sizes: slots per plane, ring exact (pure CPU, no CUDA).
flyx_add_unit_test(kv_plane_fit_test backends/cuda/runtime/paged/kv_plane_fit_test.cpp)
flyx_register_test(kv_plane_fit kv_plane_fit_test)
# ABI 113 paged_kv over the slots' one owner: OFF/LIVE/OWNER claims, FLYX_ERR_BUSY, dry pricing, homes (pure CPU).
flyx_add_unit_test(kv_slot_policy_test backends/cuda/runtime/paged/kv_slot_policy_test.cpp Threads::Threads)
flyx_register_test(kv_slot_policy kv_slot_policy_test)
# Where a paged K/V plane or ShortConv window range lives between passes, and where a restore writes it (pure CPU).
flyx_add_unit_test(paged_home_test backends/cuda/runtime/paged/paged_home_test.cpp)
flyx_register_test(paged_home paged_home_test)
flyx_add_unit_test(sums_test ops/sums_test.cpp)
flyx_add_unit_test(dv_tree_test ops/draft/dv_tree_test.cpp)
flyx_add_unit_test(canvas_test ops/canvas/canvas_test.cpp)
flyx_add_unit_test(gguf_models_test models/gguf_test.cpp)
flyx_add_unit_test(dflash2_models_test models/drafters/dflash2_test.cpp)
flyx_add_unit_test(dv_models_test models/dv_test.cpp)
flyx_add_unit_test(llama_models_test models/llama/llama_test.cpp)
flyx_add_unit_test(layer_work_test models/layer_work_test.cpp)
flyx_add_unit_test(gguf_e2e_test e2e/gguf_test.cpp)
flyx_add_unit_test(vision_test e2e/vision_test.cpp)
add_dependencies(vision_test flyx-cpu_ref)
if(TARGET flyx-cuda)
  add_dependencies(vision_test flyx-cuda)
endif()
flyx_add_unit_test(inkling2_test e2e/inkling2_test.cpp)
if(MSVC)
  target_link_options(inkling2_test PRIVATE /STACK:8388608)
endif()
flyx_add_unit_test(strata_copy_bytes_test e2e/strata_copy_bytes_test.cpp)  # strata_copy_bytes_cuda: the GPU's tests
flyx_add_unit_test(runtime_estimate_test e2e/runtime_estimate_test.cpp)  # runtime_estimate_cuda: the GPU's tests
add_dependencies(inkling2_test flyx-cpu_ref)
# Each run writes the models it reads: a directory of its own, so the two can run at once (ctest -j).
flyx_register_test(inkling2_cpu_ref inkling2_test ${CMAKE_BINARY_DIR}/inkling2_assets/cpu_ref cpu_ref)
set_tests_properties(inkling2_cpu_ref PROPERTIES FIXTURES_SETUP inkling2_models)
flyx_add_py_test(inkling2_vision_reference ${CMAKE_CURRENT_SOURCE_DIR}/e2e/inkling2_vision.py
                 ARGS ${CMAKE_BINARY_DIR}/inkling2_assets/cpu_ref FIXTURES inkling2_models)

flyx_add_unit_test(sampling_defaults_test apps/common/sampling_defaults_test.cpp)
target_sources(sampling_defaults_test PRIVATE ${CMAKE_SOURCE_DIR}/apps/common/sampling_defaults.cpp)
flyx_register_test(sampling_defaults sampling_defaults_test)

add_executable(numbers_test apps/common/numbers_test.cpp ${CMAKE_SOURCE_DIR}/apps/common/numbers.cpp)
target_include_directories(numbers_test PRIVATE ${CMAKE_SOURCE_DIR})
add_executable(model_source_test apps/common/model_source_test.cpp ${CMAKE_SOURCE_DIR}/apps/common/model_source.cpp
               ${CMAKE_SOURCE_DIR}/apps/common/engine_flags.cpp ${CMAKE_SOURCE_DIR}/apps/common/numbers.cpp
               ${CMAKE_SOURCE_DIR}/apps/common/sampling_defaults.cpp)
target_link_libraries(model_source_test PRIVATE flyx_core)
add_executable(known_drafters_test apps/common/known_drafters_test.cpp ${CMAKE_SOURCE_DIR}/apps/common/model_source.cpp)
target_link_libraries(known_drafters_test PRIVATE flyx_core)
add_executable(pick_tier_test apps/common/pick_tier_test.cpp ${CMAKE_SOURCE_DIR}/apps/common/model_source.cpp)
target_link_libraries(pick_tier_test PRIVATE flyx_core)
add_executable(drafter_speeds_test apps/flyx-server/drafter_speeds_test.cpp ${CMAKE_SOURCE_DIR}/apps/flyx-server/drafter_speeds.cpp)
target_link_libraries(drafter_speeds_test PRIVATE flyx_core)
add_executable(hub_search_test apps/flyx-server/hub_search_test.cpp ${CMAKE_SOURCE_DIR}/apps/flyx-server/hub_search.cpp)
target_link_libraries(hub_search_test PRIVATE flyx_core Threads::Threads)
add_executable(strata_snapshot_test backends/cuda/strata_snapshot_test.cpp)
target_include_directories(strata_snapshot_test PRIVATE ${CMAKE_SOURCE_DIR})
add_executable(draft_ring_test backends/cuda/draft_ring_test.cpp)
target_include_directories(draft_ring_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
add_executable(window_ring_test backends/cuda/window_ring_test.cpp)
target_include_directories(window_ring_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
add_executable(probe_routes_test backends/cuda/probe_routes_test.cpp)
target_include_directories(probe_routes_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
add_executable(moe_pairs16_test backends/cuda/moe_pairs16_test.cpp)
target_include_directories(moe_pairs16_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
add_executable(strata_profile_test backends/cuda/strata_profile_test.cpp
               ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/strata_profile.cpp)
target_include_directories(strata_profile_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
add_executable(copy_calendar_test backends/cuda/copy_calendar_test.cpp)
target_include_directories(copy_calendar_test PRIVATE ${CMAKE_SOURCE_DIR})
flyx_add_unit_test(working_set_test backends/cuda/working_set_test.cpp Threads::Threads)
flyx_add_unit_test(file_reads_test backends/cuda/file_reads_test.cpp)
target_sources(working_set_test PRIVATE ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/working_set.cpp)
add_executable(gemm_q8_tma_probe_test backends/cuda/gemm_q8_tma_probe_test.cpp)
target_include_directories(gemm_q8_tma_probe_test PRIVATE ${CMAKE_SOURCE_DIR})
add_executable(host_link_test backends/cuda/host_link_test.cpp
                              ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/host_link.cpp)
target_include_directories(host_link_test PRIVATE ${CMAKE_SOURCE_DIR} backends/cuda/host_link_mock)
target_link_libraries(host_link_test PRIVATE Threads::Threads)
add_executable(response_store_test apps/flyx-server/response_store_test.cpp)
target_include_directories(response_store_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(response_store_test PRIVATE Threads::Threads)
add_executable(request_log_test apps/flyx-server/request_log_test.cpp ${CMAKE_SOURCE_DIR}/apps/flyx-server/request_log.cpp)
target_include_directories(request_log_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(request_log_test PRIVATE flyx_core Threads::Threads)
add_executable(agent_launch_test apps/flyx-server/agent_launch_test.cpp ${CMAKE_SOURCE_DIR}/apps/flyx-server/agent_launch.cpp)
target_include_directories(agent_launch_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party)
add_executable(gpu_apps_test apps/flyx-server/gpu_apps_test.cpp ${CMAKE_SOURCE_DIR}/apps/flyx-server/gpu_apps.cpp)
target_include_directories(gpu_apps_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(gpu_apps_test PRIVATE flyx_core)
add_executable(http_util_test apps/flyx-server/http_util_test.cpp
                              ${CMAKE_SOURCE_DIR}/apps/flyx-server/http_util.cpp
                              ${CMAKE_SOURCE_DIR}/apps/flyx-server/model_host.cpp
                              ${CMAKE_SOURCE_DIR}/apps/common/sampling_defaults.cpp
                              ${CMAKE_SOURCE_DIR}/apps/flyx-server/request_log.cpp
                              ${CMAKE_SOURCE_DIR}/apps/flyx-server/drafter_speeds.cpp
                              ${CMAKE_SOURCE_DIR}/apps/common/model_source.cpp
                              ${CMAKE_SOURCE_DIR}/apps/common/numbers.cpp)
target_include_directories(http_util_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(http_util_test PRIVATE flyx_core Threads::Threads)

add_library(flyx-test-host-kv SHARED core/session/backend_adapter.cpp)
target_include_directories(flyx-test-host-kv PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_target_properties(flyx-test-host-kv PROPERTIES PREFIX "lib")
flyx_add_unit_test(backend_errors_test core/exec/backend_errors_test.cpp flyx-test-host-kv)
flyx_register_test(backend_errors backend_errors_test)
set_tests_properties(backend_errors PROPERTIES TIMEOUT 30)
flyx_add_unit_test(ple_recovery_test core/session/ple_recovery_test.cpp flyx-test-host-kv)
add_dependencies(ple_recovery_test flyx-cpu_ref)
add_test(NAME ple_recovery_cpu COMMAND ple_recovery_test ${qwen4exp_assets}/qwen4exp_parent.gguf cpu_ref)
set_tests_properties(ple_recovery_cpu PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS golden)
flyx_add_unit_test(session_budget_test core/session/budget_test.cpp flyx-test-host-kv)
add_dependencies(session_budget_test flyx-cpu_ref)
flyx_add_unit_test(generation_test core/exec/generation_test.cpp flyx-test-host-kv)
add_dependencies(generation_test flyx-cpu_ref)
flyx_add_unit_test(elastic_load_test core/exec/elastic_load_test.cpp flyx-test-host-kv)
add_dependencies(elastic_load_test flyx-cpu_ref)
# Its main runner is one function whose blocks MSVC gives each its own stack slots (about 870 KB, an Engine in
# most): a load called from it overran Windows' 1 MB default stack (0xC00000FD), where Linux gives 8 MB; 8 MB here too.
if(MSVC)
  target_link_options(elastic_load_test PRIVATE /STACK:8388608)
endif()
flyx_add_unit_test(speed_copies_test core/exec/speed_copies_test.cpp flyx-test-host-kv)
add_dependencies(speed_copies_test flyx-cpu_ref)
flyx_add_unit_test(plans_test core/plan/plans_test.cpp)
flyx_add_unit_test(scheduler_test core/exec/scheduler_test.cpp flyx-test-host-kv)
# A model switch in flyx serve's host: the server's model host and model sources over the tiny model.
flyx_add_unit_test(model_host_test apps/flyx-server/model_host_test.cpp flyx-test-host-kv)
target_sources(model_host_test PRIVATE ${CMAKE_SOURCE_DIR}/apps/flyx-server/model_host.cpp
                                       ${CMAKE_SOURCE_DIR}/apps/common/sampling_defaults.cpp
                                       ${CMAKE_SOURCE_DIR}/apps/common/model_source.cpp
                                       ${CMAKE_SOURCE_DIR}/apps/common/numbers.cpp
                                       ${CMAKE_SOURCE_DIR}/apps/flyx-server/drafter_speeds.cpp)
add_dependencies(model_host_test flyx-cpu_ref)

add_executable(capi_test core/exec/capi_test.cpp ${CMAKE_SOURCE_DIR}/core/exec/capi.cpp)
target_compile_definitions(capi_test PRIVATE FLYX_BUILDING)
target_link_libraries(capi_test PRIVATE flyx_core)

# Tiny random model (BF16 and an NVFP4 copy) + golden outputs from the Python
# reference (needs torch, transformers, tokenizers, safetensors).  Generated
# once per build tree.  DV's (make_tiny.py --group dv) are tests/dv.cmake's.
set(ASSETS ${CMAKE_BINARY_DIR}/assets)
add_test(NAME make_assets
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/e2e/make_tiny.py ${ASSETS} --group core)
set_tests_properties(make_assets PROPERTIES FIXTURES_SETUP assets)
# The tiny models again as GGUF files, and random blocks of every GGML block
# type with what the gguf package (a test dependency) decodes them to.
add_test(NAME make_gguf_assets
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/core/modelfile/make_gguf.py ${ASSETS})
set_tests_properties(make_gguf_assets PROPERTIES FIXTURES_REQUIRED assets FIXTURES_SETUP gguf_assets)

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
# The tiny models from their GGUF files: the golden outputs, drafting, sampling, reuse.
add_test(NAME gguf_cpu_ref COMMAND gguf_e2e_test ${ASSETS} cpu_ref)
flyx_add_golden_test(golden_cpu_ref_qwen3_gguf ARGS cpu_ref qwen3 ${ASSETS}/tiny_qwen3_gguf.gguf FIXTURES gguf_assets)
# The tiny Qwen3.5 of GGUF (each head's gate rows after its q rows, value heads tiled) with a PEFT LoRA adapter in
# Hugging Face's layout beside it (--lora), against transformers with it merged.
flyx_add_golden_test(golden_cpu_ref_qwen35_gguf_lora ARGS cpu_ref qwen35_lora ${ASSETS}/tiny_gguf.gguf
                     ${ASSETS}/peft_qwen35 FIXTURES gguf_assets)
# The same GGUF file with a PEFT LoRA adapter beside it (--lora), against transformers with it merged.
flyx_add_golden_test(golden_cpu_ref_qwen3_gguf_lora ARGS cpu_ref qwen3_lora ${ASSETS}/tiny_qwen3_gguf.gguf
                     ${ASSETS}/peft_qwen3 FIXTURES gguf_assets)
set_tests_properties(gguf_reader flyx_pack ggml_blocks gguf_models dflash2_models gguf_qwen2_nfc gguf_qwen2_none
                     gguf_gemma4_tok flyx_gemma4_tok gguf_cpu_ref
                     PROPERTIES FIXTURES_REQUIRED gguf_assets)

flyx_add_py_test(dspine_reference ${CMAKE_SOURCE_DIR}/tests/python/reference/dspine_test.py ARGS ${ASSETS} FIXTURES assets)
flyx_add_py_test(eagle4_reference ${CMAKE_SOURCE_DIR}/tests/python/reference/eagle4_test.py ARGS ${ASSETS} FIXTURES assets)
flyx_add_py_test(draft_reference ${CMAKE_SOURCE_DIR}/tests/python/reference/draft_test.py ARGS ${ASSETS} FIXTURES assets)
flyx_add_py_test(reference_vs_transformers ${CMAKE_SOURCE_DIR}/tests/python/reference/check_vs_hf.py
                 ARGS ${ASSETS}/hf_target ${ASSETS}/tiny.flyx FIXTURES assets)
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
flyx_add_py_test(cli_usage ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-cli/usage.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets)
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
flyx_add_py_test(server_hardening ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/hardening.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 120)
flyx_add_py_test(queued_request_log ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/queued_request_log.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS}/tiny.flyx FIXTURES assets TIMEOUT 90)
flyx_add_py_test(stream_cancel_log ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/stream_cancel_log.py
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
                                     ${CMAKE_SOURCE_DIR}/tests/core/render/templates)
# The tokenizer's BPE against the rule a pass per merge, and the .flyx reader on wrong files: on files the tests
# write themselves (no model, no Python).
add_test(NAME bpe_merges COMMAND merge_test ${CMAKE_BINARY_DIR})
add_test(NAME flyx_reader COMMAND flyx_format_test ${CMAKE_BINARY_DIR})
# Models named as the Hugging Face Hub names them: fetching from a fake Hub on this machine, and a
# DFlash2 drafter read from its authors' directory as python/convert writes it.
add_test(NAME hub COMMAND hub_test)
set_tests_properties(hub PROPERTIES SKIP_RETURN_CODE 77)
flyx_add_py_test(hub_concurrent ${CMAKE_CURRENT_SOURCE_DIR}/core/hub/check_concurrent_fetch.py
                 ARGS $<TARGET_FILE:hub_test> SKIP_RETURN_CODE 77 TIMEOUT 90)
add_test(NAME drafter_dir COMMAND drafter_dir_test ${ASSETS})
set_tests_properties(drafter_dir PROPERTIES FIXTURES_REQUIRED gguf_assets)
add_test(NAME peft_dir COMMAND peft_dir_test)

# Numbers on the command line: all of the text a number, inside what the option takes.
add_test(NAME flag_numbers COMMAND numbers_test)
# The DSpark drafter published beside a model, taken by default: beside a GGUF on disk, and in its repository (a
# Hugging Face cache read offline).
flyx_register_test(model_source model_source_test ${CMAKE_BINARY_DIR}/inkling2_assets/cpu_ref)
set_tests_properties(model_source PROPERTIES FIXTURES_REQUIRED inkling2_models)
flyx_add_py_test(auto_dspark_fetch ${CMAKE_CURRENT_SOURCE_DIR}/apps/common/auto_dspark_fetch.py
                 ARGS $<TARGET_FILE:flyx-cli> ${CMAKE_BINARY_DIR}/inkling2_assets/cpu_ref FIXTURES inkling2_models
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
# Gemma 4's replies read back, and the chat of its own template: its thinking marks, its reply tokens and grammar.
add_test(NAME chat_gemma4 COMMAND gemma4_format_test ${CMAKE_SOURCE_DIR}/tests/core/render/templates/gemma4.jinja)
# Qwen3.5's own renderer against the Jinja engine on generated conversations, and its calls read back.
add_test(NAME chat_qwen35 COMMAND qwen35_format_test ${ASSETS}/tiny.flyx
                                  ${CMAKE_SOURCE_DIR}/tests/core/render/templates/qwen3.5.jinja)
# Reply grammars (tool_choice, response_format) in both call languages and in Gemma 4's, on the tiny model's tokenizer.
add_test(NAME reply_grammars COMMAND grammar_test ${ASSETS}/tiny.flyx)
flyx_register_test(xgrammar_local_changes xgrammar_local_changes_test)
add_test(NAME telemetry COMMAND telemetry_test)
add_test(NAME cgroup_memory COMMAND cgroup_memory_test)
add_test(NAME snapshot_store COMMAND snapshot_store_test)
add_test(NAME strata_snapshot COMMAND strata_snapshot_test)
flyx_register_test(draft_ring draft_ring_test)
flyx_register_test(window_ring window_ring_test)
flyx_register_test(probe_routes probe_routes_test)
flyx_register_test(moe_pairs16 moe_pairs16_test)
flyx_register_test(strata_profile strata_profile_test)
flyx_register_test(copy_calendar copy_calendar_test)
flyx_register_test(working_set working_set_test)
flyx_register_test(file_reads file_reads_test)
flyx_register_test(gemm_q8_tma_probe gemm_q8_tma_probe_test)
# The exact expert selection and alignment checks use plain host data.
add_executable(exact_expert_split_host_test backends/cuda/exact_expert_split_test.cpp)
target_include_directories(exact_expert_split_host_test PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
flyx_register_test(exact_expert_split_host exact_expert_split_host_test)
flyx_register_test(host_link host_link_test)
add_test(NAME parked_edit COMMAND parked_edit_test ${ASSETS}/tiny.flyx)
set_tests_properties(parked_edit PROPERTIES FIXTURES_REQUIRED assets)
add_test(NAME response_store COMMAND response_store_test)
add_test(NAME request_log COMMAND request_log_test)
add_test(NAME agent_launch COMMAND agent_launch_test)
add_test(NAME gpu_apps COMMAND gpu_apps_test)
add_test(NAME http_util COMMAND http_util_test)
# Which round next: the drafter's widths by acceptance, lookup rounds, the rest after a poor one (no model).
add_test(NAME round_chooser COMMAND chooser_test)
# A long prompt's lookup index that host memory refuses: no lookup rounds, nothing thrown to the scheduler (no model).
add_test(NAME lookup_memory COMMAND lookup_memory_test)
# Round costs timed at load at two contexts: what a device takes, not what another program's work made them (no model).
add_test(NAME round_costs_plausible COMMAND calibrate_test)
# Round costs learned from the rounds read, and the controller choosing by them at the context (no model).
add_test(NAME round_costs_learned COMMAND round_costs_test)
# A reply's thinking counted, and closed by the format's marker once the budget is spent (no model).
add_test(NAME thinking_budget COMMAND thinking_budget_test)
# The shadow record's JSON omits P0's empty candidate fields and emits them when populated (no model, no GPU).
add_test(NAME plan_shadow_json COMMAND plan_shadow_json_test)
# The memory budget: a context the caller did not ask for shrinks to what fits (no model, no GPU).
add_test(NAME memory_budget COMMAND budget_test)
# The per-request plan chooser's cost model: candidates' rounds and whole requests on their own layouts (no model).
add_test(NAME plan_chooser COMMAND plan_chooser_test ${CMAKE_SOURCE_DIR}/tests/core/plan/calibration_corpus.txt)
# The load's joint fit of expert residency and the session's K/V: copies kept on the GPU where they save the rounds
# more link bytes than the experts they displace (no model, no GPU).
add_test(NAME joint_fit COMMAND joint_fit_test)
# L2 byte model: MemorySizeCalculator byte truth (pure CPU, no CUDA).
add_test(NAME memory_size_calculator COMMAND memory_size_calculator_test)
# L1 expert touch source, work key, plan-to-layer inputs, pass splitting (pure CPU, no CUDA).
add_test(NAME expert_touch COMMAND expert_touch_test)
add_test(NAME work_key COMMAND work_key_test)
add_test(NAME layer_inputs COMMAND layer_inputs_test)
add_test(NAME split_passes COMMAND split_passes_test)
# The unified prefill pass list (positions, cuts, limits, first-pass bind once, epoch recompute; pure CPU, no CUDA).
add_test(NAME prefill_passes COMMAND prefill_passes_test)
# Prefill candidate pricing over a work's real passes (fenced peaks, summed flows, one move-in; pure CPU, no CUDA).
add_test(NAME prefill_pricing COMMAND prefill_pricing_test)
add_test(NAME unified_prefill_pricing COMMAND unified_prefill_pricing_test)
# The residency solver comparing candidates by their quotes over every pass (fence flips, one move-in, refused callbacks; pure CPU).
add_test(NAME residency_pricing COMMAND residency_pricing_test)
add_test(NAME time_source COMMAND time_source_test)
add_test(NAME pass_pricer COMMAND pass_pricer_test)
add_test(NAME move_cost COMMAND move_cost_test)
add_test(NAME choose COMMAND choose_test)
add_test(NAME layout_generator COMMAND layout_generator_test)
add_test(NAME offload_planner COMMAND offload_planner_test)
add_test(NAME price COMMAND price_test)
add_test(NAME residency COMMAND residency_test)
add_test(NAME resource_walk COMMAND resource_walk_test)
add_test(NAME hand_plan COMMAND hand_plan_test ${CMAKE_SOURCE_DIR}/tools/plans)
add_test(NAME residency_solver COMMAND residency_solver_test ${CMAKE_SOURCE_DIR}/tools/plans)
add_test(NAME residency_identity COMMAND residency_identity_test)
add_test(NAME step_position_pricing COMMAND step_position_pricing_test)
add_test(NAME stream_arena COMMAND stream_arena_test ${CMAKE_SOURCE_DIR}/tools/plans)
add_test(NAME inkling2_manifest COMMAND inkling2_manifest_test)
add_test(NAME decoder_tree COMMAND decoder_tree_test)
add_test(NAME model_tree COMMAND model_tree_test ${CMAKE_SOURCE_DIR}/tools/plans)
add_test(NAME step_position COMMAND step_position_test)
add_test(NAME plan_prices COMMAND plan_prices_test)
add_test(NAME plan_trace COMMAND plan_trace_test)
# The single concrete L2 MemoryTable quote contract (pure CPU, no CUDA).
add_test(NAME memory_table COMMAND memory_table_test)
add_test(NAME cold_layer_caps COMMAND cold_layer_caps_test)
# The L4 apply_candidate entry skeleton: applied/rejected/return_later/isolated (pure CPU, no CUDA).
add_test(NAME apply_candidate COMMAND apply_candidate_test)
# Borrow/return atomicity fault matrix (Track D): every borrow/return change
# through L4 ends in exactly one of the four states (pure CPU, no CUDA).
add_test(NAME borrow_atomicity COMMAND borrow_atomicity_test)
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
add_test(NAME startup_measurement COMMAND startup_measurement_test)
add_test(NAME measurement_sink COMMAND measurement_sink_test)
add_test(NAME plan_runtime COMMAND plan_runtime_test)
add_test(NAME step4_plan_trace COMMAND step4_plan_trace_test)
add_test(NAME step4_offline_optimum COMMAND step4_offline_optimum)
# PR 4 Step A straight-line new-planner load behind FLYX_USE_NEW_PLANNER (pure CPU, no CUDA).
add_test(NAME new_planner_load COMMAND new_planner_load_test)
# PR 4 Step B Part 2 in-place placement replacement P7 behind FLYX_USE_NEW_PLANNER (pure CPU, no CUDA).
add_test(NAME new_planner_replace COMMAND new_planner_replace_test)
# PR 4 Step B plan trace (Section 8 load & residency JSONL records, pure CPU, no CUDA).
add_test(NAME exec_plan_trace COMMAND exec_plan_trace_test)
# A request's plan: a request priced on two plans by its prefill passes' and decode rounds' link bytes, and the rule
# that moves to the faster one where it pays for the move (no model, no GPU).
add_test(NAME request_plan COMMAND request_plan_test)
# Prefill passes against resident experts: the reference requests (a turn's fresh prompt and reply) priced on each split
# and pass width the load can take, the cheapest kept (no model, no GPU).
add_test(NAME pass_width COMMAND pass_width_test)
# The load's cost fit where cold experts run on the CPU path: the split and pass rows a request of the context runs
# fastest on, a short request's decode and prompt kept within the bar (no model, no GPU).
add_test(NAME load_fit COMMAND load_fit_test)
# The model library's fit for a file not yet fetched: Qwen4-35B-A3B's real split files (its n-gram table found by its
# file's header, kept in host memory or mapped from the disk; the weights past the GPU in host memory) on 16 GB cards
# with 32 and 64 GB of RAM (no model, no GPU).
add_test(NAME file_fit COMMAND file_fit_test)
# Prefill borrows: temporarily borrowing cold resident experts during prefill to widen passes, priced with separate borrow
# and return rates, workspace alloc/free overhead, host budget, and kJointTie (no model, no GPU).
add_test(NAME prefill_borrow COMMAND prefill_borrow_test)
# The rows of a prefill pass of an automatic size: by the memory the weights leave and the model's MoE blocks (no
# model, no GPU).
add_test(NAME prefill_chunk COMMAND prefill_chunk_test)
# The round plans: a drafter whose state follows its own rounds (DV) beside plain decoding's and lookup's (pinned:
# alone) where the backend runs them, else as without it.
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
add_test(NAME vision COMMAND vision_test)
set_tests_properties(vision PROPERTIES WORKING_DIRECTORY "$<TARGET_FILE_DIR:vision_test>")
# The target's own adapters (a V-LoRA, ABI 43) from the tiny Llama's V-LoRA files (models/llama): on every linear of
# every layer, their rank and scale; headers and tensors that do not fit refused.  nodv: without tiny_llama_dv_lora.flyx
# (DV's assets: llama_models_dv in tests/dv.cmake runs the rest).
add_test(NAME llama_models COMMAND llama_models_test ${ASSETS} nodv)
# Per-layer layer_work formulas beside each layer kind's model code (CPU-only).
add_test(NAME layer_work COMMAND layer_work_test)
# A V-LoRA alone (scale 0.5): its tensors are export_dv.py --vlora's (bifill-dv's checkpoint's, byte for byte), as the
# reference loads them.
flyx_add_py_test(lora_convert ${CMAKE_SOURCE_DIR}/tests/python/convert/check_dv_convert.py PY_FLAGS -I
                 ARGS ${ASSETS}/tiny_llama_lora.flyx ${ASSETS}/dv_tiny/export_vlora --vlora ${ASSETS}/dv_tiny/vlora16.pt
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
# flyx bench --prompts per-request controls (CPU-only side lane): "prefill_chunk" and "prefix_reuse" parsed with
# line numbers, recorded per prompt, bad values refused before anything runs.
flyx_add_py_test(bench_per_request_width_cli ${CMAKE_SOURCE_DIR}/tests/apps/flyx-cli/bench_per_request_width_test.py
                 ARGS $<TARGET_FILE:flyx-cli> ${ASSETS} ${CMAKE_SOURCE_DIR}/tests/core/render/templates/qwen3.5.jinja
                 FIXTURES assets)
# The same where a chat without thinking carries a reply grammar (the tiny Inkling-2 model inkling2_cpu_ref writes):
# every prompt of the set keeps its grammar until it runs, and its reply is held to it.
flyx_add_py_test(bench_prompts_grammar ${CMAKE_SOURCE_DIR}/tests/apps/flyx-cli/bench_prompts_grammar_test.py
                 ARGS $<TARGET_FILE:flyx-cli> ${CMAKE_BINARY_DIR}/inkling2_assets/cpu_ref/tiny_inkling2_bf16.gguf
                 FIXTURES inkling2_models)
# Two builds' flyx bench --prompts records of one command: the same answers and rounds over the prompts both hold, and
# what fails (bench/ab/same_runs.py; records made up, no model).
flyx_add_py_test(same_runs ${CMAKE_SOURCE_DIR}/tests/bench/ab/same_runs_test.py)
# Such records' rounds by what they were, their times from the gaps between the host's reads, several runs at the
# costs they share, and the records refused (bench/ab/rounds_by_kind.py; records made up, no model).
flyx_add_py_test(rounds_by_kind ${CMAKE_SOURCE_DIR}/tests/bench/ab/rounds_by_kind_test.py)
# bench/tiers/tiers_table.py's table, --recommended JSON and --fit card table on an output directory made up (no
# model): a mismatched drafter excluded and refused, a workload timing no decode a failure, each card's pick.
flyx_add_py_test(tiers_table ${CMAKE_SOURCE_DIR}/tests/bench/tiers/tiers_table_test.py)
# bench/tiers/host_ram.py on a /proc and cgroup made up: the RAM flyx counts as available, a cgroup's limits (v2 and its
# ancestors, memory.high, v1) included, and the --ram-reserve that leaves fit half of a RAM size.
flyx_add_py_test(host_ram ${CMAKE_SOURCE_DIR}/tests/bench/tiers/host_ram_test.py)
flyx_add_py_test(dashboard_syntax ${CMAKE_CURRENT_SOURCE_DIR}/apps/flyx-server/dashboard_syntax.py SKIP_RETURN_CODE 77)
flyx_add_py_test(layering ${CMAKE_SOURCE_DIR}/tools/check_layering.py ARGS ${CMAKE_SOURCE_DIR})
flyx_add_py_test(numerics ${CMAKE_SOURCE_DIR}/tools/check_numerics.py ARGS ${CMAKE_SOURCE_DIR})
flyx_add_py_test(docs ${CMAKE_SOURCE_DIR}/tools/check_docs.py ARGS ${CMAKE_SOURCE_DIR})
flyx_add_py_test(check_glibc ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_glibc_test.py LABELS tools smoke)
flyx_add_py_test(plan_calibrate ${CMAKE_CURRENT_SOURCE_DIR}/tools/plan_calibrate_test.py LABELS tools smoke)
# tools/check_ptx.py's scan on PTX the test writes (a read no path has written found, the reads some path has written
# not) and its PTX commands from a build tree's compile command: no toolkit.  The scan of a build is docs/testing.md's.
flyx_add_py_test(check_ptx ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_ptx_test.py LABELS tools smoke)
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
if(UNIX)
  flyx_add_py_test(drafter_captures ${CMAKE_CURRENT_SOURCE_DIR}/bench/drafter_captures.py)
  flyx_add_py_test(external_comparisons ${CMAKE_CURRENT_SOURCE_DIR}/bench/external_comparisons.py)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  flyx_add_py_test(quickstart_venv ${CMAKE_CURRENT_SOURCE_DIR}/tools/quickstart_venv.py)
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
# Rounds of several sessions of more than FLYX_MAX_ROWS rows in all: the engine plans by the backend's batch_rows.
add_test(NAME scheduler_wide_rounds COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref wide-rounds)
# Raw prompts of different clients (the same text, or one extending another's) each run to their own end; a shared
# conversation id replaces.
flyx_register_test(scheduler_raw_clients scheduler_test ${ASSETS}/tiny.flyx cpu_ref raw-clients)
add_test(NAME scheduler_interrupted_prewarm COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref interrupted-prewarm)
add_test(NAME scheduler_reassigned_prewarm COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref reassigned-prewarm)
add_test(NAME scheduler_repeated_prewarm COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref repeated-prewarm)
add_test(NAME scheduler_marked_system COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref marked-system)
add_test(NAME scheduler_session_keys COMMAND scheduler_test ${ASSETS}/tiny.flyx cpu_ref session-keys)
add_test(NAME session_host_budget COMMAND session_budget_test ${ASSETS}/tiny.flyx)
# A model switch loads the new model once the old one is closed, not once nobody holds it: the last request lets go
# of it on its own thread while the backend's close is held up there, and the backend holds one model at a time.
flyx_register_test(model_host model_host_test ${ASSETS}/tiny.flyx)
add_test(NAME generation_edges COMMAND generation_test ${ASSETS}/tiny.flyx)
flyx_register_test(elastic_load elastic_load_test ${ASSETS}/tiny.flyx)
# Per-request plans on the tiny Inkling-2 MoE model (core/exec/request_plans.cpp): a long request moves to fewer experts
# and its K/V on the GPU, a follow-up stays, the tokens are the load's plan's.
add_test(NAME request_plans
         COMMAND elastic_load_test --plans ${CMAKE_BINARY_DIR}/inkling2_assets/cpu_ref/tiny_inkling2_bf16.gguf)
set_tests_properties(request_plans PROPERTIES FIXTURES_REQUIRED inkling2_models)
# Prefill passes against resident experts on the tiny Qwen4Exp of 32 experts a layer (engine.cpp's price_widths): an
# expert for 512-row passes at 4,096 tokens and at 32K, one open, the tokens of the least passes'.
add_test(NAME pass_widths COMMAND elastic_load_test --widths ${qwen4exp_assets}/qwen4exp_wide.gguf)
set_tests_properties(pass_widths PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
add_test(NAME qsa_load_plans COMMAND elastic_load_test --qsa ${qwen4exp_assets}/qwen4_moe.gguf)
set_tests_properties(qsa_load_plans PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
# The K/V of the context asked for before the copies the backend keeps only for speed (flyx_memory_info::speed).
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
                     scheduler_device_failure scheduler_seq_refused scheduler_wide_rounds
                     session_host_budget generation_edges elastic_load speed_copies capi
                     model_host
                     llama_models PROPERTIES FIXTURES_REQUIRED assets)
# Its section 14 packs a file from the GGUF assets.
set_tests_properties(elastic_load PROPERTIES FIXTURES_REQUIRED "assets;gguf_assets")

# The tests that need the GPU (label gpu): the ones below, and those above that take the CUDA backend too.
get_property(flyx_cpu_tests DIRECTORY PROPERTY TESTS)
if(TARGET flyx-cuda)
  # Before every GPU test (flyx_finish_test_labels: FIXTURES_REQUIRED gpu_preflight): fails, naming who holds it, when
  # another program has more than FLYX_TEST_GPU_MAX_USED_MIB (2560) of the GPU, and on a GPU older than sm_80 (no
  # kernel of the backend runs there); skipped without nvidia-smi.
  add_test(NAME gpu_preflight COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/gpu_preflight.py)
  set_tests_properties(gpu_preflight PROPERTIES FIXTURES_SETUP gpu_preflight SKIP_RETURN_CODE 77)
  add_executable(cuda_loader_test backends/cuda/loader_test.cpp ${CMAKE_SOURCE_DIR}/backends/cuda/backend.cpp)
  target_compile_definitions(cuda_loader_test PRIVATE FLYX_TEST_DEVICE_ALLOC)
  target_link_libraries(cuda_loader_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_loader cuda_loader_test)
  # A session's host arena in registered pages (the driver's mapped allocation refused), read by kernels in place: every
  # position and copy of the tiny model's session in host memory, the tokens of the driver's allocation.
  flyx_register_test(cuda_host_arena_hosted cuda_loader_test host-arena-hosted ${ASSETS}/tiny.flyx)
  set_tests_properties(cuda_host_arena_hosted PROPERTIES FIXTURES_REQUIRED assets)
  flyx_register_test(cuda_whole_layer_moves cuda_loader_test whole-layer-moves ${ASSETS}/tiny.flyx)
  set_tests_properties(cuda_whole_layer_moves PROPERTIES FIXTURES_REQUIRED assets)
  # The page-locked room is the smaller of DXGI's borrow and the machine's remaining commit: a session the commit room
  # cannot hold is short of it, so the load places a shorter context instead of reserving one the driver refuses.
  flyx_register_test(cuda_pinned_commit_bound cuda_loader_test pinned-commit)
  # Draft-only experts' description (no device): the weights chosen, their views' sizes, their blocks.
  add_executable(draft_experts_test backends/cuda/draft_experts_test.cpp)
  target_link_libraries(draft_experts_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_draft_experts draft_experts_test)
  # Paged VMM pool, fixed-VA object table, and walk-driven step executor.
  add_executable(paged_test backends/cuda/paged_test.cpp backends/cuda/paged_test.cu
                 ${CMAKE_SOURCE_DIR}/backends/cuda/backend.cpp)
  target_link_libraries(paged_test PRIVATE flyx_cuda_host flyx_core)
  set_target_properties(paged_test PROPERTIES CUDA_ARCHITECTURES "${FLYX_CUDA_ARCHS}")
  flyx_register_test(cuda_paged paged_test)
  # The per-sequence paged slots' one owner on a real PagedRuntime: which passes map them.
  add_executable(slot_owner_cuda_test backends/cuda/slot_owner_cuda_test.cpp
                 ${CMAKE_SOURCE_DIR}/backends/cuda/backend.cpp)
  target_link_libraries(slot_owner_cuda_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_slot_owner slot_owner_cuda_test)
  # ABI 113 on the tiny model: seq_kv_geometry against the real build, paged_kv modes, FLYX_ERR_BUSY.
  add_executable(cuda_seq_geometry_test backends/cuda/seq_geometry_cuda_test.cpp
                 ${CMAKE_SOURCE_DIR}/backends/cuda/backend.cpp)
  target_link_libraries(cuda_seq_geometry_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_seq_geometry cuda_seq_geometry_test ${ASSETS}/tiny.flyx)
  set_tests_properties(cuda_seq_geometry PROPERTIES FIXTURES_REQUIRED assets)
  # ABI 113's claims raced: seq_new_in from threads one barrier releases, on the tiny model with its own manifest
  # published as the load's VA reservation (real kv_exact slots): two OWNERs one made one FLYX_ERR_BUSY, OFF private,
  # two LIVEs one owner, the owner freed and claimed again, each build's bindings and arena checked.  Runs alone so
  # its builds overlap on an idle device (the assertions hold in any interleaving); 77 without a device or CUDA VMM.
  add_executable(cuda_seq_claim_test backends/cuda/seq_claim_test.cpp ${CMAKE_SOURCE_DIR}/backends/cuda/backend.cpp)
  target_link_libraries(cuda_seq_claim_test PRIVATE flyx_cuda_host flyx_core Threads::Threads)
  flyx_register_test(cuda_seq_claim cuda_seq_claim_test ${ASSETS}/tiny.flyx)
  set_tests_properties(cuda_seq_claim PROPERTIES FIXTURES_REQUIRED assets SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  set_property(TEST cuda_seq_claim APPEND PROPERTY LABELS gpu_serial)
  set_tests_properties(cuda_paged PROPERTIES SKIP_RETURN_CODE 77)
  # vision_room against encode_vision's allocations on the tiny VLM, the device's free memory set (the same hooks).
  add_executable(cuda_vision_room_test backends/cuda/vision_room_test.cpp ${CMAKE_SOURCE_DIR}/backends/cuda/backend.cpp)
  target_compile_definitions(cuda_vision_room_test PRIVATE FLYX_TEST_DEVICE_ALLOC)
  target_link_libraries(cuda_vision_room_test PRIVATE flyx_cuda_host flyx_core)
  flyx_register_test(cuda_vision_room cuda_vision_room_test)
  set_tests_properties(cuda_vision_room PROPERTIES SKIP_RETURN_CODE 77)
  flyx_register_test(cuda_stream_qwen4_bind cuda_loader_test stream-qwen4 ${qwen4exp_assets}/qwen4_27b.gguf)
  set_tests_properties(cuda_stream_qwen4_bind PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
  # A session with QSA caches freed while the device refuses its reuse counts' copy: let go, not thrown through
  # seq_free (a destructor's call), and the next session made.
  flyx_register_test(cuda_qsa_free_refused cuda_loader_test qsa-free ${qwen4exp_assets}/qwen4_moe.gguf)
  set_tests_properties(cuda_qsa_free_refused PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
  flyx_register_test(cuda_cpu_profile_identity cuda_loader_test cpu-profile)
  flyx_register_test(cuda_official_moe_hold cuda_loader_test official-moe-plan
                     ${qwen4exp_assets}/qwen4exp_official_moe.gguf gpu-hold)
  set_tests_properties(cuda_official_moe_hold PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
  # A sticky CUDA error told by the device and latched (FLYX_ERR_DEVICE): a process of its own, its context broken.
  # Run serially so the deliberate sticky device fault cannot disrupt concurrent GPU tests under parallel ctest.
  flyx_register_test(cuda_sticky_error cuda_loader_test sticky)
  set_tests_properties(cuda_sticky_error PROPERTIES RUN_SERIAL TRUE)
  set_property(TEST cuda_sticky_error APPEND PROPERTY LABELS gpu_serial)
  # Prefill slabs the device refuses to zero give their memory back: the free memory read around them is the whole
  # GPU's, so the comparison has a run of its own, alone (RUN_SERIAL).
  flyx_register_test(cuda_prefill_slab_refused cuda_loader_test slab-refused)
  set_tests_properties(cuda_prefill_slab_refused PROPERTIES RUN_SERIAL TRUE)
  set_property(TEST cuda_prefill_slab_refused APPEND PROPERTY LABELS gpu_serial)
  # The driver refusing the host-page probe: no load fails, the CPU path where experts are cold (a process of its own).
  flyx_register_test(cuda_expert_probe_refused cuda_loader_test probe-refused)
  # The probe refused once for want of host memory: probed again at the next call (a process of its own).
  flyx_register_test(cuda_expert_probe_retry cuda_loader_test probe-retry)
  # A round of several sequences that fails (launch_batch's contract, by the backend's own fault point): refused whole
  # before anything of it is out, each sequence's own failure after that, on the tiny Inkling-2 (the rows' pass a graph
  # of its own) and the tiny Qwen4Exp (whole rounds).  The backend is linked in: the fault point is its own.  A run a
  # stack (rel, hc), so that one stack's failure does not hide the other's.
  add_executable(cuda_shared_faults_test backends/cuda/shared_faults_test.cpp
                 ${CMAKE_SOURCE_DIR}/backends/cuda/backend.cpp)
  target_link_libraries(cuda_shared_faults_test PRIVATE flyx_cuda_host flyx_core)
  foreach(stack IN ITEMS rel hc)
    flyx_register_test(cuda_shared_faults_${stack} cuda_shared_faults_test ${CMAKE_BINARY_DIR}/inkling2_assets/cpu_ref
                       ${qwen4exp_assets} ${stack})
    set_tests_properties(cuda_shared_faults_${stack} PROPERTIES FIXTURES_REQUIRED "inkling2_models;qwen4exp_models")
  endforeach()
  flyx_register_test(elastic_load_cuda elastic_load_test ${ASSETS}/tiny.flyx cuda)
  set_tests_properties(elastic_load_cuda PROPERTIES FIXTURES_REQUIRED "assets;gguf_assets")
  # The low-bit copies AUTO's switch prices against what CUDA sessions of the tiny Qwen3.5, Inkling-2 and Qwen4Exp take.
  add_dependencies(strata_copy_bytes_test flyx-cuda)
  flyx_register_test(strata_copy_bytes_cuda strata_copy_bytes_test cuda ${ASSETS}/tiny.flyx
                     ${CMAKE_BINARY_DIR}/inkling2_assets/cpu_ref/tiny_inkling2_bf16.gguf
                     ${qwen4exp_assets}/qwen4exp_coder.gguf)
  set_tests_properties(strata_copy_bytes_cuda PROPERTIES FIXTURES_REQUIRED "assets;inkling2_models;qwen4exp_models")
  # The load estimate's session and prefill buffers (ABI 63) against the opened model's: the tiny Qwen3.5 (gated delta
  # net layers among attention ones, alone and with its MTP layer), the tiny Llama in NVFP4, Inkling-2 (sliding
  # windows), Qwen4Exp (with and without per-layer embeddings; its wide one at 8 of 32 experts, the rest mapped),
  # gpt-oss (MXFP4 experts; sliding windows whose caches stay binary16 beside FP8 ones) and Gemma 4 (sliding layers
  # beside global ones whose v is k's projection; with experts beside every MLP; with its assistant, whose layers
  # read the target's K/V; E2B's and E4B's layers, per-layer inputs and global heads of 512, alone and with their
  # assistant: the last three with binary16 caches only, which is all their open takes).
  add_dependencies(runtime_estimate_test flyx-cuda)
  flyx_register_test(runtime_estimate_cuda runtime_estimate_test cuda ${ASSETS}/tiny.flyx ${ASSETS}/tiny.flyx:mtp
                     ${ASSETS}/tiny.flyx:dflash2 ${ASSETS}/tiny_dspine.flyx:dspine ${ASSETS}/tiny_eagle4.flyx:eagle4
                     ${ASSETS}/tiny_llama_nvfp4.flyx
                     ${CMAKE_BINARY_DIR}/inkling2_assets/cpu_ref/tiny_inkling2_bf16.gguf
                     ${CMAKE_BINARY_DIR}/inkling2_assets/cpu_ref/tiny_inkling2_bf16.gguf+${CMAKE_BINARY_DIR}/inkling2_assets/cpu_ref/dspark-tiny-q8.gguf:dspark
                     ${qwen4exp_assets}/qwen4_plain.gguf
                     ${qwen4exp_assets}/qwen4exp_coder.gguf
                     ${qwen4exp_assets}/qwen4exp_coder.gguf+${qwen4exp_assets}/qwen4exp_dspark.gguf:dspark
                     ${qwen4exp_assets}/qwen4exp_parent.gguf
                     ${qwen4exp_assets}/qwen4exp_wide.gguf@8
                     ${ASSETS}/tiny_gpt_oss_hd64.gguf
                     ${ASSETS}/tiny_gemma4.gguf ${ASSETS}/tiny_gemma4_moe.gguf
                     ${ASSETS}/tiny_gemma4.gguf+${ASSETS}/tiny_gemma4_assistant:mtp
                     ${ASSETS}/tiny_gemma4_e.gguf
                     ${ASSETS}/tiny_gemma4_e.gguf+${ASSETS}/tiny_gemma4_e_assistant:mtp)
  set_tests_properties(runtime_estimate_cuda PROPERTIES FIXTURES_REQUIRED "assets;gguf_assets;inkling2_models;qwen4exp_models")

  # Packed block weights against the float64 backend on the same files; the generic regions too.  Programmatic
  # dependent launch (each kernel starts while the one before finishes) on and off: the same tokens.  Whatever the
  # GPU's table makes the default is one of the two, so neither these nor the golden tests below run it a third time.
  add_test(NAME gguf_cuda_unfused COMMAND gguf_e2e_test ${ASSETS} cuda fusion=0)
  add_test(NAME gguf_cuda_pdl COMMAND gguf_e2e_test ${ASSETS} cuda pdl=1)
  add_test(NAME gguf_cuda_no_pdl COMMAND gguf_e2e_test ${ASSETS} cuda pdl=0)
  add_test(NAME ple_recovery_cuda COMMAND ple_recovery_test ${qwen4exp_assets}/qwen4exp_parent.gguf cuda)
  set_tests_properties(ple_recovery_cuda PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
  add_test(NAME qwen4exp_cuda COMMAND qwen4exp_e2e_test ${qwen4exp_assets} cuda)
  set_tests_properties(qwen4exp_cuda PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
  add_test(NAME qwen4exp_cuda_unfused COMMAND qwen4exp_e2e_test ${qwen4exp_assets} cuda unfused)
  set_tests_properties(qwen4exp_cuda_unfused PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
  # Rounds of several sequences on a stack of hyper-connections (regions/batch_hc.cpp): fused and generic layers.
  add_test(NAME qwen4exp_cuda_shared COMMAND qwen4exp_e2e_test ${qwen4exp_assets} cuda shared)
  set_tests_properties(qwen4exp_cuda_shared PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
  flyx_add_golden_test(golden_cuda_qwen3_gguf ARGS cuda qwen3 ${ASSETS}/tiny_qwen3_gguf.gguf FIXTURES gguf_assets)
  flyx_add_golden_test(golden_cuda_qwen3_gguf_lora ARGS cuda qwen3_lora ${ASSETS}/tiny_qwen3_gguf.gguf
                       ${ASSETS}/peft_qwen3 FIXTURES gguf_assets)
  # A tiny Qwen3 of GGML block weights (tiny_qwen3_gguf.gguf is float32, read as bf16), held to its own plain
  # decoding (golden_quant.json): tree rounds of more than 16 rows on packed weights, a round's GEMMs with 8-bit
  # inputs a part of the rows a launch and its packed head's rows at once; Q8_0, and Q4_K for the K types' round
  # kernels.
  flyx_add_golden_test(golden_cuda_quant_q8_0 ARGS cuda quant ${ASSETS}/quant_Q8_0.gguf FIXTURES gguf_assets)
  flyx_add_golden_test(golden_cuda_quant_q4_k ARGS cuda quant ${ASSETS}/quant_Q4_K.gguf FIXTURES gguf_assets)
  # The tiny gpt-oss at gpt-oss's head dimension, 64 (tiny_gpt_oss_hd64.gguf), held to its own plain decoding
  # (golden_gpt_oss_plain.json): tree rounds of up to 63 drafts on wide rows, whose rows attn_prep takes to their
  # depths' positions (not the pass kernel it takes for heads of 64 without a tree).
  flyx_add_golden_test(golden_cuda_gpt_oss_hd64 ARGS cuda gpt_oss_plain ${ASSETS}/tiny_gpt_oss_hd64.gguf
                       FIXTURES gguf_assets)
  set_tests_properties(gguf_cuda_unfused gguf_cuda_pdl gguf_cuda_no_pdl PROPERTIES FIXTURES_REQUIRED gguf_assets)

  # A family of kernels a file (op_test_*.cu), helpers in op_test.cuh, main() in op_test.cu.
  add_executable(cuda_op_test backends/cuda/op_test.cu backends/cuda/op_test_gemm.cu backends/cuda/op_test_blocks.cu
                 backends/cuda/op_test_attention.cu backends/cuda/op_test_gdn.cu backends/cuda/op_test_nvfp4.cu
                 backends/cuda/op_test_head.cu backends/cuda/op_test_sampling.cu backends/cuda/op_test_layers.cu
                 backends/cuda/op_test_dv.cu backends/cuda/op_test_vision.cu
                 backends/cuda/op_test_inkling2.cu backends/cuda/op_test_dspine.cu backends/cuda/op_test_separate.cu
                 backends/cuda/op_test_hybrid.cu backends/cuda/op_test_gpt_oss.cu backends/cuda/op_test_gemma4.cu
                 backends/cuda/op_test_prefill_shapes.cu backends/cuda/op_test_host.cpp
                 ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/hybrid_pool.cpp
                 ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/cold_work_executor.cpp
                 ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/cold_pool.cpp
                 ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/cold_driver.cpp
                 ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/cold_dot.cpp
                 ${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/cold_q8.cpp)
  if(MSVC)
    # The MSVC INFINITY macro triggers nvcc's overflow warning at every use, as in flyx_cuda_kernels.
    target_compile_options(cuda_op_test PRIVATE --diag-suppress=221)
  else()
    # As in backends/cuda: the CPU path's 8-bit dots' roundings as written.
    set_source_files_properties(${CMAKE_SOURCE_DIR}/backends/cuda/runtime/offload/cold_q8.cpp
                                PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  endif()
  # flyx_core: core/os, for what the tests ask of the host (op_test_host.cpp)
  target_link_libraries(cuda_op_test PRIVATE flyx_cuda_kernels flyx_core)
  target_include_directories(cuda_op_test PRIVATE ${CUDAToolkit_INCLUDE_DIRS})  # cold_driver.cpp's runtime calls
  add_dependencies(cuda_op_test flyx_gemm_tables)  # op_test_gemm.cu reads the generated tables
  set_target_properties(cuda_op_test PROPERTIES CUDA_ARCHITECTURES "${FLYX_CUDA_ARCHS}")
  # cuda_ops, a smoke test (quick takes it): every family of the op tests but DV's without its long cases, and
  # without the long families (--smoke; docs/testing.md lists what it leaves out).  The whole run, which has them all,
  # runs in parts for parallel GPU slots (cuda_ops_<shard>, --shard: the parts make the run).
  add_test(NAME cuda_ops COMMAND cuda_op_test --smoke)
  foreach(shard IN ITEMS gemm blocks attention models gpt_oss hybrid)
    add_test(NAME cuda_ops_${shard} COMMAND cuda_op_test --shard ${shard})
  endforeach()
  add_dependencies(inkling2_test flyx-cuda)
  # A smoke test (quick takes it): the CUDA run without its long cases (--smoke; `long_cases` in the test, listed in
  # docs/testing.md).  The runs below have them: the whole run in parts for parallel GPU slots (inkling2_cuda_<section>,
  # --section) with programmatic dependent launch on in every CUDA load, and inkling2_cuda_no_pdl the whole run with it
  # off (golden_cuda_pdl's and golden_cuda_no_pdl's pair for this stack's kernels): a kernel that reads what the one
  # before it wrote ahead of its wait fails the run's own checks (fused against generic logits, DSpark against plain
  # decoding, cpu_ref).  Whatever the GPU's table makes the default is one of the two: no third registration.  The
  # runs' own variable, not FLYX_BACKEND_OPTIONS: their float64 loads take none of CUDA's options.
  flyx_register_test(inkling2_cuda inkling2_test ${CMAKE_BINARY_DIR}/inkling2_assets/cuda cuda --smoke)
  foreach(section IN ITEMS core strata extended layer_major experts_fused experts_mapped wide)
    flyx_register_test(inkling2_cuda_${section} inkling2_test
                       ${CMAKE_BINARY_DIR}/inkling2_assets/cuda/${section} cuda --section ${section})
    set_tests_properties(inkling2_cuda_${section} PROPERTIES ENVIRONMENT FLYX_TEST_CUDA_OPTIONS=pdl=1)
  endforeach()
  flyx_register_test(inkling2_cuda_no_pdl inkling2_test ${CMAKE_BINARY_DIR}/inkling2_assets/cuda_no_pdl cuda)
  set_tests_properties(inkling2_cuda_no_pdl PROPERTIES ENVIRONMENT FLYX_TEST_CUDA_OPTIONS=pdl=0)
  # The device's free memory across a resize of the shared prefill buffers (test_mapped_residency): that is the
  # whole GPU's, so the comparison has a run of its own, alone (RUN_SERIAL); the runs above hold the backend's account.
  # On the tiny files the buffers keep their size (taken == 0), so the comparison is passed over until they grow.
  flyx_register_test(inkling2_cuda_device_memory inkling2_test ${CMAKE_BINARY_DIR}/inkling2_assets/cuda_device_memory
                     cuda --device-memory)
  set_tests_properties(inkling2_cuda_device_memory PROPERTIES RUN_SERIAL TRUE)
  set_property(TEST inkling2_cuda_device_memory APPEND PROPERTY LABELS gpu_serial)
  # A wide round's rows (17 to 64) on the fused layers, one sequence's lookup rounds and rounds of several sequences
  # whose sessions hold them (test_wide_rounds): a run of its own beside the runs above, which quick does not take
  # (inkling2_cuda_wide is the whole run's section of that name).
  flyx_register_test(inkling2_cuda_wide_rounds inkling2_test ${CMAKE_BINARY_DIR}/inkling2_assets/cuda_wide_rounds cuda
                     --wide-rounds)

  add_test(NAME scheduler_cuda COMMAND scheduler_test ${ASSETS}/tiny.flyx cuda)
  set_tests_properties(scheduler_cuda PROPERTIES FIXTURES_REQUIRED assets)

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
  add_test(NAME qwen4exp_cuda_load_reads COMMAND qwen4exp_e2e_test ${qwen4exp_assets} cuda load-reads)
  set_tests_properties(qwen4exp_cuda_load_reads PROPERTIES FIXTURES_REQUIRED qwen4exp_models LABELS "gpu;golden")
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
  # The tiny Llama's NVFP4 copy, held to its own plain decoding: tree rounds past 16 rows on gemm_fp4_rows.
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
  # greedy choices from the whole head, not the certified head
  flyx_add_golden_test(golden_cuda_full_head ARGS cuda nvfp4 ENV FLYX_BACKEND_OPTIONS=head_cert=0)
  # Strata's copies in host memory through the copy ring at 21,000 to 29,600 positions, two to four chunks a copy:
  # staged by DMA and by the stage kernel, copied inline, both scans, whole copies, each drafter's rows, two sessions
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
  set_property(TEST ${flyx_gpu_tests} residual_decision vision APPEND PROPERTY LABELS gpu)
  flyx_register_test(cuda_cpu_profile_plans cuda_loader_test cpu-profile-plans)
  foreach(check IN ITEMS hold prior local)
    flyx_register_test(cuda_official_moe_${check}_plan cuda_loader_test official-moe-plan
                       ${qwen4exp_assets}/qwen4exp_official_moe.gguf ${check})
    set_tests_properties(cuda_official_moe_${check}_plan PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
  endforeach()
  flyx_register_test(cuda_prefill_quote cuda_loader_test prefill-quote)
  flyx_register_test(cuda_stream_hc_plan cuda_loader_test stream-hc)
  flyx_register_test(cuda_stream_indexer_plan cuda_loader_test stream-indexer)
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

# DV (not in production): its tests and assets only with FLYX_TEST_DV (the *-full configure presets).  Without it,
# dv_not_configured stands in for them: skipped, but failed where a test preset asks for DV (FLYX_TEST_REQUIRE_DV: the
# full presets), so that a full run in a tree configured without DV fails instead of passing short.
if(FLYX_TEST_DV)
  include(${CMAKE_CURRENT_SOURCE_DIR}/dv.cmake)
else()
  string(CONCAT flyx_dv_off "import os, sys; print('DV tests are not registered in this tree: configure it with "
                "-DFLYX_TEST_DV=ON (cmake --preset dev-full, cpu-full, ...-windows-full)'); "
                "sys.exit(1 if os.environ.get('FLYX_TEST_REQUIRE_DV') else 77)")
  add_test(NAME dv_not_configured COMMAND ${Python3_EXECUTABLE} -c "${flyx_dv_off}")
  set_tests_properties(dv_not_configured PROPERTIES SKIP_RETURN_CODE 77)
  set_property(TEST dv_not_configured APPEND PROPERTY LABELS unit dv)
endif()

# Labels flyx_finish_test_labels cannot infer (the registering functions give golden, gpu_serial, server and tools;
# the CUDA block gpu).  smoke: the golden and GPU tests quick runs too.  quick takes as long as its longest tests,
# and the longest smoke tests are cuda_ops and inkling2_cuda (about 42 s and 30 s on an RTX PRO 6000 beside the
# preset's other tests) and golden_cuda_pdl (about 35 to 40 s): the others 13 s or less each, so that they run
# beside those three (the gguf_cuda runs, longer than them, would set the smoke tests' time instead).  The
# second architecture against transformers (gate 3, from its .flyx and its GGUF file), and on the GPU every kernel
# against float64 (gate 1), the tiny Qwen3.5 (MTP, DFlash2, sampling: gates 3 and 4), Qwen3 against transformers
# fused and generic (gates 2 and 3), Llama against transformers and its NVFP4 copy (NVFP4 on CUDA: gate 3), packed
# GGML blocks in tree rounds, Inkling-2 (fused == generic, DSpark == plain: gates 2 and 4) and the loader.
# cuda_ops and inkling2_cuda run without their long families and cases (--smoke); the whole runs, in parts for
# parallel GPU slots (cuda_ops_<shard>, inkling2_cuda_<section>), and the other Inkling-2 runs are outside quick.
set_property(TEST make_assets APPEND PROPERTY LABELS tiny)          # makes the tiny models (no fixture before it)
set_property(TEST gguf_cpu_ref APPEND PROPERTY LABELS golden)       # gguf_e2e_test: the golden outputs from GGUF
set_property(TEST golden_cpu_ref_qwen3 golden_cpu_ref_qwen3_gguf APPEND PROPERTY LABELS smoke)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set_property(TEST quickstart_venv APPEND PROPERTY LABELS tools)   # tools/quickstart.sh's environment
endif()
if(TARGET flyx-cuda)
  set_property(TEST gguf_cuda_unfused gguf_cuda_pdl gguf_cuda_no_pdl APPEND PROPERTY LABELS golden)
  set_property(TEST tree_bench_context APPEND PROPERTY LABELS tools)
  set_property(TEST cuda_ops golden_cuda_pdl golden_cuda_qwen3 golden_cuda_qwen3_unfused golden_cuda_llama
                    golden_cuda_llama_nvfp4 golden_cuda_quant_q4_k inkling2_cuda cuda_loader elastic_load_cuda vision
                    residual_decision cuda_cpu_profile_identity APPEND PROPERTY LABELS smoke)
endif()
flyx_finish_test_labels()

# Pull-ahead depth x residency joint search: depth is not monotone, budgets/links flip the best depth, and
# depth 1 fixed misses the joint optimum (pure CPU, no CUDA). Appended after flyx_finish_test_labels(), so
# its labels are set by hand here.
flyx_add_unit_test(residency_depth_test core/plan/residency_depth_test.cpp)
add_test(NAME residency_depth COMMAND residency_depth_test)
set_property(TEST residency_depth APPEND PROPERTY LABELS unit quick)

# The unified path's session admission (ABI 113): an OWNER build at its exact bill, one the paged K/V slots refuse busy
# re-admitted once as OFF, OFF over the budget refused with nothing leased, no promotion of an OFF session, and the
# admitted geometry on every request of the binding (pure CPU: scripted ports over real ledgers, no engine).  Appended
# after flyx_finish_test_labels(), so its labels are set by hand here.
flyx_add_unit_test(paged_admission_test core/session/paged_admission_test.cpp)
add_test(NAME paged_admission COMMAND paged_admission_test)
set_property(TEST paged_admission APPEND PROPERTY LABELS unit quick)

# Prefill in-place reads leave device memory: build_step_speeds_from_hardware's roofline terms and per-object credits,
# priced by price_walk_pass (pure CPU). Appended after flyx_finish_test_labels(), so its labels are set by hand here.
flyx_add_unit_test(hbm_dedupe_test core/plan/hbm_dedupe_test.cpp)
add_test(NAME hbm_dedupe COMMAND hbm_dedupe_test)
set_property(TEST hbm_dedupe APPEND PROPERTY LABELS unit quick)

# Qwen4's tree route as open_model gives it (models/qwen4exp/qwen4exp.cpp: model_tree, generate_tree_manifest,
# resource_manifest) on the tiny qwen4exp fixtures; a real Qwen4 GGUF's first shard as a second argument checks it too
# (opt-in, by hand).  Appended after flyx_finish_test_labels(), so its labels are set by hand here.
flyx_add_unit_test(qwen4exp_route_test models/qwen4exp_route_test.cpp)
add_test(NAME qwen4exp_route COMMAND qwen4exp_route_test ${qwen4exp_assets})
set_tests_properties(qwen4exp_route PROPERTIES FIXTURES_REQUIRED qwen4exp_models)
set_property(TEST qwen4exp_route APPEND PROPERTY LABELS tiny quick)

# A session's K/V geometry from ABI 113's seq_kv_geometry (core/exec/seq_geometry.h): homes per cache, refusals and a
# missing entry as errors, the load's snapshot asked again only on a layout change, the default a request without a
# geometry gets (an explicit one kept), and the shared generator sized from it (pure CPU, a mock backend, no CUDA).
# Appended after flyx_finish_test_labels(), so its labels are set by hand here.
flyx_add_unit_test(seq_geometry_test core/exec/seq_geometry_test.cpp)
add_test(NAME seq_geometry COMMAND seq_geometry_test)
set_property(TEST seq_geometry APPEND PROPERTY LABELS unit quick)

# The committed sessions' budget: N = max(1, --sessions), B1 (OWNER's dry build) then Bn (OFF's), sessions made never
# taken again from the live figures, leased or in flight still pending, the reserve one bound of the floors, the
# owner count and the counts read without session_mu_ (pure CPU, no CUDA).  Appended after flyx_finish_test_labels(),
# so its labels are set by hand here.
flyx_add_unit_test(committed_sessions_test core/exec/committed_sessions_test.cpp Threads::Threads)
add_test(NAME committed_sessions COMMAND committed_sessions_test)
set_property(TEST committed_sessions APPEND PROPERTY LABELS unit quick)

# The bound session's K/V geometry through every runtime plan, projection and cache: same session_id 0 with the paged
# owner's, OFF's or another kv_cap's geometry never shares an R_home, a wide plan, a compiled walk or the fast path;
# rebinds and steady rounds resolve, build and publish nothing; a refused manifest is a refused bind (pure CPU, no
# CUDA).  Appended after flyx_finish_test_labels(), so its labels are set by hand here.
flyx_add_unit_test(kv_geometry_identity_test core/exec/kv_geometry_identity_test.cpp)
add_test(NAME kv_geometry_identity COMMAND kv_geometry_identity_test)
set_property(TEST kv_geometry_identity APPEND PROPERTY LABELS unit quick)

# A visit's packed Strata copy (kv_draft) against the cache a sequence sizes
# (backends/cuda/runtime/paged/kv_draft_fit.h): the binding's planes are always kv_draft_layout(cap)'s; a copy laid out
# for the same planes or more positions binds, one for fewer, of another shape or short of VA is refused (pure CPU, no
# CUDA).  Appended after flyx_finish_test_labels(), so its labels are set by hand here.
flyx_add_unit_test(kv_draft_fit_test backends/cuda/runtime/paged/kv_draft_fit_test.cpp)
add_test(NAME kv_draft_fit COMMAND kv_draft_fit_test)
set_property(TEST kv_draft_fit APPEND PROPERTY LABELS unit quick)
