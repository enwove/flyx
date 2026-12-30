# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

# Use an installed cache for each language without a caller-supplied launcher. Prefer sccache for nvcc.
function(flyx_configure_compiler_cache)
  if(NOT FLYX_COMPILER_CACHE)
    return()
  endif()
  find_program(FLYX_CACHE_PROGRAM NAMES sccache ccache)
  if(NOT FLYX_CACHE_PROGRAM)
    return()
  endif()

  # ccache 4.8+ accepts per-command settings. Only supply them when we select ccache directly
  # and the user has not set sloppiness in the environment or a config file, even to an empty value.
  if(NOT CMAKE_CXX_COMPILER_LAUNCHER AND NOT CMAKE_DISABLE_PRECOMPILE_HEADERS
     AND FLYX_CACHE_PROGRAM MATCHES "(^|/)ccache([.]exe)?$")
    execute_process(COMMAND "${FLYX_CACHE_PROGRAM}" --show-config --version
                    OUTPUT_VARIABLE info RESULT_VARIABLE status ERROR_QUIET)
    if(status EQUAL 0 AND info MATCHES "[(]default[)] sloppiness ="
       AND info MATCHES "ccache version ([0-9]+[.][0-9]+)" AND CMAKE_MATCH_1 VERSION_GREATER_EQUAL 4.8)
      set(FLYX_CCACHE_PCH ON PARENT_SCOPE)
    endif()
  endif()

  foreach(lang C CXX CUDA)
    if(NOT CMAKE_${lang}_COMPILER_LAUNCHER)
      set(CMAKE_${lang}_COMPILER_LAUNCHER "${FLYX_CACHE_PROGRAM}" PARENT_SCOPE)
    endif()
  endforeach()
endfunction()

# The headers are force-included before the source and our code does not use time macros.
# Keep ccache's normal checks for C, nvcc and C++ targets without precompiled headers.
function(flyx_precompile_headers target)
  get_target_property(disabled ${target} DISABLE_PRECOMPILE_HEADERS)
  if(disabled)
    return()
  endif()
  target_precompile_headers(${target} ${ARGN})
  get_target_property(launcher ${target} CXX_COMPILER_LAUNCHER)
  if(FLYX_CCACHE_PCH AND launcher STREQUAL FLYX_CACHE_PROGRAM)
    set_property(TARGET ${target} APPEND PROPERTY CXX_COMPILER_LAUNCHER "sloppiness=pch_defines,time_macros")
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT MSVC)
      target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Xclang;-fno-pch-timestamp>")
    endif()
  endif()
endfunction()
