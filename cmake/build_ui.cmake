# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
# Build the native flyx-ui console (executable or static library) through Cargo and stage the artifact:
#   cmake -DCARGO=<cargo> -DMANIFEST=<Cargo.toml> -DTARGET_DIR=<dir> -DPROFILE=<dev|release> \
#         [-DKIND=<bin|staticlib>] -DCARGO_OUT=<artifact> -DRUNTIME_OUT=<artifact> -DSTATIC_CRT=<ON|OFF> \
#         -P cmake/build_ui.cmake
# Constructing CARGO_ENCODED_RUSTFLAGS here at build time (in-process) avoids embedding raw 0x1f control bytes
# in generated Ninja / MSBuild XML files, avoids CMake semicolon list-splitting, and honors build-time RUSTFLAGS.
cmake_minimum_required(VERSION 3.24)

foreach(var IN ITEMS CARGO MANIFEST TARGET_DIR PROFILE CARGO_OUT RUNTIME_OUT STATIC_CRT)
  if(NOT DEFINED ${var} OR "${${var}}" STREQUAL "")
    message(FATAL_ERROR "build_ui.cmake requires -D${var}=<value>")
  endif()
endforeach()

if(NOT DEFINED KIND OR "${KIND}" STREQUAL "")
  set(KIND "bin")
endif()
if(KIND STREQUAL "bin")
  set(_target_args --bin flyx-ui)
elseif(KIND STREQUAL "staticlib")
  set(_target_args --lib)
else()
  message(FATAL_ERROR "build_ui.cmake: invalid -DKIND='${KIND}' (expected bin or staticlib)")
endif()

set(ENV{CARGO_TARGET_DIR} "${TARGET_DIR}")
unset(ENV{CARGO_BUILD_TARGET})

if(STATIC_CRT)
  string(ASCII 31 _us)
  set(_crt_flag "-C${_us}target-feature=+crt-static")
  if(DEFINED ENV{CARGO_ENCODED_RUSTFLAGS} AND NOT "$ENV{CARGO_ENCODED_RUSTFLAGS}" STREQUAL "")
    set(ENV{CARGO_ENCODED_RUSTFLAGS} "$ENV{CARGO_ENCODED_RUSTFLAGS}${_us}${_crt_flag}")
  elseif(DEFINED ENV{RUSTFLAGS} AND NOT "$ENV{RUSTFLAGS}" STREQUAL "" AND NOT DEFINED ENV{CARGO_ENCODED_RUSTFLAGS})
    # Split RUSTFLAGS on whitespace without constructing a CMake list so semicolons stay intact.
    string(STRIP "$ENV{RUSTFLAGS}" _rf)
    string(REGEX REPLACE "[ \t\r\n]+" "${_us}" _rf "${_rf}")
    if(NOT _rf STREQUAL "")
      set(ENV{CARGO_ENCODED_RUSTFLAGS} "${_rf}${_us}${_crt_flag}")
    else()
      set(ENV{CARGO_ENCODED_RUSTFLAGS} "${_crt_flag}")
    endif()
  else()
    set(ENV{CARGO_ENCODED_RUSTFLAGS} "${_crt_flag}")
  endif()
endif()

set(_profile_args)
if(PROFILE STREQUAL "release")
  set(_profile_args --release)
elseif(NOT PROFILE STREQUAL "dev")
  set(_profile_args --profile "${PROFILE}")
endif()

execute_process(
  COMMAND "${CARGO}" build --locked ${_target_args} ${_profile_args} --manifest-path "${MANIFEST}"
  RESULT_VARIABLE _cargo_rc
)
if(NOT _cargo_rc EQUAL 0)
  message(FATAL_ERROR "build_ui.cmake: cargo build failed (${_cargo_rc})")
endif()

get_filename_component(_out_dir "${RUNTIME_OUT}" DIRECTORY)
if(_out_dir)
  file(MAKE_DIRECTORY "${_out_dir}")
endif()
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${CARGO_OUT}" "${RUNTIME_OUT}"
  RESULT_VARIABLE _copy_rc
)
if(NOT _copy_rc EQUAL 0)
  message(FATAL_ERROR "build_ui.cmake: failed to stage ${CARGO_OUT} -> ${RUNTIME_OUT} (${_copy_rc})")
endif()
