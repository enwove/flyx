#!/usr/bin/env bash
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#
# Container entrypoint: `flyx serve` from the environment the image and packaging/docker-compose.yml set,
# so a container needs no shell arguments (docs/building.md's Docker section):
#
#   docker run --gpus all --init -p 127.0.0.1:8080:8080 -v flyx-data:/data flyx:local    # the log prints the URL to open
#   docker run --gpus all --init -p 127.0.0.1:8080:8080 \
#     -e FLYX_MODEL=unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS flyx:local                    # serve this model at once
#   docker run --gpus all --init -p 127.0.0.1:8080:8080 \
#     -e FLYX_ARGS='--sessions 4 --kv 16' flyx:local                                     # more server flags
#   docker run --gpus all --init -p 127.0.0.1:8080:8080 flyx:local --no-spec             # arguments replace the flags,
#                                                                                        # the binding stays as published
#
# Every container listens on every interface: a port published by Docker reaches nothing bound to the container's own
# loopback.  A key is not optional in practice, and this script supplies one (see below): through a published port a
# request carries the bridge's gateway address and the machine's name in `Host`, which is neither localhost nor an
# address the container trusts, so without a key the endpoints the dashboard reads answer 403.
set -euo pipefail

# FLYX_ARGS: more flags for the server, split on whitespace, newlines included, with no shell evaluation of it.  A
# flag whose own value contains a space belongs in the container's arguments below, where quoting survives
# (`flyx:local --name "Inkling dev"`).  FLYX_ARGS is the flag list of the no-arguments case; arguments given to
# `docker run` are the flag list of the other, and only the one in effect is read for the flags below.
extra=()
if [[ -n ${FLYX_ARGS:-} ]]; then
  read -ra extra <<< "${FLYX_ARGS//$'\n'/ }"
fi

# The caller's arguments, with `--host=X` and `--port=X` split into the two words `flyx serve` takes (it reads the
# `=` form as a model name).  Naming the host or the port in either spelling counts, so the default stays out.
args=()
host_named=0
port_named=0
for arg in "$@"; do
  case "$arg" in
    --host=*) args+=(--host "${arg#--host=}"); host_named=1 ;;
    --port=*) args+=(--port "${arg#--port=}"); port_named=1 ;;
    --host) args+=("$arg"); host_named=1 ;;
    --port) args+=("$arg"); port_named=1 ;;
    *) args+=("$arg") ;;
  esac
done
if (($#)); then
  flags=("${args[@]}")
else
  flags=("${extra[@]}")
fi

# The binding, from FLYX_HOST and FLYX_PORT unless the caller named one: a port mapping published by Docker reaches
# nothing bound to the container's own loopback, so it applies to the arguments case too.
binding=()
if [[ $host_named -eq 0 ]]; then
  binding+=(--host "${FLYX_HOST:-0.0.0.0}")
fi
if [[ $port_named -eq 0 ]]; then
  binding+=(--port "${FLYX_PORT:-8080}")
fi

# A key, in the environment: `flyx serve` reads FLYX_API_KEY (and its alias FLYX_KEY) there, and a key on the command
# line would be readable by every local user through /proc/<pid>/cmdline.  So a generated key is exported, never
# passed, and anyone who decided the question already is left alone: a key in the environment, --api-key in the flags
# in effect, --no-auth (which makes the server ignore the environment's key), and --help, which loads nothing.
decided=${FLYX_API_KEY:-}
decided=${decided}${FLYX_KEY:-}
port="${FLYX_PORT:-8080}"
previous=""
for word in "${flags[@]}"; do
  case "$word" in
    --api-key | --api-key=* | --no-auth | --help | -h) decided=1 ;;
  esac
  if [[ $previous == --port ]]; then
    port="$word"
  fi
  previous="$word"
done
if [[ -z $decided ]]; then
  # The address printed below is the one a browser opens; the key goes to stderr, where the operator of the container
  # reads it, and a read-only volume says so rather than failing: the key then lasts for the run.
  keyfile="${HOME:-/data}/docker-api-key"
  key=""
  if [[ -r $keyfile ]]; then
    key="$(head -c 128 "$keyfile" 2>/dev/null | tr -dc 'a-fA-F0-9')"
  fi
  if [[ ${#key} -lt 32 ]]; then
    key="$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')"
    if ! (umask 077 && printf '%s\n' "$key" > "$keyfile" 2>/dev/null); then
      echo "flyx-server: $keyfile is not writable, so this key lasts for the run only" >&2
    fi
  fi
  export FLYX_API_KEY="$key"
  echo "flyx-server: the dashboard at http://127.0.0.1:${port}/#key=$key"
  echo "flyx-server: the same key as Authorization: Bearer $key"
fi

if (($#)); then
  exec flyx serve "${binding[@]}" "${args[@]}"
fi

serve=(flyx serve "${binding[@]}")
if [[ -n ${FLYX_MODEL:-} ]]; then
  serve+=("$FLYX_MODEL")
fi
if ((${#extra[@]})); then
  serve+=("${extra[@]}")
fi
exec "${serve[@]}"
