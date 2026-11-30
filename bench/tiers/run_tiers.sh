#!/usr/bin/env bash
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#
# One model's quantization tiers x speculative drafters in flyx: decode speed, file size, peak VRAM, and quality
# against the unquantized model. What to measure (tiers, drafters, reference) is a config file: models/*.sh.
#
#   run_tiers.sh fetch  CONFIG [tiers|ref|drafters|oneoff]...  download into $MODELS and the Hugging Face cache
#   run_tiers.sh speed  CONFIG    every tier x drafter on the four drafter workloads, $REPS reps (the timing GPU)
#   run_tiers.sh oneoff CONFIG    one short greedy prompt per ONEOFF file, output kept for reading
#   run_tiers.sh kl     CONFIG    KL / top-1 / ppl of every tier against the reference (a GPU that holds it)
#   run_tiers.sh table  CONFIG    the results tables from $OUT (tiers_table.py)
#   run_tiers.sh pack   CONFIG TIER DRAFTER   the tier packed with that drafter (flyx pack) into $OUT/pack, then
#                                 run as a user would: the packed file with no flag against the GGUF with the
#                                 drafter named, and the packed file plain against plain decoding, text byte for byte
#
# Speed: bench/drafters_27b_common.sh's workloads (code, cache and list without thinking, 512 new tokens; reason
# with thinking, 2048), each configuration run as `flyx run` ships. Rep 1 of every drafted configuration must be
# plain decoding's text byte for byte (greedy); a difference goes to $OUT/mismatches.txt and is a bug to report.
# Peak VRAM: nvidia-smi's memory.used sampled every 200 ms over a configuration's runs.
# KL: bench/quality/kld over KL_TEXTS (the config's, or texts/code.txt, texts/en.txt and bench/quality/texts/zh.txt;
# fixed copies so that runs at different commits compare), the first --start tokens prefilled and the next
# $KL_TOKENS teacher forced.
#
# speed and kl may run on two machines (an unquantized 27B is 55 GB, more than most timing GPUs hold): copy both
# machines' $OUT into one directory (speed/, sizes.tsv, mismatches.txt, kl/) and run the table phase there.
#
# Environment: FLYX_SRC (the flyx checkout, default this script's), BIN (default $FLYX_SRC/build/bin), MODELS
# (default $HOME/models), OUT (default $HOME/tiers-out), REPS (2), KL_TOKENS (1024), FLYX_COMMIT (recorded).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PHASE=${1:?usage: run_tiers.sh fetch|speed|oneoff|kl|table|pack CONFIG}
CONFIG=${2:?usage: run_tiers.sh PHASE CONFIG}
shift 2
FLYX_SRC=${FLYX_SRC:-$(cd "$HERE/../.." && pwd)}
KL_TEXTS=("$HERE/texts/code.txt" "$HERE/texts/en.txt" "$FLYX_SRC/bench/quality/texts/zh.txt")
ONEOFF=()
source "$CONFIG"
BIN=${BIN:-$FLYX_SRC/build/bin}
MODELS=${MODELS:-$HOME/models}
OUT=${OUT:-$HOME/tiers-out}
REPS=${REPS:-2}
KL_TOKENS=${KL_TOKENS:-1024}
mkdir -p "$OUT"
if [ "${DRAFTERS[0]}" != plain ]; then
  echo "$CONFIG: DRAFTERS must start with plain, the text every drafted run is compared with" >&2
  exit 2
fi

# "name repo file" -> $name $repo $file $path
split_tier() { read -r name repo file <<< "$1"; path=$MODELS/$repo/$file; }

fetch_file() {
  split_tier "$1"
  hf download "$repo" "$file" --local-dir "$MODELS/$repo" > /dev/null || echo "fetch failed: $repo $file" >&2
}

fetch() {
  export HF_XET_HIGH_PERFORMANCE=1  # the hub's Xet transfers at full parallelism
  local sets=("$@") what t
  [ ${#sets[@]} = 0 ] && sets=(tiers ref drafters oneoff)
  for what in "${sets[@]}"; do
    case $what in
      tiers) for t in "${TIERS[@]}"; do fetch_file "$t"; done ;;
      oneoff) for t in "${ONEOFF[@]}"; do fetch_file "$t"; done ;;
      ref) hf download "$REF_REPO" "${REF_FILES[@]}" --local-dir "$MODELS/$REF_REPO" > /dev/null ||
             echo "fetch failed: $REF_REPO" >&2 ;;
      drafters) for t in "${DRAFTER_REPOS[@]}"; do hf download "$t" > /dev/null || echo "fetch failed: $t" >&2; done ;;
      *) echo "fetch: unknown set $what" >&2; return 2 ;;
    esac
  done
}

header() {
  echo "# $(date -u +%Y-%m-%dT%H:%MZ), flyx ${FLYX_COMMIT:-unknown}, config $(basename "$CONFIG")"
  nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used,memory.total \
    --format=csv,noheader
}

# run DIR NAME WORKLOAD REP flags...: one `flyx run`, its stdout (the text) and stderr (the report) kept
run() {
  local dir=$1 name=$2 wl=$3 rep=$4
  shift 4
  "$BIN/flyx" run "$tier_path" "${workload_args[@]}" "$@" > "$dir/$name.$wl.$rep.out" 2> "$dir/$name.$wl.$rep.err"
  local status=$?
  if [ $status = 0 ]; then echo "$tier $name $wl $rep: ok"; else echo "$tier $name $wl $rep: exit $status" >&2; fi
  return $status
}

speed() {
  source "$FLYX_SRC/bench/drafters_27b_common.sh"  # set_workload_args: the drafter benchmark's workloads
  header | tee "$OUT/speed-header.txt"
  : > "$OUT/sizes.tsv"
  local t d wl rep sampler flags dir
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    tier=$name tier_path=$path
    dir=$OUT/speed/$tier
    mkdir -p "$dir"
    if [ ! -f "$tier_path" ]; then echo "$tier: $tier_path missing, skipped" | tee -a "$OUT/failures.txt"; continue; fi
    printf '%s\t%s\n' "$tier" "$(stat -c %s "$tier_path")" >> "$OUT/sizes.tsv"
    cat "$tier_path" > /dev/null  # into the page cache: every timed load reads it from memory
    for d in "${DRAFTERS[@]}"; do
      flags=$(drafter_flags "$d") || continue
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$dir/$d.vram" &
      sampler=$!
      for rep in $(seq 1 "$REPS"); do
        for wl in code cache list reason; do
          set_workload_args "$wl"
          # shellcheck disable=SC2086  # flags are words
          run "$dir" "$d" "$wl" "$rep" $flags ||
            echo "$tier $d $wl $rep: exit (see $dir/$d.$wl.$rep.err)" >> "$OUT/failures.txt"
          if [ "$rep" = 1 ] && [ "$d" != plain ] && [ -s "$dir/$d.$wl.1.out" ] &&
             ! cmp -s "$dir/plain.$wl.1.out" "$dir/$d.$wl.1.out"; then
            echo "  $tier $d $wl: DIFFERENT from plain" | tee -a "$OUT/mismatches.txt" >&2
          fi
        done
      done
      kill "$sampler" 2> /dev/null; wait "$sampler" 2> /dev/null
    done
  done
  header | tee -a "$OUT/speed-header.txt"
}

oneoff() {
  local t dir=$OUT/oneoff
  mkdir -p "$dir"
  for t in "${ONEOFF[@]}"; do
    split_tier "$t"
    "$BIN/flyx" run "$path" \
      -p "What is the capital of France? Answer in one sentence, then name three famous landmarks there." \
      --chat --no-think -n 96 --no-spec > "$dir/$name.chat.out" 2> "$dir/$name.chat.err"
    echo "$name chat: exit $?"
    "$BIN/flyx" run "$path" -p "The quick brown fox jumps over the lazy dog. The quick brown fox" -n 48 --no-spec \
      > "$dir/$name.raw.out" 2> "$dir/$name.raw.err"
    echo "$name raw: exit $?"
  done
}

kl() {
  local dir=$OUT/kl texts=() t
  mkdir -p "$dir"
  for t in "${KL_TEXTS[@]}"; do texts+=(--text "$t"); done
  header | tee "$dir/header.txt"
  if [ ! -s "$dir/ref.bin" ]; then
    "$BIN/kld" "$MODELS/$REF_REPO/${REF_FILES[0]}" "${texts[@]}" --tokens "$KL_TOKENS" --save "$dir/ref.bin" \
      > "$dir/ref.txt" 2> "$dir/ref.err" || { echo "reference failed (see $dir/ref.err)" >&2; return 1; }
  fi
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    "$BIN/kld" "$path" "${texts[@]}" --tokens "$KL_TOKENS" --ref "$dir/ref.bin" > "$dir/$name.txt" 2> "$dir/$name.err"
    echo "$name: exit $? $(grep '^all' "$dir/$name.txt")"
  done
}

# tok_s FILE: the decode speed in a `flyx run` report
tok_s() { grep -o '= [0-9.]* tok/s' "$1" | tail -1 | tr -dc '0-9.'; }

pack() {
  local usage="usage: run_tiers.sh pack CONFIG TIER DRAFTER"
  local tier=${1:?$usage} drafter=${2:?$usage} t found= flags dir=$OUT/pack wl ok=1 a b c
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    if [ "$name" = "$tier" ]; then found=1; break; fi
  done
  [ -n "$found" ] || { echo "pack: no tier $tier in $CONFIG" >&2; return 2; }
  flags=$(drafter_flags "$drafter") || return 2
  # shellcheck disable=SC2086  # flags are words: --drafter WORD [--drafter-file REPO]
  set -- $flags
  if [ "${1:-}" != --drafter ]; then
    echo "pack: $drafter's flags name no drafter (--drafter WORD), nothing to recommend" >&2
    return 2
  fi
  shift 2  # what is left, a --drafter-file, is packed beside the model
  mkdir -p "$dir"
  python3 "$HERE/tiers_table.py" --recommended "$OUT" "$tier" "$drafter" -- "${DRAFTERS[@]}" \
    > "$dir/$tier.json" || return 1
  local packed=$dir/${file%.gguf}.flyx
  if ! "$BIN/flyx" pack "$path" "$@" --recommended "$dir/$tier.json" -o "$packed" \
       > "$dir/$tier.pack.out" 2> "$dir/$tier.pack.err"; then
    echo "pack: $tier failed (see $dir/$tier.pack.err)" >&2
    return 1
  fi
  echo "$tier: $packed, $(wc -c < "$packed" | tr -d ' ') bytes"
  source "$FLYX_SRC/bench/drafters_27b_common.sh"
  for wl in code cache list reason; do
    set_workload_args "$wl"
    "$BIN/flyx" run "$packed" "${workload_args[@]}" > "$dir/$tier.packed.$wl.out" 2> "$dir/$tier.packed.$wl.err"
    a=$?
    # shellcheck disable=SC2086  # flags are words
    "$BIN/flyx" run "$path" "${workload_args[@]}" $flags > "$dir/$tier.gguf.$wl.out" 2> "$dir/$tier.gguf.$wl.err"
    b=$?
    "$BIN/flyx" run "$packed" "${workload_args[@]}" --no-spec > "$dir/$tier.plain.$wl.out" 2> "$dir/$tier.plain.$wl.err"
    c=$?
    if [ "$a$b$c" != 000 ] || ! cmp -s "$dir/$tier.packed.$wl.out" "$dir/$tier.gguf.$wl.out" ||
       ! cmp -s "$dir/$tier.packed.$wl.out" "$dir/$tier.plain.$wl.out"; then
      echo "  $tier $wl: exit $a/$b/$c, the packed file's text is not the GGUF's or plain decoding's" |
        tee -a "$dir/mismatches.txt" >&2
      ok=
    fi
    echo "$tier $wl: packed $(tok_s "$dir/$tier.packed.$wl.err") tok/s," \
      "GGUF with $drafter $(tok_s "$dir/$tier.gguf.$wl.err") tok/s"
  done
  [ -n "$ok" ]
}

case $PHASE in
  fetch) fetch "$@" ;;
  speed) speed ;;
  oneoff) oneoff ;;
  kl) kl ;;
  table) python3 "$HERE/tiers_table.py" "$OUT" "${TIERS[@]%% *}" -- "${DRAFTERS[@]}" ;;
  pack) pack "$@" ;;
  *) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
