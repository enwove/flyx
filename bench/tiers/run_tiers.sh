#!/usr/bin/env bash
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#
# One model's quantization tiers x speculative drafters in flyx (README.md is the procedure).  CONFIG names the tiers,
# drafters and reference: models/*.sh.
#
#   run_tiers.sh fetch    CONFIG [tiers|ref|drafters|oneoff]...   download into $MODELS and the Hugging Face cache
#   run_tiers.sh speed    CONFIG   every tier x drafter on four workloads, $REPS times, each drafted text compared with
#                                  plain decoding's: $OUT/speed.  With CARD=<V> or <V>h on a real card of V GB, loaded as
#                                  fit loads that card: $OUT/speed.<V>G or speed.<V>hG
#   run_tiers.sh oneoff   CONFIG   a short prompt per ONEOFF file, the text kept for reading: $OUT/oneoff
#   run_tiers.sh kl       CONFIG   every tier against the unquantized reference: $OUT/kl
#   run_tiers.sh fit      CONFIG   the context every tier x drafter gets on each card and RAM size: $OUT/fit
#   run_tiers.sh table    CONFIG   the tables from $OUT; after fit the card table too, and $OUT/cards.json
#   run_tiers.sh pack     CONFIG TIER [DRAFTER...]   the tier with its drafters (default: the measured order) as one
#                                  .flyx file in $OUT/pack, there once its text is the GGUF's and plain decoding's
#   run_tiers.sh verify   CONFIG [TIER...]   on a real card: the packed files against the card table's picks
#   run_tiers.sh manifest CONFIG   $OUT/pack/flyx-tiers.json, which flyx run picks a card's tier by
#
# A phase starts over: it removes what an earlier run of it left in $OUT.  Phases may run on several machines, their
# $OUT directories then copied into one.
#
# Environment: FLYX_SRC (the flyx checkout, default this script's), BIN (default $FLYX_SRC/build/bin), MODELS
# ($HOME/models), OUT ($HOME/tiers-out), REPS (2), KL_TOKENS (1024), FLYX_COMMIT (recorded); on a machine of several
# GPUs CUDA_VISIBLE_DEVICES=GPU-<UUID>.
set -uo pipefail
unset FLYX_DRAFTER  # it would choose the drafter of a packed file's runs
usage="usage: run_tiers.sh fetch|speed|oneoff|kl|fit|table|pack|verify|manifest CONFIG [ARGS]"
PHASE=${1:?$usage}
CONFIG=${2:?$usage}
shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
FLYX_SRC=${FLYX_SRC:-$(cd "$HERE/../.." && pwd)}

# A configuration may set these too.
MODEL=$(basename "$CONFIG" .sh)  # the card tables' name of the model
ONEOFF=()
KL_TEXTS=("$HERE/texts/code.txt" "$HERE/texts/en.txt" "$FLYX_SRC/bench/quality/texts/zh.txt")
VRAM_SIZES=(8 12 16 20 24 32)  # the cards, GB as sold
HEADLESS=1                     # each card with no display on it too (<V>h)
VRAM_OTHERS=2.5                # GiB of a card with a display that the desktop and other programs hold
RAM_SIZES=(16 32 48 64)        # GiB of the machine, half of it flyx's
RANK_RAM=32                    # the RAM size a card's tiers are ranked at
MIN_CTX=32768                  # the least context of a tier offered
MIN_TOK_S=100                  # the slowest decode of a drafted tier offered
MAX_KL=                        # the most KL of a tier offered (empty: any)
PPL_BASIS=                     # models of one tokenizer name the same: they are ranked against each other by ppl
SMALLER=                       # the manifest: a smaller model's repository, for cards too small for this one
# card_mib V: the memory.total of the smallest NVIDIA card sold as V GB
card_mib() {
  case $1 in
    8) echo 8151 ;; 12) echo 12227 ;; 16) echo 16303 ;; 20) echo 20470 ;; 24) echo 24564 ;; 32) echo 32607 ;;
    *) echo $(($1 * 1024)) ;;
  esac
}
source "$CONFIG"
BIN=${BIN:-$FLYX_SRC/build/bin}
MODELS=${MODELS:-$HOME/models}
OUT=${OUT:-$HOME/tiers-out}
REPS=${REPS:-2}
KL_TOKENS=${KL_TOKENS:-1024}
WORKLOADS=(code cache list reason)

die() { echo "$PHASE: $*" >&2; exit 1; }
tables() { python3 "$HERE/tiers_table.py" "$@"; }

# split_tier "NAME REPO FILE": $name, $repo, $file, $path and $packed (its .flyx file's name)
split_tier() {
  read -r name repo file <<< "$1"
  path=$MODELS/$repo/$file
  packed=$(basename "${file%.gguf}").flyx
}
# find_tier NAME: split_tier of the configuration's tier NAME
find_tier() {
  local t
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    [ "$name" != "$1" ] || return 0
  done
  die "$CONFIG has no tier $1"
}

# drafter_word NAME: a configuration's --drafter word: none for plain decoding, auto where its flags name none
drafter_word() {
  local flags
  flags=$(drafter_flags "$1")
  case " $flags " in
    *" --no-spec "*) echo none ;;
    *" --drafter "*) flags=${flags#*--drafter } && echo "${flags%% *}" ;;
    *) echo auto ;;
  esac
}
drafter_words() { local d; for d in "${DRAFTERS[@]}"; do echo "$d=$(drafter_word "$d")"; done; }
# choosers: the drafted configurations naming no drafter a file can record
choosers() {
  local d
  for d in "${DRAFTERS[@]:1}"; do case $(drafter_word "$d") in auto | all | none) echo "$d" ;; esac; done
}
# block_drafters: the configurations of which a packed file holds one, beside its MTP layer and llama.cpp's DSpark GGUF
block_drafters() {
  local d
  for d in "${DRAFTERS[@]:1}"; do
    case $(drafter_word "$d"):$(drafter_flags "$d") in
      auto:* | all:* | none:* | mtp:* | dspark:*.gguf | dspark:*/*:* | "dspark:--drafter dspark") ;;
      *) echo "$d" ;;
    esac
  done
}

# workload NAME: $workload_args, a workload's flyx run flags
workload() {
  local prompt tokens=512 thinking=--no-think
  case $1 in
    code) prompt="Write a Python function that parses an ISO 8601 date string without using datetime, with tests." ;;
    cache) prompt="Explain how a CPU cache works to a new engineer, with a concrete example of a cache miss." ;;
    list) prompt="Copy this list exactly, one item per line: alpha, bravo, charlie, delta, echo, foxtrot, golf, hotel, india, juliet, kilo, lima, mike, november, oscar, papa, quebec, romeo, sierra, tango, uniform, victor, whiskey." ;;
    reason) prompt="A train leaves a station at 9:40 and travels at 79 km/h. A second train leaves the same station at 10:05 on a parallel track at 95 km/h. At what time and how far from the station does the second train catch up with the first? Explain your reasoning."
            tokens=2048 thinking= ;;
  esac
  workload_args=(-p "$prompt" --chat $thinking -n "$tokens")
}

# gpu_id: the GPU flyx runs on, by UUID: CUDA and nvidia-smi number a machine's GPUs in different orders
gpu_id() {
  local all
  all=$(nvidia-smi --query-gpu=uuid --format=csv,noheader) || die "nvidia-smi failed"
  if [ "$(wc -l <<< "$all")" = 1 ]; then echo "$all"; return; fi
  grep -xF -- "${CUDA_VISIBLE_DEVICES:-none}" <<< "$all" ||
    die "several GPUs: name the one to measure, CUDA_VISIBLE_DEVICES=GPU-<UUID> (nvidia-smi -L)"
}
# gpu FIELD...: nvidia-smi's fields of it
gpu() { nvidia-smi -i "$GPU" --query-gpu="$1" --format=csv,noheader,nounits; }
# header: what a phase was run with: its date, flyx commit and configuration, and the GPU
header() {
  echo "# $(date -u +%Y-%m-%dT%H:%MZ), flyx ${FLYX_COMMIT:-unknown}, config $(basename "$CONFIG")"
  gpu name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used,memory.total
}

# real_card: the V of VRAM_SIZES this GPU is, its memory within 1 GiB of that card's
real_card() {
  local total v
  total=$(gpu memory.total)
  for v in "${VRAM_SIZES[@]}"; do
    if [ $((total - $(card_mib "$v"))) -gt -1024 ] && [ $((total - $(card_mib "$v"))) -lt 1024 ]; then
      echo "$v"
      return
    fi
  done
  die "this GPU ($total MiB) is no card of VRAM_SIZES (${VRAM_SIZES[*]})"
}
# cards: the cards fit loads: <V>, and <V>h with no display on it
cards() {
  local v
  for v in "${VRAM_SIZES[@]}"; do echo "$v"; [ "$HEADLESS" != 1 ] || echo "${v}h"; done
}
# card_flags CARD RAM: the flags loading a model here as on CARD in a machine of RAM GiB.  --vram-reserve holds back
# this GPU's free memory beyond the card's (less VRAM_OTHERS where a display is on it), and what its default keeps free
# of the card (docs/server.md: 384 MiB or a 40th), which an explicit value replaces.  Exit 3: this machine has too
# little memory free (64 MiB short is an idle card of that size).
card_flags() {
  local others=$VRAM_OTHERS used total reserve ram
  case $1 in *h) others=0 ;; esac
  total=$(gpu memory.total) && used=$(gpu memory.used) || return 1
  reserve=$(awk -v free=$((total - used)) -v card="$(card_mib "${1%h}")" -v others="$others" 'BEGIN {
    beyond = free - (card - others * 1024)
    if (beyond < -64) exit
    keep = card / 40 > 384 ? card / 40 : 384
    printf "%.2f", ((beyond > 0 ? beyond : 0) + keep) * 1048576 / 1e9 }')
  if [ -z "$reserve" ]; then echo "less free memory than a $1 GB card ($used MiB in use)" >&2; return 3; fi
  ram=$(python3 "$HERE/host_ram.py" "$2") || return $?
  echo "--ctx max --vram-reserve $reserve $ram"
}

# load BASE MODEL FLAGS...: one load as a user's --ctx max, a few tokens decoded: BASE.json, flyx bench's record (the
# context, the rounds), or BASE.fail where it does not load, neither where flyx failed otherwise; BASE.err its log
load() {
  local base=$1 st=0
  shift
  "$BIN/flyx" bench "$@" --prompts "$FLYX_SRC/bench/prompts/chat_short.jsonl" --limit 1 -n 16 --json "$base.json" \
    > /dev/null 2> "$base.err" || st=$?
  [ "$st" != 0 ] || return 0
  # flyx empties the record before it loads and writes it after; a status from 128 on is a signal's
  if [ "$st" -lt 128 ] && [ -e "$base.json" ] && [ ! -s "$base.json" ]; then
    mv "$base.json" "$base.fail"
  else
    rm -f "$base.json"
  fi
  return 1
}

download() { hf download "$@" > /dev/null || die "not downloaded: $*"; }
fetch() {
  export HF_XET_HIGH_PERFORMANCE=1
  local what t
  [ $# -gt 0 ] || set -- tiers ref drafters oneoff
  for what; do
    case $what in
      tiers) for t in "${TIERS[@]}"; do split_tier "$t"; download "$repo" "$file" --local-dir "$MODELS/$repo"; done ;;
      oneoff) for t in "${ONEOFF[@]}"; do split_tier "$t"; download "$repo" "$file" --local-dir "$MODELS/$repo"; done ;;
      ref) download "$REF_REPO" "${REF_FILES[@]}" --local-dir "$MODELS/$REF_REPO" ;;
      drafters) for t in "${DRAFTER_REPOS[@]}"; do download "$t"; done ;;
      *) die "unknown set $what" ;;
    esac
  done
}

speed() {
  local dir=$OUT/speed t d wl rep out card="--ctx 8192"
  if [ -n "${CARD:-}" ]; then
    out=$(real_card) || exit 1
    [ "$out" = "${CARD%h}" ] || die "CARD=$CARD: this GPU is a $out GB card"
    dir=$OUT/speed.${CARD}G
  fi
  rm -rf "$dir" "$OUT/cards.json"
  mkdir -p "$dir"
  header | tee "$dir/header.txt" || exit 1
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    if [ ! -f "$path" ]; then echo "$name: no $path, not timed" | tee -a "$dir/failures.txt"; continue; fi
    mkdir "$dir/$name"
    printf '%s\t%s\n' "$name" "$(stat -c %s "$path")" >> "$dir/sizes.tsv"
    cat "$path" > /dev/null  # into the page cache
    for d in "${DRAFTERS[@]}"; do
      if [ -n "${CARD:-}" ]; then card=$(card_flags "$CARD" "$RANK_RAM") || exit 1; fi
      nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$dir/$name/$d.vram" &
      sampler=$!
      for rep in $(seq "$REPS"); do
        for wl in "${WORKLOADS[@]}"; do
          workload "$wl"
          out=$dir/$name/$d.$wl.$rep
          # shellcheck disable=SC2046,SC2086  # flags are words
          if "$BIN/flyx" run "$path" "${workload_args[@]}" $(drafter_flags "$d") $card \
               > "$out.out" 2> "$out.err"; then
            : > "$out.ok"
          else
            echo "$name $d $wl $rep: exit $? (see $out.err)" | tee -a "$dir/failures.txt" >&2
          fi
        done
      done
      kill "$sampler"
      wait "$sampler" 2> /dev/null
      sampler=
      echo "$name $d: done"
      [ "$d" != plain ] || continue
      for wl in "${WORKLOADS[@]}"; do  # greedy: a drafted text is plain decoding's, byte for byte
        plain=$(first_ok "$dir/$name/plain.$wl") drafted=$(first_ok "$dir/$name/$d.$wl")
        if [ -z "$plain" ] || [ -z "$drafted" ]; then echo "$name $d $wl: not compared, a run failed"
        elif ! cmp -s "$plain" "$drafted"; then echo "$name $d $wl: DIFFERENT from plain"; fi
      done | tee -a "$dir/mismatches.txt" >&2
    done
  done
  header | tee -a "$dir/header.txt"  # the second: tiers_table.py reads no run that did not finish
}
# first_ok BASE: the text of BASE's first rep that exited 0
first_ok() {
  local ok
  for ok in "$1".*.ok; do [ ! -e "$ok" ] || { echo "${ok%.ok}.out"; return; }; done
}

oneoff() {
  local t
  rm -rf "$OUT/oneoff"
  mkdir -p "$OUT/oneoff"
  for t in "${ONEOFF[@]}"; do
    split_tier "$t"
    "$BIN/flyx" run "$path" --chat --no-think -n 96 --no-spec \
      -p "What is the capital of France? Answer in one sentence, then name three famous landmarks there." \
      > "$OUT/oneoff/$name.out" 2> "$OUT/oneoff/$name.err"
    echo "$name: exit $? (read $OUT/oneoff/$name.out)"
  done
}

kl() {
  local dir=$OUT/kl texts=() t
  rm -rf "$dir"
  mkdir -p "$dir"
  for t in "${KL_TEXTS[@]}"; do texts+=(--text "$t"); done
  header | tee "$dir/header.txt" || exit 1
  "$BIN/kld" "$MODELS/$REF_REPO/${REF_FILES[0]}" "${texts[@]}" --tokens "$KL_TOKENS" --save "$dir/ref.bin" \
    > "$dir/ref.txt" 2> "$dir/ref.err" || die "the reference failed (see $dir/ref.err)"
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    "$BIN/kld" "$path" "${texts[@]}" --tokens "$KL_TOKENS" --ref "$dir/ref.bin" > "$dir/$name.txt" 2> "$dir/$name.err"
    echo "$name: exit $? $(grep '^all' "$dir/$name.txt")"
  done
}

fit() {
  local dir=$OUT/fit t d c r base card st
  rm -rf "$dir" "$OUT/cards.json"
  mkdir -p "$dir"
  header | tee "$dir/header.txt" || exit 1
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    if [ ! -f "$path" ]; then echo "$name: no $path, not measured"; continue; fi
    cat "$path" > /dev/null  # into the page cache
    for c in $(cards); do
      for r in "${RAM_SIZES[@]}"; do
        mkdir -p "$dir/${c}G.${r}G"
        for d in "${DRAFTERS[@]}"; do
          base=$dir/${c}G.${r}G/$name.$d st=0
          card=$(card_flags "$c" "$r" 2> "$base.err") || st=$?
          case $st in
            0) ;;
            3) echo "$name $d ${c}G ${r}G: not measured: $(cat "$base.err")"; continue ;;
            *) die "$(cat "$base.err")" ;;
          esac
          # shellcheck disable=SC2046,SC2086  # flags are words
          load "$base" "$path" $card $(drafter_flags "$d")
          if [ -e "$base.json" ]; then echo "$name $d ${c}G ${r}G: loaded"
          elif [ -e "$base.fail" ]; then echo "$name $d ${c}G ${r}G: does not load"
          else echo "$name $d ${c}G ${r}G: not measured: flyx failed (see $base.err)"; fi
        done
      done
    done
  done | tee "$dir/log.txt"
}

table() {
  local tiers="${TIERS[*]%% *}" texts
  rm -f "$OUT/cards.json"
  tables table "$OUT" --tiers "$tiers" --drafters "${DRAFTERS[*]}" || exit 1
  [ -d "$OUT/fit" ] || return 0
  echo
  texts=$(cat "${KL_TEXTS[@]}" | sha256sum | cut -c1-12)
  tables fit "$OUT" --tiers "$tiers" --drafters "${DRAFTERS[*]}" --choosers "$(choosers)" \
    --block-drafters "$(block_drafters)" --cards "$(cards)" --ram "${RAM_SIZES[*]}" --rank-ram "$RANK_RAM" \
    --min-ctx "$MIN_CTX" ${MIN_TOK_S:+--min-tok-s "$MIN_TOK_S"} ${MAX_KL:+--max-kl "$MAX_KL"} --model "$MODEL" \
    ${PPL_BASIS:+--ppl-basis "$PPL_BASIS:$texts:$KL_TOKENS"}
}

# tok_s LOG: the decode speed in a flyx run's report
tok_s() { grep -o '= [0-9.]* tok/s' "$1" | tr -d '= '; }

pack() {
  local tier=${1:?usage: run_tiers.sh pack CONFIG TIER [DRAFTER...]} d word=none named=() files=() rec=() plain ok=1 wl
  shift
  find_tier "$tier"
  local logs=$OUT/pack/$tier  # the file too, until its texts are compared
  if [ $# = 0 ]; then
    d=$(tables order "$OUT" "$tier" --drafters "${DRAFTERS[*]}" --choosers "$(choosers)" \
          --block-drafters "$(block_drafters)") || exit 1
    # shellcheck disable=SC2086  # words
    set -- $d
  fi
  for d; do
    named+=("$d=$(drafter_word "$d")")
    files+=($(drafter_flags "$d" | grep -oE -- '--drafter-file [^ ]+'))
  done
  rm -rf "$logs" "$OUT/pack/$packed"
  mkdir -p "$logs"
  local gguf_flags=--no-spec packed_flags=--no-spec
  if [ $# -gt 0 ]; then
    word=${named[0]#*=} gguf_flags="$(drafter_flags "$1") --no-lookup" packed_flags=--no-lookup
    tables recommended "$OUT" "$tier" --drafters "${DRAFTERS[*]}" --named "${named[*]}" > "$logs/recommended.json" ||
      exit 1
    rec=(--recommended "$logs/recommended.json")
  fi
  "$BIN/flyx" pack "$path" ${files[@]+"${files[@]}"} ${rec[@]+"${rec[@]}"} -o "$logs/$packed" > "$logs/pack.log" 2>&1 ||
    die "$tier failed (see $logs/pack.log)"
  # The file as a user runs it, naming no drafter; its GGUF with the first drafter named; the file without a drafter.
  # No prompt lookup: the drafts are the drafter's, and the two speeds compare.
  for wl in "${WORKLOADS[@]}"; do
    workload "$wl"
    # shellcheck disable=SC2086  # flags are words
    "$BIN/flyx" run "$logs/$packed" "${workload_args[@]}" --ctx 8192 $packed_flags --rounds "$logs/packed.$wl.rounds" \
      > "$logs/packed.$wl.out" 2> "$logs/packed.$wl.err" &&
      "$BIN/flyx" run "$path" "${workload_args[@]}" --ctx 8192 $gguf_flags \
        > "$logs/gguf.$wl.out" 2> "$logs/gguf.$wl.err" &&
      "$BIN/flyx" run "$logs/$packed" "${workload_args[@]}" --ctx 8192 --no-spec \
        > "$logs/plain.$wl.out" 2> "$logs/plain.$wl.err" ||
      { echo "$tier $wl: a run failed (see $logs)" >&2; ok=; continue; }
    for plain in gguf plain; do
      cmp "$logs/packed.$wl.out" "$logs/$plain.$wl.out" >&2 || ok=
    done
    tables drafted "$logs/packed.$wl.rounds" "$word" ||
      { echo "$tier $wl: the packed file did not draft with $word alone" >&2; ok=; }
    echo "$tier $wl: packed $(tok_s "$logs/packed.$wl.err"), GGUF $(tok_s "$logs/gguf.$wl.err") ($word)"
  done
  [ -n "$ok" ] || die "$tier: $logs/$packed is not what its GGUF is"
  mv "$logs/$packed" "$OUT/pack/" && echo "$OUT/pack/$packed: ${named[*]:-no drafter}"
}

verify() {
  local dir=$OUT/verify card t pick flags st
  card=$(real_card) || exit 1
  # shellcheck disable=SC2086  # words
  [ $# -gt 0 ] || set -- "${TIERS[@]%% *}"
  rm -rf "$dir"
  mkdir -p "$dir"
  header | tee "$dir/header.txt" || exit 1
  for t; do
    find_tier "$t"
    st=0
    pick=$(tables pick-flags "$OUT" "$card" "$t" --words "$(drafter_words)") || st=$?
    case $st in 0) ;; 3) continue ;; *) exit 1 ;; esac
    flags=$(card_flags "$card" "$RANK_RAM") || exit 1
    # shellcheck disable=SC2086  # flags are words
    load "$dir/$t" "$OUT/pack/$packed" $flags $pick || echo "$t: failed (see $dir/$t.err)" >&2
  done
  echo
  tables verify "$OUT" "$card" "$RANK_RAM" --words "$(drafter_words)" --tiers "$*" | tee "$dir/verify.md"
}

manifest() {
  local files=() mib=() t v
  for t in "${TIERS[@]}"; do split_tier "$t"; files+=("$name=$packed"); done
  for v in "${VRAM_SIZES[@]}"; do mib+=("$v=$(card_mib "$v")"); done
  tables manifest "$OUT" --words "$(drafter_words)" --files "${files[*]}" --mib "${mib[*]}" --others "$VRAM_OTHERS" \
    ${SMALLER:+--smaller "$SMALLER"} > "$OUT/flyx-tiers.json" && mv "$OUT/flyx-tiers.json" "$OUT/pack/"
}

[ "${DRAFTERS[0]}" = plain ] || die "$CONFIG: DRAFTERS starts with plain, the text every drafted run is compared with"
for d in "${DRAFTERS[@]}"; do drafter_flags "$d" > /dev/null || exit 1; done
mkdir -p "$OUT"
sampler=
trap '[ -z "$sampler" ] || kill "$sampler" 2> /dev/null' EXIT
trap 'exit 130' INT TERM
case $PHASE in
  speed | oneoff | kl | fit | pack | verify) GPU=$(gpu_id) || exit 1 ;;&
  fetch | speed | oneoff | kl | fit | table | pack | verify | manifest) "$PHASE" "$@" ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
