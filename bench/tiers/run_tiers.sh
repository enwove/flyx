#!/usr/bin/env bash
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#
# One model's quantization tiers x speculative drafters in flyx: decode speed, file size, peak VRAM, and quality
# against the unquantized model. What to measure (tiers, drafters, reference) is a config file: models/*.sh.
#
#   run_tiers.sh fetch  CONFIG [tiers|ref|drafters|oneoff]...  download into $MODELS and the Hugging Face cache
#   run_tiers.sh speed  CONFIG    every tier x drafter on the four drafter workloads, $REPS reps (the timing GPU;
#                                 CARD=<V> or <V>h on a real card: each loaded as fit loads that card, into
#                                 $OUT/speed.<V>G or speed.<V>hG)
#   run_tiers.sh oneoff CONFIG    one short greedy prompt per ONEOFF file, output kept for reading
#   run_tiers.sh kl     CONFIG    KL / top-1 / ppl of every tier against the reference (a GPU that holds it)
#   run_tiers.sh fit    CONFIG    every tier x drafter loaded as on each card of VRAM_SIZES x RAM_SIZES (this GPU,
#                                 its memory held back: run it on a real card of each size, README step 6): whether
#                                 it loads as asked, and the context it gets
#   run_tiers.sh table  CONFIG    the results tables from $OUT (tiers_table.py), and the card table after fit
#                                 ($OUT/cards.json: tiers_table.py --cards merges several models' into one table)
#   run_tiers.sh pack   CONFIG TIER [DRAFTER...]   the tier packed with its drafters, in order (default: the
#                                 measured order, tiers_table.py --order), into $OUT/pack (flyx pack), then run as a
#                                 user would: the packed file naming no drafter against the GGUF with the first
#                                 drafter named (both with prompt lookup off: the packed file's drafts its drafter's),
#                                 and the packed file plain against plain decoding, text byte for byte
#   run_tiers.sh manifest CONFIG  $OUT/pack/flyx-tiers.json from $OUT/cards.json (table after fit): per card the
#                                 tiers to publish it with, for flyx run to pick from (README step 7)
#   run_tiers.sh verify CONFIG [TIER...]   on a real card: each packed file loaded as fit loaded the tiers (--ctx
#                                 max, VRAM_OTHERS held, half of RANK_RAM for flyx; --no-spec for a pick of plain
#                                 decoding, --no-lookup for a drafted one), its drafter and context against the card
#                                 table's pick on the card of this size ($OUT/cards.json: table first, under this
#                                 config's RANK_RAM, MIN_CTX, MIN_TOK_S and MAX_KL)
#
# A tier is one GGUF file (a split GGUF is not one), packed into pack/ under its name: two tiers of one name (letter
# case aside) are refused.
#
# Speed: bench/drafters_27b_common.sh's workloads (code, cache and list without thinking, 512 new tokens; reason
# with thinking, 2048), each configuration run as `flyx run` ships. The first rep of every drafted configuration that
# ran must be plain decoding's first that ran, text byte for byte (greedy); a difference goes to $OUT/mismatches.txt
# and is a bug to report, as does a workload no plain or no drafted rep ran (nothing compared). speed starts over:
# it removes an earlier run's speed/, failures.txt and mismatches.txt from $OUT (the header names one commit for all;
# with CARD, its own speed.<CARD>G instead), and cards.json, the card table made of the earlier run (fit removes it
# too). It closes speed-header.txt with a second header once every run and comparison is done:
# tiers_table.py counts no timing of a run without it (stopped or failed part way), nor a rep's that exited non-zero.
# Peak VRAM: nvidia-smi's memory.used sampled every 200 ms over a configuration's runs.
# KL: bench/quality/kld over KL_TEXTS (the config's, or texts/code.txt, texts/en.txt and bench/quality/texts/zh.txt;
# fixed copies so that runs at different commits compare), the first --start tokens prefilled and the next
# $KL_TOKENS teacher forced.
#
# Fit: a card of V GB (as sold; card_mib gives the memory.total of the smallest common card of that size) with
# VRAM_OTHERS GiB held by the system and other programs (Windows' desktop, a browser) is this GPU with --vram-reserve
# holding back the rest; a machine of R GiB of RAM gives flyx half of it (the other half for other programs) for its K/V
# and the layers it streams from RAM together (ram_flags: --ram-reserve, --kv-ram auto). Each load is `flyx run --ctx
# max` with a short prompt: the context the model gets, how much of it stays on the GPU, whether flyx streamed some of
# the tier's layers from RAM to hold it, and whether flyx dropped the drafter or kept it with 4-bit layers to fit are
# read from its log. Speed is each card's own: flyx streams layers to hold the context where the card cannot, which
# slows every token whatever the prompt, so run_tiers.sh speed with CARD=<V> (a desktop card) or <V>h (headless) loads
# each configuration as fit loads that card (--ctx max, the card's memory, half of RANK_RAM; README step 6), and the
# timing GPU's speeds (marked *) stand in for a card not timed so. A drafted tier slower than MIN_TOK_S on a card is not
# offered for it. The GPU must be at least the largest card, the machine's available RAM at least half the largest RAM
# size (a load beyond it is skipped); a larger GPU does not model the runtime flyx takes on a smaller one, so the card
# table's loads are each card's own (README step 6). table offers two tiers per card, ranked at RANK_RAM: the best KL
# that gets MIN_CTX tokens, and the best KL that gets the model's own context, each drafted at MIN_TOK_S or more.
#
# speed and kl may run on two machines (an unquantized 27B is 55 GB, more than most timing GPUs hold): copy both
# machines' $OUT into one directory (speed/, sizes.tsv, mismatches.txt, kl/) and run the table phase there.
#
# Environment: FLYX_SRC (the flyx checkout, default this script's), BIN (default $FLYX_SRC/build/bin), MODELS
# (default $HOME/models), OUT (default $HOME/tiers-out), REPS (2), KL_TOKENS (1024), FLYX_COMMIT (recorded).
# CUDA_VISIBLE_DEVICES names the GPU measured on a machine of several (one; with CUDA_DEVICE_ORDER=PCI_BUS_ID, or its
# GPU-<UUID>, so that it is the GPU nvidia-smi reads), else the phases that run flyx refuse.
# FLYX_DRAFTER is unset: it would choose the drafter of every run that names none (auto, a packed file).
set -uo pipefail
unset FLYX_DRAFTER
HERE=$(cd "$(dirname "$0")" && pwd)
PHASE=${1:?usage: run_tiers.sh fetch|speed|oneoff|kl|fit|table|pack|manifest|verify CONFIG}
CONFIG=${2:?usage: run_tiers.sh PHASE CONFIG}
shift 2
FLYX_SRC=${FLYX_SRC:-$(cd "$HERE/../.." && pwd)}
KL_TEXTS=("$HERE/texts/code.txt" "$HERE/texts/en.txt" "$FLYX_SRC/bench/quality/texts/zh.txt")
ONEOFF=()
VRAM_SIZES=(8 12 16 20 24 32)  # GB as sold: the cards to fit (the configuration may set its own)
RAM_SIZES=(16 32 48 64)        # GiB of the machine's RAM
RANK_RAM=32                    # the RAM size (one of RAM_SIZES) the tiers offered for a card are ranked at
MIN_CTX=32768                  # the fewest tokens of context a tier offered for a card gets
MIN_TOK_S=100                  # the slowest decode (tok/s, the card's own) a drafted tier offered for a card has
VRAM_OTHERS=2.5                # GiB of a card the system and other programs hold (a desktop: Windows', a browser)
HEADLESS=1                     # fit also loads each card headless (none of its memory held: <V>hG), table ranks it
PPL_BASIS=                     # models with the same (one tokenizer) are ranked against each other by ppl (--cards)
SMALLER=                       # flyx-tiers.json: the repository of a smaller model, for cards too small for this one
MAX_KL=                        # the most KL a recommended tier may have (none: any)
# card_mib V: nvidia-smi's memory.total of the smallest NVIDIA card of V GB (RTX 5060, 5070, 5070 Ti / 5080, RTX A4500,
# 4090, 5090); a size not listed is V GiB.
card_mib() {
  case $1 in
    8) echo 8151 ;; 12) echo 12227 ;; 16) echo 16303 ;; 20) echo 20470 ;; 24) echo 24564 ;; 32) echo 32607 ;;
    *) echo $(($1 * 1024)) ;;
  esac
}
source "$CONFIG"
MODEL=${MODEL:-$(basename "$CONFIG" .sh)}  # the name the card tables give the model
BIN=${BIN:-$FLYX_SRC/build/bin}
MODELS=${MODELS:-$HOME/models}
OUT=${OUT:-$HOME/tiers-out}
REPS=${REPS:-2}
KL_TOKENS=${KL_TOKENS:-1024}

# "name repo file" -> $name $repo $file $path
split_tier() { read -r name repo file <<< "$1"; path=$MODELS/$repo/$file; }
# flyx_file: the tier's packed file in $OUT/pack (split_tier's $file): its GGUF's name, .flyx for .gguf
flyx_file() { echo "$(basename "${file%.gguf}").flyx"; }

# Two tiers packed into one file name would overwrite each other's in pack/ under locks of their own (lock_tiers), and
# manifest and verify read one for both; letter case aside too, which a filesystem may not tell apart.
same_file=$(for t in "${TIERS[@]}"; do split_tier "$t"; printf '%s\t%s\n' "$(flyx_file)" "$name"; done |
            awk -F '\t' '{ f = tolower($1); x = $2 " (" $1 ")" }
                         f in seen { print seen[f] " and " x; exit }
                         { seen[f] = x }')
if [ -n "$same_file" ]; then
  echo "$CONFIG: tiers $same_file pack into one file in pack/ (letter case aside): rename a GGUF file" >&2
  exit 2
fi

mkdir -p "$OUT"
# an earlier table's: a table that fails (here on too) leaves none for pack, manifest or verify to read
[ "$PHASE" != table ] || rm -f "$OUT/cards.json" || { echo "table: $OUT/cards.json not removed" >&2; exit 1; }
if [ "${DRAFTERS[0]}" != plain ]; then
  echo "$CONFIG: DRAFTERS must start with plain, the text every drafted run is compared with" >&2
  exit 2
fi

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

# gpu_id: the GPU flyx runs on, as nvidia-smi -i names it: CUDA_VISIBLE_DEVICES's one, else this machine's only one.
# CUDA counts GPUs fastest first unless CUDA_DEVICE_ORDER=PCI_BUS_ID, nvidia-smi by bus: an index names the same GPU in
# both only then (a GPU-<UUID> always).
gpu_id() {
  local vis=${CUDA_VISIBLE_DEVICES-} count list
  if [ "${CUDA_VISIBLE_DEVICES+set}" = set ] && [ -z "$vis" ]; then
    echo "CUDA_VISIBLE_DEVICES is empty: CUDA sees no GPU (unset it, or name the one to measure)" >&2
    return 1
  fi
  list=$(nvidia-smi -L) || { echo "nvidia-smi -L failed: no GPU to measure" >&2; return 1; }
  count=$(grep -c '^GPU ' <<<"$list")
  if [ -z "$vis" ]; then
    [ "$count" = 1 ] && { echo 0; return; }
    echo "this machine has $count GPUs: name the one to measure in CUDA_VISIBLE_DEVICES" >&2
    return 1
  fi
  case $vis in *,*) echo "CUDA_VISIBLE_DEVICES=$vis: name one GPU" >&2; return 1 ;; GPU-*) echo "$vis"; return ;; esac
  if [ "$count" != 1 ] && [ "${CUDA_DEVICE_ORDER-}" != PCI_BUS_ID ]; then
    echo "CUDA_VISIBLE_DEVICES=$vis: set CUDA_DEVICE_ORDER=PCI_BUS_ID (or give its GPU-<UUID>), so that CUDA's GPU" \
      "$vis is nvidia-smi's" >&2
    return 1
  fi
  echo "$vis"
}

# gpu_mib FIELD: memory.total or memory.used of the GPU measured ($GPU), in MiB; an error where nvidia-smi gives none
gpu_mib() {
  local v
  v=$(nvidia-smi -i "$GPU" --query-gpu="$1" --format=csv,noheader,nounits) ||
    { echo "nvidia-smi could not read $1 of GPU $GPU" >&2; return 1; }
  [[ $v =~ ^[0-9]+$ ]] || { echo "nvidia-smi gave $1 of GPU $GPU as '$v', no MiB" >&2; return 1; }
  echo "$v"
}

# header: the run's date, flyx commit and config, and the GPU's state; an error where nvidia-smi cannot read it
header() {
  echo "# $(date -u +%Y-%m-%dT%H:%MZ), flyx ${FLYX_COMMIT:-unknown}, config $(basename "$CONFIG")"
  nvidia-smi -i "$GPU" --format=csv,noheader \
    --query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used,memory.total ||
    { echo "nvidia-smi could not read GPU $GPU for the header" >&2; return 1; }
}

# run DIR NAME WORKLOAD REP flags...: one `flyx run`, its stdout (the text) and stderr (the report) kept, and a
# NAME.WORKLOAD.REP.ok when it exited 0
run() {
  local dir=$1 name=$2 wl=$3 rep=$4
  shift 4
  "$BIN/flyx" run "$tier_path" "${workload_args[@]}" "$@" > "$dir/$name.$wl.$rep.out" 2> "$dir/$name.$wl.$rep.err"
  local status=$?
  if [ $status = 0 ]; then
    : > "$dir/$name.$wl.$rep.ok"
    echo "$tier $name $wl $rep: ok"
  else
    echo "$tier $name $wl $rep: exit $status" >&2
  fi
  return $status
}

# first_ok DIR NAME WORKLOAD: the text of the first rep that exited 0, or nothing
first_ok() {
  local rep
  for rep in $(seq 1 "$REPS"); do
    if [ -e "$1/$2.$3.$rep.ok" ]; then echo "$1/$2.$3.$rep.out"; return; fi
  done
}

# run_start FILE WHAT: FILE (a flyx run's stderr, appended to it next) begun with the line tiers_table.py reads the
# log's last run from (RUN_START: flyx prints no line every run starts with)
run_start() { echo "run_tiers.sh: flyx run, $2" > "$1"; }

# The VRAM sampler running, stopped when the script ends or is stopped (a nohup run killed).
sampler=
# start_sampler FILE: the GPU's memory.used every 200 ms into FILE, in the background
start_sampler() {
  nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$1" &
  sampler=$!
}
# stop_sampler [FILE]: the sampler stopped; with FILE, 1 where it had ended by itself (it stopped sampling, whatever
# its status), or killed here ended with another status than 143 or 0, or FILE holds no sample above 0 MiB or a line
# that is no MiB ([N/A]): its peak would be no peak
stop_sampler() {
  local st=143 ran=1
  if [ -n "$sampler" ]; then
    kill "$sampler" 2> /dev/null || ran=
    st=0
    wait "$sampler" 2> /dev/null || st=$?
    sampler=
  fi
  [ $# = 0 ] && return 0
  [ -n "$ran" ] && { [ "$st" = 143 ] || [ "$st" = 0 ]; } && grep -qE '^0*[1-9][0-9]*$' "$1" &&
    ! grep -qvE '^([0-9]+)?$' "$1"
}
trap stop_sampler EXIT
trap 'stop_sampler; exit 130' INT TERM

speed() {
  source "$FLYX_SRC/bench/drafters_27b_common.sh"  # set_workload_args: the drafter benchmark's workloads
  # The timing GPU's run: its tier directories in $OUT/speed, the rest in $OUT. A real card's (CARD): all of it in
  # $OUT/speed.<CARD>G, the directory the table reads that card's speeds from, so that a timing run in the same $OUT
  # stays.
  local card_flags=() total used ram st root=$OUT/speed meta=$OUT
  if [ -n "${CARD:-}" ]; then  # a real card, each configuration loaded as fit loads it
    if ! [[ $CARD =~ ^[0-9]+h?$ ]] || ! printf '%s\n' "${VRAM_SIZES[@]}" | grep -qx "${CARD%h}"; then
      echo "speed: CARD=$CARD is no card of VRAM_SIZES (${VRAM_SIZES[*]}): <V> or <V>h (headless), as 16 or 16h" >&2
      return 2
    fi
    total=$(gpu_mib memory.total) || return 1
    local m
    st=0
    m=$(card_mib "${CARD%h}")
    if [ $(( (m - total) * (m - total) )) -gt $((1024 * 1024)) ]; then  # as verify: a real card of that size
      echo "speed: this GPU ($total MiB) is no ${CARD%h} GB card ($m MiB, within 1 GiB): CARD times a real card" >&2
      return 2
    fi
    ram=$(ram_flags "$RANK_RAM") || st=$?
    ram_status "$st" speed "$RANK_RAM" ||
      { [ "$st" != 3 ] || echo "speed: less than $((RANK_RAM / 2)) GiB of RAM available" >&2; return 1; }
    root=$OUT/speed.${CARD}G meta=$root
  fi
  # An earlier run's results would enter this one's medians and exclusions under this run's header; cards.json, the
  # card table made of them, would outlive them.
  rm -rf "$root" "$meta/failures.txt" "$meta/mismatches.txt" "$OUT/cards.json" ||
    { echo "speed: an earlier run's results in $meta not removed" >&2; return 1; }
  mkdir -p "$root" || return 1
  header | tee "$meta/speed-header.txt" || return 1
  if [ -n "${CARD:-}" ]; then
    echo "card: ${CARD}G as fit loads it (--ctx max, RAM $RANK_RAM GB)" | tee -a "$meta/speed-header.txt" || return 1
  fi
  : > "$meta/sizes.tsv" || return 1
  local t d wl rep flags dir plain_text text
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    tier=$name tier_path=$path
    dir=$root/$tier
    # its directory once its file is there: none for a tier speed runs nothing of
    if [ ! -f "$tier_path" ]; then
      echo "$tier: $tier_path missing, skipped" | tee -a "$meta/failures.txt" || return 1
      continue
    fi
    mkdir -p "$dir" || return 1
    printf '%s\t%s\n' "$tier" "$(stat -c %s "$tier_path")" >> "$meta/sizes.tsv" || return 1
    cat "$tier_path" > /dev/null  # into the page cache: every timed load reads it from memory
    for d in "${DRAFTERS[@]}"; do
      flags=$(drafter_flags "$d") || continue
      if [ -n "${CARD:-}" ]; then
        local others=$VRAM_OTHERS res
        case $CARD in *h) others=0 ;; esac
        used=$(gpu_mib memory.used) || return 1
        res=$(reserve "$total" "$used" "$(card_mib "${CARD%h}")" "$others")
        [ -n "$res" ] || { echo "speed: this GPU has less free memory than a ${CARD}G card" >&2; return 1; }
        st=0
        ram=$(ram_flags "$RANK_RAM") || st=$?
        ram_status "$st" speed "$RANK_RAM" ||
          { [ "$st" != 3 ] || echo "speed: less than $((RANK_RAM / 2)) GiB of RAM available" >&2; return 1; }
        # shellcheck disable=SC2206  # ram_flags' words
        card_flags=(--ctx max --vram-reserve "$res" $ram)
      fi
      start_sampler "$dir/$d.vram"
      for rep in $(seq 1 "$REPS"); do
        for wl in code cache list reason; do
          set_workload_args "$wl"
          # shellcheck disable=SC2086  # flags are words
          run "$dir" "$d" "$wl" "$rep" $flags ${card_flags[@]+"${card_flags[@]}"} ||
            echo "$tier $d $wl $rep: exit (see $dir/$d.$wl.$rep.err)" >> "$meta/failures.txt" || return 1
        done
      done
      if ! stop_sampler "$dir/$d.vram"; then
        echo "speed: $tier $d: the VRAM sampler (nvidia-smi -lms) failed: no peak VRAM ($dir/$d.vram)" >&2
        return 1
      fi
      [ "$d" = plain ] && continue
      # each written, or the run stops before its closing header: one not written would be no exclusion
      for wl in code cache list reason; do
        plain_text=$(first_ok "$dir" plain "$wl") text=$(first_ok "$dir" "$d" "$wl")
        if [ -z "$plain_text" ]; then
          echo "$tier $d $wl: not compared, no plain rep ran" | tee -a "$meta/mismatches.txt" >&2 || return 1
        elif [ -z "$text" ]; then
          echo "$tier $d $wl: not compared, no rep of it ran" | tee -a "$meta/mismatches.txt" >&2 || return 1
        elif ! cmp -s "$plain_text" "$text"; then
          echo "$tier $d $wl: DIFFERENT from plain" | tee -a "$meta/mismatches.txt" >&2 || return 1
        fi
      done
    done
  done
  # the closing header: every tier's runs and their comparisons done (tiers_table.py: a run without it did not finish)
  header | tee -a "$meta/speed-header.txt" || return 1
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
  header | tee "$dir/header.txt" || return 1
  if [ ! -s "$dir/ref.bin" ]; then  # written whole or not at all: a stopped run leaves no part of it to reuse
    "$BIN/kld" "$MODELS/$REF_REPO/${REF_FILES[0]}" "${texts[@]}" --tokens "$KL_TOKENS" --save "$dir/ref.bin.tmp" \
      > "$dir/ref.txt" 2> "$dir/ref.err" && mv "$dir/ref.bin.tmp" "$dir/ref.bin" ||
      { echo "reference failed (see $dir/ref.err)" >&2; return 1; }
  fi
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    "$BIN/kld" "$path" "${texts[@]}" --tokens "$KL_TOKENS" --ref "$dir/ref.bin" > "$dir/$name.txt" 2> "$dir/$name.err"
    echo "$name: exit $? $(grep '^all' "$dir/$name.txt")"
  done
}

# tok_s FILE: the decode speed in a `flyx run` report
tok_s() { grep -o '= [0-9.]* tok/s' "$1" | tail -1 | tr -dc '0-9.'; }

# flag_words NAME: configuration NAME's flags (drafter_flags) as flyx run reads them, words parted by any blanks: kind
# (its --drafter word, "" none), has_file (1 where it names a --drafter-file) and nospec (1 for --no-spec); 1 where
# drafter_flags gives it none, 2 for a --drafter=WORD or --drafter-file=PATH, which flyx run refuses
flag_words() {
  local flags w i
  kind="" has_file=0 nospec=0 drafter_file=""
  flags=$(drafter_flags "$1") || return 1
  read -r -d '' -a w <<< "$flags" || true  # every line's words, as flyx run gets them (-d '': to the end)
  for ((i = 0; i < ${#w[@]}; i++)); do
    case ${w[i]} in
      --drafter) kind=${w[i + 1]:-} ;;
      --drafter-file) has_file=1 drafter_file=${w[i + 1]:-} ;;
      --no-spec) nospec=1 ;;
      --drafter=* | --drafter-file=*)
        echo "$CONFIG: $1: ${w[i]}: flyx run takes ${w[i]%%=*} and its value as two words" >&2
        return 2 ;;
    esac
  done
}

# choosers: the configurations naming no drafter a packed file can record: one that chooses as it runs (auto, all,
# --drafter auto|all) or names none (--drafter none); plain decoding (--no-spec) is the reference, not one of them
choosers() {
  local d kind has_file nospec drafter_file
  for d in "${DRAFTERS[@]}"; do
    flag_words "$d" || continue
    case $kind in
      auto | all | none) printf ' %s' "$d" ;;
      "") ((nospec)) || printf ' %s' "$d" ;;
    esac
  done
}
# file_drafters: the configurations drafting with a block drafter (DFlash2's, DSpine's, ...: their --drafter word is
# none of mtp, none, auto, all; a --drafter-file with no word is taken as one), of which a packed file holds one, flyx
# taking one block drafter a model beside its MTP layer (an MTP GGUF of its own included); tiers_table.py --files.
# llama.cpp's DSpark GGUF (--drafter dspark with a .gguf file, a Hub GGUF's NAME:QUANT, or none: flyx finds the
# sidecar) is none: a file holds it beside a block drafter (models/drafters/registry.cpp), DeepSpec's (a repository
# of safetensors, a .flyx) is one.
file_drafters() {
  local d kind has_file nospec drafter_file
  for d in "${DRAFTERS[@]}"; do
    flag_words "$d" || continue
    case $kind in
      mtp | none | auto | all) ;;
      dspark)
        case $drafter_file in
          "" | *.gguf | *.GGUF | *:*) ;;
          *) printf ' %s' "$d" ;;
        esac ;;
      "") if ((has_file)); then printf ' %s' "$d"; fi ;;
      *) printf ' %s' "$d" ;;
    esac
  done
}

pack() {
  local usage="usage: run_tiers.sh pack CONFIG TIER [DRAFTER...]"
  local tier=${1:?$usage} t found= flags first_flags= word words=() named=() files=() dir=$OUT/pack wl ok=1 a b c d
  local drafter
  shift
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    if [ "$name" = "$tier" ]; then found=1; break; fi
  done
  [ -n "$found" ] || { echo "pack: no tier $tier in $CONFIG" >&2; return 2; }
  lock_tiers "$tier" || return 1
  if [ $# -eq 0 ]; then  # the measured order
    local measured
    measured=$(python3 "$HERE/tiers_table.py" --order "$OUT" "$tier" --choosers "$(choosers)" \
                 --files "$(file_drafters)" -- "${DRAFTERS[@]}") ||
      { echo "pack: $tier: tiers_table.py --order failed" >&2; return 1; }
    # shellcheck disable=SC2086  # words
    set -- $measured
  fi
  [ $# -gt 0 ] || echo "pack: $tier: no drafter measured that matched plain decoding; packed recommending none"
  for d in "$@"; do
    flags=$(drafter_flags "$d") || return 2
    # shellcheck disable=SC2086  # flags are words: --drafter WORD [--drafter-file REPO]
    set -- $flags
    if [ "${1:-}" != --drafter ]; then
      echo "pack: $d's flags name no drafter (--drafter WORD), nothing to recommend" >&2
      return 2
    fi
    word=$2
    case " ${words[*]} " in
      *" $word "*) echo "pack: --drafter $word named twice" >&2; return 2 ;;
    esac
    case $word in auto | all | none) echo "pack: $d: --drafter $word names no drafter to record" >&2; return 2 ;; esac
    shift 2  # what is left, a --drafter-file, is packed beside the model
    words+=("$word") named+=("$d=$word") files+=("$@")
    [ -n "$first_flags" ] || first_flags=$flags
  done
  # The file is packed into unverified/<TIER>/ (this pack's alone: lock_tiers), beside the logs of its runs, and moved
  # into pack/ (what manifest and verify read, its drafters from its own header) once its texts matched: a pack that
  # fails or is stopped leaves no file of the tier there, and the next pack of the tier starts its stage over. Its
  # logs move to pack/ once it has decided, under the names the messages give.
  local flyx_name rec=() stage=$dir/unverified/$tier
  flyx_name=$(flyx_file)
  local packed=$stage/$flyx_name
  rm -rf "$stage" && mkdir -p "$stage" || { echo "pack: $tier: its stage $stage not made afresh" >&2; return 1; }
  if [ -f "$dir/mismatches.txt" ]; then  # this tier's lines from an earlier pack of it go (grep: 1, none left)
    { grep -v "^  $tier " "$dir/mismatches.txt" > "$stage/mismatches.txt" || [ $? = 1 ]; } &&
      mv "$stage/mismatches.txt" "$dir/mismatches.txt" ||
      { echo "pack: $tier: an earlier pack's lines in $dir/mismatches.txt not removed" >&2; return 1; }
  fi
  rm -f "$dir/$flyx_name" || { echo "pack: $tier: the earlier $dir/$flyx_name not removed" >&2; return 1; }
  if [ ${#named[@]} -gt 0 ]; then
    python3 "$HERE/tiers_table.py" --recommended "$OUT" "$tier" "${named[@]}" -- "${DRAFTERS[@]}" \
      > "$stage/$tier.json" || return 1
    rec=(--recommended "$stage/$tier.json")
  fi
  if ! "$BIN/flyx" pack "$path" "${files[@]}" "${rec[@]}" -o "$packed" \
       > "$stage/$tier.pack.out" 2> "$stage/$tier.pack.err"; then
    pack_logs "$stage" "$dir" "$tier"
    echo "pack: $tier failed (see $dir/$tier.pack.err)" >&2
    return 1
  fi
  echo "$tier: $packed (${words[*]}), $(wc -c < "$packed" | tr -d ' ') bytes"
  if [ ${#named[@]} -eq 0 ]; then
    echo "$tier: packed with no drafter, nothing to compare it with"
    pack_logs "$stage" "$dir" "$tier" || return 1
    mv "$packed" "$dir/$flyx_name" || { echo "pack: $tier: $packed not moved into $dir" >&2; return 1; }
    rm -rf "$stage" || { echo "pack: $tier: its stage $stage not removed" >&2; return 1; }
    return 0
  fi
  word=${words[0]} flags=$first_flags drafter=${named[0]%%=*}
  source "$FLYX_SRC/bench/drafters_27b_common.sh"
  for wl in code cache list reason; do
    set_workload_args "$wl"
    # prompt lookup off in both drafted runs: the packed file's drafts are then its drafter's (--drafted), and the two
    # speeds compare; its rounds (--rounds) beside its log, as --drafted reads them
    run_start "$stage/$tier.packed.$wl.err" "pack $tier $wl: the packed file" ||
      { echo "pack: $tier: $stage/$tier.packed.$wl.err not written" >&2; return 1; }
    "$BIN/flyx" run "$packed" "${workload_args[@]}" --no-lookup --rounds "$stage/$tier.packed.$wl.rounds" \
      > "$stage/$tier.packed.$wl.out" 2>> "$stage/$tier.packed.$wl.err"
    a=$?
    # shellcheck disable=SC2086  # flags are words
    "$BIN/flyx" run "$path" "${workload_args[@]}" $flags --no-lookup > "$stage/$tier.gguf.$wl.out" \
      2> "$stage/$tier.gguf.$wl.err"
    b=$?
    "$BIN/flyx" run "$packed" "${workload_args[@]}" --no-spec > "$stage/$tier.plain.$wl.out" \
      2> "$stage/$tier.plain.$wl.err"
    c=$?
    if [ "$a$b$c" != 000 ] || ! cmp -s "$stage/$tier.packed.$wl.out" "$stage/$tier.gguf.$wl.out" ||
       ! cmp -s "$stage/$tier.packed.$wl.out" "$stage/$tier.plain.$wl.out"; then
      echo "  $tier $wl: exit $a/$b/$c, the packed file's text is not the GGUF's or plain decoding's" |
        tee -a "$dir/mismatches.txt" >&2
      ok=
    fi
    # Equal texts do not show that it drafted (greedy decoding is the same with any drafter or none): the packed file
    # must say it took its first recommended drafter (this GPU gives every drafter the context asked) and neither
    # dropped it nor took another, its decode's report must be complete with no round of prompt lookup's, and its
    # rounds must give that drafter's drafts (tiers_table.py --drafted).
    if ! python3 "$HERE/tiers_table.py" --drafted "$stage/$tier.packed.$wl.err" "$word"; then
      echo "  $tier $wl: the packed file did not draft with its recommended drafter $word" \
        "(see $dir/$tier.packed.$wl.err)" | tee -a "$dir/mismatches.txt" >&2
      ok=
    fi
    echo "$tier $wl: packed $(tok_s "$stage/$tier.packed.$wl.err") tok/s," \
      "GGUF with $drafter $(tok_s "$stage/$tier.gguf.$wl.err") tok/s"
  done
  pack_logs "$stage" "$dir" "$tier" || return 1
  [ -n "$ok" ] || { echo "pack: $tier: $packed stays unverified, not in $dir" >&2; return 1; }
  mv "$packed" "$dir/$flyx_name" || { echo "pack: $tier: $packed not moved into $dir" >&2; return 1; }
  rm -rf "$stage" || { echo "pack: $tier: its stage $stage not removed" >&2; return 1; }
  echo "$tier: $dir/$flyx_name"
}

# pack_logs STAGE DIR TIER: a pack's logs of TIER (flyx pack's, its runs' and their rounds), written in its STAGE,
# moved to DIR under the same names in place of an earlier pack's; 1 where they could not be
pack_logs() {
  local f
  rm -f "$2/$3".pack.{out,err} "$2/$3".{packed,gguf,plain}.*.{out,err,rounds} ||
    { echo "pack: $3: an earlier pack's logs in $2 not removed" >&2; return 1; }
  for f in "$1/$3".*.out "$1/$3".*.err "$1/$3".*.rounds; do
    [ -e "$f" ] || continue
    mv -f "$f" "$2/" || { echo "pack: $3: its logs not moved from $1 into $2" >&2; return 1; }
  done
}

# lock_tiers TIER...: each TIER's $OUT/pack/.lock.<TIER> locked (flock, exclusive) until this script exits, on file
# descriptors 10 and up: a pack of a tier replaces the file and logs a verify of it reads, and two packs or verifies
# of one tier would mix theirs. None waits: 1, said, where another holds one.
lock_tiers() {
  local fd=10 t locked=" "
  mkdir -p "$OUT/pack" || return 1
  for t in "$@"; do
    case $locked in *" $t "*) continue ;; esac
    eval "exec $fd>> \"\$OUT/pack/.lock.\$t\"" || return 1
    flock -n "$fd" || { echo "another pack or verify of $t is running" >&2; return 1; }
    locked+="$t " fd=$((fd + 1))
  done
}

# drafter_words: each configuration's --drafter word, NAME=WORD (plain decoding, --no-spec: none), as flyx-tiers.json
# names a pick's drafter and flyx run takes it (a configuration with other flags has none)
drafter_words() {
  local d kind has_file nospec drafter_file
  for d in "${DRAFTERS[@]}"; do
    flag_words "$d" || continue
    if [ -n "$kind" ]; then printf ' %s=%s' "$d" "$kind"; elif ((nospec)); then printf ' %s=none' "$d"; fi
  done
}

# manifest: $OUT/pack/flyx-tiers.json from $OUT/cards.json (table after fit), published beside the packed files
# (README step 7)
manifest() {
  local files=() mibs=() t v
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    files+=("$name=$(flyx_file)")
  done
  for v in "${VRAM_SIZES[@]}"; do mibs+=("$v=$(card_mib "$v")"); done
  mkdir -p "$OUT/pack"
  # written whole or not at all: a refused manifest leaves an earlier one as it was
  python3 "$HERE/tiers_table.py" --manifest "$OUT" --mib "${mibs[*]}" --others "$VRAM_OTHERS" \
    ${SMALLER:+--smaller "$SMALLER"} --words "$(drafter_words)" -- "${files[@]}" > "$OUT/pack/flyx-tiers.json.tmp" &&
    mv "$OUT/pack/flyx-tiers.json.tmp" "$OUT/pack/flyx-tiers.json" ||
    { rm -f "$OUT/pack/flyx-tiers.json.tmp"; return 1; }
}

# ram_flags R: the flags giving flyx what a machine of R GiB of RAM gives it, half of it (the other half for other
# programs), for the layers it streams from RAM and its K/V together: --ram-reserve keeps the rest of this machine's
# available memory free (host_ram.py, available as flyx reads it, a cgroup's limits included), and --kv-ram is left
# auto, so that the K/V takes what the streamed layers leave of that half (an explicit --kv-ram is granted beside
# them: core/plan/host_keep.cpp kv_host_budget). Exit 3, nothing printed, where this machine has less than half of R
# available; another status where its memory could not be read (ram_status).
ram_flags() { python3 "$HERE/host_ram.py" "$1"; }
# ram_status STATUS PHASE R: what a ram_flags exit status means for PHASE: 0 measured, 3 (host_ram.py SHORT) this
# machine has less than half of R available, any other an error reading its memory (said here, the phase to stop)
ram_status() {
  case $1 in
    0 | 3) return "$1" ;;
    *) echo "$2: this machine's available RAM could not be read (bench/tiers/host_ram.py $3 exited $1)" >&2; return 1 ;;
  esac
}

# reserve TOTAL USED CARD_MIB OTHERS: the GB (10^9 bytes, what --vram-reserve takes) of this GPU's free memory beyond
# what a card of CARD_MIB with OTHERS GiB held leaves flyx (MiB in), plus what flyx keeps free of that card by default
# (--vram-reserve auto: the larger of 384 MiB and a 40th of the card, docs/server.md): an explicit --vram-reserve
# replaces that default, so without it a load would get more of the card than `flyx run` gives a user. A GPU up to
# 64 MiB short of the card counts as the card: an idle real card of that size shows a few MiB used
# (nvidia-persistenced, a console). Nothing when it is smaller.
reserve() {
  awk -v t="$1" -v u="$2" -v m="$3" -v o="$4" 'BEGIN { f = t - u - (m - o * 1024); if (f < -64) exit
                                                     a = (m / 40 > 384 ? m / 40 : 384)
                                                     r = ((f < 0 ? 0 : f) + a) * 1048576 / 1e9; printf "%.2f", r }'
}

# policy: what table ranks the cards by beside RANK_RAM, as --verify and --pick-flags hold cards.json to it
policy() { echo "min_ctx=$MIN_CTX min_tok_s=${MIN_TOK_S:-} max_kl=${MAX_KL:-}"; }

# verify: the packed files on this real card, loaded as fit loaded the tiers (with --pick-flags': the card's pick of
# plain decoding as flyx loads a manifest's none, a drafted one with prompt lookup off so that its drafts are the
# drafter's), against the card table's picks for the card of this size ($OUT/cards.json)
verify() {
  local dir=$OUT/verify t total used res card= v best= m ram st tiers=("$@") known flags named=()
  total=$(gpu_mib memory.total) || return 1
  for v in "${VRAM_SIZES[@]}"; do  # the card of VRAM_SIZES this one is: the nearest memory.total
    m=$(card_mib "$v")
    if [ -z "$best" ] || [ $(( (m - total) * (m - total) )) -lt "$best" ]; then
      best=$(( (m - total) * (m - total) )) card=$v
    fi
  done
  if [ -z "$card" ] || [ "$best" -gt $((1024 * 1024)) ]; then
    echo "verify: this GPU ($total MiB) is no card of VRAM_SIZES (${VRAM_SIZES[*]}) within 1 GiB" >&2
    return 2
  fi
  [ ${#tiers[@]} -gt 0 ] || for t in "${TIERS[@]}"; do tiers+=("${t%% *}"); done
  for t in "${tiers[@]}"; do
    known=$(printf '%s\n' "${TIERS[@]}" | awk -v t="$t" '$1 == t')
    [ -n "$known" ] || { echo "verify: no tier $t in $CONFIG" >&2; return 2; }
  done
  lock_tiers "${tiers[@]}" || return 1  # all of them, to the check of every load against cards.json below
  mkdir -p "$dir"
  header | tee "$dir/header.txt" || return 1
  echo "this GPU: $total MiB, the ${card} GB card of fit; RAM $RANK_RAM GB (half of it for flyx)" |
    tee -a "$dir/header.txt"
  for t in "${tiers[@]}"; do
    # an earlier run's load is not this one's
    rm -f "$dir/$t.out" "$dir/$t.err" "$dir/$t.ok" "$dir/$t.rounds" ||
      { echo "verify: $t: an earlier load's logs in $dir not removed" >&2; return 1; }
    split_tier "$(printf '%s\n' "${TIERS[@]}" | awk -v t="$t" '$1 == t')"
    local packed=$OUT/pack/$(flyx_file)
    named+=("$t=$(basename "$packed")")
    [ -f "$packed" ] || { echo "$t: $packed missing (pack it here, or copy it)" | tee "$dir/$t.err"; continue; }
    flags=$(python3 "$HERE/tiers_table.py" --pick-flags "$OUT" "$card" "$RANK_RAM" --words "$(drafter_words)" \
      --policy "$(policy)" "$t") || return 1
    used=$(gpu_mib memory.used) || return 1
    res=$(reserve "$total" "$used" "$(card_mib "$card")" "$VRAM_OTHERS")
    [ -n "$res" ] || { echo "verify: $used MiB of this GPU in use: less free than the card fit loaded" >&2; return 1; }
    st=0
    ram=$(ram_flags "$RANK_RAM") || st=$?
    ram_status "$st" verify "$RANK_RAM" ||
      { [ "$st" != 3 ] || echo "verify: less than $((RANK_RAM / 2)) GiB of RAM available" >&2; return 1; }
    run_start "$dir/$t.err" "verify $t" || return 1
    # shellcheck disable=SC2086  # ram_flags' and --pick-flags' words
    if "$BIN/flyx" run "$packed" -p "Hello." -n 16 --ctx max --vram-reserve "$res" $ram $flags \
         --rounds "$dir/$t.rounds" > "$dir/$t.out" 2>> "$dir/$t.err"; then
      : > "$dir/$t.ok" || return 1
    fi
  done
  python3 "$HERE/tiers_table.py" --verify "$OUT" "$card" "$RANK_RAM" --words "$(drafter_words)" --policy "$(policy)" \
    "${named[@]}" |
    tee "$dir/verify.md"
}

# fit_skipped TIER DRAFTER CARD WHY: the load not measured at any RAM size (TIER.DRAFTER.skipped saying WHY), so that
# the tables say so and manifest refuses the card rather than ranking it without it
fit_skipped() {
  local r
  for r in "${RAM_SIZES[@]}"; do
    mkdir -p "$OUT/fit/${3}G.${r}G"
    echo "$4" > "$OUT/fit/${3}G.${r}G/$1.$2.skipped"
  done
}

# fit: every tier x drafter x card x RAM size, one load each (a short prompt, --ctx max), kept in OUT/fit/: its log
# (.out, .err) and, once flyx has exited, .ok where it loaded or .fail where it did not (a bare .err, not measured: fit
# stopped while it ran, or flyx was killed by a signal or failed after it had loaded)
fit() {
  local dir=$OUT/fit t d v r flags res ram st run_dir total used others
  # an earlier run's loads would mix with this one's under its header; the card table's picks (cards.json) are theirs
  rm -rf "$dir" "$OUT/cards.json" || { echo "fit: an earlier run's loads in $dir not removed" >&2; return 1; }
  mkdir -p "$dir"
  header | tee "$dir/header.txt" || return 1
  total=$(gpu_mib memory.total) || return 1
  local cards=("${VRAM_SIZES[@]}")
  if [ "$HEADLESS" = 1 ]; then for v in "${VRAM_SIZES[@]}"; do cards+=("${v}h"); done; fi  # each one headless too
  for t in "${TIERS[@]}"; do
    split_tier "$t"
    tier=$name tier_path=$path
    if [ ! -f "$tier_path" ]; then  # every load of it not measured: the cards are incomplete, not without the tier
      echo "$tier: $tier_path missing, skipped" | tee -a "$dir/failures.txt"
      for d in "${DRAFTERS[@]}"; do
        drafter_flags "$d" > /dev/null || continue
        for v in "${cards[@]}"; do fit_skipped "$tier" "$d" "$v" "the tier's file $tier_path missing"; done
      done
      continue
    fi
    cat "$tier_path" > /dev/null
    for d in "${DRAFTERS[@]}"; do
      flags=$(drafter_flags "$d") || continue
      for v in "${cards[@]}"; do
        used=$(gpu_mib memory.used) || return 1  # before the load
        others=$VRAM_OTHERS
        case $v in *h) others=0 ;; esac  # a headless card (<V>h) holds back no desktop
        res=$(reserve "$total" "$used" "$(card_mib "${v%h}")" "$others")
        if [ -z "$res" ]; then  # not measured (the tables say so, and manifest refuses the card), not "does not load"
          echo "$tier $d ${v}G: larger than this GPU's free memory, skipped" | tee -a "$dir/failures.txt"
          fit_skipped "$tier" "$d" "$v" "larger than this GPU's free memory ($used MiB in use)"
          continue
        fi
        for r in "${RAM_SIZES[@]}"; do
          run_dir=$dir/${v}G.${r}G
          mkdir -p "$run_dir"
          st=0
          ram=$(ram_flags "$r") || st=$?
          ram_status "$st" fit "$r" || st=$?
          if [ "$st" = 3 ]; then  # not measured (the tables say so), which is not "does not load"
            echo "$tier $d ${v}G ${r}G: half of it larger than this machine's available RAM, skipped" |
              tee -a "$dir/failures.txt" "$run_dir/$tier.$d.skipped"
            continue
          fi
          [ "$st" = 0 ] || return 1
          st=0
          # shellcheck disable=SC2086  # flags and ram_flags' are words
          "$BIN/flyx" run "$tier_path" -p "Hello." -n 16 --ctx max $flags --vram-reserve "$res" \
            $ram > "$run_dir/$tier.$d.out" 2> "$run_dir/$tier.$d.err" || st=$?
          if [ "$st" = 0 ]; then
            : > "$run_dir/$tier.$d.ok"
            echo "$tier $d ${v}G ${r}G: $(grep -o 'context [0-9]* tokens' "$run_dir/$tier.$d.err" | tail -1)"
          elif [ "$st" -ge 128 ] || grep -q -- '--ctx max: context [0-9]* tokens' "$run_dir/$tier.$d.err"; then
            # killed by a signal, or failed once it had loaded: whether it loads is not known (a bare .err)
            echo "$tier $d ${v}G ${r}G: exit $st, not measured (see $run_dir/$tier.$d.err)" |
              tee -a "$dir/failures.txt" >&2
          else
            : > "$run_dir/$tier.$d.fail"
            echo "$tier $d ${v}G ${r}G: did not load" >&2  # more RAM may: flyx streams layers into it
          fi
        done
      done
    done
  done
}

for d in "${DRAFTERS[@]}"; do  # flags flyx run would refuse, refused here once (flag_words)
  st=0
  flag_words "$d" || st=$?
  [ "$st" != 2 ] || exit 2
done
case $PHASE in speed | oneoff | kl | fit | pack | verify) GPU=$(gpu_id) || exit 1 ;; esac  # the GPU they measure
case $PHASE in
  pack | verify) command -v flock > /dev/null ||
    { echo "$PHASE: no flock (util-linux), which locks the tiers it packs or verifies (lock_tiers)" >&2; exit 1; } ;;
esac

case $PHASE in
  fetch) fetch "$@" ;;
  speed) speed ;;
  oneoff) oneoff ;;
  kl) kl ;;
  table)
    python3 "$HERE/tiers_table.py" "$OUT" "${TIERS[@]%% *}" -- "${DRAFTERS[@]}" || exit 1
    if [ -d "$OUT/fit" ]; then
      echo
      # the cards fit loads, each then its headless twin with HEADLESS=1: one fit made no directory of is incomplete
      cards=()
      for v in "${VRAM_SIZES[@]}"; do cards+=("$v"); [ "$HEADLESS" != 1 ] || cards+=("${v}h"); done
      python3 "$HERE/tiers_table.py" --fit "$OUT" --cards "${cards[*]}" --ram "${RAM_SIZES[*]}" \
        --rank-ram "$RANK_RAM" --min-ctx "$MIN_CTX" ${MAX_KL:+--max-kl "$MAX_KL"} \
        ${MIN_TOK_S:+--min-tok-s "$MIN_TOK_S"} --choosers "$(choosers)" --files "$(file_drafters)" \
        --model "$MODEL" --json "$OUT/cards.json" \
        --ppl-basis "${PPL_BASIS:+$PPL_BASIS:$(cat "${KL_TEXTS[@]}" | sha256sum | cut -c1-12):$KL_TOKENS}" \
        "${TIERS[@]%% *}" -- "${DRAFTERS[@]}"
    fi ;;
  fit) fit ;;
  pack) pack "$@" ;;
  manifest) manifest ;;
  verify) verify "$@" ;;
  *) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
