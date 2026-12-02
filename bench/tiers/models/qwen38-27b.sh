# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#
# run_tiers.sh's configuration for Qwen3.8-27B. Sourced by run_tiers.sh; copy it and edit it for another model.
#
# MODEL: the name the card tables give it (default: this file's name).
MODEL=Qwen3.8-27B
# PPL_BASIS: models with the same one are ranked against each other by ppl in a merged card table (tiers_table.py
# --cards): Qwen3.8-27B, Qwen3.5-9B and Qwen3.5-4B share one vocabulary and its merges (the 27B's tokenizer adds
# audio tokens no text uses), and run_tiers.sh adds the KL texts' hash.
PPL_BASIS=qwen3.5-vocab
# SMALLER: the repository flyx-tiers.json names for a card too small for this model (8 GB, 12 GB with a desktop)
SMALLER=Enwove/Qwen3.5-9B-flyx
#
# TIERS: one line per quantization tier, "name repo file". The file is fetched into $MODELS/<repo>/<file>. Every
# tier is timed with every configuration in DRAFTERS and compared with the reference for KL. unsloth's tiers from 2 to
# 4 bits for 12 and 16 GB cards (IQ2_XXS and IQ2_XS for a 12 GB card with a desktop), and akopytko's NVFP4 (with its
# MTP layer, Apache-2.0) for 24 GB and up: the 2026-11-30 run's Q4_K_M, Q5_K_M and Q6_K were for 20 and 24 GB cards,
# which NVFP4 replaces. GSQ-RCO's IQ3 tiers (IQ3_XXS: KL 0.095 against unsloth's 0.061) and cdiamond's NVFP4 were
# measured on 2026-11-29 and left out.
TIERS=(
  "IQ2_XXS        unsloth/Qwen3.8-27B-GGUF                    Qwen3.8-27B-UD-IQ2_XXS.gguf"
  "IQ2_XS         unsloth/Qwen3.8-27B-GGUF                    Qwen3.8-27B-UD-IQ2_XS.gguf"
  "IQ2_S          unsloth/Qwen3.8-27B-GGUF                    Qwen3.8-27B-UD-IQ2_S.gguf"
  "IQ3_XXS        unsloth/Qwen3.8-27B-GGUF                    Qwen3.8-27B-UD-IQ3_XXS.gguf"
  "IQ3_S          unsloth/Qwen3.8-27B-GGUF                    Qwen3.8-27B-UD-IQ3_S.gguf"
  "IQ4_XS         unsloth/Qwen3.8-27B-GGUF                    Qwen3.8-27B-UD-IQ4_XS.gguf"
  "NVFP4          akopytko/Qwen3.8-27B-NVFP4-GGUF             Qwen3.8-27B-NVFP4-MTP-N4_0.gguf"
)

# The KL reference: the unquantized weights (a split GGUF: every part listed, the first one loaded).
REF_REPO=unsloth/Qwen3.8-27B-GGUF
REF_FILES=(BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf)

# Drafter repositories, fetched into the Hugging Face cache (flyx loads them by repository id from there).
DRAFTER_REPOS=(z-lab/Qwen3.8-27B-DFlash2 tencent/Qwen3.8-27B-DSpine-b16)

# DRAFTERS: the configurations timed on every tier, plain first; drafter_flags prints each one's flyx flags.
# Every tier above has its MTP layer inside the GGUF (blk.N.nextn.*). For a tier without one, give the MTP file
# (unsloth's MTP/mtp-*.gguf) with --drafter-file in the mtp line. No chooser (auto, or --drafter-file z-lab's DFlash2
# beside MTP): a packed file records drafters by name. EAGLE-4 (EAGLE-Corp/Qwen3.8-27B-EAGLE4) was not in the
# 2026-11-30 run the published tables come from; add it here to measure it.
DRAFTERS=(plain mtp dflash2 dspine)
drafter_flags() {
  case $1 in
    plain) echo --no-spec ;;                                      # plain decoding, no lookup: the reference text
    mtp) echo --drafter mtp ;;
    dflash2) echo --drafter dflash2 --drafter-file z-lab/Qwen3.8-27B-DFlash2 ;;
    dspine) echo --drafter dspine --drafter-file tencent/Qwen3.8-27B-DSpine-b16 ;;
    *) echo "unknown drafter $1" >&2; return 1 ;;
  esac
}

# The cards fit loads every tier for: 12 GB and up (an 8 GB card is Qwen3.5-9B's, SMALLER), no 20 GB card (none is
# common: the 2026-11-30 run's was a workstation card). The rest are run_tiers.sh's defaults (RAM_SIZES 16 32 48 64
# GiB ranked at RANK_RAM 32, MIN_CTX 32768, MIN_TOK_S 100, VRAM_OTHERS 2.5 GiB held by Windows and other programs, no
# MAX_KL); set them here to change them.
VRAM_SIZES=(12 16 24 32)

# Load checks, not timed: "name repo file", one short greedy prompt each, the output kept for reading (PrismML's
# Bonsai stores its weights in a Hadamard-rotated basis: read the text, not only the exit status).
ONEOFF=(
  "Bonsai-Q2_0    prism-ml/Ternary-Bonsai-2.5-27B-GGUF        Ternary-Bonsai-2.5-27B-Q2_0.gguf"
)
