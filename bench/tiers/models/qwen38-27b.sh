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
#
# TIERS: one line per quantization tier, "name repo file". The file is fetched into $MODELS/<repo>/<file>. Every
# tier is timed with every configuration in DRAFTERS and compared with the reference for KL.
TIERS=(
  "Q4_K_M         unsloth/Qwen3.8-27B-GGUF                    Qwen3.8-27B-UD-Q4_K_M.gguf"
  "NVFP4          cdiamond/Qwen3.8-27B-iMatrix-NVFP4-MTP-GGUF Qwen3.8-27B-iMatrix-NVFP4-MTP.gguf"
  "IQ4_XS         unsloth/Qwen3.8-27B-GGUF                    Qwen3.8-27B-UD-IQ4_XS.gguf"
  "IQ3_S          unsloth/Qwen3.8-27B-GGUF                    Qwen3.8-27B-UD-IQ3_S.gguf"
  "GSQ-IQ3_S      ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF        Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
  "IQ3_XXS        unsloth/Qwen3.8-27B-GGUF                    Qwen3.8-27B-UD-IQ3_XXS.gguf"
  "GSQ-IQ3_XXS    ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF        Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"
)

# The KL reference: the unquantized weights (a split GGUF: every part listed, the first one loaded).
REF_REPO=unsloth/Qwen3.8-27B-GGUF
REF_FILES=(BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf)

# Drafter repositories, fetched into the Hugging Face cache (flyx loads them by repository id from there).
DRAFTER_REPOS=(z-lab/Qwen3.8-27B-DFlash2 tencent/Qwen3.8-27B-DSpine-b16 EAGLE-Corp/Qwen3.8-27B-EAGLE4)

# DRAFTERS: the configurations timed on every tier, plain first; drafter_flags prints each one's flyx flags.
# Every tier above has its MTP layer inside the GGUF (blk.N.nextn.*). For a tier without one, give the MTP file
# (unsloth's MTP/mtp-*.gguf) with --drafter-file in the mtp and auto lines.
DRAFTERS=(plain mtp dflash2 dspine eagle4 auto auto-df2)
drafter_flags() {
  case $1 in
    plain) echo --no-spec ;;                                      # plain decoding, no lookup: the reference text
    mtp) echo --drafter mtp ;;
    dflash2) echo --drafter dflash2 --drafter-file z-lab/Qwen3.8-27B-DFlash2 ;;
    dspine) echo --drafter dspine --drafter-file tencent/Qwen3.8-27B-DSpine-b16 ;;
    eagle4) echo --drafter eagle4 --drafter-file EAGLE-Corp/Qwen3.8-27B-EAGLE4 ;;
    auto) echo ;;                                                 # flyx's default: the file's MTP layer and lookup
    auto-df2) echo --drafter-file z-lab/Qwen3.8-27B-DFlash2 ;;    # MTP and DFlash2, the drafter chosen every round
    *) echo "unknown drafter $1" >&2; return 1 ;;
  esac
}

# The cards and machines fit loads every tier for: run_tiers.sh's defaults (VRAM_SIZES 8 12 16 20 24 32 GB,
# RAM_SIZES 16 32 48 64 GiB ranked at RANK_RAM 32, MIN_CTX 32768, VRAM_OTHERS 2.5 GiB held by Windows and other
# programs, no MAX_KL); set them here to change them.

# Load checks, not timed: "name repo file", one short greedy prompt each, the output kept for reading (PrismML's
# Bonsai stores its weights in a Hadamard-rotated basis: read the text, not only the exit status).
ONEOFF=(
  "Bonsai-Q2_0    prism-ml/Ternary-Bonsai-2.5-27B-GGUF        Ternary-Bonsai-2.5-27B-Q2_0.gguf"
)
