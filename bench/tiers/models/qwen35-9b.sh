# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#
# run_tiers.sh's configuration for Qwen3.5-9B, for the cards too small for Qwen3.8-27B (README step 6: merged
# into one card table). See qwen38-27b.sh for what each setting is.
MODEL=Qwen3.5-9B
PPL_BASIS=qwen3.5-vocab
TIERS=(
  "IQ3_XXS        unsloth/Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-UD-IQ3_XXS.gguf"
  "Q3_K_M         unsloth/Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-Q3_K_M.gguf"
  "Q3_K_XL        unsloth/Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-UD-Q3_K_XL.gguf"
  "IQ4_XS         unsloth/Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-IQ4_XS.gguf"
  "Q4_K_M         unsloth/Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-Q4_K_M.gguf"
  "Q5_K_M         unsloth/Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-Q5_K_M.gguf"
  "Q6_K           unsloth/Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-Q6_K.gguf"
  "Q8_0           unsloth/Qwen3.5-9B-MTP-GGUF Qwen3.5-9B-Q8_0.gguf"
)
REF_REPO=unsloth/Qwen3.5-9B-MTP-GGUF
REF_FILES=(Qwen3.5-9B-BF16.gguf)
DRAFTER_REPOS=()
# DRAFTERS: plain decoding and the MTP layer. unsloth's -MTP-GGUF files keep it (blk.N.nextn.*; its plain
# -GGUF files drop it). z-lab's DFlash drafter for it is not timed: its layers mix sliding-window and full
# attention, where flyx takes one window per drafter (models/drafters/dflash2.cpp).
DRAFTERS=(plain mtp)
drafter_flags() {
  case $1 in
    plain) echo --no-spec ;;
    mtp) echo --drafter mtp ;;
    *) echo "unknown drafter $1" >&2; return 1 ;;
  esac
}

# Only the small cards: a larger one gets Qwen3.8-27B.
VRAM_SIZES=(8 12)
