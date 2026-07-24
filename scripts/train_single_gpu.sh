#!/bin/bash
# =============================================================================
# TAlice Persona Roleplay Training — Qwen3-4B + LoRA + GRPO (Single GPU)
#
# Usage:  bash scripts/train_single_gpu.sh
# GPU:    1 × (A100-80G / A6000 / 4090 or similar with ≥24GB VRAM)
# =============================================================================

set -e

cd "$(dirname "$0")/.."

MODEL="Qwen/Qwen3-4B"
ALGO="grpo"
CONFIG="config/config.yaml"

# ── Hyperparameters for single GPU (≥24GB) ──
LR=2e-5
EPOCHS=5
BATCH_SIZE=4          # 4 prompts × K=8 → 32 completions
GRAD_ACCUM=4          # effective batch = 4 × 4 = 16
GROUP_SIZE=8
MAX_NEW_TOKENS=128

LORA_R=64
LORA_ALPHA=128

TRAIN_FILE="./docs/dataset/train.jsonl"
EVAL_FILE="./docs/dataset/eval.jsonl"

OUTPUT_DIR="./outputs/qwen3_4b_persona_single"
RUN_NAME="talice-persona-single-$(date +%Y%m%d-%H%M%S)"

export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "==========================================="
echo "  TAlice Persona Roleplay — Single GPU"
echo "  GPU: 1 × (≥24GB VRAM)"
echo "  Model: ${MODEL}"
echo "  Algo: ${ALGO}  K=${GROUP_SIZE}"
echo "  Batch=${BATCH_SIZE}  GradAccum=${GRAD_ACCUM}"
echo "  Epochs=${EPOCHS}  LR=${LR}"
echo "  Output: ${OUTPUT_DIR}"
echo "==========================================="

python main_train.py \
    --config "${CONFIG}" \
    --model "${MODEL}" \
    --algo "${ALGO}" \
    --lr "${LR}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --grad-accum "${GRAD_ACCUM}" \
    --group-size "${GROUP_SIZE}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --lora-r "${LORA_R}" \
    --lora-alpha "${LORA_ALPHA}" \
    --train-file "${TRAIN_FILE}" \
    --eval-file "${EVAL_FILE}" \
    --output-dir "${OUTPUT_DIR}" \
    --run-name "${RUN_NAME}" \
    --seed 42

echo "==========================================="
echo "  Training complete!"
echo "  Checkpoints: ${OUTPUT_DIR}/checkpoints/"
echo "  Logs:        ${OUTPUT_DIR}/logs/"
echo "  Plots:       ${OUTPUT_DIR}/plots/"
echo "==========================================="
