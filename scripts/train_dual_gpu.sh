#!/bin/bash
# =============================================================================
# TAlice Persona Roleplay Training — Qwen3-4B + LoRA + GRPO (Dual GPU)
#
# Usage:  bash scripts/train_dual_gpu.sh
# GPUs:   2 × (A100-80G / A6000 / 4090 or similar with ≥24GB VRAM each)
# =============================================================================

set -e

cd "$(dirname "$0")/.."

MODEL="Qwen/Qwen3-4B"
ALGO="grpo"
CONFIG="config/config.yaml"
DS_CONFIG="config/ds_config_zero2.json"

# ── Hyperparameters for dual GPU (2×24GB+) ──
LR=2e-5
EPOCHS=5
BATCH_SIZE=2          # 2 prompts per GPU × K=8 → 16 completions/GPU
GRAD_ACCUM=4          # effective batch = 2 × 2GPUs × 4 = 16
GROUP_SIZE=8
MAX_NEW_TOKENS=128    # persona responses are short (5-80 chars)

LORA_R=64
LORA_ALPHA=128

TRAIN_FILE="./docs/dataset/train.jsonl"
EVAL_FILE="./docs/dataset/eval.jsonl"

OUTPUT_DIR="./outputs/qwen3_4b_persona_dual"
RUN_NAME="talice-persona-dual-$(date +%Y%m%d-%H%M%S)"

# ── Reduce memory fragmentation ──
export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "==========================================="
echo "  TAlice Persona Roleplay — Dual GPU"
echo "  GPUs: 2 × (DeepSpeed ZeRO-2)"
echo "  Model: ${MODEL}"
echo "  Algo: ${ALGO}  K=${GROUP_SIZE}"
echo "  Batch=${BATCH_SIZE}×2GPUs  GradAccum=${GRAD_ACCUM}"
echo "  Epochs=${EPOCHS}  LR=${LR}"
echo "  Train: ${TRAIN_FILE}"
echo "  Eval:  ${EVAL_FILE}"
echo "  Output: ${OUTPUT_DIR}"
echo "==========================================="

deepspeed --num_gpus=2 main_train.py \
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
    --deepspeed \
    --deepspeed_config "${DS_CONFIG}" \
    --seed 42

echo "==========================================="
echo "  Training complete!"
echo "  Checkpoints: ${OUTPUT_DIR}/checkpoints/"
echo "  Logs:        ${OUTPUT_DIR}/logs/"
echo "  Plots:       ${OUTPUT_DIR}/plots/"
echo "==========================================="
