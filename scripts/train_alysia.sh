#!/bin/bash
# =============================================================================
# TAlice Persona Roleplay — Qwen3-4B + LoRA + GRPO
# 单人设：爱莉希雅 (Elysia) — 352 条训练样本
#
# Usage:  bash scripts/train_alysia.sh
# =============================================================================

set -e
cd "$(dirname "$0")/.."

MODEL="Qwen/Qwen3-4B"
ALGO="grpo"
CONFIG="config/config.yaml"
DS_CONFIG="config/ds_config_zero2.json"

# ── 单人设超参数 ──
LR=2e-5
EPOCHS=8                      # 小数据集多跑几轮
BATCH_SIZE=2
GRAD_ACCUM=4
GROUP_SIZE=8
MAX_NEW_TOKENS=128

LORA_R=64
LORA_ALPHA=128

PERSONA="alysia"
TRAIN_FILE="./docs/dataset/${PERSONA}/train.jsonl"
EVAL_FILE="./docs/dataset/${PERSONA}/val.jsonl"

OUTPUT_DIR="./outputs/qwen3_4b_${PERSONA}"
RUN_NAME="talice-${PERSONA}-$(date +%Y%m%d-%H%M%S)"

export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "==========================================="
echo "  TAlice Persona Roleplay — 爱莉希雅 (Elysia)"
echo "  Train: ${TRAIN_FILE}  ($(wc -l < ${TRAIN_FILE}) 条)"
echo "  Eval:  ${EVAL_FILE}   ($(wc -l < ${EVAL_FILE}) 条)"
echo "  Model: ${MODEL}   Algo: ${ALGO}  K=${GROUP_SIZE}"
echo "  Epochs=${EPOCHS}  LR=${LR}"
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
echo "  爱莉希雅训练完成！"
echo "  模型: ${OUTPUT_DIR}/checkpoints/inference/"
echo "==========================================="
