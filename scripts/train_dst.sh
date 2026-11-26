#!/usr/bin/env bash

#!/bin/bash
#$ -N dst_gemma_connector_ontology_noKeys_5RandomValuesFromAllKeys_noGTVal
#$ -cwd
#$ -o /mnt/matylda6/ivendrame/exp/fdlp/logs/$JOB_NAME_$JOB_ID.out
#$ -e /mnt/matylda6/ivendrame/exp/fdlp/logs/$JOB_NAME_$JOB_ID.err
#$ -q long.q@supergpu*
#$ -l h=!(supergpu4)
#$ -l gpu=1,gpu_ram=20G,ram_free=40G,mem_free=40G

set -euo pipefail

EXPERIMENT_NAME="${EXPERIMENT_NAME:-dst_gemma_connector_ontology_noKeys_5RandomValuesFromAllKeys_noGTVal}"

ROOT_DIR="$(cd "$(dirname "/mnt/matylda6/ivendrame/scripts/dst_from_git/dialogue_state_tracking/scripts/train_dst.sh")/.." && pwd)"
PYTHON="${PYTHON:-python}"
LAUNCHER="${LAUNCHER:-python}"
DATASETS_CONFIG="${DATASETS_CONFIG:-${ROOT_DIR}/configs/datasets.yaml}"
source  /mnt/matylda6/ivendrame/utils/miniconda/bin/activate /mnt/matylda6/ivendrame/utils/miniconda/envs/flash_attn_2_trans_peft_dst_py312
: "${DATASETS_CONFIG:?Set DATASETS_CONFIG to the datasets YAML path.}"
HF_HOME=/mnt/scratch/tmp/ivendrame/huggingface

OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/${EXPERIMENT_NAME}}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/runs/${EXPERIMENT_NAME}}"
export DATA_DIR=/mnt/matylda6/ivendrame/data/from_lumi/
export HF_HOME="${HF_HOME:?Set HF_HOME to your huggingface cache dir}"
# export HF_TOKEN=...   # set in your environment, do not hardcode
PRETRAINED_DIR=/mnt/matylda6/ivendrame/wavlm_connector_lm/experiments/from_lumi/asr_pretraining/asr_gemma_EC_NoText_lr2e4_4layersConnector_Lora32/best
PRETRAINED_DIR="${PRETRAINED_DIR:?Set PRETRAINED_DIR to the pretrained encoder+connector dir}"
lr="5e-5"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
mkdir -p "${OUTPUT_DIR}/scripts"
mkdir -p "${OUTPUT_DIR}/logs"
cp "${ROOT_DIR}/src/"*.py "${OUTPUT_DIR}/scripts/"

args=(
  # --experiment_name "${EXPERIMENT_NAME}"
  --output_dir "${OUTPUT_DIR}"
  --log_dir "${LOG_DIR}"
  --datasets_config "${DATASETS_CONFIG}"
  --model_config "${MODEL_CONFIG:-${ROOT_DIR}/configs/model_config.yaml}"
  --max_steps "${MAX_STEPS:-60000}"
  # ---- same hyper-parameters as old_job_all.sh ----
  --pretrained_dir "${PRETRAINED_DIR}"
  --peak_lr $lr
  --peak_connector_lr $lr
  --peak_text_encoder_lr $lr
  --min_lr_ratio 0.01
  --early_stopping_patience 20
  --validation_steps 1000
  --save_steps 1000
  --per_device_train_asr_batch_size 2
  --per_device_train_text_batch_size 2
  --per_device_eval_batch_size 4
  --dataloader_num_workers 2
  --accumulation_steps 1
  --weight_decay 0
  --encoder_eval
  --lm_eval
  # --mask_rate 0
  --dataset_for_choosing_checkpoint spokenwoz
  --use_ontology
  --ontology_config "${ONTOLOGY_CONFIG:-${ROOT_DIR}/configs/ontology_config.yaml}"
  # --augment
  # --augment_config "${AUGMENT_CONFIG:-${ROOT_DIR}/configs/augment_config.yaml}"
  # --text_input
  # --train_with_asr_text
  # --use_bos_from_lm
  # connector_layers 4, text_encoder_layers 4, lora_rank 32, lm_model_name gemma-3-1b-it live in model_config.yaml
)
N_GPUS=1
echo "N_GPUS=$N_GPUS"

GPU_IDS=$(python ~/free_gpus.py "$N_GPUS" 2>/dev/null || true)
if [ -z "$GPU_IDS" ]; then
  GPU_IDS=$(seq -s, 0 $((N_GPUS-1)) 2>/dev/null || echo 0)
fi
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo $JOB_ID
mkdir -p "$OUTPUT_DIR/logs"
TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 torchrun --rdzv-backend=c10d --rdzv-endpoint=localhost:0 --nnodes=1 --nproc_per_node=${N_GPUS} "${ROOT_DIR}/src/train_dst.py" "${args[@]}" "$@"
cp /mnt/matylda6/ivendrame/exp/fdlp/logs/${EXPERIMENT_NAME}_${JOB_ID}.out /mnt/matylda6/ivendrame/exp/fdlp/logs/${EXPERIMENT_NAME}_${JOB_ID}.err $OUTPUT_DIR/logs/

