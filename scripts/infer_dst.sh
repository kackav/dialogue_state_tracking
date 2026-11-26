#!/usr/bin/env bash

#!/usr/bin/env bash

#!/bin/bash
#$ -N dst_gemma_connector_Swaudio_Mwtext_baseline
#$ -cwd
#$ -o /mnt/matylda6/ivendrame/exp/fdlp/logs/inference_$JOB_NAME_$JOB_ID.out
#$ -e /mnt/matylda6/ivendrame/exp/fdlp/logs/inference_$JOB_NAME_$JOB_ID.err
#$ -q long.q@supergpu*
#$ -l h=!(supergpu17|supergpu9|supergpu5)
#$ -l gpu=2,gpu_ram=20G,ram_free=80G,mem_free=80G

EXPERIMENT_NAME="${EXPERIMENT_NAME:-dst_gemma_connector_Swaudio_Mwtext_baseline}"

ROOT_DIR="$(cd "$(dirname "/mnt/matylda6/ivendrame/scripts/dst_from_git/dialogue_state_tracking/scripts/infer_dst.sh")/.." && pwd)"
PYTHON="${PYTHON:-python}"
LAUNCHER="${LAUNCHER:-python}"

source  /mnt/matylda6/ivendrame/utils/miniconda/bin/activate /mnt/matylda6/ivendrame/utils/miniconda/envs/flash_attn_2_trans_peft_dst_py312
HF_HOME=/mnt/scratch/tmp/ivendrame/huggingface
# set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/${EXPERIMENT_NAME}}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/runs/${EXPERIMENT_NAME}}"
export DATA_DIR=/mnt/matylda6/ivendrame/data/from_lumi/
export HF_HOME="${HF_HOME:?Set HF_HOME to your huggingface cache dir}"
# export HF_TOKEN=...
METRIC="${METRIC:-jga}"
   
ulimit -n 1000000
for dataset in multiwoz spokenwoz
do
echo $dataset
best_checkpoint=$($PYTHON /mnt/matylda6/ivendrame/scripts/dst_from_git/dialogue_state_tracking/src/picker.py --metric $METRIC --dataset $dataset $OUTPUT_DIR/*/metrics.yaml) || best_checkpoint=$OUTPUT_DIR/best
echo $best_checkpoint
extra_kwargs=""
if [ $dataset == multiwoz ]; then
  extra_kwargs="$extra_kwargs --domains_to_ignore profile --slots_to_ignore profile"
fi
if [[ "${extra_use_bos:-}" == "true" ]]; then
extra_kwargs="$extra_kwargs --use_bos_from_lm"
extra_kwargs="$extra_kwargs --lm_model_name google/gemma-3-1b-it"
fi


args=(

  --output_dir $OUTPUT_DIR/inference/best_${dataset}
  --model_config "${MODEL_CONFIG:-${ROOT_DIR}/configs/model_config.yaml}"
  --datasets_config "${ROOT_DIR}/configs/val_datasets/${dataset}.yaml"
  --pretrained_dir "${best_checkpoint}"
  --encoder_model_name "${ENCODER_MODEL_NAME:-microsoft/wavlm-large}"
  --per_device_eval_batch_size "${PER_DEVICE_EVAL_BATCH_SIZE:-4}"
  --dataloader_num_workers_val "${DATALOADER_NUM_WORKERS_VAL:-0}"
  # --ontology_config "${ONTOLOGY_CONFIG:-${ROOT_DIR}/configs/ontology_config_noGtSlots.yaml}"
  $extra_kwargs
  #--use_ontology
  #--ontology_config "${ONTOLOGY_CONFIG:-${ROOT_DIR}/configs/ontology.yaml}"
  # --augment
  # --augment_config "${AUGMENT_CONFIG:-${ROOT_DIR}/configs/augment_config.yaml}"

)

# if [[ -n "${LM_MODEL_NAME:-}" ]]; then
#   args+=(--lm_model_name "${LM_MODEL_NAME}")
# fi

# if [[ -n "${ENCODER_DIR:-}" ]]; then
#   args+=(--encoder_dir "${ENCODER_DIR}")
# fi

# if [[ -n "${BOS_TOKEN:-}" ]]; then
#   args+=(--bos_token "${BOS_TOKEN}")
# fi

# if [[ "${USE_BOS_FROM_LM:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
#   args+=(--use_bos_from_lm)
# fi

# if [[ -n "${DOMAINS_TO_IGNORE:-}" ]]; then
#   read -r -a domains <<< "${DOMAINS_TO_IGNORE}"
#   args+=(--domains_to_ignore "${domains[@]}")
# fi

# if [[ -n "${SLOTS_TO_IGNORE:-}" ]]; then
#   read -r -a slots <<< "${SLOTS_TO_IGNORE}"
#   args+=(--slots_to_ignore "${slots[@]}")
# fi
N_GPUS=${N_GPUS:-2}
echo "N_GPUS=$N_GPUS"

GPU_IDS=$($PYTHON ~/free_gpus.py "$N_GPUS" 2>/dev/null || true)
if [ -z "$GPU_IDS" ]; then
  GPU_IDS=$(seq -s, 0 $((N_GPUS-1)) 2>/dev/null || echo 0)
fi
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

if ! TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  torchrun --standalone --nnodes=1 --nproc_per_node=${N_GPUS} \
  "${ROOT_DIR}/src/inference_generate.py" "${args[@]}" "$@"; then
  echo "Inference failed for ${dataset}; skipping log copy and evaluation." >&2
  exit 1
fi


# && touch $OUTPUT_DIR/inference/best_${dataset}/.inference.done
$PYTHON /mnt/matylda6/ivendrame/scripts/dst_from_git/dialogue_state_tracking/src/eval/compare_domains.py --hyp_text $OUTPUT_DIR/inference/best_${dataset}/predictions_${dataset}_all.json --hyp_baseline /mnt/matylda6/ivendrame/scripts/dst_from_git/dialogue_state_tracking/outputs/dst_gemma_connector/inference/best_${dataset}/predictions_${dataset}_all.json --refs ${ROOT_DIR}/configs/val_datasets/ref_${dataset}_dev.json --output_dir $OUTPUT_DIR/inference/best_${dataset}/compare_slots
extra_kwargs_turnwise=''
if [ $dataset == multiwoz ]; then
  extra_kwargs_turnwise="--slots_to_ignore profile"
fi
$PYTHON /mnt/matylda6/ivendrame/scripts/dst_from_git/dialogue_state_tracking/src/eval/eval_domain_slot_f1_turnwise_offline_shifted.py --predictions_path $OUTPUT_DIR/inference/best_${dataset}/predictions_${dataset}_all.json --reference_path ${ROOT_DIR}/configs/val_datasets/ref_${dataset}_dev.json --output_dir $OUTPUT_DIR/inference/best_${dataset}/compare_slots $extra_kwargs_turnwise

done
mkdir -p "$OUTPUT_DIR/inference/logs/"
cp "/mnt/matylda6/ivendrame/exp/fdlp/logs/inference_${JOB_NAME}_${JOB_ID}.out" \
   "/mnt/matylda6/ivendrame/exp/fdlp/logs/inference_${JOB_NAME}_${JOB_ID}.err" \
   "$OUTPUT_DIR/inference/logs/"