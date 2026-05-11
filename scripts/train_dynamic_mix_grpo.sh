#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VERL_SRC_ROOT="${VERL_SRC_ROOT:-${PROJECT_ROOT}}"
TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-${PROJECT_ROOT}/data/DeepScaleR-hard/mixed.parquet}"
VAL_DATA_PATH="${VAL_DATA_PATH:-${TRAIN_DATA_PATH}}"
MODEL_PATH="${MODEL_PATH:-/path/to/base_model}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/dynamic_mix}"
DYNAMIC_STATE_DIR="${DYNAMIC_STATE_DIR:-${OUTPUT_ROOT}/dynamic_state_jsonl}"

export PROJECT_ROOT VERL_SRC_ROOT TRAIN_DATA_PATH VAL_DATA_PATH MODEL_PATH DYNAMIC_STATE_DIR
mkdir -p "${DYNAMIC_STATE_DIR}"

cd "${VERL_SRC_ROOT}"

python -m verl.trainer.main_ppo \
  data.train_files="${TRAIN_DATA_PATH}" \
  data.val_files="${VAL_DATA_PATH}" \
  data.dataloader_num_workers=0 \
  data.sampler.class_path="file://${PROJECT_ROOT}/custom/research/td_grokking/dynamic_mix_sampler.py" \
  data.sampler.class_name=DynamicMixCurriculumSampler \
  +data.sampler.state_dir="${DYNAMIC_STATE_DIR}" \
  +data.sampler.rollout_n=8 \
  +data.sampler.root_low_correct_count=0 \
  +data.sampler.easy_retire_correct_count=7 \
  +data.sampler.window_steps=1 \
  +data.sampler.correct_reward_min=0.0 \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=1.0 \
  trainer.project_name=anonymous_td_grokking \
  trainer.experiment_name=dynamic_mix_grpo \
  trainer.default_local_dir="${OUTPUT_ROOT}/checkpoints" \
  "$@"
