#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FIRM_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${ROOT_DIR}"

if [[ -f ".venv/bin/activate" ]]; then
  source ".venv/bin/activate"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${FIRM_OUTPUT_ROOT:-firm_blackbox_llm/outputs}"
DATA_CORE="${FIRM_DATA_CORE:-5}"
DATA_DIR="${FIRM_DATA_DIR:-firm_blackbox_llm/data/kcore${DATA_CORE}}"
DATASETS="${FIRM_DATASETS:-movielens1m amazon_books steam}"
SEEDS="${FIRM_SEEDS:-17 23 42 101 202}"
MAIN_MODEL_NAME="${FIRM_MAIN_MODEL_NAME:-qwen25_7b_instruct}"
MAIN_MODEL_PATH="${FIRM_MAIN_MODEL_PATH:-}"
GENERALIZATION_MODELS="${FIRM_GENERALIZATION_MODELS:-}"
SKIP_LLM="${FIRM_SKIP_LLM:-0}"
MAX_USERS="${FIRM_MAX_USERS:-0}"
MAX_ROUNDS_PER_USER="${FIRM_MAX_ROUNDS_PER_USER:-0}"
NEGATIVES="${FIRM_NEGATIVES:-99}"
CONDITIONS="${FIRM_CONDITIONS:-random transient exposure_induced targeted}"
METHODS="${FIRM_METHODS:-llmrank_full llmrank_recent llmrank_decay more ltt_static map pure care}"
RANDOM_NOISE_PROB="${FIRM_RANDOM_NOISE_PROB:-0.05}"
TRANSIENT_BURST_LENGTH="${FIRM_TRANSIENT_BURST_LENGTH:-5}"
SUSTAINED_SHIFT_CHANGE_POINT="${FIRM_SUSTAINED_SHIFT_CHANGE_POINT:-5}"
RISK_TOLERANCE="${FIRM_RISK_TOLERANCE:-0.10}"
CARE_ALPHA="${FIRM_CARE_ALPHA:-0.05}"
CARE_DELAY_WINDOW="${FIRM_CARE_DELAY_WINDOW:-5}"
CARE_RETENTION_GAMMA="${FIRM_CARE_RETENTION_GAMMA:-0.70}"
CARE_VALIDATION_THRESHOLD="${FIRM_CARE_VALIDATION_THRESHOLD:-0.50}"

if [[ "${SKIP_LLM}" != "1" && -z "${MAIN_MODEL_PATH}" ]]; then
  echo "[run-all] set FIRM_MAIN_MODEL_PATH or run with FIRM_SKIP_LLM=1" >&2
  exit 2
fi

if [[ "${FIRM_PREPARE_DATA:-1}" == "1" ]]; then
  "${PYTHON_BIN}" FIRM/scripts/download_datasets.py --dest FIRM/datasets
  "${PYTHON_BIN}" firm_blackbox_llm/scripts/prepare_amazon_books.py
  "${PYTHON_BIN}" firm_blackbox_llm/scripts/materialize_kcore_datasets.py \
    --core "${DATA_CORE}" \
    --output-dir "${DATA_DIR}" \
    --stats-output "${OUTPUT_ROOT}/kcore${DATA_CORE}_dataset_stats.json"
  "${PYTHON_BIN}" firm_blackbox_llm/scripts/prepare_movielens_metadata_graph.py \
    --item-map "${DATA_DIR}/movielens1m_item_map.csv" \
    --features-output firm_blackbox_llm/data/metadata/movielens1m_item_features.json \
    --items-output firm_blackbox_llm/data/metadata/movielens1m_items.csv \
    --edges-output firm_blackbox_llm/data/metadata/movielens1m_item_graph_edges.csv \
    --stats-output "${OUTPUT_ROOT}/movielens1m_metadata_stats.json"
  "${PYTHON_BIN}" firm_blackbox_llm/scripts/build_dataset_statistics_table.py \
    --kcore-stats "${OUTPUT_ROOT}/kcore${DATA_CORE}_dataset_stats.json" \
    --metadata-stats "${OUTPUT_ROOT}/movielens1m_metadata_stats.json"
fi

run_rq1_dataset_seed() {
  local dataset="$1"
  local seed="$2"
  local model_name="$3"
  local model_path="$4"
  local run_name="rq1_${dataset}_${model_name}_seed${seed}"
  export FIRM_RQ1_VARIANT=base
  export FIRM_RQ1_RUN_NAME="${run_name}"
  export FIRM_RQ1_OUTPUT_ROOT="${OUTPUT_ROOT}"
  export FIRM_RQ1_DATASET_NAME="${dataset}"
  export FIRM_RQ1_DATASET_PATH="${DATA_DIR}/${dataset}.csv"
  export FIRM_RQ1_ITEM_MAP_PATH="${DATA_DIR}/${dataset}_item_map.csv"
  export FIRM_RQ1_ITEM_METADATA_PATH=""
  export FIRM_RQ1_PREPARE_METADATA=0
  if [[ "${dataset}" == "movielens1m" ]]; then
    export FIRM_RQ1_ITEM_METADATA_PATH="firm_blackbox_llm/data/metadata/movielens1m_item_features.json"
    export FIRM_RQ1_PREPARE_METADATA=auto
  fi
  export FIRM_RQ1_SEED="${seed}"
  export FIRM_RQ1_MAX_USERS="${MAX_USERS}"
  export FIRM_RQ1_MAX_ROUNDS_PER_USER="${MAX_ROUNDS_PER_USER}"
  export FIRM_RQ1_NEGATIVES="${NEGATIVES}"
  export FIRM_RQ1_CONDITIONS="${CONDITIONS}"
  export FIRM_RQ1_METHODS="${METHODS}"
  export FIRM_RQ1_USER_SAMPLE_MODE="${FIRM_USER_SAMPLE_MODE:-random}"
  export FIRM_RQ1_RANDOM_NOISE_PROB="${RANDOM_NOISE_PROB}"
  export FIRM_RQ1_TRANSIENT_BURST_LENGTH="${TRANSIENT_BURST_LENGTH}"
  export FIRM_RQ1_SUSTAINED_SHIFT_CHANGE_POINT="${SUSTAINED_SHIFT_CHANGE_POINT}"
  export FIRM_RQ1_LTT_RISK_TOLERANCE="${RISK_TOLERANCE}"
  export FIRM_RQ1_CARE_ALPHA="${CARE_ALPHA}"
  export FIRM_RQ1_CARE_DELAY_WINDOW="${CARE_DELAY_WINDOW}"
  export FIRM_RQ1_CARE_RETENTION_GAMMA="${CARE_RETENTION_GAMMA}"
  export FIRM_RQ1_CARE_VALIDATION_THRESHOLD="${CARE_VALIDATION_THRESHOLD}"
  export FIRM_RQ1_MODEL_NAME="${model_name}"
  export FIRM_RQ1_MODEL_PATH="${model_path}"
  export FIRM_RQ1_MAX_NEW_TOKENS="${FIRM_MAX_NEW_TOKENS:-512}"
  export FIRM_RQ1_SKIP_LLM="${SKIP_LLM}"
  bash firm_blackbox_llm/scripts/run_rq1_pipeline.sh
}

for dataset in ${DATASETS}; do
  for seed in ${SEEDS}; do
    run_rq1_dataset_seed "${dataset}" "${seed}" "${MAIN_MODEL_NAME}" "${MAIN_MODEL_PATH}"
  done
done

for spec in ${GENERALIZATION_MODELS}; do
  name="${spec%%=*}"
  path="${spec#*=}"
  for seed in ${SEEDS}; do
    run_rq1_dataset_seed movielens1m "${seed}" "${name}" "${path}"
  done
done

FIRM_RQ2_RUN_NAME="${FIRM_RQ2_RUN_NAME:-rq2_shift_movielens}" \
FIRM_RQ2_OUTPUT_ROOT="${OUTPUT_ROOT}" \
FIRM_RQ2_DATASET_PATH="${DATA_DIR}/movielens1m.csv" \
FIRM_RQ2_ITEM_MAP_PATH="${DATA_DIR}/movielens1m_item_map.csv" \
FIRM_RQ2_MODEL_NAME="${MAIN_MODEL_NAME}" \
FIRM_RQ2_MODEL_PATH="${MAIN_MODEL_PATH}" \
FIRM_RQ2_MAX_USERS="${MAX_USERS}" \
FIRM_RQ2_MAX_ROUNDS_PER_USER="${FIRM_RQ2_MAX_ROUNDS_PER_USER:-${MAX_ROUNDS_PER_USER}}" \
FIRM_RQ2_NEGATIVES="${NEGATIVES}" \
FIRM_RQ2_RANDOM_NOISE_PROB="${RANDOM_NOISE_PROB}" \
FIRM_RQ2_TRANSIENT_BURST_LENGTH="${TRANSIENT_BURST_LENGTH}" \
FIRM_RQ2_SUSTAINED_SHIFT_CHANGE_POINT="${SUSTAINED_SHIFT_CHANGE_POINT}" \
FIRM_RQ2_RISK_TOLERANCE="${RISK_TOLERANCE}" \
FIRM_RQ2_CARE_ALPHA="${CARE_ALPHA}" \
FIRM_RQ2_CARE_DELAY_WINDOW="${CARE_DELAY_WINDOW}" \
FIRM_RQ2_CARE_RETENTION_GAMMA="${CARE_RETENTION_GAMMA}" \
FIRM_RQ2_CARE_VALIDATION_THRESHOLD="${CARE_VALIDATION_THRESHOLD}" \
FIRM_RQ2_SKIP_LLM="${SKIP_LLM}" \
bash firm_blackbox_llm/scripts/run_rq2_pipeline.sh

run_rq3_dataset() {
  local dataset="$1"
  local metadata_path=""
  local prepare_metadata="0"
  if [[ "${dataset}" == "movielens1m" ]]; then
    metadata_path="firm_blackbox_llm/data/metadata/movielens1m_item_features.json"
    prepare_metadata="auto"
  fi
  FIRM_RQ3_RUN_NAME="rq3_validation_${dataset}" \
  FIRM_RQ3_OUTPUT_ROOT="${OUTPUT_ROOT}" \
  FIRM_RQ3_DATASET_NAME="${dataset}" \
  FIRM_RQ3_DATASET_PATH="${DATA_DIR}/${dataset}.csv" \
  FIRM_RQ3_ITEM_MAP_PATH="${DATA_DIR}/${dataset}_item_map.csv" \
  FIRM_RQ3_ITEM_METADATA_PATH="${metadata_path}" \
  FIRM_RQ3_PREPARE_METADATA="${prepare_metadata}" \
  FIRM_RQ3_MAX_USERS="${MAX_USERS}" \
  FIRM_RQ3_MAX_ROUNDS_PER_USER="${FIRM_RQ3_MAX_ROUNDS_PER_USER:-${MAX_ROUNDS_PER_USER}}" \
  FIRM_RQ3_NEGATIVES="${NEGATIVES}" \
  FIRM_RQ3_RANDOM_NOISE_PROB="${RANDOM_NOISE_PROB}" \
  FIRM_RQ3_TRANSIENT_BURST_LENGTH="${TRANSIENT_BURST_LENGTH}" \
  FIRM_RQ3_SUSTAINED_SHIFT_CHANGE_POINT="${SUSTAINED_SHIFT_CHANGE_POINT}" \
  FIRM_RQ3_RISK_TOLERANCE="${RISK_TOLERANCE}" \
  FIRM_RQ3_CARE_ALPHA="${CARE_ALPHA}" \
  FIRM_RQ3_CARE_DELAY_WINDOW="${CARE_DELAY_WINDOW}" \
  FIRM_RQ3_CARE_RETENTION_GAMMA="${CARE_RETENTION_GAMMA}" \
  FIRM_RQ3_CARE_VALIDATION_THRESHOLD="${CARE_VALIDATION_THRESHOLD}" \
  bash firm_blackbox_llm/scripts/run_rq3_pipeline.sh
}

for dataset in ${DATASETS}; do
  run_rq3_dataset "${dataset}"
done

FIRM_RQ4_RUN_PREFIX="${FIRM_RQ4_RUN_PREFIX:-rq4_sensitivity_movielens}" \
FIRM_RQ4_OUTPUT_ROOT="${OUTPUT_ROOT}" \
FIRM_RQ4_DATASET_PATH="${DATA_DIR}/movielens1m.csv" \
FIRM_RQ4_ITEM_MAP_PATH="${DATA_DIR}/movielens1m_item_map.csv" \
FIRM_RQ4_MODEL_NAME="${MAIN_MODEL_NAME}" \
FIRM_RQ4_MODEL_PATH="${MAIN_MODEL_PATH}" \
FIRM_RQ4_MAX_USERS="${FIRM_RQ4_MAX_USERS:-${MAX_USERS}}" \
FIRM_RQ4_MAX_ROUNDS_PER_USER="${FIRM_RQ4_MAX_ROUNDS_PER_USER:-${MAX_ROUNDS_PER_USER}}" \
FIRM_RQ4_NEGATIVES="${NEGATIVES}" \
FIRM_RQ4_RANDOM_NOISE_PROB="${RANDOM_NOISE_PROB}" \
FIRM_RQ4_TRANSIENT_BURST_LENGTH="${TRANSIENT_BURST_LENGTH}" \
FIRM_RQ4_SUSTAINED_SHIFT_CHANGE_POINT="${SUSTAINED_SHIFT_CHANGE_POINT}" \
FIRM_RQ4_RISK_TOLERANCE="${RISK_TOLERANCE}" \
FIRM_RQ4_CARE_ALPHA="${CARE_ALPHA}" \
FIRM_RQ4_CARE_DELAY_WINDOW="${CARE_DELAY_WINDOW}" \
FIRM_RQ4_CARE_RETENTION_GAMMA="${CARE_RETENTION_GAMMA}" \
FIRM_RQ4_CARE_VALIDATION_THRESHOLD="${CARE_VALIDATION_THRESHOLD}" \
FIRM_RQ4_SKIP_LLM="${SKIP_LLM}" \
bash firm_blackbox_llm/scripts/run_rq4_matrix.sh

FIRM_RQ5_RUN_NAME="${FIRM_RQ5_RUN_NAME:-rq5_components_movielens}" \
FIRM_RQ5_OUTPUT_ROOT="${OUTPUT_ROOT}" \
FIRM_RQ5_DATASET_PATH="${DATA_DIR}/movielens1m.csv" \
FIRM_RQ5_ITEM_MAP_PATH="${DATA_DIR}/movielens1m_item_map.csv" \
FIRM_RQ5_MODEL_NAME="${MAIN_MODEL_NAME}" \
FIRM_RQ5_MODEL_PATH="${MAIN_MODEL_PATH}" \
FIRM_RQ5_MAX_USERS="${MAX_USERS}" \
FIRM_RQ5_MAX_ROUNDS_PER_USER="${FIRM_RQ5_MAX_ROUNDS_PER_USER:-${MAX_ROUNDS_PER_USER}}" \
FIRM_RQ5_NEGATIVES="${NEGATIVES}" \
FIRM_RQ5_RANDOM_NOISE_PROB="${RANDOM_NOISE_PROB}" \
FIRM_RQ5_TRANSIENT_BURST_LENGTH="${TRANSIENT_BURST_LENGTH}" \
FIRM_RQ5_SUSTAINED_SHIFT_CHANGE_POINT="${SUSTAINED_SHIFT_CHANGE_POINT}" \
FIRM_RQ5_RISK_TOLERANCE="${RISK_TOLERANCE}" \
FIRM_RQ5_CARE_ALPHA="${CARE_ALPHA}" \
FIRM_RQ5_CARE_DELAY_WINDOW="${CARE_DELAY_WINDOW}" \
FIRM_RQ5_CARE_RETENTION_GAMMA="${CARE_RETENTION_GAMMA}" \
FIRM_RQ5_CARE_VALIDATION_THRESHOLD="${CARE_VALIDATION_THRESHOLD}" \
FIRM_RQ5_SKIP_LLM="${SKIP_LLM}" \
bash firm_blackbox_llm/scripts/run_rq5_pipeline.sh

echo "[run-all] output_root=${OUTPUT_ROOT}"
