#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FIRM_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${ROOT_DIR}"

if [[ -f ".venv/bin/activate" ]]; then
  source ".venv/bin/activate"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"

RUN_PREFIX="${FIRM_RQ4_RUN_PREFIX:-rq4_matrix_pilot_movielens}"
OUTPUT_ROOT="${FIRM_RQ4_OUTPUT_ROOT:-firm_blackbox_llm/outputs}"
VARIANTS="${FIRM_RQ4_VARIANTS:-gamma010 gamma030 gamma050 gamma070 gamma090 val010 val030 val050 val070 val090 risk001 risk003 risk005 risk010 risk020 components}"
SKIP_LLM="${FIRM_RQ4_SKIP_LLM:-1}"
SKIP_PROMPT_BUILD="${FIRM_RQ4_SKIP_PROMPT_BUILD:-0}"
SKIP_MATRIX_SUMMARY="${FIRM_RQ4_SKIP_MATRIX_SUMMARY:-0}"
SUMMARIZE_RQ3="${FIRM_RQ4_SUMMARIZE_RQ3:-1}"
SAMPLED_USERS_FILE="${FIRM_RQ4_SAMPLED_USERS_FILE:-${OUTPUT_ROOT}/manifests/${RUN_PREFIX}.sampled_users.json}"

DATASET_NAME="${FIRM_RQ4_DATASET_NAME:-movielens1m}"
DATASET_PATH="${FIRM_RQ4_DATASET_PATH:-firm_blackbox_llm/data/kcore5/movielens1m.csv}"
ITEM_MAP_PATH="${FIRM_RQ4_ITEM_MAP_PATH:-firm_blackbox_llm/data/kcore5/movielens1m_item_map.csv}"
ITEM_METADATA_PATH="${FIRM_RQ4_ITEM_METADATA_PATH-firm_blackbox_llm/data/metadata/movielens1m_item_features.json}"
PREPARE_METADATA="${FIRM_RQ4_PREPARE_METADATA:-auto}"

MAX_USERS="${FIRM_RQ4_MAX_USERS:-0}"
MAX_ROUNDS_PER_USER="${FIRM_RQ4_MAX_ROUNDS_PER_USER:-0}"
NEGATIVES="${FIRM_RQ4_NEGATIVES:-99}"
CONDITIONS="${FIRM_RQ4_CONDITIONS:-transient exposure_induced sustained_shift}"
SEED="${FIRM_RQ4_SEED:-2026}"
USER_SAMPLE_MODE="${FIRM_RQ4_USER_SAMPLE_MODE:-random}"

BASE_METHODS="${FIRM_RQ4_METHODS:-care}"
COMPONENT_METHODS="${FIRM_RQ4_COMPONENT_METHODS:-llmrank_full llmrank_recent llmrank_decay more ltt_static map pure care}"
BASE_CONTEXT_CAP="${FIRM_RQ4_CONTEXT_CAP:-30}"
BASE_RECENT_WINDOW="${FIRM_RQ4_RECENT_WINDOW:-20}"
BASE_DECAY_TAU="${FIRM_RQ4_DECAY_TAU:-10.0}"
BASE_RISK_TOLERANCE="${FIRM_RQ4_RISK_TOLERANCE:-0.10}"
BASE_CARE_ALPHA="${FIRM_RQ4_CARE_ALPHA:-0.05}"
BASE_CARE_DELAY_WINDOW="${FIRM_RQ4_CARE_DELAY_WINDOW:-5}"
BASE_CARE_RETENTION_GAMMA="${FIRM_RQ4_CARE_RETENTION_GAMMA:-0.70}"
BASE_CARE_VALIDATION_THRESHOLD="${FIRM_RQ4_CARE_VALIDATION_THRESHOLD:-0.50}"
BASE_RANDOM_NOISE_PROB="${FIRM_RQ4_RANDOM_NOISE_PROB:-0.05}"
BASE_TRANSIENT_BURST_LENGTH="${FIRM_RQ4_TRANSIENT_BURST_LENGTH:-5}"
BASE_SUSTAINED_SHIFT_CHANGE_POINT="${FIRM_RQ4_SUSTAINED_SHIFT_CHANGE_POINT:-5}"

MODEL_NAME="${FIRM_RQ4_MODEL_NAME:-qwen25_7b_instruct}"
MODEL_PATH="${FIRM_RQ4_MODEL_PATH:-${FIRM_MAIN_MODEL_PATH:-}}"
MAX_NEW_TOKENS="${FIRM_RQ4_MAX_NEW_TOKENS:-512}"
NUM_SHARDS="${FIRM_RQ4_NUM_SHARDS:-1}"
SHARD_INDEX="${FIRM_RQ4_SHARD_INDEX:-0}"
SHARD_STRATEGY="${FIRM_RQ4_SHARD_STRATEGY:-hash}"

read -r -a VARIANT_ARGS <<< "${VARIANTS}"

apply_variant() {
  local variant="$1"

  export FIRM_RQ1_METHODS="${BASE_METHODS}"
  export FIRM_RQ1_CONTEXT_CAP="${BASE_CONTEXT_CAP}"
  export FIRM_RQ1_RECENT_WINDOW="${BASE_RECENT_WINDOW}"
  export FIRM_RQ1_DECAY_TAU="${BASE_DECAY_TAU}"
  export FIRM_RQ1_LTT_RISK_TOLERANCE="${BASE_RISK_TOLERANCE}"
  export FIRM_RQ1_CARE_ALPHA="${BASE_CARE_ALPHA}"
  export FIRM_RQ1_CARE_DELAY_WINDOW="${BASE_CARE_DELAY_WINDOW}"
  export FIRM_RQ1_CARE_RETENTION_GAMMA="${BASE_CARE_RETENTION_GAMMA}"
  export FIRM_RQ1_CARE_VALIDATION_THRESHOLD="${BASE_CARE_VALIDATION_THRESHOLD}"
  export FIRM_RQ1_RANDOM_NOISE_PROB="${BASE_RANDOM_NOISE_PROB}"
  export FIRM_RQ1_TRANSIENT_BURST_LENGTH="${BASE_TRANSIENT_BURST_LENGTH}"
  export FIRM_RQ1_SUSTAINED_SHIFT_CHANGE_POINT="${BASE_SUSTAINED_SHIFT_CHANGE_POINT}"

  case "${variant}" in
    default)
      ;;
    gamma010)
      export FIRM_RQ1_CARE_RETENTION_GAMMA="0.10"
      ;;
    gamma030)
      export FIRM_RQ1_CARE_RETENTION_GAMMA="0.30"
      ;;
    gamma050)
      export FIRM_RQ1_CARE_RETENTION_GAMMA="0.50"
      ;;
    gamma070)
      export FIRM_RQ1_CARE_RETENTION_GAMMA="0.70"
      ;;
    gamma090)
      export FIRM_RQ1_CARE_RETENTION_GAMMA="0.90"
      ;;
    risk001)
      export FIRM_RQ1_LTT_RISK_TOLERANCE="0.01"
      ;;
    risk003)
      export FIRM_RQ1_LTT_RISK_TOLERANCE="0.03"
      ;;
    risk005)
      export FIRM_RQ1_LTT_RISK_TOLERANCE="0.05"
      ;;
    risk010)
      export FIRM_RQ1_LTT_RISK_TOLERANCE="0.10"
      ;;
    risk020)
      export FIRM_RQ1_LTT_RISK_TOLERANCE="0.20"
      ;;
    alpha010)
      export FIRM_RQ1_CARE_ALPHA="0.10"
      ;;
    alpha001)
      export FIRM_RQ1_CARE_ALPHA="0.01"
      ;;
    delay3)
      export FIRM_RQ1_CARE_DELAY_WINDOW="3"
      ;;
    delay8)
      export FIRM_RQ1_CARE_DELAY_WINDOW="8"
      ;;
    val010)
      export FIRM_RQ1_CARE_VALIDATION_THRESHOLD="0.10"
      ;;
    val030)
      export FIRM_RQ1_CARE_VALIDATION_THRESHOLD="0.30"
      ;;
    val050)
      export FIRM_RQ1_CARE_VALIDATION_THRESHOLD="0.50"
      ;;
    val070)
      export FIRM_RQ1_CARE_VALIDATION_THRESHOLD="0.70"
      ;;
    val090)
      export FIRM_RQ1_CARE_VALIDATION_THRESHOLD="0.90"
      ;;
    context15)
      export FIRM_RQ1_CONTEXT_CAP="15"
      ;;
    context50)
      export FIRM_RQ1_CONTEXT_CAP="50"
      ;;
    recent10)
      export FIRM_RQ1_RECENT_WINDOW="10"
      ;;
    recent30)
      export FIRM_RQ1_RECENT_WINDOW="30"
      ;;
    noise010)
      export FIRM_RQ1_RANDOM_NOISE_PROB="0.10"
      ;;
    noise030)
      export FIRM_RQ1_RANDOM_NOISE_PROB="0.30"
      ;;
    components)
      export FIRM_RQ1_METHODS="${COMPONENT_METHODS}"
      ;;
    *)
      echo "[rq4-matrix] unknown variant=${variant}" >&2
      exit 2
      ;;
  esac
}

echo "[rq4-matrix] root=${ROOT_DIR}"
echo "[rq4-matrix] prefix=${RUN_PREFIX}"
echo "[rq4-matrix] variants=${VARIANTS}"
echo "[rq4-matrix] dataset=${DATASET_NAME} users=${MAX_USERS} rounds=${MAX_ROUNDS_PER_USER} negatives=${NEGATIVES}"
echo "[rq4-matrix] conditions=${CONDITIONS}"
echo "[rq4-matrix] skip_llm=${SKIP_LLM}"
echo "[rq4-matrix] skip_prompt_build=${SKIP_PROMPT_BUILD}"

mkdir -p "${OUTPUT_ROOT}/tables" "${OUTPUT_ROOT}/manifests" "${OUTPUT_ROOT}/prompts"

for variant in "${VARIANT_ARGS[@]}"; do
  apply_variant "${variant}"
  RUN_NAME="${RUN_PREFIX}_${variant}"
  PROMPTS_PATH="${OUTPUT_ROOT}/prompts/${RUN_NAME}.jsonl"
  RQ3_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq3_validation.csv"
  RQ3_JSON="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq3_validation.json"

  export FIRM_RQ1_EMBEDDINGS="${FIRM_RQ4_EMBEDDINGS:-${FIRM_EMBEDDINGS:-${FIRM_RQ1_EMBEDDINGS:-}}}"
  export FIRM_RQ1_CONTROLLER_CONFIG="${FIRM_RQ4_CONTROLLER_CONFIG:-${FIRM_CONTROLLER_CONFIG:-${FIRM_RQ1_CONTROLLER_CONFIG:-}}}"
  export FIRM_RQ1_POLICY_UTILITIES="${FIRM_RQ4_POLICY_UTILITIES:-${FIRM_POLICY_UTILITIES:-${FIRM_RQ1_POLICY_UTILITIES:-}}}"
  export FIRM_RQ1_CONTROLLER_INPUTS="${FIRM_RQ4_CONTROLLER_INPUTS:-${FIRM_CONTROLLER_INPUTS:-${FIRM_RQ1_CONTROLLER_INPUTS:-}}}"
  export FIRM_RQ1_VARIANT="${variant}"
  export FIRM_RQ1_RUN_NAME="${RUN_NAME}"
  export FIRM_RQ1_OUTPUT_ROOT="${OUTPUT_ROOT}"
  export FIRM_RQ1_PROMPTS_PATH="${PROMPTS_PATH}"
  export FIRM_RQ1_DATASET_NAME="${DATASET_NAME}"
  export FIRM_RQ1_DATASET_PATH="${DATASET_PATH}"
  export FIRM_RQ1_ITEM_MAP_PATH="${ITEM_MAP_PATH}"
  export FIRM_RQ1_ITEM_METADATA_PATH="${ITEM_METADATA_PATH}"
  export FIRM_RQ1_PREPARE_METADATA="${PREPARE_METADATA}"
  export FIRM_RQ1_MAX_USERS="${MAX_USERS}"
  export FIRM_RQ1_MAX_ROUNDS_PER_USER="${MAX_ROUNDS_PER_USER}"
  export FIRM_RQ1_NEGATIVES="${NEGATIVES}"
  export FIRM_RQ1_CONDITIONS="${CONDITIONS}"
  export FIRM_RQ1_SEED="${SEED}"
  export FIRM_RQ1_USER_SAMPLE_MODE="${USER_SAMPLE_MODE}"
  export FIRM_RQ1_SAMPLED_USERS_OUTPUT="${SAMPLED_USERS_FILE}"
  export FIRM_RQ1_MODEL_NAME="${MODEL_NAME}"
  export FIRM_RQ1_MODEL_PATH="${MODEL_PATH}"
  export FIRM_RQ1_MAX_NEW_TOKENS="${MAX_NEW_TOKENS}"
  export FIRM_RQ1_NUM_SHARDS="${NUM_SHARDS}"
  export FIRM_RQ1_SHARD_INDEX="${SHARD_INDEX}"
  export FIRM_RQ1_SHARD_STRATEGY="${SHARD_STRATEGY}"
  export FIRM_RQ1_SKIP_LLM="${SKIP_LLM}"
  export FIRM_RQ1_SKIP_PROMPT_BUILD="${SKIP_PROMPT_BUILD}"

  if [[ -f "${SAMPLED_USERS_FILE}" ]]; then
    export FIRM_RQ1_SAMPLED_USERS_INPUT="${SAMPLED_USERS_FILE}"
  else
    unset FIRM_RQ1_SAMPLED_USERS_INPUT
  fi

  echo "[rq4-matrix] running variant=${variant} run=${RUN_NAME} methods=${FIRM_RQ1_METHODS}"
  bash firm_blackbox_llm/scripts/run_rq1_pipeline.sh

  if [[ "${SUMMARIZE_RQ3}" == "1" && " ${FIRM_RQ1_METHODS} " == *" care "* ]]; then
    "${PYTHON_BIN}" firm_blackbox_llm/scripts/summarize_rq3_validation.py \
      --prompts "${PROMPTS_PATH}" \
      --method care \
      --risk-tolerance "${FIRM_RQ1_LTT_RISK_TOLERANCE}" \
      --output-csv "${RQ3_CSV}" \
      --output-json "${RQ3_JSON}"
  fi
done

if [[ "${SKIP_MATRIX_SUMMARY}" != "1" ]]; then
  "${PYTHON_BIN}" firm_blackbox_llm/scripts/summarize_rq4_matrix.py \
    --output-root "${OUTPUT_ROOT}" \
    --run-prefix "${RUN_PREFIX}" \
    --variants "${VARIANT_ARGS[@]}" \
    --output-csv "${OUTPUT_ROOT}/tables/${RUN_PREFIX}.rq4_matrix.csv" \
    --output-json "${OUTPUT_ROOT}/tables/${RUN_PREFIX}.rq4_matrix.json"

  echo "[rq4-matrix] summary_csv=${OUTPUT_ROOT}/tables/${RUN_PREFIX}.rq4_matrix.csv"
  echo "[rq4-matrix] summary_json=${OUTPUT_ROOT}/tables/${RUN_PREFIX}.rq4_matrix.json"
else
  echo "[rq4-matrix] FIRM_RQ4_SKIP_MATRIX_SUMMARY=1; summary skipped"
fi
