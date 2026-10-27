#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FIRM_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${ROOT_DIR}"

if [[ -f ".venv/bin/activate" ]]; then
  source ".venv/bin/activate"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_NAME="${FIRM_RQ3_RUN_NAME:-rq3_validation_pilot_movielens}"
OUTPUT_ROOT="${FIRM_RQ3_OUTPUT_ROOT:-firm_blackbox_llm/outputs}"
PROMPTS_PATH="${OUTPUT_ROOT}/prompts/${RUN_NAME}.jsonl"
SUMMARY_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq3_validation.csv"
SUMMARY_JSON="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq3_validation.json"

export FIRM_RQ1_EMBEDDINGS="${FIRM_RQ3_EMBEDDINGS:-${FIRM_EMBEDDINGS:-${FIRM_RQ1_EMBEDDINGS:-}}}"
export FIRM_RQ1_CONTROLLER_CONFIG="${FIRM_RQ3_CONTROLLER_CONFIG:-${FIRM_CONTROLLER_CONFIG:-${FIRM_RQ1_CONTROLLER_CONFIG:-}}}"
export FIRM_RQ1_POLICY_UTILITIES="${FIRM_RQ3_POLICY_UTILITIES:-${FIRM_POLICY_UTILITIES:-${FIRM_RQ1_POLICY_UTILITIES:-}}}"
export FIRM_RQ1_CONTROLLER_INPUTS="${FIRM_RQ3_CONTROLLER_INPUTS:-${FIRM_CONTROLLER_INPUTS:-${FIRM_RQ1_CONTROLLER_INPUTS:-}}}"
export FIRM_RQ1_VARIANT="${FIRM_RQ3_VARIANT:-base}"
export FIRM_RQ1_RUN_NAME="${RUN_NAME}"
export FIRM_RQ1_OUTPUT_ROOT="${OUTPUT_ROOT}"
export FIRM_RQ1_PROMPTS_PATH="${PROMPTS_PATH}"
export FIRM_RQ1_DATASET_NAME="${FIRM_RQ3_DATASET_NAME:-movielens1m}"
export FIRM_RQ1_DATASET_PATH="${FIRM_RQ3_DATASET_PATH:-firm_blackbox_llm/data/kcore5/movielens1m.csv}"
export FIRM_RQ1_ITEM_MAP_PATH="${FIRM_RQ3_ITEM_MAP_PATH:-firm_blackbox_llm/data/kcore5/movielens1m_item_map.csv}"
export FIRM_RQ1_ITEM_METADATA_PATH="${FIRM_RQ3_ITEM_METADATA_PATH-firm_blackbox_llm/data/metadata/movielens1m_item_features.json}"
export FIRM_RQ1_MAX_USERS="${FIRM_RQ3_MAX_USERS:-0}"
export FIRM_RQ1_USER_SAMPLE_MODE="${FIRM_RQ3_USER_SAMPLE_MODE:-random}"
export FIRM_RQ1_MAX_ROUNDS_PER_USER="${FIRM_RQ3_MAX_ROUNDS_PER_USER:-0}"
export FIRM_RQ1_NEGATIVES="${FIRM_RQ3_NEGATIVES:-99}"
export FIRM_RQ1_CONTEXT_CAP="${FIRM_RQ3_CONTEXT_CAP:-30}"
export FIRM_RQ1_CONDITIONS="${FIRM_RQ3_CONDITIONS:-random transient exposure_induced targeted sustained_shift}"
export FIRM_RQ1_METHODS="${FIRM_RQ3_METHODS:-care}"
export FIRM_RQ1_SEED="${FIRM_RQ3_SEED:-2026}"
export FIRM_RQ1_SKIP_LLM=1
export FIRM_RQ1_PREPARE_METADATA="${FIRM_RQ3_PREPARE_METADATA:-auto}"
export FIRM_RQ1_RANDOM_NOISE_PROB="${FIRM_RQ3_RANDOM_NOISE_PROB:-0.05}"
export FIRM_RQ1_TRANSIENT_BURST_LENGTH="${FIRM_RQ3_TRANSIENT_BURST_LENGTH:-5}"
export FIRM_RQ1_SUSTAINED_SHIFT_CHANGE_POINT="${FIRM_RQ3_SUSTAINED_SHIFT_CHANGE_POINT:-5}"
export FIRM_RQ1_LTT_RISK_TOLERANCE="${FIRM_RQ3_RISK_TOLERANCE:-0.10}"
export FIRM_RQ1_CARE_ALPHA="${FIRM_RQ3_CARE_ALPHA:-0.05}"
export FIRM_RQ1_CARE_DELAY_WINDOW="${FIRM_RQ3_CARE_DELAY_WINDOW:-5}"
export FIRM_RQ1_CARE_RETENTION_GAMMA="${FIRM_RQ3_CARE_RETENTION_GAMMA:-0.70}"
export FIRM_RQ1_CARE_VALIDATION_THRESHOLD="${FIRM_RQ3_CARE_VALIDATION_THRESHOLD:-0.50}"

bash firm_blackbox_llm/scripts/run_rq1_pipeline.sh

"${PYTHON_BIN}" firm_blackbox_llm/scripts/summarize_rq3_validation.py \
  --prompts "${PROMPTS_PATH}" \
  --method "${FIRM_RQ3_METHOD:-care}" \
  --risk-tolerance "${FIRM_RQ3_RISK_TOLERANCE:-0.10}" \
  --output-csv "${SUMMARY_CSV}" \
  --output-json "${SUMMARY_JSON}"

echo "[rq3-pipeline] prompts=${PROMPTS_PATH}"
echo "[rq3-pipeline] summary_csv=${SUMMARY_CSV}"
echo "[rq3-pipeline] summary_json=${SUMMARY_JSON}"
