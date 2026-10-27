#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FIRM_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${ROOT_DIR}"

if [[ -f ".venv/bin/activate" ]]; then
  source ".venv/bin/activate"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_NAME="${FIRM_RQ2_RUN_NAME:-rq2_shift_movielens}"
OUTPUT_ROOT="${FIRM_RQ2_OUTPUT_ROOT:-firm_blackbox_llm/outputs}"
NUM_SHARDS="${FIRM_RQ2_NUM_SHARDS:-1}"
PROMPTS_PATH="${OUTPUT_ROOT}/prompts/${RUN_NAME}.jsonl"
RANKINGS_PATH="${OUTPUT_ROOT}/llm_rankings/${RUN_NAME}.rankings.jsonl"
SUMMARY_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.summary.csv"
SHIFT_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq2_shift_table.csv"
SHIFT_JSON="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq2_shift_table.json"
POINTS_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq2_plot_points.csv"
CURVES_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq2_round_curves.csv"
DELAYS_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq2_user_delays.csv"
PLOT_JSON="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq2_plot_values.json"

export FIRM_RQ1_EMBEDDINGS="${FIRM_RQ2_EMBEDDINGS:-${FIRM_EMBEDDINGS:-${FIRM_RQ1_EMBEDDINGS:-}}}"
export FIRM_RQ1_CONTROLLER_CONFIG="${FIRM_RQ2_CONTROLLER_CONFIG:-${FIRM_CONTROLLER_CONFIG:-${FIRM_RQ1_CONTROLLER_CONFIG:-}}}"
export FIRM_RQ1_POLICY_UTILITIES="${FIRM_RQ2_POLICY_UTILITIES:-${FIRM_POLICY_UTILITIES:-${FIRM_RQ1_POLICY_UTILITIES:-}}}"
export FIRM_RQ1_CONTROLLER_INPUTS="${FIRM_RQ2_CONTROLLER_INPUTS:-${FIRM_CONTROLLER_INPUTS:-${FIRM_RQ1_CONTROLLER_INPUTS:-}}}"
export FIRM_RQ1_VARIANT="${FIRM_RQ2_VARIANT:-base}"
export FIRM_RQ1_RUN_NAME="${RUN_NAME}"
export FIRM_RQ1_OUTPUT_ROOT="${OUTPUT_ROOT}"
export FIRM_RQ1_PROMPTS_PATH="${PROMPTS_PATH}"
if [[ "${NUM_SHARDS}" == "1" ]]; then
  export FIRM_RQ1_RANKINGS_PATH="${RANKINGS_PATH}"
  export FIRM_RQ1_SUMMARY_CSV="${SUMMARY_CSV}"
else
  unset FIRM_RQ1_RANKINGS_PATH
  unset FIRM_RQ1_SUMMARY_CSV
fi
export FIRM_RQ1_DATASET_NAME="${FIRM_RQ2_DATASET_NAME:-movielens1m}"
export FIRM_RQ1_DATASET_PATH="${FIRM_RQ2_DATASET_PATH:-firm_blackbox_llm/data/kcore5/movielens1m.csv}"
export FIRM_RQ1_ITEM_MAP_PATH="${FIRM_RQ2_ITEM_MAP_PATH:-firm_blackbox_llm/data/kcore5/movielens1m_item_map.csv}"
export FIRM_RQ1_ITEM_METADATA_PATH="${FIRM_RQ2_ITEM_METADATA_PATH-firm_blackbox_llm/data/metadata/movielens1m_item_features.json}"
export FIRM_RQ1_MAX_USERS="${FIRM_RQ2_MAX_USERS:-500}"
export FIRM_RQ1_USER_SAMPLE_MODE="${FIRM_RQ2_USER_SAMPLE_MODE:-random}"
export FIRM_RQ1_MAX_ROUNDS_PER_USER="${FIRM_RQ2_MAX_ROUNDS_PER_USER:-20}"
export FIRM_RQ1_NEGATIVES="${FIRM_RQ2_NEGATIVES:-99}"
export FIRM_RQ1_CONTEXT_CAP="${FIRM_RQ2_CONTEXT_CAP:-50}"
export FIRM_RQ1_CONDITIONS="${FIRM_RQ2_CONDITIONS:-transient sustained_shift}"
export FIRM_RQ1_METHODS="${FIRM_RQ2_METHODS:-llmrank_full llmrank_recent llmrank_decay more ltt_static map pure care}"
export FIRM_RQ1_SEED="${FIRM_RQ2_SEED:-2026}"
export FIRM_RQ1_RANDOM_NOISE_PROB="${FIRM_RQ2_RANDOM_NOISE_PROB:-0.05}"
export FIRM_RQ1_TRANSIENT_BURST_LENGTH="${FIRM_RQ2_TRANSIENT_BURST_LENGTH:-5}"
export FIRM_RQ1_SUSTAINED_SHIFT_CHANGE_POINT="${FIRM_RQ2_SUSTAINED_SHIFT_CHANGE_POINT:-5}"
export FIRM_RQ1_LTT_RISK_TOLERANCE="${FIRM_RQ2_RISK_TOLERANCE:-0.10}"
export FIRM_RQ1_CARE_ALPHA="${FIRM_RQ2_CARE_ALPHA:-0.05}"
export FIRM_RQ1_CARE_DELAY_WINDOW="${FIRM_RQ2_CARE_DELAY_WINDOW:-5}"
export FIRM_RQ1_CARE_RETENTION_GAMMA="${FIRM_RQ2_CARE_RETENTION_GAMMA:-0.70}"
export FIRM_RQ1_CARE_VALIDATION_THRESHOLD="${FIRM_RQ2_CARE_VALIDATION_THRESHOLD:-0.50}"
export FIRM_RQ1_MODEL_NAME="${FIRM_RQ2_MODEL_NAME:-qwen25_7b_instruct}"
export FIRM_RQ1_MODEL_PATH="${FIRM_RQ2_MODEL_PATH:-${FIRM_MAIN_MODEL_PATH:-}}"
export FIRM_RQ1_MAX_NEW_TOKENS="${FIRM_RQ2_MAX_NEW_TOKENS:-512}"
export FIRM_RQ1_NUM_SHARDS="${NUM_SHARDS}"
export FIRM_RQ1_SHARD_INDEX="${FIRM_RQ2_SHARD_INDEX:-0}"
export FIRM_RQ1_SHARD_STRATEGY="${FIRM_RQ2_SHARD_STRATEGY:-hash}"
export FIRM_RQ1_SKIP_LLM="${FIRM_RQ2_SKIP_LLM:-0}"
export FIRM_RQ1_SKIP_PROMPT_BUILD="${FIRM_RQ2_SKIP_PROMPT_BUILD:-0}"
export FIRM_RQ1_PREPARE_METADATA="${FIRM_RQ2_PREPARE_METADATA:-auto}"

bash firm_blackbox_llm/scripts/run_rq1_pipeline.sh

if [[ "${FIRM_RQ1_SKIP_LLM}" != "1" && "${FIRM_RQ1_NUM_SHARDS}" == "1" ]]; then
  "${PYTHON_BIN}" firm_blackbox_llm/scripts/summarize_rq2_shift.py \
    --input "${RANKINGS_PATH}" \
    --output-csv "${SHIFT_CSV}" \
    --output-json "${SHIFT_JSON}"
  "${PYTHON_BIN}" firm_blackbox_llm/scripts/export_rq2_plot_values.py \
    --input "${RANKINGS_PATH}" \
    --run-name "${RUN_NAME}" \
    --points-csv "${POINTS_CSV}" \
    --curves-csv "${CURVES_CSV}" \
    --delays-csv "${DELAYS_CSV}" \
    --output-json "${PLOT_JSON}"
fi

echo "[rq2-pipeline] prompts=${PROMPTS_PATH}"
echo "[rq2-pipeline] rankings=${RANKINGS_PATH}"
echo "[rq2-pipeline] shift_csv=${SHIFT_CSV}"
