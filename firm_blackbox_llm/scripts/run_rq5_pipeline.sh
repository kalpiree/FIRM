#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FIRM_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${ROOT_DIR}"

if [[ -f ".venv/bin/activate" ]]; then
  source ".venv/bin/activate"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_NAME="${FIRM_RQ5_RUN_NAME:-rq5_components_movielens}"
OUTPUT_ROOT="${FIRM_RQ5_OUTPUT_ROOT:-firm_blackbox_llm/outputs}"
NUM_SHARDS="${FIRM_RQ5_NUM_SHARDS:-1}"
PROMPTS_PATH="${OUTPUT_ROOT}/prompts/${RUN_NAME}.jsonl"
RANKINGS_PATH="${OUTPUT_ROOT}/llm_rankings/${RUN_NAME}.rankings.jsonl"
SUMMARY_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.summary.csv"
SHIFT_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq2_shift_table.csv"
SHIFT_JSON="${OUTPUT_ROOT}/tables/${RUN_NAME}.rq2_shift_table.json"
ABLATION_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.ablation_table.csv"
ABLATION_TEX="${OUTPUT_ROOT}/tables/${RUN_NAME}.ablation_table.tex"
RUNTIME_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.runtime_breakdown.csv"
RUNTIME_TEX="${OUTPUT_ROOT}/tables/${RUN_NAME}.runtime_breakdown.tex"

export FIRM_RQ1_EMBEDDINGS="${FIRM_RQ5_EMBEDDINGS:-${FIRM_EMBEDDINGS:-${FIRM_RQ1_EMBEDDINGS:-}}}"
export FIRM_RQ1_CONTROLLER_CONFIG="${FIRM_RQ5_CONTROLLER_CONFIG:-${FIRM_CONTROLLER_CONFIG:-${FIRM_RQ1_CONTROLLER_CONFIG:-}}}"
export FIRM_RQ1_POLICY_UTILITIES="${FIRM_RQ5_POLICY_UTILITIES:-${FIRM_POLICY_UTILITIES:-${FIRM_RQ1_POLICY_UTILITIES:-}}}"
export FIRM_RQ1_CONTROLLER_INPUTS="${FIRM_RQ5_CONTROLLER_INPUTS:-${FIRM_CONTROLLER_INPUTS:-${FIRM_RQ1_CONTROLLER_INPUTS:-}}}"
export FIRM_RQ1_VARIANT="${FIRM_RQ5_VARIANT:-base}"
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
export FIRM_RQ1_DATASET_NAME="${FIRM_RQ5_DATASET_NAME:-movielens1m}"
export FIRM_RQ1_DATASET_PATH="${FIRM_RQ5_DATASET_PATH:-firm_blackbox_llm/data/kcore5/movielens1m.csv}"
export FIRM_RQ1_ITEM_MAP_PATH="${FIRM_RQ5_ITEM_MAP_PATH:-firm_blackbox_llm/data/kcore5/movielens1m_item_map.csv}"
export FIRM_RQ1_ITEM_METADATA_PATH="${FIRM_RQ5_ITEM_METADATA_PATH-firm_blackbox_llm/data/metadata/movielens1m_item_features.json}"
export FIRM_RQ1_MAX_USERS="${FIRM_RQ5_MAX_USERS:-500}"
export FIRM_RQ1_USER_SAMPLE_MODE="${FIRM_RQ5_USER_SAMPLE_MODE:-random}"
export FIRM_RQ1_MAX_ROUNDS_PER_USER="${FIRM_RQ5_MAX_ROUNDS_PER_USER:-20}"
export FIRM_RQ1_NEGATIVES="${FIRM_RQ5_NEGATIVES:-99}"
export FIRM_RQ1_CONTEXT_CAP="${FIRM_RQ5_CONTEXT_CAP:-50}"
export FIRM_RQ1_CONDITIONS="${FIRM_RQ5_CONDITIONS:-transient exposure_induced sustained_shift}"
export FIRM_RQ1_METHODS="${FIRM_RQ5_METHODS:-care_euclidean care_no_retention care_binary_weight care_no_delayed_validation care_no_anytime care_no_utility care}"
export FIRM_RQ1_SEED="${FIRM_RQ5_SEED:-2026}"
export FIRM_RQ1_RANDOM_NOISE_PROB="${FIRM_RQ5_RANDOM_NOISE_PROB:-0.05}"
export FIRM_RQ1_TRANSIENT_BURST_LENGTH="${FIRM_RQ5_TRANSIENT_BURST_LENGTH:-5}"
export FIRM_RQ1_SUSTAINED_SHIFT_CHANGE_POINT="${FIRM_RQ5_SUSTAINED_SHIFT_CHANGE_POINT:-5}"
export FIRM_RQ1_LTT_RISK_TOLERANCE="${FIRM_RQ5_RISK_TOLERANCE:-0.10}"
export FIRM_RQ1_CARE_ALPHA="${FIRM_RQ5_CARE_ALPHA:-0.05}"
export FIRM_RQ1_CARE_DELAY_WINDOW="${FIRM_RQ5_CARE_DELAY_WINDOW:-5}"
export FIRM_RQ1_CARE_RETENTION_GAMMA="${FIRM_RQ5_CARE_RETENTION_GAMMA:-0.70}"
export FIRM_RQ1_CARE_VALIDATION_THRESHOLD="${FIRM_RQ5_CARE_VALIDATION_THRESHOLD:-0.50}"
export FIRM_RQ1_MODEL_NAME="${FIRM_RQ5_MODEL_NAME:-qwen25_7b_instruct}"
export FIRM_RQ1_MODEL_PATH="${FIRM_RQ5_MODEL_PATH:-${FIRM_MAIN_MODEL_PATH:-}}"
export FIRM_RQ1_MAX_NEW_TOKENS="${FIRM_RQ5_MAX_NEW_TOKENS:-512}"
export FIRM_RQ1_NUM_SHARDS="${NUM_SHARDS}"
export FIRM_RQ1_SHARD_INDEX="${FIRM_RQ5_SHARD_INDEX:-0}"
export FIRM_RQ1_SHARD_STRATEGY="${FIRM_RQ5_SHARD_STRATEGY:-hash}"
export FIRM_RQ1_SKIP_LLM="${FIRM_RQ5_SKIP_LLM:-0}"
export FIRM_RQ1_SKIP_PROMPT_BUILD="${FIRM_RQ5_SKIP_PROMPT_BUILD:-0}"
export FIRM_RQ1_PREPARE_METADATA="${FIRM_RQ5_PREPARE_METADATA:-auto}"

bash firm_blackbox_llm/scripts/run_rq1_pipeline.sh

if [[ "${FIRM_RQ1_SKIP_LLM}" != "1" && "${FIRM_RQ1_NUM_SHARDS}" == "1" ]]; then
  "${PYTHON_BIN}" firm_blackbox_llm/scripts/summarize_rq2_shift.py \
    --input "${RANKINGS_PATH}" \
    --output-csv "${SHIFT_CSV}" \
    --output-json "${SHIFT_JSON}"
  "${PYTHON_BIN}" firm_blackbox_llm/scripts/build_rq4_ablation_table.py \
    --run-name "${RUN_NAME}" \
    --output-root "${OUTPUT_ROOT}" \
    --risk-tolerance "${FIRM_RQ1_LTT_RISK_TOLERANCE}" \
    --output-csv "${ABLATION_CSV}" \
    --output-latex "${ABLATION_TEX}"
fi

read -r -a RUNTIME_CONDITION_ARGS <<< "${FIRM_RQ1_CONDITIONS}"
"${PYTHON_BIN}" firm_blackbox_llm/scripts/profile_runtime_breakdown.py \
  --variant "${FIRM_RQ1_VARIANT}" \
  --conditions "${RUNTIME_CONDITION_ARGS[@]}" \
  --dataset-name "${FIRM_RQ1_DATASET_NAME}" \
  --dataset-path "${FIRM_RQ1_DATASET_PATH}" \
  --item-metadata "${FIRM_RQ1_ITEM_METADATA_PATH}" \
  --seed "${FIRM_RQ1_SEED}" \
  --max-users "${FIRM_RQ5_RUNTIME_MAX_USERS:-${FIRM_RQ1_MAX_USERS}}" \
  --user-sample-mode "${FIRM_RQ1_USER_SAMPLE_MODE}" \
  --max-rounds-per-user "${FIRM_RQ5_RUNTIME_MAX_ROUNDS_PER_USER:-${FIRM_RQ1_MAX_ROUNDS_PER_USER}}" \
  --negatives "${FIRM_RQ1_NEGATIVES}" \
  --context-cap "${FIRM_RQ1_CONTEXT_CAP}" \
  --ltt-risk-tolerance "${FIRM_RQ1_LTT_RISK_TOLERANCE}" \
  --care-alpha "${FIRM_RQ1_CARE_ALPHA}" \
  --care-delay-window "${FIRM_RQ1_CARE_DELAY_WINDOW}" \
  --care-retention-gamma "${FIRM_RQ1_CARE_RETENTION_GAMMA}" \
  --care-validation-threshold "${FIRM_RQ1_CARE_VALIDATION_THRESHOLD}" \
  --transient-burst-length "${FIRM_RQ1_TRANSIENT_BURST_LENGTH}" \
  --sustained-shift-change-point "${FIRM_RQ1_SUSTAINED_SHIFT_CHANGE_POINT}" \
  --random-noise-prob "${FIRM_RQ1_RANDOM_NOISE_PROB}" \
  --llm-summary-csv "${SUMMARY_CSV}" \
  --output-csv "${RUNTIME_CSV}" \
  --output-latex "${RUNTIME_TEX}"

echo "[rq5-pipeline] prompts=${PROMPTS_PATH}"
echo "[rq5-pipeline] ablation_csv=${ABLATION_CSV}"
echo "[rq5-pipeline] runtime_csv=${RUNTIME_CSV}"
