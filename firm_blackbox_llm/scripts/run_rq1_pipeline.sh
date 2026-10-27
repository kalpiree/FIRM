#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${FIRM_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${ROOT_DIR}"

if [[ -f ".venv/bin/activate" ]]; then
  source ".venv/bin/activate"
fi

PYTHON_BIN="${PYTHON_BIN:-python}"

DATASET_NAME="${FIRM_RQ1_DATASET_NAME:-movielens1m}"
DATASET_PATH="${FIRM_RQ1_DATASET_PATH:-firm_blackbox_llm/data/kcore5/movielens1m.csv}"
ITEM_MAP_PATH="${FIRM_RQ1_ITEM_MAP_PATH:-firm_blackbox_llm/data/kcore5/movielens1m_item_map.csv}"
ITEM_METADATA_PATH="${FIRM_RQ1_ITEM_METADATA_PATH-firm_blackbox_llm/data/metadata/movielens1m_item_features.json}"

RUN_NAME="${FIRM_RQ1_RUN_NAME:-rq1_metadata_movielens_qwen05}"
OUTPUT_ROOT="${FIRM_RQ1_OUTPUT_ROOT:-firm_blackbox_llm/outputs}"
PROMPTS_PATH="${FIRM_RQ1_PROMPTS_PATH:-${OUTPUT_ROOT}/prompts/${RUN_NAME}.jsonl}"
NUM_SHARDS="${FIRM_RQ1_NUM_SHARDS:-1}"
SHARD_INDEX="${FIRM_RQ1_SHARD_INDEX:-0}"
SHARD_STRATEGY="${FIRM_RQ1_SHARD_STRATEGY:-modulo}"
if [[ "${NUM_SHARDS}" != "1" && -z "${FIRM_RQ1_RANKINGS_PATH:-}" ]]; then
  RANKINGS_PATH="${OUTPUT_ROOT}/llm_rankings/${RUN_NAME}.shard${SHARD_INDEX}-of-${NUM_SHARDS}.rankings.jsonl"
else
  RANKINGS_PATH="${FIRM_RQ1_RANKINGS_PATH:-${OUTPUT_ROOT}/llm_rankings/${RUN_NAME}.rankings.jsonl}"
fi
if [[ "${NUM_SHARDS}" != "1" && -z "${FIRM_RQ1_SUMMARY_CSV:-}" ]]; then
  SUMMARY_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.shard${SHARD_INDEX}-of-${NUM_SHARDS}.summary.csv"
else
  SUMMARY_CSV="${FIRM_RQ1_SUMMARY_CSV:-${OUTPUT_ROOT}/tables/${RUN_NAME}.summary.csv}"
fi
if [[ "${NUM_SHARDS}" != "1" && -z "${FIRM_RQ1_SUMMARY_JSON:-}" ]]; then
  SUMMARY_JSON="${OUTPUT_ROOT}/tables/${RUN_NAME}.shard${SHARD_INDEX}-of-${NUM_SHARDS}.summary.json"
else
  SUMMARY_JSON="${FIRM_RQ1_SUMMARY_JSON:-${OUTPUT_ROOT}/tables/${RUN_NAME}.summary.json}"
fi
if [[ "${NUM_SHARDS}" != "1" && -z "${FIRM_RQ1_MAIN_TABLE_CSV:-}" ]]; then
  MAIN_TABLE_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.shard${SHARD_INDEX}-of-${NUM_SHARDS}.main_table.csv"
else
  MAIN_TABLE_CSV="${FIRM_RQ1_MAIN_TABLE_CSV:-${OUTPUT_ROOT}/tables/${RUN_NAME}.main_table.csv}"
fi
if [[ "${NUM_SHARDS}" != "1" && -z "${FIRM_RQ1_CONDITION_TABLE_CSV:-}" ]]; then
  CONDITION_TABLE_CSV="${OUTPUT_ROOT}/tables/${RUN_NAME}.shard${SHARD_INDEX}-of-${NUM_SHARDS}.condition_table.csv"
else
  CONDITION_TABLE_CSV="${FIRM_RQ1_CONDITION_TABLE_CSV:-${OUTPUT_ROOT}/tables/${RUN_NAME}.condition_table.csv}"
fi
if [[ "${NUM_SHARDS}" != "1" && -z "${FIRM_RQ1_AUDIT_JSON:-}" ]]; then
  AUDIT_JSON="${OUTPUT_ROOT}/manifests/${RUN_NAME}.shard${SHARD_INDEX}-of-${NUM_SHARDS}.audit.json"
else
  AUDIT_JSON="${FIRM_RQ1_AUDIT_JSON:-${OUTPUT_ROOT}/manifests/${RUN_NAME}.audit.json}"
fi

MAX_USERS="${FIRM_RQ1_MAX_USERS:-0}"
MAX_ROUNDS_PER_USER="${FIRM_RQ1_MAX_ROUNDS_PER_USER:-0}"
NEGATIVES="${FIRM_RQ1_NEGATIVES:-99}"
CONDITIONS="${FIRM_RQ1_CONDITIONS:-clean random transient exposure_induced targeted}"
METHODS="${FIRM_RQ1_METHODS:-llmrank_full llmrank_recent llmrank_decay more ltt_static map pure care}"
SEED="${FIRM_RQ1_SEED:-17}"
USER_SAMPLE_MODE="${FIRM_RQ1_USER_SAMPLE_MODE:-first}"
SAMPLED_USERS_INPUT="${FIRM_RQ1_SAMPLED_USERS_INPUT:-}"
SAMPLED_USERS_OUTPUT="${FIRM_RQ1_SAMPLED_USERS_OUTPUT:-${OUTPUT_ROOT}/manifests/${RUN_NAME}.sampled_users.json}"
CONTEXT_CAP="${FIRM_RQ1_CONTEXT_CAP:-50}"
RECENT_WINDOW="${FIRM_RQ1_RECENT_WINDOW:-20}"
DECAY_TAU="${FIRM_RQ1_DECAY_TAU:-10.0}"
LTT_RISK_TOLERANCE="${FIRM_RQ1_LTT_RISK_TOLERANCE:-0.10}"
CARE_ALPHA="${FIRM_RQ1_CARE_ALPHA:-0.05}"
CARE_DELAY_WINDOW="${FIRM_RQ1_CARE_DELAY_WINDOW:-5}"
CARE_RETENTION_GAMMA="${FIRM_RQ1_CARE_RETENTION_GAMMA:-0.70}"
CARE_VALIDATION_THRESHOLD="${FIRM_RQ1_CARE_VALIDATION_THRESHOLD:-0.50}"
RANDOM_NOISE_PROB="${FIRM_RQ1_RANDOM_NOISE_PROB:-0.05}"
TRANSIENT_BURST_LENGTH="${FIRM_RQ1_TRANSIENT_BURST_LENGTH:-5}"
SUSTAINED_SHIFT_CHANGE_POINT="${FIRM_RQ1_SUSTAINED_SHIFT_CHANGE_POINT:-5}"

MODEL_NAME="${FIRM_RQ1_MODEL_NAME:-qwen25_7b_instruct}"
MODEL_PATH="${FIRM_RQ1_MODEL_PATH:-${FIRM_MAIN_MODEL_PATH:-}}"
MAX_NEW_TOKENS="${FIRM_RQ1_MAX_NEW_TOKENS:-512}"
LIMIT="${FIRM_RQ1_LIMIT:-}"
SKIP_LLM="${FIRM_RQ1_SKIP_LLM:-0}"
SKIP_PROMPT_BUILD="${FIRM_RQ1_SKIP_PROMPT_BUILD:-0}"
PREPARE_METADATA="${FIRM_RQ1_PREPARE_METADATA:-auto}"
EMBEDDINGS="${FIRM_RQ1_EMBEDDINGS:-${FIRM_EMBEDDINGS:-}}"
CONTROLLER_CONFIG="${FIRM_RQ1_CONTROLLER_CONFIG:-${FIRM_CONTROLLER_CONFIG:-}}"
POLICY_UTILITIES="${FIRM_RQ1_POLICY_UTILITIES:-${FIRM_POLICY_UTILITIES:-}}"
CONTROLLER_INPUTS="${FIRM_RQ1_CONTROLLER_INPUTS:-${FIRM_CONTROLLER_INPUTS:-}}"
VARIANT="${FIRM_RQ1_VARIANT:-base}"
if [[ -n "${FIRM_CONTROLLER_INPUT_ROOT:-}" ]]; then
  INPUT_DIRECTORY="${FIRM_CONTROLLER_INPUT_ROOT}/{dataset}/seed{seed}/{variant}"
  EMBEDDINGS="${EMBEDDINGS:-${INPUT_DIRECTORY}/embeddings.json}"
  CONTROLLER_CONFIG="${CONTROLLER_CONFIG:-${INPUT_DIRECTORY}/controller_config.json}"
  POLICY_UTILITIES="${POLICY_UTILITIES:-${INPUT_DIRECTORY}/policy_utilities.json}"
fi
expand_input_path() {
  local value="$1"
  value="${value//\{dataset\}/${DATASET_NAME}}"
  value="${value//\{seed\}/${SEED}}"
  value="${value//\{variant\}/${VARIANT}}"
  printf '%s' "${value}"
}
EMBEDDINGS="$(expand_input_path "${EMBEDDINGS}")"
CONTROLLER_CONFIG="$(expand_input_path "${CONTROLLER_CONFIG}")"
POLICY_UTILITIES="$(expand_input_path "${POLICY_UTILITIES}")"
CONTROLLER_INPUTS="$(expand_input_path "${CONTROLLER_INPUTS}")"

read -r -a CONDITION_ARGS <<< "${CONDITIONS}"
read -r -a METHOD_ARGS <<< "${METHODS}"

if [[ "${SKIP_PROMPT_BUILD}" != "1" ]]; then
  REQUIRES_CONTROLLER=0
  for method in "${METHOD_ARGS[@]}"; do
    if [[ "${method}" == "care" || "${method}" == care_* ]]; then
      REQUIRES_CONTROLLER=1
    fi
  done
  if [[ "${REQUIRES_CONTROLLER}" == "1" ]]; then
    if [[ -n "${CONTROLLER_INPUTS}" ]]; then
      if [[ ! -f "${CONTROLLER_INPUTS}" ]]; then
        echo "[rq1-pipeline] controller inputs not found: ${CONTROLLER_INPUTS}" >&2
        exit 2
      fi
    else
      for setting in EMBEDDINGS CONTROLLER_CONFIG POLICY_UTILITIES; do
        value="${!setting}"
        if [[ -z "${value}" || ! -f "${value}" ]]; then
          echo "[rq1-pipeline] FIRM_RQ1_${setting} must point to an existing input file" >&2
          exit 2
        fi
      done
    fi
  fi
fi

echo "[rq1-pipeline] root=${ROOT_DIR}"
echo "[rq1-pipeline] run=${RUN_NAME}"
echo "[rq1-pipeline] dataset=${DATASET_NAME} users=${MAX_USERS} rounds=${MAX_ROUNDS_PER_USER} negatives=${NEGATIVES}"
echo "[rq1-pipeline] conditions=${CONDITIONS}"
echo "[rq1-pipeline] methods=${METHODS}"
echo "[rq1-pipeline] shard=${SHARD_INDEX}/${NUM_SHARDS} strategy=${SHARD_STRATEGY}"

if [[ "${SKIP_LLM}" != "1" && -z "${MODEL_PATH}" ]]; then
  echo "[rq1-pipeline] set FIRM_RQ1_MODEL_PATH or run with FIRM_RQ1_SKIP_LLM=1" >&2
  exit 2
fi

if [[ "${SKIP_PROMPT_BUILD}" != "1" ]]; then
  if [[ "${PREPARE_METADATA}" == "1" || ( "${PREPARE_METADATA}" == "auto" && "${DATASET_NAME}" == "movielens1m" ) ]]; then
    "${PYTHON_BIN}" firm_blackbox_llm/scripts/prepare_movielens_metadata_graph.py \
      --item-map "${ITEM_MAP_PATH}" \
      --features-output "${ITEM_METADATA_PATH}"
  else
    echo "[rq1-pipeline] metadata prep skipped for dataset=${DATASET_NAME}"
  fi

  PROMPT_ARGS=(
    --dataset-name "${DATASET_NAME}" \
    --dataset-path "${DATASET_PATH}" \
    --output "${PROMPTS_PATH}" \
    --seed "${SEED}" \
    --max-users "${MAX_USERS}" \
    --user-sample-mode "${USER_SAMPLE_MODE}" \
    --max-rounds-per-user "${MAX_ROUNDS_PER_USER}" \
    --negatives "${NEGATIVES}" \
    --context-cap "${CONTEXT_CAP}" \
    --recent-window "${RECENT_WINDOW}" \
    --decay-tau "${DECAY_TAU}" \
    --random-noise-prob "${RANDOM_NOISE_PROB}" \
    --transient-burst-length "${TRANSIENT_BURST_LENGTH}" \
    --sustained-shift-change-point "${SUSTAINED_SHIFT_CHANGE_POINT}" \
    --conditions "${CONDITION_ARGS[@]}" \
    --methods "${METHOD_ARGS[@]}"
  )
  if [[ -n "${FIRM_RQ1_LTT_RISK_TOLERANCE:-}" ]]; then
    PROMPT_ARGS+=(--ltt-risk-tolerance "${LTT_RISK_TOLERANCE}")
  fi
  if [[ -n "${FIRM_RQ1_CARE_ALPHA:-}" ]]; then
    PROMPT_ARGS+=(--care-alpha "${CARE_ALPHA}")
  fi
  if [[ -n "${FIRM_RQ1_CARE_DELAY_WINDOW:-}" ]]; then
    PROMPT_ARGS+=(--care-delay-window "${CARE_DELAY_WINDOW}")
  fi
  if [[ -n "${FIRM_RQ1_CARE_RETENTION_GAMMA:-}" ]]; then
    PROMPT_ARGS+=(--care-retention-gamma "${CARE_RETENTION_GAMMA}")
  fi
  if [[ -n "${FIRM_RQ1_CARE_VALIDATION_THRESHOLD:-}" ]]; then
    PROMPT_ARGS+=(--care-validation-threshold "${CARE_VALIDATION_THRESHOLD}")
  fi
  if [[ -n "${EMBEDDINGS}" ]]; then
    PROMPT_ARGS+=(--embeddings "${EMBEDDINGS}")
  fi
  if [[ -n "${CONTROLLER_CONFIG}" ]]; then
    PROMPT_ARGS+=(--controller-config "${CONTROLLER_CONFIG}")
  fi
  if [[ -n "${POLICY_UTILITIES}" ]]; then
    PROMPT_ARGS+=(--policy-utilities "${POLICY_UTILITIES}")
  fi
  if [[ -n "${CONTROLLER_INPUTS}" ]]; then
    PROMPT_ARGS+=(--controller-inputs "${CONTROLLER_INPUTS}")
  fi
  if [[ -n "${SAMPLED_USERS_INPUT}" ]]; then
    PROMPT_ARGS+=(--sampled-users-input "${SAMPLED_USERS_INPUT}")
  fi
  if [[ -n "${SAMPLED_USERS_OUTPUT}" ]]; then
    PROMPT_ARGS+=(--sampled-users-output "${SAMPLED_USERS_OUTPUT}")
  fi
  if [[ -n "${ITEM_METADATA_PATH}" && -f "${ITEM_METADATA_PATH}" ]]; then
    PROMPT_ARGS+=(--item-metadata "${ITEM_METADATA_PATH}")
  else
    echo "[rq1-pipeline] item metadata unavailable; using id/group fallback"
  fi

  "${PYTHON_BIN}" firm_blackbox_llm/scripts/build_rq1_prompts.py "${PROMPT_ARGS[@]}"
else
  echo "[rq1-pipeline] FIRM_RQ1_SKIP_PROMPT_BUILD=1; using existing prompts: ${PROMPTS_PATH}"
fi

"${PYTHON_BIN}" firm_blackbox_llm/scripts/audit_rq1_run.py \
  --prompts "${PROMPTS_PATH}" \
  --rankings "${RANKINGS_PATH}" \
  --summary-csv "${SUMMARY_CSV}" \
  --output "${AUDIT_JSON}"

if [[ "${SKIP_LLM}" == "1" ]]; then
  echo "[rq1-pipeline] FIRM_RQ1_SKIP_LLM=1; prompts only: ${PROMPTS_PATH}"
  echo "[rq1-pipeline] audit=${AUDIT_JSON}"
  exit 0
fi

RANKER_ARGS=(
  --prompts "${PROMPTS_PATH}"
  --output "${RANKINGS_PATH}"
  --model-path "${MODEL_PATH}"
  --model-name "${MODEL_NAME}"
  --num-shards "${NUM_SHARDS}"
  --shard-index "${SHARD_INDEX}"
  --shard-strategy "${SHARD_STRATEGY}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
)
if [[ -n "${LIMIT}" ]]; then
  RANKER_ARGS+=(--limit "${LIMIT}")
fi

"${PYTHON_BIN}" firm_blackbox_llm/scripts/run_local_llm_ranker.py "${RANKER_ARGS[@]}"

"${PYTHON_BIN}" firm_blackbox_llm/scripts/summarize_llm_rankings.py \
  --input "${RANKINGS_PATH}" \
  --output-csv "${SUMMARY_CSV}" \
  --output-json "${SUMMARY_JSON}"

"${PYTHON_BIN}" firm_blackbox_llm/scripts/build_rq1_tables.py \
  --summary-csv "${SUMMARY_CSV}" \
  --main-output "${MAIN_TABLE_CSV}" \
  --condition-output "${CONDITION_TABLE_CSV}"

"${PYTHON_BIN}" firm_blackbox_llm/scripts/audit_rq1_run.py \
  --prompts "${PROMPTS_PATH}" \
  --rankings "${RANKINGS_PATH}" \
  --summary-csv "${SUMMARY_CSV}" \
  --output "${AUDIT_JSON}"

echo "[rq1-pipeline] prompts=${PROMPTS_PATH}"
echo "[rq1-pipeline] rankings=${RANKINGS_PATH}"
echo "[rq1-pipeline] summary_csv=${SUMMARY_CSV}"
echo "[rq1-pipeline] main_table=${MAIN_TABLE_CSV}"
echo "[rq1-pipeline] condition_table=${CONDITION_TABLE_CSV}"
echo "[rq1-pipeline] audit=${AUDIT_JSON}"
