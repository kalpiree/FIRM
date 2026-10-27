#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

DATASET="sasrec"
SUBDATASET="bookcrossing"
ALPHAS="0.1"
ETAS="0.5"
GAMMA="2.0"
FREEZE="--freeze_inference"
OUTPUT_DIR="outputs"
MAX_PRED_SET_SIZE="51"
BASE_UTILS="recall=1.0"
echo python framework/main_.py --dataset "$DATASET" --subdataset "$SUBDATASET" --alphas $ALPHAS --etas $ETAS --gamma $GAMMA $FREEZE --output_dir "$OUTPUT_DIR" --max_pred_set_size "$MAX_PRED_SET_SIZE" --base_utilities "$BASE_UTILS"
time python framework/main_.py \
    --dataset "$DATASET" \
    --subdataset "$SUBDATASET" \
    --alphas $ALPHAS \
    --etas $ETAS \
    --gamma $GAMMA \
    $FREEZE \
    --output_dir "$OUTPUT_DIR" \
    --max_pred_set_size "$MAX_PRED_SET_SIZE" \
    --base_utilities "$BASE_UTILS"
