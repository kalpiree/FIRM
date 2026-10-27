# FIRM Black-Box LLM Recommendation Experiments

This repository provides the FIRM black-box LLM recommendation workflow. It includes the data preparation scripts, prompt construction, local LLM ranking, metric aggregation, shift analysis, validation summaries, sensitivity runs, component ablations, and overhead profiling.


## Layout

```text
FIRM/
  scripts/                 Dataset download and FIRM input helpers
  preprocessing/           Chronological split utilities from the FIRM pipeline
  framework/               Calibration and aggregation runner

firm_blackbox_llm/
  configs/                 Run presets
  data/                    Local raw and processed data directories
  models/                  Local model checkpoint directory
  outputs/                 Generated prompts, rankings, tables, and audits
  scripts/                 Experiment, summarization, and table scripts
```

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install PyTorch for your CUDA or CPU environment before running the local LLM ranker. The rest of the preprocessing and table scripts only need the packages in `requirements.txt`.

## Data

Download the raw FIRM datasets:

```bash
python FIRM/scripts/download_datasets.py --dest FIRM/datasets
```

Prepare Amazon-Books from Amazon Reviews 2023:

```bash
python firm_blackbox_llm/scripts/prepare_amazon_books.py
```

Create the 5-core datasets used by the black-box LLM experiments:

```bash
python firm_blackbox_llm/scripts/materialize_kcore_datasets.py --core 5
```

Build MovieLens metadata for item labels and structural support:

```bash
python firm_blackbox_llm/scripts/prepare_movielens_metadata_graph.py
```

Generate the dataset statistics table after preprocessing:

```bash
python firm_blackbox_llm/scripts/build_dataset_statistics_table.py \
  --metadata-stats firm_blackbox_llm/outputs/movielens1m_metadata_stats.json
```

## Controller inputs

The `care` method runs the FIRM controller. Its fixed inputs are selected before testing:

```bash
export FIRM_RQ1_EMBEDDINGS=/path/to/embeddings.json
export FIRM_RQ1_CONTROLLER_CONFIG=/path/to/controller_config.json
export FIRM_RQ1_POLICY_UTILITIES=/path/to/policy_utilities.json
```

The embeddings JSON contains `embeddings` mapping item IDs to Poincaré coordinates, positive `curvature` and `sigma`, and `provenance` with `split: "initialization"` and a description. The configuration contains `policies` (lower thresholds), `lambda_h`, `theta`, `alpha`, `gamma_r`, `gamma_v`, `m_v`, `xi`, `epsilon`, and optional `eta_max`.

The utilities JSON contains `utilities` mapping each lower threshold to its cached validation recommendation utility; `provenance` with `split: "validation"` and a description; and `calibration` containing the complete normalized `controller_config`, `embeddings_sha256`, and `variant` (default `full`). Input hashes and calibration settings must match the run. An explicitly supplied CLI risk or validation parameter overrides the configuration and is checked against that calibration.

For multiple ablations, set `FIRM_RQ1_CONTROLLER_INPUTS` to a JSON mapping method names to `embeddings`, `controller_config`, and `policy_utilities` paths. Paths supplied inside that file are relative to its directory. Each ablation uses utilities calibrated for its own variant: `cosine`, `no_retention`, `binary_weight`, `no_delayed_validation`, `no_anytime`, or `no_utility`. The no-delayed-validation variant selects its weighting policy by cached utility without a risk gate.

Paths support `{dataset}`, `{seed}`, and `{variant}` templates. Global `FIRM_EMBEDDINGS`, `FIRM_CONTROLLER_CONFIG`, `FIRM_POLICY_UTILITIES`, and `FIRM_CONTROLLER_INPUTS` provide defaults across experiment launchers. `FIRM_CONTROLLER_INPUT_ROOT` can provide a directory containing `<dataset>/seed<seed>/<variant>/` input files. RQ4 sets `variant` to the active sweep name.

Each condition maintains one controller per method across all users. Initialization history is loaded first, validation feedback warms up the monitor, and each test recommendation uses the state before its feedback batch. The prompt output has `.controller.jsonl`, `.admissions.jsonl`, and `.admission_summary.json` sidecars. Evaluation labels remain outside controller decisions and model prompts. Test admission mass counts each incoming event once.

## Run All Paper Experiments

Create a local environment file from the example and set the model and controller input paths:

```bash
cp firm_blackbox_llm/configs/firm_paper.env.example .env.paper
```

Then run:

```bash
set -a
source .env.paper
set +a
bash firm_blackbox_llm/scripts/run_all_experiments.sh
```

The all-experiments launcher covers the main utility/control comparison, admission-risk summaries, MovieLens generator generalization, transient-vs-sustained shift analysis, delayed-validation quality, hyperparameter sensitivity, component ablations, and runtime profiling. It writes generated outputs under `firm_blackbox_llm/outputs/`, which is ignored by Git.

## Prompt-Only Check

This command checks the prompt construction, condition generation, method contexts, and audit path without loading an LLM:

```bash
FIRM_RQ1_RUN_NAME=rq1_prompt_check \
FIRM_RQ1_MAX_USERS=2 \
FIRM_RQ1_MAX_ROUNDS_PER_USER=2 \
FIRM_RQ1_NEGATIVES=19 \
FIRM_RQ1_SKIP_LLM=1 \
bash firm_blackbox_llm/scripts/run_rq1_pipeline.sh
```

The prompts and audit are written under `firm_blackbox_llm/outputs/`.

## Run RQ1

Set the local model path and run the pipeline:

```bash
FIRM_RQ1_RUN_NAME=rq1_movielens_qwen \
FIRM_RQ1_DATASET_NAME=movielens1m \
FIRM_RQ1_DATASET_PATH=firm_blackbox_llm/data/kcore5/movielens1m.csv \
FIRM_RQ1_ITEM_MAP_PATH=firm_blackbox_llm/data/kcore5/movielens1m_item_map.csv \
FIRM_RQ1_MODEL_PATH=/path/to/qwen25_7b_instruct \
FIRM_RQ1_MODEL_NAME=qwen25_7b_instruct \
FIRM_RQ1_MAX_USERS=500 \
FIRM_RQ1_MAX_ROUNDS_PER_USER=0 \
FIRM_RQ1_NEGATIVES=99 \
FIRM_RQ1_RANDOM_NOISE_PROB=0.05 \
bash firm_blackbox_llm/scripts/run_rq1_pipeline.sh
```

For sharded runs, use the same `FIRM_RQ1_RUN_NAME`, set `FIRM_RQ1_NUM_SHARDS`, and run one process for each `FIRM_RQ1_SHARD_INDEX`. Then merge and finalize:

```bash
python firm_blackbox_llm/scripts/finalize_ranked_run.py \
  --run-name rq1_movielens_qwen
```

## Run Individual Experiment Groups

RQ2 transient suppression and sustained-shift adaptation:

```bash
bash firm_blackbox_llm/scripts/run_rq2_pipeline.sh
```

RQ3 validation summaries:

```bash
bash firm_blackbox_llm/scripts/run_rq3_pipeline.sh
```

RQ4 sensitivity and component runs:

```bash
bash firm_blackbox_llm/scripts/run_rq4_matrix.sh
```

RQ5 component ablation and runtime overhead:

```bash
bash firm_blackbox_llm/scripts/run_rq5_pipeline.sh
```

Build an ablation table from a completed run:

```bash
python firm_blackbox_llm/scripts/build_rq4_ablation_table.py \
  --run-name rq4_500_movielens1m_qwen05_50neg_ablation
```

## Outputs

Generated files are kept out of Git. The main output locations are:

```text
firm_blackbox_llm/outputs/prompts/
firm_blackbox_llm/outputs/llm_rankings/
firm_blackbox_llm/outputs/tables/
firm_blackbox_llm/outputs/manifests/
FIRM/datasets/
FIRM/output/
FIRM/outputs/
```

If a table or figure is needed for the paper, regenerate it from the prompt and ranking outputs rather than committing the table file.

## Tests

```bash
python -m unittest discover -s tests -v
```
