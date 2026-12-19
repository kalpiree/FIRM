# FIRM

FIRM controls how much each interaction influences future LLM recommendations. It uses later feedback from the same user to distinguish lasting preferences from passing interests.

## Installation

Use Python 3.10 or later. For local inference, install [PyTorch](https://pytorch.org/get-started/locally/) in the virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Models and datasets

The experiments use Qwen2.5-7B-Instruct on MovieLens-1M, Amazon-Books and Steam. The MovieLens comparison also uses Mistral-7B-Instruct-v0.3 and Llama-3.1-8B-Instruct.

Place the [MovieLens and Steam interaction files](https://github.com/kalpiree/SURE_iclr/tree/4fef0f67bfec1d04443fe89d9aed9f18eb7f122d/datasets) in `FIRM/datasets/`. Prepare Amazon-Books from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/).

```bash
python firm_blackbox_llm/scripts/prepare_amazon_books.py
python firm_blackbox_llm/scripts/materialize_kcore_datasets.py --core 20 \
  --output-dir firm_blackbox_llm/data/kcore20 \
  --stats-output firm_blackbox_llm/outputs/kcore20_dataset_stats.json
```

Match MovieLens titles and genres using the original movie IDs. Save the metadata in `firm_blackbox_llm/data/metadata/movielens1m_item_features.json` with the processed item IDs as keys.

## Quick start

Run the controller and pipeline tests without downloading datasets or model checkpoints.

```bash
python -m unittest discover -s tests
```

For MovieLens, set the model and [controller input](firm_blackbox_llm/controller_inputs.py) paths in a local copy of [rq1_fast.env.example](firm_blackbox_llm/configs/rq1_fast.env.example). Save it as `.env.rq1`. The controller uses fixed item embeddings, a policy configuration and the validation utility of each candidate policy.

```bash
set -a
source .env.rq1
set +a

FIRM_RQ1_DATASET_PATH=firm_blackbox_llm/data/kcore20/movielens1m.csv \
FIRM_RQ1_PREPARE_METADATA=0 \
FIRM_RQ1_METHODS=care \
FIRM_RQ1_NEGATIVES=99 \
bash firm_blackbox_llm/scripts/run_rq1_pipeline.sh
```

The run scripts use `care` as the method key for FIRM. Set `FIRM_RQ1_SKIP_LLM=1` to inspect the prompts without loading the model.

## Scripts

| Task | Script |
| --- | --- |
| Recommendation and admission risk | [run_rq1_pipeline.sh](firm_blackbox_llm/scripts/run_rq1_pipeline.sh) |
| Transient feedback and sustained shifts | [run_rq2_pipeline.sh](firm_blackbox_llm/scripts/run_rq2_pipeline.sh) |
| Delayed structural validation | [run_rq3_pipeline.sh](firm_blackbox_llm/scripts/run_rq3_pipeline.sh) |
| Hyperparameter sensitivity | [run_rq4_matrix.sh](firm_blackbox_llm/scripts/run_rq4_matrix.sh) |
| Component ablations and runtime | [run_rq5_pipeline.sh](firm_blackbox_llm/scripts/run_rq5_pipeline.sh) |

For all five experiments, see [firm_paper.env.example](firm_blackbox_llm/configs/firm_paper.env.example) and [run_all_experiments.sh](firm_blackbox_llm/scripts/run_all_experiments.sh).
