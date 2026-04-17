````markdown
# SVG Scaling Project

This repository contains the code used for **Part 1 (Data Collection and Preprocessing)** and **Part 2 (Transformer Scaling Study)** of the CS-GY 6923 optional project on scaling laws for decoder-only Transformers trained on SVG data. It also includes the analysis artifacts used in the report for **Part 5 (Design Decisions and Analysis)**.

The goal of the project is to study whether SVG code, despite being non-natural-language data, exhibits predictable scaling behavior as Transformer model size increases.

## Scope of This Submission

Implemented in this repository:

- Part 1: data download, cleaning, XML validation, render validation, tokenization, dataset finalization, and dataset statistics
- Part 2: Tiny-model learning rate sweep, fixed-condition scaling study across five model sizes, power-law fitting, and result plotting
- Part 5 support: analysis artifacts used in the report

Not implemented in this submission:

- Part 3: µP scaling and extrapolation
- Part 4: sample generation and evaluation

## Repository Structure

```text
svg-scaling-project/
├── configs/                  # configuration files
├── scripts/                  # preprocessing, training, evaluation, and plotting scripts
├── data/                     # data artifacts (large subfolders omitted from GitHub)
├── outputs/                  # result artifacts (large checkpoint folders omitted from GitHub)
├── requirements.txt
├── rerun_pipeline.sh
└── README.md
````

## Notes on Omitted Data and Outputs

To keep the repository lightweight, some large generated artifacts are not included in GitHub. These omitted files mainly come from `data/` and `outputs/checkpoints/`, including raw/intermediate datasets, packed binary files, the large tokenizer corpus file, and saved model checkpoints. The repository contains the full code, configuration files, and result summaries needed to reproduce the main preprocessing and scaling experiments.

## Main Scripts

### Part 1: Data preprocessing

* `scripts/download_data.py`  
  Downloads SVG datasets and writes the raw train/validation/test JSONL files to `data/raw/`.

* `scripts/clean_svg.py`  
  Cleans and normalizes SVG code by removing comments, metadata-like tags, XML declarations, and unnecessary whitespace, while also rounding numeric values and filtering invalid examples from the raw dataset splits.

* `scripts/validate_svg.py`  
  Performs XML parsing checks and render validation on the cleaned data, and exports rendered SVG examples at different complexity levels.

* `scripts/train_tokenizer.py`  
  Trains a BPE tokenizer on the cleaned SVG corpus.

* `scripts/finalize_dataset.py`  
  Applies the final token-length threshold and writes the finalized train/validation/test JSONL files to `data/final/`.

* `scripts/prepare_tokens.py`  
  Converts the finalized train/validation/test datasets into packed binary token files for model training.

* `scripts/dataset_stats.py`  
  Computes train/validation/test dataset statistics and saves summary files and plots, including token counts and sequence length histograms.

### Part 2: Model training and scaling study

* `scripts/model.py`
  Defines the decoder-only Transformer architecture.

* `scripts/train.py`
  Trains a single decoder-only Transformer run and saves `summary.json` plus a checkpoint.

* `scripts/lr_sweep.py`
  Runs a learning-rate sweep on the Tiny model by repeatedly calling `train.py` with different learning rates.

* `scripts/model_configs.py`
  Stores the model configurations used in the scaling study.

* `scripts/run_scaling_study.py`
  Runs the five-model scaling study using the selected learning rate.

* `scripts/fit_scaling_law.py`
  Fits the power law
  `L = a * N^{-alpha} + c`
  to the observed scaling results.

* `scripts/plot_results.py`
  Generates the plots used in the report, including training/validation curves and scaling-law figures.

## Setup

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## End-to-End Pipeline

You can either run the scripts step by step, or use your shell pipeline wrapper if desired.

### Step 1: Download data

```bash
python scripts/download_data.py
```

### Step 2: Clean SVG files

```bash
python scripts/clean_svg.py
```

### Step 3: Validate SVGs and export rendered examples

```bash
python scripts/validate_svg.py
```

### Step 4: Train the tokenizer

```bash
python scripts/train_tokenizer.py
```

### Step 5: Finalize the dataset with token-length filtering

```bash
python scripts/finalize_dataset.py
```

### Step 6: Prepare packed token files

```bash
python scripts/prepare_tokens.py
```

### Step 7: Compute dataset statistics

```bash
python scripts/dataset_stats.py
```

## Running Part 2 Experiments

### Tiny-model learning rate sweep

```bash
python scripts/lr_sweep.py
```

This writes sweep outputs to:

```text
outputs/checkpoints/lr_sweep_tiny/
```

### Full scaling study

```bash
python scripts/run_scaling_study.py
```

This writes per-model outputs to:

```text
outputs/checkpoints/scaling_study/
```

### Fit the power law

```bash
python scripts/fit_scaling_law.py
```

### Plot final results

```bash
python scripts/plot_results.py
```

Generated figures are written to:

```text
outputs/plots/
```

## Important Output Files

The report uses the following main result files:

* `outputs/plots/sequence_length_histogram.png`
* `outputs/plots/training_loss_curves.png`
* `outputs/plots/validation_loss_curves.png`
* `outputs/plots/scaling_law_fit.png`
* `outputs/stats/dataset_stats.json`
* `outputs/reports/part1_raw_counts.txt`
* `outputs/reports/part1_cleaned_counts.txt`
* `data/final/finalization_summary.json`
* `data/rendered_examples`


```
```
