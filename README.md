# Genetic Variant Pathogenicity Classification

This repository contains a reproducible weighted Optuna pipeline for binary genetic variant classification.

Target labels:

- `1`: pathogenic
- `0`: benign

Each dataset is handled independently:

- `MASTER`
- `KANSER`
- `PAH`
- `CFTR`

The datasets are never merged, and `Variant_ID` is excluded from model features.

## Repository Layout

```text
.
├── config.yaml                         # default pipeline config
├── configs/
│   └── weighted_optuna.yaml            # named weighted Optuna config
├── data/
│   └── raw/                            # input CSV files
├── outputs/
│   └── weighted_optuna/                # saved splits, studies, models, reports, plots
├── src/                                # pipeline source code
├── requirements.txt
└── README.md
```

## Installation

Use Python 3.9+ on CPU.

```bash
python3 -m pip install -r requirements.txt
```

The current local virtual environment is `.venv/`.

## Data

Place the input CSV files here:

```text
data/raw/
```

Expected files:

```text
data/raw/master_variants.csv
data/raw/cancer_variants.csv
data/raw/pah_variants.csv
data/raw/cftr_variants.csv
```

## Pipeline

The weighted Optuna pipeline uses:

- CatBoost, LightGBM, and XGBoost
- 100 Optuna trials per dataset/model
- fixed seed `42`
- target-prior weighted Optuna objective
- target-prior weighted threshold tuning
- target-prior sample weights during final model fitting
- a soft-voting ensemble after the three base models are available

Run the full pipeline:

```bash
python3 -m src.run_pipeline --config config.yaml
```

Equivalent named config:

```bash
python3 -m src.run_pipeline --config configs/weighted_optuna.yaml
```

Run quick debug mode:

```bash
python3 -m src.run_pipeline --config config.yaml --quick
```

Generate plots from saved reports:

```bash
python3 -m src.plot_weighted_results --output-root outputs/weighted_optuna
```

## Outputs

Main output root:

```text
outputs/weighted_optuna/
```

Important reports:

```text
outputs/weighted_optuna/reports/audit_summary.csv
outputs/weighted_optuna/reports/cv_results_all.csv
outputs/weighted_optuna/reports/stress_test_results_all.csv
outputs/weighted_optuna/reports/per_run_results_all.csv
outputs/weighted_optuna/reports/aggregate_results_all.csv
outputs/weighted_optuna/reports/final_model_selection.csv
outputs/weighted_optuna/reports/weighted_optuna_pipeline.log
```

Saved artifacts:

```text
outputs/weighted_optuna/splits/
outputs/weighted_optuna/optuna_studies/
outputs/weighted_optuna/models/
outputs/weighted_optuna/predictions/
outputs/weighted_optuna/plots/
```

## Current Results

Selected model per dataset from `outputs/weighted_optuna/reports/final_model_selection.csv`:

| Dataset | Selected Model | F1 | MCC |
|---|---|---:|---:|
| MASTER | CatBoost | 0.7175 | 0.4893 |
| KANSER | CatBoost | 0.8242 | 0.6802 |
| PAH | Ensemble | 0.7500 | 0.0000 |
| CFTR | CatBoost | 0.7895 | 0.5517 |

## Rules

1. Keep datasets independent.
2. Exclude `Variant_ID` from predictive features.
3. Use `Label` as the target.
4. Create/load frozen stress-test splits before tuning.
5. Tune hyperparameters and thresholds on development data only.
6. Use the stress-test split only for final evaluation.
7. Save predictions, thresholds, trained models, preprocessors, and reports.

## Notes

`PAH` and `CFTR` have very few benign development samples after the frozen stress-test split, so their estimates are fragile and should be interpreted carefully.
