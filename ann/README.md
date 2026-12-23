# RiverInsight ANN experiment

This folder adds an **Artificial Neural Network (ANN) baseline** without changing
`train_models.py` or the existing model results.

## What it runs

- `MLPRegressor` with two hidden layers: 32 and 16 neurons.
- ReLU activation and Adam optimizer.
- Separate model for each target: Total Alkalinity (TA), Electrical Conductance (EC),
  and Dissolved Reactive Phosphorus (DRP).
- Core features only: latitude, longitude, year, and cyclic month/day-of-year.
- `GroupKFold(5)` by approximate site (coordinates rounded to 3 decimals), with an
  80 km geographic buffer by default.
- Input and target scaling are fitted **inside each training fold** to avoid leakage.

The network is deliberately small for CPU-only training on a laptop with 8 GB RAM.
This is an exploratory ANN baseline, not a claim that a neural network should outperform
the tree models. Spatial generalization may remain difficult.

## Folder layout

```text
RiverInsight/
├── ann/
│   ├── train_ann.py
│   ├── README.md
│   └── run_ann.ps1
├── reports/
│   └── metrics/
│       └── ann/
└── models/
    └── ann/
```

## Install

Run from the RiverInsight project root in PowerShell with `.venv` activated:

```powershell
python -m pip install -r ann/requirements-ann.txt
```

This only needs NumPy, pandas, scikit-learn, and joblib. If these are already installed
in the existing environment, no additional packages should be needed.

## First: dry run

```powershell
python ann/train_ann.py --dry-run
```

It checks the merged dataset, dates, features, and fold sizes without training.

## Train and evaluate

```powershell
python ann/train_ann.py
```

Default protocol is five site-grouped folds and an 80 km buffer. For a quick smoke test:

```powershell
python ann/train_ann.py --folds 5 --buffer-km 80 --max-iter 100
```

For a final run, use the default 500 iterations. Runtime depends on CPU load and convergence.

To run ordinary GroupKFold without a buffer (less strict, not the headline spatial result):

```powershell
python ann/train_ann.py --buffer-km 0
```

To additionally fit and save one final model per target after CV:

```powershell
python ann/train_ann.py --save-models
```

## Outputs

Aggregate reports are written to `reports/metrics/ann/`:

- `ann_cv_summary.csv` — mean and standard deviation of fold scores.
- `ann_fold_metrics.csv` — one row per target and fold.
- `ann_pooled_oof_metrics.csv` — pooled out-of-fold metrics.
- `ann_run_metadata.json` — architecture and validation settings.

`ann_oof_predictions.csv` contains row-level predictions and is intentionally ignored by
Git because EY data redistribution terms are unclear. Final fitted models are saved under
`models/ann/` and should also remain local.

## Reading results

Compare ANN against existing models only when the validation protocol, target rows, and
features are the same. Do not compare a mean-fold R² directly with pooled OOF R².
Negative R² means the predictions are worse than predicting the test-fold mean.
A non-convergence warning (iterations equal to `--max-iter`) means the optimiser hit its
iteration cap; it is not proof of a good fit. Do not tune repeatedly on the final
validation results.

## Date parsing note

The EY CSV contains dates such as `13-01-2011` (DD-MM-YYYY). The script accepts that
format and the merged file's `YYYY-MM-DD` format. It intentionally does not use
`dayfirst=True` because ambiguous dates can be silently misinterpreted.
