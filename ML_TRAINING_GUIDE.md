# RiverInsight ML training guide

## 1. Environment setup (Windows PowerShell)

Run from the repository root:

```powershell
cd D:\RiverInsight

# Activate your existing virtual environment
.\.venv\Scripts\Activate.ps1

# Install the ML dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements-ml.txt

# Confirm the key packages
python -c "import pandas, sklearn, xgboost, joblib; print('pandas', pandas.__version__); print('scikit-learn', sklearn.__version__); print('xgboost', xgboost.__version__)"
```

If PowerShell blocks activation, use this for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Confirm the merged dataset

```powershell
Test-Path .\data\processed\samples\ey_training_merged.csv
python -c "import pandas as pd; p=r'data\processed\samples\ey_training_merged.csv'; d=pd.read_csv(p); print(d.shape); print(d.columns.tolist()); print(d[['Latitude','Longitude','Sample Date']].head()); print('rows:',len(d)); print('dates:',pd.to_datetime(d['Sample Date'],format='%Y-%m-%d',errors='coerce').notna().sum())"
```

Expected shape: `(9319, 13)`. Expected valid dates: `9319`.

## 3. First training run: scientifically safer baseline

This default run uses coordinates and date-derived features only. It compares all five algorithms on all three targets, using:
- 5-fold GroupKFold by approximate site (coordinates rounded to 3 decimals)
- 5-fold buffered spatial evaluation, excluding training sites within 80 km of each test fold's sites

```powershell
python train_models.py
```

The script is deliberately CPU-conservative (`n_jobs=1`, 200 trees). It fits 15 final models after cross-validation.

## 4. Optional diagnostic feature comparisons

The original challenge PET feature has a documented date-assignment problem. The original Landsat features are raw digital numbers and may have been selected from scenes after the sample date. They are therefore marked diagnostic, not production-ready.

Run PET diagnostic:

```powershell
python train_models.py --feature-sets core,legacy_pet
```

Run original Landsat diagnostic (only the 8,234 complete rows):

```powershell
python train_models.py --feature-sets core,legacy_landsat
```

Run all legacy comparisons:

```powershell
python train_models.py --feature-sets core,legacy_pet,legacy_landsat,legacy_all
```

The all-feature diagnostic run is substantially slower. Do it only after the core baseline completes successfully.

## 5. Output files

Created under `reports\metrics\baseline\`:

- `cv_summary.csv`: pooled out-of-fold MAE, RMSE and R² by target/model/protocol
- `cv_fold_metrics.csv`: fold-level scores, sample counts, site counts and buffered-site exclusions
- `oof_predictions.csv`: one held-out prediction per evaluated row
- `spatial_fold_assignments.csv`: GroupKFold fold assignment for each source row
- `drp_actual_gt_20_metrics.csv`: secondary DRP metrics for actual values greater than 20
- `feature_importance.csv`: tree feature importances and Ridge coefficients
- `final_model_manifest.csv`: saved model paths and training counts
- `run_metadata.json`: versions, settings and limitations

Final models are stored under `models\baseline\`.

## 6. How to read the metrics

- MAE: average absolute error in the target's reported units (units are not verified in the challenge documentation).
- RMSE: gives larger errors more weight.
- R²: variance explained; can be negative on held-out sites.
- Pooled OOF metrics: computed from all held-out predictions combined; use these as the main comparison.
- Mean fold R²: supplementary; fold sizes and target distributions may differ.
- Buffered evaluation: a stricter extrapolation test. Inspect `cv_fold_metrics.csv` and ensure each fold has enough training sites.
- DRP >20: a secondary diagnostic only. It does not solve the censored/reporting-limit issue.

Do not claim the highest score as a final model without checking fold variability, residuals, feature validity and spatial distance. Do not remove IQR outliers automatically.

## 7. Important scientific limitations

1. The 162 sites are approximate groups made by rounding coordinates to 3 decimals, not confirmed station IDs.
2. GroupKFold prevents the same approximate site appearing in train and test, but does not guarantee a large distance between sites.
3. The 80 km buffered evaluation removes training sites near test sites. It is a sensitivity analysis, not a perfect reproduction of the official validation geometry.
4. Original EY `pet` is not a valid monthly PET series according to the project audit. Do not use it as a primary feature.
5. Original Landsat columns are raw DNs and may include future scenes. Do not use them as primary features. Recomputed, date-safe, reflectance-based satellite features should be tested separately after extraction validation.
6. DRP values at 10 and 20 appear to follow changing reporting limits. Keep all rows for the primary score, and report the >20 secondary analysis separately.
7. Target units, measurement methods and detection limits remain unverified. Report target units as “source-reported units” until confirmed.

## 8. Suggested next experiments

After the core baseline:
1. Recompute TerraClimate using correct calendar-month matching.
2. Recompute Landsat using only scenes on/before the sample date and sensor-aware band mapping.
3. Add those corrected features as a new, separately named feature set.
4. Compare with the same spatial folds and report the incremental value of each feature source.
5. Consider a DRP censored-data strategy only after source reporting-limit semantics are confirmed.
