#!/usr/bin/env python3
"""
RiverInsight baseline ML pipeline.

- Fits one regression model per target.
- Compares Ridge, Random Forest, Extra Trees, HistGradientBoosting and XGBoost.
- Uses 5-fold GroupKFold by approximate site (rounded coordinates).
- Also evaluates an 80 km buffered spatial holdout derived from the same folds.
- Keeps questionable original EY PET/Landsat features in explicitly diagnostic
  feature sets; the default run uses only coordinates and date-derived features.

Run from the RiverInsight repository root:
    python train_models.py
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGETS = [
    "Total Alkalinity",
    "Electrical Conductance",
    "Dissolved Reactive Phosphorus",
]
LANDSAT_COLUMNS = ["nir", "green", "swir16", "swir22", "NDMI", "MNDWI"]
CORE_FEATURES = ["Latitude", "Longitude", "year", "month_sin", "month_cos",
                 "doy_sin", "doy_cos"]
FEATURE_SETS = {
    "core": CORE_FEATURES,
    # The original EY PET column has a documented date-assignment problem.
    "legacy_pet": CORE_FEATURES + ["pet"],
    # The original Landsat values are raw DNs and may use scenes after sample date.
    "legacy_landsat": CORE_FEATURES + LANDSAT_COLUMNS,
    "legacy_all": CORE_FEATURES + ["pet"] + LANDSAT_COLUMNS,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and spatially evaluate RiverInsight regressors.")
    p.add_argument("--data", default="data/processed/samples/ey_training_merged.csv",
                   help="Merged EY training CSV.")
    p.add_argument("--output", default="reports/metrics/baseline",
                   help="Directory for metrics, OOF predictions and metadata.")
    p.add_argument("--models-dir", default="models/baseline",
                   help="Directory for final fitted model artifacts.")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--buffer-km", type=float, default=80.0,
                   help="Exclude training sites within this distance of a test site in buffered evaluation.")
    p.add_argument("--site-round-decimals", type=int, default=3)
    p.add_argument("--feature-sets", default="core",
                   help="Comma-separated: core,legacy_pet,legacy_landsat,legacy_all. Default: core.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=1,
                   help="Keep at 1 on an 8 GB RAM laptop.")
    p.add_argument("--trees", type=int, default=200,
                   help="Number of trees for Random Forest / Extra Trees.")
    p.add_argument("--min-train-groups", type=int, default=20,
                   help="Skip a buffered fold if fewer than this many training sites remain.")
    p.add_argument("--skip-buffered", action="store_true",
                   help="Run GroupKFold only; buffered spatial CV is recommended.")
    p.add_argument("--skip-final-fit", action="store_true",
                   help="Do not fit/save final models on all eligible rows.")
    return p.parse_args()


def parse_dates(raw: pd.Series) -> pd.Series:
    s = raw.astype("string").str.strip()
    # The merged dataset is expected to be ISO yyyy-mm-dd. The second explicit
    # format supports untouched challenge-source dd-mm-yyyy files safely.
    dt = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    remaining = dt.isna() & s.notna()
    if remaining.any():
        dt.loc[remaining] = pd.to_datetime(s.loc[remaining], format="%d-%m-%Y", errors="coerce")
    return dt


def load_dataset(path: Path, site_decimals: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Run prepare_ey_dataset.py first or pass --data with the correct path."
        )
    df = pd.read_csv(path)
    required = ["Latitude", "Longitude", "Sample Date", *TARGETS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    df = df.copy()
    df["_source_row"] = np.arange(len(df), dtype=int)
    df["Sample Date"] = parse_dates(df["Sample Date"])
    bad_dates = int(df["Sample Date"].isna().sum())
    if bad_dates:
        examples = df.loc[df["Sample Date"].isna(), "_source_row"].head(10).tolist()
        raise ValueError(f"{bad_dates} invalid dates. Source row examples (0-based): {examples}")

    for c in ["Latitude", "Longitude", *TARGETS]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad_xy = df[["Latitude", "Longitude"]].isna().any(axis=1)
    if bad_xy.any():
        raise ValueError(f"{int(bad_xy.sum())} rows have invalid coordinates.")

    # Date-derived features: cyclical month and day-of-year preserve seasonality.
    df["year"] = df["Sample Date"].dt.year.astype(float)
    month = df["Sample Date"].dt.month.astype(float)
    doy = df["Sample Date"].dt.dayofyear.astype(float)
    df["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12.0)
    df["doy_sin"] = np.sin(2 * np.pi * (doy - 1) / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * (doy - 1) / 365.25)

    # Approximate site key, consistent with the user's EDA grouping.
    df["_site_id"] = (
        df["Latitude"].round(site_decimals).map(lambda x: f"{x:.{site_decimals}f}")
        + "_"
        + df["Longitude"].round(site_decimals).map(lambda x: f"{x:.{site_decimals}f}")
    )
    return df


def make_models(seed: int, n_jobs: int, trees: int) -> dict[str, Any]:
    models: dict[str, Any] = {
        "Ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=trees, min_samples_leaf=2, max_features=1.0,
                random_state=seed, n_jobs=n_jobs,
            )),
        ]),
        "ExtraTrees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesRegressor(
                n_estimators=trees, min_samples_leaf=2, max_features=1.0,
                random_state=seed, n_jobs=n_jobs,
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
                l2_regularization=1.0, early_stopping=True,
                random_state=seed,
            )),
        ]),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBRegressor(
                n_estimators=300, max_depth=3, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                objective="reg:squarederror", eval_metric="rmse",
                tree_method="hist", n_jobs=n_jobs, random_state=seed,
            )),
        ])
    except ImportError:
        raise ImportError(
            "XGBoost is required because you selected all five algorithms. "
            "Install it with: python -m pip install xgboost"
        )
    return models


def haversine_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distances between Nx2 and Mx2 [lat, lon] arrays."""
    earth_radius_km = 6371.0088
    a_rad = np.radians(a)
    b_rad = np.radians(b)
    lat1 = a_rad[:, 0][:, None]
    lon1 = a_rad[:, 1][:, None]
    lat2 = b_rad[:, 0][None, :]
    lon2 = b_rad[:, 1][None, :]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * earth_radius_km * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def build_folds(df: pd.DataFrame, n_splits: int, buffer_km: float,
                min_train_groups: int, skip_buffered: bool) -> tuple[list[dict], list[dict]]:
    groups = df["_site_id"].to_numpy()
    unique_groups = np.unique(groups)
    if len(unique_groups) < n_splits:
        raise ValueError(f"Only {len(unique_groups)} sites; cannot create {n_splits} folds.")

    coords_by_group = df.groupby("_site_id")[["Latitude", "Longitude"]].mean()
    splitter = GroupKFold(n_splits=n_splits)
    grouped, buffered = [], []
    for fold_no, (train_idx, test_idx) in enumerate(splitter.split(df, groups=groups), start=1):
        grouped.append({
            "fold": fold_no, "train_idx": train_idx, "test_idx": test_idx,
            "excluded_groups": 0, "train_groups": len(np.unique(groups[train_idx])),
            "test_groups": len(np.unique(groups[test_idx])),
        })
        if skip_buffered:
            continue

        train_groups = np.unique(groups[train_idx])
        test_groups = np.unique(groups[test_idx])
        train_xy = coords_by_group.loc[train_groups].to_numpy()
        test_xy = coords_by_group.loc[test_groups].to_numpy()
        distances = haversine_km(train_xy, test_xy)
        nearest_test_km = distances.min(axis=1)
        keep_groups = train_groups[nearest_test_km >= buffer_km]
        keep_mask = np.isin(groups[train_idx], keep_groups)
        buffered_train_idx = train_idx[keep_mask]
        n_train_groups = len(keep_groups)
        buffered.append({
            "fold": fold_no, "train_idx": buffered_train_idx, "test_idx": test_idx,
            "excluded_groups": int(len(train_groups) - n_train_groups),
            "train_groups": int(n_train_groups), "test_groups": len(test_groups),
            "skip": n_train_groups < min_train_groups,
        })
    return grouped, buffered


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan"),
    }


def feature_importance_row(model_name: str, target: str, feature_set: str,
                           fitted: Pipeline, features: list[str]) -> list[dict]:
    estimator = fitted.named_steps["model"]
    rows = []
    if hasattr(estimator, "feature_importances_"):
        vals = estimator.feature_importances_
        kind = "feature_importance"
    elif hasattr(estimator, "coef_"):
        vals = np.ravel(estimator.coef_)
        kind = "ridge_coefficient"
    else:
        return rows
    for feature, value in zip(features, vals):
        rows.append({
            "model": model_name, "target": target, "feature_set": feature_set,
            "feature": feature, "importance_type": kind, "value": float(value),
        })
    return rows


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output)
    models_dir = Path(args.models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    selected_sets = [x.strip() for x in args.feature_sets.split(",") if x.strip()]
    unknown = sorted(set(selected_sets) - set(FEATURE_SETS))
    if unknown:
        raise ValueError(f"Unknown feature sets: {unknown}. Choose from {list(FEATURE_SETS)}")

    df = load_dataset(Path(args.data), args.site_round_decimals)
    site_count = df["_site_id"].nunique()
    print(f"Loaded {len(df):,} rows; {site_count} approximate sites; invalid dates: 0")
    print(f"Feature sets: {selected_sets}")
    print("Building models...")
    model_templates = make_models(args.seed, args.n_jobs, args.trees)
    grouped_folds, buffered_folds = build_folds(
        df, args.folds, args.buffer_km, args.min_train_groups, args.skip_buffered
    )

    # Save a transparent site/fold map independent of model.
    fold_map = []
    for f in grouped_folds:
        for idx in f["test_idx"]:
            fold_map.append({
                "source_row": int(df.iloc[idx]["_source_row"]),
                "site_id": df.iloc[idx]["_site_id"],
                "groupkfold_test_fold": f["fold"],
            })
    pd.DataFrame(fold_map).to_csv(output_dir / "spatial_fold_assignments.csv", index=False)

    fold_rows, prediction_rows, importance_rows, summary_rows = [], [], [], []
    protocols = [("groupkfold", grouped_folds)]
    if not args.skip_buffered:
        protocols.append((f"buffered_{args.buffer_km:g}km", buffered_folds))

    for feature_set in selected_sets:
        features = FEATURE_SETS[feature_set]
        missing_features = [c for c in features if c not in df.columns]
        if missing_features:
            raise ValueError(
                f"Feature set '{feature_set}' needs missing columns: {missing_features}. "
                "Use --feature-sets core or provide the required source columns."
            )

        eligible = df.copy()
        if "legacy_landsat" in feature_set or feature_set == "legacy_all":
            eligible = eligible.dropna(subset=LANDSAT_COLUMNS).copy()
        print(f"\n=== Feature set: {feature_set} | eligible rows: {len(eligible):,} ===")

        for target in TARGETS:
            target_df = eligible.dropna(subset=[target]).copy()
            X = target_df[features]
            y = target_df[target].astype(float).to_numpy()
            groups = target_df["_site_id"].to_numpy()

            # Rebuild folds on eligible subset so indices remain aligned.
            gf, bf = build_folds(
                target_df, args.folds, args.buffer_km, args.min_train_groups, args.skip_buffered
            )
            target_protocols = [("groupkfold", gf)]
            if not args.skip_buffered:
                target_protocols.append((f"buffered_{args.buffer_km:g}km", bf))

            for protocol_name, folds in target_protocols:
                for model_name, template in model_templates.items():
                    all_y, all_pred = [], []
                    fold_r2 = []
                    for fold in folds:
                        fold_no = fold["fold"]
                        tr, te = fold["train_idx"], fold["test_idx"]
                        if fold.get("skip", False):
                            fold_rows.append({
                                "feature_set": feature_set, "target": target,
                                "protocol": protocol_name, "model": model_name,
                                "fold": fold_no, "status": "skipped_insufficient_train_sites",
                                "n_train": len(tr), "n_test": len(te),
                                "train_sites": fold["train_groups"], "test_sites": fold["test_groups"],
                                "excluded_nearby_sites": fold["excluded_groups"],
                                "mae": np.nan, "rmse": np.nan, "r2": np.nan,
                            })
                            continue
                        fitted = clone(template)
                        fitted.fit(X.iloc[tr], y[tr])
                        pred = fitted.predict(X.iloc[te])
                        m = metrics(y[te], pred)
                        fold_r2.append(m["r2"])
                        all_y.extend(y[te].tolist())
                        all_pred.extend(pred.tolist())
                        fold_rows.append({
                            "feature_set": feature_set, "target": target,
                            "protocol": protocol_name, "model": model_name,
                            "fold": fold_no, "status": "ok",
                            "n_train": len(tr), "n_test": len(te),
                            "train_sites": fold["train_groups"], "test_sites": fold["test_groups"],
                            "excluded_nearby_sites": fold["excluded_groups"],
                            **m,
                        })
                        for pos, actual, prediction in zip(te, y[te], pred):
                            row = target_df.iloc[pos]
                            prediction_rows.append({
                                "feature_set": feature_set, "target": target,
                                "protocol": protocol_name, "model": model_name,
                                "fold": fold_no, "source_row": int(row["_source_row"]),
                                "site_id": row["_site_id"],
                                "latitude": row["Latitude"], "longitude": row["Longitude"],
                                "sample_date": row["Sample Date"].strftime("%Y-%m-%d"),
                                "actual": float(actual), "predicted": float(prediction),
                            })

                    if all_y:
                        pooled = metrics(np.asarray(all_y), np.asarray(all_pred))
                        valid_fold_rows = [
                            r for r in fold_rows
                            if r["feature_set"] == feature_set and r["target"] == target
                            and r["protocol"] == protocol_name and r["model"] == model_name
                            and r["status"] == "ok"
                        ]
                        summary_rows.append({
                            "feature_set": feature_set, "target": target,
                            "protocol": protocol_name, "model": model_name,
                            "n_oof": len(all_y),
                            "folds_completed": len(valid_fold_rows),
                            "mean_fold_r2": float(np.nanmean(fold_r2)) if fold_r2 else np.nan,
                            "std_fold_r2": float(np.nanstd(fold_r2)) if fold_r2 else np.nan,
                            **pooled,
                        })

    folds_df = pd.DataFrame(fold_rows)
    preds_df = pd.DataFrame(prediction_rows)
    summary_df = pd.DataFrame(summary_rows)
    folds_df.to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    preds_df.to_csv(output_dir / "oof_predictions.csv", index=False)
    summary_df.to_csv(output_dir / "cv_summary.csv", index=False)

    # DRP's 10 and 20 values may be reporting-limit values. Report >20 metrics
    # separately, without removing these records from the primary evaluation.
    if not preds_df.empty:
        drp = preds_df[(preds_df["target"] == "Dissolved Reactive Phosphorus") &
                       (preds_df["actual"] > 20)]
        drp_rows = []
        for keys, part in drp.groupby(["feature_set", "protocol", "model"]):
            m = metrics(part["actual"].to_numpy(), part["predicted"].to_numpy())
            drp_rows.append({
                "feature_set": keys[0], "protocol": keys[1], "model": keys[2],
                "n_actual_gt_20": len(part), **m,
            })
        pd.DataFrame(drp_rows).to_csv(output_dir / "drp_actual_gt_20_metrics.csv", index=False)

    if importance_rows:
        pd.DataFrame(importance_rows).to_csv(output_dir / "feature_importance.csv", index=False)

    # Fit final full-data models only for the default/selected feature sets.
    if not args.skip_final_fit:
        final_rows = []
        for feature_set in selected_sets:
            features = FEATURE_SETS[feature_set]
            eligible = df.copy()
            if "legacy_landsat" in feature_set or feature_set == "legacy_all":
                eligible = eligible.dropna(subset=LANDSAT_COLUMNS).copy()
            for target in TARGETS:
                fit_df = eligible.dropna(subset=[target])
                X_full = fit_df[features]
                y_full = fit_df[target].astype(float).to_numpy()
                for model_name, template in model_templates.items():
                    fitted = clone(template)
                    fitted.fit(X_full, y_full)
                    target_dir = models_dir / feature_set / target.replace(" ", "_")
                    target_dir.mkdir(parents=True, exist_ok=True)
                    model_path = target_dir / f"{model_name}.joblib"
                    joblib.dump({
                        "pipeline": fitted,
                        "features": features,
                        "target": target,
                        "feature_set": feature_set,
                        "site_round_decimals": args.site_round_decimals,
                        "training_rows": len(fit_df),
                    }, model_path)
                    final_rows.append({
                        "feature_set": feature_set, "target": target,
                        "model": model_name, "training_rows": len(fit_df),
                        "training_sites": fit_df["_site_id"].nunique(),
                        "model_path": str(model_path),
                    })
                    importance_rows.extend(feature_importance_row(
                        model_name, target, feature_set, fitted, features
                    ))
        pd.DataFrame(final_rows).to_csv(output_dir / "final_model_manifest.csv", index=False)
        if importance_rows:
            pd.DataFrame(importance_rows).to_csv(output_dir / "feature_importance.csv", index=False)

    metadata = {
        "data_path": str(Path(args.data)),
        "rows": int(len(df)),
        "approximate_sites": int(site_count),
        "invalid_dates": 0,
        "targets": TARGETS,
        "algorithms": list(model_templates),
        "feature_sets": selected_sets,
        "folds": args.folds,
        "site_round_decimals": args.site_round_decimals,
        "buffer_km": None if args.skip_buffered else args.buffer_km,
        "buffer_method": "exclude every training site whose nearest test-site distance is below buffer_km",
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": __import__("xgboost").__version__,
        "notes": [
            "Primary feature set 'core' excludes the questionable original EY PET and Landsat columns.",
            "legacy_pet, legacy_landsat and legacy_all are diagnostic only; see reports/ey_dataset_notes.md.",
            "GroupKFold by rounded coordinates is not equivalent to the official challenge's distant-site generalization.",
            "Buffered scores are a sensitivity check; inspect fold sizes and excluded site counts.",
            "DRP actual values at 10 and 20 may represent changing reporting limits; see drp_actual_gt_20_metrics.csv.",
            "No outlier rows were removed and no target transformation was applied.",
        ],
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== POOLED OUT-OF-FOLD RESULTS ===")
    if summary_df.empty:
        print("No completed model evaluations.")
    else:
        display_cols = ["feature_set", "target", "protocol", "model", "n_oof", "mae", "rmse", "r2"]
        print(summary_df[display_cols].sort_values(
            ["target", "protocol", "rmse"], ascending=[True, True, True]
        ).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved results to: {output_dir.resolve()}")
    if not args.skip_final_fit:
        print(f"Saved final fitted models to: {models_dir.resolve()}")
    print("\nInterpret scores as geographic generalization estimates, not proof of causal water-quality relationships.")
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    raise SystemExit(main())
