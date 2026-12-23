#!/usr/bin/env python
"""ANN baseline for RiverInsight.

Uses only the defensible core features (coordinates + date seasonality), one MLP per
water-quality target, and site-aware GroupKFold with an optional geographic buffer.
All scalers are fitted inside each training fold to prevent leakage.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

TARGETS = {
    "TA": "Total Alkalinity",
    "EC": "Electrical Conductance",
    "DRP": "Dissolved Reactive Phosphorus",
}
FEATURES = [
    "Latitude", "Longitude",
    "year", "month_sin", "month_cos",
    "doy_sin", "doy_cos",
]


def parse_dates(values: pd.Series) -> pd.Series:
    """Accept only the two known EY date layouts; do not guess day/month order."""
    s = values.astype(str).str.strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
        parsed = pd.to_datetime(s, format=fmt, errors="coerce")
        if parsed.notna().all():
            return parsed
    bad = s[pd.to_datetime(s, format="%Y-%m-%d", errors="coerce").isna()
            & pd.to_datetime(s, format="%d-%m-%Y", errors="coerce").isna()].head(5).tolist()
    raise ValueError(
        "'Sample Date' must consistently use YYYY-MM-DD or DD-MM-YYYY. "
        f"Examples of unparsed values: {bad}"
    )


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Expected the merged EY training file at data/processed/samples/ey_training_merged.csv"
        )
    df = pd.read_csv(path)
    required = ["Latitude", "Longitude", "Sample Date", *TARGETS.values()]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.copy()
    df["date"] = parse_dates(df["Sample Date"])
    df["year"] = df["date"].dt.year.astype(float)
    month_angle = 2 * np.pi * (df["date"].dt.month - 1) / 12.0
    day_angle = 2 * np.pi * df["date"].dt.day_of_year / 365.25
    df["month_sin"] = np.sin(month_angle)
    df["month_cos"] = np.cos(month_angle)
    df["doy_sin"] = np.sin(day_angle)
    df["doy_cos"] = np.cos(day_angle)
    return df


def haversine_to_test(train_xy: np.ndarray, test_xy: np.ndarray) -> np.ndarray:
    """Minimum great-circle distance in km from each train site to any test site."""
    lat1 = np.radians(train_xy[:, 0])[:, None]
    lon1 = np.radians(train_xy[:, 1])[:, None]
    lat2 = np.radians(test_xy[:, 0])[None, :]
    lon2 = np.radians(test_xy[:, 1])[None, :]
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1))).min(axis=1)


def make_splits(df: pd.DataFrame, n_splits: int, buffer_km: float):
    """Group rows by coordinates rounded to 3 decimals, then optionally buffer train sites."""
    site_keys = (
        df["Latitude"].round(3).astype(str) + "_" +
        df["Longitude"].round(3).astype(str)
    )
    splitter = GroupKFold(n_splits=n_splits)
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(df, groups=site_keys), start=1
    ):
        if buffer_km > 0:
            train_sites = df.iloc[train_idx][["Latitude", "Longitude"]].round(3).drop_duplicates()
            test_sites = df.iloc[test_idx][["Latitude", "Longitude"]].round(3).drop_duplicates()
            keep = haversine_to_test(
                train_sites.to_numpy(float), test_sites.to_numpy(float)
            ) >= buffer_km
            allowed = set(
                (train_sites.loc[keep, "Latitude"].astype(str) + "_" +
                 train_sites.loc[keep, "Longitude"].astype(str)).tolist()
            )
            train_keys = (
                df.iloc[train_idx]["Latitude"].round(3).astype(str) + "_" +
                df.iloc[train_idx]["Longitude"].round(3).astype(str)
            )
            train_idx = train_idx[train_keys.isin(allowed).to_numpy()]
        yield fold, train_idx, test_idx


def make_model(seed: int, max_iter: int) -> MLPRegressor:
    # Small network is intentional for the 8 GB RAM / CPU environment.
    return MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        batch_size="auto",
        learning_rate_init=1e-3,
        max_iter=max_iter,
        early_stopping=False,
        shuffle=True,
        random_state=seed,
        tol=1e-4,
        n_iter_no_change=30,
    )


def metrics(y_true, y_pred):
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed/samples/ey_training_merged.csv")
    ap.add_argument("--output", default="reports/metrics/ann")
    ap.add_argument("--models-dir", default="models/ann")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--buffer-km", type=float, default=80.0,
                    help="Remove training sites closer than this to each test site; 0 disables buffer.")
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-models", action="store_true",
                    help="After CV, fit one final model per target on all usable rows and save it.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Validate data and print fold sizes without fitting neural networks.")
    args = ap.parse_args()

    data_path = Path(args.data)
    out_dir = Path(args.output)
    model_dir = Path(args.models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_models:
        model_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    print(f"Loaded {len(df):,} rows from {data_path}")
    print(f"Features: {', '.join(FEATURES)}")
    print(f"ANN: MLPRegressor(hidden_layer_sizes=(32, 16), max_iter={args.max_iter})")
    print(f"Validation: GroupKFold({args.folds}), site rounded to 3 decimals, buffer={args.buffer_km:g} km")

    # One shared fold layout, but target-specific finite-row filtering.
    fold_rows = list(make_splits(df, args.folds, args.buffer_km))
    for fold, tr, te in fold_rows:
        print(f"Fold {fold}: train={len(tr):,}, test={len(te):,}")
        if len(tr) < 50 or len(te) < 10:
            raise ValueError(f"Fold {fold} is too small after buffering; inspect site distribution.")

    if args.dry_run:
        print("Dry run passed. No ANN models were fitted.")
        return

    fold_records, pred_records = [], []
    start = time.time()
    for short, target in TARGETS.items():
        print(f"\n=== Target: {short} ({target}) ===")
        y_all = pd.to_numeric(df[target], errors="coerce").to_numpy(float)
        X_all = df[FEATURES].to_numpy(float)
        for fold, tr0, te0 in fold_rows:
            train_ok = np.isfinite(y_all[tr0]) & np.isfinite(X_all[tr0]).all(axis=1)
            test_ok = np.isfinite(y_all[te0]) & np.isfinite(X_all[te0]).all(axis=1)
            tr, te = tr0[train_ok], te0[test_ok]
            if len(tr) < 50 or len(te) < 10:
                print(f"Fold {fold}: skipped for {short} (train={len(tr)}, test={len(te)})")
                continue

            x_scaler = StandardScaler()
            y_scaler = StandardScaler()
            X_train = x_scaler.fit_transform(X_all[tr])
            X_test = x_scaler.transform(X_all[te])
            y_train = y_scaler.fit_transform(y_all[tr].reshape(-1, 1)).ravel()

            model = make_model(args.seed + fold, args.max_iter)
            model.fit(X_train, y_train)
            pred_scaled = model.predict(X_test)
            pred = y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
            score = metrics(y_all[te], pred)
            fold_records.append({
                "model": "ANN_MLP_32_16", "target": short, "target_column": target,
                "protocol": f"groupkfold_{args.folds}_buffer_{args.buffer_km:g}km",
                "fold": fold, "n_train": len(tr), "n_test": len(te),
                "iterations": int(model.n_iter_), "converged_warning_possible": bool(model.n_iter_ >= args.max_iter),
                **score,
            })
            pred_records.extend({
                "target": short, "fold": fold, "row_index": int(i),
                "actual": float(y_all[i]), "predicted": float(p)
            } for i, p in zip(te, pred))
            print(
                f"Fold {fold}: R2={score['r2']:.4f} | MAE={score['mae']:.3f} | "
                f"RMSE={score['rmse']:.3f} | iterations={model.n_iter_}"
            )

    fold_df = pd.DataFrame(fold_records)
    pred_df = pd.DataFrame(pred_records)
    if fold_df.empty:
        raise RuntimeError("No folds completed. Check data and fold/buffer settings.")

    summary = (
        fold_df.groupby(["model", "target", "target_column", "protocol"], as_index=False)
        .agg(
            folds_completed=("fold", "nunique"),
            mean_fold_r2=("r2", "mean"),
            std_fold_r2=("r2", "std"),
            mean_fold_mae=("mae", "mean"),
            mean_fold_rmse=("rmse", "mean"),
            total_train_rows=("n_train", "sum"),
            total_test_rows=("n_test", "sum"),
            mean_iterations=("iterations", "mean"),
        )
    )
    pooled = []
    for target_short, group in pred_df.groupby("target"):
        actual, predicted = group["actual"].to_numpy(), group["predicted"].to_numpy()
        pooled.append({"model": "ANN_MLP_32_16", "target": target_short,
                       "pooled_oof_r2": float(r2_score(actual, predicted)),
                       "pooled_oof_mae": float(mean_absolute_error(actual, predicted)),
                       "pooled_oof_rmse": float(math.sqrt(mean_squared_error(actual, predicted))),
                       "n_oof": len(group)})
    pooled_df = pd.DataFrame(pooled)

    fold_df.to_csv(out_dir / "ann_fold_metrics.csv", index=False)
    summary.to_csv(out_dir / "ann_cv_summary.csv", index=False)
    pooled_df.to_csv(out_dir / "ann_pooled_oof_metrics.csv", index=False)
    # Row-level predictions stay local; add them to .gitignore.
    pred_df.to_csv(out_dir / "ann_oof_predictions.csv", index=False)

    metadata = {
        "model": "sklearn.neural_network.MLPRegressor",
        "architecture": [32, 16],
        "activation": "relu",
        "solver": "adam",
        "alpha": 1e-3,
        "learning_rate_init": 1e-3,
        "max_iter": args.max_iter,
        "early_stopping": False,
        "features": FEATURES,
        "targets": TARGETS,
        "folds": args.folds,
        "buffer_km": args.buffer_km,
        "seed": args.seed,
        "dataset": str(data_path),
        "note": "Exploratory ANN baseline; compare using identical validation protocol. Scalers fit within each fold.",
    }
    (out_dir / "ann_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== ANN CV summary (mean fold metrics) ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== ANN pooled OOF metrics ===")
    print(pooled_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    if args.save_models:
        for short, target in TARGETS.items():
            y = pd.to_numeric(df[target], errors="coerce").to_numpy(float)
            X = df[FEATURES].to_numpy(float)
            ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
            xs, ys = StandardScaler(), StandardScaler()
            Xs = xs.fit_transform(X[ok])
            ys_values = ys.fit_transform(y[ok].reshape(-1, 1)).ravel()
            final_model = make_model(args.seed, args.max_iter)
            final_model.fit(Xs, ys_values)
            joblib.dump(
                {"model": final_model, "x_scaler": xs, "y_scaler": ys,
                 "features": FEATURES, "target": target},
                model_dir / f"ann_{short.lower()}_final.joblib",
            )
        print(f"Saved final models to {model_dir}")

    print(f"\nSaved reports to {out_dir}")
    print(f"Elapsed: {(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
