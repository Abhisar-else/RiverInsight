from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "processed" / "samples" / "ey_training_merged.csv"
OUT = ROOT / "reports" / "eda"
FIG = OUT / "figures"

TARGETS = ["Total Alkalinity", "Electrical Conductance", "Dissolved Reactive Phosphorus"]
LANDSAT = ["nir", "green", "swir16", "swir22", "NDMI", "MNDWI"]
KEYS = ["Latitude", "Longitude", "Sample Date"]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)

def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing input dataset: {INPUT}")

    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    # Load dataset
    df = pd.read_csv(INPUT)

    # Validate required columns
    required = KEYS + TARGETS + ["pet"] + LANDSAT
    missing_cols = [c for c in required if c not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    # Parse dates
    raw_dates = df["Sample Date"].copy()

    df["Sample Date"] = pd.to_datetime(
        raw_dates,
        format="%Y-%m-%d",
        errors="coerce"
    )

    invalid_dates = df["Sample Date"].isna().sum()

    print(f"Invalid dates: {invalid_dates}")

    if invalid_dates > 0:
        print("Invalid date examples:")
        print(raw_dates.loc[df["Sample Date"].isna()].head(10))

    # Convert numeric columns
    for col in TARGETS + ["pet"] + LANDSAT + ["Latitude", "Longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Continue with EDA below


    # 1. Histograms of all three targets
    for target in TARGETS:
        x = df[target].dropna()
        fig, ax = plt.subplots()
        ax.hist(x, bins=35, edgecolor="black", alpha=0.8)
        ax.axvline(x.mean(), linestyle="--", label=f"Mean {x.mean():.2f}")
        ax.axvline(x.median(), linestyle=":", label=f"Median {x.median():.2f}")
        ax.set(title=f"Distribution: {target}", xlabel="Reported value (unit to verify)", ylabel="Count")
        ax.legend()
        save(fig, f"01_hist_{target.lower().replace(' ', '_')}.png")

    # 2. Target correlations and predictor correlation heatmap
    corr_cols = TARGETS + ["pet"] + LANDSAT
    corr = df[corr_cols].corr()
    corr.to_csv(OUT / "target_feature_correlations.csv")
    target_corr = df[TARGETS].corr()
    target_corr.to_csv(OUT / "target_only_correlations.csv")

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=45, ha="right")
    ax.set_yticks(range(len(corr_cols)), corr_cols)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            if pd.notna(corr.iloc[i, j]):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Pearson correlation: targets and predictors")
    fig.colorbar(im, ax=ax, label="Pearson r")
    save(fig, "02_correlation_heatmap.png")

    # 3. Geographic distribution of sampling locations
    geo = df.dropna(subset=["Latitude", "Longitude"])
    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(geo["Longitude"], geo["Latitude"], c=geo["Electrical Conductance"], s=12, alpha=0.65)
    ax.set(title="Sampling locations (colour = Electrical Conductance)", xlabel="Longitude", ylabel="Latitude")
    fig.colorbar(sc, ax=ax, label="Electrical Conductance (reported value)")
    save(fig, "03_sampling_locations.png")

    # Approximate site counts; rounded coordinates are not official station IDs.
    sites = (geo.assign(lat_group=geo["Latitude"].round(3), lon_group=geo["Longitude"].round(3))
             .groupby(["lat_group", "lon_group"]).size().rename("observations").reset_index())
    sites.to_csv(OUT / "approximate_site_observation_counts.csv", index=False)

    # 4. Seasonal patterns by month
    dated = df.dropna(subset=["Sample Date"]).copy()
    dated["month"] = dated["Sample Date"].dt.month
    monthly = dated.groupby("month")[TARGETS + ["pet"]].agg(["count", "mean", "median", "std"])
    monthly.to_csv(OUT / "monthly_target_pet_summary.csv")
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for target in TARGETS + ["pet"]:
        groups = [dated.loc[dated["month"] == m, target].dropna().values for m in range(1, 13)]
        fig, ax = plt.subplots()
        ax.boxplot(groups, tick_labels=month_labels, showfliers=False)
        ax.set(title=f"Monthly pattern: {target}", xlabel="Month", ylabel="Reported value (unit to verify)")
        save(fig, f"04_monthly_{target.lower().replace(' ', '_')}.png")

    # 5. PET relationship with each target
    for target in TARGETS:
        pair = df[["pet", target]].dropna()
        r = pair["pet"].corr(pair[target])
        fig, ax = plt.subplots()
        ax.scatter(pair["pet"], pair[target], s=10, alpha=0.35)
        if pair["pet"].nunique() >= 4:
            try:
                bins = pd.qcut(pair["pet"], q=min(20, pair["pet"].nunique()), duplicates="drop")
                med = pair.groupby(bins, observed=True).agg(x=("pet", "median"), y=(target, "median"))
                ax.plot(med["x"], med["y"], marker="o", label="PET-bin medians")
                ax.legend()
            except ValueError:
                pass
        ax.set(title=f"PET vs {target} (Pearson r = {r:.3f})",
               xlabel="TerraClimate PET (unit to verify)", ylabel=f"{target} (unit to verify)")
        save(fig, f"05_pet_vs_{target.lower().replace(' ', '_')}.png")

    # 6. Landsat missingness by location and date
    miss_matrix = df[LANDSAT].isna()
    row_missing = miss_matrix.any(axis=1)
    missing_summary = pd.DataFrame([{
        "total_rows": len(df),
        "rows_any_landsat_missing": int(row_missing.sum()),
        "rows_all_six_missing": int(miss_matrix.all(axis=1).sum()),
        "rows_partially_missing": int((row_missing & ~miss_matrix.all(axis=1)).sum()),
        "rows_landsat_complete": int((~row_missing).sum()),
    }])
    missing_summary.to_csv(OUT / "landsat_missingness_summary.csv", index=False)

    dated_missing = df.assign(landsat_missing=row_missing).dropna(subset=["Sample Date"]).copy()
    dated_missing["year_month"] = dated_missing["Sample Date"].dt.to_period("M").astype(str)
    missing_month = dated_missing.groupby("year_month")["landsat_missing"].agg(
        observations="size", missing_rows="sum", missing_rate="mean").reset_index()
    missing_month.to_csv(OUT / "landsat_missingness_by_month.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(missing_month["year_month"], missing_month["missing_rate"], marker=".")
    ax.tick_params(axis="x", rotation=70)
    ax.set(title="Landsat missingness by sample month", xlabel="Year-month", ylabel="Missing fraction")
    save(fig, "06_landsat_missingness_by_month.png")

    geo_m = df.dropna(subset=["Latitude", "Longitude"]).copy()
    geo_m["missing"] = row_missing.loc[geo_m.index]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(geo_m.loc[~geo_m["missing"], "Longitude"], geo_m.loc[~geo_m["missing"], "Latitude"],
               s=9, alpha=0.35, label="Landsat present")
    ax.scatter(geo_m.loc[geo_m["missing"], "Longitude"], geo_m.loc[geo_m["missing"], "Latitude"],
               s=12, alpha=0.65, label="All six missing")
    ax.set(title="Landsat missingness by location", xlabel="Longitude", ylabel="Latitude")
    ax.legend()
    save(fig, "06_landsat_missingness_by_location.png")

    site_miss = (geo_m.assign(lat_group=geo_m["Latitude"].round(3), lon_group=geo_m["Longitude"].round(3))
                 .groupby(["lat_group", "lon_group"]).agg(
                     observations=("missing", "size"),
                     missing_rows=("missing", "sum"),
                     missing_rate=("missing", "mean")).reset_index())
    site_miss.to_csv(OUT / "landsat_missingness_by_approximate_site.csv", index=False)

    # 7. IQR outlier flags (review only; no records removed)
    summaries, flagged = [], []
    for target in TARGETS:
        x = df[target].dropna()
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = df[target].notna() & ((df[target] < low) | (df[target] > high))
        summaries.append({
            "variable": target, "q1": q1, "q3": q3, "iqr": iqr,
            "lower_fence": low, "upper_fence": high,
            "outlier_count": int(mask.sum()), "outlier_fraction": float(mask.mean())
        })
        records = df.loc[mask, KEYS + [target]].copy()
        records["variable"] = target
        records["lower_fence"] = low
        records["upper_fence"] = high
        flagged.append(records)

        fig, ax = plt.subplots()
        ax.boxplot(x, showfliers=True)
        ax.set(title=f"IQR outlier review: {target}", ylabel="Reported value (unit to verify)")
        save(fig, f"07_outlier_boxplot_{target.lower().replace(' ', '_')}.png")

    outlier_summary = pd.DataFrame(summaries)
    outlier_summary.to_csv(OUT / "outlier_summary_iqr.csv", index=False)
    pd.concat(flagged, ignore_index=True).to_csv(OUT / "outlier_records_iqr.csv", index=False)

    # Markdown report
    report = [
        "# RiverInsight EDA report", "",
        f"- Input: `{INPUT}`",
        f"- Rows: {len(df):,}; columns: {len(df.columns)}",
        f"- Invalid dates: {df['Sample Date'].isna().sum()}",
        "", "## Target descriptive statistics", "",
        df[TARGETS].describe().round(3).to_string(),
        "", "## Target Pearson correlations", "",
        target_corr.round(3).to_string(),
        "", "## Geographic coverage", "",
        f"- Valid coordinate rows: {len(geo):,}",
        f"- Approximate coordinate groups (rounded to 3 decimals): {len(sites):,}",
        "", "## Landsat missingness", "",
        missing_summary.to_string(index=False),
        "", "## IQR outlier flags", "",
        outlier_summary.round(4).to_string(index=False),
        "", "## Interpretation cautions", "",
        "- IQR flags are candidates for review, not proof of measurement error.",
        "- Correlation does not establish causation.",
        "- Monthly patterns may reflect sampling coverage as well as real seasonality.",
        "- Rounded coordinates are approximate site groups, not confirmed station IDs.",
        "- Verify units, methods, detection limits and feature definitions from challenge documentation.",
        "- Use spatially grouped validation for modelling; this EDA does not create a train/test split.",
        "", "## Generated figures", ""
    ]
    report.extend(f"- `{p.name}`" for p in sorted(FIG.glob("*.png")))
    (OUT / "EDA_REPORT.md").write_text("\n".join(report), encoding="utf-8")

    print("EDA COMPLETE")
    print(f"Input: {INPUT}")
    print(f"Output folder: {OUT}")
    print(f"Figures folder: {FIG}")
    print("\nLandsat missingness:")
    print(missing_summary.to_string(index=False))
    print("\nIQR outlier summary:")
    print(outlier_summary.to_string(index=False))

if __name__ == "__main__":
    main()
