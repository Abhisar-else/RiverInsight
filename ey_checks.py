#!/usr/bin/env python3
"""Checks on the EY AI & Data Challenge CSV files, for RiverInsight.

Run from the repository root, pointing at the folder that holds the challenge CSV files:

    python ey_checks.py D:\\data\\external\\EY-AI-and-Data-Challenge

It reads the files in place, writes nothing, and needs only numpy and pandas. It prints facts that
matter before modelling: date format, how far the validation sites are from the training sites, the
DRP reporting levels per year, what the Landsat columns really contain, and whether the `pet` column
follows the calendar. See reports/ey_dataset_notes.md for what the numbers mean.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["Latitude", "Longitude", "Sample Date"]
TARGETS = ["Total Alkalinity", "Electrical Conductance", "Dissolved Reactive Phosphorus"]
DRP = "Dissolved Reactive Phosphorus"
BANDS = ["nir", "green", "swir16", "swir22"]
FILES = {
    "labels": "water_quality_training_dataset.csv",
    "landsat": "landsat_features_training.csv",
    "terraclimate": "terraclimate_features_training.csv",
    "validation": "submission_template.csv",
}
SATURATED = 65535  # largest 16-bit value: Landsat Collection 2 uses it for saturated pixels
# Two stretches of the year in which a monthly climate series must change from month to month.
PET_WINDOWS = {"Jan13-Jun30": ((1, 13), (6, 30)), "Jul15-Dec31": ((7, 15), (12, 31))}
PET_SWAP_SHARE = 0.95  # both windows at least this constant => calendar mix-up suspected


# ---------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------

def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with `date` (parsed strictly as dd-mm-yyyy) and `site` columns added."""
    out = df.copy()
    try:
        out["date"] = pd.to_datetime(out["Sample Date"], format="%d-%m-%Y")
    except (ValueError, TypeError) as err:
        raise ValueError(f"'Sample Date' is not dd-mm-yyyy everywhere: {err}") from err
    out["site"] = out["Latitude"].map("{:.6f}".format) + "," + out["Longitude"].map("{:.6f}".format)
    return out


def load(folder: str | Path) -> dict[str, pd.DataFrame]:
    folder = Path(folder)
    missing = [name for name in FILES.values() if not (folder / name).is_file()]
    if missing:
        raise SystemExit(f"error: not found in {folder}: {', '.join(missing)}")
    return {key: parse_dates(pd.read_csv(folder / name)) for key, name in FILES.items()}


# ---------------------------------------------------------------------------------------
# Checks. Each returns plain numbers or a small table, so tests can look at them directly.
# ---------------------------------------------------------------------------------------

def _spread(values) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    q = np.quantile(arr, [0, 0.25, 0.5, 0.75, 1])
    return dict(zip(["min", "p25", "median", "p75", "max"], (float(x) for x in q)))


def haversine_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Great-circle distance in km between every row of a and every row of b ((lat, lon) degrees)."""
    lat1, lon1 = np.radians(a[:, 0])[:, None], np.radians(a[:, 1])[:, None]
    lat2, lon2 = np.radians(b[:, 0])[None, :], np.radians(b[:, 1])[None, :]
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(h))


def check_dates(df: pd.DataFrame) -> dict:
    parts = df["Sample Date"].astype(str).str.split("-", expand=True).astype(int)
    return {
        "rows": int(len(df)),
        "first": df["date"].min().strftime("%d-%m-%Y"),
        "last": df["date"].max().strftime("%d-%m-%Y"),
        "largest_first_field": int(parts[0].max()),   # up to 31 => the first field is the day
        "largest_second_field": int(parts[1].max()),  # at most 12 => the second field is the month
    }


def check_sites(labels: pd.DataFrame, validation: pd.DataFrame) -> dict:
    train = labels.drop_duplicates("site")
    valid = validation.drop_duplicates("site")
    t = train[["Latitude", "Longitude"]].to_numpy(dtype=float)
    v = valid[["Latitude", "Longitude"]].to_numpy(dtype=float)
    to_train = haversine_km(v, t).min(axis=1)
    among = haversine_km(t, t)
    np.fill_diagonal(among, np.inf)
    return {
        "train_sites": int(len(train)),
        "validation_sites": int(len(valid)),
        "shared_sites": int(len(set(train["site"]) & set(valid["site"]))),
        "rows_per_train_site": _spread(labels.groupby("site").size()),
        "validation_to_nearest_train_km": _spread(to_train),
        "train_to_nearest_other_train_km": _spread(among.min(axis=1)) if len(t) > 1 else {},
    }


def check_targets(labels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in TARGETS:
        s = labels[name]
        rows.append({"target": name, "n": int(s.notna().sum()), "min": float(s.min()),
                     "median": float(s.median()), "max": float(s.max()),
                     "share_at_min": float((s == s.min()).mean()), "distinct": int(s.nunique())})
    return pd.DataFrame(rows).set_index("target")


def check_drp_levels(labels: pd.DataFrame, levels=(10, 20)) -> pd.DataFrame:
    """Per year: rows, share of DRP exactly at each level, share below the lowest, median."""
    year = labels["date"].dt.year.rename("year")
    drp = labels[DRP]
    table = pd.DataFrame({"rows": drp.groupby(year).size()})
    for level in levels:
        table[f"at_{level}"] = (drp == level).groupby(year).mean()
    table[f"below_{min(levels)}"] = (drp < min(levels)).groupby(year).mean()
    table["median"] = drp.groupby(year).median()
    return table


def check_landsat(landsat: pd.DataFrame) -> dict:
    features = BANDS + ["NDMI", "MNDWI"]
    missing = landsat[features].isna()
    ok = landsat.dropna(subset=features)
    ndmi = (ok["nir"] - ok["swir16"]) / (ok["nir"] + ok["swir16"])
    mndwi = (ok["green"] - ok["swir16"]) / (ok["green"] + ok["swir16"])
    band_max = float(ok[BANDS].max().max()) if len(ok) else float("nan")
    return {
        "rows": int(len(landsat)),
        "rows_all_missing": int(missing.all(axis=1).sum()),
        "rows_partly_missing": int((missing.any(axis=1) & ~missing.all(axis=1)).sum()),
        "band_min": float(ok[BANDS].min().min()) if len(ok) else float("nan"),
        "band_max": band_max,
        "rows_with_saturated_band": int((ok[BANDS] == SATURATED).any(axis=1).sum()),
        # Surface reflectance is 0..~1. Raw 16-bit digital numbers are in the thousands.
        "looks_like_raw_dn": bool(band_max > 2),
        "ndmi_max_diff_from_raw_formula": float((ndmi - ok["NDMI"]).abs().max()) if len(ok) else 0.0,
        "mndwi_max_diff_from_raw_formula": float((mndwi - ok["MNDWI"]).abs().max()) if len(ok) else 0.0,
    }


def check_landsat_missing_by_year(labels: pd.DataFrame, landsat: pd.DataFrame) -> pd.DataFrame:
    if len(labels) != len(landsat) or not labels[KEY].reset_index(drop=True).equals(
            landsat[KEY].reset_index(drop=True)):
        raise ValueError("the label and Landsat files are not row-aligned on latitude, longitude and date")
    gone = landsat[BANDS + ["NDMI", "MNDWI"]].isna().all(axis=1).to_numpy()
    year = labels["date"].dt.year.to_numpy()
    out = pd.DataFrame({"year": year, "missing": gone}).groupby("year")["missing"].agg(["size", "mean"])
    return out.rename(columns={"size": "rows", "mean": "share_missing"})


def _in_window(dates: pd.Series, start: tuple[int, int], end: tuple[int, int]) -> pd.Series:
    md = dates.dt.month * 100 + dates.dt.day
    return (md >= start[0] * 100 + start[1]) & (md <= end[0] * 100 + end[1])


def check_pet(tc: pd.DataFrame) -> dict:
    """Does `pet` change with the calendar month, as a monthly climate variable must?

    Within a window that spans several months, every site-year with samples in two or more
    different months should show two or more different PET values. A share near 100% of site-years
    with ONE value means PET is not following the sample month.
    """
    windows = {}
    for name, (start, end) in PET_WINDOWS.items():
        sub = tc[_in_window(tc["date"], start, end)]
        if sub.empty:
            windows[name] = {"site_years": 0, "one_value": 0}
            continue
        per = sub.groupby(["site", sub["date"].dt.year]).agg(
            months=("date", lambda s: int(s.dt.month.nunique())), values=("pet", "nunique"))
        per = per[per["months"] >= 2]
        windows[name] = {"site_years": int(len(per)), "one_value": int((per["values"] == 1).sum())}
    jan = tc[(tc["date"].dt.month == 1) & (tc["date"].dt.day <= 12)]
    by_day = jan.groupby(jan["date"].dt.day)["pet"].agg(["mean", "size"])
    shares = [w["one_value"] / w["site_years"] for w in windows.values() if w["site_years"]]
    return {
        "windows": windows,
        "january_1_to_12_mean_pet_by_day": {int(d): float(r["mean"]) for d, r in by_day.iterrows()},
        "january_1_to_12_rows_by_day": {int(d): int(r["size"]) for d, r in by_day.iterrows()},
        "calendar_mix_up_suspected": bool(len(shares) == len(PET_WINDOWS)
                                          and all(s >= PET_SWAP_SHARE for s in shares)),
    }


# ---------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------

def run_checks(data: dict[str, pd.DataFrame]) -> dict:
    return {
        "dates": check_dates(data["labels"]),
        "sites": check_sites(data["labels"], data["validation"]),
        "targets": check_targets(data["labels"]),
        "drp_levels": check_drp_levels(data["labels"]),
        "landsat": check_landsat(data["landsat"]),
        "landsat_missing_by_year": check_landsat_missing_by_year(data["labels"], data["landsat"]),
        "pet": check_pet(data["terraclimate"]),
    }


def _km(d: dict) -> str:
    return "min {min:.1f}, median {median:.1f}, max {max:.1f} km".format(**d) if d else "n/a"


def format_report(r: dict) -> str:
    d, s, lsat, pet = r["dates"], r["sites"], r["landsat"], r["pet"]
    lines = [
        "== Dates",
        f"  {d['rows']:,} rows, {d['first']} to {d['last']}. Day-first confirmed: the first field reaches "
        f"{d['largest_first_field']}, the second only {d['largest_second_field']}.",
        "== Sites",
        f"  {s['train_sites']} training sites, {s['validation_sites']} validation sites, "
        f"{s['shared_sites']} in both.",
        f"  validation site to nearest training site: {_km(s['validation_to_nearest_train_km'])}",
        f"  training site to nearest other training site: {_km(s['train_to_nearest_other_train_km'])}",
        "== Targets",
        r["targets"].round(3).to_string(),
        "== DRP by year (share of rows exactly at 10 and at 20)",
        r["drp_levels"].round(3).to_string(),
        "== Landsat columns",
        f"  band values {lsat['band_min']:.4g} to {lsat['band_max']:.4g}: "
        + ("RAW 16-bit numbers, not reflectance" if lsat["looks_like_raw_dn"] else "look like reflectance"),
        f"  NDMI/MNDWI equal the plain formula on those numbers to within "
        f"{max(lsat['ndmi_max_diff_from_raw_formula'], lsat['mndwi_max_diff_from_raw_formula']):.1e}",
        f"  rows with a saturated ({SATURATED}) band: {lsat['rows_with_saturated_band']}",
        f"  rows with every feature missing: {lsat['rows_all_missing']:,} of {lsat['rows']:,}; "
        f"partly missing: {lsat['rows_partly_missing']}",
        "  share of rows with Landsat missing, by year:",
        r["landsat_missing_by_year"].round(3).to_string(),
        "== PET (TerraClimate)",
    ]
    for name, w in pet["windows"].items():
        share = f"{w['one_value'] / w['site_years']:.1%}" if w["site_years"] else "n/a"
        lines.append(f"  {name}: {w['one_value']} of {w['site_years']} site-years (two or more months) "
                     f"have ONE pet value ({share})")
    lines.append("  mean pet of samples dated 1-12 January, by day of month: " + ", ".join(
        f"{day}: {mean:.0f}" for day, mean in pet["january_1_to_12_mean_pet_by_day"].items()))
    lines.append("  => " + ("CALENDAR MIX-UP SUSPECTED: pet does not follow the sample month; do not use it "
                            "as a monthly climate feature." if pet["calendar_mix_up_suspected"]
                            else "pet changes between months within these windows."))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Checks on the EY AI & Data Challenge CSV files.")
    parser.add_argument("folder", help="folder that holds the EY challenge CSV files")
    args = parser.parse_args(argv)
    try:
        data = load(args.folder)
        print(format_report(run_checks(data)))
    except ValueError as err:
        raise SystemExit(f"error: {err}") from err
    return 0


if __name__ == "__main__":
    sys.exit(main())
