
import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

from extract_features import (
    DatasetCache,
    LandsatConfig,
    open_stac,
    stac_searcher,
    window_reader,
    QA_BAD,
    QA_WATER,
    qa_radsat_bad_mask,
)

SAMPLES = Path("data/processed/samples/ey_landsat_pilot_55_l8.csv")
FEATURES = Path("data/processed/satellite/landsat_features.csv")
LOG = Path("data/raw/landsat/scene_candidates.csv")
OUTPUT = Path("reports/metrics/landsat_centre_pixel_diagnostic.csv")


# ---------------------------------------------------------
# 1. Load and validate input files
# ---------------------------------------------------------

samples_df = pd.read_csv(SAMPLES)
features_df = pd.read_csv(FEATURES)
log_df = pd.read_csv(LOG)

required_sample = {"sample_id", "Latitude", "Longitude", "Sample Date"}
required_features = {"sample_id", "status", "water_fraction", "NDWI", "MNDWI"}
required_log = {"sample_id", "outcome", "scene_id", "scene_date", "platform"}

for name, df, required in [
    ("samples", samples_df, required_sample),
    ("features", features_df, required_features),
    ("scene log", log_df, required_log),
]:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} file is missing columns: {sorted(missing)}")

for df in (samples_df, features_df, log_df):
    df["sample_id"] = df["sample_id"].astype(str)

ok = features_df.loc[features_df["status"].eq("ok")].copy()
used = log_df.loc[log_df["outcome"].eq("used")].copy()

# The feature file may already contain scene metadata.
# Keep the authoritative selected scene metadata from the used log.
scene_columns = [
    "sample_id",
    "scene_id",
    "scene_date",
    "platform",
]

used_for_merge = used[scene_columns].rename(
    columns={
        "scene_id": "selected_scene_id",
        "scene_date": "selected_scene_date",
        "platform": "selected_platform",
    }
)

targets = ok.merge(
    used_for_merge,
    on="sample_id",
    how="inner",
    validate="one_to_one",
)

targets = targets.merge(
    samples_df[["sample_id", "Latitude", "Longitude", "Sample Date"]],
    on="sample_id",
    how="left",
    validate="one_to_one",
)

print("Successful feature rows:", len(ok))
print("Matched used scenes:", len(targets))

if len(targets) != len(ok):
    raise RuntimeError(
        "Not every successful feature row matched exactly one used scene."
    )

if targets[["Latitude", "Longitude"]].isna().any().any():
    raise RuntimeError("Some matched samples have missing coordinates.")


# ---------------------------------------------------------
# 2. Reopen the exact selected Landsat scenes
# ---------------------------------------------------------

client = open_stac()

cfg = LandsatConfig(
    platforms=("landsat-8",),
    lookback_days=30,
)

search = stac_searcher(client, cfg)

cache = DatasetCache()
read = window_reader(cache)

results = []

try:
    for _, item in targets.iterrows():
        sid = str(item["sample_id"])
        lat = float(item["Latitude"])
        lon = float(item["Longitude"])
        scene_id = str(item["selected_scene_id"])
        scene_date = pd.Timestamp(item["selected_scene_date"]).date()

        found = search(lat, lon, scene_date, scene_date)
        matches = [scene for scene in found if scene.id == scene_id]

        if len(matches) != 1:
            print(
                f"SKIP {sid}: expected one matching scene, "
                f"found {len(matches)}"
            )
            continue

        scene = matches[0]

        qa = read(
            scene.assets["qa_pixel"],
            lat,
            lon,
            cfg.buffer_m,
        )

        radsat = read(
            scene.assets["qa_radsat"],
            lat,
            lon,
            cfg.buffer_m,
        )

        if qa is None or radsat is None or qa.shape != radsat.shape:
            print(f"SKIP {sid}: missing or mismatched QA windows")
            continue

        # Calculate the centre pixel position in the returned window.
        with rasterio.open(scene.assets["qa_pixel"]) as ds:
            xs, ys = transform(
                "EPSG:4326",
                ds.crs,
                [lon],
                [lat],
            )

            row, col = ds.index(xs[0], ys[0])

            half = max(
                1,
                math.ceil(cfg.buffer_m / abs(ds.res[0])),
            )

            r0 = max(row - half, 0)
            c0 = max(col - half, 0)

            centre_r = row - r0
            centre_c = col - c0

        if not (
            0 <= centre_r < qa.shape[0]
            and 0 <= centre_c < qa.shape[1]
        ):
            print(f"SKIP {sid}: centre pixel outside returned window")
            continue

        clear = (
            ((qa & QA_BAD) == 0)
            & (
                (radsat & qa_radsat_bad_mask(scene.platform))
                == 0
            )
        )

        water = (qa & QA_WATER) != 0

        centre_clear = bool(clear[centre_r, centre_c])
        centre_water = bool(water[centre_r, centre_c])

        results.append({
            "sample_id": sid,
            "scene_id": scene_id,
            "scene_date": scene_date.isoformat(),
            "window_shape": str(qa.shape),
            "centre_row": centre_r,
            "centre_col": centre_c,
            "centre_clear": centre_clear,
            "centre_qa_water": centre_water,
            "window_clear_fraction": float(clear.mean()),
            "window_qa_water_fraction_all": (
                float(water[clear].mean())
                if clear.any()
                else np.nan
            ),
            "window_qa_water_pixels": int((water & clear).sum()),
            "window_clear_pixels": int(clear.sum()),
            "stored_water_fraction": float(item["water_fraction"]),
            "stored_NDWI": float(item["NDWI"]),
            "stored_MNDWI": float(item["MNDWI"]),
        })

finally:
    cache.close()


# ---------------------------------------------------------
# 3. Print and save diagnostic results
# ---------------------------------------------------------

out = pd.DataFrame(results)

print("\nCENTRE PIXEL VS WINDOW")

if out.empty:
    print("No diagnostic results were produced.")
else:
    print(out.to_string(index=False))

    print("\nSUMMARY")
    print("Rows:", len(out))
    print("Centre pixel clear:", int(out["centre_clear"].sum()))
    print("Centre pixel QA-water:", int(out["centre_qa_water"].sum()))

    print(
        "Window QA-water mean:",
        round(out["window_qa_water_fraction_all"].mean(), 4),
    )

    print(
        "Centre water but window fraction zero:",
        int(
            (
                out["centre_qa_water"]
                & out["window_qa_water_fraction_all"].eq(0)
            ).sum()
        ),
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT, index=False)

    print("\nSaved:", OUTPUT)
