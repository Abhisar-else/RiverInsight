from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

from extract_features import (
    LandsatConfig,
    open_stac,
    stac_searcher,
    QA_BAD,
    QA_WATER,
    qa_radsat_bad_mask,
)

SAMPLES = Path("data/processed/samples/ey_landsat_pilot_55_l8.csv")
FIGURE = Path("reports/figures/landsat_scene_context_5_samples.png")
METRICS = Path("reports/metrics/landsat_scene_context_5_sample_metrics.csv")

TARGETS = {
    "7893": ("LC08_L2SP_175084_20150701_02_T1", date(2015, 7, 1)),
    "8105": ("LC08_L2SP_175083_20130929_02_T1", date(2013, 9, 29)),
    "4413": ("LC08_L2SP_170076_20130809_02_T1", date(2013, 8, 9)),
    "5798": ("LC08_L2SP_177080_20140423_02_T1", date(2014, 4, 23)),
    "8863": ("LC08_L2SP_171079_20150907_02_T1", date(2015, 9, 7)),
}

HALF_PIXELS = 30


def stretch(array):
    array = np.asarray(array, dtype=float)
    valid = np.isfinite(array)
    if not valid.any():
        return np.zeros(array.shape, dtype=float)
    low, high = np.nanpercentile(array[valid], [2, 98])
    if high <= low:
        return np.zeros(array.shape, dtype=float)
    return np.clip((array - low) / (high - low), 0, 1)


def rgb(red, green, blue):
    return np.dstack([stretch(red), stretch(green), stretch(blue)])


def norm_diff(a, b):
    denominator = a + b
    result = np.full(a.shape, np.nan, dtype=float)
    valid = np.isfinite(denominator) & (np.abs(denominator) > 1e-10)
    np.divide(a - b, denominator, out=result, where=valid)
    return result


def median_or_nan(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else np.nan


def main():
    samples = pd.read_csv(SAMPLES)
    samples["sample_id"] = samples["sample_id"].astype(str)

    client = open_stac()
    cfg = LandsatConfig(platforms=("landsat-8",))
    search = stac_searcher(client, cfg)

    # Columns: true colour, vegetation false colour, SWIR,
    # QA mask, NDWI, MNDWI, NDVI.
    fig, axes = plt.subplots(
        len(TARGETS), 7,
        figsize=(23, 17),
        constrained_layout=True,
        squeeze=False,
    )

    metric_rows = []
    asset_names = [
        "red", "green", "blue", "nir08",
        "swir16", "qa_pixel", "qa_radsat",
    ]

    for row, (sample_id, (expected_scene, scene_date)) in enumerate(
        TARGETS.items()
    ):
        sample = samples.loc[samples["sample_id"].eq(sample_id)]
        if len(sample) != 1:
            raise ValueError(
                f"Sample {sample_id}: expected one row, found {len(sample)}"
            )

        sample = sample.iloc[0]
        lat = float(sample["Latitude"])
        lon = float(sample["Longitude"])
        sample_date = pd.to_datetime(sample["Sample Date"]).date()

        scenes = search(lat, lon, scene_date, scene_date)
        matches = [s for s in scenes if s.id == expected_scene]
        if len(matches) != 1:
            raise RuntimeError(
                f"{sample_id}: expected scene {expected_scene}; "
                f"found {[s.id for s in scenes]}"
            )

        scene = matches[0]
        datasets = {
            name: rasterio.open(scene.assets[name])
            for name in asset_names
        }

        try:
            reference = datasets["red"]
            xs, ys = transform(
                "EPSG:4326", reference.crs, [lon], [lat]
            )
            centre_row, centre_col = reference.index(xs[0], ys[0])

            r0 = max(0, centre_row - HALF_PIXELS)
            r1 = min(reference.height, centre_row + HALF_PIXELS + 1)
            c0 = max(0, centre_col - HALF_PIXELS)
            c1 = min(reference.width, centre_col + HALF_PIXELS + 1)
            window = Window(c0, r0, c1 - c0, r1 - r0)

            arrays = {
                name: ds.read(1, window=window)
                for name, ds in datasets.items()
            }

            shapes = {a.shape for a in arrays.values()}
            if len(shapes) != 1:
                raise RuntimeError(f"{sample_id}: band shapes differ: {shapes}")

            sr = {
                name: arrays[name].astype(float) * 0.0000275 - 0.2
                for name in ["red", "green", "blue", "nir08", "swir16"]
            }

            qa = arrays["qa_pixel"].astype(np.uint16)
            radsat = arrays["qa_radsat"].astype(np.uint16)

            # Match the production clear mask, including saturation.
            clear = (
                ((qa & QA_BAD) == 0)
                & ((radsat & qa_radsat_bad_mask(scene.platform)) == 0)
            )
            water = clear & ((qa & QA_WATER) != 0)

            # Require all four index bands to have nonzero DNs.
            spectral_valid = (
                clear
                & (arrays["green"] != 0)
                & (arrays["red"] != 0)
                & (arrays["nir08"] != 0)
                & (arrays["swir16"] != 0)
            )

            ndwi = norm_diff(sr["green"], sr["nir08"])
            mndwi = norm_diff(sr["green"], sr["swir16"])
            ndvi = norm_diff(sr["nir08"], sr["red"])

            valid = spectral_valid & np.isfinite(ndwi) & np.isfinite(mndwi) & np.isfinite(ndvi)

            indices = {
                "NDWI": ndwi,
                "MNDWI": mndwi,
                "NDVI": ndvi,
            }

            row_data = {
                "sample_id": sample_id,
                "scene_id": scene.id,
                "scene_date": scene_date.isoformat(),
                "sample_date": sample_date.isoformat(),
                "scene_days_before_sample": (sample_date - scene_date).days,
                "window_rows": qa.shape[0],
                "window_cols": qa.shape[1],
                "clear_pixels": int(clear.sum()),
                "QA_water_pixels": int(water.sum()),
                "QA_water_fraction_clear": (
                    float(water.sum() / clear.sum()) if clear.any() else np.nan
                ),
                "valid_index_pixels": int(valid.sum()),
            }

            for name, index in indices.items():
                row_data[f"{name}_QA_water_median"] = median_or_nan(
                    index[water & valid]
                )
                row_data[f"{name}_nonwater_median"] = median_or_nan(
                    index[(clear & ~water) & valid]
                )
                row_data[f"{name}_QA_water_positive_fraction"] = (
                    float(np.mean(index[water & valid] > 0))
                    if np.any(water & valid) else np.nan
                )

            metric_rows.append(row_data)

            print(
                f"\n{sample_id}: {scene.id} | "
                f"sample date {sample_date} | "
                f"scene {scene_date} | "
                f"clear {clear.sum()}/{clear.size} | "
                f"QA-water {water.sum()}"
            )

            centre_x = centre_col - c0
            centre_y = centre_row - r0

            composites = [
                ("True colour", rgb(sr["red"], sr["green"], sr["blue"])),
                ("NIR/R/G", rgb(sr["nir08"], sr["red"], sr["green"])),
                ("SWIR1/NIR/R", rgb(sr["swir16"], sr["nir08"], sr["red"])),
            ]

            for col, (title, image) in enumerate(composites):
                ax = axes[row, col]
                ax.imshow(image, origin="upper")
                if water.any():
                    ax.contour(
                        water.astype(float),
                        levels=[0.5],
                        colors="cyan",
                        linewidths=0.8,
                        origin="upper",
                    )
                ax.scatter(
                    centre_x, centre_y,
                    marker="x", color="red", s=65, linewidths=1.8,
                )
                ax.set_title(title)

            ax = axes[row, 3]
            ax.imshow(clear.astype(float), cmap="gray", vmin=0, vmax=1)
            if water.any():
                ax.contour(
                    water.astype(float),
                    levels=[0.5],
                    colors="cyan",
                    linewidths=0.8,
                )
            ax.scatter(centre_x, centre_y, marker="x", color="red", s=65)
            ax.set_title("Clear + QA water")

            for col, (name, index) in enumerate(indices.items(), start=4):
                ax = axes[row, col]
                displayed = np.ma.masked_where(~(valid), index)
                im = ax.imshow(
                    displayed,
                    cmap="RdYlBu",
                    vmin=-1,
                    vmax=1,
                    origin="upper",
                )
                if water.any():
                    ax.contour(
                        water.astype(float),
                        levels=[0.5],
                        colors="black",
                        linewidths=0.8,
                        origin="upper",
                    )
                ax.scatter(
                    centre_x, centre_y,
                    marker="x", color="black", s=65,
                )
                ax.set_title(name)
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

            axes[row, 0].set_ylabel(
                f"{sample_id}\n{scene_date}\n"
                f"{(sample_date - scene_date).days}d before sample"
            )

        finally:
            for ds in datasets.values():
                ds.close()

    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    METRICS.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(FIGURE, dpi=180, bbox_inches="tight")
    plt.close(fig)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(METRICS, index=False)

    print("\n========== FIVE-SAMPLE METRICS ==========")
    print(metrics.to_string(index=False))
    print("\nSaved figure:", FIGURE)
    print("Saved metrics:", METRICS)
    print("Inspection only; production extraction was not modified.")


if __name__ == "__main__":
    main()
