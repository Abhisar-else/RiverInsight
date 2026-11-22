from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\data\external\EY-AI-and-Data-Challenge")
OUTPUT = Path(r"D:\RiverInsight\data\processed\samples")

OUTPUT.mkdir(parents=True, exist_ok=True)

# Load the original datasets
water = pd.read_csv(ROOT / "water_quality_training_dataset.csv")
landsat = pd.read_csv(ROOT / "landsat_features_training.csv")
climate = pd.read_csv(ROOT / "terraclimate_features_training.csv")

KEYS = ["Latitude", "Longitude", "Sample Date"]

# Confirm that all datasets have identical keys and row order
for name, df in [("Landsat", landsat), ("Climate", climate)]:
    if not water[KEYS].equals(df[KEYS]):
        raise ValueError(f"{name} keys/order do not match water-quality data.")

# Check whether missing Landsat values occur on the same rows
landsat_features = [
    "nir", "green", "swir16", "swir22", "NDMI", "MNDWI"
]

missing_masks = landsat[landsat_features].isna()

print("MISSING LANDSAT ANALYSIS")
print("Rows with any missing Landsat feature:",
      missing_masks.any(axis=1).sum())
print("Rows with all six features missing:",
      missing_masks.all(axis=1).sum())
print("Rows with partially missing features:",
      (missing_masks.any(axis=1) & ~missing_masks.all(axis=1)).sum())

# Combine without duplicating the location/date columns
combined = pd.concat(
    [
        water.reset_index(drop=True),
        landsat.drop(columns=KEYS).reset_index(drop=True),
        climate.drop(columns=KEYS).reset_index(drop=True),
    ],
    axis=1
)

# Parse dates
combined["Sample Date"] = pd.to_datetime(
    combined["Sample Date"],
    format="%d-%m-%Y"
)

# Final integrity checks
assert len(combined) == 9319
assert combined[KEYS].equals(water.assign(
    **{"Sample Date": pd.to_datetime(water["Sample Date"],
                                     format="%d-%m-%Y")}
)[KEYS].assign(
    **{"Sample Date": pd.to_datetime(combined["Sample Date"])}
))

# Save the processed dataset
output_file = OUTPUT / "ey_training_merged.csv"
combined.to_csv(output_file, index=False)

print("\nCOMBINED DATASET")
print("Rows:", len(combined))
print("Columns:", len(combined.columns))
print("Missing values by column:")
print(combined.isna().sum())
print("\nSaved to:", output_file)