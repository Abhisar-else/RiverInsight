
from pathlib import Path
import pandas as pd

ROOT = Path(r"D:\data\external\EY-AI-and-Data-Challenge")

files = {
    "water": "water_quality_training_dataset.csv",
    "landsat": "landsat_features_training.csv",
    "climate": "terraclimate_features_training.csv",
}

dfs = {
    name: pd.read_csv(ROOT / filename)
    for name, filename in files.items()
}

KEYS = ["Latitude", "Longitude", "Sample Date"]

# Normalize date strings before comparing keys
for name, df in dfs.items():
    df["Sample Date"] = pd.to_datetime(
        df["Sample Date"],
        format="%d-%m-%Y",
        errors="coerce"
    )

    print(f"\n{name.upper()}")
    print("Rows:", len(df))
    print("Invalid dates:", df["Sample Date"].isna().sum())
    print("Duplicate location/date keys:", df.duplicated(KEYS).sum())

# Compare every row's location and date
reference = dfs["water"][KEYS].reset_index(drop=True)

for name in ["landsat", "climate"]:
    candidate = dfs[name][KEYS].reset_index(drop=True)

    print(f"\nWATER vs {name.upper()}")
    print("Same number of rows:", len(reference) == len(candidate))
    print("Same row order and keys:", reference.equals(candidate))

# Target statistics
print("\nTARGET STATISTICS")
print(
    dfs["water"][
        [
            "Total Alkalinity",
            "Electrical Conductance",
            "Dissolved Reactive Phosphorus",
        ]
    ].describe().round(3)
)

# Missing satellite observations
print("\nLANDSAT MISSING VALUES")
print(dfs["landsat"].isna().sum())

# Validation alignment
validation_files = [
    "landsat_features_validation.csv",
    "terraclimate_features_validation.csv",
    "submission_template.csv",
]

validation = [
    pd.read_csv(ROOT / filename)
    for filename in validation_files
]

validation_keys = validation[0][KEYS].copy()

print("\nVALIDATION ALIGNMENT")
for filename, df in zip(validation_files[1:], validation[1:]):
    print(
        filename,
        "matches:",
        validation_keys.equals(df[KEYS])
    )

print("\nVerification complete.")
