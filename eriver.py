
from pathlib import Path
import pandas as pd

BASE_DIR = Path(r"D:\data\external\EY-AI-and-Data-Challenge")

print("Searching for CSV files...")

if not BASE_DIR.exists():
    print("ERROR: data/external folder does not exist.")
    raise SystemExit(1)

csv_files = list(BASE_DIR.rglob("*.csv"))

if not csv_files:
    print("No CSV files found under:", BASE_DIR.resolve())
    print("\nAvailable directories:")

    for folder in BASE_DIR.iterdir():
        if folder.is_dir():
            print("-", folder.name)

    raise SystemExit(0)

print(f"\nFound {len(csv_files)} CSV files.")

for file in csv_files:
    print("\n" + "=" * 65)
    print("FILE:", file)
    print("SIZE:", round(file.stat().st_size / (1024 * 1024), 2), "MB")

    try:
        df = pd.read_csv(file, low_memory=False)

        print("Rows:", len(df))
        print("Columns:", len(df.columns))
        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nMissing values:")
        print(
            df.isna().sum()
            .sort_values(ascending=False)
            .head(15)
        )

        print("\nFirst 3 rows:")
        print(df.head(3).to_string(index=False))

    except Exception as error:
        print("Could not read:", error)
