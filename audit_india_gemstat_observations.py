from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
import json

root = Path("data/raw/gemstat/GFQA_v3")
out = Path("data/processed/india_gemstat_audit")
out.mkdir(parents=True, exist_ok=True)

meta = pd.read_csv(
    root / "GEMStat_station_metadata.csv",
    encoding="cp1252",
    low_memory=False
)

meta["GEMS Station Number"] = (
    meta["GEMS Station Number"].astype("string").str.strip()
)
meta["Country Name"] = (
    meta["Country Name"].astype("string").str.strip()
)

india = meta[
    meta["Country Name"].str.casefold().eq("india")
].copy()

india_ids = set(india["GEMS Station Number"].dropna())

print("\n========== INDIA STATION METADATA ==========")
print("India metadata rows:", len(india))
print("Unique Indian station IDs:", len(india_ids))
print("Duplicate station metadata rows:",
      int(india["GEMS Station Number"].duplicated().sum()))
print("Valid coordinate rows:",
      int((
          pd.to_numeric(india["Latitude"], errors="coerce").between(-90, 90)
          & pd.to_numeric(india["Longitude"], errors="coerce").between(-180, 180)
      ).sum()))

files = {
    "Alkalinity.csv": ["Alk-Tot", "Alk-Phen"],
    "Electrical_Conductance.csv": [],
    "Phosphorus.csv": [],
}

summary = []

for filename, expected_codes in files.items():
    path = root / filename
    if not path.exists():
        print("MISSING:", path)
        continue

    total_india_rows = 0
    all_india_stations = set()
    code_counts = Counter()
    code_stations = defaultdict(set)
    code_rows = Counter()
    unit_counts = defaultdict(Counter)
    date_min = None
    date_max = None

    print(f"\n========== {filename} ==========")

    for chunk in pd.read_csv(
        path,
        encoding="cp1252",
        chunksize=100000,
        low_memory=False,
        dtype={"GEMS Station Number": "string",
               "Parameter Code": "string"}
    ):
        chunk["GEMS Station Number"] = (
            chunk["GEMS Station Number"].str.strip()
        )
        chunk["Parameter Code"] = chunk["Parameter Code"].str.strip()

        matched = chunk[
            chunk["GEMS Station Number"].isin(india_ids)
        ].copy()

        total_india_rows += len(matched)
        all_india_stations.update(
            matched["GEMS Station Number"].dropna().tolist()
        )

        counts = matched["Parameter Code"].value_counts(dropna=False)
        code_counts.update(counts.to_dict())

        for code, group in matched.groupby("Parameter Code", dropna=False):
            code_rows[str(code)] += len(group)
            code_stations[str(code)].update(
                group["GEMS Station Number"].dropna().tolist()
            )
            if "Unit" in group:
                unit_counts[str(code)].update(
                    group["Unit"].fillna("<missing>").astype(str).tolist()
                )

        if "Sample Date" in matched and len(matched):
            dates = pd.to_datetime(matched["Sample Date"], errors="coerce")
            if dates.notna().any():
                low, high = dates.min(), dates.max()
                date_min = low if date_min is None else min(date_min, low)
                date_max = high if date_max is None else max(date_max, high)

    print("Indian observation rows:", f"{total_india_rows:,}")
    print("Unique Indian stations with any parameter:",
          f"{len(all_india_stations):,}")
    print("\nParameter counts (correctly accumulated):")

    for code, count in code_counts.most_common():
        print(
            f"  {code}: {count:,} rows, "
            f"{len(code_stations[str(code)]):,} stations"
        )
        if str(code) in expected_codes:
            print("    TARGET CANDIDATE")
        if unit_counts[str(code)]:
            print("    Units:", dict(unit_counts[str(code)].most_common(10)))

    print("Date range:", date_min, "to", date_max)

    summary.append({
        "file": filename,
        "india_rows": total_india_rows,
        "india_unique_stations": len(all_india_stations),
        "parameter_counts": dict(code_counts),
        "parameter_station_counts": {
            code: len(stations)
            for code, stations in code_stations.items()
        },
        "date_min": str(date_min) if date_min is not None else None,
        "date_max": str(date_max) if date_max is not None else None,
    })

summary_path = out / "india_gemstat_parameter_audit.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("\n========== AUDIT COMPLETE ==========")
print("Saved:", summary_path)
print("No source data changed. No values were averaged or imputed.")
