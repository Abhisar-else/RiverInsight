"""
RiverInsight: remaining source downloader / feature extractor.

CWC: downloads official NWIC CSV resources with SSL verification enabled.
Landsat + TerraClimate: extracts values for rows in a sample CSV using Google Earth Engine.

Sample CSV required for --gee:
sample_id,sample_date,latitude,longitude

Install:
  python -m pip install pandas requests earthengine-api

Earth Engine setup:
  earthengine authenticate
  Then pass your Google Cloud project ID with --ee-project YOUR_PROJECT_ID

Examples:
  python download_remaining_data.py --cwc
  python download_remaining_data.py --gee --samples data/processed/samples/combined_samples.csv --ee-project YOUR_PROJECT_ID
  python download_remaining_data.py --all --samples data/processed/samples/combined_samples.csv --ee-project YOUR_PROJECT_ID

This script deliberately does NOT bypass SSL certificate checks. If NWIC's
certificate is expired, CWC will remain pending until the portal certificate
is fixed. Landsat/TerraClimate are extracted per sample location/date, not
downloaded as one global file.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CWC_DIR = RAW / "india_cwc"
LANDSAT_DIR = RAW / "landsat"
TERRA_DIR = RAW / "terraclimate"
MANIFEST_PATH = RAW / "remaining_download_manifest.json"

CWC_FILES = {
    "swq_chemical_1961_2020.csv": "https://nwdp.nwic.gov.in/dataset/4e4c6fcc-6f5a-4a7f-822c-a101581e4767/resource/d6389840-2b65-48a8-b29f-0ae3c2045d40/download/swq_manual_chemical_parameters_cwc_ap_1961_2020.csv",
    "swq_chemical_2021_2025.csv": "https://nwdp.nwic.gov.in/dataset/4e4c6fcc-6f5a-4a7f-822c-a101581e4767/resource/b984b7a9-958b-4d46-8f6d-02ccbc8afdcf/download/swq_chemical_parameter_manual_cwc_ap_2021_2025.csv",
    "swq_physical_1961_2020.csv": "https://nwdp.nwic.gov.in/dataset/76963a16-8fce-4459-afd9-ffa6c2455396/resource/a8b02547-0b97-4775-a0ce-3bc7f2c86fd6/download/swq_manual_physical_parameters_cwc_ap_1961_2020.csv",
    "swq_physical_2021_2025.csv": "https://nwdp.nwic.gov.in/dataset/76963a16-8fce-4459-afd9-ffa6c2455396/resource/3f8f798f-b3e0-4caa-a34e-6ba2ea4d7eb2/download/swq_physical_parameter_manual_cwc_ap_2021_2025.csv",
}


def load_manifest():
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"generated_by": "download_remaining_data.py", "files": {}}


def save_manifest(manifest):
    RAW.mkdir(parents=True, exist_ok=True)
    manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def download_cwc(manifest):
    CWC_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in CWC_FILES.items():
        dest = CWC_DIR / filename
        key = f"india_cwc/{filename}"
        if dest.exists() and dest.stat().st_size:
            print(f"[exists] {key} ({dest.stat().st_size:,} bytes)")
            continue
        print(f"[download] {key}")
        temp = dest.with_suffix(dest.suffix + ".part")
        try:
            with requests.get(url, stream=True, timeout=(20, 120),
                              headers={"User-Agent": "RiverInsight-Research/1.0"},
                              verify=True) as response:
                response.raise_for_status()
                total = 0
                with temp.open("wb") as out:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            out.write(chunk)
                            total += len(chunk)
            if total == 0:
                raise RuntimeError("Empty response")
            temp.replace(dest)
            manifest["files"][key] = {"status": "downloaded", "url": url, "size": total}
            print(f"  [ok] {total:,} bytes")
        except requests.exceptions.SSLError as exc:
            temp.unlink(missing_ok=True)
            manifest["files"][key] = {"status": "failed_tls", "url": url, "message": str(exc)}
            print("  [TLS ERROR] NWIC certificate validation failed. SSL checks were NOT disabled.")
        except Exception as exc:
            temp.unlink(missing_ok=True)
            manifest["files"][key] = {"status": "failed", "url": url, "message": str(exc)}
            print(f"  [failed] {type(exc).__name__}: {exc}")
        save_manifest(manifest)


def extract_gee(samples_path, project):
    try:
        import ee
    except ImportError:
        raise SystemExit("Install Earth Engine: python -m pip install earthengine-api")

    samples_path = Path(samples_path)
    if not samples_path.is_absolute():
        samples_path = ROOT / samples_path
    if not samples_path.exists():
        raise SystemExit(
            f"Sample table not found: {samples_path}\n"
            "Create the combined table first with sample_id, sample_date, latitude, longitude."
        )

    df = pd.read_csv(samples_path)
    required = {"sample_date", "latitude", "longitude"}
    if not required.issubset(df.columns):
        raise SystemExit(f"CSV must contain columns: {sorted(required)}")
    if "sample_id" not in df:
        df["sample_id"] = [f"sample_{i+1}" for i in range(len(df))]
    df["sample_date"] = pd.to_datetime(df["sample_date"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["sample_date", "latitude", "longitude"])
    if len(df) > 1000:
        raise SystemExit("This simple per-point version is limited to 1,000 rows; use batch exports for larger tables.")

    try:
        ee.Initialize(project=project) if project else ee.Initialize()
    except Exception as exc:
        raise SystemExit(f"Earth Engine initialization failed. Run 'earthengine authenticate'. Details: {exc}")

    landsat = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").merge(
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
    )
    terra = ee.ImageCollection("IDAHO_EPSCOR/TERRACLIMATE")
    landsat_rows, terra_rows = [], []
    LANDSAT_DIR.mkdir(parents=True, exist_ok=True)
    TERRA_DIR.mkdir(parents=True, exist_ok=True)

    def prep_landsat(image):
        qa = image.select("QA_PIXEL")
        mask = qa.bitwiseAnd(1 << 2).eq(0).And(
            qa.bitwiseAnd(1 << 3).eq(0)).And(qa.bitwiseAnd(1 << 4).eq(0))
        mask = mask.And(image.select("QA_RADSAT").eq(0))
        optical = image.select(["SR_B3", "SR_B4", "SR_B5", "SR_B6"]).multiply(0.0000275).add(-0.2)
        return image.addBands(optical, overwrite=True).updateMask(mask)

    for i, row in enumerate(df.itertuples(index=False), 1):
        sid = str(row.sample_id)
        dt = pd.Timestamp(row.sample_date)
        point = ee.Geometry.Point([float(row.longitude), float(row.latitude)])
        start = (dt - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        end = (dt + pd.Timedelta(days=31)).strftime("%Y-%m-%d")

        lc = landsat.filterBounds(point).filterDate(start, end).map(prep_landsat)
        image_count = lc.size().getInfo()
        image = lc.median()
        green, red = image.select("SR_B3"), image.select("SR_B4")
        nir, swir = image.select("SR_B5"), image.select("SR_B6")
        indices = ee.Image.cat([
            nir.subtract(red).divide(nir.add(red)).rename("NDVI"),
            green.subtract(nir).divide(green.add(nir)).rename("NDWI"),
            green.subtract(swir).divide(green.add(swir)).rename("MNDWI"),
            red.subtract(green).divide(red.add(green)).rename("NDTI"),
        ])
        lv = indices.reduceRegion(ee.Reducer.mean(), point, 30, maxPixels=1000000).getInfo()
        landsat_rows.append({"sample_id": sid, "sample_date": dt.date().isoformat(),
                             "landsat_images_in_window": image_count, **(lv or {})})

        month_start = dt.to_period("M").start_time.strftime("%Y-%m-%d")
        month_end = (dt.to_period("M") + 1).start_time.strftime("%Y-%m-%d")
        ti = terra.filterDate(month_start, month_end).first()
        tv = ti.reduceRegion(ee.Reducer.first(), point, 4638, maxPixels=1000000).getInfo()
        terra_rows.append({"sample_id": sid, "sample_date": dt.date().isoformat(), **(tv or {})})
        print(f"[{i}/{len(df)}] extracted {sid}")
        time.sleep(0.1)

    pd.DataFrame(landsat_rows).to_csv(LANDSAT_DIR / "landsat_features.csv", index=False)
    pd.DataFrame(terra_rows).to_csv(TERRA_DIR / "terraclimate_features.csv", index=False)
    print(f"[ok] {LANDSAT_DIR / 'landsat_features.csv'}")
    print(f"[ok] {TERRA_DIR / 'terraclimate_features.csv'}")
    print("Check missing pixels, image dates, units and scale factors before modelling.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cwc", action="store_true", help="Download India CWC files")
    parser.add_argument("--gee", action="store_true", help="Extract Landsat and TerraClimate")
    parser.add_argument("--all", action="store_true", help="Run both CWC and Earth Engine extraction")
    parser.add_argument("--samples", default="data/processed/samples/combined_samples.csv")
    parser.add_argument("--ee-project", default="")
    args = parser.parse_args()
    if not (args.cwc or args.gee or args.all):
        parser.error("Choose --cwc, --gee, or --all")
    manifest = load_manifest()
    if args.cwc or args.all:
        download_cwc(manifest)
    if args.gee or args.all:
        extract_gee(args.samples, args.ee_project)
    save_manifest(manifest)


if __name__ == "__main__":
    main()
