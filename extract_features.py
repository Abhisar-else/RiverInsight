#!/usr/bin/env python3
"""Sample-level Landsat and TerraClimate features for RiverInsight (sources 5 and 6 of the checklist).

Neither source is a file download. For every water-quality sample (latitude, longitude, date) this
script reads the matching Landsat pixels and TerraClimate grid cell from Microsoft Planetary Computer
and writes one feature row per sample. Raw intermediates go to data/raw/<source>/, final tables to
data/processed/. Re-runs resume; nothing is rebuilt unless you pass --redo.

Run from the repository root, in this order:

    pip install -r requirements-extract.txt
    python extract_features.py index                  # sample list from the WQP download
    python extract_features.py check                  # libraries installed? services reachable?
    python extract_features.py landsat --limit 10     # try a few samples first
    python extract_features.py landsat
    python extract_features.py terraclimate

Date rules: Landsat uses the most recent clear scene on or before the sample date (never a later
one). TerraClimate uses the calendar month of the sample date. The Planetary Computer copy of
TerraClimate ends in 2021-12, so later samples are marked after_coverage, not filled.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
LANDSAT_COLLECTION = "landsat-c2-l2"
# checklist band name -> Planetary Computer asset
LANDSAT_BANDS = {"SR_B2": "blue", "SR_B3": "green", "SR_B4": "red",
                 "SR_B5": "nir08", "SR_B6": "swir16", "SR_B7": "swir22"}
LANDSAT_SCALE, LANDSAT_OFFSET = 0.0000275, -0.2      # surface reflectance = DN * scale + offset
QA_BAD = 0b111111      # QA_PIXEL bits 0-5: fill, dilated cloud, cirrus, cloud, cloud shadow, snow/ice
QA_FILL = 1 << 0       # no image data (the empty collar of a scene)
QA_WATER = 1 << 7
MAX_CONSECUTIVE_ERRORS = 10

def qa_radsat_bad_mask(platform: str) -> int:
    """QA_RADSAT bits to exclude for the reflectance bands used here."""
    platform = platform.lower()

    if platform in ("landsat-8", "landsat-9"):
        # Selected bands: SR_B2 through SR_B7.
        # Also exclude terrain-occluded pixels (bit 11).
        bad_bits = (*range(1, 7), 11)

    elif platform in ("landsat-5", "landsat-7"):
        # Selected bands: SR_B1, SR_B2, SR_B3, SR_B4, SR_B5, SR_B7.
        # Also exclude dropped pixels (bit 9).
        bad_bits = (*range(0, 5), 6, 9)

    else:
        raise ValueError(f"Unsupported Landsat platform for QA_RADSAT: {platform}")

    return sum(1 << bit for bit in bad_bits)

# checklist (Earth Engine) name -> Planetary Computer variable, and units
TERRACLIMATE_VARS = {"pr": "ppt", "tmmx": "tmax", "tmmn": "tmin", "aet": "aet", "pet": "pet",
                     "def": "def", "soil": "soil", "pdsi": "pdsi"}
TERRACLIMATE_UNITS = {"pr": "mm", "tmmx": "degC", "tmmn": "degC", "aet": "mm", "pet": "mm",
                      "def": "mm", "soil": "mm", "pdsi": "unitless"}
TERRACLIMATE_DEFAULT = ["pr", "tmmx", "tmmn", "aet", "pet", "pdsi"]
UNCHUNKED_BLOCK = (12, 128, 128)     # (time, lat, lon) read size when a store reports no chunk shape

SAMPLE_INDEX = Path("processed") / "samples" / "sample_index.csv"
INDEX_FIELDS = ["sample_id", "source", "station_id", "latitude", "longitude", "sample_date", "n_results"]
LANDSAT_FIELDS = (["sample_id", "sample_date", "latitude", "longitude", "status", "scene_id", "scene_date",
                   "days_before", "platform", "scene_cloud_pct", "n_pixels", "n_clear_pixels",
                   "clear_fraction", "water_fraction"] + list(LANDSAT_BANDS) + ["NDWI", "MNDWI", "NDVI", "note"])
LANDSAT_LOG_FIELDS = ["sample_id", "scene_id", "scene_date", "platform", "scene_cloud_pct",
                      "clear_fraction", "outcome"]

# Column names of the Water Quality Portal downloads (WQX3 first, legacy second), then a pattern.
WQP_COLUMNS = {
    "station": (("Location_Identifier", "MonitoringLocationIdentifier"), r"location.*identifier"),
    "latitude": (("Location_Latitude", "LatitudeMeasure"), r"latitude"),
    "longitude": (("Location_Longitude", "LongitudeMeasure"), r"longitude"),
    "date": (("Activity_StartDate", "ActivityStartDate", "Activity_StartDateTime", "ActivityStartDateTime"),
             r"activity.*start.*date"),
}
OPTION_FOR = {"station": "--station-col", "latitude": "--lat-col", "longitude": "--lon-col", "date": "--date-col"}


# ---------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------

def say(message: str = "") -> None:
    try:
        print(message, flush=True)
    except UnicodeEncodeError:  # e.g. a Windows console showing text from a server's error page
        print(message.encode("ascii", "replace").decode("ascii"), flush=True)


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_float(text) -> float | None:
    try:
        value = float(str(text).strip())
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def valid_coords(lat: float | None, lon: float | None) -> bool:
    return (lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180
            and not (lat == 0 and lon == 0))


def parse_day(text, fmt: str | None = None) -> date | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return datetime.strptime(text, fmt).date() if fmt else date.fromisoformat(text[:10])
    except ValueError:
        return None


def cell(value) -> str:
    """CSV text for a value. A missing number stays empty: it is never written as 0."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return ""
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def csv_columns(path: Path) -> list[str]:
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        return next(csv.reader(fh), [])


def iter_rows(path: Path):
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        yield from csv.DictReader(fh)


def write_csv(path: Path, fields: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def preview(columns: list[str], limit: int = 30) -> str:
    more = f", ... (+{len(columns) - limit} more)" if len(columns) > limit else ""
    return ", ".join(columns[:limit]) + more


def word_for(counts: Counter, total: int) -> str:
    """Tracker word from the checklist: Downloaded / Partial / Failed / Not started."""
    ok = counts.get("ok", 0)
    if not sum(counts.values()):
        return "Not started"
    return "Downloaded" if ok == total else "Partial" if ok else "Failed"


# ---------------------------------------------------------------------------------------
# Samples (what the extractors read) and the index that creates them
# ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Sample:
    id: str
    lat: float
    lon: float
    day: date


def load_samples(path: Path, id_col: str, lat_col: str, lon_col: str, date_col: str,
                 date_fmt: str | None = None) -> tuple[list[Sample], Counter]:
    if not path.exists():
        raise SystemExit(f"error: {path} not found. Run 'python extract_features.py index' first, "
                         "or point --samples at your own CSV.")
    columns = csv_columns(path)
    missing = [c for c in (id_col, lat_col, lon_col, date_col) if c not in columns]
    if missing:
        raise SystemExit(f"error: {path.name} has no column {', '.join(missing)}. Columns: {preview(columns)}. "
                         "Use --id-col, --lat-col, --lon-col and --date-col.")
    samples, seen, skipped = [], set(), Counter()
    for row in iter_rows(path):
        sid = (row[id_col] or "").strip()
        lat, lon, day = to_float(row[lat_col]), to_float(row[lon_col]), parse_day(row[date_col], date_fmt)
        if not sid:
            skipped["without an id"] += 1
        elif sid in seen:
            skipped["duplicate ids"] += 1
        elif not valid_coords(lat, lon):
            skipped["with bad coordinates"] += 1
        elif day is None:
            skipped["with an unreadable date"] += 1
        else:
            seen.add(sid)
            samples.append(Sample(sid, lat, lon, day))
    return samples, skipped


def samples_from_args(args) -> list[Sample]:
    path = Path(args.samples) if args.samples else Path(args.data) / SAMPLE_INDEX
    samples, skipped = load_samples(path, args.id_col, args.lat_col, args.lon_col, args.date_col, args.date_format)
    if skipped:
        say("Skipped rows: " + ", ".join(f"{n} {why}" for why, n in skipped.items()))
    if not samples:
        raise SystemExit(f"error: no usable samples in {path}")
    return samples


def pick_column(columns: list[str], role: str, explicit: str | None, path: Path, presets: dict,
                required: bool = True) -> str | None:
    """The column that holds `role`. Exits, listing the columns, when it cannot tell which one."""
    lowered = {c.lower(): c for c in columns}
    if explicit:
        if explicit.lower() in lowered:
            return lowered[explicit.lower()]
        if not required:
            return None
        raise SystemExit(f"error: {path.name} has no column '{explicit}'. Columns: {preview(columns)}")
    names, pattern = presets.get(role, ((), None))
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    hits = [c for c in columns if pattern and re.search(pattern, c, re.I)]
    if len(hits) == 1:
        return hits[0]
    if not required:
        return None
    why = f"several columns could be it ({', '.join(hits[:8])})" if hits else "no column looks like it"
    raise SystemExit(f"error: cannot tell which column of {path.name} holds the {role}: {why}. "
                     f"Pass {OPTION_FOR[role]} NAME. Columns: {preview(columns)}")


def build_index(source: str, results: Path, sites: Path | None, explicit: dict, date_fmt: str | None,
                presets: dict) -> tuple[list[dict], Counter]:
    """One record per (station, date). Coordinates come from the sites file when there is one."""
    columns = csv_columns(results)
    c_station = pick_column(columns, "station", explicit.get("station"), results, presets)
    c_date = pick_column(columns, "date", explicit.get("date"), results, presets)
    own_lat = pick_column(columns, "latitude", explicit.get("latitude"), results, presets, required=sites is None)
    own_lon = pick_column(columns, "longitude", explicit.get("longitude"), results, presets, required=sites is None)

    known: dict[str, tuple[float, float]] = {}
    if sites is not None:
        site_cols = csv_columns(sites)
        s_station = pick_column(site_cols, "station", explicit.get("station"), sites, presets)
        s_lat = pick_column(site_cols, "latitude", explicit.get("latitude"), sites, presets)
        s_lon = pick_column(site_cols, "longitude", explicit.get("longitude"), sites, presets)
        for row in iter_rows(sites):
            lat, lon = to_float(row.get(s_lat)), to_float(row.get(s_lon))
            if valid_coords(lat, lon):
                known[(row.get(s_station) or "").strip()] = (lat, lon)

    stats: Counter = Counter()
    records: dict[str, dict] = {}
    for row in iter_rows(results):
        stats["rows"] += 1
        station = (row.get(c_station) or "").strip()
        day = parse_day(row.get(c_date), date_fmt)
        if not station:
            stats["without a station id"] += 1
            continue
        if day is None:
            stats["with an unreadable date"] += 1
            continue
        coords = known.get(station)
        if coords is None and own_lat and own_lon:
            lat, lon = to_float(row.get(own_lat)), to_float(row.get(own_lon))
            coords = (lat, lon) if valid_coords(lat, lon) else None
        if coords is None:
            stats["without usable coordinates"] += 1
            continue
        sid = f"{source}|{station}|{day.isoformat()}"
        if sid in records:
            records[sid]["n_results"] += 1
        else:
            records[sid] = {"sample_id": sid, "source": source, "station_id": station,
                            "latitude": f"{coords[0]:.6f}", "longitude": f"{coords[1]:.6f}",
                            "sample_date": day.isoformat(), "n_results": 1}
    return list(records.values()), stats


def run_index(args) -> int:
    data = Path(args.data)
    out = Path(args.out) if args.out else data / SAMPLE_INDEX
    explicit = {"station": args.station_col, "latitude": args.lat_col, "longitude": args.lon_col,
                "date": args.date_col}
    if args.csv:
        source, results, sites, presets = args.source_name or Path(args.csv).stem, Path(args.csv), None, {}
    else:
        source, presets = "wqp", WQP_COLUMNS
        results = Path(args.results) if args.results else data / "raw" / "usa_wqp" / "wqp_results.csv"
        sites = Path(args.sites) if args.sites else data / "raw" / "usa_wqp" / "wqp_sites.csv"
        sites = sites if sites.exists() else None
    if not results.exists():
        raise SystemExit(f"error: {results} not found. Download it first (download_data.py) or pass --csv.")

    records, stats = build_index(source, results, sites, explicit, args.date_format, presets)
    dropped = {why: n for why, n in stats.items() if why != "rows"}
    say(f"Read {stats['rows']:,} result rows from {results}" + (f" (coordinates from {sites.name})" if sites else ""))
    if dropped:
        say("Dropped rows: " + ", ".join(f"{n:,} {why}" for why, n in dropped.items()))
    if not records:
        raise SystemExit("error: no usable samples. Check the column options (see --help).")

    existing = {r["sample_id"]: r for r in iter_rows(out)} if out.exists() else {}
    added = [r for r in records if r["sample_id"] not in existing]
    for record in added:
        existing[record["sample_id"]] = record
    merged = sorted(existing.values(), key=lambda r: (r["source"], r["station_id"], r["sample_date"]))
    try:
        write_csv(out, INDEX_FIELDS, merged)
    except PermissionError as exc:
        raise SystemExit(f"error: cannot write {exc.filename or out} (open in Excel?). Close it and run again.")

    lats, lons = [float(r["latitude"]) for r in records], [float(r["longitude"]) for r in records]
    days = sorted(r["sample_date"] for r in records)
    say(f"{source}: {len(records):,} samples at {len({r['station_id'] for r in records}):,} stations, "
        f"{days[0]} to {days[-1]}, latitude {min(lats):.2f}..{max(lats):.2f}, longitude {min(lons):.2f}..{max(lons):.2f}")
    say(f"Index: {len(added):,} new, {len(records) - len(added):,} already there, {len(merged):,} in total -> {out}")
    return 0


# ---------------------------------------------------------------------------------------
# Resumable result tables
# ---------------------------------------------------------------------------------------

class Table:
    """Feature rows keyed by sample_id. Rows with a final status survive between runs.

    The settings used are stored next to the raw files. A table made with other settings is never
    extended, because mixed windows or thresholds in one column would be a silent data error.
    """

    def __init__(self, path: Path, fields: list[str], config_path: Path, settings: dict, redo: bool = False):
        self.path, self.fields, self.config_path, self.settings = path, fields, config_path, settings
        self.rows: dict[str, dict] = {}
        if redo or not path.exists():
            return
        try:
            previous = json.loads(config_path.read_text(encoding="utf-8")).get("settings")
        except (OSError, ValueError):
            previous = None
        if previous != settings:
            raise SystemExit(f"error: {path} was made with other settings "
                             f"({'unknown' if previous is None else json.dumps(previous)}). "
                             "Use --redo to rebuild it, or give the same options as before.")
        for row in iter_rows(path):
            if row.get("status") != "error":      # errors are retried, everything else is final
                self.rows[row["sample_id"]] = row

    def done(self, sample_id: str) -> bool:
        return sample_id in self.rows

    def add(self, row: dict) -> None:
        self.rows[row["sample_id"]] = row

    def save(self, order: dict[str, int], versions: dict | None = None) -> bool:
        rows = sorted(self.rows.values(), key=lambda r: order.get(r["sample_id"], len(order)))
        try:
            write_csv(self.path, self.fields, rows)
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(json.dumps(
                {"settings": self.settings, "updated_at": utcnow(), "versions": versions or {}}, indent=2),
                encoding="utf-8")
        except PermissionError as exc:
            say(f"  warning: cannot write {exc.filename or self.path} (open in Excel?). Close it; will retry.")
            return False
        return True


# ---------------------------------------------------------------------------------------
# Landsat
# ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LandsatConfig:
    platforms: tuple = ("landsat-8", "landsat-9")
    lookback_days: int = 30
    max_scene_cloud: float = 60.0
    min_clear: float = 0.5
    buffer_m: float = 90.0

    def settings(self) -> dict:
        return {
            "collection": LANDSAT_COLLECTION,
            "platforms": list(self.platforms),
            "lookback_days": self.lookback_days,
            "max_scene_cloud": self.max_scene_cloud,
            "min_clear": self.min_clear,
            "buffer_m": self.buffer_m,
            "scale": LANDSAT_SCALE,
            "offset": LANDSAT_OFFSET,
            "qa_bad_bits": QA_BAD,
            "qa_radsat_bad_bits": {
                platform: qa_radsat_bad_mask(platform)
                for platform in self.platforms
            },
        }


@dataclass(frozen=True)
class Scene:
    id: str
    when: date                 # acquisition date, UTC
    platform: str
    cloud: float | None        # scene-level cloud cover, percent
    assets: dict               # asset name -> readable href
    category: str | None = None


def norm_diff(a: float, b: float) -> float | None:
    total = a + b
    return None if total <= 0 else (a - b) / total


def landsat_sample(s: Sample, cfg: LandsatConfig, search, read) -> tuple[dict, list[dict]]:
    """Feature row for one sample and the log of every scene that was looked at.

    `search(lat, lon, start, end)` returns Scenes; `read(href, lat, lon, half_width_m)` returns the
    pixel window around the point (a 2-D array) or None when the point is outside the raster.
    The date rule is enforced here, whatever the search returns: no scene after the sample date.
    """
    row = {"sample_id": s.id, "sample_date": s.day.isoformat(), "latitude": f"{s.lat:.6f}",
           "longitude": f"{s.lon:.6f}", "status": "no_scene"}

    start = s.day - timedelta(days=cfg.lookback_days)

    scenes = sorted((sc for sc in search(s.lat, s.lon, start, s.day)
                     if start <= sc.when <= s.day and sc.category in (None, "T1")),
                    key=lambda sc: (sc.when, sc.id), reverse=True)

    log: list[dict] = []

    for sc in scenes:
        entry = {"sample_id": s.id, "scene_id": sc.id, "scene_date": sc.when.isoformat(),
                 "platform": sc.platform, "scene_cloud_pct": cell(sc.cloud),
                 "clear_fraction": "", "outcome": ""}
        log.append(entry)

        qa = read(sc.assets["qa_pixel"], s.lat, s.lon, cfg.buffer_m)

        if qa is None:
            entry["outcome"] = "outside_raster"
            continue

        qa_radsat = read(sc.assets["qa_radsat"], s.lat, s.lon, cfg.buffer_m)

        if qa_radsat is None or qa_radsat.shape != qa.shape:
            raise ValueError(
                f"{sc.id}: QA_RADSAT window is missing or does not match QA_PIXEL"
            )

        radsat_bad = qa_radsat_bad_mask(sc.platform)

        clear = ((qa & QA_BAD) == 0) & ((qa_radsat & radsat_bad) == 0)

        fraction = float(clear.mean())

        entry["clear_fraction"] = f"{fraction:.3f}"

        if fraction < cfg.min_clear:
            entry["outcome"] = "fill_only" if (qa & QA_FILL).all() else "too_cloudy"
            continue

        medians: dict[str, float] = {}

        for band, asset in LANDSAT_BANDS.items():
            dn = read(sc.assets[asset], s.lat, s.lon, cfg.buffer_m)

            if dn is None or dn.shape != qa.shape:
                raise ValueError(f"{sc.id}: the {asset} window does not match the QA window")

            usable = clear & (dn != 0)

            if not usable.any():
                break

            medians[band] = float(np.median(dn[usable])) * LANDSAT_SCALE + LANDSAT_OFFSET

        else:
            entry["outcome"] = "used"

            green, red, nir, swir1 = (medians[b] for b in ("SR_B3", "SR_B4", "SR_B5", "SR_B6"))

            row.update(
                status="ok", scene_id=sc.id, scene_date=sc.when.isoformat(), days_before=(s.day - sc.when).days,
                platform=sc.platform, scene_cloud_pct=cell(sc.cloud), n_pixels=int(qa.size),
                n_clear_pixels=int(clear.sum()), clear_fraction=f"{fraction:.3f}",
                water_fraction=f"{float(((qa & QA_WATER) != 0)[clear].mean()):.3f}",
                NDWI=cell(norm_diff(green, nir)), MNDWI=cell(norm_diff(green, swir1)),
                NDVI=cell(norm_diff(nir, red)))

            row.update({band: cell(value) for band, value in medians.items()})

            return row, log

        entry["outcome"] = "no_valid_pixels"

    if scenes:
        row["status"] = "no_clear_scene"
        row["note"] = f"{len(scenes)} scene(s) found, none with {cfg.min_clear:.0%} clear pixels in the window"
    else:
        row["note"] = (f"no {'/'.join(cfg.platforms)} scene in the {cfg.lookback_days} days up to the sample date "
                       f"(scene cloud < {cfg.max_scene_cloud:g}%)")

    return row, log


class DatasetCache:
    """Keeps a few remote rasters open: samples that share a scene reuse its files."""

    def __init__(self, size: int = 24):
        self.size, self.items = size, OrderedDict()

    def get(self, href: str):
        import rasterio
        if href in self.items:
            self.items.move_to_end(href)
            return self.items[href]
        dataset = rasterio.open(href)
        self.items[href] = dataset
        while len(self.items) > self.size:
            self.items.popitem(last=False)[1].close()
        return dataset

    def close(self) -> None:
        while self.items:
            self.items.popitem()[1].close()


def window_reader(cache: DatasetCache):
    def read(href: str, lat: float, lon: float, half_width_m: float):
        from rasterio.warp import transform
        from rasterio.windows import Window
        dataset = cache.get(href)
        xs, ys = transform("EPSG:4326", dataset.crs, [lon], [lat])
        row, col = dataset.index(xs[0], ys[0])
        half = max(1, math.ceil(half_width_m / abs(dataset.res[0])))
        r0, r1 = max(row - half, 0), min(row + half + 1, dataset.height)
        c0, c1 = max(col - half, 0), min(col + half + 1, dataset.width)
        if r0 >= r1 or c0 >= c1:
            return None
        return dataset.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    return read


def open_stac():
    try:
        import planetary_computer
        import pystac_client
    except ImportError as exc:
        raise SystemExit(f"error: {exc}. Install the extra packages: pip install -r requirements-extract.txt")
    try:
        return pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    except Exception as exc:  # noqa: BLE001 - whatever the network or the server did, say it in one line
        raise SystemExit(f"error: cannot reach the Planetary Computer catalogue ({type(exc).__name__}: {exc}). "
                         "Check the internet connection, a proxy or a VPN, then run 'python extract_features.py check'.")


def stac_searcher(client, cfg: LandsatConfig):
    def search(lat: float, lon: float, start: date, end: date) -> list[Scene]:
        found = client.search(
            collections=[LANDSAT_COLLECTION],
            intersects={"type": "Point", "coordinates": [lon, lat]},
            datetime=f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
            query={"platform": {"in": list(cfg.platforms)}, "eo:cloud_cover": {"lt": cfg.max_scene_cloud}})
        scenes = []
        for item in found.items():
            names = list(LANDSAT_BANDS.values()) + ["qa_pixel", "qa_radsat"]
            if item.datetime is None or any(n not in item.assets for n in names):
                continue
            scenes.append(Scene(
                id=item.id, when=item.datetime.astimezone(timezone.utc).date(),
                platform=item.properties.get("platform", ""), cloud=item.properties.get("eo:cloud_cover"),
                assets={n: item.assets[n].href for n in names},
                category=item.properties.get("landsat:collection_category")))
        return scenes
    return search


def library_versions() -> dict:
    """Installed versions, read from package metadata (nothing is imported)."""
    from importlib import metadata
    versions = {}
    for name in ("numpy", "rasterio", "pystac-client", "planetary-computer", "xarray", "zarr"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def run_landsat(args, search=None, read=None) -> int:
    cfg = LandsatConfig(tuple(args.platforms), args.lookback_days, args.max_scene_cloud, args.min_clear, args.buffer_m)
    samples = samples_from_args(args)
    data = Path(args.data)
    raw = data / "raw" / "landsat"
    table = Table(data / "processed" / "satellite" / "landsat_features.csv", LANDSAT_FIELDS,
                  raw / "landsat_run.json", cfg.settings(), args.redo)
    log_path = raw / "scene_candidates.csv"
    logs: dict[str, list[dict]] = defaultdict(list)
    if log_path.exists() and not args.redo:
        for entry in iter_rows(log_path):
            if table.done(entry["sample_id"]):
                logs[entry["sample_id"]].append(entry)

    todo = [s for s in samples if not table.done(s.id)]
    if args.limit:
        todo = todo[:args.limit]
    order = {s.id: i for i, s in enumerate(samples)}
    say(f"Landsat: {len(samples):,} samples, {len(samples) - len([s for s in samples if not table.done(s.id)]):,} done, "
        f"{len(todo):,} to do now")
    early = [s for s in todo if s.day < date(2013, 3, 18)]
    if early and set(cfg.platforms) <= {"landsat-8", "landsat-9"}:
        say(f"  note: {len(early):,} samples are older than Landsat 8 (March 2013) and will get no scene; "
            "add --platforms landsat-8 landsat-9 landsat-7 landsat-5 to look further back.")
    if args.dry_run:
        for s in todo[:3]:
            start = s.day - timedelta(days=cfg.lookback_days)
            say(f"  would search {LANDSAT_COLLECTION} at ({s.lat:.4f}, {s.lon:.4f}) from {start} to {s.day}, "
                f"platforms {', '.join(cfg.platforms)}, scene cloud < {cfg.max_scene_cloud:g}%")
        say("DRY RUN: nothing read or written.")
        return 0

    def flush() -> None:
        flat = [e for sid in sorted(logs, key=lambda k: order.get(k, len(order))) for e in logs[sid]]
        try:
            write_csv(log_path, LANDSAT_LOG_FIELDS, flat)
        except PermissionError as exc:
            say(f"  warning: cannot write {exc.filename or log_path} (open in Excel?). Close it; will retry.")
        table.save(order, library_versions())

    streak = 0
    with contextlib.ExitStack() as stack:       # closes the open rasters first, then leaves the GDAL settings
        if todo:
            if search is None:
                search = stac_searcher(open_stac(), cfg)
            if read is None:
                try:
                    import rasterio
                except ImportError as exc:
                    raise SystemExit(f"error: {exc}. Install the extra packages: pip install -r requirements-extract.txt")
                stack.enter_context(rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5",
                                                 GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE"))
                cache = DatasetCache()
                stack.callback(cache.close)
                read = window_reader(cache)
        try:
            for k, s in enumerate(todo, 1):
                try:
                    row, log = landsat_sample(s, cfg, search, read)
                    streak = 0
                except Exception as exc:  # noqa: BLE001 - one bad sample must not stop the run
                    row = {"sample_id": s.id, "sample_date": s.day.isoformat(), "latitude": f"{s.lat:.6f}",
                           "longitude": f"{s.lon:.6f}", "status": "error",
                           "note": f"{type(exc).__name__}: {exc}"[:300]}
                    log, streak = [], streak + 1
                table.add(row)
                logs[s.id] = log
                detail = (f"{row.get('scene_id', '')} {row.get('days_before', '')} days before, "
                          f"clear {row.get('clear_fraction', '')}" if row["status"] == "ok" else row.get("note", ""))
                say(f"  [{k}/{len(todo)}] {s.id}  {row['status']}  {detail}".rstrip())
                if k % 20 == 0:
                    flush()
                if streak >= MAX_CONSECUTIVE_ERRORS:
                    say(f"Stopping: {streak} errors in a row. Run 'python extract_features.py check' to see why.")
                    break
        finally:
            flush()

    counts = Counter(table.rows[s.id]["status"] for s in samples if table.done(s.id))
    say(f"\nLandsat: {word_for(counts, len(samples))}  "
        + ", ".join(f"{n:,} {status}" for status, n in sorted(counts.items())) + f"  (of {len(samples):,} samples)")
    say(f"Table: {table.path}\nScene log: {log_path}")
    return 0 if streak < MAX_CONSECUTIVE_ERRORS else 1


# ---------------------------------------------------------------------------------------
# TerraClimate
# ---------------------------------------------------------------------------------------

def terraclimate_open_args(asset) -> tuple[str, dict]:
    """(href, xarray.open_dataset arguments) for the zarr asset of the TerraClimate collection.

    The storage options sit under `xarray:open_kwargs` or under `xarray:storage_options`, depending on
    the catalogue version, and Planetary Computer's signer writes the access token into whichever it
    finds. Both are merged here so the token is used either way. `chunks` is dropped on purpose: the
    store is opened without dask and read one stored chunk at a time.
    """
    extra = asset.extra_fields
    options = {k: v for k, v in (extra.get("xarray:open_kwargs") or {}).items() if k != "chunks"}
    storage = dict(options.get("storage_options") or {})
    storage.update(extra.get("xarray:storage_options") or {})
    if storage:
        options["storage_options"] = storage
    options.setdefault("engine", "zarr")
    return asset.href, options


def open_terraclimate():
    """The Planetary Computer copy, opened lazily (no dask): only the chunks we ask for are read."""
    client = open_stac()
    try:
        import xarray as xr
    except ImportError as exc:
        raise SystemExit(f"error: {exc}. Install the extra packages: pip install -r requirements-extract.txt")
    try:
        collection = client.get_collection("terraclimate")
        if collection is None or "zarr-abfs" not in collection.assets:
            have = ", ".join(collection.assets) if collection is not None else "no such collection"
            raise SystemExit(f"error: the terraclimate collection has no 'zarr-abfs' asset ({have}); "
                             "Planetary Computer may have changed it.")
        href, options = terraclimate_open_args(collection.assets["zarr-abfs"])
        return xr.open_dataset(href, chunks=None, **options)
    except Exception as exc:  # noqa: BLE001 - SystemExit above is not an Exception, so it passes through
        raise SystemExit(f"error: could not open the TerraClimate store ({type(exc).__name__}: {exc}). "
                         "Run 'python extract_features.py check' to see which step fails.")


def chunk_shape(array) -> tuple[int, int, int]:
    """Stored chunk size along (time, lat, lon).

    Without chunk information the read size is capped (never the whole array): the real store holds
    about 100 GB per variable, so "read everything once" must not be what a missing hint leads to.
    """
    axes = ("time", "lat", "lon")
    chunks = array.encoding.get("chunks")
    if chunks and len(chunks) == len(array.dims):
        by_axis = dict(zip(array.dims, chunks))
        return tuple(int(by_axis[a]) for a in axes)
    return tuple(min(int(array.sizes[a]), cap) for a, cap in zip(axes, UNCHUNKED_BLOCK))


def terraclimate_rows(samples: list[Sample], ds, variables: list[str]) -> list[dict]:
    """One row per sample: the grid cell containing the point, in the calendar month of the sample."""
    months = ds["time"].values.astype("datetime64[M]").astype(int)        # months since 1970-01
    month_row = {int(m): i for i, m in enumerate(months)}
    lat, lon = ds["lat"].values, ds["lon"].values
    d_lat, d_lon = abs(float(lat[1] - lat[0])), abs(float(lon[1] - lon[0]))
    rows: list[dict] = []
    pending: dict[int, tuple[int, int, int]] = {}
    for k, s in enumerate(samples):
        key = (s.day.year - 1970) * 12 + s.day.month - 1
        row = {"sample_id": s.id, "sample_date": s.day.isoformat(), "latitude": f"{s.lat:.6f}",
               "longitude": f"{s.lon:.6f}", "month": f"{s.day.year:04d}-{s.day.month:02d}", "status": "ok"}
        i, j = int(np.abs(lat - s.lat).argmin()), int(np.abs(lon - s.lon).argmin())
        if key < months.min():
            row["status"] = "before_coverage"
        elif key > months.max():
            row["status"] = "after_coverage"
        elif key not in month_row:
            row["status"] = "no_data"
        elif abs(lat[i] - s.lat) > d_lat / 2 + 1e-6 or abs(lon[j] - s.lon) > d_lon / 2 + 1e-6:
            row["status"] = "outside_grid"
        else:
            row["grid_lat"], row["grid_lon"] = f"{float(lat[i]):.5f}", f"{float(lon[j]):.5f}"
            pending[k] = (month_row[key], i, j)
        rows.append(row)

    absent = [TERRACLIMATE_VARS[v] for v in variables if TERRACLIMATE_VARS[v] not in ds.data_vars]
    if absent:
        raise SystemExit(f"error: the dataset has no variable {', '.join(absent)}. "
                         f"It has: {', '.join(map(str, ds.data_vars))}.")
    values: dict[int, dict[str, float]] = defaultdict(dict)
    for var in variables:
        stored = ds[TERRACLIMATE_VARS[var]]
        tc, lc, oc = chunk_shape(stored)                  # read before transposing: encoding follows the stored order
        array = stored.transpose("time", "lat", "lon")
        blocks: dict[tuple, list] = defaultdict(list)
        for k, (t, i, j) in pending.items():
            blocks[(t // tc, i // lc, j // oc)].append((k, t % tc, i % lc, j % oc))
        for (bt, bi, bj), members in blocks.items():      # one chunk-sized read per block, never per sample
            block = array.isel(time=slice(bt * tc, (bt + 1) * tc), lat=slice(bi * lc, (bi + 1) * lc),
                               lon=slice(bj * oc, (bj + 1) * oc)).values
            for k, dt, di, dj in members:
                values[k][var] = float(block[dt, di, dj])
    for k in pending:
        found = {v: x for v, x in values[k].items() if math.isfinite(x)}
        rows[k].update({v: cell(x) for v, x in found.items()})
        if not found:
            rows[k]["status"] = "no_data"
    return rows


def run_terraclimate(args, dataset=None) -> int:
    variables = list(args.vars)
    samples = samples_from_args(args)
    data = Path(args.data)
    raw = data / "raw" / "terraclimate"
    fields = (["sample_id", "sample_date", "latitude", "longitude", "status", "month", "grid_lat", "grid_lon"]
              + variables)
    settings = {"source": "planetary-computer terraclimate", "variables": variables,
                "names": {v: TERRACLIMATE_VARS[v] for v in variables},
                "units": {v: TERRACLIMATE_UNITS[v] for v in variables}, "month_rule": "calendar month of the sample"}
    table = Table(data / "processed" / "climate" / "terraclimate_features.csv", fields,
                  raw / "terraclimate_run.json", settings, args.redo)
    todo = [s for s in samples if not table.done(s.id)]
    if args.limit:
        todo = todo[:args.limit]
    order = {s.id: i for i, s in enumerate(samples)}
    say(f"TerraClimate: {len(samples):,} samples, {len(samples) - len([s for s in samples if not table.done(s.id)]):,} done, "
        f"{len(todo):,} to do now; variables {', '.join(variables)}")
    late = [s for s in todo if (s.day.year, s.day.month) > (2021, 12)]
    if late:
        say(f"  note: {len(late):,} samples are after 2021-12, where the Planetary Computer copy ends. "
            "They will be marked after_coverage and stay empty.")
    if args.dry_run:
        say("DRY RUN: nothing read or written.")
        return 0
    if todo:
        ds = dataset if dataset is not None else open_terraclimate()
        say(f"  dataset: {len(ds['time'])} months, {str(ds['time'].values[0])[:7]} to {str(ds['time'].values[-1])[:7]}")
        for row in terraclimate_rows(todo, ds, variables):
            table.add(row)
    table.save(order, library_versions())
    counts = Counter(table.rows[s.id]["status"] for s in samples if table.done(s.id))
    say(f"\nTerraClimate: {word_for(counts, len(samples))}  "
        + ", ".join(f"{n:,} {status}" for status, n in sorted(counts.items())) + f"  (of {len(samples):,} samples)")
    say(f"Table: {table.path}")
    return 0


# ---------------------------------------------------------------------------------------
# Environment check
# ---------------------------------------------------------------------------------------

def run_check(args) -> int:
    failures: list[str] = []

    def step(label: str, action) -> None:
        try:
            result = action()
            say(f"  [ok]     {label}" + (f": {result}" if result else ""))
        except BaseException as exc:  # noqa: BLE001 - report everything, stop nothing
            if isinstance(exc, KeyboardInterrupt):
                raise
            failures.append(label)
            say(f"  [FAILED] {label}: {type(exc).__name__}: {exc}")

    def version(name: str):
        import importlib
        return getattr(importlib.import_module(name), "__version__", "")

    say("Libraries")
    for name in ("numpy", "rasterio", "pystac_client", "planetary_computer", "xarray", "zarr", "adlfs"):
        step(name, lambda n=name: version(n))

    say("\nLandsat via Planetary Computer (Delaware, June 2020)")
    scenes: list = []

    def find_scene():
        found = stac_searcher(open_stac(), LandsatConfig())(39.1, -75.5, date(2020, 6, 1), date(2020, 6, 30))
        if not found:
            raise RuntimeError("the search worked but returned no scenes (Landsat 8/9 should cover this point)")
        scenes.extend(sorted(found, key=lambda sc: sc.when, reverse=True))
        return f"{len(found)} scenes, newest {scenes[0].id} ({scenes[0].when})"

    def read_scene():
        cache = DatasetCache()
        try:
            read = window_reader(cache)

            qa = read(
                scenes[0].assets["qa_pixel"],
                39.1, -75.5, 90
            )
            qa_radsat = read(
                scenes[0].assets["qa_radsat"],
                39.1, -75.5, 90
            )

            if qa is None or qa_radsat is None:
                raise RuntimeError(
                    "QA_PIXEL or QA_RADSAT window is outside the scene"
                )

            if qa.shape != qa_radsat.shape:
                raise RuntimeError(
                    f"QA shape mismatch: QA_PIXEL {qa.shape}, "
                    f"QA_RADSAT {qa_radsat.shape}"
                )

            radsat_bad = qa_radsat_bad_mask(scenes[0].platform)

            clear = (
                ((qa & QA_BAD) == 0)
                & ((qa_radsat & radsat_bad) == 0)
            )

            return (
                f"QA windows {qa.shape}, "
                f"{float(clear.mean()):.0%} clear "
                f"(QA_PIXEL + QA_RADSAT, "
                f"{scenes[0].platform})"
            )
        finally:
            cache.close()
    step("search the STAC API", find_scene)

    if scenes:
        step("read pixels from a scene", read_scene)


    say("\nTerraClimate via Planetary Computer")
    holder: dict = {}

    def open_ds():
        holder["ds"] = open_terraclimate()
        t = holder["ds"]["time"].values
        return (
            f"{len(t)} months, {str(t[0])[:7]} to "
            f"{str(t[-1])[:7]}, ppt chunks "
            f"{chunk_shape(holder['ds']['ppt'])}"
        )

    def one_value():
        row = terraclimate_rows(
            [Sample("check", 39.1, -75.5, date(2020, 6, 15))],
            holder["ds"],
            ["pr"]
        )[0]

        return (
            f"precipitation in 2020-06 at "
            f"{row.get('grid_lat')}, {row.get('grid_lon')}: "
            f"{row.get('pr')} mm"
        )

    def close_ds():
        ds = holder.pop("ds", None)
        if ds is not None:
            ds.close()
        return "TerraClimate dataset closed"

    step("open the zarr store", open_ds)

    try:
        if "ds" in holder:
            step("read one value", one_value)
    finally:
        if "ds" in holder:
            step("close the zarr store", close_ds)

    say("\nAll checks passed." if not failures else f"\n{len(failures)} check(s) failed: {', '.join(failures)}")
    return 0 if not failures else 1


# ---------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parts = (__doc__ or "").split("\n\n")      # __doc__ is empty under python -OO
    p = argparse.ArgumentParser(description=parts[0], epilog="\n\n".join(parts[1:]),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--data", default="data", help="folder that holds raw/ and processed/ (default: data)")

    reader = argparse.ArgumentParser(add_help=False, parents=[data])
    reader.add_argument("--samples", help="sample CSV (default: <data>/processed/samples/sample_index.csv)")
    reader.add_argument("--id-col", default="sample_id")
    reader.add_argument("--lat-col", default="latitude")
    reader.add_argument("--lon-col", default="longitude")
    reader.add_argument("--date-col", default="sample_date")
    reader.add_argument("--date-format", help="strptime format if dates are not YYYY-MM-DD, e.g. %%d-%%m-%%Y")
    reader.add_argument("--limit", type=int, help="process only the first N samples still to do")
    reader.add_argument("--redo", action="store_true", help="ignore and replace an existing result table")
    reader.add_argument("--dry-run", action="store_true", help="print the plan, read and write nothing")

    index = sub.add_parser("index", parents=[data], help="build the sample list (one row per station and date)",
                           description="Build data/processed/samples/sample_index.csv. Defaults to the WQP download; "
                                       "use --csv with column options for any other source. Existing rows are kept.")
    index.add_argument("--results", help="WQP results CSV (default: <data>/raw/usa_wqp/wqp_results.csv)")
    index.add_argument("--sites", help="WQP sites CSV for coordinates (default: <data>/raw/usa_wqp/wqp_sites.csv)")
    index.add_argument("--csv", help="any other source: one CSV with a row per measurement")
    index.add_argument("--source-name", help="source label for --csv (default: the file name)")
    index.add_argument("--station-col", help="column with the station id")
    index.add_argument("--lat-col", help="column with the latitude")
    index.add_argument("--lon-col", help="column with the longitude")
    index.add_argument("--date-col", help="column with the sample date")
    index.add_argument("--date-format", help="strptime format if dates are not YYYY-MM-DD, e.g. %%d-%%m-%%Y")
    index.add_argument("--out", help="index file (default: <data>/processed/samples/sample_index.csv)")

    sub.add_parser("check", parents=[data], help="test the libraries and the Planetary Computer connection")

    landsat = sub.add_parser("landsat", parents=[reader], help="Landsat 8/9 surface reflectance per sample")
    landsat.add_argument("--platforms", nargs="+", default=["landsat-8", "landsat-9"],
                         help="satellites to use (default: landsat-8 landsat-9). Bands are taken by colour (blue, green, "
                              "red, nir, swir1, swir2) and labelled with Landsat 8/9 band numbers, whatever the platform")
    landsat.add_argument("--lookback-days", type=int, default=30, help="how far before the sample date to look")
    landsat.add_argument("--max-scene-cloud", type=float, default=60.0, help="skip scenes cloudier than this (%%)")
    landsat.add_argument("--min-clear", type=float, default=0.5, help="needed share of clear pixels in the window")
    landsat.add_argument("--buffer-m", type=float, default=90.0, help="half-width of the pixel window in metres")

    climate = sub.add_parser("terraclimate", parents=[reader], help="TerraClimate monthly climate per sample")
    climate.add_argument("--vars", nargs="+", choices=sorted(TERRACLIMATE_VARS), default=TERRACLIMATE_DEFAULT)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return {"index": run_index, "check": run_check, "landsat": run_landsat,
            "terraclimate": run_terraclimate}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
