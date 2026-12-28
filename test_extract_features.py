"""Tests for extract_features.py.



Nothing here touches the network. Planetary Computer is replaced by fakes (Landsat search and pixel

windows), by small GeoTIFFs on disk (the pixel reader) and by a small climate store (TerraClimate).

Tests that need rasterio, xarray or planetary_computer are skipped when those are not installed.

"""

import csv

import json

import sys

from datetime import date, timedelta

from pathlib import Path

from types import SimpleNamespace

import numpy as np

import pytest

HERE = Path(__file__).resolve().parent

for candidate in (HERE, HERE.parent, HERE.parent / "src"):
    if (candidate / "extract_features.py").exists():
        sys.path.insert(0, str(candidate))

        break

import extract_features as ef  # noqa: E402


def read_csv(path):

    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fields=None):

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields or list(rows[0]))

        writer.writeheader()

        writer.writerows(rows)


# =========================================================================== the sample index


def wqx3_result(station, day, characteristic="Alkalinity, total"):
    """A result row with the WQX3 column names, plus decoy columns a careless match would pick up."""

    return {
        "Org_Identifier": "21DELAWQ",
        "Project_Identifier": "P-1",
        "Location_Identifier": station,
        "Activity_StartDate": day,
        "Activity_EndDate": "2099-12-31",
        "Result_Characteristic": characteristic,
        "Result_Measure": "55",
    }


def wqx3_site(station, lat, lon):

    return {
        "Location_Identifier": station,
        "Location_Name": "a river",
        "Location_Latitude": lat,
        "Location_Longitude": lon,
        "Location_HUCEightDigitCode": "02040205",
    }


def wqp_folder(tmp_path, results, sites=None):

    data = tmp_path / "data"

    write_csv(data / "raw" / "usa_wqp" / "wqp_results.csv", results)

    if sites is not None:
        write_csv(data / "raw" / "usa_wqp" / "wqp_sites.csv", sites)

    return data


def index_rows(data):

    return read_csv(data / ef.SAMPLE_INDEX)


def test_index_makes_one_sample_per_station_and_date(tmp_path, capsys):

    data = wqp_folder(
        tmp_path,
        [
            wqx3_result("USGS-02", "2020-06-15"),
            wqx3_result("USGS-01", "2020-07-01"),
            wqx3_result("USGS-01", "2020-06-15"),
            wqx3_result("USGS-01", "2020-06-15", "Specific conductance"),
            wqx3_result("USGS-01", "2020-06-15", "Phosphorus"),
        ],
        [wqx3_site("USGS-01", "39.1", "-75.5"), wqx3_site("USGS-02", "38.9", "-75.4")],
    )

    assert ef.main(["index", "--data", str(data)]) == 0

    rows = index_rows(data)

    assert [(r["sample_id"], r["n_results"]) for r in rows] == [
        ("wqp|USGS-01|2020-06-15", "3"),
        ("wqp|USGS-01|2020-07-01", "1"),
        ("wqp|USGS-02|2020-06-15", "1"),
    ]

    first = rows[0]

    assert (
        first["source"],
        first["station_id"],
        first["latitude"],
        first["longitude"],
        first["sample_date"],
    ) == ("wqp", "USGS-01", "39.100000", "-75.500000", "2020-06-15")

    assert list(first) == ef.INDEX_FIELDS

    out = capsys.readouterr().out

    assert (
        "5 result rows" in out
        and "3 samples at 2 stations" in out
        and "2020-06-15 to 2020-07-01" in out
    )


def test_index_uses_the_start_date_not_the_end_date(tmp_path):

    data = wqp_folder(
        tmp_path, [wqx3_result("S1", "2015-03-02")], [wqx3_site("S1", "39.1", "-75.5")]
    )

    ef.main(["index", "--data", str(data)])

    assert [r["sample_date"] for r in index_rows(data)] == [
        "2015-03-02"
    ]  # the decoy end date is 2099


def test_index_cuts_a_date_time_down_to_the_date(tmp_path):

    data = wqp_folder(
        tmp_path,
        [
            {
                "Location_Identifier": "S1",
                "Activity_StartDateTime": "2015-06-03T10:30:00-04:00",
            }
        ],
        [wqx3_site("S1", "39.1", "-75.5")],
    )

    ef.main(["index", "--data", str(data)])

    assert [r["sample_date"] for r in index_rows(data)] == ["2015-06-03"]


def test_index_reads_the_legacy_wqp_column_names(tmp_path):

    data = wqp_folder(
        tmp_path,
        [
            {
                "OrganizationIdentifier": "USGS",
                "MonitoringLocationIdentifier": "USGS-9",
                "ActivityStartDate": "2012-08-09",
                "ActivityEndDate": "2099-01-01",
                "LatitudeMeasure": "38.5",
                "LongitudeMeasure": "-75.1",
            }
        ],
    )

    assert ef.main(["index", "--data", str(data)]) == 0

    row = index_rows(data)[0]

    assert (row["sample_id"], row["latitude"], row["longitude"]) == (
        "wqp|USGS-9|2012-08-09",
        "38.500000",
        "-75.100000",
    )


def test_index_takes_coordinates_from_the_sites_file_when_there_is_one(tmp_path):

    result = {
        **wqx3_result("S1", "2020-01-01"),
        "Location_Latitude": "0.5",
        "Location_Longitude": "0.5",
    }

    data = wqp_folder(tmp_path, [result], [wqx3_site("S1", "39.1", "-75.5")])

    ef.main(["index", "--data", str(data)])

    row = index_rows(data)[0]

    assert (row["latitude"], row["longitude"]) == ("39.100000", "-75.500000")


def test_index_falls_back_to_the_result_row_for_a_station_missing_from_the_sites_file(
    tmp_path,
):

    results = [
        {
            **wqx3_result("S1", "2020-01-01"),
            "Location_Latitude": "11.5",
            "Location_Longitude": "22.5",
        },
        {
            **wqx3_result("S2", "2020-01-01"),
            "Location_Latitude": "33.5",
            "Location_Longitude": "44.5",
        },
    ]

    data = wqp_folder(tmp_path, results, [wqx3_site("S1", "39.1", "-75.5")])

    ef.main(["index", "--data", str(data)])

    got = {r["station_id"]: (r["latitude"], r["longitude"]) for r in index_rows(data)}

    assert got == {"S1": ("39.100000", "-75.500000"), "S2": ("33.500000", "44.500000")}


def test_index_drops_and_counts_rows_it_cannot_use(tmp_path, capsys):

    data = wqp_folder(
        tmp_path,
        [
            wqx3_result("S1", "2020-06-15"),
            wqx3_result("", "2020-06-15"),
            wqx3_result("S1", "not a date"),
            wqx3_result("S-UNKNOWN", "2020-06-15"),
            wqx3_result("S-ZERO", "2020-06-15"),
        ],
        [wqx3_site("S1", "39.1", "-75.5"), wqx3_site("S-ZERO", "0", "0")],
    )

    assert ef.main(["index", "--data", str(data)]) == 0

    assert [r["station_id"] for r in index_rows(data)] == ["S1"]

    out = capsys.readouterr().out

    assert "1 without a station id" in out and "1 with an unreadable date" in out

    assert (
        "2 without usable coordinates" in out
    )  # not in the sites file; and 0,0 is not a place


def test_index_refuses_to_guess_which_column_is_which(tmp_path):

    data = wqp_folder(tmp_path, [{"foo": "1", "bar": "2", "baz": "3"}])

    with pytest.raises(SystemExit) as err:
        ef.main(["index", "--data", str(data)])

    text = str(err.value)

    assert (
        "cannot tell which column" in text
        and "--station-col" in text
        and "foo, bar, baz" in text
    )


def test_index_lists_the_candidates_when_two_columns_could_be_the_latitude(tmp_path):

    result = {
        "Location_Identifier": "S1",
        "Activity_StartDate": "2020-01-01",
        "Site_Latitude": "39.1",
        "Alt_Latitude": "39.2",
        "Location_Longitude": "-75.5",
    }

    data = wqp_folder(tmp_path, [result])

    with pytest.raises(SystemExit) as err:
        ef.main(["index", "--data", str(data)])

    text = str(err.value)

    assert (
        "several columns could be it (Site_Latitude, Alt_Latitude)" in text
        and "--lat-col" in text
    )

    # naming the column settles it

    assert ef.main(["index", "--data", str(data), "--lat-col", "Site_Latitude"]) == 0

    assert index_rows(data)[0]["latitude"] == "39.100000"


def test_index_names_the_option_when_a_given_column_does_not_exist(tmp_path):

    data = wqp_folder(
        tmp_path, [wqx3_result("S1", "2020-01-01")], [wqx3_site("S1", "39.1", "-75.5")]
    )

    with pytest.raises(SystemExit) as err:
        ef.main(["index", "--data", str(data), "--station-col", "nope"])

    assert "no column 'nope'" in str(err.value)


def test_index_without_a_results_file_says_where_it_looked(tmp_path):

    with pytest.raises(SystemExit) as err:
        ef.main(["index", "--data", str(tmp_path / "empty")])

    assert "wqp_results.csv" in str(err.value) and "not found" in str(err.value)


def test_index_without_any_usable_row_fails_instead_of_writing_an_empty_index(tmp_path):

    data = wqp_folder(
        tmp_path, [wqx3_result("S1", "bad")], [wqx3_site("S1", "39.1", "-75.5")]
    )

    with pytest.raises(SystemExit) as err:
        ef.main(["index", "--data", str(data)])

    assert "no usable samples" in str(err.value)

    assert not (data / ef.SAMPLE_INDEX).exists()


def test_index_keeps_existing_rows_and_adds_only_new_ones(tmp_path, capsys):

    sites = [wqx3_site("S1", "39.1", "-75.5"), wqx3_site("S2", "38.9", "-75.4")]

    data = wqp_folder(tmp_path, [wqx3_result("S1", "2020-06-15")], sites)

    ef.main(["index", "--data", str(data)])

    write_csv(
        data / "raw" / "usa_wqp" / "wqp_results.csv",
        [
            wqx3_result("S1", "2020-06-15"),
            wqx3_result("S1", "2020-06-15"),
            wqx3_result("S2", "2020-06-16"),
        ],
    )

    capsys.readouterr()

    ef.main(["index", "--data", str(data)])

    rows = index_rows(data)

    assert [(r["sample_id"], r["n_results"]) for r in rows] == [
        ("wqp|S1|2020-06-15", "1"),
        ("wqp|S2|2020-06-16", "1"),
    ]

    assert "Index: 1 new, 1 already there, 2 in total" in capsys.readouterr().out


def test_index_accepts_any_csv_when_told_which_columns_to_use(tmp_path):

    source = tmp_path / "cwc.csv"

    write_csv(
        source,
        [
            {
                "stn": "CWC-1",
                "la": "16.5",
                "lo": "80.6",
                "dt": "15-06-2012",
                "ph": "7.9",
            },
            {
                "stn": "CWC-1",
                "la": "16.5",
                "lo": "80.6",
                "dt": "15-06-2012",
                "ph": "8.1",
            },
            {
                "stn": "CWC-2",
                "la": "17.1",
                "lo": "81.0",
                "dt": "02-03-2013",
                "ph": "7.2",
            },
        ],
    )

    data = tmp_path / "data"

    code = ef.main(
        [
            "index",
            "--data",
            str(data),
            "--csv",
            str(source),
            "--source-name",
            "cwc",
            "--station-col",
            "stn",
            "--lat-col",
            "la",
            "--lon-col",
            "lo",
            "--date-col",
            "dt",
            "--date-format",
            "%d-%m-%Y",
        ]
    )

    assert code == 0

    assert [(r["sample_id"], r["n_results"]) for r in index_rows(data)] == [
        ("cwc|CWC-1|2012-06-15", "2"),
        ("cwc|CWC-2|2013-03-02", "1"),
    ]


def test_index_of_a_foreign_csv_needs_every_column_named(tmp_path):

    source = tmp_path / "other.csv"

    write_csv(
        source, [{"stn": "A", "latitude": "1", "longitude": "2", "dt": "2020-01-01"}]
    )

    with pytest.raises(SystemExit) as err:
        ef.main(["index", "--data", str(tmp_path / "d"), "--csv", str(source)])

    assert "cannot tell which column" in str(err.value) and "--station-col" in str(
        err.value
    )


def test_index_that_cannot_be_written_says_to_close_the_file(tmp_path, monkeypatch):

    data = wqp_folder(
        tmp_path, [wqx3_result("S1", "2020-06-15")], [wqx3_site("S1", "39.1", "-75.5")]
    )

    def locked(path, fields, rows):

        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(ef, "write_csv", locked)

    with pytest.raises(SystemExit) as err:
        ef.main(["index", "--data", str(data)])

    assert "open in Excel" in str(err.value) and "sample_index.csv" in str(err.value)


def test_index_from_two_sources_keeps_them_apart(tmp_path):

    data = wqp_folder(
        tmp_path, [wqx3_result("S1", "2020-06-15")], [wqx3_site("S1", "39.1", "-75.5")]
    )

    other = tmp_path / "o.csv"

    write_csv(other, [{"s": "S1", "la": "10", "lo": "20", "d": "2020-06-15"}])

    ef.main(["index", "--data", str(data)])

    ef.main(
        [
            "index",
            "--data",
            str(data),
            "--csv",
            str(other),
            "--source-name",
            "gemstat",
            "--station-col",
            "s",
            "--lat-col",
            "la",
            "--lon-col",
            "lo",
            "--date-col",
            "d",
        ]
    )

    assert [r["sample_id"] for r in index_rows(data)] == [
        "gemstat|S1|2020-06-15",
        "wqp|S1|2020-06-15",
    ]


# ====================================================================== reading the sample list


def sample_file(tmp_path, rows, name="samples.csv"):

    path = tmp_path / name

    write_csv(path, rows, ["sample_id", "latitude", "longitude", "sample_date"])

    return path


def test_load_samples_skips_and_counts_what_it_cannot_use(tmp_path):

    path = sample_file(
        tmp_path,
        [
            {
                "sample_id": "a",
                "latitude": "39.1",
                "longitude": "-75.5",
                "sample_date": "2020-06-15",
            },
            {
                "sample_id": "a",
                "latitude": "39.1",
                "longitude": "-75.5",
                "sample_date": "2020-06-16",
            },
            {
                "sample_id": "",
                "latitude": "39.1",
                "longitude": "-75.5",
                "sample_date": "2020-06-15",
            },
            {
                "sample_id": "c",
                "latitude": "abc",
                "longitude": "-75.5",
                "sample_date": "2020-06-15",
            },
            {
                "sample_id": "d",
                "latitude": "95",
                "longitude": "-75.5",
                "sample_date": "2020-06-15",
            },
            {
                "sample_id": "d2",
                "latitude": "-91",
                "longitude": "-75.5",
                "sample_date": "2020-06-15",
            },
            {
                "sample_id": "d3",
                "latitude": "39.1",
                "longitude": "200",
                "sample_date": "2020-06-15",
            },
            {
                "sample_id": "d4",
                "latitude": "-90",
                "longitude": "-180",
                "sample_date": "2020-06-15",
            },
            {
                "sample_id": "e",
                "latitude": "39.1",
                "longitude": "-75.5",
                "sample_date": "15/06/2020",
            },
            {
                "sample_id": "f",
                "latitude": "-33.9",
                "longitude": "18.4",
                "sample_date": "2012-01-31T08:00:00",
            },
        ],
    )

    samples, skipped = ef.load_samples(
        path, "sample_id", "latitude", "longitude", "sample_date"
    )

    assert [(s.id, s.lat, s.lon, s.day) for s in samples] == [
        ("a", 39.1, -75.5, date(2020, 6, 15)),
        ("d4", -90.0, -180.0, date(2020, 6, 15)),  # the limits themselves are fine
        ("f", -33.9, 18.4, date(2012, 1, 31)),
    ]

    assert dict(skipped) == {
        "duplicate ids": 1,
        "without an id": 1,
        "with bad coordinates": 4,
        "with an unreadable date": 1,
    }


def test_load_samples_reads_other_date_formats_when_told(tmp_path):

    path = sample_file(
        tmp_path,
        [
            {
                "sample_id": "a",
                "latitude": "16.5",
                "longitude": "80.6",
                "sample_date": "15-06-2012",
            }
        ],
    )

    samples, _ = ef.load_samples(
        path, "sample_id", "latitude", "longitude", "sample_date", "%d-%m-%Y"
    )

    assert samples[0].day == date(2012, 6, 15)


def test_load_samples_lists_the_columns_when_one_is_missing(tmp_path):

    path = tmp_path / "s.csv"

    write_csv(path, [{"id": "a", "lat": "1", "lon": "2", "when": "2020-01-01"}])

    with pytest.raises(SystemExit) as err:
        ef.load_samples(path, "sample_id", "latitude", "longitude", "sample_date")

    text = str(err.value)

    assert "no column sample_id, latitude, longitude, sample_date" in text

    assert "Columns: id, lat, lon, when" in text and "--id-col" in text


def test_load_samples_without_a_file_points_at_the_index_command(tmp_path):

    with pytest.raises(SystemExit) as err:
        ef.load_samples(tmp_path / "missing.csv", "a", "b", "c", "d")

    assert "extract_features.py index" in str(err.value)


# ======================================================================= Landsat, one sample

SITE_LAT, SITE_LON = 39.1, -75.5

DAY = date(2020, 6, 15)

SAMPLE = ef.Sample("wqp|A|2020-06-15", SITE_LAT, SITE_LON, DAY)

ASSETS = list(ef.LANDSAT_BANDS.values())  # blue green red nir08 swir16 swir22

CLEAR_QA = 21824  # a real clear-land pixel: bit 6 'clear' plus the low-confidence bits (8, 10, 12, 14)

WATER_BIT, CLOUD_BIT = 128, 8

REFLECTANCE = {
    "blue": 0.05,
    "green": 0.10,
    "red": 0.08,
    "nir08": 0.30,
    "swir16": 0.20,
    "swir22": 0.12,
}


def dn(reflectance):

    return int(round((reflectance + 0.2) / ef.LANDSAT_SCALE))


def window(value, shape=(7, 7)):

    return np.full(shape, value, dtype=np.uint16)


class World:
    """A fake Planetary Computer: scenes per site and the pixel window behind every asset."""

    def __init__(self):

        self.scenes, self.pixels, self.searches, self.reads, self.half_widths = (
            {},
            {},
            [],
            [],
            [],
        )

    def scene(
        self,
        scene_id,
        when,
        qa=None,
        refl=None,
        site=SITE_LAT,
        cloud=12.0,
        category="T1",
        platform="landsat-8",
        qa_radsat=None,
    ):

        qa = window(CLEAR_QA) if qa is None else qa

        qa_radsat = window(0, qa.shape) if qa_radsat is None else qa_radsat

        self.pixels[f"{scene_id}/qa_pixel"] = qa

        self.pixels[f"{scene_id}/qa_radsat"] = qa_radsat

        for asset, value in {**REFLECTANCE, **(refl or {})}.items():
            self.pixels[f"{scene_id}/{asset}"] = (
                value if isinstance(value, np.ndarray) else window(dn(value), qa.shape)
            )

        hrefs = {
            name: f"{scene_id}/{name}" for name in ASSETS + ["qa_pixel", "qa_radsat"]
        }

        self.scenes.setdefault(round(site, 3), []).append(
            ef.Scene(scene_id, when, platform, cloud, hrefs, category)
        )

    def search(self, lat, lon, start, end):

        self.searches.append((lat, lon, start, end))

        return list(
            self.scenes.get(round(lat, 3), [])
        )  # ignores the dates: enforcing them is the code's job

    def read(self, href, lat, lon, half_width_m):

        self.reads.append(href)

        self.half_widths.append(half_width_m)

        return self.pixels[href]


def one(world, sample=SAMPLE, cfg=None):

    return ef.landsat_sample(
        sample, cfg or ef.LandsatConfig(), world.search, world.read
    )


def days(n):

    return DAY + timedelta(days=n)


def test_the_newest_scene_on_or_before_the_sample_date_wins():

    w = World()

    for name, offset in [
        ("old", -20),
        ("mid", -5),
        ("new", -1),
        ("later", 1),
        ("much_later", 3),
    ]:
        w.scene(name, days(offset))

    row, log = one(w)

    assert (row["status"], row["scene_id"], row["scene_date"], row["days_before"]) == (
        "ok",
        "new",
        "2020-06-14",
        1,
    )

    assert [e["scene_id"] for e in log] == ["new"]  # stops at the first usable scene


def test_a_scene_after_the_sample_date_is_never_used():

    w = World()

    w.scene("tomorrow", days(1))

    w.scene("next_week", days(7))

    row, log = one(w)

    assert row["status"] == "no_scene" and log == []

    assert "scene_id" not in row and "NDWI" not in row and "SR_B3" not in row

    assert w.reads == []  # their pixels were never even read


def test_a_scene_on_the_sample_day_is_allowed():

    w = World()

    w.scene("same_day", DAY)

    row, _ = one(w)

    assert (row["status"], row["scene_id"], row["days_before"]) == ("ok", "same_day", 0)


@pytest.mark.parametrize("age, expected", [(30, "ok"), (31, "no_scene")])
def test_the_lookback_window_is_30_days_including_the_boundary(age, expected):

    w = World()

    w.scene("s", days(-age))

    assert one(w)[0]["status"] == expected


def test_the_lookback_can_be_changed():

    w = World()

    w.scene("s", days(-45))

    assert one(w)[0]["status"] == "no_scene"

    assert one(w, cfg=ef.LandsatConfig(lookback_days=60))[0]["status"] == "ok"


def test_the_search_is_asked_only_for_the_lookback_window():

    w = World()

    one(w)

    one(w, cfg=ef.LandsatConfig(lookback_days=10))

    assert [(s, e) for _, _, s, e in w.searches] == [(days(-30), DAY), (days(-10), DAY)]

    assert w.searches[0][:2] == (SITE_LAT, SITE_LON)


@pytest.mark.parametrize("category", ["T2", "RT"])
def test_only_tier_1_scenes_are_used(category):

    w = World()

    w.scene("lower_tier", days(-1), category=category)

    w.scene("tier1", days(-8))

    assert one(w)[0]["scene_id"] == "tier1"


def test_a_scene_without_a_category_is_accepted():

    w = World()

    w.scene("plain", days(-3), category=None)

    assert one(w)[0]["scene_id"] == "plain"


def test_a_cloudy_newest_scene_falls_back_to_an_older_clear_one():

    w = World()

    w.scene("cloudy", days(-1), qa=window(CLEAR_QA | CLOUD_BIT))

    w.scene("clear", days(-6))

    row, log = one(w)

    assert (row["scene_id"], row["days_before"]) == ("clear", 6)

    assert [(e["scene_id"], e["outcome"], e["clear_fraction"]) for e in log] == [
        ("cloudy", "too_cloudy", "0.000"),
        ("clear", "used", "1.000"),
    ]


def test_when_every_scene_is_cloudy_the_row_says_so_and_holds_no_numbers():

    w = World()

    w.scene("c1", days(-1), qa=window(CLEAR_QA | CLOUD_BIT))

    w.scene("c2", days(-9), qa=window(CLEAR_QA | CLOUD_BIT))

    row, log = one(w)

    assert row["status"] == "no_clear_scene" and "2 scene(s)" in row["note"]

    assert not {"scene_id", "NDWI", "MNDWI", "NDVI", *ef.LANDSAT_BANDS} & set(row)

    assert [e["outcome"] for e in log] == ["too_cloudy", "too_cloudy"]


def test_a_window_of_empty_fill_pixels_is_not_called_cloudy():

    w = World()

    w.scene("collar", days(-1), qa=window(1))

    assert one(w)[1][0]["outcome"] == "fill_only"

    cloudy = window(CLEAR_QA | CLOUD_BIT)

    cloudy[0, 0] = 1  # one fill pixel does not make it a collar

    w = World()

    w.scene("cloudy", days(-1), qa=cloudy)

    assert one(w)[1][0]["outcome"] == "too_cloudy"


def test_a_sample_without_any_scene_says_what_was_searched_for():

    row, _ = one(World())

    assert row["status"] == "no_scene"

    assert (
        row["note"]
        == "no landsat-8/landsat-9 scene in the 30 days up to the sample date (scene cloud < 60%)"
    )


def half_clear(n_clear, shape=(4, 4)):

    qa = window(CLEAR_QA, shape)

    qa.reshape(-1)[n_clear:] |= CLOUD_BIT

    return qa


@pytest.mark.parametrize("n_clear, status", [(8, "ok"), (7, "no_clear_scene")])
def test_the_clear_share_must_reach_the_threshold(n_clear, status):

    w = World()

    w.scene("s", days(-1), qa=half_clear(n_clear))

    assert one(w)[0]["status"] == status  # 8 of 16 is exactly 50%: enough


def test_the_clear_share_threshold_can_be_changed():

    w = World()

    w.scene("s", days(-1), qa=half_clear(4))  # 25% clear

    assert one(w)[0]["status"] == "no_clear_scene"

    assert one(w, cfg=ef.LandsatConfig(min_clear=0.2))[0]["status"] == "ok"


@pytest.mark.parametrize(
    "bit",
    range(6),
    ids=["fill", "dilated_cloud", "cirrus", "cloud", "cloud_shadow", "snow_ice"],
)
def test_every_flagged_bit_is_left_out_of_the_medians(bit):

    qa = window(CLEAR_QA)

    qa[:, :4] |= 1 << bit  # 4 of 7 columns flagged, 3 clear

    green = window(dn(0.10))

    green[:, :4] = 60000  # flagged pixels carry a wild value, and they are the majority

    w = World()

    w.scene("s", days(-1), qa=qa, refl={"green": green})

    row, _ = one(w, cfg=ef.LandsatConfig(min_clear=0.2))

    assert row["status"] == "ok"

    assert (row["n_pixels"], row["n_clear_pixels"]) == (49, 21)

    assert float(row["SR_B3"]) == pytest.approx(0.10, abs=1e-4)


@pytest.mark.parametrize(
    "platform, bit",
    [
        *[("landsat-8", bit) for bit in (1, 2, 3, 4, 5, 6, 11)],
        *[("landsat-9", bit) for bit in (1, 2, 3, 4, 5, 6, 11)],
        *[("landsat-5", bit) for bit in (0, 1, 2, 3, 4, 6, 9)],
        *[("landsat-7", bit) for bit in (0, 1, 2, 3, 4, 6, 9)],
    ],
)
def test_radsat_flags_exclude_pixels_from_clear_fraction_and_medians(platform, bit):

    qa_radsat = window(0)

    qa_radsat[:, :4] |= 1 << bit

    green = window(dn(0.10))

    green[:, :4] = 60000  # Saturated pixels contain deliberately invalid reflectance.

    w = World()

    w.scene(
        "s",
        days(-1),
        platform=platform,
        qa_radsat=qa_radsat,
        refl={"green": green},
    )

    row, _ = one(w, cfg=ef.LandsatConfig(min_clear=0.2))

    assert row["status"] == "ok"

    assert (row["n_pixels"], row["n_clear_pixels"]) == (49, 21)

    assert float(row["clear_fraction"]) == pytest.approx(21 / 49, abs=0.001)

    assert float(row["SR_B3"]) == pytest.approx(0.10, abs=1e-4)


@pytest.mark.parametrize(
    "platform, bit",
    [
        ("landsat-8", 0),
        ("landsat-8", 7),
        ("landsat-5", 5),
        ("landsat-5", 8),
    ],
)
def test_unrelated_radsat_bits_do_not_exclude_pixels(platform, bit):

    qa_radsat = window(1 << bit)

    w = World()

    w.scene("s", days(-1), platform=platform, qa_radsat=qa_radsat)

    row, _ = one(w)

    assert row["status"] == "ok"

    assert row["n_clear_pixels"] == 49

    assert float(row["clear_fraction"]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "platform, expected",
    [
        ("landsat-8", 2174),
        ("landsat-9", 2174),
        ("landsat-5", 607),
        ("landsat-7", 607),
    ],
)
def test_radsat_bad_mask_matches_selected_bands_and_platform_flags(platform, expected):

    assert ef.qa_radsat_bad_mask(platform) == expected


def test_radsat_bad_mask_rejects_unsupported_platform():

    with pytest.raises(ValueError, match="Unsupported Landsat platform"):
        ef.qa_radsat_bad_mask("landsat-4")


def test_the_water_and_confidence_bits_do_not_mask_pixels():

    w = World()

    w.scene("s", days(-1), qa=window(CLEAR_QA | WATER_BIT))

    row, _ = one(w)

    assert row["clear_fraction"] == "1.000" and row["water_fraction"] == "1.000"


def test_pixels_with_the_fill_value_zero_are_left_out_even_when_the_qa_band_calls_them_clear():

    green = window(dn(0.10))

    green[:, :4] = 0

    w = World()

    w.scene("s", days(-1), refl={"green": green})

    row, _ = one(w)

    assert float(row["SR_B3"]) == pytest.approx(0.10, abs=1e-4)


def test_a_scene_whose_band_has_no_valid_pixel_is_skipped_for_an_older_one():

    w = World()

    w.scene("hole", days(-1), refl={"swir16": window(0)})

    w.scene("good", days(-4))

    row, log = one(w)

    assert row["scene_id"] == "good"

    assert [(e["scene_id"], e["outcome"]) for e in log] == [
        ("hole", "no_valid_pixels"),
        ("good", "used"),
    ]


def test_a_point_outside_a_scene_raster_is_logged_and_the_next_scene_is_tried():

    w = World()

    w.scene("edge", days(-1))

    w.scene("inside", days(-4))

    w.pixels["edge/qa_pixel"] = None

    row, log = one(w)

    assert row["scene_id"] == "inside"

    assert [(e["scene_id"], e["outcome"]) for e in log] == [
        ("edge", "outside_raster"),
        ("inside", "used"),
    ]


def test_a_band_window_that_does_not_match_the_qa_window_is_an_error_not_a_guess():

    w = World()

    w.scene("s", days(-1))

    w.pixels["s/green"] = window(dn(0.1), (5, 5))

    with pytest.raises(ValueError, match="does not match"):
        one(w)


def test_reflectance_is_scaled_per_band_and_the_indices_use_the_right_bands():

    w = World()

    w.scene("s", days(-2), platform="landsat-9", cloud=12.0)

    row, _ = one(w)

    for band, asset in ef.LANDSAT_BANDS.items():
        assert float(row[band]) == pytest.approx(REFLECTANCE[asset], abs=1e-4), band

    g, r, n, s1 = (REFLECTANCE[k] for k in ("green", "red", "nir08", "swir16"))

    assert float(row["NDWI"]) == pytest.approx((g - n) / (g + n), abs=1e-3)  # -0.500

    assert float(row["MNDWI"]) == pytest.approx((g - s1) / (g + s1), abs=1e-3)  # -0.333

    assert float(row["NDVI"]) == pytest.approx((n - r) / (n + r), abs=1e-3)  #  0.579

    assert (row["platform"], row["scene_cloud_pct"], row["n_pixels"]) == (
        "landsat-9",
        "12",
        49,
    )


def test_one_bright_pixel_does_not_move_the_result():

    green = window(dn(0.10))

    green[3, 3] = 60000  # a boat or a bridge that the QA band calls clear

    w = World()

    w.scene("s", days(-1), refl={"green": green})

    assert float(one(w)[0]["SR_B3"]) == pytest.approx(
        0.10, abs=1e-4
    )  # a mean would give 0.127


def test_the_water_share_counts_water_among_the_clear_pixels_only():

    qa = window(CLEAR_QA)

    qa[:, :4] |= WATER_BIT  # 28 water pixels

    qa[:, 0] |= CLOUD_BIT  # column 0 is cloudy water: 7 pixels leave

    qa[:, 6] |= CLOUD_BIT  # column 6 is cloudy land

    w = World()

    w.scene("s", days(-1), qa=qa)

    row, _ = one(w)

    assert (row["n_clear_pixels"], row["water_fraction"]) == (
        35,
        "0.600",
    )  # 21 water of 35 clear


def test_dark_reflectance_gives_an_empty_index_not_a_zero():

    assert ef.norm_diff(0.0, 0.0) is None and ef.norm_diff(-0.01, 0.0) is None

    assert ef.norm_diff(0.3, 0.1) == pytest.approx(0.5)

    w = World()

    w.scene(
        "s", days(-1), refl={"green": window(dn(-0.01)), "nir08": window(dn(0.0))}
    )  # green + nir <= 0

    row, _ = one(w)

    assert (
        row["NDWI"] == "" and row["MNDWI"] != ""
    )  # only the index that cannot be computed is empty


# ================================================================ the pixel reader (real GeoTIFFs)


def make_tif(path, lon=SITE_LON, lat=SITE_LAT, row=40, col=60, size=100, array=None):
    """A 30 m UTM raster whose pixel (row, col) is centred on the point. Pixel values are row*100 + col."""

    rasterio = pytest.importorskip("rasterio")

    from rasterio.transform import from_origin

    from rasterio.warp import transform

    xs, ys = transform("EPSG:4326", "EPSG:32618", [lon], [lat])

    r, c = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")

    origin = from_origin(xs[0] - (col + 0.5) * 30, ys[0] + (row + 0.5) * 30, 30, 30)

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="uint16",
        crs="EPSG:32618",
        transform=origin,
    ) as dst:
        dst.write((r * 100 + c).astype(np.uint16) if array is None else array, 1)

    return str(path)


def read_window(path, lat=SITE_LAT, lon=SITE_LON, half_width_m=90):

    cache = ef.DatasetCache()

    try:
        return ef.window_reader(cache)(path, lat, lon, half_width_m)

    finally:
        cache.close()


def test_the_window_is_centred_on_the_pixel_under_the_point(tmp_path):

    win = read_window(make_tif(tmp_path / "a.tif"))

    assert win.shape == (7, 7)  # 90 m either side of the centre = 3 pixels

    assert win[3, 3] == 40 * 100 + 60  # row 40, column 60: not 60, 40

    assert (win[0, 0], win[0, 6], win[6, 0], win[6, 6]) == (3757, 3763, 4357, 4363)


@pytest.mark.parametrize(
    "half_width_m, side", [(10, 3), (30, 3), (31, 5), (90, 7), (150, 11)]
)
def test_the_buffer_sets_the_window_size(tmp_path, half_width_m, side):

    win = read_window(make_tif(tmp_path / "a.tif"), half_width_m=half_width_m)

    assert win.shape == (side, side) and win[side // 2, side // 2] == 4060


def test_east_is_to_the_right_and_north_is_up(tmp_path):

    from rasterio.warp import transform

    path = make_tif(tmp_path / "a.tif")

    x, y = transform("EPSG:4326", "EPSG:32618", [SITE_LON], [SITE_LAT])

    for dx, dy, centre in [
        (60, 0, 40 * 100 + 62),
        (-60, 0, 40 * 100 + 58),
        (0, 60, 38 * 100 + 60),
        (0, -60, 42 * 100 + 60),
    ]:
        lon, lat = transform("EPSG:32618", "EPSG:4326", [x[0] + dx], [y[0] + dy])

        win = read_window(path, lat[0], lon[0])

        assert win[3, 3] == centre, (dx, dy)


def test_a_window_at_the_raster_edge_is_clipped_not_padded(tmp_path):

    win = read_window(make_tif(tmp_path / "corner.tif", row=1, col=98))

    assert win.shape == (5, 5)  # rows 0-4, columns 95-99

    assert win[1, 3] == 1 * 100 + 98


def test_a_point_outside_the_raster_gives_none(tmp_path):

    path = make_tif(tmp_path / "a.tif")

    assert (
        read_window(path, SITE_LAT + 0.5, SITE_LON) is None
    )  # about 55 km north of a 3 km wide raster

    assert read_window(path, SITE_LAT, SITE_LON - 0.5) is None


def test_the_dataset_cache_reuses_open_files_and_closes_the_least_recently_used(
    tmp_path,
):

    paths = [make_tif(tmp_path / f"{k}.tif") for k in range(3)]

    cache = ef.DatasetCache(size=2)

    first = cache.get(paths[0])

    second = cache.get(paths[1])

    assert cache.get(paths[0]) is first  # reused, and now the most recent

    cache.get(paths[2])  # over the limit: the second one goes

    assert second.closed and not first.closed

    cache.close()

    assert first.closed and not cache.items


# ============================================================ the STAC search (a fake client)


class FakeClient:
    """Stands in for pystac_client.Client: records the search it is given and returns prepared items."""

    def __init__(self, items):

        self.items, self.kwargs = items, None

    def search(self, **kwargs):

        self.kwargs = kwargs

        return SimpleNamespace(items=lambda: iter(self.items))


def stac_item(
    item_id, when, platform="landsat-8", cloud=12.3, category="T1", skip_assets=()
):

    from datetime import datetime, timezone

    pystac = pytest.importorskip("pystac")

    props = {
        "platform": platform,
        "eo:cloud_cover": cloud,
        "landsat:collection_category": category,
    }

    span = (
        {}
        if when is not None
        else {
            "start_datetime": datetime(2020, 6, 1, tzinfo=timezone.utc),
            "end_datetime": datetime(2020, 6, 2, tzinfo=timezone.utc),
        }
    )  # a STAC item may have a range instead

    item = pystac.Item(
        item_id,
        {"type": "Point", "coordinates": [SITE_LON, SITE_LAT]},
        None,
        when,
        props,
        **span,
    )

    for name in ASSETS + ["qa_pixel", "qa_radsat"]:
        if name not in skip_assets:
            item.add_asset(
                name, pystac.Asset(href=f"https://example.invalid/{item_id}/{name}.tif")
            )

    return item


def test_the_search_asks_for_the_point_the_dates_the_platforms_and_the_cloud_limit():

    from datetime import datetime, timezone

    client = FakeClient(
        [
            stac_item(
                "LC08_A", datetime(2020, 6, 14, 15, 30, tzinfo=timezone.utc), cloud=12.3
            )
        ]
    )

    scenes = ef.stac_searcher(client, ef.LandsatConfig())(
        SITE_LAT, SITE_LON, date(2020, 5, 16), date(2020, 6, 15)
    )

    assert client.kwargs == {
        "collections": ["landsat-c2-l2"],
        "intersects": {
            "type": "Point",
            "coordinates": [SITE_LON, SITE_LAT],
        },  # GeoJSON order: longitude first
        "datetime": "2020-05-16T00:00:00Z/2020-06-15T23:59:59Z",
        "query": {
            "platform": {"in": ["landsat-8", "landsat-9"]},
            "eo:cloud_cover": {"lt": 60.0},
        },
    }

    assert scenes == [
        ef.Scene(
            "LC08_A",
            date(2020, 6, 14),
            "landsat-8",
            12.3,
            {
                name: f"https://example.invalid/LC08_A/{name}.tif"
                for name in ASSETS + ["qa_pixel", "qa_radsat"]
            },
            "T1",
        )
    ]


def test_the_search_options_follow_the_configuration():

    client = FakeClient([])

    config = ef.LandsatConfig(platforms=("landsat-9",), max_scene_cloud=25.0)

    ef.stac_searcher(client, config)(
        SITE_LAT, SITE_LON, date(2020, 5, 16), date(2020, 6, 15)
    )

    assert client.kwargs["query"] == {
        "platform": {"in": ["landsat-9"]},
        "eo:cloud_cover": {"lt": 25.0},
    }


def test_the_acquisition_day_is_the_utc_day():

    from datetime import datetime, timedelta, timezone

    late_evening_in_india = datetime(
        2020, 6, 15, 2, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))
    )

    client = FakeClient([stac_item("LC08_B", late_evening_in_india)])

    (scene,) = ef.stac_searcher(client, ef.LandsatConfig())(
        SITE_LAT, SITE_LON, date(2020, 5, 16), date(2020, 6, 15)
    )

    assert scene.when == date(2020, 6, 14)  # 2020-06-14 20:30 UTC


def test_items_without_a_date_or_without_a_needed_band_are_left_out():

    from datetime import datetime, timezone

    when = datetime(2020, 6, 14, tzinfo=timezone.utc)

    client = FakeClient(
        [
            stac_item("no_swir", when, skip_assets=("swir16",)),
            stac_item("no_qa", when, skip_assets=("qa_pixel",)),
            stac_item("no_radsat", when, skip_assets=("qa_radsat",)),
            stac_item("undated", None),
            stac_item("good", when),
        ]
    )

    scenes = ef.stac_searcher(client, ef.LandsatConfig())(
        SITE_LAT, SITE_LON, date(2020, 5, 16), date(2020, 6, 15)
    )

    assert [sc.id for sc in scenes] == ["good"]


def test_an_item_without_a_collection_category_still_comes_through():

    from datetime import datetime, timezone

    client = FakeClient(
        [stac_item("plain", datetime(2020, 6, 14, tzinfo=timezone.utc), category=None)]
    )

    (scene,) = ef.stac_searcher(client, ef.LandsatConfig())(
        SITE_LAT, SITE_LON, date(2020, 5, 16), date(2020, 6, 15)
    )

    assert scene.category is None


# ===================================================================== Landsat, a whole run

SITES = {"A": 39.1, "B": 40.1, "C": 41.1}


def index_file(
    tmp_path, sites=("A", "B", "C"), day="2020-06-15", name="sample_index.csv"
):

    rows = [
        {
            "sample_id": f"wqp|{s}|{day}",
            "source": "wqp",
            "station_id": s,
            "latitude": f"{SITES[s]:.6f}",
            "longitude": "-75.500000",
            "sample_date": day,
            "n_results": "1",
        }
        for s in sites
    ]

    data = tmp_path / "data"

    write_csv(data / "processed" / "samples" / name, rows, ef.INDEX_FIELDS)

    return data


def landsat_args(data, *extra):

    return ef.build_parser().parse_args(["landsat", "--data", str(data), *extra])


def mixed_world():

    w = World()

    w.scene("a1", days(-3), site=SITES["A"])  # usable

    w.scene("b1", days(2), site=SITES["B"])  # only after the sample

    w.scene("c1", days(-1), qa=window(CLEAR_QA | CLOUD_BIT), site=SITES["C"])  # cloudy

    w.scene("c2", days(-9), qa=window(CLEAR_QA | CLOUD_BIT), site=SITES["C"])

    return w


def landsat_rows(data):

    return read_csv(data / "processed" / "satellite" / "landsat_features.csv")


def test_a_run_writes_one_row_per_sample_in_index_order(tmp_path, capsys):

    data, w = index_file(tmp_path), mixed_world()

    assert ef.run_landsat(landsat_args(data), w.search, w.read) == 0

    rows = landsat_rows(data)

    assert list(rows[0]) == ef.LANDSAT_FIELDS

    assert [(r["sample_id"], r["status"]) for r in rows] == [
        ("wqp|A|2020-06-15", "ok"),
        ("wqp|B|2020-06-15", "no_scene"),
        ("wqp|C|2020-06-15", "no_clear_scene"),
    ]

    ok, none, cloudy = rows

    assert (ok["scene_id"], ok["days_before"], ok["platform"]) == (
        "a1",
        "3",
        "landsat-8",
    )

    assert float(ok["SR_B5"]) == pytest.approx(0.30, abs=1e-4)

    for row in (none, cloudy):  # a missing value is empty, never 0
        assert all(
            row[c] == ""
            for c in [
                *ef.LANDSAT_BANDS,
                "NDWI",
                "MNDWI",
                "NDVI",
                "scene_id",
                "days_before",
            ]
        )

        assert row["note"]

    assert "Landsat: Partial" in capsys.readouterr().out


def test_the_scene_log_lists_only_scenes_that_were_looked_at(tmp_path):

    data, w = index_file(tmp_path), mixed_world()

    ef.run_landsat(landsat_args(data), w.search, w.read)

    log = read_csv(data / "raw" / "landsat" / "scene_candidates.csv")

    assert [
        (e["sample_id"].split("|")[1], e["scene_id"], e["outcome"]) for e in log
    ] == [
        ("A", "a1", "used"),
        ("C", "c1", "too_cloudy"),
        ("C", "c2", "too_cloudy"),
    ]  # B's later scene is not in it

    assert list(log[0]) == ef.LANDSAT_LOG_FIELDS


def test_the_run_settings_are_stored_next_to_the_raw_files(tmp_path):

    data, w = index_file(tmp_path), mixed_world()

    ef.run_landsat(landsat_args(data, "--buffer-m", "60"), w.search, w.read)

    saved = json.loads((data / "raw" / "landsat" / "landsat_run.json").read_text())

    assert saved["settings"] == {
        "collection": "landsat-c2-l2",
        "platforms": ["landsat-8", "landsat-9"],
        "lookback_days": 30,
        "max_scene_cloud": 60.0,
        "min_clear": 0.5,
        "buffer_m": 60.0,
        "scale": 0.0000275,
        "offset": -0.2,
        "qa_bad_bits": 0b111111,
        "qa_radsat_bad_bits": {
            "landsat-8": 2174,
            "landsat-9": 2174,
        },
    }

    assert "numpy" in saved["versions"] and saved["updated_at"].endswith("Z")


def test_the_options_reach_the_scene_logic(tmp_path):

    data = index_file(tmp_path, sites=("A",))

    w = World()

    w.scene("s", days(-40), site=SITES["A"])

    ef.run_landsat(
        landsat_args(data, "--lookback-days", "45", "--buffer-m", "60"),
        w.search,
        w.read,
    )

    assert landsat_rows(data)[0]["status"] == "ok"

    assert w.searches[0][2] == days(-45) and set(w.half_widths) == {60.0}

    w.scene("near", days(-2), site=SITES["A"])  # inside the default 30 days

    ef.run_landsat(landsat_args(data, "--redo"), w.search, w.read)

    assert set(w.half_widths) == {60.0, 90.0}  # the default window is 90 m each side


def test_when_every_sample_has_a_scene_the_tracker_says_downloaded(tmp_path, capsys):

    data = index_file(tmp_path, sites=("A",))

    w = World()

    w.scene("s", days(-1), site=SITES["A"])

    ef.run_landsat(landsat_args(data), w.search, w.read)

    assert "Landsat: Downloaded" in capsys.readouterr().out


def test_a_second_run_does_not_search_again_for_finished_samples(tmp_path):

    data, w = index_file(tmp_path), mixed_world()

    ef.run_landsat(landsat_args(data, "--limit", "2"), w.search, w.read)

    assert [round(s[0], 1) for s in w.searches] == [39.1, 40.1]

    assert [r["sample_id"] for r in landsat_rows(data)] == [
        "wqp|A|2020-06-15",
        "wqp|B|2020-06-15",
    ]

    ef.run_landsat(landsat_args(data), w.search, w.read)

    assert [round(s[0], 1) for s in w.searches] == [39.1, 40.1, 41.1]  # only C was new

    assert [r["status"] for r in landsat_rows(data)] == [
        "ok",
        "no_scene",
        "no_clear_scene",
    ]

    assert (
        len(read_csv(data / "raw" / "landsat" / "scene_candidates.csv")) == 3
    )  # earlier log entries survived

    before = list(w.searches)

    ef.run_landsat(landsat_args(data), w.search, w.read)

    assert w.searches == before  # nothing left to do


def test_limit_leaves_the_rest_for_later_and_the_tracker_says_partial(tmp_path, capsys):

    data, w = index_file(tmp_path), mixed_world()

    ef.run_landsat(landsat_args(data, "--limit", "1"), w.search, w.read)

    out = capsys.readouterr().out

    assert "3 samples, 0 done, 1 to do now" in out

    assert "Landsat: Partial  1 ok  (of 3 samples)" in out


def test_samples_that_raised_an_error_are_tried_again_and_the_others_are_not(tmp_path):

    data, w = index_file(tmp_path), mixed_world()

    broken = {"on": True}

    def flaky(lat, lon, start, end):

        if broken["on"] and round(lat, 1) == 40.1:
            raise RuntimeError("503 from the STAC server")

        return w.search(lat, lon, start, end)

    ef.run_landsat(landsat_args(data), flaky, w.read)

    rows = {r["sample_id"].split("|")[1]: r for r in landsat_rows(data)}

    assert rows["B"]["status"] == "error" and "RuntimeError: 503" in rows["B"]["note"]

    assert (rows["A"]["status"], rows["C"]["status"]) == ("ok", "no_clear_scene")

    broken["on"] = False

    w.searches.clear()

    ef.run_landsat(landsat_args(data), flaky, w.read)

    assert [round(s[0], 1) for s in w.searches] == [40.1]  # only the failed one

    assert {r["sample_id"].split("|")[1]: r["status"] for r in landsat_rows(data)} == {
        "A": "ok",
        "B": "no_scene",
        "C": "no_clear_scene",
    }


def test_rows_follow_the_sample_list_even_when_earlier_samples_arrive_later(tmp_path):

    data, w = index_file(tmp_path, sites=("B", "C")), mixed_world()

    ef.run_landsat(landsat_args(data), w.search, w.read)

    index_file(
        tmp_path, sites=("A", "B", "C")
    )  # a sample is added in front of the others

    ef.run_landsat(landsat_args(data), w.search, w.read)

    assert [r["sample_id"].split("|")[1] for r in landsat_rows(data)] == ["A", "B", "C"]


def test_a_table_made_with_other_settings_is_never_extended(tmp_path):

    data, w = index_file(tmp_path), mixed_world()

    ef.run_landsat(landsat_args(data), w.search, w.read)

    with pytest.raises(SystemExit) as err:
        ef.run_landsat(landsat_args(data, "--max-scene-cloud", "30"), w.search, w.read)

    assert (
        "other settings" in str(err.value)
        and "--redo" in str(err.value)
        and '"max_scene_cloud": 60.0' in str(err.value)
    )

    ef.run_landsat(
        landsat_args(data, "--max-scene-cloud", "30", "--redo"), w.search, w.read
    )

    saved = json.loads((data / "raw" / "landsat" / "landsat_run.json").read_text())

    assert saved["settings"]["max_scene_cloud"] == 30.0 and len(landsat_rows(data)) == 3


def test_a_table_without_its_settings_file_is_not_trusted(tmp_path):

    data, w = index_file(tmp_path), mixed_world()

    ef.run_landsat(landsat_args(data), w.search, w.read)

    (data / "raw" / "landsat" / "landsat_run.json").unlink()

    with pytest.raises(SystemExit) as err:
        ef.run_landsat(landsat_args(data), w.search, w.read)

    assert "unknown" in str(err.value) and "--redo" in str(err.value)


def test_a_dry_run_reads_and_writes_nothing(tmp_path, capsys):

    data, w = index_file(tmp_path), mixed_world()

    assert ef.run_landsat(landsat_args(data, "--dry-run"), w.search, w.read) == 0

    out = capsys.readouterr().out

    assert (
        "would search landsat-c2-l2 at (39.1000, -75.5000) from 2020-05-16 to 2020-06-15"
        in out
        and "DRY RUN" in out
    )

    assert (
        w.searches == []
        and not (data / "processed" / "satellite").exists()
        and not (data / "raw").exists()
    )


def test_ten_errors_in_a_row_stop_the_run_and_the_progress_is_kept(tmp_path, capsys):

    data = index_file(tmp_path, sites=("A",) * 1)

    rows = [
        {
            "sample_id": f"wqp|A|2020-06-{d:02d}",
            "source": "wqp",
            "station_id": "A",
            "latitude": "39.1",
            "longitude": "-75.5",
            "sample_date": f"2020-06-{d:02d}",
            "n_results": "1",
        }
        for d in range(1, 13)
    ]

    write_csv(data / "processed" / "samples" / "sample_index.csv", rows)

    calls = []

    def down(lat, lon, start, end):

        calls.append(end)

        raise ConnectionError("no route to host")

    assert ef.run_landsat(landsat_args(data), down, lambda *a: None) == 1

    assert len(calls) == 10

    assert "Stopping: 10 errors in a row" in capsys.readouterr().out

    assert [r["status"] for r in landsat_rows(data)] == ["error"] * 10


def test_a_success_resets_the_error_streak(tmp_path):

    rows = [
        {
            "sample_id": f"s{k}",
            "latitude": "39.1",
            "longitude": "-75.5",
            "sample_date": "2020-06-15",
        }
        for k in range(19)
    ]

    path = tmp_path / "many.csv"

    write_csv(path, rows)

    w = World()

    w.scene("s", days(-1))

    count = {"n": 0}

    def search(lat, lon, start, end):

        count["n"] += 1

        if count["n"] != 10:  # nine failures, one success, nine failures
            raise OSError("flaky")

        return w.search(lat, lon, start, end)

    code = ef.run_landsat(
        landsat_args(tmp_path / "data", "--samples", str(path)), search, w.read
    )

    assert code == 0 and count["n"] == 19


def test_an_interrupted_run_keeps_what_it_finished(tmp_path):

    data = index_file(tmp_path, sites=("A",))

    rows = [
        {
            "sample_id": f"s{k:02d}",
            "latitude": "39.1",
            "longitude": "-75.5",
            "sample_date": "2020-06-15",
        }
        for k in range(30)
    ]

    path = tmp_path / "many.csv"

    write_csv(path, rows)

    w = World()

    w.scene("s", days(-1))

    count = {"n": 0}

    def search(lat, lon, start, end):

        count["n"] += 1

        if count["n"] == 25:
            raise KeyboardInterrupt

        return w.search(lat, lon, start, end)

    on_disk_at_25 = []

    plain_search = search

    def search(lat, lon, start, end):  # noqa: F811 - also looks at the disk mid-run

        if count["n"] == 24:
            table = data / "processed" / "satellite" / "landsat_features.csv"

            on_disk_at_25.append(len(read_csv(table)) if table.exists() else 0)

        return plain_search(lat, lon, start, end)

    args = landsat_args(data, "--samples", str(path))

    with pytest.raises(KeyboardInterrupt):
        ef.run_landsat(args, search, w.read)

    assert on_disk_at_25 == [20]  # saved every 20 samples, not only at the end

    assert len(landsat_rows(data)) == 24  # the 24 finished samples are on disk

    count["n"] = 100

    ef.run_landsat(args, search, w.read)

    assert (
        len(landsat_rows(data)) == 30 and count["n"] == 106
    )  # only the missing six were searched


def test_a_file_open_in_excel_does_not_crash_the_run(tmp_path, capsys, monkeypatch):

    data, w = index_file(tmp_path), mixed_world()

    real = ef.write_csv

    state = {"locked": True}

    def locked(path, fields, rows):

        if state["locked"]:
            raise PermissionError(13, "Permission denied", str(path))

        return real(path, fields, rows)

    monkeypatch.setattr(ef, "write_csv", locked)

    assert ef.run_landsat(landsat_args(data), w.search, w.read) == 0

    assert "open in Excel" in capsys.readouterr().out

    state["locked"] = False

    ef.run_landsat(
        landsat_args(data), w.search, w.read
    )  # nothing was saved, so everything is redone

    assert len(landsat_rows(data)) == 3


def test_samples_older_than_landsat_8_are_called_out_unless_older_satellites_are_allowed(
    tmp_path, capsys
):

    data = index_file(tmp_path, sites=("A",), day="2011-05-01")

    w = World()

    ef.run_landsat(landsat_args(data, "--dry-run"), w.search, w.read)

    assert "older than Landsat 8" in capsys.readouterr().out

    ef.run_landsat(
        landsat_args(data, "--dry-run", "--platforms", "landsat-8", "landsat-7"),
        w.search,
        w.read,
    )

    assert "older than Landsat 8" not in capsys.readouterr().out


def test_other_column_names_and_date_formats_can_be_given(tmp_path):

    path = tmp_path / "mine.csv"

    write_csv(path, [{"sid": "x1", "la": "39.1", "lo": "-75.5", "dt": "15-06-2020"}])

    w = World()

    w.scene("s", days(-2))

    args = landsat_args(
        tmp_path / "data",
        "--samples",
        str(path),
        "--id-col",
        "sid",
        "--lat-col",
        "la",
        "--lon-col",
        "lo",
        "--date-col",
        "dt",
        "--date-format",
        "%d-%m-%Y",
    )

    ef.run_landsat(args, w.search, w.read)

    row = landsat_rows(tmp_path / "data")[0]

    assert (row["sample_id"], row["sample_date"], row["status"]) == (
        "x1",
        "2020-06-15",
        "ok",
    )


def test_a_run_with_the_real_pixel_reader_on_local_rasters(tmp_path, monkeypatch):
    """Only the search is faked here: reading, caching and closing the eight rasters is the real code."""

    pytest.importorskip("rasterio")

    hrefs = {
        name: make_tif(
            tmp_path / f"{name}.tif",
            array=np.full(
                (100, 100),
                CLEAR_QA
                if name == "qa_pixel"
                else 0
                if name == "qa_radsat"
                else dn(REFLECTANCE[name]),
                dtype=np.uint16,
            ),
        )
        for name in ASSETS + ["qa_pixel", "qa_radsat"]
    }

    scene = ef.Scene("LC08_local", days(-4), "landsat-8", 7.0, hrefs, "T1")

    data = index_file(tmp_path, sites=("A",))

    caches = []

    class Recording(ef.DatasetCache):
        def __init__(self, *args, **kwargs):

            super().__init__(*args, **kwargs)

            caches.append(self)

    monkeypatch.setattr(ef, "DatasetCache", Recording)

    assert (
        ef.run_landsat(landsat_args(data), search=lambda lat, lon, start, end: [scene])
        == 0
    )

    row = landsat_rows(data)[0]

    assert (row["status"], row["scene_id"], row["days_before"], row["n_pixels"]) == (
        "ok",
        "LC08_local",
        "4",
        "49",
    )

    assert float(row["SR_B5"]) == pytest.approx(REFLECTANCE["nir08"], abs=1e-4)

    assert float(row["NDWI"]) == pytest.approx(-0.5, abs=1e-3)

    assert len(caches) == 1 and not caches[0].items  # every raster was closed again


def test_a_sample_list_that_is_empty_after_cleaning_is_an_error(tmp_path):

    path = tmp_path / "bad.csv"

    write_csv(
        path,
        [{"sample_id": "a", "latitude": "x", "longitude": "y", "sample_date": "z"}],
    )

    with pytest.raises(SystemExit) as err:
        ef.run_landsat(
            landsat_args(tmp_path / "data", "--samples", str(path)),
            lambda *a: [],
            lambda *a: None,
        )

    assert "no usable samples" in str(err.value)


# ================================================================================ TerraClimate

VARIABLES = [
    "ppt",
    "tmax",
    "tmin",
    "aet",
    "pet",
    "pdsi",
]  # encoded in the test values as 1..6

HOLES = {
    (5, 4): VARIABLES,
    (0, 0): ["pdsi"],
}  # cell (5, 4) is empty in every variable; (0, 0) only in pdsi


def climate(months=36, holes=None):
    """36 months from 2019-01 on an 8 x 8 grid of 0.5 degree cells; every value tells where it came from."""

    xr = pytest.importorskip("xarray")

    t, i, j = np.meshgrid(np.arange(months), np.arange(8), np.arange(8), indexing="ij")

    data = {
        name: (
            ("time", "lat", "lon"),
            (k * 10000 + t * 100 + i * 10 + j).astype("float32"),
        )
        for k, name in enumerate(VARIABLES, 1)
    }

    start = np.datetime64("2019-01")

    ds = xr.Dataset(
        data,
        coords={
            "time": np.arange(start, start + np.timedelta64(months, "M")).astype(
                "datetime64[ns]"
            ),
            "lat": 40.25 - 0.5 * np.arange(8),
            "lon": -76.6 + 0.5 * np.arange(8),
        },
    )

    for (ci, cj), names in (holes or {}).items():
        for name in names:
            ds[name][:, ci, cj] = np.nan

    return ds


def value(var, t, i, j):

    return float((VARIABLES.index(var) + 1) * 10000 + t * 100 + i * 10 + j)


def on_disk(ds, tmp_path, name="tc.zarr"):
    """The same data as a chunked zarr store, opened lazily the way the real one is (12 x 4 x 4 chunks)."""

    xr = pytest.importorskip("xarray")

    size = {"time": 12, "lat": 4, "lon": 4}

    ds.to_zarr(
        tmp_path / name,
        mode="w",
        zarr_format=2,
        consolidated=True,
        encoding={
            v: {"chunks": tuple(size[d] for d in ds[v].dims)} for v in ds.data_vars
        },
    )

    return xr.open_dataset(tmp_path / name, engine="zarr", chunks=None)


@pytest.fixture(params=["memory", "zarr", "zarr_axes_reordered"])
def store(request, tmp_path):

    ds = climate(holes=HOLES)

    if request.param == "memory":
        return ds

    return on_disk(
        ds.transpose("lat", "lon", "time")
        if request.param == "zarr_axes_reordered"
        else ds,
        tmp_path,
    )


class CountingDataset:
    """Wraps a dataset and records every slab that is actually read: (variable, {axis: slice})."""

    def __init__(self, ds):

        self.ds, self.reads = ds, []

    def __getitem__(self, name):

        return (
            CountingArray(self.ds[name], self, name)
            if name in self.ds.data_vars
            else self.ds[name]
        )

    def __getattr__(self, name):

        return getattr(self.ds, name)


class CountingArray:
    def __init__(self, array, owner, name, slab=None):

        self.array, self.owner, self.name, self.slab = array, owner, name, slab

    def transpose(self, *dims):

        return CountingArray(self.array.transpose(*dims), self.owner, self.name)

    def isel(self, **slices):

        return CountingArray(self.array.isel(**slices), self.owner, self.name, slices)

    @property
    def values(self):

        self.owner.reads.append((self.name, self.slab))

        return self.array.values

    def __getattr__(self, name):

        return getattr(self.array, name)


# name, latitude, longitude, day, expected status, expected (time index, lat index, lon index)

CASES = [
    ("a_june_2020", 39.8, -75.9, date(2020, 6, 15), "ok", (17, 1, 1)),
    ("b_last_month", 37.3, -73.2, date(2021, 12, 31), "ok", (35, 6, 7)),
    ("c_first_month", 39.8, -75.9, date(2019, 1, 1), "ok", (0, 1, 1)),
    ("d_dec_2019", 38.7, -75.6, date(2019, 12, 5), "ok", (11, 3, 2)),
    ("e_jan_5", 38.2, -75.6, date(2020, 1, 5), "ok", (12, 4, 2)),
    ("f_jan_31", 38.2, -75.6, date(2020, 1, 31), "ok", (12, 4, 2)),
    ("g_leap_day", 39.8, -75.9, date(2020, 2, 29), "ok", (13, 1, 1)),
    ("h_one_variable_empty", 40.2, -76.55, date(2020, 6, 15), "ok", (17, 0, 0)),
    ("i_after", 39.8, -75.9, date(2022, 1, 10), "after_coverage", None),
    ("j_before", 39.8, -75.9, date(2018, 12, 31), "before_coverage", None),
    ("k_north_of_grid", 60.0, -75.9, date(2020, 6, 15), "outside_grid", None),
    ("l_east_of_grid", 39.8, -10.0, date(2020, 6, 15), "outside_grid", None),
    ("m_all_empty", 37.75, -74.6, date(2020, 6, 15), "no_data", None),
    ("n_top_edge_inside", 40.45, -75.9, date(2020, 6, 15), "ok", (17, 0, 1)),
    ("o_just_north_of_the_edge", 40.55, -75.9, date(2020, 6, 15), "outside_grid", None),
    ("p_west_edge_inside", 39.8, -76.8, date(2020, 6, 15), "ok", (17, 1, 0)),
    ("q_just_west_of_the_edge", 39.8, -76.9, date(2020, 6, 15), "outside_grid", None),
]


def tc_samples(cases=CASES):

    return [ef.Sample(name, lat, lon, day) for name, lat, lon, day, *_ in cases]


def test_each_sample_gets_its_own_cell_in_its_own_calendar_month(store):

    rows = {
        r["sample_id"]: r
        for r in ef.terraclimate_rows(tc_samples(), store, ef.TERRACLIMATE_DEFAULT)
    }

    for name, lat, lon, day, status, where in CASES:
        row = rows[name]

        assert row["status"] == status, name

        assert row["month"] == f"{day:%Y-%m}" and row["sample_date"] == day.isoformat()

        if where is None:
            assert not set(ef.TERRACLIMATE_DEFAULT) & set(row), (
                name
            )  # no numbers at all

            continue

        t, i, j = where

        assert (row["grid_lat"], row["grid_lon"]) == (
            f"{40.25 - 0.5 * i:.5f}",
            f"{-76.6 + 0.5 * j:.5f}",
        ), name

        for var in ef.TERRACLIMATE_DEFAULT:
            if name == "h_one_variable_empty" and var == "pdsi":
                continue

            assert float(row[var]) == value(ef.TERRACLIMATE_VARS[var], t, i, j), (
                name,
                var,
            )


def test_checklist_names_are_filled_from_the_planetary_computer_variables(store):

    row = ef.terraclimate_rows(
        tc_samples(CASES[:1]), store, list(ef.TERRACLIMATE_VARS)[:5]
    )[0]

    assert {v: float(row[v]) for v in ("pr", "tmmx", "tmmn", "aet", "pet")} == {
        "pr": value("ppt", 17, 1, 1),
        "tmmx": value("tmax", 17, 1, 1),
        "tmmn": value("tmin", 17, 1, 1),
        "aet": value("aet", 17, 1, 1),
        "pet": value("pet", 17, 1, 1),
    }


def test_one_empty_variable_stays_empty_while_the_others_are_kept(store):

    row = ef.terraclimate_rows(tc_samples([CASES[7]]), store, ef.TERRACLIMATE_DEFAULT)[
        0
    ]

    assert row["status"] == "ok" and "pdsi" not in row  # empty, not 0

    assert float(row["pr"]) == value("ppt", 17, 0, 0)


def test_the_month_of_the_sample_is_used_not_the_day_or_a_later_month(store):

    jan_5, jan_31 = (
        ef.terraclimate_rows(tc_samples([c]), store, ["pr"])[0]
        for c in (CASES[4], CASES[5])
    )

    assert jan_5["pr"] == jan_31["pr"] == f"{value('ppt', 12, 4, 2):g}"


def many_samples(n, start=date(2020, 1, 1), step=9, lat=39.8, lon=-75.9):

    return [
        ef.Sample(f"s{k}", lat, lon, start + timedelta(days=step * k)) for k in range(n)
    ]


@pytest.fixture(params=["as_stored", "axes_reordered"])
def counted(request, tmp_path):

    ds = climate()

    return CountingDataset(
        on_disk(
            ds.transpose("lat", "lon", "time")
            if request.param == "axes_reordered"
            else ds,
            tmp_path,
        )
    )


def test_a_chunked_store_is_read_one_chunk_at_a_time_not_one_sample_at_a_time(counted):

    rows = ef.terraclimate_rows(
        many_samples(40), counted, ef.TERRACLIMATE_DEFAULT
    )  # all in 2020, one cell

    assert all(r["status"] == "ok" for r in rows)

    assert len(counted.reads) == len(ef.TERRACLIMATE_DEFAULT)  # one read per variable


def test_samples_in_different_chunks_read_each_chunk_once_per_variable(counted):

    spread = [
        CASES[0],
        CASES[3],
        CASES[4],
        CASES[1],
    ]  # time blocks 1, 0, 1 (other lat tile), 2 (other tiles)

    samples = tc_samples(spread) + many_samples(
        10
    )  # plus ten more in an already-needed chunk

    ef.terraclimate_rows(samples, counted, ["pr", "pet"])

    assert len(counted.reads) == 2 * 4

    limits = {"time": 12, "lat": 4, "lon": 4}

    for _, slab in counted.reads:  # no read is bigger than one stored chunk
        assert all(s.stop - s.start <= limits[axis] for axis, s in slab.items())


def test_a_store_that_reports_no_chunks_is_still_read_in_bounded_blocks():

    ds = climate()

    assert "chunks" not in ds["ppt"].encoding

    assert ef.chunk_shape(ds["ppt"]) == (
        12,
        8,
        8,
    )  # capped by the array here; (12, 128, 128) at most

    big = SimpleNamespace(
        encoding={},
        dims=("time", "lat", "lon"),
        sizes={"time": 768, "lat": 4320, "lon": 8640},
    )

    assert ef.chunk_shape(big) == ef.UNCHUNKED_BLOCK == (12, 128, 128)


def test_chunk_shape_follows_the_stored_axis_order(tmp_path):

    reordered = on_disk(climate().transpose("lat", "lon", "time"), tmp_path)

    assert reordered["ppt"].dims == ("lat", "lon", "time")

    assert ef.chunk_shape(reordered["ppt"]) == (12, 4, 4)


def test_a_variable_the_store_does_not_have_is_named_in_the_error(store):

    store = store.drop_vars("pdsi")

    with pytest.raises(SystemExit) as err:
        ef.terraclimate_rows(tc_samples(CASES[:1]), store, ["pr", "pdsi"])

    assert "no variable pdsi" in str(err.value) and "ppt" in str(err.value)


def test_a_gap_in_the_time_axis_is_no_data_not_a_neighbouring_month():

    ds = climate()

    ds = ds.isel(time=[k for k in range(36) if k != 17])  # 2020-06 is missing

    rows = ef.terraclimate_rows(
        tc_samples(CASES[:1]) + tc_samples([CASES[2]]), ds, ["pr"]
    )

    assert (rows[0]["status"], rows[1]["status"]) == ("no_data", "ok")

    assert "pr" not in rows[0]


# ------------------------------------------------------------------------- a whole run


def tc_index(tmp_path, cases=CASES):

    rows = [
        {
            "sample_id": name,
            "source": "wqp",
            "station_id": name,
            "latitude": f"{lat:.6f}",
            "longitude": f"{lon:.6f}",
            "sample_date": day.isoformat(),
            "n_results": "1",
        }
        for name, lat, lon, day, *_ in cases
    ]

    data = tmp_path / "data"

    write_csv(
        data / "processed" / "samples" / "sample_index.csv", rows, ef.INDEX_FIELDS
    )

    return data


def tc_args(data, *extra):

    return ef.build_parser().parse_args(["terraclimate", "--data", str(data), *extra])


def tc_rows(data):

    return read_csv(data / "processed" / "climate" / "terraclimate_features.csv")


def test_a_run_writes_the_checklist_columns_and_keeps_missing_values_empty(
    tmp_path, capsys
):

    data = tc_index(tmp_path)

    assert ef.run_terraclimate(tc_args(data), climate(holes=HOLES)) == 0

    rows = tc_rows(data)

    assert list(rows[0]) == [
        "sample_id",
        "sample_date",
        "latitude",
        "longitude",
        "status",
        "month",
        "grid_lat",
        "grid_lon",
        "pr",
        "tmmx",
        "tmmn",
        "aet",
        "pet",
        "pdsi",
    ]

    assert [r["sample_id"] for r in rows] == [c[0] for c in CASES]  # index order

    by_id = {r["sample_id"]: r for r in rows}

    assert float(by_id["a_june_2020"]["pr"]) == value("ppt", 17, 1, 1)

    assert float(by_id["a_june_2020"]["tmmx"]) == value("tmax", 17, 1, 1)

    for name in ("i_after", "j_before", "k_north_of_grid", "m_all_empty"):
        assert all(by_id[name][v] == "" for v in ef.TERRACLIMATE_DEFAULT), name

    assert (
        by_id["h_one_variable_empty"]["pdsi"] == ""
        and by_id["h_one_variable_empty"]["pr"] != ""
    )

    out = capsys.readouterr().out

    assert "1 samples are after 2021-12" in out and "Partial" in out

    assert "dataset: 36 months, 2019-01 to 2021-12" in out


def test_the_units_and_variable_names_are_recorded_with_the_run(tmp_path):

    data = tc_index(tmp_path)

    ef.run_terraclimate(tc_args(data, "--vars", "pr", "pdsi"), climate())

    saved = json.loads(
        (data / "raw" / "terraclimate" / "terraclimate_run.json").read_text()
    )["settings"]

    assert saved["names"] == {"pr": "ppt", "pdsi": "pdsi"} and saved["units"] == {
        "pr": "mm",
        "pdsi": "unitless",
    }

    assert saved["month_rule"] == "calendar month of the sample"

    assert list(tc_rows(data)[0])[-2:] == ["pr", "pdsi"]


def test_when_every_sample_is_inside_the_coverage_the_tracker_says_downloaded(
    tmp_path, capsys
):

    data = tc_index(tmp_path, CASES[:7])

    ef.run_terraclimate(tc_args(data), climate())

    assert "TerraClimate: Downloaded  7 ok  (of 7 samples)" in capsys.readouterr().out


def test_a_second_run_does_not_open_the_store_when_nothing_is_left(
    tmp_path, monkeypatch
):

    data = tc_index(tmp_path, CASES[:3])

    ef.run_terraclimate(tc_args(data), climate())

    before = (data / "processed" / "climate" / "terraclimate_features.csv").read_text()

    def must_not_open():

        raise AssertionError("the store was opened although every sample was done")

    monkeypatch.setattr(ef, "open_terraclimate", must_not_open)

    assert ef.run_terraclimate(tc_args(data)) == 0

    assert (
        data / "processed" / "climate" / "terraclimate_features.csv"
    ).read_text() == before


def test_new_samples_are_added_and_finished_ones_are_not_read_again(tmp_path):

    data = tc_index(tmp_path, CASES[:2])

    ef.run_terraclimate(tc_args(data), climate())

    tc_index(tmp_path, CASES[:4])

    counted = CountingDataset(climate())

    ef.run_terraclimate(tc_args(data), counted)

    assert [r["sample_id"] for r in tc_rows(data)] == [c[0] for c in CASES[:4]]

    assert len(counted.reads) == len(
        ef.TERRACLIMATE_DEFAULT
    )  # one block, only the new samples


def test_a_table_made_with_other_variables_is_never_extended(tmp_path):

    data = tc_index(tmp_path, CASES[:2])

    ef.run_terraclimate(tc_args(data, "--vars", "pr"), climate())

    with pytest.raises(SystemExit) as err:
        ef.run_terraclimate(tc_args(data, "--vars", "pr", "pet"), climate())

    assert "other settings" in str(err.value) and "--redo" in str(err.value)

    ef.run_terraclimate(tc_args(data, "--vars", "pr", "pet", "--redo"), climate())

    assert list(tc_rows(data)[0])[-2:] == ["pr", "pet"]


def test_a_terraclimate_dry_run_reads_and_writes_nothing(tmp_path, capsys, monkeypatch):

    data = tc_index(tmp_path)

    monkeypatch.setattr(
        ef, "open_terraclimate", lambda: pytest.fail("opened the store in a dry run")
    )

    assert ef.run_terraclimate(tc_args(data, "--dry-run")) == 0

    assert (
        "DRY RUN" in capsys.readouterr().out
        and not (data / "processed" / "climate").exists()
    )


def test_limit_applies_to_samples_still_to_do(tmp_path):

    data = tc_index(tmp_path, CASES[:5])

    ef.run_terraclimate(tc_args(data, "--limit", "2"), climate())

    assert len(tc_rows(data)) == 2

    ef.run_terraclimate(tc_args(data, "--limit", "2"), climate())

    assert [r["sample_id"] for r in tc_rows(data)] == [c[0] for c in CASES[:4]]


# ------------------------------------------------------------- how the store is opened


def signed_asset(fields, monkeypatch):

    planetary_computer = pytest.importorskip("planetary_computer")

    pystac = pytest.importorskip("pystac")

    import planetary_computer.sas as sas

    monkeypatch.setattr(
        sas,
        "get_token",
        lambda account, container, *a, **k: SimpleNamespace(token="SAS-TOKEN"),
    )

    return planetary_computer.sign_inplace(
        pystac.Asset(href="az://cpdata/terraclimate.zarr", extra_fields=fields)
    )


KWARGS = {"chunks": {}, "engine": "zarr", "consolidated": True}

SECURED = {"account_name": "cpdataeuwest", "credential": "SAS-TOKEN"}


@pytest.mark.parametrize(
    "fields",
    [
        {
            "xarray:open_kwargs": {
                **KWARGS,
                "storage_options": {"account_name": "cpdataeuwest"},
            }
        },
        {
            "xarray:open_kwargs": dict(KWARGS),
            "xarray:storage_options": {"account_name": "cpdataeuwest"},
        },
        {
            "xarray:open_kwargs": {
                **KWARGS,
                "storage_options": {"account_name": "cpdataeuwest"},
            },
            "xarray:storage_options": {"account_name": "cpdataeuwest"},
        },
    ],
    ids=[
        "options in open_kwargs",
        "options beside open_kwargs",
        "options in both places",
    ],
)
def test_the_access_token_reaches_the_storage_options_wherever_the_catalogue_puts_them(
    fields, monkeypatch
):

    href, options = ef.terraclimate_open_args(signed_asset(fields, monkeypatch))

    assert href == "az://cpdata/terraclimate.zarr"

    assert options == {
        "engine": "zarr",
        "consolidated": True,
        "storage_options": SECURED,
    }

    assert "chunks" not in options  # no dask: only the chunks we ask for are read


def test_storage_options_given_in_both_places_are_combined_not_chosen_between(
    monkeypatch,
):

    fields = {
        "xarray:open_kwargs": {
            **KWARGS,
            "storage_options": {"account_name": "cpdataeuwest", "retries": 3},
        },
        "xarray:storage_options": {"account_name": "cpdataeuwest"},
    }

    _, options = ef.terraclimate_open_args(signed_asset(fields, monkeypatch))

    assert options["storage_options"] == {**SECURED, "retries": 3}


def test_a_store_without_storage_options_is_opened_without_them(monkeypatch):

    _, options = ef.terraclimate_open_args(
        signed_asset({"xarray:open_kwargs": {"consolidated": True}}, monkeypatch)
    )

    assert options == {
        "consolidated": True,
        "engine": "zarr",
    }  # zarr is the default engine


def test_the_store_is_opened_lazily_with_the_signed_options(monkeypatch):

    xr = pytest.importorskip("xarray")

    asset = signed_asset(
        {
            "xarray:open_kwargs": {
                **KWARGS,
                "storage_options": {"account_name": "cpdataeuwest"},
            }
        },
        monkeypatch,
    )

    client = SimpleNamespace(
        get_collection=lambda name: (
            SimpleNamespace(assets={"zarr-abfs": asset})
            if name == "terraclimate"
            else None
        )
    )

    seen = {}

    monkeypatch.setattr(ef, "open_stac", lambda: client)

    monkeypatch.setattr(
        xr, "open_dataset", lambda href, **kw: seen.update(href=href, **kw) or "dataset"
    )

    assert ef.open_terraclimate() == "dataset"

    assert seen == {
        "href": "az://cpdata/terraclimate.zarr",
        "chunks": None,
        "engine": "zarr",
        "consolidated": True,
        "storage_options": SECURED,
    }


@pytest.mark.parametrize(
    "collection, words",
    [
        (SimpleNamespace(assets={"zarr-https": 1}), "zarr-https"),
        (None, "no such collection"),
    ],
)
def test_a_changed_catalogue_is_reported_in_plain_words(collection, words, monkeypatch):

    pytest.importorskip("xarray")

    monkeypatch.setattr(
        ef, "open_stac", lambda: SimpleNamespace(get_collection=lambda name: collection)
    )

    with pytest.raises(SystemExit) as err:
        ef.open_terraclimate()

    assert "zarr-abfs" in str(err.value) and words in str(err.value)


def test_an_unreachable_catalogue_is_reported_in_one_line_with_the_next_step(
    monkeypatch,
):

    pystac_client = pytest.importorskip("pystac_client")

    pytest.importorskip("planetary_computer")

    def offline(*args, **kwargs):

        raise ConnectionError("Name or service not known")

    monkeypatch.setattr(pystac_client.Client, "open", offline)

    with pytest.raises(SystemExit) as err:
        ef.open_stac()

    text = str(err.value)

    assert (
        "cannot reach the Planetary Computer catalogue (ConnectionError: Name or service not known)"
        in text
    )

    assert "extract_features.py check" in text


def test_a_store_that_refuses_to_open_is_reported_in_one_line_with_the_next_step(
    monkeypatch,
):

    xr = pytest.importorskip("xarray")

    asset = SimpleNamespace(href="az://cpdata/terraclimate.zarr", extra_fields={})

    def refused(href, **kwargs):

        raise OSError("403 This request is not authorized")

    monkeypatch.setattr(
        ef,
        "open_stac",
        lambda: SimpleNamespace(
            get_collection=lambda name: SimpleNamespace(assets={"zarr-abfs": asset})
        ),
    )

    monkeypatch.setattr(xr, "open_dataset", refused)

    with pytest.raises(SystemExit) as err:
        ef.open_terraclimate()

    assert (
        "could not open the TerraClimate store (OSError: 403 This request is not authorized)"
        in str(err.value)
    )

    assert "extract_features.py check" in str(err.value)


# --------------------------------------------------------- the optional libraries are optional


@pytest.fixture
def without_optional_libraries(monkeypatch):

    for name in (
        "rasterio",
        "pystac_client",
        "planetary_computer",
        "xarray",
        "zarr",
        "adlfs",
    ):
        monkeypatch.setitem(
            sys.modules, name, None
        )  # `import name` now raises ImportError


def test_plans_and_the_index_work_without_the_optional_libraries(
    tmp_path, without_optional_libraries, capsys
):

    data = index_file(tmp_path)

    assert ef.main(["landsat", "--data", str(data), "--dry-run"]) == 0

    assert ef.main(["terraclimate", "--data", str(data), "--dry-run"]) == 0

    assert (
        ef.main(
            [
                "index",
                "--data",
                str(
                    wqp_folder(
                        tmp_path / "w",
                        [wqx3_result("S", "2020-01-01")],
                        [wqx3_site("S", "39.1", "-75.5")],
                    )
                ),
            ]
        )
        == 0
    )


@pytest.mark.parametrize("command", ["landsat", "terraclimate"])
def test_a_real_run_without_the_libraries_says_what_to_install(
    tmp_path, without_optional_libraries, command
):

    with pytest.raises(SystemExit) as err:
        ef.main([command, "--data", str(index_file(tmp_path))])

    assert "pip install -r requirements-extract.txt" in str(err.value)


# ------------------------------------------------------------------------------- check


def check_setup(monkeypatch, tmp_path, store):

    tif = make_tif(tmp_path / "qa.tif")

    scene = ef.Scene(
        "LC08_test", date(2020, 6, 10), "landsat-8", 5.0, {"qa_pixel": tif , "qa_radsat": tif,}, "T1",
    )

    monkeypatch.setattr(ef, "open_stac", lambda: object())

    monkeypatch.setattr(
        ef, "stac_searcher", lambda client, cfg: lambda lat, lon, start, end: [scene]
    )

    monkeypatch.setattr(ef, "open_terraclimate", lambda: store)


def test_check_walks_through_every_step_and_reports_ok(tmp_path, monkeypatch, capsys):

    check_setup(monkeypatch, tmp_path, climate())

    assert ef.main(["check"]) == 0

    out = capsys.readouterr().out

    assert "[FAILED]" not in out and "All checks passed." in out

    assert "search the STAC API: 1 scenes, newest LC08_test (2020-06-10)" in out

    assert "read pixels from a scene: QA windows (7, 7)" in out

    assert "open the zarr store: 36 months, 2019-01 to 2021-12" in out

    assert "precipitation in 2020-06 at 39.25000, -75.60000: 11722 mm" in out


def test_check_reports_every_failure_and_still_runs_the_other_steps(
    monkeypatch, capsys
):

    def blocked():

        raise ConnectionError("proxy refused the connection")

    monkeypatch.setattr(ef, "open_stac", blocked)

    monkeypatch.setattr(
        ef,
        "open_terraclimate",
        lambda: (_ for _ in ()).throw(SystemExit("error: no zarr")),
    )

    assert ef.main(["check"]) == 1

    out = capsys.readouterr().out

    assert (
        "[FAILED] search the STAC API: ConnectionError: proxy refused the connection"
        in out
    )

    assert "[FAILED] open the zarr store: SystemExit: error: no zarr" in out

    assert (
        "read pixels from a scene" not in out and "read one value" not in out
    )  # nothing to read from

    assert "2 check(s) failed: search the STAC API, open the zarr store" in out


def test_check_says_so_when_the_search_finds_nothing(monkeypatch, capsys):

    monkeypatch.setattr(ef, "open_stac", lambda: object())

    monkeypatch.setattr(ef, "stac_searcher", lambda client, cfg: lambda *a: [])

    monkeypatch.setattr(ef, "open_terraclimate", lambda: climate())

    assert ef.main(["check"]) == 1

    assert "returned no scenes" in capsys.readouterr().out
