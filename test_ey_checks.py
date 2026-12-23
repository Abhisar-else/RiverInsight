"""Tests for ey_checks.py. They use small made-up tables: no challenge data is needed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent, HERE.parent / "src"):
    if (candidate / "ey_checks.py").exists():
        sys.path.insert(0, str(candidate))
        break
import ey_checks as ey  # noqa: E402

KEY = ey.KEY
TARGETS = ey.TARGETS


def labels_frame(rows):
    """rows: (lat, lon, 'dd-mm-yyyy', alkalinity, conductance, drp)."""
    return ey.parse_dates(pd.DataFrame(rows, columns=KEY + TARGETS))


def landsat_frame(rows):
    """rows: (lat, lon, date, nir, green, swir16, swir22); the indices use the plain formula."""
    df = pd.DataFrame(rows, columns=KEY + ey.BANDS)
    df["NDMI"] = (df["nir"] - df["swir16"]) / (df["nir"] + df["swir16"])
    df["MNDWI"] = (df["green"] - df["swir16"]) / (df["green"] + df["swir16"])
    return ey.parse_dates(df)


def pet_frame(rows):
    """rows: (lat, 'dd-mm-yyyy', pet); all at longitude 25."""
    df = pd.DataFrame([(lat, 25.0, day, pet) for lat, day, pet in rows],
                      columns=KEY + ["pet"])
    return ey.parse_dates(df)


# ------------------------------------------------------------------------------ dates

def test_dates_are_read_day_first():
    df = ey.parse_dates(pd.DataFrame({"Latitude": [-30.0, -30.0], "Longitude": [25.0, 25.0],
                                      "Sample Date": ["02-01-2011", "31-12-2015"]}))
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2011-01-02", "2015-12-31"]


def test_dates_in_another_format_are_refused_not_guessed():
    frame = pd.DataFrame({"Latitude": [-30.0], "Longitude": [25.0], "Sample Date": ["2011-01-02"]})
    with pytest.raises(ValueError, match="dd-mm-yyyy"):
        ey.parse_dates(frame)


def test_date_report_shows_which_field_is_the_day():
    df = ey.parse_dates(pd.DataFrame({"Latitude": [-30.0] * 3, "Longitude": [25.0] * 3,
                                      "Sample Date": ["02-01-2011", "31-07-2013", "15-12-2015"]}))
    out = ey.check_dates(df)
    assert out["rows"] == 3
    assert (out["first"], out["last"]) == ("02-01-2011", "15-12-2015")
    assert (out["largest_first_field"], out["largest_second_field"]) == (31, 12)


# ------------------------------------------------------------------------------ sites

def test_distance_to_the_nearest_training_site_and_overlap():
    train = labels_frame([(-30.0, 25.0, "01-01-2011", 1, 1, 10), (-30.0, 25.0, "02-01-2011", 1, 1, 10),
                          (-31.0, 25.0, "01-01-2011", 1, 1, 10)])
    valid = ey.parse_dates(pd.DataFrame({"Latitude": [-32.0, -31.0], "Longitude": [25.0, 25.0],
                                         "Sample Date": ["05-05-2013", "06-05-2013"]}))
    out = ey.check_sites(train, valid)
    assert (out["train_sites"], out["validation_sites"], out["shared_sites"]) == (2, 2, 1)
    assert out["validation_to_nearest_train_km"]["min"] == pytest.approx(0.0, abs=1e-6)
    assert out["validation_to_nearest_train_km"]["max"] == pytest.approx(111.2, abs=0.2)  # 1 degree
    assert out["train_to_nearest_other_train_km"]["median"] == pytest.approx(111.2, abs=0.2)
    assert out["rows_per_train_site"]["max"] == 2


def test_sites_that_differ_only_in_longitude_are_different_sites():
    train = labels_frame([(-30.0, 25.0, "01-01-2011", 1, 1, 10), (-30.0, 26.0, "01-01-2011", 1, 1, 10)])
    valid = ey.parse_dates(pd.DataFrame({"Latitude": [-30.0], "Longitude": [26.0],
                                         "Sample Date": ["05-05-2013"]}))
    out = ey.check_sites(train, valid)
    assert (out["train_sites"], out["shared_sites"]) == (2, 1)
    assert out["train_to_nearest_other_train_km"]["min"] == pytest.approx(96.3, abs=0.3)  # cos(30 deg)


def test_one_training_site_has_no_nearest_other_site():
    train = labels_frame([(-30.0, 25.0, "01-01-2011", 1, 1, 10)])
    valid = ey.parse_dates(pd.DataFrame({"Latitude": [-31.0], "Longitude": [25.0],
                                         "Sample Date": ["05-05-2013"]}))
    assert ey.check_sites(train, valid)["train_to_nearest_other_train_km"] == {}


def test_haversine_known_distances():
    d = ey.haversine_km(np.array([[0.0, 0.0]]), np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    assert d[0, 0] == 0
    assert d[0, 1] == pytest.approx(111.19, abs=0.05)
    assert d[0, 2] == pytest.approx(111.19, abs=0.05)  # one degree of longitude at the equator


# ------------------------------------------------------------------------------ targets and DRP

def test_target_summary_counts_values_at_the_minimum():
    drp = {1: 5.0, 2: 5.0, 3: 20.0, 4: 30.0}
    labels = labels_frame([(-30, 25, f"0{i}-01-2011", 10.0 + i, 100.0, drp[i]) for i in range(1, 5)])
    out = ey.check_targets(labels)
    assert out.loc[ey.DRP, "min"] == 5.0 and out.loc[ey.DRP, "max"] == 30.0
    assert out.loc[ey.DRP, "share_at_min"] == 0.5  # not the share at the maximum (0.25)
    assert out.loc[ey.DRP, "distinct"] == 3
    assert out.loc["Total Alkalinity", "n"] == 4


def test_drp_level_shares_show_the_step_between_years():
    rows = [(-30, 25, "01-02-2011", 1, 1, v) for v in (10, 10, 15, 5)]
    rows += [(-30, 25, "01-02-2014", 1, 1, v) for v in (20, 20, 20, 30)]
    out = ey.check_drp_levels(labels_frame(rows))
    assert out.loc[2011, "at_10"] == 0.5 and out.loc[2011, "at_20"] == 0
    assert out.loc[2011, "below_10"] == 0.25
    assert out.loc[2014, "at_20"] == 0.75 and out.loc[2014, "at_10"] == 0
    assert out.loc[2014, "median"] == 20 and out.loc[2011, "rows"] == 4


# ------------------------------------------------------------------------------ Landsat

def test_landsat_check_sees_raw_numbers_missing_rows_and_saturation():
    nan = float("nan")
    rows = [(-30, 25, "01-01-2011", 15000.0, 10000.0, 14000.0, 11000.0),
            (-30, 25, "02-01-2011", nan, nan, nan, nan),
            (-30, 25, "03-01-2011", nan, 10000.0, 14000.0, 11000.0),
            (-30, 25, "04-01-2011", 20000.0, 65535.0, 18000.0, 12000.0)]
    out = ey.check_landsat(landsat_frame(rows))
    assert (out["rows"], out["rows_all_missing"], out["rows_partly_missing"]) == (4, 1, 1)
    assert out["rows_with_saturated_band"] == 1
    assert out["looks_like_raw_dn"] is True
    assert out["band_min"] == 10000.0 and out["band_max"] == 65535.0
    assert out["ndmi_max_diff_from_raw_formula"] < 1e-12
    assert out["mndwi_max_diff_from_raw_formula"] < 1e-12


def test_landsat_check_does_not_call_reflectance_raw():
    rows = [(-30, 25, "01-01-2011", 0.25, 0.10, 0.22, 0.12), (-30, 25, "02-01-2011", 1.2, 0.12, 0.20, 0.10)]
    out = ey.check_landsat(landsat_frame(rows))
    assert out["looks_like_raw_dn"] is False and out["rows_with_saturated_band"] == 0


def test_landsat_index_that_is_not_the_plain_formula_is_reported():
    df = landsat_frame([(-30, 25, "01-01-2011", 15000.0, 10000.0, 14000.0, 11000.0)])
    df["NDMI"] = 0.5
    assert ey.check_landsat(df)["ndmi_max_diff_from_raw_formula"] > 0.4


def test_landsat_with_every_row_missing_does_not_crash():
    nan = float("nan")
    out = ey.check_landsat(landsat_frame([(-30, 25, "01-01-2011", nan, nan, nan, nan)]))
    assert out["rows_all_missing"] == 1 and out["looks_like_raw_dn"] is False


def test_missing_share_by_year():
    nan = float("nan")
    rows = [(-30, 25, "01-01-2011", nan, nan, nan, nan), (-30, 25, "02-01-2011", 1.0, 1.0, 1.0, 1.0),
            (-30, 25, "01-01-2012", 1.0, 1.0, 1.0, 1.0)]
    landsat = landsat_frame(rows)
    labels = labels_frame([(r[0], r[1], r[2], 1, 1, 10) for r in rows])
    out = ey.check_landsat_missing_by_year(labels, landsat)
    assert out.loc[2011, "rows"] == 2 and out.loc[2011, "share_missing"] == 0.5
    assert out.loc[2012, "share_missing"] == 0


def test_missing_share_refuses_files_that_are_not_row_aligned():
    rows = [(-30, 25, "01-01-2011", 1.0, 1.0, 1.0, 1.0), (-30, 25, "02-01-2011", 1.0, 1.0, 1.0, 1.0)]
    landsat = landsat_frame(rows)
    labels = labels_frame([(-30, 25, "02-01-2011", 1, 1, 10), (-30, 25, "01-01-2011", 1, 1, 10)])
    with pytest.raises(ValueError, match="not row-aligned"):
        ey.check_landsat_missing_by_year(labels, landsat)


# ------------------------------------------------------------------------------ PET

def pet_rows(values_by_day):
    return [(lat, f"{day}-{year}", pet) for lat in (-30.0, -31.0) for year in (2011, 2012)
            for day, pet in values_by_day]


def test_pet_that_is_constant_over_half_years_is_flagged():
    first = [(f"15-0{m}", 181.4) for m in (2, 4, 6)]
    second = [("15-08", 188.5), ("15-10", 188.5), ("15-12", 188.5)]
    jan = [("04-01", 110.4), ("06-01", 67.7)]
    out = ey.check_pet(pet_frame(pet_rows(first + second + jan)))
    for window in out["windows"].values():
        assert window == {"site_years": 4, "one_value": 4}
    assert out["calendar_mix_up_suspected"] is True
    assert out["january_1_to_12_mean_pet_by_day"] == {4: pytest.approx(110.4), 6: pytest.approx(67.7)}
    assert out["january_1_to_12_rows_by_day"] == {4: 4, 6: 4}


def test_pet_constant_in_one_window_only_is_not_flagged():
    first = [(f"15-0{m}", 181.4) for m in (2, 4, 6)]
    second = [("15-08", 90.0), ("15-10", 160.0), ("15-12", 200.0)]
    out = ey.check_pet(pet_frame(pet_rows(first + second)))
    assert out["windows"]["Jan13-Jun30"] == {"site_years": 4, "one_value": 4}
    assert out["windows"]["Jul15-Dec31"] == {"site_years": 4, "one_value": 0}
    assert out["calendar_mix_up_suspected"] is False


def test_pet_that_follows_the_month_is_not_flagged():
    months = {"15-02": 190.0, "15-04": 120.0, "15-06": 70.0, "15-08": 90.0, "15-10": 160.0, "15-12": 200.0}
    out = ey.check_pet(pet_frame(pet_rows(list(months.items()))))
    for window in out["windows"].values():
        assert window == {"site_years": 4, "one_value": 0}
    assert out["calendar_mix_up_suspected"] is False


def test_pet_site_years_with_one_month_only_are_not_counted():
    # Three samples in the same month can share a value in a correct series, so they prove nothing.
    rows = [(-30.0, f"{d}-03-2011", 150.0) for d in ("05", "15", "25")]
    out = ey.check_pet(pet_frame(rows))
    assert out["windows"]["Jan13-Jun30"] == {"site_years": 0, "one_value": 0}
    assert out["calendar_mix_up_suspected"] is False


def test_pet_without_samples_in_a_window_does_not_crash():
    out = ey.check_pet(pet_frame([(-30.0, "15-03-2011", 150.0)]))
    assert out["windows"]["Jul15-Dec31"] == {"site_years": 0, "one_value": 0}
    assert out["january_1_to_12_mean_pet_by_day"] == {}


def test_pet_window_edges():
    # Inside the first window: 13 January to 30 June. Inside the second: 15 July to 31 December.
    # 12 January and 14 July (value 9) belong to neither, so they must not spoil the constant value.
    rows = [(-30.0, "12-01-2011", 9.0), (-30.0, "13-01-2011", 1.0), (-30.0, "30-06-2011", 1.0),
            (-30.0, "14-07-2011", 9.0), (-30.0, "15-07-2011", 2.0), (-30.0, "31-12-2011", 2.0)]
    out = ey.check_pet(pet_frame(rows))
    assert out["windows"]["Jan13-Jun30"] == {"site_years": 1, "one_value": 1}
    assert out["windows"]["Jul15-Dec31"] == {"site_years": 1, "one_value": 1}
    assert out["january_1_to_12_mean_pet_by_day"] == {12: 9.0}


# ------------------------------------------------------------------------------ command line

def write_folder(folder: Path, drop: str = "", bad_date: bool = False, shuffle_landsat: bool = False):
    keys = [(lat, 25.0, day) for lat in (-30.0, -31.0) for day in ("02-01-2011", "15-03-2012", "20-08-2014")]
    labels = pd.DataFrame([(*k, 100.0 + i, 400.0 + i, 10.0 + i) for i, k in enumerate(keys)],
                          columns=KEY + TARGETS)
    if bad_date:
        labels.loc[0, "Sample Date"] = "2011-01-02"
    landsat = pd.DataFrame([(*k, 15000.0, 10000.0, 14000.0, 11000.0) for k in keys], columns=KEY + ey.BANDS)
    landsat["NDMI"] = (landsat["nir"] - landsat["swir16"]) / (landsat["nir"] + landsat["swir16"])
    landsat["MNDWI"] = (landsat["green"] - landsat["swir16"]) / (landsat["green"] + landsat["swir16"])
    if shuffle_landsat:
        landsat = landsat.iloc[::-1]
    tc = pd.DataFrame([(*k, 150.0 + i) for i, k in enumerate(keys)], columns=KEY + ["pet"])
    valid = pd.DataFrame({"Latitude": [-33.0, -33.0], "Longitude": [25.0, 25.0],
                          "Sample Date": ["10-05-2013", "12-05-2013"],
                          **{t: [np.nan, np.nan] for t in TARGETS}})
    for key, frame in {"labels": labels, "landsat": landsat, "terraclimate": tc, "validation": valid}.items():
        if ey.FILES[key] != drop:
            frame.to_csv(folder / ey.FILES[key], index=False)


def test_command_line_prints_every_section(tmp_path, capsys):
    write_folder(tmp_path)
    assert ey.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    for heading in ("== Dates", "== Sites", "== Targets", "== DRP by year", "== Landsat columns",
                    "== PET (TerraClimate)"):
        assert heading in out
    assert "2 training sites, 1 validation sites, 0 in both" in out
    assert "02-01-2011 to 20-08-2014" in out
    assert "RAW 16-bit numbers" in out


def test_command_line_names_the_missing_file(tmp_path):
    write_folder(tmp_path, drop=ey.FILES["terraclimate"])
    with pytest.raises(SystemExit) as err:
        ey.main([str(tmp_path)])
    assert ey.FILES["terraclimate"] in str(err.value)
    assert str(err.value).startswith("error:")


def test_command_line_explains_a_bad_date_format(tmp_path):
    write_folder(tmp_path, bad_date=True)
    with pytest.raises(SystemExit) as err:
        ey.main([str(tmp_path)])
    assert "dd-mm-yyyy" in str(err.value)


def test_command_line_explains_files_that_are_not_row_aligned(tmp_path):
    write_folder(tmp_path, shuffle_landsat=True)
    with pytest.raises(SystemExit) as err:
        ey.main([str(tmp_path)])
    assert "not row-aligned" in str(err.value)
