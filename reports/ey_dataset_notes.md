# EY challenge dataset: provenance, licence and known problems

Checked on 2026-11-22 against the public EY repository (commit `898630c`, 2026-02-10) and the notebooks in it. The numbers below can be reproduced with `python ey_checks.py <folder with the EY CSV files>`. Statements about the EY code come from reading the notebooks; they were not re-run.

## What the files are

- Source: https://github.com/Snowflake-Labs/EY-AI-and-Data-Challenge. Training files: `water_quality_training_dataset.csv`, `landsat_features_training.csv` and `terraclimate_features_training.csv` (9,319 rows each, same keys in the same order). Validation files: the two feature files and `submission_template.csv` (200 rows each, targets blank).
- 162 training sites (distinct coordinates, 6 to 210 rows each, median 50), 02-01-2011 to 31-12-2015, South Africa (latitude -34.4 to -22.2, longitude 17.7 to 32.3).
- Dates are `dd-mm-yyyy`. Read them with `format="%d-%m-%Y"`; a default parser reads 02-01-2011 as 1 February and fails on days above 12.
- Targets (as reported, units not stated): Total Alkalinity 4.8 to 361.7 (median 113.3), Electrical Conductance 15.1 to 1,506 (median 402), Dissolved Reactive Phosphorus 5 to 195 (median 20).

## Licence position

- README: "The Contents of this Repo are Copyright 2026 EY, except the contents of the /scripts/ folder, which are Copyright 2026 Snowflake Inc. under Apache 2 License."
- LEGAL.md says the application "is governed by the terms in LICENSE"; the root LICENSE is Apache 2.0.
- The README also says taking part requires registering on the challenge portal. The portal's terms were not read.
- It is therefore unclear whether the CSV files may be redistributed. Until EY or Snowflake confirms, keep the CSVs and anything that copies their rows (merged files, row-level outlier lists) out of Git. Aggregate statistics and figures are the safer thing to publish.

## Units and methods are not documented

No unit, detection limit or sampling method appears in the README, the notebooks or the Snowflake developer guide that the README links to. The ranges fit mg/L (alkalinity as CaCO3), µS/cm (conductance) and µg/L (phosphorus), but that is a reading, not a fact. Confirm before comparing with any other source.

## Problems that affect modelling

### 1. `pet` is not monthly PET

What the file shows:

- Within 15 January to 30 June, all 663 site-years that have samples in two or more months carry ONE `pet` value. The same holds from 15 July to 31 December (663 of 663). A real monthly series changes from month to month.
- Mean `pet` by calendar month of the sample is nearly flat (155.7 in January, 171 to 181 in the other months). Calendar month explains 5% of the variance in `pet`; site explains 71%.
- Samples dated 1 to 12 January follow a seasonal curve indexed by the day of the month: mean `pet` on days 1 to 12 is 175, 170, 144, 110, 85, 68, 72, 102, 124, 164, 182, 172 (lowest on the 6th and 7th, where June and July would be).
- In 2015 the first-half and second-half values are identical at 142 of 142 site-years. In 2011 to 2014 they differ at 544 of 545.

Cause: in `TERRACLIMATE_DATA_EXTRACTION_NOTEBOOK_SNOWFLAKE.ipynb`, `assign_nearest_climate` parses the TerraClimate timestamps (text such as `2011-12-01`) with `pd.to_datetime(..., dayfirst=True)`. That call reads `2011-12-01` as 12 January 2011 (tested with pandas 2.2.3 and 3.0.5), so the twelve monthly timestamps of a year become 1 to 12 January. The notebook was not re-run, but the effect explains every pattern above. Each sample then takes the nearest of those dates: samples from 13 January to about 8 July get December's value, later samples get the next January's value (December's again in 2015, because the file stops there), and samples on 1 to 12 January get the value of the month whose number equals the day.

Consequence: `pet` is mostly a per-site, per-half-year constant. The EY benchmark uses it, and so do the EDA plots of monthly PET and PET against the targets.

What to do: do not use `pet` as a monthly climate feature. Recompute it with `extract_features.py terraclimate` (calendar-month match; commands for the EY rows are under "Recompute the features for the EY rows" below). As a check, for samples dated 1 to 12 January the EY value should equal the true PET of the month whose number is the day.

### 2. DRP is censored at reporting limits that change over time

- There are no zeros. The minimum is 5 (66 rows). 27.4% of rows are exactly 10 and 25.1% exactly 20, together 52.6%. 99.6% of values are whole numbers.
- Share of rows exactly at 10 and at 20, by year: 2011 53.4% and 0.7%; 2012 47.2% and 1.4%; 2013 37.4% and 1.8%; 2014 7.0% and 51.5%; 2015 0.0% and 62.1%.
- At the 148 sites that have both values, 10 occurs 2,303 times in 2011 to 2013 and 145 times in 2014, never in 2015. 20 occurs 71 times before 2014 and 2,184 times in 2014 and 2015.
- This looks like "below the reporting limit" results stored as the limit, with the limit moving from 10 to 20 around 2013 and 2014. The source does not confirm it.

Consequences: date features will pick up a reporting change, not chemistry. The DRP quartiles are built from limit values (Q1 is 10, the median 20), so the IQR rule flags 15% of rows that are simply the upper tail.

What to do: treat 10 and 20 as "at or below the limit". Options are a censored loss, a separate "at or below limit" classifier plus a model for quantified values, and reporting DRP metrics both on all rows and on rows above 20.

### 3. The Landsat columns are raw numbers, picked with loose rules

- Values are raw 16-bit digital numbers (3,634 to 65,535), not surface reflectance. `NDMI` and `MNDWI` equal `(nir - swir16) / (nir + swir16)` and `(green - swir16) / (green + swir16)` computed on those numbers (largest difference 2e-15). The Collection 2 scale and offset (x 0.0000275, minus 0.2) were not applied, so the indices differ from reflectance-based ones (median difference in `NDMI` about 0.07). 13 rows have a band at 65,535, the saturated value.
- Extraction (`LANDSAT_DATA_EXTRACTION_NOTEBOOK_SNOWFLAKE.ipynb`): Planetary Computer collection `landsat-c2-l2`, a box about 100 m wide, scenes from the whole of 2011 to 2015 with scene cloud cover below 10%, the scene nearest in time to the sample date (before or after it, possibly months away), the median of each band over the box, zero treated as missing. There is no pixel-level cloud or shadow mask and no platform filter, although the notebook text says Landsat-8. The collection also holds Landsat 4, 5 and 7, and Landsat 8 only starts in 2013.
- All six features are missing together in 1,085 rows (11.6%): 16.0% in 2011, 20.1% in 2012, 8.6% in 2013, 8.2% in 2014 and 7.2% in 2015. 129 of the 162 sites have at least one missing row and none has all rows missing. In the validation file 19 of 200 rows are missing (9.5%).

What to do: leave missing values missing. Compare a model without satellite features on all rows with one that has them on the 8,234 complete rows. For reflectance-based indices, recompute with `extract_features.py landsat` (most recent clear scene on or before the sample date; the default satellites start in 2013, so add the older ones for the 2011 to 2013 rows, as in the commands below).

### 4. The official validation sites are far from the training sites

- 24 validation sites (200 rows, 14-01-2011 to 28-12-2015, latitude -34.1 to -31.9, longitude 24.2 to 28.6). None is a training site.
- Distance from each validation site to the nearest training site: minimum 80 km, median 191 km, maximum 281 km. Between training sites the nearest other site is 31 km away at the median (0.6 to 140 km).
- A plain site-grouped split therefore leaves held-out sites about 31 km from training sites, while the real task is about 190 km. Use spatial blocks with a buffer of roughly 80 km or more around held-out sites, and report the site-grouped score next to it. With 162 sites a buffer costs training data, so check how many sites remain in each fold.

## Smaller points

- EY's benchmark notebook uses a random 70/30 row split (not grouped by site), `RandomForestRegressor`, median imputation and scaling. Its score says little about new sites.
- The Landsat extraction and the TerraClimate extraction in the EY notebooks differ from the rules of this project (no image later than the sample date; the sample's calendar month). `extract_features.py` follows the project rules, so its values will not match EY's.

## Recompute the features for the EY rows

`extract_features.py` reads a sample list with an id column, which the EY files do not have. In PowerShell, from the repository root, after `pip install -r requirements-extract.txt`:

```
python -c "import pandas as pd; d = pd.read_csv(r'D:\data\external\EY-AI-and-Data-Challenge\water_quality_training_dataset.csv'); d.insert(0, 'sample_id', range(len(d))); d[['sample_id', 'Latitude', 'Longitude', 'Sample Date']].to_csv(r'data\processed\samples\ey_samples.csv', index=False)"
python extract_features.py check
python extract_features.py terraclimate --samples data\processed\samples\ey_samples.csv --lat-col Latitude --lon-col Longitude --date-col "Sample Date" --date-format "%d-%m-%Y"
python extract_features.py landsat --samples data\processed\samples\ey_samples.csv --lat-col Latitude --lon-col Longitude --date-col "Sample Date" --date-format "%d-%m-%Y" --platforms landsat-8 landsat-9 landsat-7 landsat-5 --limit 10
```

The last command is a 10-sample trial; drop `--limit 10` for the full run. `sample_id` is the 0-based row number in `water_quality_training_dataset.csv`, which is how the results join back to the EY rows. The sample list and the outputs (`data\processed\climate\terraclimate_features.csv`, `data\processed\satellite\landsat_features.csv`) carry the EY coordinates and dates, so they stay in the git-ignored `data` folder. These commands were only dry-run (no network) here; the first live run is yours.

## Reproduce

```
python ey_checks.py D:\data\external\EY-AI-and-Data-Challenge
```
