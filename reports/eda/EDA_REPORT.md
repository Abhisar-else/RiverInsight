# RiverInsight EDA report

- Input: `D:\RiverInsight\data\processed\samples\ey_training_merged.csv`
- Rows: 9,319; columns: 13
- Invalid dates: 5477

## Target descriptive statistics

       Total Alkalinity  Electrical Conductance  Dissolved Reactive Phosphorus
count          9319.000                9319.000                       9319.000
mean            119.108                 485.004                         43.525
std              74.693                 341.938                         50.980
min               4.800                  15.120                          5.000
25%              55.811                 207.050                         10.000
50%             113.300                 402.000                         20.000
75%             170.230                 693.000                         48.000
max             361.676                1506.000                        195.000

## Target Pearson correlations

                               Total Alkalinity  Electrical Conductance  Dissolved Reactive Phosphorus
Total Alkalinity                          1.000                   0.692                          0.317
Electrical Conductance                    0.692                   1.000                          0.279
Dissolved Reactive Phosphorus             0.317                   0.279                          1.000

## Geographic coverage

- Valid coordinate rows: 9,319
- Approximate coordinate groups (rounded to 3 decimals): 162

## Landsat missingness

 total_rows  rows_any_landsat_missing  rows_all_six_missing  rows_partially_missing  rows_landsat_complete
       9319                      1085                  1085                       0                   8234

## IQR outlier flags

                     variable      q1     q3     iqr  lower_fence  upper_fence  outlier_count  outlier_fraction
             Total Alkalinity  55.811 170.23 114.419    -115.8175     341.8585             43            0.0046
       Electrical Conductance 207.050 693.00 485.950    -521.8750    1421.9250            169            0.0181
Dissolved Reactive Phosphorus  10.000  48.00  38.000     -47.0000     105.0000           1398            0.1500

## Interpretation cautions

- IQR flags are candidates for review, not proof of measurement error.
- Correlation does not establish causation.
- Monthly patterns may reflect sampling coverage as well as real seasonality.
- Rounded coordinates are approximate site groups, not confirmed station IDs.
- Verify units, methods, detection limits and feature definitions from challenge documentation.
- Use spatially grouped validation for modelling; this EDA does not create a train/test split.

## Generated figures

- `01_hist_dissolved_reactive_phosphorus.png`
- `01_hist_electrical_conductance.png`
- `01_hist_total_alkalinity.png`
- `02_correlation_heatmap.png`
- `03_sampling_locations.png`
- `04_monthly_dissolved_reactive_phosphorus.png`
- `04_monthly_electrical_conductance.png`
- `04_monthly_pet.png`
- `04_monthly_total_alkalinity.png`
- `05_pet_vs_dissolved_reactive_phosphorus.png`
- `05_pet_vs_electrical_conductance.png`
- `05_pet_vs_total_alkalinity.png`
- `06_landsat_missingness_by_location.png`
- `06_landsat_missingness_by_month.png`
- `07_outlier_boxplot_dissolved_reactive_phosphorus.png`
- `07_outlier_boxplot_electrical_conductance.png`
- `07_outlier_boxplot_total_alkalinity.png`