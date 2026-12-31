RiverInsight — Geospatial Machine Learning for River Water Quality 

RiverInsight is an independent geospatial machine-learning research project investigating how satellite imagery, climate data, geographic information and temporal features can support river water-quality analysis and prediction.

The project is inspired by the water-quality prediction problem explored in the 2026 EY AI & Data Challenge. It is an independent portfolio project, not an official EY submission, and does not imply EY endorsement or participation.

Project objectives

Develop and evaluate reproducible models for three water-quality parameters:

- Total Alkalinity (TA)
- Electrical Conductance (EC)
- Dissolved Reactive Phosphorus (DRP)

The central research question is:

«Can environmental and geospatial information predict water quality at geographically unseen locations?»

RiverInsight emphasizes geographic generalization rather than relying exclusively on conventional random train/test splits.

Current project status

The project has progressed through data preparation, environmental feature extraction, spatial benchmarking, neural-network experiments and satellite QA diagnostics.

Area| Status
Dataset inspection and validation| Implemented
Geospatial sample processing| Implemented
Landsat 8/9 feature extraction| Implemented; further sensor and QA validation planned
TerraClimate feature extraction| Implemented
QA_PIXEL and QA_RADSAT masking| Implemented
Initial classical ML benchmarks| Completed
Additional model-family experiments| Completed
ANN V1 and V2 experiments| Completed; exploratory results
Seven-layout spatial model ranking| Completed
TerraClimate model comparison| Completed
Landsat QA-water diagnostic investigation| Completed for selected cases
Final environmental feature selection| Pending
Final model comparison and reliability assessment| Pending
Reproducible inference workflow| Planned
Dashboard and final technical report| Planned

Current research priority: audit Landsat sensor coverage and extraction correctness before constructing the final environmental feature dataset and running the next controlled model comparison.

1. Data processing

The pipeline processes water-quality observations containing geographic coordinates, sampling dates and target measurements.

Key processing steps include:

- Date parsing and validation.
- Coordinate validation.
- Sample-level data organization.
- Duplicate and missing-value checks.
- Temporal alignment of environmental observations.
- Validation of extracted feature values.
- Separation of raw observations, processed datasets and generated model outputs.

Raw datasets and restricted source records are kept outside the public repository.

2. Satellite imagery — Landsat

RiverInsight uses Landsat Collection 2 Level-2 surface reflectance data through the Microsoft Planetary Computer STAC API.

The extraction pipeline investigates the following features:

Feature| Description
Blue| Blue surface reflectance
Green| Green surface reflectance
Red| Red surface reflectance
NIR| Near-infrared surface reflectance
SWIR1| Shortwave infrared 1
SWIR2| Shortwave infrared 2
NDWI| Normalized Difference Water Index
MNDWI| Modified Normalized Difference Water Index
NDVI| Normalized Difference Vegetation Index
Water fraction| Fraction of clear pixels flagged as water by QA

The pipeline applies surface-reflectance scaling and offset and uses QA_PIXEL and QA_RADSAT when identifying usable pixels.

Temporal rule: selected satellite imagery must be acquired on or before the water-quality sampling date. Future imagery is not used.

The extraction workflow also records scene dates, scene identifiers, cloud information and extraction outcomes.

Landsat QA investigation

A 55-sample Landsat pilot was used to examine extraction reliability.

Initial results:

- 44 samples successfully extracted.
- 7 samples had no sufficiently clear scene.
- 4 samples had no matching scene.
- 19 candidate scenes were rejected as too cloudy.

A subsequent diagnostic investigation compared QA water flags with pixel-level NDWI, MNDWI and NDVI.

Some scenes showed expected water-like spectral separation, while others showed disagreements. Sample 7893 was investigated in greater detail, including its temporal scene history, spatial water components, QA categories and pixel-level spectral indices.

The investigation identified unusual QA-water classification patterns in selected scenes. However, disagreement between QA water flags and spectral indices does not independently establish that the QA classification is incorrect.

No production extraction change is justified by these diagnostics alone. Further sensor and scene validation is required before changing the feature-generation pipeline.

3. Climate data — TerraClimate

RiverInsight uses TerraClimate through the Microsoft Planetary Computer.

Environmental variables investigated include:

- Precipitation
- Maximum temperature
- Minimum temperature
- Actual evapotranspiration
- Potential evapotranspiration
- Palmer Drought Severity Index

Climate features are constructed using lagged monthly observations relative to the water-quality sampling month.

The current feature experiment includes:

Feature| Temporal representation
Precipitation| Previous-month precipitation
Precipitation| Three-month cumulative precipitation
Potential evapotranspiration| Three-month cumulative PET
Actual evapotranspiration| Three-month cumulative AET
Maximum temperature| Three-month mean
Minimum temperature| Three-month mean
PDSI| Previous-month value

The extraction workflow validates sample identifiers, coordinates and temporal alignment. Missing climate values are handled within the training-fold workflow rather than using validation data to fit imputation values.

The TerraClimate dataset used by the current pipeline ends in December 2021. Samples outside its temporal coverage are not silently extrapolated.

TerraClimate model comparison

A real climate-feature comparison was completed for SplineGAM and KernelRidge across seven spatial layouts.

For SplineGAM, average pooled R² across the seven layouts was:

Target| Core features| Core + TerraClimate
TA| 0.118| 0.105
EC| 0.070| 0.030
DRP| -0.024| -0.045
Overall average| 0.055| 0.030

The main spatial layout improved with climate features, but the seven-layout averages declined for all three targets.

Current decision: the tested TerraClimate features are not retained as the default SplineGAM configuration. This is a documented negative experimental result, not evidence that climate information can never improve water-quality prediction.

4. Machine-learning experiments

RiverInsight has explored multiple model families.

Classical and additional models

- Ridge Regression
- Random Forest
- Extra Trees
- HistGradientBoosting
- XGBoost
- SVR
- Kernel Ridge
- k-Nearest Neighbours
- ElasticNet
- SplineGAM
- Tweedie GLM

Neural networks

ANN V1 and ANN V2 experiments investigated multi-target neural-network prediction using spatially buffered validation.

ANN V2 introduced nested spatial model selection and multiple random seeds. Neural-network results remain exploratory and are not automatically preferred over simpler models.

Model ranking

The model-ranking workflow evaluates candidate models across seven spatial layouts:

- Main saved spatial split
- Three random site-group layouts
- Spatial blocks with five groups
- Spatial blocks with six groups
- Spatial blocks with eight groups

SplineGAM was among the most consistent candidates in the completed core-feature comparison.

Its seven-layout average pooled R² was:

Target| Average pooled R²
TA| 0.118
EC| 0.070
DRP| -0.024
Overall| 0.055

These results are exploratory. The layouts reuse the same underlying sites, and model selection has already examined these results. They should not be interpreted as seven independent external test datasets.

A negative average DRP R² indicates that the tested SplineGAM configuration did not demonstrate useful average predictive performance for that target across these layouts.

Detailed results are available in:

- "reports/MODEL_RANKING.md"
- "reports/NEW_MODELS_REPORT.md"
- "ann/ANN_V2_REPORT.md"

5. Spatial validation strategy

A central design decision is to evaluate model performance at geographically unseen locations.

Random splitting can place nearby observations from the same geographic area in both training and test sets, producing overly optimistic performance estimates.

RiverInsight therefore uses spatial validation.

GroupKFold

Observations are grouped by geographic sampling location to reduce location leakage between training and validation folds.

80 km spatial-buffer validation

Training locations within 80 km of held-out test locations are excluded from the training set.

This provides a more demanding evaluation of geographic extrapolation.

Nested spatial model selection

For tuned models, hyperparameters are selected using inner spatially buffered folds formed only from the outer training data.

The outer test fold is kept separate from the model-selection process.

Multiple spatial layouts

The ranking workflow evaluates multiple site assignments and spatial block configurations to examine sensitivity to the choice of geographic partition.

The project records distances between held-out locations and their nearest training locations to help interpret the difficulty of each evaluation.

Results from different validation strategies must be reported separately and should not be treated as interchangeable.

6. Research limitations

RiverInsight is an ongoing research and engineering project. Its current limitations include:

1. Spatial extrapolation: relationships learned in one geographic region may not transfer to distant locations.
2. Satellite QA reliability: QA water flags and spectral water indices do not always agree.
3. Temporal mismatch: satellite acquisitions and water-quality sampling dates are not necessarily identical.
4. Climate coverage: TerraClimate has a finite temporal range and may not cover every observation.
5. Measurement limitations: reporting limits and measurement practices may affect DRP distributions.
6. Feature reliability: satellite and climate features require validation before being treated as dependable predictors.
7. Model-selection bias: repeated experimentation on the same spatial layouts can lead to optimistic estimates of the selected model's performance.
8. Limited independent validation: the current spatial layouts reuse the same underlying observations.

No individual model should be considered production-ready solely because it performs well under one validation split.

7. Technology stack

Area| Technologies
Language| Python
Data processing| Pandas, NumPy
Machine learning| Scikit-learn, XGBoost
Neural networks| Scikit-learn MLPRegressor
Geospatial processing| Rasterio
Satellite data| Landsat Collection 2 Level-2
Data discovery| STAC, PySTAC Client
Cloud data access| Microsoft Planetary Computer
Climate data| TerraClimate, Xarray, Zarr
Visualization| Matplotlib
Testing| Pytest
Version control| Git, GitHub

8. Repository structure

RiverInsight/
│
├── ann/
│   ├── train_ann.py
│   ├── train_ann_v2.py
│   ├── ANN_V2_REPORT.md
│   └── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── reports/
│   ├── eda/
│   ├── figures/
│   ├── metrics/
│   ├── MODEL_RANKING.md
│   └── NEW_MODELS_REPORT.md
│
├── tests/
│
├── extract_features.py
├── prepare_ey_dataset.py
├── train_models.py
├── try_models.py
├── rank_models.py
├── diagnose_landsat_water.py
├── requirements.txt
├── requirements-extract.txt
├── requirements-ml.txt
└── README.md

Experimental diagnostic scripts and generated outputs may change as the project develops. Raw datasets, sample-level outputs and restricted diagnostic material are not intended for public distribution.

9. Getting started

Clone the repository:

git clone https://github.com/Abhisar-else/RiverInsight.git
cd RiverInsight

Create and activate a virtual environment.

Windows PowerShell:

python -m venv .venv
.\.venv\Scripts\Activate.ps1

Install dependencies:

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-extract.txt
pip install -r requirements-ml.txt

Run environment checks:

python extract_features.py check

Inspect available extraction commands:

python extract_features.py --help

Run automated tests:

python -m pytest -q

Run the model-ranking workflow:

python rank_models.py

Run a restricted SplineGAM and KernelRidge comparison:

python rank_models.py --models SplineGAM KernelRidge

Run the new-model experiment:

python try_models.py

Run ANN V2:

python ann/train_ann_v2.py

The extraction and model-training workflows require the relevant local datasets and access to their external data sources. Restricted source data and generated sample-level outputs are not included in the public repository.

10. Reproducibility and responsible data handling

The project follows these principles:

- Do not commit API credentials, tokens or secrets.
- Do not publish restricted raw datasets or sample-level records without redistribution permission.
- Keep generated outputs separate from original source data.
- Record source dates, processing rules and feature transformations.
- Validate temporal alignment before model training.
- Avoid geographic leakage between training and validation locations.
- Report the validation strategy alongside every performance metric.
- Fit preprocessing and imputation steps using training data only.
- Distinguish exploratory diagnostics from verified production behaviour.
- Preserve negative experimental results instead of reporting only successful experiments.

11. Roadmap

Completed

- [x] Establish project structure and data-processing workflow.
- [x] Develop Landsat 8/9 feature extraction.
- [x] Develop TerraClimate feature extraction.
- [x] Introduce QA_PIXEL and QA_RADSAT masking.
- [x] Run initial spatial model benchmarks.
- [x] Explore ANN-based prediction.
- [x] Develop ANN V2 with nested spatial validation.
- [x] Run additional model-family experiments.
- [x] Compare model families across seven spatial layouts.
- [x] Complete the TerraClimate feature comparison.
- [x] Investigate selected Landsat QA-water and spectral-index disagreements.

Next milestones

- [ ] Audit Landsat sensor coverage, band mappings, scaling and QA handling.
- [ ] Validate satellite extraction across relevant scenes and sampling periods.
- [ ] Finalize reliable environmental feature selection.
- [ ] Construct the validated environmental feature dataset.
- [ ] Run controlled Model V3 feature comparisons using identical spatial folds.
- [ ] Assess prediction uncertainty and target-specific model reliability.
- [ ] Conduct final spatial error analysis.
- [ ] Build a reproducible inference workflow.
- [ ] Develop a project dashboard.
- [ ] Publish the final technical report.

Disclaimer

RiverInsight is an independent educational and research project. It is not an official EY product, submission or endorsed solution.

Data availability, licensing and redistribution permissions must be checked independently. Public availability of a dataset or API does not automatically grant permission to redistribute its contents.

---

Repository: "github.com/Abhisar-else/RiverInsight" (https://github.com/Abhisar-else/RiverInsight)