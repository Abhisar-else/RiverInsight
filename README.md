RiverInsight — Geospatial Machine Learning for River Water Quality

RiverInsight is an independent geospatial machine-learning project exploring how satellite imagery, climate data, geographic information and temporal features can support river water-quality analysis and prediction.

The project is inspired by the water-quality prediction problem explored in the 2026 EY AI & Data Challenge. It is an independent portfolio project, not an official EY submission, and does not imply EY endorsement or participation.

Project objectives

Investigate and develop reproducible models for three water-quality parameters:

- Total Alkalinity (TA)
- Electrical Conductance (EC)
- Dissolved Reactive Phosphorus (DRP)

The central research problem is whether environmental and geospatial information can predict water-quality measurements at locations that were not represented in model training.

RiverInsight places particular emphasis on geographic generalization rather than relying on random train/test splits.

Current project status

The project has progressed beyond initial data exploration. Its current work includes:

Area| Status
Dataset inspection and date/coordinate validation| Implemented
Geospatial sample processing| Implemented
Landsat 8/9 feature extraction| Implemented and under QA investigation
TerraClimate feature extraction| Implemented
Cloud, shadow, snow and saturation masking| Implemented
Spatial validation and baseline benchmarking| Completed initial experiments
ANN experiments| Exploratory experiments completed
Landsat water-classification diagnostics| In progress
Final model selection and reliability assessment| Pending
Reproducible inference pipeline| Planned
Dashboard and final project documentation| Planned

Current research priority: investigating disagreements between Landsat "QA_PIXEL" water classifications and spectral water indices before making further changes to satellite feature extraction.

Technical architecture

1. Data processing

The pipeline processes water-quality observations with geographic coordinates and sampling dates.

Key processing steps include:

- Date parsing and validation.
- Coordinate validation.
- Sample-level data organization.
- Duplicate and missing-value checks.
- Temporal alignment of environmental observations.
- Validation of extracted feature values.

Raw datasets and restricted source data are kept outside the public repository.

2. Satellite imagery — Landsat

RiverInsight uses Landsat Collection 2 Level-2 surface reflectance data through the Microsoft Planetary Computer STAC API.

The Landsat feature pipeline extracts:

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

The pipeline applies Landsat surface-reflectance scaling and offset and uses both "QA_PIXEL" and "QA_RADSAT" when identifying usable pixels.

Temporal rule: the selected Landsat scene must be acquired on or before the water-quality sampling date. Future imagery is not used.

The extraction workflow also records scene dates, scene identifiers, cloud-related information and extraction outcomes.

Landsat QA investigation

A 55-sample Landsat 8 pilot was used to examine extraction reliability.

Initial results:

- 44 samples successfully extracted.
- 7 samples had no sufficiently clear scene.
- 4 samples had no matching scene.
- 19 candidates were rejected as too cloudy.

A subsequent diagnostic investigation compared QA water flags with pixel-level NDWI, MNDWI and NDVI.

Some scenes showed expected water-like spectral separation, while others showed disagreements. Sample 7893 is a particularly strong disagreement case and is undergoing further inspection.

These observations are diagnostic findings, not proof that the Landsat QA classification is incorrect.

The investigation is kept separate from production feature extraction until the evidence supports a change.

3. Climate data — TerraClimate

RiverInsight uses TerraClimate through the Microsoft Planetary Computer.

Environmental variables investigated include:

- Precipitation
- Maximum temperature
- Minimum temperature
- Actual evapotranspiration
- Potential evapotranspiration
- Climatic water deficit
- Soil moisture
- Palmer Drought Severity Index

Climate values are aligned with the calendar month of each water-quality sample.

The Planetary Computer TerraClimate dataset used by the current pipeline ends in December 2021. Samples outside that coverage are not silently extrapolated.

4. Machine-learning experiments

The project has explored multiple model families, including:

- Ridge Regression
- Random Forest
- Extra Trees
- HistGradientBoosting
- XGBoost
- Artificial Neural Networks

Model performance is evaluated separately for TA, EC and DRP.

The initial feature experiments include geographic coordinates and temporal representations such as:

- Latitude and longitude
- Year
- Month sine and cosine
- Day-of-year sine and cosine

Satellite and climate features are investigated separately rather than automatically assuming that every available feature improves generalization.

ANN experiments include multiple random seeds and model-selection procedures. Their results remain exploratory; an ANN improvement on one target does not establish that neural networks are the best model for the project.

Spatial validation strategy

A central design decision in RiverInsight is to evaluate how models behave when predicting at geographically unseen locations.

Random splitting can place nearby observations from the same geographic area in both training and test sets, producing overly optimistic estimates.

The project therefore investigates:

GroupKFold

Groups observations by geographic sampling location to reduce location leakage between training and validation folds.

80 km spatial-buffer validation

Excludes training locations within 80 km of the held-out test locations.

This provides a more demanding evaluation of geographic extrapolation.

The two validation strategies are reported separately. Their results should not be treated as interchangeable.

The project also examines the distance between validation locations and their nearest training locations to understand the difficulty of spatial generalization.

Research considerations and limitations

RiverInsight is a research and engineering project. Several limitations remain under investigation:

1. Spatial extrapolation: environmental relationships learned at one location may not transfer to geographically distant locations.
2. Satellite QA reliability: QA water flags and spectral water indices do not always agree.
3. Temporal mismatch: satellite acquisitions and water-quality sampling dates are not necessarily identical.
4. Measurement limitations: reporting limits and measurement practices may affect the distribution of DRP observations.
5. Data coverage: satellite and climate sources have different temporal and spatial coverage.
6. Feature reliability: extracted satellite and climate features require validation before being treated as dependable predictors.

No individual model should be considered production-ready solely because it performs well under a less demanding validation split.

Technology stack

Area| Technologies
Language| Python
Data processing| Pandas, NumPy
Machine learning| Scikit-learn, XGBoost
Deep learning| Scikit-learn neural-network experiments
Geospatial processing| Rasterio
Satellite data| Landsat Collection 2 Level-2
Data discovery| STAC, PySTAC Client
Cloud data access| Microsoft Planetary Computer
Climate data| TerraClimate, Xarray, Zarr
Visualization| Matplotlib
Testing| Pytest
Version control| Git, GitHub

Repository structure

RiverInsight/
│
├── ann/
│   └──                 # ANN experiments and reports
│
├── data/
│   ├── raw/            # Local source data; not for public distribution
│   └── processed/      # Locally generated datasets and features
│
├── notebooks/
│                       # Exploratory analysis
│
├── reports/
│   ├── eda/
│   ├── figures/
│   ├── metrics/
│   └── public_review/  # Selected shareable diagnostic artifacts
│
├── tests/
│                       # Automated tests
│
├── extract_features.py
├── diagnose_landsat_water.py
├── inspect_landsat_scene_context.py
├── requirements.txt
├── requirements-extract.txt
└── README.md

Some experimental scripts and directories may change as the project develops.

Getting started

Clone the repository:

git clone https://github.com/Abhisar-else/RiverInsight.git
cd RiverInsight

Create and activate a virtual environment.

Windows PowerShell:

python -m venv .venv
.\.venv\Scripts\Activate.ps1

Install the project dependencies:

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-extract.txt

Run the available environment checks:

python extract_features.py check

Inspect available commands:

python extract_features.py --help

The extraction pipeline requires access to the relevant data sources. Local sample files and restricted datasets are not included in this repository.

Reproducibility and responsible data handling

The project follows these principles:

- Do not commit API credentials, tokens or secrets.
- Do not publish restricted raw datasets or sample-level records without redistribution permission.
- Keep generated outputs separate from original source data.
- Record source dates, processing rules and feature transformations.
- Validate temporal alignment before model training.
- Avoid leakage between geographic training and validation locations.
- Report validation strategy alongside every performance metric.
- Distinguish exploratory diagnostics from verified production behaviour.

Roadmap

- [x] Establish the project structure and data-processing workflow.
- [x] Develop Landsat 8/9 feature extraction.
- [x] Develop TerraClimate feature extraction.
- [x] Introduce Landsat QA_PIXEL and QA_RADSAT masking.
- [x] Run initial spatial model benchmarks.
- [x] Explore ANN-based prediction.
- [x] Investigate Landsat QA-water and spectral-index disagreements.
- [ ] Complete satellite QA validation.
- [ ] Finalize reliable environmental feature selection.
- [ ] Compare final models using spatial validation.
- [ ] Assess prediction uncertainty and model limitations.
- [ ] Build a reproducible inference workflow.
- [ ] Develop a project dashboard.
- [ ] Publish the final technical report.

Disclaimer

RiverInsight is an independent educational and research project. It is not an official EY product, submission or endorsed solution.

Data availability, licensing and redistribution permissions must be checked independently. Public availability of a dataset or API does not automatically grant permission to redistribute its contents.

---

Repository: "github.com/Abhisar-else/RiverInsight" (https://github.com/Abhisar-else/RiverInsight)