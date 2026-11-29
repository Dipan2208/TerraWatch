# TerraWatch — Environmental Risk Intelligence & Geospatial ML

**An experimental machine learning system for analysing historical rainfall patterns, identifying heavy-rainfall events, and exploring location-aware rainfall-risk prediction across Andhra Pradesh, India.**

<p align="center">
  <img src="https://img.shields.io/badge/Project-Research%20%26%20Development-blue" alt="Project Status"/>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange" alt="Machine Learning"/>
  <img src="https://img.shields.io/badge/Data-Pandas%20%7C%20NumPy-150458" alt="Data Stack"/>
  <img src="https://img.shields.io/badge/Status-Active%20Development-success" alt="Status"/>
</p>

---

## 1. Overview

TerraWatch is a geospatial machine learning research project focused on understanding rainfall behaviour and identifying potentially significant rainfall events across multiple locations in Andhra Pradesh.

The project combines historical weather data, temporal feature engineering, rainfall-event analysis, and machine learning experiments to investigate whether weather patterns and geographical context can provide useful signals for rainfall-risk assessment.

Rather than relying on a single predictive model, TerraWatch follows an experiment-driven approach: establishing statistical baselines, comparing machine learning models, analysing class imbalance, and evaluating performance using chronological validation.

**The long-term vision** is to develop an interactive environmental intelligence platform that connects ML-based rainfall analysis with location-based visualisation and accessible risk insights.

> TerraWatch currently focuses on heavy-rainfall analysis. Its rainfall threshold does not establish flood occurrence, and the project should not be interpreted as an operational flood-warning system.

## 2. Project Objectives

- Analyse historical rainfall patterns across multiple geographical locations.
- Identify and investigate heavy-rainfall events and their temporal characteristics.
- Engineer weather-based and location-aware features.
- Establish meaningful statistical and climatological baselines.
- Compare machine learning approaches under chronological validation.
- Investigate the impact of class imbalance and rare-event prediction.
- Evaluate model performance using precision-recall and event-oriented metrics.
- Build towards an interactive geospatial dashboard.

## 3. Geographical Coverage

The current dataset covers 15 sampling locations across Andhra Pradesh:

| Region | Locations |
|---|---|
| Andhra Pradesh | Amaravati, Visakhapatnam, Kurnool, Srikakulam, Vizianagaram |
| Coastal and Central AP | Kakinada, Rajamahendravaram, Eluru, Machilipatnam, Guntur |
| Southern AP | Ongole, Nellore, Tirupati |
| Rayalaseema | Kadapa, Anantapur |

The historical data collection spans **2015–2025**.

## 4. Data Pipeline

TerraWatch uses historical weather data retrieved through the Open-Meteo historical weather data service.

The current workflow includes:

1. **Data ingestion** — retrieving historical weather observations for multiple locations.
2. **Data validation** — checking duplicate location-date records, date continuity, missing values, and feature consistency.
3. **Preprocessing** — organising records into a consistent location-date structure.
4. **Feature engineering** — generating temporal and historical weather features.
5. **Target construction** — defining heavy-rainfall observations using a rainfall threshold.
6. **Exploratory analysis** — investigating monthly rainfall patterns and rainfall-event characteristics.
7. **Model experimentation** — benchmarking statistical baselines and machine learning models.
8. **Evaluation** — using chronological validation and rare-event-aware metrics.

### Current target definition

The present experimental target uses a daily rainfall threshold of **64.5 mm** to identify heavy-rainfall observations.

This is a rainfall-based target definition, not a direct measurement of flooding, infrastructure damage, or disaster impact.

## 5. Technical Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Data acquisition | Requests, Open-Meteo API |
| Visualisation | Matplotlib |
| Machine Learning | Scikit-learn, XGBoost |
| Development | Jupyter Notebook, VS Code |
| Planned backend | FastAPI |
| Planned frontend | React, Vite, TypeScript |
| Planned geospatial layer | Leaflet, OpenStreetMap |
| Planned database | PostgreSQL |

## 6. Work Completed

The project has progressed beyond initial data collection into structured data validation, exploratory analysis, and model experimentation.

### Data engineering and validation

- Expanded historical weather collection to 15 Andhra Pradesh sampling locations.
- Built a multi-location, date-oriented dataset.
- Checked duplicate location-date records.
- Audited date continuity across selected locations.
- Verified previous-day rainfall feature calculations across selected locations.
- Inspected missing-value patterns.

**Validation observations:**
- Duplicate location-date records: 0.
- Date gaps: 0 in the three explicitly audited locations—Amaravati, Kurnool, and Visakhapatnam.
- Previous-day rainfall feature checks: passed for those three locations.
- Missing values: 0 in the reported validation output.

These checks are specific to the reported validation runs and should not be interpreted as proof that every dataset and every location has passed every possible quality check.

### Exploratory rainfall analysis

- Monthly rainfall analysis.
- Rainfall distribution investigation.
- Heavy-rainfall record identification.
- Local rainfall episode detection.
- Episode-duration analysis.
- Location-wise rainfall-event auditing.

**Rainfall episode audit:**

| Metric | Observed result |
|---|---:|
| Heavy-rainfall records | 196 |
| Local rainfall episodes | 173 |
| One-day episodes | 151 |
| Two-day episodes | 21 |
| Three-day episodes | 1 |

### Machine learning experiments

The modelling workflow has included:

- Logistic Regression.
- XGBoost.
- Weather-only feature experiments.
- Weather-plus-geography experiments.
- Feature ablation.
- Month-climatology benchmarking.
- Location-month climatology benchmarking.
- Chronological train-validation separation.

### Feature ablation experiment

A temporal validation experiment was conducted using the original feature set.

| Dataset split | Records | Positive cases |
|---|---:|---:|
| Training | 37,890 | 134 |
| Validation | 10,950 | 24 |

**Original-features Logistic Regression results:**

| Metric | Result |
|---|---:|
| Average Precision | 0.015783 |
| ROC-AUC | 0.852649 |

These are experimental results from a particular feature configuration and validation split. They are not final model performance claims.

### Location-month benchmark

A separate location-day comparison was conducted to understand the predictive value of historical climatological patterns.

| Dataset split | Records | Positive cases |
|---|---:|---:|
| Training | 26,925 | 83 |
| Validation | 10,950 | 24 |

| Baseline | Average Precision | ROC-AUC |
|---|---:|---:|
| Constant training prevalence | 0.002192 | 0.500000 |
| Location climatology | 0.002682 | — |

The baseline comparison helps establish how difficult rare heavy-rainfall prediction is and why a model must demonstrate improvement over simple reference methods.

### Event-level evaluation

An event evaluation was conducted over the validation period:

- Validation period: 1 January 2022 – 31 December 2023.
- Total validation days: 730.
- Positive event days: 12.
- Actual rainfall events: 8.

The low number of positive cases makes robust evaluation challenging. This is why TerraWatch investigates both observation-level and event-level behaviour.

## 7. Current Research Challenges

TerraWatch is being developed with an emphasis on honest model evaluation rather than maximising a single metric.

Key challenges include:

- **Rare-event prediction:** Heavy-rainfall observations are relatively uncommon compared with normal days.
- **Class imbalance:** Accuracy alone can be misleading when positive cases are scarce.
- **Temporal generalisation:** Historical relationships may not remain consistent across future periods.
- **Baseline comparison:** A machine learning model must be evaluated against climatological alternatives.
- **Event detection:** Correctly identifying an individual rainfall event requires more than classifying isolated daily observations.
- **Geographical variation:** Rainfall patterns differ across coastal, central, and inland locations.
- **Target limitations:** A rainfall threshold is not equivalent to a flood-risk label.

These challenges are treated as part of the research process rather than hidden limitations.

## 8. Repository Structure

```text
TerraWatch/
│
├── frontend/                  # Planned geospatial dashboard
│
├── backend/                   # Planned API layer
│
├── ml/
│   ├── data/
│   │   ├── raw/               # Retrieved historical weather data
│   │   ├── processed/         # Cleaned datasets
│   │   └── features/          # Model-ready feature datasets
│   │
│   ├── src/
│   │   ├── ingestion/         # Data acquisition
│   │   ├── preprocessing/     # Data cleaning and validation
│   │   ├── features/          # Feature engineering
│   │   ├── targets/           # Target construction
│   │   ├── models/            # Model training
│   │   └── evaluation/        # Model and event evaluation
│   │
│   ├── notebooks/             # Exploratory analysis and experiments
│   └── reports/               # Experiment outputs and findings
│
├── docs/                      # Project documentation
│
├── scripts/                   # Utility scripts
│
└── README.md
```

*The structure represents the project's intended organisation; individual modules are being developed progressively.*


# Project Progress

## 1. Project Setup
- [x] Project structure and directory organization
- [x] Python virtual environment setup
- [x] Dependencies and configuration
- [x] Git and project documentation setup
- [x] Environment variable configuration
- [x] `.env.example` template creation
- [x] Separate production and development dependency files
- [x] Dependency version pinning for reproducible setup

## 2. Weather Data Collection
- [x] Historical weather data ingestion using Open-Meteo Archive API
- [x] Collection of weather data for 15 geographical locations
- [x] Historical dataset covering 2015–2025
- [x] Dataset validation and duplicate checks
- [x] Missing-value validation
- [x] Live weather ingestion using Open-Meteo Forecast API
- [x] Hourly-to-daily weather aggregation
- [x] Complete daily record validation
- [x] Timezone and timestamp handling
- [x] API response validation
- [x] Weather data ingestion error handling
- [x] Validation of live weather data completeness

## 3. Feature Engineering
- [x] Advanced historical feature engineering
- [x] Rainfall lag and rolling-window features
- [x] Temperature, humidity and wind features
- [x] Temporal features
- [x] Next-day heavy-rainfall target generation
- [x] Prevention of future-data leakage in feature construction
- [x] Live feature builder
- [x] Consistent 17-feature schema between training and inference
- [x] Live feature generation validation
- [x] Complete leakage and target-horizon audit
- [x] Feature schema consistency verification
- [x] Input feature validation for production inference

## 4. Machine Learning Experiments
- [x] Logistic Regression baseline
- [x] Feature ablation experiments
- [x] Climatology baseline benchmarking
- [x] XGBoost experiments
- [x] Chronological train-validation-test splitting
- [x] Initial event-level evaluation
- [x] Location-wise evaluation
- [x] Leave-One-Location-Out evaluation
- [x] Moving-block bootstrap analysis
- [x] Alert-budget and threshold experiments
- [x] Model comparison and research findings
- [x] Production model selection and chronological holdout evaluation
- [x] Consolidate model comparisons under identical evaluation splits
- [x] Detailed false-positive and false-negative analysis
- [x] Evaluation of event detection and geographical generalisation
- [x] Decision-threshold selection using validation data
- [x] Model performance and error analysis documentation

## 5. Model Interpretability and Reliability
- [x] Calibration experiments
- [x] Calibrated production model
- [x] Robustness and sensitivity experiments
- [x] Document limitations and evaluation findings
- [x] Feature importance analysis
- [ ] Model explainability using SHAP or equivalent methods
- [ ] Further probability calibration assessment
- [ ] Document detailed model failure cases

## 6. Production ML Model
- [x] Production Logistic Regression model training
- [x] Probability calibration pipeline
- [x] Model serialization using Joblib
- [x] Model metadata generation
- [x] Model loading and caching
- [x] Input feature validation
- [x] Single-location prediction
- [x] Batch prediction
- [x] Production inference smoke testing
- [x] Production model integration with the API
- [x] Prediction output validation

## 7. Live Prediction Pipeline
- [x] Live weather fetching
- [x] Daily weather aggregation
- [x] Live feature generation
- [x] Production model integration
- [x] Single-location live prediction testing
- [x] 15-location live prediction testing
- [x] Multi-location prediction report generation
- [x] CSV output validation
- [x] Live prediction API integration
- [x] Live prediction input and output validation
- [x] Live weather service error handling

## 8. Weather Source Compatibility
- [x] Forecast API vs Archive API comparison
- [x] Timestamp compatibility investigation
- [x] Daily precipitation comparison
- [x] Temperature comparison
- [x] Humidity comparison
- [x] Wind-speed comparison
- [x] 15-location compatibility audit
- [x] Compatibility reports and documentation
- [x] Common-date and complete-record validation
- [x] Weather source compatibility assessment

## 9. FastAPI Backend and API Development
- [x] FastAPI application setup
- [x] Health endpoint
- [x] Single prediction endpoint
- [x] Batch prediction endpoint
- [x] Live prediction endpoint
- [x] Location listing endpoint
- [x] Pydantic request validation
- [x] Strict 17-feature input schema
- [x] Production model integration
- [x] API endpoint registration verification
- [x] OpenAPI schema verification
- [x] Live weather-to-FastAPI integration test
- [x] HTTP 200 prediction response validation
- [x] 15-location live prediction through FastAPI
- [x] Multi-location API response validation
- [x] API error handling and failure testing
- [x] Typed response schemas
- [x] Consistent API response validation
- [x] Batch request size limits
- [x] API input validation and error responses

## 10. Backend Hardening and Configuration
- [x] Centralised application configuration
- [x] Environment variable loading using Python dotenv
- [x] `.env.example` template
- [x] Configurable timezone settings
- [x] Configurable live prediction parameters
- [x] Configurable API batch-size limits
- [x] Configurable CORS origins
- [x] CORS middleware configuration
- [x] Application logging configuration
- [x] Global exception handling
- [x] Generic internal server error responses
- [x] FastAPI lifespan-based application startup and shutdown
- [x] Dependency version pinning
- [x] Separate development dependencies
- [x] Backend automated test suite
- [x] API, validation, location and live-service tests
- [x] Git commit and remote repository synchronization
- [x] Full backend test execution: 23 tests passed

## 11. Database and Data Management
- [ ] PostgreSQL setup and configuration
- [ ] Database connection management
- [ ] SQLAlchemy ORM integration
- [ ] Database models and schema design
- [ ] Database migrations using Alembic
- [ ] Historical prediction storage
- [ ] Live weather data storage
- [ ] Prediction history retrieval
- [ ] Location and prediction relationship management
- [ ] Database schema and validation
- [ ] Database CRUD operations
- [ ] Database transaction and error handling
- [ ] Database integration tests
- [ ] API and database integration

## 12. Frontend Development
- [ ] React and TypeScript frontend setup
- [ ] Dashboard layout and UI development
- [ ] FastAPI backend integration
- [ ] Interactive geographical risk map
- [ ] Historical rainfall visualisation
- [ ] Weather analytics dashboard
- [ ] ML risk-score visualisation
- [ ] Location-wise prediction display
- [ ] Prediction history interface
- [ ] Alert and notification interface
- [ ] Loading, error and empty states
- [ ] Responsive UI implementation

## 13. Application Integration and Testing
- [ ] Integrate frontend, backend and ML pipeline
- [ ] End-to-end live prediction testing
- [ ] Multi-location application testing
- [ ] API and database integration testing
- [ ] Error handling and edge-case testing
- [ ] Performance and reliability testing
- [ ] Frontend and API response validation
- [ ] Database persistence verification
- [ ] Final regression testing

## 14. Deployment and Release
- [ ] Prepare reproducible deployment configuration
- [ ] Configure production environment variables
- [ ] Deploy FastAPI backend
- [ ] Deploy frontend
- [ ] Configure production database
- [ ] Configure production logging
- [ ] Add project documentation and usage instructions
- [ ] Finalise README and project documentation
- [ ] Conduct final end-to-end testing
- [ ] Publish the final project

---

### Current Development Status

- **Data engineering:** Completed
- **Feature engineering:** Completed
- **ML experimentation:** Core experiments completed
- **Model reliability:** Mostly completed; explainability review pending
- **Production ML pipeline:** Completed
- **Live prediction pipeline:** Completed
- **FastAPI backend:** Core development completed
- **Backend hardening:** Completed
- **Database integration:** Upcoming
- **Frontend development:** Planned
- **Deployment:** Planned

**Last Updated:** 29 November 2026

*TerraWatch is an ongoing machine learning project. This checklist tracks completed implementation work and the remaining development roadmap.*


## 10. Running the ML Environment

Clone the repository:

```bash
git clone https://github.com/Dipan2208/TerraWatch.git
cd TerraWatch
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
pip install pandas numpy requests matplotlib scikit-learn xgboost jupyter
```

Run Jupyter Notebook:

```bash
jupyter notebook
```

*Individual scripts and notebooks may require additional configuration or data files. Detailed execution instructions will be added as the pipeline is stabilised.*

## 11. Data Source

Historical weather data is obtained through:

- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)

Please consult the provider's documentation and applicable data terms when reusing the data.

## 12. Research Integrity

TerraWatch is an ongoing experimental project.

Its current results should be interpreted within the scope of the dataset, target definition, feature configuration, and validation strategy used in each experiment.

The project does not currently claim:
- Operational flood prediction.
- Verified disaster-warning capability.
- Real-world emergency response reliability.
- Generalisation to every location or weather condition.

The goal is to build a reproducible and carefully evaluated environmental ML system, with transparent reporting of both successful experiments and limitations.

## 13. Author

**Dipanjana Ghosh**  
Computer Science Undergraduate | Machine Learning & Software Development

- GitHub: [@Dipan2208](https://github.com/Dipan2208)
- Portfolio: [dipanjana-portfolio.vercel.app](https://dipanjana-portfolio.vercel.app)
- LinkedIn: [Dipanjana Ghosh](https://www.linkedin.com/in/dipanjana-ghosh-a99a522b6/)

---

<p align="center">
  <i>Building environmental intelligence through data, machine learning, and geospatial analysis.</i>
</p>
