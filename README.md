# TerraWatch — Environmental Risk Intelligence & Geospatial ML

**An experimental machine learning system for analysing historical rainfall patterns, identifying heavy-rainfall events, and exploring location-aware rainfall-risk prediction across Andhra Pradesh, India.**

<p align="center">
  <img src="https://img.shields.io/badge/Project-Research%20%26%20Development-blue" alt="Project Status"/>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&amp;logoColor=white" alt="Python"/>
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
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── rainfall.py
│   │   │
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   └── logging_config.py
│   │   │
│   │   ├── db/
│   │   │   ├── base.py
│   │   │   ├── crud.py
│   │   │   ├── models.py
│   │   │   └── session.py
│   │   │
│   │   ├── schemas/
│   │   │   └── rainfall.py
│   │   │
│   │   ├── services/
│   │   │   ├── live_rainfall_service.py
│   │   │   ├── location_service.py
│   │   │   └── rainfall_service.py
│   │   │
│   │   └── main.py
│   │
│   ├── migrations/
│   │   └── versions/
│   │       └── dd1e6a4111bf_create_prediction_tables.py
│   │
│   └── tests/
│       ├── test_live_rainfall_service.py
│       ├── test_location_service.py
│       ├── test_rainfall_api.py
│       └── test_rainfall_validation.py
│
├── ml/
│   ├── data/
│   │   ├── raw/
│   │   ├── processed/
│   │   └── external/
│   │
│   ├── models/
│   │   ├── terrawatch_rainfall_risk.joblib
│   │   └── terrawatch_model_metadata.json
│   │
│   ├── notebooks/
│   │
│   ├── reports/
│   │
│   └── src/
│       ├── ingestion/
│       │   ├── fetch_weather.py
│       │   ├── fetch_multi_location.py
│       │   ├── fetch_live_weather.py
│       │   ├── compare_weather_sources.py
│       │   └── audit_15_location_compatibility.py
│       │
│       ├── features/
│       │   ├── build_features.py
│       │   ├── build_advanced_features.py
│       │   ├── build_multi_location_features.py
│       │   ├── create_target.py
│       │   └── live_feature_builder.py
│       │
│       └── models/
│           ├── baseline_rainfall_models.py
│           ├── advanced_rainfall_models.py
│           ├── train_production_model.py
│           ├── predict_rainfall_risk.py
│           ├── compare_xgboost_logistic.py
│           ├── analyze_probability_calibration.py
│           ├── evaluate_final_holdout.py
│           └── validate_production_model.py
│
├── scripts/
│
├── .env.example
├── .gitignore
├── alembic.ini
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

*The structure represents the project's intended organisation; individual modules are being developed progressively.*


# Project Progress



# TerraWatch — Master Development Roadmap

**Last Updated:** 5 December 2026
**Repository:** [https://github.com/Dipan2208/TerraWatch](https://github.com/Dipan2208/TerraWatch)
**Branch:** `main`
**Latest Known Commit:** `2a3a091` — latest backend, ML analysis and documentation updates

**Status legend**

- [x] Completed and verified
- [~] Partially completed / requires further verification
- [ ] Pending

---

## 1. Project Setup

- [x] Project structure and directory organization
- [x] Python virtual environment setup
- [x] Git and project documentation setup
- [x] Environment variable configuration
- [x] `.env.example` template creation
- [x] Separate production and development dependency files
- [x] Dependencies and configuration
- [x] Dependency version pinning for reproducible setup
- [x] Reproducible clean-environment installation verification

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
- [x] Leakage and target-horizon audit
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
- [x] Consolidated model comparisons under identical evaluation splits
- [x] False-positive and false-negative analysis
- [x] Event detection and geographical generalisation evaluation
- [x] Decision-threshold selection using validation data
- [x] Model performance and error analysis documentation

## 5. Model Interpretability and Reliability

- [x] Calibration experiments
- [x] Calibrated production model
- [x] Robustness and sensitivity experiments
- [x] Document limitations and evaluation findings
- [x] Feature importance analysis
- [x] Production-model explainability analysis implementation
- [x] Model coefficient and prediction-contribution report generation
- [~] Further probability calibration assessment and interpretation
- [~] Detailed review of production-model failure cases
- [ ] Final interpretability report
- [ ] Document feature contributions and limitations for end users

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
- [x] Live prediction completeness validation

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
- [x] Live weather-to-FastAPI integration testing
- [x] HTTP 200 prediction response validation
- [x] 15-location live prediction through FastAPI
- [x] Multi-location API response validation
- [x] API error handling and failure testing
- [x] Typed response schemas
- [x] Consistent API response validation
- [x] Batch request size limits
- [x] API input validation and error responses
- [x] Prediction history API
- [x] Location-specific prediction history API
- [x] Individual prediction-run retrieval API
- [x] Pagination using limit and offset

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
- [x] FastAPI lifespan-based application startup and shutdown implementation
- [x] Dependency version pinning
- [x] Backend automated test suite
- [x] API, validation, location and live-service tests
- [x] Git commit and remote repository synchronization
- [x] Full backend regression suite — 38 tests passed
- [~] Production security configuration audit
- [x] Database transaction and rollback behaviour tested
- [ ] Authentication and authorisation assessment
- [ ] Rate limiting and abuse protection assessment
- [ ] Request timeout and external API retry policy review
- [ ] Structured logging and request correlation IDs
- [~] Production-safe startup and shutdown verification
- [ ] Final backend hardening checklist sign-off

## 11. Database and Data Management

- [x] PostgreSQL setup and configuration
- [x] Database connection management
- [x] SQLAlchemy ORM integration
- [x] Database models and schema design
- [x] Database migrations using Alembic
- [x] Historical prediction storage
- [x] Prediction-run and prediction-record relationships
- [x] Prediction history retrieval
- [x] Location-based prediction history retrieval
- [x] Individual prediction-run retrieval
- [x] Database schema and validation
- [x] Database CRUD operations
- [x] API and database integration
- [x] Database persistence verification
- [x] Database-backed history API tests
- [x] Database changes committed and pushed to GitHub
- [x] Database integration tests against PostgreSQL
- [x] API-to-PostgreSQL persistence tests
- [x] Database transaction and rollback verification
- [~] Database connection-pool configuration review
- [ ] Live weather observation storage (if required by final architecture)
- [x] Database indexing implementation
- [ ] Query-performance benchmarking under larger workloads
- [x] Database backup and restoration procedure documented and tested
- [ ] Migration upgrade and rollback testing
- [ ] Database retention and cleanup policy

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
- [ ] Frontend input validation
- [ ] API request and response handling
- [ ] Accessible UI and navigation

## 13. Application Integration and Testing

- [ ] Integrate frontend, backend and ML pipeline
- [ ] End-to-end live prediction testing
- [ ] Multi-location application testing
- [x] API and database integration testing
- [ ] Frontend and API response validation
- [ ] Error handling and edge-case testing across the complete application
- [ ] Database persistence verification through the UI
- [ ] Historical prediction retrieval through the UI
- [ ] Performance and reliability testing
- [ ] External weather API failure simulation across the complete application
- [ ] Concurrent request testing
- [ ] Final regression testing
- [ ] Cross-browser and responsive testing
- [ ] End-to-end test documentation

## 14. Deployment and Release

- [ ] Prepare reproducible deployment configuration
- [ ] Configure production environment variables
- [ ] Deploy FastAPI backend
- [ ] Deploy frontend
- [ ] Configure production database
- [ ] Configure production logging
- [ ] Configure HTTPS and secure headers
- [ ] Configure production CORS policy
- [ ] Add health checks and service monitoring
- [ ] Add project documentation and usage instructions
- [ ] Finalise README and project documentation
- [x] Document database setup and backup/restore procedure
- [ ] Document model training and inference workflow
- [ ] Conduct final end-to-end testing
- [ ] Publish the final project
- [ ] Verify deployed application and API availability

## 15. Additional Engineering and Production Readiness

- [ ] Continuous Integration using GitHub Actions
- [ ] Automated test execution on pull requests
- [ ] Automated linting and formatting checks
- [ ] Static type checking
- [ ] Dependency vulnerability scanning
- [ ] Secret and credential leak prevention
- [ ] Model versioning and reproducibility
- [ ] Dataset and experiment version documentation
- [ ] Model metadata and training configuration tracking
- [ ] Prediction traceability to model version
- [ ] API performance benchmarking
- [ ] Database query optimisation
- [ ] Monitoring of prediction failures
- [ ] Monitoring of live weather API failures
- [ ] Model drift and data drift monitoring strategy
- [ ] Operational troubleshooting documentation

---

# Current Development Status

| Area | Updated status |
|---|---|
| Project setup | Completed; clean-environment installation and tests verified |
| Data engineering | Completed |
| Feature engineering | Completed |
| ML experimentation | Core experiments completed |
| Model reliability | Calibration experiments completed; further interpretability review pending |
| Production ML pipeline | Completed |
| Live prediction pipeline | Completed; 15-location API verification passed |
| FastAPI backend | Core development and regression tests completed |
| Backend hardening | Substantially implemented; security and operational audit pending |
| Database integration | Core implementation, indexing, persistence tests and backup/restore verification completed |
| Frontend development | Not started |
| Application integration | Not started |
| Deployment | Not started |

# Latest Verified Milestones — 5 December 2026

### Clean-environment verification

- Created a separate verification environment: `.venv_verify`.
- Installed production dependencies using `requirements.txt`.
- Installed development dependencies using `requirements-dev.txt`.
- Verified the application test suite in the clean environment.
- Disabled unused FastAPI native telemetry features to avoid a compatibility failure in the test environment. TerraWatch application logging remains configured separately.

### Automated testing

Full test suite: **38 passed, 0 failed**.

| Test group | Passed |
|---|---:|
| Database integration tests | 6 |
| API-to-PostgreSQL integration tests | 5 |
| Live rainfall service tests | 4 |
| Location service tests | 5 |
| API tests | 13 |
| Rainfall validation tests | 5 |
| **Total** | **38** |

- PostgreSQL transaction rollback test passed.
- API persistence tests passed.
- Live prediction API test passed.
- Clean-environment regression run completed in approximately 6.08 seconds.
- Two non-blocking deprecation warnings remain:
  - OpenTelemetry logs module deprecation.
  - Starlette recommends `httpx2` instead of `httpx` for its TestClient integration.

### Live prediction verification

- Live prediction endpoint returned successful results for all 15 configured locations.
- Multi-location response and persistence were verified.
- Prediction history and pagination were tested.
- Invalid input and missing-run responses were verified.

### PostgreSQL and database hardening

- PostgreSQL configured and connected.
- SQLAlchemy ORM and Alembic migrations implemented.
- Prediction-run and rainfall-prediction persistence implemented.
- Database constraints and indexes added.
- Database history retrieval and case-insensitive location lookup verified.
- Backup and restore procedure documented in `docs/database-backup-restore.md`.
- Backup restored into a separate test database.
- Restored table counts and migration version verified.

### Production ML analysis and explainability

- Production-model error-analysis script implemented.
- Production-model explainability script implemented.
- Model coefficient and prediction-contribution reports generated.
- Error-case, false-alarm and location-wise analysis reports generated.
- Further interpretation and consolidation of findings into the final report remain pending.

### GitHub synchronization

- Latest known commit: `2a3a091`
- Branch: `main`
- Repository: [https://github.com/Dipan2208/TerraWatch](https://github.com/Dipan2208/TerraWatch)
- Local branch synchronized with `origin/main`.
- Working tree verified clean after the push.

---

# Immediate Next Development Phase

## Phase 1 — Backend hardening and security review

1. Review the existing backend configuration and security implementation.
2. Review database connection handling and connection-pool configuration.
3. Review API exception handling and application logging.
4. Assess authentication and authorisation requirements.
5. Assess rate limiting and abuse protection requirements.
6. Review external API timeout, retry and failure-handling policies.
7. Verify production configuration and startup/shutdown behaviour.
8. Review structured logging and request correlation requirements.
9. Run the complete regression suite after any changes.
10. Complete the backend hardening checklist before starting frontend development.

## Phase 2 — Database hardening

1. Review database connection pooling and transaction boundaries.
2. Test Alembic migration upgrades and rollback procedures.
3. Review prediction-history scalability.
4. Benchmark important database queries under larger workloads.
5. Review database retention and cleanup requirements.
6. Maintain the tested backup and restoration procedure.

## Phase 3 — ML interpretability completion

1. Review the generated production-model explainability reports.
2. Complete the SHAP or equivalent explainability assessment.
3. Review probability calibration and reliability findings.
4. Examine representative false-positive and false-negative cases.
5. Document feature contributions and model limitations.
6. Prepare the final interpretability report.

## Phase 4 — Frontend development

Build the React and TypeScript dashboard after backend and database interfaces are stable.

Planned frontend work:

- Dashboard layout and navigation.
- Location-wise rainfall-risk display.
- Interactive geographical risk map.
- Historical prediction visualisation.
- Live prediction integration.
- Prediction history interface.
- Weather analytics and risk-score visualisation.
- Loading, error and empty states.
- Responsive and accessible UI.

## Phase 5 — Application integration and deployment

1. Integrate the frontend, backend, PostgreSQL and ML pipeline.
2. Complete end-to-end application testing.
3. Test multi-location prediction workflows.
4. Verify frontend and API error handling.
5. Perform performance and reliability testing.
6. Finalise production configuration and environment variables.
7. Complete deployment-readiness and security checks.
8. Deploy the application and verify its availability.

---

**Current milestone:** Core backend, PostgreSQL integration, clean-environment regression testing, database indexing, backup/restore verification and production-model analysis implemented.

**Next immediate checkpoint:** Complete the remaining backend hardening and security review before beginning frontend development.

**Important:** The 38 passing tests establish the current automated test baseline. They do not, by themselves, establish production security, load capacity or deployment readiness. The two dependency deprecation warnings are documented and are not test failures.

---

*TerraWatch is an ongoing machine learning and software engineering project. This roadmap distinguishes implemented functionality from tasks that still require verification, testing or development. A completed implementation item does not automatically imply production readiness.*


---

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
