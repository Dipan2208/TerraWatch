# TerraWatch — Model Experiment Log

## Experiment: Logistic Regression vs XGBoost

**Objective:** Compare a linear baseline and a gradient-boosted tree model for next-day heavy-rainfall classification.

**Dataset:** Andhra Pradesh multi-location historical weather dataset.

**Features:** 17 engineered historical weather features, including rainfall accumulations, temperature, humidity, wind, and location.

**Temporal split:**
- Training: 2015–2019
- Calibration: 2020–2021
- Validation: 2022–2023
- Final test: 2024–2025 (untouched)

**Training positives:** 83  
**Calibration positives:** 51  
**Validation positives:** 24

### Results

| Metric | Logistic + Sigmoid | XGBoost + Sigmoid |
|---|---:|---:|
| Average Precision | 0.008569 | 0.005058 |
| ROC-AUC | 0.812183 | 0.725807 |
| Brier Score | 0.002194 | 0.002193 |

### Findings

- Logistic Regression outperformed XGBoost on Average Precision and ROC-AUC.
- XGBoost did not improve rare-event ranking.
- Both models generated substantial false alarms.
- Calibrated Brier scores were marginally worse than the constant-prevalence baseline.
- Neither model is suitable for operational weather warnings.

### Decision

Retain 17-feature Logistic Regression with sigmoid calibration as an experimental candidate, not a production-ready predictor.

### Next step

Conduct spatiotemporal error analysis and investigate event dependence, location bias, seasonal effects, and data limitations before further model development.