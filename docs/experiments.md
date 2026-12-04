# TerraWatch — ML Experiments & Evaluation Report

> A chronological record of model development, feature experiments, temporal validation, spatial generalisation, uncertainty analysis, and rainfall-event evaluation.

## 1. Project Overview

TerraWatch is an environmental risk intelligence project focused initially on rainfall-related risk analysis across selected locations in Andhra Pradesh, India.

The machine learning component investigates whether historical weather patterns can help identify future heavy-rainfall events.

The experimentation process prioritises:

- Leakage-free temporal validation.
- Spatial generalisation across locations.
- Comparison against simple climatological baselines.
- Evaluation under severe class imbalance.
- Event-level detection and advance-warning capability.
- Honest reporting of uncertainty and limitations.

**Important:** TerraWatch is an experimental risk-analysis platform. Its model outputs are not official meteorological forecasts or government weather warnings.

---

## 2. Dataset Construction

### 2.1 Weather Data Collection

Historical daily weather data was collected using the Open-Meteo Historical Weather API.

Source: https://open-meteo.com/en/docs/historical-weather-api

Dataset configuration:

| Property | Value |
|---|---:|
| Geographic coverage | 15 selected locations |
| Historical period | 2015–2025 |
| Records per location | 4,018 |
| Total raw records | 60,270 |
| Duplicate location-date records | 0 |
| Missing values | 0 |

Weather variables collected:

- Mean temperature
- Maximum temperature
- Minimum temperature
- Daily precipitation
- Mean relative humidity
- Maximum wind speed

The selected coordinates are approximate city-area sampling points. They should not be interpreted as official weather-station locations or complete district-level spatial coverage.

**Data provenance limitation:** Open-Meteo historical data uses reanalysis products. These records are not equivalent to direct IMD station observations.

### 2.2 Feature Engineering

Historical weather features were constructed independently for each location.

The initial feature set included:

- Previous-day rainfall.
- Previous 3-day rainfall.
- Previous 7-day rainfall.
- Previous-day temperature.
- Previous 3-day average temperature.
- Previous-day humidity.
- Previous-day wind speed.
- Month.
- Day of year.

A more advanced feature set was subsequently developed.

### 2.3 Advanced Features

The advanced dataset contains 17 weather and temporal features:

| Category | Features |
|---|---|
| Rainfall history | Previous 1, 3, 7, 14 and 30-day rainfall |
| Rainfall intensity | Maximum rainfall during previous 7 days |
| Rainfall frequency | Number of rainy days during previous 7 days |
| Temperature | Previous-day temperature, 3-day average, daily change |
| Humidity | Previous-day humidity, 3-day average, daily change |
| Wind | Previous-day wind speed, maximum previous 7-day wind speed |
| Temporal | Month, day of year |

All rolling and lagged features were constructed using past observations only.

The advanced dataset contains:

- 59,805 records.
- 15 locations.
- 3,987 records per location.
- Zero missing values.
- Zero duplicate location-date records.

### 2.4 Target Definition

Heavy rainfall was defined using the threshold:

**Daily precipitation ≥ 64.5 mm.**

This threshold is based on an IMD heavy-rainfall threshold, but the labels are derived from Open-Meteo reanalysis precipitation.

The resulting advanced dataset contains:

| Class | Records |
|---|---:|
| Non-heavy rainfall | 59,609 |
| Heavy rainfall | 196 |
| Total | 59,805 |

Positive class prevalence: approximately **0.328%**.

The dataset therefore has an extremely imbalanced classification problem.

The 196 positive location-days form 173 local rainfall episodes:

| Episode duration | Number of episodes |
|---|---:|
| 1 day | 151 |
| 2 days | 21 |
| 3 days | 1 |
| Total | 173 |

These are local location-level episodes, not necessarily independent meteorological systems.

### 2.5 Next-Day Prediction Dataset

The prediction target was shifted by one day.

For each location:

- Features are constructed from weather observations available up to the prediction issue date.
- The target corresponds to the following day's heavy-rainfall label.
- Same-day target weather observations are excluded from model features.

The next-day model dataset contains 60,150 records, with 196 positive targets.

The advanced model dataset contains 59,805 records after applying the longer historical lookback and next-day target construction.

---

## 3. Experimental Validation Strategy

Random train-test splitting was avoided because it could allow future weather patterns to influence model training.

Chronological splitting was used throughout the primary experiments.

### 3.1 Original Temporal Split

| Dataset partition | Period |
|---|---|
| Training | 2015–2021 |
| Validation | 2022–2023 |
| Final test | 2024–2025 |

The final test period was kept separate from model selection.

### 3.2 Calibration and Development Split

For experiments requiring a separate calibration period:

| Partition | Period |
|---|---|
| Model training | 2015–2019 |
| Calibration | 2020–2021 |
| Validation | 2022–2023 |
| Final test | 2024–2025 |

This allowed calibration to use historical data preceding the validation period.

### 3.3 Spatial Generalisation Split

For leave-one-location-out experiments:

- Train on 14 locations.
- Hold out one location.
- Train using data through 2019.
- Evaluate the held-out location during 2022–2023.
- Repeat for all 15 locations.

This tests whether the model can generalise to a location excluded from its training data.

A two-year temporal gap, 2020–2021, was retained in these experiments.

---

## 4. Baseline Model Experiments

### 4.1 Models Evaluated

The initial experiments compared:

1. Dummy Classifier.
2. Logistic Regression.
3. Random Forest.

The models used nine initial features and categorical location encoding.

Logistic Regression used:

- Median imputation.
- Standard scaling.
- One-hot encoding of location.
- Balanced class weights.
- Maximum 3,000 iterations.

Random Forest used:

- 400 estimators.
- Maximum depth of 12.
- Minimum 5 samples per leaf.
- Balanced subsampling of classes.

### 4.2 Validation Results

| Model | Average Precision | ROC-AUC |
|---|---:|---:|
| Dummy Classifier | 0.002192 | 0.500000 |
| Logistic Regression | 0.015783 | 0.852649 |
| Random Forest | 0.007794 | 0.791701 |

Logistic Regression showed the strongest ranking performance in this experiment.

However, its default 0.5 threshold generated a very large number of positive predictions.

Validation confusion counts:

| Metric | Logistic Regression |
|---|---:|
| True positives | 21 |
| False positives | 3,322 |
| False negatives | 3 |
| True negatives | 7,604 |

The model achieved high recall but extremely poor precision.

**Conclusion:** Logistic Regression was a stronger initial ranking model, but its default classification threshold was unsuitable for operational alerts.

---

## 5. Advanced Feature Experiment

An expanded 17-feature dataset was evaluated using Logistic Regression and Random Forest.

### Results

| Model | Average Precision | ROC-AUC |
|---|---:|---:|
| Dummy Classifier | 0.002192 | 0.500000 |
| Advanced Logistic Regression | 0.014010 | 0.860501 |
| Advanced Random Forest | 0.006951 | 0.797482 |

The advanced Logistic Regression model had slightly higher ROC-AUC but lower Average Precision than the original nine-feature Logistic Regression.

This indicated that adding more historical weather features did not automatically improve the model's ability to identify rare heavy-rainfall cases.

**Conclusion:** More features did not produce a consistent improvement.

---

## 6. Feature Ablation Experiment

A feature ablation experiment compared the original nine-feature model against the advanced 17-feature model using the same dataset and temporal split.

### Logistic Regression

| Metric | Original 9 features | Advanced 17 features |
|---|---:|---:|
| Average Precision | 0.015783 | 0.014010 |
| ROC-AUC | 0.852649 | 0.860501 |
| Precision | 0.006282 | 0.007038 |
| Recall | 0.875000 | 0.916667 |
| F1-score | 0.012474 | 0.013968 |

### Random Forest

| Metric | Original 9 features | Advanced 17 features |
|---|---:|---:|
| Average Precision | 0.007794 | 0.006951 |
| ROC-AUC | 0.791701 | 0.797482 |

The original Logistic Regression model achieved better Average Precision.

The advanced Logistic Regression model achieved slightly better recall and ROC-AUC at the evaluated threshold.

**Conclusion:** The original nine-feature Logistic Regression remained a competitive candidate. The additional features did not establish a clear overall improvement.

---

## 7. Error Analysis

The original nine-feature Logistic Regression model was examined to understand its validation errors.

Validation confusion counts:

- True positives: 21
- False positives: 3,322
- False negatives: 3
- True negatives: 7,604

Some locations produced particularly large numbers of false-positive predictions.

For example:

| Location | Actual positive cases | True positives | False positives |
|---|---:|---:|---:|
| Srikakulam | 3 | 3 | 443 |
| Visakhapatnam | 3 | 3 | 428 |

The analysis also identified missed heavy-rainfall cases in Kadapa, Nellore and Ongole.

This demonstrated that aggregate model metrics can hide substantial differences in location-level performance.

**Conclusion:** Location-specific error analysis is necessary before interpreting model performance as geographically reliable.

---

## 8. Probability Calibration Experiments

Class-weighted Logistic Regression produced highly inflated prediction scores.

Calibration experiments compared:

- Balanced Logistic Regression.
- Balanced Logistic Regression with sigmoid calibration.
- Balanced Logistic Regression with isotonic calibration.
- Unweighted Logistic Regression.
- Unweighted Logistic Regression with sigmoid calibration.
- Unweighted Logistic Regression with isotonic calibration.

A chronological calibration split was used:

- Training: 2015–2019.
- Calibration: 2020–2021.
- Validation: 2022–2023.

### Calibration Results

| Model | Average Precision | Brier Score |
|---|---:|---:|
| Balanced Logistic | 0.014883 | 0.185197 |
| Balanced + Sigmoid | 0.014883 | 0.002194 |
| Balanced + Isotonic | 0.010681 | 0.002190 |
| Unweighted Logistic | 0.012429 | 0.002194 |
| Unweighted + Sigmoid | 0.012429 | 0.002201 |
| Unweighted + Isotonic | 0.008810 | 0.002189 |

Validation prevalence was approximately 0.002192.

A constant-prevalence prediction achieved a Brier score of approximately 0.002187.

Therefore, the calibrated models did not demonstrate a meaningful improvement over the prevalence-only Brier baseline.

**Conclusion:** Calibration reduced excessive probability scores, but did not establish reliable probabilistic prediction.

---

## 9. XGBoost Comparison

XGBoost was introduced to compare nonlinear tree-based learning against Logistic Regression.

### Configuration

- 400 estimators.
- Maximum tree depth: 3.
- Learning rate: 0.03.
- Minimum child weight: 5.
- Subsample: 0.8.
- Column subsampling: 0.8.
- L2 regularisation: 5.
- Gamma: 0.1.
- Histogram-based tree construction.
- Positive-class weighting based on training prevalence.

Both models were calibrated using the 2020–2021 calibration period before evaluation on 2022–2023.

### Validation Results

| Model | Average Precision | ROC-AUC | Brier Score |
|---|---:|---:|---:|
| Logistic Regression + Sigmoid | 0.008569 | 0.812183 | 0.002194 |
| XGBoost + Sigmoid | 0.005058 | 0.725807 | 0.002193 |

At the evaluated classification thresholds, Logistic Regression generally achieved stronger point-level ranking performance.

XGBoost produced fewer alerts at some thresholds, but also missed more positive cases.

**Conclusion:** XGBoost did not outperform Logistic Regression in this particular calibrated point-level experiment.

---

## 10. Spatiotemporal Generalisation

The models were evaluated across different years to understand temporal stability.

The validation period contained:

- 730 calendar days.
- 12 positive event dates.
- 24 positive location-days.

The analysis showed considerable year-to-year variation.

For example, XGBoost's daily event-ranking performance was:

| Year | Average Precision | ROC-AUC |
|---|---:|---:|
| 2022 | 0.006159 | 0.635098 |
| 2023 | 0.008341 | 0.781896 |

Only 12 positive calendar dates were available, making annual estimates unstable.

**Conclusion:** A strong aggregate metric does not guarantee consistent performance across individual years.

---

## 11. Daily Event Aggregation

Point-level predictions were aggregated into daily event scores.

For each date:

- Daily actual event = maximum actual label across the 15 locations.
- Daily risk score = maximum predicted score across the 15 locations.

The maximum score was used to identify whether any sampled location had an elevated predicted risk.

### Daily Benchmark Results

| Model | Average Precision | ROC-AUC |
|---|---:|---:|
| Constant prevalence | 0.016438 | 0.500000 |
| Monthly climatology | 0.019573 | 0.569638 |
| Location-month climatology | 0.023912 | 0.650998 |
| Logistic Regression | 0.049021 | 0.756848 |
| XGBoost | 0.057640 | 0.822772 |

XGBoost achieved the strongest daily ranking metrics in this experiment.

However, the maximum of 15 location-level scores is a ranking score, not a calibrated probability of a regional rainfall event.

---

## 12. Unseen-Location Generalisation

A leave-one-location-out experiment was conducted to evaluate spatial transfer.

Each model was trained on 14 locations and evaluated on the remaining unseen location.

### Point-Level Results

| Model | Average Precision | ROC-AUC |
|---|---:|---:|
| Constant prevalence | 0.002192 | 0.500000 |
| Monthly climatology | 0.002180 | 0.481680 |
| Logistic Regression | 0.012533 | 0.828021 |
| XGBoost | 0.004229 | 0.718317 |

### Daily Event Results

| Model | Average Precision | ROC-AUC |
|---|---:|---:|
| Constant prevalence | 0.016438 | 0.500000 |
| Monthly climatology | 0.019573 | 0.569573 |
| Logistic Regression | 0.075080 | 0.837512 |
| XGBoost | 0.057806 | 0.845404 |

Logistic Regression performed strongly in point-level spatial transfer.

XGBoost achieved slightly higher daily ROC-AUC, while Logistic Regression achieved higher daily Average Precision.

Individual location-level results were unstable because several locations contained very few positive validation cases.

**Conclusion:** Both models showed some spatial ranking capability, but the limited positive sample prevents strong claims about generalisation to unseen locations.

---

## 13. Geographic Feature Transfer

Geographic features were added to evaluate whether latitude and longitude improved spatial generalisation.

Three configurations were compared:

1. Weather-only features.
2. Weather plus geographic coordinates.
3. Weather plus geographic features and interactions.

### Point-Level Average Precision

| Model | Weather only | Weather + geography | Geography interactions |
|---|---:|---:|---:|
| Logistic Regression | 0.012533 | 0.006865 | 0.006876 |
| XGBoost | 0.004229 | 0.004702 | 0.005056 |

### Daily Average Precision

| Model | Weather only | Weather + geography | Geography interactions |
|---|---:|---:|---:|
| Logistic Regression | 0.075080 | 0.029867 | 0.030458 |
| XGBoost | 0.057806 | 0.056712 | 0.060036 |

Weather-only Logistic Regression performed better than its geographic feature variants.

Geographic interactions produced a small daily Average Precision increase for XGBoost, but this did not establish a reliable overall improvement.

**Conclusion:** Latitude and longitude did not consistently improve spatial generalisation.

---

## 14. Block Bootstrap Sensitivity Analysis

Conducted a temporal block-bootstrap sensitivity experiment using block lengths of 3, 7, 14, and 30 days, with 2,000 bootstrap replicates.

The experiment evaluated ranking uncertainty and paired model differences while preserving temporal dependence.

Key findings:

- XGBoost consistently outperformed monthly climatology in daily-event ranking across the evaluated configurations.
- Weather-only Logistic Regression showed stronger point-level spatial generalisation than its geographic feature variants.
- Adding latitude and longitude did not demonstrate a consistent improvement for XGBoost.
- Geographic feature interactions did not establish a reliable improvement over weather-only features.
- Daily Logistic Regression versus XGBoost differences were not statistically conclusive across the evaluated block lengths.

Limitations:

- Validation contained only 12 positive daily event dates.
- Bootstrap intervals remain wide for several comparisons.
- Daily maximum scores are ranking scores, not calibrated regional event probabilities.
- These results do not establish operational warning capability.

**Conclusion:** Bootstrap analysis provides useful evidence about uncertainty, but the limited number of independent event clusters restricts confidence in model comparisons.

---

## 15. Rainfall Event-Level Evaluation

The 2022–2023 validation period contained eight identified consecutive-date event clusters.

| Event | Date |
|---|---|
| EVENT_01 | 11 May 2022 |
| EVENT_02 | 8 August 2022 |
| EVENT_03 | 9 September 2022 |
| EVENT_04 | 4 October 2022 |
| EVENT_05 | 15 October 2022 |
| EVENT_06 | 1 November 2022 |
| EVENT_07 | 24–27 July 2023 |
| EVENT_08 | 4–5 December 2023 |

The first event-evaluation experiment used alert thresholds that generated excessive alert dates.

This highlighted the need to evaluate event detection under a constrained alert budget.

A subsequent fixed-alert-budget experiment compared Logistic Regression, XGBoost and monthly climatology.

At a retrospective 5% alert budget with a three-day event window:

| Model | Events detected | Detection rate |
|---|---:|---:|
| Logistic Regression | 3 / 8 | 37.5% |
| XGBoost | 5 / 8 | 62.5% |
| Monthly climatology | 1 / 8 | 12.5% |

**Important limitation:** This experiment selected the top 5% of validation-period dates retrospectively. It was useful for model comparison but did not represent a deployable fixed-threshold policy.

The lead-time calculation was subsequently corrected to use prediction issue dates rather than target dates.

---

## 16. Frozen Alert Threshold Experiment

### 16.1 Objective

Evaluate whether a numerical XGBoost threshold selected using an earlier period can provide advance warning of heavy-rainfall events in later years.

This experiment was designed to avoid selecting an alert threshold retrospectively from the validation period.

### 16.2 Methodology

The experiment used the leave-one-location-out XGBoost training procedure.

- Model training period: 2015–2019.
- Development prediction period: 2020–2023.
- Threshold selection period: 2021.
- Validation period: 2022–2023.
- Final test period: 2024–2025, kept untouched.

For each location, the model was trained on the other 14 locations.

Daily scores were constructed as the maximum XGBoost score across the 15 locations.

The threshold was selected from the highest-scoring 5% of dates in 2021.

### 16.3 Frozen Threshold

| Parameter | Value |
|---|---:|
| Threshold year | 2021 |
| Threshold selection days | 365 |
| Target alert budget | 5% |
| Target alert dates | 19 |
| Frozen score threshold | 0.8713132739 |

The threshold was then applied unchanged to the diagnostic and validation periods.

### 16.4 Development Results

| Period | Days | Positive event dates | Alerts | True positives |
|---|---:|---:|---:|---:|
| 2020 diagnostic | 366 | 14 | 6 | 2 |
| 2021 threshold selection | 365 | 11 | 19 | 0 |
| 2022–2023 validation | 730 | 12 | 14 | 0 |

The frozen threshold produced zero exact-date event detections in the 2021 threshold-selection period and the 2022–2023 validation period.

This demonstrated that a threshold selected using an alert budget in one year does not necessarily retain the same detection characteristics in later years.

### 16.5 Event-Window Evaluation

The threshold was additionally evaluated against the eight validation event clusters.

Evaluation assumptions:

- Three-day pre-event warning window.
- Issue date = prediction target date minus one day.
- Threshold unchanged at 0.871313.
- Event detection counted if an alert was issued within the defined pre-event or event window.

Results:

| Metric | Result |
|---|---:|
| Total event clusters | 8 |
| Detected events | 3 |
| Missed events | 5 |
| Pre-event detections | 3 |
| Ongoing-event detections | 0 |
| Event detection rate | 37.5% |
| Average lead among detected events | 3 days |

Detected events:

| Event | First alert issue date | Advance notice |
|---|---|---:|
| EVENT_02 | 5 August 2022 | 3 days |
| EVENT_05 | 12 October 2022 | 3 days |
| EVENT_07 | 21 July 2023 | 3 days |

The validation period contained 14 alert dates:

- 3 alert dates fell inside evaluated event windows.
- 11 alert dates fell outside evaluated event windows.

Event-window alert precision:

**3 / 14 = 21.43%.**

Alerts outside the evaluated event windows should not automatically be classified as meteorological false alarms because the event catalogue may not contain every significant rainfall episode.

### 16.6 Interpretation

The frozen threshold demonstrated limited retrospective advance-warning capability.

Three events were detected three days before their identified start dates. However, five events were missed.

The model's daily scores also varied substantially between years, suggesting that score distributions may shift over time.

The experiment reinforces an important distinction:

- Ranking performance measures how well a model orders event and non-event dates.
- Threshold performance measures whether a particular cutoff produces useful alerts.
- Event-level performance measures whether alerts arrive early enough to be useful.

These are different evaluation objectives.

**Conclusion:** The current threshold is not suitable for operational rainfall warnings. It has been retained unchanged for the final test to preserve experimental integrity.

---

---

## 17. Final Holdout Evaluation (2024–2025)

### 17.1 Objective

A final chronological holdout evaluation was conducted to assess whether the selected Logistic Regression model could rank heavy-rainfall risk during a previously untouched period.

The evaluation followed a Leave-One-Location-Out (LOLO) strategy across all 15 sampling locations.

### 17.2 Evaluation Methodology

For each held-out location:

- Training period: 2015–2019, using the other 14 locations.
- Calibration period: 2020–2021, using the other 14 locations.
- Final test period: 2024–2025, using only the held-out location.

The 2022–2023 validation period was excluded from this final experiment.

Model configuration:

- Median imputation.
- Standard scaling.
- Balanced Logistic Regression.
- Maximum 3,000 iterations.
- Sigmoid probability calibration using the separate calibration period.

The final evaluation generated 10,965 point-level predictions across 15 locations.

### 17.3 Point-Level Results

| Metric | Result |
|---|---:|
| Test records | 10,965 |
| Positive location-days | 38 |
| Positive prevalence | 0.3466% |
| Average Precision | 0.007704 |
| ROC-AUC | 0.746697 |
| Brier score | 0.003486 |
| Mean predicted score | 0.004615 |

### 17.4 Daily-Event Results

Point-level predictions were aggregated into daily event scores.

For each date:

- Actual daily event = maximum actual rainfall label across the 15 locations.
- Daily risk score = maximum predicted score across the 15 locations.

This maximum score is a ranking score, not a calibrated probability of a regional event.

| Metric | Result |
|---|---:|
| Test dates | 731 |
| Positive event dates | 18 |
| Event prevalence | 2.4624% |
| Average Precision | 0.071634 |
| ROC-AUC | 0.776219 |
| Brier score | 0.024430 |
| Mean daily score | 0.009213 |

### 17.5 Daily Benchmark Comparison

The final model was compared against constant historical prevalence and monthly climatology.

Monthly climatology was calculated using training-period data through 2019 only, with Beta(1,1) smoothing.

| Model | Average Precision | ROC-AUC | Brier score |
|---|---:|---:|---:|
| Constant historical prevalence | 0.024624 | 0.500000 | 0.024029 |
| Monthly climatology | 0.055408 | 0.781050 | 0.023604 |
| TerraWatch Logistic Regression | 0.071634 | 0.776219 | 0.024430 |

Logistic Regression achieved the highest observed Average Precision, approximately 29.3% higher than monthly climatology.

However:

- Monthly climatology achieved slightly higher ROC-AUC.
- Monthly climatology achieved a lower Brier score.
- Logistic Regression did not establish superior overall probability quality.

The result suggests useful ranking information, but does not demonstrate reliable probability calibration.

### 17.6 Paired Moving-Block Bootstrap

A paired moving-block bootstrap compared daily Average Precision between Logistic Regression and monthly climatology.

Configuration:

- 2,000 bootstrap repetitions.
- Block lengths of 3, 7, 14 and 30 days.
- Fixed random seed: 42.

Observed Average Precision difference:

`0.016226`

| Block length | 95% confidence interval | Fraction of positive differences |
|---:|---:|---:|
| 3 days | [-0.017883, 0.115403] | 75.45% |
| 7 days | [-0.022975, 0.096745] | 75.10% |
| 14 days | [-0.018418, 0.091021] | 78.95% |
| 30 days | [-0.019288, 0.088489] | 80.45% |

All four confidence intervals include zero.

Therefore, although Logistic Regression achieved higher observed Average Precision, the available evidence does not establish a statistically reliable advantage over monthly climatology.

Only 18 positive daily event dates were available in the final test period, resulting in substantial uncertainty.

### 17.7 Interpretation

The final holdout experiment provides evidence that historical weather features contain useful ranking information for next-day heavy-rainfall risk.

However, the results also demonstrate that:

- Ranking performance and probability calibration are different objectives.
- Monthly climatology remains a competitive baseline.
- The observed model advantage is uncertain.
- The limited number of positive events restricts the strength of conclusions.
- The current model is not validated for operational rainfall warnings.

### 17.8 Research Conclusion

Balanced Logistic Regression with sigmoid calibration is retained as a production candidate for further research and inference development.

Monthly climatology should remain an important benchmark and complementary seasonal reference.

No operational alert threshold is selected from the final test period.

The current experiment uses historical weather observations to estimate next-day risk. It does not yet incorporate live numerical weather forecasts.

### 17.9 Generated Reports

- `final_holdout_point_predictions.csv`
- `final_holdout_daily_predictions.csv`
- `final_holdout_metrics.csv`
- `final_holdout_daily_benchmark.csv`
- `final_holdout_bootstrap_uncertainty.csv`

---

## 18. Consolidated Findings

| Experiment | Main finding |
|---|---|
| Baseline comparison | Logistic Regression outperformed initial Random Forest and Dummy baselines in Average Precision. |
| Advanced features | More features did not consistently improve Average Precision. |
| Feature ablation | Original nine-feature Logistic Regression remained competitive. |
| Error analysis | Severe false-positive concentration and location-level variation were observed. |
| Calibration | Calibration reduced score inflation but did not meaningfully outperform the prevalence-only Brier baseline. |
| XGBoost comparison | Logistic Regression performed better in the calibrated point-level comparison. |
| Daily aggregation | XGBoost achieved stronger daily Average Precision than the tested daily baselines. |
| Unseen-location testing | Both models showed some ranking capability, but positive cases were sparse. |
| Geographic feature transfer | Geographic features did not consistently improve performance. |
| Block bootstrap | Model comparisons have substantial uncertainty due to limited event counts. |
| Fixed alert budget | XGBoost detected more event clusters than the other tested methods at the retrospective 5% budget. |
| Frozen threshold | Three of eight validation event clusters were detected three days in advance. |

---

## 19. Limitations

The following limitations apply to the current experimental results.

### Dataset limitations

- Only 15 approximate city-area sampling locations were included.
- Historical weather data comes from reanalysis rather than direct station observations.
- The dataset has extremely low positive-class prevalence.
- The heavy-rainfall labels may differ from IMD observation-day conventions.

### Modelling limitations

- Extreme class imbalance makes precision and threshold selection difficult.
- Daily maximum scores are not calibrated regional probabilities.
- Year-to-year score distributions may shift.
- Location-level event counts are insufficient for strong claims about every location.
- The current model uses historical weather observations and is not yet a live forecast pipeline.

### Evaluation limitations

- The validation period contains only 12 positive daily event dates and eight identified event clusters.
- Bootstrap uncertainty remains substantial.
- Event detection metrics are sensitive to the event-window definition.
- An alert outside the identified event catalogue is not necessarily a false meteorological warning.
- Retrospective alert-budget experiments should not be presented as deployable alert policies.

---

## 20. Next Steps

The next development stages are:

1. Complete the frozen-threshold evaluation on the untouched 2024–2025 test period.
2. Compare test-period ranking performance against climatological baselines.
3. Evaluate point-level and daily-event detection separately.
4. Evaluate event detection, advance lead time and alert frequency.
5. Document the final test results without modifying the model or threshold retrospectively.
6. Decide whether the current model is suitable for a research demonstration or requires further development.
7. Build a reproducible production inference pipeline.
8. Integrate model inference through FastAPI.
9. Develop the React-based environmental risk dashboard.
10. Deploy the platform and document model limitations clearly.

---

## 21. Final Research Position

TerraWatch has progressed from historical weather-data processing to a series of structured machine learning experiments involving temporal validation, spatial transfer, feature ablation, calibration, uncertainty estimation and event-level evaluation.

The experiments have shown that:

- Model ranking performance can improve over simple climatological baselines.
- Spatial generalisation is possible but remains uncertain.
- Additional geographic features do not guarantee better performance.
- Strong ROC-AUC does not automatically translate into useful rainfall alerts.
- A frozen threshold can reveal weaknesses that retrospective alert-budget experiments hide.

The current model is an experimental foundation, not a validated operational warning system.

**The objective of the next stage is not to manufacture better metrics. It is to determine whether TerraWatch can produce reliable, reproducible and scientifically defensible environmental risk information.**

---

## 22. Live Forecast API vs Archive API Compatibility — 15 Locations

### 22.1 Objective

This experiment evaluates the compatibility between two Open-Meteo weather data sources across the 15 selected Andhra Pradesh locations:

- Forecast API: `https://api.open-meteo.com/v1/forecast`
- Historical Weather Archive API: `https://archive-api.open-meteo.com/v1/archive`

The objective is to determine whether daily weather features aggregated from the live Forecast API are numerically compatible with corresponding daily values from the Archive API.

This is a data-source compatibility experiment, not an evaluation of weather forecast accuracy or rainfall-risk model performance.

### 22.2 Experimental Configuration

- Locations: 15
- Requested audit period: 2026-08-29 to 2026-11-28
- Requested duration: 92 calendar days
- Forecast API hourly variables:
  - `temperature_2m`
  - `relative_humidity_2m`
  - `precipitation`
  - `wind_speed_10m`
- Daily aggregation:
  - `temperature_2m_mean`: hourly temperature mean
  - `relative_humidity_2m_mean`: hourly humidity mean
  - `precipitation_sum`: hourly precipitation sum
  - `wind_speed_10m_max`: hourly wind-speed maximum
- Timezone: `Asia/Kolkata`
- Units: Celsius, percentage, millimetres, and km/h.

The live Forecast API data was retrieved through the production `fetch_live_weather()` ingestion function. The Archive API supplied the corresponding daily reference values.

### 22.3 Data Completeness Findings

Although the Forecast API returned 2,208 hourly timestamps per location, the first part of the requested period contained unavailable hourly measurements.

The missing-data pattern was consistent across all 15 locations:

- 2026-08-29 to 2026-09-26: all 24 hourly measurements were missing for each variable on each day.
- 2026-09-27: 17 of 24 hourly measurements were available; 7 were missing.
- 2026-09-28 to 2026-11-28: all 24 hourly measurements were available for every variable.

This resulted in 703 missing hourly values per variable out of 2,208 requested hourly records.

The ingestion pipeline retained only complete daily records. It did not replace unavailable measurements with zero or interpolate missing observations.

Consequently, the actual comparison period was:

- First paired date: 2026-09-28
- Last paired date: 2026-11-28
- Complete paired days per location: 62
- Successfully audited locations: 15
- Total paired location-days: 930

Therefore, this experiment represents a 62-day paired comparison within a requested 92-day audit window.

### 22.4 Overall Compatibility Results

The following metrics were calculated across all 930 paired location-days.

| Variable | Exact Match (%) | MAE | RMSE | Bias | Correlation |
|---|---:|---:|---:|---:|---:|
| Precipitation (mm) | 97.2043 | 0.033226 | 0.282595 | -0.007204 | 0.999812 |
| Temperature (°C) | 4.1935 | 0.062796 | 0.177185 | 0.046039 | 0.994952 |
| Relative Humidity (percentage points) | 4.0860 | 0.464382 | 1.315186 | -0.060708 | 0.993001 |
| Wind Speed (km/h) | 95.2688 | 0.146667 | 0.916574 | 0.038065 | 0.986111 |

### 22.5 Location-Level Observations

All 15 locations completed the audit successfully, with 62 paired daily records per location.

The location-level results demonstrate that compatibility varies geographically.

Notable observations include:

- Precipitation agreement was particularly strong across most locations, although Anantapur and Tirupati showed comparatively larger errors.
- Temperature correlations remained high across all locations, ranging from approximately 0.977 to 0.999.
- Humidity differences were generally small in absolute terms, but location-level errors varied.
- Wind-speed compatibility was less uniform. Tirupati had a correlation of approximately 0.792, while Nellore had approximately 0.937.
- Anantapur showed comparatively larger errors across multiple variables.

The complete location-level metrics are preserved in `compatibility_15_location_summary.csv`.

### 22.6 Interpretation

The results indicate strong numerical compatibility between the live Forecast API's hourly-to-daily aggregation and the Archive API's daily values for the observed paired period.

Precipitation and wind speed showed high exact-match percentages. Temperature and relative humidity had much lower exact-match percentages despite high correlations and relatively small MAE values. This indicates that the values frequently differed numerically while retaining similar day-to-day patterns.

The differences may reflect source processing, model updates, temporal aggregation, or other data-source characteristics. This experiment does not establish a definitive cause.

The location-level results also show why pooled metrics should not be treated as proof of uniform compatibility across every geographic location.

### 22.7 Limitations

1. The actual paired comparison covered 62 days, not the full requested 92 days.
2. The experiment covered only 15 approximate geographic sampling locations.
3. The comparison period was relatively short and does not establish year-round compatibility.
4. Archive API values are a reference data source, not independent ground-truth station observations.
5. High correlation does not imply exact numerical agreement.
6. Source compatibility does not establish forecast accuracy or rainfall-risk prediction skill.
7. This experiment does not validate operational warnings or real-world hazard detection.

### 22.8 Generated Reports

The audit generated three CSV reports:

- `ml/reports/compatibility_15_location_daily.csv`
- `ml/reports/compatibility_15_location_summary.csv`
- `ml/reports/compatibility_15_location_overall.csv`

These preserve daily paired observations, location-level metrics, and pooled metrics respectively.

### 22.9 Final Research Position

The multi-location compatibility audit successfully validated the technical integration of the production live-weather ingestion pipeline with the selected Archive API reference data over 930 paired location-days.

The findings support using the live ingestion pipeline as a technically compatible source of recent daily weather features for further TerraWatch development, subject to completeness checks and continued monitoring.

This result is limited to source compatibility. It must not be interpreted as evidence that live forecasts are accurate, that the ML model has improved, or that TerraWatch is ready to issue operational weather warnings.

---


## 23. Multi-Location Live Weather Ingestion and Production ML Inference — 15 Locations

### Objective

Validate the complete TerraWatch live prediction pipeline across all 15 geographical sampling locations in Andhra Pradesh.

The experiment integrates live weather ingestion, daily aggregation, feature engineering, production model loading, and next-day rainfall-risk inference.

### Data Source

- Weather provider: Open-Meteo Forecast API
- Weather variables: precipitation, temperature, relative humidity, and wind speed
- Timezone: Asia/Kolkata
- Locations: 15 geographical sampling points
- Prediction issue date: 2026-11-29
- Live weather history requested: 32 days
- Feature count: 17 per location

### Pipeline

For each location, the experiment performed:

1. Retrieved recent hourly weather data from the Forecast API.
2. Aggregated hourly observations into complete daily records.
3. Generated the 17 model features using the existing live feature builder.
4. Loaded the saved calibrated Logistic Regression production model.
5. Generated a next-day heavy-rainfall risk score.

The prediction target was next-day precipitation greater than or equal to 64.5 mm.

### Results

| Metric | Result |
|---|---:|
| Total locations | 15 |
| Successful predictions | 15 |
| Failed predictions | 0 |
| Successful inference rate | 100% |
| Features per location | 17 |
| Unique locations in report | 15 |

### Location-Wise Experimental Risk Scores

| Location | Risk Score |
|---|---:|
| Amaravati | 0.8820% |
| Visakhapatnam | 1.3926% |
| Kurnool | 0.4151% |
| Srikakulam | 0.6582% |
| Vizianagaram | 0.9190% |
| Kakinada | 1.3258% |
| Rajamahendravaram | 1.3113% |
| Eluru | 1.1457% |
| Machilipatnam | 1.4989% |
| Guntur | 0.8791% |
| Ongole | 1.0289% |
| Nellore | 2.0268% |
| Tirupati | 1.5316% |
| Kadapa | 0.7928% |
| Anantapur | 0.5223% |

### Output and Validation

The prediction results were saved to:

`ml/reports/live_predictions_15_locations.csv`

Automated CSV validation confirmed:

- Exactly 15 records.
- Exactly 15 unique locations.
- All 15 predictions completed successfully.
- No failed predictions.
- Exactly 17 features recorded for every location.
- No missing risk scores.

### Interpretation and Limitations

The experiment demonstrates successful technical integration of the live weather ingestion, feature engineering, and production inference components across all 15 sampling locations.

The generated scores are experimental model outputs. They must not be interpreted as verified real-world probabilities, official weather forecasts, or operational rainfall warnings.

Successful inference does not establish predictive accuracy. Further temporal evaluation, observed-outcome comparison, and calibration assessment are necessary before operational use.

The locations represent geographical sampling points and do not establish district-wide weather conditions.

---

## 24. Live Weather to FastAPI Production Inference Integration

### Objective

Validate the integration between TerraWatch's live weather ingestion pipeline and its FastAPI prediction backend using actual weather data.

### Test Configuration

- Location: Amaravati
- Coordinates: 16.5131, 80.5160
- Issue date: 2026-11-29
- Weather provider: Open-Meteo Forecast API
- Complete daily weather records: 32
- Model features: 17
- API endpoint: POST /api/v1/rainfall/predict
- Model: Calibrated Logistic Regression

### Integration Workflow

1. Retrieved recent hourly weather data from Open-Meteo.
2. Aggregated hourly observations into complete daily records.
3. Generated the 17 required model features using the live feature builder.
4. Serialized the generated feature dictionary as a JSON request.
5. Submitted the request to the FastAPI rainfall prediction endpoint.
6. Executed production model inference through the backend.
7. Validated the HTTP response and required response fields.

### API Response

| Field | Result |
|---|---|
| HTTP status | 200 |
| Model | Calibrated Logistic Regression |
| Prediction target | Next-day precipitation >= 64.5 mm |
| Risk score | 0.0088202451 |
| Risk score percentage | 0.882% |
| Alert decision | None |

### Validation Results

| Component | Result |
|---|---|
| Live weather ingestion | SUCCESS |
| Daily aggregation | SUCCESS |
| Feature generation | SUCCESS |
| Feature count validation | SUCCESS |
| FastAPI HTTP request | SUCCESS |
| Production inference through API | SUCCESS |
| API response validation | SUCCESS |

All six expected response fields were present:

- model
- prediction_target
- risk_score
- risk_score_percentage
- alert_decision
- message

The API-generated risk score matched the direct Python inference result to the displayed precision.

### Interpretation and Limitations

This experiment validates the technical integration of live weather ingestion, feature engineering, HTTP communication, and production ML inference for one sampling location.

It does not establish predictive accuracy, operational reliability across all locations through the API, or suitability for issuing public weather warnings.

The returned score remains an experimental model output rather than a verified real-world probability or official warning. No operational alert threshold is configured.

---

## 25. Historical Evaluation and Reliability Analysis of the Saved Production Model

### Objective

Evaluate the exact saved TerraWatch production model on the previously designated historical evaluation period, 2024-01-01 to 2025-12-31.

Unlike the separate leave-one-location-out experiment, this evaluation loads the saved production artifact directly without retraining or modifying it.

The analysis examines point-level and daily-level predictive performance, retrospective prevalence baselines, probability calibration, high-risk false positives, and alert-budget performance.

### Evaluation Configuration

| Parameter | Value |
|---|---|
| Model artifact | `ml/models/terrawatch_rainfall_risk.joblib` |
| Model | Calibrated Logistic Regression |
| Calibration method | Sigmoid |
| Model features | 17 |
| Training period | 2015-02-01 to 2021-12-31 |
| Calibration period | 2022-01-01 to 2023-12-31 |
| Evaluation period | 2024-01-01 to 2025-12-31 |
| Evaluation locations | 15 |
| Point-level records | 10,965 |
| Daily evaluation records | 731 |
| Point-level positive observations | 38 |
| Positive event days | 18 |
| Target | Next-day precipitation >= 64.5 mm |

The saved model's feature order was verified against the evaluation dataset. No missing values were found in the 17 required features.

The evaluation script generated predictions using the existing saved artifact. No model retraining or model-file modification was performed.

### Point-Level Predictive Performance

| Metric | Production Model | Retrospective Prevalence Baseline |
|---|---:|---:|
| Records | 10,965 | 10,965 |
| Positive observations | 38 | 38 |
| Prevalence | 0.3466% | 0.3466% |
| Average precision | 0.009444 | 0.003466 |
| ROC-AUC | 0.787138 | 0.500000 |
| Brier score | 0.003608 | 0.003454 |
| Mean predicted probability | 0.2542% | 0.3466% |

The production model achieved substantially higher average precision and ROC-AUC than the constant-prevalence reference.

However, its Brier score was slightly worse than the reference. Its mean predicted probability was also lower than the observed positive prevalence.

These results indicate useful ranking information but do not establish reliable probability calibration.

### Daily-Level Predictive Performance

Daily predictions were evaluated by aggregating location-level risk scores into a daily maximum risk score and comparing them against the daily event indicator.

| Metric | Production Model | Retrospective Prevalence Baseline |
|---|---:|---:|
| Records | 731 | 731 |
| Positive event days | 18 | 18 |
| Event prevalence | 2.4624% | 2.4624% |
| Average precision | 0.071964 | 0.024624 |
| ROC-AUC | 0.782531 | 0.500000 |
| Brier score | 0.025851 | 0.024017 |
| Mean predicted probability | 0.7828% | 2.4624% |

The daily-level model also achieved better ranking metrics than the retrospective constant-prevalence reference.

However, the daily Brier score was worse, and the average predicted daily risk was substantially below the observed event-day prevalence.

The retrospective prevalence baselines use the observed evaluation-set prevalence and are reference comparisons, not deployable forecasting models.

### Probability Calibration Analysis

A five-bin quantile analysis was conducted using the saved production predictions.

#### Point-Level Calibration

| Quantile group | Records | Positive observations | Mean predicted probability | Observed event rate |
|---|---:|---:|---:|---:|
| 0 | 2,193 | 0 | 0.000111 | 0.000000 |
| 1 | 2,193 | 1 | 0.000487 | 0.000456 |
| 2 | 2,193 | 3 | 0.001193 | 0.001368 |
| 3 | 2,193 | 13 | 0.002503 | 0.005928 |
| 4 | 2,193 | 21 | 0.008418 | 0.009576 |

Point-level expected calibration error (ECE): **0.00098001**.

#### Daily-Level Calibration

| Quantile group | Records | Event days | Mean predicted probability | Observed event rate |
|---|---:|---:|---:|---:|
| 0 | 147 | 0 | 0.000348 | 0.000000 |
| 1 | 146 | 0 | 0.001379 | 0.000000 |
| 2 | 146 | 2 | 0.003300 | 0.013699 |
| 3 | 146 | 8 | 0.005762 | 0.054795 |
| 4 | 146 | 8 | 0.028402 | 0.054795 |

Daily-level expected calibration error (ECE): **0.01748678**.

The upper daily prediction groups show observed event rates higher than their mean predicted probabilities.

The calibration analysis is descriptive. ECE depends on the selected binning method, and the relatively small number of positive observations and event days limits the strength of calibration conclusions.

### High-Risk False-Positive Investigation

The 15 highest-risk point-level predictions were inspected.

All 15 were negative for the next-day heavy-rainfall target.

The highest predicted risks included:

| Date | Location | Predicted risk |
|---|---|---:|
| 2025-10-30 | Ongole | 76.6974% |
| 2024-09-02 | Eluru | 72.4287% |
| 2025-10-30 | Nellore | 56.5395% |
| 2025-10-04 | Srikakulam | 33.5128% |
| 2024-09-02 | Machilipatnam | 24.2516% |

The high-risk cases were associated with unusually large antecedent rainfall measurements.

For example:

- Ongole on 2025-10-30 had 164 mm of previous-day rainfall and 286 mm of rainfall over the previous seven days.
- Eluru on 2024-09-02 had 260.4 mm of previous-day rainfall and 319 mm over the previous seven days.
- Nellore on 2025-10-30 had 150.3 mm of previous-day rainfall and 303.3 mm over the previous seven days.

A comparison of these 15 observations against the training-period feature ranges found that none exceeded the corresponding training maximum for any of the 17 features.

However, several antecedent rainfall and wind measurements exceeded their respective training-period 99th percentiles.

This suggests that the model assigned high risks under rare but in-range wet-weather conditions. These cases are false positives for the defined next-day target; they do not, by themselves, establish that the model is defective.

### Ranking of Actual Positive Observations

The evaluation set contained 38 positive point-level observations.

The highest-ranked positive observation was Kakinada on 2024-08-31, with a predicted risk of 1.8847%.

The distribution of predicted probabilities among positive observations was:

| Statistic | Predicted risk |
|---|---:|
| Minimum | 0.0534% |
| 25th percentile | 0.2472% |
| Median | 0.3672% |
| 75th percentile | 0.5078% |
| 90th percentile | 0.8900% |
| Maximum | 1.8847% |

Only 3 of the 38 positive observations received a predicted risk of at least 1%.

This indicates that the model frequently assigns low probabilities to observations that meet the target.

### Point-Level Alert-Budget Analysis

The highest-risk point-level observations were selected under retrospective alert budgets.

| Alert budget | Alerts | True positives | False positives | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| 1% | 109 | 1 | 108 | 0.9174% | 2.6316% |
| 2% | 219 | 3 | 216 | 1.3699% | 7.8947% |
| 5% | 548 | 5 | 543 | 0.9124% | 13.1579% |
| 10% | 1,096 | 9 | 1,087 | 0.8212% | 23.6842% |

Even when selecting the highest-risk 10% of point-level observations, the model captured only 9 of 38 positive observations.

The results demonstrate that improved ranking metrics do not automatically translate into an efficient point-level alert system.

### Daily-Level Alert-Budget Analysis

The same retrospective analysis was performed on daily maximum risk scores.

| Alert budget | Alerts | Event days captured | Non-event days | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| 1% | 7 | 0 | 7 | 0.0000% | 0.0000% |
| 2% | 14 | 2 | 12 | 14.2857% | 11.1111% |
| 5% | 36 | 3 | 33 | 8.3333% | 16.6667% |
| 10% | 73 | 3 | 70 | 4.1096% | 16.6667% |

At a 2% daily alert budget, the model captured 2 of 18 event days.

Increasing the budget to 5% or 10% captured only one additional event day.

The results indicate limited event capture under the tested alert budgets.

These are retrospective ranking analyses, not operational threshold selection experiments.

### Overall Interpretation

The evaluation of the exact saved production artifact establishes the following:

1. The model provides ranking information above the retrospective constant-prevalence reference at both point and daily levels.
2. The ROC-AUC values indicate discrimination above random ranking, although the small number of positive observations limits certainty.
3. The Brier scores are worse than the retrospective prevalence references at both evaluation levels.
4. Mean predicted probabilities are lower than observed prevalence.
5. Several high-risk predictions are false positives associated with rare, high antecedent rainfall conditions.
6. Point-level and daily-level alert-budget analyses reveal limited event capture and substantial false-alarm burdens.

### Limitations

- The evaluation contains only 38 positive point-level observations and 18 positive event days.
- The retrospective prevalence baseline uses evaluation-set prevalence and is not a deployable baseline.
- Five-bin ECE is sensitive to binning and should not be treated as definitive proof of calibration.
- The high-risk false-positive investigation examines only the 15 highest-risk point predictions.
- Alert-budget results are retrospective and must not be interpreted as a validated operational warning policy.
- The evaluation does not establish performance for every possible location or future weather regime.
- Daily maximum aggregation and point-level evaluation measure different prediction tasks and should not be conflated.
- No operational alert threshold is configured.

### Conclusion

The saved TerraWatch production model demonstrates measurable ranking ability on the 2024–2025 historical evaluation period.

However, its probability calibration, false-positive burden, and event capture remain insufficiently established for operational rainfall warnings.

The model should therefore remain an experimental prediction component. Further validation on independent future observations, improved calibration assessment, and carefully designed event-level evaluation are necessary before operational deployment.

No model retraining, production artifact modification, or operational alert-threshold configuration was performed during this evaluation.
