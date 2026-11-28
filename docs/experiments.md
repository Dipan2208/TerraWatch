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