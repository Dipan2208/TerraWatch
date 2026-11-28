## Block Bootstrap Sensitivity Analysis

Conducted a temporal block-bootstrap sensitivity experiment
using block lengths of 3, 7, 14, and 30 days, with 2000
bootstrap replicates.

The experiment evaluated ranking uncertainty and paired
model differences while preserving temporal dependence.

Key findings:

- XGBoost consistently outperformed monthly climatology
  in daily-event ranking across the evaluated configurations.
- Weather-only Logistic Regression showed stronger
  point-level spatial generalisation than its geographic
  feature variants.
- Adding latitude and longitude did not demonstrate a
  consistent improvement for XGBoost.
- Geographic feature interactions did not establish
  a reliable improvement over weather-only features.

Limitations:

- Validation contained only 12 positive daily event dates.
- Bootstrap intervals remain wide for several comparisons.
- Daily maximum scores are ranking scores, not calibrated
  regional event probabilities.
- These results do not establish operational warning capability.