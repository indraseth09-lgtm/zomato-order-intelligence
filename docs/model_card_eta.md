# Model Card — Delivery-Time Estimation (ETA)

## 1. Model overview

| Item | Description |
|---|---|
| Model name | ETA Lasso Regression |
| Version | `eta-v1` |
| Model type | Supervised regression |
| Target | `delivery_time_min` |
| Selected estimator | Lasso Regression |
| Hyperparameter | `alpha = 0.01` |
| Saved artifact | `models/eta_pipeline.joblib` |
| Primary metric | RMSE, in minutes |

The model estimates delivery time at order confirmation. It is intended to provide an operational estimate, not a guaranteed delivery time.

## 2. Intended use

**Appropriate uses**
- Displaying an estimated delivery time when an order is confirmed.
- Supporting delivery planning and operational monitoring.
- Identifying segments where ETA reliability requires improvement.

**Out-of-scope uses**
- Guaranteeing a delivery time.
- Making customer eligibility, pricing, or compensation decisions.
- Replacing operational judgement during unusual disruptions.

## 3. Training data and methodology

- Training dataset: `data/train.csv`.
- Training observations: 9,568.
- Held-out test observations: 2,392.
- ETA model-selection split: 7,654 fitting observations and 1,914 validation observations.
- Random state: 42.
- Final pipeline refitted on all 9,568 training observations.
- Test data was reserved for final evaluation.

Feature construction includes restaurant attributes, order-hour features, cyclical time features, restaurant frequency encoding, and a distance-weather interaction. Frequency encoding and preprocessing are fitted using training data only.

The model excludes identifiers and post-order information. In particular, actual preparation time, rider load, cancellation outcome, refund outcome, and delivery time are not model inputs.

## 4. Overall test performance

| Metric | Result |
|---|---:|
| RMSE | 6.1114 minutes |
| MAE | 4.6534 minutes |
| R² | 0.8283 |
| Residual mean | +0.0086 minutes |
| Residual standard deviation | 6.1127 minutes |
| Mean-baseline RMSE | 14.7496 minutes |
| RMSE reduction versus baseline | 58.57% |

The model substantially outperforms the training-mean baseline. Its near-zero residual mean indicates negligible overall bias on the test set.

## 5. Performance by segment

### City

| City | Test orders | RMSE (minutes) |
|---|---:|---:|
| Bengaluru | 518 | 5.8640 |
| Delhi | 450 | 5.9661 |
| Hyderabad | 426 | 5.8907 |
| Mumbai | 525 | 6.1015 |
| Pune | 473 | 6.6921 |

Pune has the highest city-level RMSE.

### Distance

| Distance segment | Test orders | RMSE (minutes) | Residual SD (minutes) |
|---|---:|---:|---:|
| Short (≤3 km) | 950 | 5.0725 | 5.0731 |
| Medium (>3 to 8 km) | 1,132 | 5.6360 | 5.6293 |
| Long (>8 km) | 219 | 6.8918 | 6.8808 |
| Missing distance | 91 | 14.2720 | 14.2949 |

### Segment monitoring and mitigation

Missing-distance predictions have materially higher error (RMSE 14.27 minutes) than predictions with recorded distances. These predictions should be flagged for lower reliability and investigated for missing input data. Pune and long-distance orders should be monitored separately because their RMSE values are higher than the overall test RMSE.

Before recalibration or retraining, review the quality and representativeness of newly labelled delivery data for these segments. Any model change must be evaluated on validation data, with final performance assessed against the existing baseline on an untouched held-out test set. Do not interpret segment RMSE or residual standard deviation as calibrated prediction intervals.

Prediction error increases across the observed distance bands. Orders with missing distance have substantially higher error than orders with known distance.

## 6. Limitations

- Missing distance materially reduces prediction reliability.
- Long-distance orders have greater prediction error than shorter-distance orders.
- Pune has the highest city-level RMSE in this test evaluation.
- Aggregate metrics do not guarantee equivalent accuracy for every order.
- The evaluation uses a synthetic dataset and does not establish real-world production performance.
- Changes in restaurant operations, traffic, weather, or customer ordering patterns may reduce accuracy over time.

## 7. Ethical and responsible-use considerations

- ETA should be communicated as an estimate, not a promise.
- The model should not be used to penalise customers or delivery personnel for predicted delays.
- Operational teams should monitor error by city and distance segment.
- Missing or unreliable distance data should be treated as a reliability warning.
- Model performance should be re-evaluated after material changes in data or operations.

## 8. Monitoring and human oversight

Monitor overall RMSE and MAE, residual bias, and performance by city and distance band. Investigate deterioration in segments rather than relying only on the aggregate metric.

The prediction should support operational decisions while leaving exceptional delivery situations to human review.

## 9. Reproducibility

- Feature engineering: `src/features.py`
- Model implementation: `src/eta_model.py`
- Evaluation report: `reports/partB_eta_model.md`
- Saved model: `models/eta_pipeline.joblib`
- API endpoint: `POST /predict/eta`
- API model version: `eta-v1`
