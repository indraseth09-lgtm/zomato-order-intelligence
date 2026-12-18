# Model Card — Cancellation-Risk Classification

## 1. Model overview

| Item | Description |
|---|---|
| Model name | Cancellation-Risk Logistic Regression |
| Version | `cancel-risk-v1` |
| Model type | Binary classification |
| Target | `cancelled` |
| Selected estimator | Logistic Regression |
| Decision threshold | 0.11 |
| Saved artifact | `models/cancel_pipeline.joblib` |
| Threshold configuration | `models/cancel_threshold.json` |
| Primary selection metric | PR-AUC |

The model estimates the probability that an order will be cancelled. The selected threshold converts that probability into a binary risk flag. A risk flag is a prompt for operational attention, not a determination that an order will be cancelled.

## 2. Intended use

**Appropriate uses**
- Identifying orders that may benefit from proactive support.
- Prioritising human review of potentially at-risk orders.
- Monitoring cancellation-risk patterns and model performance.

**Out-of-scope uses**
- Automatically cancelling orders.
- Refusing service or restricting customer accounts.
- Automatically issuing or denying refunds.
- Treating a predicted risk as proof of customer behaviour or intent.

## 3. Training data and methodology

- Training dataset: `data/train.csv`.
- Training observations: 9,568.
- Never-cancelled training orders: 8,942.
- Cancelled training orders: 626.
- Training cancellation prevalence: 6.5426%.
- Test observations: 2,392.
- Test cancellation prevalence: 6.5635%.
- Random state: 42.

The target is imbalanced. PR-AUC was therefore used as the primary model-selection metric rather than accuracy.

Five-fold stratified cross-validation compared five approaches. Logistic Regression achieved the highest mean PR-AUC of 0.207833, although its lead over weighted Logistic Regression was smaller than one standard deviation of the leading model's fold PR-AUC.

The final pipeline uses training-derived feature construction and preprocessing. Post-outcome fields, including `delivery_time_min` and `refund_issued`, are excluded. Actual preparation time and rider load are also excluded because they are unavailable at order confirmation.

## 4. Overall test performance

### Probability-ranking performance

| Metric | Result |
|---|---:|
| PR-AUC | 0.255288 |
| ROC-AUC | 0.762536 |
| Test cancellation prevalence | 6.5635% |
| No-skill PR-AUC reference | 0.0654 (training prevalence) |

The test PR-AUC is approximately 3.90 times the test cancellation prevalence. This indicates useful ranking performance, but does not imply that every high-scoring order will be cancelled.

### Classification at the selected threshold

The threshold of 0.11 was selected using five-fold out-of-fold training probabilities and the specified business cost function.

| Metric | Threshold 0.11 |
|---|---:|
| True negatives | 1,933 |
| False positives | 302 |
| False negatives | 77 |
| True positives | 80 |
| Precision | 0.209424 |
| Recall | 0.509554 |
| F1 | 0.296846 |
| Cost per 1,000 orders | ₹5,756.69 |

The cost function assigns ₹120 to a false negative and ₹15 to a false positive. The selected threshold achieved an out-of-fold training cost of ₹6,178.41 per 1,000 orders.

At the default threshold of 0.50, test cost was ₹7,594.06 per 1,000 orders and recall was 3.82%. The selected threshold increases recall and reduces the evaluated cost, at the expense of more false-positive alerts.

## 5. Performance and fairness by city

The following metrics were calculated on the test set at threshold 0.11.

| City | Orders | Actual cancellations | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.1583 | 0.3636 | 0.1443 | 0.1463 |
| Delhi | 450 | 25 | 0.1311 | 0.5600 | 0.1059 | 0.2373 |
| Hyderabad | 426 | 29 | 0.1338 | 0.5172 | 0.1058 | 0.2632 |
| Mumbai | 525 | 29 | 0.2210 | 0.6897 | 0.1935 | 0.1724 |
| Pune | 473 | 41 | 0.1438 | 0.4634 | 0.1134 | 0.2794 |

Fairness summary:

| Measure | Result |
|---|---:|
| Demographic parity difference | 0.0898 |
| Equal opportunity difference | 0.3260 |
| Selection ratio | 0.5934 |
| Selection ratio below 0.80 | Yes |

#### Mitigation and trade-offs

The observed city-level differences warrant investigation before operational deployment. The review should:

- Validate cancellation-label quality and sample sizes by city.
- Check whether differences reflect operational conditions, data quality, or model behaviour.
- Evaluate mitigation options on validation data, then assess final performance and fairness metrics on an untouched held-out test set.
- Compare any proposed threshold or model changes against recall, false-positive workload, and expected operating cost.

City-specific thresholds or other fairness interventions should not be introduced without documented evaluation. Reducing disparities may increase false positives, missed cancellations, or review workload; these trade-offs must be quantified before adopting a change.

The city-level true-positive-rate gap is 32.60 percentage points. The selection ratio is below the 0.80 screening threshold. These results warrant investigation; they do not by themselves establish discrimination or identify its cause.

There are only 25 to 41 actual cancellations in each city. City-level recall and precision estimates are therefore subject to sampling variability.

## 6. Limitations

- The cancellation event is rare, so precision is limited even when recall is materially improved.
- At the selected threshold, most flagged orders do not ultimately cancel.
- The model's city-level detection rates differ.
- The fairness analysis covers city only and does not establish fairness across every relevant population or operational subgroup.
- The selected threshold reflects the assumed false-negative and false-positive costs. Different business costs may produce a different operating point.
- The synthetic evaluation does not establish real-world production performance.
- Changes in ordering patterns, restaurant operations, or cancellation behaviour may cause model drift.

## 7. Explainability

The project includes SHAP analysis for an XGBoost comparison model. Its leading features were distance, order value, cash-on-delivery payment mode, promotion usage, and historical average preparation time.

These results are explanatory diagnostics for the XGBoost comparison model, not feature-attribution claims about the selected Logistic Regression model.

The selected model's output should be interpreted as a risk estimate, not a causal explanation of why a customer may cancel.

## 8. Ethical and responsible-use considerations

- A high-risk score must not trigger automatic cancellation or denial of service.
- Risk flags should support proportionate operational assistance.
- Human reviewers should be able to override model recommendations.
- City-level differences should be investigated for data-quality and operational causes.
- Do not introduce city-specific thresholds without a documented evaluation of fairness, performance, and business costs.
- Monitor false positives and false negatives, not just aggregate accuracy or ROC-AUC.

## 9. Monitoring and human oversight

Monitor PR-AUC, precision, recall, false-positive rate, false-negative rate, alert share, and cost per 1,000 orders. Review these measures overall and by city.

Use human review for consequential interventions. A risk prediction should never be treated as proof that a customer intends to cancel.

## 10. Reproducibility

- Model implementation: `src/cancel_model.py`
- Evaluation report: `reports/partB_cancel_risk.md`
- Saved model: `models/cancel_pipeline.joblib`
- Saved threshold: `models/cancel_threshold.json`
- API endpoint: `POST /predict/cancel-risk`
- API model version: `cancel-risk-v1`
