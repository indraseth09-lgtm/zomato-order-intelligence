# Architecture Decisions and Risk Register

## 1. Decision records

### ADR-001 — Enforce prediction-time feature availability

**Status:** Accepted

**Context**

The ETA and cancellation-risk models are intended to make predictions at order confirmation. Some fields in the generated dataset are only known after the order has progressed or reached an outcome. Using those fields would introduce target leakage and produce misleading evaluation results.

**Decision**

Use only features available at order confirmation. Exclude `order_id` and `customer_id` as identifiers, and exclude `prep_time_min`, `rider_load`, `cancelled`, and `refund_issued` from the applicable prediction pipelines. For ETA, `delivery_time_min` is the target and must never be an input. For cancellation risk, exclude both `delivery_time_min` and `refund_issued`.

Use training-only fitted transformations for restaurant frequency encoding and preprocessing.

**Consequences**

- Predictions reflect the intended prediction point.
- Training and inference use consistent feature construction.
- Some potentially predictive post-order information is deliberately unavailable to the models.
- Feature availability must be reviewed whenever the input schema changes.

### ADR-002 — Select the cancellation operating threshold using business costs

**Status:** Accepted

**Context**

Cancellation is a minority class, representing approximately 6.54% of training orders. The default 0.50 threshold produced very low recall. False negatives and false positives have different assumed operational costs.

**Decision**

Select threshold `0.11` using five-fold out-of-fold training probabilities and the specified cost assumptions:

- False negative: ₹120.
- False positive: ₹15.

The minimum out-of-fold cost was ₹6,178.41 per 1,000 orders. The threshold is saved in `models/cancel_threshold.json` and used by the API.

**Consequences**

- The selected operating point improves cancellation detection compared with the default threshold.
- Test recall is 50.96%, with precision of 20.94%.
- More orders are flagged, including false positives; operational review capacity is therefore important.
- The threshold must be reconsidered if business costs or operating conditions change. Test-set results must not be used to tune it.

### ADR-003 — Exclude direct identifiers from prediction logs

**Status:** Accepted

**Context**

Operational monitoring requires prediction counts, errors, latency, model versions, and prediction outputs. Recording customer, user, order, or ticket identifiers is not necessary for these monitoring objectives.

**Decision**

Prediction logs contain operational fields such as timestamp, endpoint, model version, prediction, confidence, latency, and error status. Do not log request bodies or direct customer, user, order, or ticket identifiers.

**Consequences**

- Routine monitoring can be performed without storing unnecessary linkable identifiers.
- Logs have lower privacy exposure.
- Investigating an individual prediction cannot rely on a customer or order identifier in the monitoring log.
- Any future requirement for record-level traceability must undergo a separate privacy and access-control review.


### ADR-004 — Keep cancellation interventions subject to human oversight

**Status:** Accepted

**Context**

The cancellation model has imperfect precision and recall. City-level fairness metrics show variation: the selection ratio is 0.5934 and the equal-opportunity difference is 0.3260. The model's predictions therefore require human interpretation rather than fully automated consequential intervention.

The test-set evaluation also shows different observed cancellation rates across risk bands:

| Risk band | Probability range | Test orders | Share of test orders | Observed cancellation rate |
|---|---|---:|---:|---:|
| Low | Below 0.11 | 2,010 | 84.03% | 3.83% |
| Medium | 0.11 to below 0.20 | 254 | 10.62% | 15.75% |
| High | 0.20 or above | 128 | 5.35% | 31.25% |

The medium and high bands contained 80 of 157 actual test cancellations (50.96%). The high band contained 40 (25.48%).

**Decision**

Treat cancellation-risk predictions as decision-support signals and apply the following proportionate response policy:

- **Low risk (below 0.11):** No proactive intervention; retain normal monitoring.
- **Medium risk (0.11 to below 0.20):** Send a proactive order-confirmation message. Do not interrupt fulfilment.
- **High risk (0.20 or above):** Refer the order to human support for review and, where appropriate, customer contact.

The model's selected operating threshold remains 0.11, chosen using five-fold out-of-fold training probabilities and the documented false-negative and false-positive costs. The 0.20 boundary is an operational escalation boundary, not a separately optimised model threshold.

Do not automatically cancel orders, deny service, or impose penalties based solely on a model score. Human reviewers retain responsibility for consequential decisions.

**Consequences**

- The three bands provide a proportionate approach to support workload.
- On the test set, approximately 840 orders per 1,000 fall into low risk, 106 into medium risk, and 54 into high risk.
- Medium- and high-risk orders require additional support capacity.
- Risk scores are estimates, not proof that an order will be cancelled.
- Test-set results are for evaluation and workload estimation only; they must not be used to tune thresholds.
- City-level performance differences remain a monitoring priority. Do not introduce city-specific thresholds without documented investigation and evaluation.
- Reassess the policy if business costs, operating conditions, model performance, or support capacity change.


## 2. Risk register

| ID | Risk | Likelihood | Impact | Mitigation / control | Responsible role |
|---|---|---|---|---|---|
| R-01 | ETA error increases for long-distance or missing-distance orders | Medium | High | Monitor RMSE by distance segment; flag missing-distance predictions for operational caution | ML / Operations |
| R-02 | Cancellation false positives create unnecessary support workload | High | Medium | Monitor precision, alert share, and cost per 1,000 orders; review threshold against documented costs | ML / Operations |
| R-03 | Cancellation detection varies across cities | Medium | High | Monitor selection rate, TPR, FPR, and precision by city; investigate data and operational causes | Responsible AI / ML |
| R-04 | Data drift reduces model reliability | Medium | High | Run statistical drift checks; investigate significant PSI or KS changes and reassess model performance | ML Engineering |
| R-05 | Post-outcome or otherwise unavailable features enter a prediction pipeline | Low | High | Maintain the feature-availability boundary; test feature schemas and API/offline prediction parity | ML Engineering |
| R-06 | Prediction logs expose unnecessary personal or linkable information | Low | High | Exclude identifiers and request bodies; periodically review logged fields and access controls | Engineering / Privacy |
| R-07 | Support staff treat a model score as a definitive cancellation outcome | Medium | High | Provide clear model-card limitations; require human review for consequential actions | Operations |
| R-08 | Synthetic evaluation results are mistaken for evidence of real-world performance | Medium | High | Clearly label the project synthetic; require external validation before any real-world deployment | Project / Model Owner |

## 3. Review conditions

Review these decisions and risks when any of the following occurs:

- Input data schema or feature availability changes.
- Model or threshold is retrained or replaced.
- Monitoring detects material drift or performance deterioration.
- Support interventions or their assumed costs change.
- A privacy, security, or fairness concern is identified.

These records document the decisions and known risks for this synthetic capstone. They do not constitute approval for deployment in a real production environment.