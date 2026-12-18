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

| Risk band | Action | Expected orders per 1,000 orders | Cost implication |
|---|---|---:|---|
| Low risk: cancellation probability below 0.11 | No action; continue routine monitoring. | 840 | No incremental intervention cost. |
| Medium risk: cancellation probability from 0.11 to below 0.20 | Send a proactive order-confirmation message. | 106 | Messaging cost for 106 confirmation messages per 1,000 orders. |
| High risk: cancellation probability of 0.20 or higher | Initiate a human support call. | 54 | Support staffing cost for 54 calls per 1,000 orders. |

Cost calculation

The monetary intervention cost per 1,000 orders is:
\[
(106 \times C_m) + (54 \times C_c)
\]

Where:
- \(C_m\) = cost of sending one confirmation message.
- \(C_c\) = cost of one human support call.
The assignment does not specify monetary unit costs, so these remain variables rather than invented estimates.

Validation: 840 + 106 + 54 = 1,000 orders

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

## 2. Responsible AI — Data Privacy Inventory

### 2.1 Classification definitions

- **Direct identifier:** A field that directly identifies or links to a specific person, account, order, restaurant, or record.
- **Quasi-identifier:** A field that may contribute to identifying an individual or entity when combined with other information.
- **Non-identifying:** A field that does not directly identify an individual or reasonably enable identification on its own in this synthetic dataset.

### 2.2 `orders.csv`

| Column | Classification | Decision and rationale |
|---|---|---|
| `order_id` | Direct identifier | Exclude from model features and prediction logs; uniquely identifies an order. |
| `customer_id` | Direct identifier | Exclude from model features and prediction logs; links orders to customers. |
| `restaurant_id` | Direct identifier | Treat as an entity identifier; permit only approved restaurant-level joins and feature engineering. |
| `order_ts` | Quasi-identifier | Retain where needed for time-based features; exact timestamps can contribute to linkage. |
| `city` | Quasi-identifier | Retain for approved analysis and fairness evaluation; location can contribute to identification when combined with other fields. |
| `items` | Non-identifying | Retain for approved modelling if required; represents an order attribute rather than a personal identifier. |
| `order_value_inr` | Quasi-identifier | Retain where required; unusual transaction amounts may contribute to linkage. |
| `distance_km` | Quasi-identifier | Retain for modelling; may contribute to identification when combined with location information. |
| `prep_time_min` | Non-identifying | Exclude from prediction-time features because it is unavailable at order confirmation. |
| `rider_load` | Non-identifying | Exclude from prediction-time features because it is unavailable at order confirmation. |
| `weather` | Non-identifying | Retain as an approved prediction feature; describes environmental conditions. |
| `payment_mode` | Quasi-identifier | Retain only where justified; may contribute to linkage when combined with other attributes. |
| `promo_used` | Non-identifying | Retain as an approved prediction feature; indicates promotional usage. |
| `delivery_time_min` | Non-identifying | Use as the ETA target, never as an ETA input; unavailable at prediction time. |
| `cancelled` | Non-identifying | Use as the cancellation target, never as a prediction input. |
| `refund_issued` | Non-identifying | Exclude from prediction-time features; represents a post-outcome field. |

### 2.3 `customers.csv`

| Column | Classification | Decision and rationale |
|---|---|---|
| `customer_id` | Direct identifier | Exclude from model features and prediction logs; identifies a customer record. |
| `city` | Quasi-identifier | Retain only for justified analysis; location can contribute to linkage. |
| `monthly_orders` | Quasi-identifier | Retain only for justified analysis; unusual activity patterns may contribute to linkage. |
| `avg_order_value_inr` | Quasi-identifier | Retain only for justified analysis; transaction patterns may contribute to linkage. |
| `promo_share` | Quasi-identifier | Retain only for justified analysis; behavioural patterns may contribute to linkage. |
| `late_night_share` | Quasi-identifier | Retain only for justified analysis; behavioural patterns may contribute to linkage. |

### 2.4 `restaurants.csv`

| Column | Classification | Decision and rationale |
|---|---|---|
| `restaurant_id` | Direct identifier | Treat as an entity identifier; permit approved restaurant-level joins and frequency encoding, but exclude it as a direct model feature. |
| `cuisine` | Non-identifying | Retain for justified analysis; describes restaurant category. |
| `rating` | Non-identifying | Retain for justified analysis; represents an aggregate restaurant rating. |
| `avg_prep_min` | Non-identifying | Retain for approved analysis; describes average restaurant preparation time. |
| `price_tier` | Non-identifying | Retain for justified analysis; represents a broad price category. |

### 2.5 `interactions.csv`

| Column | Classification | Decision and rationale |
|---|---|---|
| `user_id` | Direct identifier | Exclude from model features and prediction logs; identifies an interaction user. Do not assume it is equivalent to `customer_id`. |
| `restaurant_id` | Direct identifier | Treat as an entity identifier; use only for approved joins or analysis. |
| `rating` | Non-identifying | Retain for justified analysis; represents an interaction rating. |

### 2.6 `tickets.csv`

| Column | Classification | Decision and rationale |
|---|---|---|
| `ticket_id` | Direct identifier | Exclude from model features and prediction logs; uniquely identifies a support ticket. |
| `text` | Direct identifier | Treat as potentially identifying free text because support messages may contain names, contact details, or other personal information. Restrict access and avoid copying request text into prediction logs. |
| `category` | Non-identifying | Retain for justified analysis; represents a support-ticket category. |

### 2.7 `anomaly_truth.csv`

| Column | Classification | Decision and rationale |
|---|---|---|
| `order_id` | Direct identifier | Use only to link anomaly ground truth to the relevant order during evaluation; exclude from model features and prediction logs. |

### 2.8 `help_center.json`

The file contains 18 synthetic help-centre records. Each record has two keys.

| Key | Classification | Decision and rationale |
|---|---|---|
| `doc_id` | Non-identifying | Identifies a synthetic help-centre document, not an individual. Used for document retrieval and source attribution. |
| `text` | Non-identifying | Contains synthetic support-policy content. It is not customer-submitted free text. |

### 2.9 `golden_set.json`

The file contains 16 synthetic evaluation records. Each record has two keys.

| Key | Classification | Decision and rationale |
|---|---|---|
| `question` | Non-identifying | Contains synthetic evaluation questions, not actual customer-submitted messages or personal records. |
| `expected_doc_id` | Non-identifying | References a synthetic help-centre document used to evaluate retrieval. |

**Inventory scope:** The assignment privacy inventory covers six CSV files containing 34 columns and these two JSON files containing four keys, for a total of 38 fields. The additional `oos_questions.json` file contains the keys `question` and `domain` and is used for out-of-scope support evaluation; it is outside this eight-file inventory.

### 2.10 Identifier handling and prediction-log policy

**Decision:** Do not store direct identifiers in prediction logs. Do not store request bodies or free-text support messages in operational prediction logs. Store only the operational fields required for monitoring, such as timestamp, endpoint, model version, prediction, confidence, latency, and error status.

- **Pseudonymisation:** Replacing identifying information with artificial identifiers so that re-identification remains possible using separately held information.
- **Anonymisation:** Irreversibly transforming or removing identifying information so that an individual can no longer reasonably be identified.

The project adopts identifier exclusion rather than pseudonymisation for routine prediction logs because individual-level linkage is not required for the defined monitoring objectives.

**Privacy limitations:** These classifications are based on the synthetic dataset schema and intended use. They do not establish that the same fields would be non-identifying in a real production environment. Free-text data must always be treated cautiously because its contents can vary.

## 3. Risk register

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

## 4. Review conditions

Review these decisions and risks when any of the following occurs:

- Input data schema or feature availability changes.
- Model or threshold is retrained or replaced.
- Monitoring detects material drift or performance deterioration.
- Support interventions or their assumed costs change.
- A privacy, security, or fairness concern is identified.

These records document the decisions and known risks for this synthetic capstone. They do not constitute approval for deployment in a real production environment.