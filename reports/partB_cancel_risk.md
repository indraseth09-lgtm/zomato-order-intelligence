# Part B — Cancellation Risk Classification

## Training class distribution

- Never cancelled (0): 8942
- Cancelled (1): 626
- Cancellation rate: 6.5426%

## Test class distribution

- Never cancelled (0): 2235
- Cancelled (1): 157
- Cancellation rate: 6.5635%

## Baselines

- Never-cancelled dummy accuracy (training majority class): 0.9346
- No-skill PR-AUC (training positive rate): 0.0654

Accuracy is misleading under class imbalance because a model that predicts every order as non-cancelled can achieve high accuracy while detecting no cancellations. ROC-AUC measures ranking across both classes and can appear strong when the negative class dominates. PR-AUC focuses on precision and recall for the minority cancellation class and is therefore the primary model-selection metric.

## Leakage demonstration

A deliberately leaked Logistic Regression model was fitted using `refund_issued` and `delivery_time_min`. Its test ROC-AUC is reported only to demonstrate leakage; it is not eligible for model selection.

- Leaked-feature test ROC-AUC: 0.997499

Both variables are unavailable at order confirmation. `refund_issued` is a post-outcome field and is strongly associated with cancellation in this synthetic dataset. `delivery_time_min` is also a post-outcome measurement. Both are excluded from all subsequent cancellation models.

The model also excludes `prep_time_min` and `rider_load`, because these are not available at order confirmation. Restaurant-level `avg_prep_min` remains eligible as a historical attribute.

## Decision Tree analysis

### Unpruned Decision Tree

- Training PR-AUC: 1.000000
- Test PR-AUC: 0.072952
- Train-test PR-AUC gap: 0.927048

- Library root Gini impurity: 0.1222916096
- Manually calculated root Gini: 0.1222916096

### Pruned Decision Tree

- Training PR-AUC: 0.195431
- Test PR-AUC: 0.185022
- Train-test PR-AUC gap: 0.010409

Pruned tree rules:

```text
|--- numeric__distance_km <= 8.27
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 1073.50
|   |   |   |--- numeric__distance_km <= 4.88
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_km >  4.88
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  1073.50
|   |   |   |--- categorical__weather_heavy_rain <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__weather_heavy_rain >  0.50
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__order_value_inr <= 1150.00
|   |   |   |--- numeric__order_value_inr <= 755.50
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  755.50
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  1150.00
|   |   |   |--- numeric__distance_km <= 6.10
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_km >  6.10
|   |   |   |   |--- class: 0
|--- numeric__distance_km >  8.27
|   |--- categorical__weather_heavy_rain <= 0.50
|   |   |--- numeric__order_value_inr <= 614.00
|   |   |   |--- numeric__hour_cos <= -0.98
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__hour_cos >  -0.98
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  614.00
|   |   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |   |--- class: 0
|   |--- categorical__weather_heavy_rain >  0.50
|   |   |--- numeric__rating <= 4.05
|   |   |   |--- class: 0
|   |   |--- numeric__rating >  4.05
|   |   |   |--- class: 1

```

## Logistic Regression test evaluation

### Default Logistic Regression

- Confusion matrix: TN=2232, FP=3, FN=151, TP=6
- Precision: 0.666667
- Recall: 0.038217
- F1: 0.072289
- ROC-AUC: 0.762536
- PR-AUC: 0.255288

### Class-Weighted Logistic Regression

- Confusion matrix: TN=1606, FP=629, FN=46, TP=111
- Precision: 0.150000
- Recall: 0.707006
- F1: 0.247492
- ROC-AUC: 0.764440
- PR-AUC: 0.252304

### Five test-order predictions

|   order_id |   actual_cancelled |   predicted_cancelled |   cancellation_probability |
|-----------:|-------------------:|----------------------:|---------------------------:|
|     100376 |                  0 |                     0 |                  0.035305  |
|     105045 |                  0 |                     0 |                  0.0374001 |
|     105272 |                  0 |                     0 |                  0.0216001 |
|     104708 |                  0 |                     0 |                  0.0207522 |
|     101619 |                  1 |                     0 |                  0.140244  |

## Five-model stratified cross-validation comparison

| model                        |   mean_precision |   mean_recall |   mean_f1 |   mean_pr_auc |   std_pr_auc |   mean_roc_auc |
|:-----------------------------|-----------------:|--------------:|----------:|--------------:|-------------:|---------------:|
| Logistic Regression          |         0.363333 |      0.019175 |  0.036280 |      0.207833 |     0.027122 |       0.738918 |
| Weighted Logistic Regression |         0.136275 |      0.642159 |  0.224753 |      0.199571 |     0.024647 |       0.738078 |
| Logistic Regression + SMOTE  |         0.133837 |      0.624597 |  0.220386 |      0.198707 |     0.023742 |       0.734955 |
| XGBoost                      |         0.167683 |      0.495200 |  0.250402 |      0.186192 |     0.020526 |       0.730340 |
| Weighted Random Forest       |         0.302273 |      0.062324 |  0.102950 |      0.181805 |     0.013332 |       0.721547 |

Selected model by mean CV PR-AUC: **Logistic Regression**

Top-model PR-AUC difference: 0.008262. Top-model fold PR-AUC standard deviation: 0.027122.
The leading approaches are within one standard deviation of the leading model's fold PR-AUC; this is a near-tie.

## Decision Tree comparison

| model                  |   train_pr_auc |   test_pr_auc |   train_test_gap |
|:-----------------------|---------------:|--------------:|-----------------:|
| Unpruned Decision Tree |       1.000000 |      0.072952 |         0.927048 |
| Pruned Decision Tree   |       0.195431 |      0.185022 |         0.010409 |

## Operating threshold optimisation

- Selected threshold from OOF training probabilities: 0.11
- Minimum OOF cost per 1,000 orders: INR 6178.41

|                        |          tn |         fp |         fn |        tp |   precision |   recall |       f1 |   threshold |   cost_per_1000 |   pr_auc |   roc_auc |
|:-----------------------|------------:|-----------:|-----------:|----------:|------------:|---------:|---------:|------------:|----------------:|---------:|----------:|
| Default threshold 0.50 | 2232.000000 |   3.000000 | 151.000000 |  6.000000 |    0.666667 | 0.038217 | 0.072289 |    0.500000 |     7594.063545 | 0.255288 |  0.762536 |
| Optimised threshold    | 1933.000000 | 302.000000 |  77.000000 | 80.000000 |    0.209424 | 0.509554 | 0.296846 |    0.110000 |     5756.688963 | 0.255288 |  0.762536 |

## SHAP explainability (XGBoost)

- Maximum raw-margin additivity error: 0.0000040531

### Global top five features

| feature                       |   mean_abs_shap |
|:------------------------------|----------------:|
| numeric__distance_km          |        0.505020 |
| numeric__order_value_inr      |        0.484966 |
| categorical__payment_mode_cod |        0.407595 |
| numeric__promo_used           |        0.272118 |
| numeric__avg_prep_min         |        0.165168 |

### Three test-order explanations

#### Highest risk

- Order ID: 106784
- Actual cancellation: 1
- Predicted cancellation probability: 0.954814
- SHAP base value (raw margin): 0.190485
- Reconstructed raw output: 3.050723
- Top feature contributions:
  - `numeric__distance_km`: +0.919113
  - `categorical__payment_mode_cod`: +0.690737
  - `numeric__order_value_inr`: +0.314526

Operational interpretation: Review the order's strongest risk drivers before dispatch; a positive SHAP contribution raises the model's cancellation-risk score, while a negative contribution lowers it.

#### Near-median risk

- Order ID: 104946
- Actual cancellation: 0
- Predicted cancellation probability: 0.237634
- SHAP base value (raw margin): 0.190485
- Reconstructed raw output: -1.165695
- Top feature contributions:
  - `categorical__payment_mode_cod`: -0.396502
  - `numeric__order_value_inr`: -0.343694
  - `numeric__distance_km`: -0.328962

Operational interpretation: Review the order's strongest risk drivers before dispatch; a positive SHAP contribution raises the model's cancellation-risk score, while a negative contribution lowers it.

#### Lowest risk

- Order ID: 100533
- Actual cancellation: 0
- Predicted cancellation probability: 0.005753
- SHAP base value (raw margin): 0.190485
- Reconstructed raw output: -5.152270
- Top feature contributions:
  - `numeric__order_value_inr`: -2.148233
  - `numeric__distance_km`: -1.064100
  - `numeric__rating`: -0.896237

Operational interpretation: Review the order's strongest risk drivers before dispatch; a positive SHAP contribution raises the model's cancellation-risk score, while a negative contribution lowers it.

## Saved model artifact

- Model: `models\cancel_pipeline.joblib`
- Size: 0.0145 MB
- SHA-256: `3836860cf091c71802c3ab97685539fcac2b895cba92d22aba5e03b700284802`
- Threshold file: `models\cancel_threshold.json`
