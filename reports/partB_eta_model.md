# Part B — ETA Regression Model

## 1. Business Objective and Evaluation Framework

The objective is to predict `delivery_time_min` at order confirmation. This is a supervised regression problem.

The primary evaluation metric is Root Mean Squared Error (RMSE), measured in minutes. RMSE penalises larger prediction errors more heavily than smaller errors. Mean Absolute Error (MAE) is also reported to communicate typical absolute prediction error, while R² measures the proportion of target variance explained by the model.

A baseline model predicts the mean delivery time calculated from the available training partition.

The modelling process uses the following separation:

- **Training data:** `data/train.csv` (9,568 rows).
- **Test data:** `data/test.csv` (2,392 rows).
- **ETA fitting partition:** 80% of the training data (7,654 rows).
- **ETA validation partition:** 20% of the training data (1,914 rows).
- **Random state:** 42.

The ETA validation split is created using `train_test_split(train_df, test_size=0.2, random_state=42)`, without stratification. The same split is reused for the model comparisons requiring a validation set.

Cross-validation and hyperparameter selection use training data only. The test set is reserved for final reporting after model selection and is not used to select features, models, hyperparameters or thresholds.

## 2. Feature Engineering and Preprocessing

Feature engineering is implemented in `src/features.py` through `build_features(df, freq_counts)`.

### 2.1 Feature construction

The feature-building process:

1. Joins restaurant attributes using `restaurant_id`, with a many-to-one relationship validation.
2. Extracts `order_hour` from `order_ts`.
3. Creates `is_peak_hour`, covering hours 19 through 21 inclusive.
4. Creates cyclical time features `hour_sin` and `hour_cos`.
5. Frequency-encodes `restaurant_id` using counts calculated from the applicable training partition.
6. Maps weather into a rain indicator, `is_rain`.
7. Creates `distance_rain_interaction` by multiplying distance by the rain indicator.
8. Creates `distance_band` using the following boundaries:
   - Short: distance ≤ 3 km.
   - Medium: distance > 3 km and ≤ 8 km.
   - Long: distance > 8 km.

Unseen restaurant IDs receive a frequency value of zero.

The frequency counts are calculated from training data only. During cross-validation, `FoldAwareFeatureBuilder` recalculates these counts separately within each training fold, preventing validation-fold information from entering feature construction.

### 2.2 Model features

The numeric feature set contains:

- `items`
- `order_value_inr`
- `distance_km`
- `promo_used`
- `is_value_outlier`
- `rating`
- `avg_prep_min`
- `price_tier`
- `order_hour`
- `is_peak_hour`
- `hour_sin`
- `hour_cos`
- `restaurant_frequency`
- `distance_rain_interaction`

The categorical feature set contains:

- `city`
- `weather`
- `payment_mode`
- `cuisine`
- `distance_band`

### 2.3 Preprocessing

Numeric features are median-imputed. Linear and KNN models additionally use standard scaling.

Categorical features are imputed using the most frequent category and one-hot encoded. Unknown categories are ignored during transformation.

For linear models, `OneHotEncoder(drop="first", handle_unknown="ignore")` is used to reduce dummy-variable rank deficiency. Tree models use one-hot encoding without dropping the first category.

Preprocessing is fitted on the applicable training partition, not on validation or test data.

Every saved ETA pipeline places the feature-building transformation before the fitted preprocessing and estimator steps. The training-derived restaurant frequency counts are carried with the pipeline.

## 3. Feature Availability and Leakage Register

The prediction point is order confirmation. A feature is retained only if it is available or can reasonably be derived at that point.

| Original field / attribute | Decision | Reason |
|---|---|---|
| `order_id` | Exclude | Identifier; no useful predictive information expected. |
| `customer_id` | Exclude | Customer identifier; excluded to avoid identifier-based memorisation. |
| `restaurant_id` | Transform | Used for training-only frequency encoding and restaurant attribute joins. |
| `order_ts` | Transform | Used to derive hour, peak-hour and cyclical time features. |
| `city` | Keep | Available at order confirmation. |
| `items` | Keep | Order quantity is known at confirmation. |
| `order_value_inr` | Keep | Order value is known at confirmation. |
| `distance_km` | Keep | Delivery distance is available for the order; missing values are imputed within the pipeline. |
| `prep_time_min` | Exclude | Actual preparation time is not known at order confirmation. |
| `rider_load` | Exclude | Rider assignment and workload may not yet be known at order confirmation. |
| `weather` | Keep | Weather category is treated as an available order-time feature; missing values are imputed. |
| `payment_mode` | Keep | Payment mode is known at order confirmation. |
| `promo_used` | Keep | Promotion usage is known at order confirmation. |
| `delivery_time_min` | Target | Outcome to be predicted; never used as an input feature. |
| `cancelled` | Exclude | Post-order outcome; not available as an ETA input. |
| `refund_issued` | Exclude | Post-order outcome; not available at order confirmation. |

Restaurant attributes joined from `restaurants.csv`:

| Attribute | Decision | Reason |
|---|---|---|
| `cuisine` | Keep | Restaurant attribute available before order fulfilment. |
| `rating` | Keep | Restaurant attribute available at order confirmation. |
| `avg_prep_min` | Keep | Historical restaurant-level average, not the actual preparation time for the current order. |
| `price_tier` | Keep | Static restaurant attribute. |

`is_value_outlier` is retained as an engineered indicator based on the training-data IQR fences established during the data preparation stage.

The leakage register defines the intended prediction-time feature availability. Any future serving implementation must use the same feature availability rules.

## 4. Baseline and Linear Regression

The baseline predicts the mean delivery time of the fitting partition.

Linear Regression is fitted using the engineered features and the linear preprocessing pipeline.

### Validation results

| Model | RMSE (min) | MAE (min) | R² |
|---|---:|---:|---:|
| Mean baseline | 14.3093 | 11.2874 | -0.0002 |
| Linear Regression | 6.0204 | 4.6005 | 0.82295 |

Linear Regression substantially improves on the baseline. The validation RMSE reduction is approximately 57.9%.

### Linear model coefficient interpretation

The encoded design matrix contains 30 features. Including the intercept, it has 31 columns.

| Diagnostic | Result |
|---|---:|
| Fitting observations | 7,654 |
| Encoded feature columns | 30 |
| Columns including intercept | 31 |
| Matrix rank | 31 |
| Expected full rank | 31 |

The design matrix is full rank, confirming that the fitted linear design has no exact linear dependency among its columns, including the intercept.

The three largest absolute Linear Regression coefficients are:

| Feature | Coefficient |
|---|---:|
| `categorical__weather_heavy_rain` | +14.225984 |
| `numeric__distance_km` | +11.436707 |
| `categorical__weather_rain` | +6.085730 |

Holding other encoded features constant:

- Heavy rain is associated with approximately 14.23 additional predicted minutes relative to the reference weather category.
- Each additional kilometre is associated with approximately 11.44 additional predicted minutes.
- Rain is associated with approximately 6.09 additional predicted minutes relative to the reference weather category.

Categorical coefficients represent differences relative to the dropped reference category. These are model associations, not causal effects.

## 5. K-Nearest Neighbours Regression

KNN regression was evaluated using a scaled feature pipeline.

The search tested every odd value of k from 3 to 31 using five-fold cross-validation. The folds were shuffled with random state 42. Feature frequency counts were recalculated within each training fold to avoid leakage.

### Cross-validation results

| k | Mean CV RMSE (min) | Standard deviation |
|---:|---:|---:|
| 3 | 8.624254 | 0.279140 |
| 5 | 8.156894 | 0.234852 |
| 7 | 8.012102 | 0.206836 |
| 9 | 7.927225 | 0.189384 |
| 11 | 7.892907 | 0.186950 |
| 13 | 7.876322 | 0.187623 |
| 15 | 7.869499 | 0.199945 |
| 17 | 7.865085 | 0.206193 |
| 19 | 7.869796 | 0.204800 |
| 21 | 7.880339 | 0.229647 |
| 23 | 7.900680 | 0.208010 |
| 25 | 7.915419 | 0.199862 |
| 27 | 7.931962 | 0.202108 |
| 29 | 7.948831 | 0.209642 |
| 31 | 7.967109 | 0.209287 |

The best configuration is **k = 17**, with mean five-fold CV RMSE of 7.865085 minutes and standard deviation of 0.206193 minutes.

KNN performs less effectively than the linear and regularized models on this dataset.

## 6. Regularization: Ridge, Lasso and ElasticNet

Ridge, Lasso and ElasticNet were evaluated using five-fold shuffled cross-validation with random state 42.

The alpha search grid contains nine logarithmically spaced values from 0.0001 to 10,000:

`0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000`

Frequency encoding was recalculated within each training fold.

### Best cross-validation results

| Model | Best alpha | Mean CV RMSE (min) | CV standard deviation |
|---|---:|---:|---:|
| Lasso | 0.01 | 5.994344 | 0.147120 |
| ElasticNet | 0.001 | 5.999146 | 0.147533 |
| Ridge | 1.0 | 5.999756 | 0.147191 |

Lasso achieved the lowest mean cross-validation RMSE among the three regularized models.

### Lasso coefficient inspection

At alpha = 0.01, Lasso produced exactly three zero-valued coefficients:

- `numeric__hour_cos`
- `categorical__city_Mumbai`
- `categorical__payment_mode_cod`

Lasso can drive coefficients exactly to zero, effectively removing those encoded features from the fitted linear equation. Ridge generally shrinks coefficients towards zero but does not ordinarily set them exactly to zero. ElasticNet combines L1 and L2 regularisation.

## 7. Tree Ensemble Models

### 7.1 Random Forest

The Random Forest model was fitted on the 80% ETA fitting partition and evaluated on the same 20% ETA validation partition used for the other validation comparisons.

Configuration:

- `n_estimators=300`
- `max_features=0.8`
- `min_samples_leaf=2`
- `bootstrap=True`
- `oob_score=True`
- `random_state=42`

### Results

| Metric | Result |
|---|---:|
| Out-of-bag R² | 0.8101 |
| Validation RMSE (min) | 6.2790 |
| Validation MAE (min) | 4.8553 |
| Validation R² | 0.8074 |

The OOB R² of 0.8101 is close to the validation R² of 0.8074, indicating broadly consistent performance across these two evaluation estimates.

### Top five impurity-based feature importances

| Feature | Importance |
|---|---:|
| `distance_km` | 0.549274 |
| `avg_prep_min` | 0.130697 |
| `distance_rain_interaction` | 0.054783 |
| `distance_band_long` | 0.050708 |
| `distance_band_short` | 0.025013 |

Distance is the dominant feature under impurity-based importance.

### Permutation importance

Permutation importance was calculated on the original validation input columns using 10 repeats and negative RMSE scoring.

| Original input feature | Permutation importance |
|---|---:|
| `distance_km` | 10.321530 |
| `restaurant_id` | 2.726623 |
| `weather` | 2.331064 |
| `order_ts` | 0.852213 |
| `city` | 0.011729 |
| `payment_mode` | 0.002642 |
| `promo_used` | 0.001552 |

Other original columns had approximately zero or negative permutation importance.

Impurity-based importance is calculated over transformed features and measures their contribution to tree splits. Permutation importance measures the change in validation performance when an original input column is shuffled. The two methods can produce different rankings because one original input can generate multiple engineered or encoded features, and correlated features can share predictive information.

### 7.2 XGBoost

XGBoost was trained using the same fitting and validation partitions.

Configuration:

- `n_estimators=2000`
- `learning_rate=0.03`
- `max_depth=5`
- `min_child_weight=3`
- `subsample=0.8`
- `colsample_bytree=0.8`
- `objective='reg:squarederror'`
- `eval_metric='rmse'`
- `early_stopping_rounds=50`
- `random_state=42`

Early stopping used the ETA validation partition. The validation set was not used to fit the preprocessing transformations.

| Metric | Result |
|---|---:|
| Best iteration | 202 |
| Best validation RMSE (min) | 6.092845 |
| Validation RMSE (min) | 6.0928 |
| Validation MAE (min) | 4.6819 |
| Validation R² | 0.8187 |

The best iteration was determined from validation performance. Early stopping was used with an explicit validation set rather than being embedded in cross-validation estimator configuration.

## 8. Hyperparameter Search and Experiment Tracking

Two systematic hyperparameter searches were performed.

### 8.1 Ridge exhaustive GridSearchCV

Ridge was evaluated using an exhaustive grid over nine alpha values:

`0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000`

The search used:

- Five-fold shuffled cross-validation.
- Random state 42.
- Negative RMSE scoring.
- A fold-aware feature builder.
- Training-fold-only preprocessing.
- Refit of the best configuration.

Best configuration:

| Metric | Result |
|---|---:|
| Best alpha | 1.0 |
| Mean CV RMSE (min) | 5.9998 |
| Validation RMSE (min) | 6.0198 |
| Validation MAE (min) | 4.6000 |
| Validation R² | 0.8230 |

### 8.2 Random Forest RandomizedSearchCV

RandomizedSearchCV evaluated 20 sampled configurations using five-fold shuffled cross-validation and random state 42.

Search spaces:

| Parameter | Candidate values |
|---|---|
| `n_estimators` | 200, 300, 400, 500 |
| `max_depth` | None, 10, 15, 20, 25 |
| `min_samples_split` | 2, 5, 10 |
| `min_samples_leaf` | 1, 2, 4 |
| `max_features` | `sqrt`, 0.6, 0.8, 1.0 |

Best configuration:

| Parameter | Selected value |
|---|---:|
| `n_estimators` | 300 |
| `max_depth` | 10 |
| `min_samples_split` | 10 |
| `min_samples_leaf` | 4 |
| `max_features` | 0.6 |

Results:

| Metric | Result |
|---|---:|
| Mean CV RMSE (min) | 6.2735 |
| Validation RMSE (min) | 6.1841 |
| Validation MAE (min) | 4.7673 |
| Validation R² | 0.8132 |

### 8.3 Experiment log

All search configurations are recorded in `experiments/experiment_log.csv`.

The log contains 30 rows:

- 9 Ridge GridSearch configurations.
- 20 Random Forest RandomizedSearch configurations.
- 1 final selected-model record.

The experiment log uses the required columns:

`run_id, model, data_version, params_json, cv_rmse_mean, cv_rmse_std, val_rmse, test_rmse, test_mae, test_r2, notes`

The `data_version` value is the SHA256 hash of the complete `data/train.csv` file:

`6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

The validation RMSE is populated for the best configuration of each search. Test metrics are blank for all search configurations. Exactly one `FINAL` row contains the selected model's test metrics.

The baseline and initial Random Forest test reporting figures are not recorded as experiment-selection runs.

## 9. Final Model Selection and Test Evaluation

Lasso with alpha = 0.01 was selected as the final ETA model based on validation performance and cross-validation results.

The validation comparison was:

| Model | Validation RMSE (min) | Validation MAE (min) | Validation R² |
|---|---:|---:|---:|
| Lasso, alpha 0.01 | 6.0147 | 4.5928 | 0.8233 |
| Ridge, alpha 1.0 (GridSearch) | 6.0198 | 4.6000 | 0.8230 |
| ElasticNet, alpha 0.001 | 6.0179 | 4.5984 | 0.8231 |

Lasso achieved the lowest validation RMSE among these regularized candidates.

After selection, the final pipeline was refitted on all 9,568 training observations. Restaurant frequency counts were recalculated from the full training dataset. The fitted pipeline was then used for final test evaluation.

### Final test results

| Metric | Final Lasso | Mean baseline |
|---|---:|---:|
| Test RMSE (min) | 6.1114 | 14.7496 |
| Test MAE (min) | 4.6534 | — |
| Test R² | 0.8283 | — |

The final model reduced test RMSE by approximately **58.57%** relative to the mean baseline, exceeding the assignment requirement of at least 30%.

The final model's test performance is consistent with the validation results. The test set was not used for model selection or hyperparameter tuning.

### Saved pipeline

The final fitted pipeline is saved at:

`models/eta_pipeline.joblib`

| Property | Value |
|---|---|
| Model | Lasso regression |
| Alpha | 0.01 |
| Training observations | 9,568 |
| File size | 3,441 bytes (approximately 0.0033 MB) |
| Compression | Joblib compression level 3 |
| SHA256 | `f2795cbe6563ab9900042969c0f628a7cf93b0be56f51255ab6bff29b04c6a1a` |

The saved pipeline includes feature construction, preprocessing and the fitted estimator. Model files should never be loaded from untrusted sources because loading serialized objects can execute malicious code.

## 10. Residual and Segment Analysis

Residuals are defined as:

`Residual = Actual delivery time − Predicted delivery time`

The following diagnostics were calculated using the final selected model on the test set after model selection. They are reporting and error-analysis diagnostics, not inputs to model selection.

### 10.1 Overall test residuals

| Metric | Result |
|---|---:|
| Test orders | 2,392 |
| Residual mean (min) | +0.0086 |
| Residual standard deviation (min) | 6.1127 |
| Test RMSE (min) | 6.1114 |
| Test MAE (min) | 4.6534 |

The residual mean is close to zero, indicating negligible overall prediction bias. The MAE of approximately 4.65 minutes provides a practical measure of typical absolute prediction error. RMSE is approximately 6.11 minutes because it penalises larger misses more heavily.

### 10.2 Error by city

| City | Orders | RMSE (min) | Residual SD (min) |
|---|---:|---:|---:|
| Bengaluru | 518 | 5.8640 | 5.8690 |
| Delhi | 450 | 5.9661 | 5.9698 |
| Hyderabad | 426 | 5.8907 | 5.8962 |
| Mumbai | 525 | 6.1015 | 6.1069 |
| Pune | 473 | 6.6921 | 6.6857 |

Pune has the highest city-level RMSE at 6.6921 minutes. The other four cities have RMSE values between approximately 5.86 and 6.10 minutes.

### 10.3 Error by distance segment

Distance segments use the following cut-points:

- Short: distance ≤ 3 km.
- Medium: distance > 3 km and ≤ 8 km.
- Long: distance > 8 km.

Orders with missing distance are excluded from these three bands and evaluated separately.

| Distance segment | Orders | RMSE (min) | Residual SD (min) |
|---|---:|---:|---:|
| Short | 950 | 5.0725 | 5.0731 |
| Medium | 1,132 | 5.6360 | 5.6293 |
| Long | 219 | 6.8918 | 6.8808 |
| Missing distance | 91 | 14.2720 | 14.2949 |

Error spread increases across the observed distance bands. Long-distance orders have higher RMSE than short- and medium-distance orders.

The missing-distance segment is substantially less reliable, with RMSE of 14.2720 minutes. This is the least reliable segment in the test analysis.

### 10.4 Business interpretation and limitations

The final model's MAE indicates that its typical absolute prediction error is approximately 4.65 minutes. Its RMSE of approximately 6.11 minutes reflects the additional effect of larger prediction misses.

Two important limitations are evident:

1. **Missing distance:** Orders without distance information have substantially higher prediction error. Distance availability and quality are therefore important to reliable ETA estimation.
2. **Long-distance and city variation:** Error spread increases with distance, and Pune has the highest city-level RMSE. A single overall performance figure does not describe reliability equally well across all operational segments.

The ETA should therefore be presented as an estimate rather than a guaranteed delivery time. Operational monitoring should pay particular attention to missing-distance orders and long-distance deliveries.

## 11. Part B ETA Deliverables

| Deliverable | Location |
|---|---|
| Feature engineering | `src/features.py` |
| ETA modelling and evaluation | `src/eta_model.py` |
| Residual diagnostics | `src/eta_residual_analysis.py` |
| Final fitted pipeline | `models/eta_pipeline.joblib` |
| Experiment tracking | `experiments/experiment_log.csv` |
| ETA modelling report | `reports/partB_eta_model.md` |

The final ETA pipeline uses training-derived frequency encoding, fitted preprocessing and the selected Lasso estimator. The feature availability decisions in this report must be preserved in any subsequent serving implementation.