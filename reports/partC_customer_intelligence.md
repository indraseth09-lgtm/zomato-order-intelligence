# Part C — Customer Intelligence

## 1. Customer Segmentation

### 1.1 Methodology

The customer dataset contains 1,800 customers. K-Means clustering was performed using four behavioural features:

- `monthly_orders`
- `avg_order_value_inr`
- `promo_share`
- `late_night_share`

All four features were standardised using `StandardScaler` before clustering. K-Means was evaluated for K=2 through K=7, using 10 initialisations (`n_init=10`) and random seed 42.

Cluster quality was assessed using:

- **WCSS (Within-Cluster Sum of Squares):** measures within-cluster dispersion; lower values indicate more compact clusters.
- **Dunn index:** minimum inter-cluster point distance divided by maximum intra-cluster point distance; higher values indicate better separation relative to cluster spread.

### 1.2 K Selection

| K | WCSS | Dunn Index |
|---:|---:|---:|
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.013770 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

K=3 was selected. WCSS falls sharply between K=2 and K=3, after which the reductions are substantially smaller. K=3 also achieves the highest Dunn index (0.334182), indicating the strongest separation relative to maximum within-cluster spread among the evaluated solutions.

### 1.3 Segment Profiles

The following table reports the means of the original, unscaled clustering features.

| Segment | Customers | Monthly Orders | Average Order Value (INR) | Promo Share | Late-Night Share |
|---|---:|---:|---:|---:|---:|
| 0 | 338 | 5.0760 | 647.2679 | 0.1501 | 0.4016 |
| 1 | 842 | 3.0630 | 280.6185 | 0.1008 | 0.0545 |
| 2 | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 |

### 1.4 Business Interpretation and Actions

**Segment 0 — Premium Late-Night Customers**

These customers have the highest average order value and late-night order share. They represent a premium segment with substantial late-night demand.

- Marketing action: offer premium late-night bundles and relevant cross-selling recommendations.
- Operations action: monitor late-night delivery capacity and rider availability to maintain service quality.

**Segment 1 — Low-Frequency Value Customers**

This is the largest segment. It has the lowest monthly order frequency, average order value and late-night share.

- Marketing action: use targeted reactivation incentives to encourage repeat orders.
- Commercial action: avoid blanket discounts and test whether targeted incentives generate incremental conversion.

**Segment 2 — Frequent Promotion-Driven Customers**

These customers order most frequently and have the highest promotion share. Their average order value is between the other two segments.

- Marketing action: introduce loyalty milestones and targeted promotional offers.
- Commercial action: use minimum basket thresholds to protect contribution margin while encouraging repeat purchases.

## 2. Principal Component Analysis

PCA was fitted to the four standardised behavioural features.

### 2.1 Explained Variance

| Component | Explained Variance Ratio |
|---|---:|
| PC1 | 0.534105 |
| PC2 | 0.404573 |
| PC3 | 0.033699 |
| PC4 | 0.027622 |

The first two principal components explain approximately 93.8678% of total variance. Three components are required to explain at least 95% of the variance.

### 2.2 Cluster Centroid Coordinates

The following coordinates are the projections of the selected K-Means centroids into the first two principal components.

| Segment | PC1 | PC2 |
|---|---:|---:|
| 0 | 1.433960 | 2.230463 |
| 1 | -1.510578 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

### 2.3 PCA Limitations

The first two components explain approximately 93.87% of the variance, so a two-dimensional projection loses some information. PCA is a linear projection and may not preserve nonlinear relationships or the interpretability of the original features.
## 3. Order Anomaly Detection

### 3.1 Data and Methodology

The cleaned training and test datasets were combined, giving 11,960 orders. The combined dataset was used for anomaly detection, with missing numeric feature values imputed using the median.

The anomaly detection methods were evaluated against `anomaly_truth.csv`, using the five required Isolation Forest features:

- `items`
- `order_value_inr`
- `distance_km`
- `prep_time_min`
- `rider_load`

Three methods were evaluated:

1. **Z-score:** flags orders where the absolute Z-score of `order_value_inr` exceeds 3.
2. **IQR:** flags order values below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR.
3. **Isolation Forest:** multivariate anomaly detection using the five specified features, with random seed 42 and contamination set to 0.01 for the baseline comparison.

Performance was evaluated using flagged count, true positives (TP), precision, recall and F1-score.

### 3.2 Baseline Method Comparison

| Method | Flagged Count | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score, \|z\| > 3 | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR, 1.5 × IQR | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest, 0.01 | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |

The Z-score method identified all 120 labelled anomalies without false positives. IQR also identified all 120 anomalies but generated 36 additional false positives. Isolation Forest identified 117 of the 120 anomalies.

The IQR calculation produced:

| Statistic | Value |
|---|---:|
| Q1 | 405.0000 |
| Q3 | 1064.0000 |
| IQR | 659.0000 |
| Lower Bound | -583.5000 |
| Upper Bound | 2052.5000 |

### 3.3 Isolation Forest Sensitivity Analysis

Isolation Forest was rerun with contamination values of 0.005, 0.01 and 0.02, keeping random seed 42 and the same feature set.

| Contamination | Flagged Count | TP | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.010 | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |
| 0.020 | 240 | 120 | 0.500000 | 1.000000 | 0.666667 |

Increasing contamination from 0.005 to 0.02 increased recall but also increased false positives. The 0.01 setting provided the strongest balance among the three Isolation Forest configurations.

### 3.4 Deployment Recommendation and Z-Score Limitations

Deploy the Z-score rule as the initial anomaly-screening method because it achieved perfect precision, recall and F1 on the labelled synthetic dataset, with 120 flags and no false positives. Retain Isolation Forest at 0.01 contamination as a multivariate monitoring challenger; it achieved 0.975 F1. The Z-score method can fail when distributions are strongly skewed or when extreme observations inflate the mean and standard deviation, masking other anomalies. This dataset has substantial raw order-value skewness (10.5778), so its perfect observed performance should be validated against future data and distribution drift before production use.
## 4. Item-Based Collaborative Filtering

### 4.1 Dataset and Sparsity

The interaction dataset contains 19,694 user-restaurant ratings across 2,996 users and 80 restaurants.

| Measure | Value |
|---|---:|
| Users | 2,996 |
| Restaurants | 80 |
| Possible user-restaurant ratings | 239,680 |
| Observed ratings | 19,694 |
| Missing ratings | 219,986 |
| Matrix sparsity | 91.7832% |

Matrix sparsity is calculated as the proportion of possible user-restaurant combinations without an observed rating.

### 4.2 Holdout Evaluation

A random 20% of ratings was held out using `train_test_split` with random seed 42. The remaining 80% was used to fit the recommendation model.

The user-restaurant matrix was constructed using training ratings only. Each user's ratings were mean-centred using that user's training mean. Item-item cosine similarities were calculated between the mean-centred restaurant columns.

For a target restaurant, prediction used the user's training-rated restaurants with positive similarity to the target. At most 10 neighbours were selected, ordered by descending similarity, with smaller restaurant IDs breaking ties. The prediction added the similarity-weighted mean-centred ratings to the user's training mean. Users without training ratings fall back to the global training mean; users without positive-similarity neighbours fall back to their own training mean.

### 4.3 RMSE Results

| Model | Test RMSE |
|---|---:|
| Global-mean baseline | 1.175105 |
| Item-based collaborative filtering | 1.005450 |

Item-based collaborative filtering achieved a lower RMSE than the global-mean baseline, reducing RMSE by approximately 14.44%.

Despite high matrix sparsity, the item-based model improves prediction by using similarities between restaurants and each user's observed rating preferences rather than assigning the same global average to every held-out rating. Sparse user histories still limit the number of reliable neighbours available for some predictions.

### 4.4 Top-Five Recommendations

After holdout evaluation, the model was refitted using all 19,694 interactions. Recommendations were generated for users 1, 2 and 3. Restaurants already rated by each user in the full interaction dataset were excluded.

Predicted ratings were rounded to six decimal places for ranking. Ties were resolved by ascending restaurant ID.

**User 1**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

### 4.5 Limitations

The interaction matrix is 91.7832% sparse, which limits the number of co-rated restaurants and can make item-item similarity estimates less reliable. Users with very few ratings have limited preference information, while users with no training ratings require the global-mean fallback.