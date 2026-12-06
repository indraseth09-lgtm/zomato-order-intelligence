# Part A - EDA Analysis

## 1. Pandas city and weather aggregations

| city      | weather    |   mean_delivery_time_min |   order_count |   cancellation_rate |
|:----------|:-----------|-------------------------:|--------------:|--------------------:|
| Bengaluru | clear      |                  51.6830 |          1332 |              0.0593 |
| Bengaluru | heavy_rain |                  65.6164 |           140 |              0.1643 |
| Bengaluru | rain       |                  57.9879 |           420 |              0.0524 |
| Delhi     | clear      |                  51.3877 |          1304 |              0.0521 |
| Delhi     | heavy_rain |                  64.7141 |           149 |              0.1342 |
| Delhi     | rain       |                  57.2132 |           409 |              0.0465 |
| Hyderabad | clear      |                  51.4180 |          1249 |              0.0568 |
| Hyderabad | heavy_rain |                  65.8387 |           119 |              0.1176 |
| Hyderabad | rain       |                  56.6504 |           365 |              0.0630 |
| Mumbai    | clear      |                  51.4955 |          1502 |              0.0732 |
| Mumbai    | heavy_rain |                  64.6113 |           186 |              0.1344 |
| Mumbai    | rain       |                  58.1499 |           431 |              0.0742 |
| Pune      | clear      |                  51.6214 |          1372 |              0.0510 |
| Pune      | heavy_rain |                  67.6938 |           162 |              0.1605 |
| Pune      | rain       |                  57.2152 |           428 |              0.0561 |

## 2. Percentage of deliveries exceeding 60 minutes by city

| city      |   total_orders |   orders_over_60_min |   percentage_over_60_min |
|:----------|---------------:|---------------------:|-------------------------:|
| Bengaluru |           1892 |                  573 |                  30.2854 |
| Delhi     |           1862 |                  572 |                  30.7197 |
| Hyderabad |           1733 |                  506 |                  29.1979 |
| Mumbai    |           2119 |                  638 |                  30.1085 |
| Pune      |           1962 |                  589 |                  30.0204 |

## 3. NumPy city-weather mean delivery-time matrix

| city      |   clear |   heavy_rain |    rain |
|:----------|--------:|-------------:|--------:|
| Bengaluru | 51.6830 |      65.6164 | 57.9879 |
| Delhi     | 51.3877 |      64.7141 | 57.2132 |
| Hyderabad | 51.4180 |      65.8387 | 56.6504 |
| Mumbai    | 51.4955 |      64.6113 | 58.1499 |
| Pune      | 51.6214 |      67.6938 | 57.2152 |

## 4. NumPy late-delivery percentages

| city      |   percentage_over_60_min |
|:----------|-------------------------:|
| Bengaluru |                  30.2854 |
| Delhi     |                  30.7197 |
| Hyderabad |                  29.1979 |
| Mumbai    |                  30.1085 |
| Pune      |                  30.0204 |

## 5. NumPy and pandas validation

NumPy results were compared against pandas results using a
tolerance of 1e-6.

Validation passed for:
- Mean delivery-time matrix
- Percentage of deliveries exceeding 60 minutes by city

## 6. Skewness analysis

| variable          |   skewness_before_log |   skewness_after_log |
|:------------------|----------------------:|---------------------:|
| delivery_time_min |              0.717260 |            -0.089204 |
| order_value_inr   |             10.577801 |             0.667194 |

## 7. Top three Pearson correlations

| variable_1    | variable_2        |   correlation |
|:--------------|:------------------|--------------:|
| items         | order_value_inr   |      0.877953 |
| distance_km   | delivery_time_min |      0.782005 |
| prep_time_min | delivery_time_min |      0.370282 |

## Methodology

- Analysis uses the imputed training dataset only.
- Restaurant and customer data were joined using left joins.
- NumPy calculations use Boolean masks and array operations.
- No observations were removed or modified for EDA.
- Log transformations were used only to evaluate skewness.
