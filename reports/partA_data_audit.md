# Part A — Data Audit

## Cleaning-step audit

| Cleaning step                    |   Rows |   Missing cells |
|:---------------------------------|-------:|----------------:|
| Raw data                         |  12400 |            1245 |
| Step 1: Remove exact duplicates  |  12000 |            1200 |
| Step 2: Standardise strings      |  12000 |            1440 |
| Step 3: Correct data types       |  12000 |            1440 |
| Step 4: Remove impossible values |  11960 |            1437 |
| Outlier flagging — training      |   9568 |            1148 |
| Outlier flagging — test          |   2392 |             289 |
| Imputation — training            |   9568 |               0 |
| Imputation — test                |   2392 |               0 |

## Data-quality assessment

| dimension    | defect                                 |   defect_count | cleaning_step                        |
|:-------------|:---------------------------------------|---------------:|:-------------------------------------|
| Accuracy     | Rows with impossible values            |             40 | Step 4: Remove impossible values     |
| Completeness | Missing cells after cleaning           |           1437 | Train-only median/mode imputation    |
| Consistency  | Cells with leading/trailing whitespace |            453 | Step 2: Standardise strings          |
| Consistency  | Bangalore city values                  |             76 | Step 2: Map Bangalore to Bengaluru   |
| Consistency  | Weather values marked NA               |            246 | Step 2: Replace NA with missing      |
| Timeliness   | Invalid or unsupported dates           |              0 | Step 3: Parse specified date formats |
| Timeliness   | Dates outside required 2026 range      |              0 | Step 3: Validate date range          |
