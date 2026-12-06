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
