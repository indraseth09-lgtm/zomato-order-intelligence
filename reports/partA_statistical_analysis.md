# Part A - Statistical Analysis

## 1. Weather normality tests

Shapiro-Wilk tests used reproducible samples of 500 observations
for each weather group.

**Hypotheses (tested separately for each group):**
- H0: Delivery times follow a normal distribution.
- H1: Delivery times do not follow a normal distribution.

| Weather | W statistic | p-value | Decision |
|:--|--:|--:|:--|
| Clear | 0.965823 | 2.174667e-09 | Reject normality |
| Rain | 0.982344 | 9.231738e-06 | Reject normality |

Both groups show evidence against normality at the 5% significance
level. This supports using a non-parametric test for their comparison.

## 2. Clear vs rain: Mann-Whitney U test

**Hypotheses:**
- H0: Delivery-time distributions are the same for clear and rainy weather.
- H1: Delivery-time distributions differ between clear and rainy weather.

- U statistic: 5216525.0000
- p-value: 3.269917e-65
- Significance level: 0.05
- Decision: Reject H0

There is a statistically significant difference between clear-weather and rainy-weather delivery-time distributions.

**Business interpretation:**

Weather conditions are associated with differences in delivery-time
patterns. Operations teams should monitor delivery performance under
different weather conditions and assess whether additional capacity
or delivery-time buffers are required.

**Potential statistical errors:**
- Type I error: Concluding that clear and rainy weather delivery-time distributions differ when they do not.
- Type II error: Failing to detect a real difference between the two distributions.

## 3. City normality tests

Shapiro-Wilk tests used reproducible samples of 500 observations
from each city.

**Hypotheses (tested separately for each city):**
- H0: Delivery times follow a normal distribution.
- H1: Delivery times do not follow a normal distribution.

| City | W statistic | p-value | Decision |
|:--|--:|--:|:--|
| Bengaluru | 0.967306 | 4.114129e-09 | Reject normality |
| Delhi | 0.972356 | 4.151173e-08 | Reject normality |
| Hyderabad | 0.982734 | 1.173830e-05 | Reject normality |
| Mumbai | 0.975618 | 2.111929e-07 | Reject normality |
| Pune | 0.960063 | 2.122224e-10 | Reject normality |

All five city groups show evidence against normality at the 5%
significance level. Therefore, the non-parametric Kruskal-Wallis
test is used for the city comparison.

## 4. Five-city comparison: Kruskal-Wallis test

**Hypotheses:**
- H0: Delivery-time distributions are the same across all five cities.
- H1: At least one city's delivery-time distribution differs.

- H statistic: 2.993592
- p-value: 5.588984e-01
- Significance level: 0.05
- Decision: Fail to reject H0

There is insufficient evidence of a statistically significant difference in delivery-time distributions across the five cities.

**Business interpretation:**

The analysis does not detect a statistically significant city-level
difference at the 5% significance level. City-wide delivery-time
performance appears broadly comparable under this test. Operational
decisions should also consider weather, restaurant and order-level
conditions.

**Potential statistical errors:**
- Type I error: Concluding that at least one city differs when the five city distributions do not differ.
- Type II error: Failing to detect a genuine difference in delivery-time distributions across cities.

## 5. Payment mode vs cancellation: Chi-square test

**Hypotheses:**
- H0: Payment mode and cancellation status are independent.
- H1: Payment mode and cancellation status are associated.

### Observed frequencies

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected frequencies

| payment_mode   |       0 |      1 |
|:---------------|--------:|-------:|
| card           | 1810.27 | 126.73 |
| cod            | 1701.86 | 119.14 |
| upi            | 4577.54 | 320.46 |
| wallet         |  852.33 |  59.67 |

### Test results

- Chi-square statistic: 182.224912
- Degrees of freedom: 3
- p-value: 2.917233e-39
- Significance level: 0.05
- Minimum expected frequency: 59.6689
- Expected-frequency assumption: Satisfied (all expected frequencies >= 5)
- Decision: Reject H0 of independence

Payment mode and cancellation status are
statistically associated.

**Business interpretation:**

Cancellation patterns vary by payment mode in this dataset.
Payment mode may be useful as a feature in cancellation-risk
modelling. This association does not establish that payment mode
causes cancellations.

**Potential statistical errors:**
- Type I error: Concluding that payment mode and cancellation are associated when they are independent.
- Type II error: Failing to detect a real association between payment mode and cancellation.

## 6. 95% confidence interval for mean delivery time

- Sample size: 9568
- Sample mean: 53.916607 minutes
- Standard error: 0.148825 minutes
- 95% confidence interval: [53.624911, 54.208304] minutes

The interval estimates the population mean delivery time at the
95% confidence level, using the prescribed normal critical value
of 1.96.

**Business interpretation:**

The estimated mean delivery time is approximately
53.92 minutes. The confidence interval quantifies
the sampling uncertainty around this estimate and can serve as a
baseline for monitoring overall delivery performance.

## 7. Statistical methodology and limitations

- Significance level: 0.05.
- Shapiro-Wilk normality tests used samples of 500 observations
  per group, with random state 42.
- Mann-Whitney U was used for the clear vs rain comparison.
- Kruskal-Wallis was used for the five-city comparison.
- Pearson's chi-square test was used for payment mode vs cancellation.
- The confidence interval uses the prescribed 1.96 normal critical value.
- All analyses use the imputed training dataset only.
- Statistical association does not establish causation.
- Failure to reject a null hypothesis does not prove that the null
  hypothesis is true.
