
import pandas as pd
import numpy as np


def merge_training_data():
    """
    Merge imputed training orders with restaurant and customer data.
    Use left joins and verify that every order has matching records.
    """

    # Load the three datasets.
    train = pd.read_csv("data/train_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    # Remove customer city to avoid a duplicate city column.
    customers = customers.drop(columns=["city"])

    # First left join: orders with restaurants.
    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
    )

    # Second left join: add customer information.
    merged = merged.merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
    )

    # Verify that no orders lack a matching restaurant or customer.
    assert (merged["_merge_restaurant"] != "left_only").all(), (
        "Some orders have no matching restaurant."
    )

    assert (merged["_merge_customer"] != "left_only").all(), (
        "Some orders have no matching customer."
    )

    return merged

def build_pandas_aggregations(merged):
    """
    Build delivery-time and cancellation summaries by city and weather,
    plus the percentage of orders taking more than 60 minutes by city.
    """

    # Mean delivery time, order count and cancellation rate
    city_weather_summary = (
        merged.groupby(["city", "weather"])
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
    )

    # Percentage of orders with delivery time greater than 60 minutes
    city_late_delivery = (
        merged.assign(
            over_60_min=merged["delivery_time_min"] > 60
        )
        .groupby("city")
        .agg(
            total_orders=("order_id", "count"),
            orders_over_60_min=("over_60_min", "sum"),
        )
        .reset_index()
    )

    city_late_delivery["percentage_over_60_min"] = (
        city_late_delivery["orders_over_60_min"]
        / city_late_delivery["total_orders"]
        * 100
    )

    return city_weather_summary, city_late_delivery

def build_numpy_aggregations(merged):
    """
    Calculate late-delivery percentages by city and mean delivery times
    by city/weather using NumPy arrays and Boolean masks.
    """

    cities = np.sort(merged["city"].unique())
    weather_types = np.sort(merged["weather"].unique())

    city_values = merged["city"].to_numpy()
    weather_values = merged["weather"].to_numpy()
    delivery_times = merged["delivery_time_min"].to_numpy(dtype=float)

    # Calculate percentage of deliveries exceeding 60 minutes by city.
    city_masks = city_values[:, np.newaxis] == cities[np.newaxis, :]

    late_masks = (
        (delivery_times > 60)[:, np.newaxis] & city_masks
    )

    city_order_counts = city_masks.sum(axis=0)
    city_late_counts = late_masks.sum(axis=0)

    city_late_percentages = (
        city_late_counts / city_order_counts * 100
    )

    # Calculate mean delivery time for each city/weather combination.
    city_weather_masks = (
    (city_values[:, np.newaxis, np.newaxis] == cities[np.newaxis, :, np.newaxis])
    & (weather_values[:, np.newaxis, np.newaxis] == weather_types[np.newaxis, np.newaxis, :])
)

    delivery_matrix = np.where(
        city_weather_masks,
        delivery_times[:, np.newaxis, np.newaxis],
        0.0,
    )

    counts_matrix = city_weather_masks.sum(axis=0)
    sums_matrix = delivery_matrix.sum(axis=0)

    mean_delivery_matrix = sums_matrix / counts_matrix

    return (
        cities,
        weather_types,
        city_late_percentages,
        mean_delivery_matrix,
    )

def validate_numpy_against_pandas(merged):
    """
    Verify that NumPy calculations match the pandas results
    within the required tolerance of 1e-6.
    """

    pandas_summary, pandas_late = build_pandas_aggregations(merged)

    (
        cities,
        weather_types,
        numpy_late_percentages,
        numpy_mean_matrix,
    ) = build_numpy_aggregations(merged)

    # Convert pandas city/weather means into a consistently ordered matrix.
    pandas_mean_matrix = (
        pandas_summary
        .pivot(
            index="city",
            columns="weather",
            values="mean_delivery_time_min",
        )
        .loc[cities, weather_types]
        .to_numpy()
    )

    # Convert pandas late-delivery percentages into city order.
    pandas_late_percentages = (
        pandas_late
        .set_index("city")
        .loc[cities, "percentage_over_60_min"]
        .to_numpy()
    )
    mean_max_abs_diff = np.max(
        np.abs(numpy_mean_matrix - pandas_mean_matrix)
    )

    late_max_abs_diff = np.max(
        np.abs(numpy_late_percentages - pandas_late_percentages)
    )
    # Validate both NumPy calculations against pandas.
    assert np.allclose(
        numpy_mean_matrix,
        pandas_mean_matrix,
        atol=1e-6,
    ), "NumPy mean delivery-time matrix does not match pandas."

    assert np.allclose(
        numpy_late_percentages,
        pandas_late_percentages,
        atol=1e-6,
    ), "NumPy late-delivery percentages do not match pandas."

    print("NumPy and pandas validation passed.")
    print("Tolerance: 1e-6")
    print("Mean delivery-time matrix: MATCH")
    print("Late-delivery percentages: MATCH")
    print(
        f"Mean matrix maximum absolute difference: "
        f"{mean_max_abs_diff:.12f}"
    )
    print(
        f"Late-delivery maximum absolute difference: "
        f"{late_max_abs_diff:.12f}"
    )
def analyse_skewness():
    """
    Calculate skewness before and after natural-log transformation.
    Uses the imputed training dataset only.
    """

    train = pd.read_csv("data/train_imputed.csv")

    columns = ["delivery_time_min", "order_value_inr"]

    results = []

    for column in columns:
        original_skewness = train[column].skew()

        log_values = np.log(train[column])
        log_skewness = log_values.skew()

        results.append({
            "variable": column,
            "skewness_before_log": original_skewness,
            "skewness_after_log": log_skewness,
        })

    results_df = pd.DataFrame(results)

    print("\nSKEWNESS ANALYSIS")
    print(results_df.to_string(index=False))

    return results_df

def analyse_top_correlations():
    """
    Identify the three strongest Pearson correlations
    among numeric operational variables in training data.
    """

    train = pd.read_csv("data/train_imputed.csv")

    numeric_features = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "delivery_time_min",
    ]

    correlation_matrix = train[numeric_features].corr(method="pearson")

    # Extract the upper triangle to avoid duplicate pairs
    # and self-correlations.
    upper_triangle = correlation_matrix.where(
        np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
    )

    top_correlations = (
        upper_triangle.stack()
        .rename("correlation")
        .reset_index()
        .rename(columns={
            "level_0": "variable_1",
            "level_1": "variable_2",
        })
    )

    top_correlations["absolute_correlation"] = (
        top_correlations["correlation"].abs()
    )

    top_three = (
        top_correlations
        .sort_values("absolute_correlation", ascending=False)
        .head(3)
        .drop(columns="absolute_correlation")
        .reset_index(drop=True)
    )

    print("\nTOP THREE CORRELATIONS")
    print(top_three.to_string(index=False))

    return top_three

def build_data_quality_assessment():
    """
    Assess accuracy, completeness, consistency and timeliness
    using the original source data and the cleaned training data.
    """

    raw = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    # Accuracy: impossible values after removing exact duplicates.
    deduplicated = raw.drop_duplicates()

    items = pd.to_numeric(deduplicated["items"], errors="coerce")
    distance = pd.to_numeric(
        deduplicated["distance_km"], errors="coerce"
    )

    impossible_rows = (
        (items == 0) | (distance < 0)
    ).sum()

    # Completeness: missing cells remaining after cleaning.
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    missing_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    ]

    missing_cells = (
        train[missing_columns].isna().sum().sum()
        + test[missing_columns].isna().sum().sum()
    )

    # Consistency: string formatting and category defects.
    string_columns = [
        col for col in raw.columns
        if pd.api.types.is_string_dtype(raw[col].dtype)
    ]

    whitespace_cells = sum(
        (
            raw[col].dropna().astype(str)
            != raw[col].dropna().astype(str).str.strip()
        ).sum()
        for col in string_columns
    )

    bangalore_values = (
        raw["city"].astype(str).str.strip() == "Bangalore"
    ).sum()

    weather_na_values = (
        raw["weather"].astype(str).str.strip() == "NA"
    ).sum()

    # Timeliness: validate both specified date formats and date range.
    dates = raw["order_ts"].astype(str).str.strip()

    year_first = dates.str.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}"
    )

    day_first = dates.str.fullmatch(
        r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}"
    )

    parsed_dates = pd.Series(
        pd.NaT, index=raw.index, dtype="datetime64[ns]"
    )

    parsed_dates.loc[year_first] = pd.to_datetime(
        dates.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )

    parsed_dates.loc[day_first] = pd.to_datetime(
        dates.loc[day_first],
        format="%d/%m/%Y %H:%M",
        errors="coerce",
    )

    invalid_dates = parsed_dates.isna().sum()

    out_of_range_dates = (
        (parsed_dates < pd.Timestamp("2026-01-01 00:00"))
        | (parsed_dates > pd.Timestamp("2026-04-30 23:59"))
    ).sum()

    quality_table = pd.DataFrame([
        {
            "dimension": "Accuracy",
            "defect": "Rows containing impossible values",
            "defect_count": int(impossible_rows),
            "cleaning_step": "Step 4: Remove impossible values",
        },
        {
            "dimension": "Completeness",
            "defect": "Missing cells after cleaning",
            "defect_count": int(missing_cells),
            "cleaning_step": (
                "Train-only median/mode imputation"
            ),
        },
        {
            "dimension": "Consistency",
            "defect": (
                f"{int(whitespace_cells)} whitespace cells; "
                f"{int(bangalore_values)} Bangalore city values; "
                f"{int(weather_na_values)} weather values marked NA"
            ),
            "defect_count": int(
                whitespace_cells
                + bangalore_values
                + weather_na_values
            ),
            "cleaning_step": (
                "Step 2: Standardise strings, map Bangalore "
                "to Bengaluru, and replace NA with missing"
            ),
        },
        {
            "dimension": "Timeliness",
            "defect": (
                "Invalid/unsupported dates and dates outside "
                "the required 2026 range"
            ),
            "defect_count": int(
                invalid_dates + out_of_range_dates
            ),
            "cleaning_step": (
                "Step 3: Parse specified date formats "
                "and validate date range"
            ),
        },
    ])

    print("\nDATA QUALITY ASSESSMENT")
    print(quality_table.to_string(index=False))

    # Add or refresh the assessment section in the audit report.
    report_path = "reports/partA_data_audit.md"
    section_heading = "## Data-quality assessment"

    with open(report_path, "r", encoding="utf-8") as file:
        report = file.read()

    # Remove an earlier version to prevent duplicate sections.
    if section_heading in report:
        report = report.split(section_heading)[0]

    report_section = (
        f"\n\n{section_heading}\n\n"
        + quality_table.to_markdown(index=False)
        + "\n"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report.rstrip() + report_section)

    print("\nData-quality assessment saved to", report_path)

    return quality_table


def perform_hypothesis_tests():
    """
    Perform the required hypothesis tests and calculate a 95% confidence
    interval using the imputed training dataset only.
    """

    from scipy.stats import (
        shapiro,
        mannwhitneyu,
        kruskal,
        chi2_contingency,
    )

    train = pd.read_csv("data/train_imputed.csv")
    alpha = 0.05

    # 1. Shapiro-Wilk normality tests: clear vs rain.
    weather_samples = {}

    for weather in ["clear", "rain"]:
        weather_samples[weather] = (
            train.loc[
                train["weather"] == weather,
                "delivery_time_min",
            ]
            .sample(n=500, random_state=42)
        )

    weather_normality = {
        weather: shapiro(sample)
        for weather, sample in weather_samples.items()
    }

    # 2. Mann-Whitney U test: clear vs rain.
    clear = train.loc[
        train["weather"] == "clear", "delivery_time_min"
    ]

    rain = train.loc[
        train["weather"] == "rain", "delivery_time_min"
    ]

    weather_test = mannwhitneyu(
        clear,
        rain,
        alternative="two-sided",
    )

    # 3. Shapiro-Wilk normality tests across five cities.
    city_names = sorted(train["city"].unique())
    city_normality = {}

    for city in city_names:
        sample = (
            train.loc[
                train["city"] == city,
                "delivery_time_min",
            ]
            .sample(n=500, random_state=42)
        )

        city_normality[city] = shapiro(sample)

    # 4. Kruskal-Wallis test across all five cities.
    city_groups = [
        train.loc[
            train["city"] == city,
            "delivery_time_min",
        ]
        for city in city_names
    ]

    city_test = kruskal(*city_groups)

    # 5. Chi-square test: payment mode vs cancellation.
    observed = pd.crosstab(
        train["payment_mode"],
        train["cancelled"],
    )

    chi2, chi2_p, degrees_freedom, expected = (
        chi2_contingency(observed)
    )

    expected_table = pd.DataFrame(
        expected,
        index=observed.index,
        columns=observed.columns,
    )

    # 6. 95% confidence interval for mean delivery time.
    delivery_times = train["delivery_time_min"]

    sample_size = len(delivery_times)
    mean_delivery_time = delivery_times.mean()
    standard_error = (
        delivery_times.std(ddof=1) / np.sqrt(sample_size)
    )

    critical_value = 1.96
    margin_of_error = critical_value * standard_error

    ci_lower = mean_delivery_time - margin_of_error
    ci_upper = mean_delivery_time + margin_of_error

    # Display results.
    print("\nWEATHER NORMALITY TESTS")

    for weather, result in weather_normality.items():
        print(
            f"{weather}: W={result.statistic:.6f}, "
            f"p={result.pvalue:.6e}"
        )

    print("\nMANN-WHITNEY U TEST: CLEAR VS RAIN")
    print("U statistic:", weather_test.statistic)
    print("p-value:", weather_test.pvalue)

    print("\nCITY NORMALITY TESTS")

    for city, result in city_normality.items():
        print(
            f"{city}: W={result.statistic:.6f}, "
            f"p={result.pvalue:.6e}"
        )

    print("\nKRUSKAL-WALLIS TEST: FIVE CITIES")
    print("H statistic:", city_test.statistic)
    print("p-value:", city_test.pvalue)

    print("\nOBSERVED CHI-SQUARE FREQUENCIES")
    print(observed)

    print("\nEXPECTED CHI-SQUARE FREQUENCIES")
    print(expected_table.round(2))

    print("\nCHI-SQUARE TEST")
    print("Chi-square statistic:", chi2)
    print("Degrees of freedom:", degrees_freedom)
    print("p-value:", chi2_p)
    print("Minimum expected frequency:", expected.min())

    print("\n95% CONFIDENCE INTERVAL")
    print("Sample size:", sample_size)
    print("Mean:", mean_delivery_time)
    print("Standard error:", standard_error)
    print("Lower bound:", ci_lower)
    print("Upper bound:", ci_upper)

    # Generate a text-based statistical report.
    report_path = "reports/partA_statistical_analysis.md"

    report = f"""# Part A - Statistical Analysis

## 1. Weather normality tests

Shapiro-Wilk tests used reproducible samples of 500 observations
for each weather group.

**Hypotheses (tested separately for each group):**
- H0: Delivery times follow a normal distribution.
- H1: Delivery times do not follow a normal distribution.

| Weather | W statistic | p-value | Decision |
|:--|--:|--:|:--|
| Clear | {weather_normality['clear'].statistic:.6f} | {weather_normality['clear'].pvalue:.6e} | {"Reject normality" if weather_normality['clear'].pvalue < alpha else "Fail to reject normality"} |
| Rain | {weather_normality['rain'].statistic:.6f} | {weather_normality['rain'].pvalue:.6e} | {"Reject normality" if weather_normality['rain'].pvalue < alpha else "Fail to reject normality"} |

Both groups show evidence against normality at the 5% significance
level. This supports using a non-parametric test for their comparison.

## 2. Clear vs rain: Mann-Whitney U test

**Hypotheses:**
- H0: Delivery-time distributions are the same for clear and rainy weather.
- H1: Delivery-time distributions differ between clear and rainy weather.

- U statistic: {weather_test.statistic:.4f}
- p-value: {weather_test.pvalue:.6e}
- Significance level: {alpha}
- Decision: {"Reject H0" if weather_test.pvalue < alpha else "Fail to reject H0"}

{"There is a statistically significant difference" if weather_test.pvalue < alpha else "There is insufficient evidence of a statistically significant difference"} between clear-weather and rainy-weather delivery-time distributions.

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
{chr(10).join(f"| {city} | {result.statistic:.6f} | {result.pvalue:.6e} | {'Reject normality' if result.pvalue < alpha else 'Fail to reject normality'} |" for city, result in city_normality.items())}

All five city groups show evidence against normality at the 5%
significance level. Therefore, the non-parametric Kruskal-Wallis
test is used for the city comparison.

## 4. Five-city comparison: Kruskal-Wallis test

**Hypotheses:**
- H0: Delivery-time distributions are the same across all five cities.
- H1: At least one city's delivery-time distribution differs.

- H statistic: {city_test.statistic:.6f}
- p-value: {city_test.pvalue:.6e}
- Significance level: {alpha}
- Decision: {"Reject H0" if city_test.pvalue < alpha else "Fail to reject H0"}

{"There is evidence of a statistically significant difference" if city_test.pvalue < alpha else "There is insufficient evidence of a statistically significant difference"} in delivery-time distributions across the five cities.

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

{observed.to_markdown()}

### Expected frequencies

{expected_table.to_markdown(floatfmt=".2f")}

### Test results

- Chi-square statistic: {chi2:.6f}
- Degrees of freedom: {degrees_freedom}
- p-value: {chi2_p:.6e}
- Significance level: {alpha}
- Minimum expected frequency: {expected.min():.4f}
- Expected-frequency assumption: {"Satisfied (all expected frequencies >= 5)" if expected.min() >= 5 else "Not satisfied (at least one expected frequency < 5)"}
- Decision: {"Reject H0 of independence" if chi2_p < alpha else "Fail to reject H0 of independence"}

Payment mode and cancellation status are
{"statistically associated" if chi2_p < alpha else "not shown to be statistically associated"}.

**Business interpretation:**

Cancellation patterns vary by payment mode in this dataset.
Payment mode may be useful as a feature in cancellation-risk
modelling. This association does not establish that payment mode
causes cancellations.

**Potential statistical errors:**
- Type I error: Concluding that payment mode and cancellation are associated when they are independent.
- Type II error: Failing to detect a real association between payment mode and cancellation.

## 6. 95% confidence interval for mean delivery time

- Sample size: {sample_size}
- Sample mean: {mean_delivery_time:.6f} minutes
- Standard error: {standard_error:.6f} minutes
- 95% confidence interval: [{ci_lower:.6f}, {ci_upper:.6f}] minutes

The interval estimates the population mean delivery time at the
95% confidence level, using the prescribed normal critical value
of 1.96.

**Business interpretation:**

The estimated mean delivery time is approximately
{mean_delivery_time:.2f} minutes. The confidence interval quantifies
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
"""


    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    print("\nStatistical analysis report saved to", report_path)

    return {
        "weather_normality": weather_normality,
        "weather_test": weather_test,
        "city_normality": city_normality,
        "city_test": city_test,
        "observed_frequencies": observed,
        "expected_frequencies": expected_table,
        "chi_square": chi2,
        "chi_square_p": chi2_p,
        "confidence_interval": (ci_lower, ci_upper),
    }
def generate_partA_eda_report():
    """
    Generate the Part A EDA report using training data only.
    Documents pandas/NumPy summaries, skewness and correlations.
    """

    merged = merge_training_data()

    # Pandas aggregations
    city_weather_summary, city_late_delivery = (
        build_pandas_aggregations(merged)
    )

    # NumPy aggregations
    (
        cities,
        weather_types,
        numpy_late_percentages,
        numpy_mean_matrix,
    ) = build_numpy_aggregations(merged)

    # Validate NumPy results against pandas
    validate_numpy_against_pandas(merged)

    # EDA
    skewness_results = analyse_skewness()
    top_correlations = analyse_top_correlations()

    # Convert NumPy results into readable tables
    numpy_mean_table = pd.DataFrame(
        numpy_mean_matrix,
        index=cities,
        columns=weather_types,
    )
    numpy_mean_table.index.name = "city"

    numpy_late_table = pd.DataFrame({
        "city": cities,
        "percentage_over_60_min": numpy_late_percentages,
    })

   # Build report
    report = f"""# Part A - EDA Analysis

## 1. Pandas city and weather aggregations

{city_weather_summary.to_markdown(index=False, floatfmt=".4f")}

## 2. Percentage of deliveries exceeding 60 minutes by city

{city_late_delivery.to_markdown(index=False, floatfmt=".4f")}

## 3. NumPy city-weather mean delivery-time matrix

{numpy_mean_table.to_markdown(floatfmt=".4f")}

## 4. NumPy late-delivery percentages

{numpy_late_table.to_markdown(index=False, floatfmt=".4f")}

## 5. NumPy and pandas validation

NumPy results were compared against pandas results using a
tolerance of 1e-6.

Validation passed for:
- Mean delivery-time matrix
- Percentage of deliveries exceeding 60 minutes by city

## 6. Skewness analysis

{pd.DataFrame(skewness_results).to_markdown(index=False, floatfmt=".6f")}

## 7. Top three Pearson correlations

{top_correlations.to_markdown(index=False, floatfmt=".6f")}

## Methodology

- Analysis uses the imputed training dataset only.
- Restaurant and customer data were joined using left joins.
- NumPy calculations use Boolean masks and array operations.
- No observations were removed or modified for EDA.
- Log transformations were used only to evaluate skewness.
"""



    report_path = "reports/partA_eda_analysis.md"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    print("\nPart A EDA report saved to", report_path)

    return report_path