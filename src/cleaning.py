
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.validation import validate_clean_orders

def update_audit_report(new_rows):
    """
    Add or update audit stages in the existing Part A report.
    Existing stages with matching names are replaced, not duplicated.
    """

    report_path = Path("reports/partA_data_audit.md")

    lines = report_path.read_text(encoding="utf-8").splitlines()

    # Locate the existing Markdown table.
    table_start = next(
        i for i, line in enumerate(lines)
        if line.startswith("| Cleaning step")
    )

    table_end = table_start
    while table_end < len(lines) and lines[table_end].startswith("|"):
        table_end += 1

    # Read the existing table rows.
    existing_rows = []

    for line in lines[table_start + 2:table_end]:
        cells = [
            cell.strip()
            for cell in line.strip("|").split("|")
        ]

        existing_rows.append({
            "Cleaning step": cells[0],
            "Rows": int(cells[1]),
            "Missing cells": int(cells[2]),
        })

    # Replace stages that are being updated.
    updated_names = {
        row["Cleaning step"] for row in new_rows
    }

    existing_rows = [
        row for row in existing_rows
        if row["Cleaning step"] not in updated_names
    ]

    combined_rows = existing_rows + new_rows

    # Rewrite the report with the updated table.
    audit_df = pd.DataFrame(combined_rows)

    report_path.write_text(
        "\n".join(lines[:table_start]) + "\n"
        + audit_df.to_markdown(index=False)
        + "\n",
        encoding="utf-8",
    )


def clean_orders(df):
    """
    Clean the raw orders DataFrame using the four steps
    specified in the project assignment.
    """

    audit_rows = []

    # Count missing cells only in the four specified columns.
    missing_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    ]

    def record_step(step_name, data):
        audit_rows.append({
            "Cleaning step": step_name,
            "Rows": len(data),
            "Missing cells": int(data[missing_columns].isna().sum().sum()),
        })

    # Step 1: Remove exact duplicate rows, keeping the first.
    record_step("Raw data", df)
    df = df.drop_duplicates(keep="first").copy()
    record_step("Step 1: Remove exact duplicates", df)

    # Step 2: Standardise strings.
    for column in df.select_dtypes(include=["object", "str"]).columns:
        df[column] = df[column].str.strip()

    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace("NA", pd.NA)

    record_step("Step 2: Standardise strings", df)

    # Step 3: Correct data types.
    df["order_value_inr"] = (
        df["order_value_inr"]
        .str.replace("INR ", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

    year_first = df["order_ts"].str.match(r"^\d{4}-")
    
    parsed_dates = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")

    parsed_dates.loc[year_first] = pd.to_datetime(
        df.loc[year_first, "order_ts"],
        format="%Y-%m-%d %H:%M",
    )

    parsed_dates.loc[~year_first] = pd.to_datetime(
        df.loc[~year_first, "order_ts"],
        format="%d/%m/%Y %H:%M",
    )

    df["order_ts"] = parsed_dates

    record_step("Step 3: Correct data types", df)

    # Step 4: Remove impossible values.
    df = df.loc[
        (df["items"] != 0) &
        (df["distance_km"].isna() | (df["distance_km"] >= 0))
    ].copy()

    record_step("Step 4: Remove impossible values", df)
    validate_clean_orders(df)
    print("Cleaned data validation passed.")
    # Write the cleaning-step audit table.
    report_path = Path("reports/partA_data_audit.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    audit_df = pd.DataFrame(audit_rows)

    report_path.write_text(
        "# Part A — Data Audit\n\n"
        "## Cleaning-step audit\n\n"
        + audit_df.to_markdown(index=False)
        + "\n",
        encoding="utf-8",
    )

    return df

def split_train_test(cleaned):
    """
    Split cleaned orders into training and test sets.
    Preserve the cancellation-class distribution.
    """

    train, test = train_test_split(
        cleaned,
        test_size=0.2,
        random_state=42,
        stratify=cleaned["cancelled"],
    )

    return train.copy(), test.copy()


def flag_outliers(train, test):
    """
    Flag order-value outliers using IQR fences calculated
    exclusively from the training dataset.
    """

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower_fence = q1 - (1.5 * iqr)
    upper_fence = q3 + (1.5 * iqr)

    train = train.copy()
    test = test.copy()

    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower_fence) |
        (train["order_value_inr"] > upper_fence)
    ).astype(int)

    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower_fence) |
        (test["order_value_inr"] > upper_fence)
    ).astype(int)

    print("Training outliers flagged:", int(train["is_value_outlier"].sum()))
    print("Test outliers flagged:", int(test["is_value_outlier"].sum()))

    missing_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    ]

    update_audit_report([
        {
            "Cleaning step": "Outlier flagging — training",
            "Rows": len(train),
            "Missing cells": int(train[missing_columns].isna().sum().sum()),
        },
        {
            "Cleaning step": "Outlier flagging — test",
            "Rows": len(test),
            "Missing cells": int(test[missing_columns].isna().sum().sum()),
        },
    ])

    return train, test


def save_train_test(train, test):
    """
    Save the train and test datasets after outlier flagging.
    Preserve their original missing values.
    """

    Path("data").mkdir(parents=True, exist_ok=True)

    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)

def impute_train_test(train, test):
    """
    Impute missing values using statistics calculated
    exclusively from the training dataset.
    """

    train = train.copy()
    test = test.copy()

    # Calculate numeric medians using training data only.
    numeric_columns = train.select_dtypes(include="number").columns
    numeric_medians = train[numeric_columns].median()

    # Calculate weather mode using training data only.
    weather_mode = train["weather"].mode(dropna=True).iloc[0]

    # Apply training-derived statistics to both datasets.
    train[numeric_columns] = train[numeric_columns].fillna(numeric_medians)
    test[numeric_columns] = test[numeric_columns].fillna(numeric_medians)

    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    # Confirm that no missing values remain.
    assert train.isna().sum().sum() == 0, "Missing values remain in training data."
    assert test.isna().sum().sum() == 0, "Missing values remain in test data."
    missing_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    ]

    update_audit_report([
        {
            "Cleaning step": "Imputation — training",
            "Rows": len(train),
            "Missing cells": int(train[missing_columns].isna().sum().sum()),
        },
        {
            "Cleaning step": "Imputation — test",
            "Rows": len(test),
            "Missing cells": int(test[missing_columns].isna().sum().sum()),
        },
    ])
    # Save separate imputed datasets.
    train.to_csv("data/train_imputed.csv", index=False)
    test.to_csv("data/test_imputed.csv", index=False)

    return train, test