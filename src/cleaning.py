
import pandas as pd
from pathlib import Path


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
