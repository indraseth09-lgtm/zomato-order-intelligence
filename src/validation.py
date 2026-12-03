
import pandas as pd


def validate_clean_orders(df):
    """
    Validate cleaned orders against the Part A assignment requirements.
    Does not modify the input DataFrame.
    """

    required_cities = {
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune",
    }

    # No duplicate rows.
    assert not df.duplicated().any(), "Duplicate rows found."

    # Exactly the five permitted cities.
    actual_cities = set(df["city"].dropna().unique())
    assert actual_cities == required_cities, (
        f"Unexpected city values: {actual_cities}"
    )

    # Items must be at least 1.
    assert (df["items"] >= 1).all(), "Items contain values below 1."

    # Distance must be positive wherever present.
    assert (df.loc[df["distance_km"].notna(), "distance_km"] > 0).all(), (
        "Non-positive distance values found."
    )

    # All timestamps must be parsed.
    assert df["order_ts"].notna().all(), "Unparsed order timestamps found."

    # Timestamps must fall within the assignment's date range.
    start_date = pd.Timestamp("2026-01-01 00:00")
    end_date = pd.Timestamp("2026-04-30 23:59")

    assert df["order_ts"].between(start_date, end_date).all(), (
        "Order timestamps outside the permitted date range."
    )

    # Order value must be numeric.
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), (
        "order_value_inr is not numeric."
    )

    return True
