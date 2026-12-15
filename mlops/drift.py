
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"

NUMERIC_COLUMNS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

WEATHER_CATEGORIES = [
    "clear",
    "rain",
    "heavy_rain",
    "missing",
]

EPSILON = 1e-4


def drift_status(psi):
    if psi < 0.10:
        return "No drift"
    if psi <= 0.20:
        return "Monitor"
    return "Significant drift"


def numeric_psi(reference, actual):
    reference = pd.to_numeric(
        reference, errors="coerce"
    ).dropna().to_numpy(dtype=float)

    actual = pd.to_numeric(
        actual, errors="coerce"
    ).dropna().to_numpy(dtype=float)

    if len(reference) == 0 or len(actual) == 0:
        raise ValueError("Numeric PSI requires non-missing observations.")

    # Ten reference quantile bins; duplicate edges are removed.
    quantiles = np.quantile(
        reference, np.linspace(0, 1, 11)
    )
    quantiles = np.unique(quantiles)

    if len(quantiles) <= 1:
        bin_edges = np.array([-np.inf, np.inf])
    else:
        bin_edges = np.concatenate(
            ([-np.inf], quantiles[1:-1], [np.inf])
        )

    reference_counts, _ = np.histogram(
        reference, bins=bin_edges
    )
    actual_counts, _ = np.histogram(
        actual, bins=bin_edges
    )

    # Add epsilon only to empty bins.
    reference_adjusted = reference_counts.astype(float)
    actual_adjusted = actual_counts.astype(float)

    reference_adjusted[reference_adjusted == 0] = EPSILON
    actual_adjusted[actual_adjusted == 0] = EPSILON

    reference_share = (
        reference_adjusted / reference_adjusted.sum()
    )
    actual_share = (
        actual_adjusted / actual_adjusted.sum()
    )

    psi = np.sum(
        (actual_share - reference_share)
        * np.log(actual_share / reference_share)
    )

    return float(psi), len(bin_edges) - 1


def weather_psi(reference, actual):
    reference_values = (
        reference.fillna("missing").astype(str)
    )
    actual_values = (
        actual.fillna("missing").astype(str)
    )

    reference_counts = (
        reference_values.value_counts()
        .reindex(WEATHER_CATEGORIES, fill_value=0)
        .to_numpy(dtype=float)
    )
    actual_counts = (
        actual_values.value_counts()
        .reindex(WEATHER_CATEGORIES, fill_value=0)
        .to_numpy(dtype=float)
    )

    reference_counts[reference_counts == 0] = EPSILON
    actual_counts[actual_counts == 0] = EPSILON

    reference_share = (
        reference_counts / reference_counts.sum()
    )
    actual_share = (
        actual_counts / actual_counts.sum()
    )

    psi = np.sum(
        (actual_share - reference_share)
        * np.log(actual_share / reference_share)
    )

    return float(psi)


def compare_numeric(reference, actual, comparison_name):
    results = []

    for column in NUMERIC_COLUMNS:
        reference_values = pd.to_numeric(
            reference[column], errors="coerce"
        ).dropna()

        actual_values = pd.to_numeric(
            actual[column], errors="coerce"
        ).dropna()

        ks_result = ks_2samp(
            reference_values,
            actual_values,
            alternative="two-sided",
            method="auto",
        )

        psi, bin_count = numeric_psi(
            reference[column], actual[column]
        )

        results.append({
            "comparison": comparison_name,
            "feature": column,
            "reference_n": len(reference_values),
            "actual_n": len(actual_values),
            "KS_statistic": round(float(ks_result.statistic), 4),
            "KS_p_value": round(float(ks_result.pvalue), 6),
            "PSI": round(psi, 4),
            "bins": bin_count,
            "PSI_status": drift_status(psi),
        })

    return results


def compare_weather(reference, actual, comparison_name):
    psi = weather_psi(
        reference["weather"], actual["weather"]
    )

    return {
        "comparison": comparison_name,
        "feature": "weather",
        "reference_n": len(reference),
        "actual_n": len(actual),
        "KS_statistic": None,
        "KS_p_value": None,
        "PSI": round(psi, 4),
        "bins": len(WEATHER_CATEGORIES),
        "PSI_status": drift_status(psi),
    }


def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    print("DATA DRIFT MONITORING")
    print("=" * 72)
    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")

    # Create a separate in-memory copy for controlled drift.
    shifted_test = test.copy(deep=True)

    # Controlled distance shift: add 4 km to non-missing values.
    distance_mask = shifted_test["distance_km"].notna()
    shifted_test.loc[distance_mask, "distance_km"] += 4

    # Controlled weather shift: make exactly 25% of test rows
    # heavy_rain, randomly selecting from all other values,
    # including missing weather values.
    target_heavy_rain = round(len(shifted_test) * 0.25)

    current_heavy_rain = (
        shifted_test["weather"] == "heavy_rain"
    ).sum()

    additional_rows = target_heavy_rain - current_heavy_rain

    if additional_rows < 0:
        raise ValueError(
            "Existing heavy_rain count exceeds the target."
        )

    eligible_indices = shifted_test.index[
        shifted_test["weather"].ne("heavy_rain")
        | shifted_test["weather"].isna()
    ].to_numpy()

    if additional_rows > len(eligible_indices):
        raise ValueError(
            "Not enough eligible rows for the weather shift."
        )

    rng = np.random.default_rng(42)
    selected_indices = rng.choice(
        eligible_indices,
        size=additional_rows,
        replace=False,
    )

    shifted_test.loc[selected_indices, "weather"] = "heavy_rain"

    final_heavy_rain = (
        shifted_test["weather"] == "heavy_rain"
    ).sum()

    assert final_heavy_rain == target_heavy_rain

    print("\nCONTROLLED SHIFT")
    print(f"Distance shift: +4 km on non-missing test values")
    print(
        f"Weather heavy_rain: {current_heavy_rain} -> "
        f"{final_heavy_rain} / {len(shifted_test)} "
        f"({final_heavy_rain / len(shifted_test):.2%})"
    )
    print("Original train.csv and test.csv remain unchanged.")

    results = []

    # Baseline: training data versus unmodified test data.
    results.extend(
        compare_numeric(train, test, "Train vs Test")
    )
    results.append(
        compare_weather(train, test, "Train vs Test")
    )

    # Controlled shift: training data versus shifted test data.
    results.extend(
        compare_numeric(train, shifted_test, "Train vs Shifted Test")
    )
    results.append(
        compare_weather(
            train, shifted_test, "Train vs Shifted Test"
        )
    )

    report = pd.DataFrame(results)

    print("\nDRIFT RESULTS")
    print(report.to_string(index=False))

    print("\nPSI INTERPRETATION")
    print("PSI < 0.10: No drift")
    print("0.10 <= PSI <= 0.20: Monitor")
    print("PSI > 0.20: Significant drift")

    print(
        "\nNote: promo_used may collapse to one reference quantile "
        "bin because it is binary. Its PSI is then zero by "
        "construction and should not be interpreted as proof "
        "that its distribution is unchanged."
    )


if __name__ == "__main__":
    main()
