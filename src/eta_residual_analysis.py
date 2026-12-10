
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import mean_squared_error


ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data" / "test.csv"
MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"

TARGET = "delivery_time_min"


# Load the frozen final model and test data.
test_df = pd.read_csv(TEST_PATH)
model = joblib.load(MODEL_PATH)

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# Use the same final model for residual diagnostics.
predictions = model.predict(X_test)
residuals = y_test.to_numpy() - predictions

analysis = test_df[["city", "distance_km"]].copy()
analysis["actual"] = y_test.to_numpy()
analysis["predicted"] = predictions
analysis["residual"] = residuals

print("\nOVERALL TEST RESIDUAL SUMMARY")
print(f"Orders: {len(analysis)}")
print(f"Residual mean: {analysis['residual'].mean():.4f}")
print(f"Residual standard deviation: {analysis['residual'].std():.4f}")


def print_segment_metrics(data, segment_name):
    rmse = np.sqrt(
        mean_squared_error(data["actual"], data["predicted"])
    )
    residual_std = data["residual"].std()

    print(
        f"{segment_name}: "
        f"n={len(data)}, "
        f"RMSE={rmse:.4f}, "
        f"Residual SD={residual_std:.4f}"
    )


print("\nTEST RMSE BY CITY")

for city, group in analysis.groupby("city"):
    print_segment_metrics(group, city)


# Distance bands use the same cutpoints as feature engineering.
analysis["distance_band"] = pd.cut(
    analysis["distance_km"],
    bins=[-np.inf, 3, 8, np.inf],
    labels=["short", "medium", "long"],
    right=True,
)

print("\nTEST RMSE BY DISTANCE BAND")

for band in ["short", "medium", "long"]:
    group = analysis[analysis["distance_band"] == band]
    if len(group) > 0:
        print_segment_metrics(group, band)


print("\nMISSING-DISTANCE SEGMENT")

missing_distance = analysis[
    analysis["distance_km"].isna()
]

if len(missing_distance) > 0:
    print_segment_metrics(
        missing_distance,
        "missing distance",
    )
else:
    print("No missing-distance orders found.")
