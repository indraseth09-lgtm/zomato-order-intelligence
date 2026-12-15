from pathlib import Path
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import NUMERIC_FEATURES, CATEGORICAL_FEATURES


def report_gate(name, checks):
    failures = [reason for passed, reason in checks if not passed]

    if failures:
        print(f"\n[FAIL] {name}")
        for reason in failures:
            print(f"  - {reason}")
        return False

    print(f"\n[PASS] {name}")
    for _, reason in checks:
        print(f"  - {reason}")
    return True


def data_quality_gate(train, eta_pipeline, inject_constant= False, min_minority_share = 0.05):
    engineered = eta_pipeline.named_steps["features"].transform(train)

    expected_raw_features = len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
    feature_frame = engineered[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()

    if inject_constant:
        feature_frame["items"] = 1

    preprocessor = eta_pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(engineered)

    expected_transformed_features = (
        eta_pipeline.named_steps["model"].n_features_in_
    )

    constant_features = feature_frame.columns[
        feature_frame.nunique(dropna=False) <= 1
    ].tolist()

    labels = train["cancelled"]
    valid_binary = (
        labels.notna().all()
        and set(labels.unique()).issubset({0, 1})
        and len(labels.unique()) == 2
    )

    class_share = labels.value_counts(normalize=True)
    minority_share = class_share.min() if len(class_share) == 2 else 0

    checks = [
        (
            not np.isnan(transformed).any(),
            f"Missing values after pipeline imputation: {np.isnan(transformed).sum()}",
        ),
        (
            len(feature_frame.columns) == expected_raw_features,
            f"Raw model feature count: {len(feature_frame.columns)}; expected: {expected_raw_features}",
        ),
        (
            transformed.shape[1] == expected_transformed_features,
            f"Transformed feature count: {transformed.shape[1]}; expected: {expected_transformed_features}",
        ),
        (
            valid_binary,
            "Cancellation target contains only binary labels 0 and 1.",
        ),
        (
            len(constant_features) == 0,
            f"Constant features: {constant_features}",
        ),
        (
            minority_share >= min_minority_share,
            f"Minority class share: {minority_share:.4%}; required: at least {min_minority_share:.4%}."
        ),
    ]

    return report_gate("DATA QUALITY GATE", checks)


def model_gate(train, test, eta_pipeline, cancel_pipeline):
    eta_predictions = eta_pipeline.predict(test)
    eta_rmse = mean_squared_error(
        test["delivery_time_min"], eta_predictions
    ) ** 0.5

    baseline_prediction = np.full(
        len(test), train["delivery_time_min"].median()
    )
    baseline_rmse = mean_squared_error(
        test["delivery_time_min"], baseline_prediction
    ) ** 0.5

    improvement = 1 - eta_rmse / baseline_rmse

    probabilities = cancel_pipeline.predict_proba(test)[:, 1]
    pr_auc = average_precision_score(test["cancelled"], probabilities)
    positive_share = test["cancelled"].mean()

    checks = [
        (
            improvement >= 0.30,
            f"ETA RMSE improvement: {improvement:.2%}; required: at least 30%. "
            f"Model RMSE={eta_rmse:.4f}, baseline RMSE={baseline_rmse:.4f}.",
        ),
        (
            pr_auc >= 2 * positive_share,
            f"Cancellation PR-AUC: {pr_auc:.4f}; required: at least "
            f"{2 * positive_share:.4f} (2 x positive share {positive_share:.4f}).",
        ),
        (
            np.isfinite(probabilities).all(),
            f"Non-finite cancellation probabilities: "
            f"{np.size(probabilities) - np.isfinite(probabilities).sum()}.",
        ),
    ]

    return report_gate("MODEL PERFORMANCE GATE", checks)


def output_gate(test, eta_pipeline, cancel_pipeline, threshold):
    eta_predictions = eta_pipeline.predict(test)
    probabilities = cancel_pipeline.predict_proba(test)[:, 1]
    cancellation_labels = (probabilities >= threshold).astype(int)

    checks = [
        (
            np.isfinite(eta_predictions).all() and (eta_predictions > 0).all(),
            f"ETA predictions are finite and positive: "
            f"{(np.isfinite(eta_predictions) & (eta_predictions > 0)).sum()}/{len(eta_predictions)}.",
        ),
        (
            set(np.unique(cancellation_labels)).issubset({0, 1}),
            f"Cancellation labels are binary: {sorted(np.unique(cancellation_labels).tolist())}.",
        ),
    ]

    return report_gate("PREDICTION OUTPUT GATE", checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--self-test-failure",
        action="store_true",
        help="Inject a constant feature into a copy to test gate failure handling.",
    )
    parser.add_argument(
        "--min-minority-share",
        type=float,
        default=0.05,
        help="Minimum permitted minority-class share (default: 0.05).",
    )
    args = parser.parse_args()

    if not 0 < args.min_minority_share <= 0.5:
        parser.error("--min-minority-share must be greater than 0 and at most 0.5.")

    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")

    eta_pipeline = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel_pipeline = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")

    with open(ROOT / "models" / "cancel_threshold.json", encoding="utf-8") as file:
        threshold = json.load(file)["selected_threshold"]

    print("Starting release-gate checks...")
    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")
    print(f"Cancellation threshold: {threshold}")

    results = [
        data_quality_gate(
            train,
            eta_pipeline,
            inject_constant=args.self_test_failure,
            min_minority_share=args.min_minority_share
        ),
        model_gate(train, test, eta_pipeline, cancel_pipeline),
        output_gate(test, eta_pipeline, cancel_pipeline, threshold),
    ]

    print("\n" + "=" * 55)
    if all(results):
        print("ALL RELEASE GATES PASSED")
        return 0

    print("RELEASE GATE FAILURE — DO NOT RELEASE")
    return 1


if __name__ == "__main__":
    sys.exit(main())