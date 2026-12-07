import json
import hashlib
from pathlib import Path
from sklearn.linear_model import Ridge, Lasso, ElasticNet

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from features import (
    build_features,
    make_eta_validation_split,
    make_linear_preprocessor,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    make_tree_preprocessor,
)


ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
EXPERIMENT_PATH = ROOT / "experiments" / "experiment_log.csv"

TARGET = "delivery_time_min"
RANDOM_STATE = 42
def load_eta_data():
    """Load the existing Part A training and test datasets."""

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    if TARGET not in train_df.columns or TARGET not in test_df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    fit_df, validation_df = make_eta_validation_split(train_df)

    freq_counts = fit_df["restaurant_id"].value_counts().to_dict()

    return train_df, test_df, fit_df, validation_df, freq_counts

def make_eta_pipeline(estimator, freq_counts, preprocessor):
    """
    Build the common ETA modelling pipeline.

    Feature construction is always the first step.
    Frequency counts come from the fitting partition only.
    """

    return Pipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
            ),
        ),
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])
    
def calculate_regression_metrics(y_true, y_pred):
    """Calculate standard ETA regression metrics."""

    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
def evaluate_baseline_and_linear(
    fit_df,
    validation_df,
    freq_counts,
):
    """Evaluate the training-mean baseline and Linear Regression."""

    X_fit = fit_df.drop(columns=[TARGET])
    y_fit = fit_df[TARGET]

    X_val = validation_df.drop(columns=[TARGET])
    y_val = validation_df[TARGET]

    # Baseline: predict the fit-partition target mean.
    baseline_prediction = np.full(
        len(y_val),
        y_fit.mean(),
    )

    baseline_metrics = calculate_regression_metrics(
        y_val,
        baseline_prediction,
    )

    # Linear Regression pipeline.
    linear_pipeline = make_eta_pipeline(
        LinearRegression(),
        freq_counts,
        make_linear_preprocessor(),
    )

    linear_pipeline.fit(X_fit, y_fit)
    linear_prediction = linear_pipeline.predict(X_val)

    linear_metrics = calculate_regression_metrics(
        y_val,
        linear_prediction,
    )

    print("\nBASELINE — validation")
    print(baseline_metrics)

    print("\nLINEAR REGRESSION — validation")
    print(linear_metrics)

    return linear_pipeline, baseline_metrics, linear_metrics


def evaluate_knn(fit_df):
    """Select KNN neighbours using leakage-safe 5-fold CV."""

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []

    for k in range(3, 32, 2):

        fold_rmse = []

        for train_idx, val_idx in cv.split(fit_df):

            fold_train = fit_df.iloc[train_idx]
            fold_val = fit_df.iloc[val_idx]

            fold_freq_counts = (
                fold_train["restaurant_id"]
                .value_counts()
                .to_dict()
            )

            X_train = fold_train.drop(columns=[TARGET])
            y_train = fold_train[TARGET]

            X_val = fold_val.drop(columns=[TARGET])
            y_val = fold_val[TARGET]

            pipeline = make_eta_pipeline(
                KNeighborsRegressor(n_neighbors=k),
                fold_freq_counts,
                make_linear_preprocessor(),
            )

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_val)

            rmse = np.sqrt(
                mean_squared_error(y_val, predictions)
            )

            fold_rmse.append(rmse)

        results.append({
            "k": k,
            "mean_cv_rmse": np.mean(fold_rmse),
            "std_cv_rmse": np.std(fold_rmse, ddof=1),
        })

    results_df = pd.DataFrame(results).sort_values(
        "mean_cv_rmse"
    )

    print("\nKNN — LEAKAGE-SAFE 5-FOLD CROSS-VALIDATION")
    print(results_df.to_string(index=False))

    best_k = int(results_df.iloc[0]["k"])

    print("\nBest k:", best_k)

    return results_df, best_k


def evaluate_regularization(fit_df):
    """
    Evaluate Ridge, Lasso and ElasticNet using 5-fold CV.
    Restaurant frequency counts are calculated separately
    from each fold's training partition to prevent leakage.
    """

    alpha_grid = np.logspace(-4, 4, 9)

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    model_classes = {
        "Ridge": Ridge,
        "Lasso": Lasso,
        "ElasticNet": ElasticNet,
    }

    results = []

    for model_name, model_class in model_classes.items():

        for alpha in alpha_grid:

            fold_rmse = []

            for train_idx, val_idx in cv.split(fit_df):

                fold_train = fit_df.iloc[train_idx]
                fold_val = fit_df.iloc[val_idx]

                # Learn restaurant frequencies from this fold's
                # training partition only.
                fold_freq_counts = (
                    fold_train["restaurant_id"]
                    .value_counts()
                    .to_dict()
                )

                X_train = fold_train.drop(columns=[TARGET])
                y_train = fold_train[TARGET]

                X_val = fold_val.drop(columns=[TARGET])
                y_val = fold_val[TARGET]

                if model_name == "Ridge":
                    estimator = Ridge(alpha=alpha)

                elif model_name == "Lasso":
                    estimator = Lasso(
                        alpha=alpha,
                        max_iter=50000,
                    )

                else:
                    estimator = ElasticNet(
                        alpha=alpha,
                        l1_ratio=0.5,
                        max_iter=50000,
                    )

                pipeline = make_eta_pipeline(
                    estimator,
                    fold_freq_counts,
                    make_linear_preprocessor(),
                )

                pipeline.fit(X_train, y_train)

                predictions = pipeline.predict(X_val)

                rmse = np.sqrt(
                    mean_squared_error(y_val, predictions)
                )

                fold_rmse.append(rmse)

            results.append({
                "model": model_name,
                "alpha": alpha,
                "mean_cv_rmse": np.mean(fold_rmse),
                "std_cv_rmse": np.std(fold_rmse, ddof=1),
            })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        ["model", "mean_cv_rmse"]
    ).reset_index(drop=True)

    print("\nREGULARIZATION — 5-FOLD CROSS-VALIDATION")
    print(
        results_df.to_string(
            index=False,
            formatters={
                "alpha": "{:.4f}".format,
                "mean_cv_rmse": "{:.6f}".format,
                "std_cv_rmse": "{:.6f}".format,
            },
        )
    )

    return results_df
    
def inspect_lasso_coefficients(fit_df):
    """Fit the selected Lasso model and inspect its coefficients."""

    alpha = 0.01

    freq_counts = (
        fit_df["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    X_train = fit_df.drop(columns=[TARGET])
    y_train = fit_df[TARGET]

    pipeline = make_eta_pipeline(
        Lasso(alpha=alpha, max_iter=50000),
        freq_counts,
        make_linear_preprocessor(),
    )

    pipeline.fit(X_train, y_train)

    feature_names = (
        pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    coefficients = pipeline.named_steps["model"].coef_

    coefficient_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
    })

    zero_coefficients = coefficient_df[
        coefficient_df["coefficient"] == 0
    ]

    print("\nLASSO ZERO COEFFICIENTS")
    print(f"Number of exact-zero coefficients: {len(zero_coefficients)}")
    print(zero_coefficients.to_string(index=False))

    return coefficient_df

if __name__ == "__main__":
    train_df, test_df, fit_df, validation_df, freq_counts = load_eta_data()

    evaluate_baseline_and_linear(
        fit_df,
        validation_df,
        freq_counts,
    )

    evaluate_knn(fit_df)

    evaluate_regularization(fit_df)

    inspect_lasso_coefficients(fit_df)
