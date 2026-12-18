from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import json
import hashlib
import joblib
from pathlib import Path
from sklearn.linear_model import Ridge, Lasso, ElasticNet

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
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


class FoldAwareFeatureBuilder(BaseEstimator, TransformerMixin):
    """
    Build ETA features using restaurant frequencies learned
    exclusively from the current training partition.
    """

    def fit(self, X, y=None):
        self.freq_counts_ = (
            X["restaurant_id"]
            .value_counts()
            .to_dict()
        )
        return self

    def transform(self, X):
        return build_features(
            X,
            freq_counts=self.freq_counts_,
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


def evaluate_random_forest(fit_df, validation_df, freq_counts):
    """
    Evaluate Random Forest using OOB and the shared ETA validation split.
    Report impurity-based and permutation feature importance.
    """

    model = make_eta_pipeline(
        RandomForestRegressor(
            n_estimators=300,
            max_features=0.8,
            min_samples_leaf=2,
            bootstrap=True,
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        freq_counts,
        make_tree_preprocessor(),
    )

    model.fit(
        fit_df.drop(columns=[TARGET]),
        fit_df[TARGET],
    )

    validation_predictions = model.predict(
        validation_df.drop(columns=[TARGET])
    )

    metrics = calculate_regression_metrics(
        validation_df[TARGET],
        validation_predictions,
    )

    forest = model.named_steps["model"]
    feature_names = model.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    print("\nRANDOM FOREST — VALIDATION RESULTS")
    print(f"OOB R²: {forest.oob_score_:.4f}")
    print(f"Validation RMSE: {metrics['rmse']:.4f}")
    print(f"Validation MAE: {metrics['mae']:.4f}")
    print(f"Validation R²: {metrics['r2']:.4f}")

    # Impurity-based feature importance
    impurity_importance = pd.Series(
        forest.feature_importances_,
        index=feature_names,
    ).sort_values(ascending=False)

    print("\nTOP 5 IMPURITY-BASED FEATURE IMPORTANCES")
    print(impurity_importance.head(5).to_string())

    # Permutation importance on the same validation split
    permutation = permutation_importance(
        model,
        validation_df.drop(columns=[TARGET]),
        validation_df[TARGET],
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    permutation_scores = pd.Series(
        permutation.importances_mean,
        index=validation_df.drop(columns=[TARGET]).columns,
    ).sort_values(ascending=False)

    print("\nPERMUTATION IMPORTANCE — ORIGINAL FEATURES")
    print(permutation_scores.to_string())

    return model, metrics

def evaluate_xgboost(fit_df, validation_df, freq_counts):
    """
    Train XGBoost with early stopping on the shared ETA validation split.
    """

    # Build features and fit preprocessing on the training partition only.
    feature_transformer = FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
    )

    X_fit = feature_transformer.fit_transform(
        fit_df.drop(columns=[TARGET])
    )
    X_validation = feature_transformer.transform(
        validation_df.drop(columns=[TARGET])
    )

    y_fit = fit_df[TARGET]
    y_validation = validation_df[TARGET]

    preprocessor = make_tree_preprocessor()

    X_fit_processed = preprocessor.fit_transform(X_fit)
    X_validation_processed = preprocessor.transform(X_validation)

    model = XGBRegressor(
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=5,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        eval_metric="rmse",
        early_stopping_rounds=50,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X_fit_processed,
        y_fit,
        eval_set=[(X_validation_processed, y_validation)],
        verbose=False,
    )

    predictions = model.predict(
        X_validation_processed
    )

    metrics = calculate_regression_metrics(
        y_validation,
        predictions,
    )

    print("\nXGBOOST — VALIDATION RESULTS")
    print(f"Best iteration: {model.best_iteration}")
    print(f"Best validation RMSE: {model.best_score}")

    print(f"Validation RMSE: {metrics['rmse']:.4f}")
    print(f"Validation MAE: {metrics['mae']:.4f}")
    print(f"Validation R²: {metrics['r2']:.4f}")

    return model, preprocessor, metrics, freq_counts


def run_ridge_grid_search(fit_df, validation_df):
    """
    Exhaustive Ridge hyperparameter search using 5-fold CV.
    Feature engineering and preprocessing are refitted inside
    every CV fold.
    """

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline([
        ("features", FoldAwareFeatureBuilder()),
        ("preprocessor", make_linear_preprocessor()),
        ("model", Ridge()),
    ])

    param_grid = {
        "model__alpha": np.logspace(-4, 4, 9),
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )

    X_fit = fit_df.drop(columns=[TARGET])
    y_fit = fit_df[TARGET]

    search.fit(X_fit, y_fit)

    validation_predictions = search.best_estimator_.predict(
        validation_df.drop(columns=[TARGET])
    )

    metrics = calculate_regression_metrics(
        validation_df[TARGET],
        validation_predictions,
    )

    print("\nRIDGE — EXHAUSTIVE GRID SEARCH")
    print(f"Best parameters: {search.best_params_}")
    print(f"Best CV RMSE: {-search.best_score_:.4f}")
    print(f"Validation RMSE: {metrics['rmse']:.4f}")
    print(f"Validation MAE: {metrics['mae']:.4f}")
    print(f"Validation R²: {metrics['r2']:.4f}")

    return search, metrics


def run_random_forest_search(fit_df, validation_df):
    """
    Randomized hyperparameter search for Random Forest.
    Uses 5-fold CV with fold-aware feature engineering.
    """

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline([
        ("features", FoldAwareFeatureBuilder()),
        ("preprocessor", make_tree_preprocessor()),
        ("model", RandomForestRegressor(
            bootstrap=True,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )),
    ])

    param_distributions = {
        "model__n_estimators": [200, 300, 400, 500],
        "model__max_depth": [None, 10, 15, 20, 25],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.6, 0.8, 1.0],
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )

    X_fit = fit_df.drop(columns=[TARGET])
    y_fit = fit_df[TARGET]

    search.fit(X_fit, y_fit)

    validation_predictions = search.best_estimator_.predict(
        validation_df.drop(columns=[TARGET])
    )

    metrics = calculate_regression_metrics(
        validation_df[TARGET],
        validation_predictions,
    )

    print("\nRANDOM FOREST — RANDOMIZED SEARCH")
    print(f"Configurations sampled: {search.n_iter}")
    print(f"Best parameters: {search.best_params_}")
    print(f"Best CV RMSE: {-search.best_score_:.4f}")
    print(f"Validation RMSE: {metrics['rmse']:.4f}")
    print(f"Validation MAE: {metrics['mae']:.4f}")
    print(f"Validation R²: {metrics['r2']:.4f}")

    return search, metrics


def log_search_results(search, model_name, best_val_rmse, notes):
    """
    Record every hyperparameter-search configuration.
    Test metrics remain empty until final model evaluation.
    """

    log_path = EXPERIMENT_PATH
    log_path.parent.mkdir(parents=True, exist_ok=True)

    data_version = hashlib.sha256(
        TRAIN_PATH.read_bytes()
    ).hexdigest()

    cv_results = search.cv_results_
    rows = []

    for index, params in enumerate(cv_results["params"]):
        is_best = index == search.best_index_

        rows.append({
            "run_id": f"{model_name.upper()}_{index + 1:03d}",
            "model": model_name,
            "data_version": data_version,
            "params_json": json.dumps(params, default=str),
            "cv_rmse_mean": -float(
                cv_results["mean_test_score"][index]
            ),
            "cv_rmse_std": float(
                cv_results["std_test_score"][index]
            ),
            "val_rmse": (
                best_val_rmse if is_best else ""
            ),
            "test_rmse": "",
            "test_mae": "",
            "test_r2": "",
            "notes": (
                f"{notes}; best configuration"
                if is_best else notes
            ),
        })

    new_results = pd.DataFrame(rows)

    if log_path.exists():
        existing = pd.read_csv(log_path)

        # Replace matching run IDs to avoid duplicate records
        # when the same search is logged again.
        existing = existing[
            ~existing["run_id"].isin(new_results["run_id"])
        ]

        combined = pd.concat(
            [existing, new_results],
            ignore_index=True,
        )
    else:
        combined = new_results

    combined.to_csv(log_path, index=False)

    print(
        f"\nLogged {len(new_results)} configurations "
        f"for {model_name}."
    )


if __name__ == "__main__":
    train_df, test_df, fit_df, validation_df, freq_counts = load_eta_data()

    evaluate_baseline_and_linear(
        fit_df,
        validation_df,
        freq_counts,
    )

    evaluate_knn(fit_df)

    regularization_results = evaluate_regularization(fit_df)

    inspect_lasso_coefficients(fit_df)
    evaluate_random_forest(
        fit_df,
        validation_df,
        freq_counts,
    )

    evaluate_xgboost(
        fit_df,
        validation_df,
        freq_counts,
    )

    print("\nLASSO AND ELASTICNET — VALIDATION RESULTS")

    regularized_models = {
        "Lasso": Lasso(alpha=0.01),
        "ElasticNet": ElasticNet(alpha=0.001),
    }
    lasso_validation_rmse = None
    for model_name, estimator in regularized_models.items():
        pipeline = make_eta_pipeline(
            estimator,
            freq_counts,
            make_linear_preprocessor(),
        )

        X_fit = fit_df.drop(columns=[TARGET])
        y_fit = fit_df[TARGET]

        X_validation = validation_df.drop(columns=[TARGET])
        y_validation = validation_df[TARGET]

        pipeline.fit(X_fit, y_fit)
        predictions = pipeline.predict(X_validation)

        metrics = calculate_regression_metrics(
            y_validation,
            predictions,
        )
        if model_name == "Lasso":
            lasso_validation_rmse = metrics["rmse"]
        print(f"\n{model_name}:")
        print(metrics)
    ridge_search, ridge_metrics = run_ridge_grid_search(
        fit_df,
        validation_df,
    )
    rf_search, rf_search_metrics = run_random_forest_search(
        fit_df,
        validation_df,
    )
    log_search_results(
        ridge_search,
        "Ridge",
        ridge_metrics["rmse"],
        "Exhaustive 5-fold GridSearch",
    )

    log_search_results(
        rf_search,
        "RandomForest",
        rf_search_metrics["rmse"],
        "20-configuration 5-fold RandomizedSearch",
    )

    # ---------------------------------------------------------
    # FINAL ETA MODEL — LASSO
    # ---------------------------------------------------------

    print("\nFINAL ETA MODEL — LASSO")

    # Recalculate restaurant frequencies using all training data.
    full_freq_counts = (
        train_df["restaurant_id"].value_counts().to_dict()
    )

    final_pipeline = make_eta_pipeline(
        Lasso(alpha=0.01),
        full_freq_counts,
        make_linear_preprocessor(),
    )

    X_train_full = train_df.drop(columns=[TARGET])
    y_train_full = train_df[TARGET]

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    # Fit final pipeline on all training data.
    final_pipeline.fit(X_train_full, y_train_full)

    # Save compressed pipeline.
    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "eta_pipeline.joblib"

    joblib.dump(final_pipeline, model_path, compress=3)

    model_size_mb = model_path.stat().st_size / (1024 * 1024)
    model_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    print(f"Model saved: {model_path}")
    print(f"Model size: {model_size_mb:.4f} MB")
    print(f"Model SHA256: {model_hash}")

    # Final test evaluation — performed after model selection.
    test_predictions = final_pipeline.predict(X_test)

    final_test_metrics = calculate_regression_metrics(
        y_test,
        test_predictions,
    )

    print("\nFINAL LASSO — TEST RESULTS")
    print(final_test_metrics)

    # Baseline test RMSE for reporting only.
    baseline_test_predictions = np.full(
        len(y_test),
        y_train_full.mean(),
    )

    baseline_test_rmse = np.sqrt(
        mean_squared_error(
            y_test,
            baseline_test_predictions,
        )
    )

    print(f"\nBaseline test RMSE: {baseline_test_rmse:.4f}")
    print(
        "Test RMSE reduction: "
        f"{(1 - final_test_metrics['rmse'] / baseline_test_rmse) * 100:.2f}%"
    )
    lasso_cv = regularization_results.loc[
        (regularization_results["model"] == "Lasso")
        & np.isclose(regularization_results["alpha"], 0.01)
    ].iloc[0]
    # Record the single FINAL experiment row.
    final_row = {
        "run_id": "FINAL",
        "model": "Lasso",
        "data_version": hashlib.sha256(
            TRAIN_PATH.read_bytes()
        ).hexdigest(),
        "params_json": json.dumps({"model__alpha": 0.01}),
        "cv_rmse_mean": lasso_cv["mean_cv_rmse"],
        "cv_rmse_std": lasso_cv["std_cv_rmse"],
        "val_rmse": lasso_validation_rmse,
        "test_rmse": final_test_metrics["rmse"],
        "test_mae": final_test_metrics["mae"],
        "test_r2": final_test_metrics["r2"],
        "notes": "Final selected Lasso model; fitted on all training data",
    }

    experiment_log = pd.read_csv(EXPERIMENT_PATH)
    experiment_log = experiment_log[
        experiment_log["run_id"] != "FINAL"
    ]

    experiment_log = pd.concat(
        [experiment_log, pd.DataFrame([final_row])],
        ignore_index=True,
    )

    experiment_log.to_csv(EXPERIMENT_PATH, index=False)

    print("\nFINAL experiment row recorded.")
