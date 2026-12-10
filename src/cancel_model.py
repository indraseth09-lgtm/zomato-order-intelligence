import json
import hashlib
import joblib
import sys
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline as SklearnPipeline

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.base import BaseEstimator, TransformerMixin
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from xgboost import XGBClassifier

from features import (
    build_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    make_linear_preprocessor,
    make_tree_preprocessor,
)


SEED = 42
TARGET = "cancelled"

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

FINAL_MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODEL_DIR / "cancel_threshold.json"
REPORT_PATH = REPORT_DIR / "partB_cancel_risk.md"
class FoldAwareFeatureBuilder(BaseEstimator, TransformerMixin):
    """Build features using restaurant frequencies learned from each training fold."""

    def fit(self, X, y=None):
        self.freq_counts_ = X["restaurant_id"].value_counts()
        return self

    def transform(self, X):
        return build_features(X, self.freq_counts_)

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)
def load_data():
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df.drop(columns=[TARGET]).copy()
    y_train = train_df[TARGET].astype(int).copy()

    X_test = test_df.drop(columns=[TARGET]).copy()
    y_test = test_df[TARGET].astype(int).copy()

    return X_train, X_test, y_train, y_test


def class_diagnostics(y_train, y_test):
    lines = []
    lines.append("# Part B — Cancellation Risk Classification\n")

    for name, target in [("Training", y_train), ("Test", y_test)]:
        counts = target.value_counts().sort_index()
        lines.append(f"## {name} class distribution\n")
        lines.append(f"- Never cancelled (0): {counts.get(0, 0)}")
        lines.append(f"- Cancelled (1): {counts.get(1, 0)}")
        lines.append(f"- Cancellation rate: {target.mean():.4%}\n")

    dummy_accuracy = max(y_train.value_counts(normalize=True))
    no_skill_pr_auc = y_train.mean()

    lines.append("## Baselines\n")
    lines.append(
        f"- Never-cancelled dummy accuracy (training majority class): "
        f"{dummy_accuracy:.4f}"
    )
    lines.append(f"- No-skill PR-AUC (training positive rate): {no_skill_pr_auc:.4f}\n")

    lines.append(
        "Accuracy is misleading under class imbalance because a model that "
        "predicts every order as non-cancelled can achieve high accuracy while "
        "detecting no cancellations. ROC-AUC measures ranking across both "
        "classes and can appear strong when the negative class dominates. "
        "PR-AUC focuses on precision and recall for the minority cancellation "
        "class and is therefore the primary model-selection metric.\n"
    )

    return lines
def leakage_demonstration(X_train, X_test, y_train, y_test):
    leakage_features = ["refund_issued", "delivery_time_min"]

    model = SklearnPipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])

    model.fit(X_train[leakage_features], y_train)

    test_probabilities = model.predict_proba(
        X_test[leakage_features]
    )[:, 1]

    test_roc_auc = roc_auc_score(y_test, test_probabilities)

    lines = [
        "## Leakage demonstration",
        "",
        "A deliberately leaked Logistic Regression model was fitted using "
        "`refund_issued` and `delivery_time_min`. Its test ROC-AUC is reported "
        "only to demonstrate leakage; it is not eligible for model selection.",
        "",
        f"- Leaked-feature test ROC-AUC: {test_roc_auc:.6f}",
        "",
        "Both variables are unavailable at order confirmation. "
        "`refund_issued` is a post-outcome field and is strongly associated "
        "with cancellation in this synthetic dataset. `delivery_time_min` "
        "is also a post-outcome measurement. Both are excluded from all "
        "subsequent cancellation models.",
        "",
        "The model also excludes `prep_time_min` and `rider_load`, because "
        "these are not available at order confirmation. Restaurant-level "
        "`avg_prep_min` remains eligible as a historical attribute.",
        "",
    ]

    return lines
def make_model_pipeline(model, preprocessing="linear", use_smote=False):
    if preprocessing == "linear":
        preprocessor = make_linear_preprocessor()
    elif preprocessing == "tree":
        preprocessor = make_tree_preprocessor()
    else:
        raise ValueError(f"Unknown preprocessing type: {preprocessing}")

    steps = [
        ("features", FoldAwareFeatureBuilder()),
        ("preprocessor", preprocessor),
    ]

    if use_smote:
        steps.append(
            ("smote", SMOTE(random_state=SEED))
        )

    steps.append(("model", model))

    return ImbPipeline(steps)


def make_candidate_models(y_train):
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count

    return {
        "Logistic Regression": make_model_pipeline(
            LogisticRegression(max_iter=3000, random_state=SEED),
            preprocessing="linear",
        ),
        "Weighted Logistic Regression": make_model_pipeline(
            LogisticRegression(
                class_weight="balanced",
                max_iter=3000,
                random_state=SEED,
            ),
            preprocessing="linear",
        ),
        "Logistic Regression + SMOTE": make_model_pipeline(
            LogisticRegression(max_iter=3000, random_state=SEED),
            preprocessing="linear",
            use_smote=True,
        ),
        "Weighted Random Forest": make_model_pipeline(
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            ),
            preprocessing="tree",
        ),
        "XGBoost": make_model_pipeline(
            XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=-1,
            ),
            preprocessing="tree",
        ),
    }
def compare_candidates(X_train, y_train):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )
    folds = list(cv.split(X_train, y_train))

    candidates = make_candidate_models(y_train)
    results = []

    for name, pipeline in candidates.items():
        fold_metrics = []

        for train_idx, valid_idx in folds:
            X_fold_train = X_train.iloc[train_idx]
            X_fold_valid = X_train.iloc[valid_idx]
            y_fold_train = y_train.iloc[train_idx]
            y_fold_valid = y_train.iloc[valid_idx]

            fitted = clone(pipeline)
            fitted.fit(X_fold_train, y_fold_train)

            probabilities = fitted.predict_proba(X_fold_valid)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)

            fold_metrics.append({
                "precision": precision_score(
                    y_fold_valid, predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_fold_valid, predictions, zero_division=0
                ),
                "f1": f1_score(
                    y_fold_valid, predictions, zero_division=0
                ),
                "pr_auc": average_precision_score(
                    y_fold_valid, probabilities
                ),
                "roc_auc": roc_auc_score(
                    y_fold_valid, probabilities
                ),
            })

        frame = pd.DataFrame(fold_metrics)

        results.append({
            "model": name,
            "mean_precision": frame["precision"].mean(),
            "mean_recall": frame["recall"].mean(),
            "mean_f1": frame["f1"].mean(),
            "mean_pr_auc": frame["pr_auc"].mean(),
            "std_pr_auc": frame["pr_auc"].std(ddof=1),
            "mean_roc_auc": frame["roc_auc"].mean(),
        })

        print(
            f"{name}: mean PR-AUC={frame['pr_auc'].mean():.4f}, "
            f"SD={frame['pr_auc'].std(ddof=1):.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        "mean_pr_auc", ascending=False
    ).reset_index(drop=True)

    selected_name = results_df.loc[0, "model"]

    return results_df, selected_name, candidates
def verify_binary_metrics(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    precision_manual = tp / (tp + fp) if (tp + fp) else 0.0
    recall_manual = tp / (tp + fn) if (tp + fn) else 0.0

    f1_manual = (
        2 * precision_manual * recall_manual
        / (precision_manual + recall_manual)
        if (precision_manual + recall_manual)
        else 0.0
    )

    precision_sklearn = precision_score(
        y_true, predictions, zero_division=0
    )
    recall_sklearn = recall_score(
        y_true, predictions, zero_division=0
    )
    f1_sklearn = f1_score(
        y_true, predictions, zero_division=0
    )

    assert np.isclose(precision_manual, precision_sklearn)
    assert np.isclose(recall_manual, recall_sklearn)
    assert np.isclose(f1_manual, f1_sklearn)

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": precision_sklearn,
        "recall": recall_sklearn,
        "f1": f1_sklearn,
    }
def evaluate_logistic_baselines(X_train, X_test, y_train, y_test):
    results = []

    models = {
        "Default Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=SEED,
        ),
        "Class-Weighted Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED,
        ),
    }

    for name, model in models.items():
        pipeline = make_model_pipeline(
            model,
            preprocessing="linear",
        )

        pipeline.fit(X_train, y_train)

        probabilities = pipeline.predict_proba(X_test)[:, 1]
        metrics = verify_binary_metrics(y_test, probabilities)

        results.append({
            "name": name,
            **metrics,
            "roc_auc": roc_auc_score(y_test, probabilities),
            "pr_auc": average_precision_score(y_test, probabilities),
        })

    return results
def show_five_test_predictions(X_train, X_test, y_train, y_test):
    model = make_model_pipeline(
        LogisticRegression(max_iter=3000, random_state=SEED),
        preprocessing="linear",
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    sample = pd.DataFrame({
        "order_id": X_test["order_id"].iloc[:5].values,
        "actual_cancelled": y_test.iloc[:5].values,
        "predicted_cancelled": predictions[:5],
        "cancellation_probability": probabilities[:5],
    })

    return sample
def evaluate_decision_trees(X_train, X_test, y_train, y_test):
    tree_results = []
    report_lines = ["## Decision Tree analysis", ""]

    configurations = {
        "Unpruned Decision Tree": DecisionTreeClassifier(
            criterion="gini",
            random_state=SEED,
        ),
        "Pruned Decision Tree": DecisionTreeClassifier(
            criterion="gini",
            max_depth=4,
            min_samples_leaf=20,
            random_state=SEED,
        ),
    }

    for name, classifier in configurations.items():
        pipeline = make_model_pipeline(
            classifier,
            preprocessing="tree",
        )

        pipeline.fit(X_train, y_train)

        train_probabilities = pipeline.predict_proba(X_train)[:, 1]
        test_probabilities = pipeline.predict_proba(X_test)[:, 1]

        train_pr_auc = average_precision_score(
            y_train, train_probabilities
        )
        test_pr_auc = average_precision_score(
            y_test, test_probabilities
        )

        tree_results.append({
            "model": name,
            "train_pr_auc": train_pr_auc,
            "test_pr_auc": test_pr_auc,
            "train_test_gap": train_pr_auc - test_pr_auc,
        })

        report_lines.extend([
            f"### {name}",
            "",
            f"- Training PR-AUC: {train_pr_auc:.6f}",
            f"- Test PR-AUC: {test_pr_auc:.6f}",
            f"- Train-test PR-AUC gap: {train_pr_auc - test_pr_auc:.6f}",
            "",
        ])

        if name == "Unpruned Decision Tree":
            root_impurity = pipeline.named_steps["model"].tree_.impurity[0]

            class_proportions = y_train.value_counts(normalize=True)
            manual_gini = 1 - sum(
                proportion ** 2
                for proportion in class_proportions
            )

            assert abs(manual_gini - root_impurity) < 1e-9

            report_lines.extend([
                f"- Library root Gini impurity: {root_impurity:.10f}",
                f"- Manually calculated root Gini: {manual_gini:.10f}",
                "",
            ])

        else:
            feature_names = (
                pipeline.named_steps["preprocessor"]
                .get_feature_names_out()
            )

            rules = export_text(
                pipeline.named_steps["model"],
                feature_names=list(feature_names),
                max_depth=4,
            )

            report_lines.extend([
                "Pruned tree rules:",
                "",
                "```text",
                rules,
                "```",
                "",
            ])

    return pd.DataFrame(tree_results), report_lines
def optimise_threshold(X_train, y_train, selected_pipeline):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    oof_probabilities = cross_val_predict(
        clone(selected_pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    cost_results = []

    total_orders = len(y_train)

    for threshold in thresholds:
        predictions = (oof_probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_train,
            predictions,
            labels=[0, 1],
        ).ravel()

        cost_per_1000 = (
            (120 * fn + 15 * fp) / total_orders
        ) * 1000

        cost_results.append({
            "threshold": float(threshold),
            "false_negatives": int(fn),
            "false_positives": int(fp),
            "cost_per_1000": float(cost_per_1000),
        })

    cost_df = pd.DataFrame(cost_results)

    # Deterministic tie-break: choose the threshold closest to 0.50.
    best = cost_df.sort_values(
        ["cost_per_1000"],
        ascending=True,
    ).copy()

    minimum_cost = best["cost_per_1000"].min()
    tied = best[best["cost_per_1000"] == minimum_cost]
    selected_threshold = float(
        tied.iloc[(tied["threshold"] - 0.50).abs().argmin()]["threshold"]
    )

    return selected_threshold, oof_probabilities, cost_df
def evaluate_selected_threshold(
    X_train,
    X_test,
    y_train,
    y_test,
    selected_pipeline,
    threshold,
):
    final_pipeline = clone(selected_pipeline)
    final_pipeline.fit(X_train, y_train)

    test_probabilities = final_pipeline.predict_proba(X_test)[:, 1]

    results = {}

    for label, cutoff in [
        ("Default threshold 0.50", 0.50),
        ("Optimised threshold", threshold),
    ]:
        predictions = (test_probabilities >= cutoff).astype(int)

        metrics = verify_binary_metrics(
            y_test,
            test_probabilities,
            threshold=cutoff,
        )

        tn, fp, fn, tp = (
            metrics["tn"],
            metrics["fp"],
            metrics["fn"],
            metrics["tp"],
        )

        cost_per_1000 = (
            (120 * fn + 15 * fp) / len(y_test)
        ) * 1000

        results[label] = {
            **metrics,
            "threshold": cutoff,
            "cost_per_1000": cost_per_1000,
            "pr_auc": average_precision_score(
                y_test, test_probabilities
            ),
            "roc_auc": roc_auc_score(
                y_test, test_probabilities
            ),
        }

    return final_pipeline, test_probabilities, results
def run_shap_analysis(X_train, X_test, y_train, y_test):
    import shap

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=negative_count / positive_count,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )

    pipeline = make_model_pipeline(
        xgb_model,
        preprocessing="tree",
    )
    pipeline.fit(X_train, y_train)

    feature_builder = pipeline.named_steps["features"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["model"]

    X_test_features = feature_builder.transform(X_test)
    X_test_transformed = preprocessor.transform(X_test_features)

    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(X_test_transformed)

    shap_values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    if base_values.ndim == 2:
        base_values = base_values[:, 1]

    if base_values.ndim == 0:
        base_values = np.repeat(base_values, len(X_test))

    raw_predictions = classifier.predict(
        X_test_transformed,
        output_margin=True,
    )

    reconstructed = base_values + shap_values.sum(axis=1)

    max_additivity_error = float(
        np.max(np.abs(reconstructed - raw_predictions))
    )
    assert max_additivity_error < 1e-4

    global_importance = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values(
        "mean_abs_shap", ascending=False
    ).reset_index(drop=True)

    risk_probabilities = classifier.predict_proba(
        X_test_transformed
    )[:, 1]

    selected_indices = [
        int(np.argmax(risk_probabilities)),
        int(np.argsort(risk_probabilities)[len(risk_probabilities) // 2]),
        int(np.argmin(risk_probabilities)),
    ]

    order_explanations = []

    for label, index in zip(
        ["Highest risk", "Near-median risk", "Lowest risk"],
        selected_indices,
    ):
        contributions = pd.DataFrame({
            "feature": feature_names,
            "shap_value": shap_values[index],
        })

        contributions["absolute_shap"] = (
            contributions["shap_value"].abs()
        )

        top_three = contributions.nlargest(
            3, "absolute_shap"
        )

        order_explanations.append({
            "label": label,
            "test_index": index,
            "order_id": X_test.iloc[index]["order_id"],
            "actual_cancelled": int(y_test.iloc[index]),
            "predicted_probability": float(
                risk_probabilities[index]
            ),
            "base_value": float(base_values[index]),
            "raw_output": float(raw_predictions[index]),
            "top_features": top_three[
                ["feature", "shap_value"]
            ].to_dict("records"),
        })

    return (
        global_importance,
        order_explanations,
        max_additivity_error,
    )
def save_artifacts(final_pipeline, threshold, threshold_results):
    joblib.dump(final_pipeline, FINAL_MODEL_PATH)

    threshold_data = {
        "selected_threshold": float(threshold),
        "selection_method": "5-fold out-of-fold training probabilities",
        "cost_function": (
            "(120 * false_negatives + 15 * false_positives) "
            "/ number_of_orders * 1000"
        ),
        "false_negative_cost_inr": 120,
        "false_positive_cost_inr": 15,
        "threshold_comparison": threshold_results,
    }

    with open(THRESHOLD_PATH, "w", encoding="utf-8") as file:
        json.dump(threshold_data, file, indent=4)

    model_hash = hashlib.sha256(
        FINAL_MODEL_PATH.read_bytes()
    ).hexdigest()

    model_size_mb = FINAL_MODEL_PATH.stat().st_size / (1024 * 1024)

    assert model_size_mb < 25, (
        f"Cancellation model exceeds 25 MB: {model_size_mb:.2f} MB"
    )

    return model_hash, model_size_mb
def write_report(
    report_lines,
    cv_results,
    selected_name,
    logistic_results,
    five_predictions,
    tree_results,
    threshold,
    threshold_costs,
    threshold_test_results,
    global_shap,
    order_explanations,
    additivity_error,
    model_hash,
    model_size_mb,
):
    lines = list(report_lines)

    lines.extend([
        "## Logistic Regression test evaluation",
        "",
    ])

    for result in logistic_results:
        lines.extend([
            f"### {result['name']}",
            "",
            f"- Confusion matrix: TN={result['tn']}, FP={result['fp']}, "
            f"FN={result['fn']}, TP={result['tp']}",
            f"- Precision: {result['precision']:.6f}",
            f"- Recall: {result['recall']:.6f}",
            f"- F1: {result['f1']:.6f}",
            f"- ROC-AUC: {result['roc_auc']:.6f}",
            f"- PR-AUC: {result['pr_auc']:.6f}",
            "",
        ])

    lines.extend([
        "### Five test-order predictions",
        "",
        five_predictions.to_markdown(index=False),
        "",
        "## Five-model stratified cross-validation comparison",
        "",
        cv_results.to_markdown(index=False, floatfmt=".6f"),
        "",
        f"Selected model by mean CV PR-AUC: **{selected_name}**",
        "",
    ])

    if len(cv_results) > 1:
        top = cv_results.iloc[0]
        second = cv_results.iloc[1]
        lines.append(
            f"Top-model PR-AUC difference: "
            f"{top['mean_pr_auc'] - second['mean_pr_auc']:.6f}. "
            f"Top-model fold PR-AUC standard deviation: "
            f"{top['std_pr_auc']:.6f}."
        )
        if (
            top["mean_pr_auc"] - second["mean_pr_auc"]
            < top["std_pr_auc"]
        ):
            lines.append(
                "The leading approaches are within one standard deviation "
                "of the leading model's fold PR-AUC; this is a near-tie."
            )
        lines.append("")

    lines.extend([
        "## Decision Tree comparison",
        "",
        tree_results.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Operating threshold optimisation",
        "",
        f"- Selected threshold from OOF training probabilities: {threshold:.2f}",
        f"- Minimum OOF cost per 1,000 orders: "
        f"INR {threshold_costs['cost_per_1000'].min():.2f}",
        "",
        pd.DataFrame(threshold_test_results).T.to_markdown(
            floatfmt=".6f"
        ),
        "",
        "## SHAP explainability (XGBoost)",
        "",
        f"- Maximum raw-margin additivity error: {additivity_error:.10f}",
        "",
        "### Global top five features",
        "",
        global_shap.head(5).to_markdown(index=False, floatfmt=".6f"),
        "",
        "### Three test-order explanations",
        "",
    ])

    for explanation in order_explanations:
        lines.extend([
            f"#### {explanation['label']}",
            "",
            f"- Order ID: {explanation['order_id']}",
            f"- Actual cancellation: {explanation['actual_cancelled']}",
            f"- Predicted cancellation probability: "
            f"{explanation['predicted_probability']:.6f}",
            f"- SHAP base value (raw margin): "
            f"{explanation['base_value']:.6f}",
            f"- Reconstructed raw output: {explanation['raw_output']:.6f}",
            "- Top feature contributions:",
        ])

        for feature in explanation["top_features"]:
            lines.append(
                f"  - `{feature['feature']}`: "
                f"{feature['shap_value']:+.6f}"
            )

        lines.extend([
            "",
            "Operational interpretation: Review the order's strongest "
            "risk drivers before dispatch; a positive SHAP contribution "
            "raises the model's cancellation-risk score, while a negative "
            "contribution lowers it.",
            "",
        ])

    lines.extend([
        "## Saved model artifact",
        "",
        f"- Model: `{FINAL_MODEL_PATH.relative_to(ROOT)}`",
        f"- Size: {model_size_mb:.4f} MB",
        f"- SHA-256: `{model_hash}`",
        f"- Threshold file: `{THRESHOLD_PATH.relative_to(ROOT)}`",
        "",
    ])

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
def main():
    print("Loading cancellation data...")
    X_train, X_test, y_train, y_test = load_data()

    report_lines = class_diagnostics(y_train, y_test)

    print("Running leakage demonstration...")
    report_lines.extend(
        leakage_demonstration(X_train, X_test, y_train, y_test)
    )

    print("Evaluating Logistic Regression baselines...")
    logistic_results = evaluate_logistic_baselines(
        X_train, X_test, y_train, y_test
    )

    print("Generating five test-order predictions...")
    five_predictions = show_five_test_predictions(
        X_train, X_test, y_train, y_test
    )

    print("Comparing five candidate models using stratified CV...")
    cv_results, selected_name, candidates = compare_candidates(
        X_train, y_train
    )

    selected_pipeline = candidates[selected_name]

    print("Evaluating Decision Trees...")
    tree_results, tree_report_lines = evaluate_decision_trees(
        X_train, X_test, y_train, y_test
    )
    report_lines.extend(tree_report_lines)

    print("Optimising the operating threshold using OOF probabilities...")
    threshold, oof_probabilities, threshold_costs = optimise_threshold(
        X_train, y_train, selected_pipeline
    )

    print(f"Selected threshold: {threshold:.2f}")

    print("Evaluating the selected threshold on the test set...")
    final_pipeline, test_probabilities, threshold_test_results = (
        evaluate_selected_threshold(
            X_train,
            X_test,
            y_train,
            y_test,
            selected_pipeline,
            threshold,
        )
    )

    print("Running SHAP analysis...")
    (
        global_shap,
        order_explanations,
        additivity_error,
    ) = run_shap_analysis(
        X_train, X_test, y_train, y_test
    )

    print("Saving model and threshold artifacts...")
    model_hash, model_size_mb = save_artifacts(
        final_pipeline,
        threshold,
        threshold_costs.to_dict("records"),
    )

    print("Writing cancellation risk report...")
    write_report(
        report_lines,
        cv_results,
        selected_name,
        logistic_results,
        five_predictions,
        tree_results,
        threshold,
        threshold_costs,
        threshold_test_results,
        global_shap,
        order_explanations,
        additivity_error,
        model_hash,
        model_size_mb,
    )

    print("\nCANCELLATION MODEL RUN COMPLETE")
    print("Selected model:", selected_name)
    print("Selected threshold:", threshold)
    print("Model size (MB):", round(model_size_mb, 4))
    print("Report:", REPORT_PATH)
    print("Model:", FINAL_MODEL_PATH)
    print("Threshold:", THRESHOLD_PATH)


if __name__ == "__main__":
    main()
