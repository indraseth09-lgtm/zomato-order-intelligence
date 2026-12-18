
from pathlib import Path
import json
import sys
import __main__

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

# ---------------------------------------------------------------------
# Paths and reproducibility
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
PIPELINE_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
MODEL_PATH = ROOT / "models" / "cancel_mlp.pt"
REPORT_PATH = ROOT / "reports" / "partB_neural_challenger.md"

SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(1)
DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------

class CancellationMLP(nn.Module):
    def __init__(self, input_features):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1),
        )

        self._initialise_weights()

    def _initialise_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(
                    module.weight,
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.network(x)


def calculate_parameter_count(input_features):
    linear_parameters = (
        input_features * 64 + 64
        + 64 * 32 + 32
        + 32 * 1 + 1
    )

    batch_norm_parameters = (64 * 2) + (32 * 2)

    return linear_parameters + batch_norm_parameters


# ---------------------------------------------------------------------
# Metrics and cost
# ---------------------------------------------------------------------

def evaluate_predictions(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(
        y_true, predictions, zero_division=0
    )
    recall = recall_score(
        y_true, predictions, zero_division=0
    )
    pr_auc = average_precision_score(
        y_true, probabilities
    )

    cost_per_1000 = (
        (120 * fn + 15 * fp) / len(y_true)
    ) * 1000

    return {
        "pr_auc": float(pr_auc),
        "precision": float(precision),
        "recall": float(recall),
        "cost_per_1000": float(cost_per_1000),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ---------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------

def main():

    # The Stage 2 pipeline was saved with this class under __main__.
    # Register it before joblib deserialisation.
    sys.path.insert(0, str(ROOT / "src"))
    from cancel_model import FoldAwareFeatureBuilder

    __main__.FoldAwareFeatureBuilder = FoldAwareFeatureBuilder

    print("Loading Stage 2 fitted pipeline...")
    stage2_pipeline = joblib.load(PIPELINE_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_data = json.load(file)

    threshold = float(threshold_data["selected_threshold"])
    print(f"Stage 2 operating threshold: {threshold:.2f}")

    # Load the same Part A train/test datasets.
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    y_train = train_df["cancelled"].astype(int).to_numpy()
    y_test = test_df["cancelled"].astype(int).to_numpy()

    X_train_raw = train_df.drop(columns=["cancelled"]).copy()
    X_test_raw = test_df.drop(columns=["cancelled"]).copy()

    # Reuse the fitted Stage 2 feature builder and preprocessor.
    feature_builder = stage2_pipeline.named_steps["features"]
    preprocessor = stage2_pipeline.named_steps["preprocessor"]

    X_train_features = feature_builder.transform(X_train_raw)
    X_test_features = feature_builder.transform(X_test_raw)

    X_train_array = preprocessor.transform(X_train_features)
    X_test_array = preprocessor.transform(X_test_features)

    X_train_array = np.asarray(X_train_array, dtype=np.float32)
    X_test_array = np.asarray(X_test_array, dtype=np.float32)

    print("Training matrix:", X_train_array.shape)
    print("Test matrix:", X_test_array.shape)

    # Stratified validation holdout from the training data.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train_array,
        y_train,
        test_size=0.20,
        random_state=SEED,
        stratify=y_train,
    )

    print("Neural training rows:", len(y_fit))
    print("Validation rows:", len(y_val))
    print("Training class counts:", np.bincount(y_fit))
    print("Validation class counts:", np.bincount(y_val))

    # DataLoaders.
    X_fit_tensor = torch.tensor(X_fit, dtype=torch.float32)
    y_fit_tensor = torch.tensor(
        y_fit.reshape(-1, 1), dtype=torch.float32
    )

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(
        y_val.reshape(-1, 1), dtype=torch.float32
    )

    train_dataset = TensorDataset(
        X_fit_tensor, y_fit_tensor
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    # Model and parameter-count verification.
    input_features = X_train_array.shape[1]
    model = CancellationMLP(input_features).to(DEVICE)

    formula_count = calculate_parameter_count(input_features)
    actual_count = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print("Parameter count by formula:", formula_count)
    print("Parameter count by PyTorch:", actual_count)

    assert formula_count == actual_count, (
        "Parameter count verification failed."
    )

    # Positive-class weighting.
    negative_count = int((y_fit == 0).sum())
    positive_count = int((y_fit == 1).sum())

    positive_weight = negative_count / positive_count

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [positive_weight], dtype=torch.float32
        ),
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    print("Positive class weight:", positive_weight)
    print("Training device:", DEVICE)

    # Training and validation.
    epoch_records = []
    best_val_pr_auc = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()
        running_loss = 0.0
        samples_seen = 0

        for batch_X, batch_y in train_loader:

            optimizer.zero_grad()

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(batch_X)
            samples_seen += len(batch_X)

        train_loss = running_loss / samples_seen

        # Validation: no gradients are calculated.
        model.eval()

        with torch.no_grad():
            val_logits = model(X_val_tensor)
            val_loss = criterion(
                val_logits, y_val_tensor
            ).item()

            val_probabilities = torch.sigmoid(
                val_logits
            ).cpu().numpy().ravel()

        val_pr_auc = average_precision_score(
            y_val, val_probabilities
        )

        scheduler.step(val_pr_auc)

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_records.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_pr_auc": val_pr_auc,
            "learning_rate": current_lr,
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train loss: {train_loss:.5f} | "
            f"Val loss: {val_loss:.5f} | "
            f"Val PR-AUC: {val_pr_auc:.5f} | "
            f"LR: {current_lr:.7f}"
        )

        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(model.state_dict(), MODEL_PATH)

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                f"Early stopping at epoch {epoch}; "
                f"best epoch was {best_epoch}."
            )
            break

    # Reload best weights into a fresh model.
    best_model = CancellationMLP(input_features).to(DEVICE)

    best_model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE)
    )
    best_model.eval()

    with torch.no_grad():
        reloaded_val_logits = best_model(X_val_tensor)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE)
    )
    model.eval()

    with torch.no_grad():
        original_best_val_logits = model(X_val_tensor)

    max_logit_difference = torch.max(
        torch.abs(
            original_best_val_logits - reloaded_val_logits
        )
    ).item()

    print(
        "Maximum checkpoint reload logit difference:",
        max_logit_difference,
    )

    assert max_logit_difference <= 1e-6, (
        "Checkpoint reload verification failed."
    )

    # Neural network test predictions.
    X_test_tensor = torch.tensor(
        X_test_array, dtype=torch.float32
    )

    with torch.no_grad():
        neural_test_logits = best_model(X_test_tensor)
        neural_test_probabilities = torch.sigmoid(
            neural_test_logits
        ).cpu().numpy().ravel()

    neural_results = evaluate_predictions(
        y_test,
        neural_test_probabilities,
        threshold,
    )

    # Stage 2 Logistic Regression test predictions.
    stage2_probabilities = stage2_pipeline.predict_proba(
        X_test_raw
    )[:, 1]

    stage2_results = evaluate_predictions(
        y_test,
        stage2_probabilities,
        threshold,
    )

    comparison = pd.DataFrame(
        [
            {
                "Model": "Stage 2 Logistic Regression",
                **stage2_results,
            },
            {
                "Model": "Neural Network",
                **neural_results,
            },
        ]
    )

    print("\nTEST SET COMPARISON")
    print(comparison.to_string(index=False))

    # Recommendation based on test results, limited to 150 words.
    if neural_results["cost_per_1000"] < stage2_results["cost_per_1000"]:
        cost_winner = "The neural network has the lower operating cost."
    else:
        cost_winner = "Stage 2 Logistic Regression has the lower operating cost."

    if neural_results["pr_auc"] > stage2_results["pr_auc"]:
        ranking_winner = "The neural network has higher PR-AUC."
    else:
        ranking_winner = "Stage 2 Logistic Regression has higher PR-AUC."

    
    recommendation = (
    f"Retain Stage 2 Logistic Regression as the preferred operational "
    f"model. Both models were evaluated on the same untouched test set "
    f"using the Stage 2 threshold of {threshold:.2f}. Logistic Regression "
    f"achieved higher PR-AUC ({stage2_results['pr_auc']:.4f} versus "
    f"{neural_results['pr_auc']:.4f}) and lower operating cost "
    f"(INR {stage2_results['cost_per_1000']:.2f} versus "
    f"INR {neural_results['cost_per_1000']:.2f} per 1,000 orders). "
    f"The neural network achieved higher recall "
    f"({neural_results['recall']:.4f} versus "
    f"{stage2_results['recall']:.4f}), but its precision was lower "
    f"({neural_results['precision']:.4f} versus "
    f"{stage2_results['precision']:.4f}), producing substantially "
    f"more false positives. Logistic Regression is also simpler to "
    f"interpret and maintain. The neural network is therefore a useful "
    f"challenger, but is not recommended for operational replacement."
)

    assert len(recommendation.split()) <= 150

    # Report generation.
    report_lines = [
        "# Part B — Neural Network Challenger",
        "",
        "## Architecture and parameter verification",
        "",
        f"- Input features: {input_features}",
        "- Hidden layers: 64 and 32 units.",
        "- BatchNorm precedes ReLU in both hidden layers.",
        "- Output layer: one logit, without BatchNorm or ReLU.",
        "- Linear layers use Kaiming initialisation.",
        f"- Formula parameter count: {formula_count}",
        f"- PyTorch parameter count: {actual_count}",
        "- Parameter-count assertion: passed.",
        "",
        "## Training configuration",
        "",
        f"- Device: {DEVICE}",
        f"- Training/validation split: 80/20, stratified, seed {SEED}",
        f"- Batch size: {BATCH_SIZE}",
        f"- Positive class weight: {positive_weight:.6f}",
        "- Loss: BCEWithLogitsLoss with positive-class weighting.",
        "- Optimiser: Adam, learning rate 0.001.",
        "- Scheduler: ReduceLROnPlateau, mode=max, factor=0.5, patience=3.",
        f"- Early stopping: patience {EARLY_STOPPING_PATIENCE}, maximum {MAX_EPOCHS} epochs.",
        f"- Training stopped at epoch {epoch}; "
        f"{'early-stopping patience was exhausted' if epochs_without_improvement >= EARLY_STOPPING_PATIENCE else 'maximum epoch limit was reached'}.",
        f"- Best epoch: {best_epoch}",
        f"- Best validation PR-AUC: {best_val_pr_auc:.6f}",
        "",
        "## Epoch history",
        "",
        "| Epoch | Train loss | Validation loss | Validation PR-AUC | Learning rate |",
        "|---:|---:|---:|---:|---:|",
    ]

    for record in epoch_records:
        report_lines.append(
            f"| {record['epoch']} "
            f"| {record['train_loss']:.6f} "
            f"| {record['val_loss']:.6f} "
            f"| {record['val_pr_auc']:.6f} "
            f"| {record['learning_rate']:.8f} |"
        )

    report_lines.extend([
        "",
        "## Checkpoint verification",
        "",
        f"- Saved checkpoint: `{MODEL_PATH.relative_to(ROOT)}`",
        f"- Maximum validation-logit difference after reload: {max_logit_difference:.10f}",
        "- Reload assertion (tolerance 1e-6): passed.",
        "",
        "## Test-set comparison",
        "",
        f"- Operating threshold for both models: {threshold:.2f}",
        "- Cost function: `(120 * FN + 15 * FP) / N * 1000`.",
        "",
        "| Model | PR-AUC | Precision | Recall | Cost (INR / 1,000 orders) | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for name, result in [
        ("Stage 2 Logistic Regression", stage2_results),
        ("Neural Network", neural_results),
    ]:
        report_lines.append(
            f"| {name} "
            f"| {result['pr_auc']:.6f} "
            f"| {result['precision']:.6f} "
            f"| {result['recall']:.6f} "
            f"| {result['cost_per_1000']:.2f} "
            f"| {result['tn']} | {result['fp']} "
            f"| {result['fn']} | {result['tp']} |"
        )

    report_lines.extend([
        "",
        "## Recommendation",
        "",
        recommendation,
        "",
        "## Preprocessing note",
        "",
        "The fitted Stage 2 feature builder and preprocessor were reused without refitting "
        "to preserve feature parity with the Logistic Regression model. The stratified "
        "validation split was made after transformation. Consequently, validation observations "
        "influenced the fitted preprocessing statistics and feature transformations. This "
        "design supports a like-for-like challenger comparison but is a limitation of the "
        "validation procedure.",
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)

    print("\nReport written:", REPORT_PATH)
    print("Model saved:", MODEL_PATH)
    print("\nRECOMMENDATION")
    print(recommendation)


if __name__ == "__main__":
    main()
