from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from app.triage import classify_ticket


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TICKET_PATH = PROJECT_ROOT / "data" / "tickets.csv"

LABELS = [
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
]

FEW_SHOT_EXAMPLES = {
    "account": "want to delete my account please help",
    "delivery_delay": "still waiting for my order since long",
    "food_quality": "the food was cold and stale please help",
    "payment_failure": "payment failed twice on UPI please help",
    "refund": "I want my money back this is the third time",
    "wrong_item": "an item is missing from my bag please help",
}


def calculate_metrics(actual, predictions):
    total = len(actual)
    valid_count = sum(prediction is not None for prediction in predictions)
    invalid_count = total - valid_count

    correct = sum(
        truth == prediction
        for truth, prediction in zip(actual, predictions)
        if prediction is not None
    )

    accuracy = correct / total
    invalid_rate = invalid_count / total

    print(f"Tickets evaluated: {total}")
    print(f"Valid outputs: {valid_count}")
    print(f"Invalid outputs: {invalid_count}")
    print(f"Invalid output rate: {invalid_rate:.4f}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nPer-class precision and recall:")
    print("| Category | Support | Precision | Recall |")
    print("|---|---:|---:|---:|")

    for label in LABELS:
        tp = sum(
            truth == label and prediction == label
            for truth, prediction in zip(actual, predictions)
        )
        fp = sum(
            truth != label and prediction == label
            for truth, prediction in zip(actual, predictions)
        )
        support = sum(truth == label for truth in actual)
        fn = support - tp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0

        print(
            f"| {label} | {support} | "
            f"{precision:.4f} | {recall:.4f} |"
        )

    valid_pairs = [
        (truth, prediction)
        for truth, prediction in zip(actual, predictions)
        if prediction is not None
    ]

    matrix = confusion_matrix(
        [truth for truth, _ in valid_pairs],
        [prediction for _, prediction in valid_pairs],
        labels=LABELS,
    )

    print("\n6x6 confusion matrix (rows=actual, columns=predicted):")
    print("| Actual | " + " | ".join(LABELS) + " |")
    print("|---|" + "---:|" * len(LABELS))

    for label, row in zip(LABELS, matrix):
        print(
            f"| {label} | "
            + " | ".join(str(int(value)) for value in row)
            + " |"
        )

    invalid_by_class = {
        label: sum(
            truth == label and prediction is None
            for truth, prediction in zip(actual, predictions)
        )
        for label in LABELS
    }

    print("\nInvalid outputs by actual category:")
    for label, count in invalid_by_class.items():
        print(f"{label}: {count}")


def main():
    tickets = pd.read_csv(TICKET_PATH)

    evaluation = tickets.sample(100, random_state=42).copy()

    assert len(evaluation) == 100
    assert set(evaluation["category"].unique()) == set(LABELS)

    evaluation_texts = set(evaluation["text"].astype(str))

    assert len(FEW_SHOT_EXAMPLES) == 6
    assert set(FEW_SHOT_EXAMPLES.keys()) == set(LABELS)

    few_shot_prompt = (
        PROJECT_ROOT / "prompts" / "triage_few_shot.txt"
    ).read_text(encoding="utf-8")

    for category, example in FEW_SHOT_EXAMPLES.items():
        assert example in few_shot_prompt
        assert example not in evaluation_texts, (
            f"Few-shot text leakage detected for {category}: {example}"
        )

    print("Evaluation sample size:", len(evaluation))
    print("Distinct evaluation texts:", evaluation["text"].nunique())
    print("Few-shot text-disjointness: PASS")

    actual = evaluation["category"].astype(str).tolist()
    ticket_texts = evaluation["text"].astype(str).tolist()

    results = {}

    for prompt_name in [
        "triage_zero_shot.txt",
        "triage_few_shot.txt",
    ]:
        print("\n" + "=" * 75)
        print("PROMPT:", prompt_name)
        print("=" * 75, flush=True)

        predictions = []

        for index, ticket_text in enumerate(ticket_texts, start=1):
            try:
                prediction = classify_ticket(ticket_text, prompt_name)
            except Exception as exc:
                prediction = None
                print(
                    f"Ticket {index}: INVALID OUTPUT "
                    f"({type(exc).__name__}: {exc})",
                    flush=True,
                )

            predictions.append(prediction)

            if index % 10 == 0:
                print(
                    f"Processed {index}/100 tickets",
                    flush=True,
                )

        results[prompt_name] = predictions
        calculate_metrics(actual, predictions)

    print("\nEvaluation completed for both prompts.")


if __name__ == "__main__":
    main()