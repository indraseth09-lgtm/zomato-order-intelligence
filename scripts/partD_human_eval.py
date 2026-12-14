
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

HUMAN_SCORES = {
    1: 2,
    2: 5,
    3: 4,
    4: 2,
    5: 1,
    12: 5,
    14: 5,
    16: 2,
}

with (ROOT / "reports" / "partD_judge_results.json").open(
    encoding="utf-8"
) as file:
    results = json.load(file)

comparisons = []

for row in results:
    index = row["index"]

    if index not in HUMAN_SCORES:
        continue

    human = HUMAN_SCORES[index]
    judge = row["scores"]["accuracy"]
    difference = abs(human - judge)

    comparisons.append({
        "answer_index": index,
        "expected_doc_id": row["expected_doc_id"],
        "human_accuracy": human,
        "judge_accuracy": judge,
        "absolute_difference": difference,
        "within_one_point": difference <= 1,
    })

assert len(comparisons) == 8
assert all(1 <= row["human_accuracy"] <= 5 for row in comparisons)

mad = sum(
    row["absolute_difference"] for row in comparisons
) / len(comparisons)

within_one = sum(
    row["within_one_point"] for row in comparisons
) / len(comparisons)

print("HUMAN VS JUDGE EVALUATION")
print(f"Human-rated answers: {len(comparisons)}")
print(f"Mean absolute difference: {mad:.4f}")
print(f"Within one point: {within_one:.4%}")

output_path = ROOT / "reports" / "partD_human_eval.json"

with output_path.open("w", encoding="utf-8") as file:
    json.dump(comparisons, file, indent=2)

print(f"Saved: {output_path}")
