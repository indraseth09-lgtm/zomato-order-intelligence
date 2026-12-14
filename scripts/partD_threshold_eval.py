
import json
from pathlib import Path

from app.support import answer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

golden = json.loads(
    (PROJECT_ROOT / "data" / "golden_set.json").read_text(
        encoding="utf-8"
    )
)

oos = json.loads(
    (PROJECT_ROOT / "data" / "oos_questions.json").read_text(
        encoding="utf-8"
    )
)

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

assert len(golden) == 16
assert len(oos) == 8

# Generate each answer once. Threshold decisions are then evaluated
# against the same dense cosine similarity for every threshold.
golden_results = [
    {
        "question": item["question"],
        "expected_doc_id": item["expected_doc_id"],
        "result": answer(item["question"], threshold=0.0),
    }
    for item in golden
]

oos_results = [
    {
        "question": item["question"],
        "domain": item["domain"],
        "result": answer(item["question"], threshold=0.0),
    }
    for item in oos
]

print("GOLDEN QUESTION SIMILARITIES")
for item in golden_results:
    print(
        item["expected_doc_id"],
        round(item["result"]["similarity"], 4),
    )

print("\nOOS QUESTION SIMILARITIES")
for item in oos_results:
    print(
        item["domain"],
        item["question"],
        round(item["result"]["similarity"], 4),
    )

print("\nTHRESHOLD SWEEP")
print(
    f"{'Threshold':<12}"
    f"{'Golden answered':<20}"
    f"{'OOS refused':<16}"
    f"{'Combined correct':<18}"
)

for threshold in THRESHOLDS:
    golden_answered = sum(
        item["result"]["similarity"] >= threshold
        for item in golden_results
    )

    oos_refused = sum(
        item["result"]["similarity"] < threshold
        for item in oos_results
    )

    golden_share = golden_answered / len(golden_results)
    oos_share = oos_refused / len(oos_results)
    combined = (
        golden_answered + oos_refused
    ) / (len(golden_results) + len(oos_results))

    print(
        f"{threshold:<12.2f}"
        f"{golden_share:<20.4f}"
        f"{oos_share:<16.4f}"
        f"{combined:<18.4f}"
    )

    print(
        f"  Counts: golden {golden_answered}/16; "
        f"OOS {oos_refused}/8; "
        f"combined {golden_answered + oos_refused}/24"
    )