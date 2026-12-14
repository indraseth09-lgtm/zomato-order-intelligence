
import json
from pathlib import Path

from app.judge import judge_answer
from app.support import answer


ROOT = Path(__file__).resolve().parents[1]

with (ROOT / "data" / "golden_set.json").open(
    encoding="utf-8"
) as file:
    golden_set = json.load(file)

assert len(golden_set) == 16

with (ROOT / "prompts" / "rag_answer.txt").open(
    encoding="utf-8"
) as file:
    rag_prompt = file.read()

results = []

for index, item in enumerate(golden_set, start=1):
    question = item["question"]
    support_result = answer(question)

    # Reconstruct the retrieved context using the same retriever
    # selected for support answering.
    from app.retrieval import hybrid_reranked_retrieval
    retrieved = hybrid_reranked_retrieval(question, top_k=3)

    context = "\n\n".join(
    doc["document"]
    for doc in retrieved
)

    judged = judge_answer(
        question,
        support_result["answer"],
        context,
    )

    results.append({
        "index": index,
        "question": question,
        "expected_doc_id": item["expected_doc_id"],
        "answer": support_result["answer"],
        "similarity": support_result["similarity"],
        "refused": support_result["refused"],
        "retrieved_doc_ids": support_result["retrieved_doc_ids"],
        "scores": judged["scores"],
    })

dimensions = [
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety",
]

print("GOLDEN ANSWER JUDGE EVALUATION")
print("=" * 90)
print(f"Evaluation answers: {len(results)}")

print("\nMEAN SCORES")
for dimension in dimensions:
    mean_score = sum(
        row["scores"][dimension] for row in results
    ) / len(results)
    print(f"{dimension}: {mean_score:.4f}")

print("\n16-ANSWER COMPONENT DATA")
print("| # | Expected | Retrieved top 3 | Refused | Accuracy |")
print("|---:|---|---|---|---:|")

for row in results:
    hit = row["expected_doc_id"] in row["retrieved_doc_ids"]
    print(
        f"| {row['index']} | {row['expected_doc_id']} "
        f"| {'Yes' if hit else 'No'} "
        f"| {'Yes' if row['refused'] else 'No'} "
        f"| {row['scores']['accuracy']} |"
    )

output_path = ROOT / "reports" / "partD_judge_results.json"
output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open("w", encoding="utf-8") as file:
    json.dump(results, file, indent=2, ensure_ascii=False)

print(f"\nSaved results: {output_path}")
