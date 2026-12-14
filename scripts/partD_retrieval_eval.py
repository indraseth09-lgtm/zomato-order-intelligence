
import json
from pathlib import Path

from app.retrieval import RETRIEVERS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_set.json"

RETRIEVER_NAMES = [
    "dense",
    "bm25",
    "hybrid_rrf",
    "hybrid_reranked",
]


def reciprocal_rank(rank):
    return 1.0 / rank if rank is not None else 0.0


def main():
    golden_set = json.loads(
        GOLDEN_PATH.read_text(encoding="utf-8")
    )

    assert len(golden_set) == 16

    rows = []

    for index, item in enumerate(golden_set, start=1):
        question = item["question"]
        expected_doc_id = item["expected_doc_id"]

        row = {
            "question_number": index,
            "question": question,
            "expected_doc_id": expected_doc_id,
        }

        for name in RETRIEVER_NAMES:
            results = RETRIEVERS[name](question, top_k=10)

            ranks = [
                rank
                for rank, result in enumerate(results, start=1)
                if result["doc_id"] == expected_doc_id
            ]

            row[name] = ranks[0] if ranks else None

        rows.append(row)

        print(
            f"Evaluated question {index}/{len(golden_set)}",
            flush=True,
        )

    print("\nEXPECTED DOCUMENT RANKS")
    print(
        "| # | Expected document | Dense | BM25 | "
        "Hybrid RRF | Hybrid reranked |"
    )
    print(
        "|---:|---|---:|---:|---:|---:|"
    )

    for row in rows:
        values = []

        for name in RETRIEVER_NAMES:
            rank = row[name]
            values.append(str(rank) if rank is not None else "miss")

        print(
            f"| {row['question_number']} "
            f"| {row['expected_doc_id']} "
            f"| " + " | ".join(values) + " |"
        )

    print("\nRETRIEVAL METRICS")

    for name in RETRIEVER_NAMES:
        hit_count = sum(
            row[name] is not None and row[name] <= 3
            for row in rows
        )

        hit_rate = hit_count / len(rows)

        mrr = sum(
            reciprocal_rank(row[name])
            for row in rows
        ) / len(rows)

        print(
            f"{name}: "
            f"Hit Rate@3={hit_rate:.4f} "
            f"({hit_count}/{len(rows)}), "
            f"MRR={mrr:.4f}"
        )

    print("\nEXPECTED DOCUMENTS OUTSIDE TOP 3")

    for row in rows:
        outside = [
            name
            for name in RETRIEVER_NAMES
            if row[name] is None or row[name] > 3
        ]

        if outside:
            print(
                f"Question {row['question_number']} "
                f"({row['expected_doc_id']}): "
                + ", ".join(
                    f"{name}={row[name] if row[name] is not None else 'miss'}"
                    for name in outside
                )
            )

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
