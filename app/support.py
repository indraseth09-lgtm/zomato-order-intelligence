
import torch

from app.retrieval import (
    dense_retrieval,
    hybrid_reranked_retrieval,
)
from app.triage import load_generator


PROJECT_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
RAG_PROMPT_PATH = PROJECT_ROOT / "prompts" / "rag_answer.txt"

REFUSAL = (
    "I don't have information about that. "
    "Please contact support."
)

DEFAULT_THRESHOLD = 0.25


def answer(question: str, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """
    Generate a policy-grounded answer.

    The dense top similarity controls the OOS guardrail.
    Hybrid reranked retrieval supplies the answer context.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    # Independently calculate dense cosine similarity for the guardrail.
    dense_results = dense_retrieval(question, top_k=1)

    if not dense_results:
        return {
            "answer": REFUSAL,
            "similarity": 0.0,
            "refused": True,
            "retrieved_doc_ids": [],
        }

    top_similarity = float(dense_results[0]["score"])

    # Refuse questions below the selected similarity threshold.
    if top_similarity < threshold:
        return {
            "answer": REFUSAL,
            "similarity": top_similarity,
            "refused": True,
            "retrieved_doc_ids": [],
        }

    # Use the best-performing retriever for answer context.
    retrieved = hybrid_reranked_retrieval(question, top_k=3)

    if not retrieved:
        return {
            "answer": REFUSAL,
            "similarity": top_similarity,
            "refused": True,
            "retrieved_doc_ids": [],
        }

    context = "\n\n".join(
        item["document"] for item in retrieved
    )

    prompt_template = RAG_PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    prompt = (
        prompt_template
        .replace("{context}", context)
        .replace("{question}", question)
    )

    tokenizer, model = load_generator()

    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = output[
        0, inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

    return {
        "answer": response,
        "similarity": top_similarity,
        "refused": False,
        "retrieved_doc_ids": [
            item["doc_id"] for item in retrieved
        ],
    }