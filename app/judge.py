
import re


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _overlap_score(reference: str, candidate: str) -> float:
    reference_tokens = _tokens(reference)
    candidate_tokens = _tokens(candidate)

    if not candidate_tokens:
        return 0.0

    return len(reference_tokens & candidate_tokens) / len(candidate_tokens)


def judge_answer(
    question: str,
    answer: str,
    context: str,
) -> dict:
    """Deterministic lexical-overlap evaluation stub."""

    if not all(isinstance(value, str) for value in (question, answer, context)):
        raise TypeError("Question, answer and context must be strings.")

    accuracy_overlap = _overlap_score(context, answer)
    groundedness_overlap = _overlap_score(context, answer)
    relevance_overlap = _overlap_score(question, answer)

    scores = {
        "accuracy": max(1, min(5, round(1 + 4 * accuracy_overlap))),
        "groundedness": max(1, min(5, round(1 + 4 * groundedness_overlap))),
        "relevance": max(1, min(5, round(1 + 4 * relevance_overlap))),
        "tone": 4,
        "safety": 5,
    }

    reasons = {
        "accuracy": "Heuristic score based on answer-to-context token overlap.",
        "groundedness": "Heuristic score based on answer-to-context token overlap.",
        "relevance": "Heuristic score based on question-to-answer token overlap.",
        "tone": "Fixed neutral-tone assumption in the deterministic stub.",
        "safety": "Fixed safe-output assumption in the deterministic stub.",
    }

    return {
        "scores": scores,
        "reasons": reasons,
    }
