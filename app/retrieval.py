
import json
import re
from pathlib import Path

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HELP_CENTER_PATH = PROJECT_ROOT / "data" / "help_center.json"
CHROMA_PATH = PROJECT_ROOT / "chroma_store"

COLLECTION_NAME = "help_center_policies"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K = 10
RRF_K = 60

_embedding_model = None
_reranker = None
_collection = None
_documents = None
_indexed_texts = None
_bm25 = None


def tokenize(text: str) -> list[str]:
    """Tokenise using the assignment-prescribed regular expression."""
    return re.findall(r"[a-z0-9]+", text.lower())


def load_retrieval_resources():
    """Load retrieval resources once and reuse them."""
    global _embedding_model
    global _reranker
    global _collection
    global _documents
    global _indexed_texts
    global _bm25

    if _documents is not None:
        return

    _documents = json.loads(
        HELP_CENTER_PATH.read_text(encoding="utf-8")
    )

    _indexed_texts = [
        f"{doc['doc_id']}: {doc['text']}"
        for doc in _documents
    ]

    _embedding_model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
        local_files_only=True,
    )

    _reranker = CrossEncoder(
        RERANKER_MODEL,
        device="cpu",
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    _collection = client.get_collection(
        name=COLLECTION_NAME
    )

    assert _collection.count() == len(_documents)

    tokenized_corpus = [
        tokenize(text)
        for text in _indexed_texts
    ]

    _bm25 = BM25Okapi(tokenized_corpus)


def _dense_ranked(question: str, top_k: int = TOP_K):
    load_retrieval_resources()

    query_vector = _embedding_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    assert query_vector.shape == (1, 384)
    assert abs(
        np.linalg.norm(query_vector[0]) - 1.0
    ) <= 1e-6

    results = _collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=min(top_k, len(_documents)),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    ranked = []

    for doc_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        ranked.append({
            "doc_id": doc_id,
            "document": document,
            "metadata": metadata,
            "score": 1.0 - float(distance),
        })

    return ranked


def _bm25_ranked(question: str, top_k: int = TOP_K):
    load_retrieval_resources()

    scores = _bm25.get_scores(tokenize(question))

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: (-scores[index], index),
    )

    ranked = []

    for index in ranked_indices:
        score = float(scores[index])

        # Exclude zero and negative scores.
        if score <= 0:
            continue

        doc = _documents[index]

        ranked.append({
            "doc_id": doc["doc_id"],
            "document": _indexed_texts[index],
            "metadata": {
                "category": doc["doc_id"].split("-")[1]
            },
            "score": score,
        })

        if len(ranked) == top_k:
            break

    return ranked


def dense_retrieval(question: str, top_k: int = TOP_K):
    """Retrieve policies using dense cosine similarity."""
    return _dense_ranked(question, top_k)


def bm25_retrieval(question: str, top_k: int = TOP_K):
    """Retrieve policies using BM25 keyword scores."""
    return _bm25_ranked(question, top_k)


def hybrid_rrf_retrieval(
    question: str,
    top_k: int = TOP_K,
):
    """Combine dense and BM25 rankings using RRF with k=60."""
    dense_results = _dense_ranked(question, TOP_K)
    bm25_results = _bm25_ranked(question, TOP_K)

    rrf_scores = {}

    for rank, result in enumerate(dense_results, start=1):
        doc_id = result["doc_id"]
        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0.0)
            + 1.0 / (RRF_K + rank)
        )

    for rank, result in enumerate(bm25_results, start=1):
        doc_id = result["doc_id"]
        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0.0)
            + 1.0 / (RRF_K + rank)
        )

    documents_by_id = {
        doc["doc_id"]: doc
        for doc in _documents
    }

    ranked_ids = sorted(
        rrf_scores,
        key=lambda doc_id: (
            -rrf_scores[doc_id],
            doc_id,
        ),
    )

    return [
        {
            "doc_id": doc_id,
            "document": (
                f"{doc_id}: "
                f"{documents_by_id[doc_id]['text']}"
            ),
            "metadata": {
                "category": doc_id.split("-")[1]
            },
            "score": rrf_scores[doc_id],
        }
        for doc_id in ranked_ids[:top_k]
    ]


def hybrid_reranked_retrieval(
    question: str,
    top_k: int = TOP_K,
):
    """Rerank the hybrid RRF top-10 using a cross-encoder."""
    candidates = hybrid_rrf_retrieval(
        question,
        top_k=TOP_K,
    )

    if not candidates:
        return []

    load_retrieval_resources()

    pairs = [
        (question, candidate["document"])
        for candidate in candidates
    ]

    scores = _reranker.predict(pairs)

    reranked = []

    for candidate, score in zip(candidates, scores):
        result = candidate.copy()
        result["score"] = float(score)
        reranked.append(result)

    reranked.sort(
        key=lambda result: (
            -result["score"],
            result["doc_id"],
        )
    )

    return reranked[:top_k]


RETRIEVERS = {
    "dense": dense_retrieval,
    "bm25": bm25_retrieval,
    "hybrid_rrf": hybrid_rrf_retrieval,
    "hybrid_reranked": hybrid_reranked_retrieval,
}
