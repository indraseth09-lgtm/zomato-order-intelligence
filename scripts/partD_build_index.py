
import json
from pathlib import Path

import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HELP_CENTER_PATH = PROJECT_ROOT / "data" / "help_center.json"
CHROMA_PATH = PROJECT_ROOT / "chroma_store"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "help_center_policies"
EXPECTED_DIMENSION = 384


def main():
    documents = json.loads(
        HELP_CENTER_PATH.read_text(encoding="utf-8")
    )

    indexed_texts = [
        f"{doc['doc_id']}: {doc['text']}"
        for doc in documents
    ]

    # Keep complete policy statements intact.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=0,
    )
    chunks = splitter.create_documents(indexed_texts)

    assert len(chunks) == len(documents)
    assert all(
        doc["doc_id"] in chunk.page_content
        for doc, chunk in zip(documents, chunks)
    )

    chunk_texts = [chunk.page_content for chunk in chunks]

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
        local_files_only=True,
    )

    embeddings = model.encode(
        chunk_texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    # Validate embedding dimensions and unit norms.
    assert embeddings.shape == (
        len(documents),
        EXPECTED_DIMENSION,
    ), f"Unexpected embedding shape: {embeddings.shape}"

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.all(
        np.abs(norms - 1.0) <= 1e-6
    ), "Embedding vectors are not unit-normalised."

    # Extract the two-letter policy category from each ID.
    ids = [doc["doc_id"] for doc in documents]

    metadatas = []
    for doc in documents:
        parts = doc["doc_id"].split("-")
        assert len(parts) >= 2
        assert parts[0] == "ZPOL"
        assert len(parts[1]) == 2

        metadatas.append({
            "category": parts[1]
        })

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    existing_names = {
        collection.name
        for collection in client.list_collections()
    }

    # Rebuild only this dedicated collection.
    if COLLECTION_NAME in existing_names:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
    )

    collection.add(
        ids=ids,
        documents=chunk_texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )

    # Verify persisted collection.
    stored_count = collection.count()
    assert stored_count == len(documents)

    configuration = collection.configuration
    assert configuration["hnsw"]["space"] == "cosine"

    # Demonstrate metadata-filtered retrieval.
    refund_query = (
        "How long does a refund take for an order "
        "cancelled before restaurant acceptance?"
    )

    query_embedding = model.encode(
        [refund_query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    assert query_embedding.shape == (
        1,
        EXPECTED_DIMENSION,
    )
    assert abs(
        np.linalg.norm(query_embedding[0]) - 1.0
    ) <= 1e-6

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=5,
        where={"category": "RF"},
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    print("\nINDEX BUILD SUMMARY")
    print("Source documents:", len(documents))
    print("Indexed documents:", len(indexed_texts))
    print("Generated chunks:", len(chunks))
    print("Collection count:", stored_count)
    print("Embedding shape:", embeddings.shape)
    print("Maximum policy length:", max(
        len(doc["text"]) for doc in documents
    ))
    print("Maximum indexed length:", max(
        len(text) for text in indexed_texts
    ))
    print("Embedding dimension check: PASS")
    print("Unit norm check:", bool(
        np.all(np.abs(norms - 1.0) <= 1e-6)
    ))
    print("Cosine distance configuration:", configuration["hnsw"]["space"])

    print("\nREFUND-ONLY FILTERED QUERY")
    for doc_id, metadata, distance in zip(
        results["ids"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print(
            f"{doc_id} | category={metadata['category']} "
            f"| distance={distance:.6f} "
            f"| similarity={1 - distance:.6f}"
        )


if __name__ == "__main__":
    main()
