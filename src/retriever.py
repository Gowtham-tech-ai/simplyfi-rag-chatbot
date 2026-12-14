import faiss
import json
import re
import numpy as np

from rank_bm25 import BM25Okapi
from src.embeddings import load_embedding_model


FALLBACK_RESPONSE = (
    "I could not find this information "
    "in the provided dataset."
)

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "do", "does", "did", "how", "what", "when",
    "where", "who", "why", "which", "can", "could",
    "would", "should", "i", "my", "me", "we",
    "you", "your", "at", "in", "on", "for",
    "to", "of", "and", "or", "with", "from",
    "about", "as", "it", "this", "that", "have",
    "has", "had", "be", "been", "being"
}


def tokenize(text):
    """Tokenize text and remove common stopwords."""

    tokens = re.findall(
        r"\b[a-z0-9]+\b",
        text.lower()
    )

    return [
        token for token in tokens
        if token not in STOP_WORDS
    ]


def load_vector_store():
    """Load FAISS index, documents and BM25 index."""

    index = faiss.read_index(
        "vector_store/faq.index"
    )

    with open(
        "vector_store/documents.json",
        "r",
        encoding="utf-8"
    ) as file:

        documents = json.load(file)

    tokenized_corpus = [
        tokenize(document["text"])
        for document in documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    print(f"Loaded documents: {len(documents)}")
    print("FAISS and BM25 indexes loaded successfully!")

    return index, documents, bm25


def retrieve_documents(
    query,
    model,
    index,
    documents,
    bm25,
    top_k=3,
    threshold=0.35
):
    """Retrieve documents using weighted hybrid search."""

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    # 1. Semantic search
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    semantic_scores, semantic_indices = index.search(
        query_embedding,
        len(documents)
    )

    # 2. Keyword search
    keyword_scores = bm25.get_scores(query_tokens)

    keyword_indices = np.argsort(
        keyword_scores
    )[::-1]

    # 3. Weighted Reciprocal Rank Fusion
    rrf_constant = 60

    semantic_weight = 0.20
    keyword_weight = 0.80

    rrf_scores = {}

    semantic_rank_lookup = {}
    keyword_rank_lookup = {}

    for rank, idx in enumerate(
        semantic_indices[0],
        start=1
    ):

        if idx == -1:
            continue

        idx = int(idx)
        semantic_rank_lookup[idx] = rank

        rrf_scores[idx] = (
            rrf_scores.get(idx, 0)
            + semantic_weight / (rrf_constant + rank)
        )

    for rank, idx in enumerate(
        keyword_indices,
        start=1
    ):

        idx = int(idx)
        keyword_rank_lookup[idx] = rank

        rrf_scores[idx] = (
            rrf_scores.get(idx, 0)
            + keyword_weight / (rrf_constant + rank)
        )

    ranked_indices = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    # 4. Relevance filtering
    results = []

    for idx in ranked_indices:

        semantic_rank = semantic_rank_lookup.get(idx)

        semantic_score = 0.0

        if semantic_rank is not None:

            semantic_score = float(
                semantic_scores[0][semantic_rank - 1]
            )

        keyword_score = float(
            keyword_scores[idx]
        )

        semantic_match = semantic_score >= threshold

        keyword_match = keyword_score >= 5.0

        if not (semantic_match or keyword_match):
            continue

        results.append({
            "source_id": documents[idx]["source_id"],
            "score": semantic_score,
            "keyword_score": keyword_score,
            "rrf_score": float(rrf_scores[idx]),
            "text": documents[idx]["text"]
        })

        if len(results) >= top_k:
            break

    return results


if __name__ == "__main__":

    model = load_embedding_model()

    index, documents, bm25 = load_vector_store()

    query = input("\nAsk a question: ")

    results = retrieve_documents(
        query,
        model,
        index,
        documents,
        bm25,
        top_k=3
    )

    print("\nHYBRID RETRIEVAL RESULTS")
    print("------------------------")

    if not results:

        print(FALLBACK_RESPONSE)

    else:

        for result in results:

            print(f"\nSource ID: {result['source_id']}")
            print(f"Semantic Similarity: {result['score']:.4f}")
            print(f"BM25 Score: {result['keyword_score']:.4f}")
            print(f"RRF Score: {result['rrf_score']:.6f}")
            print(result["text"])