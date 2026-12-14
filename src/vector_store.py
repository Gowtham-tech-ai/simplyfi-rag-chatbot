import faiss
import numpy as np
import json
from pathlib import Path


def create_vector_index(embeddings):

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    dimension = embeddings.shape[1]

    # Create cosine similarity-compatible index
    index = faiss.IndexFlatIP(dimension)

    # Add normalized embeddings
    index.add(embeddings)

    print("\nFAISS INDEX REPORT")
    print("------------------")
    print(f"Vector dimensions: {dimension}")
    print(f"Total indexed documents: {index.ntotal}")

    return index


def save_vector_index(index, documents):

    Path("vector_store").mkdir(exist_ok=True)

    faiss.write_index(
        index,
        "vector_store/faq.index"
    )

    with open(
        "vector_store/documents.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            documents,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("FAISS index saved successfully!")
    print("Documents metadata saved successfully!")


if __name__ == "__main__":

    from src.document_builder import prepare_documents

    embeddings = np.load(
        "data/faq_embeddings.npy"
    )

    documents = prepare_documents(
        "data/cleaned_faq.csv"
    )

    index = create_vector_index(embeddings)

    save_vector_index(index, documents)
