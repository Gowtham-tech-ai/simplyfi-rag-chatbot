from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.document_builder import prepare_documents


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model():

    print("Loading Sentence Transformer model...", flush=True)

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully!", flush=True)

    return model


def generate_embeddings(documents, model):

    texts = [
        document["embedding_text"]
        for document in documents
    ]

    if not texts:
        raise ValueError("No documents available for embedding.")

    embeddings = model.encode(
        texts,
        batch_size=16,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    print("\nEMBEDDING REPORT")
    print("----------------")
    print(f"Total documents: {len(texts)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Vector dimensions: {embeddings.shape[1]}")

    return embeddings


def main():

    documents = prepare_documents(
        "data/cleaned_faq.csv"
    )

    model = load_embedding_model()

    embeddings = generate_embeddings(
        documents,
        model
    )

    output_path = Path("data/faq_embeddings.npy")

    np.save(output_path, embeddings)

    print(
        f"\nEmbeddings saved successfully: {output_path}"
    )


if __name__ == "__main__":
    main()
