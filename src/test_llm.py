from src.llm import generate_answer

from src.retriever import (
    load_vector_store,
    retrieve_documents,
    FALLBACK_RESPONSE
)

from src.embeddings import load_embedding_model


def main():

    print("Initializing RAG chatbot...")

    # Load embedding model
    model = load_embedding_model()

    # Load FAISS, documents and BM25
    index, documents, bm25 = load_vector_store()

    print("\nRAG chatbot is ready!")

    while True:

        question = input("\nAsk a question (type 'exit' to quit): ")

        if question.strip().lower() in ["exit", "quit"]:
            print("Chatbot closed.")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        # Retrieve relevant documents
        results = retrieve_documents(
            question,
            model,
            index,
            documents,
            bm25,
            top_k=3
        )

        print("\nRETRIEVAL SOURCES")
        print("-----------------")

        if not results:

            print(FALLBACK_RESPONSE)
            continue

        for result in results:

            print(
                f"Source ID: {result['source_id']} | "
                f"Similarity: {result['score']:.4f} | "
                f"BM25: {result['keyword_score']:.4f}"
            )

        # Generate grounded answer
        answer = generate_answer(
            question,
            results
        )

        print("\nCHATBOT ANSWER")
        print("--------------")
        print(answer)


if __name__ == "__main__":
    main()