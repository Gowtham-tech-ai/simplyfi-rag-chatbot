import pandas as pd


def prepare_documents(file_path):

    df = pd.read_csv(file_path)

    required_columns = {"source_id", "question", "answer"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Dataset must contain source_id, question and answer columns."
        )

    documents = []

    for _, row in df.iterrows():

        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()

        if not question or not answer:
            continue

        # Text used for semantic retrieval
        embedding_text = question

        # Complete context passed to the LLM
        document_text = (
            f"Question: {question}\n"
            f"Answer: {answer}"
        )

        documents.append({
            "source_id": int(row["source_id"]),
            "embedding_text": embedding_text,
            "text": document_text
        })

    print("DOCUMENT PREPARATION REPORT")
    print("---------------------------")
    print(f"Total documents: {len(documents)}")

    return documents


if __name__ == "__main__":

    documents = prepare_documents(
        "data/cleaned_faq.csv"
    )

    print("\nFirst document for embedding:\n")
    print(documents[0]["embedding_text"])

    print("\nComplete document for LLM context:\n")
    print(documents[0]["text"])