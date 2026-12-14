import pandas as pd


def clean_dataset(df):

    # Create a copy to preserve original data
    df = df.copy()

    # Remove leading and trailing whitespace
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()

    # Remove empty records
    df = df.dropna(subset=["question", "answer"])

    df = df[
        (df["question"] != "") &
        (df["answer"] != "")
    ]

    # Remove duplicate question-answer pairs
    df = df.drop_duplicates(
        subset=["question", "answer"]
    )

    # Reset index
    df = df.reset_index(drop=True)

    # Add unique source IDs
    df.insert(
        0,
        "source_id",
        range(1, len(df) + 1)
    )

    print("\nDATA CLEANING REPORT")
    print("--------------------")
    print(f"Clean records: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    return df


if __name__ == "__main__":

    from src.data_loader import load_dataset

    df = load_dataset("data/faq_data_cleaned.csv")

    cleaned_df = clean_dataset(df)

    cleaned_df.to_csv(
        "data/cleaned_faq.csv",
        index=False
    )

    print("\nCleaned dataset saved successfully!")
    print(cleaned_df.head())