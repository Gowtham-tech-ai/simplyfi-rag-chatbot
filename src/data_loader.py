import pandas as pd
from pathlib import Path


def load_dataset(file_path):
    """Load and validate the FAQ CSV dataset."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    required_columns = {"question", "answer"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Dataset must contain question and answer columns."
        )

    print("Dataset loaded successfully!")
    print(f"Total records: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    return df


if __name__ == "__main__":
    dataset = load_dataset("data/faq_data_cleaned.csv")
    print(dataset.head())