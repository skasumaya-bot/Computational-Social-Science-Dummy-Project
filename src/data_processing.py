from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "post_id",
    "date",
    "country",
    "platform",
    "topic",
    "text",
    "inflation_rate",
    "unemployment_rate",
    "policy_rate",
    "sentiment_score",
    "sentiment_label",
    "engagement",
}


def load_data(file_path: str | Path) -> pd.DataFrame:
    """
    Load the social-media dataset from a CSV file.

    Parameters
    ----------
    file_path : str or Path
        Path to the CSV dataset.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError(
            "The dataset is empty."
        )

    return df


def validate_data(df: pd.DataFrame) -> None:
    """
    Check that the dataset contains all required columns.
    """

    missing_columns = (
        REQUIRED_COLUMNS - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if df["post_id"].duplicated().any():
        raise ValueError(
            "Duplicate post_id values detected."
        )

    if df["text"].isna().any():
        raise ValueError(
            "Missing values detected in text."
        )

    if df["sentiment_score"].isna().any():
        raise ValueError(
            "Missing sentiment scores detected."
        )


def prepare_data(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Clean and prepare the dataset.
    """

    df = df.copy()

    # Convert date to a proper datetime variable.
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    # Remove rows where the date could not be parsed.
    df = df.dropna(
        subset=["date"]
    )

    # Standardize text.
    df["text"] = (
        df["text"]
        .astype(str)
        .str.strip()
    )

    # Convert numerical variables.
    numeric_columns = [
        "inflation_rate",
        "unemployment_rate",
        "policy_rate",
        "sentiment_score",
        "engagement",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Remove observations missing
    # essential analytical variables.
    df = df.dropna(
        subset=[
            "sentiment_score",
            "engagement",
            "inflation_rate",
            "unemployment_rate",
            "policy_rate",
        ]
    )

    # Create useful time variables.
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    return df
