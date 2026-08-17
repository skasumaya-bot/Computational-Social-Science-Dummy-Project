from pathlib import Path

import pandas as pd

from src.data_processing import (
    load_data,
    validate_data,
    prepare_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "synthetic_social_posts.csv"
)


def test_data_file_exists():
    """Check that the project dataset exists."""

    assert DATA_PATH.exists()


def test_data_loading():
    """Check that the dataset can be loaded."""

    df = load_data(DATA_PATH)

    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


def test_required_columns():
    """Check that essential social-science variables exist."""

    df = load_data(DATA_PATH)

    required_columns = {
        "country",
        "date",
        "topic",
        "text",
        "sentiment_score",
        "engagement",
        "inflation_rate",
        "unemployment_rate",
        "policy_rate",
    }

    assert required_columns.issubset(
        set(df.columns)
    )


def test_data_validation():
    """Check that the validation function succeeds."""

    df = load_data(DATA_PATH)

    validate_data(df)


def test_data_preparation():
    """Check that preprocessing returns a usable dataset."""

    df = load_data(DATA_PATH)

    validate_data(df)

    prepared = prepare_data(df)

    assert len(prepared) == len(df)
    assert len(prepared.columns) >= len(df.columns)