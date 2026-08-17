from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split


def run_text_model(
    df: pd.DataFrame,
    output_path: str | Path,
) -> dict:
    """
    Predict sentiment scores from social-media text.

    The model uses TF-IDF features and Ridge regression.

    Parameters
    ----------
    df : pandas.DataFrame
        Prepared social-media dataset.

    output_path : str or Path
        Location where model metrics will be saved.

    Returns
    -------
    dict
        Trained model, vectorizer, and evaluation metrics.
    """

    required_columns = {
        "text",
        "sentiment_score",
    }

    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    X = df["text"]
    y = df["sentiment_score"]

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
    )

    X_train_tfidf = (
        vectorizer.fit_transform(X_train)
    )

    X_test_tfidf = (
        vectorizer.transform(X_test)
    )

    model = Ridge(
        alpha=1.0
    )

    model.fit(
        X_train_tfidf,
        y_train,
    )

    predictions = model.predict(
        X_test_tfidf
    )

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    rmse = mean_squared_error(
        y_test,
        predictions,
    ) ** 0.5

    r2 = r2_score(
        y_test,
        predictions,
    )

    metrics = pd.DataFrame(
        {
            "metric": [
                "MAE",
                "RMSE",
                "R2",
            ],
            "value": [
                mae,
                rmse,
                r2,
            ],
        }
    )

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics.to_csv(
        output_path,
        index=False,
    )

    return {
        "model": model,
        "vectorizer": vectorizer,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }