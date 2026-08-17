from pathlib import Path

import pandas as pd
import statsmodels.api as sm


PREDICTORS = [
    "inflation_rate",
    "unemployment_rate",
    "policy_rate",
]

OUTCOME = "sentiment_score"


def run_social_science_regression(
    df: pd.DataFrame,
    output_path: str | Path,
) -> pd.DataFrame:
    """
    Estimate an exploratory regression of online
    sentiment on selected macroeconomic indicators.

    This is an associational model and should not
    be interpreted as a causal estimate.
    """

    required_columns = set(
        PREDICTORS + [OUTCOME]
    )

    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required regression columns: "
            f"{sorted(missing_columns)}"
        )

    analysis_df = df[
        PREDICTORS + [OUTCOME]
    ].dropna()

    X = analysis_df[PREDICTORS]

    X = sm.add_constant(X)

    y = analysis_df[OUTCOME]

    model = sm.OLS(
        y,
        X,
    ).fit()

    results = pd.DataFrame(
        {
            "variable": model.params.index,
            "coefficient": model.params.values,
            "std_error": model.bse.values,
            "p_value": model.pvalues.values,
            "r_squared": model.rsquared,
        }
    )

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        output_path,
        index=False,
    )

    return results