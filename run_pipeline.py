from pathlib import Path

from src.data_processing import (
    load_data,
    validate_data,
    prepare_data,
)

from src.text_model import run_text_model

from src.regression import (
    run_social_science_regression,
)

from src.network_analysis import (
    build_topic_network,
)


def main():

    # --------------------------------------------------
    # 1. Define project paths
    # --------------------------------------------------

    project_root = Path(__file__).resolve().parent

    data_path = (
        project_root
        / "data"
        / "synthetic_social_posts.csv"
    )

    results_dir = (
        project_root
        / "results"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("COMPUTATIONAL SOCIAL SCIENCE PIPELINE")
    print("=" * 60)

    # --------------------------------------------------
    # 2. Load and prepare data
    # --------------------------------------------------

    print("\n[1/4] Loading and validating data...")

    df = load_data(data_path)

    validate_data(df)

    df = prepare_data(df)

    print(
        f"Loaded {len(df):,} observations."
    )

    print(
        f"Prepared {len(df.columns)} variables."
    )

    # --------------------------------------------------
    # 3. Run NLP model
    # --------------------------------------------------

    print("\n[2/4] Running NLP model...")

    text_results = run_text_model(
        df,
        results_dir
        / "text_model_metrics_v2.csv",
    )

    print(
        f"MAE: {text_results['mae']:.4f}"
    )

    print(
        f"RMSE: {text_results['rmse']:.4f}"
    )

    print(
        f"R²: {text_results['r2']:.4f}"
    )

    # --------------------------------------------------
    # 4. Run statistical regression
    # --------------------------------------------------

    print("\n[3/4] Running social-science regression...")

    regression_results = (
        run_social_science_regression(
            df,
            results_dir
            / "social_science_regression_v2.csv",
        )
    )

    print(
        regression_results[
            [
                "variable",
                "coefficient",
                "p_value",
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------
    # 5. Run network analysis
    # --------------------------------------------------

    print("\n[4/4] Building topic network...")

    network = build_topic_network(
        df,
        results_dir
        / "topic_network_v2.png",
    )

    print(
        f"Network nodes: "
        f"{network.number_of_nodes()}"
    )

    print(
        f"Network edges: "
        f"{network.number_of_edges()}"
    )

    # --------------------------------------------------
    # 6. Final summary
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nGenerated results:")

    print(
        " - results/text_model_metrics_v2.csv"
    )

    print(
        " - results/social_science_regression_v2.csv"
    )

    print(
        " - results/topic_network_v2.png"
    )


if __name__ == "__main__":
    main()