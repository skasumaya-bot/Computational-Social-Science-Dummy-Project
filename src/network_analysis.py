from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


def build_topic_network(
    df: pd.DataFrame,
    output_path: str | Path,
) -> nx.Graph:
    """
    Build a topic co-occurrence network.

    Two topics are connected when they appear in
    posts from the same country and date.

    Edge weights represent the number of times
    two topics co-occur.
    """

    required_columns = {
        "country",
        "date",
        "topic",
    }

    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required network columns: "
            f"{sorted(missing_columns)}"
        )

    graph = nx.Graph()

    grouped = df.groupby(
        ["country", "date"]
    )

    for _, group in grouped:

        topics = sorted(
            group["topic"]
            .dropna()
            .astype(str)
            .unique()
        )

        for i, topic_a in enumerate(topics):

            for topic_b in topics[i + 1:]:

                if graph.has_edge(
                    topic_a,
                    topic_b,
                ):
                    graph[topic_a][topic_b][
                        "weight"
                    ] += 1

                else:
                    graph.add_edge(
                        topic_a,
                        topic_b,
                        weight=1,
                    )

    # Keep topics that have no connections.
    for topic in (
        df["topic"]
        .dropna()
        .astype(str)
        .unique()
    ):
        if topic not in graph:
            graph.add_node(topic)

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.figure(
        figsize=(10, 7)
    )

    positions = nx.spring_layout(
        graph,
        seed=42,
        weight="weight",
    )

    # Larger nodes represent topics
    # with more network connections.
    node_sizes = [
        800 + (
            graph.degree(node) * 300
        )
        for node in graph.nodes
    ]

    # Thicker edges represent more
    # frequent topic co-occurrence.
    edge_widths = [
        1 + (
            graph[u][v]["weight"] * 0.5
        )
        for u, v in graph.edges
    ]

    nx.draw_networkx(
        graph,
        pos=positions,
        with_labels=True,
        node_size=node_sizes,
        width=edge_widths,
        font_size=9,
    )

    plt.title(
        "Economic Topic Co-occurrence Network"
    )

    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return graph


if __name__ == "__main__":

    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    data_path = (
        project_root
        / "data"
        / "synthetic_social_posts.csv"
    )

    output_path = (
        project_root
        / "results"
        / "topic_network_v2.png"
    )

    data = pd.read_csv(
        data_path
    )

    network = build_topic_network(
        data,
        output_path,
    )

    print(
        "Network analysis completed."
    )

    print(
        f"Nodes: {network.number_of_nodes()}"
    )

    print(
        f"Edges: {network.number_of_edges()}"
    )