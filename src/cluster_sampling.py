from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_utils import load_prepared_data, select_archetypes_kmeans


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare archetypes for the Parametric Archetype Model.")
    parser.add_argument("--data", required=True, help="Path to the user's CSV database")
    parser.add_argument("--feature-columns", required=True, help="Comma-separated feature columns to use")
    parser.add_argument("--target-column", required=True, help="Target column name")
    parser.add_argument("--archetype-count", type=int, default=5, help="Number of archetypes to select")
    parser.add_argument("--output", default=str(RESULTS_DIR / "archetypes.csv"), help="Where to save the selected archetypes")
    parser.add_argument("--encoding", default="latin1")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    args = parse_args()

    prepared = load_prepared_data(
        data_path=args.data,
        feature_columns=args.feature_columns,
        target_column=args.target_column,
        encoding=args.encoding,
    )

    archetype_indices, x_a_df, y_a_df = select_archetypes_kmeans(
        prepared.features,
        prepared.target,
        n_archetypes=args.archetype_count,
        random_state=args.random_state,
    )

    archetypes = pd.concat(
        [prepared.raw.iloc[archetype_indices].reset_index(drop=True), x_a_df.reset_index(drop=True), y_a_df.reset_index(drop=True)],
        axis=1,
    )
    archetypes.to_csv(args.output, index=False)

    feature_vectors = prepared.features
    cluster_labels = np.zeros(len(feature_vectors), dtype=int)
    cluster_labels[archetype_indices] = np.arange(len(archetype_indices))

    df_clustered = prepared.raw.copy()
    df_clustered["Cluster_Labels"] = cluster_labels

    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(feature_vectors)
    df_pca = pd.DataFrame(data=pca_result, columns=["PCA1", "PCA2"])
    df_pca["Cluster_Labels"] = cluster_labels

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x="PCA1", y="PCA2", hue="Cluster_Labels", data=df_pca, palette="viridis", s=50)
    plt.title("K-Means Clustering Visualization")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
