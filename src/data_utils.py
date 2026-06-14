from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


@dataclass
class PreparedData:
    features: pd.DataFrame
    target: pd.DataFrame
    raw: pd.DataFrame


def _parse_columns(columns: Sequence[str] | str) -> list[str]:
    if isinstance(columns, str):
        return [column.strip() for column in columns.split(",") if column.strip()]
    return list(columns)


def load_prepared_data(
    data_path: str | Path,
    feature_columns: Sequence[str] | str,
    target_column: str,
    encoding: str = "latin1",
) -> PreparedData:
    raw = pd.read_csv(data_path, encoding=encoding)
    feature_columns = _parse_columns(feature_columns)

    missing_columns = [column for column in feature_columns + [target_column] if column not in raw.columns]
    if missing_columns:
        raise ValueError(f"Missing columns in input data: {missing_columns}")

    features_raw = raw[feature_columns].copy()
    features_raw = features_raw.replace({",": ""}, regex=True)
    features_encoded = pd.get_dummies(features_raw, dummy_na=False)
    features_scaled = pd.DataFrame(
        MinMaxScaler().fit_transform(features_encoded),
        columns=features_encoded.columns,
        index=raw.index,
    )

    target = raw[[target_column]].copy()
    target = target.apply(pd.to_numeric, errors="coerce")
    if target.isna().any().any():
        raise ValueError(f"Target column {target_column!r} contains non-numeric or missing values")

    return PreparedData(features=features_scaled, target=target, raw=raw)


def split_indices(n_rows: int, test_fraction: float, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    all_indices = np.arange(n_rows)
    train_indices, test_indices = train_test_split(all_indices, test_size=test_fraction, random_state=random_state, shuffle=True)
    return np.asarray(train_indices), np.asarray(test_indices)


def select_archetypes_kmeans(features: pd.DataFrame, targets: pd.DataFrame, n_archetypes: int, random_state: int) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    if n_archetypes < 1:
        raise ValueError("n_archetypes must be at least 1")
    if n_archetypes > len(features):
        raise ValueError("n_archetypes cannot exceed the number of rows")

    kmeans = KMeans(n_clusters=n_archetypes, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(features)

    features_np = features.to_numpy()
    archetype_indices = []
    for cluster_id in range(n_archetypes):
        cluster_member_indices = np.where(labels == cluster_id)[0]
        cluster_center = kmeans.cluster_centers_[cluster_id]
        closest_member = cluster_member_indices[
            np.argmin([np.linalg.norm(features_np[index] - cluster_center) for index in cluster_member_indices])
        ]
        archetype_indices.append(closest_member)

    archetype_indices = np.asarray(sorted(set(archetype_indices)))
    x_a = features.iloc[archetype_indices].copy()
    y_a = targets.iloc[archetype_indices].copy()
    return archetype_indices, x_a, y_a


def to_tensors(frame: pd.DataFrame) -> torch.Tensor:
    return torch.tensor(frame.to_numpy(), dtype=torch.float32)
